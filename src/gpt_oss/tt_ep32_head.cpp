// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// EP32 LM head bench (ep32.h, TtEp32HeadJob): one chip's share of the vocabulary, the ring's TP8 split of the LM
// head, and its argmax for the ring's 32 users. Its strips go round robin to 8 readers per DRAM channel, which stream
// them in turn along their channel as the experts do; every logit is checked against the proxy. Included by
// tt_backend.cpp after tt_ep32_attn.cpp.

constexpr uint32_t head_rows = TT_GPT_OSS_VOCAB / TT_EP32_TP;
static_assert(head_rows % TT_MVMUL_TILE_DIM == 0);
constexpr uint32_t head_strips = head_rows / TT_MVMUL_TILE_DIM;
constexpr uint32_t head_strip_bytes = TT_MVMUL_K_TILES * TT_MVMUL_BF16_A_TILE_BYTES;
constexpr uint32_t head_readers_per_channel = 8;
constexpr uint32_t head_strip_stride = head_readers_per_channel * head_strip_bytes;

double head_floor_us() {
    return double(head_strips) * head_strip_bytes / (bh_dram_gbps * 1e3);
}

// Random LM head strips and the users' final norms, a seed per vocabulary share.
struct HeadData {
    std::vector<std::vector<uint8_t>> strips;
    std::vector<uint16_t> rows; // [user][2880]
};

constexpr uint32_t head_seed = 2032u; // TP index tp's share is head_data(head_seed + tp).

HeadData head_data(uint32_t seed) {
    std::mt19937 random(seed);
    Ep32Normal normal(random, 1.0f);
    HeadData d;
    d.strips.assign(head_strips, std::vector<uint8_t>(head_strip_bytes));
    for (std::vector<uint8_t> &strip : d.strips) {
        for (size_t i = 0; i < strip.size(); i += sizeof(uint16_t)) {
            const uint16_t x = fp32_to_bf16(0.05f * normal());
            strip[i] = uint8_t(x);
            strip[i + 1] = uint8_t(x >> 8);
        }
    }
    d.rows.resize(size_t(TT_EP32_HEAD_TOKENS) * TT_GPT_OSS_DIM);
    for (uint16_t &x : d.rows) {
        x = fp32_to_bf16(normal());
    }
    return d;
}

// The proxy's FP32 logits, [strip][user][16], as the packer adds them onto zeros.
std::vector<uint32_t> head_expected(const HeadData &d) {
    std::vector<uint32_t> out(size_t(head_strips) * TT_EP32_HEAD_TOKENS * TT_MVMUL_TILE_DIM);
    std::vector<uint32_t> b_values(size_t(TT_EP32_HEAD_TOKENS) * TT_GPT_OSS_DIM);
    for (uint32_t t = 0; t < TT_EP32_HEAD_TOKENS; ++t) {
        ep32_bf16_b_values(d.rows.data() + size_t(t) * TT_GPT_OSS_DIM, b_values.data() + size_t(t) * TT_GPT_OSS_DIM);
    }
    host_parallel(head_strips, [&](size_t s) {
        for (uint32_t t = 0; t < TT_EP32_HEAD_TOKENS; ++t) {
            uint32_t chain[TT_MVMUL_TILE_DIM];
            ep32_strip_chain(TT_EP32_WEIGHTS_BF16, d.strips[s].data(), TT_MVMUL_K_TILES,
                             b_values.data() + size_t(t) * TT_GPT_OSS_DIM, chain);
            for (uint32_t i = 0; i < TT_MVMUL_TILE_DIM; ++i) {
                out[(s * TT_EP32_HEAD_TOKENS + t) * TT_MVMUL_TILE_DIM + i] =
                    pack_l1_acc_fp32_proxy(0u, dst_decode_fp32_proxy(chain[i]));
            }
        }
    });
    return out;
}

// Each user's first row of the largest logit, as sim_argmax takes it.
std::vector<uint32_t> head_argmax(const std::vector<uint32_t> &logits) {
    std::vector<uint32_t> best(TT_EP32_HEAD_TOKENS);
    std::vector<float> row(head_rows);
    for (uint32_t t = 0; t < TT_EP32_HEAD_TOKENS; ++t) {
        for (uint32_t r = 0; r < head_rows; ++r) {
            const uint32_t s = r / TT_MVMUL_TILE_DIM, i = r % TT_MVMUL_TILE_DIM;
            row[r] = std::bit_cast<float>(logits[(size_t(s) * TT_EP32_HEAD_TOKENS + t) * TT_MVMUL_TILE_DIM + i]);
        }
        best[t] = uint32_t(sim_argmax(row.data(), row.size()));
    }
    return best;
}

// A user's best of a head: its largest logit and that logit's row.
using HeadBest = std::pair<float, uint32_t>;

// Each user's best of a head's `logits` (head_expected), its rows from row_base.
std::vector<HeadBest> head_bests(const std::vector<uint32_t> &logits, uint32_t row_base) {
    std::vector<HeadBest> best;
    for (uint32_t u = 0; const uint32_t top : head_argmax(logits)) {
        const uint32_t s = top / TT_MVMUL_TILE_DIM, i = top % TT_MVMUL_TILE_DIM;
        best.push_back({std::bit_cast<float>(logits[(size_t(s) * TT_EP32_HEAD_TOKENS + u++) * TT_MVMUL_TILE_DIM + i]),
                        row_base + top});
    }
    return best;
}

// Each user's best of `best` and `other`: the larger logit, and on a tie the first row (TtEp32TopJob).
void head_keep_best(std::vector<HeadBest> &best, const std::vector<HeadBest> &other) {
    for (size_t u = 0; u < best.size(); ++u) {
        const auto [logit, row] = other[u];
        if (logit > best[u].first || (logit == best[u].first && row < best[u].second)) {
            best[u] = other[u];
        }
    }
}

// Each user's token of its `best`: the best's row.
std::vector<uint32_t> head_best_rows(const std::vector<HeadBest> &best) {
    std::vector<uint32_t> rows;
    std::transform(best.begin(), best.end(), std::back_inserter(rows), [](const HeadBest &b) { return b.second; });
    return rows;
}

// A chip's head readers: 8 per DRAM channel, strip s on reader s % readers, its (s / readers)-th; reader u reduces user
// u.
struct HeadChip {
    size_t chip = 0;
    std::vector<DramReader> readers;
    std::vector<uint32_t> coords;
    uint32_t most = 0; // Strips per reader, at most.
};

HeadChip plan_head_chip(size_t chip, const std::vector<TensixWorker> &workers) {
    HeadChip h;
    h.chip = chip;
    h.readers = assign_dram_readers(workers, head_readers_per_channel, false);
    const uint32_t count = uint32_t(h.readers.size());
    if (count < TT_EP32_HEAD_TOKENS) {
        throw std::runtime_error("head: " + std::to_string(count) + " readers cannot reduce " +
                                 std::to_string(TT_EP32_HEAD_TOKENS) + " users");
    }
    h.most = (head_strips + count - 1u) / count;
    for (const DramReader &reader : h.readers) {
        h.coords.push_back(workers[reader.worker].coord);
    }
    return h;
}

// Where the head's strips sit in each reader's channel, from `dram`, and its L1: the input, the logits from `output`
// and the records of `waves` waves of users after them (head_records), before `output_end`, and three stages from
// `stage`.
// A layout's passes each take `inputs` waves' inputs, input_stride apart (TtEp32HeadJob inputs).
struct HeadLayout {
    uint32_t dram, input, output, output_end, stage, waves, inputs, input_stride;
};
constexpr HeadLayout head_bench_layout{
    0u, TT_EP32_INPUT_ADDR, TT_EP32_OUTPUT_ADDR, TT_EP32_OUTPUT_END, TT_BF16_STAGE_L1_ADDR, 1u, 1u, 0u};
static_assert(TT_BF16_STAGE_L1_ADDR + 3u * head_strip_bytes <= TT_EP32_JOB_ADDR);
// After the last layer (tt_ep32_l1.cpp): the strips past every layer's KV, the input where the MoE's tokens land, the
// logits and stages past the qkv input.
constexpr HeadLayout head_launch_layout{0xC0000000u, 0x80000u, 0xCE800u, 0xDC000u, 0xDE000u, 1u, 1u, 0u};

// A reader's records past its logits (TtEp32HeadJob): from top_addr each wave's records of every reader, then its
// sends and its best of each input.
struct HeadRecords {
    uint32_t top, send, best;
};

HeadRecords head_records(const HeadChip &h, const HeadLayout &l) {
    const uint32_t count = uint32_t(h.readers.size());
    HeadRecords r;
    r.top = l.output + h.most * l.inputs * TT_EP32_HEAD_OUT_BYTES;
    r.send = r.top + l.waves * count * TT_EP32_FLAG_STRIDE;
    r.best = r.send + TT_EP32_HEAD_TOKENS * TT_EP32_FLAG_STRIDE;
    if (l.inputs == 0 || l.inputs > TT_EP32_HEAD_INPUTS || r.best + l.inputs * TT_EP32_FLAG_STRIDE > l.output_end) {
        throw std::runtime_error("head: " + std::to_string(h.most) + " strips per reader and " +
                                 std::to_string(l.waves) + " waves' records overflow the outputs, or " +
                                 std::to_string(l.inputs) + " inputs a pass are past 1 to " +
                                 std::to_string(TT_EP32_HEAD_INPUTS));
    }
    return r;
}

// Where a top job (TtEp32TopJob) keeps the chip's gathered bests, `bytes` of them, each chip's landed after them by TP
// index, and its scratch for the step's forced and logged rows.
struct HeadTopLayout {
    uint32_t gather, landing, scratch, bytes;
};

// The ring's top-1 reduce after the last layer (TtEp32TopJob), on each chip's top worker between the head's records and
// stages. The users' tokens stay among the counters, which no layer loads, until the next step's embedding has read
// them.
constexpr uint32_t head_top_bytes = TT_EP32_HEAD_TOKENS * TT_EP32_FLAG_STRIDE;
constexpr uint32_t head_top_gather = head_launch_layout.output_end;
constexpr uint32_t head_top_landing = head_top_gather + 2u * head_top_bytes;
constexpr uint32_t head_top_tokens = ep32_counter(ep32_counter_tokens);
constexpr uint32_t head_top_row_bytes = TT_EP32_HEAD_TOKENS * sizeof(uint32_t);
constexpr uint32_t head_top_scratch = head_top_landing + TT_EP32_TP * head_top_bytes;
constexpr uint32_t head_top_end = head_top_scratch + 2u * head_top_row_bytes;
static_assert(head_top_end <= head_launch_layout.stage);
constexpr HeadTopLayout head_launch_top{head_top_gather, head_top_landing, head_top_scratch, head_top_bytes};

// Where a chip's head reducers send their bests (TtEp32HeadJob gather_coord), or none.
struct HeadGather {
    uint32_t coord, addr, count_addr;
};

// Each reader's strips into its channel, through the channel's BAR4 window (write_tile_bytes), so chips load in
// parallel.
void write_head_strips(TtSimApi &api, const HeadChip &h, const HeadLayout &l, const HeadData &d) {
    const uint32_t count = uint32_t(h.readers.size());
    for (uint32_t r = 0; r < count; ++r) {
        const DramReader &reader = h.readers[r];
        uint32_t strips = 0;
        for (uint32_t s = r; s < head_strips; s += count, ++strips) {
            write_tile_bytes(api, h.chip, reader.endpoint.coord,
                             l.dram + reader.index * head_strip_bytes + uint64_t(strips) * head_strip_stride,
                             d.strips[s].data(), head_strip_bytes);
        }
    }
}

// Reader r's job, waiting for `ready_count` flags from ready_addr, its rows from row_base on.
TtEp32HeadJob head_reader_job(const HeadChip &h, const HeadLayout &l, uint32_t r, uint32_t nonce, uint32_t ready_addr,
                              uint32_t ready_count, uint32_t row_base, const HeadGather &gather) {
    const uint32_t count = uint32_t(h.readers.size());
    const HeadRecords records = head_records(h, l);
    const DramReader &reader = h.readers[r];
    TtEp32HeadJob job{};
    job.nonce = nonce;
    job.kind = TT_EP32_KIND_HEAD;
    job.weight_coord = reader.endpoint.coord;
    job.weight_addr = l.dram + reader.index * head_strip_bytes;
    job.weight_stride = head_strip_stride;
    job.strips = (head_strips - r + count - 1u) / count;
    job.input_addr = l.input;
    job.output_addr = l.output;
    job.first_row = row_base + r * TT_MVMUL_TILE_DIM;
    job.row_step = count * TT_MVMUL_TILE_DIM;
    job.reader = r;
    job.readers = count;
    job.top_addr = records.top;
    job.send_addr = records.send;
    job.best_addr = records.best;
    job.stage_addr = l.stage;
    job.ready_addr = ready_addr;
    job.ready_count = ready_count;
    job.ready_nonce = nonce;
    job.gather_coord = gather.coord;
    job.gather_addr = gather.addr;
    job.gather_count_addr = gather.count_addr;
    job.inputs = l.inputs;
    job.input_stride = l.input_stride;
    std::copy_n(h.coords.begin(), TT_EP32_HEAD_TOKENS, job.top_coord);
    return job;
}

// A chip's head checked: the values, and each user's best as the proxy has it, its row from row_base on.
struct HeadCheck {
    size_t checked = 0;
    std::vector<HeadBest> best;
};

// Every logit of the chip's head and each user's argmax against the proxy's, of a pass's last input.
HeadCheck check_head_chip(TtSimApi &api, const HeadChip &h, const HeadLayout &l, const HeadData &d, uint32_t nonce,
                          uint32_t row_base) {
    const uint32_t count = uint32_t(h.readers.size());
    const std::vector<uint32_t> want = head_expected(d);
    std::vector<uint32_t> got(TT_EP32_HEAD_OUT_BYTES / sizeof(uint32_t));
    HeadCheck c;
    for (uint32_t s = 0; s < head_strips; ++s) {
        read_tile_bytes(api, h.chip, h.coords[s % count],
                        l.output + (s / count * l.inputs + l.inputs - 1u) * TT_EP32_HEAD_OUT_BYTES, got.data(),
                        TT_EP32_HEAD_OUT_BYTES);
        for (size_t i = 0; i < got.size(); ++i) {
            const uint32_t expect = want[size_t(s) * got.size() + i];
            if (got[i] != expect) {
                throw std::runtime_error("head: chip " + std::to_string(h.chip) + " strip " + std::to_string(s) +
                                         " value " + std::to_string(i) + " is " +
                                         std::to_string(std::bit_cast<float>(got[i])) + ", the proxy has " +
                                         std::to_string(std::bit_cast<float>(expect)));
            }
        }
        c.checked += got.size();
    }
    c.best = head_bests(want, row_base);
    const uint32_t best_addr = head_records(h, l).best + (l.inputs - 1u) * TT_EP32_FLAG_STRIDE;
    for (uint32_t u = 0; u < TT_EP32_HEAD_TOKENS; ++u) {
        uint32_t record[3];
        read_tile_bytes(api, h.chip, h.coords[u], best_addr, record, sizeof(record));
        if (record[0] != nonce || record[2] != c.best[u].second) {
            throw std::runtime_error("head: chip " + std::to_string(h.chip) + " user " + std::to_string(u) +
                                     "'s argmax is row " + std::to_string(record[2]) + ", the proxy's " +
                                     std::to_string(c.best[u].second));
        }
    }
    return c;
}

// The LM head and its argmax on one chip. Returns the span from the first start to the last end.
Ep32Run run_ep32_head(TtSimApi &api, size_t chip, const std::vector<TensixWorker> &workers, double mhz) {
    const HeadChip h = plan_head_chip(chip, workers);
    const HeadData d = head_data(head_seed);
    const std::vector<uint16_t> input = ep32_pair_input(d.rows, TT_EP32_HEAD_TOKENS, TT_MVMUL_K_TILES);
    const uint32_t nonce = ep32_nonce();
    write_head_strips(api, h, head_bench_layout, d);
    for (uint32_t r = 0; r < h.readers.size(); ++r) {
        hold_ep32_worker(api, chip, h.coords[r]);
        write_tile_bytes(api, chip, h.coords[r], head_bench_layout.input, input.data(),
                         input.size() * sizeof(uint16_t));
        load_ep32_job(api, chip, h.coords[r], head_reader_job(h, head_bench_layout, r, nonce, 0u, 0u, 0u, {}));
    }
    start_ep32_jobs(api, chip, h.coords,
                    wall_clock_at(api, chip, h.coords.front(), mhz,
                                  std::chrono::steady_clock::now() + std::chrono::milliseconds(20)));
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    Ep32Run run;
    for (size_t r = 0; r < h.coords.size(); ++r) {
        ep32_run_span(run, finish_ep32_job(api, chip, h.coords[r], nonce, deadline, "head bench"), r == 0);
    }
    run.us = double(run.end - run.start) / mhz;
    run.checked = check_head_chip(api, h, head_bench_layout, d, nonce, 0u).checked;
    return run;
}

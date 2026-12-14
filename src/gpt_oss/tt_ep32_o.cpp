// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// EP32 O bench (ep32.h, TtEp32HubJob, TtEp32OJob): one chip's O projection for the ring's 32 users, as TP8 runs it
// after attention. The O hub holds the input in pairs as the attention mergers leave it, all of them counted; it
// broadcasts the input, a block of 16 tokens at a time, to every other worker; o_workers of them take 3 strips of K 512
// from L1 against one block (TtEp32OJob) once it lands. Every output is checked against the proxy. Included by
// tt_backend.cpp after tt_ep32_moe.cpp.

constexpr uint32_t o_users = TT_EP32_O_TOKENS;
constexpr uint32_t o_strips = TT_GPT_OSS_DIM / TT_MVMUL_TILE_DIM;
constexpr uint32_t o_k = TT_EP32_O_K_TILES * TT_MVMUL_TILE_DIM;
constexpr uint32_t o_strip_bytes = TT_EP32_O_K_TILES * TT_MVMUL_BF16_A_TILE_BYTES;
constexpr uint32_t o_blocks = o_users / TT_EP32_TOKEN_BLOCK;
constexpr uint32_t o_block_workers = o_strips / TT_EP32_O_STRIPS, o_workers = o_blocks * o_block_workers;
static_assert(o_strips % TT_EP32_O_STRIPS == 0 && TT_EP32_O_STRIPS_BYTES == TT_EP32_O_STRIPS * o_strip_bytes);
constexpr uint32_t o_input_bytes = o_users / 2u * attn_o_pair_bytes;
static_assert(o_k == TT_EP32_ATTN_HEADS * TT_GPT_OSS_HEAD_SIZE);
// Where the O roles keep their data: the input in pairs and the hub's arrival counter (attn_o_count) on every worker,
// which the hub's broadcast writes, each worker's strips, and its outputs. The hub sends a block's halves on the two
// NoCs, a packet each.
struct OLayout {
    uint32_t input, strips, output;
};
constexpr OLayout o_bench_layout{attn_o_input, attn_o_input + o_input_bytes, TT_EP32_OUTPUT_ADDR};
constexpr uint32_t o_packet_bytes = o_input_bytes / o_blocks / 2u;
static_assert(o_packet_bytes % 32u == 0 && o_packet_bytes <= TT_NOC_MAX_BULK_BYTES);

// A worker's send and count lists (TtEp32OJob) follow its outputs: at most a write per strip and token and a count per
// piece.
constexpr uint32_t o_max_sends = TT_EP32_O_STRIPS * TT_EP32_TOKEN_BLOCK, o_max_counts = 16u;
constexpr uint32_t o_lists_bytes = o_max_sends * sizeof(TtEp32Send) + o_max_counts * sizeof(TtEp32Count);
constexpr bool o_layout_fits(const OLayout &l) {
    return l.input + o_input_bytes <= l.strips && l.strips + TT_EP32_O_STRIPS_BYTES <= TT_EP32_INPUT_END &&
           l.output >= TT_EP32_OUTPUT_ADDR && l.output + TT_EP32_O_OUT_BYTES + o_lists_bytes <= TT_EP32_OUTPUT_END;
}
static_assert(o_layout_fits(o_bench_layout));

// The strips of one chip's 8 heads, the FP32 values its outputs start from (the O projection's bias on one chip of a
// TP group, zeros on the others), and the tokens' rows of their attention outputs.
struct OData {
    std::vector<std::vector<uint8_t>> strips;
    std::vector<float> bias;    // [2880]
    std::vector<uint16_t> rows; // [token][512]
};

OData o_data(uint32_t seed) {
    std::mt19937 random(seed);
    Ep32Normal normal(random, 1.0f);
    OData d;
    d.strips.assign(o_strips, std::vector<uint8_t>(o_strip_bytes));
    for (std::vector<uint8_t> &strip : d.strips) {
        for (size_t i = 0; i < strip.size(); i += sizeof(uint16_t)) {
            const uint16_t x = fp32_to_bf16(0.05f * normal());
            strip[i] = uint8_t(x);
            strip[i + 1] = uint8_t(x >> 8);
        }
    }
    d.bias.assign(TT_GPT_OSS_DIM, 0.0f);
    d.rows.resize(size_t(o_users) * o_k);
    for (uint16_t &x : d.rows) {
        x = fp32_to_bf16(normal());
    }
    return d;
}

// The proxy's FP32 outputs, [strip][token][16], as the packer adds them onto the bias: one chain, both fidelity phases
// of each K tile in turn (ep32_o).
std::vector<uint32_t> o_expected(const OData &d) {
    std::vector<uint32_t> out(size_t(o_strips) * o_users * TT_MVMUL_TILE_DIM);
    host_parallel(o_users, [&](size_t t) {
        std::vector<uint32_t> b_values(o_k);
        std::vector<float> row(o_k);
        for (uint32_t i = 0; i < o_k; ++i) {
            row[i] = bf16_to_fp32(d.rows[size_t(t) * o_k + i]);
        }
        make_proxy_b_values(row.data(), TT_EP32_O_K_TILES, b_values.data());
        for (uint32_t s = 0; s < o_strips; ++s) {
            uint32_t chain[1][TT_MVMUL_TILE_DIM] = {};
            tt_matvec_bf16(d.strips[s].data(), b_values.data(), TT_EP32_O_K_TILES, chain, 1u, 1u);
            for (uint32_t i = 0; i < TT_MVMUL_TILE_DIM; ++i) {
                out[(size_t(s) * o_users + t) * TT_MVMUL_TILE_DIM + i] = pack_l1_acc_fp32_proxy(
                    std::bit_cast<uint32_t>(d.bias[s * TT_MVMUL_TILE_DIM + i]), dst_decode_fp32_proxy(chain[0][i]));
            }
        }
    });
    return out;
}

// Worker w's strips, [K tile][strip][tile] (TtEp32OJob): 3 (w % o_block_workers) onwards.
std::vector<uint8_t> o_worker_strips(const OData &d, uint32_t w) {
    std::vector<uint8_t> strips(TT_EP32_O_STRIPS_BYTES);
    const uint32_t first = w % o_block_workers * TT_EP32_O_STRIPS;
    for (uint32_t k = 0; k < TT_EP32_O_K_TILES; ++k) {
        for (uint32_t j = 0; j < TT_EP32_O_STRIPS; ++j) {
            std::memcpy(strips.data() + (k * TT_EP32_O_STRIPS + j) * TT_MVMUL_BF16_A_TILE_BYTES,
                        d.strips[first + j].data() + k * TT_MVMUL_BF16_A_TILE_BYTES, TT_MVMUL_BF16_A_TILE_BYTES);
        }
    }
    return strips;
}

// One chip's O roles: the hub and o_workers jobs, job w taking block w / o_block_workers on worker workers[w]. A
// worker takes `blocks` jobs, the blocks of the same strips, each with outputs and lists of its own (o_output), the
// last re-arming the input. Over `waves` waves the hub holds each wave's input from hub_input, wave after wave, and the
// workers take them in two buffers from the layout's input, each sent once its workers are done with the one before.
struct OChip {
    size_t chip = 0;
    uint32_t hub = 0;
    std::vector<uint32_t> workers; // Per job.
    OLayout layout = o_bench_layout;
    std::vector<std::vector<TtEp32Send>> sends; // Per job, or none.
    std::vector<std::vector<TtEp32Count>> counts;
    uint32_t blocks = 1;
    uint32_t waves = 1;
    uint32_t hub_input = 0;
    uint32_t go_addr = 0; // The workers' sends wait for their gate's go (TtEp32OJob go_addr), a nonce a wave.
};

constexpr uint32_t o_free_count = ep32_counter(ep32_counter_o_free);
constexpr uint32_t o_job_bytes = TT_EP32_O_OUT_BYTES + o_lists_bytes;

// Job w's outputs, its send lists after them.
uint32_t o_output(const OChip &o, uint32_t w) {
    return o.layout.output + w / (o_workers / o.blocks) * o_job_bytes;
}

// The hub and the first o_workers / blocks of `workers` besides it, in order, each taking `blocks` jobs.
OChip plan_o_chip(size_t chip, uint32_t hub, const std::vector<TensixWorker> &workers, const OLayout &layout,
                  uint32_t blocks) {
    if (blocks != 1u && blocks != o_blocks) {
        throw std::runtime_error("O: " + std::to_string(blocks) + " blocks a worker, not 1 or " +
                                 std::to_string(o_blocks));
    }
    OChip o{chip, hub, {}, layout, {}, {}, blocks, 1u, layout.input, 0u};
    std::vector<uint32_t> hosts;
    for (const TensixWorker &worker : workers) {
        if (worker.coord != hub && hosts.size() < o_workers / blocks) {
            hosts.push_back(worker.coord);
        }
    }
    if (hosts.size() < o_workers / blocks) {
        throw std::runtime_error("O: chip " + std::to_string(chip) + " needs " + std::to_string(o_workers / blocks) +
                                 " workers besides the hub, has " + std::to_string(hosts.size()));
    }
    for (uint32_t w = 0; w < o_workers; ++w) {
        o.workers.push_back(hosts[w % hosts.size()]);
    }
    return o;
}

// Worker w's outputs before it adds onto them, [strip][token][16] (TtEp32OJob output_addr): its strips' bias.
std::vector<float> o_worker_bias(const OData &d, uint32_t w) {
    std::vector<float> out;
    const uint32_t first = w % o_block_workers * TT_EP32_O_STRIPS;
    for (uint32_t j = 0; j < TT_EP32_O_STRIPS; ++j) {
        for (uint32_t t = 0; t < TT_EP32_TOKEN_BLOCK; ++t) {
            out.insert(out.end(), d.bias.begin() + (first + j) * TT_MVMUL_TILE_DIM,
                       d.bias.begin() + (first + j + 1u) * TT_MVMUL_TILE_DIM);
        }
    }
    return out;
}

// Each worker's strips, outputs at their bias and armed input; the hub's and workers' jobs go to `programs`. The hub's
// counter is its loader's: the O bench presets it, the attention mergers count into it.
void load_o_chip(TtSimApi &api, const OChip &o, const OData &d, uint32_t nonce,
                 const std::vector<TensixWorker> &workers, Ep32Programs &programs) {
    const auto [rect, tiles] = ep32_worker_rect(workers);
    TtEp32HubJob hub_job{};
    hub_job.nonce = nonce;
    hub_job.kind = TT_EP32_KIND_HUB;
    hub_job.count = o_users;
    hub_job.count_addr = attn_o_count;
    hub_job.data_addr = o.hub_input;
    hub_job.dst_addr = o.layout.input;
    hub_job.bytes = o_input_bytes;
    hub_job.parts = o_blocks;
    hub_job.ready_flags = 0u;
    hub_job.rect = rect;
    hub_job.tiles = tiles;
    hub_job.both_nocs = 1u;
    // Past one wave the hub broadcasts beside the other waves' hubs.
    hub_job.reserve = o.waves > 1u;
    const uint32_t hosts = o_workers / o.blocks;
    hold_ep32_worker(api, o.chip, o.hub);
    if (o.waves > 1u) {
        if (o.layout.input + 2u * o_input_bytes > o.layout.strips) {
            throw std::runtime_error("O: " + std::to_string(o.waves) +
                                     " waves need two input buffers before the strips");
        }
        hub_job.free_addr = o_free_count;
        hub_job.free_count = hosts;
        const uint32_t free[2 * TT_EP32_FLAG_STRIDE / sizeof(uint32_t)] = {hosts, 0u, 0u, 0u, hosts};
        write_tile_bytes(api, o.chip, o.hub, o_free_count, free, sizeof(free));
    }
    add_ep32_job(programs, o.hub, hub_job);
    loop_ep32_job(programs, o.hub, o.waves,
                  {ep32_wave_patch(offsetof(TtEp32HubJob, count_addr), TT_EP32_PATCH_STEP, TT_EP32_FLAG_STRIDE),
                   ep32_wave_patch(offsetof(TtEp32HubJob, data_addr), TT_EP32_PATCH_STEP, o_input_bytes),
                   ep32_wave_patch(offsetof(TtEp32HubJob, dst_addr), TT_EP32_PATCH_PARITY, o_input_bytes),
                   ep32_wave_patch(offsetof(TtEp32HubJob, free_addr), TT_EP32_PATCH_PARITY, TT_EP32_FLAG_STRIDE)},
                  false);
    if (d.bias.size() != TT_GPT_OSS_DIM) {
        throw std::runtime_error("O: " + std::to_string(d.bias.size()) + " bias values, not " +
                                 std::to_string(TT_GPT_OSS_DIM));
    }
    // A worker's first job holds it and loads its strips and input; its last re-arms the input. Its jobs share a wave
    // range, which joins a merger's: the merger's wave and then O on it.
    for (uint32_t w = 0; w < o_workers; ++w) {
        const uint32_t coord = o.workers[w], output = o_output(o, w);
        const bool first = w < hosts, last = w >= o_workers - hosts;
        TtEp32OJob job{};
        job.nonce = nonce;
        job.kind = TT_EP32_KIND_O;
        job.packet_bytes = o_packet_bytes;
        job.block = w / o_block_workers;
        job.strip_addr = o.layout.strips;
        job.input_addr = o.layout.input;
        job.output_addr = output;
        job.rearm = last;
        job.go_addr = o.go_addr;
        if (!o.sends.empty()) {
            load_send_lists(api, o.chip, coord, o.sends[w], o.counts[w], output + TT_EP32_O_OUT_BYTES, o_max_sends,
                            o_max_counts, job);
        }
        if (first) {
            hold_ep32_worker(api, o.chip, coord);
            add_ep32_shared_load(programs, coord, o.layout.strips, o_worker_strips(d, w).data(),
                                 TT_EP32_O_STRIPS_BYTES);
            add_ep32_arm(programs, coord, o.layout.input, o_input_bytes, o_packet_bytes);
        }
        if (first && o.waves > 1u) {
            add_ep32_arm(programs, coord, o.layout.input + o_input_bytes, o_input_bytes, o_packet_bytes);
        }
        if (last && o.waves > 1u) {
            job.free_coord = o.hub;
            job.free_addr = o_free_count;
        }
        // O accumulates onto its outputs.
        static_assert(TT_EP32_O_OUT_BYTES ==
                      TT_EP32_O_STRIPS * TT_EP32_TOKEN_BLOCK * TT_MVMUL_TILE_DIM * sizeof(float));
        add_ep32_wave_load(programs, coord, output, o_worker_bias(d, w).data(), TT_EP32_O_OUT_BYTES);
        const bool join = !first || ep32_last_kind(programs, coord) == TT_EP32_KIND_ATTN_MERGE;
        add_ep32_job(programs, coord, job);
        loop_ep32_job(programs, coord, o.waves,
                      {ep32_wave_patch(offsetof(TtEp32OJob, input_addr), TT_EP32_PATCH_PARITY, o_input_bytes),
                       ep32_wave_patch(offsetof(TtEp32OJob, free_addr), TT_EP32_PATCH_PARITY, TT_EP32_FLAG_STRIDE),
                       ep32_wave_patch(offsetof(TtEp32OJob, nonce), TT_EP32_PATCH_NONCE, 1u)},
                      join);
    }
}

// Checks every worker's outputs against the proxy; returns how many.
size_t check_o_chip(TtSimApi &api, const OChip &o, const OData &d) {
    const std::vector<uint32_t> want = o_expected(d);
    std::vector<uint32_t> got(TT_EP32_O_OUT_BYTES / sizeof(uint32_t));
    size_t checked = 0;
    for (uint32_t w = 0; w < o_workers; ++w) {
        const uint32_t b = w / o_block_workers, first = w % o_block_workers * TT_EP32_O_STRIPS;
        read_tile_bytes(api, o.chip, o.workers[w], o_output(o, w), got.data(), TT_EP32_O_OUT_BYTES);
        for (size_t i = 0; i < got.size(); ++i) {
            const uint32_t j = uint32_t(i / (TT_EP32_TOKEN_BLOCK * TT_MVMUL_TILE_DIM));
            const size_t r = i % (TT_EP32_TOKEN_BLOCK * TT_MVMUL_TILE_DIM);
            const uint32_t expect =
                want[(size_t(first + j) * o_users + b * TT_EP32_TOKEN_BLOCK) * TT_MVMUL_TILE_DIM + r];
            if (got[i] != expect) {
                throw std::runtime_error("O: strip " + std::to_string(first + j) + " block " + std::to_string(b) +
                                         " value " + std::to_string(r) + " is " +
                                         std::to_string(std::bit_cast<float>(got[i])) + ", the proxy has " +
                                         std::to_string(std::bit_cast<float>(expect)));
            }
        }
        checked += got.size();
    }
    return checked;
}

// The O projection on one chip, the input preset on the hub. Returns the span from the first start to the last end.
Ep32Run run_ep32_o(TtSimApi &api, size_t chip, const std::vector<TensixWorker> &workers, double mhz) {
    const OData d = o_data(2031u);
    const OChip o = plan_o_chip(chip, workers[0].coord, workers, o_bench_layout, 1u);
    const uint32_t nonce = ep32_nonce();
    Ep32Programs programs;
    load_o_chip(api, o, d, nonce, workers, programs);
    write_tile_bytes(api, chip, o.hub, o.layout.input, ep32_pair_input(d.rows, o_users, TT_EP32_O_K_TILES).data(),
                     o_input_bytes);
    write_u32(api, open_tile_l1(api, chip, o.hub, attn_o_count), o_users);
    Ep32Run run = run_ep32_chip(api, chip, programs, mhz, "O bench");
    run.checked = check_o_chip(api, o, d);
    return run;
}

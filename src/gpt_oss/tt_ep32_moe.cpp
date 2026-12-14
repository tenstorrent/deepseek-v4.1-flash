// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// EP32 MoE bench (ep32.h, TtEp32MoeJob): a chip's 4 experts in real use, one block of tokens each. The DRAM readers
// take gate/up units round robin and down strips where the fewest strips are, so every reader streams about the same
// bytes; each unit's SwiGLU goes to its expert's hub, a worker that reads no DRAM, which broadcasts the whole hidden
// layer once it has every chunk, and the down strips read it. Every hidden value and down output is checked against
// the proxy. Included by tt_backend.cpp after tt_ep32_head.cpp.

constexpr uint32_t moe_chunks = TT_MVMUL_K_TILES;
constexpr uint32_t moe_tile = TT_EP32_TOKEN_BLOCK * TT_MVMUL_TILE_DIM * sizeof(uint16_t);
constexpr uint32_t moe_expert_bytes = TT_EP32_EXPERT_BLOCK_BYTES;
// Every worker's L1: the experts' token rows and hidden layers in the input region; a reader's gate and up outputs,
// down outputs, SwiGLU stage, bias rows, the hubs' arrival and downs-done counters and every worker's ready flags in
// the output region.
constexpr uint32_t moe_input_addr = TT_EP32_INPUT_ADDR;
constexpr uint32_t moe_hidden_addr = moe_input_addr + TT_EP32_READER_BLOCKS * moe_expert_bytes;
constexpr uint32_t moe_gate_addr = TT_EP32_OUTPUT_ADDR;
constexpr uint32_t moe_down_addr = moe_gate_addr + 2u * TT_EP32_MAX_UNITS * TT_EP32_EXPERT_BLOCKS * moe_tile;
constexpr uint32_t moe_stage_addr = moe_down_addr + TT_EP32_MAX_UNITS * TT_EP32_EXPERT_BLOCKS * moe_tile;
constexpr uint32_t moe_bias_addr = moe_stage_addr + TT_EP32_EXPERT_BLOCKS * moe_tile;
constexpr uint32_t moe_bias_bytes = 3u * TT_EP32_MAX_UNITS * TT_MVMUL_TILE_DIM * sizeof(uint16_t);
constexpr uint32_t moe_count_addr = moe_bias_addr + moe_bias_bytes;
constexpr uint32_t moe_count_bytes = TT_EP32_CHIP_EXPERTS * TT_EP32_FLAG_STRIDE;
constexpr uint32_t moe_downs_addr = moe_count_addr + moe_count_bytes;
constexpr uint32_t moe_ready_addr = moe_downs_addr + moe_count_bytes;
constexpr uint32_t moe_ready_bytes = TT_EP32_CHIP_EXPERTS * TT_EP32_FLAG_STRIDE;
constexpr uint32_t moe_input_ready_addr = moe_ready_addr + moe_ready_bytes;
// The end of every MoE broadcast in the input region.
constexpr uint32_t moe_input_end = moe_hidden_addr + TT_EP32_READER_BLOCKS * moe_expert_bytes;
static_assert(moe_input_end <= TT_EP32_INPUT_END);
static_assert(moe_input_ready_addr + moe_ready_bytes <= TT_EP32_OUTPUT_END);
// Each expert's spilled pairs (TtEp32PickJob spill_addr), in DRAM past every other region.
constexpr uint32_t moe_spill_dram = 0xF0000000u;
static_assert(moe_spill_dram + uint64_t(TT_EP32_CHIP_EXPERTS) * TT_EP32_EXPERT_SLOTS * TT_EP32_PAIR_BYTES <=
              0x100000000ull);
// Each reader's down outputs of an expert's rounds but its last (TtEp32MoeJob rounds_addr), in its channel past the
// spills, a range a reader: at most TT_EP32_EXPERT_ROWS tokens a strip.
constexpr uint32_t moe_rounds_dram = 0xF8000000u;
constexpr uint32_t moe_rounds_bytes = TT_EP32_EXPERT_ROWS / TT_EP32_TOKEN_BLOCK * TT_EP32_MAX_UNITS * moe_tile;
static_assert(moe_spill_dram + uint64_t(TT_EP32_CHIP_EXPERTS) * TT_EP32_EXPERT_SLOTS * TT_EP32_PAIR_BYTES <=
                  moe_rounds_dram &&
              moe_rounds_dram + uint64_t(ep32_readers_per_channel) * moe_rounds_bytes <= 0x100000000ull);
// A reader's strip ring (TtEp32MoeJob stage_slot), from the image's end.
constexpr uint32_t moe_ring_addr = TT_EP32_IMAGE_END;
static_assert(moe_ring_addr + TT_EP32_MOE_STAGES * TT_BFP8_STRIP_BYTES <= TT_EP32_ROWS_ADDR);

// An expert's matrices, each 180 BFP8 strips of 16 rows with 16 bf16 biases per strip.
enum MoeMatrix : uint32_t {
    moe_gate,
    moe_up,
    moe_down,
    moe_matrices
};

struct MoeWeights {
    std::array<std::array<std::vector<uint8_t>, moe_matrices>, TT_EP32_CHIP_EXPERTS> strips;
    std::array<std::array<std::vector<uint16_t>, moe_matrices>, TT_EP32_CHIP_EXPERTS> bias;
    std::array<std::vector<uint16_t>, TT_EP32_CHIP_EXPERTS> rows;  // tokens x 2880 bf16
    std::array<std::vector<uint16_t>, TT_EP32_CHIP_EXPERTS> input; // the rows in one block of pairs
};

MoeWeights moe_weights(uint32_t tokens, uint32_t seed) {
    std::mt19937 random(seed);
    Ep32Normal normal(random, 1.0f);
    MoeWeights w;
    for (uint32_t e = 0; e < TT_EP32_CHIP_EXPERTS; ++e) {
        for (uint32_t m = 0; m < moe_matrices; ++m) {
            w.strips[e][m].resize(size_t(moe_chunks) * TT_BFP8_STRIP_BYTES);
            for (uint32_t s = 0; s < moe_chunks; ++s) {
                ep32_random_bfp8_strip(random, w.strips[e][m].data() + size_t(s) * TT_BFP8_STRIP_BYTES);
            }
            w.bias[e][m].resize(size_t(moe_chunks) * TT_MVMUL_TILE_DIM);
            for (uint16_t &b : w.bias[e][m]) {
                b = fp32_to_bf16(normal());
            }
        }
        w.rows[e].resize(size_t(tokens) * TT_GPT_OSS_DIM);
        for (uint16_t &x : w.rows[e]) {
            x = fp32_to_bf16(normal());
        }
        w.input[e] = ep32_pair_input(w.rows[e], tokens, TT_MVMUL_K_TILES);
    }
    return w;
}

// Strip s of matrix m against one token's SrcB values, onto its bias, as the packer leaves it.
void moe_strip_expected(const MoeWeights &w, uint32_t e, uint32_t m, uint32_t s, const uint32_t *b_values,
                        uint16_t *output) {
    ep32_strip_onto_bias(w.strips[e][m].data() + size_t(s) * TT_BFP8_STRIP_BYTES,
                         w.bias[e][m].data() + size_t(s) * TT_MVMUL_TILE_DIM, b_values, 1u, output);
}

// The proxy's hidden layer and down outputs of expert e for one token's 2880 bf16 values.
void moe_token_expected(const MoeWeights &w, uint32_t e, const uint16_t *token, uint16_t *hidden, uint16_t *down) {
    std::vector<uint32_t> b_values(TT_GPT_OSS_DIM);
    ep32_bf16_b_values(token, b_values.data());
    for (uint32_t s = 0; s < moe_chunks; ++s) {
        uint16_t gate[TT_MVMUL_TILE_DIM], up[TT_MVMUL_TILE_DIM];
        moe_strip_expected(w, e, moe_gate, s, b_values.data(), gate);
        moe_strip_expected(w, e, moe_up, s, b_values.data(), up);
        for (uint32_t i = 0; i < TT_MVMUL_TILE_DIM; ++i) {
            hidden[s * TT_MVMUL_TILE_DIM + i] = device_swiglu_sfpu_bf16(bf16_to_fp32(gate[i]), bf16_to_fp32(up[i]));
        }
    }
    ep32_bf16_b_values(hidden, b_values.data());
    for (uint32_t s = 0; s < moe_chunks; ++s) {
        uint16_t *out = down + s * TT_MVMUL_TILE_DIM;
        moe_strip_expected(w, e, moe_down, s, b_values.data(), out);
        for (uint32_t i = 0; i < TT_MVMUL_TILE_DIM; ++i) {
            if ((out[i] & 0x7F80u) == 0x7F80u) {
                throw std::runtime_error("MoE bench: the proxy's down output is not finite, so it cannot check the "
                                         "device");
            }
        }
    }
}

// The proxy's hidden layers and down outputs per expert, [token][2880] each.
struct MoeExpected {
    std::array<std::vector<uint16_t>, TT_EP32_CHIP_EXPERTS> hidden, down;
};

MoeExpected moe_expected(const MoeWeights &w, uint32_t tokens) {
    MoeExpected x;
    for (uint32_t e = 0; e < TT_EP32_CHIP_EXPERTS; ++e) {
        x.hidden[e].resize(size_t(tokens) * TT_GPT_OSS_DIM);
        x.down[e].resize(size_t(tokens) * TT_GPT_OSS_DIM);
        for (uint32_t t = 0; t < tokens; ++t) {
            const size_t at = size_t(t) * TT_GPT_OSS_DIM;
            moe_token_expected(w, e, w.rows[e].data() + at, x.hidden[e].data() + at, x.down[e].data() + at);
        }
    }
    return x;
}

// A reader's share: its gate/up units and down strips, as (expert, chunk).
struct MoeShare {
    std::vector<std::pair<uint32_t, uint32_t>> units, downs;
};

// The shares of `readers` readers streaming experts first_expert to first_expert + experts - 1.
std::vector<MoeShare> moe_shares(size_t readers, uint32_t first_expert, uint32_t experts) {
    std::vector<MoeShare> shares(readers);
    const uint32_t count = experts * moe_chunks;
    for (uint32_t i = 0; i < count; ++i) {
        shares[i % readers].units.push_back({first_expert + i / moe_chunks, i % moe_chunks});
    }
    const auto strips = [](const MoeShare &s) { return 2u * s.units.size() + s.downs.size(); };
    for (uint32_t i = 0; i < count; ++i) {
        const auto least = std::min_element(
            shares.begin(), shares.end(), [&](const MoeShare &a, const MoeShare &b) { return strips(a) < strips(b); });
        least->downs.push_back({first_expert + i / moe_chunks, i % moe_chunks});
    }
    for (const MoeShare &s : shares) {
        if (s.units.size() > TT_EP32_MAX_UNITS || s.downs.size() > TT_EP32_MAX_UNITS) {
            throw std::runtime_error("MoE bench: " + std::to_string(readers) + " readers leave one more than " +
                                     std::to_string(TT_EP32_MAX_UNITS) + " units or down strips");
        }
    }
    return shares;
}

// Appends the 16 biases of strip s of matrix m of expert e to `rows` (TtEp32MoeJob stage_addr).
void add_moe_bias_row(const MoeWeights &w, uint32_t e, uint32_t m, uint32_t s, std::vector<uint16_t> &rows) {
    rows.insert(rows.end(), w.bias[e][m].begin() + size_t(s) * TT_MVMUL_TILE_DIM,
                w.bias[e][m].begin() + size_t(s + 1u) * TT_MVMUL_TILE_DIM);
}

// Each reader's down outputs, and each hidden layer at hidden[e] (a reader of its group and its address there),
// against the proxy, `blocks` blocks per expert.
void check_moe(TtSimApi &api, size_t chip, const std::vector<uint32_t> &coords, const std::vector<MoeShare> &shares,
               const std::array<std::pair<uint32_t, uint32_t>, TT_EP32_CHIP_EXPERTS> &hidden_at, uint32_t blocks,
               const MoeExpected &want, const std::array<uint32_t, TT_EP32_CHIP_EXPERTS> &tokens, size_t &checked) {
    constexpr uint32_t block = TT_EP32_TOKEN_BLOCK;
    const auto mismatch = [&](const std::string &what, uint32_t e, uint32_t t, size_t i, uint16_t got, uint16_t value) {
        return std::runtime_error("MoE bench: chip " + std::to_string(chip) + " expert " + std::to_string(e) + " " +
                                  what + " token " + std::to_string(t) + " value " + std::to_string(i) + " is " +
                                  std::to_string(bf16_to_fp32(got)) + ", the proxy has " +
                                  std::to_string(bf16_to_fp32(value)));
    };
    for (uint32_t e = 0; e < TT_EP32_CHIP_EXPERTS; ++e) {
        std::vector<uint16_t> hidden(blocks * moe_expert_bytes / sizeof(uint16_t));
        read_tile_bytes(api, chip, hidden_at[e].first, hidden_at[e].second, hidden.data(), blocks * moe_expert_bytes);
        const std::vector<uint16_t> layout = ep32_input(want.hidden[e], tokens[e], TT_EP32_K_TILES);
        for (uint32_t t = 0; t < tokens[e]; ++t) {
            for (size_t i = 0; i < TT_GPT_OSS_DIM; ++i) {
                const size_t at =
                    ((t / block * TT_EP32_K_TILES + i / TT_MVMUL_TILE_DIM) * block + t % block) * TT_MVMUL_TILE_DIM +
                    i % TT_MVMUL_TILE_DIM;
                if (hidden[at] != layout[at]) {
                    throw mismatch("hidden", e, t, i, hidden[at], layout[at]);
                }
            }
            checked += TT_GPT_OSS_DIM;
        }
    }
    for (size_t r = 0; r < coords.size(); ++r) {
        const MoeShare &share = shares[r];
        std::vector<uint16_t> down(share.downs.size() * blocks * moe_tile / sizeof(uint16_t));
        read_tile_bytes(api, chip, coords[r], moe_down_addr, down.data(), down.size() * sizeof(uint16_t));
        for (size_t d = 0; d < share.downs.size(); ++d) {
            const auto [e, s] = share.downs[d];
            for (uint32_t t = 0; t < tokens[e]; ++t) {
                for (uint32_t i = 0; i < TT_MVMUL_TILE_DIM; ++i) {
                    const uint16_t got = down[((d * blocks + t / block) * block + t % block) * TT_MVMUL_TILE_DIM + i];
                    const uint16_t value = want.down[e][size_t(t) * TT_GPT_OSS_DIM + s * TT_MVMUL_TILE_DIM + i];
                    if (got != value) {
                        throw mismatch("down", e, t, s * TT_MVMUL_TILE_DIM + i, got, value);
                    }
                }
                checked += TT_MVMUL_TILE_DIM;
            }
        }
    }
}

// A chip's MoE roles, none of them `reserved`: the DRAM readers in `groups` groups, each a band of the chip's rows
// streaming its share of the experts, expert e in group e / (TT_EP32_CHIP_EXPERTS / groups); each expert's hub, in
// its group's band, broadcasts its tokens and hidden layer to the band. A group's workers keep its experts' tokens,
// hidden layers and flags by slot (e % the group's experts), so a reader holds only its group's experts, each in
// `blocks` blocks of tokens. One group is every reader taking units of every expert, the hubs broadcasting to every
// worker. Expert e's spilled pairs go to DRAM channel 2e + 1 (moe_spill_at).
struct MoeChip {
    uint32_t blocks = 0;
    std::vector<DramReader> readers;
    std::vector<MoeShare> shares;
    std::vector<uint32_t> reader_coords;
    std::vector<uint32_t> reader_base; // The first expert of the reader's group.
    std::array<uint32_t, TT_EP32_CHIP_EXPERTS> hubs{}, slot{}, band_rect{}, band_tiles{}, spill_coord{};
    uint32_t rect = 0, tiles = 0; // Every worker of the chip.
    uint32_t token_stage = 0;     // Where the hubs stage single tokens (TtEp32HubJob tokens_from); 0 for pairs.
};

// `workers` in `groups` bands of whole rows, each with about as many workers, in their order.
std::vector<std::vector<TensixWorker>> moe_bands(const std::vector<TensixWorker> &workers, uint32_t groups) {
    std::map<uint32_t, size_t> rows; // Workers per row.
    for (const TensixWorker &w : workers) {
        ++rows[w.coord >> 6];
    }
    std::map<uint32_t, uint32_t> band; // By row.
    size_t seen = 0;
    uint32_t b = 0;
    for (const auto &[row, count] : rows) {
        band[row] = b;
        seen += count;
        b += b + 1u < groups && seen * groups >= (b + 1u) * workers.size();
    }
    if (b + 1u != groups) {
        throw std::runtime_error("MoE: " + std::to_string(rows.size()) + " rows make no " + std::to_string(groups) +
                                 " bands");
    }
    std::vector<std::vector<TensixWorker>> bands(groups);
    for (const TensixWorker &w : workers) {
        bands[band.at(w.coord >> 6)].push_back(w);
    }
    return bands;
}

MoeChip plan_moe_chip(const std::vector<TensixWorker> &workers, const std::vector<uint32_t> &reserved,
                      const std::vector<uint32_t> &no_hub, uint32_t groups, uint32_t blocks) {
    if (groups == 0 || TT_EP32_CHIP_EXPERTS % groups || ep32_readers_per_channel % groups) {
        throw std::runtime_error("MoE: " + std::to_string(groups) + " groups do not divide " +
                                 std::to_string(TT_EP32_CHIP_EXPERTS) + " experts and " +
                                 std::to_string(ep32_readers_per_channel) + " readers per channel");
    }
    if (blocks == 0 || blocks > TT_EP32_EXPERT_BLOCKS ||
        TT_EP32_CHIP_EXPERTS / groups * blocks > TT_EP32_READER_BLOCKS) {
        throw std::runtime_error("MoE: a reader holds " + std::to_string(TT_EP32_READER_BLOCKS) +
                                 " blocks of tokens, so " + std::to_string(groups) + " groups take at most " +
                                 std::to_string(TT_EP32_READER_BLOCKS * groups / TT_EP32_CHIP_EXPERTS) +
                                 " blocks per expert, not " + std::to_string(blocks));
    }
    MoeChip m;
    m.blocks = blocks;
    std::tie(m.rect, m.tiles) = ep32_worker_rect(workers);
    const uint32_t experts = TT_EP32_CHIP_EXPERTS / groups, per_channel = ep32_readers_per_channel / groups;
    const std::vector<std::vector<TensixWorker>> bands = moe_bands(workers, groups);
    for (uint32_t g = 0; g < groups; ++g) {
        std::vector<TensixWorker> unreserved;
        std::copy_if(bands[g].begin(), bands[g].end(), std::back_inserter(unreserved),
                     [&](const TensixWorker &w) { return !ep32_holds(reserved, w.coord); });
        const auto [rect, tiles] = groups == 1u ? std::pair{m.rect, m.tiles} : ep32_worker_rect(bands[g]);
        const std::vector<DramReader> readers = assign_dram_readers(unreserved, per_channel, false);
        const std::vector<MoeShare> shares = moe_shares(readers.size(), g * experts, experts);
        std::vector<uint32_t> coords;
        for (size_t r = 0; r < readers.size(); ++r) {
            coords.push_back(unreserved[readers[r].worker].coord);
            m.readers.push_back(readers[r]);
            m.readers.back().index += g * per_channel;
            m.shares.push_back(shares[r]);
            m.reader_coords.push_back(coords.back());
            m.reader_base.push_back(g * experts);
        }
        for (uint32_t e = g * experts; e < (g + 1u) * experts; ++e) {
            const auto on = std::find_if(readers.begin(), readers.end(),
                                         [&](const DramReader &r) { return r.channel == 2u * e + 1u; });
            if (on == readers.end()) {
                throw std::runtime_error("MoE: group " + std::to_string(g) + " has no reader on DRAM channel " +
                                         std::to_string(2u * e + 1u) + " for expert " + std::to_string(e) + "'s spill");
            }
            m.spill_coord[e] = on->endpoint.coord;
        }
        uint32_t e = g * experts;
        for (const TensixWorker &w : unreserved) {
            if (e < (g + 1u) * experts && !ep32_holds(coords, w.coord) && !ep32_holds(no_hub, w.coord)) {
                m.hubs[e] = w.coord;
                m.slot[e] = e % experts;
                m.band_rect[e] = rect;
                m.band_tiles[e] = tiles;
                ++e;
            }
        }
        if (e < (g + 1u) * experts) {
            throw std::runtime_error("MoE needs " + std::to_string(experts) + " workers besides group " +
                                     std::to_string(g) + "'s DRAM readers for its hubs");
        }
    }
    return m;
}

// Expert e's tokens or hidden layer from the start of their region on its group's workers.
uint32_t moe_slot_offset(const MoeChip &m, uint32_t e) {
    return m.slot[e] * m.blocks * moe_expert_bytes;
}

// Where expert e's spilled pairs go in DRAM (TtEp32PickJob spill_addr).
uint32_t moe_spill_at(uint32_t e) {
    return moe_spill_dram + e * TT_EP32_EXPERT_SLOTS * TT_EP32_PAIR_BYTES;
}

// A reader of expert e's group.
uint32_t moe_group_reader(const MoeChip &m, uint32_t e) {
    const uint32_t base = e - m.slot[e];
    return m.reader_coords[size_t(std::find(m.reader_base.begin(), m.reader_base.end(), base) - m.reader_base.begin())];
}

// Where the readers send each token's down outputs (TtEp32MoeJob rows_coord): coord 0 keeps them. Past one wave
// (add_moe_rows) the MoE job sends none itself: a rows job a wave after it sends that wave's
// (TT_EP32_KIND_MOE_ROWS), the first's table flag `nonce`. With `staged` the MoE job leaves an expert's rounds but its
// last in DRAM for them (moe_rounds_dram).
struct MoeRows {
    uint32_t coord, count_addr;
    uint32_t waves = 1, nonce = 0;
    bool staged = false;
};

// Each reader's strips of layer `layer` in DRAM, in the order it streams them; they stay there for every launch.
void write_moe_strips(TtSimApi &api, size_t chip, const MoeChip &m, const MoeWeights &w, uint32_t layer) {
    for (size_t r = 0; r < m.readers.size(); ++r) {
        const DramReader &reader = m.readers[r];
        size_t i = 0;
        const auto stream = [&](uint32_t e, uint32_t mat, uint32_t s) {
            write_tile_bytes(api, chip, reader.endpoint.coord, ep32_strip_addr(reader, i++, layer),
                             w.strips[e][mat].data() + size_t(s) * TT_BFP8_STRIP_BYTES, TT_BFP8_STRIP_BYTES);
        };
        for (const auto &[e, s] : m.shares[r].units) {
            stream(e, moe_gate, s);
            stream(e, moe_up, s);
        }
        for (const auto &[e, s] : m.shares[r].downs) {
            stream(e, moe_down, s);
        }
    }
}

// Chip expert e's spill stats on its hub (TtEp32SpillJob stats_addr).
constexpr uint32_t moe_spill_stats_addr(uint32_t e) {
    return ep32_counter(Ep32Counter(ep32_counter_spill + e));
}

// A launch's spill stats (TtEp32SpillJob stats_addr): every expert's rounds past the first, and the most pairs one
// took.
struct MoeSpillStats {
    uint32_t rounds = 0, most_pairs = 0;
};

// Zeroes chip `chip`'s spill stats, before any worker runs.
void clear_moe_spill_stats(TtSimApi &api, size_t chip, const MoeChip &m) {
    const std::array<uint32_t, 2> none{};
    for (uint32_t e = 0; e < TT_EP32_CHIP_EXPERTS; ++e) {
        write_tile_bytes(api, chip, m.hubs[e], moe_spill_stats_addr(e), none.data(), sizeof(none));
    }
}

// Chip `chip`'s spill stats onto `stats`.
void add_moe_spill_stats(TtSimApi &api, size_t chip, const MoeChip &m, MoeSpillStats &stats) {
    for (uint32_t e = 0; e < TT_EP32_CHIP_EXPERTS; ++e) {
        std::array<uint32_t, 2> words;
        read_tile_bytes(api, chip, m.hubs[e], moe_spill_stats_addr(e), words.data(), sizeof(words));
        stats.rounds += words[0];
        stats.most_pairs = std::max(stats.most_pairs, words[1]);
    }
}

// Expert e's spill job on its hub (TtEp32SpillJob).
TtEp32SpillJob moe_spill_job(const MoeChip &m, uint32_t e, uint32_t nonce) {
    TtEp32SpillJob job{};
    job.nonce = nonce;
    job.kind = TT_EP32_KIND_SPILL;
    job.pairs = m.blocks * TT_EP32_TOKEN_BLOCK / 2u;
    job.spill_coord = m.spill_coord[e];
    job.spill_addr = moe_spill_at(e);
    job.token_addr = moe_input_addr + moe_slot_offset(m, e);
    job.token_ready_addr = moe_input_ready_addr + m.slot[e] * TT_EP32_FLAG_STRIDE;
    job.chunks = moe_chunks;
    job.count_addr = moe_count_addr + m.slot[e] * TT_EP32_FLAG_STRIDE;
    job.downs = uint32_t(std::count_if(m.shares.begin(), m.shares.end(), [&](const MoeShare &s) {
        return std::any_of(s.downs.begin(), s.downs.end(), [&](const auto &d) { return d.first == e; });
    }));
    job.downs_addr = moe_downs_addr + m.slot[e] * TT_EP32_FLAG_STRIDE;
    job.hidden_addr = moe_hidden_addr + moe_slot_offset(m, e);
    job.hidden_ready_addr = moe_ready_addr + m.slot[e] * TT_EP32_FLAG_STRIDE;
    job.rect = m.band_rect[e];
    job.tiles = m.band_tiles[e];
    job.stats_addr = moe_spill_stats_addr(e);
    job.tokens_from = m.token_stage;
    return job;
}

// Each reader's biases and job for layer `layer`, and each hub's hidden-layer and spill jobs, into `programs`; the
// caller writes the strips (write_moe_strips), the experts' tokens and their ready flags.
void load_moe_chip(TtSimApi &api, size_t chip, const MoeChip &m, const MoeWeights &w, uint32_t nonce,
                   const MoeRows &rows, uint32_t layer, Ep32Programs &programs) {
    const std::vector<uint8_t> zeros(moe_count_bytes);
    for (size_t r = 0; r < m.readers.size(); ++r) {
        const DramReader &reader = m.readers[r];
        const MoeShare &share = m.shares[r];
        const uint32_t coord = m.reader_coords[r];
        hold_ep32_worker(api, chip, coord);
        TtEp32MoeJob job{};
        job.nonce = nonce;
        job.kind = TT_EP32_KIND_MOE;
        job.weight_coord = reader.endpoint.coord;
        job.weight_addr = ep32_strip_addr(reader, 0, layer);
        job.weight_stride = ep32_strip_stride;
        job.units = uint32_t(share.units.size());
        job.downs = uint32_t(share.downs.size());
        job.input_addr = moe_input_addr;
        job.gate_addr = moe_gate_addr;
        job.hidden_addr = moe_hidden_addr;
        job.count_addr = moe_count_addr;
        job.ready_addr = moe_ready_addr;
        job.down_addr = moe_down_addr;
        job.stage_addr = moe_stage_addr;
        job.input_ready_addr = moe_input_ready_addr;
        job.rows_addr = TT_EP32_ROWS_ADDR;
        job.rows_ready_addr = TT_EP32_ROWS_READY_ADDR;
        job.rows_coord = rows.coord;
        job.rows_count_addr = rows.count_addr;
        if (rows.staged) {
            job.rounds_coord = reader.endpoint.coord;
            job.rounds_addr = moe_rounds_dram + reader.index * moe_rounds_bytes;
        }
        job.stages = TT_EP32_MOE_STAGES;
        for (uint32_t b = 0; b < TT_EP32_MOE_STAGES; ++b) {
            job.stage_slot[b] = moe_ring_addr + b * TT_BFP8_STRIP_BYTES;
        }
        job.expert_base = m.reader_base[r];
        job.blocks = m.blocks;
        job.bias_addr = moe_bias_addr;
        job.downs_addr = moe_downs_addr;
        for (uint32_t e = 0; e < TT_EP32_CHIP_EXPERTS; ++e) {
            if (e - m.slot[e] == job.expert_base) {
                job.hub[m.slot[e]] = m.hubs[e];
            }
        }
        // The bias rows, every unit's gate strip's and then their up strips', and the down strips'.
        std::vector<uint16_t> biases;
        for (uint32_t up = 0; up < 2u; ++up) {
            for (uint32_t u = 0; u < job.units; ++u) {
                const auto [e, s] = share.units[u];
                job.unit_expert[u] = m.slot[e];
                job.unit_chunk[u] = s;
                add_moe_bias_row(w, e, up ? moe_up : moe_gate, s, biases);
            }
        }
        for (uint32_t d = 0; d < job.downs; ++d) {
            const auto [e, s] = share.downs[d];
            job.down_expert[d] = m.slot[e];
            job.down_strip[d] = s;
            add_moe_bias_row(w, e, moe_down, s, biases);
        }
        add_ep32_load(programs, coord, moe_bias_addr, biases.data(), uint32_t(biases.size() * sizeof(uint16_t)));
        write_tile_bytes(api, chip, coord, moe_ready_addr, zeros.data(), moe_ready_bytes);
        add_ep32_job(programs, coord, job);
    }
    for (uint32_t e = 0; e < TT_EP32_CHIP_EXPERTS; ++e) {
        hold_ep32_worker(api, chip, m.hubs[e]);
        write_tile_bytes(api, chip, m.hubs[e], moe_count_addr, zeros.data(), moe_count_bytes);
        write_tile_bytes(api, chip, m.hubs[e], moe_downs_addr, zeros.data(), moe_count_bytes);
        TtEp32HubJob job{};
        job.nonce = nonce;
        job.kind = TT_EP32_KIND_HUB;
        job.count = moe_chunks;
        job.count_addr = moe_count_addr + m.slot[e] * TT_EP32_FLAG_STRIDE;
        job.data_addr = moe_hidden_addr + moe_slot_offset(m, e);
        job.dst_addr = job.data_addr;
        job.bytes = moe_expert_bytes;
        job.units_addr = moe_input_ready_addr + m.slot[e] * TT_EP32_FLAG_STRIDE + 4u;
        job.max_units = m.blocks;
        job.per_unit = TT_EP32_TOKEN_BLOCK / 2u;
        job.both_nocs = 1u;
        job.parts = 1u;
        job.ready_flags = 1u;
        job.reserve = 1u;
        job.ready_addr = moe_ready_addr + m.slot[e] * TT_EP32_FLAG_STRIDE;
        job.rect = m.band_rect[e];
        job.tiles = m.band_tiles[e];
        add_ep32_job(programs, m.hubs[e], job);
        add_ep32_job(programs, m.hubs[e], moe_spill_job(m, e, nonce));
    }
}

// Each reader's rows job a wave (`rows`, past one wave) into `programs`, after its MoE job in `moe`, which sends none
// (its rows_coord 0): a launch's next image once the chip's MoE is done (TtEp32MoeJob done_coord).
void add_moe_rows(Ep32Programs &programs, const Ep32Programs &moe, const MoeChip &m, const MoeRows &rows) {
    for (uint32_t coord : m.reader_coords) {
        const std::vector<uint8_t> &bytes = moe.at(coord).jobs.back();
        TtEp32MoeJob each;
        if (bytes.size() != sizeof(each)) {
            throw std::runtime_error("MoE: reader " + std::to_string(coord) + "'s last job is not its MoE job");
        }
        std::memcpy(&each, bytes.data(), sizeof(each));
        if (each.kind != TT_EP32_KIND_MOE || each.rows_coord) {
            throw std::runtime_error("MoE: reader " + std::to_string(coord) + "'s MoE job sends rows itself");
        }
        each.kind = TT_EP32_KIND_MOE_ROWS;
        each.nonce = rows.nonce;
        each.rows_coord = rows.coord;
        each.rows_count_addr = rows.count_addr;
        each.done_coord = 0u;
        add_ep32_job(programs, coord, each);
        loop_ep32_job(programs, coord, rows.waves,
                      {ep32_wave_patch(offsetof(TtEp32MoeJob, nonce), TT_EP32_PATCH_NONCE, 1u)}, false);
    }
}

// Where each expert's hidden layer lands: a reader of its group, and the address there.
std::array<std::pair<uint32_t, uint32_t>, TT_EP32_CHIP_EXPERTS> moe_hidden_at(const MoeChip &m) {
    std::array<std::pair<uint32_t, uint32_t>, TT_EP32_CHIP_EXPERTS> at;
    for (uint32_t e = 0; e < TT_EP32_CHIP_EXPERTS; ++e) {
        at[e] = {moe_group_reader(m, e), moe_hidden_addr + moe_slot_offset(m, e)};
    }
    return at;
}

// Each expert's blocks of tokens on every reader of its group, and their ready flags with its `pairs`, as its hub sends
// them (TtEp32HubJob) and keeps them for the hidden layer's broadcast.
void write_moe_inputs(TtSimApi &api, size_t chip, const MoeChip &m, const MoeWeights &w,
                      const std::array<uint32_t, TT_EP32_CHIP_EXPERTS> &pairs, uint32_t nonce) {
    for (uint32_t e = 0; e < TT_EP32_CHIP_EXPERTS; ++e) {
        const std::array<uint32_t, 4> record{nonce, pairs[e], 0u, 0u};
        write_tile_bytes(api, chip, m.hubs[e], moe_input_ready_addr + m.slot[e] * TT_EP32_FLAG_STRIDE, record.data(),
                         TT_EP32_FLAG_STRIDE);
    }
    for (size_t r = 0; r < m.reader_coords.size(); ++r) {
        const uint32_t coord = m.reader_coords[r];
        std::vector<uint32_t> ready(moe_ready_bytes / sizeof(uint32_t), 0u);
        for (uint32_t e = 0; e < TT_EP32_CHIP_EXPERTS; ++e) {
            if (e - m.slot[e] == m.reader_base[r]) {
                write_tile_bytes(api, chip, coord, moe_input_addr + moe_slot_offset(m, e), w.input[e].data(),
                                 w.input[e].size() * sizeof(uint16_t));
                ready[m.slot[e] * TT_EP32_FLAG_STRIDE / 4u] = nonce;
                ready[m.slot[e] * TT_EP32_FLAG_STRIDE / 4u + 1u] = pairs[e];
            }
        }
        write_tile_bytes(api, chip, coord, moe_input_ready_addr, ready.data(), moe_ready_bytes);
    }
}

// Where every chip's MoE readers spent the job (TtEp32MoeJob's profile), in us from each chip's start, over all
// readers: when their tokens were there, how long they waited for tokens and for hidden layers, and when they ended.
void print_moe_profile(TtSimApi &api, const std::vector<std::vector<uint32_t>> &readers,
                       const std::vector<Ep32Programs> &programs, const std::vector<uint32_t> &starts, double mhz) {
    std::vector<double> tokens, token_wait, gate_up_done, hidden, hidden_wait, between, ends;
    std::vector<double> chip_first_strip, chip_last_token, chip_last_end;
    std::string slowest;
    double slowest_end = 0;
    for (size_t chip = 0; chip < readers.size(); ++chip) {
        const auto us = [&](uint32_t t) { return double(int32_t(t - starts[chip])) / mhz; };
        const size_t first = ends.size();
        double first_strip = 1e9;
        for (uint32_t coord : readers[chip]) {
            const std::vector<std::vector<uint8_t>> &jobs = programs[chip].at(coord).jobs;
            const std::vector<uint32_t> job_ends = read_ep32_ends(api, chip, coord, jobs.size());
            for (size_t i = 0; i < jobs.size(); ++i) {
                TtEp32MoeJob job{};
                std::memcpy(&job, jobs[i].data(), sizeof(job));
                if (job.kind != TT_EP32_KIND_MOE) {
                    continue;
                }
                const uint32_t strips = 2u * job.units + job.downs;
                std::vector<uint32_t> p(2u * strips);
                read_tile_bytes(api, chip, coord, TT_EP32_PROFILE_ADDR, p.data(), p.size() * sizeof(uint32_t));
                double waited[2] = {0, 0}, gaps = 0;
                for (uint32_t k = 0; k < strips; ++k) {
                    waited[k >= 2u * job.units] += us(p[2u * k + 1u]) - us(p[2u * k]);
                    gaps += k ? us(p[2u * k]) - us(p[2u * k - 1u]) : 0.0;
                }
                tokens.push_back(us(p[1]));
                first_strip = std::min(first_strip, us(p[0]));
                token_wait.push_back(waited[0]);
                hidden_wait.push_back(waited[1]);
                between.push_back(gaps);
                if (job.downs) {
                    gate_up_done.push_back(us(p[4u * job.units]));
                    hidden.push_back(us(p[4u * job.units + 1u]));
                }
                ends.push_back(us(job_ends[i]));
                if (ends.back() <= slowest_end) {
                    continue;
                }
                slowest_end = ends.back();
                slowest = worker_name(chip, coord) + ", " + std::to_string(job.units) + " units and " +
                          std::to_string(job.downs) + " downs; strips landed / ready:";
                for (uint32_t k = 0; k < strips; ++k) {
                    char text[32];
                    std::snprintf(text, sizeof(text), " %.1f/%.1f", us(p[2u * k]), us(p[2u * k + 1u]));
                    slowest += text;
                }
            }
        }
        chip_first_strip.push_back(first_strip);
        chip_last_token.push_back(*std::max_element(tokens.begin() + std::ptrdiff_t(first), tokens.end()));
        chip_last_end.push_back(*std::max_element(ends.begin() + std::ptrdiff_t(first), ends.end()));
    }
    std::printf("MoE readers (%zu), from each chip's start:\n", ends.size());
    std::printf("  tokens there: %s\n", xfer_spread(tokens).c_str());
    std::printf("  waiting for tokens: %s\n", xfer_spread(token_wait).c_str());
    std::printf("  gate/up done (first down strip landed): %s\n", xfer_spread(gate_up_done).c_str());
    std::printf("  hidden layer there: %s\n", xfer_spread(hidden).c_str());
    std::printf("  waiting for hidden layers: %s\n", xfer_spread(hidden_wait).c_str());
    std::printf("  between strips (compute and DRAM): %s\n", xfer_spread(between).c_str());
    std::printf("  ended: %s\n", xfer_spread(ends).c_str());
    std::printf("  per chip, first strip landed: %s\n", xfer_spread(chip_first_strip).c_str());
    std::printf("  per chip, last reader's tokens there: %s\n", xfer_spread(chip_last_token).c_str());
    std::printf("  per chip, last reader ended: %s\n", xfer_spread(chip_last_end).c_str());
    std::printf("  slowest, %.2f: %s\n", slowest_end, slowest.c_str());
}

// The MoE phase on one chip for `tokens` tokens per expert in `groups` reader groups, their pairs and ready flags
// preset; with `profile`, where its readers spent it.
Ep32Run run_ep32_moe(TtSimApi &api, size_t chip, const std::vector<TensixWorker> &workers, uint32_t tokens,
                     uint32_t groups, double mhz, bool profile) {
    if (tokens == 0 || tokens > TT_EP32_EXPERT_TOKENS) {
        throw std::runtime_error("MoE bench holds 1 to " + std::to_string(TT_EP32_EXPERT_TOKENS) +
                                 " tokens per expert");
    }
    const MoeWeights w = moe_weights(tokens, 2029u);
    const MoeChip m = plan_moe_chip(workers, {}, {}, groups, ep32_block_tokens(tokens) / TT_EP32_TOKEN_BLOCK);
    const uint32_t nonce = ep32_nonce();
    Ep32Programs programs;
    write_moe_strips(api, chip, m, w, 0u);
    load_moe_chip(api, chip, m, w, nonce, MoeRows{0u, 0u}, 0u, programs);
    std::array<uint32_t, TT_EP32_CHIP_EXPERTS> pairs;
    pairs.fill((tokens + 1u) / 2u);
    write_moe_inputs(api, chip, m, w, pairs, nonce);
    Ep32Run run = run_ep32_chip(api, chip, programs, mhz, "MoE bench");
    if (profile) {
        std::vector<std::vector<uint32_t>> readers(chip + 1u);
        std::vector<Ep32Programs> chip_programs(chip + 1u);
        std::vector<uint32_t> starts(chip + 1u);
        readers[chip] = m.reader_coords;
        chip_programs[chip] = programs;
        starts[chip] = run.start;
        print_moe_profile(api, readers, chip_programs, starts, mhz);
    }
    std::array<uint32_t, TT_EP32_CHIP_EXPERTS> counts;
    counts.fill(tokens);
    check_moe(api, chip, m.reader_coords, m.shares, moe_hidden_at(m), m.blocks, moe_expected(w, tokens), counts,
              run.checked);
    return run;
}

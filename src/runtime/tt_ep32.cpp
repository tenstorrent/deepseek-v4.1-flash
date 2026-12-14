// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// EP32's shared host pieces (token layouts, programs of jobs, their start and nonces), and the expert bench (ep32.h):
// one chip's 4 experts, gate/up and down, as BFP8 strips dealt round robin to the DRAM
// bench's readers (8 per channel, nearest endpoints). A channel's readers take turns along it: a reader's strips are
// every 8th strip of the channel from its own index, which streams at the DRAM rate where contiguous ranges per
// reader lose 2-4% (dram-bench --interleave). Every output is checked
// against the device proxy. The overlap bench runs the experts on every chip under the all-to-all (tt_eth.cpp), and
// the matmul probe times the token-block matmul alone, for the experts' BFP8 strips and the attention projections'
// BF16 ones. Included by tt_backend.cpp after tt_dram.cpp.

constexpr uint8_t ep32_program[] = {
#include "ep32.inc"
};

// Whether `values` holds `value`.
template<typename Values, typename Value> bool ep32_holds(const Values &values, const Value &value) {
    return std::find(values.begin(), values.end(), value) != values.end();
}

// Counters that hold their value from one use to the next keep L1 of their own, a 16-byte word each above every role's
// data (tt_ep32_l1.cpp).
enum Ep32Counter : uint32_t {
    ep32_counter_gate, // The qkv producers' arrivals at the attention gate, a counter a wave.
    ep32_counter_gate_end = ep32_counter_gate + TT_EP32_ATTN_WAVES,
    ep32_counter_o_hub = ep32_counter_gate_end, // The mergers' arrivals at the O hub, a counter a wave.
    ep32_counter_o_hub_end = ep32_counter_o_hub + TT_EP32_ATTN_WAVES,
    ep32_counter_o_free = ep32_counter_o_hub_end, // The O workers done with each input buffer, on the O hub.
    ep32_counter_o_free_end = ep32_counter_o_free + 2u,
    ep32_counter_rs8_gather = ep32_counter_o_free_end, // An RS8 piece's producers' arrivals at its gatherer.
    ep32_counter_owner,                                // A norm worker's arrivals (TtEp32NormJob).
    ep32_counter_go,                                   // A transfer's producers' go (TtEp32GateJob), the nonce.
    ep32_counter_qkv_ready,                            // The qkv producers' input landed (the AG8 hub's flag).
    ep32_counter_rs8_go,     // The RS8 gathers' go (TtEp32GateJob), the nonce, on every worker.
    ep32_counter_moe_done,   // The chip's MoE done (TtEp32SizeJob), the nonce, on every worker (TtEp32Layer).
    ep32_counter_landed,     // The chip's workers whose published loads have landed (TtEp32Layer landed_addr).
    ep32_counter_head_ready, // The head's input landed (TtEp32HeadJob ready_addr): a flag per AG8 hub, every worker.
    ep32_counter_head_ready_end = ep32_counter_head_ready + 2u,
    ep32_counter_head_gather = ep32_counter_head_ready_end, // The head reducers' bests gathered (TtEp32TopJob).
    ep32_counter_head_go,                                   // The top job's go (TtEp32GateJob), the nonce.
    ep32_counter_head_done, // The chip's head done (TtEp32TopJob done_addr), the nonce, on every worker (TtEp32Layer).
    ep32_counter_tokens,    // The users' tokens (TtEp32TopJob tokens_addr), which the next step's embedding reads.
    ep32_counter_tokens_end = ep32_counter_tokens + TT_EP32_HEAD_TOKENS,
    ep32_counter_spill = ep32_counter_tokens_end, // A chip expert's spill stats on its hub (TtEp32SpillJob stats_addr).
    ep32_counter_spill_end = ep32_counter_spill + TT_EP32_CHIP_EXPERTS,
    // The sized dispatch's row table (TtEp32SizeJob dispatch) and its flag, on every worker.
    ep32_counter_dispatch_rows = ep32_counter_spill_end,
    ep32_counter_dispatch_rows_end =
        ep32_counter_dispatch_rows + TT_EP32_CHIP_USERS * TT_EP32_TOP_K * sizeof(TtEp32Row) / TT_EP32_FLAG_STRIDE,
    ep32_counter_dispatch_ready = ep32_counter_dispatch_rows_end,
    ep32_counter_rs8_used,     // The norm workers done with a wave's RS8 landings, on its gate (TtEp32GateJob count).
    ep32_counter_routes_free,  // The place job done with a wave's routes (TtEp32PlaceJob free_addr), on the gate.
    ep32_counter_spread_free,  // The norm shards done with the combine's landing (TtEp32SpreadJob free_addr).
    ep32_counter_combine_free, // The combine's landing armed for a wave (TtEp32SizeJob free_addr), on its planner.
    ep32_counter_ag8_free,     // The AG8 hubs' landings armed for a wave (TtEp32HubJob done_addr), on the wave gate.
    ep32_counter_moe_readers,  // The MoE readers done (TtEp32MoeJob done_addr), on the wave gate.
    // AG8's producers' go (TtEp32GateJob), the nonce, on the norm workers: the next wave's would otherwise overwrite
    // the choosers' go before they see it.
    ep32_counter_ag8_go,
    // The combine norm's sums of squares (TtEp32NormJob sums_addr), a record per shard: the next layer's owner norm
    // takes the waves between its waves, and either's next record would overwrite the other's before every shard has
    // read it.
    ep32_counter_combine_sums,
    ep32_counter_combine_sums_end = ep32_counter_combine_sums + TT_EP32_NORM_SHARDS,
    // The head's later inputs landed (TtEp32HeadJob ready_stride), each a flag per AG8 hub, every worker.
    ep32_counter_head_inputs_ready = ep32_counter_combine_sums_end,
    ep32_counter_head_inputs_ready_end = ep32_counter_head_inputs_ready + 2u * (TT_EP32_HEAD_INPUTS - 1u),
    ep32_counter_count = ep32_counter_head_inputs_ready_end,
};
constexpr uint32_t ep32_counters_addr = TT_EP32_OUTPUT_END - 0x1000u;
constexpr uint32_t ep32_counter(Ep32Counter c) {
    return ep32_counters_addr + c * TT_EP32_FLAG_STRIDE;
}
static_assert(ep32_counters_addr + ep32_counter_count * TT_EP32_FLAG_STRIDE <= TT_EP32_OUTPUT_END);

constexpr uint32_t ep32_experts = 4;
constexpr uint32_t ep32_readers_per_channel = 8;
constexpr uint32_t ep32_vector_bytes = TT_GPT_OSS_DIM * sizeof(uint16_t);
// Strips per matrix: gate/up has 2 x 2880 output rows, down 2880, 16 per strip. Group 2e is expert e's gate/up and
// group 2e + 1 its down; both read the expert's token rows.
constexpr uint32_t ep32_group_strips[2] = {2u * TT_GPT_OSS_DIM / TT_MVMUL_TILE_DIM, TT_GPT_OSS_DIM / TT_MVMUL_TILE_DIM};

struct Ep32Weights {
    std::vector<std::vector<uint8_t>> strips; // Per group, its strips.
    std::vector<std::vector<uint16_t>> bias;  // Per group, 16 bf16 per strip.
    std::vector<std::vector<uint16_t>> rows;  // Per expert, its tokens' bf16 rows.
    std::vector<std::vector<uint16_t>> input; // Per expert, the rows as the expert job reads them (ep32_input).
};

// Tokens rounded up to whole blocks of the expert job (ep32.h); the padding rows are zero.
uint32_t ep32_block_tokens(uint32_t tokens) {
    return (tokens + TT_EP32_TOKEN_BLOCK - 1u) / TT_EP32_TOKEN_BLOCK * TT_EP32_TOKEN_BLOCK;
}

// `tokens` bf16 rows of K = 16 k_tiles in the token-block matmul's layout (ep32.h): blocks of 16 tokens, each
// [k_tiles K chunks][16 tokens][16].
std::vector<uint16_t> ep32_input(const std::vector<uint16_t> &rows, uint32_t tokens, uint32_t k_tiles) {
    constexpr uint32_t block = TT_EP32_TOKEN_BLOCK, chunk = TT_MVMUL_TILE_DIM;
    std::vector<uint16_t> input(size_t(ep32_block_tokens(tokens)) * k_tiles * chunk);
    for (uint32_t t = 0; t < tokens; ++t) {
        for (uint32_t k = 0; k < k_tiles; ++k) {
            std::copy_n(rows.begin() + (size_t(t) * k_tiles + k) * chunk, chunk,
                        input.begin() + ((size_t(t / block) * k_tiles + k) * block + t % block) * chunk);
        }
    }
    return input;
}

// The same rows in TT_EP32_INPUT_PAIRS (ep32.h): blocks of 16 tokens, each [8 pairs][k_tiles K chunks][2 tokens][16].
std::vector<uint16_t> ep32_pair_input(const std::vector<uint16_t> &rows, uint32_t tokens, uint32_t k_tiles) {
    constexpr uint32_t chunk = TT_MVMUL_TILE_DIM;
    std::vector<uint16_t> input(size_t(ep32_block_tokens(tokens)) * k_tiles * chunk);
    for (uint32_t t = 0; t < tokens; ++t) {
        for (uint32_t k = 0; k < k_tiles; ++k) {
            std::copy_n(rows.begin() + (size_t(t) * k_tiles + k) * chunk, chunk,
                        input.begin() + ((size_t(t / 2u) * k_tiles + k) * 2u + t % 2u) * chunk);
        }
    }
    return input;
}

// The benches' random bits (splitmix64), seeded once from a std::mt19937: the benches draw hundreds of millions of
// values a launch, which mt19937 and std::normal_distribution take most of the host's setup to make.
struct Ep32Random {
    uint64_t state;
    uint64_t operator()() {
        uint64_t z = (state += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
};

// Normal draws of deviation `sigma`, as the sum of four uniforms (Irwin-Hall), within 3.46 sigma.
struct Ep32Normal {
    Ep32Random bits;
    float sigma;
    Ep32Normal(std::mt19937 &seed, float deviation) : bits{uint64_t(seed()) << 32 | seed()}, sigma(deviation) {}
    float operator()() {
        const uint64_t b = bits();
        const uint32_t sum =
            uint32_t(b & 0xFFFFu) + uint32_t(b >> 16 & 0xFFFFu) + uint32_t(b >> 32 & 0xFFFFu) + uint32_t(b >> 48);
        return (float(sum) * (1.0f / 65536.0f) - 2.0f) * 1.7320508f * sigma;
    }
};

// A random BFP8 strip with exponents near 1 and no negative zeros, so products and sums stay finite.
void ep32_random_bfp8_strip(std::mt19937 &random, uint8_t *strip) {
    Ep32Random bits{uint64_t(random()) << 32 | random()};
    for (uint32_t i = 0; i < TT_BFP8_STRIP_EXP_BYTES; ++i) {
        strip[i] = uint8_t(118u + bits() % 9u);
    }
    for (uint32_t i = TT_BFP8_STRIP_EXP_BYTES; i < TT_BFP8_STRIP_BYTES; i += 8u) {
        uint64_t word = bits();
        for (uint32_t j = 0; j < 8u && i + j < TT_BFP8_STRIP_BYTES; ++j, word >>= 8) {
            // A packed negative zero unpacks as -inf.
            strip[i + j] = uint8_t(word) == 0x80u ? 0u : uint8_t(word);
        }
    }
}

// A random BFP4 strip of `k_tiles` tiles in sections (TT_STRIP_SECTIONS): exponents as ep32_random_bfp8_strip's,
// datums never negative zero.
std::vector<uint8_t> ep32_random_bfp4_strip(Ep32Random bits, uint32_t k_tiles) {
    check_strip_sections(k_tiles);
    constexpr size_t tile_bytes = TT_MVMUL_BFP4_TILE_BYTES;
    const size_t section_bytes = size_t(TT_STRIP_SECTION_K_TILES(k_tiles)) * tile_bytes;
    const size_t exp_bytes = size_t(TT_STRIP_SECTION_K_TILES(k_tiles)) * TT_MVMUL_BFP4_TILE_EXP_BYTES;
    std::vector<uint8_t> strip(size_t(k_tiles) * tile_bytes);
    const auto datum = [&] {
        const uint8_t nibble = uint8_t(bits() & 15u);
        return nibble == 8u ? uint8_t(0u) : nibble;
    };
    for (size_t i = 0; i < strip.size(); ++i) {
        strip[i] = i % section_bytes < exp_bytes ? uint8_t(118u + bits() % 9u) : uint8_t(datum() | datum() << 4);
    }
    return strip;
}

std::vector<uint8_t> ep32_random_bfp4_strip(std::mt19937 &random, uint32_t k_tiles) {
    return ep32_random_bfp4_strip(Ep32Random{uint64_t(random()) << 32 | random()}, k_tiles);
}

// Random BFP8 strips (ep32_random_bfp8_strip), bf16 bias and token rows.
Ep32Weights ep32_weights(uint32_t tokens) {
    std::mt19937 random(2026);
    Ep32Normal normal(random, 1.0f);
    Ep32Weights w;
    for (uint32_t g = 0; g < 2u * ep32_experts; ++g) {
        const uint32_t strips = ep32_group_strips[g % 2u];
        std::vector<uint8_t> bytes(size_t(strips) * TT_BFP8_STRIP_BYTES);
        for (uint32_t s = 0; s < strips; ++s) {
            ep32_random_bfp8_strip(random, bytes.data() + size_t(s) * TT_BFP8_STRIP_BYTES);
        }
        w.strips.push_back(std::move(bytes));
        std::vector<uint16_t> bias(size_t(strips) * TT_MVMUL_TILE_DIM);
        for (uint16_t &b : bias) {
            b = fp32_to_bf16(normal());
        }
        w.bias.push_back(std::move(bias));
    }
    for (uint32_t e = 0; e < ep32_experts; ++e) {
        std::vector<uint16_t> rows(size_t(tokens) * TT_GPT_OSS_DIM);
        for (uint16_t &x : rows) {
            x = fp32_to_bf16(normal());
        }
        w.input.push_back(ep32_input(rows, tokens, TT_MVMUL_K_TILES));
        w.rows.push_back(std::move(rows));
    }
    return w;
}

// One reader's share: its strips, in group order, as (group, strip within the group).
struct Ep32Share {
    std::vector<std::pair<uint32_t, uint32_t>> strips;
    uint32_t group_strips[TT_EP32_MAX_GROUPS] = {};
    uint32_t first[TT_EP32_MAX_GROUPS] = {}; // Position of the group's first strip in `strips`.
};

std::vector<Ep32Share> ep32_shares(size_t readers) {
    std::vector<Ep32Share> shares(readers);
    size_t next = 0;
    for (uint32_t g = 0; g < 2u * ep32_experts; ++g) {
        for (uint32_t s = 0; s < ep32_group_strips[g % 2u]; ++s, ++next) {
            Ep32Share &share = shares[next % readers];
            if (!share.group_strips[g]) {
                share.first[g] = uint32_t(share.strips.size());
            }
            share.strips.push_back({g, s});
            ++share.group_strips[g];
        }
    }
    return shares;
}

// The most tokens per expert the expert job's input region holds, in whole blocks.
constexpr uint32_t ep32_expert_max_tokens = (TT_EP32_INPUT_END - TT_EP32_INPUT_ADDR) /
                                            (ep32_experts * TT_EP32_TOKEN_BLOCK * ep32_vector_bytes) *
                                            TT_EP32_TOKEN_BLOCK;

uint32_t ep32_input_addr(uint32_t group, uint32_t tokens) {
    return TT_EP32_INPUT_ADDR + group / 2u * ep32_block_tokens(tokens) * ep32_vector_bytes;
}

// Output slots for group g follow those of the groups before it: per strip, 16 outputs for every block token.
uint32_t ep32_output_addr(const Ep32Share &share, uint32_t group, uint32_t tokens) {
    uint32_t addr = TT_EP32_OUTPUT_ADDR;
    for (uint32_t g = 0; g < group; ++g) {
        addr += ep32_block_tokens(tokens) * share.group_strips[g] * 32u;
    }
    return addr;
}

// The token-block matmul's product for one strip and token as Dst holds it: K tile k in chain k %
// TT_EP32_MATMUL_CHAINS, the chains added on the SFPU as (c0 + c2) + (c1 + c3).
void ep32_strip_chain(uint32_t weights, const uint8_t *strip, uint32_t k_tiles, const uint32_t *b_values,
                      uint32_t (&chain)[TT_MVMUL_TILE_DIM]) {
    uint32_t chains[TT_EP32_MATMUL_CHAINS][TT_MVMUL_TILE_DIM] = {};
    if (weights == TT_EP32_WEIGHTS_BFP8) {
        tt_matvec_bfp8(strip, b_values, k_tiles, chains, TT_EP32_MATMUL_CHAINS);
    } else if (weights == TT_EP32_WEIGHTS_BFP4) {
        tt_matvec_bfp4(strip, b_values, k_tiles, chains, TT_EP32_MATMUL_CHAINS);
    } else {
        tt_matvec_bf16(strip, b_values, k_tiles, chains, TT_EP32_MATMUL_CHAINS, 4u);
    }
    const auto value = [&](uint32_t c, uint32_t row) { return dst_decode_fp32_proxy(chains[c][row]); };
    for (uint32_t row = 0; row < TT_MVMUL_TILE_DIM; ++row) {
        chain[row] = dst_encode_fp32_proxy(
            sfpu_add_bh(sfpu_add_bh(value(0, row), value(2, row)), sfpu_add_bh(value(1, row), value(3, row))));
    }
}

// The product packed to bf16.
void ep32_strip_proxy(uint32_t weights, const uint8_t *strip, uint32_t k_tiles, const uint32_t *b_values,
                      uint16_t *product) {
    uint32_t chain[TT_MVMUL_TILE_DIM];
    ep32_strip_chain(weights, strip, k_tiles, b_values, chain);
    for (uint32_t i = 0; i < TT_MVMUL_TILE_DIM; ++i) {
        product[i] = pack_dst_bf16_proxy(chain[i]);
    }
}

// A row of TT_GPT_OSS_DIM bf16 values as SrcB holds it.
void ep32_bf16_b_values(const uint16_t *row, uint32_t *b_values) {
    float values[TT_GPT_OSS_DIM];
    for (size_t i = 0; i < TT_GPT_OSS_DIM; ++i) {
        values[i] = bf16_to_fp32(row[i]);
    }
    make_proxy_b_values(values, TT_MVMUL_K_TILES, b_values);
}

// A BFP8 strip against one token (`b_values`), added `repeats` times onto its 16 bf16 biases as the packer
// accumulates each pass onto the output.
void ep32_strip_onto_bias(const uint8_t *strip, const uint16_t *bias, const uint32_t *b_values, uint32_t repeats,
                          uint16_t *output) {
    uint16_t product[TT_MVMUL_TILE_DIM];
    ep32_strip_proxy(TT_EP32_WEIGHTS_BFP8, strip, TT_MVMUL_K_TILES, b_values, product);
    for (uint32_t i = 0; i < TT_MVMUL_TILE_DIM; ++i) {
        output[i] = bias[i];
        for (uint32_t r = 0; r < repeats; ++r) {
            output[i] = pack_l1_acc_bf16_proxy(output[i], product[i]);
        }
    }
}

// Expert e's token t as SrcB holds it.
void ep32_b_values(const Ep32Weights &w, uint32_t e, uint32_t t, uint32_t *b_values) {
    ep32_bf16_b_values(w.rows[e].data() + size_t(t) * TT_GPT_OSS_DIM, b_values);
}

// The proxy's output of group g's strip s for one token (`b_values`): its bias with the product added `repeats`
// times, as the packer accumulates each pass onto the output.
void ep32_strip_expected(const Ep32Weights &w, uint32_t g, uint32_t s, const uint32_t *b_values, uint32_t repeats,
                         uint16_t *output) {
    ep32_strip_onto_bias(w.strips[g].data() + size_t(s) * TT_BFP8_STRIP_BYTES,
                         w.bias[g].data() + size_t(s) * TT_MVMUL_TILE_DIM, b_values, repeats, output);
    for (uint32_t i = 0; i < TT_MVMUL_TILE_DIM; ++i) {
        const uint16_t value = output[i];
        if ((value & 0x7F80u) == 0x7F80u) {
            throw std::runtime_error("EP32 expert bench: the proxy's output for group " + std::to_string(g) +
                                     " strip " + std::to_string(s) + " is not finite, so it cannot check the device");
        }
    }
}

// The proxy's outputs per group, as [strip][token][16].
std::vector<std::vector<uint16_t>> ep32_expected(const Ep32Weights &w, uint32_t tokens, uint32_t repeats) {
    std::vector<std::vector<uint16_t>> expected(2u * ep32_experts);
    std::vector<uint32_t> b_values(TT_GPT_OSS_DIM);
    for (uint32_t g = 0; g < 2u * ep32_experts; ++g) {
        const uint32_t strips = ep32_group_strips[g % 2u];
        expected[g].resize(size_t(strips) * tokens * TT_MVMUL_TILE_DIM);
        for (uint32_t t = 0; t < tokens; ++t) {
            ep32_b_values(w, g / 2u, t, b_values.data());
            for (uint32_t s = 0; s < strips; ++s) {
                ep32_strip_expected(w, g, s, b_values.data(), repeats,
                                    expected[g].data() + (size_t(s) * tokens + t) * TT_MVMUL_TILE_DIM);
            }
        }
    }
    return expected;
}

// One chip's readers and the strips dealt to each.
struct Ep32Chip {
    size_t chip = 0;
    std::vector<DramReader> readers;
    std::vector<uint32_t> coords; // Per reader, its worker.
    std::vector<Ep32Share> shares;
};

Ep32Chip plan_ep32_chip(size_t chip, const std::vector<TensixWorker> &workers) {
    Ep32Chip c;
    c.chip = chip;
    c.readers = assign_dram_readers(workers, ep32_readers_per_channel, false);
    for (const DramReader &reader : c.readers) {
        c.coords.push_back(workers[reader.worker].coord);
    }
    c.shares = ep32_shares(c.readers.size());
    return c;
}

constexpr uint32_t ep32_strip_stride = ep32_readers_per_channel * TT_BFP8_STRIP_BYTES;

// Each DRAM channel of a chip: the readers' strips (ep32_strip_addr) from 0, the workers' mirrors (ep32_mirror) from
// ep32_mirror_dram, the KV cache (attn_slot_addr) from ep32_kv_dram.
constexpr uint32_t ep32_mirror_dram = 0x20000000u, ep32_kv_dram = 0x80000000u;

// A reader's i-th strip of layer `layer` in its channel, each layer's after the one before's: a reader streams up to
// ep32_layer_strips per layer (a chip's 4 experts' 2160 strips over 64 readers).
constexpr uint32_t ep32_layer_strips = 34u;
uint32_t ep32_strip_addr(const DramReader &reader, size_t i, uint32_t layer) {
    const uint64_t addr =
        reader.index * TT_BFP8_STRIP_BYTES + (uint64_t(layer) * ep32_layer_strips + i) * ep32_strip_stride;
    if (i >= ep32_layer_strips || addr + TT_BFP8_STRIP_BYTES > ep32_mirror_dram) {
        throw std::runtime_error("strip " + std::to_string(i) + " of layer " + std::to_string(layer) +
                                 " of a reader passes its layer's strips or the workers' mirrors in DRAM");
    }
    return uint32_t(addr);
}

// Each reader's strips, in turn with its channel's other readers.
void write_ep32_weights(TtSimApi &api, const Ep32Chip &c, const Ep32Weights &w) {
    for (size_t r = 0; r < c.readers.size(); ++r) {
        const DramReader &reader = c.readers[r];
        for (size_t i = 0; i < c.shares[r].strips.size(); ++i) {
            const auto [g, s] = c.shares[r].strips[i];
            write_tile_bytes(api, c.chip, reader.endpoint.coord, ep32_strip_addr(reader, i, 0u),
                             w.strips[g].data() + size_t(s) * TT_BFP8_STRIP_BYTES, TT_BFP8_STRIP_BYTES);
        }
    }
}

void hold_ep32_worker(TtSimApi &api, size_t chip, uint32_t coord) {
    write_u32(api, open_tile_reg(api, chip, coord, soft_reset_addr), all_riscv_reset_bits);
}

// A worker's DRAM load (TtEp32Load): `data` to `l1` before job `job` of its program.
// `shared`: read-only data other workers of the chip may load too, which share_ep32_loads reads from DRAM once.
struct Ep32Load {
    uint32_t l1, job;
    std::vector<uint8_t> data;
    bool shared;
    bool every_wave = false; // TtEp32Layer wave_loads.
};

// A worker's jobs in program order (ep32.h), each as its bytes, its DRAM loads, the landings it arms per layer, what it
// pulls from other workers and the jobs whose loads it publishes for them (TtEp32Layer).
struct Ep32Program {
    std::vector<std::vector<uint8_t>> jobs;
    std::vector<Ep32Load> loads;
    std::vector<TtEp32Arm> arms;
    std::vector<TtEp32Pull> pulls;
    uint32_t publish = 0;
    // Wave ranges run `waves` times, patched between, their jobs lagged (TtEp32Layer waves).
    uint32_t waves = 1, wave_starts = 0, wave_ends = 0, wave_lags = 0;
    std::vector<TtEp32WavePatch> patches;
};
using Ep32Programs = std::map<uint32_t, Ep32Program>; // By worker coordinate.

template<typename Job> std::vector<uint8_t> ep32_job_bytes(const Job &job) {
    static_assert(sizeof(Job) <= TT_EP32_JOB_BYTES);
    const uint8_t *bytes = (const uint8_t *)&job;
    return {bytes, bytes + sizeof(job)};
}

template<typename Job> void add_ep32_job(Ep32Programs &programs, uint32_t coord, const Job &job) {
    programs[coord].jobs.push_back(ep32_job_bytes(job));
}

// Worker `coord`'s DRAM mirror of its L1 for layer `layer`, a channel's endpoint and the address of L1 address 0: each
// worker's per-layer data sits at its L1 address in a mirror of its own, the mirrors in turn over the channels, each
// layer's after the one before's.
constexpr uint32_t ep32_mirror_rows = 26u; // Mirrors per channel and layer: the largest slot, 11 * 17 + 16, over 8.
std::pair<uint32_t, uint32_t> ep32_mirror(uint32_t coord, uint32_t layer) {
    const uint32_t slot = (coord >> 6) * 17u + (coord & 63u);
    const uint64_t addr =
        ep32_mirror_dram + (uint64_t(layer) * ep32_mirror_rows + slot / bh_dram_channels) * TT_EP32_OUTPUT_END;
    if (slot / bh_dram_channels >= ep32_mirror_rows || addr + TT_EP32_OUTPUT_END > ep32_kv_dram) {
        throw std::runtime_error("worker " + std::to_string(coord) + "'s mirror of layer " + std::to_string(layer) +
                                 " passes the KV cache in DRAM");
    }
    return {dram_endpoint(slot % bh_dram_channels, 0u).coord, uint32_t(addr)};
}

// `bytes` of `data` for worker `coord` to load to `l1` before its next job (TtEp32Load), from its mirror.
void add_ep32_load(Ep32Programs &programs, uint32_t coord, uint32_t l1, const void *data, uint32_t bytes) {
    Ep32Program &program = programs[coord];
    const uint8_t *begin = (const uint8_t *)data;
    program.loads.push_back({l1, uint32_t(program.jobs.size()), {begin, begin + bytes}, false});
}

// A patch of the job word at byte `offset` (TtEp32WavePatch), its job set by loop_ep32_job.
TtEp32WavePatch ep32_wave_patch(size_t offset, uint32_t kind, uint32_t delta) {
    return {0u, uint32_t(offset / sizeof(uint32_t)), kind, delta};
}

// The worker's last job in a wave range, run `waves` times with `patches` (their jobs set to it) between (TtEp32Layer
// waves): a range of its own, or with `join` the end of the job before's; one wave needs none.
void loop_ep32_job(Ep32Programs &programs, uint32_t coord, uint32_t waves, std::vector<TtEp32WavePatch> patches,
                   bool join) {
    Ep32Program &program = programs.at(coord);
    if (waves == 1u) {
        return;
    }
    const uint32_t job = uint32_t(program.jobs.size() - 1u);
    if ((program.waves != 1u && program.waves != waves) ||
        (join && (job == 0u || !(program.wave_ends >> (job - 1u) & 1u)))) {
        throw std::runtime_error("ep32: worker " + std::to_string(coord) + "'s job " + std::to_string(job) + " of " +
                                 std::to_string(waves) + " waves in a program of " + std::to_string(program.waves) +
                                 (join ? ", joining no range" : ""));
    }
    program.waves = waves;
    if (join) {
        program.wave_ends &= ~(1u << (job - 1u));
    } else {
        program.wave_starts |= 1u << job;
    }
    program.wave_ends |= 1u << job;
    for (TtEp32WavePatch &patch : patches) {
        patch.job = job;
        program.patches.push_back(patch);
    }
}

// Whether the job before the worker's last ends a wave range. A per-wave job whose waves the range's next waves wait
// for (RS8's after O's) joins it (loop_ep32_job join): ranges run one after another, all of a range's waves first.
bool ep32_follows_wave_range(const Ep32Programs &programs, uint32_t coord) {
    const Ep32Program &program = programs.at(coord);
    const size_t job = program.jobs.size() - 1u;
    return job > 0u && (program.wave_ends >> (job - 1u) & 1u);
}

// Each worker's wave ranges joined into one, so that each wave runs every per-wave job in program order: for a launch
// whose waves' first phases wait for the waves before's last ones, as a layer's qkv waits for the layer before's AG8.
// No job may run once between two ranges.
void join_ep32_wave_ranges(Ep32Programs &programs) {
    for (auto &[coord, program] : programs) {
        if (!program.wave_starts) {
            continue;
        }
        const uint32_t first = uint32_t(std::countr_zero(program.wave_starts));
        const uint32_t last = 31u - uint32_t(std::countl_zero(program.wave_ends));
        bool open = false;
        for (uint32_t job = 0; job <= last; ++job) {
            open = open || (program.wave_starts >> job & 1u);
            if (job >= first && !open) {
                throw std::runtime_error("ep32: worker " + std::to_string(coord) + "'s job " + std::to_string(job) +
                                         " runs once between its wave ranges");
            }
            open = open && !(program.wave_ends >> job & 1u);
        }
        program.wave_starts = 1u << first;
        program.wave_ends = 1u << last;
    }
}

// `from`'s programs after `into`'s, worker by worker, before their loads are shared (share_ep32_loads).
void append_ep32_programs(Ep32Programs &into, const Ep32Programs &from) {
    for (const auto &[coord, program] : from) {
        Ep32Program &p = into[coord];
        if (p.publish || !p.pulls.empty() || program.publish || !program.pulls.empty()) {
            throw std::runtime_error("ep32: worker " + std::to_string(coord) + "'s programs share loads");
        }
        if (p.waves != 1u && program.waves != 1u && p.waves != program.waves) {
            throw std::runtime_error("ep32: worker " + std::to_string(coord) + "'s programs run " +
                                     std::to_string(p.waves) + " and " + std::to_string(program.waves) + " waves");
        }
        const uint32_t offset = uint32_t(p.jobs.size());
        p.jobs.insert(p.jobs.end(), program.jobs.begin(), program.jobs.end());
        for (Ep32Load load : program.loads) {
            load.job += offset;
            p.loads.push_back(std::move(load));
        }
        p.arms.insert(p.arms.end(), program.arms.begin(), program.arms.end());
        for (TtEp32WavePatch patch : program.patches) {
            patch.job += offset;
            p.patches.push_back(patch);
        }
        p.waves = std::max(p.waves, program.waves);
        p.wave_starts |= program.wave_starts << offset;
        p.wave_ends |= program.wave_ends << offset;
        if (program.wave_lags && offset * TT_EP32_WAVE_LAG_BITS >= 32u) {
            throw std::runtime_error("ep32: worker " + std::to_string(coord) + "'s lagged jobs past its program");
        }
        p.wave_lags |= program.wave_lags ? program.wave_lags << offset * TT_EP32_WAVE_LAG_BITS : 0u;
    }
}

// A job's kind (its third word).
uint32_t ep32_job_kind(const std::vector<uint8_t> &job) {
    uint32_t kind;
    std::memcpy(&kind, job.data() + 2u * sizeof(uint32_t), sizeof(kind));
    return kind;
}

// A job's nonce (its first word).
uint32_t ep32_job_nonce(const std::vector<uint8_t> &job) {
    uint32_t nonce;
    std::memcpy(&nonce, job.data(), sizeof(nonce));
    return nonce;
}

// The kind of the worker's last job, or 0 for none.
uint32_t ep32_last_kind(const Ep32Programs &programs, uint32_t coord) {
    const auto at = programs.find(coord);
    if (at == programs.end() || at->second.jobs.empty()) {
        return 0u;
    }
    return ep32_job_kind(at->second.jobs.back());
}

// As add_ep32_load, landing again for each wave of the job (TtEp32Layer wave_loads).
void add_ep32_wave_load(Ep32Programs &programs, uint32_t coord, uint32_t l1, const void *data, uint32_t bytes) {
    add_ep32_load(programs, coord, l1, data, bytes);
    programs[coord].loads.back().every_wave = true;
}

// As add_ep32_load, for read-only data other workers may load too (Ep32Load shared).
void add_ep32_shared_load(Ep32Programs &programs, uint32_t coord, uint32_t l1, const void *data, uint32_t bytes) {
    add_ep32_load(programs, coord, l1, data, bytes);
    programs[coord].loads.back().shared = true;
}

// The bytes the programs' workers read from DRAM as their layer begins (TtEp32Load): the weights and lists the layer
// loads, each shared load once (share_ep32_loads).
uint64_t ep32_load_bytes(const Ep32Programs &programs) {
    uint64_t bytes = 0;
    for (const auto &[coord, program] : programs) {
        for (const Ep32Load &load : program.loads) {
            bytes += load.data.size();
        }
    }
    return bytes;
}

// Each shared load that several workers of the chip take, read from DRAM once: the worker with the fewest jobs keeps
// its load and publishes it, and the others pull it from its L1 (TtEp32Pull).
void share_ep32_loads(Ep32Programs &programs) {
    std::map<std::pair<uint32_t, std::vector<uint8_t>>, std::vector<std::pair<uint32_t, size_t>>> copies;
    for (const auto &[coord, program] : programs) {
        for (size_t i = 0; i < program.loads.size(); ++i) {
            const Ep32Load &load = program.loads[i];
            if (load.shared) {
                copies[{load.l1, load.data}].push_back({coord, i});
            }
        }
    }
    std::map<uint32_t, std::vector<size_t>> pulled;
    for (const auto &[key, takers] : copies) {
        if (takers.size() < 2u) {
            continue;
        }
        const auto [src, src_load] = *std::min_element(takers.begin(), takers.end(), [&](const auto &a, const auto &b) {
            return std::pair(programs[a.first].jobs.size(), a.first) <
                   std::pair(programs[b.first].jobs.size(), b.first);
        });
        Ep32Program &from = programs[src];
        const uint32_t src_job = from.loads[src_load].job;
        const uint32_t nonce = ep32_job_nonce(from.jobs[src_job]);
        from.publish |= 1u << src_job;
        for (const auto &[coord, i] : takers) {
            if (coord == src) {
                continue;
            }
            const Ep32Load &load = programs[coord].loads[i];
            programs[coord].pulls.push_back(
                {src, load.l1, uint32_t(load.data.size()), load.job, src_job, nonce, {0u, 0u}});
            pulled[coord].push_back(i);
        }
    }
    for (auto &[coord, loads] : pulled) {
        std::vector<Ep32Load> &kept = programs[coord].loads;
        std::sort(loads.rbegin(), loads.rend());
        for (size_t i : loads) {
            kept.erase(kept.begin() + std::ptrdiff_t(i));
        }
    }
}

// A launch's images (TtEp32Layer, a layer each), [image][coordinate]: every worker that any image takes has a program
// in each, an idle job (a gate job that waits for and sends nothing) where it has no role, with nonce nonces[image],
// and every program the launch's `waves`, as a worker reads the next image's wave patches only past one wave.
void fill_ep32_images(std::vector<Ep32Programs> &images, const std::vector<uint32_t> &nonces, uint32_t waves) {
    std::set<uint32_t> coords;
    for (const Ep32Programs &image : images) {
        for (const auto &[coord, program] : image) {
            coords.insert(coord);
        }
    }
    for (size_t i = 0; i < images.size(); ++i) {
        for (uint32_t coord : coords) {
            if (!images[i].count(coord)) {
                TtEp32GateJob idle{};
                idle.nonce = nonces[i];
                idle.kind = TT_EP32_KIND_GATE;
                idle.wait_run = TT_XFER_NONE;
                add_ep32_job(images[i], coord, idle);
            }
            Ep32Program &program = images[i].at(coord);
            if (program.waves != 1u && program.waves != waves) {
                throw std::runtime_error("ep32: worker " + std::to_string(coord) + "'s image " + std::to_string(i) +
                                         " runs " + std::to_string(program.waves) + " waves, not the launch's " +
                                         std::to_string(waves));
            }
            program.waves = waves;
        }
    }
}

// A landing worker `coord` arms as each layer begins, `bytes` from `addr` in packets of `packet` (TtEp32Arm).
void add_ep32_arm(Ep32Programs &programs, uint32_t coord, uint32_t addr, uint32_t bytes, uint32_t packet) {
    programs[coord].arms.push_back({addr, bytes, packet, 0u});
}

// What follows a worker's layer `layer` of `layers` (TtEp32Layer): the next layer's image, once the word at done_addr
// holds done_nonce; after the last, the first layer's again for each of `steps`, each step's nonces epoch_step on.
struct Ep32LayerLink {
    uint32_t layer, layers, done_addr, done_nonce;
    uint32_t landed_coord, landed_addr, landed_publishers; // TtEp32Layer.
    uint32_t steps, epoch_step;
};
constexpr Ep32LayerLink ep32_one_layer{0u, 1u, 0u, 0u, 0u, 0u, 0u, 1u, 0u};

// Writes the program's loads to the worker's mirror of its layer; returns its TtEp32Layer.
TtEp32Layer write_ep32_loads(TtSimApi &api, size_t chip, uint32_t coord, const Ep32Program &program,
                             const Ep32LayerLink &link) {
    if (program.loads.size() > TT_EP32_LOADS || program.arms.size() > TT_EP32_ARMS ||
        program.pulls.size() > TT_EP32_PULLS) {
        throw std::runtime_error(worker_name(chip, coord) + ": a program loads up to " + std::to_string(TT_EP32_LOADS) +
                                 " regions, arms up to " + std::to_string(TT_EP32_ARMS) + " and pulls up to " +
                                 std::to_string(TT_EP32_PULLS) + ", not " + std::to_string(program.loads.size()) +
                                 ", " + std::to_string(program.arms.size()) + " and " +
                                 std::to_string(program.pulls.size()));
    }
    const auto [dram, mirror] = ep32_mirror(coord, link.layer);
    TtEp32Layer header{};
    header.loads = uint32_t(program.loads.size());
    header.dram_coord = dram;
    const bool last = link.layer + 1u == link.layers;
    header.next_addr = !last             ? ep32_mirror(coord, link.layer + 1u).second
                       : link.steps > 1u ? ep32_mirror(coord, 0u).second
                                         : 0u;
    header.epoch_step = last ? link.epoch_step : 0u;
    header.steps = link.steps;
    header.done_addr = link.done_addr;
    header.done_nonce = link.done_nonce;
    header.arms = uint32_t(program.arms.size());
    std::copy(program.arms.begin(), program.arms.end(), header.arm);
    header.pulls = uint32_t(program.pulls.size());
    std::copy(program.pulls.begin(), program.pulls.end(), header.pull);
    header.publish = program.publish;
    header.landed_coord = link.landed_coord;
    header.landed_addr = link.landed_addr;
    header.landed_publishers = link.landed_publishers;
    if (program.patches.size() > TT_EP32_WAVE_PATCHES) {
        throw std::runtime_error(worker_name(chip, coord) + ": " + std::to_string(program.patches.size()) +
                                 " wave patches, at most " + std::to_string(TT_EP32_WAVE_PATCHES));
    }
    header.waves = program.waves;
    header.wave_starts = program.wave_starts;
    header.wave_ends = program.wave_ends;
    header.wave_lags = program.wave_lags;
    header.patches = uint32_t(program.patches.size());
    for (size_t i = 0; i < program.loads.size(); ++i) {
        const Ep32Load &load = program.loads[i];
        if (load.job >= program.jobs.size()) {
            throw std::runtime_error(worker_name(chip, coord) + ": a load before job " + std::to_string(load.job) +
                                     " of " + std::to_string(program.jobs.size()));
        }
        write_tile_bytes(api, chip, dram, mirror + load.l1, load.data.data(), load.data.size());
        header.load[i] = {mirror + load.l1, load.l1, uint32_t(load.data.size()), load.job};
        header.wave_loads |= uint32_t(load.every_wave) << i;
    }
    return header;
}

// A worker's send and count lists (TtEp32Send) from send_addr, room for max_sends and max_counts, into its job.
template<typename Job>
void load_send_lists(TtSimApi &api, size_t chip, uint32_t coord, const std::vector<TtEp32Send> &sends,
                     const std::vector<TtEp32Count> &counts, uint32_t send_addr, uint32_t max_sends,
                     uint32_t max_counts, Job &job) {
    if (sends.size() > max_sends || counts.size() > max_counts) {
        throw std::runtime_error(worker_name(chip, coord) + " has " + std::to_string(sends.size()) + " sends and " +
                                 std::to_string(counts.size()) + " counts, room for " + std::to_string(max_sends) +
                                 " and " + std::to_string(max_counts));
    }
    job.send_addr = send_addr;
    job.sends = uint32_t(sends.size());
    job.count_list_addr = send_addr + max_sends * uint32_t(sizeof(TtEp32Send));
    job.counts = uint32_t(counts.size());
    write_tile_bytes(api, chip, coord, job.send_addr, sends.data(), sends.size() * sizeof(TtEp32Send));
    write_tile_bytes(api, chip, coord, job.count_list_addr, counts.data(), counts.size() * sizeof(TtEp32Count));
}

// The nonce the tile's result holds once its program is done: its first job's.
uint32_t ep32_program_nonce(const Ep32Program &program) {
    return ep32_job_nonce(program.jobs.front());
}

// A program's first job and the rest as L1 holds them (ep32.h), a slot of TT_EP32_JOB_BYTES each, a zero kind after
// the last, and its wave patches.
struct Ep32ProgramImage {
    std::vector<uint8_t> first, rest;
    std::vector<TtEp32WavePatch> patches;
};

Ep32ProgramImage ep32_program_image(size_t chip, uint32_t coord, const Ep32Program &program) {
    const std::vector<std::vector<uint8_t>> &jobs = program.jobs;
    if (jobs.empty() || jobs.size() > 1u + TT_EP32_PROGRAM_JOBS) {
        std::string kinds;
        for (const std::vector<uint8_t> &job : jobs) {
            kinds += (kinds.empty() ? "" : ", ") + std::to_string(ep32_job_kind(job));
        }
        throw std::runtime_error(worker_name(chip, coord) + ": a program holds 1 to " +
                                 std::to_string(1u + TT_EP32_PROGRAM_JOBS) + " jobs, not " +
                                 std::to_string(jobs.size()) + " (kinds " + kinds + ")");
    }
    Ep32ProgramImage image{jobs[0], std::vector<uint8_t>(TT_EP32_PROGRAM_JOBS * TT_EP32_JOB_BYTES), program.patches};
    image.first.resize(TT_EP32_JOB_BYTES);
    for (size_t i = 1; i < jobs.size(); ++i) {
        std::copy(jobs[i].begin(), jobs[i].end(), image.rest.begin() + (i - 1u) * TT_EP32_JOB_BYTES);
    }
    return image;
}

// A program's header and jobs to the worker's mirror of layer `layer`, where the layer before finds them.
void write_ep32_mirror_jobs(TtSimApi &api, size_t chip, uint32_t coord, const Ep32ProgramImage &image,
                            const TtEp32Layer &header, uint32_t layer) {
    const auto [dram, mirror] = ep32_mirror(coord, layer);
    write_tile_bytes(api, chip, dram, mirror + TT_EP32_LOADS_ADDR, &header, sizeof(header));
    write_tile_bytes(api, chip, dram, mirror + TT_EP32_PROGRAM_ADDR, image.rest.data(), image.rest.size());
    write_tile_bytes(api, chip, dram, mirror + TT_EP32_JOB_ADDR, image.first.data(), image.first.size());
    if (!image.patches.empty()) {
        write_tile_bytes(api, chip, dram, mirror + TT_EP32_WAVE_PATCH_ADDR, image.patches.data(),
                         image.patches.size() * sizeof(TtEp32WavePatch));
    }
}

// Whether a program holds a job of the prefill image's own (dsv41_prefill_kind): it runs on that image, which runs
// decode's jobs too.
bool ep32_program_prefill(const Ep32Program &program) {
    return std::ranges::any_of(program.jobs,
                               [](const std::vector<uint8_t> &job) { return dsv41_prefill_kind(ep32_job_kind(job)); });
}

// Whether a program holds DeepSeek V4.1's jobs (dsv41_job_kind, or prefill's own), which run on a dsv41 image; the
// pump hub runs on either image, and a program of both kinds of job, or of a kind no image knows, fails.
bool ep32_program_dsv41(const Ep32Program &program) {
    bool dsv41 = false, ep32 = false;
    for (const std::vector<uint8_t> &job : program.jobs) {
        const uint32_t kind = ep32_job_kind(job);
        const bool dsv41_kind = dsv41_job_kind(kind) || dsv41_prefill_kind(kind);
        if (kind != TT_EP32_KIND_PUMP_HUB && !dsv41_kind && (kind < TT_EP32_KIND_EXPERTS || kind > TT_EP32_KIND_LAND)) {
            throw std::runtime_error("ep32 program: no firmware image runs job kind " + std::to_string(kind));
        }
        dsv41 |= dsv41_kind;
        ep32 |= kind != TT_EP32_KIND_PUMP_HUB && !dsv41_kind;
    }
    if (dsv41 && ep32) {
        throw std::runtime_error("ep32 program: DeepSeek V4.1's jobs and EP32 ones on one worker");
    }
    return dsv41;
}

// Whether every job of a program is one a member tile runs (dsv41_member_kind). A program of both a member's jobs
// and others fails: the member's L1 from TT_DSV41_MEMBER_IMAGE_END would lie over the tail's code.
bool ep32_program_member(const Ep32Program &program) {
    const auto member = [](const std::vector<uint8_t> &job) { return dsv41_member_kind(ep32_job_kind(job)); };
    const bool all = std::ranges::all_of(program.jobs, member);
    if (!all && std::ranges::any_of(program.jobs, member)) {
        throw std::runtime_error("ep32 program: a dsv41 member's job and another tile's on one worker");
    }
    return all;
}

// A part of the dsv41 image beside its low L1: the kinds whose tiles are loaded with it, the kinds whose tile's L1
// lies where it does, and where it lies in the image's file (brisc.ld) and in such a tile's L1. The home part is the
// prefill image's alone, and its kinds' tiles run no other kind.
struct Dsv41ImagePart {
    const char *name;
    bool (*kind)(uint32_t);
    bool (*over)(uint32_t);
    uint32_t file;
    uint32_t addr;
    uint32_t bytes;
};
constexpr bool dsv41_low_part_over(uint32_t kind) {
    return dsv41_low_map_kind(kind) || dsv41_prefill_kind(kind);
}
constexpr bool dsv41_pf_home_part_over(uint32_t kind) {
    return !dsv41_pf_home_kind(kind);
}
// Next prefill's part lies over the benches' and the owners' parts and an owner's low L1.
constexpr bool dsv41_npf_part_over(uint32_t kind) {
    return !npf_kind(kind) && (dsv41_low_part_over(kind) || dsv41_owner_kind(kind) || dsv41_bench_kind(kind));
}
constexpr Dsv41ImagePart dsv41_image_parts[] = {
    {"owners'", dsv41_owner_kind, dsv41_low_part_over, TT_DSV41_OWNER_PART_FILE, TT_DSV41_OWNER_PART_ADDR,
     TT_DSV41_OWNER_PART_BYTES},
    {"benches'", dsv41_bench_kind, dsv41_low_part_over, TT_DSV41_BENCH_PART_FILE, TT_DSV41_BENCH_PART_ADDR,
     TT_DSV41_BENCH_PART_BYTES},
    {"next prefill's", npf_kind, dsv41_npf_part_over, TT_DSV41_BENCH_PART_FILE, TT_DSV41_NPF_PART_ADDR,
     TT_DSV41_NPF_PART_BYTES},
    {"home", dsv41_pf_home_kind, dsv41_pf_home_part_over, TT_DSV41_PF_HOME_PART_FILE, TT_DSV41_PF_HOME_PART_ADDR,
     TT_DSV41_PF_HOME_PART_BYTES},
};

// The kind of `program`'s first job of a kind `is` holds for; none without one.
std::optional<uint32_t> ep32_program_kind(const Ep32Program &program, bool (*is)(uint32_t)) {
    for (const std::vector<uint8_t> &job : program.jobs) {
        if (is(ep32_job_kind(job))) {
            return ep32_job_kind(job);
        }
    }
    return std::nullopt;
}

// Whether a program holds a job of `part`'s kinds: its tile is loaded with the part. A program of one and of a job
// whose L1 lies there (the part's `over`) fails.
bool ep32_program_part(const Ep32Program &program, const Dsv41ImagePart &part) {
    const std::optional<uint32_t> held = ep32_program_kind(program, part.kind);
    const std::optional<uint32_t> over = ep32_program_kind(program, part.over);
    if (held && over) {
        throw std::runtime_error("ep32 program: a job of kind " + std::to_string(*held) + ", of the dsv41 image's " +
                                 part.name + " part, and one of kind " + std::to_string(*over) +
                                 ", whose L1 lies over the part, on one worker");
    }
    return held.has_value();
}

// A dsv41 image's file (dsv41_images.h), the ELF its addresses are read against, the rows a user it is built for and
// its member's map (the rows a unit of the expert stage it is built for), and whether its jobs read the one-slot bit
// of their bench wave (TT_DSV41_BENCH_ONE_SLOT), and whether they read a looped launch's control word
// (TtDsv41StepControl): the control image's alone.
struct Dsv41Image {
    std::span<const uint8_t> file;
    const char *elf;
    uint32_t user_rows;
    Dsv41MemberLay lay;
    bool one_slot;
    bool control;
};

// The rows a user of the dsv41 launches from here on (dsv41_launch_rows; the shipped shape's unless stated), and the
// image built for them.
static uint32_t dsv41_image_rows = TT_DSV41_MIN_USER_ROWS;
// Whether the launches from here on load the control image (the step bench's --control).
static bool dsv41_image_control = false;
// Whether the launches from here on load the low-latency image (an unrouted launch: dsv41_launch_lowlat).
static bool dsv41_image_lowlat = false;
// Whether the launches from here on load the pairs image (a routed launch whose users are pairs: dsv41_launch_pairs).
static bool dsv41_image_pairs = false;
Dsv41Image dsv41_image() {
    if ((dsv41_image_lowlat || dsv41_image_pairs) &&
        (dsv41_image_control || dsv41_image_rows != TT_DSV41_MIN_USER_ROWS)) {
        throw std::runtime_error("dsv41: the low-latency image and the pairs image are built for " +
                                 std::to_string(TT_DSV41_MIN_USER_ROWS) + " rows a user and without the controls");
    }
    if (dsv41_image_lowlat && dsv41_image_pairs) {
        throw std::runtime_error("dsv41: the pairs image runs routed launches, the low-latency image unrouted ones");
    }
    if (dsv41_image_lowlat) {
        return {dsv41_ll_program, "_out/dsv41_ll.elf", TT_DSV41_MIN_USER_ROWS, dsv41_built_lay, false, false};
    }
    if (dsv41_image_pairs) {
        return {dsv41_pairs_program, "_out/dsv41_pairs.elf", TT_DSV41_MIN_USER_ROWS, dsv41_built_lay, false, false};
    }
    if (dsv41_image_control && dsv41_image_rows != TT_DSV41_MIN_USER_ROWS) {
        throw std::runtime_error("dsv41: the control image is built for " + std::to_string(TT_DSV41_MIN_USER_ROWS) +
                                 " rows a user, not " + std::to_string(dsv41_image_rows));
    }
    if (dsv41_image_control) {
        return {dsv41_ctl_program, "_out/dsv41_ctl.elf", TT_DSV41_MIN_USER_ROWS, dsv41_built_lay, false, true};
    }
    if (dsv41_image_rows == TT_DSV41_MIN_USER_ROWS) {
        return {dsv41_program, "_out/dsv41.elf", TT_DSV41_MIN_USER_ROWS, dsv41_built_lay, false, false};
    }
    if (dsv41_image_rows == TT_DSV41_MAX_USER_ROWS) {
        return {dsv41_rows6_program, "_out/dsv41_rows6.elf", TT_DSV41_MAX_USER_ROWS, dsv41_built_lay, false, false};
    }
    throw std::runtime_error("dsv41: no image is built for " + std::to_string(dsv41_image_rows) + " rows a user");
}

// The rows a unit of the expert stage of the prefill launches from here on (dsv41_prefill_launch_units; the 32-row
// unit's unless stated), and the prefill image built for them, as a prefill launch names it for every tile it loads
// with a step's job (load_dsv41_step_job).
static uint32_t dsv41_prefill_unit_rows = dsv41_built_lay.unit_rows;
Dsv41Image dsv41_prefill_image() {
    if (dsv41_prefill_unit_rows == dsv41_built_lay.unit_rows) {
        return {dsv41_prefill_program,
                "_out/dsv41_prefill_image.elf",
                TT_DSV41_MIN_USER_ROWS,
                dsv41_built_lay,
                true,
                false};
    }
    if (dsv41_prefill_unit_rows == TT_DSV41_U64_ROWS) {
        return {dsv41_prefill_u64_program,
                "_out/dsv41_prefill_u64.elf",
                TT_DSV41_MIN_USER_ROWS,
                dsv41_u64_lay(),
                true,
                false};
    }
    throw std::runtime_error("dsv41 prefill: no image is built for units of " +
                             std::to_string(dsv41_prefill_unit_rows) + " rows");
}

// States the rows a unit of the prefill launches from here on. A launch of other units than the 32-row image's says
// which image it loads: the ELF that explains its addresses.
void dsv41_prefill_launch_units(uint32_t rows) {
    dsv41_prefill_unit_rows = rows;
    const Dsv41Image image = dsv41_prefill_image();
    if (rows != dsv41_built_lay.unit_rows) {
        std::printf("prefill launches of units of %u rows load %s\n", rows, image.elf);
    }
}

// States the rows a user of the dsv41 launches from here on, and says which image they load: the ELF that explains
// their addresses.
void dsv41_launch_rows(uint32_t rows) {
    dsv41_image_rows = rows;
    std::printf("dsv41 launches of %u rows a user load %s\n", rows, dsv41_image().elf);
}

// States whether the dsv41 launches from here on are the low-latency track's, and says which image those load.
void dsv41_launch_lowlat(bool lowlat) {
    dsv41_image_lowlat = lowlat;
    if (lowlat) {
        std::printf("dsv41 low-latency launches load %s\n", dsv41_image().elf);
    }
}

// States whether the dsv41 launches from here on are routed launches of pairs, and says which image those load.
void dsv41_launch_pairs(bool pairs) {
    dsv41_image_pairs = pairs;
    if (pairs) {
        std::printf("dsv41 routed launches of pairs load %s\n", dsv41_image().elf);
    }
}

template<typename Job> Job ep32_job_as(const std::vector<uint8_t> &bytes) {
    if (bytes.size() != sizeof(Job)) {
        throw std::runtime_error("a job of kind " + std::to_string(ep32_job_kind(bytes)) +
                                 " is not of its struct's size");
    }
    Job job;
    std::memcpy(&job, bytes.data(), sizeof(Job));
    return job;
}

// Refuses a job of `program` the launch's dsv41 image does not serve (dsv41_image_rows), before anything is loaded: a
// scan by its slot's kept rows, a member's by its user's rows, its scans' spans' rows; a scan pull by its users'.
void check_dsv41_image_serves(size_t chip, uint32_t coord, const Ep32Program &program) {
    for (const std::vector<uint8_t> &job : program.jobs) {
        const uint32_t kind = ep32_job_kind(job);
        uint32_t rows;
        const char *what;
        if (kind == TT_EP32_KIND_DSV41_SCAN) {
            rows = dsv41_scan_kept_rows(ep32_job_as<TtDsv41ScanJob>(job).spans);
            what = "scan job keeping ";
        } else if (kind == TT_EP32_KIND_DSV41_MOE) {
            rows = ep32_job_as<TtDsv41MoeJob>(job).user_rows;
            what = "member's job of ";
        } else if (kind == TT_EP32_KIND_DSV41_SCAN_PULL) {
            rows = ep32_job_as<TtDsv41ScanPullJob>(job).user_rows;
            what = "scan pull job of ";
        } else {
            continue;
        }
        if (rows != dsv41_image_rows) {
            throw std::runtime_error(worker_name(chip, coord) + ": a " + what + std::to_string(rows) +
                                     " rows a user on " + dsv41_image().elf + ", the image for " +
                                     std::to_string(dsv41_image_rows) + " (dsv41_launch_rows)");
        }
    }
}

// The dsv41 image a dsv41 program runs on by its kinds: the launch's (dsv41_image), or the launch's prefill image for
// a program of its kinds (ep32_program_prefill).
Dsv41Image dsv41_image_of(const Ep32Program &program) {
    return ep32_program_prefill(program) ? dsv41_prefill_image() : dsv41_image();
}

// The firmware image a program runs on (ep32_program_dsv41): the dsv41 image `image`, without its tail for a
// member's program, whose L1 from the image's member end is its own. The image's file holds its high part from
// TT_DSV41_IMAGE_END and then its other parts, each after the whole L1 of the one before (brisc.ld).
std::span<const uint8_t> ep32_firmware_of(const Ep32Program &program, const Dsv41Image &image) {
    if (!ep32_program_dsv41(program)) {
        return ep32_program;
    }
    return image.file.first(ep32_program_member(program) ? image.lay.member_end : TT_DSV41_IMAGE_END);
}

// The high part of the dsv41 image `file`, which a member's program runs with at TT_DSV41_MEMBER_HIGH_ADDR; none for
// another's.
std::span<const uint8_t> ep32_firmware_high_of(const Ep32Program &program, std::span<const uint8_t> file) {
    if (!ep32_program_dsv41(program) || !ep32_program_member(program)) {
        return {};
    }
    return file.subspan(TT_DSV41_IMAGE_END, TT_DSV41_MEMBER_HIGH_BYTES);
}

// The part `part` of the dsv41 image `image`, which a program with a job of its kinds (ep32_program_part) runs with
// at the part's address; none for another's. The last part of the file ends where its code does, and such a program
// on an image whose file ends before the part (decode's holds no home part) fails.
std::span<const uint8_t> ep32_firmware_part_of(const Ep32Program &program, const Dsv41ImagePart &part,
                                               const Dsv41Image &image) {
    if (!ep32_program_dsv41(program) || !ep32_program_part(program, part)) {
        return {};
    }
    const std::span<const uint8_t> file = image.file;
    if (file.size() <= part.file) {
        throw std::runtime_error("ep32 program: a job of kind " +
                                 std::to_string(*ep32_program_kind(program, part.kind)) + " on " + image.elf +
                                 ", which holds no " + part.name + " part for its tile");
    }
    return file.subspan(part.file, std::min<size_t>(part.bytes, file.size() - part.file));
}

// The home part's loads on the host (tt-lab dsv41-load --test): a program of a home kind takes the part from the
// prefill image's file, the file's last, and no other part; an owner's or the scan's takes none of it; and a home
// kind's job is refused by name on decode's image, whose file holds no such part, and beside a job of another kind,
// whose L1 would lie over the part.
void dsv41_image_parts_test() {
    const auto program_of = [](std::initializer_list<uint32_t> kinds) {
        Ep32Program program;
        for (uint32_t kind : kinds) {
            program.jobs.push_back(ep32_job_bytes(std::array<uint32_t, 3>{0u, 0u, kind}));
        }
        return program;
    };
    const Dsv41ImagePart &home = *std::ranges::find(dsv41_image_parts, &dsv41_pf_home_kind, &Dsv41ImagePart::kind);
    const Dsv41Image prefill = dsv41_prefill_image(), decode = dsv41_image();
    for (uint32_t kind : {TT_EP32_KIND_DSV41_PF_RUN, TT_EP32_KIND_DSV41_PF_DEAL, TT_EP32_KIND_DSV41_PF_COMPRESS,
                          TT_EP32_KIND_DSV41_PF_HOLD}) {
        for (const Dsv41ImagePart &part : dsv41_image_parts) {
            const std::span<const uint8_t> bytes = ep32_firmware_part_of(program_of({kind}), part, prefill);
            const uint8_t *end = bytes.data() + bytes.size();
            const bool whole =
                !bytes.empty() && bytes.size() <= home.bytes && end == std::to_address(prefill.file.end());
            if (&part == &home ? !whole : !bytes.empty()) {
                throw std::runtime_error("dsv41 image parts test: a program of kind " + std::to_string(kind) +
                                         " does not take the home part and it alone from " + prefill.elf);
            }
        }
    }
    for (uint32_t kind : {TT_EP32_KIND_DSV41_OWNER, TT_EP32_KIND_DSV41_PF_SCAN}) {
        if (!ep32_firmware_part_of(program_of({kind}), home, prefill).empty()) {
            throw std::runtime_error("dsv41 image parts test: a program of kind " + std::to_string(kind) +
                                     " takes the home part");
        }
    }
    const auto refused = [&](std::initializer_list<uint32_t> kinds, const Dsv41Image &image, const std::string &name) {
        try {
            (void)ep32_firmware_part_of(program_of(kinds), home, image);
        } catch (const std::runtime_error &refusal) {
            return std::string(refusal.what()).find(name) != std::string::npos;
        }
        return false;
    };
    constexpr uint32_t deal = TT_EP32_KIND_DSV41_PF_DEAL;
    if (!refused({deal}, decode, std::string(decode.elf) + ", which holds no home part") ||
        !refused({deal, TT_EP32_KIND_DSV41_HUB}, prefill, "home part, and one of kind") ||
        !refused({TT_EP32_KIND_DSV41_HC_DOT, deal}, prefill, "home part, and one of kind")) {
        throw std::runtime_error("dsv41 image parts test: a home kind's job on decode's image or beside another "
                                 "kind's was not refused by name");
    }
    std::printf("dsv41 image parts test: a home kind's program takes the prefill image's home part (%zu B of %u) and "
                "no other, an owner's or the scan's none of it; a home kind's job is refused by name on %s and beside "
                "a hub's or an hc dot's\n",
                prefill.file.size() - home.file, home.bytes, decode.elf);
}

// The image a program's tile is loaded with: its firmware, its high part and each part of the dsv41 image `of`, as
// they lie in the host's copy. The parts are read before anything is loaded: a program the image holds no part for
// is refused there.
struct Ep32TileImage {
    std::span<const uint8_t> firmware, high;
    std::array<std::span<const uint8_t>, std::size(dsv41_image_parts)> parts;
};
Ep32TileImage ep32_tile_image(const Ep32Program &program, const Dsv41Image &of) {
    Ep32TileImage image{ep32_firmware_of(program, of), ep32_firmware_high_of(program, of.file), {}};
    std::ranges::transform(dsv41_image_parts, image.parts.begin(),
                           [&](const Dsv41ImagePart &part) { return ep32_firmware_part_of(program, part, of); });
    return image;
}

// What each tile was last loaded with by this process (load_ep32_program_on), by where its image's bytes begin in the
// host's copy and how many each piece holds. A new process knows none. A tile's coordinate is its column and 64 times
// its row.
struct Ep32TileHeld {
    const uint8_t *firmware = nullptr;
    size_t firmware_bytes = 0, high_bytes = 0;
    std::array<size_t, std::size(dsv41_image_parts)> part_bytes{};
    bool operator==(const Ep32TileHeld &) const = default;
};
constexpr size_t ep32_tile_coords = 64u * 16u;
static std::array<Ep32TileHeld, TT_EP32_CHIPS * ep32_tile_coords> ep32_tiles_held;

// Whether the loads from here on take a tile to hold the image it was last loaded with: for a launch begun behind
// another's clean end on the open Galaxy (a served launch's begin), whose tiles ran what they were loaded with and
// nothing else since. No other load is one.
static bool ep32_images_stand = false;
struct Ep32ImagesStand {
    explicit Ep32ImagesStand(bool stand) {
        ep32_images_stand = stand;
    }
    ~Ep32ImagesStand() {
        ep32_images_stand = false;
    }
    Ep32ImagesStand(const Ep32ImagesStand &) = delete;
    Ep32ImagesStand &operator=(const Ep32ImagesStand &) = delete;
};

// The tiles that stand in a launch and wait for a job (a standing launch's, dsv41_prefill_map.h,
// TT_DSV41_PF_WAIT_GO), each with the go it last took, while a scope names them: a load of one is its job's words
// alone, where the tile reads them behind its next go, and the tile is neither held nor released; a load of any
// other tile of a kind that may wait (dsv41_pf_wait_kind) is a tile's that joins the launch and waits for its first.
using Ep32Waiting = std::map<std::pair<size_t, uint32_t>, uint32_t>;
static const Ep32Waiting *ep32_waiting = nullptr;
struct Ep32TilesWait {
    explicit Ep32TilesWait(const Ep32Waiting *waiting) {
        ep32_waiting = waiting;
    }
    ~Ep32TilesWait() {
        ep32_waiting = nullptr;
    }
    Ep32TilesWait(const Ep32TilesWait &) = delete;
    Ep32TilesWait &operator=(const Ep32TilesWait &) = delete;
};
static bool ep32_tile_waits(size_t chip, uint32_t coord) {
    return ep32_waiting != nullptr && ep32_waiting->count({chip, coord}) != 0u;
}
// Holds a worker for its next load, but one that waits for its next job where it stands.
static void hold_ep32_loaded(TtSimApi &api, size_t chip, uint32_t coord) {
    if (!ep32_tile_waits(chip, coord)) {
        hold_ep32_worker(api, chip, coord);
    }
}

// Whether chip `chip`'s tile at `coord` holds `image` by its last load, under ep32_images_stand; it is the tile's
// last load from here on.
bool ep32_image_stands(size_t chip, uint32_t coord, const Ep32TileImage &image) {
    if (chip >= TT_EP32_CHIPS || coord >= ep32_tile_coords) {
        throw std::runtime_error(worker_name(chip, coord) + ": no such tile to load an image on");
    }
    Ep32TileHeld loaded{image.firmware.data(), image.firmware.size(), image.high.size(), {}};
    std::ranges::transform(image.parts, loaded.part_bytes.begin(), &std::span<const uint8_t>::size);
    Ep32TileHeld &held = ep32_tiles_held[chip * ep32_tile_coords + coord];
    const bool stands = ep32_images_stand && held == loaded;
    held = loaded;
    return stands;
}

// A tile's image whole: its firmware, its high part and its parts.
static void write_ep32_tile_image(TtSimApi &api, size_t chip, uint32_t coord, const Ep32TileImage &image) {
    write_brisc_image(api, open_tile_l1(api, chip, coord, 0), image.firmware.data(), image.firmware.size());
    if (!image.high.empty()) {
        write_tile_bytes(api, chip, coord, TT_DSV41_MEMBER_HIGH_ADDR, image.high.data(), image.high.size());
    }
    for (size_t p = 0; p < image.parts.size(); ++p) {
        if (!image.parts[p].empty()) {
            write_tile_bytes(api, chip, coord, dsv41_image_parts[p].addr, image.parts[p].data(), image.parts[p].size());
        }
    }
}

// The record of the tiles' images on the host (tt-lab dsv41-load --test): without ep32_images_stand no tile's image
// stands, however often it is loaded; under it a tile's first load of this process is whole and its next of the same
// program stands, a program with another part or on another image is whole once and then stands, and another tile's
// loads change nothing of it.
void ep32_image_stands_test() {
    const auto program_of = [](uint32_t kind) {
        Ep32Program program;
        program.jobs.push_back(ep32_job_bytes(std::array<uint32_t, 3>{0u, 0u, kind}));
        return program;
    };
    const Dsv41Image decode = dsv41_image(), prefill = dsv41_prefill_image();
    const Ep32TileImage member = ep32_tile_image(program_of(TT_EP32_KIND_DSV41_MOE), decode),
                        owner = ep32_tile_image(program_of(TT_EP32_KIND_DSV41_OWNER), decode),
                        hub = ep32_tile_image(program_of(TT_EP32_KIND_DSV41_HUB), decode),
                        other = ep32_tile_image(program_of(TT_EP32_KIND_DSV41_MOE), prefill);
    constexpr size_t chip = TT_EP32_CHIPS - 1u;
    constexpr uint32_t tile = uint32_t(ep32_tile_coords) - 1u, beside = tile - 1u;
    const auto stands = [&](uint32_t coord, const Ep32TileImage &image) {
        return ep32_image_stands(chip, coord, image);
    };
    bool held = member.high.empty() || owner.parts[0].empty() || !hub.high.empty() || !hub.parts[0].empty() ||
                stands(tile, member) || stands(tile, member);
    {
        const Ep32ImagesStand stand(true);
        held = held || stands(beside, member) || !stands(tile, member) || !stands(tile, member);
        for (const Ep32TileImage *image : {&owner, &hub, &other, &member}) {
            held = held || stands(tile, *image) || !stands(tile, *image) || !stands(beside, member);
        }
    }
    held = held || stands(tile, member);
    ep32_tiles_held[chip * ep32_tile_coords + tile] = ep32_tiles_held[chip * ep32_tile_coords + beside] = {};
    if (held) {
        throw std::runtime_error("ep32 image stands test: a tile's image stands without the launch's word, at its "
                                 "first load, or behind a load of another program or image, or does not stand "
                                 "behind its own");
    }
    std::printf("ep32 image stands test: a tile's image stands behind its own load under a launch's word alone (a "
                "member's %zu B and %zu B high, an owner's %zu B and its part's %zu B), and is whole again at a "
                "first load, another program's or another image's\n",
                member.firmware.size(), member.high.size(), owner.firmware.size(), owner.parts[0].size());
}

// The held worker's image, a zero result and its program of its layer `link.layer`, the first of the launch, also in
// its mirror when later steps come back to it; the worker then waits for the first job's start. A dsv41 program runs
// on the dsv41 image `of`.
// Where the tile's image stands (ep32_image_stands) its first words alone are written again: the boot jump, the NoC
// atomic's returned value and the L1 barrier, which a run moves. The rest holds: a dsv41 image has no initialized
// data (tools/image_tail.py refuses one), the entry zeroes .bss, and the high part and the parts are code.
// A tile that stands parked (Ep32TilesWait) takes its program's one job's words and nothing else.
void load_ep32_program_on(TtSimApi &api, size_t chip, uint32_t coord, const Ep32Program &program,
                          const Ep32LayerLink &link, const Dsv41Image &of) {
    const Ep32ProgramImage image = ep32_program_image(chip, coord, program);
    check_dsv41_image_serves(chip, coord, program);
    if (ep32_tile_waits(chip, coord)) {
        if (program.jobs.size() != 1u) {
            throw std::runtime_error(worker_name(chip, coord) + ": a waiting tile's program is one job");
        }
        write_tile_bytes(api, chip, coord, TT_EP32_JOB_ADDR, image.first.data(), image.first.size());
        return;
    }
    const Ep32TileImage tile = ep32_tile_image(program, of);
    const bool stands = ep32_image_stands(chip, coord, tile);
    if (stands && ep32_program_dsv41(program)) {
        api.pci_mem_wr_bytes(open_tile_l1(api, chip, coord, 0), tile.firmware.data(), TT_L1_ARC_FW_SCRATCH_ADDR);
    } else {
        write_ep32_tile_image(api, chip, coord, tile);
    }
    const TtEp32Result zero{};
    write_tile_bytes(api, chip, coord, TT_EP32_RESULT_ADDR, &zero, sizeof(zero));
    const std::array<uint32_t, 1u + TT_EP32_PROGRAM_JOBS> no_ends{};
    write_tile_bytes(api, chip, coord, TT_EP32_ENDS_ADDR, no_ends.data(), sizeof(no_ends));
    const TtEp32Layer layer = write_ep32_loads(api, chip, coord, program, link);
    write_tile_bytes(api, chip, coord, TT_EP32_LOADS_ADDR, &layer, sizeof(layer));
    write_tile_bytes(api, chip, coord, TT_EP32_PROGRAM_ADDR, image.rest.data(), image.rest.size());
    if (!image.patches.empty()) {
        write_tile_bytes(api, chip, coord, TT_EP32_WAVE_PATCH_ADDR, image.patches.data(),
                         image.patches.size() * sizeof(TtEp32WavePatch));
    }
    write_tile_bytes(api, chip, coord, TT_EP32_JOB_ADDR, image.first.data(), image.first.size());
    // A tile of a kind that may wait for its jobs reads its loop line's go at its start: a tile loaded into a
    // standing launch waits for its first, any other runs its program's one.
    if (dsv41_pf_wait_kind(ep32_job_kind(program.jobs[0]))) {
        const uint32_t go = ep32_waiting != nullptr ? TT_DSV41_PF_WAIT_GO : 0u;
        write_tile_bytes(api, chip, coord, TT_DSV41_LOOP_ADDR + offsetof(TtDsv41Loop, go), &go, sizeof(go));
    }
    if (link.steps > 1u) {
        write_ep32_mirror_jobs(api, chip, coord, image, layer, link.layer);
    }
    read_u32(api, open_tile_l1(api, chip, coord, TT_EP32_JOB_ADDR));
    write_u32(api, open_tile_reg(api, chip, coord, soft_reset_addr), all_riscv_reset_bits & ~brisc_soft_reset_bit);
}

// A later layer's program, as load_ep32_program, to the worker's mirror of the layer. DeepSeek V4.1's jobs run as one
// layer's programs: a later layer's would run on the image of the worker's first.
void write_ep32_layer_image(TtSimApi &api, size_t chip, uint32_t coord, const Ep32Program &program,
                            const Ep32LayerLink &link) {
    if (ep32_program_dsv41(program)) {
        throw std::runtime_error("ep32 program: DeepSeek V4.1's jobs in a later layer's program");
    }
    write_ep32_mirror_jobs(api, chip, coord, ep32_program_image(chip, coord, program),
                           write_ep32_loads(api, chip, coord, program, link), link.layer);
}

// load_ep32_program_on, a dsv41 program on the image its kinds pick (dsv41_image_of).
void load_ep32_program(TtSimApi &api, size_t chip, uint32_t coord, const Ep32Program &program,
                       const Ep32LayerLink &link) {
    load_ep32_program_on(api, chip, coord, program, link,
                         ep32_program_dsv41(program) ? dsv41_image_of(program) : Dsv41Image{});
}

template<typename Job> void load_ep32_job(TtSimApi &api, size_t chip, uint32_t coord, const Job &job) {
    Ep32Program program;
    program.jobs.push_back(ep32_job_bytes(job));
    load_ep32_program(api, chip, coord, program, ep32_one_layer);
}

// The step's kinds, decode's in a prefill launch too: a hub's and a router tile's job (its lander takes the prefill
// image's own pieces there), a member's and an owner's.
constexpr bool dsv41_step_kind(uint32_t kind) {
    return kind == TT_EP32_KIND_DSV41_HUB || kind == TT_EP32_KIND_DSV41_ROUTER_TILE || kind == TT_EP32_KIND_DSV41_MOE ||
           kind == TT_EP32_KIND_DSV41_OWNER;
}

// A step's job (dsv41_step_kind) on the dsv41 image its launch names, `image`, which is built for the launch's rows a
// user. Any other tile's job is loaded by its kinds (load_ep32_job).
template<typename Job>
void load_dsv41_step_job(TtSimApi &api, size_t chip, uint32_t coord, const Job &job, const Dsv41Image &image) {
    Ep32Program program;
    program.jobs.push_back(ep32_job_bytes(job));
    const uint32_t kind = ep32_job_kind(program.jobs[0]);
    if (!dsv41_step_kind(kind)) {
        throw std::runtime_error(worker_name(chip, coord) +
                                 ": a launch names the dsv41 image of a hub's, a router tile's, a member's or an "
                                 "owner's job, not of kind " +
                                 std::to_string(kind));
    }
    if (image.user_rows != dsv41_image_rows) {
        throw std::runtime_error(worker_name(chip, coord) + ": a launch of " + std::to_string(dsv41_image_rows) +
                                 " rows a user names " + image.elf + ", the image for " +
                                 std::to_string(image.user_rows));
    }
    // A step's program is its one job under ep32_one_layer: no pull and no landed wait, the layer's two reads into its
    // pull scratch, where a looping worker stages its edge mark (TT_DSV41_EDGE_STAGE_ADDR).
    static_assert(ep32_one_layer.landed_coord == 0u);
    load_ep32_program_on(api, chip, coord, program, ep32_one_layer, image);
}

// Every worker's program of layer `link.layer` of the launch: the first into L1, the later ones' images to DRAM.
void load_ep32_layer(TtSimApi &api, size_t chip, const Ep32Programs &programs, const Ep32LayerLink &link) {
    for (const auto &[coord, program] : programs) {
        if (link.layer) {
            write_ep32_layer_image(api, chip, coord, program, link);
        } else {
            load_ep32_program(api, chip, coord, program, link);
        }
    }
}

void load_ep32_programs(TtSimApi &api, size_t chip, const Ep32Programs &programs) {
    load_ep32_layer(api, chip, programs, ep32_one_layer);
}

// Applies `f` to every job of kind `kind` in `program`, each a Job.
template<typename Job>
void patch_ep32_program_jobs(Ep32Program &program, uint32_t kind, const std::function<void(Job &)> &f) {
    for (std::vector<uint8_t> &bytes : program.jobs) {
        if (ep32_job_kind(bytes) != kind) {
            continue;
        }
        if (bytes.size() != sizeof(Job)) {
            throw std::runtime_error("a job of kind " + std::to_string(kind) + " is not the job patched");
        }
        Job job;
        std::memcpy(&job, bytes.data(), sizeof(Job));
        f(job);
        std::memcpy(bytes.data(), &job, sizeof(Job));
    }
}

// Applies `f` to every job of kind `kind` in `programs`, each a Job.
template<typename Job>
void patch_ep32_jobs(Ep32Programs &programs, uint32_t kind, const std::function<void(Job &)> &f) {
    for (auto &[coord, program] : programs) {
        patch_ep32_program_jobs(program, kind, f);
    }
}

// Whether job `job` of `program` is in one of its wave ranges.
bool ep32_in_wave_range(const Ep32Program &program, uint32_t job) {
    bool open = false;
    for (uint32_t j = 0; j < job; ++j) {
        open = (open || (program.wave_starts >> j & 1u)) && !(program.wave_ends >> j & 1u);
    }
    return open || (program.wave_starts >> job & 1u);
}

// Each wave-range job's lag (TtEp32Layer wave_lags) by its worker and kind.
void lag_ep32_wave_jobs(Ep32Programs &programs, const std::function<uint32_t(uint32_t coord, uint32_t kind)> &lag) {
    for (auto &[coord, program] : programs) {
        for (uint32_t job = 0; job < program.jobs.size(); ++job) {
            if (!ep32_in_wave_range(program, job)) {
                continue;
            }
            const uint32_t rounds = lag(coord, ep32_job_kind(program.jobs[job]));
            const uint32_t shift = job * TT_EP32_WAVE_LAG_BITS, mask = (1u << TT_EP32_WAVE_LAG_BITS) - 1u;
            if (rounds > mask || shift >= 32u) {
                throw std::runtime_error("ep32: worker " + std::to_string(coord) + "'s job " + std::to_string(job) +
                                         " lags " + std::to_string(rounds) + " rounds");
            }
            program.wave_lags = (program.wave_lags & ~(mask << shift)) | rounds << shift;
        }
    }
}

// Each worker's wave-range jobs, the older waves first in a round: the most lagged first, in program order among
// equal lags, so that a wave's later phase never waits on its worker behind the next wave's earlier one. Before the
// programs' loads are shared (share_ep32_loads).
void order_ep32_wave_jobs(Ep32Programs &programs) {
    const uint32_t mask = (1u << TT_EP32_WAVE_LAG_BITS) - 1u, lagged = 32u / TT_EP32_WAVE_LAG_BITS;
    for (auto &[coord, program] : programs) {
        if (program.publish || !program.pulls.empty()) {
            throw std::runtime_error("ep32: worker " + std::to_string(coord) +
                                     "'s jobs reordered after their loads are shared");
        }
        const auto lag = [&](uint32_t job) {
            return job < lagged ? program.wave_lags >> job * TT_EP32_WAVE_LAG_BITS & mask : 0u;
        };
        std::vector<uint32_t> order(program.jobs.size());
        std::iota(order.begin(), order.end(), 0u);
        uint32_t first = 0;
        for (uint32_t job = 0; job < order.size(); ++job) {
            first = program.wave_starts >> job & 1u ? job : first;
            if (program.wave_ends >> job & 1u) {
                std::stable_sort(order.begin() + first, order.begin() + job + 1u,
                                 [&](uint32_t a, uint32_t b) { return lag(a) > lag(b); });
            }
        }
        std::vector<uint32_t> at(order.size());
        std::vector<std::vector<uint8_t>> jobs;
        uint32_t lags = 0;
        for (uint32_t i = 0; i < order.size(); ++i) {
            at[order[i]] = i;
            jobs.push_back(std::move(program.jobs[order[i]]));
            lags |= i < lagged ? lag(order[i]) << i * TT_EP32_WAVE_LAG_BITS : 0u;
        }
        program.jobs = std::move(jobs);
        program.wave_lags = lags;
        for (Ep32Load &load : program.loads) {
            load.job = at[load.job];
        }
        for (TtEp32WavePatch &patch : program.patches) {
            patch.job = at[patch.job];
        }
        std::stable_sort(program.loads.begin(), program.loads.end(),
                         [](const Ep32Load &a, const Ep32Load &b) { return a.job < b.job; });
        std::stable_sort(program.patches.begin(), program.patches.end(),
                         [](const TtEp32WavePatch &a, const TtEp32WavePatch &b) { return a.job < b.job; });
    }
}

// `patch` (ep32_wave_patch) between the waves of every job of kind `kind` in `programs`, each in a wave range.
void add_ep32_kind_patch(Ep32Programs &programs, uint32_t kind, TtEp32WavePatch patch) {
    for (auto &[coord, program] : programs) {
        for (uint32_t job = 0; job < program.jobs.size(); ++job) {
            if (ep32_job_kind(program.jobs[job]) != kind) {
                continue;
            }
            if (!ep32_in_wave_range(program, job)) {
                throw std::runtime_error("ep32: worker " + std::to_string(coord) + "'s job " + std::to_string(job) +
                                         " of kind " + std::to_string(kind) + " is patched outside a wave range");
            }
            patch.job = job;
            program.patches.push_back(patch);
        }
    }
}

// The wall clock at the end of each of the worker's `jobs` jobs.
std::vector<uint32_t> read_ep32_ends(TtSimApi &api, size_t chip, uint32_t coord, size_t jobs) {
    std::vector<uint32_t> ends(jobs);
    read_tile_bytes(api, chip, coord, TT_EP32_ENDS_ADDR, ends.data(), ends.size() * sizeof(uint32_t));
    return ends;
}

void start_ep32_jobs(TtSimApi &api, size_t chip, const std::vector<uint32_t> &coords, uint32_t start) {
    for (uint32_t coord : coords) {
        write_u32(api, open_tile_l1(api, chip, coord, TT_EP32_JOB_ADDR + offsetof(TtEp32ExpertJob, start)), start);
    }
}

// What a worker's failed result says, or nothing.
std::string ep32_failure(size_t chip, uint32_t coord, const TtEp32Result &result) {
    static const std::map<uint32_t, std::string> what = {
        {TT_EP32_ERROR_KIND, "a job of no kind the firmware knows"},
        {TT_EP32_ERROR_EXPERT_PAIRS, "an expert past its pairs"},
        {TT_EP32_ERROR_SIZE_LIMITS, "a size job past its ends, chips or TX entries"},
        {TT_EP32_ERROR_SIZE_SLOTS, "pieces past an end's slots"},
        {TT_EP32_ERROR_SIZE_LAND, "rows past a size job's landing"},
        {TT_EP32_ERROR_WAVE_ROUNDS, "a wave's MoE rows from an expert of more than one round"},
        {TT_EP32_ERROR_ATOMIC_LOST, "a NoC atomic's returned value that never reached L1"},
        {TT_EP32_ERROR_ROUTE, "a row of no ring or pump, past its ring's slots in a wave, or past the chip's experts"},
        {TT_EP32_ERROR_JOB, "a job of a shape its kernel cannot run"},
        {TT_EP32_ERROR_PUMP_TAG, "a pump hub's piece read in without its tag"},
        {TT_EP32_ERROR_PUMP_LAND, "a pump hub's landing past its slots"},
        {TT_EP32_ERROR_PIECE, "a dsv41 piece or slot tail naming no owner, user, rank or pump of the step, or a row's "
                              "record at its summer under another visit's nonce"},
        {TT_EP32_ERROR_SELECT_SHORT, "a select's row with too few chunk maxima or survivors"},
        {TT_EP32_ERROR_SELECT_CAPACITY,
         "a select's survivors past a pool's, a shard's, a bucket's, an emit run's or the edge's room, or its chunk "
         "rows past a read area's"},
        {TT_EP32_ERROR_SELECT_HOME_EDGE, "a row's edge bucket past its home's room"},
        {TT_EP32_ERROR_ENGRAM_STEP, "a later step's Engram request where the server's step is due"},
        {TT_EP32_ERROR_PEER, "a dsv41 member whose input is another member's whose job has failed"},
        {TT_EP32_ERROR_DRAFT_MEANS, "a later stage's means over an owner's before their gather had left them"},
        {TT_EP32_ERROR_DRAFT_PARK, "a later step's ring rows over a park before its sender had read them"},
        {TT_EP32_ERROR_DRAFT_LANDED, "a later step's means in a chip's x sections where a ring caster's are due"},
        {TT_EP32_ERROR_LOOP, "a looped launch's member whose derived state parts from its host's or from what arrived"},
        {TT_EP32_ERROR_DRAFT_HOME, "a later step's ring rows at a home chip before its writer had read them"},
        {TT_EP32_ERROR_STEP_CORE, "a looped launch's tile with a core out of reset at a step's copy of its kind's job"},
        {TT_EP32_ERROR_REQUEST, "a column owner's user whose request line is not the same at its block's 8 chips"},
        {TT_EP32_ERROR_EDGE, "a looped launch's owner with a flag of the next step at its step's end: a stale start"},
        {TT_EP32_ERROR_HC_DOT, "a dot member's row whose flag is not its site's"},
    };
    if (result.error == TT_EP32_ERROR_NONE) {
        return "";
    }
    const auto it = what.find(result.error);
    return worker_name(chip, coord) +
           " failed: " + (it == what.end() ? "error " + std::to_string(result.error) : it->second);
}

// An error if a job of the worker's program failed (TtEp32Error).
void check_ep32_result(size_t chip, uint32_t coord, const TtEp32Result &result) {
    const std::string failure = ep32_failure(chip, coord, result);
    if (!failure.empty()) {
        throw std::runtime_error(failure);
    }
}

// Waits for the worker's result, then holds the worker: but one that stands parked (Ep32TilesWait), whose result is
// a job's and which waits for its next.
TtEp32Result finish_ep32_job(TtSimApi &api, size_t chip, uint32_t coord, uint32_t nonce,
                             std::chrono::steady_clock::time_point deadline, const std::string &bench) {
    TtEp32Result result{};
    if (!poll_result(api, chip, coord, TT_EP32_RESULT_ADDR, nonce, result, deadline)) {
        throw std::runtime_error(bench + ": " + worker_name(chip, coord) + " did not finish");
    }
    hold_ep32_loaded(api, chip, coord);
    check_ep32_result(chip, coord, result);
    return result;
}

// Runs `job` alone on the worker at `coord` and returns its result; `bench` names it in errors.
template<typename Job>
TtEp32Result run_ep32_job(TtSimApi &api, size_t chip, uint32_t coord, double mhz, const Job &job,
                          const std::string &bench) {
    load_ep32_job(api, chip, coord, job);
    start_ep32_jobs(
        api, chip, {coord},
        wall_clock_at(api, chip, coord, mhz, std::chrono::steady_clock::now() + std::chrono::milliseconds(5)));
    return finish_ep32_job(api, chip, coord, job.nonce, std::chrono::steady_clock::now() + std::chrono::seconds(5),
                           bench);
}

struct Ep32Run {
    uint32_t start = 0, end = 0; // The chip's first worker start and last worker end, on its wall clock.
    double us = 0;
    size_t checked = 0; // Outputs matched against the proxy.
};

// Widens the run to the result's start and end; the first result sets them.
void ep32_run_span(Ep32Run &run, const TtEp32Result &result, bool first) {
    run.start = first || int32_t(result.start - run.start) < 0 ? result.start : run.start;
    run.end = first || int32_t(result.end - run.end) > 0 ? result.end : run.end;
}

std::vector<uint32_t> ep32_program_coords(const Ep32Programs &programs) {
    std::vector<uint32_t> coords;
    for (const auto &[coord, jobs] : programs) {
        coords.push_back(coord);
    }
    return coords;
}

// The chip's wall clock at `at`, posted as the start of every worker of its programs; returns it.
uint32_t start_ep32_chip(TtSimApi &api, size_t chip, const Ep32Programs &programs, double mhz,
                         std::chrono::steady_clock::time_point at) {
    const uint32_t start = wall_clock_at(api, chip, programs.begin()->first, mhz, at);
    for (const auto &[coord, jobs] : programs) {
        write_u32(api, open_tile_l1(api, chip, coord, TT_EP32_JOB_ADDR + offsetof(TtEp32ExpertJob, start)), start);
    }
    return start;
}

// Every chip's programs started at host time `at`; each chip's start on its wall clock.
std::vector<uint32_t> start_ep32_chips(TtSimApi &api, const std::vector<Ep32Programs> &programs, double mhz,
                                       std::chrono::steady_clock::time_point at) {
    std::vector<uint32_t> starts;
    for (size_t chip = 0; chip < programs.size(); ++chip) {
        starts.push_back(start_ep32_chip(api, chip, programs[chip], mhz, at));
    }
    return starts;
}

// Starts posted after the time they name would leave the workers starting apart.
void check_ep32_lead(std::chrono::steady_clock::time_point at, const std::string &bench) {
    if (std::chrono::steady_clock::now() > at) {
        throw std::runtime_error(bench + ": the starts took longer to post than their lead");
    }
}

// A stuck worker's place (TtEp32Mark): its image, how far its own program is, its wave, job and kind.
using Ep32Place = std::array<uint32_t, 5>;

// The chip's workers still running, by where they are, the earliest image first.
std::string ep32_stuck_report(size_t chip, const std::map<Ep32Place, std::vector<uint32_t>> &at) {
    std::string report;
    for (const auto &[place, coords] : at) {
        const auto [image, progress, wave, job, kind] = place;
        char where[128];
        if (progress == 0u) {
            std::snprintf(where, sizeof(where), "chip %zu: %zu worker(s) before the first job:", chip, coords.size());
        } else {
            std::snprintf(where, sizeof(where), "chip %zu: %zu worker(s) %s image %u wave %u job %u (kind %u):", chip,
                          coords.size(), progress % 2u ? "in" : "past", image, wave, job, kind);
        }
        report += "\n  " + std::string(where);
        for (size_t i = 0; i < coords.size() && i < 8u; ++i) {
            report += " " + std::to_string(coords[i] & 63u) + "," + std::to_string(coords[i] >> 6);
        }
        report += coords.size() > 8u ? " ..." : "";
    }
    return report;
}

// Each worker's result, the worker held once it is in; the chip's span, and the workers that never finished in
// `stuck`.
Ep32Run finish_ep32_chip(TtSimApi &api, size_t chip, const Ep32Programs &programs,
                         std::chrono::steady_clock::time_point deadline, std::string &stuck) {
    Ep32Run run;
    bool first = true;
    std::map<Ep32Place, std::vector<uint32_t>> at_mark;
    for (const auto &[coord, jobs] : programs) {
        TtEp32Result result{};
        const bool done =
            poll_result(api, chip, coord, TT_EP32_RESULT_ADDR, ep32_program_nonce(jobs), result, deadline);
        if (done) {
            hold_ep32_worker(api, chip, coord);
        }
        // A failed worker leaves the others stuck, finished or not: it goes with them.
        read_tile_bytes(api, chip, coord, TT_EP32_RESULT_ADDR, &result, sizeof(result));
        const std::string failure = ep32_failure(chip, coord, result);
        if (!done && failure.empty()) {
            TtEp32Mark mark;
            read_tile_bytes(api, chip, coord, TT_EP32_MARK_ADDR, &mark, sizeof(mark));
            at_mark[{mark.image, mark.progress, mark.wave, mark.job, mark.kind}].push_back(coord);
            continue;
        }
        if (!failure.empty()) {
            stuck += "\n  " + failure;
            continue;
        }
        ep32_run_span(run, result, first);
        first = false;
    }
    stuck += ep32_stuck_report(chip, at_mark);
    return run;
}

// Starts one chip's loaded programs together and waits for every worker; the span from the first start to the last
// end.
Ep32Run run_ep32_loaded_chip(TtSimApi &api, size_t chip, const Ep32Programs &programs, double mhz,
                             const std::string &bench) {
    const auto at = std::chrono::steady_clock::now() + std::chrono::milliseconds(50);
    start_ep32_chip(api, chip, programs, mhz, at);
    check_ep32_lead(at, bench);
    std::string stuck;
    Ep32Run run =
        finish_ep32_chip(api, chip, programs, std::chrono::steady_clock::now() + std::chrono::seconds(10), stuck);
    if (!stuck.empty()) {
        throw std::runtime_error(bench + ": did not finish:" + stuck);
    }
    run.us = double(run.end - run.start) / mhz;
    return run;
}

// Loads one chip's programs, each on the image its kinds pick, and runs them (run_ep32_loaded_chip).
Ep32Run run_ep32_chip(TtSimApi &api, size_t chip, const Ep32Programs &programs, double mhz, const std::string &bench) {
    load_ep32_programs(api, chip, programs);
    return run_ep32_loaded_chip(api, chip, programs, mhz, bench);
}

// run_ep32_chip of dsv41 programs, each on the dsv41 image `image` whatever its kinds: a bench's job that only one
// image holds.
Ep32Run run_ep32_chip_on(TtSimApi &api, size_t chip, const Ep32Programs &programs, double mhz, const std::string &bench,
                         const Dsv41Image &image) {
    for (const auto &[coord, program] : programs) {
        load_ep32_program_on(api, chip, coord, program, ep32_one_layer, image);
    }
    return run_ep32_loaded_chip(api, chip, programs, mhz, bench);
}

constexpr const char *ep32_kind_names[] = {"none",
                                           "experts",
                                           "attention chunk",
                                           "attention",
                                           "attention merge",
                                           "matmul probe",
                                           "norm",
                                           "router",
                                           "MoE",
                                           "hub",
                                           "qkv",
                                           "O",
                                           "head",
                                           "gather",
                                           "pick",
                                           "size",
                                           "spread",
                                           "gate",
                                           "top",
                                           "spill",
                                           "place",
                                           "MoE rows",
                                           "route source",
                                           "route drain",
                                           "route",
                                           "land",
                                           "dsv41 MoE",
                                           "pump hub"};
static_assert(std::size(ep32_kind_names) == TT_EP32_KIND_PUMP_HUB + 1u);

// The chip's timeline from its workers' rings (TtEp32Trace): a line per image, wave and kind, in the order they
// begin, with how many of its jobs ran, from `start` their first begin and last end (the first job's begin is before
// it), and their mean span.
std::string ep32_timeline(TtSimApi &api, size_t chip, const std::vector<uint32_t> &coords, uint32_t start, double mhz) {
    struct Span {
        uint32_t jobs = 0;
        int32_t begin = INT32_MAX, end = INT32_MIN;
        uint64_t busy = 0;
    };
    std::map<std::array<uint32_t, 3>, Span> spans;
    size_t lost = 0;
    for (uint32_t coord : coords) {
        TtEp32Mark mark;
        read_tile_bytes(api, chip, coord, TT_EP32_MARK_ADDR, &mark, sizeof(mark));
        std::vector<TtEp32Trace> ring(TT_EP32_TRACE_ENTRIES);
        read_tile_bytes(api, chip, coord, TT_EP32_TRACE_ADDR, ring.data(), ring.size() * sizeof(TtEp32Trace));
        // Marks alternate a job's begin and its end, the begins at even counts.
        const uint32_t kept = std::min(mark.progress, TT_EP32_TRACE_ENTRIES);
        const uint32_t first = (mark.progress - kept + 1u) & ~1u;
        lost += first / 2u;
        for (uint32_t i = first; i + 1u < mark.progress; i += 2u) {
            const TtEp32Trace &b = ring[i % TT_EP32_TRACE_ENTRIES], &e = ring[(i + 1u) % TT_EP32_TRACE_ENTRIES];
            Span &span = spans[{b.image, b.wave, b.kind}];
            ++span.jobs;
            span.begin = std::min(span.begin, int32_t(b.clock - start));
            span.end = std::max(span.end, int32_t(e.clock - start));
            span.busy += e.clock - b.clock;
        }
    }
    std::vector<std::pair<std::array<uint32_t, 3>, Span>> order(spans.begin(), spans.end());
    std::stable_sort(order.begin(), order.end(),
                     [](const auto &x, const auto &y) { return x.second.begin < y.second.begin; });
    std::string text = "chip " + std::to_string(chip) + "'s timeline from the start, " + std::to_string(lost) +
                       " jobs past the rings:";
    for (const auto &[key, span] : order) {
        const auto [image, wave, kind] = key;
        if (kind >= std::size(ep32_kind_names)) {
            throw std::runtime_error("timeline: chip " + std::to_string(chip) + " marked kind " + std::to_string(kind));
        }
        std::array<char, 160> line;
        std::snprintf(line.data(), line.size(), "\n  image %u wave %u %s: %u jobs, %.2f to %.2f us, %.2f each", image,
                      wave, ep32_kind_names[kind], span.jobs, span.begin / mhz, span.end / mhz,
                      double(span.busy) / span.jobs / mhz);
        text += line.data();
    }
    return text;
}

// Each reader's image, bias, token rows and job; the readers then wait for their start.
void load_ep32_experts(TtSimApi &api, const Ep32Chip &c, const Ep32Weights &w, uint32_t tokens, uint32_t repeats,
                       uint32_t nonce) {
    if (tokens == 0 || tokens > ep32_expert_max_tokens) {
        throw std::runtime_error("EP32 expert bench holds 1 to " + std::to_string(ep32_expert_max_tokens) +
                                 " tokens per expert");
    }
    if (repeats == 0) {
        throw std::runtime_error("EP32 expert bench needs at least one pass");
    }
    TtEp32ExpertJob job{};
    job.nonce = nonce;
    job.kind = TT_EP32_KIND_EXPERTS;
    job.repeats = repeats;
    job.groups = 2u * ep32_experts;
    for (size_t r = 0; r < c.readers.size(); ++r) {
        const Ep32Share &share = c.shares[r];
        const uint32_t coord = c.coords[r];
        if (ep32_output_addr(share, job.groups, tokens) > TT_EP32_OUTPUT_END) {
            throw std::runtime_error("EP32 expert bench outputs overflow the output region");
        }
        hold_ep32_worker(api, c.chip, coord);
        job.weight_coord = c.readers[r].endpoint.coord;
        job.weight_addr = ep32_strip_addr(c.readers[r], 0, 0u);
        job.weight_stride = ep32_strip_stride;
        job.strips = uint32_t(share.strips.size());
        const uint32_t block_tokens = ep32_block_tokens(tokens);
        std::vector<uint16_t> bias;
        for (uint32_t g = 0; g < job.groups; ++g) {
            job.group_strips[g] = share.group_strips[g];
            job.tokens[g] = block_tokens;
            job.input_addr[g] = ep32_input_addr(g, tokens);
            job.output_addr[g] = ep32_output_addr(share, g, tokens);
            for (uint32_t s = 0; s < share.group_strips[g]; ++s) {
                const uint16_t *strip_bias =
                    w.bias[g].data() + size_t(share.strips[share.first[g] + s].second) * TT_MVMUL_TILE_DIM;
                for (uint32_t t = 0; t < block_tokens; ++t) {
                    bias.insert(bias.end(), strip_bias, strip_bias + TT_MVMUL_TILE_DIM);
                }
            }
        }
        write_tile_bytes(api, c.chip, coord, TT_EP32_OUTPUT_ADDR, bias.data(), bias.size() * sizeof(uint16_t));
        for (uint32_t e = 0; e < ep32_experts; ++e) {
            write_tile_bytes(api, c.chip, coord, ep32_input_addr(2u * e, tokens), w.input[e].data(),
                             w.input[e].size() * sizeof(uint16_t));
        }
        load_ep32_job(api, c.chip, coord, job);
    }
}

// Waits for every reader, holds it, and checks its outputs against `expected` (ep32_expected).
Ep32Run finish_ep32_experts(TtSimApi &api, const Ep32Chip &c, uint32_t nonce, uint32_t tokens,
                            const std::vector<std::vector<uint16_t>> &expected, double mhz) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    Ep32Run run;
    for (size_t r = 0; r < c.readers.size(); ++r) {
        const uint32_t coord = c.coords[r];
        ep32_run_span(run, finish_ep32_job(api, c.chip, coord, nonce, deadline, "EP32 expert bench"), r == 0);
        const Ep32Share &share = c.shares[r];
        std::vector<uint16_t> outputs((ep32_output_addr(share, 2u * ep32_experts, tokens) - TT_EP32_OUTPUT_ADDR) / 2u);
        read_tile_bytes(api, c.chip, coord, TT_EP32_OUTPUT_ADDR, outputs.data(), outputs.size() * 2u);
        for (uint32_t g = 0; g < 2u * ep32_experts; ++g) {
            const uint16_t *group = outputs.data() + (ep32_output_addr(share, g, tokens) - TT_EP32_OUTPUT_ADDR) / 2u;
            for (uint32_t t = 0; t < tokens; ++t) {
                for (uint32_t s = 0; s < share.group_strips[g]; ++s) {
                    const uint32_t strip = share.strips[share.first[g] + s].second;
                    const uint16_t *got = group + (s * ep32_block_tokens(tokens) + t) * TT_MVMUL_TILE_DIM;
                    const uint16_t *want = expected[g].data() + (size_t(strip) * tokens + t) * TT_MVMUL_TILE_DIM;
                    for (uint32_t i = 0; i < TT_MVMUL_TILE_DIM; ++i) {
                        if (got[i] != want[i]) {
                            throw std::runtime_error("EP32 expert bench: chip " + std::to_string(c.chip) + " group " +
                                                     std::to_string(g) + " strip " + std::to_string(strip) + " token " +
                                                     std::to_string(t) + " row " + std::to_string(i) + " is " +
                                                     std::to_string(got[i]) + ", the proxy has " +
                                                     std::to_string(want[i]));
                        }
                    }
                    run.checked += TT_MVMUL_TILE_DIM;
                }
            }
        }
    }
    run.us = double(run.end - run.start) / mhz;
    return run;
}

double ep32_floor_us(uint32_t repeats) {
    return double(repeats) * double(ep32_experts * (ep32_group_strips[0] + ep32_group_strips[1])) *
           TT_BFP8_STRIP_BYTES / (bh_dram_gbps * 1e3);
}

// A launch's base nonce: its phase bits (26 to 31) clear, its low 16 bits in 1..ep32_nonce_low so that no piece's or
// round's tag carries out of them and no tag or nonce is 0, and its count below half the count's range and two layers
// above 0, so that an ETH end's result not yet written (0) is before every nonce of a launch's first layers, the two
// before the first included (tt_nonce_before).
constexpr uint32_t ep32_nonce_low = 0x7FFFu;
uint32_t ep32_nonce() {
    return (uint32_t(std::chrono::steady_clock::now().time_since_epoch().count()) & (0x01FF0000u | ep32_nonce_low)) |
           0x20000u | 1u;
}

Ep32Run run_ep32_experts(TtSimApi &api, size_t chip, const std::vector<TensixWorker> &workers, uint32_t tokens,
                         double mhz) {
    const Ep32Weights w = ep32_weights(tokens);
    const Ep32Chip c = plan_ep32_chip(chip, workers);
    write_ep32_weights(api, c, w);
    const uint32_t nonce = ep32_nonce();
    load_ep32_experts(api, c, w, tokens, 1, nonce);
    start_ep32_jobs(api, chip, c.coords,
                    wall_clock_at(api, chip, c.coords.front(), mhz,
                                  std::chrono::steady_clock::now() + std::chrono::milliseconds(20)));
    return finish_ep32_experts(api, c, nonce, tokens, ep32_expected(w, tokens, 1), mhz);
}

// One strip of the token-block matmul and its tokens, with random values: BFP8 strips are gpt-oss's experts' (K =
// 2880), BFP4 strips DeepSeek's (any K), BF16 strips the attention projections' and the router's K-major tiles.
struct MatmulProbe {
    uint32_t weights; // TT_EP32_WEIGHTS_*
    uint32_t k_tiles, tokens;
    std::vector<uint8_t> strip;
    std::vector<float> bias;    // 16, bf16 values for bf16 outputs
    std::vector<uint16_t> rows; // tokens x K bf16
};

MatmulProbe matmul_probe_data(uint32_t weights, uint32_t k_tiles, uint32_t tokens) {
    if (weights == TT_EP32_WEIGHTS_BFP8 ? k_tiles != TT_MVMUL_K_TILES : !TT_STRIP_SECTIONS_WHOLE(k_tiles)) {
        throw std::runtime_error("matmul probe: BFP8 strips have K = 2880, BFP4 and BF16 strips whole banks of 4 tiles "
                                 "in each section");
    }
    std::mt19937 random(2027u + k_tiles);
    Ep32Normal normal(random, 1.0f);
    MatmulProbe p{weights, k_tiles, tokens, {}, {}, {}};
    if (weights == TT_EP32_WEIGHTS_BFP8) {
        p.strip.resize(TT_BFP8_STRIP_BYTES);
        ep32_random_bfp8_strip(random, p.strip.data());
    } else if (weights == TT_EP32_WEIGHTS_BFP4) {
        p.strip = ep32_random_bfp4_strip(random, k_tiles);
    } else {
        std::vector<uint16_t> tiles(size_t(k_tiles) * TT_MVMUL_BF16_A_TILE_BYTES / sizeof(uint16_t));
        for (uint16_t &x : tiles) {
            x = fp32_to_bf16(0.05f * normal());
        }
        p.strip.resize(tiles.size() * sizeof(uint16_t));
        std::memcpy(p.strip.data(), tiles.data(), p.strip.size());
    }
    for (uint32_t i = 0; i < TT_MVMUL_TILE_DIM; ++i) {
        p.bias.push_back(bf16_to_fp32(fp32_to_bf16(normal())));
    }
    p.rows.resize(size_t(tokens) * k_tiles * TT_MVMUL_TILE_DIM);
    for (uint16_t &x : p.rows) {
        x = fp32_to_bf16(normal());
    }
    return p;
}

// The token-block matmul's compute alone: the probe's strip, already in the worker's L1, applied `passes` times to its
// tokens in `layout` (TT_EP32_INPUT_*), its outputs in `output` format (TT_EP32_OUTPUT_*), checked against the proxy.
// Returns the cycles per strip.
uint32_t run_ep32_matmul_probe(TtSimApi &api, size_t chip, uint32_t coord, const MatmulProbe &p, uint32_t layout,
                               uint32_t output_format, double mhz) {
    constexpr uint32_t passes = 16;
    const uint32_t block_tokens = ep32_block_tokens(p.tokens);
    const std::vector<uint16_t> input = layout == TT_EP32_INPUT_PAIRS ? ep32_pair_input(p.rows, p.tokens, p.k_tiles)
                                                                      : ep32_input(p.rows, p.tokens, p.k_tiles);
    if (TT_EP32_INPUT_ADDR + input.size() * sizeof(uint16_t) > TT_EP32_INPUT_END ||
        TT_BFP8_STAGE_L1_ADDR + p.strip.size() > TT_EP32_JOB_ADDR) {
        throw std::runtime_error("matmul probe: " + std::to_string(p.tokens) + " tokens of K " +
                                 std::to_string(p.k_tiles * TT_MVMUL_TILE_DIM) + " do not fit in L1");
    }
    hold_ep32_worker(api, chip, coord);
    write_tile_bytes(api, chip, coord, TT_BFP8_STAGE_L1_ADDR, p.strip.data(), p.strip.size());
    write_tile_bytes(api, chip, coord, TT_EP32_INPUT_ADDR, input.data(), input.size() * sizeof(uint16_t));
    const bool fp32 = output_format == TT_EP32_OUTPUT_FP32;
    // Outputs as 32-bit words: FP32 bits, or bf16 bits in their low half.
    const auto encode = [&](float value) { return fp32 ? std::bit_cast<uint32_t>(value) : fp32_to_bf16(value); };
    std::vector<uint32_t> output;
    for (uint32_t t = 0; t < block_tokens; ++t) {
        for (float b : p.bias) {
            output.push_back(encode(b));
        }
    }
    const auto transfer = [&](bool write) {
        if (fp32) {
            write ? write_tile_bytes(api, chip, coord, TT_EP32_OUTPUT_ADDR, output.data(), output.size() * 4u)
                  : read_tile_bytes(api, chip, coord, TT_EP32_OUTPUT_ADDR, output.data(), output.size() * 4u);
            return;
        }
        std::vector<uint16_t> halves(output.begin(), output.end());
        if (write) {
            write_tile_bytes(api, chip, coord, TT_EP32_OUTPUT_ADDR, halves.data(), halves.size() * 2u);
        } else {
            read_tile_bytes(api, chip, coord, TT_EP32_OUTPUT_ADDR, halves.data(), halves.size() * 2u);
            std::copy(halves.begin(), halves.end(), output.begin());
        }
    };
    transfer(true);
    const uint32_t nonce = ep32_nonce();
    const TtEp32MatmulProbeJob job{nonce,
                                   0,
                                   TT_EP32_KIND_MATMUL_PROBE,
                                   passes,
                                   block_tokens,
                                   p.k_tiles,
                                   p.weights,
                                   TT_BFP8_STAGE_L1_ADDR,
                                   TT_EP32_INPUT_ADDR,
                                   TT_EP32_OUTPUT_ADDR,
                                   layout,
                                   output_format};
    const TtEp32Result result = run_ep32_job(api, chip, coord, mhz, job, "matmul probe");
    transfer(false);
    std::vector<uint32_t> b_values(size_t(p.k_tiles) * TT_MVMUL_TILE_DIM);
    std::vector<float> row(b_values.size());
    for (uint32_t t = 0; t < p.tokens; ++t) {
        for (size_t i = 0; i < row.size(); ++i) {
            row[i] = bf16_to_fp32(p.rows[t * row.size() + i]);
        }
        make_proxy_b_values(row.data(), p.k_tiles, b_values.data());
        uint32_t chain[TT_MVMUL_TILE_DIM];
        ep32_strip_chain(p.weights, p.strip.data(), p.k_tiles, b_values.data(), chain);
        for (uint32_t i = 0; i < TT_MVMUL_TILE_DIM; ++i) {
            uint32_t want = encode(p.bias[i]);
            for (uint32_t r = 0; r < passes; ++r) {
                want = fp32 ? pack_l1_acc_fp32_proxy(want, dst_decode_fp32_proxy(chain[i]))
                            : pack_l1_acc_bf16_proxy(uint16_t(want), pack_dst_bf16_proxy(chain[i]));
            }
            const uint32_t exponent = fp32 ? want >> 23 & 0xFFu : want >> 7 & 0xFFu;
            if (exponent == 0xFFu || output[t * TT_MVMUL_TILE_DIM + i] != want) {
                throw std::runtime_error("matmul probe: token " + std::to_string(t) + " row " + std::to_string(i) +
                                         " is " + std::to_string(output[t * TT_MVMUL_TILE_DIM + i]) +
                                         ", the proxy has " + std::to_string(want));
            }
        }
    }
    return (result.end - result.start) / passes;
}

// One round of the overlap bench: what ran, per chip, and the experts' starts on their chip's Tensix wall clock.
struct OverlapRound {
    std::vector<Ep32Run> experts;
    std::vector<uint32_t> start;
    A2aRun a2a;
};

struct OverlapBench {
    TtSimApi &api;
    double eth_mhz;
    EthPorts ports;
    EthGrid grid;
    std::vector<Ep32Chip> chips;
    Ep32Weights weights;
    std::vector<std::vector<uint16_t>> expected;
    uint32_t tokens, repeats, message, slot_bytes, iterations;
    double mhz;
};

// Loads what the round runs, then starts every chip's readers and ETH ends at one host time.
OverlapRound run_overlap_round(OverlapBench &b, bool experts, bool a2a) {
    // Time to post every chip's starts after the loads.
    constexpr auto lead = std::chrono::milliseconds(100);
    const uint32_t nonce = ep32_nonce();
    for (const Ep32Chip &c : b.chips) {
        if (experts) {
            load_ep32_experts(b.api, c, b.weights, b.tokens, b.repeats, nonce);
        }
    }
    A2aLaunch launch;
    if (a2a) {
        launch = launch_a2a(b.api, b.ports, b.grid, b.message, b.slot_bytes, b.iterations, false);
    }
    const auto at = std::chrono::steady_clock::now() + lead;
    OverlapRound round;
    for (const Ep32Chip &c : b.chips) {
        round.start.push_back(wall_clock_at(b.api, c.chip, c.coords.front(), b.mhz, at));
        if (experts) {
            start_ep32_jobs(b.api, c.chip, c.coords, round.start.back());
        }
        if (a2a) {
            start_a2a(b.api, launch, c.chip, at, b.eth_mhz);
        }
    }
    if (std::chrono::steady_clock::now() > at) {
        throw std::runtime_error("overlap bench: the starts took longer to post than their lead");
    }
    if (a2a) {
        round.a2a = finish_a2a(b.api, launch, b.chips.size(), b.eth_mhz);
    }
    for (const Ep32Chip &c : b.chips) {
        if (experts) {
            round.experts.push_back(finish_ep32_experts(b.api, c, nonce, b.tokens, b.expected, b.mhz));
        }
    }
    return round;
}

std::string ep32_spread(const std::vector<Ep32Run> &runs, double floor_us) {
    std::vector<double> us;
    for (const Ep32Run &run : runs) {
        us.push_back(run.us);
    }
    std::sort(us.begin(), us.end());
    char line[160];
    std::snprintf(line, sizeof(line), "per chip min %.1f median %.1f max %.1f us, slowest at %.1f%% of the DRAM floor",
                  us.front(), us[us.size() / 2], us.back(), 100.0 * floor_us / us.back());
    return line;
}

// Experts on every chip, an all-to-all over the grid, and both at once, each chip's readers and ETH ends starting at
// the same wall-clock time. The all-to-all's workers hold its messages, so they read no strips.
void run_ep32_overlap(TtSimApi &api, size_t chip_count, uint32_t tokens, uint32_t repeats, uint32_t message,
                      uint32_t slot_bytes, uint32_t iterations) {
    const EthPorts ports = scan_eth_ports(api, chip_count);
    std::vector<Ep32Chip> chips;
    for (size_t chip = 0; chip < chip_count; ++chip) {
        std::vector<TensixWorker> workers = chip_workers(api, chip);
        std::erase_if(workers, [](const TensixWorker &w) { return ep32_holds(a2a_workers, w.coord); });
        chips.push_back(plan_ep32_chip(chip, workers));
    }
    const double mhz = tile_clock_mhz(api, 0, chips.front().coords.front());
    const double eth_mhz = eth_clock_mhz(api, mesh_ends(ports).front());
    Ep32Weights weights = ep32_weights(tokens);
    std::vector<std::vector<uint16_t>> expected = ep32_expected(weights, tokens, repeats);
    OverlapBench b{api,
                   eth_mhz,
                   ports,
                   label_eth_grid(ports),
                   std::move(chips),
                   std::move(weights),
                   std::move(expected),
                   tokens,
                   repeats,
                   message,
                   slot_bytes,
                   iterations,
                   mhz};
    for (const Ep32Chip &c : b.chips) {
        write_ep32_weights(api, c, b.weights);
    }
    const double floor_us = ep32_floor_us(repeats);
    const OverlapRound experts = run_overlap_round(b, true, false);
    const OverlapRound a2a = run_overlap_round(b, false, true);
    const OverlapRound both = run_overlap_round(b, true, true);
    std::printf("experts, %u tokens each, %u pass(es), %zu readers per chip (floor %.1f us):\n", tokens, repeats,
                b.chips.front().readers.size(), floor_us);
    std::printf("  alone:    %s\n", ep32_spread(experts.experts, floor_us).c_str());
    std::printf("  together: %s\n", ep32_spread(both.experts, floor_us).c_str());
    std::printf("all-to-all, %u B per pair x %u (floor %.1f us):\n", message, iterations, a2a.a2a.floor_us);
    std::printf("  alone:    %.1f us, %.1f%% of its floor\n", a2a.a2a.us, 100.0 * a2a.a2a.floor_us / a2a.a2a.us);
    std::printf("  together: %.1f us, %.1f%% of its floor\n", both.a2a.us, 100.0 * both.a2a.floor_us / both.a2a.us);
    double late = both.a2a.late_us, margin = 1e30;
    for (size_t chip = 0; chip < chip_count; ++chip) {
        const Ep32Run &run = both.experts[chip];
        late = std::max(late, double(int32_t(run.start - both.start[chip])) / b.mhz);
        margin = std::min(margin, double(int32_t(run.end - both.start[chip])) / b.mhz - both.a2a.end_us[chip]);
    }
    std::printf("  together: every reader and end began within %.2f us of the start; on the tightest chip the "
                "all-to-all ends %.1f us before the experts (negative: after)\n",
                late, margin);
}

// One of a chip's own pieces of a transfer: the slot in its ETH tile (`coord`, `addr`) that a producer writes, and the
// piece's part of the message (offset and bytes).
struct XferOwnSlot {
    uint32_t coord, addr, piece, offset, bytes;
};

// The slots of the pieces chip `chip` sends itself (no feeder) in `plan`, in stream and entry order.
std::vector<XferOwnSlot> xfer_own_slots(const XferPlan &plan, size_t chip) {
    std::vector<XferOwnSlot> slots;
    for (const XferStream &stream : plan.streams) {
        const EthEnd end = plan.ends[stream.sender].end;
        if (stream.feeder != TT_XFER_NONE || end.chip != chip) {
            continue;
        }
        for (const XferEntry &e : stream.entries) {
            const XferPiece &piece = plan.pieces[e.piece];
            slots.push_back({eth_coord(end.channel), e.src, e.piece, piece.offset, piece.bytes});
        }
    }
    return slots;
}

// The first `n` of `workers` not in `taken`, for `what` on chip `chip`.
std::vector<uint32_t> ep32_free_workers(size_t chip, const std::vector<TensixWorker> &workers,
                                        const std::vector<uint32_t> &taken, size_t n, const std::string &what) {
    std::vector<uint32_t> free;
    for (const TensixWorker &w : workers) {
        if (free.size() < n && !ep32_holds(taken, w.coord)) {
            free.push_back(w.coord);
        }
    }
    if (free.size() < n) {
        throw std::runtime_error("chip " + std::to_string(chip) + " has too few workers for " + what);
    }
    return free;
}

// The broadcast rectangle on NoC 1 over every worker, and its Tensix tiles, each of which acknowledges a broadcast; an
// error unless every Tensix position of the rectangle is a worker.
std::pair<uint32_t, uint32_t> ep32_worker_rect(const std::vector<TensixWorker> &workers) {
    uint32_t x0 = 63, y0 = 63, x1 = 0, y1 = 0;
    for (const TensixWorker &w : workers) {
        x0 = std::min(x0, w.coord & 63u);
        x1 = std::max(x1, w.coord & 63u);
        y0 = std::min(y0, w.coord >> 6);
        y1 = std::max(y1, w.coord >> 6);
    }
    uint32_t tiles = 0;
    for (uint32_t x = x0; x <= x1; ++x) {
        if (x == 8u || x == 9u) {
            continue;
        }
        for (uint32_t y = y0; y <= y1; ++y, ++tiles) {
            const uint32_t coord = x | y << 6;
            if (std::none_of(workers.begin(), workers.end(), [&](const TensixWorker &w) { return w.coord == coord; })) {
                throw std::runtime_error("Tensix tile " + std::to_string(x) + "," + std::to_string(y) +
                                         " of the broadcast rectangle is not a worker");
            }
        }
    }
    return {tt_noc_rect(1u, x0, y0, x1, y1), tiles};
}

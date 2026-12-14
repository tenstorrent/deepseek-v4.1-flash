// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// EP32 attention (ep32.h): one user's 8 query heads over chunks of 16-position blocks, its device layouts and its
// proxy; a one-chunk probe, and the stream of many users' chunks from DRAM. Included by tt_backend.cpp after
// tt_ep32.cpp.

constexpr uint32_t attn_heads = TT_EP32_ATTN_HEADS, attn_block = TT_EP32_ATTN_BLOCK;
constexpr uint32_t attn_head_dim = TT_GPT_OSS_HEAD_SIZE, attn_dim_tiles = attn_head_dim / 16u;
static_assert(attn_dim_tiles == 4u);

// A partial's (ep32.h) FP32 words: head h's O for dim tile d, sum and maximum in column j.
constexpr uint32_t attn_partial_words = TT_EP32_ATTN_MERGERS * TT_EP32_ATTN_GROUP_ROWS * 16u;

uint32_t attn_group_row(uint32_t h, uint32_t row) {
    return (h / TT_EP32_ATTN_GROUP_HEADS) * TT_EP32_ATTN_GROUP_ROWS + row + h % TT_EP32_ATTN_GROUP_HEADS;
}

uint32_t attn_o_at(uint32_t d, uint32_t h, uint32_t j) {
    return attn_group_row(h, d * TT_EP32_ATTN_GROUP_HEADS) * 16u + j;
}

uint32_t attn_sum_at(uint32_t h, uint32_t j) {
    return attn_group_row(h, 4u * TT_EP32_ATTN_GROUP_HEADS) * 16u + j;
}

uint32_t attn_max_at(uint32_t h, uint32_t j) {
    return attn_group_row(h, 5u * TT_EP32_ATTN_GROUP_HEADS) * 16u + j;
}

// Head group g's part of a partial, as its merger receives it.
const uint32_t *attn_group_part(const std::vector<uint32_t> &partial, uint32_t g) {
    return partial.data() + g * TT_EP32_ATTN_GROUP_ROWS * 16u;
}

// One user's chunk in natural layouts: q [head][dim], K and V [position][dim], all bf16. K and V fill whole blocks;
// the positions past `positions` in the last block are not the user's.
struct AttnChunk {
    uint32_t positions = 0;
    std::vector<uint16_t> q, k, v;
};

uint32_t attn_chunk_blocks(uint32_t positions) {
    return (positions + attn_block - 1u) / attn_block;
}

AttnChunk attn_random_chunk(uint32_t positions, uint32_t seed) {
    std::mt19937 random(seed);
    Ep32Normal normal(random, 1.0f);
    const uint32_t held = attn_chunk_blocks(positions) * attn_block;
    AttnChunk c{positions, std::vector<uint16_t>(attn_heads * attn_head_dim),
                std::vector<uint16_t>(held * attn_head_dim), std::vector<uint16_t>(held * attn_head_dim)};
    // Scores of a few units, so the exponentials span many binades.
    for (uint16_t &x : c.q) {
        x = fp32_to_bf16(2.0f * normal());
    }
    // Past the user's positions, large values that would show in any output they leaked into.
    for (std::vector<uint16_t> *kv : {&c.k, &c.v}) {
        for (size_t i = 0; i < kv->size(); ++i) {
            (*kv)[i] = fp32_to_bf16((i < positions * attn_head_dim ? 1.0f : 1e4f) * normal());
        }
    }
    return c;
}

// A bf16 value's high part, its last mantissa bit cleared, and the low remainder; both are exact in SrcB.
uint16_t attn_q_high(uint16_t x) {
    return x & 0xFFFEu;
}

uint16_t attn_q_low(uint16_t x) {
    return fp32_to_bf16(bf16_to_fp32(x) - bf16_to_fp32(attn_q_high(x)));
}

// q as the scores' SrcB rows: [dim tile][high, low][head][16].
std::vector<uint16_t> attn_q_tiles(const std::vector<uint16_t> &q) {
    std::vector<uint16_t> tiles(TT_EP32_ATTN_Q_ROWS * 16u);
    for (uint32_t d = 0; d < attn_dim_tiles; ++d) {
        for (uint32_t h = 0; h < attn_heads; ++h) {
            for (uint32_t i = 0; i < 16u; ++i) {
                const uint16_t x = q[h * attn_head_dim + d * 16u + i];
                tiles[((2u * d) * attn_heads + h) * 16u + i] = attn_q_high(x);
                tiles[((2u * d + 1u) * attn_heads + h) * 16u + i] = attn_q_low(x);
            }
        }
    }
    return tiles;
}

// K or V as [block][dim tile][16 positions][16 dims].
std::vector<uint16_t> attn_kv_tiles(const std::vector<uint16_t> &kv, uint32_t blocks) {
    std::vector<uint16_t> tiles(blocks * attn_block * attn_head_dim);
    for (uint32_t b = 0; b < blocks; ++b) {
        for (uint32_t d = 0; d < attn_dim_tiles; ++d) {
            for (uint32_t p = 0; p < attn_block; ++p) {
                for (uint32_t i = 0; i < 16u; ++i) {
                    tiles[((b * attn_dim_tiles + d) * attn_block + p) * 16u + i] =
                        kv[(b * attn_block + p) * attn_head_dim + d * 16u + i];
                }
            }
        }
    }
    return tiles;
}

// 2^x as exp2_quadratic_parts (kernels.sfpu) rounds it with `magic`, the scale's exponent the rounded value's low bits
// plus `bias`.
static uint32_t exp2_quadratic_with(uint32_t x, uint32_t magic, uint32_t bias) {
    const uint32_t d = sfpu_max_bits(x, 0xC2C80000u);
    const uint32_t rounded = sfpu_add_bh(d, magic);
    const uint32_t f = sfpu_add_bh(d, sfpu_add_bh(rounded, magic ^ 0x80000000u) ^ 0x80000000u);
    const uint32_t p = sfpu_mad_bh(sfpu_mad_bh(f, 0x3E75A31Au, 0x3F33F488u), f, 0x3F800000u);
    return sfpu_mul_bh(((rounded + bias) & 0xFFu) << 23, p);
}

// exp2_quadratic (kernels.sfpu) of `x`.
uint32_t exp2_quadratic_proxy(uint32_t x) {
    return exp2_quadratic_with(x, 0x4B400000u, 127u);
}

// exp2_biased_pair (kernels.sfpu) of `x`.
uint32_t exp2_biased_proxy(uint32_t x) {
    return exp2_quadratic_with(x, 0x4B40007Fu, 0u);
}

// sfpu_ep32_attn_exp: exp(score - maximum) as exp2_quadratic of (score - maximum) log2(e).
uint32_t attn_exp_proxy(uint32_t score, uint32_t maximum) {
    return exp2_quadratic_proxy(sfpu_mul_bh(sfpu_add_bh(score, maximum ^ 0x80000000u), 0x3FB8AA3Bu));
}

// SFPSWAP's maximum: sign-magnitude order, so -0 < +0.
float attn_max(float a, float b) {
    const auto key = [](float x) {
        const uint32_t bits = std::bit_cast<uint32_t>(x);
        return bits >> 31 ? -int64_t(bits & 0x7FFFFFFFu) - 1 : int64_t(bits);
    };
    return key(b) > key(a) ? b : a;
}

// The device's chunk partial (ep32.h), as FP32 bits: scores as four MVMUL chains of two fidelity phases (q's high
// and low parts, even and odd dim tiles), folded and scaled on the SFPU; per-head maxima; P = exp(score - maximum)
// packed to bf16; then P's products with V and with ones, accumulated block by block.
std::vector<uint32_t> attn_chunk_proxy(const AttnChunk &c) {
    const uint32_t blocks = attn_chunk_blocks(c.positions);
    uint32_t q_b[2][attn_heads][attn_dim_tiles][16];
    for (uint32_t h = 0; h < attn_heads; ++h) {
        for (uint32_t d = 0; d < attn_dim_tiles; ++d) {
            for (uint32_t k = 0; k < 16u; ++k) {
                const uint16_t x = c.q[h * attn_head_dim + d * 16u + k];
                q_b[0][h][d][k] = src_from_bf16_proxy(attn_q_high(x));
                q_b[1][h][d][k] = src_from_bf16_proxy(attn_q_low(x));
            }
        }
    }
    const auto kv_at = [](const std::vector<uint16_t> &kv, uint32_t position, uint32_t dim) {
        return src_from_bf16_proxy(kv[position * attn_head_dim + dim]);
    };
    uint32_t srca[16][16];
    std::vector<float> scores(blocks * attn_heads * attn_block);
    float maximum[attn_heads];
    std::fill(maximum, maximum + attn_heads, -std::numeric_limits<float>::infinity());
    for (uint32_t b = 0; b < blocks; ++b) {
        uint32_t chains[4][attn_heads][16] = {};
        for (uint32_t phase = 0; phase < 2u; ++phase) {
            for (uint32_t d = 0; d < attn_dim_tiles; ++d) {
                for (uint32_t k = 0; k < 16u; ++k) {
                    for (uint32_t j = 0; j < 16u; ++j) {
                        srca[k][j] = kv_at(c.k, b * attn_block + j, d * 16u + k);
                    }
                }
                for (uint32_t h = 0; h < attn_heads; ++h) {
                    tt_mvmul_row(srca, q_b[0][h][d], phase, chains[d % 2u][h]);
                    tt_mvmul_row(srca, q_b[1][h][d], phase, chains[2u + d % 2u][h]);
                }
            }
        }
        for (uint32_t h = 0; h < attn_heads; ++h) {
            for (uint32_t j = 0; j < attn_block; ++j) {
                const auto chain = [&](uint32_t i) { return dst_decode_fp32_proxy(chains[i][h][j]); };
                const uint32_t sum = sfpu_add_bh(sfpu_add_bh(chain(0), chain(1)), sfpu_add_bh(chain(2), chain(3)));
                const float score = b * attn_block + j < c.positions
                                        ? std::bit_cast<float>(sfpu_mul_bh(sum, 0x3E000000u))
                                        : -std::numeric_limits<float>::infinity();
                scores[(b * attn_heads + h) * attn_block + j] = score;
                maximum[h] = attn_max(maximum[h], score);
            }
        }
    }
    uint32_t out[attn_dim_tiles][attn_heads][16] = {}, sums[attn_heads][16] = {};
    uint32_t ones[16][16];
    std::fill(&ones[0][0], &ones[0][0] + 256, src_from_bf16_proxy(0x3F80u));
    for (uint32_t b = 0; b < blocks; ++b) {
        uint32_t p_b[attn_heads][16];
        for (uint32_t h = 0; h < attn_heads; ++h) {
            for (uint32_t j = 0; j < attn_block; ++j) {
                const uint32_t p =
                    b * attn_block + j < c.positions
                        ? attn_exp_proxy(std::bit_cast<uint32_t>(scores[(b * attn_heads + h) * attn_block + j]),
                                         std::bit_cast<uint32_t>(maximum[h]))
                        : 0u;
                p_b[h][j] = src_from_bf16_proxy(pack_dst_bf16_proxy(dst_encode_fp32_proxy(p)));
            }
        }
        for (uint32_t phase = 0; phase < 2u; ++phase) {
            for (uint32_t d = 0; d < attn_dim_tiles; ++d) {
                for (uint32_t k = 0; k < 16u; ++k) {
                    for (uint32_t j = 0; j < 16u; ++j) {
                        srca[k][j] = kv_at(c.v, b * attn_block + k, d * 16u + j);
                    }
                }
                for (uint32_t h = 0; h < attn_heads; ++h) {
                    tt_mvmul_row(srca, p_b[h], phase, out[d][h]);
                }
            }
        }
        for (uint32_t phase = 0; phase < 2u; ++phase) {
            for (uint32_t h = 0; h < attn_heads; ++h) {
                tt_mvmul_row(ones, p_b[h], phase, sums[h]);
            }
        }
    }
    std::vector<uint32_t> partial(attn_partial_words);
    for (uint32_t j = 0; j < 16u; ++j) {
        for (uint32_t h = 0; h < attn_heads; ++h) {
            for (uint32_t d = 0; d < attn_dim_tiles; ++d) {
                partial[attn_o_at(d, h, j)] = dst_decode_fp32_proxy(out[d][h][j]);
            }
            partial[attn_sum_at(h, j)] = dst_decode_fp32_proxy(sums[h][j]);
            partial[attn_max_at(h, j)] = std::bit_cast<uint32_t>(maximum[h]);
        }
    }
    return partial;
}

// Throws if a partial differs from the proxy's, naming the rows that differ and the first value.
void check_attn_partial(const std::vector<uint32_t> &partial, const std::vector<uint32_t> &expected,
                        const std::string &what) {
    size_t wrong = 0;
    std::string first, rows;
    for (size_t i = 0; i < partial.size(); ++i) {
        if (partial[i] == expected[i]) {
            continue;
        }
        if (rows.empty() || i / 16u != size_t(std::stoul(rows.substr(rows.rfind(' ') + 1)))) {
            rows += " " + std::to_string(i / 16u);
        }
        if (!wrong++) {
            char line[160];
            std::snprintf(line, sizeof(line), "row %zu column %zu is %08x (%g), the proxy has %08x (%g)", i / 16u,
                          i % 16u, partial[i], std::bit_cast<float>(partial[i]), expected[i],
                          std::bit_cast<float>(expected[i]));
            first = line;
        }
    }
    if (wrong) {
        throw std::runtime_error(what + ": " + std::to_string(wrong) + " of " + std::to_string(partial.size()) +
                                 " partial values differ, in rows" + rows + "; first " + first);
    }
}

constexpr uint32_t attn_kv_block_bytes = attn_dim_tiles * TT_EP32_ATTN_TILE_BYTES;
constexpr uint32_t attn_partial_bytes = attn_partial_words * sizeof(uint32_t);
const std::vector<uint16_t> attn_ones(attn_dim_tiles * 256u, 0x3F80u);

// L1 of the chunk probe's worker.
constexpr uint32_t attn_probe_q = TT_EP32_INPUT_ADDR, attn_probe_k = attn_probe_q + 0x1000u;
constexpr uint32_t attn_probe_v = attn_probe_k + 0x4000u, attn_probe_p = attn_probe_v + 0x5000u;
constexpr uint32_t attn_probe_partial = attn_probe_p + 0x1000u;
static_assert(TT_EP32_ATTN_KV_BYTES <= 0x4000u);
static_assert(attn_probe_partial + attn_partial_bytes <= TT_EP32_INPUT_END);

// One chunk of `positions` positions on the chip's first worker, checked against the proxy; returns its cycles.
uint32_t run_ep32_attn_probe(TtSimApi &api, size_t chip, uint32_t coord, uint32_t positions, uint32_t seed,
                             double mhz) {
    if (positions == 0 || positions > TT_EP32_ATTN_MAX_BLOCKS * attn_block) {
        throw std::runtime_error("an attention chunk has 1 to " + std::to_string(TT_EP32_ATTN_MAX_BLOCKS * attn_block) +
                                 " positions");
    }
    const AttnChunk c = attn_random_chunk(positions, seed);
    const uint32_t blocks = attn_chunk_blocks(positions);
    const std::vector<uint16_t> q = attn_q_tiles(c.q), k = attn_kv_tiles(c.k, blocks), v = attn_kv_tiles(c.v, blocks);
    hold_ep32_worker(api, chip, coord);
    write_tile_bytes(api, chip, coord, attn_probe_q, q.data(), q.size() * 2u);
    write_tile_bytes(api, chip, coord, attn_probe_k, k.data(), k.size() * 2u);
    write_tile_bytes(api, chip, coord, attn_probe_v, v.data(), v.size() * 2u);
    write_tile_bytes(api, chip, coord, attn_probe_v + blocks * attn_kv_block_bytes, attn_ones.data(),
                     attn_ones.size() * 2u);
    const std::vector<uint32_t> poison(attn_partial_words, 0xDEADBEEFu);
    write_tile_bytes(api, chip, coord, attn_probe_partial, poison.data(), attn_partial_bytes);
    const TtEp32AttnChunkJob job{ep32_nonce(),
                                 0,
                                 TT_EP32_KIND_ATTN_CHUNK,
                                 positions,
                                 attn_probe_q,
                                 attn_probe_k,
                                 attn_probe_v,
                                 attn_probe_p,
                                 attn_probe_partial};
    const TtEp32Result result = run_ep32_job(api, chip, coord, mhz, job, "attention probe");
    std::vector<uint32_t> partial(poison.size());
    read_tile_bytes(api, chip, coord, attn_probe_partial, partial.data(), attn_partial_bytes);
    check_attn_partial(partial, attn_chunk_proxy(c), "attention probe");
    return result.end - result.start;
}

// The streaming bench: users of up to attn_context positions on one chip, in chunks of up to
// TT_EP32_ATTN_MAX_BLOCKS blocks.
constexpr uint32_t attn_context = 4096u;
constexpr uint32_t attn_chunk_positions = TT_EP32_ATTN_MAX_BLOCKS * attn_block;
constexpr uint32_t attn_chunks = attn_context / attn_chunk_positions;
static_assert(attn_chunks % bh_dram_channels == 0);
constexpr uint32_t attn_q_bytes = TT_EP32_ATTN_Q_ROWS * 16u * sizeof(uint16_t);
// A wave's users: 16 pairs, one set of mergers.
constexpr uint32_t attn_wave_users = 32u;
constexpr uint32_t attn_slot_bytes = 2u * TT_EP32_ATTN_KV_BYTES;

// A layer's KV slots in a channel: a chip's users' chunks, spread over the channels (attn_kv_placement).
constexpr uint32_t attn_layer_slots = TT_EP32_KV_SLOTS;
constexpr uint32_t attn_layer_kv_bytes = attn_layer_slots * attn_slot_bytes;

// Where K of a KV slot of layer `layer` starts in its channel, V TT_EP32_ATTN_KV_BYTES on; each layer's slots follow
// the one before's.
uint32_t attn_slot_addr(uint32_t slot, uint32_t layer) {
    const uint64_t addr = ep32_kv_dram + uint64_t(layer) * attn_layer_kv_bytes + uint64_t(slot) * attn_slot_bytes;
    if (slot >= attn_layer_slots || addr + attn_slot_bytes > UINT32_MAX) {
        throw std::runtime_error("KV slot " + std::to_string(slot) + " of layer " + std::to_string(layer) +
                                 " passes its layer's slots or its channel's 4 GB");
    }
    return uint32_t(addr);
}

// L1 of a streaming reader: its channel's unit list, P and the two stages, each 64-byte aligned for the unpackers; from
// attn_stream_partials, above the MoE readers' biases in the output region (tt_ep32_l1.cpp), the two partial slots,
// then this reader's ready flags (TtEp32AttnJob), each in a 16-byte word of its own.
constexpr uint32_t attn_stream_max_units = 256u;
constexpr uint32_t attn_stream_units = TT_EP32_INPUT_ADDR;
constexpr uint32_t attn_stream_p = attn_stream_units + attn_stream_max_units * sizeof(TtEp32AttnUnit);
constexpr uint32_t attn_stream_stages = attn_stream_p + TT_EP32_ATTN_MAX_BLOCKS * attn_heads * 16u * sizeof(uint16_t);
static_assert(attn_stream_p % 64u == 0 && attn_stream_stages % 64u == 0 && TT_EP32_ATTN_STAGE_BYTES % 64u == 0);
static_assert(attn_stream_stages + 2u * TT_EP32_ATTN_STAGE_BYTES <= TT_EP32_INPUT_END);
// A reader's prefetched stages (TtEp32AttnJob prefetch), past the pickers' messages and AG8's landing, in the L1 the
// MoE readers keep their strip ring in, which is free from the MoE's end to the next layer's RS8 (tt_ep32_l1.cpp).
constexpr uint32_t attn_stream_prefetch = TT_EP32_IMAGE_END + 0x17400u;
constexpr uint32_t attn_stream_prefetch_end = attn_stream_prefetch + TT_EP32_ATTN_PREFETCH * TT_EP32_ATTN_STAGE_BYTES;
static_assert(attn_stream_prefetch % 64u == 0 && attn_stream_prefetch_end <= TT_EP32_ROWS_ADDR);
constexpr uint32_t attn_stream_partials = 0x170000u;
constexpr uint32_t attn_stream_ready = attn_stream_partials + 2u * attn_partial_bytes;
// The ready flags, one a wave (TtEp32AttnJob).
constexpr uint32_t attn_stream_ready_end = attn_stream_ready + TT_EP32_ATTN_WAVES * TT_EP32_FLAG_STRIDE;
static_assert(attn_stream_partials >= TT_EP32_OUTPUT_ADDR && attn_stream_ready_end <= ep32_counters_addr);

// Each user's query comes from its own seed and serves all of its chunks.
std::vector<uint16_t> attn_user_query(uint32_t user) {
    return attn_random_chunk(0, user << 16).q;
}

// The positions in chunk `chunk` of a user with `context` positions.
uint32_t attn_positions_in_chunk(uint32_t context, uint32_t chunk) {
    return std::min(attn_chunk_positions, context - chunk * attn_chunk_positions);
}

// Chunk `chunk` of a user with `context` positions.
AttnChunk attn_stream_chunk(uint32_t user, uint32_t chunk, uint32_t context) {
    AttnChunk c = attn_random_chunk(attn_positions_in_chunk(context, chunk), (user << 16) + chunk + 1u);
    c.q = attn_user_query(user);
    return c;
}

uint32_t attn_user_chunks(uint32_t context) {
    return (context + attn_chunk_positions - 1u) / attn_chunk_positions;
}

struct AttnStreamUnit {
    uint32_t user, chunk, slot;
};

using AttnChannels = std::array<std::vector<AttnStreamUnit>, bh_dram_channels>;

// The users the KV cache places a launch's `users` among (tt_ep32_kv_slot): whole waves of attn_wave_users.
uint32_t attn_kv_users(size_t users) {
    if (users == 0 || users > TT_EP32_ATTN_WAVES * attn_wave_users) {
        throw std::runtime_error("attention: " + std::to_string(users) + " users, the KV cache holds 1 to " +
                                 std::to_string(TT_EP32_ATTN_WAVES * attn_wave_users));
    }
    return uint32_t((users + attn_wave_users - 1u) / attn_wave_users * attn_wave_users);
}

// The users' chunks where the KV cache holds them (tt_ep32_kv_channel, tt_ep32_kv_slot), whatever the contexts, so that
// a chunk stays where it is as they grow, from launch to launch. Returns each channel's chunks in slot order.
AttnChannels attn_kv_placement(const std::vector<uint32_t> &contexts) {
    static_assert(TT_EP32_KV_CHANNELS == bh_dram_channels && attn_slot_bytes == TT_EP32_KV_SLOT_BYTES);
    const uint32_t users = attn_kv_users(contexts.size());
    AttnChannels channels;
    for (uint32_t chunk = 0; chunk < attn_chunks; ++chunk) {
        for (uint32_t user = 0; user < contexts.size(); ++user) {
            if (chunk >= attn_user_chunks(contexts[user])) {
                continue;
            }
            const uint32_t slot = tt_ep32_kv_slot(user, chunk, users);
            if (slot >= attn_layer_slots) {
                throw std::runtime_error("attention: " + std::to_string(contexts.size()) + " users reach chunk " +
                                         std::to_string(chunk) + ", past the KV cache's " +
                                         std::to_string(attn_layer_slots) + " slots a channel");
            }
            channels[tt_ep32_kv_channel(user, chunk)].push_back({user, chunk, slot});
        }
    }
    return channels;
}

// Whether the chunk takes K and V rows that qkv writes in the launch: its user's last at the first step's contexts, or
// one the user reaches in a later step.
bool attn_takes_rows(const std::vector<uint32_t> &contexts, const AttnStreamUnit &u) {
    return u.chunk + 1u >= attn_user_chunks(contexts[u.user]);
}

// A sliding-window layer's contexts: at most 128, the one ring chunk it keeps per user.
std::vector<uint32_t> attn_window_contexts(std::vector<uint32_t> contexts) {
    for (uint32_t &c : contexts) {
        c = std::min(c, attn_chunk_positions);
    }
    return contexts;
}

// The contexts at the last of `steps` steps from the first step's `contexts`, a sliding-window layer's with `window`:
// the KV slots a launch places.
std::vector<uint32_t> attn_run_contexts(std::vector<uint32_t> contexts, uint32_t steps, bool window) {
    for (uint32_t &c : contexts) {
        c += steps - 1u;
    }
    return window ? attn_window_contexts(contexts) : contexts;
}

// Each channel's chunks over `steps` steps from the first step's `contexts` (attn_run_contexts), in the order its
// readers take them in turn: wave by wave, so that a wave's merges finish as its chunks do; within a wave the chunks
// that take rows in the launch after the rest, so that the prefetch (TtEp32AttnJob) takes none, and longest first
// within each, so the short ones fill in at the end.
AttnChannels attn_read_order(const std::vector<uint32_t> &contexts, uint32_t steps, bool window) {
    const std::vector<uint32_t> first = window ? attn_window_contexts(contexts) : contexts;
    const std::vector<uint32_t> last = attn_run_contexts(contexts, steps, window);
    AttnChannels channels = attn_kv_placement(last);
    const auto key = [&](const AttnStreamUnit &u) {
        return std::tuple(u.user / attn_wave_users, attn_takes_rows(first, u),
                          0u - attn_chunk_blocks(attn_positions_in_chunk(last[u.user], u.chunk)));
    };
    for (std::vector<AttnStreamUnit> &units : channels) {
        std::stable_sort(units.begin(), units.end(),
                         [&](const AttnStreamUnit &a, const AttnStreamUnit &b) { return key(a) < key(b); });
    }
    return channels;
}

// The bench's contexts: every user at `context`, or with `mixed` each drawn from 1..context with a fixed seed; with
// `window`, a sliding-window layer's (attn_window_contexts).
std::vector<uint32_t> attn_bench_contexts(uint32_t users, uint32_t context, bool mixed, bool window) {
    std::mt19937 random(0xC0DEu);
    std::uniform_int_distribution<uint32_t> draw(1u, context);
    std::vector<uint32_t> contexts(users);
    for (uint32_t &c : contexts) {
        c = mixed ? draw(random) : context;
    }
    return window ? attn_window_contexts(contexts) : contexts;
}

// The K and V bytes read: every block holding one of the users' positions.
double attn_stream_floor_us(const std::vector<uint32_t> &contexts) {
    double positions = 0;
    for (uint32_t context : contexts) {
        positions += double(attn_chunk_blocks(context % attn_chunk_positions) * attn_block) +
                     double(context / attn_chunk_positions * attn_chunk_positions);
    }
    return positions * 2u * attn_head_dim * sizeof(uint16_t) / (bh_dram_gbps * 1e3);
}

// A user's sinks: one bf16 logit per head.
std::vector<uint16_t> attn_user_sinks(uint32_t user) {
    std::mt19937 random(0x5EED0000u + user);
    Ep32Normal normal(random, 2.0f);
    std::vector<uint16_t> sinks(attn_heads);
    for (uint16_t &s : sinks) {
        s = fp32_to_bf16(normal());
    }
    return sinks;
}

// The benches' users' sinks, attn_user_sinks each, the same in every wave (a merger serves a place in every wave).
std::vector<std::vector<uint16_t>> attn_bench_sinks(uint32_t users) {
    std::vector<std::vector<uint16_t>> sinks;
    for (uint32_t u = 0; u < users; ++u) {
        sinks.push_back(attn_user_sinks(u % attn_wave_users));
    }
    return sinks;
}

// The sink partial (ep32.h): O zero, sums one, the maxima each head's sink.
std::vector<uint32_t> attn_sink_partial(const std::vector<uint16_t> &sinks) {
    std::vector<uint32_t> partial(attn_partial_words);
    for (uint32_t h = 0; h < attn_heads; ++h) {
        for (uint32_t j = 0; j < 16u; ++j) {
            partial[attn_sum_at(h, j)] = 0x3F800000u;
            partial[attn_max_at(h, j)] = uint32_t(sinks[h]) << 16;
        }
    }
    return partial;
}

// sfpu_ep32_attn_merge: folds `next` into `run`, lane by lane.
void attn_merge_proxy(std::vector<uint32_t> &run, const std::vector<uint32_t> &next) {
    for (uint32_t h = 0; h < attn_heads; ++h) {
        for (uint32_t j = 0; j < 16u; ++j) {
            const uint32_t m_run = run[attn_max_at(h, j)], m_next = next[attn_max_at(h, j)];
            const uint32_t m = sfpu_add_bh(m_run, m_next ^ 0x80000000u) >> 31 ? m_next : m_run;
            const uint32_t a =
                std::bit_cast<uint32_t>(attention_exp_sfpu(std::bit_cast<float>(m_run), std::bit_cast<float>(m)));
            const uint32_t b =
                std::bit_cast<uint32_t>(attention_exp_sfpu(std::bit_cast<float>(m_next), std::bit_cast<float>(m)));
            run[attn_max_at(h, j)] = m;
            for (uint32_t i : {attn_sum_at(h, j), attn_o_at(0, h, j), attn_o_at(1u, h, j), attn_o_at(2u, h, j),
                               attn_o_at(3u, h, j)}) {
                run[i] = sfpu_mad_bh(a, run[i], sfpu_mul_bh(b, next[i]));
            }
        }
    }
}

// sfpu_ep32_attn_normalize, then the bf16 pack: O over the sums as [4 dim tiles][8 heads][16].
std::vector<uint16_t> attn_output_proxy(const std::vector<uint32_t> &run) {
    std::vector<uint16_t> out(attn_dim_tiles * attn_heads * 16u);
    for (uint32_t h = 0; h < attn_heads; ++h) {
        for (uint32_t j = 0; j < 16u; ++j) {
            const uint32_t s = run[attn_sum_at(h, j)];
            uint32_t r = sfpu_arecip_bits(s);
            r = sfpu_mul_bh(r, sfpu_mad_bh(s ^ 0x80000000u, r, 0x40000000u));
            for (uint32_t d = 0; d < attn_dim_tiles; ++d) {
                const uint32_t o = sfpu_mul_bh(run[attn_o_at(d, h, j)], r);
                out[(d * attn_heads + h) * 16u + j] = pack_dst_bf16_proxy(dst_encode_fp32_proxy(o));
            }
        }
    }
    return out;
}

// The user's output from its partials in chunk order, as ep32_attn_merge folds them.
std::vector<uint16_t> attn_user_proxy(const std::vector<uint16_t> &sinks,
                                      const std::vector<std::vector<uint32_t>> &partials) {
    std::vector<uint32_t> run = attn_sink_partial(sinks);
    for (const std::vector<uint32_t> &p : partials) {
        attn_merge_proxy(run, p);
    }
    return attn_output_proxy(run);
}

// Exact attention with the sink in double precision from the same bf16 q, K and V, in the output's layout; the
// largest difference from `out` relative to the largest output.
double attn_relative_error(const std::vector<uint16_t> &sinks, const std::vector<AttnChunk> &chunks,
                           const std::vector<uint16_t> &out) {
    double worst = 0, largest = 0;
    for (uint32_t h = 0; h < attn_heads; ++h) {
        std::vector<double> scores;
        double maximum = bf16_to_fp32(sinks[h]);
        for (const AttnChunk &c : chunks) {
            for (size_t p = 0; p < c.positions; ++p) {
                double s = 0;
                for (uint32_t i = 0; i < attn_head_dim; ++i) {
                    s += double(bf16_to_fp32(c.q[h * attn_head_dim + i])) * bf16_to_fp32(c.k[p * attn_head_dim + i]);
                }
                scores.push_back(s / 8.0);
                maximum = std::max(maximum, scores.back());
            }
        }
        double sum = std::exp(double(bf16_to_fp32(sinks[h])) - maximum);
        std::vector<double> o(attn_head_dim);
        size_t n = 0;
        for (const AttnChunk &c : chunks) {
            for (size_t p = 0; p < c.positions; ++p, ++n) {
                const double w = std::exp(scores[n] - maximum);
                sum += w;
                for (uint32_t i = 0; i < attn_head_dim; ++i) {
                    o[i] += w * bf16_to_fp32(c.v[p * attn_head_dim + i]);
                }
            }
        }
        for (uint32_t i = 0; i < attn_head_dim; ++i) {
            const double got = bf16_to_fp32(out[((i / 16u) * attn_heads + h) * 16u + i % 16u]);
            worst = std::max(worst, std::abs(got - o[i] / sum));
            largest = std::max(largest, std::abs(o[i] / sum));
        }
    }
    return worst / largest;
}

struct AttnMergeProbe {
    uint32_t cycles;
    double relative_error; // Against attn_relative_error's exact attention.
};

// L1 of a merger: for each user j of its pair, its head group of the sink partial and of `slots` chunk partials (wave
// w's chunk i in slot w * slots / waves + i) and their flags; then the packed output; and on the pair's first merger
// the users' q, wave by wave, which the readers read with each of their chunks.
struct AttnMergeLayout {
    uint32_t slots, waves;
    constexpr uint32_t wave_slots() const {
        return slots / waves;
    }
    constexpr uint32_t user_bytes() const {
        return (1u + slots) * TT_EP32_ATTN_GROUP_BYTES + slots * TT_EP32_FLAG_STRIDE;
    }
    constexpr uint32_t sink(uint32_t j) const {
        return TT_EP32_INPUT_ADDR + j * user_bytes();
    }
    constexpr uint32_t partials(uint32_t j) const {
        return sink(j) + TT_EP32_ATTN_GROUP_BYTES;
    }
    constexpr uint32_t flags(uint32_t j) const {
        return partials(j) + slots * TT_EP32_ATTN_GROUP_BYTES;
    }
    constexpr uint32_t out() const {
        return sink(2u);
    }
    constexpr uint32_t q(uint32_t w, uint32_t j) const {
        return out() + TT_EP32_ATTN_MERGE_OUT_BYTES + (w * 2u + j) * attn_q_bytes;
    }
    constexpr uint32_t end() const {
        return q(waves, 0u);
    }
};
// One wave of 32 users at up to 4096 positions, and up to TT_EP32_ATTN_WAVES waves of 2048 chunks a chip.
constexpr AttnMergeLayout attn_merge_one_wave{attn_chunks, 1u};
constexpr AttnMergeLayout attn_merge_layout(uint32_t waves) {
    return waves == 1u ? attn_merge_one_wave : AttnMergeLayout{2u * attn_chunks, waves};
}
static_assert(attn_merge_one_wave.q(0u, 0u) % 64u == 0 && attn_merge_layout(TT_EP32_ATTN_WAVES).q(0u, 0u) % 64u == 0 &&
              attn_merge_layout(TT_EP32_ATTN_WAVES).end() <= TT_EP32_INPUT_END);

// L1 of the O hub: the O projection's input in pairs (TT_EP32_INPUT_PAIRS, K 512) from `input`, each pair's two head
// groups from their mergers, which count in at attn_o_count.
constexpr uint32_t attn_o_pair_bytes = 2u * TT_EP32_ATTN_MERGE_OUT_BYTES;
constexpr uint32_t attn_o_input = TT_EP32_INPUT_ADDR;
constexpr uint32_t attn_o_count = ep32_counter(ep32_counter_o_hub);

// Where merger g of pair p sends its output on the O hub, each wave's `pairs` pairs after the wave before's, and the
// counter it adds one to there.
TtEp32AttnMergeJob attn_merge_destination(TtEp32AttnMergeJob job, uint32_t hub, uint32_t input, uint32_t pairs,
                                          uint32_t p, uint32_t g) {
    job.out_coord = hub;
    job.out_dst = input + p * attn_o_pair_bytes + g * TT_EP32_ATTN_MERGE_OUT_BYTES;
    job.out_stride = pairs * attn_o_pair_bytes;
    job.out_count = attn_o_count;
    return job;
}

// The held worker at `coord` as a pair's merger for head group `group` in wave 0 of l.waves, its users' sinks (the
// same in every wave: a layer's heads') and each wave's first-step contexts (a sliding-window layer's with `window`):
// their parts of the sink partials, cleared flags, and the job, sending its output to itself until
// attn_merge_destination says otherwise.
TtEp32AttnMergeJob load_attn_merger(TtSimApi &api, size_t chip, uint32_t coord, const AttnMergeLayout &l,
                                    const std::array<std::vector<uint16_t>, 2> &sinks,
                                    const std::vector<std::array<uint32_t, 2>> &contexts, bool window, uint32_t group,
                                    uint32_t nonce, Ep32Programs &programs) {
    if (contexts.size() != l.waves) {
        throw std::runtime_error("attention merger: " + std::to_string(contexts.size()) + " waves' contexts for " +
                                 std::to_string(l.waves) + " waves");
    }
    TtEp32AttnMergeJob job{};
    job.nonce = nonce;
    job.kind = TT_EP32_KIND_ATTN_MERGE;
    job.wave_slots = l.wave_slots();
    for (uint32_t j = 0; j < 2u; ++j) {
        const std::vector<uint32_t> sink = attn_sink_partial(sinks[j]);
        add_ep32_load(programs, coord, l.sink(j), attn_group_part(sink, group), TT_EP32_ATTN_GROUP_BYTES);
        const std::vector<uint32_t> no_flags(l.slots * TT_EP32_FLAG_STRIDE / sizeof(uint32_t));
        write_tile_bytes(api, chip, coord, l.flags(j), no_flags.data(), no_flags.size() * sizeof(uint32_t));
        for (uint32_t w = 0; w < l.waves; ++w) {
            job.contexts[w][j] = contexts[w][j];
        }
        job.sink_addr[j] = l.sink(j);
        job.partial_addr[j] = l.partials(j);
        job.flag_addr[j] = l.flags(j);
    }
    job.window = window;
    job.out_addr = l.out();
    job.out_coord = coord;
    job.out_dst = l.end();
    job.out_count = l.end() + TT_EP32_ATTN_MERGE_OUT_BYTES;
    return job;
}

// A pair's mergers, one per head group.
using AttnMergers = std::array<uint32_t, TT_EP32_ATTN_MERGERS>;

// User j's partial in merger slot `slot` as the pair's mergers received it, one head group each.
std::vector<uint32_t> read_attn_merged_partial(TtSimApi &api, size_t chip, const AttnMergers &mergers,
                                               const AttnMergeLayout &l, uint32_t j, uint32_t slot) {
    std::vector<uint32_t> partial(attn_partial_words);
    for (uint32_t g = 0; g < TT_EP32_ATTN_MERGERS; ++g) {
        read_tile_bytes(api, chip, mergers[g], l.partials(j) + slot * TT_EP32_ATTN_GROUP_BYTES,
                        partial.data() + g * TT_EP32_ATTN_GROUP_ROWS * 16u, TT_EP32_ATTN_GROUP_BYTES);
    }
    return partial;
}

// User j's output, [4 dim tiles][8 heads][16] bf16, from its pair's O input: head group g's [4 dim tiles][4 heads][2
// users][16] at `addr` + g * TT_EP32_ATTN_MERGE_OUT_BYTES on the worker at `coord`.
std::vector<uint16_t> read_attn_output(TtSimApi &api, size_t chip, uint32_t coord, uint32_t addr, uint32_t j) {
    constexpr uint32_t group = TT_EP32_ATTN_GROUP_HEADS;
    std::vector<uint16_t> out(attn_dim_tiles * attn_heads * 16u),
        pair(TT_EP32_ATTN_MERGERS * attn_dim_tiles * group * 32u);
    read_tile_bytes(api, chip, coord, addr, pair.data(), pair.size() * sizeof(uint16_t));
    for (uint32_t g = 0; g < TT_EP32_ATTN_MERGERS; ++g) {
        for (uint32_t d = 0; d < attn_dim_tiles; ++d) {
            for (uint32_t h = 0; h < group; ++h) {
                std::copy_n(pair.begin() + (((g * attn_dim_tiles + d) * group + h) * 2u + j) * 16u, 16u,
                            out.begin() + (d * attn_heads + g * group + h) * 16u);
            }
        }
    }
    return out;
}

void check_attn_output(const std::vector<uint16_t> &out, const std::vector<uint16_t> &want, const std::string &what) {
    for (size_t i = 0; i < out.size(); ++i) {
        if (out[i] != want[i]) {
            throw std::runtime_error(what + ": output " + std::to_string(i) + " is " + std::to_string(out[i]) +
                                     ", the proxy has " + std::to_string(want[i]));
        }
    }
}

// A pair of users' `chunks` chunk partials each (from the proxy, as the chunk kernel makes them) merged on the chip's
// first two workers, one head group each, into the O input on the third, checked against the proxy; the cycles are the
// slower merger's.
AttnMergeProbe run_ep32_attn_merge_probe(TtSimApi &api, size_t chip, const std::vector<TensixWorker> &workers,
                                         uint32_t chunks, double mhz) {
    if (chunks == 0 || chunks > attn_chunks) {
        throw std::runtime_error("the merge probe takes 1 to " + std::to_string(attn_chunks) + " chunks");
    }
    constexpr uint32_t users[2] = {6u, 7u};
    std::array<std::vector<uint16_t>, 2> sinks;
    std::array<std::vector<AttnChunk>, 2> data;
    std::array<std::vector<std::vector<uint32_t>>, 2> partials;
    for (uint32_t j = 0; j < 2u; ++j) {
        sinks[j] = attn_user_sinks(users[j]);
        for (uint32_t c = 0; c < chunks; ++c) {
            data[j].push_back(attn_stream_chunk(users[j], c, attn_context));
            partials[j].push_back(attn_chunk_proxy(data[j].back()));
        }
    }
    const uint32_t nonce = ep32_nonce(), hub = workers[TT_EP32_ATTN_MERGERS].coord;
    hold_ep32_worker(api, chip, hub);
    AttnMergers mergers;
    Ep32Programs programs;
    for (uint32_t g = 0; g < TT_EP32_ATTN_MERGERS; ++g) {
        mergers[g] = workers[g].coord;
        hold_ep32_worker(api, chip, mergers[g]);
        for (uint32_t j = 0; j < 2u; ++j) {
            for (uint32_t c = 0; c < chunks; ++c) {
                write_tile_bytes(api, chip, mergers[g], attn_merge_one_wave.partials(j) + c * TT_EP32_ATTN_GROUP_BYTES,
                                 attn_group_part(partials[j][c], g), TT_EP32_ATTN_GROUP_BYTES);
            }
        }
        const TtEp32AttnMergeJob job =
            attn_merge_destination(load_attn_merger(api, chip, mergers[g], attn_merge_one_wave, sinks,
                                                    {{chunks * attn_chunk_positions, chunks * attn_chunk_positions}},
                                                    false, g, nonce, programs),
                                   hub, attn_o_input, 1u, 0u, g);
        for (uint32_t j = 0; j < 2u; ++j) {
            for (uint32_t c = 0; c < chunks; ++c) {
                write_u32(api,
                          open_tile_l1(api, chip, mergers[g], attn_merge_one_wave.flags(j) + c * TT_EP32_FLAG_STRIDE),
                          nonce);
            }
        }
        add_ep32_job(programs, mergers[g], job);
    }
    load_ep32_programs(api, chip, programs);
    const std::vector<uint32_t> coords(mergers.begin(), mergers.end());
    start_ep32_jobs(
        api, chip, coords,
        wall_clock_at(api, chip, coords[0], mhz, std::chrono::steady_clock::now() + std::chrono::milliseconds(5)));
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    uint32_t cycles = 0;
    for (uint32_t coord : coords) {
        const TtEp32Result result = finish_ep32_job(api, chip, coord, nonce, deadline, "attention merge probe");
        cycles = std::max(cycles, result.end - result.start);
    }
    double relative_error = 0;
    for (uint32_t j = 0; j < 2u; ++j) {
        const std::vector<uint16_t> out = read_attn_output(api, chip, hub, attn_o_input, j);
        check_attn_output(out, attn_user_proxy(sinks[j], partials[j]), "attention merge probe");
        relative_error = std::max(relative_error, attn_relative_error(sinks[j], data[j], out));
    }
    return {cycles, relative_error};
}

// The streaming bench's users, the same on every chip: their contexts and q tiles, each chunk's K and V tiles and proxy
// partial, and each user's proxy output.
struct AttnUsers {
    uint32_t users = 0;
    bool window = false;
    std::vector<uint32_t> contexts; // A sliding-window layer's at most 128 (attn_window_contexts).
    std::vector<uint16_t> q;
    std::vector<std::vector<uint16_t>> k, v;                  // [user * attn_chunks + chunk]
    std::vector<std::vector<std::vector<uint32_t>>> partials; // [user][chunk]
    std::vector<std::vector<uint16_t>> outputs;               // [user]
    std::vector<std::vector<uint16_t>> sinks;                 // [user], a bf16 logit per head
    double relative_error = 0;                                // The worst user's, as attn_relative_error.
};

// A user's query and the K and V rows of its newest position, natural layouts, as the qkv projection makes them.
struct AttnNewest {
    std::vector<uint16_t> q, k, v;
};

// A user's K and V rows that qkv wrote at `position` in an earlier step of the launch.
struct AttnRows {
    uint32_t position;
    std::vector<uint16_t> k, v;
};

// The users' attention at step `step` of a launch whose first step's contexts are `contexts`, a sliding-window layer's
// with `window`: the random chunks the host wrote for the first step, then each user's rows of the steps before
// (`earlier`, per user in step order, or none) and its query and the K and V rows of its newest position (`newest`, one
// per user, or none), position p at row p % 128 of chunk p / 128, or with `window` of the ring chunk. Rows a chunk has
// yet to reach hold zeros, past its positions. Each user's heads take its `sinks`.
AttnUsers attn_users_at(const std::vector<uint32_t> &contexts, uint32_t step, bool window,
                        const std::vector<AttnNewest> &newest, const std::vector<std::vector<AttnRows>> &earlier,
                        const std::vector<std::vector<uint16_t>> &sinks) {
    const uint32_t users = uint32_t(contexts.size());
    if (users == 0 || users % 2u) {
        throw std::runtime_error("attention takes users in pairs");
    }
    if (sinks.size() != users) {
        throw std::runtime_error("attention: " + std::to_string(sinks.size()) + " users' sinks for " +
                                 std::to_string(users) + " users");
    }
    for (uint32_t context : contexts) {
        if (context == 0 || context + step > attn_context) {
            throw std::runtime_error("attention: a user's context is 1 to " + std::to_string(attn_context) +
                                     " positions at every step");
        }
    }
    if ((!newest.empty() && newest.size() != users) || (!earlier.empty() && earlier.size() != users)) {
        throw std::runtime_error("attention: " + std::to_string(newest.size()) + " users' newest rows and " +
                                 std::to_string(earlier.size()) + " users' earlier rows for " + std::to_string(users) +
                                 " users");
    }
    const std::vector<uint32_t> first = window ? attn_window_contexts(contexts) : contexts;
    AttnUsers d;
    d.users = users;
    d.window = window;
    d.sinks = sinks;
    d.contexts = attn_run_contexts(contexts, step + 1u, window);
    d.k.resize(size_t(users) * attn_chunks);
    d.v.resize(size_t(users) * attn_chunks);
    for (uint32_t u = 0; u < users; ++u) {
        const std::vector<uint16_t> query = newest.empty() ? attn_user_query(u) : newest[u].q;
        const std::vector<uint16_t> tiles = attn_q_tiles(query);
        d.q.insert(d.q.end(), tiles.begin(), tiles.end());
        std::vector<AttnRows> rows = earlier.empty() ? std::vector<AttnRows>{} : earlier[u];
        if (!newest.empty()) {
            rows.push_back({contexts[u] + step - 1u, newest[u].k, newest[u].v});
        }
        std::vector<AttnChunk> chunks;
        d.partials.emplace_back();
        for (uint32_t c = 0; c < attn_user_chunks(d.contexts[u]); ++c) {
            AttnChunk &chunk =
                chunks.emplace_back(c < attn_user_chunks(first[u]) ? attn_stream_chunk(u, c, first[u]) : AttnChunk{});
            chunk.q = query;
            chunk.positions = attn_positions_in_chunk(d.contexts[u], c);
            const size_t held = size_t(attn_chunk_blocks(chunk.positions)) * attn_block * attn_head_dim;
            chunk.k.resize(std::max(chunk.k.size(), held));
            chunk.v.resize(std::max(chunk.v.size(), held));
            for (const AttnRows &r : rows) {
                if ((window ? 0u : r.position / attn_chunk_positions) == c) {
                    const size_t row = size_t(r.position % attn_chunk_positions) * attn_head_dim;
                    std::copy(r.k.begin(), r.k.end(), chunk.k.begin() + row);
                    std::copy(r.v.begin(), r.v.end(), chunk.v.begin() + row);
                }
            }
            const uint32_t blocks = attn_chunk_blocks(chunks.back().positions);
            d.k[size_t(u) * attn_chunks + c] = attn_kv_tiles(chunks.back().k, blocks);
            d.v[size_t(u) * attn_chunks + c] = attn_kv_tiles(chunks.back().v, blocks);
            d.partials.back().push_back(attn_chunk_proxy(chunks.back()));
        }
        d.outputs.push_back(attn_user_proxy(sinks[u], d.partials.back()));
        d.relative_error = std::max(d.relative_error, attn_relative_error(sinks[u], chunks, d.outputs.back()));
    }
    return d;
}

// The users' attention in a launch of one step with the benches' sinks (attn_users_at).
AttnUsers attn_users(const std::vector<uint32_t> &contexts, const std::vector<AttnNewest> &newest) {
    return attn_users_at(contexts, 0u, false, newest, {}, attn_bench_sinks(uint32_t(contexts.size())));
}

// One chip's attention workers: a channel's 8 readers take its chunks in turn (attn_read_order) and send each partial
// to its user's pair's two mergers, one per head group, on workers of their own, which send the pair's output to the O
// hub. User u's wave, its pair among the wave's 16 and its place in the pair.
struct AttnPlace {
    uint32_t wave, pair, j;
};
constexpr AttnPlace attn_place(uint32_t user) {
    return {user / attn_wave_users, user % attn_wave_users / 2u, user % 2u};
}

struct AttnChip {
    size_t chip = 0;
    uint32_t waves = 1;
    AttnMergeLayout merge = attn_merge_one_wave;
    std::vector<DramReader> readers;
    AttnChannels channels;
    std::vector<uint32_t> coords;     // The readers'.
    std::vector<AttnMergers> mergers; // Per pair of a wave's users.
    std::vector<uint32_t> merger_coords;
    uint32_t o_hub = 0;
    uint32_t o_input = attn_o_input; // The O hub's input (attn_o_count).
    uint32_t gate = 0;               // A worker of its own for what starts the readers (the compose bench's gate).
    // A reader's job a wave, joining the worker's other per-wave jobs (load_attn_chip), rather than one for every wave.
    bool wave_jobs = false;
};

// Readers a channel past one wave: 6 leave O (compose_o_hosts) enough workers with no job spanning the waves once the
// wave layer keeps the readers off the owner's workers.
constexpr uint32_t attn_wave_readers_per_channel = 6;

AttnChip plan_attn_chip(size_t chip, const std::vector<TensixWorker> &workers, const std::vector<uint32_t> &contexts,
                        const std::vector<uint32_t> &no_hub) {
    const uint32_t users = uint32_t(contexts.size());
    if (users > attn_wave_users && users % attn_wave_users) {
        throw std::runtime_error("attention: " + std::to_string(users) + " users; past " +
                                 std::to_string(attn_wave_users) + " they come in whole waves of it");
    }
    AttnChip c;
    c.chip = chip;
    c.waves = attn_kv_users(users) / attn_wave_users;
    c.merge = attn_merge_layout(c.waves);
    for (uint32_t context : contexts) {
        if (attn_user_chunks(context) > c.merge.wave_slots()) {
            throw std::runtime_error("attention: " + std::to_string(users) + " users of up to " +
                                     std::to_string(c.merge.wave_slots() * attn_chunk_positions) + " positions, not " +
                                     std::to_string(context));
        }
    }
    c.readers =
        assign_dram_readers(workers, c.waves > 1u ? attn_wave_readers_per_channel : ep32_readers_per_channel, true);
    c.channels = attn_read_order(contexts, 1u, false);
    std::vector<bool> reading(workers.size());
    for (const DramReader &reader : c.readers) {
        reading[reader.worker] = true;
        c.coords.push_back(workers[reader.worker].coord);
    }
    for (const std::vector<AttnStreamUnit> &units : c.channels) {
        if (units.size() > attn_stream_max_units) {
            throw std::runtime_error("attention: a channel holds at most " + std::to_string(attn_stream_max_units) +
                                     " chunks");
        }
    }
    for (size_t w = 0; w < workers.size(); ++w) {
        if (!reading[w]) {
            c.merger_coords.push_back(workers[w].coord);
        }
    }
    const uint32_t pairs = std::min(users, attn_wave_users) / 2u;
    if (c.o_input + c.waves * pairs * attn_o_pair_bytes > TT_EP32_INPUT_END) {
        throw std::runtime_error("attention: the O hub's input holds fewer than " + std::to_string(c.waves) + " waves");
    }
    if (c.merger_coords.size() < pairs * TT_EP32_ATTN_MERGERS + 2u) {
        throw std::runtime_error("attention: chip " + std::to_string(chip) + " has " +
                                 std::to_string(c.merger_coords.size()) + " workers left for " + std::to_string(users) +
                                 " users' mergers, the O hub and the gate");
    }
    // The O hub and the gate, none of no_hub, from the workers past the mergers.
    std::vector<uint32_t> spare(c.merger_coords.begin() + pairs * TT_EP32_ATTN_MERGERS, c.merger_coords.end());
    std::erase_if(spare, [&](uint32_t coord) { return ep32_holds(no_hub, coord); });
    if (spare.size() < 2u) {
        throw std::runtime_error("attention: chip " + std::to_string(chip) +
                                 " has no 2 workers past the mergers for "
                                 "the O hub and the gate");
    }
    c.o_hub = spare[0];
    c.gate = spare[1];
    c.merger_coords.resize(pairs * TT_EP32_ATTN_MERGERS);
    c.mergers.resize(pairs);
    for (uint32_t p = 0; p < pairs; ++p) {
        std::copy_n(c.merger_coords.begin() + p * TT_EP32_ATTN_MERGERS, TT_EP32_ATTN_MERGERS, c.mergers[p].begin());
    }
    return c;
}

// A channel's unit list (ep32.h, TtEp32AttnUnit) of layer `layer` in read order.
std::vector<TtEp32AttnUnit> attn_units(const AttnChip &c, const AttnUsers &d, const std::vector<AttnStreamUnit> &list,
                                       uint32_t layer) {
    std::vector<TtEp32AttnUnit> units;
    for (const AttnStreamUnit &unit : list) {
        const AttnPlace at = attn_place(unit.user);
        const uint32_t slot = at.wave * c.merge.wave_slots() + unit.chunk;
        TtEp32AttnUnit u{c.mergers[at.pair][0],
                         c.merge.q(at.wave, at.j),
                         attn_slot_addr(unit.slot, layer),
                         d.contexts[unit.user] - unit.chunk * attn_chunk_positions,
                         {},
                         c.merge.partials(at.j) + slot * TT_EP32_ATTN_GROUP_BYTES,
                         c.merge.flags(at.j) + slot * TT_EP32_FLAG_STRIDE,
                         at.wave};
        std::copy(c.mergers[at.pair].begin(), c.mergers[at.pair].end(), u.merge_coord);
        units.push_back(u);
    }
    return units;
}

// Units each reader prefetches at once as the layer begins (TtEp32AttnJob prefetch_early).
constexpr uint32_t attn_prefetch_early = 2u;

// Units each reader of a channel prefetches (TtEp32AttnJob prefetch): even, none of them a chunk that takes rows in the
// launch (they come first in read order), and leaving each reader one more to stream; none with fewer units
// than readers (a window layer's).
uint32_t attn_prefetch_units(const std::vector<AttnStreamUnit> &channel, const std::vector<uint32_t> &contexts,
                             uint32_t readers) {
    const uint32_t whole =
        uint32_t(std::find_if(channel.begin(), channel.end(),
                              [&](const AttnStreamUnit &u) { return attn_takes_rows(contexts, u); }) -
                 channel.begin());
    const uint32_t units = uint32_t(channel.size());
    if (units < readers) {
        return 0u;
    }
    return std::min({TT_EP32_ATTN_PREFETCH, whole / readers, units / readers - 1u}) / 2u * 2u;
}

// A channel's units in its readers' order: slot order, or with wave_jobs wave by wave, each wave's in slot order
// and every wave as many.
std::vector<AttnStreamUnit> attn_channel_units(const AttnChip &c, uint32_t channel) {
    std::vector<AttnStreamUnit> list = c.channels[channel];
    if (!c.wave_jobs) {
        return list;
    }
    const auto wave = [](const AttnStreamUnit &u) { return attn_place(u.user).wave; };
    std::stable_sort(list.begin(), list.end(),
                     [&](const AttnStreamUnit &a, const AttnStreamUnit &b) { return wave(a) < wave(b); });
    for (uint32_t w = 0; w < c.waves; ++w) {
        if (std::count_if(list.begin(), list.end(), [&](const AttnStreamUnit &u) { return wave(u) == w; }) * c.waves !=
            ptrdiff_t(list.size())) {
            throw std::runtime_error("attention: channel " + std::to_string(channel) + "'s waves take " +
                                     "different numbers of units, which a job a wave cannot");
        }
    }
    return list;
}

// Each channel's K and V of layer `layer`, each reader's unit list and ones, and each merger's, with
// each user's q on its first merger; their jobs go to `programs`. With wave_jobs, a reader's job is a wave's units,
// and prefetches in the first wave alone.
void load_attn_chip(TtSimApi &api, const AttnChip &c, const AttnUsers &d, uint32_t nonce, uint32_t layer,
                    Ep32Programs &programs) {
    const uint32_t job_waves = c.wave_jobs ? c.waves : 1u;
    for (size_t r = 0; r < c.readers.size(); ++r) {
        const uint32_t coord = c.coords[r], channel = c.readers[r].channel, kv_coord = c.readers[r].endpoint.coord;
        const auto on_channel = [&](const DramReader &reader) { return reader.channel == channel; };
        const uint32_t channel_readers = uint32_t(std::count_if(c.readers.begin(), c.readers.end(), on_channel));
        const std::vector<AttnStreamUnit> list = attn_channel_units(c, channel);
        const uint32_t wave_units = uint32_t(list.size()) / job_waves;
        const uint32_t prefetch =
            attn_prefetch_units({list.begin(), list.begin() + wave_units}, d.contexts, channel_readers);
        hold_ep32_worker(api, c.chip, coord);
        if (c.readers[r].index == 0) {
            for (const AttnStreamUnit &unit : c.channels[channel]) {
                const size_t i = size_t(unit.user) * attn_chunks + unit.chunk;
                write_tile_bytes(api, c.chip, kv_coord, attn_slot_addr(unit.slot, layer), d.k[i].data(),
                                 d.k[i].size() * sizeof(uint16_t));
                write_tile_bytes(api, c.chip, kv_coord, attn_slot_addr(unit.slot, layer) + TT_EP32_ATTN_KV_BYTES,
                                 d.v[i].data(), d.v[i].size() * sizeof(uint16_t));
            }
        }
        const std::vector<TtEp32AttnUnit> units = attn_units(c, d, list, layer);
        add_ep32_load(programs, coord, attn_stream_units, units.data(),
                      uint32_t(units.size() * sizeof(TtEp32AttnUnit)));
        for (uint32_t stage = 0; stage < 2u; ++stage) {
            add_ep32_load(programs, coord,
                          attn_stream_stages + stage * TT_EP32_ATTN_STAGE_BYTES + 2u * TT_EP32_ATTN_KV_BYTES,
                          attn_ones.data(), uint32_t(attn_ones.size() * sizeof(uint16_t)));
        }
        TtEp32AttnJob job{};
        job.nonce = nonce;
        job.kind = TT_EP32_KIND_ATTN;
        job.kv_coord = kv_coord;
        job.units = wave_units;
        job.unit_addr = attn_stream_units;
        job.stage_addr = attn_stream_stages;
        job.p_addr = attn_stream_p;
        job.partial_addr = attn_stream_partials;
        job.first = c.readers[r].index;
        job.ready_addr = attn_stream_ready;
        job.readers = channel_readers;
        job.prefetch = prefetch;
        job.prefetch_early = std::min(attn_prefetch_early, prefetch);
        job.prefetch_addr = attn_stream_prefetch;
        for (uint32_t k = 0; k < prefetch; ++k) {
            job.prefetch_kv[k] = units[job.first + k * channel_readers].kv_addr;
        }
        const std::vector<uint32_t> no_flags(TT_EP32_ATTN_WAVES * TT_EP32_FLAG_STRIDE / sizeof(uint32_t));
        write_tile_bytes(api, c.chip, coord, attn_stream_ready, no_flags.data(), no_flags.size() * sizeof(uint32_t));
        add_ep32_job(programs, coord, job);
        loop_ep32_job(programs, coord, job_waves,
                      {ep32_wave_patch(offsetof(TtEp32AttnJob, unit_addr), TT_EP32_PATCH_STEP,
                                       wave_units * uint32_t(sizeof(TtEp32AttnUnit))),
                       ep32_wave_patch(offsetof(TtEp32AttnJob, prefetch), TT_EP32_PATCH_SET, 0u),
                       ep32_wave_patch(offsetof(TtEp32AttnJob, prefetch_early), TT_EP32_PATCH_SET, 0u)},
                      false);
    }
    const uint32_t pairs = uint32_t(c.mergers.size());
    for (uint32_t p = 0; p < pairs; ++p) {
        std::vector<std::array<uint32_t, 2>> contexts;
        for (uint32_t w = 0; w < c.waves; ++w) {
            const uint32_t u = w * attn_wave_users + 2u * p;
            if (d.sinks[u] != d.sinks[2u * p] || d.sinks[u + 1u] != d.sinks[2u * p + 1u]) {
                throw std::runtime_error("attention: a merger takes one pair of sinks for every wave");
            }
            contexts.push_back({d.contexts[u], d.contexts[u + 1u]});
            write_tile_bytes(api, c.chip, c.mergers[p][0], c.merge.q(w, 0u), d.q.data() + size_t(u) * attn_q_bytes / 2u,
                             2u * attn_q_bytes);
        }
        for (uint32_t g = 0; g < TT_EP32_ATTN_MERGERS; ++g) {
            hold_ep32_worker(api, c.chip, c.mergers[p][g]);
            const TtEp32AttnMergeJob job =
                load_attn_merger(api, c.chip, c.mergers[p][g], c.merge, {d.sinks[2u * p], d.sinks[2u * p + 1u]},
                                 contexts, d.window, g, nonce, programs);
            add_ep32_job(programs, c.mergers[p][g], attn_merge_destination(job, c.o_hub, c.o_input, pairs, p, g));
            loop_ep32_job(programs, c.mergers[p][g], c.waves,
                          {ep32_wave_patch(offsetof(TtEp32AttnMergeJob, wave), TT_EP32_PATCH_STEP, 1u)}, false);
        }
    }
    hold_ep32_worker(api, c.chip, c.o_hub);
    const std::vector<uint32_t> no_counts(c.waves * TT_EP32_FLAG_STRIDE / sizeof(uint32_t));
    write_tile_bytes(api, c.chip, c.o_hub, attn_o_count, no_counts.data(), no_counts.size() * sizeof(uint32_t));
}

void start_attn_chip(TtSimApi &api, const AttnChip &c, uint32_t start) {
    start_ep32_jobs(api, c.chip, c.coords, start);
    start_ep32_jobs(api, c.chip, c.merger_coords, start);
}

struct AttnRun {
    Ep32Run run;          // Readers and mergers.
    double stream_us = 0; // From the start to the last reader's end.
};

// Checks every partial, as its pair's mergers received it, and every output on the O hub against the proxy; returns how
// many values.
size_t check_attn_chip(TtSimApi &api, const AttnChip &c, const AttnUsers &d) {
    const std::string chip = "attention: chip " + std::to_string(c.chip);
    size_t checked = 0;
    const uint32_t pairs = uint32_t(c.mergers.size());
    for (uint32_t u = 0; u < d.users; ++u) {
        const std::string user = chip + " user " + std::to_string(u);
        const AttnPlace at = attn_place(u);
        for (uint32_t chunk = 0; chunk < attn_user_chunks(d.contexts[u]); ++chunk) {
            const std::vector<uint32_t> partial = read_attn_merged_partial(
                api, c.chip, c.mergers[at.pair], c.merge, at.j, at.wave * c.merge.wave_slots() + chunk);
            check_attn_partial(partial, d.partials[u][chunk], user + " chunk " + std::to_string(chunk));
            checked += partial.size();
        }
        const std::vector<uint16_t> out =
            read_attn_output(api, c.chip, c.o_hub, c.o_input + (at.wave * pairs + at.pair) * attn_o_pair_bytes, at.j);
        check_attn_output(out, d.outputs[u], user);
        checked += out.size();
    }
    return checked;
}

// Waits for the chip's readers and mergers, then checks the O hub's count of mergers and check_attn_chip.
AttnRun finish_attn_chip(TtSimApi &api, const AttnChip &c, const AttnUsers &d, uint32_t nonce, double mhz) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    const std::string chip = "attention: chip " + std::to_string(c.chip);
    AttnRun attn;
    for (size_t r = 0; r < c.readers.size(); ++r) {
        ep32_run_span(attn.run, finish_ep32_job(api, c.chip, c.coords[r], nonce, deadline, chip + " reader"), r == 0);
    }
    attn.stream_us = double(attn.run.end - attn.run.start) / mhz;
    for (uint32_t coord : c.merger_coords) {
        ep32_run_span(attn.run, finish_ep32_job(api, c.chip, coord, nonce, deadline, chip + " merger"), false);
    }
    const uint32_t mergers = uint32_t(c.merger_coords.size());
    for (uint32_t w = 0; w < c.waves; ++w) {
        const uint32_t arrived =
            read_u32(api, open_tile_l1(api, c.chip, c.o_hub, attn_o_count + w * TT_EP32_FLAG_STRIDE));
        if (arrived != mergers) {
            throw std::runtime_error(chip + ": the O hub counted " + std::to_string(arrived) + " of " +
                                     std::to_string(mergers) + " mergers in wave " + std::to_string(w));
        }
    }
    attn.run.checked = check_attn_chip(api, c, d);
    attn.run.us = double(attn.run.end - attn.run.start) / mhz;
    return attn;
}

// The users' attention on each of `chips`, every chip starting at the same host time.
std::vector<AttnRun> run_ep32_attention(TtSimApi &api, const std::vector<AttnChip> &chips, const AttnUsers &d,
                                        double mhz) {
    // Time to post every chip's starts after the loads.
    constexpr auto lead = std::chrono::milliseconds(100);
    const uint32_t nonce = ep32_nonce();
    for (const AttnChip &c : chips) {
        Ep32Programs programs;
        load_attn_chip(api, c, d, nonce, 0u, programs);
        // The bench's q and K and V are the host's, in place before the start.
        for (uint32_t coord : c.coords) {
            for (uint32_t w = 0; w < c.waves; ++w) {
                write_u32(api, open_tile_l1(api, c.chip, coord, attn_stream_ready + w * TT_EP32_FLAG_STRIDE), nonce);
            }
        }
        load_ep32_programs(api, c.chip, programs);
    }
    const auto at = std::chrono::steady_clock::now() + lead;
    for (const AttnChip &c : chips) {
        start_attn_chip(api, c, wall_clock_at(api, c.chip, c.coords.front(), mhz, at));
    }
    if (std::chrono::steady_clock::now() > at) {
        throw std::runtime_error("attention: the starts took longer to post than their lead");
    }
    std::vector<AttnRun> runs;
    for (const AttnChip &c : chips) {
        runs.push_back(finish_attn_chip(api, c, d, nonce, mhz));
    }
    return runs;
}

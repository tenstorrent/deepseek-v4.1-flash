// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// EP32 qkv bench (ep32.h, TtEp32QkvJob): one chip's KV head of the qkv projection for the ring's 32 users, as TP8 runs
// it after AG8. Eighty workers take one strip each for one block of 16 users: 32 strips of q, RoPE'd into the
// attention's q layout as high and low parts, 4 of K with RoPE and 4 of V. q goes to a hub per user as
// TtEp32AttnChunkJob reads it, [4 dim tiles][high, low][8 heads][16], and each user's new K and V rows are appended to
// its chunk in DRAM at its position (the attention's KV layout, attn_kv_placement). Every value is checked against the
// proxy, and the rest of each K and V tile written to against what was there. Included by tt_backend.cpp after
// tt_ep32_owner.cpp.

constexpr uint32_t qkv_users = 32u;
constexpr uint32_t qkv_tokens = TT_EP32_QKV_TOKENS;
constexpr uint32_t qkv_blocks = qkv_users / qkv_tokens;
constexpr uint32_t qkv_heads = TT_EP32_ATTN_HEADS;
constexpr uint32_t qkv_hubs = qkv_users;
constexpr uint32_t qkv_strip_bytes = TT_MVMUL_K_TILES * TT_MVMUL_BF16_A_TILE_BYTES;
constexpr uint32_t qkv_row_bytes = TT_MVMUL_TILE_DIM * sizeof(uint16_t);
constexpr uint32_t qkv_array_bytes = qkv_tokens * qkv_row_bytes;
constexpr uint32_t qkv_producers = qkv_blocks * (4u * qkv_heads + 8u);
// The producers start in 16 groups this many AICLK cycles apart (TtEp32QkvJob stagger): 50 left 40 runs bit-exact on
// the chip that showed the errors, for 0.4 us of qkv.
constexpr uint32_t qkv_stagger_cycles = 50u;
// The host's input's ready flag differs in bit 27 from the nonce, so from every AG8 hub's.
constexpr uint32_t qkv_host_input = 0x08000000u;
// A producer's L1: its block of tokens in pairs and its strip in the input region; outputs, cosines and sines of each
// of up to `waves` waves (TT_EP32_QKV_OUT_BYTES each), and the packed rows in the output region.
struct QkvLayout {
    uint32_t input, strip, out, pack, waves;
};
constexpr uint32_t qkv_input_bytes = TT_EP32_TOKEN_BLOCK_BYTES(TT_MVMUL_K_TILES);
static_assert(TT_EP32_QKV_OUT_BYTES == 4u * qkv_array_bytes);
constexpr QkvLayout qkv_layout_from(uint32_t input, uint32_t out, uint32_t waves) {
    return {input, input + qkv_input_bytes, out, out + waves * TT_EP32_QKV_OUT_BYTES, waves};
}
constexpr bool qkv_layout_fits(const QkvLayout &l) {
    return l.input >= TT_EP32_INPUT_ADDR && l.strip + qkv_strip_bytes <= TT_EP32_INPUT_END &&
           l.out >= TT_EP32_OUTPUT_ADDR && l.pack + 2u * qkv_array_bytes <= TT_EP32_OUTPUT_END;
}
constexpr QkvLayout qkv_bench_layout = qkv_layout_from(TT_EP32_INPUT_ADDR, TT_EP32_OUTPUT_ADDR, 1u);
static_assert(qkv_layout_fits(qkv_bench_layout));
// A hub's L1: its user's q, then the producers' arrival counter on the first.
constexpr uint32_t qkv_q_user_bytes = TT_EP32_ATTN_Q_ROWS * qkv_row_bytes;
constexpr uint32_t qkv_q_addr = TT_EP32_OUTPUT_ADDR;
constexpr uint32_t qkv_count_addr = qkv_q_addr + qkv_q_user_bytes;
// What the K and V tiles around the new rows hold before they are written.
constexpr uint16_t qkv_kv_sentinel = 0xA5A5u;

// One KV head's projections: q's 32 strips (head h's dim tile d is strip 4h + d), K's 4 and V's 4, with FP32 biases for
// q and K and bf16 for V; the tokens' rows; and each token's RoPE cosines and sines for the 32 pairs of a head, its
// position's (qkv_set_positions). Dim tile d of q and K holds pairs 8d..8d + 7, x in the even columns and y in the odd.
// Each user's new position is drawn from the 4K context.
struct QkvData {
    std::vector<std::vector<uint8_t>> q, k, v;
    std::vector<float> q_bias, k_bias, v_bias;
    std::vector<uint16_t> rows;
    std::vector<float> cos, sin; // [token][32]
    std::vector<uint32_t> positions;
};

// The RoPE table the qkv jobs read (TtEp32QkvJob rope_addr): gpt-oss's for the positions of a 4K context and as many
// steps past it, on every DRAM channel of each chip from qkv_rope_dram, past the embedding. Producer n reads channel n
// % 8: on one channel the waves' row reads queued up to 31 us behind each other. The head's log and forced tokens
// follow the table on qkv_rope_channel.
constexpr uint32_t qkv_rope_positions = 2u * attn_context;
constexpr uint32_t qkv_rope_dram = 0xE0000000u;
constexpr uint32_t qkv_rope_channel = 0u;

const RopeTables &qkv_rope_table() {
    static const RopeTables table = gpt_oss_rope_tables(qkv_rope_positions);
    return table;
}

// The table as the device holds it: each position's {cosine, sine} of each pair in turn.
void write_qkv_rope_table(TtSimApi &api, size_t chip) {
    const RopeTables &t = qkv_rope_table();
    std::vector<float> rows;
    for (size_t i = 0; i < t.cosines.size(); ++i) {
        rows.push_back(t.cosines[i]);
        rows.push_back(t.sines[i]);
    }
    static_assert(qkv_rope_positions * TT_EP32_ROPE_ROW_BYTES <= 0x10000000u);
    for (uint32_t c = 0; c < bh_dram_channels; ++c) {
        write_tile_bytes(api, chip, dram_endpoint(c, 0u).coord, qkv_rope_dram, rows.data(),
                         rows.size() * sizeof(float));
    }
}

// The users' positions and their cosines and sines.
void qkv_set_positions(QkvData &d, const std::vector<uint32_t> &positions) {
    const RopeTables &t = qkv_rope_table();
    d.positions = positions;
    d.cos.clear();
    d.sin.clear();
    for (uint32_t p : positions) {
        if (p >= qkv_rope_positions) {
            throw std::runtime_error("qkv: position " + std::to_string(p) + " is past the RoPE table's " +
                                     std::to_string(qkv_rope_positions));
        }
        const size_t row = size_t(p) * (TT_GPT_OSS_HEAD_SIZE / 2u);
        d.cos.insert(d.cos.end(), t.cosines.begin() + row, t.cosines.begin() + row + TT_GPT_OSS_HEAD_SIZE / 2u);
        d.sin.insert(d.sin.end(), t.sines.begin() + row, t.sines.begin() + row + TT_GPT_OSS_HEAD_SIZE / 2u);
    }
}

// Users with `contexts` positions, each at its newest.
std::vector<uint32_t> qkv_context_positions(const std::vector<uint32_t> &contexts) {
    std::vector<uint32_t> positions;
    for (uint32_t c : contexts) {
        positions.push_back(c - 1u);
    }
    return positions;
}

void qkv_set_contexts(QkvData &d, const std::vector<uint32_t> &contexts) {
    qkv_set_positions(d, qkv_context_positions(contexts));
}

QkvData qkv_data(uint32_t seed) {
    std::mt19937 random(seed);
    Ep32Normal normal(random, 1.0f);
    const auto strips = [&](uint32_t count) {
        std::vector<std::vector<uint8_t>> out(count, std::vector<uint8_t>(qkv_strip_bytes));
        for (std::vector<uint8_t> &strip : out) {
            for (size_t i = 0; i < strip.size(); i += sizeof(uint16_t)) {
                const uint16_t x = fp32_to_bf16(0.05f * normal());
                strip[i] = uint8_t(x);
                strip[i + 1] = uint8_t(x >> 8);
            }
        }
        return out;
    };
    const auto bias = [&](uint32_t count) {
        std::vector<float> out(size_t(count) * TT_MVMUL_TILE_DIM);
        for (float &b : out) {
            b = bf16_to_fp32(fp32_to_bf16(normal()));
        }
        return out;
    };
    QkvData d;
    d.q = strips(4u * qkv_heads);
    d.k = strips(4u);
    d.v = strips(4u);
    d.q_bias = bias(4u * qkv_heads);
    d.k_bias = bias(4u);
    d.v_bias = bias(4u);
    d.rows.resize(size_t(qkv_users) * TT_GPT_OSS_DIM);
    for (uint16_t &x : d.rows) {
        x = fp32_to_bf16(normal());
    }
    std::vector<uint32_t> positions;
    for (uint32_t u = 0; u < qkv_users; ++u) {
        positions.push_back(random() % attn_context);
    }
    qkv_set_positions(d, positions);
    return d;
}

// The proxy's q (high and low parts in the attention's layout), K and V rows, per token, and q rounded to bf16 as
// [token][head][64].
struct QkvExpected {
    std::vector<uint16_t> q, k, v, q_rounded;
};

// Wave `wave`'s: its 32 users' positions, each wave's tokens the rows'.
QkvExpected qkv_expected(const QkvData &d, uint32_t wave) {
    if ((wave + 1u) * qkv_users > d.positions.size()) {
        throw std::runtime_error("qkv: wave " + std::to_string(wave) + " of " + std::to_string(d.positions.size()) +
                                 " users");
    }
    QkvExpected x;
    x.q.resize(size_t(qkv_users) * qkv_q_user_bytes / sizeof(uint16_t));
    x.k.resize(size_t(qkv_users) * TT_GPT_OSS_HEAD_SIZE);
    x.v.resize(x.k.size());
    x.q_rounded.resize(size_t(qkv_users) * qkv_heads * TT_GPT_OSS_HEAD_SIZE);
    std::vector<uint32_t> b_values(TT_GPT_OSS_DIM);
    std::vector<float> row(TT_GPT_OSS_DIM);
    // A strip's FP32 outputs onto its biases, as the packer accumulates them, rotated by token t's pairs of dim tile
    // dt.
    const auto rope_strip = [&](const std::vector<uint8_t> &strip, const float *bias, uint32_t t, uint32_t dt,
                                float *out) {
        uint32_t chain[TT_MVMUL_TILE_DIM];
        ep32_strip_chain(TT_EP32_WEIGHTS_BF16, strip.data(), TT_MVMUL_K_TILES, b_values.data(), chain);
        for (uint32_t i = 0; i < TT_MVMUL_TILE_DIM; ++i) {
            out[i] = std::bit_cast<float>(
                pack_l1_acc_fp32_proxy(std::bit_cast<uint32_t>(bias[i]), dst_decode_fp32_proxy(chain[i])));
        }
        for (uint32_t i = 0; i < TT_MVMUL_TILE_DIM; i += 2u) {
            const uint32_t p = (wave * qkv_users + t) * 32u + dt * 8u + i / 2u;
            const float c = d.cos[p], s = d.sin[p], hx = out[i], hy = out[i + 1u];
            out[i] = sfpu_mad_value(-hy, s, sfpu_mul_value(hx, c));
            out[i + 1u] = sfpu_mad_value(hx, s, sfpu_mul_value(hy, c));
        }
    };
    for (uint32_t t = 0; t < qkv_users; ++t) {
        for (size_t i = 0; i < TT_GPT_OSS_DIM; ++i) {
            row[i] = bf16_to_fp32(d.rows[size_t(t) * TT_GPT_OSS_DIM + i]);
        }
        make_proxy_b_values(row.data(), TT_MVMUL_K_TILES, b_values.data());
        uint16_t *user = x.q.data() + size_t(t) * qkv_q_user_bytes / sizeof(uint16_t);
        for (uint32_t h = 0; h < qkv_heads; ++h) {
            for (uint32_t dt = 0; dt < 4u; ++dt) {
                float out[TT_MVMUL_TILE_DIM];
                rope_strip(d.q[4u * h + dt], d.q_bias.data() + (4u * h + dt) * 16u, t, dt, out);
                for (uint32_t i = 0; i < TT_MVMUL_TILE_DIM; ++i) {
                    const uint16_t value = sfpu_round_bf16_proxy(std::bit_cast<uint32_t>(out[i]));
                    x.q_rounded[(size_t(t) * qkv_heads + h) * TT_GPT_OSS_HEAD_SIZE + dt * 16u + i] = value;
                    user[((dt * 2u) * qkv_heads + h) * 16u + i] = attn_q_high(value);
                    user[((dt * 2u + 1u) * qkv_heads + h) * 16u + i] = attn_q_low(value);
                }
            }
        }
        for (uint32_t dt = 0; dt < 4u; ++dt) {
            float out[TT_MVMUL_TILE_DIM];
            rope_strip(d.k[dt], d.k_bias.data() + dt * 16u, t, dt, out);
            for (uint32_t i = 0; i < TT_MVMUL_TILE_DIM; ++i) {
                x.k[size_t(t) * TT_GPT_OSS_HEAD_SIZE + dt * 16u + i] = fp32_to_bf16(pack_sfpu_bf16_value(out[i]));
            }
        }
        for (uint32_t dt = 0; dt < 4u; ++dt) {
            uint32_t chain[TT_MVMUL_TILE_DIM];
            ep32_strip_chain(TT_EP32_WEIGHTS_BF16, d.v[dt].data(), TT_MVMUL_K_TILES, b_values.data(), chain);
            for (uint32_t i = 0; i < TT_MVMUL_TILE_DIM; ++i) {
                x.v[size_t(t) * TT_GPT_OSS_HEAD_SIZE + dt * 16u + i] =
                    pack_l1_acc_bf16_proxy(fp32_to_bf16(d.v_bias[dt * 16u + i]), pack_dst_bf16_proxy(chain[i]));
            }
        }
    }
    return x;
}

// One producer's block b of tokens and strip over `waves` waves, with its bias (FP32 for RoPE, else bf16, once per
// token) for each wave, the tokens' positions and, for RoPE, where the table holds dim tile dt's pairs
// (write_qkv_rope_table).
TtEp32QkvJob load_qkv_worker(TtSimApi &api, size_t chip, uint32_t coord, const QkvLayout &l, const QkvData &d,
                             uint32_t b, const std::vector<uint8_t> &strip, const float *bias, uint32_t rope,
                             uint32_t dt, uint32_t waves, uint32_t nonce, Ep32Programs &programs) {
    hold_ep32_worker(api, chip, coord);
    const auto rows = d.rows.begin() + size_t(b) * qkv_tokens * TT_GPT_OSS_DIM;
    write_tile_bytes(
        api, chip, coord, l.input,
        ep32_pair_input({rows, rows + size_t(qkv_tokens) * TT_GPT_OSS_DIM}, qkv_tokens, TT_MVMUL_K_TILES).data(),
        qkv_input_bytes);
    const uint32_t ready_addr = ep32_counter(ep32_counter_qkv_ready);
    write_u32(api, open_tile_l1(api, chip, coord, ready_addr), nonce ^ qkv_host_input);
    add_ep32_shared_load(programs, coord, l.strip, strip.data(), qkv_strip_bytes);
    if (waves > l.waves) {
        throw std::runtime_error("qkv: " + std::to_string(waves) + " waves, the layout holds " +
                                 std::to_string(l.waves));
    }
    std::vector<uint8_t> table;
    const auto put = [&](auto value) {
        const uint8_t *at = (const uint8_t *)&value;
        table.insert(table.end(), at, at + sizeof(value));
    };
    for (uint32_t t = 0; t < qkv_tokens; ++t) {
        for (uint32_t i = 0; i < TT_MVMUL_TILE_DIM; ++i) {
            if (rope == TT_EP32_QKV_PLAIN) {
                put(fp32_to_bf16(bias[i]));
            } else {
                put(bias[i]);
            }
        }
    }
    std::vector<uint8_t> tables((waves - 1u) * TT_EP32_QKV_OUT_BYTES + table.size());
    for (uint32_t w = 0; w < waves; ++w) {
        std::copy(table.begin(), table.end(), tables.begin() + w * TT_EP32_QKV_OUT_BYTES);
    }
    add_ep32_load(programs, coord, l.out, tables.data(), uint32_t(tables.size()));
    TtEp32QkvJob job{};
    job.nonce = nonce;
    job.kind = TT_EP32_KIND_QKV;
    job.rope = rope;
    job.rope_addr = qkv_rope_dram + dt * TT_MVMUL_TILE_DIM * uint32_t(sizeof(float));
    if (d.positions.size() > TT_EP32_POSITIONS_USERS) {
        throw std::runtime_error("qkv: " + std::to_string(d.positions.size()) + " users' positions, a worker holds " +
                                 std::to_string(TT_EP32_POSITIONS_USERS));
    }
    write_tile_bytes(api, chip, coord, TT_EP32_POSITIONS_ADDR, d.positions.data(),
                     uint32_t(d.positions.size() * sizeof(uint32_t)));
    job.first_user = b * qkv_tokens;
    job.rope_waves = waves;
    job.strip_addr = l.strip;
    job.input_addr = l.input;
    job.out_addr = l.out;
    job.pack_addr = l.pack;
    job.ready_addr = ready_addr;
    job.ready_nonce = nonce ^ qkv_host_input;
    return job;
}

// A user's new positions (TtEp32QkvJob kv) from its first step's, in its chunks as the KV cache places them among
// kv_users (attn_kv_placement), or with `window` in its ring chunk.
struct QkvKvRow {
    uint32_t user, position, kv_users;
    bool window;
};

std::vector<QkvKvRow> qkv_kv_rows(const std::vector<uint32_t> &positions, bool window) {
    std::vector<QkvKvRow> rows;
    for (uint32_t u = 0; u < positions.size(); ++u) {
        rows.push_back({u, positions[u], attn_kv_users(positions.size()), window});
    }
    return rows;
}

// Where the user's row of step `step` goes: the channel, the tile of K's dim tile 0 of layer 0 and the row in it. Dim
// tile d is d tiles on, and V TT_EP32_ATTN_KV_BYTES on.
struct QkvKvAt {
    uint32_t coord, tile, row;
};

QkvKvAt qkv_kv_at(const QkvKvRow &r, uint32_t step) {
    const uint32_t p = r.position + step, chunk = r.window ? 0u : p / attn_chunk_positions;
    return {dram_endpoint(tt_ep32_kv_channel(r.user, chunk), 0u).coord,
            attn_slot_addr(tt_ep32_kv_slot(r.user, chunk, r.kv_users), 0u) +
                p % attn_chunk_positions / attn_block * 4u * TT_EP32_ATTN_TILE_BYTES,
            p % attn_block};
}

// Block b's tokens' K or V rows to their positions in DRAM, `offset` on from K's dim tile 0 of layer 0.
void qkv_kv_destinations(TtEp32QkvJob &job, const std::vector<QkvKvRow> &rows, uint32_t b, uint32_t offset) {
    job.kv = 1u;
    for (uint32_t c = 0; c < TT_EP32_KV_CHANNELS; ++c) {
        job.kv_coord[c] = dram_endpoint(c, 0u).coord;
    }
    job.kv_base = attn_slot_addr(0u, 0u);
    job.kv_users = rows[b * qkv_tokens].kv_users;
    job.first_user = rows[b * qkv_tokens].user;
    job.window = rows[b * qkv_tokens].window ? 1u : 0u;
    job.dst_offset[0] = offset;
}

// One chip's qkv: the producers, where each user's q goes (TtEp32AttnChunkJob's layout), where its new K and V rows go,
// and the producers' arrival counter. Over `waves` waves of 32 users each wave's q goes q_stride past the wave
// before's, and its arrivals to the next counter.
struct QkvChip {
    size_t chip = 0;
    std::vector<uint32_t> producers;
    QkvLayout layout = qkv_bench_layout;
    std::array<uint32_t, qkv_users> q_coord{}, q_addr{};
    std::vector<QkvKvRow> kv_rows;
    uint32_t count_coord = 0, count_addr = 0;
    uint32_t waves = 1, q_stride = 0;
};

// Each producer's data; their jobs go to `programs`. Block b's producers take its 32 q strips (head h's dim tile d is
// 4h + d), then its 4 K strips and 4 V strips. Layer 0's also writes the chip's RoPE table, which every layer reads.
void load_qkv_chip(TtSimApi &api, const QkvChip &q, const QkvData &d, uint32_t nonce, uint32_t layer,
                   Ep32Programs &programs) {
    const uint32_t kv = layer * attn_layer_kv_bytes;
    if (q.producers.size() != qkv_producers) {
        throw std::runtime_error("qkv: " + std::to_string(q.producers.size()) + " producers, not " +
                                 std::to_string(qkv_producers));
    }
    if (layer == 0) {
        write_qkv_rope_table(api, q.chip);
    }
    uint32_t next = 0;
    // The next producer's job; it takes destinations before it is added.
    const auto add = [&](uint32_t b, const std::vector<uint8_t> &strip, const float *bias, uint32_t rope, uint32_t dt,
                         auto destinations) {
        const uint32_t coord = q.producers[next];
        TtEp32QkvJob job =
            load_qkv_worker(api, q.chip, coord, q.layout, d, b, strip, bias, rope, dt, q.waves, nonce, programs);
        job.first_token = next % TT_EP32_QKV_TOKENS;
        job.rope_coord = dram_endpoint(next % bh_dram_channels, 0u).coord;
        job.stagger = job.first_token * qkv_stagger_cycles;
        job.count_coord = q.count_coord;
        job.count_addr = q.count_addr;
        destinations(job);
        add_ep32_job(programs, coord, job);
        std::vector<TtEp32WavePatch> patches = {
            ep32_wave_patch(offsetof(TtEp32QkvJob, first_user), TT_EP32_PATCH_STEP, qkv_users),
            ep32_wave_patch(offsetof(TtEp32QkvJob, count_addr), TT_EP32_PATCH_STEP, TT_EP32_FLAG_STRIDE),
            ep32_wave_patch(offsetof(TtEp32QkvJob, out_addr), TT_EP32_PATCH_STEP, TT_EP32_QKV_OUT_BYTES),
            ep32_wave_patch(offsetof(TtEp32QkvJob, rope_waves), TT_EP32_PATCH_SET, 0u)};
        for (uint32_t t = 0; t < qkv_tokens && !job.kv; ++t) {
            patches.push_back(ep32_wave_patch(offsetof(TtEp32QkvJob, dst_addr) + t * sizeof(uint32_t),
                                              TT_EP32_PATCH_STEP, q.q_stride));
        }
        loop_ep32_job(programs, coord, q.waves, patches, false);
        ++next;
    };
    for (uint32_t b = 0; b < qkv_blocks; ++b) {
        for (uint32_t h = 0; h < qkv_heads; ++h) {
            for (uint32_t dt = 0; dt < 4u; ++dt) {
                add(b, d.q[4u * h + dt], d.q_bias.data() + (4u * h + dt) * 16u, TT_EP32_QKV_ROPE_SPLIT, dt,
                    [&](TtEp32QkvJob &job) {
                        for (uint32_t t = 0; t < qkv_tokens; ++t) {
                            job.dst_coord[t] = q.q_coord[b * qkv_tokens + t];
                            job.dst_addr[t] = q.q_addr[b * qkv_tokens + t];
                        }
                        job.dst_offset[0] = (dt * 2u * qkv_heads + h) * qkv_row_bytes;
                        job.dst_offset[1] = ((dt * 2u + 1u) * qkv_heads + h) * qkv_row_bytes;
                    });
            }
        }
        for (uint32_t dt = 0; dt < 4u; ++dt) {
            add(b, d.k[dt], d.k_bias.data() + dt * 16u, TT_EP32_QKV_ROPE, dt,
                [&](TtEp32QkvJob &job) { qkv_kv_destinations(job, q.kv_rows, b, kv + dt * TT_EP32_ATTN_TILE_BYTES); });
        }
        for (uint32_t dt = 0; dt < 4u; ++dt) {
            add(b, d.v[dt], d.v_bias.data() + dt * 16u, TT_EP32_QKV_PLAIN, dt, [&](TtEp32QkvJob &job) {
                qkv_kv_destinations(job, q.kv_rows, b, kv + TT_EP32_ATTN_KV_BYTES + dt * TT_EP32_ATTN_TILE_BYTES);
            });
        }
    }
}

// qkv for one chip's KV head: 80 producers, the hubs they write q to and the K and V tiles in DRAM. Returns the span
// from the first start to the last end.
Ep32Run run_ep32_qkv(TtSimApi &api, size_t chip, const std::vector<TensixWorker> &workers, double mhz) {
    if (workers.size() < qkv_producers + qkv_hubs) {
        throw std::runtime_error("qkv bench needs " + std::to_string(qkv_producers + qkv_hubs) + " workers");
    }
    const QkvData d = qkv_data(2030u);
    QkvChip q;
    q.chip = chip;
    for (uint32_t w = 0; w < qkv_producers; ++w) {
        q.producers.push_back(workers[w].coord);
    }
    uint32_t hubs[qkv_hubs];
    for (uint32_t u = 0; u < qkv_hubs; ++u) {
        hubs[u] = workers[qkv_producers + u].coord;
        q.q_coord[u] = hubs[u];
        q.q_addr[u] = qkv_q_addr;
    }
    q.kv_rows = qkv_kv_rows(d.positions, false);
    q.count_coord = hubs[0];
    q.count_addr = qkv_count_addr;
    const std::vector<QkvKvRow> &kv_rows = q.kv_rows;
    const std::vector<uint16_t> sentinel(TT_EP32_ATTN_TILE_BYTES / sizeof(uint16_t), qkv_kv_sentinel);
    // Each K or V tile a new row goes to, as (coord, address).
    const auto for_each_kv_tile = [&](auto f) {
        for (uint32_t u = 0; u < qkv_users; ++u) {
            for (uint32_t kv = 0; kv < 2u; ++kv) {
                for (uint32_t dt = 0; dt < 4u; ++dt) {
                    f(u, kv, dt,
                      qkv_kv_at(kv_rows[u], 0u).tile + kv * TT_EP32_ATTN_KV_BYTES + dt * TT_EP32_ATTN_TILE_BYTES);
                }
            }
        }
    };
    for_each_kv_tile([&](uint32_t u, uint32_t, uint32_t, uint32_t addr) {
        write_tile_bytes(api, chip, qkv_kv_at(kv_rows[u], 0u).coord, addr, sentinel.data(), TT_EP32_ATTN_TILE_BYTES);
    });
    hold_ep32_worker(api, chip, q.count_coord);
    write_u32(api, open_tile_l1(api, chip, q.count_coord, q.count_addr), 0u);
    const uint32_t nonce = ep32_nonce();
    Ep32Programs programs;
    load_qkv_chip(api, q, d, nonce, 0u, programs);
    Ep32Run run = run_ep32_chip(api, chip, programs, mhz, "qkv bench");
    const uint32_t counted = read_u32(api, open_tile_l1(api, chip, q.count_coord, q.count_addr));
    if (counted != qkv_producers) {
        throw std::runtime_error("qkv bench: " + std::to_string(counted) + " of " + std::to_string(qkv_producers) +
                                 " producers counted in");
    }
    const QkvExpected want = qkv_expected(d, 0u);
    const auto mismatch = [](const std::string &what, uint16_t got, uint16_t expect) {
        return std::runtime_error("qkv bench: " + what + " is " + std::to_string(bf16_to_fp32(got)) + ", expected " +
                                  std::to_string(bf16_to_fp32(expect)));
    };
    std::vector<uint16_t> got(qkv_q_user_bytes / sizeof(uint16_t));
    for (uint32_t u = 0; u < qkv_users; ++u) {
        read_tile_bytes(api, chip, hubs[u], qkv_q_addr, got.data(), qkv_q_user_bytes);
        for (size_t i = 0; i < got.size(); ++i) {
            const uint16_t expect = want.q[u * got.size() + i];
            if (got[i] != expect) {
                throw mismatch("user " + std::to_string(u) + "'s q value " + std::to_string(i), got[i], expect);
            }
        }
        run.checked += got.size();
    }
    for_each_kv_tile([&](uint32_t u, uint32_t kv, uint32_t dt, uint32_t addr) {
        std::vector<uint16_t> tile(TT_EP32_ATTN_TILE_BYTES / sizeof(uint16_t));
        read_tile_bytes(api, chip, qkv_kv_at(kv_rows[u], 0u).coord, addr, tile.data(), TT_EP32_ATTN_TILE_BYTES);
        const uint16_t *row = (kv ? want.v : want.k).data() + size_t(u) * TT_GPT_OSS_HEAD_SIZE + dt * 16u;
        for (uint32_t i = 0; i < tile.size(); ++i) {
            const bool written = i / TT_MVMUL_TILE_DIM == qkv_kv_at(kv_rows[u], 0u).row;
            const uint16_t expect = written ? row[i % TT_MVMUL_TILE_DIM] : qkv_kv_sentinel;
            if (tile[i] != expect) {
                throw mismatch(std::string("user ") + std::to_string(u) + "'s " + (kv ? "V" : "K") + " tile " +
                                   std::to_string(dt) + " value " + std::to_string(i),
                               tile[i], expect);
            }
        }
        run.checked += TT_MVMUL_TILE_DIM;
    });
    return run;
}

// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// EP32 on gpt-oss-120b's weights (tt-lab requant's .ttq): the layer bench's source (Ep32Source) from the model's
// tensors in place of the benches' draws. TP index p holds KV head p and its query heads 8p..8p+7, and the O
// projection's input columns 512p..512p + 511, with the O bias on TP index 0; chip c holds experts 4c..4c+3. Included
// by tt_backend.cpp after tt_ep32_layer.cpp.

const TtqTensor &model_tensor(const TtqFile &ttq, uint32_t layer, const char *name, uint32_t format,
                              std::initializer_list<uint64_t> shape) {
    const std::string full = "blk." + std::to_string(layer) + "." + name;
    return require_ttq_tensor(ttq, full.c_str(), format, shape);
}

// The bf16 value of row `row` (of 16) at K index k in a BF16 Tensix strip (pack_bf16_tensix_block).
constexpr size_t model_tensix_at(uint32_t row, uint32_t k) {
    return size_t(k / TT_MVMUL_TILE_DIM) * (TT_MVMUL_BF16_A_TILE_BYTES / sizeof(uint16_t)) +
           k % TT_MVMUL_TILE_DIM / 2u * 32u + k % 2u * TT_MVMUL_TILE_DIM + row;
}

// Row `row` of a BF16 Tensix tensor into row `to` of `strip`, a strip of the tensor's K.
void model_tensix_row(const TtqTensor &t, size_t row, uint8_t *strip, uint32_t to) {
    const uint32_t k_count = uint32_t(t.shape[0]);
    const uint16_t *from = (const uint16_t *)t.data + row / TT_MVMUL_TILE_DIM * k_count * TT_MVMUL_TILE_DIM;
    uint16_t *into = (uint16_t *)strip;
    for (uint32_t k = 0; k < k_count; ++k) {
        into[model_tensix_at(to, k)] = from[model_tensix_at(uint32_t(row % TT_MVMUL_TILE_DIM), k)];
    }
}

// K tile k of strip s of a BF16 Tensix tensor.
const uint8_t *model_tensix_tile(const TtqTensor &t, size_t s, uint32_t k) {
    const size_t strip_bytes = size_t(t.shape[0]) * TT_MVMUL_TILE_DIM * sizeof(uint16_t);
    return (const uint8_t *)t.data + s * strip_bytes + size_t(k) * TT_MVMUL_BF16_A_TILE_BYTES;
}

// K tiles k_first.. of strip s of a BF16 Tensix tensor, `bytes` of them.
std::vector<uint8_t> model_tensix_strip(const TtqTensor &t, size_t s, uint32_t k_first, uint32_t bytes) {
    const uint8_t *from = model_tensix_tile(t, s, k_first);
    return {from, from + bytes};
}

std::vector<float> model_floats(const TtqTensor &t, size_t first, size_t count) {
    std::vector<float> values(count);
    for (size_t i = 0; i < count; ++i) {
        values[i] = bf16_linear_value(t, first + i);
    }
    return values;
}

// TP index tp's qkv weights (QkvData), its users' rows unset: each query head's 4 dim tiles and K's with RoPE's pairs
// in the layout qkv_expected takes (dim tile d, column i: head dim 8 d + i / 2, the pair's y 32 on in the odd
// columns), V's in order.
QkvData model_qkv(const TtqFile &ttq, uint32_t layer, uint32_t tp) {
    constexpr uint32_t head = TT_GPT_OSS_HEAD_SIZE, kv = TT_EP32_TP * head;
    const TtqTensor &q = model_tensor(ttq, layer, "attn_q.weight", ttq_format_bf16_tensix,
                                      {TT_GPT_OSS_DIM, uint64_t(TT_EP32_TP) * qkv_heads * head});
    const TtqTensor &k = model_tensor(ttq, layer, "attn_k.weight", ttq_format_bf16_tensix, {TT_GPT_OSS_DIM, kv});
    const TtqTensor &v = model_tensor(ttq, layer, "attn_v.weight", ttq_format_bf16_tensix, {TT_GPT_OSS_DIM, kv});
    const TtqTensor &q_bias =
        model_tensor(ttq, layer, "attn_q.bias", ttq_format_bf16_linear, {uint64_t(TT_EP32_TP) * qkv_heads * head});
    const TtqTensor &k_bias = model_tensor(ttq, layer, "attn_k.bias", ttq_format_bf16_linear, {kv});
    const TtqTensor &v_bias = model_tensor(ttq, layer, "attn_v.bias", ttq_format_bf16_linear, {kv});
    const auto strips = [&](const TtqTensor &w, const TtqTensor &b, uint32_t h, bool rope,
                            std::vector<std::vector<uint8_t>> &out, std::vector<float> &bias) {
        for (uint32_t dt = 0; dt < head / TT_MVMUL_TILE_DIM; ++dt) {
            std::vector<uint8_t> &strip = out.emplace_back(qkv_strip_bytes);
            for (uint32_t i = 0; i < TT_MVMUL_TILE_DIM; ++i) {
                const uint32_t dim = rope ? 8u * dt + i / 2u + i % 2u * head / 2u : dt * TT_MVMUL_TILE_DIM + i;
                model_tensix_row(w, size_t(h) * head + dim, strip.data(), i);
                bias.push_back(bf16_linear_value(b, size_t(h) * head + dim));
            }
        }
    };
    QkvData d;
    for (uint32_t h = 0; h < qkv_heads; ++h) {
        strips(q, q_bias, tp * qkv_heads + h, true, d.q, d.q_bias);
    }
    strips(k, k_bias, tp, true, d.k, d.k_bias);
    strips(v, v_bias, tp, false, d.v, d.v_bias);
    d.rows.assign(size_t(qkv_users) * TT_GPT_OSS_DIM, fp32_to_bf16(NAN));
    return d;
}

// TP index tp's query heads' sinks, one bf16 logit each.
std::vector<uint16_t> model_sinks(const TtqFile &ttq, uint32_t layer, uint32_t tp) {
    const TtqTensor &t =
        model_tensor(ttq, layer, "attn_sinks.weight", ttq_format_bf16_linear, {uint64_t(TT_EP32_TP) * qkv_heads});
    std::vector<uint16_t> sinks;
    for (uint32_t h = 0; h < qkv_heads; ++h) {
        sinks.push_back(bf16_linear_bits(t, tp * qkv_heads + h));
    }
    return sinks;
}

// TP index tp's O strips (its heads' K tiles of each in O's input order, compose_o_head_tile), and the O bias on TP
// index 0.
OData model_o(const TtqFile &ttq, uint32_t layer, uint32_t tp) {
    const TtqTensor &w = model_tensor(ttq, layer, "attn_output.weight", ttq_format_bf16_tensix,
                                      {uint64_t(TT_EP32_TP) * o_k, TT_GPT_OSS_DIM});
    const TtqTensor &b = model_tensor(ttq, layer, "attn_output.bias", ttq_format_bf16_linear, {TT_GPT_OSS_DIM});
    OData d;
    for (uint32_t s = 0; s < o_strips; ++s) {
        std::vector<uint8_t> &strip = d.strips.emplace_back();
        for (uint32_t tile = 0; tile < TT_EP32_O_K_TILES; ++tile) {
            const uint8_t *k = model_tensix_tile(w, s, tp * TT_EP32_O_K_TILES + compose_o_head_tile(tile));
            strip.insert(strip.end(), k, k + TT_MVMUL_BF16_A_TILE_BYTES);
        }
    }
    d.bias = tp == 0 ? model_floats(b, 0u, TT_GPT_OSS_DIM) : std::vector<float>(TT_GPT_OSS_DIM, 0.0f);
    return d;
}

std::vector<float> model_norm(const TtqFile &ttq, const std::string &name) {
    return model_floats(require_ttq_tensor(ttq, name.c_str(), ttq_format_bf16_linear, {TT_GPT_OSS_DIM}), 0u,
                        TT_GPT_OSS_DIM);
}

std::vector<float> model_input_norm(const TtqFile &ttq, uint32_t layer) {
    return model_norm(ttq, "blk." + std::to_string(layer) + ".attn_norm.weight");
}

// The layer's owner weights: the post-attention norm and router, and the combine's norm, the next layer's input norm or
// the output norm after the last of `layers`. The residuals the device holds are NaN.
OwnerData model_owner(const TtqFile &ttq, uint32_t layer, uint32_t layers) {
    const TtqTensor &router =
        model_tensor(ttq, layer, "ffn_gate_inp.weight", ttq_format_bf16_tensix, {TT_GPT_OSS_DIM, TT_EP32_EXPERTS});
    const TtqTensor &router_bias =
        model_tensor(ttq, layer, "ffn_gate_inp.bias", ttq_format_bf16_linear, {TT_EP32_EXPERTS});
    OwnerData d;
    for (uint32_t u = 0; u < owner_users; ++u) {
        d.residual[u].assign(TT_GPT_OSS_DIM, NAN);
        d.partials[u].fill(std::vector<float>(TT_GPT_OSS_DIM, 0.0f));
        d.outputs[u].assign(size_t(TT_EP32_TOP_K) * TT_GPT_OSS_DIM, 0u);
        d.output_weights[u].fill(0.0f);
    }
    d.norm_weight = model_norm(ttq, "blk." + std::to_string(layer) + ".post_attention_norm.weight");
    d.next_norm_weight =
        layer + 1u < layers ? model_input_norm(ttq, layer + 1u) : model_norm(ttq, "output_norm.weight");
    for (uint32_t r = 0; r < TT_EP32_ROUTERS; ++r) {
        d.strips[r] = model_tensix_strip(router, r, 0u, router_strip_bytes);
    }
    d.router_bias = model_floats(router_bias, 0u, TT_EP32_EXPERTS);
    return d;
}

// Chip `chip`'s experts' BFP8 strips and bf16 biases, their gate, up and down.
MoeWeights model_moe(const TtqFile &ttq, uint32_t layer, size_t chip) {
    constexpr const char *names[moe_matrices] = {"ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"};
    constexpr size_t expert_bytes = size_t(moe_chunks) * TT_BFP8_STRIP_BYTES;
    MoeWeights w;
    for (uint32_t m = 0; m < moe_matrices; ++m) {
        const TtqTensor &strips =
            model_tensor(ttq, layer, (std::string(names[m]) + ".weight.bfp8").c_str(), ttq_format_bfp8_strip,
                         {TT_GPT_OSS_DIM, TT_GPT_OSS_DIM, TT_EP32_EXPERTS});
        const TtqTensor &bias = model_tensor(ttq, layer, (std::string(names[m]) + ".bias").c_str(),
                                             ttq_format_bf16_linear, {TT_GPT_OSS_DIM, TT_EP32_EXPERTS});
        if (strips.size != expert_bytes * TT_EP32_EXPERTS) {
            throw std::runtime_error("model: " + std::string(names[m]) + " holds " + std::to_string(strips.size) +
                                     " bytes, not " + std::to_string(TT_EP32_EXPERTS) + " experts of BFP8 strips");
        }
        for (uint32_t e = 0; e < TT_EP32_CHIP_EXPERTS; ++e) {
            const size_t expert = chip * TT_EP32_CHIP_EXPERTS + e;
            const uint8_t *from = (const uint8_t *)strips.data + expert * expert_bytes;
            w.strips[e][m].assign(from, from + expert_bytes);
            for (uint32_t i = 0; i < TT_GPT_OSS_DIM; ++i) {
                w.bias[e][m].push_back(bf16_linear_bits(bias, expert * TT_GPT_OSS_DIM + i));
            }
        }
    }
    return w;
}

// TP index tp's vocabulary share of the LM head, its users' rows unset.
HeadData model_head(const TtqFile &ttq, uint32_t tp) {
    const TtqTensor &w =
        require_ttq_tensor(ttq, "output.weight", ttq_format_bf16_tensix, {TT_GPT_OSS_DIM, TT_GPT_OSS_VOCAB});
    HeadData d;
    for (uint32_t s = 0; s < head_strips; ++s) {
        d.strips.push_back(model_tensix_strip(w, size_t(tp) * head_strips + s, 0u, head_strip_bytes));
    }
    return d;
}

std::vector<uint16_t> model_embed_row(const TtqFile &ttq, uint32_t token) {
    const TtqTensor &t =
        require_ttq_tensor(ttq, "token_embd.weight", ttq_format_bf16_linear, {TT_GPT_OSS_DIM, TT_GPT_OSS_VOCAB});
    const uint16_t *row = (const uint16_t *)t.data + size_t(token) * TT_GPT_OSS_DIM;
    return {row, row + TT_GPT_OSS_DIM};
}

// The model's first `layers` layers and head for each ring's users from `tokens` ([ring][user]) at `positions`, every
// KV head of a ring its own; `chip_tp` is each chip's TP index.
Ep32Source model_source(const TtqFile &ttq, uint32_t layers, const std::vector<uint32_t> &chip_tp,
                        std::vector<std::vector<uint32_t>> tokens, std::vector<uint32_t> positions) {
    if (ttq.layer_count() < layers || ttq.expert_count() != TT_EP32_EXPERTS) {
        throw std::runtime_error("model: " + std::to_string(ttq.layer_count()) + " layers of " +
                                 std::to_string(ttq.expert_count()) + " experts, the run takes " +
                                 std::to_string(layers) + " of " + std::to_string(TT_EP32_EXPERTS));
    }
    const bool sized = std::all_of(tokens.begin(), tokens.end(), [](const auto &t) { return t.size() == qkv_users; });
    if (tokens.empty() || !sized || positions.size() != qkv_users) {
        throw std::runtime_error("model: each ring's " + std::to_string(qkv_users) + " users' tokens and positions");
    }
    Ep32Source s;
    s.layer = [&ttq, layers, chip_tp](uint32_t layer) {
        LayerWeights w = layer_weights(chip_tp.size());
        for (uint32_t tp = 0; tp < TT_EP32_TP; ++tp) {
            w.heads.push_back({model_qkv(ttq, layer, tp), {}, {}, std::vector(qkv_users, model_sinks(ttq, layer, tp))});
        }
        const OwnerData owner = model_owner(ttq, layer, layers);
        const std::vector<float> input_norm = model_input_norm(ttq, layer);
        host_parallel(chip_tp.size(), [&](size_t chip) {
            w.o[chip] = model_o(ttq, layer, chip_tp[chip]);
            w.owners[chip] = owner;
            w.moe[chip] = model_moe(ttq, layer, chip);
            w.input_norm[chip] = input_norm;
        });
        return w;
    };
    s.embed_row = [&ttq](uint32_t token) { return model_embed_row(ttq, token); };
    s.embed_norm = model_input_norm(ttq, 0u);
    s.head = [&ttq](uint32_t tp) { return model_head(ttq, tp); };
    s.tokens = std::move(tokens);
    s.positions = std::move(positions);
    return s;
}

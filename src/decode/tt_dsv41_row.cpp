// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// One row through a DeepSeek V4.1 Flash backbone layer in the device's arithmetic, in the release's order
// (inference/model.py, Block.forward), on the release's weights and the reference's rows.
// Host only. It computes nothing itself: each step is the proxy the device benches match bit for bit,
// fed the release's tensors in that proxy's layout. Where a step's device arithmetic is not built the row goes on
// from the reference's row past it, and the stop is listed (dsv41_row_stops). Included
// by tt_backend.cpp after its proxies.

#include "decode/dsv41_rope.h"
#include "weights/dsv41_weights.h"
#include "common/safetensors.h"

#include <cinttypes>

namespace {

constexpr size_t row_stream_values = size_t(TT_DSV41_MHC_STREAMS) * TT_DSV41_DIM;
constexpr uint32_t row_chunks = TT_DSV41_DIM / TT_DSV41_MHC_COLS;
constexpr uint32_t row_mix_values = TT_DSV41_MHC_DOTS;

enum Dsv41RowSite : uint32_t {
    row_attn,
    row_ffn,
    row_sites,
};

// A layer's tensors as the release holds them, for the steps built so far.
struct Dsv41RowTensors {
    std::vector<float> hc_fn[row_sites];    // [dot][stream][TT_DSV41_DIM]
    std::vector<float> hc_base[row_sites];  // [dot]
    std::vector<float> hc_scale[row_sites]; // pre's, post's, comb's
    std::vector<float> norm[row_sites];     // attn_norm's and ffn_norm's weight
    std::vector<float> kv_norm;             // [TT_DSV41_HEAD_DIM]
    std::vector<float> q_norm;              // [TT_DSV41_Q_LORA]
    std::vector<float> compress_norm;       // [TT_DSV41_HEAD_DIM], compressor.norm's; none without a compressor
    std::vector<float> compress_knorm;      // [TT_DSV41_INDEX_DIM], indexer.k_norm's; with a compressor
    std::vector<uint16_t> wk;               // [TT_DSV41_INDEX_DIM][TT_DSV41_HEAD_DIM], indexer.wk's, BF16; the same
    uint32_t compress_ratio = 0;            // 0 without a compressor
    std::vector<uint16_t> gate;             // [expert][TT_DSV41_DIM], BF16
    std::vector<float> bias;                // [expert]
    uint32_t layer = 0;                     // Its layer slot, whose rule its route follows (dsv41_slot_top_k)
};

// The same tensors as the proxies take them.
struct Dsv41RowWeights {
    std::vector<std::vector<float>> hc_slots[row_sites]; // [place], dsv41_hc_slots' layout
    // [place], dsv41_hc_slot_plane_blocks' layout: the dots on the FPU. None: on the summers' SFPU, as built.
    std::vector<std::vector<uint16_t>> hc_blocks[row_sites];
    TtDsv41MhcParams params[row_sites];
    std::vector<float> norm[row_sites];
    std::vector<float> kv_norm;
    std::vector<float> q_norm;
    Dsv41CompressWeights compress;
    uint32_t compress_ratio;
    std::vector<std::vector<uint16_t>> router; // [scorer TT_DSV41_BLOCK_CHIPS + place], dsv41_router_weights' layout
    std::vector<float> bias;
    uint32_t layer;
    // With hc_blocks, the order of a row's sum of squares (dsv41_row_fpu_dots).
    Dsv41HcSquares hc_squares;
};

// A router's gate: its experts' weights ([expert][TT_DSV41_DIM] BF16) and biases.
struct Dsv41Gate {
    std::vector<uint16_t> weight;
    std::vector<float> bias;
};

// Where a drafter stage's expert lies among the backbone's TT_DSV41_EXPERTS router slots (the device's form of a
// stage's router, dsv41_stage_router_slot): a block place scores its own TT_DSV41_DRAFT_PLACE_EXPERTS experts
// (16 p on) as the first of its TT_DSV41_ROUTER_EXPERTS, a router tile's first face. The place's other slots are no
// expert: a zero gate under a bias no score reaches (TT_DSV41_ROUTER_PAD_BIAS).
constexpr bool dsv41_stage_router_holds(uint32_t slot) {
    return slot % TT_DSV41_ROUTER_EXPERTS < TT_DSV41_DRAFT_PLACE_EXPERTS;
}
constexpr uint32_t dsv41_stage_slot_expert(uint32_t slot) {
    return slot / TT_DSV41_ROUTER_EXPERTS * TT_DSV41_DRAFT_PLACE_EXPERTS + slot % TT_DSV41_ROUTER_EXPERTS;
}
static_assert(TT_DSV41_DRAFT_PLACE_EXPERTS == 16u &&
              dsv41_stage_router_slot(127u) == 7u * TT_DSV41_ROUTER_EXPERTS + 15u &&
              dsv41_stage_slot_expert(dsv41_stage_router_slot(37u)) == 37u && dsv41_stage_router_holds(63u) &&
              !dsv41_stage_router_holds(64u));

// A drafter stage's gate (`stage`, its dsv41_dram_draft_experts experts as shipped) laid as the backbone's.
Dsv41Gate dsv41_stage_gate(const Dsv41Gate &stage) {
    if (stage.bias.size() != dsv41_dram_draft_experts || stage.weight.size() != stage.bias.size() * TT_DSV41_DIM) {
        throw std::runtime_error("dsv41 row: a drafter stage's gate is not its " +
                                 std::to_string(dsv41_dram_draft_experts) + " experts'");
    }
    Dsv41Gate laid{std::vector<uint16_t>(size_t(TT_DSV41_EXPERTS) * TT_DSV41_DIM),
                   std::vector<float>(TT_DSV41_EXPERTS, TT_DSV41_ROUTER_PAD_BIAS)};
    for (uint32_t e = 0; e < dsv41_dram_draft_experts; ++e) {
        const uint32_t slot = dsv41_stage_router_slot(e);
        std::copy_n(&stage.weight[size_t(e) * TT_DSV41_DIM], TT_DSV41_DIM, &laid.weight[size_t(slot) * TT_DSV41_DIM]);
        laid.bias[slot] = stage.bias[e];
    }
    return laid;
}

Dsv41RowWeights dsv41_row_weights(const Dsv41RowTensors &t) {
    Dsv41RowWeights w;
    for (uint32_t site = 0; site < row_sites; ++site) {
        for (uint32_t place = 0; place < TT_DSV41_BLOCK_CHIPS; ++place) {
            w.hc_slots[site].push_back(dsv41_hc_slots(t.hc_fn[site].data(), place));
        }
        std::memcpy(w.params[site].scale, t.hc_scale[site].data(), sizeof(w.params[site].scale));
        std::memcpy(w.params[site].base, t.hc_base[site].data(), sizeof(w.params[site].base));
        w.norm[site] = t.norm[site];
    }
    for (uint32_t tile = 0; tile < TT_DSV41_BLOCK_CHIPS * TT_DSV41_BLOCK_CHIPS; ++tile) {
        w.router.push_back(
            dsv41_router_weights(t.gate.data(), tile / TT_DSV41_BLOCK_CHIPS, tile % TT_DSV41_BLOCK_CHIPS));
    }
    w.kv_norm = t.kv_norm;
    w.q_norm = t.q_norm;
    w.compress = {t.compress_norm, t.compress_knorm, dsv41_compress_wk_strips(t.wk)};
    w.compress_ratio = t.compress_ratio;
    w.bias = t.bias;
    w.layer = t.layer;
    return w;
}

// A collapse's x w as the column jobs and the router tiles hold it: its BFP8 row's values (BF16).
std::vector<uint16_t> dsv41_row_held(const float *xw) {
    std::vector<uint8_t> row(TT_DSV41_ROW_BYTES);
    std::vector<uint16_t> values(TT_DSV41_DIM);
    dsv41_pack_row(xw, row.data());
    dsv41_row_values(row.data(), values.data());
    return values;
}

// The mix that leaves a row's streams as they are and collapses them by `pre`: the fused site's collapse alone.
TtDsv41MhcMix dsv41_row_collapse_mix(const float *pre) {
    TtDsv41MhcMix mix{};
    for (uint32_t i = 0; i < TT_DSV41_MHC_STREAMS; ++i) {
        mix.pre[i] = std::bit_cast<uint32_t>(pre[i]);
        mix.comb[i][i] = std::bit_cast<uint32_t>(1.0f);
    }
    return mix;
}

// A collapse's sums of squares as its consumers hold them: a place's from its chunks' totals (as a summer adds
// them), and the norm's scale from the places' in order (dsv41_row_scores_expected's).
struct Dsv41RowSquares {
    std::array<float, TT_DSV41_BLOCK_CHIPS> place;
    float scale;
};

Dsv41RowSquares dsv41_row_squares(const float *xsq) {
    Dsv41RowSquares squares{};
    float sum = 0.0f;
    for (uint32_t c = 0; c < row_chunks; ++c) {
        float &place = squares.place[c / TT_DSV41_SITE_CHUNKS];
        place = c % TT_DSV41_SITE_CHUNKS ? rv32f_add_value(place, xsq[c]) : xsq[c];
    }
    for (uint32_t p = 0; p < TT_DSV41_BLOCK_CHIPS; ++p) {
        sum = p ? rv32f_add_value(sum, squares.place[p]) : squares.place[p];
    }
    squares.scale = dsv41_inverse_rms_expected(sum, TT_DSV41_DIM);
    return squares;
}

// A row's router: every block place's scores of its experts from the routing places' partial logits of the row's
// BFP8 x w, then the route by its layer slot's rule (dsv41_slot_route_expected).
struct Dsv41RowRoute {
    std::vector<float> logits; // The partials' sum times x's scale, for the comparison only.
    std::vector<float> score;
    std::vector<float> biased;
    TtDsv41Route route;
};

Dsv41RowRoute dsv41_row_route(const Dsv41RowWeights &w, const float *xw, const Dsv41RowSquares &squares) {
    constexpr uint32_t experts = TT_DSV41_ROUTER_EXPERTS;
    constexpr uint32_t places = TT_DSV41_BLOCK_CHIPS;
    const std::vector<uint16_t> values = dsv41_row_held(xw);
    Dsv41RowRoute out{std::vector<float>(TT_DSV41_EXPERTS),
                      std::vector<float>(TT_DSV41_EXPERTS),
                      std::vector<float>(TT_DSV41_EXPERTS),
                      {}};
    for (uint32_t scorer = 0; scorer < places; ++scorer) {
        std::array<float, places * experts> partials;
        std::array<double, experts> sum{};
        for (uint32_t at = 0; at < places * experts; ++at) {
            const uint32_t place = at / experts;
            const uint32_t e = at % experts;
            if (e == 0) {
                const auto bits = dsv41_router_row_expected(w.router[scorer * places + place].data(),
                                                            values.data() + place * TT_DSV41_SLICE);
                std::memcpy(&partials[place * experts], bits.data(), sizeof(bits));
            }
            sum[e] += double(partials[at]);
        }
        dsv41_row_scores_expected(partials.data(), squares.place.data(), w.bias.data() + scorer * experts,
                                  out.score.data() + scorer * experts, out.biased.data() + scorer * experts);
        for (uint32_t e = 0; e < experts; ++e) {
            out.logits[scorer * experts + e] = float(sum[e] * double(squares.scale));
        }
    }
    out.route = dsv41_slot_route_expected(out.score.data(), out.biased.data(), w.layer);
    return out;
}

// The weights with each site's dots on the FPU, on hc_fn's leading `planes` planes, a row's sum of squares in the
// order `squares`.
Dsv41RowWeights dsv41_row_fpu_dots(Dsv41RowWeights w, uint32_t planes, Dsv41HcSquares squares) {
    w.hc_squares = squares;
    for (uint32_t i = 0; i < row_sites * TT_DSV41_BLOCK_CHIPS; ++i) {
        const uint32_t site = i / TT_DSV41_BLOCK_CHIPS;
        w.hc_blocks[site].push_back(dsv41_hc_slot_plane_blocks(w.hc_slots[site][i % TT_DSV41_BLOCK_CHIPS], planes));
    }
    return w;
}

// What a row leaves from its layer's input to its route.
struct Dsv41RowOut {
    std::vector<float> attn_xn;   // The attention's input as a consumer scales it: x w times x's norm scale.
    std::vector<uint16_t> attn_x; // The same x w as the q_a/kv jobs hold it (dsv41_row_held), and its norm scale.
    float attn_scale;
    Dsv41HcPartials attn_sums; // The attention site's 24 dots and sum of squares, its 8 places' summed.
    TtDsv41MhcMix attn_mix;
    std::vector<float> streams; // After the attention site's expand.
    std::vector<float> ffn_xn;
    std::vector<uint16_t> ffn_x; // The FFN's x w as the experts hold it (dsv41_row_held), and its norm scale.
    float ffn_scale;
    Dsv41HcPartials ffn_sums;
    TtDsv41MhcMix ffn_mix;
    Dsv41RowRoute route;
};

// Site `site`'s 25 sums of the streams in the weights' form of the dots (Dsv41RowWeights hc_blocks).
Dsv41HcPartials dsv41_row_sums(const Dsv41RowWeights &w, uint32_t site, const float *streams) {
    const auto partials = [&](const uint16_t *h, uint32_t place) {
        return w.hc_blocks[site].empty()
                   ? dsv41_hc_row_dots_expected(h, w.hc_slots[site][place])
                   : dsv41_hc_fpu_row_dots_expected(h, w.hc_blocks[site][place], w.hc_slots[site][place], w.hc_squares);
    };
    return dsv41_site_sums_expected(streams, partials);
}

std::vector<float> dsv41_row_scaled(const std::vector<float> &xw, float scale) {
    std::vector<float> xn(xw.size());
    std::transform(xw.begin(), xw.end(), xn.begin(), [&](float v) { return v * scale; });
    return xn;
}

// A row from its layer's input to its attention: `streams` ([stream][TT_DSV41_DIM], BF16 values) collapsed by the
// mix the layer before left (`pre`), and the attention site's mix.
Dsv41RowOut dsv41_row_to_attention(const Dsv41RowWeights &w, const float *streams, const float *pre) {
    Dsv41RowOut out;
    std::vector<float> xw(TT_DSV41_DIM);
    std::vector<float> xsq(row_chunks);
    const std::vector<float> none(TT_DSV41_DIM);
    out.streams.assign(streams, streams + row_stream_values);
    dsv41_site_expected(w.norm[row_attn].data(), dsv41_row_collapse_mix(pre), out.streams.data(), none.data(),
                        xw.data(), xsq.data());
    if (!std::equal(out.streams.begin(), out.streams.end(), streams)) {
        throw std::runtime_error("dsv41 row: the collapse alone changed the streams (are they BF16 values?)");
    }
    out.attn_scale = dsv41_row_squares(xsq.data()).scale;
    out.attn_xn = dsv41_row_scaled(xw, out.attn_scale);
    out.attn_x = dsv41_row_held(xw.data());
    out.attn_sums = dsv41_row_sums(w, row_attn, streams);
    out.attn_mix = dsv41_sums_mix_expected(out.attn_sums, w.params[row_attn]);
    return out;
}

// The row from its attention's output `y` to its route: the attention site's expand of it and the FFN's collapse, the
// FFN site's mix, the router.
void dsv41_row_from_attention(const Dsv41RowWeights &w, const float *y, Dsv41RowOut &out) {
    std::vector<float> xw(TT_DSV41_DIM);
    std::vector<float> xsq(row_chunks);
    dsv41_site_expected(w.norm[row_ffn].data(), out.attn_mix, out.streams.data(), y, xw.data(), xsq.data());
    const Dsv41RowSquares squares = dsv41_row_squares(xsq.data());
    out.ffn_xn = dsv41_row_scaled(xw, squares.scale);
    out.ffn_x = dsv41_row_held(xw.data());
    out.ffn_scale = squares.scale;
    out.ffn_sums = dsv41_row_sums(w, row_ffn, out.streams.data());
    out.ffn_mix = dsv41_sums_mix_expected(out.ffn_sums, w.params[row_ffn]);
    out.route = dsv41_row_route(w, xw.data(), squares);
}

// A row from its layer's input to its route, around its attention's output `y`: the attention itself is not run here.
Dsv41RowOut dsv41_row_to_route(const Dsv41RowWeights &w, const float *streams, const float *pre, const float *y) {
    Dsv41RowOut out = dsv41_row_to_attention(w, streams, pre);
    dsv41_row_from_attention(w, y, out);
    return out;
}

// The attention half's boundaries, in the reference's layouts and scale.
enum Dsv41RowAttnLine : uint32_t {
    attn_q_a,
    attn_kv,
    attn_entry,
    attn_compress_kv,
    attn_compress_score,
    attn_compress_latent,
    attn_index_key,
    attn_index_w,
    attn_q,
    attn_index_q,
    attn_wo_a,
    attn_y,
    attn_lines,
};
constexpr const char *row_attn_names[attn_lines] = {"q_norm's output",
                                                    "kv (x's scale applied)",
                                                    "window entry's K",
                                                    "compressor kv columns",
                                                    "compressor gate columns",
                                                    "compressor's entries",
                                                    "compressor's index keys",
                                                    "index weights",
                                                    "q",
                                                    "index q",
                                                    "wo_a (reference's o)",
                                                    "attention's y (reference's o)"};
constexpr uint32_t row_attn_values[attn_lines] = {
    TT_DSV41_Q_LORA,
    TT_DSV41_HEAD_DIM,
    TT_DSV41_HEAD_DIM,
    TT_DSV41_HEAD_DIM,
    TT_DSV41_HEAD_DIM,
    TT_DSV41_HEAD_DIM,
    TT_DSV41_INDEX_DIM,
    TT_DSV41_INDEX_HEADS,
    TT_DSV41_HEADS *TT_DSV41_HEAD_DIM,
    TT_DSV41_INDEX_HEADS *TT_DSV41_INDEX_DIM,
    TT_DSV41_BLOCK_CHIPS *TT_DSV41_O_RANK,
    TT_DSV41_DIM,
};
using Dsv41RowHalf = std::array<std::vector<float>, attn_lines>; // Each [row][row_attn_values].
// The reference's rows at the same boundaries; none where the layer has no such step.
using Dsv41RowHalfWant = std::array<std::vector<float>, attn_lines>;
using Dsv41RowHalfReport = std::array<QuantError, attn_lines>;

constexpr uint32_t row_rope_values = 2u * dsv41_rope_pairs;
constexpr uint32_t row_o_values = TT_DSV41_BLOCK_CHIPS * TT_DSV41_GROUP_HEADS * TT_DSV41_HEAD_DIM;

// What the attention half of `rows` rows from position `first` is fed: each row's own x, its position's RoPE row,
// and the reference's rows past the steps whose device arithmetic is not built (dsv41_row_stops).
struct Dsv41RowHalfIn {
    size_t rows;
    uint64_t first;
    std::vector<uint16_t> x;  // [row][TT_DSV41_DIM], dsv41_row_held's
    std::vector<float> scale; // [row], x's norm scale
    std::vector<float> rope;  // [row][pair][cosine, sine], dsv41_rope.h's
    std::vector<float> o;     // [row][group][head][TT_DSV41_HEAD_DIM]: the reference's o into wo_a
};

// A layer's job sections from its rows (dsv41_job_sections).
Dsv41Sections dsv41_row_sections(const Dsv41LayerRows &rows) {
    return [rows](uint32_t place, uint32_t role, uint32_t job) { return dsv41_job_sections(rows, place, role, job); };
}

// The release's matrix of an expert's gate, up and down.
constexpr const char *row_matrices[] = {"w1", "w3", "w2"};
static_assert(dsv41_gate == 0 && dsv41_up == 1 && dsv41_down == 2);

// A layer's routed experts' strips by chip: chip `chip`'s expert e is the model's chip TT_DSV41_CHIP_EXPERTS + e, a
// drafter stage's its chip dsv41_layer_chip_experts + e.
using Dsv41ChipStrips = std::function<Dsv41StripSource(uint32_t chip)>;

// From the layer's rows.
Dsv41ChipStrips dsv41_release_strips(const Dsv41LayerRows &rows) {
    return [rows](uint32_t chip) {
        return [rows, chip](uint32_t e, Dsv41Matrix m, uint32_t s) {
            return dsv41_expert_strip(rows, chip * TT_DSV41_CHIP_EXPERTS + e, row_matrices[m], s);
        };
    };
}

// A layer's strips and job sections from its share files under `directory` (dsv41_write_shares').
Dsv41ChipStrips dsv41_share_strips(const std::string &directory, uint32_t layer) {
    return [directory, layer](uint32_t chip) {
        return [directory, layer, chip](uint32_t e, Dsv41Matrix m, uint32_t s) {
            return dsv41_read_share(
                dsv41_experts_path(directory, layer, chip),
                dsv41_strips_record(layer, chip * dsv41_layer_chip_experts(layer) + e, row_matrices[m]), s);
        };
    };
}

Dsv41Sections dsv41_share_sections(const std::string &directory, uint32_t layer) {
    return [directory, layer](uint32_t place, uint32_t role, uint32_t job) {
        return dsv41_read_share(dsv41_sections_path(directory, layer, place),
                                dsv41_sections_record(layer, place, role, job), 0);
    };
}

// The compressors' set under the shares (dsv41-load --compress): a file a layer that ships a compressor, its wk a
// part a strip and its norms (compressor.norm, then indexer.k_norm), as a row of the DRAM's holds them.
std::string dsv41_compress_directory(const std::string &shares) {
    return shares + "/compress";
}

std::string dsv41_compress_name(uint32_t layer) {
    return "layer" + std::to_string(layer) + ".compress.ttq";
}

std::string dsv41_compress_record(uint32_t layer, const char *table) {
    return "layers." + std::to_string(layer) + ".compress." + table;
}

constexpr uint32_t dsv41_compress_wk_parts = TT_DSV41_INDEX_DIM / TT_MVMUL_TILE_DIM;

// Layer `layer`'s compressor's wk and norms from the set's file.
Dsv41CompressWeights dsv41_share_compress(const std::string &shares, uint32_t layer) {
    const std::string path = dsv41_compress_directory(shares) + "/" + dsv41_compress_name(layer);
    const std::vector<uint8_t> wk =
        dsv41_read_parts(path, dsv41_compress_record(layer, "wk"), 0, dsv41_compress_wk_parts);
    const std::vector<uint8_t> norms = dsv41_read_parts(path, dsv41_compress_record(layer, "norms"), 0, 1);
    if (wk.size() != dsv41_dram_compress_wk_bytes || norms.size() != TT_DSV41_COMPRESS_WEIGHTS_BYTES) {
        throw std::runtime_error("dsv41 row: " + path + " does not hold a compressor's wk and norms");
    }
    Dsv41CompressWeights w{std::vector<float>(TT_DSV41_HEAD_DIM), std::vector<float>(TT_DSV41_INDEX_DIM),
                           std::vector<uint16_t>(wk.size() / 2u)};
    std::memcpy(w.norm.data(), norms.data(), w.norm.size() * 4u);
    std::memcpy(w.knorm.data(), &norms[w.norm.size() * 4u], w.knorm.size() * 4u);
    std::memcpy(w.wk.data(), wk.data(), wk.size());
    return w;
}

// Expert `expert`'s strips alone on its chip of `chip_experts` experts (dsv41_layer_chip_experts of its layer slot),
// the chip's other experts' empty.
Dsv41Strips dsv41_expert_strips(const Dsv41ChipStrips &chips, uint32_t expert, uint32_t chip_experts) {
    const Dsv41StripSource chip = chips(expert / chip_experts);
    return dsv41_strips([&](uint32_t e, Dsv41Matrix m, uint32_t s) {
        return e == expert % chip_experts ? chip(e, m, s) : std::vector<uint8_t>{};
    });
}

std::vector<float> dsv41_row_from_bf16(const std::vector<uint16_t> &bits) {
    std::vector<float> values(bits.size());
    std::transform(bits.begin(), bits.end(), values.begin(), bf16_to_fp32);
    return values;
}

// `values` ([row][per row]) with each row's times its `scale`.
std::vector<float> dsv41_row_rescaled(std::vector<float> values, const std::vector<float> &scale) {
    const size_t row = values.size() / scale.size();
    for (size_t at = 0; at < values.size(); ++at) {
        values[at] *= scale[at / row];
    }
    return values;
}

// `values` ([row][per row]) with each row's times its `scale` on the SFPU, as a ratio-2 compress job takes its rows.
std::vector<float> dsv41_row_weighed(const std::vector<float> &values, const std::vector<float> &scale) {
    const size_t row = values.size() / scale.size();
    std::vector<float> out;
    for (size_t r = 0; r < scale.size(); ++r) {
        const auto first = values.begin() + long(r * row);
        const std::vector<float> weighed =
            dsv41_compress_weigh_expected(std::vector<float>(first, first + long(row)), scale[r]);
        out.insert(out.end(), weighed.begin(), weighed.end());
    }
    return out;
}

// The compressor's entries before RoPE (its latents, [entry][TT_DSV41_HEAD_DIM]) from the rows' compressor columns
// `compress` (dsv41_qkv_expected's), as a compress job makes them: at ratio 1 each row's kv under the entry's norm;
// at ratio 2 each pair's from an even position, a row's kv and gate times its x's scale, pooled, under the norm. A
// pair whose first row is before the rows is left out: its state is another step's. BF16.
std::vector<uint16_t> dsv41_row_latents(const Dsv41RowHalfIn &in, const Dsv41RowWeights &w,
                                        const std::vector<uint16_t> &compress) {
    constexpr uint32_t row_values = TT_DSV41_BLOCK_CHIPS * TT_DSV41_COMPRESS_JOBS * TT_DSV41_KV_CHUNKS * 16u;
    const bool pairs = w.compress_ratio == 2u;
    const std::vector<float> rope(TT_DSV41_COMPRESS_ROPE_BYTES / 4u);
    // Row r's kv (job 0) or gate (job 1) as its compress job holds it in Dst.
    const auto block = [&](size_t r, uint32_t job) {
        std::vector<uint8_t> blocks(TT_DSV41_COMPRESS_ROW_BYTES);
        dsv41_compress_row_blocks(&compress[r * row_values], blocks.data());
        std::vector<float> v = dsv41_bfp8_block_floats(&blocks[job * TT_DSV41_WINDOW_ENTRY_BYTES]);
        return pairs ? dsv41_compress_weigh_expected(std::move(v), in.scale[r]) : v;
    };
    std::vector<uint16_t> latents;
    for (size_t r = 0; w.compress_ratio != 0u && r < in.rows; ++r) {
        if (pairs && (r == 0 || (in.first + r) % 2u == 0u)) {
            continue;
        }
        const std::vector<float> v =
            pairs ? dsv41_compress_pool_expected(block(r - 1, 0u).data(), block(r - 1, 1u).data(), block(r, 0u),
                                                 block(r, 1u))
                  : block(r, 0u);
        const std::vector<uint16_t> latent = dsv41_compress_entry_expected(v, w.compress.norm, rope.data()).latent;
        latents.insert(latents.end(), latent.begin(), latent.end());
    }
    return latents;
}

// The entries' index keys before RoPE ([entry][TT_DSV41_INDEX_DIM]) from their `latents` (dsv41_row_latents), as a
// compress job makes them: wk against the latent, under k_norm.
std::vector<float> dsv41_row_index_keys(const Dsv41CompressWeights &w, const std::vector<uint16_t> &latents) {
    const std::vector<float> rope(TT_DSV41_COMPRESS_ROPE_BYTES / 4u);
    std::vector<float> keys;
    for (size_t at = 0; at < latents.size(); at += TT_DSV41_HEAD_DIM) {
        const std::vector<uint16_t> latent(latents.begin() + long(at), latents.begin() + long(at + TT_DSV41_HEAD_DIM));
        const std::vector<float> key = dsv41_row_from_bf16(
            dsv41_compress_entry_expected(dsv41_index_key_raw(w.wk, latent), w.knorm, rope.data()).latent);
        keys.insert(keys.end(), key.begin(), key.end());
    }
    return keys;
}

// A window entry's K (its chunks' exponents, then their datums) as values.
void dsv41_row_entry_values(const std::vector<uint8_t> &entry, float *values) {
    for (uint32_t i = 0; i < TT_DSV41_HEAD_DIM; ++i) {
        values[i] = bf16_to_fp32(dsv41_bfp8_value(entry[i / 16u], entry[TT_DSV41_ATTN_CHUNKS + i]));
    }
}

// Each row's window entry from its kv: its K as the window holds it.
std::vector<float> dsv41_row_entries(const Dsv41RowHalfIn &in, const std::vector<uint16_t> &kv, const float *kv_norm) {
    std::vector<float> entries(in.rows * TT_DSV41_HEAD_DIM);
    for (size_t r = 0; r < in.rows; ++r) {
        const std::vector<float> rope(in.rope.begin() + long(r * row_rope_values),
                                      in.rope.begin() + long((r + 1) * row_rope_values));
        dsv41_row_entry_values(
            dsv41_window_entry_expected(&kv[r * TT_DSV41_HEAD_DIM], kv_norm, dsv41_merge_rope_rows(rope).data()),
            &entries[r * TT_DSV41_HEAD_DIM]);
    }
    return entries;
}

// Each row's index q from its pieces' groups ([row][place][dim chunk][head of the place][9], BFP4) as
// [row][head][TT_DSV41_INDEX_DIM].
std::vector<float> dsv41_row_index_q(const std::vector<uint8_t> &groups, size_t rows) {
    constexpr uint32_t jobs = TT_DSV41_INDEX_Q_JOBS;
    constexpr uint32_t heads = TT_DSV41_INDEX_CHIP_HEADS;
    constexpr uint32_t row_groups = TT_DSV41_BLOCK_CHIPS * jobs * heads;
    static_assert(jobs * 16u == TT_DSV41_INDEX_DIM && heads == TT_DSV41_SHARED_TILES);
    std::vector<float> q(rows * TT_DSV41_INDEX_HEADS * TT_DSV41_INDEX_DIM);
    for (size_t g = 0; g < rows * row_groups; ++g) {
        const size_t place = g % row_groups / (jobs * heads);
        const size_t job = g / heads % jobs;
        const size_t head = g / row_groups * TT_DSV41_INDEX_HEADS + place * heads + g % heads;
        unpack_bfp_section(&groups[g * 9u + 1u], groups[g * 9u], bfp4_magnitude_bits,
                           &q[head * TT_DSV41_INDEX_DIM + job * 16u]);
    }
    return q;
}

// The reference's o ([row][group][head][dim]) as wo_a's jobs take it: each group's K in dsv41_job_column's order.
std::vector<uint16_t> dsv41_row_o(const std::vector<float> &o) {
    constexpr uint32_t group = TT_DSV41_WO_A_K_TILES * 16u;
    std::vector<uint16_t> x(o.size());
    for (size_t at = 0; at < x.size(); ++at) {
        const size_t k = at % group;
        const uint64_t column = dsv41_job_column(TT_DSV41_SHARED_WO_A, uint32_t(k / 16u)) + k % 16u;
        x[at] = fp32_to_bf16(o[at - k + column]);
    }
    return x;
}

// The attention half's jobs before its core on `in`'s rows, as the core, the compressor and the scan take them.
struct Dsv41RowQkv {
    std::vector<uint16_t> q_a;      // [row][TT_DSV41_Q_LORA], under q_norm's weight
    std::vector<uint16_t> kv;       // [row][TT_DSV41_HEAD_DIM]
    std::vector<uint16_t> compress; // [row][place][compressor job][TT_DSV41_KV_CHUNKS * 16]
    std::vector<float> squares;     // [row][place][q_a job], q_a's before the weight
    std::vector<float> q_scale;     // [row], q_norm's scale
    std::vector<uint32_t> index_w;  // [row][TT_DSV41_INDEX_HEADS], FP32 bits, the indexer's 1 / 64 in them
    std::vector<uint16_t> q;        // [row][place][TT_DSV41_Q_B_JOBS][TT_DSV41_SHARED_TILES * 16]
    std::vector<uint8_t> index_q;   // dsv41_index_q_expected's groups
};

Dsv41RowQkv dsv41_row_qkv(const Dsv41Sections &sections, const Dsv41RowWeights &w, const Dsv41RowHalfIn &in) {
    constexpr uint32_t places = TT_DSV41_BLOCK_CHIPS;
    constexpr uint32_t columns = TT_DSV41_SHARED_TILES * 16u;
    constexpr uint32_t kv_values = TT_DSV41_KV_CHUNKS * 16u;
    const size_t n = in.rows;
    Dsv41RowQkv a{std::vector<uint16_t>(n * TT_DSV41_Q_LORA),
                  std::vector<uint16_t>(n * TT_DSV41_HEAD_DIM),
                  std::vector<uint16_t>(n * places * TT_DSV41_COMPRESS_JOBS * kv_values),
                  std::vector<float>(n * places * TT_DSV41_QKV_Q_A_JOBS),
                  std::vector<float>(n),
                  std::vector<uint32_t>(n * TT_DSV41_INDEX_HEADS),
                  std::vector<uint16_t>(n * places * TT_DSV41_Q_B_JOBS * columns),
                  {}};
    dsv41_qkv_expected(sections, w.q_norm.data(), n, in.x.data(), a.q_a.data(), a.kv.data(), a.squares.data(),
                       a.index_w.data(), a.compress.data());
    for (size_t r = 0; r < n; ++r) {
        a.q_scale[r] = dsv41_q_norm_scale_expected(&a.squares[r * places * TT_DSV41_QKV_Q_A_JOBS]);
    }
    dsv41_q_b_expected(sections, n, a.q_a.data(), in.rope.data(), a.q.data());
    a.index_q = dsv41_index_q_expected(sections, n, a.q_a.data(), in.rope.data());
    return a;
}

// wo_a and wo_b of `n` rows' o as wo_a's jobs take it (`x`, dsv41_row_o's order), into the half's lines.
void dsv41_row_wo(const Dsv41Sections &sections, size_t n, const std::vector<uint16_t> &x, Dsv41RowHalf &out) {
    std::vector<uint16_t> wo_a(n * TT_DSV41_BLOCK_CHIPS * TT_DSV41_WO_A_JOBS * TT_DSV41_SHARED_TILES * 16u);
    std::vector<uint32_t> words(n * TT_DSV41_WO_B_CHAINS * TT_DSV41_DIM);
    dsv41_wo_a_expected(sections, n, x.data(), wo_a.data());
    out[attn_wo_a] = dsv41_row_from_bf16(wo_a);
    out[attn_y].resize(n * TT_DSV41_DIM);
    dsv41_wo_b_expected(sections, n, wo_a.data(), words.data(), out[attn_y].data());
}

// The attention half's lines before its core from its jobs' outputs `a` (dsv41_row_qkv's) and the layer's norms'
// weights `w`: q_a under q_norm's weight, kv, the compressor's columns (each row's times its x's scale on the SFPU,
// as a ratio-2 compress job takes them) and entries (dsv41_row_latents) and the index weights from each row's x; its
// window entry from that kv; q and the index q from that q_a, each times q_norm's scale as the units' score scale
// carries it.
Dsv41RowHalf dsv41_row_half(const Dsv41RowQkv &a, const Dsv41RowWeights &w, const Dsv41RowHalfIn &in) {
    constexpr uint32_t kv_values = TT_DSV41_KV_CHUNKS * 16u;
    Dsv41RowHalf out;
    out[attn_q_a] = dsv41_row_rescaled(dsv41_row_from_bf16(a.q_a), a.q_scale);
    out[attn_kv] = dsv41_row_rescaled(dsv41_row_from_bf16(a.kv), in.scale);
    out[attn_entry] = dsv41_row_entries(in, a.kv, w.kv_norm.data());
    // A place's compressor jobs: its kv columns, then its gate's.
    std::vector<uint16_t> pooled[TT_DSV41_COMPRESS_JOBS];
    for (size_t at = 0; at < a.compress.size(); ++at) {
        pooled[at / kv_values % TT_DSV41_COMPRESS_JOBS].push_back(a.compress[at]);
    }
    out[attn_compress_kv] = dsv41_row_weighed(dsv41_row_from_bf16(pooled[0]), in.scale);
    out[attn_compress_score] = dsv41_row_weighed(dsv41_row_from_bf16(pooled[1]), in.scale);
    const std::vector<uint16_t> latents = dsv41_row_latents(in, w, a.compress);
    out[attn_compress_latent] = dsv41_row_from_bf16(latents);
    out[attn_index_key] = dsv41_row_index_keys(w.compress, latents);
    // The job's weights carry the indexer's 1 / 64; the reference's record is weights_proj's output before it.
    std::vector<float> weights(a.index_w.size());
    std::transform(a.index_w.begin(), a.index_w.end(), weights.begin(),
                   [](uint32_t bits) { return std::bit_cast<float>(bits) * 64.0f; });
    out[attn_index_w] = dsv41_row_rescaled(weights, in.scale);
    out[attn_q] = dsv41_row_rescaled(dsv41_row_from_bf16(a.q), a.q_scale);
    out[attn_index_q] = dsv41_row_rescaled(dsv41_row_index_q(a.index_q, in.rows), a.q_scale);
    return out;
}

// The attention half of `in`'s rows with `sections`' weights and the layer's norms' weights `w`: its lines before
// the core (dsv41_row_half), then wo_a and wo_b from the reference's o.
Dsv41RowHalf dsv41_row_attention(const Dsv41Sections &sections, const Dsv41RowWeights &w, const Dsv41RowHalfIn &in) {
    Dsv41RowHalf out = dsv41_row_half(dsv41_row_qkv(sections, w, in), w, in);
    dsv41_row_wo(sections, in.rows, dsv41_row_o(in.o), out);
    return out;
}

void dsv41_row_attn_compare(const Dsv41RowHalf &got, const Dsv41RowHalfWant &want, Dsv41RowHalfReport &report) {
    for (uint32_t line = 0; line < attn_lines; ++line) {
        if (want[line].empty()) {
            continue;
        }
        if (want[line].size() != got[line].size()) {
            throw std::runtime_error(std::string("dsv41 row: the reference's ") + row_attn_names[line] +
                                     " is not the device's size");
        }
        report[line].add(want[line].data(), got[line].data(), got[line].size());
    }
}

void dsv41_row_attn_print(const Dsv41RowHalfReport &report) {
    for (uint32_t line = 0; line < attn_lines; ++line) {
        if (report[line].reference2 == 0.0) {
            std::printf("%-30s %12s %12s\n", row_attn_names[line], "-", "-");
            continue;
        }
        std::printf("%-30s %12.4f %12.3g\n", row_attn_names[line], 100.0 * report[line].relative_rms(),
                    report[line].max_abs);
    }
}

// Where the row function goes on from the reference's row: the device arithmetic that is not built, each with its
// own line.
void dsv41_row_stops() {
    const char *stops[] = {
        "the attention's core on a row's own window, entries and selections: wo_a "
        "starts from the reference's o",
    };
    for (const char *stop : stops) {
        std::printf("stop: %s\n", stop);
    }
}

// The reference's values of a row at the same boundaries.
struct Dsv41RowWant {
    const float *attn_xn;
    const float *attn_mix; // pre, post, comb[i][j]
    const float *streams;
    const float *ffn_xn;
    const float *ffn_mix;
    const float *logits;
    const float *keys; // Scores plus bias.
    const uint32_t *experts;
    const float *weights;
};

// The device's rows against the reference's, a boundary a line.
struct Dsv41RowReport {
    QuantError attn_xn, attn_mix, streams, ffn_xn, ffn_mix, logits, keys;
    double weight_error = 0.0; // The largest difference of a routing weight, over the experts both chose.
    uint32_t rows = 0;
    uint32_t same_route = 0;  // Rows whose 6 experts are the reference's.
    uint32_t exact_route = 0; // Rows whose 6 experts are the exact top 6 of the device's own biased scores.
};

std::array<uint32_t, TT_DSV41_TOP_K> dsv41_row_top(const float *keys) {
    std::array<uint32_t, TT_DSV41_EXPERTS> order;
    std::iota(order.begin(), order.end(), 0u);
    std::partial_sort(order.begin(), order.begin() + TT_DSV41_TOP_K, order.end(),
                      [&](uint32_t a, uint32_t b) { return keys[a] != keys[b] ? keys[a] > keys[b] : a < b; });
    std::array<uint32_t, TT_DSV41_TOP_K> top;
    std::copy_n(order.begin(), TT_DSV41_TOP_K, top.begin());
    std::sort(top.begin(), top.end());
    return top;
}

void dsv41_row_compare(const Dsv41RowOut &got, const Dsv41RowWant &want, Dsv41RowReport &report) {
    float mix[row_mix_values];
    report.attn_xn.add(want.attn_xn, got.attn_xn.data(), TT_DSV41_DIM);
    std::memcpy(mix, &got.attn_mix, sizeof(mix));
    report.attn_mix.add(want.attn_mix, mix, row_mix_values);
    report.streams.add(want.streams, got.streams.data(), row_stream_values);
    report.ffn_xn.add(want.ffn_xn, got.ffn_xn.data(), TT_DSV41_DIM);
    std::memcpy(mix, &got.ffn_mix, sizeof(mix));
    report.ffn_mix.add(want.ffn_mix, mix, row_mix_values);
    report.logits.add(want.logits, got.route.logits.data(), TT_DSV41_EXPERTS);
    report.keys.add(want.keys, got.route.biased.data(), TT_DSV41_EXPERTS);

    std::array<uint32_t, TT_DSV41_TOP_K> ours;
    std::array<uint32_t, TT_DSV41_TOP_K> theirs;
    std::copy_n(got.route.route.expert, TT_DSV41_TOP_K, ours.begin());
    std::copy_n(want.experts, TT_DSV41_TOP_K, theirs.begin());
    for (uint32_t at = 0; at < TT_DSV41_TOP_K * TT_DSV41_TOP_K; ++at) {
        const uint32_t k = at / TT_DSV41_TOP_K;
        const uint32_t j = at % TT_DSV41_TOP_K;
        if (ours[k] == theirs[j]) {
            report.weight_error =
                std::max(report.weight_error, std::fabs(double(got.route.route.weight[k]) - double(want.weights[j])));
        }
    }
    std::sort(ours.begin(), ours.end());
    std::sort(theirs.begin(), theirs.end());
    ++report.rows;
    report.same_route += ours == theirs;
    report.exact_route += ours == dsv41_row_top(got.route.biased.data());
}

void dsv41_row_print(const Dsv41RowReport &report) {
    const std::pair<const char *, const QuantError *> lines[] = {
        {"attention's input, normed", &report.attn_xn},
        {"attention site's mix", &report.attn_mix},
        {"streams after the attention", &report.streams},
        {"FFN's input, normed", &report.ffn_xn},
        {"FFN site's mix", &report.ffn_mix},
        {"router logits", &report.logits},
        {"router keys (score + bias)", &report.keys},
    };
    std::printf("%-30s %12s %12s\n", "boundary", "rel RMS %", "max abs");
    for (const auto &[name, error] : lines) {
        std::printf("%-30s %12.4f %12.3g\n", name, 100.0 * error->relative_rms(), error->max_abs);
    }
    std::printf("route: %u of %u rows choose the reference's 6 experts, %u the exact top 6 of the device's own "
                "biased scores; routing weights within %.3g\n",
                report.same_route, report.rows, report.exact_route, report.weight_error);
}

// `name`'s bytes, its dtype and shape checked.
std::vector<uint8_t> dsv41_row_read(const SafetensorsSet &set, const std::string &name, uint32_t dtype,
                                    std::initializer_list<uint64_t> shape) {
    const SafetensorsTensor &tensor = set.require(name, dtype, {shape.begin(), shape.size()});
    std::vector<uint8_t> bytes(tensor.bytes);
    set.read(tensor, 0, bytes.size(), bytes.data());
    return bytes;
}

template<typename T> std::vector<T> dsv41_row_as(const std::vector<uint8_t> &bytes) {
    std::vector<T> values(bytes.size() / sizeof(T));
    std::memcpy(values.data(), bytes.data(), bytes.size());
    return values;
}

std::vector<float> dsv41_row_f32(const SafetensorsSet &set, const std::string &name,
                                 std::initializer_list<uint64_t> shape) {
    return dsv41_row_as<float>(dsv41_row_read(set, name, st_f32, shape));
}

std::vector<uint16_t> dsv41_row_bf16_bits(const SafetensorsSet &set, const std::string &name,
                                          std::initializer_list<uint64_t> shape) {
    return dsv41_row_as<uint16_t>(dsv41_row_read(set, name, st_bf16, shape));
}

std::vector<float> dsv41_row_bf16(const SafetensorsSet &set, const std::string &name,
                                  std::initializer_list<uint64_t> shape) {
    const std::vector<uint16_t> bits = dsv41_row_bf16_bits(set, name, shape);
    std::vector<float> values(bits.size());
    std::transform(bits.begin(), bits.end(), values.begin(), bf16_to_fp32);
    return values;
}

// A record of the reference's dump as F32 values, BF16 or F32 as the reference left it.
std::vector<float> dsv41_row_record(const SafetensorsSet &dump, const std::string &name,
                                    std::initializer_list<uint64_t> shape) {
    const SafetensorsTensor *tensor = dump.find(name);
    return tensor && tensor->dtype == st_f32 ? dsv41_row_f32(dump, name, shape) : dsv41_row_bf16(dump, name, shape);
}

// The same, or nothing where the dump has no such record: a layer without that step.
std::vector<float> dsv41_row_optional(const SafetensorsSet &dump, const std::string &name,
                                      std::initializer_list<uint64_t> shape) {
    return dump.find(name) ? dsv41_row_record(dump, name, shape) : std::vector<float>{};
}

// A site's mixes of the dump's `n` rows as it records them (`site` the records' prefix): a row's pre, post and comb
// in turn.
std::vector<float> dsv41_row_mixes(const SafetensorsSet &dump, const std::string &site, uint64_t n) {
    constexpr uint64_t streams = TT_DSV41_MHC_STREAMS;
    const std::vector<float> pre = dsv41_row_f32(dump, site + ".mix.pre", {n, streams});
    const std::vector<float> post = dsv41_row_f32(dump, site + ".mix.post", {n, streams});
    const std::vector<float> comb = dsv41_row_f32(dump, site + ".mix.comb", {n, streams, streams});
    std::vector<float> mix;
    for (uint64_t r = 0; r < n; ++r) {
        mix.insert(mix.end(), pre.begin() + long(r * streams), pre.begin() + long((r + 1) * streams));
        mix.insert(mix.end(), post.begin() + long(r * streams), post.begin() + long((r + 1) * streams));
        mix.insert(mix.end(), comb.begin() + long(r * streams * streams),
                   comb.begin() + long((r + 1) * streams * streams));
    }
    return mix;
}

// The window entries of the dump's `n` rows from position `first`: a prefill records its rows' own, a decode step
// its user's ring, the row's entry at its position's slot.
std::vector<float> dsv41_row_window(const SafetensorsSet &dump, const std::string &name, uint64_t n, uint64_t first) {
    const SafetensorsTensor *tensor = dump.find(name);
    if (!tensor || tensor->rank != 2 || (tensor->shape[0] != n && n != 1)) {
        throw std::runtime_error(std::string(dump.find(name) ? "unsupported" : "missing") + " window record " + name);
    }
    const uint64_t slots = tensor->shape[0];
    const std::vector<float> all = dsv41_row_bf16(dump, name, {slots, TT_DSV41_HEAD_DIM});
    if (slots == n) {
        return all;
    }
    const auto entry = all.begin() + long(first % slots * TT_DSV41_HEAD_DIM);
    return std::vector<float>(entry, entry + TT_DSV41_HEAD_DIM);
}

// The FFN's experts on each row's own x (`x`, [row][TT_DSV41_DIM], dsv41_row_held's) under its norm scale (`scale`),
// on the reference's route: each routed expert's hidden and output through the expert jobs' proxy on the release's
// strips, times the reference's routing weight as its records hold them, and the shared expert's through its jobs'.
struct Dsv41RowExperts {
    QuantError hidden;
    QuantError out;
    QuantError shared_hidden;
    QuantError shared_y;
};

Dsv41RowExperts dsv41_row_experts_on(const Dsv41ChipStrips &chips, const Dsv41Sections &sections,
                                     const SafetensorsSet &dump, const std::string &l, uint64_t n,
                                     const std::vector<uint16_t> &x, const std::vector<float> &scale) {
    constexpr uint64_t dim = TT_DSV41_DIM;
    constexpr uint64_t inter = TT_DSV41_EXPERT_INTER;
    constexpr uint64_t top = TT_DSV41_TOP_K;
    const std::vector<int64_t> experts =
        dsv41_row_as<int64_t>(dsv41_row_read(dump, l + "ffn.route.experts", st_i64, {n, top}));
    const std::vector<float> weights = dsv41_row_f32(dump, l + "ffn.route.weights", {n, top});
    const std::vector<float> want_hidden = dsv41_row_bf16(dump, l + "ffn.expert_hidden", {n, top, inter});
    const std::vector<float> want_out = dsv41_row_bf16(dump, l + "ffn.expert_out", {n, top, dim});
    Dsv41RowExperts errors;
    for (uint64_t at = 0; at < n * top; ++at) {
        const uint32_t expert = uint32_t(experts[at]);
        const Dsv41Strips strips = dsv41_expert_strips(chips, expert, TT_DSV41_CHIP_EXPERTS);
        std::vector<uint16_t> hidden(inter);
        std::vector<uint16_t> out(dim);
        dsv41_token_expected(strips, expert % TT_DSV41_CHIP_EXPERTS, &x[at / top * dim], scale[at / top], hidden.data(),
                             out.data());
        const std::vector<float> weight(1, weights[at]);
        errors.hidden.add(&want_hidden[at * inter], dsv41_row_rescaled(dsv41_row_from_bf16(hidden), weight).data(),
                          inter);
        errors.out.add(&want_out[at * dim], dsv41_row_rescaled(dsv41_row_from_bf16(out), weight).data(), dim);
    }
    std::vector<uint16_t> y(n * dim);
    const std::vector<uint16_t> shared = dsv41_shared_expected(sections, n, x.data(), scale.data(), y.data());
    errors.shared_hidden.add(dsv41_row_bf16(dump, l + "ffn.shared.hidden", {n, inter}).data(),
                             dsv41_row_from_bf16(shared).data(), shared.size());
    errors.shared_y.add(dsv41_row_bf16(dump, l + "ffn.shared.y", {n, dim}).data(), dsv41_row_from_bf16(y).data(),
                        y.size());
    return errors;
}

void dsv41_row_experts_print(const Dsv41RowExperts &errors) {
    const std::pair<const char *, const QuantError *> lines[] = {
        {"routed hidden (ref.'s route)", &errors.hidden},
        {"routed output (ref.'s route)", &errors.out},
        {"shared hidden", &errors.shared_hidden},
        {"shared y", &errors.shared_y},
    };
    for (const auto &[name, error] : lines) {
        std::printf("%-30s %12.4f %12.3g\n", name, 100.0 * error->relative_rms(), error->max_abs);
    }
}

// Layer slot `layer`'s tensors: a backbone layer's, or a drafter stage's (dsv41_block_prefix).
Dsv41RowTensors dsv41_row_tensors(const SafetensorsSet &checkpoint, uint32_t layer) {
    const std::string prefix = dsv41_block_prefix(layer);
    const uint64_t experts = dsv41_layer_experts(layer);
    Dsv41RowTensors t;
    for (uint32_t site = 0; site < row_sites; ++site) {
        const std::string name = site == row_attn ? "attn" : "ffn";
        t.hc_fn[site] =
            dsv41_row_f32(checkpoint, prefix + "hc_" + name + "_fn", {TT_DSV41_MHC_DOTS, row_stream_values});
        t.hc_base[site] = dsv41_row_f32(checkpoint, prefix + "hc_" + name + "_base", {TT_DSV41_MHC_DOTS});
        t.hc_scale[site] = dsv41_row_f32(checkpoint, prefix + "hc_" + name + "_scale", {3});
        t.norm[site] = dsv41_row_bf16(checkpoint, prefix + name + "_norm.weight", {TT_DSV41_DIM});
    }
    t.kv_norm = dsv41_row_bf16(checkpoint, prefix + "attn.kv_norm.weight", {TT_DSV41_HEAD_DIM});
    t.q_norm = dsv41_row_bf16(checkpoint, prefix + "attn.q_norm.weight", {TT_DSV41_Q_LORA});
    if (checkpoint.find(prefix + "attn.compressor.wkv.weight")) {
        t.compress_norm = dsv41_row_record(checkpoint, prefix + "attn.compressor.norm.weight", {TT_DSV41_HEAD_DIM});
        t.compress_knorm = dsv41_row_record(checkpoint, prefix + "attn.indexer.k_norm.weight", {TT_DSV41_INDEX_DIM});
        t.wk =
            dsv41_row_bf16_bits(checkpoint, prefix + "attn.indexer.wk.weight", {TT_DSV41_INDEX_DIM, TT_DSV41_HEAD_DIM});
        t.compress_ratio = checkpoint.find(prefix + "attn.compressor.wgate.weight") ? 2u : 1u;
    }
    const Dsv41Gate shipped{dsv41_row_bf16_bits(checkpoint, prefix + "ffn.gate.weight", {experts, TT_DSV41_DIM}),
                            dsv41_row_f32(checkpoint, prefix + "ffn.gate.bias", {experts})};
    const Dsv41Gate gate = experts == TT_DSV41_EXPERTS ? shipped : dsv41_stage_gate(shipped);
    t.gate = gate.weight;
    t.bias = gate.bias;
    t.layer = layer;
    return t;
}

// A layer's router tiles and bias as a load of the share files holds them (tt_dsv41_load.cpp).
std::vector<std::vector<uint16_t>> dsv41_share_router(const std::string &shares, uint32_t layer);
std::vector<float> dsv41_share_router_bias(const std::string &shares, uint32_t layer);

// The reference's dump's rows of a layer from its input to its route: what the row function starts from (the
// streams, the mix the layer before left, the attention's output) and the reference's values at its boundaries.
struct Dsv41RowDump {
    uint64_t n;
    uint64_t first; // The rows are the tokens' last positions: a prefill's every one, a decode step's one.
    std::vector<float> in, pre, y;
    std::vector<float> attn_xn, attn_mix, out_streams, ffn_xn, ffn_mix, logits, keys, route_weights;
    std::vector<uint32_t> chosen;

    Dsv41RowWant want(uint64_t r) const {
        return {attn_xn.data() + r * TT_DSV41_DIM,          attn_mix.data() + r * row_mix_values,
                out_streams.data() + r * row_stream_values, ffn_xn.data() + r * TT_DSV41_DIM,
                ffn_mix.data() + r * row_mix_values,        logits.data() + r * TT_DSV41_EXPERTS,
                keys.data() + r * TT_DSV41_EXPERTS,         chosen.data() + r * TT_DSV41_TOP_K,
                route_weights.data() + r * TT_DSV41_TOP_K};
    }
};

Dsv41RowDump dsv41_row_dump(const SafetensorsSet &dump, const char *dump_path, uint32_t layer) {
    const std::string l = "L" + std::to_string(layer) + ".";
    const SafetensorsTensor *tokens = dump.find("tokens");
    const SafetensorsTensor *rows = dump.find(l + "in.streams");
    if (!tokens || tokens->rank != 1 || !rows || rows->rank != 3 || rows->shape[0] > tokens->shape[0]) {
        throw std::runtime_error(std::string(dump_path) + " has no tokens record or no rows of layer " +
                                 std::to_string(layer));
    }
    const uint64_t n = rows->shape[0];
    const uint64_t dim = TT_DSV41_DIM;
    const uint64_t streams = TT_DSV41_MHC_STREAMS;
    const uint64_t experts = TT_DSV41_EXPERTS;
    const uint64_t top = TT_DSV41_TOP_K;
    Dsv41RowDump d;
    d.n = n;
    d.first = tokens->shape[0] - n;
    d.in = dsv41_row_bf16(dump, l + "in.streams", {n, streams, dim});
    d.pre = dsv41_row_f32(dump, l + "in.pre", {n, streams});
    d.y = dsv41_row_bf16(dump, l + "attn.y", {n, dim});
    d.attn_xn = dsv41_row_bf16(dump, l + "attn.xn", {n, dim});
    d.attn_mix = dsv41_row_mixes(dump, l + "attn", n);
    d.out_streams = dsv41_row_bf16(dump, l + "attn.out.streams", {n, streams, dim});
    d.ffn_xn = dsv41_row_bf16(dump, l + "ffn.xn", {n, dim});
    d.ffn_mix = dsv41_row_mixes(dump, l + "ffn", n);
    d.logits = dsv41_row_f32(dump, l + "ffn.route.logits", {n, experts});
    d.keys = dsv41_row_f32(dump, l + "ffn.route.keys", {n, experts});
    d.route_weights = dsv41_row_f32(dump, l + "ffn.route.weights", {n, top});
    const std::vector<int64_t> route_experts =
        dsv41_row_as<int64_t>(dsv41_row_read(dump, l + "ffn.route.experts", st_i64, {n, top}));
    d.chosen.assign(route_experts.begin(), route_experts.end());
    return d;
}

// The reference's dump of `layer` (tools/dsv41_dump.py) through the row function, on `checkpoint`'s weights: its
// job sections and expert strips packed from the checkpoint, or with `shares` read from the share files there, its
// compressor's wk and norms, its router's bias and its router's tiles as the step's tiles read a load's
// (dsv41_share_router) among them.
void dsv41_row_check(const char *checkpoint_path, const char *dump_path, uint32_t layer, const char *shares) {
    const SafetensorsSet checkpoint(checkpoint_path);
    const SafetensorsSet dump(dump_path);
    Dsv41RowWeights weights = dsv41_row_weights(dsv41_row_tensors(checkpoint, layer));
    if (shares && weights.compress_ratio != 0u) {
        weights.compress = dsv41_share_compress(shares, layer);
    }
    if (shares) {
        weights.router = dsv41_share_router(shares, layer);
        weights.bias = dsv41_share_router_bias(shares, layer);
    }
    const std::vector<Dsv41Weight> held = dsv41_weights();
    const Dsv41LayerRows layer_rows = dsv41_release_rows(checkpoint, held, layer);
    const Dsv41Sections sections = shares ? dsv41_share_sections(shares, layer) : dsv41_row_sections(layer_rows);
    const Dsv41ChipStrips strips = shares ? dsv41_share_strips(shares, layer) : dsv41_release_strips(layer_rows);
    const std::string l = "L" + std::to_string(layer) + ".";
    const Dsv41RowDump rows = dsv41_row_dump(dump, dump_path, layer);
    const uint64_t n = rows.n;
    const uint64_t first = rows.first;
    const uint64_t dim = TT_DSV41_DIM;
    const uint64_t streams = TT_DSV41_MHC_STREAMS;
    const uint64_t groups = TT_DSV41_BLOCK_CHIPS;
    const std::vector<float> &y = rows.y;

    Dsv41RowHalfIn half{n, first, {}, {}, std::vector<float>(n * row_rope_values), {}};
    half.o = dsv41_row_record(dump, l + "attn.o_in", {n, groups, row_o_values / groups});
    Dsv41RowHalfWant half_want;
    half_want[attn_q_a] = dsv41_row_record(dump, l + "attn.qr", {n, TT_DSV41_Q_LORA});
    half_want[attn_kv] = dsv41_row_record(dump, l + "attn.kv_raw", {n, TT_DSV41_HEAD_DIM});
    half_want[attn_entry] = dsv41_row_window(dump, l + "attn.window_kv", n, first);
    half_want[attn_compress_kv] = dsv41_row_optional(dump, l + "compress.kv", {n, TT_DSV41_HEAD_DIM});
    half_want[attn_compress_score] = dsv41_row_optional(dump, l + "compress.score", {n, TT_DSV41_HEAD_DIM});
    // A ratio-2 pair is pooled where the dump holds both its rows: a prefill's, from position 0.
    if (weights.compress_ratio == 1u || (weights.compress_ratio == 2u && first == 0)) {
        half_want[attn_compress_latent] =
            dsv41_row_record(dump, l + "compress.latent", {n / weights.compress_ratio, TT_DSV41_HEAD_DIM});
        half_want[attn_index_key] =
            dsv41_row_record(dump, l + "index.k_normed", {n / weights.compress_ratio, TT_DSV41_INDEX_DIM});
    }
    half_want[attn_index_w] = dsv41_row_optional(dump, l + "index.weights_proj", {n, TT_DSV41_INDEX_HEADS});
    half_want[attn_q] = dsv41_row_record(dump, l + "attn.q", {n, TT_DSV41_HEADS, TT_DSV41_HEAD_DIM});
    half_want[attn_index_q] = dsv41_row_optional(dump, l + "index.q", {n, TT_DSV41_INDEX_HEADS, TT_DSV41_INDEX_DIM});
    half_want[attn_wo_a] = dsv41_row_record(dump, l + "attn.wo_a", {n, groups, TT_DSV41_O_RANK});
    half_want[attn_y] = y;

    Dsv41RowReport report;
    std::vector<uint16_t> ffn_x;
    std::vector<float> ffn_scale;
    for (uint64_t r = 0; r < n; ++r) {
        const Dsv41RowOut got = dsv41_row_to_route(weights, rows.in.data() + r * row_stream_values,
                                                   rows.pre.data() + r * streams, y.data() + r * dim);
        half.x.insert(half.x.end(), got.attn_x.begin(), got.attn_x.end());
        half.scale.push_back(got.attn_scale);
        ffn_x.insert(ffn_x.end(), got.ffn_x.begin(), got.ffn_x.end());
        ffn_scale.push_back(got.ffn_scale);
        ::dsv41_rope_row(dsv41_layer_rope(layer), uint32_t(first + r), &half.rope[r * row_rope_values]);
        dsv41_row_compare(got, rows.want(r), report);
    }
    Dsv41RowHalfReport half_report;
    dsv41_row_attn_compare(dsv41_row_attention(sections, weights, half), half_want, half_report);
    std::printf("layer %u, %" PRIu64 " rows from position %" PRIu64 " of %s, sections, strips and router from %s\n",
                layer, n, first, dump_path, shares ? shares : "the checkpoint");
    dsv41_row_print(report);
    dsv41_row_attn_print(half_report);
    dsv41_row_experts_print(dsv41_row_experts_on(strips, sections, dump, l, n, ffn_x, ffn_scale));
    dsv41_row_stops();
}

// What one form of the hc_fn dots leaves of a dump's rows: the row function's report against the reference; each
// site's 24 dots against exact ones; and against the form as built (the summers' SFPU's) each site's mix, the BF16
// values of the streams after the attention that differ, the rows that hold one and the rows whose 6 experts differ.
struct Dsv41RowDotsReport {
    Dsv41RowReport rows;
    QuantError dots[row_sites];
    QuantError mix[row_sites];
    uint64_t stream_values = 0;
    uint64_t stream_rows = 0;
    uint64_t route_rows = 0;
};

// Site `site`'s dots of hc_fn with the streams h ([stream][TT_DSV41_DIM]) in double, each rounded to F32.
std::array<float, row_mix_values> dsv41_row_exact_dots(const Dsv41RowTensors &t, uint32_t site, const float *h) {
    std::array<float, row_mix_values> dots;
    for (uint32_t q = 0; q < row_mix_values; ++q) {
        double dot = 0.0;
        for (size_t i = 0; i < row_stream_values; ++i) {
            dot += double(t.hc_fn[site][q * row_stream_values + i]) * double(h[i]);
        }
        dots[q] = float(dot);
    }
    return dots;
}

std::array<float, row_mix_values> dsv41_row_mix_values(const TtDsv41MhcMix &mix) {
    std::array<float, row_mix_values> values;
    std::memcpy(values.data(), &mix, sizeof(values));
    return values;
}

std::array<uint32_t, TT_DSV41_TOP_K> dsv41_row_chosen(const Dsv41RowOut &out) {
    std::array<uint32_t, TT_DSV41_TOP_K> experts;
    std::copy_n(out.route.route.expert, TT_DSV41_TOP_K, experts.begin());
    std::sort(experts.begin(), experts.end());
    return experts;
}

// The dump's row r under a form of the dots (`got`) into the form's report, `built` the same row under the form as
// built.
void dsv41_row_dots_compare(const Dsv41RowTensors &t, const Dsv41RowDump &rows, uint64_t r, const Dsv41RowOut &got,
                            const Dsv41RowOut &built, Dsv41RowDotsReport &report) {
    dsv41_row_compare(got, rows.want(r), report.rows);
    const float *in = rows.in.data() + r * row_stream_values;
    report.dots[row_attn].add(dsv41_row_exact_dots(t, row_attn, in).data(), got.attn_sums.data(), row_mix_values);
    report.dots[row_ffn].add(dsv41_row_exact_dots(t, row_ffn, got.streams.data()).data(), got.ffn_sums.data(),
                             row_mix_values);
    report.mix[row_attn].add(dsv41_row_mix_values(built.attn_mix).data(), dsv41_row_mix_values(got.attn_mix).data(),
                             row_mix_values);
    report.mix[row_ffn].add(dsv41_row_mix_values(built.ffn_mix).data(), dsv41_row_mix_values(got.ffn_mix).data(),
                            row_mix_values);
    uint64_t differ = 0;
    for (size_t i = 0; i < row_stream_values; ++i) {
        differ += std::bit_cast<uint32_t>(got.streams[i]) != std::bit_cast<uint32_t>(built.streams[i]);
    }
    report.stream_values += differ;
    report.stream_rows += differ != 0u;
    report.route_rows += dsv41_row_chosen(got) != dsv41_row_chosen(built);
}

void dsv41_row_dots_print(const Dsv41RowDotsReport &report, bool built) {
    dsv41_row_print(report.rows);
    const std::pair<const char *, const QuantError *> exact[] = {
        {"attention site's dots, exact", &report.dots[row_attn]},
        {"FFN site's dots, exact", &report.dots[row_ffn]},
    };
    const std::pair<const char *, const QuantError *> against[] = {
        {"attention site's mix, built", &report.mix[row_attn]},
        {"FFN site's mix, built", &report.mix[row_ffn]},
    };
    for (const auto &[name, error] : exact) {
        std::printf("%-30s %12.6f %12.3g\n", name, 100.0 * error->relative_rms(), error->max_abs);
    }
    if (built) {
        return;
    }
    for (const auto &[name, error] : against) {
        std::printf("%-30s %12.6f %12.3g\n", name, 100.0 * error->relative_rms(), error->max_abs);
    }
    std::printf("against the form as built: %" PRIu64
                " BF16 values of the streams after the attention differ, in %" PRIu64 " rows; %" PRIu64
                " rows choose other experts\n",
                report.stream_values, report.stream_rows, report.route_rows);
}

// How many of a site's hc_fn values need each count of planes (dsv41_hc_planes), 0 a zero.
void dsv41_row_planes_print(const char *site, const std::vector<float> &hc_fn) {
    uint64_t need[TT_DSV41_HC_PLANES + 1u] = {};
    for (const float w : hc_fn) {
        const std::array<uint16_t, TT_DSV41_HC_PLANES> planes = dsv41_hc_planes(w);
        const auto last = std::find_if(planes.rbegin(), planes.rend(), [](uint16_t plane) { return plane != 0u; });
        ++need[planes.rend() - last];
    }
    std::printf("%s site's hc_fn, %zu values, by the planes of 7 significant bits a value needs:", site, hc_fn.size());
    for (uint32_t p = 0; p <= TT_DSV41_HC_PLANES; ++p) {
        std::printf(" %u: %" PRIu64, p, need[p]);
    }
    std::printf("\n");
}

// The reference's dump of `layer` through the row function to its route under each form of a site's hc_fn dots, on
// `checkpoint`'s weights packed from the checkpoint: the form as built (each place's dots on its summers' SFPU), then
// the FPU's (dsv41_hc_fpu_row_dots_expected) on hc_fn's leading 4, 3, 2 and 1 planes. A form's FFN site starts from
// the streams its own attention site's mix left.
void dsv41_row_hc_dots(const char *checkpoint_path, const char *dump_path, uint32_t layer) {
    constexpr uint32_t forms = 1u + TT_DSV41_HC_PLANES, batch = 64u;
    const SafetensorsSet checkpoint(checkpoint_path);
    const SafetensorsSet dump(dump_path);
    const Dsv41RowTensors tensors = dsv41_row_tensors(checkpoint, layer);
    const Dsv41RowDump rows = dsv41_row_dump(dump, dump_path, layer);
    // Form 0 is the form as built; form f the FPU's on forms - f planes.
    std::vector<Dsv41RowWeights> weights{dsv41_row_weights(tensors)};
    for (uint32_t f = 1; f < forms; ++f) {
        weights.push_back(dsv41_row_fpu_dots(weights[0], forms - f, Dsv41HcSquares::dots));
    }
    std::vector<Dsv41RowDotsReport> report(forms);
    std::vector<Dsv41RowOut> got(forms * batch);
    for (uint64_t r0 = 0; r0 < rows.n; r0 += batch) {
        const uint64_t count = std::min<uint64_t>(batch, rows.n - r0) * forms;
        host_parallel(count, [&](size_t i) {
            const uint64_t r = r0 + i / forms;
            got[i] = dsv41_row_to_route(weights[i % forms], rows.in.data() + r * row_stream_values,
                                        rows.pre.data() + r * TT_DSV41_MHC_STREAMS, rows.y.data() + r * TT_DSV41_DIM);
        });
        for (uint64_t i = 0; i < count; ++i) {
            dsv41_row_dots_compare(tensors, rows, r0 + i / forms, got[i], got[i - i % forms], report[i % forms]);
        }
    }
    std::printf("layer %u, %" PRIu64 " rows from position %" PRIu64 " of %s, to the route, by the form of the hc_fn "
                "dots; errors against the reference unless a line says exact (the dots in double) or built (the form "
                "as built)\n",
                layer, rows.n, rows.first, dump_path);
    dsv41_row_planes_print("attention", tensors.hc_fn[row_attn]);
    dsv41_row_planes_print("FFN", tensors.hc_fn[row_ffn]);
    std::printf("== as built: each place's dots on its summers' SFPU\n");
    dsv41_row_dots_print(report[0], true);
    for (uint32_t f = 1; f < forms; ++f) {
        std::printf("== each place's dots on the FPU, hc_fn's leading %u planes (%u significant bits)\n", forms - f,
                    7u * (forms - f));
        dsv41_row_dots_print(report[f], false);
    }
}

// The release's formulas in double (inference/model.py: hc_mixes, hc_pre, hc_post, RMSNorm, Gate; kernel.py:
// hc_split_sinkhorn), for the self test.
constexpr double row_norm_eps = double(TT_DSV41_NORM_EPS);

float row_bf16(double value) {
    return bf16_to_fp32(fp32_to_bf16(float(value)));
}

std::vector<float> row_reference_mix(const float *h, const Dsv41RowTensors &t, uint32_t site) {
    const double eps = double(std::bit_cast<float>(TT_DSV41_MHC_EPS_BITS));
    const auto sigmoid = [](double v) { return 1.0 / (1.0 + std::exp(-v)); };
    double squares = 0.0;
    for (size_t i = 0; i < row_stream_values; ++i) {
        squares += double(h[i]) * double(h[i]);
    }
    const double rsqrt = 1.0 / std::sqrt(squares / double(row_stream_values) + row_norm_eps);
    double m[row_mix_values];
    for (uint32_t q = 0; q < row_mix_values; ++q) {
        double dot = 0.0;
        for (size_t i = 0; i < row_stream_values; ++i) {
            dot += double(t.hc_fn[site][q * row_stream_values + i]) * double(h[i]);
        }
        m[q] = dot * rsqrt * double(t.hc_scale[site][dsv41_mhc_scale_of(q)]) + double(t.hc_base[site][q]);
    }
    constexpr uint32_t hc = TT_DSV41_MHC_STREAMS;
    double *comb = m + 2u * hc;
    const auto normalize = [&](uint32_t first, uint32_t stride) {
        const double sum = comb[first] + comb[first + stride] + comb[first + 2u * stride] + comb[first + 3u * stride];
        for (uint32_t k = 0; k < hc; ++k) {
            comb[first + k * stride] /= sum + eps;
        }
    };
    for (uint32_t i = 0; i < hc; ++i) {
        m[i] = sigmoid(m[i]) + eps;
        m[hc + i] = 2.0 * sigmoid(m[hc + i]);
        double *row = comb + hc * i;
        const double top = *std::max_element(row, row + hc);
        std::transform(row, row + hc, row, [&](double v) { return std::exp(v - top); });
        const double sum = std::accumulate(row, row + hc, 0.0);
        std::transform(row, row + hc, row, [&](double v) { return v / sum + eps; });
    }
    for (uint32_t pass = 0; pass < TT_DSV41_MHC_SINKHORN_PASSES; ++pass) {
        for (uint32_t i = 0; pass && i < hc; ++i) {
            normalize(hc * i, 1u);
        }
        for (uint32_t j = 0; j < hc; ++j) {
            normalize(j, hc);
        }
    }
    return std::vector<float>(m, m + row_mix_values);
}

// The collapse of streams h by `pre` to BF16, then its norm with `weight`, in double.
std::vector<float> row_reference_xn(const float *h, const float *pre, const std::vector<float> &weight) {
    std::vector<float> x(TT_DSV41_DIM);
    double squares = 0.0;
    for (uint32_t i = 0; i < TT_DSV41_DIM; ++i) {
        double sum = 0.0;
        for (uint32_t j = 0; j < TT_DSV41_MHC_STREAMS; ++j) {
            sum += double(pre[j]) * double(h[j * TT_DSV41_DIM + i]);
        }
        x[i] = row_bf16(sum);
        squares += double(x[i]) * double(x[i]);
    }
    const double rsqrt = 1.0 / std::sqrt(squares / double(TT_DSV41_DIM) + row_norm_eps);
    for (uint32_t i = 0; i < TT_DSV41_DIM; ++i) {
        x[i] = float(double(x[i]) * rsqrt * double(weight[i]));
    }
    return x;
}

// The self test's layer: a tensor's value a hash of its name, row and column; a BFP8 tensor packed as a one-phase
// class, a routed expert's as BFP4.
struct RowTestColumns {
    const char *name;
    uint64_t columns;
};
constexpr RowTestColumns row_test_tensors[] = {
    {"attn.wq_a.weight", TT_DSV41_DIM},
    {"attn.wkv.weight", TT_DSV41_DIM},
    {"attn.compressor.wkv.weight", TT_DSV41_DIM},
    {"attn.compressor.wgate.weight", TT_DSV41_DIM},
    {"attn.indexer.weights_proj.weight", TT_DSV41_DIM},
    {"attn.wq_b.weight", TT_DSV41_Q_LORA},
    {"attn.indexer.wq_b.weight", TT_DSV41_Q_LORA},
    {"attn.wo_a.weight", row_o_values / TT_DSV41_BLOCK_CHIPS},
    {"attn.wo_b.weight", TT_DSV41_BLOCK_CHIPS *TT_DSV41_O_RANK},
    {"ffn.shared_experts.w1.weight", TT_DSV41_DIM},
    {"ffn.shared_experts.w3.weight", TT_DSV41_DIM},
    {"ffn.shared_experts.w2.weight", TT_DSV41_EXPERT_INTER},
};

// 16 values of a test tensor (`seed`) from column `k0` of `row`: uniform in +-0.03, by splitmix64.
void row_test_section(uint64_t seed, uint64_t row, uint64_t k0, float *values) {
    for (uint64_t k = 0; k < bfp_section; ++k) {
        uint64_t z = seed + ((row << 20) + k0 + k + 1u) * 0x9e3779b97f4a7c15ull;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        z ^= z >> 31;
        values[k] = (float(z >> 40) / float(1u << 23) - 1.0f) * 0.03f;
    }
}

struct RowTestTensor {
    uint64_t columns;
    uint32_t bits;        // Its datums' magnitude bits.
    uint32_t significant; // The bits its packer rounds them to (BfpRule's).
    uint64_t seed;
};

RowTestTensor row_test_tensor(const char *tensor) {
    const std::string_view name = tensor;
    const uint64_t seed = std::hash<std::string_view>{}(name);
    if (name.starts_with("ffn.experts.")) {
        return {name.ends_with(".w2.weight") ? TT_DSV41_EXPERT_INTER : TT_DSV41_DIM, bfp4_magnitude_bits, 0, seed};
    }
    const auto found = std::find_if(std::begin(row_test_tensors), std::end(row_test_tensors),
                                    [&](const RowTestColumns &t) { return t.name == name; });
    if (found == std::end(row_test_tensors)) {
        throw std::runtime_error(std::string("dsv41 row: the test layer has no tensor ") + tensor);
    }
    return {found->columns, bfp8_magnitude_bits, lofi_significant_bits, seed};
}

Dsv41PackedRows row_test_rows(const char *tensor, uint64_t first, uint64_t count) {
    const RowTestTensor t = row_test_tensor(tensor);
    const uint64_t sections = t.columns / bfp_section;
    const size_t bytes = bfp_section_bytes(t.bits);
    Dsv41PackedRows packed{count, t.columns, std::vector<uint8_t>(count * sections),
                           std::vector<uint8_t>(count * sections * bytes)};
    for (uint64_t at = 0; at < count * sections; ++at) {
        float values[bfp_section];
        row_test_section(t.seed, first + at / sections, at % sections * bfp_section, values);
        pack_bfp_section_rule(values, t.bits, {2, false, t.significant}, &packed.exponents[at],
                              &packed.data[at * bytes]);
    }
    return packed;
}

// Rows [first, first + rows) of the test layer's `tensor`, as packed, times `x` in double.
std::vector<double> row_test_product(const char *tensor, uint64_t first, uint64_t rows, const double *x) {
    constexpr uint64_t block = 32;
    if (rows % block) {
        throw std::runtime_error(std::string("dsv41 row: ") + tensor + " is not read in blocks of 32 rows");
    }
    const uint32_t bits = row_test_tensor(tensor).bits;
    std::vector<double> y(rows);
    host_parallel(rows / block, [&](size_t b) {
        const Dsv41PackedRows packed = row_test_rows(tensor, first + b * block, block);
        const uint64_t sections = packed.columns / bfp_section;
        for (uint64_t at = 0; at < block * sections; ++at) {
            float values[bfp_section];
            unpack_bfp_section(&packed.data[at * bfp_section_bytes(bits)], packed.exponents[at], bits, values);
            y[b * block + at / sections] +=
                std::inner_product(values, values + bfp_section, x + at % sections * bfp_section, 0.0);
        }
    });
    return y;
}

void row_append(std::vector<float> &to, const std::vector<double> &from) {
    std::transform(from.begin(), from.end(), std::back_inserter(to), [](double v) { return float(v); });
}

// The release's rotation (apply_rotary_emb) of 64 values in adjacent pairs by `rope` ([pair][cosine, sine]).
void row_reference_rope(double *values, const float *rope) {
    for (uint32_t i = 0; i < row_rope_values; i += 2u) {
        const double a = values[i];
        const double b = values[i + 1u];
        values[i] = a * double(rope[i]) - b * double(rope[i + 1u]);
        values[i + 1u] = a * double(rope[i + 1u]) + b * double(rope[i]);
    }
}

// Heads of `head_dim` values, each one's last 64 rotated.
std::vector<double> row_reference_heads(std::vector<double> heads, uint32_t head_dim, const float *rope) {
    for (size_t end = head_dim; end <= heads.size(); end += head_dim) {
        row_reference_rope(&heads[end - row_rope_values], rope);
    }
    return heads;
}

// The window's K of a row's kv: kv_norm, then RoPE on its last 64.
std::vector<double> row_reference_entry(std::vector<double> kv, const std::vector<float> &weight, const float *rope) {
    const double squares = std::inner_product(kv.begin(), kv.end(), kv.begin(), 0.0);
    const double rsqrt = 1.0 / std::sqrt(squares / double(kv.size()) + row_norm_eps);
    std::transform(kv.begin(), kv.end(), weight.begin(), kv.begin(),
                   [&](double v, float w) { return v * rsqrt * double(w); });
    return row_reference_heads(kv, TT_DSV41_HEAD_DIM, rope);
}

// wo_a of a row's o ([group][head][dim]): each group's rows on its own heads, to BF16.
std::vector<double> row_reference_wo_a(const double *o) {
    std::vector<double> out;
    for (uint32_t g = 0; g < TT_DSV41_BLOCK_CHIPS; ++g) {
        const std::vector<double> group =
            row_test_product("attn.wo_a.weight", uint64_t(g) * TT_DSV41_O_RANK, TT_DSV41_O_RANK,
                             o + g * (row_o_values / TT_DSV41_BLOCK_CHIPS));
        std::transform(group.begin(), group.end(), std::back_inserter(out),
                       [](double v) { return double(row_bf16(v)); });
    }
    return out;
}

// The norm of a row's values (q_norm of its q_a, compressor.norm of an entry): their inverse RMS, then the norm's
// weight.
std::vector<double> row_reference_norm(std::vector<double> values, const std::vector<float> &weight) {
    const double squares = std::inner_product(values.begin(), values.end(), values.begin(), 0.0);
    const double rsqrt = 1.0 / std::sqrt(squares / double(values.size()) + row_norm_eps);
    std::transform(values.begin(), values.end(), weight.begin(), values.begin(),
                   [&](double v, float w) { return v * rsqrt * double(w); });
    return values;
}

// The ratio-2 compressor's entry of a pair's kv and gate scores (Compressor.forward): the softmax of the scores over
// the pair a dim, the kv's sum under it to BF16, then compressor.norm.
std::vector<double> row_reference_latent(const std::vector<double> &kv0, const std::vector<double> &score0,
                                         const std::vector<double> &kv1, const std::vector<double> &score1,
                                         const std::vector<float> &weight) {
    std::vector<double> pooled(kv0.size());
    for (size_t d = 0; d < pooled.size(); ++d) {
        const double g = 1.0 / (1.0 + std::exp(score0[d] - score1[d]));
        pooled[d] = double(row_bf16(kv0[d] + (kv1[d] - kv0[d]) * g));
    }
    return row_reference_norm(pooled, weight);
}

// indexer.wk ([TT_DSV41_INDEX_DIM][TT_DSV41_HEAD_DIM] BF16) against an entry.
std::vector<double> row_reference_wk(const std::vector<uint16_t> &wk, const std::vector<double> &latent) {
    std::vector<double> key(TT_DSV41_INDEX_DIM);
    for (size_t at = 0; at < wk.size(); ++at) {
        key[at / TT_DSV41_HEAD_DIM] += double(bf16_to_fp32(wk[at])) * latent[at % TT_DSV41_HEAD_DIM];
    }
    return key;
}

// The attention half of the test layer `t` (its compressor at ratio 2, the rows' pairs from the first) on `in`'s
// rows by the release's formulas in double, each row's normed x `xn` ([row][TT_DSV41_DIM]).
Dsv41RowHalfWant row_reference_attention(const Dsv41RowHalfIn &in, const std::vector<float> &xn,
                                         const Dsv41RowTensors &t) {
    Dsv41RowHalfWant want;
    std::vector<double> pair_kv, pair_score;
    for (size_t r = 0; r < in.rows; ++r) {
        const std::vector<double> x(xn.begin() + long(r * TT_DSV41_DIM), xn.begin() + long((r + 1) * TT_DSV41_DIM));
        const std::vector<double> qr =
            row_reference_norm(row_test_product("attn.wq_a.weight", 0, TT_DSV41_Q_LORA, x.data()), t.q_norm);
        const std::vector<double> o(in.o.begin() + long(r * row_o_values), in.o.begin() + long((r + 1) * row_o_values));
        const float *rope = &in.rope[r * row_rope_values];
        const std::vector<double> kv = row_test_product("attn.wkv.weight", 0, TT_DSV41_HEAD_DIM, x.data());
        const std::vector<double> wo_a = row_reference_wo_a(o.data());
        row_append(want[attn_q_a], qr);
        row_append(want[attn_kv], kv);
        row_append(want[attn_entry], row_reference_entry(kv, t.kv_norm, rope));
        const std::vector<double> compress_kv =
            row_test_product("attn.compressor.wkv.weight", 0, TT_DSV41_HEAD_DIM, x.data());
        const std::vector<double> compress_score =
            row_test_product("attn.compressor.wgate.weight", 0, TT_DSV41_HEAD_DIM, x.data());
        row_append(want[attn_compress_kv], compress_kv);
        row_append(want[attn_compress_score], compress_score);
        if (r % 2u == 1u) {
            const std::vector<double> latent =
                row_reference_latent(pair_kv, pair_score, compress_kv, compress_score, t.compress_norm);
            row_append(want[attn_compress_latent], latent);
            row_append(want[attn_index_key], row_reference_norm(row_reference_wk(t.wk, latent), t.compress_knorm));
        }
        pair_kv = compress_kv;
        pair_score = compress_score;
        row_append(want[attn_index_w],
                   row_test_product("attn.indexer.weights_proj.weight", 0, TT_DSV41_INDEX_HEADS, x.data()));
        row_append(want[attn_q], row_reference_heads(row_test_product("attn.wq_b.weight", 0,
                                                                      TT_DSV41_HEADS * TT_DSV41_HEAD_DIM, qr.data()),
                                                     TT_DSV41_HEAD_DIM, rope));
        row_append(want[attn_index_q],
                   row_reference_heads(row_test_product("attn.indexer.wq_b.weight", 0,
                                                        TT_DSV41_INDEX_HEADS * TT_DSV41_INDEX_DIM, qr.data()),
                                       TT_DSV41_INDEX_DIM, rope));
        row_append(want[attn_wo_a], wo_a);
        row_append(want[attn_y], row_test_product("attn.wo_b.weight", 0, TT_DSV41_DIM, wo_a.data()));
    }
    return want;
}

// The shared expert's sections carry every value to its place, under the row's scale: the proxy on a row's held x
// and scale against the release's formula (M: Expert.forward, swiglu_limit 10) in double on its normed x `xn`.
QuantError dsv41_row_test_shared(const Dsv41Sections &sections, const std::vector<uint16_t> &held, float scale,
                                 const std::vector<float> &xn) {
    constexpr double limit = 10.0;
    std::vector<uint16_t> y(TT_DSV41_DIM);
    dsv41_shared_expected(sections, 1, held.data(), &scale, y.data());
    const std::vector<double> x(xn.begin(), xn.end());
    const std::vector<double> gate =
        row_test_product("ffn.shared_experts.w1.weight", 0, TT_DSV41_EXPERT_INTER, x.data());
    const std::vector<double> up = row_test_product("ffn.shared_experts.w3.weight", 0, TT_DSV41_EXPERT_INTER, x.data());
    std::vector<double> hidden(TT_DSV41_EXPERT_INTER);
    std::transform(gate.begin(), gate.end(), up.begin(), hidden.begin(), [&](double g, double u) {
        const double clamped = std::min(g, limit);
        return clamped / (1.0 + std::exp(-clamped)) * std::clamp(u, -limit, limit);
    });
    std::vector<float> want;
    row_append(want, row_test_product("ffn.shared_experts.w2.weight", 0, TT_DSV41_DIM, hidden.data()));
    QuantError error;
    error.add(want.data(), dsv41_row_from_bf16(y).data(), TT_DSV41_DIM);
    return error;
}

// A random layer and `rows` random rows through the row function and through the release's formulas in double:
// what the proxies' approximations and the BFP8 row cost, and that the layouts carry every value to its place.
void dsv41_row_test() {
    constexpr uint32_t rows = 4;
    // The attention half's rows (the first of them), a row a RoPE kind.
    constexpr uint32_t half_rows = 2;
    constexpr uint32_t half_positions[half_rows][2] = {{dsv41_rope_plain, 3071u}, {dsv41_rope_yarn, 94999u}};
    std::mt19937 rng(4101u);
    const auto normal = [&](float sigma) { return std::normal_distribution<float>(0.0f, sigma)(rng); };
    const auto uniform = [&](float low, float high) { return std::uniform_real_distribution<float>(low, high)(rng); };
    const auto fill = [](std::vector<float> &values, size_t count, const std::function<float()> &draw) {
        values.resize(count);
        std::generate(values.begin(), values.end(), draw);
    };
    Dsv41RowTensors t;
    for (uint32_t site = 0; site < row_sites; ++site) {
        fill(t.hc_fn[site], row_mix_values * row_stream_values, [&] { return normal(0.01f); });
        fill(t.hc_base[site], row_mix_values, [&] { return uniform(-1.0f, 1.0f); });
        fill(t.hc_scale[site], 3, [&] { return uniform(0.5f, 1.5f); });
        fill(t.norm[site], TT_DSV41_DIM, [&] { return row_bf16(double(uniform(0.5f, 1.5f))); });
    }
    t.gate.resize(size_t(TT_DSV41_EXPERTS) * TT_DSV41_DIM);
    std::generate(t.gate.begin(), t.gate.end(), [&] { return fp32_to_bf16(normal(0.02f)); });
    fill(t.bias, TT_DSV41_EXPERTS, [&] { return uniform(-0.05f, 0.05f); });
    fill(t.kv_norm, TT_DSV41_HEAD_DIM, [&] { return row_bf16(double(uniform(0.5f, 1.5f))); });
    fill(t.q_norm, TT_DSV41_Q_LORA, [&] { return row_bf16(double(uniform(0.5f, 1.5f))); });
    fill(t.compress_norm, TT_DSV41_HEAD_DIM, [&] { return row_bf16(double(uniform(0.5f, 1.5f))); });
    std::mt19937 key_rng(4102u);
    fill(t.compress_knorm, TT_DSV41_INDEX_DIM,
         [&] { return row_bf16(double(std::uniform_real_distribution<float>(0.5f, 1.5f)(key_rng))); });
    t.wk.resize(size_t(TT_DSV41_INDEX_DIM) * TT_DSV41_HEAD_DIM);
    std::generate(t.wk.begin(), t.wk.end(),
                  [&] { return fp32_to_bf16(std::normal_distribution<float>(0.0f, 0.05f)(key_rng)); });
    t.compress_ratio = 2u;
    const Dsv41RowWeights weights = dsv41_row_weights(t);
    const Dsv41RowWeights fpu_weights = dsv41_row_fpu_dots(weights, TT_DSV41_HC_PLANES, Dsv41HcSquares::dots);
    const Dsv41Sections sections = dsv41_row_sections(row_test_rows);

    Dsv41RowHalfIn half{half_rows, 0u, {}, {}, std::vector<float>(half_rows * row_rope_values), {}};
    fill(half.o, half_rows * row_o_values, [&] { return row_bf16(double(normal(0.5f))); });
    std::vector<float> half_xn;
    Dsv41RowReport report;
    Dsv41RowReport fpu_report;
    QuantError shared;
    for (uint32_t r = 0; r < rows; ++r) {
        std::vector<float> h;
        std::vector<float> y;
        std::vector<float> pre;
        fill(h, row_stream_values, [&] { return row_bf16(double(normal(0.05f))); });
        fill(y, TT_DSV41_DIM, [&] { return row_bf16(double(normal(0.05f))); });
        fill(pre, TT_DSV41_MHC_STREAMS, [&] { return uniform(0.2f, 0.8f); });
        const Dsv41RowOut got = dsv41_row_to_route(weights, h.data(), pre.data(), y.data());

        const std::vector<float> attn_xn = row_reference_xn(h.data(), pre.data(), t.norm[row_attn]);
        const std::vector<float> attn_mix = row_reference_mix(h.data(), t, row_attn);
        if (r < half_rows) {
            half.x.insert(half.x.end(), got.attn_x.begin(), got.attn_x.end());
            half.scale.push_back(got.attn_scale);
            half_xn.insert(half_xn.end(), attn_xn.begin(), attn_xn.end());
            ::dsv41_rope_row(half_positions[r][0], half_positions[r][1], &half.rope[r * row_rope_values]);
        }
        std::vector<float> streams(row_stream_values);
        for (size_t at = 0; at < row_stream_values; ++at) {
            const size_t j = at / TT_DSV41_DIM;
            const size_t i = at % TT_DSV41_DIM;
            double sum = double(attn_mix[TT_DSV41_MHC_STREAMS + j]) * double(y[i]);
            for (uint32_t k = 0; k < TT_DSV41_MHC_STREAMS; ++k) {
                sum += double(attn_mix[2u * TT_DSV41_MHC_STREAMS + k * TT_DSV41_MHC_STREAMS + j]) *
                       double(h[k * TT_DSV41_DIM + i]);
            }
            streams[at] = row_bf16(sum);
        }
        const std::vector<float> ffn_xn = row_reference_xn(streams.data(), attn_mix.data(), t.norm[row_ffn]);
        const std::vector<float> ffn_mix = row_reference_mix(streams.data(), t, row_ffn);
        if (r == 0) {
            shared = dsv41_row_test_shared(sections, got.ffn_x, got.ffn_scale, ffn_xn);
        }
        std::vector<float> logits(TT_DSV41_EXPERTS);
        std::vector<float> keys(TT_DSV41_EXPERTS);
        std::vector<float> score(TT_DSV41_EXPERTS);
        for (uint32_t e = 0; e < TT_DSV41_EXPERTS; ++e) {
            double z = 0.0;
            for (uint32_t i = 0; i < TT_DSV41_DIM; ++i) {
                z += double(bf16_to_fp32(t.gate[size_t(e) * TT_DSV41_DIM + i])) * double(ffn_xn[i]);
            }
            logits[e] = float(z);
            score[e] = float(std::sqrt(std::log1p(std::exp(z))));
            keys[e] = score[e] + t.bias[e];
        }
        const std::array<uint32_t, TT_DSV41_TOP_K> experts = dsv41_row_top(keys.data());
        double sum = 0.0;
        for (const uint32_t e : experts) {
            sum += double(score[e]);
        }
        std::array<float, TT_DSV41_TOP_K> route_weights;
        std::transform(experts.begin(), experts.end(), route_weights.begin(), [&](uint32_t e) {
            return float(double(score[e]) / (sum + 1e-20) * double(TT_DSV41_ROUTE_SCALE));
        });
        const Dsv41RowWant want{attn_xn.data(), attn_mix.data(), streams.data(), ffn_xn.data(),       ffn_mix.data(),
                                logits.data(),  keys.data(),     experts.data(), route_weights.data()};
        dsv41_row_compare(got, want, report);
        dsv41_row_compare(dsv41_row_to_route(fpu_weights, h.data(), pre.data(), y.data()), want, fpu_report);
    }
    Dsv41RowHalfReport half_report;
    dsv41_row_attn_compare(dsv41_row_attention(sections, weights, half), row_reference_attention(half, half_xn, t),
                           half_report);
    dsv41_row_print(report);
    dsv41_row_attn_print(half_report);
    std::printf("%-30s %12.4f %12.3g\n", "shared expert's y", 100.0 * shared.relative_rms(), shared.max_abs);
    std::printf("the same rows with the hc_fn dots on the FPU\n");
    dsv41_row_print(fpu_report);
    // Relative RMS limits a few times what the proxies' approximations and the BFP8 row cost; a value in the wrong
    // place of a layout costs order 1.
    const std::pair<const QuantError *, double> limits[] = {
        {&report.attn_xn, 2e-4},
        {&report.attn_mix, 2e-4},
        {&report.streams, 2e-4},
        {&report.ffn_xn, 2e-4},
        {&report.ffn_mix, 2e-4},
        // The FPU's dots: a sum of 8 products keeps 12 bits under its largest, and these random dots are a hundredth
        // of their terms' magnitudes (measured 1.4e-4 and 3.8e-4).
        {&fpu_report.attn_mix, 2e-3},
        {&fpu_report.ffn_mix, 2e-3},
        {&report.logits, 2e-2},
        {&report.keys, 1e-2},
        // The attention half: x through a BFP8 row and BFP8 columns (the entry, q and y through two), the index q
        // through BFP4.
        {&half_report[attn_q_a], 2.5e-2},
        {&half_report[attn_kv], 2.5e-2},
        {&half_report[attn_entry], 4e-2},
        {&half_report[attn_compress_kv], 2.5e-2},
        {&half_report[attn_compress_score], 2.5e-2},
        {&half_report[attn_compress_latent], 4e-2},
        {&half_report[attn_index_key], 4e-2},
        {&half_report[attn_index_w], 3e-2},
        {&half_report[attn_q], 4e-2},
        {&half_report[attn_index_q], 0.3},
        {&half_report[attn_wo_a], 2.5e-2},
        {&half_report[attn_y], 4e-2},
        {&shared, 3e-2},
    };
    const bool within = std::all_of(std::begin(limits), std::end(limits),
                                    [](const auto &limit) { return limit.first->relative_rms() <= limit.second; });
    if (!within || report.same_route != rows || report.exact_route != rows || report.weight_error > 5e-3) {
        throw std::runtime_error("dsv41 row: the row function differs from the release's formulas by more than the "
                                 "proxies' approximations");
    }
    std::printf("dsv41 row: %u rows ok, %u through the attention half\n", rows, half_rows);
}

// A stage's route of a known score row (dsv41_slot_route_expected on a stage's slot): its experts' top
// TT_DSV41_DRAFT_TOP_K by score plus bias (two biases lift experts over the highest score), the weights their unbiased
// scores over their sum times TT_DSV41_ROUTE_SCALE, no rank past them, and no pad slot though its score is the highest.
void dsv41_stage_route_test() {
    constexpr uint32_t want[TT_DSV41_DRAFT_TOP_K] = {37u, 5u, TT_DSV41_DRAFT_EXPERTS - 1u};
    constexpr float lift[TT_DSV41_DRAFT_TOP_K] = {2.0f, 1.0f, 0.0f};
    std::vector<float> score(TT_DSV41_EXPERTS, 9.0f), biased(TT_DSV41_EXPERTS, TT_DSV41_ROUTER_PAD_BIAS);
    for (uint32_t e = 0; e < TT_DSV41_DRAFT_EXPERTS; ++e) {
        score[dsv41_stage_router_slot(e)] = 1.0f + float(e) / 256.0f;
        biased[dsv41_stage_router_slot(e)] = 1.0f + float(e) / 256.0f;
    }
    double sum = 0.0;
    for (uint32_t k = 0; k < TT_DSV41_DRAFT_TOP_K; ++k) {
        biased[dsv41_stage_router_slot(want[k])] += lift[k];
        sum += double(score[dsv41_stage_router_slot(want[k])]);
    }
    const TtDsv41Route route = dsv41_slot_route_expected(score.data(), biased.data(), TT_DSV41_BACKBONE_LAYERS);
    bool ok = true;
    for (uint32_t k = 0; k < TT_DSV41_DRAFT_TOP_K; ++k) {
        const double weight =
            double(score[dsv41_stage_router_slot(want[k])]) / (sum + 1e-20) * double(TT_DSV41_ROUTE_SCALE);
        ok = ok && route.expert[k] == want[k] && std::abs(double(route.weight[k]) - weight) <= 5e-3 * weight;
    }
    for (uint32_t k = TT_DSV41_DRAFT_TOP_K; k < TT_DSV41_TOP_K; ++k) {
        ok = ok && route.expert[k] == TT_DSV41_NO_SLOT && route.weight[k] == 0.0f;
    }
    if (!ok) {
        throw std::runtime_error("dsv41 row: a stage's route of a known score row is not its top " +
                                 std::to_string(TT_DSV41_DRAFT_TOP_K) + " by score plus bias under their weights");
    }
    std::printf("dsv41 row: a stage's route ok\n");
}

} // namespace

int dsv41_row_main(int argc, char **argv) {
    try {
        if (argc == 3 && std::string(argv[2]) == "--test") {
            dsv41_row_test();
            dsv41_stage_route_test();
            return 0;
        }
        uint32_t layer = 0;
        const bool arguments = argc == 5 || argc == 6;
        const bool dots = argc == 6 && std::string(argv[2]) == "--hc-dots";
        const char *number = arguments ? argv[dots ? 5 : 4] : nullptr;
        const char *end = arguments ? number + std::strlen(number) : nullptr;
        if (!arguments || std::from_chars(number, end, layer).ptr != end || end == number) {
            std::fprintf(stderr, "usage: tt-lab dsv41-row --test\n"
                                 "       tt-lab dsv41-row CHECKPOINT DUMP.safetensors LAYER [SHARES_DIR]\n"
                                 "       tt-lab dsv41-row --hc-dots CHECKPOINT DUMP.safetensors LAYER\n");
            return 2;
        }
        if (dots) {
            dsv41_row_hc_dots(argv[3], argv[4], layer);
            return 0;
        }
        dsv41_row_check(argv[2], argv[3], layer, argc == 6 ? argv[5] : nullptr);
        return 0;
    } catch (const std::exception &error) {
        std::fprintf(stderr, "error: %s\n", error.what());
        return 1;
    }
}

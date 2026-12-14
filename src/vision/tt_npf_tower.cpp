// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// The image tower and aligner (npf_tower.h): the release's tensors as shipped, the host
// proxy of the device's arithmetic, and its bench against the release's own rows (tools/dsv41_tower_ref.py).
// Included by tt_backend.cpp after the proxies of the matrix unit and the SFPU.

#include "vision/dsv41_tower.h"
#include "vision/npf_tower.h"

namespace {

// A BF16 matrix, row-major.
struct TowerMatrix {
    size_t rows = 0, cols = 0;
    std::vector<uint16_t> v;

    TowerMatrix() = default;
    TowerMatrix(size_t r, size_t c) : rows(r), cols(c), v(r * c) {}
    const uint16_t *row(size_t r) const {
        return v.data() + r * cols;
    }
    uint16_t *row(size_t r) {
        return v.data() + r * cols;
    }
};

// Tensor `name` of `set`, BF16 of `rows` by `cols` (a vector is one row).
TowerMatrix tower_tensor(const SafetensorsSet &set, const std::string &name, uint64_t rows, uint64_t cols) {
    const SafetensorsTensor *t = set.find(name);
    if (!t) {
        throw std::runtime_error("tower: no tensor " + name);
    }
    const bool vector = t->rank == 1u && rows == 1u && t->shape[0] == cols;
    const bool matrix = t->rank == 2u && t->shape[0] == rows && t->shape[1] == cols;
    if (t->dtype != st_bf16 || !(vector || matrix)) {
        throw std::runtime_error("tower: " + name + " is not BF16 of " + std::to_string(rows) + " by " +
                                 std::to_string(cols));
    }
    TowerMatrix m(rows, cols);
    set.read(*t, 0u, t->bytes, m.v.data());
    return m;
}

// A matrix's strips as the column matmul takes them: strip s its 16 output rows from 16 s, K tile k its 16 K values
// from 16 k as [K][output row] BF16 (tt_matvec_bf16's tile); K position p is the matrix's column column(p), the
// positions past the matrix's are zeros, and with a bias a last K tile holds it at its first position, against an
// x of one.
struct TowerStrips {
    uint32_t strips = 0, k_tiles = 0, k = 0;
    bool bias = false;
    std::vector<uint8_t> tiles;

    const uint8_t *strip(uint32_t s) const {
        return tiles.data() + size_t(s) * k_tiles * TT_MVMUL_BF16_A_TILE_BYTES;
    }
};

template<typename Column> TowerStrips tower_strips(const TowerMatrix &w, const TowerMatrix *bias, Column column) {
    constexpr uint32_t dim = TT_MVMUL_TILE_DIM;
    if (w.rows % dim || (bias && bias->cols != w.rows)) {
        throw std::runtime_error("tower: a matrix of " + std::to_string(w.rows) + " rows is not whole strips");
    }
    TowerStrips out;
    out.strips = uint32_t(w.rows / dim);
    out.k = uint32_t(w.cols);
    out.bias = bias != nullptr;
    out.k_tiles = (out.k + dim - 1u) / dim + (bias ? 1u : 0u);
    out.tiles.assign(size_t(out.strips) * out.k_tiles * TT_MVMUL_BF16_A_TILE_BYTES, 0u);
    host_parallel(out.strips, [&](size_t s) {
        uint16_t *tiles = (uint16_t *)(out.tiles.data() + s * out.k_tiles * TT_MVMUL_BF16_A_TILE_BYTES);
        for (uint32_t j = 0; j < dim; ++j) {
            const uint16_t *row = w.row(s * dim + j);
            for (uint32_t p = 0; p < out.k; ++p) {
                tiles[size_t(p) * dim + j] = row[column(p)];
            }
            if (bias) {
                tiles[size_t(out.k_tiles - 1u) * dim * dim + j] = bias->v[s * dim + j];
            }
        }
    });
    return out;
}

TowerStrips tower_strips(const TowerMatrix &w, const TowerMatrix *bias) {
    return tower_strips(w, bias, [](uint32_t p) { return p; });
}

// A block's tensors.
struct TowerBlock {
    TowerMatrix norm1, norm2;
    TowerStrips wqkv, wo, w1, w2;
};

// The release's tower, aligner and the span's three learned rows. The aligner's first matrix takes its K as the
// neighbourhood's patches in turn, each a patch's 1,024 values (the release's unfold has a value's nine patches
// together): a neighbourhood is then whole rows of the tower's output, one after another.
struct TowerWeights {
    TowerStrips patch;
    std::vector<TowerBlock> blocks;
    TowerMatrix norm;
    TowerStrips align1, align2;
    TowerMatrix image_start, image_end, image_newline;
};

TowerWeights tower_weights(const std::string &path) {
    constexpr uint64_t dim = TT_TOWER_DIM, hidden = TT_TOWER_HIDDEN, row = TT_TOWER_ROW;
    constexpr uint32_t patches = TT_TOWER_RATIO * TT_TOWER_RATIO;
    const SafetensorsSet set(path.c_str());
    TowerWeights w;
    const auto dense = [&](const std::string &name, uint64_t out, uint64_t in, bool bias) {
        const TowerMatrix m = tower_tensor(set, name + ".weight", out, in);
        if (!bias) {
            return tower_strips(m, nullptr);
        }
        const TowerMatrix b = tower_tensor(set, name + ".bias", 1u, out);
        return tower_strips(m, &b);
    };
    w.patch = dense("vision.patch_embed.proj", dim, TT_TOWER_PATCH_VALUES, true);
    w.blocks.resize(TT_TOWER_BLOCKS);
    for (uint32_t b = 0; b < TT_TOWER_BLOCKS; ++b) {
        const std::string p = "vision.blocks." + std::to_string(b) + ".";
        w.blocks[b].norm1 = tower_tensor(set, p + "norm1.weight", 1u, dim);
        w.blocks[b].norm2 = tower_tensor(set, p + "norm2.weight", 1u, dim);
        w.blocks[b].wqkv = dense(p + "attn.wqkv", 3u * dim, dim, true);
        w.blocks[b].wo = dense(p + "attn.wo", dim, dim, true);
        w.blocks[b].w1 = dense(p + "mlp.w1", 2u * hidden, dim, false);
        w.blocks[b].w2 = dense(p + "mlp.w2", dim, hidden, false);
    }
    w.norm = tower_tensor(set, "vision.norm.weight", 1u, dim);
    const TowerMatrix a1 = tower_tensor(set, "aligner.w1.weight", row, TT_TOWER_ALIGN_IN);
    const TowerMatrix b1 = tower_tensor(set, "aligner.w1.bias", 1u, row);
    w.align1 = tower_strips(a1, &b1, [](uint32_t p) { return p % TT_TOWER_DIM * patches + p / TT_TOWER_DIM; });
    w.align2 = dense("aligner.w2", row, row, true);
    w.image_start = tower_tensor(set, "image_start", 1u, row);
    w.image_end = tower_tensor(set, "image_end", 1u, row);
    w.image_newline = tower_tensor(set, "image_newline", 1u, row);
    return w;
}

// An FP32 Dst word as the packer's BF16.
uint16_t tower_bf16(uint32_t word) {
    return pack_dst_bf16_proxy(dst_encode_fp32_proxy(word));
}

uint32_t tower_fp32(uint16_t value) {
    return uint32_t(value) << 16;
}

// A row's Dst words of every strip of `w` over its x (`cols` BF16 values), FP32 bits: each strip one chain, a K
// tile's four fidelity phases in turn (tt_matvec_bf16_exact: the products of BF16 weights and a BF16 x exact).
void tower_dense_row(const TowerStrips &w, const uint16_t *x, size_t cols, uint32_t *words) {
    constexpr uint32_t dim = TT_MVMUL_TILE_DIM;
    if (cols != w.k) {
        throw std::runtime_error("tower: a row of " + std::to_string(cols) + " values against a K of " +
                                 std::to_string(w.k));
    }
    std::vector<uint32_t> b(size_t(w.k_tiles) * dim, 0u);
    std::transform(x, x + cols, b.begin(), src_from_bf16_proxy);
    if (w.bias) {
        b[size_t(w.k_tiles - 1u) * dim] = src_from_bf16_proxy(0x3F80u);
    }
    for (uint32_t s = 0; s < w.strips; ++s) {
        uint32_t chain[1][dim] = {};
        tt_matvec_bf16_exact(w.strip(s), b.data(), w.k_tiles, chain[0]);
        std::transform(chain[0], chain[0] + dim, words + size_t(s) * dim, dst_decode_fp32_proxy);
    }
}

// Every row of x through `w`, each row's words to `finish(row, words)`.
template<typename Finish> void tower_dense(const TowerStrips &w, const TowerMatrix &x, Finish finish) {
    host_parallel(x.rows, [&](size_t r) {
        std::vector<uint32_t> words(size_t(w.strips) * TT_MVMUL_TILE_DIM);
        tower_dense_row(w, x.row(r), x.cols, words.data());
        finish(r, words.data());
    });
}

// The matmul's rows packed BF16.
TowerMatrix tower_dense_bf16(const TowerStrips &w, const TowerMatrix &x) {
    TowerMatrix y(x.rows, size_t(w.strips) * TT_MVMUL_TILE_DIM);
    tower_dense(w, x,
                [&](size_t r, const uint32_t *words) { std::transform(words, words + y.cols, y.row(r), tower_bf16); });
    return y;
}

// The residual stream plus the matmul's rows: the packer's accumulation onto the BF16 rows in L1.
void tower_dense_add(const TowerStrips &w, const TowerMatrix &x, TowerMatrix &stream) {
    tower_dense(w, x, [&](size_t r, const uint32_t *words) {
        uint16_t *row = stream.row(r);
        for (size_t i = 0; i < stream.cols; ++i) {
            row[i] = pack_l1_acc_bf16_proxy(row[i], tower_bf16(words[i]));
        }
    });
}

// A BF16 as a core's float, and a float to BF16 as a core rounds it, the packer's rounding of a Dst word
// (npf_tower_fw.cpp tower_round_bf16).
float tower_float(uint16_t value) {
    return std::bit_cast<float>(tower_fp32(value));
}

uint16_t tower_core_bf16(float value) {
    const uint32_t bits = (std::bit_cast<uint32_t>(value) + 0x8000u) >> 16;
    return uint16_t((bits & 0x7FFFu) < 0x80u ? 0u : bits);
}

// RMSNorm on a core (TtNpfTowerNormJob): a row's squares added in column order by fused multiply-adds, its inverse
// RMS by the core's approximation, and each value times it and then its column's weight, rounded to BF16.
TowerMatrix tower_norm(const TowerMatrix &x, const TowerMatrix &weight) {
    TowerMatrix y(x.rows, x.cols);
    host_parallel(x.rows, [&](size_t r) {
        float sum = 0.0f;
        for (size_t i = 0; i < x.cols; ++i) {
            const float value = tower_float(x.row(r)[i]);
            sum = rv32f_fma_value(value, value, sum);
        }
        const float scale = rv32f_rsqrt_approx_value(rv32f_fma_value(sum, 1.0f / float(x.cols), TT_TOWER_NORM_EPS));
        for (size_t i = 0; i < x.cols; ++i) {
            y.row(r)[i] = tower_core_bf16(
                rv32f_mul_value(rv32f_mul_value(tower_float(x.row(r)[i]), scale), tower_float(weight.v[i])));
        }
    });
    return y;
}

// The 2D RoPE's cosines and sines of a grid, [patch][32] each: a patch's row against the first 16 frequencies, its
// column against the same 16 again, as the release's get_vision_cos_sin in FP32.
struct TowerRope {
    std::vector<float> cos, sin;
};

TowerRope tower_rope(uint32_t n_h, uint32_t n_w) {
    constexpr uint32_t half = TT_TOWER_HEAD_DIM / 2u, freqs = half / 2u;
    TowerRope rope{std::vector<float>(size_t(n_h) * n_w * half), std::vector<float>(size_t(n_h) * n_w * half)};
    for (uint32_t p = 0; p < n_h * n_w; ++p) {
        for (uint32_t i = 0; i < half; ++i) {
            const float inv = 1.0f / std::pow(TT_TOWER_ROPE_THETA, float(2u * (i % freqs)) / float(half));
            const float angle = float(i < freqs ? p / n_w : p % n_w) * inv;
            rope.cos[size_t(p) * half + i] = std::cos(angle);
            rope.sin[size_t(p) * half + i] = std::sin(angle);
        }
    }
    return rope;
}

// A head's 64 Dst words as packed in FP32, rotated on a core to BF16 (npf_tower_fw.cpp tower_rope): its first half
// x, its second y.
void tower_rope_head(const uint32_t *words, const float *cos, const float *sin, uint16_t *out) {
    constexpr uint32_t half = TT_TOWER_HEAD_DIM / 2u;
    for (uint32_t i = 0; i < half; ++i) {
        const float x = std::bit_cast<float>(words[i]), y = std::bit_cast<float>(words[half + i]);
        out[i] = tower_core_bf16(rv32f_fma_value(-y, sin[i], rv32f_mul_value(x, cos[i])));
        out[half + i] = tower_core_bf16(rv32f_fma_value(x, sin[i], rv32f_mul_value(y, cos[i])));
    }
}

// 1 / x on a core: an approximation and four Newton steps (npf_tower_fw.cpp tower_recip).
float tower_recip(float x) {
    float y = std::bit_cast<float>(0x7EF311C3u - std::bit_cast<uint32_t>(x));
    for (uint32_t i = 0; i < 4u; ++i) {
        y = rv32f_mul_value(y, rv32f_fma_value(-x, y, 2.0f));
    }
    return y;
}

// exp(x) of a nonpositive x on the SFPU (kernels.sfpu exp_negative).
uint32_t tower_exp(uint32_t x) {
    return std::bit_cast<uint32_t>(attention_exp_sfpu(std::bit_cast<float>(x), 0.0f));
}

// The larger of two FP32 words as the SFPU picks it (kernels.sfpu tower_larger): b where a - b is negative.
uint32_t tower_larger(uint32_t a, uint32_t b) {
    return sfpu_add_bh(a, b ^ 0x80000000u) >> 31 ? b : a;
}

// The attention core over an image's rows (q and k rotated; [patch][1024] each, a head's 64 values together), as
// TtNpfTowerAttnJob has it. A head's scores of a row against 16 keys are a matmul with the keys its weights: 4 K
// tiles of the head's values and a last one of the keys' masks (against an x of one) and of ones (against the row's
// shift). A first pass without a shift finds the row's largest score, the SFPU folding a unit of keys' four key
// tiles by column and a core the rest; the shift is minus that, rounded up to 7 significant bits. The second pass's
// scores give P = exp(score / 8) packed BF16; a unit of 64 keys' P against ones and against their values are
// matmuls whose FP32 results the packer accumulates over the units, and the product of the outputs and the
// reciprocal of the sum is a core's.
TowerMatrix tower_attention(const TowerMatrix &q, const TowerMatrix &k, const TowerMatrix &v) {
    constexpr uint32_t dim = TT_MVMUL_TILE_DIM, heads = TT_TOWER_HEADS, head = TT_TOWER_HEAD_DIM, chunks = head / dim;
    constexpr uint32_t unit = TT_NPF_TOWER_UNIT_ROWS, key_k = TT_NPF_TOWER_KEY_K_TILES;
    constexpr size_t tile = TT_MVMUL_BF16_A_TILE_BYTES;
    const uint32_t n = uint32_t(q.rows), units = npf_tower_units(n), key_tiles = units * unit / dim;
    // A head's keys by key tile, each key_k K tiles; its values by unit and chunk of 16, each a unit's K tiles.
    std::vector<uint8_t> key_strips(size_t(heads) * key_tiles * key_k * tile, 0u);
    std::vector<uint8_t> value_strips(size_t(heads) * key_tiles * chunks * tile, 0u);
    host_parallel(size_t(heads) * key_tiles, [&](size_t i) {
        const uint32_t h = uint32_t(i / key_tiles), kt = uint32_t(i % key_tiles);
        uint16_t *keys = (uint16_t *)(key_strips.data() + i * key_k * tile);
        for (uint32_t j = 0; j < dim; ++j) {
            const uint32_t key = kt * dim + j;
            keys[chunks * dim * dim + dim + j] = 0x3F80u;
            if (key >= n) {
                keys[chunks * dim * dim + j] = TT_TOWER_KEY_MASK_BF16;
                continue;
            }
            for (uint32_t d = 0; d < head; ++d) {
                keys[size_t(d) * dim + j] = k.row(key)[h * head + d];
            }
            for (uint32_t c = 0; c < chunks; ++c) {
                uint16_t *values =
                    (uint16_t *)(value_strips.data() +
                                 (((size_t(h) * units + kt / chunks) * chunks + c) * chunks + kt % chunks) * tile);
                std::copy_n(v.row(key) + h * head + c * dim, dim, values + j * dim);
            }
        }
    });
    std::vector<uint8_t> ones(size_t(chunks) * tile);
    std::fill((uint16_t *)ones.data(), (uint16_t *)(ones.data() + ones.size()), uint16_t(0x3F80u));
    TowerMatrix o(n, q.cols);
    host_parallel(n, [&](size_t r) {
        std::vector<uint32_t> p(unit);
        uint32_t b[key_k * dim] = {};
        for (uint32_t h = 0; h < heads; ++h) {
            const auto scores = [&](uint32_t kt, uint32_t *words) {
                uint32_t chain[1][dim] = {};
                tt_matvec_bf16_exact(key_strips.data() + (size_t(h) * key_tiles + kt) * key_k * tile, b, key_k,
                                     chain[0]);
                std::transform(chain[0], chain[0] + dim, words, dst_decode_fp32_proxy);
            };
            std::transform(q.row(r) + h * head, q.row(r) + (h + 1u) * head, b, src_from_bf16_proxy);
            b[chunks * dim] = src_from_bf16_proxy(0x3F80u);
            b[chunks * dim + 1u] = 0u;
            float most = std::bit_cast<float>(0xFF800000u);
            for (uint32_t u = 0; u < units; ++u) {
                uint32_t words[chunks][dim];
                for (uint32_t kt = 0; kt < chunks; ++kt) {
                    scores(u * chunks + kt, words[kt]);
                }
                for (uint32_t j = 0; j < dim; ++j) {
                    const uint32_t folded =
                        tower_larger(tower_larger(words[0][j], words[1][j]), tower_larger(words[2][j], words[3][j]));
                    most = std::max(most, std::bit_cast<float>(folded));
                }
            }
            const uint32_t bits = std::bit_cast<uint32_t>(most);
            const uint32_t up = (bits >> 31 ? bits : bits + 0x1FFFFu) & ~0x1FFFFu;
            b[chunks * dim + 1u] = src_from_bf16_proxy(uint16_t((up ^ 0x80000000u) >> 16));
            uint32_t sum = 0, outs[head] = {};
            for (uint32_t u = 0; u < units; ++u) {
                for (uint32_t kt = 0; kt < chunks; ++kt) {
                    uint32_t words[dim];
                    scores(u * chunks + kt, words);
                    for (uint32_t j = 0; j < dim; ++j) {
                        p[kt * dim + j] = src_from_bf16_proxy(
                            tower_bf16(tower_exp(sfpu_mul_bh(words[j], TT_TOWER_SCORE_SCALE_BITS))));
                    }
                }
                uint32_t summed[1][dim] = {};
                tt_matvec_bf16_exact(ones.data(), p.data(), chunks, summed[0]);
                const uint32_t part = dst_decode_fp32_proxy(summed[0][0]);
                sum = u ? pack_l1_acc_fp32_proxy(sum, part) : part;
                for (uint32_t c = 0; c < chunks; ++c) {
                    uint32_t chain[1][dim] = {};
                    tt_matvec_bf16_exact(value_strips.data() + ((size_t(h) * units + u) * chunks + c) * chunks * tile,
                                         p.data(), chunks, chain[0]);
                    for (uint32_t j = 0; j < dim; ++j) {
                        const uint32_t word = dst_decode_fp32_proxy(chain[0][j]);
                        outs[c * dim + j] = u ? pack_l1_acc_fp32_proxy(outs[c * dim + j], word) : word;
                    }
                }
            }
            const float recip = tower_recip(std::bit_cast<float>(sum));
            for (uint32_t d = 0; d < head; ++d) {
                o.row(r)[h * head + d] = tower_core_bf16(rv32f_mul_value(std::bit_cast<float>(outs[d]), recip));
            }
        }
    });
    return o;
}

// The sigmoid of z on the SFPU (kernels.sfpu sigmoid_parts).
uint32_t tower_sigmoid(uint32_t z) {
    return sfpu_swiglu_sigmoid(z, tower_exp(z | 0x80000000u));
}

// A block's SwiGLU, silu(gate) up, and the aligner's GELU (npf_tower.h), FP32 bits.
uint32_t tower_swiglu(uint32_t gate, uint32_t up) {
    return sfpu_mul_bh(sfpu_mul_bh(gate, tower_sigmoid(gate)), up);
}

uint32_t tower_gelu(uint32_t x) {
    const uint32_t z = sfpu_mul_bh(x, sfpu_mad_bh(sfpu_mul_bh(x, x), TT_TOWER_GELU_C3_BITS, TT_TOWER_GELU_C1_BITS));
    return sfpu_mul_bh(x, sfpu_swiglu_sigmoid(x, tower_exp(z | 0x80000000u)));
}

// A block's stages' rows: its first norm's, q, k and v side by side, the attention's, the stream after it, the
// second norm's and the MLP's hidden rows.
struct TowerStages {
    TowerMatrix xn1, qkv, o, mid, xn2, hidden;
};

// One block on the residual stream `x` of a grid's patches; its stages' rows to `stages` if any.
void tower_block(const TowerBlock &w, const TowerRope &rope, TowerMatrix &x, TowerStages *stages) {
    constexpr uint32_t dim = TT_TOWER_DIM, head = TT_TOWER_HEAD_DIM, hidden = TT_TOWER_HIDDEN;
    const size_t n = x.rows;
    TowerMatrix xn = tower_norm(x, w.norm1), qkv(n, 3u * dim), q(n, dim), k(n, dim), v(n, dim);
    tower_dense(w.wqkv, xn, [&](size_t r, const uint32_t *words) {
        for (uint32_t h = 0; h < 2u * TT_TOWER_HEADS; ++h) {
            tower_rope_head(words + h * head, rope.cos.data() + r * (head / 2u), rope.sin.data() + r * (head / 2u),
                            qkv.row(r) + h * head);
        }
        std::transform(words + 2u * dim, words + 3u * dim, qkv.row(r) + 2u * dim, tower_bf16);
        std::copy_n(qkv.row(r), dim, q.row(r));
        std::copy_n(qkv.row(r) + dim, dim, k.row(r));
        std::copy_n(qkv.row(r) + 2u * dim, dim, v.row(r));
    });
    TowerMatrix o = tower_attention(q, k, v);
    tower_dense_add(w.wo, o, x);
    TowerMatrix mid = stages ? x : TowerMatrix();
    TowerMatrix xn2 = tower_norm(x, w.norm2), h(n, hidden);
    tower_dense(w.w1, xn2, [&](size_t r, const uint32_t *words) {
        for (uint32_t i = 0; i < hidden; ++i) {
            h.row(r)[i] = tower_bf16(tower_swiglu(words[i], words[hidden + i]));
        }
    });
    tower_dense_add(w.w2, h, x);
    if (stages) {
        *stages = {std::move(xn), std::move(qkv), std::move(o), std::move(mid), std::move(xn2), std::move(h)};
    }
}

// The aligner over the tower's output of a grid of n_h by n_w patches, row-major over the token grid: a token's x
// its 3 by 3 patches in turn (zeros past the grid), its hidden row through w1 and the GELU, its row through w2.
struct TowerAligned {
    TowerMatrix x, hidden, rows;
};

TowerAligned tower_align(const TowerWeights &w, const TowerMatrix &tower, uint32_t n_h, uint32_t n_w) {
    constexpr uint32_t ratio = TT_TOWER_RATIO, dim = TT_TOWER_DIM;
    const uint32_t t_h = (n_h + ratio - 1u) / ratio, t_w = (n_w + ratio - 1u) / ratio;
    TowerMatrix x(size_t(t_h) * t_w, TT_TOWER_ALIGN_IN);
    for (uint32_t t = 0; t < t_h * t_w; ++t) {
        for (uint32_t p = 0; p < ratio * ratio; ++p) {
            const uint32_t row = t / t_w * ratio + p / ratio, col = t % t_w * ratio + p % ratio;
            if (row < n_h && col < n_w) {
                std::copy_n(tower.row(size_t(row) * n_w + col), dim, x.row(t) + p * dim);
            }
        }
    }
    TowerMatrix hidden(x.rows, TT_TOWER_ROW);
    tower_dense(w.align1, x, [&](size_t r, const uint32_t *words) {
        std::transform(words, words + hidden.cols, hidden.row(r),
                       [](uint32_t word) { return tower_bf16(tower_gelu(word)); });
    });
    TowerMatrix rows = tower_dense_bf16(w.align2, hidden);
    return {std::move(x), std::move(hidden), std::move(rows)};
}

// What the proxy keeps of an image through the tower's first `blocks` blocks: the patch embed's rows, the first
// block's stages', each block's, the final norm's and the aligner's.
struct TowerRows {
    TowerMatrix embed, tower;
    TowerStages first;
    std::vector<TowerMatrix> blocks;
    TowerAligned aligned;
};

TowerRows tower_proxy(const TowerWeights &w, const TowerMatrix &patches, uint32_t n_h, uint32_t n_w, uint32_t blocks) {
    if (patches.rows != size_t(n_h) * n_w || patches.cols != TT_TOWER_PATCH_VALUES || patches.rows == 0u ||
        patches.rows > TT_TOWER_MAX_PATCHES) {
        throw std::runtime_error("tower: " + std::to_string(patches.rows) + " patches of " +
                                 std::to_string(patches.cols) + " values for a grid of " + std::to_string(n_h) +
                                 " by " + std::to_string(n_w));
    }
    TowerRows out;
    TowerMatrix x = tower_dense_bf16(w.patch, patches);
    out.embed = x;
    const TowerRope rope = tower_rope(n_h, n_w);
    for (uint32_t b = 0; b < blocks; ++b) {
        tower_block(w.blocks[b], rope, x, b ? nullptr : &out.first);
        out.blocks.push_back(x);
    }
    out.tower = tower_norm(x, w.norm);
    out.aligned = tower_align(w, out.tower, n_h, n_w);
    return out;
}

} // namespace

// An image's whole span's rows in order, BF16 [n_h (n_w + 1) + 2][5120], from the aligner's rows of its token grid
// of n_h by n_w (row-major) and the three learned rows: the start's, each grid row's with the newline's after it,
// the end's (the release's merge_image_embeddings over image_token_types).
std::vector<uint16_t> npf_tower_span(const uint16_t *rows, uint32_t n_h, uint32_t n_w, const uint16_t *start,
                                     const uint16_t *newline, const uint16_t *end) {
    constexpr size_t row = TT_TOWER_ROW;
    std::vector<uint16_t> span;
    span.reserve((size_t(n_h) * (n_w + 1u) + 2u) * row);
    span.insert(span.end(), start, start + row);
    for (uint32_t r = 0; r < n_h; ++r) {
        span.insert(span.end(), rows + size_t(r) * n_w * row, rows + size_t(r + 1u) * n_w * row);
        span.insert(span.end(), newline, newline + row);
    }
    span.insert(span.end(), end, end + row);
    return span;
}

namespace {

// The distance of rows to the reference's (dsv41_tower_distance: the model's own BF16 and float32 runs differ by a
// few far rows from block 12 on).
constexpr double tower_far_cosine = dsv41_tower_far_cosine;
using TowerDistance = Dsv41TowerDistance;

TowerDistance tower_distance(const TowerMatrix &got, const TowerMatrix &want) {
    if (got.rows != want.rows || got.cols != want.cols) {
        throw std::runtime_error("tower: rows of " + std::to_string(got.rows) + " by " + std::to_string(got.cols) +
                                 " against the reference's " + std::to_string(want.rows) + " by " +
                                 std::to_string(want.cols));
    }
    return dsv41_tower_distance(got.v.data(), want.v.data(), got.rows, got.cols);
}

void tower_print_distance(const char *what, const TowerDistance &d) {
    std::printf("npf tower proxy, %s against the reference: a row's relative error %.4f mean, %.4f worst; its cosine "
                "%.6f mean, %.6f worst, %zu of %zu rows under %.2f\n",
                what, d.mean_error, d.worst_error, d.mean_cosine, d.worst_cosine, d.far, d.rows, tower_far_cosine);
}

// A reference file's image (tools/dsv41_tower_ref.py).
struct TowerReference {
    uint32_t n_h = 0, n_w = 0, t_h = 0, t_w = 0;
    TowerMatrix patches, embed, tower, rows, span;
    std::map<uint32_t, TowerMatrix> blocks;
};

TowerReference tower_reference(const std::string &path) {
    const SafetensorsSet set(path.c_str());
    const SafetensorsTensor *grid = set.find("grid");
    if (!grid || grid->dtype != st_i32 || grid->rank != 1u || grid->shape[0] != 4u) {
        throw std::runtime_error("tower: " + path + " has no grid of 4 I32 (tools/dsv41_tower_ref.py writes it)");
    }
    int32_t g[4];
    set.read(*grid, 0u, sizeof(g), g);
    TowerReference ref;
    ref.n_h = uint32_t(g[0]);
    ref.n_w = uint32_t(g[1]);
    ref.t_h = uint32_t(g[2]);
    ref.t_w = uint32_t(g[3]);
    const uint64_t n = uint64_t(ref.n_h) * ref.n_w, tokens = uint64_t(ref.t_h) * ref.t_w;
    ref.patches = tower_tensor(set, "patches", n, TT_TOWER_PATCH_VALUES);
    ref.embed = tower_tensor(set, "x0", n, TT_TOWER_DIM);
    ref.tower = tower_tensor(set, "tower", n, TT_TOWER_DIM);
    ref.rows = tower_tensor(set, "rows", tokens, TT_TOWER_ROW);
    ref.span = tower_tensor(set, "span", uint64_t(ref.t_h) * (ref.t_w + 1u) + 2u, TT_TOWER_ROW);
    for (uint32_t b = 0; b < TT_TOWER_BLOCKS; ++b) {
        const std::string name = "block." + std::to_string(b) + ".out";
        if (set.find(name)) {
            ref.blocks[b] = tower_tensor(set, name, n, TT_TOWER_DIM);
        }
    }
    return ref;
}

// A matrix's rows as the device's records of units (npf_tower.h): a unit's chunks of 16 columns, each its rows in
// turn; the rows and the columns past the matrix's are zeros.
std::vector<uint8_t> tower_unit_records(const TowerMatrix &m) {
    constexpr size_t rows = TT_NPF_TOWER_UNIT_ROWS, chunk = TT_NPF_TOWER_CHUNK_BYTES, dim = TT_MVMUL_TILE_DIM;
    const size_t chunks = (m.cols + dim - 1u) / dim;
    std::vector<uint8_t> records(npf_tower_units(uint32_t(m.rows)) * chunks * chunk, 0u);
    uint16_t *to = (uint16_t *)records.data();
    for (size_t r = 0; r < m.rows; ++r) {
        for (size_t c = 0; c < m.cols; ++c) {
            to[((r / rows * chunks + c / dim) * rows + r % rows) * dim + c % dim] = m.row(r)[c];
        }
    }
    return records;
}

// The first `rows` rows of `cols` columns of records of units.
TowerMatrix tower_unit_rows(const std::vector<uint8_t> &records, size_t rows, size_t cols) {
    constexpr size_t unit = TT_NPF_TOWER_UNIT_ROWS, chunk = TT_NPF_TOWER_CHUNK_BYTES, dim = TT_MVMUL_TILE_DIM;
    const size_t chunks = cols / dim;
    TowerMatrix m(rows, cols);
    for (size_t r = 0; r < rows; ++r) {
        for (size_t c = 0; c < chunks; ++c) {
            std::memcpy(m.row(r) + c * dim, records.data() + (r / unit * chunks + c) * chunk + r % unit * dim * 2u,
                        dim * 2u);
        }
    }
    return m;
}

// A matrix's weights as the device's records of banks (npf_tower.h): a bank's K tiles in turn, each its 4 strips';
// the device's strip d is the matrix's strip_of(d).
template<typename Strip> std::vector<uint8_t> tower_bank_records(const TowerStrips &w, Strip strip_of) {
    constexpr size_t strips = TT_NPF_TOWER_BANK_STRIPS, tile = TT_MVMUL_BF16_A_TILE_BYTES;
    if (w.strips % strips) {
        throw std::runtime_error("tower: a matrix of " + std::to_string(w.strips) + " strips is not whole banks");
    }
    std::vector<uint8_t> records(w.tiles.size());
    for (size_t d = 0; d < w.strips; ++d) {
        for (size_t k = 0; k < w.k_tiles; ++k) {
            std::memcpy(records.data() + ((d / strips * w.k_tiles + k) * strips + d % strips) * tile,
                        w.strip(uint32_t(strip_of(uint32_t(d)))) + k * tile, tile);
        }
    }
    return records;
}

// A dense matrix's K tiles of x, and a bank's record's bytes.
uint32_t tower_x_tiles(const TowerStrips &w) {
    return w.k_tiles - (w.bias ? 1u : 0u);
}

uint32_t tower_bank_bytes(const TowerStrips &w) {
    return w.k_tiles * TT_NPF_TOWER_K_TILE_BYTES;
}

// A tile's L1 for the tower's jobs: its launch's job's cycles, a launch's turn counts (the first tile's are every
// tile's), each of its stages' cycles, its table of stages (TtNpfTowerProgramJob) and its work.
constexpr uint32_t tower_most_stages = 8u * TT_TOWER_BLOCKS + 8u;
constexpr uint32_t tower_cycles_at = TT_EP32_INPUT_ADDR, tower_turns_at = tower_cycles_at + 64u,
                   tower_stage_cycles_at = tower_turns_at + (tower_most_stages * 4u + 63u) / 64u * 64u,
                   tower_table_at = tower_stage_cycles_at + tower_most_stages * 16u,
                   tower_work_at = tower_table_at + tower_most_stages * TT_NPF_TOWER_ENTRY_BYTES;
static_assert(tower_work_at % 64u == 0u &&
              tower_work_at +
                      std::max({npf_tower_dense_work_bytes, npf_tower_gather_work_bytes, npf_tower_norm_work_bytes,
                                npf_tower_keys_work_bytes, npf_tower_attn_work_bytes}) <=
                  TT_EP32_OUTPUT_END);

// A stage of an image's: its name and its jobs, a tile each.
struct TowerStage {
    std::string name;
    uint32_t jobs;
};

// The chip a tower runs on: its tiles and their clock, and whether an image's stages go in one launch (a tile's in
// its table, each after its turn) or a launch each. Its DRAM is taken an array after another from the channels'
// start (`stored` the bytes the host wrote there). What its launches took: the host's seconds loading them and from
// their tiles' starts to their last results, the longest tile's cycles of one launch, and by a stage's name the
// stages' longest tiles' cycles together.
struct TowerChip {
    TtSimApi &api;
    size_t chip;
    std::vector<TensixWorker> workers;
    double mhz;
    bool program;
    uint64_t next = 0, stored = 0;
    double loading = 0, running = 0;
    uint32_t launches = 0;
    uint64_t longest = 0;
    std::vector<TowerStage> pending = {};
    std::vector<std::vector<uint8_t>> tables = {};
    std::vector<std::vector<uint32_t>> stage_of = {};
    std::vector<std::pair<std::string, uint64_t>> stages = {};
};

void tower_count(TowerChip &c, const std::string &stage, uint64_t cycles) {
    const auto at = std::find_if(c.stages.begin(), c.stages.end(), [&](const auto &s) { return s.first == stage; });
    if (at == c.stages.end()) {
        c.stages.push_back({stage, cycles});
        return;
    }
    at->second += cycles;
}

// An array of `records` records of `bytes` in the chip's DRAM (record i in channel i mod 8), 1 MB aligned.
uint32_t tower_take(TowerChip &c, uint64_t records, uint64_t bytes) {
    const uint64_t addr = c.next;
    c.next = (addr + (records + 7u) / 8u * bytes + 0xFFFFFu) & ~uint64_t(0xFFFFFu);
    if (c.next > UINT32_MAX) {
        throw std::runtime_error("tower: the arrays pass 4 GB of a DRAM channel");
    }
    return uint32_t(addr);
}

uint32_t tower_store(TowerChip &c, const std::vector<uint8_t> &records, uint64_t bytes) {
    const uint32_t addr = tower_take(c, records.size() / bytes, bytes);
    npf_write_records(c.api, c.chip, addr, records, uint32_t(bytes));
    c.stored += records.size();
    return addr;
}

// The weights in the chip's DRAM: a matrix its banks, a norm's weights a record.
struct TowerBlockDram {
    uint32_t norm1, wqkv, wo, norm2, w1, w2;
};

struct TowerDram {
    uint32_t patch = 0, norm = 0, align1 = 0, align2 = 0;
    std::vector<TowerBlockDram> blocks;
};

// A block's first MLP matrix has a bank's first two strips a gate's and its last two the same columns' up.
uint32_t tower_swiglu_strip(uint32_t d) {
    const uint32_t pair = d / 4u * 2u + d % 2u;
    return d % 4u < 2u ? pair : TT_TOWER_HIDDEN / TT_MVMUL_TILE_DIM + pair;
}

TowerDram tower_load(TowerChip &c, const TowerWeights &w, uint32_t blocks) {
    const auto same = [](uint32_t d) { return d; };
    const auto banks = [&](const TowerStrips &m, auto strip_of) {
        return tower_store(c, tower_bank_records(m, strip_of), tower_bank_bytes(m));
    };
    const auto row = [&](const TowerMatrix &m) {
        const uint8_t *bytes = (const uint8_t *)m.v.data();
        return tower_store(c, std::vector<uint8_t>(bytes, bytes + m.v.size() * 2u), TT_NPF_TOWER_PATCH_BYTES);
    };
    TowerDram dram;
    dram.patch = banks(w.patch, same);
    for (uint32_t b = 0; b < blocks; ++b) {
        const TowerBlock &block = w.blocks[b];
        dram.blocks.push_back({row(block.norm1), banks(block.wqkv, same), banks(block.wo, same), row(block.norm2),
                               banks(block.w1, tower_swiglu_strip), banks(block.w2, same)});
    }
    dram.norm = row(w.norm);
    dram.align1 = banks(w.align1, same);
    dram.align2 = banks(w.align2, same);
    return dram;
}

// The loaded tiles' jobs, loaded since `begin`, run together; each tile's job's cycles.
std::vector<uint32_t> tower_run(TowerChip &c, const std::vector<uint32_t> &nonces,
                                std::chrono::steady_clock::time_point begin) {
    std::vector<uint32_t> coords, cycles(nonces.size());
    for (size_t i = 0; i < nonces.size(); ++i) {
        coords.push_back(c.workers[i].coord);
    }
    c.loading += seconds_since(begin, std::chrono::steady_clock::now());
    c.running += npf_run_tiles(c.api, c.chip, coords, nonces, c.mhz, std::chrono::seconds(300), [] {});
    ++c.launches;
    for (size_t i = 0; i < coords.size(); ++i) {
        read_tile_bytes(c.api, c.chip, coords[i], tower_cycles_at, &cycles[i], sizeof(uint32_t));
    }
    return cycles;
}

// A stage `stage`, its jobs a tile each. Launched together and waited for; or, in an image's one launch, each put
// in its tile's table, to wait for the stage before's jobs' count at the first tile and to add to its own stage's.
template<typename Job> void tower_launch(TowerChip &c, const std::string &stage, std::vector<Job> jobs) {
    const uint32_t s = uint32_t(c.pending.size()), home = c.workers.front().coord;
    const uint8_t zeros[64] = {};
    const auto begin = std::chrono::steady_clock::now();
    if (c.program && s == tower_most_stages) {
        throw std::runtime_error("tower: an image of more than " + std::to_string(s) + " stages");
    }
    c.tables.resize(c.workers.size());
    c.stage_of.resize(c.workers.size());
    std::vector<uint32_t> nonces;
    for (size_t i = 0; i < jobs.size(); ++i) {
        Job &job = jobs[i];
        job.work_addr = tower_work_at;
        // Writes go through a channel's first endpoint and reads through one of its other two: an endpoint serves
        // one kind (tt_npf.cpp's npf_read_coord).
        for (uint32_t channel = 0; channel < TT_BH_DRAM_CHANNELS; ++channel) {
            job.read[channel] = dram_endpoint(channel, 1u + uint32_t(i % 2u)).coord;
            job.write[channel] = dram_endpoint(channel, 0u).coord;
        }
        if (c.program) {
            job.cycles_addr = tower_stage_cycles_at + uint32_t(c.stage_of[i].size()) * 16u;
            job.turn = {s ? home : 0u, tower_turns_at + (s ? s - 1u : 0u) * 4u, s ? c.pending[s - 1u].jobs : 0u, home,
                        tower_turns_at + s * 4u};
            std::vector<uint8_t> entry(TT_NPF_TOWER_ENTRY_BYTES, 0u);
            std::memcpy(entry.data(), &job, sizeof(job));
            c.tables[i].insert(c.tables[i].end(), entry.begin(), entry.end());
            c.stage_of[i].push_back(s);
            continue;
        }
        job.nonce = ep32_nonce();
        job.cycles_addr = tower_cycles_at;
        write_tile_bytes(c.api, c.chip, c.workers[i].coord, tower_cycles_at, zeros, sizeof(zeros));
        load_ep32_job(c.api, c.chip, c.workers[i].coord, job);
        nonces.push_back(job.nonce);
    }
    c.pending.push_back({stage, uint32_t(jobs.size())});
    if (c.program) {
        return;
    }
    const std::vector<uint32_t> cycles = tower_run(c, nonces, begin);
    tower_count(c, stage, *std::max_element(cycles.begin(), cycles.end()));
}

// A tile's cycles of a launch of `seconds` on the host's clock: its clock is 32 bits of cycles (3.2 s at 1,350 MHz)
// and its last stage is in the image's last block, so the host's clock gives a longer launch's wraps.
uint64_t tower_unwrapped(uint32_t cycles, double seconds, double mhz) {
    const double wraps = std::round((seconds * mhz * 1e6 - double(cycles)) / 4294967296.0);
    return uint64_t(cycles) + (uint64_t(std::max(wraps, 0.0)) << 32);
}

// An image's stages in one launch, if they were kept for one: each tile's table and its job over it.
void tower_flush(TowerChip &c) {
    if (!c.program) {
        return;
    }
    const auto begin = std::chrono::steady_clock::now();
    const std::vector<uint8_t> zeros(tower_table_at - tower_cycles_at, 0u);
    std::vector<uint32_t> nonces;
    for (size_t t = 0; t < c.tables.size() && !c.tables[t].empty(); ++t) {
        const uint32_t coord = c.workers[t].coord;
        TtNpfTowerProgramJob job{};
        job.nonce = ep32_nonce();
        job.kind = TT_EP32_KIND_NPF_TOWER_PROGRAM;
        job.count = uint32_t(c.stage_of[t].size());
        job.table_addr = tower_table_at;
        job.cycles_addr = tower_cycles_at;
        write_tile_bytes(c.api, c.chip, coord, tower_cycles_at, zeros.data(), zeros.size());
        write_tile_bytes(c.api, c.chip, coord, tower_table_at, c.tables[t].data(), c.tables[t].size());
        load_ep32_job(c.api, c.chip, coord, job);
        nonces.push_back(job.nonce);
    }
    const double before = c.running;
    for (uint32_t total : tower_run(c, nonces, begin)) {
        c.longest = std::max(c.longest, tower_unwrapped(total, c.running - before, c.mhz));
    }
    std::vector<uint32_t> longest(c.pending.size());
    for (size_t t = 0; t < nonces.size(); ++t) {
        std::vector<uint32_t> cycles(c.stage_of[t].size() * 4u);
        read_tile_bytes(c.api, c.chip, c.workers[t].coord, tower_stage_cycles_at, cycles.data(), cycles.size() * 4u);
        for (size_t e = 0; e < c.stage_of[t].size(); ++e) {
            longest[c.stage_of[t][e]] = std::max(longest[c.stage_of[t][e]], cycles[e * 4u]);
        }
    }
    for (size_t s = 0; s < longest.size(); ++s) {
        tower_count(c, c.pending[s].name, longest[s]);
    }
}

// A stage's work over the chip's tiles: a tile a run of units against a run of each unit's parts (a matrix's banks,
// the heads). With more tiles than units a unit's parts are split over as many tiles as go round.
struct TowerPiece {
    uint32_t first_unit, units, first_part, parts;
};

std::vector<TowerPiece> tower_pieces(const TowerChip &c, uint32_t units, uint32_t parts) {
    const uint32_t tiles = uint32_t(c.workers.size());
    std::vector<TowerPiece> pieces;
    for (uint32_t t = 0; units >= tiles && t < tiles; ++t) {
        pieces.push_back({units * t / tiles, units * (t + 1u) / tiles - units * t / tiles, 0u, parts});
    }
    const uint32_t split = units < tiles ? std::min(parts, tiles / units) : 0u;
    for (uint32_t i = 0; i < units * split; ++i) {
        const uint32_t p = i % split;
        pieces.push_back({i / split, 1u, parts * p / split, parts * (p + 1u) / split - parts * p / split});
    }
    return pieces;
}

// Stage `stage`: `units` units of rows at `x` through the matrix whose banks are at `w_addr`, with `flags`, to the
// units' records at `out` of out_unit_bytes.
void tower_dense_stage(TowerChip &c, const std::string &stage, uint32_t units, const TowerStrips &w, uint32_t flags,
                       uint32_t x, uint32_t w_addr, uint32_t out, uint32_t out_unit_bytes, uint32_t rope) {
    std::vector<TtNpfTowerDenseJob> jobs;
    for (const TowerPiece &piece : tower_pieces(c, units, w.strips / TT_NPF_TOWER_BANK_STRIPS)) {
        TtNpfTowerDenseJob job{};
        job.kind = TT_EP32_KIND_NPF_TOWER_DENSE;
        job.first_unit = piece.first_unit;
        job.units = piece.units;
        job.first_bank = piece.first_part;
        job.banks = piece.parts;
        job.k_tiles = tower_x_tiles(w);
        job.flags = flags | (w.bias ? TT_NPF_TOWER_BIAS : 0u);
        job.x_addr = x;
        job.w_addr = w_addr;
        job.out_addr = out;
        job.out_unit_bytes = out_unit_bytes;
        job.rope_addr = rope;
        job.rope_banks = flags & TT_NPF_TOWER_ROPE ? 2u * TT_TOWER_HEADS : 0u;
        jobs.push_back(job);
    }
    tower_launch(c, stage, jobs);
}

void tower_norm_stage(TowerChip &c, uint32_t units, uint32_t flags, uint32_t x, uint32_t w_addr, uint32_t out) {
    std::vector<TtNpfTowerNormJob> jobs;
    for (const TowerPiece &piece : tower_pieces(c, units, 1u)) {
        TtNpfTowerNormJob job{};
        job.kind = TT_EP32_KIND_NPF_TOWER_NORM;
        job.first_unit = piece.first_unit;
        job.units = piece.units;
        job.flags = flags;
        job.x_addr = x;
        job.w_addr = w_addr;
        job.out_addr = out;
        jobs.push_back(job);
    }
    tower_launch(c, "norm", jobs);
}

// An image's arrays in the chip's DRAM, a unit of rows a record but for the tower's output, a patch a record; and
// the aligner's of its tokens.
struct TowerImage {
    uint32_t rows, units, patches, rope, stream, xn, qkv, keys, values, o, hidden, f;
    uint32_t tokens, token_units, x, aligner_hidden, aligner_rows;
};

void tower_keys_stage(TowerChip &c, const TowerImage &image) {
    std::vector<TtNpfTowerKeysJob> jobs;
    for (const TowerPiece &piece : tower_pieces(c, image.units, 1u)) {
        TtNpfTowerKeysJob job{};
        job.kind = TT_EP32_KIND_NPF_TOWER_KEYS;
        job.first_unit = piece.first_unit;
        job.units = piece.units;
        job.keys = image.rows;
        job.qkv_addr = image.qkv;
        job.keys_addr = image.keys;
        job.values_addr = image.values;
        jobs.push_back(job);
    }
    tower_launch(c, "keys", jobs);
}

void tower_attn_stage(TowerChip &c, const TowerImage &image) {
    std::vector<TtNpfTowerAttnJob> jobs;
    for (const TowerPiece &piece : tower_pieces(c, image.units, TT_TOWER_HEADS)) {
        TtNpfTowerAttnJob job{};
        job.kind = TT_EP32_KIND_NPF_TOWER_ATTN;
        job.first_unit = piece.first_unit;
        job.units = piece.units;
        job.first_head = piece.first_part;
        job.heads = piece.parts;
        job.key_units = image.units;
        job.qkv_addr = image.qkv;
        job.keys_addr = image.keys;
        job.values_addr = image.values;
        job.out_addr = image.o;
        jobs.push_back(job);
    }
    tower_launch(c, "attention", jobs);
}

// The aligner's x of an image's tokens, a grid t_w wide over n_h by n_w patches.
void tower_gather_stage(TowerChip &c, const TowerImage &image, uint32_t t_w, uint32_t n_h, uint32_t n_w) {
    std::vector<TtNpfTowerGatherJob> jobs;
    for (const TowerPiece &piece : tower_pieces(c, image.token_units, 1u)) {
        TtNpfTowerGatherJob job{};
        job.kind = TT_EP32_KIND_NPF_TOWER_GATHER;
        job.first_unit = piece.first_unit;
        job.units = piece.units;
        job.tokens = image.tokens;
        job.t_w = t_w;
        job.n_h = n_h;
        job.n_w = n_w;
        job.f_addr = image.f;
        job.x_addr = image.x;
        jobs.push_back(job);
    }
    tower_launch(c, "aligner gather", jobs);
}

// The stages of the device's held against the proxy's rows, and those that differed.
struct TowerChecks {
    uint32_t stages = 0;
    std::string bad;
};

void tower_check_rows(TowerChecks &checks, const std::string &stage, const TowerMatrix &got, const TowerMatrix &want) {
    size_t differing = 0;
    for (size_t r = 0; r < want.rows; ++r) {
        differing += std::memcmp(got.row(r), want.row(r), want.cols * 2u) != 0;
    }
    ++checks.stages;
    if (differing) {
        checks.bad += (checks.bad.empty() ? "" : ", ") + stage + " (" + std::to_string(differing) + " of " +
                      std::to_string(want.rows) + " rows)";
    }
}

// The units' records at `addr` against the proxy's rows `want`.
void tower_check(TowerChecks &checks, TowerChip &c, const std::string &stage, uint32_t addr, const TowerMatrix &want) {
    const uint32_t bytes = uint32_t(want.cols / TT_MVMUL_TILE_DIM) * TT_NPF_TOWER_CHUNK_BYTES;
    const std::vector<uint8_t> records =
        npf_read_records(c.api, c.chip, addr, npf_tower_units(uint32_t(want.rows)), bytes);
    tower_check_rows(checks, stage, tower_unit_rows(records, want.rows, want.cols), want);
}

// An image through the tower's first `blocks` blocks, its final norm and the aligner on the chip, what the stages
// leave in DRAM held against the proxy's rows: the tower's rows and the aligner's x, hidden rows and rows; with a
// launch a stage also, as they go, the patch embed, the first block's stages and every block.
TowerChecks tower_device(TowerChip &c, const TowerWeights &w, const TowerDram &dram, const TowerMatrix &patches,
                         uint32_t n_h, uint32_t n_w, uint32_t blocks, const TowerRows &proxy) {
    constexpr uint32_t stream = TT_NPF_TOWER_STREAM_BYTES, chunk = TT_NPF_TOWER_CHUNK_BYTES, ratio = TT_TOWER_RATIO;
    constexpr uint32_t half = TT_TOWER_HEAD_DIM / 2u, hidden_bytes = TT_TOWER_HIDDEN / TT_MVMUL_TILE_DIM * chunk;
    constexpr uint32_t x_bytes = TT_TOWER_ALIGN_IN / 16u * chunk, row_bytes = TT_TOWER_ROW / 16u * chunk;
    const uint32_t t_w = (n_w + ratio - 1u) / ratio;
    const TowerRope rope = tower_rope(n_h, n_w);
    TowerImage image{};
    image.rows = uint32_t(patches.rows);
    image.units = npf_tower_units(image.rows);
    image.tokens = (n_h + ratio - 1u) / ratio * t_w;
    image.token_units = npf_tower_units(image.tokens);
    if (image.tokens > TT_TOWER_MAX_TOKENS) {
        throw std::runtime_error("tower: an image of " + std::to_string(image.tokens) + " tokens, more than " +
                                 std::to_string(TT_TOWER_MAX_TOKENS));
    }
    std::vector<uint8_t> angles(size_t(image.units) * TT_NPF_TOWER_ROPE_BYTES, 0u);
    for (size_t p = 0; p < patches.rows; ++p) {
        std::memcpy(angles.data() + p * 2u * half * 4u, rope.cos.data() + p * half, half * 4u);
        std::memcpy(angles.data() + (p * 2u + 1u) * half * 4u, rope.sin.data() + p * half, half * 4u);
    }
    image.patches = tower_store(c, tower_unit_records(patches), uint64_t(tower_x_tiles(w.patch)) * chunk);
    image.rope = tower_store(c, angles, TT_NPF_TOWER_ROPE_BYTES);
    image.stream = tower_take(c, image.units, stream);
    image.xn = tower_take(c, image.units, stream);
    image.qkv = tower_take(c, image.units, TT_NPF_TOWER_QKV_BYTES);
    image.keys = tower_take(c, image.units, TT_NPF_TOWER_KEYS_BYTES);
    image.values = tower_take(c, image.units, TT_NPF_TOWER_VALUES_BYTES);
    image.o = tower_take(c, image.units, stream);
    image.hidden = tower_take(c, image.units, hidden_bytes);
    image.f = tower_take(c, image.rows, TT_NPF_TOWER_PATCH_BYTES);
    image.x = tower_take(c, image.token_units, x_bytes);
    image.aligner_hidden = tower_take(c, image.token_units, row_bytes);
    image.aligner_rows = tower_take(c, image.token_units, row_bytes);
    TowerChecks checks;
    const auto check = [&](const std::string &stage, uint32_t addr, const TowerMatrix &want) {
        if (!c.program) {
            tower_check(checks, c, stage, addr, want);
        }
    };
    tower_dense_stage(c, "patch embed", image.units, w.patch, 0u, image.patches, dram.patch, image.stream, stream, 0u);
    check("the patch embed", image.stream, proxy.embed);
    for (uint32_t b = 0; b < blocks; ++b) {
        const TowerBlock &block = w.blocks[b];
        const TowerBlockDram &at = dram.blocks[b];
        const auto first = [&](const char *stage, uint32_t addr, const TowerMatrix &want) {
            if (b == 0u) {
                check(std::string("block 0's ") + stage, addr, want);
            }
        };
        tower_norm_stage(c, image.units, 0u, image.stream, at.norm1, image.xn);
        first("first norm", image.xn, proxy.first.xn1);
        tower_dense_stage(c, "wqkv", image.units, block.wqkv, TT_NPF_TOWER_ROPE, image.xn, at.wqkv, image.qkv,
                          TT_NPF_TOWER_QKV_BYTES, image.rope);
        first("q, k and v", image.qkv, proxy.first.qkv);
        tower_keys_stage(c, image);
        tower_attn_stage(c, image);
        first("attention", image.o, proxy.first.o);
        tower_dense_stage(c, "wo", image.units, block.wo, TT_NPF_TOWER_ADD, image.o, at.wo, image.stream, stream, 0u);
        first("stream after the attention", image.stream, proxy.first.mid);
        tower_norm_stage(c, image.units, 0u, image.stream, at.norm2, image.xn);
        first("second norm", image.xn, proxy.first.xn2);
        tower_dense_stage(c, "w1", image.units, block.w1, TT_NPF_TOWER_SWIGLU, image.xn, at.w1, image.hidden,
                          hidden_bytes, 0u);
        first("hidden rows", image.hidden, proxy.first.hidden);
        tower_dense_stage(c, "w2", image.units, block.w2, TT_NPF_TOWER_ADD, image.hidden, at.w2, image.stream, stream,
                          0u);
        check("block " + std::to_string(b), image.stream, proxy.blocks[b]);
    }
    tower_norm_stage(c, image.units, TT_NPF_TOWER_NORM_ROWS, image.stream, dram.norm, image.f);
    tower_gather_stage(c, image, t_w, n_h, n_w);
    tower_dense_stage(c, "aligner w1", image.token_units, w.align1, TT_NPF_TOWER_GELU, image.x, dram.align1,
                      image.aligner_hidden, row_bytes, 0u);
    tower_dense_stage(c, "aligner w2", image.token_units, w.align2, 0u, image.aligner_hidden, dram.align2,
                      image.aligner_rows, row_bytes, 0u);
    tower_flush(c);
    TowerMatrix tower(patches.rows, TT_TOWER_DIM);
    const std::vector<uint8_t> f = npf_read_records(c.api, c.chip, image.f, image.rows, TT_NPF_TOWER_PATCH_BYTES);
    std::memcpy(tower.v.data(), f.data(), tower.v.size() * 2u);
    tower_check_rows(checks, "the final norm", tower, proxy.tower);
    tower_check(checks, c, "the aligner's x", image.x, proxy.aligned.x);
    tower_check(checks, c, "the aligner's hidden rows", image.aligner_hidden, proxy.aligned.hidden);
    tower_check(checks, c, "the aligner's rows", image.aligner_rows, proxy.aligned.rows);
    return checks;
}

// The stages' cycles by name, in ms.
std::string tower_stage_ms(const TowerChip &c) {
    std::string stages;
    for (const auto &[stage, cycles] : c.stages) {
        char text[64];
        std::snprintf(text, sizeof(text), "%s%s %.1f", stages.empty() ? "" : ", ", stage.c_str(),
                      double(cycles) / c.mhz / 1e3);
        stages += text;
    }
    return stages;
}

} // namespace

// The proxy over a reference image (`reference`, tools/dsv41_tower_ref.py's file) with the release's tensors at
// `weights` (the checkpoint, or the tower's tensors in one file): its distance to the release's rows after the
// patch embed, a few blocks, the final norm and the aligner, the aligner's alone over the reference's tower, and
// the span's rows as the host assembles them against the release's. With `api` the tower's first `blocks` blocks,
// its final norm and the aligner then run on `chip` against the proxy's rows of as many blocks (the release's rows
// are of all TT_TOWER_BLOCKS: fewer leave the proxy's distance out), twice: a launch a stage with every stage's rows
// checked, then the image in one launch.
void npf_tower_bench(TtSimApi *api, size_t chip, const std::string &weights, const std::string &reference,
                     uint32_t blocks) {
    if (blocks == 0u || blocks > TT_TOWER_BLOCKS) {
        throw std::runtime_error("tower: " + std::to_string(blocks) + " blocks of " + std::to_string(TT_TOWER_BLOCKS));
    }
    const TowerReference ref = tower_reference(reference);
    const TowerWeights w = tower_weights(weights);
    const auto begin = std::chrono::steady_clock::now();
    const TowerRows proxy = tower_proxy(w, ref.patches, ref.n_h, ref.n_w, blocks);
    const double seconds = seconds_since(begin, std::chrono::steady_clock::now());
    char distance[256] = "the proxy's distance to the reference is of all the blocks";
    if (blocks == TT_TOWER_BLOCKS) {
        tower_print_distance("the patch embed", tower_distance(proxy.embed, ref.embed));
        for (const auto &[b, rows] : ref.blocks) {
            tower_print_distance(("block " + std::to_string(b)).c_str(), tower_distance(proxy.blocks[b], rows));
        }
        tower_print_distance("the final norm", tower_distance(proxy.tower, ref.tower));
        tower_print_distance("the aligner over the reference's tower",
                             tower_distance(tower_align(w, ref.tower, ref.n_h, ref.n_w).rows, ref.rows));
        const TowerDistance rows = tower_distance(proxy.aligned.rows, ref.rows);
        tower_print_distance("the aligner's rows", rows);
        std::snprintf(distance, sizeof(distance),
                      "the proxy's rows against the reference: relative error %.4f mean, %.4f worst, cosine %.6f "
                      "mean, %.6f worst",
                      rows.mean_error, rows.worst_error, rows.mean_cosine, rows.worst_cosine);
    }
    const std::vector<uint16_t> span = npf_tower_span(ref.rows.v.data(), ref.t_h, ref.t_w, w.image_start.v.data(),
                                                      w.image_newline.v.data(), w.image_end.v.data());
    if (span != ref.span.v) {
        throw std::runtime_error("tower: the span assembled from the reference's rows is not the reference's span");
    }
    if (!api) {
        std::printf("npf tower: %zu patches (%u by %u), %zu span tokens, the proxy %.1f s on the host; %s; the "
                    "span's assembly is the release's\n",
                    ref.patches.rows, ref.n_h, ref.n_w, ref.span.rows, seconds, distance);
        return;
    }
    TowerChip staged{*api, chip, chip_workers(*api, chip), 0.0, false};
    for (const TensixWorker &worker : staged.workers) {
        hold_ep32_worker(staged.api, staged.chip, worker.coord);
    }
    staged.mhz = tile_clock_mhz(staged.api, staged.chip, staged.workers.front().coord);
    const auto loading = std::chrono::steady_clock::now();
    const TowerDram dram = tower_load(staged, w, blocks);
    const double loaded = seconds_since(loading, std::chrono::steady_clock::now());
    const uint64_t weights_bytes = staged.stored;
    const TowerChecks checks = tower_device(staged, w, dram, ref.patches, ref.n_h, ref.n_w, blocks, proxy);
    TowerChip whole{*api, chip, staged.workers, staged.mhz, true};
    whole.next = staged.next;
    const TowerChecks last = tower_device(whole, w, dram, ref.patches, ref.n_h, ref.n_w, blocks, proxy);
    std::printf("npf tower stages, the stages' longest tiles' cycles together in ms at %.0f MHz, in one launch: %s; "
                "a launch a stage: %s (on the host's clock %.2f s loading its %u launches and %.2f s from their "
                "starts to their last results)\n",
                whole.mhz, tower_stage_ms(whole).c_str(), tower_stage_ms(staged).c_str(), staged.loading,
                staged.launches, staged.running);
    const bool exact = checks.bad.empty() && last.bad.empty();
    std::printf("npf tower: %zu patches (%u by %u), %zu span tokens, %u blocks, the final norm and the aligner on "
                "chip %zu, %zu tiles: one launch of %zu stages, %.3f s an image on the host's clock from the tiles' "
                "start to their last result (%.2f s loading their tables before), the longest tile %.3f s by its "
                "own clock at %.0f MHz; %s (the tower's rows and the aligner's of the one launch, %u stages' of a "
                "launch a stage before it); the weights' %.2f GB to DRAM in %.1f s; %s; the span's assembly is the "
                "release's\n",
                ref.patches.rows, ref.n_h, ref.n_w, ref.span.rows, blocks, chip, whole.workers.size(),
                whole.pending.size(), whole.running, whole.loading, double(whole.longest) / whole.mhz / 1e6, whole.mhz,
                exact ? "every row bit-exact with the proxy" : "rows differ from the proxy", checks.stages,
                double(weights_bytes) / 1e9, loaded, distance);
    if (!exact) {
        throw std::runtime_error("tower: the device's rows differ from the proxy's: a launch a stage at [" +
                                 checks.bad + "], one launch at [" + last.bad + "]");
    }
}

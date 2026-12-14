// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// The host image tower's kernels (dsv41_tower_kernels.h). DSV41_TOWER_LANES is 16 (AVX-512 with BF16 dot products,
// measured 117 G multiply-adds a second a core of an EPYC 9354P against 59 for FP32 fused multiply-adds) or 1 (the
// model). Everything below the lane type is written once for both.

#include "vision/dsv41_tower_kernels.h"

#include <bit>
#include <cmath>
#include <cstring>

#if DSV41_TOWER_LANES == 16
#include <immintrin.h>
#elif DSV41_TOWER_LANES != 1
#error "DSV41_TOWER_LANES is 16 or 1"
#endif

namespace {

constexpr size_t lanes = DSV41_TOWER_LANES;
constexpr size_t group = dsv41_tower_group;
constexpr size_t group_vectors = group / lanes;
constexpr size_t fast_rows = 6;

#if DSV41_TOWER_LANES == 16

using F = __m512;

inline F splat(float v) {
    return _mm512_set1_ps(v);
}
inline F load(const float *p) {
    return _mm512_loadu_ps(p);
}
inline void store(float *p, F v) {
    _mm512_storeu_ps(p, v);
}
inline F load_bf16(const uint16_t *p) {
    return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)p)), 16));
}
inline void store_bf16(uint16_t *p, F v) {
    const __m512i bits = _mm512_castps_si512(v);
    const __m512i odd = _mm512_and_si512(_mm512_srli_epi32(bits, 16), _mm512_set1_epi32(1));
    const __m512i rounded = _mm512_add_epi32(_mm512_add_epi32(bits, _mm512_set1_epi32(0x7FFF)), odd);
    _mm256_storeu_si256((__m256i *)p, _mm512_cvtepi32_epi16(_mm512_srli_epi32(rounded, 16)));
}
inline F add(F a, F b) {
    return _mm512_add_ps(a, b);
}
inline F sub(F a, F b) {
    return _mm512_sub_ps(a, b);
}
inline F mul(F a, F b) {
    return _mm512_mul_ps(a, b);
}
inline F div(F a, F b) {
    return _mm512_div_ps(a, b);
}
// a b + c and c - a b, fused.
inline F fma(F a, F b, F c) {
    return _mm512_fmadd_ps(a, b, c);
}
inline F fnma(F a, F b, F c) {
    return _mm512_fnmadd_ps(a, b, c);
}
inline F larger(F a, F b) {
    return _mm512_max_ps(a, b);
}
inline F abs(F a) {
    return _mm512_abs_ps(a);
}
inline F nearest(F a) {
    return _mm512_roundscale_ps(a, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
}
// a 2^n, n whole.
inline F scale2(F a, F n) {
    return _mm512_scalef_ps(a, n);
}
// Where a < b, `under`; else `other`.
inline F where_less(F a, F b, F under, F other) {
    return _mm512_mask_blend_ps(_mm512_cmp_ps_mask(a, b, _CMP_LT_OQ), other, under);
}
// acc and a vector's pairs of a row of w against the pair of x at `x`.
inline F dot_pair(F acc, const uint16_t *w, const uint16_t *x) {
    uint32_t pair;
    std::memcpy(&pair, x, sizeof(pair));
    return _mm512_dpbf16_ps(acc, (__m512bh)_mm512_loadu_si512(w), (__m512bh)_mm512_set1_epi32(int32_t(pair)));
}
// acc and a vector's pairs of a against those of b.
inline F dot_pairs(F acc, const uint16_t *a, const uint16_t *b) {
    return _mm512_dpbf16_ps(acc, (__m512bh)_mm512_loadu_si512(a), (__m512bh)_mm512_loadu_si512(b));
}

#else

using F = float;

inline float bf16_value(uint16_t v) {
    return std::bit_cast<float>(uint32_t(v) << 16);
}
// vdpbf16ps takes a subnormal as zero and gives none.
inline float flushed(float v) {
    return std::fpclassify(v) == FP_SUBNORMAL ? std::copysign(0.0f, v) : v;
}
inline F splat(float v) {
    return v;
}
inline F load(const float *p) {
    return *p;
}
inline void store(float *p, F v) {
    *p = v;
}
inline F load_bf16(const uint16_t *p) {
    return bf16_value(*p);
}
inline void store_bf16(uint16_t *p, F v) {
    const uint32_t bits = std::bit_cast<uint32_t>(v);
    *p = uint16_t((bits + 0x7FFFu + (bits >> 16 & 1u)) >> 16);
}
inline F add(F a, F b) {
    return a + b;
}
inline F sub(F a, F b) {
    return a - b;
}
inline F mul(F a, F b) {
    return a * b;
}
inline F div(F a, F b) {
    return a / b;
}
inline F fma(F a, F b, F c) {
    return std::fma(a, b, c);
}
inline F fnma(F a, F b, F c) {
    return std::fma(-a, b, c);
}
inline F larger(F a, F b) {
    return a > b ? a : b;
}
inline F abs(F a) {
    return std::fabs(a);
}
inline F nearest(F a) {
    return std::nearbyintf(a);
}
inline F scale2(F a, F n) {
    return std::ldexp(a, int(n));
}
inline F where_less(F a, F b, F under, F other) {
    return a < b ? under : other;
}
inline F dot_step(F acc, uint16_t a0, uint16_t b0, uint16_t a1, uint16_t b1) {
    const F odd = flushed(std::fma(flushed(bf16_value(a1)), flushed(bf16_value(b1)), acc));
    return flushed(std::fma(flushed(bf16_value(a0)), flushed(bf16_value(b0)), odd));
}
inline F dot_pair(F acc, const uint16_t *w, const uint16_t *x) {
    return dot_step(acc, w[0], x[0], w[1], x[1]);
}
inline F dot_pairs(F acc, const uint16_t *a, const uint16_t *b) {
    return dot_step(acc, a[0], b[0], a[1], b[1]);
}

#endif

// exp(x) of x at most 0: 2^n times a polynomial of the rest, n the nearest whole of x / ln 2; zero under -86, so
// no result is subnormal.
inline F exp_negative(F x) {
    const F held = larger(x, splat(-87.0f));
    const F n = nearest(mul(held, splat(1.44269504088896341f)));
    const F r = fnma(n, splat(-2.12194440e-4f), fnma(n, splat(0.693359375f), held));
    F p = splat(1.9875691500e-4f);
    p = fma(p, r, splat(1.3981999507e-3f));
    p = fma(p, r, splat(8.3334519073e-3f));
    p = fma(p, r, splat(4.1665795894e-2f));
    p = fma(p, r, splat(1.6666665459e-1f));
    p = fma(p, r, splat(5.0000001201e-1f));
    p = add(fma(mul(p, r), r, r), splat(1.0f));
    return where_less(x, splat(-86.0f), splat(0.0f), scale2(p, n));
}

// The loops over a row's vectors and over the fast path's rows are unrolled whole, so the sums stay in registers
// (24 of them at 16 lanes); GCC unrolls no loop of more than 16 turns by itself.
#if DSV41_TOWER_LANES == 16
#define DSV41_TOWER_UNROLL _Pragma("GCC unroll 8")
#else
#define DSV41_TOWER_UNROLL
#endif

template<size_t Rows>
void dot_rows(const uint16_t *x, size_t stride, const uint16_t *w, size_t pairs, float *acc, size_t acc_stride) {
    F a[Rows][group_vectors];
    DSV41_TOWER_UNROLL
    for (size_t r = 0; r < Rows; ++r) {
        DSV41_TOWER_UNROLL
        for (size_t g = 0; g < group_vectors; ++g) {
            a[r][g] = load(acc + r * acc_stride + g * lanes);
        }
    }
    for (size_t kk = 0; kk < pairs; ++kk) {
        const uint16_t *row = w + kk * group * 2u;
        DSV41_TOWER_UNROLL
        for (size_t r = 0; r < Rows; ++r) {
            DSV41_TOWER_UNROLL
            for (size_t g = 0; g < group_vectors; ++g) {
                a[r][g] = dot_pair(a[r][g], row + g * lanes * 2u, x + r * stride + kk * 2u);
            }
        }
    }
    DSV41_TOWER_UNROLL
    for (size_t r = 0; r < Rows; ++r) {
        DSV41_TOWER_UNROLL
        for (size_t g = 0; g < group_vectors; ++g) {
            store(acc + r * acc_stride + g * lanes, a[r][g]);
        }
    }
}

void dot(const uint16_t *x, size_t stride, size_t rows, const uint16_t *w, size_t pairs, float *acc,
         size_t acc_stride) {
    size_t r = 0;
    for (; r + fast_rows <= rows; r += fast_rows) {
        dot_rows<fast_rows>(x + r * stride, stride, w, pairs, acc + r * acc_stride, acc_stride);
    }
    for (; r < rows; ++r) {
        dot_rows<1>(x + r * stride, stride, w, pairs, acc + r * acc_stride, acc_stride);
    }
}

float dot1(const uint16_t *a, const uint16_t *b, size_t count) {
    constexpr size_t sums = 16;
    float lane[sums] = {};
    F acc[sums / lanes];
    for (size_t i = 0; i < sums / lanes; ++i) {
        acc[i] = splat(0.0f);
    }
    for (size_t at = 0; at < count; at += 2u * lanes) {
        const size_t i = at / (2u * lanes) % (sums / lanes);
        acc[i] = dot_pairs(acc[i], a + at, b + at);
    }
    for (size_t i = 0; i < sums / lanes; ++i) {
        store(lane + i * lanes, acc[i]);
    }
    float sum = 0.0f;
    for (size_t i = 0; i < sums; ++i) {
        sum += lane[i];
    }
    return sum;
}

void finish(const float *acc, const float *bias, size_t count, uint16_t *out) {
    for (size_t i = 0; i < count; i += lanes) {
        store_bf16(out + i, add(load(acc + i), load(bias + i)));
    }
}

void norm(const uint16_t *x, const float *weight, float scale, size_t count, uint16_t *out) {
    for (size_t i = 0; i < count; i += lanes) {
        store_bf16(out + i, mul(load(weight + i), mul(load_bf16(x + i), splat(scale))));
    }
}

void rope(const uint16_t *x, const float *cos, const float *sin, uint16_t *out) {
    constexpr size_t half = 32;
    for (size_t i = 0; i < half; i += lanes) {
        const F x1 = load_bf16(x + i), x2 = load_bf16(x + half + i), c = load(cos + i), s = load(sin + i);
        store_bf16(out + i, sub(mul(x1, c), mul(x2, s)));
        store_bf16(out + half + i, add(mul(x2, c), mul(x1, s)));
    }
}

void add_rows(const uint16_t *a, const uint16_t *b, size_t count, uint16_t *out) {
    for (size_t i = 0; i < count; i += lanes) {
        store_bf16(out + i, add(load_bf16(a + i), load_bf16(b + i)));
    }
}

void swiglu(const uint16_t *gate, const uint16_t *up, size_t count, uint16_t *out) {
    for (size_t i = 0; i < count; i += lanes) {
        const F g = load_bf16(gate + i), e = exp_negative(sub(splat(0.0f), abs(g)));
        const F sigmoid = div(where_less(g, splat(0.0f), e, splat(1.0f)), add(splat(1.0f), e));
        store_bf16(out + i, mul(mul(g, sigmoid), load_bf16(up + i)));
    }
}

void gelu(const uint16_t *x, size_t count, uint16_t *out) {
    for (size_t i = 0; i < count; i += lanes) {
        const F v = load_bf16(x + i), z = mul(abs(v), splat(0.70710678118654752f));
        const F t = div(splat(1.0f), fma(z, splat(0.3275911f), splat(1.0f)));
        F p = splat(1.061405429f);
        p = fma(p, t, splat(-1.453152027f));
        p = fma(p, t, splat(1.421413741f));
        p = fma(p, t, splat(-0.284496736f));
        p = fma(p, t, splat(0.254829592f));
        const F half_erfc = mul(splat(0.5f), mul(mul(p, t), exp_negative(sub(splat(0.0f), mul(z, z)))));
        store_bf16(out + i, mul(v, where_less(v, splat(0.0f), half_erfc, sub(splat(1.0f), half_erfc))));
    }
}

float max(const float *s, size_t count) {
    constexpr size_t sums = 16;
    F most = load(s);
    for (size_t i = lanes; i < count; i += lanes) {
        most = larger(most, load(s + i));
    }
    float lane[sums];
    store(lane, most);
    float all = lane[0];
    for (size_t i = 1; i < lanes; ++i) {
        all = lane[i] > all ? lane[i] : all;
    }
    return all;
}

void weights(const float *s, float shift, size_t count, uint16_t *p) {
    for (size_t i = 0; i < count; i += lanes) {
        store_bf16(p + i, exp_negative(mul(sub(load(s + i), splat(shift)), splat(0.125f))));
    }
}

void exp_values(const float *x, size_t count, float *out) {
    for (size_t i = 0; i < count; i += lanes) {
        store(out + i, exp_negative(load(x + i)));
    }
}

} // namespace

#if DSV41_TOWER_LANES == 16
const Dsv41TowerKernels dsv41_tower_kernels_avx512 = {
#else
const Dsv41TowerKernels dsv41_tower_kernels_model = {
#endif
    dot, dot1, finish, norm, rope, add_rows, swiglu, gelu, max, weights, exp_values,
};

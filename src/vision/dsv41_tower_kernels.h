// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// The host image tower's arithmetic (dsv41_tower.h), one source built twice (rules.py): 16 lanes of AVX-512 with
// vdpbf16ps, and one lane of plain C++, the model. A lane's operations are IEEE's in FP32, in one order in both
// builds, so the two give the same bits.

#pragma once

#include <cstddef>
#include <cstdint>

// The outputs of a group of a packed matrix, and the rows the fast path takes together.
inline constexpr size_t dsv41_tower_group = 64;

struct Dsv41TowerKernels {
    // acc[r][j] += the sum over K pairs kk, in order, of x[r][2 kk] w[kk][j][0] + x[r][2 kk + 1] w[kk][j][1], for
    // `rows` rows of x `stride` values apart and the group's 64 outputs j: w is [pairs][64][2] BF16, a row's 64
    // sums FP32 at acc + r acc_stride. A pair is added as vdpbf16ps adds it: the odd product, then the even one,
    // each by a fused multiply-add, a subnormal as zero.
    void (*dot)(const uint16_t *x, size_t stride, size_t rows, const uint16_t *w, size_t pairs, float *acc,
                size_t acc_stride);
    // The sum of a[i] b[i] over `count` values, a multiple of 32: 16 partial sums by pair as `dot` adds them, lane
    // i those of the pairs i mod 16, then the lanes in order.
    float (*dot1)(const uint16_t *a, const uint16_t *b, size_t count);
    // The elementwise stages over `count` values, a multiple of 16; a BF16 result is rounded to nearest even.
    // out = acc + bias.
    void (*finish)(const float *acc, const float *bias, size_t count, uint16_t *out);
    // out = weight (x scale): RMSNorm's row.
    void (*norm)(const uint16_t *x, const float *weight, float scale, size_t count, uint16_t *out);
    // A head's 64 values rotated by its row's 32 cosines and sines: x1 cos - x2 sin, then x2 cos + x1 sin.
    void (*rope)(const uint16_t *x, const float *cos, const float *sin, uint16_t *out);
    // out = a + b.
    void (*add)(const uint16_t *a, const uint16_t *b, size_t count, uint16_t *out);
    // out = gate sigmoid(gate) up.
    void (*swiglu)(const uint16_t *gate, const uint16_t *up, size_t count, uint16_t *out);
    // out = x Phi(x), Phi the normal distribution's by erfc's rational form (Abramowitz and Stegun 7.1.26).
    void (*gelu)(const uint16_t *x, size_t count, uint16_t *out);
    // The largest of s.
    float (*max)(const float *s, size_t count);
    // p = exp((s - shift) / 8) as BF16; zero where the exponent is under -86.
    void (*weights)(const float *s, float shift, size_t count, uint16_t *p);
    // out = exp(x) of x at most 0; zero under -86.
    void (*exp)(const float *x, size_t count, float *out);
};

extern const Dsv41TowerKernels dsv41_tower_kernels_model;
extern const Dsv41TowerKernels dsv41_tower_kernels_avx512;

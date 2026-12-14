// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// DeepSeek V4.1 Flash's RoPE rows as the release makes them (inference/model.py, precompute_freqs_cis and
// Attention): host only, for the tables the host writes and for the reference checks.
#pragma once

#include <bit>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

// A layer with no compressed attention (layers 0, 1 and the drafter's stages) rotates at theta 10000. Every other
// layer rotates at theta 160000 with YaRN (original length 65536, factor 16, beta 32 and 1: pairs 0 to 15 keep their
// frequency, 16 to 24 fade by (i - 15) / 10, 25 to 31 are divided by 16), and so do its q, its window rows, its
// output's inverse, its index q, and at position j * ratio its group j's entry and index key.
enum Dsv41Rope : uint32_t {
    dsv41_rope_plain,
    dsv41_rope_yarn,
    dsv41_rope_kinds,
};

// The 64 rotated dims: the last 64 of an attention head's 512 and of an index head's 128, in adjacent pairs.
constexpr uint32_t dsv41_rope_pairs = 32;
constexpr uint32_t dsv41_rope_positions = 1u << 24; // Below it a position is exact in F32.
constexpr uint32_t dsv41_rope_first_yarn_layer = 2;

// The release's F32 frequencies, bit for bit (tools/dsv41_rope_rows.py): powf and the YaRN blend in F32 are not
// reproducible to the last bit from a formula, and a last bit is 0.06 rad at position 1M.
constexpr uint32_t dsv41_rope_frequency_bits[dsv41_rope_kinds][dsv41_rope_pairs] = {
    {0x3f800000, 0x3f3ff911, 0x3f0ff59a, 0x3ed7e89b, 0x3ea1e89b, 0x3e72d423, 0x3e361887, 0x3e088d77,
     0x3dcccccd, 0x3d99940d, 0x3d6655c2, 0x3d2cba15, 0x3d0186e3, 0x3cc2434f, 0x3c91ad39, 0x3c5a7bf2,
     0x3c23d70a, 0x3bf5b9b0, 0x3bb8449c, 0x3b8a2e77, 0x3b4f3e38, 0x3b1b690d, 0x3ae91528, 0x3aaec98e,
     0x3a83126f, 0x3a44948c, 0x3a136a16, 0x39dd1725, 0x39a5cb60, 0x3978a815, 0x393a7753, 0x390bd472},
    {0x3f800000, 0x3f300a3a, 0x3ef21c1f, 0x3ea67d01, 0x3e64f92e, 0x3e1d7475, 0x3dd88cb4, 0x3d94e963,
     0x3d4ccccd, 0x3d0cd4fb, 0x3cc1b019, 0x3c8530ce, 0x3c372dbf, 0x3bfbed88, 0x3bad3d5e, 0x3b6e4237,
     0x3b147ae1, 0x3ab714e0, 0x3a5ebdb6, 0x3a0530ce, 0x399bb3af, 0x39305978, 0x38be904d, 0x383e9b5f,
     0x37a3d70c, 0x36b443d0, 0x3677eba6, 0x362a7be8, 0x35ea77ff, 0x35a13bdc, 0x355dbf30, 0x35187c4d},
};

constexpr Dsv41Rope dsv41_layer_rope(uint32_t layer) {
    return layer < dsv41_rope_first_yarn_layer ? dsv41_rope_plain : dsv41_rope_yarn;
}

// `position`'s row of kind `kind`: each pair's cosine then sine ([dsv41_rope_pairs][2]). The angle is the release's:
// the position times the frequency, rounded to F32 before the cosine and sine, so a large position carries that
// rounding (0.006 rad at 95K on the fastest pair).
inline void dsv41_rope_row(uint32_t kind, uint32_t position, float *row) {
    if (kind >= dsv41_rope_kinds || position >= dsv41_rope_positions) {
        throw std::runtime_error("no RoPE row of kind " + std::to_string(kind) + " at position " +
                                 std::to_string(position));
    }
    for (uint32_t i = 0; i < dsv41_rope_pairs; ++i) {
        const float angle = float(position) * std::bit_cast<float>(dsv41_rope_frequency_bits[kind][i]);
        row[2u * i] = float(std::cos(double(angle)));
        row[2u * i + 1u] = float(std::sin(double(angle)));
    }
}

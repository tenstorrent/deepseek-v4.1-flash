// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "fw/constants.h"

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

// A BFP strip's K tiles must split into equal sections of whole SrcA banks (TT_STRIP_SECTIONS_WHOLE): any other strip
// would be laid out, unpacked and proxied past its sections.
inline void check_strip_sections(size_t k_tiles) {
    if (!TT_STRIP_SECTIONS_WHOLE(k_tiles)) {
        throw std::invalid_argument("a BFP strip of " + std::to_string(k_tiles) +
                                    " K tiles does not split into equal sections of whole banks of 4 tiles");
    }
}

// Only scalar/pointer arguments cross the v3/v4 boundary; vector types stay private.
// Accumulate into caller-initialized chains in internal Dst encoding. BF16 k_tiles is a multiple of phase_tiles; its K
// tile k accumulates in chains[k % chain_count], and each group of phase_tiles K tiles runs fidelity phase 0, then 1.
[[gnu::target("default")]]
void tt_matvec_bf16(const uint8_t *tiles, const uint32_t *b_value_rows, size_t k_tiles, uint32_t (*chains)[16],
                    uint32_t chain_count, uint32_t phase_tiles);
[[gnu::target("arch=x86-64-v4")]]
void tt_matvec_bf16(const uint8_t *tiles, const uint32_t *b_value_rows, size_t k_tiles, uint32_t (*chains)[16],
                    uint32_t chain_count, uint32_t phase_tiles);

// A BFP8 or BFP4 strip of k_tiles tiles in sections (TT_STRIP_SECTIONS), each its tiles' exponents and then their
// datums: K tile k accumulates in chains[k % chain_count], in one fidelity phase.
[[gnu::target("default")]]
void tt_matvec_bfp8(const uint8_t *strip, const uint32_t *b_value_rows, size_t k_tiles, uint32_t (*chains)[16],
                    uint32_t chain_count);
[[gnu::target("arch=x86-64-v4")]]
void tt_matvec_bfp8(const uint8_t *strip, const uint32_t *b_value_rows, size_t k_tiles, uint32_t (*chains)[16],
                    uint32_t chain_count);
[[gnu::target("default")]]
void tt_matvec_bfp4(const uint8_t *strip, const uint32_t *b_value_rows, size_t k_tiles, uint32_t (*chains)[16],
                    uint32_t chain_count);
[[gnu::target("arch=x86-64-v4")]]
void tt_matvec_bfp4(const uint8_t *strip, const uint32_t *b_value_rows, size_t k_tiles, uint32_t (*chains)[16],
                    uint32_t chain_count);

// tt_matvec_bf16 into one chain with each K tile's four fidelity phases in turn. Phases 2 and 3 take SrcB's four
// mantissa bits below the seven of phases 0 and 1, as a field of seven with the exponent seven lower (measured on
// Blackhole against the image tower's matmuls, npf_tower.h), so the products of BF16 weights and a BF16 x are exact.
[[gnu::target("default")]]
void tt_matvec_bf16_exact(const uint8_t *tiles, const uint32_t *b_value_rows, size_t k_tiles, uint32_t chain[16]);
[[gnu::target("arch=x86-64-v4")]]
void tt_matvec_bf16_exact(const uint8_t *tiles, const uint32_t *b_value_rows, size_t k_tiles, uint32_t chain[16]);

// One MVMUL fidelity phase (0 or 1) for one SrcB row: dst[j] += sum over k of b_values[k] * srca[k][j], with srca in
// SrcA's 19-bit encoding and dst in Dst's internal FP32 encoding, as the matvecs above accumulate.
[[gnu::target("default")]]
void tt_mvmul_row(const uint32_t srca[16][16], const uint32_t *b_values, uint32_t phase, uint32_t dst[16]);
[[gnu::target("arch=x86-64-v4")]]
void tt_mvmul_row(const uint32_t srca[16][16], const uint32_t *b_values, uint32_t phase, uint32_t dst[16]);

// One ELWADD for one row of 16: dst = a_values + b_values, or with add_dst dst += a_values + b_values, the sources in
// their registers' 19-bit encoding and dst in Dst's internal FP32 encoding. The two sources are added within the
// larger one's 10 fraction bits (measured on Blackhole: the rest of the smaller is rounded away), their sum to dst's
// in FP32.
[[gnu::target("default")]]
void tt_elwadd_row(const uint32_t *a_values, const uint32_t *b_values, bool add_dst, uint32_t dst[16]);
[[gnu::target("arch=x86-64-v4")]]
void tt_elwadd_row(const uint32_t *a_values, const uint32_t *b_values, bool add_dst, uint32_t dst[16]);

inline uint16_t dst_decode_bf16_proxy(uint16_t x) {
    const uint16_t e = x & 255;
    const uint16_t m = (x >> 8) & 127;
    return uint16_t((x & 0x8000) | (e << 7) | m);
}

inline uint16_t dst_encode_bf16_proxy(uint16_t x) {
    const uint16_t e = (x >> 7) & 255;
    const uint16_t m = x & 127;
    return uint16_t((x & 0x8000) | (m << 8) | e);
}

inline uint32_t dst_decode_fp32_proxy(uint32_t x) {
    return (uint32_t(dst_decode_bf16_proxy(uint16_t(x >> 16))) << 16) | (x & 0xFFFF);
}

inline uint32_t dst_encode_fp32_proxy(uint32_t x) {
    return (uint32_t(dst_encode_bf16_proxy(uint16_t(x >> 16))) << 16) | (x & 0xFFFF);
}

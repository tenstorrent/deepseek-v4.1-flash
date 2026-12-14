// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// The 64-row unit of the prefill image's expert stage: the dense jobs'
// column matmul (TtDsv41SharedJob's, dsv41.h) over an expert's BFP4 strips. A K chunk's SrcA bank is that K tile of
// each of up to TT_DSV41_SHARED_TILES strips, each read from its own strip where the dense jobs' weights lie K chunk
// major; x is a stream of spans K chunk major ([chunk][block], a span a block's 16 rows of one K chunk) in sections
// of TT_DSV41_PF_UNIT_X_SECTION_CHUNKS K chunks: the tokens BFP8 as the dense jobs' x (a section's exponents first),
// the hidden layer BF16. Dst holds each tile's columns of every row in one chain in K order.

#include <stdint.h>

#include "decode/dsv41.h"

#define TT_DSV41_PF_UNIT_MAX_BLOCKS 4u
#define TT_DSV41_PF_UNIT_X_SECTION_CHUNKS TT_EP32_BFP8_SECTION_CHUNKS
static_assert(TT_DSV41_PF_UNIT_MAX_BLOCKS <= TT_DSV41_SHARED_MAX_BLOCKS &&
                  TT_DSV41_PF_UNIT_X_SECTION_CHUNKS * TT_DSV41_PF_UNIT_MAX_BLOCKS < 256u &&
                  TT_STRIP_SECTION_K_TILES(TT_DSV41_GATE_UP_K_TILES) < 256u &&
                  TT_STRIP_SECTION_K_TILES(TT_DSV41_GATE_UP_K_TILES) % TT_DSV41_PF_UNIT_X_SECTION_CHUNKS == 0u &&
                  TT_STRIP_SECTIONS(TT_DSV41_DOWN_K_TILES) == 1u,
              "the unit's rows in Dst's tiles, the unpackers' 8-bit Y and W counters, and a strip's sections "
              "starting at an x section");

// What a bank computes. HIDDEN: gate and up strips over the tokens, bank tiles [gate c, gate c + 1, up c, up c + 1]
// (0xF) or [gate c, -, up c, -] (0x5), then the SwiGLU of each row times its scale: hidden chunk c from tile 0 and
// c + 1 from tile 1, BF16. DOWN: four down strips over the hidden layer, their columns BF16.
#define TT_DSV41_PF_UNIT_OUT_HIDDEN 1u
#define TT_DSV41_PF_UNIT_OUT_DOWN 2u
constexpr bool dsv41_pf_unit_bank_ok(uint32_t output, uint32_t bank) {
    return output == TT_DSV41_PF_UNIT_OUT_HIDDEN ? bank == 0xFu || bank == 0x5u
                                                 : output == TT_DSV41_PF_UNIT_OUT_DOWN && bank == 0xFu;
}
// The bank's tiles whose rows leave Dst.
constexpr uint32_t dsv41_pf_unit_out_tiles(uint32_t output, uint32_t bank) {
    return output == TT_DSV41_PF_UNIT_OUT_HIDDEN ? bank & 3u : bank;
}
constexpr uint32_t dsv41_pf_unit_k_tiles(uint32_t output) {
    return output == TT_DSV41_PF_UNIT_OUT_HIDDEN ? TT_DSV41_GATE_UP_K_TILES : TT_DSV41_DOWN_K_TILES;
}
// Bytes of an x section of `blocks` blocks, and where row `row`'s 16 BF16 values of the section's K chunk `chunk`
// lie in a hidden section (a token section's are dsv41_shared_x_exponent's and dsv41_shared_x_datums').
constexpr uint32_t dsv41_pf_unit_x_section_bytes(uint32_t output, uint32_t blocks) {
    const uint32_t spans = TT_DSV41_PF_UNIT_X_SECTION_CHUNKS * blocks;
    return output == TT_DSV41_PF_UNIT_OUT_HIDDEN ? spans * TT_DSV41_SHARED_SPAN_BYTES
                                                 : spans * TT_MVMUL_TILE_DIM * TT_MVMUL_TILE_DIM * 2u;
}
constexpr uint32_t dsv41_pf_unit_hidden_values(uint32_t blocks, uint32_t chunk, uint32_t row) {
    return dsv41_shared_x_exponent(blocks, chunk, row) * TT_MVMUL_TILE_DIM * 2u;
}

// The unit's leaf (one core, the prefill image's tail): `passes` times, the bank `bank` of the strips at strip_addr
// (whole, as DRAM holds them) over `rows` rows of x at x_addr (16 to 64, whole blocks; the K's sections one after
// another), then its out tiles' rows BF16 at output_addr, tile t's at t * rows * 32 B. A HIDDEN's rows' scales are
// FP32 at scales_addr. The cycles of the whole job go to cycles_addr, and after them those of its matmuls alone, a
// HIDDEN's with their SwiGLU.
#define TT_EP32_KIND_DSV41_PF_UNIT_LEAF 72u
struct TtDsv41PfUnitLeafJob {
    uint32_t nonce;
    uint32_t start;
    uint32_t kind;
    uint32_t rows;
    uint32_t output;
    uint32_t bank;
    uint32_t passes;
    uint32_t strip_addr[TT_DSV41_SHARED_TILES];
    uint32_t x_addr;
    uint32_t output_addr;
    uint32_t scales_addr;
    uint32_t cycles_addr;
};
static_assert(TT_EP32_JOB_HEADER_OK(TtDsv41PfUnitLeafJob));

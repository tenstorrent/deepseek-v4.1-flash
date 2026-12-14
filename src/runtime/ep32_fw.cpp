// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// EP32 firmware (ep32.h): brisc.cpp's primitives under the EP32 entry point, which runs the job the host posts.
// Included at the end of brisc.cpp when TT_FW_EP32 is defined.

#include "fw/eth_abi.h"
#include "fw/noc.h"

#include <type_traits>

static_assert(TT_BFP8_STAGE_L1_ADDR + 3u * TT_BFP8_STRIP_BYTES <= TT_EP32_JOB_ADDR,
              "EP32 job overlaps the BFP8 stage buffers");

// The launch's step, 0 for the first (TtEp32Layer steps): each user's position is its first step's plus this.
static uint32_t ep32_step = 0;

// AddrMods 6 (SrcB += 8) and 3 (SrcA += 16, SrcB += 8) step MVMULs along SrcB's 8-row groups and SrcA's tiles; 5
// (SrcA += 16) steps the tiles alone. hw_init's 4 (rewind, next fidelity phase) and 7 (rewind, first phase) end a
// phase.
static void ep32_addrmods() {
    TTI_SETC16(15u, 0x0810u);
    TTI_SETC16(31u, 0x0000u);
    TTI_SETC16(17u, 0x0010u);
    TTI_SETC16(33u, 0x0000u);
    TTI_SETC16(18u, 0x0800u);
    TTI_SETC16(34u, 0x0000u);
}

// Dst row `row` (4-aligned) as one row of the pack's output.
static void pack_dst_row(uint32_t row) {
    tensix_instruction(TT_OP_SETADC(4u, 0u, 1u, row));
    pack_output_rows(1u);
}

// Packs `rows` Dst rows from `first`, 4 at a time, onward in the pack's run, leaving it open.
[[gnu::always_inline]] static inline void pack_dst_quads_open(uint32_t first, uint32_t rows) {
    tensix_instruction(TT_OP_SETADC(4u, 0u, 1u, first));
    for (uint32_t quad = 0; quad < rows; quad += 4u) {
        TTI_PACR(0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
    }
}

// Packs `rows` Dst rows from `first`, 4 at a time, to the pack base, ending the run.
[[gnu::always_inline]] static inline void pack_dst_quads(uint32_t first, uint32_t rows) {
    pack_dst_quads_open(first, rows - 4u);
    pack_output_rows(4u);
}

// Packs `rows` FP32 Dst rows from `first`, 4 at a time, to `addr` as `row_bytes`-byte rows of the pack's
// intermediate format, once the FPU and SFPU have finished with them.
static void pack_dst_rows(uint32_t first, uint32_t rows, uint32_t addr, uint32_t row_bytes) {
    pack_source_y_stride(row_bytes);
    set_base_cfg(L1Base::Pack, addr);
    TTI_STALLWAIT(STALL_PACK, WAIT_FPU | WAIT_SFPU);
    pack_dst_quads(first, rows);
    wait_tensix(WAIT_PACK);
}

// The token-block matmul: a strip of 16 output rows (K = 16 k_tiles) against blocks of TT_EP32_TOKEN_BLOCK tokens
// stored [K chunk][16 tokens][16] bf16 (ep32.h). Unpacker 1 spans 4 K chunks of a block, so one UNPACR fills a SrcB
// bank, and every MVMUL uses all 8 rows.
constexpr uint32_t matmul_b_datums = 4u * TT_EP32_TOKEN_BLOCK * TT_MVMUL_TILE_DIM;

// Dst rows of a block's tokens: tokens 0..7 at 0, 8..15 at 8, and K chunk k's chain (TT_EP32_MATMUL_CHAINS, k % 4)
// k % 4 * matmul_chain_rows further on, so an MVMUL's rows are not touched again within its latency (documented
// 5 cycles, about 7 measured). With two chains a strip was bound by that latency (1690 cycles at 16 tokens); with four
// it is bound by unpacker 0 writing SrcA, about 32 datums a cycle (1440). The SFPU adds the chains before the pack.
template<bool half> constexpr uint32_t matmul_chain_rows = half ? 8u : 16u;
static_assert(TT_EP32_MATMUL_CHAINS == 4u, "matmul_math64 takes 4 K chunks per bank and matmul_fold 4 chains");

// One MVMUL per K chunk, group of 8 tokens and fidelity phase: SrcA 4 weight tiles, SrcB the block's rows for those 4
// chunks. BFP weights take one phase; BF16 take two, the first ending with AddrMod 4 (rewind, next phase), so the
// products are exact. The last MVMUL releases both sources. A `half` block uses only tokens 0..7: AddrMod 2
// (matmul_begin) steps past the rest.
template<DataFormat weights, bool half = false> static void matmul_math64() {
    constexpr uint32_t phases = weights == DataFormat::BF16 ? 2u : 1u;
    for (uint32_t p = 0; p < phases; ++p) {
        for (uint32_t c = 0; c < 4u; ++c) {
            const uint32_t chain = c * matmul_chain_rows<half>;
            if constexpr (half) {
                if (c + 1u < 4u) {
                    TTI_MVMUL(0u, 0u, 2u, chain);
                } else if (p + 1u < phases) {
                    TTI_MVMUL(0u, 0u, 4u, chain);
                } else {
                    TTI_MVMUL(3u, 0u, 7u, chain);
                }
                continue;
            }
            TTI_MVMUL(0u, 0u, 6u, chain);
            if (c + 1u < 4u) {
                TTI_MVMUL(0u, 0u, 3u, chain + 8u);
            } else if (p + 1u < phases) {
                TTI_MVMUL(0u, 0u, 4u, chain + 8u);
            } else {
                TTI_MVMUL(3u, 0u, 7u, chain + 8u);
            }
        }
    }
}

// The chains of a block at Dst row `base` added into its first, 4 Dst rows at a time.
template<bool half, uint32_t base = 0u> static void matmul_fold_rows() {
    constexpr uint32_t distance = matmul_chain_rows<half>;
    sfpu_fold_chains4_body<base, distance>();
    sfpu_fold_chains4_body<base + 4u, distance>();
    if constexpr (!half) {
        sfpu_fold_chains4_body<base + 8u, distance>();
        sfpu_fold_chains4_body<base + 12u, distance>();
    }
}

template<bool half> static void matmul_fold() {
    TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);
    matmul_fold_rows<half>();
}

// In TT_EP32_INPUT_PAIRS (ep32.h) unpacker 1 reads one K chunk of a block per UNPACR: in tileize mode, 8 rows of 32
// datums (a pair's two tokens) a pair's stride apart (tt-isa-documentation WormholeB0/TensixTile/TensixCoprocessor/
// UNPACR_Regular.md, DiscontiguousInputRows; 32 datums a row for 2-byte datums on Blackhole), into the next 16 SrcB
// rows. Its X dimension of 32 datums makes each step of the input Y counter one chunk.
constexpr uint32_t matmul_pair_datums = 2u * TT_MVMUL_TILE_DIM, matmul_chunk_datums = 16u * TT_MVMUL_TILE_DIM;

// A SrcA bank of the next weight tiles, as many as the descriptor's Z dimension (mvmul_bank_tiles).
static void matmul_unpack_a() {
    TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
    TTI_INCADCZW(1u, 0u, 0u, 1u, 0u);
}

// A SrcB bank of the next 4 K chunks of a block in TT_EP32_INPUT_PAIRS.
static void matmul_unpack_b_pairs() {
    TTI_UNPACR(1u, 0x44u, 0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 1u);
    TTI_UNPACR(1u, 0x44u, 0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 1u);
    TTI_UNPACR(1u, 0x44u, 0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 1u);
    TTI_UNPACR(1u, 0x04u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
    TTI_SETADCXY(2u, 0u, 0u, 0u, 0u, 8u);
}

// One SrcB bank of 4 K chunks of a block, and the strip's 4 weight tiles. In TT_EP32_INPUT_BLOCKS one UNPACR spans the
// chunks; in TT_EP32_INPUT_PAIRS each takes one, stepping the input and output Y counters, and the fourth hands the
// bank to the matrix unit.
template<uint32_t layout> static void matmul_unpack64() {
    if constexpr (layout == TT_EP32_INPUT_BLOCKS || layout == TT_EP32_INPUT_BLOCKS_BFP8) {
        mvmul_unpack64();
    } else {
        matmul_unpack_a();
        matmul_unpack_b_pairs();
    }
}

// The unpackers back to the start of the strip and the block.
static void matmul_unpack_rewind() {
    TTI_SETADCXY(3u, 0u, 0u, 0u, 0u, 10u);
    TTI_SETADCZW(1u, 0u, 0u, 0u, 0u, 7u);
}

// Bytes of an output row of 16 in `out` format.
constexpr uint32_t matmul_row_bytes(DataFormat out) {
    return out == DataFormat::FP32 ? 64u : 32u;
}

// Bytes of a weight tile of 16 x 16 in L1.
constexpr uint32_t matmul_tile_bytes(DataFormat weights) {
    return weights == DataFormat::BF16   ? TT_MVMUL_BF16_A_TILE_BYTES
           : weights == DataFormat::BFP8 ? TT_MVMUL_BFP8_TILE_EXP_BYTES + TT_MVMUL_BFP8_TILE_DATUM_BYTES
                                         : TT_MVMUL_BFP4_TILE_BYTES;
}

// Unpacker 0 to the strip's section at `addr` once its UNPACRs of the section before have read it.
static void matmul_next_section(uint32_t addr) {
    TTI_STALLWAIT(STALL_CFG, WAIT_UNPACK0);
    set_base_cfg_pipelined(L1Base::Unpack0, addr);
    TTI_SETADCZW(1u, 0u, 0u, 0u, 0u, 2u); // W0: the section's first bank
}

// Unpacker 1 to the block's BFP8 section at `addr` once its UNPACRs of the section before have read it: the
// descriptor's Y dimension (matmul_begin) is a section's spans, so its exponents come first.
static void matmul_next_b_section(uint32_t addr) {
    TTI_STALLWAIT(STALL_CFG, WAIT_UNPACK1);
    set_base_cfg_pipelined(L1Base::Unpack1, addr, 2u);
    TTI_SETADCXY(2u, 0u, 0u, 0u, 0u, 2u); // the section's first span
}

// The strip at `stage`, the unpacker 0 base, against the unpacker 1 base's block at `x`, into Dst's chains.
template<DataFormat weights, uint32_t layout, bool half = false>
static void matmul_accumulate(uint32_t stage, uint32_t x, uint32_t k_tiles) {
    const uint32_t section_tiles = TT_STRIP_SECTION_K_TILES(k_tiles);
    uint32_t section_end = section_tiles;
    matmul_unpack_rewind();
    matmul_unpack64<layout>();
    for (uint32_t k = 4u; k < k_tiles; k += 4u) {
        if (k == section_end) {
            matmul_next_section(stage + k * matmul_tile_bytes(weights));
            section_end += section_tiles;
        }
        if constexpr (layout == TT_EP32_INPUT_BLOCKS_BFP8) {
            if (k % TT_EP32_BFP8_SECTION_CHUNKS == 0u) {
                matmul_next_b_section(x + k / TT_EP32_BFP8_SECTION_CHUNKS * TT_EP32_BFP8_SECTION_BYTES);
            }
        }
        matmul_unpack64<layout>();
        matmul_math64<weights, half>();
    }
    matmul_math64<weights, half>();
}

// The strip at `stage` against the block at `x`, its outputs in Dst rows from 0, a token a row.
template<DataFormat weights, uint32_t layout, bool half = false>
static void matmul_block_dst(uint32_t stage, uint32_t x, uint32_t k_tiles) {
    set_base_cfg(L1Base::Unpack0, stage);
    set_base_cfg(L1Base::Unpack1, x);
    TTI_ZEROACC(3u, 0u, 0u, 0u, 0u);
    matmul_accumulate<weights, layout, half>(stage, x, k_tiles);
    matmul_fold<half>();
}

template<DataFormat weights, uint32_t layout, DataFormat out, bool half = false>
static void matmul_block(uint32_t stage, uint32_t x, uint32_t output, uint32_t k_tiles) {
    matmul_block_dst<weights, layout, half>(stage, x, k_tiles);
    pack_dst_rows(0u, half ? TT_EP32_TOKEN_BLOCK / 2u : TT_EP32_TOKEN_BLOCK, output, matmul_row_bytes(out));
}

// The strip at `stage` against `tokens` tokens at `input`, its [tokens][16] outputs added to `output`.
template<DataFormat weights, uint32_t layout, DataFormat out = DataFormat::BF16>
static void matmul_strip(uint32_t stage, uint32_t input, uint32_t output, uint32_t tokens, uint32_t k_tiles) {
    for (uint32_t b = 0; b < tokens / TT_EP32_TOKEN_BLOCK; ++b) {
        matmul_block<weights, layout, out>(stage, input + b * TT_EP32_TOKEN_BLOCK_BYTES(k_tiles),
                                           output + b * TT_EP32_TOKEN_BLOCK * matmul_row_bytes(out), k_tiles);
    }
}

// Sets up the matmul for `weights` and tokens in `layout` of K = 16 k_tiles; outputs pack in `out` format, accumulated
// onto L1 where the bias is, or with `accumulate` false over what is there. BFP weights pack bf16.
template<DataFormat weights, uint32_t layout, DataFormat out = DataFormat::BF16, bool accumulate = true>
static void matmul_begin(uint32_t k_tiles) {
    static_assert(weights == DataFormat::BF16 || out == DataFormat::BF16);
    if constexpr (weights != DataFormat::BF16) {
        mvmul_bfp_setup(weights, k_tiles, accumulate);
    } else {
        mvmul_bf16_setup<out>(accumulate);
    }
    ep32_addrmods();
    TTI_SETC16(14u, 0x1010u); // AddrMod 2 AB: SrcA += 16, SrcB += 16, for half blocks
    TTI_SETADCXX(1u, 4u * TT_MVMUL_TILE_DIM * TT_MVMUL_TILE_DIM - 1u, 0u);
    if constexpr (layout == TT_EP32_INPUT_BLOCKS) {
        unpack1_descriptor(DataFormat::BF16, matmul_b_datums);
        TTI_SETADCXX(2u, matmul_b_datums - 1u, 0u);
    } else if constexpr (layout == TT_EP32_INPUT_BLOCKS_BFP8) {
        // K a whole number of sections. Unpacker 1's Y dimension, a section's spans, is hw_init's too, so matmul_end
        // leaves it.
        static_assert(weights != DataFormat::BF16 && TT_EP32_BFP8_SECTION_CHUNKS / 4u == 8u);
        math_pack_config(weights, DataFormat::BFP8, DataFormat::BF16, true);
        unpack1_descriptor(DataFormat::BFP8, matmul_b_datums);
        cfg(113u, TT_EP32_BFP8_SECTION_CHUNKS / 4u); // unpack1: Y dimension
        cfg(120u, uint32_t(DataFormat::BFP8));       // unpack1: out format (tt-isa-documentation FormatConversion.md)
        TTI_SETADCXX(2u, matmul_b_datums - 1u, 0u);
    } else {
        const uint32_t pair_stride = k_tiles * matmul_pair_datums * sizeof(uint16_t);
        unpack1_descriptor(DataFormat::BF16, matmul_pair_datums);
        cfg(58u, matmul_chunk_datums * sizeof(uint16_t) << 16); // unpack1: destination Y stride, a chunk's rows
        cfg(120u, uint32_t(DataFormat::BF16) | 1u << 9 | pair_stride >> 4 << 16); // unpack1: tileize, row stride
        TTI_SETADCXX(2u, matmul_chunk_datums - 1u, 0u);
    }
}

// Puts back hw_init's unpacker 1 descriptor, configuration, X span and AddrMod 2.
static void matmul_end() {
    TTI_SETC16(14u, 0x0110u);
    unpack1_descriptor(DataFormat::BF16, 4u * TT_MVMUL_B_STRIDE_BYTES / sizeof(uint16_t));
    cfg(58u, 0u);
    cfg(120u, uint32_t(DataFormat::BF16));
    TTI_SETADCXX(2u, 63u, 0u);
    mvmul_reset_state();
}

// The job's strips, each applied to every block of its group's tokens.
static void ep32_experts(const volatile TtEp32ExpertJob &job) {
    const uint32_t strips = job.strips;
    uint32_t group_strips[TT_EP32_MAX_GROUPS], tokens[TT_EP32_MAX_GROUPS], input[TT_EP32_MAX_GROUPS],
        output[TT_EP32_MAX_GROUPS];
    for (uint32_t g = 0; g < TT_EP32_MAX_GROUPS; ++g) {
        group_strips[g] = job.group_strips[g];
        tokens[g] = job.tokens[g];
        input[g] = job.input_addr[g];
        output[g] = job.output_addr[g];
    }
    const uint32_t repeats = job.repeats;
    matmul_begin<DataFormat::BFP8, TT_EP32_INPUT_BLOCKS>(TT_MVMUL_K_TILES);
    for (uint32_t r = 0; r < repeats; ++r) {
        uint32_t group = 0, first = 0;
        stream_strips(DramRef{job.weight_coord, job.weight_addr}, TT_BFP8_STRIP_BYTES, job.weight_stride,
                      TT_BFP8_STAGE_L1_ADDR, strips, [&](uint32_t stage, uint32_t strip) {
                          for (; strip - first >= group_strips[group]; ++group) {
                              first += group_strips[group];
                          }
                          matmul_strip<DataFormat::BFP8, TT_EP32_INPUT_BLOCKS>(
                              stage, input[group], output[group] + (strip - first) * tokens[group] * 32u, tokens[group],
                              TT_MVMUL_K_TILES);
                      });
    }
    matmul_end();
}

template<DataFormat weights, uint32_t layout, DataFormat out>
static void matmul_probe(const volatile TtEp32MatmulProbeJob &job) {
    matmul_begin<weights, layout, out>(job.k_tiles);
    for (uint32_t s = 0; s < job.strips; ++s) {
        matmul_strip<weights, layout, out>(job.strip_addr, job.input_addr, job.output_addr, job.tokens, job.k_tiles);
    }
    matmul_end();
}

template<DataFormat weights, DataFormat out> static void matmul_probe(const volatile TtEp32MatmulProbeJob &job) {
    if (job.layout == TT_EP32_INPUT_PAIRS) {
        matmul_probe<weights, TT_EP32_INPUT_PAIRS, out>(job);
    } else {
        matmul_probe<weights, TT_EP32_INPUT_BLOCKS, out>(job);
    }
}

static_assert(TT_EP32_WEIGHTS_BF16 == uint32_t(DataFormat::BF16) &&
              TT_EP32_WEIGHTS_BFP8 == uint32_t(DataFormat::BFP8) && TT_EP32_WEIGHTS_BFP4 == uint32_t(DataFormat::BFP4));
static_assert(TT_EP32_OUTPUT_BF16 == uint32_t(DataFormat::BF16) && TT_EP32_OUTPUT_FP32 == uint32_t(DataFormat::FP32));

static void ep32_matmul_probe(const volatile TtEp32MatmulProbeJob &job) {
    if (job.weights == TT_EP32_WEIGHTS_BFP8) {
        matmul_probe<DataFormat::BFP8, DataFormat::BF16>(job);
    } else if (job.weights == TT_EP32_WEIGHTS_BFP4) {
        matmul_probe<DataFormat::BFP4, DataFormat::BF16>(job);
    } else if (job.output == TT_EP32_OUTPUT_FP32) {
        matmul_probe<DataFormat::BF16, DataFormat::FP32>(job);
    } else {
        matmul_probe<DataFormat::BF16, DataFormat::BF16>(job);
    }
}

// Dst rows (FP32) of the attention chunk: the scores' four MVMUL chains (q's high part for even and odd dim tiles,
// then its low part), and the partial as ep32.h packs it, between chains 1 and 2.
constexpr uint32_t attn_dst_chain[4] = {0u, 64u, 192u, 256u};
constexpr uint32_t attn_dst_out = 128u;
constexpr uint32_t attn_dst_sums = attn_dst_out + 4u * TT_EP32_ATTN_HEADS;
constexpr uint32_t attn_dst_max = attn_dst_sums + TT_EP32_ATTN_HEADS;
static_assert(attn_dst_chain[1] >= TT_EP32_ATTN_MAX_BLOCKS * TT_EP32_ATTN_HEADS);
static_assert(attn_dst_out >= attn_dst_chain[1] + TT_EP32_ATTN_MAX_BLOCKS * TT_EP32_ATTN_HEADS);
static_assert(attn_dst_chain[2] >= attn_dst_max + TT_EP32_ATTN_HEADS);

// Calls f(std::integral_constant<uint32_t, b>()) for blocks b = 0 .. count - 1. With b known at compile time, a
// block's Dst rows are too, so its Tensix instructions are embedded in the code (1.3 cycles each) rather than written
// through the instruction port (3 cycles each).
template<uint32_t b = 0, typename F> [[gnu::always_inline]] static inline void for_each_block(uint32_t count, F f) {
    if constexpr (b < TT_EP32_ATTN_MAX_BLOCKS) {
        if (b < count) {
            f(std::integral_constant<uint32_t, b>());
            for_each_block<b + 1u>(count, f);
        }
    }
}

// One fidelity phase of a block's scores at Dst row `row` of each chain: per dim tile d, K against q's high rows into
// chain d % 2, then its low rows into chain 2 + d % 2. The last MVMUL ends the phase with AddrMod 4 or, on phase 1, 7
// releasing SrcA and SrcB.
template<uint32_t phase, uint32_t row> static void attn_scores_phase() {
    constexpr uint32_t end = phase == 0u ? 4u : 7u, release = phase == 0u ? 0u : 3u;
    TTI_MVMUL(0u, 0u, 6u, attn_dst_chain[0] + row);
    TTI_MVMUL(0u, 0u, 3u, attn_dst_chain[2] + row);
    TTI_MVMUL(0u, 0u, 6u, attn_dst_chain[1] + row);
    TTI_MVMUL(0u, 0u, 3u, attn_dst_chain[3] + row);
    TTI_MVMUL(0u, 0u, 6u, attn_dst_chain[0] + row);
    TTI_MVMUL(0u, 0u, 3u, attn_dst_chain[2] + row);
    TTI_MVMUL(0u, 0u, 6u, attn_dst_chain[1] + row);
    TTI_MVMUL(release, 0u, end, attn_dst_chain[3] + row);
}

// One fidelity phase of a block's values over its four dim tiles (AddrMod 5 steps SrcA), into Dst rows
// attn_dst_out + 8 d; the last MVMUL ends the phase with AddrMod 4 or, on phase 1, 7 releasing SrcA.
template<uint32_t phase> static void attn_values_phase() {
    TTI_MVMUL(0u, 0u, 5u, attn_dst_out);
    TTI_MVMUL(0u, 0u, 5u, attn_dst_out + 8u);
    TTI_MVMUL(0u, 0u, 5u, attn_dst_out + 16u);
    if constexpr (phase == 0u) {
        TTI_MVMUL(0u, 0u, 4u, attn_dst_out + 24u);
    } else {
        TTI_MVMUL(1u, 0u, 7u, attn_dst_out + 24u);
    }
}

// LReg 7 gets LReg `reg` rotated `rotations` lanes within each eight-lane row.
template<uint32_t reg> [[gnu::always_inline]] static inline void row_rotate(uint32_t rotations) {
    TTI_SFPSHFT2(0u, reg, 7u, 3u);
    for (uint32_t r = 1u; r < rotations; ++r) {
        TTI_SFPSHFT2(0u, 7u, 7u, 3u);
    }
}

// LReg `reg` holds per-lane maxima; afterwards each lane holds the maximum of its eight-lane row.
template<uint32_t reg> static void attn_row_max() {
    for (uint32_t rotations = 1u; rotations < 8u; rotations *= 2u) {
        row_rotate<reg>(rotations);
        TTI_SFPSWAP(0u, 7u, reg, 9u);
        TTI_SFPNOP;
    }
}

// An SFPU constant register (LReg 11..14) for a kernel's `constants` (kernels.sfpu).
template<uint32_t lreg> static void sfpu_constant(uint32_t bits) {
    static_assert(lreg >= 11u && lreg <= 14u);
    load_bits32_to_lreg<0u>(bits);
    TTI_SFPCONFIG(0u, lreg, 0u);
}

// SFPU constant registers 11, 12 and 14 for a kernel's `constants` (kernels.sfpu); attn_constants_restore puts back
// hw_init's.
static void attn_constants(uint32_t c11, uint32_t c12, uint32_t c14) {
    sfpu_constant<11u>(c11);
    sfpu_constant<12u>(c12);
    sfpu_constant<14u>(c14);
}

static void attn_constants_restore() {
    attn_constants(0x40E00000u, 0xC0E00000u, 0x3F317218u);
}

// One chunk's L1 operands (ep32.h, TtEp32AttnChunkJob); V's blocks end where 4 tiles of ones begin. `blocks` covers
// the chunk's positions, the last of them holding `last` (1..16).
struct AttnOperands {
    uint32_t q, k, v, p, partial, blocks, last;
};

static uint32_t attn_blocks(uint32_t positions) {
    return (positions + TT_EP32_ATTN_BLOCK - 1u) / TT_EP32_ATTN_BLOCK;
}

static AttnOperands attn_operands(uint32_t q, uint32_t k, uint32_t v, uint32_t p, uint32_t partial,
                                  uint32_t positions) {
    const uint32_t blocks = attn_blocks(positions);
    return {q, k, v, p, partial, blocks, positions - (blocks - 1u) * TT_EP32_ATTN_BLOCK};
}

// Scores of every block: SrcA the block's K tiles unpacked transposed, SrcB each dim tile's 8 query rows split in a
// high part, exact in SrcB's 7 significant bits, and the low remainder (ep32.h), each its own pair of chains.
static void attn_scores(const AttnOperands &c) {
    const uint32_t blocks = c.blocks;
    unpack0_config(DataFormat::BF16, 16u, 16u, 4u * blocks, true, false);
    unpack0_destination(16u);
    set_base_cfg(L1Base::Unpack0, c.k);
    unpack1_descriptor(DataFormat::BF16, TT_EP32_ATTN_Q_ROWS * 16u);
    set_base_cfg(L1Base::Unpack1, c.q);
    TTI_SETADCXX(1u, 1023u, 0u);
    TTI_SETADCXX(2u, TT_EP32_ATTN_Q_ROWS * 16u - 1u, 0u);
    mvmul_reset_state();
    for_each_block(blocks, [](auto b) {
        TTI_SETADC(1u, 0u, 2u, 4u * b);
        TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
        TTI_UNPACR(1u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
        attn_scores_phase<0u, b * TT_EP32_ATTN_HEADS>();
        attn_scores_phase<1u, b * TT_EP32_ATTN_HEADS>();
    });
}

// LReg 7: each lane's position in its block for the even columns, as FP32. LReg 15 holds twice the lane index, and
// a lane's column in the 4 x 8 lane grid is its pair of Dst columns (tt-isa-documentation LReg.md, SFPLOAD.md).
static void attn_lane_positions() {
    load_bits32_to_lreg<7u>(14u);
    TTI_SFPAND(0u, 15u, 7u, 0u);
    TTI_SFPCAST(7u, 7u, 0u);
}

// FP32 bits of the first masked position, against attn_lane_positions, for the columns that SFPLOAD `offset` reads:
// the odd columns (offset 2 or 6) sit one position after the even ones.
static uint32_t attn_mask_limit(uint32_t last, uint32_t offset) {
    const uint32_t limit = last - ((offset >> 1u) & 1u);
    if (limit == 0) {
        return 0u;
    }
    const uint32_t e = 31u - uint32_t(__builtin_clz(limit));
    return ((127u + e) << 23) | ((limit << (23u - e)) & 0x7FFFFFu);
}

// Folds the chains, scales by 1/8, takes each head's maximum (Dst rows attn_dst_max) and replaces the scores with
// their exponentials less the maximum. In a partial last block, positions from `last` on score -inf and get P zero.
// The running maxima of heads 0..3 (LReg 5) and 4..7 (LReg 6) take in the folded scores of the SFPLOAD at `offset`.
template<uint32_t offset> static void attn_take_max() {
    TTI_SFPSWAP(0u, 4u, offset < 4u ? 5u : 6u, 9u);
    TTI_SFPNOP;
}

template<uint32_t row> static void attn_fold_block() {
    sfpu_ep32_attn_fold<row>();
    attn_take_max<0u>();
    sfpu_ep32_attn_fold<row + 2u>();
    attn_take_max<2u>();
    sfpu_ep32_attn_fold<row + 4u>();
    attn_take_max<4u>();
    sfpu_ep32_attn_fold<row + 6u>();
    attn_take_max<6u>();
}

static void attn_softmax(uint32_t blocks, uint32_t last) {
    const uint32_t whole = last < TT_EP32_ATTN_BLOCK ? blocks - 1u : blocks;
    TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);
    sfpu_ep32_attn_max_start();
    for_each_block(whole, [](auto b) { attn_fold_block<b * TT_EP32_ATTN_HEADS>(); });
    if (whole < blocks) {
        const uint32_t row = whole * TT_EP32_ATTN_HEADS;
        attn_lane_positions();
        sfpu_ep32_attn_fold_masked(row, attn_mask_limit(last, 0u));
        attn_take_max<0u>();
        sfpu_ep32_attn_fold_masked(row + 2u, attn_mask_limit(last, 2u));
        attn_take_max<2u>();
        sfpu_ep32_attn_fold_masked(row + 4u, attn_mask_limit(last, 4u));
        attn_take_max<4u>();
        sfpu_ep32_attn_fold_masked(row + 6u, attn_mask_limit(last, 6u));
        attn_take_max<6u>();
    }
    attn_row_max<5u>();
    attn_row_max<6u>();
    sfpu_ep32_attn_max_store(attn_dst_max);
    attn_constants(0x3F33F488u, 0x3E75A31Au, 0xC2C80000u);
    for_each_block(whole, [](auto b) {
        sfpu_ep32_attn_exp<b * TT_EP32_ATTN_HEADS, attn_dst_max>();
        sfpu_ep32_attn_exp<b * TT_EP32_ATTN_HEADS + 4u, attn_dst_max + 4u>();
    });
    if (whole < blocks) {
        attn_lane_positions();
        for (uint32_t offset = 0; offset < 8u; offset += 2u) {
            sfpu_ep32_attn_exp_masked(whole * TT_EP32_ATTN_HEADS + offset, attn_dst_max + offset,
                                      attn_mask_limit(last, offset));
        }
    }
    attn_constants_restore();
}

// Values: SrcA each block's V tiles as stored, then the ones tile; SrcB the block's P rows. Dim tile d accumulates in
// Dst rows attn_dst_out + 8 d and the ones in attn_dst_sums.
static void attn_values(const AttnOperands &c) {
    const uint32_t blocks = c.blocks;
    unpack0_config(DataFormat::BF16, 16u, 16u, 4u * blocks + 4u, false, false);
    unpack0_destination(16u);
    set_base_cfg(L1Base::Unpack0, c.v);
    unpack1_descriptor(DataFormat::BF16, TT_EP32_ATTN_HEADS * 16u);
    set_base_cfg(L1Base::Unpack1, c.p);
    TTI_SETADCXX(2u, TT_EP32_ATTN_HEADS * 16u - 1u, 0u);
    mvmul_reset_state();
    const uint32_t ones = TT_OP_SETADC(1u, 0u, 2u, 4u * blocks);
    for_each_block(blocks, [ones](auto b) {
        TTI_SETADC(1u, 0u, 2u, 4u * b);
        TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
        TTI_UNPACR(1u, 4u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
        attn_values_phase<0u>();
        attn_values_phase<1u>();
        tensix_instruction(ones);
        TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
        TTI_MVMUL(0u, 0u, 4u, attn_dst_sums);
        TTI_MVMUL(3u, 0u, 7u, attn_dst_sums);
    });
}

// A chunk's scores, softmax and P, which need only its K. Leaves the unpackers and the Tensix as attn_chunks_end
// restores.
static void attn_chunk_scores(const AttnOperands &c) {
    math_pack_config(DataFormat::BF16, DataFormat::BF16, DataFormat::BF16, true);
    TTI_ZEROACC(3u, 0u, 0u, 0u, 0u);
    attn_scores(c);
    attn_softmax(c.blocks, c.last);
    pack_config(true, false, false);
    pack_dst_rows(0u, c.blocks * TT_EP32_ATTN_HEADS, c.p, 32u);
}

// The partial (ep32.h) from Dst, where O's dim tiles, the sums and the maxima are each 8 rows, one per head: each head
// group's quad of every one of them in turn, 8 rows apart (pack AddrMod 3).
static void attn_pack_partial(uint32_t addr) {
    static_assert(attn_dst_max == attn_dst_out + 5u * TT_EP32_ATTN_HEADS);
    constexpr uint32_t quads = TT_EP32_ATTN_GROUP_ROWS / 4u;
    pack_source_y_stride(64u);
    set_base_cfg(L1Base::Pack, addr);
    TTI_STALLWAIT(STALL_PACK, WAIT_SFPU);
    for (uint32_t g = 0; g < TT_EP32_ATTN_MERGERS; ++g) {
        tensix_instruction(TT_OP_SETADC(4u, 0u, 1u, attn_dst_out + g * TT_EP32_ATTN_GROUP_HEADS));
        for (uint32_t q = 0; q < quads; ++q) {
            if (g + 1u == TT_EP32_ATTN_MERGERS && q + 1u == quads) {
                pack_output_rows(4u);
            } else {
                TTI_PACR(0u, 0u, 0u, 3u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
            }
        }
    }
    wait_tensix(WAIT_PACK);
}

// The chunk's values and its partial, from its V and the P of attn_chunk_scores.
static void attn_chunk_values(const AttnOperands &c) {
    attn_values(c);
    wait_tensix(WAIT_FPU);
    math_pack_config(DataFormat::BF16, DataFormat::BF16, DataFormat::FP32, true);
    pack_config(true, true, false);
    attn_pack_partial(c.partial);
}

static void attn_chunks_end() {
    mvmul_reset_state();
    unpack1_descriptor(DataFormat::BF16, 4u * TT_MVMUL_B_STRIDE_BYTES / sizeof(uint16_t));
    TTI_SETADCXX(2u, 63u, 0u);
}

static void ep32_attn_chunk(const volatile TtEp32AttnChunkJob &job) {
    ep32_addrmods();
    const AttnOperands c =
        attn_operands(job.q_addr, job.k_addr, job.v_addr, job.p_addr, job.partial_addr, job.positions);
    attn_chunk_scores(c);
    attn_chunk_values(c);
    attn_chunks_end();
    FENCE(); // The host reads the partial.
}

// The unit's operands in the stage at `stage`: K at its start, V ending where the stage's ones begin, q after the ones,
// the partial in slot `slot` of two.
// The unit's positions at the launch's step (TtEp32AttnJob).
static uint32_t attn_unit_positions(const volatile TtEp32AttnUnit &unit) {
    constexpr int32_t chunk = TT_EP32_ATTN_MAX_BLOCKS * TT_EP32_ATTN_BLOCK;
    const int32_t positions = int32_t(unit.positions) + int32_t(ep32_step);
    return uint32_t(positions < 1 ? 1 : positions > chunk ? chunk : positions);
}

static AttnOperands attn_operands_at(const volatile TtEp32AttnJob &job, const volatile TtEp32AttnUnit &unit,
                                     uint32_t stage, uint32_t slot) {
    const uint32_t positions = attn_unit_positions(unit);
    const uint32_t v = stage + 2u * TT_EP32_ATTN_KV_BYTES - attn_blocks(positions) * 4u * TT_EP32_ATTN_TILE_BYTES;
    const uint32_t partial = job.partial_addr + slot * TT_EP32_ATTN_MERGERS * TT_EP32_ATTN_GROUP_BYTES;
    const uint32_t q = stage + 2u * TT_EP32_ATTN_KV_BYTES + 4u * TT_EP32_ATTN_TILE_BYTES;
    return attn_operands(q, stage, v, job.p_addr, partial, positions);
}

// The unit's operands in stage `s`, its partial in slot `s`.
static AttnOperands attn_unit_operands(const volatile TtEp32AttnJob &job, const volatile TtEp32AttnUnit &unit,
                                       uint32_t s) {
    return attn_operands_at(job, unit, job.stage_addr + s * TT_EP32_ATTN_STAGE_BYTES, s);
}

// Prefetched unit k's stage (TtEp32AttnJob prefetch).
static uint32_t attn_prefetch_stage(const volatile TtEp32AttnJob &job, uint32_t k) {
    return job.prefetch_addr + k * TT_EP32_ATTN_STAGE_BYTES;
}

// The K and V of the job's prefetched units [first, end), whole chunks, into their stages under transaction `id`.
static void attn_prefetch(const volatile TtEp32AttnJob &job, uint32_t first, uint32_t end, uint32_t id) {
    for (uint32_t k = first; k < end; ++k) {
        const uint32_t stage = attn_prefetch_stage(job, k);
        mvmul_read_strip(DramRef{job.kv_coord, job.prefetch_kv[k]}, 0u, 2u * TT_EP32_ATTN_KV_BYTES, stage, id);
    }
}

// Whether prefetched unit k's K, V and q have landed.
static bool attn_prefetch_landed(const volatile TtEp32AttnJob &job, uint32_t k) {
    return noc_done_id(TT_EP32_ATTN_PREFETCH_ID) &&
           (k < job.prefetch_early || noc_done_id(TT_EP32_ATTN_PREFETCH_REST_ID));
}

// NoC 0 transaction IDs of stage s's K and V reads.
static uint32_t attn_k_id(uint32_t s) {
    return 2u * s;
}

static uint32_t attn_v_id(uint32_t s) {
    return 2u * s + 1u;
}

// The unit's K and q, and its V, into stage `s`.
static void attn_read_q(const volatile TtEp32AttnUnit &unit, const AttnOperands &c, uint32_t id) {
    mvmul_read_strip(DramRef{unit.q_coord, unit.q_addr}, 0u, TT_EP32_ATTN_Q_BYTES, c.q, id);
}

static void attn_read_unit(DramRef kv, const volatile TtEp32AttnUnit &unit, const AttnOperands &c, uint32_t s) {
    const uint32_t bytes = c.blocks * 4u * TT_EP32_ATTN_TILE_BYTES;
    kv.addr = unit.kv_addr;
    attn_read_q(unit, c, attn_k_id(s));
    mvmul_read_strip(kv, 0u, bytes, c.k, attn_k_id(s));
    mvmul_read_strip(kv, TT_EP32_ATTN_KV_BYTES, bytes, c.v, attn_v_id(s));
}

// Partials and their flags go to the mergers on NoC 1, clear of the DRAM reads on NoC 0, as transaction 0 there;
// `local` is this worker's NoC 1 coordinate. A partial's NoC 0 write costs the stream 6%.
static void attn_send_partial(const volatile TtEp32AttnUnit &unit, uint32_t partial, uint32_t local) {
    for (uint32_t g = 0; g < TT_EP32_ATTN_MERGERS; ++g) {
        noc_write(NOC1_BASE, local, unit.merge_coord[g], unit.merge_partial_addr,
                  partial + g * TT_EP32_ATTN_GROUP_BYTES, TT_EP32_ATTN_GROUP_BYTES, 0u, true);
    }
}

static void attn_wait_partials_landed() {
    noc_wait_done(NOC1_BASE, 0u);
}

// The flag of the partial attn_send_partial sent last: the job's nonce, once the partial has landed.
static void attn_flag_partial(const volatile TtEp32AttnUnit &unit, uint32_t local) {
    attn_wait_partials_landed();
    for (uint32_t g = 0; g < TT_EP32_ATTN_MERGERS; ++g) {
        noc_write(NOC1_BASE, local, unit.merge_coord[g], unit.merge_flag_addr, TT_EP32_NONCE_ADDR, sizeof(uint32_t), 0u,
                  true);
    }
}

// Waits for the unit's wave's ready flag (TtEp32AttnJob).
static void attn_wait_wave(const volatile TtEp32AttnJob &job, const volatile TtEp32AttnUnit &u) {
    wait_for_word(*(const volatile uint32_t *)(job.ready_addr + u.wave * TT_EP32_FLAG_STRIDE), job.nonce);
}

// This worker's units (ep32.h, TtEp32AttnJob), reading the next one's K and V while computing the current one. The
// scores wait only for K, so after the channel's last byte a reader has only the values left to compute. A partial's
// flag goes out with the next unit, after its K, by when the partial has long landed. The prefetched units are computed
// while a streamed unit's K is still landing, so the stream keeps both its reads in flight; partial slots alternate
// over the units computed.
static void ep32_attn(const volatile TtEp32AttnJob &job) {
    const uint32_t units = job.units;
    const DramRef kv{job.kv_coord, 0u};
    const volatile TtEp32AttnUnit *unit = (const volatile TtEp32AttnUnit *)job.unit_addr;
    const uint32_t local = noc_local_coord(NOC1_BASE);
    const uint32_t prefetch = job.prefetch, readers = job.readers;
    ep32_addrmods();
    // The prefetched stages' ones, from the first stage's.
    constexpr uint32_t ones = 2u * TT_EP32_ATTN_KV_BYTES;
    for (uint32_t k = 0; k < prefetch; ++k) {
        noc_write(NOC1_BASE, local, local, attn_prefetch_stage(job, k) + ones, job.stage_addr + ones,
                  4u * TT_EP32_ATTN_TILE_BYTES, 0u, true);
    }
    noc_wait_done(NOC1_BASE, 0u);
    for (uint32_t k = 0; k < prefetch; ++k) {
        const volatile TtEp32AttnUnit &u = unit[job.first + k * readers];
        attn_wait_wave(job, u);
        attn_read_q(u, attn_operands_at(job, u, attn_prefetch_stage(job, k), k & 1u), TT_EP32_ATTN_PREFETCH_ID);
    }
    uint32_t current = job.first + prefetch * readers;
    if (current < units) {
        attn_wait_wave(job, unit[current]);
        attn_read_unit(kv, unit[current], attn_unit_operands(job, unit[current], 0u), 0u);
    }
    uint32_t computed = 0, previous = 0, p = 0;
    const auto compute_prefetched = [&]() {
        const uint32_t k = job.first + p * readers;
        const AttnOperands c = attn_operands_at(job, unit[k], attn_prefetch_stage(job, p), computed & 1u);
        if (computed) {
            attn_flag_partial(unit[previous], local);
        }
        attn_chunk_scores(c);
        attn_chunk_values(c);
        attn_send_partial(unit[k], c.partial, local);
        previous = k;
        ++computed;
        ++p;
    };
    for (uint32_t s = 0; current < units; s ^= 1u) {
        const uint32_t next = current + readers;
        if (next < units) {
            attn_wait_wave(job, unit[next]);
            attn_read_unit(kv, unit[next], attn_unit_operands(job, unit[next], s ^ 1u), s ^ 1u);
        }
        while (p < prefetch && attn_prefetch_landed(job, p) && !noc_done_id(attn_k_id(s))) {
            compute_prefetched();
        }
        const AttnOperands c =
            attn_operands_at(job, unit[current], job.stage_addr + s * TT_EP32_ATTN_STAGE_BYTES, computed & 1u);
        noc_wait_outstanding_id(attn_k_id(s));
        if (computed) {
            attn_flag_partial(unit[previous], local);
        }
        attn_chunk_scores(c);
        noc_wait_outstanding_id(attn_v_id(s));
        attn_chunk_values(c);
        attn_send_partial(unit[current], c.partial, local);
        previous = current;
        current = next;
        ++computed;
    }
    while (p < prefetch) {
        while (!attn_prefetch_landed(job, p)) {
        }
        compute_prefetched();
    }
    if (computed) {
        attn_flag_partial(unit[previous], local);
    }
    attn_wait_partials_landed();
    attn_chunks_end();
    FENCE(); // The host reads the partials.
}

// Dst rows, one pack each, `stride` bytes apart from `addr`: a pack computes its output address
// only after one that ends with Last, from the output Y counter times cfg 14's stride (tt-isa-documentation
// WormholeB0/TensixTile/TensixCoprocessor/Packers/OutputAddressGenerator.md). Pack AddrMod 3 steps both counters.
static void pack_rows_strided(uint32_t first, uint32_t rows, uint32_t addr, uint32_t stride) {
    set_base_cfg(L1Base::Pack, addr);
    tensix_instruction(TT_OP_SETADC(4u, 0u, 1u, first));
    pack_source_y_stride(32u);
    cfg(14u, stride << 16);
    TTI_SETC16(40u, 0x0041u);
    TTI_SETADC(4u, 1u, 1u, 0u);
    TTI_STALLWAIT(STALL_PACK, WAIT_SFPU);
    for (uint32_t row = 0; row < rows; ++row) {
        TTI_PACR(0u, 0u, 0u, 3u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 1u);
    }
    wait_tensix(WAIT_PACK);
    TTI_SETADC(4u, 0u, 1u, 0u);
    TTI_SETADC(4u, 1u, 1u, 0u);
    TTI_SETC16(40u, 0x0008u);
    cfg(14u, 0u);
}

// Single tokens, `count` rows of TT_EP32_TOKEN_ROW_BYTES from `src`, into the halves of the pairs from token slot
// `first` of `dst` (TT_EP32_INPUT_PAIRS): each through SrcA into FP32 Dst, a tile of 256 values (16 rows) per unpack
// and 8 rows per MOVA2D, then packed a row of 16 at a time, 64 bytes apart. The last unpack reads 192 values past the
// row.
static void pack_token_halves(uint32_t src, uint32_t first, uint32_t count, uint32_t dst) {
    constexpr uint32_t rows = TT_GPT_OSS_DIM / 16u, tiles = (rows + 15u) / 16u;
    unpack0_config(DataFormat::BF16, 16u, 16u, 0u, false, false);
    unpack0_destination(16u);
    math_pack_config(DataFormat::BF16, DataFormat::BF16, DataFormat::BF16, true);
    pack_config(true, false, false);
    unpack_bf16_to_srca_bounds<256u>();
    TTI_SETADC(1u, 1u, 1u, 0u);
    for (uint32_t t = 0; t < count; ++t) {
        set_base_cfg(L1Base::Unpack0, src + t * TT_EP32_TOKEN_ROW_BYTES);
        for (uint32_t b = 0; b < tiles; ++b) {
            unpack_bf16_to_srca_block(b);
            tensix_instruction(TT_OP_MOVA2D(0u, 0u, 0u, 2u, 16u * b));
            tensix_instruction(TT_OP_MOVA2D(0u, 8u, 0u, 2u, 16u * b + 8u));
            TTI_CLEARDVALID(1u, 0u);
        }
        TTI_STALLWAIT(STALL_PACK, WAIT_FPU);
        const uint32_t slot = first + t;
        pack_rows_strided(0u, rows, dst + slot / 2u * TT_EP32_PAIR_BYTES + slot % 2u * 32u, 64u);
    }
    tensix_instruction(TT_OP_SETADC(1u, 0u, 2u, 0u));
}

// Whether a NoC atomic whose response is in has returned its value over `none` at `addr` (TT_EP32_ERROR_ATOMIC_LOST),
// allowing for the value's write to L1.
static bool ep32_atomic_returned(uint32_t addr, uint32_t none) {
    for (uint32_t spin = 0; spin < 100000u; ++spin) {
        FENCE();
        if (*(const volatile uint32_t *)addr != none) {
            return true;
        }
    }
    return false;
}

// Records the job's error in the program's result; the first error stays, with the wall clock it was found at as the
// result's end (brisc_main keeps it): a failed launch's tiles are read in the order they failed. One body for its
// many callers: inlined, the stamp cost a member's image 704 B.
[[gnu::noinline]] static void ep32_fail(TtEp32Error error) {
    volatile TtEp32Result &result = *(volatile TtEp32Result *)TT_EP32_RESULT_ADDR;
    if (result.error == TT_EP32_ERROR_NONE) {
        result.end = wall_clock();
        result.error = error;
    }
}

// Writes `bytes` from `src` to `dst` on the worker at `coord` over NoC 1, as transaction 0.
static void noc1_write(uint32_t local, uint32_t coord, uint32_t dst, uint32_t src, uint32_t bytes) {
    noc_write(NOC1_BASE, local, coord, dst, src, bytes, 0u, true);
}

static void noc1_wait_landed() {
    noc_wait_done(NOC1_BASE, 0u);
}

// Adds one to the arrival counter at `counter` on `coord` (TtEp32HubJob).
static void noc1_count(uint32_t local, uint32_t coord, uint32_t counter) {
    noc_atomic_increment(NOC1_BASE, local, coord, counter, TT_EP32_COUNT_RESULT_ADDR, 0u);
}

// One FENCE per pass over the flags still down, not one per flag read: the O hub's scan of 32 flags already up took
// 0.49 us, 0.38 so.
static void wait_flags(uint32_t addr, uint32_t count, uint32_t nonce) {
    for (uint32_t i = 0; i < count;) {
        FENCE();
        while (i < count && *(const volatile uint32_t *)(addr + i * TT_EP32_FLAG_STRIDE) == nonce) {
            ++i;
        }
    }
}

// The last 16-byte unit of each L1 stream of every packet of `packet` bytes in [addr, addr + bytes)
// (TT_EP32_LANDING_SENTINEL).
template<typename F> static void for_each_packet_tail(uint32_t addr, uint32_t bytes, uint32_t packet, F f) {
    for (uint32_t end = addr + packet; end <= addr + bytes; end += packet) {
        f(*(volatile uint32_t *)(end - 32u));
        f(*(volatile uint32_t *)(end - 16u));
    }
}

static void wait_packets_landed(uint32_t addr, uint32_t bytes, uint32_t packet) {
    for_each_packet_tail(addr, bytes, packet, [](volatile uint32_t &tail) {
        do {
            FENCE();
        } while (tail == TT_EP32_LANDING_SENTINEL);
    });
}

static void arm_packets(uint32_t addr, uint32_t bytes, uint32_t packet) {
    for_each_packet_tail(addr, bytes, packet, [](volatile uint32_t &tail) { tail = TT_EP32_LANDING_SENTINEL; });
}

// Dst rows (FP32) of the merge: each user's running partial, and the one folding into it.
constexpr uint32_t attn_merge_runs[2] = {0u, 128u}, attn_merge_next = 64u;

// The partial at `addr` to Dst rows from `row`, once the SFPU has finished with what they held.
static void attn_unpack_partial(uint32_t addr, uint32_t row) {
    TTI_STALLWAIT(STALL_THCON, WAIT_SFPU);
    set_base_cfg_pipelined(L1Base::Unpack0, addr);
    unpack_f32_to_dst_block(0u, row);
    TTI_STALLWAIT(STALL_SFPU, WAIT_UNPACK0);
}

// One head group of a pair of users' attention outputs in a wave (ep32.h, TtEp32AttnMergeJob). Their chunks fold in
// turn, as the readers produce them.
// User j's chunks of wave w at the launch's step (TtEp32AttnMergeJob).
static uint32_t attn_merge_partials(const volatile TtEp32AttnMergeJob &job, uint32_t w, uint32_t j) {
    constexpr uint32_t chunk = TT_EP32_ATTN_MAX_BLOCKS * TT_EP32_ATTN_BLOCK;
    return job.window ? 1u : (job.contexts[w][j] + ep32_step + chunk - 1u) / chunk;
}

static void ep32_attn_merge(const volatile TtEp32AttnMergeJob &job) {
    const uint32_t nonce = job.nonce, local = noc_local_coord(NOC1_BASE), coord = job.out_coord, w = job.wave;
    setup_f32_sfpu<DataFormat::BF16>();
    const uint32_t partials[2] = {attn_merge_partials(job, w, 0u), attn_merge_partials(job, w, 1u)};
    const uint32_t first = w * job.wave_slots;
    tensix_instruction(TT_OP_SETADC(1u, 1u, 0u, TT_EP32_ATTN_GROUP_ROWS * 16u - 1u));
    attn_constants(0x3E2AAAABu, 0x3D2AAAABu, 0x3F317218u);
    for (uint32_t j = 0; j < 2u; ++j) {
        attn_unpack_partial(job.sink_addr[j], attn_merge_runs[j]);
    }
    const uint32_t chunks = partials[0] > partials[1] ? partials[0] : partials[1];
    for (uint32_t i = 0; i < chunks; ++i) {
        for (uint32_t j = 0; j < 2u; ++j) {
            if (i < partials[j]) {
                wait_for_word(*(const volatile uint32_t *)(job.flag_addr[j] + (first + i) * TT_EP32_FLAG_STRIDE),
                              nonce);
                attn_unpack_partial(job.partial_addr[j] + (first + i) * TT_EP32_ATTN_GROUP_BYTES, attn_merge_next);
                sfpu_ep32_attn_merge(attn_merge_runs[j], attn_merge_next);
            }
        }
    }
    for (uint32_t j = 0; j < 2u; ++j) {
        sfpu_ep32_attn_normalize(attn_merge_runs[j]);
    }
    attn_constants_restore();
    for (uint32_t j = 0; j < 2u; ++j) {
        pack_rows_strided(attn_merge_runs[j], 4u * TT_EP32_ATTN_GROUP_HEADS, job.out_addr + j * 32u, 64u);
    }
    noc1_write(local, coord, job.out_dst + w * job.out_stride, job.out_addr, TT_EP32_ATTN_MERGE_OUT_BYTES);
    noc1_wait_landed();
    noc1_count(local, coord, job.out_count + w * TT_EP32_FLAG_STRIDE);
    noc1_wait_landed();
    FENCE(); // The host reads the output.
}

// Broadcasts on `noc` to the `tiles` Tensix tiles of `rect` as a transaction of their own, past the strip rings' (whose
// stage s reads as transaction s), since a broadcast leaves its outstanding count unusable; one request per packet,
// each acknowledged by every tile; broadcast_wait returns once every broadcast sent so far has landed. A broadcast's
// requests are linked into one transaction: unlinked, a broadcaster's requests in flight together beside DRAM reads on
// the same NoC stalled it within seconds (mcast-stress).
constexpr uint32_t broadcast_id = TT_EP32_MOE_STAGES;
static_assert(broadcast_id < TT_EP32_LOAD_ID);

struct Broadcaster {
    uint32_t noc, local, rect, tiles;
    uint32_t acks, requests; // The acknowledgement counter before the first, and the requests since.
};

static Broadcaster broadcaster(uint32_t noc, uint32_t rect, uint32_t tiles) {
    return {noc, noc_local_coord(noc), rect, tiles, noc_write_acks(noc), 0u};
}

static void broadcast_send(Broadcaster &b, uint32_t dst, uint32_t src, uint32_t bytes, bool reserve) {
    for (uint32_t done = 0; done < bytes; done += NOC_PACKET_BYTES, ++b.requests) {
        const uint32_t count = bytes - done < NOC_PACKET_BYTES ? bytes - done : NOC_PACKET_BYTES;
        noc_multicast(b.noc, b.local, b.rect, dst + done, src + done, count, broadcast_id, reserve,
                      done + count < bytes);
    }
}

static void broadcast_wait(const Broadcaster &b) {
    while (noc_write_acks(b.noc) - b.acks < b.requests * b.tiles) {
    }
    noc_clear_outstanding(b.noc, broadcast_id);
}

// This shard's two sums of squares to every other shard, as one 16-byte record {nonce, sum 0, sum 1}. The writes differ
// only in their tile: a whole request per write took 0.19 us, and a multicast from every shard needs its path reserved,
// which serializes the 8 of them.
static void norm_send_sums(const volatile TtEp32NormJob &job, float sum0, float sum1) {
    const uint32_t shard = job.shard;
    volatile uint32_t *own = (volatile uint32_t *)(job.sums_addr + shard * TT_EP32_FLAG_STRIDE);
    own[1] = std::bit_cast<uint32_t>(sum0);
    own[2] = std::bit_cast<uint32_t>(sum1);
    own[0] = job.nonce;
    FENCE(); // The NoC reads the record just stored.
    noc_reserve_sized_writes(NOC1_BASE, NOC_WRITE_BUF, noc_local_coord(NOC1_BASE), TT_EP32_FLAG_STRIDE, 0u);
    noc_wr(NOC1_BASE, NOC_WRITE_BUF, NOC_TARG_ADDR_LO, (uint32_t)own);
    noc_wr(NOC1_BASE, NOC_WRITE_BUF, NOC_RET_ADDR_LO, (uint32_t)own);
    for (uint32_t s = 0; s < TT_EP32_NORM_SHARDS; ++s) {
        if (s != shard) {
            noc_write_reserved_again_to(NOC1_BASE, NOC_WRITE_BUF, job.shard_coord[s]);
        }
    }
}

// Both users' sums of squares over every shard, added in shard order as proxy_rms_norm_bf16 adds them, each shard's as
// it lands: BRISC's dependent float adds take about 8 cycles each, so only the last shard's follow the exchange.
static void norm_total_sums(const volatile TtEp32NormJob &job, float sums[2]) {
    const uint32_t base = job.sums_addr, nonce = job.nonce;
    sums[0] = 0.0f;
    sums[1] = 0.0f;
    for (uint32_t s = 0; s < TT_EP32_NORM_SHARDS; ++s) {
        const uint32_t record = base + s * TT_EP32_FLAG_STRIDE;
        wait_flags(record, 1u, nonce);
        sums[0] += ((const volatile float *)record)[1];
        sums[1] += ((const volatile float *)record)[2];
    }
}

// A shard keeps its range in Dst from the unpack to the pack into the pair, FP32 rows of 16: each user's residual then
// its partials norm_array_rows apart, user 1 from norm_user1_row, the weights after user 0's arrays and the users'
// sums of squares after the weights. The norms replace the first partials, so the residuals stay for their pack. Adding
// through the packer's L1 accumulation, then reading the residual back for the squares and again for the scale,
// took 1.9 us of the shard's 2.2.
constexpr uint32_t norm_array_rows = 4u * TT_EP32_NORM_MAX_BLOCKS, norm_user1_row = 256u;
constexpr uint32_t norm_weight_row = (1u + TT_EP32_TP) * norm_array_rows,
                   norm_sum_row = norm_weight_row + norm_array_rows;
static_assert((TT_DIM_ROW_BLOCKS / 4u + TT_EP32_NORM_SHARDS - 1u) / TT_EP32_NORM_SHARDS * 4u <= norm_array_rows);
static_assert(norm_sum_row + 8u <= norm_user1_row && norm_user1_row + norm_weight_row <= 512u);

// Every vector of the norm job's grid at the unpacker's base: W picks the vector, Z the 64-value block, the vectors
// tt_ep32_norm_stride apart. One base for all of them leaves no unpack waiting on a base change (0.9 us for 19 vectors
// with a base each).
static void norm_unpack_grid(uint32_t vectors_addr, uint32_t blocks) {
    static_assert(TT_EP32_NORM_VECTORS <= 256u);
    cfg(65, (blocks + 1u) << 16 | 1u);
    set_base_cfg(L1Base::Unpack0, vectors_addr);
}

// The grid's vector `vector`, `blocks` 64-value blocks, into Dst from `row`.
static void norm_unpack(uint32_t vector, uint32_t blocks, uint32_t row) {
    tensix_instruction(TT_OP_SETADC(1u, 0u, 3u, vector));
    unpack_f32_to_dst_blocks(0u, blocks, row);
}

// User `row`'s residual plus its partials, in place, and its sum of squares at norm_sum_row + row / 64.
template<uint32_t row> static void norm_residual(uint32_t blocks) {
    sfpu_squares_zero_body();
    for (uint32_t b = 0; b < blocks; ++b) {
        sfpu_norm_residual_body<row, norm_array_rows>();
    }
    sfpu_squares_total_body<norm_sum_row + row / 64u>();
}

// User `row`'s residual's sum of squares at norm_sum_row + row / 64, for a residual with no partials.
template<uint32_t row> static void norm_squares(uint32_t blocks) {
    sfpu_squares_zero_body();
    for (uint32_t b = 0; b < blocks; ++b) {
        sfpu_norm_squares_body<row>();
    }
    sfpu_squares_total_body<norm_sum_row + row / 64u>();
}

// The combine (TtEp32NormJob moe_addr): per 64-value block, each rank's outputs through SrcA into Dst (MOVA2D writes
// FP32 Dst datums with FP32 accumulation on), weighted and added by the SFPU, then packed onto the residual in L1 by
// L1 accumulation, which adds as the proxy's proxy_add_residual_value. Each unpack picks its block by Z from one base:
// a base written between unpacks can reach the unpacker before the earlier ones have run. MOVA2D moves 8 rows. Each
// block's sum has its own rows, so a user's are packed at once.
constexpr uint32_t combine_rank_rows = 8u, combine_out_row = 4u * combine_rank_rows;

// sfpu_combine_body for block b, whose sum goes 4 rows after the previous block's.
static void combine_block(uint32_t b) {
    static_assert(TT_EP32_NORM_MAX_BLOCKS == 6u, "a case per block");
    static_assert(combine_out_row + TT_EP32_NORM_MAX_BLOCKS * 4u <= norm_user1_row, "a shard's blocks of sums in Dst");
    switch (b) {
        case 0u:
            return sfpu_combine_body<combine_rank_rows, combine_out_row>();
        case 1u:
            return sfpu_combine_body<combine_rank_rows, combine_out_row + 4u>();
        case 2u:
            return sfpu_combine_body<combine_rank_rows, combine_out_row + 8u>();
        case 3u:
            return sfpu_combine_body<combine_rank_rows, combine_out_row + 12u>();
        case 4u:
            return sfpu_combine_body<combine_rank_rows, combine_out_row + 16u>();
        case 5u:
            return sfpu_combine_body<combine_rank_rows, combine_out_row + 20u>();
    }
}

// The word at `addr` on `coord`, read on NoC 1 through the 16 bytes at `scratch`: the readers' DRAM reads take NoC 0,
// where a poll from a planner waited behind them for up to 25 us.
static uint32_t read_remote_word(uint32_t coord, uint32_t addr, uint32_t scratch) {
    noc_read(NOC1_BASE, noc_local_coord(NOC1_BASE), coord, addr & ~15u, scratch, 16u, 0u);
    noc_wait_reads(NOC1_BASE, 0u);
    FENCE();
    return ((const volatile uint32_t *)scratch)[addr % 16u / 4u];
}

// Each of the pair's users' range of its token's embedding row (TtEp32NormJob token_addr), bf16 widened to FP32 over
// its residual. Widened in order, each pair of values lands below the bf16 words still to be read.
static void norm_embed(const volatile TtEp32NormJob &job, uint32_t first, uint32_t elements) {
    const uint32_t local = noc_local_coord(NOC0_BASE), bytes = elements * 2u;
    const uint32_t stride = tt_ep32_norm_stride(elements / 64u);
    const auto residual = [&](uint32_t u) { return job.vectors_addr + (job.residual_vector + u) * stride; };
    for (uint32_t u = 0; u < 2u; ++u) {
        const uint32_t record = job.token_addr + (job.token_user + u) * TT_EP32_FLAG_STRIDE;
        while (read_remote_word(job.token_coord, record, job.scratch_addr) != job.token_nonce) {
        }
        const uint32_t row = ((const volatile uint32_t *)job.scratch_addr)[2];
        noc_read(NOC0_BASE, local, job.embed_dram[row % TT_EP32_EMBED_CHANNELS],
                 job.embed_addr + row / TT_EP32_EMBED_CHANNELS * TT_EP32_EMBED_ROW_BYTES + first * 2u,
                 residual(u) + bytes, bytes, 0u);
    }
    noc_wait_reads(NOC0_BASE, 0u);
    for (uint32_t u = 0; u < 2u; ++u) {
        volatile uint32_t *values = (volatile uint32_t *)residual(u);
        for (uint32_t i = 0; i < elements / 2u; ++i) {
            const uint32_t w = values[elements / 2u + i];
            values[2u * i] = w << 16;
            values[2u * i + 1u] = w & 0xFFFF0000u;
        }
    }
    FENCE(); // The unpacker reads the residuals just stored.
}

static void norm_combine(const volatile TtEp32NormJob &job, uint32_t blocks) {
    const uint32_t stride = tt_ep32_norm_stride(blocks);
    const volatile uint32_t *weights =
        (const volatile uint32_t *)((const volatile TtEp32CombineRecord *)job.moe_addr)->weight;
    static_assert(TT_EP32_TOP_K == 4u, "sfpu_combine_weights takes 4 ranks");
    static_assert(2u * TT_EP32_TOP_K * TT_EP32_NORM_MAX_BLOCKS <= 256u, "a shard's blocks of outputs by Z");
    unpack0_config(DataFormat::BF16, 16u, 4u, 0u, false, false);
    unpack0_destination(16u);
    math_pack_config(DataFormat::BF16, DataFormat::BF16, DataFormat::FP32, true);
    pack_config(true, true, true);
    set_base_cfg(L1Base::Unpack0, job.moe_addr + TT_EP32_COMBINE_RANGES);
    unpack_bf16_to_srca_bounds<64u>();
    TTI_SETADC(1u, 1u, 1u, 0u);
    tensix_instruction(TT_OP_SETADC(1u, 0u, 3u, 0u));
    for (uint32_t u = 0; u < 2u; ++u) {
        const volatile uint32_t *w = weights + TT_EP32_TOP_K * u;
        sfpu_combine_weights(w[0], w[1], w[2], w[3]);
        const uint32_t residual = job.vectors_addr + (job.residual_vector + u) * stride;
        for (uint32_t b = 0; b < blocks; ++b) {
            TTI_STALLWAIT(STALL_MATH, WAIT_SFPU);
            for (uint32_t k = 0; k < TT_EP32_TOP_K; ++k) {
                unpack_bf16_to_srca_block((u * TT_EP32_TOP_K + k) * blocks + b);
                tensix_instruction(TT_OP_MOVA2D(0u, 0u, 0u, 2u, k * combine_rank_rows));
                TTI_CLEARDVALID(1u, 0u);
            }
            TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);
            combine_block(b);
        }
        pack_dst_rows(combine_out_row, blocks * 4u, residual, 64u);
    }
    tensix_instruction(TT_OP_SETADC(1u, 0u, 2u, 0u));
}

// Once the spread's flag is up, the shard's range, `bytes` from `offset`, of each of its users' 4 rows where they
// landed (TtEp32NormJob).
static void norm_read_outputs(const volatile TtEp32NormJob &job, uint32_t offset, uint32_t bytes) {
    const volatile TtEp32CombineRecord &record = *(const volatile TtEp32CombineRecord *)job.moe_addr;
    wait_for_word(record.line[0][0], job.nonce);
    wait_for_word(record.line[1][0], job.nonce);
    const uint32_t coord = record.line[0][1];
    const uint32_t nocs[2] = {NOC0_BASE, NOC1_BASE};
    for (uint32_t i = 0; i < 2u * TT_EP32_TOP_K; ++i) {
        const uint32_t noc = nocs[i % 2u];
        noc_read(noc, noc_local_coord(noc), coord, record.row_addr[i / TT_EP32_TOP_K][i % TT_EP32_TOP_K] + offset,
                 job.moe_addr + TT_EP32_COMBINE_RANGES + i * bytes, bytes, 0u);
    }
    noc_wait_reads(NOC0_BASE, 0u);
    noc_wait_reads(NOC1_BASE, 0u);
}

// Waits for the TP group's partials (TtEp32NormJob): this chip's counted in, every other chip's tail in the block
// after its second user's range, which it then re-arms for the next layer's.
static void norm_wait_partials(const volatile TtEp32NormJob &job, uint32_t blocks) {
    take_count(job.count_addr, job.local_count);
    const uint32_t stride = tt_ep32_norm_stride(blocks), own = job.tp_index;
    const auto tail = [&](uint32_t k) {
        return (volatile uint32_t *)(job.vectors_addr + (TT_EP32_NORM_PARTIALS + 2u * k + 1u) * stride + blocks * 256u);
    };
    bool pending;
    do {
        FENCE();
        pending = false;
        for (uint32_t k = 0; k < TT_EP32_TP; ++k) {
            pending |= k != own && (tail(k)[0] == TT_EP32_LANDING_SENTINEL || tail(k)[4] == TT_EP32_LANDING_SENTINEL);
        }
    } while (pending);
    for (uint32_t k = 0; k < TT_EP32_TP; ++k) {
        if (k != own) {
            tail(k)[0] = TT_EP32_LANDING_SENTINEL;
            tail(k)[4] = TT_EP32_LANDING_SENTINEL;
        }
    }
}

// This shard's range of both users: the residuals plus the TP group's partials, then their RMS norms with every shard's
// sums of squares, packed bf16 into its range of the pair. The new residuals stay in Dst for norm_pack_residuals.
static void norm_shard(const volatile TtEp32NormJob &job) {
    const uint32_t first = residual_first(job.shard, TT_EP32_NORM_SHARDS);
    const uint32_t blocks = residual_elements(job.shard, TT_EP32_NORM_SHARDS) / 64u;
    const bool combine = job.moe_addr, embed = job.token_addr, in_place = combine || embed;
    if (combine) {
        norm_read_outputs(job, first * uint32_t(sizeof(uint16_t)),
                          residual_elements(job.shard, TT_EP32_NORM_SHARDS) * uint32_t(sizeof(uint16_t)));
        norm_combine(job, blocks);
    } else if (embed) {
        norm_embed(job, first, residual_elements(job.shard, TT_EP32_NORM_SHARDS));
    } else {
        norm_wait_partials(job, blocks);
    }
    setup_f32_sfpu<DataFormat::FP32>();
    norm_unpack_grid(job.vectors_addr, blocks);
    for (uint32_t u = 0; u < 2u; ++u) {
        norm_unpack(job.residual_vector + u, blocks, u * norm_user1_row);
        for (uint32_t k = 0; k < TT_EP32_TP && !in_place; ++k) {
            norm_unpack(TT_EP32_NORM_PARTIALS + 2u * k + u, blocks, u * norm_user1_row + (1u + k) * norm_array_rows);
        }
    }
    norm_unpack(combine ? TT_EP32_NORM_NEXT_WEIGHTS
                : embed ? TT_EP32_NORM_EMBED_WEIGHTS
                        : TT_EP32_NORM_WEIGHTS,
                blocks, norm_weight_row);
    tensix_instruction(TT_OP_SETADC(1u, 0u, 3u, 0u));
    wait_tensix(WAIT_UNPACK0);
    TTI_STALLWAIT(STALL_SFPU, WAIT_UNPACK0);
    if (in_place) {
        norm_squares<0u>(blocks);
        norm_squares<norm_user1_row>(blocks);
    } else {
        norm_residual<0u>(blocks);
        norm_residual<norm_user1_row>(blocks);
    }
    pack_dst_rows(norm_sum_row, 8u, job.scratch_addr, 64u);
    FENCE(); // BRISC reads the sums just written by the packer.
    const volatile float *sums = (const volatile float *)job.scratch_addr;
    norm_send_sums(job, sums[0], sums[64]);
    setup_f32_sfpu<DataFormat::BF16>();
    float total[2];
    norm_total_sums(job, total);
    const float scale0 = rms_scale(total[0]), scale1 = rms_scale(total[1]);
    sfpu_norm_scales_setup(std::bit_cast<uint32_t>(scale0), std::bit_cast<uint32_t>(scale1));
    for (uint32_t b = 0; b < blocks; ++b) {
        sfpu_norm_scale_body<norm_user1_row, norm_weight_row, norm_array_rows>();
    }
    for (uint32_t u = 0; u < 2u; ++u) {
        pack_rows_strided(u * norm_user1_row + norm_array_rows, blocks * 4u, job.pair_addr + first * 4u + u * 32u, 64u);
        if (job.rows_addr) {
            pack_rows_strided(u * norm_user1_row + norm_array_rows, blocks * 4u, job.row_stage + u * blocks * 128u,
                              32u);
        }
    }
    sfpu_scale_end();
    noc1_wait_landed();
}

// This shard's range of the new residuals, FP32 from Dst back over the residuals in L1.
static void norm_pack_residuals(const volatile TtEp32NormJob &job) {
    const uint32_t elements = residual_elements(job.shard, TT_EP32_NORM_SHARDS);
    const uint32_t stride = tt_ep32_norm_stride(elements / 64u);
    setup_f32_sfpu<DataFormat::FP32>();
    for (uint32_t u = 0; u < 2u; ++u) {
        pack_dst_rows(u * norm_user1_row, elements / 16u, job.vectors_addr + (job.residual_vector + u) * stride, 64u);
    }
}

// The bytes of a shard's range of a pair: two bf16 per value.
static uint32_t pair_range_offset(uint32_t shard) {
    return residual_first(shard, TT_EP32_NORM_SHARDS) * 2u * sizeof(uint16_t);
}

static uint32_t pair_range_bytes(uint32_t shard) {
    return residual_elements(shard, TT_EP32_NORM_SHARDS) * 2u * sizeof(uint16_t);
}

// Each range of the pair but shard 0's, on shard 0. The shard count is known at compile time: a division per bound
// (about 35 cycles) put 0.08 us per range on the gather's path.
template<typename F> static void each_other_range(const volatile TtEp32NormJob &job, F f) {
    for (uint32_t s = 1; s < TT_EP32_NORM_SHARDS; ++s) {
        f(job.pair_addr + pair_range_offset(s), pair_range_bytes(s));
    }
}

// The writes listed at `sends` (TtEp32Send), until they have landed.
static void send_writes(uint32_t sends, uint32_t send_count) {
    FENCE(); // The NoC reads what the job just stored.
    const uint32_t local = noc_local_coord(NOC1_BASE);
    const volatile TtEp32Send *send = (const volatile TtEp32Send *)sends;
    for (uint32_t i = 0; i < send_count; ++i) {
        noc1_write(local, send[i].coord, send[i].dst, send[i].src, send[i].bytes);
    }
    noc1_wait_landed();
}

// The counts listed at `counts` (TtEp32Count), until they have landed.
static void send_counts(uint32_t counts, uint32_t count_count) {
    const uint32_t local = noc_local_coord(NOC1_BASE);
    const volatile TtEp32Count *count = (const volatile TtEp32Count *)counts;
    for (uint32_t i = 0; i < count_count; ++i) {
        noc1_count(local, count[i].coord, count[i].addr);
    }
    noc1_wait_landed();
}

static void send_outputs(uint32_t sends, uint32_t send_count, uint32_t counts, uint32_t count_count) {
    send_writes(sends, send_count);
    send_counts(counts, count_count);
}

// The whole pair, gathered on shard 0, to every router. Neither hop has a flag behind it: the ranges' and packets'
// tails show them landed (a flag after each, with its wait for acknowledgements, took 0.6 us of the 1.15).
static void norm_route(const volatile TtEp32NormJob &job) {
    const uint32_t noc = noc_base(job.router_noc);
    Broadcaster b = broadcaster(noc, job.router_rect, job.routers);
    for (uint32_t done = 0; done < TT_EP32_PAIR_BYTES; done += TT_EP32_PAIR_PACKET_BYTES) {
        broadcast_send(b, job.router_pair_addr + done, job.pair_addr + done, TT_EP32_PAIR_PACKET_BYTES, false);
    }
    broadcast_wait(b);
}

// This shard's range of the pair to shard 0.
static void norm_send_range(const volatile TtEp32NormJob &job) {
    const uint32_t local = noc_local_coord(NOC1_BASE), offset = pair_range_offset(job.shard);
    noc1_write(local, job.shard_coord[0], job.pair_addr + offset, job.pair_addr + offset, pair_range_bytes(job.shard));
}

// Each user's range to its rows (TtEp32NormJob rows_addr), then the count.
static void norm_send_rows(const volatile TtEp32NormJob &job) {
    const uint32_t local = noc_local_coord(NOC1_BASE);
    const uint32_t offset = residual_first(job.shard, TT_EP32_NORM_SHARDS) * uint32_t(sizeof(uint16_t));
    const uint32_t bytes = residual_elements(job.shard, TT_EP32_NORM_SHARDS) * uint32_t(sizeof(uint16_t));
    wait_for_word(*(const volatile uint32_t *)job.rows_ready_addr, job.rows_nonce);
    const volatile TtEp32Row *rows = (const volatile TtEp32Row *)job.rows_addr;
    for (uint32_t j = 0; j < 2u; ++j) {
        for (uint32_t k = 0; k < TT_EP32_TOP_K; ++k) {
            const volatile TtEp32Row &row = rows[(job.rows_user + j) * TT_EP32_TOP_K + k];
            noc1_write(local, row.coord, row.addr + offset, job.row_stage + j * bytes, bytes);
        }
    }
    noc1_wait_landed();
    noc1_count(local, job.rows_count_coord, job.rows_count_addr);
    noc1_wait_landed();
}

static void ep32_norm(const volatile TtEp32NormJob &job) {
    norm_shard(job);
    if (job.shard) {
        norm_send_range(job);
    } else {
        each_other_range(job, [](uint32_t addr, uint32_t bytes) { wait_packets_landed(addr, bytes, bytes); });
        if (job.routers) {
            norm_route(job);
        }
    }
    norm_pack_residuals(job);
    if (job.chooses) {
        constexpr uint32_t strip_bytes = 16u * sizeof(float);
        router_top4_setup<TT_EP32_EXPERTS>(job.logits_addr, job.scratch_addr);
        wait_packets_landed(job.logits_addr, TT_EP32_EXPERTS * sizeof(float), strip_bytes);
        static_assert(TT_EP32_TOP_K == 4u, "the chooser's SFPU top 4");
        TtEp32Top4 &top4 = *(TtEp32Top4 *)job.top4_addr;
        float selected[TT_EP32_TOP_K];
        router_top4_configured<TT_EP32_EXPERTS>(job.scratch_addr, top4.expert, selected);
        top4_weights(selected, (uint32_t *)top4.weight);
        arm_packets(job.logits_addr, TT_EP32_EXPERTS * sizeof(float), strip_bytes);
    }
    if (job.go_addr) {
        wait_for_word(*(const volatile uint32_t *)job.go_addr, job.nonce);
    }
    const uint32_t local = noc_local_coord(NOC1_BASE);
    if (job.top4_coord) {
        FENCE(); // The NoC reads the top 4 just stored.
        noc1_write(local, job.top4_coord, job.top4_send_addr, job.top4_addr, sizeof(TtEp32Top4));
    }
    send_writes(job.send_addr, job.sends);
    // Armed before the counts, which let the next use's ranges come.
    if (!job.shard) {
        each_other_range(job, [](uint32_t addr, uint32_t bytes) { arm_packets(addr, bytes, bytes); });
    }
    if (job.top4_coord) {
        noc1_count(local, job.top4_coord, job.top4_count_addr);
    }
    send_counts(job.count_list_addr, job.counts);
    if (job.rows_addr) {
        norm_send_rows(job);
    }
    FENCE(); // The host reads the residuals, the pair and the top 4.
}

static void ep32_router(const volatile TtEp32RouterJob &job) {
    static_assert(TT_EP32_CHIP_USERS == 4u, "the router's matmul takes a half block of 2 pairs");
    const uint32_t local = noc_local_coord(NOC1_BASE), strip = job.strip;
    wait_packets_landed(job.input_addr, TT_EP32_PAIRS_BYTES, TT_EP32_PAIR_PACKET_BYTES);
    matmul_begin<DataFormat::BF16, TT_EP32_INPUT_PAIRS, DataFormat::FP32>(TT_MVMUL_K_TILES);
    TTI_SETADCXX(2u, TT_EP32_PAIRS * matmul_pair_datums - 1u, 0u);
    matmul_block<DataFormat::BF16, TT_EP32_INPUT_PAIRS, DataFormat::FP32, true>(job.strip_addr, job.input_addr,
                                                                                job.output_addr, TT_MVMUL_K_TILES);
    matmul_end();
    arm_packets(job.input_addr, TT_EP32_PAIRS_BYTES, TT_EP32_PAIR_PACKET_BYTES);
    // No flag follows: the chooser watches the logits land (a flag after an acknowledged write cost about 0.3 us).
    for (uint32_t u = 0; u < TT_EP32_CHIP_USERS; ++u) {
        noc1_write(local, job.chooser_coord[u], job.logits_addr + strip * 16u * sizeof(float),
                   job.output_addr + u * 16u * sizeof(float), 16u * sizeof(float));
    }
    noc1_wait_landed();
}

// A block of 16 tokens' gate and up outputs, 512-byte tiles `gate_z` and `up_z` from `base`, into Dst for a SwiGLU
// body: gate in rows 16..31, up in 0..15.
static void swiglu_unpack(uint32_t base, uint32_t gate_z, uint32_t up_z) {
    swiglu_setup();
    set_base_cfg(L1Base::Unpack0, base);
    unpack_bf16_to_srca_bounds<256u>();
    TTI_SETADC(1u, 1u, 1u, 0u); // both tiles unpack to SrcA row 0
    unpack_bf16_to_srca_block(gate_z);
    unpack_bf16_to_srca_block(up_z);
    TTI_MOVA2D(0u, 0u, 0u, 2u, 16u);
    TTI_MOVA2D(0u, 8u, 0u, 2u, 24u);
    TTI_CLEARDVALID(1u, 0u);
    TTI_MOVA2D(0u, 0u, 0u, 2u, 0u);
    TTI_MOVA2D(0u, 8u, 0u, 2u, 8u);
    TTI_CLEARDVALID(1u, 0u);
    TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);
}

// The SwiGLU body's 16 rows to `output` as one K chunk of the down's input.
static void swiglu_pack(uint32_t output) {
    TTI_SETADC(1u, 0u, 2u, 0u); // restore source Z before subsequent kernels
    pack_dst_rows(0u, TT_EP32_TOKEN_BLOCK, output, 32u);
}

// One block of 16 tokens: the SwiGLU of the gate and up outputs, 512-byte tiles `gate_z` and `up_z` from `base`,
// packed to `output` as one K chunk of the down's input (swiglu_blocks, 16 rows at a time).
static void moe_swiglu(uint32_t base, uint32_t gate_z, uint32_t up_z, uint32_t output) {
    swiglu_unpack(base, gate_z, up_z);
    sfpu_swiglu_body<0u>();
    sfpu_swiglu_body<2u>();
    sfpu_swiglu_body<4u>();
    sfpu_swiglu_body<6u>();
    sfpu_swiglu_body<8u>();
    sfpu_swiglu_body<10u>();
    sfpu_swiglu_body<12u>();
    sfpu_swiglu_body<14u>();
    swiglu_pack(output);
}

// Hidden chunks on their way to their experts' hubs, as transaction 0 on NoC 1 (noc1_write): a chunk, then a count
// at the hub once it has landed.
struct MoeGather {
    uint32_t local;
    uint32_t hub, counter; // The hub and counter of the chunk in flight; no counter once counted.
};

static void moe_gather_flag(MoeGather &g) {
    if (!g.counter) {
        return;
    }
    noc1_wait_landed();
    noc1_count(g.local, g.hub, g.counter);
    g.counter = 0;
}

// A reader's `count` strips of `bytes`, `stride` apart from `weight`, through the `stages` buffers at slot[]
// (TtEp32MoeJob): strip k in buffer k % stages under that buffer's transaction, at most TT_EP32_MOE_FLIGHT reads
// outstanding (more queue up at the DRAM channel and starve its other readers), and up to `stages` strips ahead of
// compute. With an order, the ring's strip k is the reader's strip order[k].
struct StripRing {
    DramRef weight;
    uint32_t bytes, stride;
    const volatile uint32_t *slot;
    uint32_t stages, count;
    uint32_t issued, landed, consumed; // Strips.
    const uint8_t *order;
};

static uint32_t ring_strip(const StripRing &r, uint32_t k) {
    return r.order ? r.order[k] : k;
}

// Counts the reads landed, in order, read k having gone under transaction k % ids.
static void count_landed(uint32_t &landed, uint32_t issued, uint32_t ids) {
    while (landed < issued && noc_done_id(landed % ids)) {
        ++landed;
    }
}

// Counts the strips landed and reads more while there is room: called whenever the reader would otherwise wait.
static void ring_pump(StripRing &r) {
    count_landed(r.landed, r.issued, r.stages);
    while (r.issued < r.count && r.issued - r.consumed < r.stages && r.issued - r.landed < TT_EP32_MOE_FLIGHT) {
        const uint32_t b = r.issued % r.stages;
        mvmul_read_strip(r.weight, ring_strip(r, r.issued) * r.stride, r.bytes, r.slot[b], b);
        ++r.issued;
    }
}

// Waits for the nonce at `addr`, reading strips meanwhile.
static void ring_wait_flag(StripRing &r, uint32_t addr, uint32_t nonce) {
    for (;;) {
        FENCE();
        if (*(const volatile uint32_t *)addr == nonce) {
            return;
        }
        ring_pump(r);
    }
}

// compute(stage, strip) on each strip once it has landed, `strip` the reader's; its buffer takes another strip once
// compute is done with it (the pack's wait leaves the unpacker done).
template<typename Compute> static void ring_stream(StripRing &r, Compute compute) {
    for (uint32_t k = 0; k < r.count; ++k) {
        while (r.landed <= k) {
            ring_pump(r);
        }
        compute(r.slot[k % r.stages], ring_strip(r, k));
        ++r.consumed;
        ring_pump(r);
    }
}

// Down strip d's rows of round `round` in the table (TtEp32MoeJob rows_addr), `count` of them.
static const volatile TtEp32Row *moe_round_rows(const volatile TtEp32MoeJob &job, uint32_t d, uint32_t round,
                                                uint32_t *count) {
    const uint32_t tokens = job.blocks * TT_EP32_TOKEN_BLOCK, first = round * tokens;
    *count = first + tokens < TT_EP32_EXPERT_ROWS ? tokens : TT_EP32_EXPERT_ROWS - first;
    return (const volatile TtEp32Row *)job.rows_addr + (job.expert_base + job.down_expert[d]) * TT_EP32_EXPERT_ROWS +
           first;
}

// Down strip d's outputs of round `round`'s tokens, its tiles at `tiles`, to where their rows go (TtEp32MoeJob
// rows_coord); `pending` counts the writes in flight.
static void moe_strip_rows(const volatile TtEp32MoeJob &job, uint32_t d, uint32_t round, uint32_t tiles,
                           uint32_t &pending) {
    constexpr uint32_t slice = TT_MVMUL_TILE_DIM * sizeof(uint16_t);
    const uint32_t local = noc_local_coord(NOC1_BASE), s = job.down_strip[d];
    uint32_t count = 0;
    const volatile TtEp32Row *rows = moe_round_rows(job, d, round, &count);
    for (uint32_t t = 0; t < count; ++t) {
        if (rows[t].coord == TT_XFER_NONE) {
            continue;
        }
        noc1_write(local, rows[t].coord, rows[t].addr + s * slice, tiles + t * slice, slice);
        // At most 128 writes in flight, fewer than the NoC counts (noc_idle).
        if (++pending == 128u) {
            noc1_wait_landed();
            pending = 0;
        }
    }
}

// Round `round`'s down outputs of each token to where its row goes (TtEp32MoeJob rows_coord), but those of experts
// with no such round.
static void moe_rows(const volatile TtEp32MoeJob &job, uint32_t round, const uint32_t *rounds) {
    constexpr uint32_t tile = TT_EP32_TOKEN_BLOCK * TT_MVMUL_TILE_DIM * sizeof(uint16_t);
    wait_tensix(WAIT_PACK);
    wait_flags(job.rows_ready_addr, 1u, job.nonce);
    uint32_t pending = 0;
    for (uint32_t d = 0; d < job.downs; ++d) {
        if (rounds[job.down_expert[d]] > round) {
            moe_strip_rows(job, d, round, job.down_addr + d * job.blocks * tile, pending);
        }
    }
    noc1_wait_landed();
}

// Where round `round` leaves down strip d's tiles in DRAM (TtEp32MoeJob rounds_addr).
static uint32_t moe_staged_at(const volatile TtEp32MoeJob &job, uint32_t round, uint32_t d) {
    constexpr uint32_t tile = TT_EP32_TOKEN_BLOCK * TT_MVMUL_TILE_DIM * sizeof(uint16_t);
    return job.rounds_addr + (round * job.downs + d) * job.blocks * tile;
}

// Round `round`'s down outputs of the experts with a round after it to DRAM (TtEp32MoeJob rounds_addr), landed before
// the next round's take their tiles.
static void moe_stage_round(const volatile TtEp32MoeJob &job, uint32_t round, const uint32_t *rounds) {
    constexpr uint32_t tile = TT_EP32_TOKEN_BLOCK * TT_MVMUL_TILE_DIM * sizeof(uint16_t);
    const uint32_t local = noc_local_coord(NOC1_BASE), span = job.blocks * tile;
    wait_tensix(WAIT_PACK);
    for (uint32_t d = 0; d < job.downs; ++d) {
        if (rounds[job.down_expert[d]] > round + 1u) {
            noc1_write(local, job.rounds_coord, moe_staged_at(job, round, d), job.down_addr + d * span, span);
        }
    }
    noc1_wait_landed();
}

// The blocks a round of expert slot e takes, from the second word of its ready flag at addr + e * TT_EP32_FLAG_STRIDE:
// its tokens' pairs, or with `pairs` false its hidden layer's blocks (TtEp32HubJob, TtEp32SpillJob).
static uint32_t moe_used_blocks(const volatile TtEp32MoeJob &job, uint32_t addr, uint32_t e, bool pairs) {
    const uint32_t count = ((const volatile uint32_t *)(addr + e * TT_EP32_FLAG_STRIDE))[1];
    const uint32_t used = pairs ? (2u * count + TT_EP32_TOKEN_BLOCK - 1u) / TT_EP32_TOKEN_BLOCK : count;
    if (used > job.blocks) {
        ep32_fail(TT_EP32_ERROR_EXPERT_PAIRS);
        return job.blocks;
    }
    return used;
}

// Expert slot e's rounds, from the pairs routed to it (the third word of its tokens' ready flag).
static uint32_t moe_rounds(const volatile TtEp32MoeJob &job, uint32_t e) {
    const uint32_t total = ((const volatile uint32_t *)(job.input_ready_addr + e * TT_EP32_FLAG_STRIDE))[2];
    const uint32_t pairs = job.blocks * TT_EP32_TOKEN_BLOCK / 2u;
    return total > pairs ? (total + pairs - 1u) / pairs : 1u;
}

// The expert slot of the reader's strip k: a unit's gate or up strip, or a down strip.
static uint32_t moe_strip_expert(const volatile TtEp32MoeJob &job, uint32_t k) {
    return k < 2u * job.units ? job.unit_expert[k / 2u] : job.down_expert[k - 2u * job.units];
}

// Each strip's bias row at bias_addr (TtEp32MoeJob) over the strip's `blocks` tiles, by local copies that double
// the copied span each pass.
static void moe_expand_biases(const volatile TtEp32MoeJob &job) {
    constexpr uint32_t tile = TT_EP32_TOKEN_BLOCK * TT_MVMUL_TILE_DIM * sizeof(uint16_t);
    constexpr uint32_t row = TT_MVMUL_TILE_DIM * sizeof(uint16_t);
    const uint32_t local = noc_local_coord(NOC1_BASE), span = job.blocks * tile, gate_up = 2u * job.units;
    const uint32_t rows = gate_up + job.downs;
    const auto tiles = [&](uint32_t r) {
        return r < gate_up ? job.gate_addr + r * span : job.down_addr + (r - gate_up) * span;
    };
    for (uint32_t r = 0; r < rows; ++r) {
        noc1_write(local, local, tiles(r), job.bias_addr + r * row, row);
    }
    noc1_wait_landed();
    for (uint32_t done = row; done < span; done *= 2u) {
        const uint32_t bytes = span - done < done ? span - done : done;
        for (uint32_t r = 0; r < rows; ++r) {
            noc1_write(local, local, tiles(r) + done, tiles(r), bytes);
        }
        noc1_wait_landed();
    }
}

// The strips the MoE job has read ahead of it once it begins (TtEp32MoeJob prefetch_after): as many as the ring keeps
// in flight, since more slows the dispatch beside them.
static uint32_t moe_ahead(const volatile TtEp32MoeJob &job) {
    const uint32_t count = 2u * job.units + job.downs, ahead = 1u + TT_EP32_MOE_FLIGHT;
    return job.prefetch_after ? (ahead < count ? ahead : count) : 0u;
}

static void moe_read_ahead(const volatile TtEp32MoeJob &job) {
    for (uint32_t b = 1; b < moe_ahead(job); ++b) {
        mvmul_read_strip(DramRef{job.weight_coord, job.weight_addr}, b * job.weight_stride, TT_BFP8_STRIP_BYTES,
                         job.stage_slot[b], b);
    }
}

// Round `round` of the job (TtEp32MoeJob) over its `count` strips in `order` (none: all of them in turn).
static void moe_round(const volatile TtEp32MoeJob &job, uint32_t round, const uint32_t *rounds, const uint8_t *order,
                      uint32_t count) {
    constexpr uint32_t block_bytes = TT_EP32_EXPERT_BLOCK_BYTES;
    constexpr uint32_t tile = TT_EP32_TOKEN_BLOCK * TT_MVMUL_TILE_DIM * sizeof(uint16_t);
    const uint32_t units = job.units, blocks = job.blocks, slot_bytes = blocks * block_bytes;
    const uint32_t nonce = tt_nonce_add(job.nonce, round);
    MoeGather g{noc_local_coord(NOC1_BASE), 0u, 0u};
    uint32_t ready = 0, input_ready = 0; // Experts whose hidden layer and whose tokens have arrived, by bit.
    uint32_t used[TT_EP32_CHIP_EXPERTS] = {};
    bool down = false;
    volatile uint32_t *profile = (volatile uint32_t *)TT_EP32_PROFILE_ADDR;
    matmul_begin<DataFormat::BFP8, TT_EP32_INPUT_PAIRS>(TT_MVMUL_K_TILES);
    StripRing ring{{job.weight_coord, job.weight_addr},
                   TT_BFP8_STRIP_BYTES,
                   job.weight_stride,
                   job.stage_slot,
                   job.stages,
                   count,
                   round ? 0u : moe_ahead(job),
                   0u,
                   0u,
                   order};
    if (ring.issued) {
        mvmul_read_strip(ring.weight, 0u, TT_BFP8_STRIP_BYTES, job.stage_slot[0], 0u);
    }
    ring_pump(ring);
    moe_expand_biases(job);
    ring_stream(ring, [&](uint32_t stage, uint32_t strip) {
        profile[2u * strip] = wall_clock();
        if (strip < 2u * units) {
            const uint32_t u = strip / 2u, e = job.unit_expert[u], up = strip % 2u;
            if (!(input_ready >> e & 1u)) {
                ring_wait_flag(ring, job.input_ready_addr + e * TT_EP32_FLAG_STRIDE, nonce);
                input_ready |= 1u << e;
                used[e] = moe_used_blocks(job, job.input_ready_addr, e, true);
            }
            profile[2u * strip + 1u] = wall_clock();
            for (uint32_t b = 0; b < used[e]; ++b) {
                matmul_block<DataFormat::BFP8, TT_EP32_INPUT_PAIRS, DataFormat::BF16>(
                    stage, job.input_addr + e * slot_bytes + b * block_bytes,
                    job.gate_addr + ((up * units + u) * blocks + b) * tile, TT_MVMUL_K_TILES);
            }
            if (!up) {
                return;
            }
            // The previous chunk's flag first: it has landed, so the stage is free.
            moe_gather_flag(g);
            matmul_end();
            const uint32_t chunk = job.unit_chunk[u];
            g.hub = job.hub[e];
            for (uint32_t b = 0; b < used[e]; ++b) {
                moe_swiglu(job.gate_addr, u * blocks + b, (units + u) * blocks + b, job.stage_addr + b * tile);
                noc1_write(g.local, g.hub, job.hidden_addr + e * slot_bytes + b * block_bytes + chunk * tile,
                           job.stage_addr + b * tile, tile);
            }
            g.counter = job.count_addr + e * TT_EP32_FLAG_STRIDE;
            matmul_begin<DataFormat::BFP8, TT_EP32_INPUT_PAIRS>(TT_MVMUL_K_TILES);
            return;
        }
        const uint32_t d = strip - 2u * units, e = job.down_expert[d];
        if (!down) {
            down = true;
            matmul_end();
            matmul_begin<DataFormat::BFP8, TT_EP32_INPUT_BLOCKS>(TT_MVMUL_K_TILES);
        }
        if (!(ready >> e & 1u)) {
            moe_gather_flag(g);
            ring_wait_flag(ring, job.ready_addr + e * TT_EP32_FLAG_STRIDE, nonce);
            ready |= 1u << e;
            used[e] = moe_used_blocks(job, job.ready_addr, e, false);
        }
        profile[2u * strip + 1u] = wall_clock();
        for (uint32_t b = 0; b < used[e]; ++b) {
            matmul_block<DataFormat::BFP8, TT_EP32_INPUT_BLOCKS, DataFormat::BF16>(
                stage, job.hidden_addr + e * slot_bytes + b * block_bytes, job.down_addr + (d * blocks + b) * tile,
                TT_MVMUL_K_TILES);
        }
    });
    matmul_end();
    moe_gather_flag(g);
    noc1_wait_landed();
    if (job.rows_coord) {
        moe_rows(job, round, rounds);
    }
}

// Whether down strip d's round `round` has a row in the table.
static bool moe_round_sends(const volatile TtEp32MoeJob &job, uint32_t d, uint32_t round) {
    uint32_t count = 0;
    const volatile TtEp32Row *rows = moe_round_rows(job, d, round, &count);
    for (uint32_t t = 0; t < count; ++t) {
        if (rows[t].coord != TT_XFER_NONE) {
            return true;
        }
    }
    return false;
}

// A wave's down outputs (TtEp32MoeJob, TT_EP32_KIND_MOE_ROWS): each expert's last round's in place, its earlier
// rounds' those the wave's rows take, read back from DRAM over the gate and up tiles a round at a time.
static void ep32_moe_rows(const volatile TtEp32MoeJob &job) {
    constexpr uint32_t tile = TT_EP32_TOKEN_BLOCK * TT_MVMUL_TILE_DIM * sizeof(uint16_t);
    const uint32_t local = noc_local_coord(NOC0_BASE), span = job.blocks * tile;
    uint32_t rounds[TT_EP32_CHIP_EXPERTS] = {1u, 1u, 1u, 1u};
    uint32_t most = 1;
    for (uint32_t d = 0; d < job.downs; ++d) {
        const uint32_t e = job.down_expert[d];
        rounds[e] = moe_rounds(job, e);
        most = rounds[e] > most ? rounds[e] : most;
    }
    if (most > 1u && !job.rounds_addr) {
        ep32_fail(TT_EP32_ERROR_WAVE_ROUNDS);
        return;
    }
    wait_tensix(WAIT_PACK);
    wait_flags(job.rows_ready_addr, 1u, job.nonce);
    uint32_t pending = 0;
    for (uint32_t round = 0; round < most; ++round) {
        bool staged = false;
        for (uint32_t d = 0; d < job.downs; ++d) {
            if (round + 1u < rounds[job.down_expert[d]] && moe_round_sends(job, d, round)) {
                if (!staged) {
                    noc1_wait_landed();
                    pending = 0;
                    staged = true;
                }
                noc_read(NOC0_BASE, local, job.rounds_coord, moe_staged_at(job, round, d), job.gate_addr + d * span,
                         span, 0u);
            }
        }
        if (staged) {
            noc_wait_reads(NOC0_BASE, 0u);
        }
        for (uint32_t d = 0; d < job.downs; ++d) {
            const uint32_t e = job.down_expert[d];
            if (round < rounds[e]) {
                const uint32_t tiles = round + 1u < rounds[e] ? job.gate_addr : job.down_addr;
                moe_strip_rows(job, d, round, tiles + d * span, pending);
            }
        }
    }
    noc1_wait_landed();
    noc1_count(noc_local_coord(NOC1_BASE), job.rows_coord, job.rows_count_addr);
    noc1_wait_landed();
}

// Once round `round`'s down strips are done, one at each hub whose expert has a round after it (TtEp32MoeJob
// downs_addr).
static void moe_downs_done(const volatile TtEp32MoeJob &job, uint32_t round, const uint32_t *rounds) {
    const uint32_t local = noc_local_coord(NOC1_BASE);
    uint32_t counted = 0; // By bit.
    wait_tensix(WAIT_PACK);
    for (uint32_t d = 0; d < job.downs; ++d) {
        const uint32_t e = job.down_expert[d];
        if (rounds[e] > round + 1u && !(counted >> e & 1u)) {
            counted |= 1u << e;
            noc1_count(local, job.hub[e], job.downs_addr + e * TT_EP32_FLAG_STRIDE);
        }
    }
    noc1_wait_landed();
}

static void ep32_moe(const volatile TtEp32MoeJob &job) {
    const uint32_t strips = 2u * job.units + job.downs;
    uint32_t rounds[TT_EP32_CHIP_EXPERTS] = {1u, 1u, 1u, 1u};
    moe_round(job, 0u, rounds, nullptr, strips);
    // Every expert of its strips has sent its first round's tokens by now, and with them its pairs.
    uint32_t most = 1;
    for (uint32_t k = 0; k < strips; ++k) {
        const uint32_t e = moe_strip_expert(job, k);
        rounds[e] = moe_rounds(job, e);
        most = rounds[e] > most ? rounds[e] : most;
    }
    moe_downs_done(job, 0u, rounds);
    if (job.rounds_addr) {
        moe_stage_round(job, 0u, rounds);
    }
    uint8_t order[3u * TT_EP32_MAX_UNITS];
    for (uint32_t round = 1; round < most; ++round) {
        uint32_t count = 0;
        for (uint32_t k = 0; k < strips; ++k) {
            order[count] = uint8_t(k);
            count += rounds[moe_strip_expert(job, k)] > round;
        }
        moe_round(job, round, rounds, order, count);
        moe_downs_done(job, round, rounds);
        if (job.rounds_addr) {
            moe_stage_round(job, round, rounds);
        }
    }
    const uint32_t local = noc_local_coord(NOC1_BASE);
    if (job.rows_coord) {
        noc1_count(local, job.rows_coord, job.rows_count_addr);
        noc1_wait_landed();
    }
    if (job.done_coord) {
        noc1_count(local, job.done_coord, job.done_addr);
        noc1_wait_landed();
    }
}

// The pairs of this chip's experts' tokens among the landed messages, to their experts' blocks (ep32.h,
// TtEp32PickJob). Pair p of message m is bit TT_EP32_PAIRS m + p of an expert's picks.
static void ep32_pick(const volatile TtEp32PickJob &job) {
    const uint32_t local = noc_local_coord(NOC1_BASE), messages = job.messages, bytes = job.message_bytes;
    uint32_t picks[TT_EP32_CHIP_EXPERTS] = {};
    for (uint32_t m = 0; m < messages; ++m) {
        const uint32_t at = job.message_addr + m * bytes;
        if (m == job.own_message) {
            take_count(job.own_count_addr, job.own_count);
        } else {
            wait_packets_landed(at, bytes, bytes / TT_EP32_DISPATCH_PIECES);
        }
        noc1_write(local, job.map_coord, job.routes_addr + job.source[m] * sizeof(TtEp32Route),
                   at + TT_EP32_ROUTE_OFFSET, sizeof(TtEp32Route));
        const volatile TtEp32Route &route = *(const volatile TtEp32Route *)(at + TT_EP32_ROUTE_OFFSET);
        for (uint32_t u = 0; u < TT_EP32_CHIP_USERS; ++u) {
            for (uint32_t k = 0; k < TT_EP32_TOP_K; ++k) {
                const uint32_t e = route.expert[u][k] - job.first_expert;
                if (e < TT_EP32_CHIP_EXPERTS) {
                    picks[e] |= 1u << (TT_EP32_PAIRS * m + u / 2u);
                }
            }
        }
    }
    // Each expert's first slot: one add per expert, all in flight at once. A returned slot can fail to reach L1
    // although its response is counted (TtEp32AttnJob), so each lands over no slot, and one that has not fails the job.
    const uint32_t first = job.stage_addr;
    constexpr uint32_t no_slot = ~0u;
    for (uint32_t e = 0; e < TT_EP32_CHIP_EXPERTS; ++e) {
        *(volatile uint32_t *)(first + e * TT_EP32_FLAG_STRIDE) = no_slot;
    }
    FENCE();
    for (uint32_t e = 0; e < TT_EP32_CHIP_EXPERTS; ++e) {
        uint32_t count = 0;
        for (uint32_t bits = picks[e]; bits; bits &= bits - 1u) {
            ++count;
        }
        if (count) {
            noc_atomic_add(NOC1_BASE, local, job.hub[e], job.slot_addr + e * TT_EP32_FLAG_STRIDE,
                           first + e * TT_EP32_FLAG_STRIDE, count, 0u);
        }
    }
    noc1_wait_landed();
    for (uint32_t e = 0; e < TT_EP32_CHIP_EXPERTS; ++e) {
        if (picks[e] && !ep32_atomic_returned(first + e * TT_EP32_FLAG_STRIDE, no_slot)) {
            ep32_fail(TT_EP32_ERROR_ATOMIC_LOST);
            return;
        }
    }
    uint32_t staged = first + TT_EP32_CHIP_EXPERTS * TT_EP32_FLAG_STRIDE;
    for (uint32_t e = 0; e < TT_EP32_CHIP_EXPERTS; ++e) {
        uint32_t slot = *(const volatile uint32_t *)(first + e * TT_EP32_FLAG_STRIDE);
        for (uint32_t bits = picks[e]; bits; bits &= bits - 1u, ++slot) {
            if (slot >= TT_EP32_EXPERT_SLOTS) {
                ep32_fail(TT_EP32_ERROR_EXPERT_PAIRS);
                break;
            }
            const uint32_t bit = uint32_t(__builtin_ctz(bits)), m = bit / TT_EP32_PAIRS, pair = bit % TT_EP32_PAIRS;
            const bool spilled = slot >= job.expert_pairs;
            noc1_write(local, spilled ? job.spill_coord[e] : job.hub[e],
                       spilled ? job.spill_addr[e] + (slot - job.expert_pairs) * TT_EP32_PAIR_BYTES
                               : job.block_addr[e] + slot * TT_EP32_PAIR_BYTES,
                       job.message_addr + m * bytes + pair * TT_EP32_PAIR_BYTES, TT_EP32_PAIR_BYTES);
            volatile TtEp32MapEntry *entry = (volatile TtEp32MapEntry *)staged;
            for (uint32_t h = 0; h < 2u; ++h) {
                entry[h].nonce = job.nonce;
                entry[h].source = job.source[m];
                entry[h].user = 2u * pair + h;
            }
            FENCE(); // The NoC reads the entries just stored.
            noc1_write(local, job.map_coord,
                       job.map_addr + (e * TT_EP32_EXPERT_ROWS + 2u * slot) * sizeof(TtEp32MapEntry), staged,
                       2u * sizeof(TtEp32MapEntry));
            staged += 2u * sizeof(TtEp32MapEntry);
        }
    }
    noc1_wait_landed();
    for (uint32_t e = 0; e < TT_EP32_CHIP_EXPERTS; ++e) {
        noc1_count(local, job.hub[e], job.done_addr + e * TT_EP32_FLAG_STRIDE);
    }
    noc1_count(local, job.map_coord, job.map_count_addr);
    noc1_wait_landed();
    // The pairs have landed on their hubs; the other chips' messages are armed for the next layer's.
    for (uint32_t m = 0; m < messages; ++m) {
        if (m != job.own_message) {
            arm_packets(job.message_addr + m * bytes, bytes, bytes / TT_EP32_DISPATCH_PIECES);
        }
    }
}

// A sized all-to-all's lists on this chip's ends (ep32.h, TtEp32SizeJob). The stage holds each TX entry's slot and its
// end's coordinate, then each end's lists, each end's config, each destination's tail, then the start word.
static_assert(sizeof(TtXferConfig) % 16u == 0u && TT_ETH_CONFIG_ADDR % 16u == 0u && TT_XFER_LIST_BYTES % 16u == 0u);

// Owner o's routes, `bytes` apart from `addr`.
static const volatile TtEp32Route &route_of(uint32_t addr, uint32_t bytes, uint32_t o) {
    return *(const volatile TtEp32Route *)(addr + o * bytes);
}

// A size job's owner o's routes (TtEp32SizeJob routes_message).
static const volatile TtEp32Route &size_route(const volatile TtEp32SizeJob &job, uint32_t o) {
    return route_of(job.routes_addr, job.routes_message ? job.routes_message : sizeof(TtEp32Route), o);
}

// The routes (TtEp32SizeJob): this chip's producers' count, then with routes_message every other owner's message,
// armed again once landed.
static void size_take_routes(const volatile TtEp32SizeJob &job) {
    take_count(job.maps_count_addr, job.pickers);
    const uint32_t bytes = job.routes_message;
    for (uint32_t o = 0; bytes && o < job.chips; ++o) {
        if (o != job.chip) {
            wait_packets_landed(job.routes_addr + o * bytes, bytes, bytes);
            arm_packets(job.routes_addr + o * bytes, bytes, bytes);
        }
    }
}

// Rows per (source, dest) pair from every owner's routes, at pair source * chips + dest of `local` (in the BRISC's
// local memory, which it reads in a cycle where L1 takes tens).
static void size_counts(const volatile TtEp32SizeJob &job, uint16_t *local) {
    const uint32_t chips = job.chips;
    // Dispatch counts go to row o, the combine's to column o.
    const uint32_t row_step = job.dispatch ? chips : 1u, chip_step = job.dispatch ? 1u : chips;
    for (uint32_t i = 0; i < chips * chips; ++i) {
        local[i] = 0u;
    }
    for (uint32_t o = 0; o < chips; ++o) {
        const volatile uint32_t *expert = &size_route(job, o).expert[0][0];
        uint16_t *row = local + o * row_step;
        for (uint32_t i = 0; i < TT_EP32_CHIP_USERS * TT_EP32_TOP_K; ++i) {
            ++row[expert[i] / TT_EP32_CHIP_EXPERTS * chip_step];
        }
    }
}

// Rows of a pair with `rows` rows before round `r` of `rounds`: each round but the last carries ceil(rows / rounds).
// One round, the usual, takes no division (about 35 cycles each on the BRISC).
static uint32_t size_round_at(uint32_t rows, uint32_t rounds, uint32_t r) {
    if (rounds == 1u) {
        return r ? rows : 0u;
    }
    const uint32_t at = r * ((rows + rounds - 1u) / rounds);
    return at < rows ? at : rows;
}

[[gnu::always_inline]] static inline uint32_t size_round_rows(uint32_t rows, uint32_t rounds, uint32_t r) {
    return size_round_at(rows, rounds, r + 1u) - size_round_at(rows, rounds, r);
}

// The round that carries a pair's last rows.
static uint32_t size_last_round(uint32_t rows, uint32_t rounds) {
    return rows && rounds > 1u ? (rows - 1u) / ((rows + rounds - 1u) / rounds) : 0u;
}

// Where row j of this chip's piece to chip c goes (TtEp32SizeJob): for the piece's first round, its TX slot at
// own_coord and own_slot, for a later round its place in DRAM (stage_off rows on from stage_dram), or this chip's own
// landing at `local`.
struct SizePlaces {
    const uint16_t *counts; // size_counts'.
    const uint32_t *own_coord, *own_slot, *stage_off;
    uint32_t rounds, local;
};

static TtEp32Row size_place(const volatile TtEp32SizeJob &job, const SizePlaces &p, uint32_t c, uint32_t j) {
    const uint32_t chip = job.chip, row = job.row_bytes;
    if (c == chip) {
        return {job.land_coord, p.local + j * row};
    }
    if (j < size_round_at(p.counts[chip * job.chips + c], p.rounds, 1u)) {
        return {p.own_coord[c], p.own_slot[c] + j * row};
    }
    return {job.stage_coord, job.stage_dram + (p.stage_off[c] + j) * row};
}

// Where each of this chip's experts' tokens goes, [expert][TT_EP32_EXPERT_ROWS]; the table's entries.
static uint32_t size_combine_rows(const volatile TtEp32SizeJob &job, const SizePlaces &p) {
    const uint32_t wave = job.waves > 1u ? job.wave : 0u;
    TtEp32Row *rows = (TtEp32Row *)job.rows_addr;
    for (uint32_t e = 0; e < TT_EP32_CHIP_EXPERTS; ++e) {
        for (uint32_t t = 0; t < TT_EP32_EXPERT_ROWS; ++t) {
            const volatile TtEp32MapEntry &map =
                ((const volatile TtEp32MapEntry *)job.maps_addr)[e * TT_EP32_EXPERT_ROWS + t];
            TtEp32Row &r = rows[e * TT_EP32_EXPERT_ROWS + t];
            r = {TT_XFER_NONE, 0u};
            if (map.nonce != job.nonce || map.user / TT_EP32_CHIP_USERS != wave) {
                continue;
            }
            const uint32_t o = map.source, u = map.user % TT_EP32_CHIP_USERS;
            const auto expert = [&](uint32_t user, uint32_t k) { return size_route(job, o).expert[user][k]; };
            uint32_t k = 0;
            while (k < TT_EP32_TOP_K && expert(u, k) != job.first_expert + e) {
                ++k;
            }
            if (k < TT_EP32_TOP_K) {
                r = size_place(job, p, o, tt_ep32_route_row(expert, job.chip, u, k));
            }
        }
    }
    return TT_EP32_CHIP_EXPERTS * TT_EP32_EXPERT_ROWS;
}

// Where each of this chip's users' rows goes, [user][rank]; the table's entries.
static uint32_t size_dispatch_rows(const volatile TtEp32SizeJob &job, const SizePlaces &p) {
    const volatile TtEp32Route &route = size_route(job, job.chip);
    const auto expert = [&](uint32_t user, uint32_t k) { return route.expert[user][k]; };
    TtEp32Row *rows = (TtEp32Row *)job.rows_addr;
    for (uint32_t u = 0; u < TT_EP32_CHIP_USERS; ++u) {
        for (uint32_t k = 0; k < TT_EP32_TOP_K; ++k) {
            const uint32_t c = expert(u, k) / TT_EP32_CHIP_EXPERTS;
            rows[u * TT_EP32_TOP_K + k] = size_place(job, p, c, tt_ep32_route_row(expert, c, u, k));
        }
    }
    return TT_EP32_CHIP_USERS * TT_EP32_TOP_K;
}

// A row table of `entries` at rows_addr to the producers on the `tiles` tiles of `rect`, then its flag, staged at
// `scratch` (TtEp32SizeJob, TtEp32RouteJob).
static void send_row_table(uint32_t rows_addr, uint32_t entries, uint32_t rect, uint32_t tiles, uint32_t ready_addr,
                           uint32_t flag, uint32_t scratch) {
    if (!tiles) {
        return;
    }
    *(volatile uint32_t *)scratch = flag;
    Broadcaster b = broadcaster(NOC1_BASE, rect, tiles);
    FENCE(); // The NoC reads the table and flag just stored.
    broadcast_send(b, rows_addr, rows_addr, entries * sizeof(TtEp32Row), true);
    broadcast_wait(b);
    broadcast_send(b, ready_addr, scratch, sizeof(uint32_t), true);
    broadcast_wait(b);
}

// The row table (TtEp32SizeJob), then it and its flag, the nonce plus the wave staged at `scratch`, to the producers.
static void size_rows(const volatile TtEp32SizeJob &job, const SizePlaces &p, uint32_t scratch) {
    const uint32_t entries = job.dispatch ? size_dispatch_rows(job, p) : size_combine_rows(job, p);
    send_row_table(job.rows_addr, entries, job.rows_rect, job.rows_tiles, job.rows_ready_addr,
                   tt_nonce_add(job.nonce, job.wave), scratch);
}

// Waits until each ETH end at coords[e * stride] has written its result of transfer `run`, `nonce`, or a later one's
// (eth_abi.h): an end the next transfers leave idle may run on into the next step before the wait reads it, and a run's
// nonces count up in a launch (tt_nonce_before).
static void wait_ends_done(const volatile uint32_t *coords, uint32_t ends, uint32_t stride, uint32_t run,
                           uint32_t nonce, uint32_t scratch) {
    for (uint32_t e = 0; e < ends; ++e) {
        while (tt_nonce_before(read_remote_word(coords[e * stride], TT_XFER_RESULT_ADDR(run), scratch), nonce)) {
        }
    }
}

// On NoC 1, as read_remote_word.
static void ep32_gate(const volatile TtEp32GateJob &job) {
    const uint32_t local = noc_local_coord(NOC1_BASE), tails = job.tails, ends = job.ends;
    const uint32_t scratch = job.stage_addr + tails * 32u, starts = scratch + 16u;
    if (job.wait_run != TT_XFER_NONE) {
        wait_ends_done(job.end_coord, ends, 1u, job.wait_run, job.wait_nonce, scratch);
    }
    if (job.count) {
        take_count(job.count_addr, job.count);
    }
    uint32_t *tail = (uint32_t *)job.stage_addr;
    for (uint32_t t = 0; t < tails; ++t, tail += 8u) {
        for (uint32_t w = 0; w < 8u; ++w) {
            tail[w] = w == 4u ? job.tail_tag[t] : 0u;
        }
    }
    FENCE(); // The NoC reads the tails just stored.
    for (uint32_t t = 0; t < tails; ++t) {
        noc1_write(local, job.tail_coord[t], job.tail_addr[t], job.stage_addr + t * 32u, 32u);
    }
    noc1_wait_landed();
    // A NoC write keeps its source's offset within 16 bytes.
    const uint32_t start_addr = TT_XFER_CONFIG_ADDR(job.run) + __builtin_offsetof(TtXferConfig, start);
    const uint32_t now = PHYS_RD32(WALL_CLOCK);
    for (uint32_t e = 0; e < job.posts; ++e) {
        PHYS_WR32(starts + e * 16u + start_addr % 16u, now + job.clock_offset[e]);
    }
    FENCE(); // The NoC reads the starts just stored.
    for (uint32_t e = 0; e < job.posts; ++e) {
        noc1_write(local, job.end_coord[e], start_addr, starts + e * 16u + start_addr % 16u, 4u);
    }
    for (uint32_t w = 0; w < job.waiters; ++w) {
        noc1_write(local, job.waiter_coord[w], job.go_addr, TT_EP32_NONCE_ADDR, sizeof(uint32_t));
    }
    noc1_wait_landed();
    if (job.go_tiles) {
        Broadcaster b = broadcaster(NOC1_BASE, job.go_rect, job.go_tiles);
        broadcast_send(b, job.go_addr, TT_EP32_NONCE_ADDR, sizeof(uint32_t), true);
        broadcast_wait(b);
    }
}

// The TX entries of a size job's ends.
static uint32_t size_tx_entries(const volatile TtEp32SizeEnd *shape, uint32_t ends) {
    uint32_t n = 0;
    for (uint32_t e = 0; e < ends; ++e) {
        for (uint32_t s = 0; s < shape[e].tx_streams; ++s) {
            n += shape[e].tx_count[s];
        }
    }
    return n;
}

// The RX entries of a size job's ends.
static uint32_t size_rx_entries(const volatile TtEp32SizeEnd *shape, uint32_t ends) {
    uint32_t n = 0;
    for (uint32_t e = 0; e < ends; ++e) {
        for (uint32_t s = 0; s < shape[e].rx_streams; ++s) {
            n += shape[e].rx_count[s];
        }
    }
    return n;
}

// The fewest rounds, up to TT_EP32_SIZE_MAX_ROUNDS (0 for none), in which every link of the plan (the shape's link
// table) carries a round's pieces of both its directions within `span` bytes: the first round's, which are the most.
// `counts` is size_counts' local copy; the pairs are read a word (two) at a time.
static uint32_t size_rounds(const volatile uint32_t *links, const uint16_t *counts, uint32_t row, uint32_t span) {
    for (uint32_t rounds = 1; rounds <= TT_EP32_SIZE_MAX_ROUNDS; ++rounds) {
        bool fits = true;
        const volatile uint32_t *link = links + 1;
        for (uint32_t l = 0; l < links[0] && fits; ++l) {
            const uint32_t n = link[0];
            uint32_t rows = 0, pieces = 0;
            const auto add = [&](uint32_t pair) {
                const uint32_t r = size_round_at(counts[pair], rounds, 1u);
                rows += r;
                pieces += r != 0u;
            };
            for (uint32_t w = 0; w < n / 2u; ++w) {
                const uint32_t pairs = link[1u + w];
                add(pairs & 0xffffu);
                add(pairs >> 16);
            }
            if (n % 2u) {
                add(link[1u + n / 2u] & 0xffffu);
            }
            fits = rows * row + pieces * TT_XFER_TAIL_BYTES <= span;
            link += 1u + (n + 1u) / 2u;
        }
        if (fits) {
            return rounds;
        }
    }
    return 0u;
}

// Each source's tail on the landing, from a line of sentinels staged at the stage.
static void size_arm_landing(const volatile TtEp32SizeJob &job, const uint16_t *counts, const uint32_t *land_off) {
    const uint32_t chips = job.chips, chip = job.chip, local = noc_local_coord(NOC0_BASE);
    uint32_t *line = (uint32_t *)job.stage_addr;
    for (uint32_t w = 0; w < TT_XFER_TAIL_BYTES / 4u; ++w) {
        line[w] = TT_EP32_LANDING_SENTINEL;
    }
    FENCE(); // The NoC reads the line just stored.
    for (uint32_t c = 0; c < chips; ++c) {
        const uint32_t rows = counts[c * chips + chip];
        if (rows) {
            noc_write(NOC0_BASE, local, job.land_coord, job.land_addr + land_off[c] + rows * job.row_bytes,
                      job.stage_addr, TT_XFER_TAIL_BYTES, 0u, true);
        }
    }
    noc_wait_done(NOC0_BASE, 0u);
}

static void ep32_size(const volatile TtEp32SizeJob &job) {
    constexpr uint32_t max_tx = TT_EP32_SIZE_MAX_TX;
    // An end's TX slots from the bottom of the job's slots, its RX slots in the same order against the top: a piece's
    // RX slot on the peer is at its TX slot's offset from the top less the TX slots' bytes, which the peer's RX takes.
    const uint32_t tx_base = job.slot_base, slot_end = job.slot_end, span = slot_end - tx_base;
    const uint32_t list_addr = TT_XFER_LIST_ADDR(job.run);
    const uint32_t config_addr = TT_XFER_CONFIG_ADDR(job.run);
    const uint32_t ends = *(const volatile uint32_t *)job.shape_addr;
    const volatile TtEp32SizeEnd *shape = (const volatile TtEp32SizeEnd *)(job.shape_addr + 4u);
    const uint32_t chips = job.chips, chip = job.chip, row = job.row_bytes, nonce = job.nonce;
    const uint32_t tx_entries = size_tx_entries(shape, ends);
    if (ends > TT_EP32_SIZE_ENDS || chips > TT_EP32_CHIPS || tx_entries > max_tx) {
        ep32_fail(TT_EP32_ERROR_SIZE_LIMITS);
        return;
    }
    size_take_routes(job);
    uint16_t local_counts[TT_EP32_CHIPS * TT_EP32_CHIPS];
    size_counts(job, local_counts);
    const uint16_t *counts = local_counts;
    const uint32_t local = noc_local_coord(NOC0_BASE);
    uint32_t *tx_src = (uint32_t *)job.stage_addr, *tx_coord = tx_src + max_tx;
    const uint32_t lists = job.stage_addr + 2u * max_tx * 4u;
    // Each end's config, then each destination's tail of this chip's pieces.
    TtXferConfig *configs = (TtXferConfig *)(lists + ends * TT_XFER_LIST_BYTES);
    uint32_t *tails = (uint32_t *)(configs + ends);
    uint32_t own_coord[TT_EP32_CHIPS], own_slot[TT_EP32_CHIPS];
    const volatile TtEp32SizeTx *tx_entry = (const volatile TtEp32SizeTx *)(shape + ends);
    const volatile TtEp32SizeRx *rx_entry = (const volatile TtEp32SizeRx *)(tx_entry + tx_entries);
    volatile uint32_t *need = (volatile uint32_t *)TT_EP32_PROFILE_ADDR;
    // Each end's TX and RX bytes in round r of `n`, which the host prints on a failure; false if an end's pass its
    // slots.
    const auto measure = [&](uint32_t n, uint32_t r) {
        bool fits = true;
        for (uint32_t e = 0, t = 0, y = 0; e < ends; ++e) {
            uint32_t tx = 0, rx = 0;
            for (uint32_t s = 0; s < shape[e].tx_streams; ++s) {
                for (uint32_t i = 0; i < shape[e].tx_count[s]; ++i, ++t) {
                    const uint32_t rows = size_round_rows(counts[tx_entry[t].pair], n, r);
                    tx += rows ? rows * row + TT_XFER_TAIL_BYTES : 0u;
                }
            }
            for (uint32_t s = 0; s < shape[e].rx_streams; ++s) {
                for (uint32_t i = 0; i < shape[e].rx_count[s]; ++i, ++y) {
                    const uint32_t rows = size_round_rows(counts[rx_entry[y].pair], n, r);
                    rx += rows ? rows * row + TT_XFER_TAIL_BYTES : 0u;
                }
            }
            need[e] = tx;
            need[TT_EP32_SIZE_ENDS + e] = rx;
            fits = fits && tx + rx <= span;
        }
        return fits;
    };
    const uint32_t rounds =
        size_rounds((const volatile uint32_t *)(rx_entry + size_rx_entries(shape, ends)), local_counts, row, span);
    const uint32_t waves = job.waves > 1u ? job.waves : 1u, wave = waves > 1u ? job.wave : 0u;
    if (!rounds || (waves > 1u && rounds > 1u)) {
        measure(TT_EP32_SIZE_MAX_ROUNDS, 0u);
        ep32_fail(TT_EP32_ERROR_SIZE_SLOTS);
        return;
    }
    const auto bytes = [&](uint32_t pair, uint32_t r) { return size_round_rows(counts[pair], rounds, r) * row; };
    // A piece's tag in round r: its own in the round with its last rows, which land with their tail, and one
    // TT_EP32_SIZE_ROUND_TAGS apart in the others, so that no slot holds a tag of the round before; a wave's are its
    // round's.
    const auto tag = [&](uint32_t base, uint32_t pair, uint32_t piece, uint32_t r) {
        return base + piece + 1u + wave * TT_EP32_SIZE_ROUND_TAGS +
               (r == size_last_round(counts[pair], rounds) ? 0u : (r + 1u) * TT_EP32_SIZE_ROUND_TAGS);
    };
    uint32_t land_off[TT_EP32_CHIPS], stage_off[TT_EP32_CHIPS], off = 0, staged = 0;
    for (uint32_t c = 0; c < chips; ++c) {
        land_off[c] = off;
        off += counts[c * chips + chip] * row + TT_XFER_TAIL_BYTES;
        stage_off[c] = staged;
        staged += counts[chip * chips + c];
    }
    if (off > job.land_bytes) {
        ep32_fail(TT_EP32_ERROR_SIZE_LAND);
        return;
    }
    for (uint32_t c = 0; c < chips; ++c) {
        ((uint32_t *)job.counts_addr)[c] = counts[c * chips + chip];
    }
    if (job.dispatch) {
        size_arm_landing(job, counts, land_off);
    }
    uint32_t sizes[TT_EP32_SIZE_ENDS];
    // Round r's lists, configs and own pieces' tails in the stage, and each own piece's slot; false if an end's
    // pieces pass its slots.
    const auto build = [&](uint32_t r) {
        if (!measure(rounds, r)) {
            return false;
        }
        uint32_t t = 0, tx_bytes[TT_EP32_SIZE_ENDS];
        for (uint32_t c = 0; c < chips; ++c) {
            own_coord[c] = TT_XFER_NONE;
        }
        for (uint32_t e = 0; e < ends; ++e) {
            const volatile TtEp32SizeEnd &x = shape[e];
            uint32_t at = 0;
            for (uint32_t s = 0; s < x.tx_streams; ++s) {
                for (uint32_t i = 0; i < x.tx_count[s]; ++i, ++t) {
                    const uint32_t size = bytes(tx_entry[t].pair, r);
                    tx_src[t] = tx_base + at;
                    tx_coord[t] = tt_xfer_push(x.coord, s);
                    at += size ? size + TT_XFER_TAIL_BYTES : 0u;
                }
            }
            tx_bytes[e] = at;
        }
        uint32_t tx = 0, rx = 0;
        // Pieces with no rows leave both ends' lists: every chip has the same counts.
        for (uint32_t e = 0; e < ends; ++e) {
            const volatile TtEp32SizeEnd &x = shape[e];
            TtXferTx *tx_list = (TtXferTx *)(lists + e * TT_XFER_LIST_BYTES);
            TtXferConfig &config = configs[e];
            config.tx_streams = x.tx_streams;
            config.rx_streams = x.rx_streams;
            config.idle = 0u;
            config.rounds = rounds * waves;
            config.round_step = 0u;
            config.waves = 1u;
            config.wave_step = 0u;
            config.slot_sets = 1u;
            config.slot_stride = 0u;
            config.land_parity = 0u;
            config.sent_notify = 0u;
            config.refeed = 0u;
            config.own_streams = 0u;
            config.routed = 0u;
            uint32_t n = 0;
            for (uint32_t s = 0; s < x.tx_streams; ++s) {
                config.tx_list[s] = list_addr + n * sizeof(TtXferTx);
                const uint32_t first = n;
                for (uint32_t i = 0; i < x.tx_count[s]; ++i, ++tx) {
                    const uint32_t pair = tx_entry[tx].pair, piece = tx_entry[tx].piece, size = bytes(pair, r);
                    if (!size) {
                        continue;
                    }
                    const uint32_t src = tx_src[tx], piece_tag = tag(job.list_nonce, pair, piece, r);
                    tx_list[n++] = {src, slot_end - tx_bytes[e] + (src - tx_base), size + TT_XFER_TAIL_BYTES, piece_tag,
                                    piece_tag};
                    if (pair / chips != chip) {
                        continue;
                    }
                    const uint32_t dest = pair % chips;
                    own_coord[dest] = x.coord;
                    own_slot[dest] = src;
                    for (uint32_t w = 0; w < TT_XFER_TAIL_BYTES / 4u; ++w) {
                        tails[dest * 8u + w] = w % 4u ? 0u : tag(nonce, pair, piece, r);
                    }
                }
                config.tx_count[s] = n - first;
            }
            TtXferRx *rx_list = (TtXferRx *)(tx_list + n);
            const uint32_t rx_base = slot_end - need[TT_EP32_SIZE_ENDS + e];
            uint32_t at = 0, m = 0;
            for (uint32_t s = 0; s < x.rx_streams; ++s) {
                config.rx_list[s] = list_addr + n * sizeof(TtXferTx) + m * sizeof(TtXferRx);
                const uint32_t first = m;
                for (uint32_t i = 0; i < x.rx_count[s]; ++i, ++rx) {
                    const volatile TtEp32SizeRx &y = rx_entry[rx];
                    const uint32_t pair = y.pair, size = bytes(pair, r), rows = counts[pair];
                    if (!size) {
                        continue;
                    }
                    // A pair's rounds land in turn; the last with the tail that shows them all landed.
                    const bool last = r == size_last_round(rows, rounds);
                    TtXferRx &l = rx_list[m++];
                    l.slot = rx_base + at;
                    l.bytes = size;
                    l.tag = tag(job.list_nonce, pair, y.piece, r);
                    l.land_coord = y.land ? job.land_coord : TT_XFER_NONE;
                    l.land_addr = job.land_addr + land_off[pair / chips] + size_round_at(rows, rounds, r) * row;
                    l.land_bytes = size + (last ? TT_XFER_TAIL_BYTES : 0u);
                    for (uint32_t p = 0; p < TT_XFER_PUSHES; ++p) {
                        l.push_coord[p] = y.push[p] == TT_XFER_NONE ? TT_XFER_NONE : tx_coord[y.push[p]];
                        l.push_addr[p] = y.push[p] == TT_XFER_NONE ? 0u : tx_src[y.push[p]];
                    }
                    at += size + TT_XFER_TAIL_BYTES;
                }
                config.rx_count[s] = m - first;
            }
            sizes[e] = n * sizeof(TtXferTx) + m * sizeof(TtXferRx);
        }
        return true;
    };
    // The config from tx_streams on: its source keeps the destination's offset within 16 bytes.
    constexpr uint32_t streams_offset = __builtin_offsetof(TtXferConfig, tx_streams);
    const auto send_lists = [&]() {
        for (uint32_t e = 0; e < ends; ++e) {
            const uint32_t coord = shape[e].coord;
            if (sizes[e]) {
                noc_write(NOC0_BASE, local, coord, list_addr, lists + e * TT_XFER_LIST_BYTES, sizes[e], 0u, true);
            }
            noc_write(NOC0_BASE, local, coord, config_addr + streams_offset, uint32_t(&configs[e]) + streams_offset,
                      sizeof(TtXferConfig) - streams_offset, 0u, true);
        }
        noc_wait_done(NOC0_BASE, 0u);
    };
    // Each end's start, now on its clock, from its staged config: a NoC write keeps its source's offset within 16
    // bytes.
    const auto post_starts = [&]() {
        constexpr uint32_t start_offset = __builtin_offsetof(TtXferConfig, start);
        const uint32_t now = PHYS_RD32(WALL_CLOCK);
        for (uint32_t e = 0; e < ends; ++e) {
            configs[e].start = now + shape[e].clock_offset;
        }
        FENCE(); // The NoC reads the starts just stored.
        for (uint32_t e = 0; e < ends; ++e) {
            noc_write(NOC0_BASE, local, shape[e].coord, config_addr + start_offset,
                      uint32_t(&configs[e]) + start_offset, 4u, 0u, true);
        }
        noc_wait_done(NOC0_BASE, 0u);
    };
    // Round r's own pieces' tails, which let their ends send them.
    const auto write_tails = [&](uint32_t r) {
        for (uint32_t c = 0; c < chips; ++c) {
            const uint32_t size = bytes(chip * chips + c, r), src = uint32_t(tails + c * 8u);
            if (c != chip && size) {
                noc_write(NOC0_BASE, local, own_coord[c], own_slot[c] + size, src, TT_XFER_TAIL_BYTES, 0u, true);
            }
        }
    };
    if (!build(0u)) {
        ep32_fail(TT_EP32_ERROR_SIZE_SLOTS);
        return;
    }
    // The rows go into slots the transfer or the wave before may share (eth_abi.h); the staged TX places are no longer
    // needed.
    if (wave && job.wave_wait_run != TT_XFER_NONE) {
        wait_ends_done(&shape[0].coord, ends, sizeof(TtEp32SizeEnd) / 4u, job.wave_wait_run,
                       tt_nonce_add(job.wave_wait_nonce, wave - waves), job.stage_addr);
    } else if (job.wait_run != TT_XFER_NONE) {
        wait_ends_done(&shape[0].coord, ends, sizeof(TtEp32SizeEnd) / 4u, job.wait_run, job.wait_nonce, job.stage_addr);
    }
    if (job.free_count) {
        take_count(job.free_addr, job.free_count);
    }
    size_rows(job, {counts, own_coord, own_slot, stage_off, rounds, job.land_addr + land_off[chip]}, job.stage_addr);
    *(volatile uint32_t *)job.built_addr = wall_clock();
    if (job.go_addr) {
        volatile uint32_t &go = *(volatile uint32_t *)job.go_addr;
        wait_for_start(go);
        go = 0u;
    }
    send_lists();
    post_starts();
    // The producers' rows have landed: each piece's tail lets its end send it, and the own users' theirs.
    take_count(job.rows_count_addr, job.producers);
    write_tails(0u);
    for (uint32_t w = 0; w < TT_XFER_TAIL_BYTES / 4u; ++w) {
        tails[chip * 8u + w] = nonce;
    }
    if (counts[chip * chips + chip]) {
        noc_write(NOC0_BASE, local, job.land_coord, job.land_addr + land_off[chip] + counts[chip * chips + chip] * row,
                  uint32_t(tails + chip * 8u), TT_XFER_TAIL_BYTES, 0u, true);
    }
    noc_wait_done(NOC0_BASE, 0u);
    if (job.done_addr) {
        Broadcaster b = broadcaster(NOC1_BASE, job.rows_rect, job.rows_tiles);
        broadcast_send(b, job.done_addr, TT_EP32_NONCE_ADDR, sizeof(uint32_t), true);
        broadcast_wait(b);
    }
    // Each later round once every end has finished the one before (its result nonce rounds - 1 - r before the
    // transfer's, erisc_xfer.cpp): its lists, its own pieces' rows from DRAM through the lists' stage, their tails.
    for (uint32_t r = 1; r < rounds; ++r) {
        if (!build(r)) {
            ep32_fail(TT_EP32_ERROR_SIZE_SLOTS);
            return;
        }
        wait_ends_done(&shape[0].coord, ends, sizeof(TtEp32SizeEnd) / 4u, job.run, tt_nonce_add(nonce, r - rounds),
                       job.stage_addr);
        send_lists();
        // A packet at a time through a 64-byte aligned stage: DRAM reads land aligned, and the TX slots are aligned to
        // 16 bytes alone, too few for a request the NIU splits (tt-isa-documentation BlackholeA0/NoC/Counters.md).
        const uint32_t bounce = (lists + 63u) & ~63u, room = (lists + ends * TT_XFER_LIST_BYTES - bounce) & ~63u;
        const uint32_t chunk = room < NOC_PACKET_BYTES ? room : NOC_PACKET_BYTES;
        for (uint32_t c = 0; c < chips; ++c) {
            const uint32_t size = bytes(chip * chips + c, r);
            const uint32_t from =
                job.stage_dram + (stage_off[c] + size_round_at(counts[chip * chips + c], rounds, r)) * row;
            for (uint32_t done = 0; c != chip && done < size; done += chunk) {
                const uint32_t part = size - done < chunk ? size - done : chunk;
                noc_read(NOC0_BASE, local, job.stage_coord, from + done, bounce, part, 0u);
                noc_wait_reads(NOC0_BASE, 0u);
                noc_write(NOC0_BASE, local, own_coord[c], own_slot[c] + done, bounce, part, 0u, true);
                noc_wait_done(NOC0_BASE, 0u);
            }
        }
        write_tails(r);
        noc_wait_done(NOC0_BASE, 0u);
        post_starts();
    }
}

// (ep32.h, TtEp32PlaceJob.)
// Expert e's token count staged past the maps at its counter's offset within 16 bytes, as a NoC write keeps it
// (TtEp32PlaceJob, TtEp32LandJob).
template<typename Job> static volatile uint32_t &place_staged_count(const volatile Job &job, uint32_t e) {
    const uint32_t staged = job.map_stage + TT_EP32_CHIP_EXPERTS * TT_EP32_EXPERT_ROWS * sizeof(TtEp32MapEntry);
    return *(volatile uint32_t *)(staged + e * TT_EP32_FLAG_STRIDE + job.units_addr % 16u);
}

// The token row at `src` into expert e's next slot, on its hub or past the hub's tokens in its spill, and its map
// entry; false once the expert is past TT_EP32_EXPERT_ROWS (failing the job).
template<typename Job>
static bool place_token(const volatile Job &job, uint32_t local, uint32_t *slots, uint32_t e, uint32_t src,
                        uint32_t source, uint32_t user, uint32_t rank) {
    constexpr uint32_t row = TT_EP32_TOKEN_ROW_BYTES;
    const uint32_t slot = slots[e]++;
    if (slot >= TT_EP32_EXPERT_ROWS) {
        ep32_fail(TT_EP32_ERROR_EXPERT_PAIRS);
        return false;
    }
    const bool spilled = slot >= job.hub_tokens;
    noc1_write(local, spilled ? job.spill_coord[e] : job.hub[e],
               spilled ? job.spill_addr[e] + (slot - job.hub_tokens) * row : job.stage_addr + slot * row, src, row);
    volatile TtEp32MapEntry &map = ((volatile TtEp32MapEntry *)job.map_stage)[e * TT_EP32_EXPERT_ROWS + slot];
    map.nonce = job.nonce;
    map.source = source;
    map.user = user;
    map.rank = rank;
    return true;
}

// Once every token is placed: the maps to map_coord, each hub its expert's count and one at done_addr, and map_coord
// one at map_count_addr.
template<typename Job> static void place_finish(const volatile Job &job, uint32_t local, const uint32_t *slots) {
    for (uint32_t e = 0; e < TT_EP32_CHIP_EXPERTS; ++e) {
        place_staged_count(job, e) = slots[e];
    }
    FENCE(); // The NoC reads the maps and counts just stored.
    for (uint32_t e = 0; e < TT_EP32_CHIP_EXPERTS; ++e) {
        const uint32_t at = e * TT_EP32_EXPERT_ROWS * sizeof(TtEp32MapEntry);
        if (slots[e]) {
            noc1_write(local, job.map_coord, job.map_addr + at, job.map_stage + at, slots[e] * sizeof(TtEp32MapEntry));
        }
    }
    for (uint32_t e = 0; e < TT_EP32_CHIP_EXPERTS; ++e) {
        noc1_write(local, job.hub[e], job.units_addr + e * TT_EP32_FLAG_STRIDE, uint32_t(&place_staged_count(job, e)),
                   sizeof(uint32_t));
    }
    noc1_wait_landed();
    for (uint32_t e = 0; e < TT_EP32_CHIP_EXPERTS; ++e) {
        noc1_count(local, job.hub[e], job.done_addr + e * TT_EP32_FLAG_STRIDE);
    }
    noc1_count(local, job.map_coord, job.map_count_addr);
    noc1_wait_landed();
}

static void ep32_place(const volatile TtEp32PlaceJob &job) {
    constexpr uint32_t row = TT_EP32_TOKEN_ROW_BYTES;
    const uint32_t local = noc_local_coord(NOC1_BASE), chips = job.chips;
    const uint32_t waves = job.waves > 1u ? job.waves : 1u, wave = waves > 1u ? job.wave : 0u;
    const uint32_t *counts = (const uint32_t *)job.counts_addr;
    uint32_t slots[TT_EP32_CHIP_EXPERTS];
    for (uint32_t e = 0; e < TT_EP32_CHIP_EXPERTS; ++e) {
        slots[e] = wave ? place_staged_count(job, e) : 0u;
    }
    for (uint32_t o = 0, at = job.land_addr; o < chips; ++o) {
        const uint32_t rows = counts[o], span = rows * row + TT_XFER_TAIL_BYTES;
        if (rows) {
            wait_packets_landed(at, span, span);
        }
        for (uint32_t i = 0, j = 0; i < TT_EP32_CHIP_USERS * TT_EP32_TOP_K; ++i) {
            const uint32_t u = i / TT_EP32_TOP_K;
            const uint32_t e =
                route_of(job.routes_addr, job.route_bytes, o).expert[u][i % TT_EP32_TOP_K] - job.first_expert;
            if (e >= TT_EP32_CHIP_EXPERTS) {
                continue;
            }
            if (!place_token(job, local, slots, e, at + j++ * row, o, wave * TT_EP32_CHIP_USERS + u,
                             i % TT_EP32_TOP_K)) {
                return;
            }
        }
        at += span;
    }
    for (uint32_t o = 0; o < chips; ++o) {
        noc1_write(local, job.map_coord, job.map_routes_addr + wave * job.map_routes_wave + o * sizeof(TtEp32Route),
                   job.routes_addr + o * job.route_bytes, sizeof(TtEp32Route));
    }
    if (wave + 1u < waves) {
        for (uint32_t e = 0; e < TT_EP32_CHIP_EXPERTS; ++e) {
            place_staged_count(job, e) = slots[e];
        }
        noc1_wait_landed();
        if (job.free_coord) {
            noc1_count(local, job.free_coord, job.free_addr);
            noc1_wait_landed();
        }
        return;
    }
    place_finish(job, local, slots);
}

// Once every source's rows have landed, each pair's norm shards get its users' weights and where their rows landed,
// then the flag (TtEp32SpreadJob).
// Whether both lines of the routed tail at `tail` hold `tag`: a piece's two 16-byte halves land in separate streams.
static bool route_tail_tagged(uint32_t tail, uint32_t tag) {
    const volatile uint32_t *t = (const volatile uint32_t *)tail;
    FENCE();
    return t[0] == tag && t[4] == tag;
}

// The spread's rows packed by source (TtEp32SpreadJob), each source's from off[source] once all have landed.
template<typename F> static void spread_land_sources(const volatile TtEp32SpreadJob &job, F expert, uint32_t *off) {
    const uint32_t chips = job.chips, row = job.row_bytes;
    uint32_t count[TT_EP32_CHIPS];
    for (uint32_t c = 0; c < chips; ++c) {
        count[c] = 0u;
    }
    for (uint32_t i = 0; i < TT_EP32_CHIP_USERS * TT_EP32_TOP_K; ++i) {
        ++count[expert(i / TT_EP32_TOP_K, i % TT_EP32_TOP_K) / TT_EP32_CHIP_EXPERTS];
    }
    // Each source's tail moves with the layer's routing, so it is armed once known, long before the rows come.
    for (uint32_t c = 0, at = job.land_addr; c < chips; ++c) {
        off[c] = at;
        at += count[c] * row + TT_XFER_TAIL_BYTES;
        if (count[c]) {
            arm_packets(off[c], count[c] * row + TT_XFER_TAIL_BYTES, count[c] * row + TT_XFER_TAIL_BYTES);
        }
    }
    if (job.ready_coord) {
        noc1_count(noc_local_coord(NOC1_BASE), job.ready_coord, job.ready_addr);
        noc1_wait_landed();
    }
    for (uint32_t c = 0; c < chips; ++c) {
        if (count[c]) {
            wait_packets_landed(off[c], count[c] * row + TT_XFER_TAIL_BYTES, count[c] * row + TT_XFER_TAIL_BYTES);
        }
    }
}

// The waves before this one done with their places (TtEp32SpreadJob routed): {wave, xfer_nonce} to every line.
static void spread_free_places(const volatile TtEp32SpreadJob &job) {
    const uint32_t local = noc_local_coord(NOC1_BASE);
    volatile uint32_t *line = (volatile uint32_t *)(job.stage_addr + TT_EP32_PAIRS * sizeof(TtEp32CombineRecord));
    line[0] = job.wave;
    line[1] = job.xfer_nonce;
    FENCE(); // The NoC reads the line just stored.
    for (uint32_t i = 0; i < job.lines; ++i) {
        noc1_write(local, job.line_coord[i], job.line_addr[i], uint32_t(line), 16u);
    }
    noc1_wait_landed();
}

static void ep32_spread(const volatile TtEp32SpreadJob &job) {
    const uint32_t row = job.row_bytes;
    take_count(job.top4_count_addr, job.choosers);
    if (job.free_count) {
        take_count(job.free_addr, job.free_count);
    }
    const volatile TtEp32Top4 *top4 = (const volatile TtEp32Top4 *)job.top4_addr;
    const auto expert = [&](uint32_t u, uint32_t k) { return top4[u].expert[k]; };
    uint32_t off[TT_EP32_CHIPS];
    const auto place = [&](uint32_t u, uint32_t k) {
        return job.land_addr + tt_ep32_route_place(job.wave * TT_EP32_CHIP_USERS + u, k, job.land_sets, row);
    };
    if (job.routed) {
        spread_free_places(job);
        for (uint32_t i = 0; i < TT_EP32_CHIP_USERS * TT_EP32_TOP_K; ++i) {
            while (!route_tail_tagged(place(i / TT_EP32_TOP_K, i % TT_EP32_TOP_K) + row,
                                      tt_nonce_add(job.xfer_nonce, job.wave))) {
            }
        }
    } else {
        spread_land_sources(job, expert, off);
    }
    // Both pairs' records, then the acknowledgements of both: their rectangles have the same tiles.
    Broadcaster b = broadcaster(NOC1_BASE, job.shard_rect[0], job.shard_tiles);
    for (uint32_t p = 0; p < TT_EP32_PAIRS; ++p) {
        TtEp32CombineRecord &record = *(TtEp32CombineRecord *)(job.stage_addr + p * sizeof(TtEp32CombineRecord));
        for (uint32_t j = 0; j < 2u; ++j) {
            const uint32_t u = 2u * p + j;
            for (uint32_t k = 0; k < TT_EP32_TOP_K; ++k) {
                const uint32_t c = expert(u, k) / TT_EP32_CHIP_EXPERTS;
                record.weight[j][k] = top4[u].weight[k];
                record.row_addr[j][k] = job.routed ? place(u, k) : off[c] + tt_ep32_route_row(expert, c, u, k) * row;
            }
            record.line[j][0] = job.nonce;
            record.line[j][1] = noc_local_coord(NOC0_BASE);
        }
        b.rect = job.shard_rect[p];
        FENCE(); // The NoC reads the record just stored.
        broadcast_send(b, job.moe_addr, uint32_t(&record), sizeof(record), true);
    }
    broadcast_wait(b);
}

// A ready flag {nonce, sent, all}, staged at `flag`, to the same address on every worker of b's rect.
static void hub_record(Broadcaster &b, uint32_t flag, uint32_t nonce, uint32_t sent, uint32_t all, uint32_t reserve) {
    volatile uint32_t *record = (volatile uint32_t *)flag;
    record[0] = nonce;
    record[1] = sent;
    record[2] = all;
    FENCE(); // The NoC reads the record just stored.
    broadcast_send(b, flag, flag, 3u * sizeof(uint32_t), reserve);
}

// Each part's flag goes out once the part has landed; nothing waits for a flag to land but the end.
static void ep32_hub(const volatile TtEp32HubJob &job) {
    const uint32_t parts = job.parts, reserve = job.reserve, rect = job.rect;
    const uint32_t nocs = job.both_nocs ? 2u : 1u;
    Broadcaster b[2] = {broadcaster(NOC1_BASE, rect, job.tiles),
                        broadcaster(NOC0_BASE, tt_noc_rect_swap(rect), job.tiles)};
    const uint32_t dst = job.dst_addr;
    if (job.watch) {
        wait_packets_landed(job.data_addr, job.bytes, job.watch);
    } else {
        take_count(job.count_addr, job.count);
    }
    if (job.free_count) {
        take_count(job.free_addr, job.free_count);
    }
    uint32_t units = 0, all = 0;
    if (job.units_addr) {
        volatile uint32_t &counted = *(volatile uint32_t *)job.units_addr;
        const uint32_t items = counted;
        all = job.per_unit ? (items + job.per_unit - 1u) / job.per_unit : items;
        counted = 0u;
        if (all > job.max_units && !job.spill) {
            ep32_fail(TT_EP32_ERROR_EXPERT_PAIRS);
        }
        units = all < job.max_units ? all : job.max_units;
        if (job.tokens_from) {
            const uint32_t held = 2u * job.max_units;
            pack_token_halves(job.tokens_from, 0u, items < held ? items : held, job.data_addr);
        }
    }
    const uint32_t bytes = job.units_addr ? job.bytes * units : job.bytes;
    const uint32_t part = bytes / parts, share = part / nocs;
    for (uint32_t p = 0; p < parts; ++p) {
        for (uint32_t n = 0; n < nocs; ++n) {
            const uint32_t at = p * part + n * share;
            broadcast_send(b[n], dst + at, job.data_addr + at, share, reserve);
        }
        if (!job.ready_flags) {
            continue;
        }
        for (uint32_t n = 0; n < nocs; ++n) {
            broadcast_wait(b[n]);
        }
        const uint32_t flag = job.ready_addr + p * TT_EP32_FLAG_STRIDE;
        if (!job.units_addr) {
            broadcast_send(b[0], flag, TT_EP32_NONCE_ADDR, sizeof(uint32_t), reserve);
            continue;
        }
        hub_record(b[0], flag, job.nonce, units, all, reserve);
    }
    for (uint32_t n = 0; n < nocs; ++n) {
        broadcast_wait(b[n]);
    }
    if (job.watch) {
        arm_packets(job.data_addr, job.bytes, job.watch);
    }
    if (job.done_coord) {
        noc1_count(noc_local_coord(NOC1_BASE), job.done_coord, job.done_addr);
        noc1_wait_landed();
    }
}

// An expert's rounds past the first (ep32.h, TtEp32SpillJob).
static void ep32_spill(const volatile TtEp32SpillJob &job) {
    const uint32_t local = noc_local_coord(NOC0_BASE), per_round = job.pairs;
    const uint32_t total = ((const volatile uint32_t *)job.token_ready_addr)[2];
    Broadcaster b = broadcaster(NOC1_BASE, job.rect, job.tiles);
    volatile uint32_t *stats = (volatile uint32_t *)job.stats_addr;
    stats[0] += (total + per_round - 1u) / per_round - (total != 0u);
    stats[1] = total > stats[1] ? total : stats[1];
    for (uint32_t round = 1; round * per_round < total; ++round) {
        const uint32_t first = round * per_round, left = total - first, pairs = left < per_round ? left : per_round;
        const uint32_t nonce = tt_nonce_add(job.nonce, round);
        // A pair's bytes or two tokens' rows from where its slot's spill starts.
        const uint32_t to = job.tokens_from ? job.tokens_from : job.token_addr;
        for (uint32_t p = 0; p < pairs; ++p) {
            noc_read(NOC0_BASE, local, job.spill_coord, job.spill_addr + (first - per_round + p) * TT_EP32_PAIR_BYTES,
                     to + p * TT_EP32_PAIR_BYTES, TT_EP32_PAIR_BYTES, 0u);
        }
        noc_wait_reads(NOC0_BASE, 0u);
        if (job.tokens_from) {
            pack_token_halves(job.tokens_from, 0u, 2u * pairs, job.token_addr);
        }
        broadcast_send(b, job.token_addr, job.token_addr, pairs * TT_EP32_PAIR_BYTES, true);
        broadcast_wait(b);
        hub_record(b, job.token_ready_addr, nonce, pairs, total, true);
        take_count(job.count_addr, job.chunks);
        take_count(job.downs_addr, job.downs);
        const uint32_t blocks = (2u * pairs + TT_EP32_TOKEN_BLOCK - 1u) / TT_EP32_TOKEN_BLOCK;
        broadcast_send(b, job.hidden_addr, job.hidden_addr, blocks * TT_EP32_EXPERT_BLOCK_BYTES, true);
        broadcast_wait(b);
        hub_record(b, job.hidden_ready_addr, nonce, blocks, blocks, true);
        broadcast_wait(b);
    }
}

// O on two Tensix threads. Thread 0 (BRISC) unpacks: per 4 K chunks the block's SrcB bank, then a SrcA bank per chunk
// with that chunk of each strip, so the block is unpacked once for TT_EP32_O_STRIPS strips. Thread 1 (TRISC1,
// ep32_trisc1_main) takes each bank as it fills (the banks' valid bits pass them between the threads), multiplies and
// packs. Its MVMULs walk 3 strips by 2 groups of 8 tokens, 6 Dst blocks, so none waits on another's latency and each
// strip accumulates in one chain, with no fold. The proxy adds both fidelity phases of each K tile in turn to match.

// A core's entry `name`: a stack at the top of its local data RAM (4 KiB on a TRISC, 8 KiB on the NCRISC), then
// `main`, which never returns. In a section of its own, as a function's under -ffunction-sections, so an image's
// tail (tools/image_tail.py) takes the entries only its jobs launch.
#define TT_CORE_ENTRY(name, stack_top, main)                                                                           \
    extern "C" void name();                                                                                            \
    __asm__(".pushsection .text." #name ", \"ax\"\n.global " #name "\n" #name ":\n    li sp, " #stack_top              \
            "\n    call " #main "\n1:  j 1b\n.popsection\n")
#define TT_TRISC_ENTRY(name, main) TT_CORE_ENTRY(name, 0xFFB01000, main)
#define TT_NCRISC_ENTRY(name, main) TT_CORE_ENTRY(name, 0xFFB02000, main)

// TRISC1's entry: a stack at the top of its 4 KiB local data RAM.
extern "C" void ep32_trisc1_start();
#if !defined(TT_FW_DSV41)
TT_TRISC_ENTRY(ep32_trisc1_start, ep32_trisc1_main);
#endif

// A PCBuf read that blocks is fenced on both sides (tt-isa-documentation): earlier stores still in the store queue (a
// TRISC's release, Tensix instructions the other side waits on) would otherwise wait behind it, and later ones (the
// next unit's Tensix instructions) could leave before it returns.
static uint32_t pcbuf_pop() {
    FENCE();
    const uint32_t value = PHYS_RD32(PC_BUF(0u));
    FENCE();
    return value;
}

// Returns once TRISC i has popped everything, waits on its PCBuf, and its Tensix thread is idle.
static void pcbuf_wait_idle(uint32_t i) {
    FENCE();
    (void)PHYS_RD32(PC_BUF(i));
    FENCE();
}

// Holds TRISC i in reset.
static void trisc_halt(uint32_t i) {
    PHYS_WR32(SOFT_RESET, PHYS_RD32(SOFT_RESET) | SOFT_RESET_TRISC(i));
}

// Starts TRISC i afresh at `entry` with a clean instruction cache.
static void trisc_launch(uint32_t i, void (*entry)()) {
    trisc_halt(i);
    PHYS_WR32(TRISC_RESET_PC(i), (uint32_t)entry);
    PHYS_WR32(TRISC_RESET_PC_OVERRIDE, PHYS_RD32(TRISC_RESET_PC_OVERRIDE) | 1u << i);
    cfg(185u, 2u << i); // RISCV_IC_INVALIDATE: TRISC i
    (void)PHYS_RD32(TENSIX_CFG_BASE + 185u * sizeof(uint32_t));
    FENCE();
    PHYS_WR32(SOFT_RESET, PHYS_RD32(SOFT_RESET) & ~SOFT_RESET_TRISC(i));
}

// Holds NCRISC in reset.
static void ncrisc_halt() {
    PHYS_WR32(SOFT_RESET, PHYS_RD32(SOFT_RESET) | SOFT_RESET_NCRISC);
}

// Starts NCRISC afresh at `entry`; leaving reset invalidates its instruction cache (tt-isa-documentation SoftReset.md).
static void ncrisc_launch(void (*entry)()) {
    ncrisc_halt();
    PHYS_WR32(NCRISC_RESET_PC, (uint32_t)entry);
    store_settled(NCRISC_RESET_PC_OVERRIDE, 1u);
    PHYS_WR32(SOFT_RESET, PHYS_RD32(SOFT_RESET) & ~SOFT_RESET_NCRISC);
}

// Starts TRISC i at `entry`; returns once it waits on its PCBuf.
static void trisc_start(uint32_t i, void (*entry)()) {
    trisc_launch(i, entry);
    pcbuf_wait_idle(i);
}

// Whether core `from` has pushed this core a word (MAILBOX).
static bool mailbox_ready(uint32_t from) {
    return PHYS_RD32(MAILBOX(from) + 4u) != 0u;
}

static uint32_t mailbox_pop(uint32_t from) {
    const uint32_t value = PHYS_RD32(MAILBOX(from));
    FENCE(); // Later requests go out once the value is in.
    return value;
}

static void mailbox_push(uint32_t to, uint32_t value) {
    FENCE(); // After the requests before it.
    PHYS_WR32(MAILBOX(to), value);
}

// Holds TRISC i in reset once it waits on its PCBuf, for the next trisc_start.
static void trisc_stop(uint32_t i) {
    pcbuf_wait_idle(i);
    trisc_halt(i);
}

// TRISC1's AddrMods for the walk. SrcA starts at the bank's first tile and SrcB, with its checkpoint, at the chunk's 16
// rows in the SrcB bank.
enum OAddrMod : uint32_t {
    o_group = 1u,
    o_strip,
    o_phase,
    o_chunk,
    o_bank
};
static void o_addrmods() {
    TTI_SETC16(12u + o_group, 0x0800u); // SrcB += 8, the second group of tokens
    TTI_SETC16(28u + o_group, 0x0000u);
    TTI_SETC16(12u + o_strip, 0x4010u); // SrcA += 16, the next strip; SrcB back to its checkpoint
    TTI_SETC16(28u + o_strip, 0x0000u);
    TTI_SETC16(12u + o_phase, 0x4080u); // SrcA to 0, SrcB back; the next fidelity phase
    TTI_SETC16(28u + o_phase, 0x2000u);
    TTI_SETC16(12u + o_chunk, 0x5080u); // SrcA to 0, SrcB's checkpoint 16 on, the next chunk; the first phase
    TTI_SETC16(28u + o_chunk, 0x8000u);
    TTI_SETC16(12u + o_bank, 0x8080u); // SrcA and SrcB to 0; the first phase
    TTI_SETC16(28u + o_bank, 0x8000u);
}

// One K chunk, both fidelity phases; the last MVMUL hands back the SrcA bank, and the SrcB bank after its last chunk.
template<bool bank_end> static void o_chunk_mvmuls() {
    for (uint32_t p = 0; p < 2u; ++p) {
        for (uint32_t s = 0; s < TT_EP32_O_STRIPS; ++s) {
            const uint32_t row = s * TT_EP32_TOKEN_BLOCK;
            TTI_MVMUL(0u, 0u, o_group, row);
            if (s + 1u < TT_EP32_O_STRIPS) {
                TTI_MVMUL(0u, 0u, o_strip, row + 8u);
            } else if (p == 0) {
                TTI_MVMUL(0u, 0u, o_phase, row + 8u);
            } else if (!bank_end) {
                TTI_MVMUL(1u, 0u, o_chunk, row + 8u);
            } else {
                TTI_MVMUL(3u, 0u, o_bank, row + 8u);
            }
        }
    }
}

// TRISC1's part: the strips against the block into Dst, then packed onto `output`.
static void o_math(uint32_t output) {
    set_base_cfg_pipelined(L1Base::Pack, output);
    for (uint32_t face = 0; face < TT_EP32_O_STRIPS; ++face) {
        TTI_ZEROACC(1u, 1u, 0u, 0u, face); // 16 FP32 rows
    }
    for (uint32_t k = 0; k < TT_EP32_O_K_TILES; k += 4u) {
        o_chunk_mvmuls<false>();
        o_chunk_mvmuls<false>();
        o_chunk_mvmuls<false>();
        o_chunk_mvmuls<true>();
    }
    TTI_STALLWAIT(STALL_PACK, WAIT_FPU);
    pack_dst_quads(0u, TT_EP32_O_STRIPS * TT_EP32_TOKEN_BLOCK);
}

// Thread state survives a RISCV reset, so a TRISC sets every thread register it reads.
static void trisc_thread_init() {
    TTI_SETC16(0u, 0u);  // CFG_STATE_ID: configuration state 0, as thread 0's
    TTI_SETC16(1u, 0u);  // DEST_TARGET_REG_CFG_MATH_Offset
    TTI_SETC16(2u, 0u);  // DISABLE_IMPLIED_SRCA_FMT: SrcA's format as unpacked
    TTI_SETC16(3u, 0u);  // DISABLE_IMPLIED_SRCB_FMT
    TTI_SETC16(7u, 0u);  // CLR_DVALID_SrcA/SrcB_Disable: MVMULs hand the banks back
    TTI_SETC16(12u, 0u); // AddrMod0 AB: nop, for ZEROACC
    TTI_SETC16(28u, 0u); // AddrMod0 Dst: nop
    pack_thread_init();
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCXY(4u, 0u, 0u, 0u, 0u, 10u);
    TTI_SETADCZW(4u, 0u, 0u, 0u, 0u, 15u);
}

// A TRISC that records replay bodies inside loops: fused .ttinsn pushes into a REPLAY load are undefined.
static void trisc_disable_ttinsn_fusion() {
    __asm__ volatile("csrs 0x7c0, %0" : : "r"(1u << 18));
}

#if !defined(TT_FW_DSV41)
extern "C" void ep32_trisc1_main() {
    trisc_thread_init();
    o_addrmods();
    for (;;) {
        o_math(pcbuf_pop());
    }
}
#endif

// Thread 0's part: the strips at `strips` against the block at `x`, unpacked as TRISC1 frees the banks.
static void o_unpack(uint32_t strips, uint32_t x) {
    set_base_cfg_pipelined(L1Base::Unpack0, strips, 1u);
    set_base_cfg_pipelined(L1Base::Unpack1, x, 2u);
    matmul_unpack_rewind();
    for (uint32_t k = 0; k < TT_EP32_O_K_TILES; k += 4u) {
        matmul_unpack_b_pairs();
        for (uint32_t c = 0; c < 4u; ++c) {
            matmul_unpack_a();
        }
    }
}

static void o_begin() {
    matmul_begin<DataFormat::BF16, TT_EP32_INPUT_PAIRS, DataFormat::FP32>(TT_EP32_O_K_TILES);
    TTI_SETADCXX(1u, TT_EP32_O_STRIPS * TT_MVMUL_TILE_DIM * TT_MVMUL_TILE_DIM - 1u, 0u); // a K tile of each strip
    cfg(65, TT_EP32_O_STRIPS << 16 | 16u); // a bank of them: Z dimension TT_EP32_O_STRIPS, Y 16
    pack_source_y_stride(matmul_row_bytes(DataFormat::FP32));
    trisc_start(1u, ep32_trisc1_start);
}

static void ep32_gather(const volatile TtEp32GatherJob &job) {
    volatile uint32_t *tail = (volatile uint32_t *)(job.piece_addr + job.bytes);
    for (uint32_t i = 0; i < 8u; ++i) {
        tail[i] = 0u;
    }
    tail[0] = 1u;
    tail[4] = job.tag;
    take_count(job.count_addr, job.count);
    if (job.go_addr) {
        wait_for_word(*(const volatile uint32_t *)job.go_addr, job.nonce);
    }
    // NoC 0 goes along the gatherer's row, then down the ETH tile's column; NoC 1 would bring every gatherer's piece
    // along the ETH row's links (3.6-8 us a step, against 1.5-1.8).
    noc_write(NOC0_BASE, noc_local_coord(NOC0_BASE), job.dst_coord, job.dst_addr, job.piece_addr, job.bytes + 32u, 0u,
              true);
    noc_wait_done(NOC0_BASE, 0u);
}

static void ep32_o(const volatile TtEp32OJob &job) {
    constexpr uint32_t block_bytes = TT_EP32_TOKEN_BLOCK_BYTES(TT_EP32_O_K_TILES);
    const uint32_t x = job.input_addr + job.block * block_bytes;
    PHYS_WR32(PC_BUF(1u), job.output_addr);
    wait_packets_landed(x, block_bytes, job.packet_bytes);
    o_unpack(job.strip_addr, x);
    pcbuf_wait_idle(1u);
    if (job.go_addr) {
        wait_for_word(*(const volatile uint32_t *)job.go_addr, job.nonce);
    }
    send_outputs(job.send_addr, job.sends, job.count_list_addr, job.counts);
}

// After the job's end: ready for the next step.
static void o_end(const volatile TtEp32OJob &job) {
    trisc_stop(1u);
    matmul_end();
    if (!job.rearm) {
        return;
    }
    arm_packets(job.input_addr, TT_EP32_O_TOKENS / TT_EP32_TOKEN_BLOCK * TT_EP32_TOKEN_BLOCK_BYTES(TT_EP32_O_K_TILES),
                job.packet_bytes);
    if (job.free_coord) {
        FENCE(); // The sentinels are set before the hub may send over them.
        noc1_count(noc_local_coord(NOC1_BASE), job.free_coord, job.free_addr);
        noc1_wait_landed();
    }
}

// A user's largest logit so far and its first row.
struct HeadTop {
    float logit;
    uint32_t row;
};

// The strip's logits at `output`, [user][16] from row `row`, into each user's top. A user's 16 take one maximum, and
// only a maximum above the top looks for its first row.
static void head_scan(uint32_t output, uint32_t row, HeadTop *top) {
    FENCE(); // BRISC reads the logits just written by the packer.
    for (uint32_t u = 0; u < TT_EP32_HEAD_TOKENS; ++u) {
        const float *x = (const float *)output + u * TT_MVMUL_TILE_DIM;
        float m = x[0];
        for (uint32_t i = 1; i < TT_MVMUL_TILE_DIM; ++i) {
            m = __builtin_fmaxf(m, x[i]);
        }
        if (m > top[u].logit) {
            uint32_t i = 0;
            while (x[i] != m) {
                ++i;
            }
            top[u] = {m, row + i};
        }
    }
}

static void head_record(uint32_t addr, uint32_t nonce, const HeadTop &top) {
    volatile uint32_t *record = (volatile uint32_t *)addr;
    record[0] = nonce;
    record[1] = std::bit_cast<uint32_t>(top.logit);
    record[2] = top.row;
}

// Input g's place among its wave's, `step` bytes a wave from the job's own (TtEp32HeadJob inputs).
static uint32_t head_place(const volatile TtEp32HeadJob &job, uint32_t g, uint32_t step) {
    return (g + 1u - job.inputs) * step;
}

// Input g's records of the reader's users to their reducers.
static void head_send(const volatile TtEp32HeadJob &job, uint32_t g, const HeadTop *top) {
    const uint32_t local = noc_local_coord(NOC1_BASE);
    const uint32_t slot =
        job.top_addr + head_place(job, g, job.readers * TT_EP32_FLAG_STRIDE) + job.reader * TT_EP32_FLAG_STRIDE;
    for (uint32_t u = 0; u < TT_EP32_HEAD_TOKENS; ++u) {
        head_record(job.send_addr + u * TT_EP32_FLAG_STRIDE, job.nonce, top[u]);
    }
    FENCE(); // The NoC reads the records just stored.
    for (uint32_t u = 0; u < TT_EP32_HEAD_TOKENS; ++u) {
        noc1_write(local, job.top_coord[u], slot, job.send_addr + u * TT_EP32_FLAG_STRIDE, TT_EP32_FLAG_STRIDE);
    }
    noc1_wait_landed();
}

// Of the `count` records {nonce, logit, row} `stride` apart from addr, each once it holds `nonce`: the largest logit
// and on a tie the first row.
static HeadTop head_best(uint32_t addr, uint32_t stride, uint32_t count, uint32_t nonce) {
    HeadTop best = {-__builtin_inff(), 0u};
    for (uint32_t r = 0; r < count; ++r) {
        const volatile uint32_t *record = (const volatile uint32_t *)(addr + r * stride);
        wait_for_word(record[0], nonce);
        const HeadTop top = {std::bit_cast<float>(record[1]), record[2]};
        if (top.logit > best.logit || (top.logit == best.logit && top.row < best.row)) {
            best = top;
        }
    }
    return best;
}

static void head_reduce(const volatile TtEp32HeadJob &job) {
    const uint32_t local = noc_local_coord(NOC1_BASE);
    for (uint32_t g = 0; g < job.inputs; ++g) {
        const uint32_t best = job.best_addr + g * TT_EP32_FLAG_STRIDE;
        const uint32_t top = job.top_addr + head_place(job, g, job.readers * TT_EP32_FLAG_STRIDE);
        head_record(best, job.nonce, head_best(top, TT_EP32_FLAG_STRIDE, job.readers, job.nonce));
        FENCE(); // The host and the NoC read the best.
        if (job.gather_addr) {
            const uint32_t gather = job.gather_addr + head_place(job, g, TT_EP32_HEAD_TOKENS * TT_EP32_FLAG_STRIDE);
            noc1_write(local, job.gather_coord, gather + job.reader * TT_EP32_FLAG_STRIDE, best, TT_EP32_FLAG_STRIDE);
            noc1_wait_landed();
            noc1_count(local, job.gather_coord, job.gather_count_addr);
            noc1_wait_landed();
        }
    }
    for (uint32_t g = 0; g < job.inputs && job.free_addr; ++g) {
        noc1_count(local, job.free_coord, job.free_addr);
    }
    noc1_wait_landed();
}

static void ep32_top(const volatile TtEp32TopJob &job) {
    const uint32_t row_bytes = job.users * uint32_t(sizeof(uint32_t)), row = ep32_step * row_bytes;
    volatile uint32_t *forced = (volatile uint32_t *)job.scratch_addr, *logged = forced + job.users;
    if (job.forced_addr) {
        noc_read(NOC0_BASE, noc_local_coord(NOC0_BASE), job.log_coord, job.forced_addr + row, job.scratch_addr,
                 row_bytes, 0u);
    }
    take_count(job.count_addr, job.users);
    wait_for_word(*(const volatile uint32_t *)job.go_addr, job.nonce);
    send_outputs((uint32_t)job.send, job.sends, (uint32_t)job.count, job.counts);
    noc_wait_reads(NOC0_BASE, 0u);
    for (uint32_t u = 0; u < job.users; ++u) {
        HeadTop best = head_best(job.landing_addr + u * TT_EP32_FLAG_STRIDE, job.source_bytes, job.sources, job.nonce);
        if (job.forced_addr && forced[u] != TT_EP32_NO_TOKEN) {
            best.row = forced[u];
        }
        head_record(job.tokens_addr + u * TT_EP32_FLAG_STRIDE, job.nonce, best);
        logged[u] = best.row;
    }
    FENCE(); // The host and the NoC read the tokens.
    if (job.log_addr) {
        noc1_write(noc_local_coord(NOC1_BASE), job.log_coord, job.log_addr + row, (uint32_t)logged, row_bytes);
        noc1_wait_landed();
    }
    if (job.done_addr) {
        Broadcaster b = broadcaster(NOC1_BASE, job.done_rect, job.done_tiles);
        broadcast_send(b, job.done_addr, TT_EP32_NONCE_ADDR, sizeof(uint32_t), true);
        broadcast_wait(b);
    }
}

// Zeroes `bytes`, a multiple of 16, at `addr`: 16 by stores, then local NoC 1 copies that double the zeroed span.
static void zero_l1(uint32_t addr, uint32_t bytes) {
    volatile uint32_t *word = (volatile uint32_t *)addr;
    for (uint32_t i = 0; i < 4u; ++i) {
        word[i] = 0u;
    }
    FENCE(); // The NoC reads the words just stored.
    const uint32_t local = noc_local_coord(NOC1_BASE);
    for (uint32_t done = 16u; done < bytes; done *= 2u) {
        noc1_write(local, local, addr + done, addr, bytes - done < done ? bytes - done : done);
        noc1_wait_landed();
    }
}

static void ep32_head(const volatile TtEp32HeadJob &job) {
    constexpr uint32_t strip_bytes = TT_MVMUL_K_TILES * TT_MVMUL_BF16_A_TILE_BYTES;
    const uint32_t inputs = job.inputs;
    if (!inputs) {
        return;
    }
    // A worker can begin its head while the chip's MoE still broadcasts into its L1; the input comes after.
    for (uint32_t g = 0; g < inputs; ++g) {
        wait_flags(job.ready_addr + g * job.ready_stride, job.ready_count,
                   tt_nonce_add(job.ready_nonce, g + 1u - inputs));
    }
    zero_l1(job.output_addr, job.strips * inputs * TT_EP32_HEAD_OUT_BYTES);
    const uint32_t input = job.input_addr, output = job.output_addr, first_row = job.first_row, step = job.row_step;
    HeadTop top[TT_EP32_HEAD_INPUTS][TT_EP32_HEAD_TOKENS];
    for (auto &each : top) {
        for (HeadTop &t : each) {
            t = {-__builtin_inff(), first_row};
        }
    }
    matmul_begin<DataFormat::BF16, TT_EP32_INPUT_PAIRS, DataFormat::FP32>(TT_MVMUL_K_TILES);
    stream_strips(DramRef{job.weight_coord, job.weight_addr}, strip_bytes, job.weight_stride, job.stage_addr,
                  job.strips, [&](uint32_t stage, uint32_t strip) {
                      for (uint32_t g = 0; g < inputs; ++g) {
                          const uint32_t logits = output + (strip * inputs + g) * TT_EP32_HEAD_OUT_BYTES;
                          matmul_strip<DataFormat::BF16, TT_EP32_INPUT_PAIRS, DataFormat::FP32>(
                              stage, input + g * job.input_stride, logits, TT_EP32_HEAD_TOKENS, TT_MVMUL_K_TILES);
                          head_scan(logits, first_row + strip * step, top[g]);
                      }
                  });
    matmul_end();
    for (uint32_t g = 0; g < inputs; ++g) {
        head_send(job, g, top[g]);
    }
    if (job.reader < TT_EP32_HEAD_TOKENS) {
        head_reduce(job);
    }
}

// x and y in Dst rows 0 and 2 (4 tokens' even and odd columns), rounded to bf16, become their high parts in place, the
// last bf16 mantissa bit (FP32 bit 16, LReg 1's mask) cleared, and their exact low remainders a block of 16 tokens on;
// the last store advances Dst to the next 4 tokens.
static inline void qkv_split_rows() {
    for (uint32_t row = 0; row < 4u; row += 2u) {
        TTI_SFPLOAD(0u, 3u, 0u, row);
        TTI_SFPLOAD(2u, 3u, 0u, row);
        TTI_SFPAND(0u, 1u, 2u, 0u);
        TTI_SFPADD(10u, 0u, 2u, 3u, 2u);
        TTI_SFPSTORE(2u, 3u, 0u, row);
        TTI_SFPSTORE(3u, 3u, row == 2u ? 1u : 0u, row + TT_EP32_QKV_TOKENS);
    }
}

// RoPE of the strip's outputs, FP32 at `out` with each token's cosines and sines after them (TtEp32QkvJob), packed
// bf16 to `pack`, or with `split` their high parts and then their low parts.
template<bool split> static void qkv_rope(uint32_t out, uint32_t pack) {
    constexpr uint32_t rows = TT_EP32_QKV_TOKENS;
    static_assert(rows == 16u, "sfpu_ep32_rope_body's cosines and sines are 16 rows on");
    setup_f32_sfpu<DataFormat::BF16>();
    set_base_cfg(L1Base::Unpack0, out);
    unpack_f32_to_dst_blocks(0u, 2u * rows / 4u, 0u);
    TTI_STALLWAIT(STALL_SFPU, WAIT_UNPACK0);
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
    for (uint32_t g = 0; g < rows / 4u; ++g) {
        if constexpr (split) {
            sfpu_ep32_rope_round_body();
        } else {
            sfpu_ep32_rope_body();
        }
    }
    if constexpr (split) {
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
        load_bits32_to_lreg<1u>(0xFFFEFFFFu);
        for (uint32_t g = 0; g < rows / 4u; ++g) {
            qkv_split_rows();
        }
    }
    pack_dst_rows(0u, split ? 2u * rows : rows, pack, 32u);
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
    TTI_SETADCXX(1u, 63u, 0u);
    TTI_SETADC(1u, 0u, 2u, 0u);
}

// The chip's user `user`'s position at the launch's step (TtEp32QkvJob).
static uint32_t qkv_position(uint32_t user) {
    return ((const volatile uint32_t *)TT_EP32_POSITIONS_ADDR)[user] + ep32_step;
}

// Each token's rows of the `arrays` [16 tokens][16] bf16 arrays at `src` to its destination (TtEp32QkvJob), as
// transaction 0 on NoC 1 (noc1_write).
static void qkv_scatter(const volatile TtEp32QkvJob &job, uint32_t src, uint32_t arrays) {
    constexpr uint32_t tokens = TT_EP32_QKV_TOKENS, row_bytes = TT_MVMUL_TILE_DIM * sizeof(uint16_t);
    constexpr uint32_t chunk = TT_EP32_ATTN_MAX_BLOCKS * TT_EP32_ATTN_BLOCK;
    const uint32_t offsets[2] = {job.dst_offset[0], job.dst_offset[1]}, first = job.first_token;
    noc_reserve_sized_writes(NOC1_BASE, NOC_WRITE_BUF, noc_local_coord(NOC1_BASE), row_bytes, 0u);
    for (uint32_t i = 0; i < tokens; ++i) {
        const uint32_t t = (first + i) % tokens;
        uint32_t coord = job.dst_coord[t], dst = job.dst_addr[t];
        if (job.kv) {
            const uint32_t user = job.first_user + t, p = qkv_position(user);
            const uint32_t c = job.window ? 0u : p / chunk;
            coord = job.kv_coord[tt_ep32_kv_channel(user, c)];
            dst = job.kv_base + tt_ep32_kv_slot(user, c, job.kv_users) * TT_EP32_KV_SLOT_BYTES +
                  p % chunk / TT_EP32_ATTN_BLOCK * 4u * TT_EP32_ATTN_TILE_BYTES + p % TT_EP32_ATTN_BLOCK * row_bytes;
        }
        noc_write_reserved_to(NOC1_BASE, NOC_WRITE_BUF, coord, dst + offsets[0], src + t * row_bytes);
        for (uint32_t a = 1; a < arrays; ++a) {
            noc_write_reserved_again(NOC1_BASE, NOC_WRITE_BUF, dst + offsets[a], src + (a * tokens + t) * row_bytes);
        }
    }
    noc1_wait_landed();
}

// The matmul's setup and the tokens' cosines and sines (NoC 0 transaction 0), which need nothing from the input, so
// run before it lands.
static void qkv_begin(const volatile TtEp32QkvJob &job) {
    if (job.rope == TT_EP32_QKV_PLAIN) {
        matmul_begin<DataFormat::BF16, TT_EP32_INPUT_PAIRS>(TT_MVMUL_K_TILES);
        return;
    }
    constexpr uint32_t rows = TT_EP32_QKV_TOKENS, row_bytes = TT_MVMUL_TILE_DIM * sizeof(float);
    static_assert(TT_EP32_QKV_OUT_BYTES == 2u * rows * row_bytes);
    const uint32_t local = noc_local_coord(NOC0_BASE);
    for (uint32_t w = 0; w < job.rope_waves; ++w) {
        const uint32_t table = job.out_addr + w * TT_EP32_QKV_OUT_BYTES + rows * row_bytes;
        for (uint32_t t = 0; t < rows; ++t) {
            const uint32_t user = job.first_user + w * TT_EP32_WAVE_USERS + t;
            noc_read(NOC0_BASE, local, job.rope_coord, job.rope_addr + qkv_position(user) * TT_EP32_ROPE_ROW_BYTES,
                     table + t * row_bytes, row_bytes, 0u);
        }
    }
    matmul_begin<DataFormat::BF16, TT_EP32_INPUT_PAIRS, DataFormat::FP32>(TT_MVMUL_K_TILES);
}

static void ep32_qkv(const volatile TtEp32QkvJob &job) {
    constexpr uint32_t tokens = TT_EP32_QKV_TOKENS;
    const uint32_t rope = job.rope, out = job.out_addr;
    wait_for_word(*(const volatile uint32_t *)job.ready_addr, job.ready_nonce);
    for (const uint32_t t0 = wall_clock(); wall_clock() - t0 < job.stagger;) {
    }
    if (rope == TT_EP32_QKV_PLAIN) {
        matmul_strip<DataFormat::BF16, TT_EP32_INPUT_PAIRS>(job.strip_addr, job.input_addr, out, tokens,
                                                            TT_MVMUL_K_TILES);
        matmul_end();
        qkv_scatter(job, out, 1u);
    } else {
        matmul_strip<DataFormat::BF16, TT_EP32_INPUT_PAIRS, DataFormat::FP32>(job.strip_addr, job.input_addr, out,
                                                                              tokens, TT_MVMUL_K_TILES);
        matmul_end();
        noc_wait_reads(NOC0_BASE, 0u);
        if (rope == TT_EP32_QKV_ROPE_SPLIT) {
            qkv_rope<true>(out, job.pack_addr);
            qkv_scatter(job, job.pack_addr, 2u);
        } else {
            qkv_rope<false>(out, job.pack_addr);
            qkv_scatter(job, job.pack_addr, 1u);
        }
    }
    noc1_count(noc_local_coord(NOC1_BASE), job.count_coord, job.count_addr);
}

// The setup a job needs before its inputs: before the start for a program's first job, and after the job before it for
// the rest.
static void ep32_begin(const volatile uint32_t *job) {
    *(volatile uint32_t *)TT_EP32_NONCE_ADDR = job[0];
    FENCE(); // The job's flags are NoC writes from it.
#if !defined(TT_FW_DSV41)
    const uint32_t kind = job[2];
    if (kind == TT_EP32_KIND_QKV) {
        qkv_begin(*(const volatile TtEp32QkvJob *)job);
    } else if (kind == TT_EP32_KIND_O) {
        o_begin();
    }
#endif
}

// Waits for the ring's slot `slot` to be free: piece `piece` goes once the consumer's {freed, nonce} at `line` passes
// piece - slots.
static void route_wait_free(uint32_t line, uint32_t nonce, uint32_t piece, uint32_t slots) {
    const volatile uint32_t *freed = (const volatile uint32_t *)line;
    for (;;) {
        FENCE();
        if (piece - (freed[1] == nonce ? freed[0] : 0u) < slots) {
            return;
        }
    }
}

// The rows of one TX stream of a routed transfer, wave by wave, each wave ended by its marker (TtEp32RouteSourceJob).
static void ep32_route_source(const volatile TtEp32RouteSourceJob &job) {
    const uint32_t local = noc_local_coord(NOC1_BASE), slot_bytes = job.slot_bytes;
    const uint32_t piece_bytes = job.row_bytes + TT_XFER_TAIL_BYTES;
    uint32_t piece = 0, slot = 0, row = job.rows_addr;
    const auto send = [&](uint32_t src, uint32_t offset, uint32_t bytes) {
        route_wait_free(job.freed_addr, job.xfer_nonce, piece, job.slots);
        noc1_write(local, job.ring_coord, job.ring_addr + slot * slot_bytes + offset, src, bytes);
        ++piece;
        slot = slot + 1u == job.slots ? 0u : slot + 1u;
    };
    for (uint32_t w = 0; w < job.waves; ++w) {
        for (uint32_t i = 0; i < job.wave_rows[w]; ++i, row += slot_bytes) {
            volatile uint32_t *tail = (volatile uint32_t *)(row + job.row_bytes);
            tail[0] = tt_nonce_add(job.xfer_nonce, piece);
            tail[4] = tail[0];
            tail[5] = TT_ROUTE_KIND_ROW | w << 8;
            FENCE(); // The NoC reads the tail just stored.
            send(row, 0u, piece_bytes);
        }
        noc1_wait_landed(); // The marker's stage is free.
        volatile uint32_t *mark = (volatile uint32_t *)job.stage_addr;
        for (uint32_t i = 0; i < 8u; ++i) {
            mark[i] = 0u;
        }
        mark[0] = tt_nonce_add(job.xfer_nonce, piece);
        mark[4] = mark[0];
        mark[5] = TT_ROUTE_KIND_MARK | w << 8;
        FENCE(); // The NoC reads the marker just stored.
        send(job.stage_addr, job.row_bytes, TT_XFER_TAIL_BYTES);
    }
    noc1_wait_landed();
}

// One end's landed pieces of a routed transfer, each row to DRAM by its meta (TtEp32RouteDrainJob).
static void ep32_route_drain(const volatile TtEp32RouteDrainJob &job) {
    const uint32_t local = noc_local_coord(NOC1_BASE), slot_bytes = job.slot_bytes;
    const uint32_t batch = job.slots > 1u ? job.slots / 2u : 1u;
    uint32_t piece = 0, slot = 0, marks = 0, credited = 0;
    while (marks < job.waves) {
        const uint32_t addr = job.ring_addr + slot * slot_bytes;
        const volatile uint32_t *tail = (const volatile uint32_t *)(addr + job.row_bytes);
        while (!route_tail_tagged(addr + job.row_bytes, tt_nonce_add(job.xfer_nonce, piece))) {
        }
        if ((tail[5] & 0xFFu) == TT_ROUTE_KIND_MARK) {
            ++marks;
        } else {
            noc1_write(local, job.out_coord, job.out_addr + tail[2] * job.row_bytes, addr, job.row_bytes);
        }
        ++piece;
        slot = slot + 1u == job.slots ? 0u : slot + 1u;
        if (piece - credited < batch && marks < job.waves) {
            continue;
        }
        noc1_wait_landed(); // The slots' rows have left them.
        volatile uint32_t *stage = (volatile uint32_t *)job.stage_addr;
        stage[0] = piece;
        stage[1] = job.xfer_nonce;
        FENCE(); // The NoC reads the line just stored.
        noc1_write(local, job.credit_coord, job.credit_addr, job.stage_addr, 16u);
        credited = piece;
    }
    noc1_wait_landed();
}

// A pump hub (TtEp32PumpHubJob), on three cores, as one cannot route, tag, send and land a piece in the link's time.
// BRISC takes RX pieces in batches of up to PUMP_BATCH, up to PUMP_BATCHES of them in flight, each piece read in on NoC
// 1 under PUMP_RX_ID(b), its tail read ahead of it under the same (NoC 0's responses would come down the hub's column,
// beside every other tile's traffic into it). Once a batch's tails are in BRISC routes it and claims its pieces in
// their next pumps under PUMP_CLAIM_ID(b), the claims' round trip under the pieces' reads; once the pieces are in it
// posts them taken under PUMP_TAKEN_ID and hands the batch to TRISC0 and TRISC1, its routes in its pieces' hand words.
// The hub's own rows go the same way in batches of their own, which need no reads, taking turns with RX batches, so
// that their claims and a relay's interleave in a pump. TRISC0 tags each batch's pieces once claimed and sends them on
// as their slots free up under PUMP_OUT_ID(b) on either NoC; TRISC1 lands the batch's pieces that land under
// PUMP_LAND_ID on NoC 0; each hands the batch back once its writes have left the local ring. Pieces go out on initiator
// PUMP_PIECE_BUF of each NoC and land on PUMP_LAND_BUF of NoC 0, reserved for them, so that a write sets only its
// target, addresses and transaction, and on a static virtual channel, so that a branch's tail lands after its payload
// (noc_reserve_ordered_writes). A read is a packet at most: while the NIU splits a longer one, no other initiator of
// the tile, which both cores share, may take a request (tt-isa-documentation Counters.md, automatic request splitting).
#define PUMP_BATCH 8u
#define PUMP_BATCHES TT_EP32_PUMP_BATCHES
// Own batches in flight at most, leaving the rest to RX batches.
#define PUMP_OWN_BATCHES 2u
#define PUMP_RX_ID(b) (b)
#define PUMP_CLAIM_ID(b) (5u + (b))
#define PUMP_OUT_ID(b) (10u + (b))
#define PUMP_TAKEN_ID 14u
#define PUMP_LAND_ID 14u // On NoC 0; PUMP_TAKEN_ID's are on NoC 1.
#define PUMP_PIECE_BUF 3u
#define PUMP_LAND_BUF NOC_ATOMIC_BUF // NoC 0's: claims go on NoC 1.
#define PUMP_RX_BUF NOC_WRITE_BUF    // NoC 1's: a dsv41 hub's lander holds its read initiator.
static_assert(PUMP_RX_BUF == NOC_WRITE_BUF, "pump_hand's accepted check covers its taken write's too");
static_assert(PUMP_RX_ID(PUMP_BATCHES) <= PUMP_CLAIM_ID(0u) && PUMP_CLAIM_ID(PUMP_BATCHES) <= PUMP_OUT_ID(0u) &&
              PUMP_OUT_ID(PUMP_BATCHES) <= PUMP_TAKEN_ID &&
              16u * (1u + PUMP_BATCHES * TT_EP32_PUMP_NEXT) <= TT_EP32_PUMP_STAGE_BYTES);
// A batch goes to TRISC0 and TRISC1 as its count of pieces in a mailbox word, with PUMP_OWN_BATCH for own rows, whose
// mailboxes hold 4: the batches in flight, or their returns. Each piece's hand word, in the branch area, holds a bit a
// pump it goes on to and PUMP_HAND_LAND if it lands.
#define PUMP_HAND_LAND (1u << TT_EP32_PUMP_NEXT)
#define PUMP_OWN_BATCH (1u << 31)
static_assert(PUMP_BATCHES <= 4u && PUMP_BATCHES * PUMP_BATCH * (4u + (1u + TT_EP32_PUMP_NEXT) * TT_XFER_TAIL_BYTES) <=
                                        TT_EP32_PUMP_BRANCH_BYTES);

// An own row's index into the hub's pumps by its route. A row of no class or chip, or that would land, or go to a pump
// the hub does not feed, fails the job and gives TT_EP32_PUMP_LAND, which no pump takes, so that the hub finishes.
static uint32_t pump_next(const TtEp32PumpHubJob &job, uint32_t route) {
    const uint32_t set = route >> 16, cls = route >> 8 & 0xFFu, dest = route & 0xFFu;
    const uint32_t p = set == job.own_set && cls < TT_EP32_PUMP_CLASSES && dest < TT_A2A_MAX_CHIPS
                           ? tt_pump_own_next(job, cls, dest)
                           : job.pumps;
    if (p >= job.pumps) {
        ep32_fail(TT_EP32_ERROR_ROUTE);
        return TT_EP32_PUMP_LAND;
    }
    return p;
}

// Own row i, or RX piece i in the local ring.
static uint32_t pump_row(const TtEp32PumpHubJob &job, uint32_t i, bool own) {
    return own ? job.rows_addr + i * job.slot_bytes : job.local_addr + i % (2u * job.slots) * job.slot_bytes;
}

static volatile uint32_t *pump_tail(const TtEp32PumpHubJob &job, uint32_t i, bool own) {
    return (volatile uint32_t *)(pump_row(job, i, own) + job.row_bytes);
}

// Batch b's piece j's hand word, its tail as read ahead of it, and the tail it takes to pump p when it branches.
static uint32_t pump_hand_addr(const TtEp32PumpHubJob &job, uint32_t b, uint32_t j) {
    return job.branch_addr + 4u * (b * PUMP_BATCH + j);
}

static uint32_t pump_ahead_tail(const TtEp32PumpHubJob &job, uint32_t b, uint32_t j) {
    return job.branch_addr + 4u * PUMP_BATCHES * PUMP_BATCH + TT_XFER_TAIL_BYTES * (b * PUMP_BATCH + j);
}

static uint32_t pump_branch_tail(const TtEp32PumpHubJob &job, uint32_t b, uint32_t j, uint32_t p) {
    return job.branch_addr + (4u + TT_XFER_TAIL_BYTES) * PUMP_BATCHES * PUMP_BATCH +
           TT_XFER_TAIL_BYTES * ((b * PUMP_BATCH + j) * TT_EP32_PUMP_NEXT + p);
}

// Claim set b's old counts, a line a pump (TT_EP32_PUMP_STAGE_BYTES).
static uint32_t pump_claims(const TtEp32PumpHubJob &job, uint32_t b) {
    return job.stage_addr + 16u * (1u + b * TT_EP32_PUMP_NEXT);
}

// Claims count[p] pieces in each pump p, one atomic a pump into claim set b (BRISC's alone: two cores would share the
// initiator). A line awaiting its old count holds PUMP_UNCLAIMED, as an atomic's count can drop before its returned
// value shows in L1; a line not claimed into holds an old count.
#define PUMP_UNCLAIMED 0xFFFFFFFFu
static void pump_claim(const TtEp32PumpHubJob &job, const uint32_t *count, uint32_t b) {
    uint32_t last = 0u;
    for (uint32_t p = 0; p < job.pumps; ++p) {
        if (count[p]) {
            last = pump_claims(job, b) + 16u * p;
            PHYS_WR32(last, PUMP_UNCLAIMED);
        }
    }
    if (last) {
        settle(last);
    }
    const uint32_t local1 = noc_local_coord(NOC1_BASE);
    for (uint32_t p = 0; p < job.pumps; ++p) {
        if (count[p]) {
            noc_atomic_add(NOC1_BASE, local1, job.tx[p].coord, TT_PUMP_CLAIM_ADDR, pump_claims(job, b) + 16u * p,
                           count[p], PUMP_CLAIM_ID(b));
        }
    }
}

static bool pump_claimed(uint32_t b) {
    return noc_accepted(NOC1_BASE, NOC_ATOMIC_BUF) && noc_idle(NOC1_BASE, PUMP_CLAIM_ID(b));
}

// Claim set b's old counts, once the claims are done and their counts show: each pump's first piece claimed. A pump's
// counts run free for the fabric's whole life and wrap at 2^32, so an old count may be PUMP_UNCLAIMED's own value: a
// line that still holds it once the claims are done and PUMP_CLAIM_POLLS polls are out (ep32_atomic_returned's) holds
// it as the count. A pump this hub claims on is not its own to read from TRISC0, and a count lost before L1 held the
// hub here for good before.
#define PUMP_CLAIM_POLLS 100000u
static void pump_claim_bases(const TtEp32PumpHubJob &job, uint32_t b, uint32_t *base) {
    for (uint32_t polls = 0, in = 0u; !in; ++polls) {
        FENCE(); // The old counts land behind the data cache.
        in = 1u;
        for (uint32_t p = 0; p < job.pumps; ++p) {
            base[p] = PHYS_RD32(pump_claims(job, b) + 16u * p);
            in = in && (base[p] != PUMP_UNCLAIMED || polls >= PUMP_CLAIM_POLLS);
        }
    }
}

// BRISC's side: pieces read and done; own rows begun and own batches in flight, and whether an own batch begins first
// next; batches begun, routed (claimed), handed to TRISC0 and TRISC1, handed back by each, and done, each batch's
// first piece or own row, count and whether it is own, and each piece's dests cut to its one pump (0 for none); polls
// of the oldest batch to route and of the oldest to hand without all their tags in; each dest's hand bits.
struct PumpIn {
    uint32_t first[PUMP_BATCHES], n[PUMP_BATCHES], cut[PUMP_BATCHES][PUMP_BATCH];
    bool own[PUMP_BATCHES];
    uint32_t read, done, own_read, own_flight, begun, routed, handed, sent, land_backs, ended, route_polls, hand_polls;
    uint32_t to[TT_EP32_PUMP_SETS][TT_A2A_MAX_CHIPS];
};
// Polls past which a batch read in without all its tags fails the hub.
#define PUMP_TAG_POLLS 4096u

// The pieces the pump has posted landed.
static uint32_t pump_landed(const TtEp32PumpHubJob &job) {
    const volatile uint32_t *line = (const volatile uint32_t *)job.line_addr;
    FENCE(); // The landed line comes over the NoC, behind the data cache.
    return line[1] == job.xfer_nonce ? line[0] : job.count_base;
}

// Begins a batch of the pieces landed and not yet read, if one may begin: its tails read ahead, then its pieces. A
// batch takes half a batch or more while another is read in: a batch's slot is held for its whole way out, so small
// batches under a stream would run out of slots. A batch stops at the RX ring's end, and so at the local ring's, and is
// read in as many pieces a request as one packet holds.
static bool pump_begin_rx(const TtEp32PumpHubJob &job, PumpIn &in) {
    const uint32_t landed = pump_landed(job);
    const uint32_t room = in.done + 2u * job.slots - in.read, b = in.begun % PUMP_BATCHES;
    const uint32_t least = in.handed == in.begun ? 1u : PUMP_BATCH / 2u;
    if (in.begun - in.ended == PUMP_BATCHES || landed - in.read < least || room == 0u) {
        return false;
    }
    const uint32_t slot = in.read % job.slots, n = landed - in.read < PUMP_BATCH ? landed - in.read : PUMP_BATCH;
    const uint32_t to_end = job.slots - slot, upto = n < room ? n : room;
    in.first[b] = in.read;
    in.n[b] = upto < to_end ? upto : to_end;
    in.own[b] = false;
    const uint32_t local = noc_local_coord(NOC1_BASE), per = NOC_PACKET_BYTES / job.slot_bytes;
    for (uint32_t j = 0; j < in.n[b]; ++j) {
        noc_read_on(NOC1_BASE, PUMP_RX_BUF, local, job.ring_coord,
                    job.ring_addr + (slot + j) * job.slot_bytes + job.row_bytes, pump_ahead_tail(job, b, j),
                    TT_XFER_TAIL_BYTES, PUMP_RX_ID(b));
    }
    for (uint32_t j = 0; j < in.n[b]; j += per) {
        const uint32_t count = in.n[b] - j < per ? in.n[b] - j : per;
        noc_read_on(NOC1_BASE, PUMP_RX_BUF, local, job.ring_coord, job.ring_addr + (slot + j) * job.slot_bytes,
                    pump_row(job, in.read + j, false),
                    (count - 1u) * job.slot_bytes + job.row_bytes + TT_XFER_TAIL_BYTES, PUMP_RX_ID(b));
    }
    in.read += in.n[b];
    ++in.begun;
    return true;
}

// The own rows from row i on, at most n, whose release (TtRouteTail time) has come.
static uint32_t pump_own_released(const TtEp32PumpHubJob &job, uint32_t i, uint32_t n) {
    const uint32_t since = PHYS_RD32(WALL_CLOCK) - job.start;
    uint32_t k = 0;
    while (k < n && pump_tail(job, i + k, true)[7] <= since) {
        ++k;
    }
    return k;
}

// Begins a batch of the own rows released and not yet begun, if one may begin.
static bool pump_begin_own(const TtEp32PumpHubJob &job, PumpIn &in) {
    if (in.begun - in.ended == PUMP_BATCHES || in.own_flight == PUMP_OWN_BATCHES) {
        return false;
    }
    const uint32_t left = job.rows - in.own_read;
    const uint32_t n = pump_own_released(job, in.own_read, left < PUMP_BATCH ? left : PUMP_BATCH);
    if (n == 0u) {
        return false;
    }
    const uint32_t b = in.begun % PUMP_BATCHES;
    in.first[b] = in.own_read;
    in.n[b] = n;
    in.own[b] = true;
    in.own_read += in.n[b];
    ++in.own_flight;
    ++in.begun;
    return true;
}

// Begins a batch of own rows on a hub with rows, else of RX pieces.
static void pump_begin(const TtEp32PumpHubJob &job, PumpIn &in) {
    (void)(job.rows ? pump_begin_own(job, in) : pump_begin_rx(job, in));
}

// Whether pieces [first, first + n), whose tails are `stride` apart from `tails` on, show their tags: a read's count
// can drop before its data shows in L1, so a piece or a tail read in is known by its tags (the pump posts a piece only
// once its tail has landed, and a piece is read within one packet, its tail last).
static bool pump_tags_in(const TtEp32PumpHubJob &job, uint32_t tails, uint32_t stride, uint32_t first, uint32_t n) {
    FENCE(); // The pieces land behind the data cache.
    for (uint32_t j = 0; j < n; ++j) {
        const volatile uint32_t *tail = (const volatile uint32_t *)(tails + j * stride);
        const uint32_t tag = tt_pump_piece_tag(job.rx_tag, first + j);
        if (tail[0] != tag || tail[4] != tag) {
            return false;
        }
    }
    return true;
}

// Batch b's piece j's dests, `tail` read ahead, cut to the reach of each of its pumps (its route set's): in a branch
// tail a pump, the rest of its tail copied, when it goes to more than one; the cut for its own tail, or 0 when that
// keeps its dests.
static uint32_t pump_cut(const TtEp32PumpHubJob &job, const volatile uint32_t *tail, uint32_t dests,
                         const uint32_t *reach, uint32_t pumps, uint32_t b, uint32_t j) {
    if (pumps & (pumps - 1u)) {
        for (uint32_t bits = pumps; bits; bits &= bits - 1u) {
            const uint32_t p = uint32_t(__builtin_ctz(bits));
            volatile uint32_t *branch = (volatile uint32_t *)pump_branch_tail(job, b, j, p);
            branch[1] = tail[1];
            branch[2] = tail[2];
            branch[5] = tail[5];
            branch[6] = dests & reach[p];
            branch[7] = tail[7];
        }
        return 0u;
    }
    return pumps && (dests & ~reach[__builtin_ctz(pumps)]) ? dests & reach[__builtin_ctz(pumps)] : 0u;
}

// Routes own batch b, each row whole to its pump, and claims its pieces.
static void pump_route_own(const TtEp32PumpHubJob &job, PumpIn &in, uint32_t b) {
    uint32_t count[TT_EP32_PUMP_NEXT];
    for (uint32_t p = 0; p < job.pumps; ++p) {
        count[p] = 0u;
    }
    for (uint32_t j = 0; j < in.n[b]; ++j) {
        const uint32_t p = pump_next(job, pump_tail(job, in.first[b] + j, true)[1]);
        if (p != TT_EP32_PUMP_LAND) {
            ++count[p];
        }
        *(volatile uint32_t *)pump_hand_addr(job, b, j) = p == TT_EP32_PUMP_LAND ? 0u : 1u << p;
    }
    pump_claim(job, count, b);
    ++in.routed;
}

// Routes the oldest batch begun and not yet routed once its tails are in, by their dests (each dest's hand bits in
// in.to), into its pieces' hand words, branch tails and cuts, and claims its pieces in their pumps. A piece with no
// dests, or to a chip neither a pump nor this one's landing reaches, fails the job.
static void pump_route(const TtEp32PumpHubJob &job, PumpIn &in) {
    const uint32_t b = in.routed % PUMP_BATCHES;
    if (in.routed == in.begun) {
        return;
    }
    if (in.own[b]) {
        pump_route_own(job, in, b);
        return;
    }
    if (!pump_tags_in(job, pump_ahead_tail(job, b, 0u), TT_XFER_TAIL_BYTES, in.first[b], in.n[b])) {
        if (++in.route_polls < PUMP_TAG_POLLS) {
            return;
        }
        ep32_fail(TT_EP32_ERROR_PUMP_TAG);
    }
    in.route_polls = 0u;
    uint32_t count[TT_EP32_PUMP_NEXT];
    for (uint32_t p = 0; p < job.pumps; ++p) {
        count[p] = 0u;
    }
    for (uint32_t j = 0; j < in.n[b]; ++j) {
        const volatile uint32_t *tail = (const volatile uint32_t *)pump_ahead_tail(job, b, j);
        const uint32_t dests = tail[6], set = tail[1] >> 16 & (TT_EP32_PUMP_SETS - 1u);
        if (!dests || tail[1] >> 16 >= TT_EP32_PUMP_SETS) {
            ep32_fail(TT_EP32_ERROR_ROUTE);
        }
        uint32_t hand = 0u;
        for (uint32_t bits = dests; bits; bits &= bits - 1u) {
            const uint32_t bit = in.to[set][__builtin_ctz(bits)];
            if (!bit) {
                ep32_fail(TT_EP32_ERROR_ROUTE);
            }
            hand |= bit;
        }
        for (uint32_t bits = hand & (PUMP_HAND_LAND - 1u); bits; bits &= bits - 1u) {
            ++count[__builtin_ctz(bits)];
        }
        const uint32_t placed = tt_pump_place_bytes(tail[5]);
        if ((hand & PUMP_HAND_LAND) && job.land_slots == 0u && (placed == 0u || placed > job.row_bytes)) {
            ep32_fail(TT_EP32_ERROR_ROUTE);
        }
        in.cut[b][j] = pump_cut(job, tail, dests, job.reach[set], hand & (PUMP_HAND_LAND - 1u), b, j);
        *(volatile uint32_t *)pump_hand_addr(job, b, j) = hand;
    }
    pump_claim(job, count, b);
    ++in.routed;
}

// Posts the pieces taken so far to the pump, which frees their RX slots.
static void pump_post_taken(const TtEp32PumpHubJob &job, uint32_t taken) {
    volatile uint32_t *stage = (volatile uint32_t *)job.stage_addr;
    // Settled, as the NoC reads the line, and TRISC0, once handed, the cuts, hand words and branch tails before it.
    stage[0] = taken;
    store_settled(job.stage_addr + 4u, job.xfer_nonce);
    noc_write_ordered(NOC1_BASE, noc_local_coord(NOC1_BASE), job.ring_coord, TT_PUMP_TAKEN_ADDR, job.stage_addr, 16u,
                      PUMP_TAKEN_ID);
}

// Hands a batch to TRISC0 and TRISC1: its rows, and PUMP_OWN_BATCH for own rows.
static void pump_hand_word(PumpIn &in, uint32_t word) {
    mailbox_push(MAILBOX_TRISC(0u), word);
    mailbox_push(MAILBOX_TRISC(1u), word);
    ++in.handed;
}

// Hands the oldest batch routed and not yet handed to TRISC0 and TRISC1, its hand words before its word: an own batch
// at once, RX pieces once in and the last taken line has gone, each piece's own tail cut.
static void pump_hand(const TtEp32PumpHubJob &job, PumpIn &in) {
    const uint32_t b = in.handed % PUMP_BATCHES;
    if (in.handed != in.routed && in.own[b]) {
        settle(pump_hand_addr(job, b, in.n[b] - 1u)); // TRISC0 and TRISC1 read the hand words.
        pump_hand_word(in, in.n[b] | PUMP_OWN_BATCH);
        return;
    }
    if (in.handed == in.routed || !noc_accepted(NOC1_BASE, PUMP_RX_BUF) || !noc_idle(NOC1_BASE, PUMP_RX_ID(b)) ||
        !noc_writes_sent(NOC1_BASE, PUMP_TAKEN_ID)) {
        return;
    }
    const uint32_t addr = pump_row(job, in.first[b], false);
    if (!pump_tags_in(job, addr + job.row_bytes, job.slot_bytes, in.first[b], in.n[b])) {
        if (++in.hand_polls < PUMP_TAG_POLLS) {
            return;
        }
        ep32_fail(TT_EP32_ERROR_PUMP_TAG);
    }
    in.hand_polls = 0u;
    for (uint32_t j = 0; j < in.n[b]; ++j) {
        if (in.cut[b][j]) {
            ((volatile uint32_t *)(addr + j * job.slot_bytes + job.row_bytes))[6] = in.cut[b][j];
        }
    }
    pump_post_taken(job, in.first[b] + in.n[b]);
    pump_hand_word(in, in.n[b]);
}

// TRISC0's side.

// Whether the hub job's shape is one the kernel runs (whole pieces in a packet, a local ring and a land ring whose
// tags wrap, its pumps' arrays, a start for own rows' releases); if not, the job fails TT_EP32_ERROR_JOB.
static bool pump_hub_runs(const TtEp32PumpHubJob &job) {
    const bool runs = tt_pump_ring_wraps(2u * job.slots) &&
                      (job.land_slots == 0u || tt_pump_ring_wraps(job.land_slots)) &&
                      job.slot_bytes <= NOC_PACKET_BYTES && job.row_bytes + TT_XFER_TAIL_BYTES <= job.slot_bytes &&
                      job.pumps <= TT_EP32_PUMP_NEXT && (job.rows == 0u || job.start != 0u);
    if (!runs) {
        ep32_fail(TT_EP32_ERROR_JOB);
    }
    return runs;
}

// The tail at `addr` takes `piece` into its place word and its tag in pump p into its tag words, ready for the NoC once
// settled; returns the word stored last.
static uint32_t pump_tag(const TtEp32PumpHubJob &job, uint32_t addr, uint32_t p, uint32_t piece) {
    volatile uint32_t *tail = (volatile uint32_t *)addr;
    const uint32_t tag = tt_pump_piece_tag(job.tx[p].tag, piece);
    tail[3] = piece;
    tail[0] = tag;
    tail[4] = tag;
    return addr + 16u;
}

// Each pump's freed count, as its line last showed.
struct PumpFreed {
    uint32_t count[TT_EP32_PUMP_NEXT];
};

static void pump_read_freed(const TtEp32PumpHubJob &job, PumpFreed &freed) {
    FENCE();
    for (uint32_t p = 0; p < job.pumps; ++p) {
        const volatile uint32_t *line = (const volatile uint32_t *)job.tx[p].freed_addr;
        freed.count[p] = line[1] == job.xfer_nonce ? line[0] : job.count_base;
    }
}

// Sends the row at `addr` with the tail at `tail` on as `piece` of pump p under `id`, in one write when the tail is
// the row's own; false while the pump has no room for it.
static bool pump_send(const TtEp32PumpHubJob &job, const PumpFreed &freed, uint32_t addr, uint32_t tail, uint32_t p,
                      uint32_t piece, uint32_t id) {
    const TtEp32PumpTx &tx = job.tx[p];
    if (piece - freed.count[p] >= tx.slots) {
        return false;
    }
    const uint32_t noc = noc_base(tx.noc), slot = tx.ring_addr + piece % tx.slots * job.slot_bytes;
    if (tail == addr + job.row_bytes) {
        noc_write_reserved_tagged_to(noc, PUMP_PIECE_BUF, tx.coord, slot, addr, job.row_bytes + TT_XFER_TAIL_BYTES, id);
        return true;
    }
    noc_write_reserved_tagged_to(noc, PUMP_PIECE_BUF, tx.coord, slot, addr, job.row_bytes, id);
    noc_write_reserved_tagged_to(noc, PUMP_PIECE_BUF, tx.coord, slot + job.row_bytes, tail, TT_XFER_TAIL_BYTES, id);
    return true;
}

// Whether TRISC0's writes under `id` have left L1.
static bool pump_writes_sent(uint32_t id) {
    return noc_accepted(NOC0_BASE, PUMP_PIECE_BUF) && noc_accepted(NOC1_BASE, PUMP_PIECE_BUF) &&
           noc_writes_sent(NOC0_BASE, id) && noc_writes_sent(NOC1_BASE, id);
}

// A handed batch in flight: each piece's hand word and the bits of it not yet done; each pump's piece for the batch's
// next send to it; the batch's first piece with bits left.
enum PumpStage : uint32_t {
    PUMP_CLAIMING,
    PUMP_SENDING,
    PUMP_DRAINING
};
struct PumpBatch {
    uint32_t n, addr, stage, sent;
    uint32_t hand[PUMP_BATCH], left[PUMP_BATCH], piece[TT_EP32_PUMP_NEXT];
};

// Takes the batch of n pieces from `addr` on as batch b, with its hand words from BRISC.
static void pump_take_hand(const TtEp32PumpHubJob &job, PumpBatch &batch, uint32_t n, uint32_t addr, uint32_t b) {
    FENCE(); // BRISC's hand words are behind the data cache.
    batch.n = n;
    batch.addr = addr;
    batch.stage = PUMP_CLAIMING;
    batch.sent = 0u;
    for (uint32_t j = 0; j < n; ++j) {
        batch.hand[j] = *(const volatile uint32_t *)pump_hand_addr(job, b, j);
    }
}

// The tail batch b's piece j takes to pump p: its own when it goes to one pump, its branch tail when to more.
static uint32_t pump_out_tail(const TtEp32PumpHubJob &job, const PumpBatch &batch, uint32_t b, uint32_t j, uint32_t p) {
    const uint32_t pumps = batch.hand[j] & (PUMP_HAND_LAND - 1u);
    return pumps & (pumps - 1u) ? pump_branch_tail(job, b, j, p) : batch.addr + j * job.slot_bytes + job.row_bytes;
}

// Tags each of batch b's pieces, now claimed, as its piece in each of its pumps.
static void pump_tag_batch(const TtEp32PumpHubJob &job, PumpBatch &batch, uint32_t b) {
    pump_claim_bases(job, b, batch.piece);
    uint32_t piece[TT_EP32_PUMP_NEXT];
    for (uint32_t p = 0; p < job.pumps; ++p) {
        piece[p] = batch.piece[p];
    }
    uint32_t last = 0u;
    for (uint32_t j = 0; j < batch.n; ++j) {
        for (uint32_t bits = batch.hand[j] & (PUMP_HAND_LAND - 1u); bits; bits &= bits - 1u) {
            const uint32_t p = uint32_t(__builtin_ctz(bits));
            last = pump_tag(job, pump_out_tail(job, batch, b, j, p), p, piece[p]++);
        }
    }
    if (last) {
        settle(last); // The NoC reads the tails just stored.
    }
}

// Sends batch b's pieces on to their pumps as far as the pumps have room, each pump's in order and none waiting on
// another pump's: a claimed piece held behind a full pump would hold up its own pump's other producers, a wait the
// routes' order does not have, and the waits could close a cycle. True once all are sent.
static bool pump_send_batch(const TtEp32PumpHubJob &job, const PumpFreed &freed, PumpBatch &batch, uint32_t b) {
    uint32_t full = 0u;
    for (uint32_t j = batch.sent; j < batch.n; ++j) {
        const uint32_t addr = batch.addr + j * job.slot_bytes;
        for (uint32_t bits = batch.left[j] & ~full; bits; bits &= bits - 1u) {
            const uint32_t p = uint32_t(__builtin_ctz(bits));
            if (!pump_send(job, freed, addr, pump_out_tail(job, batch, b, j, p), p, batch.piece[p], PUMP_OUT_ID(b))) {
                full |= 1u << p;
                continue;
            }
            ++batch.piece[p];
            batch.left[j] &= ~(1u << p);
        }
        batch.sent += batch.sent == j && !batch.left[j] ? 1u : 0u;
    }
    return batch.sent == batch.n;
}

// Moves batch b on as far as it can go; true once it is done.
static bool pump_batch_step(const TtEp32PumpHubJob &job, const PumpFreed &freed, PumpBatch &batch, uint32_t b) {
    if (batch.stage == PUMP_CLAIMING) {
        if (!pump_claimed(b)) {
            return false;
        }
        pump_tag_batch(job, batch, b);
        for (uint32_t j = 0; j < batch.n; ++j) {
            batch.left[j] = batch.hand[j] & (PUMP_HAND_LAND - 1u);
        }
        batch.stage = PUMP_SENDING;
    }
    if (batch.stage == PUMP_SENDING) {
        if (!pump_send_batch(job, freed, batch, b)) {
            return false;
        }
        batch.stage = PUMP_DRAINING;
    }
    return pump_writes_sent(PUMP_OUT_ID(b));
}

// Batches are taken, claimed and done in order: only the oldest drains, and each one done goes back to BRISC, then a
// last word once BRISC's 0 has come (no batch left) and every write is done. Started and stopped by BRISC through the
// mailboxes alone: a PCBuf barrier waits on Tensix thread 0 too, which other kernels on the tile drive.
extern "C" void ep32_pump_tx_main() {
    TtEp32PumpHubJob job;
    copy_words(&job, (const volatile TtEp32PumpHubJob *)mailbox_pop(MAILBOX_BRISC), sizeof(job));
    noc_reserve_ordered_writes(NOC0_BASE, PUMP_PIECE_BUF, noc_local_coord(NOC0_BASE));
    noc_reserve_ordered_writes(NOC1_BASE, PUMP_PIECE_BUF, noc_local_coord(NOC1_BASE));
    // RX pieces and own rows taken; batches taken and done.
    uint32_t first = 0, own_row = 0, begun = 0, ended = 0;
    PumpBatch batches[PUMP_BATCHES];
    PumpFreed freed;
    for (bool stop = false; !stop;) {
        pump_read_freed(job, freed);
        if (begun - ended < PUMP_BATCHES && mailbox_ready(MAILBOX_BRISC)) {
            const uint32_t word = mailbox_pop(MAILBOX_BRISC), n = word & ~PUMP_OWN_BATCH;
            const bool own = word & PUMP_OWN_BATCH;
            stop = word == 0u;
            if (!stop) {
                uint32_t &at = own ? own_row : first;
                pump_take_hand(job, batches[begun % PUMP_BATCHES], n, pump_row(job, at, own), begun % PUMP_BATCHES);
                at += n;
                ++begun;
            }
        }
        for (uint32_t k = ended; k != begun; ++k) {
            PumpBatch &batch = batches[k % PUMP_BATCHES];
            if (batch.stage == PUMP_DRAINING && k != ended) {
                continue;
            }
            if (pump_batch_step(job, freed, batch, k % PUMP_BATCHES) && k == ended) {
                ++ended;
                mailbox_push(MAILBOX_BRISC, k);
            }
        }
    }
    for (uint32_t id = PUMP_OUT_ID(0u); id < PUMP_OUT_ID(PUMP_BATCHES); ++id) {
        while (!pump_writes_sent(id)) {
        }
        noc_wait_done(NOC0_BASE, id);
        noc_wait_done(NOC1_BASE, id);
    }
    mailbox_push(MAILBOX_BRISC, 0u);
}

// TRISC1's side.

// Lands the piece at `addr` by its place (TtEp32PumpPlaces): a tile's after every landing before it is acknowledged.
static void pump_land_placed(const TtEp32PumpHubJob &job, uint32_t addr) {
    const volatile TtEp32PumpPlaces &places = *(const volatile TtEp32PumpPlaces *)job.land_addr;
    const volatile uint32_t *tail = (const volatile uint32_t *)(addr + job.row_bytes);
    const uint32_t meta = tail[2], coord = tt_pump_place_coord(meta);
    if (coord >= TT_EP32_PUMP_PLACE_TILES) {
        noc_wait_accepted(NOC0_BASE, PUMP_LAND_BUF);
        while (!noc_idle(NOC0_BASE, PUMP_LAND_ID)) {
        }
    }
    noc_write_reserved_tagged_to(NOC0_BASE, PUMP_LAND_BUF, places.coord[coord], tt_pump_place_addr(meta), addr,
                                 tt_pump_place_bytes(tail[5]), PUMP_LAND_ID);
}

// Lands the piece at `addr` in the land ring's next slot, its tail retagged: its own in place, in one write (a packet,
// so the tail lands last), or, when `stage` is not 0, a copy staged there, written after the payload; false while the
// ring's consumer has not freed the slot.
static bool pump_land(const TtEp32PumpHubJob &job, uint32_t addr, uint32_t stage, uint32_t &landed) {
    if (job.land_slots == 0u) {
        pump_land_placed(job, addr);
        ++landed;
        return true;
    }
    const volatile uint32_t *line = (const volatile uint32_t *)job.land_line_addr;
    FENCE(); // The consumer's line is written behind the data cache.
    const uint32_t freed = line[1] == job.xfer_nonce ? line[0] : 0u;
    if (landed - freed >= job.land_slots) {
        return false;
    }
    const uint32_t tail = addr + job.row_bytes, tag = tt_pump_piece_tag(job.land_tag, landed);
    const uint32_t dst = job.land_addr + landed % job.land_slots * job.slot_bytes;
    volatile uint32_t *staged = (volatile uint32_t *)(stage ? stage : tail);
    if (stage) {
        // Words 0, 3 and 4 of the piece's own tail are TRISC0's while it tags the piece out.
        const volatile uint32_t *own = (const volatile uint32_t *)tail;
        staged[1] = own[1];
        staged[2] = own[2];
        staged[5] = own[5];
        staged[6] = own[6];
    }
    staged[3] = 0u;
    staged[7] = PHYS_RD32(WALL_CLOCK);
    staged[0] = tag;
    staged[4] = tag;
    settle((uint32_t)&staged[4]); // The NoC reads the tail just stored.
    if (stage) {
        noc_write_reserved_tagged_to(NOC0_BASE, PUMP_LAND_BUF, job.land_coord, dst, addr, job.row_bytes, PUMP_LAND_ID);
        noc_write_reserved_tagged_to(NOC0_BASE, PUMP_LAND_BUF, job.land_coord, dst + job.row_bytes, stage,
                                     TT_XFER_TAIL_BYTES, PUMP_LAND_ID);
    } else {
        noc_write_reserved_tagged_to(NOC0_BASE, PUMP_LAND_BUF, job.land_coord, dst, addr,
                                     job.row_bytes + TT_XFER_TAIL_BYTES, PUMP_LAND_ID);
    }
    ++landed;
    return true;
}

static bool pump_lands_sent() {
    return noc_accepted(NOC0_BASE, PUMP_LAND_BUF) && noc_writes_sent(NOC0_BASE, PUMP_LAND_ID);
}

// Each batch handed it in turn, its pieces that land into the land ring in order, and the batch handed back to BRISC
// once those writes have left the local ring; then a last word once BRISC's 0 has come and every write is done. A piece
// that TRISC0 sends on to one pump takes its own tail there (pump_out_tail), so its landing stages a copy in the
// piece's first branch tail, which it leaves unused.
extern "C" void ep32_pump_land_main() {
    TtEp32PumpHubJob job;
    copy_words(&job, (const volatile TtEp32PumpHubJob *)mailbox_pop(MAILBOX_BRISC), sizeof(job));
    noc_reserve_ordered_writes(NOC0_BASE, PUMP_LAND_BUF, noc_local_coord(NOC0_BASE));
    uint32_t first = 0, begun = 0, landed = 0;
    for (;;) {
        while (!mailbox_ready(MAILBOX_BRISC)) {
        }
        const uint32_t word = mailbox_pop(MAILBOX_BRISC), n = word & ~PUMP_OWN_BATCH, b = begun % PUMP_BATCHES;
        if (word == 0u) {
            break;
        }
        FENCE(); // BRISC's hand words and cuts are behind the data cache.
        for (uint32_t j = 0; j < n; ++j) {
            const uint32_t hand = *(const volatile uint32_t *)pump_hand_addr(job, b, j);
            const uint32_t pumps = hand & (PUMP_HAND_LAND - 1u);
            const uint32_t stage = pumps && !(pumps & (pumps - 1u)) ? pump_branch_tail(job, b, j, 0u) : 0u;
            while ((hand & PUMP_HAND_LAND) && !pump_land(job, pump_row(job, first + j, false), stage, landed)) {
            }
        }
        while (!pump_lands_sent()) {
        }
        mailbox_push(MAILBOX_BRISC, b);
        first += word & PUMP_OWN_BATCH ? 0u : n;
        ++begun;
    }
    noc_wait_done(NOC0_BASE, PUMP_LAND_ID);
    mailbox_push(MAILBOX_BRISC, 0u);
}

TT_TRISC_ENTRY(ep32_pump_land_start, ep32_pump_land_main);

// BRISC's side, with TRISC0 and TRISC1 started on the job.
TT_TRISC_ENTRY(ep32_pump_tx_start, ep32_pump_tx_main);

static void ep32_pump_hub(const volatile TtEp32PumpHubJob &posted) {
    // In the core's local data RAM: its fields are read for every row, and L1 is busy with the rows.
    TtEp32PumpHubJob job;
    copy_words(&job, &posted, sizeof(job));
    if (!pump_hub_runs(job)) {
        return;
    }
    // Another kernel's broadcast on the tile can leave its transaction's outstanding count behind.
    for (uint32_t id = PUMP_RX_ID(0u); id <= PUMP_TAKEN_ID; ++id) {
        noc_clear_outstanding(NOC0_BASE, id);
        noc_clear_outstanding(NOC1_BASE, id);
    }
    trisc_launch(0u, ep32_pump_tx_start);
    mailbox_push(MAILBOX_TRISC(0u), (uint32_t)&posted);
    trisc_launch(1u, ep32_pump_land_start);
    mailbox_push(MAILBOX_TRISC(1u), (uint32_t)&posted);
    PumpIn in;
    in.read = in.done = job.count_base;
    in.own_read = in.own_flight = in.begun = in.routed = in.handed = in.sent = in.land_backs = 0u;
    in.ended = in.route_polls = in.hand_polls = 0u;
    for (uint32_t set = 0; set < TT_EP32_PUMP_SETS; ++set) {
        for (uint32_t d = 0; d < TT_A2A_MAX_CHIPS; ++d) {
            in.to[set][d] = job.land_dests >> d & 1u ? PUMP_HAND_LAND : 0u;
            for (uint32_t p = 0; p < job.pumps; ++p) {
                in.to[set][d] |= (job.reach[set][p] >> d & 1u) << p;
            }
        }
    }
    volatile uint32_t *result = (volatile uint32_t *)job.result_addr;
    const volatile uint32_t *stop = (const volatile uint32_t *)job.stop_addr;
    while (stop[0] != job.nonce || in.ended != in.begun || in.read != pump_landed(job) || in.own_read != job.rows) {
        pump_begin(job, in);
        pump_route(job, in);
        pump_hand(job, in);
        if (mailbox_ready(MAILBOX_TRISC(0u))) {
            (void)mailbox_pop(MAILBOX_TRISC(0u));
            ++in.sent;
        }
        if (mailbox_ready(MAILBOX_TRISC(1u))) {
            (void)mailbox_pop(MAILBOX_TRISC(1u));
            ++in.land_backs;
        }
        if (in.ended != in.sent && in.ended != in.land_backs) {
            const uint32_t b = in.ended % PUMP_BATCHES;
            ++in.ended;
            in.own_flight -= in.own[b] ? 1u : 0u;
            if (!in.own[b]) {
                in.done += in.n[b];
                result[1] = wall_clock();
                result[0] = in.done;
                result[2] = job.nonce;
            }
        }
        FENCE(); // The stop line comes over the NoC, behind the data cache.
        if (job.rows && pump_landed(job)) {
            ep32_fail(TT_EP32_ERROR_JOB); // A hub with own rows reads no RX.
            break;
        }
    }
    mailbox_push(MAILBOX_TRISC(0u), 0u);
    mailbox_push(MAILBOX_TRISC(1u), 0u);
    (void)mailbox_pop(MAILBOX_TRISC(0u)); // Each TRISC's last word.
    (void)mailbox_pop(MAILBOX_TRISC(1u));
    trisc_halt(0u);
    trisc_halt(1u);
    for (uint32_t b = 0; b < PUMP_BATCHES; ++b) {
        noc_wait_done(NOC1_BASE, PUMP_RX_ID(b));
    }
}

// Stages the tail {tag, w1, w2, w3, tag, kind, 0, 0} at `stage` (TtRouteTail).
static void stage_route_tail(uint32_t stage, uint32_t tag, uint32_t w1, uint32_t w2, uint32_t w3, uint32_t kind) {
    volatile uint32_t *t = (volatile uint32_t *)stage;
    for (uint32_t i = 0; i < TT_XFER_TAIL_BYTES / 4u; ++i) {
        t[i] = 0u;
    }
    t[0] = tag;
    t[1] = w1;
    t[2] = w2;
    t[3] = w3;
    t[4] = tag;
    t[5] = kind;
}

// A route job's row: its dest chip, its user (the wave's TT_EP32_CHIP_USERS on), its rank and its global expert.
struct RouteRow {
    uint32_t dest, user, rank, expert;
};

// Row i of a route job (TtEp32RouteJob), the dispatch's from its wave's `route`; false for a map entry that is none of
// the wave's.
static bool route_row(const volatile TtEp32RouteJob &job, const TtEp32Route &route, uint32_t i, RouteRow &row) {
    if (job.maps_addr) {
        const volatile TtEp32MapEntry &map = ((const volatile TtEp32MapEntry *)job.maps_addr)[i];
        row = {map.source, map.user, map.rank, job.first_expert + i / TT_EP32_EXPERT_ROWS};
        return map.nonce == job.nonce && map.user / TT_EP32_CHIP_USERS == job.wave;
    }
    const uint32_t u = i / TT_EP32_TOP_K, k = i % TT_EP32_TOP_K;
    const uint32_t expert = route.expert[u][k];
    row = {expert / TT_EP32_CHIP_EXPERTS, job.wave * TT_EP32_CHIP_USERS + u, k, expert};
    return true;
}

// The route job's wave's entries (TtEp32RouteJob index_addr): first to end - 1 of `order`, or of every entry without.
struct RouteEntries {
    uint32_t first, end;
    const volatile uint16_t *order;
    uint32_t at(uint32_t k) const {
        return order ? order[k] : k;
    }
};

// The combine's maps' entries of the job's wave, sorted by wave in its first.
static RouteEntries route_entries(const volatile TtEp32RouteJob &job, uint32_t entries) {
    if (!job.index_addr) {
        return {0u, entries, nullptr};
    }
    volatile uint32_t *start = (volatile uint32_t *)job.index_addr;
    volatile uint16_t *order = (volatile uint16_t *)(job.index_addr + (TT_EP32_ATTN_WAVES + 1u) * 4u);
    const volatile TtEp32MapEntry *maps = (const volatile TtEp32MapEntry *)job.maps_addr;
    const auto wave_of = [&](uint32_t i) {
        return maps[i].nonce == job.nonce ? maps[i].user / TT_EP32_CHIP_USERS : TT_EP32_ATTN_WAVES;
    };
    if (job.wave == 0u) {
        uint32_t at[TT_EP32_ATTN_WAVES + 1u] = {};
        for (uint32_t i = 0; i < entries; ++i) {
            ++at[wave_of(i) < TT_EP32_ATTN_WAVES ? wave_of(i) : TT_EP32_ATTN_WAVES];
        }
        for (uint32_t w = 0, sum = 0; w <= TT_EP32_ATTN_WAVES; ++w) {
            const uint32_t count = at[w];
            start[w] = sum;
            at[w] = sum;
            sum += count;
        }
        for (uint32_t i = 0; i < entries; ++i) {
            const uint32_t w = wave_of(i);
            if (w < TT_EP32_ATTN_WAVES) {
                order[at[w]++] = uint16_t(i);
            }
        }
    }
    return {start[job.wave], start[job.wave + 1u], order};
}

// This chip's users' rows, or its experts' outputs, of one wave onto the routed transfer's rings (TtEp32RouteJob).
static void ep32_route(const volatile TtEp32RouteJob &job) {
    constexpr uint32_t stage_tails = TT_EP32_CHIP_USERS * TT_EP32_TOP_K;
    const uint32_t local = noc_local_coord(NOC1_BASE), wave = job.wave, rings = job.rings;
    const uint32_t entries = job.maps_addr ? TT_EP32_CHIP_EXPERTS * TT_EP32_EXPERT_ROWS : stage_tails;
    volatile uint32_t *pieces = (volatile uint32_t *)job.state_addr;
    uint32_t next[TT_EP32_ROUTE_RINGS];
    for (uint32_t r = 0; r < rings; ++r) {
        pieces[r] = wave ? pieces[r] : 0u; // A run's rings start over.
        next[r] = pieces[r];
    }
    const auto lane = [&](const RouteRow &row) { return (row.user + row.rank + wave) % 2u; };
    const auto ring_of = [&](const RouteRow &row) {
        return row.dest < TT_EP32_CHIPS ? uint32_t(job.first_hop[row.dest][lane(row)]) : TT_ROUTE_NONE;
    };
    const auto place = [&](const RouteRow &row) {
        return job.maps_addr ? tt_ep32_route_place(row.user, row.rank, job.land_sets, job.row_bytes) : 0u;
    };
    if (job.routes_count) {
        take_count(job.routes_count_addr, job.routes_count);
    }
    if (job.maps_addr) {
        route_wait_free(job.land_line_addr, job.xfer_nonce, wave, job.land_sets); // The chip's own places.
    }
    TtEp32Route route;
    for (uint32_t i = 0; i < sizeof(route) / 4u && !job.maps_addr; ++i) {
        ((uint32_t *)&route)[i] = ((const volatile uint32_t *)job.routes_addr)[i];
    }
    if (job.free_coord) {
        noc1_count(local, job.free_coord, job.free_addr);
    }
    TtEp32Row *table = (TtEp32Row *)job.rows_addr;
    const RouteEntries own = route_entries(job, entries);
    if (own.order) {
        const uint32_t first = wave ? ((const volatile uint32_t *)job.index_addr)[wave - 1u] : 0u;
        for (uint32_t k = first; k < (wave ? own.first : entries); ++k) {
            table[wave ? own.at(k) : k] = {TT_XFER_NONE, 0u};
        }
    }
    // A wave's rows on a ring past its slots: their rings and pieces, in the table's order.
    uint32_t staged = 0, staged_ring[TT_EP32_ROUTE_OVERFLOW], staged_piece[TT_EP32_ROUTE_OVERFLOW];
    for (uint32_t k = own.first; k < own.end; ++k) {
        const uint32_t i = own.at(k);
        RouteRow row;
        if (!route_row(job, route, i, row)) {
            table[i] = {TT_XFER_NONE, 0u};
            continue;
        }
        const uint32_t r = ring_of(row);
        if (r == TT_ROUTE_LAND) {
            table[i] = {job.land_coord, job.land_addr + place(row)};
            continue;
        }
        if (r >= rings || (next[r] - pieces[r] >= job.ring[r].slots && staged == job.overflow_rows)) {
            ep32_fail(TT_EP32_ERROR_ROUTE);
            return;
        }
        const volatile TtEp32Ring &ring = job.ring[r];
        if (next[r] - pieces[r] >= ring.slots) {
            staged_ring[staged] = r;
            staged_piece[staged] = next[r]++;
            table[i] = {local, job.overflow_addr + staged++ * job.slot_bytes};
            continue;
        }
        route_wait_free(ring.line_addr, job.xfer_nonce, next[r], ring.slots);
        table[i] = {ring.coord, ring.addr + next[r]++ % ring.slots * job.slot_bytes};
    }
    send_row_table(job.rows_addr, entries, job.rows_rect, job.rows_tiles, job.rows_ready_addr,
                   tt_nonce_add(job.nonce, wave), job.stage_addr + TT_EP32_ROUTE_STAGE_BYTES - 16u);
    // The producers' rows have landed: each row's tail, its pieces counted again in the table's order, lets its ring's
    // consumer take it.
    take_count(job.rows_count_addr, job.producers);
    for (uint32_t r = 0; r < rings; ++r) {
        next[r] = pieces[r];
    }
    for (uint32_t k = own.first, n = 0; k < own.end; ++k) {
        const uint32_t i = own.at(k);
        RouteRow row;
        if (!route_row(job, route, i, row)) {
            continue;
        }
        const uint32_t r = ring_of(row);
        // A staged row's tail waits behind it in its overflow slot.
        const bool held = table[i].coord == local;
        if (n == stage_tails && !held) {
            noc1_wait_landed(); // The stage's tails have left it.
            n = 0;
        }
        const uint32_t stage = held ? table[i].addr + job.row_bytes : job.stage_addr + n++ * TT_XFER_TAIL_BYTES;
        stage_route_tail(stage, tt_nonce_add(job.xfer_nonce, r == TT_ROUTE_LAND ? wave : next[r]++),
                         row.dest | lane(row) << 8, tt_ep32_route_meta(job.chip, row.user, row.rank, row.expert),
                         place(row), TT_ROUTE_KIND_ROW | wave << 8);
        if (held) {
            continue;
        }
        FENCE(); // The NoC reads the tail just stored.
        noc1_write(local, table[i].coord, table[i].addr + job.row_bytes, stage, TT_XFER_TAIL_BYTES);
    }
    // Each staged row into its ring once its slot is free, its tail once it has landed there.
    FENCE(); // The NoC reads the staged tails just stored.
    for (uint32_t k = 0; k < staged; ++k) {
        const volatile TtEp32Ring &ring = job.ring[staged_ring[k]];
        const uint32_t slot = ring.addr + staged_piece[k] % ring.slots * job.slot_bytes;
        const uint32_t row = job.overflow_addr + k * job.slot_bytes;
        route_wait_free(ring.line_addr, job.xfer_nonce, staged_piece[k], ring.slots);
        noc1_write(local, ring.coord, slot, row, job.row_bytes);
        noc1_wait_landed();
        noc1_write(local, ring.coord, slot + job.row_bytes, row + job.row_bytes, TT_XFER_TAIL_BYTES);
    }
    for (uint32_t r = 0; r < rings; ++r) {
        const volatile TtEp32Ring &ring = job.ring[r];
        const uint32_t stage = job.stage_addr + (stage_tails + r) * TT_XFER_TAIL_BYTES;
        route_wait_free(ring.line_addr, job.xfer_nonce, next[r], ring.slots);
        stage_route_tail(stage, tt_nonce_add(job.xfer_nonce, next[r]), 0u, 0u, 0u, TT_ROUTE_KIND_MARK | wave << 8);
        FENCE(); // The NoC reads the marker just stored.
        noc1_write(local, ring.coord, ring.addr + next[r] % ring.slots * job.slot_bytes + job.row_bytes, stage,
                   TT_XFER_TAIL_BYTES);
        pieces[r] = next[r] + 1u;
    }
    noc1_wait_landed();
}

// The chip's landing rings' rows onto its experts, in arrival order, over every wave (TtEp32LandJob).
static void ep32_land(const volatile TtEp32LandJob &job) {
    const uint32_t local = noc_local_coord(NOC1_BASE), rings = job.rings;
    uint32_t taken[TT_EP32_ROUTE_RINGS], marks[TT_EP32_ROUTE_RINGS], credited[TT_EP32_ROUTE_RINGS];
    uint32_t slots[TT_EP32_CHIP_EXPERTS];
    for (uint32_t r = 0; r < rings; ++r) {
        taken[r] = 0u;
        marks[r] = 0u;
        credited[r] = 0u;
    }
    for (uint32_t e = 0; e < TT_EP32_CHIP_EXPERTS; ++e) {
        slots[e] = 0u;
    }
    // Ring r's pieces taken to its line, once the rows copied out of their slots have landed.
    const auto credit = [&](uint32_t r) {
        noc1_wait_landed();
        volatile uint32_t *stage = (volatile uint32_t *)(job.line_stage + r * 16u);
        stage[0] = taken[r];
        stage[1] = job.xfer_nonce;
        FENCE(); // The NoC reads the line just stored.
        noc1_write(local, job.ring[r].line_coord, job.ring[r].line_addr, uint32_t(stage), 16u);
        credited[r] = taken[r];
    };
    for (uint32_t left = rings; left;) {
        for (uint32_t r = 0; r < rings; ++r) {
            const volatile TtEp32Ring &ring = job.ring[r];
            if (marks[r] == job.waves) {
                continue;
            }
            const uint32_t slot = ring.addr + taken[r] % ring.slots * job.slot_bytes;
            const volatile uint32_t *tail = (const volatile uint32_t *)(slot + job.row_bytes);
            if (!route_tail_tagged(slot + job.row_bytes, tt_nonce_add(job.xfer_nonce, taken[r]))) {
                continue;
            }
            if ((tail[5] & 0xFFu) == TT_ROUTE_KIND_MARK) {
                left -= ++marks[r] == job.waves;
            } else {
                const uint32_t meta = tail[2], e = (meta >> 24) - job.first_expert;
                if (e >= TT_EP32_CHIP_EXPERTS) {
                    ep32_fail(TT_EP32_ERROR_ROUTE);
                    return;
                }
                if (!place_token(job, local, slots, e, slot, meta & 0xFFu, meta >> 8 & 0xFFu, meta >> 16 & 0xFFu)) {
                    return;
                }
            }
            ++taken[r];
            if (taken[r] - credited[r] >= (ring.slots > 1u ? ring.slots / 2u : 1u) || marks[r] == job.waves) {
                credit(r);
            }
        }
    }
    place_finish(job, local, slots);
}

#if defined(TT_FW_DSV41)
#include "decode/dsv41_fw.cpp"
#endif
#if defined(TT_FW_PREFILL)
#include "prefill/dsv41_prefill_fw.cpp"
#endif

// The pump hub runs on both images; the dsv41 image (TT_FW_DSV41) runs it and DeepSeek V4.1's jobs (dsv41_run) and the
// EP32 image the others.
static void ep32_run(const volatile uint32_t *job) {
    const uint32_t kind = job[2];
#if defined(TT_FW_DSV41)
    if (!dsv41_run(kind, job)) {
        ep32_fail(TT_EP32_ERROR_KIND);
    }
#else
    if (kind == TT_EP32_KIND_PUMP_HUB) {
        ep32_pump_hub(*(const volatile TtEp32PumpHubJob *)job);
    } else if (kind == TT_EP32_KIND_EXPERTS) {
        ep32_experts(*(const volatile TtEp32ExpertJob *)job);
    } else if (kind == TT_EP32_KIND_ATTN_CHUNK) {
        ep32_attn_chunk(*(const volatile TtEp32AttnChunkJob *)job);
    } else if (kind == TT_EP32_KIND_ATTN) {
        ep32_attn(*(const volatile TtEp32AttnJob *)job);
    } else if (kind == TT_EP32_KIND_ATTN_MERGE) {
        ep32_attn_merge(*(const volatile TtEp32AttnMergeJob *)job);
    } else if (kind == TT_EP32_KIND_MATMUL_PROBE) {
        ep32_matmul_probe(*(const volatile TtEp32MatmulProbeJob *)job);
    } else if (kind == TT_EP32_KIND_NORM) {
        ep32_norm(*(const volatile TtEp32NormJob *)job);
    } else if (kind == TT_EP32_KIND_ROUTER) {
        ep32_router(*(const volatile TtEp32RouterJob *)job);
    } else if (kind == TT_EP32_KIND_MOE) {
        ep32_moe(*(const volatile TtEp32MoeJob *)job);
    } else if (kind == TT_EP32_KIND_MOE_ROWS) {
        ep32_moe_rows(*(const volatile TtEp32MoeJob *)job);
    } else if (kind == TT_EP32_KIND_HUB) {
        ep32_hub(*(const volatile TtEp32HubJob *)job);
    } else if (kind == TT_EP32_KIND_O) {
        ep32_o(*(const volatile TtEp32OJob *)job);
    } else if (kind == TT_EP32_KIND_QKV) {
        ep32_qkv(*(const volatile TtEp32QkvJob *)job);
    } else if (kind == TT_EP32_KIND_HEAD) {
        ep32_head(*(const volatile TtEp32HeadJob *)job);
    } else if (kind == TT_EP32_KIND_GATHER) {
        ep32_gather(*(const volatile TtEp32GatherJob *)job);
    } else if (kind == TT_EP32_KIND_PICK) {
        ep32_pick(*(const volatile TtEp32PickJob *)job);
    } else if (kind == TT_EP32_KIND_SIZE) {
        ep32_size(*(const volatile TtEp32SizeJob *)job);
    } else if (kind == TT_EP32_KIND_SPREAD) {
        ep32_spread(*(const volatile TtEp32SpreadJob *)job);
    } else if (kind == TT_EP32_KIND_GATE) {
        ep32_gate(*(const volatile TtEp32GateJob *)job);
    } else if (kind == TT_EP32_KIND_SPILL) {
        ep32_spill(*(const volatile TtEp32SpillJob *)job);
    } else if (kind == TT_EP32_KIND_PLACE) {
        ep32_place(*(const volatile TtEp32PlaceJob *)job);
    } else if (kind == TT_EP32_KIND_TOP) {
        ep32_top(*(const volatile TtEp32TopJob *)job);
    } else if (kind == TT_EP32_KIND_ROUTE_SOURCE) {
        ep32_route_source(*(const volatile TtEp32RouteSourceJob *)job);
    } else if (kind == TT_EP32_KIND_ROUTE_DRAIN) {
        ep32_route_drain(*(const volatile TtEp32RouteDrainJob *)job);
    } else if (kind == TT_EP32_KIND_ROUTE) {
        ep32_route(*(const volatile TtEp32RouteJob *)job);
    } else if (kind == TT_EP32_KIND_LAND) {
        ep32_land(*(const volatile TtEp32LandJob *)job);
    } else {
        ep32_fail(TT_EP32_ERROR_KIND);
    }
#endif
}

// What follows the job's end: ready for the next step.
static void ep32_end(const volatile uint32_t *job) {
#if !defined(TT_FW_DSV41)
    if (job[2] == TT_EP32_KIND_O) {
        o_end(*(const volatile TtEp32OJob *)job);
    }
#endif
}

static const volatile TtEp32Layer &ep32_layer() {
    return *(const volatile TtEp32Layer *)TT_EP32_LOADS_ADDR;
}

// Job `job`'s load transaction (TtEp32Layer).
static uint32_t ep32_load_id(uint32_t job) {
    return TT_EP32_LOAD_ID + (job < TT_EP32_LOAD_IDS ? job : TT_EP32_LOAD_IDS - 1u);
}

// The layer's landings armed, then its DRAM loads, each under its own transaction.
static void ep32_issue_loads() {
    const volatile TtEp32Layer &layer = ep32_layer();
    for (uint32_t i = 0; i < layer.arms; ++i) {
        arm_packets(layer.arm[i].addr, layer.arm[i].bytes, layer.arm[i].packet);
    }
    for (uint32_t i = 0; i < layer.loads; ++i) {
        const volatile TtEp32Load &load = layer.load[i];
        mvmul_read_strip(DramRef{layer.dram_coord, load.dram_addr}, 0u, load.bytes, load.l1_addr,
                         ep32_load_id(load.job));
    }
}

// Pull i's bytes on NoC 1, clear of the DRAM reads on NoC 0, under its job's load transaction.
static void ep32_pull_read(const volatile TtEp32Pull &pull) {
    const uint32_t local = noc_local_coord(NOC1_BASE), id = ep32_load_id(pull.job);
    for (uint32_t done = 0; done < pull.bytes; done += TT_NOC_MAX_BULK_BYTES) {
        const uint32_t bytes = pull.bytes - done < TT_NOC_MAX_BULK_BYTES ? pull.bytes - done : TT_NOC_MAX_BULK_BYTES;
        noc_read(NOC1_BASE, local, pull.coord, pull.addr + done, pull.addr + done, bytes, id);
    }
}

// Issues pull i once its source has published it, waiting for that only if `wait`; `pulled` holds the layer's pulls
// issued so far, by bit.
static void ep32_try_pull(uint32_t i, bool wait, uint32_t &pulled) {
    const volatile TtEp32Pull &pull = ep32_layer().pull[i];
    const uint32_t loaded = TT_EP32_LOADED_ADDR + pull.src_job * 4u;
    while (!(pulled >> i & 1u)) {
        if (read_remote_word(pull.coord, loaded, TT_EP32_PULL_SCRATCH_ADDR) == pull.nonce) {
            ep32_pull_read(pull);
            pulled |= 1u << i;
        } else if (!wait) {
            return;
        }
    }
}

// Waits for the loads and pulls job `index` of the program needs, then issues the later jobs' pulls already published,
// so that they land while this job runs.
static void ep32_wait_loads(uint32_t index, uint32_t &pulled) {
    const volatile TtEp32Layer &layer = ep32_layer();
    for (uint32_t i = 0; i < layer.pulls; ++i) {
        if (layer.pull[i].job == index) {
            ep32_try_pull(i, true, pulled);
        }
    }
    noc_wait_outstanding_id(ep32_load_id(index));
    noc_wait_reads(NOC1_BASE, ep32_load_id(index));
    for (uint32_t i = 0; i < layer.pulls; ++i) {
        if (layer.pull[i].job > index) {
            ep32_try_pull(i, false, pulled);
        }
    }
}

// Job `index` of the program as L1 holds it.
static const volatile uint32_t *ep32_program_job(uint32_t index) {
    return (const volatile uint32_t *)(index ? TT_EP32_PROGRAM_ADDR + (index - 1u) * TT_EP32_JOB_BYTES
                                             : TT_EP32_JOB_ADDR);
}

// The layer's job of `kind`, or none.
static const volatile uint32_t *ep32_find_job(uint32_t kind) {
    for (uint32_t i = 0; i <= TT_EP32_PROGRAM_JOBS; ++i) {
        const volatile uint32_t *job = ep32_program_job(i);
        if (i && !job[2]) {
            return nullptr;
        }
        if (job[2] == kind) {
            return job;
        }
    }
    return nullptr;
}

static const volatile TtEp32AttnJob *ep32_attn_job() {
    return (const volatile TtEp32AttnJob *)ep32_find_job(TT_EP32_KIND_ATTN);
}

// The strips a MoE job reads ahead once job `index` has ended (TtEp32MoeJob prefetch_after).
static void ep32_after_job(uint32_t index) {
    const volatile TtEp32MoeJob *moe = (const volatile TtEp32MoeJob *)ep32_find_job(TT_EP32_KIND_MOE);
    if (moe && moe->prefetch_after == index + 1u) {
        moe_read_ahead(*moe);
    }
}

// The attention job's early prefetch, after the layer's loads.
static void ep32_prefetch_early() {
    const volatile TtEp32AttnJob *attn = ep32_attn_job();
    if (attn) {
        attn_prefetch(*attn, 0u, attn->prefetch_early, TT_EP32_ATTN_PREFETCH_ID);
    }
}

// The chip's workers that have published their loads, summed over the launch's layers so far (TtEp32Layer).
static uint32_t ep32_landed_total = 0;

// The rest of the attention job's prefetch, once the chip's published loads have landed if it counts them.
static void ep32_prefetch_rest() {
    const volatile TtEp32AttnJob *attn = ep32_attn_job();
    const volatile TtEp32Layer &layer = ep32_layer();
    if (!attn || attn->prefetch_early == attn->prefetch) {
        return;
    }
    while (layer.landed_coord &&
           read_remote_word(layer.landed_coord, layer.landed_addr, TT_EP32_PULL_SCRATCH_ADDR) < ep32_landed_total) {
    }
    attn_prefetch(*attn, attn->prefetch_early, attn->prefetch, TT_EP32_ATTN_PREFETCH_REST_ID);
}

// The loads of the jobs in the layer's publish mask, waited, and each job's nonce at its loaded word.
static void ep32_publish_loads() {
    const volatile TtEp32Layer &layer = ep32_layer();
    volatile uint32_t *loaded = (volatile uint32_t *)TT_EP32_LOADED_ADDR;
    for (uint32_t i = 0; i <= TT_EP32_PROGRAM_JOBS; ++i) {
        if (layer.publish >> i & 1u) {
            noc_wait_outstanding_id(ep32_load_id(i));
            loaded[i] = ep32_program_job(i)[0];
        }
    }
    if (layer.publish && layer.landed_coord) {
        noc1_count(noc_local_coord(NOC1_BASE), layer.landed_coord, layer.landed_addr);
    }
}

// The step's offset on every nonce and tag the host gave the first step (TtEp32Layer epoch_step).
static uint32_t ep32_epoch = 0;

// The epoch onto a loaded job's nonces and tags: its own, and those of the flags and transfers it waits for or presets.
// A size job's list_nonce stays: the ETH engine offsets its lists' tags itself.
static void ep32_epoch_job(volatile uint32_t *job, uint32_t epoch) {
    const auto add = [epoch](volatile uint32_t &word) { word = tt_nonce_add(word, epoch); };
    add(job[0]);
    switch (job[2]) {
        case TT_EP32_KIND_GATE: {
            volatile TtEp32GateJob &gate = *(volatile TtEp32GateJob *)job;
            add(gate.wait_nonce);
            for (uint32_t i = 0; i < gate.tails; ++i) {
                add(gate.tail_tag[i]);
            }
            break;
        }
        case TT_EP32_KIND_SIZE:
            add(((volatile TtEp32SizeJob *)job)->wait_nonce);
            add(((volatile TtEp32SizeJob *)job)->wave_wait_nonce);
            break;
        case TT_EP32_KIND_QKV:
            add(((volatile TtEp32QkvJob *)job)->ready_nonce);
            break;
        case TT_EP32_KIND_NORM:
            add(((volatile TtEp32NormJob *)job)->token_nonce);
            add(((volatile TtEp32NormJob *)job)->rows_nonce);
            break;
        case TT_EP32_KIND_GATHER:
            add(((volatile TtEp32GatherJob *)job)->tag);
            break;
        case TT_EP32_KIND_HEAD:
            add(((volatile TtEp32HeadJob *)job)->ready_nonce);
            break;
        case TT_EP32_KIND_SPREAD:
            add(((volatile TtEp32SpreadJob *)job)->xfer_nonce);
            break;
        case TT_EP32_KIND_ROUTE_SOURCE:
            add(((volatile TtEp32RouteSourceJob *)job)->xfer_nonce);
            break;
        case TT_EP32_KIND_ROUTE_DRAIN:
            add(((volatile TtEp32RouteDrainJob *)job)->xfer_nonce);
            break;
        case TT_EP32_KIND_ROUTE:
            add(((volatile TtEp32RouteJob *)job)->xfer_nonce);
            break;
        case TT_EP32_KIND_LAND:
            add(((volatile TtEp32LandJob *)job)->xfer_nonce);
            break;
        case TT_EP32_KIND_PUMP_HUB:
#if defined(TT_FW_DSV41)
        case TT_EP32_KIND_DSV41_HUB:
#endif
            add(((volatile TtEp32PumpHubJob *)job)->xfer_nonce);
            break;
    }
}

// The epoch onto the layer just loaded: its jobs and the nonces its header waits for.
static void ep32_epoch_layer(uint32_t epoch) {
    for (uint32_t i = 0; i <= TT_EP32_PROGRAM_JOBS; ++i) {
        volatile uint32_t *job = (volatile uint32_t *)ep32_program_job(i);
        if (i && !job[2]) {
            break;
        }
        ep32_epoch_job(job, epoch);
    }
    volatile TtEp32Layer &layer = *(volatile TtEp32Layer *)TT_EP32_LOADS_ADDR;
    layer.done_nonce = tt_nonce_add(layer.done_nonce, epoch);
    for (uint32_t i = 0; i < layer.pulls; ++i) {
        layer.pull[i].nonce = tt_nonce_add(layer.pull[i].nonce, epoch);
    }
}

// The next layer's first job, program and TtEp32Layer, once the chip's MoE is done with the L1 its loads and
// landings reuse; its jobs' ends start at 0, as the host leaves the first layer's.
static void ep32_next_layer() {
    const volatile TtEp32Layer &layer = ep32_layer();
    const DramRef image{layer.dram_coord, layer.next_addr};
    // A launch's layers share their waves; the next layer's header lands over this one's.
    const uint32_t waves = layer.waves;
    if (layer.done_addr) {
        wait_for_word(*(const volatile uint32_t *)layer.done_addr, layer.done_nonce);
    }
    for (uint32_t i = 0; i <= TT_EP32_PROGRAM_JOBS; ++i) {
        ((volatile uint32_t *)TT_EP32_ENDS_ADDR)[i] = 0u;
    }
    mvmul_read_strip(image, TT_EP32_JOB_ADDR, TT_EP32_JOB_BYTES, TT_EP32_JOB_ADDR, TT_EP32_LOAD_ID);
    mvmul_read_strip(image, TT_EP32_PROGRAM_ADDR, TT_EP32_PROGRAM_JOBS * TT_EP32_JOB_BYTES, TT_EP32_PROGRAM_ADDR,
                     TT_EP32_LOAD_ID);
    mvmul_read_strip(image, TT_EP32_LOADS_ADDR, sizeof(TtEp32Layer), TT_EP32_LOADS_ADDR, TT_EP32_LOAD_ID);
    if (waves > 1u) {
        mvmul_read_strip(image, TT_EP32_WAVE_PATCH_ADDR, TT_EP32_WAVE_PATCHES * sizeof(TtEp32WavePatch),
                         TT_EP32_WAVE_PATCH_ADDR, TT_EP32_LOAD_ID);
    }
    noc_wait_outstanding_id(TT_EP32_LOAD_ID);
}

// Moves jobs first..last from wave `wave` - 1 to `wave` (TtEp32WavePatch).
static void ep32_wave_patches(uint32_t wave, uint32_t job) {
    const volatile TtEp32WavePatch *patch = (const volatile TtEp32WavePatch *)TT_EP32_WAVE_PATCH_ADDR;
    for (uint32_t i = 0; i < ep32_layer().patches; ++i) {
        if (patch[i].job != job) {
            continue;
        }
        volatile uint32_t &word = ((volatile uint32_t *)ep32_program_job(job))[patch[i].word];
        const uint32_t kind = patch[i].kind, delta = patch[i].delta;
        if (kind == TT_EP32_PATCH_NONCE) {
            word = tt_nonce_add(word, delta);
        } else if (kind == TT_EP32_PATCH_STEP) {
            word = word + delta;
        } else if (kind == TT_EP32_PATCH_SET) {
            word = delta;
        } else if (kind == TT_EP32_PATCH_PARITY) {
            word = wave % 2u ? word + delta : word - delta;
        } else if (kind >= TT_EP32_PATCH_NONCE_AT(0u)) {
            word = wave == kind - TT_EP32_PATCH_NONCE_AT(0u) ? tt_nonce_add(delta, ep32_epoch) : word;
        } else {
            word = wave == kind - TT_EP32_PATCH_AT(0u) ? delta : word;
        }
    }
}

// Job `job`'s lag in its wave range (TtEp32Layer wave_lags).
static uint32_t ep32_wave_lag(uint32_t job) {
    return ep32_layer().wave_lags >> (job * TT_EP32_WAVE_LAG_BITS) & ((1u << TT_EP32_WAVE_LAG_BITS) - 1u);
}

// The rounds of the wave range from job `first`: its waves and its greatest lag.
static uint32_t ep32_range_rounds(uint32_t first) {
    uint32_t lag = 0;
    for (uint32_t i = first; i <= TT_EP32_PROGRAM_JOBS; ++i) {
        lag = ep32_wave_lag(i) > lag ? ep32_wave_lag(i) : lag;
        if (ep32_layer().wave_ends >> i & 1u) {
            break;
        }
    }
    return ep32_layer().waves + lag;
}

// Issues job `index`'s loads that land again for each wave (TtEp32Layer wave_loads).
static void ep32_issue_wave_loads(uint32_t index) {
    const volatile TtEp32Layer &layer = ep32_layer();
    for (uint32_t i = 0; i < layer.loads; ++i) {
        const volatile TtEp32Load &load = layer.load[i];
        if (layer.wave_loads >> i & 1u && load.job == index) {
            mvmul_read_strip(DramRef{layer.dram_coord, load.dram_addr}, 0u, load.bytes, load.l1_addr,
                             ep32_load_id(index));
        }
    }
}

// The launch's images run so far, and its jobs' begins and ends (TtEp32Mark progress).
static uint32_t ep32_image = 0, ep32_progress = 0;

// Job `index` of the image in wave `wave`, of `kind`, begun or ended (TT_EP32_MARK_ADDR).
static void ep32_mark(uint32_t wave, uint32_t index, uint32_t kind) {
    volatile TtEp32Mark &mark = *(volatile TtEp32Mark *)TT_EP32_MARK_ADDR;
    mark.image = ep32_image;
    mark.wave = wave;
    mark.job = uint16_t(index);
    mark.kind = uint16_t(kind);
    volatile TtEp32Trace &trace = ((volatile TtEp32Trace *)TT_EP32_TRACE_ADDR)[ep32_progress % TT_EP32_TRACE_ENTRIES];
    trace.clock = wall_clock();
    trace.image = uint8_t(ep32_image);
    trace.wave = uint8_t(wave);
    trace.job = uint8_t(index);
    trace.kind = uint8_t(kind);
    mark.progress = ++ep32_progress;
}

// The layer's program: the first job, then the rest in order, each after its loads, each wave range once per wave
// (TtEp32Layer waves).
static uint32_t ep32_run_layer(bool first) {
    const volatile TtEp32Layer &layer = ep32_layer();
    volatile uint32_t *ends = (volatile uint32_t *)TT_EP32_ENDS_ADDR;
    ep32_landed_total += layer.landed_publishers;
    ep32_issue_loads();
    ep32_prefetch_early();
    ep32_publish_loads();
    ep32_prefetch_rest();
    uint32_t pulled = 0, end = 0, round = 0, rounds = 1, range = 0;
    bool looping = false;
    for (uint32_t i = 0; i <= TT_EP32_PROGRAM_JOBS && (i == 0u || ep32_program_job(i)[2] != 0u); ++i) {
        const volatile uint32_t *job = ep32_program_job(i);
        if (layer.wave_starts >> i & 1u) {
            looping = true;
            range = i;
            rounds = ep32_range_rounds(i);
        }
        // Outside a range a job runs once, as wave 0; a lagged job's rounds before its first wave wrap past the waves.
        const uint32_t wave = looping ? round - ep32_wave_lag(i) : 0u;
        if (wave < layer.waves) {
            if (wave == 0u) {
                ep32_wait_loads(i, pulled);
            } else {
                ep32_wave_patches(wave, i);
                noc_wait_outstanding_id(ep32_load_id(i));
            }
            ep32_mark(wave, i, job[2]);
            ep32_begin(job);
            if (first && i == 0u) {
                ((volatile TtEp32Result *)TT_EP32_RESULT_ADDR)->start = wait_for_start(job[1]);
            }
            ep32_run(job);
            end = wall_clock();
            ends[i] = end;
            ep32_mark(wave, i, job[2]);
            ep32_end(job);
            if (wave == 0u) {
                ep32_after_job(i);
            }
            if (looping && wave + 1u < layer.waves) {
                ep32_issue_wave_loads(i);
            }
        }
        if (!(layer.wave_ends >> i & 1u)) {
            continue;
        }
        if (++round < rounds) {
            i = range - 1u;
        } else {
            round = 0u;
            looping = false;
        }
    }
    return end;
}

extern "C" void brisc_main() {
    hw_init();
    volatile TtEp32Result &result = *(volatile TtEp32Result *)TT_EP32_RESULT_ADDR;
    const uint32_t nonce = *(const volatile uint32_t *)TT_EP32_JOB_ADDR;
    for (uint32_t i = 0; i < sizeof(TtEp32Mark) / 4u; ++i) {
        ((volatile uint32_t *)TT_EP32_MARK_ADDR)[i] = 0u;
    }
    uint32_t end = ep32_run_layer(true);
    uint32_t step = 0;
    while (ep32_layer().next_addr) {
        const uint32_t epoch_step = ep32_layer().epoch_step;
        if (epoch_step && ++step == ep32_layer().steps) {
            break;
        }
        ep32_epoch += epoch_step;
        ep32_step += epoch_step ? 1u : 0u;
        ep32_next_layer();
        ++ep32_image;
        ep32_epoch_layer(ep32_epoch);
        end = ep32_run_layer(false);
    }
    if (result.error == TT_EP32_ERROR_NONE) {
        result.end = end;
    }
    FENCE();
    result.nonce = nonce;
    for (;;) {
    }
}

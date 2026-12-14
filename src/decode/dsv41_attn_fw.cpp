// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// DeepSeek V4.1 Flash's attention on a tile, BRISC's and TRISC2's sides: the unit, the merger's passes, the
// main KV conversion, the gather and the q and o repacks, in the step and as leaf benches. TRISC1's kernels are
// the math thread's. Included by dsv41_fw.cpp.

// The attention core (TtDsv41AttnJob): BRISC unpacks, TRISC1 multiplies (dsv41_attn_math) and TRISC2 runs the
// SFPU and packs, a Dst slot at a time through the ring (attn_slots); a slot's half alternates with its index in the
// unit.

// Each pass of the job's sections, in order: pass(section, first tile, tiles, the first's index in the unit).
template<class Pass> static void dsv41_attn_passes(const volatile TtDsv41AttnJob &job, Pass pass) {
    uint32_t unit = 0;
    for (uint32_t s = 0; s < job.sections; ++s) {
        const uint32_t tiles = job.section_tiles[s];
        for (uint32_t first = 0; first < tiles; first += TT_DSV41_ATTN_PASS_TILES) {
            const uint32_t left = tiles - first;
            pass(s, first, left < TT_DSV41_ATTN_PASS_TILES ? left : TT_DSV41_ATTN_PASS_TILES, unit + first);
        }
        unit += tiles;
    }
}

static uint32_t dsv41_attn_tiles(const volatile TtDsv41AttnJob &job) {
    uint32_t tiles = 0;
    for (uint32_t s = 0; s < job.sections; ++s) {
        tiles += job.section_tiles[s];
    }
    return tiles;
}

// Whether the unit's scores are stashed: more than one pass.
static bool dsv41_attn_stashed(const volatile TtDsv41AttnJob &job) {
    return dsv41_attn_tiles(job) > TT_DSV41_ATTN_PASS_TILES;
}

static uint32_t dsv41_attn_half(uint32_t slot) {
    return slot % 2u * TT_DSV41_ATTN_HALF_ROWS;
}

#if TT_DSV41_LOWLAT
// TRISC1's work of a slot of a unit over `heads` heads: every head's rows by face or, a values slot's, by group of 8
// heads; one group's are the same either way.
static uint32_t dsv41_attn_work(uint32_t heads, bool values) {
    return heads == TT_DSV41_GROUP_HEADS ? DSV41_MATH_ATTN_GROUP : values ? DSV41_MATH_ATTN_VALUES : DSV41_MATH_ATTN;
}

// BRISC: the matmul unpacks of the phase. Unpacker 1 a span of the unit's `heads` heads a bank (q's chunks as BFP8, or
// P's tiles as BF16), unpacker 0 a section block's faces (dsv41.h: W the chunk, Z the tile), transposed for the scores.
static void dsv41_attn_unpack_setup(DataFormat srcb, uint32_t spans, bool transpose, uint32_t heads) {
#else
// BRISC: the matmul unpacks of the phase. Unpacker 1 a span of 64 heads a bank (q's chunks as BFP8, or P's tiles as
// BF16), unpacker 0 a section block's faces (dsv41.h: W the chunk, Z the tile), transposed for the scores.
static void dsv41_attn_unpack_setup(DataFormat srcb, uint32_t spans, bool transpose) {
#endif
    unpack0_config(DataFormat::BFP8, 16u, 16u, 1u, transpose, false);
    cfg(66, TT_DSV41_ATTN_BLOCK_CHUNKS); // unpack0: W dimension
    unpack0_destination(16u);
#if TT_DSV41_LOWLAT
    unpack1_descriptor(srcb, heads * TT_MVMUL_TILE_DIM);
#else
    unpack1_descriptor(srcb, TT_DSV41_HEADS * TT_MVMUL_TILE_DIM);
#endif
    cfg(113u, spans);          // unpack1: Y dimension
    cfg(120u, uint32_t(srcb)); // unpack1: out format
#if TT_DSV41_LOWLAT
    tensix_instruction(TT_OP_SETADCXX(2u, heads * TT_MVMUL_TILE_DIM - 1u, 0u));
#else
    TTI_SETADCXX(2u, TT_DSV41_HEADS * TT_MVMUL_TILE_DIM - 1u, 0u);
#endif
    mvmul_reset_state();
    matmul_unpack_rewind();
}

// BRISC: TRISC1's command (`work`) for slot `slot`.
static void dsv41_attn_slot(uint32_t work, uint32_t spans, uint32_t faces, uint32_t slot) {
    PHYS_WR32(PC_BUF(1u), work);
    PHYS_WR32(PC_BUF(1u), spans);
    PHYS_WR32(PC_BUF(1u), faces);
    PHYS_WR32(PC_BUF(1u), slot % 2u);
}

// Unpacker 0 to block `block` of the section of `tiles` tiles at `section`, from its first chunk, once its UNPACRs of
// the block before have read it.
static void dsv41_attn_block(uint32_t section, uint32_t tiles, uint32_t block) {
    TTI_STALLWAIT(STALL_CFG, WAIT_UNPACK0);
    set_base_cfg_pipelined(L1Base::Unpack0, section + block * tiles * TT_DSV41_ATTN_TILE_BYTES / TT_DSV41_ATTN_BLOCKS);
    set_dma_reg((tiles << 16) | TT_MVMUL_TILE_DIM, 3u);
    tensix_instruction(TT_OP_WRCFG(3u, 0, 65u)); // unpack0: Z dimension
    TTI_SETADCZW(1u, 0u, 0u, 0u, 0u, 2u);        // W0: the block's first chunk
}

// BRISC: a scores slot, q at `q` over tiles [first, first + tiles) of the section of `section_tiles` at `section`: a
// chunk's q span, then its bank of tiles.
#if TT_DSV41_LOWLAT
static void dsv41_attn_scores(uint32_t work, uint32_t q, uint32_t section, uint32_t section_tiles, uint32_t first,
                              uint32_t tiles, uint32_t slot) {
    dsv41_attn_slot(work, TT_DSV41_ATTN_CHUNKS, tiles, slot);
#else
static void dsv41_attn_scores(uint32_t q, uint32_t section, uint32_t section_tiles, uint32_t first, uint32_t tiles,
                              uint32_t slot) {
    dsv41_attn_slot(DSV41_MATH_ATTN, TT_DSV41_ATTN_CHUNKS, tiles, slot);
#endif
    matmul_next_b_section(q);
    tensix_instruction(TT_OP_SETADCXX(1u, tiles * TT_MVMUL_TILE_DIM * TT_MVMUL_TILE_DIM - 1u, 0u));
    tensix_instruction(TT_OP_SETADC(1u, 0u, 2u, first));
    for (uint32_t c = 0; c < TT_DSV41_ATTN_CHUNKS; ++c) {
        if (c % TT_DSV41_ATTN_BLOCK_CHUNKS == 0u) {
            dsv41_attn_block(section, section_tiles, c / TT_DSV41_ATTN_BLOCK_CHUNKS);
        }
        TTI_UNPACR(1u, 4u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
        TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
        TTI_INCADCZW(1u, 0u, 0u, 1u, 0u);
    }
}

#if TT_DSV41_LOWLAT
// BRISC: a P slot's scores, `tiles` tiles of `heads` heads of the stash at `stash`, into its Dst half once the ring has
// room.
static void dsv41_attn_reload(uint32_t stash, uint32_t tiles, uint32_t slot, uint32_t heads) {
#else
// BRISC: a P slot's scores, `tiles` tiles of the stash at `stash`, into its Dst half once the ring has room.
static void dsv41_attn_reload(uint32_t stash, uint32_t tiles, uint32_t slot) {
#endif
    TTI_STALLWAIT(STALL_CFG, WAIT_UNPACK0);
    set_base_cfg_pipelined(L1Base::Unpack0, stash);
    TTI_SEMWAIT(STALL_UNPACK | STALL_SYNC, attn_empty, SEM_WHILE_ZERO);
    TTI_SEMGET(attn_empty);
#if TT_DSV41_LOWLAT
    unpack_f32_to_dst_blocks(0u, tiles * heads / 4u, dsv41_attn_half(slot));
#else
    unpack_f32_to_dst_blocks(0u, tiles * TT_DSV41_HEADS / 4u, dsv41_attn_half(slot));
#endif
    TTI_STALLWAIT(STALL_SYNC, WAIT_UNPACK0);
    TTI_SEMPOST(attn_slots);
}

// Unpacker 0 to block `block` of the section of `tiles` tiles at `section` for the values (X a face, Y the tile, Z the
// chunk), from its first tile.
static void dsv41_attn_values_block(uint32_t section, uint32_t tiles, uint32_t block) {
    TTI_STALLWAIT(STALL_CFG, WAIT_UNPACK0);
    set_base_cfg_pipelined(L1Base::Unpack0, section + block * tiles * TT_DSV41_ATTN_TILE_BYTES / TT_DSV41_ATTN_BLOCKS);
    set_dma_reg((TT_DSV41_ATTN_BLOCK_CHUNKS << 16) | tiles, 3u);
    tensix_instruction(TT_OP_WRCFG(3u, 0, 65u)); // unpack0: Z and Y dimensions
    TTI_SETADCXY(1u, 0u, 0u, 0u, 0u, 2u);        // Y0: the block's first tile
}

// The tile's faces of chunks `c` to c + 3 into a SrcA bank: each UNPACR steps the chunk (Z0) and the bank's face (Z1),
// the last the tile (Y0) and completes the bank.
static void attn_unpack_faces(uint32_t c) {
    tensix_instruction(TT_OP_SETADCZW(1u, 0u, 0u, 0u, c, 5u)); // Z0 the first chunk, Z1 the first face
    TTI_UNPACR(0u, 0x11u, 0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 1u);
    TTI_UNPACR(0u, 0x11u, 0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 1u);
    TTI_UNPACR(0u, 0x11u, 0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 1u);
    TTI_UNPACR(0u, 0x04u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
}

// BRISC: values slot `j`, the dims of chunks 4 j to 4 j + 3 over all the job's sections' `tiles` tiles: each tile's P
// span against the tile's faces of those chunks.
static void dsv41_attn_values(const volatile TtDsv41AttnJob &job, uint32_t tiles, uint32_t j, uint32_t slot) {
    const uint32_t block = j * TT_DSV41_ATTN_PV_CHUNKS / TT_DSV41_ATTN_BLOCK_CHUNKS,
                   chunk = j * TT_DSV41_ATTN_PV_CHUNKS % TT_DSV41_ATTN_BLOCK_CHUNKS;
#if TT_DSV41_LOWLAT
    dsv41_attn_slot(dsv41_attn_work(job.heads, true), tiles, TT_DSV41_ATTN_PV_CHUNKS, slot);
#else
    dsv41_attn_slot(DSV41_MATH_ATTN_VALUES, tiles, TT_DSV41_ATTN_PV_CHUNKS, slot);
#endif
    matmul_next_b_section(job.p_addr);
    for (uint32_t s = 0; s < job.sections; ++s) {
        const uint32_t section_tiles = job.section_tiles[s];
        dsv41_attn_values_block(job.section_addr[s], section_tiles, block);
        for (uint32_t t = 0; t < section_tiles; ++t) {
            TTI_UNPACR(1u, 4u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
            attn_unpack_faces(chunk);
        }
    }
}

// BRISC: the sums slot, each of the `tiles` P spans at `p` against the BFP8 face of ones at `ones`.
#if TT_DSV41_LOWLAT
static void dsv41_attn_sums(uint32_t work, uint32_t p, uint32_t ones, uint32_t tiles, uint32_t slot) {
#else
static void dsv41_attn_sums(uint32_t p, uint32_t ones, uint32_t tiles, uint32_t slot) {
#endif
    cfg(65, (1u << 16) | TT_MVMUL_TILE_DIM); // unpack0: Z dimension
    cfg(66, 1u);                             // unpack0: W dimension
    set_base_cfg(L1Base::Unpack0, ones);
    TTI_SETADCXX(1u, TT_MVMUL_TILE_DIM * TT_MVMUL_TILE_DIM - 1u, 0u);
#if TT_DSV41_LOWLAT
    dsv41_attn_slot(work, tiles, 1u, slot);
#else
    dsv41_attn_slot(DSV41_MATH_ATTN, tiles, 1u, slot);
#endif
    matmul_next_b_section(p);
    for (uint32_t t = 0; t < tiles; ++t) {
        TTI_UNPACR(1u, 4u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
        TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
    }
}

// BRISC's part of a unit: the scores slots; the stash's reloads; once TRISC2 has packed P, the sums and values slots.
static void dsv41_attn_unpacks(const volatile TtDsv41AttnJob &job) {
#if TT_DSV41_LOWLAT
    const uint32_t tiles = dsv41_attn_tiles(job), heads = job.heads, work = dsv41_attn_work(heads, false);
#else
    const uint32_t tiles = dsv41_attn_tiles(job);
#endif
    const bool stashed = dsv41_attn_stashed(job);
    uint32_t slot = 0;
#if TT_DSV41_LOWLAT
    dsv41_attn_unpack_setup(DataFormat::BFP8, TT_DSV41_ATTN_CHUNKS, true, heads);
#else
    dsv41_attn_unpack_setup(DataFormat::BFP8, TT_DSV41_ATTN_CHUNKS, true);
#endif
    dsv41_attn_passes(job, [&](uint32_t s, uint32_t first, uint32_t n, uint32_t) {
#if TT_DSV41_LOWLAT
        dsv41_attn_scores(work, job.q_addr, job.section_addr[s], job.section_tiles[s], first, n, slot++);
#else
        dsv41_attn_scores(job.q_addr, job.section_addr[s], job.section_tiles[s], first, n, slot++);
#endif
    });
    if (stashed) {
        wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1);
        unpack0_config(DataFormat::FP32, 64u, 1u, 0u, false, true);
        unpack0_destination(64u);
        matmul_unpack_rewind();
        dsv41_attn_passes(job, [&](uint32_t, uint32_t, uint32_t n, uint32_t unit) {
#if TT_DSV41_LOWLAT
            dsv41_attn_reload(job.stash_addr + unit * dsv41_attn_head_rows_bytes(heads), n, slot++, heads);
#else
            dsv41_attn_reload(job.stash_addr + unit * TT_DSV41_ATTN_HEAD_ROWS_BYTES, n, slot++);
#endif
        });
    }
    while (!mailbox_ready(MAILBOX_TRISC(2u))) {
    }
    (void)mailbox_pop(MAILBOX_TRISC(2u));
#if TT_DSV41_LOWLAT
    dsv41_attn_unpack_setup(DataFormat::BF16, tiles, false, heads);
    dsv41_attn_sums(work, job.p_addr, job.ones_addr, tiles, slot++);
#else
    dsv41_attn_unpack_setup(DataFormat::BF16, tiles, false);
    dsv41_attn_sums(job.p_addr, job.ones_addr, tiles, slot++);
#endif
    wait_tensix(WAIT_UNPACK0);
    constexpr uint32_t face = TT_MVMUL_TILE_DIM * TT_MVMUL_TILE_DIM;
    unpack0_config(DataFormat::BFP8, face, 1u, TT_DSV41_ATTN_BLOCK_CHUNKS, false, false);
    unpack0_destination(face);  // the X dimension of the contexts' UNPACRs
    cfg(57, face);              // unpack0: destination Z stride, a face of BFP8
    TTI_SETADC(1u, 1u, 1u, 0u); // the destination's Y
    for (uint32_t j = 0; j < TT_DSV41_ATTN_CHUNKS / TT_DSV41_ATTN_PV_CHUNKS; ++j) {
        dsv41_attn_values(job, tiles, j, slot++);
    }
    wait_tensix(WAIT_UNPACK0);
    unpack0_destination(TT_MVMUL_TILE_DIM);
    cfg(57, 0u);
    TTI_SETADCZW(1u, 0u, 0u, 0u, 0u, 4u); // Z1
}

// The scores at Dst `row` (from the math offset) into the running maximum of their quad's heads (LReg 5), loaded
// alternately to LRegs 3 and 4 so that a load need not wait for the swap before. The hardware stalls a cycle after
// each SFPSWAP (tt-isa-documentation, SFPSWAP.md).
template<uint32_t row> [[gnu::always_inline]] static inline void dsv41_attn_take_max() {
    if constexpr (row % 4u == 0u) {
        sfpu_dsv41_attn_load3<row>();
        TTI_SFPSWAP(0u, 3u, 5u, 9u);
    } else {
        sfpu_dsv41_attn_load4<row>();
        TTI_SFPSWAP(0u, 4u, 5u, 9u);
    }
}

#if TT_DSV41_LOWLAT
template<uint32_t heads, uint32_t tiles, uint32_t t = 0u>
[[gnu::always_inline]] static inline void dsv41_attn_tiles_max() {
    dsv41_attn_take_max<t * heads>();
    dsv41_attn_take_max<t * heads + 2u>();
#else
template<uint32_t tiles, uint32_t t = 0u> [[gnu::always_inline]] static inline void dsv41_attn_tiles_max() {
    dsv41_attn_take_max<t * TT_DSV41_HEADS>();
    dsv41_attn_take_max<t * TT_DSV41_HEADS + 2u>();
#endif
    if constexpr (t + 1u < tiles) {
#if TT_DSV41_LOWLAT
        dsv41_attn_tiles_max<heads, tiles, t + 1u>();
#else
        dsv41_attn_tiles_max<tiles, t + 1u>();
#endif
    }
}

// A pass's quad body (at the math offset): the quad's lane-wise maxima so far in the half (-inf for its first pass)
#if TT_DSV41_LOWLAT
// with those of its `tiles` tiles of `heads` heads, back to its rows from TT_DSV41_ATTN_MAX_ROW (both column parities,
// so that every column is written). Recorded for replay: returns its instruction count.
template<uint32_t heads, uint32_t tiles = 1u> static uint32_t dsv41_attn_record_max(uint32_t n, bool first) {
#else
// with those of its `tiles` tiles, back to its rows from TT_DSV41_ATTN_MAX_ROW (both column parities, so that every
// column is written). Recorded for replay: returns its instruction count.
template<uint32_t tiles = 1u> static uint32_t dsv41_attn_record_max(uint32_t n, bool first) {
#endif
    if (n != tiles) {
        if constexpr (tiles < TT_DSV41_ATTN_PASS_TILES) {
#if TT_DSV41_LOWLAT
            return dsv41_attn_record_max<heads, tiles + 1u>(n, first);
#else
            return dsv41_attn_record_max<tiles + 1u>(n, first);
#endif
        }
        return 0u;
    }
    constexpr uint32_t body = 1u + 4u * tiles + 2u;
    static_assert(body <= 32u);
    TTI_REPLAY(0u, body, 0u, 1u);
    if (first) {
        TTI_SFPLOADI(5u, 0u, 0xFF80u); // -inf
    } else {
        TTI_SFPLOAD(5u, 3u, 0u, TT_DSV41_ATTN_MAX_ROW);
    }
#if TT_DSV41_LOWLAT
    dsv41_attn_tiles_max<heads, tiles>();
#else
    dsv41_attn_tiles_max<tiles>();
#endif
    sfpu_dsv41_attn_max_store<TT_DSV41_ATTN_MAX_ROW>();
    return body;
}

static bool dsv41_attn_masked(const volatile TtDsv41AttnMask &mask) {
    return mask.lo_even != mask.hi_even;
}

// The masked keys of a pass's `tiles` tiles of `heads` heads in Dst from row `base` become -inf (scores) or zero (P):
// each masked tile's runs, then the fill body replayed at the math offset of each of its quads.
template<bool scores>
#if TT_DSV41_LOWLAT
static void dsv41_attn_fill(const volatile TtDsv41AttnMask *masks, uint32_t tiles, uint32_t base, uint32_t heads) {
#else
static void dsv41_attn_fill(const volatile TtDsv41AttnMask *masks, uint32_t tiles, uint32_t base) {
#endif
    constexpr uint32_t body =
        scores ? sfpu_dsv41_attn_fill_inf_body_instruction_count : sfpu_dsv41_attn_fill_zero_body_instruction_count;
    attn_lane_positions();
    TTI_REPLAY(0u, body, 0u, 1u);
    if constexpr (scores) {
        sfpu_dsv41_attn_fill_inf_body();
    } else {
        sfpu_dsv41_attn_fill_zero_body();
    }
    for (uint32_t t = 0; t < tiles; ++t) {
        if (!dsv41_attn_masked(masks[t])) {
            continue;
        }
        sfpu_dsv41_attn_runs(masks[t].lo_even, masks[t].hi_even, masks[t].lo_odd, masks[t].hi_odd);
#if TT_DSV41_LOWLAT
        for (uint32_t quad = 0; quad < heads; quad += 4u) {
            tensix_instruction(TT_OP_SETC16(1u, base + t * heads + quad)); // DEST_TARGET_REG_CFG_MATH_Offset
#else
        for (uint32_t quad = 0; quad < TT_DSV41_HEADS; quad += 4u) {
            tensix_instruction(TT_OP_SETC16(1u, base + t * TT_DSV41_HEADS + quad)); // DEST_TARGET_REG_CFG_MATH_Offset
#endif
            TTI_REPLAY(0u, body, 0u, 0u);
        }
    }
}

#if TT_DSV41_LOWLAT
// A pass's `tiles` tiles of `heads` heads in the Dst half from `base`: their masked keys' scores to -inf, then each
// quad's lane-wise maxima over them into the half's maxima, with its passes' before unless this is its first.
static void dsv41_attn_pass_max(const volatile TtDsv41AttnMask *masks, uint32_t tiles, uint32_t base, bool first,
                                uint32_t heads) {
#else
// A pass's `tiles` tiles in the Dst half from `base`: their masked keys' scores to -inf, then each quad's lane-wise
// maxima over them into the half's maxima, with its passes' before unless this is its first.
static void dsv41_attn_pass_max(const volatile TtDsv41AttnMask *masks, uint32_t tiles, uint32_t base, bool first) {
#endif
    attn_lane_positions();
#if TT_DSV41_LOWLAT
    dsv41_attn_fill<true>(masks, tiles, base, heads);
    const uint32_t body = heads == TT_DSV41_GROUP_HEADS ? dsv41_attn_record_max<TT_DSV41_GROUP_HEADS>(tiles, first)
                                                        : dsv41_attn_record_max<TT_DSV41_HEADS>(tiles, first);
    for (uint32_t quad = 0; quad < heads; quad += 4u) {
#else
    dsv41_attn_fill<true>(masks, tiles, base);
    const uint32_t body = dsv41_attn_record_max(tiles, first);
    for (uint32_t quad = 0; quad < TT_DSV41_HEADS; quad += 4u) {
#endif
        tensix_instruction(TT_OP_SETC16(1u, base + quad)); // DEST_TARGET_REG_CFG_MATH_Offset
        tensix_instruction(TT_OP_REPLAY(0u, body, 0u, 0u));
    }
}

#if TT_DSV41_LOWLAT
// The `heads` heads' maxima: each quad's lane-wise maxima (of both halves' if `both`) across its lanes, to every
// column of both halves' maxima rows.
static void dsv41_attn_head_max(bool both, uint32_t heads) {
#else
// The heads' maxima: each quad's lane-wise maxima (of both halves' if `both`) across its lanes, to every column of
// both halves' maxima rows.
static void dsv41_attn_head_max(bool both) {
#endif
    constexpr uint32_t across = (1u + 2u + 4u) + 3u * 2u;
    const uint32_t body = 1u + (both ? 2u : 0u) + across + 4u;
    tensix_instruction(TT_OP_REPLAY(0u, body, 0u, 1u));
    TTI_SFPLOAD(5u, 3u, 0u, TT_DSV41_ATTN_MAX_ROW);
    if (both) {
        dsv41_attn_take_max<TT_DSV41_ATTN_HALF_ROWS + TT_DSV41_ATTN_MAX_ROW>();
    }
    attn_row_max<5u>();
    sfpu_dsv41_attn_max_store<TT_DSV41_ATTN_MAX_ROW>();
    sfpu_dsv41_attn_max_store<TT_DSV41_ATTN_HALF_ROWS + TT_DSV41_ATTN_MAX_ROW>();
#if TT_DSV41_LOWLAT
    for (uint32_t quad = 0; quad < heads; quad += 4u) {
#else
    for (uint32_t quad = 0; quad < TT_DSV41_HEADS; quad += 4u) {
#endif
        tensix_instruction(TT_OP_SETC16(1u, quad)); // DEST_TARGET_REG_CFG_MATH_Offset
        tensix_instruction(TT_OP_REPLAY(0u, body, 0u, 0u));
    }
}

#if TT_DSV41_LOWLAT
// A pass's `tiles` tiles of `heads` heads' scores in the Dst half from `base` to P = 2^(score k - maximum k), each
// quad's -maximum k in LReg 6 and the exp body replayed at the math offset of each of its tiles; then the masked keys'
// P to zero.
static void dsv41_attn_exps(const volatile TtDsv41AttnMask *masks, uint32_t tiles, uint32_t base, uint32_t k,
                            uint32_t heads) {
#else
// A pass's `tiles` tiles of scores in the Dst half from `base` to P = 2^(score k - maximum k), each quad's -maximum k
// in LReg 6 and the exp body replayed at the math offset of each of its tiles; then the masked keys' P to zero.
static void dsv41_attn_exps(const volatile TtDsv41AttnMask *masks, uint32_t tiles, uint32_t base, uint32_t k) {
#endif
    constexpr uint32_t body = sfpu_dsv41_attn_exp_body_instruction_count;
    load_bits32_to_lreg<7u>(k);
    TTI_REPLAY(0u, body, 0u, 1u);
    sfpu_dsv41_attn_exp_body();
#if TT_DSV41_LOWLAT
    for (uint32_t quad = 0; quad < heads; quad += 4u) {
#else
    for (uint32_t quad = 0; quad < TT_DSV41_HEADS; quad += 4u) {
#endif
        tensix_instruction(TT_OP_SETC16(1u, base + quad)); // DEST_TARGET_REG_CFG_MATH_Offset
        sfpu_dsv41_attn_quad_scale<TT_DSV41_ATTN_MAX_ROW>();
        for (uint32_t t = 0; t < tiles; ++t) {
#if TT_DSV41_LOWLAT
            tensix_instruction(TT_OP_SETC16(1u, base + t * heads + quad));
#else
            tensix_instruction(TT_OP_SETC16(1u, base + t * TT_DSV41_HEADS + quad));
#endif
            TTI_REPLAY(0u, body, 0u, 0u);
        }
    }
#if TT_DSV41_LOWLAT
    dsv41_attn_fill<false>(masks, tiles, base, heads);
#else
    dsv41_attn_fill<false>(masks, tiles, base);
#endif
}

// TRISC2: `rows` Dst rows from `first` onto `addr` once the SFPU is done with them, behind the pack before.
static void dsv41_attn_pack(uint32_t first, uint32_t rows, uint32_t addr) {
    set_pack_output_base_pipelined(addr);
    TTI_STALLWAIT(STALL_PACK, WAIT_SFPU);
    pack_dst_quads(first, rows);
}

// TRISC2: `rows` Dst rows from `first`, the head groups' in turn, each group's onto its own run: at addr for a
// partial in the unit's order, group g's at addr + g * TT_DSV41_MERGE_IN_BYTES for one a group after another.
static void dsv41_attn_pack_heads(bool grouped, uint32_t first, uint32_t rows, uint32_t addr) {
    constexpr uint32_t groups = TT_DSV41_HEADS / TT_DSV41_GROUP_HEADS;
    if (!grouped) {
        dsv41_attn_pack(first, rows, addr);
        return;
    }
    for (uint32_t g = 0; g < groups; ++g) {
        dsv41_attn_pack(first + g * (rows / groups), rows / groups, addr + g * TT_DSV41_MERGE_IN_BYTES);
    }
}

// TRISC2's side of the ring: take the next slot, and give back the one before once its pack is out (after this
// slot's SFPU work is issued, so that it runs under that pack).
struct Dsv41AttnRing {
    bool held;

    void take() {
        TTI_SEMWAIT(STALL_SFPU | STALL_PACK | STALL_SYNC, attn_slots, SEM_WHILE_ZERO);
        TTI_SEMGET(attn_slots);
    }

    void give_back() {
        if (held) {
            TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
            TTI_SEMPOST(attn_empty);
        }
        held = true;
    }

    // The last slot given back and its pack out, the packer free for a change of configuration.
    void drain() {
        if (held) {
            TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
            TTI_SEMPOST(attn_empty);
        }
        held = false;
        wait_tensix(WAIT_PACK);
    }
};

// TRISC2's packs of FP32 rows (`fp32`) or of BF16 rows (P, O), FP32 in Dst either way.
static void dsv41_attn_pack_setup(bool fp32) {
    pack_config(true, fp32, false);
    pack_source_y_stride(fp32 ? 64u : 32u);
}

// TRISC2's part of a unit: each scores slot's maxima (and stash), the heads' maxima out, each P slot's exps, P out
// (BRISC told), each sums and values slot out. Its cycles of each phase added to `phases`.
static void dsv41_attn_unit(const volatile TtDsv41AttnJob &job, uint32_t *phases) {
    const volatile TtDsv41AttnMask *masks = (const volatile TtDsv41AttnMask *)job.masks_addr;
    const bool stashed = dsv41_attn_stashed(job);
#if TT_DSV41_LOWLAT
    const uint32_t heads = job.heads, head_rows = dsv41_attn_head_rows_bytes(heads),
                   p_tile = dsv41_attn_p_tile_bytes(heads), o_bytes = dsv41_attn_o_bytes(heads);
#endif
    Dsv41AttnRing ring{false};
    uint32_t slot = 0, last = wall_clock();
    const auto mark = [&](uint32_t phase) {
        const uint32_t now = wall_clock();
        phases[phase] += now - last;
        last = now;
    };
    dsv41_attn_pack_setup(true);
    dsv41_attn_passes(job, [&](uint32_t, uint32_t, uint32_t n, uint32_t unit) {
        const uint32_t base = dsv41_attn_half(slot);
        ring.take();
#if TT_DSV41_LOWLAT
        dsv41_attn_pass_max(masks + unit, n, base, slot < 2u, heads);
#else
        dsv41_attn_pass_max(masks + unit, n, base, slot < 2u);
#endif
        ring.give_back();
        if (stashed) {
#if TT_DSV41_LOWLAT
            dsv41_attn_pack(base, n * heads, job.stash_addr + unit * head_rows);
#else
            dsv41_attn_pack(base, n * TT_DSV41_HEADS, job.stash_addr + unit * TT_DSV41_ATTN_HEAD_ROWS_BYTES);
#endif
        }
        ++slot;
    });
    // Where a partial's O ends, its sums and then its maxima lie, and its O's slots' strides.
    const bool grouped = job.grouped;
#if TT_DSV41_LOWLAT
    const uint32_t stats = job.output_addr + (grouped ? TT_DSV41_MERGE_O_BYTES : o_bytes);
    const uint32_t stats_bytes = grouped ? TT_DSV41_MERGE_STATS_BYTES : head_rows;
#else
    const uint32_t stats = job.output_addr + (grouped ? TT_DSV41_MERGE_O_BYTES : TT_DSV41_ATTN_O_BYTES);
    const uint32_t stats_bytes = grouped ? TT_DSV41_MERGE_STATS_BYTES : TT_DSV41_ATTN_HEAD_ROWS_BYTES;
#endif
    const uint32_t slot_bytes =
#if TT_DSV41_LOWLAT
        TT_DSV41_ATTN_PV_CHUNKS * p_tile / (grouped ? TT_DSV41_HEADS / TT_DSV41_GROUP_HEADS : 1u);
    dsv41_attn_head_max(slot > 1u, heads);
    dsv41_attn_pack_heads(grouped, TT_DSV41_ATTN_MAX_ROW, heads, stats + stats_bytes);
#else
        TT_DSV41_ATTN_PV_CHUNKS * TT_DSV41_ATTN_P_TILE_BYTES / (grouped ? TT_DSV41_HEADS / TT_DSV41_GROUP_HEADS : 1u);
    dsv41_attn_head_max(slot > 1u);
    dsv41_attn_pack_heads(grouped, TT_DSV41_ATTN_MAX_ROW, TT_DSV41_HEADS, stats + stats_bytes);
#endif
    ring.drain();
    mark(TT_DSV41_ATTN_PHASE_SCORES);
    dsv41_attn_pack_setup(false);
    attn_constants(0x3F33F488u, 0x3E75A31Au, 0xC2C80000u);
    sfpu_constant<13u>(0x4B40007Fu);
    dsv41_attn_passes(job, [&](uint32_t, uint32_t, uint32_t n, uint32_t unit) {
        const uint32_t base = stashed ? dsv41_attn_half(slot) : 0u;
        if (stashed) {
            ring.take();
        }
#if TT_DSV41_LOWLAT
        dsv41_attn_exps(masks + unit, n, base, job.scale_bits, heads);
#else
        dsv41_attn_exps(masks + unit, n, base, job.scale_bits);
#endif
        if (stashed) {
            ring.give_back();
            ++slot;
        }
#if TT_DSV41_LOWLAT
        dsv41_attn_pack(base, n * heads, job.p_addr + unit * p_tile);
#else
        dsv41_attn_pack(base, n * TT_DSV41_HEADS, job.p_addr + unit * TT_DSV41_ATTN_P_TILE_BYTES);
#endif
    });
    attn_constants_restore();
    sfpu_constant<13u>(0x3FB8AA3Bu); // the firmware-wide log2(e)
    ring.drain();
    mailbox_push(MAILBOX_BRISC, 0u);
    mark(TT_DSV41_ATTN_PHASE_EXPS);
    dsv41_attn_pack_setup(true);
    ring.take();
    ring.give_back();
#if TT_DSV41_LOWLAT
    dsv41_attn_pack_heads(grouped, dsv41_attn_half(slot++), heads, stats);
#else
    dsv41_attn_pack_heads(grouped, dsv41_attn_half(slot++), TT_DSV41_HEADS, stats);
#endif
    wait_tensix(WAIT_PACK);
    dsv41_attn_pack_setup(false);
    for (uint32_t j = 0; j < TT_DSV41_ATTN_CHUNKS / TT_DSV41_ATTN_PV_CHUNKS; ++j) {
        ring.take();
        ring.give_back();
#if TT_DSV41_LOWLAT
        dsv41_attn_pack_heads(grouped, dsv41_attn_half(slot++), TT_DSV41_ATTN_PV_CHUNKS * heads,
#else
        dsv41_attn_pack_heads(grouped, dsv41_attn_half(slot++), TT_DSV41_ATTN_HALF_ROWS,
#endif
                              job.output_addr + j * slot_bytes);
    }
    ring.drain();
    mark(TT_DSV41_ATTN_PHASE_VALUES);
}

// TRISC2's attention bench (TtDsv41AttnJob from BRISC's mailbox): its part of each pass's unit, then its phases'
// cycles out and BRISC told.
extern "C" void dsv41_attn_trisc2_main() {
    const volatile TtDsv41AttnJob &job = *(const volatile TtDsv41AttnJob *)mailbox_pop(MAILBOX_BRISC);
    trisc_thread_init();
    trisc_disable_ttinsn_fusion();
    uint32_t phases[TT_DSV41_ATTN_PHASES] = {};
    for (uint32_t pass = 0; pass < job.passes; ++pass) {
        dsv41_attn_unit(job, phases);
    }
    TTI_SETC16(1u, 0u);
    volatile uint32_t *cycles = (volatile uint32_t *)job.cycles_addr;
    for (uint32_t i = 0; i < TT_DSV41_ATTN_PHASES; ++i) {
        cycles[1u + i] = phases[i];
    }
    mailbox_push(MAILBOX_BRISC, job.nonce);
    for (;;) {
    }
}

TT_TRISC_ENTRY(dsv41_attn_trisc2_start, dsv41_attn_trisc2_main);

static bool dsv41_attn_job_ok(const volatile TtDsv41AttnJob &job) {
#if TT_DSV41_LOWLAT
    if (job.passes == 0u || job.sections == 0u || job.sections > TT_DSV41_ATTN_SECTIONS ||
        (job.heads != TT_DSV41_HEADS && (job.heads != TT_DSV41_GROUP_HEADS || job.grouped))) {
#else
    if (job.passes == 0u || job.sections == 0u || job.sections > TT_DSV41_ATTN_SECTIONS) {
#endif
        return false;
    }
    for (uint32_t s = 0; s < job.sections; ++s) {
        if (job.section_tiles[s] == 0u || job.section_tiles[s] > TT_DSV41_ATTN_SECTION_TILES) {
            return false;
        }
    }
    return true;
}

// A unit job's passes with TRISC1's math server running: TRISC2 launched for them and halted after, the packer's
// configuration back.
static void dsv41_attn_run(const volatile TtDsv41AttnJob &job) {
    math_pack_config(DataFormat::BFP8, DataFormat::BFP8, DataFormat::FP32, true);
    TTI_SEMINIT(2u, 0u, attn_slots);
    TTI_SEMINIT(2u, 2u, attn_empty);
    trisc_launch(2u, dsv41_attn_trisc2_start);
    mailbox_push(MAILBOX_TRISC(2u), (uint32_t)&job);
    for (uint32_t pass = 0; pass < job.passes; ++pass) {
        dsv41_attn_unpacks(job);
    }
    while (!mailbox_ready(MAILBOX_TRISC(2u))) {
    }
    (void)mailbox_pop(MAILBOX_TRISC(2u));
    trisc_halt(2u);
    pack_config(true, true, false);
    pack_source_y_stride(0u);
}

static void dsv41_attn_bench(const volatile TtDsv41AttnJob &job) {
    if (!dsv41_attn_job_ok(job)) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    const uint32_t begin = wall_clock();
    trisc_start(1u, dsv41_math_start);
    dsv41_attn_run(job);
    trisc_stop(1u);
    cfg(120u, uint32_t(DataFormat::BF16));
    hc_dots_end();
    *(volatile uint32_t *)job.cycles_addr = wall_clock() - begin;
}

// A unit in the step: the attention core's unit over its keys at TT_DSV41_UNIT_KEYS_ADDR (the row's window if
#if TT_DSV41_LOWLAT
// `window`, then `selected` converted tiles in the conversion's sections), its tiles' masks at `masks` and q of
// `heads` heads at `q`, at the row's scale `scale_bits` on the member's math server and TRISC2, then the step's
// state back.
static void dsv41_unit(bool window, uint32_t selected, uint32_t q, uint32_t masks, uint32_t scale_bits,
                       uint32_t heads) {
    volatile uint32_t *ones = (volatile uint32_t *)dsv41_ul().ones;
#else
// `window`, then `selected` converted tiles in the conversion's sections), its tiles' masks at `masks` and q at `q`, at
// the row's scale `scale_bits` on the member's math server and TRISC2, then the step's state back.
static void dsv41_unit(bool window, uint32_t selected, uint32_t q, uint32_t masks, uint32_t scale_bits) {
    volatile uint32_t *ones = (volatile uint32_t *)TT_DSV41_UNIT_ONES_ADDR;
#endif
    for (uint32_t w = 0; w < TT_DSV41_ATTN_ONES_BYTES / 4u; ++w) {
        ones[w] = w < TT_MVMUL_TILE_DIM / 4u ? 0x7F7F7F7Fu : 0x40404040u;
    }
#if TT_DSV41_LOWLAT
    volatile TtDsv41AttnJob &job = *(volatile TtDsv41AttnJob *)dsv41_ul().job;
#else
    volatile TtDsv41AttnJob &job = *(volatile TtDsv41AttnJob *)TT_DSV41_UNIT_JOB_ADDR;
#endif
    job.passes = 1u;
    job.q_addr = q;
#if TT_DSV41_LOWLAT
    job.p_addr = dsv41_ul().p;
    job.output_addr = dsv41_ul().out;
    job.cycles_addr = dsv41_ul().cycles;
    uint32_t sections = 0, addr = dsv41_ul().keys;
#else
    job.p_addr = TT_DSV41_UNIT_P_ADDR;
    job.output_addr = TT_DSV41_UNIT_OUT_ADDR;
    job.cycles_addr = TT_DSV41_UNIT_CYCLES_ADDR;
    uint32_t sections = 0, addr = TT_DSV41_UNIT_KEYS_ADDR;
#endif
    if (window) {
        job.section_addr[sections] = addr;
        job.section_tiles[sections++] = TT_DSV41_WINDOW_TILES;
#if TT_DSV41_LOWLAT
        job.section_addr[sections] = dsv41_ul().append;
#else
        job.section_addr[sections] = TT_DSV41_UNIT_APPEND_ADDR;
#endif
        job.section_tiles[sections++] = TT_DSV41_APPEND_TILES;
        addr += TT_DSV41_WINDOW_BYTES;
    }
    for (uint32_t t = 0; t < selected; t += TT_DSV41_KV_SECTION_TILES) {
        const uint32_t tiles = selected - t < TT_DSV41_KV_SECTION_TILES ? selected - t : TT_DSV41_KV_SECTION_TILES;
        job.section_addr[sections] = addr;
        job.section_tiles[sections++] = tiles;
        addr += tiles * TT_DSV41_ATTN_TILE_BYTES;
    }
    job.sections = sections;
    job.masks_addr = masks;
    job.scale_bits = scale_bits;
#if TT_DSV41_LOWLAT
    job.ones_addr = dsv41_ul().ones;
    job.stash_addr = dsv41_ul().out;
#else
    job.ones_addr = TT_DSV41_UNIT_ONES_ADDR;
    job.stash_addr = TT_DSV41_UNIT_STASH_ADDR;
#endif
    job.grouped = 0u;
#if TT_DSV41_LOWLAT
    job.heads = heads;
    settle((uint32_t)&job.heads);
#else
    settle((uint32_t)&job.grouped);
#endif
    const uint32_t begin = wall_clock();
    dsv41_attn_run(job);
    repack_step_end();
    *(volatile uint32_t *)job.cycles_addr = wall_clock() - begin;
}

// The attention merger (TtDsv41MergeJob), merges p = 0, 1, ... in a pipeline: BRISC unpacks merge p + 1's
// stats and sinks and merge p's RoPE into Dst, then each partial's weights into SrcB and its O into SrcA; TRISC2 makes
// merge p's SrcB rows, merge p + 1's weights while TRISC1 folds merge p's partials into the accumulator, then merge p's
// inverse RoPE, which TRISC1 packs (dsv41_merge_math's semaphores). BRISC writes Dst once TRISC1 has folded the merge
// before: an UNPACR waiting for a SrcA bank takes unpacker 0's configuration as it runs, so the last O unpacks must be
// done before it is set up for Dst. Dst rows: the accumulator from 0 ([chunk][head][16]), partial u's sums at
// merge_sums_row(u), merge p's maxima (its t, then 2^(t - M)) at merge_max_row(p, u), sinks (then 1 / L) at
// merge_sink_row(p) and RoPE at merge_rope_row(p), alternating between two areas, a partial's SrcB rows at
// merge_planes_row(u).
constexpr uint32_t merge_stats_rows = TT_DSV41_MERGE_PARTIALS * TT_DSV41_GROUP_HEADS;
constexpr uint32_t merge_rope_rows = TT_DSV41_MERGE_ROPE_CHUNKS * 4u;
constexpr uint32_t merge_maxima_rows = TT_DSV41_MERGE_ROWS + merge_stats_rows;
constexpr uint32_t merge_sinks_rows = merge_maxima_rows + 2u * merge_stats_rows;
constexpr uint32_t merge_ropes_rows = merge_sinks_rows + 2u * TT_DSV41_GROUP_HEADS;
constexpr uint32_t merge_planes_rows = merge_ropes_rows + 2u * merge_rope_rows;
static_assert(merge_planes_rows + 2u * TT_DSV41_MERGE_WEIGHT_ROWS <= 512u && merge_banks * 64u == TT_DSV41_MERGE_ROWS,
              "Dst's FP32 rows; SrcA banks of 4 faces");

static constexpr uint32_t merge_sums_row(uint32_t u) {
    return TT_DSV41_MERGE_ROWS + TT_DSV41_GROUP_HEADS * u;
}

static constexpr uint32_t merge_max_row(uint32_t p, uint32_t u) {
    return merge_maxima_rows + p % 2u * merge_stats_rows + TT_DSV41_GROUP_HEADS * u;
}

static constexpr uint32_t merge_sink_row(uint32_t p) {
    return merge_sinks_rows + p % 2u * TT_DSV41_GROUP_HEADS;
}

static constexpr uint32_t merge_rope_row(uint32_t p) {
    return merge_ropes_rows + p % 2u * merge_rope_rows;
}

static constexpr uint32_t merge_planes_row(uint32_t u) {
    return merge_planes_rows + u % 2u * TT_DSV41_MERGE_WEIGHT_ROWS;
}

// BRISC, or the core of Tensix thread `adc` (unpack_bf16_to_srca_block): `rows` FP32 rows at `addr` into Dst from
// `row`.
template<uint32_t adc = 0u> static void merge_unpack(uint32_t addr, uint32_t rows, uint32_t row) {
    TTI_STALLWAIT(STALL_CFG, WAIT_UNPACK0);
    set_base_cfg_pipelined(L1Base::Unpack0, addr);
    unpack_f32_to_dst_blocks<adc>(0u, rows / 4u, row);
}

// BRISC: unpacker 0 a SrcA bank of 4 BF16 faces an UNPACR (W the bank), unpacker 1 a partial's weights (one BFP8 span
// of TT_DSV41_MERGE_WEIGHT_ROWS rows) into SrcB.
static void merge_sources_setup() {
    wait_tensix(WAIT_UNPACK0);
    unpack0_config(DataFormat::BF16, 16u, 16u, 4u, false, false);
    cfg(66, merge_banks); // unpack0: W dimension
    unpack0_destination(16u);
    TTI_SETADCXY(1u, 0u, 0u, 0u, 0u, 10u); // Y0 and the destination's Y1 back to 0 after the unpacks to Dst
    TTI_SETADCXX(1u, 4u * 256u - 1u, 0u);
    unpack1_descriptor(DataFormat::BFP8, TT_DSV41_MERGE_WEIGHT_ROWS * TT_MVMUL_TILE_DIM);
    cfg(113u, 1u);                         // unpack1: Y dimension
    cfg(120u, uint32_t(DataFormat::BFP8)); // unpack1: out format
    TTI_SETADCXX(2u, TT_DSV41_MERGE_WEIGHT_ROWS * TT_MVMUL_TILE_DIM - 1u, 0u);
}

// BRISC: unpacker 0 set up for FP32 rows into Dst.
static void merge_dst_setup() {
    wait_tensix(WAIT_UNPACK0);
    unpack0_config(DataFormat::FP32, 64u, 1u, 0u, false, true);
    unpack0_destination(64u);
    TTI_SETADCZW(3u, 0u, 0u, 0u, 0u, 15u);
}

// BRISC: merge p's stats and sinks into Dst once TRISC2 has made the merge before's weights, TRISC2 told.
static void merge_stats_unpacks(const volatile TtDsv41MergeJob &job, uint32_t p) {
    TTI_SEMWAIT(STALL_UNPACK | STALL_SYNC, merge_sums, SEM_WHILE_ZERO);
    TTI_SEMGET(merge_sums);
    for (uint32_t u = 0; u < job.partials; ++u) {
        const uint32_t stats = job.stats_addr[u] + p * job.in_stride;
        merge_unpack(stats, TT_DSV41_GROUP_HEADS, merge_sums_row(u));
        merge_unpack(stats + TT_DSV41_MERGE_STATS_BYTES, TT_DSV41_GROUP_HEADS, merge_max_row(p, u));
    }
    merge_unpack(job.sink_addr + p * job.sink_stride, TT_DSV41_GROUP_HEADS, merge_sink_row(p));
    TTI_STALLWAIT(STALL_SYNC, WAIT_UNPACK0);
    TTI_SEMPOST(merge_stats);
}

// BRISC's part of pass `pass`'s merge (the first pass's stats unpacked before): the next pass's stats and this one's
// RoPE into Dst; TRISC1 started; then each partial's weights, once TRISC2 has them in L1, and its O's banks; then the
// unpacker held until TRISC1 has folded them.
static void dsv41_merge_unpacks(const volatile TtDsv41MergeJob &job, uint32_t pass) {
    merge_dst_setup();
    if (pass + 1u < job.passes) {
        merge_stats_unpacks(job, pass + 1u);
    }
    merge_unpack(job.rope_addr, merge_rope_rows, merge_rope_row(pass));
    PHYS_WR32(PC_BUF(1u), DSV41_MATH_MERGE);
    PHYS_WR32(PC_BUF(1u), job.partials);
    PHYS_WR32(PC_BUF(1u), job.output_addr + pass * job.output_stride);
    merge_sources_setup();
    for (uint32_t u = 0; u < job.partials; ++u) {
        TTI_SEMWAIT(STALL_UNPACK | STALL_SYNC, merge_weights, SEM_WHILE_ZERO);
        TTI_SEMGET(merge_weights);
        matmul_next_b_section(job.weights_addr + u * TT_DSV41_MERGE_WEIGHTS_BYTES);
        TTI_UNPACR(1u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
        TTI_STALLWAIT(STALL_CFG, WAIT_UNPACK0);
        set_base_cfg_pipelined(L1Base::Unpack0, job.o_addr[u] + pass * job.in_stride);
        for (uint32_t b = 0; b < merge_banks; ++b) {
            tensix_instruction(TT_OP_SETADCZW(1u, 0u, 0u, b, 0u, 15u)); // W0 the bank
            TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
        }
    }
    TTI_SEMWAIT(STALL_UNPACK | STALL_SYNC, merge_sources, SEM_WHILE_ZERO);
    TTI_SEMGET(merge_sources);
}

// TRISC2: the next stats in.
static void merge_take() {
    TTI_SEMWAIT(STALL_SFPU | STALL_SYNC, merge_stats, SEM_WHILE_ZERO);
    TTI_SEMGET(merge_stats);
}

// TRISC2: merge p's weights (p % 2 == parity), a quad of heads at a time: the largest t (the sinks' and the partials'
// k m), each partial's 2^(t - M) over its maxima's rows, L, and 1 / L over the sinks' rows; BRISC told once the sums
// are read.
template<uint32_t parity> static void dsv41_merge_weights(const volatile TtDsv41MergeJob &job) {
    constexpr uint32_t sink = merge_sink_row(parity);
    merge_take();
    for (uint32_t quad = 0; quad < TT_DSV41_GROUP_HEADS; quad += 4u) {
        load_bits32_to_lreg<7u>(job.scale_bits);
        sfpu_dsv41_merge_sink_t(sink + quad);
        for (uint32_t u = 0; u < job.partials; ++u) {
            sfpu_dsv41_merge_t(merge_max_row(parity, u) + quad);
            // The kernel ends on its SFPMUL into LReg 3 and one store: a swap reads such a result two instructions
            // on.
            TTI_SFPNOP;
            TTI_SFPSWAP(0u, 3u, 5u, 9u);
        }
        sfpu_dsv41_merge_sink_weight(sink + quad);
        for (uint32_t u = 0; u < job.partials; ++u) {
            sfpu_dsv41_merge_weight(merge_max_row(parity, u) + quad, merge_sums_row(u) + quad);
        }
        sfpu_dsv41_merge_recip();
        if (quad == 0u) {
            sfpu_dsv41_merge_store_r<sink>();
        } else {
            sfpu_dsv41_merge_store_r<sink + 4u>();
        }
    }
    TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
    TTI_SEMPOST(merge_sums);
}

static void dsv41_merge_weights_of(const volatile TtDsv41MergeJob &job, uint32_t p) {
    p % 2u == 0u ? dsv41_merge_weights<0u>(job) : dsv41_merge_weights<1u>(job);
}

// TRISC2: BRISC told of the last weights packed.
static void merge_weights_out() {
    TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
    TTI_SEMPOST(merge_weights);
}

// TRISC2: partial u's SrcB rows into Dst at `planes`.
template<uint32_t parity, uint32_t planes> static void dsv41_merge_planes(uint32_t u) {
    sfpu_dsv41_merge_load_r<merge_sink_row(parity)>();
    sfpu_dsv41_merge_planes<planes>(merge_max_row(parity, u));
    sfpu_dsv41_merge_load_r<merge_sink_row(parity) + 4u>();
    sfpu_dsv41_merge_planes<planes + 4u>(merge_max_row(parity, u) + 4u);
}

// TRISC2: partial u's SrcB rows packed BFP8 to its weights scratch once BRISC is told of the partial before's (so that
// the SFPU makes a partial's rows while the packer packs the partial before's).
template<uint32_t planes> static void dsv41_merge_planes_pack(const volatile TtDsv41MergeJob &job, uint32_t u) {
    if (u > 0u) {
        merge_weights_out();
    }
    set_pack_output_base_pipelined(job.weights_addr + u * TT_DSV41_MERGE_WEIGHTS_BYTES);
    TTI_STALLWAIT(STALL_PACK, WAIT_SFPU);
    pack_dst_quads(planes, TT_DSV41_MERGE_WEIGHT_ROWS);
}

template<uint32_t rope, uint32_t c = 0u> [[gnu::always_inline]] static inline void dsv41_merge_rope() {
    constexpr uint32_t row = (TT_DSV41_ATTN_CHUNKS - TT_DSV41_MERGE_ROPE_CHUNKS + c) * TT_DSV41_GROUP_HEADS;
    sfpu_dsv41_merge_rope<row, rope + 4u * c>();
    sfpu_dsv41_merge_rope<row + 4u, rope + 4u * c>();
    if constexpr (c + 1u < TT_DSV41_MERGE_ROPE_CHUNKS) {
        dsv41_merge_rope<rope, c + 1u>();
    }
}

// TRISC2: the packer free once TRISC1 has packed the output before.
static void merge_packer_take() {
    TTI_SEMWAIT(STALL_SFPU | STALL_THCON | STALL_PACK | STALL_SYNC, merge_packed, SEM_WHILE_ZERO);
    TTI_SEMGET(merge_packed);
    wait_tensix(WAIT_PACK);
}

// TRISC2: the partials' SrcB rows, the first made while TRISC1 packs the output before.
template<uint32_t parity> static void dsv41_merge_planes_all(const volatile TtDsv41MergeJob &job) {
    dsv41_merge_planes<parity, merge_planes_row(0u)>(0u);
    merge_packer_take();
    pack_bfp8_config(TT_DSV41_MERGE_WEIGHT_ROWS * TT_MVMUL_TILE_DIM);
    dsv41_merge_planes_pack<merge_planes_row(0u)>(job, 0u);
    for (uint32_t u = 1; u < job.partials; ++u) {
        if (u % 2u == 0u) {
            dsv41_merge_planes<parity, merge_planes_row(0u)>(u);
            dsv41_merge_planes_pack<merge_planes_row(0u)>(job, u);
        } else {
            dsv41_merge_planes<parity, merge_planes_row(1u)>(u);
            dsv41_merge_planes_pack<merge_planes_row(1u)>(job, u);
        }
    }
    merge_weights_out();
}

// TRISC2's part of pass `pass`'s merge (its weights made before): each partial's SrcB rows, BRISC told of each once
// the next is made; the next pass's weights; once TRISC1 has folded this pass's partials,
// the inverse RoPE, TRISC1 told to pack the output. Its cycles of each phase (to where it is issued) added to `phases`.
static void dsv41_merge(const volatile TtDsv41MergeJob &job, uint32_t pass, uint32_t *phases) {
    uint32_t last = wall_clock();
    const auto mark = [&](uint32_t phase) {
        const uint32_t now = wall_clock();
        phases[phase] += now - last;
        last = now;
    };
    pass % 2u == 0u ? dsv41_merge_planes_all<0u>(job) : dsv41_merge_planes_all<1u>(job);
    mark(TT_DSV41_MERGE_PHASE_WEIGHTS);
    if (pass + 1u < job.passes) {
        dsv41_merge_weights_of(job, pass + 1u);
    }
    mark(TT_DSV41_MERGE_PHASE_STATS);
    TTI_SEMWAIT(STALL_SFPU | STALL_SYNC, merge_folded, SEM_WHILE_ZERO);
    TTI_SEMGET(merge_folded);
    wait_tensix(WAIT_SFPU);
    mark(TT_DSV41_MERGE_PHASE_FOLD);
    if (pass % 2u == 0u) {
        dsv41_merge_rope<merge_rope_row(0u)>();
    } else {
        dsv41_merge_rope<merge_rope_row(1u)>();
    }
    TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
    TTI_SEMPOST(merge_roped);
    mark(TT_DSV41_MERGE_PHASE_OUT);
}

// TRISC2's merger bench (TtDsv41MergeJob from BRISC's mailbox): each pass's merge, its phases' cycles out, BRISC told.
extern "C" void dsv41_merge_trisc2_main() {
    const volatile TtDsv41MergeJob &job = *(const volatile TtDsv41MergeJob *)mailbox_pop(MAILBOX_BRISC);
    trisc_thread_init();
    trisc_disable_ttinsn_fusion();
    attn_constants(0x3AAEC3FFu, 0x3C1D955Bu, 0xC2C80000u); // exp2_quintic's
    sfpu_constant<13u>(0x3D635847u);
    uint32_t phases[TT_DSV41_MERGE_PHASES] = {};
    for (uint32_t row = merge_planes_rows; row < merge_planes_rows + 2u * TT_DSV41_MERGE_WEIGHT_ROWS; row += 4u) {
        sfpu_dsv41_merge_zero(row);
    }
    dsv41_merge_weights_of(job, 0u);
    for (uint32_t pass = 0; pass < job.passes; ++pass) {
        dsv41_merge(job, pass, phases);
    }
    merge_packer_take();
    attn_constants_restore();
    sfpu_constant<13u>(0x3FB8AA3Bu); // the firmware-wide log2(e)
    volatile uint32_t *cycles = (volatile uint32_t *)job.cycles_addr;
    for (uint32_t i = 0; i < TT_DSV41_MERGE_PHASES; ++i) {
        cycles[1u + i] = phases[i];
    }
    mailbox_push(MAILBOX_BRISC, job.nonce);
    for (;;) {
    }
}

TT_TRISC_ENTRY(dsv41_merge_trisc2_start, dsv41_merge_trisc2_main);

// The main KV conversion (TtDsv41KvJob). A section's staged entries are one BFP4 tensor (Z the entry). A
// block is two fills of 16-bit Dst, its chunks 0-3 then 4-7 of every entry, an UNPACR an entry (entry e's chunk k at
// row 8 e + k, the fills' rows interleaved); TRISC2 packs them BFP8 in the unit's order ([chunk][tile][position]), a
// block one run, by strided PACRs, whose 4 read interfaces take rows 8 apart on 16-bit Dst: a chunk of 4 keys. BRISC
// unpacks a fill while TRISC2 packs the one before.
constexpr uint32_t kv_filled = 1u << 1, kv_free = 1u << 2; // The Tensix semaphores' masks.
constexpr uint32_t kv_fill_chunks = TT_DSV41_ATTN_BLOCK_CHUNKS / 2u;
constexpr uint32_t kv_fill_datums = kv_fill_chunks * TT_MVMUL_TILE_DIM;

// Each section of the job: f(entries, output, keys).
template<class F> static void kv_sections(const volatile TtDsv41KvJob &job, F f) {
    uint32_t entries = job.entries_addr, output = job.output_addr;
    for (uint32_t first = 0; first < job.tiles; first += TT_DSV41_KV_SECTION_TILES) {
        const uint32_t left = job.tiles - first;
        const uint32_t tiles = left < TT_DSV41_KV_SECTION_TILES ? left : TT_DSV41_KV_SECTION_TILES;
        f(entries, output, tiles * TT_MVMUL_TILE_DIM);
        entries += tiles * TT_MVMUL_TILE_DIM * TT_DSV41_KV_ENTRY_BYTES;
        output += tiles * TT_DSV41_ATTN_TILE_BYTES;
    }
}

// BRISC: fill `fill` (chunks 4 fill to 4 fill + 3 of every entry) once its rows are free.
static void kv_unpack_fill(uint32_t fill, uint32_t keys) {
    TTI_SEMWAIT(STALL_UNPACK | STALL_SYNC, kv_free, SEM_WHILE_ZERO);
    TTI_SEMGET(kv_free);
    tensix_instruction(TT_OP_SETADCXX(1u, (fill + 1u) * kv_fill_datums - 1u, fill * kv_fill_datums));
    TTI_SETADC(1u, 0u, 2u, 0u);
    TTI_SETADC(1u, 1u, 1u, 0u);
    tensix_instruction(TT_OP_SETADC(1u, 1u, 2u, fill % 2u)); // the odd fills 4 rows on
    for (uint32_t e = 0; e < keys; ++e) {
        TTI_UNPACR(0u, 0x41u, 0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 1u); // the next entry, 8 rows on
    }
    TTI_STALLWAIT(STALL_SYNC, WAIT_UNPACK0);
    TTI_SEMPOST(kv_filled);
}

// TRISC2: a fill's chunks, source Y a quad of keys and Z a chunk (pack AddrMod 1 the next quad, 2 the next chunk),
// its rows freed once packed; the block's run ends with its last.
static void kv_pack_fill(uint32_t fill, uint32_t keys) {
    TTI_SEMWAIT(STALL_PACK | STALL_SYNC, kv_filled, SEM_WHILE_ZERO);
    TTI_SEMGET(kv_filled);
    TTI_SETADC(4u, 0u, 1u, 0u);
    tensix_instruction(TT_OP_SETADC(4u, 0u, 2u, fill % 2u * kv_fill_chunks));
    for (uint32_t k = 0; k < kv_fill_chunks; ++k) {
        for (uint32_t q = 0; q + 1u < keys / 4u; ++q) {
            TTI_PACR(0u, 0u, 1u, 1u, 0u, 0u, 0xfu, 0u, 0u, 0u, 0u, 0u);
        }
        if (fill % 2u == 0u || k + 1u < kv_fill_chunks) {
            TTI_PACR(0u, 0u, 1u, 2u, 0u, 0u, 0xfu, 0u, 0u, 0u, 0u, 0u);
        } else {
            TTI_PACR(0u, 0u, 1u, 2u, 0u, 0u, 0xfu, 0u, 0u, 0u, 0u, 1u);
        }
    }
    TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
    TTI_SEMPOST(kv_free);
}

// TRISC2's conversion bench (TtDsv41KvJob from BRISC's mailbox): every block's packs, BRISC told.
extern "C" void dsv41_kv_trisc2_main() {
    const volatile TtDsv41KvJob &job = *(const volatile TtDsv41KvJob *)mailbox_pop(MAILBOX_BRISC);
    trisc_thread_init();
    TTI_SETC16(38u, 0x0001u); // pack AddrMod1: source Y += 1
    TTI_SETC16(39u, 0x1020u); // pack AddrMod2: clear source Y, Z += 1
    for (uint32_t pass = 0; pass < job.passes; ++pass) {
        kv_sections(job, [](uint32_t, uint32_t output, uint32_t keys) {
            wait_tensix(WAIT_PACK);
            cfg(68, keys * TT_DSV41_ATTN_BLOCK_CHUNKS / 16u << 16); // pack: a block's exponents
            for (uint32_t b = 0; b < TT_DSV41_ATTN_BLOCKS; ++b) {
                set_pack_output_base_pipelined(output +
                                               b * keys * TT_DSV41_ATTN_BLOCK_CHUNKS * (TT_MVMUL_TILE_DIM + 1u));
                kv_pack_fill(2u * b, keys);
                kv_pack_fill(2u * b + 1u, keys);
            }
        });
    }
    wait_tensix(WAIT_PACK);
    TTI_SETADCZW(4u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETC16(38u, 0x0004u);
    TTI_SETC16(39u, 0x0020u);
    mailbox_push(MAILBOX_BRISC, job.nonce);
    for (;;) {
    }
}

TT_TRISC_ENTRY(dsv41_kv_trisc2_start, dsv41_kv_trisc2_main);

// A conversion job's passes, its TRISC2 launched for them and halted after, the step's configuration back.
static void dsv41_kv_run(const volatile TtDsv41KvJob &job) {
    math_pack_config(DataFormat::BF16, DataFormat::BF16, DataFormat::BF16, false);
    unpack0_config(DataFormat::BFP4, TT_DSV41_HEAD_DIM, 1u, 1u, false, true);
    unpack0_destination(TT_DSV41_HEAD_DIM); // multi-context: the contexts' X dimension, not the descriptor's
    cfg(72, uint32_t(DataFormat::BFP4) | 1u << 4 | 1u << 11);      // unpack0: x2 (BFP4 into Dst needs x1 or x2), to Dst
    cfg(56, TT_DSV41_ATTN_BLOCK_CHUNKS * TT_MVMUL_TILE_DIM << 16); // unpack0: a destination Y an entry's 8 rows
    cfg(57, kv_fill_datums);                                       // unpack0: a destination Z 4 rows
    TTI_SETADCZW(1u, 0u, 0u, 0u, 0u, 15u);
    pack_bfp8_config(TT_MVMUL_TILE_DIM);
    cfg(18, 0u);                    // the packer reads Dst as 16-bit
    cfg(70, 0x00000561u | 1u << 3); // the unpackers' throttle modes as set, not BH's default (x4 for BFP4)
    pack_source_y_stride(4u * TT_DSV41_ATTN_BLOCK_CHUNKS * TT_MVMUL_TILE_DIM * 2u);
    cfg(13, TT_MVMUL_TILE_DIM * 2u); // pack source Z stride: a row
    TTI_SEMINIT(2u, 0u, kv_filled);
    TTI_SEMINIT(2u, 2u, kv_free);
    trisc_launch(2u, dsv41_kv_trisc2_start);
    mailbox_push(MAILBOX_TRISC(2u), (uint32_t)&job);
    for (uint32_t pass = 0; pass < job.passes; ++pass) {
        kv_sections(job, [](uint32_t entries, uint32_t, uint32_t keys) {
            TTI_STALLWAIT(STALL_CFG, WAIT_UNPACK0);
            set_base_cfg_pipelined(L1Base::Unpack0, entries);
            set_dma_reg((keys << 16) | 1u, 3u);
            tensix_instruction(TT_OP_WRCFG(3u, 0, 65u)); // unpack0: Z the entry
            for (uint32_t fill = 0; fill < 2u * TT_DSV41_ATTN_BLOCKS; ++fill) {
                kv_unpack_fill(fill, keys);
            }
        });
    }
    while (!mailbox_ready(MAILBOX_TRISC(2u))) {
    }
    (void)mailbox_pop(MAILBOX_TRISC(2u));
    trisc_halt(2u);
    pack_source_y_stride(0u);
    cfg(13, 0u);
    cfg(56, 0x00100000u);
    cfg(57, 0u);
    TTI_SETADCZW(1u, 0u, 0u, 0u, 0u, 15u);
    math_pack_config(DataFormat::BFP8, DataFormat::BFP8, DataFormat::FP32, true);
    pack_config(true, true, false);
}

static void dsv41_kv_bench(const volatile TtDsv41KvJob &job) {
    const auto aligned = [](uint32_t addr) { return addr % 16u == 0u; };
    if (job.passes == 0u || job.tiles == 0u || !aligned(job.entries_addr) || !aligned(job.output_addr)) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    const uint32_t begin = wall_clock();
    dsv41_kv_run(job);
    *(volatile uint32_t *)job.cycles_addr = wall_clock() - begin;
}

// A gather section's keys whose exponents come through the scratch: the scratch's 64 B and the slot to copy 32 B of
// it to.
struct GatherFix {
    uint32_t n;
    uint32_t from[TT_DSV41_GATHER_KEYS / 2u];
    uint32_t to[TT_DSV41_GATHER_KEYS / 2u];
};

// The gather's reads: exponents on NoC 0's read command buffer, datums on NoC 1's write buffer (a member's NCRISC
// holds the read buffer and command buffer 3 there, and BRISC's writes set every field), each read writing only its
// addresses (and an exponent read its length) once the buffer took the last one.
#define GATHER_EXPS_NOC NOC0_BASE
#define GATHER_EXPS_BUF NOC_READ_BUF
#define GATHER_DATUMS_NOC NOC1_BASE
#define GATHER_DATUMS_BUF NOC_WRITE_BUF

static void gather_setup() {
    noc_wait_accepted(GATHER_DATUMS_NOC, GATHER_DATUMS_BUF);
    ::noc_wr(GATHER_DATUMS_NOC, GATHER_DATUMS_BUF, NOC_TARG_ADDR_MID, 0u);
    ::noc_wr(GATHER_DATUMS_NOC, GATHER_DATUMS_BUF, NOC_RET_ADDR_MID, 0u);
    ::noc_wr(GATHER_DATUMS_NOC, GATHER_DATUMS_BUF, NOC_RET_ADDR_HI, noc_local_coord(GATHER_DATUMS_NOC));
    ::noc_wr(GATHER_DATUMS_NOC, GATHER_DATUMS_BUF, NOC_CTRL, NOC_CMD_RD);
    ::noc_wr(GATHER_DATUMS_NOC, GATHER_DATUMS_BUF, NOC_AT_LEN_BE, TT_DSV41_KV_ENTRY_BYTES - TT_DSV41_ATTN_CHUNKS);
}

static void gather_tag(uint32_t id) {
    noc_wait_accepted(GATHER_EXPS_NOC, GATHER_EXPS_BUF);
    noc_wait_accepted(GATHER_DATUMS_NOC, GATHER_DATUMS_BUF);
    ::noc_wr(GATHER_EXPS_NOC, GATHER_EXPS_BUF, NOC_PACKET_TAG, id << 10);
    ::noc_wr(GATHER_DATUMS_NOC, GATHER_DATUMS_BUF, NOC_PACKET_TAG, id << 10);
}

// Section `id`'s reads landed on both NoCs.
static void gather_wait(uint32_t id) {
    noc_wait_accepted(GATHER_EXPS_NOC, GATHER_EXPS_BUF);
    noc_wait_accepted(GATHER_DATUMS_NOC, GATHER_DATUMS_BUF);
    while (!noc_idle(GATHER_EXPS_NOC, id) || !noc_idle(GATHER_DATUMS_NOC, id)) {
    }
}

// The buffer took its last command.
[[gnu::always_inline]] static inline void gather_issue(uint32_t noc, uint32_t buf, uint32_t coord, uint32_t src,
                                                       uint32_t dst) {
    ::noc_wr(noc, buf, NOC_TARG_ADDR_LO, src);
    ::noc_wr(noc, buf, NOC_TARG_ADDR_HI, coord);
    ::noc_wr(noc, buf, NOC_RET_ADDR_LO, dst);
    ::noc_wr(noc, buf, NOC_CMD_CTRL, 1u);
}

[[gnu::always_inline]] static inline void gather_exps(uint32_t coord, uint32_t src, uint32_t dst, uint32_t bytes) {
    noc_wait_accepted(GATHER_EXPS_NOC, GATHER_EXPS_BUF);
    ::noc_wr(GATHER_EXPS_NOC, GATHER_EXPS_BUF, NOC_AT_LEN_BE, bytes);
    gather_issue(GATHER_EXPS_NOC, GATHER_EXPS_BUF, coord, src, dst);
}

// A gather section's entries to its staging (TtDsv41GatherJob) by NoC reads on transaction ID `id`: each key to the
// next slot below `count` of its exponents' parity mod 64 (else of the other, its exponents' 64 B to `scratch`, noted
// in `fix`).
static void gather_section(const uint32_t (&coords)[8], const volatile TtDsv41GatherSection &section, uint32_t id,
                           uint32_t scratch, GatherFix &fix) {
    constexpr uint32_t exps = TT_DSV41_ATTN_CHUNKS, datums = TT_DSV41_KV_ENTRY_BYTES - exps;
    const uint32_t *positions = (const uint32_t *)section.positions_addr;
    const uint32_t *table = (const uint32_t *)section.table_addr;
    const uint32_t keys = section.keys, count = section.count, staged = section.staged_addr;
    uint32_t next[2] = {0u, 1u};
    fix.n = 0;
    gather_tag(id);
    for (uint32_t k = 0; k < count; ++k) {
        const uint32_t entry = positions[k], e = entry % TT_DSV41_KV_CHUNK_ENTRIES;
        const TtDsv41DramChunk at = dsv41_kv_chunk(table[entry / TT_DSV41_KV_PAGE_ENTRIES], entry);
        const uint32_t coord = coords[at.channel], chunk = at.addr;
        const uint32_t parity = e % 2u, own = next[parity] < count;
        const uint32_t slot = own ? next[parity] : next[1u - parity];
        next[own ? parity : 1u - parity] += 2u;
        const uint32_t exp_addr = chunk + e * exps;
        if (own) {
            gather_exps(coord, exp_addr, staged + slot * exps, exps);
        } else {
            gather_exps(coord, exp_addr & ~63u, scratch + 64u * fix.n, 64u);
            fix.from[fix.n] = scratch + 64u * fix.n + exp_addr % 64u;
            fix.to[fix.n++] = staged + slot * exps;
        }
        noc_wait_accepted(GATHER_DATUMS_NOC, GATHER_DATUMS_BUF);
        gather_issue(GATHER_DATUMS_NOC, GATHER_DATUMS_BUF, coord, chunk + TT_DSV41_KV_CHUNK_ENTRIES * exps + e * datums,
                     staged + keys * exps + slot * datums);
    }
}

// The section's scratch exponents to their slots, once its reads are in.
static void gather_fix(const GatherFix &fix) {
    FENCE(); // The reads landed behind the data cache.
    for (uint32_t i = 0; i < fix.n; ++i) {
        for (uint32_t w = 0; w < TT_DSV41_ATTN_CHUNKS / 4u; ++w) {
            PHYS_WR32(fix.to[i] + 4u * w, PHYS_RD32(fix.from[i] + 4u * w));
        }
    }
    FENCE(); // The copies out before the section is handed on.
}

// A unit's selected keys in the step: its `count` selections at `positions` (in its row's pages, the entry
// at TT_DSV41_UNIT_ROW_ADDR) gathered to the staging in the conversion's sections, each section's slots past its count
// zeroed, then converted to `tiles` tiles at `keys`; the gather's and the conversion's cycles after the unit's.
static void dsv41_unit_selected(uint32_t positions, uint32_t count, uint32_t tiles, uint32_t keys) {
    constexpr uint32_t exps = TT_DSV41_ATTN_CHUNKS, datums = TT_DSV41_KV_ENTRY_BYTES - exps;
#if TT_DSV41_LOWLAT
    const volatile TtDsv41RowEntry &e = *(const volatile TtDsv41RowEntry *)dsv41_ul().row;
#else
    const volatile TtDsv41RowEntry &e = *(const volatile TtDsv41RowEntry *)TT_DSV41_UNIT_ROW_ADDR;
#endif
    uint32_t coords[8];
    for (uint32_t c = 0; c < 8u; ++c) {
        coords[c] = e.kv_coord[c];
    }
    const uint32_t begin = wall_clock();
    gather_setup();
#if TT_DSV41_LOWLAT
    GatherFix fix[TT_DSV41_UNIT_GATHER_SECTIONS];
    uint32_t staged = dsv41_ul().out, sections = 0, reads = 0;
#else
    GatherFix fix[2];
    uint32_t staged = TT_DSV41_UNIT_STAGED_ADDR, sections = 0;
#endif
    for (uint32_t t = 0; t < tiles; t += TT_DSV41_KV_SECTION_TILES, ++sections) {
        const uint32_t n = (tiles - t < TT_DSV41_KV_SECTION_TILES ? tiles - t : TT_DSV41_KV_SECTION_TILES) * 16u;
        const uint32_t k = t * 16u, valid = count - k < n ? count - k : n;
        for (uint32_t slot = valid; slot < n; ++slot) {
            for (uint32_t w = 0; w < exps / 4u; ++w) {
                PHYS_WR32(staged + slot * exps + 4u * w, 0u);
            }
            for (uint32_t w = 0; w < datums / 4u; ++w) {
                PHYS_WR32(staged + n * exps + slot * datums + 4u * w, 0u);
            }
        }
#if TT_DSV41_LOWLAT
        // By heads a unit's sections hold 256 keys, a read more than the ID's count: those issued land first.
        if (reads + valid > TT_DSV41_GATHER_ID_READS) {
            gather_wait(DSV41_SHARED_POLL_ID);
            reads = 0;
        }
        reads += valid;
        const TtDsv41GatherSection section{positions + 4u * k,
                                           dsv41_ul().row + uint32_t(__builtin_offsetof(TtDsv41RowEntry, table)), n,
                                           staged, valid};
#else
        const TtDsv41GatherSection section{
            positions + 4u * k, TT_DSV41_UNIT_ROW_ADDR + uint32_t(__builtin_offsetof(TtDsv41RowEntry, table)), n,
            staged, valid};
#endif
        gather_section(coords, section, DSV41_SHARED_POLL_ID,
#if TT_DSV41_LOWLAT
                       dsv41_ul().p + sections * TT_DSV41_GATHER_SCRATCH_BYTES / 2u, fix[sections]);
#else
                       TT_DSV41_UNIT_SCRATCH_ADDR + sections * TT_DSV41_GATHER_SCRATCH_BYTES / 2u, fix[sections]);
#endif
        staged += n * TT_DSV41_KV_ENTRY_BYTES;
    }
    gather_wait(DSV41_SHARED_POLL_ID);
    for (uint32_t s = 0; s < sections; ++s) {
        gather_fix(fix[s]);
    }
    const uint32_t gathered = wall_clock();
#if TT_DSV41_LOWLAT
    volatile TtDsv41KvJob &job = *(volatile TtDsv41KvJob *)dsv41_ul().job;
#else
    volatile TtDsv41KvJob &job = *(volatile TtDsv41KvJob *)TT_DSV41_UNIT_JOB_ADDR;
#endif
    job.passes = 1u;
    job.tiles = tiles;
#if TT_DSV41_LOWLAT
    job.entries_addr = dsv41_ul().out;
#else
    job.entries_addr = TT_DSV41_UNIT_STAGED_ADDR;
#endif
    job.output_addr = keys;
    settle((uint32_t)&job.output_addr);
    dsv41_kv_run(job);
#if TT_DSV41_LOWLAT
    PHYS_WR32(dsv41_ul().gather_cycles, gathered - begin);
    PHYS_WR32(dsv41_ul().gather_cycles + 4u, wall_clock() - gathered);
#else
    PHYS_WR32(TT_DSV41_UNIT_GATHER_CYCLES_ADDR, gathered - begin);
    PHYS_WR32(TT_DSV41_UNIT_GATHER_CYCLES_ADDR + 4u, wall_clock() - gathered);
#endif
}

static void dsv41_gather_bench(const volatile TtDsv41GatherJob &job) {
    FENCE(); // The host's sections, positions and tables, behind the data cache.
    const volatile TtDsv41GatherSection *sections = (const volatile TtDsv41GatherSection *)job.sections_addr;
    for (uint32_t s = 0; s < job.sections; ++s) {
        const uint32_t keys = sections[s].keys, count = sections[s].count;
        if (keys == 0u || keys % 2u || keys > TT_DSV41_GATHER_KEYS || count % 2u || count > keys ||
            sections[s].staged_addr % 64u) {
            ep32_fail(TT_EP32_ERROR_JOB);
            return;
        }
    }
    if (job.passes == 0u || job.scratch_addr % 64u) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    const uint32_t begin = wall_clock();
    uint32_t coords[8];
    for (uint32_t c = 0; c < 8u; ++c) {
        coords[c] = job.coord[c];
    }
    gather_setup();
    GatherFix fix[2];
    for (uint32_t pass = 0; pass < job.passes; ++pass) {
        for (uint32_t s = 0; s < job.sections; ++s) {
            const uint32_t id = s % 2u; // two sections in flight, each within an ID's count
            gather_wait(id);
            if (s >= 2u) {
                gather_fix(fix[id]);
            }
            gather_section(coords, sections[s], id, job.scratch_addr + id * TT_DSV41_GATHER_SCRATCH_BYTES / 2u,
                           fix[id]);
        }
        for (uint32_t s = job.sections < 2u ? 0u : job.sections - 2u; s < job.sections; ++s) {
            gather_wait(s % 2u);
            gather_fix(fix[s % 2u]);
        }
    }
    *(volatile uint32_t *)(job.flags_addr + 16u * job.group) = job.sections;
    *(volatile uint32_t *)job.cycles_addr = wall_clock() - begin;
}

// The owner's q reorder (TtDsv41QJob). The pieces are one BFP8 tensor, Z the piece and Y the chunk (a
// Y or Z of 256 put the datums at the wrong offset, measured), X a chunk's 8 heads. A fill is 8 chunks of
// every piece, an UNPACR a (piece, chunk) to 8 Dst rows at 64 chunk + 8 piece of the fill's half (16-bit Dst). TRISC2
// packs a fill's rows in order, 4 a PACR, the 4 fills one BFP8 run (the unit's q); BRISC unpacks a fill while TRISC2
// packs the one before, on the conversion's semaphores.
constexpr uint32_t q_fills = 4u, q_fill_chunks = TT_DSV41_ATTN_CHUNKS / q_fills;
constexpr uint32_t q_fill_rows = q_fill_chunks * TT_DSV41_HEADS;

static void q_unpack_fill(uint32_t fill) {
    TTI_SEMWAIT(STALL_UNPACK | STALL_SYNC, kv_free, SEM_WHILE_ZERO);
    TTI_SEMGET(kv_free);
    for (uint32_t p = 0; p < TT_DSV41_BLOCK_CHIPS; ++p) {
        tensix_instruction(TT_OP_SETADC(1u, 0u, 2u, p));
        tensix_instruction(TT_OP_SETADC(1u, 0u, 1u, fill * q_fill_chunks));
        tensix_instruction(TT_OP_SETADC(1u, 1u, 1u, fill % 2u * q_fill_chunks));
        tensix_instruction(TT_OP_SETADC(1u, 1u, 2u, p));
        for (uint32_t c = 0; c < q_fill_chunks; ++c) {
            TTI_UNPACR(0u, 0x44u, 0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 1u); // the next chunk, 64 rows on
        }
    }
    TTI_STALLWAIT(STALL_SYNC, WAIT_UNPACK0);
    TTI_SEMPOST(kv_filled);
}

static void q_pack_fill(uint32_t fill) {
    TTI_SEMWAIT(STALL_PACK | STALL_SYNC, kv_filled, SEM_WHILE_ZERO);
    TTI_SEMGET(kv_filled);
    tensix_instruction(TT_OP_SETADC(4u, 0u, 1u, fill % 2u * q_fill_rows / 4u));
    for (uint32_t r = 0; r + 4u < q_fill_rows; r += 4u) {
        TTI_PACR(0u, 0u, 0u, 1u, 0u, 0u, 0xfu, 0u, 0u, 0u, 0u, 0u);
    }
    if (fill + 1u < q_fills) {
        TTI_PACR(0u, 0u, 0u, 1u, 0u, 0u, 0xfu, 0u, 0u, 0u, 0u, 0u);
    } else {
        TTI_PACR(0u, 0u, 0u, 1u, 0u, 0u, 0xfu, 0u, 0u, 0u, 0u, 1u);
    }
    TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
    TTI_SEMPOST(kv_free);
}

// The owner's q reorder in the step: the leaf's fills unpacked and packed in turn on BRISC alone, from
// a row's pieces at `pieces` to its q at `q`, then the step's state back (repack_step_end).
static void dsv41_q_reorder(uint32_t pieces, uint32_t q) {
    math_pack_config(DataFormat::BF16, DataFormat::BF16, DataFormat::BF16, false);
    unpack0_config(DataFormat::BFP8, TT_DSV41_Q_PIECE_HEADS * TT_MVMUL_TILE_DIM, TT_DSV41_ATTN_CHUNKS,
                   TT_DSV41_BLOCK_CHIPS, false, true);
    unpack0_destination(TT_DSV41_Q_PIECE_HEADS * TT_MVMUL_TILE_DIM);
    cfg(56, TT_DSV41_HEADS * TT_MVMUL_TILE_DIM << 16);
    cfg(57, TT_DSV41_Q_PIECE_HEADS * TT_MVMUL_TILE_DIM);
    TTI_SETADCXX(1u, TT_DSV41_Q_PIECE_HEADS * TT_MVMUL_TILE_DIM - 1u, 0u);
    TTI_SETADCZW(1u, 0u, 0u, 0u, 0u, 15u);
    pack_bfp8_config(TT_DSV41_ATTN_CHUNKS * TT_DSV41_HEADS * TT_MVMUL_TILE_DIM);
    cfg(18, 0u);
    pack_source_y_stride(4u * TT_MVMUL_TILE_DIM * 2u);
    TTI_SETC16(38u, 0x0001u);
    TTI_STALLWAIT(STALL_CFG, WAIT_UNPACK0);
    set_base_cfg_pipelined(L1Base::Unpack0, pieces);
    set_pack_output_base_pipelined(q);
    for (uint32_t fill = 0; fill < q_fills; ++fill) {
        for (uint32_t p = 0; p < TT_DSV41_BLOCK_CHIPS; ++p) {
            tensix_instruction(TT_OP_SETADC(1u, 0u, 2u, p));
            tensix_instruction(TT_OP_SETADC(1u, 0u, 1u, fill * q_fill_chunks));
            tensix_instruction(TT_OP_SETADC(1u, 1u, 1u, fill % 2u * q_fill_chunks));
            tensix_instruction(TT_OP_SETADC(1u, 1u, 2u, p));
            for (uint32_t c = 0; c < q_fill_chunks; ++c) {
                TTI_UNPACR(0u, 0x44u, 0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 1u);
            }
        }
        TTI_STALLWAIT(STALL_PACK, WAIT_UNPACK0);
        tensix_instruction(TT_OP_SETADC(4u, 0u, 1u, fill % 2u * q_fill_rows / 4u));
        for (uint32_t r = 0; r + 4u < q_fill_rows; r += 4u) {
            TTI_PACR(0u, 0u, 0u, 1u, 0u, 0u, 0xfu, 0u, 0u, 0u, 0u, 0u);
        }
        if (fill + 1u < q_fills) {
            TTI_PACR(0u, 0u, 0u, 1u, 0u, 0u, 0xfu, 0u, 0u, 0u, 0u, 0u);
        } else {
            TTI_PACR(0u, 0u, 0u, 1u, 0u, 0u, 0xfu, 0u, 0u, 0u, 0u, 1u);
        }
        wait_tensix(WAIT_PACK);
    }
    pack_source_y_stride(0u);
    cfg(56, 0x00100000u);
    cfg(57, 0u);
    TTI_SETADCZW(1u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCXY(1u, 0u, 0u, 0u, 0u, 15u);
    math_pack_config(DataFormat::BFP8, DataFormat::BFP8, DataFormat::FP32, true);
    pack_config(true, true, false);
    repack_step_end();
}

extern "C" void dsv41_q_trisc2_main() {
    const volatile TtDsv41QJob &job = *(const volatile TtDsv41QJob *)mailbox_pop(MAILBOX_BRISC);
    trisc_thread_init();
    TTI_SETC16(38u, 0x0001u); // pack AddrMod1: source Y += 1 (4 rows)
    for (uint32_t pass = 0; pass < job.passes; ++pass) {
        set_pack_output_base_pipelined(job.q_addr);
        for (uint32_t fill = 0; fill < q_fills; ++fill) {
            q_pack_fill(fill);
        }
    }
    wait_tensix(WAIT_PACK);
    TTI_SETC16(38u, 0x0004u);
    mailbox_push(MAILBOX_BRISC, job.nonce);
    for (;;) {
    }
}

TT_TRISC_ENTRY(dsv41_q_trisc2_start, dsv41_q_trisc2_main);

static void dsv41_q_bench(const volatile TtDsv41QJob &job) {
    if (job.passes == 0u || job.pieces_addr % 16u || job.q_addr % 16u) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    const uint32_t begin = wall_clock();
    math_pack_config(DataFormat::BF16, DataFormat::BF16, DataFormat::BF16, false);
    unpack0_config(DataFormat::BFP8, TT_DSV41_Q_PIECE_HEADS * TT_MVMUL_TILE_DIM, TT_DSV41_ATTN_CHUNKS,
                   TT_DSV41_BLOCK_CHIPS, false, true);
    unpack0_destination(TT_DSV41_Q_PIECE_HEADS * TT_MVMUL_TILE_DIM);
    cfg(56, TT_DSV41_HEADS * TT_MVMUL_TILE_DIM << 16);   // unpack0: a destination Y a chunk's 64 rows
    cfg(57, TT_DSV41_Q_PIECE_HEADS * TT_MVMUL_TILE_DIM); // unpack0: a destination Z a piece's 8 rows
    TTI_SETADCXX(1u, TT_DSV41_Q_PIECE_HEADS * TT_MVMUL_TILE_DIM - 1u, 0u);
    TTI_SETADCZW(1u, 0u, 0u, 0u, 0u, 15u);
    pack_bfp8_config(TT_DSV41_ATTN_CHUNKS * TT_DSV41_HEADS * TT_MVMUL_TILE_DIM);
    cfg(18, 0u); // the packer reads Dst as 16-bit
    pack_source_y_stride(4u * TT_MVMUL_TILE_DIM * 2u);
    TTI_SEMINIT(2u, 0u, kv_filled);
    TTI_SEMINIT(2u, 2u, kv_free);
    trisc_launch(2u, dsv41_q_trisc2_start);
    mailbox_push(MAILBOX_TRISC(2u), (uint32_t)&job);
    for (uint32_t pass = 0; pass < job.passes; ++pass) {
        TTI_STALLWAIT(STALL_CFG, WAIT_UNPACK0);
        set_base_cfg_pipelined(L1Base::Unpack0, job.pieces_addr);
        for (uint32_t fill = 0; fill < q_fills; ++fill) {
            q_unpack_fill(fill);
        }
    }
    while (!mailbox_ready(MAILBOX_TRISC(2u))) {
    }
    (void)mailbox_pop(MAILBOX_TRISC(2u));
    trisc_halt(2u);
    pack_source_y_stride(0u);
    cfg(56, 0x00100000u);
    cfg(57, 0u);
    TTI_SETADCZW(1u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCXY(1u, 0u, 0u, 0u, 0u, 15u);
    math_pack_config(DataFormat::BFP8, DataFormat::BFP8, DataFormat::FP32, true);
    pack_config(true, true, false);
    *(volatile uint32_t *)job.cycles_addr = wall_clock() - begin;
}

// The bench's row through the semaphores: BRISC's unpack, TRISC2's pack.
static void q_repack_unpack(uint32_t row, uint32_t in_group) {
    TTI_SEMWAIT(STALL_UNPACK | STALL_SYNC, kv_free, SEM_WHILE_ZERO);
    TTI_SEMGET(kv_free);
    q_repack_unpack_row(row, in_group);
    TTI_STALLWAIT(STALL_SYNC, WAIT_UNPACK0);
    TTI_SEMPOST(kv_filled);
}

static void q_repack_pack(uint32_t row, uint32_t piece) {
    TTI_SEMWAIT(STALL_PACK | STALL_SYNC, kv_filled, SEM_WHILE_ZERO);
    TTI_SEMGET(kv_filled);
    q_repack_pack_row(row, piece);
    TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
    TTI_SEMPOST(kv_free);
}

extern "C" void dsv41_q_repack_trisc2_main() {
    const volatile TtDsv41QRepackJob &job = *(const volatile TtDsv41QRepackJob *)mailbox_pop(MAILBOX_BRISC);
    trisc_thread_init();
    q_repack_addrmods();
    for (uint32_t pass = 0; pass < job.passes; ++pass) {
        for (uint32_t r = 0; r < job.rows; ++r) {
            q_repack_pack(r, job.pieces_addr + r * TT_DSV41_Q_PIECE_BYTES);
        }
    }
    wait_tensix(WAIT_PACK);
    TTI_SETC16(38u, 0x0004u);
    TTI_SETC16(39u, 0x0020u);
    mailbox_push(MAILBOX_BRISC, job.nonce);
    for (;;) {
    }
}

TT_TRISC_ENTRY(dsv41_q_repack_trisc2_start, dsv41_q_repack_trisc2_main);

static void dsv41_q_repack_bench(const volatile TtDsv41QRepackJob &job) {
    if (job.passes == 0u || job.rows == 0u || job.rows > 255u || job.staging_addr % 16u || job.pieces_addr % 16u) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    const uint32_t begin = wall_clock();
    q_repack_config();
    TTI_SEMINIT(2u, 0u, kv_filled);
    TTI_SEMINIT(2u, 2u, kv_free);
    trisc_launch(2u, dsv41_q_repack_trisc2_start);
    mailbox_push(MAILBOX_TRISC(2u), (uint32_t)&job);
    for (uint32_t pass = 0; pass < job.passes; ++pass) {
        for (uint32_t first = 0; first < job.rows; first += TT_DSV41_Q_GROUP_ROWS) {
            const uint32_t rows = job.rows - first < TT_DSV41_Q_GROUP_ROWS ? job.rows - first : TT_DSV41_Q_GROUP_ROWS;
            q_repack_group(
                job.staging_addr + first / TT_DSV41_Q_GROUP_ROWS * dsv41_q_group_bytes(TT_DSV41_Q_GROUP_ROWS), rows);
            for (uint32_t r = 0; r < rows; ++r) {
                q_repack_unpack(first + r, r);
            }
        }
    }
    while (!mailbox_ready(MAILBOX_TRISC(2u))) {
    }
    (void)mailbox_pop(MAILBOX_TRISC(2u));
    trisc_halt(2u);
    q_repack_cleanup();
    *(volatile uint32_t *)job.cycles_addr = wall_clock() - begin;
}

static void dsv41_q_pack_bench(const volatile TtDsv41QPackJob &job) {
    if (job.passes == 0u || job.rows == 0u || job.rows > TT_DSV41_SHARED_TILE_ROWS || job.rows % 4u ||
        job.users == 0u || job.users % 4u || job.rows % job.users || job.words_addr % 16u || job.output_addr % 16u) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    setup_f32_sfpu<DataFormat::BF16>();
    set_base_cfg(L1Base::Unpack0, job.words_addr);
    for (uint32_t c = 0; c < TT_DSV41_Q_JOB_CHUNKS; ++c) {
        unpack_f32_to_dst_blocks(c * job.rows / 4u, job.rows / 4u, c * TT_DSV41_SHARED_TILE_ROWS);
    }
    wait_tensix(WAIT_UNPACK0);
    const uint32_t begin = wall_clock();
    math_pack_config(DataFormat::BFP8, DataFormat::BFP8, DataFormat::BF16, true);
    pack_bfp8_config(job.users * TT_DSV41_Q_JOB_CHUNKS * TT_MVMUL_TILE_DIM);
    pack_source_y_stride(32u);
    cfg(13, TT_DSV41_SHARED_TILE_ROWS * 32u); // pack source Z stride: a chunk's 128 rows
    TTI_SETC16(39u, 0x1000u);                 // pack AddrMod2: Z += 1 (the next chunk)
    TTI_SETC16(40u, 0x2001u);                 // pack AddrMod3: clear Z, Y += 1 (the next row)
    const uint32_t place_bytes = job.users * TT_DSV41_Q_JOB_CHUNKS * (TT_MVMUL_TILE_DIM + 1u);
    for (uint32_t pass = 0; pass < job.passes; ++pass) {
        for (uint32_t first = 0; first < job.rows; first += job.users) {
            set_pack_output_base_pipelined(job.output_addr + first / job.users * place_bytes);
            q_pack_place(first, job.users);
        }
    }
    wait_tensix(WAIT_PACK);
    const uint32_t end = wall_clock();
    TTI_SETC16(39u, 0x0020u);
    TTI_SETC16(40u, 0x0008u);
    TTI_SETADCZW(4u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCXY(4u, 0u, 0u, 0u, 0u, 15u);
    cfg(13, 0u);
    pack_source_y_stride(0u);
    math_pack_config(DataFormat::BFP8, DataFormat::BFP8, DataFormat::FP32, true);
    pack_config(true, true, false);
    *(volatile uint32_t *)job.cycles_addr = end - begin;
}

// Chip g's o section repack (TtDsv41ORepackJob). The pieces are one BFP8 tensor, Z the row, Y a block of 8
// spans, X a block's 8 spans. A fill is 4 blocks (2 sections) of every row: an UNPACR a (row, block) to Dst rows 128
// block + 8 row (+ 512 on odd fills), so span k of row r sits at 128 (k / 8) + 8 r + k % 8. TRISC2 packs a span's 16
// rows 4 at a time (interfaces 8 rows apart; AddrMod 1 the next 4 rows, AddrMod 2 the next span), a section one BFP8
// run. BRISC unpacks a fill while TRISC2 packs the one before.
constexpr uint32_t o_blocks = TT_DSV41_Q_PIECE_EXPS / 8u, o_fill_blocks = 4u, o_fills = o_blocks / o_fill_blocks;
constexpr uint32_t o_block_rows = 8u * TT_DSV41_Q_GROUP_ROWS;

// The unpacker and packer for a group's `rows` rows (the packer's AddrMods are the packing thread's:
// o_repack_addrmods).
static void o_repack_config(uint32_t rows) {
    math_pack_config(DataFormat::BF16, DataFormat::BF16, DataFormat::BF16, false);
    unpack0_config(DataFormat::BFP8, 8u * TT_MVMUL_TILE_DIM, o_blocks, TT_DSV41_Q_GROUP_ROWS, false, true);
    unpack0_destination(8u * TT_MVMUL_TILE_DIM);
    cfg(56, 8u * TT_MVMUL_TILE_DIM << 16);     // unpack0: a destination Y a row's 8 Dst rows
    cfg(57, o_block_rows * TT_MVMUL_TILE_DIM); // unpack0: a destination Z a block's 128 Dst rows
    TTI_SETADCXX(1u, 8u * TT_MVMUL_TILE_DIM - 1u, 0u);
    TTI_SETADCZW(1u, 0u, 0u, 0u, 0u, 15u);
    pack_bfp8_config(TT_DSV41_O_SECTION_SPANS * rows * TT_MVMUL_TILE_DIM);
    cfg(18, 0u);                                        // the packer reads Dst as 16-bit
    pack_source_y_stride(32u * TT_MVMUL_TILE_DIM * 2u); // 32 Dst rows: the next 4 rows
    cfg(13, TT_MVMUL_TILE_DIM * 2u);                    // pack source Z stride: a Dst row
}

static void o_repack_addrmods() {
    TTI_SETC16(38u, 0x0001u); // pack AddrMod1: source Y += 1 (the next 4 rows, 32 Dst rows on)
    TTI_SETC16(39u, 0x1020u); // pack AddrMod2: clear source Y, Z += 1 (the next span)
}

static void o_repack_cleanup() {
    cfg(57, 0u);
    q_repack_cleanup();
}

// Fill `fill`'s blocks of `rows` rows to their half of Dst.
static void o_unpack_blocks(uint32_t fill, uint32_t rows) {
    for (uint32_t b = 0; b < o_fill_blocks; ++b) {
        tensix_instruction(TT_OP_SETADC(1u, 0u, 1u, fill * o_fill_blocks + b));
        TTI_SETADC(1u, 0u, 2u, 0u);
        TTI_SETADC(1u, 1u, 1u, 0u);
        tensix_instruction(TT_OP_SETADC(1u, 1u, 2u, fill % 2u * o_fill_blocks + b));
        for (uint32_t r = 0; r < rows; ++r) {
            TTI_UNPACR(0u, 0x41u, 0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 1u); // the next row, 8 Dst rows on
        }
    }
}

// Fill `fill`'s half of Dst to its 2 sections of `rows` rows, of the sections at `sections`.
static void o_pack_blocks(uint32_t fill, uint32_t sections, uint32_t rows) {
    for (uint32_t b = 0; b < o_fill_blocks; ++b) {
        if (b % 2u == 0u) {
            set_pack_output_base_pipelined(sections + (fill * o_fill_blocks + b) / 2u * dsv41_o_section_bytes(rows));
        }
        TTI_SETADC(4u, 0u, 1u, 0u);
        tensix_instruction(TT_OP_SETADC(4u, 0u, 2u, (fill % 2u * o_fill_blocks + b) * o_block_rows));
        for (uint32_t k = 0; k < 8u; ++k) {
            for (uint32_t q = 0; q + 1u < rows / 4u; ++q) {
                TTI_PACR(0u, 0u, 1u, 1u, 0u, 0u, 0xfu, 0u, 0u, 0u, 0u, 0u);
            }
            if (b % 2u == 0u || k + 1u < 8u) {
                TTI_PACR(0u, 0u, 1u, 2u, 0u, 0u, 0xfu, 0u, 0u, 0u, 0u, 0u);
            } else {
                TTI_PACR(0u, 0u, 1u, 2u, 0u, 0u, 0xfu, 0u, 0u, 0u, 0u, 1u);
            }
        }
    }
}

static void o_unpack_fill(uint32_t fill) {
    TTI_SEMWAIT(STALL_UNPACK | STALL_SYNC, kv_free, SEM_WHILE_ZERO);
    TTI_SEMGET(kv_free);
    o_unpack_blocks(fill, TT_DSV41_Q_GROUP_ROWS);
    TTI_STALLWAIT(STALL_SYNC, WAIT_UNPACK0);
    TTI_SEMPOST(kv_filled);
}

static void o_pack_fill(uint32_t fill, uint32_t sections) {
    TTI_SEMWAIT(STALL_PACK | STALL_SYNC, kv_filled, SEM_WHILE_ZERO);
    TTI_SEMGET(kv_filled);
    o_pack_blocks(fill, sections, TT_DSV41_Q_GROUP_ROWS);
    TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
    TTI_SEMPOST(kv_free);
}

// A repacker's o repack: its row group's o pieces, all in, to wo_a's sections in its staging, the fills'
// halves of Dst alternating (BRISC alone: a fill unpacks while the one before packs), then the sections' flag, its
// wave's nonce `wave`.
static void dsv41_o_repack(const volatile TtDsv41MoeJob &job, uint32_t index, uint32_t wave) {
    const uint32_t rows = dsv41_repack_o_rows(dsv41_job_shape, index);
    if (rows % 4u) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
#if !defined(TT_FW_PREFILL)
    // By block a place past its wave's blocks holds no o (dsv41_repack_o_rows).
    if (rows == 0u) {
        return;
    }
#endif
    o_repack_config(rows);
    o_repack_addrmods();
    TTI_STALLWAIT(STALL_CFG, WAIT_UNPACK0);
    set_base_cfg_pipelined(L1Base::Unpack0, TT_DSV41_REPACK_O_ADDR);
    for (uint32_t fill = 0; fill < o_fills; ++fill) {
        if (fill >= 2u) {
            TTI_STALLWAIT(STALL_UNPACK, WAIT_PACK);
        }
        o_unpack_blocks(fill, rows);
        TTI_STALLWAIT(STALL_PACK, WAIT_UNPACK0);
        o_pack_blocks(fill, TT_DSV41_REPACK_STAGING_ADDR, rows);
    }
    wait_tensix(WAIT_PACK);
    TTI_SETADC(4u, 0u, 1u, 0u);
    TTI_SETADC(4u, 0u, 2u, 0u);
    o_repack_cleanup();
    repack_step_end();
    store_settled(TT_DSV41_REPACK_SECTIONS_FLAG_ADDR, wave);
}

extern "C" void dsv41_o_repack_trisc2_main() {
    const volatile TtDsv41ORepackJob &job = *(const volatile TtDsv41ORepackJob *)mailbox_pop(MAILBOX_BRISC);
    trisc_thread_init();
    o_repack_addrmods();
    for (uint32_t pass = 0; pass < job.passes; ++pass) {
        for (uint32_t fill = 0; fill < o_fills; ++fill) {
            o_pack_fill(fill, job.sections_addr);
        }
    }
    wait_tensix(WAIT_PACK);
    TTI_SETADCZW(4u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCXY(4u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETC16(38u, 0x0004u);
    TTI_SETC16(39u, 0x0020u);
    mailbox_push(MAILBOX_BRISC, job.nonce);
    for (;;) {
    }
}

TT_TRISC_ENTRY(dsv41_o_repack_trisc2_start, dsv41_o_repack_trisc2_main);

static void dsv41_o_repack_bench(const volatile TtDsv41ORepackJob &job) {
    if (job.passes == 0u || job.pieces_addr % 16u || job.sections_addr % 16u) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    const uint32_t begin = wall_clock();
    o_repack_config(TT_DSV41_Q_GROUP_ROWS);
    TTI_SEMINIT(2u, 0u, kv_filled);
    TTI_SEMINIT(2u, 2u, kv_free);
    trisc_launch(2u, dsv41_o_repack_trisc2_start);
    mailbox_push(MAILBOX_TRISC(2u), (uint32_t)&job);
    TTI_STALLWAIT(STALL_CFG, WAIT_UNPACK0);
    set_base_cfg_pipelined(L1Base::Unpack0, job.pieces_addr);
    for (uint32_t pass = 0; pass < job.passes; ++pass) {
        for (uint32_t fill = 0; fill < o_fills; ++fill) {
            o_unpack_fill(fill);
        }
    }
    while (!mailbox_ready(MAILBOX_TRISC(2u))) {
    }
    (void)mailbox_pop(MAILBOX_TRISC(2u));
    trisc_halt(2u);
    o_repack_cleanup();
    *(volatile uint32_t *)job.cycles_addr = wall_clock() - begin;
}

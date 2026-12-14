// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// The 64-row unit's column kernel on the prefill image (dsv41_pf_unit.h): BRISC issues the unpacks, TRISC1 the dense
// jobs' MVMULs and SwiGLU (shared_math). Unpacker 0 runs a context a bank tile (tt-isa-documentation
// WormholeB0/TensixTile/TensixCoprocessor/UNPACR_Regular.md, MultiContextMode): context t reads its own base, strip
// t's section, and writes SrcA tile t, the counters shared, so a bank is four one-tile UNPACRs and only the last
// hands it to the matrix unit.

// The GPRs the contexts' bases go through, a context each.
constexpr uint32_t pf_unit_gpr = 4u;

// SrcA tile `tile` as a context's destination, in datums past the four rows hw_init's destinations skip.
constexpr uint32_t pf_unit_dest(uint32_t tile) {
    return 64u + tile * TT_MVMUL_TILE_DIM * TT_MVMUL_TILE_DIM;
}

// The unpackers for a bank of strips of format `w` (BFP4, or BFP8) in sections of `w_section` K tiles against x in
// `x` format of `blocks` blocks: unpacker 0 a tile an UNPACR (W the tile in its section, whose exponents the W
// dimension sizes), unpacker 1 a span (Y the span in its section).
static void pf_unit_begin(DataFormat w, DataFormat x, uint32_t blocks, uint32_t w_section) {
    TTI_SETADCXY(3u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCZW(3u, 0u, 0u, 0u, 0u, 15u);
    math_pack_config(w, x, DataFormat::FP32, true);
    pack_config(true, true, false);
    unpack0_config(w, 16u, 16u, 1u, true, false);
    cfg(66, w_section);       // unpack0: W dimension, a section's K tiles
    cfg(73, 0x0Fu);           // unpack0: contexts 0 to 3 uncompressed, into SrcA
    unpack0_destination(16u); // contexts 0 and 1
    cfg(87, 16u << 16 | 16u); // unpack0: X dimension, contexts 2 and 3
    cfg(84, pf_unit_dest(0u) | pf_unit_dest(1u) << 16);
    cfg(85, pf_unit_dest(2u) | pf_unit_dest(3u) << 16);
    for (uint32_t t = 1; t < TT_DSV41_SHARED_TILES; ++t) {
        cfg(92u + t, 0u); // unpack0: context t's offset from its base
    }
    unpack1_descriptor(x, TT_MVMUL_TILE_DIM * TT_MVMUL_TILE_DIM);
    cfg(113u, TT_DSV41_PF_UNIT_X_SECTION_CHUNKS * blocks); // unpack1: Y dimension, a section's spans
    cfg(120u, uint32_t(x));                                // unpack1: out format
    TTI_SETADCXX(1u, TT_MVMUL_TILE_DIM * TT_MVMUL_TILE_DIM - 1u, 0u);
    TTI_SETADCXX(2u, TT_MVMUL_TILE_DIM * TT_MVMUL_TILE_DIM - 1u, 0u);
    mvmul_reset_state();
}

// hw_init's context destinations and unpacker 1 back.
static void pf_unit_end() {
    cfg(84, 0x00400040u);
    cfg(120u, uint32_t(DataFormat::BF16));
    hc_dots_end();
}

// The contexts of `bank`'s tiles to their strips' sections at `at`, once the unpacks of the section before have read
// theirs; W back to a section's first K tile.
static void pf_unit_weights(const uint32_t *at, uint32_t bank) {
    TTI_STALLWAIT(STALL_CFG, WAIT_UNPACK0);
    for (uint32_t bits = bank; bits; bits &= bits - 1u) {
        const uint32_t t = uint32_t(__builtin_ctz(bits));
        set_dma_reg(at[t] / 16u - 1u, pf_unit_gpr + t);
        tensix_instruction(TT_OP_WRCFG(pf_unit_gpr + t, 0, uint32_t(L1Base::Unpack0) + t));
    }
    TTI_SETADCZW(1u, 0u, 0u, 0u, 0u, 2u);
}

// A K tile's instructions in BRISC's replay buffer, past hw_init's resident bodies: BRISC's issue would bind a K tile
// of nine instructions, a REPLAY is one.
constexpr uint32_t pf_unit_replay = 32u - (TT_DSV41_SHARED_TILES + 1u + TT_DSV41_PF_UNIT_MAX_BLOCKS);
static_assert(scale_weight_replay + sfpu_scale_weight_body_instruction_count <= pf_unit_replay);

// Records a K tile of a matmul of `bank` over `blocks` blocks and returns the REPLAY that issues it: that K tile of
// each of the bank's strips into its SrcA tile, the last handing the bank over, W on to the next K tile, then each
// block's span.
static uint32_t pf_unit_record(uint32_t bank, uint32_t blocks) {
    const uint32_t count = uint32_t(__builtin_popcount(bank)) + 1u + blocks;
    tensix_instruction(TT_OP_REPLAY(pf_unit_replay, count, 0u, 1u));
    for (uint32_t bits = bank; bits; bits &= bits - 1u) {
        const uint32_t last = (bits & (bits - 1u)) == 0u;
        tensix_instruction(
            TT_OP_UNPACR(0u, 0u, 0u, uint32_t(__builtin_ctz(bits)), 0u, 1u, last, 0u, 0u, 0u, 0u, 0u, 1u));
    }
    TTI_INCADCZW(1u, 0u, 0u, 1u, 0u);
    for (uint32_t b = 0; b < blocks; ++b) {
        TTI_UNPACR(1u, 4u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
    }
    return TT_OP_REPLAY(pf_unit_replay, count, 0u, 0u);
}

// K tiles `first` to first + count of a matmul TRISC1 was started on (shared_math_begin), a strip section of
// `bank`'s strips at `at`: each K tile by `replay` (pf_unit_record), its spans from the K's x at `x`, in sections of
// `x_bytes`. `first` is an x section's first K chunk.
static void pf_unit_section(const uint32_t *at, uint32_t bank, uint32_t replay, uint32_t first, uint32_t count,
                            uint32_t x, uint32_t x_bytes) {
    pf_unit_weights(at, bank);
    uint32_t section = x + first / TT_DSV41_PF_UNIT_X_SECTION_CHUNKS * x_bytes, chunk = 0;
    for (uint32_t k = 0; k < count; ++k) {
        if (chunk == 0u) {
            matmul_next_b_section(section);
            section += x_bytes;
        }
        chunk = chunk + 1u == TT_DSV41_PF_UNIT_X_SECTION_CHUNKS ? 0u : chunk + 1u;
        tensix_instruction(replay);
    }
}

// The `rows` rows of the tiles `tiles` from Dst to `output` as BF16, tile t's at t * rows * 32 B, once TRISC1 is
// done with them.
static void pf_unit_pack(DataFormat w, DataFormat x, uint32_t tiles, uint32_t rows, uint32_t output) {
    math_pack_config(w, x, DataFormat::BF16, true);
    pack_config(true, false, false);
    for (uint32_t bits = tiles; bits; bits &= bits - 1u) {
        const uint32_t t = uint32_t(__builtin_ctz(bits));
        pack_dst_rows(t * TT_DSV41_SHARED_TILE_ROWS, rows, output + t * rows * 32u, 32u);
    }
    pack_source_y_stride(0u);
}

static void dsv41_pf_unit_leaf(const volatile TtDsv41PfUnitLeafJob &job) {
    const uint32_t rows = job.rows, blocks = rows / TT_MVMUL_TILE_DIM, output = job.output, bank = job.bank;
    if (rows == 0u || rows % TT_MVMUL_TILE_DIM || blocks > TT_DSV41_PF_UNIT_MAX_BLOCKS ||
        !dsv41_pf_unit_bank_ok(output, bank) || job.passes == 0u) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    const bool hidden = output == TT_DSV41_PF_UNIT_OUT_HIDDEN;
    const DataFormat x = hidden ? DataFormat::BFP8 : DataFormat::BF16;
    const uint32_t k_tiles = dsv41_pf_unit_k_tiles(output), w_section = TT_STRIP_SECTION_K_TILES(k_tiles);
    const uint32_t x_bytes = dsv41_pf_unit_x_section_bytes(output, blocks);
    const uint32_t begin = wall_clock();
    uint32_t math = 0;
    trisc_start(1u, dsv41_math_start);
    for (uint32_t pass = 0; pass < job.passes; ++pass) {
        const uint32_t from = wall_clock();
        pf_unit_begin(DataFormat::BFP4, x, blocks, w_section);
        shared_math_begin(blocks, k_tiles, hidden ? DSV41_SHARED_SWIGLU : 0u, job.scales_addr);
        const uint32_t replay = pf_unit_record(bank, blocks);
        for (uint32_t first = 0; first < k_tiles; first += w_section) {
            uint32_t at[TT_DSV41_SHARED_TILES];
            for (uint32_t t = 0; t < TT_DSV41_SHARED_TILES; ++t) {
                at[t] = job.strip_addr[t] + first * TT_MVMUL_BFP4_TILE_BYTES;
            }
            pf_unit_section(at, bank, replay, first, w_section, job.x_addr, x_bytes);
        }
        pcbuf_wait_idle(1u);
        wait_tensix(WAIT_FPU | WAIT_SFPU);
        math += wall_clock() - from;
        pf_unit_pack(DataFormat::BFP4, x, dsv41_pf_unit_out_tiles(output, bank), rows, job.output_addr);
    }
    trisc_stop(1u);
    pf_unit_end();
    volatile uint32_t *cycles = (volatile uint32_t *)job.cycles_addr;
    cycles[0] = wall_clock() - begin;
    cycles[1] = math;
}

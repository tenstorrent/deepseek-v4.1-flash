// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// DeepSeek V4.1 Flash's math thread: the kernels TRISC1 issues (the SFPU's, the MVMULs'), the work words BRISC
// hands it (DSV41_MATH_*) and its server (dsv41_math_main). Included by dsv41_fw.cpp.

// A summer's sum of its column group (TtDsv41MoeJob sum_group), a 512-value chunk at a time: each rank's outputs
// through SrcA into Dst rows 32 * rank on (every piece from one unpack base, W the rank and Z the chunk's first
// 256-value block), weighted (each row's weights from its first chunk on) and added in rank order by the SFPU into the
// 32 rows after them, then the shared expert's (the rank before them) added, packed into y. Chunks alternate
// between two halves of Dst: thread 0 (BRISC) unpacks and moves a chunk into a free half, thread 1 (TRISC1,
// dsv41_math_main) sums and packs a full one, and a Tensix semaphore counts the full halves. Each pack ends its run, as
// a STALLWAIT on the packer does not clear while a run is open.
constexpr uint32_t group_rank_rows = 32u, group_out_row = TT_DSV41_SUM_RANKS * group_rank_rows, group_half_rows = 256u;
constexpr uint32_t group_blocks = TT_DSV41_SUM_RANK_VALUES / 256u;
constexpr uint32_t group_row_units = TT_DSV41_SLICE / 16u;
constexpr uint32_t group_full_halves = 1u << 0; // The Tensix semaphore's mask.
static_assert(group_out_row + group_rank_rows <= group_half_rows && 2u * group_half_rows <= 512u);
static_assert(group_row_units % 4u == 0u);

// A row's `ranks` ranks: a backbone pass's TT_DSV41_TOP_K, a drafter's stage's TT_DSV41_DRAFT_TOP_K, or none (an
// unrouted launch's, TtDsv41MoeJob).
template<uint32_t row, uint32_t ranks> static void group_sum_rows() {
    if constexpr (ranks == TT_DSV41_TOP_K) {
        sfpu_combine7_body<row, group_rank_rows, group_out_row + row>();
        sfpu_combine7_body<row + 2u, group_rank_rows, group_out_row + row + 2u>();
#if TT_DSV41_LOWLAT
    } else if constexpr (ranks == 0u) {
        sfpu_combine1_body<row, group_out_row + row>();
        sfpu_combine1_body<row + 2u, group_out_row + row + 2u>();
#endif
    } else {
        static_assert(ranks == TT_DSV41_DRAFT_TOP_K);
        sfpu_combine4_body<row, group_rank_rows, group_out_row + row>();
        sfpu_combine4_body<row + 2u, group_rank_rows, group_out_row + row + 2u>();
    }
}

// 4 Dst rows of chunk `chunk` at row `row` of its half, with the weights of the group's row they start, if they start
// one: its ranks' flags' second words, from the summer's flags `flags`.
template<uint32_t row, uint32_t ranks> static void group_sum_unit(uint32_t chunk, const volatile uint32_t *flags) {
    constexpr uint32_t stride = TT_EP32_FLAG_STRIDE / 4u;
    const uint32_t unit = chunk * group_rank_rows + row % group_half_rows;
#if TT_DSV41_LOWLAT
    if (ranks != 0u && unit % group_row_units == 0u) {
#else
    if (unit % group_row_units == 0u) {
#endif
        const volatile uint32_t *w = flags + unit / group_row_units * TT_DSV41_TOP_K * stride + 1u;
        if constexpr (ranks == TT_DSV41_TOP_K) {
            sfpu_combine6_weights(w[0], w[stride], w[2u * stride], w[3u * stride], w[4u * stride], w[5u * stride]);
#if TT_DSV41_LOWLAT
        } else if constexpr (ranks == TT_DSV41_DRAFT_TOP_K) {
#else
        } else {
#endif
            sfpu_combine3_weights(w[0], w[stride], w[2u * stride]);
        }
    }
    group_sum_rows<row, ranks>();
}

// Chunk `chunk` in the Dst half at row `half`, packed onto `out` once summed. The half is free again once the SFPU is
// done with it; its sums are not written again before the next pack's base change waits for this pack.
template<uint32_t half, uint32_t ranks>
static void group_sum_half(uint32_t out, uint32_t chunk, const volatile uint32_t *flags) {
    TTI_SEMWAIT(STALL_SFPU | STALL_SYNC, group_full_halves, SEM_WHILE_ZERO);
    group_sum_unit<half, ranks>(chunk, flags);
    group_sum_unit<half + 4u, ranks>(chunk, flags);
    group_sum_unit<half + 8u, ranks>(chunk, flags);
    group_sum_unit<half + 12u, ranks>(chunk, flags);
    group_sum_unit<half + 16u, ranks>(chunk, flags);
    group_sum_unit<half + 20u, ranks>(chunk, flags);
    group_sum_unit<half + 24u, ranks>(chunk, flags);
    group_sum_unit<half + 28u, ranks>(chunk, flags);
    set_pack_output_base_pipelined(out);
    TTI_STALLWAIT(STALL_PACK | STALL_SYNC, WAIT_SFPU);
    TTI_SEMGET(group_full_halves);
    pack_dst_quads(half + group_out_row, group_rank_rows);
}

// TRISC1's part of a group's sum into `y` with its rows' routing weights, the second words of the flags at `flags`
// ([row][rank]), its first `chunks` chunks, each row's first `ranks` ranks.
template<uint32_t ranks> static void group_sum_math(uint32_t y, const volatile uint32_t *flags, uint32_t chunks) {
    constexpr uint32_t chunk_bytes = 512u * uint32_t(sizeof(float));
    for (uint32_t c = 0; c < chunks; ++c) {
        if (c % 2u == 0u) {
            group_sum_half<0u, ranks>(y + c * chunk_bytes, c, flags);
        } else {
            group_sum_half<group_half_rows, ranks>(y + c * chunk_bytes, c, flags);
        }
    }
}

// The mHC site (TtDsv41MhcJob, a summer's sites): rows a Dst pass of mhc_row_rows FP32 rows each (TtDsv41MhcRow's from
// row 0, the norm weight's after, TtDsv41MhcOut's from mhc_out_row).
constexpr uint32_t mhc_row_rows = 96u, mhc_group = 5u, mhc_out_row = 48u;
constexpr uint32_t mhc_in_blocks = sizeof(TtDsv41MhcRow) / 256u, mhc_weight_blocks = TT_DSV41_MHC_COLS / 64u;
constexpr uint32_t mhc_out_rows = sizeof(TtDsv41MhcOut) / 64u;
static_assert(sizeof(TtDsv41MhcRow) % 256u == 0u && sizeof(TtDsv41MhcOut) % 256u == 0u &&
              (mhc_in_blocks + mhc_weight_blocks) * 4u == mhc_out_row && mhc_out_row + mhc_out_rows == mhc_row_rows &&
              mhc_group * mhc_row_rows <= 512u);

// Each of `n` rows' y chunk (its 8 Dst rows from mhc_y_row) plus the 8 from mhc_out_row: the attention site's wo_b
// chains.
constexpr uint32_t mhc_y_row = TT_DSV41_MHC_STREAMS * TT_DSV41_MHC_COLS / 16u;
static_assert(TT_DSV41_MHC_COLS / 16u == 8u && mhc_y_row + 8u <= mhc_out_row);
static void mhc_fold_y(uint32_t n) {
    for (uint32_t r = 0; r < n; ++r) {
        tensix_instruction(TT_OP_SETC16(1u, r * mhc_row_rows)); // DEST_TARGET_REG_CFG_MATH_Offset
        sfpu_fold_chain_body<mhc_y_row, mhc_out_row - mhc_y_row>();
        sfpu_fold_chain_body<mhc_y_row + 4u, mhc_out_row - mhc_y_row>();
    }
    TTI_SETC16(1u, 0u);
}

// Each of `n` chunks' 4 streams (a chunk's Dst rows from mhc_row_rows times its index, as a site pass unpacks them) as
// their mean over stream 0's rows (sfpu_dsv41_mean_body, two Dst rows a call): the drafter's
// means.
static void mhc_means(uint32_t n) {
    for (uint32_t row = 0; row < n * mhc_row_rows; row += mhc_row_rows) {
        for (uint32_t r = 0; r < TT_DSV41_MHC_COLS / 16u; r += 2u) {
            tensix_instruction(TT_OP_SETC16(1u, row + r)); // DEST_TARGET_REG_CFG_MATH_Offset
            sfpu_dsv41_mean_body();
        }
    }
    TTI_SETC16(1u, 0u);
}

// The site on the row at Dst row `row` with its mix, the SFPU's addresses offset to it.
static void mhc_row(uint32_t row, const volatile TtDsv41MhcMix &m) {
    tensix_instruction(TT_OP_SETC16(1u, row)); // DEST_TARGET_REG_CFG_MATH_Offset
    sfpu_mhc_expand<0u>(m.comb[0][0], m.comb[1][0], m.comb[2][0], m.comb[3][0], m.post[0]);
    sfpu_mhc_expand<1u>(m.comb[0][1], m.comb[1][1], m.comb[2][1], m.comb[3][1], m.post[1]);
    sfpu_mhc_expand<2u>(m.comb[0][2], m.comb[1][2], m.comb[2][2], m.comb[3][2], m.post[2]);
    sfpu_mhc_expand<3u>(m.comb[0][3], m.comb[1][3], m.comb[2][3], m.comb[3][3], m.post[3]);
    sfpu_mhc_collapse_pre(m.pre[0], m.pre[1], m.pre[2], m.pre[3]);
    sfpu_mhc_collapse_half<0u>();
    sfpu_mhc_collapse_half<2u>();
    sfpu_mhc_totals();
}

// The hc_fn dots (TtDsv41HcDotsJob): a bank's 4 faces against a plane's 6 SrcB groups in one fidelity phase. AddrMod
// 6 steps SrcB a group, 5 (hc_dots_addrmods) clears SrcB and steps SrcA a face, 4 rewinds both for phase 1, and 7
// ends the bank, releasing both sources.
constexpr uint32_t hc_bank_faces = TT_DSV41_HC_BANK_ROWS / 8u, hc_groups = 2u * TT_DSV41_HC_GROUPS;
static_assert(TT_DSV41_HC_MAX_ROWS / 8u * TT_DSV41_HC_FACE_ROWS <= 512u, "a job's faces in FP32 Dst");

// A phase's MVMULs before its last, Dst rows from the math offset (the bank's).
constexpr uint32_t hc_phase_body = hc_bank_faces * hc_groups - 1u;
constexpr uint32_t hc_last_dst = (hc_bank_faces - 1u) * TT_DSV41_HC_FACE_ROWS + (hc_groups - 1u) * 8u;

template<uint32_t i = 0u> [[gnu::always_inline]] static inline void hc_dots_mvmuls() {
    constexpr uint32_t face = i / hc_groups, group = i % hc_groups;
    constexpr uint32_t dst = face * TT_DSV41_HC_FACE_ROWS + group * 8u;
    if constexpr (group + 1u < hc_groups) {
        TTI_MVMUL(0u, 0u, 6u, dst);
    } else {
        TTI_MVMUL(0u, 0u, 5u, dst);
    }
    if constexpr (i + 1u < hc_phase_body) {
        hc_dots_mvmuls<i + 1u>();
    }
}

static void hc_dots_addrmods() {
    ep32_addrmods();
    TTI_SETC16(17u, 0x8010u); // AddrMod 5 AB: SrcA += 16, SrcB cleared
}

// TRISC1's part of the dots of `rows` rows (hc_dots): Dst cleared (or with `keep` added to as it is), then for each
// bank's K blocks and `planes` planes the phases' MVMULs as BRISC's unpacks fill the sources (about one a cycle, issued
// from the code).
template<uint32_t planes> static void hc_dots_math(uint32_t rows, bool keep = false) {
    math_thread_init();
    hc_dots_addrmods();
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    if (!keep) {
        TTI_ZEROACC(3u, 0u, 0u, 0u, 0u);
    }
    for (uint32_t first = 0; first < rows; first += TT_DSV41_HC_BANK_ROWS) {
        tensix_instruction(TT_OP_SETC16(1u, first / 8u * TT_DSV41_HC_FACE_ROWS)); // DEST_TARGET_REG_CFG_MATH_Offset
        for (uint32_t i = 0; i < TT_DSV41_HC_K_BLOCKS * planes; ++i) {
            hc_dots_mvmuls();
            TTI_MVMUL(0u, 0u, 4u, hc_last_dst);
            hc_dots_mvmuls();
            TTI_MVMUL(3u, 0u, 7u, hc_last_dst);
        }
    }
    TTI_SETC16(1u, 0u);
}

// The router's scores' Dst planes (sfpu_router_score's offsets): the TT_DSV41_ROUTER_SCORE_INPUTS inputs, then the
// scores and the biased scores, router_plane_rows apart.
constexpr uint32_t router_plane_rows = TT_DSV41_ROUTER_PIECE_VALUES / 16u;
constexpr uint32_t router_scales_row = TT_DSV41_BLOCK_CHIPS * router_plane_rows;
constexpr uint32_t router_scores_row = TT_DSV41_ROUTER_SCORE_INPUTS * router_plane_rows;
constexpr uint32_t router_biased_row = router_scores_row + router_plane_rows;
static_assert(router_plane_rows == 24u && TT_DSV41_ROUTER_SCORE_INPUTS == 10u, "sfpu_router_score's plane offsets");

// TRISC1's part of the router's scores (TtDsv41RouterScoreJob): sfpu_router_score on each vector of a piece's planes.
static void router_score_math() {
    for (uint32_t v = 0; v < TT_DSV41_ROUTER_PIECE_VALUES / 32u; ++v) {
        tensix_instruction(TT_OP_SETC16(1u, 2u * v)); // DEST_TARGET_REG_CFG_MATH_Offset
        sfpu_router_score();
    }
    TTI_SETC16(1u, 0u);
}

// The router's top 6 of a piece's 8 rows as the router's Dst leaves them (TtDsv41RouterTop6Job): face f's row r at
// Dst row 8 f + r, expert 16 f + c in column c, so that a load of 4 rows' even or odd columns holds a row a subvector,
// 8 of its experts on the lanes. Each lane's 6 keys (3 faces, 2 parities) are sorted into LRegs 0
// to 5, largest first; then 6 times the subvector's largest head by rotation (LReg 6) is stored as the next rank and
// popped by its lane. LRegs 11, 12 and 14 hold the keys' high-bits mask, 15 and 63; LReg 15 holds twice the lane.
constexpr uint32_t router_top6_out = 8u * TT_DSV41_ROUTER_FACES;

// Each key replaces its biased score in Dst, where router_candidates_math finds the ranks' experts.
template<uint32_t f, uint32_t parity, uint32_t h> [[gnu::always_inline]] static inline void router_top6_key() {
    constexpr uint32_t reg = 2u * f + parity;
    TTI_SFPLOAD(reg, 3u, 0u, 8u * f + 4u * h + 2u * parity);
    TTI_SFPAND(0u, 11u, reg, 0u);
    TTI_SFPIADD(0u, 6u, reg, 4u);
    TTI_SFPIADD(16u * f + parity, reg, reg, 5u);
    TTI_SFPENCC(3u, 0u, 0u, 10u);
    TTI_SFPSETCC(0u, reg, 0u, 4u);
    TTI_SFPXOR(0u, 14u, reg, 0u);
    TTI_SFPENCC(0u, 0u, 0u, 10u);
    TTI_SFPSTORE(reg, 4u, 0u, 8u * f + 4u * h + 2u * parity);
}

// The subvector's largest head into every lane of LReg 6, stored as rank k; then, but for the last rank, its lane
// pops it.
template<uint32_t k, uint32_t h> [[gnu::always_inline]] static inline void router_top6_extract() {
    TTI_SFPMOV(0u, 0u, 6u, 0u);
    TTI_SFPSHFT2(0u, 6u, 7u, 3u);
    router_swap<6u, 7u, 1u>();
    TTI_SFPSHFT2(0u, 6u, 7u, 3u);
    TTI_SFPSHFT2(0u, 7u, 7u, 3u);
    router_swap<6u, 7u, 1u>();
    TTI_SFPSHFT2(0u, 6u, 7u, 3u);
    TTI_SFPSHFT2(0u, 7u, 7u, 3u);
    TTI_SFPSHFT2(0u, 7u, 7u, 3u);
    TTI_SFPSHFT2(0u, 7u, 7u, 3u);
    router_swap<6u, 7u, 1u>();
    TTI_SFPSTORE(6u, 4u, 0u, router_top6_out + 8u * k + 4u * h);
    if constexpr (k + 1u < TT_DSV41_TOP_K) {
        TTI_SFPMOV(0u, 6u, 7u, 0u);
        TTI_SFPIADD(0u, 0u, 7u, 6u);
        TTI_SFPENCC(3u, 0u, 0u, 10u);
        TTI_SFPSETCC(0u, 7u, 0u, 6u);
        TTI_SFPSHFT2(0u, 0u, 0u, 0u);
        TTI_SFPMOV(0u, 4u, 3u, 0u);
        TTI_SFPMOV(0u, 5u, 4u, 0u);
        TTI_SFPLOADI(5u, 0u, 0xFF80u);
        TTI_SFPENCC(0u, 0u, 0u, 10u);
        router_top6_extract<k + 1u, h>();
    }
}

template<uint32_t h> static inline void router_top6_group() {
    TTI_SFPAND(15u, 12u, 6u, 1u);
    router_top6_key<0u, 0u, h>();
    router_top6_key<0u, 1u, h>();
    router_top6_key<1u, 0u, h>();
    router_top6_key<1u, 1u, h>();
    router_top6_key<2u, 0u, h>();
    router_top6_key<2u, 1u, h>();
    router_swap<0u, 5u, 1u>();
    router_swap<1u, 3u, 1u>();
    router_swap<2u, 4u, 1u>();
    router_swap<1u, 2u, 1u>();
    router_swap<3u, 4u, 1u>();
    router_swap<0u, 3u, 1u>();
    router_swap<2u, 5u, 1u>();
    router_swap<0u, 1u, 1u>();
    router_swap<2u, 3u, 1u>();
    router_swap<4u, 5u, 1u>();
    router_swap<1u, 2u, 1u>();
    router_swap<3u, 4u, 1u>();
    router_top6_extract<0u, h>();
}

static void router_top6_math() {
    static_assert(TT_DSV41_ROUTER_FACES == 3u && TT_DSV41_TOP_K == 6u, "6 keys a lane: 3 faces, 2 parities");
    attn_constants(0xFFFFFFC0u, 15u, 63u);
    router_top6_group<0u>();
    router_top6_group<1u>();
    attn_constants_restore();
}

// The reducer's SFPU work past the top 6 (TtDsv41RouterReduceJob). Each row's scale, written by BRISC to column 0 of
// its row of the scales' plane, to every column. Then from Dst row router_scores_row: the scores' plane, the keys'
// (router_top6_key), the ranks (router_top6_extract), and each row's candidates (TtDsv41Candidate) at
// router_candidates_row: rank k's key in column 2 k, its score in 2 k + 1. router_lanes: LReg 2 holds twice the lane
// in its row.
constexpr uint32_t router_keys_row = router_plane_rows, router_ranks_row = router_keys_row + router_top6_out;
constexpr uint32_t router_candidates_row = router_ranks_row + 8u * TT_DSV41_TOP_K;
static_assert(TT_DSV41_ROUTER_CANDIDATE_SLOTS == 8u && TT_DSV41_TOP_K <= 8u, "a row's candidates: a lane each");

[[gnu::always_inline]] static inline void router_lanes() {
    TTI_SFPLOADI(1u, 2u, 15u);
    TTI_SFPAND(15u, 1u, 2u, 1u);
}

// LReg `reg` holds bits in one lane of each eight-lane row and zeros elsewhere; afterwards every lane holds them.
template<uint32_t reg> static inline void row_spread() {
    for (uint32_t rotations = 1u; rotations < 8u; rotations *= 2u) {
        row_rotate<reg>(rotations);
        TTI_SFPOR(0u, 7u, reg, 0u);
    }
}

template<uint32_t h> static inline void router_scales_spread() {
    TTI_SFPLOAD(0u, 4u, 0u, router_scales_row + 4u * h);
    TTI_SFPLOADI(1u, 2u, 0u);
    TTI_SFPENCC(3u, 0u, 0u, 10u);
    TTI_SFPSETCC(0u, 2u, 0u, 6u);
    TTI_SFPMOV(0u, 0u, 1u, 0u);
    TTI_SFPENCC(0u, 0u, 0u, 10u);
    row_spread<1u>();
    for (uint32_t f = 0; f < TT_DSV41_ROUTER_FACES; ++f) {
        for (uint32_t parity = 0; parity < 2u; ++parity) {
            tensix_instruction(TT_OP_SFPSTORE(1u, 4u, 0u, router_scales_row + 8u * f + 4u * h + 2u * parity));
        }
    }
}

static void router_scales_math() {
    router_lanes();
    router_scales_spread<0u>();
    router_scales_spread<1u>();
}

// Where the keys' plane holds a rank's key (LReg 6, one lane a row) at the Dst offset of 4 rows, the score there,
// spread; the key and score into LRegs 3 and 4 in the lanes where LReg 2 is 0, which it then steps down by 2.
template<uint32_t f, uint32_t parity> [[gnu::always_inline]] static inline void router_candidate_find() {
    TTI_SFPLOAD(0u, 4u, 0u, router_keys_row + 8u * f + 2u * parity);
    TTI_SFPIADD(0u, 6u, 0u, 6u);
    TTI_SFPENCC(3u, 0u, 0u, 10u);
    TTI_SFPSETCC(0u, 0u, 0u, 6u);
    TTI_SFPLOAD(1u, 4u, 0u, 8u * f + 2u * parity);
    TTI_SFPENCC(0u, 0u, 0u, 10u);
}

[[gnu::noinline]] static void router_candidate() {
    static_assert(TT_DSV41_ROUTER_FACES == 3u, "router_candidate_find: 3 faces");
    TTI_SFPLOADI(1u, 2u, 0u);
    router_candidate_find<0u, 0u>();
    router_candidate_find<0u, 1u>();
    router_candidate_find<1u, 0u>();
    router_candidate_find<1u, 1u>();
    router_candidate_find<2u, 0u>();
    router_candidate_find<2u, 1u>();
    row_spread<1u>();
    TTI_SFPENCC(3u, 0u, 0u, 10u);
    TTI_SFPSETCC(0u, 2u, 0u, 6u);
    TTI_SFPMOV(0u, 6u, 3u, 0u);
    TTI_SFPMOV(0u, 1u, 4u, 0u);
    TTI_SFPENCC(0u, 0u, 0u, 10u);
    TTI_SFPIADD(0xFFEu, 2u, 2u, 5u);
}

template<uint32_t k> [[gnu::always_inline]] static inline void router_candidate_rank() {
    TTI_SFPLOAD(6u, 4u, 0u, router_ranks_row + 8u * k);
    router_candidate();
    if constexpr (k + 1u < TT_DSV41_TOP_K) {
        router_candidate_rank<k + 1u>();
    }
}

template<uint32_t h> static inline void router_candidates_half() {
    TTI_SETC16(1u, router_scores_row + 4u * h); // DEST_TARGET_REG_CFG_MATH_Offset
    router_lanes();
    TTI_SFPLOADI(3u, 2u, 0u);
    TTI_SFPLOADI(4u, 2u, 0u);
    router_candidate_rank<0u>();
    TTI_SFPSTORE(3u, 4u, 0u, router_candidates_row);
    TTI_SFPSTORE(4u, 4u, 0u, router_candidates_row + 2u);
}

static void router_candidates_math() {
    router_candidates_half<0u>();
    router_candidates_half<1u>();
}

// The mHC mixes (TtDsv41MhcMixJob): quantity q of the rows on the lanes at Dst row 4 q (comb[i][j] at 8 + 4 i + j).

// The kernel at quantity q's Dst row.
static void mhc_at(uint32_t q) {
    tensix_instruction(TT_OP_SETC16(1u, 4u * q)); // DEST_TARGET_REG_CFG_MATH_Offset
}

// TRISC1's part: the mixes of the rows in Dst with the site's params.
static void mhc_mix_math(const volatile TtDsv41MhcParams &p) {
    sfpu_mhc_inverse_load();
    for (uint32_t q = 0; q < TT_DSV41_MHC_DOTS; ++q) {
        mhc_at(q);
        sfpu_mhc_logit(p.scale[dsv41_mhc_scale_of(q)], p.base[q]);
    }
    for (uint32_t k = 0; k < TT_DSV41_MHC_STREAMS; ++k) {
        mhc_at(k);
        sfpu_mhc_pre();
        mhc_at(TT_DSV41_MHC_STREAMS + k);
        sfpu_mhc_post();
    }
    for (uint32_t i = 0; i < TT_DSV41_MHC_STREAMS; ++i) {
        mhc_at(8u + 4u * i);
        sfpu_mhc_softmax_exp();
        sfpu_mhc_softmax_scale();
    }
    for (uint32_t pass = 0; pass < TT_DSV41_MHC_SINKHORN_PASSES; ++pass) {
        for (uint32_t i = 0; pass && i < TT_DSV41_MHC_STREAMS; ++i) {
            mhc_at(8u + 4u * i);
            sfpu_mhc_normalize<4u>();
        }
        for (uint32_t j = 0; j < TT_DSV41_MHC_STREAMS; ++j) {
            mhc_at(8u + j);
            sfpu_mhc_normalize<16u>();
        }
    }
    TTI_SETC16(1u, 0u);
}

#if defined(TT_FW_PREFILL)
// A place's partials of a piece's rows in Dst, two Dst rows a row.
constexpr uint32_t hc_place_dst_rows = TT_DSV41_HC_PIECE_ROWS * TT_DSV41_HC_PARTIAL_BYTES / 64u;
static_assert(TT_DSV41_BLOCK_CHIPS * hc_place_dst_rows == 512u, "a piece's 8 places fill Dst's FP32 rows");

// The 8 places' partials of `pairs` pairs of rows from pair `first` on, place p's at Dst row p hc_place_dst_rows as
// unpacked, each word summed in place order over the first place's (sfpu_hc_place_sums).
static void hc_place_sums_math(uint32_t first, uint32_t pairs) {
    for (uint32_t v = first; v < first + pairs; ++v) {
        tensix_instruction(TT_OP_SETC16(1u, 4u * v)); // DEST_TARGET_REG_CFG_MATH_Offset
        sfpu_hc_place_sums<hc_place_dst_rows>();
    }
    TTI_SETC16(1u, 0u);
}
#endif

extern "C" void dsv41_mhc_mix_math_main() {
    trisc_thread_init();
    for (;;) {
        mhc_mix_math(*(const volatile TtDsv41MhcParams *)pcbuf_pop());
    }
}

TT_TRISC_ENTRY(dsv41_mhc_mix_math_start, dsv41_mhc_mix_math_main);

// TRISC1's work as BRISC hands it: DSV41_MATH_SUM, then y, the flags, the chunks and a row's ranks (group_sum_math); or
// DSV41_MATH_SITE, then
// a group's row count and each row's mix (mhc_row on the rows from Dst row 0, mhc_row_rows apart); or
// DSV41_MATH_HC_DOTS, then the rows (hc_dots_math); or DSV41_MATH_SITE_FOLD, then a group's row count (mhc_fold_y).
#define DSV41_MATH_SUM 1u
#define DSV41_MATH_SITE 2u
#define DSV41_MATH_HC_DOTS 3u
#define DSV41_MATH_HC_ROW_DOTS 4u
#define DSV41_MATH_MHC_MIX 5u
#define DSV41_MATH_ROUTER_SCORE 7u
#define DSV41_MATH_ROUTER_TOP6 8u
#define DSV41_MATH_ROUTER_REDUCE 9u
#define DSV41_MATH_SHARED 10u
#define DSV41_MATH_SITE_FOLD 11u
#define DSV41_MATH_ATTN 12u
#define DSV41_MATH_ATTN_VALUES 13u
#define DSV41_MATH_MERGE 14u
#define DSV41_MATH_KV_SQUARES 15u
#define DSV41_MATH_KV_ENTRY 16u
#define DSV41_MATH_ROW_SQUARES 17u
#define DSV41_MATH_SCAN 18u
#define DSV41_MATH_SCAN_SCORES 19u
#define DSV41_MATH_COMPRESS_POOL 20u
#define DSV41_MATH_COMPRESS_SCALE 21u
#define DSV41_MATH_COMPRESS_ENTRY 22u
#define DSV41_MATH_INDEX_NORM 23u
#define DSV41_MATH_INDEX_ENTRY 24u
#define DSV41_MATH_INDEX_PIECES 25u
#define DSV41_MATH_KTH 26u
// Engram's gate: DSV41_MATH_ENGRAM_SUMS, then the chunk's place in its row (engram_sums_math).
#define DSV41_MATH_ENGRAM_SUMS 27u
// q_norm's weights on a q_a job's rows: DSV41_MATH_Q_A_SPREAD (sfpu_dsv41_q_a_spread); DSV41_MATH_Q_A_WEIGHTS, then
// the Dst row of a tile's weights, which stay in the SFPU's LRegs for the DSV41_MATH_Q_A_WEIGHs after it, each then a
// first Dst row and its rows (q_a_weigh_math).
#define DSV41_MATH_Q_A_SPREAD 29u
#define DSV41_MATH_Q_A_WEIGHTS 30u
#define DSV41_MATH_Q_A_WEIGH 31u
// A ratio-2 compressor row's kv and gate times its scale (compress_weigh_math), the scale's bits after it.
#define DSV41_MATH_COMPRESS_WEIGH 32u
// The head's matmul: DSV41_MATH_LOGITS, then each load's bank tiles, groups of 8 rows and Dst half
// (logits_math), a pass's loads to a 0.
#define DSV41_MATH_LOGITS 33u
// The head's sampling: DSV41_MATH_SAMPLE, then each window's tiles, Dst half, first token and lanes
// (sample_window), a pass's windows to a 0.
#define DSV41_MATH_SAMPLE 34u
// The drafter's means: DSV41_MATH_MEANS, then a group's chunk count (mhc_means).
#define DSV41_MATH_MEANS 35u
// A draft step's head's Markov part: DSV41_MATH_MARKOV, then its loads as DSV41_MATH_LOGITS's (markov_math).
#define DSV41_MATH_MARKOV 36u
// The head's test pass of the sampling filters: DSV41_MATH_FILTER, then each window's tiles, Dst half, first token
// and lanes (filter_window), a pass's windows to a 0.
#define DSV41_MATH_FILTER 37u
#if TT_DSV41_LOWLAT
// An attention slot of one head group's rows (TtDsv41AttnJob's heads): DSV41_MATH_ATTN's words after it.
#define DSV41_MATH_ATTN_GROUP 38u
#endif
// A shared matmul's mode: its SwiGLU after, and Dst kept (a wo_b part's, from part q - 1's words) rather than
// cleared.
#define DSV41_SHARED_SWIGLU 1u
#define DSV41_SHARED_KEEP 2u
// With its SwiGLU: each row's hidden values then times the row's weight, FP32 after the rows' scales.
#define DSV41_SHARED_WEIGH 4u
// The mHC dots bench (TtDsv41MhcDotsJob): a group of hc_fn's rows from Dst row 0 (32 a row), the row's output streams
// at mhc_dots_h_row, the dots' lane partials and totals at mhc_dots_out_row (4 a dot), as sfpu_mhc_dots6 takes them.
constexpr uint32_t mhc_dots_h_row = 384u, mhc_dots_out_row = 416u, mhc_k_blocks = TT_DSV41_MHC_K / 64u;
static_assert(TT_DSV41_MHC_DOT_GROUP * mhc_k_blocks * 4u == mhc_dots_h_row &&
              mhc_dots_h_row + mhc_k_blocks * 4u <= mhc_dots_out_row &&
              mhc_dots_out_row + TT_DSV41_MHC_DOT_GROUP * 4u <= 512u &&
              TT_DSV41_MHC_DOTS % TT_DSV41_MHC_DOT_GROUP == 0u);

// The replay slots of sfpu_mhc_dots6_body's two groups of 6.
constexpr uint32_t mhc_dots_replay = sfpu_mhc_dots6_body_instruction_count;
static_assert(2u * mhc_dots_replay <= 32u && TT_DSV41_MHC_DOT_GROUP == 2u * 6u);

// Dots d.. d + 5 of the row: the 16 vectors, each a replay at its offset.
template<uint32_t d> static void mhc_dots6() {
    sfpu_mhc_dots6_zero();
    for (uint32_t v = 0; v < TT_DSV41_MHC_K / 32u; ++v) {
        tensix_instruction(TT_OP_SETC16(1u, 2u * v));
        TTI_REPLAY(d / 6u * mhc_dots_replay, mhc_dots_replay, 0u, 0u);
    }
    TTI_SETC16(1u, 0u);
    sfpu_mhc_dots6_store<d>();
}

// A summer's hc_fn dots (TtDsv41HcRowDotsJob), a slot at a time: its 6 rows of hc_fn from Dst row 0, a row's
// chunk of its streams at mhc_dots_h_row, and summer row r's 6 totals of the chunk, then its sum of squares, from
// hc_row_partials(r) (4 rows each). No Dst state is kept from one slot to the next.
constexpr uint32_t hc_row_partials(uint32_t r) {
    return mhc_dots_out_row + r * 4u * (TT_DSV41_HC_SLOT_DOTS + 1u);
}
static_assert(TT_DSV41_HC_SLOT_DOTS == 6u && hc_row_partials(TT_DSV41_SUMMER_ROWS) <= 512u);

// TRISC1's part of a summer row's chunk, its totals at Dst row `p`: 6 accumulators over the chunk's vectors
// (sfpu_mhc_dots6_body, recorded at replay slot 0 once TRISC1 starts), stored, and their totals; with `squares` the
// chunk's sum of squares after them.
template<uint32_t p> static void hc_row_dots_math(bool squares) {
    sfpu_mhc_dots6_zero();
    for (uint32_t v = 0; v < TT_DSV41_MHC_K / 32u; ++v) {
        tensix_instruction(TT_OP_SETC16(1u, 2u * v));
        TTI_REPLAY(0u, mhc_dots_replay, 0u, 0u);
    }
    TTI_SETC16(1u, 0u);
    sfpu_hc_dots6_store<p>();
    sfpu_hc_dot_total<p>();
    sfpu_hc_dot_total<p + 4u>();
    sfpu_hc_dot_total<p + 8u>();
    sfpu_hc_dot_total<p + 12u>();
    sfpu_hc_dot_total<p + 16u>();
    sfpu_hc_dot_total<p + 20u>();
    if (!squares) {
        return;
    }
    sfpu_hc_squares_zero();
    for (uint32_t v = 0; v < TT_DSV41_MHC_K / 32u; ++v) {
        tensix_instruction(TT_OP_SETC16(1u, 2u * v));
        sfpu_hc_squares_body();
    }
    TTI_SETC16(1u, 0u);
    sfpu_hc_squares_store<p + 24u>();
    sfpu_hc_dot_total<p + 24u>();
}

// The shared expert's gate/up MVMULs (TtDsv41SharedJob): for each K chunk and block, each tile against the block's
// two groups of 8 rows, into Dst row tile * TT_DSV41_SHARED_TILE_ROWS plus the block's 16 rows. AddrMods 1 (SrcB += 8)
// and 2 (SrcA += 16, SrcB back to 0) step them; the block's last flips SrcB and moves Dst on a block (3), the K
// chunk's last flips both and rewinds Dst (5).
static void shared_addrmods() {
    TTI_SETC16(13u, 0x0800u);
    TTI_SETC16(29u, 0x0000u);
    TTI_SETC16(14u, 0x4010u);
    TTI_SETC16(30u, 0x0000u);
    TTI_SETC16(15u, 0x8080u);
    TTI_SETC16(31u, TT_MVMUL_TILE_DIM);
    TTI_SETC16(17u, 0x8080u);
    TTI_SETC16(33u, 0x0400u);
}

template<bool last> [[gnu::always_inline]] static inline void shared_block_mvmuls() {
    constexpr uint32_t rows = TT_DSV41_SHARED_TILE_ROWS;
    static_assert(TT_DSV41_SHARED_TILES == 4u);
    TTI_MVMUL(0u, 0u, 1u, 0u);
    TTI_MVMUL(0u, 0u, 2u, 8u);
    TTI_MVMUL(0u, 0u, 1u, rows);
    TTI_MVMUL(0u, 0u, 2u, rows + 8u);
    TTI_MVMUL(0u, 0u, 1u, 2u * rows);
    TTI_MVMUL(0u, 0u, 2u, 2u * rows + 8u);
    TTI_MVMUL(0u, 0u, 1u, 3u * rows);
    if constexpr (last) {
        TTI_MVMUL(3u, 0u, 5u, 3u * rows + 8u);
    } else {
        TTI_MVMUL(2u, 0u, 3u, 3u * rows + 8u);
    }
}

// The SwiGLU of the gate and up of `rows` rows (sfpu_dsv41_shared_swiglu), each times its row's scale (FP32 a row at
// `scales`), each hidden chunk over its gate tile; with `weigh` each row's hidden values then times its weight (FP32
// a row after the scales, sfpu_npf_weigh).
static void shared_swiglu(uint32_t rows, uint32_t scales, bool weigh) {
    static_assert(TT_DSV41_SHARED_CHUNKS * TT_DSV41_SHARED_TILE_ROWS == 256u);
    TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);
    const volatile uint32_t *s = (const volatile uint32_t *)scales;
    for (uint32_t r = 0; r < rows; r += 4u) {
        tensix_instruction(TT_OP_SETC16(1u, r)); // DEST_TARGET_REG_CFG_MATH_Offset
        sfpu_dsv41_shared_scale(s[r], s[r + 1u], s[r + 2u], s[r + 3u]);
    }
    attn_constants(TT_DSV41_SWIGLU_LIMIT_BITS, TT_DSV41_SWIGLU_LIMIT_BITS | 0x80000000u, 0x3F317218u);
    for (uint32_t c = 0; c < TT_DSV41_SHARED_CHUNKS; ++c) {
        for (uint32_t r = 0; r < rows; r += 2u) {
            tensix_instruction(TT_OP_SETC16(1u, c * TT_DSV41_SHARED_TILE_ROWS + r)); // DEST_TARGET_REG_CFG_MATH_Offset
            sfpu_dsv41_shared_swiglu();
        }
    }
    for (uint32_t r = 0; weigh && r < rows; r += 4u) {
        tensix_instruction(TT_OP_SETC16(1u, r)); // DEST_TARGET_REG_CFG_MATH_Offset
        sfpu_npf_weigh(s[rows + r], s[rows + r + 1u], s[rows + r + 2u], s[rows + r + 3u]);
    }
    TTI_SETC16(1u, 0u);
    attn_constants_restore();
}

// TRISC1's part of the shared expert's matmul of `blocks` blocks over `k_chunks` K chunks: Dst cleared (unless `mode`
// keeps it), then every K chunk's blocks as BRISC's unpacks fill the sources, then their SwiGLU if `mode` has it (its
// rows' scales at `scales`); the AddrMods back as math_thread_init and ep32_addrmods leave them.
static void shared_math(uint32_t blocks, uint32_t k_chunks, uint32_t mode, uint32_t scales) {
    math_thread_init();
    shared_addrmods();
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    if (!(mode & DSV41_SHARED_KEEP)) {
        TTI_ZEROACC(3u, 0u, 0u, 0u, 0u);
    }
    for (uint32_t c = 0; c < k_chunks; ++c) {
        for (uint32_t b = 1u; b < blocks; ++b) {
            shared_block_mvmuls<false>();
        }
        shared_block_mvmuls<true>();
    }
    math_thread_init();
    ep32_addrmods();
    if (mode & DSV41_SHARED_SWIGLU) {
        shared_swiglu(blocks * TT_MVMUL_TILE_DIM, scales, mode & DSV41_SHARED_WEIGH);
    }
}

// The attention unit's ring of Dst slots, one a half (dsv41_attn_unit): attn_slots counts the slots written and not
// yet taken by TRISC2, attn_empty the halves free to write.
constexpr uint32_t attn_slots = 1u << 1; // The Tensix semaphores' masks.
constexpr uint32_t attn_empty = 1u << 2;

#if TT_DSV41_LOWLAT
// A span's MVMULs: each of the SrcA bank's `faces` faces against the span's `groups` groups of 8 heads, into Dst rows
// face * 8 groups + head from the math offset. AddrMods as shared_addrmods: 1 steps SrcB a group, 2 SrcA a face; the
// last (5) rewinds both and flips both.
template<uint32_t groups, uint32_t faces, bool grouped, uint32_t i = 0u>
#else
// A span's MVMULs: each of the SrcA bank's `faces` faces against the 8 groups of 8 heads, into Dst rows face * 64 +
// head from the math offset. AddrMods as shared_addrmods: 1 steps SrcB a group, 2 SrcA a face; the last (5) rewinds
// both and flips both.
template<uint32_t faces, bool grouped, uint32_t i = 0u>
#endif
[[gnu::always_inline]] static inline void dsv41_attn_span_mvmuls() {
#if TT_DSV41_LOWLAT
    constexpr uint32_t face = i / groups, group = i % groups;
    constexpr uint32_t dst = grouped ? (group * faces + face) * 8u : (face * groups + group) * 8u;
#else
    constexpr uint32_t groups = TT_DSV41_HEADS / 8u, face = i / groups, group = i % groups;
    constexpr uint32_t dst = grouped ? (group * faces + face) * 8u : face * TT_DSV41_HEADS + group * 8u;
#endif
    if constexpr (group + 1u < groups) {
        TTI_MVMUL(0u, 0u, 1u, dst);
    } else if (face + 1u < faces) {
        TTI_MVMUL(0u, 0u, 2u, dst);
    } else {
        TTI_MVMUL(3u, 0u, 5u, dst);
    }
    if constexpr (i + 1u < faces * groups) {
#if TT_DSV41_LOWLAT
        dsv41_attn_span_mvmuls<groups, faces, grouped, i + 1u>();
#else
        dsv41_attn_span_mvmuls<faces, grouped, i + 1u>();
#endif
    }
}

#if TT_DSV41_LOWLAT
template<uint32_t groups, bool grouped, uint32_t faces = 1u> static void dsv41_attn_spans(uint32_t spans, uint32_t n) {
#else
template<bool grouped, uint32_t faces = 1u> static void dsv41_attn_spans(uint32_t spans, uint32_t n) {
#endif
    if (n == faces) {
        for (uint32_t c = 0; c < spans; ++c) {
#if TT_DSV41_LOWLAT
            dsv41_attn_span_mvmuls<groups, faces, grouped>();
#else
            dsv41_attn_span_mvmuls<faces, grouped>();
#endif
        }
        return;
    }
    if constexpr (faces < TT_DSV41_SHARED_TILES) {
#if TT_DSV41_LOWLAT
        dsv41_attn_spans<groups, grouped, faces + 1u>(spans, n);
#else
        dsv41_attn_spans<grouped, faces + 1u>(spans, n);
#endif
    }
}

#if TT_DSV41_LOWLAT
// TRISC1's part of an attention slot (dsv41_attn_unpacks) of work `work`: once a half is free, the rows it writes in
// Dst half `half` cleared, then `spans` SrcB spans, each against a SrcA bank of `faces` faces, one LoFi phase, into
// rows [face][head] or, a values slot's, [group of 8 heads][face][head] (one group's the same either way); the slot
// counted once the matrix unit is done.
static void dsv41_attn_math(uint32_t spans, uint32_t faces, uint32_t half, uint32_t work) {
    constexpr uint32_t groups = TT_DSV41_HEADS / TT_DSV41_GROUP_HEADS;
    const uint32_t heads = work == DSV41_MATH_ATTN_GROUP ? TT_DSV41_GROUP_HEADS : TT_DSV41_HEADS;
#else
// TRISC1's part of an attention slot (dsv41_attn_unpacks): once a half is free, the rows it writes in Dst half `half`
// cleared, then `spans` SrcB spans, each against a SrcA bank of `faces` faces, one LoFi phase, into rows [face][head]
// or, `grouped`, [group of 8 heads][face][head]; the slot counted once the matrix unit is done.
static void dsv41_attn_math(uint32_t spans, uint32_t faces, uint32_t half, bool grouped) {
#endif
    math_thread_init();
    shared_addrmods();
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    TTI_SEMWAIT(STALL_MATH | STALL_SYNC, attn_empty, SEM_WHILE_ZERO);
    TTI_SEMGET(attn_empty);
    tensix_instruction(TT_OP_SETC16(1u, half * TT_DSV41_ATTN_HALF_ROWS)); // DEST_TARGET_REG_CFG_MATH_Offset
#if TT_DSV41_LOWLAT
    for (uint32_t face = 0; face < (faces * heads + 15u) / 16u; ++face) {
#else
    for (uint32_t face = 0; face < faces * TT_DSV41_HEADS / 16u; ++face) {
#endif
        tensix_instruction(TT_OP_ZEROACC(1u, 1u, 0u, 0u, face)); // 16 FP32 rows of the half
    }
#if TT_DSV41_LOWLAT
    if (work == DSV41_MATH_ATTN_GROUP) {
        dsv41_attn_spans<1u, false>(spans, faces);
    } else if (work == DSV41_MATH_ATTN_VALUES) {
        dsv41_attn_spans<groups, true>(spans, faces);
    } else {
        dsv41_attn_spans<groups, false>(spans, faces);
    }
#else
    grouped ? dsv41_attn_spans<true>(spans, faces) : dsv41_attn_spans<false>(spans, faces);
#endif
    TTI_STALLWAIT(STALL_SYNC, WAIT_FPU);
    TTI_SEMPOST(attn_slots);
    TTI_SETC16(1u, 0u);
    math_thread_init();
    ep32_addrmods();
}

// A scan bank's MVMULs (TtDsv41ScanJob): its two faces against the span's 8 groups of 8 pairs, into Dst rows [bank]
// [face][pair]. The last rewinds both counters and flips SrcA, keeping the span in SrcB for the second bank, which
// flips both.
template<uint32_t bank, uint32_t i = 0u> [[gnu::always_inline]] static inline void dsv41_scan_bank_mvmuls() {
    constexpr uint32_t groups = TT_DSV41_SCAN_PAIRS / 8u, face = i / groups, group = i % groups;
    constexpr uint32_t dst = (bank * TT_DSV41_INDEX_CHUNK_TILES + face) * TT_DSV41_SCAN_PAIRS + group * 8u;
    if constexpr (group + 1u < groups) {
        TTI_MVMUL(0u, 0u, 1u, dst);
    } else if (face + 1u < TT_DSV41_INDEX_CHUNK_TILES) {
        TTI_MVMUL(0u, 0u, 2u, dst);
    } else {
        TTI_MVMUL(bank ? 3u : 1u, 0u, 5u, dst);
    }
    if constexpr (i + 1u < TT_DSV41_INDEX_CHUNK_TILES * groups) {
        dsv41_scan_bank_mvmuls<bank, i + 1u>();
    }
}

// TRISC1's part of a scan slot (dsv41_scan_group): once Dst half `half` is free, its rows cleared, then each index
// chunk's span against the group's two key chunks, the slot counted once the matrix unit is done.
static void dsv41_scan_math(uint32_t half) {
    math_thread_init();
    shared_addrmods();
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    TTI_SEMWAIT(STALL_MATH | STALL_SYNC, attn_empty, SEM_WHILE_ZERO);
    TTI_SEMGET(attn_empty);
    tensix_instruction(TT_OP_SETC16(1u, half * TT_DSV41_ATTN_HALF_ROWS)); // DEST_TARGET_REG_CFG_MATH_Offset
    for (uint32_t rows = 0; rows < TT_DSV41_SCAN_SLOT_ROWS / 16u; ++rows) {
        tensix_instruction(TT_OP_ZEROACC(1u, 1u, 0u, 0u, rows)); // 16 FP32 rows of the half
    }
    for (uint32_t c = 0; c < TT_DSV41_INDEX_CHUNKS; ++c) {
        dsv41_scan_bank_mvmuls<0u>();
        dsv41_scan_bank_mvmuls<1u>();
    }
    TTI_STALLWAIT(STALL_SYNC, WAIT_FPU);
    TTI_SEMPOST(attn_slots);
    TTI_SETC16(1u, 0u);
    math_thread_init();
    ep32_addrmods();
}

// A scores face's MVMULs (TtDsv41ScanJob): its 4 pair chunks (SrcA += 16) against the span's weights (SrcB += 8)
// into Dst rows face * 8, LoFi then the low SrcA phase (AddrMods 4 and 7 rewind both and step or clear the fidelity);
// the last flips SrcA, or both after the span's last face.
template<uint32_t face> [[gnu::always_inline]] static inline void dsv41_scan_face_mvmuls(bool last) {
    constexpr uint32_t dst = face * 8u;
    TTI_MVMUL(0u, 0u, 3u, dst);
    TTI_MVMUL(0u, 0u, 3u, dst);
    TTI_MVMUL(0u, 0u, 3u, dst);
    TTI_MVMUL(0u, 0u, 4u, dst);
    TTI_MVMUL(0u, 0u, 3u, dst);
    TTI_MVMUL(0u, 0u, 3u, dst);
    TTI_MVMUL(0u, 0u, 3u, dst);
    if (last) {
        TTI_MVMUL(3u, 0u, 7u, dst);
    } else {
        TTI_MVMUL(1u, 0u, 7u, dst);
    }
}

// TRISC1's part of a scan's scores slot (dsv41_scan_scores): once Dst half `half` is free, its rows [face][8 rows]
// cleared, then each of `spans` spans' faces against its weights, kept in SrcB across them.
static void dsv41_scan_scores_math(uint32_t half, uint32_t spans) {
    static_assert(TT_DSV41_SCAN_FACES == 4u && TT_DSV41_SCAN_PAIR_CHUNKS == 4u && TT_DSV41_SCAN_SCORES_ROWS == 32u);
    math_thread_init();
    TTI_SETC16(15u, 0x0810u); // AddrMod3 AB: SrcA += 16, SrcB += 8
    TTI_SETC16(31u, 0x0000u); // AddrMod3 Dst: nop
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    TTI_SEMWAIT(STALL_MATH | STALL_SYNC, attn_empty, SEM_WHILE_ZERO);
    TTI_SEMGET(attn_empty);
    tensix_instruction(TT_OP_SETC16(1u, half * TT_DSV41_ATTN_HALF_ROWS)); // DEST_TARGET_REG_CFG_MATH_Offset
    TTI_ZEROACC(1u, 1u, 0u, 0u, 0u);
    TTI_ZEROACC(1u, 1u, 0u, 0u, 1u);
    for (uint32_t s = 0; s < spans; ++s) {
        dsv41_scan_face_mvmuls<0u>(false);
        dsv41_scan_face_mvmuls<1u>(false);
        dsv41_scan_face_mvmuls<2u>(false);
        dsv41_scan_face_mvmuls<3u>(true);
    }
    TTI_STALLWAIT(STALL_SYNC, WAIT_FPU);
    TTI_SEMPOST(attn_slots);
    TTI_SETC16(1u, 0u);
    math_thread_init();
    ep32_addrmods();
}

// The attention merger's semaphores (TtDsv41MergeJob, the Tensix semaphores' masks): the stats in Dst (BRISC to
// TRISC2), a partial's weights in L1 (TRISC2 to BRISC), the output packed (TRISC1 to TRISC2, for the packer), the folds
// done (TRISC1 to TRISC2, and to BRISC as SrcA's unpacks done), the sums' rows free (TRISC2 to BRISC), the inverse
// RoPE done (TRISC2 to TRISC1, for the output's pack).
constexpr uint32_t merge_stats = 1u << 1, merge_weights = 1u << 2, merge_packed = 1u << 3, merge_folded = 1u << 4;
constexpr uint32_t merge_sources = 1u << 5, merge_sums = 1u << 6, merge_roped = 1u << 7;
constexpr uint32_t merge_unroped_rows = (TT_DSV41_ATTN_CHUNKS - TT_DSV41_MERGE_ROPE_CHUNKS) * TT_DSV41_GROUP_HEADS;
constexpr uint32_t merge_banks = TT_DSV41_MERGE_ROWS / 64u;

// The merger's AddrMods: 5 steps SrcA a block, 6 clears it and steps SrcB a plane.
static void merge_addrmods() {
    ep32_addrmods();
    TTI_SETC16(17u, 0x0008u); // AddrMod 5 AB: SrcA += 8
    TTI_SETC16(18u, 0x0880u); // AddrMod 6 AB: SrcA cleared, SrcB += 8
}

// A SrcA bank's ELWMULs of a plane in a fidelity phase but its last: blocks k = 0 to 6 of 8 rows (a chunk's 8 heads)
// times the plane's weights (SrcB row h head h's, column 0 broadcast) into Dst rows 8 k from the math offset, so that
// a block accumulated into comes back 8 ELWMULs on (tt-isa-documentation Dst.md: at least 6).
template<uint32_t k = 0u> [[gnu::always_inline]] static inline void merge_elwmuls() {
    TTI_ELWMUL(0u, 0u, 1u, 5u, 8u * k);
    if constexpr (k + 2u < 8u) {
        merge_elwmuls<k + 1u>();
    }
}

// TRISC1's part of a merge (the merge before's output packed): the accumulator cleared; each partial's SrcA banks (8
// chunks each) times its SrcB planes, two phases a bank (AddrMod 4 rewinds both for phase 1, 7 ends the bank),
// SrcA released each bank and SrcB with the partial's last; the folds told to TRISC2 and BRISC once the matrix unit is
// done; the output packed to `output`, its last chunks once TRISC2 has made their inverse RoPE, TRISC2 told.
static void dsv41_merge_math(uint32_t partials, uint32_t output) {
    constexpr uint32_t last = 8u * 7u;
    math_thread_init();
    merge_addrmods();
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    for (uint32_t face = 0; face < TT_DSV41_MERGE_ROWS / 16u; ++face) {
        tensix_instruction(TT_OP_ZEROACC(1u, 1u, 0u, 0u, face)); // 16 FP32 rows
    }
    for (uint32_t u = 0; u < partials; ++u) {
        for (uint32_t b = 0; b < merge_banks; ++b) {
            tensix_instruction(TT_OP_SETC16(1u, 64u * b)); // DEST_TARGET_REG_CFG_MATH_Offset
            merge_elwmuls();
            TTI_ELWMUL(0u, 0u, 1u, 6u, last);
            merge_elwmuls();
            TTI_ELWMUL(0u, 0u, 1u, 4u, last);
            merge_elwmuls();
            TTI_ELWMUL(0u, 0u, 1u, 6u, last);
            merge_elwmuls();
            if (b + 1u < merge_banks) {
                TTI_ELWMUL(1u, 0u, 1u, 7u, last);
            } else {
                TTI_ELWMUL(3u, 0u, 1u, 7u, last);
            }
        }
    }
    TTI_STALLWAIT(STALL_SYNC, WAIT_FPU);
    TTI_SEMPOST(merge_folded);
    TTI_SEMPOST(merge_sources);
    TTI_SETC16(1u, 0u);
    math_thread_init();
    ep32_addrmods();
    set_pack_output_base_pipelined(output);
    pack_bfp_datums_pipelined(TT_DSV41_MERGE_ROWS * TT_MVMUL_TILE_DIM);
    pack_dst_quads_open(0u, merge_unroped_rows);
    TTI_SEMWAIT(STALL_THCON | STALL_PACK | STALL_SYNC, merge_roped, SEM_WHILE_ZERO);
    TTI_SEMGET(merge_roped);
    pack_dst_quads(merge_unroped_rows, TT_DSV41_MERGE_ROWS - merge_unroped_rows);
    TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
    TTI_SEMPOST(merge_packed);
}

// A window entry's Dst rows (dsv41_kv_entry): the kv (then the entry) from 0, chunk c at row c, kv_norm's
// weights from kv_weight_row (as sfpu_dsv41_kv_scale takes them), the RoPE chunks' rows from kv_rope_row and the sum of
// squares at kv_total_row.
constexpr uint32_t kv_weight_row = 32u, kv_rope_row = 64u, kv_total_row = 68u;
static_assert(kv_weight_row == TT_DSV41_ATTN_CHUNKS && kv_rope_row == 2u * TT_DSV41_ATTN_CHUNKS &&
              kv_total_row == kv_rope_row + TT_DSV41_MERGE_ROPE_CHUNKS);

// TRISC1: the kv's sum of squares (as proxy_rms_partial adds them) in every lane of kv_total_row's even half.
static void kv_squares_math() {
    sfpu_dsv41_kv_squares_zero();
    for (uint32_t row = 0; row < TT_DSV41_ATTN_CHUNKS; row += 4u) {
        sfpu_dsv41_kv_squares(row);
    }
    sfpu_squares_total_body<kv_total_row>();
}

// The compressor's Dst rows (dsv41_compress) past a window entry's: the pair's second row's kv and both
// rows' gate scores, as sfpu_dsv41_compress_pool takes them.
constexpr uint32_t compress_kv1_row = 96u, compress_gate0_row = 128u, compress_gate1_row = 160u;
static_assert(kv_total_row < compress_kv1_row && compress_kv1_row + TT_DSV41_ATTN_CHUNKS <= compress_gate0_row &&
              compress_gate0_row + TT_DSV41_ATTN_CHUNKS == compress_gate1_row);

// `max` the larger and `min` the smaller (sign-magnitude) of the two.
template<uint32_t min, uint32_t max> [[gnu::always_inline]] static inline void dsv41_scan_order() {
    TTI_SFPSWAP(0u, min, max, 9u);
    TTI_SFPNOP;
}

// LReg 4, every lane: its row's largest of LRegs 4 and 5, the magnitudes of a quad of rows' halves (LRegs 5 and 7
// clobbered).
[[gnu::always_inline]] static inline void sfpu_rows_largest() {
    TTI_SFPSWAP(0u, 5u, 4u, 9u);
    TTI_SFPSHFT2(0u, 4u, 7u, 3u);
    TTI_SFPSWAP(0u, 7u, 4u, 9u);
    TTI_SFPSHFT2(0u, 4u, 7u, 3u);
    TTI_SFPSHFT2(0u, 7u, 7u, 3u);
    TTI_SFPSWAP(0u, 7u, 4u, 9u);
    TTI_SFPSHFT2(0u, 4u, 7u, 3u);
    TTI_SFPSHFT2(0u, 7u, 7u, 3u);
    TTI_SFPSHFT2(0u, 7u, 7u, 3u);
    TTI_SFPSHFT2(0u, 7u, 7u, 3u);
    TTI_SFPSWAP(0u, 7u, 4u, 9u);
}

// TRISC1's SFPU: the quad of rows at the math offset, each rounded to the grid of `bits` magnitude bits under its
// largest magnitude's exponent E (multiples of 2^(E - 126 - bits), ties to even, at most 2^bits - 1 of them), which the
// packer's BFP8 rounding and a truncation to those bits keep: BFP4's 3, or the 5 a multiplier phase keeps. With LReg 6
// at 1.5: C = 1.5 * 2^(E - 103 - bits) puts |x| + C on the grid, and C's raw bits + 2^bits - 1 bound it. SFPSWAP and
// SFPSHFT2 stall the next instruction themselves, so there are no NOPs.
template<uint32_t bits> [[gnu::always_inline]] static inline void bfp_round_quad() {
    static_assert(bits >= 1u && bits <= 7u);
    TTI_SFPLOAD(0u, 3u, 0u, 0u);
    TTI_SFPLOAD(1u, 3u, 0u, 2u);
    TTI_SFPABS(0u, 0u, 4u, 1u);
    TTI_SFPABS(0u, 1u, 5u, 1u);
    sfpu_rows_largest();
    TTI_SFPMULI((127u + 24u - bits) << 7, 4u, 0u); // 2^(24 - bits): E + 24 - bits
    TTI_SFPABS(0u, 0u, 2u, 1u);
    TTI_SFPABS(0u, 1u, 3u, 1u);
    TTI_SFPSETEXP(0u, 6u, 4u, 2u);
    TTI_SFPIADD((1u << bits) - 1u, 4u, 5u, 5u);
    TTI_SFPADD(10u, 2u, 4u, 2u, 0u);
    TTI_SFPADD(10u, 3u, 4u, 3u, 0u);
    TTI_SFPMOV(0u, 5u, 7u, 0u);
    TTI_SFPSWAP(0u, 7u, 2u, 1u);
    TTI_SFPSWAP(0u, 5u, 3u, 1u);
    TTI_SFPADD(10u, 2u, 4u, 2u, 2u);
    TTI_SFPADD(10u, 3u, 4u, 3u, 2u);
    TTI_SFPSETSGN(0u, 2u, 0u, 0u);
    TTI_SFPSETSGN(0u, 3u, 1u, 0u);
    TTI_SFPSTORE(0u, 3u, 0u, 0u);
    TTI_SFPSTORE(1u, 3u, 0u, 2u);
}

// TRISC1: `rows` Dst rows from `first` on their grids of `bits` magnitude bits (bfp_round_quad).
template<uint32_t bits> static void bfp_round_rows(uint32_t first, uint32_t rows) {
    TTI_SFPLOADI(6u, 0u, 0x3FC0u);
    for (uint32_t row = first; row < first + rows; row += 4u) {
        tensix_instruction(TT_OP_SETC16(1u, row)); // DEST_TARGET_REG_CFG_MATH_Offset
        bfp_round_quad<bits>();
    }
    TTI_SETC16(1u, 0u);
}

// A half of window_round_quad's rows (LReg `half`, the columns at Dst address 2 * half), stored: C = 1.5 with the
// exponent of the larger of |x| * 2^(24 - bits) and LReg 4, |x| + C - C bounded by LReg 5. |x| takes a low bit first,
// so a tie rounds up. The NOPs are measured: without the first (an SFPSWAP two instructions after the add whose result
// it reads) 7 of 10 C512 step lines mismatched, without the second (an SFPSETSGN right after one) 5 of 10, none at
// C128.
template<uint32_t half> [[gnu::always_inline]] static inline void window_round_half() {
    TTI_SFPABS(0u, half, 2u, 1u);
    TTI_SFPABS(0u, half, 3u, 1u);
    TTI_SFPMULI((127u + 24u - TT_DSV41_WINDOW_ENTRY_BITS) << 7, 3u, 0u);
    TTI_SFPLOADI(7u, 2u, 1u);
    TTI_SFPOR(0u, 7u, 2u, 0u);
    TTI_SFPMOV(0u, 4u, 7u, 0u);
    TTI_SFPSWAP(0u, 7u, 3u, 9u);
    TTI_SFPSETEXP(0u, 6u, 3u, 2u);
    TTI_SFPADD(10u, 2u, 3u, 2u, 0u);
    TTI_SFPMOV(0u, 5u, 7u, 0u);
    TTI_SFPNOP;
    TTI_SFPSWAP(0u, 7u, 2u, 1u);
    TTI_SFPADD(10u, 2u, 3u, 2u, 2u);
    TTI_SFPNOP;
    TTI_SFPSETSGN(0u, 2u, half, 0u);
    TTI_SFPSTORE(half, 3u, 0u, 2u * half);
}

// TRISC1's SFPU: the quad of rows at the math offset as a window entry's BFP8 holds them, each datum rounded once
// (ties away from zero) to TT_DSV41_WINDOW_ENTRY_BITS significant bits, the bits a multiplier phase reads, or to
// BFP8's 7 magnitude bits under its row's largest magnitude's exponent E where that grid is coarser; a datum that
// would round to 2^(E - 126) keeps the largest of those bits under E. The converter's rule for a class one phase
// reads (requant.cpp's pack_bfp_section_rule at {2, false, bits}). LReg 6 at 1.5.
[[gnu::always_inline]] static inline void window_round_quad() {
    constexpr uint32_t bits = TT_DSV41_WINDOW_ENTRY_BITS;
    static_assert(bits >= 1u && bits <= 7u);
    TTI_SFPLOAD(0u, 3u, 0u, 0u);
    TTI_SFPLOAD(1u, 3u, 0u, 2u);
    TTI_SFPABS(0u, 0u, 4u, 1u);
    TTI_SFPABS(0u, 1u, 5u, 1u);
    sfpu_rows_largest();
    TTI_SFPMULI((127u + 24u - bits) << 7, 4u, 0u);
    TTI_SFPMOV(0u, 4u, 5u, 0u);
    TTI_SFPSETEXP(0u, 6u, 5u, 2u);
    TTI_SFPIADD((1u << bits) - 1u, 5u, 5u, 5u);
    TTI_SFPMULI((127u + bits - 7u) << 7, 4u, 0u); // BFP8's grid under E
    window_round_half<0u>();
    window_round_half<1u>();
}

// TRISC1: a window entry's TT_DSV41_ATTN_CHUNKS Dst rows from 0 as its BFP8 holds them (window_round_quad).
static void window_round_rows() {
    TTI_SFPLOADI(6u, 0u, 0x3FC0u);
    for (uint32_t row = 0; row < TT_DSV41_ATTN_CHUNKS; row += 4u) {
        tensix_instruction(TT_OP_SETC16(1u, row)); // DEST_TARGET_REG_CFG_MATH_Offset
        window_round_quad();
    }
    TTI_SETC16(1u, 0u);
}

// TRISC1: the kv times the norm's scale (`r_bits`) and its weights, its RoPE chunks rotated, then every chunk as the
// window entry's BFP8 holds it (window_round_rows).
static void kv_entry_math(uint32_t r_bits) {
    static_assert(TT_DSV41_MERGE_ROPE_CHUNKS == 4u, "one quad of rows");
    load_bits32_to_lreg<7u>(r_bits);
    for (uint32_t row = 0; row < TT_DSV41_ATTN_CHUNKS; row += 4u) {
        sfpu_dsv41_kv_scale(row);
    }
    sfpu_dsv41_kv_rope<TT_DSV41_ATTN_CHUNKS - TT_DSV41_MERGE_ROPE_CHUNKS, kv_rope_row>();
    window_round_rows();
}

// TRISC1: the pair's pool over the kv rows (sfpu_dsv41_compress_pool).
static void compress_pool_math() {
    for (uint32_t row = 0; row < TT_DSV41_ATTN_CHUNKS; row += 4u) {
        sfpu_dsv41_compress_pool(row);
    }
}

// TRISC1: the entry times the norm's scale (`r_bits`) and its weights, rounded to BF16 (the latent).
static void compress_scale_math(uint32_t r_bits) {
    load_bits32_to_lreg<7u>(r_bits);
    for (uint32_t row = 0; row < TT_DSV41_ATTN_CHUNKS; row += 4u) {
        sfpu_dsv41_compress_scale(row, kv_weight_row + row);
    }
}

// TRISC1: the latent's RoPE chunks rotated, then every chunk on its BFP4 grid (the main KV entry).
static void compress_entry_math() {
    sfpu_dsv41_kv_rope<TT_DSV41_ATTN_CHUNKS - TT_DSV41_MERGE_ROPE_CHUNKS, kv_rope_row>();
    bfp_round_rows<3u>(0u, TT_DSV41_ATTN_CHUNKS);
}

// The index keys' Dst rows (dsv41_compress_index), for the most rows a user has: key k's chunks at rows 8k
// on, k_norm's weights past the last key's (once), key k's sum of squares at index_total_row + 4k and its RoPE rows at
// index_rope_row + 4k.
constexpr uint32_t index_key_rows = TT_DSV41_INDEX_DIM / TT_MVMUL_TILE_DIM,
                   index_weight_row = TT_DSV41_MAX_USER_ROWS * index_key_rows, index_total_row = kv_total_row,
                   index_rope_row = compress_kv1_row;
static_assert(index_key_rows == 8u && index_weight_row + index_key_rows <= index_total_row &&
              index_total_row + 4u * TT_DSV41_MAX_USER_ROWS <= index_rope_row);

// TRISC1: key k's sum of squares.
template<uint32_t k> static void index_squares() {
    sfpu_dsv41_kv_squares_zero();
    sfpu_dsv41_kv_squares(k * index_key_rows);
    sfpu_dsv41_kv_squares(k * index_key_rows + 4u);
    sfpu_squares_total_body<index_total_row + 4u * k>();
}

// TRISC1: the first `keys` keys' sums of squares.
static void index_norm_math(uint32_t keys) {
    static_assert(TT_DSV41_MAX_USER_ROWS == 6u);
    index_squares<0u>();
    if (keys > 1u) {
        index_squares<1u>();
    }
    if (keys > 2u) {
        index_squares<2u>();
    }
    if (keys > 3u) {
        index_squares<3u>();
    }
    if (keys > 4u) {
        index_squares<4u>();
    }
    if (keys > 5u) {
        index_squares<5u>();
    }
}

// TRISC1: key k times its norm's scale (`r_bits`) and k_norm's weights, rounded to BF16, its RoPE chunks rotated.
template<uint32_t k> static void index_key(uint32_t r_bits) {
    load_bits32_to_lreg<7u>(r_bits);
    sfpu_dsv41_compress_scale(k * index_key_rows, index_weight_row);
    sfpu_dsv41_compress_scale(k * index_key_rows + 4u, index_weight_row + 4u);
    sfpu_dsv41_kv_rope<k * index_key_rows + 4u, index_rope_row + 4u * k>();
}

// TRISC1: the first `keys` keys' scales from BRISC, then each of their rows on its BFP4 grid.
static void index_entry_math(uint32_t keys) {
    static_assert(TT_DSV41_MAX_USER_ROWS == 6u);
    uint32_t r[TT_DSV41_MAX_USER_ROWS] = {};
    for (uint32_t k = 0; k < keys; ++k) {
        r[k] = pcbuf_pop();
    }
    index_key<0u>(r[0]);
    if (keys > 1u) {
        index_key<1u>(r[1]);
    }
    if (keys > 2u) {
        index_key<2u>(r[2]);
    }
    if (keys > 3u) {
        index_key<3u>(r[3]);
    }
    if (keys > 4u) {
        index_key<4u>(r[4]);
    }
    if (keys > 5u) {
        index_key<5u>(r[5]);
    }
    bfp_round_rows<3u>(0u, keys * index_key_rows);
}

// TRISC1: each of `rows` q_a rows' sum of squares over its job's `chunks` chunks (chunk c's from Dst row
// TT_DSV41_SHARED_TILE_ROWS c, as shared_pack_chunks packs them) in every lane of the row's even half at its chunk 0
// row.
static void row_squares_math(uint32_t rows, uint32_t chunks) {
    for (uint32_t r = 0; r < rows; r += 4u) {
        sfpu_dsv41_row_squares_zero();
        for (uint32_t c = 0; c < chunks; ++c) {
            sfpu_dsv41_row_squares(c * TT_DSV41_SHARED_TILE_ROWS + r);
        }
        sfpu_dsv41_row_squares_store(r);
    }
}

// TRISC1: `rows` q_a rows from Dst row `first` times their tile's q_norm weights, in place. The weights are in LRegs 6
// and 7 (DSV41_MATH_Q_A_WEIGHTS left them there, sfpu_dsv41_q_a_weights).
static void q_a_weigh_math(uint32_t first, uint32_t rows) {
    for (uint32_t r = 0; r < rows; r += 4u) {
        tensix_instruction(TT_OP_SETC16(1u, first + r)); // DEST_TARGET_REG_CFG_MATH_Offset
        sfpu_dsv41_q_a_weigh();
    }
    TTI_SETC16(1u, 0u);
}

// TRISC1: the compressor's row in Dst (its kv at compress_kv1_row, its gate at compress_gate1_row) times its scale
// `s_bits`, in place.
static void compress_weigh_math(uint32_t s_bits) {
    load_bits32_to_lreg<6u>(s_bits);
    load_bits32_to_lreg<7u>(s_bits);
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
    q_a_weigh_math(compress_kv1_row, TT_DSV41_ATTN_CHUNKS);
    q_a_weigh_math(compress_gate1_row, TT_DSV41_ATTN_CHUNKS);
}

// The SFPU k-th (TtDsv41KthJob): `count` keys in Dst from row 0, a TT_DSV41_KTH_GROUP at a time (16 rows, 8 vectors of
// 32 lanes). A first pass makes them sign-magnitude bits (which SFPGT compares): order keys rewritten
// (dsv41_order_bits), FP32 bits as they are, and the lanes at or past `count` (whatever the unpack read there) the
// least, 0xFFFFFFFF; it takes their largest on the way. Then LRegs 4-7 hold the state: the key T built from the top bit
// down, the bit tried, the candidate's bits, k - 1; LRegs 0-3 are scratch. A round counts the keys above T | (bit - 1):
// at least k sets the bit. With `bits` rounds T keeps the order key's top bits (the rest 0), at most the k-th largest.
// Out from kth_out_row (8 rows, packed as TT_DSV41_KTH_OUT bytes): T (an order key) at word 0, minus the keys above it
// at word 1, the largest's bits at word 64.
constexpr uint32_t kth_out_row = 16u * TT_DSV41_KTH_KEYS / TT_DSV41_KTH_GROUP;
constexpr uint32_t kth_group_vectors = 8u;
static_assert(TT_DSV41_KTH_GROUP == 32u * kth_group_vectors && TT_DSV41_KTH_OUT == 8u * 64u);

// The vector's Dst row offset in its group: 4 rows, their even or odd columns.
constexpr uint32_t kth_vector_row(uint32_t v) {
    return 4u * (v / 2u) + 2u * (v % 2u);
}

// With CC enabled, LReg 0 the sign-magnitude bits of the order key in LReg 2 (LReg 3 holding 0x7FFFFFFF); the flags
// left set.
[[gnu::always_inline]] static inline void kth_order_bits() {
    TTI_SFPNOT(0u, 2u, 0u, 0u);
    TTI_SFPSETCC(0u, 2u, 0u, 0u);
    TTI_SFPMOV(0u, 2u, 0u, 0u);
    TTI_SFPAND(0u, 3u, 0u, 0u);
    TTI_SFPENCC(3u, 0u, 0u, 10u);
}

// With CC enabled (flags set), the vector's keys as bits (`order`: order keys), its lanes past the count the least
// (`masked`: LReg 6 minus the group's keys; a lane's key in its group is 2 lane (LReg 15) plus the vector's offset),
// the largest so far in LReg 4. LReg 7 holds 0xFFFFFFFF.
template<uint32_t v, bool order, bool masked> [[gnu::always_inline]] static inline void kth_prepare() {
    TTI_SFPLOAD(2u, 4u, 0u, kth_vector_row(v));
    if constexpr (order) {
        kth_order_bits();
    } else {
        TTI_SFPMOV(0u, 2u, 0u, 0u);
    }
    if constexpr (masked) {
        TTI_SFPIADD(64u * (v / 2u) + v % 2u, 15u, 1u, 5u);
        TTI_SFPIADD(0u, 6u, 1u, 8u);
        TTI_SFPMOV(0u, 7u, 0u, 0u);
        TTI_SFPENCC(3u, 0u, 0u, 10u);
    }
    TTI_SFPSTORE(0u, 4u, 0u, kth_vector_row(v));
    TTI_SFPSWAP(0u, 4u, 0u, 1u);
    if constexpr (v + 1u < kth_group_vectors) {
        kth_prepare<v + 1u, order, masked>();
    }
}

template<bool order> static void kth_prepare_groups(uint32_t count) {
    const uint32_t groups = (count + TT_DSV41_KTH_GROUP - 1u) / TT_DSV41_KTH_GROUP;
    load_bits32_to_lreg<6u>(uint32_t(-int32_t(count - (groups - 1u) * TT_DSV41_KTH_GROUP)));
    for (uint32_t g = 0; g + 1u < groups; ++g) {
        tensix_instruction(TT_OP_SETC16(1u, 16u * g)); // DEST_TARGET_REG_CFG_MATH_Offset
        kth_prepare<0u, order, false>();
    }
    tensix_instruction(TT_OP_SETC16(1u, 16u * (groups - 1u)));
    kth_prepare<0u, order, true>();
    TTI_SETC16(1u, 0u);
}

// LReg 1 lane-wise minus the count of the keys above LReg 6 in half a group (8 Dst rows), recorded at the replay
// buffer's end, past dsv41_math_main's mHC dots body.
constexpr uint32_t kth_half_vectors = kth_group_vectors / 2u, kth_half_body = 3u * kth_half_vectors;
constexpr uint32_t kth_replay = 32u - kth_half_body;
static_assert(mhc_dots_replay <= kth_replay);
template<uint32_t v> [[gnu::always_inline]] static inline void kth_count_half() {
    TTI_SFPLOAD(0u, 4u, 0u, kth_vector_row(v));
    TTI_SFPGT(0u, 6u, 0u, 8u);
    TTI_SFPIADD(0u, 0u, 1u, 4u);
    if constexpr (v + 1u < kth_half_vectors) {
        kth_count_half<v + 1u>();
    }
}

// LReg 0, every lane, the sum (`max` false) or the largest (true) of LReg 1's 32 lanes (LRegs 1-3 clobbered; LRegs 4-7
// kept, through two SFPTRANSPs).
template<bool max> static void kth_lanes() {
    const auto combine = [](uint32_t from, uint32_t into) {
        if constexpr (max) {
            TTI_SFPSWAP(0u, into, from, 1u);
        } else {
            TTI_SFPIADD(0u, from, into, 4u);
        }
    };
    for (uint32_t rotations = 1u; rotations < 8u; rotations *= 2u) {
        TTI_SFPSHFT2(0u, 1u, 2u, 3u);
        for (uint32_t r = 1u; r < rotations; ++r) {
            TTI_SFPSHFT2(0u, 2u, 2u, 3u);
        }
        combine(2u, 1u);
    }
    // Each row's lanes hold its row's; LReg i takes row i to every row, and they are combined.
    TTI_SFPMOV(0u, 1u, 0u, 0u);
    TTI_SFPMOV(0u, 1u, 2u, 0u);
    TTI_SFPMOV(0u, 1u, 3u, 0u);
    TTI_SFPTRANSP(0u, 0u, 0u, 0u);
    combine(1u, 0u);
    combine(2u, 0u);
    combine(3u, 0u);
    TTI_SFPMOV(0u, 0u, 1u, 0u);
    TTI_SFPMOV(0u, 0u, 2u, 0u);
    TTI_SFPMOV(0u, 0u, 3u, 0u);
    TTI_SFPTRANSP(0u, 0u, 0u, 0u);
}

// LReg 0, every lane, minus the count of the keys above the order key in LReg 2 (LRegs 1-3 clobbered; LRegs 4-5 and 7
// kept).
static void kth_count_above(uint32_t groups) {
    load_bits32_to_lreg<3u>(0x7FFFFFFFu);
    TTI_SFPENCC(3u, 0u, 0u, 10u);
    kth_order_bits();
    TTI_SFPENCC(0u, 0u, 0u, 10u);
    TTI_SFPMOV(0u, 0u, 6u, 0u);
    TTI_SFPLOADI(1u, 2u, 0u);
    for (uint32_t h = 0; h < 2u * groups; ++h) {
        tensix_instruction(TT_OP_SETC16(1u, 8u * h)); // DEST_TARGET_REG_CFG_MATH_Offset
        TTI_REPLAY(kth_replay, kth_half_body, 0u, 0u);
    }
    TTI_SETC16(1u, 0u);
    kth_lanes<false>();
}

// The half group's count is recorded with Exec set (once, harmlessly, before the first pass): loading the replay
// buffer with Exec clear from fused .ttinsn sequences, as a loop's second pass issues them, is undefined
// (tt-isa-documentation BlackholeA0/TensixTile/BabyRISCV/PushTensixInstruction.md).
static void kth_math(uint32_t k, uint32_t count, uint32_t bits, bool order) {
    const uint32_t groups = (count + TT_DSV41_KTH_GROUP - 1u) / TT_DSV41_KTH_GROUP;
    // The Dst RWC as the MVMULs before left it (the scan's) would offset every SFPLOAD, and lanes an SFPU routine
    // before left disabled would keep their old values.
    TTI_SETC16(1u, 0u);
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
    TTI_SFPENCC(0u, 0u, 0u, 10u);
    TTI_REPLAY(kth_replay, kth_half_body, 1u, 1u);
    kth_count_half<0u>();
    load_bits32_to_lreg<3u>(0x7FFFFFFFu);
    load_bits32_to_lreg<7u>(0xFFFFFFFFu);
    TTI_SFPMOV(0u, 7u, 4u, 0u);
    TTI_SFPENCC(3u, 0u, 0u, 10u);
    if (order) {
        kth_prepare_groups<true>(count);
    } else {
        kth_prepare_groups<false>(count);
    }
    TTI_SFPENCC(0u, 0u, 0u, 10u);
    TTI_SFPMOV(0u, 4u, 1u, 0u);
    kth_lanes<true>();
    TTI_SFPSTORE(0u, 4u, 0u, kth_out_row + 4u);
    TTI_SFPLOADI(4u, 2u, 0u);
    load_bits32_to_lreg<5u>(0x80000000u);
    load_bits32_to_lreg<7u>(k - 1u);
    for (uint32_t bit = 0; bit < bits; ++bit) {
        TTI_SFPIADD(0xFFFu, 5u, 2u, 5u);
        TTI_SFPOR(0u, 4u, 2u, 0u);
        kth_count_above(groups);
        TTI_SFPENCC(3u, 0u, 0u, 10u);
        TTI_SFPIADD(0u, 7u, 0u, 0u);
        TTI_SFPOR(0u, 5u, 4u, 0u);
        TTI_SFPENCC(0u, 0u, 0u, 10u);
        TTI_SFPSHFT(0xFFFu, 0u, 5u, 1u);
    }
    TTI_SFPMOV(0u, 4u, 2u, 0u);
    kth_count_above(groups);
    TTI_SFPSTORE(4u, 4u, 0u, kth_out_row);
    TTI_SFPSTORE(0u, 4u, 0u, kth_out_row + 2u);
}

// Engram's gate on a summer (TtDsv41EngramGateJob), FP32 Dst rows as the sfpu_engram kernels take them: a row's
// chunk of its 4 streams from row 0 (8 rows a stream), of its keys from engram_key_row and of the gate weights from
// engram_w_row and the lane partials of the row's sums from engram_sums_row (4 rows a sum).
constexpr uint32_t engram_key_row = 32u, engram_w_row = 64u, engram_sums_row = 96u;
constexpr uint32_t engram_chunk_rows = TT_DSV41_MHC_K / 16u;
static_assert(engram_key_row == engram_chunk_rows && engram_w_row == 2u * engram_chunk_rows &&
              engram_sums_row == 3u * engram_chunk_rows);
// A chunk's place in its row: the first zeroes the partials, the last totals them.
constexpr uint32_t engram_first = 1u, engram_last = 2u;

// TRISC1's part of a chunk of a row's sums: each stream's into its lane partials, and after the row's last chunk each
// sum's total in every lane of its partial's even half.
static void engram_sums_math(uint32_t at) {
    if (at & engram_first) {
        sfpu_engram_sums_zero();
    }
    sfpu_engram_sums<0u>();
    sfpu_engram_sums<1u>();
    sfpu_engram_sums<2u>();
    sfpu_engram_sums<3u>();
    if (!(at & engram_last)) {
        return;
    }
    for (uint32_t q = 0; q < TT_DSV41_ENGRAM_SUM_WORDS; ++q) {
        tensix_instruction(TT_OP_SETC16(1u, 4u * q)); // DEST_TARGET_REG_CFG_MATH_Offset
        sfpu_hc_dot_total<engram_sums_row>();
    }
    TTI_SETC16(1u, 0u);
}

#if !defined(TT_FW_PREFILL)
static void logits_math(uint32_t tiles, uint32_t groups, uint32_t half);
static void markov_math(uint32_t tiles, uint32_t groups, uint32_t half);
static void sample_window(uint32_t tiles, uint32_t half, uint32_t first, uint32_t lanes);
static void filter_window(uint32_t tiles, uint32_t half, uint32_t first, uint32_t lanes);
#endif

extern "C" void dsv41_math_main() {
    trisc_thread_init();
    TTI_REPLAY(0u, mhc_dots_replay, 0u, 1u);
    sfpu_mhc_dots6_body<0u>();
    for (;;) {
        const uint32_t work = pcbuf_pop();
        if (work == DSV41_MATH_SUM) {
            const uint32_t y = pcbuf_pop();
            const volatile uint32_t *flags = (const volatile uint32_t *)pcbuf_pop();
            const uint32_t chunks = pcbuf_pop();
            const uint32_t ranks = pcbuf_pop();
            FENCE(); // The flags' weights landed off the NoC since this thread read the pass before's.
            if (ranks == TT_DSV41_DRAFT_TOP_K) {
                group_sum_math<TT_DSV41_DRAFT_TOP_K>(y, flags, chunks);
                continue;
            }
#if TT_DSV41_LOWLAT
            // An unrouted launch's rows, and the pairs image's idle chip's (dsv41_sum_top_k).
            if (ranks == 0u) {
                group_sum_math<0u>(y, flags, chunks);
                continue;
            }
#endif
            group_sum_math<TT_DSV41_TOP_K>(y, flags, chunks);
            continue;
        }
        if (work == DSV41_MATH_HC_DOTS) {
            hc_dots_math<TT_DSV41_HC_PLANES>(pcbuf_pop());
            continue;
        }
        if (work == DSV41_MATH_HC_ROW_DOTS) {
            const uint32_t step = pcbuf_pop();
            const bool squares = step >> 8;
#if defined(TT_FW_PAIRS)
            // A summer of the pairs image holds one row (dsv41_moe_runs): its first row's instance alone.
            hc_row_dots_math<hc_row_partials(0u)>(squares);
#else
            const uint32_t row = step & 0xFFu;
            static_assert(TT_DSV41_SUMMER_ROWS == 3u);
            if (row == 0u) {
                hc_row_dots_math<hc_row_partials(0u)>(squares);
            } else if (row == 1u) {
                hc_row_dots_math<hc_row_partials(1u)>(squares);
            } else {
                hc_row_dots_math<hc_row_partials(2u)>(squares);
            }
#endif
            continue;
        }
        if (work == DSV41_MATH_MHC_MIX) {
            mhc_mix_math(*(const volatile TtDsv41MhcParams *)pcbuf_pop());
            continue;
        }
        if (work == DSV41_MATH_ROUTER_TOP6) {
            router_top6_math();
            continue;
        }
        if (work == DSV41_MATH_KTH) {
            const uint32_t k = pcbuf_pop(), count = pcbuf_pop(), bits = pcbuf_pop();
            kth_math(k, count, bits, pcbuf_pop() != 0u);
            continue;
        }
        if (work == DSV41_MATH_ROUTER_REDUCE) {
            router_scales_math();
            router_score_math();
            tensix_instruction(TT_OP_SETC16(1u, router_biased_row)); // DEST_TARGET_REG_CFG_MATH_Offset
            router_top6_math();
            router_candidates_math();
            TTI_SETC16(1u, 0u);
            continue;
        }
        if (work == DSV41_MATH_ROUTER_SCORE) {
            router_score_math();
            continue;
        }
        if (work == DSV41_MATH_SITE_FOLD) {
            mhc_fold_y(pcbuf_pop());
            continue;
        }
        if (work == DSV41_MATH_MEANS) {
            mhc_means(pcbuf_pop());
            continue;
        }
#if TT_DSV41_LOWLAT
        if (work == DSV41_MATH_ATTN || work == DSV41_MATH_ATTN_VALUES || work == DSV41_MATH_ATTN_GROUP) {
#else
        if (work == DSV41_MATH_ATTN || work == DSV41_MATH_ATTN_VALUES) {
#endif
            const uint32_t spans = pcbuf_pop(), faces = pcbuf_pop();
#if TT_DSV41_LOWLAT
            dsv41_attn_math(spans, faces, pcbuf_pop(), work);
#else
            dsv41_attn_math(spans, faces, pcbuf_pop(), work == DSV41_MATH_ATTN_VALUES);
#endif
            continue;
        }
        if (work == DSV41_MATH_SCAN) {
            dsv41_scan_math(pcbuf_pop());
            continue;
        }
        if (work == DSV41_MATH_SCAN_SCORES) {
            const uint32_t half = pcbuf_pop();
            dsv41_scan_scores_math(half, pcbuf_pop());
            continue;
        }
        if (work == DSV41_MATH_MERGE) {
            const uint32_t partials = pcbuf_pop();
            dsv41_merge_math(partials, pcbuf_pop());
            continue;
        }
        if (work == DSV41_MATH_KV_SQUARES) {
            kv_squares_math();
            continue;
        }
        if (work == DSV41_MATH_KV_ENTRY) {
            kv_entry_math(pcbuf_pop());
            continue;
        }
        if (work == DSV41_MATH_COMPRESS_WEIGH) {
            compress_weigh_math(pcbuf_pop());
            continue;
        }
        if (work == DSV41_MATH_COMPRESS_POOL) {
            compress_pool_math();
            continue;
        }
        if (work == DSV41_MATH_COMPRESS_SCALE) {
            compress_scale_math(pcbuf_pop());
            continue;
        }
        if (work == DSV41_MATH_COMPRESS_ENTRY) {
            compress_entry_math();
            continue;
        }
        if (work == DSV41_MATH_INDEX_PIECES) {
            const uint32_t rows = pcbuf_pop();
            TTI_SETC16(1u, 0u);
            TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
            for (uint32_t t = 0; t < TT_DSV41_SHARED_TILES; ++t) {
                bfp_round_rows<3u>(t * TT_DSV41_SHARED_TILE_ROWS, rows);
            }
            continue;
        }
        if (work == DSV41_MATH_INDEX_NORM) {
            index_norm_math(pcbuf_pop());
            continue;
        }
        if (work == DSV41_MATH_INDEX_ENTRY) {
            index_entry_math(pcbuf_pop());
            continue;
        }
        if (work == DSV41_MATH_ROW_SQUARES) {
            const uint32_t rows = pcbuf_pop();
            row_squares_math(rows, pcbuf_pop());
            continue;
        }
        if (work == DSV41_MATH_Q_A_SPREAD) {
            sfpu_dsv41_q_a_spread();
            continue;
        }
        if (work == DSV41_MATH_Q_A_WEIGHTS) {
            sfpu_dsv41_q_a_weights(pcbuf_pop());
            continue;
        }
        if (work == DSV41_MATH_Q_A_WEIGH) {
            const uint32_t first = pcbuf_pop();
            q_a_weigh_math(first, pcbuf_pop());
            continue;
        }
        if (work == DSV41_MATH_SHARED) {
            const uint32_t blocks = pcbuf_pop(), k_chunks = pcbuf_pop(), mode = pcbuf_pop();
            shared_math(blocks, k_chunks, mode, pcbuf_pop());
            continue;
        }
        if (work == DSV41_MATH_ENGRAM_SUMS) {
            engram_sums_math(pcbuf_pop());
            continue;
        }
#if !defined(TT_FW_PREFILL)
        if (work == DSV41_MATH_LOGITS) {
            for (uint32_t tiles = pcbuf_pop(); tiles != 0u; tiles = pcbuf_pop()) {
                const uint32_t groups = pcbuf_pop();
                logits_math(tiles, groups, pcbuf_pop());
            }
            continue;
        }
        if (work == DSV41_MATH_MARKOV) {
            for (uint32_t tiles = pcbuf_pop(); tiles != 0u; tiles = pcbuf_pop()) {
                const uint32_t groups = pcbuf_pop();
                markov_math(tiles, groups, pcbuf_pop());
            }
            continue;
        }
        if (work == DSV41_MATH_SAMPLE) {
            for (uint32_t tiles = pcbuf_pop(); tiles != 0u; tiles = pcbuf_pop()) {
                const uint32_t half = pcbuf_pop(), first = pcbuf_pop();
                sample_window(tiles, half, first, pcbuf_pop());
            }
            continue;
        }
        if (work == DSV41_MATH_FILTER) {
            for (uint32_t tiles = pcbuf_pop(); tiles != 0u; tiles = pcbuf_pop()) {
                const uint32_t half = pcbuf_pop(), first = pcbuf_pop();
                filter_window(tiles, half, first, pcbuf_pop());
            }
            continue;
        }
#endif
        const uint32_t n = pcbuf_pop();
        // BRISC stores a row's mix between this thread's reads of it, on an Engram pass within a few sites: past the
        // L0 data cache.
        FENCE();
        for (uint32_t r = 0; r < n; ++r) {
            mhc_row(r * mhc_row_rows, *(const volatile TtDsv41MhcMix *)pcbuf_pop());
        }
        TTI_SETC16(1u, 0u);
    }
}

TT_TRISC_ENTRY(dsv41_math_start, dsv41_math_main);

// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// DeepSeek V4.1 Flash's summers and reducers, BRISC's side: a member's sums of its rows, their sites, the hc mix
// and Engram's adds, and its reduce of the router's pieces; with them the checks of the job they run in
// (dsv41_moe_runs). Included by dsv41_fw.cpp after the math thread's kernels, which they hand TRISC1.

// The ranks' chunk at Z of rank `rank` at W into the next SrcA bank.
static void group_unpack_rank(uint32_t rank) {
    tensix_instruction(TT_OP_SETADC(1u, 0u, 3u, rank));
    TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
}

// The packer on FP32 Dst rows as they are, 64 B a row: a group's sum, a site's x times its weight, the drafter's
// means. One copy: its callers are member code.
[[gnu::noinline]] static void pack_f32_rows_config() {
    math_pack_config(DataFormat::BF16, DataFormat::BF16, DataFormat::FP32, true);
    pack_config(true, true, false);
    pack_source_y_stride(64u);
}

// The group's sum of its ranks at `ranks` ([rank][row][TT_DSV41_SLICE] BF16, the shared expert's first) into y at `y`
// (FP32) with its rows' routing weights, the second words of the flags at `flags` ([row][rank], FP32), the chunks that
// hold its first `rows` rows, each row's first `top_k` ranks (dsv41_slot_top_k).
static void group_sum(uint32_t ranks, uint32_t y, uint32_t flags, uint32_t rows, uint32_t top_k) {
    const uint32_t chunks = (rows * TT_DSV41_SLICE + 511u) / 512u;
    unpack0_config(DataFormat::BF16, 16u, 16u, group_blocks, false, false);
    unpack0_destination(16u);
    unpack_bf16_to_srca_bounds<512u>();
    TTI_SETADC(1u, 1u, 1u, 0u);
    set_base_cfg(L1Base::Unpack0, ranks);
    pack_f32_rows_config();
    PHYS_WR32(PC_BUF(1u), DSV41_MATH_SUM);
    PHYS_WR32(PC_BUF(1u), y);
    PHYS_WR32(PC_BUF(1u), flags);
    PHYS_WR32(PC_BUF(1u), chunks);
    PHYS_WR32(PC_BUF(1u), top_k);
    for (uint32_t c = 0; c < chunks; ++c) {
        const uint32_t half = c % 2u * group_half_rows;
        tensix_instruction(TT_OP_SETADC(1u, 0u, 2u, 2u * c));
        group_unpack_rank(0u);
        TTI_SEMWAIT(STALL_MATH | STALL_SYNC, group_full_halves, SEM_WHILE_MAX);
        for (uint32_t k = 0; k <= top_k; ++k) {
            if (k < top_k) {
                group_unpack_rank(k + 1u);
            }
            for (uint32_t r = 0; r < group_rank_rows; r += 8u) {
                tensix_instruction(TT_OP_MOVA2D(0u, r, 0u, 2u, half + k * group_rank_rows + r));
            }
            TTI_CLEARDVALID(1u, 0u);
        }
        TTI_STALLWAIT(STALL_SYNC, WAIT_FPU);
        TTI_SEMPOST(group_full_halves);
    }
    tensix_instruction(TT_OP_SETADC(1u, 0u, 3u, 0u));
    pcbuf_wait_idle(1u);
    wait_tensix(WAIT_PACK | WAIT_UNPACK0);
    TTI_SETADCXX(1u, 63u, 0u);
    TTI_SETADC(1u, 0u, 2u, 0u);
    pack_source_y_stride(0u);
}

// The first `rows` rows' values at `values` (FP32, [row][TT_DSV41_SLICE]) rounded to their BFP8 slices at `slices`, as
// `packed` rows' (the rows past `rows` whatever Dst holds). It leaves the packer's source Y stride zero, as the matmuls
// take it.
static void group_pack_bfp8(uint32_t values, uint32_t slices, uint32_t rows, uint32_t packed) {
    setup_f32_sfpu<DataFormat::BF16>();
    set_base_cfg(L1Base::Unpack0, values);
    unpack_f32_to_dst_blocks(0u, rows * TT_DSV41_SLICE / 64u, 0u);
    pack_bfp8_config(packed * TT_DSV41_SLICE);
    TTI_STALLWAIT(STALL_PACK, WAIT_UNPACK0);
    pack_source_y_stride(32u);
    set_base_cfg(L1Base::Pack, slices);
    pack_dst_quads(0u, packed * TT_DSV41_SLICE / 16u);
    wait_tensix(WAIT_PACK);
    pack_source_y_stride(0u);
    TTI_SETADCXX(1u, 63u, 0u);
    TTI_SETADC(1u, 0u, 2u, 0u);
}

// The streams of a site pass's `n` chunks from `first` (BF16, the chunks from `streams`) through SrcA into their
// rows' Dst rows, a chunk's unpack ahead of the moves of the one before.
static void site_unpack_streams(uint32_t streams, uint32_t first, uint32_t n) {
    constexpr uint32_t chunk_rows = TT_DSV41_MHC_STREAMS * TT_DSV41_MHC_COLS / 16u, chunk_blocks = chunk_rows / 16u;
    static_assert(chunk_rows == offsetof(TtDsv41MhcRow, y) / 64u &&
                      TT_DSV41_SUMMER_ROWS * TT_DSV41_SITE_CHUNKS * chunk_blocks <= 256u,
                  "a block index in the unpacker's Z");
    unpack0_config(DataFormat::BF16, 16u, 16u, 0u, false, false);
    unpack0_destination(16u);
    unpack_bf16_to_srca_bounds<chunk_rows * 16u>();
    TTI_SETADC(1u, 1u, 1u, 0u);
    set_base_cfg(L1Base::Unpack0, streams);
    unpack_bf16_to_srca_block(first * chunk_blocks);
    for (uint32_t i = 0; i < n; ++i) {
        if (i + 1u < n) {
            unpack_bf16_to_srca_block((first + i + 1u) * chunk_blocks);
        }
        for (uint32_t r = 0; r < chunk_rows; r += 8u) {
            tensix_instruction(TT_OP_MOVA2D(0u, r, 0u, 2u, i * mhc_row_rows + r));
        }
        TTI_CLEARDVALID(1u, 0u);
    }
    wait_tensix(WAIT_UNPACK0);
    unpack0_config(DataFormat::FP32, 64u, 1u, 0u, false, true);
    unpack0_destination(64u);
}

#if defined(TT_FW_PREFILL) && !defined(TT_FW_UNIT_ROWS)
// Whether the chip's dot members make the sites' partials (TtDsv41HcDotsLine): no slot is broadcast then, and a
// summer takes none, sends no partials of a site's dots and gives no credit.
static bool hc_dot_members() {
    return ((const volatile TtDsv41HcDotsLine *)TT_DSV41_HC_DOTS_LINE_ADDR)->count != 0u;
}

// Summer row i's sum of squares of the streams its site has just left: the row's chunks' totals as packed
// (TT_DSV41_MOE_SUM_STREAM_SQUARES_ADDR, a Dst row a chunk, the total its first word) added in chunk order, as
// dsv41_sum_squares adds x's, into the row's flag in the stage, where it stays until the row's write-back sends the
// flag (hc_dot_flags).
static void hc_dot_squares_stage(uint32_t i) {
    const volatile float *totals = (const volatile float *)TT_DSV41_MOE_SUM_STREAM_SQUARES_ADDR;
    float sum = totals[0];
    for (uint32_t c = 1; c < TT_DSV41_SITE_CHUNKS; ++c) {
        sum += totals[c * 16u];
    }
    ((volatile TtDsv41HcDotFlag *)TT_DSV41_HC_DOT_FLAG_STAGE_ADDR)[i].squares = std::bit_cast<uint32_t>(sum);
}

// The summer's first `rows` rows' squares words in the stage with no sum (TT_DSV41_HC_DOT_NO_SQUARES), with dot
// members: at its launch's start (sum_record_begin) and once a write-back's flags are acknowledged (hc_dot_flags). A
// row's flag then carries a sum only if a site of this summer has run since.
static void hc_dot_squares_none(uint32_t rows) {
    volatile TtDsv41HcDotFlag *flags = (volatile TtDsv41HcDotFlag *)TT_DSV41_HC_DOT_FLAG_STAGE_ADDR;
    for (uint32_t i = 0; hc_dot_members() && i < rows; ++i) {
        flags[i].squares = TT_DSV41_HC_DOT_NO_SQUARES;
    }
}
#else
constexpr bool hc_dot_members() {
    return false;
}
[[maybe_unused]] static void hc_dot_squares_stage(uint32_t) {}
[[maybe_unused]] static void hc_dot_squares_none(uint32_t) {}
#endif

// Site `site` on the summer's `rows` rows (TtDsv41MoeJob): each row's 5 chunks of 128 columns, mhc_group a Dst pass,
// its streams (BF16) and y in (FP32; the attention's its wo_b chain 0's, and chain 1's over the output rows and added
// in by DSV41_MATH_SITE_FOLD: a pass is a row, its chain 1 at TT_DSV41_MOE_SUM_WO_B_ADDR, and `chain_row`(r)
// pulls row r's there once the row before is unpacked), its streams
// and x times the site's norm weight out (the x over y). A pass's unpacks of each input go from one base, by block, and
// its packs run back to back, the streams' then y's, then with `squares` each chunk's total of x's squares
// (TT_DSV41_MOE_SUM_SQUARES_ADDR). With dot members each chunk's total of the streams' squares follows, and the row's
// sum of them goes to its flag's stage (hc_dot_squares_stage).
template<typename ChainRow> static void summer_site(uint32_t site, uint32_t rows, bool squares, ChainRow chain_row) {
    constexpr uint32_t chunk_blocks = TT_DSV41_MHC_COLS / 64u;
    constexpr uint32_t stream_blocks = TT_DSV41_MHC_STREAMS * chunk_blocks, slice_blocks = TT_DSV41_SLICE / 64u;
    constexpr uint32_t y_row = stream_blocks * 4u, weight_row = y_row + chunk_blocks * 4u;
    static_assert(y_row == mhc_y_row, "the attention fold adds into y's Dst rows");
    static_assert(offsetof(TtDsv41MhcRow, y) == stream_blocks * 256u && weight_row == mhc_in_blocks * 4u &&
                  offsetof(TtDsv41MhcOut, xw) == stream_blocks * 256u);
    const auto y_addr = [](uint32_t q) {
        return TT_DSV41_MOE_SUM_Y_ADDR +
               (q / TT_DSV41_SITE_CHUNKS * slice_blocks + q % TT_DSV41_SITE_CHUNKS * chunk_blocks) * 256u;
    };
    static_assert(mhc_group == TT_DSV41_SITE_CHUNKS);
    const uint32_t chunks = rows * TT_DSV41_SITE_CHUNKS;
    const bool dots = hc_dot_members();
    setup_f32_sfpu<DataFormat::FP32>();
    for (uint32_t first = 0; first < chunks; first += mhc_group) {
        const uint32_t n = chunks - first < mhc_group ? chunks - first : mhc_group;
        site_unpack_streams(TT_DSV41_MOE_SUM_STREAMS_ADDR, first, n);
        set_base_cfg(L1Base::Unpack0, TT_DSV41_MOE_SUM_Y_ADDR);
        for (uint32_t i = 0; i < n; ++i) {
            unpack_f32_to_dst_blocks((y_addr(first + i) - TT_DSV41_MOE_SUM_Y_ADDR) / 256u, chunk_blocks,
                                     i * mhc_row_rows + y_row);
        }
        wait_tensix(WAIT_UNPACK0);
        if (site == TT_DSV41_SITE_ATTENTION) {
            noc_wait_reads(NOC0_BASE, DSV41_SHARED_X_ID);
            set_base_cfg(L1Base::Unpack0, TT_DSV41_MOE_SUM_WO_B_ADDR);
            for (uint32_t i = 0; i < n; ++i) {
                unpack_f32_to_dst_blocks(i * chunk_blocks, chunk_blocks, i * mhc_row_rows + mhc_out_row);
            }
            wait_tensix(WAIT_UNPACK0);
            if (first + n < chunks) {
                chain_row(first / TT_DSV41_SITE_CHUNKS + 1u);
            }
        }
        set_base_cfg(L1Base::Unpack0, TT_DSV41_MOE_SUM_NORMS_ADDR + site * TT_DSV41_SLICE * 4u);
        for (uint32_t i = 0; i < n; ++i) {
            unpack_f32_to_dst_blocks((first + i) % TT_DSV41_SITE_CHUNKS * chunk_blocks, chunk_blocks,
                                     i * mhc_row_rows + weight_row);
        }
        wait_tensix(WAIT_UNPACK0 | WAIT_FPU);
        math_pack_config(DataFormat::BF16, DataFormat::BF16, DataFormat::BF16, true);
        pack_config(true, false, false);
        pack_source_y_stride(32u);
        if (site == TT_DSV41_SITE_ATTENTION) {
            PHYS_WR32(PC_BUF(1u), DSV41_MATH_SITE_FOLD);
            PHYS_WR32(PC_BUF(1u), n);
        }
        PHYS_WR32(PC_BUF(1u), DSV41_MATH_SITE);
        PHYS_WR32(PC_BUF(1u), n);
        for (uint32_t i = 0; i < n; ++i) {
            PHYS_WR32(PC_BUF(1u), dsv41_sum_mix((first + i) / TT_DSV41_SITE_CHUNKS, site));
        }
        pcbuf_wait_idle(1u);
        TTI_STALLWAIT(STALL_PACK, WAIT_SFPU);
        for (uint32_t i = 0; i < n; ++i) {
            set_pack_output_base_pipelined(
                dsv41_sum_streams((first + i) / TT_DSV41_SITE_CHUNKS, (first + i) % TT_DSV41_SITE_CHUNKS));
            pack_dst_quads(i * mhc_row_rows + mhc_out_row, stream_blocks * 4u);
        }
        wait_tensix(WAIT_PACK);
        pack_f32_rows_config();
        for (uint32_t i = 0; i < n; ++i) {
            set_pack_output_base_pipelined(y_addr(first + i));
            pack_dst_quads(i * mhc_row_rows + mhc_out_row + stream_blocks * 4u, chunk_blocks * 4u);
        }
        for (uint32_t i = 0; squares && i < n; ++i) {
            set_pack_output_base_pipelined(TT_DSV41_MOE_SUM_SQUARES_ADDR + (first + i) * 64u);
            pack_dst_row(i * mhc_row_rows + mhc_out_row + offsetof(TtDsv41MhcOut, xsq) / 64u);
        }
        for (uint32_t i = 0; dots && i < n; ++i) {
            set_pack_output_base_pipelined(TT_DSV41_MOE_SUM_STREAM_SQUARES_ADDR + i * 64u);
            pack_dst_row(i * mhc_row_rows + mhc_out_row + offsetof(TtDsv41MhcOut, hsq) / 64u);
        }
        wait_tensix(WAIT_PACK);
        if (dots) {
            hc_dot_squares_stage(first / TT_DSV41_SITE_CHUNKS);
        }
    }
    pack_source_y_stride(0u);
}

struct HcRows {
    uint32_t first, rows, place, column_rows;
};

static HcRows dsv41_hc_rows(const volatile TtDsv41MoeJob &job) {
#if TT_DSV41_LOWLAT
    const uint32_t block_rows = dsv41_job_block_rows(job);
#else
    const uint32_t block_rows = dsv41_block_rows(job.users);
#endif
    return {dsv41_summer_first(job.sum_index, block_rows, job.summer_count),
            dsv41_summer_rows(job.sum_index, block_rows, job.summer_count), job.places[job.chip] % TT_DSV41_BLOCK_CHIPS,
#if TT_DSV41_LOWLAT
            dsv41_job_column_rows(job)};
#else
            dsv41_owner_column_rows(job.users)};
#endif
}

// A summer's writes of its group (dsv41_sum), on NoC 0 under a transaction of their own.
#define DSV41_SUM_ID 15u
static_assert(DSV41_SUM_ID >= TT_DSV41_MOE_FLIGHT);

// The summer's slices [i, i + n) of its `packed` (block rows from `row`, in one owner group) into that group at their
// column owner (its groups at `groups`, dsv41_owner_group's layout), then their flags (TT_DSV41_SUM_FLAGS_STAGE) into
// its flags at `flags` (dsv41_owner_column_flag's), the exponents realigned through `stage`.
static void dsv41_sum_run(const volatile TtDsv41MoeJob &job, uint32_t local, uint32_t row, uint32_t i, uint32_t n,
                          uint32_t packed, uint32_t stage, uint32_t groups, uint32_t flags) {
#if TT_DSV41_LOWLAT
    const uint32_t column_rows = dsv41_job_column_rows(job), slices = TT_DSV41_MOE_SUM_RANKS_ADDR;
#else
    const uint32_t column_rows = dsv41_owner_column_rows(job.users), slices = TT_DSV41_MOE_SUM_RANKS_ADDR;
#endif
    const uint32_t owner = job.owner_coord[row / column_rows], column_row = row % column_rows;
    const uint32_t group = groups + column_row / TT_DSV41_GROUP_ROWS * TT_DSV41_GROUP_SLICE_BYTES,
                   at = column_row % TT_DSV41_GROUP_ROWS;
    dsv41_write_aligned(NOC0_BASE, local, owner, group + at * TT_DSV41_SLICE_EXPONENTS,
                        slices + i * TT_DSV41_SLICE_EXPONENTS, n * TT_DSV41_SLICE_EXPONENTS, stage, DSV41_SUM_ID);
    noc_write_ordered(NOC0_BASE, local, owner, group + TT_DSV41_GROUP_VALUES / 16u + at * TT_DSV41_SLICE,
                      slices + packed * TT_DSV41_SLICE_EXPONENTS + i * TT_DSV41_SLICE, n * TT_DSV41_SLICE,
                      DSV41_SUM_ID);
    noc_write_ordered(NOC0_BASE, local, owner, flags + column_row * TT_EP32_FLAG_STRIDE,
                      TT_DSV41_SUM_FLAGS_STAGE + 16u * i, 16u * n, DSV41_SUM_ID);
}

// The summer's `rows` rows from `first` (their BFP8 slices `packed` rows' at TT_DSV41_MOE_SUM_RANKS_ADDR, their flags
// staged) to their column owners' groups at `groups` and flags at `flags`, a run each owner group.
static void dsv41_sum_columns(const volatile TtDsv41MoeJob &job, uint32_t local, uint32_t first, uint32_t rows,
                              uint32_t packed, uint32_t groups, uint32_t flags) {
    settle(TT_DSV41_SUM_FLAGS_STAGE + 16u * (rows - 1u));
    for (uint32_t i = 0, run = 0; i < rows; ++run) {
        const uint32_t to_group_end = TT_DSV41_GROUP_ROWS - (first + i) % TT_DSV41_GROUP_ROWS;
        const uint32_t n = rows - i < to_group_end ? rows - i : to_group_end;
        dsv41_sum_run(job, local, first + i, i, n, packed, TT_DSV41_SUM_EXPONENTS_STAGE + run * 3u * 64u, groups,
                      flags);
        i += n;
    }
}

// A block row's y into `out` ([TT_DSV41_SLICE] of `value` bytes, BF16 or FP32) from the column jobs of its span `at`, a
// half or a wave (their coords at `jobs`, span h's job d at h span_jobs + d), each job's tiles from its y of span h at
// y + h span_stride ([tile][row][16] of the span's rows, as out's), under DSV41_SHARED_X_ID.
static void dsv41_sum_pull_row(uint32_t jobs, uint32_t span_jobs, uint32_t y, uint32_t span_stride,
                               const Dsv41SpanRow &at, uint32_t out, uint32_t value) {
    const volatile uint16_t *coords = (const volatile uint16_t *)jobs;
    const uint32_t local = noc_local_coord(NOC0_BASE);
    for (uint32_t d = 0; d < TT_DSV41_SUM_DOWN_JOBS; ++d) {
        for (uint32_t t = 0; t < TT_DSV41_SHARED_TILES; ++t) {
            noc_read(NOC0_BASE, local, coords[at.span * span_jobs + d],
                     y + at.span * span_stride + (t * at.rows + at.row) * 16u * value,
                     out + (d * TT_DSV41_SHARED_TILES + t) * 16u * value, 16u * value, DSV41_SHARED_X_ID);
        }
    }
}

// The y of the summer's `rows` rows from `first` into `out` ([row][TT_DSV41_SLICE]), each from its span's jobs (the
// shared expert's span of its pair) by dsv41_sum_pull_row.
static void dsv41_sum_pull_y(uint32_t jobs, uint32_t span_jobs, uint32_t y, uint32_t span_stride, uint32_t first,
                             uint32_t rows, uint32_t out, uint32_t value) {
    for (uint32_t i = 0; i < rows; ++i) {
        dsv41_sum_pull_row(jobs, span_jobs, y, span_stride, dsv41_row_in_span(dsv41_job_shape, first + i),
                           out + i * TT_DSV41_SLICE * value, value);
    }
    noc_wait_reads(NOC0_BASE, DSV41_SHARED_X_ID);
}

// Block row `row`'s wo_b chain c's words of its wave, in the wave's slot, into `out`, by dsv41_sum_pull_row.
static void dsv41_sum_pull_wo_b(uint32_t c, uint32_t row, uint32_t out) {
    const Dsv41SpanRow at = dsv41_row_in_wave(dsv41_job_shape, row);
    dsv41_sum_pull_row(TT_DSV41_MOE_WO_BS_ADDR + c * TT_DSV41_WO_B_JOBS * 2u, 0u, dsv41_part_words(0u),
                       TT_DSV41_PART_WORDS_BYTES, {dsv41_wave_slot(dsv41_job_shape, at.span), at.row, at.rows}, out,
                       4u);
}

// The down members of the summer's rows' spans of the shared expert (TT_DSV41_MOE_SHARED_DOWNS_ADDR), and what their
// words show once their y of `layer` is out: the rows' pair's wave's nonce of each span, none before the first's.
struct SumDowns {
    const volatile uint16_t *coords;
    uint32_t count, wave;
};
static SumDowns dsv41_sum_downs(const volatile TtDsv41MoeJob &job, const HcRows &s, uint32_t layer) {
    constexpr uint32_t jobs = TT_DSV41_SHARED_DOWN_JOBS;
    const Dsv41Shape &shape = dsv41_job_shape;
    const uint32_t h0 = dsv41_row_in_span(shape, s.first).span,
                   spans = dsv41_row_in_span(shape, s.first + s.rows - 1u).span + 1u - h0;
    return {(const volatile uint16_t *)TT_DSV41_MOE_SHARED_DOWNS_ADDR + h0 * jobs, spans * jobs,
            dsv41_job_wave(job, layer, dsv41_span_wave(shape, dsv41_row_pair(shape, s.first), h0))};
}

// The summer's rows' y from their spans' down jobs into TT_DSV41_MOE_SUM_SHARED_ADDR.
static void dsv41_sum_shared_pull(const HcRows &s) {
    dsv41_sum_pull_y(TT_DSV41_MOE_SHARED_DOWNS_ADDR, TT_DSV41_SUM_DOWN_JOBS, TT_DSV41_MOE_DOWN_Y_ADDR, 0u, s.first,
                     s.rows, TT_DSV41_MOE_SUM_SHARED_ADDR, 2u);
}

// The shared expert's y of the summer's rows into TT_DSV41_MOE_SUM_SHARED_ADDR, once the down members of
// their spans show `layer`'s waves (dsv41_sum_downs), reading strips meanwhile.
static void dsv41_sum_shared(const volatile TtDsv41MoeJob &job, ByteRing &r, const HcRows &s, uint32_t layer) {
    const SumDowns d = dsv41_sum_downs(job, s, layer);
    noc_wait_accepted(NOC0_BASE, NOC_WRITE_BUF);
    while (!noc_writes_sent(NOC0_BASE, DSV41_SUM_ID)) {
    }
    bool polling = false;
    while (!dsv41_words_ready(
        d.count, 1u, [&](uint32_t i) { return uint32_t(d.coords[i]); }, dsv41_shared_word(TT_DSV41_SHARED_DOWN),
        TT_DSV41_SUM_DOWNS_STAGE, DSV41_SHARED_POLL_ID, d.wave, polling)) {
        byte_ring_pump(r);
    }
    dsv41_sum_shared_pull(s);
}

// Whether the summer's rows lie in a pair before the layer's last (pairs in time): the pair's down jobs run in
// the window and its y is taken there (dsv41_sum_shared_early), where the last pair's is taken at the next pass's sum.
static bool dsv41_sum_early(const volatile TtDsv41MoeJob &job) {
    return dsv41_row_pair(dsv41_job_shape, dsv41_hc_rows(job).first) + 1u < dsv41_job_shape.pairs;
}

// A summer's profile words of pass `pass` (TT_DSV41_MOE_SUM_PROFILE_ADDR): its ranks in, summed, x_attn out, the
// attention in, its site done, and its rows out; then on a pass of the drafter's means, those out (over an Engram
// pass's first stamp: the model's modules add on other passes).
static volatile uint32_t *dsv41_sum_stamps(uint32_t pass) {
    return (volatile uint32_t *)(TT_DSV41_MOE_SUM_PROFILE_ADDR + pass % TT_DSV41_SUM_PROFILE_PASSES * 32u);
}

// Summer row i's slice's sum of squares of the x its last site collapsed: its chunks' totals
// (TT_DSV41_MOE_SUM_SQUARES_ADDR) in chunk order.
static float dsv41_sum_squares(uint32_t i) {
    const volatile float *squares = (const volatile float *)TT_DSV41_MOE_SUM_SQUARES_ADDR;
    float sum = squares[i * TT_DSV41_SITE_CHUNKS * 16u];
    for (uint32_t c = 1; c < TT_DSV41_SITE_CHUNKS; ++c) {
        sum += squares[(i * TT_DSV41_SITE_CHUNKS + c) * 16u];
    }
    return sum;
}

// The summer's `rows` rows' flags staged (TT_DSV41_SUM_FLAGS_STAGE): the layer `next`, then with `squares` the row's
// sum of squares (dsv41_sum_squares), else 0.
static void dsv41_sum_flags(uint32_t rows, uint32_t next, bool squares) {
    for (uint32_t i = 0; i < rows; ++i) {
        volatile uint32_t *flag = (volatile uint32_t *)(TT_DSV41_SUM_FLAGS_STAGE + 16u * i);
        flag[0] = next;
        flag[1] = squares ? std::bit_cast<uint32_t>(dsv41_sum_squares(i)) : 0u;
    }
}

// The FFN site on the summer's `rows` rows.
static void dsv41_sum_site(uint32_t rows, bool squares) {
    summer_site(TT_DSV41_SITE_FFN, rows, squares, [](uint32_t) {});
}

static void dsv41_pull(uint32_t local, uint32_t coord, uint32_t src, uint32_t dst, uint32_t bytes);
static void dsv41_engram_pull(const volatile TtDsv41MoeJob &job, uint32_t module);
static void dsv41_sum_engram(const volatile TtDsv41MoeJob &job, ByteRing &r, uint32_t pass);
static void dsv41_sum_norms(const volatile TtDsv41MoeJob &job, uint32_t pass, bool ends);

#if defined(TT_FW_PREFILL)
// The prefill image's summers keep their rows' streams and mixes in the rows' records in DRAM between their visits,
// and read their rows' ranks from there, where the ranks' writers put them (dsv41_sum_record_fw.cpp).
static bool sum_records_run(const volatile TtDsv41MoeJob &job);
static void sum_record_begin();
static void sum_record_dots(const volatile TtDsv41MoeJob &job, ByteRing &r, uint32_t seq);
static void sum_record_home(uint32_t flag, uint32_t i);
static void sum_record_ranks_wait(const volatile TtDsv41MoeJob &job, ByteRing &r, uint32_t ranks, uint32_t nonce);
static void sum_record_mixed_wait(const volatile TtDsv41MoeJob &job, ByteRing &r, uint32_t q);
static void sum_record_in(const volatile TtDsv41MoeJob &job, uint32_t pass, uint32_t site, uint32_t ranks);
static void sum_record_ranks_summed(const volatile TtDsv41MoeJob &job, uint32_t ranks);
static void sum_record_last_out(const volatile TtDsv41MoeJob &job, uint32_t pass);
static void sum_record_streams_in(const volatile TtDsv41MoeJob &job, uint32_t seq);
static void sum_record_y_out(const volatile TtDsv41MoeJob &job, uint32_t q);
#endif

// The FFN site on the summer's rows `s` of pass `pass`, then the attention's input x_attn w as BFP8 slices (an even
// count of rows', so their values stay 16-byte aligned) to their column owners' x_attn, each run of them in
// one owner group into it and their flags there (with each row's sum of squares on a pass whose compressors run,
// `squares`: their column jobs take them), every flag the layer after.
static void dsv41_sum_x_attn(const volatile TtDsv41MoeJob &job, const HcRows &s, uint32_t pass, bool squares) {
    const uint32_t next = tt_nonce_add(job.nonce, pass + 1u), packed = (s.rows + 1u) & ~1u;
    dsv41_sum_site(s.rows, squares);
    group_pack_bfp8(TT_DSV41_MOE_SUM_Y_ADDR, TT_DSV41_MOE_SUM_RANKS_ADDR, s.rows, packed);
    noc_wait_accepted(NOC0_BASE, NOC_WRITE_BUF);
    while (!noc_writes_sent(NOC0_BASE, DSV41_SUM_ID)) {
    }
    dsv41_sum_flags(s.rows, next, squares);
    dsv41_sum_columns(job, noc_local_coord(NOC0_BASE), s.first, s.rows, packed, TT_DSV41_OWNER_ATTN_GROUPS_ADDR,
                      TT_DSV41_OWNER_ATTN_FLAGS_ADDR);
    dsv41_sum_stamps(pass)[2] = wall_clock();
}

// The drafter's means of the summer's rows `s` in pass `pass` (TT_DSV41_STEP_RINGS), once
// x_attn is packed out of y: each row's 4 streams as the FFN site left them, unpacked as a site pass's, their mean
// (mhc_means) packed FP32 over y in column order as the site packs its x, then, x_attn's writes sent, the rows'
// rounded to BFP8 slices over x_attn's and sent as x_attn's to their column owners' means (dsv41_owner_means_group),
// under the flags x_attn staged. Its time goes in the pass's profile word 6.
static void dsv41_sum_means(const volatile TtDsv41MoeJob &job, const HcRows &s, uint32_t pass) {
    constexpr uint32_t chunk_bytes = TT_DSV41_MHC_COLS * 4u, y = TT_DSV41_MOE_SUM_Y_ADDR;
    const uint32_t packed = (s.rows + 1u) & ~1u;
    pack_f32_rows_config();
    for (uint32_t i = 0; i < s.rows; ++i) {
        site_unpack_streams(TT_DSV41_MOE_SUM_STREAMS_ADDR, i * TT_DSV41_SITE_CHUNKS, TT_DSV41_SITE_CHUNKS);
        wait_tensix(WAIT_FPU);
        PHYS_WR32(PC_BUF(1u), DSV41_MATH_MEANS);
        PHYS_WR32(PC_BUF(1u), TT_DSV41_SITE_CHUNKS);
        pcbuf_wait_idle(1u);
        TTI_STALLWAIT(STALL_PACK, WAIT_SFPU);
        for (uint32_t c = 0; c < TT_DSV41_SITE_CHUNKS; ++c) {
            set_pack_output_base_pipelined(y + (i * TT_DSV41_SITE_CHUNKS + c) * chunk_bytes);
            pack_dst_quads(c * mhc_row_rows, TT_DSV41_MHC_COLS / 16u);
        }
        wait_tensix(WAIT_PACK);
    }
    noc_wait_accepted(NOC0_BASE, NOC_WRITE_BUF);
    while (!noc_writes_sent(NOC0_BASE, DSV41_SUM_ID)) {
    }
    group_pack_bfp8(y, TT_DSV41_MOE_SUM_RANKS_ADDR, s.rows, packed);
    dsv41_sum_columns(job, noc_local_coord(NOC0_BASE), s.first, s.rows, packed, TT_DSV41_OWNER_MEANS_GROUPS_ADDR,
                      TT_DSV41_OWNER_MEANS_FLAGS_ADDR);
    dsv41_sum_stamps(pass)[6] = wall_clock();
}

// Waits, pumping the ring, for `module`'s park as the launch's wkv makes it: every group's column jobs counted at
// the landed owner, a group's count polled into the summer's wkv line's stage.
static void dsv41_engram_park_wait(const volatile TtDsv41MoeJob &job, ByteRing &r, uint32_t module) {
    volatile TtDsv41WkvLine &line = *(volatile TtDsv41WkvLine *)TT_DSV41_MOE_WKV_LINE_ADDR;
    const uint32_t stage = (uint32_t)&line.stage, stood = line.at;
    const uint32_t before = dsv41_before(job.step_ends, [module](uint32_t kind) {
        const volatile TtDsv41MoeJob &of = dsv41_kind_job<TtDsv41MoeJob>(kind);
        return dsv41_wkv_pass(of.engram_pass, module, of.step_ends) != TT_DSV41_ENGRAM_NO_PASS ? 1u : 0u;
    });
    const uint32_t parked = TT_DSV41_ENGRAM_PARK_JOBS * (before + 1u);
    for (uint32_t g = 0; g < dsv41_engram_groups(dsv41_job_shape); ++g) {
        bool polling = false;
        line.at = dsv41_wkv_at_park(module, g, parked);
        while (!dsv41_words_poll(
            1u, 1u, [&](uint32_t) { return uint32_t(job.owner_coord[TT_DSV41_ENGRAM_LANDED]); },
            dsv41_engram_park_done(module, g), stage, DSV41_SHARED_X_ID, polling,
            [&](uint32_t word) { return word == parked; })) {
            byte_ring_pump(r);
        }
    }
    line.at = stood;
}

// The summer's phase A of pass `pass` (TtDsv41MoeJob sum_index of summer_count): once its rows' ranks are in, reading
// strips meanwhile (and the shared expert's y, dsv41_sum_shared, zero in the first pass), their sum and the FFN site,
// then the attention's input out (dsv41_sum_x_attn). On a pass with an Engram module the site runs twice, the
// module's add between its expand and its collapse (dsv41_sum_engram), the gate weights read ahead and the rows' keys
// and values under the first. The sites' norm weights are the pass's from the chip's DRAM (dsv41_sum_norms); a step's
// end (TT_DSV41_STEP_END) runs the site under the final norm's weight and sends each row's sum of squares with it.
// On a pass of the drafter's means (dsv41_means_stage) the rows' follow x_attn out (dsv41_sum_means), after an
#if TT_DSV41_LOWLAT
// Engram add where the pass has one. mixes() makes the FFN site's mixes, its dots sent: after the sum, so that the
// shared expert's y is taken while the places' partials are on their way; before the gate weights on a pass with an
// Engram module, which land in the mixes' scratch, and first on the prefill image, whose rows' records take them.
// The ranks a summer's sum of pass `pass` takes: the pass's layer slot's, the farm's rings' sums under
// TT_DSV41_UNROUTED_FARM (none for a summer of dead rows, dsv41_farm_takes: the host lays no summer across the
// farm's last row), none in any other unrouted launch, and none on an idle chip of the pairs image (dsv41_idle).
static uint32_t dsv41_sum_top_k(const volatile TtDsv41MoeJob &job, uint32_t pass) {
#if defined(TT_FW_PAIRS)
    if (dsv41_idle(job.step_ends)) {
        return 0u;
    }
#endif
    if (dsv41_levers(job) & TT_DSV41_UNROUTED_FARM) {
        return dsv41_farm_takes(dsv41_hc_rows(job).first) ? TT_DSV41_FARM_RINGS : 0u;
    }
    return dsv41_levers(job) ? 0u : dsv41_slot_top_k(dsv41_table_row(job, pass));
}

template<typename Mixes>
static void dsv41_sum(const volatile TtDsv41MoeJob &job, ByteRing &r, uint32_t pass, Mixes mixes) {
#else
// Engram add where the pass has one.
static void dsv41_sum(const volatile TtDsv41MoeJob &job, ByteRing &r, uint32_t pass) {
#endif
    const HcRows s = dsv41_hc_rows(job);
    const uint32_t nonce = tt_nonce_add(job.nonce, pass);
    const bool ends = pass >= dsv41_windows(job.passes, job.step_ends);
    const bool squares = dsv41_job_compresses(job, pass) || ends;
    const uint32_t module = dsv41_engram_module(job, pass);
    volatile uint32_t *stamp = dsv41_sum_stamps(pass);
#if TT_DSV41_LOWLAT
#if defined(TT_FW_PREFILL)
    const bool mixes_first = true;
#else
    const bool mixes_first = module != TT_DSV41_ENGRAM_MODULES;
#endif
    if (mixes_first) {
        mixes();
    }
#endif
    dsv41_sum_norms(job, pass, ends);
    if (module != TT_DSV41_ENGRAM_MODULES) {
        dsv41_pull(noc_local_coord(NOC0_BASE), job.weight_coord, uint32_t(dsv41_dram_engram_gate_addr(module)),
                   TT_DSV41_ENGRAM_W_ADDR, TT_DSV41_HC_K * 4u);
    }
    if (pass == 0u) {
        volatile uint32_t *shared = (volatile uint32_t *)TT_DSV41_MOE_SUM_SHARED_ADDR;
        const uint32_t words = s.rows * TT_DSV41_SLICE_BYTES / 4u;
        for (uint32_t i = 0; i < words; ++i) {
            shared[i] = 0u;
        }
        settle(TT_DSV41_MOE_SUM_SHARED_ADDR + 4u * (words - 1u));
#if defined(TT_FW_PREFILL)
        // A group's y is its rows' records' (sum_record_y_out), read in with them: the down members hold the other
        // cohort's by now.
    } else if (pf_group_shift == 0u && !dsv41_sum_early(job)) {
#else
    } else if (!dsv41_sum_early(job)) {
#endif
        dsv41_sum_shared(job, r, s, nonce);
    }
#if TT_DSV41_LOWLAT
    const uint32_t top_k = dsv41_sum_top_k(job, pass);
#else
    const uint32_t top_k = dsv41_slot_top_k(dsv41_table_row(job, pass));
#endif
#if defined(TT_FW_PREFILL)
    sum_record_ranks_wait(job, r, top_k, nonce);
    sum_record_mixed_wait(job, r, dsv41_hc_sequence(pass, TT_DSV41_SITE_FFN));
#else
    for (uint32_t row = 0; row < s.rows; ++row) {
        byte_ring_wait_flags(r, dsv41_sum_flag(row, 0u), top_k, nonce);
    }
#endif
    stamp[0] = wall_clock();
#if defined(TT_FW_PREFILL)
    sum_record_in(job, pass, TT_DSV41_SITE_FFN, top_k);
#endif
    group_sum(TT_DSV41_MOE_SUM_SHARED_ADDR, TT_DSV41_MOE_SUM_Y_ADDR, dsv41_sum_flag(0u, 0u), s.rows, top_k);
#if defined(TT_FW_PREFILL)
    sum_record_ranks_summed(job, top_k);
#endif
    stamp[1] = wall_clock();
#if TT_DSV41_LOWLAT
    if (!mixes_first) {
        mixes();
    }
#endif
    if (module != TT_DSV41_ENGRAM_MODULES) {
        if (dsv41_wkv_pass(job.engram_pass, module, job.step_ends) != TT_DSV41_ENGRAM_NO_PASS) {
            dsv41_engram_park_wait(job, r, module);
        }
        dsv41_engram_pull(job, module);
        dsv41_sum_site(s.rows, squares);
        dsv41_sum_engram(job, r, pass);
    }
    dsv41_sum_x_attn(job, s, pass, squares);
    if (dsv41_means_stage(job.passes, job.step_ends, pass) != TT_DSV41_DRAFT_STAGES) {
        dsv41_sum_means(job, s, pass);
    }
}

// Whether the attention of the summer's rows of the layer after pass `pass` is in: its x_attn writes out,
// then the wo_b chains of their waves done at its place's router tile (each wave's slot's count,
// TT_DSV41_WO_B_JOBS TT_DSV41_WO_B_CHAINS a wave; the rows lie in one pair, dsv41_summers_in_runs, whose waves' counts
// reach one threshold), polled into the exponents' stage on the x reads' transaction (the window's polls keep theirs
// busy; its x reads are all in before it returns).
static bool dsv41_sum_attention_ready(const volatile TtDsv41MoeJob &job, uint32_t pass, bool &polling) {
    const HcRows s = dsv41_hc_rows(job);
    const uint32_t w0 = dsv41_row_in_wave(dsv41_job_shape, s.first).span,
                   waves = dsv41_row_in_wave(dsv41_job_shape, s.first + s.rows - 1u).span + 1u - w0;
    static_assert(TT_DSV41_WAVE_SLOTS * 16u <= TT_DSV41_SUM_RUNS * 3u * 64u);
    if (!noc_accepted(NOC0_BASE, NOC_WRITE_BUF) || !noc_writes_sent(NOC0_BASE, DSV41_SUM_ID)) {
        return false;
    }
    return dsv41_words_ready(
        1u, waves, [&](uint32_t) { return uint32_t(job.router_coord[s.place]); },
        TT_DSV41_ROUTER_WO_B_DONE_ADDR + dsv41_wave_slot(dsv41_job_shape, w0) * 16u, TT_DSV41_SUM_DOWNS_STAGE,
        DSV41_SHARED_X_ID,
        TT_DSV41_WO_B_CHAINS * TT_DSV41_WO_B_JOBS *
            dsv41_slot_waves(dsv41_job_shape, dsv41_job_shape.waves, dsv41_windows_before(job) + pass + 1u, w0),
        polling);
}

// The summer's rows' wo_b words taken, and in a pair before the layer's last their shared expert's y (pairs in time):
// its rows of each of their waves added to the wave's slot's
// count at router tile 0 (TT_DSV41_ROUTER_PULLS_ADDR) and its rows to the chip's owners' count
// (TT_DSV41_OWNER_ATTN_CREDIT_ADDR), acknowledged, no add's returned value read. In a layer of one pair no relay and
// no x_attn piece waits for it and nothing is sent.
static void dsv41_sum_pulls_count(const volatile TtDsv41MoeJob &job, const HcRows &s) {
#if defined(TT_FW_PREFILL)
    // A group's members hold their next pass's first lines for the owners' count (the order rule, dsv41_fw.cpp).
    if (dsv41_job_shape.pairs == 1u && pf_group_shift == 0u) {
        return;
    }
#else
    if (dsv41_job_shape.pairs == 1u) {
        return;
    }
#endif
    const uint32_t local = noc_local_coord(NOC0_BASE);
    for (uint32_t o = 0; o < TT_DSV41_CHIP_OWNERS; ++o) {
        noc_atomic_add(NOC0_BASE, local, job.owner_coord[o], TT_DSV41_OWNER_ATTN_CREDIT_ADDR,
                       TT_DSV41_MOE_READY_RESULT_ADDR, s.rows, DSV41_SHARED_WRITE_ID);
    }
#if defined(TT_FW_PREFILL)
    if (dsv41_job_shape.pairs == 1u) {
        noc_wait_done(NOC0_BASE, DSV41_SHARED_WRITE_ID);
        return;
    }
#endif
    for (uint32_t i = 0; i < s.rows;) {
        const Dsv41SpanRow at = dsv41_row_in_wave(dsv41_job_shape, s.first + i);
        const uint32_t n = s.rows - i < at.rows - at.row ? s.rows - i : at.rows - at.row;
        noc_atomic_add(NOC0_BASE, local, job.router_coord[0],
                       TT_DSV41_ROUTER_PULLS_ADDR + dsv41_wave_slot(dsv41_job_shape, at.span) * 16u,
                       TT_DSV41_MOE_READY_RESULT_ADDR, n, DSV41_SHARED_WRITE_ID);
        i += n;
    }
    noc_wait_done(NOC0_BASE, DSV41_SHARED_WRITE_ID);
}

// A summer of a pair before the layer's last (dsv41_sum_early), after its phase B of pass `pass`: the shared expert's
// y of its rows of the layer after into TT_DSV41_MOE_SUM_SHARED_ADDR (free from phase B's pack of y to the next
// pass's sum, which then takes it from there), once its phase B's writes are sent and the down members of its rows'
// spans show the pair's wave (equal: the next pair's y lies over this one's), polled as dsv41_sum_attention_ready's
// words; then its rows counted for the next pair's relay (dsv41_sum_pulls_count), which the next pair's hidden and y
// follow. False while they are out.
static bool dsv41_sum_shared_early(const volatile TtDsv41MoeJob &job, uint32_t pass, bool &polling) {
    const HcRows s = dsv41_hc_rows(job);
    const SumDowns d = dsv41_sum_downs(job, s, tt_nonce_add(job.nonce, pass + 1u));
    if (!noc_accepted(NOC0_BASE, NOC_WRITE_BUF) || !noc_writes_sent(NOC0_BASE, DSV41_SUM_ID)) {
        return false;
    }
    const bool in = dsv41_words_poll(
        d.count, 1u, [&](uint32_t i) { return uint32_t(d.coords[i]); }, dsv41_shared_word(TT_DSV41_SHARED_DOWN),
        TT_DSV41_SUM_DOWNS_STAGE, DSV41_SHARED_X_ID, polling, [&](uint32_t word) { return word == d.wave; });
    if (!in) {
        return false;
    }
    dsv41_sum_shared_pull(s);
    dsv41_sum_pulls_count(job, s);
    return true;
}

#if defined(TT_FW_PREFILL)
// Whether a prefill summer takes the shared expert's y after its phase B of pass `pass` (pf_sum_shared_early): one of
// a pair before the layer's last, as decode's, and in a group every one whose pass feeds a pass of the launch.
static bool pf_sum_keeps_y(const volatile TtDsv41MoeJob &job, uint32_t pass) {
    return pf_group_shift != 0u && dsv41_fed_pass(pass) < job.passes;
}
static bool pf_sum_takes_y(const volatile TtDsv41MoeJob &job, uint32_t pass) {
    return dsv41_sum_early(job) || pf_sum_keeps_y(job, pass);
}

// That take: dsv41_sum_shared_early's of a pair before the layer's last; of the last pair's summer (a group's) the
// same wait and pull without the count, which its phase B gave. A group's y then goes to its rows' records of the
// FFN site the pass feeds (sum_record_y_out), where that pass's sum reads it: the other cohort's window runs between
// and the down members hold its y by then. False while the down members' words are out.
static bool pf_sum_shared_early(const volatile TtDsv41MoeJob &job, uint32_t pass, bool &polling) {
    const HcRows s = dsv41_hc_rows(job);
    if (dsv41_sum_early(job)) {
        if (!dsv41_sum_shared_early(job, pass, polling)) {
            return false;
        }
    } else {
        const SumDowns d = dsv41_sum_downs(job, s, tt_nonce_add(job.nonce, pass + 1u));
        if (!noc_accepted(NOC0_BASE, NOC_WRITE_BUF) || !noc_writes_sent(NOC0_BASE, DSV41_SUM_ID) ||
            !dsv41_words_ready(
                d.count, 1u, [&](uint32_t i) { return uint32_t(d.coords[i]); }, dsv41_shared_word(TT_DSV41_SHARED_DOWN),
                TT_DSV41_SUM_DOWNS_STAGE, DSV41_SHARED_X_ID, d.wave, polling)) {
            return false;
        }
        dsv41_sum_shared_pull(s);
    }
    if (pf_sum_keeps_y(job, pass)) {
        sum_record_y_out(job, dsv41_hc_sequence(dsv41_fed_pass(pass), TT_DSV41_SITE_FFN));
    }
    return true;
}

// A group's summer's wait of its phase B of pass `pass` (the order rule, dsv41_fw.cpp): each of the chip's owners'
// parked word (TT_DSV41_PF_PARKED_ADDR) shows the pass before the one the phase feeds, whose dispatch read the rows
// and columns the phase writes over. Polled as dsv41_sum_attention_ready's words, which are in by now.
static void pf_parked_wait(const volatile TtDsv41MoeJob &job, uint32_t pass) {
    if (pf_group_shift == 0u) {
        return;
    }
    const uint32_t before = tt_nonce_add(job.nonce, dsv41_fed_pass(pass) - 1u);
    bool polling = false;
    while (!dsv41_words_ready(
        TT_DSV41_CHIP_OWNERS, 1u, [&](uint32_t o) { return uint32_t(job.owner_coord[o]); }, TT_DSV41_PF_PARKED_ADDR,
        TT_DSV41_SUM_DOWNS_STAGE, DSV41_SHARED_X_ID, before, polling)) {
    }
}
#endif

// The summer's phase B of pass `pass`, once its attention is in (dsv41_sum_attention_ready): its rows' y
// from the wo_b jobs (a member relayouts its window over a wo_b job's y only once every owner's markers of the
// next layer are in, after every block summer's phase B), the attention site and x_ffn w's BFP8 slices, each run of
// them in one owner group into it at its column owner and their flags there (with each row's sum of squares), then each
// row's slice of this chip's users into its user's row at its owner here and its flag, every flag the layer after.
static void dsv41_sum_attention(const volatile TtDsv41MoeJob &job, uint32_t pass) {
    const HcRows s = dsv41_hc_rows(job);
    const uint32_t next = tt_nonce_add(job.nonce, dsv41_fed_pass(pass)), packed = (s.rows + 1u) & ~1u;
    const uint32_t slices = TT_DSV41_MOE_SUM_RANKS_ADDR, local = noc_local_coord(NOC0_BASE);
    volatile uint32_t *stamp = dsv41_sum_stamps(pass);
#if defined(TT_FW_PREFILL)
    sum_record_in(job, pass, TT_DSV41_SITE_ATTENTION, 0u);
#endif
    for (uint32_t i = 0; i < s.rows; ++i) {
        dsv41_sum_pull_wo_b(0u, s.first + i, TT_DSV41_MOE_SUM_Y_ADDR + i * TT_DSV41_SLICE * 4u);
    }
    noc_wait_reads(NOC0_BASE, DSV41_SHARED_X_ID);
    dsv41_sum_pull_wo_b(1u, s.first, TT_DSV41_MOE_SUM_WO_B_ADDR);
    stamp[3] = wall_clock();
    summer_site(TT_DSV41_SITE_ATTENTION, s.rows, true,
                [&](uint32_t r) { dsv41_sum_pull_wo_b(1u, s.first + r, TT_DSV41_MOE_SUM_WO_B_ADDR); });
    if (!dsv41_sum_early(job)) {
        dsv41_sum_pulls_count(job, s);
    }
    stamp[4] = wall_clock();
    group_pack_bfp8(TT_DSV41_MOE_SUM_Y_ADDR, slices, s.rows, packed);
#if defined(TT_FW_PREFILL)
    pf_parked_wait(job, pass);
#endif
    dsv41_sum_flags(s.rows, next, true);
    dsv41_sum_columns(job, local, s.first, s.rows, packed, TT_DSV41_OWNER_GROUPS_ADDR,
                      TT_DSV41_OWNER_COLUMN_FLAGS_ADDR);
    const Dsv41PlaceRows own = dsv41_place_rows(dsv41_job_shape, s.place, s.first, s.rows);
    for (uint32_t k = 0; k < own.rows; ++k) {
        const Dsv41RowHome home = dsv41_chip_row_home(dsv41_job_shape, s.place, own.chip_row + k);
        const uint32_t i = own.first - s.first + k, to = job.owner_coord[home.owner], user = home.user;
        dsv41_write_slice(NOC0_BASE, local, to, dsv41_owner_row(user), s.place, slices, packed, i,
                          TT_DSV41_MOE_SUM_STAGES_ADDR + 64u * i, DSV41_SUM_ID);
        noc_write_ordered(NOC0_BASE, local, to, dsv41_owner_row_flag(user, s.place), TT_DSV41_SUM_FLAGS_STAGE + 16u * i,
                          16u, DSV41_SUM_ID);
    }
    stamp[5] = wall_clock();
#if defined(TT_FW_PREFILL)
    sum_record_last_out(job, pass);
#endif
}

// Whether an AG8 class's `hops` first hops are in range: 1 to TT_DSV41_AG8_HOPS, each on one of `pumps` pumps.
static bool dsv41_ag8_hops_run(uint32_t hops, const volatile uint8_t *pump, uint32_t pumps) {
    if (hops == 0u || hops > TT_DSV41_AG8_HOPS) {
        return false;
    }
    for (uint32_t k = 0; k < hops; ++k) {
        if (pump[k] >= pumps) {
            return false;
        }
    }
    return true;
}

// Whether the member's shared jobs are ones it runs: their roles rising (q_b's repeating up to
// TT_DSV41_MEMBER_Q_B times, each of its team's half) and in range, each index of its role's jobs, none
// past a TT_DSV41_SHARED_NONE, and with any, a forwarding member that gathers no half (but with repacks and attention
// alone, which leave its scratch alone) and reduces only with parts and scans alone (a scan is done
// before its layer's router pieces), whose AG8 classes' hops (TT_DSV41_MOE_AG8_HOPS_ADDR) are in range.
static bool dsv41_shared_jobs_run(const volatile TtDsv41MoeJob &job) {
    // A role's jobs, halves and rows are the job's shape's, so with any role the shape is one the step runs, and its
    // flags are its layers' waves', which the step's nonces must hold.
    bool any = false;
    for (uint32_t e = 0; e < TT_DSV41_MEMBER_JOBS; ++e) {
        any = any || job.shared_roles[e] != TT_DSV41_SHARED_NONE;
    }
    if (any && !(job.forward && dsv41_shape_runs(dsv41_job_shape) && dsv41_wave_layers_fit(job.passes))) {
        return false;
    }
#if defined(TT_FW_PREFILL)
    if (any && !dsv41_shape_runs(pf_job_front)) {
        return false;
    }
#endif
    const bool casts = dsv41_jobs_of(job, TT_DSV41_SHARED_CAST) != 0u;
    uint32_t last = TT_DSV41_SHARED_NONE, q_b = 0;
    bool ended = false, parts = true, attends = true;
    for (uint32_t e = 0; e < TT_DSV41_MEMBER_JOBS; ++e) {
        const uint32_t role = job.shared_roles[e];
        q_b += role == TT_DSV41_SHARED_Q_B;
        parts = parts && (role == TT_DSV41_SHARED_NONE || role == TT_DSV41_SHARED_SCAN || role == TT_DSV41_SHARED_WKV ||
                          dsv41_parts(role));
        attends = attends &&
                  (role == TT_DSV41_SHARED_NONE || role == TT_DSV41_SHARED_REPACK || role == TT_DSV41_SHARED_ATTEND ||
                   role == TT_DSV41_SHARED_UNIT || role == TT_DSV41_SHARED_LATE_UNIT || role == TT_DSV41_SHARED_SCAN);
        // A front role's jobs are its shape's (the prefill image's pipelined front; else the job's own).
        const Dsv41Shape &of = dsv41_front_role(role) ? dsv41_front_shape() : dsv41_job_shape;
        const bool rises = role > last || (role == TT_DSV41_SHARED_Q_B && last == role);
        const bool placed = role != TT_DSV41_SHARED_Q_B ||
                            (job.shared_indices[e] / TT_DSV41_Q_B_ROLE_JOBS == dsv41_team_slot(job) &&
                             (job.shared_indices[e] % TT_DSV41_Q_B_ROLE_JOBS >= TT_DSV41_Q_B_JOBS) == casts);
        if (role != TT_DSV41_SHARED_NONE &&
            (ended || !rises || !placed || role >= TT_DSV41_SHARED_ROLES || q_b > (casts ? 1u : TT_DSV41_MEMBER_Q_B) ||
             job.shared_indices[e] >= dsv41_shared_role_jobs(role, of))) {
            return false;
        }
        ended = ended || role == TT_DSV41_SHARED_NONE;
        last = role;
    }
    if (job.shared_roles[0] == TT_DSV41_SHARED_NONE) {
        return true;
    }
    const volatile TtDsv41Ag8Hops &ag8 = *(const volatile TtDsv41Ag8Hops *)TT_DSV41_MOE_AG8_HOPS_ADDR;
    for (uint32_t c = 0; c < TT_EP32_PUMP_CLASSES; ++c) {
        if (!dsv41_ag8_hops_run(ag8.hops[c], ag8.pump[c], job.pumps.count)) {
            return false;
        }
    }
    return job.forward && (job.reduce_index == TT_DSV41_NO_REDUCER || parts) &&
           (job.gather_half == TT_DSV41_GATHER_NONE || attends) && job.pumps.count <= TT_EP32_PUMP_NEXT;
}

// A member's order of a kind of its strips, out of its table's volatile L1.
static TtDsv41Order dsv41_order_of(const volatile TtDsv41Bases &bases, uint32_t kind) {
    const volatile TtDsv41Order &order = bases.order[kind];
    return {{{order.run[0].pair, order.run[0].first}, {order.run[1].pair, order.run[1].first}}, order.second};
}

// The layer slots from a base's first that the job's passes reach under a stride (dsv41_pass_slot): to its last
// pass's, or its cycle's last once they wrap.
static uint32_t dsv41_job_slots(const volatile TtDsv41MoeJob &job) {
    const Dsv41SlotCycle cycle = dsv41_slot_cycle(job.slot);
    const uint32_t reached = job.slot + job.passes, end = cycle.first + cycle.slots;
    return reached < end ? reached : end;
}

// Whether the job's passes each have a layer slot to read under `stride`: its cycle's slots, and a start's pass
// before them.
static bool dsv41_passes_fit(const volatile TtDsv41MoeJob &job, uint32_t stride) {
#if defined(TT_FW_PREFILL)
    // A group's passes are its layers' cohorts: the slots' cycle holds its layers.
    return stride == 0u || dsv41_pass_layer(job.passes + (1u << pf_group_shift) - 1u) <=
                               dsv41_slot_cycle(job.slot).slots + dsv41_first_ffn(job.step_ends);
#else
    return stride == 0u || job.passes <= dsv41_slot_cycle(job.slot).slots + dsv41_first_ffn(job.step_ends);
#endif
}

// Whether the member's table (TtDsv41Bases) runs the job: its bases each a lane that keeps a pair on its rows,
// holding the job's passes of an expert's strips, one of them read ahead from, its runs' endpoints a channel's, and
// its orders the job's strips'.
static bool dsv41_bases_run(const volatile TtDsv41MoeJob &job) {
    const volatile TtDsv41Bases &bases = *(const volatile TtDsv41Bases *)TT_DSV41_MOE_BASES_ADDR;
    const uint32_t count = bases.count;
    bool run = count <= TT_DSV41_MOE_BASES && bases.ahead < count &&
               dsv41_order_fits(dsv41_order_of(bases, 0u), 2u * job.units, TT_DSV41_GATE_UP_STRIPS) &&
               dsv41_order_fits(dsv41_order_of(bases, 1u), job.downs, TT_DSV41_DOWN_STRIPS);
    for (uint32_t b = 0; run && b < count; ++b) {
        run =
            bases.base[b].lane < TT_BH_DRAM_CHANNELS && bases.base[b].lane % TT_BH_DRAM_PAIRS == 0u &&
            bases.base[b].endpoint[0] < TT_BH_DRAM_ENDPOINTS && bases.base[b].endpoint[1] < TT_BH_DRAM_ENDPOINTS &&
            dsv41_passes_fit(job, bases.base[b].stride) &&
            dsv41_base_fits(bases.base[b].addr, bases.base[b].stride, dsv41_job_slots(job), TT_DSV41_EXPERT_LANE_BYTES);
    }
    return run;
}

// Whether the launch's ends run (TT_DSV41_STEP_START, TT_DSV41_STEP_END): a forward's, a start a window layer and an
// end no index layer (it launches no attention, so it may follow the schedule's index layers), neither with an
// Engram module, an end a pass with an FFN half, a head (TT_DSV41_STEP_HEAD) an end's, rings (TT_DSV41_STEP_RINGS) an
// end's after their passes (dsv41_rings_alone), a draft step (TT_DSV41_STEP_DRAFT) a start and an end alone on the
// stages' slots, a slot a pass, every attention a window layer's with no Engram module (the last of them plain: the
// ones before it are window layers then, and a pass with a module is refused wherever a start or an end is).
static bool dsv41_ends_run(const volatile TtDsv41MoeJob &job) {
    const uint32_t first = dsv41_first_ffn(job.step_ends), windows = dsv41_windows(job.passes, job.step_ends);
    const auto plain = [&](uint32_t pass) {
        return dsv41_window_layer(job.index_layers[0], job.index_layers[1], pass) &&
               dsv41_engram_module(job, pass) == TT_DSV41_ENGRAM_MODULES;
    };
    const volatile TtDsv41Bases &bases = *(const volatile TtDsv41Bases *)TT_DSV41_MOE_BASES_ADDR;
    const bool drafts = !(job.step_ends & TT_DSV41_STEP_DRAFT) ||
                        (!dsv41_draft_alone(job.step_ends) && job.slot >= TT_DSV41_BACKBONE_LAYERS &&
                         bases.base[bases.ahead].stride != 0u && windows != 0u && plain(windows - 1u));
    return (job.step_ends & ~TT_DSV41_STEP_ENDS) == 0u && !dsv41_head_alone(job.step_ends) && drafts &&
           !dsv41_loop_alone(job.step_ends) && !dsv41_rings_alone(job.passes, job.step_ends) &&
           (job.step_ends == 0u || job.forward) && (first == 0u || plain(0u)) &&
           (windows == job.passes || (windows >= first && !dsv41_layer_indexed(job, windows) &&
                                      dsv41_engram_module(job, windows) == TT_DSV41_ENGRAM_MODULES));
}

// Whether a check launch's index layers each have a slot for its units' positions' debug copies
// (TT_DSV41_UNIT_POSITIONS_DEBUG).
static bool dsv41_positions_slots_run(const volatile TtDsv41MoeJob &job) {
#if defined(TT_FW_PREFILL)
    // A group's schedule goes by layer, as the copies' slots do (dsv41_layer_indexed).
    return job.unit_debug_page == 0u ||
           dsv41_pf_positions_slots_fit(job.index_layers[0], job.index_layers[1], job.passes, pf_group_shift);
#else
    return job.unit_debug_page == 0u || (job.passes <= TT_DSV41_SCHEDULE_LAYERS &&
                                         dsv41_index_layers_to(job.index_layers[0], job.index_layers[1],
                                                               job.passes - 1u) <= TT_DSV41_UNIT_POSITIONS_SLOTS);
#endif
}

// Whether the job's shape is one the kernel runs; if not, the job fails TT_EP32_ERROR_JOB.
static bool dsv41_moe_runs(const volatile TtDsv41MoeJob &job) {
    const uint32_t pass_bytes = 2u * job.units * TT_DSV41_GATE_UP_STRIP_BYTES + job.downs * TT_DSV41_DOWN_STRIP_BYTES;
    const bool runs =
        job.units && job.downs && job.stagger > 128u && job.stagger <= 256u && job.late < 2u && job.flight &&
        job.stream < TT_DSV41_STREAM_END && job.flight <= job.boost && job.boost <= TT_DSV41_MOE_FLIGHT &&
        job.members <= TT_DSV41_MOE_MEMBERS && job.member < job.members &&
        job.ring_bytes[0] >= TT_DSV41_GATE_UP_STRIP_BYTES && job.ring_bytes[0] + job.ring_bytes[1] < pass_bytes &&
        job.ring_addr[1] >= job.ring_addr[0] + job.ring_bytes[0] &&
        job.first_down + job.downs <= TT_DSV41_DOWN_STRIPS && job.downs <= TT_DSV41_MOE_MAX_DOWNS &&
        job.down_addr == TT_DSV41_MOE_DOWN_ADDR && job.gather_half <= TT_DSV41_GATHER_NONE &&
        job.share_first % TT_EP32_BFP8_SECTION_CHUNKS == 0u && job.share_chunks % TT_EP32_BFP8_SECTION_CHUNKS == 0u &&
        job.share_chunks <= TT_DSV41_MOE_SHARE_CHUNKS &&
        job.share_first + job.share_chunks <= TT_DSV41_GATE_UP_K_TILES && job.team < TT_DSV41_CHIP_EXPERTS &&
        job.slot < TT_DSV41_TABLE_LAYERS && dsv41_passes_fit(job, job.pass_stride) &&
        dsv41_base_fits(job.weight_addr, job.pass_stride, dsv41_job_slots(job), 0u) && dsv41_bases_run(job) &&
        // A forwarded row's slot tail is its flag's source at a summer here, aligned as the flag is.
        (!job.forward || (job.rows_addr % TT_EP32_FLAG_STRIDE == 0u && dsv41_shape_runs(dsv41_job_shape) &&
#if TT_DSV41_LOWLAT
                          dsv41_summers_run(job.summer_count, dsv41_job_block_rows(job)))) &&
#else
                          dsv41_summers_run(job.summer_count, job.users))) &&
#endif
        (job.sum_index == TT_DSV41_NO_SUMMER ||
         (job.forward && job.sum_index < job.summer_count && job.users <= TT_DSV41_CHIP_OWNERS * TT_DSV41_OWNER_USERS &&
          job.users % 4u == 0u &&
          dsv41_summers_in_runs(dsv41_job_shape.block_rows, job.summer_count,
                                dsv41_wave_slots(dsv41_job_shape) * dsv41_wave_block_rows(dsv41_job_shape)))) &&
        (job.reduce_index == TT_DSV41_NO_REDUCER ||
#if TT_DSV41_LOWLAT
         (job.forward && job.reduce_index < TT_DSV41_BLOCK_CHIPS && job.reduce_index < dsv41_job_pieces(job) &&
          dsv41_job_pieces(job) <= TT_DSV41_ROUTER_LAYER_PIECES)) &&
        dsv41_ends_run(job) && dsv41_shared_jobs_run(job) && dsv41_positions_slots_run(job) &&
#if defined(TT_FW_PAIRS)
        // The image holds one layout of wo_a's x, no attention by heads and a summer's first row's dots alone.
        job.unrouted == 0u && dsv41_shape_o_by_block(dsv41_job_shape) && !dsv41_shape_by_heads(dsv41_job_shape) &&
        dsv41_job_block_rows(job) <= job.summer_count
#else
        (job.unrouted & TT_DSV41_UNROUTED) && dsv41_unrouted_runs(job.unrouted)
#endif
#else
         (job.forward && job.reduce_index < TT_DSV41_BLOCK_CHIPS && job.reduce_index < job.users &&
          job.users <= TT_DSV41_ROUTER_LAYER_PIECES)) &&
        dsv41_ends_run(job) && dsv41_shared_jobs_run(job) && dsv41_positions_slots_run(job)
#endif
#if defined(TT_FW_PREFILL)
        && sum_records_run(job)
#endif
        ;
    if (!runs) {
        ep32_fail(TT_EP32_ERROR_JOB);
    }
    return runs;
}

// `rows` rows of 16 BF16 values at `addr` through SrcA into Dst from `dst`, once unpacker 0's FP32 unpacks are done
// (its configuration changes under them otherwise).
template<uint32_t rows, uint32_t dst> static void summer_unpack_bf16(uint32_t addr) {
    wait_tensix(WAIT_UNPACK0);
    unpack0_config(DataFormat::BF16, 16u, 16u, 0u, false, false);
    unpack0_destination(16u);
    unpack_bf16_to_srca_bounds<rows * 16u>();
    TTI_SETADC(1u, 1u, 1u, 0u);
    set_base_cfg(L1Base::Unpack0, addr);
    unpack_bf16_to_srca_block(0u);
    for (uint32_t r = 0; r < rows; r += 8u) {
        tensix_instruction(TT_OP_MOVA2D(0u, r, 0u, 2u, dst + r));
    }
    TTI_CLEARDVALID(1u, 0u);
    wait_tensix(WAIT_UNPACK0 | WAIT_FPU);
    setup_f32_sfpu<DataFormat::FP32>();
}

// `n` lane totals from Dst row `first`, 4 rows each with the total in every lane of its even half, packed FP32 to
// `scratch` (256 bytes a total), and total i read there.
static void pack_totals(uint32_t first, uint32_t n, uint32_t scratch) {
    pack_dst_rows(first, 4u * n, scratch, 64u);
    FENCE();
}
static float packed_total(uint32_t scratch, uint32_t i) {
    return *(const volatile float *)(scratch + i * 256u);
}

// `blocks` blocks of 64 FP32 values at `addr` into Dst from row 0, for the SFPU. The unpacker's X span is set here: a
// summer takes its slots and makes its mixes between its window jobs, and a conversion leaves its last fill's X start
// (kv_unpack_fill).
static void summer_unpack_f32(uint32_t addr, uint32_t blocks) {
    setup_f32_sfpu<DataFormat::FP32>();
    wait_tensix(WAIT_SFPU);
    TTI_SETADCXX(1u, 63u, 0u);
    set_base_cfg(L1Base::Unpack0, addr);
    unpack_f32_to_dst_blocks(0u, blocks, 0u);
}

// A summer row's chunk of its streams into Dst from mhc_dots_h_row.
static void hc_row_unpack_streams(uint32_t row, uint32_t chunk) {
    summer_unpack_bf16<TT_DSV41_MHC_K / 16u, mhc_dots_h_row>(dsv41_sum_streams(row, chunk));
}

// Slot `slot` (chunk c of hc_fn's rows 6 g.. 6 g + 5) on the summer's `rows` rows: its rows into Dst, each row's chunk
// and TRISC1's 6 totals of it (and, on a chunk's first slot, its sum of squares) in turn, then each row's totals packed
// to `scratch` and added into its partials at `partials` ([row][TT_DSV41_HC_PARTIAL_WORDS] F32), the first chunk's
// setting them. The slot's L1 is free once this returns.
static void hc_row_dots_slot(uint32_t slot, uint32_t rows, uint32_t g, uint32_t c, uint32_t scratch,
                             volatile float *partials) {
    const bool squares = g == 0u;
    const uint32_t totals = TT_DSV41_HC_SLOT_DOTS + (squares ? 1u : 0u);
    summer_unpack_f32(slot, TT_DSV41_HC_SLOT_DOTS * mhc_k_blocks);
    for (uint32_t r = 0; r < rows; ++r) {
        wait_tensix(WAIT_SFPU);
        hc_row_unpack_streams(r, c);
        PHYS_WR32(PC_BUF(1u), DSV41_MATH_HC_ROW_DOTS);
        PHYS_WR32(PC_BUF(1u), r | uint32_t(squares) << 8);
        pcbuf_wait_idle(1u);
    }
    for (uint32_t r = 0; r < rows; ++r) {
        pack_totals(hc_row_partials(r), totals, scratch);
        for (uint32_t d = 0; d < totals; ++d) {
            const float total = packed_total(scratch, d);
            const uint32_t word = d < TT_DSV41_HC_SLOT_DOTS ? g * TT_DSV41_HC_SLOT_DOTS + d : TT_DSV41_HC_SQUARES;
            volatile float &partial = partials[r * TT_DSV41_HC_PARTIAL_WORDS + word];
            partial = c ? partial + total : total;
        }
    }
    pack_source_y_stride(0u);
}

// A summer's partials of its `rows` rows against the slots at `slots` into `partials`, each row's group packed at
// `scratch`.
static void hc_row_dots(uint32_t slots, uint32_t rows, uint32_t scratch, volatile float *partials) {
    for (uint32_t k = 0; k < TT_DSV41_HC_SLOTS; ++k) {
        hc_row_dots_slot(slots + k * TT_DSV41_HC_SLOT_BYTES, rows, k / TT_DSV41_SITE_CHUNKS, k % TT_DSV41_SITE_CHUNKS,
                         scratch, partials);
    }
}

// A piece's candidates (TtDsv41RouterReduceJob). router_scales: its rows' scales from their sums of squares in place
// order into column 0 of the scales' plane; the sums arrive with the AG8's slices, before the hubs' partials, so a
// reducer takes them while the SFPU works on the piece before. router_reduce_start: the planes into Dst and the scores,
// top 6 and candidates (DSV41_MATH_ROUTER_REDUCE) started; router_reduce_end: the candidates' rows out.
static void router_scales(uint32_t squares_addr, uint32_t input) {
    volatile float *scales = (volatile float *)(input + router_scales_row * 16u * sizeof(float));
    for (uint32_t r = 0; r < 8u; ++r) {
        scales[16u * r] = dsv41_places_scale(squares_addr + 4u * r, 8u * 4u);
    }
    settle((uint32_t)&scales[16u * 7u]);
}

// The partials' and scales' planes from `input`, the biases' plane from `bias`.
static void router_reduce_start(uint32_t input, uint32_t bias) {
    constexpr uint32_t bias_row = router_scales_row + router_plane_rows;
    set_base_cfg(L1Base::Unpack0, input);
    unpack_f32_to_dst_blocks(0u, bias_row / 4u, 0u);
    wait_tensix(WAIT_UNPACK0);
    set_base_cfg(L1Base::Unpack0, bias);
    unpack_f32_to_dst_blocks(0u, router_plane_rows / 4u, bias_row);
    wait_tensix(WAIT_UNPACK0);
    PHYS_WR32(PC_BUF(1u), DSV41_MATH_ROUTER_REDUCE);
}

static void router_reduce_end(uint32_t candidates) {
    pcbuf_wait_idle(1u);
    pack_dst_rows(router_scores_row + router_candidates_row, 8u, candidates,
                  TT_DSV41_ROUTER_CANDIDATE_SLOTS * sizeof(TtDsv41Candidate));
}

// A summer's credits for the hc_fn broadcast: a NoC 0 atomic on the broadcaster's count, apart from its sum's writes.
#define DSV41_HC_CREDIT_ID 14u
static_assert(DSV41_HC_CREDIT_ID >= TT_DSV41_MOE_FLIGHT && DSV41_HC_CREDIT_ID != DSV41_SUM_ID);

// A summer's place in the hc_fn work: the job's slots it has taken, and the sites (by sequence,
// dsv41_hc_sequence) whose partials it has sent, whose every place's partials it has seen in and whose mixes it has
// made.
struct HcSummer {
    uint32_t taken, sent, in, mixed;
};

#if defined(TT_FW_PREFILL) && !defined(TT_FW_UNIT_ROWS)
// The summer's rows' flags of site sequence q to their dot members (dsv41_hc_dots_fw.cpp).
static void hc_dot_flags(const volatile TtDsv41MoeJob &job, const HcRows &s, uint32_t q);
#else
[[maybe_unused]] static void hc_dot_flags(const volatile TtDsv41MoeJob &, const HcRows &, uint32_t) {}
#endif

// The summer's credit of slot `seq`'s stage to the broadcaster; none with dot members, which no broadcaster serves.
static void dsv41_hc_credit(const volatile TtDsv41MoeJob &job, uint32_t seq) {
    if (hc_dot_members()) {
        return;
    }
    noc_wait_done(NOC0_BASE, DSV41_HC_CREDIT_ID);
    noc_atomic_increment(NOC0_BASE, noc_local_coord(NOC0_BASE), job.owner_coord[0],
#if TT_DSV41_LOWLAT
                         dsv41_owner_hc_credits(dsv41_levers(job)) + seq % dsv41_hc_stages(dsv41_levers(job)) * 4u,
                         TT_DSV41_MOE_HC_CREDIT_ADDR, DSV41_HC_CREDIT_ID);
#else
                         TT_DSV41_OWNER_HC_CREDITS_ADDR + seq % 2u * 4u, TT_DSV41_MOE_HC_CREDIT_ADDR,
                         DSV41_HC_CREDIT_ID);
#endif
}

// The summer's credits of site sequence q's last two slots, which give the stages back to the broadcast.
static void dsv41_hc_credits(const volatile TtDsv41MoeJob &job, uint32_t q) {
    dsv41_hc_credit(job, (q + 1u) * TT_DSV41_HC_SLOTS - 2u);
    dsv41_hc_credit(job, (q + 1u) * TT_DSV41_HC_SLOTS - 1u);
}

// The summer's rows: from block row `first`, how many, its place in the block and its owners' column rows.
// The stage of the summer's slot `seq` and its line (the slot's sequence nonce once it is in).
#if TT_DSV41_LOWLAT
static uint32_t dsv41_hc_stage(const volatile TtDsv41MoeJob &job, uint32_t seq) {
    return dsv41_hc_member_stage(dsv41_levers(job), seq);
#else
constexpr uint32_t dsv41_hc_stage(uint32_t seq) {
    return TT_DSV41_MOE_HC_STAGES_ADDR + seq % 2u * TT_DSV41_HC_STAGE_BYTES;
#endif
}
#if TT_DSV41_LOWLAT
static uint32_t dsv41_hc_line(const volatile TtDsv41MoeJob &job, uint32_t seq) {
    return dsv41_hc_stage(job, seq) + TT_DSV41_HC_SLOT_BYTES;
#else
constexpr uint32_t dsv41_hc_line(uint32_t seq) {
    return dsv41_hc_stage(seq) + TT_DSV41_HC_SLOT_BYTES;
#endif
}

// The slots of site sequence q the broadcaster's stages hold, in turn (all of them with `wait`, reading strips
// meanwhile): each one's dots of the summer's rows on their streams as the site before left them
// (TT_DSV41_MOE_HC_PARTIALS_ADDR), then its credit; the site's last two slots' credits wait for its mixes, which
// take the stages.
static void dsv41_hc_take(const volatile TtDsv41MoeJob &job, ByteRing &r, HcSummer &h, uint32_t q, bool wait) {
    const uint32_t rows = dsv41_hc_rows(job).rows;
#if defined(TT_FW_PREFILL)
    // With dot members no slot comes: the rows' streams go to their records at once, as after a site's last slot,
    // and the rows are flagged to the dot members there (sum_record_streams_out).
    if (hc_dot_members() && h.taken < (q + 1u) * TT_DSV41_HC_SLOTS) {
        h.taken = (q + 1u) * TT_DSV41_HC_SLOTS;
        sum_record_dots(job, r, h.taken - 1u);
    }
#endif
    for (; h.taken < (q + 1u) * TT_DSV41_HC_SLOTS; ++h.taken) {
        const uint32_t seq = h.taken, k = seq % TT_DSV41_HC_SLOTS, nonce = tt_nonce_add(job.nonce, seq);
#if TT_DSV41_LOWLAT
        if (tt_nonce_before(poll_word(dsv41_hc_line(job, seq)), nonce)) {
#else
        if (tt_nonce_before(poll_word(dsv41_hc_line(seq)), nonce)) {
#endif
            if (!wait) {
                return;
            }
#if TT_DSV41_LOWLAT
            byte_ring_wait_flags(r, dsv41_hc_line(job, seq), 1u, nonce);
#else
            byte_ring_wait_flags(r, dsv41_hc_line(seq), 1u, nonce);
#endif
        }
#if defined(TT_FW_PREFILL)
        sum_record_streams_in(job, seq);
#endif
#if TT_DSV41_LOWLAT
        hc_row_dots_slot(dsv41_hc_stage(job, seq), rows, k / TT_DSV41_SITE_CHUNKS, k % TT_DSV41_SITE_CHUNKS,
#else
        hc_row_dots_slot(dsv41_hc_stage(seq), rows, k / TT_DSV41_SITE_CHUNKS, k % TT_DSV41_SITE_CHUNKS,
#endif
                         TT_DSV41_MOE_HC_SCRATCH_ADDR, (volatile float *)TT_DSV41_MOE_HC_PARTIALS_ADDR);
#if defined(TT_FW_PREFILL)
        sum_record_dots(job, r, seq);
#endif
        if (k + 2u < TT_DSV41_HC_SLOTS) {
            dsv41_hc_credit(job, seq);
        }
        byte_ring_pump(r);
    }
}

// Each row's record of the summer's exchange `exchange` (dsv41_hc_exchange), at `partials` ([row]
// TT_DSV41_HC_PARTIAL_BYTES), to its column owner's buffer exchange % 2 (TT_DSV41_OWNER_HC_PARTIALS_ADDR), then its
// flag there.
static void dsv41_hc_send(const volatile TtDsv41MoeJob &job, uint32_t exchange, uint32_t partials) {
    const HcRows s = dsv41_hc_rows(job);
    const uint32_t local = noc_local_coord(NOC0_BASE), next = tt_nonce_add(job.nonce, exchange + 1u),
                   buffer = exchange % 2u;
    for (uint32_t i = 0; i < s.rows; ++i) {
#if defined(TT_FW_PREFILL)
        sum_record_home(partials + i * TT_DSV41_HC_PARTIAL_BYTES + TT_DSV41_HC_PARTIAL_FLAG, i);
#endif
        *(volatile uint32_t *)(partials + i * TT_DSV41_HC_PARTIAL_BYTES + TT_DSV41_HC_PARTIAL_FLAG) = next;
    }
    settle(partials + (s.rows - 1u) * TT_DSV41_HC_PARTIAL_BYTES + TT_DSV41_HC_PARTIAL_FLAG);
    for (uint32_t i = 0; i < s.rows; ++i) {
        const uint32_t row = s.first + i, owner = job.owner_coord[row / s.column_rows];
        const uint32_t column_row = row % s.column_rows, src = partials + i * TT_DSV41_HC_PARTIAL_BYTES;
        noc_write_ordered(NOC0_BASE, local, owner, dsv41_owner_partials(buffer, s.place, column_row), src,
                          TT_DSV41_HC_PARTIAL_BYTES, DSV41_HC_CREDIT_ID);
        noc_write_ordered(NOC0_BASE, local, owner, dsv41_owner_partial_flag(buffer, column_row),
                          src + TT_DSV41_HC_PARTIAL_FLAG, 16u, DSV41_HC_CREDIT_ID);
    }
}

// A member's NoC 0 reads: a summer's of its column owners' partials and flags, a reducer's of its router tiles' (the
// strips' reads keep their own setup of the read buffer: put back after these).
#define DSV41_PULL_ID 13u
static_assert(DSV41_PULL_ID >= TT_DSV41_MOE_FLIGHT && DSV41_PULL_ID != DSV41_HC_CREDIT_ID &&
              DSV41_PARK_READ_ID >= TT_DSV41_MOE_FLIGHT && DSV41_PARK_READ_ID != DSV41_PULL_ID &&
              DSV41_PARK_READ_ID != DSV41_HC_CREDIT_ID);

static void dsv41_pull_as(uint32_t local, uint32_t coord, uint32_t src, uint32_t dst, uint32_t bytes, uint32_t id) {
    noc_read(NOC0_BASE, local, coord, src, dst, bytes, id);
    noc_wait_accepted(NOC0_BASE, NOC_READ_BUF);
    noc_wr(NOC0_BASE, NOC_READ_BUF, NOC_CTRL, NOC_CTRL_RD_NONPOSTED);
}

static void dsv41_pull(uint32_t local, uint32_t coord, uint32_t src, uint32_t dst, uint32_t bytes) {
    dsv41_pull_as(local, coord, src, dst, bytes, DSV41_PULL_ID);
}

// Whether every other place's records of the summer's rows of its exchange `exchange` are at their column owners: the
// flags of each (owner, piece) its rows are in (buffer exchange % 2's of TT_DSV41_OWNER_HC_PIECE_FLAGS_ADDR, at most
// two) read to TT_DSV41_HC_MIX_FLAGS_ADDR.
static bool dsv41_hc_partials_in(const volatile TtDsv41MoeJob &job, uint32_t exchange) {
    const HcRows s = dsv41_hc_rows(job);
    const uint32_t local = noc_local_coord(NOC0_BASE), next = tt_nonce_add(job.nonce, exchange + 1u);
    uint32_t reads = 0, last = ~0u;
    for (uint32_t i = 0; i < s.rows; ++i) {
        const uint32_t row = s.first + i, owner = row / s.column_rows;
        const uint32_t piece = row % s.column_rows / TT_DSV41_HC_PIECE_ROWS,
                       key = owner * TT_DSV41_OWNER_HC_PIECES + piece;
        if (key == last) {
            continue;
        }
        last = key;
        dsv41_pull(local, job.owner_coord[owner], dsv41_owner_piece_flag(exchange % 2u, piece, 0u),
                   TT_DSV41_HC_MIX_FLAGS_ADDR + reads * TT_DSV41_BLOCK_CHIPS * 16u, TT_DSV41_BLOCK_CHIPS * 16u);
        ++reads;
    }
    noc_wait_reads(NOC0_BASE, DSV41_PULL_ID);
    FENCE();
    for (uint32_t k = 0; k < reads; ++k) {
        for (uint32_t place = 0; place < TT_DSV41_BLOCK_CHIPS; ++place) {
            const uint32_t flag = TT_DSV41_HC_MIX_FLAGS_ADDR + (k * TT_DSV41_BLOCK_CHIPS + place) * 16u;
            if (place != s.place && *(const volatile uint32_t *)flag != next) {
                return false;
            }
        }
    }
    return true;
}

// The 8 places' records of the summer's rows of its exchange `exchange` (all in) from their column owners into
// TT_DSV41_HC_MIX_PARTIALS_ADDR ([place][TT_DSV41_SUMMER_ROWS]).
static void dsv41_hc_pull(const volatile TtDsv41MoeJob &job, uint32_t exchange) {
    const HcRows s = dsv41_hc_rows(job);
    const uint32_t local = noc_local_coord(NOC0_BASE);
    noc_wait_done(NOC0_BASE, DSV41_HC_CREDIT_ID);
    for (uint32_t place = 0; place < TT_DSV41_BLOCK_CHIPS; ++place) {
        for (uint32_t i = 0, n = 0; i < s.rows; i += n) {
            const uint32_t row = s.first + i, column_row = row % s.column_rows;
            n = s.rows - i < s.column_rows - column_row ? s.rows - i : s.column_rows - column_row;
            dsv41_pull(local, job.owner_coord[row / s.column_rows],
                       dsv41_owner_partials(exchange % 2u, place, column_row),
                       TT_DSV41_HC_MIX_PARTIALS_ADDR + (place * TT_DSV41_SUMMER_ROWS + i) * TT_DSV41_HC_PARTIAL_BYTES,
                       n * TT_DSV41_HC_PARTIAL_BYTES);
        }
    }
    noc_wait_reads(NOC0_BASE, DSV41_PULL_ID);
    FENCE();
}

// Site `site`'s mix of each of the summer's rows from its exchange `exchange` (the site's dots', its 8 places'
// partials in): the partials into its stages, each row's 25 sums in chip order, its inverse RMS, the mix kernel under
// the site's params (TT_DSV41_MOE_HC_PARAMS_ADDR, the broadcaster's) with the rows on lanes and each row's mix to
// dsv41_sum_mix(row, site).
static void dsv41_hc_mix(const volatile TtDsv41MoeJob &job, uint32_t exchange, uint32_t site) {
    const HcRows s = dsv41_hc_rows(job);
    const auto lane = [](uint32_t r) { return r / 8u * 16u + r % 8u * 2u; };
    dsv41_hc_pull(job, exchange);
    const volatile float *partials = (const volatile float *)TT_DSV41_HC_MIX_PARTIALS_ADDR;
    volatile float *in = (volatile float *)TT_DSV41_HC_MIX_IN_ADDR;
    for (uint32_t r = 0; r < s.rows; ++r) {
        for (uint32_t q = 0; q < TT_DSV41_MHC_MIX_IN; ++q) {
            float sum = partials[r * TT_DSV41_HC_PARTIAL_WORDS + q];
            for (uint32_t place = 1; place < TT_DSV41_BLOCK_CHIPS; ++place) {
                sum += partials[(place * TT_DSV41_SUMMER_ROWS + r) * TT_DSV41_HC_PARTIAL_WORDS + q];
            }
            in[q * 64u + lane(r)] = q < TT_DSV41_HC_SQUARES ? sum : dsv41_inverse_rms(sum, TT_DSV41_HC_VALUES);
        }
    }
    static_assert(TT_DSV41_HC_SQUARES + 1u == TT_DSV41_MHC_MIX_IN);
    settle(TT_DSV41_HC_MIX_IN_ADDR + (TT_DSV41_HC_SQUARES * 64u + lane(s.rows - 1u)) * 4u);
    summer_unpack_f32(TT_DSV41_HC_MIX_IN_ADDR, TT_DSV41_MHC_MIX_IN);
    wait_tensix(WAIT_UNPACK0);
    PHYS_WR32(PC_BUF(1u), DSV41_MATH_MHC_MIX);
    PHYS_WR32(PC_BUF(1u), TT_DSV41_MOE_HC_PARAMS_ADDR);
    pcbuf_wait_idle(1u);
    pack_dst_rows(0u, TT_DSV41_MHC_DOTS * 4u, TT_DSV41_HC_MIX_OUT_ADDR, 64u);
    FENCE();
    const volatile uint32_t *out = (const volatile uint32_t *)TT_DSV41_HC_MIX_OUT_ADDR;
    for (uint32_t r = 0; r < s.rows; ++r) {
        volatile uint32_t *mix = (volatile uint32_t *)dsv41_sum_mix(r, site);
        for (uint32_t q = 0; q < TT_DSV41_MHC_DOTS; ++q) {
            mix[q] = out[q * 64u + lane(r)];
        }
    }
    pack_source_y_stride(0u);
}

// The summer's dots of site sequence q that are ready (all of them with `wait`, reading strips meanwhile): its slots
// (dsv41_hc_take) and, once all are in, its partials sent (dsv41_hc_send). Whether they are sent.
static bool dsv41_hc_site_dots(const volatile TtDsv41MoeJob &job, ByteRing &r, HcSummer &h, uint32_t q, bool wait) {
#if defined(TT_FW_PREFILL)
    // Under W + N a phase B asks for its site after the next pass's FFN site was sent (pf_hc_before_closed).
    if (pf_under && h.sent > q) {
        return true;
    }
#endif
    dsv41_hc_take(job, r, h, q, wait);
    if (h.taken < (q + 1u) * TT_DSV41_HC_SLOTS) {
        return false;
    }
    if (h.sent != q + 1u) {
        // With dot members the site's partials are theirs to send.
        if (!hc_dot_members()) {
            dsv41_hc_send(job, dsv41_hc_exchange(job, q), TT_DSV41_MOE_HC_PARTIALS_ADDR);
        }
        h.sent = q + 1u;
#if TT_DSV41_LOWLAT
        // An FFN site's dots sent, in its pass's profile word 6 (the means' and Engram's stamps come after it).
        if (q % TT_DSV41_SITES == TT_DSV41_SITE_FFN) {
            dsv41_sum_stamps(q / TT_DSV41_SITES)[6] = wall_clock();
        }
#endif
    }
    return true;
}

#if defined(TT_FW_PREFILL)
static void dsv41_hc_work(const volatile TtDsv41MoeJob &job, ByteRing &r, HcSummer &h, uint32_t pass, uint32_t site,
                          bool wait);
// Under W + N (pf_under), whether the site before pass `pass`'s FFN site, the attention site of the pass before, is
// closed on the summer: its dots taken, its partials sent and its last credits given, which this makes where its slots
// are in (all of it with `wait`). A prefill site's mixes are its rows' column owners' and no stage is read after its
// dots, so its credits do not wait for the phase B that follows the member's units, and the FFN site's slots come
// under them. Whose streams lie in L1 then: the cohort before's went to their records at the attention site's last
// slot, and the FFN site's take reads its own cohort's in from theirs and writes them back at its last
// (sum_record_streams_in, sum_record_dots). Always in a launch without the setting, whose phase B is whole before the
// site's first take.
static bool pf_hc_before_closed(const volatile TtDsv41MoeJob &job, ByteRing &r, HcSummer &h, uint32_t pass, bool wait) {
    const uint32_t q = dsv41_hc_sequence(pass, TT_DSV41_SITE_FFN);
    if (!pf_under || h.mixed >= q) {
        return true;
    }
    dsv41_hc_work(job, r, h, pass - 1u, TT_DSV41_SITE_ATTENTION, wait);
    return h.mixed >= q;
}

// Under W + N, whether no site's take is in hand on the summer, its slots that are in taken first: a phase B reads its
// own cohort's streams in where a take in hand, the next pass's FFN site's, holds the other's. Always without the
// setting, where no take is in hand at a phase B.
static bool pf_hc_take_whole(const volatile TtDsv41MoeJob &job, ByteRing &r, HcSummer &h) {
    if (!pf_under) {
        return true;
    }
    if (h.taken % TT_DSV41_HC_SLOTS != 0u) {
        dsv41_hc_take(job, r, h, h.taken / TT_DSV41_HC_SLOTS, false);
    }
    return h.taken % TT_DSV41_HC_SLOTS == 0u;
}
#endif

// The summer's hc_fn work of pass `pass`'s site `site` that is ready (all of it with `wait`, reading strips
// meanwhile): its dots (dsv41_hc_site_dots), and once every place's partials are in (dsv41_hc_ready may have seen
// them) the site's mixes (dsv41_hc_mix) and its last two slots' credits (dsv41_sum_engram's to give after the FFN
// site of a pass with an Engram module, whose keys the stages hold). Between strips the matmul's configuration is its
// caller's to restore, as after a site.
static void dsv41_hc_work(const volatile TtDsv41MoeJob &job, ByteRing &r, HcSummer &h, uint32_t pass, uint32_t site,
                          bool wait) {
    const uint32_t q = dsv41_hc_sequence(pass, site);
#if defined(TT_FW_PREFILL)
    // Under W + N the FFN site's slots follow the attention site before it, closed ahead of its phase B.
    if (site == TT_DSV41_SITE_FFN && !pf_hc_before_closed(job, r, h, pass, wait)) {
        return;
    }
#endif
    if (!dsv41_hc_site_dots(job, r, h, q, wait)) {
        return;
    }
#if defined(TT_FW_PREFILL)
    // The rows' column owners make the site's mixes (sum_record_mixer_main): no stage is read after its dots, but
    // Engram's operands lie over the stages until the add (dsv41_sum_engram), which then gives the credits.
    if (h.mixed > q) {
        return;
    }
    h.mixed = q + 1u;
    if (site == TT_DSV41_SITE_ATTENTION || dsv41_engram_module(job, pass) == TT_DSV41_ENGRAM_MODULES) {
        dsv41_hc_credits(job, q);
    }
#else
    const uint32_t exchange = dsv41_hc_exchange(job, q);
    while (h.mixed != q + 1u) {
        if (h.in == q + 1u || dsv41_hc_partials_in(job, exchange)) {
#if TT_DSV41_LOWLAT
            // An FFN site's partials in, in its pass's profile word 7.
            if (site == TT_DSV41_SITE_FFN) {
                dsv41_sum_stamps(pass)[7] = wall_clock();
            }
#endif
            dsv41_hc_mix(job, exchange, site);
            h.mixed = q + 1u;
            if (site == TT_DSV41_SITE_ATTENTION || dsv41_engram_module(job, pass) == TT_DSV41_ENGRAM_MODULES) {
                dsv41_hc_credits(job, q);
            }
        } else if (!wait) {
            return;
        } else {
            byte_ring_pump(r);
        }
    }
#endif
}

// Whether the summer has hc_fn work of pass `pass`'s FFN site ready: its next slot in its stage, its partials to
// send, or its mixes to make (every place's partials in, then noted in h.in).
static bool dsv41_hc_ready(const volatile TtDsv41MoeJob &job, HcSummer &h, uint32_t pass) {
    const uint32_t seq = h.taken, q = dsv41_hc_sequence(pass, TT_DSV41_SITE_FFN);
#if defined(TT_FW_PREFILL)
    // None under W + N until the attention site before is closed (pf_hc_before_closed).
    if (pf_under && h.mixed < q) {
        return false;
    }
#endif
    if (seq < (q + 1u) * TT_DSV41_HC_SLOTS) {
        // With dot members the streams' way to their records is the work, and no stage line is written.
#if TT_DSV41_LOWLAT
        return hc_dot_members() || !tt_nonce_before(poll_word(dsv41_hc_line(job, seq)), tt_nonce_add(job.nonce, seq));
#else
        return hc_dot_members() || !tt_nonce_before(poll_word(dsv41_hc_line(seq)), tt_nonce_add(job.nonce, seq));
#endif
    }
    if (h.sent != q + 1u) {
        return true;
    }
    if (h.mixed == q + 1u || !dsv41_hc_partials_in(job, dsv41_hc_exchange(job, q))) {
        return false;
    }
    h.in = q + 1u;
    return true;
}

// The FFN site's hc_fn work ready between two strips (dsv41_hc_work), the matmul's configuration ended before it and
// begun again after.
template<typename Begin>
static void dsv41_hc_between(const volatile TtDsv41MoeJob &job, ByteRing &r, HcSummer &h, uint32_t pass, Begin begin) {
    if (!dsv41_hc_ready(job, h, pass)) {
        return;
    }
    matmul_end();
    dsv41_hc_work(job, r, h, pass, TT_DSV41_SITE_FFN, false);
    begin();
}

// F32 as BRISC computes it, for dsv41_engram_gate; one copy of the rsqrt for a gate's three.
struct Dsv41EngramOps {
    static float fma(float a, float b, float c) {
        return __builtin_fmaf(a, b, c);
    }
    static float mul(float a, float b) {
        return a * b;
    }
    [[gnu::noinline]] static float rsqrt(float x) {
        return rv32f_rsqrt_approx(x);
    }
};

// summer_unpack_bf16 of a chunk of 4 streams' values with the Dst row at run time: one copy for the streams and the
// keys, on the two passes a step with Engram's add.
static void engram_unpack_chunk(uint32_t addr, uint32_t dst) {
    wait_tensix(WAIT_UNPACK0);
    unpack0_config(DataFormat::BF16, 16u, 16u, 0u, false, false);
    unpack0_destination(16u);
    unpack_bf16_to_srca_bounds<TT_DSV41_MHC_K>();
    TTI_SETADC(1u, 1u, 1u, 0u);
    set_base_cfg(L1Base::Unpack0, addr);
    unpack_bf16_to_srca_block(0u);
    for (uint32_t r = 0; r < engram_chunk_rows; r += 8u) {
        tensix_instruction(TT_OP_MOVA2D(0u, r, 0u, 2u, dst + r));
    }
    TTI_CLEARDVALID(1u, 0u);
    wait_tensix(WAIT_UNPACK0 | WAIT_FPU);
    setup_f32_sfpu<DataFormat::FP32>();
}

// A summer row's Engram sums: each chunk of its streams against its keys at `keys` ([chunk][stream][128] BF16)
// and the gate weights at `weights` ([chunk][stream][128] F32) on TRISC1, the totals packed at `scratch`
// (TT_DSV41_ENGRAM_SCRATCH_BYTES) and left at `sums`.
static void engram_row_sums(uint32_t row, uint32_t keys, uint32_t weights, uint32_t scratch, volatile float *sums) {
    for (uint32_t c = 0; c < TT_DSV41_SITE_CHUNKS; ++c) {
        wait_tensix(WAIT_SFPU);
        engram_unpack_chunk(dsv41_sum_streams(row, c), 0u);
        engram_unpack_chunk(keys + c * TT_DSV41_MHC_K * 2u, engram_key_row);
        set_base_cfg(L1Base::Unpack0, weights);
        unpack_f32_to_dst_blocks(c * mhc_k_blocks, mhc_k_blocks, engram_w_row);
        wait_tensix(WAIT_UNPACK0);
        PHYS_WR32(PC_BUF(1u), DSV41_MATH_ENGRAM_SUMS);
        PHYS_WR32(PC_BUF(1u), (c == 0u ? engram_first : 0u) | (c + 1u == TT_DSV41_SITE_CHUNKS ? engram_last : 0u));
        pcbuf_wait_idle(1u);
    }
    pack_totals(engram_sums_row, TT_DSV41_ENGRAM_SUM_WORDS, scratch);
    for (uint32_t q = 0; q < TT_DSV41_ENGRAM_SUM_WORDS; ++q) {
        sums[q] = packed_total(scratch, q);
    }
    pack_source_y_stride(0u);
}

// The summer's rows whose token is a staged id, an image's row: bit cohort x TT_DSV41_SUMMER_ROWS + row, as each
// cohort's start found them. Decode's step is one cohort, its rows' staged ids a user's tail rows
// (dsv41_dram_tail_id).
static uint32_t sum_image_rows;
#if defined(TT_FW_PREFILL)
static_assert(TT_DSV41_PF_GROUP_MAX * TT_DSV41_SUMMER_ROWS <= 32u);
#endif
// The cohort of pass `pass`'s rows among those bits: its group's under prefill, 0 in decode's step.
static uint32_t sum_cohort(uint32_t pass) {
#if defined(TT_FW_PREFILL)
    return pf_pass_cohort(pass);
#else
    (void)pass;
    return 0u;
#endif
}

// Row `row`'s gates (F32 bits) from the places' sums of it in the table at `table` ([place][TT_DSV41_SUMMER_ROWS]
// TT_DSV41_HC_PARTIAL_BYTES, as dsv41_hc_pull leaves the places' records), added in place order.
static void engram_row_gates(const volatile float *table, uint32_t row, volatile uint32_t *gates) {
    for (uint32_t j = 0; j < TT_DSV41_MHC_STREAMS; ++j) {
        float sum[TT_DSV41_ENGRAM_SUMS];
        for (uint32_t s = 0; s < TT_DSV41_ENGRAM_SUMS; ++s) {
            const volatile float *place = table + row * TT_DSV41_HC_PARTIAL_WORDS + j * TT_DSV41_ENGRAM_SUMS + s;
            sum[s] = place[0];
            for (uint32_t p = 1; p < TT_DSV41_BLOCK_CHIPS; ++p) {
                sum[s] = sum[s] + place[p * TT_DSV41_SUMMER_ROWS * TT_DSV41_HC_PARTIAL_WORDS];
            }
        }
        // dsv41_inverse_rms of each sum of squares.
        float scale[2];
        for (uint32_t s = 0; s < 2u; ++s) {
            scale[s] =
                Dsv41EngramOps::rsqrt(__builtin_fmaf(sum[1u + s], 1.0f / float(TT_DSV41_DIM), TT_DSV41_NORM_EPS));
        }
        gates[j] = dsv41_engram_f32_bits(dsv41_engram_gate<Dsv41EngramOps>(sum[0], scale[0], scale[1]));
    }
}

// The summer's rows' keys and values of Engram `module` from the park (dsv41_engram_park) to
// TT_DSV41_ENGRAM_KV_ADDR, a row's slots in turn: a read a column job and row, issued here and awaited by
// dsv41_sum_engram.
static void dsv41_engram_pull(const volatile TtDsv41MoeJob &job, uint32_t module) {
    const HcRows s = dsv41_hc_rows(job);
#if TT_DSV41_LOWLAT
    const uint32_t local = noc_local_coord(NOC0_BASE), block_rows = dsv41_job_block_rows(job);
#else
    const uint32_t local = noc_local_coord(NOC0_BASE), block_rows = dsv41_block_rows(job.users);
#endif
    uint32_t to = TT_DSV41_ENGRAM_KV_ADDR;
    for (uint32_t row = 0; row < s.rows; ++row) {
        const Dsv41SpanRow at = dsv41_row_in_half(block_rows, s.first + row);
        for (uint32_t slot = 0; slot < TT_DSV41_ENGRAM_PARK_JOBS; ++slot, to += TT_DSV41_ENGRAM_PARK_ROW_BYTES) {
            dsv41_pull(local, tt_bh_dram_coord(slot % TT_BH_DRAM_CHANNELS, job.sum_index % TT_BH_DRAM_ENDPOINTS),
                       dsv41_engram_park(module, at.span, slot) + at.row * TT_DSV41_ENGRAM_PARK_ROW_BYTES, to,
                       TT_DSV41_ENGRAM_PARK_ROW_BYTES);
        }
    }
}

// Engram's add on the summer's rows after pass `pass`'s FFN expand, its weights, keys and values read
// (dsv41_sum, dsv41_engram_pull): each row's sums to its column owner as the summer's exchange after the pass's dots',
// and once the 8 places' are in, its gates. The add is the site's own arithmetic: the row's value (FP32) in the place
// of the sublayer's y, its gates as the row's FFN mix's post, and comb the identity over that mix, its pre kept, so the
// site again (dsv41_sum's) leaves each stream plus its gate times the value and x from those. Then the pass's last two
// slots' credits, which dsv41_hc_work left for here. Reads strips while it waits for the places.
static void dsv41_sum_engram(const volatile TtDsv41MoeJob &job, ByteRing &r, uint32_t pass) {
    const HcRows s = dsv41_hc_rows(job);
    const uint32_t q = dsv41_hc_sequence(pass, TT_DSV41_SITE_FFN), exchange = dsv41_hc_exchange(job, q) + 1u;
    volatile uint32_t *stamp = dsv41_sum_stamps(pass), *y = (volatile uint32_t *)TT_DSV41_MOE_SUM_Y_ADDR;
    noc_wait_reads(NOC0_BASE, DSV41_PULL_ID);
    FENCE();
    for (uint32_t i = 0; i < s.rows; ++i) {
        engram_row_sums(i, TT_DSV41_ENGRAM_KV_ADDR + i * TT_DSV41_ENGRAM_KV_BYTES, TT_DSV41_ENGRAM_W_ADDR,
                        TT_DSV41_ENGRAM_SCRATCH_ADDR,
                        (volatile float *)(TT_DSV41_ENGRAM_SUMS_ADDR + i * TT_DSV41_HC_PARTIAL_BYTES));
    }
    dsv41_hc_send(job, exchange, TT_DSV41_ENGRAM_SUMS_ADDR);
    stamp[6] = wall_clock();
    // A row's value follows its keys.
    const volatile uint16_t *value = (const volatile uint16_t *)(TT_DSV41_ENGRAM_KV_ADDR + TT_DSV41_HC_K * 2u);
    for (uint32_t i = 0; i < s.rows * TT_DSV41_SLICE; ++i) {
        y[i] = uint32_t(value[i / TT_DSV41_SLICE * (TT_DSV41_ENGRAM_KV_BYTES / 2u) + i % TT_DSV41_SLICE]) << 16;
    }
    settle((uint32_t)&y[s.rows * TT_DSV41_SLICE - 1u]);
    while (!dsv41_hc_partials_in(job, exchange)) {
        byte_ring_pump(r);
    }
    dsv41_hc_pull(job, exchange);
    stamp[7] = wall_clock();
    for (uint32_t i = 0; i < s.rows; ++i) {
        volatile TtDsv41MhcMix &mix = *(volatile TtDsv41MhcMix *)dsv41_sum_mix(i, TT_DSV41_SITE_FFN);
        engram_row_gates((const volatile float *)TT_DSV41_HC_MIX_PARTIALS_ADDR, i, mix.post);
        // An image's row takes no add (the release shuts its gate).
        for (uint32_t j = 0; j < TT_DSV41_MHC_STREAMS; ++j) {
            mix.post[j] = sum_image_rows >> (sum_cohort(pass) * TT_DSV41_SUMMER_ROWS + i) & 1u ? 0u : mix.post[j];
        }
        for (uint32_t k = 0; k < TT_DSV41_MHC_STREAMS * TT_DSV41_MHC_STREAMS; ++k) {
            ((volatile uint32_t *)mix.comb)[k] = k % (TT_DSV41_MHC_STREAMS + 1u) ? 0u : std::bit_cast<uint32_t>(1.0f);
        }
    }
    settle(dsv41_sum_mix(s.rows - 1u, TT_DSV41_SITE_ATTENTION) - 4u);
    dsv41_hc_credits(job, q);
}

// The summer's sites' norm weights of pass `pass`, its place's slices from the chip's DRAM into their rows: the two
// sites' of the pass's layer slot (dsv41_dram_slot_norms_addr), or at a step's end (TT_DSV41_STEP_END) the final
// norm's (dsv41_dram_final_norm) in the FFN site's row, the only site an end runs; a draft step's end reads the
// drafter's own (dsv41_dram_draft_final_norm).
static void dsv41_sum_norms(const volatile TtDsv41MoeJob &job, uint32_t pass, bool ends) {
    constexpr uint32_t rows = TT_DSV41_MOE_SUM_NORMS_ADDR, row_bytes = TT_DSV41_SLICE * 4u;
    static_assert(rows % 64u == 0u && row_bytes % 64u == 0u && TT_DSV41_SITE_FFN == 0u &&
                  dsv41_dram_final_norm_bytes == row_bytes &&
                  dsv41_dram_table_bytes[dsv41_dram_site_norms] == TT_DSV41_SITES * row_bytes);
    const Dsv41DramRange end_norm =
        job.step_ends & TT_DSV41_STEP_DRAFT ? dsv41_dram_draft_final_norm() : dsv41_dram_final_norm();
    const uint32_t src = ends ? uint32_t(end_norm.addr) : dsv41_dram_slot_norms_addr(dsv41_table_row(job, pass));
    dsv41_pull(noc_local_coord(NOC0_BASE), job.weight_coord, src, rows, ends ? row_bytes : TT_DSV41_SITES * row_bytes);
    noc_wait_reads(NOC0_BASE, DSV41_PULL_ID);
    FENCE();
}

// The step's start on a summer (TT_DSV41_STEP_START), in the place of pass 0's sum: its rows' tokens from their
// users' lines at their column owners (TtDsv41UserLine, a row's into the exponents' stage, pulled again until every
// line's step word shows the launch's nonce: the accept before it has then left the line whole), each token's
// embedding columns of
// the summer's place from the chip's DRAM into the row's 4 streams, a chunk a read, then y zero and the rows' FFN
// mixes dsv41_start_mix, so the site leaves the streams and collapses to stream 0, and x_attn out (dsv41_sum_x_attn).
// A staged id (dsv41_dram_staged_id) is an image's row, laid behind the embedding table, which its summer marks
// (sum_image_rows); any other token past the vocabulary fails TT_EP32_ERROR_JOB. A draft step's
// (TT_DSV41_STEP_DRAFT) rows past a user's first are the noise token's (TT_DSV41_DRAFT_NOISE_TOKEN): of a line it
// takes the step word and the anchor alone, a staged id marked as at a verify. Under the pairs a stream's first row is
// its pair's (dsv41_stream_row).
#if defined(TT_FW_PREFILL)
// A cohort's start past the first (a group's): the summer's rows' tokens from the chip's token table
// (TtDsv41PfTokenHeader), the cohort the table's step, read as whole 64 B lines behind the header's into the lines'
// stage; where its first row's token then lies. A header that is not the launch's, or holds no such step, fails
// TT_EP32_ERROR_JOB.
static const volatile uint32_t *pf_start_tokens(const volatile TtDsv41MoeJob &job, const HcRows &s, uint32_t cohort) {
    constexpr uint32_t stage = (TT_DSV41_SUM_EXPONENTS_STAGE + 63u) & ~63u, header_bytes = sizeof(TtDsv41PfTokenHeader);
    static_assert(header_bytes == 64u && TT_DSV41_SUMMER_ROWS * 4u <= 64u &&
                  stage + header_bytes + 128u <= TT_DSV41_SUM_EXPONENTS_STAGE + TT_DSV41_SUM_RUNS * 3u * 64u);
    const uint32_t local = noc_local_coord(NOC0_BASE),
                   coord = tt_bh_dram_coord(TT_DSV41_PF_TOKENS_CHANNEL, job.sum_index % TT_BH_DRAM_ENDPOINTS),
                   at = dsv41_pf_tokens_dram(dsv41_job_shape.block_rows, cohort, 0u) + s.first * 4u;
    dsv41_pull(local, coord, TT_DSV41_PF_TOKENS_DRAM_ADDR, stage, header_bytes);
    dsv41_pull(local, coord, at & ~63u, stage + header_bytes, 128u);
    noc_wait_reads(NOC0_BASE, DSV41_PULL_ID);
    FENCE();
    const volatile TtDsv41PfTokenHeader &header = *(const volatile TtDsv41PfTokenHeader *)stage;
    if (header.nonce != job.nonce || cohort >= header.steps) {
        ep32_fail(TT_EP32_ERROR_JOB);
    }
    return (const volatile uint32_t *)(stage + header_bytes + at % 64u);
}

// Pass `pass`'s: a group's cohort's start, its tokens the chip's token table's past the first (pf_start_tokens).
static void dsv41_sum_start(const volatile TtDsv41MoeJob &job, uint32_t pass) {
#else
static void dsv41_sum_start(const volatile TtDsv41MoeJob &job) {
    constexpr uint32_t pass = 0u;
#endif
    constexpr uint32_t chunk_bytes = TT_DSV41_MHC_COLS * 2u, stage = TT_DSV41_SUM_EXPONENTS_STAGE;
    constexpr uint32_t line_bytes = sizeof(TtDsv41UserLine);
    static_assert(TT_DSV41_SUMMER_ROWS * line_bytes <= TT_DSV41_SUM_RUNS * 3u * 64u && chunk_bytes % 64u == 0u &&
                  dsv41_dram_embedding_row_bytes == TT_DSV41_BLOCK_CHIPS * TT_DSV41_SITE_CHUNKS * chunk_bytes &&
                  TT_DSV41_DRAFT_NOISE_TOKEN < dsv41_dram_vocab);
    const HcRows s = dsv41_hc_rows(job);
    const uint32_t local = noc_local_coord(NOC0_BASE), user_rows = job.user_rows, nonce = job.nonce;
    volatile uint32_t *stamp = dsv41_sum_stamps(pass);
#if defined(TT_FW_PREFILL)
    if (pass == 0u) {
        sum_record_begin();
    }
#endif
    dsv41_sum_norms(job, pass, false);
    stamp[0] = wall_clock();
#if defined(TT_FW_PREFILL)
    const volatile uint32_t *tokens = pass ? pf_start_tokens(job, s, pf_pass_cohort(pass)) : nullptr;
    for (bool whole = tokens != nullptr; !whole;) {
#else
    for (bool whole = false; !whole;) {
#endif
        for (uint32_t i = 0; i < s.rows; ++i) {
            const uint32_t row = s.first + i;
            dsv41_pull(local, job.owner_coord[row / s.column_rows],
                       dsv41_owner_user_line(row % s.column_rows / user_rows), stage + i * line_bytes, line_bytes);
        }
        noc_wait_reads(NOC0_BASE, DSV41_PULL_ID);
        FENCE();
        whole = true;
        for (uint32_t i = 0; i < s.rows; ++i) {
            whole = whole && *(const volatile uint32_t *)(stage + i * line_bytes) == nonce;
        }
    }
    for (uint32_t i = 0; i < s.rows; ++i) {
        const uint32_t user_row = (s.first + i) % user_rows;
#if TT_DSV41_LOWLAT
        const bool pairs = dsv41_moe_pairs(job);
        uint32_t token = (job.step_ends & TT_DSV41_STEP_DRAFT) && dsv41_stream_row(pairs, user_rows, s.first + i)
#else
        uint32_t token = (job.step_ends & TT_DSV41_STEP_DRAFT) && user_row
#endif
                             ? TT_DSV41_DRAFT_NOISE_TOKEN
                             : ((const volatile TtDsv41UserLine *)(stage + i * line_bytes))->token[user_row];
#if defined(TT_FW_PREFILL)
        token = tokens ? tokens[i] : token;
#endif
        // A staged id is an image's row, laid behind the embedding table: its summer shuts the row's Engram gates.
        constexpr uint32_t ids = dsv41_dram_vocab + dsv41_dram_staged_rows;
        const uint32_t bit = 1u << (sum_cohort(pass) * TT_DSV41_SUMMER_ROWS + i);
        sum_image_rows = token >= dsv41_dram_vocab ? sum_image_rows | bit : sum_image_rows & ~bit;
        if (token >= ids) {
            ep32_fail(TT_EP32_ERROR_JOB);
            token = 0u;
        }
        const uint32_t coord =
            tt_bh_dram_coord(dsv41_dram_embedding_channel(token), job.sum_index % TT_BH_DRAM_ENDPOINTS);
        const uint32_t columns = uint32_t(dsv41_dram_embedding_addr(token)) + s.place * TT_DSV41_SLICE * 2u;
        for (uint32_t k = 0; k < TT_DSV41_SITE_CHUNKS * TT_DSV41_MHC_STREAMS; ++k) {
            const uint32_t c = k / TT_DSV41_MHC_STREAMS, j = k % TT_DSV41_MHC_STREAMS;
            dsv41_pull(local, coord, columns + c * chunk_bytes, dsv41_sum_streams(i, c) + j * chunk_bytes, chunk_bytes);
        }
    }
    noc_wait_reads(NOC0_BASE, DSV41_PULL_ID);
    static constexpr TtDsv41MhcMix start = dsv41_start_mix();
    volatile uint32_t *y = (volatile uint32_t *)TT_DSV41_MOE_SUM_Y_ADDR;
    for (uint32_t i = 0; i < s.rows * TT_DSV41_SLICE; ++i) {
        y[i] = 0u;
    }
    for (uint32_t i = 0; i < s.rows * TT_DSV41_MIX_BYTES / 4u; ++i) {
        const uint32_t row = i / (TT_DSV41_MIX_BYTES / 4u), word = i % (TT_DSV41_MIX_BYTES / 4u);
        ((volatile uint32_t *)dsv41_sum_mix(row, TT_DSV41_SITE_FFN))[word] = ((const uint32_t *)&start)[word];
    }
    settle(dsv41_sum_mix(s.rows - 1u, TT_DSV41_SITE_ATTENTION) - 4u);
    stamp[1] = wall_clock();
    dsv41_sum_x_attn(job, s, pass, dsv41_job_compresses(job, pass));
}

// The candidates of block rows first.. first + rows - 1 from place `place` (at src, TT_DSV41_CANDIDATE_ROW_BYTES a row)
// to the rows' owners on the chip at block place `here` of `users` users (TtDsv41Route), in buffer `buffer`, by
// write(coord, dst, src, bytes): each group's (dsv41_route_group_users) of them, then its flag from `flag`. A group's
// users are in the rows wholly or not at all. None on a chip that homes no row.
template<typename Write>
static bool dsv41_push_candidates(Write write, const uint32_t *owner_coord, const Dsv41Shape &s, uint32_t here,
                                  uint32_t place, uint32_t buffer, uint32_t first, uint32_t rows, uint32_t src,
                                  uint32_t flag) {
#if TT_DSV41_LOWLAT
    if (here >= s.homes) {
        return true;
    }
#endif
    const uint32_t group = dsv41_route_group_users(s.owner_rows, s.wave_rows);
    for (uint32_t chip_row = 0; chip_row < s.chip_rows; chip_row += group) {
        const Dsv41RowHome home = dsv41_chip_row_home(s, here, chip_row);
        const uint32_t begin = dsv41_chip_block_row(s, here, chip_row), coord = owner_coord[home.owner],
                       user = home.user;
        if (begin + group <= first || begin >= first + rows) {
            continue;
        }
        if (begin < first || begin + group > first + rows) {
            return false;
        }
        write(coord, dsv41_route_candidates(buffer, place, user), src + (begin - first) * TT_DSV41_CANDIDATE_ROW_BYTES,
              group * TT_DSV41_CANDIDATE_ROW_BYTES);
        write(coord, dsv41_route_flag(buffer, place, user / group), flag, 16u);
    }
    return true;
}

// The reducer's next piece: of router layer `layer` (the AG8 behind pass `layer`'s sums) its j-th, piece
// reduce_index + 8 j, and whether its scales are made and the layer's biases laid; and when it last polled its router
// tiles, at most every DSV41_REDUCE_POLL cycles.
struct Dsv41Reducer {
    uint32_t layer, j, polled;
    bool scaled, biased;
    // The rows of a piece that hold bias_vl in the biases' plane, bit a row: an image's rows of the piece before.
    uint32_t images = 0u;
#if !defined(TT_FW_PREFILL)
    // Decode's: the j-th piece's image rows of the step (dsv41_piece_images), read once a step, bit j `seen`.
    uint32_t seen = 0u;
    uint8_t piece_images[TT_DSV41_REDUCER_PIECES] = {};
#endif
};
#define DSV41_REDUCE_POLL 512u
// A reducer's writes of its candidates to their column owners.
#define DSV41_REDUCE_ID 10u
static_assert(DSV41_REDUCE_ID >= TT_DSV41_MOE_FLIGHT && DSV41_REDUCE_ID != broadcast_id);

// Whether piece `piece` of router layer `layer` is in at every router tile, its x and squares or with `partials` its
// section's partials (their flags or done words pulled to TT_DSV41_REDUCE_DONE_ADDR), and the member's gather has
// sent the layer's downs, whose place its planes take.
static bool dsv41_reduce_in(const volatile TtDsv41MoeJob &job, uint32_t layer, uint32_t piece, bool partials) {
#if defined(TT_FW_PREFILL)
    // Under W + N a layer's reduction follows the units of the pass after it, whose downs lie where its planes go.
    const uint32_t downs = layer + (pf_under && layer + 1u < job.passes ? 1u : 0u);
    if (tt_nonce_before(poll_word(TT_DSV41_MOE_SENT_ADDR), tt_nonce_add(job.nonce, downs))) {
#else
    if (tt_nonce_before(poll_word(TT_DSV41_MOE_SENT_ADDR), tt_nonce_add(job.nonce, layer))) {
#endif
        return false;
    }
    const uint32_t local = noc_local_coord(NOC0_BASE), want = tt_nonce_add(job.nonce, dsv41_fed_pass(layer));
    const uint32_t src = partials ? dsv41_router_done(0u) : dsv41_router_flag(layer % 2u, piece);
    for (uint32_t q = 0; q < TT_DSV41_BLOCK_CHIPS; ++q) {
        dsv41_pull(local, job.router_coord[q], src, TT_DSV41_REDUCE_DONE_ADDR + q * TT_DSV41_ROUTER_DONE_BYTES,
                   TT_DSV41_ROUTER_DONE_BYTES);
    }
    noc_wait_reads(NOC0_BASE, DSV41_PULL_ID);
    FENCE();
    const uint32_t word = partials ? dsv41_router_done(piece / TT_DSV41_ROUTER_MAX_PIECES) - dsv41_router_done(0u) : 0u;
    for (uint32_t q = 0; q < TT_DSV41_BLOCK_CHIPS; ++q) {
        if (*(const volatile uint32_t *)(TT_DSV41_REDUCE_DONE_ADDR + q * TT_DSV41_ROUTER_DONE_BYTES + word) != want) {
            return false;
        }
    }
    return true;
}

// The scales of piece `piece` of router layer `layer`: its places' squares pulled.
static void dsv41_reduce_scales(const volatile TtDsv41MoeJob &job, uint32_t layer, uint32_t piece) {
    constexpr uint32_t squares_bytes = TT_DSV41_AG8_ROWS * 4u;
    const uint32_t local = noc_local_coord(NOC0_BASE);
    for (uint32_t q = 0; q < TT_DSV41_BLOCK_CHIPS; ++q) {
        dsv41_pull(local, job.router_coord[q], dsv41_router_squares(layer % 2u, piece),
                   TT_DSV41_REDUCE_SQUARES_ADDR + q * squares_bytes, squares_bytes);
    }
    noc_wait_reads(NOC0_BASE, DSV41_PULL_ID);
    FENCE();
    router_scales(TT_DSV41_REDUCE_SQUARES_ADDR, TT_DSV41_REDUCE_PLANES_ADDR);
}

// Piece `piece` of router layer `layer`, the reducer's j-th, its scales made: its places' partials pulled, its rows'
// candidates to dsv41_reduce_candidates.
static void dsv41_reduce_piece(const volatile TtDsv41MoeJob &job, uint32_t layer, uint32_t j, uint32_t piece) {
    constexpr uint32_t plane_bytes = TT_DSV41_ROUTER_PIECE_VALUES * 4u;
    const uint32_t local = noc_local_coord(NOC0_BASE), parity = layer % 2u;
    for (uint32_t q = 0; q < TT_DSV41_BLOCK_CHIPS; ++q) {
        dsv41_pull(local, job.router_coord[q], dsv41_router_partials(piece),
                   TT_DSV41_REDUCE_PLANES_ADDR + q * plane_bytes, plane_bytes);
    }
    noc_wait_reads(NOC0_BASE, DSV41_PULL_ID);
    FENCE();
    setup_f32_sfpu<DataFormat::FP32>();
    wait_tensix(WAIT_SFPU);
    router_reduce_start(TT_DSV41_REDUCE_PLANES_ADDR, TT_DSV41_REDUCE_BIAS_ADDR);
    router_reduce_end(dsv41_reduce_candidates(parity, j));
    pack_source_y_stride(0u);
#if TT_DSV41_LOWLAT
    const uint32_t groups = dsv41_job_column_rows(job) / TT_DSV41_AG8_ROWS, group = piece % groups;
#else
    const uint32_t groups = dsv41_owner_column_rows(job.users) / TT_DSV41_AG8_ROWS, group = piece % groups;
#endif
    const uint32_t owner = job.owner_coord[piece / groups], place = job.places[job.chip] % TT_DSV41_BLOCK_CHIPS;
    noc_wait_done(NOC0_BASE, DSV41_REDUCE_ID);
    store_settled(TT_DSV41_REDUCE_FLAG_ADDR, tt_nonce_add(job.nonce, dsv41_fed_pass(layer)));
    noc_write_ordered(NOC0_BASE, local, owner,
                      dsv41_table_row(dsv41_candidate_table, parity, place, group * TT_DSV41_AG8_ROWS),
                      dsv41_reduce_candidates(parity, j), TT_DSV41_ROUTER_CANDIDATE_BYTES, DSV41_REDUCE_ID);
    noc_write_ordered(NOC0_BASE, local, owner, dsv41_owner_candidate_flag(parity, group), TT_DSV41_REDUCE_FLAG_ADDR,
                      16u, DSV41_REDUCE_ID);
    uint32_t owners[TT_DSV41_CHIP_OWNERS];
    for (uint32_t o = 0; o < TT_DSV41_CHIP_OWNERS; ++o) {
        owners[o] = job.owner_coord[o];
    }
    const bool pushed = dsv41_push_candidates(
        [&](uint32_t coord, uint32_t dst, uint32_t src, uint32_t bytes) {
            noc_write_ordered(NOC0_BASE, local, coord, dst, src, bytes, DSV41_REDUCE_ID);
        },
        owners, dsv41_job_shape, place, place, parity,
#if TT_DSV41_LOWLAT
        piece / groups * dsv41_job_column_rows(job) + group * TT_DSV41_AG8_ROWS, TT_DSV41_AG8_ROWS,
#else
        piece / groups * dsv41_owner_column_rows(job.users) + group * TT_DSV41_AG8_ROWS, TT_DSV41_AG8_ROWS,
#endif
        dsv41_reduce_candidates(parity, j), TT_DSV41_REDUCE_FLAG_ADDR);
    if (!pushed) {
        ep32_fail(TT_EP32_ERROR_JOB);
    }
}

// The biases' plane of router layer `layer`: the place's experts' of the row of the pass the layer routes
// (dsv41_table_row; the layer tables' router_bias, on the member's channel), each face's 16 read into its first row and
// laid over its others; then, with `images` (bit a row of its 8, an image's rows), each such row's faces read over it
// from that row's twin in bias_vl (dsv41_dram_router_bias_vl). Both turns read their faces in the one loop: the
// pairs image's member has no room for a second.
static void dsv41_reduce_bias(const volatile TtDsv41MoeJob &job, uint32_t layer, uint32_t images) {
    constexpr uint32_t face_bytes = 16u * 4u, face_rows = TT_DSV41_ROUTER_PIECE_VALUES / TT_DSV41_ROUTER_EXPERTS;
    static_assert(TT_DSV41_ROUTER_EXPERTS == TT_DSV41_ROUTER_FACES * 16u &&
                  dsv41_dram_table_bytes[dsv41_dram_router_bias] ==
                      TT_DSV41_BLOCK_CHIPS * TT_DSV41_ROUTER_EXPERTS * 4u &&
                  dsv41_dram_router_bias_vl().addr % 64u == 0u && face_rows == TT_DSV41_AG8_ROWS);
    const uint32_t local = noc_local_coord(NOC0_BASE), place = job.places[job.chip] % TT_DSV41_BLOCK_CHIPS;
    const uint32_t slot = dsv41_table_row(job, dsv41_fed_pass(layer));
    volatile uint32_t *plane = (volatile uint32_t *)TT_DSV41_REDUCE_BIAS_ADDR;
    for (uint32_t turn = 0; turn < (images ? 2u : 1u); ++turn) {
        const uint32_t row =
            turn ? uint32_t(dsv41_dram_router_bias_vl().addr) + slot * dsv41_dram_table_bytes[dsv41_dram_router_bias]
                 : uint32_t(dsv41_dram_table_addr(dsv41_dram_router_bias, slot));
        for (uint32_t i = 0; i < TT_DSV41_ROUTER_FACES * face_rows; ++i) {
            if (turn ? images >> i % face_rows & 1u : i % face_rows == 0u) {
                dsv41_pull(local, job.weight_coord, row + (place * TT_DSV41_ROUTER_FACES + i / face_rows) * face_bytes,
                           TT_DSV41_REDUCE_BIAS_ADDR + i * face_bytes, face_bytes);
            }
        }
        noc_wait_reads(NOC0_BASE, DSV41_PULL_ID);
        FENCE();
        if (turn == 0u) {
            for (uint32_t i = 16u; i < TT_DSV41_ROUTER_PIECE_VALUES; ++i) {
                plane[i] = plane[i / (face_rows * 16u) * (face_rows * 16u) + i % 16u];
            }
            settle((uint32_t)&plane[TT_DSV41_ROUTER_PIECE_VALUES - 1u]);
        }
    }
}

#if !defined(TT_FW_PREFILL)
// The rows of piece `piece` that are an image's in the job's step, bit a row of its TT_DSV41_AG8_ROWS: those whose
// token, as their users' lines on its column owner hold it for the step (dsv41_sum_start's), is a staged id, a user's
// tail row (dsv41_dram_tail_id). A draft step's rows past a stream's first are the noise token's (under the pairs a
// pair's slot B's first row too, dsv41_stream_row). The lines are read into the squares' place, which the piece's
// scales have left, until each shows the step's nonce.
static uint32_t dsv41_piece_images(const volatile TtDsv41MoeJob &job, uint32_t piece) {
    constexpr uint32_t line_bytes = sizeof(TtDsv41UserLine), stage = TT_DSV41_REDUCE_SQUARES_ADDR;
    static_assert((TT_DSV41_AG8_ROWS / TT_DSV41_MIN_USER_ROWS + 1u) * line_bytes <=
                      TT_DSV41_BLOCK_CHIPS * TT_DSV41_AG8_ROWS * 4u &&
                  stage % 64u == 0u && line_bytes == 64u);
#if TT_DSV41_LOWLAT
    const bool pairs = dsv41_moe_pairs(job);
    const uint32_t groups = dsv41_job_column_rows(job) / TT_DSV41_AG8_ROWS;
#else
    const uint32_t groups = dsv41_owner_column_rows(job.users) / TT_DSV41_AG8_ROWS;
#endif
    const uint32_t user_rows = job.user_rows, first = piece % groups * TT_DSV41_AG8_ROWS;
    const uint32_t local = noc_local_coord(NOC0_BASE), owner = job.owner_coord[piece / groups];
    const uint32_t first_user = first / user_rows,
                   users = (first + TT_DSV41_AG8_ROWS - 1u) / user_rows - first_user + 1u;
    for (bool whole = false; !whole;) {
        for (uint32_t u = 0; u < users; ++u) {
            dsv41_pull(local, owner, dsv41_owner_user_line(first_user + u), stage + u * line_bytes, line_bytes);
        }
        noc_wait_reads(NOC0_BASE, DSV41_PULL_ID);
        FENCE();
        whole = true;
        for (uint32_t u = 0; u < users; ++u) {
            whole = whole && ((const volatile TtDsv41UserLine *)(stage + u * line_bytes))->step == job.nonce;
        }
    }
    uint32_t images = 0u;
    for (uint32_t r = 0; r < TT_DSV41_AG8_ROWS; ++r) {
        const uint32_t row = first + r;
        const volatile TtDsv41UserLine &line =
            *(const volatile TtDsv41UserLine *)(stage + (row / user_rows - first_user) * line_bytes);
#if TT_DSV41_LOWLAT
        const bool noise = (job.step_ends & TT_DSV41_STEP_DRAFT) && dsv41_stream_row(pairs, user_rows, row);
#else
        const bool noise = (job.step_ends & TT_DSV41_STEP_DRAFT) && row % user_rows;
#endif
        images |= !noise && dsv41_dram_staged_id(line.token[row % user_rows]) ? 1u << r : 0u;
    }
    return images;
}

// The reducer's j-th piece's image rows of the step, `piece`: read at its first layer (dsv41_piece_images), kept
// for the others.
static uint32_t dsv41_reducer_images(const volatile TtDsv41MoeJob &job, Dsv41Reducer &red, uint32_t piece) {
    if (!(red.seen >> red.j & 1u)) {
        red.piece_images[red.j] = uint8_t(dsv41_piece_images(job, piece));
        red.seen |= 1u << red.j;
    }
    return red.piece_images[red.j];
}
#endif

#if defined(TT_FW_PREFILL)
// The rows of the reducer's j-th piece that are an image's in the step of router layer `layer`, bit a row
// (TT_DSV41_PF_IMAGES_ADDR).
static uint32_t pf_piece_images(const volatile TtDsv41MoeJob &job, uint32_t layer, uint32_t j) {
    const uint32_t launch = ((const volatile TtDsv41PfChainLine *)TT_DSV41_PF_LINE_ADDR)->nonce;
    const uint32_t step =
        pf_group_shift ? pf_pass_cohort(layer) : ((job.nonce - launch) & TT_NONCE_COUNT_MASK) / TT_DSV41_STEP_NONCES;
    const uint32_t bit = step * job.users + j * TT_DSV41_AG8_ROWS;
    static_assert(TT_DSV41_AG8_ROWS == 8u);
    return bit < TT_DSV41_PF_IMAGES_WORDS * 32u
               ? ((const volatile uint32_t *)TT_DSV41_PF_IMAGES_ADDR)[bit / 32u] >> bit % 32u & 0xFFu
               : 0u;
}
#endif

// The reducer's pieces of the router layers before `layers` that are in (all of them with `wait`, reading strips
// meanwhile), stamping each layer (TT_DSV41_REDUCE_STAMPS_ADDR). A layer begins with its biases (dsv41_reduce_bias).
static void dsv41_reduce_work(const volatile TtDsv41MoeJob &job, ByteRing &r, Dsv41Reducer &red, uint32_t layers,
                              bool wait) {
    volatile uint32_t *stamps = (volatile uint32_t *)TT_DSV41_REDUCE_STAMPS_ADDR;
    for (; red.layer < layers; ++red.layer, red.j = 0u, red.biased = false) {
        const uint32_t p = red.layer % TT_DSV41_MOE_PROFILE_PASSES;
        if (!red.biased) {
            dsv41_reduce_bias(job, red.layer, 0u);
            red.biased = true;
            red.images = 0u;
        }
#if TT_DSV41_LOWLAT
        while (job.reduce_index + red.j * TT_DSV41_BLOCK_CHIPS < dsv41_job_pieces(job)) {
#else
        while (job.reduce_index + red.j * TT_DSV41_BLOCK_CHIPS < job.users) {
#endif
            const uint32_t piece = job.reduce_index + red.j * TT_DSV41_BLOCK_CHIPS, now = wall_clock();
            const bool poll = now - red.polled >= DSV41_REDUCE_POLL;
            if (poll) {
                red.polled = now;
            }
            if (!poll || !dsv41_reduce_in(job, red.layer, piece, red.scaled)) {
                if (!wait) {
                    return;
                }
                byte_ring_pump(r);
                continue;
            }
            if (!red.scaled) {
                dsv41_reduce_scales(job, red.layer, piece);
                red.scaled = true;
                continue;
            }
            stamps[2u * p] = wall_clock();
            // An image's rows of the piece are scored under bias_vl; a piece of text after one, under the bias again.
#if defined(TT_FW_PREFILL)
            const uint32_t images = pf_piece_images(job, red.layer, red.j);
#else
            const uint32_t images = dsv41_reducer_images(job, red, piece);
#endif
            if (images != red.images) {
                dsv41_reduce_bias(job, red.layer, images);
                red.images = images;
            }
            dsv41_reduce_piece(job, red.layer, red.j, piece);
            red.scaled = false;
            ++red.j;
        }
        stamps[2u * p + 1u] = wall_clock();
    }
}

#if defined(TT_FW_PREFILL)
#include "prefill/dsv41_sum_record_fw.cpp"
#endif

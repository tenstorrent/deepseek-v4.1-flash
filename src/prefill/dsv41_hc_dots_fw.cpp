// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// A site's hc_fn dots on a tile that is not the rows' summer, the prefill image's:
// rows' streams and the site's hc_fn slots in the tile's L1, each row's 24 dots and sum of squares in the bits a
// summer's slots give (dsv41_hc_take; the host's dsv41_hc_row_dots_expected). A summer's slot costs as much in its
// 6 lane totals, their pack and the BRISC's adds as in its products; here a slot's totals are one transposed sum, the
// chunks' totals are added on the SFPU, and a batch of rows is packed once. Included by dsv41_fw.cpp before the
// benches.

// Row r of a batch's running sums in Dst (TT_DSV41_HC_DOT_SUM_ROWS): a group's dots 0 to 3 in its 4 rows' even
// columns, 4 and 5 in the first two rows' odd.
constexpr uint32_t hc_dot_sums(uint32_t r) {
    return mhc_dots_out_row + r * TT_DSV41_HC_DOT_SUM_ROWS;
}
static_assert(hc_dot_sums(TT_DSV41_HC_DOT_BATCH_ROWS) <= 512u,
              "a batch's sums in FP32 Dst past the slots and a row's chunk");

// TRISC1's word of a row's chunk against the two slots in Dst: the batch's row, the slots' first group and whether
// the chunk is the site's first.
constexpr uint32_t hc_dot_step(uint32_t row, uint32_t group, bool first) {
    return row | group << 8 | uint32_t(first) << 16;
}

// TRISC1's sum of squares of the chunk at mhc_dots_h_row into Dst row `sum`: set by a row's first chunk, added to by
// a later one, as a summer's BRISC adds a chunk's total.
static void hc_dot_squares_math(uint32_t sum, bool first) {
    sfpu_hc_squares_zero();
    for (uint32_t v = 0; v < TT_DSV41_MHC_K / 32u; ++v) {
        tensix_instruction(TT_OP_SETC16(1u, 2u * v)); // DEST_TARGET_REG_CFG_MATH_Offset
        sfpu_hc_squares_body();
    }
    TTI_SETC16(1u, 0u);
    if (first) {
        sfpu_hc_squares_sum_first(sum);
    } else {
        sfpu_hc_squares_sum_next(sum);
    }
}

// TRISC1's part of a step: each slot's 6 accumulators over the chunk's 16 vectors (the recorded bodies), their totals
// into the row's sums; with the site's first group, the chunk's sum of squares the same way.
static void hc_dot_sums_math(uint32_t step) {
    const uint32_t row = step & 0xFFu, group = step >> 8 & 0xFFu;
    const bool first = step >> 16;
    for (uint32_t k = 0; k < 2u; ++k) {
        sfpu_mhc_dots6_zero();
        for (uint32_t v = 0; v < TT_DSV41_MHC_K / 32u; ++v) {
            tensix_instruction(TT_OP_SETC16(1u, 2u * v)); // DEST_TARGET_REG_CFG_MATH_Offset
            tensix_instruction(TT_OP_REPLAY(k * mhc_dots_replay, mhc_dots_replay, 0u, 0u));
        }
        TTI_SETC16(1u, 0u);
        if (first) {
            sfpu_hc_dots6_sums_first(hc_dot_sums(row) + 4u * (group + k));
        } else {
            sfpu_hc_dots6_sums_next(hc_dot_sums(row) + 4u * (group + k));
        }
    }
    if (group != 0u) {
        return;
    }
    hc_dot_squares_math(hc_dot_sums(row) + TT_DSV41_MHC_DOTS / TT_DSV41_HC_SLOT_DOTS * 4u, first);
}

// A dot tile's TRISC1: both slots' bodies recorded once (a slot's 6 hc_fn rows from Dst row 0, the next slot's from
// 192), then a step a word from the BRISC.
extern "C" void dsv41_hc_dot_math_main() {
    trisc_thread_init();
    TTI_REPLAY(0u, mhc_dots_replay, 0u, 1u);
    sfpu_mhc_dots6_body<0u>();
    TTI_REPLAY(mhc_dots_replay, mhc_dots_replay, 0u, 1u);
    sfpu_mhc_dots6_body<6u>();
    for (;;) {
        hc_dot_sums_math(pcbuf_pop());
    }
}

TT_TRISC_ENTRY(dsv41_hc_dot_math_start, dsv41_hc_dot_math_main);

// The BRISC's part of a batch, TRISC1 in dsv41_hc_dot_math_main: `rows` rows' (at most TT_DSV41_HC_DOT_BATCH_ROWS)
// partials of a site into `partials` ([row][TT_DSV41_HC_PARTIAL_WORDS] F32). Row r's streams lie at streams + r stride
// as a summer holds them ([chunk][TT_DSV41_MHC_K] BF16), the site's slots at `slots`. Chunk-major, as the chunks'
// totals are added: a chunk's slots two at a time into Dst, each row's chunk unpacked against them. `scratch` takes
// TT_DSV41_HC_DOT_SCRATCH_BYTES.
static void hc_dot_batch(uint32_t slots, uint32_t streams, uint32_t stride, uint32_t rows, uint32_t scratch,
                         volatile float *partials) {
    constexpr uint32_t slot_blocks = TT_DSV41_HC_SLOT_DOTS * mhc_k_blocks,
                       groups = TT_DSV41_HC_SLOTS / TT_DSV41_SITE_CHUNKS;
    static_assert(groups == 4u && 2u * slot_blocks * 4u == mhc_dots_h_row);
    for (uint32_t i = 0; i < TT_DSV41_SITE_CHUNKS * groups; ++i) {
        const uint32_t c = i / groups, g = i % groups;
        setup_f32_sfpu<DataFormat::FP32>();
        wait_tensix(WAIT_SFPU);
        TTI_SETADCXX(1u, 63u, 0u);
        set_base_cfg(L1Base::Unpack0, slots + (g * TT_DSV41_SITE_CHUNKS + c) * TT_DSV41_HC_SLOT_BYTES);
        unpack_f32_to_dst_blocks(0u, slot_blocks, g % 2u * slot_blocks * 4u);
        wait_tensix(WAIT_UNPACK0);
        for (uint32_t r = 0; g % 2u && r < rows; ++r) {
            wait_tensix(WAIT_SFPU);
            summer_unpack_bf16<TT_DSV41_MHC_K / 16u, mhc_dots_h_row>(streams + r * stride + c * TT_DSV41_MHC_K * 2u);
            PHYS_WR32(PC_BUF(1u), hc_dot_step(r, g - 1u, c == 0u));
            pcbuf_wait_idle(1u);
        }
    }
    wait_tensix(WAIT_SFPU);
    pack_dst_rows(hc_dot_sums(0u), rows * TT_DSV41_HC_DOT_SUM_ROWS, scratch, 64u);
    FENCE();
    for (uint32_t i = 0; i < rows * TT_DSV41_MHC_MIX_IN; ++i) {
        const uint32_t r = i / TT_DSV41_MHC_MIX_IN, q = i % TT_DSV41_MHC_MIX_IN;
        const uint32_t dot = q % TT_DSV41_HC_SLOT_DOTS;
        const uint32_t row = r * TT_DSV41_HC_DOT_SUM_ROWS + q / TT_DSV41_HC_SLOT_DOTS * 4u + dot % 4u;
        partials[r * TT_DSV41_HC_PARTIAL_WORDS + q] = *(const volatile float *)(scratch + row * 64u + dot / 4u * 4u);
    }
    pack_source_y_stride(0u);
}

#if !defined(TT_FW_UNIT_ROWS)
// A dot member's job (TtDsv41HcDotJob; dsv41.h, "A site's hc_fn dots on dot members"), the 32-row unit's image's.

static_assert(TT_DSV41_HC_DOTS_LINE_ADDR ==
                      TT_DSV41_SUM_RECORD_MIXED_ADDR + TT_DSV41_SUMMER_ROWS * TT_EP32_FLAG_STRIDE &&
                  TT_DSV41_HC_DOT_FLAG_STAGE_ADDR + TT_DSV41_SUMMER_ROWS * sizeof(TtDsv41HcDotFlag) <=
                      TT_DSV41_SUM_RECORD_LINE_ADDR - 16u,
              "a summer's dot members' line and flags' stage past its rows' mix words, under its credit's returned "
              "value and its records' line");
static_assert(TT_DSV41_HC_PIECE_ROWS * TT_DSV41_HC_PARTIAL_BYTES <= TT_NOC_MAX_BULK_BYTES &&
                  TT_DSV41_HC_SLOT_BYTES <= TT_NOC_MAX_BULK_BYTES &&
                  TT_DSV41_HC_K * 2u == TT_DSV41_SUM_RECORD_STREAMS_BYTES,
              "a piece's partials and a slot one request each, a row's streams as its record holds them");

// The FPU's form of a piece (TT_DSV41_HC_DOT_PLANES; dsv41.h says what it is and is not). Dst: the bank's dots from
// row 0 as hc_dots leaves them. A row's sum of squares is not made here: it comes with the row's flag, its summer's
// site's (TtDsv41HcDotFlag).

// A dot member's TRISC1: a bank's MVMULs under BRISC's unpacks (hc_dots), which sends its word and then the rows.
extern "C" void dsv41_hc_dot_fpu_main() {
    trisc_thread_init();
    for (;;) {
        if (pcbuf_pop() == DSV41_MATH_HC_DOTS) {
            hc_dots_math<TT_DSV41_HC_DOT_PLANES>(pcbuf_pop());
        }
    }
}

TT_TRISC_ENTRY(dsv41_hc_dot_fpu_start, dsv41_hc_dot_fpu_main);

// The piece's bank's dots against the site's planes at `planes`: the rows' streams at `streams` are the bank's lay
// as their records hold them ([row][TT_DSV41_HC_K] BF16). TRISC1's MVMULs are issued once this returns.
static void hc_dot_fpu_dots(uint32_t planes, uint32_t streams) {
    hc_dots_setup<TT_DSV41_HC_DOT_PLANES>(planes);
    hc_dots<TT_DSV41_HC_DOT_PLANES>(streams, TT_DSV41_HC_BANK_ROWS);
}

// The bank's Dst rows packed to `scratch`, once the FPU is done with them. It leaves the packer's source Y stride
// zero, as the matmuls take it.
static void hc_dot_fpu_pack(uint32_t scratch) {
    pack_dst_rows(0u, TT_DSV41_HC_DOT_FPU_ROWS, scratch, 64u);
    pack_source_y_stride(0u);
    hc_dots_end();
    FENCE();
}

// Each row's 24 dots from the packed faces at `scratch` into `partials` ([row][TT_DSV41_HC_PARTIAL_WORDS] F32): row
// 8 f + r's dot d is face f's two chains' sum, a K block's first 16 values' in the face's row d at column 2 r and its
// last 16's in row TT_DSV41_HC_GROUPS * 8 + d at column 2 r + 1 (dsv41_hc_fpu_dots_expected).
static void hc_dot_fpu_adds(uint32_t scratch, volatile float *partials) {
    constexpr uint32_t late = TT_DSV41_HC_GROUPS * 8u;
    for (uint32_t i = 0; i < TT_DSV41_HC_BANK_ROWS / 8u * TT_DSV41_MHC_DOTS; ++i) {
        const uint32_t f = i / TT_DSV41_MHC_DOTS, d = i % TT_DSV41_MHC_DOTS;
        const volatile float *first = (const volatile float *)(scratch + (f * TT_DSV41_HC_FACE_ROWS + d) * 64u);
        const volatile float *last = first + late * 16u + 1u;
        volatile float *dot = partials + f * 8u * TT_DSV41_HC_PARTIAL_WORDS + d;
        for (uint32_t r = 0; r < 8u; ++r) {
            dot[r * TT_DSV41_HC_PARTIAL_WORDS] = first[2u * r] + last[2u * r];
        }
    }
}

// The summer's rows' flags of site sequence q to their dot members, once the rows' streams are acknowledged in their
// records of q and its done word is stored (sum_record_streams_out): from their stage, under the streams'
// transaction, and acknowledged before it returns, so that none is outstanding when the stage is filled again, at a
// step's end or at the launch's. A flag's squares word is the one the summer's site left in the stage
// (hc_dot_squares_stage); once the flags are acknowledged each is no sum again (hc_dot_squares_none), so a write-back
// that no site of this summer came before sends none and stops its dot member. Nothing with no dot member, or for
// the records the launch's last site leaves, which no dots follow.
static void hc_dot_flags(const volatile TtDsv41MoeJob &job, const HcRows &s, uint32_t q) {
    const volatile TtDsv41HcDotsLine &line = *(const volatile TtDsv41HcDotsLine *)TT_DSV41_HC_DOTS_LINE_ADDR;
    const uint32_t count = line.count;
    if (count == 0u || q >= job.passes + dsv41_windows(job.passes, job.step_ends)) {
        return;
    }
    const uint32_t local = noc_local_coord(NOC0_BASE);
    volatile TtDsv41HcDotFlag *flags = (volatile TtDsv41HcDotFlag *)TT_DSV41_HC_DOT_FLAG_STAGE_ADDR;
    for (uint32_t i = 0; i < s.rows; ++i) {
        const uint32_t row = s.first + i, bent = row + 1u == line.bend_row ? TT_DSV41_SITES : 0u;
        flags[i].nonce = dsv41_sum_record_nonce(job.nonce, q + bent);
        flags[i].home = dsv41_sum_record_home(local, i);
        flags[i].row = uint16_t(row);
        flags[i].zero16 = 0u;
    }
    settle((uint32_t)&flags[s.rows - 1u].row);
    for (uint32_t i = 0; i < s.rows; ++i) {
        const uint32_t row = s.first + i;
        noc_write(NOC0_BASE, local, line.coord[dsv41_hc_dot_piece(row, s.column_rows) % count],
                  TT_DSV41_HC_DOT_FLAGS_ADDR + row * sizeof(TtDsv41HcDotFlag), (uint32_t)&flags[i],
                  sizeof(TtDsv41HcDotFlag), DSV41_SUM_ID, true);
    }
    noc_wait_done(NOC0_BASE, DSV41_SUM_ID);
    hc_dot_squares_none(s.rows);
}

// A dot member's NoC 0 transactions: its reads from DRAM, counted until they land, its writes to its column owners,
// acknowledged, and its frees' counts.
#define DSV41_HC_DOT_READ_ID 13u
#define DSV41_HC_DOT_WRITE_ID 14u
#define DSV41_HC_DOT_FREE_ID 9u

static volatile TtDsv41HcDotLine &hc_dot_line() {
    return *(volatile TtDsv41HcDotLine *)TT_DSV41_HC_DOT_LINE_ADDR;
}

// The cycles since `from` more in the line's sum of stamp `stamp`; the wall clock now.
static uint32_t hc_dot_stamp(uint32_t stamp, uint32_t from) {
    const uint32_t now = wall_clock();
    volatile uint32_t &sum = hc_dot_line().cycles[stamp];
    sum = sum + (now - from);
    return now;
}

// A row's flag from its summer.
static const volatile TtDsv41HcDotFlag &hc_dot_flag(uint32_t row) {
    return *(const volatile TtDsv41HcDotFlag *)(TT_DSV41_HC_DOT_FLAGS_ADDR + row * sizeof(TtDsv41HcDotFlag));
}

// The dot member's three flag lines of its team's units, cast to the team once a step. A member's flag of a unit
// says its part of the unit is done: its window jobs of the pass, its share of the unit's tokens, its share of the
// hidden layer. A dot member has no window job and no share in any unit of the step (the host's load proves it holds
// no job, no rows and no unit: dsv41_require_dot_members), so each of its flags orders no data and holds from the
// step's start for every unit: it casts them at the step's last unit's nonce (dsv41_hc_dot_team_flag), which its
// teammates' not-before waits (byte_ring_wait_flags) take for each unit. Only here: any other member's flag ahead of
// its unit would say work done that is not.
static void hc_dot_team_flags(const volatile TtDsv41HcDotJob &job) {
    const Dsv41Caster c{NOC1_BASE, NOC_WRITE_BUF, broadcast_id, noc_local_coord(NOC1_BASE)};
    const uint32_t nonce = dsv41_hc_dot_team_flag(job.nonce, job.passes), rect = job.rect, tiles = job.tiles;
    // As a member's dsv41_send_flag, which takes a member's whole state: the flag's word, then its line to the team.
    const auto send = [&](uint32_t flags) {
        const uint32_t flag = flags + job.member * TT_EP32_FLAG_STRIDE, line = flag & ~(TT_EP32_FLAG_STRIDE - 1u);
        store_settled(flag, nonce);
        dsv41_cast(c, rect, tiles, line, line, TT_EP32_FLAG_STRIDE);
    };
    send(TT_DSV41_MOE_WINDOWS_DONE_ADDR);
    send(TT_DSV41_MOE_TOKEN_FLAGS_ADDR);
    send(TT_DSV41_MOE_FLAGS_ADDR);
}

// The dot member counted free for the casts after pass n of the step: a member's dsv41_shared_free line for line
// (dsv41_fw.cpp, its twin: one helper for both moved decode's images), its window's flags reset to pass n's layer's
// first wave, then its count up at router tile 0 in its half's word and at the chip's owners. It holds nothing in
// its window: the free says that it is counted, as a tile of its half's rectangle, whose tiles the half's casters
// wait the count against, and of the members', whose tiles the owners wait theirs against.
static void hc_dot_free(const volatile TtDsv41HcDotJob &job, uint32_t n) {
    const uint32_t before = dsv41_wave_nonce(job.nonce, tt_nonce_add(job.nonce, n), 0u);
    for (uint32_t q = 0; q < TT_DSV41_MOE_WINDOW_FLAGS; ++q) {
        store_settled(TT_DSV41_MOE_Q_B_X_FLAGS_ADDR + q * 16u, before);
    }
    if (job.bend == TT_DSV41_HC_DOT_NO_FREE) {
        return;
    }
    const uint32_t local = noc_local_coord(NOC0_BASE);
    noc_atomic_increment(NOC0_BASE, local, job.router_coord, TT_DSV41_ROUTER_READY_ADDR + job.half * 16u,
                         TT_DSV41_HC_DOT_FREE_SINK_ADDR, DSV41_HC_DOT_FREE_ID);
    for (uint32_t o = 0; o < TT_DSV41_CHIP_OWNERS; ++o) {
        noc_atomic_increment(NOC0_BASE, local, job.owner_coord[o], TT_DSV41_OWNER_FREED_ADDR,
                             TT_DSV41_HC_DOT_FREE_SINK_ADDR, DSV41_HC_DOT_FREE_ID);
    }
    volatile TtDsv41HcDotLine &line = hc_dot_line();
    line.frees = line.frees + 1u;
}

// Waits until window n's q_b x casts of the dot member's half are in its own window (dsv41_hc_dot_free_wave), ahead
// of its free of pass n. The premise is the count's own: no tile is past n + 1 before window n + 1 is let go (a
// member ends pass n + 1 on routes that need it, a dot member has only now seen window n), so tiles x (n + 1) is all.
static void hc_dot_window_in(const volatile TtDsv41HcDotJob &job, uint32_t n) {
    const uint32_t wave = dsv41_hc_dot_free_wave(job.nonce, n, job.half);
    store_settled((uint32_t)&hc_dot_line().window, n);
    for (uint32_t q = 0; q < TT_DSV41_BLOCK_CHIPS; ++q) {
        while (tt_nonce_before(poll_word(TT_DSV41_MOE_Q_B_X_FLAGS_ADDR + q * 16u), wave)) {
        }
    }
    store_settled((uint32_t)&hc_dot_line().windows, n);
}

// Site sequence q's plane blocks from the chip's DRAM, which holds them in the F32 slots' place on a chip with dot
// members: the hc_fn broadcaster's requests of a site's slots (dsv41_hc_cast_main), each to its place of the site's,
// TT_DSV41_HC_SLOT_BYTES of whole K blocks. Their reads are waited with the site's first piece's rows'.
static void hc_dot_slots_read(const volatile TtDsv41HcDotJob &job, uint32_t local, uint32_t q) {
    const uint32_t from =
        dsv41_dram_slot_hc_addr(dsv41_pass_slot(job.hc_slot, q / TT_DSV41_SITES, job.hc_stride), q % TT_DSV41_SITES);
    for (uint32_t k = 0; k < TT_DSV41_HC_SLOTS; ++k) {
        noc_read(NOC0_BASE, local, job.dram_coord[k % TT_DSV41_HC_CHANNELS],
                 from + k / TT_DSV41_HC_CHANNELS * TT_DSV41_HC_SLOT_BYTES,
                 TT_DSV41_HC_DOT_SLOTS_ADDR + k * TT_DSV41_HC_SLOT_BYTES, TT_DSV41_HC_SLOT_BYTES, DSV41_HC_DOT_READ_ID);
    }
}

// Waits until the piece's rows from block row `first` are flagged for the site of nonce `nonce`, each flag held to
// that nonce by equality. A row whose flag holds an earlier site's is waited for, the line naming it. Any other flag,
// or one of the site's whose row or zero word is not its own or whose squares word is no sum (dsv41_hc_dot_squares:
// its summer ran no site before the write-back), stops the job (TT_EP32_ERROR_HC_DOT), the line naming the row and
// both nonces; false then.
static bool hc_dot_flagged(uint32_t first, uint32_t nonce) {
    volatile TtDsv41HcDotLine &line = hc_dot_line();
    line.want = nonce;
    for (uint32_t i = 0; i < TT_DSV41_HC_PIECE_ROWS; ++i) {
        const uint32_t row = first + i;
        line.row = row;
        uint32_t seen = poll_word((uint32_t)&hc_dot_flag(row).nonce);
        while (seen != nonce && tt_nonce_before(seen, nonce)) {
            seen = poll_word((uint32_t)&hc_dot_flag(row).nonce);
        }
        TtDsv41HcDotFlag flag;
        copy_words(&flag, &hc_dot_flag(row), sizeof(flag));
        if (flag.nonce != nonce || flag.row != row || flag.zero16 != 0u || !dsv41_hc_dot_squares(flag.squares)) {
            store_settled((uint32_t)&line.seen, flag.nonce);
            ep32_fail(TT_EP32_ERROR_HC_DOT);
            return false;
        }
    }
    return true;
}

// The piece's rows' sums of squares into `partials`, each from its row's flag, which hc_dot_flagged has held to a
// sum: its summer's site's totals of the streams the record holds.
static void hc_dot_flag_squares(uint32_t first, volatile float *partials) {
    volatile uint32_t *words = (volatile uint32_t *)partials;
    for (uint32_t i = 0; i < TT_DSV41_HC_PIECE_ROWS; ++i) {
        words[i * TT_DSV41_HC_PARTIAL_WORDS + TT_DSV41_HC_SQUARES] = hc_dot_flag(first + i).squares;
    }
}

// A row's partials' flag line at `line` as a summer stages it (dsv41_hc_send): the nonce after its exchange's, then
// the row's home word.
static void hc_dot_flag_line(uint32_t line, uint32_t next, uint32_t home) {
    volatile uint32_t *words = (volatile uint32_t *)line;
    words[0] = next;
    words[1] = home;
    words[2] = 0u;
    words[3] = 0u;
}

// The piece's rows' partials at TT_DSV41_HC_DOT_PARTIALS_ADDR, each with its flag line, to their column owner as the
// summers send a row's (dsv41_hc_send): the records to the owner's buffer of the site's exchange, then their flags.
// The partials come before their flags by order on one initiator: both are requests of this core's NoC 0 write
// initiator on static channel 0, where one tile's writes to another land in the order issued (noc_write_ordered), so
// the owner sees a row's flag only over the row's partials. Acknowledged before the stages are filled again. `bent`:
// the piece a bench's control bends (TtDsv41HcDotBend).
static void hc_dot_send(const volatile TtDsv41HcDotJob &job, uint32_t local, uint32_t q, uint32_t owner,
                        uint32_t column_row, bool bent) {
    const uint32_t exchange = dsv41_hc_exchange_of(job.engram_pass, q, job.step_ends);
    const uint32_t flagged = exchange + (bent && job.bend == TT_DSV41_HC_DOT_EXCHANGE ? 2u : 0u);
    const uint32_t buffer = (exchange + (bent && job.bend == TT_DSV41_HC_DOT_BUFFER ? 1u : 0u)) % 2u;
    const uint32_t first = owner * dsv41_owner_column_rows(job.users) + column_row;
    const uint32_t next = tt_nonce_add(job.nonce, flagged + 1u);
    for (uint32_t i = 0; i < TT_DSV41_HC_PIECE_ROWS; ++i) {
        const uint32_t home = hc_dot_flag(first + i).home;
        hc_dot_flag_line(TT_DSV41_HC_DOT_PARTIALS_ADDR + i * TT_DSV41_HC_PARTIAL_BYTES + TT_DSV41_HC_PARTIAL_FLAG, next,
                         home);
        hc_dot_flag_line(TT_DSV41_HC_DOT_PIECE_FLAGS_ADDR + i * 16u, next, home);
    }
    settle(TT_DSV41_HC_DOT_PIECE_FLAGS_ADDR + TT_DSV41_HC_PIECE_ROWS * 16u - 4u);
    noc_write_ordered(NOC0_BASE, local, job.owner_coord[owner], dsv41_owner_partials(buffer, job.place, column_row),
                      TT_DSV41_HC_DOT_PARTIALS_ADDR, TT_DSV41_HC_PIECE_ROWS * TT_DSV41_HC_PARTIAL_BYTES,
                      DSV41_HC_DOT_WRITE_ID);
    noc_write_ordered(NOC0_BASE, local, job.owner_coord[owner], dsv41_owner_partial_flag(exchange % 2u, column_row),
                      TT_DSV41_HC_DOT_PIECE_FLAGS_ADDR, TT_DSV41_HC_PIECE_ROWS * 16u, DSV41_HC_DOT_WRITE_ID);
    noc_wait_done(NOC0_BASE, DSV41_HC_DOT_WRITE_ID);
}

// Piece `piece` of site sequence q: its rows' flags held to the site's nonce, their streams read from their records
// of the site (and with the site's first piece its planes), the reads waited by their transaction's outstanding
// count, the rows' partials on the FPU's form (TT_DSV41_HC_DOT_PLANES: the kernel is chosen there, provisionally),
// each with its row's sum of squares from its flag, and sent (hc_dot_send). False once the job has failed.
static bool hc_dot_piece(const volatile TtDsv41HcDotJob &job, uint32_t local, uint32_t q, uint32_t piece) {
    constexpr uint32_t stride = TT_DSV41_HC_K * 2u, scratch = TT_DSV41_HC_DOT_SCRATCH_ADDR;
    volatile float *const partials = (volatile float *)TT_DSV41_HC_DOT_PARTIALS_ADDR;
    const uint32_t column_rows = dsv41_owner_column_rows(job.users), pieces = dsv41_hc_pieces(column_rows);
    const uint32_t owner = piece / pieces, column_row = piece % pieces * TT_DSV41_HC_PIECE_ROWS;
    const uint32_t first = owner * column_rows + column_row, nonce = dsv41_sum_record_nonce(job.nonce, q);
    // The piece a bench's control bends: the job's first.
    const bool bent = q == dsv41_first_ffn(job.step_ends) && piece == job.dot;
    const bool early = bent && job.bend == TT_DSV41_HC_DOT_NO_WAIT;
    hc_dot_line().at = q << 8 | piece;
    uint32_t at = wall_clock();
    if (!early && !hc_dot_flagged(first, nonce)) {
        return false;
    }
    at = hc_dot_stamp(TT_DSV41_HC_DOT_FLAGGED, at);
    for (uint32_t i = 0; i < TT_DSV41_HC_PIECE_ROWS; ++i) {
        const uint32_t row = first + i;
        noc_read(NOC0_BASE, local, job.dram_coord[dsv41_sum_record_channel(row)],
                 dsv41_sum_record_dram(dsv41_sum_record_bank(q), row) + TT_DSV41_SUM_RECORD_STREAMS,
                 TT_DSV41_HC_DOT_STREAMS_ADDR + i * stride, stride, DSV41_HC_DOT_READ_ID);
    }
    noc_wait_reads(NOC0_BASE, DSV41_HC_DOT_READ_ID);
    FENCE();
    if (early && !hc_dot_flagged(first, nonce)) {
        return false;
    }
    at = hc_dot_stamp(TT_DSV41_HC_DOT_READ, at);
    hc_dot_fpu_dots(TT_DSV41_HC_DOT_SLOTS_ADDR, TT_DSV41_HC_DOT_STREAMS_ADDR);
    at = hc_dot_stamp(TT_DSV41_HC_DOT_DOTS, at);
    hc_dot_fpu_pack(scratch);
    at = hc_dot_stamp(TT_DSV41_HC_DOT_PACKED, at);
    hc_dot_fpu_adds(scratch, partials);
    hc_dot_flag_squares(first, partials);
    at = hc_dot_stamp(TT_DSV41_HC_DOT_ADDED, at);
    hc_dot_send(job, local, q, owner, column_row, bent);
    (void)hc_dot_stamp(TT_DSV41_HC_DOT_SENT, at);
    volatile TtDsv41HcDotLine &line = hc_dot_line();
    line.pieces = line.pieces + 1u;
    return true;
}

// A step of a dot member's job: its team's flags (hc_dot_team_flags) and pass 0's free, then the step's sites in the
// summers' order, each its slots and then its pieces of the chip's, a later pass's free at the top of the pass's FFN
// site (dsv41_hc_dot_free_site). TRISC1 is the kernel's (dsv41_hc_dot_fpu_main).
static void hc_dot_step(const volatile TtDsv41HcDotJob &job) {
    const uint32_t column_rows = dsv41_owner_column_rows(job.users);
    if (job.dots == 0u || job.dots > TT_DSV41_HC_DOT_MEMBERS || job.dot >= job.dots || job.passes == 0u ||
        column_rows % TT_DSV41_HC_PIECE_ROWS != 0u || dsv41_block_rows(job.users) > TT_DSV41_MAX_BLOCK_ROWS ||
        job.half >= TT_DSV41_WAVE_SLOTS || !dsv41_wave_layers_fit(job.passes)) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    volatile TtDsv41HcDotLine &line = hc_dot_line();
    for (uint32_t w = 0; w < sizeof(TtDsv41HcDotLine) / 4u; ++w) {
        ((volatile uint32_t *)&line)[w] = 0u;
    }
    line.began = wall_clock();
    noc_clear_outstanding(NOC0_BASE, DSV41_HC_DOT_READ_ID);
    noc_clear_outstanding(NOC0_BASE, DSV41_HC_DOT_WRITE_ID);
    noc_clear_outstanding(NOC0_BASE, DSV41_HC_DOT_FREE_ID);
    if (job.bend != TT_DSV41_HC_DOT_NO_TEAM_CAST) {
        hc_dot_team_flags(job);
    }
    hc_dot_free(job, 0u);
    trisc_start(1u, dsv41_hc_dot_fpu_start);
    const uint32_t local = noc_local_coord(NOC0_BASE), pieces = TT_DSV41_CHIP_OWNERS * dsv41_hc_pieces(column_rows);
    const uint32_t sites = job.passes + dsv41_windows(job.passes, job.step_ends);
    bool ok = true;
    for (uint32_t q = dsv41_first_ffn(job.step_ends); ok && q < sites; ++q) {
        const uint32_t n = q / TT_DSV41_SITES;
        line.at = q << 8 | job.dot;
        if (n != 0u && q == dsv41_hc_dot_free_site(n)) {
            hc_dot_window_in(job, n);
            hc_dot_free(job, n);
        }
        hc_dot_slots_read(job, local, q);
        for (uint32_t piece = job.dot; ok && piece < pieces; piece += job.dots) {
            ok = hc_dot_piece(job, local, q, piece);
        }
        line.sites = line.sites + 1u;
    }
    noc_wait_reads(NOC0_BASE, DSV41_HC_DOT_READ_ID);
    noc_wait_done(NOC0_BASE, DSV41_HC_DOT_FREE_ID);
    trisc_stop(1u);
    line.ended = wall_clock();
}

// A dot member's job: one step. A looped launch's is refused at the load (load_dsv41_hc_dots) and fails here: a
// step's edge (dsv41_step_edge) has no part of a dot member's yet.
static void dsv41_hc_dot(const volatile TtDsv41HcDotJob &job) {
    if (job.step_ends & TT_DSV41_STEP_LOOP) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    hc_dot_step(job);
}
#endif

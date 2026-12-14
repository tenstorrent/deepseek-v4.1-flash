// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// DeepSeek V4.1 Flash's bench jobs that sit with no role's code (dsv41_bench_run's, in the image's benches'
// part): the spans, router score, top 6 and reduce, k-th, cast, read, hc row dots and Engram hash and gate
// benches, the SFPU gap bench and the tile test. Included by dsv41_fw.cpp.

// TRISC2's spans bench (TtDsv41SpansJob with trisc from BRISC's mailbox), after a router pass of a piece (its partials
// overwritten); its nonce back once the last pack is out.
extern "C" void dsv41_spans_trisc_main() {
    const volatile TtDsv41SpansJob &job = *(const volatile TtDsv41SpansJob *)mailbox_pop(MAILBOX_BRISC);
    router_thread_setup(TT_DSV41_ROUTER_WEIGHTS_ADDR, job.input_addr);
    router_pieces(1u, job.output_addr);
    spans_setup();
    for (uint32_t pass = 0; pass < job.passes; ++pass) {
        dsv41_spans<router_adc>(job.input_addr, job.output_addr, job.rows);
    }
    pack_source_y_stride(0u);
    mailbox_push(MAILBOX_BRISC, job.nonce);
    for (;;) {
    }
}

TT_TRISC_ENTRY(dsv41_spans_trisc_start, dsv41_spans_trisc_main);

static void dsv41_spans_bench(const volatile TtDsv41SpansJob &job) {
    const uint32_t rows = job.rows;
    if (rows == 0u || rows % TT_DSV41_ROUTER_ROWS || rows > TT_DSV41_SHARED_TILE_ROWS || job.passes == 0u ||
        job.trisc > 1u) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    const uint32_t begin = wall_clock();
    if (job.trisc) {
        trisc_launch(2u, dsv41_spans_trisc_start);
        mailbox_push(MAILBOX_TRISC(2u), (uint32_t)&job);
        while (!mailbox_ready(MAILBOX_TRISC(2u))) {
        }
        (void)mailbox_pop(MAILBOX_TRISC(2u));
        *(volatile uint32_t *)job.cycles_addr = wall_clock() - begin;
        router_end();
    } else {
        spans_setup();
        for (uint32_t pass = 0; pass < job.passes; ++pass) {
            dsv41_spans<0u>(job.input_addr, job.output_addr, rows);
        }
        *(volatile uint32_t *)job.cycles_addr = wall_clock() - begin;
    }
    pack_source_y_stride(0u);
    pack_config(true, true, false);
    math_pack_config(DataFormat::BF16, DataFormat::BF16, DataFormat::FP32, true);
    unpack0_config(DataFormat::BF16, 16u, 16u, 0u, false, false);
    TTI_SETADCXX(1u, 63u, 0u);
    mvmul_reset_state();
}

// The router scores bench (TtDsv41RouterScoreJob): the planes into Dst from row 0, the outputs from the row after them.
static void dsv41_router_score_bench(const volatile TtDsv41RouterScoreJob &job) {
    if (job.passes == 0u) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    const uint32_t begin = wall_clock();
    uint32_t sfpu = 0;
    setup_f32_sfpu<DataFormat::FP32>();
    trisc_start(1u, dsv41_math_start);
    for (uint32_t pass = 0; pass < job.passes; ++pass) {
        set_base_cfg(L1Base::Unpack0, job.input_addr);
        unpack_f32_to_dst_blocks(0u, router_scores_row / 4u, 0u);
        wait_tensix(WAIT_UNPACK0);
        const uint32_t t = wall_clock();
        PHYS_WR32(PC_BUF(1u), DSV41_MATH_ROUTER_SCORE);
        pcbuf_wait_idle(1u);
        sfpu += wall_clock() - t;
        pack_dst_rows(router_scores_row, 2u * router_plane_rows, job.output_addr, 64u);
    }
    trisc_stop(1u);
    volatile uint32_t *cycles = (volatile uint32_t *)job.cycles_addr;
    cycles[0] = wall_clock() - begin;
    cycles[1] = sfpu;
}

// The SFPU k-th leaf (TtDsv41KthJob).
static void dsv41_kth_bench(const volatile TtDsv41KthJob &job) {
    if (job.passes == 0u || job.count == 0u || job.count > TT_DSV41_KTH_KEYS || job.k == 0u || job.k > job.count ||
        job.bits == 0u || job.bits > 32u || job.order > 1u) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    uint32_t sfpu = 0, packed = 0;
    trisc_start(1u, dsv41_math_start);
    for (uint32_t pass = 0; pass < job.passes; ++pass) {
        const uint32_t begin = wall_clock();
        dsv41_kth(job.keys_addr, job.count, job.k, job.bits, job.order != 0u);
        pcbuf_wait_idle(1u);
        const uint32_t counted = wall_clock();
        pack_dst_rows(kth_out_row, 8u, job.out_addr, 64u);
        sfpu = counted - begin;
        packed = wall_clock() - counted;
    }
    trisc_stop(1u);
    PHYS_WR32(job.cycles_addr, sfpu);
    PHYS_WR32(job.cycles_addr + 4u, packed);
}

// The router top 6 bench (TtDsv41RouterTop6Job): the scores into Dst from row 0, the keys packed from the row after.
static void dsv41_router_top6_bench(const volatile TtDsv41RouterTop6Job &job) {
    if (job.passes == 0u) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    const uint32_t begin = wall_clock();
    uint32_t sfpu = 0;
    setup_f32_sfpu<DataFormat::FP32>();
    trisc_start(1u, dsv41_math_start);
    for (uint32_t pass = 0; pass < job.passes; ++pass) {
        set_base_cfg(L1Base::Unpack0, job.input_addr);
        unpack_f32_to_dst_blocks(0u, router_top6_out / 4u, 0u);
        wait_tensix(WAIT_UNPACK0);
        const uint32_t t = wall_clock();
        PHYS_WR32(PC_BUF(1u), DSV41_MATH_ROUTER_TOP6);
        pcbuf_wait_idle(1u);
        sfpu += wall_clock() - t;
        pack_dst_rows(router_top6_out, 8u * TT_DSV41_TOP_K, job.output_addr, 64u);
    }
    trisc_stop(1u);
    volatile uint32_t *cycles = (volatile uint32_t *)job.cycles_addr;
    cycles[0] = wall_clock() - begin;
    cycles[1] = sfpu;
}

// A stream of `passes` pieces (the same each pass): each next piece's scales while the SFPU works on this one's.
static void dsv41_router_reduce_bench(const volatile TtDsv41RouterReduceJob &job) {
    if (job.passes == 0u) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    const uint32_t begin = wall_clock();
    setup_f32_sfpu<DataFormat::FP32>();
    trisc_start(1u, dsv41_math_start);
    const uint32_t bias = job.input_addr + (TT_DSV41_BLOCK_CHIPS + 1u) * TT_DSV41_ROUTER_PIECE_VALUES * 4u;
    router_scales(job.squares_addr, job.input_addr);
    for (uint32_t pass = 0; pass < job.passes; ++pass) {
        router_reduce_start(job.input_addr, bias);
        if (pass + 1u < job.passes) {
            router_scales(job.squares_addr, job.input_addr);
        }
        router_reduce_end(job.candidates_addr);
    }
    trisc_stop(1u);
    *(volatile uint32_t *)job.cycles_addr = wall_clock() - begin;
}

static void dsv41_cast_bench(const volatile TtDsv41CastJob &job) {
    const uint32_t packet = job.packet;
    if (job.noc > 1u || job.tiles == 0u || 2u * job.tiles > 255u || packet == 0u || packet > TT_NOC_MAX_BULK_BYTES ||
        job.bytes == 0u || job.passes == 0u) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    const uint32_t noc = noc_base(job.noc);
    const Dsv41Caster c{noc, NOC_WRITE_BUF, broadcast_id, noc_local_coord(noc)};
    const uint32_t begin = wall_clock();
    for (uint32_t pass = 0; pass < job.passes; ++pass) {
        for (uint32_t done = 0; done < job.bytes; done += packet) {
            const uint32_t n = job.bytes - done < packet ? job.bytes - done : packet;
            dsv41_cast(c, job.rect, job.tiles, job.dst_addr + done, job.src_addr + done, n);
        }
    }
    *(volatile uint32_t *)job.cycles_addr = wall_clock() - begin;
}

static void dsv41_read_bench(const volatile TtDsv41ReadJob &job) {
    if (job.bytes == 0u) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    const uint32_t nonce = job.nonce;
    uint32_t rounds = 0;
    for (;;) {
        FENCE();
        if (*(const volatile uint32_t *)job.stop_addr == nonce) {
            break;
        }
        mvmul_read_strip(DramRef{job.coord, job.addr}, 0u, job.bytes, job.dst_addr, 0u);
        while (!noc_done_id(0u)) {
        }
        ++rounds;
    }
    *(volatile uint32_t *)job.rounds_addr = rounds;
}

static void dsv41_hc_row_dots(const volatile TtDsv41HcRowDotsJob &job) {
    const uint32_t rows = job.rows;
    if (rows == 0u || rows > TT_DSV41_SUMMER_ROWS || job.passes == 0u) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    const uint32_t begin = wall_clock();
    trisc_start(1u, dsv41_math_start);
    for (uint32_t pass = 0; pass < job.passes; ++pass) {
        hc_row_dots(job.slots_addr, rows, job.scratch_addr, (volatile float *)job.output_addr);
    }
    trisc_stop(1u);
    *(volatile uint32_t *)job.cycles_addr = wall_clock() - begin;
}

// Engram's row ids (TtDsv41EngramHashJob).
static void dsv41_engram_hash_bench(const volatile TtDsv41EngramHashJob &job) {
    if (job.rows == 0u || job.passes == 0u) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    TtDsv41EngramHash hash;
    copy_words(&hash, (const volatile TtDsv41EngramHash *)job.hash_addr, sizeof(hash));
    const volatile uint32_t *ids = (const volatile uint32_t *)job.ids_addr;
    volatile uint32_t *out = (volatile uint32_t *)job.rows_addr;
    const uint32_t begin = wall_clock();
    for (uint32_t pass = 0; pass < job.passes; ++pass) {
        for (uint32_t r = 0; r < job.rows; ++r) {
            uint32_t row_ids[TT_DSV41_ENGRAM_NGRAM], rows[TT_DSV41_ENGRAM_LOOKUPS];
            copy_words(row_ids, ids + r * TT_DSV41_ENGRAM_NGRAM, sizeof(row_ids));
            dsv41_engram_rows(hash, row_ids, rows);
            for (uint32_t k = 0; k < TT_DSV41_ENGRAM_LOOKUPS; ++k) {
                out[r * TT_DSV41_ENGRAM_LOOKUPS + k] = rows[k];
            }
        }
    }
    *(volatile uint32_t *)job.cycles_addr = wall_clock() - begin;
}

// Engram's gate on one summer (TtDsv41EngramGateJob).
static void dsv41_engram_gate_bench(const volatile TtDsv41EngramGateJob &job) {
    const uint32_t rows = job.rows;
    if (rows == 0u || rows > TT_DSV41_SUMMER_ROWS || job.passes == 0u || job.place >= TT_DSV41_BLOCK_CHIPS) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    constexpr uint32_t row_keys = TT_DSV41_SITE_CHUNKS * TT_DSV41_MHC_K * 2u;
    const volatile float *table = (const volatile float *)job.table_addr;
    volatile uint32_t *gates_out = (volatile uint32_t *)job.gates_addr;
    uint32_t gates[TT_DSV41_SUMMER_ROWS][TT_DSV41_MHC_STREAMS];
    uint32_t sums = 0, gating = 0;
    setup_f32_sfpu<DataFormat::FP32>();
    trisc_start(1u, dsv41_math_start);
    for (uint32_t pass = 0; pass < job.passes; ++pass) {
        const uint32_t begin = wall_clock();
        for (uint32_t r = 0; r < rows; ++r) {
            engram_row_sums(r, job.keys_addr + r * row_keys, job.weights_addr, job.scratch_addr,
                            (volatile float *)(job.table_addr +
                                               (job.place * TT_DSV41_SUMMER_ROWS + r) * TT_DSV41_HC_PARTIAL_BYTES));
        }
        const uint32_t summed = wall_clock();
        for (uint32_t r = 0; r < rows; ++r) {
            engram_row_gates(table, r, gates[r]);
        }
        sums += summed - begin;
        gating += wall_clock() - summed;
    }
    trisc_stop(1u);
    for (uint32_t i = 0; i < rows * TT_DSV41_MHC_STREAMS; ++i) {
        gates_out[i] = gates[i / TT_DSV41_MHC_STREAMS][i % TT_DSV41_MHC_STREAMS];
    }
    volatile uint32_t *cycles = (volatile uint32_t *)job.cycles_addr;
    cycles[0] = sums;
    cycles[1] = gating;
}

// The SFPU gap bench (TtDsv41SfpuGapJob). A body's code for the .ttinsn modes: `setup`, the body, a return.
constexpr uint32_t sfpu_gap_code_words = TT_DSV41_SFPU_GAP_SETUP + TT_DSV41_SFPU_GAP_BODY + 1u;
constexpr uint32_t sfpu_gap_test_replay = TT_DSV41_SFPU_GAP_SETUP;
constexpr uint32_t sfpu_gap_ref_replay = sfpu_gap_test_replay + TT_DSV41_SFPU_GAP_BODY;

static void sfpu_gap_words(const uint32_t *words, uint32_t count) {
    for (uint32_t i = 0; i < count; ++i) {
        PHYS_WR32(TENSIX_INST_BASE, words[i]);
    }
}

// A body from registers, a store an instruction with nothing between: the RISCV's fastest issue of runtime words.
static void sfpu_gap_stores(const uint32_t *w) {
    static_assert(TT_DSV41_SFPU_GAP_BODY == 12u);
    const uint32_t w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3], w4 = w[4], w5 = w[5];
    const uint32_t w6 = w[6], w7 = w[7], w8 = w[8], w9 = w[9], w10 = w[10], w11 = w[11];
    __asm__ volatile("sw %1, 0(%0)\nsw %2, 0(%0)\nsw %3, 0(%0)\nsw %4, 0(%0)\nsw %5, 0(%0)\nsw %6, 0(%0)\n"
                     "sw %7, 0(%0)\nsw %8, 0(%0)\nsw %9, 0(%0)\nsw %10, 0(%0)\nsw %11, 0(%0)\nsw %12, 0(%0)"
                     :
                     : "r"(TENSIX_INST_BASE), "r"(w0), "r"(w1), "r"(w2), "r"(w3), "r"(w4), "r"(w5), "r"(w6), "r"(w7),
                       "r"(w8), "r"(w9), "r"(w10), "r"(w11)
                     : "memory");
}

// Thread 1's part: the job's address, then a pass of bodies at each word BRISC pushes, and a word back at its end.
extern "C" void dsv41_sfpu_gap_main() {
    trisc_thread_init();
    TTI_SFPENCC(0u, 0u, 0u, 10u);
    const volatile TtDsv41SfpuGapJob &job = *(const volatile TtDsv41SfpuGapJob *)pcbuf_pop();
    const uint32_t issue = job.issue;
    uint32_t init[TT_DSV41_SFPU_GAP_INIT], setup[TT_DSV41_SFPU_GAP_SETUP];
    uint32_t test[TT_DSV41_SFPU_GAP_BODY], ref[TT_DSV41_SFPU_GAP_BODY];
    for (uint32_t i = 0; i < TT_DSV41_SFPU_GAP_INIT; ++i) {
        init[i] = job.init[i];
    }
    for (uint32_t i = 0; i < TT_DSV41_SFPU_GAP_SETUP; ++i) {
        setup[i] = job.setup[i];
    }
    for (uint32_t i = 0; i < TT_DSV41_SFPU_GAP_BODY; ++i) {
        test[i] = job.test[i];
        ref[i] = job.ref[i];
    }
    void (*const test_code)() = (void (*)())job.code_addr;
    void (*const ref_code)() = (void (*)())(job.code_addr + sfpu_gap_code_words * 4u);
    if (issue == TT_DSV41_SFPU_GAP_TTINSN_UNFUSED) {
        trisc_disable_ttinsn_fusion();
    }
    if (issue == TT_DSV41_SFPU_GAP_REPLAY) {
        TTI_REPLAY(0u, TT_DSV41_SFPU_GAP_SETUP, 0u, 1u);
        sfpu_gap_words(setup, TT_DSV41_SFPU_GAP_SETUP);
        TTI_REPLAY(sfpu_gap_test_replay, TT_DSV41_SFPU_GAP_BODY, 0u, 1u);
        sfpu_gap_words(test, TT_DSV41_SFPU_GAP_BODY);
        TTI_REPLAY(sfpu_gap_ref_replay, TT_DSV41_SFPU_GAP_BODY, 0u, 1u);
        sfpu_gap_words(ref, TT_DSV41_SFPU_GAP_BODY);
    }
    for (;;) {
        (void)pcbuf_pop();
        sfpu_gap_words(init, TT_DSV41_SFPU_GAP_INIT);
        for (uint32_t body = 0; body < TT_DSV41_SFPU_GAP_BODIES; ++body) {
            tensix_instruction(TT_OP_SETC16(1u, 4u * body));
            if (issue == TT_DSV41_SFPU_GAP_STORES) {
                sfpu_gap_words(setup, TT_DSV41_SFPU_GAP_SETUP);
                sfpu_gap_stores(test);
                sfpu_gap_words(setup, TT_DSV41_SFPU_GAP_SETUP);
                sfpu_gap_stores(ref);
            } else if (issue == TT_DSV41_SFPU_GAP_REPLAY) {
                TTI_REPLAY(0u, TT_DSV41_SFPU_GAP_SETUP, 0u, 0u);
                TTI_REPLAY(sfpu_gap_test_replay, TT_DSV41_SFPU_GAP_BODY, 0u, 0u);
                TTI_REPLAY(0u, TT_DSV41_SFPU_GAP_SETUP, 0u, 0u);
                TTI_REPLAY(sfpu_gap_ref_replay, TT_DSV41_SFPU_GAP_BODY, 0u, 0u);
            } else {
                test_code();
                ref_code();
            }
        }
        TTI_SETC16(1u, 0u);
        mailbox_push(MAILBOX_BRISC, 0u);
    }
}

TT_TRISC_ENTRY(dsv41_sfpu_gap_start, dsv41_sfpu_gap_main);

// One round of each of `load`'s ingredients, from BRISC.
static void sfpu_gap_load(uint32_t load, uint32_t input_addr, uint32_t scratch_addr, uint32_t coord) {
    constexpr uint32_t lreg = TT_DSV41_SFPU_GAP_LOAD_LREG, row = TT_DSV41_SFPU_GAP_LOAD_ROW;
    constexpr uint32_t thread2 = TENSIX_INST_BASE + 0x20000u;
    if (load & TT_DSV41_SFPU_GAP_LOAD_SFPU) {
        for (uint32_t i = 0; i < 4u; ++i) {
            TTI_SFPLOADI(lreg, 0u, 0x3F80u);
            TTI_SFPMUL(9u, 9u, 9u, lreg, 0u);
            TTI_SFPMOV(0u, 9u, lreg, 0u);
            TTI_SFPNOP;
        }
    }
    if (load & TT_DSV41_SFPU_GAP_LOAD_SFPU_T2) {
        for (uint32_t i = 0; i < 4u; ++i) {
            PHYS_WR32(thread2, TT_OP_SFPLOADI(lreg, 0u, 0x3F80u));
            PHYS_WR32(thread2, TT_OP_SFPMUL(9u, 9u, 9u, lreg, 0u));
            PHYS_WR32(thread2, TT_OP_SFPMOV(0u, 9u, lreg, 0u));
            PHYS_WR32(thread2, TT_OP_SFPNOP);
        }
    }
    if (load & TT_DSV41_SFPU_GAP_LOAD_DST) {
        for (uint32_t i = 0; i < 4u; ++i) {
            TTI_SFPSTORE(9u, 3u, 0u, row + 8u);
            TTI_SFPLOAD(lreg, 3u, 0u, row + 10u);
        }
    }
    if (load & TT_DSV41_SFPU_GAP_LOAD_CFG) {
        for (uint32_t i = 0; i < 4u; ++i) {
            set_base_cfg_pipelined(L1Base::Unpack1, scratch_addr);
        }
    }
    if (load & TT_DSV41_SFPU_GAP_LOAD_UNPACK) {
        set_base_cfg(L1Base::Unpack0, input_addr);
        unpack_f32_to_dst_blocks(0u, TT_DSV41_SFPU_GAP_INPUT_BLOCKS, row);
        wait_tensix(WAIT_UNPACK0);
    }
    if (load & TT_DSV41_SFPU_GAP_LOAD_PACK) {
        pack_source_y_stride(64u);
        set_base_cfg(L1Base::Pack, scratch_addr);
        pack_dst_quads(row, 8u);
        wait_tensix(WAIT_PACK);
    }
    if (load & TT_DSV41_SFPU_GAP_LOAD_NOC) {
        noc_read_to_l1(coord, input_addr, scratch_addr + TT_DSV41_SFPU_GAP_SCRATCH_BYTES / 2u,
                       TT_DSV41_SFPU_GAP_SCRATCH_BYTES / 2u);
    }
}

static void dsv41_sfpu_gap(const volatile TtDsv41SfpuGapJob &job) {
    if (job.passes == 0u || job.issue > TT_DSV41_SFPU_GAP_TTINSN_UNFUSED || job.load >> TT_DSV41_SFPU_GAP_LOADS) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    volatile uint32_t *code = (volatile uint32_t *)job.code_addr;
    for (uint32_t half = 0; half < 2u; ++half) {
        const volatile uint32_t *body = half ? job.ref : job.test;
        volatile uint32_t *at = code + half * sfpu_gap_code_words;
        // .ttinsn's encoding: the word rotated left by two bits (tt-isa-documentation, PushTensixInstruction.md).
        for (uint32_t i = 0; i < TT_DSV41_SFPU_GAP_SETUP; ++i) {
            at[i] = job.setup[i] << 2 | job.setup[i] >> 30;
        }
        for (uint32_t i = 0; i < TT_DSV41_SFPU_GAP_BODY; ++i) {
            at[TT_DSV41_SFPU_GAP_SETUP + i] = body[i] << 2 | body[i] >> 30;
        }
        at[sfpu_gap_code_words - 1u] = 0x00008067u; // ret
    }
    settle(job.code_addr + (2u * sfpu_gap_code_words - 1u) * 4u);
    const uint32_t coord = noc_rd(NOC_ID_LOGICAL) & 0xFFFu;
    const uint32_t input = job.input_addr, load = job.load;
    const uint32_t scratch = job.stage_addr + TT_DSV41_SFPU_GAP_STAGE_BYTES;
    setup_f32_sfpu<DataFormat::FP32>();
    set_base_cfg(L1Base::Unpack0, input);
    unpack_f32_to_dst_blocks(0u, TT_DSV41_SFPU_GAP_INPUT_BLOCKS, TT_DSV41_SFPU_GAP_INPUT_ROW);
    wait_tensix(WAIT_UNPACK0);
    trisc_start(1u, dsv41_sfpu_gap_start);
    PHYS_WR32(PC_BUF(1u), (uint32_t)&job);
    const volatile uint32_t *stage = (const volatile uint32_t *)job.stage_addr;
    TtDsv41SfpuGapResult result{};
    for (uint32_t pass = 0; pass < job.passes; ++pass) {
        PHYS_WR32(PC_BUF(1u), pass);
        while (!mailbox_ready(MAILBOX_TRISC(1u))) {
            sfpu_gap_load(load, input, scratch, coord);
        }
        (void)mailbox_pop(MAILBOX_TRISC(1u));
        pcbuf_wait_idle(1u);
        pack_dst_rows(0u, TT_DSV41_SFPU_GAP_BODIES * 4u, job.stage_addr, 64u);
        FENCE();
        for (uint32_t body = 0; body < TT_DSV41_SFPU_GAP_BODIES; ++body) {
            uint32_t lanes = 0;
            for (uint32_t lane = 0; lane < 32u; ++lane) {
                const uint32_t got = stage[body * 64u + lane * 2u], want = stage[body * 64u + lane * 2u + 1u];
                if (got == want) {
                    continue;
                }
                if (result.lanes + lanes == 0u) {
                    result.first_body = pass * TT_DSV41_SFPU_GAP_BODIES + body;
                    result.first_lane = lane;
                    result.got = got;
                    result.want = want;
                }
                ++lanes;
            }
            result.lanes += lanes;
            result.bodies += lanes ? 1u : 0u;
        }
    }
    trisc_stop(1u);
    volatile TtDsv41SfpuGapResult *out = (volatile TtDsv41SfpuGapResult *)job.result_addr;
    out->bodies = result.bodies;
    out->lanes = result.lanes;
    out->first_body = result.first_body;
    out->first_lane = result.first_lane;
    out->got = result.got;
    out->want = result.want;
}

#if TT_DSV41_LOWLAT
// A bank of the slice's down (dsv41.h): its 4 weight tiles against the hidden's K chunk SrcB's counter is at, onto 4
// output tiles' Dst rows from `row` past Dst's counter. The fourth MVMUL releases SrcA (`flip` 1; 3 for the slice's
// last, SrcB with it) and steps the counters by AddrMod `mod`: 5 stays in the K chunk, 2 goes to the next, and 6
// (xslice_down_begin) with it to the next pair of groups' Dst rows.
template<uint32_t flip, uint32_t mod, uint32_t row> [[gnu::always_inline]] static inline void xslice_down_bank() {
    TTI_MVMUL(0u, 0u, 5u, row);
    TTI_MVMUL(0u, 0u, 5u, row + 8u);
    TTI_MVMUL(0u, 0u, 5u, row + 16u);
    TTI_MVMUL(flip, 0u, mod, row + 24u);
}

// A pair of groups' banks but its last, each behind the unpack of the bank after it.
static void xslice_down_pair_head() {
    for (uint32_t c = 0; c + 1u < TT_DSV41_XSLICE_K_TILES; ++c) {
        matmul_unpack_a();
        xslice_down_bank<1u, 5u, 0u>();
        matmul_unpack_a();
        xslice_down_bank<1u, 2u, 32u>();
    }
    matmul_unpack_a();
    xslice_down_bank<1u, 5u, 0u>();
}

// The matmul set up for the slice's down: BFP4 sections of a Dst pass against one kept SrcB bank of 8 tokens, FP32
// out. AddrMod 6 ends a pair of groups: the next K chunk (SrcB's counter wraps to the first) and the next 64 Dst rows.
static void xslice_down_begin() {
    matmul_begin<DataFormat::BFP4, TT_EP32_INPUT_BLOCKS, DataFormat::BF16, false>(TT_STRIP_SECTION_TILES);
    math_pack_config(DataFormat::BFP4, DataFormat::BF16, DataFormat::FP32, true);
    pack_config(true, true, false);
    pack_source_y_stride(64u);
    TTI_SETC16(18u, 0x1010u);
    TTI_SETC16(34u, 0x0040u);
}

static void xslice_down_end() {
    TTI_SETADC(4u, 0u, 1u, 0u);
    ep32_addrmods();
    matmul_end();
}

// A Dst pass's output tiles' first `tokens` rows each, onward from `addr`, once the FPU is done with them.
static void xslice_down_pack(uint32_t addr, uint32_t tokens) {
    const uint32_t step = tokens > 4u ? 1u : 3u;
    const uint32_t rows = tokens > 4u ? tokens - 4u : tokens;
    const uint32_t tail = TT_OP_PACR(0u, 0u, 0u, step, 0u, 0u, (1u << rows) - 1u, 0u, 0u, 0u, 0u, 0u);
    set_pack_output_base_pipelined(addr);
    TTI_STALLWAIT(STALL_PACK, WAIT_FPU);
    TTI_SETADC(4u, 0u, 1u, 0u);
    for (uint32_t t = 0; t < TT_DSV41_XSLICE_PASS_TILES; ++t) {
        if (tokens > 4u) {
            TTI_PACR(0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
        }
        tensix_instruction(t + 1u < TT_DSV41_XSLICE_PASS_TILES ? tail : tail | 1u);
    }
}

// A Dst pass's output tiles' rows of each of the first `tokens` tokens, a run a token: token t's onward from `addr`
// + t * `stride`.
static void xslice_down_pack_tokens(uint32_t addr, uint32_t stride, uint32_t tokens) {
    for (uint32_t t = 0; t < tokens; ++t) {
        const uint32_t row = TT_OP_PACR(0u, 0u, 0u, 3u, 0u, 0u, 1u << (t & 3u), 0u, 0u, 0u, 0u, 0u);
        set_pack_output_base_pipelined(addr + t * stride);
        TTI_STALLWAIT(STALL_PACK, WAIT_FPU);
        tensix_instruction(TT_OP_SETADC(4u, 0u, 1u, t & 4u));
        for (uint32_t tile = 0; tile < TT_DSV41_XSLICE_PASS_TILES; ++tile) {
            tensix_instruction(tile + 1u < TT_DSV41_XSLICE_PASS_TILES ? row : row | 1u);
        }
    }
}

// The slice's down (dsv41.h): the weights at `weights` against the hidden block at `hidden`, the first `tokens`
// tokens' partial to `output`, or with `by_token` each token's a run of its own, TT_DSV41_XSLICE_PARTIAL_BYTES apart.
// SrcB is unpacked once and kept; a section's banks then go through SrcA one behind the unpacker, and its Dst pass is
// packed while the next section's first bank unpacks. `landed(s)` returns once section s is in L1, ahead of its first
// unpack.
template<typename Landed>
static void dsv41_xslice_down(uint32_t weights, uint32_t hidden, uint32_t output, uint32_t tokens, bool by_token,
                              Landed landed) {
    constexpr uint32_t sections = TT_DSV41_XSLICE_DOWN_SECTIONS;
    constexpr uint32_t pairs = TT_DSV41_XSLICE_PASS_TILES / 8u;
    const uint32_t section_out = TT_DSV41_XSLICE_PASS_TILES * tokens * 64u;
    set_base_cfg(L1Base::Unpack0, weights);
    set_base_cfg(L1Base::Unpack1, hidden);
    matmul_unpack_rewind();
    TTI_UNPACR(1u, 4u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
    landed(0u);
    matmul_unpack_a();
    for (uint32_t s = 0; s < sections; ++s) {
        TTI_STALLWAIT(STALL_MATH, WAIT_PACK);
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
        TTI_ZEROACC(3u, 0u, 0u, 0u, 0u);
        for (uint32_t p = 0; p + 1u < pairs; ++p) {
            xslice_down_pair_head();
            matmul_unpack_a();
            xslice_down_bank<1u, 6u, 32u>();
        }
        xslice_down_pair_head();
        if (s + 1u < sections) {
            landed(s + 1u);
            matmul_next_section(weights + (s + 1u) * TT_DSV41_XSLICE_DOWN_SECTION_BYTES);
            matmul_unpack_a();
            xslice_down_bank<1u, 6u, 32u>();
        } else {
            xslice_down_bank<3u, 6u, 32u>();
        }
        if (by_token) {
            xslice_down_pack_tokens(output + s * TT_DSV41_XSLICE_PASS_TILES * 64u, TT_DSV41_XSLICE_PARTIAL_BYTES,
                                    tokens);
        } else {
            xslice_down_pack(output + s * section_out, tokens);
        }
    }
    wait_tensix(WAIT_PACK);
}

// The slice's down alone (TtDsv41XsliceDownJob).
static void dsv41_xslice_down_bench(const volatile TtDsv41XsliceDownJob &job) {
    const uint32_t tokens = job.tokens, passes = job.passes;
    if (passes == 0u || tokens == 0u || tokens > TT_DSV41_XSLICE_TOKENS) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    xslice_down_begin();
    uint32_t cycles = 0;
    for (uint32_t pass = 0; pass < passes; ++pass) {
        const uint32_t begin = wall_clock();
        dsv41_xslice_down(job.weights_addr, job.hidden_addr, job.output_addr, tokens, false, [](uint32_t) {});
        cycles = wall_clock() - begin;
    }
    xslice_down_end();
    PHYS_WR32(job.cycles_addr, cycles);
}

// A slice's pass as a tile runs it (TtDsv41XsliceJob's fields; TtDsv41XsliceTileJob's of one expert).
struct Xslice {
    uint32_t flight, channel, endpoints, dram_addr;
    uint32_t slice_addr, tokens_addr, gate_addr, hidden_addr, output_addr;
    uint32_t tokens;
    bool by_token;
};

// Strip k of the slice (dsv41.h) from DRAM on its way to its place in L1, under the transaction of its turn.
static void xslice_read(const Xslice &x, uint32_t k) {
    const uint32_t channel = (x.channel + k) % TT_BH_DRAM_CHANNELS;
    const DramRef slot{tt_bh_dram_coord(channel, x.endpoints >> 2u * channel & 3u), x.dram_addr};
    mvmul_read_strip(slot, dsv41_xslice_strip_slot_at(k), dsv41_xslice_strip_bytes(k),
                     x.slice_addr + dsv41_xslice_strip_at(k), k % x.flight);
}

// The slice's first flight of strips on their way.
static void xslice_reads_begin(const Xslice &x) {
    for (uint32_t k = 0; k < x.flight; ++k) {
        xslice_read(x, k);
    }
}

// Strip k once it is in L1, the strip a flight after it then on its way; the cycles it was waited for.
static uint32_t xslice_take(const Xslice &x, uint32_t k) {
    if (x.flight == 0u) {
        return 0u;
    }
    const uint32_t begin = wall_clock();
    noc_wait_outstanding_id(k % x.flight);
    if (k + x.flight < TT_DSV41_XSLICE_STRIPS) {
        xslice_read(x, k + x.flight);
    }
    return wall_clock() - begin;
}

// A slice's pass once its first reads are on their way (xslice_reads_begin) and its token block is laid, its
// tokens' scales `scales`; returns the cycles it waited for strips.
static uint32_t dsv41_xslice(const Xslice &x, const uint32_t *scales) {
    constexpr uint32_t gate_up = 2u * TT_DSV41_XSLICE_K_TILES;
    uint32_t waited = 0;
    for (uint32_t u = 0; u < TT_DSV41_XSLICE_K_TILES; ++u) {
        matmul_begin<DataFormat::BFP4, TT_EP32_INPUT_BLOCKS_BFP8, DataFormat::BF16, false>(TT_DSV41_GATE_UP_K_TILES);
        for (uint32_t up = 0; up < 2u; ++up) {
            const uint32_t k = 2u * u + up;
            waited += xslice_take(x, k);
            matmul_block<DataFormat::BFP4, TT_EP32_INPUT_BLOCKS_BFP8, DataFormat::BF16>(
                x.slice_addr + dsv41_xslice_strip_at(k), x.tokens_addr, x.gate_addr + up * TT_DSV41_TILE_BYTES,
                TT_DSV41_GATE_UP_K_TILES);
        }
        matmul_end();
        dsv41_swiglu(x.gate_addr, 0u, 1u, scales, x.hidden_addr + u * TT_DSV41_TILE_BYTES);
    }
    xslice_down_begin();
    dsv41_xslice_down(x.slice_addr + dsv41_xslice_strip_at(gate_up), x.hidden_addr, x.output_addr, x.tokens, x.by_token,
                      [&](uint32_t s) { waited += xslice_take(x, gate_up + s); });
    xslice_down_end();
    return waited;
}

// Whether a job's flight runs; its transactions cleared of what an earlier image left.
static bool xslice_reads_run(uint32_t flight) {
    if (flight > TT_DSV41_XSLICE_MAX_FLIGHT) {
        return false;
    }
    for (uint32_t id = 0; id < flight; ++id) {
        noc_clear_outstanding(NOC0_BASE, id);
    }
    return true;
}

static void dsv41_xslice_bench(const volatile TtDsv41XsliceJob &job) {
    const uint32_t tokens = job.tokens, passes = job.passes;
    if (passes == 0u || tokens == 0u || tokens > TT_DSV41_XSLICE_TOKENS || job.channel >= TT_BH_DRAM_CHANNELS ||
        !xslice_reads_run(job.flight)) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    const Xslice x{job.flight,    job.channel,     job.endpoints,   job.dram_addr, job.slice_addr, job.tokens_addr,
                   job.gate_addr, job.hidden_addr, job.output_addr, tokens,        false};
    uint32_t scales[TT_EP32_TOKEN_BLOCK];
    copy_words(scales, (const volatile uint32_t *)job.scales_addr, sizeof(scales));
    uint32_t cycles = 0, waited = 0;
    for (uint32_t pass = 0; pass < passes; ++pass) {
        const uint32_t begin = wall_clock();
        xslice_reads_begin(x);
        waited = dsv41_xslice(x, scales);
        cycles = wall_clock() - begin;
    }
    volatile uint32_t *out = (volatile uint32_t *)job.cycles_addr;
    out[0] = cycles;
    out[1] = waited;
}

// The first `count` rows at `rows` (BFP8, TT_DSV41_ROW_BYTES) re-laid as the tokens of the block at `tokens`
// (TT_EP32_INPUT_BLOCKS_BFP8), the block's other tokens zero: dsv41_relayout's way over the whole K, a section a
// Dst pass.
static void xslice_relay(const uint32_t *rows, uint32_t count, uint32_t tokens) {
    constexpr uint32_t chunks = TT_EP32_BFP8_SECTION_CHUNKS, block = TT_EP32_TOKEN_BLOCK;
    unpack0_config(DataFormat::BFP8, 16u, 16u, TT_DSV41_DIM / 256u, false, false);
    unpack0_destination(16u);
    math_pack_config(DataFormat::BFP8, DataFormat::BF16, DataFormat::BF16, true);
    pack_bfp8_config(chunks * block * TT_MVMUL_TILE_DIM);
    unpack_bf16_to_srca_bounds<256u>();
    TTI_SETADC(1u, 1u, 1u, 0u);
    for (uint32_t first = 0; first < TT_DSV41_GATE_UP_K_TILES; first += chunks) {
        TTI_ZEROACC(3u, 0u, 0u, 0u, 0u);
        for (uint32_t t = 0; t < count; ++t) {
            TTI_STALLWAIT(STALL_CFG, WAIT_UNPACK0);
            set_base_cfg_pipelined(L1Base::Unpack0, rows[t]);
            for (uint32_t c = 0; c < chunks; c += 16u) {
                unpack_bf16_to_srca_block((first + c) / 16u);
                for (uint32_t i = 0; i < 16u; ++i) {
                    tensix_instruction(TT_OP_MOVA2D(0u, i, 0u, 0u, (c + i) * block + t));
                }
                TTI_CLEARDVALID(1u, 0u);
            }
        }
        pack_dst_rows(0u, chunks * block, tokens + first / chunks * TT_EP32_BFP8_SECTION_BYTES,
                      matmul_row_bytes(DataFormat::BF16));
    }
    tensix_instruction(TT_OP_SETADC(1u, 0u, 2u, 0u));
    pack_config(true, false, false);
}

// Volatile stores keep the compiler from calling memset, which the image does not have.
static void xslice_zero_words(uint32_t *at, uint32_t words) {
    volatile uint32_t *word = at;
    for (uint32_t i = 0; i < words; ++i) {
        word[i] = 0u;
    }
}

// The xslice tiles' writes to the summers, on NoC 1 apart from the strips' reads.
#define XSLICE_SEND_ID 11u

static const volatile TtDsv41XsliceTail &xslice_tail(uint32_t rows_addr, uint32_t r) {
    return *(const volatile TtDsv41XsliceTail *)(rows_addr + r * TT_DSV41_XSLICE_ROW_SLOT_BYTES + TT_DSV41_ROW_BYTES);
}

// The layer's slice of expert `e` on the tile (TtDsv41XsliceTileJob): its rows found and re-laid under its first
// reads, its pass, each token's partial to its row's summer, then the flags.
static void xslice_tile_expert(const volatile TtDsv41XsliceTileJob &job, uint32_t e) {
    uint32_t rows[TT_DSV41_XSLICE_TOKENS], slots[TT_DSV41_XSLICE_TOKENS], scales[TT_EP32_TOKEN_BLOCK];
    xslice_zero_words(scales, TT_EP32_TOKEN_BLOCK);
    uint32_t tokens = 0;
    for (uint32_t r = 0; r < job.rows; ++r) {
        const volatile TtDsv41XsliceTail &tail = xslice_tail(job.rows_addr, r);
        for (uint32_t k = 0; k < TT_DSV41_TOP_K; ++k) {
            if (tail.experts[k] != e) {
                continue;
            }
            if (tokens == TT_DSV41_XSLICE_TOKENS) {
                ep32_fail(TT_EP32_ERROR_EXPERT_PAIRS);
                return;
            }
            rows[tokens] = job.rows_addr + r * TT_DSV41_XSLICE_ROW_SLOT_BYTES;
            slots[tokens] = r % job.summer_rows * TT_DSV41_TOP_K + k;
            scales[tokens] = std::bit_cast<uint32_t>(float(tail.scale));
            ++tokens;
        }
    }
    const Xslice x{job.flight,
                   e % TT_BH_DRAM_CHANNELS,
                   job.endpoints,
                   job.dram_addr + e * TT_DSV41_XSLICE_SLOT_BYTES,
                   job.slice_addr,
                   job.tokens_addr,
                   job.gate_addr,
                   job.hidden_addr,
                   job.output_addr,
                   tokens,
                   true};
    xslice_reads_begin(x);
    xslice_relay(rows, tokens, job.tokens_addr);
    (void)dsv41_xslice(x, scales);
    const uint32_t local = noc_local_coord(NOC1_BASE);
    const volatile uint32_t *summers = (const volatile uint32_t *)job.summers_addr;
    const auto summer = [&](uint32_t t) { return summers[(rows[t] - job.rows_addr) / TT_DSV41_XSLICE_ROW_SLOT_BYTES]; };
    for (uint32_t t = 0; t < tokens; ++t) {
        const uint32_t src = job.output_addr + t * TT_DSV41_XSLICE_PARTIAL_BYTES;
        const uint32_t dst = job.sum_slots_addr + slots[t] * TT_DSV41_XSLICE_PARTIAL_BYTES;
        for (uint32_t done = 0; done < TT_DSV41_XSLICE_PARTIAL_BYTES; done += TT_NOC_PACKET_BYTES) {
            const uint32_t left = TT_DSV41_XSLICE_PARTIAL_BYTES - done;
            noc_write(NOC1_BASE, local, summer(t), dst + done, src + done,
                      left < TT_NOC_PACKET_BYTES ? left : TT_NOC_PACKET_BYTES, XSLICE_SEND_ID, true);
        }
    }
    noc_wait_done(NOC1_BASE, XSLICE_SEND_ID);
    // The flag's line is staged in the token block's first words: the block is laid again before it is read.
    store_settled(job.tokens_addr, job.nonce);
    for (uint32_t t = 0; t < tokens; ++t) {
        noc_write(NOC1_BASE, local, summer(t), job.sum_flags_addr + slots[t] * 16u, job.tokens_addr, 16u,
                  XSLICE_SEND_ID, true);
    }
    noc_wait_done(NOC1_BASE, XSLICE_SEND_ID);
}

static void dsv41_xslice_tile(const volatile TtDsv41XsliceTileJob &job) {
    constexpr uint32_t experts = TT_DSV41_EXPERTS;
    if (job.rows == 0u || job.rows > TT_DSV41_XSLICE_ROWS || job.tiles == 0u || job.tile >= job.tiles ||
        job.flight == 0u || job.summer_rows == 0u || !xslice_reads_run(job.flight)) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    noc_clear_outstanding(NOC1_BASE, XSLICE_SEND_ID);
    volatile uint32_t *stamps = (volatile uint32_t *)job.stamps_addr;
    stamps[0] = wall_clock();
    uint32_t touched[(experts + 31u) / 32u];
    xslice_zero_words(touched, (experts + 31u) / 32u);
    for (uint32_t r = 0; r < job.rows; ++r) {
        const volatile TtDsv41XsliceTail &tail = xslice_tail(job.rows_addr, r);
        wait_for_word(tail.nonce, job.nonce);
        for (uint32_t k = 0; k < TT_DSV41_TOP_K; ++k) {
            const uint32_t e = tail.experts[k];
            if (e >= experts) {
                ep32_fail(TT_EP32_ERROR_JOB);
                return;
            }
            touched[e / 32u] |= 1u << e % 32u;
        }
    }
    stamps[1] = wall_clock();
    uint32_t index = 0, slices = 0;
    for (uint32_t e = 0; e < experts; ++e) {
        if (!(touched[e / 32u] >> e % 32u & 1u) || index++ % job.tiles != job.tile) {
            continue;
        }
        xslice_tile_expert(job, e);
        ++slices;
    }
    stamps[2] = wall_clock();
    stamps[3] = slices;
}

template<uint32_t row> static void xslice_sum_rows() {
    sfpu_dsv41_xslice_sum_body<row, 64u>();
    sfpu_dsv41_xslice_sum_body<row + 2u, 64u>();
}

// A chunk of 1,024 values of a row's 6 partials, rank k's in Dst rows 64 k on, summed over rank 0's.
static void xslice_sum_chunk() {
    xslice_sum_rows<0u>();
    xslice_sum_rows<4u>();
    xslice_sum_rows<8u>();
    xslice_sum_rows<12u>();
    xslice_sum_rows<16u>();
    xslice_sum_rows<20u>();
    xslice_sum_rows<24u>();
    xslice_sum_rows<28u>();
    xslice_sum_rows<32u>();
    xslice_sum_rows<36u>();
    xslice_sum_rows<40u>();
    xslice_sum_rows<44u>();
    xslice_sum_rows<48u>();
    xslice_sum_rows<52u>();
    xslice_sum_rows<56u>();
    xslice_sum_rows<60u>();
}

static void dsv41_xslice_sum(const volatile TtDsv41XsliceSumJob &job) {
    constexpr uint32_t chunk_blocks = 16u, chunks = TT_DSV41_DIM / (chunk_blocks * 64u);
    if (job.rows == 0u) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    volatile uint32_t *stamps = (volatile uint32_t *)job.stamps_addr;
    stamps[0] = wall_clock();
    setup_f32_sfpu<DataFormat::FP32>();
    TTI_SFPENCC(0u, 0u, 0u, 10u);
    for (uint32_t r = 0; r < job.rows; ++r) {
        for (uint32_t k = 0; k < TT_DSV41_TOP_K; ++k) {
            wait_for_word(*(const volatile uint32_t *)(job.flags_addr + (r * TT_DSV41_TOP_K + k) * 16u), job.nonce);
        }
        stamps[1] = wall_clock();
        const volatile uint32_t *w = (const volatile uint32_t *)job.weights_addr + r * TT_DSV41_TOP_K;
        sfpu_combine6_weights(w[0], w[1], w[2], w[3], w[4], w[5]);
        for (uint32_t c = 0; c < chunks; ++c) {
            for (uint32_t k = 0; k < TT_DSV41_TOP_K; ++k) {
                wait_tensix(WAIT_UNPACK0);
                set_base_cfg(L1Base::Unpack0,
                             job.slots_addr + (r * TT_DSV41_TOP_K + k) * TT_DSV41_XSLICE_PARTIAL_BYTES);
                unpack_f32_to_dst_blocks(c * chunk_blocks, chunk_blocks, 64u * k);
            }
            TTI_STALLWAIT(STALL_SFPU, WAIT_UNPACK0);
            xslice_sum_chunk();
            pack_dst_rows(0u, 64u, job.out_addr + r * TT_DSV41_XSLICE_PARTIAL_BYTES + c * chunk_blocks * 256u, 64u);
        }
    }
    TTI_SETADCXX(1u, 63u, 0u);
    TTI_SETADC(1u, 0u, 2u, 0u);
    pack_source_y_stride(0u);
    stamps[2] = wall_clock();
}

// The farm's tiles and summers. A summer's pieces go through the chip's
// pumps on NoC 1: a producer on initiator 3, its claims on the atomic one, as an owner's; its writes to a ring summer
// of its own chip on the write initiator under a transaction of their own.
#define FARM_BUF 3u
#define FARM_WRITE_ID 10u
#define FARM_CLAIM_ID 12u
#define FARM_PUMP_ID 13u
#define FARM_CREDIT_ID 14u
// Its casts go out under the id decode's own NoC 1 casts leave unusable, which no role waits on: a cast's count stays
// on the tile's NIU after the launch, and under a member's write id (DSV41_SHARED_WRITE_ID) it stopped the q_a jobs a
// later launch of another kind put on a summer's tile.
#define FARM_CAST_ID broadcast_id
// An xslice tile's reads of its rows from their chip summers, on NoC 1.
#define FARM_ROW_ID 12u

// Row `row`'s tail in the layer's table.
static const volatile TtDsv41XsliceTail &farm_table(uint32_t row) {
    return *(const volatile TtDsv41XsliceTail *)dsv41_farm_table(row);
}

// A tile's layer: the block rows it has read (a bit a row) and its work for its stamps.
struct FarmLayer {
    uint32_t have, units, tokens, waited, lay, pass, send;
};

// A farm job's place in its launch: a step (a looped launch's, else 0) and a layer of it.
struct FarmAt {
    uint32_t step, layer;
};

// The layer after `at` in the job's steps (dsv41_farm_step_layers): the next step's first after a step's last, and
// past the job's steps after its last.
template<typename Job> static FarmAt farm_after(const Job &job, FarmAt at) {
    if (at.layer + 1u < dsv41_farm_step_layers(job, at.step)) {
        return {at.step, at.layer + 1u};
    }
    return {at.step + 1u, job.first};
}

template<typename Job> static uint32_t farm_nonce(const Job &job, FarmAt at) {
    return tt_nonce_add(job.nonce, at.step * TT_DSV41_STEP_NONCES + at.layer);
}

// A unit of the tile's chip, the deal's grain: token group u (TtDsv41FarmTileJob unit_tokens of the expert's rows, in
// row order) of expert e's j-th slice there, as a key in the deal's order: by group, then expert, then slice.
#define FARM_NO_UNIT 0xFFFFu
static_assert(TT_DSV41_EXPERTS <= 512u && TT_DSV41_XSLICE_ROWS <= 32u);
constexpr uint32_t farm_unit(uint32_t u, uint32_t e, uint32_t j) {
    return u << 10 | e << 1 | j;
}
constexpr uint32_t farm_unit_group(uint32_t unit) {
    return unit >> 10;
}
constexpr uint32_t farm_unit_expert(uint32_t unit) {
    return unit >> 1 & 0x1FFu;
}
constexpr uint32_t farm_unit_slice(uint32_t unit) {
    return unit & 1u;
}

static bool farm_in(const uint32_t *set, uint32_t e) {
    return set[e / 32u] >> e % 32u & 1u;
}

// The chip's units of the experts in `set` (a bit an expert), expert e's units_of(e) groups of its one slice there or
// its two (`two`, a bit an expert), in the deal's order: each(unit).
template<typename Units, typename Each>
static void farm_units_of(const uint32_t *two, const uint32_t *set, Units units_of, Each each) {
    bool any = true;
    for (uint32_t u = 0; any; ++u) {
        any = false;
        for (uint32_t w = 0; w < TT_DSV41_FARM_SET_WORDS; ++w) {
            for (uint32_t bits = set[w]; bits; bits &= bits - 1u) {
                const uint32_t e = 32u * w + uint32_t(__builtin_ctz(bits));
                if (units_of(e) <= u) {
                    continue;
                }
                any = true;
                each(farm_unit(u, e, 0u));
                if (farm_in(two, e)) {
                    each(farm_unit(u, e, 1u));
                }
            }
        }
    }
}

// Expert e's units in the guess's slot `slot`.
static uint32_t farm_guessed(uint32_t slot, uint32_t e) {
    return PHYS_RD32(dsv41_farm_guess(slot) + e / 8u * 4u) >> e % 8u * 4u & 0xFu;
}

// The guess's slot of the job's layer `at`: the layer's, or a kept guess's pass's by its step's kind.
static uint32_t farm_guess_slot(const TtDsv41FarmTileJob &job, FarmAt at) {
    return job.keep ? dsv41_farm_kept_guess(job.layers, dsv41_kind_of_step(at.step), at.layer) : at.layer;
}

// The layer's units an expert (TT_DSV41_FARM_COUNTS_ADDR, under `units_mask`) kept as the guess's slot `slot`.
static void farm_keep_guess(uint32_t slot, uint32_t units_mask) {
    const volatile uint8_t *of = (const volatile uint8_t *)TT_DSV41_FARM_COUNTS_ADDR;
    volatile uint32_t *guess = (volatile uint32_t *)dsv41_farm_guess(slot);
    for (uint32_t w = 0; w < TT_DSV41_FARM_GUESS_WORDS; ++w) {
        uint32_t word = 0;
        for (uint32_t k = 0; k < 8u; ++k) {
            const uint32_t units = of[8u * w + k] & units_mask;
            word |= (units < TT_DSV41_FARM_GUESS_UNITS ? units : TT_DSV41_FARM_GUESS_UNITS) << 4u * k;
        }
        guess[w] = word;
    }
}

// A layer's units read ahead: `count` of them, a tile each in the deal's order (their keys at
// TT_DSV41_FARM_HELD_ADDR), and this tile's.
struct FarmAhead {
    uint32_t count, mine;
};

static volatile uint16_t *farm_held() {
    return (volatile uint16_t *)TT_DSV41_FARM_HELD_ADDR;
}

// The layer slot the job's layer `at` reads its slices from.
static uint32_t farm_layer_slot(const TtDsv41FarmTileJob &job, FarmAt at) {
    return dsv41_pass_slot(job.slot[dsv41_kind_of_step(at.step)], at.layer, 1u);
}

// The slice of `unit` of layer slot `slot` as the tile passes it over `tokens` tokens, its strips `flight` in flight
// (0: the slice is in L1).
static Xslice farm_xslice(const TtDsv41FarmTileJob &job, uint32_t slot, uint32_t unit, uint32_t flight,
                          uint32_t tokens) {
    const uint32_t e = farm_unit_expert(unit), j = farm_unit_slice(unit);
    return {flight,
            (e + j) % TT_BH_DRAM_CHANNELS,
            job.endpoints,
            dsv41_farm_layer_dram(slot) + dsv41_farm_slot(e, j) * TT_DSV41_XSLICE_SLOT_BYTES,
            TT_DSV41_FARM_SLICE_ADDR,
            TT_DSV41_FARM_TOKENS_ADDR,
            TT_DSV41_FARM_GATE_ADDR,
            TT_DSV41_FARM_HIDDEN_ADDR,
            TT_DSV41_FARM_OUTPUT_ADDR,
            tokens,
            true};
}

// The guess of the layer `at` dealt (TT_DSV41_FARM_GUESS_ADDR): of its units in the deal's order the first `tiles`,
// a tile each, and this tile's slice read whole into L1. `two`: the experts with two slices on the chip.
static FarmAhead farm_read_ahead(const TtDsv41FarmTileJob &job, const uint32_t *two, FarmAt at) {
    const uint32_t slot = farm_guess_slot(job, at);
    uint32_t guessed[TT_DSV41_FARM_SET_WORDS];
    xslice_zero_words(guessed, TT_DSV41_FARM_SET_WORDS);
    for (uint32_t e = 0; e < TT_DSV41_EXPERTS; ++e) {
        guessed[e / 32u] |= uint32_t(farm_guessed(slot, e) != 0u) << e % 32u;
    }
    FarmAhead ahead{0u, FARM_NO_UNIT};
    farm_units_of(
        two, guessed, [&](uint32_t e) { return farm_guessed(slot, e); },
        [&](uint32_t unit) {
            if (ahead.count < job.tiles) {
                farm_held()[ahead.count++] = uint16_t(unit);
            }
        });
    if (job.tile >= ahead.count) {
        return ahead;
    }
    ahead.mine = farm_held()[job.tile];
    const Xslice x = farm_xslice(job, farm_layer_slot(job, at), ahead.mine, job.flight, 0u);
    xslice_reads_begin(x);
    for (uint32_t k = 0; k < TT_DSV41_XSLICE_STRIPS; ++k) {
        (void)xslice_take(x, k);
    }
    return ahead;
}

// The block rows `rows` the tile does not hold in the layer `nonce` (`have`, a bit a row; a row its chip summer's
// cast has landed is held), each whole from its chip summer into its slot here, again while its tail does not show
// the layer.
static void farm_read_rows(const TtDsv41FarmTileJob &job, uint32_t nonce, const uint8_t *rows, uint32_t count,
                           uint32_t &have) {
    const uint32_t local = noc_local_coord(NOC1_BASE);
    uint32_t missing = 0u;
    for (uint32_t t = 0; t < count; ++t) {
        missing |= 1u << rows[t];
        have |= uint32_t(poll_word(dsv41_farm_tail(rows[t]) + offsetof(TtDsv41XsliceTail, nonce)) == nonce) << rows[t];
    }
    for (missing &= ~have; missing; missing &= ~have) {
        for (uint32_t bits = missing; bits; bits &= bits - 1u) {
            const uint32_t r = uint32_t(__builtin_ctz(bits));
            noc_read(NOC1_BASE, local, job.summers[r / TT_DSV41_FARM_SUM_ROWS], dsv41_farm_row(r), dsv41_farm_row(r),
                     TT_DSV41_XSLICE_ROW_SLOT_BYTES, FARM_ROW_ID);
        }
        noc_wait_reads(NOC1_BASE, FARM_ROW_ID);
        for (uint32_t bits = missing; bits; bits &= bits - 1u) {
            const uint32_t r = uint32_t(__builtin_ctz(bits));
            have |= uint32_t(poll_word(dsv41_farm_tail(r) + offsetof(TtDsv41XsliceTail, nonce)) == nonce) << r;
        }
    }
}

// A farm tile's stamps of the layer `at`, and its progress line at the layer's start.
static volatile uint32_t *farm_layer_stamps(FarmAt at, uint32_t kind) {
    volatile uint32_t *progress = (volatile uint32_t *)TT_DSV41_FARM_PROGRESS_ADDR;
    progress[0] = at.layer;
    progress[1] = 0u;
    progress[2] = kind;
    progress[3] = at.step;
    return (volatile uint32_t *)(TT_DSV41_FARM_STAMPS_ADDR +
                                 at.layer % TT_DSV41_FARM_STAMPS * TT_DSV41_FARM_STAMP_WORDS * 4u);
}

static void farm_progress(uint32_t stage) {
    *(volatile uint32_t *)(TT_DSV41_FARM_PROGRESS_ADDR + 4u) = stage;
}

// Unit `unit` of the tile's chip (TtDsv41FarmTileJob) in the layer `at`, its slice in L1 already when `ahead`: its
// group's rows found, read (farm_read_rows) and re-laid under the slice's first reads, passed and each token's
// partial sent to its row's summer at its term, then the flags.
static void farm_tile_unit(const TtDsv41FarmTileJob &job, FarmAt at, uint32_t unit, bool ahead, FarmLayer &l) {
    const uint32_t nonce = farm_nonce(job, at);
    const uint32_t e = farm_unit_expert(unit), j = farm_unit_slice(unit);
    const uint32_t skip = farm_unit_group(unit) * job.unit_tokens;
    uint8_t found[TT_DSV41_XSLICE_TOKENS], rank_of[TT_DSV41_XSLICE_TOKENS];
    uint32_t seen = 0, tokens = 0;
    for (uint32_t r = 0; r < job.rows && tokens < job.unit_tokens; ++r) {
        const volatile TtDsv41XsliceTail &tail = farm_table(r);
        for (uint32_t k = 0; k < TT_DSV41_TOP_K; ++k) {
            if (tail.experts[k] != e) {
                continue;
            }
            if (seen++ >= skip) {
                found[tokens] = uint8_t(r);
                rank_of[tokens++] = uint8_t(k);
            }
            break;
        }
    }
    ++l.units;
    if (tokens == 0u) {
        return;
    }
    const uint32_t local = noc_local_coord(NOC1_BASE);
    uint32_t rows[TT_DSV41_XSLICE_TOKENS], scales[TT_EP32_TOKEN_BLOCK];
    xslice_zero_words(scales, TT_EP32_TOKEN_BLOCK);
    for (uint32_t t = 0; t < tokens; ++t) {
        rows[t] = dsv41_farm_row(found[t]);
        scales[t] = PHYS_RD32(dsv41_farm_table(found[t]) + offsetof(TtDsv41XsliceTail, scale));
    }
    const Xslice x = farm_xslice(job, farm_layer_slot(job, at), unit, ahead ? 0u : job.flight, tokens);
    const uint32_t begun = wall_clock();
    xslice_reads_begin(x);
    farm_read_rows(job, nonce, found, tokens, l.have);
    xslice_relay(rows, tokens, TT_DSV41_FARM_TOKENS_ADDR);
    const uint32_t laid = wall_clock();
    l.waited += dsv41_xslice(x, scales);
    const uint32_t passed = wall_clock();
    l.lay += laid - begun;
    l.pass += passed - laid;
    l.tokens += tokens;
    const auto summer = [&](uint32_t t) { return uint32_t(job.summers[found[t] / TT_DSV41_FARM_SUM_ROWS]); };
    const auto term = [&](uint32_t t) { return dsv41_farm_sum_term(found[t] % TT_DSV41_FARM_SUM_ROWS, rank_of[t], j); };
    for (uint32_t t = 0; t < tokens; ++t) {
        const uint32_t src = TT_DSV41_FARM_OUTPUT_ADDR + t * TT_DSV41_XSLICE_PARTIAL_BYTES;
        for (uint32_t done = 0; done < TT_DSV41_XSLICE_PARTIAL_BYTES; done += TT_NOC_PACKET_BYTES) {
            const uint32_t left = TT_DSV41_XSLICE_PARTIAL_BYTES - done;
            noc_write(NOC1_BASE, local, summer(t), dsv41_farm_sum_slot(term(t)) + done, src + done,
                      left < TT_NOC_PACKET_BYTES ? left : TT_NOC_PACKET_BYTES, XSLICE_SEND_ID, true);
        }
    }
    noc_wait_done(NOC1_BASE, XSLICE_SEND_ID);
    // The flag's line is staged in the token block's first words: the block is laid again before it is read.
    store_settled(TT_DSV41_FARM_TOKENS_ADDR, nonce);
    for (uint32_t t = 0; t < tokens; ++t) {
        noc_write(NOC1_BASE, local, summer(t), dsv41_farm_sum_flag(term(t)), TT_DSV41_FARM_TOKENS_ADDR, 16u,
                  XSLICE_SEND_ID, true);
    }
    noc_wait_done(NOC1_BASE, XSLICE_SEND_ID);
    l.send += wall_clock() - passed;
}

static void dsv41_farm_tile(const volatile TtDsv41FarmTileJob &posted) {
    constexpr uint32_t experts = TT_DSV41_EXPERTS;
    TtDsv41FarmTileJob job;
    copy_words(&job, &posted, sizeof(job));
    if (job.rows == 0u || job.rows > TT_DSV41_XSLICE_ROWS || job.tiles == 0u || job.tile >= job.tiles ||
        job.tiles > TT_DSV41_FARM_MAX_TILES || job.flight == 0u || job.farm_chip >= TT_DSV41_FARM_CHIPS ||
        !dsv41_farm_steps_run(job) || job.slot[0] >= TT_DSV41_TABLE_LAYERS || job.slot[1] >= TT_DSV41_TABLE_LAYERS ||
        job.unit_tokens == 0u || job.unit_tokens > TT_DSV41_XSLICE_TOKENS ||
        (job.by_size && job.unit_tokens != TT_DSV41_XSLICE_TOKENS) || !xslice_reads_run(job.flight) ||
        (job.keep && !dsv41_farm_keeps(job))) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    noc_clear_outstanding(NOC1_BASE, XSLICE_SEND_ID);
    noc_clear_outstanding(NOC1_BASE, FARM_ROW_ID);
    // The experts with two slices on the chip, and the units of an expert of 0 to TT_DSV41_XSLICE_ROWS rows.
    uint32_t two[TT_DSV41_FARM_SET_WORDS];
    xslice_zero_words(two, TT_DSV41_FARM_SET_WORDS);
    for (uint32_t e = 0; e < experts; ++e) {
        two[e / 32u] |= uint32_t(dsv41_farm_slices(job.farm_chip, e) == 2u) << e % 32u;
    }
    uint8_t units_of_rows[TT_DSV41_XSLICE_ROWS + 1u];
    for (uint32_t rows = 0; rows <= TT_DSV41_XSLICE_ROWS; ++rows) {
        units_of_rows[rows] = uint8_t((rows + job.unit_tokens - 1u) / job.unit_tokens);
    }
    // The layer's rows an expert as they are counted, then its units (by size: with its last unit's tokens).
    volatile uint8_t *of = (volatile uint8_t *)TT_DSV41_FARM_COUNTS_ADDR;
    const uint32_t units_mask = job.by_size ? 15u : 0xFFu;
    const auto units_of = [&](uint32_t e) { return of[e] & units_mask; };
    const auto touches = [&](uint32_t unit) { return farm_unit_group(unit) < units_of(farm_unit_expert(unit)); };
    const auto tokens_of = [&](uint32_t unit) {
        const uint32_t e = farm_unit_expert(unit);
        return farm_unit_group(unit) + 1u < units_of(e) ? job.unit_tokens : uint32_t(of[e]) >> 4;
    };
    FarmAhead ahead = farm_read_ahead(job, two, {0u, job.first});
    for (FarmAt at{0u, job.first}; at.step < job.steps; at = farm_after(job, at)) {
        const uint32_t nonce = farm_nonce(job, at);
        volatile uint32_t *stamp = farm_layer_stamps(at, 2u);
        uint32_t touched[TT_DSV41_FARM_SET_WORDS];
        xslice_zero_words(touched, TT_DSV41_FARM_SET_WORDS);
        xslice_zero_words((uint32_t *)TT_DSV41_FARM_COUNTS_ADDR, experts / 4u);
        for (uint32_t r = 0; r < job.rows; ++r) {
            const volatile TtDsv41XsliceTail &tail = farm_table(r);
            wait_for_word(tail.nonce, nonce);
            for (uint32_t k = 0; k < TT_DSV41_TOP_K; ++k) {
                const uint32_t e = tail.experts[k];
                if (e >= experts) {
                    ep32_fail(TT_EP32_ERROR_JOB);
                    return;
                }
                touched[e / 32u] |= 1u << e % 32u;
                of[e] = uint8_t(of[e] + 1u);
            }
        }
        // The chip's units of the layer; by size, also counted by their tokens.
        uint32_t units = 0, of_tokens[TT_DSV41_XSLICE_TOKENS + 1u];
        xslice_zero_words(of_tokens, TT_DSV41_XSLICE_TOKENS + 1u);
        for (uint32_t w = 0; w < TT_DSV41_FARM_SET_WORDS; ++w) {
            for (uint32_t bits = touched[w]; bits; bits &= bits - 1u) {
                const uint32_t e = 32u * w + uint32_t(__builtin_ctz(bits));
                const uint32_t rows = of[e] <= TT_DSV41_XSLICE_ROWS ? of[e] : TT_DSV41_XSLICE_ROWS;
                const uint32_t n = units_of_rows[rows], slices = 1u + uint32_t(farm_in(two, e));
                const uint32_t last = rows - (n - 1u) * job.unit_tokens;
                of[e] = uint8_t(job.by_size ? n | last << 4 : n);
                of_tokens[job.unit_tokens] += (n - 1u) * slices;
                of_tokens[last] += slices;
                units += n * slices;
            }
        }
        const uint32_t rows_in = wall_clock();
        stamp[0] = rows_in;
        farm_progress(1u);
        // The units read ahead that the rows touch, and those of them on the tiles before this one; by size, those of
        // them that go before this tile's (fewer tokens, then the tile's order), and the missed left in of_tokens.
        const bool hit = ahead.mine != FARM_NO_UNIT && touches(ahead.mine);
        const uint32_t mine = hit && job.by_size ? tokens_of(ahead.mine) : 0u;
        uint32_t hits = 0, hits_before = 0, smaller = 0;
        for (uint32_t i = 0; i < ahead.count; ++i) {
            const uint32_t unit = farm_held()[i];
            if (!touches(unit)) {
                continue;
            }
            ++hits;
            hits_before += i < job.tile;
            if (job.by_size) {
                const uint32_t tokens = tokens_of(unit);
                --of_tokens[tokens];
                smaller += tokens < mine || (tokens == mine && i < job.tile);
            }
        }
        const uint32_t after = job.by_size ? smaller : hits_before;
        const uint32_t turn = hit ? job.tiles - hits + after : job.tile - hits_before;
        // By size, the missed units' places in their order, the most tokens first: a size's next.
        for (uint32_t tokens = TT_DSV41_XSLICE_TOKENS, before = 0; tokens; --tokens) {
            const uint32_t n = of_tokens[tokens];
            of_tokens[tokens] = before;
            before += n;
        }
        FarmLayer l{0u, 0u, 0u, 0u, 0u, 0u, 0u};
        stamp[7] = wall_clock() - rows_in;
        if (hit) {
            farm_tile_unit(job, at, ahead.mine, true, l);
        }
        // The touched units no tile read ahead go in the deal's order to the tiles in turn: none to a tile whose turn
        // is past them.
        uint32_t held = 0, missed = 0;
        farm_units_of(
            two, touched, [&](uint32_t e) { return turn < units - hits ? units_of(e) : 0u; },
            [&](uint32_t unit) {
                while (held < ahead.count && farm_held()[held] < unit) {
                    ++held;
                }
                if (held < ahead.count && farm_held()[held] == unit) {
                    return;
                }
                const uint32_t place = job.by_size ? of_tokens[tokens_of(unit)]++ : missed++;
                if (place % job.tiles != turn) {
                    return;
                }
                farm_tile_unit(job, at, unit, false, l);
            });
        stamp[1] = wall_clock();
        stamp[2] = dsv41_farm_work(l.units, l.tokens, hit);
        stamp[3] = l.waited;
        stamp[4] = l.lay;
        stamp[5] = l.pass;
        stamp[6] = l.send;
        if (job.keep) {
            farm_keep_guess(farm_guess_slot(job, at), units_mask);
        }
        const FarmAt next = farm_after(job, at);
        if (next.step == job.steps) {
            break;
        }
        while (wall_clock() - rows_in < job.ahead_wait) {
        }
        ahead = farm_read_ahead(job, two, next);
    }
}
// A farm summer's producer, its transactions cleared of what an earlier image left.
static Dsv41Producer farm_producer() {
    noc_clear_outstanding(NOC1_BASE, FARM_WRITE_ID);
    noc_clear_outstanding(NOC1_BASE, FARM_CLAIM_ID);
    noc_clear_outstanding(NOC1_BASE, FARM_PUMP_ID);
    noc_clear_outstanding(NOC1_BASE, FARM_CREDIT_ID);
    noc_clear_outstanding(NOC1_BASE, FARM_CAST_ID);
    noc_reserve_ordered_unacked_writes(NOC1_BASE, FARM_BUF, noc_local_coord(NOC1_BASE));
    return dsv41_producer(TT_DSV41_FARM_LINES_ADDR, NOC1_BASE, FARM_CLAIM_ID, FARM_CREDIT_ID);
}

// `count` pieces of `kind` (TT_DSV41_FARM_PIECES at most), piece i to chip chip_of(i) on lane i % 2: its header by
// header(i, its 8 words) staged at the piece's stage, its payload `runs` runs of run_bytes from source(i, run).
// Claimed together, each pump's in piece order and none waiting on another's; sent before it returns.
template<typename Chip, typename Header, typename Source>
static void farm_send(const TtDsv41Pumps &pumps, Dsv41Producer &p, uint32_t kind, uint32_t count, uint32_t runs,
                      uint32_t run_bytes, Chip chip_of, Header header, Source source) {
    uint32_t pump[TT_DSV41_FARM_PIECES], claims[TT_EP32_PUMP_NEXT];
    for (uint32_t q = 0; q < TT_EP32_PUMP_NEXT; ++q) {
        claims[q] = 0u;
    }
    for (uint32_t i = 0; i < count; ++i) {
        pump[i] = pumps.next[i % 2u][chip_of(i)];
        if (pump[i] >= pumps.count) {
            ep32_fail(TT_EP32_ERROR_PIECE);
            return;
        }
        ++claims[pump[i]];
    }
    if (!dsv41_claim(pumps, p, claims)) {
        return;
    }
    for (uint32_t left = low_bits(count); left;) {
        uint32_t full = 0u;
        for (uint32_t bits = left; bits; bits &= bits - 1u) {
            const uint32_t i = uint32_t(__builtin_ctz(bits)), q = pump[i];
            if ((full >> q & 1u) || !dsv41_room(pumps, p, q)) {
                full |= 1u << q;
                continue;
            }
            const uint32_t stage = TT_DSV41_FARM_STAGES_ADDR + i * TT_DSV41_PIECE_STAGE_BYTES;
            header(i, (volatile uint32_t *)stage);
            dsv41_stage_tail(pumps, p, q, stage, kind, tt_pump_route(0u, 0u, TT_EP32_PUMP_GRID), 1u << chip_of(i));
            uint32_t src[TT_DSV41_COLUMN_PIECE_ROWS];
            for (uint32_t run = 0; run < runs; ++run) {
                src[run] = source(i, run);
            }
            dsv41_put_runs(
                pumps, p, q, src, runs, [=](uint32_t) { return run_bytes; }, stage, TT_DSV41_PIECE_STAGE_BYTES,
                FARM_BUF, FARM_PUMP_ID);
            left &= ~(1u << i);
        }
    }
    noc_wait_accepted(NOC1_BASE, FARM_BUF);
    while (!noc_writes_sent(NOC1_BASE, FARM_PUMP_ID)) {
    }
}

template<uint32_t row> static void farm_seconds_rows() {
    sfpu_combine7_body<row, 64u, row>();
    sfpu_combine7_body<row + 2u, 64u, row + 2u>();
}

// A chunk of 1,024 values of a row's second slices' partials, rank k's in Dst rows 64 (k + 1) on, weighted and added
// in rank order, then the first slices' sum in rows 0 on added, over it.
static void farm_seconds_chunk() {
    farm_seconds_rows<0u>();
    farm_seconds_rows<4u>();
    farm_seconds_rows<8u>();
    farm_seconds_rows<12u>();
    farm_seconds_rows<16u>();
    farm_seconds_rows<20u>();
    farm_seconds_rows<24u>();
    farm_seconds_rows<28u>();
    farm_seconds_rows<32u>();
    farm_seconds_rows<36u>();
    farm_seconds_rows<40u>();
    farm_seconds_rows<44u>();
    farm_seconds_rows<48u>();
    farm_seconds_rows<52u>();
    farm_seconds_rows<56u>();
    farm_seconds_rows<60u>();
}

// A sum's chunks: 1,024 values, 16 blocks of FP32 each.
constexpr uint32_t farm_chunk_blocks = 16u, farm_chunks = TT_DSV41_DIM / (farm_chunk_blocks * 64u);
static_assert(farm_chunk_blocks * 256u <= TT_DSV41_FARM_ZERO_BYTES);

// Chunk `c` of the FP32 row at `addr` into Dst rows `row` on, once the unpacker is free.
static void farm_unpack_chunk(uint32_t addr, uint32_t c, uint32_t row) {
    wait_tensix(WAIT_UNPACK0);
    set_base_cfg(L1Base::Unpack0, addr);
    unpack_f32_to_dst_blocks(c * farm_chunk_blocks, farm_chunk_blocks, row);
}

// The ranks of the summer's row `r` (TtDsv41FarmSumJob) whose expert has a second slice on the chip, a bit a rank,
// from the row's tail in the table.
static uint32_t farm_row_seconds(const TtDsv41FarmSumJob &job, uint32_t r) {
    const uint32_t tail = dsv41_farm_table(job.first_row + r), farm_chip = job.chip - TT_DSV41_BLOCK_CHIPS;
    uint32_t seconds = 0u;
    for (uint32_t k = 0; k < TT_DSV41_TOP_K; ++k) {
        const uint32_t e = *(const volatile uint16_t *)(tail + offsetof(TtDsv41XsliceTail, experts) + 2u * k);
        seconds |= uint32_t(dsv41_farm_slices(farm_chip, e) == 2u) << k;
    }
    return seconds;
}

// Whether every term of the summer's row `r` shows the layer `nonce` in its flag.
static bool farm_row_in(uint32_t r, uint32_t seconds, uint32_t nonce) {
    for (uint32_t k = 0; k < TT_DSV41_TOP_K; ++k) {
        for (uint32_t j = 0; j <= (seconds >> k & 1u); ++j) {
            if (poll_word(dsv41_farm_sum_flag(dsv41_farm_sum_term(r, k, j))) != nonce) {
                return false;
            }
        }
    }
    return true;
}

// The summer's row `r` of the chip (TtDsv41FarmSumJob), its terms in (farm_row_in), summed into its out row.
static void farm_sum_row(const TtDsv41FarmSumJob &job, uint32_t r, uint32_t seconds) {
    const uint32_t tail = dsv41_farm_table(job.first_row + r);
    uint32_t w[TT_DSV41_TOP_K];
    for (uint32_t k = 0; k < TT_DSV41_TOP_K; ++k) {
        w[k] = PHYS_RD32(tail + offsetof(TtDsv41XsliceTail, weights) + 4u * k);
    }
    sfpu_combine6_weights(w[0], w[1], w[2], w[3], w[4], w[5]);
    for (uint32_t c = 0; c < farm_chunks; ++c) {
        for (uint32_t k = 0; k < TT_DSV41_TOP_K; ++k) {
            farm_unpack_chunk(dsv41_farm_sum_slot(dsv41_farm_sum_term(r, k, 0u)), c, 64u * k);
        }
        TTI_STALLWAIT(STALL_SFPU, WAIT_UNPACK0);
        xslice_sum_chunk();
        if (seconds) {
            // The first slices' rows are read before the second slices' land over them.
            wait_tensix(WAIT_SFPU);
            for (uint32_t k = 0; k < TT_DSV41_TOP_K; ++k) {
                if (seconds >> k & 1u) {
                    farm_unpack_chunk(dsv41_farm_sum_slot(dsv41_farm_sum_term(r, k, 1u)), c, 64u * (k + 1u));
                } else {
                    farm_unpack_chunk(TT_DSV41_FARM_SUM_ZERO_ADDR, 0u, 64u * (k + 1u));
                }
            }
            TTI_STALLWAIT(STALL_SFPU, WAIT_UNPACK0);
            farm_seconds_chunk();
        }
        pack_dst_rows(0u, 64u,
                      TT_DSV41_FARM_SUM_OUT_ADDR + r * TT_DSV41_XSLICE_PARTIAL_BYTES + c * farm_chunk_blocks * 256u,
                      64u);
    }
}

// Puts back what the sums' packs and unpacks set.
static void farm_sums_end() {
    TTI_SETADCXX(1u, 63u, 0u);
    TTI_SETADC(1u, 0u, 2u, 0u);
    pack_source_y_stride(0u);
}

static void dsv41_farm_sum(const volatile TtDsv41FarmSumJob &posted) {
    TtDsv41FarmSumJob job;
    copy_words(&job, &posted, sizeof(job));
    const uint32_t rows = job.rows;
    if (rows == 0u || rows > TT_DSV41_FARM_SUM_ROWS || job.first_row + rows > TT_DSV41_XSLICE_ROWS ||
        job.term >= TT_DSV41_FARM_RING_CHIPS || !dsv41_farm_steps_run(job) || job.chip < TT_DSV41_BLOCK_CHIPS ||
        job.chip >= TT_EP32_CHIPS || job.table_rows > TT_DSV41_XSLICE_ROWS) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    Dsv41Producer p = farm_producer();
    const uint32_t local = noc_local_coord(NOC1_BASE);
    setup_f32_sfpu<DataFormat::FP32>();
    TTI_SFPENCC(0u, 0u, 0u, 10u);
    // Part i: the part i % TT_DSV41_FARM_PARTS of row i / TT_DSV41_FARM_PARTS.
    const auto part_at = [](uint32_t i) { return TT_DSV41_FARM_SUM_OUT_ADDR + i * TT_DSV41_FARM_PART_BYTES; };
    const auto ring_row = [&](uint32_t i) {
        return (job.first_row + i / TT_DSV41_FARM_PARTS) % TT_DSV41_FARM_RING_ROWS;
    };
    for (FarmAt at{0u, job.first}; at.step < job.steps; at = farm_after(job, at)) {
        const uint32_t nonce = farm_nonce(job, at);
        volatile uint32_t *stamp = farm_layer_stamps(at, 0u);
        // Its rows to the chip's tiles as they land, ahead of the layer's tails: a tile's unit then reads none.
        for (uint32_t r = 0; r < rows; ++r) {
            const uint32_t row = dsv41_farm_row(job.first_row + r);
            wait_for_word(*(const volatile uint32_t *)(row + TT_DSV41_ROW_BYTES + offsetof(TtDsv41XsliceTail, nonce)),
                          nonce);
            dsv41_cast({NOC1_BASE, NOC_WRITE_BUF, FARM_CAST_ID, local}, job.table_rect, job.table_tiles, row, row,
                       TT_DSV41_XSLICE_ROW_SLOT_BYTES);
        }
        for (uint32_t r = 0; r < job.table_rows; ++r) {
            wait_for_word(farm_table(r).nonce, nonce);
        }
        if (job.table_rows) {
            dsv41_cast({NOC1_BASE, NOC_WRITE_BUF, FARM_CAST_ID, local}, job.table_rect, job.table_tiles,
                       TT_DSV41_FARM_TABLE_ADDR, TT_DSV41_FARM_TABLE_ADDR, job.table_rows * 64u);
        }
        for (uint32_t r = 0; r < rows; ++r) {
            wait_for_word(farm_table(job.first_row + r).nonce, nonce);
        }
        stamp[0] = wall_clock();
        farm_progress(1u);
        // A row's parts to its ring summer: pieces through the pumps, or written with their flags on its own chip.
        const auto send_row = [&](uint32_t r) {
            const uint32_t first = r * TT_DSV41_FARM_PARTS;
            if (job.ring_chip != job.chip) {
                farm_send(
                    job.pumps, p, TT_DSV41_PIECE_FARM, TT_DSV41_FARM_PARTS, 1u, TT_DSV41_FARM_PART_BYTES,
                    [&](uint32_t) { return job.ring_chip; },
                    [&](uint32_t i, volatile uint32_t *h) {
                        h[0] = nonce;
                        h[1] = job.first_row + r;
                        h[2] = i;
                        h[3] = job.term;
                    },
                    [&](uint32_t i, uint32_t) { return part_at(first + i); });
                return;
            }
            for (uint32_t i = 0; i < TT_DSV41_FARM_PARTS; ++i) {
                noc_write(NOC1_BASE, local, job.ring_coord, dsv41_farm_ring_slot(ring_row(first), job.term, i),
                          part_at(first + i), TT_DSV41_FARM_PART_BYTES, FARM_WRITE_ID, true);
            }
            noc_wait_done(NOC1_BASE, FARM_WRITE_ID);
            store_settled(TT_DSV41_FARM_FLAG_STAGE_ADDR, nonce);
            for (uint32_t i = 0; i < TT_DSV41_FARM_PARTS; ++i) {
                noc_write(NOC1_BASE, local, job.ring_coord, dsv41_farm_ring_flag(ring_row(first), job.term, i),
                          TT_DSV41_FARM_FLAG_STAGE_ADDR, 16u, FARM_WRITE_ID, true);
            }
            noc_wait_done(NOC1_BASE, FARM_WRITE_ID);
        };
        // Each row once its terms are in, whichever is first: summed, then on its way while the other is summed.
        uint32_t seconds[TT_DSV41_FARM_SUM_ROWS];
        for (uint32_t r = 0; r < rows; ++r) {
            seconds[r] = farm_row_seconds(job, r);
        }
        for (uint32_t left = low_bits(rows); left;) {
            for (uint32_t bits = left; bits; bits &= bits - 1u) {
                const uint32_t r = uint32_t(__builtin_ctz(bits));
                if (!farm_row_in(r, seconds[r], nonce)) {
                    continue;
                }
                stamp[3] = wall_clock();
                farm_sum_row(job, r, seconds[r]);
                stamp[1] = wall_clock();
                farm_progress(2u);
                send_row(r);
                farm_progress(1u);
                left &= ~(1u << r);
            }
        }
        stamp[2] = wall_clock();
    }
    farm_sums_end();
}

// The ring summer's row `r` in the layer `nonce`: its 4 chips' partials added in position order (the sum's other two
// terms zeros under a weight of zero), rounded to BF16 into its out row.
static void farm_ring_row(uint32_t r) {
    constexpr uint32_t one = std::bit_cast<uint32_t>(1.0f);
    sfpu_combine6_weights(one, one, one, one, 0u, 0u);
    for (uint32_t c = 0; c < farm_chunks; ++c) {
        for (uint32_t t = 0; t < TT_DSV41_TOP_K; ++t) {
            if (t < TT_DSV41_FARM_RING_CHIPS) {
                farm_unpack_chunk(dsv41_farm_ring_slot(r, t, 0u), c, 64u * t);
            } else {
                farm_unpack_chunk(TT_DSV41_FARM_RING_ZERO_ADDR, 0u, 64u * t);
            }
        }
        TTI_STALLWAIT(STALL_SFPU, WAIT_UNPACK0);
        xslice_sum_chunk();
        pack_dst_rows(0u, 64u, TT_DSV41_FARM_RING_OUT_ADDR + r * TT_DSV41_FARM_ROW_BYTES + c * farm_chunk_blocks * 128u,
                      32u);
    }
}

// Whether every part of the ring summer's row `r` from its 4 chips shows the layer `nonce` in its flag.
static bool farm_ring_row_in(uint32_t r, uint32_t nonce) {
    for (uint32_t i = dsv41_farm_ring_part(r, 0u, 0u); i < dsv41_farm_ring_part(r + 1u, 0u, 0u); ++i) {
        if (poll_word(TT_DSV41_FARM_RING_FLAGS_ADDR + i * 16u) != nonce) {
            return false;
        }
    }
    return true;
}

static void dsv41_farm_ring(const volatile TtDsv41FarmRingJob &posted) {
    TtDsv41FarmRingJob job;
    copy_words(&job, &posted, sizeof(job));
    const uint32_t rows = job.rows;
    if (rows == 0u || rows > TT_DSV41_FARM_RING_ROWS || job.rank >= TT_DSV41_FARM_RINGS || !dsv41_farm_steps_run(job)) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    Dsv41Producer p = farm_producer();
    setup_f32_sfpu<DataFormat::BF16>();
    TTI_SFPENCC(0u, 0u, 0u, 10u);
    for (FarmAt at{0u, job.first}; at.step < job.steps; at = farm_after(job, at)) {
        const uint32_t nonce = farm_nonce(job, at);
        volatile uint32_t *stamp = farm_layer_stamps(at, 1u);
        // Each row once its 4 chips' parts are in, whichever is first, summed while the other's are on their way.
        for (uint32_t left = low_bits(rows); left;) {
            for (uint32_t bits = left; bits; bits &= bits - 1u) {
                const uint32_t r = uint32_t(__builtin_ctz(bits));
                if (!farm_ring_row_in(r, nonce)) {
                    continue;
                }
                stamp[0] = wall_clock();
                farm_progress(1u);
                farm_ring_row(r);
                left &= ~(1u << r);
            }
        }
        stamp[1] = wall_clock();
        farm_progress(2u);
        farm_send(
            job.pumps, p, TT_DSV41_PIECE_COLUMN, TT_DSV41_BLOCK_CHIPS, rows, TT_DSV41_SLICE_BYTES,
            [&](uint32_t place) { return uint32_t(job.block_chips[place]); },
            [&](uint32_t, volatile uint32_t *stage) {
                volatile TtDsv41ColumnHeader &h = *(volatile TtDsv41ColumnHeader *)stage;
                h.nonce = nonce;
                h.count = rows;
                for (uint32_t r = 0; r < rows; ++r) {
                    h.rows[r] = uint16_t((job.first_row + r) | job.rank << TT_DSV41_COLUMN_ROW_BITS);
                    h.weights[r] = std::bit_cast<uint32_t>(1.0f);
                }
            },
            [&](uint32_t place, uint32_t r) {
                return TT_DSV41_FARM_RING_OUT_ADDR + r * TT_DSV41_FARM_ROW_BYTES + place * TT_DSV41_SLICE_BYTES;
            });
        stamp[2] = wall_clock();
    }
    farm_sums_end();
}
#endif
// The tile self-test (TtDsv41TileTestJob): the body on the issuing core's thread under Dst window `window`'s offset,
// each chunk recorded, then replayed.
static void tile_test_body(const volatile TtDsv41TileTestJob &job, uint32_t window) {
    const volatile uint32_t *body = (const volatile uint32_t *)job.body_addr;
    const uint32_t words = job.chunks * TT_DSV41_TILE_TEST_CHUNK;
    tensix_instruction(TT_OP_SETC16(1u, window * TT_DSV41_TILE_TEST_SET_ROWS)); // DEST_TARGET_REG_CFG_MATH_Offset
    for (uint32_t first = 0; first < words; first += TT_DSV41_TILE_TEST_CHUNK) {
        TTI_REPLAY(0u, TT_DSV41_TILE_TEST_CHUNK, 0u, 1u);
        for (uint32_t i = 0; i < TT_DSV41_TILE_TEST_CHUNK; ++i) {
            PHYS_WR32(TENSIX_INST_BASE, body[first + i]);
        }
        TTI_REPLAY(0u, TT_DSV41_TILE_TEST_CHUNK, 0u, 0u);
    }
    TTI_SETC16(1u, 0u);
}

// Dst half `half`'s rows, each loaded and stored to the other half, on the issuing core's thread: the direction's
// chunk recorded, then replayed along the half.
static void tile_test_copy(const volatile TtDsv41TileTestJob &job, uint32_t half) {
    const volatile uint32_t *chunk = (const volatile uint32_t *)job.copy_addr + half * TT_DSV41_TILE_TEST_CHUNK;
    TTI_REPLAY(0u, TT_DSV41_TILE_TEST_CHUNK, 0u, 1u);
    for (uint32_t i = 0; i < TT_DSV41_TILE_TEST_CHUNK; ++i) {
        PHYS_WR32(TENSIX_INST_BASE, chunk[i]);
    }
    for (uint32_t row = 0; row < TT_DSV41_TILE_TEST_HALF_ROWS; row += TT_DSV41_TILE_TEST_COPY_ROWS) {
        tensix_instruction(TT_OP_SETC16(1u, row)); // DEST_TARGET_REG_CFG_MATH_Offset
        TTI_REPLAY(0u, TT_DSV41_TILE_TEST_CHUNK, 0u, 0u);
    }
    TTI_SETC16(1u, 0u);
}

// What BRISC pushes a TRISC: a Dst window for the body, or this and a half for the copy.
constexpr uint32_t tile_test_copy_flag = 1u << 8;

#if defined(TT_FW_PREFILL)
// The float case's word to a TRISC: this, the core, the set's kind and its row pair.
constexpr uint32_t tile_test_float_flag = 1u << 9;
constexpr uint32_t tile_test_float_word(uint32_t core, uint32_t tiny, uint32_t pair) {
    return tile_test_float_flag | core << 5 | tiny << 4 | pair;
}

// Word `w` of the set at `places` ([place][TT_DSV41_TILE_TEST_FLOAT_WORDS]) summed over the places in place order, as
// a summer's mix sums its partials; with `squares` the absolute values, as a sum of squares is.
static float tile_test_place_sum(const volatile uint32_t *places, uint32_t w, bool squares) {
    const uint32_t mask = squares ? 0x7FFFFFFFu : ~0u;
    float sum = std::bit_cast<float>(places[w] & mask);
    for (uint32_t place = 1; place < TT_DSV41_BLOCK_CHIPS; ++place) {
        sum += std::bit_cast<float>(places[place * TT_DSV41_TILE_TEST_FLOAT_WORDS + w] & mask);
    }
    return sum;
}

// A core's part of a float set: its own scalar sums and inverse RMSs into its hashes of the set's kind, then the
// SFPU's sums of the places in Dst on its thread.
static void tile_test_float_part(const volatile TtDsv41TileTestJob &job, uint32_t core, uint32_t tiny, uint32_t pair) {
    const volatile uint32_t *places = (const volatile uint32_t *)job.pattern_addr;
    volatile TtDsv41TileTestFloat &out = ((volatile TtDsv41TileTestFloat *)job.result_addr)[core];
    uint32_t sums = out.sums[tiny], scales = out.scales[tiny];
    for (uint32_t w = 0; w < TT_DSV41_TILE_TEST_FLOAT_WORDS; ++w) {
        sums = dsv41_tile_test_float_hash(sums, std::bit_cast<uint32_t>(tile_test_place_sum(places, w, false)));
        const float scale = dsv41_inverse_rms(tile_test_place_sum(places, w, true), TT_DSV41_HC_VALUES);
        scales = dsv41_tile_test_float_hash(scales, std::bit_cast<uint32_t>(scale));
    }
    out.sums[tiny] = sums;
    out.scales[tiny] = scales;
    hc_place_sums_math(pair, 1u);
}

// A core's share of the float case: each set made, its places unpacked as a piece's are, the core's part, and the
// SFPU's sums as packed against BRISC's scalar ones.
static void tile_test_float_core(const volatile TtDsv41TileTestJob &job, uint32_t core) {
    volatile uint32_t *places = (volatile uint32_t *)job.pattern_addr;
    const volatile uint32_t *stage = (const volatile uint32_t *)job.stage_addr;
    volatile TtDsv41TileTestFloat &out = ((volatile TtDsv41TileTestFloat *)job.result_addr)[core];
    for (uint32_t i = 0; i < sizeof(TtDsv41TileTestFloat) / 4u; ++i) {
        ((volatile uint32_t *)&out)[i] = 0u;
    }
    const uint32_t sets = job.float_sets;
    uint32_t differ[2] = {}, x = job.seed;
    for (uint32_t set = 0; set < sets; ++set) {
        const uint32_t tiny = dsv41_tile_test_float_tiny(set), pair = dsv41_tile_test_float_pair(set);
        for (uint32_t i = 0; i < TT_DSV41_BLOCK_CHIPS * TT_DSV41_TILE_TEST_FLOAT_WORDS; ++i) {
            places[i] = dsv41_tile_test_float_term(x, tiny);
        }
        FENCE();
        for (uint32_t place = 0; place < TT_DSV41_BLOCK_CHIPS; ++place) {
            set_base_cfg(L1Base::Unpack0, job.pattern_addr + place * TT_DSV41_TILE_TEST_FLOAT_WORDS * 4u);
            unpack_f32_to_dst_blocks(0u, 1u, place * hc_place_dst_rows + 4u * pair);
            wait_tensix(WAIT_UNPACK0);
        }
        if (core) {
            PHYS_WR32(PC_BUF(core), tile_test_float_word(core, tiny, pair));
            pcbuf_wait_idle(core);
        } else {
            tile_test_float_part(job, 0u, tiny, pair);
        }
        pack_dst_rows(4u * pair, 4u, job.stage_addr, 64u);
        FENCE();
        for (uint32_t w = 0; w < TT_DSV41_TILE_TEST_FLOAT_WORDS; ++w) {
            const uint32_t got = stage[w], want = std::bit_cast<uint32_t>(tile_test_place_sum(places, w, false));
            if (got == want) {
                continue;
            }
            if (differ[0] + differ[1] == 0u) {
                out.set = set;
                out.word = w;
                out.got = got;
                out.want = want;
            }
            ++differ[tiny];
        }
    }
    out.differ[0] = differ[0];
    out.differ[1] = differ[1];
}
#endif

// A TRISC's part: the job's address, then the body or the copy for each word BRISC pushes.
extern "C" void dsv41_tile_test_main() {
    trisc_thread_init();
    TTI_SFPENCC(0u, 0u, 0u, 10u);
    const volatile TtDsv41TileTestJob &job = *(const volatile TtDsv41TileTestJob *)pcbuf_pop();
    for (;;) {
        const uint32_t what = pcbuf_pop();
#if defined(TT_FW_PREFILL)
        if (what & tile_test_float_flag) {
            tile_test_float_part(job, what >> 5 & 3u, what >> 4 & 1u, what & 15u);
            continue;
        }
#endif
        if (what & tile_test_copy_flag) {
            tile_test_copy(job, what & 1u);
        } else {
            tile_test_body(job, what);
        }
    }
}

TT_TRISC_ENTRY(dsv41_tile_test_start, dsv41_tile_test_main);

// A core's share: every set of every pass, each output's lanes summed against the host's sum.
static void tile_test_core(const volatile TtDsv41TileTestJob &job, uint32_t core) {
    const volatile uint32_t *stage = (const volatile uint32_t *)job.stage_addr;
    const volatile uint32_t *expected = (const volatile uint32_t *)job.expected_addr;
    volatile TtDsv41TileTestResult &out = ((volatile TtDsv41TileTestResult *)job.result_addr)[core];
    const uint32_t passes = job.passes, sets = job.sets, outputs = job.outputs;
    uint32_t differ = 0;
    for (uint32_t k = 0; k < passes * sets; ++k) {
        const uint32_t set = k % sets, window = set % TT_DSV41_TILE_TEST_WINDOWS;
        const uint32_t row = window * TT_DSV41_TILE_TEST_SET_ROWS;
        set_base_cfg(L1Base::Unpack0, job.input_addr + set * TT_DSV41_TILE_TEST_INPUT_BYTES);
        unpack_f32_to_dst_blocks(0u, TT_DSV41_TILE_TEST_INPUT_BYTES / 256u, row + TT_DSV41_TILE_TEST_INPUT_ROW);
        wait_tensix(WAIT_UNPACK0);
        if (core) {
            PHYS_WR32(PC_BUF(core), window);
            pcbuf_wait_idle(core);
        } else {
            tile_test_body(job, window);
        }
        pack_dst_rows(row, (outputs + 1u) / 2u * 4u, job.stage_addr, 64u);
        FENCE();
        for (uint32_t o = 0; o < outputs; ++o) {
            const volatile uint32_t *lanes = stage + o / 2u * 64u + o % 2u;
            uint32_t sum = 0;
            for (uint32_t lane = 0; lane < 32u; ++lane) {
                sum += lanes[2u * lane];
            }
            if (sum == expected[set * outputs + o]) {
                continue;
            }
            if (differ++) {
                continue;
            }
            out.pass = k / sets;
            out.set = set;
            out.output = o;
            for (uint32_t lane = 0; lane < 32u; ++lane) {
                out.lanes[lane] = lanes[2u * lane];
            }
        }
    }
    out.outputs = differ;
}

// The pattern at `pattern` complemented, or made anew: random words from `x` on with a normal value's exponent (1 to
// 254), as their complements then have too.
static void tile_test_pattern(volatile uint32_t *pattern, bool complement, uint32_t &x) {
    for (uint32_t i = 0; i < TT_DSV41_TILE_TEST_HALF_BYTES / 4u; ++i) {
        if (complement) {
            pattern[i] = ~pattern[i];
            continue;
        }
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        pattern[i] = ((x >> 23) + 1u) & 0xFEu ? x : x ^ 0x40000000u;
    }
    FENCE();
}

// A core's share of the Dst pass. A step unpacks the pattern to a half, copies it to the other half and back, and
// compares each copy as packed: the first copy loads what the unpacker wrote, the second what the SFPU stored a few
// hundred cycles before. A pattern takes TT_DSV41_TILE_TEST_STEPS steps, on each half the pattern, its complement and
// the pattern again, so the stores flip every bit of the other half each way before it is loaded. The count takes a
// word the first copy got wrong again in the second; the first word reported is a load's own.
static void tile_test_dst(const volatile TtDsv41TileTestJob &job, uint32_t core) {
    volatile uint32_t *pattern = (volatile uint32_t *)job.pattern_addr;
    const volatile uint32_t *stage = (const volatile uint32_t *)job.stage_addr;
    volatile TtDsv41TileTestResult &out = ((volatile TtDsv41TileTestResult *)job.result_addr)[core];
    static_assert(TT_DSV41_TILE_TEST_STEPS == 6u,
                  "tile_test_dst takes three steps a half of Dst: its step / 3u and step != 3u");
    const uint32_t steps = job.patterns * TT_DSV41_TILE_TEST_STEPS;
    uint32_t differ = 0, x = job.seed + core;
    for (uint32_t k = 0; k < 2u * steps; ++k) {
        const uint32_t step = k / 2u % TT_DSV41_TILE_TEST_STEPS, half = step / 3u ^ k % 2u;
        const uint32_t from = half * TT_DSV41_TILE_TEST_HALF_ROWS;
        if (k % 2u == 0u) {
            if (step != 3u) {
                tile_test_pattern(pattern, step != 0u, x);
            }
            set_base_cfg(L1Base::Unpack0, job.pattern_addr);
            unpack_f32_to_dst_blocks(0u, TT_DSV41_TILE_TEST_HALF_BYTES / 256u, from);
            wait_tensix(WAIT_UNPACK0);
        }
        if (core) {
            PHYS_WR32(PC_BUF(core), tile_test_copy_flag | half);
            pcbuf_wait_idle(core);
        } else {
            tile_test_copy(job, half);
        }
        pack_dst_rows(TT_DSV41_TILE_TEST_HALF_ROWS - from, TT_DSV41_TILE_TEST_HALF_ROWS, job.stage_addr, 64u);
        FENCE();
        for (uint32_t i = 0; i < TT_DSV41_TILE_TEST_HALF_BYTES / 4u; ++i) {
            const uint32_t got = stage[i], want = pattern[i];
            if (got == want) {
                continue;
            }
            if (differ++) {
                continue;
            }
            out.dst_step = k / 2u;
            out.dst_stored = k % 2u;
            out.dst_row = from + i / 16u;
            out.dst_column = i % 16u;
            out.dst_got = got;
            out.dst_want = want;
        }
    }
    out.dst_words = differ;
}

// Whether a transaction's count of writes not yet out (noc_writes_sent) holds a write from the instruction that
// commands it, as the NoC counters page says (tt-isa-documentation BlackholeA0/NoC/Counters.md, "Write requests"), and
// so needs no wait for the write's initiator before it is read. A trial commands a write of two packets on NoC 0's
// write initiator, whose split holds the NIU, then one of 16 B on the atomic initiator, and reads that one's count
// and then its initiator until the initiator is free: the trials that waited there, and those of them whose count
// showed nothing in any read taken while they waited.
#define TILE_TEST_NOC_TRIALS 16u
static void tile_test_noc(const volatile TtDsv41TileTestJob &job) {
    constexpr uint32_t split_id = 1u, id = 2u;
    static_assert(TT_DSV41_TILE_TEST_HALF_BYTES > TT_NOC_PACKET_BYTES &&
                  TT_DSV41_TILE_TEST_HALF_BYTES <= TT_NOC_MAX_BULK_BYTES);
    volatile TtDsv41TileTestResult &out = *(volatile TtDsv41TileTestResult *)job.result_addr;
    const uint32_t local = noc_local_coord(NOC0_BASE);
    uint32_t pending = 0, uncounted = 0;
    noc_clear_outstanding(NOC0_BASE, split_id);
    noc_clear_outstanding(NOC0_BASE, id);
    noc_reserve_writes(NOC0_BASE, NOC_ATOMIC_BUF, local, local, true);
    for (uint32_t t = 0; t < TILE_TEST_NOC_TRIALS; ++t) {
        noc_write(NOC0_BASE, local, local, job.stage_addr, job.pattern_addr, TT_DSV41_TILE_TEST_HALF_BYTES, split_id,
                  true);
        noc_write_reserved(NOC0_BASE, NOC_ATOMIC_BUF, job.stage_addr, job.pattern_addr, 16u, id);
        bool waited = false, shown = false;
        for (;;) {
            const bool sent = noc_writes_sent(NOC0_BASE, id);
            if (noc_accepted(NOC0_BASE, NOC_ATOMIC_BUF)) {
                break;
            }
            waited = true;
            shown = shown || !sent;
        }
        pending += waited ? 1u : 0u;
        uncounted += waited && !shown ? 1u : 0u;
        noc_wait_done(NOC0_BASE, split_id);
        noc_wait_done(NOC0_BASE, id);
    }
    out.noc_pending = pending;
    out.noc_uncounted = uncounted;
}

#if defined(TT_FW_PREFILL)
static void tile_test_bf16s(volatile uint16_t *out, uint32_t n, uint32_t &x) {
    for (uint32_t i = 0; i < n; ++i) {
        out[i] = dsv41_tile_test_dots_bf16(x);
    }
}

// The dots case's operands (TtDsv41TileTestJob) from the job's seed.
static void tile_test_dots_operands(const volatile TtDsv41TileTestJob &job) {
    volatile uint32_t *slots = (volatile uint32_t *)job.input_addr;
    volatile uint16_t *planes = (volatile uint16_t *)job.copy_addr;
    uint32_t x = job.seed;
    for (uint32_t i = 0; i < TT_DSV41_HC_SLOTS * TT_DSV41_HC_SLOT_BYTES / 4u; ++i) {
        slots[i] = dsv41_tile_test_float_term(x, false);
    }
    tile_test_bf16s((volatile uint16_t *)job.body_addr, job.sets * TT_DSV41_HC_K, x);
    tile_test_bf16s((volatile uint16_t *)job.expected_addr, TT_DSV41_HC_BANK_ROWS * TT_DSV41_HC_K, x);
    for (uint32_t i = 0; i < TT_DSV41_HC_K_BLOCKS * TT_DSV41_HC_PLANES * TT_DSV41_HC_BLOCK_DATUMS; ++i) {
        planes[i] = dsv41_tile_test_dots_plane(x, i / TT_DSV41_HC_BLOCK_DATUMS % TT_DSV41_HC_PLANES);
    }
    FENCE();
}

// The bank's dots on the FPU, TRISC1 issuing the MVMULs (hc_dots).
static void tile_test_dots_fpu(const volatile TtDsv41TileTestJob &job, volatile TtDsv41TileTestDots &out) {
    constexpr uint32_t words = TT_DSV41_HC_BANK_ROWS / 8u * TT_DSV41_HC_FACE_ROWS * 16u;
    const volatile uint32_t *dst = (const volatile uint32_t *)job.stage_addr;
    const uint32_t passes = job.passes;
    hc_dots_setup<TT_DSV41_HC_PLANES>(job.copy_addr);
    trisc_start(1u, dsv41_math_start);
    const uint32_t begin = wall_clock();
    for (uint32_t pass = 0; pass < passes; ++pass) {
        hc_dots<TT_DSV41_HC_PLANES>(job.expected_addr, TT_DSV41_HC_BANK_ROWS);
        pack_dst_rows(0u, words / 16u, job.stage_addr, 64u);
    }
    FENCE();
    out.fpu_cycles = wall_clock() - begin;
    trisc_stop(1u);
    hc_dots_end();
    uint32_t hash = 0;
    for (uint32_t i = 0; i < words; ++i) {
        hash = dsv41_hc_dots_word_valid(i) ? dsv41_tile_test_float_hash(hash, dst[i]) : hash;
    }
    out.fpu = hash;
}

// The batch's partials on the SFPU, TRISC1 in dsv41_hc_dot_math_main (hc_dot_batch).
static void tile_test_dots_sums(const volatile TtDsv41TileTestJob &job, volatile TtDsv41TileTestDots &out) {
    const volatile uint32_t *partials = (const volatile uint32_t *)(job.pattern_addr + TT_DSV41_HC_DOT_SCRATCH_BYTES);
    const uint32_t rows = job.sets, passes = job.passes;
    trisc_start(1u, dsv41_hc_dot_math_start);
    const uint32_t begin = wall_clock();
    for (uint32_t pass = 0; pass < passes; ++pass) {
        hc_dot_batch(job.input_addr, job.body_addr, TT_DSV41_HC_K * 2u, rows, job.pattern_addr,
                     (volatile float *)partials);
    }
    out.sums_cycles = wall_clock() - begin;
    trisc_stop(1u);
    uint32_t hash = 0;
    for (uint32_t i = 0; i < rows * TT_DSV41_MHC_MIX_IN; ++i) {
        hash = dsv41_tile_test_float_hash(
            hash, partials[i / TT_DSV41_MHC_MIX_IN * TT_DSV41_HC_PARTIAL_WORDS + i % TT_DSV41_MHC_MIX_IN]);
    }
    out.sums = hash;
}

// The dots case (TT_DSV41_TILE_TEST_DOTS), BRISC and TRISC1 as a dot tile runs each form.
static void tile_test_dots(const volatile TtDsv41TileTestJob &job) {
    if (job.sets == 0u || job.sets > TT_DSV41_HC_DOT_BATCH_ROWS || job.passes == 0u) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    volatile TtDsv41TileTestDots &out = *(volatile TtDsv41TileTestDots *)job.result_addr;
    tile_test_dots_operands(job);
    tile_test_dots_fpu(job, out);
    tile_test_dots_sums(job, out);
}

static void tile_test_float(const volatile TtDsv41TileTestJob &job) {
    setup_f32_sfpu<DataFormat::FP32>();
    TTI_SFPENCC(0u, 0u, 0u, 10u);
    tile_test_float_core(job, 0u);
    for (uint32_t core = 1; core < TT_DSV41_TILE_TEST_CORES; ++core) {
        trisc_start(core, dsv41_tile_test_start);
        PHYS_WR32(PC_BUF(core), (uint32_t)&job);
        tile_test_float_core(job, core);
        trisc_stop(core);
    }
}
#endif

static void dsv41_tile_test(const volatile TtDsv41TileTestJob &job) {
#if defined(TT_FW_PREFILL)
    if (job.float_sets == TT_DSV41_TILE_TEST_DOTS) {
        tile_test_dots(job);
        return;
    }
    if (job.float_sets) {
        tile_test_float(job);
        return;
    }
#endif
    if (job.passes == 0u || job.sets == 0u || job.outputs == 0u || job.outputs > TT_DSV41_TILE_TEST_MAX_OUTPUTS ||
        job.chunks == 0u || job.chunks > TT_DSV41_TILE_TEST_MAX_CHUNKS || job.patterns == 0u) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    setup_f32_sfpu<DataFormat::FP32>();
    TTI_SFPENCC(0u, 0u, 0u, 10u);
    tile_test_core(job, 0u);
    tile_test_dst(job, 0u);
    tile_test_noc(job);
    for (uint32_t core = 1; core < TT_DSV41_TILE_TEST_CORES; ++core) {
        trisc_start(core, dsv41_tile_test_start);
        PHYS_WR32(PC_BUF(core), (uint32_t)&job);
        tile_test_core(job, core);
        tile_test_dst(job, core);
        trisc_stop(core);
    }
}

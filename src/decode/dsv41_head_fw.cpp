// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// DeepSeek V4.1 Flash's head on a member: included by dsv41_fw.cpp.

// The head's matmul (TtDsv41LogitsJob) goes a load at a time through the ring of Dst's halves (attn_slots, attn_empty):
// BRISC unpacks a load's K chunks, TRISC1 multiplies them into a cleared half (logits_math) and TRISC2 adds the half
// to the logits in L1 under the next load's MVMULs.

// A pass of that matmul: the math server's work, its parts of the K, a part's K chunks (its x two sections a half of
// half of them each) and whether its first part's sums are added to the logits or stored over them. The head's own,
// and a draft step's Markov part (dsv41.h, dsv41_markov_flag).
struct LogitsPass {
    uint32_t work, parts, chunks;
    bool adds;
};
constexpr LogitsPass logits_head{DSV41_MATH_LOGITS, TT_DSV41_LOGITS_PARTS, TT_DSV41_LOGITS_PART_CHUNKS, false},
    logits_markov{DSV41_MATH_MARKOV, 1u, TT_DSV41_MARKOV_CHUNKS, true};
static_assert(TT_DSV41_MARKOV_CHUNKS == dsv41_dram_markov_chunks &&
              TT_DSV41_MARKOV_EMBED_ROW_BYTES == dsv41_dram_markov_embed_row_bytes);

// TRISC1's AddrMods: a tile's MVMULs step SrcB's 8-row groups and Dst together (1), its last on to the next tile (2);
// a phase's last goes back to the load's first rows for the next fidelity phase (3), a K chunk's last for the first
// (5).
static void logits_addrmods() {
    TTI_SETC16(13u, 0x0800u);
    TTI_SETC16(29u, 0x0008u);
    TTI_SETC16(14u, 0x8010u);
    TTI_SETC16(30u, 0x0008u);
    TTI_SETC16(15u, 0x8080u);
    TTI_SETC16(31u, 0x2400u);
    TTI_SETC16(17u, 0x8080u);
    TTI_SETC16(33u, 0x8400u);
}

// A tile's MVMULs but its last are replayed: recorded a load, at the end of the replay buffer.
constexpr uint32_t logits_replay = 32u - (2u * TT_DSV41_LOGITS_LOAD_BLOCKS - 1u);
static_assert(mhc_dots_replay <= logits_replay);

// A K chunk's MVMULs of a bank of `tiles` tiles: two fidelity phases, each tile's groups (`replay`, then its last).
template<uint32_t tiles, uint32_t i = 0u>
[[gnu::always_inline]] static inline void logits_chunk_mvmuls(uint32_t replay) {
    PHYS_WR32(TENSIX_INST_BASE, replay);
    if constexpr (i % tiles + 1u < tiles) {
        TTI_MVMUL(0u, 0u, 2u, 0u);
    } else if constexpr (i < tiles) {
        TTI_MVMUL(0u, 0u, 3u, 0u);
    } else {
        TTI_MVMUL(3u, 0u, 5u, 0u);
    }
    if constexpr (i + 1u < 2u * tiles) {
        logits_chunk_mvmuls<tiles, i + 1u>(replay);
    }
}

template<uint32_t tiles, uint32_t chunks> static void logits_part_mvmuls(uint32_t replay) {
    for (uint32_t c = 0; c < chunks; ++c) {
        logits_chunk_mvmuls<tiles>(replay);
    }
}

// TRISC1's part of a load: once a half is free, a part's `chunks` K chunks of a bank of `tiles` tiles on `groups`
// groups of 8 rows into Dst half `half` from zero, rows [tile][row]; the slot counted once the matrix unit is done, the
// AddrMods back as math_thread_init and ep32_addrmods leave them.
template<uint32_t chunks> static void logits_part_math(uint32_t tiles, uint32_t groups, uint32_t half) {
    static_assert(TT_DSV41_LOGITS_BANK_TILES == 4u);
    logits_addrmods();
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    TTI_SEMWAIT(STALL_MATH | STALL_SYNC, attn_empty, SEM_WHILE_ZERO);
    TTI_SEMGET(attn_empty);
    tensix_instruction(TT_OP_SETC16(1u, half * TT_DSV41_LOGITS_HALF_ROWS)); // DEST_TARGET_REG_CFG_MATH_Offset
    for (uint32_t face = 0; face < tiles * groups / 2u; ++face) {
        tensix_instruction(TT_OP_ZEROACC(1u, 1u, 0u, 0u, face)); // 16 FP32 rows of the half
    }
    // Through the instruction port: fused .ttinsn pushes into a REPLAY load are undefined.
    PHYS_WR32(TENSIX_INST_BASE, TT_OP_REPLAY(logits_replay, groups - 1u, 0u, 1u));
    for (uint32_t g = 1; g < groups; ++g) {
        PHYS_WR32(TENSIX_INST_BASE, TT_OP_MVMUL(0u, 0u, 1u, 0u));
    }
    const uint32_t replay = TT_OP_REPLAY(logits_replay, groups - 1u, 0u, 0u);
    if (tiles == 3u) {
        logits_part_mvmuls<3u, chunks>(replay);
    } else {
        logits_part_mvmuls<4u, chunks>(replay);
    }
    TTI_STALLWAIT(STALL_SYNC, WAIT_FPU);
    TTI_SEMPOST(attn_slots);
    TTI_SETC16(1u, 0u);
    math_thread_init();
    ep32_addrmods();
}

static void logits_math(uint32_t tiles, uint32_t groups, uint32_t half) {
    logits_part_math<logits_head.chunks>(tiles, groups, half);
}

static void markov_math(uint32_t tiles, uint32_t groups, uint32_t half) {
    logits_part_math<logits_markov.chunks>(tiles, groups, half);
}

// Each load of a pass of `parts` parts in order, load(part, bank, half, first block of the half, blocks, slot): a
// part's banks in turn, each on the rows' halves, TT_DSV41_LOGITS_LOAD_BLOCKS blocks at a time.
template<uint32_t parts, class Load> static void logits_loads(uint32_t rows, uint32_t banks, Load load) {
    const uint32_t halves = dsv41_shared_halves(rows), blocks = dsv41_shared_half_rows(rows) / TT_MVMUL_TILE_DIM;
    uint32_t slot = 0;
    for (uint32_t i = 0; i < parts * banks * halves; ++i) {
        for (uint32_t first = 0; first < blocks; first += TT_DSV41_LOGITS_LOAD_BLOCKS) {
            const uint32_t left = blocks - first;
            load(i / (banks * halves), i / halves % banks, i % halves, first,
                 left < TT_DSV41_LOGITS_LOAD_BLOCKS ? left : TT_DSV41_LOGITS_LOAD_BLOCKS, slot++);
        }
    }
}

// A pass's unpackers' and matrix unit's words. BRISC writes them by MMIO for other threads' work too (TRISC1's
// MVMULs, TRISC2's packs), which is safe only because each such thread is in reset or parked on its PCBuf and the
// phase before is drained: a part is never started under the tail of the phase before.
template<LogitsPass pass> static void logits_setup(uint32_t format, uint32_t bank_tiles, uint32_t rows) {
    math_pack_config(DataFormat(format), DataFormat::BFP8, DataFormat::FP32, true);
    unpack0_config(DataFormat(format), 16u, 16u, bank_tiles, true, false);
    cfg(66, pass.chunks); // unpack0: W dimension, a part's banks
    unpack0_destination(16u);
    unpack1_descriptor(DataFormat::BFP8, TT_MVMUL_TILE_DIM * TT_MVMUL_TILE_DIM);
    // unpack1: Z a section's K chunks, Y a half's blocks
    cfg(113u, pass.chunks / 2u << 16 | dsv41_shared_half_rows(rows) / TT_MVMUL_TILE_DIM);
    cfg(120u, uint32_t(DataFormat::BFP8)); // unpack1: out format
    tensix_instruction(TT_OP_SETADCXX(1u, bank_tiles * TT_MVMUL_TILE_DIM * TT_MVMUL_TILE_DIM - 1u, 0u));
    mvmul_reset_state();
    matmul_unpack_rewind();
}

// Unpacker 1 to the x section at `addr` from its first K chunk, at block `first` of its half, once its UNPACRs of the
// section before have read it.
static void logits_x_section(uint32_t addr, uint32_t first) {
    TTI_STALLWAIT(STALL_CFG, WAIT_UNPACK1);
    set_base_cfg_pipelined(L1Base::Unpack1, addr, 2u);
    tensix_instruction(TT_OP_SETADC(2u, 0u, 1u, first));
    TTI_SETADCZW(2u, 0u, 0u, 0u, 0u, 1u);
}

// BRISC's part of a pass of a member's `member_tiles` tiles on `rows` rows: the math server's work of the pass, then
// each load's command to TRISC1 and its K chunks' unpacks, a chunk's rows a SrcB bank and its bank of tiles a SrcA
// bank. part_x(part) is where a part's x lies and section(part, bank) a weight section, each asked once, ahead of its
// first load; between() runs ahead of every load.
template<LogitsPass pass, class PartX, class Section, class Between>
static void logits_unpacks(uint32_t rows, uint32_t member_tiles, PartX part_x, Section section, Between between) {
    const uint32_t banks = dsv41_logits_banks(member_tiles), tiles = dsv41_logits_bank_tiles(member_tiles);
    const uint32_t x_bytes =
        dsv41_shared_x_section_bytes(pass.chunks / 2u, dsv41_shared_half_rows(rows) / TT_MVMUL_TILE_DIM);
    uint32_t w = 0, x = 0;
    PHYS_WR32(PC_BUF(1u), pass.work);
    logits_loads<pass.parts>(
        rows, banks, [&](uint32_t part, uint32_t bank, uint32_t half, uint32_t first, uint32_t blocks, uint32_t s) {
            if (bank == 0u && half == 0u && first == 0u) {
                x = part_x(part);
            }
            if (half == 0u && first == 0u) {
                w = section(part, bank);
            }
            between();
            PHYS_WR32(PC_BUF(1u), tiles);
            PHYS_WR32(PC_BUF(1u), 2u * blocks);
            PHYS_WR32(PC_BUF(1u), s % 2u);
            matmul_next_section(w);
            tensix_instruction(TT_OP_SETADCXX(2u, blocks * TT_MVMUL_TILE_DIM * TT_MVMUL_TILE_DIM - 1u, 0u));
            for (uint32_t i = 0; i < 2u; ++i) {
                logits_x_section(x + (2u * half + i) * x_bytes, first);
                for (uint32_t c = 0; c < pass.chunks / 2u; ++c) {
                    TTI_UNPACR(1u, 1u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
                    matmul_unpack_a();
                }
            }
        });
    PHYS_WR32(PC_BUF(1u), 0u);
}

// The bench's: its weight sections and x parts cycle through its ring slots (counters: a division a load would bind
// at few rows).
static void logits_unpacks(const volatile TtDsv41LogitsJob &job) {
    const uint32_t tiles = dsv41_logits_bank_tiles(job.tiles);
    const uint32_t w_bytes = dsv41_logits_w_section_bytes(job.format, tiles),
                   part_bytes = dsv41_logits_x_part_bytes(job.rows);
    const uint32_t w_end = job.weights_addr + job.weight_slots * w_bytes, x_end = job.x_addr + job.x_slots * part_bytes;
    uint32_t w = w_end - w_bytes, x = x_end - part_bytes;
    logits_unpacks<logits_head>(
        job.rows, job.tiles, [&](uint32_t) { return x = x + part_bytes == x_end ? job.x_addr : x + part_bytes; },
        [&](uint32_t, uint32_t) { return w = w + w_bytes == w_end ? job.weights_addr : w + w_bytes; }, [] {});
}

// TRISC2's part of a pass of a member's `member_tiles` tiles on `rows` rows: each load's half out once TRISC1 has
// counted it, a tile's rows a run, over the logits at `output` for the first part of a pass that stores it and added
// to them for the others; the half free again once its packs are out.
template<LogitsPass pass> static void logits_packs(uint32_t rows, uint32_t member_tiles, uint32_t output) {
    const uint32_t tiles = dsv41_logits_bank_tiles(member_tiles);
    pack_source_y_stride(64u);
    logits_loads<pass.parts>(
        rows, dsv41_logits_banks(member_tiles),
        [&](uint32_t part, uint32_t bank, uint32_t half, uint32_t first, uint32_t blocks, uint32_t slot) {
            const uint32_t n = blocks * TT_MVMUL_TILE_DIM, base = slot % 2u * TT_DSV41_LOGITS_HALF_ROWS;
            const uint32_t row = dsv41_half_first(rows, half) + first * TT_MVMUL_TILE_DIM;
            if (part < 2u && bank == 0u && half == 0u && first == 0u) {
                wait_tensix(WAIT_PACK);
                pack_config(true, true, pass.adds || part != 0u);
            }
            TTI_SEMWAIT(STALL_PACK | STALL_SYNC, attn_slots, SEM_WHILE_ZERO);
            TTI_SEMGET(attn_slots);
            for (uint32_t t = 0; t < tiles; ++t) {
                dsv41_attn_pack(base + t * n, n, output + ((bank * tiles + t) * rows + row) * 64u);
            }
            TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
            TTI_SEMPOST(attn_empty);
        });
    wait_tensix(WAIT_PACK);
}

// The bench's probe of the add and store alone: a load's Dst rows (the job's first load's) added to the scratch at
// `scratch` as a load's packs add them to the logits, with no MVMUL running; the cycles of one load's.
static uint32_t logits_pack_probe(const volatile TtDsv41LogitsJob &job, uint32_t scratch) {
    constexpr uint32_t times = 8u;
    const uint32_t tiles = dsv41_logits_bank_tiles(job.tiles), n = dsv41_logits_load_rows(job.rows);
    const uint32_t begin = wall_clock();
    for (uint32_t i = 0; i < times * tiles; ++i) {
        dsv41_attn_pack(i % tiles * n, n, scratch + i % tiles * n * 64u);
    }
    wait_tensix(WAIT_PACK);
    return (wall_clock() - begin) / times;
}

// The bench's TRISC2 (TtDsv41LogitsJob from BRISC's mailbox): each pass's packs, then BRISC told; then the probe's
// cycles out and BRISC told again.
extern "C" void dsv41_logits_trisc2_main() {
    const volatile TtDsv41LogitsJob &job = *(const volatile TtDsv41LogitsJob *)mailbox_pop(MAILBOX_BRISC);
    trisc_thread_init();
    for (uint32_t pass = 0; pass < job.passes; ++pass) {
        logits_packs<logits_head>(job.rows, job.tiles, job.output_addr);
    }
    mailbox_push(MAILBOX_BRISC, job.nonce);
    volatile uint32_t *cycles = (volatile uint32_t *)job.cycles_addr;
    cycles[1] = logits_pack_probe(job, job.cycles_addr + TT_DSV41_LOGITS_SCRATCH_AT);
    mailbox_push(MAILBOX_BRISC, job.nonce);
    for (;;) {
    }
}

TT_TRISC_ENTRY(dsv41_logits_trisc2_start, dsv41_logits_trisc2_main);

static bool logits_job_ok(const volatile TtDsv41LogitsJob &job) {
    const uint32_t rows = job.rows;
    return rows != 0u && rows % TT_MVMUL_TILE_DIM == 0u && rows <= TT_DSV41_MAX_BLOCK_ROWS &&
           dsv41_shared_half_rows(rows) % TT_MVMUL_TILE_DIM == 0u && dsv41_logits_bank_tiles(job.tiles) != 0u &&
           dsv41_logits_tile_bytes(job.format) != 0u && job.passes != 0u && job.weight_slots != 0u && job.x_slots != 0u;
}

// A pass's threads from BRISC, TRISC1's math server running: the unpackers' and packer's setup, and TRISC2 launched at
// `start` with `job` for its packs.
template<LogitsPass pass>
static void logits_begin(uint32_t format, uint32_t member_tiles, uint32_t rows, void (*start)(), uint32_t job) {
    logits_setup<pass>(format, dsv41_logits_bank_tiles(member_tiles), rows);
    TTI_SEMINIT(2u, 0u, attn_slots);
    TTI_SEMINIT(2u, 2u, attn_empty);
    trisc_launch(2u, start);
    mailbox_push(MAILBOX_TRISC(2u), job);
}

// The phase before a pass drained from BRISC, so that the pass's setup follows a word and not the phase's time:
// TRISC1 parked on its PCBuf with its thread idle, then BRISC's own stream out of the unpackers, the matrix unit and
// the packer. TRISC2 is in reset since the halt of the kernel that launched it last, its last act its own wait on the
// packer.
static void logits_drain() {
    pcbuf_wait_idle(1u);
    wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_FPU | WAIT_PACK);
}

// TRISC2 halted once it is done, and the packer's and unpacker 1's configuration back.
static void logits_end() {
    trisc_halt(2u);
    pack_config(true, true, false);
    pack_source_y_stride(0u);
    cfg(120u, uint32_t(DataFormat::BF16));
    hc_dots_end();
}

static void dsv41_logits_bench(const volatile TtDsv41LogitsJob &job) {
    if (!logits_job_ok(job)) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    // A member's math server runs before a pass: started before the clock. The passes' cycles hold their setup,
    // TRISC2's launch and the last load's packs.
    trisc_start(1u, dsv41_math_start);
    const uint32_t begin = wall_clock();
    logits_begin<logits_head>(job.format, job.tiles, job.rows, dsv41_logits_trisc2_start, (uint32_t)&job);
    for (uint32_t pass = 0; pass < job.passes; ++pass) {
        logits_unpacks(job);
    }
    while (!mailbox_ready(MAILBOX_TRISC(2u))) {
    }
    (void)mailbox_pop(MAILBOX_TRISC(2u));
    const uint32_t cycles = wall_clock() - begin;
    while (!mailbox_ready(MAILBOX_TRISC(2u))) {
    }
    (void)mailbox_pop(MAILBOX_TRISC(2u));
    trisc_stop(1u);
    logits_end();
    *(volatile uint32_t *)job.cycles_addr = cycles;
}

// The head's sampling epilogue (TtDsv41SampleJob) goes a window of TT_DSV41_SAMPLE_WINDOW_ROWS rows at a time through
// the same ring of Dst's halves: BRISC reads a window back from L1 into a half (its row table, then each tile's
// logits), TRISC1 runs the SFPU kernel over the half's groups of 4 rows and packs each row's best to L1, and BRISC
// takes the rows' tokens from them under the next window's kernel. The kernel is written in instructions, not in
// kernels.sfpu: its compiler has no integer product, count, cast or compare.

// The kernel's LRegs: three temporaries, then a group's state. LRegs 11 to 14 hold the polynomial's q0 to q3.
enum SampleReg : uint32_t {
    sample_a,
    sample_b,
    sample_c,
    sample_x,  // (0x3F800000 | k0) + token, a lane's token of the vector at hand
    sample_k1, // 0x3F800000 | k1
    sample_tau,
    sample_best, // a lane's best value
    sample_at    // sample_x of that value
};

// The polynomial Q of sample_b in sample_a, from q3 x + q2 there.
[[gnu::always_inline]] static inline void sample_poly_end() {
    TTI_SFPMAD(sample_a, sample_b, 12u, sample_a, 0u);
    TTI_SFPMAD(sample_a, sample_b, 11u, sample_a, 0u);
}

// sample_b's mantissa m in [1/2, 1) to 1 - m.
[[gnu::always_inline]] static inline void sample_below_one() {
    TTI_SFPMAD(sample_b, 10u, 10u, sample_b, 1u);
}

// A row's words of a test pass's window (dsv41.h, TtDsv41FilterRow) that a kernel's tile loop reads past Dst's RWC,
// by SFPLOAD's stack-relative mode: the candidate's logit and the row's greatest logit.
constexpr uint32_t filter_candidate_at = TT_DSV41_SAMPLE_WINDOW_ROWS + 2u,
                   filter_top_at = 2u * TT_DSV41_SAMPLE_WINDOW_ROWS;

// One vector of the kernel: 4 rows by 8 tokens, their logits at Dst offset `offset` once the vector's two INCRWCs have
// moved Dst on by 8 (they also stand between an SFPMUL24 and the instruction that reads it; a count's and an
// exponent's instructions stand between SFPMADs likewise). dsv41_noise_bits of sample_x, its uniform's -log2 (the
// count of the uniform's leading zeros plus x Q(x)), that value's log2 off its exponent (biased by 127: G, 126 +
// log2(-log2(uniform))), the logit - tau G, and each lane's best so far; then sample_x on by `next` tokens. With
// `above` (a test pass of the sampling filters, filter_window) a token whose logit is not above its row's candidate
// takes the word below every value in its value's place, so it is no lane's best.
template<uint32_t offset, uint32_t next, bool above = false> [[gnu::always_inline]] static inline void sample_vector() {
    constexpr uint32_t down = (0u - TT_DSV41_NOISE_SHIFT) & 0xFFFu;
    TTI_SFPLOADI(sample_a, 2u, TT_DSV41_NOISE_C1);
    TTI_SFPMUL24(sample_x, sample_a, 9u, sample_b, 0u);
    TTI_SFPLOADI(sample_a, 2u, TT_DSV41_NOISE_C2);
    TTI_SFPSHFT(down, sample_b, sample_c, 5u);
    TTI_SFPXOR(0u, sample_c, sample_b, 0u);
    TTI_SFPMUL24(sample_b, sample_k1, 9u, sample_c, 1u);
    TTI_SFPMUL24(sample_b, sample_k1, 9u, sample_b, 0u);
    TTI_INCRWC(0u, 4u, 0u, 0u);
    TTI_SFPXOR(0u, sample_c, sample_b, 0u);
    TTI_SFPMUL24(sample_b, sample_a, 9u, sample_b, 0u);
    TTI_INCRWC(0u, 4u, 0u, 0u);
    TTI_SFPSHFT(down, sample_b, sample_c, 5u);
    TTI_SFPXOR(0u, sample_c, sample_b, 0u);
    // 2 bits + 1, its leading zeros of 24 bits (n) and its mantissa.
    TTI_SFPSHFT(1u, sample_b, sample_b, 1u);
    TTI_SFPIADD(1u, sample_b, sample_b, 5u);
    TTI_SFPSHFT(8u, sample_b, sample_c, 5u);
    TTI_SFPCAST(sample_b, sample_b, 0u);
    TTI_SFPSETEXP(126u, sample_b, sample_b, 1u);
    sample_below_one();
    TTI_SFPLZ(0u, sample_c, sample_c, 0u);
    TTI_SFPMAD(14u, sample_b, 13u, sample_a, 0u);
    TTI_SFPCAST(sample_c, sample_c, 0u);
    sample_poly_end();
    TTI_SFPMAD(sample_a, sample_b, sample_c, sample_a, 0u); // -log2(uniform) = n + x Q(x)
    TTI_SFPEXEXP(0u, sample_a, sample_c, 1u);
    TTI_SFPSETEXP(126u, sample_a, sample_b, 1u);
    sample_below_one();
    TTI_SFPCAST(sample_c, sample_c, 0u);
    TTI_SFPMAD(14u, sample_b, 13u, sample_a, 0u);
    sample_poly_end();
    TTI_SFPMAD(sample_a, sample_b, sample_c, sample_a, 1u); // G = exponent - x Q(x)
    TTI_SFPLOAD(sample_b, 3u, 0u, offset);
    TTI_SFPMAD(sample_a, sample_tau, sample_b, sample_a, 1u);
    if constexpr (above) {
        TTI_SFPLOAD(sample_c, 10u, 0u, filter_candidate_at);
        TTI_SFPLE(0u, sample_c, sample_b, 8u);
        TTI_SFPOR(0u, sample_b, sample_a, 0u);
    }
    TTI_SFPGT(0u, sample_best, sample_a, 1u);
    TTI_SFPMOV(0u, sample_a, sample_best, 0u);
    TTI_SFPMOV(0u, sample_x, sample_at, 0u);
    TTI_SFPENCC(3u, 0u, 0u, 10u);
    TTI_SFPIADD(next, sample_x, sample_x, 5u);
}

// `reg` against itself rotated by `turns` lanes, each lane keeping the greater (`greatest`) or the lesser; an SFPNOP
// after a rotate or a compare saves the cycle the hardware would stall. Clobbers sample_a.
template<uint32_t reg, bool greatest, uint32_t turns> [[gnu::always_inline]] static inline void sample_fold() {
    TTI_SFPSHFT2(0u, reg, sample_a, 3u);
    TTI_SFPNOP;
    if constexpr (turns >= 2u) {
        TTI_SFPSHFT2(0u, sample_a, sample_a, 3u);
        TTI_SFPNOP;
    }
    if constexpr (turns == 4u) {
        TTI_SFPSHFT2(0u, sample_a, sample_a, 3u);
        TTI_SFPNOP;
        TTI_SFPSHFT2(0u, sample_a, sample_a, 3u);
        TTI_SFPNOP;
    }
    if constexpr (greatest) {
        TTI_SFPSWAP(0u, reg, sample_a, 1u);
    } else {
        TTI_SFPSWAP(0u, sample_a, reg, 1u);
    }
    TTI_SFPNOP;
}

// Every lane of `reg` to the greatest or the least of its row's 8 lanes.
template<uint32_t reg, bool greatest> [[gnu::always_inline]] static inline void sample_row_extreme() {
    sample_fold<reg, greatest, 1u>();
    sample_fold<reg, greatest, 2u>();
    sample_fold<reg, greatest, 4u>();
}

// A group's rows from their lanes' bests: sample_best to the row's greatest value in every lane, and sample_c to the
// least sample_at of the lanes that held it (the lowest token: a lane's word orders as its token).
[[gnu::always_inline]] static inline void sample_rows() {
    TTI_SFPMOV(0u, sample_best, sample_b, 0u);
    sample_row_extreme<sample_best, true>();
    TTI_SFPXOR(0u, sample_best, sample_b, 0u);
    TTI_SFPLOADI(sample_c, 0u, 0x7F80u); // above every word
    TTI_SFPLZ(0u, sample_b, sample_b, 10u);
    TTI_SFPMOV(0u, sample_at, sample_c, 0u);
    TTI_SFPENCC(3u, 0u, 0u, 10u);
    sample_row_extreme<sample_c, false>();
}

// Dst rows of a window's half: the row table's two blocks, then the tiles' logits.
constexpr uint32_t sample_logits_row = TT_DSV41_SAMPLE_TABLE_ROWS;

// TRISC1's part of a window: once BRISC has read it back, each group of 4 rows' state from the row table (the lanes'
// tokens from `first`), the kernel over the tiles' even and odd tokens in token order, and the rows' bests over the
// table's first block; then that block onto `lanes`, and the half free again.
static void sample_window(uint32_t tiles, uint32_t half, uint32_t first, uint32_t lanes) {
    constexpr uint32_t even = sample_logits_row - 8u, odd = sample_logits_row + 2u - 16u;
    const uint32_t base = half * TT_DSV41_LOGITS_HALF_ROWS;
    TTI_SEMWAIT(STALL_SFPU | STALL_SYNC, attn_slots, SEM_WHILE_ZERO);
    TTI_SEMGET(attn_slots);
    for (uint32_t row = 0; row < TT_DSV41_SAMPLE_WINDOW_ROWS; row += 4u) {
        tensix_instruction(TT_OP_SETC16(1u, base + row)); // DEST_TARGET_REG_CFG_MATH_Offset
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
        TTI_SFPLOAD(sample_tau, 3u, 0u, 0u);
        TTI_SFPLOAD(sample_x, 3u, 0u, 2u);
        TTI_SFPLOAD(sample_k1, 3u, 0u, TT_DSV41_SAMPLE_WINDOW_ROWS);
        load_bits32_to_lreg<sample_a>(first);
        TTI_SFPIADD(0u, sample_a, sample_x, 4u);
        TTI_SFPLOADI(sample_best, 0u, 0xFFFFu); // below every value but a NaN
        TTI_SFPMOV(0u, sample_x, sample_at, 0u);
        for (uint32_t tile = 0; tile < tiles; ++tile) {
            sample_vector<even, 1u>();
            sample_vector<odd, 15u>();
        }
        sample_rows();
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
        TTI_SFPSTORE(sample_best, 3u, 0u, 0u);
        TTI_SFPSTORE(sample_c, 3u, 0u, 2u);
    }
    TTI_SETC16(1u, 0u);
    dsv41_attn_pack(base, TT_DSV41_SAMPLE_WINDOW_ROWS, lanes);
    TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
    TTI_SEMPOST(attn_empty);
}

// A sampling pass's operands on a member (TtDsv41SampleJob's): `tiles` tiles of logits from token `first_token` for
// `rows` rows, the rows' table, the two laid windows, the lanes and the rows' TtDsv41Sample. `edits`: the rows'
// TtDsv41EditRow in a step whose rows take their edits, else 0.
struct SamplePass {
    uint32_t rows, tiles, first_token, logits, table, windows, lanes, output, edits;
};

// Window `window`'s slot of the two laid windows.
static uint32_t sample_slot(const SamplePass &p, uint32_t window) {
    return p.windows + window % 2u * (TT_DSV41_SAMPLE_WINDOWS_BYTES / 2u);
}

// BRISC: window `window`'s rows of the table laid as the kernel reads them, in the window's slot, which the unpacker
// is done with the window two before's in. A store to L1 costs BRISC 5.6 cycles, 384 of them a window.
static void sample_lay(const SamplePass &p, uint32_t window) {
    constexpr uint32_t rows = TT_DSV41_SAMPLE_WINDOW_ROWS;
    const volatile TtDsv41HeadRow *table = (const volatile TtDsv41HeadRow *)p.table + window * rows;
    uint32_t *first = (uint32_t *)sample_slot(p, window), *second = first + rows * 16u;
    for (uint32_t row = 0; row < rows; ++row, first += 16u, second += 16u) {
        const uint32_t tau = table[row].tau, k0 = 0x3F800000u | table[row].k0, k1 = 0x3F800000u | table[row].k1;
        for (uint32_t c = 0; c < 8u; ++c) {
            first[2u * c] = tau;
            first[2u * c + 1u] = k0 + 2u * c;
            second[2u * c] = k1;
        }
    }
    settle((uint32_t)(second - 2u));
}

// BRISC: window `window` read back into its half once the half is free: its laid rows of the table, then each tile's
// logits.
static void sample_read_back(const SamplePass &p, uint32_t window) {
    constexpr uint32_t rows = TT_DSV41_SAMPLE_WINDOW_ROWS;
    const uint32_t base = window % 2u * TT_DSV41_LOGITS_HALF_ROWS;
    TTI_SEMWAIT(STALL_UNPACK | STALL_SYNC, attn_empty, SEM_WHILE_ZERO);
    TTI_SEMGET(attn_empty);
    merge_unpack(sample_slot(p, window), TT_DSV41_SAMPLE_TABLE_ROWS, base);
    for (uint32_t tile = 0; tile < p.tiles; ++tile) {
        merge_unpack(p.logits + (tile * p.rows + window * rows) * 64u, rows, base + sample_logits_row + tile * rows);
    }
    TTI_STALLWAIT(STALL_SYNC, WAIT_UNPACK0);
    TTI_SEMPOST(attn_slots);
}

// BRISC: window `window`'s rows from what TRISC1 has packed for them: a row's value, and its word less the row's key
// word (lane 0's as laid), which is its token.
static void sample_rows_out(const SamplePass &p, uint32_t window) {
    constexpr uint32_t rows = TT_DSV41_SAMPLE_WINDOW_ROWS;
    const volatile uint32_t *lanes = (const volatile uint32_t *)(p.lanes + window * rows * 64u);
    const volatile TtDsv41HeadRow *table = (const volatile TtDsv41HeadRow *)p.table + window * rows;
    volatile TtDsv41Sample *output = (volatile TtDsv41Sample *)p.output + window * rows;
    // The packer's words lie behind the L0 data cache.
    FENCE();
    for (uint32_t row = 0; row < rows; ++row) {
        output[row].value = lanes[row * 16u];
        output[row].token = lanes[row * 16u + 1u] - (0x3F800000u | table[row].k0);
    }
}

#if defined(TT_FW_PREFILL)
#error "a row's edits are decode's: the prefill image holds no head"
#endif
// A near tie's entry's logit: the one at `stored`, which the packer left behind the L0 data cache, raised by `value`.
static uint32_t sample_near(uint32_t stored, uint32_t value) {
    FENCE();
    return std::bit_cast<uint32_t>(std::bit_cast<float>(PHYS_RD32(stored)) + std::bit_cast<float>(value));
}

// BRISC, ahead of window `window`'s read back in a step whose rows take their edits (dsv41.h, TtDsv41EditRow): each
// of its rows' entries whose token is one of the member's, its value stored over the token's logit in L1, a near
// tie's added to it (TT_DSV41_EDIT_NEAR).
static void sample_edits(const SamplePass &p, uint32_t window) {
    constexpr uint32_t rows = TT_DSV41_SAMPLE_WINDOW_ROWS, entries = TT_DSV41_ROW_EDITS;
    const volatile TtDsv41Sample *edit = (const volatile TtDsv41Sample *)p.edits + window * rows * entries;
    const uint32_t tokens = p.tiles * TT_MVMUL_TILE_DIM;
    uint32_t stored = 0;
    for (uint32_t i = 0; i < rows * entries; ++i) {
        const uint32_t token = edit[i].token, at = (token & ~TT_DSV41_EDIT_NEAR) - p.first_token;
        if (at >= tokens) {
            continue;
        }
        const uint32_t row = window * rows + i / entries, value = edit[i].value;
        stored = p.logits + ((at / TT_MVMUL_TILE_DIM * p.rows + row) * TT_MVMUL_TILE_DIM + at % TT_MVMUL_TILE_DIM) * 4u;
        PHYS_WR32(stored, token & TT_DSV41_EDIT_NEAR ? sample_near(stored, value) : value);
    }
    if (stored) {
        settle(stored);
    }
}

// BRISC, once a window's unpacks are issued: they are done, so the other slot of the laid windows is free and the
// next window is laid there, under TRISC1's kernel, and its rows' edits stored.
static void sample_lay_next(const SamplePass &p, uint32_t window) {
    wait_tensix(WAIT_UNPACK0);
    if (window + 1u >= p.rows / TT_DSV41_SAMPLE_WINDOW_ROWS) {
        return;
    }
    sample_lay(p, window + 1u);
    if (p.edits) {
        sample_edits(p, window + 1u);
    }
}

// BRISC's part of a pass, its first window laid before (sample_lay) and the logits whole: that window's rows' edits
// where the step's rows take them, the math server's DSV41_MATH_SAMPLE, then each
// window read back and handed to TRISC1 and the next laid. A window's unpacks done, the window two before is packed:
// its rows go out. The last two's follow once TRISC1 is idle.
static void sample_pass(const SamplePass &p) {
    constexpr uint32_t rows = TT_DSV41_SAMPLE_WINDOW_ROWS;
    const uint32_t windows = p.rows / rows;
    if (p.edits) {
        sample_edits(p, 0u);
    }
    PHYS_WR32(PC_BUF(1u), DSV41_MATH_SAMPLE);
    for (uint32_t window = 0; window < windows; ++window) {
        sample_read_back(p, window);
        PHYS_WR32(PC_BUF(1u), p.tiles);
        PHYS_WR32(PC_BUF(1u), window % 2u);
        PHYS_WR32(PC_BUF(1u), p.first_token);
        PHYS_WR32(PC_BUF(1u), p.lanes + window * rows * 64u);
        sample_lay_next(p, window);
        if (window >= 2u) {
            sample_rows_out(p, window - 2u);
        }
    }
    PHYS_WR32(PC_BUF(1u), 0u);
    pcbuf_wait_idle(1u);
    for (uint32_t window = windows < 2u ? 0u : windows - 2u; window < windows; ++window) {
        sample_rows_out(p, window);
    }
}

// The bench's probe: the windows' laying and read back alone, each half given back as it is read.
static void sample_probe(const SamplePass &p) {
    for (uint32_t window = 0; window < p.rows / TT_DSV41_SAMPLE_WINDOW_ROWS; ++window) {
        sample_read_back(p, window);
        TTI_SEMGET(attn_slots);
        TTI_SEMPOST(attn_empty);
        sample_lay_next(p, window);
    }
}

// A sampling pass's setup from BRISC, TRISC1's math server running: the packer and unpacker 0 for FP32 rows, the
// noise's polynomial in LRegs 11 to 14, and the ring of Dst's halves. The packer's words are BRISC's for TRISC1's
// packs, under logits_setup's rule: TRISC1 is parked on its PCBuf, TRISC2 in reset and the pass before drained.
static void sample_begin() {
    math_pack_config(DataFormat::BF16, DataFormat::BF16, DataFormat::FP32, true);
    dsv41_attn_pack_setup(true);
    merge_dst_setup();
    sfpu_constant<11u>(TT_DSV41_NOISE_Q0);
    sfpu_constant<12u>(TT_DSV41_NOISE_Q1);
    sfpu_constant<13u>(TT_DSV41_NOISE_Q2);
    sfpu_constant<14u>(TT_DSV41_NOISE_Q3);
    TTI_SFPENCC(3u, 0u, 0u, 10u); // every lane on, and the lanes' flags in use for the bests
    TTI_SEMINIT(2u, 0u, attn_slots);
    TTI_SEMINIT(2u, 2u, attn_empty);
}

// The SFPU's flags and constants and the packer's stride back, once TRISC1 is idle.
static void sample_end() {
    TTI_SFPENCC(0u, 0u, 0u, 10u);
    attn_constants_restore();
    sfpu_constant<13u>(0x3FB8AA3Bu); // the firmware-wide log2(e)
    pack_source_y_stride(0u);
}

// The sampling filters' test pass (dsv41.h, TtDsv41FilterRow): a window goes through the ring of Dst's halves as a
// sampling window does, under two kernels. The first is the sampling's own with a token whose logit is not above
// its row's candidate left out of the bests (sample_vector's `above`). The second makes each token's weight and a
// lane's integer sums.

// The weights' kernel's LRegs: four temporaries, then a group's state. LRegs 11 to 14 hold the polynomial's q0 to q3.
enum FilterReg : uint32_t {
    filter_a,
    filter_b,
    filter_c,
    filter_d,
    filter_rtau,
    filter_whole, // a lane's sum of its tokens' weights
    filter_mass,  // of those above the candidate
    filter_count  // less their count
};

// One vector of the weights' kernel: 4 rows by 8 tokens, their logits at Dst offset `offset` behind the vector's two
// INCRWCs. In filter_b -1 where the logit is above the row's candidate. The halvings y at most 24, their whole part
// (y's mantissa down by 23 less its exponent, in the lanes of a y of 1 or more), the rest f, m = 2^-f by the
// polynomial, and the weight: m's mantissa down by the whole part less m's exponent. Then the lanes' sums.
template<uint32_t offset> [[gnu::always_inline]] static inline void filter_vector() {
    TTI_INCRWC(0u, 4u, 0u, 0u);
    TTI_INCRWC(0u, 4u, 0u, 0u);
    TTI_SFPLOAD(filter_b, 3u, 0u, offset);
    TTI_SFPLOAD(filter_c, 10u, 0u, filter_top_at);
    TTI_SFPMAD(filter_b, 10u, filter_c, filter_a, 1u);
    TTI_SFPLOAD(filter_c, 10u, 0u, filter_candidate_at);
    TTI_SFPGT(0u, filter_c, filter_b, 8u);
    TTI_SFPMAD(filter_a, filter_rtau, 9u, filter_a, 0u);
    TTI_SFPLOADI(filter_c, 0u, 0x41C0u); // 24
    TTI_SFPLOADI(filter_d, 2u, 0u);
    TTI_SFPSWAP(0u, filter_c, filter_a, 1u);
    TTI_SFPNOP;
    TTI_SFPEXEXP(0u, filter_a, filter_c, 10u);
    TTI_SFPEXMAN(0u, filter_a, filter_d, 0u);
    TTI_SFPIADD((0u - 23u) & 0xFFFu, filter_c, filter_c, 5u);
    TTI_SFPSHFT(0u, filter_c, filter_d, 0u);
    TTI_SFPENCC(3u, 0u, 0u, 10u);
    TTI_SFPCAST(filter_d, filter_c, 0u);
    TTI_SFPMAD(filter_c, 10u, filter_a, filter_a, 1u); // f
    TTI_SFPMAD(14u, filter_a, 9u, filter_c, 0u);
    TTI_SFPMAD(filter_c, 10u, 13u, filter_c, 0u);
    TTI_SFPMAD(filter_c, filter_a, 9u, filter_c, 0u);
    TTI_SFPMAD(filter_c, 10u, 12u, filter_c, 0u);
    TTI_SFPMAD(filter_c, filter_a, 9u, filter_c, 0u);
    TTI_SFPMAD(filter_c, 10u, 11u, filter_c, 0u);
    TTI_SFPMAD(filter_c, filter_a, 9u, filter_c, 0u);
    TTI_SFPMAD(filter_c, 10u, 10u, filter_c, 0u); // m
    TTI_SFPEXEXP(0u, filter_c, filter_a, 0u);
    TTI_SFPIADD(0u, filter_a, filter_d, 6u);
    TTI_SFPEXMAN(0u, filter_c, filter_c, 0u);
    TTI_SFPSHFT(0u, filter_d, filter_c, 0u);
    TTI_SFPIADD(0u, filter_c, filter_whole, 4u);
    TTI_SFPAND(0u, filter_b, filter_c, 0u);
    TTI_SFPIADD(0u, filter_c, filter_mass, 4u);
    TTI_SFPIADD(0u, filter_b, filter_count, 4u);
}

// `reg` against itself rotated by `turns` lanes, each lane their integer sum. Clobbers filter_a.
template<uint32_t reg, uint32_t turns> [[gnu::always_inline]] static inline void filter_fold() {
    TTI_SFPSHFT2(0u, reg, filter_a, 3u);
    TTI_SFPNOP;
    for (uint32_t turn = 1; turn < turns; ++turn) {
        TTI_SFPSHFT2(0u, filter_a, filter_a, 3u);
        TTI_SFPNOP;
    }
    TTI_SFPIADD(0u, filter_a, reg, 4u);
}

// Every lane of `reg` to the sum of its row's 8 lanes.
template<uint32_t reg> [[gnu::always_inline]] static inline void filter_row_sum() {
    filter_fold<reg, 1u>();
    filter_fold<reg, 2u>();
    filter_fold<reg, 4u>();
}

// `reg` to its high 16 bits and `low` to its low 16, each as FP32.
template<uint32_t reg, uint32_t low> [[gnu::always_inline]] static inline void filter_digits() {
    TTI_SFPLOADI(low, 2u, 0xFFFFu);
    TTI_SFPAND(0u, reg, low, 0u);
    TTI_SFPSHFT((0u - 16u) & 0xFFFu, reg, reg, 1u);
    TTI_SFPCAST(low, low, 0u);
    TTI_SFPCAST(reg, reg, 0u);
}

// A group's rows from their lanes' sums, in every lane of a row: the count in filter_count, the mass's digits in
// filter_c (low) and filter_mass, the whole's in filter_d and filter_whole, all FP32.
[[gnu::always_inline]] static inline void filter_sums() {
    filter_row_sum<filter_whole>();
    filter_row_sum<filter_mass>();
    filter_row_sum<filter_count>();
    TTI_SFPIADD(0u, 9u, filter_count, 6u);
    TTI_SFPCAST(filter_count, filter_count, 0u);
    filter_digits<filter_mass, filter_c>();
    filter_digits<filter_whole, filter_d>();
}

static void filter_constants(uint32_t q0, uint32_t q1, uint32_t q2, uint32_t q3) {
    sfpu_constant<11u>(q0);
    sfpu_constant<12u>(q1);
    sfpu_constant<13u>(q2);
    sfpu_constant<14u>(q3);
}

// Dst rows of a window's half: the row table's blocks, then the tiles' logits.
constexpr uint32_t filter_logits_row = TT_DSV41_FILTER_TABLE_ROWS;

// TRISC1's part of a test pass's window, once BRISC has read it back. Each group of 4 rows' best noised value among
// the tokens above its candidate, over the table's first block as sample_window leaves a row's best; then each
// group's sums over the blocks after it; then the blocks onto `lanes`, and the half free again.
static void filter_window(uint32_t tiles, uint32_t half, uint32_t first, uint32_t lanes) {
    constexpr uint32_t rows = TT_DSV41_SAMPLE_WINDOW_ROWS;
    constexpr uint32_t even = filter_logits_row - 8u, odd = filter_logits_row + 2u - 16u;
    const uint32_t base = half * TT_DSV41_LOGITS_HALF_ROWS;
    TTI_SEMWAIT(STALL_SFPU | STALL_SYNC, attn_slots, SEM_WHILE_ZERO);
    TTI_SEMGET(attn_slots);
    filter_constants(TT_DSV41_NOISE_Q0, TT_DSV41_NOISE_Q1, TT_DSV41_NOISE_Q2, TT_DSV41_NOISE_Q3);
    for (uint32_t row = 0; row < rows; row += 4u) {
        tensix_instruction(TT_OP_SETC16(1u, base + row)); // DEST_TARGET_REG_CFG_MATH_Offset
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
        TTI_SFPLOAD(sample_tau, 3u, 0u, 0u);
        TTI_SFPLOAD(sample_x, 3u, 0u, 2u);
        TTI_SFPLOAD(sample_k1, 3u, 0u, rows);
        load_bits32_to_lreg<sample_a>(first);
        TTI_SFPIADD(0u, sample_a, sample_x, 4u);
        TTI_SFPLOADI(sample_best, 0u, 0xFFFFu); // below every value but a NaN
        TTI_SFPMOV(0u, sample_x, sample_at, 0u);
        for (uint32_t tile = 0; tile < tiles; ++tile) {
            sample_vector<even, 1u, true>();
            sample_vector<odd, 15u, true>();
        }
        sample_rows();
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
        TTI_SFPSTORE(sample_best, 3u, 0u, 0u);
        TTI_SFPSTORE(sample_c, 3u, 0u, 2u);
    }
    filter_constants(TT_DSV41_FILTER_Q0, TT_DSV41_FILTER_Q1, TT_DSV41_FILTER_Q2, TT_DSV41_FILTER_Q3);
    for (uint32_t row = 0; row < rows; row += 4u) {
        tensix_instruction(TT_OP_SETC16(1u, base + row));
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
        TTI_SFPLOAD(filter_rtau, 3u, 0u, 2u * rows + 2u);
        TTI_SFPLOADI(filter_whole, 2u, 0u);
        TTI_SFPLOADI(filter_mass, 2u, 0u);
        TTI_SFPLOADI(filter_count, 2u, 0u);
        for (uint32_t tile = 0; tile < tiles; ++tile) {
            filter_vector<even>();
            filter_vector<odd>();
        }
        filter_sums();
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
        TTI_SFPSTORE(filter_count, 3u, 0u, rows);
        TTI_SFPSTORE(filter_c, 3u, 0u, 2u * rows);
        TTI_SFPSTORE(filter_mass, 3u, 0u, 2u * rows + 2u);
        TTI_SFPSTORE(filter_d, 3u, 0u, 3u * rows);
        TTI_SFPSTORE(filter_whole, 3u, 0u, 3u * rows + 2u);
    }
    TTI_SETC16(1u, 0u);
    dsv41_attn_pack(base, TT_DSV41_FILTER_TABLE_ROWS, lanes);
    TTI_STALLWAIT(STALL_SYNC, WAIT_PACK);
    TTI_SEMPOST(attn_empty);
}

// A test pass's operands on a member (TtDsv41SampleJob's with a round_addr): a sampling pass's, the rows' rounds
// (TtDsv41FilterRow) and the rows' TtDsv41FilterPart.
struct FilterPass {
    uint32_t rows, tiles, first_token, logits, table, round, windows, lanes, output;
};

// Window `window`'s slot of the two laid windows, and its blocks of the lanes' ring.
static uint32_t filter_slot(const FilterPass &p, uint32_t window) {
    return p.windows + window % 2u * (TT_DSV41_FILTER_WINDOWS_BYTES / 2u);
}
static uint32_t filter_lanes(const FilterPass &p, uint32_t window) {
    return p.lanes + window % TT_DSV41_FILTER_LANE_WINDOWS * (TT_DSV41_FILTER_TABLE_ROWS * 64u);
}

// BRISC: window `window`'s rows of the table and of the rounds laid as the kernels read them, in the window's slot,
// which the unpacker is done with the window two before's in.
static void filter_lay(const FilterPass &p, uint32_t window) {
    constexpr uint32_t rows = TT_DSV41_SAMPLE_WINDOW_ROWS;
    const volatile TtDsv41HeadRow *table = (const volatile TtDsv41HeadRow *)p.table + window * rows;
    const volatile TtDsv41FilterRow *round = (const volatile TtDsv41FilterRow *)p.round + window * rows;
    uint32_t *first = (uint32_t *)filter_slot(p, window), *second = first + rows * 16u, *third = second + rows * 16u;
    for (uint32_t row = 0; row < rows; ++row, first += 16u, second += 16u, third += 16u) {
        const uint32_t tau = round[row].greedy ? 0u : table[row].tau;
        const uint32_t k0 = 0x3F800000u | table[row].k0, k1 = 0x3F800000u | table[row].k1;
        const uint32_t candidate = round[row].candidate, top = round[row].top, rtau = round[row].rtau;
        for (uint32_t c = 0; c < 8u; ++c) {
            first[2u * c] = tau;
            first[2u * c + 1u] = k0 + 2u * c;
            second[2u * c] = k1;
            second[2u * c + 1u] = candidate;
            third[2u * c] = top;
            third[2u * c + 1u] = rtau;
        }
    }
    settle((uint32_t)(third - 1u));
}

// BRISC: window `window` read back into its half once the half is free: its laid blocks, then each tile's logits.
static void filter_read_back(const FilterPass &p, uint32_t window) {
    constexpr uint32_t rows = TT_DSV41_SAMPLE_WINDOW_ROWS;
    const uint32_t base = window % 2u * TT_DSV41_LOGITS_HALF_ROWS;
    TTI_SEMWAIT(STALL_UNPACK | STALL_SYNC, attn_empty, SEM_WHILE_ZERO);
    TTI_SEMGET(attn_empty);
    merge_unpack(filter_slot(p, window), TT_DSV41_FILTER_LAID_BLOCKS * rows, base);
    for (uint32_t tile = 0; tile < p.tiles; ++tile) {
        merge_unpack(p.logits + (tile * p.rows + window * rows) * 64u, rows, base + filter_logits_row + tile * rows);
    }
    TTI_STALLWAIT(STALL_SYNC, WAIT_UNPACK0);
    TTI_SEMPOST(attn_slots);
}

// The integer of an FP32 digit, a whole number under 2^24.
static uint32_t filter_digit(uint32_t bits) {
    const uint32_t exponent = bits >> 23;
    return exponent ? ((bits & 0x7FFFFFu) | 0x800000u) >> (150u - exponent) : 0u;
}

// BRISC: window `window`'s rows' parts from what TRISC1 has packed for them: the digits as integers, and for a row
// with a token above its candidate the best's value, its token (its word less the row's key word) and that token's
// logit, from the member's own.
static void filter_rows_out(const FilterPass &p, uint32_t window) {
    constexpr uint32_t rows = TT_DSV41_SAMPLE_WINDOW_ROWS;
    const volatile uint32_t *lanes = (const volatile uint32_t *)filter_lanes(p, window);
    const volatile TtDsv41HeadRow *table = (const volatile TtDsv41HeadRow *)p.table + window * rows;
    volatile TtDsv41FilterPart *output = (volatile TtDsv41FilterPart *)p.output + window * rows;
    // The packer's words lie behind the L0 data cache.
    FENCE();
    for (uint32_t row = 0; row < rows; ++row) {
        const auto digit = [&](uint32_t block, uint32_t column) {
            return filter_digit(lanes[(block * rows + row) * 16u + column]);
        };
        const uint32_t above = digit(1u, 0u);
        const uint32_t token = lanes[row * 16u + 1u] - (0x3F800000u | table[row].k0), at = token - p.first_token;
        const uint32_t logit = p.logits + ((at / 16u * p.rows + window * rows + row) * 16u + at % 16u) * 4u;
        output[row].mass = digit(2u, 0u) | digit(2u, 1u) << 16;
        output[row].whole = digit(3u, 0u) | digit(3u, 1u) << 16;
        output[row].above = above;
        output[row].next.value = above ? lanes[row * 16u] : dsv41_sample_none.value;
        output[row].next.token = above ? token : dsv41_sample_none.token;
        output[row].next_logit = above ? PHYS_RD32(logit) : 0u;
    }
}

// BRISC, once a window's unpacks are issued: they are done, and the next window is laid in the other slot.
static void filter_lay_next(const FilterPass &p, uint32_t window) {
    wait_tensix(WAIT_UNPACK0);
    if (window + 1u < p.rows / TT_DSV41_SAMPLE_WINDOW_ROWS) {
        filter_lay(p, window + 1u);
    }
}

// BRISC's part of a test pass, its first window laid before (filter_lay), as sample_pass runs a sampling pass:
// the math server's DSV41_MATH_FILTER, a window's rows out two windows on, which is before its blocks of the lanes'
// ring are packed again.
static void filter_pass(const FilterPass &p) {
    constexpr uint32_t rows = TT_DSV41_SAMPLE_WINDOW_ROWS;
    const uint32_t windows = p.rows / rows;
    PHYS_WR32(PC_BUF(1u), DSV41_MATH_FILTER);
    for (uint32_t window = 0; window < windows; ++window) {
        filter_read_back(p, window);
        PHYS_WR32(PC_BUF(1u), p.tiles);
        PHYS_WR32(PC_BUF(1u), window % 2u);
        PHYS_WR32(PC_BUF(1u), p.first_token);
        PHYS_WR32(PC_BUF(1u), filter_lanes(p, window));
        filter_lay_next(p, window);
        if (window >= 2u) {
            filter_rows_out(p, window - 2u);
        }
    }
    PHYS_WR32(PC_BUF(1u), 0u);
    pcbuf_wait_idle(1u);
    for (uint32_t window = windows < 2u ? 0u : windows - 2u; window < windows; ++window) {
        filter_rows_out(p, window);
    }
}

static bool sample_job_ok(const volatile TtDsv41SampleJob &job) {
    const bool tested = job.round_addr != 0u;
    return job.rows != 0u && job.rows % TT_DSV41_SAMPLE_WINDOW_ROWS == 0u && job.rows <= TT_DSV41_MAX_BLOCK_ROWS &&
           job.tiles != 0u && job.tiles <= (tested ? TT_DSV41_FILTER_MAX_TILES : TT_DSV41_SAMPLE_MAX_TILES) &&
           job.passes != 0u && job.windows_addr % 64u == 0u && job.lanes_addr % 64u == 0u &&
           !(tested && job.probe != 0u);
}

static void dsv41_sample_bench(const volatile TtDsv41SampleJob &job) {
    if (!sample_job_ok(job)) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    const SamplePass pass{job.rows,        job.tiles,       job.first_token,
                          job.logits_addr, job.table_addr,  job.windows_addr,
                          job.lanes_addr,  job.output_addr, 0u};
    const FilterPass round{job.rows,       job.tiles,        job.first_token, job.logits_addr, job.table_addr,
                           job.round_addr, job.windows_addr, job.lanes_addr,  job.output_addr};
    const bool tested = job.round_addr != 0u;
    // A member's math server runs before a pass, as in dsv41_logits_bench.
    trisc_start(1u, dsv41_math_start);
    const uint32_t begin = wall_clock();
    sample_begin();
    uint32_t laying = 0;
    for (uint32_t p = 0; p < job.passes; ++p) {
        const uint32_t lay = wall_clock();
        if (tested) {
            filter_lay(round, 0u);
        } else {
            sample_lay(pass, 0u);
        }
        laying = wall_clock() - lay;
        if (job.probe) {
            sample_probe(pass);
        } else if (tested) {
            filter_pass(round);
        } else {
            sample_pass(pass);
        }
    }
    const uint32_t cycles = wall_clock() - begin;
    trisc_stop(1u);
    sample_end();
    volatile uint32_t *out = (volatile uint32_t *)job.cycles_addr;
    out[0] = cycles;
    out[1] = laying;
}

// The head's window after a step's end (TT_DSV41_STEP_HEAD; dsv41.h, the head's window in a step).

// `bytes` from src to dst on every member of the chip: each half's rectangle in turn.
static void head_cast(uint32_t dst, uint32_t src, uint32_t bytes) {
    for (uint32_t h = 0; h < dsv41_job_shape.halves; ++h) {
        dsv41_half_cast(h, dst, src, bytes);
    }
    noc_clear_outstanding(NOC0_BASE, broadcast_id);
}

// A holder's half's users' `user_bytes` each, a column owner's users' from `line` on (a half is whole users,
// dsv41_shape_runs), pulled from their column owners into its stage.
static void head_owners_pull(const volatile TtDsv41MoeJob &job, uint32_t h, uint32_t line, uint32_t user_bytes) {
    const uint32_t rows = dsv41_job_shape.half_rows, first = dsv41_half_first(dsv41_job_shape.block_rows, h);
#if TT_DSV41_LOWLAT
    const uint32_t user_rows = job.user_rows, column_rows = dsv41_job_column_rows(job);
#else
    const uint32_t user_rows = job.user_rows, column_rows = dsv41_owner_column_rows(job.users);
#endif
    for (uint32_t o = 0; o < TT_DSV41_CHIP_OWNERS; ++o) {
        const uint32_t lo = first > o * column_rows ? first : o * column_rows,
                       end = first + rows < (o + 1u) * column_rows ? first + rows : (o + 1u) * column_rows;
        if (lo < end) {
            mvmul_read_strip(DramRef{job.owner_coord[o], 0u}, line + (lo - o * column_rows) / user_rows * user_bytes,
                             (end - lo) / user_rows * user_bytes,
                             TT_DSV41_HEAD_USERS_ADDR + (lo - first) / user_rows * user_bytes, DSV41_SHARED_POLL_ID);
        }
    }
    noc_wait_reads(NOC0_BASE, DSV41_SHARED_POLL_ID);
    FENCE();
}

// A holder's half's users' lines (TtDsv41UserLine) pulled into its stage.
static void head_users_pull(const volatile TtDsv41MoeJob &job, uint32_t h) {
    static_assert(dsv41_owner_user_line(1u) == TT_DSV41_OWNER_USER_LINES_ADDR + sizeof(TtDsv41UserLine));
    head_owners_pull(job, h, TT_DSV41_OWNER_USER_LINES_ADDR, sizeof(TtDsv41UserLine));
}

// The sampling mode of the tile's step (TtDsv41KindStore): its kind's store's word in a looped launch, which alone
// lays the stores; plain without a loop.
static uint32_t dsv41_kind_sampling(uint32_t kind) {
    return PHYS_RD32(dsv41_kind_store(kind) + uint32_t(__builtin_offsetof(TtDsv41KindStore, sampling_mode)));
}
static uint32_t dsv41_sampling_mode(uint32_t step_ends) {
    return step_ends & TT_DSV41_STEP_LOOP ? dsv41_kind_sampling(dsv41_kind_of_step(dsv41_steps_done(step_ends)))
                                          : TT_DSV41_SAMPLING_PLAIN;
}
// Whether the tile's step's rows take their edits (TT_DSV41_SAMPLING_EDITS), and whether its head runs the test
// rounds (TT_DSV41_SAMPLING_FILTERS).
static bool dsv41_step_edits(uint32_t step_ends) {
    return dsv41_sampling_mode(step_ends) & TT_DSV41_SAMPLING_EDITS;
}
static bool dsv41_step_filters(uint32_t step_ends) {
    return dsv41_sampling_mode(step_ends) & TT_DSV41_SAMPLING_FILTERS;
}
// A launch's steps' kinds' sampling modes as one: what a kind's steps serve of its request lines (their cut words
// under the test rounds, their edits).
static uint32_t dsv41_launch_sampling(uint32_t step_ends) {
    static_assert(TT_DSV41_STEP_KINDS == 2u);
    return step_ends & TT_DSV41_STEP_LOOP ? dsv41_kind_sampling(0u) | dsv41_kind_sampling(1u) : TT_DSV41_SAMPLING_PLAIN;
}

// The token the stream of row `r` of a half's users' lines `users` drafted for the position the row samples: its
// stream's next row's, dsv41_sample_none's for a stream's last row. A half's users are whole pairs from an even
// block user.
static uint32_t head_row_draft(const volatile TtDsv41UserLine *users, uint32_t user_rows, uint32_t r) {
    const uint32_t u = r / user_rows;
#if TT_DSV41_LOWLAT
    const uint32_t first = dsv41_job_pairs ? u & ~1u : u, next = r - first * user_rows + 1u;
    if (next >= dsv41_stream_accept_rows(dsv41_job_pairs, user_rows)) {
        return dsv41_sample_none.token;
    }
    return dsv41_job_pairs ? dsv41_pair_token(&users[first], user_rows, next) : users[u].token[next];
#else
    const uint32_t next = r % user_rows + 1u;
    return next < user_rows ? users[u].token[next] : dsv41_sample_none.token;
#endif
}

// The last part's holder's rows' drafts ahead of their edits, from its stage of its half's users' lines: each row's
// line's position and its draft (head_row_draft) in the row's first entry of the holder's line, where head_row_edits
// reads them for a near tie's entry before the row's entries lie there.
static void head_row_drafts(const volatile TtDsv41UserLine *users, uint32_t rows, uint32_t user_rows) {
    volatile TtDsv41Sample *line = (volatile TtDsv41Sample *)TT_DSV41_HEAD_EDIT_LINE_ADDR;
    for (uint32_t r = 0; r < rows; ++r) {
        line[r * TT_DSV41_ROW_EDITS].value = users[r / user_rows].position;
        line[r * TT_DSV41_ROW_EDITS].token = head_row_draft(users, user_rows, r);
    }
}

// The last part's holder's rows' edits in a step whose rows take them (dsv41.h, TT_DSV41_HEAD_EDIT_LINE_ADDR), its
// rows' keys made: its half's users' request lines pulled over its stage of their lines, and each user's entries
// into each of its rows of the holder's line, an entry past the user's count no token's and a near tie's the row's
// own (dsv41_near_row, of the row's position and draft as head_row_drafts left them), its value the gap until
// head_row_table has the row's scale.
static void head_row_edits(const volatile TtDsv41MoeJob &job, uint32_t h) {
    const uint32_t rows = dsv41_job_shape.half_rows, user_rows = job.user_rows;
    head_owners_pull(job, h, TT_DSV41_OWNER_REQUESTS_ADDR, sizeof(TtDsv41UserRequest));
    const volatile TtDsv41UserRequest *requests = (const volatile TtDsv41UserRequest *)TT_DSV41_HEAD_USERS_ADDR;
    volatile TtDsv41Sample *line = (volatile TtDsv41Sample *)TT_DSV41_HEAD_EDIT_LINE_ADDR;
    for (uint32_t r = 0; r < rows; ++r, line += TT_DSV41_ROW_EDITS) {
        const volatile TtDsv41UserRequest &request = requests[r / user_rows];
        const uint32_t position = line[0].value, draft = line[0].token;
        for (uint32_t e = 0; e < TT_DSV41_ROW_EDITS; ++e) {
            const TtDsv41Sample asked{request.edit[e].value, request.edit[e].token};
            const TtDsv41Sample entry = e >= request.edits                 ? dsv41_sample_none
                                        : asked.token & TT_DSV41_EDIT_NEAR ? dsv41_near_row(asked, position, draft)
                                                                           : asked;
            line[e].value = entry.value;
            line[e].token = entry.token;
        }
    }
    settle((uint32_t)&line[-1].token);
}

// The last part's holder's rows' near ties' entries once its rows' scales are in its line: each one's gap over its
// row's scale, the logits' unit.
static void head_row_nears(uint32_t rows) {
    const volatile TtDsv41HeadRow *table = (const volatile TtDsv41HeadRow *)TT_DSV41_HEAD_LINE_ADDR;
    volatile TtDsv41Sample *line = (volatile TtDsv41Sample *)TT_DSV41_HEAD_EDIT_LINE_ADDR;
    for (uint32_t i = 0; i < rows * TT_DSV41_ROW_EDITS; ++i) {
        if (!dsv41_near_entry(line[i].token)) {
            continue;
        }
        const float scale = std::bit_cast<float>(table[i / TT_DSV41_ROW_EDITS].scale);
        line[i].value = std::bit_cast<uint32_t>(std::bit_cast<float>(line[i].value) * rv32f_recip_approx(scale));
    }
    settle((uint32_t)&line[rows * TT_DSV41_ROW_EDITS - 1u].token);
}

// The last part's holder's rows' sampling state ahead of their scales, from its half's users' lines (head_users_pull):
// into each row's line the noise key of the position of the token the row samples, and for its tau
// TT_DSV41_SAMPLE_LN2 max(T, TT_DSV41_SAMPLE_MIN_TEMPERATURE), 0 for a greedy user, which head_row_table divides by
// the row's scale. In a step whose rows take their edits, those follow (head_row_edits).
static void head_row_keys(const volatile TtDsv41MoeJob &job, uint32_t h) {
    const uint32_t rows = dsv41_job_shape.half_rows, user_rows = job.user_rows;
    head_users_pull(job, h);
    const volatile TtDsv41UserLine *users = (const volatile TtDsv41UserLine *)TT_DSV41_HEAD_USERS_ADDR;
    volatile TtDsv41HeadRow *line = (volatile TtDsv41HeadRow *)TT_DSV41_HEAD_LINE_ADDR;
    for (uint32_t u = 0; u < rows / user_rows; ++u, line += user_rows) {
        const float t = std::bit_cast<float>(users[u].temperature);
        const float floored = t < TT_DSV41_SAMPLE_MIN_TEMPERATURE ? TT_DSV41_SAMPLE_MIN_TEMPERATURE : t;
        const uint32_t tau = t == 0.0f ? 0u : std::bit_cast<uint32_t>(TT_DSV41_SAMPLE_LN2 * floored);
        const uint32_t position = users[u].position;
        const uint64_t seed = users[u].seed;
        for (uint32_t j = 0; j < user_rows; ++j) {
            const TtDsv41NoiseKey key = dsv41_noise_key(seed, position + 1u + j);
            line[j].tau = tau;
            line[j].k0 = key.k0;
            line[j].k1 = key.k1;
        }
    }
    if (dsv41_step_edits(job.step_ends)) {
        head_row_drafts(users, rows, user_rows);
        head_row_edits(job, h);
    }
}

// The last part's holder's rows of the row table, their keys in its line (head_row_keys): each row's 8 places' sums of
// squares from the router tiles' lines of the end's x_attn pieces, the row's norm scale from them into the line, a
// sampled row's tau over that scale, and the line to every member's table; then, in a step whose rows take their
// edits, its line of them to every member's (head_row_edits).
static void head_row_table(const volatile TtDsv41MoeJob &job, uint32_t h) {
    const uint32_t rows = dsv41_job_shape.half_rows, first = dsv41_half_first(dsv41_job_shape.block_rows, h);
    const uint32_t bytes = rows * 4u;
    for (uint32_t q = 0; q < TT_DSV41_BLOCK_CHIPS; ++q) {
        mvmul_read_strip(DramRef{job.router_coord[q], 0u}, TT_DSV41_ROUTER_ATTN_SQUARES_ADDR + first * 4u, bytes,
                         TT_DSV41_HEAD_SQUARES_ADDR + q * bytes, DSV41_SHARED_POLL_ID);
    }
    noc_wait_reads(NOC0_BASE, DSV41_SHARED_POLL_ID);
    FENCE();
    volatile TtDsv41HeadRow *line = (volatile TtDsv41HeadRow *)TT_DSV41_HEAD_LINE_ADDR;
    for (uint32_t r = 0; r < rows; ++r) {
        const float scale = dsv41_places_scale(TT_DSV41_HEAD_SQUARES_ADDR + 4u * r, bytes);
        const uint32_t tau = line[r].tau;
        line[r].scale = std::bit_cast<uint32_t>(scale);
        line[r].tau = tau ? std::bit_cast<uint32_t>(std::bit_cast<float>(tau) * rv32f_recip_approx(scale)) : 0u;
    }
    settle((uint32_t)&line[rows - 1u].tau);
    head_cast(TT_DSV41_HEAD_TABLE_ADDR + first * uint32_t(sizeof(TtDsv41HeadRow)), TT_DSV41_HEAD_LINE_ADDR,
              rows * uint32_t(sizeof(TtDsv41HeadRow)));
    if (dsv41_step_edits(job.step_ends)) {
        head_row_nears(rows);
        head_cast(TT_DSV41_HEAD_EDITS_ADDR + first * uint32_t(sizeof(TtDsv41EditRow)), TT_DSV41_HEAD_EDIT_LINE_ADDR,
                  rows * uint32_t(sizeof(TtDsv41EditRow)));
    }
}

// Holder `holder`'s users' slices of their markov.embed rows of turn `turn`'s tokens, their lines' token `turn` (its
// stage of the lines, head_users_pull: the anchor, then the draft of the row before): its share's K chunks' values
// (dsv41_markov_holder_chunk), asked of the chip's DRAM into its spans' area (dsv41_markov_embed_stage), which its
// part's cast has left, through its endpoint of a token's channel. A staged id reads the pad's row
// (dsv41_markov_token); any other token past the vocabulary fails TT_EP32_ERROR_JOB.
static void markov_embed_reads(uint32_t holder, uint32_t turn) {
    constexpr uint32_t slice = TT_DSV41_MARKOV_EMBED_SLICE_BYTES;
    const uint32_t stage = dsv41_markov_embed_stage(dsv41_job_shape.block_rows);
    const uint32_t at = dsv41_markov_holder_chunk(holder % TT_DSV41_BLOCK_CHIPS) * TT_MVMUL_TILE_DIM * 2u;
    const volatile TtDsv41UserLine *users = (const volatile TtDsv41UserLine *)TT_DSV41_HEAD_USERS_ADDR;
    for (uint32_t u = 0; u < dsv41_job_shape.half_rows / TT_DSV41_MARKOV_USER_ROWS; ++u) {
#if TT_DSV41_LOWLAT
        // A half's users are whole pairs from an even block user.
        const uint32_t row = dsv41_turn_row(dsv41_job_pairs, TT_DSV41_MARKOV_USER_ROWS, u, turn);
        if (row == TT_DSV41_NO_TURN_ROW) {
            continue;
        }
        uint32_t token = users[u].token[row];
#else
        uint32_t token = users[u].token[turn];
#endif
        token = dsv41_markov_token(token);
        if (token >= dsv41_dram_vocab) {
            ep32_fail(TT_EP32_ERROR_JOB);
            token = 0u;
        }
        const uint32_t coord = tt_bh_dram_coord(dsv41_dram_embedding_channel(token), holder % TT_BH_DRAM_ENDPOINTS);
        mvmul_read_strip(DramRef{coord, uint32_t(dsv41_dram_markov_embed_addr(token))}, at, slice, stage + u * slice,
                         DSV41_SHARED_POLL_ID);
    }
}

// Holder (h, q)'s share of its half's Markov x of turn `turn` (dsv41.h, dsv41_markov_flag) from its users' slices in
// their stage and the member's row table's scales, its own passes' packs out and TRISC2 halted: each user's row of the
// turn is its embed row's values times the row's inverse scale, RV32F products, a K chunk's as the turn's row of a
// block of the user's FP32 rows in the stage (the other rows zero), unpacked to Dst in a section's order
// ([chunk][row]) and packed BFP8: the last part's holder's where its chunks lie in the half's first section in its
// spans' area, another's as its piece.
static void markov_share(uint32_t h, uint32_t q, uint32_t turn) {
    constexpr uint32_t user_rows = TT_DSV41_MARKOV_USER_ROWS, chunks = TT_DSV41_MARKOV_HOLDER_CHUNKS;
    const uint32_t rows = dsv41_job_shape.half_rows, block_rows = dsv41_job_shape.block_rows;
    const bool last = q + 1u == TT_DSV41_LOGITS_PARTS;
    const volatile TtDsv41HeadRow *table =
        (const volatile TtDsv41HeadRow *)TT_DSV41_HEAD_TABLE_ADDR + dsv41_half_first(block_rows, h);
    const volatile uint16_t *values = (const volatile uint16_t *)dsv41_markov_embed_stage(block_rows);
    volatile uint32_t *stage = (volatile uint32_t *)dsv41_markov_stage(block_rows);
    for (uint32_t i = 0; i < TT_DSV41_MARKOV_STAGE_BYTES / 4u; ++i) {
        stage[i] = 0u;
    }
    FENCE();
    // BRISC's words for its own unpacks and packs, behind the pass before by words: TRISC2 is in reset (logits_end,
    // after its mailbox word behind its own wait on the packer), and TRISC1 is past its MVMULs, turn 0's by that
    // word (a load's packs follow its count behind the matrix unit's wait), a later turn's by the sampling's idle
    // PCBuf (sample_pass) with BRISC's own wait behind its last window's unpacks (sample_lay_next).
    setup_f32_sfpu<DataFormat::BF16>();
    pack_bfp8_config((last ? TT_DSV41_MARKOV_SECTION_CHUNKS : chunks) * rows * TT_MVMUL_TILE_DIM);
    pack_source_y_stride(32u);
    set_base_cfg(L1Base::Unpack0, (uint32_t)stage);
    set_base_cfg(L1Base::Pack, last ? TT_DSV41_MOE_HOLDER_SPANS_ADDR : dsv41_markov_piece(block_rows));
#if TT_DSV41_LOWLAT
    // The stage's row the user before filled, zeroed again where this user's turn's row is another or none, and the
    // last word stored.
    uint32_t filled = TT_DSV41_NO_TURN_ROW;
    volatile uint32_t *stored = stage + TT_DSV41_MARKOV_STAGE_BYTES / 4u - 1u;
#endif
    for (uint32_t u = 0; u < rows / user_rows; ++u, values += chunks * TT_MVMUL_TILE_DIM) {
#if TT_DSV41_LOWLAT
        const uint32_t at = dsv41_turn_row(dsv41_job_pairs, user_rows, u, turn);
#else
        const float inverse = rv32f_recip_approx(std::bit_cast<float>(table[u * user_rows + turn].scale));
#endif
        // The unpacker has read the user before's blocks.
        wait_tensix(WAIT_UNPACK0);
#if TT_DSV41_LOWLAT
        for (uint32_t c = 0; filled != TT_DSV41_NO_TURN_ROW && filled != at && c < chunks; ++c) {
            volatile uint32_t *row = stage + (c * user_rows + filled) * TT_MVMUL_TILE_DIM;
#else
        for (uint32_t c = 0; c < chunks; ++c) {
            volatile uint32_t *row = stage + (c * user_rows + turn) * TT_MVMUL_TILE_DIM;
#endif
            for (uint32_t k = 0; k < TT_MVMUL_TILE_DIM; ++k) {
#if TT_DSV41_LOWLAT
                row[k] = 0u;
            }
            stored = row + TT_MVMUL_TILE_DIM - 1u;
        }
        const float inverse = at == TT_DSV41_NO_TURN_ROW
                                  ? 0.0f
                                  : rv32f_recip_approx(std::bit_cast<float>(table[u * user_rows + at].scale));
        for (uint32_t c = 0; at != TT_DSV41_NO_TURN_ROW && c < chunks; ++c) {
            volatile uint32_t *row = stage + (c * user_rows + at) * TT_MVMUL_TILE_DIM;
            for (uint32_t k = 0; k < TT_MVMUL_TILE_DIM; ++k) {
#endif
                row[k] = std::bit_cast<uint32_t>(
                    std::bit_cast<float>(uint32_t(values[c * TT_MVMUL_TILE_DIM + k]) << 16) * inverse);
            }
#if TT_DSV41_LOWLAT
            stored = row + TT_MVMUL_TILE_DIM - 1u;
#endif
        }
#if TT_DSV41_LOWLAT
        filled = at;
        settle((uint32_t)stored);
#else
        settle((uint32_t)&stage[((chunks - 1u) * user_rows + turn + 1u) * TT_MVMUL_TILE_DIM - 1u]);
#endif
        for (uint32_t c = 0; c < chunks; ++c) {
            unpack_f32_to_dst_blocks(c, 1u, c * rows + u * user_rows);
        }
    }
    TTI_STALLWAIT(STALL_PACK, WAIT_UNPACK0);
    pack_dst_quads(0u, chunks * rows);
    wait_tensix(WAIT_PACK);
    pack_source_y_stride(0u);
    tensix_instruction(TT_OP_SETADC(1u, 0u, 2u, 0u));
    pack_config(true, true, false);
    FENCE();
}

// Holder (h, q)'s piece of the turn of nonce `nonce`, not the last part's holder's, into its chunks' place in the
// half's sections at the last part's holder, exponents then datums, and then the nonce from its holder's word into
// its flag there.
static void markov_send(uint32_t h, uint32_t q, uint32_t nonce) {
    constexpr uint32_t section = TT_DSV41_MARKOV_SECTION_CHUNKS;
    const uint32_t rows = dsv41_job_shape.half_rows, block_rows = dsv41_job_shape.block_rows;
    const uint32_t chunk = dsv41_markov_holder_chunk(q), c = chunk % section;
    const uint32_t piece = dsv41_markov_piece(block_rows), exps = TT_DSV41_MARKOV_HOLDER_CHUNKS * rows;
    const uint32_t at = TT_DSV41_MOE_HOLDER_SPANS_ADDR + chunk / section * dsv41_markov_x_section_bytes(block_rows);
    const uint32_t local = noc_local_coord(NOC0_BASE);
    const uint32_t to = dsv41_holders(TT_DSV41_SHARED_QKV, h)[TT_DSV41_LOGITS_PARTS - 1u];
    noc_write_ordered(NOC0_BASE, local, to, at + dsv41_section_exps_at(c, rows), piece, exps, DSV41_SHARED_WRITE_ID);
    noc_write_ordered(NOC0_BASE, local, to, at + dsv41_section_datums_at(section, c, rows), piece + exps,
                      exps * TT_MVMUL_TILE_DIM, DSV41_SHARED_WRITE_ID);
    store_settled(dsv41_shared_word(TT_DSV41_SHARED_ATTN_HOLDER), nonce);
    noc_write_ordered(NOC0_BASE, local, to, dsv41_markov_helper_flag(q), dsv41_shared_word(TT_DSV41_SHARED_ATTN_HOLDER),
                      16u, DSV41_SHARED_WRITE_ID);
}

// A member's attention holder job in the head: holder (h, q) of the chip, at `step` (TT_DSV41_HEAD_HOLDER_*); `turn`
// is the turn of a draft step's Markov head whose share of the x it makes next, `made` once that share is packed.
struct HeadHolder {
    uint32_t index, step, turn;
    bool polling, made;
    // A verify step with test rounds: the last part's holder goes on to them, `turn` its round.
    bool rounds;
};

// A draft step's last part's holder's helpers' flags (dsv41.h, dsv41_markov_helper_flag) zeroed ahead of its own
// part's cast, so that one an earlier step or launch left shows no turn of this step's.
static void markov_helpers_clear() {
    for (uint32_t q = 0; q + 1u < TT_DSV41_LOGITS_PARTS; ++q) {
        PHYS_WR32(dsv41_markov_helper_flag(q), 0u);
    }
    settle(dsv41_markov_helper_flag(TT_DSV41_LOGITS_PARTS - 2u));
}

// The holder's work of the head as far as it goes without waiting: once its router tile has relayed the end's x of
// `layer`, its half's spans of its place pulled (and, the last part's, its rows' keys made, ahead of its wait for the
// count); once every one of the chip's `members` members has counted the part
// its x slot holds (and, the last part's, once every router tile has relayed, its row table cast), its spans cast into
// the slot and then its flag. The first parts' holders wait for every member to be in the head instead. `stamps` are
// the member's of the head.
static void head_hold(const volatile TtDsv41MoeJob &job, HeadHolder &s, uint32_t layer, uint32_t members,
                      volatile uint32_t *stamps) {
    if (s.step == TT_DSV41_HEAD_HOLDER_NONE || s.step >= TT_DSV41_HEAD_HOLDER_DONE) {
        return;
    }
    const uint32_t h = s.index / TT_DSV41_BLOCK_CHIPS, q = s.index % TT_DSV41_BLOCK_CHIPS;
    volatile uint32_t *state = (volatile uint32_t *)TT_DSV41_HEAD_STATE_ADDR,
                      *holder = stamps + TT_DSV41_HEAD_STAMP_HOLDER;
    if (s.step == TT_DSV41_HEAD_HOLDER_RELAY) {
        if (!dsv41_words_ready(
                1u, 1u, [&](uint32_t) { return uint32_t(job.router_coord[q]); }, TT_DSV41_ROUTER_ATTN_DONE_ADDR,
                TT_DSV41_MOE_SHARED_STAGE_ADDR, DSV41_SHARED_POLL_ID, layer, s.polling)) {
            return;
        }
        holder[0] = wall_clock();
        dsv41_shared_hold(job, TT_DSV41_SHARED_ATTN_HOLDER, s.index, layer);
        holder[1] = wall_clock();
        if (q + 1u == TT_DSV41_LOGITS_PARTS) {
            head_row_keys(job, h);
        }
        s.step = TT_DSV41_HEAD_HOLDER_COUNT;
        state[1] = s.step;
    }
    if (s.step == TT_DSV41_HEAD_HOLDER_COUNT) {
        const uint32_t count = q >= TT_DSV41_HEAD_X_SLOTS ? dsv41_router_head_part(q - TT_DSV41_HEAD_X_SLOTS)
                                                          : TT_DSV41_ROUTER_HEAD_IN_ADDR;
        if (!dsv41_words_ready(
                1u, 1u, [&](uint32_t) { return uint32_t(job.router_coord[0]); }, count, TT_DSV41_MOE_SHARED_STAGE_ADDR,
                DSV41_SHARED_POLL_ID, members * (dsv41_head_relays_before(job) + 1u), s.polling)) {
            return;
        }
        s.step = q + 1u == TT_DSV41_LOGITS_PARTS ? TT_DSV41_HEAD_HOLDER_TABLE : TT_DSV41_HEAD_HOLDER_CAST;
        state[1] = s.step;
    }
    if (s.step == TT_DSV41_HEAD_HOLDER_TABLE) {
        if (!dsv41_words_ready(
                TT_DSV41_BLOCK_CHIPS, 1u, [&](uint32_t p) { return uint32_t(job.router_coord[p]); },
                TT_DSV41_ROUTER_ATTN_DONE_ADDR, TT_DSV41_MOE_SHARED_STAGE_ADDR, DSV41_SHARED_POLL_ID, layer,
                s.polling)) {
            return;
        }
        stamps[TT_DSV41_HEAD_STAMP_TABLE] = wall_clock();
        head_row_table(job, h);
        if (dsv41_job_draft) {
            markov_helpers_clear();
        }
        state[1] = TT_DSV41_HEAD_HOLDER_CAST;
    }
    holder[2] = wall_clock();
    const uint32_t x_bytes = dsv41_logits_x_section_bytes(dsv41_job_shape.block_rows);
    head_cast(dsv41_head_x(q % TT_DSV41_HEAD_X_SLOTS) + 2u * h * x_bytes, TT_DSV41_MOE_HOLDER_SPANS_ADDR, 2u * x_bytes);
    head_cast(dsv41_head_flag(q, h), dsv41_shared_word(TT_DSV41_SHARED_ATTN_HOLDER), 16u);
    holder[3] = wall_clock();
    s.step = s.rounds && q + 1u == TT_DSV41_LOGITS_PARTS ? TT_DSV41_HEAD_HOLDER_ROUND : TT_DSV41_HEAD_HOLDER_DONE;
    // The last part's holder pulled its users' lines for its rows' keys.
    if (dsv41_job_draft && q + 1u != TT_DSV41_LOGITS_PARTS) {
        head_users_pull(job, h);
    }
    if (dsv41_job_draft) {
        markov_embed_reads(s.index, 0u);
        stamps[TT_DSV41_HEAD_STAMP_MARKOV_HOLDER] = wall_clock();
        s.step = TT_DSV41_HEAD_HOLDER_MARKOV;
    }
    state[1] = s.step;
}

// The last part's holder's half's Markov x, every holder's share in its sections, cast into x slot 0, then the turn's
// nonce `nonce` from its holder's word into the half's flag.
static void markov_cast(uint32_t h, uint32_t nonce) {
    const uint32_t x_bytes = dsv41_markov_x_section_bytes(dsv41_job_shape.block_rows);
    head_cast(dsv41_head_x(0u) + 2u * h * x_bytes, TT_DSV41_MOE_HOLDER_SPANS_ADDR, 2u * x_bytes);
    store_settled(dsv41_shared_word(TT_DSV41_SHARED_ATTN_HOLDER), nonce);
    head_cast(dsv41_markov_flag(h), dsv41_shared_word(TT_DSV41_SHARED_ATTN_HOLDER), 16u);
}

// Whether a holder may make its share of turn `turn`'s x. Turn 0's: its users' embed slices, asked for at its part's
// cast, are awaited here. A later turn's, as far as it knows without waiting: both of the chip's column owners' turn
// words show the turn's nonce `nonce`, so its users' lines hold the turn's tokens and every member of the block is
// done with the turn before's x.
static bool markov_share_ready(const volatile TtDsv41MoeJob &job, HeadHolder &s, uint32_t turn, uint32_t nonce) {
    if (turn == 0u) {
        noc_wait_reads(NOC0_BASE, DSV41_SHARED_POLL_ID);
        FENCE();
        return true;
    }
    return dsv41_words_poll(
        TT_DSV41_CHIP_OWNERS, 1u, [&](uint32_t o) { return uint32_t(job.owner_coord[o]); },
        TT_DSV41_OWNER_HEAD_TURN_ADDR, TT_DSV41_MOE_SHARED_STAGE_ADDR, DSV41_SHARED_POLL_ID, s.polling,
        [&](uint32_t word) { return word == nonce; });
}

// Whether the last part's holder may cast turn `turn`'s x, as far as it knows without waiting: every other holder's
// flag here shows the turn's nonce `nonce`, its share in the sections, and, turn 0's, every one of the chip's
// `members` members has counted the part x slot 0 held.
static bool markov_cast_ready(const volatile TtDsv41MoeJob &job, HeadHolder &s, uint32_t turn, uint32_t nonce,
                              uint32_t members) {
    for (uint32_t q = 0; q + 1u < TT_DSV41_LOGITS_PARTS; ++q) {
        if (poll_word(dsv41_markov_helper_flag(q)) != nonce) {
            return false;
        }
    }
    return turn != 0u ||
           dsv41_words_ready(
               1u, 1u, [&](uint32_t) { return uint32_t(job.router_coord[0]); },
               dsv41_router_head_part(TT_DSV41_LOGITS_PARTS - TT_DSV41_HEAD_X_SLOTS), TT_DSV41_MOE_SHARED_STAGE_ADDR,
               DSV41_SHARED_POLL_ID, members * (dsv41_head_relays_before(job) + 1u), s.polling);
}

// A holder's share of its half's Markov x for turn `turn` of nonce `nonce` (dsv41.h, dsv41_markov_flag), the member's
// own packs and sampling of the turns before done, as far as it goes without waiting for a word another tile has yet
// to write: once it may (markov_share_ready), a later turn's users' lines pulled again and their embed slices read,
// then its share made (markov_share) and sent (markov_send); the last part's holder's, once it may
// (markov_cast_ready), the sections cast with the half's flag (markov_cast). Its own reads it does wait for (its
// users' lines at the chip's column owners, their slices in the chip's DRAM), the member's ring pump held that long.
// The turn after is its next, or it is done.
static void head_markov_hold(const volatile TtDsv41MoeJob &job, HeadHolder &s, uint32_t turn, uint32_t nonce,
                             uint32_t members, volatile uint32_t *stamps) {
    const bool first = s.step == TT_DSV41_HEAD_HOLDER_MARKOV && turn == 0u;
    if (!first && (s.step != TT_DSV41_HEAD_HOLDER_TURN || s.turn != turn)) {
        return;
    }
    const uint32_t h = s.index / TT_DSV41_BLOCK_CHIPS, q = s.index % TT_DSV41_BLOCK_CHIPS;
#if TT_DSV41_LOWLAT
    volatile uint32_t *mine = stamps + TT_DSV41_HEAD_STAMP_MARKOV + dsv41_turn_stamp(turn) * TT_DSV41_HEAD_STAMP_TURN;
#else
    volatile uint32_t *mine = stamps + TT_DSV41_HEAD_STAMP_MARKOV + turn * TT_DSV41_HEAD_STAMP_TURN;
#endif
    volatile uint32_t *holder = mine + TT_DSV41_HEAD_STAMP_MARKOV_HOLDER - TT_DSV41_HEAD_STAMP_MARKOV;
    if (!s.made && !markov_share_ready(job, s, turn, nonce)) {
        return;
    }
    if (!s.made && turn) {
        head_users_pull(job, h);
        markov_embed_reads(s.index, turn);
        holder[0] = wall_clock();
        noc_wait_reads(NOC0_BASE, DSV41_SHARED_POLL_ID);
        FENCE();
    }
    if (!s.made) {
        holder[1] = wall_clock();
        markov_share(h, q, turn);
        holder[2] = wall_clock();
        s.made = true;
    }
    const bool last = q + 1u == TT_DSV41_LOGITS_PARTS;
    if (last && !markov_cast_ready(job, s, turn, nonce, members)) {
        return;
    }
    mine[TT_DSV41_HEAD_STAMP_TURN_SHARES] = wall_clock();
    if (last) {
        markov_cast(h, nonce);
    } else {
        markov_send(h, q, nonce);
    }
    holder[3] = wall_clock();
    s.made = false;
    s.turn = turn + 1u;
#if TT_DSV41_LOWLAT
    s.step = s.turn == dsv41_turns_run(dsv41_job_pairs) ? TT_DSV41_HEAD_HOLDER_DONE : TT_DSV41_HEAD_HOLDER_TURN;
#else
    s.step = s.turn == TT_DSV41_MARKOV_TURNS_RUN ? TT_DSV41_HEAD_HOLDER_DONE : TT_DSV41_HEAD_HOLDER_TURN;
#endif
    *((volatile uint32_t *)TT_DSV41_HEAD_STATE_ADDR + 1u) = s.step;
}

// The last part's holder's work of test round `round` of nonce `nonce` (dsv41.h, dsv41_head_round_flag), as far as
// it goes without waiting for a word another tile has yet to write: once both of the chip's column owners' round
// words show the nonce, its half's rows' rounds pulled from them into its users' stage, each row's rtau made of the
// row's tau in its line (the firmware's approximate reciprocal; none for a row read greedy), the rows cast into
// every member's table and then the nonce into the half's flag. The round after is its next, or it is done.
static void head_round_hold(const volatile TtDsv41MoeJob &job, HeadHolder &s, uint32_t round, uint32_t nonce) {
    constexpr uint32_t row_bytes = sizeof(TtDsv41FilterRow);
    if (s.step != TT_DSV41_HEAD_HOLDER_ROUND || s.turn != round) {
        return;
    }
    if (!dsv41_words_poll(
            TT_DSV41_CHIP_OWNERS, 1u, [&](uint32_t o) { return uint32_t(job.owner_coord[o]); },
            TT_DSV41_OWNER_FILTER_ROUND_ADDR, TT_DSV41_MOE_SHARED_STAGE_ADDR, DSV41_SHARED_POLL_ID, s.polling,
            [&](uint32_t word) { return word == nonce; })) {
        return;
    }
    const uint32_t h = s.index / TT_DSV41_BLOCK_CHIPS, rows = dsv41_job_shape.half_rows;
    head_owners_pull(job, h, TT_DSV41_OWNER_FILTER_ROWS_ADDR, job.user_rows * row_bytes);
    volatile TtDsv41FilterRow *stage = (volatile TtDsv41FilterRow *)TT_DSV41_HEAD_USERS_ADDR;
    const volatile TtDsv41HeadRow *line = (const volatile TtDsv41HeadRow *)TT_DSV41_HEAD_LINE_ADDR;
    for (uint32_t r = 0; r < rows; ++r) {
        const uint32_t tau = line[r].tau;
        const bool plain = stage[r].greedy != 0u || tau == 0u;
        stage[r].rtau = plain ? 0u : std::bit_cast<uint32_t>(rv32f_recip_approx(std::bit_cast<float>(tau)));
    }
    settle((uint32_t)&stage[rows - 1u].rtau);
    head_cast(TT_DSV41_HEAD_ROUNDS_ADDR + dsv41_half_first(dsv41_job_shape.block_rows, h) * row_bytes,
              TT_DSV41_HEAD_USERS_ADDR, rows * row_bytes);
    store_settled(dsv41_shared_word(TT_DSV41_SHARED_ATTN_HOLDER), nonce);
    head_cast(dsv41_head_round_flag(h), dsv41_shared_word(TT_DSV41_SHARED_ATTN_HOLDER), TT_EP32_FLAG_STRIDE);
    s.turn = round + 1u;
    s.step = s.turn == TT_DSV41_FILTER_ROUNDS ? TT_DSV41_HEAD_HOLDER_DONE : TT_DSV41_HEAD_HOLDER_ROUND;
    *((volatile uint32_t *)TT_DSV41_HEAD_STATE_ADDR + 1u) = s.step;
}

// The member counted at router tile 0's word `count`. The returned count is not read.
static void head_count(const volatile TtDsv41MoeJob &job, uint32_t count) {
    noc_atomic_increment(NOC0_BASE, noc_local_coord(NOC0_BASE), job.router_coord[0], count,
                         TT_DSV41_MOE_READY_RESULT_ADDR, DSV41_SHARED_WRITE_ID);
}

// The member's share of the head for its ring (TT_DSV41_HEAD_MEMBER_ADDR, the host's): its record, the launch's
// format and its weight sections after the passes' strips. False for a record that is neither a share nor none.
static bool dsv41_head_ring(const volatile TtDsv41MoeJob &job, ByteRing &r) {
    const volatile TtDsv41HeadMember &m = *(const volatile TtDsv41HeadMember *)TT_DSV41_HEAD_MEMBER_ADDR;
    r.share = {m.tiles, m.lanes, m.first, {}};
    for (uint32_t i = 0; i < TT_BH_DRAM_CHANNELS; ++i) {
        r.share.lane[i] = m.lane[i];
    }
    r.head_format = job.step_ends & TT_DSV41_STEP_HEAD_BFP8 ? TT_EP32_WEIGHTS_BFP8 : TT_EP32_WEIGHTS_BF16;
    // The head's stamps take the profile's row after the end's pass's, a draft step's turns' the two after it.
    if (job.passes - 1u + dsv41_head_stamp_rows(dsv41_job_draft) >= TT_DSV41_MOE_PROFILE_PASSES ||
        !dsv41_head_team_fits(job.members, dsv41_job_shape.block_rows)) {
        return false;
    }
    // A step's sampling mode is one this image runs: the test rounds are a verify step's, a round a layer nonce.
    const uint32_t mode = dsv41_sampling_mode(job.step_ends);
    if (!dsv41_sampling_served(mode, dsv41_job_draft) ||
        ((mode & TT_DSV41_SAMPLING_FILTERS) && !dsv41_filter_rounds_fit(job.passes))) {
        return false;
    }
    // A draft step's Markov part: every member has a share, a user's rows are an FP32 block's, and each turn has a
    // layer nonce.
    if (dsv41_job_draft &&
        (r.share.tiles == 0u || job.user_rows != TT_DSV41_MARKOV_USER_ROWS || !dsv41_draft_turns_fit(job.passes))) {
        return false;
    }
    if (r.share.tiles == 0u) {
        return true;
    }
    if (!dsv41_head_member_ok(r.share) || dsv41_job_shape.block_rows % TT_DSV41_SAMPLE_WINDOW_ROWS != 0u) {
        return false;
    }
    r.head_bytes = dsv41_logits_w_section_bytes(r.head_format, dsv41_logits_bank_tiles(r.share.tiles));
    r.head_sections = TT_DSV41_LOGITS_PARTS * dsv41_logits_banks(r.share.tiles);
    if (dsv41_job_draft) {
        r.markov_bytes = logits_markov.chunks * dsv41_logits_bank_tiles(r.share.tiles) * TT_MVMUL_BF16_A_TILE_BYTES;
        r.markov_sections = dsv41_logits_banks(r.share.tiles);
    }
    return r.head_bytes <= job.ring_bytes[0];
}

// The head's TRISC2 (the member's TtDsv41MoeJob from BRISC's mailbox): the pass's packs onto the member's logits, then
// BRISC told.
template<LogitsPass pass> static void head_trisc2() {
    const volatile TtDsv41MoeJob &job = *(const volatile TtDsv41MoeJob *)mailbox_pop(MAILBOX_BRISC);
    const volatile TtDsv41HeadMember &m = *(const volatile TtDsv41HeadMember *)TT_DSV41_HEAD_MEMBER_ADDR;
    trisc_thread_init();
#if TT_DSV41_LOWLAT
    logits_packs<pass>(dsv41_bench_shape(job.users, job.user_rows, job.bench_wave_rows).block_rows, m.tiles,
                       TT_DSV41_MOE_WINDOW_ADDR);
#else
    logits_packs<pass>(dsv41_step_shape(job.users, job.user_rows).block_rows, m.tiles, TT_DSV41_MOE_WINDOW_ADDR);
#endif
    mailbox_push(MAILBOX_BRISC, job.nonce);
    for (;;) {
    }
}

extern "C" void dsv41_head_trisc2_main() {
    head_trisc2<logits_head>();
}

TT_TRISC_ENTRY(dsv41_head_trisc2_start, dsv41_head_trisc2_main);

extern "C" void dsv41_markov_trisc2_main() {
    head_trisc2<logits_markov>();
}

TT_TRISC_ENTRY(dsv41_markov_trisc2_start, dsv41_markov_trisc2_main);

// The sampling pass over a member's logits of its share `share` (TtDsv41SampleJob's): the row table's rows, a row's
// TtDsv41Sample by block row at TT_DSV41_HEAD_BESTS_ADDR, and the rows' edits where the step's rows take them.
static SamplePass head_sample(const volatile TtDsv41MoeJob &job, const TtDsv41HeadMember &share) {
    const uint32_t tile = job.places[job.chip] % TT_DSV41_BLOCK_CHIPS * dsv41_dram_head_tiles + share.first;
    return {dsv41_job_shape.block_rows,
            share.tiles,
            tile * TT_MVMUL_TILE_DIM,
            TT_DSV41_MOE_WINDOW_ADDR,
            TT_DSV41_HEAD_TABLE_ADDR,
            TT_DSV41_HEAD_WINDOWS_ADDR,
            TT_DSV41_HEAD_LANES_ADDR,
            TT_DSV41_HEAD_BESTS_ADDR,
            dsv41_step_edits(job.step_ends) ? TT_DSV41_HEAD_EDITS_ADDR : 0u};
}

// The member's line of its rows' bests is whole: `layer` in its flag, then {layer, its NoC 0 coordinate} to its team
// (its member's line of TT_DSV41_HEAD_TEAM_FLAGS_ADDR), as dsv41_send_flag casts a pass's.
static void head_line_whole(const volatile TtDsv41MoeJob &job, uint32_t layer) {
    const Dsv41Caster c{NOC1_BASE, NOC_WRITE_BUF, broadcast_id, noc_local_coord(NOC1_BASE)};
    const uint32_t flag = TT_DSV41_HEAD_TEAM_FLAGS_ADDR + job.member * TT_EP32_FLAG_STRIDE;
    settle(TT_DSV41_HEAD_BESTS_ADDR + dsv41_job_shape.block_rows * uint32_t(sizeof(TtDsv41Sample)) - 4u);
    store_settled(TT_DSV41_HEAD_BESTS_FLAG_ADDR, layer);
    PHYS_WR32(flag + 4u, noc_local_coord(NOC0_BASE));
    store_settled(flag, layer);
    dsv41_cast(c, job.rect, job.tiles, flag, flag, TT_EP32_FLAG_STRIDE);
}

// The member's rows' bests once its logits are whole, the pass's first window laid before.
static void head_bests(const SamplePass &pass) {
    sample_begin();
    sample_pass(pass);
    sample_end();
}

// The line of a member with no share: no token's best in any row.
static void head_no_bests() {
    volatile TtDsv41Sample *line = (volatile TtDsv41Sample *)TT_DSV41_HEAD_BESTS_ADDR;
    for (uint32_t row = 0; row < dsv41_job_shape.block_rows; ++row) {
        line[row].value = dsv41_sample_none.value;
        line[row].token = dsv41_sample_none.token;
    }
}

// A row's part at `addr` of L1, and `part` stored there.
static TtDsv41FilterPart filter_part_at(uint32_t addr) {
    const volatile TtDsv41FilterPart &p = *(const volatile TtDsv41FilterPart *)addr;
    return {p.mass, p.whole, p.above, {p.next.value, p.next.token}, p.next_logit};
}
static void filter_part_to(uint32_t addr, const TtDsv41FilterPart &part) {
    volatile TtDsv41FilterPart &p = *(volatile TtDsv41FilterPart *)addr;
    p.mass = part.mass;
    p.whole = part.whole;
    p.above = part.above;
    p.next.value = part.next.value;
    p.next.token = part.next.token;
    p.next_logit = part.next_logit;
}

// `sum` and the `count` parts `stride` bytes apart from `at` as one part (dsv41_filter_part_add).
static TtDsv41FilterPart filter_parts_sum(TtDsv41FilterPart sum, uint32_t at, uint32_t count, uint32_t stride) {
    for (uint32_t i = 0; i < count; ++i, at += stride) {
        dsv41_filter_part_add(sum, filter_part_at(at));
    }
    return sum;
}

// A test round's operands on a member with the share `share`: the sampling pass's, the rounds' table, and its line
// of its rows' parts. Its windows and lanes are the sampling pass's area.
static FilterPass head_filter(const volatile TtDsv41MoeJob &job, const TtDsv41HeadMember &share) {
    const SamplePass s = head_sample(job, share);
    return {s.rows,
            s.tiles,
            s.first_token,
            s.logits,
            s.table,
            TT_DSV41_HEAD_ROUNDS_ADDR,
            TT_DSV41_HEAD_WINDOWS_ADDR,
            TT_DSV41_HEAD_WINDOWS_ADDR + TT_DSV41_FILTER_WINDOWS_BYTES,
            TT_DSV41_HEAD_PARTS_ADDR};
}

// A member's test rounds' flags zeroed (dsv41.h, dsv41_head_round_flag), its logits whole and its rows' bests' line
// not yet: no round's flag is written before every member's line is.
static void head_round_flags_clear() {
    for (uint32_t at = 0; at < TT_DSV41_HEAD_ROUND_FLAGS_BYTES; at += 4u) {
        PHYS_WR32(TT_DSV41_HEAD_ROUND_FLAGS_ADDR + at, 0u);
    }
    settle(TT_DSV41_HEAD_ROUND_FLAGS_ADDR + TT_DSV41_HEAD_ROUND_FLAGS_BYTES - 4u);
}

// The line of a member with no share: no token's part in any row.
static void head_no_parts() {
    for (uint32_t row = 0; row < dsv41_job_shape.block_rows; ++row) {
        filter_part_to(TT_DSV41_HEAD_PARTS_ADDR + row * uint32_t(sizeof(TtDsv41FilterPart)), dsv41_filter_part_none);
    }
}

// {`nonce`, the tile's NoC 0 coordinate} in its flag at `flag`: its line of a round's parts is whole.
static void head_round_flag(uint32_t flag, uint32_t nonce) {
    PHYS_WR32(flag + 4u, noc_local_coord(NOC0_BASE));
    store_settled(flag, nonce);
}

// Into the member's own line of a round's parts, the lines of the `count` tiles whose flags lie from `flags`: each
// pulled from the coordinate its flag names once the flag shows `nonce`, a group at a time through the sampling
// pass's windows and lanes (dsv41_head_parts_group).
static void head_parts_add(uint32_t flags, uint32_t count, uint32_t nonce) {
    constexpr uint32_t part = sizeof(TtDsv41FilterPart);
    const uint32_t rows = dsv41_job_shape.block_rows, bytes = rows * part, group = dsv41_head_parts_group(rows);
    for (uint32_t first = 0; first < count; first += group) {
        const uint32_t pulled = count - first < group ? count - first : group;
        for (uint32_t i = 0; i < pulled; ++i) {
            const uint32_t flag = flags + (first + i) * TT_EP32_FLAG_STRIDE;
            while (poll_word(flag) != nonce) {
            }
            mvmul_read_strip(DramRef{PHYS_RD32(flag + 4u), 0u}, TT_DSV41_HEAD_PARTS_ADDR, bytes,
                             TT_DSV41_HEAD_TEAM_LINES_ADDR + i * bytes, DSV41_SHARED_POLL_ID);
        }
        noc_wait_reads(NOC0_BASE, DSV41_SHARED_POLL_ID);
        FENCE();
        for (uint32_t row = 0; row < rows; ++row) {
            const uint32_t own = TT_DSV41_HEAD_PARTS_ADDR + row * part;
            filter_part_to(
                own, filter_parts_sum(filter_part_at(own), TT_DSV41_HEAD_TEAM_LINES_ADDR + row * part, pulled, bytes));
        }
    }
    settle(TT_DSV41_HEAD_PARTS_ADDR + bytes - 4u);
}

// A test round's merges on a member, its line of the round's parts in L1 (dsv41.h, dsv41_head_round_flag): its flag
// to its team; on its team's last member the team's lines added into its own, then the team's flag to every member;
// on the chip's last team's the other teams' lines added too, then to each of the chip's column owners its column
// rows of the line and the nonce in its flag there, in order.
static void head_round_merges(const volatile TtDsv41MoeJob &job, uint32_t nonce) {
    constexpr uint32_t part = sizeof(TtDsv41FilterPart);
    settle(TT_DSV41_HEAD_PARTS_ADDR + dsv41_job_shape.block_rows * part - 4u);
    if (job.member + 1u != job.members) {
        const Dsv41Caster c{NOC1_BASE, NOC_WRITE_BUF, broadcast_id, noc_local_coord(NOC1_BASE)};
        const uint32_t flag = dsv41_head_round_member_flag(job.member);
        head_round_flag(flag, nonce);
        dsv41_cast(c, job.rect, job.tiles, flag, flag, TT_EP32_FLAG_STRIDE);
        return;
    }
    head_parts_add(dsv41_head_round_member_flag(0u), job.members - 1u, nonce);
    const uint32_t flag = dsv41_head_round_team_flag(job.team);
    head_round_flag(flag, nonce);
    if (job.team + 1u != TT_DSV41_CHIP_EXPERTS) {
        head_cast(flag, flag, TT_EP32_FLAG_STRIDE);
        return;
    }
    head_parts_add(dsv41_head_round_team_flag(0u), TT_DSV41_CHIP_EXPERTS - 1u, nonce);
#if TT_DSV41_LOWLAT
    const uint32_t local = noc_local_coord(NOC0_BASE), owner_bytes = dsv41_job_column_rows(job) * part;
#else
    const uint32_t local = noc_local_coord(NOC0_BASE), owner_bytes = dsv41_owner_column_rows(job.users) * part;
#endif
    for (uint32_t o = 0; o < TT_DSV41_CHIP_OWNERS; ++o) {
        noc_write_ordered(NOC0_BASE, local, job.owner_coord[o], TT_DSV41_OWNER_FILTER_CHIP_ADDR,
                          TT_DSV41_HEAD_PARTS_ADDR + o * owner_bytes, owner_bytes, DSV41_SHARED_WRITE_ID);
        noc_write_ordered(NOC0_BASE, local, job.owner_coord[o], TT_DSV41_OWNER_FILTER_FLAG_ADDR, flag,
                          TT_EP32_FLAG_STRIDE, DSV41_SHARED_WRITE_ID);
    }
}

// A verify step's test rounds on a member, its rows' bests' line merged (dsv41.h, dsv41_head_round_flag): each
// round once every half's flag shows its nonce (its holder's own work of the round meanwhile, head_round_hold), a
// test pass over its logits on the rounds' table, or with no share a line of no token's parts, then the round's
// merges.
template<class Idle>
static void head_rounds(const volatile TtDsv41MoeJob &job, const TtDsv41HeadMember &share, HeadHolder &holder,
                        uint32_t layer, Idle idle) {
    const FilterPass pass = head_filter(job, share);
    for (uint32_t round = 0; round < TT_DSV41_FILTER_ROUNDS; ++round) {
        const uint32_t nonce = tt_nonce_add(layer, 1u + round);
        for (uint32_t h = 0; h < dsv41_job_shape.halves; ++h) {
            while (poll_word(dsv41_head_round_flag(h)) != nonce) {
                idle();
                head_round_hold(job, holder, round, nonce);
            }
        }
        if (share.tiles == 0u) {
            head_no_parts();
        } else {
            filter_lay(pass, 0u);
            sample_begin();
            filter_pass(pass);
            sample_end();
        }
        head_round_merges(job, nonce);
    }
}

// The best (dsv41_sample_better) of `best` and the `count` samples `stride` bytes apart from `at`. A sample of a lower
// value is passed over without its token.
static TtDsv41Sample head_best(TtDsv41Sample best, uint32_t at, uint32_t count, uint32_t stride) {
    int32_t order = dsv41_sample_order(best.value);
    for (uint32_t i = 0; i < count; ++i, at += stride) {
        const uint32_t value = PHYS_RD32(at);
        if (dsv41_sample_order(value) < order) {
            continue;
        }
        const TtDsv41Sample s{value, PHYS_RD32(at + 4u)};
        best = dsv41_sample_better(s, best) ? s : best;
        order = dsv41_sample_order(best.value);
    }
    return best;
}

// The team's last member, its own line whole: each other member's line pulled from the coordinate its flag names once
// the flag shows `layer`, the team's best of each block row, then `layer` in the team's line's flag; then to each of
// the chip's column owners its column rows of the line and that flag, in order (dsv41_owner_head_team). `stamps` take
// its three clocks.
static void head_team(const volatile TtDsv41MoeJob &job, uint32_t layer, volatile uint32_t *stamps) {
    constexpr uint32_t sample = sizeof(TtDsv41Sample);
    const uint32_t rows = dsv41_job_shape.block_rows, others = job.members - 1u, bytes = rows * sample;
    for (uint32_t i = 0; i < others; ++i) {
        const uint32_t flag = TT_DSV41_HEAD_TEAM_FLAGS_ADDR + i * TT_EP32_FLAG_STRIDE;
        while (poll_word(flag) != layer) {
        }
        mvmul_read_strip(DramRef{PHYS_RD32(flag + 4u), 0u}, TT_DSV41_HEAD_BESTS_ADDR, bytes,
                         TT_DSV41_HEAD_TEAM_LINES_ADDR + i * bytes, DSV41_SHARED_POLL_ID);
    }
    stamps[0] = wall_clock();
    noc_wait_reads(NOC0_BASE, DSV41_SHARED_POLL_ID);
    FENCE();
    stamps[1] = wall_clock();
    const volatile TtDsv41Sample *own = (const volatile TtDsv41Sample *)TT_DSV41_HEAD_BESTS_ADDR;
    volatile TtDsv41Sample *team = (volatile TtDsv41Sample *)TT_DSV41_HEAD_TEAM_BESTS_ADDR;
    uint32_t pulled = TT_DSV41_HEAD_TEAM_LINES_ADDR;
    for (uint32_t row = 0; row < rows; ++row, pulled += sample) {
        const TtDsv41Sample best = head_best({own[row].value, own[row].token}, pulled, others, bytes);
        team[row].value = best.value;
        team[row].token = best.token;
    }
    settle((uint32_t)&team[rows - 1u].token);
    store_settled(TT_DSV41_HEAD_TEAM_FLAG_ADDR, layer);
    stamps[2] = wall_clock();
#if TT_DSV41_LOWLAT
    const uint32_t local = noc_local_coord(NOC0_BASE), owner_bytes = dsv41_job_column_rows(job) * sample;
#else
    const uint32_t local = noc_local_coord(NOC0_BASE), owner_bytes = dsv41_owner_column_rows(job.users) * sample;
#endif
    for (uint32_t o = 0; o < TT_DSV41_CHIP_OWNERS; ++o) {
        noc_write_ordered(NOC0_BASE, local, job.owner_coord[o], dsv41_owner_head_team(job.team, 0u),
                          TT_DSV41_HEAD_TEAM_BESTS_ADDR + o * owner_bytes, owner_bytes, DSV41_SHARED_WRITE_ID);
        noc_write_ordered(NOC0_BASE, local, job.owner_coord[o], dsv41_owner_head_flag(job.team),
                          TT_DSV41_HEAD_TEAM_FLAG_ADDR, TT_EP32_FLAG_STRIDE, DSV41_SHARED_WRITE_ID);
    }
}

// A user's line moved on by its commit of the tokens of rows 0 to n, the last of them `anchor` (dsv41.h,
// TtDsv41UserLine): the tokens of rows n, n - 1 and n - 2 ahead of its history, the anchor in every row, its position
// n + 1 on. A row past the first whose token its request forces (`forced`) takes that token from its ring `ring`.
// Under the pairs the rows' tokens before the commit are the pair's (`tokens`), and the line takes the rows it holds.
static void accept_line(volatile TtDsv41UserLine &line, const volatile uint32_t *ring, uint32_t forced,
#if TT_DSV41_LOWLAT
                        uint32_t user_rows, const uint32_t *tokens, uint32_t n, uint32_t anchor) {
#else
                        uint32_t user_rows, uint32_t n, uint32_t anchor) {
#endif
    const uint32_t next = line.position + n + 1u;
    uint32_t history[TT_DSV41_LINE_HISTORY];
    for (uint32_t k = 0; k < TT_DSV41_LINE_HISTORY; ++k) {
#if TT_DSV41_LOWLAT
        history[k] = k <= n ? tokens[n - k] : line.history[k - n - 1u];
#else
        history[k] = k <= n ? line.token[n - k] : line.history[k - n - 1u];
#endif
    }
    for (uint32_t k = 0; k < TT_DSV41_LINE_HISTORY; ++k) {
        line.history[k] = history[k];
    }
    line.token[0] = anchor;
    for (uint32_t j = 1; j < user_rows; ++j) {
        line.token[j] = dsv41_accept_token(ring, forced, next + j, anchor);
    }
    line.n = n;
    line.position = next;
}

// A seat's record's line (dsv41.h, TT_DSV41_LATCH_SEAT) taken by a user of `user_rows` rows: its position, its anchor
// in every row and its history, its last commit none's. False, nothing moved, for a position whose rows the plain
// table does not hold (ring_write_runs fails the job on one).
static bool owner_latch_seat(volatile TtDsv41UserLine &line, const volatile TtDsv41LatchRecord &record,
                             uint32_t user_rows) {
    if (record.position > TT_DSV41_ROPE_POSITIONS - user_rows) {
        return false;
    }
    for (uint32_t k = 0; k < TT_DSV41_LINE_HISTORY; ++k) {
        line.history[k] = record.history[k];
    }
    for (uint32_t j = 0; j < user_rows; ++j) {
        line.token[j] = record.anchor;
    }
    line.n = 0u;
    line.position = record.position;
    return true;
}

// What an owner does with a user's staged record (dsv41.h, the step-edge latch), TT_DSV41_LATCH_*: the record's
// request line and its line's temperature and seed taken, for a user whose turn has ended and a request the accept
// serves at its position (`sampling`: the launch's steps' kinds' modes, dsv41_launch_sampling, so the cut words and
// the edits a kind serves are served); a seat's record's line taken, its turn left ended (owner_latch_seat); else
// nothing of the user moves.
static uint32_t owner_latch_take(volatile TtDsv41UserLine &line, volatile TtDsv41UserRequest &request,
                                 const volatile TtDsv41LatchRecord &record, uint32_t sampling, uint32_t user_rows) {
    if (request.state == 0u) {
        return TT_DSV41_LATCH_RUNNING;
    }
    if (record.form == TT_DSV41_LATCH_SEAT) {
        return owner_latch_seat(line, record, user_rows) ? TT_DSV41_LATCH_APPLIED : TT_DSV41_LATCH_UNSERVED;
    }
    if (record.form != TT_DSV41_LATCH_CONTINUATION || record.request.state != 0u ||
        !dsv41_request_served(record.request, line.position, sampling)) {
        return TT_DSV41_LATCH_UNSERVED;
    }
    const volatile uint32_t *from = (const volatile uint32_t *)&record.request;
    volatile uint32_t *to = (volatile uint32_t *)&request;
    for (uint32_t w = 0; w < TT_DSV41_REQUEST_WORDS; ++w) {
        to[w] = from[w];
    }
    line.temperature = record.temperature;
    line.seed = record.seed;
    return TT_DSV41_LATCH_APPLIED;
}

// The step-edge latch on a column owner (dsv41.h), behind every flag of the edge of the step of nonce `next` and
// before its lines' step words: each of its users' records whose epoch is past the one the owner last took and not
// past `armed`, the epoch the launch's first chip's owner 0 read for this edge, is taken or refused
// (owner_latch_take), and says which with the step. With nothing staged a record's epoch is its taken one, zero.
static void dsv41_owner_latch(const volatile TtDsv41OwnerJob &job, uint32_t next, uint32_t armed) {
    volatile TtDsv41UserLine *lines = (volatile TtDsv41UserLine *)TT_DSV41_OWNER_USER_LINES_ADDR;
    volatile TtDsv41UserRequest *requests = (volatile TtDsv41UserRequest *)TT_DSV41_OWNER_REQUESTS_ADDR;
#if TT_DSV41_LOWLAT
    const uint32_t users = dsv41_job_column_rows(job) / job.user_rows;
#else
    const uint32_t users = dsv41_owner_column_rows(job.chip_users) / job.user_rows;
#endif
    const uint32_t sampling = dsv41_launch_sampling(job.step_ends);
    for (uint32_t u = 0; u < users; ++u) {
        volatile TtDsv41LatchRecord &record = *(volatile TtDsv41LatchRecord *)dsv41_owner_latch(u);
        const uint32_t epoch = record.epoch;
        if (epoch <= record.taken || epoch > armed) {
            continue;
        }
        record.status = owner_latch_take(lines[u], requests[u], record, sampling, job.user_rows);
        record.step = next;
        store_settled((uint32_t)&record.taken, epoch);
    }
}

// Decode's body of the step edge's hook: the next step's nonce `next` into the step words of the owner's users'
// lines, which are whole for it.
static bool dsv41_owner_lines_next(const volatile TtDsv41OwnerJob &job, uint32_t, uint32_t next) {
    volatile TtDsv41UserLine *lines = (volatile TtDsv41UserLine *)TT_DSV41_OWNER_USER_LINES_ADDR;
#if TT_DSV41_LOWLAT
    const uint32_t users = dsv41_job_column_rows(job) / job.user_rows;
#else
    const uint32_t users = dsv41_owner_column_rows(job.chip_users) / job.user_rows;
#endif
    for (uint32_t u = 0; u < users; ++u) {
        lines[u].step = next;
    }
    settle((uint32_t)&lines[users - 1u].step);
    return true;
}

// The step words of an owner whose step no edge follows, a launch of one step's or a looped launch's last: nothing
// starts on them, and the lines stand whole for the launch after. An owner an edge follows stores them there, behind
// every looping worker's end (dsv41_step_edge).
static void owner_lines_last(const volatile TtDsv41OwnerJob &job) {
    const bool loops = job.step_ends & TT_DSV41_STEP_LOOP;
    const uint32_t done = dsv41_steps_done(job.step_ends);
    if (loops && done + 1u < poll_word(TT_DSV41_LOOP_ADDR + offsetof(TtDsv41Loop, steps))) {
        return;
    }
    (void)dsv41_owner_lines_next(job, tt_nonce_add(job.nonce, 0u - done * TT_DSV41_STEP_NONCES),
                                 dsv41_next_step(job.nonce));
}

// Whether a column owner's `users` users' request lines can be accepted on (dsv41.h, TtDsv41UserRequest), the places'
// records in `buffer` of its partials table: each of its own lines one the accept serves (dsv41_request_served), or
// the job fails TT_EP32_ERROR_JOB; then each user's digest (dsv41_request_digest: its request line's and its line's
// temperature and seed's) the same in the 8 places' records of its first row, or it fails TT_EP32_ERROR_REQUEST with
// the first that is not (TtDsv41RequestOver).
static bool owner_requests_alike(const volatile TtDsv41OwnerJob &job, uint32_t buffer, uint32_t users) {
    const volatile TtDsv41UserLine *lines = (const volatile TtDsv41UserLine *)TT_DSV41_OWNER_USER_LINES_ADDR;
    const volatile TtDsv41UserRequest *requests = (const volatile TtDsv41UserRequest *)TT_DSV41_OWNER_REQUESTS_ADDR;
    const uint32_t sampling = dsv41_sampling_mode(job.step_ends);
    for (uint32_t u = 0; u < users; ++u) {
        if (!dsv41_request_served(requests[u], lines[u].position, sampling)) {
            ep32_fail(TT_EP32_ERROR_JOB);
            return false;
        }
    }
    for (uint32_t i = 0; i < users * TT_DSV41_BLOCK_CHIPS; ++i) {
        const uint32_t u = i / TT_DSV41_BLOCK_CHIPS, place = i % TT_DSV41_BLOCK_CHIPS, first = u * job.user_rows;
        const uint32_t own = PHYS_RD32(dsv41_owner_partials(buffer, job.place, first) + TT_DSV41_HEAD_RECORD_REQUEST);
        const uint32_t other = PHYS_RD32(dsv41_owner_partials(buffer, place, first) + TT_DSV41_HEAD_RECORD_REQUEST);
        if (other == own) {
            continue;
        }
        if (!dsv41_job_failed()) {
            volatile TtDsv41RequestOver &over = *(volatile TtDsv41RequestOver *)TT_DSV41_LOOP_OVER_ADDR;
            over.user = u;
            over.place = place;
            over.own = own;
            over.other = other;
        }
        ep32_fail(TT_EP32_ERROR_REQUEST);
        return false;
    }
    return true;
}

// A running user's run of accepted drafts on its rows' bests from `bests` (dsv41.h, the accept): each accepted row's
// token into the user's record, to the first row whose draft was not accepted, whose token ends its turn
// (dsv41_request_finish; `position` its line's) or that is its last. Returns the run's length and that reason, 0 for
// a user that runs on. A row's token is its ring `ring`'s where its request forces it (dsv41_accept_token).
// Under the pairs the rows' tokens, their drafts, are the pair's (`tokens`).
struct AcceptRun {
    uint32_t n, finish;
};
static AcceptRun accept_run(const volatile TtDsv41UserLine &line, const volatile TtDsv41UserRequest &request,
#if TT_DSV41_LOWLAT
                            const volatile TtDsv41Sample *bests, const volatile uint32_t *ring, uint32_t rows,
                            const uint32_t *tokens,
#else
                            const volatile TtDsv41Sample *bests, const volatile uint32_t *ring, uint32_t user_rows,
#endif
                            volatile TtDsv41Commit &commit) {
    const uint32_t position = line.position, forced = request.forced, accept_milli = request.penalty[0];
#if TT_DSV41_LOWLAT
    const uint32_t run_rows = rows;
#else
    const uint32_t run_rows = user_rows;
#endif
    const bool synth = accept_milli != 0u && !dsv41_forced_at(forced, position + 1u);
    const uint32_t target = synth ? dsv41_forced_accept_drafts(position, accept_milli, run_rows) : 0u;
    auto draft_of = [&](uint32_t idx) -> uint32_t {
#if TT_DSV41_LOWLAT
        return tokens[idx];
#else
        return line.token[idx];
#endif
    };
    uint32_t n = 0;
    uint32_t token = synth && target != 0u && run_rows > 1u && draft_of(1u) < TT_DSV41_VOCAB
                         ? draft_of(1u)
                         : dsv41_accept_token(ring, forced, position + 1u, bests[0].token);
    commit.token[0] = token;
    uint32_t finish = dsv41_request_finish(request, token, position + 1u);
    while (finish == 0u && n + 1u < run_rows && (!synth || n < target) && draft_of(n + 1u) == token) {
        ++n;
        token = synth && n < target && n + 1u < run_rows && draft_of(n + 1u) < TT_DSV41_VOCAB
                    ? draft_of(n + 1u)
                    : dsv41_accept_token(ring, forced, position + 1u + n, bests[n].token);
        commit.token[n] = token;
        finish = dsv41_request_finish(request, token, position + 1u + n);
    }
    return {n, finish};
}

// A column owner's accept (dsv41.h, TtDsv41Commit), its rows' bests whole and the places' records in `buffer` of its
// partials table: each user's run of accepted drafts, its commit record, its tokens into its ring and its line moved
// on (accept_line), or for a user whose ring has no room (dsv41_accept_rows) a record of no commit; then the next
// step's nonce in every
// line's step word and `layer` in every record. A run ends at a row whose token ends the user's turn (accept_run):
// the reason goes into its request's state once its line has moved and into its record's n, and a user with a reason
// in its state commits nothing, whatever its ring's room. False, the job failed: before any commit where the block's
// chips' request lines differ or cannot be served (owner_requests_alike), and TT_EP32_ERROR_JOB at an anchor past
// the vocabulary that is no staged id (dsv41_anchor_served). Under the pairs (dsv41.h, TT_DSV41_UNROUTED_PAIRS) a
// pair's first user's run is over the pair's rows, its bests the two users' in turn and its rows' tokens the two
// lines' (dsv41_pair_token), and the user after
// it takes that run as its own: the same commit, into its own ring and line at its own position. A pair's forced
// tokens are its first user's (its request line's `forced`, its ring's tokens): the accept lays them in that user's
// line over the pair's rows it holds and in the follower's line over its own. A follower's history, the lookups'
// lookback, is the tokens of the positions before its rows: its pair's first user's rows' past the anchor, from that
// user's line.
static bool owner_accept(const volatile TtDsv41OwnerJob &job, uint32_t layer, uint32_t buffer) {
#if TT_DSV41_LOWLAT
    const Dsv41Shape shape = dsv41_bench_shape(job.chip_users, job.user_rows, job.bench_wave_rows);
    const bool pairs = owner_pairs();
    const uint32_t user_rows = job.user_rows, column_rows = dsv41_job_column_rows(job);
    const uint32_t accept_rows = dsv41_stream_accept_rows(pairs, user_rows);
#else
    const Dsv41Shape shape = dsv41_step_shape(job.chip_users, job.user_rows);
    const uint32_t user_rows = job.user_rows, column_rows = dsv41_owner_column_rows(job.chip_users);
#endif
    const uint32_t users = column_rows / user_rows, first_row = job.owner % TT_DSV41_CHIP_OWNERS * column_rows;
    const volatile TtDsv41Sample *bests = (const volatile TtDsv41Sample *)TT_DSV41_OWNER_HEAD_BESTS_ADDR;
    volatile TtDsv41UserLine *lines = (volatile TtDsv41UserLine *)TT_DSV41_OWNER_USER_LINES_ADDR;
    volatile TtDsv41UserRequest *requests = (volatile TtDsv41UserRequest *)TT_DSV41_OWNER_REQUESTS_ADDR;
    volatile TtDsv41Commit *commits = (volatile TtDsv41Commit *)TT_DSV41_OWNER_COMMIT_ADDR;
    if (!owner_requests_alike(job, buffer, users)) {
        return false;
    }
#if TT_DSV41_LOWLAT
    AcceptRun run{0u, 0u};
    uint32_t kept = 0;
    // A stream's rows' tokens as its step began, and the rows of them a line holds.
    uint32_t tokens[TT_DSV41_PAIR_ROWS];
    const uint32_t line_rows = accept_rows < TT_DSV41_MAX_USER_ROWS ? accept_rows : TT_DSV41_MAX_USER_ROWS;
#endif
    for (uint32_t u = 0; u < users; ++u) {
        const uint32_t first = u * user_rows, position = lines[u].position, forced = requests[u].forced;
#if TT_DSV41_LOWLAT
        const uint32_t home = dsv41_cell_place(shape, dsv41_row_cell(shape, first_row + first));
#else
        const uint32_t home = dsv41_cell_place(dsv41_row_cell(shape, first_row + first));
#endif
        const volatile uint32_t *ring = (const volatile uint32_t *)dsv41_owner_ring(u, 0u);
#if TT_DSV41_LOWLAT
        const bool follows = dsv41_pair_follows(pairs, u);
#endif
        volatile TtDsv41Commit &commit = commits[u];
#if TT_DSV41_LOWLAT
        // A pair's forced tokens are its first user's request line's and ring's: its follower's force none.
        if (follows && forced) {
            ep32_fail(TT_EP32_ERROR_JOB);
            return false;
        }
        if (!follows) {
            run = {0u, requests[u].state};
            kept = 0u;
        }
        for (uint32_t r = 0; !follows && r < accept_rows; ++r) {
            tokens[r] = pairs ? dsv41_pair_token(&lines[u], user_rows, r) : lines[u].token[r];
        }
        if (!follows && run.finish == 0u &&
            dsv41_ring_room(position, dsv41_accept_rows(accept_rows, forced, position),
#else
        AcceptRun run{0u, requests[u].state};
        uint32_t kept = 0;
        if (run.finish == 0u &&
            dsv41_ring_room(position, dsv41_accept_rows(user_rows, forced, position),
#endif
                            PHYS_RD32(dsv41_owner_partials(buffer, home, first) + TT_DSV41_HEAD_RECORD_READ))) {
#if TT_DSV41_LOWLAT
            run = accept_run(lines[u], requests[u], bests + first, ring, accept_rows, tokens, commit);
            if (!dsv41_anchor_served(commit.token[run.n])) {
#else
            run = accept_run(lines[u], requests[u], bests + first, ring, user_rows, commit);
            const uint32_t token = commit.token[run.n];
            if (!dsv41_anchor_served(token)) {
#endif
                ep32_fail(TT_EP32_ERROR_JOB);
                return false;
            }
            kept = run.n + 1u;
#if TT_DSV41_LOWLAT
        }
        for (uint32_t i = 0; follows && i < kept; ++i) {
            commit.token[i] = commits[u - 1u].token[i];
        }
        if (kept) {
#endif
            for (uint32_t i = 0; i < kept; ++i) {
                PHYS_WR32(dsv41_owner_ring(u, position + 1u + i), commit.token[i]);
            }
#if TT_DSV41_LOWLAT
            accept_line(lines[u], ring, forced, line_rows, tokens, run.n, commit.token[run.n]);
            // A follower's rows run on the pair's tokens past its first user's rows, as that user's line holds
            // them where it has the row: the forced ones, else the anchor. Its history is the tokens before its
            // rows, that user's rows'.
            for (uint32_t j = user_rows; follows && j < accept_rows; ++j) {
                lines[u].token[j - user_rows] =
                    dsv41_accept_token((const volatile uint32_t *)dsv41_owner_ring(u - 1u, 0u), requests[u - 1u].forced,
                                       lines[u - 1u].position + j, commit.token[run.n]);
            }
            for (uint32_t k = 0; follows && k < TT_DSV41_LINE_HISTORY; ++k) {
                lines[u].history[k] = lines[u - 1u].token[user_rows - 1u - k];
            }
#else
            accept_line(lines[u], ring, forced, user_rows, run.n, token);
#endif
            requests[u].state = run.finish;
        }
        for (uint32_t i = kept; i < TT_DSV41_COMMIT_TOKENS; ++i) {
            commit.token[i] = dsv41_sample_none.token;
        }
        commit.n = run.finish ? dsv41_commit_finished(run.finish, kept) : kept ? run.n : TT_DSV41_COMMIT_STALLED;
    }
    settle((uint32_t)&commits[users - 1u].n);
    owner_lines_last(job);
    for (uint32_t u = 0; u < users; ++u) {
        commits[u].layer = layer;
    }
    settle((uint32_t)&commits[users - 1u].layer);
    return true;
}

// A round of a column owner's head under the layer nonce `layer`, its exchange the launch's `exchange`-th (dsv41.h,
// the column owners' merge and the exchange): the exchange's flag value and buffer into its state.
struct OwnerRound {
    uint32_t layer, next, buffer;
};
static OwnerRound owner_round(const volatile TtDsv41OwnerJob &job, uint32_t layer, uint32_t exchange) {
    const OwnerRound r{layer, tt_nonce_add(job.nonce, exchange), (exchange - 1u) % 2u};
    volatile uint32_t *state = (volatile uint32_t *)TT_DSV41_OWNER_HEAD_STATE_ADDR;
    state[2] = r.next;
    state[3] = r.buffer;
    return r;
}

// A round's records of the owner's place go out, their rows' own words in them: a user's first row's takes its
// line's `read` and the digest of its request line and its line's temperature and seed, then the rows' flags, which
// its TRISC0 sends the records by.
static void owner_records_out(const volatile TtDsv41OwnerJob &job, const OwnerRound &r) {
#if TT_DSV41_LOWLAT
    const uint32_t rows = dsv41_job_column_rows(job), place = job.place;
#else
    const uint32_t rows = dsv41_owner_column_rows(job.chip_users), place = job.place;
#endif
    for (uint32_t u = 0; u < rows / job.user_rows; ++u) {
        const uint32_t record = dsv41_owner_partials(r.buffer, place, u * job.user_rows);
        const volatile TtDsv41UserLine &line = *(const volatile TtDsv41UserLine *)dsv41_owner_user_line(u);
        PHYS_WR32(record + TT_DSV41_HEAD_RECORD_READ, line.read);
        PHYS_WR32(record + TT_DSV41_HEAD_RECORD_REQUEST,
                  dsv41_request_digest(*(const volatile TtDsv41UserRequest *)dsv41_owner_request(u), line.temperature,
                                       line.seed));
    }
    settle(dsv41_owner_partials(r.buffer, place, rows - job.user_rows) + TT_DSV41_HEAD_RECORD_REQUEST);
    for (uint32_t row = 0; row < rows; ++row) {
        PHYS_WR32(dsv41_owner_partial_flag(r.buffer, row), r.next);
    }
    settle(dsv41_owner_partial_flag(r.buffer, rows - 1u));
}

// The other 7 places' pieces of a round's exchange are in.
static void owner_pieces_in(const volatile TtDsv41OwnerJob &job, const OwnerRound &r) {
#if TT_DSV41_LOWLAT
    const uint32_t rows = dsv41_job_column_rows(job);
#else
    const uint32_t rows = dsv41_owner_column_rows(job.chip_users);
#endif
    for (uint32_t i = 0; i < dsv41_table_pieces(dsv41_hc_table, rows) * TT_DSV41_BLOCK_CHIPS; ++i) {
        const uint32_t flag = dsv41_owner_piece_flag(r.buffer, i / TT_DSV41_BLOCK_CHIPS, i % TT_DSV41_BLOCK_CHIPS);
        while (i % TT_DSV41_BLOCK_CHIPS != job.place && poll_word(flag) != r.next) {
        }
    }
}

// The round's first half: once its 12 teams' flags show the round's layer, its place's record of each column row from
// their lines, a user's first row's with its line's `read` and the digest of its request line and its line's
// temperature and seed, then the rows' flags, which its TRISC0 sends the records by. Returns when the teams' lines
// were in.
static uint32_t owner_round_records(const volatile TtDsv41OwnerJob &job, const OwnerRound &r) {
#if TT_DSV41_LOWLAT
    const uint32_t rows = dsv41_job_column_rows(job), place = job.place;
#else
    const uint32_t rows = dsv41_owner_column_rows(job.chip_users), place = job.place;
#endif
    *((volatile uint32_t *)TT_DSV41_OWNER_HEAD_STATE_ADDR + 1u) = TT_DSV41_OWNER_HEAD_TEAMS;
    for (uint32_t team = 0; team < TT_DSV41_CHIP_EXPERTS; ++team) {
        while (poll_word(dsv41_owner_head_flag(team)) != r.layer) {
        }
    }
    const uint32_t in = wall_clock();
    for (uint32_t row = 0; row < rows; ++row) {
        const TtDsv41Sample best = head_best(dsv41_sample_none, dsv41_owner_head_team(0u, row), TT_DSV41_CHIP_EXPERTS,
                                             dsv41_owner_head_team(1u, 0u) - dsv41_owner_head_team(0u, 0u));
        volatile TtDsv41Sample &record = *(volatile TtDsv41Sample *)dsv41_owner_partials(r.buffer, place, row);
        record.value = best.value;
        record.token = best.token;
    }
    owner_records_out(job, r);
    return in;
}

// The round's second half: once the other 7 places' pieces of its exchange are in, each column row's best of the 8
// places' records. Returns when the pieces were in.
static uint32_t owner_round_bests(const volatile TtDsv41OwnerJob &job, const OwnerRound &r) {
#if TT_DSV41_LOWLAT
    const uint32_t rows = dsv41_job_column_rows(job);
#else
    const uint32_t rows = dsv41_owner_column_rows(job.chip_users);
#endif
    *((volatile uint32_t *)TT_DSV41_OWNER_HEAD_STATE_ADDR + 1u) = TT_DSV41_OWNER_HEAD_PLACES;
    owner_pieces_in(job, r);
    const uint32_t in = wall_clock();
    volatile TtDsv41Sample *bests = (volatile TtDsv41Sample *)TT_DSV41_OWNER_HEAD_BESTS_ADDR;
    for (uint32_t row = 0; row < rows; ++row) {
        const TtDsv41Sample best =
            head_best(dsv41_sample_none, dsv41_owner_partials(r.buffer, 0u, row), TT_DSV41_BLOCK_CHIPS,
                      dsv41_owner_partials(r.buffer, 1u, 0u) - dsv41_owner_partials(r.buffer, 0u, 0u));
        bests[row].value = best.value;
        bests[row].token = best.token;
    }
    settle((uint32_t)&bests[rows - 1u].token);
    return in;
}

// Whether a column owner's user `u`'s rows are tested in a step's test rounds: a sampled user whose request line's
// cut words ask a test (dsv41_cut_tests).
static bool owner_user_tested(uint32_t u) {
    const volatile TtDsv41UserRequest &request = *(const volatile TtDsv41UserRequest *)dsv41_owner_request(u);
    const volatile TtDsv41UserLine &line = *(const volatile TtDsv41UserLine *)dsv41_owner_user_line(u);
    return std::bit_cast<float>(uint32_t(line.temperature)) != 0.0f &&
           dsv41_cut_tests(request.cut[0], request.cut[1], TT_DSV41_VOCAB);
}

// A column owner's test round `round` (dsv41.h, TT_DSV41_OWNER_FILTER_ROUND_ADDR), `r` its nonce and exchange: its
// rows' rounds from the parts the rounds before left (dsv41_filter_round_row), then the nonce in its round word;
// once the chip's parts of its rows are in, each into its place's record of the row and the records out; once the
// other 7 places' are in, each row's part of the 8, kept.
static void owner_filter_round(const volatile TtDsv41OwnerJob &job, const OwnerRound &r, uint32_t round) {
    constexpr uint32_t part = sizeof(TtDsv41FilterPart), logit = __builtin_offsetof(TtDsv41FilterPart, next_logit);
#if TT_DSV41_LOWLAT
    const uint32_t rows = dsv41_job_column_rows(job);
#else
    const uint32_t rows = dsv41_owner_column_rows(job.chip_users);
#endif
    volatile TtDsv41FilterRow *line = (volatile TtDsv41FilterRow *)TT_DSV41_OWNER_FILTER_ROWS_ADDR;
    for (uint32_t row = 0; row < rows; ++row) {
        const uint32_t top = round ? PHYS_RD32(dsv41_owner_filter_part(0u, row) + logit) : 0u;
        const uint32_t before = round ? PHYS_RD32(dsv41_owner_filter_part(round - 1u, row) + logit) : 0u;
        const TtDsv41FilterRow of = dsv41_filter_round_row(round, owner_user_tested(row / job.user_rows), top, before);
        line[row].candidate = of.candidate;
        line[row].top = of.top;
        line[row].rtau = of.rtau;
        line[row].greedy = of.greedy;
    }
    settle((uint32_t)&line[rows - 1u].greedy);
    store_settled(TT_DSV41_OWNER_FILTER_ROUND_ADDR, r.layer);
    *((volatile uint32_t *)TT_DSV41_OWNER_HEAD_STATE_ADDR + 1u) = TT_DSV41_OWNER_HEAD_ROUND;
    while (poll_word(TT_DSV41_OWNER_FILTER_FLAG_ADDR) != r.layer) {
    }
    for (uint32_t row = 0; row < rows; ++row) {
        filter_part_to(dsv41_owner_partials(r.buffer, job.place, row) + TT_DSV41_HEAD_RECORD_PART,
                       filter_part_at(TT_DSV41_OWNER_FILTER_CHIP_ADDR + row * part));
    }
    owner_records_out(job, r);
    owner_pieces_in(job, r);
    for (uint32_t row = 0; row < rows; ++row) {
        filter_part_to(
            dsv41_owner_filter_part(round, row),
            filter_parts_sum(dsv41_filter_part_none,
                             dsv41_owner_partials(r.buffer, 0u, row) + TT_DSV41_HEAD_RECORD_PART, TT_DSV41_BLOCK_CHIPS,
                             dsv41_owner_partials(r.buffer, 1u, 0u) - dsv41_owner_partials(r.buffer, 0u, 0u)));
    }
    settle(dsv41_owner_filter_part(round, rows) - 4u);
}

// A verify step's column owner's test rounds, its rows' bests of the head's own exchange `exchange` whole (dsv41.h,
// TT_DSV41_FILTER_ROUNDS): the rounds, each under its layer nonce and exchange, then each tested row's token into
// its best: the first candidate that stands on its test's part (dsv41_part_stands), or the row's top's. Returns the
// last round's buffer, whose records the accept reads.
static uint32_t owner_filter_rounds(const volatile TtDsv41OwnerJob &job, uint32_t layer, uint32_t exchange) {
    constexpr uint32_t token = __builtin_offsetof(TtDsv41FilterPart, next) + __builtin_offsetof(TtDsv41Sample, token);
#if TT_DSV41_LOWLAT
    const uint32_t rows = dsv41_job_column_rows(job);
#else
    const uint32_t rows = dsv41_owner_column_rows(job.chip_users);
#endif
    uint32_t buffer = 0;
    for (uint32_t round = 0; round < TT_DSV41_FILTER_ROUNDS; ++round) {
        const OwnerRound r = owner_round(job, tt_nonce_add(layer, 1u + round), exchange + 1u + round);
        owner_filter_round(job, r, round);
        buffer = r.buffer;
    }
    volatile TtDsv41Sample *bests = (volatile TtDsv41Sample *)TT_DSV41_OWNER_HEAD_BESTS_ADDR;
    for (uint32_t row = 0; row < rows; ++row) {
        const uint32_t u = row / job.user_rows;
        if (!owner_user_tested(u)) {
            continue;
        }
        const volatile TtDsv41UserRequest &request = *(const volatile TtDsv41UserRequest *)dsv41_owner_request(u);
        const uint32_t top_k = request.cut[0], cut = request.cut[1];
        uint32_t stood = 0;
        while (
            stood < TT_DSV41_FILTER_TESTS &&
            !dsv41_part_stands(filter_part_at(dsv41_owner_filter_part(2u + stood, row)), top_k, cut, TT_DSV41_VOCAB)) {
            ++stood;
        }
        // The candidate test t stood for is the best above of the round before it; none stood: round 0's, the top.
        bests[row].token =
            PHYS_RD32(dsv41_owner_filter_part(stood < TT_DSV41_FILTER_TESTS ? 1u + stood : 0u, row) + token);
    }
    settle((uint32_t)&bests[rows - 1u].token);
    return buffer;
}

// A draft step's column owner once turn `turn` - 1's rows' bests are whole (dsv41.h, dsv41_markov_flag): row
// `turn` - 1's token, its draft, into each of its users' lines' token `turn`, clocked. The lines' step words stand.
// A token a user's request forces stands (dsv41_draft_taken), stored again: the settle reads the last store.
static void owner_draft_tokens(const volatile TtDsv41OwnerJob &job, uint32_t turn) {
#if TT_DSV41_LOWLAT
    const uint32_t user_rows = job.user_rows, users = dsv41_job_column_rows(job) / user_rows;
    const bool pairs = owner_pairs();
#else
    const uint32_t user_rows = job.user_rows, users = dsv41_owner_column_rows(job.chip_users) / user_rows;
#endif
    const volatile TtDsv41Sample *bests = (const volatile TtDsv41Sample *)TT_DSV41_OWNER_HEAD_BESTS_ADDR;
    const volatile TtDsv41UserRequest *requests = (const volatile TtDsv41UserRequest *)TT_DSV41_OWNER_REQUESTS_ADDR;
    volatile TtDsv41UserLine *lines = (volatile TtDsv41UserLine *)TT_DSV41_OWNER_USER_LINES_ADDR;
#if TT_DSV41_LOWLAT
    // A pair's first user's line takes the pair's rows' tokens (its rows' and the next user's follow in the bests),
    // and the user after it those of its own rows.
    volatile uint32_t *stored = nullptr;
#endif
    for (uint32_t u = 0; u < users; ++u) {
#if TT_DSV41_LOWLAT
        const bool follows = dsv41_pair_follows(pairs, u);
        // The draft of a row before a follower's rows is a token of its history, the lookups' lookback.
        if (follows && turn < user_rows) {
            stored = &lines[u].history[user_rows - 1u - turn];
            *stored = lines[u - 1u].token[turn];
            continue;
        }
        // A pair's draft is its first user's rows' best and its forced tokens that user's: it goes into that user's
        // line where it holds the row, and into the follower's row.
        const uint32_t first = follows ? u - 1u : u;
        if (!follows && turn >= TT_DSV41_MAX_USER_ROWS) {
            continue;
        }
        const bool taken = dsv41_draft_taken(requests[first].forced, lines[first].position, turn);
        stored = follows ? &lines[u].token[turn - user_rows] : &lines[u].token[turn];
        *stored = taken ? bests[first * user_rows + turn - 1u].token : *stored;
#else
        const bool taken = dsv41_draft_taken(requests[u].forced, lines[u].position, turn);
        lines[u].token[turn] = taken ? bests[u * user_rows + turn - 1u].token : lines[u].token[turn];
#endif
    }
#if TT_DSV41_LOWLAT
    settle((uint32_t)stored);
#else
    settle((uint32_t)&lines[users - 1u].token[turn]);
#endif
    *((volatile uint32_t *)TT_DSV41_OWNER_HEAD_STATE_ADDR + TT_DSV41_OWNER_HEAD_TOKENS_STAMP) = wall_clock();
}

// A draft step's column owner past turn 0, turn 0's rows' bests whole from the head's exchange `exchange`: each
// later turn's tokens into its users' lines (owner_draft_tokens), then the turn's nonce in its turn word, which the
// chip's holders poll before they read the lines, and a round under the turn's layer nonce and exchange, to that
// turn's rows' bests, stamped; then the last turn's rows' tokens, the lines' last draft, which no turn follows, and,
// every draft the lines take in them, the next step's nonce in the lines' step words where no edge follows the step
// (owner_lines_last), last and clocked. A block row
// past the turns run (TT_DSV41_MARKOV_TURNS_RUN) has no turn: its draft would go into no line.
static void owner_draft_lines(const volatile TtDsv41OwnerJob &job, uint32_t layer, uint32_t exchange) {
    volatile uint32_t *state = (volatile uint32_t *)TT_DSV41_OWNER_HEAD_STATE_ADDR;
#if TT_DSV41_LOWLAT
    const uint32_t turns = dsv41_turns_run(owner_pairs());
    for (uint32_t turn = 1; turn < turns; ++turn) {
#else
    for (uint32_t turn = 1; turn < TT_DSV41_MARKOV_TURNS_RUN; ++turn) {
#endif
        owner_draft_tokens(job, turn);
        store_settled(TT_DSV41_OWNER_HEAD_TURN_ADDR, tt_nonce_add(layer, turn));
        const OwnerRound r = owner_round(job, tt_nonce_add(layer, turn), exchange + turn);
        (void)owner_round_records(job, r);
        (void)owner_round_bests(job, r);
#if TT_DSV41_LOWLAT
        state[TT_DSV41_OWNER_HEAD_TURN_STAMPS + dsv41_turn_stamp(turn) - 1u] = wall_clock();
#else
        state[TT_DSV41_OWNER_HEAD_TURN_STAMPS + turn - 1u] = wall_clock();
#endif
    }
#if TT_DSV41_LOWLAT
    owner_draft_tokens(job, turns);
#else
    owner_draft_tokens(job, TT_DSV41_MARKOV_TURNS_RUN);
#endif
    owner_lines_last(job);
    state[TT_DSV41_OWNER_HEAD_NEXT_STAMP] = wall_clock();
}

// A column owner's part of the head (TT_DSV41_STEP_HEAD; dsv41.h, the column owners' merge and the exchange), on its
// BRISC once its last routes are made: its place's record of each column row from its teams' lines, the head's
// exchange through its partials table, which its TRISC0 sends, each column row's best of the 8 places' records, and
// its users' accepts. A draft step's head (TT_DSV41_STEP_DRAFT) runs no accept: its later turns and its users' drafts
// into their lines follow (owner_draft_lines), on the launch's last exchanges. It reads and writes its own L1 only.
static void dsv41_owner_head(const volatile TtDsv41OwnerJob &job) {
    const bool draft = job.step_ends & TT_DSV41_STEP_DRAFT;
    const uint32_t layer = tt_nonce_add(job.nonce, job.layers), mode = dsv41_sampling_mode(job.step_ends);
    const bool filters = mode & TT_DSV41_SAMPLING_FILTERS;
    if (!dsv41_sampling_served(mode, draft) ||
        (filters && !dsv41_owner_rounds_run(job.step_ends, job.layers, job.hc_exchanges))) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
#if TT_DSV41_LOWLAT
    const uint32_t exchange = job.hc_exchanges - (draft ? dsv41_turns_run(owner_pairs()) - 1u
#else
    const uint32_t exchange = job.hc_exchanges - (draft ? TT_DSV41_MARKOV_TURNS_RUN - 1u
#endif
                                                  : filters ? TT_DSV41_FILTER_ROUNDS
                                                            : 0u);
    volatile uint32_t *state = (volatile uint32_t *)TT_DSV41_OWNER_HEAD_STATE_ADDR;
    // The chip's flag of a test round is written after the round's word: zeroed here, it shows no round an earlier
    // step's left.
    if (filters) {
        store_settled(TT_DSV41_OWNER_FILTER_FLAG_ADDR, 0u);
    }
    const OwnerRound r = owner_round(job, layer, exchange);
    state[TT_DSV41_OWNER_HEAD_STAMPS] = owner_round_records(job, r);
    state[TT_DSV41_OWNER_HEAD_STAMPS + 1u] = wall_clock();
    state[TT_DSV41_OWNER_HEAD_STAMPS + 2u] = owner_round_bests(job, r);
    state[TT_DSV41_OWNER_HEAD_STAMPS + 3u] = wall_clock();
    const uint32_t buffer = filters ? owner_filter_rounds(job, layer, exchange) : r.buffer;
    state[1] = TT_DSV41_OWNER_HEAD_ACCEPT;
    if (draft) {
        owner_draft_lines(job, layer, exchange);
    } else if (!owner_accept(job, layer, buffer)) {
        return;
    }
    state[TT_DSV41_OWNER_HEAD_STAMPS + 4u] = wall_clock();
    state[1] = TT_DSV41_OWNER_HEAD_DONE;
    store_settled((uint32_t)&state[0], layer);
}

// The merges once the member's line of its rows' bests is in L1: the line's flags, and on its team's
// last member the team's line, its three clocks into `stamps`.
static void head_merges(const volatile TtDsv41MoeJob &job, uint32_t layer, volatile uint32_t *stamps) {
    head_line_whole(job, layer);
    if (job.member + 1u == job.members) {
        head_team(job, layer, stamps);
    }
}

// Turn `turn`'s Markov part of a draft step on a member with a share (dsv41.h, dsv41_markov_flag), its packs and
// sampling before it done and TRISC2 halted: once every half's flag shows the turn's nonce `nonce` (its ring's reads,
// its holder's own work and its share of its half's x made meanwhile: idle, head_markov_hold), a pass of the part
// on its rows, x in slot 0 and its weights the turn's strips section(bank) of its ring, the sums added to its logits;
// counted in its state once the unpacker has read its x. `stamps` are the member's of the head.
template<class Section, class Idle>
static void head_markov(const volatile TtDsv41MoeJob &job, const TtDsv41HeadMember &share, HeadHolder &holder,
                        uint32_t turn, uint32_t nonce, uint32_t members, volatile uint32_t *stamps, Section section,
                        Idle idle) {
    const uint32_t rows = dsv41_job_shape.block_rows;
#if TT_DSV41_LOWLAT
    volatile uint32_t *mine = stamps + TT_DSV41_HEAD_STAMP_MARKOV + dsv41_turn_stamp(turn) * TT_DSV41_HEAD_STAMP_TURN;
#else
    volatile uint32_t *mine = stamps + TT_DSV41_HEAD_STAMP_MARKOV + turn * TT_DSV41_HEAD_STAMP_TURN;
#endif
    for (uint32_t h = 0; h < dsv41_job_shape.halves; ++h) {
        while (poll_word(dsv41_markov_flag(h)) != nonce) {
            idle();
            head_markov_hold(job, holder, turn, nonce, members, stamps);
        }
    }
    mine[0] = wall_clock();
    // The setup's bracket is markov_share's, and on a holder its share's own wait on the packer after it.
    logits_begin<logits_markov>(TT_EP32_WEIGHTS_BF16, share.tiles, rows, dsv41_markov_trisc2_start, (uint32_t)&job);
    logits_unpacks<logits_markov>(
        rows, share.tiles, [](uint32_t) { return dsv41_head_x(0u); },
        [&](uint32_t, uint32_t bank) { return section(bank); }, idle);
    wait_tensix(WAIT_UNPACK1);
    *(volatile uint32_t *)TT_DSV41_HEAD_STATE_ADDR = TT_DSV41_LOGITS_PARTS + 1u + turn;
    while (!mailbox_ready(MAILBOX_TRISC(2u))) {
    }
    (void)mailbox_pop(MAILBOX_TRISC(2u));
    mine[1] = wall_clock();
    logits_end();
}

// A member's head: itself counted in, then each part of the end's x in turn once both halves' holders' flags show the
// end's layer, and counted once it is done with it; its own holder job's work and its ring's reads while it waits. A
// member with a share runs the part's loads of its logits in between (TtDsv41LogitsJob's pass, its weight sections the
// ring's strips after the passes'): a section is consumed and a part counted once the unpacker has read it. Its rows'
// bests follow its logits (head_bests), and the merges its line (head_merges). A draft step's head runs the Markov
// head's turns (dsv41.h, dsv41_markov_flag): turn 0's part between its logits and its rows' bests (head_markov), then
// each later turn's part, its rows' bests again and the merges under the turn's nonce.
static void dsv41_head(const volatile TtDsv41MoeJob &job, ByteRing &r) {
    const uint32_t layer = tt_nonce_add(job.nonce, job.passes), halves = dsv41_job_shape.halves;
    const uint32_t e = dsv41_job_of(job, TT_DSV41_SHARED_ATTN_HOLDER);
    if (dsv41_jobs_of(job, TT_DSV41_SHARED_ATTN_HOLDER) > 1u || job.rows_addr != TT_DSV41_MOE_ROWS_ADDR) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    const bool holds = e < TT_DSV41_MEMBER_JOBS;
    const bool filters = dsv41_step_filters(job.step_ends);
    HeadHolder holder{holds ? job.shared_indices[e] : 0u,
                      holds ? TT_DSV41_HEAD_HOLDER_RELAY : TT_DSV41_HEAD_HOLDER_NONE,
                      0u,
                      false,
                      false,
                      filters};
    uint32_t members = 0;
    for (uint32_t h = 0; h < halves; ++h) {
        members += *((const volatile uint32_t *)TT_DSV41_MOE_Q_B_RECTS_ADDR + 2u * h + 1u);
    }
    volatile uint32_t *stamps = (volatile uint32_t *)TT_DSV41_MOE_SHARED_STAMPS_ADDR +
                                2u * TT_DSV41_MEMBER_JOBS * ((job.passes - 1u) % TT_DSV41_MOE_PROFILE_PASSES);
    volatile uint32_t *state = (volatile uint32_t *)TT_DSV41_HEAD_STATE_ADDR;
    state[1] = holder.step;
    stamps[0] = wall_clock();
    stamps[TT_DSV41_HEAD_STAMP_AHEAD] = r.landed - r.count;
    head_count(job, TT_DSV41_ROUTER_HEAD_IN_ADDR);
    state[2] = 1u;
    uint32_t x_wait = 0, w_wait = 0;
    const auto idle = [&] {
        byte_ring_pump(r);
        head_hold(job, holder, layer, members, stamps);
    };
    const auto part_x = [&](uint32_t part) {
        const uint32_t begin = wall_clock();
        for (uint32_t h = 0; h < halves; ++h) {
            while (poll_word(dsv41_head_flag(part, h)) != layer) {
                idle();
            }
        }
        stamps[TT_DSV41_HEAD_STAMP_X + part] = wall_clock();
        x_wait += stamps[TT_DSV41_HEAD_STAMP_X + part] - begin;
        return dsv41_head_x(part % TT_DSV41_HEAD_X_SLOTS);
    };
    const auto count = [&](uint32_t part) {
        stamps[TT_DSV41_HEAD_STAMP_PARTS + part] = wall_clock();
        head_count(job, dsv41_router_head_part(part));
        state[0] = part + 1u;
    };
    if (r.head_sections == 0u) {
        for (uint32_t part = 0; part < TT_DSV41_LOGITS_PARTS; ++part) {
            (void)part_x(part);
            count(part);
        }
        stamps[TT_DSV41_HEAD_STAMP_END] = wall_clock();
        head_no_bests();
        if (filters) {
            head_round_flags_clear();
        }
        head_merges(job, layer, stamps + TT_DSV41_HEAD_STAMP_TEAM);
        if (filters) {
            head_rounds(job, r.share, holder, layer, idle);
        }
        return;
    }
    const uint32_t banks = dsv41_logits_banks(r.share.tiles);
    // Strip k of the ring, a section of the head's or after them of the Markov head's, once the unpacker has read the
    // one before.
    const auto section = [&](uint32_t k) {
        if (k != r.count) {
            wait_tensix(WAIT_UNPACK0);
            ++r.consumed;
        }
        const uint32_t begin = wall_clock();
        while (r.landed <= k) {
            idle();
        }
        w_wait += wall_clock() - begin;
        if (k == r.count || k + 1u == r.count + r.head_sections) {
            stamps[k == r.count ? TT_DSV41_HEAD_STAMP_W_FIRST : TT_DSV41_HEAD_STAMP_W_LAST] = wall_clock();
        }
        return r.at[k % dsv41_ring_slots];
    };
    byte_ring_unpaced(r);
    // The passes' jobs on BRISC end on their own waits; the window's leave TRISC1 no word of its own.
    logits_drain();
    logits_begin<logits_head>(r.head_format, r.share.tiles, dsv41_job_shape.block_rows, dsv41_head_trisc2_start,
                              (uint32_t)&job);
    logits_unpacks<logits_head>(
        dsv41_job_shape.block_rows, r.share.tiles,
        [&](uint32_t part) {
            if (part) {
                wait_tensix(WAIT_UNPACK1);
                count(part - 1u);
            }
            return part_x(part);
        },
        [&](uint32_t part, uint32_t bank) { return section(r.count + part * banks + bank); }, idle);
    wait_tensix(WAIT_UNPACK1);
    count(TT_DSV41_LOGITS_PARTS - 1u);
    // The row table came in ahead of the last part: the sampling's first window is laid under the last loads' packs.
    const SamplePass bests = head_sample(job, r.share);
    sample_lay(bests, 0u);
    while (!mailbox_ready(MAILBOX_TRISC(2u))) {
        head_hold(job, holder, layer, members, stamps);
    }
    (void)mailbox_pop(MAILBOX_TRISC(2u));
    stamps[TT_DSV41_HEAD_STAMP_END] = wall_clock();
    stamps[TT_DSV41_HEAD_STAMP_X_WAIT] = x_wait;
    stamps[TT_DSV41_HEAD_STAMP_W_WAIT] = w_wait;
    logits_end();
    // A draft step's turns: turn 0's part ahead of the head's own rows' bests and merges, then each later turn's part,
    // its rows' bests again (the first window laid again under its wait) and the merges under the turn's nonce. The
    // Markov sections are the ring's last strips: turn 0 takes them as the ring's, and they stay for the later turns.
#if TT_DSV41_LOWLAT
    const uint32_t turns = r.markov_sections ? dsv41_turns_run(dsv41_job_pairs) : 0u;
#else
    const uint32_t turns = r.markov_sections ? TT_DSV41_MARKOV_TURNS_RUN : 0u;
#endif
    const auto markov = [&](uint32_t turn) {
        head_markov(
            job, r.share, holder, turn, tt_nonce_add(layer, turn), members, stamps,
            [&](uint32_t bank) {
                const uint32_t k = r.count + r.head_sections + bank;
                return turn ? r.at[k % dsv41_ring_slots] : section(k);
            },
            idle);
    };
    if (turns) {
        markov(0u);
    }
    head_bests(bests);
    stamps[TT_DSV41_HEAD_STAMP_BESTS] = wall_clock();
    if (filters) {
        head_round_flags_clear();
    }
    head_merges(job, layer, stamps + TT_DSV41_HEAD_STAMP_TEAM);
    if (filters) {
        head_rounds(job, r.share, holder, layer, idle);
    }
    for (uint32_t turn = 1; turn < turns; ++turn) {
#if TT_DSV41_LOWLAT
        volatile uint32_t *mine =
            stamps + TT_DSV41_HEAD_STAMP_MARKOV + dsv41_turn_stamp(turn) * TT_DSV41_HEAD_STAMP_TURN;
#else
        volatile uint32_t *mine = stamps + TT_DSV41_HEAD_STAMP_MARKOV + turn * TT_DSV41_HEAD_STAMP_TURN;
#endif
        sample_lay(bests, 0u);
        markov(turn);
        head_bests(bests);
        mine[2] = wall_clock();
        head_merges(job, tt_nonce_add(layer, turn), mine + TT_DSV41_HEAD_STAMP_TURN_TEAM);
        mine[3] = wall_clock();
    }
}

// A worker's part of the head's fill (TtDsv41HeadFillJob).
#define DSV41_HEAD_FILL_ID 0u

// The synthetic section of part `part` of the bank of `tiles` tiles from the vocabulary's tile `tile`, at `words`.
template<uint32_t tiles>
static void head_fill_section(uint32_t format, uint32_t tile, uint32_t part, volatile uint32_t *words) {
    for (uint32_t w = 0; w < dsv41_logits_w_section_bytes(format, tiles) / 4u; ++w) {
        words[w] = dsv41_head_synthetic_word(format, tiles, tile, part, w);
    }
}

static void dsv41_head_fill(const volatile TtDsv41HeadFillJob &job) {
    static_assert(TT_DSV41_LOGITS_BANK_TILES == 4u);
    TtDsv41HeadMember m{job.member.tiles, job.member.lanes, job.member.first, {}};
    for (uint32_t i = 0; i < TT_BH_DRAM_CHANNELS; ++i) {
        m.lane[i] = job.member.lane[i];
    }
    const uint32_t format = job.format, stage = job.stage_addr;
    if (!dsv41_head_member_ok(m) || dsv41_logits_tile_bytes(format) == 0u || stage % 64u) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    const uint32_t tiles = dsv41_logits_bank_tiles(m.tiles), banks = dsv41_logits_banks(m.tiles);
    const uint32_t bytes = dsv41_logits_w_section_bytes(format, tiles), local = noc_local_coord(NOC0_BASE);
    const uint32_t begin = wall_clock();
    for (uint32_t s = 0; s < TT_DSV41_LOGITS_PARTS * banks; ++s) {
        // The stage is the section before's until its writes have left L1.
        noc_wait_accepted(NOC0_BASE, NOC_WRITE_BUF);
        while (!noc_writes_sent(NOC0_BASE, DSV41_HEAD_FILL_ID)) {
        }
        const uint32_t tile = job.tile + m.first + s % banks * tiles;
        if (tiles == 3u) {
            head_fill_section<3u>(format, tile, s / banks, (volatile uint32_t *)stage);
        } else {
            head_fill_section<4u>(format, tile, s / banks, (volatile uint32_t *)stage);
        }
        settle(stage + bytes - 4u);
        const Dsv41DramHeadSection at = dsv41_dram_head_section(m, format, s);
        for (uint32_t done = 0; done < bytes; done += TT_NOC_MAX_BULK_BYTES) {
            const uint32_t left = bytes - done;
            noc_write(NOC0_BASE, local, tt_bh_dram_coord(at.channel, at.endpoint), at.addr + done, stage + done,
                      left < TT_NOC_MAX_BULK_BYTES ? left : TT_NOC_MAX_BULK_BYTES, DSV41_HEAD_FILL_ID, true);
        }
    }
    noc_wait_done(NOC0_BASE, DSV41_HEAD_FILL_ID);
    *(volatile uint32_t *)job.cycles_addr = wall_clock() - begin;
}

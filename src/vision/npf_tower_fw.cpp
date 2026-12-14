// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// The image tower's kernels (npf_tower.h): the column matmul with BF16 weights over a unit of rows, its weights and
// its x from DRAM a section at a time; the attention over it; the norm, the keys' layout and the aligner's gather on
// a core. Included by npf_fw.cpp.

// A block's MVMULs of a K tile's bank of 4 tiles against the block's two groups of 8 rows, as the tree's shared
// expert's (shared_addrmods: 1 steps SrcB, 2 SrcA), for each of the four fidelity phases: math_thread_init's 4 ends
// the first three (rewind, next phase), 3 ends the block (SrcB handed back, Dst on a block, first phase) and 5 the K
// tile (both handed back, Dst rewound, first phase).
static void tower_addrmods() {
    TTI_SETC16(13u, 0x0800u);
    TTI_SETC16(29u, 0x0000u);
    TTI_SETC16(14u, 0x4010u);
    TTI_SETC16(30u, 0x0000u);
    TTI_SETC16(15u, 0x8080u);
    TTI_SETC16(31u, 0x8000u | TT_MVMUL_TILE_DIM);
    TTI_SETC16(17u, 0x8080u);
    TTI_SETC16(33u, 0x8400u);
}

template<bool final, bool last> [[gnu::always_inline]] static inline void tower_phase_mvmuls() {
    constexpr uint32_t rows = TT_DSV41_SHARED_TILE_ROWS;
    static_assert(TT_NPF_TOWER_BANK_STRIPS == 4u);
    TTI_MVMUL(0u, 0u, 1u, 0u);
    TTI_MVMUL(0u, 0u, 2u, 8u);
    TTI_MVMUL(0u, 0u, 1u, rows);
    TTI_MVMUL(0u, 0u, 2u, rows + 8u);
    TTI_MVMUL(0u, 0u, 1u, 2u * rows);
    TTI_MVMUL(0u, 0u, 2u, 2u * rows + 8u);
    TTI_MVMUL(0u, 0u, 1u, 3u * rows);
    if constexpr (!final) {
        TTI_MVMUL(0u, 0u, 4u, 3u * rows + 8u);
    } else if constexpr (last) {
        TTI_MVMUL(3u, 0u, 5u, 3u * rows + 8u);
    } else {
        TTI_MVMUL(2u, 0u, 3u, 3u * rows + 8u);
    }
}

// `kernel` (4 rows' even or odd columns at Dst row 0, FP32 in place) over a unit's rows of a bank's first `tiles`
// tiles in Dst.
template<typename Kernel> [[gnu::always_inline]] static inline void tower_sfpu_tiles(uint32_t tiles, Kernel kernel) {
    for (uint32_t t = 0; t < tiles; ++t) {
        for (uint32_t r = 0; r < TT_NPF_TOWER_UNIT_ROWS; r += 2u) {
            tensix_instruction(TT_OP_SETC16(1u, t * TT_DSV41_SHARED_TILE_ROWS + r)); // DEST_TARGET_REG_CFG_MATH_Offset
            kernel();
        }
    }
    TTI_SETC16(1u, 0u);
}

// What `flags` asks of a bank's tiles of a unit's rows in Dst, in place.
static void tower_dst_math(uint32_t flags) {
    if (!(flags & (TT_NPF_TOWER_GELU | TT_NPF_TOWER_SWIGLU | TT_NPF_TOWER_EXP | TT_NPF_TOWER_MAX))) {
        return;
    }
    TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);
    if (flags & TT_NPF_TOWER_MAX) {
        tower_sfpu_tiles(1u, [] { sfpu_tower_max(); });
        return;
    }
    if (flags & TT_NPF_TOWER_GELU) {
        attn_constants(TT_TOWER_GELU_C1_BITS, TT_TOWER_GELU_C3_BITS, 0x3F317218u);
        tower_sfpu_tiles(TT_NPF_TOWER_BANK_STRIPS, [] { sfpu_tower_gelu(); });
    } else if (flags & TT_NPF_TOWER_SWIGLU) {
        attn_constants(0x3E2AAAABu, 0x3D2AAAABu, 0x3F317218u);
        tower_sfpu_tiles(TT_NPF_TOWER_BANK_STRIPS / 2u, [] { sfpu_tower_swiglu(); });
    } else {
        attn_constants(0x3E2AAAABu, 0x3D2AAAABu, 0x3F317218u);
        tower_sfpu_tiles(TT_NPF_TOWER_BANK_STRIPS, [] { sfpu_tower_exp(); });
    }
    attn_constants_restore();
}

// TRISC1's part of a matmul of a unit over `k_tiles` K tiles: Dst cleared, each K tile's blocks as BRISC's unpacks
// fill the sources, then what `flags` asks of Dst.
static void tower_dense_math(uint32_t k_tiles, uint32_t flags) {
    constexpr uint32_t blocks = TT_NPF_TOWER_UNIT_ROWS / TT_MVMUL_TILE_DIM;
    math_thread_init();
    tower_addrmods();
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    TTI_ZEROACC(3u, 0u, 0u, 0u, 0u);
    for (uint32_t k = 0; k < k_tiles; ++k) {
        for (uint32_t b = 1u; b < blocks; ++b) {
            tower_phase_mvmuls<false, false>();
            tower_phase_mvmuls<false, false>();
            tower_phase_mvmuls<false, false>();
            tower_phase_mvmuls<true, false>();
        }
        tower_phase_mvmuls<false, true>();
        tower_phase_mvmuls<false, true>();
        tower_phase_mvmuls<false, true>();
        tower_phase_mvmuls<true, true>();
    }
    math_thread_init();
    ep32_addrmods();
    tower_dst_math(flags);
}

extern "C" void npf_tower_math_main() {
    trisc_thread_init();
    for (;;) {
        const uint32_t k_tiles = pcbuf_pop();
        tower_dense_math(k_tiles, pcbuf_pop());
    }
}

extern "C" void npf_tower_math_start();
TT_TRISC_ENTRY(npf_tower_math_start, npf_tower_math_main);

// A turn's reads of a count go under an id of their own on NoC 1: a job's count is an atomic under id 0 whose
// response the job does not wait for (it can be lost), and a response that lands after the next job's clear would
// leave an id idle one request early.
constexpr uint32_t tower_turn_id = 2u;

// A job's turn (TtNpfTowerTurn): the wait before its work, and its count after.
static void tower_turn_wait(const volatile TtNpfTowerTurn &turn) {
    const volatile uint32_t *read = (const volatile uint32_t *)TT_EP32_PULL_SCRATCH_ADDR;
    for (uint32_t count = 0; count < turn.wait_count; count = read[turn.wait_addr % 16u / 4u]) {
        noc_read(NOC1_BASE, noc_local_coord(NOC1_BASE), turn.wait_coord, turn.wait_addr & ~15u,
                 TT_EP32_PULL_SCRATCH_ADDR, 16u, tower_turn_id);
        noc_wait_reads(NOC1_BASE, tower_turn_id);
        FENCE();
    }
}

static void tower_turn_done(const volatile TtNpfTowerTurn &turn) {
    if (!turn.done_coord) {
        return;
    }
    noc1_count(noc_local_coord(NOC1_BASE), turn.done_coord, turn.done_addr);
    noc_wait_accepted(NOC1_BASE, NOC_ATOMIC_BUF);
}

// The ids a tower job waits on, cleared of what an earlier launch left counted.
static void tower_clear_ids() {
    noc_clear_outstanding(NOC0_BASE, npf_read_id);
    noc_clear_outstanding(NOC0_BASE, npf_write_id);
    noc_clear_outstanding(NOC1_BASE, tower_turn_id);
}

// `bytes` (whole 64 B lines) at `src` of the DRAM endpoint `coord` to `dst`, a request each TT_NOC_MAX_BULK_BYTES.
static void tower_read(uint32_t local, uint32_t coord, uint32_t src, uint32_t dst, uint32_t bytes) {
    for (uint32_t done = 0; done < bytes; done += TT_NOC_MAX_BULK_BYTES) {
        const uint32_t n = bytes - done < TT_NOC_MAX_BULK_BYTES ? bytes - done : TT_NOC_MAX_BULK_BYTES;
        noc_read(NOC0_BASE, local, coord, src + done, dst + done, n, npf_read_id);
    }
}

// The reads asked for have landed, for the core to read.
static void tower_reads_landed() {
    npf_wait_reads(npf_read_id);
    FENCE();
}

// `bytes` at `src` to `dst` of the DRAM endpoint `coord`, landed when it returns.
static void tower_write(uint32_t local, uint32_t coord, uint32_t dst, uint32_t src, uint32_t bytes) {
    for (uint32_t done = 0; done < bytes; done += TT_NOC_MAX_BULK_BYTES) {
        const uint32_t n = bytes - done < TT_NOC_MAX_BULK_BYTES ? bytes - done : TT_NOC_MAX_BULK_BYTES;
        noc_write(NOC0_BASE, local, coord, dst + done, src + done, n, npf_write_id, true);
    }
    noc_wait_accepted(NOC0_BASE, NOC_WRITE_BUF);
    (void)npf_wait_id(NOC0_BASE, npf_write_id);
}

// A BF16 as the core's float, and a float to BF16 as the packer rounds (half away from zero, a denormal to zero:
// tt_backend.cpp pack_dst_bf16_proxy).
[[gnu::always_inline]] static inline float tower_float(uint32_t bf16) {
    return std::bit_cast<float>(bf16 << 16);
}

[[gnu::always_inline]] static inline uint16_t tower_round_bf16(float value) {
    const uint32_t bits = (std::bit_cast<uint32_t>(value) + 0x8000u) >> 16;
    return uint16_t((bits & 0x7FFFu) < 0x80u ? 0u : bits);
}

// The unpackers for a matmul: unpacker 0 a K tile's bank of 4 BF16 tiles an UNPACR, unpacker 1 a block's span of 16
// rows of a chunk (Y a section's spans).
static void tower_dense_begin() {
    constexpr uint32_t tile = TT_MVMUL_TILE_DIM * TT_MVMUL_TILE_DIM;
    constexpr uint32_t blocks = TT_NPF_TOWER_UNIT_ROWS / TT_MVMUL_TILE_DIM;
    TTI_SETADCXY(3u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCZW(3u, 0u, 0u, 0u, 0u, 15u);
    math_pack_config(DataFormat::BF16, DataFormat::BF16, DataFormat::FP32, true);
    pack_config(true, true, false);
    unpack0_config(DataFormat::BF16, 16u, 16u, TT_NPF_TOWER_BANK_STRIPS, false, false);
    unpack0_destination(16u);
    unpack1_descriptor(DataFormat::BF16, tile);
    cfg(113u, TT_NPF_TOWER_SECTION * blocks); // unpack1: Y dimension, a section's spans
    cfg(120u, uint32_t(DataFormat::BF16));    // unpack1: out format
    TTI_SETADCXX(1u, TT_NPF_TOWER_BANK_STRIPS * tile - 1u, 0u);
    TTI_SETADCXX(2u, tile - 1u, 0u);
    mvmul_reset_state();
}

// `k_tiles` K tiles of a matmul TRISC1 was started on: their banks at `w` and their chunks' spans at `x`.
static void tower_section(uint32_t w, uint32_t x, uint32_t k_tiles) {
    matmul_next_section(w);
    matmul_next_b_section(x);
    for (uint32_t k = 0; k < k_tiles; ++k) {
        matmul_unpack_a();
        for (uint32_t b = 0; b < TT_NPF_TOWER_UNIT_ROWS / TT_MVMUL_TILE_DIM; ++b) {
            TTI_UNPACR(1u, 4u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
        }
    }
}

// TRISC1 asked for a matmul of `k_tiles` K tiles and for what `flags` asks of Dst after it; its sections follow.
static void tower_matmul_begin(uint32_t k_tiles, uint32_t flags) {
    tower_dense_begin();
    PHYS_WR32(PC_BUF(1u), k_tiles);
    PHYS_WR32(PC_BUF(1u), flags);
    matmul_unpack_rewind();
}

// Dst as the matmul's sections and its flags leave it.
static void tower_matmul_end() {
    pcbuf_wait_idle(1u);
    wait_tensix(WAIT_FPU | WAIT_SFPU);
}

// The first `tiles` of a bank's tiles of a unit's rows from Dst to `out`, a chunk each: BF16, with `add` onto what
// `out` holds.
static void tower_pack(uint32_t out, uint32_t tiles, bool add) {
    math_pack_config(DataFormat::BF16, DataFormat::BF16, DataFormat::BF16, true);
    pack_config(true, false, add);
    for (uint32_t t = 0; t < tiles; ++t) {
        pack_dst_rows(t * TT_DSV41_SHARED_TILE_ROWS, TT_NPF_TOWER_UNIT_ROWS, out + t * TT_NPF_TOWER_CHUNK_BYTES, 32u);
    }
    pack_source_y_stride(0u);
}

// The first `tiles` of a bank's tiles of a unit's rows from Dst to `out` in FP32, [tile][row][16], with `add` onto
// what `out` holds, for the core to read.
static void tower_pack_fp32(uint32_t out, uint32_t tiles, bool add) {
    math_pack_config(DataFormat::BF16, DataFormat::BF16, DataFormat::FP32, true);
    pack_config(true, true, add);
    for (uint32_t t = 0; t < tiles; ++t) {
        pack_dst_rows(t * TT_DSV41_SHARED_TILE_ROWS, TT_NPF_TOWER_UNIT_ROWS, out + t * 2u * TT_NPF_TOWER_CHUNK_BYTES,
                      64u);
    }
    pack_source_y_stride(0u);
    FENCE();
}

// A head's 64 columns of a unit's rows, FP32 at `words` ([tile][row][16], x its first two tiles and y its last),
// rotated by the rows' cosines and sines at `rope` ([row][32 cosines][32 sines]) to BF16 chunks at `out`.
static void tower_rope(uint32_t words, uint32_t rope, uint32_t out) {
    constexpr uint32_t rows = TT_NPF_TOWER_UNIT_ROWS, half = TT_TOWER_HEAD_DIM / 2u, dim = TT_MVMUL_TILE_DIM;
    constexpr uint32_t tile = rows * dim;
    const volatile float *in = (const volatile float *)words, *cs = (const volatile float *)rope;
    volatile uint16_t *chunks = (volatile uint16_t *)out;
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t i = 0; i < half; ++i) {
            const uint32_t at = i / dim * tile + r * dim + i % dim;
            const float x = in[at], y = in[2u * tile + at];
            const float c = cs[r * 2u * half + i], s = cs[r * 2u * half + half + i];
            chunks[at] = tower_round_bf16(__builtin_fmaf(-y, s, x * c));
            chunks[2u * tile + at] = tower_round_bf16(__builtin_fmaf(x, s, y * c));
        }
    }
}

static void npf_tower_dense(const volatile TtNpfTowerDenseJob &job) {
    constexpr uint32_t section = TT_NPF_TOWER_SECTION, k_bytes = TT_NPF_TOWER_K_TILE_BYTES;
    constexpr uint32_t chunk = TT_NPF_TOWER_CHUNK_BYTES, strips = TT_NPF_TOWER_BANK_STRIPS;
    constexpr uint32_t known =
        TT_NPF_TOWER_BIAS | TT_NPF_TOWER_GELU | TT_NPF_TOWER_ADD | TT_NPF_TOWER_SWIGLU | TT_NPF_TOWER_ROPE;
    static_assert(strips == TT_DSV41_SHARED_TILES && TT_NPF_TOWER_UNIT_ROWS <= TT_DSV41_SHARED_TILE_ROWS &&
                  k_bytes % 64u == 0u);
    const uint32_t k_tiles = job.k_tiles, flags = job.flags, local = noc_local_coord(NOC0_BASE);
    const bool bias = flags & TT_NPF_TOWER_BIAS, add = flags & TT_NPF_TOWER_ADD;
    const uint32_t out_tiles = flags & TT_NPF_TOWER_SWIGLU ? strips / 2u : strips, out_bytes = out_tiles * chunk;
    const uint32_t w = job.work_addr, w_bias = w + section * k_bytes, x = w_bias + k_bytes;
    const uint32_t ones = x + section * chunk, out = ones + chunk, words = out + strips * chunk;
    const uint32_t rope = words + 2u * strips * chunk;
    const uint32_t w_bytes = (k_tiles + (bias ? 1u : 0u)) * k_bytes, x_bytes = k_tiles * chunk;
    if (job.units == 0u || job.banks == 0u || k_tiles == 0u || (flags & ~known) || job.work_addr % 64u ||
        job.out_unit_bytes % 64u || (job.x_addr | job.w_addr | job.out_addr | job.rope_addr) % 64u ||
        ((flags & TT_NPF_TOWER_ROPE) && add) ||
        rope + TT_NPF_TOWER_ROPE_BYTES != job.work_addr + npf_tower_dense_work_bytes) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    // Each row of a ones span is one, then zeros: the bias's K position alone.
    for (uint32_t i = 0; i < chunk / 4u; ++i) {
        ((volatile uint32_t *)ones)[i] = i % 8u ? 0u : 0x3F80u;
    }
    settle(ones + chunk - 4u);
    tower_clear_ids();
    tower_turn_wait(job.turn);
    const uint32_t begin = wall_clock();
    uint32_t waited = 0, math = 0, packed = 0;
    trisc_start(1u, npf_tower_math_start);
    for (uint32_t i = 0; i < job.units * job.banks; ++i) {
        const uint32_t unit = job.first_unit + i / job.banks, bank = job.first_bank + i % job.banks;
        const uint32_t w_coord = job.read[npf_tower_record_channel(bank)];
        const uint32_t w_at = npf_tower_record_addr(job.w_addr, w_bytes, bank);
        const uint32_t x_coord = job.read[npf_tower_record_channel(unit)];
        const uint32_t x_at = npf_tower_record_addr(job.x_addr, x_bytes, unit);
        const uint32_t out_at = npf_tower_record_addr(job.out_addr, job.out_unit_bytes, unit) + bank * out_bytes;
        const bool rotate = (flags & TT_NPF_TOWER_ROPE) && bank < job.rope_banks;
        const uint32_t from = wall_clock();
        uint32_t reads = 0;
        tower_matmul_begin(k_tiles + (bias ? 1u : 0u), flags);
        if (bias) {
            tower_read(local, w_coord, w_at + k_tiles * k_bytes, w_bias, k_bytes);
        }
        if (rotate && i % job.banks == 0u) {
            tower_read(local, x_coord, npf_tower_record_addr(job.rope_addr, TT_NPF_TOWER_ROPE_BYTES, unit), rope,
                       TT_NPF_TOWER_ROPE_BYTES);
        }
        for (uint32_t k = 0; k < k_tiles; k += section) {
            const uint32_t n = k_tiles - k < section ? k_tiles - k : section;
            // The section before's unpacks have read the two places before the next lands there.
            wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1);
            const uint32_t asked = wall_clock();
            tower_read(local, w_coord, w_at + k * k_bytes, w, n * k_bytes);
            tower_read(local, x_coord, x_at + k * chunk, x, n * chunk);
            npf_wait_reads(npf_read_id);
            reads += wall_clock() - asked;
            tower_section(w, x, n);
        }
        if (bias) {
            tower_section(w_bias, ones, 1u);
        }
        tower_matmul_end();
        const uint32_t done = wall_clock();
        waited += reads;
        math += done - from - reads;
        if (add) {
            tower_read(local, job.read[npf_tower_record_channel(unit)], out_at, out, out_bytes);
            npf_wait_reads(npf_read_id);
        }
        if (rotate) {
            tower_pack_fp32(words, strips, false);
            tower_rope(words, rope, out);
            settle(out + out_bytes - 4u);
        } else {
            tower_pack(out, out_tiles, add);
        }
        tower_write(local, job.write[npf_tower_record_channel(unit)], out_at, out, out_bytes);
        packed += wall_clock() - done;
    }
    trisc_stop(1u);
    hc_dots_end();
    tower_turn_done(job.turn);
    volatile uint32_t *cycles = (volatile uint32_t *)job.cycles_addr;
    cycles[0] = wall_clock() - begin;
    cycles[1] = waited;
    cycles[2] = math;
    cycles[3] = packed;
}

static void npf_tower_norm(const volatile TtNpfTowerNormJob &job) {
    constexpr uint32_t rows = TT_NPF_TOWER_UNIT_ROWS, dim = TT_MVMUL_TILE_DIM, tile = rows * dim;
    constexpr uint32_t record = TT_NPF_TOWER_STREAM_BYTES, patch = TT_NPF_TOWER_PATCH_BYTES, channels = 8u;
    static_assert(rows % channels == 0u && TT_TOWER_DIM / dim * tile * 2u == record);
    const uint32_t local = noc_local_coord(NOC0_BASE), weights = job.work_addr, x = weights + patch, out = x + record;
    const bool patches = job.flags & TT_NPF_TOWER_NORM_ROWS;
    if (job.units == 0u || (job.flags & ~TT_NPF_TOWER_NORM_ROWS) || job.work_addr % 64u ||
        (job.x_addr | job.w_addr | job.out_addr) % 64u) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    tower_clear_ids();
    tower_turn_wait(job.turn);
    const uint32_t begin = wall_clock();
    tower_read(local, job.read[0], job.w_addr, weights, patch);
    const volatile uint16_t *w = (const volatile uint16_t *)weights, *in = (const volatile uint16_t *)x;
    volatile uint16_t *to = (volatile uint16_t *)out;
    for (uint32_t u = 0; u < job.units; ++u) {
        const uint32_t unit = job.first_unit + u;
        tower_read(local, job.read[npf_tower_record_channel(unit)], npf_tower_record_addr(job.x_addr, record, unit), x,
                   record);
        tower_reads_landed();
        // The record in its own order, a chunk's rows in turn: each row still takes its values in column order.
        float sum[rows], scale[rows];
        for (uint32_t span = 0; span < TT_TOWER_DIM / dim * rows; ++span) {
            float squares = span < rows ? 0.0f : sum[span % rows];
            for (uint32_t j = 0; j < dim; ++j) {
                const float value = tower_float(in[span * dim + j]);
                squares = __builtin_fmaf(value, value, squares);
            }
            sum[span % rows] = squares;
        }
        for (uint32_t r = 0; r < rows; ++r) {
            scale[r] = rv32f_rsqrt_approx(__builtin_fmaf(sum[r], 1.0f / float(TT_TOWER_DIM), TT_TOWER_NORM_EPS));
        }
        for (uint32_t span = 0; span < TT_TOWER_DIM / dim * rows; ++span) {
            const uint32_t r = span % rows, column = span / rows * dim;
            // As patch rows a channel's rows of the unit, every eighth, are together.
            const uint32_t row = (r % channels * (rows / channels) + r / channels) * TT_TOWER_DIM + column;
            volatile uint16_t *values = to + (patches ? row : span * dim);
            for (uint32_t j = 0; j < dim; ++j) {
                values[j] = tower_round_bf16(tower_float(in[span * dim + j]) * scale[r] * tower_float(w[column + j]));
            }
        }
        settle(out + record - 4u);
        if (!patches) {
            tower_write(local, job.write[npf_tower_record_channel(unit)],
                        npf_tower_record_addr(job.out_addr, record, unit), out, record);
            continue;
        }
        for (uint32_t c = 0; c < channels; ++c) {
            tower_write(local, job.write[c], job.out_addr + unit * (rows / channels) * patch,
                        out + c * (record / channels), record / channels);
        }
    }
    tower_turn_done(job.turn);
    *(volatile uint32_t *)job.cycles_addr = wall_clock() - begin;
}

static void npf_tower_keys(const volatile TtNpfTowerKeysJob &job) {
    constexpr uint32_t rows = TT_NPF_TOWER_UNIT_ROWS, dim = TT_MVMUL_TILE_DIM, heads = TT_TOWER_HEADS;
    constexpr uint32_t strips = TT_NPF_TOWER_BANK_STRIPS, tile = dim * dim, key_k = TT_NPF_TOWER_KEY_K_TILES;
    constexpr uint32_t stream = TT_NPF_TOWER_STREAM_BYTES, chunk = rows * dim;
    static_assert(rows == strips * dim && TT_TOWER_HEAD_DIM == (key_k - 1u) * dim);
    const uint32_t local = noc_local_coord(NOC0_BASE), read = job.work_addr, laid = read + stream;
    if (job.units == 0u || job.work_addr % 64u || (job.qkv_addr | job.keys_addr | job.values_addr) % 64u) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    tower_clear_ids();
    tower_turn_wait(job.turn);
    const uint32_t begin = wall_clock();
    const volatile uint16_t *in = (const volatile uint16_t *)read;
    volatile uint16_t *to = (volatile uint16_t *)laid;
    for (uint32_t u = 0; u < job.units; ++u) {
        const uint32_t unit = job.first_unit + u, first = unit * rows;
        const uint32_t coord = job.read[npf_tower_record_channel(unit)];
        const uint32_t qkv = npf_tower_record_addr(job.qkv_addr, TT_NPF_TOWER_QKV_BYTES, unit);
        tower_read(local, coord, qkv + stream, read, stream);
        tower_reads_landed();
        // A key is an output: its 16 values of a K tile go down a column of its strip's tile.
        const uint32_t held = job.keys > first ? job.keys - first : 0u;
        for (uint32_t i = 0; i < heads * key_k * strips * dim; ++i) {
            const uint32_t kt = i / (strips * dim) % key_k, s = i / dim % strips, d = i % dim;
            const volatile uint16_t *from =
                in + (i / (key_k * strips * dim) * (key_k - 1u) + kt) * chunk + s * tile + d;
            volatile uint16_t *keys = to + i * dim;
            for (uint32_t j = 0; j < dim; ++j) {
                const bool past = s * dim + j >= held;
                const uint32_t ends = d == 0u && past ? TT_TOWER_KEY_MASK_BF16 : d == 1u ? 0x3F80u : 0u;
                keys[j] = uint16_t(kt + 1u == key_k ? ends : past ? 0u : from[j * dim]);
            }
        }
        settle(laid + TT_NPF_TOWER_KEYS_BYTES - 4u);
        tower_write(local, job.write[npf_tower_record_channel(unit)],
                    npf_tower_record_addr(job.keys_addr, TT_NPF_TOWER_KEYS_BYTES, unit), laid, TT_NPF_TOWER_KEYS_BYTES);
        tower_read(local, coord, qkv + 2u * stream, read, stream);
        tower_reads_landed();
        // A value's 16 columns of a strip are a row of its K tile's tile of that strip.
        for (uint32_t i = 0; i < heads * strips * strips * dim; ++i) {
            const uint32_t h = i / (strips * strips * dim), kt = i / (strips * dim) % strips;
            const uint32_t s = i / dim % strips, key = kt * dim + i % dim;
            volatile uint32_t *row = (volatile uint32_t *)(to + i * dim);
            if (key < held) {
                copy_words((void *)row, in + (h * strips + s) * chunk + key * dim, dim * 2u);
                continue;
            }
            for (uint32_t word = 0; word < dim / 2u; ++word) {
                row[word] = 0u;
            }
        }
        settle(laid + TT_NPF_TOWER_VALUES_BYTES - 4u);
        tower_write(local, job.write[npf_tower_record_channel(unit)],
                    npf_tower_record_addr(job.values_addr, TT_NPF_TOWER_VALUES_BYTES, unit), laid,
                    TT_NPF_TOWER_VALUES_BYTES);
    }
    tower_turn_done(job.turn);
    *(volatile uint32_t *)job.cycles_addr = wall_clock() - begin;
}

// 1 / x on the core: an approximation and four Newton steps.
static float tower_recip(float x) {
    float y = std::bit_cast<float>(0x7EF311C3u - std::bit_cast<uint32_t>(x));
    for (uint32_t i = 0; i < 4u; ++i) {
        y = y * __builtin_fmaf(-x, y, 2.0f);
    }
    return y;
}

static void npf_tower_attn(const volatile TtNpfTowerAttnJob &job) {
    constexpr uint32_t rows = TT_NPF_TOWER_UNIT_ROWS, dim = TT_MVMUL_TILE_DIM, strips = TT_NPF_TOWER_BANK_STRIPS;
    constexpr uint32_t chunk = TT_NPF_TOWER_CHUNK_BYTES, key_k = TT_NPF_TOWER_KEY_K_TILES, bank = strips * chunk;
    constexpr uint32_t keys_bytes = key_k * TT_NPF_TOWER_K_TILE_BYTES, tile = rows * dim;
    const uint32_t local = noc_local_coord(NOC0_BASE), q = job.work_addr, w = q + key_k * chunk, wv = w + keys_bytes;
    const uint32_t ones = wv + bank, scores = ones + bank, sums = scores + bank / 2u, p = sums + bank / 2u;
    const uint32_t o = p + bank, out = o + 2u * bank;
    if (job.units == 0u || job.heads == 0u || job.key_units == 0u || job.first_head + job.heads > TT_TOWER_HEADS ||
        job.work_addr % 64u || (job.qkv_addr | job.keys_addr | job.values_addr | job.out_addr) % 64u ||
        out + bank != job.work_addr + npf_tower_attn_work_bytes) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    for (uint32_t word = 0; word < bank / 4u; ++word) {
        ((volatile uint32_t *)ones)[word] = 0x3F803F80u;
    }
    settle(ones + bank - 4u);
    tower_clear_ids();
    tower_turn_wait(job.turn);
    const uint32_t begin = wall_clock();
    trisc_start(1u, npf_tower_math_start);
    volatile uint32_t *last = (volatile uint32_t *)(q + (key_k - 1u) * chunk);
    for (uint32_t i = 0; i < job.units * job.heads; ++i) {
        const uint32_t unit = job.first_unit + i / job.heads, head = job.first_head + i % job.heads;
        // A unit of keys' scores in Dst, with `flags`; the second pass reads its values' bank with them.
        const auto scores_matmul = [&](uint32_t key_unit, uint32_t flags) {
            const uint32_t coord = job.read[npf_tower_record_channel(key_unit)];
            tower_read(local, coord,
                       npf_tower_record_addr(job.keys_addr, TT_NPF_TOWER_KEYS_BYTES, key_unit) + head * keys_bytes, w,
                       keys_bytes);
            if (flags & TT_NPF_TOWER_EXP) {
                tower_read(local, coord,
                           npf_tower_record_addr(job.values_addr, TT_NPF_TOWER_VALUES_BYTES, key_unit) + head * bank,
                           wv, bank);
            }
            npf_wait_reads(npf_read_id);
            tower_matmul_begin(key_k, flags);
            tower_section(w, q, key_k);
            tower_matmul_end();
        };
        // P at `p` against a bank at `bank_at`, its results onto those of the units of keys before at `to`.
        const auto weights_matmul = [&](uint32_t bank_at, uint32_t to, uint32_t tiles, bool add) {
            tower_matmul_begin(strips, 0u);
            tower_section(bank_at, p, strips);
            tower_matmul_end();
            tower_pack_fp32(to, tiles, add);
        };
        // The last span: an x of one against the keys' masks, and no shift yet.
        for (uint32_t word = 0; word < chunk / 4u; ++word) {
            last[word] = word % 8u ? 0u : 0x3F80u;
        }
        tower_read(local, job.read[npf_tower_record_channel(unit)],
                   npf_tower_record_addr(job.qkv_addr, TT_NPF_TOWER_QKV_BYTES, unit) + head * bank, q, bank);
        settle(q + key_k * chunk - 4u);
        // The first pass: the SFPU leaves a unit of keys' largest scores by column in the first tile.
        float most[rows];
        for (uint32_t r = 0; r < rows; ++r) {
            most[r] = std::bit_cast<float>(0xFF800000u);
        }
        for (uint32_t k = 0; k < job.key_units; ++k) {
            scores_matmul(k, TT_NPF_TOWER_MAX);
            tower_pack_fp32(scores, 1u, false);
            const volatile float *s = (const volatile float *)scores;
            for (uint32_t j = 0; j < tile; ++j) {
                const float value = s[j];
                most[j / dim] = value > most[j / dim] ? value : most[j / dim];
            }
        }
        // A row's shift: minus its largest score rounded up to 7 significant bits, at the last span's second K
        // position.
        for (uint32_t r = 0; r < rows; ++r) {
            const uint32_t bits = std::bit_cast<uint32_t>(most[r]);
            const uint32_t up = (bits >> 31 ? bits : bits + 0x1FFFFu) & ~0x1FFFFu;
            last[r * 8u] = 0x3F80u | ((up ^ 0x80000000u) >> 16 << 16);
        }
        settle(q + key_k * chunk - 4u);
        for (uint32_t k = 0; k < job.key_units; ++k) {
            scores_matmul(k, TT_NPF_TOWER_EXP);
            tower_pack(p, strips, false);
            weights_matmul(ones, sums, 1u, k != 0u);
            weights_matmul(wv, o, strips, k != 0u);
        }
        const volatile float *sum = (const volatile float *)sums, *outputs = (const volatile float *)o;
        volatile uint16_t *chunks = (volatile uint16_t *)out;
        for (uint32_t r = 0; r < rows; ++r) {
            const float recip = tower_recip(sum[r * dim]);
            for (uint32_t c = 0; c < strips * dim; ++c) {
                const uint32_t at = c / dim * tile + r * dim + c % dim;
                chunks[at] = tower_round_bf16(outputs[at] * recip);
            }
        }
        settle(out + bank - 4u);
        tower_write(local, job.write[npf_tower_record_channel(unit)],
                    npf_tower_record_addr(job.out_addr, TT_NPF_TOWER_STREAM_BYTES, unit) + head * bank, out, bank);
    }
    trisc_stop(1u);
    hc_dots_end();
    tower_turn_done(job.turn);
    *(volatile uint32_t *)job.cycles_addr = wall_clock() - begin;
}

static void npf_tower_gather(const volatile TtNpfTowerGatherJob &job) {
    constexpr uint32_t rows = TT_NPF_TOWER_UNIT_ROWS, ratio = TT_TOWER_RATIO, patch = TT_NPF_TOWER_PATCH_BYTES;
    constexpr uint32_t chunks = TT_TOWER_DIM / 16u, chunk = TT_NPF_TOWER_CHUNK_BYTES;
    constexpr uint32_t x_bytes = ratio * ratio * chunks * chunk;
    const uint32_t local = noc_local_coord(NOC0_BASE), read = job.work_addr, laid = read + rows * patch;
    const uint32_t t_w = job.t_w, n_h = job.n_h, n_w = job.n_w;
    if (job.units == 0u || t_w == 0u || n_w == 0u || job.work_addr % 64u || (job.f_addr | job.x_addr) % 64u) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    tower_clear_ids();
    tower_turn_wait(job.turn);
    const uint32_t begin = wall_clock();
    for (uint32_t i = 0; i < job.units * ratio * ratio; ++i) {
        const uint32_t unit = job.first_unit + i / (ratio * ratio), p = i % (ratio * ratio);
        for (uint32_t r = 0; r < rows; ++r) {
            const uint32_t token = unit * rows + r;
            const uint32_t row = token / t_w * ratio + p / ratio, col = token % t_w * ratio + p % ratio;
            if (token < job.tokens && row < n_h && col < n_w) {
                const uint32_t record = row * n_w + col;
                noc_read(NOC0_BASE, local, job.read[npf_tower_record_channel(record)],
                         npf_tower_record_addr(job.f_addr, patch, record), read + r * patch, patch, npf_read_id);
                continue;
            }
            for (uint32_t word = 0; word < patch / 4u; ++word) {
                ((volatile uint32_t *)(read + r * patch))[word] = 0u;
            }
        }
        tower_reads_landed();
        // A patch's row is its chunks side by side; a chunk of the unit is its rows' in turn.
        for (uint32_t c = 0; c < chunks; ++c) {
            for (uint32_t r = 0; r < rows; ++r) {
                copy_words((void *)(laid + c * chunk + r * 32u), (const volatile void *)(read + r * patch + c * 32u),
                           32u);
            }
        }
        settle(laid + chunks * chunk - 4u);
        tower_write(local, job.write[npf_tower_record_channel(unit)],
                    npf_tower_record_addr(job.x_addr, x_bytes, unit) + p * chunks * chunk, laid, chunks * chunk);
    }
    tower_turn_done(job.turn);
    *(volatile uint32_t *)job.cycles_addr = wall_clock() - begin;
}

// One of the tower's stages' jobs: false for any other kind.
static bool npf_tower_stage(uint32_t kind, const volatile uint32_t *job) {
    if (kind == TT_EP32_KIND_NPF_TOWER_DENSE) {
        npf_tower_dense(*(const volatile TtNpfTowerDenseJob *)job);
        return true;
    }
    if (kind == TT_EP32_KIND_NPF_TOWER_GATHER) {
        npf_tower_gather(*(const volatile TtNpfTowerGatherJob *)job);
        return true;
    }
    if (kind == TT_EP32_KIND_NPF_TOWER_NORM) {
        npf_tower_norm(*(const volatile TtNpfTowerNormJob *)job);
        return true;
    }
    if (kind == TT_EP32_KIND_NPF_TOWER_KEYS) {
        npf_tower_keys(*(const volatile TtNpfTowerKeysJob *)job);
        return true;
    }
    if (kind == TT_EP32_KIND_NPF_TOWER_ATTN) {
        npf_tower_attn(*(const volatile TtNpfTowerAttnJob *)job);
        return true;
    }
    return false;
}

static void npf_tower_program(const volatile TtNpfTowerProgramJob &job) {
    const uint32_t begin = wall_clock();
    for (uint32_t i = 0; i < job.count; ++i) {
        const volatile uint32_t *entry = (const volatile uint32_t *)(job.table_addr + i * TT_NPF_TOWER_ENTRY_BYTES);
        if (!npf_tower_stage(entry[2], entry)) {
            ep32_fail(TT_EP32_ERROR_KIND);
            return;
        }
    }
    *(volatile uint32_t *)job.cycles_addr = wall_clock() - begin;
}

// The tower's jobs (npf_tower_kind): false for any other kind.
static bool npf_tower_run(uint32_t kind, const volatile uint32_t *job) {
    if (kind == TT_EP32_KIND_NPF_TOWER_PROGRAM) {
        npf_tower_program(*(const volatile TtNpfTowerProgramJob *)job);
        return true;
    }
    return npf_tower_stage(kind, job);
}

// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// DeepSeek V4.1 Flash's drafter on device: the owners' side. Included by dsv41_fw.cpp after
// dsv41_engram_fw.cpp: the means' gather and the ring rows' sender run on an owner's TRISC1 once the step's lookups
// are done there, on their initiator and transaction ids (DSV41_ENGRAM_BUF), one request after another; the ring
// rows' writer after them on that core and those ids, and alone as a leaf job.

static volatile TtDsv41MeansStamps &means_stamps(uint32_t stage) {
    return *(volatile TtDsv41MeansStamps *)(TT_DSV41_OWNER_MEANS_STAMPS_ADDR + stage * sizeof(TtDsv41MeansStamps));
}

// Waits for the flags of the owner's first `rows` means at `nonce` or past it (tt_nonce_before; the host clears them
// at a load). Rows a later stage's are over by then go on to fail by name (means_held).
static void means_await(uint32_t rows, uint32_t nonce) {
    for (uint32_t r = 0; r < rows; ++r) {
        while (tt_nonce_before(poll_word(dsv41_owner_means_flag(r)), nonce)) {
        }
    }
}

// Whether the owner's first `rows` means are still the stage's under `nonce`, now that their gather has left them: a
// later stage's rows over them fail the launch (TT_EP32_ERROR_DRAFT_MEANS), as its gather may have taken their bytes.
static bool means_held(uint32_t rows, uint32_t nonce) {
    for (uint32_t r = 0; r < rows; ++r) {
        if (poll_word(dsv41_owner_means_flag(r)) != nonce) {
            ep32_fail(TT_EP32_ERROR_DRAFT_MEANS);
            return false;
        }
    }
    return true;
}

// A forwarder's `rows` means to its group's server (dsv41_means_serves), after the server's own: its first row's flag
// (a server still on the stage before sees it at once, means_held), the groups, and once they are acknowledged their
// flags.
static void means_forward(const TtDsv41EngramOwnerJob &job, uint32_t local, uint32_t rows) {
    const uint32_t server = job.owner_coord[TT_DSV41_ENGRAM_LANDED], groups = rows / TT_DSV41_GROUP_ROWS;
    const uint32_t bytes = groups * TT_DSV41_GROUP_SLICE_BYTES;
    engram_write(local, server, dsv41_owner_means_flag(rows), TT_DSV41_OWNER_MEANS_FLAGS_ADDR, TT_EP32_FLAG_STRIDE,
                 DSV41_ENGRAM_WRITE_ID);
    for (uint32_t done = 0; done < bytes; done += TT_NOC_MAX_BULK_BYTES) {
        const uint32_t n = bytes - done < TT_NOC_MAX_BULK_BYTES ? bytes - done : TT_NOC_MAX_BULK_BYTES;
        engram_write(local, server, dsv41_owner_means_group(groups) + done, TT_DSV41_OWNER_MEANS_GROUPS_ADDR + done, n,
                     DSV41_ENGRAM_WRITE_ID);
    }
    engram_wait_done(DSV41_ENGRAM_WRITE_ID);
    engram_write(local, server, dsv41_owner_means_flag(rows), TT_DSV41_OWNER_MEANS_FLAGS_ADDR,
                 rows * TT_EP32_FLAG_STRIDE, DSV41_ENGRAM_WRITE_ID);
    engram_wait_done(DSV41_ENGRAM_WRITE_ID);
}

// The server's place's half of a section laid at TT_DSV41_OWNER_MEANS_LAY_ADDR (dsv41_means_piece_at), once the half
// before has left it: the group's `rows` rows' columns of the stage's part `part` from the owner's means, a row's
// chunks a fixed step apart as an x section has them (dsv41_shared_x_exponent).
static void means_lay(uint32_t rows, uint32_t part) {
    constexpr uint32_t chunks = TT_DSV41_MEANS_PLACE_CHUNKS;
    static_assert(dsv41_shared_x_exponent(TT_DSV41_SHARED_MAX_BLOCKS, 1u, 17u) -
                          dsv41_shared_x_exponent(TT_DSV41_SHARED_MAX_BLOCKS, 0u, 17u) ==
                      TT_DSV41_SHARED_TILE_ROWS &&
                  TT_DSV41_SLICE_EXPONENTS == TT_DSV41_MEANS_STAGE_PARTS * chunks);
    noc_wait_accepted(NOC0_BASE, DSV41_ENGRAM_BUF);
    while (!noc_writes_sent(NOC0_BASE, DSV41_ENGRAM_PUT_ID) || !noc_writes_sent(NOC0_BASE, DSV41_ENGRAM_WRITE_ID)) {
    }
    volatile uint32_t *d = nullptr;
    for (uint32_t r = 0; r < rows; ++r) {
        const uint32_t group = dsv41_owner_means_group(r / TT_DSV41_GROUP_ROWS), at = r % TT_DSV41_GROUP_ROWS;
        const uint8_t *exponents = (const uint8_t *)(group + at * TT_DSV41_SLICE_EXPONENTS + part * chunks);
        const uint32_t *datums = (const uint32_t *)(group + TT_DSV41_GROUP_VALUES / 16u + at * TT_DSV41_SLICE +
                                                    part * TT_DSV41_MEANS_PART_COLUMNS);
        volatile uint8_t *e = (volatile uint8_t *)(TT_DSV41_OWNER_MEANS_LAY_ADDR + r);
        d = (volatile uint32_t *)(TT_DSV41_OWNER_MEANS_LAY_ADDR + dsv41_means_half_exponents(rows) +
                                  r * TT_MVMUL_TILE_DIM);
        for (uint32_t c = 0; c < chunks; ++c, datums += 4u, e += rows, d += rows * 4u) {
            *e = exponents[c];
            d[0] = datums[0];
            d[1] = datums[1];
            d[2] = datums[2];
            d[3] = datums[3];
        }
    }
    // The last store, a chunk's step back from where d stopped.
    settle((uint32_t)(d - rows * 4u + 3u));
}

// The laid half sent as section `section` of `group` under the stage's `nonce`: to the block's other chips in pieces
// (engram_put_block), and to the server's own chip's DRAM, each piece then flagged at the landed flags' owner.
static void means_send(const TtDsv41EngramOwnerJob &job, Dsv41Producer &p, uint32_t local, uint32_t group,
                       uint32_t rows, uint32_t section, uint32_t nonce) {
    const uint32_t half = dsv41_means_half(job.place % TT_DSV41_BLOCK_CHIPS), pieces = dsv41_means_pieces(rows);
    const uint32_t first = half * TT_DSV41_MEANS_MAX_PIECES;
    const bool here =
        engram_put_block(job, p, job.place / TT_DSV41_BLOCK_CHIPS * TT_DSV41_BLOCK_CHIPS, pieces,
                         TT_DSV41_OWNER_MEANS_TAILS_ADDR, [&](uint32_t i, volatile TtDsv41EngramHeader &h) {
                             h.nonce = nonce;
                             h.asker = job.asker;
                             h.module = TT_DSV41_MEANS_MODULE;
                             h.lookup = section;
                             h.group = group;
                             h.piece = first + i;
                             h.bytes = dsv41_means_piece_bytes(rows, i);
                             h.offset = dsv41_means_piece_offset(rows, half, i);
                             return TT_DSV41_OWNER_MEANS_LAY_ADDR + dsv41_means_piece_at(rows, i);
                         });
    if (!here) {
        return;
    }
    const uint32_t dram = tt_bh_dram_coord(section % TT_BH_DRAM_CHANNELS, 0u);
    for (uint32_t i = 0; i < pieces; ++i) {
        engram_write(local, dram, dsv41_means_x_dram(group, section) + dsv41_means_piece_offset(rows, half, i),
                     TT_DSV41_OWNER_MEANS_LAY_ADDR + dsv41_means_piece_at(rows, i), dsv41_means_piece_bytes(rows, i),
                     DSV41_ENGRAM_WRITE_ID);
    }
    engram_wait_done(DSV41_ENGRAM_WRITE_ID);
    const uint32_t flags = dsv41_owner_means_x_flag(group, section, first);
    if (job.asker % TT_DSV41_CHIP_OWNERS == TT_DSV41_ENGRAM_LANDED) {
        for (uint32_t i = 0; i < pieces; ++i) {
            store_settled(flags + i * TT_EP32_FLAG_STRIDE, nonce);
        }
        return;
    }
    for (uint32_t i = 0; i < pieces; ++i) {
        PHYS_WR32(TT_DSV41_OWNER_MEANS_FLAG_STAGE_ADDR + i * TT_EP32_FLAG_STRIDE, nonce);
    }
    settle(TT_DSV41_OWNER_MEANS_FLAG_STAGE_ADDR + (pieces - 1u) * TT_EP32_FLAG_STRIDE);
    engram_write(local, job.owner_coord[TT_DSV41_ENGRAM_LANDED], flags, TT_DSV41_OWNER_MEANS_FLAG_STAGE_ADDR,
                 pieces * TT_EP32_FLAG_STRIDE, DSV41_ENGRAM_WRITE_ID);
}

// A server's stage `stage`: its group's `rows` rows' means a part at a time, laid and sent as the part's section of
// the server's place.
static void means_serve(const TtDsv41EngramOwnerJob &job, Dsv41Producer &p, uint32_t local, uint32_t group,
                        uint32_t rows, uint32_t stage, uint32_t nonce) {
    volatile TtDsv41MeansStamps &stamps = means_stamps(stage);
    uint32_t laying = 0, putting = 0;
    FENCE(); // The rows landed behind the data cache.
    for (uint32_t part = 0; part < TT_DSV41_MEANS_STAGE_PARTS; ++part) {
        const uint32_t begin = wall_clock();
        stamps.at = part << 8 | TT_DSV41_MEANS_AT_LAY;
        means_lay(rows, part);
        const uint32_t laid = wall_clock();
        stamps.at = part << 8 | TT_DSV41_MEANS_AT_PUT;
        means_send(job, p, local, group, rows, dsv41_means_section(stage, part, job.place % TT_DSV41_BLOCK_CHIPS),
                   nonce);
        laying += laid - begin;
        putting += wall_clock() - laid;
    }
    noc_wait_accepted(NOC0_BASE, DSV41_ENGRAM_BUF);
    while (!noc_writes_sent(NOC0_BASE, DSV41_ENGRAM_PUT_ID)) {
    }
    engram_wait_done(DSV41_ENGRAM_WRITE_ID);
    stamps.laid = laying;
    stamps.put = putting;
}

// Waits on the landed flags' owner for every piece of the chip's sections of stage `stage` under `nonce`.
static void means_await_landed(const Dsv41Shape &shape, uint32_t stage, uint32_t nonce) {
    constexpr uint32_t sections = TT_DSV41_MEANS_STAGE_PARTS * TT_DSV41_PART_SECTIONS;
    for (uint32_t i = 0; i < dsv41_engram_groups(shape) * sections * 2u; ++i) {
        const uint32_t group = i / (sections * 2u), section = stage * sections + i / 2u % sections;
        const uint32_t pieces = dsv41_means_pieces(dsv41_engram_group_rows(shape, group));
        for (uint32_t piece = 0; piece < pieces; ++piece) {
            while (poll_word(dsv41_owner_means_x_flag(group, section, i % 2u * TT_DSV41_MEANS_MAX_PIECES + piece)) !=
                   nonce) {
            }
        }
    }
}

// The means' gather of a launch of `passes` passes (TT_DSV41_STEP_RINGS) on an owner tile, its pieces by `p`: each
// stage once the owner's rows' flags show the layer after the stage's pass (dsv41_means_pass). A server
// (dsv41_means_serves) serves its group's rows, a forwarder's among them; a forwarder forwards its own. Either then
// checks that its rows were not a later stage's meanwhile (means_held), and the landed flags' owner waits for the
// chip's sections of the stage and then stores its nonce in its landed line, which the ring rows' wkv casters read.
// False once the job has failed.
static bool dsv41_means_run(const TtDsv41EngramOwnerJob &job, Dsv41Producer &p, uint32_t passes) {
#if TT_DSV41_LOWLAT
    const Dsv41Shape shape = dsv41_bench_shape(job.users, job.user_rows, job.bench_wave_rows);
#else
    const Dsv41Shape shape = dsv41_step_shape(job.users, job.user_rows);
#endif
    const uint32_t local = noc_local_coord(NOC0_BASE), owner = job.asker % TT_DSV41_CHIP_OWNERS;
    const bool serves = dsv41_means_serves(shape, owner);
#if TT_DSV41_LOWLAT
    const uint32_t column_rows = dsv41_job_column_rows(job), rows = serves ? shape.half_rows : column_rows;
#else
    const uint32_t column_rows = dsv41_owner_column_rows(job.users), rows = serves ? shape.half_rows : column_rows;
#endif
    for (uint32_t stage = 0; stage < TT_DSV41_DRAFT_STAGES; ++stage) {
        const uint32_t nonce = tt_nonce_add(job.nonce, dsv41_means_pass(passes, stage) + 1u);
        volatile TtDsv41MeansStamps &stamps = means_stamps(stage);
        stamps.at = TT_DSV41_MEANS_AT_WAIT;
        means_await(rows, nonce);
        stamps.in = wall_clock();
        if (serves) {
            means_serve(job, p, local, dsv41_means_group(shape, owner), rows, stage, nonce);
            stamps.sent = wall_clock();
        } else {
            stamps.at = TT_DSV41_MEANS_AT_FORWARD;
            means_forward(job, local, rows);
            stamps.forwarded = wall_clock();
        }
        stamps.at = TT_DSV41_MEANS_AT_SENT;
        if (!means_held(rows, nonce)) {
            return false;
        }
        if (owner != TT_DSV41_ENGRAM_LANDED) {
            continue;
        }
        means_await_landed(shape, stage, nonce);
        store_settled(TT_DSV41_OWNER_MEANS_LANDED_ADDR, nonce);
        stamps.landed = wall_clock();
        stamps.at = TT_DSV41_MEANS_AT_LANDED;
    }
    return true;
}

// Waits until the park rows in the lay have left it: the pieces sent, the owner's own chip's write acknowledged.
static void ring_rows_lay_free() {
    noc_wait_accepted(NOC0_BASE, DSV41_ENGRAM_BUF);
    while (!noc_writes_sent(NOC0_BASE, DSV41_ENGRAM_PUT_ID)) {
    }
    engram_wait_done(DSV41_ENGRAM_WRITE_ID);
}

#if TT_DSV41_LOWLAT
// The sender's own chip's rows of a group's stage, `bytes` at `rows` of the lay: to its DRAM at its place `own`'s
// channel, then flagged under `nonce`.
static void ring_rows_own(uint32_t local, uint32_t own, uint32_t group, uint32_t stage, uint32_t rows, uint32_t bytes,
                          uint32_t nonce) {
    engram_write(local, tt_bh_dram_coord(own, 0u), dsv41_rings_home_dram(group, stage), rows, bytes,
                 DSV41_ENGRAM_WRITE_ID);
    engram_wait_done(DSV41_ENGRAM_WRITE_ID);
    store_settled(dsv41_owner_ring_rows_flag(group, stage, own), nonce);
}

#endif
// The ring rows' kv to their home chips, on the landed flags' owner after the gather, its pieces by `p`: each
// group once its stages are parked (dsv41_owner_rings_parked, a step's count past those of the `done` steps before),
// a stage at a time: its park rows of the chip's place read into the gather's lay (under the asker's read id: the
// tile's hc_fn broadcaster holds the server's), each other chip of the block sent its cell's rows there as a piece
// under the layer after the launch's `passes` passes, and the chip's own written to its DRAM (dsv41_rings_home_dram)
// and then flagged. A park counted past the step's once its rows are read is a later step's over them: the launch
// fails (TT_EP32_ERROR_DRAFT_PARK).
static void ring_rows_send(const TtDsv41EngramOwnerJob &job, Dsv41Producer &p, uint32_t passes, uint32_t done) {
    constexpr uint32_t lay = TT_DSV41_OWNER_MEANS_LAY_ADDR;
#if TT_DSV41_LOWLAT
    const Dsv41Shape shape = dsv41_bench_shape(job.users, job.user_rows, job.bench_wave_rows);
#else
    const Dsv41Shape shape = dsv41_step_shape(job.users, job.user_rows);
#endif
    const uint32_t local = noc_local_coord(NOC0_BASE), nonce = tt_nonce_add(job.nonce, passes);
    const uint32_t first = job.place / TT_DSV41_BLOCK_CHIPS * TT_DSV41_BLOCK_CHIPS, own = job.place - first;
#if TT_DSV41_LOWLAT
    // By heads (TT_DSV41_OWNER_PICKS_HEADS) every chip of the block takes the park whole, a home group
    // (dsv41_rings_home_rows: a column owner's rows) a piece, and the sender's own chip's slots both.
    const bool heads = owner_heads();
    const uint32_t bytes = dsv41_rings_home_rows(shape, heads) * TT_DSV41_ENGRAM_PARK_ROW_BYTES;
    uint32_t block = 0;
    for (uint32_t place = 0; place < TT_DSV41_BLOCK_CHIPS; ++place) {
        block |= 1u << job.block_chips[first + place];
    }
#else
    const uint32_t bytes = dsv41_rings_home_bytes(shape);
#endif
    volatile TtDsv41RingRowsStamps &stamps = *(volatile TtDsv41RingRowsStamps *)TT_DSV41_OWNER_RING_ROWS_STAMPS_ADDR;
    uint32_t reading = 0, putting = 0;
    for (uint32_t n = 0; n < dsv41_engram_groups(shape) * TT_DSV41_DRAFT_STAGES; ++n) {
        const uint32_t group = n / TT_DSV41_DRAFT_STAGES, stage = n % TT_DSV41_DRAFT_STAGES,
                       at = group << 16 | stage << 8, parked = (done + 1u) * TT_DSV41_DRAFT_STAGES;
        if (stage == 0u) {
            stamps.at = at | TT_DSV41_RING_ROWS_AT_PARKED;
            while (poll_word(dsv41_owner_rings_parked(group)) < parked) {
            }
        }
        const uint32_t begin = wall_clock();
        if (n == 0u) {
            stamps.parked = begin;
        }
        stamps.at = at | TT_DSV41_RING_ROWS_AT_READ;
        ring_rows_lay_free();
        noc_read_on(NOC0_BASE, DSV41_ENGRAM_BUF, local, tt_bh_dram_coord(stage, 0u), dsv41_rings_park(group), lay,
                    dsv41_engram_group_rows(shape, group) * TT_DSV41_ENGRAM_PARK_ROW_BYTES, DSV41_ENGRAM_ASK_READ_ID);
        engram_wait_done(DSV41_ENGRAM_ASK_READ_ID);
        FENCE(); // The rows landed behind the data cache.
        if (poll_word(dsv41_owner_rings_parked(group)) != parked) {
            ep32_fail(TT_EP32_ERROR_DRAFT_PARK);
            return;
        }
        const uint32_t read = wall_clock();
        stamps.at = at | TT_DSV41_RING_ROWS_AT_PUT;
        const bool put = engram_put(
#if TT_DSV41_LOWLAT
            // The block's home places alone take rows (Dsv41Shape homes): a place past them holds no row of the park.
            job, p, heads ? TT_DSV41_CHIP_OWNERS : shape.homes, TT_DSV41_OWNER_RING_ROWS_TAILS_ADDR,
            [&](uint32_t place) { return heads ? block : 1u << job.block_chips[first + place]; },
#else
            job, p, TT_DSV41_BLOCK_CHIPS, TT_DSV41_OWNER_RING_ROWS_TAILS_ADDR,
            [&](uint32_t place) { return 1u << job.block_chips[first + place]; },
#endif
            [&](uint32_t place, volatile TtDsv41EngramHeader &h) {
                h.nonce = nonce;
                h.asker = job.asker;
                h.module = TT_DSV41_RING_ROWS_MODULE;
                h.lookup = own;
#if TT_DSV41_LOWLAT
                h.group = heads ? place : group;
#else
                h.group = group;
#endif
                h.piece = stage;
                h.bytes = bytes;
                h.offset = 0u;
                return lay + place * bytes;
            });
        if (!put) {
            return;
        }
#if TT_DSV41_LOWLAT
        for (uint32_t home = 0; heads && home < TT_DSV41_CHIP_OWNERS; ++home) {
            ring_rows_own(local, own, home, stage, lay + home * bytes, bytes, nonce);
        }
        if (!heads && own < shape.homes) {
            ring_rows_own(local, own, group, stage, lay + own * bytes, bytes, nonce);
        }
#else
        engram_write(local, tt_bh_dram_coord(own, 0u), dsv41_rings_home_dram(group, stage), lay + own * bytes, bytes,
                     DSV41_ENGRAM_WRITE_ID);
        engram_wait_done(DSV41_ENGRAM_WRITE_ID);
        store_settled(dsv41_owner_ring_rows_flag(group, stage, own), nonce);
#endif
        reading += read - begin;
        putting += wall_clock() - read;
    }
    ring_rows_lay_free();
    stamps.read = reading;
    stamps.put = putting;
    stamps.sent = wall_clock();
    stamps.at = TT_DSV41_RING_ROWS_AT_SENT;
}

// The writer's Tensix thread, TRISC1's, whose ADCs its kernel's UNPACRs take.
constexpr uint32_t ring_write_adc = 1u;

// That thread's state on an owner: every thread register the kernel reads (a reset leaves none known), unpacker 0's
// counters among them, and the SFPU's lane flags off, so that every lane takes each instruction.
static void ring_write_thread_setup() {
    trisc_thread_init();
    math_thread_init();
    TTI_SETADCXY(1u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCZW(1u, 0u, 0u, 0u, 0u, 15u);
    TTI_SFPENCC(0u, 0u, 0u, 10u);
}

// Whether the writer runs `users` users of `rows` rows: the rows its areas are laid for, each user's in one home slot
// and at positions the plain table holds, its windows and the table's tiles from lines of 64 B.
static bool ring_write_runs(const TtDsv41RingUser *user, uint32_t users, uint32_t rows, const TtDsv41RopeTiles &plain) {
    bool ok = users <= TT_DSV41_RING_WRITE_USERS && rows == TT_DSV41_STEP_USER_ROWS;
    for (uint32_t k = 0; ok && k < users; ++k) {
        const TtDsv41RingUser &u = user[k];
        ok = u.group < TT_DSV41_ENGRAM_MAX_GROUPS && u.row <= TT_DSV41_WAVE_ROWS - rows &&
             u.position <= TT_DSV41_ROPE_POSITIONS - rows && u.window_addr != 0u && u.window_addr % 64u == 0u;
    }
    for (uint32_t t = 0; t < TT_DSV41_SHARED_TILES; ++t) {
        ok = ok && plain.addr[t] != 0u && plain.addr[t] % 64u == 0u;
    }
    return ok;
}

// The plain RoPE rows of `rows` rows from `position`: a row's chunks' rows, one a tile of the table.
static void ring_write_rope_reads(uint32_t local, const TtDsv41RopeTiles &plain, uint32_t position, uint32_t rows) {
    for (uint32_t i = 0; i < rows * TT_DSV41_SHARED_TILES; ++i) {
        const uint32_t row = i / TT_DSV41_SHARED_TILES, t = i % TT_DSV41_SHARED_TILES;
        noc_read_on(NOC0_BASE, DSV41_ENGRAM_BUF, local, plain.coord[t], plain.addr[t] + (position + row) * 64u,
                    dsv41_owner_ring_write_rope(row) + t * 64u, 64u, DSV41_ENGRAM_ASK_READ_ID);
    }
}

// Stage `stage`'s reads for a user's `rows` rows: each row's 64 columns a place from the chip's home slot (a place a
// channel), and its ring window's exponent regions from `window`. Returns once they and the reads issued before them
// are in.
static void ring_write_reads(uint32_t local, const TtDsv41RingUser &u, uint32_t rows, uint32_t stage, uint32_t window) {
    constexpr uint32_t row_bytes = TT_DSV41_ENGRAM_PARK_ROW_BYTES;
    const uint32_t home = dsv41_rings_home_dram(u.group, stage) + u.row * row_bytes;
    for (uint32_t i = 0; i < rows * TT_DSV41_BLOCK_CHIPS; ++i) {
        const uint32_t row = i / TT_DSV41_BLOCK_CHIPS, place = i % TT_DSV41_BLOCK_CHIPS;
        noc_read_on(NOC0_BASE, DSV41_ENGRAM_BUF, local, tt_bh_dram_coord(place, 0u), home + row * row_bytes,
                    dsv41_owner_ring_write_kv(row) + place * row_bytes, row_bytes, DSV41_ENGRAM_ASK_READ_ID);
    }
    for (uint32_t b = 0; b < TT_DSV41_ATTN_BLOCKS; ++b) {
        noc_read_on(NOC0_BASE, DSV41_ENGRAM_BUF, local, u.window_coord, window + b * TT_DSV41_WINDOW_BLOCK_BYTES,
                    dsv41_owner_ring_write_exps(b), TT_DSV41_WINDOW_BLOCK_EXPS, DSV41_ENGRAM_ASK_READ_ID);
    }
    engram_wait_done(DSV41_ENGRAM_ASK_READ_ID);
    FENCE(); // The rows landed behind the data cache.
}

// The window entries of a stage's `rows` rows, in: a main row's kernel (kv_entry_make) on this thread, its math
// thread's steps issued here.
static void ring_write_entries(uint32_t rows, uint32_t stage) {
    for (uint32_t row = 0; row < rows; ++row) {
        const KvEntryAt at{DataFormat::BF16, dsv41_owner_ring_write_norm(stage), dsv41_owner_ring_write_kv(row),
                           dsv41_owner_ring_write_rope(row), TT_DSV41_OWNER_RING_WRITE_TOTAL_ADDR};
        kv_entry_make<ring_write_adc>(
            at, dsv41_owner_ring_write_entry(row),
            [] {
                kv_squares_math();
                wait_tensix(WAIT_SFPU);
            },
            [](float r) {
                kv_entry_math(std::bit_cast<uint32_t>(r));
                wait_tensix(WAIT_SFPU);
            });
    }
}

// Row `row`'s entry laid for its writes at slot `slot`: each chunk's datums by chunk, its exponent into the window's
// staged region. Returns where its last exponent went.
static uint32_t ring_write_lay_row(uint32_t row, uint32_t slot) {
    constexpr uint32_t chunks = TT_DSV41_ATTN_CHUNKS, block = TT_DSV41_ATTN_BLOCK_CHUNKS;
    const uint32_t entry = dsv41_owner_ring_write_entry(row);
    uint32_t exponent = 0;
    for (uint32_t c = 0; c < chunks; ++c) {
        copy_words((void *)dsv41_owner_ring_write_datums(c, row), (const volatile void *)(entry + chunks + c * 16u),
                   16u);
        exponent = dsv41_owner_ring_write_exps(c / block) + dsv41_window_exp_at(c % block, slot);
        *(volatile uint8_t *)exponent = *(const volatile uint8_t *)(entry + c);
    }
    return exponent;
}

// The `rows` entries laid for their writes (ring_write_lay_row), row j's slot that of position `position` + j.
static void ring_write_lay(uint32_t position, uint32_t rows) {
    uint32_t last = 0;
    for (uint32_t row = 0; row < rows; ++row) {
        last = ring_write_lay_row(row, dsv41_user_slot(position, 0u, row));
    }
    settle(last & ~3u);
}

// The laid rows to the ring window at `window` on DRAM channel `coord`, acknowledged: each run of slots in a window
// tile (dsv41_write_run_rows) a write a chunk of its rows' datums, then the exponent regions whole.
static void ring_write_writes(uint32_t local, uint32_t coord, uint32_t window, uint32_t position, uint32_t rows) {
    for (uint32_t j = 0; j < rows; j += dsv41_write_run_rows(position, rows, j)) {
        const uint32_t slot = dsv41_user_slot(position, 0u, j), bytes = dsv41_write_run_rows(position, rows, j) * 16u;
        for (uint32_t c = 0; c < TT_DSV41_ATTN_CHUNKS; ++c) {
            engram_write(local, coord, window + dsv41_window_datums_at(c, slot), dsv41_owner_ring_write_datums(c, j),
                         bytes, DSV41_ENGRAM_WRITE_ID);
        }
    }
    for (uint32_t b = 0; b < TT_DSV41_ATTN_BLOCKS; ++b) {
        engram_write(local, coord, window + b * TT_DSV41_WINDOW_BLOCK_BYTES, dsv41_owner_ring_write_exps(b),
                     TT_DSV41_WINDOW_BLOCK_EXPS, DSV41_ENGRAM_WRITE_ID);
    }
    engram_wait_done(DSV41_ENGRAM_WRITE_ID);
}

// The ring rows' writer (dsv41.h) on an owner's TRISC1, its thread set up (ring_write_thread_setup): `users`
// users' `rows` rows of every stage from the chip's home slots to their ring windows, a user and stage at a time, the
// plain RoPE table's tiles `plain`. False, the job failed (TT_EP32_ERROR_JOB), for users it does not run
// (ring_write_runs).
static bool ring_write(const TtDsv41RingUser *user, uint32_t users, uint32_t rows, const TtDsv41RopeTiles &plain) {
    volatile TtDsv41RingWriteStamps &stamps = *(volatile TtDsv41RingWriteStamps *)TT_DSV41_OWNER_RING_WRITE_STAMPS_ADDR;
    const uint32_t local = noc_local_coord(NOC0_BASE);
    if (!ring_write_runs(user, users, rows, plain)) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return false;
    }
    uint32_t reading = 0, making = 0, laying = 0, writing = 0;
    stamps.begun = wall_clock();
    for (uint32_t stage = 0; stage < TT_DSV41_DRAFT_STAGES; ++stage) {
        noc_read_on(NOC0_BASE, DSV41_ENGRAM_BUF, local, tt_bh_dram_coord(stage, 0u),
                    uint32_t(dsv41_dram_draft_kv_norm_addr(stage)), dsv41_owner_ring_write_norm(stage),
                    TT_DSV41_KV_NORM_LAYER_BYTES, DSV41_ENGRAM_ASK_READ_ID);
    }
    for (uint32_t n = 0; n < users * TT_DSV41_DRAFT_STAGES; ++n) {
        const uint32_t stage = n % TT_DSV41_DRAFT_STAGES, at = n / TT_DSV41_DRAFT_STAGES << 16 | stage << 8;
        const TtDsv41RingUser &u = user[n / TT_DSV41_DRAFT_STAGES];
        const uint32_t window = dsv41_ring_window(u.window_addr, u.layers, stage), begin = wall_clock();
        stamps.at = at | TT_DSV41_RING_WRITE_AT_READ;
        if (stage == 0u) {
            ring_write_rope_reads(local, plain, u.position, rows);
        }
        ring_write_reads(local, u, rows, stage, window);
        const uint32_t read = wall_clock();
        stamps.at = at | TT_DSV41_RING_WRITE_AT_MAKE;
        ring_write_entries(rows, stage);
        const uint32_t made = wall_clock();
        ring_write_lay(u.position, rows);
        const uint32_t laid = wall_clock();
        stamps.at = at | TT_DSV41_RING_WRITE_AT_WRITE;
        ring_write_writes(local, u.window_coord, window, u.position, rows);
        reading += read - begin;
        making += made - read;
        laying += laid - made;
        writing += wall_clock() - laid;
    }
    stamps.read = reading;
    stamps.made = making;
    stamps.laid = laying;
    stamps.written = writing;
    stamps.done = wall_clock();
    stamps.at = TT_DSV41_RING_WRITE_AT_DONE;
    return true;
}

// The writer's leaf job (TtDsv41RingWriteJob), on TRISC1: its word back once the last pack and write are done.
extern "C" void dsv41_ring_write_main() {
    TtDsv41RingWriteJob job;
    copy_words(&job, (const volatile TtDsv41RingWriteJob *)mailbox_pop(MAILBOX_BRISC), sizeof(job));
    ring_write_thread_setup();
    (void)ring_write(job.user, job.users, job.user_rows, job.plain);
    mailbox_push(MAILBOX_BRISC, 0u);
}

TT_TRISC_ENTRY(dsv41_ring_write_start, dsv41_ring_write_main);

// BRISC's part of the leaf job: TRISC1 launched with it, and halted once its word is back.
static void dsv41_ring_write_owner(const volatile TtDsv41RingWriteJob &posted) {
    trisc_launch(1u, dsv41_ring_write_start);
    mailbox_push(MAILBOX_TRISC(1u), (uint32_t)&posted);
    (void)mailbox_pop(MAILBOX_TRISC(1u));
    trisc_halt(1u);
}

// The writer's list of the users `of` (dsv41_ring_write_users, which alone says which rows are a user's) on a chip of
// shape `shape`: each user_rows consecutive rows of one group (a wave: dsv41_rings_home_shape_runs) from its row
// there, at the step's position `positions` holds for it. Their windows are ring_write_lines'.
#if TT_DSV41_LOWLAT
// Under the pairs (`pairs`; dsv41_ring_write_stream_users' users) a pair's second user is its first's rows on: the
// lookups of the writer's owner read the first's line alone. A user's rows lie by `home_rows` rows a home group
// (dsv41_rings_home_rows): by heads the users are the block's and their rows its.
static void ring_write_list(const Dsv41Shape &shape, const Dsv41OwnerUsers &of, const EngramPositions &positions,
                            bool pairs, uint32_t home_rows, TtDsv41RingUser *user) {
    for (uint32_t k = 0; k < of.count; ++k) {
        const uint32_t row = (of.first + k) * shape.user_rows;
        const uint32_t position =
            dsv41_pair_follows(pairs, k) ? positions[of.first + k - 1u] + shape.user_rows : positions[of.first + k];
        user[k] = {row / home_rows, row % home_rows, position, 0u, 0u, 0u};
    }
}
#else
static void ring_write_list(const Dsv41Shape &shape, const Dsv41OwnerUsers &of, const EngramPositions &positions,
                            TtDsv41RingUser *user) {
    for (uint32_t k = 0; k < of.count; ++k) {
        const uint32_t chip_row = (of.first + k) * shape.user_rows;
        user[k] = {chip_row / shape.wave_rows, chip_row % shape.wave_rows, positions[of.first + k], 0u, 0u, 0u};
    }
}
#endif

// A word of a row's entry from its windows' line at `line`.
static uint32_t ring_write_entry_word(uint32_t line, uint32_t offset) {
    return PHYS_RD32(line + offset - TT_DSV41_ROW_ENTRY_WINDOWS_AT);
}

// The `users` users' windows from their first rows' entries (the line at TT_DSV41_ROW_ENTRY_WINDOWS_AT, a user a DRAM
// channel in turn) and the plain table's tiles from the schedule's line, into `user` and `plain`. False, the job
// failed (TT_EP32_ERROR_JOB), for a schedule no host wrote or a user that is not a run alone: a run's users share a
// window, which two owners' writers would read and write back over each other.
#if TT_DSV41_LOWLAT
// Under the pairs (`pairs`) the users are pairs in turn, each a run of its two users on one window, which this one
// writer writes a user at a time: any other run fails the job. A user's first row's entry is that of its row among
// the rows the chip attends, `home_rows` a home group (ring_write_list).
static bool ring_write_lines(uint32_t local, const Dsv41Shape &shape, TtDsv41RingUser *user, uint32_t users, bool pairs,
                             uint32_t home_rows, TtDsv41RopeTiles &plain) {
#else
static bool ring_write_lines(uint32_t local, const Dsv41Shape &shape, TtDsv41RingUser *user, uint32_t users,
                             TtDsv41RopeTiles &plain) {
#endif
    const uint32_t schedule = poll_word(TT_DSV41_OWNER_SCHEDULE_ADDR);
    if (schedule == 0u || schedule % 64u != 0u) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return false;
    }
    for (uint32_t k = 0; k < users; ++k) {
#if TT_DSV41_LOWLAT
        const uint32_t chip_row = user[k].group * home_rows + user[k].row;
#else
        const uint32_t chip_row = user[k].group * shape.wave_rows + user[k].row;
#endif
        noc_read_on(NOC0_BASE, DSV41_ENGRAM_BUF, local, tt_bh_dram_coord(k % TT_BH_DRAM_CHANNELS, 0u),
                    TT_DSV41_ROWS_DRAM_ADDR + chip_row * TT_DSV41_ROW_ENTRY_BYTES + TT_DSV41_ROW_ENTRY_WINDOWS_AT,
                    dsv41_owner_ring_step_entry(k), 64u, DSV41_ENGRAM_ASK_READ_ID);
    }
    noc_read_on(NOC0_BASE, DSV41_ENGRAM_BUF, local, tt_bh_dram_coord(0u, 0u), schedule + TT_DSV41_ROPE_PLAIN_AT,
                TT_DSV41_OWNER_RING_STEP_PLAIN_ADDR, sizeof(TtDsv41RopeTiles), DSV41_ENGRAM_ASK_READ_ID);
    engram_wait_done(DSV41_ENGRAM_ASK_READ_ID);
    FENCE(); // The lines landed behind the data cache.
    copy_words(&plain, (const volatile TtDsv41RopeTiles *)TT_DSV41_OWNER_RING_STEP_PLAIN_ADDR, sizeof(plain));
    bool alone = true;
    for (uint32_t k = 0; k < users; ++k) {
        const uint32_t line = dsv41_owner_ring_step_entry(k);
#if TT_DSV41_LOWLAT
        const uint32_t run_row = dsv41_pair_follows(pairs, k) ? shape.user_rows : 0u;
        const uint32_t run_rows = pairs ? 2u * shape.user_rows : shape.user_rows;
        alone = alone && ring_write_entry_word(line, __builtin_offsetof(TtDsv41RowEntry, run_row)) == run_row &&
                ring_write_entry_word(line, __builtin_offsetof(TtDsv41RowEntry, run_rows)) == run_rows;
#else
        alone = alone && ring_write_entry_word(line, __builtin_offsetof(TtDsv41RowEntry, run_row)) == 0u &&
                ring_write_entry_word(line, __builtin_offsetof(TtDsv41RowEntry, run_rows)) == shape.user_rows;
#endif
        user[k].window_coord = ring_write_entry_word(line, __builtin_offsetof(TtDsv41RowEntry, window_coord));
        user[k].window_addr = ring_write_entry_word(line, __builtin_offsetof(TtDsv41RowEntry, window_addr));
        user[k].layers = ring_write_entry_word(line, __builtin_offsetof(TtDsv41RowEntry, layers));
    }
    if (!alone) {
        ep32_fail(TT_EP32_ERROR_JOB);
    }
    return alone;
}

// Where group `group`'s home flags lie for this owner, as of now: its own on the landed flags' owner, else that
// owner's pulled by a NoC read.
static uint32_t ring_home_flags(const TtDsv41EngramOwnerJob &job, uint32_t local, uint32_t group) {
    const uint32_t held = dsv41_owner_ring_rows_flag(group, 0u, 0u);
    if (job.asker % TT_DSV41_CHIP_OWNERS == TT_DSV41_ENGRAM_LANDED) {
        return held;
    }
    noc_read_on(NOC0_BASE, DSV41_ENGRAM_BUF, local, job.owner_coord[TT_DSV41_ENGRAM_LANDED], held,
                TT_DSV41_OWNER_RING_STEP_FLAGS_ADDR, TT_DSV41_RING_HOME_FLAGS * TT_EP32_FLAG_STRIDE,
                DSV41_ENGRAM_ASK_READ_ID);
    engram_wait_done(DSV41_ENGRAM_ASK_READ_ID);
    return TT_DSV41_OWNER_RING_STEP_FLAGS_ADDR;
}

// Whether each of a group's home flags at `flags` meets `test`.
template<typename Test> static bool ring_home_all(uint32_t flags, Test test) {
    bool all = true;
    for (uint32_t i = 0; i < TT_DSV41_RING_HOME_FLAGS; ++i) {
        all = all && test(poll_word(flags + i * TT_EP32_FLAG_STRIDE));
    }
    return all;
}

// Waits by order until every piece of `group` is at home under `nonce`. False, the job failed
// (TT_EP32_ERROR_DRAFT_HOME), at a flag past it.
static bool ring_home_await(const TtDsv41EngramOwnerJob &job, uint32_t local, uint32_t group, uint32_t nonce) {
    for (;;) {
        const uint32_t flags = ring_home_flags(job, local, group);
        if (ring_home_all(flags, [=](uint32_t flag) { return flag == nonce; })) {
            return true;
        }
        if (!ring_home_all(flags, [=](uint32_t flag) { return flag == nonce || tt_nonce_before(flag, nonce); })) {
            ep32_fail(TT_EP32_ERROR_DRAFT_HOME);
            return false;
        }
    }
}

// Whether `group`'s home flags still show `nonce`, now that the writer has read its rows. False, the job failed
// (TT_EP32_ERROR_DRAFT_HOME), otherwise.
static bool ring_home_held(const TtDsv41EngramOwnerJob &job, uint32_t local, uint32_t group, uint32_t nonce) {
    if (ring_home_all(ring_home_flags(job, local, group), [=](uint32_t flag) { return flag == nonce; })) {
        return true;
    }
    ep32_fail(TT_EP32_ERROR_DRAFT_HOME);
    return false;
}

// Whether `check` holds for each group the `users` users lie in, a group once (a group's users are consecutive).
template<typename Check> static bool ring_write_groups(const TtDsv41RingUser *user, uint32_t users, Check check) {
    bool ok = true;
    for (uint32_t k = 0; ok && k < users; ++k) {
        ok = (k != 0u && user[k].group == user[k - 1u].group) || check(user[k].group);
    }
    return ok;
}

// The ring rows' writer in the step (dsv41.h), on an owner's TRISC1 after its gather and its sender, in a launch of
// `passes` passes: its users (dsv41_ring_write_users) at `positions`, once their groups' rows are at home under the
// layer after the last pass, written to their ring windows (ring_write); then the flags must still show that layer.
// An owner with no user writes nothing. Returns once its last pack and write are done, or the job has failed.
static void ring_write_step(const TtDsv41EngramOwnerJob &job, uint32_t passes, const EngramPositions &positions) {
    volatile TtDsv41RingWriteStamps &stamps = *(volatile TtDsv41RingWriteStamps *)TT_DSV41_OWNER_RING_WRITE_STAMPS_ADDR;
#if TT_DSV41_LOWLAT
    const Dsv41Shape shape = dsv41_bench_shape(job.users, job.user_rows, job.bench_wave_rows);
#else
    const Dsv41Shape shape = dsv41_step_shape(job.users, job.user_rows);
#endif
    const uint32_t local = noc_local_coord(NOC0_BASE), nonce = tt_nonce_add(job.nonce, passes), begin = wall_clock();
#if TT_DSV41_LOWLAT
    const bool pairs = owner_pairs(), heads = owner_heads();
    const uint32_t owner = job.asker % TT_DSV41_CHIP_OWNERS, home_rows = dsv41_rings_home_rows(shape, heads);
    // By heads an owner writes its column rows' users of the block, on every chip. Otherwise a chip that homes no row
    // of the block (Dsv41Shape homes) has no user and no ring.
    const Dsv41OwnerUsers of =
        heads ? dsv41_ring_write_heads_users(shape, owner) : dsv41_ring_write_stream_users(pairs, shape, owner);
    const uint32_t users = heads || job.place % TT_DSV41_BLOCK_CHIPS < shape.homes ? of.count : 0u;
#else
    const Dsv41OwnerUsers of = dsv41_ring_write_users(shape, job.asker % TT_DSV41_CHIP_OWNERS);
    const uint32_t users = of.count;
#endif
    TtDsv41RingUser user[TT_DSV41_RING_WRITE_USERS];
    TtDsv41RopeTiles plain;
    if (users > TT_DSV41_RING_WRITE_USERS) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    if (users == 0u) {
        stamps.at = TT_DSV41_RING_WRITE_AT_DONE;
        return;
    }
    stamps.at = TT_DSV41_RING_WRITE_AT_HOME;
#if TT_DSV41_LOWLAT
    ring_write_list(shape, of, positions, pairs, home_rows, user);
#else
    ring_write_list(shape, of, positions, user);
#endif
    const auto home = [&](uint32_t group) { return ring_home_await(job, local, group, nonce); };
#if TT_DSV41_LOWLAT
    if (!ring_write_lines(local, shape, user, users, pairs, home_rows, plain) ||
        !ring_write_groups(user, users, home)) {
#else
    if (!ring_write_lines(local, shape, user, users, plain) || !ring_write_groups(user, users, home)) {
#endif
        return;
    }
    stamps.waited = wall_clock() - begin;
    if (dsv41_step_control() == TT_DSV41_CONTROL_MARK_EARLY) {
        dsv41_control_idle(TT_DSV41_CONTROL_WRITER_CYCLES);
    }
    ring_write_thread_setup();
    if (ring_write(user, users, shape.user_rows, plain)) {
        (void)ring_write_groups(user, users, [&](uint32_t group) { return ring_home_held(job, local, group, nonce); });
    }
}

// The drafter's part of an owner's TRISC1 in a launch of `passes` passes with the rings (TT_DSV41_STEP_RINGS), after
// its lookups, `done` the steps a looped launch has run: the means' gather, then on the landed flags' owner the ring
// rows' kv to their home chips, then its users' rows from their home slots to their ring windows, at the step's
// `positions`. Returns early once the job has failed.
static void dsv41_draft_run(const TtDsv41EngramOwnerJob &job, uint32_t passes, uint32_t done,
                            const EngramPositions &positions) {
#if TT_DSV41_LOWLAT
    const Dsv41Shape shape = dsv41_bench_shape(job.users, job.user_rows, job.bench_wave_rows);
#else
    const Dsv41Shape shape = dsv41_step_shape(job.users, job.user_rows);
#endif
    if (((const volatile TtEp32Result *)TT_EP32_RESULT_ADDR)->error != TT_EP32_ERROR_NONE) {
        return;
    }
#if TT_DSV41_LOWLAT
    if (!dsv41_rings_home_shape_runs(shape) || (owner_heads() && !dsv41_rings_heads_run(shape))) {
#else
    if (!dsv41_rings_home_shape_runs(shape)) {
#endif
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    Dsv41Producer p =
        dsv41_producer(TT_DSV41_OWNER_MEANS_LINES_ADDR, NOC0_BASE, DSV41_ENGRAM_CLAIM_ID, DSV41_ENGRAM_CREDIT_ID);
    if (!dsv41_means_run(job, p, passes)) {
        return;
    }
    if (job.asker % TT_DSV41_CHIP_OWNERS == TT_DSV41_ENGRAM_LANDED) {
        ring_rows_send(job, p, passes, done);
    }
    if (!dsv41_job_failed()) {
        ring_write_step(job, passes, positions);
    }
}

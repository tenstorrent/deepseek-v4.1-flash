// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// DeepSeek V4.1 Flash's Engram on device: the tables and the lookups. Included by
// dsv41_fw.cpp, grouped by the tile that runs each part.

// A worker's part of a table's fill (TtDsv41EngramFillJob).
#define DSV41_ENGRAM_FILL_ID 0u

static void dsv41_engram_fill(const volatile TtDsv41EngramFillJob &job) {
    constexpr uint32_t row_words = TT_DSV41_ENGRAM_ROW_BYTES / 4u;
    const uint32_t bucket = job.bucket, first = job.first, count = job.count, stage = job.stage_addr;
    if (count == 0u || job.module >= TT_DSV41_ENGRAM_MODULES || stage % 64u || first / TT_BH_DRAM_CHANNELS % 4u ||
        first >= TT_DSV41_ENGRAM_BUCKET_MAX_ROWS ||
        count - 1u > (TT_DSV41_ENGRAM_BUCKET_MAX_ROWS - 1u - first) / TT_BH_DRAM_CHANNELS) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    const uint32_t local = noc_local_coord(NOC0_BASE), base = dsv41_engram_row_dram(job.module, first);
    const uint32_t begin = wall_clock();
    for (uint32_t done = 0; done < count; done += TT_DSV41_ENGRAM_FILL_ROWS) {
        const uint32_t n = count - done < TT_DSV41_ENGRAM_FILL_ROWS ? count - done : TT_DSV41_ENGRAM_FILL_ROWS;
        // The stage is the write before's until that has left L1.
        noc_wait_accepted(NOC0_BASE, NOC_WRITE_BUF);
        while (!noc_writes_sent(NOC0_BASE, DSV41_ENGRAM_FILL_ID)) {
        }
        volatile uint32_t *words = (volatile uint32_t *)stage;
        for (uint32_t r = 0; r < n; ++r) {
            const uint32_t row = first + (done + r) * TT_BH_DRAM_CHANNELS;
            for (uint32_t w = 0; w < row_words; ++w) {
                *words++ = dsv41_engram_synthetic_word(bucket, row, w);
            }
        }
        noc_write(NOC0_BASE, local, job.coord, base + done * TT_DSV41_ENGRAM_ROW_BYTES, stage,
                  (n * TT_DSV41_ENGRAM_ROW_BYTES + 63u) & ~63u, DSV41_ENGRAM_FILL_ID, true);
    }
    noc_wait_done(NOC0_BASE, DSV41_ENGRAM_FILL_ID);
    *(volatile uint32_t *)job.cycles_addr = wall_clock() - begin;
}

// The lookups on an owner tile (TtDsv41EngramOwnerJob), on its TRISC1: the asker, then on the server's tile the
// server. In the step the tile's other cores hold NoC 1 and NoC 0's read, write and atomic initiators (the owner's
// TRISC0 and its park, the hc_fn broadcaster or the dealer), so every request of the lookups goes out on NoC 0's
// initiator DSV41_ENGRAM_BUF, one after another: the asker's reads, its writes and claims, its piece and its credit
// reads, and the server's rows' reads, its claims, its credit reads, its pieces and its writes.
#define DSV41_ENGRAM_ASK_READ_ID 4u
#define DSV41_ENGRAM_ASK_ID 11u
#define DSV41_ENGRAM_ASK_PUT_ID 12u
#define DSV41_ENGRAM_ASK_CREDIT_ID 13u
#define DSV41_ENGRAM_READ_ID 1u
#define DSV41_ENGRAM_CLAIM_ID 2u
#define DSV41_ENGRAM_CREDIT_ID 3u
#define DSV41_ENGRAM_PUT_ID 5u
#define DSV41_ENGRAM_WRITE_ID 6u
#define DSV41_ENGRAM_BUF 3u

static volatile TtDsv41EngramStamps &engram_stamps(uint32_t step) {
    return *(volatile TtDsv41EngramStamps *)(TT_DSV41_ENGRAM_STAMPS_ADDR + step * sizeof(TtDsv41EngramStamps));
}

// Waits until the initiator is free and the reads, or the acknowledged writes and atomics, under `id` are done.
static void engram_wait_done(uint32_t id) {
    noc_wait_accepted(NOC0_BASE, DSV41_ENGRAM_BUF);
    while (!noc_idle(NOC0_BASE, id)) {
    }
}

// An acknowledged write of local [src, src + bytes) to `dst` at `coord` under `id`.
static void engram_write(uint32_t local, uint32_t coord, uint32_t dst, uint32_t src, uint32_t bytes, uint32_t id) {
    noc_write_ctrl_on(NOC0_BASE, DSV41_ENGRAM_BUF, NOC_CMD_WR | NOC_CMD_RESP_MARKED, local, coord, dst, src, bytes, id);
}

// Ticks since the start of the step the go line holds.
static uint32_t engram_step_ticks() {
    return wall_clock() - PHYS_RD32(TT_DSV41_ENGRAM_GO_ADDR);
}

// An asker's rows' compressed ids, row u's the newest first.
using EngramIds = uint32_t[TT_DSV41_OWNER_USERS][TT_DSV41_ENGRAM_NGRAM];

// The step's positions of a chip's users, by the user's number on its chip: each its line's (its first row's) as the
// asker read it for the step's ids, before the step's accept moves it. The ring rows' writer takes its users' from it.
using EngramPositions = uint32_t[TT_DSV41_MAX_CHIP_USERS];

// The bench's ids of step `step`: dsv41_engram_synthetic_id of positions step + 3 down to step.
static void engram_synthetic_ids(const TtDsv41EngramOwnerJob &job, uint32_t step, EngramIds &ids) {
    for (uint32_t i = 0; i < job.users / TT_DSV41_CHIP_OWNERS * TT_DSV41_ENGRAM_NGRAM; ++i) {
        const uint32_t u = i / TT_DSV41_ENGRAM_NGRAM, back = i % TT_DSV41_ENGRAM_NGRAM;
        ids[u][back] = dsv41_engram_synthetic_id(job.nonce, job.asker, u, step + TT_DSV41_ENGRAM_NGRAM - 1u - back);
    }
}

// The step's ids: a row's token's and those of its user's rows before it, then of the user's history, the
// tokens before its anchor. For the users of the asker's rows: each one's line (TtDsv41UserLine) from the column
// owner of its rows, read in place on this tile and pulled from the chip's other owner, again until every line's step
// word shows `nonce`; then, of each token an id is made from, its line of the map from DRAM (dsv41_engram_map_dram).
// Those users' positions go to `positions` as their lines hold them then. False, the job failed (TT_EP32_ERROR_JOB),
// at users or tokens over more lines than the tile keeps or a token past the vocabulary.
static bool engram_token_ids(const TtDsv41EngramOwnerJob &job, uint32_t local, uint32_t nonce, EngramIds &ids,
                             EngramPositions &positions) {
    constexpr uint32_t history = TT_DSV41_ENGRAM_HISTORY_IDS;
#if TT_DSV41_LOWLAT
    const Dsv41Shape shape = dsv41_bench_shape(job.users, job.user_rows, job.bench_wave_rows);
    const uint32_t owner = job.asker % TT_DSV41_CHIP_OWNERS, column_rows = dsv41_job_column_rows(job);
#else
    const Dsv41Shape shape = dsv41_step_shape(job.users, job.user_rows);
    const uint32_t owner = job.asker % TT_DSV41_CHIP_OWNERS, column_rows = dsv41_owner_column_rows(job.users);
#endif
    const uint32_t user_rows = shape.user_rows, slots = user_rows + history;
    const uint32_t first = owner * shape.owner_rows / user_rows, end = (owner + 1u) * shape.owner_rows;
    const uint32_t users = (end + user_rows - 1u) / user_rows - first;
    const volatile TtDsv41UserLine *line[TT_DSV41_ENGRAM_USER_LINES];
    if (users > TT_DSV41_ENGRAM_USER_LINES || users * slots > TT_DSV41_ENGRAM_MAP_LINES) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return false;
    }
    for (bool whole = false; !whole;) {
        for (uint32_t k = 0; k < users; ++k) {
            const uint32_t row = dsv41_chip_block_row(shape, job.place % TT_DSV41_BLOCK_CHIPS, (first + k) * user_rows);
            const uint32_t held = dsv41_owner_user_line(row % column_rows / user_rows);
            line[k] = (const volatile TtDsv41UserLine *)held;
            if (row / column_rows != owner) {
                const uint32_t pulled = TT_DSV41_ENGRAM_USER_LINES_ADDR + k * uint32_t(sizeof(TtDsv41UserLine));
                noc_read_on(NOC0_BASE, DSV41_ENGRAM_BUF, local, job.owner_coord[row / column_rows], held, pulled,
                            sizeof(TtDsv41UserLine), DSV41_ENGRAM_ASK_READ_ID);
                line[k] = (const volatile TtDsv41UserLine *)pulled;
            }
        }
        engram_wait_done(DSV41_ENGRAM_ASK_READ_ID);
        FENCE();
        whole = true;
        for (uint32_t k = 0; k < users; ++k) {
            whole = whole && line[k]->step == nonce;
        }
    }
    for (uint32_t k = 0; k < users; ++k) {
        positions[first + k] = line[k]->position;
    }
    // A user's slots: its rows' tokens, then its history. Those of the rows past the asker's last make no id of its.
    const auto slot_token = [&](uint32_t i) {
        const uint32_t s = i % slots;
        const uint32_t token = s < user_rows ? line[i / slots]->token[s] : line[i / slots]->history[s - user_rows];
        // A staged id is an image's row, a prefill launch's or decode's tail's: its lookups' token is the pad's
        // (dsv41_engram_lookup_token).
        return dsv41_dram_staged_id(token) ? TT_DSV41_ENGRAM_PAD_TOKEN : token;
    };
    const auto slot_read = [&](uint32_t i) {
        return i % slots >= user_rows || (first + i / slots) * user_rows + i % slots < end;
    };
    for (uint32_t i = 0; i < users * slots; ++i) {
        if (!slot_read(i)) {
            continue;
        }
        const uint32_t token = slot_token(i);
        if (token >= TT_DSV41_VOCAB) {
            ep32_fail(TT_EP32_ERROR_JOB);
            return false;
        }
        noc_read_on(NOC0_BASE, DSV41_ENGRAM_BUF, local, tt_bh_dram_coord(0u, i % TT_BH_DRAM_ENDPOINTS),
                    dsv41_engram_map_dram(token) & ~63u, TT_DSV41_ENGRAM_MAP_LINES_ADDR + i * 64u, 64u,
                    DSV41_ENGRAM_ASK_READ_ID);
    }
    engram_wait_done(DSV41_ENGRAM_ASK_READ_ID);
    FENCE();
    const auto slot_id = [&](uint32_t i) {
        return PHYS_RD32(TT_DSV41_ENGRAM_MAP_LINES_ADDR + i * 64u + dsv41_engram_map_dram(slot_token(i)) % 64u);
    };
    for (uint32_t i = 0; i < shape.owner_rows * TT_DSV41_ENGRAM_NGRAM; ++i) {
        const uint32_t u = i / TT_DSV41_ENGRAM_NGRAM, back = i % TT_DSV41_ENGRAM_NGRAM;
        const uint32_t row = owner * shape.owner_rows + u, before = row % user_rows;
        const uint32_t user = (row / user_rows - first) * slots;
        ids[u][back] = slot_id(user + (back <= before ? before - back : user_rows + back - before - 1u));
    }
    return true;
}

// The step's request at TT_DSV41_ENGRAM_REQUEST_ADDR: each row's bucket rows of both modules from its ids. False, the
// job failed (TT_EP32_ERROR_JOB), at an id past the compressed vocabulary.
static bool engram_hash_rows(const TtDsv41EngramOwnerJob &job, const EngramIds &ids) {
    const volatile TtDsv41EngramHash *hashes = (const volatile TtDsv41EngramHash *)TT_DSV41_ENGRAM_HASH_ADDR;
    const uint32_t users = job.users / TT_DSV41_CHIP_OWNERS;
    for (uint32_t i = 0; i < users * TT_DSV41_ENGRAM_NGRAM; ++i) {
        if (ids[i / TT_DSV41_ENGRAM_NGRAM][i % TT_DSV41_ENGRAM_NGRAM] >= TT_DSV41_ENGRAM_COMPRESSED_VOCAB) {
            ep32_fail(TT_EP32_ERROR_JOB);
            return false;
        }
    }
    for (uint32_t m = 0; m < TT_DSV41_ENGRAM_MODULES; ++m) {
        TtDsv41EngramHash hash;
        copy_words(&hash, hashes + m, sizeof(hash));
        for (uint32_t u = 0; u < users; ++u) {
            uint32_t rows[TT_DSV41_ENGRAM_LOOKUPS];
            dsv41_engram_rows(hash, ids[u], rows);
            for (uint32_t k = 0; k < TT_DSV41_ENGRAM_LOOKUPS; ++k) {
                PHYS_WR32(TT_DSV41_ENGRAM_REQUEST_ADDR + dsv41_engram_request_line(m, k) + 4u * u, rows[k]);
            }
        }
    }
    settle(TT_DSV41_ENGRAM_REQUEST_ADDR +
           dsv41_engram_request_line(TT_DSV41_ENGRAM_MODULES - 1u, TT_DSV41_ENGRAM_LOOKUPS - 1u) + 4u * (users - 1u));
    return true;
}

// The request's lines of the chip's own buckets into its server's table and their flags (the step's nonce, staged at
// TT_DSV41_ENGRAM_ASK_FLAG_ADDR): by the NoC from the other owner, a flag once its line is acknowledged, in place on
// the server.
static void engram_ask_here(const TtDsv41EngramOwnerJob &job, uint32_t local, uint32_t nonce) {
    const uint32_t server = job.owner_coord[TT_DSV41_ENGRAM_SERVER];
    store_settled(TT_DSV41_ENGRAM_ASK_FLAG_ADDR, nonce);
    for (uint32_t m = 0; m < TT_DSV41_ENGRAM_MODULES; ++m) {
        const uint32_t lookup = dsv41_engram_place_lookup(m, job.place);
        if (lookup == TT_DSV41_ENGRAM_LOOKUPS) {
            continue;
        }
        const uint32_t line = TT_DSV41_ENGRAM_REQUEST_ADDR + dsv41_engram_request_line(m, lookup);
        if (job.asker % TT_DSV41_CHIP_OWNERS == TT_DSV41_ENGRAM_SERVER) {
            copy_words((uint32_t *)dsv41_engram_request(m, job.asker), (const volatile uint32_t *)line,
                       TT_DSV41_ENGRAM_LINE_BYTES);
            store_settled(dsv41_engram_request_flag(m, job.asker), nonce);
            continue;
        }
        engram_write(local, server, dsv41_engram_request(m, job.asker), line, TT_DSV41_ENGRAM_LINE_BYTES,
                     DSV41_ENGRAM_ASK_ID);
        engram_wait_done(DSV41_ENGRAM_ASK_ID);
        engram_write(local, server, dsv41_engram_request_flag(m, job.asker), TT_DSV41_ENGRAM_ASK_FLAG_ADDR,
                     TT_EP32_FLAG_STRIDE, DSV41_ENGRAM_ASK_ID);
    }
}

// Waits for every x piece of the chip's of module m under `nonce` (TT_DSV41_ENGRAM_X_FLAGS_ADDR).
static void engram_wait_landed(const TtDsv41EngramOwnerJob &job, uint32_t m, uint32_t nonce) {
#if TT_DSV41_LOWLAT
    const Dsv41Shape shape = dsv41_bench_shape(job.users, job.user_rows, job.bench_wave_rows);
#else
    const Dsv41Shape shape = dsv41_step_shape(job.users, job.user_rows);
#endif
    for (uint32_t g = 0; g < dsv41_engram_groups(shape); ++g) {
        const uint32_t pieces = dsv41_engram_x_pieces(dsv41_engram_group_rows(shape, g));
        for (uint32_t i = 0; i < TT_DSV41_ENGRAM_LOOKUPS * pieces; ++i) {
            while (poll_word(dsv41_engram_x_flag(m, g, i / pieces, i % pieces)) != nonce) {
            }
        }
    }
}

// A section the server makes: lookup `lookup` of `module` (the chip's bucket, of `prime` rows) for group `group`'s
// `rows` rows of the block at global place `first`, under the step's `nonce`.
struct EngramSection {
    uint32_t module, lookup, prime, first, group, rows, nonce;
};

// Whether a request's flag is still this step's or an earlier one's; a later step's (its asker went on before the
// server took this step's line) fails the job.
static bool engram_step_holds(uint32_t flag, uint32_t nonce) {
    if (dsv41_engram_steps_past(flag, nonce) == 0u) {
        return true;
    }
    ep32_fail(TT_EP32_ERROR_ENGRAM_STEP);
    return false;
}

// Waits for `asker`'s line of `module` under `nonce`; false once the step no longer holds.
static bool engram_await_line(uint32_t module, uint32_t asker, uint32_t nonce) {
    for (;;) {
        const uint32_t flag = poll_word(dsv41_engram_request_flag(module, asker));
        if (flag == nonce) {
            return true;
        }
        if (!engram_step_holds(flag, nonce)) {
            return false;
        }
    }
}

// The section's rows: its askers' lines awaited under its nonce, each row's table row read into its slot
// (TT_DSV41_ENGRAM_ROW_SLOTS_ADDR; a row lies at its DRAM address's offset in a 64 B line, kept in `offsets`). Adds
// the ticks spent waiting for the lines to `waited`. False (the job failed) at a row past the bucket or once a line
// may be a later step's.
static bool engram_read_rows(const TtDsv41EngramOwnerJob &job, uint32_t local, const EngramSection &s, uint8_t *offsets,
                             uint32_t &waited) {
#if TT_DSV41_LOWLAT
    const Dsv41Shape shape = dsv41_bench_shape(job.users, job.user_rows, job.bench_wave_rows);
#else
    const Dsv41Shape shape = dsv41_step_shape(job.users, job.user_rows);
#endif
    uint32_t in = TT_DSV41_ENGRAM_ASKERS;
    for (uint32_t r = 0; r < s.rows; ++r) {
        const Dsv41RowHome home = dsv41_row_home(shape, dsv41_engram_block_row(shape, s.group, r));
        const uint32_t asker = job.block_chips[s.first + home.place] * TT_DSV41_CHIP_OWNERS + home.owner;
        const uint32_t begin = wall_clock();
        if (asker != in && !engram_await_line(s.module, asker, s.nonce)) {
            return false;
        }
        waited += asker != in ? wall_clock() - begin : 0u;
        in = asker;
        const uint32_t row = ((const volatile uint32_t *)dsv41_engram_request(s.module, asker))[home.user];
        if (row >= s.prime) {
            ep32_fail(TT_EP32_ERROR_PIECE);
            return false;
        }
        const uint32_t addr = dsv41_engram_row_dram(s.module, row);
        offsets[r] = uint8_t(addr % 64u);
        noc_read_on(NOC0_BASE, DSV41_ENGRAM_BUF, local,
                    tt_bh_dram_coord(row % TT_BH_DRAM_CHANNELS, r % TT_BH_DRAM_ENDPOINTS), addr & ~63u,
                    TT_DSV41_ENGRAM_ROW_SLOTS_ADDR + r * TT_DSV41_ENGRAM_ROW_SLOT_BYTES, TT_DSV41_ENGRAM_ROW_SLOT_BYTES,
                    DSV41_ENGRAM_READ_ID);
    }
    engram_wait_done(DSV41_ENGRAM_READ_ID);
    // The lines were the step's while their rows were taken.
    for (uint32_t i = 0; i < TT_DSV41_BLOCK_CHIPS * TT_DSV41_CHIP_OWNERS; ++i) {
        const uint32_t asker =
            job.block_chips[s.first + i / TT_DSV41_CHIP_OWNERS] * TT_DSV41_CHIP_OWNERS + i % TT_DSV41_CHIP_OWNERS;
        if (!engram_step_holds(poll_word(dsv41_engram_request_flag(s.module, asker)), s.nonce)) {
            return false;
        }
    }
    return true;
}

// The rows in their slots laid out as the x section at TT_DSV41_ENGRAM_SECTION_ADDR (dsv41_shared_x_exponent and
// dsv41_shared_x_datums, where a row's chunks lie a fixed step apart), once the section before has left it.
static void engram_lay_section(uint32_t rows, const uint8_t *offsets) {
    constexpr uint32_t chunks = TT_DSV41_ENGRAM_ROW_CHUNKS, most = TT_DSV41_SHARED_MAX_BLOCKS;
    static_assert(dsv41_engram_row_exponent(1u) == dsv41_engram_row_exponent(0u) + 1u &&
                  dsv41_engram_row_datums(1u) == dsv41_engram_row_datums(0u) + TT_MVMUL_TILE_DIM &&
                  dsv41_shared_x_exponent(most, 2u, 17u) - dsv41_shared_x_exponent(most, 1u, 17u) ==
                      dsv41_shared_x_exponent(most, 1u, 0u) &&
                  dsv41_shared_x_datums(chunks, most, 2u, 17u) - dsv41_shared_x_datums(chunks, most, 1u, 17u) ==
                      dsv41_shared_x_exponent(most, 1u, 0u) * TT_MVMUL_TILE_DIM);
    const uint32_t blocks = rows / TT_MVMUL_TILE_DIM, step = dsv41_shared_x_exponent(blocks, 1u, 0u);
    noc_wait_accepted(NOC0_BASE, DSV41_ENGRAM_BUF);
    while (!noc_writes_sent(NOC0_BASE, DSV41_ENGRAM_PUT_ID) || !noc_writes_sent(NOC0_BASE, DSV41_ENGRAM_WRITE_ID)) {
    }
    FENCE(); // The rows landed behind the data cache.
    volatile uint32_t *d = nullptr;
    for (uint32_t r = 0; r < rows; ++r) {
        const uint32_t row = TT_DSV41_ENGRAM_ROW_SLOTS_ADDR + r * TT_DSV41_ENGRAM_ROW_SLOT_BYTES + offsets[r];
        const uint8_t *exponents = (const uint8_t *)(row + dsv41_engram_row_exponent(0u));
        const uint32_t *datums = (const uint32_t *)(row + dsv41_engram_row_datums(0u));
        volatile uint8_t *e =
            (volatile uint8_t *)(TT_DSV41_ENGRAM_SECTION_ADDR + dsv41_shared_x_exponent(blocks, 0u, r));
        d = (volatile uint32_t *)(TT_DSV41_ENGRAM_SECTION_ADDR + dsv41_shared_x_datums(chunks, blocks, 0u, r));
        for (uint32_t c = 0; c < chunks; ++c, datums += 4u, e += step, d += step * 4u) {
            *e = exponents[c];
            d[0] = datums[0];
            d[1] = datums[1];
            d[2] = datums[2];
            d[3] = datums[3];
        }
    }
    // The last store, a chunk's step back from where d stopped.
    settle((uint32_t)(d - step * 4u + 3u));
}

// Puts `pieces` x pieces (32 at most), piece i to the chips of the mask dests(i) but the job's own on lane i % 2, each
// pump's as it has room (its claim and credit reads leave the initiator reserved for the pieces,
// dsv41_producer_reserve): piece i's header and tail are staged at `tails` + (i * TT_EP32_PUMP_NEXT + pump) *
// TT_DSV41_PIECE_STAGE_BYTES, its header by `header` (which sets its bytes and returns where they lie). False, with
// nothing put, when a claim's count is lost.
template<typename Dests, typename Header>
static bool engram_put(const TtDsv41EngramOwnerJob &job, Dsv41Producer &p, uint32_t pieces, uint32_t tails, Dests dests,
                       Header header) {
    uint32_t via[2][TT_EP32_PUMP_NEXT], left[TT_EP32_PUMP_NEXT], count[TT_EP32_PUMP_NEXT];
    for (uint32_t q = 0; q < TT_EP32_PUMP_NEXT; ++q) {
        via[0][q] = 0u;
        via[1][q] = 0u;
        left[q] = 0u;
    }
    uint32_t others = 0;
    for (uint32_t i = 0; i < pieces; ++i) {
        others |= dests(i);
    }
    for (others &= ~(1u << job.chip); others; others &= others - 1u) {
        const uint32_t chip = uint32_t(__builtin_ctz(others));
        via[0][job.pumps.next[0][chip]] |= 1u << chip;
        via[1][job.pumps.next[1][chip]] |= 1u << chip;
    }
    for (uint32_t q = 0; q < TT_EP32_PUMP_NEXT; ++q) {
        for (uint32_t i = 0; i < pieces; ++i) {
            left[q] |= dests(i) & via[i % 2u][q] ? 1u << i : 0u;
        }
        count[q] = uint32_t(__builtin_popcount(left[q]));
    }
    if (!dsv41_claim<DSV41_ENGRAM_BUF>(job.pumps, p, count)) {
        return false;
    }
    for (bool more = true; more;) {
        more = false;
        for (uint32_t q = 0; q < job.pumps.count; ++q) {
            for (; left[q] && dsv41_room<DSV41_ENGRAM_BUF>(job.pumps, p, q); left[q] &= left[q] - 1u) {
                const uint32_t i = uint32_t(__builtin_ctz(left[q]));
                const uint32_t stage = tails + (i * TT_EP32_PUMP_NEXT + q) * TT_DSV41_PIECE_STAGE_BYTES;
                volatile TtDsv41EngramHeader &h = *(volatile TtDsv41EngramHeader *)stage;
                const uint32_t src = header(i, h);
                dsv41_stage_tail(job.pumps, p, q, stage, TT_DSV41_PIECE_ENGRAM_X,
                                 tt_pump_route(0u, 0u, TT_EP32_PUMP_GRID), dests(i) & via[i % 2u][q]);
                dsv41_put(job.pumps, p, q, src, h.bytes, stage, TT_DSV41_PIECE_STAGE_BYTES, DSV41_ENGRAM_BUF,
                          DSV41_ENGRAM_PUT_ID);
            }
            more = more || left[q];
        }
    }
    return true;
}

// engram_put of `pieces` pieces, each to the other chips of the block at global place `first`. Returns whether the
// job's own chip is one of the block's; false too, with nothing put, when a claim's count is lost.
template<typename Header>
static bool engram_put_block(const TtDsv41EngramOwnerJob &job, Dsv41Producer &p, uint32_t first, uint32_t pieces,
                             uint32_t tails, Header header) {
    uint32_t block = 0;
    for (uint32_t place = 0; place < TT_DSV41_BLOCK_CHIPS; ++place) {
        block |= 1u << job.block_chips[first + place];
    }
    return engram_put(job, p, pieces, tails, [=](uint32_t) { return block; }, header) && (block >> job.chip & 1u);
}

// The section sent to its block: to the block's other chips in pieces (engram_put_block); to the server's own chip,
// if it is one of them, written to its DRAM and flagged.
static void engram_send_section(const TtDsv41EngramOwnerJob &job, Dsv41Producer &p, uint32_t local,
                                const EngramSection &s) {
    const uint32_t bytes = dsv41_shared_x_section_bytes(TT_DSV41_ENGRAM_ROW_CHUNKS, s.rows / TT_MVMUL_TILE_DIM);
    const uint32_t pieces = dsv41_engram_x_pieces(s.rows);
    const bool here = engram_put_block(job, p, s.first, pieces, TT_DSV41_ENGRAM_SERVE_TAILS_ADDR,
                                       [&](uint32_t i, volatile TtDsv41EngramHeader &h) {
                                           h.nonce = s.nonce;
                                           h.asker = job.asker;
                                           h.module = s.module;
                                           h.lookup = s.lookup;
                                           h.group = s.group;
                                           h.piece = i;
                                           h.bytes = dsv41_engram_x_piece_bytes(s.rows, i);
                                           return TT_DSV41_ENGRAM_SECTION_ADDR + i * TT_DSV41_ENGRAM_X_PIECE_BYTES;
                                       });
    if (!here) {
        return;
    }
    const uint32_t dram = tt_bh_dram_coord(s.lookup % TT_BH_DRAM_CHANNELS, 0u);
    for (uint32_t done = 0; done < bytes; done += TT_NOC_MAX_BULK_BYTES) {
        const uint32_t n = bytes - done < TT_NOC_MAX_BULK_BYTES ? bytes - done : TT_NOC_MAX_BULK_BYTES;
        engram_write(local, dram, dsv41_engram_x_dram(s.module, s.group, s.lookup) + done,
                     TT_DSV41_ENGRAM_SECTION_ADDR + done, n, DSV41_ENGRAM_WRITE_ID);
    }
    engram_wait_done(DSV41_ENGRAM_WRITE_ID);
    for (uint32_t i = 0; i < pieces; ++i) {
        PHYS_WR32(TT_DSV41_ENGRAM_SERVE_FLAGS_ADDR + i * TT_EP32_FLAG_STRIDE, s.nonce);
    }
    settle(TT_DSV41_ENGRAM_SERVE_FLAGS_ADDR + (pieces - 1u) * TT_EP32_FLAG_STRIDE);
    engram_write(local, job.owner_coord[TT_DSV41_ENGRAM_LANDED], dsv41_engram_x_flag(s.module, s.group, s.lookup, 0u),
                 TT_DSV41_ENGRAM_SERVE_FLAGS_ADDR, pieces * TT_EP32_FLAG_STRIDE, DSV41_ENGRAM_WRITE_ID);
}

// Whether block `block`'s owners ask: every block of decode's launch; of a prefill launch's all but its home block
// (TT_DSV41_PF_ENGRAM_HOME_ADDR), whose chips hold no row.
#if defined(TT_FW_PREFILL)
static bool engram_block_asks(uint32_t block) {
    return block != PHYS_RD32(TT_DSV41_PF_ENGRAM_HOME_ADDR);
}
#else
constexpr bool engram_block_asks(uint32_t) {
    return true;
}
#endif

// The server's step `step`: each module's bucket here for every asking block and group, a section each. False once
// the job has failed (engram_read_rows).
static bool engram_serve(const TtDsv41EngramOwnerJob &job, Dsv41Producer &p, uint32_t local, uint32_t step) {
    const volatile TtDsv41EngramHash *hashes = (const volatile TtDsv41EngramHash *)TT_DSV41_ENGRAM_HASH_ADDR;
#if TT_DSV41_LOWLAT
    const Dsv41Shape shape = dsv41_bench_shape(job.users, job.user_rows, job.bench_wave_rows);
#else
    const Dsv41Shape shape = dsv41_step_shape(job.users, job.user_rows);
#endif
    const uint32_t groups = dsv41_engram_groups(shape);
    uint8_t offsets[TT_DSV41_SHARED_TILE_ROWS];
    for (uint32_t m = 0; m < TT_DSV41_ENGRAM_MODULES; ++m) {
        const uint32_t lookup = dsv41_engram_place_lookup(m, job.place);
        if (lookup == TT_DSV41_ENGRAM_LOOKUPS) {
            continue;
        }
        // A request's row is held under the host-written prime (engram_read_rows): the prime itself under the bucket.
        const uint32_t prime = hashes[m].prime[lookup];
        if (prime == 0u || prime > TT_DSV41_ENGRAM_BUCKET_MAX_ROWS) {
            ep32_fail(TT_EP32_ERROR_JOB);
            return false;
        }
        volatile TtDsv41EngramStamps &stamps = engram_stamps(step);
        uint32_t waited = 0, reading = 0, laying = 0, putting = 0;
        for (uint32_t n = 0; n < job.chips / TT_DSV41_BLOCK_CHIPS * groups; ++n) {
            const uint32_t group = n % groups, at = m << 16 | n << 8;
            if (!engram_block_asks(n / groups)) {
                continue;
            }
#if TT_DSV41_LOWLAT
            if (n / groups * TT_DSV41_BLOCK_CHIPS >= job.ask_chips) {
                continue;
            }
#endif
            const EngramSection s{m,
                                  lookup,
                                  prime,
                                  n / groups * TT_DSV41_BLOCK_CHIPS,
                                  group,
                                  dsv41_engram_group_rows(shape, group),
                                  tt_nonce_add(job.nonce, step + 1u)};
            const uint32_t begin = wall_clock(), before = waited;
            stamps.server_at = at | TT_DSV41_ENGRAM_AT_ROWS;
            if (!engram_read_rows(job, local, s, offsets, waited)) {
                return false;
            }
            const uint32_t read = wall_clock();
            stamps.server_at = at | TT_DSV41_ENGRAM_AT_READ;
            engram_lay_section(s.rows, offsets);
            const uint32_t laid = wall_clock();
            stamps.server_at = at | TT_DSV41_ENGRAM_AT_LAID;
            engram_send_section(job, p, local, s);
            stamps.server_at = at | TT_DSV41_ENGRAM_AT_PUT;
            reading += read - begin - (waited - before);
            laying += laid - read;
            putting += wall_clock() - laid;
            stamps.sections = stamps.sections + 1u;
        }
        stamps.waited = stamps.waited + waited;
        stamps.read = stamps.read + reading;
        stamps.laid = stamps.laid + laying;
        stamps.put = stamps.put + putting;
        stamps.served[m] = engram_step_ticks();
    }
    return true;
}

#if TT_DSV41_LOWLAT
// Whether the job's chip takes x sections: a chip of the blocks that ask (TtDsv41EngramOwnerJob ask_chips).
static bool engram_lands(const TtDsv41EngramOwnerJob &job) {
    return job.place < job.ask_chips;
}
// Whether the job's chip's owners ask: such a chip that homes rows of the launch (dsv41_homes_of).
static bool engram_asks(const TtDsv41EngramOwnerJob &job) {
    return engram_lands(job) && job.place % TT_DSV41_BLOCK_CHIPS < dsv41_homes_of(job.bench_wave_rows);
}
#endif

// Whether the lookups run the job: a shape of the step, the tile its chip's asker, pumps that reach every other chip
// and a block list that names chips, the job's own at its place.
static bool engram_job_runs(const TtDsv41EngramOwnerJob &job) {
#if TT_DSV41_LOWLAT
    // A chip past those that ask serves a step a verify of its launch (engram_serve_verifies), each on the first
    // step's stamps: its job's steps are the launch's verifies, however many.
    const uint32_t most = engram_lands(job) ? TT_DSV41_ENGRAM_MAX_STEPS : 0xFFFFFFFFu;
#else
    const uint32_t most = TT_DSV41_ENGRAM_MAX_STEPS;
#endif
    if (job.steps == 0u || job.steps > most ||
#if TT_DSV41_LOWLAT
        !dsv41_shape_runs(dsv41_bench_shape(job.users, job.user_rows, job.bench_wave_rows)) ||
        (job.chips != TT_EP32_CHIPS && job.chips != TT_DSV41_BLOCK_CHIPS) || job.chip >= job.chips ||
        job.asker / TT_DSV41_CHIP_OWNERS != job.chip || job.place >= job.chips || job.ask_chips == 0u ||
        job.ask_chips > job.chips || job.ask_chips % TT_DSV41_BLOCK_CHIPS != 0u ||
        (!engram_lands(job) && job.asker % TT_DSV41_CHIP_OWNERS != TT_DSV41_ENGRAM_SERVER)) {
#else
        !dsv41_shape_runs(dsv41_step_shape(job.users, job.user_rows)) || job.chips != TT_EP32_CHIPS ||
        job.chip >= job.chips || job.asker / TT_DSV41_CHIP_OWNERS != job.chip || job.place >= job.chips) {
#endif
        return false;
    }
    bool ok = job.pumps.count != 0u && job.pumps.count <= TT_EP32_PUMP_NEXT && job.block_chips[job.place] == job.chip;
    for (uint32_t i = 0; i < 2u * job.chips; ++i) {
        const uint32_t chip = i / 2u;
        ok = ok && job.block_chips[chip] < job.chips &&
             (chip == job.chip || job.pumps.next[i % 2u][chip] < job.pumps.count);
    }
    return ok;
}

// The lookups' steps on an owner tile, step s under the job's nonce + s + 1 once the go line shows that nonce and its
// start has come: the asker's rows' ids (the step's from its tokens with `tokens`, else the bench's), their bucket
// rows as its request to every chip (its own's server directly); then on the server's tile the step's sections, and
// on the landed flags' owner the wait for every x piece of the chip's. With `tokens` the last step's users' positions
// go to `positions` (engram_token_ids). Returns early once the job has failed.
static void engram_run(const TtDsv41EngramOwnerJob &job, bool tokens, EngramPositions &positions) {
    const uint32_t local = noc_local_coord(NOC0_BASE), owner = job.asker % TT_DSV41_CHIP_OWNERS;
    Dsv41Producer asks =
        dsv41_producer(TT_DSV41_ENGRAM_ASK_LINES_ADDR, NOC0_BASE, DSV41_ENGRAM_ASK_ID, DSV41_ENGRAM_ASK_CREDIT_ID);
    Dsv41Producer serves =
        dsv41_producer(TT_DSV41_ENGRAM_SERVE_LINES_ADDR, NOC0_BASE, DSV41_ENGRAM_CLAIM_ID, DSV41_ENGRAM_CREDIT_ID);
    EngramIds ids;
    for (uint32_t step = 0; step < job.steps; ++step) {
        const uint32_t nonce = tt_nonce_add(job.nonce, step + 1u);
        const uint32_t header[8] = {nonce, job.asker, 0u, 0u, 0u, 0u, 0u, 0u};
#if TT_DSV41_LOWLAT
        // A chip whose owners do not ask: its server, and in a block that asks its landed flags' wait.
        if (!engram_asks(job)) {
            if (owner == TT_DSV41_ENGRAM_SERVER && !engram_serve(job, serves, local, step)) {
                return;
            }
            for (uint32_t m = 0; owner == TT_DSV41_ENGRAM_LANDED && engram_lands(job) && m < TT_DSV41_ENGRAM_MODULES;
                 ++m) {
                engram_wait_landed(job, m, nonce);
            }
            continue;
        }
#endif
        while (poll_word(TT_DSV41_ENGRAM_GO_ADDR + 4u) != nonce) {
        }
        while (int32_t(engram_step_ticks()) < 0) {
        }
        volatile TtDsv41EngramStamps &stamps = engram_stamps(step);
        if (!tokens) {
            engram_synthetic_ids(job, step, ids);
        } else if (!engram_token_ids(job, local, job.nonce, ids, positions)) {
            return;
        }
        if (!engram_hash_rows(job, ids)) {
            return;
        }
        stamps.hashed = engram_step_ticks();
        stamps.asker_at = TT_DSV41_ENGRAM_AT_HASHED;
        engram_ask_here(job, local, nonce);
        dsv41_put_grid<DSV41_ENGRAM_BUF>(job.pumps, asks, step % 2u, job.chip, job.chips, TT_DSV41_PIECE_ENGRAM_REQUEST,
                                         header, TT_DSV41_ENGRAM_ASK_TAILS_ADDR, TT_DSV41_ENGRAM_REQUEST_ADDR,
                                         TT_DSV41_ENGRAM_REQUEST_BYTES, DSV41_ENGRAM_BUF, DSV41_ENGRAM_ASK_PUT_ID);
        engram_wait_done(DSV41_ENGRAM_ASK_ID);
        while (!noc_writes_sent(NOC0_BASE, DSV41_ENGRAM_ASK_PUT_ID)) {
        }
        stamps.sent = engram_step_ticks();
        stamps.asker_at = TT_DSV41_ENGRAM_AT_SENT;
        if (owner == TT_DSV41_ENGRAM_SERVER && !engram_serve(job, serves, local, step)) {
            return;
        }
        for (uint32_t m = 0; owner == TT_DSV41_ENGRAM_LANDED && m < TT_DSV41_ENGRAM_MODULES; ++m) {
            engram_wait_landed(job, m, nonce);
            stamps.landed[m] = engram_step_ticks();
            stamps.asker_at = TT_DSV41_ENGRAM_AT_LANDED + m;
        }
    }
    noc_wait_accepted(NOC0_BASE, DSV41_ENGRAM_BUF);
    while (!noc_writes_sent(NOC0_BASE, DSV41_ENGRAM_PUT_ID)) {
    }
    engram_wait_done(DSV41_ENGRAM_WRITE_ID);
}

// The bench's lookups (TtDsv41EngramOwnerJob), on TRISC1.
extern "C" void dsv41_engram_bench_main() {
    TtDsv41EngramOwnerJob job;
    copy_words(&job, (const volatile TtDsv41EngramOwnerJob *)mailbox_pop(MAILBOX_BRISC), sizeof(job));
    EngramPositions positions;
    engram_run(job, false, positions);
    mailbox_push(MAILBOX_BRISC, 0u);
}

TT_TRISC_ENTRY(dsv41_engram_bench_start, dsv41_engram_bench_main);

#if defined(TT_FW_PREFILL)
// The prefill image runs no bench of the lookups: there the job is a home block's server's (dsv41_prefill_fw.cpp).
static void pf_engram_server(const volatile TtDsv41EngramOwnerJob &posted);
#endif

#if TT_DSV41_LOWLAT && !defined(TT_FW_PREFILL)
// The job of a chip past those that ask (TtDsv41EngramOwnerJob ask_chips): its server over the launch's verifies, each
// one step of the lookups on TRISC1 under the verify's nonce, from a copy of the job in L1, where the core reads it
// (TT_DSV41_ENGRAM_SERVER_JOB_ADDR). Stops once a step has failed.
static void engram_serve_verifies(const volatile TtDsv41EngramOwnerJob &posted) {
    static_assert(sizeof(TtDsv41EngramOwnerJob) % 4u == 0u);
    const volatile TtEp32Result &result = *(const volatile TtEp32Result *)TT_EP32_RESULT_ADDR;
    volatile TtDsv41EngramOwnerJob &step = *(volatile TtDsv41EngramOwnerJob *)TT_DSV41_ENGRAM_SERVER_JOB_ADDR;
    for (uint32_t w = 0; w < sizeof(step) / 4u; ++w) {
        ((volatile uint32_t *)&step)[w] = ((const volatile uint32_t *)&posted)[w];
    }
    step.steps = 1u;
    // The tile's last image left its counts on the server's transactions.
    noc_clear_outstanding(NOC0_BASE, DSV41_ENGRAM_READ_ID);
    noc_clear_outstanding(NOC0_BASE, DSV41_ENGRAM_CLAIM_ID);
    noc_clear_outstanding(NOC0_BASE, DSV41_ENGRAM_CREDIT_ID);
    noc_clear_outstanding(NOC0_BASE, DSV41_ENGRAM_PUT_ID);
    noc_clear_outstanding(NOC0_BASE, DSV41_ENGRAM_WRITE_ID);
    for (uint32_t v = 0; v < posted.steps && result.error == TT_EP32_ERROR_NONE; ++v) {
        store_settled((uint32_t)&step.nonce,
                      tt_nonce_add(posted.nonce, v * TT_DSV41_STEP_KINDS * TT_DSV41_STEP_NONCES));
        trisc_launch(1u, dsv41_engram_bench_start);
        mailbox_push(MAILBOX_TRISC(1u), (uint32_t)&step);
        (void)mailbox_pop(MAILBOX_TRISC(1u));
        trisc_halt(1u);
    }
}
#endif

static void dsv41_engram_owner(const volatile TtDsv41EngramOwnerJob &posted) {
#if defined(TT_FW_PREFILL)
    pf_engram_server(posted);
#else
    TtDsv41EngramOwnerJob job;
    copy_words(&job, &posted, sizeof(job));
    if (!engram_job_runs(job)) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
#if TT_DSV41_LOWLAT
    if (!engram_lands(job)) {
        engram_serve_verifies(posted);
        return;
    }
#endif
    trisc_launch(1u, dsv41_engram_bench_start);
    mailbox_push(MAILBOX_TRISC(1u), (uint32_t)&posted);
    (void)mailbox_pop(MAILBOX_TRISC(1u));
    trisc_halt(1u);
#endif
}

static void dsv41_draft_run(const TtDsv41EngramOwnerJob &job, uint32_t passes, uint32_t done,
                            const EngramPositions &positions);

#if TT_DSV41_LOWLAT
// The step's positions of the owner's column rows' users (dsv41_ring_write_heads_users), by the user's number in its
// block: each its line's as this owner holds it once it shows the step's nonce, before the step's accept moves it. By
// heads the ring rows' writer takes its users' from it, on every chip of the block. None for a shape the rings by
// heads do not run, whose drafter's part fails the job.
static void engram_column_positions(const TtDsv41EngramOwnerJob &job, EngramPositions &positions) {
    const Dsv41Shape shape = dsv41_bench_shape(job.users, job.user_rows, job.bench_wave_rows);
    const Dsv41OwnerUsers of = dsv41_ring_write_heads_users(shape, job.asker % TT_DSV41_CHIP_OWNERS);
    for (uint32_t k = 0; dsv41_rings_heads_run(shape) && k < of.count; ++k) {
        const uint32_t line = dsv41_owner_user_line(k);
        while (poll_word(line + __builtin_offsetof(TtDsv41UserLine, step)) != job.nonce) {
        }
        positions[of.first + k] = PHYS_RD32(line + __builtin_offsetof(TtDsv41UserLine, position));
    }
}
#endif

// The step's lookups (TT_DSV41_STEP_ENGRAM), on an owner's TRISC1 from the launch's start: one step of the
// owner's job's shape and pumps under the blocks' chips the host left (TT_DSV41_ENGRAM_BLOCK_CHIPS_ADDR), its go line
// the owner's (dsv41_owner). Then, with TT_DSV41_STEP_RINGS, the drafter's part (dsv41_draft_run, dsv41_draft_fw.cpp),
// its users at the positions the lookups read: a user whose line they did not read has none, one past the RoPE table.
extern "C" void dsv41_engram_step_main() {
    const volatile TtDsv41OwnerJob &owner = *(const volatile TtDsv41OwnerJob *)mailbox_pop(MAILBOX_BRISC);
    TtDsv41EngramOwnerJob job;
    job.nonce = owner.nonce;
    job.start = owner.start;
    job.kind = TT_EP32_KIND_DSV41_ENGRAM_OWNER;
    job.steps = 1u;
    job.users = owner.chip_users;
    job.user_rows = owner.user_rows;
#if TT_DSV41_LOWLAT
    job.bench_wave_rows = owner.bench_wave_rows;
    job.ask_chips = owner.chips;
#endif
    job.asker = owner.owner;
    job.chip = owner.chip;
    job.chips = owner.chips;
#if TT_DSV41_LOWLAT
    // Under the farm the Galaxy's other chips hold their buckets and serve them.
    if (owner_farm()) {
        job.chips = TT_EP32_CHIPS;
    }
#endif
    copy_words(job.owner_coord, owner.owner_coord, sizeof(job.owner_coord));
    copy_words(&job.pumps, &owner.pumps, sizeof(job.pumps));
    copy_words(job.block_chips, (const volatile uint8_t *)TT_DSV41_ENGRAM_BLOCK_CHIPS_ADDR, sizeof(job.block_chips));
    job.place = 0u;
    while (job.place < TT_EP32_CHIPS && job.block_chips[job.place] != job.chip) {
        ++job.place;
    }
    EngramPositions positions;
    for (uint32_t &position : positions) {
        position = TT_DSV41_ROPE_POSITIONS;
    }
#if TT_DSV41_LOWLAT
    // By heads the writer's users are the owner's column rows' on every chip, at positions of their own.
    const bool heads = (owner.step_ends & TT_DSV41_STEP_RINGS) && owner_heads();
    EngramPositions column;
    if (heads) {
        engram_column_positions(job, column);
    }
#endif
    if (engram_job_runs(job)) {
        engram_run(job, true, positions);
    } else {
        ep32_fail(TT_EP32_ERROR_JOB);
    }
    if (owner.step_ends & TT_DSV41_STEP_RINGS) {
        const uint32_t before = dsv41_before(owner.step_ends, [](uint32_t kind) {
            return dsv41_kind_job<TtDsv41OwnerJob>(kind).step_ends & TT_DSV41_STEP_RINGS ? 1u : 0u;
        });
#if TT_DSV41_LOWLAT
        dsv41_draft_run(job, owner.layers, before, heads ? column : positions);
#else
        dsv41_draft_run(job, owner.layers, before, positions);
#endif
    }
#if defined(TT_FW_PREFILL)
    // The tile's mixer takes NoC 0's initiator from here.
    store_settled(TT_DSV41_PF_ENGRAM_TURN_ADDR, owner.nonce);
#endif
    mailbox_push(MAILBOX_BRISC, 0u);
}

TT_TRISC_ENTRY(dsv41_engram_step_start, dsv41_engram_step_main);

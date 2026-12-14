// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// In-place prefill's rows between chips (npf.h, TtNpfCastJob): a tile that sends a list's pieces from DRAM into its
// chip's pumps, as decode's producers do (dsv41_claim, dsv41_room). Included by npf_fw.cpp.

// A cast's claims and credit reads, on the atomic initiator of the pumps' NoC apart from the pieces' writes.
constexpr uint32_t npf_cast_claim_id = 7u, npf_cast_credit_id = 8u;
// A cast's pieces go to the pumps on NoC 1 (up, then left: a cast tile lies below its chip's ETH row), its reads
// come from DRAM on NoC 0.
constexpr uint32_t npf_cast_noc = NOC1_BASE;

// The frame of a batch's piece j: batches take the two halves of the frames in turn, so one's reads land while the
// one before leaves.
static uint32_t npf_cast_frame(const volatile TtNpfCastJob &job, uint32_t batch, uint32_t j) {
    return npf_cast_frames_at(job.work_addr) + (batch % 2u * TT_NPF_CAST_BATCH + j) * npf_cast_slot_bytes(job.payload);
}

static bool npf_cast_runs(const volatile TtNpfCastJob &job, const TtDsv41Pumps &pumps) {
    bool runs = job.payload != 0u && job.payload % 64u == 0u && npf_cast_slot_bytes(job.payload) <= NOC_PACKET_BYTES &&
                (job.work_addr | job.stores_addr | job.pumps_addr | job.list_addr) % 64u == 0u &&
                pumps.count <= TT_EP32_PUMP_NEXT && (job.budget == 0u || job.place_coord != 0u);
    for (uint32_t q = 0; runs && q < pumps.count; ++q) {
        runs = pumps.pump[q].slots != 0u;
    }
    return runs;
}

static void npf_cast(const volatile TtNpfCastJob &job) {
    constexpr uint32_t batch_pieces = TT_NPF_CAST_BATCH, window = TT_NPF_CAST_ENTRIES;
    constexpr uint32_t entry_bytes = uint32_t(sizeof(TtNpfCastEntry));
    static_assert(window % batch_pieces == 0u);
    TtDsv41Pumps pumps;
    copy_words(&pumps, (const volatile TtDsv41Pumps *)job.pumps_addr, sizeof(pumps));
    if (!npf_cast_runs(job, pumps)) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    const volatile TtNpfStores &stores = *(const volatile TtNpfStores *)job.stores_addr;
    const uint32_t local0 = noc_local_coord(NOC0_BASE), local1 = noc_local_coord(npf_cast_noc);
    const uint32_t slot_bytes = npf_cast_slot_bytes(job.payload), list = npf_cast_list_at(job.work_addr);
    for (uint32_t id = npf_read_id; id <= npf_cast_credit_id; ++id) {
        noc_clear_outstanding(NOC0_BASE, id);
        noc_clear_outstanding(npf_cast_noc, id);
    }
    const uint32_t begin = wall_clock();
    // The list: its count and a paced one's place, then its entries.
    const bool paced = job.budget != 0u;
    const uint32_t head = paced ? 128u : 64u, piece_lines = job.payload / 64u;
    noc_read(NOC0_BASE, local0, job.list_coord, job.list_addr, list, head, npf_read_id);
    npf_wait_reads(npf_read_id);
    FENCE(); // The lines landed behind the data cache.
    const uint32_t count = *(const volatile uint32_t *)list;
    volatile TtNpfCastPlace &place = *(volatile TtNpfCastPlace *)(list + 64u);
    // The entry the job is at and the lines of it that are sent.
    uint32_t at = paced ? place.entry : 0u, sent = paced ? place.lines : 0u;
    if (count > TT_NPF_CAST_LIST_ENTRIES || at > count) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    // The list's entries from `first` on, a window of them, in the place of the window before.
    const auto read_window = [&](uint32_t first) {
        const uint32_t left = count - first, held = left < window ? left : window;
        const uint32_t from = job.list_addr + head + first * entry_bytes, bytes = held * entry_bytes;
        for (uint32_t done = 0; done < bytes; done += TT_NOC_MAX_BULK_BYTES) {
            const uint32_t part = bytes - done < TT_NOC_MAX_BULK_BYTES ? bytes - done : TT_NOC_MAX_BULK_BYTES;
            noc_read(NOC0_BASE, local0, job.list_coord, from + done, npf_cast_entries_at(job.work_addr) + done,
                     (part + 63u) & ~63u, npf_read_id);
        }
        npf_wait_reads(npf_read_id);
        FENCE();
    };
    const volatile TtNpfCastEntry *entry = (const volatile TtNpfCastEntry *)npf_cast_entries_at(job.work_addr);
    Dsv41Producer producer =
        dsv41_producer(npf_cast_lines_at(job.work_addr), npf_cast_noc, npf_cast_claim_id, npf_cast_credit_id);
    uint32_t waited_reads = 0, waited_credit = 0, waited_writes = 0, claiming = 0;
    uint32_t pieces = 0, held_from = count;
    for (uint32_t batch = 0; at < count && (!paced || pieces < job.budget); ++batch) {
        const uint32_t read_id = npf_read_id + batch % 2u, write_id = npf_write_id + batch % 2u;
        uint32_t lap = wall_clock();
        // The batch two before has left its frames.
        noc_wait_accepted(npf_cast_noc, NOC_WRITE_BUF);
        while (!noc_writes_sent(npf_cast_noc, write_id)) {
        }
        waited_writes += wall_clock() - lap;
        uint32_t claims[TT_EP32_PUMP_NEXT] = {};
        // The batch's pieces: an entry, or a run's next lines.
        TtNpfCastEntry piece[batch_pieces];
        uint32_t n = 0;
        bool known = true;
        for (; n < batch_pieces && at < count && (!paced || pieces + n < job.budget); ++n) {
            if (held_from != at - at % window) {
                held_from = at - at % window;
                read_window(held_from);
            }
            const volatile TtNpfCastEntry &e = entry[at % window];
            const bool word = e.from == TT_NPF_CAST_WORD;
            known = e.pump < pumps.count && (word ? sent == 0u && e.lines <= piece_lines
                                                  : sent < e.lines && npf_cast_channel(e.from) < TT_BH_DRAM_CHANNELS &&
                                                        npf_cast_endpoint(e.from) < TT_BH_DRAM_ENDPOINTS);
            if (!known) {
                break;
            }
            const uint32_t left = e.lines - sent, lines = left < piece_lines ? left : piece_lines;
            TtNpfCastEntry &p = piece[n];
            p.from = e.from;
            p.addr = e.addr + sent * 64u;
            p.lines = lines;
            p.pump = e.pump;
            p.route = e.route;
            p.meta = e.meta + sent;
            p.kind = lines == e.lines ? e.kind : tt_pump_place_kind(lines * 64u);
            p.dests = e.dests;
            sent = sent + lines == e.lines ? 0u : sent + lines;
            at += sent == 0u;
            ++claims[p.pump];
            const uint32_t frame = npf_cast_frame(job, batch, n);
            if (word) {
                *(volatile uint32_t *)frame = p.addr + job.mark_base;
                continue;
            }
            noc_read(NOC0_BASE, local0, stores.read[npf_cast_channel(p.from)][npf_cast_endpoint(p.from)], p.addr, frame,
                     lines * 64u, read_id);
        }
        if (!known) {
            ep32_fail(TT_EP32_ERROR_JOB);
            return;
        }
        lap = wall_clock();
        if (!dsv41_claim(pumps, producer, claims)) {
            return;
        }
        claiming += wall_clock() - lap;
        lap = wall_clock();
        npf_wait_reads(read_id);
        waited_reads += wall_clock() - lap;
        // The batch's pieces by sweeps: each pump's in their order, a pump with no room passed over until the next
        // sweep. A piece never waits on its pump while a later piece's claimed slot in another pump stays unwritten:
        // a producer that waits on one pump holding another's closes the grid's acyclic waits into a deadlock
        // as two chips' cast tiles did across a link's two directions.
        const auto write = [&](const TtNpfCastEntry &e, uint32_t frame) {
            const uint32_t q = e.pump;
            volatile uint32_t *tail = (volatile uint32_t *)(frame + job.payload);
            const uint32_t tag = tt_pump_piece_tag(pumps.pump[q].tag, producer.next[q]);
            tail[1] = e.route;
            tail[2] = e.meta;
            tail[3] = producer.next[q];
            tail[5] = e.kind;
            tail[6] = e.dests;
            tail[7] = 0u;
            tail[0] = tag;
            store_settled(uint32_t(&tail[4]), tag);
            noc_write(npf_cast_noc, local1, pumps.pump[q].coord,
                      pumps.pump[q].ring + producer.next[q] % pumps.pump[q].slots * slot_bytes, frame,
                      job.payload + TT_XFER_TAIL_BYTES, write_id, true);
            ++producer.next[q];
        };
        bool written[batch_pieces] = {};
        for (uint32_t left = n; left != 0u;) {
            lap = wall_clock();
            bool full[TT_EP32_PUMP_NEXT] = {};
            uint32_t wrote = 0;
            for (uint32_t j = 0; j < n; ++j) {
                if (written[j] || full[piece[j].pump]) {
                    continue;
                }
                if (!dsv41_room(pumps, producer, piece[j].pump)) {
                    full[piece[j].pump] = true;
                    continue;
                }
                write(piece[j], npf_cast_frame(job, batch, j));
                written[j] = true;
                --left;
                ++wrote;
            }
            if (wrote == 0u) {
                waited_credit += wall_clock() - lap;
            }
        }
        pieces += n;
    }
    noc_wait_accepted(npf_cast_noc, NOC_WRITE_BUF);
    (void)npf_wait_id(npf_cast_noc, npf_write_id);
    (void)npf_wait_id(npf_cast_noc, npf_write_id + 1u);
    const uint32_t took = wall_clock() - begin;
    if (paced && pieces) {
        place.entry = at;
        place.lines = sent;
        place.pieces = place.pieces + pieces;
        place.gos = place.gos + 1u;
        place.first_lap = place.first_lap ? place.first_lap : job.lap + 1u;
        place.last_lap = job.lap + 1u;
        store_settled(uint32_t(&place.cycles), place.cycles + took);
        npf_plan_store(local0, job.place_coord, job.list_addr + 64u, list + 64u, 64u);
    }
    volatile uint32_t *cycles = (volatile uint32_t *)job.cycles_addr;
    cycles[0] = took;
    cycles[1] = waited_reads;
    cycles[2] = waited_credit;
    cycles[3] = waited_writes;
    cycles[4] = claiming;
    cycles[5] = pieces;
}

// A cast plan's lists as it makes them: list t's entries from its place in L1, the last TT_NPF_CAST_PLAN_ENTRIES of
// them at the most there and those before in the list's place in DRAM (channel t at lists_addr), their counts, and
// whether one passed TT_NPF_CAST_LIST_ENTRIES.
struct NpfCastLists {
    static constexpr uint32_t window = TT_NPF_CAST_PLAN_ENTRIES, entry_bytes = uint32_t(sizeof(TtNpfCastEntry));
    uint32_t at, casts, local, lists_addr;
    const volatile TtNpfStores &stores;
    uint32_t count[TT_BH_DRAM_CHANNELS] = {};
    bool over = false;
    uint32_t list(uint32_t t) const {
        return at + t * npf_cast_plan_list_bytes;
    }
    // List t's last `held` entries, those in L1, to their place in DRAM.
    void store(uint32_t t, uint32_t held) {
        settle(list(t) + 64u + held * entry_bytes - 4u);
        noc_wait_accepted(NOC0_BASE, NOC_WRITE_BUF);
        (void)npf_wait_id(NOC0_BASE, npf_write_id);
        npf_plan_store(local, stores.write[t], lists_addr + 64u + (count[t] - held) * entry_bytes, list(t) + 64u,
                       (held * entry_bytes + 63u) & ~63u);
    }
    // List t's entries left in L1, then its line of its count.
    void close(uint32_t t) {
        if (count[t] != 0u) {
            store(t, (count[t] - 1u) % window + 1u);
        }
        store_settled(list(t), count[t]);
        npf_plan_store(local, stores.write[t], lists_addr, list(t), 64u);
    }
    // A piece of pump q: `lines` lines from `addr` of the stores' `from` (or the word `addr`), to the chips of
    // `dests` on lane `lane`, each landing it at `to_addr` of its place `to`.
    void add(uint32_t q, uint32_t from, uint32_t addr, uint32_t lines, uint32_t lane, uint32_t dests, uint32_t to,
             uint32_t to_addr) {
        const uint32_t t = q % casts;
        if (count[t] == TT_NPF_CAST_LIST_ENTRIES) {
            over = true;
            return;
        }
        if (count[t] != 0u && count[t] % window == 0u) {
            store(t, window);
        }
        volatile TtNpfCastEntry &e = ((volatile TtNpfCastEntry *)(list(t) + 64u))[count[t]++ % window];
        e.from = from;
        e.addr = addr;
        e.lines = lines;
        e.pump = q;
        e.route = tt_pump_route(uint32_t(__builtin_ctz(dests)), lane, TT_EP32_PUMP_GRID);
        e.meta = tt_pump_place_meta(to, to_addr);
        e.kind = tt_pump_place_kind(lines * 64u);
        e.dests = dests;
    }
};

static void npf_cast_plan(const volatile TtNpfCastPlanJob &job) {
    constexpr uint32_t channels = TT_BH_DRAM_CHANNELS, lanes = 2u, row_bytes = TT_NPF_ROW_BYTES;
    constexpr uint32_t out_bytes = TT_NPF_ROW_OUT_BYTES, half = out_bytes / 2u;
    static_assert(half % 64u == 0u && half <= row_bytes && sizeof(((TtDsv41Pumps *)0)->next) / TT_EP32_CHIPS == lanes);
    const uint32_t chip = job.chip, chips = job.chips, rows = job.rows, homes = job.homes;
    const bool home = homes >> chip & 1u;
    if (chips == 0u || chips > TT_EP32_CHIPS || chip >= chips || homes == 0u ||
        (chips < TT_EP32_CHIPS && homes >> chips) || (!job.combine && !home) || rows == 0u ||
        rows > npf_cast_plan_rows || job.casts == 0u || job.casts > channels || job.combine > 1u ||
        (job.work_addr | job.stores_addr | job.pumps_addr | job.experts_addr | job.lists_addr | job.pairs_addr |
         job.pairs_out_addr | job.marks_addr | job.pairs_marks_addr | job.places_addr | job.tables_addr |
         job.sets_addr | job.counted_addr) %
            64u ||
        job.places_addr == 0u || job.set_bit >= TT_NPF_POST_SETS) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    TtDsv41Pumps pumps;
    copy_words(&pumps, (const volatile TtDsv41Pumps *)job.pumps_addr, sizeof(pumps));
    const volatile TtNpfStores &stores = *(const volatile TtNpfStores *)job.stores_addr;
    const volatile TtNpfExpert *experts = (const volatile TtNpfExpert *)job.experts_addr;
    const volatile TtNpfExpertChips &places = *(const volatile TtNpfExpertChips *)job.places_addr;
    const uint32_t local = noc_local_coord(NOC0_BASE), pieces = job.work_addr;
    // A list's first part's pairs, and a list's place in a pairs store.
    const uint32_t cut = stores.pairs_cut, list_bytes = npf_pairs_slot_bytes(rows);
    if (cut == 0u || cut > TT_NPF_PAIRS_MAX || cut > npf_pairs_most(rows) || stores.home_rows != rows) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    volatile uint32_t *row_dests = (volatile uint32_t *)npf_cast_plan_dests_at(job.work_addr);
    NpfCastLists lists{npf_cast_plan_lists_at(job.work_addr), job.casts, local, job.lists_addr, stores};
    for (uint32_t id = npf_read_id; id <= npf_write_id + 1u; ++id) {
        noc_clear_outstanding(NOC0_BASE, id);
    }
    const auto piece_of = [&](uint32_t s) { return (volatile uint32_t *)(pieces + s * row_bytes); };
    // A chip's list's place in a pairs store at `addr`.
    const auto piece_at = [&](uint32_t addr, uint32_t s) { return addr + s / channels * list_bytes; };
    const uint32_t begin = wall_clock();
    // The lap's table: of the layer's two sets in DRAM, the one the pacer's post line names for the lap.
    if (job.tables_addr) {
        constexpr uint32_t table_bytes = uint32_t(sizeof(TtNpfExpertChips));
        static_assert(table_bytes <= TT_NOC_MAX_BULK_BYTES);
        noc_read(NOC0_BASE, local, job.sets_coord, job.sets_addr, pieces, 64u, npf_read_id);
        npf_wait_reads(npf_read_id);
        FENCE();
        const uint32_t word = ((const volatile uint32_t *)pieces)[TT_NPF_POST_SETS_WORD + job.set_bit / 32u];
        noc_read(NOC0_BASE, local, job.tables_coord, job.tables_addr + (word >> job.set_bit % 32u & 1u) * table_bytes,
                 job.places_addr, table_bytes, npf_read_id);
        npf_wait_reads(npf_read_id);
        FENCE();
    }
    bool good = true;
    if (!job.combine) {
        const uint32_t chunks = npf_cast_plan_chunks_at(job.work_addr);
        const TtNpfCounted counted = job.counted_addr
                                         ? npf_counted_read(stores, job.counted_addr, chunks, npf_read_id)
                                         : TtNpfCounted{0u, rows};
        if (!npf_counted_within(counted, rows)) {
            ep32_fail(TT_EP32_ERROR_JOB);
            return;
        }
        NpfPairLists pairs{(volatile uint32_t *)pieces,
                           (volatile TtNpfSpill *)npf_cast_plan_spill_at(job.work_addr, job.casts), cut};
        for (uint32_t d = 0; d < chips; ++d) {
            piece_of(d)[0] = 0u;
            piece_of(d)[1] = npf_cast_mark(job.lap);
            piece_of(d)[TT_NPF_PAIRS_COUNTED_WORD] = counted.first;
            piece_of(d)[TT_NPF_PAIRS_COUNTED_WORD + 1u] = counted.count;
        }
        npf_plan_scan(stores, stores.routes_addr, local, counted, chunks,
                      [&](uint32_t row, const volatile TtNpfRoutes &line) {
                          uint32_t dests = 0;
                          for (uint32_t k = 0; k < TT_DSV41_TOP_K; ++k) {
                              const uint32_t expert = line.expert[k], d = npf_pair_chip(places, expert, chip, row);
                              if (d >= chips) {
                                  good = false;
                                  continue;
                              }
                              volatile TtNpfPair &pair = pairs.add(d);
                              pair.row = npf_cast_row(d, rows, chip, row) | k << TT_NPF_ROUTE_RANK;
                              pair.expert = expert;
                              pair.weight = ((const volatile uint32_t *)line.weight)[k];
                              dests |= d == chip ? 0u : 1u << d;
                          }
                          row_dests[row] = dests;
                      });
        if (!good) {
            ep32_fail(TT_EP32_ERROR_JOB);
            return;
        }
        // The NoC reads the pieces just stored.
        store_settled(uint32_t(&piece_of(0u)[TT_NPF_PAIRS_COUNTED_WORD + 2u]), 0u);
        volatile uint32_t *tail = (volatile uint32_t *)npf_cast_plan_tail_at(job.work_addr, job.casts);
        // The lists to DRAM: this chip's own into its pairs store, the others' where their casts read them. A list
        // past its first part leaves its whole lines from its place and the rest, with the pairs spilt, after them.
        for (uint32_t d = 0; d < chips; ++d) {
            const uint32_t held = piece_of(d)[0], bytes = npf_pairs_bytes(held);
            const uint32_t to = piece_at(d == chip ? job.pairs_addr : job.pairs_out_addr, d);
            const uint32_t head = held > cut ? pairs.head_lines() * 64u : bytes;
            noc_write(NOC0_BASE, local, stores.write[d % channels], to, uint32_t(piece_of(d)), head, npf_write_id,
                      true);
            if (held > cut) {
                const uint32_t words = pairs.tail(d, tail);
                settle(uint32_t(&tail[words - 1u]));
                npf_plan_store(local, stores.write[d % channels], to + head, uint32_t(tail), (words + 15u) / 16u * 64u);
            }
            if (d == chip) {
                continue;
            }
            const uint32_t lane = (chip + d) % lanes;
            lists.add(pumps.next[lane][d], npf_cast_from(d % channels, d / channels % 2u),
                      piece_at(job.pairs_out_addr, d), bytes / 64u, lane, 1u << d, chip % channels,
                      piece_at(job.pairs_addr, chip));
        }
        // The pairs' marks: a lane and first hop's after the pieces that take it.
        for (uint32_t n = 0; job.pairs_marks_addr && n < lanes * pumps.count; ++n) {
            const uint32_t lane = n % lanes, q = n / lanes;
            uint32_t dests = 0;
            for (uint32_t d = 0; d < chips; ++d) {
                dests |= d != chip && (chip + d) % lanes == lane && pumps.next[lane][d] == q ? 1u << d : 0u;
            }
            if (dests) {
                lists.add(q, TT_NPF_CAST_WORD, npf_cast_mark(job.lap), 1u, lane, dests, TT_EP32_PUMP_PLACE_TILES,
                          job.pairs_marks_addr + (chip * lanes + lane) * 64u);
            }
        }
        for (uint32_t row = counted.first; row < counted.first + counted.count; ++row) {
            const uint32_t lane = row % lanes, landed = npf_cast_landed_row(rows, chip, row);
            for (uint32_t dests = row_dests[row]; dests;) {
                const uint32_t q = pumps.next[lane][__builtin_ctz(dests)];
                uint32_t part = 0;
                for (uint32_t bits = dests; bits; bits &= bits - 1u) {
                    part |= pumps.next[lane][__builtin_ctz(bits)] == q ? bits & -bits : 0u;
                }
                lists.add(q, npf_cast_from(row % channels, row / channels % 2u),
                          stores.x_addr + row / channels * row_bytes, row_bytes / 64u, lane, part, landed % channels,
                          stores.x_addr + landed / channels * row_bytes);
                dests &= ~part;
            }
        }
    } else {
        const uint32_t asked = homes & ~(1u << chip);
        // The pairs from `from` on of every list that has them, a part each into its place: the first with the
        // lists' lines.
        uint32_t held = 0, held_at = 16u;
        const auto read_parts = [&](uint32_t from, const uint32_t *count) {
            for (uint32_t left = asked; left; left &= left - 1u) {
                const uint32_t s = uint32_t(__builtin_ctz(left));
                if (count[s] <= from) {
                    continue;
                }
                const uint32_t rest = count[s] - from;
                const NpfPairsPart part = npf_pairs_part(from, rest < cut ? rest : cut);
                noc_read(NOC0_BASE, local, stores.read[s % channels][s / channels % 2u],
                         piece_at(job.pairs_addr, s) + part.line * 64u, uint32_t(piece_of(s)), part.lines * 64u,
                         npf_read_id);
            }
            npf_wait_reads(npf_read_id);
            FENCE(); // The parts landed behind the data cache.
            held = from;
            held_at = npf_pairs_part(from, 1u).offset / 4u;
        };
        // Every list's first part, whatever it holds: its line says.
        uint32_t count[TT_EP32_CHIPS];
        for (uint32_t s = 0; s < TT_EP32_CHIPS; ++s) {
            count[s] = cut;
        }
        read_parts(0u, count);
        for (uint32_t left = asked; left; left &= left - 1u) {
            const uint32_t s = uint32_t(__builtin_ctz(left));
            const volatile uint32_t *piece = piece_of(s);
            good = good && piece[0] <= npf_pairs_most(rows) && piece[1] == npf_cast_mark(job.lap);
            count[s] = piece[0];
        }
        if (!good) {
            ep32_fail(TT_EP32_ERROR_JOB);
            return;
        }
        // Home s's i'th pair's record, as two pieces to its row's place there.
        const auto record = [&](uint32_t s, uint32_t i) {
            const volatile TtNpfPair &pair = ((const volatile TtNpfPair *)(piece_of(s) + held_at))[i - held];
            const uint32_t row = pair.row & ((1u << TT_NPF_ROUTE_RANK) - 1u), k = pair.row >> TT_NPF_ROUTE_RANK;
            const uint32_t theirs = row - npf_cast_landed_row(rows, s, 0u), expert = pair.expert;
            if (theirs >= rows || !npf_expert_held(places, expert) || k >= TT_DSV41_TOP_K) {
                good = false;
                return;
            }
            const uint32_t column = npf_record_column(experts[expert].channel) * (channels / 2u);
            const uint32_t here = npf_record_index(row, k), there = npf_record_index(theirs, k);
            const uint32_t lane = (theirs + k) % lanes, q = pumps.next[lane][s];
            for (uint32_t h = 0; h < 2u; ++h) {
                lists.add(q, npf_cast_from(column + here % 4u, here / 4u % 2u),
                          stores.record_addr + here / 4u * out_bytes + h * half, half / 64u, lane, 1u << s,
                          column + there % 4u, stores.record_addr + there / 4u * out_bytes + h * half);
            }
        };
        // A record a home in turn, from the home after this chip on: a home's records all at once from every chip
        // would queue at its links. The first parts are held already.
        npf_pairs_order(
            chip, asked, count, cut,
            [&](uint32_t from) {
                if (from != 0u) {
                    read_parts(from, count);
                }
            },
            record);
        if (!good) {
            ep32_fail(TT_EP32_ERROR_JOB);
            return;
        }
    }
    // A mark a lane and first hop, after the pieces that take it.
    for (uint32_t lane = 0; lane < lanes; ++lane) {
        for (uint32_t q = 0; q < pumps.count; ++q) {
            uint32_t dests = 0;
            for (uint32_t d = 0; d < chips; ++d) {
                const bool marked = d != chip && (!job.combine || (homes >> d & 1u));
                dests |= marked && pumps.next[lane][d] == q ? 1u << d : 0u;
            }
            if (dests) {
                lists.add(q, TT_NPF_CAST_WORD, npf_cast_mark(job.lap), 1u, lane, dests, TT_EP32_PUMP_PLACE_TILES,
                          job.marks_addr + (chip * lanes + lane) * 64u);
            }
        }
    }
    if (lists.over) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    uint32_t total = 0;
    for (uint32_t t = 0; t < job.casts; ++t) {
        lists.close(t);
        total += lists.count[t];
    }
    volatile uint32_t *cycles = (volatile uint32_t *)job.cycles_addr;
    cycles[0] = wall_clock() - begin;
    cycles[1] = total;
}

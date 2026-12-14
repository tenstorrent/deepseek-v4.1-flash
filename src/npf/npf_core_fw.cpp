// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Next prefill's attention core (npf.h, TtNpfCoreJob): the tree's unit and merger (dsv41_attn_fw.cpp, dsv41_fw.cpp)
// a row after another on one tile. Included by npf_fw.cpp.

// The window entry at `entry` (its chunks' exponents, then their datums) to slot `slot` of the ring at `ring`, a
// unit's layout (dsv41_window_exp_at).
static void npf_window_put(uint32_t ring, uint32_t slot, uint32_t entry) {
    constexpr uint32_t chunks = TT_DSV41_ATTN_CHUNKS;
    // Advance through a block by strides. Only the slot changes between entries.
    constexpr uint32_t group = TT_DSV41_ATTN_BLOCK_CHUNKS, slots = TT_DSV41_WINDOW_SLOTS;
    static_assert(TT_MVMUL_TILE_DIM == 16u && chunks % group == 0u);
    static_assert(dsv41_window_exp_at(1, 0) == slots &&
                  dsv41_window_datums_at(1, 0) - dsv41_window_datums_at(0, 0) == slots * 16u);
    uint32_t exp = ring + dsv41_window_exp_at(0, slot), data = ring + dsv41_window_datums_at(0, slot);
    for (uint32_t base = 0; base < chunks; base += group) {
        for (uint32_t i = 0; i < group; ++i) {
            const uint32_t c = base + i;
            const volatile uint32_t *src = (const volatile uint32_t *)(entry + chunks + c * 16u);
            volatile uint32_t *dst = (volatile uint32_t *)(data + i * slots * 16u);
            const uint8_t e = *(const volatile uint8_t *)(entry + c);
            const uint32_t a = src[0], b = src[1], d = src[2], f = src[3];
            *(volatile uint8_t *)(exp + i * slots) = e;
            dst[0] = a;
            dst[1] = b;
            dst[2] = d;
            dst[3] = f;
        }
        exp += TT_DSV41_WINDOW_BLOCK_BYTES;
        data += TT_DSV41_WINDOW_BLOCK_BYTES;
    }
    settle(ring + dsv41_window_datums_at(chunks - 1u, slot) + TT_MVMUL_TILE_DIM - 4u);
}

// Two groups of four keys may be in flight. Each complete section
// contains an even number of groups, so it starts on the same ID.
constexpr uint32_t npf_read_keys = 4u;
static_assert(TT_DSV41_KV_SECTION_TILES * TT_MVMUL_TILE_DIM % (2u * npf_read_keys) == 0u);
constexpr uint32_t npf_selected_id = npf_relay_id;

// A selection's gather is decode's (gather_section, dsv41_attn_fw.cpp) with every read on one NoC: an entry's
// exponents on its read command buffer and its datums on its write buffer, which the tile's writes set whole
// between gathers. Decode's reads the datums on NoC 1; DRAM is asked on NoC 0 only here.
constexpr uint32_t npf_selected_noc = NOC0_BASE;
static_assert(npf_selected_noc == NOC0_BASE && GATHER_EXPS_NOC == NOC0_BASE, "DRAM is asked on NoC 0 only");

static void npf_selected_setup() {
    noc_wait_accepted(npf_selected_noc, NOC_WRITE_BUF);
    ::noc_wr(npf_selected_noc, NOC_WRITE_BUF, NOC_TARG_ADDR_MID, 0u);
    ::noc_wr(npf_selected_noc, NOC_WRITE_BUF, NOC_RET_ADDR_MID, 0u);
    ::noc_wr(npf_selected_noc, NOC_WRITE_BUF, NOC_RET_ADDR_HI, noc_local_coord(npf_selected_noc));
    ::noc_wr(npf_selected_noc, NOC_WRITE_BUF, NOC_CTRL, NOC_CMD_RD);
    ::noc_wr(npf_selected_noc, NOC_WRITE_BUF, NOC_AT_LEN_BE, TT_DSV41_KV_ENTRY_BYTES - TT_DSV41_ATTN_CHUNKS);
}

// Section `id`'s reads landed.
static void npf_selected_wait(uint32_t id) {
    noc_wait_accepted(npf_selected_noc, NOC_READ_BUF);
    noc_wait_accepted(npf_selected_noc, NOC_WRITE_BUF);
    while (!noc_idle(npf_selected_noc, id)) {
    }
}

// A tile's cache of entries' exponents for its rows' selections (TT_NPF_CORE_CACHE_BYTES): slot c %
// TT_NPF_CORE_CACHE_CHUNKS at `slots` holds the exponents of chunk `tag` - 1's entries (0: none), read whole in
// one request for every key of the chunk, this row's and later rows'; `row` is the row that last used the slot,
// `mark` this row's, and a row does not replace a slot it uses. A key whose chunk has its slot takes its
// exponents from it by copy once the row's reads are in (`copies`, `copied` pairs of from and to).
struct NpfSelectedCache {
    uint32_t *tag, *row;
    uint32_t slots;
    uint32_t *copies;
    uint32_t copied, mark;
};

// A gather section's entries to its staging on transaction ID `id`, as gather_section lays them: each key to the
// next slot below `count` of its exponents' parity mod 64. A key's exponents come from the cache's slot of its
// chunk, or where the row holds another chunk there by a read of their own (to the slot of their parity, else of
// the other through 64 B at `scratch`, noted in `fix`); the datums of keys next to each other in the selection, in
// a chunk and in the staging are one read.
static void npf_selected_section(const uint32_t (&coords)[8], const volatile TtDsv41GatherSection &section, uint32_t id,
                                 uint32_t scratch, GatherFix &fix, NpfSelectedCache &cache) {
    constexpr uint32_t exps = TT_DSV41_ATTN_CHUNKS, datums = TT_DSV41_KV_ENTRY_BYTES - exps;
    constexpr uint32_t chunk_exps = TT_DSV41_KV_CHUNK_ENTRIES * exps;
    const uint32_t *positions = (const uint32_t *)section.positions_addr;
    const uint32_t *table = (const uint32_t *)section.table_addr;
    const uint32_t keys = section.keys, count = section.count, staged = section.staged_addr;
    uint32_t next[2] = {0u, 1u};
    fix.n = 0;
    noc_wait_accepted(npf_selected_noc, NOC_READ_BUF);
    noc_wait_accepted(npf_selected_noc, NOC_WRITE_BUF);
    ::noc_wr(npf_selected_noc, NOC_READ_BUF, NOC_PACKET_TAG, id << 10);
    ::noc_wr(npf_selected_noc, NOC_WRITE_BUF, NOC_PACKET_TAG, id << 10);
    // The datums' read not yet issued: a run of keys.
    uint32_t run_coord = 0, run_src = 0, run_dst = 0, run_bytes = 0;
    const auto issue_run = [&] {
        if (run_bytes == 0u) {
            return;
        }
        noc_wait_accepted(npf_selected_noc, NOC_WRITE_BUF);
        ::noc_wr(npf_selected_noc, NOC_WRITE_BUF, NOC_AT_LEN_BE, run_bytes);
        gather_issue(npf_selected_noc, NOC_WRITE_BUF, run_coord, run_src, run_dst);
    };
    for (uint32_t k = 0; k < count; ++k) {
        if (k && k % npf_read_keys == 0u) {
            issue_run();
            run_bytes = 0u;
            id = npf_selected_id + (k / npf_read_keys) % 2u;
            npf_selected_wait(id);
            ::noc_wr(npf_selected_noc, NOC_READ_BUF, NOC_PACKET_TAG, id << 10);
            ::noc_wr(npf_selected_noc, NOC_WRITE_BUF, NOC_PACKET_TAG, id << 10);
        }
        const uint32_t entry = positions[k], e = entry % TT_DSV41_KV_CHUNK_ENTRIES;
        const TtDsv41DramChunk at = dsv41_kv_chunk(table[entry / TT_DSV41_KV_PAGE_ENTRIES], entry);
        const uint32_t coord = coords[at.channel], chunk = at.addr;
        const uint32_t parity = e % 2u, own = next[parity] < count;
        const uint32_t slot = own ? next[parity] : next[1u - parity];
        next[own ? parity : 1u - parity] += 2u;
        const uint32_t exp_addr = chunk + e * exps;
        const uint32_t tag = entry / TT_DSV41_KV_CHUNK_ENTRIES + 1u, held = (tag - 1u) % TT_NPF_CORE_CACHE_CHUNKS;
        if (cache.tag[held] != tag && cache.row[held] != cache.mark) {
            gather_exps(coord, chunk, cache.slots + held * chunk_exps, chunk_exps);
            cache.tag[held] = tag;
        }
        if (cache.tag[held] == tag) {
            cache.row[held] = cache.mark;
            cache.copies[2u * cache.copied] = cache.slots + held * chunk_exps + e * exps;
            cache.copies[2u * cache.copied + 1u] = staged + slot * exps;
            ++cache.copied;
        } else if (own) {
            gather_exps(coord, exp_addr, staged + slot * exps, exps);
        } else {
            gather_exps(coord, exp_addr & ~63u, scratch + 64u * fix.n, 64u);
            fix.from[fix.n] = scratch + 64u * fix.n + exp_addr % 64u;
            fix.to[fix.n++] = staged + slot * exps;
        }
        const uint32_t src = chunk + chunk_exps + e * datums, dst = staged + keys * exps + slot * datums;
        if (run_bytes && coord == run_coord && src == run_src + run_bytes && dst == run_dst + run_bytes) {
            run_bytes += datums;
            continue;
        }
        issue_run();
        run_coord = coord;
        run_src = src;
        run_dst = dst;
        run_bytes = datums;
    }
    issue_run();
}

// A row's keys' exponents out of the cache's slots to their places, once the row's reads are in.
static void npf_selected_copies(const NpfSelectedCache &cache) {
    FENCE(); // The reads landed behind the data cache.
    for (uint32_t i = 0; i < cache.copied; ++i) {
        for (uint32_t w = 0; w < TT_DSV41_ATTN_CHUNKS / 4u; ++w) {
            PHYS_WR32(cache.copies[2u * i + 1u] + 4u * w, PHYS_RD32(cache.copies[2u * i] + 4u * w));
        }
    }
    FENCE(); // The copies out before the keys are handed on.
}

static void npf_mask_put(volatile TtDsv41AttnMask &to, uint32_t lo, uint32_t hi) {
    const TtDsv41AttnMask mask = dsv41_attn_mask(lo, hi);
    to.lo_even = mask.lo_even;
    to.hi_even = mask.hi_even;
    to.lo_odd = mask.lo_odd;
    to.hi_odd = mask.hi_odd;
}

// A row's selected keys for its unit: the row's selection at `selection` (TT_NPF_SELECTION_BYTES), its entries
// gathered from their pages (the table at `table`, a channel through its endpoint of `coords`) into the
// conversion's sections at `staged` as a unit of the tree's stages them (dsv41_unit_selected), in groups of four.
// The job `kv` converts them to the unit's tiles at `keys`. Returns the
// selection's count, as it is when that is none or too many, and adds the gathers' cycles to `gathered`. `cache`
// is the tile's, its mark the row's.
static uint32_t npf_core_selected(uint32_t selection, uint32_t table, const uint32_t (&coords)[8], uint32_t staged,
                                  uint32_t scratch, GatherFix *fixes, volatile TtDsv41KvJob &kv, uint32_t keys,
                                  uint32_t &gathered, NpfSelectedCache &cache) {
    constexpr uint32_t exps = TT_DSV41_ATTN_CHUNKS, datums = TT_DSV41_KV_ENTRY_BYTES - exps;
    constexpr uint32_t section_tiles = TT_DSV41_KV_SECTION_TILES;
    FENCE(); // The selection landed behind the data cache.
    const uint32_t count = PHYS_RD32(selection), tiles = (count + TT_MVMUL_TILE_DIM - 1u) / TT_MVMUL_TILE_DIM;
    if (count == 0u || count > TT_DSV41_SELECT_TOP) {
        return count;
    }
    const uint32_t begin = wall_clock();
    npf_selected_setup();
    cache.copied = 0u;
    uint32_t at = staged, sections = 0;
    for (uint32_t t = 0; t < tiles; t += section_tiles, ++sections) {
        const uint32_t n = (tiles - t < section_tiles ? tiles - t : section_tiles) * TT_MVMUL_TILE_DIM;
        const uint32_t k = t * TT_MVMUL_TILE_DIM, valid = count - k < n ? count - k : n;
        const uint32_t id = npf_selected_id;
        for (uint32_t slot = valid; slot < n; ++slot) {
            for (uint32_t w = 0; w < exps / 4u; ++w) {
                PHYS_WR32(at + slot * exps + 4u * w, 0u);
            }
            for (uint32_t w = 0; w < datums / 4u; ++w) {
                PHYS_WR32(at + n * exps + slot * datums + 4u * w, 0u);
            }
        }
        // Retire the preceding section's penultimate group before reusing its ID.
        if (sections) {
            npf_selected_wait(id);
        }
        const TtDsv41GatherSection section{selection + 64u + 4u * k, table, n, at, valid};
        npf_selected_section(coords, section, id, scratch + sections * TT_DSV41_GATHER_SCRATCH_BYTES / 2u,
                             fixes[sections], cache);
        at += n * TT_DSV41_KV_ENTRY_BYTES;
    }
    npf_selected_wait(npf_selected_id);
    npf_selected_wait(npf_selected_id + 1u);
    for (uint32_t s = 0; s < sections; ++s) {
        gather_fix(fixes[s]);
    }
    npf_selected_copies(cache);
    gathered += wall_clock() - begin;
    kv.passes = 1u;
    kv.tiles = tiles;
    kv.entries_addr = staged;
    kv.output_addr = keys;
    settle((uint32_t)&kv.output_addr);
    dsv41_kv_run(kv);
    return count;
}

static void npf_core(const volatile TtNpfCoreJob &job) {
    constexpr uint32_t rows = TT_NPF_UNIT_ROWS, tiles = TT_DSV41_WINDOW_TILES, slots = TT_DSV41_WINDOW_SLOTS;
    constexpr uint32_t groups = TT_DSV41_HEADS / TT_DSV41_GROUP_HEADS, bulk = TT_NOC_MAX_BULK_BYTES;
    constexpr uint32_t channels = TT_BH_DRAM_CHANNELS, endpoints = TT_BH_DRAM_ENDPOINTS;
    constexpr uint32_t channel_entries = rows / channels * TT_NPF_ENTRY_BYTES;
    constexpr uint32_t section_tiles = TT_DSV41_KV_SECTION_TILES;
    static_assert(rows % channels == 0u && channel_entries <= bulk &&
                  (TT_NPF_O_BYTES + bulk - 1u) / bulk <= TT_NPF_CORE_WRITES &&
                  sizeof(GatherFix) <= TT_NPF_CORE_FIX_BYTES && TT_NPF_SELECTION_BYTES <= bulk);
    const uint32_t first = job.first, local = noc_local_coord(NOC0_BASE);
    uint32_t at = job.work_addr;
    const auto take = [&](uint32_t bytes) {
        const uint32_t taken = at;
        at += bytes;
        return taken;
    };
    const uint32_t q = take(2u * TT_NPF_Q_BYTES), ring = take(TT_DSV41_WINDOW_BYTES);
    volatile uint32_t *ones = (volatile uint32_t *)take(320u);
    volatile TtDsv41AttnMask *masks = (volatile TtDsv41AttnMask *)take(TT_NPF_CORE_MASKS_BYTES);
    const uint32_t p = take(TT_NPF_CORE_TILES * TT_DSV41_ATTN_P_TILE_BYTES);
    const uint32_t stash = take(TT_NPF_CORE_TILES * TT_DSV41_ATTN_HEAD_ROWS_BYTES);
    const uint32_t staged = p, scratch = p + TT_DSV41_SELECT_TOP * TT_DSV41_KV_ENTRY_BYTES;
    const uint32_t partial = take(groups * TT_DSV41_MERGE_IN_BYTES), weights = take(320u);
    const uint32_t merge_rope = take(TT_DSV41_MERGE_ROPE_BYTES), o = take(2u * TT_NPF_O_BYTES);
    const uint32_t entries = take(rows * TT_NPF_ENTRY_BYTES), rope_rows = take(rows * TT_NPF_ROPE_BYTES);
    volatile TtDsv41AttnJob &unit = *(volatile TtDsv41AttnJob *)take(256u);
    volatile TtDsv41MergeJob &merge = *(volatile TtDsv41MergeJob *)take(256u);
    const uint32_t job_cycles = take(256u);
    NpfWrites writes{(NpfWrite *)take(TT_NPF_CORE_WRITES * uint32_t(sizeof(NpfWrite)) + 32u), local, 0u, 0u};
    const uint32_t keys = take(TT_DSV41_SELECTED_TILES * TT_DSV41_ATTN_TILE_BYTES);
    const uint32_t selections = take(2u * TT_NPF_SELECTION_BYTES);
    volatile TtDsv41KvJob &kv = *(volatile TtDsv41KvJob *)take(256u);
    GatherFix *fixes = (GatherFix *)take(TT_NPF_CORE_KV_SECTIONS * TT_NPF_CORE_FIX_BYTES);
    const uint32_t segments = take(TT_NPF_SEGMENTS_BYTES), table = take(TT_NPF_KV_TABLE_BYTES);
    NpfSelectedCache cache{};
    cache.tag = (uint32_t *)take(TT_NPF_CORE_CACHE_CHUNKS * 4u);
    cache.row = (uint32_t *)take(TT_NPF_CORE_CACHE_CHUNKS * 4u);
    cache.slots = take(TT_NPF_CORE_CACHE_CHUNKS * TT_DSV41_KV_CHUNK_ENTRIES * TT_DSV41_ATTN_CHUNKS);
    cache.copies = (uint32_t *)take(TT_DSV41_SELECT_TOP * 8u);
    static_assert(sizeof(TtDsv41AttnJob) <= 256u && sizeof(TtDsv41MergeJob) <= 256u && sizeof(TtDsv41KvJob) <= 256u);
    const bool planned = job.go_addr != 0u;
    if (job.rows == 0u || (job.stores_addr | job.sinks_addr | job.work_addr | job.go_addr) % 64u ||
        at - job.work_addr != npf_core_work_bytes || (planned && job.passes == 0u)) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    const volatile TtNpfGo &go = *(const volatile TtNpfGo *)job.go_addr;
    const volatile TtNpfStores *stores = &npf_stores(job.stores_addr, planned, 0u);
    for (uint32_t id = npf_read_id; id <= npf_row_id; ++id) {
        noc_clear_outstanding(NOC0_BASE, id);
    }
    for (uint32_t w = 0; w < TT_DSV41_ATTN_ONES_BYTES / 4u; ++w) {
        ones[w] = w < TT_MVMUL_TILE_DIM / 4u ? 0x7F7F7F7Fu : 0x40404040u;
    }
    // Unit `u`'s rows' entries, a channel's a read.
    const auto fetch_unit = [&](uint32_t u) {
        for (uint32_t c = 0; c < channels; ++c) {
            const uint32_t index = u * (rows / channels);
            noc_read(NOC0_BASE, local, stores->read[c][index % endpoints],
                     stores->entries_addr + index * TT_NPF_ENTRY_BYTES, entries + c * channel_entries, channel_entries,
                     npf_gather_id);
        }
        npf_wait_reads(npf_gather_id);
    };
    const auto entry_of = [&](uint32_t r) {
        return entries + r % channels * channel_entries + r / channels * TT_NPF_ENTRY_BYTES;
    };
    // A prompt's window in DRAM (a segment's `ring`) to the tile's ring, or the tile's ring out to it.
    const auto ring_in = [&](uint32_t word) {
        NpfRun run{0u, TT_DSV41_WINDOW_BYTES};
        while (run.pending()) {
            const uint32_t done = run.done;
            noc_read(NOC0_BASE, local, stores->read[word % channels][1], (word & ~63u) + done, ring + done, run.next(),
                     npf_gather_id);
        }
        npf_wait_reads(npf_gather_id);
    };
    const auto ring_out = [&](uint32_t word) {
        NpfRun run{0u, TT_DSV41_WINDOW_BYTES};
        while (run.pending()) {
            const uint32_t done = run.done;
            npf_dram_write(local, stores->write[word % channels], (word & ~63u) + done, ring + done, run.next(),
                           npf_row_id);
        }
        noc_wait_accepted(NOC0_BASE, NOC_WRITE_BUF);
        (void)npf_wait_id(NOC0_BASE, npf_row_id);
    };
    // The tile's window as the positions before the pass's row `row` of the segment `g` left it: the prompt's from
    // DRAM where the segment's rows before it are fewer than the ring's slots (empty before position 0), then those
    // rows' entries, the slots' worth at most. A reuse layer's tile also takes the prompt's page table.
    const auto window_in = [&](const volatile TtNpfSegment &g, uint32_t row) {
        const uint32_t before = row - g.first, lo = before < slots ? g.first : row - slots;
        const bool carried = g.ring & TT_NPF_RING_CARRIED;
        for (uint32_t w = 0; before < slots && g.position == 0u && w < TT_DSV41_WINDOW_BYTES / 4u; ++w) {
            ((volatile uint32_t *)ring)[w] = 0u;
        }
        if (before < slots && g.position != 0u && !carried) {
            ring_in(g.ring);
        }
        // A carried segment's positions before its first row: the chip before's rows, the last `back` of them.
        const uint32_t carry_end = (((const volatile uint32_t *)segments)[2] + TT_NPF_CARRY_UNITS) * rows;
        // Narrow homes provide 128 live positions in the predecessor.
        // The other 16 slots of the 144-slot layout are always masked.
        const bool narrow = !planned && stores->home_rows == 128u;
        const uint32_t history = narrow ? TT_DSV41_WINDOW : slots;
        const uint32_t back = carried && before < history ? history - before : 0u;
        if (narrow && carried && before < slots) {
            // No selected keys have been staged yet for this segment.
            for (uint32_t w = 0; w < TT_NPF_ENTRY_BYTES / 4u; ++w) PHYS_WR32(keys + w * 4u, 0u);
            settle(keys + TT_NPF_ENTRY_BYTES - 4u);
            for (uint32_t j = back + 1u; j <= slots - before; ++j) {
                npf_window_put(ring, (g.position + slots - j) % slots, keys);
            }
        }
        for (uint32_t j = back; j > 0u; --j) {
            const uint32_t at = carry_end - j;
            if (j == back || at % rows == 0u) {
                fetch_unit(at / rows);
            }
            npf_window_put(ring, (g.position - j) % slots, entry_of(at % rows));
        }
        for (uint32_t at = lo; at < row; ++at) {
            if (at == lo || at % rows == 0u) {
                fetch_unit(at / rows);
            }
            npf_window_put(ring, (g.position + at - g.first) % slots, entry_of(at % rows));
        }
        if (job.selected) {
            noc_read(NOC0_BASE, local, stores->read[g.table % channels][1], g.table & ~63u, table,
                     TT_NPF_KV_TABLE_BYTES, npf_gather_id);
            npf_wait_reads(npf_gather_id);
            FENCE(); // The table landed behind the data cache.
            // The cache's chunks are this table's prompt's, as a pass's layer holds them.
            for (uint32_t c = 0; c < TT_NPF_CORE_CACHE_CHUNKS; ++c) {
                cache.tag[c] = 0u;
                cache.row[c] = 0u;
            }
        }
    };
    // Row `row`'s segment; none for a carried one with fewer positions before it than the window's slots.
    const auto segment_at = [&](uint32_t row)->const volatile TtNpfSegment * {
        const volatile TtNpfSegment *g = npf_segment_of(segments, row);
        return g && (g->ring & TT_NPF_RING_CARRIED) &&
                       g->position < (!planned && stores->home_rows == 128u ? TT_DSV41_WINDOW : slots)
                   ? nullptr : g;
    };
    // Row `row`'s q and, of a reuse layer's, its selection, each to the one of two places its parity says.
    const auto fetch_q = [&](uint32_t row) {
        const uint32_t index = row / channels, coord = stores->read[row % channels][index % endpoints];
        NpfRun run{0u, TT_NPF_Q_BYTES};
        while (run.pending()) {
            const uint32_t done = run.done;
            noc_read(NOC0_BASE, local, coord, stores->q_addr + index * TT_NPF_Q_BYTES + done,
                     q + row % 2u * TT_NPF_Q_BYTES + done, run.next(), npf_read_id + row % 2u);
        }
        if (job.selected) {
            noc_read(NOC0_BASE, local, coord, stores->selected_addr + index * TT_NPF_SELECTION_BYTES,
                     selections + row % 2u * TT_NPF_SELECTION_BYTES, TT_NPF_SELECTION_BYTES, npf_read_id + row % 2u);
        }
    };
    uint32_t waited = 0, in_units = 0, in_merges = 0, waited_writes = 0, waited_go = 0, gathered = 0, selecting = 0;
    const uint32_t begin = wall_clock();
    trisc_start(1u, dsv41_math_start);
    for (uint32_t pass = 0; pass < (planned ? job.passes : 1u); ++pass) {
        const uint32_t asked = wall_clock();
        while (planned && go.pass < pass + 1u) {
        }
        waited_go += wall_clock() - asked;
        stores = &npf_stores(job.stores_addr, planned, pass);
        uint32_t lap = wall_clock();
        const auto took = [&](uint32_t &part) {
            const uint32_t now = wall_clock();
            part += now - lap;
            lap = now;
        };
        npf_segments_read(*stores, segments, npf_gather_id);
        const volatile uint32_t *header = (const volatile uint32_t *)segments;
        const TtNpfCounted counted{header[TT_NPF_SEGMENTS_COUNTED_WORD], header[TT_NPF_SEGMENTS_COUNTED_COUNT_WORD]};
        const volatile TtNpfSegment *g = segment_at(first);
        if (!g) {
            trisc_stop(1u);
            ep32_fail(TT_EP32_ERROR_JOB);
            return;
        }
        window_in(*g, first);
        fetch_q(first);
        for (uint32_t row = first; row < first + job.rows; ++row) {
            const uint32_t r = row % rows, parity = row % 2u, row_q = q + parity * TT_NPF_Q_BYTES;
            const uint32_t row_o = o + parity * TT_NPF_O_BYTES;
            // The row's unit's entries and RoPE rows, at the tile's first row and where a unit starts.
            const bool unit_starts = row == first || r == 0u;
            if (unit_starts) {
                fetch_unit(row / rows);
            }
            if (unit_starts && !npf_rope_read(*stores, segments, row - r, rows, rope_rows, npf_gather_id)) {
                trisc_stop(1u);
                ep32_fail(TT_EP32_ERROR_JOB);
                return;
            }
            if (unit_starts) {
                npf_wait_reads(npf_gather_id);
            }
            if (row + 1u < first + job.rows) {
                fetch_q(row + 1u);
            }
            npf_wait_reads(npf_read_id + parity);
            took(waited);
            // The row starts a segment: its prompt's window.
            if (row - g->first >= g->rows) {
                g = segment_at(row);
            }
            if (!g) {
                trisc_stop(1u);
                ep32_fail(TT_EP32_ERROR_JOB);
                return;
            }
            if (row == g->first && row != first) {
                window_in(*g, row);
            }
            const uint32_t position = g->position + row - g->first;
            npf_window_put(ring, position % slots, entry_of(r));
            // Later queries still consume the window entry. Only counted outputs enter the layer's FFN.
            if (!npf_counted_holds(counted, row)) {
                if (row + 1u - g->first == g->rows) {
                    ring_out(g->ring_out);
                    took(waited_writes);
                }
                continue;
            }
            for (uint32_t t = 0; t < tiles; ++t) {
                const Dsv41Run run = dsv41_window_run(position, position + 1u, t);
                if (run.lo > run.hi) {
                    trisc_stop(1u);
                    ep32_fail(TT_EP32_ERROR_JOB);
                    return;
                }
                npf_mask_put(masks[t], run.lo, run.hi);
            }
            // A reuse layer's row: its selected keys in tiles after the window's, the last one's tail masked.
            uint32_t count = 0;
            if (job.selected) {
                uint32_t coords[channels];
                // A channel's second and third endpoints, a row's by its parity.
                for (uint32_t c = 0; c < channels; ++c) {
                    coords[c] = stores->read[c][1u + row / channels % (endpoints - 1u)];
                }
                cache.mark = row + 1u;
                count = npf_core_selected(selections + parity * TT_NPF_SELECTION_BYTES, table, coords, staged, scratch,
                                          fixes, kv, keys, gathered, cache);
                took(selecting);
            }
            if (count > TT_DSV41_SELECT_TOP) {
                trisc_stop(1u);
                ep32_fail(TT_EP32_ERROR_JOB);
                return;
            }
            const uint32_t selected_tiles = (count + TT_MVMUL_TILE_DIM - 1u) / TT_MVMUL_TILE_DIM;
            const uint32_t sections = 1u + (selected_tiles + section_tiles - 1u) / section_tiles;
            for (uint32_t t = 0; t < selected_tiles; ++t) {
                const uint32_t valid = count - t * TT_MVMUL_TILE_DIM;
                npf_mask_put(masks[tiles + t], valid < TT_MVMUL_TILE_DIM ? valid : 0u,
                             valid < TT_MVMUL_TILE_DIM ? TT_MVMUL_TILE_DIM : 0u);
            }
            // The merges' RoPE rows: each of the row's chunks' rows four times.
            for (uint32_t k = 0; k < TT_DSV41_MERGE_ROPE_CHUNKS * 4u; ++k) {
                copy_words((void *)(merge_rope + k * 64u),
                           (const volatile void *)(rope_rows + r * TT_NPF_ROPE_BYTES + k / 4u * 64u), 64u);
            }
            const uint32_t scale_bits = *(const volatile uint32_t *)(row_q + TT_DSV41_ATTN_Q_BYTES);
            unit.passes = 1u;
            unit.q_addr = row_q;
            unit.p_addr = p;
            unit.output_addr = partial;
            unit.cycles_addr = job_cycles;
            unit.sections = sections;
            unit.section_addr[0] = ring;
            unit.section_tiles[0] = tiles;
            for (uint32_t s = 1; s < sections; ++s) {
                const uint32_t before = (s - 1u) * section_tiles, left = selected_tiles - before;
                unit.section_addr[s] = keys + before * TT_DSV41_ATTN_TILE_BYTES;
                unit.section_tiles[s] = left < section_tiles ? left : section_tiles;
            }
            unit.masks_addr = uint32_t(masks);
            unit.scale_bits = scale_bits;
            unit.ones_addr = uint32_t(ones);
            unit.stash_addr = stash;
            unit.grouped = 1u;
            settle((uint32_t)&unit.grouped);
            dsv41_attn_run(unit);
            repack_step_end();
            writes.pump();
            took(in_units);
            // The row's o's place is free once the row two before has left it.
            writes.drain();
            noc_wait_accepted(NOC0_BASE, NOC_WRITE_BUF);
            (void)npf_wait_id(NOC0_BASE, npf_write_id + parity);
            took(waited_writes);
            merge.passes = groups;
            merge.partials = 1u;
            merge.scale_bits = scale_bits;
            merge.sink_addr = job.sinks_addr;
            merge.rope_addr = merge_rope;
            merge.weights_addr = weights;
            merge.output_addr = row_o;
            merge.cycles_addr = job_cycles;
            merge.in_stride = TT_DSV41_MERGE_IN_BYTES;
            merge.sink_stride = TT_DSV41_MERGE_STATS_BYTES;
            merge.output_stride = TT_DSV41_MERGE_OUT_BYTES;
            merge.o_addr[0] = partial;
            merge.stats_addr[0] = partial + TT_DSV41_MERGE_O_BYTES;
            settle((uint32_t)&merge.stats_addr[0]);
            dsv41_merge_run(merge);
            repack_step_end();
            writes.add(stores->write[row % channels], stores->o_addr + row / channels * TT_NPF_O_BYTES, row_o,
                       TT_NPF_O_BYTES, npf_write_id + parity);
            writes.pump();
            took(in_merges);
            // The segment's last row: its prompt's window to DRAM.
            if (row + 1u - g->first == g->rows) {
                ring_out(g->ring_out);
                took(waited_writes);
            }
        }
        writes.drain();
        noc_wait_accepted(NOC0_BASE, NOC_WRITE_BUF);
        (void)npf_wait_id(NOC0_BASE, npf_write_id);
        (void)npf_wait_id(NOC0_BASE, npf_write_id + 1u);
        took(waited_writes);
        if (planned) {
            npf_answer(job.go_addr, pass, job.done_coord, job.done_addr);
        }
    }
    trisc_stop(1u);
    cfg(120u, uint32_t(DataFormat::BF16));
    hc_dots_end();
    volatile uint32_t *cycles = (volatile uint32_t *)job.cycles_addr;
    cycles[0] = wall_clock() - begin;
    cycles[1] = waited;
    cycles[2] = in_units;
    cycles[3] = in_merges;
    cycles[4] = waited_writes;
    cycles[5] = waited_go;
    cycles[6] = gathered;
    cycles[7] = selecting;
}

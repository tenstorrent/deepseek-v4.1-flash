// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// The prefill image's benches (dsv41_prefill_map.h), over decode's proxies.

// The home chip's leaf (TtDsv41PfRunJob): `rows` consecutive rows of one stream from its position `position` on
// `chip` (its main KV a 95K context's, whatever the position), a quad of members a row, each quad taking its next row
// from the run's dealer (TtDsv41PfDealJob) at its own rate. `teams` of the chip's teams also keep a stream's DRAM side
// going, a 64-row unit's bytes a team every `stream_us`. `leave` of its teams leave the rows once each for `hold_us` (a
// unit's time), at even shares of the rows dealt. The gathers' datums on NoC `datums_noc`. A member pulls its row's
// partials by `pulls`: 0 all on NoC 0, 1 all on NoC 1, 2 its row's members in turn (decode's), 3 each on the NoC of the
// shorter way back to it (dsv41_pf_pull_nocs). A row's selections lie in `pieces` runs of consecutive entries
// (synthetic: 512 is entries in no order). With `fill` the members also fill a second cache of that many entries from
// DRAM beside the rows, from `fill_us` after their start, and a check launch's rows then read it. A member reads a
// cache tile's entries on the NoC its table's word names (TT_DSV41_PF_NOC1): NoC 1 for dsv41_pf_noc1_eighths eighths
// of the tiles by the teams streaming, or `noc1_eighths` where given (the probe of the NoCs' knees:
// 8 is every gather on NoC 1), and NoC 0 for the tiles whose way back gains the most
// there (dsv41_pf_gathers_on_noc1). A row's window is the stream's ring below the run (in DRAM in the staging's lay, a
// piece a channel, read by every window member at the launch's start, and written back by the last row's, then compared
// with the proxy's ring) and the run's own entries, each made by its row's window member from the row's kv and read by
// the others from the strip's faces in the cache tiles' L1 (dsv41_prefill_map.h); a check launch's faces are compared
// with the proxy's entries. `control` corrupts what the device reads after the proxy has run and the compare must then
// fail: 1 a selected entry where the gathers read it, 3 a selected entry in DRAM before the fill, 4 a bit of one row's
// kv (its entry must differ, and of the rows only ones that see it, half of them at least), 5 a bit of a ring entry
// that the run's first rows see (only those may differ, half of them at least: the masks' edge to the position from
// above).
//
// With `compress` (a cache layer's ratio, 2 or 1) the run also makes the layer's new entries: `compressors`
// tiles that are no member run decode's compress job over the run's rows (TtDsv41PfCompressJob), each entry to the
// stream's main KV, to its place in the cache and its index key to the dealer's tile, and the dealer deals a row once
// its entries are counted in. A row's selections then end with the newest entries it may see, its own pair's included
// (dsv41_pf_selected), and the stream's entries at the run's indices are the made ones, zero before each launch. The
// stream's state ring is decode's, random before the launch. The rows start `lead_us` after the compressors (a step's
// run under the layer before); with `stall_us` the run's middle job waits that long before it runs, and the rows
// behind the gate with it. Controls: 6 a bit of one row's compressor kv in its job's block (its entry and its job's
// keys differ, and of the rows only ones that select the entry), 7 the signs of the pending pair's kv in the ring (a
// run from an odd position: its first entry), 8 the stalled job with the dealer told the run has no compressors (the
// gate off: rows read entries not yet made).
//
// With `selections` (the run from its scan; a compressing run's) the stream holds the entries before the
// run's and a row's selections are those its tasks hold in DRAM, as the scan leaf's last launch left them (1: in the
// order they landed, the host writing none of them; 2: sorted by the host), a row that selects all it sees (the scan
// has none for it) the host's rule's.
//
// With a `walk` (the run bench's, a selecting run's) the stream below the run is what the walk's earlier runs made:
// its main KV in DRAM and its window ring at the first launch are as the device left them, neither written by the
// host, and the cache's entries are host-laid from the proxy's copy of them (the scan leaf's launches use the same
// tiles' L1).

// A walked stream (the run bench's walk_to): what the walk's earlier runs made of it, as the proxy has it and as the
// device left it in DRAM: entry i's main KV bytes and index key, the compressor's state ring after the last run
// (none before the first), its norms and wk, and the stream's entries at the walk's end (index K's stripes are laid
// for them from the walk's first run). The stream's first `unheld` entries' keys are in no chunk of index K: their
// runs had no row to scan, so no holder ran on the leaf (the keys were compared on the dealer's tile), and the host
// lays their chunks.
struct Dsv41PfWalk {
    uint32_t end, unheld;
    std::vector<std::vector<uint8_t>> entries, keys;
    std::vector<float> ring, norm, knorm;
    std::vector<uint16_t> wk;
};

// A bench's timed launches: their median, least and most (the rows' leaf's: none of a control's run).
struct Dsv41PfTimed {
    double mid, least, most;
};

struct Dsv41PfLeaf {
    uint32_t rows, position, teams, datums_noc, pulls, pieces, control;
    double stream_us;
    uint32_t leave;
    double hold_us;
    uint32_t fill;
    double fill_us;
    // Whether the gathers read the layer's entries from the members' L1 (TtDsv41PfRunJob cache), not from DRAM.
    bool cache;
    uint32_t compress, compressors;
    double lead_us, stall_us;
    uint32_t selections;
    const Dsv41PfWalk *walk;
    // The cache tile the resident cache's lay starts on (TtDsv41PfRunJob cache_first, in cache chunks).
    uint32_t lay_tile;
    std::optional<uint32_t> noc1_eighths;
};

constexpr uint32_t dsv41_pf_context = 95000u, dsv41_pf_entries = dsv41_pf_context / 2u, dsv41_pf_team = 10u;
constexpr uint32_t dsv41_pf_task_out_bytes = TT_DSV41_UNIT_MERGES * TT_DSV41_MERGE_OUT_BYTES;
constexpr uint32_t dsv41_pf_row_out_bytes = TT_DSV41_ROW_UNITS * dsv41_pf_task_out_bytes;

// fn(i) for every i below n over the process's standing threads (dsv41_on_standing), the host's cores' count at most:
// host_parallel on a make's path, where a turn's calls made and joined some hundred threads with the device idle.
template<typename F> static void dsv41_pf_parallel(size_t n, const F &fn) {
    std::atomic<size_t> next = 0;
    dsv41_on_standing(std::min<size_t>(n, std::max(1u, std::thread::hardware_concurrency())), [&](size_t) {
        for (size_t i = next++; i < n; i = next++) {
            fn(i);
        }
    });
}

// Waits for the jobs begun `beside` the caller's work, none left: throws what the first to fail threw.
static void dsv41_pf_joined(std::deque<Dsv41Beside> &beside) {
    for (Dsv41Beside &job : beside) {
        job.join();
    }
    beside.clear();
}

// The leaf's stream's main KV of `entries` entries: its page table to `paged` entries (a page's stripes from a channel
// that turns with the page) and every entry in its chunk, a stripe a write.
static std::vector<uint32_t> dsv41_pf_write_kv(TtSimApi &api, size_t chip, uint32_t entries, uint32_t paged) {
    constexpr uint32_t exps = TT_DSV41_ATTN_CHUNKS, datums = TT_DSV41_KV_ENTRY_BYTES - exps;
    const uint32_t pages = (paged + TT_DSV41_KV_PAGE_ENTRIES - 1u) / TT_DSV41_KV_PAGE_ENTRIES;
    if (paged < entries || pages > TT_DSV41_KV_PAGES || pages > dsv41_kv_pool_pages) {
        throw std::runtime_error("prefill leaf: a stream of " + std::to_string(entries) + " entries, paged to " +
                                 std::to_string(paged) + ", is past its pages");
    }
    std::vector<uint32_t> table(TT_DSV41_KV_PAGES, 0u);
    for (uint32_t p = 0; p < pages; ++p) {
        table[p] = (dsv41_kv_dram_addr + p * TT_DSV41_KV_STRIPE_BYTES) | (3u * p % uint32_t(bh_dram_channels));
    }
    const uint32_t stripes = (entries + TT_DSV41_KV_STRIPE_ENTRIES - 1u) / TT_DSV41_KV_STRIPE_ENTRIES;
    host_parallel(stripes, [&](size_t s) {
        const uint32_t first = uint32_t(s) * TT_DSV41_KV_STRIPE_ENTRIES;
        std::vector<uint8_t> stripe(TT_DSV41_KV_STRIPE_BYTES, 0u);
        for (uint32_t i = 0; i < TT_DSV41_KV_STRIPE_ENTRIES && first + i < entries; ++i) {
            const auto bytes = dsv41_gather_entry(0u, first + i);
            uint8_t *chunk = stripe.data() + i / TT_DSV41_KV_CHUNK_ENTRIES * TT_DSV41_KV_CHUNK_BYTES;
            const uint32_t e = i % TT_DSV41_KV_CHUNK_ENTRIES;
            std::memcpy(chunk + e * exps, bytes.data(), exps);
            std::memcpy(chunk + TT_DSV41_KV_CHUNK_ENTRIES * exps + e * datums, bytes.data() + exps, datums);
        }
        const TtDsv41DramChunk at = dsv41_kv_chunk(table[first / TT_DSV41_KV_PAGE_ENTRIES], first);
        write_tile_bytes(api, chip, dram_endpoint(at.channel, 0u).coord, at.addr, stripe.data(), stripe.size());
    });
    return table;
}

// A stream's `entries` entries (entry e's bytes `entry_of(e)`) as the L1 of a chip's cache tiles holds them
// (dsv41_prefill_map.h), the cache's first entry at place `first` of the lay: into `bytes_of`, a tile's bytes from
// TT_DSV41_PF_CACHE_ADDR on, grown to hold them (several caches' share them).
template<class F>
static void dsv41_pf_cache_bytes(std::vector<std::vector<uint8_t>> &bytes_of, uint32_t first, uint32_t entries,
                                 F entry_of) {
    constexpr uint32_t count = TT_DSV41_PF_CACHE_TILES;
    const uint32_t chunks = (entries + TT_DSV41_PF_CHUNK_ENTRIES - 1u) / TT_DSV41_PF_CHUNK_ENTRIES,
                   first_chunk = first / TT_DSV41_PF_CHUNK_ENTRIES;
    if (bytes_of.size() != count || first % TT_DSV41_PF_CHUNK_ENTRIES ||
        (first_chunk + std::max(chunks, count) + count - 1u) / count > TT_DSV41_PF_CACHE_CHUNKS) {
        throw std::runtime_error("prefill leaf: the chip's " + std::to_string(bytes_of.size()) +
                                 " members are not the cache's " + std::to_string(count) + " tiles, or " +
                                 std::to_string(entries) + " entries from place " + std::to_string(first) +
                                 " pass their chunks");
    }
    host_parallel(count, [&](size_t tile) {
        for (uint32_t chunk = (uint32_t(tile) + count - first_chunk % count) % count; chunk < std::max(chunks, count);
             chunk += count) {
            const uint32_t begin = first + chunk * TT_DSV41_PF_CHUNK_ENTRIES;
            for (uint32_t place = begin; place < begin + TT_DSV41_PF_CHUNK_ENTRIES; ++place) {
                const uint32_t e = dsv41_pf_cache_entry(first, place);
                if (e >= entries) {
                    continue;
                }
                const auto entry = entry_of(e);
                const TtDsv41PfCached at = dsv41_pf_cached(place);
                std::vector<uint8_t> &bytes = bytes_of[tile];
                bytes.resize(
                    std::max<size_t>(bytes.size(), at.datums + TT_DSV41_PF_ENTRY_DATUM_BYTES - TT_DSV41_PF_CACHE_ADDR));
                std::copy_n(entry.begin(), TT_DSV41_ATTN_CHUNKS, bytes.begin() + at.exps - TT_DSV41_PF_CACHE_ADDR);
                std::copy(entry.begin() + TT_DSV41_ATTN_CHUNKS, entry.end(),
                          bytes.begin() + at.datums - TT_DSV41_PF_CACHE_ADDR);
            }
        }
    });
}

// Those bytes host-landed in the L1 of the chip's cache tiles `tiles`: a tile a write, one at a time (a tile's L1 goes
// through the host's one window).
static void dsv41_pf_write_cache_bytes(TtSimApi &api, size_t chip, const std::vector<uint32_t> &tiles,
                                       const std::vector<std::vector<uint8_t>> &bytes_of) {
    for (size_t tile = 0; tile < tiles.size(); ++tile) {
        write_tile_bytes(api, chip, tiles[tile], TT_DSV41_PF_CACHE_ADDR, bytes_of.at(tile).data(),
                         bytes_of.at(tile).size());
    }
}

// The leaf's stream's `entries` entries (entry e's bytes `entry_of(e)`) in the L1 of the chip's cache tiles `tiles`,
// the cache's first entry at place `first` of the lay, host-landed.
template<class F>
static void dsv41_pf_write_cache(TtSimApi &api, size_t chip, const std::vector<uint32_t> &tiles, uint32_t first,
                                 uint32_t entries, F entry_of) {
    std::vector<std::vector<uint8_t>> bytes_of(tiles.size());
    dsv41_pf_cache_bytes(bytes_of, first, entries, entry_of);
    dsv41_pf_write_cache_bytes(api, chip, tiles, bytes_of);
}

// The reads of each cache tile's fill of a cache of `entries` entries from the stream's pages `pages`, the cache's
// first entry at place `first` of the lay: a cache chunk's DRAM chunks that lie together in one read, through the
// tile's own endpoint of their channel; of the cache's first entries (dealt an entry a tile), an entry's exponents and
// its datums a read each.
static std::vector<std::vector<TtDsv41PfFill>> dsv41_pf_fills(const std::vector<uint32_t> &pages, uint32_t entries,
                                                              uint32_t first) {
    std::vector<std::vector<TtDsv41PfFill>> fills(TT_DSV41_PF_CACHE_TILES);
    for (uint32_t e = 0; e < std::min(entries, TT_DSV41_PF_START_ENTRIES); ++e) {
        const uint32_t place = dsv41_pf_cache_place(first, e), tile = dsv41_pf_cache_tile(place),
                       i = e % TT_DSV41_KV_CHUNK_ENTRIES;
        const TtDsv41PfCached to = dsv41_pf_cached(place);
        const TtDsv41DramChunk at = dsv41_kv_chunk(pages[e / TT_DSV41_KV_PAGE_ENTRIES], e);
        const uint32_t coord = dram_endpoint(at.channel, tile % TT_BH_DRAM_ENDPOINTS).coord;
        fills[tile].push_back({coord, at.addr + i * TT_DSV41_ATTN_CHUNKS, TT_DSV41_ATTN_CHUNKS, to.exps});
        fills[tile].push_back(
            {coord, at.addr + TT_DSV41_KV_CHUNK_ENTRIES * TT_DSV41_ATTN_CHUNKS + i * TT_DSV41_PF_ENTRY_DATUM_BYTES,
             TT_DSV41_PF_ENTRY_DATUM_BYTES, to.datums});
    }
    for (uint32_t e = TT_DSV41_PF_START_ENTRIES; e < entries; e += TT_DSV41_KV_CHUNK_ENTRIES) {
        const uint32_t tile = dsv41_pf_cache_tile(first + e), dst = dsv41_pf_cache_addr(first + e);
        const TtDsv41DramChunk at = dsv41_kv_chunk(pages[e / TT_DSV41_KV_PAGE_ENTRIES], e);
        const uint32_t coord = dram_endpoint(at.channel, tile % TT_BH_DRAM_ENDPOINTS).coord;
        std::vector<TtDsv41PfFill> &reads = fills[tile];
        const bool joins = !reads.empty() && e % TT_DSV41_PF_CHUNK_ENTRIES != 0u && reads.back().coord == coord &&
                           reads.back().addr + reads.back().bytes == at.addr &&
                           reads.back().dst + reads.back().bytes == dst;
        if (joins) {
            reads.back().bytes += TT_DSV41_KV_CHUNK_BYTES;
            continue;
        }
        reads.push_back({coord, at.addr, TT_DSV41_KV_CHUNK_BYTES, dst});
    }
    return fills;
}

// The run's own entries at a layer that makes them (none: ratio 0), as the proxy has them: the run's first new entry
// and each in order (a main KV entry's bytes); each compress job's block as it lies in DRAM, its packed keys as the
// kernel leaves them (TT_DSV41_PF_KEYS_BYTES, the job's new entries' first) and its first entry's place in the run's;
// the stream's state ring before the run and after it; the compressor's norms and wk's strips; and, where the pass
// bench makes them, the entries' index keys in order as a user's state holds them (dsv41_state_key_bytes each).
struct Dsv41PfMade {
    uint32_t ratio = 0, first = 0;
    std::vector<std::vector<uint8_t>> entries, blocks, keys;
    std::vector<uint32_t> job_first;
    std::vector<float> ring, norm, knorm;
    std::vector<uint8_t> ring_after;
    std::vector<uint16_t> wk;
    // The stream's entries below the run as a walk's earlier runs made them (none: the synthetic stream's).
    const std::vector<std::vector<uint8_t>> *below = nullptr;
    std::vector<uint8_t> stream_keys = {};
    uint32_t end() const {
        return first + uint32_t(entries.size());
    }
    // The made entries a row at `position` sees end here: those its position completes, its own included.
    uint32_t seen(uint32_t position) const {
        return ratio ? std::min(end(), std::max(first, (position + 1u) / ratio)) : 0u;
    }
};

// The stream's entry `entry` as a run's rows read it: the run's own where it made it, a walk's earlier runs' below
// it, else the synthetic stream's.
static std::array<uint8_t, TT_DSV41_KV_ENTRY_BYTES> dsv41_pf_entry(const Dsv41PfMade &made, uint32_t entry) {
    const bool own = entry >= made.first && entry < made.end(), walked = entry < made.first && made.below != nullptr;
    if (!own && !walked) {
        return dsv41_gather_entry(0u, entry);
    }
    std::array<uint8_t, TT_DSV41_KV_ENTRY_BYTES> bytes;
    std::copy_n((own ? made.entries[entry - made.first] : made.below->at(entry)).begin(), bytes.size(), bytes.begin());
    return bytes;
}

// The stream's entry `entry` as its main KV holds it in DRAM (dsv41_write_kv_entry's place in the page `page`).
static std::vector<uint8_t> dsv41_pf_kv_entry(TtSimApi &api, size_t chip, uint32_t page, uint32_t entry) {
    constexpr uint32_t exps = TT_DSV41_ATTN_CHUNKS, datums = TT_DSV41_PF_ENTRY_DATUM_BYTES;
    const TtDsv41DramChunk chunk = dsv41_kv_chunk(page, entry);
    const uint32_t coord = dram_endpoint(chunk.channel, 0u).coord, slot = entry % TT_DSV41_KV_CHUNK_ENTRIES;
    std::vector<uint8_t> got(TT_DSV41_KV_ENTRY_BYTES);
    read_tile_bytes(api, chip, coord, chunk.addr + slot * exps, got.data(), exps);
    read_tile_bytes(api, chip, coord, chunk.addr + TT_DSV41_KV_CHUNK_ENTRIES * exps + slot * datums, got.data() + exps,
                    datums);
    return got;
}

// The rule of a row that sees `visible` entries of its stream, TT_DSV41_PF_ROW_KEYS at most: it selects every one, in
// order, with no scan (the release attends all of them; decode's select needs more to choose from).
constexpr bool dsv41_pf_selects_all(uint32_t visible) {
    return visible <= TT_DSV41_PF_ROW_KEYS;
}

// `need` distinct of `pool` places in `pieces` runs of consecutive ones at random places (their lengths
// TT_DSV41_PF_ROW_KEYS / pieces and one more, mixed evenly), the runs in no order.
static std::vector<uint32_t> dsv41_pf_placed_runs(std::mt19937 &random, uint32_t pieces, uint32_t need, uint32_t pool) {
    const uint32_t shorter = TT_DSV41_PF_ROW_KEYS / pieces, longer = TT_DSV41_PF_ROW_KEYS - shorter * pieces;
    std::set<uint32_t> taken;
    std::vector<uint32_t> places;
    for (uint32_t piece = 0; places.size() < need;) {
        const uint32_t run = std::min(shorter + ((piece + 1u) * longer / pieces - piece * longer / pieces),
                                      need - uint32_t(places.size()));
        const uint32_t first = uint32_t(random() % (pool - run + 1u));
        bool free = true;
        for (uint32_t i = 0; i < run; ++i) {
            free = free && !taken.count(first + i);
        }
        for (uint32_t i = 0; free && i < run; ++i) {
            taken.insert(first + i);
            places.push_back(first + i);
        }
        piece += free ? 1u : 0u;
    }
    return places;
}

// `need` of `pool` places where runs can no longer be placed at random among them (under twice a row's selections):
// every place but random ones, the runs between those in no order.
static std::vector<uint32_t> dsv41_pf_kept_runs(std::mt19937 &random, uint32_t need, uint32_t pool) {
    std::set<uint32_t> left;
    while (left.size() < pool - need) {
        left.insert(uint32_t(random() % pool));
    }
    std::vector<std::vector<uint32_t>> runs;
    for (uint32_t i = 0; i < pool; ++i) {
        if (left.count(i)) {
            continue;
        }
        if (runs.empty() || runs.back().back() + 1u != i) {
            runs.emplace_back();
        }
        runs.back().push_back(i);
    }
    std::shuffle(runs.begin(), runs.end(), random);
    std::vector<uint32_t> places;
    for (const std::vector<uint32_t> &run : runs) {
        places.insert(places.end(), run.begin(), run.end());
    }
    return places;
}

// Row `row`'s selections of a stream's `entries` entries before the run and the run's own that a row at `position`
// sees (its own position's the last). With no more than 512 of them, every one (dsv41_pf_selects_all). Else 512:
// distinct, runs of consecutive entries in no order (dsv41_pf_placed_runs, `pieces` of them, among the stream's
// where those are 512, else among all the row sees; dsv41_pf_kept_runs where those are too few to place runs
// among), ending with the newest of the run's own it sees (a DRAM chunk's count at most).
static std::vector<uint32_t> dsv41_pf_selected(uint32_t row, uint32_t pieces, uint32_t entries, const Dsv41PfMade &made,
                                               uint32_t position) {
    constexpr uint32_t keys = TT_DSV41_PF_ROW_KEYS;
    const uint32_t seen = made.seen(position), newest = std::min(seen - made.first, TT_DSV41_KV_CHUNK_ENTRIES),
                   old = made.ratio ? std::min(entries, made.first) : entries, visible = old + seen - made.first,
                   pool = old >= keys ? old : visible - newest;
    // The i-th entry the row sees: the stream's, then the run's own.
    const auto entry = [&](uint32_t i) { return i < old ? i : made.first + (i - old); };
    std::vector<uint32_t> selected;
    if (dsv41_pf_selects_all(visible)) {
        for (uint32_t i = 0; i < visible; ++i) {
            selected.push_back(entry(i));
        }
        return selected;
    }
    std::mt19937 random(9001u + row);
    for (uint32_t place : pool < 2u * keys ? dsv41_pf_kept_runs(random, keys - newest, pool)
                                           : dsv41_pf_placed_runs(random, pieces, keys - newest, pool)) {
        selected.push_back(entry(place));
    }
    for (uint32_t e = seen - newest; e < seen; ++e) {
        selected.push_back(e);
    }
    return selected;
}

// A run's compressor on the host: random kv and gate columns and scales for its `rows` rows from `position` at
// `ratio`, a random state ring, norms and wk (as the compressor's bench has them), and what decode's proxy
// (dsv41_compress_expected) makes of them job by job, in the device's cut (dsv41_pf_job_rows). On a walked stream
// (`walk`) the compressor is the walk's from run to run: the state ring as the run before left it, its norms and wk,
// and the stream below the run is the walk's.
static Dsv41PfMade dsv41_pf_made(uint32_t position, uint32_t rows, uint32_t ratio, const Dsv41PfWalk *walk) {
    constexpr uint32_t job_rows = TT_DSV41_PF_JOB_ROWS, row_bytes = TT_DSV41_COMPRESS_ROW_BYTES,
                       index = TT_DSV41_INDEX_CHUNKS;
    Dsv41PfMade made{ratio, dsv41_rows_new_keys(position, rows, ratio).entry, {}, {}, {}, {}, {}, {}, {}, {}, {}};
    std::mt19937 random(9401u + position);
    made.ring.resize(TT_DSV41_COMPRESS_STATE_SLOTS * TT_DSV41_COMPRESS_STATE_BYTES / 4u);
    std::normal_distribution<float> normal(0.0f, 2.0f);
    for (float &v : made.ring) {
        v = normal(random);
    }
    const auto weights = [&](uint32_t dims) {
        std::vector<float> w(dims);
        for (float &v : w) {
            v = 1.0f + float(int32_t(random() % 65u) - 32) / 128.0f;
        }
        return w;
    };
    made.norm = weights(TT_DSV41_HEAD_DIM);
    made.knorm = weights(TT_DSV41_INDEX_DIM);
    made.wk.resize(TT_DSV41_INDEX_DIM / TT_MVMUL_TILE_DIM * TT_DSV41_COMPRESS_WK_STRIP_BYTES / 2u);
    std::normal_distribution<float> small(0.0f, 1.0f / 16.0f);
    for (uint16_t &x : made.wk) {
        x = fp32_to_bf16(small(random));
    }
    if (walk != nullptr) {
        made.below = &walk->entries;
    }
    if (walk != nullptr && !walk->ring.empty()) {
        made.ring = walk->ring;
        made.norm = walk->norm;
        made.knorm = walk->knorm;
        made.wk = walk->wk;
    }
    std::vector<float> ring = made.ring;
    for (uint32_t j = 0; j < dsv41_pf_jobs(position, rows); ++j) {
        const TtDsv41PfJobRows job = dsv41_pf_job_rows(position, rows, j);
        std::vector<uint8_t> block(TT_DSV41_PF_BLOCK_BYTES);
        std::vector<float> scales(job_rows);
        for (uint32_t r = 0; r < job.count; ++r) {
            const std::vector<uint8_t> k = dsv41_random_bfp8_block(random, 120u),
                                       g = dsv41_random_bfp8_block(random, 124u);
            std::copy(k.begin(), k.end(), block.begin() + r * row_bytes);
            std::copy(g.begin(), g.end(), block.begin() + r * row_bytes + k.size());
            scales[r] = 0.5f + float(random() % 4096u) / 1024.0f;
        }
        const Dsv41CompressExpected x = dsv41_compress_expected(block.data(), scales.data(), job.count, ratio,
                                                                job.first, ring, made.norm, made.knorm, made.wk);
        std::memcpy(&block[job_rows * row_bytes], scales.data(), job_rows * 4u);
        std::memcpy(&block[job_rows * row_bytes + 64u], x.rope.data(), x.rope.size() * 4u);
        std::vector<uint8_t> keys(TT_DSV41_PF_KEYS_BYTES);
        for (size_t k = 0; k < x.keys.size(); ++k) {
            std::copy_n(x.keys[k].begin(), index, keys.begin() + k * index);
            std::copy(x.keys[k].begin() + index, x.keys[k].end(),
                      keys.begin() + job_rows * index + k * index * TT_DSV41_INDEX_KEY_DATUMS);
        }
        made.job_first.push_back(uint32_t(made.entries.size()));
        for (const Dsv41CompressOut &entry : x.entries) {
            made.entries.push_back(entry.entry);
        }
        made.blocks.push_back(std::move(block));
        made.keys.push_back(std::move(keys));
        std::memcpy(ring.data(), x.ring.data(), x.ring.size());
    }
    made.ring_after.resize(ring.size() * 4u);
    std::memcpy(made.ring_after.data(), ring.data(), made.ring_after.size());
    return made;
}

// Whether the run's entries, keys and state ring are what decode makes of the same rows as users of
// TT_DSV41_MIN_USER_ROWS rows, a step at a time from the run's position (dsv41_compress_expected a user, the ring
// carried), each row's kv and gate columns and scale as the run's jobs' blocks hold them.
static bool dsv41_pf_made_by_users(const Dsv41PfMade &made, uint32_t position, uint32_t rows) {
    constexpr uint32_t job_rows = TT_DSV41_PF_JOB_ROWS, row_bytes = TT_DSV41_COMPRESS_ROW_BYTES,
                       index = TT_DSV41_INDEX_CHUNKS;
    std::vector<uint8_t> kv(size_t(rows) * row_bytes);
    std::vector<float> scales(rows);
    for (uint32_t j = 0; j < made.blocks.size(); ++j) {
        const TtDsv41PfJobRows job = dsv41_pf_job_rows(position, rows, j);
        std::copy_n(made.blocks[j].begin(), job.count * row_bytes, kv.begin() + (job.first - position) * row_bytes);
        std::memcpy(&scales[job.first - position], &made.blocks[j][job_rows * row_bytes], job.count * 4u);
    }
    std::vector<float> ring = made.ring;
    std::vector<std::vector<uint8_t>> entries, keys;
    for (uint32_t r = 0; r < rows; r += TT_DSV41_MIN_USER_ROWS) {
        const Dsv41CompressExpected x =
            dsv41_compress_expected(&kv[size_t(r) * row_bytes], &scales[r], std::min(rows - r, TT_DSV41_MIN_USER_ROWS),
                                    made.ratio, position + r, ring, made.norm, made.knorm, made.wk);
        for (size_t k = 0; k < x.entries.size(); ++k) {
            entries.push_back(x.entries[k].entry);
            keys.push_back(x.keys[k]);
        }
        std::memcpy(ring.data(), x.ring.data(), x.ring.size());
    }
    if (entries != made.entries || std::memcmp(ring.data(), made.ring_after.data(), made.ring_after.size()) != 0) {
        return false;
    }
    for (size_t e = 0; e < keys.size(); ++e) {
        const size_t j = size_t(std::upper_bound(made.job_first.begin(), made.job_first.end(), e) -
                                made.job_first.begin()) -
                         1u,
                     k = e - made.job_first[j];
        const std::vector<uint8_t> &block = made.keys[j];
        if (!std::equal(keys[e].begin(), keys[e].begin() + index, block.begin() + k * index) ||
            !std::equal(keys[e].begin() + index, keys[e].end(),
                        block.begin() + job_rows * index + k * index * TT_DSV41_INDEX_KEY_DATUMS)) {
            return false;
        }
    }
    return true;
}

// The run's entry `i` (of its own, in order)'s index key as the proxy has it ([dim chunk] exponents, then [dim chunk]
// [8] datums: dsv41_index_key_into's), from its job's packed keys.
static std::vector<uint8_t> dsv41_pf_made_key(const Dsv41PfMade &made, uint32_t i) {
    constexpr uint32_t index = TT_DSV41_INDEX_CHUNKS, datums = index * TT_DSV41_INDEX_KEY_DATUMS,
                       packed = TT_DSV41_PF_JOB_ROWS * index;
    const size_t j =
        size_t(std::upper_bound(made.job_first.begin(), made.job_first.end(), i) - made.job_first.begin()) - 1u;
    const std::vector<uint8_t> &block = made.keys[j];
    const uint32_t k = i - made.job_first[j];
    std::vector<uint8_t> key(block.begin() + k * index, block.begin() + (k + 1u) * index);
    key.insert(key.end(), block.begin() + packed + k * datums, block.begin() + packed + (k + 1u) * datums);
    return key;
}

// The chip's workers that are no member, in order: a run's dealer or holder, then its compressors.
static std::vector<uint32_t> dsv41_pf_spares(const std::vector<TensixWorker> &workers,
                                             const std::vector<Dsv41Member> &members) {
    std::vector<uint32_t> spares;
    for (const TensixWorker &w : workers) {
        if (std::none_of(members.begin(), members.end(), [&](const Dsv41Member &m) { return m.coord == w.coord; })) {
            spares.push_back(w.coord);
        }
    }
    return spares;
}

// What a launch lays on a run's dealer's tile above its low lines: the keys' table of the run's `key_jobs` compress
// jobs (dsv41_pf_keys), a q gate's flag lines (TT_DSV41_PF_DEAL_Q_FLAGS_ADDR on) and a holder's tail
// (TT_DSV41_PFH_TAIL_ADDR on).
struct Dsv41PfDealerTile {
    bool q_gate;
    uint32_t key_jobs;
    bool holder;
};

// Throws unless the tile holds them apart: the flag lines lie at the addresses of a leaf run's keys past a gated
// run's and of a holder's tail, so a tile with a q gate takes neither.
static void dsv41_pf_require_dealer_tile(const Dsv41PfDealerTile &tile) {
    constexpr uint32_t gated_jobs = (TT_DSV41_PF_DEAL_Q_FLAGS_ADDR - TT_DSV41_PF_KEYS_ADDR) / TT_DSV41_PF_KEYS_BYTES;
    static_assert(dsv41_pf_keys(gated_jobs) <= TT_DSV41_PF_DEAL_Q_FLAGS_ADDR &&
                  dsv41_pf_keys(TT_DSV41_PF_MAX_JOBS) > TT_DSV41_PF_DEAL_Q_FLAGS_ADDR &&
                  TT_DSV41_PFH_TAIL_ADDR >= TT_DSV41_PF_DEAL_Q_FLAGS_ADDR &&
                  TT_DSV41_PFH_TAIL_ADDR < dsv41_pf_deal_q_flag(TT_DSV41_PF_RUNS * TT_DSV41_PF_Q_ROWS, 0u));
    if (tile.q_gate && (tile.holder || tile.key_jobs > gated_jobs)) {
        throw std::runtime_error("prefill: a dealer's tile with a q gate takes no holder and the keys of " +
                                 std::to_string(gated_jobs) + " compress jobs at most (" +
                                 (tile.holder ? "a holder" : std::to_string(tile.key_jobs) + " jobs") +
                                 " asked): its rows' flag lines lie where a holder's tail and the further keys do");
    }
}

// Each of the run's compressors' kernel job at the run's ratio (the stream's state ring decode's of its first stream
// and source), the chip's cache tiles `cache`, its norms, wk's strips and the stream's pages `pages`.
static void dsv41_pf_write_compressors(TtSimApi &api, size_t chip, const std::vector<uint32_t> &compressors,
                                       const Dsv41PfMade &made, const std::vector<uint32_t> &cache,
                                       const std::vector<uint32_t> &pages) {
    for (uint32_t c = 0; c < compressors.size(); ++c) {
        const uint32_t coord = compressors[c], endpoint = c % TT_BH_DRAM_ENDPOINTS;
        TtDsv41CompressJob kernel = dsv41_pf_compress_areas();
        kernel.ratio = made.ratio;
        kernel.state_coord = dram_endpoint(0u, endpoint).coord;
        kernel.state_dram = dsv41_compress_rings_dram_addr;
        for (uint32_t ch = 0; ch < bh_dram_channels; ++ch) {
            kernel.kv_coord[ch] = dram_endpoint(ch, endpoint).coord;
        }
        const std::vector<uint8_t> no_latents(TT_DSV41_COMPRESS_LATENT_BYTES);
        write_tile_bytes(api, chip, coord, TT_DSV41_PFC_KERNEL_ADDR, &kernel, sizeof(kernel));
        write_tile_bytes(api, chip, coord, TT_DSV41_PFC_TILES_ADDR, cache.data(), cache.size() * 4u);
        write_tile_bytes(api, chip, coord, kernel.norm_addr, made.norm.data(), made.norm.size() * 4u);
        write_tile_bytes(api, chip, coord, kernel.knorm_addr, made.knorm.data(), made.knorm.size() * 4u);
        write_tile_bytes(api, chip, coord, kernel.stage_addr, made.wk.data(), made.wk.size() * 2u);
        write_tile_bytes(api, chip, coord, kernel.table_addr, pages.data(), pages.size() * 4u);
        write_tile_bytes(api, chip, coord, kernel.latent_addr, no_latents.data(), no_latents.size());
    }
}

// The run's compress jobs' blocks in DRAM, the first at `block_dram`.
static void dsv41_pf_write_blocks(TtSimApi &api, size_t chip, uint32_t block_dram,
                                  const std::vector<std::vector<uint8_t>> &blocks) {
    host_parallel(blocks.size(), [&](size_t j) {
        write_tile_bytes(api, chip, dram_endpoint(uint32_t(j % bh_dram_channels), 0u).coord,
                         dsv41_pf_block_dram(block_dram, uint32_t(j)), blocks[j].data(), blocks[j].size());
    });
}

// What a compressing launch finds: the stream's state ring before the run, and on the tile that holds the keys' table
// no count of a job done and no key of the run's `jobs` jobs.
static void dsv41_pf_write_unmade(TtSimApi &api, size_t chip, uint32_t tile, const std::vector<float> &state_ring,
                                  uint32_t jobs) {
    write_tile_bytes(api, chip, dram_endpoint(0u, 0u).coord, dsv41_compress_rings_dram_addr, state_ring.data(),
                     state_ring.size() * 4u);
    const std::vector<uint8_t> none(std::max<size_t>(jobs * TT_DSV41_PF_KEYS_BYTES, TT_DSV41_PF_MAX_COMPRESSORS * 16u));
    write_tile_bytes(api, chip, tile, TT_DSV41_PF_DEAL_MADE_ADDR, none.data(), TT_DSV41_PF_MAX_COMPRESSORS * 16u);
    write_tile_bytes(api, chip, tile, TT_DSV41_PF_KEYS_ADDR, none.data(), jobs * TT_DSV41_PF_KEYS_BYTES);
}

// The run's compressors' jobs loaded, each `job` with its own tile.
static void dsv41_pf_load_compressors(TtSimApi &api, size_t chip, const std::vector<uint32_t> &compressors,
                                      TtDsv41PfCompressJob job) {
    for (uint32_t c = 0; c < compressors.size(); ++c) {
        job.tile = c;
        load_ep32_job(api, chip, compressors[c], job);
    }
}

// The reads of a cached unit's gather over `positions`, in each of the conversion's sections: two a run of
// consecutive entries of one DRAM chunk (the firmware's pf_gather_chunked), each also counted in `served` at the
// cache tile that serves it, the cache's first entry at place `first` of the lay.
static uint32_t dsv41_pf_cached_reads(const uint32_t *positions, uint32_t keys, uint32_t first,
                                      std::vector<uint32_t> &served) {
    uint32_t reads = 0;
    for (uint32_t k = 0; k < keys; ++k) {
        const bool joins = k % TT_DSV41_GATHER_KEYS != 0u && positions[k] == positions[k - 1u] + 1u &&
                           dsv41_pf_cache_run(positions[k - 1u]) > 1u;
        reads += joins ? 0u : 2u;
        served[dsv41_pf_cache_tile(dsv41_pf_cache_place(first, positions[k]))] += joins ? 0u : 2u;
    }
    return reads;
}

// The read responses the NIU of the tile at `coord` has sent on NoC `noc` (tt-isa-documentation, NIU_SLV_RD_RESP_SENT):
// the reads the tile has served. The NIU counts them whatever runs, so the count costs the tile nothing; the host's
// own reads of a tile are on NoC 0.
static uint32_t dsv41_pf_reads_served(TtSimApi &api, size_t chip, uint32_t coord, uint32_t noc) {
    constexpr uint32_t counters = 0xFFB20200u, noc_stride = 0x10000u, rd_resp_sent = 0x32u;
    return read_u32(api, open_tile_reg(api, chip, coord, counters + noc * noc_stride + 4u * rd_resp_sent));
}

// The most, the least and the mean of a count a cache tile, with the tile of the most.
struct Dsv41PfSpread {
    uint32_t most, most_tile, least;
    double mean;
};
static Dsv41PfSpread dsv41_pf_spread(const std::vector<uint32_t> &counts) {
    const auto most = std::max_element(counts.begin(), counts.end());
    return {*most, uint32_t(most - counts.begin()), *std::min_element(counts.begin(), counts.end()),
            double(std::accumulate(counts.begin(), counts.end(), uint64_t(0))) / double(counts.size())};
}

// The leaf's stream's window at one layer (the strip): the positions from `first` on, each one's kv
// (BF16), its kv as dsv41_kv_entry takes it (a BFP8 block) and its window entry as decode's kernel makes it under
// `kv_norm`'s weights.
struct Dsv41PfStrip {
    uint32_t first;
    std::vector<float> kv_norm;
    std::vector<std::vector<uint8_t>> kv, entries;
};

// The strip of a run of `rows` rows from position `position`: the ring below its first row and the run's own
// positions. kv_norm's weights are at the scale of the stream's entries (dsv41_gather_entry), so that a row's window
// keys weigh in its output as its selections do.
static Dsv41PfStrip dsv41_pf_strip(uint32_t position, uint32_t rows) {
    constexpr uint32_t chunks = TT_DSV41_ATTN_CHUNKS;
    Dsv41PfStrip strip{position > TT_DSV41_WINDOW_SLOTS ? position - TT_DSV41_WINDOW_SLOTS : 0u, {}, {}, {}};
    std::mt19937 weights(9201u);
    for (uint32_t i = 0; i < TT_DSV41_HEAD_DIM; ++i) {
        strip.kv_norm.push_back(0x1p-4f * (1.0f + float(int32_t(weights() % 65u) - 32) / 128.0f));
    }
    const uint32_t count = position + rows - strip.first;
    strip.kv.resize(count);
    strip.entries.resize(count);
    host_parallel(count, [&](size_t i) {
        std::mt19937 random(9301u + strip.first + uint32_t(i));
        std::vector<uint16_t> kv(TT_DSV41_HEAD_DIM);
        for (uint16_t &v : kv) {
            v = fp32_to_bf16(float(int32_t(random() % 255u) - 127) / 32.0f);
        }
        strip.kv[i].resize(TT_DSV41_WINDOW_ENTRY_BYTES);
        for (uint32_t c = 0; c < chunks; ++c) {
            dsv41_bfp8_pack16(&kv[c * 16u], &strip.kv[i][c], &strip.kv[i][chunks + c * 16u]);
        }
        const std::vector<float> rope =
            dsv41_merge_rope_rows(dsv41_merge_rope(dsv41_rope_yarn, strip.first + uint32_t(i)));
        strip.entries[i] = dsv41_window_entry_expected(kv.data(), strip.kv_norm.data(), rope.data());
    });
    return strip;
}

// The strip's entry that the stream's ring holds in slot `slot` once the row at `position` is in: the newest
// position at or below it congruent to the slot; none before the stream's first.
static const std::vector<uint8_t> *dsv41_pf_ring_held(const Dsv41PfStrip &strip, uint32_t position, uint32_t slot) {
    const uint32_t back = (position % TT_DSV41_WINDOW_SLOTS + TT_DSV41_WINDOW_SLOTS - slot) % TT_DSV41_WINDOW_SLOTS;
    if (back > position) {
        return nullptr;
    }
    if (position - back < strip.first || position - back - strip.first >= strip.entries.size()) {
        throw std::runtime_error("prefill leaf: the ring's position " + std::to_string(position - back) +
                                 " is not the strip's");
    }
    return &strip.entries[position - back - strip.first];
}

// The stream's ring as a window member's staging holds it (dsv41_pf_ring_entry) once the row at `position` is in; a
// slot with no position yet is zero.
static std::vector<uint8_t> dsv41_pf_ring_bytes(const Dsv41PfStrip &strip, uint32_t position) {
    constexpr uint32_t exps = TT_DSV41_ATTN_CHUNKS;
    std::vector<uint8_t> bytes(TT_DSV41_PF_STAGED_BYTES);
    for (uint32_t slot = 0; slot < TT_DSV41_WINDOW_SLOTS; ++slot) {
        const std::vector<uint8_t> *entry = dsv41_pf_ring_held(strip, position, slot);
        if (entry == nullptr) {
            continue;
        }
        const TtDsv41PfStaged to = dsv41_pf_ring_entry(slot);
        std::copy_n(entry->begin(), exps, bytes.begin() + to.exps);
        std::copy(entry->begin() + exps, entry->end(), bytes.begin() + to.datums);
    }
    return bytes;
}

// The leaf's stream's ring in DRAM (dsv41_prefill_map.h): its pieces from the place of decode's window of the bench's
// first stream and layer, each written or read through its channel's first endpoint.
constexpr uint32_t dsv41_pf_ring_first = 0u, dsv41_pf_ring_dram = dsv41_window_dram_addr;
template<class F> static void dsv41_pf_ring_pieces(F f) {
    for (uint32_t k = 0; k < bh_dram_channels; ++k) {
        f(dram_endpoint(dsv41_pf_ring_channel(dsv41_pf_ring_first, k), 0u).coord,
          dsv41_pf_ring_dram + k * TT_DSV41_PF_RING_PIECE_BYTES, size_t(k) * TT_DSV41_PF_RING_PIECE_BYTES);
    }
}

// The ring below a run whose first row is at `position`: a stream's first run starts from an empty one.
static std::vector<uint8_t> dsv41_pf_ring_below(const Dsv41PfStrip &strip, uint32_t position) {
    return position ? dsv41_pf_ring_bytes(strip, position - 1u) : std::vector<uint8_t>(TT_DSV41_PF_STAGED_BYTES);
}

// The window unit's sections of a row at `position` as the device's conversion makes them from the ring with the row
// in: each held entry's values (BFP8, exact) in the unit's lay; a slot with no position yet is zero (the row's masks
// cover it).
static std::vector<Dsv41AttnSection> dsv41_pf_window_sections(const Dsv41PfStrip &strip, uint32_t position) {
    constexpr uint32_t chunks = TT_DSV41_ATTN_CHUNKS, face = TT_DSV41_PF_FACE_ENTRIES;
    std::vector<Dsv41AttnSection> sections;
    for (uint32_t first = 0; first < TT_DSV41_WINDOW_TILES; first += TT_DSV41_KV_SECTION_TILES) {
        const uint32_t tiles = std::min(TT_DSV41_WINDOW_TILES - first, TT_DSV41_KV_SECTION_TILES);
        const uint32_t keys = tiles * face, block_rows = TT_DSV41_ATTN_BLOCK_CHUNKS * keys;
        std::vector<uint8_t> bytes(tiles * TT_DSV41_ATTN_TILE_BYTES);
        for (uint32_t row = 0; row < TT_DSV41_ATTN_BLOCKS * block_rows; ++row) {
            const uint32_t b = row / block_rows, c = TT_DSV41_ATTN_BLOCK_CHUNKS * b + row % block_rows / keys;
            const std::vector<uint8_t> *entry = dsv41_pf_ring_held(strip, position, first * face + row % keys);
            if (entry == nullptr) {
                continue;
            }
            uint16_t values[16];
            for (uint32_t i = 0; i < 16u; ++i) {
                values[i] = dsv41_bfp8_value((*entry)[c], (*entry)[chunks + c * 16u + i]);
            }
            uint8_t *block = bytes.data() + b * block_rows * 17u;
            dsv41_bfp8_pack16(values, block + row % block_rows, block + block_rows + 16u * (row % block_rows));
        }
        sections.push_back(dsv41_attn_section(std::move(bytes), tiles));
    }
    return sections;
}

// The positions of a run of `rows` rows from `position` whose entry in the strip's faces (the cache tiles `tiles`,
// slot `slot`) is not the proxy's, or whose flag is not the launch's `nonce`: a face a read.
static std::vector<uint32_t> dsv41_pf_faces_differ(TtSimApi &api, size_t chip, const std::vector<uint32_t> &tiles,
                                                   uint32_t slot, const Dsv41PfStrip &strip, uint32_t position,
                                                   uint32_t rows, uint32_t nonce) {
    constexpr uint32_t exps = TT_DSV41_ATTN_CHUNKS, datums = TT_DSV41_WINDOW_ENTRY_BYTES - exps,
                       face = TT_DSV41_PF_FACE_ENTRIES;
    std::vector<uint32_t> differ;
    std::vector<uint8_t> got(TT_DSV41_PF_FACE_SLOT_BYTES);
    for (uint32_t p = position; p < position + rows; ++p) {
        if (p == position || p % face == 0u) {
            read_tile_bytes(api, chip, tiles[dsv41_pf_face_tile(p / face)], dsv41_pf_face(slot), got.data(),
                            got.size());
        }
        const std::vector<uint8_t> &entry = strip.entries[p - strip.first];
        const uint32_t j = p % face;
        uint32_t flag = 0;
        std::memcpy(&flag, &got[TT_DSV41_PF_FACE_BYTES + j * 16u], sizeof(flag));
        if (flag != nonce || !std::equal(entry.begin(), entry.begin() + exps, got.begin() + j * exps) ||
            !std::equal(entry.begin() + exps, entry.end(), got.begin() + TT_DSV41_PF_FACE_EXPS_BYTES + j * datums)) {
            differ.push_back(p);
        }
    }
    return differ;
}

// One bit of a BFP block's exponents at `exps`: the largest of them that it raises, by 4.
static void dsv41_pf_raise_exponent(uint8_t *exps) {
    const auto raised = [](uint8_t a, uint8_t b) { return (a & 4u ? 0u : a) < (b & 4u ? 0u : b); };
    *std::max_element(exps, exps + TT_DSV41_ATTN_CHUNKS, raised) |= 4u;
}

// A row of the leaf as the device and the proxy take it: `rope` the RoPE table of its layer's kind.
struct Dsv41PfRow {
    uint32_t position, q, scale_bits;
    std::vector<uint32_t> selected;
    uint32_t rope;
};

// A scale at which a row's scores spread by about a factor of two over its keys (the landed q and keys are not
// normalized as a step's are), turning with the row: every key of a row weighs in its output.
static uint32_t dsv41_pf_row_scale(uint32_t row) {
    return std::bit_cast<uint32_t>(0x1p-11f * (1.0f + float(row % 8u) / 16.0f));
}

static Dsv41PfRow dsv41_pf_row(uint32_t position, uint32_t row, uint32_t run, uint32_t entries,
                               const Dsv41PfMade &made) {
    return {position + row, row % TT_DSV41_PF_QS, dsv41_pf_row_scale(row),
            dsv41_pf_selected(row, run, entries, made, position + row), dsv41_rope_yarn};
}

// The tiles of a unit's `keys` selections.
constexpr uint32_t dsv41_pf_key_tiles(uint32_t keys) {
    return (keys + TT_MVMUL_TILE_DIM - 1u) / TT_MVMUL_TILE_DIM;
}

// Unit `unit`'s selections of a row in its sections' staging order, as the conversion reads them: from DRAM a
// section's keys in decode's slots (dsv41_gather_slots), from the cache in their own order; its last tile's slots
// past them zero.
static std::vector<uint8_t> dsv41_pf_staged_entries(const Dsv41PfRow &r, uint32_t unit, bool cache,
                                                    const Dsv41PfMade &made) {
    const uint32_t first = dsv41_unit_first(unit), keys = dsv41_unit_keys(uint32_t(r.selected.size()), unit);
    std::vector<uint8_t> entries(dsv41_pf_key_tiles(keys) * TT_MVMUL_TILE_DIM * TT_DSV41_KV_ENTRY_BYTES);
    for (uint32_t s = 0; s < keys; s += TT_DSV41_GATHER_KEYS) {
        const uint32_t n = std::min(keys - s, TT_DSV41_GATHER_KEYS);
        const std::vector<uint32_t> positions(r.selected.begin() + first + s, r.selected.begin() + first + s + n);
        std::vector<uint32_t> slots(n);
        std::iota(slots.begin(), slots.end(), 0u);
        if (!cache) {
            slots = dsv41_gather_slots(positions);
        }
        for (uint32_t i = 0; i < n; ++i) {
            const auto bytes = dsv41_pf_entry(made, positions[i]);
            std::memcpy(entries.data() + (s + slots[i]) * TT_DSV41_KV_ENTRY_BYTES, bytes.data(), bytes.size());
        }
    }
    return entries;
}

// A row's units' partials as the proxies make them from the leaf's inputs: the window's, then each selected unit's
// that takes a selection of the row (dsv41_pf_has_partial), its last tile's slots past its selections masked.
static std::vector<Dsv41AttnPartial> dsv41_pf_row_partials(const Dsv41PfRow &r, const std::vector<Dsv41AttnRows> &qs,
                                                           const Dsv41PfStrip &strip, bool cache,
                                                           const Dsv41PfMade &made) {
    std::vector<Dsv41AttnPartial> partials;
    for (uint32_t unit = 0; unit < TT_DSV41_ROW_UNITS; ++unit) {
        std::vector<Dsv41AttnSection> sections;
        std::vector<std::array<uint32_t, 2>> runs;
        if (unit == 0u) {
            sections = dsv41_pf_window_sections(strip, r.position);
            runs = dsv41_window_runs(r.position, r.position + 1u, 0u);
        } else {
            const uint32_t keys = dsv41_unit_keys(uint32_t(r.selected.size()), unit), tiles = dsv41_pf_key_tiles(keys);
            sections = dsv41_kv_sections(dsv41_pf_staged_entries(r, unit, cache, made), tiles);
            runs.assign(tiles, {0u, 0u});
            if (keys % TT_MVMUL_TILE_DIM) {
                runs.back() = {keys % TT_MVMUL_TILE_DIM, TT_MVMUL_TILE_DIM};
            }
        }
        if (!dsv41_pf_has_partial(uint32_t(r.selected.size()), unit)) {
            continue;
        }
        partials.push_back(dsv41_attn_unit_proxy(qs[r.q], sections, runs, r.scale_bits));
    }
    return partials;
}

// A row's attention from its units' partials: each head group's merge, the groups' outputs in turn (a member's two
// are dsv41_pf_task_out_bytes of it).
static std::vector<uint8_t> dsv41_pf_row_merged(const Dsv41PfRow &r, const std::vector<Dsv41AttnPartial> &partials,
                                                const std::vector<uint32_t> &sinks) {
    const std::vector<float> rope = dsv41_merge_rope(r.rope, r.position);
    std::vector<uint8_t> out;
    for (uint32_t g = 0; g < TT_DSV41_HEADS / TT_DSV41_GROUP_HEADS; ++g) {
        std::vector<Dsv41MergePartial> group;
        for (const Dsv41AttnPartial &p : partials) {
            group.push_back(dsv41_merge_partial(p.output, g));
        }
        const std::vector<uint32_t> group_sinks(sinks.begin() + g * TT_DSV41_MERGE_STATS_BYTES / 4u,
                                                sinks.begin() + (g + 1u) * TT_DSV41_MERGE_STATS_BYTES / 4u);
        const std::vector<uint8_t> piece = dsv41_merge_proxy(group, group_sinks, rope.data(), r.scale_bits);
        out.insert(out.end(), piece.begin(), piece.end());
    }
    return out;
}

// A stream's ring in decode's lay (its window in DRAM: a 9-tile section of the unit's keys) from the staging's lay:
// the hand-off's re-lay.
static std::vector<uint8_t> dsv41_pf_ring_relaid(const std::vector<uint8_t> &ring) {
    std::vector<uint8_t> window(TT_DSV41_WINDOW_BYTES);
    for (uint32_t slot = 0; slot < TT_DSV41_WINDOW_SLOTS; ++slot) {
        const TtDsv41PfStaged at = dsv41_pf_ring_entry(slot);
        for (uint32_t c = 0; c < TT_DSV41_ATTN_CHUNKS; ++c) {
            window[dsv41_window_exp_at(c, slot)] = ring[at.exps + c];
            std::memcpy(&window[dsv41_window_datums_at(c, slot)], &ring[at.datums + c * 16u], 16u);
        }
    }
    return window;
}

// The window unit's partial of a row by decode's rule, the run taken as users of TT_DSV41_MIN_USER_ROWS rows
// appended a user at a time: the window as it lies before the row's user (decode's lay), then the append tile with
// the user's rows up to this one.
static Dsv41AttnPartial dsv41_pf_users_unit(const Dsv41PfRow &r, uint32_t row, const Dsv41AttnRows &q,
                                            const Dsv41PfStrip &strip) {
    const uint32_t user_row = row % TT_DSV41_MIN_USER_ROWS, context = r.position - user_row;
    std::vector<const std::vector<uint8_t> *> entries;
    for (uint32_t j = 0; j <= user_row; ++j) {
        entries.push_back(&strip.entries[context + j - strip.first]);
    }
    std::vector<Dsv41AttnSection> sections;
    sections.push_back(
        dsv41_attn_section(dsv41_pf_ring_relaid(dsv41_pf_ring_below(strip, context)), TT_DSV41_WINDOW_TILES));
    sections.push_back(dsv41_attn_section(dsv41_append_tile(entries), TT_DSV41_APPEND_TILES));
    std::vector<std::array<uint32_t, 2>> runs = dsv41_window_runs(r.position, context, 0u);
    runs.push_back(dsv41_append_run(user_row));
    return dsv41_attn_unit_proxy(q, sections, runs, r.scale_bits);
}

// The stream's ring after a run of `rows` rows from `position` by decode's rule, in decode's lay: the window below
// the run with each user's rows' entries written to their slots (dsv41_user_slot), a user at a time.
static std::vector<uint8_t> dsv41_pf_users_ring(const Dsv41PfStrip &strip, uint32_t position, uint32_t rows) {
    std::vector<uint8_t> window = dsv41_pf_ring_relaid(dsv41_pf_ring_below(strip, position));
    for (uint32_t row = 0; row < rows; ++row) {
        const uint32_t user_row = row % TT_DSV41_MIN_USER_ROWS;
        const uint32_t slot = dsv41_user_slot(position + row - user_row, 0u, user_row);
        const std::vector<uint8_t> &entry = strip.entries[position + row - strip.first];
        for (uint32_t c = 0; c < TT_DSV41_ATTN_CHUNKS; ++c) {
            window[dsv41_window_exp_at(c, slot)] = entry[c];
            std::memcpy(&window[dsv41_window_datums_at(c, slot)], &entry[TT_DSV41_ATTN_CHUNKS + c * 16u], 16u);
        }
    }
    return window;
}

// How two merged outputs of a row differ (each a head group's BFP8 block in turn: its rows' exponents, then their
// datums): the datums that differ, the largest such difference in its row's step, and the BFP8 rows whose exponents
// differ (their datums are not compared).
struct Dsv41PfDiff {
    uint32_t datums = 0, largest = 0, exponents = 0;
};
static Dsv41PfDiff dsv41_pf_diff(const std::vector<uint8_t> &a, const std::vector<uint8_t> &b) {
    constexpr uint32_t rows = TT_DSV41_MERGE_ROWS;
    const auto value = [](uint8_t d) { return d & 0x80u ? -int32_t(d & 0x7Fu) : int32_t(d & 0x7Fu); };
    Dsv41PfDiff diff;
    for (size_t block = 0; block < a.size(); block += TT_DSV41_MERGE_OUT_BYTES) {
        for (uint32_t row = 0; row < rows; ++row) {
            if (a[block + row] != b[block + row]) {
                ++diff.exponents;
                continue;
            }
            for (uint32_t i = 0; i < 16u; ++i) {
                const size_t at = block + rows + row * 16u + i;
                const uint32_t d = uint32_t(std::abs(value(a[at]) - value(b[at])));
                diff.datums += d ? 1u : 0u;
                diff.largest = std::max(diff.largest, d);
            }
        }
    }
    return diff;
}

// A walk's steps on a tile of its home chip, its dealer, a member or a hub (TtDsv41Loop): the tile's own line, which
// its job counts its runs by and leaves its steps done in. The host releases no step there: the line's go is its
// tile's load's (load_ep32_program_on), a standing launch's make's on a tile that waits for one, and is not written.
static void dsv41_pf_lay_steps(TtSimApi &api, size_t chip, uint32_t coord, uint32_t steps) {
    constexpr uint32_t done = 0u;
    write_tile_bytes(api, chip, coord, TT_DSV41_LOOP_ADDR + offsetof(TtDsv41Loop, steps), &steps, sizeof(steps));
    write_tile_bytes(api, chip, coord, TT_DSV41_LOOP_ADDR + offsetof(TtDsv41Loop, done), &done, sizeof(done));
}

// A member's task of a row as unit `unit`: the window member's holds the row's kv of the strip.
static TtDsv41PfTask dsv41_pf_task_of(uint32_t row, const Dsv41PfRow &r, uint32_t unit, const Dsv41PfStrip &strip) {
    TtDsv41PfTask task{};
    task.row = row;
    task.q = r.q;
    task.scale_bits = r.scale_bits;
    task.position = r.position;
    task.selected = uint32_t(r.selected.size());
    const std::vector<float> rope = dsv41_merge_rope_rows(dsv41_merge_rope(r.rope, r.position));
    std::memcpy(task.rope, rope.data(), sizeof(task.rope));
    if (unit == 0u) {
        std::memcpy(task.kv, strip.kv[r.position - strip.first].data(), sizeof(task.kv));
        return task;
    }
    const uint32_t first = dsv41_unit_first(unit), keys = dsv41_unit_keys(task.selected, unit);
    std::copy_n(r.selected.begin() + first, keys, task.positions);
    return task;
}

// The links a read's response from the tile `from` to the tile `to` crosses on NoC 0 and on NoC 1: it comes back
// east then south on NoC 0 and the other way round on NoC 1, around the torus.
static std::array<uint32_t, 2> dsv41_pf_back(const TensixWorker &to, const TensixWorker &from) {
    return {(to.x + bh_noc_columns - from.x) % bh_noc_columns + (to.y + bh_noc_rows - from.y) % bh_noc_rows,
            (from.x + bh_noc_columns - to.x) % bh_noc_columns + (from.y + bh_noc_rows - to.y) % bh_noc_rows};
}

// Whether that response crosses fewer links on NoC 1 than on NoC 0; `tie` where they cross as many.
static bool dsv41_pf_back_on_noc1(const TensixWorker &to, const TensixWorker &from, bool tie) {
    const std::array<uint32_t, 2> back = dsv41_pf_back(to, from);
    return back[1] < back[0] || (back[1] == back[0] && tie);
}

// The eighths of a member's cache tiles it gathers from on NoC 1, by the chip's teams streaming beside the rows.
// With all eight a launch falls into a slow state of the whole chip. NoC 0, the
// tasks' and the DRAM's, takes two for nothing (four for 2.5% of the rows) beside up to 10 teams' strips; beside 11 or
// 12 (400 and 436 GB/s of the DRAM's 512) it takes one, and with two the stream falls behind and a row is 1.2 to 2.4
// us.
static uint32_t dsv41_pf_noc1_eighths(uint32_t teams) {
    return teams > 10u ? 7u : 6u;
}

// Whether member `m` (of the members at `at`, the cache tiles) gathers from each cache tile on NoC 1: from `eighths`
// eighths of them, the others the tiles whose way back gains the most links on NoC 0 (ties in turn over the members,
// so that no tile serves every member on one NoC).
static std::vector<bool> dsv41_pf_gathers_on_noc1(const std::vector<TensixWorker> &at, size_t m, uint32_t eighths) {
    std::vector<size_t> tiles(at.size());
    std::iota(tiles.begin(), tiles.end(), size_t(0));
    const auto key = [&](size_t i) {
        const std::array<uint32_t, 2> back = dsv41_pf_back(at[m], at[i]);
        return std::pair<int32_t, size_t>(int32_t(back[0]) - int32_t(back[1]), (i + m) % 4u);
    };
    std::stable_sort(tiles.begin(), tiles.end(), [&](size_t a, size_t b) { return key(a) < key(b); });
    std::vector<bool> on_noc1(at.size(), true);
    for (size_t i = 0; i < at.size() * (8u - eighths) / 8u; ++i) {
        on_noc1[tiles[i]] = false;
    }
    return on_noc1;
}

// The NoC each of a row's partials is pulled on by the member at `to` (TtDsv41PfRunJob pull_nocs), the row's members
// at `from` in unit order, by the leaf's `pulls`: 3 is each on the NoC of the shorter way back.
static uint32_t dsv41_pf_pull_nocs(uint32_t pulls, const TensixWorker &to, const TensixWorker *from) {
    constexpr uint32_t in_turn = 0b1010u, all = (1u << TT_DSV41_ROW_UNITS) - 1u;
    if (pulls < 3u) {
        return pulls == 0u ? 0u : pulls == 1u ? all : in_turn;
    }
    uint32_t nocs = 0;
    for (uint32_t u = 0; u < TT_DSV41_ROW_UNITS; ++u) {
        nocs |= (dsv41_pf_back_on_noc1(to, from[u], in_turn >> u & 1u) ? 1u : 0u) << u;
    }
    return nocs;
}

// A unit's strips of the MoE member `m` would stream (its team's expert's, by its orders and its rows' endpoints, as
// the MoE bench lays its bases), each due at its place in the unit's bytes of a unit every `cycles`.
static std::vector<TtDsv41PfStrip> dsv41_pf_strips(const Dsv41Member &m, double cycles) {
    const std::vector<Dsv41Share> shares = dsv41_team_shares(dsv41_pf_team);
    const Dsv41MemberRows &rows = dsv41_rows_of(dsv41_pf_team, m.member);
    const std::array<TtDsv41Order, 2> orders = dsv41_member_orders(shares, m.member);
    std::vector<TtDsv41PfStrip> strips;
    uint64_t bytes = 0;
    for (uint32_t down = 0; down < 2u; ++down) {
        const uint32_t count = dsv41_share_strips(shares[m.member], down);
        for (uint32_t i = 0; i < count; ++i) {
            const uint32_t g = dsv41_strip_order(orders[down], count, i);
            const uint32_t channel = (g + dsv41_expert_lane(m.expert)) % TT_BH_DRAM_CHANNELS;
            strips.push_back({tt_bh_dram_coord(channel, rows.place[dsv41_strip_run(orders[down], count, i)].endpoint),
                              uint32_t(dsv41_dram_expert_addr(m.expert, 0u) + dsv41_lane_offset(down, g)),
                              down ? TT_DSV41_DOWN_STRIP_BYTES : TT_DSV41_GATE_UP_STRIP_BYTES, 0u});
            bytes += strips.back().bytes;
        }
    }
    uint64_t before = 0;
    for (TtDsv41PfStrip &strip : strips) {
        strip.due = uint32_t(cycles * double(before) / double(bytes));
        before += strip.bytes;
    }
    return strips;
}

// The dealer's record of each quad (the chip's members four at a time, by unit): its members, and the rows dealt at
// which it is dealt a hold: one for each of its members' teams among the first `leave`, team t's at share t + 1 of
// leave + 1 of the run's `rows`.
static std::vector<TtDsv41PfDealQuad> dsv41_pf_deal_quads(const std::vector<Dsv41Member> &members, uint32_t rows,
                                                          uint32_t leave) {
    std::vector<TtDsv41PfDealQuad> quads(members.size() / TT_DSV41_ROW_UNITS);
    for (size_t q = 0; q < quads.size(); ++q) {
        std::set<uint32_t> at;
        for (uint32_t u = 0; u < TT_DSV41_ROW_UNITS; ++u) {
            const Dsv41Member &m = members[q * TT_DSV41_ROW_UNITS + u];
            quads[q].members[u] = m.coord;
            if (m.expert < leave) {
                at.insert(uint32_t(uint64_t(rows) * (m.expert + 1u) / (leave + 1u)));
            }
        }
        quads[q].holds = uint32_t(at.size());
        std::copy(at.begin(), at.end(), quads[q].hold_at);
    }
    return quads;
}

// Where a launch that did not finish stands, from the queue's lines: each quad whose members are not all dealt
// their end, with the asks it sent and the dealer holds, and each member's newest deal and count of rows done; then
// each compressor's jobs as the dealer has them counted.
static std::string dsv41_pf_hang_report(TtSimApi &api, size_t chip, const std::vector<Dsv41Member> &members,
                                        uint32_t dealer, const std::vector<uint32_t> &compressors) {
    const auto word = [&](uint32_t coord, uint32_t addr) {
        uint32_t value = 0;
        read_tile_bytes(api, chip, coord, addr, &value, sizeof(value));
        return value;
    };
    std::string report;
    for (size_t q = 0; q < members.size() / TT_DSV41_ROW_UNITS; ++q) {
        std::string line = "  quad " + std::to_string(q) + ": asked " +
                           std::to_string(word(members[q * TT_DSV41_ROW_UNITS].coord, TT_DSV41_PF_ASK_OUT_ADDR)) +
                           ", the dealer holds " + std::to_string(word(dealer, dsv41_pf_deal_ask(uint32_t(q))));
        bool ended = true;
        for (uint32_t u = 0; u < TT_DSV41_ROW_UNITS; ++u) {
            const uint32_t coord = members[q * TT_DSV41_ROW_UNITS + u].coord;
            uint32_t newest = 0;
            for (uint32_t n = 0; n < TT_DSV41_PF_DEAL_LINES; ++n) {
                const uint32_t deal = word(coord, dsv41_pf_deal(n));
                newest = deal >> 16 > newest >> 16 ? deal : newest;
            }
            ended = ended && (newest & 0xFFFFu) == TT_DSV41_PF_DEAL_END;
            line += "; " + worker_name(chip, coord) + " deal " + std::to_string(newest >> 16) + " of " +
                    std::to_string(newest & 0xFFFFu) + ", rows done " +
                    std::to_string(word(coord, TT_DSV41_PF_DONE_OUT_ADDR));
        }
        report += ended ? "" : line + "\n";
    }
    for (size_t c = 0; c < compressors.size(); ++c) {
        report += "  compressor " + worker_name(chip, compressors[c]) + ": " +
                  std::to_string(word(dealer, dsv41_pf_deal_made(uint32_t(c)))) + " jobs counted\n";
    }
    return report;
}

static double dsv41_pf_median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2u];
}

// A run's rows over a stream as the device and the proxy take them: each row, its merges as the proxies make them,
// its tasks by unit, and its gathers' reads.
struct Dsv41PfPass {
    std::vector<Dsv41PfRow> rows;
    std::vector<std::vector<uint8_t>> expected;
    std::vector<std::array<TtDsv41PfTask, TT_DSV41_ROW_UNITS>> tasks;
    uint64_t reads = 0;
    // The cached gathers' reads by the cache tile that serves them.
    std::vector<uint32_t> served;
    // How each row's merges by decode's rule (dsv41_pf_users_unit) differ from the strip's.
    std::vector<Dsv41PfDiff> by_users;
};

std::optional<Dsv41PfTimed> dsv41_prefill_bench(TtSimApi &api, size_t chip, const Dsv41PfLeaf &leaf) {
    constexpr uint32_t units = TT_DSV41_ROW_UNITS, timed = 3u;
    constexpr uint64_t debug_dram = dsv41_dram_region_base[dsv41_dram_region_unit_debug],
                       debug_end = dsv41_dram_region_base[dsv41_dram_region_unit_debug + 1u];
    const std::vector<TensixWorker> workers = chip_workers(api, chip);
    const std::vector<Dsv41Member> members = plan_dsv41_moe(workers, dsv41_pf_team).members;
    const uint32_t quads = uint32_t(members.size()) / units;
    const uint64_t tasks_end = dsv41_dram_region(dsv41_dram_region_rows).end;
    if (leaf.rows == 0u || leaf.rows > TT_DSV41_PF_MAX_ROWS ||
        debug_dram + uint64_t(leaf.rows) * dsv41_pf_row_out_bytes > debug_end ||
        uint64_t(dsv41_pf_task_dram(leaf.rows - 1u, units)) > tasks_end) {
        throw std::runtime_error("prefill leaf: " + std::to_string(leaf.rows) +
                                 " rows are none, or past the dealer's, the debug region's or the rows' region's");
    }
    if (members.size() % units || quads > TT_DSV41_PF_MAX_QUADS || leaf.leave > TT_DSV41_CHIP_EXPERTS ||
        (leaf.leave != 0u) != (leaf.hold_us > 0.0)) {
        throw std::runtime_error("prefill leaf: the chip's members are not at most " +
                                 std::to_string(TT_DSV41_PF_MAX_QUADS) +
                                 " quads, or teams leave without a hold's time");
    }
    const std::vector<uint32_t> spares = dsv41_pf_spares(workers, members);
    if (spares.empty()) {
        throw std::runtime_error("prefill leaf: chip " + std::to_string(chip) + " has no worker past its members");
    }
    const uint32_t dealer = spares.front();
    // The run's compressors: the chip's next workers that are no member.
    const std::vector<uint32_t> compressors(
        spares.begin() + 1, spares.begin() + 1 + std::min<size_t>(spares.size() - 1u, leaf.compressors));
    const uint32_t jobs = leaf.compress ? dsv41_pf_jobs(leaf.position, leaf.rows) : 0u;
    dsv41_pf_require_dealer_tile({false, jobs, false});
    // The jobs' blocks in DRAM: past the run's tasks.
    const uint32_t block_dram = dsv41_pf_task_dram(leaf.rows + TT_BH_DRAM_CHANNELS - 1u, 0u);
    const bool compress_ok = dsv41_pf_compressors_ok(leaf.compressors) && compressors.size() == leaf.compressors &&
                             leaf.cache && leaf.fill == 0u && jobs <= TT_DSV41_PF_MAX_JOBS &&
                             dsv41_pf_block_dram(block_dram, jobs + TT_BH_DRAM_CHANNELS - 1u) <= tasks_end;
    if (leaf.compress > 2u || (leaf.compress != 0u) != (leaf.compressors != 0u) || (leaf.compress && !compress_ok) ||
        (!leaf.compress && (leaf.lead_us > 0.0 || leaf.stall_us > 0.0))) {
        throw std::runtime_error(
            "prefill leaf: a compressing run is of ratio 1 or 2 on 1, 2, 4 or 8 compressors (workers that are no "
            "member; a state slot's positions one compressor's), the cache in L1 (--entries l1c), no fill, at most " +
            std::to_string(TT_DSV41_PF_MAX_JOBS) +
            " jobs with their blocks in the rows' region; a lead and a stall are a compressing run's");
    }
    if (leaf.datums_noc != 0u) {
        throw std::runtime_error("prefill leaf: the datums' NoC is 0: DRAM is asked on NoC 0 only (--datums-noc 0)");
    }
    if (leaf.pulls > 3u || leaf.control > 8u || leaf.control == 2u || leaf.teams > TT_DSV41_CHIP_EXPERTS ||
        (leaf.teams != 0u) != (leaf.stream_us > 0.0)) {
        throw std::runtime_error("prefill leaf: the pulls are 0 to 3, a control 1 or 3 to 8, "
                                 "and a stream is 1 to " +
                                 std::to_string(TT_DSV41_CHIP_EXPERTS) + " teams with a unit's period");
    }
    if ((leaf.control == 8u) != (leaf.stall_us > 0.0 && leaf.control != 0u) ||
        (leaf.control >= 6u && (!leaf.compress || leaf.rows < 128u)) ||
        (leaf.control == 7u && (leaf.compress != 2u || leaf.position % 2u == 0u))) {
        throw std::runtime_error("prefill leaf: controls 6 to 8 are a compressing run's of 128 rows or more, 7 at "
                                 "ratio 2 from an odd position, 8 with a stall and a stall's only control");
    }
    if (leaf.selections > 2u || (leaf.selections && !leaf.compress)) {
        throw std::runtime_error("prefill leaf: the scan's selections (1 as landed, 2 sorted) are a compressing run's");
    }
    if (leaf.pieces == 0u || leaf.pieces > TT_DSV41_PF_ROW_KEYS) {
        throw std::runtime_error("prefill leaf: " + std::to_string(leaf.pieces) + " entries does not divide a row's " +
                                 std::to_string(TT_DSV41_PF_ROW_KEYS) + " selections");
    }
    // The filled cache's place in the lay: after the resident one's chunks.
    constexpr uint32_t fill_first =
        (dsv41_pf_entries + TT_DSV41_PF_CHUNK_ENTRIES - 1u) / TT_DSV41_PF_CHUNK_ENTRIES * TT_DSV41_PF_CHUNK_ENTRIES;
    const uint32_t lay_first = leaf.lay_tile * TT_DSV41_PF_CHUNK_ENTRIES;
    if (leaf.lay_tile >= TT_DSV41_PF_CACHE_TILES || (leaf.lay_tile && (!leaf.cache || leaf.fill))) {
        throw std::runtime_error("prefill leaf: the lay starts on one of the " +
                                 std::to_string(TT_DSV41_PF_CACHE_TILES) +
                                 " cache tiles, and on another than 0 only with the cache in L1 and no fill");
    }
    if (leaf.noc1_eighths && (!leaf.cache || *leaf.noc1_eighths > 8u)) {
        throw std::runtime_error("prefill leaf: the gathers on NoC 1 are 0 to 8 eighths of a member's cache tiles, "
                                 "with the cache in L1");
    }
    const uint32_t noc1_eighths = leaf.noc1_eighths.value_or(dsv41_pf_noc1_eighths(leaf.teams));
    if (leaf.fill && (!leaf.cache || leaf.fill < TT_DSV41_PF_ROW_KEYS ||
                      fill_first + uint64_t(leaf.fill) > TT_DSV41_PF_CACHE_ENTRIES)) {
        throw std::runtime_error("prefill leaf: a fill of " + std::to_string(leaf.fill) +
                                 " entries is of no cache in L1, under a row's selections or past the " +
                                 std::to_string(TT_DSV41_PF_CACHE_ENTRIES - fill_first) + " the lay has left");
    }
    if ((leaf.control == 3u) != (leaf.control != 0u && leaf.fill != 0u)) {
        throw std::runtime_error("prefill leaf: control 3 is the fill's, and a fill's only control");
    }
    constexpr uint32_t face = TT_DSV41_PF_FACE_ENTRIES;
    if (leaf.position > TT_DSV41_ROPE_POSITIONS - leaf.rows ||
        (leaf.position + leaf.rows - 1u) / face - leaf.position / face >= TT_DSV41_PF_CACHE_TILES) {
        throw std::runtime_error("prefill leaf: a run of " + std::to_string(leaf.rows) + " rows from position " +
                                 std::to_string(leaf.position) + " passes the model's positions or a face a tile");
    }
    // The controls' row, and control 5's ring entry: the newest that row `ring_row` no longer sees.
    const uint32_t control_row = leaf.rows / 2u, ring_row = std::min(control_row, TT_DSV41_WINDOW / 2u);
    if (leaf.control == 5u && (ring_row == 0u || leaf.position + ring_row < TT_DSV41_WINDOW)) {
        throw std::runtime_error("prefill leaf: control 5 needs a ring entry below the run that its first rows see");
    }
    const double mhz = tile_clock_mhz(api, chip, members.front().coord);
    for (const Dsv41Member &m : members) {
        hold_ep32_worker(api, chip, m.coord);
    }
    hold_ep32_worker(api, chip, dealer);
    dsv41_clear_resident(api, chip);
    for (uint32_t coord : compressors) {
        hold_ep32_worker(api, chip, coord);
    }
    const Dsv41PfMade made =
        leaf.compress ? dsv41_pf_made(leaf.position, leaf.rows, leaf.compress, leaf.walk) : Dsv41PfMade{};
    // Whether the stream below the run is a walk's earlier runs', as the device left it.
    const bool carried = leaf.walk != nullptr && !leaf.walk->ring.empty();
    if (leaf.walk != nullptr &&
        (leaf.selections != 1u || leaf.control || leaf.fill || made.first != leaf.walk->entries.size())) {
        throw std::runtime_error("prefill leaf: a walked run takes the scan's selections as they landed, no control "
                                 "and no fill, from the stream's last entry");
    }
    if (uint64_t(lay_first) + made.end() > TT_DSV41_PF_CACHE_ENTRIES) {
        throw std::runtime_error("prefill leaf: the run's entries end at " + std::to_string(made.end()) +
                                 " from place " + std::to_string(lay_first) + ", past the cache's lay");
    }
    if (leaf.compress && !dsv41_pf_made_by_users(made, leaf.position, leaf.rows)) {
        throw std::runtime_error("prefill leaf: the run's entries, keys or state ring are not decode's of the run's "
                                 "users a step at a time");
    }
    // The stream's entries before the run: a 95K context's at ratio 2, or with the scan's selections the run's own.
    const uint32_t stream_entries = leaf.selections ? made.first : dsv41_pf_entries;
    // A walked stream's main KV is the compressors' of the walk's runs: none of it is written here.
    const std::vector<uint32_t> pages =
        dsv41_pf_write_kv(api, chip, leaf.walk != nullptr ? 0u : std::max(stream_entries, leaf.fill),
                          std::max({stream_entries, leaf.fill, made.end()}));
    const std::vector<std::vector<TtDsv41PfFill>> fills = dsv41_pf_fills(pages, leaf.fill, fill_first);
    uint64_t fill_bytes = 0;
    for (const std::vector<TtDsv41PfFill> &reads : fills) {
        if (reads.size() > TT_DSV41_PF_MAX_FILLS) {
            throw std::runtime_error("prefill leaf: a member's fill of " + std::to_string(reads.size()) + " reads");
        }
        for (const TtDsv41PfFill &read : reads) {
            fill_bytes += read.bytes;
        }
    }
    // The gathers' table: the stream's pages, or the cache tiles (every member), which are the faces' tiles.
    std::vector<uint32_t> table = pages, cache;
    for (const Dsv41Member &m : members) {
        cache.push_back(m.coord);
    }
    if (leaf.cache) {
        dsv41_pf_write_cache(api, chip, cache, lay_first, stream_entries,
                             [&](uint32_t e) { return dsv41_pf_entry(made, e); });
        table = cache;
    }
    constexpr uint32_t face_slot = 0u;
    const Dsv41PfStrip strip = dsv41_pf_strip(leaf.position, leaf.rows);
    std::vector<uint8_t> ring = dsv41_pf_ring_below(strip, leaf.position);
    std::mt19937 random(9101u);
    std::vector<std::vector<uint8_t>> qs;
    std::vector<Dsv41AttnRows> q_rows;
    for (uint32_t i = 0; i < TT_DSV41_PF_QS; ++i) {
        qs.push_back(dsv41_random_attn_q(random));
        q_rows.push_back(dsv41_attn_q_rows(qs.back()));
    }
    const std::vector<uint32_t> sinks = dsv41_sinks(2u);
    // The scan's selections of row r (leaf.selections): its tasks' positions in DRAM, checked to be distinct entries
    // that it sees; every entry it sees where the scan has none for it.
    const auto scan_selected = [&](uint32_t r) {
        const uint32_t visible = made.seen(leaf.position + r);
        std::vector<uint32_t> selected(dsv41_pf_selects_all(visible) ? visible : TT_DSV41_PF_ROW_KEYS);
        std::iota(selected.begin(), selected.end(), 0u);
        if (dsv41_pf_selects_all(visible)) {
            return selected;
        }
        for (uint32_t u = 1u; u < units; ++u) {
            read_tile_bytes(api, chip, dram_endpoint(dsv41_pf_task_channel(r), 0u).coord,
                            dsv41_pf_task_dram(r, u) + offsetof(TtDsv41PfTask, positions),
                            selected.data() + dsv41_unit_first(u), dsv41_unit_keys(TT_DSV41_PF_ROW_KEYS, u) * 4u);
        }
        std::vector<uint32_t> sorted = selected;
        std::sort(sorted.begin(), sorted.end());
        if (std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end() || sorted.back() >= visible) {
            throw std::runtime_error("prefill leaf: row " + std::to_string(r) + "'s tasks hold no selection of the " +
                                     std::to_string(visible) + " entries it sees (the scan leaf runs first)");
        }
        return leaf.selections == 2u ? sorted : selected;
    };
    // Whether row r's selections stay in its tasks as the scan wrote them.
    const auto scan_kept = [&](uint32_t r) {
        return leaf.selections == 1u && !dsv41_pf_selects_all(made.seen(leaf.position + r));
    };
    std::vector<std::vector<uint32_t>> scan_rows;
    for (uint32_t r = 0; leaf.selections && r < leaf.rows; ++r) {
        scan_rows.push_back(scan_selected(r));
    }
    // The run's rows over a stream of `entries` entries.
    const auto pass_of = [&](uint32_t entries) {
        Dsv41PfPass pass{std::vector<Dsv41PfRow>(leaf.rows),
                         std::vector<std::vector<uint8_t>>(leaf.rows),
                         {},
                         0u,
                         std::vector<uint32_t>(TT_DSV41_PF_CACHE_TILES),
                         std::vector<Dsv41PfDiff>(leaf.rows)};
        host_parallel(leaf.rows, [&](size_t r) {
            Dsv41PfRow &row = pass.rows[r] = dsv41_pf_row(leaf.position, uint32_t(r), leaf.pieces, entries, made);
            if (leaf.selections) {
                row.selected = scan_rows[r];
            }
            std::vector<Dsv41AttnPartial> partials = dsv41_pf_row_partials(row, q_rows, strip, leaf.cache, made);
            pass.expected[r] = dsv41_pf_row_merged(row, partials, sinks);
            partials[0] = dsv41_pf_users_unit(row, uint32_t(r), q_rows[row.q], strip);
            pass.by_users[r] = dsv41_pf_diff(pass.expected[r], dsv41_pf_row_merged(row, partials, sinks));
        });
        pass.tasks.resize(leaf.rows);
        for (uint32_t r = 0; r < leaf.rows; ++r) {
            for (uint32_t u = 0; u < units; ++u) {
                pass.tasks[r][u] = dsv41_pf_task_of(r, pass.rows[r], u, strip);
                const uint32_t keys = dsv41_unit_keys(pass.tasks[r][u].selected, u);
                pass.reads += u == 0u ? 2u * TT_DSV41_WINDOW_TILES
                              : leaf.cache
                                  ? dsv41_pf_cached_reads(pass.tasks[r][u].positions, keys, lay_first, pass.served)
                                  : 2u * keys;
            }
        }
        return pass;
    };
    // The rows of the resident cache (the timed launches'), and those that read the filled one.
    Dsv41PfPass resident = pass_of(stream_entries);
    const Dsv41PfPass filled = leaf.fill ? pass_of(leaf.fill) : Dsv41PfPass{};
    const auto corrupted = [](uint32_t entry) {
        auto bytes = dsv41_gather_entry(0u, entry);
        dsv41_pf_raise_exponent(bytes.data());
        return bytes;
    };
    if (leaf.control == 1u) {
        const uint32_t entry = resident.rows[control_row].selected[dsv41_unit_first(1u)];
        if (entry >= made.first && entry < made.end()) {
            throw std::runtime_error("prefill leaf: control 1's entry is one the run makes");
        }
        const auto bytes = corrupted(entry);
        if (leaf.cache) {
            const uint32_t place = dsv41_pf_cache_place(lay_first, entry), tile = cache[dsv41_pf_cache_tile(place)];
            const TtDsv41PfCached at = dsv41_pf_cached(place);
            write_tile_bytes(api, chip, tile, at.exps, bytes.data(), TT_DSV41_ATTN_CHUNKS);
            write_tile_bytes(api, chip, tile, at.datums, bytes.data() + TT_DSV41_ATTN_CHUNKS,
                             TT_DSV41_PF_ENTRY_DATUM_BYTES);
        } else {
            dsv41_write_kv_entry(api, chip, pages[entry / TT_DSV41_KV_PAGE_ENTRIES], entry, bytes);
        }
    }
    if (leaf.control == 4u) {
        dsv41_pf_raise_exponent(resident.tasks[control_row][0].kv);
    }
    if (leaf.control == 5u) {
        dsv41_pf_raise_exponent(&ring[dsv41_pf_ring_entry(leaf.position + ring_row - TT_DSV41_WINDOW).exps]);
    }
    if (leaf.control == 3u) {
        const uint32_t entry = filled.rows[control_row].selected[dsv41_unit_first(1u)];
        dsv41_write_kv_entry(api, chip, pages[entry / TT_DSV41_KV_PAGE_ENTRIES], entry, corrupted(entry));
    }
    // The compressors' inputs as the device reads them, and what controls 6 and 7 change of them: the entry (of the
    // run's, in order) and the job whose keys hold its key.
    std::vector<std::vector<uint8_t>> blocks = made.blocks;
    std::vector<float> state_ring = made.ring;
    const uint32_t control_position = leaf.position + control_row,
                   control_job = control_position / TT_DSV41_PF_JOB_ROWS - leaf.position / TT_DSV41_PF_JOB_ROWS;
    uint32_t changed_entry = 0, changed_job = 0;
    if (leaf.control == 6u) {
        const uint32_t r = control_position - dsv41_pf_job_rows(leaf.position, leaf.rows, control_job).first;
        dsv41_pf_raise_exponent(&blocks[control_job][r * TT_DSV41_COMPRESS_ROW_BYTES]);
        changed_entry = control_position / leaf.compress - made.first;
        changed_job = control_job;
    }
    // A pooled dim takes its pair's first kv by its gates' difference, and not at all where that saturates: the
    // control changes the sign of each of the pending kv's dims.
    for (uint32_t i = 0; leaf.control == 7u && i < TT_DSV41_HEAD_DIM; ++i) {
        float &v = state_ring[dsv41_state_slot(leaf.position - 1u) * TT_DSV41_COMPRESS_STATE_BYTES / 4u + i];
        v = -v;
    }
    // A row's tasks to DRAM; of a row whose selections the scan wrote (scan_kept), all but those.
    const auto write_tasks = [&](const Dsv41PfPass &pass) {
        host_parallel(leaf.rows, [&](size_t r) {
            const uint32_t coord = dram_endpoint(dsv41_pf_task_channel(uint32_t(r)), 0u).coord;
            if (!scan_kept(uint32_t(r))) {
                write_tile_bytes(api, chip, coord, dsv41_pf_task_dram(uint32_t(r), 0u), pass.tasks[r].data(),
                                 sizeof(pass.tasks[r]));
                return;
            }
            for (uint32_t u = 0; u < units; ++u) {
                write_tile_bytes(api, chip, coord, dsv41_pf_task_dram(uint32_t(r), u), &pass.tasks[r][u],
                                 u ? offsetof(TtDsv41PfTask, positions) : sizeof(TtDsv41PfTask));
            }
        });
    };
    write_tasks(resident);
    // Each member's tile, for its reads' ways back.
    std::vector<TensixWorker> at;
    for (const Dsv41Member &m : members) {
        const auto worker =
            std::find_if(workers.begin(), workers.end(), [&](const TensixWorker &w) { return w.coord == m.coord; });
        if (worker == workers.end()) {
            throw std::runtime_error("prefill leaf: a member that is no worker of chip " + std::to_string(chip));
        }
        at.push_back(*worker);
    }
    for (size_t m = 0; m < members.size(); ++m) {
        const uint32_t coord = members[m].coord, unit = uint32_t(m % units);
        for (uint32_t i = 0; i < TT_DSV41_PF_QS; ++i) {
            write_tile_bytes(api, chip, coord, dsv41_pf_q(i), qs[i].data(), qs[i].size());
        }
        write_tile_bytes(api, chip, coord, TT_DSV41_PF_SINKS_ADDR,
                         sinks.data() + TT_DSV41_UNIT_MERGES * unit * TT_DSV41_MERGE_STATS_BYTES / 4u,
                         TT_DSV41_UNIT_MERGES * TT_DSV41_MERGE_STATS_BYTES);
        // The cache tiles as this member reads them: the faces', each on the NoC of the shorter way back to it, and
        // the gathers' table where it is the cache's.
        std::vector<uint32_t> faces = cache, gathers = table;
        const std::vector<bool> on_noc1 = dsv41_pf_gathers_on_noc1(at, m, noc1_eighths);
        for (size_t i = 0; i < faces.size(); ++i) {
            faces[i] |= dsv41_pf_back_on_noc1(at[m], at[i], i % 2u) ? TT_DSV41_PF_NOC1 : 0u;
            gathers[i] |= leaf.cache && on_noc1[i] ? TT_DSV41_PF_NOC1 : 0u;
        }
        write_tile_bytes(api, chip, coord, TT_DSV41_PF_TABLE_ADDR, gathers.data(), gathers.size() * 4u);
        write_tile_bytes(api, chip, coord, TT_DSV41_PF_FACE_TILES_ADDR, faces.data(), faces.size() * 4u);
        if (unit == 0u) {
            write_tile_bytes(api, chip, coord, TT_DSV41_KV_NORM_ADDR, strip.kv_norm.data(),
                             TT_DSV41_KV_NORM_LAYER_BYTES);
        }
        if (!fills[m].empty()) {
            write_tile_bytes(api, chip, coord, TT_DSV41_PF_FILLS_ADDR, fills[m].data(),
                             fills[m].size() * sizeof(TtDsv41PfFill));
        }
    }
    constexpr uint32_t state_dram = dsv41_compress_rings_dram_addr;
    dsv41_pf_write_compressors(api, chip, compressors, made, cache, pages);
    dsv41_pf_write_blocks(api, chip, block_dram, blocks);
    const uint32_t stall_job = leaf.stall_us > 0.0 ? jobs / 2u : jobs;
    const std::vector<TtDsv41PfDealQuad> deal_quads = dsv41_pf_deal_quads(members, leaf.rows, leaf.leave);
    write_tile_bytes(api, chip, dealer, TT_DSV41_PF_DEAL_QUADS_ADDR, deal_quads.data(),
                     deal_quads.size() * sizeof(TtDsv41PfDealQuad));
    const auto streams = [&](size_t m) { return m / dsv41_pf_team < leaf.teams; };
    // One launch of every member's job and the dealer's, the rows reading the cache at place `first` of the lay, with
    // or without the fill; returns its nonce, each member's stats and the reads each member's tile served on each NoC
    // from the jobs' load to their end (dsv41_pf_reads_served).
    struct Launch {
        uint32_t nonce;
        std::vector<std::array<uint32_t, TT_DSV41_PF_STATS>> stats;
        std::array<std::vector<uint32_t>, 2> served;
        std::vector<std::array<uint32_t, TT_DSV41_PFC_STATS>> compress;
        std::array<uint32_t, TT_DSV41_PF_DEAL_STATS> deal;
    };
    // What a compressing launch finds: the state ring before the run, no count of a job done, no key, and zero where
    // the run's entries go in the cache (and, for a check launch, in the stream's main KV), so that an entry read
    // before it is made is not the proxy's.
    const auto unmade = [&](bool check, uint32_t first) {
        dsv41_pf_write_unmade(api, chip, dealer, state_ring, jobs);
        const std::vector<uint8_t> none(TT_DSV41_PF_ENTRY_DATUM_BYTES);
        for (uint32_t e = made.first; e < made.end(); ++e) {
            const uint32_t place = dsv41_pf_cache_place(first, e), tile = cache[dsv41_pf_cache_tile(place)];
            const TtDsv41PfCached cached = dsv41_pf_cached(place);
            write_tile_bytes(api, chip, tile, cached.exps, none.data(), TT_DSV41_ATTN_CHUNKS);
            write_tile_bytes(api, chip, tile, cached.datums, none.data(), TT_DSV41_PF_ENTRY_DATUM_BYTES);
            if (check) {
                dsv41_write_kv_entry(api, chip, pages[e / TT_DSV41_KV_PAGE_ENTRIES], e, {});
            }
        }
    };
    const auto launch = [&](bool check, uint32_t first, bool fill) {
        const uint32_t nonce = ep32_nonce();
        std::vector<uint32_t> coords;
        // The stream's ring below the run, as each launch finds it (the launch before wrote its own back): a walked
        // run's check launch takes the one the walk's run before left.
        if (!(carried && check)) {
            dsv41_pf_ring_pieces([&](uint32_t coord, uint32_t addr, size_t from) {
                write_tile_bytes(api, chip, coord, addr, ring.data() + from, TT_DSV41_PF_RING_PIECE_BYTES);
            });
        }
        const std::array<uint8_t, TT_DSV41_PF_MAX_QUADS * 16u> no_asks{};
        write_tile_bytes(api, chip, dealer, TT_DSV41_PF_DEAL_ASKS_ADDR, no_asks.data(), no_asks.size());
        if (leaf.compress) {
            unmade(check, first);
        }
        // Control 8: the dealer is told of no compressor, so it deals past the stalled job's rows.
        load_ep32_job(api, chip, dealer,
                      TtDsv41PfDealJob{nonce,
                                       0u,
                                       TT_EP32_KIND_DSV41_PF_DEAL,
                                       leaf.rows,
                                       quads,
                                       leaf.position,
                                       leaf.control == 8u ? 0u : leaf.compressors,
                                       uint32_t(leaf.lead_us * mhz),
                                       1u,
                                       {},
                                       {},
                                       leaf.rows,
                                       TT_DSV41_PF_WALK_SLOTS,
                                       0u,
                                       0u,
                                       0u,
                                       {},
                                       0u,
                                       0u});
        dsv41_pf_load_compressors(api, chip, compressors,
                                  TtDsv41PfCompressJob{nonce, 0u, TT_EP32_KIND_DSV41_PF_COMPRESS, 0u, leaf.compressors,
                                                       leaf.rows, leaf.position, block_dram, first, dealer, stall_job,
                                                       uint32_t(leaf.stall_us * mhz), 1u});
        coords.insert(coords.end(), compressors.begin(), compressors.end());
        for (size_t m = 0; m < members.size(); ++m) {
            const uint32_t coord = members[m].coord, endpoint = uint32_t(m % TT_BH_DRAM_ENDPOINTS);
            const std::array<uint8_t, TT_DSV41_PF_JOB_ADDR - TT_DSV41_PF_DONE_ADDR> no_lines{};
            write_tile_bytes(api, chip, coord, TT_DSV41_PF_DONE_ADDR, no_lines.data(), no_lines.size());
            TtDsv41PfRunJob job{};
            job.nonce = nonce;
            job.kind = TT_EP32_KIND_DSV41_PF_RUN;
            job.runs = 1u;
            job.slots = TT_DSV41_PF_WALK_SLOTS;
            job.unit = uint32_t(m % units);
            job.quad = uint32_t(m / units);
            job.dealer = dealer;
            job.hold_cycles = uint32_t(leaf.hold_us * mhz);
            for (uint32_t u = 0; u < units; ++u) {
                job.members[u] = members[m / units * units + u].coord;
            }
            for (uint32_t c = 0; c < bh_dram_channels; ++c) {
                job.kv_coord[c] = dram_endpoint(c, endpoint).coord;
            }
            job.datums_noc = leaf.datums_noc;
            job.cache = leaf.cache;
            job.cache_first = first;
            job.fills = fill ? uint32_t(fills[m].size()) : 0u;
            job.fill_start = uint32_t(leaf.fill_us * mhz);
            job.pull_nocs = dsv41_pf_pull_nocs(leaf.pulls, at[m], &at[m / units * units]);
            job.rows = leaf.rows;
            job.last_rows = leaf.rows;
            job.position = leaf.position;
            job.ring_channel = dsv41_pf_ring_first;
            job.ring_addr = dsv41_pf_ring_dram;
            job.face_slot = face_slot;
            job.debug_addr = check ? uint32_t(debug_dram) : 0u;
            if (streams(m)) {
                const std::vector<TtDsv41PfStrip> strips = dsv41_pf_strips(members[m], leaf.stream_us * mhz);
                if (strips.empty() || strips.size() > TT_DSV41_PF_MAX_STRIPS) {
                    throw std::runtime_error("prefill leaf: a member's unit of " + std::to_string(strips.size()) +
                                             " strips");
                }
                write_tile_bytes(api, chip, coord, TT_DSV41_PF_STRIPS_ADDR, strips.data(),
                                 strips.size() * sizeof(TtDsv41PfStrip));
                job.stream_cycles = uint32_t(leaf.stream_us * mhz);
                job.stream_strips = uint32_t(strips.size());
            }
            load_ep32_job(api, chip, coord, job);
            coords.push_back(coord);
        }
        coords.push_back(dealer);
        for (uint32_t coord : coords) {
            dsv41_pf_lay_steps(api, chip, coord, 1u);
        }
        Launch launched{nonce,
                        std::vector<std::array<uint32_t, TT_DSV41_PF_STATS>>(members.size()),
                        {std::vector<uint32_t>(members.size()), std::vector<uint32_t>(members.size())},
                        std::vector<std::array<uint32_t, TT_DSV41_PFC_STATS>>(compressors.size()),
                        {}};
        // Each member's tile's count of reads served, less its count before the launch.
        const auto count_served = [&](uint32_t sign) {
            for (size_t m = 0; m < 2u * members.size(); ++m) {
                launched.served[m % 2u][m / 2u] +=
                    sign * dsv41_pf_reads_served(api, chip, members[m / 2u].coord, uint32_t(m % 2u));
            }
        };
        count_served(~0u);
        start_ep32_jobs(api, chip, coords,
                        wall_clock_at(api, chip, coords.front(), mhz,
                                      std::chrono::steady_clock::now() + std::chrono::milliseconds(20)));
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        try {
            for (size_t m = 0; m < members.size(); ++m) {
                (void)finish_ep32_job(api, chip, members[m].coord, nonce, deadline, "prefill leaf");
                read_tile_bytes(api, chip, members[m].coord, TT_DSV41_PF_STATS_ADDR, launched.stats[m].data(),
                                sizeof(launched.stats[m]));
            }
            (void)finish_ep32_job(api, chip, dealer, nonce, deadline, "prefill leaf's dealer");
            read_tile_bytes(api, chip, dealer, TT_DSV41_PF_DEAL_STATS_ADDR, launched.deal.data(),
                            sizeof(launched.deal));
            for (size_t c = 0; c < compressors.size(); ++c) {
                (void)finish_ep32_job(api, chip, compressors[c], nonce, deadline, "prefill leaf's compressor");
                read_tile_bytes(api, chip, compressors[c], TT_DSV41_PFC_STATS_ADDR, launched.compress[c].data(),
                                sizeof(launched.compress[c]));
            }
            count_served(1u);
        } catch (const std::exception &) {
            std::printf("prefill leaf: a launch did not finish; the quads not at their end:\n%s",
                        dsv41_pf_hang_report(api, chip, members, dealer, compressors).c_str());
            throw;
        }
        return launched;
    };
    // Whether the stream's ring in DRAM is the proxy's after the run.
    const std::vector<uint8_t> ring_after = dsv41_pf_ring_bytes(strip, leaf.position + leaf.rows - 1u);
    const auto ring_differs = [&] {
        std::vector<uint8_t> got(ring_after.size());
        dsv41_pf_ring_pieces([&](uint32_t coord, uint32_t addr, size_t from) {
            read_tile_bytes(api, chip, coord, addr, got.data() + from, TT_DSV41_PF_RING_PIECE_BYTES);
        });
        return got != ring_after;
    };
    // What of a check launch differs from a pass's proxies: its rows' merges (from each row's debug channel) and its
    // entries in the faces, as a count with the first and the last, and the ring it wrote back.
    const auto listed = [](const std::vector<uint32_t> &v) {
        return v.empty() ? std::string("none")
                         : std::to_string(v.size()) + " (" + std::to_string(v.front()) + " to " +
                               std::to_string(v.back()) + ")";
    };
    struct Differs {
        std::vector<uint32_t> rows, entries;
        bool ring;
    };
    const auto differs_from = [&](const Dsv41PfPass &pass, uint32_t nonce) {
        Differs differs;
        for (uint32_t r = 0; r < leaf.rows; ++r) {
            std::vector<uint8_t> got(dsv41_pf_row_out_bytes);
            read_tile_bytes(api, chip, dram_endpoint(dsv41_pf_task_channel(r), 0u).coord,
                            debug_dram + uint64_t(r) * dsv41_pf_row_out_bytes, got.data(), got.size());
            if (got != pass.expected[r]) {
                differs.rows.push_back(r);
            }
        }
        differs.entries = dsv41_pf_faces_differ(api, chip, cache, face_slot, strip, leaf.position, leaf.rows, nonce);
        differs.ring = ring_differs();
        return differs;
    };
    // What a compressing launch left that is not the proxy's: of the run's entries (in order) those in the cache tiles
    // and those in the stream's main KV, the jobs whose keys on the dealer's tile are not theirs, and the state ring.
    struct MadeDiffers {
        std::vector<uint32_t> cache, kv, keys;
        bool state = false;
        bool none() const {
            return cache.empty() && kv.empty() && keys.empty() && !state;
        }
    };
    const auto made_differs = [&](uint32_t first) {
        constexpr uint32_t exps = TT_DSV41_ATTN_CHUNKS, datums = TT_DSV41_PF_ENTRY_DATUM_BYTES,
                           index = TT_DSV41_INDEX_CHUNKS, key_datums = index * TT_DSV41_INDEX_KEY_DATUMS,
                           keys_datums = TT_DSV41_PF_JOB_ROWS * index;
        MadeDiffers d;
        if (!leaf.compress) {
            return d;
        }
        for (uint32_t i = 0; i < made.entries.size(); ++i) {
            const uint32_t e = made.first + i, place = dsv41_pf_cache_place(first, e),
                           tile = cache[dsv41_pf_cache_tile(place)];
            const TtDsv41PfCached cached = dsv41_pf_cached(place);
            std::vector<uint8_t> got(made.entries[i].size());
            read_tile_bytes(api, chip, tile, cached.exps, got.data(), exps);
            read_tile_bytes(api, chip, tile, cached.datums, got.data() + exps, datums);
            if (got != made.entries[i]) {
                d.cache.push_back(i);
            }
            if (dsv41_pf_kv_entry(api, chip, pages[e / TT_DSV41_KV_PAGE_ENTRIES], e) != made.entries[i]) {
                d.kv.push_back(i);
            }
        }
        std::vector<uint8_t> keys(jobs * TT_DSV41_PF_KEYS_BYTES);
        read_tile_bytes(api, chip, dealer, TT_DSV41_PF_KEYS_ADDR, keys.data(), keys.size());
        for (uint32_t j = 0; j < jobs; ++j) {
            const uint32_t count =
                (j + 1u < jobs ? made.job_first[j + 1u] : uint32_t(made.entries.size())) - made.job_first[j];
            const uint8_t *got = &keys[j * TT_DSV41_PF_KEYS_BYTES], *want = made.keys[j].data();
            if (std::memcmp(got, want, count * index) != 0 ||
                std::memcmp(got + keys_datums, want + keys_datums, count * key_datums) != 0) {
                d.keys.push_back(j);
            }
        }
        std::vector<uint8_t> state(made.ring_after.size());
        read_tile_bytes(api, chip, dram_endpoint(0u, 0u).coord, state_dram, state.data(), state.size());
        d.state = state != made.ring_after;
        return d;
    };
    const auto described = [&](const Differs &differs, const MadeDiffers &m) {
        return "rows whose merges differ from the proxy's: " + listed(differs.rows) +
               "; positions whose made entries do: " + listed(differs.entries) + "; the ring written back " +
               (differs.ring ? "differs" : "is the proxy's") +
               (leaf.compress ? "; the run's new entries that differ in the cache: " + listed(m.cache) +
                                    ", in the main KV: " + listed(m.kv) + "; jobs whose keys do: " + listed(m.keys) +
                                    "; the state ring " + (m.state ? "differs" : "is the proxy's")
                              : "");
    };
    // The check launches: the rows beside the fill, then rows that read what the fill wrote.
    Differs differs = differs_from(resident, launch(true, lay_first, leaf.fill != 0u).nonce);
    const MadeDiffers made_differ = made_differs(lay_first);
    std::string of = "";
    if (leaf.fill && differs.rows.empty() && differs.entries.empty() && !differs.ring) {
        write_tasks(filled);
        differs = differs_from(filled, launch(true, fill_first, false).nonce);
        of = " (the filled cache's rows)";
        write_tasks(resident);
    }
    // Controls 4 and 5 name what may differ: of the rows only ones that see the changed entry, and at least half of
    // those (a key need not move every row's output by a bit); of the made entries the changed row's own, no other;
    // the ring written back if it still holds the changed entry.
    const uint32_t seen_first = leaf.control == 4u ? control_row : 0u,
                   seen_end = leaf.control == 4u ? std::min(leaf.rows, control_row + TT_DSV41_WINDOW) : ring_row,
                   changed = leaf.control == 4u ? control_row + TT_DSV41_WINDOW : ring_row;
    const std::vector<uint32_t> faced =
        leaf.control == 4u ? std::vector<uint32_t>{leaf.position + control_row} : std::vector<uint32_t>{};
    const bool rung = changed + TT_DSV41_WINDOW_SLOTS >= leaf.rows + TT_DSV41_WINDOW;
    const bool seen = 2u * differs.rows.size() >= seen_end - seen_first && differs.rows.front() >= seen_first &&
                      differs.rows.back() < seen_end && differs.entries == faced && differs.ring == rung;
    if ((leaf.control == 4u || leaf.control == 5u) && !seen) {
        throw std::runtime_error("prefill leaf: control " + std::to_string(leaf.control) + " must change only rows " +
                                 std::to_string(seen_first) + " to " + std::to_string(seen_end - 1u) +
                                 ", half of them at least, " + std::to_string(faced.size()) +
                                 " made entries, and the ring " + (rung ? "too" : "not") + ": " +
                                 described(differs, made_differ));
    }
    if (leaf.control && leaf.control != 4u && leaf.control != 5u && (!differs.entries.empty() || differs.ring)) {
        throw std::runtime_error("prefill leaf: control " + std::to_string(leaf.control) +
                                 " changes no entry of the window: " + described(differs, made_differ));
    }
    // Controls 6 and 7 name the entry of the run's that changes, in the cache and in the main KV, with its job's keys;
    // of the rows only ones that select it may differ. No other control changes what the compressors make.
    const bool changes = leaf.control == 6u || leaf.control == 7u;
    const std::vector<uint32_t> changed_entries =
                                    changes ? std::vector<uint32_t>{changed_entry} : std::vector<uint32_t>{},
                                changed_jobs = changes ? std::vector<uint32_t>{changed_job} : std::vector<uint32_t>{};
    std::vector<uint32_t> selects;
    for (uint32_t r = 0; changes && r < leaf.rows; ++r) {
        const std::vector<uint32_t> &selected = resident.rows[r].selected;
        if (std::find(selected.begin(), selected.end(), made.first + changed_entry) != selected.end()) {
            selects.push_back(r);
        }
    }
    if (leaf.control &&
        (made_differ.cache != changed_entries || made_differ.kv != changed_entries ||
         made_differ.keys != changed_jobs || made_differ.state ||
         (changes && !std::includes(selects.begin(), selects.end(), differs.rows.begin(), differs.rows.end())))) {
        throw std::runtime_error("prefill leaf: control " + std::to_string(leaf.control) + " must change " +
                                 (changes ? "entry " + std::to_string(changed_entry) + " of the run's with job " +
                                                std::to_string(changed_job) + "'s keys, and only rows among the " +
                                                std::to_string(selects.size()) + " that select it"
                                          : "nothing the compressors make") +
                                 ": " + described(differs, made_differ));
    }
    if (leaf.control) {
        if (differs.rows.empty()) {
            throw std::runtime_error("prefill leaf: control " + std::to_string(leaf.control) + " matched the proxy");
        }
        std::printf("prefill leaf, %u rows from position %u, control %u: %s%s, as it must\n", leaf.rows, leaf.position,
                    leaf.control, described(differs, made_differ).c_str(), of.c_str());
        return std::nullopt;
    }
    if (!differs.rows.empty() || !differs.entries.empty() || differs.ring || !made_differ.none()) {
        throw std::runtime_error("prefill leaf: " + described(differs, made_differ) + of);
    }
    const std::string form =
        (leaf.cache ? "entries from L1 in DRAM's chunks, two reads a run, " + std::to_string(noc1_eighths) +
                          " eighths of the tiles on NoC 1"
                    : "entries from DRAM, datums on NoC " + std::to_string(leaf.datums_noc)) +
        (leaf.selections == 0u   ? ", selections in " + std::to_string(leaf.pieces) + " runs"
         : leaf.selections == 1u ? std::string(", the scan's selections as they landed")
                                 : std::string(", the scan's selections sorted")) +
        ", pulls " + std::to_string(leaf.pulls) + ", " + std::to_string(leaf.leave) + " team(s) leaving" +
        (leaf.fill ? ", a fill of " + std::to_string(leaf.fill) + " entries beside from " +
                         std::to_string(uint32_t(leaf.fill_us)) + " us"
                   : "") +
        (leaf.compress
             ? ", compressing at ratio " + std::to_string(leaf.compress) + " on " + std::to_string(leaf.compressors) +
                   " tiles " + std::to_string(uint32_t(leaf.lead_us)) + " us ahead" +
                   (leaf.stall_us > 0.0 ? ", a job stalled " + std::to_string(uint32_t(leaf.stall_us)) + " us" : "")
             : "");
    std::printf("prefill leaf, chip %zu, %u rows of one stream from position %u on %zu members (%u quads, a row a "
                "quad from the dealer), %s, %u team(s) streaming: every row's %u merges, every made entry in the "
                "faces and the ring written back match the proxy%s; Tensix clock %.0f MHz idle\n",
                chip, leaf.rows, leaf.position, members.size(), quads, form.c_str(), leaf.teams,
                units * TT_DSV41_UNIT_MERGES, leaf.fill ? ", and those of rows reading the filled cache" : "", mhz);
    if (leaf.compress) {
        std::printf("  the run's compressor: %u jobs of %u rows, %zu new entries from entry %u: each in its cache tile "
                    "and in the stream's main KV, each job's keys on the dealer's tile and the state ring match the "
                    "proxy, which is decode's of the run's users of %u rows a step at a time in every bit (host)\n",
                    jobs, TT_DSV41_PF_JOB_ROWS, made.entries.size(), made.first, TT_DSV41_MIN_USER_ROWS);
    }
    // The run by decode's rule, on the host: the ring's state must be equal, the rows' merges are a measured distance.
    if (dsv41_pf_users_ring(strip, leaf.position, leaf.rows) != dsv41_pf_ring_relaid(ring_after)) {
        throw std::runtime_error("prefill leaf: the ring after the run, re-laid, is not decode's of the run's users "
                                 "appended a user at a time");
    }
    Dsv41PfDiff users;
    uint32_t users_rows = 0;
    for (const Dsv41PfDiff &d : resident.by_users) {
        users_rows += d.datums || d.exponents ? 1u : 0u;
        users.datums += d.datums;
        users.exponents += d.exponents;
        users.largest = std::max(users.largest, d.largest);
    }
    std::printf("  against decode's rule (%u users of %u rows appended a user at a time, on the host): the ring after "
                "the run is equal in every bit once re-laid; %u of %u rows' merges differ, in %u of %u datums by at "
                "most %u of a BFP8 row's steps and in %u of %u BFP8 rows' exponents\n",
                (leaf.rows + TT_DSV41_MIN_USER_ROWS - 1u) / TT_DSV41_MIN_USER_ROWS, TT_DSV41_MIN_USER_ROWS, users_rows,
                leaf.rows, users.datums, leaf.rows * units * TT_DSV41_UNIT_MERGES * TT_DSV41_MERGE_ROWS * 16u,
                users.largest, users.exponents, leaf.rows * units * TT_DSV41_UNIT_MERGES * TT_DSV41_MERGE_ROWS);
    std::vector<double> row_us;
    for (uint32_t run = 0; run < timed; ++run) {
        const Launch launched = launch(false, lay_first, leaf.fill != 0u);
        const auto &stats = launched.stats;
        if (ring_differs()) {
            throw std::runtime_error("prefill leaf: timed launch " + std::to_string(run) +
                                     ", the ring written back differs from the proxy's");
        }
        const MadeDiffers timed_made = made_differs(lay_first);
        if (!timed_made.none()) {
            throw std::runtime_error("prefill leaf: timed launch " + std::to_string(run) + ": " +
                                     described(Differs{{}, {}, false}, timed_made));
        }
        // Each member's last row's merges, left in L1.
        uint32_t done = 0;
        for (size_t m = 0; m < members.size(); ++m) {
            done += m % units ? 0u : stats[m][TT_DSV41_PF_STAT_ROWS];
            if (stats[m][TT_DSV41_PF_STAT_ROWS] == 0u) {
                continue;
            }
            std::vector<uint8_t> got(dsv41_pf_task_out_bytes);
            read_tile_bytes(api, chip, members[m].coord, TT_DSV41_PF_MERGE_OUT_ADDR, got.data(), got.size());
            const uint32_t row = stats[m][TT_DSV41_PF_STAT_LAST_ROW];
            if (row >= leaf.rows ||
                std::memcmp(got.data(), resident.expected[row].data() + m % units * dsv41_pf_task_out_bytes,
                            got.size()) != 0) {
                throw std::runtime_error("prefill leaf: timed launch " + std::to_string(run) + ", row " +
                                         std::to_string(row) + "'s merges on " + worker_name(chip, members[m].coord) +
                                         " differ from the proxy's");
            }
            if (m % units != 0u) {
                continue;
            }
            // A window member's last row's entry, as it made it.
            std::vector<uint8_t> entry(TT_DSV41_WINDOW_ENTRY_BYTES);
            read_tile_bytes(api, chip, members[m].coord, TT_DSV41_PF_ENTRY_OUT_ADDR, entry.data(), entry.size());
            if (entry != strip.entries[resident.rows[row].position - strip.first]) {
                throw std::runtime_error("prefill leaf: timed launch " + std::to_string(run) + ", row " +
                                         std::to_string(row) + "'s window entry on " +
                                         worker_name(chip, members[m].coord) + " differs from the proxy's");
            }
        }
        if (done != leaf.rows) {
            throw std::runtime_error("prefill leaf: timed launch " + std::to_string(run) + ", the quads ran " +
                                     std::to_string(done) + " rows");
        }
        uint32_t all = 0, rows_end = 0, fill_end = 0, fewest = UINT32_MAX, most = 0, ring_written = 0;
        std::vector<double> ring_read;
        // The stream's rate: each streaming member's bytes over its own time (a member streams while its job lasts,
        // and the quads end apart).
        double stream_rate = 0, rate = 0;
        std::vector<double> held, late, behind;
        std::array<std::vector<double>, TT_DSV41_PF_STATS> window, selected;
        for (size_t m = 0; m < members.size(); ++m) {
            const uint32_t ran = stats[m][TT_DSV41_PF_STAT_ROWS];
            all = std::max(all, stats[m][TT_DSV41_PF_STAT_ALL]);
            ring_written = std::max(ring_written, stats[m][TT_DSV41_PF_STAT_RING_WRITE]);
            if (m % units == 0u) {
                ring_read.push_back(stats[m][TT_DSV41_PF_STAT_RING_READ] / mhz);
            }
            rows_end = std::max(rows_end, stats[m][TT_DSV41_PF_STAT_ROWS_END]);
            fill_end = std::max(fill_end, stats[m][TT_DSV41_PF_STAT_FILL_END]);
            fewest = std::min(fewest, ran);
            most = std::max(most, ran);
            // A quad's rows a microsecond, by its window member's time on them.
            rate += m % units || ran == 0u ? 0.0 : double(ran) / (stats[m][TT_DSV41_PF_STAT_ROWS_TIME] / mhz);
            for (uint32_t i = 0; ran != 0u && i < TT_DSV41_PF_STATS; ++i) {
                (m % units ? selected : window)[i].push_back(stats[m][i] / mhz / double(ran));
            }
            if (streams(m)) {
                const double all_cycles = stats[m][TT_DSV41_PF_STAT_ALL];
                stream_rate += stats[m][TT_DSV41_PF_STAT_STREAM_BYTES] / (all_cycles / mhz * 1e-6);
                held.push_back(100.0 * stats[m][TT_DSV41_PF_STAT_STREAM_HELD] / all_cycles);
                late.push_back(100.0 * stats[m][TT_DSV41_PF_STAT_STREAM_LATE] / all_cycles);
                behind.push_back(100.0 * stats[m][TT_DSV41_PF_STAT_STREAM_BEHIND] / all_cycles);
            }
        }
        // The rows' time is from their start: the compressors' lead is before it.
        const double us = rows_end / mhz - leaf.lead_us,
                     bytes = double(leaf.rows) * TT_DSV41_PF_ROW_KEYS * TT_DSV41_KV_ENTRY_BYTES;
        row_us.push_back(us / leaf.rows);
        std::printf(
            "  timed %u: the rows %.1f us, %.3f us a row (%.3f at each quad's own rate; a quad ran %u to %u rows; the "
            "members' jobs %.1f us); gathers %.1f reads a row, %.2f G reads a second, %.1f GB/s (%.0f%% of the DRAM's "
            "%.0f)",
            run, us, us / leaf.rows, 1.0 / rate, fewest, most, all / mhz, double(resident.reads) / leaf.rows,
            double(resident.reads) / us / 1e3, bytes / us / 1e3, 100.0 * bytes / us / 1e3 / bh_dram_gbps, bh_dram_gbps);
        if (leaf.fill) {
            std::printf("; the fill %.1f MB in %.1f us as the slowest member saw it (%.0f GB/s)",
                        double(fill_bytes) / 1e6, fill_end / mhz, double(fill_bytes) / (fill_end / mhz) / 1e3);
        }
        if (leaf.teams) {
            const double asked = leaf.teams * double(TT_BH_DRAM_CHANNELS) * TT_DSV41_EXPERT_LANE_BYTES /
                                 leaf.stream_us / 1e3,
                         got = stream_rate / 1e9;
            std::printf("; the stream %.1f GB/s of %.1f asked (a unit a team every %.1f us); of a streaming member's "
                        "time, the median and the most: a strip due with every slot in flight %.1f%% and %.1f%%, its "
                        "strips' waits for service %.1f%% and %.1f%% (summed), behind its schedule at the end %.1f%% "
                        "and %.1f%%",
                        got, asked, leaf.stream_us, dsv41_pf_median(held), *std::max_element(held.begin(), held.end()),
                        dsv41_pf_median(late), *std::max_element(late.begin(), late.end()), dsv41_pf_median(behind),
                        *std::max_element(behind.begin(), behind.end()));
        }
        const auto part = [&](const std::array<std::vector<double>, TT_DSV41_PF_STATS> &s, uint32_t i) {
            return dsv41_pf_median(s[i]);
        };
        std::printf("\n    a task, us, the median member: window: its deal and task %.2f, entries' flags and issue "
                    "%.2f, to landed %.2f, wait for them %.2f, entry made and sent %.2f, conversion %.2f, unit "
                    "%.2f, its wait for the row %.2f, pulls %.2f, merges %.2f; selected: wait for its gather %.2f "
                    "(TRISC0's deal and task %.2f, issue %.2f, to landed %.2f), conversion %.2f, unit %.2f, wait for "
                    "the row %.2f, pulls %.2f, merges %.2f\n",
                    part(window, TT_DSV41_PF_STAT_DEAL_WAIT), part(window, TT_DSV41_PF_STAT_GATHER_ISSUE),
                    part(window, TT_DSV41_PF_STAT_GATHER_LAND), part(window, TT_DSV41_PF_STAT_GATHER_WAIT),
                    part(window, TT_DSV41_PF_STAT_ENTRY), part(window, TT_DSV41_PF_STAT_CONVERT),
                    part(window, TT_DSV41_PF_STAT_UNIT), part(window, TT_DSV41_PF_STAT_ROW_WAIT),
                    part(window, TT_DSV41_PF_STAT_PULL), part(window, TT_DSV41_PF_STAT_MERGE),
                    part(selected, TT_DSV41_PF_STAT_GATHER_WAIT), part(selected, TT_DSV41_PF_STAT_DEAL_WAIT),
                    part(selected, TT_DSV41_PF_STAT_GATHER_ISSUE), part(selected, TT_DSV41_PF_STAT_GATHER_LAND),
                    part(selected, TT_DSV41_PF_STAT_CONVERT), part(selected, TT_DSV41_PF_STAT_UNIT),
                    part(selected, TT_DSV41_PF_STAT_ROW_WAIT), part(selected, TT_DSV41_PF_STAT_PULL),
                    part(selected, TT_DSV41_PF_STAT_MERGE));
        const auto slowest = [&](uint32_t i) { return *std::max_element(selected[i].begin(), selected[i].end()); };
        std::printf("    the slowest selected member's: wait for its gather %.2f, deal and task %.2f, issue %.2f, to "
                    "landed %.2f, wait for the row %.2f\n",
                    slowest(TT_DSV41_PF_STAT_GATHER_WAIT), slowest(TT_DSV41_PF_STAT_DEAL_WAIT),
                    slowest(TT_DSV41_PF_STAT_GATHER_ISSUE), slowest(TT_DSV41_PF_STAT_GATHER_LAND),
                    slowest(TT_DSV41_PF_STAT_ROW_WAIT));
        const Dsv41PfSpread noc1 = dsv41_pf_spread(launched.served[1]), noc0 = dsv41_pf_spread(launched.served[0]),
                            asked = dsv41_pf_spread(resident.served);
        std::printf(
            "    reads served a cache tile in the launch, by its NIU's count: on NoC 1 most %u (cache tile %u), "
            "least %u, mean %.0f; on NoC 0 most %u (cache tile %u), least %u, mean %.0f (the host's reads of "
            "the tile among them); the gathers' by the tasks: most %u (cache tile %u), least %u, mean %.0f\n",
            noc1.most, noc1.most_tile, noc1.least, noc1.mean, noc0.most, noc0.most_tile, noc0.least, noc0.mean,
            asked.most, asked.most_tile, asked.least, asked.mean);
        const auto worst = [&](uint32_t i) { return *std::max_element(window[i].begin(), window[i].end()); };
        std::printf("    the gate, a window member's row, the median member and the most: rounds of flag reads past "
                    "the first %.3f and %.3f, us from the conversion before it to its entries in %.2f and %.2f\n",
                    part(window, TT_DSV41_PF_STAT_FLAG_REREADS) * mhz, worst(TT_DSV41_PF_STAT_FLAG_REREADS) * mhz,
                    part(window, TT_DSV41_PF_STAT_GATE_WAIT), worst(TT_DSV41_PF_STAT_GATE_WAIT));
        std::printf("    the ring: a window member's read %.2f us (the longest %.2f), written back in "
                    "%.2f us\n",
                    dsv41_pf_median(ring_read), *std::max_element(ring_read.begin(), ring_read.end()),
                    ring_written / mhz);
        if (leaf.compress) {
            std::array<std::vector<double>, TT_DSV41_PFC_STATS> tile;
            for (const auto &c : launched.compress) {
                for (uint32_t i = 0; i < TT_DSV41_PFC_STATS; ++i) {
                    const bool a_job = i >= TT_DSV41_PFC_STAT_READ && i <= TT_DSV41_PFC_STAT_OUT;
                    tile[i].push_back(c[i] / mhz / (a_job ? double(c[TT_DSV41_PFC_STAT_JOBS]) : 1.0));
                }
            }
            const auto mid = [&](uint32_t i) { return dsv41_pf_median(tile[i]); };
            const auto last = [&](uint32_t i) { return *std::max_element(tile[i].begin(), tile[i].end()); };
            double job_us = 0, slow_us = 0;
            for (uint32_t i = TT_DSV41_PFC_STAT_READ; i <= TT_DSV41_PFC_STAT_OUT; ++i) {
                job_us += mid(i);
                slow_us += last(i);
            }
            std::printf("    the compressors: a job %.2f us (its block %.2f, its rows %.2f, wk's strips %.2f, its keys "
                        "%.2f, its main KV writes' acknowledgements %.2f, its entries, keys and count out %.2f; the "
                        "median tile, the parts' slowest in sum %.2f), %.3f us a row over %u tiles; a "
                        "tile's first job counted at %.1f us (the last tile's %.1f), the run's last job at %.1f us; "
                        "the dealer: its first row dealt at %.1f us, asks kept waiting for entries %.1f us\n",
                        job_us, mid(TT_DSV41_PFC_STAT_READ), mid(TT_DSV41_PFC_STAT_ROWS), mid(TT_DSV41_PFC_STAT_WK),
                        mid(TT_DSV41_PFC_STAT_KEYS), mid(TT_DSV41_PFC_STAT_ACKS), mid(TT_DSV41_PFC_STAT_OUT), slow_us,
                        job_us / TT_DSV41_PF_JOB_ROWS / leaf.compressors, leaf.compressors,
                        mid(TT_DSV41_PFC_STAT_FIRST), last(TT_DSV41_PFC_STAT_FIRST), last(TT_DSV41_PFC_STAT_LAST),
                        launched.deal[TT_DSV41_PF_DEAL_STAT_FIRST] / mhz,
                        launched.deal[TT_DSV41_PF_DEAL_STAT_GATED] / mhz);
        }
        std::printf("    rows by quad:");
        for (size_t m = 0; m < members.size(); m += units) {
            std::printf(" %u", stats[m][TT_DSV41_PF_STAT_ROWS]);
        }
        std::printf("\n");
    }
    std::sort(row_us.begin(), row_us.end());
    std::printf("prefill leaf, %u rows, %u team(s) streaming, %s: %.3f us a row (median of %u; %.3f to %.3f)\n",
                leaf.rows, leaf.teams, form.c_str(), row_us[row_us.size() / 2u], timed, row_us.front(), row_us.back());
    return Dsv41PfTimed{row_us[row_us.size() / 2u], row_us.front(), row_us.back()};
}

// The chunk scan's leaf (TtDsv41PfScanJob): a run's `rows` rows from
// `position` against their stream's index K at a layer of ratio `ratio`, on `chip`'s members as scanners, the chip
// standing for its block's 8 shards as decode's index bench does: shard s (the stream's chunks s mod 8, in decode's
// stripes from the leaf's scratch) on an eighth of the members, cut `key_blocks` key blocks by the q blocks that are
// left, each member keeping its key block and scanning its q block's quads of a round (`round_quads` quads a round, the
// run's quads in order). With `ring` the kernel's ring reads a segment's groups from DRAM a quad, decode's way. With
// `select` each round ends in decode's select (a row's collect a shard on one of its quad's scanners in the shard, its
// sources those scanners; the exchange between the shards' collects by NoC writes; shard 0's the row's owner) and the
// owners write their rows' 512 positions into the rows' tasks in DRAM, which are compared, as sets, with decode's rule
// (dsv41_select_top) on the proxy's scores of every key the row sees.
//
// A selecting run scans every entry a row sees: past the stream's whole groups before the run, the tail (its last
// partial group and the run's own entries, a row's own included). The run's `compressors` compressors (tiles that are
// no member) make its entries' keys as the rows' leaf's do, their keys' table and counts on the holder's tile (another
// that is no member, TtDsv41PfHoldJob, here every shard's), which places them in the tail's chunks; the last key
// block's scanner of each q block scans its quads' tail segments, gated and masked (dsv41_prefill_map.h). With
// `stall_us` the run's last compress job waits that long before it runs, and the last round's tails behind the gate
// with it. Checked besides: every tail scanner's last round's tail slots against the proxy's under the masks, and the
// tail's chunks in index K after the run.
//
// A selecting run's first rows that select every entry they see (dsv41_pf_selects_all) take no selection: its first
// quads of such rows alone are not scanned, and in a quad that also holds rows that scan (ratio 2 from position 1,024)
// such a row is scanned to its quad's first scanning row's edge and its result dropped. Under
// TT_DSV41_SELECT_CHUNK_GROUPS whole groups a shard before the run (a stream's first 8,192 entries) a row's keys of a
// shard are its entries' scores and its collect's tau_s the SFPU's (decode's entries keys, as its step takes a user of
// few groups; here to two tail groups past that count): a collect's sources' slots lie in one run, and of a shard's key
// blocks those with no whole group have no scanner, the others' and with no whole group the tail's alone collecting
// (a round's quads a q block as many as their collects hold: 1, 3 or 4 with 1, 2 or 3 such scanners). Not covered, and
// refused: entries keys by the ring, and a run with no select on fewer whole groups than key blocks.
//
// `control` corrupts what the device reads after the proxy's operands are fixed, and the compare must then fail: 1 a
// key's datum in DRAM, 2 a quad's q (each in a checked member's last round), 3 one head of the run's first row's q,
// doubled (that row's selection differs and no other's; past short quads the middle scanned quad's first row), 4 a bit
// of the kv of the row that completes the run's last entry (a made key), 5 the last quad's last row's mask one entry
// short, 6 the stalled job with the rounds' gates off. Control 7 is of the scanners' own failure: the middle round's
// first segment's slots are off the kernel's alignment on every scanner (one scanner alone would leave its shard's
// exchange waiting), so every scanner's job must fail there, the rows of the rounds before it hold the proxy's
// selections and no row of that round or a later one has a position written. Control 8 is of the chunk collects' exact
// tau_s: they take their chunk keys' tau_s (no kth_addr, no read area, the sources' fields of it zero), so on a stream
// whose keys are alike within a chunk a scanner's select must pass a room and fail by its name.
//
// With `alike` the stream's keys before the run are alike within a chunk (dsv41_alike_index_chunk, as the step
// bench's --alike-keys): a chunk whose largest score passes a threshold then brings many entries past it, which the
// chunk keys' tau_s does not bound and the exact one does.
//
// With `tops` the run's home is another chip of the scanners' block, the one at
// its place `place`: the owners send their rows' tops there as top pieces (TT_DSV41_PIECE_PF_TOP) through the step's
// pumps and hubs, which the launch loads with the prefill image on every chip, and the home chip's landers write the
// rows' tasks in its DRAM and flag each piece on its dealer's tile. The launch waits for every piece's flag and names
// the first it lacks; the rows' selections are compared in the home chip's tasks. The step's hubs take the scanning
// chip's other workers, so its holder and compressors are its two owners' tiles (one compressor). Control 9 swaps two
// rows' places in one owner's table, so that each's tasks take the other's top in every round and the compare must
// name those rows alone; control 10 leaves one owner's last piece of every round unsent, and the launch must stop on
// its flag by name.
struct Dsv41PfTops {
    const Dsv41Step &step;
    const EthPorts &ports;
    uint32_t place;
};
struct Dsv41PfScanLeaf {
    uint32_t rows, position, ratio, round_quads, ring, select, control, compressors;
    double stall_us;
    const Dsv41PfWalk *walk;
    uint32_t alike;
    const Dsv41PfTops *tops;
    // A launch's scan (Dsv41PfScanGiven): the scanners planned and their tables laid, nothing launched.
    const struct Dsv41PfScanGiven *given = nullptr;
    // The shard's cut, one of dsv41_pfs_cuts: the leaf's benches' 3 key blocks, a launch's its position's
    // (dsv41_pfs_key_blocks).
    uint32_t key_blocks = 3u;
};

// The rows a chip of the launches whose hubs carry a run's tops: the step's 256 block rows.
constexpr uint32_t dsv41_pf_tops_users = 32u;

// Chip `chip`'s hubs of the step.
static std::vector<uint32_t> dsv41_pf_chip_hubs(const Dsv41Step &step, size_t chip) {
    std::vector<uint32_t> hubs;
    for (const EthEnd &end : step.ends) {
        if (end.chip == chip) {
            hubs.push_back(step.hubs[eth_end_index(end)].coord);
        }
    }
    return hubs;
}

// A run's top piece as its launch expects it: the scanner that sends it, its round, its rows of the run and the
// scanner's place in its block.
struct Dsv41PfTopPiece {
    std::string scanner;
    uint32_t round;
    std::vector<uint32_t> rows;
    uint32_t place;
};

// A launch's scan: the leaf's scanners on a chip of the launch's home block,
// planned once for the launch's rows from its first position (0, or a laid state's end, the state's keys host-laid in
// the chip's index K: its whole groups once, its tail's chunks before every launch) and loaded with every launch
// (dsv41_pf_load_scan). Each selecting set's quads' operands are the launch's own: its chains' index
// pieces land on the chip, whose landers write each quad's part into the quad's slot (TtDsv41PfIndexHeader) and flag
// the piece on the holder's tile, and a round waits for its quads' halves' pieces; `users`[set][quad] are the
// proxy's, what the launch must leave in the slots. The stream's index keys are the launch's own as well: its chains'
// candidate layer's jobs' entries pieces land on the chip (TtDsv41PfHubEntries scan), the chip's holder (a job of the
// launch on its owner TT_DSV41_PF_SCAN_HOLDER, no compressor) places each flagged job's keys in the tail's chunks,
// read from the stream's index K on the chip (dsv41_pf_scan_index_dram) and written back there, and a round waits at
// its gate for the jobs its quads see. `keys` are the stream's by entry from its first (dsv41_state_key_bytes each),
// those below the launch a laid state's and the launch's the proxy's: what the launch must leave in index K. A step
// of the launch is `step_rows` rows: a round holds one step's quads, every step has `step_rounds` rounds, and the
// scanners run a step's rounds once a set (TtDsv41PfScanJob sets). `unsent` leaves one owner's last piece of every
// round unsent (the launch's control of the dealer's gate).
struct Dsv41PfScanTile {
    uint32_t coord;
    std::vector<std::pair<uint32_t, uint32_t>> zeros;
    TtDsv41PfScanJob job;
};
// A chunk of the stream's tail in the scanning chip's index K, or a quad's slot of a selecting set's q there: its
// channel and address, and its bytes once the launch's keys are placed or its chains' index pieces landed. `before`:
// a chunk's bytes before the launch, the stream's keys below it; a slot's are zero and it holds none. A chunk with
// none is one the launch before left (Dsv41PfScanGiven left), which no lay writes.
struct Dsv41PfScanChunk {
    uint32_t channel, addr;
    std::vector<uint8_t> after;
    std::vector<uint8_t> before = {};
};
struct Dsv41PfScanPlan {
    size_t chip = 0u;
    std::vector<Dsv41PfScanTile> tiles = {};
    // A selecting set's top pieces in the order of its flag lines (rows of the stream), every step's.
    std::vector<Dsv41PfTopPiece> pieces = {};
    uint32_t sets = 0u, step_rounds = 0u, step_rows = 0u;
    // The holder's tile and job, and the tail's chunks in its job's order.
    uint32_t holder = 0u;
    TtDsv41PfHoldJob hold = {};
    std::vector<Dsv41PfScanChunk> chunks = {};
    // The selecting sets' quads' slots, a set's quads in the stream's order after another's.
    std::vector<Dsv41PfScanChunk> slots = {};
    // The layer of the source whose stream the chip scans, and its first set's count among the launch's selecting
    // sets (TtDsv41PfScanJob set_first).
    uint32_t layer = 0u, set_first = 0u;
};
struct Dsv41PfScanGiven {
    const std::vector<std::vector<Dsv41ScanUser>> &users;
    // The stream's keys below the launch, an entry's each, and those of the entries the launch makes.
    std::span<const uint8_t> keys, made_keys;
    uint32_t step_rows;
    bool unsent;
    // The stream's keys below the launch lie in the chip's index K as the launch before left them (its holder's
    // writes over an earlier lay): the host writes no chunk that holds one, and the chunks past them zero.
    bool left;
    Dsv41PfScanPlan &plan;
};

// A launch's scan whose scanners' L1 does not hold a round of the leaf's quads: no job of it is laid, and a round of
// fewer quads holds fewer slots (dsv41_pf_plan_scans plans it again so).
struct Dsv41PfScanRoom : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// A selecting set's quads' q on the scanning chip of a launch's scan (dsv41_pf_scan_q_dram): the selections' range's
// sets of the most quads a step's rows make, inside the rows' region.
static_assert(uint64_t(TT_DSV41_ROWS_DRAM_ADDR) + TT_DSV41_PF_SELECTION_SETS * dsv41_pf_scan_set_q <=
              dsv41_dram_region(dsv41_dram_region_rows).end);

// A launch's scan's stream's index K on the scanning chip: past the sets' q on every channel, in the leaf's lay
// (dsv41_index_stripe_at), a shard's rows those of the model's positions at ratio 1, so a chunk's place holds over
// every launch of a stream.
constexpr uint32_t dsv41_pf_scan_index_positions = 1u << 20;
constexpr uint64_t dsv41_pf_scan_index_dram =
    uint64_t(TT_DSV41_ROWS_DRAM_ADDR) + TT_DSV41_PF_SELECTION_SETS * dsv41_pf_scan_set_q;
constexpr uint32_t dsv41_pf_scan_index_stripes =
    dsv41_pf_scan_index_positions / (TT_DSV41_INDEX_CHUNK_KEYS * TT_DSV41_BLOCK_CHIPS * TT_BH_DRAM_CHANNELS);
constexpr uint64_t dsv41_pf_scan_index_end = dsv41_pf_scan_index_dram + uint64_t(TT_DSV41_BLOCK_CHIPS) *
                                                                            dsv41_pf_scan_index_stripes *
                                                                            TT_DSV41_INDEX_CHUNK_BYTES;
static_assert(dsv41_pf_scan_index_dram == 0x171B8000u && dsv41_pf_scan_index_end == 0x17AB8000u &&
                  dsv41_pf_scan_index_end <= TT_DSV41_PF_SELECTIONS_DRAM_ADDR &&
                  dsv41_pf_scan_index_end <= dsv41_dram_region(dsv41_dram_region_rows).end,
              "the scanning chip's index K inside the rows' region, below the selections' range");

void dsv41_pf_require_launch_write(size_t chip, bool home, uint64_t addr, uint64_t bytes);

// What a launch's scan finds of its q on the scanning chip: the sets' quads' slots zero. The slots zeroed are counted
// and said: a scan with none would read an earlier launch's. DRAM alone, through no tile's window: a launch writes
// them beside its other work, whole before the scan's tiles are loaded (dsv41_pf_load_scan).
static void dsv41_pf_scan_slots_unmade(TtSimApi &api, const Dsv41PfScanPlan &plan) {
    const std::vector<uint8_t> none(TT_DSV41_PFS_Q_BYTES);
    for (const Dsv41PfScanChunk &slot : plan.slots) {
        dsv41_pf_require_launch_write(plan.chip, true, slot.addr, TT_DSV41_PFS_Q_BYTES);
        write_tile_bytes(api, plan.chip, dram_endpoint(slot.channel, 0u).coord, slot.addr, none.data(),
                         TT_DSV41_PFS_Q_BYTES);
    }
    if (plan.slots.empty()) {
        throw std::runtime_error("prefill scan: a launch's scan with no quad's slot of its sets' q zeroed: its "
                                 "scanners would read what an earlier launch or lay left there");
    }
    std::printf("prefill scan: %zu quads' slots of the sets' index q and weights zeroed on chip %zu before the "
                "launch\n",
                plan.slots.size(), plan.chip);
}

// What a launch's scan finds of its keys on the scanning chip: the tail's chunks in index K as before the launch's
// first position (the stream's keys below it; zero from position 0), and on the holder's tile no key, no flag of a
// job and no flag of an index piece. Its q's slots are zeroed apart (dsv41_pf_scan_slots_unmade).
static void dsv41_pf_scan_unmade(TtSimApi &api, const Dsv41PfScanPlan &plan) {
    constexpr size_t flags = TT_DSV41_PF_INDEX_HALVES * TT_DSV41_PF_INDEX_HALF_BYTES;
    const uint32_t jobs = dsv41_pf_jobs(plan.hold.position, plan.hold.rows);
    const std::vector<uint8_t> none(
        std::max<size_t>({jobs * TT_DSV41_PF_KEYS_BYTES, jobs * sizeof(TtDsv41PfJobFlag), flags}));
    for (const Dsv41PfScanChunk &chunk : plan.chunks) {
        if (chunk.before.empty()) {
            continue;
        }
        dsv41_pf_require_launch_write(plan.chip, true, chunk.addr, TT_DSV41_INDEX_CHUNK_BYTES);
        write_tile_bytes(api, plan.chip, dram_endpoint(chunk.channel, 0u).coord, chunk.addr, chunk.before.data(),
                         TT_DSV41_INDEX_CHUNK_BYTES);
    }
    TileRuns runs;
    runs.add(TT_DSV41_PFH_INDEX_FLAGS_ADDR, none.data(), flags);
    runs.add(TT_DSV41_PF_KEYS_ADDR, none.data(), jobs * TT_DSV41_PF_KEYS_BYTES);
    runs.add(TT_DSV41_PF_DEAL_JOBS_ADDR, none.data(), jobs * sizeof(TtDsv41PfJobFlag));
    write_tile_runs(api, plan.chip, plan.holder, runs);
}

// A launch's scan's jobs on its holder and its scanners under the launch `nonce`: the keys unmade
// (dsv41_pf_scan_unmade; the q's slots are the caller's to zero before, dsv41_pf_scan_slots_unmade), each scanner's
// select's lines zero, its sender's descriptor (the chip, the places and its
// pumps of the launch's nonce `pumps`, a standing launch's make's being its own) and its job, its sets' layers
// `set_layers` (TtDsv41PfScanJob set_layer) and the launch's top pieces a set, `set_pieces` (the most of its scanning
// chips'). Returns the tiles, the holder's the first, which the launch starts and waits for.
static std::vector<uint32_t> dsv41_pf_load_scan(TtSimApi &api, const Dsv41Step &step, const Dsv41PfScanPlan &plan,
                                                uint32_t nonce, uint32_t pumps,
                                                const std::array<uint32_t, TT_DSV41_PF_SELECTION_SETS> &set_layers,
                                                uint32_t set_pieces) {
    TtDsv41MoeJob sender{};
    sender.chip = uint32_t(plan.chip);
    std::copy(step.places.begin(), step.places.end(), sender.places);
    std::copy(step.block_chips.begin(), step.block_chips.end(), sender.block_chips);
    sender.pumps = dsv41_pumps(step, plan.chip, pumps);
    dsv41_pf_scan_unmade(api, plan);
    TtDsv41PfHoldJob hold = plan.hold;
    hold.nonce = nonce;
    load_ep32_job(api, plan.chip, plan.holder, hold);
    std::vector<uint32_t> coords = {plan.holder};
    // A scanner's lines and its sender's descriptor are a dozen small writes: with its window pointed once.
    TileRuns runs;
    for (const Dsv41PfScanTile &tile : plan.tiles) {
        for (const auto &[at, bytes] : tile.zeros) {
            const std::vector<uint8_t> zeros(bytes, 0u);
            runs.add(at, zeros.data(), zeros.size());
        }
        runs.add(TT_DSV41_PFS_SENDER_ADDR, &sender, sizeof(sender));
        write_tile_runs(api, plan.chip, tile.coord, runs);
        TtDsv41PfScanJob job = tile.job;
        job.nonce = nonce;
        std::copy(set_layers.begin(), set_layers.end(), job.set_layer);
        job.set_first = plan.set_first;
        job.set_pieces = set_pieces;
        load_ep32_job(api, plan.chip, tile.coord, job);
        coords.push_back(tile.coord);
    }
    return coords;
}

// What the run's top pieces lack on its home chip `home` under the launch `nonce`, as a report's words: the first
// piece whose flag line on the dealer's tile is not its own (TtDsv41PfTopHeader's), with the count of those that are;
// empty once every piece is flagged.
static std::string dsv41_pf_tops_lacking(TtSimApi &api, size_t home, uint32_t dealer,
                                         const std::vector<Dsv41PfTopPiece> &pieces, uint32_t nonce) {
    std::vector<std::array<uint32_t, 4>> lines(pieces.size());
    read_tile_bytes(api, home, dealer, TT_DSV41_PF_DEAL_TOPS_ADDR, lines.data(), lines.size() * sizeof(lines[0]));
    size_t flagged = 0, first = pieces.size();
    for (size_t i = 0; i < pieces.size(); ++i) {
        const std::vector<uint32_t> &rows = pieces[i].rows;
        const std::array<uint32_t, 4> own = {tt_nonce_add(nonce, pieces[i].round), uint32_t(i),
                                             rows[0] | (rows.size() > 1u ? rows[1] : 0u) << 16,
                                             uint32_t(rows.size()) | pieces[i].place << 16};
        flagged += lines[i] == own;
        first = lines[i] == own ? first : std::min(first, i);
    }
    if (first == pieces.size()) {
        return {};
    }
    const Dsv41PfTopPiece &piece = pieces[first];
    char line[64];
    std::snprintf(line, sizeof(line), "%08x %08x %08x %08x", lines[first][0], lines[first][1], lines[first][2],
                  lines[first][3]);
    return std::to_string(flagged) + " of the run's " + std::to_string(pieces.size()) +
           " top pieces are flagged on chip " + std::to_string(home) + "'s dealer; the first that is not is piece " +
           std::to_string(first) + " (round " + std::to_string(piece.round) + ", " + piece.scanner + "'s, row " +
           std::to_string(piece.rows.front()) +
           (piece.rows.size() > 1u ? " and row " + std::to_string(piece.rows.back()) : "") + "), whose line holds " +
           line;
}

// Waits `seconds` for the run's top pieces' flags on its home chip (dsv41_pf_tops_lacking). Returns what is lacking
// then, with the home chip's hubs' errors (a lander that refused a piece); empty when every piece is flagged.
static std::string dsv41_pf_tops_wait(TtSimApi &api, const Dsv41Step &step, size_t home,
                                      const std::vector<Dsv41PfTopPiece> &pieces, uint32_t nonce, double seconds) {
    const uint32_t dealer = step.chips[home].owners[TT_DSV41_DEALER];
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::duration<double>(seconds);
    std::string lacking = dsv41_pf_tops_lacking(api, home, dealer, pieces, nonce);
    while (!lacking.empty() && std::chrono::steady_clock::now() < deadline) {
        lacking = dsv41_pf_tops_lacking(api, home, dealer, pieces, nonce);
    }
    for (uint32_t hub : lacking.empty() ? std::vector<uint32_t>{} : dsv41_pf_chip_hubs(step, home)) {
        TtEp32Result result{};
        read_tile_bytes(api, home, hub, TT_EP32_RESULT_ADDR, &result, sizeof(result));
        if (result.error != TT_EP32_ERROR_NONE) {
            lacking += "; " + worker_name(home, hub) + " (a hub) failed with error " + std::to_string(result.error);
        }
    }
    return lacking;
}

// A launch's pieces by link direction as a report's words: each direction that sent any, and what the landers of
// chip `home` took.
static std::string dsv41_pf_tops_links(const Dsv41Step &step, const Dsv41LinkPieces &pieces, size_t home) {
    std::string sent, landed;
    for (size_t i = 0; i < step.ends.size(); ++i) {
        if (pieces.sent[i] != 0u) {
            sent += (sent.empty() ? "" : ", ") + eth_end_name(step.ends[i]) + " " + std::to_string(pieces.sent[i]);
        }
        if (step.ends[i].chip == home) {
            landed += (landed.empty() ? "" : " + ") + std::to_string(pieces.landed[i]);
        }
    }
    return "sent by direction: " + sent + "; chip " + std::to_string(home) + "'s landers took " + landed;
}

// The room tile `coord`'s select passed (its TtDsv41SelectOver), by name; `nonce`: its scan's, whose round r runs
// under tt_nonce_add(nonce, r), where the caller has it.
static std::string dsv41_pf_tile_room(TtSimApi &api, size_t chip, uint32_t coord, std::optional<uint32_t> nonce) {
    static const std::map<uint32_t, std::string> rooms = {
        {TT_DSV41_SELECT_ROOM_POOL, "a filter part's pool at segment row"},
        {TT_DSV41_SELECT_ROOM_SHARD, "a collect's region of round row"},
        {TT_DSV41_SELECT_ROOM_BUCKET, "round 0's buckets (a key against the bound) at collect"},
        {TT_DSV41_SELECT_ROOM_EDGE, "the owner's edge at collect"},
        {TT_DSV41_SELECT_ROOM_EMIT, "the scanner's emit runs' bytes at collect"},
        {TT_DSV41_SELECT_ROOM_READ, "an exact tau_s's read area (cells) of round row"},
    };
    TtDsv41SelectOver over{};
    read_tile_bytes(api, chip, coord, TT_DSV41_SELECT_OVER_ADDR, &over, sizeof(over));
    const auto room = rooms.find(over.room_kind);
    if (room == rooms.end()) {
        throw std::runtime_error("prefill scan: " + worker_name(chip, coord) + "'s select passed room kind " +
                                 std::to_string(over.room_kind) + ", none of a prefill scanner's");
    }
    const std::string round =
        nonce ? ", in round " + std::to_string((over.nonce - *nonce) & TT_NONCE_COUNT_MASK) : std::string();
    return worker_name(chip, coord) + "'s select passed " + room->second + " " + std::to_string(over.item) +
           ", part or shard " + std::to_string(over.part) + round + ": " + std::to_string(over.needed) + " against " +
           std::to_string(over.room);
}

// A launch stopped by a tile whose select passed a room (TT_EP32_ERROR_SELECT_CAPACITY): its rows hold more than
// the select takes, which is the prompt's and no Galaxy's. Its words name the room (dsv41_pf_tile_room).
struct Dsv41PfCapacity : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// The first room a scanner's select passed in the launch `nonce` (dsv41_pf_tile_room), by name; empty where none
// failed so.
static std::string dsv41_pf_room_passed(TtSimApi &api, size_t chip, const std::vector<uint32_t> &scanners,
                                        uint32_t nonce) {
    for (uint32_t coord : scanners) {
        TtEp32Result result{};
        read_tile_bytes(api, chip, coord, TT_EP32_RESULT_ADDR, &result, sizeof(result));
        if (result.nonce == nonce && result.error == TT_EP32_ERROR_SELECT_CAPACITY) {
            return dsv41_pf_tile_room(api, chip, coord, nonce);
        }
    }
    return {};
}

Dsv41PfTimed dsv41_prefill_scan_bench(TtSimApi &api, size_t chip, const Dsv41PfScanLeaf &leaf) {
    constexpr uint32_t shards = TT_DSV41_BLOCK_CHIPS, timed = 3u, kept = TT_DSV41_PF_JOB_ROWS,
                       spans = dsv41_index_q_spans(kept), slot_bytes = dsv41_scan_slot_bytes(kept, false),
                       ring_groups = 6u, chunk_keys = TT_DSV41_INDEX_CHUNK_KEYS, group_keys = 2u * chunk_keys,
                       chunk_bytes = TT_DSV41_INDEX_CHUNK_BYTES, units = TT_DSV41_ROW_UNITS,
                       stride = shards * chunk_keys;
    const uint32_t key_blocks = leaf.key_blocks;
    if (std::find(std::begin(dsv41_pfs_cuts), std::end(dsv41_pfs_cuts), key_blocks) == std::end(dsv41_pfs_cuts)) {
        throw std::runtime_error("prefill scan: a shard cut in " + std::to_string(key_blocks) +
                                 " key blocks: none of the scanners' cuts");
    }
    const std::vector<TensixWorker> workers = chip_workers(api, chip);
    const std::vector<Dsv41Member> members = plan_dsv41_moe(workers, dsv41_pf_team).members;
    const Dsv41PfTops *homed = leaf.tops;
    if (homed &&
        (!leaf.select || leaf.walk != nullptr || homed->step.chips.size() != TT_EP32_CHIPS || chip >= TT_EP32_CHIPS ||
         homed->place >= shards || homed->place == homed->step.places[chip] % shards)) {
        throw std::runtime_error(
            "prefill scan: a run's tops go from a selecting run that is no walk's, on the step's " +
            std::to_string(TT_EP32_CHIPS) + " chips, to another place of the scanners' block");
    }
    const Dsv41PfScanGiven *feed = leaf.given;
    if (feed &&
        (!homed || leaf.position % kept || leaf.ring || leaf.control || leaf.alike || leaf.compressors ||
         leaf.stall_us > 0.0 || feed->step_rows == 0u || feed->step_rows % kept ||
         feed->step_rows > TT_DSV41_PF_Q_ROWS || leaf.rows > TT_DSV41_PF_Q_ROWS || feed->users.empty() ||
         feed->users.size() > TT_DSV41_PF_SELECTION_SETS || leaf.rows > TT_DSV41_PF_SELECTION_STEPS * feed->step_rows ||
         feed->keys.size() != size_t(leaf.position) / leaf.ratio * dsv41_state_key_bytes ||
         feed->keys.size() + feed->made_keys.size() !=
             (size_t(leaf.position) + leaf.rows) / leaf.ratio * dsv41_state_key_bytes)) {
        throw std::runtime_error(
            "prefill scan: a launch's scan is a selecting run's with tops, from a position of whole quads, its keys "
            "resident and given an entry of the stream each, with no control, stall or compressor, of 1 to " +
            std::to_string(TT_DSV41_PF_SELECTION_SETS) + " selecting sets and " +
            std::to_string(TT_DSV41_PF_SELECTION_STEPS) + " steps of whole quads at most, " +
            std::to_string(TT_DSV41_PF_Q_ROWS) + " rows at most");
    }
    // Whether the run makes its keys (its compressors and holder): a launch's scan's are its launch's chains'.
    const bool makes = leaf.select && !feed;
    // Index K: the leaf's scratch, or the stream's on a launch's scanning chip.
    const uint64_t base = feed ? dsv41_pf_scan_index_dram : dsv41_dram_leaf_scratch;
    // The run's home chip and its dealer's tile, and the scanners' place in their block; without tops the scanners'
    // chip holds the tasks.
    const uint32_t own_place = homed ? homed->step.places[chip] % shards : 0u;
    const size_t home = homed ? homed->step.block_chips[homed->step.places[chip] - own_place + homed->place] : chip;
    // Under tops the step's hubs run on the scanners' chip: the holder and the compressors take its other spares.
    const std::vector<uint32_t> chip_hubs = homed ? dsv41_pf_chip_hubs(homed->step, chip) : std::vector<uint32_t>{};
    std::vector<uint32_t> spares = dsv41_pf_spares(workers, members);
    std::erase_if(spares, [&](uint32_t coord) {
        return std::find(chip_hubs.begin(), chip_hubs.end(), coord) != chip_hubs.end();
    });
    const uint32_t shard_members = uint32_t(members.size()) / shards, q_blocks = shard_members / key_blocks;
    if (members.size() % shards || shard_members % key_blocks || leaf.round_quads == 0u ||
        leaf.round_quads % q_blocks || leaf.round_quads / q_blocks > TT_DSV41_PFS_SEGMENTS) {
        throw std::runtime_error("prefill scan: the chip's members are not " + std::to_string(shards) +
                                 " shards of whole key blocks, or a round's quads are not 1 to " +
                                 std::to_string(TT_DSV41_PFS_SEGMENTS) + " a q block");
    }
    if (leaf.rows == 0u || leaf.rows > TT_DSV41_PF_MAX_ROWS || (leaf.ratio != 1u && leaf.ratio != 2u) ||
        leaf.ring > 1u || leaf.select > 1u || leaf.control > 10u || (leaf.control >= 3u && !leaf.select) ||
        (leaf.control >= 9u && !homed) || leaf.alike > 1u || (leaf.alike && leaf.walk != nullptr)) {
        throw std::runtime_error("prefill scan: rows 1 to " + std::to_string(TT_DSV41_PF_MAX_ROWS) +
                                 ", ratio 1 or 2, the keys resident (0) or by the ring (1), the select on or off, a "
                                 "control 1 to 10 (3 to 10 the select's, 9 and 10 the tops'), alike keys 0 or 1 (no "
                                 "walked stream's)");
    }
    if (makes != (leaf.compressors != 0u) ||
        (makes && (!dsv41_pf_compressors_ok(leaf.compressors) || spares.size() < 1u + leaf.compressors)) ||
        (leaf.stall_us > 0.0 && !leaf.select) || (leaf.control == 6u) != (leaf.stall_us > 0.0 && leaf.control != 0u)) {
        throw std::runtime_error("prefill scan: a selecting run makes its keys on 1, 2, 4 or 8 compressors beside a "
                                 "holder (workers that are no member), and no other does; a stall is a selecting "
                                 "run's, control 6 a stall's and its only control");
    }
    // The stream's entries before the run and after it, its whole groups a shard before the run, and the entries a
    // row at position p sees: those its position completes, its own included.
    const uint32_t before = leaf.position / leaf.ratio, after = (leaf.position + leaf.rows) / leaf.ratio,
                   groups = before / (shards * group_keys), quads = dsv41_pf_jobs(leaf.position, leaf.rows);
    const auto block_groups = [&](uint32_t block) {
        return (block + 1u) * groups / key_blocks - block * groups / key_blocks;
    };
    // The key blocks that hold a whole group (a shard of fewer groups than key blocks leaves its first ones idle),
    // and a shard's blocks whose scanners have a segment: those, or with no whole group its tail's.
    std::vector<uint32_t> based;
    for (uint32_t b = 0; b < key_blocks; ++b) {
        if (block_groups(b) != 0u) {
            based.push_back(b);
        }
    }
    const std::vector<uint32_t> busy = based.empty() ? std::vector<uint32_t>{key_blocks - 1u} : based;
    // A scanner holds TT_DSV41_SELECT_COLLECTS collects, and a round's are its shard's busy scanners'. A walked run's
    // round is as many quads as those hold, round_quads at most.
    const uint32_t most_segments = dsv41_pfs_round_segments(groups, key_blocks), asked = leaf.round_quads / q_blocks,
                   segments = leaf.walk != nullptr ? std::min(asked, most_segments) : asked,
                   round_size = segments * q_blocks;
    const auto seen = [&](uint32_t p) { return std::min(after, (p + 1u) / leaf.ratio); };
    // A selecting run's first rows that select every entry they see (dsv41_pf_selects_all; a stream's first rows)
    // take no selection, and its first quads of such rows alone are not scanned. A quad that holds such rows and rows
    // that scan (ratio 2 from position 1,024) is scanned, the first ones' results dropped (TtDsv41PfScanJob scanned).
    const auto quad_position = [&](uint32_t u) { return (leaf.position / kept + u) * kept; };
    uint32_t short_quads = 0, short_rows = 0;
    while (leaf.select && short_quads < quads && dsv41_pf_selects_all(seen(quad_position(short_quads) + kept - 1u))) {
        ++short_quads;
    }
    while (leaf.select && short_rows < leaf.rows && dsv41_pf_selects_all(seen(leaf.position + short_rows))) {
        ++short_rows;
    }
    if (leaf.select && short_rows == leaf.rows) {
        throw std::runtime_error("prefill scan: no row of the run sees more than " +
                                 std::to_string(TT_DSV41_PF_ROW_KEYS) +
                                 " entries (every row selects all it sees: no scan)");
    }
    // A round's quads are one step's: a launch's scan's steps are step_rows rows each and have as many rounds each
    // (the most any needs); any other run is one step.
    const uint32_t step_quads = feed ? feed->step_rows / kept : quads, steps = (quads + step_quads - 1u) / step_quads;
    const auto step_first = [&](uint32_t s) { return std::max(short_quads, s * step_quads); };
    const auto step_end = [&](uint32_t s) { return std::max(step_first(s), std::min(quads, (s + 1u) * step_quads)); };
    uint32_t step_rounds = 0;
    for (uint32_t s = 0; s < steps; ++s) {
        step_rounds = std::max(step_rounds, (step_end(s) - step_first(s) + round_size - 1u) / round_size);
    }
    const uint32_t rounds = steps * step_rounds;
    // A shard's tail's groups with an entry below `edge`: its groups past the whole ones, a selecting run's.
    const auto tail_groups = [&](uint32_t shard, uint32_t edge) {
        const uint32_t chunks = (edge + chunk_keys - 1u) / chunk_keys,
                       mine = chunks > shard ? (chunks - shard - 1u) / shards + 1u : 0u, to = (mine + 1u) / 2u;
        return leaf.select && to > groups ? to - groups : 0u;
    };
    uint32_t tail_most = 0;
    for (uint32_t s = 0; s < shards; ++s) {
        tail_most = std::max(tail_most, tail_groups(s, after));
    }
    // Index K's stripes hold a shard's chunks through the run's tail, or through a walk's end: a chunk's place in
    // DRAM is then the same in every run of the walk.
    const uint32_t tail_chunks = 2u * tail_most,
                   walk_chunks = leaf.walk != nullptr
                                     ? 2u * ((leaf.walk->end + shards * group_keys - 1u) / (shards * group_keys))
                                     : 0u,
                   laid = std::max(2u * groups + tail_chunks, walk_chunks),
                   stripes = feed ? dsv41_pf_scan_index_stripes
                                  : (laid + uint32_t(bh_dram_channels) - 1u) / uint32_t(bh_dram_channels);
    if (leaf.walk != nullptr &&
        (!leaf.select || leaf.ring || leaf.control || leaf.stall_us > 0.0 || laid != walk_chunks ||
         before != leaf.walk->entries.size() || before != leaf.walk->keys.size())) {
        throw std::runtime_error("prefill scan: a walked run selects, its keys resident, with no control and no "
                                 "stall, from the stream's last entry and within the walk's end");
    }
    // A row's keys of a shard: its chunks' (dsv41_select_step_keys' kinds) once the stream's whole groups before the
    // run give a shard's TT_DSV41_SELECT_CHIP_MAXIMA of them (a row may see none of the tail's), else every entry's
    // score. Either kind's collect's tau_s is the SFPU's (a kth_addr), a chunk collect's then its shard's exact one.
    const bool entry_keys = leaf.select && groups < TT_DSV41_SELECT_CHUNK_GROUPS;
    const uint32_t key_kind = entry_keys                     ? TT_DSV41_SELECT_KEYS_ENTRIES
                              : dsv41_select_seconds(groups) ? TT_DSV41_SELECT_KEYS_SECONDS
                                                             : TT_DSV41_SELECT_KEYS_MAXIMA,
                   key_slot = dsv41_select_slot_bytes(key_kind, false);
    if (leaf.select ? (entry_keys && leaf.ring) : groups < key_blocks) {
        throw std::runtime_error("prefill scan: a shard of " + std::to_string(groups) +
                                 " whole groups: a run with no select takes " + std::to_string(key_blocks) +
                                 " or more, and a selecting run's rows' keys are their entries' under " +
                                 std::to_string(TT_DSV41_SELECT_CHUNK_GROUPS) + ", with the keys resident");
    }
    if (leaf.select && segments > most_segments) {
        throw std::runtime_error("prefill scan: a shard of " + std::to_string(groups) + " whole groups has " +
                                 std::to_string(busy.size()) + " scanners a q block to collect a round's rows: " +
                                 std::to_string(most_segments * q_blocks) + " quads a round at most");
    }
    // Whether a chunk collect's tau_s is its shard's exact one (control 8: the chunk keys').
    const bool exact = leaf.select && !entry_keys && leaf.control != 8u;
    if (leaf.control == 8u && entry_keys) {
        throw std::runtime_error("prefill scan: control 8 is of a chunk collect's tau_s: " +
                                 std::to_string(TT_DSV41_SELECT_CHUNK_GROUPS) + " whole groups a shard or more");
    }
    if (leaf.control == 1u && groups < key_blocks) {
        throw std::runtime_error("prefill scan: control 1 is of a key block's key: " + std::to_string(key_blocks) +
                                 " whole groups a shard or more");
    }
    // Control 7's round: a whole one, with a round before it and one after.
    const uint32_t failed_round = rounds / 2u;
    if (leaf.control == 7u && rounds < 3u) {
        throw std::runtime_error("prefill scan: control 7 fails a round between two others: 3 rounds or more");
    }
    const uint32_t most_rounds = feed ? TT_DSV41_PFS_LAUNCH_ROUNDS : TT_DSV41_PFS_MAX_ROUNDS;
    if (rounds > most_rounds || shards * tail_chunks > TT_DSV41_PFH_MAX_CHUNKS) {
        throw std::runtime_error("prefill scan: " + std::to_string(rounds) + " rounds, past a scanner's " +
                                 std::to_string(most_rounds) + ", or a tail of " + std::to_string(tail_most) +
                                 " groups a shard, past the holder's");
    }
    // The jobs' blocks in DRAM past the run's tasks, as the rows' leaf lays them, then the quads' q.
    // A launch's scan's lie a selecting set after another from the rows' region's start (dsv41_pf_scan_set_q).
    const uint32_t block_dram = dsv41_pf_task_dram(leaf.rows + TT_BH_DRAM_CHANNELS - 1u, 0u),
                   q_dram = feed ? TT_DSV41_ROWS_DRAM_ADDR
                                 : dsv41_pf_block_dram(block_dram, quads + TT_BH_DRAM_CHANNELS - 1u);
    if (uint64_t(dsv41_pfs_q_dram(q_dram, quads + TT_BH_DRAM_CHANNELS - 1u)) >
        (feed ? q_dram + dsv41_pf_scan_set_q : dsv41_dram_region(dsv41_dram_region_rows).end)) {
        throw std::runtime_error("prefill scan: the quads' q pass the rows' region");
    }
    // A launch's scan takes the chip's clock's rate as the launch's step read it: a read of it is 100 ms.
    const double mhz = feed ? double(homed->step.chips[chip].mhz) : tile_clock_mhz(api, chip, members.front().coord);
    for (const Dsv41Member &m : members) {
        hold_ep32_loaded(api, chip, m.coord);
    }
    // A launch's scan's holder's tile is the chip's owner that is not Engram's server, where the chip's landers
    // write the launch's keys. The launch's own chips and what is resident there are the launch's to hold and keep.
    static_assert(TT_DSV41_ENGRAM_SERVER != TT_DSV41_PF_SCAN_HOLDER);
    const uint32_t holder = feed          ? homed->step.chips[chip].owners[TT_DSV41_PF_SCAN_HOLDER]
                            : leaf.select ? spares.front()
                                          : 0u;
    const std::vector<uint32_t> compressors(spares.begin() + (makes ? 1 : 0),
                                            spares.begin() + (makes ? 1 + leaf.compressors : 0));
    for (uint32_t i = 0; makes && i <= leaf.compressors; ++i) {
        hold_ep32_worker(api, chip, spares[i]);
    }
    if (feed) {
        hold_ep32_loaded(api, chip, holder);
    }
    if (!feed) {
        dsv41_clear_resident(api, chip);
    }
    if (homed && !feed) {
        hold_ep32_worker(api, home, homed->step.chips[home].owners[TT_DSV41_DEALER]);
        dsv41_clear_resident(api, home);
    }
    std::mt19937 random(9401u + (leaf.walk != nullptr ? leaf.position : 0u));
    // The stream's entry `e`'s key of a launch's scan: the given ones'.
    const auto feed_key = [&](uint32_t e) {
        const uint8_t *key = e < before ? feed->keys.data() + size_t(e) * dsv41_state_key_bytes
                                        : feed->made_keys.data() + size_t(e - before) * dsv41_state_key_bytes;
        return std::vector<uint8_t>(key, key + dsv41_state_key_bytes);
    };
    // A chunk of the stream's before the run (shard `s`'s chunk `k`): random, or on a walked stream the keys the
    // walk's earlier runs made, as their holders placed them, or of a launch's scan the stream's given keys.
    const auto stream_chunk = [&](uint32_t s, uint32_t k) {
        std::vector<uint8_t> chunk;
        if (leaf.alike) {
            return dsv41_alike_index_chunk(random);
        }
        if (leaf.walk == nullptr && !feed) {
            dsv41_random_bfp4(random, chunk, chunk_bytes, TT_DSV41_INDEX_CHUNKS * 2u * 16u);
            return chunk;
        }
        chunk.resize(chunk_bytes, 0u);
        for (uint32_t i = 0, e = (k * shards + s) * chunk_keys; i < chunk_keys && e + i < before; ++i) {
            dsv41_index_key_into(chunk, i, feed ? feed_key(e + i) : leaf.walk->keys[e + i]);
        }
        return chunk;
    };
    // keys[s]: shard s's chunks in order, as index K holds them after the run: its whole groups', then its tail's.
    // A left stream's whole groups lie on the chip (Dsv41PfScanGiven left): none is made here.
    const bool left = feed && feed->left;
    std::vector<std::vector<uint8_t>> keys(shards);
    for (uint32_t s = 0; !left && s < shards; ++s) {
        for (uint32_t k = 0; k < 2u * groups; ++k) {
            const std::vector<uint8_t> chunk = stream_chunk(s, k);
            keys[s].insert(keys[s].end(), chunk.begin(), chunk.end());
        }
    }
    // The quads' operands: random, or a launch's scan's first selecting set's (its others' lie after them in DRAM).
    std::vector<Dsv41ScanUser> users = feed ? feed->users.front() : std::vector<Dsv41ScanUser>{};
    for (uint32_t u = 0; !feed && u < quads; ++u) {
        users.push_back(dsv41_random_scan_user(random, spans));
    }
    for (uint32_t k = 0; feed && k < feed->users.size(); ++k) {
        if (feed->users[k].size() != quads) {
            throw std::runtime_error("prefill scan: a selecting set's operands are not the stream's " +
                                     std::to_string(quads) + " quads'");
        }
    }
    // The tail's chunks before the run, [shard][chunk]: a chunk with an entry of the stream's random, any other zero;
    // after it the run's keys are placed in them.
    const Dsv41PfMade made = makes ? dsv41_pf_made(leaf.position, leaf.rows, leaf.ratio, leaf.walk) : Dsv41PfMade{};
    if (makes && (made.first != before || made.end() != after)) {
        throw std::runtime_error("prefill scan: the run's entries are not those from the stream's last");
    }
    std::vector<std::vector<std::vector<uint8_t>>> tail_before(shards);
    for (uint32_t s = 0; s < shards; ++s) {
        for (uint32_t c = 0; c < tail_chunks; ++c) {
            const bool streams = ((2u * groups + c) * shards + s) * chunk_keys < before;
            tail_before[s].push_back(streams ? stream_chunk(s, 2u * groups + c) : std::vector<uint8_t>(chunk_bytes));
        }
    }
    std::vector<std::vector<std::vector<uint8_t>>> tail_after = tail_before;
    for (uint32_t i = 0; i < made.entries.size(); ++i) {
        const uint32_t e = made.first + i, chunk = e / chunk_keys;
        dsv41_index_key_into(tail_after[chunk % shards].at(chunk / shards - 2u * groups), e % chunk_keys,
                             dsv41_pf_made_key(made, i));
    }
    // A launch's scan's keys: the stream's given ones, the launch's entries placed.
    for (uint32_t e = before; feed && e < after; ++e) {
        const uint32_t chunk = e / chunk_keys;
        dsv41_index_key_into(tail_after[chunk % shards].at(chunk / shards - 2u * groups), e % chunk_keys, feed_key(e));
    }
    for (uint32_t s = 0; s < shards; ++s) {
        for (const std::vector<uint8_t> &chunk : tail_after[s]) {
            keys[s].insert(keys[s].end(), chunk.begin(), chunk.end());
        }
    }
    const auto chunk_at = [&](uint32_t shard, uint32_t k) { return dsv41_index_stripe_at(base, stripes, shard, k); };
    const auto write_chunk = [&](uint32_t shard, uint32_t k, const uint8_t *bytes) {
        const std::array<uint32_t, 2> at = chunk_at(shard, k);
        write_tile_bytes(api, chip, dram_endpoint(at[0], 0u).coord, at[1], bytes, chunk_bytes);
    };
    // A walked stream's whole groups lie in index K as the walk's earlier runs' holders wrote them, but the chunks of
    // its first entries that no holder placed (Dsv41PfWalk unheld). A left stream's lie there whole.
    dsv41_pf_parallel(left ? 0u : shards, [&](size_t s) {
        for (uint32_t k = 0; k < 2u * groups; ++k) {
            if (leaf.walk == nullptr || (k * shards + uint32_t(s)) * chunk_keys < leaf.walk->unheld) {
                write_chunk(uint32_t(s), k, keys[s].data() + k * chunk_bytes);
            }
        }
    });
    const auto user_block = [](const Dsv41ScanUser &user) {
        std::vector<uint8_t> block = user.q;
        const uint8_t *w = (const uint8_t *)user.w.data();
        block.insert(block.end(), w, w + user.w.size() * 2u);
        if (block.size() != TT_DSV41_PFS_Q_BYTES) {
            throw std::runtime_error("prefill scan: a quad's q and weights are not the kernel's bytes");
        }
        return block;
    };
    const auto q_block = [&](uint32_t u) { return user_block(users[u]); };
    const auto write_q = [&](uint32_t u, const std::vector<uint8_t> &block) {
        write_tile_bytes(api, chip, dram_endpoint(u % uint32_t(bh_dram_channels), 0u).coord,
                         dsv41_pfs_q_dram(q_dram, u), block.data(), block.size());
    };
    for (uint32_t u = 0; !feed && u < quads; ++u) {
        write_q(u, q_block(u));
    }
    // The run's row of quad u's row r (none: the quad's rows before or past the run).
    const auto run_row = [&](uint32_t u, uint32_t r) -> std::optional<uint32_t> {
        const uint32_t p = quad_position(u) + r;
        return p < leaf.position || p >= leaf.position + leaf.rows ? std::nullopt
                                                                   : std::optional<uint32_t>(p - leaf.position);
    };
    // A quad's tail segment's mask on a shard whose segment is `tail` groups: its rows' edges, and the groups from the
    // first that a row does not see whole. A row that selects all it sees has no selection to take, and its edge is
    // the quad's first scanning row's, so that its collects hold as that row's do.
    const auto mask_of = [&](uint32_t shard, uint32_t u, uint32_t tail) {
        TtDsv41ScanMask mask{};
        for (uint32_t r = 0; r < TT_DSV41_MAX_USER_ROWS; ++r) {
            mask.hi[r] = seen(quad_position(u) + std::min(r, kept - 1u));
        }
        const uint32_t scans =
            *std::find_if(mask.hi, mask.hi + kept - 1u, [](uint32_t edge) { return !dsv41_pf_selects_all(edge); });
        for (uint32_t &edge : mask.hi) {
            edge = std::max(edge, scans);
        }
        uint32_t whole = 0;
        while (whole < tail && ((2u * (groups + whole) + 1u) * shards + shard + 1u) * chunk_keys <= mask.hi[0]) {
            ++whole;
        }
        mask.groups = std::max(1u, tail - whole);
        if (mask.groups > 2u) {
            throw std::runtime_error("prefill scan: a round's rows leave " + std::to_string(mask.groups) +
                                     " groups of a shard's tail partly hidden from quad " + std::to_string(u) +
                                     ", past the kernel's mask (fewer quads a round)");
        }
        return mask;
    };
    // A member's part: its shard, its key block's groups, its q block, its shard's tail's groups where it scans them
    // (the last key block's scanner), and its job's areas in L1. A set of tables (its sends and collects) for each
    // count of quads and of tail groups its rounds have.
    using Shape = std::array<uint32_t, 2>;
    struct Scanner {
        uint32_t shard, block, first, groups, q_block, scores, tail, tail_keys, tail_scores;
        TtDsv41ScanJob k;
        std::vector<std::array<uint32_t, 2>> collects; // segment, row
        // Each collect's result where the scanner owns it (dsv41_pfs_own), else TT_DSV41_PFS_NOT_OWNED.
        std::vector<uint32_t> owns;
        std::vector<std::pair<uint32_t, uint32_t>> zeros;
        std::map<Shape, std::array<uint32_t, 2>> tables; // sends, collects
    };
    // A (shard, q block, segment, row)'s collect: its scanner, its sources' slots there (one run: the SFPU's k-th
    // takes them so) and their count lines after them, its job entry, and its sources' table for each shape.
    struct Collect {
        size_t member;
        std::array<uint32_t, TT_DSV41_PFS_SHARD_SCANNERS + 1u> slots;
        uint32_t counts;
        TtDsv41ScanCollect at;
        std::map<Shape, uint32_t> sources;
    };
    std::vector<Scanner> scanners(members.size());
    std::vector<Collect> collects(shards * q_blocks * segments * kept);
    uint32_t l1_most = 0;
    const auto member_of = [&](uint32_t shard, uint32_t q, uint32_t block) {
        return size_t(shard * shard_members + q * key_blocks + block);
    };
    const auto collect_of = [&](uint32_t shard, uint32_t q, uint32_t t, uint32_t r) -> Collect & {
        return collects[((shard * q_blocks + q) * segments + t) * kept + r];
    };
    // A collect's sources: its shard's key blocks with a group, in order, then the tail.
    const uint32_t base_sources = uint32_t(based.size());
    const auto source_groups = [&](uint32_t b) { return b < base_sources ? block_groups(based[b]) : tail_most; };
    // A scanner's segments a quad: its key block's where it has groups, its tail's where it scans one.
    const auto parts = [&](const Scanner &s) { return (s.groups ? 1u : 0u) + (s.tail ? 1u : 0u); };
    const auto round_quads = [&](uint32_t q, uint32_t round) {
        std::vector<uint32_t> mine;
        const uint32_t s = round / step_rounds;
        for (uint32_t t = 0; t < segments; ++t) {
            const uint32_t u = step_first(s) + round % step_rounds * round_size + t * q_blocks + q;
            if (u < step_end(s)) {
                mine.push_back(u);
            }
        }
        return mine;
    };
    // The groups of a shard's tail segments in a round of a q block: through the round's last row's edge, one at
    // least where the shard has a tail.
    const auto round_tail = [&](uint32_t shard, uint32_t q, uint32_t round) {
        const std::vector<uint32_t> mine = round_quads(q, round);
        return mine.empty() || tail_groups(shard, after) == 0u
                   ? 0u
                   : std::max(1u, tail_groups(shard, seen(quad_position(mine.back()) + kept - 1u)));
    };
    const auto shape_of = [&](uint32_t shard, uint32_t q, uint32_t round) {
        return Shape{uint32_t(round_quads(q, round).size()), round_tail(shard, q, round)};
    };
    for (size_t m = 0; m < members.size(); ++m) {
        const uint32_t coord = members[m].coord, i = uint32_t(m) % shard_members;
        Scanner &s = scanners[m];
        s.shard = uint32_t(m) / shard_members;
        s.block = i % key_blocks;
        s.first = s.block * groups / key_blocks;
        s.groups = block_groups(s.block);
        s.q_block = i / key_blocks;
        s.tail = s.block + 1u == key_blocks ? tail_groups(s.shard, after) : 0u;
        const uint32_t sources = base_sources + (tail_groups(s.shard, after) ? 1u : 0u);
        std::set<Shape> shapes;
        for (uint32_t r = 0; leaf.select && r < rounds; ++r) {
            if (!round_quads(s.q_block, r).empty()) {
                shapes.insert(shape_of(s.shard, s.q_block, r));
            }
        }
        TtDsv41ScanJob &k = s.k;
        k.kind = TT_EP32_KIND_DSV41_SCAN;
        k.passes = 1u;
        k.spans = spans;
        for (uint32_t c = 0; c < bh_dram_channels; ++c) {
            k.coord[c] = dram_endpoint(c, uint32_t(m % TT_BH_DRAM_ENDPOINTS)).coord;
        }
        // From the input area: the key block, or the pages its groups lie on and the kernel's ring; the tail's groups;
        // the segments' slots; the select's areas in the order decode's index bench lays them; the kernel's D and
        // cycles.
        uint32_t at = TT_DSV41_PFS_KEYS_ADDR;
        std::vector<TtDsv41PfFill> reads;
        if (leaf.ring) {
            std::vector<uint32_t> pages;
            for (uint32_t p = 0; p < dsv41_scan_list_pages(s.first, s.groups); ++p) {
                pages.push_back(
                    dsv41_index_stripe_page(base, stripes, s.shard, s.first / TT_DSV41_INDEX_PAGE_GROUPS + p));
            }
            write_tile_bytes(api, chip, coord, at, pages.data(), pages.size() * 4u);
            at = (at + dsv41_scan_list_bytes(s.first, s.groups) + 63u) & ~63u;
            k.ring_addr = at;
            k.ring_groups = ring_groups;
            at += ring_groups * TT_DSV41_SCAN_GROUP_BYTES;
        } else {
            for (uint32_t c = 0; c < 2u * s.groups; ++c) {
                const std::array<uint32_t, 2> from = chunk_at(s.shard, 2u * s.first + c);
                reads.push_back({k.coord[from[0]], from[1], chunk_bytes, at + c * chunk_bytes});
            }
            at += s.groups * TT_DSV41_SCAN_GROUP_BYTES;
        }
        if (reads.size() > TT_DSV41_PFS_MAX_READS) {
            throw std::runtime_error("prefill scan: a key block of " + std::to_string(reads.size()) + " reads");
        }
        s.tail_keys = at;
        at += s.tail * TT_DSV41_SCAN_GROUP_BYTES;
        s.scores = at;
        at += segments * s.groups * slot_bytes;
        s.tail_scores = at;
        at += segments * s.tail * slot_bytes;
        std::vector<uint32_t> owns(TT_DSV41_SELECT_COLLECTS, TT_DSV41_PFS_NOT_OWNED);
        if (leaf.select) {
            const uint32_t rows = segments * kept, items = rows * parts(s),
                           pairs = segments * (dsv41_select_pairs(s.groups) + dsv41_select_pairs(s.tail));
            const auto zeroed = [&](uint32_t bytes) {
                s.zeros.push_back({at, bytes});
                at += bytes;
            };
            const auto table = [&](size_t bytes) {
                const uint32_t addr = at;
                at = (at + uint32_t(bytes) + 15u) & ~15u;
                return addr;
            };
            k.staged_addr = at;
            at += TT_DSV41_SELECT_LINES + pairs * kept * dsv41_select_staged_bytes(key_kind, false);
            k.taus_addr = at;
            zeroed(16u * items);
            // A row's survivors of a shard are TT_DSV41_SELECT_SHARD_SURVIVORS at most over its segments. A launch's
            // scanner cuts each part's run of a segment row (dsv41_select_run_room) and holds whatever they stage:
            // its key block's rows' and its tail's.
            k.survivors_addr = at;
            k.region_keep = TT_DSV41_SELECT_SHARD_SURVIVORS;
            const auto run_room = [&](uint32_t held) { return held ? dsv41_select_run_room(k.region_keep, held) : 0u; };
            k.pool_survivors =
                dsv41_pool_word(feed != nullptr ? TT_DSV41_SELECT_PARTS * rows * (run_room(s.groups) + run_room(s.tail))
                                                : dsv41_select_pool_room(TT_DSV41_SELECT_SHARD_SURVIVORS * rows));
            at += dsv41_select_pool_bytes(k.pool_survivors);
            k.row_lines_addr = at;
            zeroed(items * TT_DSV41_SELECT_ROW_LINES_BYTES);
            k.scratch_addr = at;
            at += TT_DSV41_SELECT_SCRATCH_BYTES;
            // A row's collect of the shard on the scanner of its busy blocks' (4 segment + row)'th in turn: a quad's
            // four on its scanners with a segment, a scanner's in segment order, so a round's are a prefix.
            for (uint32_t t = 0; t < segments; ++t) {
                for (uint32_t r = 0; r < kept; ++r) {
                    if (busy[(t * kept + r) % busy.size()] == s.block) {
                        s.collects.push_back({t, r});
                    }
                }
            }
            if (s.collects.size() > TT_DSV41_SELECT_COLLECTS || s.collects.size() * sources > TT_DSV41_SELECT_SOURCES) {
                throw std::runtime_error("prefill scan: a scanner's collects or their sources pass the select's");
            }
            for (const Shape &shape : shapes) {
                const uint32_t sends = table(shape[0] * parts(s) * kept * sizeof(TtDsv41SelectSend));
                s.tables[shape] = {sends, table(s.collects.size() * sizeof(TtDsv41ScanCollect))};
            }
            for (size_t c = 0; c < s.collects.size(); ++c) {
                Collect &plan = collect_of(s.shard, s.q_block, s.collects[c][0], s.collects[c][1]);
                plan.member = m;
                plan.at = {};
                // Its row among its round's, by q block and segment: what a room passed is named by.
                plan.at.row = uint16_t((s.q_block * segments + s.collects[c][0]) * kept + s.collects[c][1]);
                plan.at.sources = sources;
                for (const Shape &shape : shapes) {
                    plan.sources[shape] = table(sources * sizeof(TtDsv41SelectSource));
                }
                uint32_t slots = 0;
                for (uint32_t b = 0; b < sources; ++b) {
                    plan.slots[b] = at + slots;
                    slots += key_slot * dsv41_select_pairs(source_groups(b));
                }
                plan.counts = at + slots;
                zeroed(slots + 16u * sources);
                // The exchange's slots, the row's tau after them, the histograms' slots, then the peers and the tau
                // lines.
                plan.at.tau_addr = at;
                zeroed(TT_DSV41_SELECT_EXCHANGE_BYTES);
                plan.at.peers_addr = at;
                plan.at.shard = s.shard;
                at += shards * uint32_t(sizeof(TtDsv41SelectPeer));
                plan.at.lines_addr = at;
                plan.at.out_coord = coord;
                plan.at.out_addr = plan.at.tau_addr + 16u * s.shard;
                at += shards * uint32_t(sizeof(TtDsv41SelectPeer));
                // The collect's region: the survivors, then a flag line a source.
                plan.at.survivors_addr = at;
                at = dsv41_select_flag(plan.at, 0u);
                zeroed(16u * sources);
                if (s.shard == 0u) {
                    at = (at + 63u) & ~63u;
                    plan.at.selector_addr = at;
                    zeroed(TT_DSV41_SELECT_RESULT_BYTES);
                    owns[c] = dsv41_pfs_own(s.collects[c][0], s.collects[c][1]);
                }
            }
            if (!s.collects.empty() && (entry_keys || exact)) {
                at = (at + 15u) & ~15u;
                k.kth_addr = at;
                zeroed(TT_DSV41_SELECT_KTH_BYTES);
            }
            // A chunk collect's exact tau_s reads its chunks' rows of scores into the scanner's read area, which
            // lies where the step's swap lines do (dsv41_select_read_area). A launch's collect of any kind cuts what
            // passes its region there (dsv41_select_pull_best).
            if ((exact || feed != nullptr) && !s.collects.empty()) {
                k.swap_lines_addr = at;
                at += dsv41_select_swap_area_bytes(uint32_t(s.collects.size()), false);
            }
            k.slots_addr = at;
            k.times_addr = at + 16u;
            k.ready_addr = TT_DSV41_PFS_READY_ADDR;
            k.through = TT_DSV41_SELECT_THROUGH_TOP;
            k.emit_bytes = TT_DSV41_SWAP_EMIT_BYTES;
            at += dsv41_select_slots_times_bytes;
        }
        k.d_addr = (at + 63u) & ~63u;
        k.d_groups = 2u;
        at = k.d_addr + k.d_groups * spans * TT_DSV41_SCAN_D_SPAN_BYTES;
        k.cycles_addr = at;
        if (at + 4u > TT_EP32_OUTPUT_END) {
            throw Dsv41PfScanRoom("prefill scan: a scanner's areas end at " + std::to_string(at + 4u) +
                                  ", past the end of L1 (fewer quads a round hold fewer slots)");
        }
        write_tile_bytes(api, chip, coord, TT_DSV41_PFS_READS_ADDR, reads.data(), reads.size() * sizeof(TtDsv41PfFill));
        s.owns = owns;
        l1_most = std::max(l1_most, at + 4u);
        if (m + 1u == members.size()) {
            std::printf("prefill scan: the last scanner's L1 0x%x to 0x%x (%u groups of keys, %u of the tail, %u "
                        "segments' slots%s); the scanners' farthest end 0x%x of 0x%x, a shard cut in %u key blocks\n",
                        TT_DSV41_PFS_KEYS_ADDR, at + 4u, s.groups, s.tail, segments,
                        leaf.select ? ", the select's" : "", l1_most, TT_EP32_OUTPUT_END, key_blocks);
        }
    }
    // What this stream's scan takes in the step, where a scanner is a cell in the regions decode's member map lends
    // (dsv41_pfs_cell_lay): a cell, its shard's tail scanner and a collecting scanner (of a chip that is one shard,
    // and of a half of the chip that is two), a round of 4 quads.
    const char *cell_names[] = {"a cell", "a tail scanner", "a collecting scanner", "one of a half shard"};
    std::string cells;
    for (uint32_t which = 0; which < 4u; ++which) {
        const Dsv41PfsLay lay = dsv41_pfs_lay_of(before, which == 1u, which >= 2u, which == 3u);
        cells += std::string(which ? "; " : "") + cell_names[which] + (lay.fits ? "" : " (does not fit)");
        for (uint32_t region = 0; lay.fits && region < TT_DSV41_PFS_REGIONS; ++region) {
            cells += " " + std::to_string(lay.use[region]) + " (" + std::to_string(dsv41_pfs_room(lay, region)) + ")";
        }
    }
    std::printf("prefill scan: in the step, bytes used (left) of the window area, the low run and the high run of the "
                "member's ring by %s\n",
                cells.c_str());
    // A scanner's round: its quads' segments of its key block, then of the tail, the tails' masks, its collects (those
    // of its quads) and the tables of its shape; the gate the jobs through its last quad's.
    const auto round_of = [&](size_t m, uint32_t r) {
        const Scanner &s = scanners[m];
        const std::vector<uint32_t> mine = round_quads(s.q_block, r);
        const uint32_t tail = s.tail ? round_tail(s.shard, s.q_block, r) : 0u;
        TtDsv41PfScanRound round{};
        round.quads = uint32_t(mine.size());
        if (mine.empty()) {
            return round;
        }
        round.bases = uint16_t(s.groups ? mine.size() : 0u);
        round.tails = uint16_t(tail ? mine.size() : 0u);
        round.gate = tail ? mine.back() + 1u : 0u;
        if (leaf.select) {
            const std::array<uint32_t, 2> &tables = s.tables.at(shape_of(s.shard, s.q_block, r));
            round.sends_addr = tables[0];
            round.collects_addr = tables[1];
            round.collects = uint16_t(
                std::count_if(s.collects.begin(), s.collects.end(), [&](const auto &c) { return c[0] < mine.size(); }));
        }
        const uint32_t at = TT_DSV41_PFS_ROUNDS_ADDR + r * uint32_t(sizeof(TtDsv41PfScanRound));
        for (uint32_t t = 0; t < mine.size(); ++t) {
            round.quad[t] = uint16_t(mine[t]);
            TtDsv41ScanSegment seg{};
            seg.q_addr = dsv41_pfs_q(t);
            seg.w_addr = seg.q_addr + spans * TT_DSV41_SCAN_SPAN_BYTES;
            seg.keys_addr = TT_DSV41_PFS_KEYS_ADDR;
            seg.groups = uint16_t(s.groups);
            seg.key_kind = uint16_t(key_kind);
            seg.scores_addr = s.scores + t * s.groups * slot_bytes;
            seg.first_position = (shards * 2u * s.first + s.shard) * chunk_keys;
            seg.chunk_stride = stride;
            seg.pinned = ~0u;
            seg.held = s.groups;
            seg.first_group = s.first;
            if (round.bases) {
                round.segment[t] = seg;
            }
            if (tail == 0u) {
                continue;
            }
            TtDsv41ScanSegment &last = round.segment[round.bases + t] = seg;
            last.keys_addr = s.tail_keys;
            last.groups = uint16_t(tail);
            last.scores_addr = s.tail_scores + t * s.tail * slot_bytes;
            last.first_position = (shards * 2u * groups + s.shard) * chunk_keys;
            last.held = tail;
            last.first_group = groups;
            last.mask_addr = at + uint32_t(offsetof(TtDsv41PfScanRound, mask)) + t * uint32_t(sizeof(TtDsv41ScanMask));
            round.mask[t] = mask_of(s.shard, mine[t], tail);
        }
        return round;
    };
    const auto last_round = [&](const Scanner &s) {
        uint32_t r = rounds;
        while (r != 0u && round_quads(s.q_block, r - 1u).empty()) {
            --r;
        }
        if (r == 0u) {
            throw std::runtime_error("prefill scan: a scanner with no quad");
        }
        return r - 1u;
    };
    // Control 5: the last quad's last row of the run sees one entry fewer, on the shard that holds it.
    const uint32_t hidden = after - 1u, hidden_shard = hidden / chunk_keys % shards,
                   hidden_r = (leaf.position + leaf.rows - 1u) % kept;
    if (leaf.control == 5u && after == before) {
        throw std::runtime_error("prefill scan: control 5 needs an entry the run makes");
    }
    // The run's top pieces in the order of their flag lines: a scanner's round's from the round's `tops` on, its
    // owned rows TT_DSV41_PF_TOP_ROWS a piece in its collects' order (pf_scan_tops). Controls 9 and 10 are of the
    // first scanner that owns two results of one quad (a round holds both or neither): `swapped` the rows control 9
    // has take each other's top, a pair a round.
    std::vector<Dsv41PfTopPiece> top_pieces;
    std::vector<std::array<uint32_t, 2>> swapped;
    bool controlled = false;
    const bool unsent = feed && feed->unsent;
    const auto owned_pair = [](const std::vector<uint32_t> &owns) {
        for (uint32_t a = 0; a < owns.size(); ++a) {
            for (uint32_t b = a + 1u; owns[a] != TT_DSV41_PFS_NOT_OWNED && b < owns.size(); ++b) {
                if (owns[b] != TT_DSV41_PFS_NOT_OWNED && owns[b] >> 8 == owns[a] >> 8) {
                    return std::vector<uint32_t>{a, b};
                }
            }
        }
        return std::vector<uint32_t>{};
    };
    // A scanner's table without its last piece's results (of a round with all its quads).
    const auto without_last_piece = [](std::vector<uint32_t> owns) {
        const size_t owned =
            size_t(std::count_if(owns.begin(), owns.end(), [](uint32_t own) { return own != TT_DSV41_PFS_NOT_OWNED; }));
        size_t drop = owned % TT_DSV41_PF_TOP_ROWS ? owned % TT_DSV41_PF_TOP_ROWS : TT_DSV41_PF_TOP_ROWS;
        for (size_t c = owns.size(); c-- > 0u && drop != 0u;) {
            drop -= owns[c] != TT_DSV41_PFS_NOT_OWNED;
            owns[c] = TT_DSV41_PFS_NOT_OWNED;
        }
        return owns;
    };
    const auto owned_rows = [&](const TtDsv41PfScanRound &round, const std::vector<uint32_t> &owns) {
        std::vector<uint32_t> rows;
        for (uint32_t c = 0; c < round.collects; ++c) {
            const std::optional<uint32_t> row =
                owns[c] == TT_DSV41_PFS_NOT_OWNED ? std::nullopt : run_row(round.quad[owns[c] >> 8], owns[c] & 0xFFu);
            if (row && *row >= short_rows) {
                rows.push_back(*row);
            }
        }
        return rows;
    };
    // What of a scanner's job names other scanners' areas: its collects' peers, and a set a shape of its sends and its
    // collects with their sources. Then its rounds, the results it owns and the kernel's job.
    for (size_t m = 0; m < members.size(); ++m) {
        Scanner &s = scanners[m];
        const uint32_t coord = members[m].coord;
        // The member's tables, written with its window pointed once.
        TileRuns runs;
        for (const std::array<uint32_t, 2> &tr : s.collects) {
            Collect &c = collect_of(s.shard, s.q_block, tr[0], tr[1]);
            const Collect &owner = collect_of(0u, s.q_block, tr[0], tr[1]);
            c.at.selector = members[owner.member].coord;
            c.at.selector_addr = owner.at.selector_addr;
            std::vector<TtDsv41SelectPeer> peers, lines;
            for (uint32_t shard = 0; shard < shards; ++shard) {
                const Collect &peer = collect_of(shard, s.q_block, tr[0], tr[1]);
                peers.push_back({members[peer.member].coord, peer.at.tau_addr});
                lines.push_back({members[peer.member].coord, peer.at.tau_addr + 16u * shard});
            }
            runs.add(c.at.peers_addr, peers.data(), peers.size() * sizeof(peers[0]));
            runs.add(c.at.lines_addr, lines.data(), lines.size() * sizeof(lines[0]));
        }
        for (const auto &[shape, tables] : s.tables) {
            const uint32_t n = shape[0];
            std::vector<TtDsv41SelectSend> sends;
            for (uint32_t i = 0; i < n * parts(s) * kept; ++i) {
                const Collect &c = collect_of(s.shard, s.q_block, i / kept % n, i % kept);
                const uint32_t b = s.groups && i < n * kept
                                       ? uint32_t(std::find(based.begin(), based.end(), s.block) - based.begin())
                                       : base_sources;
                sends.push_back({members[c.member].coord, c.slots[b], c.counts + 16u * b, dsv41_select_flag(c.at, b)});
            }
            std::vector<TtDsv41ScanCollect> mine;
            for (const std::array<uint32_t, 2> &tr : s.collects) {
                if (tr[0] >= n) {
                    continue;
                }
                const Collect &c = collect_of(s.shard, s.q_block, tr[0], tr[1]);
                std::vector<TtDsv41SelectSource> from;
                for (uint32_t b = 0; b < c.at.sources; ++b) {
                    const bool tail = b == base_sources;
                    const size_t source = member_of(s.shard, s.q_block, tail ? key_blocks - 1u : based[b]);
                    const Scanner &of = scanners[source];
                    const TtDsv41ScanJob &job = of.k;
                    const uint32_t item = ((tail && base_sources ? n : 0u) + tr[0]) * kept + tr[1];
                    // For the exact tau_s: the source's segment's scores, every group of it held in L1 (no spill).
                    const uint32_t held = tail ? shape[1] : source_groups(b),
                                   scores = tail ? of.tail_scores + tr[0] * of.tail * slot_bytes
                                                 : of.scores + tr[0] * of.groups * slot_bytes;
                    from.push_back(
                        {c.slots[b], c.counts + 16u * b, uint16_t(held), uint16_t(key_kind), members[source].coord,
                         job.taus_addr + 16u * item, job.survivors_addr,
                         job.row_lines_addr + item * TT_DSV41_SELECT_ROW_LINES_BYTES + TT_DSV41_SELECT_ROW_PULLED_AT,
                         exact ? scores : 0u, 0u, 0u, uint16_t(exact ? held : 0u), 0u, uint8_t(exact ? tr[1] : 0u)});
                }
                runs.add(c.sources.at(shape), from.data(), from.size() * sizeof(from[0]));
                mine.push_back(c.at);
                mine.back().sources_addr = c.sources.at(shape);
            }
            runs.add(tables[0], sends.data(), sends.size() * sizeof(TtDsv41SelectSend));
            runs.add(tables[1], mine.data(), mine.size() * sizeof(TtDsv41ScanCollect));
        }
        // `given`: the table the scanner is given; `expected`: the one the launch's pieces are counted by.
        const std::vector<uint32_t> pair = controlled ? std::vector<uint32_t>{} : owned_pair(s.owns);
        const bool control = (leaf.control >= 9u || unsent) && !pair.empty();
        controlled = controlled || control;
        std::vector<uint32_t> given = control && (leaf.control == 10u || unsent) ? without_last_piece(s.owns) : s.owns;
        if (control && leaf.control == 9u) {
            std::swap(given[pair[0]], given[pair[1]]);
        }
        const std::vector<uint32_t> &expected = leaf.control == 10u || unsent ? s.owns : given;
        std::vector<TtDsv41PfScanRound> table(rounds);
        for (uint32_t r = 0; r < rounds; ++r) {
            table[r] = round_of(m, r);
            const std::vector<uint32_t> rows = homed ? owned_rows(table[r], expected) : std::vector<uint32_t>{};
            table[r].tops = uint16_t(top_pieces.size());
            for (size_t i = 0; i < rows.size(); i += TT_DSV41_PF_TOP_ROWS) {
                top_pieces.push_back(
                    {worker_name(chip, coord),
                     r,
                     {rows.begin() + i, rows.begin() + std::min<size_t>(i + TT_DSV41_PF_TOP_ROWS, rows.size())},
                     own_place});
            }
            const std::vector<uint32_t> plain = control && leaf.control == 9u ? owned_rows(table[r], s.owns) : rows;
            for (size_t i = 0; i < rows.size(); ++i) {
                if (rows[i] != plain[i]) {
                    swapped.push_back({rows[i], plain[i]});
                }
            }
            table[r].gate = leaf.control == 6u ? 0u : table[r].gate;
            const bool hides = leaf.control == 5u && s.tail && s.shard == hidden_shard && table[r].quads != 0u &&
                               table[r].quad[table[r].quads - 1u] == quads - 1u;
            if (hides) {
                table[r].mask[table[r].quads - 1u].hi[hidden_r] -= 1u;
            }
            if (leaf.control == 7u && r == failed_round) {
                table[r].segment[0].scores_addr += 4u;
            }
        }
        runs.add(TT_DSV41_PFS_ROUNDS_ADDR, table.data(), table.size() * sizeof(table[0]));
        runs.add(TT_DSV41_PFS_OWNS_ADDR, given.data(), given.size() * 4u);
        runs.add(TT_DSV41_PFS_KERNEL_ADDR, &s.k, sizeof(s.k));
        write_tile_runs(api, chip, coord, runs);
    }
    // A launch's scan's selecting sets take the lines of their parity (dsv41_pf_top_lines).
    const size_t line_sets = feed ? std::min<size_t>(feed->users.size(), 2u) : 1u;
    if (line_sets * top_pieces.size() + TT_DSV41_PFS_TOP_PIECES > TT_DSV41_PF_TOP_PIECES) {
        throw std::runtime_error("prefill scan: the run's " + std::to_string(top_pieces.size()) +
                                 " top pieces pass the dealer's " + std::to_string(TT_DSV41_PF_TOP_PIECES) +
                                 " flag lines, less a scanner's round's");
    }
    if ((leaf.control >= 9u || unsent) && !controlled) {
        throw std::runtime_error("prefill scan: controls 9 and 10 are of a scanner that owns two results of a quad");
    }
    // The holder's chunks, each read from index K and written back.
    std::vector<TtDsv41PfFill> hold_reads;
    for (uint32_t i = 0; leaf.select && i < shards * tail_chunks; ++i) {
        const std::array<uint32_t, 2> from = chunk_at(i / tail_chunks, 2u * groups + i % tail_chunks);
        hold_reads.push_back({dram_endpoint(from[0], leaf.compressors % TT_BH_DRAM_ENDPOINTS).coord, from[1],
                              chunk_bytes, TT_DSV41_PFH_TAIL_ADDR + i * chunk_bytes});
    }
    // A launch's scan: the holder's reads on its tile, and the plan its launches load: the holder's job, the
    // scanners' and the chunks the launch must leave in index K.
    if (feed) {
        if (!dsv41_pf_hold_flagged_ok(leaf.position, leaf.rows, leaf.ratio)) {
            throw std::runtime_error("prefill scan: a launch's scan's holder counts its jobs by their flags: " +
                                     std::to_string(dsv41_pf_jobs(leaf.position, leaf.rows)) + " jobs, past its " +
                                     std::to_string(TT_DSV41_PF_DEAL_JOBS) + " flag lines");
        }
        dsv41_pf_require_dealer_tile({false, quads, true});
        write_tile_bytes(api, chip, holder, TT_DSV41_PFH_READS_ADDR, hold_reads.data(),
                         hold_reads.size() * sizeof(TtDsv41PfFill));
        const uint32_t sets = uint32_t(feed->users.size());
        feed->plan = {chip,
                      {},
                      top_pieces,
                      sets,
                      step_rounds,
                      feed->step_rows,
                      holder,
                      TtDsv41PfHoldJob{0u, 0u, TT_EP32_KIND_DSV41_PF_HOLD, leaf.rows, leaf.position, leaf.ratio, 0u, 0u,
                                       shards, 2u * groups, tail_chunks},
                      {}};
        for (uint32_t i = 0; i < hold_reads.size(); ++i) {
            const uint32_t s = i / tail_chunks, k = 2u * groups + i % tail_chunks;
            const std::array<uint32_t, 2> at = chunk_at(s, k);
            const bool stays = left && (k * shards + s) * chunk_keys < before;
            feed->plan.chunks.push_back({at[0], at[1], tail_after[s][i % tail_chunks],
                                         stays ? std::vector<uint8_t>{} : tail_before[s][i % tail_chunks]});
        }
        // The quads' q are the launch's own: every selecting set's quads' slots, with what its chains' index pieces
        // must leave there; nothing where the quad is given by its count alone (a maker's, which compares none).
        for (uint32_t i = 0; i < sets * quads; ++i) {
            const uint32_t k = i / quads, u = i % quads;
            const Dsv41ScanUser &user = feed->users[k][u];
            feed->plan.slots.push_back({u % uint32_t(bh_dram_channels), dsv41_pf_scan_q_dram(k, u),
                                        user.q.empty() && user.w.empty() ? std::vector<uint8_t>{} : user_block(user)});
        }
        for (size_t m = 0; m < members.size(); ++m) {
            const Scanner &s = scanners[m];
            if (parts(s) == 0u) {
                continue;
            }
            feed->plan.tiles.push_back({members[m].coord, s.zeros,
                                        TtDsv41PfScanJob{0u,
                                                         0u,
                                                         TT_EP32_KIND_DSV41_PF_SCAN,
                                                         rounds,
                                                         2u * s.groups,
                                                         q_dram,
                                                         leaf.position,
                                                         leaf.rows,
                                                         holder,
                                                         TT_DSV41_PFH_TAIL_ADDR + s.shard * tail_chunks * chunk_bytes,
                                                         short_rows,
                                                         homed->place,
                                                         0u,
                                                         sets,
                                                         step_rounds,
                                                         feed->step_rows,
                                                         dsv41_pf_scan_set_q,
                                                         uint32_t(top_pieces.size()),
                                                         {},
                                                         0u}});
        }
        std::printf("prefill scan: a launch's scan on chip %zu: %zu scanners, %u steps of %u rounds a selecting set "
                    "(%u sets), %zu top pieces a set to chip %zu; its holder %s places the launch's %u jobs' keys in "
                    "the tail's %u chunks of the chip's index K\n",
                    chip, feed->plan.tiles.size(), steps, step_rounds, sets, top_pieces.size(), home,
                    worker_name(chip, holder).c_str(), quads, shards * tail_chunks);
        return {};
    }
    const size_t checked[3] = {0u, members.size() / 2u, members.size() - 1u};
    // A scanner with a part has a job; a row of a quad past the short ones has a selection.
    const auto active = [&](size_t m) { return parts(scanners[m]) != 0u; };
    const uint32_t scanned_rows = leaf.rows - short_rows;
    const auto scanned = [&](uint32_t row) { return row >= short_rows; };
    // The proxy's selections: each of the run's rows' TT_DSV41_SELECT_TOP positions, sorted, by decode's rule over the
    // proxy's score of every key the row sees: the whole groups', and the tail's below its edge.
    std::vector<std::vector<uint32_t>> selected(leaf.rows);
    // read_cells[u]: the most cells a collect of quad u's rows reads for its exact tau_s (dsv41_step_read_cells of a
    // shard's chunk rows' keys as the scanners hold them: the tail's under the round's mask), and its area's cells.
    std::vector<std::array<uint32_t, 2>> read_cells(quads, {0u, 1u});
    const auto proxy_begin = std::chrono::steady_clock::now();
    host_parallel(leaf.select ? quads : 0u, [&](size_t u) {
        if (u < short_quads) {
            return;
        }
        const uint32_t at = uint32_t(u) - short_quads, round = at / round_size, q = at % q_blocks,
                       segment = at % round_size / q_blocks, round_segments = uint32_t(round_quads(q, round).size());
        std::array<std::vector<Dsv41SelectEntry>, kept> entries;
        for (uint32_t shard = 0; shard < shards; ++shard) {
            const uint32_t tail = round_tail(shard, q, round);
            std::array<std::vector<uint32_t>, kept> tops, seconds;
            for (uint32_t g = 0; exact && g < groups + tail; ++g) {
                std::vector<uint32_t> held = dsv41_scan_group_expected(
                    users[u], spans, keys[shard].data() + g * TT_DSV41_SCAN_GROUP_BYTES, false);
                const TtDsv41ScanMask mask = g < groups ? TtDsv41ScanMask{} : mask_of(shard, uint32_t(u), tail);
                if (g >= groups && g - groups + mask.groups >= tail) {
                    dsv41_scan_mask_group([&](uint32_t r) { return &held[dsv41_scan_slot_row(kept, r) / 4u]; }, mask,
                                          kept, (shards * 2u * g + shard) * chunk_keys, stride, false);
                }
                for (uint32_t i = 0; i < 2u * kept; ++i) {
                    const uint32_t r = i / 2u, c = i % 2u;
                    tops[r].push_back(
                        dsv41_chunk_key(held[dsv41_scan_slot_row(kept, TT_DSV41_SCAN_TOP_ROW + r) / 4u + c]));
                    seconds[r].push_back(
                        dsv41_chunk_key(held[dsv41_scan_slot_row(kept, TT_DSV41_SCAN_SECOND_ROW + r) / 4u + c]));
                }
            }
            for (uint32_t r = 0; exact && r < kept; ++r) {
                const Scanner &collector = scanners[collect_of(shard, q, segment, r).member];
                const uint32_t reads = dsv41_step_read_cells(tops[r], seconds[r], key_kind, false).cells,
                               room = dsv41_select_read_cells(
                                   uint32_t(std::count_if(collector.collects.begin(), collector.collects.end(),
                                                          [&](const auto &c) { return c[0] < round_segments; })),
                                   false);
                if (uint64_t(reads) * read_cells[u][1] >= uint64_t(read_cells[u][0]) * room) {
                    read_cells[u] = {reads, room};
                }
            }
            for (uint32_t g = 0; g < groups + tail_groups(shard, after); ++g) {
                const std::vector<uint32_t> slot = dsv41_scan_group_expected(
                    users[u], spans, keys[shard].data() + g * TT_DSV41_SCAN_GROUP_BYTES, false);
                for (uint32_t f = 0; f < TT_DSV41_SCAN_FACES; ++f) {
                    const uint32_t position =
                        (shards * (2u * g + f / TT_DSV41_INDEX_CHUNK_TILES) + shard) * chunk_keys +
                        f % TT_DSV41_INDEX_CHUNK_TILES * TT_MVMUL_TILE_DIM;
                    for (uint32_t r = 0; r < kept; ++r) {
                        const uint32_t *row = slot.data() + dsv41_scan_slot_row(kept, f * 8u + r) / 4u,
                                       edge = seen(quad_position(uint32_t(u)) + r);
                        for (uint32_t e = 0; e < TT_MVMUL_TILE_DIM && position + e < edge; ++e) {
                            entries[r].push_back({position + e, dsv41_order_key(row[e])});
                        }
                    }
                }
            }
        }
        for (uint32_t r = 0; r < kept; ++r) {
            if (const std::optional<uint32_t> row = run_row(uint32_t(u), r); row && scanned(*row)) {
                selected[*row] = dsv41_select_top(entries[r]);
                std::sort(selected[*row].begin(), selected[*row].end());
            }
        }
    });
    const double proxy_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - proxy_begin).count();
    // Whether a row's scores depend on its slot in its quad (decode gives a row the slot of its place in its user's
    // step): the first quad with its rows turned one slot on, against itself, over a shard's first groups.
    Dsv41ScanUser turned{users[0].q, std::vector<uint16_t>(users[0].w.size(), 0u)};
    for (uint32_t i = 0; i < TT_DSV41_INDEX_HEADS * kept; ++i) {
        const uint32_t h = i / kept, r = i % kept, to = (r + 1u) % kept, from_pair = dsv41_index_pair(kept, h, r),
                       to_pair = dsv41_index_pair(kept, h, to);
        for (uint32_t c = 0; c < TT_DSV41_INDEX_CHUNKS; ++c) {
            turned.q[dsv41_scan_q_exp_at(to_pair, c)] = users[0].q[dsv41_scan_q_exp_at(from_pair, c)];
            std::copy_n(users[0].q.begin() + dsv41_scan_q_datums_at(from_pair, c), TT_MVMUL_TILE_DIM / 2u,
                        turned.q.begin() + dsv41_scan_q_datums_at(to_pair, c));
        }
        turned.w[dsv41_scan_w_at(to_pair, to)] = users[0].w[dsv41_scan_w_at(from_pair, r)];
    }
    uint32_t slot_scores = 0, slot_differ = 0;
    for (uint32_t g = 0; g < std::min(groups, 8u); ++g) {
        const uint8_t *group = keys[0].data() + g * TT_DSV41_SCAN_GROUP_BYTES;
        const std::vector<uint32_t> as = dsv41_scan_group_expected(users[0], spans, group, false),
                                    on = dsv41_scan_group_expected(turned, spans, group, false);
        for (uint32_t f = 0; f < TT_DSV41_SCAN_FACES; ++f) {
            for (uint32_t r = 0; r < kept; ++r) {
                const uint32_t *a = as.data() + dsv41_scan_slot_row(kept, f * 8u + r) / 4u,
                               *b = on.data() + dsv41_scan_slot_row(kept, f * 8u + (r + 1u) % kept) / 4u;
                for (uint32_t e = 0; e < TT_MVMUL_TILE_DIM; ++e) {
                    ++slot_scores;
                    slot_differ += a[e] != b[e];
                }
            }
        }
    }
    std::printf("prefill scan: a row's scores in the next slot of its quad (the proxy's, %u scores): %u differ\n",
                slot_scores, slot_differ);
    // The controls: on the middle checked member, its first group's key or its last round's first quad's q; one head
    // of the run's first row's q in every dim chunk, its exponent raised; and the kv of the row that completes the
    // run's last entry, in its job's block.
    if (leaf.control == 1u) {
        const Scanner &s = scanners[checked[1]];
        std::vector<uint8_t> chunk(keys[s.shard].begin() + 2u * s.first * chunk_bytes,
                                   keys[s.shard].begin() + (2u * s.first + 1u) * chunk_bytes);
        chunk.back() ^= 0x10u;
        write_chunk(s.shard, 2u * s.first, chunk.data());
    }
    if (leaf.control == 2u) {
        const Scanner &s = scanners[checked[1]];
        const uint32_t u = round_quads(s.q_block, last_round(s)).front();
        std::vector<uint8_t> block = q_block(u);
        block[TT_DSV41_INDEX_CHUNKS * TT_DSV41_SCAN_PAIRS] ^= 0x10u;
        write_q(u, block);
    }
    // Control 3's row: the run's first, or past short quads the middle scanned quad's first (a row that sees few
    // more entries than it selects keeps its selection under most changes of q).
    const uint32_t control_quad = short_rows ? short_quads + (quads - short_quads) / 2u : 0u,
                   control_r = short_rows ? 0u : leaf.position % kept;
    if (leaf.control == 3u) {
        if (rounds < 2u) {
            throw std::runtime_error("prefill scan: control 3 is of a round before the last, whose slots are checked");
        }
        std::vector<uint8_t> block = q_block(control_quad);
        for (uint32_t c = 0; c < TT_DSV41_INDEX_CHUNKS; ++c) {
            block[dsv41_scan_q_exp_at(dsv41_index_pair(kept, 0u, control_r), c)] += 1u;
        }
        write_q(control_quad, block);
    }
    std::vector<std::vector<uint8_t>> blocks = made.blocks;
    if (leaf.control == 4u) {
        const uint32_t p = (after - 1u) * leaf.ratio + leaf.ratio - 1u, j = p / kept - leaf.position / kept;
        if (after == before || p < leaf.position) {
            throw std::runtime_error("prefill scan: control 4 needs an entry the run's own rows complete");
        }
        dsv41_pf_raise_exponent(
            &blocks[j][(p - dsv41_pf_job_rows(leaf.position, leaf.rows, j).first) * TT_DSV41_COMPRESS_ROW_BYTES]);
    }
    // The compressors and the holder: the kernel's jobs (no cache tile is written: the members scan), the jobs'
    // blocks, the pages their main KV writes take, and the holder's chunks.
    std::vector<uint32_t> cache;
    for (const Dsv41Member &m : members) {
        cache.push_back(m.coord);
    }
    if (leaf.select) {
        dsv41_pf_write_compressors(api, chip, compressors, made, cache, dsv41_pf_write_kv(api, chip, 0u, made.end()));
        dsv41_pf_write_blocks(api, chip, block_dram, blocks);
        write_tile_bytes(api, chip, holder, TT_DSV41_PFH_READS_ADDR, hold_reads.data(),
                         hold_reads.size() * sizeof(TtDsv41PfFill));
    }
    const uint32_t jobs = leaf.select ? quads : 0u, stall_job = leaf.stall_us > 0.0 ? jobs - 1u : jobs;
    dsv41_pf_require_dealer_tile({false, jobs, leaf.select != 0u});
    // `failed`: the scanners whose job failed its check (control 7's alone: any other launch's failure is an error).
    struct Launch {
        std::vector<std::array<uint32_t, TT_DSV41_PFS_STATS>> stats;
        std::array<uint32_t, TT_DSV41_PFH_STATS> hold;
        std::vector<std::array<uint32_t, TT_DSV41_PFC_STATS>> compress;
        uint32_t failed;
        // Under tops: the pieces its links carried.
        Dsv41LinkPieces links;
    };
    std::vector<uint32_t> scan_tiles;
    for (size_t m = 0; m < members.size(); ++m) {
        if (active(m)) {
            scan_tiles.push_back(members[m].coord);
        }
    }
    // A scanner that passed a room of its select fails by the room's name, as does the launch one leaves unfinished
    // (a failed round's peers wait on its lines).
    const auto room_error = [&](uint32_t nonce) {
        const std::string room = dsv41_pf_room_passed(api, chip, scan_tiles, nonce);
        if (!room.empty()) {
            throw std::runtime_error("prefill scan: " + std::string(leaf.control == 8u ? "control 8: " : "") + room +
                                     (leaf.control == 8u ? ", on its chunk keys' tau_s, as it must" : ""));
        }
    };
    // One launch: the tail's chunks in index K as before the run, nothing made, the select's lines zero; the holder's,
    // the compressors' and every scanner's job. Under tops, first the step's links under the launch's nonce, every
    // chip's hubs on the prefill image, the home chip's flag lines zero and each scanner's sender's descriptor (the
    // chip, the places and its pumps of the nonce); once the scanners are done the launch waits for the pieces' flags
    // and stops the links.
    const auto launch = [&] {
        const uint32_t nonce = ep32_nonce();
        std::vector<uint32_t> coords;
        Dsv41Links links;
        std::vector<std::vector<uint32_t>> hubs(homed ? homed->step.chips.size() : 0u);
        TtDsv41MoeJob sender{};
        if (homed) {
            links = plan_dsv41_links(homed->step, homed->ports, nonce);
            host_parallel(hubs.size(), [&](size_t c) {
                hubs[c] = load_dsv41_hubs(api, homed->step, links, c, dsv41_pf_tops_users, dsv41_prefill_image());
            });
            const std::vector<uint8_t> unflagged(top_pieces.size() * 16u, 0u);
            write_tile_bytes(api, home, homed->step.chips[home].owners[TT_DSV41_DEALER], TT_DSV41_PF_DEAL_TOPS_ADDR,
                             unflagged.data(), unflagged.size());
            sender.chip = uint32_t(chip);
            std::copy(homed->step.places.begin(), homed->step.places.end(), sender.places);
            std::copy(homed->step.block_chips.begin(), homed->step.block_chips.end(), sender.block_chips);
            sender.pumps = dsv41_pumps(homed->step, chip, nonce);
        }
        for (uint32_t i = 0; i < hold_reads.size(); ++i) {
            write_chunk(i / tail_chunks, 2u * groups + i % tail_chunks,
                        tail_before[i / tail_chunks][i % tail_chunks].data());
        }
        if (leaf.select) {
            dsv41_pf_write_unmade(api, chip, holder, made.ring, jobs);
            load_ep32_job(api, chip, holder,
                          TtDsv41PfHoldJob{nonce, 0u, TT_EP32_KIND_DSV41_PF_HOLD, leaf.rows, leaf.position, leaf.ratio,
                                           leaf.compressors, 0u, shards, 2u * groups, tail_chunks});
            dsv41_pf_load_compressors(api, chip, compressors,
                                      TtDsv41PfCompressJob{nonce, 0u, TT_EP32_KIND_DSV41_PF_COMPRESS, 0u,
                                                           leaf.compressors, leaf.rows, leaf.position, block_dram, 0u,
                                                           holder, stall_job, uint32_t(leaf.stall_us * mhz), 0u});
            coords.push_back(holder);
            coords.insert(coords.end(), compressors.begin(), compressors.end());
        }
        for (size_t m = 0; m < members.size(); ++m) {
            if (!active(m)) {
                continue;
            }
            const Scanner &s = scanners[m];
            for (const auto &[at, bytes] : s.zeros) {
                const std::vector<uint8_t> zeros(bytes, 0u);
                write_tile_bytes(api, chip, members[m].coord, at, zeros.data(), zeros.size());
            }
            if (homed) {
                write_tile_bytes(api, chip, members[m].coord, TT_DSV41_PFS_SENDER_ADDR, &sender, sizeof(sender));
            }
            load_ep32_job(api, chip, members[m].coord,
                          TtDsv41PfScanJob{nonce,
                                           0u,
                                           TT_EP32_KIND_DSV41_PF_SCAN,
                                           rounds,
                                           leaf.ring ? 0u : 2u * s.groups,
                                           q_dram,
                                           leaf.position,
                                           leaf.rows,
                                           holder,
                                           TT_DSV41_PFH_TAIL_ADDR + s.shard * tail_chunks * chunk_bytes,
                                           short_rows,
                                           homed ? homed->place : TT_DSV41_BLOCK_CHIPS,
                                           0u,
                                           0u,
                                           0u,
                                           0u,
                                           0u,
                                           0u,
                                           {},
                                           0u});
            coords.push_back(members[m].coord);
        }
        if (homed) {
            // A chip starts by its first worker's clock: the scanners' chip its jobs and then its hubs, any other
            // its hubs.
            std::vector<std::vector<uint32_t>> first = hubs, rest(hubs.size());
            first[chip] = coords;
            rest[chip] = hubs[chip];
            (void)start_dsv41_launch(api, homed->step, links, first, rest, "prefill scan");
        } else {
            start_ep32_jobs(api, chip, coords,
                            wall_clock_at(api, chip, coords.front(), mhz,
                                          std::chrono::steady_clock::now() + std::chrono::milliseconds(20)));
        }
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        Launch launched{std::vector<std::array<uint32_t, TT_DSV41_PFS_STATS>>(members.size()),
                        {},
                        std::vector<std::array<uint32_t, TT_DSV41_PFC_STATS>>(compressors.size()),
                        0u,
                        {}};
        // The compressors first: the holder waits on their counts, so one that failed is named, not the holder.
        for (size_t c = 0; c < compressors.size(); ++c) {
            (void)finish_ep32_job(api, chip, compressors[c], nonce, deadline, "prefill scan's compressor");
            read_tile_bytes(api, chip, compressors[c], TT_DSV41_PFC_STATS_ADDR, launched.compress[c].data(),
                            sizeof(launched.compress[c]));
        }
        if (leaf.select) {
            (void)finish_ep32_job(api, chip, holder, nonce, deadline, "prefill scan's holder");
            read_tile_bytes(api, chip, holder, TT_DSV41_PFH_STATS_ADDR, launched.hold.data(), sizeof(launched.hold));
        }
        for (size_t m = 0; m < members.size(); ++m) {
            if (!active(m)) {
                continue;
            }
            TtEp32Result result{};
            if (!poll_result(api, chip, members[m].coord, TT_EP32_RESULT_ADDR, nonce, result, deadline)) {
                room_error(nonce);
                throw std::runtime_error("prefill scan: " + worker_name(chip, members[m].coord) + " did not finish");
            }
            hold_ep32_worker(api, chip, members[m].coord);
            const bool failed = leaf.control == 7u && result.error == TT_EP32_ERROR_JOB;
            if (!failed) {
                room_error(nonce);
                check_ep32_result(chip, members[m].coord, result);
            }
            launched.failed += failed;
            read_tile_bytes(api, chip, members[m].coord, TT_DSV41_PFS_STATS_ADDR, launched.stats[m].data(),
                            sizeof(launched.stats[m]));
        }
        if (!homed) {
            return launched;
        }
        const std::string lacking = dsv41_pf_tops_wait(api, homed->step, home, top_pieces, nonce, 2.0);
        if (!lacking.empty()) {
            throw std::runtime_error("prefill scan: " + std::string(leaf.control == 10u ? "control 10: " : "") +
                                     lacking + (leaf.control == 10u ? ", as it must" : ""));
        }
        launched.links = stop_dsv41_links(api, homed->step, hubs, nonce,
                                          std::chrono::steady_clock::now() + std::chrono::seconds(2), "prefill scan");
        return launched;
    };
    // The rows whose selections in their tasks in DRAM are not the proxy's, as sets; the positions land in the
    // result's order.
    const auto zero_tasks = [&] {
        const std::vector<uint8_t> zeros(TT_DSV41_PF_UNIT_KEYS * 4u, 0u);
        for (uint32_t row = 0; leaf.select && row < leaf.rows; ++row) {
            for (uint32_t u = 1u; scanned(row) && u < units; ++u) {
                write_tile_bytes(api, home, dram_endpoint(dsv41_pf_task_channel(row), 0u).coord,
                                 dsv41_pf_task_dram(row, u) + offsetof(TtDsv41PfTask, positions), zeros.data(),
                                 zeros.size());
            }
        }
    };
    const auto row_positions = [&](uint32_t row) {
        std::vector<uint32_t> got(TT_DSV41_SELECT_TOP);
        for (uint32_t u = 1u; u < units; ++u) {
            read_tile_bytes(api, home, dram_endpoint(dsv41_pf_task_channel(row), 0u).coord,
                            dsv41_pf_task_dram(row, u) + offsetof(TtDsv41PfTask, positions),
                            got.data() + dsv41_unit_first(u), dsv41_unit_keys(TT_DSV41_PF_ROW_KEYS, u) * 4u);
        }
        return got;
    };
    const auto rows_differ = [&] {
        std::vector<uint32_t> differ;
        uint64_t pieces = 0;
        for (uint32_t row = 0; leaf.select && row < leaf.rows; ++row) {
            if (!scanned(row)) {
                continue;
            }
            std::vector<uint32_t> got = row_positions(row);
            for (uint32_t i = 0; i < got.size(); ++i) {
                pieces += i == 0u || got[i] != got[i - 1u] + 1u;
            }
            std::sort(got.begin(), got.end());
            if (got != selected[row]) {
                differ.push_back(row);
            }
        }
        return std::pair<std::vector<uint32_t>, double>(differ, double(pieces) / scanned_rows);
    };
    // The tail's chunks in index K that are not the proxy's after the run.
    const auto tail_differs = [&] {
        uint32_t differ = 0;
        for (uint32_t i = 0; i < hold_reads.size(); ++i) {
            const std::array<uint32_t, 2> at = chunk_at(i / tail_chunks, 2u * groups + i % tail_chunks);
            std::vector<uint8_t> got(chunk_bytes);
            read_tile_bytes(api, chip, dram_endpoint(at[0], 0u).coord, at[1], got.data(), got.size());
            differ += got != tail_after[i / tail_chunks][i % tail_chunks];
        }
        return differ;
    };
    // The check: three members' last round, every segment's first and last group's slot against the proxy's; every
    // tail scanner's last round's tail slots, masked as the kernel masks them; the tail's chunks in index K; then
    // every row's selection.
    zero_tasks();
    const uint32_t failed = launch().failed;
    // What each scanner's last round's select used of its rooms, which no tau bounds: the fullest filter pool (its
    // rows' survivors of both parts, padding included) and the fullest collect's region (a row's of a shard).
    static_assert(TT_DSV41_SELECT_PARTS == 2u);
    uint32_t pool_most = 0, region_most = 0;
    for (size_t m = 0; leaf.select && leaf.control != 7u && m < members.size(); ++m) {
        if (!active(m)) {
            continue;
        }
        const Scanner &s = scanners[m];
        const TtDsv41PfScanRound round = round_of(m, last_round(s));
        std::vector<uint32_t> lines(round.quads * parts(s) * kept * TT_DSV41_SELECT_ROW_LINES_BYTES / 4u);
        read_tile_bytes(api, chip, members[m].coord, s.k.row_lines_addr, lines.data(), lines.size() * 4u);
        // Part 0's run ends at its first entry and count, part 1's begins at its first.
        for (uint32_t i = 0; i < round.quads * parts(s) * kept; ++i) {
            const uint32_t *row = lines.data() + i * TT_DSV41_SELECT_ROW_LINES_BYTES / 4u;
            pool_most = std::max(pool_most, row[0] + row[1] + s.k.pool_survivors - row[4]);
        }
        for (uint32_t c = 0; c < round.collects; ++c) {
            uint32_t line[4];
            read_tile_bytes(api, chip, members[m].coord,
                            collect_of(s.shard, s.q_block, s.collects[c][0], s.collects[c][1]).at.tau_addr +
                                16u * shards,
                            line, sizeof(line));
            region_most = std::max(region_most, line[1]);
        }
    }
    if (leaf.select && leaf.control != 7u) {
        std::printf("prefill scan: a scanner's last round's select: a filter pool holds at most %u survivors "
                    "of its %u, a collect's region %u of %u (a row's of a shard)\n",
                    pool_most, scanners.front().k.pool_survivors, region_most, TT_DSV41_SELECT_SHARD_SURVIVORS);
    }
    if (leaf.control == 7u) {
        // A run row's round, and the rows of the failed round on that hold a position (the tasks were zeroed).
        const auto round_of_row = [&](uint32_t row) {
            return ((leaf.position + row) / kept - leaf.position / kept - short_quads) / round_size;
        };
        const std::vector<uint32_t> unlike = rows_differ().first;
        const auto early =
            std::find_if(unlike.begin(), unlike.end(), [&](uint32_t row) { return round_of_row(row) < failed_round; });
        const auto written = std::count_if(unlike.begin(), unlike.end(), [&](uint32_t row) {
            const std::vector<uint32_t> got = row_positions(row);
            return std::any_of(got.begin(), got.end(), [](uint32_t position) { return position != 0u; });
        });
        const size_t scanning =
            size_t(std::count_if(scanners.begin(), scanners.end(), [&](const Scanner &s) { return parts(s) != 0u; }));
        const std::string where = "round " + std::to_string(failed_round) + " of " + std::to_string(rounds);
        if (failed != scanning) {
            throw std::runtime_error("prefill scan: control 7: " + std::to_string(failed) + " of " +
                                     std::to_string(scanning) + " scanners' jobs failed at " + where);
        }
        if (early != unlike.end()) {
            throw std::runtime_error("prefill scan: control 7: row " + std::to_string(*early) + " of a round before " +
                                     where + " does not hold the proxy's selection");
        }
        if (written != 0) {
            throw std::runtime_error("prefill scan: control 7: " + std::to_string(written) + " rows of " + where +
                                     " on have positions written after every scanner's job failed there");
        }
        throw std::runtime_error("prefill scan: control 7: every one of " + std::to_string(scanning) +
                                 " scanners' jobs failed at " + where + ", the rows before it hold the proxy's " +
                                 "selections and none of the " + std::to_string(unlike.size()) +
                                 " rows from it on has a position written, as it must");
    }
    for (size_t m : checked) {
        const Scanner &s = scanners[m];
        const std::vector<uint32_t> mine = round_quads(s.q_block, last_round(s));
        for (uint32_t t = 0; s.groups != 0u && t < mine.size(); ++t) {
            for (uint32_t g : {0u, s.groups - 1u}) {
                dsv41_check_scan_scores(
                    api, chip, members[m].coord, s.scores + (t * s.groups + g) * slot_bytes,
                    dsv41_scan_group_expected(users[mine[t]], spans,
                                              keys[s.shard].data() + (s.first + g) * TT_DSV41_SCAN_GROUP_BYTES, false),
                    "member " + std::to_string(m) + ", quad " + std::to_string(mine[t]) + ", group " +
                        std::to_string(s.first + g));
            }
        }
    }
    uint32_t tail_slots = 0;
    for (size_t m = 0; m < members.size(); ++m) {
        const Scanner &s = scanners[m];
        if (s.tail == 0u) {
            continue;
        }
        const TtDsv41PfScanRound round = round_of(m, last_round(s));
        for (uint32_t t = 0; t < round.tails; ++t) {
            const TtDsv41ScanSegment &seg = round.segment[round.bases + t];
            for (uint32_t g = 0; g < seg.groups; ++g) {
                std::vector<uint32_t> want =
                    dsv41_scan_group_expected(users[round.quad[t]], spans,
                                              keys[s.shard].data() + (groups + g) * TT_DSV41_SCAN_GROUP_BYTES, false);
                if (g + round.mask[t].groups >= seg.groups) {
                    dsv41_scan_mask_group([&](uint32_t r) { return &want[dsv41_scan_slot_row(kept, r) / 4u]; },
                                          round.mask[t], kept, seg.first_position + 2u * g * stride, stride, false);
                }
                dsv41_check_scan_scores(api, chip, members[m].coord, seg.scores_addr + g * slot_bytes, want,
                                        "member " + std::to_string(m) + ", quad " + std::to_string(round.quad[t]) +
                                            ", tail group " + std::to_string(g));
                ++tail_slots;
            }
        }
    }
    if (const uint32_t differ = tail_differs()) {
        throw std::runtime_error("prefill scan: " + std::to_string(differ) +
                                 " of the tail's chunks in index K differ " + "from the proxy's after the run");
    }
    const auto [differ, pieces] = rows_differ();
    const std::optional<uint32_t> control_row = run_row(control_quad, control_r);
    if (leaf.control == 3u && differ == std::vector<uint32_t>{control_row.value()}) {
        throw std::runtime_error("prefill scan: control 3: row " + std::to_string(*control_row) +
                                 "'s selection differs from the proxy's and no other row's, as it must");
    }
    if (leaf.control == 9u) {
        std::vector<uint32_t> swaps;
        bool others = true;
        for (const std::array<uint32_t, 2> &rows : swapped) {
            std::vector<uint32_t> got = row_positions(rows[0]);
            std::sort(got.begin(), got.end());
            others = others && got == selected[rows[1]];
            swaps.push_back(rows[0]);
        }
        std::sort(swaps.begin(), swaps.end());
        if (!swaps.empty() && others && differ == swaps) {
            throw std::runtime_error("prefill scan: control 9: " + std::to_string(swaps.size()) + " rows (rows " +
                                     std::to_string(swapped[0][0]) + " and " + std::to_string(swapped[0][1]) +
                                     " of round 0 first) hold each other's selections in their tasks and no other " +
                                     "row's differs from the proxy's, as it must");
        }
    }
    if (!differ.empty()) {
        throw std::runtime_error("prefill scan: " + std::to_string(differ.size()) + " rows' selections differ from " +
                                 "the proxy's, the first row " + std::to_string(differ.front()));
    }
    if (leaf.control != 0u) {
        throw std::runtime_error("prefill scan: control " + std::to_string(leaf.control) + " passed the compare");
    }
    if (leaf.select) {
        std::printf("prefill scan: %u rows' selections in their tasks equal decode's rule on the proxy's scores of "
                    "every key a row sees (%u before the run to %u after it, the proxy %.1f s); %.0f runs of "
                    "consecutive entries a row as they land\n"
                    "prefill scan: the tail, %u keys of the stream's and %u the run's in %u chunks a shard: %u slots "
                    "of the tail scanners' last round match the proxy's under their masks, and its chunks in index K "
                    "the proxy's after the run\n",
                    scanned_rows, before, after, proxy_s, pieces, before - shards * groups * group_keys, after - before,
                    tail_chunks, tail_slots);
    }
    if (exact) {
        const std::array<uint32_t, 2> most =
            *std::max_element(read_cells.begin(), read_cells.end(), [](const auto &a, const auto &b) {
                return uint64_t(a[0]) * b[1] < uint64_t(b[0]) * a[1];
            });
        std::printf("prefill scan: a chunk collect's exact tau_s reads at most %u cells of its area's %u (the proxy's "
                    "count over every scanned quad's rows and shards, keys %s within a chunk)\n",
                    most[0], most[1], leaf.alike ? "alike" : "unlike");
    }
    std::vector<double> run_us;
    uint64_t pairs = 0;
    for (size_t m = 0; m < members.size(); ++m) {
        for (uint32_t r = 0; r < rounds; ++r) {
            const TtDsv41PfScanRound round = round_of(m, r);
            for (uint32_t t = 0; t < uint32_t(round.bases) + round.tails; ++t) {
                pairs += round.segment[t].groups;
            }
        }
    }
    for (uint32_t run = 0; run < timed; ++run) {
        zero_tasks();
        const Launch launched = launch();
        if (!rows_differ().first.empty() || tail_differs() != 0u) {
            throw std::runtime_error("prefill scan: timed launch " + std::to_string(run) +
                                     ": a row's selection or a chunk of the tail differs from the proxy's");
        }
        // Over the scanners, or over those with a tail.
        const auto column = [&](uint32_t stat, bool tails) {
            std::vector<double> v;
            for (size_t m = 0; m < members.size(); ++m) {
                if (active(m) && (!tails || scanners[m].tail != 0u)) {
                    v.push_back(launched.stats[m][stat] / mhz);
                }
            }
            std::sort(v.begin(), v.end());
            return v.empty() ? std::vector<double>{0.0} : v;
        };
        const std::vector<double> all = column(TT_DSV41_PFS_STAT_ALL, false),
                                  in = column(TT_DSV41_PFS_STAT_KEYS, false), q = column(TT_DSV41_PFS_STAT_Q, false),
                                  scan = column(TT_DSV41_PFS_STAT_SCAN, false),
                                  dots = column(TT_DSV41_PFS_STAT_DOTS, false),
                                  out = column(TT_DSV41_PFS_STAT_OUT, false),
                                  gate = column(TT_DSV41_PFS_STAT_GATE, true),
                                  tail = column(TT_DSV41_PFS_STAT_TAIL, true);
        double tile_us = 0.0;
        for (double v : dots) {
            tile_us += v;
        }
        run_us.push_back(all.back());
        std::printf("    launch %u: slowest member %.1f us, median %.1f; keys in %.1f (slowest %.1f); a round: q in "
                    "%.2f (slowest %.2f), the kernel's job %.1f (slowest %.1f), of it the scan %.1f (slowest %.1f), "
                    "results out %.2f (slowest %.2f); %.3f us a (quad, group)\n",
                    run, all.back(), all[all.size() / 2u], in[in.size() / 2u], in.back(), q[q.size() / 2u] / rounds,
                    q.back() / rounds, scan[scan.size() / 2u] / rounds, scan.back() / rounds,
                    dots[dots.size() / 2u] / rounds, dots.back() / rounds, out[out.size() / 2u] / rounds,
                    out.back() / rounds, tile_us / double(pairs));
        // The collecting scanners' exact tau_s, a round: the kernel counts 64 cycles.
        std::vector<double> exact_read{0.0}, exact_kth{0.0};
        for (size_t m = 0; exact && m < members.size(); ++m) {
            if (!scanners[m].collects.empty()) {
                exact_read.push_back(launched.stats[m][TT_DSV41_PFS_STAT_EXACT_READ] * 64.0 / mhz / rounds);
                exact_kth.push_back(launched.stats[m][TT_DSV41_PFS_STAT_EXACT_KTH] * 64.0 / mhz / rounds);
            }
        }
        if (exact) {
            std::printf("      a collecting scanner's chunk collects' exact tau_s, a round: reading %.2f us (slowest "
                        "%.2f), on the SFPU %.2f (slowest %.2f)\n",
                        dsv41_pf_median(exact_read), *std::max_element(exact_read.begin(), exact_read.end()),
                        dsv41_pf_median(exact_kth), *std::max_element(exact_kth.begin(), exact_kth.end()));
        }
        if (homed) {
            const size_t rows =
                std::accumulate(top_pieces.begin(), top_pieces.end(), size_t(0),
                                [](size_t n, const Dsv41PfTopPiece &piece) { return n + piece.rows.size(); });
            std::printf("      the tops: %zu rows in %zu pieces from chip %zu (place %u) to chip %zu (place %u), each "
                        "flagged on its dealer; %s\n",
                        rows, top_pieces.size(), chip, own_place, home, homed->place,
                        dsv41_pf_tops_links(homed->step, launched.links, home).c_str());
        }
        if (!leaf.select) {
            continue;
        }
        double last_job = 0.0;
        for (const auto &c : launched.compress) {
            last_job = std::max(last_job, c[TT_DSV41_PFC_STAT_LAST] / mhz);
        }
        std::printf("      the tail scanners, a round: at the gate %.2f us (slowest %.2f), the tail's chunks in %.2f "
                    "(slowest %.2f); the holder: its chunks in %.1f us, placing %.1f, its last job placed at %.1f, "
                    "its chunks out %.1f; the compressors' last job counted at %.1f us\n",
                    gate[gate.size() / 2u] / rounds, gate.back() / rounds, tail[tail.size() / 2u] / rounds,
                    tail.back() / rounds, launched.hold[TT_DSV41_PFH_STAT_READ] / mhz,
                    launched.hold[TT_DSV41_PFH_STAT_PLACE] / mhz, launched.hold[TT_DSV41_PFH_STAT_LAST] / mhz,
                    launched.hold[TT_DSV41_PFH_STAT_WRITE] / mhz, last_job);
    }
    std::sort(run_us.begin(), run_us.end());
    std::printf(
        "prefill scan, %u rows from %u, ratio %u: %u groups of %u keys a shard x %u shards and a tail of %u "
        "entries, %u scanned quads in %u rounds of %u, %zu scanners (%u key blocks a shard), keys %s, %s: %.1f us a "
        "run (median of %u; %.1f to %.1f), %llu (quad, group) pairs; %zu members' last round's key block slots "
        "bit-exact\n",
        leaf.rows, leaf.position, leaf.ratio, groups, group_keys, shards,
        leaf.select ? after - shards * groups * group_keys : 0u, quads - short_quads, rounds, round_size,
        size_t(std::count_if(scanners.begin(), scanners.end(), [&](const Scanner &s) { return parts(s) != 0u; })),
        key_blocks, leaf.ring ? "by the ring" : "resident",
        leaf.select ? "the made keys and decode's select a round" : "no select", run_us[run_us.size() / 2u], timed,
        run_us.front(), run_us.back(), (unsigned long long)pairs,
        size_t(
            std::count_if(std::begin(checked), std::end(checked), [&](size_t m) { return scanners[m].groups != 0u; })));
    return {run_us[run_us.size() / 2u], run_us.front(), run_us.back()};
}

// The run from its scan: the scan leaf's launches over a run's rows (its
// compressors, holder and scanners; decode's select writes each row's selections to its tasks in DRAM), then the
// rows' leaf's launches (its compressors, dealer and members) over those tasks, in the order the selections landed
// or `sorted` by the host. A run whose rows all select every entry they see has no scan. A `scan_control` is the
// scan leaf's and a `control` the rows', each of which must fail its compare; a stall goes to the part whose control
// asks for one, else to the rows. The rows' cache is laid from cache tile `lay_tile` on, and `noc1_eighths` is the
// rows' leaf's.
//
// With `walk_to` (the walk) one stream is walked from position 0 in consecutive runs of `rows` rows to
// that position, each run on the stream as the runs before it left it (Dsv41PfWalk): the scanners read the earlier
// runs' keys from index K as their holders wrote them, the window ring of a run's first launch is the one the run
// before wrote back, and the main KV in DRAM, written by the compressors alone, is compared whole at the walk's end.
// The host lays again, from the proxy's copy: the cache tiles' L1 before a run's rows (the scan leaf's scanners are
// the same tiles; each made entry there was compared with the proxy's after the launch that made it), and what a
// launch after a run's first finds (the run is launched four times a leaf). A run a line; the first run that is not
// exact ends the walk with its error.
struct Dsv41PfRunLeaf {
    uint32_t rows, position, ratio, round_quads, compressors, teams;
    double stream_us, lead_us, stall_us;
    uint32_t sorted, scan_control, control, walk_to, lay_tile;
    std::optional<uint32_t> noc1_eighths;
};

// A run of the run bench from `position`, on the synthetic stream or a walked one: the scan's us a run (none where
// every row selects all it sees) and the rows' us a row (none of a control's run).
struct Dsv41PfRunTimes {
    std::optional<Dsv41PfTimed> scan, rows;
};
static Dsv41PfRunTimes dsv41_pf_run(TtSimApi &api, size_t chip, const Dsv41PfRunLeaf &leaf, uint32_t position,
                                    const Dsv41PfWalk *walk) {
    const bool scans = !dsv41_pf_selects_all((position + leaf.rows) / leaf.ratio);
    if (!scans && leaf.scan_control) {
        throw std::runtime_error("prefill run: a scan's control in a run with no scan (every row selects all)");
    }
    const bool scan_stall = leaf.scan_control == 6u;
    Dsv41PfRunTimes times;
    if (scans) {
        times.scan =
            dsv41_prefill_scan_bench(api, chip,
                                     {leaf.rows, position, leaf.ratio, leaf.round_quads, 0u, 1u, leaf.scan_control,
                                      leaf.compressors, scan_stall ? leaf.stall_us : 0.0, walk, 0u, nullptr});
    }
    times.rows = dsv41_prefill_bench(api, chip,
                                     {leaf.rows,
                                      position,
                                      leaf.teams,
                                      1u,
                                      3u,
                                      TT_DSV41_PF_ROW_KEYS,
                                      leaf.control,
                                      leaf.stream_us,
                                      0u,
                                      0.0,
                                      0u,
                                      0.0,
                                      true,
                                      leaf.ratio,
                                      leaf.compressors,
                                      leaf.lead_us,
                                      scan_stall ? 0.0 : leaf.stall_us,
                                      leaf.sorted ? 2u : 1u,
                                      walk,
                                      leaf.lay_tile,
                                      leaf.noc1_eighths});
    return times;
}

// A walk's run's entries, keys and compressor state joined to the walked stream.
static void dsv41_pf_walk_on(Dsv41PfWalk &walk, const Dsv41PfMade &made) {
    for (uint32_t i = 0; i < made.entries.size(); ++i) {
        walk.keys.push_back(dsv41_pf_made_key(made, i));
    }
    walk.entries.insert(walk.entries.end(), made.entries.begin(), made.entries.end());
    walk.ring.resize(made.ring_after.size() / 4u);
    std::memcpy(walk.ring.data(), made.ring_after.data(), made.ring_after.size());
    walk.norm = made.norm;
    walk.knorm = made.knorm;
    walk.wk = made.wk;
}

// The entries of a walked stream whose bytes in the main KV in DRAM are not the proxy's.
static uint32_t dsv41_pf_walk_kv_differs(TtSimApi &api, size_t chip, const Dsv41PfWalk &walk) {
    const uint32_t entries = uint32_t(walk.entries.size());
    const std::vector<uint32_t> pages = dsv41_pf_write_kv(api, chip, 0u, entries);
    uint32_t differs = 0;
    for (uint32_t e = 0; e < entries; ++e) {
        differs += dsv41_pf_kv_entry(api, chip, pages[e / TT_DSV41_KV_PAGE_ENTRIES], e) != walk.entries[e];
    }
    return differs;
}

void dsv41_prefill_run_bench(TtSimApi &api, size_t chip, const Dsv41PfRunLeaf &leaf) {
    if ((leaf.ratio != 1u && leaf.ratio != 2u) || leaf.sorted > 1u || (leaf.scan_control && leaf.control)) {
        throw std::runtime_error("prefill run: ratio 1 or 2, the selections as landed (0) or sorted (1), one "
                                 "control: the scan's or the rows'");
    }
    if (leaf.walk_to == 0u) {
        (void)dsv41_pf_run(api, chip, leaf, leaf.position, nullptr);
        return;
    }
    if (leaf.position != 0u || leaf.rows == 0u || leaf.rows % TT_DSV41_PF_JOB_ROWS || leaf.walk_to % leaf.rows ||
        leaf.sorted || leaf.scan_control || leaf.control || leaf.stall_us > 0.0) {
        throw std::runtime_error("prefill run: a walk is from position 0 in runs of whole compress jobs to a "
                                 "multiple of a run's rows, the selections as landed, with no control and no stall");
    }
    const auto begin = std::chrono::steady_clock::now();
    Dsv41PfWalk walk{leaf.walk_to / leaf.ratio, 0u, {}, {}, {}, {}, {}, {}};
    std::vector<double> row_us;
    uint32_t slow = 0;
    for (uint32_t position = 0; position < leaf.walk_to; position += leaf.rows) {
        Dsv41PfRunTimes times;
        try {
            times = dsv41_pf_run(api, chip, leaf, position, &walk);
        } catch (const std::exception &e) {
            std::printf("prefill walk, ratio %u, run from %u: not exact: %s\n", leaf.ratio, position, e.what());
            throw;
        }
        dsv41_pf_walk_on(walk, dsv41_pf_made(position, leaf.rows, leaf.ratio, &walk));
        if (!times.scan) {
            walk.unheld = uint32_t(walk.entries.size());
        }
        const Dsv41PfTimed rows = times.rows.value();
        char scan[96] = "none (every row selects all it sees)";
        if (times.scan) {
            std::snprintf(scan, sizeof(scan), "%.1f us a run (%.1f to %.1f)", times.scan->mid, times.scan->least,
                          times.scan->most);
        }
        std::printf("prefill walk, ratio %u, run from %u (%zu entries after it): the scan %s, the rows %.3f us a row "
                    "(%.3f to %.3f), exact\n",
                    leaf.ratio, position, walk.entries.size(), scan, rows.mid, rows.least, rows.most);
        std::fflush(stdout);
        row_us.push_back(rows.mid);
        slow += rows.mid > 1.0;
    }
    if (const uint32_t differs = dsv41_pf_walk_kv_differs(api, chip, walk)) {
        throw std::runtime_error("prefill walk: " + std::to_string(differs) + " of the stream's " +
                                 std::to_string(walk.entries.size()) +
                                 " entries in the main KV in DRAM are not the proxy's at the walk's end");
    }
    std::printf("prefill walk, ratio %u: %zu runs of %u rows from 0 to %u, every run exact, the stream's %zu entries "
                "in the main KV as the compressors left them the proxy's; the rows %.3f to %.3f us a row by run "
                "(medians), %u run(s) over 1.0; %.0f s\n",
                leaf.ratio, row_us.size(), leaf.rows, leaf.walk_to, walk.entries.size(),
                *std::min_element(row_us.begin(), row_us.end()), *std::max_element(row_us.begin(), row_us.end()), slow,
                std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count());
}

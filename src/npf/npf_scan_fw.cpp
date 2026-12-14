// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Next prefill's scan tile (npf.h, TtNpfScanJob): the tree's scan kernel (dsv41_fw.cpp, dsv41_scan_run) over a
// window of a prompt's index K at a time, and each row's top entries of it by the SFPU's k-th (dsv41_kth).
// Included by npf_fw.cpp.

// At least the order key of the score an indexed maximum stands for (a slot's top and unit rows: the score with its
// 5 low bits its entry's index, a denormal stored as 0).
static uint32_t npf_scan_bound(uint32_t indexed) {
    if ((indexed & 0x7F800000u) == 0u) {
        return dsv41_order_key(0x007FFFFFu);
    }
    return dsv41_order_key(int32_t(indexed) < 0 ? indexed & ~31u : indexed | 31u);
}

#include "decode/dsv41_scan_merge.h"

// A row's pool: its candidates' scores (FP32 bits, the k-th's keys) and their entries, in the entries' order, and
// the floor (an order key) every candidate to come must reach.
struct NpfScanPool {
    volatile uint32_t *scores;
    volatile uint32_t *entries;
    uint32_t count;
    uint32_t floor;
};

static void npf_scan(const volatile TtNpfScanJob &job) {
    constexpr uint32_t quad = TT_NPF_SCAN_ROWS, spans = TT_NPF_SCAN_SPANS, window = TT_NPF_SCAN_WINDOW;
    constexpr uint32_t room = TT_NPF_SCAN_POOL, top = TT_DSV41_SELECT_TOP, channels = TT_BH_DRAM_CHANNELS;
    constexpr uint32_t chunk_keys = TT_DSV41_INDEX_CHUNK_KEYS, group_keys = 2u * chunk_keys;
    constexpr uint32_t page_groups = TT_DSV41_INDEX_PAGE_GROUPS, units = TT_NPF_SCAN_UNITS;
    constexpr uint32_t slot_words = npf_scan_slot_bytes / 4u, record = TT_NPF_SELECTION_BYTES;
    // A slot's words: face f's row r from 64 f + 16 r, then a block each of the rows' chunk maxima, of the chunks'
    // second largest and of their unit maxima, row r's from 16 r.
    constexpr uint32_t face_words = dsv41_scan_block_bytes(quad) / 4u, lane = TT_MVMUL_TILE_DIM;
    constexpr uint32_t tops_at = dsv41_scan_slot_row(quad, TT_DSV41_SCAN_TOP_ROW) / 4u;
    constexpr uint32_t seconds_at = dsv41_scan_slot_row(quad, TT_DSV41_SCAN_SECOND_ROW) / 4u;
    constexpr uint32_t units_at = dsv41_scan_slot_row(quad, TT_DSV41_SCAN_UNIT_ROW) / 4u;
    static_assert(quad == dsv41_image_rows && TT_DSV41_SCAN_FACES == 4u && chunk_keys == 2u * lane && units == lane &&
                  face_words == quad * lane);
    const uint32_t local = noc_local_coord(NOC0_BASE), ratio = job.ratio;
    uint32_t at = job.work_addr;
    const auto take = [&](uint32_t bytes) {
        const uint32_t taken = at;
        at += bytes;
        return taken;
    };
    volatile TtDsv41ScanJob &k = *(volatile TtDsv41ScanJob *)take(256u);
    volatile TtDsv41ScanSegment &seg = *(volatile TtDsv41ScanSegment *)take(64u);
    volatile uint32_t *pages = (volatile uint32_t *)take(64u);
    const uint32_t segments = take(TT_NPF_SEGMENTS_BYTES), tables = take(TT_NPF_TABLES_BYTES);
    const uint32_t operands = take(TT_NPF_SCAN_Q_BYTES);
    const uint32_t ring = take(TT_DSV41_SCAN_RING_GROUPS * TT_DSV41_SCAN_GROUP_BYTES);
    const uint32_t d = take(2u * spans * TT_DSV41_SCAN_D_SPAN_BYTES);
    const volatile uint32_t *slots = (const volatile uint32_t *)take(window * npf_scan_slot_bytes);
    const uint32_t scores = take(quad * room * 4u), entries = take(quad * room * 4u);
    volatile uint32_t *keys = (volatile uint32_t *)take(TT_DSV41_KTH_KEYS * 4u);
    const volatile uint32_t *kth = (const volatile uint32_t *)take(TT_DSV41_KTH_OUT);
    const uint32_t out = take(quad * record);
    const uint32_t block_scores = take(quad * npf_scan_block_limit * 4u);
    const uint32_t block_ids = take(quad * npf_scan_block_limit * 4u);
    const uint32_t masks = take(quad * npf_scan_mask_stride);
    static_assert(npf_scan_block_limit + window * group_keys / npf_scan_block_keys <= TT_DSV41_KTH_KEYS);
    const bool planned = job.go_addr != 0u;
    if ((ratio != 1u && ratio != 2u) || (job.stores_addr | job.work_addr | job.go_addr) % 64u || job.first % quad ||
        job.rows == 0u || job.rows % quad || at - job.work_addr != npf_scan_work_bytes ||
        (planned && job.passes == 0u)) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    static_assert(group_keys * page_groups == dsv41_scan::page_keys && top == dsv41_scan::top &&
                  npf_scan_block_keys == dsv41_scan::block_keys && npf_scan_block_limit == dsv41_scan::block_limit &&
                  2u * dsv41_scan::rank <= TT_DSV41_KTH_KEYS && quad == 4u &&
                  __builtin_offsetof(TtNpfScanJob, ready) == 128u);
    const bool right = job.side == 2u;
    if (job.side && (planned || job.rows != quad || uint32_t(&job) != TT_NPF_PROGRAM_ENTRY_ADDR ||
                     job.peer == local || job.side > 2u)) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    uint32_t write_first = 0u, write_end = right ? 0u : quad;
    NpfScanPool pools[quad];
    for (uint32_t r = 0; r < quad; ++r) {
        pools[r].scores = (volatile uint32_t *)(scores + r * room * 4u);
        pools[r].entries = (volatile uint32_t *)(entries + r * room * 4u);
        pools[r].count = 0u;
        pools[r].floor = 0u;
    }
    // The kernel's job: one segment, its groups through the ring and every group's slot kept; what is a window's
    // set as it comes.
    for (uint32_t w = 0; w < 256u / 4u; ++w) {
        ((volatile uint32_t *)&k)[w] = 0u;
    }
    for (uint32_t w = 0; w < 64u / 4u; ++w) {
        ((volatile uint32_t *)&seg)[w] = 0u;
    }
    k.kind = TT_EP32_KIND_DSV41_SCAN;
    k.passes = 1u;
    k.spans = spans;
    k.segments_addr = uint32_t(&seg);
    k.segments = 1u;
    k.d_addr = d;
    k.d_groups = 2u;
    k.ring_addr = ring;
    k.ring_groups = TT_DSV41_SCAN_RING_GROUPS;
    seg.q_addr = operands;
    seg.w_addr = operands + spans * TT_DSV41_SCAN_SPAN_BYTES;
    seg.keys_addr = uint32_t(pages);
    seg.scores_addr = uint32_t(slots);
    seg.groups = 1u;
    seg.held = 1u;
    const volatile TtNpfGo &go = *(const volatile TtNpfGo *)job.go_addr;
    // The kernel's ring reads take NoC 0's first transactions, a slot each.
    for (uint32_t id = 0; id <= npf_row_id; ++id) {
        noc_clear_outstanding(NOC0_BASE, id);
    }
    const volatile TtNpfStores *stores = &npf_stores(job.stores_addr, planned, 0u);
    uint32_t waited_go = 0, reading = 0, scanning = 0, floors = 0, filtering = 0, cutting = 0, writing = 0;
    uint32_t row_keys = 0, windows = 0, lap = 0;
    const auto took = [&](uint32_t &part) {
        const uint32_t now = wall_clock();
        part += now - lap;
        lap = now;
    };
    // The k-th largest of `count` keys (FP32 bits) at `from` to `bits` bits: its order key, and at the word after
    // it minus the keys above it.
    const auto kth_of = [&](const volatile uint32_t *from, uint32_t count, uint32_t bits, uint32_t rank = TT_DSV41_SELECT_TOP) {
        settle(uint32_t(from + count) - 4u);
        dsv41_kth(uint32_t(from), count, rank, bits, false);
        pcbuf_wait_idle(1u);
        pack_dst_rows(kth_out_row, 8u, uint32_t(kth), 64u);
        FENCE(); // The packer wrote behind the data cache.
    };
    // A pool past `most` entries cut to its exact top: its scores above the k-th and the first of those at it,
    // the k-th its floor.
    const auto cut = [&](NpfScanPool &p, uint32_t most) {
        if (p.count <= most) {
            return;
        }
        kth_of(p.scores, p.count, 32u);
        const uint32_t floor = kth[0];
        uint32_t ties = top + kth[1], kept = 0;
        for (uint32_t i = 0; i < p.count; ++i) {
            const uint32_t value = p.scores[i], key = dsv41_order_key(value);
            if (key < floor || (key == floor && ties == 0u)) {
                continue;
            }
            ties -= key == floor ? 1u : 0u;
            p.scores[kept] = value;
            p.entries[kept] = p.entries[i];
            ++kept;
        }
        p.count = kept;
        p.floor = floor;
    };
    // Row r's pool's floor before a window whose first `whole` groups it sees whole: the k-th largest of its
    // scores and those groups' unit maxima, to the bits an indexed maximum keeps of its score, each an entry of its
    // own that reaches it. A pool whose scores the k-th has no room for beside the maxima is cut first.
    const auto raise = [&](NpfScanPool &p, uint32_t r, uint32_t whole) {
        if (p.count + whole * units > TT_DSV41_KTH_KEYS) {
            cut(p, top);
        }
        const uint32_t count = p.count + whole * units;
        if (whole == 0u || count < top) {
            return;
        }
        copy_words((void *)keys, p.scores, p.count * 4u);
        for (uint32_t g = 0; g < whole; ++g) {
            copy_words((void *)(keys + p.count + g * units), slots + g * slot_words + units_at + lane * r, units * 4u);
        }
        kth_of(keys, count, 32u - 5u);
        // A score next to zero has a maximum stored as 0: the floor below every such score instead.
        const uint32_t found = kth[0], floor = found >= 0x7F800000u && found < 0x80800000u ? 0x7F800000u : found;
        p.floor = floor > p.floor ? floor : p.floor;
    };
    // Whether an indexed maximum may stand for a score that reaches a floor (npf_scan_bound): one compare of the
    // words where the floor is a positive number's.
    const auto reaches = [&](uint32_t floor, uint32_t indexed) {
        return floor >= 0x80800000u ? int32_t(indexed | 31u) >= int32_t(floor ^ 0x80000000u)
                                    : npf_scan_bound(indexed) >= floor;
    };
    // Row r's entries of a window's slot (its group's entries from `first`) into its pool, of the `seen` the row
    // sees, each by its exact score: of a chunk whose maximum reaches the floor, that entry alone where the
    // second largest does not, else those of its units whose maxima do. A chunk the row sees a part of has maxima
    // of entries it does not see, so all it sees are taken. A pool without room for a group's entries is cut
    // first, so the walk holds its floor and count.
    const auto slot_in = [&](NpfScanPool &p, uint32_t r, const volatile uint32_t *slot, uint32_t first, uint32_t seen, uint32_t allowed) {
        if (p.count + group_keys > room) {
            cut(p, top);
        }
        const uint32_t floor = p.floor;
        uint32_t count = p.count;
        const auto keep = [&](uint32_t score, uint32_t entry) {
            if (!(allowed & (1u << ((entry - first) / npf_scan_block_keys))) || dsv41_order_key(score) < floor) {
                return;
            }
            p.scores[count] = score;
            p.entries[count] = entry;
            ++count;
        };
        for (uint32_t c = 0; c < 2u && first + c * chunk_keys < seen; ++c) {
            // The bitmap covers eight consecutive keys per bit. Reject an entire
            // half-group before reading the indexed maxima on sparse upper scans.
            static_assert(chunk_keys == 4u * npf_scan_block_keys && lane == 2u * npf_scan_block_keys);
            uint32_t blocks = (allowed >> (c * 4u)) & 15u;
            if (!blocks) {
                continue;
            }
            const uint32_t base = first + c * chunk_keys, most = slot[tops_at + lane * r + c];
            const volatile uint32_t *faces = slot + 2u * c * face_words + lane * r;
            const auto score = [&](uint32_t i) { return faces[i / lane * face_words + i % lane]; };
            const bool whole = base + chunk_keys <= seen;
            if (whole && !reaches(floor, most)) {
                continue;
            }
            // A maximum stored as 0 carries no index.
            if (whole && (most & 0x7F800000u) && !reaches(floor, slot[seconds_at + lane * r + c])) {
                keep(score(most & 31u), base + (most & 31u));
                continue;
            }
            // A sparse half-group has at most 24 eligible scores. Visit just
            // its retained blocks in increasing ID order, without constructing
            // the 8-unit reach mask or walking disallowed columns.
            if (blocks != 15u) {
                while (blocks) {
                    const uint32_t i = uint32_t(__builtin_ctz(blocks)) * npf_scan_block_keys;
                    blocks &= blocks - 1u;
                    if (base + i >= seen) {
                        break;
                    }
                    const volatile uint32_t *v = faces + i / lane * face_words + i % lane;
                    const uint32_t left = seen - (base + i);
                    const uint32_t valid = left < npf_scan_block_keys ? left : npf_scan_block_keys;
                    for (uint32_t j = 0; j < valid; ++j) {
                        const uint32_t value = v[j];
                        if (dsv41_order_key(value) >= floor) {
                            p.scores[count] = value;
                            p.entries[count] = base + i + j;
                            ++count;
                        }
                    }
                }
                continue;
            }
            uint32_t reach = 0;
            for (uint32_t j = 0; j < units / 2u; ++j) {
                reach |= (!whole || reaches(floor, slot[units_at + lane * r + 2u * j + c]) ? 1u : 0u) << j;
            }
            // In the entries' order: a unit is two columns of each face.
            for (uint32_t i = 0; i < chunk_keys; i += 2u) {
                if ((reach >> i % lane / 2u & 1u) == 0u) {
                    continue;
                }
                for (uint32_t e = i; e < i + 2u && base + e < seen; ++e) {
                    keep(score(e), base + e);
                }
            }
        }
        p.count = count;
    };
    // Row r's 16 scores of a window's entries from 16 i.
    const auto scores_of = [&](uint32_t r, uint32_t i) {
        return slots + i / TT_DSV41_SCAN_FACES * slot_words + i % TT_DSV41_SCAN_FACES * face_words + lane * r;
    };
    // The previous retained blocks stay in entry order. Append each complete block's maximum from
    // this scan window and compact at the exact k-th, taking earlier IDs first at the cutoff.
    // The newest visible block always gets the last place, even when its score is below the floor.
    const auto retain_blocks = [&](uint32_t r, uint32_t g0, uint32_t n, uint32_t seen, uint32_t old) {
        constexpr uint32_t rank = npf_scan_block_limit - 1u;
        volatile uint32_t *values = (volatile uint32_t *)block_scores + r * npf_scan_block_limit;
        volatile uint32_t *ids = (volatile uint32_t *)block_ids + r * npf_scan_block_limit;
        const uint32_t newest = (seen - 1u) / npf_scan_block_keys;
        const uint32_t first = g0 * group_keys / npf_scan_block_keys;
        const uint32_t end = (g0 + n) * group_keys / npf_scan_block_keys;
        if (first >= newest) return old;
        const uint32_t count = old + (end < newest ? end : newest) - first;
        copy_words((void *)keys, values, old * 4u);
        for (uint32_t b = first; b < end && b < newest; ++b) {
            const uint32_t offset = (b - first) * npf_scan_block_keys;
            const volatile uint32_t *v = scores_of(r, offset / lane) + offset % lane;
            // Compute each order key once. The inverse preserves the exact FP32 bits,
            // including the sign of zero. Zbb can reduce with unsigned integer maxima.
            uint32_t best = dsv41_order_key(v[0]);
#pragma GCC unroll 7
            for (uint32_t j = 1u; j < npf_scan_block_keys; ++j) {
                const uint32_t order = dsv41_order_key(v[j]);
                best = order > best ? order : best;
            }
            keys[old + b - first] = dsv41_order_bits(best);
        }
        uint32_t floor = 0u, ties = count;
        if (count > rank) {
            kth_of(keys, count, 32u, rank);
            floor = kth[0];
            ties = rank + kth[1];
        }
        uint32_t kept = 0u;
        for (uint32_t i = 0u; i < count; ++i) {
            const uint32_t value = keys[i], order = dsv41_order_key(value);
            if (order < floor || (order == floor && !ties)) continue;
            if (order == floor) --ties;
            values[kept] = value;
            ids[kept++] = i < old ? ids[i] : first + i - old;
        }
        return kept;
    };
    // Row r's top of a window's first `seen` entries at once, no more than the k-th takes: its scores in a run,
    // their exact k-th, its floor, and the entries above it and the first at it.
    const auto direct = [&](NpfScanPool &p, uint32_t r, uint32_t seen) {
        for (uint32_t i = 0; i * lane < seen; ++i) {
            copy_words((void *)(keys + i * lane), scores_of(r, i), lane * 4u);
        }
        kth_of(keys, seen, 32u);
        const uint32_t floor = kth[0];
        uint32_t ties = top + kth[1];
        for (uint32_t e = 0; e < seen; ++e) {
            const uint32_t key = dsv41_order_key(keys[e]);
            if (key < floor || (key == floor && ties == 0u)) {
                continue;
            }
            ties -= key == floor ? 1u : 0u;
            p.scores[p.count] = keys[e];
            p.entries[p.count++] = e;
        }
        p.floor = floor;
    };
    // The quad's rows from r0 to r1, one prompt's (segment g), the quad from the pass's row `first`: their
    // prompt's pages, then a window at a time the scan and each row's select, then their records. False for a page
    // not granted.
    uint32_t tabled = 0;
    const auto part = [&](const volatile TtNpfSegment &g, uint32_t first, uint32_t r0, uint32_t r1) {
        if (g.table != tabled) {
            noc_read(NOC0_BASE, local, stores->read[g.table % channels][1], g.table & ~63u, tables, TT_NPF_TABLES_BYTES,
                     npf_gather_id);
            npf_wait_reads(npf_gather_id);
            FENCE(); // The tables landed behind the data cache.
            tabled = g.table;
        }
        took(reading);
        uint32_t seen[quad], retained[quad]{};
        const auto needs_mask = [&](uint32_t r) {
            return job.block_mask_addr && seen[r] > npf_scan_block_keys * npf_scan_block_limit;
        };
        const auto move_mask = [&](uint32_t r, bool write) {
            const uint32_t row = first + r, bank = row % channels;
            const uint32_t addr = job.block_mask_addr + row / channels * npf_scan_mask_stride;
            NpfRun run{0u, npf_scan_mask_bytes(seen[r])};
            while (run.pending()) {
                const uint32_t offset = run.done, bytes = run.next();
                const uint32_t scratch = masks + r * npf_scan_mask_stride + offset;
                if (write) {
                    npf_dram_write(local, stores->write[bank], addr + offset, scratch, bytes, npf_row_id);
                } else {
                    noc_read(NOC0_BASE, local, stores->read[bank][1], addr + offset, scratch, bytes, npf_gather_id);
                }
            }
        };
        for (uint32_t r = r0; r < r1; ++r) {
            seen[r] = (g.position + first + r - g.first + 1u) / ratio;
            // A row that sees no more than the top takes all it sees, unscored.
            pools[r].count = seen[r] > top ? 0u : seen[r];
            pools[r].floor = 0u;
            for (uint32_t e = 0; e < pools[r].count; ++e) {
                pools[r].entries[e] = e;
            }
            row_keys += seen[r];
        }
        const volatile uint32_t *index = (const volatile uint32_t *)(tables + TT_NPF_KV_TABLE_BYTES);
        const uint32_t most = seen[r1 - 1u], total = most > top ? (most + group_keys - 1u) / group_keys : 0u;
        // Only one whole quad can exchange in this program entry. For
        // short and fragmented quads leave every row on the first tile.
        const uint32_t split = job.side && !r0 && r1 == quad && most >= 16384u ?
                               dsv41_scan::split(most) / group_keys : 0u;
        if (right && !split) return true;
        const uint32_t groups = split && !right ? split : total;
        if (total > TT_NPF_INDEX_PAGES * page_groups) {
            return false;
        }
        if (job.block_mask_addr && !job.make_block_mask) {
            for (uint32_t r = r0; r < r1; ++r) {
                if (needs_mask(r)) move_mask(r, false);
            }
            npf_wait_reads(npf_gather_id);
            FENCE();
        }
        for (uint32_t g0 = right ? split : 0u; g0 < groups; g0 += window) {
            const uint32_t n = groups - g0 < window ? groups - g0 : window;
            for (uint32_t i = 0; i * page_groups < n; ++i) {
                pages[i] = index[g0 / page_groups + i];
                if (pages[i] == 0u) {
                    return false;
                }
            }
            seg.groups = uint16_t(n);
            seg.held = n;
            seg.first_group = g0;
            settle(uint32_t(pages) + 60u);
            settle(uint32_t(&seg) + 60u);
            Dsv41ScanFetch fetch = dsv41_scan_prefetch(k);
            dsv41_scan_run(k, fetch);
            FENCE(); // The packer wrote the slots behind the data cache.
            ++windows;
            took(scanning);
            for (uint32_t r = r0; r < r1; ++r) {
                if (seen[r] <= top) {
                    continue;
                }
                const uint32_t here = seen[r] < n * group_keys ? seen[r] : n * group_keys;
                const bool restricted = needs_mask(r) && !job.make_block_mask;
                if (needs_mask(r) && job.make_block_mask) {
                    retained[r] = retain_blocks(r, g0, n, seen[r], retained[r]);
                }
                if (!restricted && g0 == 0u && here <= TT_DSV41_KTH_KEYS) {
                    direct(pools[r], r, here);
                    took(cutting);
                    continue;
                }
                const uint32_t whole = seen[r] / group_keys > g0 ? seen[r] / group_keys - g0 : 0u;
                // Only an eligible key may raise this row's floor.
                if (!restricted) raise(pools[r], r, whole < n ? whole : n);
                took(floors);
                for (uint32_t i = 0; i < n; ++i) {
                    const uint32_t group = g0 + i;
                    const uint32_t allowed = restricted ?
                        ((const volatile uint8_t *)(masks + r * npf_scan_mask_stride))[group] : 255u;
                    if (allowed) slot_in(pools[r], r, slots + i * slot_words, group * group_keys, seen[r], allowed);
                }
                took(filtering);
            }
        }
        if (split) {
            constexpr uint32_t blocks = npf_scan_block_limit;
            constexpr uint32_t stride = 2u * (top + blocks);
            static_assert(2u * stride <= window * slot_words);
            // Both workers are done with slots before either sends. After
            // the second mark neither worker needs to read the other's L1.
            volatile uint32_t *msg = (volatile uint32_t *)job.cycles_addr;
            const auto drained = [&] {
                noc_wait_accepted(NOC0_BASE, NOC_WRITE_BUF);
                (void)npf_wait_id(NOC0_BASE, npf_row_id);
            };
            const auto barrier = [&](const volatile uint32_t *line) {
                msg[0] = 1u;
                settle(uint32_t(msg));
                noc_write(NOC0_BASE, local, job.peer, uint32_t(line), uint32_t(msg), 64u, npf_row_id, true);
                drained();
                const uint32_t start = wall_clock();
                do {
                    FENCE();
                    if (line[0]) return true;
                } while (wall_clock() - start < 100000000u);
                return false;
            };
            for (uint32_t r = 0u; r < quad; ++r) {
                cut(pools[r], top);
                msg[1u + r] = pools[r].count;
                msg[5u + r] = retained[r];
            }
            if (!barrier(job.ready)) return false;
            write_first = right ? 2u : 0u;
            write_end = write_first + 2u;
            const auto send = [&](uint32_t to, uint32_t from, uint32_t words) {
                NpfRun run{0u, words * 4u};
                while (run.pending()) {
                    const uint32_t at = run.done;
                    noc_write(NOC0_BASE, local, job.peer, to + at, from + at, run.next(), npf_row_id, true);
                }
            };
            for (uint32_t i = 0u; i < 2u; ++i) {
                const uint32_t r = (write_first ^ 2u) + i;
                const uint32_t at = uint32_t(slots + i * stride);
                send(at, uint32_t(pools[r].scores), top);
                send(at + top * 4u, uint32_t(pools[r].entries), top);
                if (needs_mask(r) && job.make_block_mask) {
                    send(at + 2u * top * 4u, block_scores + r * blocks * 4u, blocks);
                    send(at + (2u * top + blocks) * 4u, block_ids + r * blocks * 4u, blocks);
                }
            }
            drained();
            if (!barrier(job.arrived)) return false;
            const auto select = [&](const volatile uint32_t *values, uint32_t count, uint32_t limit) {
                kth_of(values, count, 32u, limit);
                return dsv41_scan::Cut{kth[0], kth[1]};
            };
            const auto combine = [&](volatile uint32_t *peer, volatile uint32_t *scores_here,
                                     volatile uint32_t *ids, uint32_t local_n, uint32_t other_n,
                                     uint32_t capacity, uint32_t limit) -> uint32_t {
                if (local_n > limit || other_n > limit) return 0u;
                const uint32_t nl = right ? other_n : local_n, nr = right ? local_n : other_n;
                copy_words((void *)keys, right ? peer : scores_here, nl * 4u);
                copy_words((void *)(keys + nl), right ? scores_here : peer, nr * 4u);
                volatile uint32_t *other = peer + capacity;
                const uint32_t kept = dsv41_scan::merge(keys, right ? other : ids, nl,
                    right ? ids : other, nr, limit, select, dsv41_order_key);
                if (right) copy_words((void *)ids, other, kept * 4u);
                return kept;
            };
            r0 = write_first;
            r1 = write_end;
            for (uint32_t r = r0; r < r1; ++r) {
                volatile uint32_t *peer = (volatile uint32_t *)slots + (r - r0) * stride;
                NpfScanPool &p = pools[r];
                p.count = combine(peer, p.scores, p.entries, p.count, job.ready[1u + r], top, top);
                if (p.count != top) return false;
                if (needs_mask(r) && job.make_block_mask) {
                    retained[r] = combine(peer + 2u * top, (volatile uint32_t *)block_scores + r * blocks,
                        (volatile uint32_t *)block_ids + r * blocks, retained[r], job.ready[5u + r],
                        blocks, blocks - 1u);
                }
            }
        }
        for (uint32_t r = r0; r < r1; ++r) {
            if (needs_mask(r) && job.make_block_mask) {
                if (retained[r] != npf_scan_block_limit - 1u) return false;
                volatile uint32_t *bits = (volatile uint32_t *)(masks + r * npf_scan_mask_stride);
                volatile uint32_t *ids = (volatile uint32_t *)block_ids + r * npf_scan_block_limit;
                ids[retained[r]] = (seen[r] - 1u) / npf_scan_block_keys;
                for (uint32_t w = 0; w < npf_scan_mask_bytes(seen[r]) / 4u; ++w) bits[w] = 0u;
                for (uint32_t b = 0; b < npf_scan_block_limit; ++b) {
                    const uint32_t id = ids[b];
                    bits[id / 32u] = bits[id / 32u] | (1u << (id % 32u));
                }
                settle(uint32_t(bits) + npf_scan_mask_bytes(seen[r]) - 4u);
                move_mask(r, true);
            }
            cut(pools[r], top);
        }
        took(cutting);
        for (uint32_t r = r0; r < r1; ++r) {
            volatile uint32_t *line = (volatile uint32_t *)(out + r * record);
            line[0] = pools[r].count;
            copy_words((void *)(line + 16u), pools[r].entries, pools[r].count * 4u);
        }
        if (job.make_block_mask) {
            noc_wait_accepted(NOC0_BASE, NOC_WRITE_BUF);
            (void)npf_wait_id(NOC0_BASE, npf_row_id);
        }
        return true;
    };
    const uint32_t begin = wall_clock();
    trisc_start(1u, dsv41_math_start);
    bool ok = true;
    for (uint32_t pass = 0; ok && pass < (planned ? job.passes : 1u); ++pass) {
        const uint32_t asked = wall_clock();
        while (planned && go.pass < pass + 1u) {
        }
        lap = wall_clock();
        waited_go += lap - asked;
        stores = &npf_stores(job.stores_addr, planned, pass);
        npf_segments_read(*stores, segments, npf_gather_id);
        for (uint32_t ch = 0; ch < channels; ++ch) {
            k.coord[ch] = stores->read[ch][1];
        }
        settle(uint32_t(&k) + 252u);
        tabled = 0u;
        ok = dsv41_scan_job_ok(k);
        // Later reuse layers only query a subset of the source layer's
        // rows. Preserve every partially live quad, including its mask.
        const volatile uint32_t *header = (const volatile uint32_t *)segments;
        const uint32_t first_live = header[TT_NPF_SEGMENTS_COUNTED_WORD];
        const uint32_t live = header[TT_NPF_SEGMENTS_COUNTED_COUNT_WORD];
        for (uint32_t row = job.first; ok && row < job.first + job.rows; row += quad) {
            if (!planned && (stores->home_rows == TT_NPF_ENGRAM_HOME_ROWS || stores->home_rows == 128u) &&
                (!live || row >= first_live + live || row + quad <= first_live)) continue;
            const uint32_t q = row / quad, index = q / channels;
            noc_read(NOC0_BASE, local, stores->read[q % channels][index % TT_BH_DRAM_ENDPOINTS],
                     stores->scan_addr + index * TT_NPF_SCAN_Q_BYTES, operands, TT_NPF_SCAN_Q_BYTES, npf_gather_id);
            npf_wait_reads(npf_gather_id);
            // The records of the quad before are out of their stage.
            noc_wait_accepted(NOC0_BASE, NOC_WRITE_BUF);
            (void)npf_wait_id(NOC0_BASE, npf_row_id);
            took(reading);
            for (uint32_t r = 0; ok && r < quad;) {
                const volatile TtNpfSegment *g = npf_segment_of(segments, row + r);
                if (g == nullptr) {
                    *(volatile uint32_t *)(out + r * record) = 0u;
                    ++r;
                    continue;
                }
                const uint32_t end = g->first + g->rows - row, r1 = end < quad ? end : quad;
                ok = part(*g, row, r, r1);
                r = r1;
            }
            FENCE();
            for (uint32_t r = write_first; ok && r < write_end; ++r) {
                const uint32_t n = row + r;
                noc_write(NOC0_BASE, local, stores->write[n % channels], stores->selected_addr + n / channels * record,
                          out + r * record, record, npf_row_id, true);
            }
            took(writing);
        }
        noc_wait_accepted(NOC0_BASE, NOC_WRITE_BUF);
        (void)npf_wait_id(NOC0_BASE, npf_row_id);
        took(writing);
        if (ok && planned) {
            npf_answer(job.go_addr, pass, job.done_coord, job.done_addr);
        }
    }
    trisc_stop(1u);
    cfg(120u, uint32_t(DataFormat::BF16));
    hc_dots_end();
    if (!ok) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    volatile uint32_t *cycles = (volatile uint32_t *)job.cycles_addr;
    cycles[0] = wall_clock() - begin;
    cycles[1] = waited_go;
    cycles[2] = reading;
    cycles[3] = scanning;
    cycles[4] = floors;
    cycles[5] = filtering;
    cycles[6] = cutting;
    cycles[7] = writing;
    cycles[8] = row_keys;
    cycles[9] = windows;
}

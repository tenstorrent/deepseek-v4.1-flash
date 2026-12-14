// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Next prefill's Engram lookups on a table chip (npf.h, TtNpfLookupJob): the tree's hash (dsv41_engram.h) of a
// row's ids, and its rows of the chip's buckets from DRAM into the row's record; and the head of the table chain
// (TtNpfHeadJob), the rows' ids from their prompts' tokens. In place, a chip's halves of the tables and the blocks
// they make for the homes (npf_engram.h, TtNpfHalvesJob). Included by npf_fw.cpp.

#include "npf/npf_engram.h"

static void npf_lookup(const volatile TtNpfLookupJob &job) {
    constexpr uint32_t batch = TT_NPF_LOOKUP_ROWS, lookups = TT_NPF_TABLE_LOOKUPS, channels = TT_BH_DRAM_CHANNELS;
    constexpr uint32_t endpoints = TT_BH_DRAM_ENDPOINTS, record = TT_NPF_ENGRAM_RECORD_BYTES;
    constexpr uint32_t slot = TT_DSV41_ENGRAM_ROW_SLOT_BYTES, row_bytes = TT_DSV41_ENGRAM_ROW_BYTES;
    const uint32_t local = noc_local_coord(NOC0_BASE), end = job.first + job.rows;
    const uint32_t records = job.work_addr, slots = records + batch * record;
    const bool planned = job.go_addr != 0u;
    if (job.rows == 0u || (job.stores_addr | job.hash_addr | job.work_addr | job.go_addr) % 64u ||
        job.lookup % lookups || job.lookup >= TT_DSV41_ENGRAM_LOOKUPS || (planned && job.passes == 0u)) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    const TtDsv41EngramHash &hash = *(const TtDsv41EngramHash *)job.hash_addr;
    const volatile TtNpfGo &go = *(const volatile TtNpfGo *)job.go_addr;
    for (uint32_t id = npf_read_id; id <= npf_row_id; ++id) {
        noc_clear_outstanding(NOC0_BASE, id);
    }
    uint32_t waited_go = 0, reading = 0, hashing = 0, laying = 0, writing = 0, lap = 0;
    const auto took = [&](uint32_t &part) {
        const uint32_t now = wall_clock();
        part += now - lap;
        lap = now;
    };
    const uint32_t begin = wall_clock();
    bool ok = true;
    for (uint32_t pass = 0; ok && pass < (planned ? job.passes : 1u); ++pass) {
        const uint32_t asked = wall_clock();
        while (planned && go.pass < pass + 1u) {
        }
        lap = wall_clock();
        waited_go += lap - asked;
        const volatile TtNpfStores &stores = npf_stores(job.stores_addr, planned, pass);
        for (uint32_t first = job.first; ok && first < end; first += batch) {
            const uint32_t n = end - first < batch ? end - first : batch;
            // The batch's records, once those of the batch before have left the tile.
            noc_wait_accepted(NOC0_BASE, NOC_WRITE_BUF);
            (void)npf_wait_id(NOC0_BASE, npf_write_id);
            took(writing);
            for (uint32_t r = 0; r < n; ++r) {
                const uint32_t row = first + r;
                noc_read(NOC0_BASE, local, stores.read[row % channels][row / channels % endpoints],
                         stores.oa_addr + row / channels * record, records + r * record, record, npf_gather_id);
            }
            npf_wait_reads(npf_gather_id);
            FENCE(); // The records landed behind the data cache.
            took(reading);
            // Each row's row of each bucket into a slot, where it lies at its DRAM address's offset in a line.
            uint8_t offsets[batch * lookups];
            for (uint32_t r = 0; r < n; ++r) {
                const volatile uint32_t *line =
                    (const volatile uint32_t *)(records + r * record + TT_NPF_ENGRAM_X_BYTES);
                uint32_t ids[TT_DSV41_ENGRAM_NGRAM], rows[TT_DSV41_ENGRAM_LOOKUPS];
                for (uint32_t back = 0; back < TT_DSV41_ENGRAM_NGRAM; ++back) {
                    ids[back] = line[back];
                    ok = ok && ids[back] < TT_DSV41_ENGRAM_COMPRESSED_VOCAB;
                }
                dsv41_engram_rows(hash, ids, rows);
                for (uint32_t j = 0; j < lookups; ++j) {
                    const uint32_t g = rows[job.lookup + j], addr = npf_table_row_dram(j, g), i = r * lookups + j;
                    offsets[i] = uint8_t(addr % 64u);
                    noc_read(NOC0_BASE, local, stores.read[g % channels][i % endpoints], addr & ~63u, slots + i * slot,
                             slot, npf_read_id);
                }
            }
            took(hashing);
            npf_wait_reads(npf_read_id);
            FENCE();
            took(reading);
            for (uint32_t i = 0; i < n * lookups; ++i) {
                copy_words((void *)(records + i / lookups * record + (job.lookup + i % lookups) * row_bytes),
                           (const volatile void *)(slots + i * slot + offsets[i]), row_bytes);
            }
            settle(records + (n - 1u) * record + (job.lookup + lookups) * row_bytes - 4u);
            took(laying);
            for (uint32_t r = 0; r < n; ++r) {
                const uint32_t row = first + r;
                noc_write(NOC0_BASE, local, stores.write[row % channels], stores.o_addr + row / channels * record,
                          records + r * record, record, npf_write_id, true);
            }
            took(writing);
        }
        noc_wait_accepted(NOC0_BASE, NOC_WRITE_BUF);
        (void)npf_wait_id(NOC0_BASE, npf_write_id);
        took(writing);
        if (ok && planned) {
            npf_answer(job.go_addr, pass, job.done_coord, job.done_addr);
        }
    }
    if (!ok) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    volatile uint32_t *cycles = (volatile uint32_t *)job.cycles_addr;
    cycles[0] = wall_clock() - begin;
    cycles[1] = waited_go;
    cycles[2] = reading;
    cycles[3] = hashing;
    cycles[4] = laying;
    cycles[5] = writing;
}

static void npf_head(const volatile TtNpfHeadJob &job) {
    constexpr uint32_t batch = TT_NPF_HEAD_BATCH, channels = TT_BH_DRAM_CHANNELS, ngram = TT_DSV41_ENGRAM_NGRAM;
    constexpr uint32_t record = TT_NPF_ENGRAM_RECORD_BYTES, line_bytes = 64u;
    const uint32_t local = noc_local_coord(NOC0_BASE);
    const uint32_t segments = job.work_addr, map = segments + TT_NPF_SEGMENTS_BYTES;
    const uint32_t tokens = map + npf_head_map_bytes, lines = tokens + npf_head_tokens_bytes;
    const bool planned = job.go_addr != 0u;
    if (job.rows == 0u || job.rows > TT_NPF_HEAD_MAX_ROWS || job.tokens <= TT_DSV41_ENGRAM_PAD_TOKEN ||
        job.tokens > TT_DSV41_VOCAB || (job.stores_addr | job.work_addr | job.go_addr | job.map_addr) % 64u ||
        (planned && job.passes == 0u)) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    const volatile TtNpfGo &go = *(const volatile TtNpfGo *)job.go_addr;
    for (uint32_t id = npf_read_id; id <= npf_row_id; ++id) {
        noc_clear_outstanding(NOC0_BASE, id);
    }
    const volatile uint32_t *compressed = (const volatile uint32_t *)map;
    NpfRun mapped{0u, (job.tokens * 4u + 63u) / 64u * 64u};
    while (mapped.pending()) {
        const uint32_t done = mapped.done;
        noc_read(NOC0_BASE, local, npf_stores(job.stores_addr, planned, 0u).read[0][1], job.map_addr + done, map + done,
                 mapped.next(), npf_gather_id);
    }
    npf_wait_reads(npf_gather_id);
    FENCE(); // The map landed behind the data cache.
    uint32_t waited_go = 0, reading = 0, mapping = 0, writing = 0, lap = 0, batches = 0;
    const auto took = [&](uint32_t &part) {
        const uint32_t now = wall_clock();
        part += now - lap;
        lap = now;
    };
    // A row's line: its token's compressed id and those of the positions before it, `known` of them in its
    // prompt, the pad's past them and from a staged row's back. Whether its tokens are the map's.
    const auto lay = [&](const volatile uint32_t *token, uint32_t known, volatile uint32_t *line) {
        bool in = true, dead = false;
        for (uint32_t back = 0; back < line_bytes / 4u; ++back) {
            const bool own = back < ngram && back <= known;
            dead = dead || (own && npf_token_staged(token[-int32_t(back)]));
            const uint32_t t = own && !dead ? token[-int32_t(back)] : TT_DSV41_ENGRAM_PAD_TOKEN;
            in = in && t < job.tokens;
            line[back] = back < ngram && t < job.tokens ? compressed[t] : 0u;
        }
        line[TT_NPF_LINE_TOKEN] = token[0];
        return in;
    };
    const uint32_t begin = wall_clock();
    bool ok = true;
    for (uint32_t pass = 0; ok && pass < (planned ? job.passes : 1u); ++pass) {
        const uint32_t asked = wall_clock();
        while (planned && go.pass < pass + 1u) {
        }
        lap = wall_clock();
        waited_go += lap - asked;
        const volatile TtNpfStores &stores = npf_stores(job.stores_addr, planned, pass);
        npf_segments_read(stores, segments, npf_gather_id);
        took(reading);
        // A segment's rows' lines, a batch laid while the one before leaves the tile.
        const auto segment_lines = [&](const volatile TtNpfSegment &g) {
            const uint32_t first = g.first, count = g.rows, position = g.position, at = g.tokens;
            if (count == 0u || count > job.rows || first > job.rows - count) {
                return false;
            }
            // Its tokens and those of the positions before it, read from a line's start.
            const uint32_t before = position < ngram - 1u ? position : ngram - 1u;
            const uint32_t from = position - before, skip = from % 16u;
            NpfRun run{0u, ((skip + before + count) * 4u + 63u) / 64u * 64u};
            while (run.pending()) {
                const uint32_t done = run.done;
                noc_read(NOC0_BASE, local, stores.read[at % channels][1], (at & ~63u) + (from - skip) * 4u + done,
                         tokens + done, run.next(), npf_gather_id);
            }
            npf_wait_reads(npf_gather_id);
            FENCE(); // The tokens landed behind the data cache.
            took(reading);
            const volatile uint32_t *token = (const volatile uint32_t *)tokens + skip + before;
            bool in = true;
            for (uint32_t r = 0; r < count; r += batch, ++batches) {
                const uint32_t n = count - r < batch ? count - r : batch, id = npf_write_id + batches % 2u;
                const uint32_t held = lines + batches % 2u * batch * line_bytes;
                noc_wait_accepted(NOC0_BASE, NOC_WRITE_BUF);
                (void)npf_wait_id(NOC0_BASE, id);
                took(writing);
                for (uint32_t i = 0; i < n; ++i) {
                    in = lay(token + r + i, before + r + i, (volatile uint32_t *)(held + i * line_bytes)) && in;
                }
                settle(held + n * line_bytes - 4u);
                took(mapping);
                for (uint32_t i = 0; i < n; ++i) {
                    const uint32_t row = first + r + i;
                    noc_write(NOC0_BASE, local, stores.write[row % channels],
                              stores.oa_addr + row / channels * record + TT_NPF_ENGRAM_X_BYTES, held + i * line_bytes,
                              line_bytes, id, true);
                }
                took(writing);
            }
            return in;
        };
        const uint32_t count = *(const volatile uint32_t *)segments;
        const volatile TtNpfSegment *segment = (const volatile TtNpfSegment *)(segments + 64u);
        ok = count <= TT_NPF_PASS_SEGMENTS;
        for (uint32_t s = 0; ok && s < count; ++s) {
            ok = segment_lines(segment[s]);
        }
        noc_wait_accepted(NOC0_BASE, NOC_WRITE_BUF);
        (void)npf_wait_id(NOC0_BASE, npf_write_id);
        (void)npf_wait_id(NOC0_BASE, npf_write_id + 1u);
        took(writing);
        if (ok && planned) {
            npf_answer(job.go_addr, pass, job.done_coord, job.done_addr);
        }
    }
    if (!ok) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    volatile uint32_t *cycles = (volatile uint32_t *)job.cycles_addr;
    cycles[0] = wall_clock() - begin;
    cycles[1] = waited_go;
    cycles[2] = reading;
    cycles[3] = mapping;
    cycles[4] = writing;
}

static void npf_halves(const volatile TtNpfHalvesJob &job) {
    constexpr uint32_t piece_rows = TT_NPF_ENGRAM_PIECE_ROWS, piece_bytes = TT_NPF_ENGRAM_PIECE_BYTES;
    constexpr uint32_t channels = TT_BH_DRAM_CHANNELS, endpoints = TT_BH_DRAM_ENDPOINTS;
    constexpr uint32_t slot = TT_DSV41_ENGRAM_ROW_SLOT_BYTES, row_bytes = TT_DSV41_ENGRAM_ROW_BYTES;
    constexpr uint32_t ids_bytes = TT_NPF_ENGRAM_IDS_BYTES;
    const uint32_t local = noc_local_coord(NOC0_BASE), rows = job.rows, count = job.count;
    const uint32_t ids = job.work_addr, slots = npf_halves_slots_at(ids), pieces = npf_halves_pieces_at(ids);
    TtNpfHalf halves[TT_NPF_ENGRAM_MODULE_HALVES] = {};
    bool ok = rows != 0u && rows % piece_rows == 0u && rows <= TT_NPF_ENGRAM_HOME_ROWS && job.homes != 0u &&
              job.first < TT_EP32_CHIPS && job.homes <= TT_EP32_CHIPS - job.first && count != 0u &&
              count <= TT_NPF_ENGRAM_MODULE_HALVES && job.own < TT_EP32_CHIPS &&
              (job.stores_addr | job.hash_addr | job.ids_addr | job.out_addr | job.in_addr | job.work_addr) % 64u == 0u;
    for (uint32_t i = 0; ok && i < count; ++i) {
        halves[i] = {job.half[i].lookup, job.half[i].part, job.half[i].addr, job.half[i].slot};
        ok = halves[i].lookup < TT_DSV41_ENGRAM_LOOKUPS && halves[i].part < 2u && halves[i].addr % 64u == 0u &&
             halves[i].slot < TT_NPF_ENGRAM_MODULE_HALVES;
    }
    if (!ok) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    const TtDsv41EngramHash &hash = *(const TtDsv41EngramHash *)job.hash_addr;
    const volatile TtNpfStores &stores = *(const volatile TtNpfStores *)job.stores_addr;
    for (uint32_t id = npf_read_id; id <= npf_row_id; ++id) {
        noc_clear_outstanding(NOC0_BASE, id);
    }
    uint32_t reading = 0, hashing = 0, laying = 0, writing = 0, read = 0, made = 0;
    const uint32_t begin = wall_clock();
    uint32_t lap = begin;
    const auto took = [&](uint32_t &part) {
        const uint32_t now = wall_clock();
        part += now - lap;
        lap = now;
    };
    const uint32_t home_pieces = rows / piece_rows;
    for (uint32_t home = job.first; ok && home < job.first + job.homes; ++home) {
        noc_read(NOC0_BASE, local, stores.read[0][home % endpoints], job.ids_addr + home * rows * ids_bytes, ids,
                 rows * ids_bytes, npf_gather_id);
        npf_wait_reads(npf_gather_id);
        FENCE(); // The ids landed behind the data cache.
        took(reading);
        for (uint32_t n = 0; ok && n < count * home_pieces; ++n, ++made) {
            const TtNpfHalf &half = halves[n / home_pieces];
            const uint32_t k = n % home_pieces, prime = hash.prime[half.lookup];
            const uint32_t piece = pieces + made % 2u * piece_bytes, write_id = npf_write_id + made % 2u;
            // The piece two before has left its place.
            noc_wait_accepted(NOC0_BASE, NOC_WRITE_BUF);
            (void)npf_wait_id(NOC0_BASE, write_id);
            took(writing);
            // Each row of the half into a slot, where it lies at its DRAM address's offset in a line.
            uint8_t offsets[piece_rows] = {};
            uint32_t marks = 0;
            for (uint32_t r = 0; r < piece_rows; ++r) {
                const volatile uint32_t *of = (const volatile uint32_t *)(ids + (k * piece_rows + r) * ids_bytes);
                uint32_t row_ids[TT_DSV41_ENGRAM_NGRAM];
                for (uint32_t back = 0; back < TT_DSV41_ENGRAM_NGRAM; ++back) {
                    row_ids[back] = of[back];
                }
                if (row_ids[0] == TT_NPF_ENGRAM_NO_ID) {
                    continue;
                }
                for (uint32_t back = 0; back < TT_DSV41_ENGRAM_NGRAM; ++back) {
                    ok = ok && row_ids[back] < TT_DSV41_ENGRAM_COMPRESSED_VOCAB;
                }
                const uint32_t g = ok ? npf_engram_row(hash, row_ids, half.lookup) : 0u;
                if (!ok || npf_engram_half_part(prime, g) != half.part) {
                    continue;
                }
                const uint32_t addr = half.addr + npf_engram_half_at(prime, half.part, g);
                offsets[r] = uint8_t(addr % 64u);
                marks |= 1u << r;
                noc_read(NOC0_BASE, local, stores.read[g % channels][r % endpoints], addr & ~63u, slots + r * slot,
                         slot, npf_read_id);
            }
            took(hashing);
            npf_wait_reads(npf_read_id);
            FENCE(); // The slots landed behind the data cache.
            took(reading);
            for (uint32_t r = 0; r < piece_rows; ++r) {
                if (marks >> r & 1u) {
                    copy_words((void *)(piece + 64u + r * row_bytes),
                               (const volatile void *)(slots + r * slot + offsets[r]), row_bytes);
                    ++read;
                }
            }
            volatile uint32_t *line = (volatile uint32_t *)piece;
            line[0] = marks;
            for (uint32_t word = 1; word < 16u; ++word) {
                line[word] = 0u;
            }
            settle(piece + 60u);
            took(laying);
            const bool own = home == job.own;
            const uint32_t block = own ? 2u * half.lookup + half.part : half.slot * TT_EP32_CHIPS + home;
            npf_dram_write(local, stores.write[block % channels],
                           (own ? job.in_addr : job.out_addr) + npf_engram_block_at(block) + k * piece_bytes,
                           piece, piece_bytes, write_id);
            took(writing);
        }
    }
    noc_wait_accepted(NOC0_BASE, NOC_WRITE_BUF);
    (void)npf_wait_id(NOC0_BASE, npf_write_id);
    (void)npf_wait_id(NOC0_BASE, npf_write_id + 1u);
    took(writing);
    if (!ok) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    volatile uint32_t *cycles = (volatile uint32_t *)job.cycles_addr;
    cycles[0] = wall_clock() - begin;
    cycles[1] = reading;
    cycles[2] = hashing;
    cycles[3] = laying;
    cycles[4] = writing;
    cycles[5] = read;
}

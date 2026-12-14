// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Next prefill's compress tile (npf.h, TtNpfCompressJob): the tree's prefill compressor kernel
// (dsv41_prefill_fw.cpp, pf_compress_job) over a pass's segments, its entries and keys into the prompts' caches.
// Included by npf_fw.cpp.

static void npf_compress(const volatile TtNpfCompressJob &job) {
    constexpr uint32_t batch = TT_NPF_COMPRESS_BATCH, job_rows = TT_NPF_COMPRESS_JOB_ROWS;
    constexpr uint32_t channels = TT_BH_DRAM_CHANNELS;
    static_assert(job_rows == TT_DSV41_PF_JOB_ROWS &&
                  TT_NPF_COMPRESS_WK_BYTES == TT_DSV41_PF_WK_STRIPS * TT_DSV41_COMPRESS_WK_STRIP_BYTES);
    constexpr uint32_t endpoints = TT_BH_DRAM_ENDPOINTS, row_bytes = TT_DSV41_COMPRESS_ROW_BYTES;
    constexpr uint32_t rope_bytes = TT_NPF_ROPE_BYTES, state_bytes = TT_DSV41_COMPRESS_STATE_BYTES;
    constexpr uint32_t chunk_keys = TT_DSV41_INDEX_CHUNK_KEYS, chunk_bytes = TT_DSV41_INDEX_CHUNK_BYTES;
    const uint32_t local = noc_local_coord(NOC0_BASE), ratio = job.ratio;
    uint32_t at = job.work_addr;
    const auto take = [&](uint32_t bytes) {
        const uint32_t taken = at;
        at += bytes;
        return taken;
    };
    volatile TtDsv41CompressJob &c = *(volatile TtDsv41CompressJob *)take(256u);
    const uint32_t segments = take(TT_NPF_SEGMENTS_BYTES), tables = take(TT_NPF_TABLES_BYTES);
    const uint32_t wk = take(TT_NPF_COMPRESS_WK_BYTES), blocks = take(batch * row_bytes), lines = take(batch * 64u);
    volatile uint32_t *scales = (volatile uint32_t *)take(batch * 4u);
    const uint32_t rope_rows = take((batch + 1u) * rope_bytes), entry_rope = take(job_rows * rope_bytes);
    const uint32_t state = take(state_bytes), states = take(job_rows / 2u * state_bytes);
    const uint32_t latent = take(TT_DSV41_COMPRESS_LATENT_BYTES);
    const uint32_t entries = take(job_rows * TT_DSV41_COMPRESS_ENTRY_BYTES), keys = take(TT_NPF_COMPRESS_KEYS_BYTES);
    const uint32_t chunk = take(chunk_bytes), scratch = take(dsv41_compress_scratch_bytes(job_rows));
    const uint32_t copy_tables = take(TT_NPF_TABLES_BYTES), copy_bytes = take(TT_NOC_MAX_BULK_BYTES);
    const bool planned = job.go_addr != 0u;
    const uint32_t l1 = job.stores_addr | job.norm_addr | job.knorm_addr | job.work_addr | job.go_addr;
    if ((ratio != 1u && ratio != 2u) || l1 % 64u || job.wk_addr % 64u ||
        at - job.work_addr != npf_compress_work_bytes || (planned && job.passes == 0u)) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    // The kernel's job: its areas here, what is a segment's or one of its jobs' set as they come.
    for (uint32_t w = 0; w < sizeof(TtDsv41CompressJob) / 4u; ++w) {
        ((volatile uint32_t *)&c)[w] = 0u;
    }
    c.kind = TT_EP32_KIND_DSV41_COMPRESS;
    c.passes = 1u;
    c.ratio = ratio;
    c.rows = job_rows;
    c.kv_addr = blocks;
    c.scales_addr = uint32_t(scales);
    c.state_addr = state;
    c.states_addr = states;
    c.norm_addr = job.norm_addr;
    c.rope_addr = entry_rope;
    c.latent_addr = latent;
    c.entries_addr = entries;
    c.table_addr = tables;
    c.stage_addr = wk;
    c.knorm_addr = job.knorm_addr;
    c.index_addr = keys;
    c.chunk_addr = chunk;
    c.scratch_addr = scratch;
    if (!dsv41_compress_job_ok(c)) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    const volatile TtNpfGo &go = *(const volatile TtNpfGo *)job.go_addr;
    for (uint32_t id = npf_read_id; id <= npf_row_id; ++id) {
        noc_clear_outstanding(NOC0_BASE, id);
    }
    noc_clear_outstanding(NOC0_BASE, DSV41_SHARED_WRITE_ID);
    NpfRun strips{0u, TT_NPF_COMPRESS_WK_BYTES};
    while (strips.pending()) {
        const uint32_t done = strips.done;
        noc_read(NOC0_BASE, local, job.wk_coord, job.wk_addr + done, wk + done, strips.next(), npf_gather_id);
    }
    npf_wait_reads(npf_gather_id);
    uint32_t stats[TT_DSV41_PFC_STATS];
    // Through a volatile pointer: zeroed by its loop, not a memset call.
    for (volatile uint32_t *stat = stats; stat != stats + TT_DSV41_PFC_STATS; ++stat) {
        *stat = 0u;
    }
    const volatile TtNpfStores *stores = &npf_stores(job.stores_addr, planned, 0u);
    uint32_t waited_go = 0, loaded = 0, indexed = 0, jobs = 0, copied = 0;
    // The prompt's index K chunk `n` in DRAM, by its pages (TtNpfSegment's table); none for a page not granted.
    const auto chunk_at = [&](uint32_t n) {
        const volatile uint32_t *pages = (const volatile uint32_t *)(tables + TT_NPF_KV_TABLE_BYTES);
        const uint32_t page = pages[n * chunk_keys / TT_NPF_INDEX_PAGE_KEYS];
        return page ? dsv41_index_page_chunk(page, n) : TtDsv41DramChunk{0u, 0u};
    };
    const auto chunk_clear = [&] {
        for (uint32_t w = 0; w < chunk_bytes / 4u; ++w) {
            ((volatile uint32_t *)chunk)[w] = 0u;
        }
    };
    const auto chunk_read = [&](uint32_t n) {
        const TtDsv41DramChunk from = chunk_at(n);
        noc_read(NOC0_BASE, local, stores->read[from.channel][1], from.addr, chunk, chunk_bytes, npf_gather_id);
        npf_wait_reads(npf_gather_id);
        FENCE(); // The chunk landed behind the data cache.
    };
    // Acknowledged, since the chunk's place takes the next one's keys.
    const auto chunk_write = [&](uint32_t n) {
        const TtDsv41DramChunk to = chunk_at(n);
        FENCE();
        noc_write(NOC0_BASE, local, stores->write[to.channel], to.addr, chunk, chunk_bytes, npf_row_id, true);
        noc_wait_accepted(NOC0_BASE, NOC_WRITE_BUF);
        (void)npf_wait_id(NOC0_BASE, npf_row_id);
    };
    // The kernel job's `made` keys from entry `e` (packed at its index_addr) into their chunks, a full one out.
    const auto index_put = [&](uint32_t e, uint32_t made) {
        for (uint32_t i = 0; made != 0u && i < dsv41_index_key_chunks(e, made); ++i) {
            const uint32_t n = e / chunk_keys + i;
            dsv41_index_keys_place(chunk, i, keys, job_rows, e, made);
            if ((n + 1u) * chunk_keys <= e + made) {
                chunk_write(n);
                chunk_clear();
            }
        }
    };
    // A batch: `n` rows of the pass from `row`, at `position` on: their blocks, their scales and the RoPE rows of
    // their positions from `lo`, each read where the kernel takes it.
    const auto load = [&](uint32_t row, uint32_t lo, uint32_t position, uint32_t n) {
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t index = (row + i) / channels, coord = stores->read[(row + i) % channels][index % endpoints];
            noc_read(NOC0_BASE, local, coord, stores->compress_addr + index * row_bytes, blocks + i * row_bytes,
                     row_bytes, npf_gather_id);
            noc_read(NOC0_BASE, local, coord, stores->x_addr + index * TT_NPF_ROW_BYTES + TT_NPF_ROW_X_BYTES,
                     lines + i * 64u, 64u, npf_gather_id);
        }
        npf_rope_positions(*stores, lo, position + n - lo, rope_rows, npf_gather_id);
        npf_wait_reads(npf_gather_id);
        FENCE(); // The scales landed behind the data cache.
        for (uint32_t i = 0; i < n; ++i) {
            scales[i] = *(const volatile uint32_t *)(lines + i * 64u);
        }
    };
    // A segment: its prompt's tables, state ring and index chunk, then its rows a batch at a time (a batch ends at
    // a multiple of its rows' positions, so no kernel job is cut by one). False for a page not granted.
    const auto segment = [&](const volatile TtNpfSegment &g) {
        uint32_t lap = wall_clock();
        const auto took = [&](uint32_t &part) {
            const uint32_t now = wall_clock();
            part += now - lap;
            lap = now;
        };
        noc_read(NOC0_BASE, local, stores->read[g.table % channels][1], g.table & ~63u, tables, TT_NPF_TABLES_BYTES,
                 npf_gather_id);
        npf_wait_reads(npf_gather_id);
        FENCE(); // The tables landed behind the data cache.
        c.state_coord = stores->write[g.state % channels];
        c.state_dram = g.state & ~63u;
        const Dsv41NewKeys news = dsv41_rows_new_keys(g.position, g.rows, ratio);
        for (uint32_t n = news.entry / chunk_keys; n * chunk_keys < news.entry + news.keys; ++n) {
            if (chunk_at(n).addr == 0u) {
                return false;
            }
        }
        took(loaded);
        chunk_clear();
        if (news.entry % chunk_keys && news.keys) {
            chunk_read(news.entry / chunk_keys);
        }
        took(indexed);
        uint32_t e = news.entry;
        for (uint32_t done = 0, n = 0; done < g.rows; done += n) {
            const uint32_t position = g.position + done, lo = position - position % ratio;
            n = batch - position % batch;
            n = g.rows - done < n ? g.rows - done : n;
            load(g.first + done, lo, position, n);
            took(loaded);
            for (uint32_t i = 0, count = 0; i < n; i += count) {
                const uint32_t p = position + i;
                count = job_rows - p % job_rows;
                count = n - i < count ? n - i : count;
                // The job's entries' RoPE rows: an entry rotates at the position of its first row.
                uint32_t k = 0;
                for (uint32_t j = 0; j < count; ++j) {
                    if ((p + j + 1u) % ratio) {
                        continue;
                    }
                    copy_words((void *)(entry_rope + k++ * rope_bytes),
                               (const volatile void *)(rope_rows + (p + j + 1u - ratio - lo) * rope_bytes), rope_bytes);
                }
                settle(entry_rope + job_rows * rope_bytes - 4u);
                c.kv_addr = blocks + i * row_bytes;
                c.scales_addr = uint32_t(scales) + i * 4u;
                store_settled(uint32_t(&c.position), p);
                const uint32_t made = pf_compress_job(c, count, stats);
                ++jobs;
                if (made != k) {
                    return false;
                }
                lap = wall_clock();
                index_put(e, made);
                e += made;
                took(indexed);
            }
        }
        if (e % chunk_keys && news.keys) {
            chunk_write(e / chunk_keys);
        }
        took(indexed);
        return true;
    };
    const uint32_t begin = wall_clock();
    trisc_start(1u, dsv41_math_start);
    for (uint32_t pass = 0; pass < (planned ? job.passes : 1u); ++pass) {
        const uint32_t asked = wall_clock();
        while (planned && go.pass < pass + 1u) {
        }
        waited_go += wall_clock() - asked;
        stores = &npf_stores(job.stores_addr, planned, pass);
        npf_segments_read(*stores, segments, npf_gather_id);
        for (uint32_t ch = 0; ch < channels; ++ch) {
            c.kv_coord[ch] = stores->write[ch];
        }
        const uint32_t count = *(const volatile uint32_t *)segments;
        const volatile TtNpfSegment *g = (const volatile TtNpfSegment *)(segments + 64u);
        const uint32_t copying = wall_clock();
        bool ok = npf_copies(*stores, segments, ratio, true, true, copy_tables, tables, copy_bytes, npf_gather_id,
                             npf_row_id);
        copied += wall_clock() - copying;
        for (uint32_t s = 0; ok && s < count; ++s) {
            ok = segment(g[s]);
        }
        if (!ok) {
            trisc_stop(1u);
            ep32_fail(TT_EP32_ERROR_JOB);
            return;
        }
        if (planned) {
            npf_answer(job.go_addr, pass, job.done_coord, job.done_addr);
        }
    }
    trisc_stop(1u);
    volatile uint32_t *cycles = (volatile uint32_t *)job.cycles_addr;
    cycles[0] = wall_clock() - begin;
    cycles[1] = waited_go;
    cycles[2] = loaded;
    cycles[3] = stats[TT_DSV41_PFC_STAT_ROWS];
    cycles[4] = stats[TT_DSV41_PFC_STAT_WK];
    cycles[5] = stats[TT_DSV41_PFC_STAT_KEYS];
    cycles[6] = stats[TT_DSV41_PFC_STAT_ACKS];
    cycles[7] = indexed;
    cycles[8] = jobs;
    cycles[9] = copied;
}

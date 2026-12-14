// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Next prefill's rows between chips (npf.h, TtNpfLinkJob): a sender and a lander around the tree's pump
// (erisc_pump.cpp). Included by npf_fw.cpp.

static_assert(TT_NPF_LINK_TAIL_BYTES == TT_XFER_TAIL_BYTES && TT_NPF_LINK_SLOT_BYTES % 64u == 0u);

struct NpfLink {
    uint32_t noc, local, frames, segments, tables, ids, lines;
    bool ok;
};
// A link job's NoC to its pump and its two rows' pieces; not ok for a job of a shape no link tile runs.
static NpfLink npf_link(const volatile TtNpfLinkJob &job) {
    const bool planned = job.go_addr != 0u;
    const uint32_t noc = job.pump_noc ? NOC1_BASE : NOC0_BASE;
    const bool ok = job.rows != 0u && job.pump_noc <= 1u && job.slots != 0u && (job.slots & (job.slots - 1u)) == 0u &&
                    job.slots * TT_NPF_LINK_SLOT_BYTES <= TT_ETH_RX_ADDR - TT_ETH_TX_ADDR &&
                    (job.stores_addr | job.work_addr | job.go_addr | job.line_addr) % 64u == 0u &&
                    (!planned || job.passes != 0u) && job.entries <= 2u && job.record <= TT_NPF_LINK_RECORD_ALONE &&
                    job.header <= 1u && job.scan <= TT_NPF_LINK_SCAN_SELECTIONS && job.shift % 64u == 0u &&
                    (job.embed_addr == 0u ||
                     (job.kind == TT_EP32_KIND_NPF_SEND && job.record == TT_NPF_LINK_RECORD_WITH && !job.selected &&
                      job.rows <= TT_NPF_EMBED_MAX_ROWS && job.embed_addr % 64u == 0u && job.tokens != 0u));
    for (uint32_t id = npf_read_id; id <= npf_write_id + 1u; ++id) {
        noc_clear_outstanding(NOC0_BASE, id);
        noc_clear_outstanding(noc, id);
    }
    noc_clear_outstanding(noc, npf_gather_id);
    const uint32_t frames = job.work_addr + 64u;
    const uint32_t segments = frames + 2u * (TT_NPF_LINK_PIECES + 1u) * TT_NPF_LINK_SLOT_BYTES;
    const uint32_t tables = segments + TT_NPF_SEGMENTS_BYTES, ids = tables + TT_NPF_TABLES_BYTES;
    return {noc, noc_local_coord(noc), frames, segments, tables, ids, ids + TT_NPF_EMBED_MAX_ROWS * 4u, ok};
}

// The place of row `row`'s pieces in the tile, one of two.
static uint32_t npf_link_frame_at(const NpfLink &link, uint32_t row) {
    return link.frames + row % 2u * (TT_NPF_LINK_PIECES + 1u) * TT_NPF_LINK_SLOT_BYTES;
}

// The pass's segments whose rows make entries at `ratio`, in order: `made`(news) takes a segment's new entries with
// its prompt's tables of this chip read to the tile; false stops the pass. False for more segments than a pass has.
template<typename Made>
static bool npf_link_made(const NpfLink &link, const volatile TtNpfStores &stores, uint32_t ratio, Made &&made) {
    constexpr uint32_t channels = TT_BH_DRAM_CHANNELS;
    npf_segments_read(stores, link.segments, npf_gather_id);
    const uint32_t count = *(const volatile uint32_t *)link.segments;
    const volatile TtNpfSegment *g = (const volatile TtNpfSegment *)(link.segments + 64u);
    for (uint32_t s = 0; s < count && s < TT_NPF_PASS_SEGMENTS; ++s) {
        const Dsv41NewKeys news = dsv41_rows_new_keys(g[s].position, g[s].rows, ratio);
        if (news.keys == 0u) {
            continue;
        }
        noc_read(NOC0_BASE, noc_local_coord(NOC0_BASE), stores.read[g[s].table % channels][1], g[s].table & ~63u,
                 link.tables, TT_NPF_TABLES_BYTES, npf_gather_id);
        npf_wait_reads(npf_gather_id);
        FENCE(); // The tables landed behind the data cache.
        if (!made(news)) {
            return false;
        }
    }
    return count <= TT_NPF_PASS_SEGMENTS;
}
// A lander's part of a pass's copies (TtNpfCopy, npf_copies) on a chip whose caches are at `ratio`, through its
// pieces' places, which hold nothing then.
static bool npf_link_copies(const NpfLink &link, const volatile TtNpfStores &stores, uint32_t ratio, bool kv,
                            bool index) {
    npf_segments_read(stores, link.segments, npf_gather_id);
    return npf_copies(stores, link.segments, ratio, kv, index, npf_link_frame_at(link, 1u), link.tables,
                      npf_link_frame_at(link, 0u), npf_gather_id, npf_write_id);
}
// A pass's new entries of a source at `ratio`, in the order they follow its rows: each segment's prompt's.
// `entry`(e, i) takes entry e of the prompt as the pass's i-th, its chunk's place in the chip `at` and its slot
// there; false stops the pass. False for a page not granted.
template<typename Entry>
static bool npf_link_entries(const NpfLink &link, const volatile TtNpfStores &stores, uint32_t ratio, Entry &&entry) {
    const volatile uint32_t *pages = (const volatile uint32_t *)link.tables;
    uint32_t i = 0;
    return npf_link_made(link, stores, ratio, [&](const Dsv41NewKeys &news) {
        for (uint32_t e = news.entry; e < news.entry + news.keys; ++e, ++i) {
            const uint32_t page = pages[e / TT_DSV41_KV_PAGE_ENTRIES];
            if (page == 0u || !entry(i, dsv41_kv_chunk(page, e), e % TT_DSV41_KV_CHUNK_ENTRIES)) {
                return false;
            }
        }
        return true;
    });
}
// An entry's exponents and datums in its chunk at `chunk`, and in its place in a piece.
constexpr uint32_t npf_link_entry_exps = TT_DSV41_ATTN_CHUNKS;
constexpr uint32_t npf_link_entry_datums = TT_DSV41_KV_ENTRY_BYTES - TT_DSV41_ATTN_CHUNKS;
constexpr uint32_t npf_link_chunk_exps_at(uint32_t slot) {
    return slot * npf_link_entry_exps;
}
constexpr uint32_t npf_link_chunk_datums_at(uint32_t slot) {
    return TT_DSV41_KV_CHUNK_ENTRIES * npf_link_entry_exps + slot * npf_link_entry_datums;
}
constexpr uint32_t npf_link_piece_exps_at(uint32_t slot) {
    return slot % 2u * npf_link_entry_exps;
}

// Where row `row`'s piece j lies in the tile (its record's after its own), and its parts in its own last piece.
static uint32_t npf_link_frame(const NpfLink &link, uint32_t row, uint32_t j) {
    return npf_link_frame_at(link, row) + j * TT_NPF_LINK_SLOT_BYTES;
}
// The pieces of a job's row among a row's places: its own unless its record goes alone, then its record's.
struct NpfLinkPieces {
    uint32_t first, end;
};
static NpfLinkPieces npf_link_pieces(const volatile TtNpfLinkJob &job) {
    return {job.record == TT_NPF_LINK_RECORD_ALONE ? TT_NPF_LINK_PIECES : 0u,
            TT_NPF_LINK_PIECES + (job.record == TT_NPF_LINK_RECORD_NONE ? 0u : 1u)};
}
constexpr uint32_t npf_link_x_at = TT_NPF_LINK_STREAMS_REST, npf_link_selection_at = npf_link_x_at + TT_NPF_ROW_BYTES;

// A sender's end of its pump's TX ring: the pieces it has sent, the pump's credit and the cycles it waited for it.
struct NpfLinkOut {
    const volatile TtNpfLinkJob &job;
    const NpfLink &link;
    uint32_t sent = 0, credit = 0, waited = 0;
    // The piece at `frame` to the ring once the credit leaves it a slot, its tail's tags written last.
    void piece(uint32_t frame, uint32_t id) {
        const uint32_t lap = wall_clock();
        while (sent - credit >= job.slots) {
            credit = poll_word(job.line_addr + 4u) == job.xfer_nonce ? PHYS_RD32(job.line_addr) : credit;
        }
        waited += wall_clock() - lap;
        const uint32_t tag = tt_pump_piece_tag(job.tx_tag, sent);
        volatile uint32_t *tail = (volatile uint32_t *)(frame + TT_NPF_LINK_PAYLOAD);
        for (uint32_t w = 1; w < TT_NPF_LINK_TAIL_BYTES / 4u; ++w) {
            tail[w] = 0u;
        }
        tail[0] = tag;
        store_settled(uint32_t(&tail[4]), tag);
        noc_write(link.noc, link.local, job.pump_coord, TT_ETH_TX_ADDR + sent % job.slots * TT_NPF_LINK_SLOT_BYTES,
                  frame, TT_NPF_LINK_PAYLOAD + TT_NPF_LINK_TAIL_BYTES, id, true);
        ++sent;
    }
    // The pass's segment table from the stores, a piece.
    void header(const volatile TtNpfStores &stores) {
        const uint32_t table = npf_link_frame(link, 0u, 0u);
        noc_read(NOC0_BASE, noc_local_coord(NOC0_BASE), stores.read[0][1], stores.segments_addr, table,
                 TT_NPF_SEGMENTS_BYTES, npf_read_id);
        npf_wait_reads(npf_read_id);
        piece(table, npf_write_id);
        noc_wait_accepted(link.noc, NOC_WRITE_BUF);
        (void)npf_wait_id(link.noc, npf_write_id);
    }
};

// A lander's end of its pump's RX ring: the pieces it has taken, those the pump's line has counted in, and the
// cycles it waited for pieces and for their reads.
struct NpfLinkIn {
    const volatile TtNpfLinkJob &job;
    const NpfLink &link;
    uint32_t took = 0, landed = 0, waited = 0, waited_reads = 0;
    // The next piece from the ring to `frame` once the pump's line counts it in.
    void piece(uint32_t frame) {
        const uint32_t lap = wall_clock();
        while (landed - took == 0u) {
            landed = poll_word(job.line_addr + 4u) == job.xfer_nonce ? PHYS_RD32(job.line_addr) : landed;
        }
        waited += wall_clock() - lap;
        noc_read(link.noc, link.local, job.pump_coord, TT_ETH_RX_ADDR + took % job.slots * TT_NPF_LINK_SLOT_BYTES,
                 frame, TT_NPF_LINK_PAYLOAD, npf_read_id);
        ++took;
    }
    // The pump's taken line, the sender's credit, once the pieces read are out of the ring.
    void taken() {
        volatile uint32_t *line = (volatile uint32_t *)job.work_addr;
        const uint32_t lap = wall_clock();
        noc_wait_reads(link.noc, npf_read_id);
        noc_wait_accepted(link.noc, NOC_WRITE_BUF);
        (void)npf_wait_id(link.noc, npf_gather_id);
        line[1] = job.xfer_nonce;
        store_settled(uint32_t(line), took);
        noc_write(link.noc, link.local, job.pump_coord, TT_PUMP_TAKEN_ADDR, uint32_t(line), 16u, npf_gather_id, true);
        waited_reads += wall_clock() - lap;
    }
    // The pass's segment table, a piece, to the stores, each segment's table the job's shift on.
    void header(const volatile TtNpfStores &stores) {
        const uint32_t table = npf_link_frame(link, 0u, 0u);
        piece(table);
        taken();
        FENCE(); // The piece landed behind the data cache.
        const uint32_t count = *(const volatile uint32_t *)table, copies = ((const volatile uint32_t *)table)[1];
        volatile TtNpfSegment *g = (volatile TtNpfSegment *)(table + 64u);
        for (uint32_t s = 0; job.shift != 0u && s < count && s < TT_NPF_PASS_SEGMENTS; ++s) {
            g[s].table += job.shift;
        }
        volatile TtNpfCopy *copy = (volatile TtNpfCopy *)(g + count);
        for (uint32_t s = 0;
             job.shift != 0u && count <= TT_NPF_PASS_SEGMENTS && s < copies && s < TT_NPF_PASS_SEGMENTS - count; ++s) {
            copy[s].from += job.shift;
            copy[s].to += job.shift;
        }
        settle(table + TT_NPF_SEGMENTS_BYTES - 4u);
        noc_write(NOC0_BASE, noc_local_coord(NOC0_BASE), stores.write[0], stores.segments_addr, table,
                  TT_NPF_SEGMENTS_BYTES, npf_write_id, true);
        noc_wait_accepted(NOC0_BASE, NOC_WRITE_BUF);
        (void)npf_wait_id(NOC0_BASE, npf_write_id);
    }
};

static void npf_send(const volatile TtNpfLinkJob &job) {
    constexpr uint32_t channels = TT_BH_DRAM_CHANNELS, endpoints = TT_BH_DRAM_ENDPOINTS, pieces = TT_NPF_LINK_PIECES;
    constexpr uint32_t payload = TT_NPF_LINK_PAYLOAD, streams = TT_NPF_STREAMS_BYTES;
    constexpr uint32_t stream_pieces = TT_NPF_LINK_STREAM_PIECES;
    const NpfLink link = npf_link(job);
    if (!link.ok) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    const uint32_t local = noc_local_coord(NOC0_BASE);
    const bool planned = job.go_addr != 0u;
    const NpfLinkPieces of_row = npf_link_pieces(job);
    const volatile TtNpfGo &go = *(const volatile TtNpfGo *)job.go_addr;
    volatile uint32_t *token = (volatile uint32_t *)link.ids;
    NpfLinkOut out{job, link};
    uint32_t waited_go = 0, waited_reads = 0, waited_writes = 0;
    const uint32_t begin = wall_clock();
    for (uint32_t pass = 0; pass < (planned ? job.passes : 1u); ++pass) {
        const uint32_t asked = wall_clock();
        while (planned && go.pass < pass + 1u) {
        }
        waited_go += wall_clock() - asked;
        const volatile TtNpfStores &stores = npf_stores(job.stores_addr, planned, pass);
        const auto fetch = [&](uint32_t row) {
            const uint32_t index = row / channels, coord = stores.read[row % channels][index % endpoints];
            const uint32_t id = npf_read_id + row % 2u;
            if (of_row.end > pieces) {
                noc_read(NOC0_BASE, local, coord, stores.oa_addr + index * TT_NPF_ENGRAM_RECORD_BYTES,
                         npf_link_frame(link, row, pieces), TT_NPF_ENGRAM_RECORD_BYTES, id);
            }
            if (of_row.first != 0u) {
                return;
            }
            // The row's streams and x: the pass's stores', or its token's in the table, or the staged row's.
            const bool tabled = job.embed_addr != 0u, staged = tabled && npf_token_staged(token[row]);
            const uint32_t t = tabled ? token[row] - (staged ? TT_NPF_TOKEN_STAGED : 0u) : 0u, entry = t / channels;
            const uint32_t table = staged ? TT_NPF_TABLE_STAGED_ADDR : job.embed_addr;
            const uint32_t held = tabled ? stores.read[t % channels][entry % endpoints] : coord;
            const uint32_t from = tabled ? table + entry * TT_NPF_EMBED_BYTES : stores.streams_addr + index * streams;
            const uint32_t x_from = tabled ? from + streams : stores.x_addr + index * TT_NPF_ROW_BYTES;
            for (uint32_t j = 0; j < stream_pieces; ++j) {
                noc_read(NOC0_BASE, local, held, from + j * payload, npf_link_frame(link, row, j), payload, id);
            }
            const uint32_t last = npf_link_frame(link, row, stream_pieces);
            noc_read(NOC0_BASE, local, held, from + stream_pieces * payload, last, TT_NPF_LINK_STREAMS_REST, id);
            noc_read(NOC0_BASE, local, held, x_from, last + npf_link_x_at, TT_NPF_ROW_BYTES, id);
            if (job.selected) {
                noc_read(NOC0_BASE, local, coord, stores.selected_addr + index * TT_NPF_SELECTION_BYTES,
                         last + npf_link_selection_at, TT_NPF_SELECTION_BYTES, id);
            }
        };
        const auto send = [&](uint32_t row) {
            for (uint32_t j = of_row.first; j < of_row.end; ++j) {
                out.piece(npf_link_frame(link, row, j), npf_write_id + row % 2u);
            }
        };
        if (job.header) {
            out.header(stores);
        }
        // An embedding link's rows' tokens, from their records' lines.
        bool known = true;
        for (uint32_t first = 0; job.embed_addr != 0u && first < job.rows; first += TT_NPF_LINK_LINES) {
            const uint32_t n = job.rows - first < TT_NPF_LINK_LINES ? job.rows - first : TT_NPF_LINK_LINES;
            for (uint32_t i = 0; i < n; ++i) {
                const uint32_t index = (first + i) / channels;
                noc_read(NOC0_BASE, local, stores.read[(first + i) % channels][index % endpoints],
                         stores.oa_addr + index * TT_NPF_ENGRAM_RECORD_BYTES + TT_NPF_ENGRAM_X_BYTES,
                         link.lines + i * 64u, 64u, npf_gather_id);
            }
            npf_wait_reads(npf_gather_id);
            FENCE(); // The lines landed behind the data cache.
            for (uint32_t i = 0; i < n; ++i) {
                const uint32_t t = ((const volatile uint32_t *)(link.lines + i * 64u))[TT_NPF_LINE_TOKEN];
                known = known && (t < job.tokens || npf_token_staged(t));
                token[first + i] = t;
            }
        }
        if (!known) {
            ep32_fail(TT_EP32_ERROR_JOB);
            return;
        }
        for (uint32_t row = 0; row <= job.rows; ++row) {
            uint32_t lap = wall_clock();
            // The row two before has left its pieces' place.
            noc_wait_accepted(link.noc, NOC_WRITE_BUF);
            (void)npf_wait_id(link.noc, npf_write_id + row % 2u);
            waited_writes += wall_clock() - lap;
            if (row < job.rows) {
                fetch(row);
            }
            if (row == 0u) {
                continue;
            }
            lap = wall_clock();
            npf_wait_reads(npf_read_id + (row - 1u) % 2u);
            waited_reads += wall_clock() - lap;
            send(row - 1u);
        }
        noc_wait_accepted(link.noc, NOC_WRITE_BUF);
        (void)npf_wait_id(link.noc, npf_write_id);
        (void)npf_wait_id(link.noc, npf_write_id + 1u);
        // The pass's new entries from the chip's pages, a piece read and then sent, in the first frame.
        const uint32_t frame = npf_link_frame(link, 0u, 0u);
        uint32_t entries = 0;
        const auto piece_out = [&] {
            npf_wait_reads(npf_read_id);
            noc_wait_accepted(link.noc, NOC_WRITE_BUF);
            (void)npf_wait_id(link.noc, npf_write_id);
            out.piece(frame, npf_write_id);
        };
        const bool ok =
            job.entries == 0u ||
            npf_link_entries(link, stores, job.entries, [&](uint32_t i, TtDsv41DramChunk at, uint32_t slot) {
                const uint32_t to = frame + i % TT_NPF_LINK_PIECE_ENTRIES * TT_NPF_LINK_ENTRY_BYTES;
                if (i && i % TT_NPF_LINK_PIECE_ENTRIES == 0u) {
                    piece_out();
                    noc_wait_accepted(link.noc, NOC_WRITE_BUF);
                    (void)npf_wait_id(link.noc, npf_write_id);
                }
                const uint32_t coord = stores.read[at.channel][1];
                noc_read(NOC0_BASE, local, coord, at.addr + npf_link_chunk_exps_at(slot),
                         to + npf_link_piece_exps_at(slot), npf_link_entry_exps, npf_read_id);
                noc_read(NOC0_BASE, local, coord, at.addr + npf_link_chunk_datums_at(slot), to + 64u,
                         npf_link_entry_datums, npf_read_id);
                entries = i + 1u;
                return true;
            });
        if (!ok) {
            ep32_fail(TT_EP32_ERROR_JOB);
            return;
        }
        if (entries) {
            piece_out();
            noc_wait_accepted(link.noc, NOC_WRITE_BUF);
            (void)npf_wait_id(link.noc, npf_write_id);
        }
        if (planned) {
            npf_answer(job.go_addr, pass, job.done_coord, job.done_addr);
        }
    }
    volatile uint32_t *cycles = (volatile uint32_t *)job.cycles_addr;
    cycles[0] = wall_clock() - begin;
    cycles[1] = waited_go;
    cycles[2] = waited_reads;
    cycles[3] = waited_writes;
    cycles[4] = out.waited;
}

static void npf_land(const volatile TtNpfLinkJob &job) {
    constexpr uint32_t channels = TT_BH_DRAM_CHANNELS, pieces = TT_NPF_LINK_PIECES, payload = TT_NPF_LINK_PAYLOAD;
    constexpr uint32_t streams = TT_NPF_STREAMS_BYTES, stream_pieces = TT_NPF_LINK_STREAM_PIECES;
    const NpfLink link = npf_link(job);
    if (!link.ok) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    const uint32_t local = noc_local_coord(NOC0_BASE);
    const bool planned = job.go_addr != 0u;
    const NpfLinkPieces of_row = npf_link_pieces(job);
    const volatile TtNpfGo &go = *(const volatile TtNpfGo *)job.go_addr;
    NpfLinkIn in{job, link};
    uint32_t waited_go = 0, waited_writes = 0;
    const uint32_t begin = wall_clock();
    for (uint32_t pass = 0; pass < (planned ? job.passes : 1u); ++pass) {
        const uint32_t asked = wall_clock();
        while (planned && go.pass < pass + 1u) {
        }
        waited_go += wall_clock() - asked;
        const volatile TtNpfStores &stores = npf_stores(job.stores_addr, planned, pass);
        if (job.header) {
            in.header(stores);
        }
        for (uint32_t row = 0; row < job.rows; ++row) {
            const uint32_t id = npf_write_id + row % 2u;
            uint32_t lap = wall_clock();
            // The row two before has left its pieces' place for DRAM.
            noc_wait_accepted(NOC0_BASE, NOC_WRITE_BUF);
            (void)npf_wait_id(NOC0_BASE, id);
            waited_writes += wall_clock() - lap;
            // The row's pieces from the pump's ring as its line counts them in.
            for (uint32_t j = of_row.first; j < of_row.end; ++j) {
                in.piece(npf_link_frame(link, row, j));
            }
            in.taken();
            const uint32_t index = row / channels, coord = stores.write[row % channels];
            const uint32_t to = stores.streams_addr + index * streams;
            if (of_row.end > pieces) {
                noc_write(NOC0_BASE, local, coord, stores.oa_addr + index * TT_NPF_ENGRAM_RECORD_BYTES,
                          npf_link_frame(link, row, pieces), TT_NPF_ENGRAM_RECORD_BYTES, id, true);
            }
            if (of_row.first != 0u) {
                continue;
            }
            for (uint32_t j = 0; j < stream_pieces; ++j) {
                noc_write(NOC0_BASE, local, coord, to + j * payload, npf_link_frame(link, row, j), payload, id, true);
            }
            const uint32_t last = npf_link_frame(link, row, stream_pieces);
            noc_write(NOC0_BASE, local, coord, to + stream_pieces * payload, last, TT_NPF_LINK_STREAMS_REST, id, true);
            noc_write(NOC0_BASE, local, coord, stores.x_addr + index * TT_NPF_ROW_BYTES, last + npf_link_x_at,
                      TT_NPF_ROW_BYTES, id, true);
            if (job.selected) {
                noc_write(NOC0_BASE, local, coord, stores.selected_addr + index * TT_NPF_SELECTION_BYTES,
                          last + npf_link_selection_at, TT_NPF_SELECTION_BYTES, id, true);
            }
        }
        noc_wait_accepted(NOC0_BASE, NOC_WRITE_BUF);
        (void)npf_wait_id(NOC0_BASE, npf_write_id);
        (void)npf_wait_id(NOC0_BASE, npf_write_id + 1u);
        // The pass's new entries into the chip's pages, a piece taken and then written, in the first frame.
        const uint32_t frame = npf_link_frame(link, 0u, 0u);
        const bool ok =
            job.entries == 0u ||
            (npf_link_copies(link, stores, job.entries, true, false) &&
             npf_link_entries(link, stores, job.entries, [&](uint32_t i, TtDsv41DramChunk at, uint32_t slot) {
                 const uint32_t from = frame + i % TT_NPF_LINK_PIECE_ENTRIES * TT_NPF_LINK_ENTRY_BYTES;
                 if (i % TT_NPF_LINK_PIECE_ENTRIES == 0u) {
                     noc_wait_accepted(NOC0_BASE, NOC_WRITE_BUF);
                     (void)npf_wait_id(NOC0_BASE, npf_write_id);
                     in.piece(frame);
                     in.taken();
                 }
                 const uint32_t coord = stores.write[at.channel];
                 noc_write(NOC0_BASE, local, coord, at.addr + npf_link_chunk_exps_at(slot),
                           from + npf_link_piece_exps_at(slot), npf_link_entry_exps, npf_write_id, true);
                 noc_write(NOC0_BASE, local, coord, at.addr + npf_link_chunk_datums_at(slot), from + 64u,
                           npf_link_entry_datums, npf_write_id, true);
                 return true;
             }));
        if (!ok) {
            ep32_fail(TT_EP32_ERROR_JOB);
            return;
        }
        noc_wait_accepted(NOC0_BASE, NOC_WRITE_BUF);
        (void)npf_wait_id(NOC0_BASE, npf_write_id);
        if (planned) {
            npf_answer(job.go_addr, pass, job.done_coord, job.done_addr);
        }
    }
    noc_wait_accepted(link.noc, NOC_WRITE_BUF);
    (void)npf_wait_id(link.noc, npf_gather_id);
    volatile uint32_t *cycles = (volatile uint32_t *)job.cycles_addr;
    cycles[0] = wall_clock() - begin;
    cycles[1] = waited_go;
    cycles[2] = in.waited_reads;
    cycles[3] = waited_writes;
    cycles[4] = in.waited;
}

// A record's place in a chip's DRAM: its channel, the endpoint a tile reads it by, and its address.
struct NpfLinkRecord {
    uint32_t channel, endpoint, addr;
};
// `count` records of `bytes` each as a link's pieces: `per` whole records a piece, or a larger record's `parts`
// pieces.
struct NpfLinkRun {
    uint32_t count, bytes, per, parts, pieces;
};
static NpfLinkRun npf_link_run(uint32_t count, uint32_t bytes) {
    const uint32_t per = bytes < TT_NPF_LINK_PAYLOAD ? TT_NPF_LINK_PAYLOAD / bytes : 1u;
    const uint32_t parts = (bytes + TT_NPF_LINK_PAYLOAD - 1u) / TT_NPF_LINK_PAYLOAD;
    return {count, bytes, per, parts, npf_link_record_pieces(count, bytes)};
}
// Piece n's frame of a run, one of two in turn, and what it holds: `part`(record, at, to, size) for each of its
// records' `size` bytes from `at` of the record, which lie at `to` of the tile.
template<typename Part>
static void npf_link_piece(const NpfLink &link, const NpfLinkRun &run, uint32_t n, Part &&part) {
    const uint32_t first = n / run.parts * run.per, at = n % run.parts * TT_NPF_LINK_PAYLOAD;
    const uint32_t size = run.bytes - at < TT_NPF_LINK_PAYLOAD ? run.bytes - at : TT_NPF_LINK_PAYLOAD;
    for (uint32_t k = 0; k < run.per && first + k < run.count; ++k) {
        part(first + k, at, npf_link_frame(link, n, 0u) + k * run.bytes, size);
    }
}
// A run's records from this chip's DRAM, record i at `place`(i), to the link: a piece read while the one before is
// sent.
template<typename Place>
static void npf_link_records_out(NpfLinkOut &out, const volatile TtNpfStores &stores, const NpfLinkRun &run,
                                 Place &&place) {
    const uint32_t local = noc_local_coord(NOC0_BASE);
    for (uint32_t n = 0; n <= run.pieces; ++n) {
        // The piece two before has left its frame.
        noc_wait_accepted(out.link.noc, NOC_WRITE_BUF);
        (void)npf_wait_id(out.link.noc, npf_write_id + n % 2u);
        if (n < run.pieces) {
            npf_link_piece(out.link, run, n, [&](uint32_t i, uint32_t at, uint32_t to, uint32_t size) {
                const NpfLinkRecord from = place(i);
                noc_read(NOC0_BASE, local, stores.read[from.channel][from.endpoint], from.addr + at, to, size,
                         npf_read_id + n % 2u);
            });
        }
        if (n == 0u) {
            continue;
        }
        npf_wait_reads(npf_read_id + (n - 1u) % 2u);
        out.piece(npf_link_frame(out.link, n - 1u, 0u), npf_write_id + (n - 1u) % 2u);
    }
    noc_wait_accepted(out.link.noc, NOC_WRITE_BUF);
    (void)npf_wait_id(out.link.noc, npf_write_id);
    (void)npf_wait_id(out.link.noc, npf_write_id + 1u);
}
// A run's records from the link to this chip's DRAM, record i at `place`(i).
template<typename Place>
static void npf_link_records_in(NpfLinkIn &in, const volatile TtNpfStores &stores, const NpfLinkRun &run,
                                Place &&place) {
    const uint32_t local = noc_local_coord(NOC0_BASE);
    for (uint32_t n = 0; n < run.pieces; ++n) {
        // The piece two before has left its frame for DRAM.
        noc_wait_accepted(NOC0_BASE, NOC_WRITE_BUF);
        (void)npf_wait_id(NOC0_BASE, npf_write_id + n % 2u);
        in.piece(npf_link_frame(in.link, n, 0u));
        in.taken();
        npf_link_piece(in.link, run, n, [&](uint32_t i, uint32_t at, uint32_t from, uint32_t size) {
            const NpfLinkRecord to = place(i);
            noc_write(NOC0_BASE, local, stores.write[to.channel], to.addr + at, from, size, npf_write_id + n % 2u,
                      true);
        });
    }
    noc_wait_accepted(NOC0_BASE, NOC_WRITE_BUF);
    (void)npf_wait_id(NOC0_BASE, npf_write_id);
    (void)npf_wait_id(NOC0_BASE, npf_write_id + 1u);
}

// A scan chip's link, either end (TtNpfLinkJob's scan): a pass's records between the two chips' DRAM at each
// one's stores, under a plan tile.
static void npf_scan_link(const volatile TtNpfLinkJob &job) {
    constexpr uint32_t channels = TT_BH_DRAM_CHANNELS, endpoints = TT_BH_DRAM_ENDPOINTS;
    constexpr uint32_t page_chunks = 2u * TT_DSV41_INDEX_PAGE_GROUPS, chunk_keys = TT_DSV41_INDEX_CHUNK_KEYS;
    const NpfLink link = npf_link(job);
    const bool sends = job.kind == TT_EP32_KIND_NPF_SEND, operands = job.scan == TT_NPF_LINK_SCAN_OPERANDS;
    if (!link.ok || job.go_addr == 0u || job.rows % TT_NPF_SCAN_ROWS || (operands && job.entries == 0u)) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    const volatile TtNpfGo &go = *(const volatile TtNpfGo *)job.go_addr;
    const volatile uint32_t *pages = (const volatile uint32_t *)(link.tables + TT_NPF_KV_TABLE_BYTES);
    NpfLinkOut out{job, link};
    NpfLinkIn in{job, link};
    uint32_t waited_go = 0;
    const uint32_t begin = wall_clock();
    for (uint32_t pass = 0; pass < job.passes; ++pass) {
        const uint32_t asked = wall_clock();
        while (go.pass < pass + 1u) {
        }
        waited_go += wall_clock() - asked;
        const volatile TtNpfStores &stores = npf_stores(job.stores_addr, true, pass);
        const auto move = [&](uint32_t count, uint32_t bytes, auto &&place) {
            const NpfLinkRun run = npf_link_run(count, bytes);
            if (sends) {
                npf_link_records_out(out, stores, run, place);
                return;
            }
            npf_link_records_in(in, stores, run, place);
        };
        // A record a row or a quad, record i in channel i % 8.
        const auto rows_move = [&](uint32_t count, uint32_t bytes, uint32_t addr) {
            move(count, bytes, [&](uint32_t i) {
                return NpfLinkRecord{i % channels, i / channels % endpoints, addr + i / channels * bytes};
            });
        };
        if (!operands) {
            rows_move(job.rows, TT_NPF_SELECTION_BYTES, stores.selected_addr);
            npf_answer(job.go_addr, pass, job.done_coord, job.done_addr);
            continue;
        }
        if (sends) {
            out.header(stores);
        } else {
            in.header(stores);
        }
        rows_move(job.rows / TT_NPF_SCAN_ROWS, TT_NPF_SCAN_Q_BYTES, stores.scan_addr);
        // The index K chunks the pass's rows made, each segment's prompt's from its pages of this chip, a lander's
        // after the pass's copies.
        const bool copied = sends || npf_link_copies(link, stores, job.entries, false, true);
        const bool ok = copied && npf_link_made(link, stores, job.entries, [&](const Dsv41NewKeys &news) {
                            const uint32_t first = news.entry / chunk_keys, chunks = dsv41_new_key_chunks(news);
                            for (uint32_t n = first; n < first + chunks; ++n) {
                                if (n >= TT_NPF_INDEX_PAGES * page_chunks || pages[n / page_chunks] == 0u) {
                                    return false;
                                }
                            }
                            move(chunks, TT_DSV41_INDEX_CHUNK_BYTES, [&](uint32_t i) {
                                const TtDsv41DramChunk at =
                                    dsv41_index_page_chunk(pages[(first + i) / page_chunks], first + i);
                                return NpfLinkRecord{at.channel, 1u, at.addr};
                            });
                            return true;
                        });
        if (!ok) {
            ep32_fail(TT_EP32_ERROR_JOB);
            return;
        }
        npf_answer(job.go_addr, pass, job.done_coord, job.done_addr);
    }
    noc_wait_accepted(link.noc, NOC_WRITE_BUF);
    (void)npf_wait_id(link.noc, npf_gather_id);
    volatile uint32_t *cycles = (volatile uint32_t *)job.cycles_addr;
    cycles[0] = wall_clock() - begin;
    cycles[1] = waited_go;
    cycles[2] = in.waited_reads;
    cycles[3] = 0u;
    cycles[4] = sends ? out.waited : in.waited;
}

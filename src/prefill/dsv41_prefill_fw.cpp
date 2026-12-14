// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// The prefill image's jobs (dsv41_prefill_map.h), after decode's sources in the image's one translation unit
// (ep32_fw.cpp): decode's kernels are called, never changed.

#include "prefill/dsv41_prefill_map.h"

// The leaf's transactions: a gather's sections (PF_GATHER_ID + section, on each NoC it reads on), a task's read
// (PF_TASK_ID), the stream's strips in flight (PF_STREAM_ID + slot), a quad's asks (PF_ASK_ID) and the fill's reads
// in flight (PF_FILL_ID + slot: the loader's, idle while a job runs). Its pulls and writes take the shared roles'
// (DSV41_SHARED_POLL_ID, DSV41_SHARED_WRITE_ID).
#define PF_GATHER_ID 1u
// A window member's ring reads and writes, on NoC 0: its gathers are tile to tile, on NoC 1.
#define PF_RING_ID (PF_GATHER_ID + 1u)
#define PF_TASK_ID 3u
#define PF_STREAM_ID 5u
#define PF_ASK_ID 8u
#define PF_FILL_ID TT_EP32_LOAD_ID
constexpr uint32_t pf_gather_sections = 2u, pf_fill_slots = 4u;
static_assert(PF_GATHER_ID + pf_gather_sections <= PF_TASK_ID && PF_TASK_ID < DSV41_SHARED_POLL_ID &&
                  pf_fill_slots <= TT_EP32_LOAD_IDS && PF_STREAM_ID + TT_DSV41_PF_STREAM_SLOTS <= PF_ASK_ID &&
                  PF_ASK_ID < DSV41_SHARED_WRITE_ID && DSV41_SHARED_POLL_ID < PF_STREAM_ID &&
                  dsv41_unit_selected_tiles(1u) <= pf_gather_sections * TT_DSV41_KV_SECTION_TILES &&
                  2u * TT_DSV41_GATHER_KEYS < 256u && TT_DSV41_UNIT_MERGES * TT_DSV41_MERGE_OUT_BYTES % 64u == 0u,
              "a section's exponent and datum reads within one transaction's count on one NoC; a task's merges' "
              "outputs to DRAM in whole lines");

// The leaf's own transactions' outstanding counts cleared on both NoCs: a tile's NIU keeps them from image to image,
// and decode's casts leave theirs unusable on the NoC they went out on (its broadcast_id on NoC 1 is PF_ASK_ID's
// number).
static void pf_clear_ids() {
    const uint32_t nocs[2] = {NOC0_BASE, NOC1_BASE};
    for (uint32_t noc : nocs) {
        for (uint32_t id = PF_GATHER_ID; id <= PF_ASK_ID; ++id) {
            if (id != DSV41_SHARED_POLL_ID) {
                noc_clear_outstanding(noc, id);
            }
        }
        for (uint32_t slot = 0; slot < pf_fill_slots; ++slot) {
            noc_clear_outstanding(noc, PF_FILL_ID + slot);
        }
    }
}

// The gather's command buffers, TRISC0's alone (BRISC keeps NoC 0's read and write buffers for its pulls, lines and
// the stream, and NoC 1's read buffer); between gathers NoC 0's buffer 3 takes TRISC0's asks and task reads. From DRAM:
// the exponents' NoC and buffer, the datums' NoC and buffer. With every DRAM request on NoC 0 they are its buffers 2
// and 3; with decode's split, NoC 0's buffer 3 and NoC 1's write buffer, which pf_run_ok and pf_gather_read refuse.
struct PfGather {
    uint32_t exps_noc, exps_buf, noc, buf;
};
static PfGather pf_gather_of(const volatile TtDsv41PfRunJob &job) {
    return job.datums_noc ? PfGather{NOC0_BASE, 3u, NOC1_BASE, NOC_WRITE_BUF}
                          : PfGather{NOC0_BASE, NOC_ATOMIC_BUF, NOC0_BASE, 3u};
}
// From the chip's tiles (the cache's entries, the faces): a read goes on the NoC its tile's word of the member's
// table names (TT_DSV41_PF_NOC1: NoC 1), on TRISC0's two buffers there, one for the exponents and one for the datums
// (a read on two buffers in turn is 34 ns of the core, on one 53). On NoC 0 they are the DRAM gather's and the
// tasks'; on NoC 1 the second is the asks'. A word's NoC is arithmetic on its bit and the gather's loop reaches both
// buffers' registers off one pointer: with a branch there, or an address a register, the loop holds more values than
// the core has registers (15.6 us a task's issue for 12.2).
#define PF_TILE_BUF NOC_ATOMIC_BUF
#define PF_TILE_DATUMS_BUF 3u
constexpr uint32_t pf_tile_nocs[2] = {NOC0_BASE, NOC1_BASE};
static uint32_t pf_tile_on_noc1(uint32_t word) {
    return (word & TT_DSV41_PF_NOC1) / TT_DSV41_PF_NOC1;
}
static uint32_t pf_tile_noc(uint32_t word) {
    return NOC0_BASE + pf_tile_on_noc1(word) * (NOC1_BASE - NOC0_BASE);
}
// A quad's asks and the dealer's deals, tile to tile: off NoC 0, where the DRAM's strips run.
#define PF_DEAL_NOC NOC1_BASE
// TRISC0's words to BRISC are its deals (a row, a hold, the end) and, on a window member, a cue for an entry: this bit
// over which of the member's rows it is, the row's run above it.
constexpr uint32_t pf_cue = 1u << 16;
static_assert(pf_cue > TT_DSV41_PF_DEAL_END && TT_DSV41_PF_MAX_ROWS < pf_cue);
constexpr uint32_t pf_cue_word(uint32_t run, uint32_t t) {
    return pf_cue | run << 17 | t;
}

// A team's stream's DRAM side beside the leaf (TtDsv41PfRunJob): the strips issued, the bytes landed, each slot's
// bytes in flight. Where its time went (TtDsv41PfStat): the last service's time, whether it left a strip due with
// every slot in flight, the cycles so held, and the cycles its strips were issued past due with nothing holding them.
struct PfStream {
    uint32_t begin, issued, landed;
    uint32_t busy[TT_DSV41_PF_STREAM_SLOTS];
    uint32_t last, holding, held, late;
};

// The cycles from the stream's start at which its next strip is due.
static uint32_t pf_stream_due(const volatile TtDsv41PfRunJob &job, const PfStream &s) {
    const volatile TtDsv41PfStrip *strips = (const volatile TtDsv41PfStrip *)TT_DSV41_PF_STRIPS_ADDR;
    return s.issued / job.stream_strips * job.stream_cycles + strips[s.issued % job.stream_strips].due;
}

// The stream's landed strips counted and its due ones issued, each into a free slot of the ring.
static void pf_stream_service(const volatile TtDsv41PfRunJob &job, PfStream &s) {
    if (job.stream_cycles == 0u) {
        return;
    }
    const volatile TtDsv41PfStrip *strips = (const volatile TtDsv41PfStrip *)TT_DSV41_PF_STRIPS_ADDR;
    const uint32_t now = wall_clock() - s.begin;
    s.held += s.holding ? now - s.last : 0u;
    uint32_t in_flight = 0;
    for (uint32_t slot = 0; slot < TT_DSV41_PF_STREAM_SLOTS; ++slot) {
        if (s.busy[slot] && noc_idle(NOC0_BASE, PF_STREAM_ID + slot)) {
            s.landed += s.busy[slot];
            s.busy[slot] = 0u;
        }
        const volatile TtDsv41PfStrip &strip = strips[s.issued % job.stream_strips];
        const uint32_t due = pf_stream_due(job, s);
        if (s.busy[slot] || now < due) {
            in_flight += s.busy[slot] ? 1u : 0u;
            continue;
        }
        mvmul_read_strip(DramRef{strip.coord, strip.addr}, 0u, strip.bytes,
                         TT_DSV41_PF_STREAM_ADDR + slot * TT_DSV41_GATE_UP_STRIP_BYTES, PF_STREAM_ID + slot);
        s.busy[slot] = strip.bytes;
        s.late += s.holding ? 0u : now - due;
        ++s.issued;
        ++in_flight;
    }
    s.holding = in_flight == TT_DSV41_PF_STREAM_SLOTS && now >= pf_stream_due(job, s);
    s.last = now;
}

// The stream's strips in flight landed, uncounted: the job is over.
static void pf_stream_end(PfStream &s) {
    for (uint32_t slot = 0; slot < TT_DSV41_PF_STREAM_SLOTS; ++slot) {
        while (s.busy[slot] && !noc_idle(NOC0_BASE, PF_STREAM_ID + slot)) {
        }
        s.busy[slot] = 0u;
    }
}

// The member's fill (TtDsv41PfRunJob fills): its reads issued and landed, the slots in flight, and the cycles from
// its start to the last seen in.
struct PfFill {
    uint32_t begin, issued, landed, end;
    bool busy[pf_fill_slots];
};

// Whether a fill's read is one the lay has: whole DRAM chunks of a cache chunk, or one entry's exponents or datums
// (a cache's first entries, dealt an entry a tile), in L1 where its DRAM chunk has it mod 64.
static bool pf_fill_ok(const volatile TtDsv41PfFill &fill) {
    const uint32_t bytes = fill.bytes;
    const bool chunks = bytes != 0u && bytes % TT_DSV41_KV_CHUNK_BYTES == 0u && bytes <= TT_DSV41_PF_CHUNK_BYTES,
               entry = bytes == TT_DSV41_ATTN_CHUNKS || bytes == TT_DSV41_PF_ENTRY_DATUM_BYTES;
    return tt_bh_dram_tile(fill.coord) && (chunks || entry) && fill.addr % TT_DSV41_ATTN_CHUNKS == 0u &&
           fill.addr % 64u == fill.dst % 64u && (!chunks || fill.addr % 64u == 0u) &&
           fill.dst >= TT_DSV41_PF_CACHE_ADDR && fill.dst + bytes <= TT_EP32_OUTPUT_END &&
           uint64_t(fill.addr) + bytes <= TT_BH_DRAM_CHANNEL_BYTES;
}

// The fill's landed reads counted and its next ones issued, each under a free slot's transaction.
static void pf_fill_service(const volatile TtDsv41PfRunJob &job, PfFill &f) {
    if (f.landed == job.fills || wall_clock() - f.begin < job.fill_start) {
        return;
    }
    const volatile TtDsv41PfFill *fills = (const volatile TtDsv41PfFill *)TT_DSV41_PF_FILLS_ADDR;
    for (uint32_t slot = 0; slot < pf_fill_slots; ++slot) {
        if (f.busy[slot] && noc_idle(NOC0_BASE, PF_FILL_ID + slot)) {
            f.busy[slot] = false;
            ++f.landed;
        }
        if (f.busy[slot] || f.issued == job.fills) {
            continue;
        }
        const volatile TtDsv41PfFill &fill = fills[f.issued++];
        noc_read_to_l1_async_id(PF_FILL_ID + slot, fill.coord, fill.addr, fill.dst, fill.bytes);
        f.busy[slot] = true;
    }
    if (f.landed == job.fills) {
        f.end = wall_clock() - f.begin - job.fill_start;
    }
}

// The member's DRAM side between its tasks' parts: the stream's strips and the fill's reads.
struct PfDram {
    PfStream stream;
    PfFill fill;
};
static void pf_dram_service(const volatile TtDsv41PfRunJob &job, PfDram &dram) {
    pf_stream_service(job, dram.stream);
    pf_fill_service(job, dram.fill);
}

// A gather buffer as every read on it leaves it: a read into this tile, `bytes` long.
static void pf_gather_buffer(uint32_t noc, uint32_t buf, uint32_t bytes) {
    noc_wait_accepted(noc, buf);
    ::noc_wr(noc, buf, NOC_CTRL, NOC_CMD_RD);
    ::noc_wr(noc, buf, NOC_TARG_ADDR_MID, 0u);
    ::noc_wr(noc, buf, NOC_RET_ADDR_MID, 0u);
    ::noc_wr(noc, buf, NOC_RET_ADDR_HI, noc_local_coord(noc));
    ::noc_wr(noc, buf, NOC_AT_LEN_BE, bytes);
}

// A command buffer's registers; a read on it of `src` at tile or endpoint `coord` to `dst`, and its reads' length.
static volatile uint32_t *pf_buf_regs(uint32_t noc, uint32_t buf) {
    return (volatile uint32_t *)(noc + buf * NOC_CMD_BUF_OFFSET);
}
[[gnu::always_inline]] static inline void pf_buf_accepted(volatile uint32_t *regs) {
    while (regs[NOC_CMD_CTRL / 4u]) {
    }
}
[[gnu::always_inline]] static inline void pf_buf_read(volatile uint32_t *regs, uint32_t coord, uint32_t src,
                                                      uint32_t dst) {
    pf_buf_accepted(regs);
    regs[NOC_TARG_ADDR_LO / 4u] = src;
    regs[NOC_TARG_ADDR_HI / 4u] = coord;
    regs[NOC_RET_ADDR_LO / 4u] = dst;
    regs[NOC_CMD_CTRL / 4u] = 1u;
}
[[gnu::always_inline]] static inline void pf_buf_length(volatile uint32_t *regs, uint32_t bytes) {
    pf_buf_accepted(regs);
    regs[NOC_AT_LEN_BE / 4u] = bytes;
}

// A gather's read on `noc`'s buffer `buf`. DRAM on NoC 1 fails TT_EP32_ERROR_JOB and nothing is asked
// (tt_bh_dram_coord: DRAM is asked on NoC 0 only). A DRAM endpoint asked on both NoCs drops one NoC's requests
// (tt-metal's SYS-1419), and the chip's management core reads every bank's controller on NoC 0 each millisecond
// with no timeout: a read of its own that is dropped stops the chip.
[[gnu::always_inline]] static inline void pf_gather_read(uint32_t noc, uint32_t buf, uint32_t coord, uint32_t src,
                                                         uint32_t dst) {
    if (noc != NOC0_BASE && tt_bh_dram_tile(coord)) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    pf_buf_read(pf_buf_regs(noc, buf), coord, src, dst);
}

// Where the layer's entry `entry` is read from in DRAM: its chunk's endpoint and address in the entry's page of
// `table`, or with `first_page` (a launch's source's first page, pf_run_page) in that source's page of the entry
// (dsv41_pf_entry_page). Past what L1 holds the source is an entry's own (not built: a job is one or the other).
struct PfChunk {
    uint32_t coord, addr;
};
static PfChunk pf_chunk(const uint32_t (&coords)[8], const volatile uint32_t *table, uint32_t first_page,
                        uint32_t entry) {
    const uint32_t page = first_page ? dsv41_pf_entry_page(first_page, entry) : table[entry / TT_DSV41_KV_PAGE_ENTRIES];
    const TtDsv41DramChunk at = dsv41_kv_chunk(page, entry);
    return {coords[at.channel], at.addr};
}

// A section's `keys` entries of the cache at place `first` of the lay (their indices at `positions`, the cache tiles'
// words at `table`: a tile's coordinates and its NoC) to its staging of `slots` slots
// as decode's conversion takes it, the keys in their own order (a tile's read of a tile needs no congruence), under
// transaction `id` on each NoC: a run of consecutive entries of one DRAM chunk is two reads. `held` is the entries of
// each NoC's buffers' last reads. The slots past the keys are zeroed, as decode's gather leaves a short unit's.
static void pf_gather_chunked(const volatile uint32_t *positions, const volatile uint32_t *table, uint32_t first,
                              uint32_t slots, uint32_t keys, uint32_t staged, uint32_t id, uint32_t (&held)[2]) {
    constexpr uint32_t exps = TT_DSV41_ATTN_CHUNKS, datums = TT_DSV41_PF_ENTRY_DATUM_BYTES;
    for (uint32_t w = keys * exps; w < slots * exps; w += 4u) {
        PHYS_WR32(staged + w, 0u);
    }
    for (uint32_t w = keys * datums; w < slots * datums; w += 4u) {
        PHYS_WR32(staged + slots * exps + w, 0u);
    }
    if (keys < slots) {
        settle(staged + slots * (exps + datums) - 4u);
    }
    for (uint32_t noc : pf_tile_nocs) {
        noc_wait_accepted(noc, PF_TILE_BUF);
        noc_wait_accepted(noc, PF_TILE_DATUMS_BUF);
        ::noc_wr(noc, PF_TILE_BUF, NOC_PACKET_TAG, id << 10);
        ::noc_wr(noc, PF_TILE_DATUMS_BUF, NOC_PACKET_TAG, id << 10);
    }
    for (uint32_t k = 0, n = 0; k < keys; k += n) {
        const uint32_t entry = positions[k], left = dsv41_pf_cache_run(entry);
        for (n = 1u; n < left && k + n < keys && positions[k + n] == entry + n; ++n) {
        }
        const uint32_t place = dsv41_pf_cache_place(first, entry), word = table[dsv41_pf_cache_tile(place)],
                       coord = word & ~TT_DSV41_PF_NOC1, on = pf_tile_on_noc1(word);
        const TtDsv41PfCached at = dsv41_pf_cached(place);
        volatile uint32_t *const datums_regs = pf_buf_regs(pf_tile_noc(word), PF_TILE_DATUMS_BUF),
                                 *const exps_regs =
                                     datums_regs - (PF_TILE_DATUMS_BUF - PF_TILE_BUF) * NOC_CMD_BUF_OFFSET / 4u;
        if (held[on] != n) {
            pf_buf_length(exps_regs, n * exps);
            pf_buf_length(datums_regs, n * datums);
            held[on] = n;
        }
        pf_buf_read(exps_regs, coord, at.exps, staged + k * exps);
        pf_buf_read(datums_regs, coord, at.datums, staged + slots * exps + k * datums);
    }
}

// TRISC0's buffers for the chip's tiles taken by their last commands, on both NoCs.
static void pf_tile_buffers_accepted() {
    for (uint32_t noc : pf_tile_nocs) {
        noc_wait_accepted(noc, PF_TILE_BUF);
        noc_wait_accepted(noc, PF_TILE_DATUMS_BUF);
    }
}

// A section's `keys` entries (their indices at `positions`, in the pages of `table`) to its staging by NoC reads
// under transaction `id`, as decode's gather_section stages them: a key in the next slot of its exponents' parity
// mod 64, else of the other, its exponents' 64 B through `scratch` (noted in `fix`).
static void pf_gather_section(const PfGather &g, const uint32_t (&coords)[8], const volatile uint32_t *positions,
                              const volatile uint32_t *table, uint32_t first_page, uint32_t keys, uint32_t staged,
                              uint32_t id, uint32_t scratch, GatherFix &fix) {
    constexpr uint32_t exps = TT_DSV41_ATTN_CHUNKS, datums = TT_DSV41_KV_ENTRY_BYTES - exps;
    uint32_t next[2] = {0u, 1u};
    noc_wait_accepted(g.exps_noc, g.exps_buf);
    noc_wait_accepted(g.noc, g.buf);
    ::noc_wr(g.exps_noc, g.exps_buf, NOC_PACKET_TAG, id << 10);
    ::noc_wr(g.noc, g.buf, NOC_PACKET_TAG, id << 10);
    for (uint32_t k = 0; k < keys; ++k) {
        const uint32_t entry = positions[k], e = entry % TT_DSV41_KV_CHUNK_ENTRIES;
        const PfChunk at = pf_chunk(coords, table, first_page, entry);
        const uint32_t coord = at.coord, parity = e % 2u, own = next[parity] < keys;
        const uint32_t slot = own ? next[parity] : next[1u - parity];
        next[own ? parity : 1u - parity] += 2u;
        const uint32_t exp_addr = at.addr + e * exps;
        noc_wait_accepted(g.exps_noc, g.exps_buf);
        ::noc_wr(g.exps_noc, g.exps_buf, NOC_AT_LEN_BE, own ? exps : 64u);
        if (own) {
            pf_gather_read(g.exps_noc, g.exps_buf, coord, exp_addr, staged + slot * exps);
        } else {
            pf_gather_read(g.exps_noc, g.exps_buf, coord, exp_addr & ~63u, scratch + 64u * fix.n);
            fix.from[fix.n] = scratch + 64u * fix.n + exp_addr % 64u;
            fix.to[fix.n++] = staged + slot * exps;
        }
        pf_gather_read(g.noc, g.buf, coord, at.addr + TT_DSV41_KV_CHUNK_ENTRIES * exps + e * datums,
                       staged + keys * exps + slot * datums);
    }
}

// The tiles of a unit's `keys` selections.
static uint32_t pf_key_tiles(uint32_t keys) {
    return (keys + TT_MVMUL_TILE_DIM - 1u) / TT_MVMUL_TILE_DIM;
}

// Each of the conversion's sections of a unit of `tiles` tiles: f(section, its first key, its keys).
template<class F> static void pf_sections(uint32_t tiles, F f) {
    for (uint32_t s = 0, t = 0; t < tiles; ++s, t += TT_DSV41_KV_SECTION_TILES) {
        const uint32_t left = tiles - t;
        f(s, t * TT_MVMUL_TILE_DIM,
          (left < TT_DSV41_KV_SECTION_TILES ? left : TT_DSV41_KV_SECTION_TILES) * TT_MVMUL_TILE_DIM);
    }
}

// A task's `tiles` tiles of selections from DRAM to `staged` in the conversion's sections, each section's reads its
// own transaction's; `fix` gets each section's (none for a section the unit lacks). `first_page`: pf_chunk's.
static void pf_gather(const volatile TtDsv41PfRunJob &job, const PfGather &g, const volatile TtDsv41PfTask &task,
                      uint32_t first_page, uint32_t tiles, uint32_t staged, GatherFix (&fix)[pf_gather_sections]) {
    uint32_t coords[8];
    for (uint32_t c = 0; c < 8u; ++c) {
        coords[c] = job.kv_coord[c];
    }
    pf_gather_buffer(g.exps_noc, g.exps_buf, TT_DSV41_ATTN_CHUNKS);
    pf_gather_buffer(g.noc, g.buf, TT_DSV41_PF_ENTRY_DATUM_BYTES);
    for (GatherFix &f : fix) {
        f.n = 0;
    }
    pf_sections(tiles, [&](uint32_t s, uint32_t first, uint32_t keys) {
        pf_gather_section(g, coords, &task.positions[first], (const volatile uint32_t *)TT_DSV41_PF_TABLE_ADDR,
                          first_page, keys, staged + first * TT_DSV41_KV_ENTRY_BYTES, PF_GATHER_ID + s,
                          TT_DSV41_PF_SCRATCH_ADDR + s * TT_DSV41_GATHER_SCRATCH_BYTES / 2u, fix[s]);
    });
}

// A task's `keys` selections from the chip's L1 to `staged`, their tiles in the conversion's sections, each section's
// reads its own transaction's, the last ones taken by the buffers on return.
static void pf_gather_chunks(const volatile TtDsv41PfTask &task, uint32_t cache_first, uint32_t keys, uint32_t staged) {
    uint32_t held[2] = {0u, 0u};
    for (uint32_t noc : pf_tile_nocs) {
        pf_gather_buffer(noc, PF_TILE_BUF, 0u);
        pf_gather_buffer(noc, PF_TILE_DATUMS_BUF, 0u);
    }
    pf_sections(pf_key_tiles(keys), [&](uint32_t s, uint32_t first, uint32_t slots) {
        pf_gather_chunked(&task.positions[first], (const volatile uint32_t *)TT_DSV41_PF_TABLE_ADDR, cache_first, slots,
                          keys - first < slots ? keys - first : slots, staged + first * TT_DSV41_KV_ENTRY_BYTES,
                          PF_GATHER_ID + s, held);
    });
    pf_tile_buffers_accepted();
}

// A window member's lacked entries of a row, a run a face: the run's first position and its entries.
struct PfLacked {
    uint32_t runs;
    uint32_t at[TT_DSV41_PF_LACKED_FACES], count[TT_DSV41_PF_LACKED_FACES];
};

// The entries from `next` to `position` that the ring holds once the row at `position` is in, by face.
static void pf_lacked(uint32_t next, uint32_t position, PfLacked &lacked) {
    constexpr uint32_t entries = TT_DSV41_PF_FACE_ENTRIES;
    const uint32_t oldest = position + 1u > TT_DSV41_WINDOW_SLOTS ? position + 1u - TT_DSV41_WINDOW_SLOTS : 0u;
    lacked.runs = 0u;
    for (uint32_t p = next > oldest ? next : oldest; p <= position; ++lacked.runs) {
        const uint32_t left = entries - p % entries, rest = position + 1u - p;
        lacked.at[lacked.runs] = p;
        lacked.count[lacked.runs] = left < rest ? left : rest;
        p += lacked.count[lacked.runs];
    }
}

// The way a window member reads a face's tile: the tile and the NoC of the shorter way back from it (its word of the
// faces' table), on TRISC0's two buffers there, one for the flags and the exponents and one for the datums.
struct PfWay {
    uint32_t coord, noc;
};
static PfWay pf_way(uint32_t face) {
    const uint32_t word = ((const volatile uint32_t *)TT_DSV41_PF_FACE_TILES_ADDR)[dsv41_pf_face_tile(face)];
    return {word & ~TT_DSV41_PF_NOC1, pf_tile_noc(word)};
}

// A NoC's two window buffers as every read on them leaves them, under the window's transaction.
static void pf_way_buffers(uint32_t noc) {
    pf_gather_buffer(noc, PF_TILE_BUF, 0u);
    pf_gather_buffer(noc, PF_TILE_DATUMS_BUF, 0u);
    ::noc_wr(noc, PF_TILE_BUF, NOC_PACKET_TAG, PF_GATHER_ID << 10);
    ::noc_wr(noc, PF_TILE_DATUMS_BUF, NOC_PACKET_TAG, PF_GATHER_ID << 10);
}

// Whether a window's reads are in, on both NoCs.
static bool pf_window_landed() {
    pf_tile_buffers_accepted();
    return noc_idle(NOC0_BASE, PF_GATHER_ID) && noc_idle(NOC1_BASE, PF_GATHER_ID);
}

// The lacked runs of `missing`'s bits: each one's flags read from its face's tile to the gather's scratch (run r's
// from line r * TT_DSV41_PF_FACE_ENTRIES, an entry's at its place in its face) and awaited.
static void pf_flags_read(uint32_t slot, const PfLacked &lacked, uint32_t missing) {
    constexpr uint32_t entries = TT_DSV41_PF_FACE_ENTRIES;
    for (uint32_t r = 0; r < lacked.runs; ++r) {
        if (!(missing >> r & 1u)) {
            continue;
        }
        const uint32_t j = lacked.at[r] % entries;
        const PfWay way = pf_way(lacked.at[r] / entries);
        noc_wait_accepted(way.noc, PF_TILE_BUF);
        ::noc_wr(way.noc, PF_TILE_BUF, NOC_AT_LEN_BE, lacked.count[r] * 16u);
        pf_gather_read(way.noc, PF_TILE_BUF, way.coord, dsv41_pf_face_flag(slot, j),
                       TT_DSV41_PF_SCRATCH_ADDR + (r * entries + j) * 16u);
    }
    while (!pf_window_landed()) {
    }
    FENCE(); // The flags landed behind the data cache.
}

// Whether lacked run `r`'s flags, as last read, all carry the launch's nonce.
static bool pf_flags_in(const PfLacked &lacked, uint32_t r, uint32_t nonce) {
    constexpr uint32_t entries = TT_DSV41_PF_FACE_ENTRIES;
    const uint32_t first = TT_DSV41_PF_SCRATCH_ADDR + (r * entries + lacked.at[r] % entries) * 16u;
    for (uint32_t i = 0; i < lacked.count[r]; ++i) {
        if (PHYS_RD32(first + i * 16u) != nonce) {
            return false;
        }
    }
    return true;
}

// The window of a row at `position` into the member's one staging at `staged`, kept between its rows as the stream's
// ring (dsv41_pf_ring_entry), from the faces of slot `slot` under the launch's `nonce`: the entries it lacks, from
// `next` (the first position it does not hold) to the row's own, a run a face from the face's tile on the NoC of the
// shorter way back (pf_way), each read once its flags are in (the gate: a maker's flag lands after its entry, and a
// flag read is in before its entries are asked for), a run two reads; the reads are issued, not awaited
// (pf_window_landed). A slot past the row keeps the entry of TT_DSV41_WINDOW_SLOTS positions before. Returns the rounds
// of flag reads past the first.
static uint32_t pf_gather_window(uint32_t nonce, uint32_t slot, uint32_t position, uint32_t staged, uint32_t &next) {
    constexpr uint32_t exps = TT_DSV41_ATTN_CHUNKS, datums = TT_DSV41_WINDOW_ENTRY_BYTES - exps,
                       entries = TT_DSV41_PF_FACE_ENTRIES;
    const uint32_t face = dsv41_pf_face(slot);
    PfLacked lacked;
    pf_lacked(next, position, lacked);
    for (uint32_t noc : pf_tile_nocs) {
        pf_way_buffers(noc);
    }
    uint32_t rounds = 0;
    for (uint32_t missing = (1u << lacked.runs) - 1u; missing; ++rounds) {
        pf_flags_read(slot, lacked, missing);
        for (uint32_t r = 0; r < lacked.runs; ++r) {
            missing &= pf_flags_in(lacked, r, nonce) ? ~(1u << r) : ~0u;
        }
    }
    for (uint32_t r = 0; r < lacked.runs; ++r) {
        const uint32_t j = lacked.at[r] % entries;
        const PfWay way = pf_way(lacked.at[r] / entries);
        const TtDsv41PfStaged to = dsv41_pf_ring_entry(lacked.at[r]);
        noc_wait_accepted(way.noc, PF_TILE_BUF);
        ::noc_wr(way.noc, PF_TILE_BUF, NOC_AT_LEN_BE, lacked.count[r] * exps);
        noc_wait_accepted(way.noc, PF_TILE_DATUMS_BUF);
        ::noc_wr(way.noc, PF_TILE_DATUMS_BUF, NOC_AT_LEN_BE, lacked.count[r] * datums);
        pf_gather_read(way.noc, PF_TILE_BUF, way.coord, face + j * exps, staged + to.exps);
        pf_gather_read(way.noc, PF_TILE_DATUMS_BUF, way.coord, face + TT_DSV41_PF_FACE_EXPS_BYTES + j * datums,
                       staged + to.datums);
    }
    next = position + 1u;
    return rounds - 1u;
}

// The window unit's tiles' masked runs of a row at `position` (dsv41_window_run once the row itself is appended) to
// `runs`, a word a tile: lo | hi << 8.
static void pf_window_runs(uint32_t position, uint32_t runs) {
    for (uint32_t t = 0; t < TT_DSV41_WINDOW_TILES; ++t) {
        const Dsv41Run run = dsv41_window_run(position, position + 1u, t);
        PHYS_WR32(runs + 4u * t, run.lo | run.hi << 8);
    }
    settle(runs + 4u * (TT_DSV41_WINDOW_TILES - 1u));
}

// Whether a cached task's reads are in, on both NoCs.
static bool pf_cache_landed() {
    for (uint32_t s = 0; s < pf_gather_sections; ++s) {
        if (!noc_idle(NOC0_BASE, PF_GATHER_ID + s) || !noc_idle(NOC1_BASE, PF_GATHER_ID + s)) {
            return false;
        }
    }
    return true;
}

// Whether the gather in flight has landed on the NoCs it reads on.
static bool pf_gather_landed(const PfGather &g) {
    noc_wait_accepted(g.exps_noc, g.exps_buf);
    noc_wait_accepted(g.noc, g.buf);
    for (uint32_t s = 0; s < pf_gather_sections; ++s) {
        if (!noc_idle(g.exps_noc, PF_GATHER_ID + s) || !noc_idle(g.noc, PF_GATHER_ID + s)) {
            return false;
        }
    }
    return true;
}

static const volatile TtDsv41PfTask &pf_task(uint32_t t) {
    return *(const volatile TtDsv41PfTask *)dsv41_pf_task(t);
}

// The launch's steps by the tile's own loop line (TtDsv41Loop), as the host laid it, and the steps the tile has ended.
static uint32_t pf_steps() {
    return ((const volatile TtDsv41Loop *)TT_DSV41_LOOP_ADDR)->steps;
}
static void pf_steps_done(uint32_t steps) {
    ((volatile TtDsv41Loop *)TT_DSV41_LOOP_ADDR)->done = steps;
}

// Whether a line or table the host laid once a launch, under the nonce `launch`, is of the launch whose step the
// tile's job of ends `step_ends` runs under `step` (dsv41_pf_launch_runs).
static bool pf_launch_runs(uint32_t launch, uint32_t step, uint32_t step_ends) {
    return dsv41_pf_launch_runs(launch, step, step_ends, pf_steps());
}

// Of the `count` rows of the tile's chain's block from block row `first`, those that are rows of the step the tile's
// job of ends `step_ends` runs under `step`: the first of them (dsv41_pf_chain_rows_of), by the chain line the host
// lays on a chain's members and owners. A line of another launch, or one whose last step's rows are not a step's,
// fails the job.
static uint32_t pf_chain_rows(uint32_t step, uint32_t step_ends, uint32_t first, uint32_t count) {
    const volatile TtDsv41PfChainLine &line = *(const volatile TtDsv41PfChainLine *)TT_DSV41_PF_LINE_ADDR;
#if defined(TT_FW_PF_PARK)
    const uint32_t steps = *(const volatile uint32_t *)TT_DSV41_PF_LINE_STEPS_ADDR,
#else
    const uint32_t steps = dsv41_pf_launch_steps(step_ends, pf_steps()),
#endif
                   index = dsv41_pf_step_index(line.nonce, step, steps), rows = line.step_rows,
                   last_rows = line.last_rows;
    if (index == steps || !dsv41_pf_last_rows_ok(rows, last_rows)) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return count;
    }
    return dsv41_pf_chain_rows_of(index, steps, rows, last_rows, line.first_row + first, count);
}

// The owner's users that are no rows of the step its job runs, a bit a user: user u is its place's row u of the
// owner's (pf_chain_rows).
static uint32_t pf_users_none(const volatile TtDsv41OwnerJob &job) {
    const Dsv41Shape shape = dsv41_bench_shape(job.chip_users, job.user_rows, job.bench_wave_rows);
    uint32_t none = 0u;
    for (uint32_t u = 0; u < job.users; ++u) {
        const uint32_t row = dsv41_block_row(shape, job.place, job.owner % TT_DSV41_CHIP_OWNERS, u);
        none |= uint32_t(pf_chain_rows(job.nonce, job.step_ends, row, 1u) == 0u) << u;
    }
    return none;
}

// User u's route of the layer `nonce` as a row that is none takes it: no expert at any rank, every weight zero.
static void pf_route_none(uint32_t u, uint32_t nonce) {
    volatile TtDsv41Route &route = ((volatile TtDsv41Route *)TT_DSV41_OWNER_ROUTES_ADDR)[u];
    for (uint32_t k = 0; k < TT_DSV41_TOP_K; ++k) {
        route.expert[k] = TT_DSV41_NO_SLOT;
        route.slot[k] = uint16_t(TT_DSV41_NO_SLOT);
        route.weight[k] = 0.0f;
    }
    route.nonce = nonce;
}

// Repacker `index`'s row group's rows that are rows of the step its job runs: the group's first (pf_chain_rows).
static uint32_t pf_repack_rows(const volatile TtDsv41MoeJob &job, uint32_t index) {
    const Dsv41Shape &s = dsv41_job_shape;
    const uint32_t d = index / s.place_groups, g = index - d * s.place_groups;
    return pf_chain_rows(job.nonce, job.step_ends,
                         dsv41_chip_block_row(s, d, dsv41_pair_group_first(s, dsv41_window_pair, g)),
                         dsv41_repack_group_rows(s, g));
}

// The tile's stamp of the q sends' hold and the layer it is of (pf_q_held).
static uint32_t pf_q_stamp_layer, pf_q_stamp;

// Whether repacker `index`'s group's q pieces of `layer` are held yet (the q sends' hold, dsv41_prefill_map.h): the
// tile's wall clock is under its stamp of the layer, taken here at the first call for it, which its caller makes with
// the group's send gate open, plus the group's first row's place in the layer's deal order (its run row by the chain
// line) times the line's pace. No hold at a pace of 0 or by a line of another launch, which dsv41_q_repack fails by
// name, and none of a group whose first row is none (dsv41_pf_row_none): it sends no piece, and the layer's end
// would wait on its repack turn.
static bool pf_q_held(const volatile TtDsv41MoeJob &job, uint32_t index, uint32_t layer) {
    const volatile TtDsv41PfChainLine &line = *(const volatile TtDsv41PfChainLine *)TT_DSV41_PF_LINE_ADDR;
    const uint32_t pace = line.q_pace;
    if (pace == 0u || !pf_launch_runs(line.nonce, job.nonce, job.step_ends)) {
        return false;
    }
    const Dsv41Shape &s = dsv41_job_shape;
    const uint32_t d = index / s.place_groups, g = index - d * s.place_groups,
                   first = dsv41_chip_block_row(s, d, dsv41_pair_group_first(s, dsv41_window_pair, g));
    if (pf_chain_rows(job.nonce, job.step_ends, first, 1u) == 0u) {
        return false;
    }
    const uint32_t now = wall_clock();
    if (pf_q_stamp_layer != layer) {
        pf_q_stamp_layer = layer;
        pf_q_stamp = now;
    }
    return now - pf_q_stamp < dsv41_pf_q_hold(line.first_row + first, pace);
}

// Repacker `index`'s o pieces of its group's rows that are none, which no piece lands: zero, each its exponents and
// its datums, before the group's o repack.
static void pf_o_none(const volatile TtDsv41MoeJob &job, uint32_t index) {
    constexpr uint32_t exps = TT_DSV41_Q_PIECE_EXPS;
    const uint32_t rows = dsv41_repack_group_rows(dsv41_job_shape, index % dsv41_job_shape.place_groups);
    for (uint32_t slot = pf_repack_rows(job, index); slot < rows; ++slot) {
        sum_record_zero(dsv41_repack_o_exps(slot), exps);
        sum_record_zero(dsv41_repack_o_datums(slot), exps * TT_MVMUL_TILE_DIM);
    }
}

// A run job's runs over the launch's steps.
static uint32_t pf_runs(const volatile TtDsv41PfRunJob &job) {
    return dsv41_pf_launch_row(job.runs, pf_steps(), 0u);
}

// A run job's group (TtDsv41PfRunJob group), and of the run at `at` its layer of the step, its cohort and its row
// `row`'s position.
static uint32_t pf_run_group(const volatile TtDsv41PfRunJob &job) {
    return job.group ? job.group : 1u;
}
static uint32_t pf_run_layer(const volatile TtDsv41PfRunJob &job, uint32_t of_step) {
    return dsv41_pf_group_layer(pf_run_group(job), of_step);
}
static uint32_t pf_run_cohort(const volatile TtDsv41PfRunJob &job, const TtDsv41PfRunAt &at) {
    return dsv41_pf_group_cohort(pf_run_group(job), at.of_step);
}
static uint32_t pf_run_position(const volatile TtDsv41PfRunJob &job, const TtDsv41PfRunAt &at, uint32_t row) {
    return dsv41_pf_at_group_position(at, pf_run_group(job), job.position, job.rows, row);
}

// A reader's place `at` moved to launch row `row` of runs of `rows` rows, `step_runs` a step (dsv41_pf_run_of). A row
// its order does not give fails the job, the row and the place left at `order` as the reader `reader`'s
// (TtDsv41PfOrder). Returns whether the place is the row's.
static bool pf_run_to(TtDsv41PfRunAt &at, uint32_t step_runs, uint32_t rows, uint32_t row, uint32_t order,
                      TtDsv41PfReader reader) {
    if (dsv41_pf_run_reaches(at, rows, row)) {
        at = dsv41_pf_run_of(at, step_runs, rows, row);
        return true;
    }
    volatile TtDsv41PfOrder &found = *(volatile TtDsv41PfOrder *)order;
    found.reader = reader;
    found.at.run = at.run;
    found.at.step = at.step;
    found.at.of_step = at.of_step;
    found.at.first = at.first;
    store_settled((uint32_t)&found.row, row + 1u);
    ep32_fail(TT_EP32_ERROR_JOB);
    return false;
}

// A member's place moved to its launch row `row`, its stop on its own tile. In a part step the place first steps
// over the runs its quad took no row of (dsv41_pf_part_place).
static bool pf_member_to(const volatile TtDsv41PfRunJob &job, TtDsv41PfRunAt &at, uint32_t row,
                         TtDsv41PfReader reader) {
    at = dsv41_pf_part_place(at, pf_steps(), job.runs, job.rows, job.last_rows, row);
    return pf_run_to(at, job.runs, job.rows, row, TT_DSV41_PF_ORDER_ADDR, reader);
}

// The quad's count of asks to its line on the dealer (the window member's), acknowledged before the next.
static void pf_ask(const volatile TtDsv41PfRunJob &job, uint32_t asks) {
    store_settled(TT_DSV41_PF_ASK_OUT_ADDR, asks);
    noc_write_ordered_on(PF_DEAL_NOC, 3u, noc_local_coord(PF_DEAL_NOC), job.dealer, dsv41_pf_deal_ask(job.quad),
                         TT_DSV41_PF_ASK_OUT_ADDR, 16u, PF_ASK_ID);
    noc_wait_accepted(PF_DEAL_NOC, 3u);
    while (!noc_idle(PF_DEAL_NOC, PF_ASK_ID)) {
    }
}

// What the dealer's answer to the quad's ask `ask` deals, once its line holds it.
static uint32_t pf_dealt(uint32_t ask) {
    for (;;) {
        FENCE();
        const uint32_t word = PHYS_RD32(dsv41_pf_deal(ask));
        if (word >> 16 == ask + 1u) {
            return word & 0xFFFFu;
        }
    }
}

// A task's parts a job with rope_tiles reads from DRAM: its first line and its keys' lines; and the line of
// `position` of the plain RoPE table's tile `tile`, which lands as the first of the tile's four rows of the task. With
// `yarn` the line is the YaRN table's, read on the channel of the task of slot row `row`.
// With a row's selections in the selections' range (`selection`), a unit's keys' lines are its slice of them.
struct PfSelection {
    uint32_t coord, addr;
};
static void pf_task_parts_read(const volatile TtDsv41PfRunJob &job, uint32_t coord, uint32_t from, uint32_t to,
                               const PfSelection &selection) {
    constexpr uint32_t keys = TT_DSV41_PF_TASK_KEYS_AT;
    const uint32_t local = noc_local_coord(NOC0_BASE);
    noc_read_on(NOC0_BASE, 3u, local, coord, from, to, TT_DSV41_PF_TASK_ROPE_AT, PF_TASK_ID);
    if (selection.addr != 0u && job.unit != 0u) {
        noc_read_on(NOC0_BASE, 3u, local, selection.coord, selection.addr + dsv41_unit_first(job.unit) * 4u, to + keys,
                    dsv41_unit_keys(TT_DSV41_PF_ROW_KEYS, job.unit) * 4u, PF_TASK_ID);
        return;
    }
    noc_read_on(NOC0_BASE, 3u, local, coord, from + keys, to + keys, TT_DSV41_PF_TASK_BYTES - keys, PF_TASK_ID);
}
static void pf_rope_read(const volatile TtDsv41PfRunJob &job, uint32_t row, bool yarn, uint32_t position, uint32_t tile,
                         uint32_t to) {
    const uint32_t channel = yarn ? dsv41_pf_task_channel(row) : dsv41_pf_rope_channel(job.rope_tiles, tile),
                   table =
                       yarn ? job.rope_yarn + tile * TT_DSV41_ROPE_TILE_BYTES : uint32_t(dsv41_dram_plain_rope().addr);
    noc_read_on(NOC0_BASE, 3u, noc_local_coord(NOC0_BASE), job.kv_coord[channel], table + position * 64u,
                to + TT_DSV41_PF_TASK_ROPE_AT + tile * 4u * 64u, 64u, PF_TASK_ID);
}

// A task's RoPE rows from the lines its job's reads landed, each tile's row to its other three, and its position.
static void pf_task_rope(uint32_t to, uint32_t position) {
    for (uint32_t at = to + TT_DSV41_PF_TASK_ROPE_AT; at < to + TT_DSV41_PF_TASK_KEYS_AT; at += 4u * 64u) {
        for (uint32_t row = 1; row < 4u; ++row) {
            copy_words((void *)(at + row * 64u), (const volatile void *)at, 64u);
        }
    }
    PHYS_WR32(to + __builtin_offsetof(TtDsv41PfTask, position), position);
    settle(to + TT_DSV41_PF_TASK_KEYS_AT - 4u);
    settle(to + __builtin_offsetof(TtDsv41PfTask, position));
}

// A task's selections by the select-all rule (TtDsv41PfRunJob selects_all), the member's own of its row at
// `position` at its run's source's ratio `ratio`: the row's count, and the unit's positions of them, the rest zero as
// a host-laid task's.
static void pf_task_select(const volatile TtDsv41PfRunJob &job, uint32_t to, uint32_t position, uint32_t ratio) {
    volatile TtDsv41PfTask &task = *(volatile TtDsv41PfTask *)to;
    const uint32_t selected = dsv41_pf_select_all(position, ratio), first = dsv41_unit_first(job.unit),
                   keys = dsv41_unit_keys(selected, job.unit);
    for (uint32_t k = 0; job.unit != 0u && k < TT_DSV41_PF_UNIT_KEYS; ++k) {
        task.positions[k] = k < keys ? first + k : 0u;
    }
    task.selected = selected;
    settle((uint32_t)&task.positions[TT_DSV41_PF_UNIT_KEYS - 1u]);
    settle((uint32_t)&task.selected);
}

// A task whose selections are the selections' range's (pf_selection): a row's count, and the unit's slots past its
// slice zero as pf_task_select leaves them.
static void pf_task_laid(const volatile TtDsv41PfRunJob &job, uint32_t to) {
    volatile TtDsv41PfTask &task = *(volatile TtDsv41PfTask *)to;
    for (uint32_t k = dsv41_unit_keys(TT_DSV41_PF_ROW_KEYS, job.unit); job.unit != 0u && k < TT_DSV41_PF_UNIT_KEYS;
         ++k) {
        task.positions[k] = 0u;
    }
    task.selected = TT_DSV41_PF_ROW_KEYS;
    settle((uint32_t)&task.positions[TT_DSV41_PF_UNIT_KEYS - 1u]);
    settle((uint32_t)&task.selected);
}

// Where the selections of launch row `row` of the run at `at` lie (dsv41_pf_selection_dram), a row at `position`
// past the select-all rule at the run's source's ratio `ratio`; none (addr 0) for a row under the rule, and for one
// the range holds nothing for (a run before the job's select_layer, a step or a selecting set past the range's), which
// then fails as a task that names too many.
static PfSelection pf_selection(const volatile TtDsv41PfRunJob &job, const TtDsv41PfRunAt &at, uint32_t row,
                                uint32_t position, uint32_t ratio) {
    const uint32_t layer = pf_run_layer(job, at.of_step),
                   set = dsv41_pf_selection_set(job.index_layers[0], job.index_layers[1], job.select_layer, layer);
    if (ratio == 0u || layer < job.select_layer || dsv41_pf_select_all(position, ratio) <= TT_DSV41_PF_ROW_KEYS ||
        !dsv41_pf_selection_held(pf_steps(), at.step, set)) {
        return {0u, 0u};
    }
    return {job.kv_coord[dsv41_pf_task_channel(row - at.first)], dsv41_pf_selection_dram(at.step, set, row - at.first)};
}

// The member's task of its run slot's row `row` (dsv41_pf_slot_row) from DRAM to the slot of its row `t`: whole as
// the host landed it, or with the job's rope_tiles its own parts and its RoPE rows of `position`, the row's: the YaRN
// table's with `yarn`, a run's past the step's window runs, where its selections are its own too with the job's
// selects_all: `ratio`, that run's source's then and zero else (pf_task_select), or the selections' range's for a
// row past the rule (`selection`).
static void pf_task_read(const volatile TtDsv41PfRunJob &job, uint32_t row, uint32_t t, uint32_t position, bool yarn,
                         uint32_t ratio, const PfSelection &selection) {
    const uint32_t coord = job.kv_coord[dsv41_pf_task_channel(row)], from = dsv41_pf_task_dram(row, job.unit),
                   to = dsv41_pf_task(t);
    if (job.rope_tiles == 0u) {
        noc_read_on(NOC0_BASE, 3u, noc_local_coord(NOC0_BASE), coord, from, to, TT_DSV41_PF_TASK_BYTES, PF_TASK_ID);
    } else {
        pf_task_parts_read(job, coord, from, to, selection);
    }
    for (uint32_t tile = 0; job.rope_tiles != 0u && tile < TT_DSV41_SHARED_TILES; ++tile) {
        pf_rope_read(job, row, yarn, position, tile, to);
    }
    noc_wait_accepted(NOC0_BASE, 3u);
    while (!noc_idle(NOC0_BASE, PF_TASK_ID)) {
    }
    FENCE(); // The task landed behind the data cache.
    if (job.rope_tiles != 0u) {
        pf_task_rope(to, position);
    }
    if (selection.addr != 0u) {
        pf_task_laid(job, to);
        return;
    }
    if (ratio != 0u) {
        pf_task_select(job, to, position, ratio);
    }
}

// Row `row`'s q from DRAM (TtDsv41PfRunJob q_dram) to the q slot of the member's row `t`, a bulk read a piece.
static void pf_q_read(const volatile TtDsv41PfRunJob &job, uint32_t row, uint32_t t) {
    const uint32_t local = noc_local_coord(NOC0_BASE), coord = job.kv_coord[dsv41_pf_task_channel(row)];
    for (uint32_t at = 0; at < TT_DSV41_ATTN_Q_BYTES; at += TT_NOC_MAX_BULK_BYTES) {
        const uint32_t left = TT_DSV41_ATTN_Q_BYTES - at;
        noc_read_on(NOC0_BASE, 3u, local, coord, dsv41_pf_q_dram(job.q_dram, row) + at,
                    dsv41_pf_q(t % TT_DSV41_PF_QS) + at, left < TT_NOC_MAX_BULK_BYTES ? left : TT_NOC_MAX_BULK_BYTES,
                    PF_TASK_ID);
    }
    noc_wait_accepted(NOC0_BASE, 3u);
    while (!noc_idle(NOC0_BASE, PF_TASK_ID)) {
    }
    FENCE(); // The q landed behind the data cache.
}

// Where the pieces of the member's row `t` land before their re-lay (TtDsv41PfRunJob q_pieces): the q slot after the
// row's own, free from the row before the last one's unit to this row's cue.
static uint32_t pf_q_pieces_addr(uint32_t t) {
    return dsv41_pf_q((t + 1u) % TT_DSV41_PF_QS);
}

// A run slot's row `row`'s landed slot from DRAM (dsv41_pf_q_slot_dram) for the window member's row `t`: its pieces to
// pf_q_pieces_addr, a bulk read a piece, and its kv slots to dsv41_pf_kv_in.
static void pf_q_slot_read(const volatile TtDsv41PfRunJob &job, uint32_t row, uint32_t t) {
    const uint32_t local = noc_local_coord(NOC0_BASE), coord = job.kv_coord[dsv41_pf_task_channel(row)],
                   slot = dsv41_pf_q_slot_dram(job.q_dram, row);
    for (uint32_t at = 0; at < TT_DSV41_ATTN_Q_BYTES; at += TT_NOC_MAX_BULK_BYTES) {
        const uint32_t left = TT_DSV41_ATTN_Q_BYTES - at;
        noc_read_on(NOC0_BASE, 3u, local, coord, slot + at, pf_q_pieces_addr(t) + at,
                    left < TT_NOC_MAX_BULK_BYTES ? left : TT_NOC_MAX_BULK_BYTES, PF_TASK_ID);
    }
    noc_read_on(NOC0_BASE, 3u, local, coord, slot + TT_DSV41_ATTN_Q_BYTES, dsv41_pf_kv_in(t), TT_DSV41_PF_Q_KV_BYTES,
                PF_TASK_ID);
    noc_wait_accepted(NOC0_BASE, 3u);
    while (!noc_idle(NOC0_BASE, PF_TASK_ID)) {
    }
    FENCE(); // The slot landed behind the data cache.
}

// Where the member's row `t`'s q lies: its slot of the q read from DRAM, or the landed q its task names.
static uint32_t pf_q_addr(const volatile TtDsv41PfRunJob &job, const volatile TtDsv41PfTask &task, uint32_t t) {
    return dsv41_pf_q(job.q_dram ? t % TT_DSV41_PF_QS : task.q);
}

// Where the stream's ring of the run at `run` lies in DRAM: its first piece (TtDsv41PfRunJob ring_addr, runs).
static uint32_t pf_ring_dram(const volatile TtDsv41PfRunJob &job, const TtDsv41PfRunAt &run) {
    return job.ring_addr + pf_run_layer(job, run.of_step) * TT_DSV41_PF_STAGED_BYTES;
}

// The stream's ring of the run at `run` from DRAM to a window member's staging, a piece a channel in one read on NoC 0
// through the member's own endpoint.
static void pf_ring_read(const volatile TtDsv41PfRunJob &job, const TtDsv41PfRunAt &run) {
    constexpr uint32_t bytes = TT_DSV41_PF_RING_PIECE_BYTES;
    const uint32_t local = noc_local_coord(NOC0_BASE), ring = pf_ring_dram(job, run);
    for (uint32_t k = 0; k < TT_BH_DRAM_CHANNELS; ++k) {
        noc_read_on(NOC0_BASE, 3u, local, job.kv_coord[dsv41_pf_ring_channel(job.ring_channel, k)], ring + k * bytes,
                    dsv41_pf_staged(0u) + k * bytes, bytes, PF_RING_ID);
    }
    noc_wait_accepted(NOC0_BASE, 3u);
    while (!noc_idle(NOC0_BASE, PF_RING_ID)) {
    }
}

// A window member's staging to the stream's ring of the run at `run` in DRAM, each piece to its channel a packet a
// write, acknowledged.
static void pf_ring_write(const volatile TtDsv41PfRunJob &job, const TtDsv41PfRunAt &run) {
    constexpr uint32_t bytes = TT_DSV41_PF_RING_PIECE_BYTES;
    const uint32_t local = noc_local_coord(NOC0_BASE), ring = pf_ring_dram(job, run);
    for (uint32_t at = 0, n = 0; at < TT_DSV41_PF_STAGED_BYTES; at += n) {
        const uint32_t left = bytes - at % bytes;
        n = left < TT_NOC_PACKET_BYTES ? left : TT_NOC_PACKET_BYTES;
        noc_write_ctrl_on(NOC0_BASE, 3u, NOC_CMD_WR | NOC_CMD_RESP_MARKED, local,
                          job.kv_coord[dsv41_pf_ring_channel(job.ring_channel, at / bytes)], ring + at,
                          dsv41_pf_staged(0u) + at, n, PF_RING_ID);
    }
    noc_wait_accepted(NOC0_BASE, 3u);
    while (!noc_idle(NOC0_BASE, PF_RING_ID)) {
    }
}

// The nonce a window member's entries of run `run` are flagged under: the run's, or with the job's flag_launch (a
// bench's control) the launch's.
static uint32_t pf_flag_nonce(const volatile TtDsv41PfRunJob &job, uint32_t run) {
    return job.flag_launch ? job.nonce : dsv41_pf_run_nonce(job.nonce, run);
}

// Whether the run at `at` is one of its step's window runs (TtDsv41PfRunJob window_runs), and the selections of a
// task that count at it: none at a window run.
static bool pf_window_run(const volatile TtDsv41PfRunJob &job, const TtDsv41PfRunAt &at) {
    return at.of_step < job.window_runs;
}
static uint32_t pf_selected(const volatile TtDsv41PfRunJob &job, const TtDsv41PfRunAt &at,
                            const volatile TtDsv41PfTask &task) {
    return pf_window_run(job, at) ? 0u : task.selected;
}
// The source of the run at `at` by the job's schedule (TtDsv41PfRunJob index_layers): its ratio, and its cache's first
// entry's place in the lay.
static uint32_t pf_run_ratio(const volatile TtDsv41PfRunJob &job, const TtDsv41PfRunAt &at) {
    return dsv41_layer_ratio(job.index_layers[0], job.index_layers[1], job.candidate_layer,
                             pf_run_layer(job, at.of_step));
}
static uint32_t pf_run_cache(const volatile TtDsv41PfRunJob &job, const TtDsv41PfRunAt &at) {
    return dsv41_pf_source_cache(job.cache_first, job.cache_stride,
                                 dsv41_layer_source(job.index_layers[0], job.index_layers[1], job.candidate_layer,
                                                    pf_run_layer(job, at.of_step)));
}
// The first main KV page of that source where its entries are read from DRAM (TtDsv41PfRunJob cache 0): the word of
// the source in the member's table, a launch's by its schedule; zero with no schedule, whose table holds a word a
// page of its one stream.
static uint32_t pf_run_page(const volatile TtDsv41PfRunJob &job, const TtDsv41PfRunAt &at) {
    if ((job.index_layers[0] | job.index_layers[1]) == 0u) {
        return 0u;
    }
    return ((const volatile uint32_t *)TT_DSV41_PF_TABLE_ADDR)[dsv41_layer_source(
        job.index_layers[0], job.index_layers[1], job.candidate_layer, pf_run_layer(job, at.of_step))];
}

// What a deal deals and, of a row, its place in the launch.
struct PfDealt {
    uint32_t row;
    TtDsv41PfRunAt at;
};

// Deal `n` of the member's quad, asked for by its window member and awaited: what it deals, a row with its task read
// to the slot of the member's row `t` and, on a window member, its entry cued; with q_pieces the row's landed slot is
// read by each member whose unit has a partial of the row. The task's read's cycles go to `task_read`. `at` is
// TRISC0's place, moved to the row: a row out of its order ends the member's deals.
static PfDealt pf_deal_in(const volatile TtDsv41PfRunJob &job, uint32_t n, uint32_t t, uint32_t &task_read,
                          TtDsv41PfRunAt &at) {
    if (job.unit == 0u) {
        pf_ask(job, n + 1u);
    }
    const uint32_t dealt = pf_dealt(n);
    if (dealt >= TT_DSV41_PF_DEAL_HOLD) {
        return {dealt, at};
    }
    if (!pf_member_to(job, at, dealt, TT_DSV41_PF_READER_GATHER)) {
        return {TT_DSV41_PF_DEAL_END, at};
    }
    const uint32_t slot_row = dsv41_pf_at_slot_row(at, job.slots, job.rows, dealt);
    const bool yarn = job.rope_tiles != 0u && !pf_window_run(job, at);
    const uint32_t reading = wall_clock();
    const uint32_t position = pf_run_position(job, at, dealt),
                   ratio = yarn && job.selects_all != 0u ? pf_run_ratio(job, at) : 0u;
    pf_task_read(job, slot_row, t, position, yarn, ratio, pf_selection(job, at, dealt, position, ratio));
    task_read += wall_clock() - reading;
    if (job.q_pieces && dsv41_pf_has_partial(pf_selected(job, at, pf_task(t)), job.unit)) {
        pf_q_slot_read(job, slot_row, t);
    }
    if (job.q_dram && !job.q_pieces && dsv41_pf_has_partial(pf_task(t).selected, job.unit)) {
        pf_q_read(job, dealt, t);
    }
    if (job.unit == 0u) {
        mailbox_push(MAILBOX_BRISC, pf_cue_word(at.run, t));
    }
    return {dealt, at};
}

// TRISC0: the member's side of the queue and its gathers (its job from BRISC's mailbox), two deals ahead of BRISC at
// most: BRISC sends a word a deal, a row's once it is converted out of its staging and a hold's at its end. Deal n is
// asked for by the window member once deal n - 2's word is in, awaited, and what it deals handed to BRISC: a row with
// its task read and its selections gathered into the staging of its parity, a hold, or the end, after which BRISC
// halts it. The deal after a hold waits for the hold's word: a row dealt under a hold would wait it out. Its cycles
// issuing and waiting go to the member's stats before the end.
// A window member's TRISC0 also cues BRISC for the row's entry as soon as its task is read (pf_cue), before the row's
// own window is gathered: other rows' windows wait for that entry. It takes the run's second deal with its first (two
// rows in hand, as the queue allows from the start), so that both rows' entries are made before BRISC's first unit:
// a run's first rows all wait on one another's entries; where the run has no second row for it the dealer answers
// that ask with a hold (dsv41_pf_deal_run). BRISC's words are its wall clock, so a row's gate is timed
// from the conversion that freed the staging. It reads the stream's ring from DRAM before its first row's window,
// after that row's deals (their tasks' reads would wait behind the ring's at the endpoints, and the run's first
// rows wait on the entries those tasks cue), and after the run's last row's entries are in writes its staging back
// as the ring. In a job of several runs (TtDsv41PfRunJob runs) its first row of a later run starts from that run's
// ring, read once the row before is converted out of the staging.
extern "C" void dsv41_pf_gather_main() {
    const volatile TtDsv41PfRunJob &job = *(const volatile TtDsv41PfRunJob *)mailbox_pop(MAILBOX_BRISC);
    const uint32_t tiles = dsv41_unit_keys(TT_DSV41_PF_ROW_KEYS, job.unit) / TT_MVMUL_TILE_DIM;
    const PfGather gather = pf_gather_of(job);
    // A window member's faces are read as the cache is.
    const bool cache = job.cache || tiles == 0u;
    uint32_t issue = 0, land = 0, waits = 0, words = 0, rereads = 0, gate = 0, ring_read = 0, ring_write = 0,
             task_read = 0;
    bool held = false;
    // A window member's staging starts as the stream's ring below the run's first row: the first position it lacks,
    // and when the staging was last free for a row's window.
    uint32_t next = job.position, freed = wall_clock();
    // TRISC0's place in the launch's rows, and the place of the run whose ring a window member's staging holds.
    TtDsv41PfRunAt at{}, run{};
    PfDealt second{};
    bool ahead = false, ring = tiles != 0u;
    for (uint32_t n = 0, t = 0;; ++n) {
        for (const uint32_t need = held ? n : n ? n - 1u : 0u; words < need; ++words) {
            freed = mailbox_pop(MAILBOX_BRISC);
        }
        const uint32_t asked = wall_clock();
        const PfDealt deal = ahead && n == 1u ? second : pf_deal_in(job, n, t, task_read, at);
        const uint32_t selected = pf_selected(job, deal.at, pf_task(t));
        const uint32_t dealt = deal.row;
        if (dealt == TT_DSV41_PF_DEAL_END) {
#if defined(TT_FW_PF_PARK)
            // A member that waits for its next job (pf_wait_jobs) starts it on an empty mailbox: BRISC's words of
            // the deals before the end, one a deal, are taken first.
            for (; words < n; ++words) {
                (void)mailbox_pop(MAILBOX_BRISC);
            }
#endif
            break;
        }
        held = dealt == TT_DSV41_PF_DEAL_HOLD;
        if (held) {
            mailbox_push(MAILBOX_BRISC, dealt);
            continue;
        }
        if (n == 0u && tiles == 0u) {
            second = pf_deal_in(job, 1u, t + 1u, task_read, at);
            ahead = true;
        }
        // A window member's staging is its one: its row before this one is converted out of it first.
        for (; tiles == 0u && words < n; ++words) {
            freed = mailbox_pop(MAILBOX_BRISC);
        }
        const uint32_t staged = dsv41_pf_staged(tiles ? t : 0u);
        GatherFix fix[pf_gather_sections];
        if (tiles == 0u && deal.at.run != run.run) {
            run = deal.at;
            next = pf_run_position(job, run, run.first);
            ring = false;
        }
        if (!ring) {
            const uint32_t reading = wall_clock();
            pf_ring_read(job, run);
            // A group's cohort past the first: the cohort before's rows' entries from its run's faces, the ring's
            // write-back of that run not waited for (TtDsv41PfRunJob group).
            if (pf_run_cohort(job, run) != 0u) {
                uint32_t from = next - job.rows;
                rereads += pf_gather_window(pf_flag_nonce(job, run.run - 1u),
                                            job.face_slot + dsv41_pf_run_slot(job.slots, run.run - 1u), next - 1u,
                                            staged, from);
                while (!pf_window_landed()) {
                }
            }
            ring_read += wall_clock() - reading;
            ring = true;
        }
        const uint32_t begin = wall_clock();
        if (tiles == 0u) {
            pf_window_runs(pf_task(t).position, dsv41_pf_runs(t));
            rereads +=
                pf_gather_window(pf_flag_nonce(job, run.run), job.face_slot + dsv41_pf_run_slot(job.slots, run.run),
                                 pf_task(t).position, staged, next);
        } else if (cache) {
            pf_gather_chunks(pf_task(t), pf_run_cache(job, deal.at), dsv41_unit_keys(selected, job.unit), staged);
        } else {
            // A row of a window run selects none: no tile of it is read.
            pf_gather(job, gather, pf_task(t), pf_run_page(job, deal.at),
                      pf_key_tiles(dsv41_unit_keys(selected, job.unit)), staged, fix);
        }
        const uint32_t issued = wall_clock();
        while (!(tiles == 0u ? pf_window_landed() : cache ? pf_cache_landed() : pf_gather_landed(gather))) {
        }
        for (uint32_t s = 0; !cache && s < pf_gather_sections; ++s) {
            gather_fix(fix[s]);
        }
        waits += begin - asked;
        issue += issued - begin;
        const uint32_t landed = wall_clock();
        land += landed - issued;
        gate += tiles == 0u ? landed - freed : 0u;
        ++t;
        mailbox_push(MAILBOX_BRISC, dealt);
        if (tiles == 0u &&
            dealt + 1u == run.first + dsv41_pf_step_rows(run.step, pf_steps(), job.rows, job.last_rows)) {
            pf_ring_write(job, run);
            ring_write += wall_clock() - landed;
        }
    }
    PHYS_WR32(TT_DSV41_PF_STATS_ADDR + 4u * TT_DSV41_PF_STAT_GATHER_ISSUE, issue);
    PHYS_WR32(TT_DSV41_PF_STATS_ADDR + 4u * TT_DSV41_PF_STAT_GATHER_LAND, land);
    PHYS_WR32(TT_DSV41_PF_STATS_ADDR + 4u * TT_DSV41_PF_STAT_DEAL_WAIT, waits);
    PHYS_WR32(TT_DSV41_PF_STATS_ADDR + 4u * TT_DSV41_PF_STAT_FLAG_REREADS, rereads);
    PHYS_WR32(TT_DSV41_PF_STATS_ADDR + 4u * TT_DSV41_PF_STAT_GATE_WAIT, gate);
    PHYS_WR32(TT_DSV41_PF_STATS_ADDR + 4u * TT_DSV41_PF_STAT_RING_READ, ring_read);
    PHYS_WR32(TT_DSV41_PF_STATS_ADDR + 4u * TT_DSV41_PF_STAT_RING_WRITE, ring_write);
    PHYS_WR32(TT_DSV41_PF_STATS_ADDR + 4u * TT_DSV41_PF_STAT_TASK_READ, task_read);
    mailbox_push(MAILBOX_BRISC, TT_DSV41_PF_DEAL_END);
    for (;;) {
    }
}
TT_TRISC_ENTRY(dsv41_pf_gather_start, dsv41_pf_gather_main);

// A staging's `tiles` tiles of entries to the unit's keys: decode's conversion.
static void pf_convert(uint32_t staged, uint32_t tiles) {
    volatile TtDsv41KvJob &job = *(volatile TtDsv41KvJob *)TT_DSV41_PF_JOB_ADDR;
    job.passes = 1u;
    job.tiles = tiles;
    job.entries_addr = staged;
    job.output_addr = TT_DSV41_PF_KEYS_ADDR;
    settle((uint32_t)&job.output_addr);
    dsv41_kv_run(job);
}

// A window's staging (its 9 faces' entries, BFP8) to the unit's keys: decode's conversion (dsv41_kv_run: its fills,
// its TRISC2 and its packer's configuration) over a section's BFP8 tensor, unpacked into 16-bit Dst as decode's
// repacks unpack one.
static void pf_window_convert(uint32_t staged) {
    volatile TtDsv41KvJob &job = *(volatile TtDsv41KvJob *)TT_DSV41_PF_JOB_ADDR;
    job.passes = 1u;
    job.tiles = TT_DSV41_WINDOW_TILES;
    job.entries_addr = staged;
    job.output_addr = TT_DSV41_PF_KEYS_ADDR;
    settle((uint32_t)&job.output_addr);
    math_pack_config(DataFormat::BF16, DataFormat::BF16, DataFormat::BF16, false);
    unpack0_config(DataFormat::BFP8, TT_DSV41_HEAD_DIM, 1u, 1u, false, true);
    unpack0_destination(TT_DSV41_HEAD_DIM); // multi-context: the contexts' X dimension, not the descriptor's
    cfg(56, TT_DSV41_ATTN_BLOCK_CHUNKS * TT_MVMUL_TILE_DIM << 16); // unpack0: a destination Y an entry's 8 rows
    cfg(57, kv_fill_datums);                                       // unpack0: a destination Z 4 rows
    TTI_SETADCZW(1u, 0u, 0u, 0u, 0u, 15u);
    pack_bfp8_config(TT_MVMUL_TILE_DIM);
    cfg(18, 0u); // the packer reads Dst as 16-bit
    pack_source_y_stride(4u * TT_DSV41_ATTN_BLOCK_CHUNKS * TT_MVMUL_TILE_DIM * 2u);
    cfg(13, TT_MVMUL_TILE_DIM * 2u); // pack source Z stride: a row
    TTI_SEMINIT(2u, 0u, kv_filled);
    TTI_SEMINIT(2u, 2u, kv_free);
    trisc_launch(2u, dsv41_kv_trisc2_start);
    mailbox_push(MAILBOX_TRISC(2u), (uint32_t)&job);
    pf_sections(TT_DSV41_WINDOW_TILES, [&](uint32_t, uint32_t first, uint32_t keys) {
        TTI_STALLWAIT(STALL_CFG, WAIT_UNPACK0);
        set_base_cfg_pipelined(L1Base::Unpack0, staged + first * TT_DSV41_WINDOW_ENTRY_BYTES);
        set_dma_reg((keys << 16) | 1u, 3u);
        tensix_instruction(TT_OP_WRCFG(3u, 0, 65u)); // unpack0: Z the entry
        for (uint32_t fill = 0; fill < 2u * TT_DSV41_ATTN_BLOCKS; ++fill) {
            kv_unpack_fill(fill, keys);
        }
    });
    while (!mailbox_ready(MAILBOX_TRISC(2u))) {
    }
    (void)mailbox_pop(MAILBOX_TRISC(2u));
    trisc_halt(2u);
    pack_source_y_stride(0u);
    cfg(13, 0u);
    cfg(56, 0x00100000u);
    cfg(57, 0u);
    TTI_SETADCZW(1u, 0u, 0u, 0u, 0u, 15u);
    math_pack_config(DataFormat::BFP8, DataFormat::BFP8, DataFormat::FP32, true);
    pack_config(true, true, false);
}

// A row's window entry from its task's kv and RoPE rows to TT_DSV41_PF_ENTRY_OUT_ADDR: decode's dsv41_kv_entry, its
// inputs at decode's addresses (kv_norm's weights are the host's).
static void pf_entry(const volatile TtDsv41PfTask &task) {
    constexpr uint32_t row = TT_MVMUL_TILE_DIM * 4u;
    copy_words((void *)TT_DSV41_KV_BLOCK_ADDR, &task.kv[0], TT_DSV41_WINDOW_ENTRY_BYTES);
    for (uint32_t c = 0; c < TT_DSV41_MERGE_ROPE_CHUNKS; ++c) {
        copy_words((void *)(TT_DSV41_KV_ROPE_ADDR + c * row), &task.rope[c * 4u * TT_MVMUL_TILE_DIM], row);
    }
    settle(TT_DSV41_KV_BLOCK_ADDR + TT_DSV41_WINDOW_ENTRY_BYTES - 4u);
    settle(TT_DSV41_KV_ROPE_ADDR + TT_DSV41_MERGE_ROPE_CHUNKS * row - 4u);
    dsv41_kv_entry(TT_DSV41_PF_ENTRY_OUT_ADDR);
}

// A window member's row's entry made (pf_entry) and sent to its place in its face of slot `slot` on the face's tile:
// its exponents, its datums, then its flag (the launch's nonce, at TT_DSV41_PF_FLAG_OUT_ADDR), which lands after them.
static void pf_entry_out(const volatile TtDsv41PfTask &task, uint32_t slot) {
    constexpr uint32_t exps = TT_DSV41_ATTN_CHUNKS, datums = TT_DSV41_WINDOW_ENTRY_BYTES - exps,
                       entries = TT_DSV41_PF_FACE_ENTRIES;
    pf_entry(task);
    const uint32_t j = task.position % entries, face = dsv41_pf_face(slot), local = noc_local_coord(NOC0_BASE);
    const uint32_t coord = pf_way(task.position / entries).coord;
    noc_write_ordered(NOC0_BASE, local, coord, face + j * exps, TT_DSV41_PF_ENTRY_OUT_ADDR, exps,
                      DSV41_SHARED_WRITE_ID);
    noc_write_ordered(NOC0_BASE, local, coord, face + TT_DSV41_PF_FACE_EXPS_BYTES + j * datums,
                      TT_DSV41_PF_ENTRY_OUT_ADDR + exps, datums, DSV41_SHARED_WRITE_ID);
    noc_write_ordered(NOC0_BASE, local, coord, dsv41_pf_face_flag(slot, j), TT_DSV41_PF_FLAG_OUT_ADDR, 16u,
                      DSV41_SHARED_WRITE_ID);
    noc_wait_done(NOC0_BASE, DSV41_SHARED_WRITE_ID);
}

// A window member's row `t` from its landed slot (TtDsv41PfRunJob q_pieces), as decode's attention member takes a
// row's pieces: its q re-laid to the row's q slot (dsv41_q_reorder), and into its task its kv, the places' chunks as
// one BFP8 block (dsv41_kv_block's lay), and its score scale, the model's times q_norm's of the places' sums of
// squares in place order (dsv41_row_scale_bits). False for a kv chunk past FP32's normals.
static bool pf_q_in(uint32_t t) {
    constexpr uint32_t chunks = TT_DSV41_KV_CHUNKS, words = chunks * TT_MVMUL_TILE_DIM / 4u;
    static_assert(chunks == 4u, "a piece's exponents a word");
    volatile TtDsv41PfTask &task = *(volatile TtDsv41PfTask *)dsv41_pf_task(t);
    volatile uint32_t *block = (volatile uint32_t *)&task.kv[0];
    float sum = 0.0f;
    for (uint32_t p = 0; p < TT_DSV41_BLOCK_CHIPS; ++p) {
        const volatile uint32_t *kv = (const volatile uint32_t *)(dsv41_pf_kv_in(t) + p * TT_DSV41_KV_SLOT_BYTES);
        block[p] = kv[0];
        for (uint32_t w = 0; w < words; ++w) {
            block[TT_DSV41_ATTN_CHUNKS / 4u + p * words + w] = kv[1u + w];
        }
        sum += *(const volatile float *)&kv[1u + words];
    }
    task.scale_bits = std::bit_cast<uint32_t>(std::bit_cast<float>(TT_DSV41_ATTN_SCALE_BITS) *
                                              dsv41_inverse_rms(sum, TT_DSV41_Q_LORA));
    settle((uint32_t)&task.scale_bits);
    settle((uint32_t)&block[TT_DSV41_WINDOW_ENTRY_BYTES / 4u - 1u]);
    for (uint32_t c = 0; c < TT_DSV41_ATTN_CHUNKS; ++c) {
        if (!dsv41_bfp8_normal((const volatile uint8_t *)&task.kv[0], c)) {
            return false;
        }
    }
    dsv41_q_reorder(pf_q_pieces_addr(t), dsv41_pf_q(t % TT_DSV41_PF_QS));
    return true;
}

// A selected unit's row `t` from its landed slot (TtDsv41PfRunJob q_pieces, a run past the step's window runs): its q
// re-laid and its score scale as pf_q_in takes them. Its task's kv is left alone: the task holds its positions there.
static void pf_q_scale_in(uint32_t t) {
    constexpr uint32_t words = TT_DSV41_KV_CHUNKS * TT_MVMUL_TILE_DIM / 4u;
    volatile TtDsv41PfTask &task = *(volatile TtDsv41PfTask *)dsv41_pf_task(t);
    float sum = 0.0f;
    for (uint32_t p = 0; p < TT_DSV41_BLOCK_CHIPS; ++p) {
        sum += *(const volatile float *)(dsv41_pf_kv_in(t) + p * TT_DSV41_KV_SLOT_BYTES + 4u * (1u + words));
    }
    store_settled((uint32_t)&task.scale_bits, std::bit_cast<uint32_t>(std::bit_cast<float>(TT_DSV41_ATTN_SCALE_BITS) *
                                                                      dsv41_inverse_rms(sum, TT_DSV41_Q_LORA)));
    dsv41_q_reorder(pf_q_pieces_addr(t), dsv41_pf_q(t % TT_DSV41_PF_QS));
}

// BRISC's side of TRISC0's words: the deals handed over (`kept` of them, `taken` by the member's loop; TRISC0 is two
// deals ahead at most), the cycles spent on cued entries, the run whose kv_norm the entry kernel holds (none
// before the first entry of a job that reads its layer tables: pf_no_run) and the place of the last cue's run.
constexpr uint32_t pf_deals_ahead = 2u;
struct PfWords {
    uint32_t deals[pf_deals_ahead];
    uint32_t kept, taken;
    uint32_t entry, q_in, tables;
    uint32_t run;
    TtDsv41PfRunAt cue;
};

constexpr uint32_t pf_no_run = ~0u;

// A layer table of the chip's DRAM a run job reads a row a run of: its first row's address and a row's bytes.
struct PfTable {
    uint32_t addr, row_bytes;
};
constexpr PfTable pf_sinks_table{uint32_t(dsv41_dram_table_addr(dsv41_dram_sinks, 0u)), TT_DSV41_SINKS_LAYER_BYTES},
    pf_kv_norm_table{uint32_t(dsv41_dram_table_addr(dsv41_dram_kv_norm, 0u)), TT_DSV41_KV_NORM_LAYER_BYTES};
static_assert(pf_sinks_table.addr % 64u == 0u && pf_sinks_table.row_bytes % 64u == 0u &&
                  pf_kv_norm_table.addr % 64u == 0u && pf_kv_norm_table.row_bytes % 64u == 0u,
              "a table's row from a line of DRAM");

// Whether `first`, a job's word, is the address of a backbone layer's row of `table`.
static bool pf_table_row_ok(const PfTable &table, uint32_t first) {
    return first >= table.addr && (first - table.addr) % table.row_bytes == 0u &&
           (first - table.addr) / table.row_bytes < dsv41_dram_layers;
}

// `bytes` of the row of `table` of a step's run `of_step`, whose row of a step's first run is at `first` (the
// member's part `at` into a row), to `dst` on BRISC's read buffer: whole lines to a line of L1. The runs' rows follow
// the first's in the backbone's cycle. Returns its cycles.
static uint32_t pf_table_in(const volatile TtDsv41PfRunJob &job, const PfTable &table, uint32_t first, uint32_t of_step,
                            uint32_t at, uint32_t dst, uint32_t bytes) {
    const uint32_t begin = wall_clock(), channel = (job.quad * TT_DSV41_ROW_UNITS + job.unit) % TT_BH_DRAM_CHANNELS;
    const uint32_t row = ((first - table.addr) / table.row_bytes + pf_run_layer(job, of_step)) % dsv41_dram_layers;
    noc_read(NOC0_BASE, noc_local_coord(NOC0_BASE), job.kv_coord[channel], table.addr + row * table.row_bytes + at, dst,
             bytes, DSV41_SHARED_POLL_ID);
    noc_wait_reads(NOC0_BASE, DSV41_SHARED_POLL_ID);
    FENCE();
    return wall_clock() - begin;
}

// TRISC0's words as they come, at a gap between BRISC's kernels: a cue's entry made and sent at once, a deal kept
// for the member's loop. A member's cues come in its deals' order, so its first of a run of several reads that run's
// kv_norm in (the run before's entries are all made) and sets the run's flag in its flag line, which its last entry's
// writes have left; a cued task of no run of the job fails it.
static void pf_words(const volatile TtDsv41PfRunJob &job, PfWords &words) {
    while (mailbox_ready(MAILBOX_TRISC(0u))) {
        const uint32_t word = mailbox_pop(MAILBOX_TRISC(0u));
        if (!(word & pf_cue)) {
            words.deals[words.kept++ % pf_deals_ahead] = word;
            continue;
        }
        const uint32_t begin = wall_clock(), t = word & (pf_cue - 1u), run = word >> 17;
        if (run >= pf_runs(job) ||
            !pf_member_to(job, words.cue, dsv41_pf_launch_row(job.rows, run, 0u), TT_DSV41_PF_READER_CUE)) {
            ep32_fail(TT_EP32_ERROR_JOB);
            continue;
        }
        if (run != words.run) {
            words.tables += pf_table_in(job, pf_kv_norm_table, job.kv_norm_addr, words.cue.of_step, 0u,
                                        TT_DSV41_KV_NORM_ADDR, TT_DSV41_KV_NORM_LAYER_BYTES);
            store_settled(TT_DSV41_PF_FLAG_OUT_ADDR, pf_flag_nonce(job, run));
            words.run = run;
        }
        if (job.q_pieces && !pf_q_in(t)) {
            ep32_fail(TT_EP32_ERROR_PIECE);
            continue;
        }
        words.q_in += job.q_pieces ? wall_clock() - begin : 0u;
        pf_entry_out(pf_task(t), job.face_slot + dsv41_pf_run_slot(job.slots, run));
        words.entry += wall_clock() - begin;
    }
}

// A selected unit's tiles' masked runs of its row `t` of `keys` selections: its last tile's slots past them.
static void pf_selected_runs(uint32_t t, uint32_t keys) {
    const uint32_t tiles = pf_key_tiles(keys), tail = keys % TT_MVMUL_TILE_DIM;
    for (uint32_t i = 0; i < tiles; ++i) {
        PHYS_WR32(dsv41_pf_runs(t) + 4u * i, i + 1u == tiles && tail ? tail | TT_MVMUL_TILE_DIM << 8 : 0u);
    }
}

// The member's row `t`'s unit's tiles' masks from their runs (dsv41_pf_runs) to the masks' area; false for a tile
// that would mask more than one run.
static bool pf_masks(uint32_t t, uint32_t tiles) {
    volatile TtDsv41AttnMask *masks = (volatile TtDsv41AttnMask *)TT_DSV41_PF_MASKS_ADDR;
    FENCE(); // TRISC0's runs, behind the data cache.
    for (uint32_t i = 0; i < tiles; ++i) {
        const uint32_t run = PHYS_RD32(dsv41_pf_runs(t) + 4u * i), lo = run & 0xFFu, hi = run >> 8;
        if (lo > hi || hi > TT_MVMUL_TILE_DIM) {
            return false;
        }
        const TtDsv41AttnMask mask = dsv41_attn_mask(lo, hi);
        masks[i].lo_even = mask.lo_even;
        masks[i].hi_even = mask.hi_even;
        masks[i].lo_odd = mask.lo_odd;
        masks[i].hi_odd = mask.hi_odd;
    }
    settle((uint32_t)&masks[tiles - 1u].hi_odd);
    return true;
}

// The member's row `t`'s unit (decode's, dsv41_unit) over its keys, `tiles` converted tiles in the conversion's
// sections (a window's faces, or its selections) at the q at `q_addr`; its partial to the task's slot.
static void pf_unit(const volatile TtDsv41PfTask &task, uint32_t t, uint32_t tiles, uint32_t q_addr) {
    volatile TtDsv41AttnJob &job = *(volatile TtDsv41AttnJob *)TT_DSV41_PF_JOB_ADDR;
    job.passes = 1u;
    job.q_addr = q_addr;
    job.p_addr = TT_DSV41_PF_P_ADDR;
    job.output_addr = dsv41_pf_out(t);
    job.cycles_addr = TT_DSV41_PF_CYCLES_ADDR;
    uint32_t sections = 0, addr = TT_DSV41_PF_KEYS_ADDR;
    for (uint32_t first = 0; first < tiles; first += TT_DSV41_KV_SECTION_TILES) {
        const uint32_t n = tiles - first < TT_DSV41_KV_SECTION_TILES ? tiles - first : TT_DSV41_KV_SECTION_TILES;
        job.section_addr[sections] = addr;
        job.section_tiles[sections++] = n;
        addr += n * TT_DSV41_ATTN_TILE_BYTES;
    }
    job.sections = sections;
    job.masks_addr = TT_DSV41_PF_MASKS_ADDR;
    job.scale_bits = task.scale_bits;
    job.ones_addr = TT_DSV41_PF_ONES_ADDR;
    job.stash_addr = TT_DSV41_PF_STASH_ADDR;
    job.grouped = 0u;
#if TT_DSV41_LOWLAT
    job.heads = TT_DSV41_HEADS;
    settle((uint32_t)&job.heads);
#else
    settle((uint32_t)&job.grouped);
#endif
    dsv41_attn_run(job);
    repack_step_end();
}

// The member's count of its rows done to its row's other members' lines of it, with its row `done` - 1's score scale
// in the line's word of that row's parity.
static void pf_done_out(const volatile TtDsv41PfRunJob &job, uint32_t done, uint32_t scale_bits) {
    const uint32_t local = noc_local_coord(NOC0_BASE);
    PHYS_WR32(TT_DSV41_PF_DONE_OUT_ADDR + 4u + 4u * ((done - 1u) % 2u), scale_bits);
    store_settled(TT_DSV41_PF_DONE_OUT_ADDR, done);
    for (uint32_t m = 0; m < TT_DSV41_ROW_UNITS; ++m) {
        if (m != job.unit) {
            noc_write_ordered(NOC0_BASE, local, job.members[m], dsv41_pf_done(job.unit), TT_DSV41_PF_DONE_OUT_ADDR, 16u,
                              DSV41_SHARED_WRITE_ID);
        }
    }
    noc_wait_done(NOC0_BASE, DSV41_SHARED_WRITE_ID);
}

// Whether the row's other units have each done `done` rows.
static bool pf_row_done(uint32_t unit, uint32_t done) {
    FENCE();
    for (uint32_t m = 0; m < TT_DSV41_ROW_UNITS; ++m) {
        if (m != unit && PHYS_RD32(dsv41_pf_done(m)) < done) {
            return false;
        }
    }
    return true;
}

// The member's row `t`'s partials to the merges' inputs, as decode's dsv41_row_pulls lays them: each member's O pieces
// and stats of this member's two head groups, each member's on the NoC of its bit of the job's pull_nocs (tile to
// tile); those of the units that have one of a row of `selected` selections, in order. Returns their count.
static uint32_t pf_pulls(const volatile TtDsv41PfRunJob &job, uint32_t t, uint32_t selected) {
    constexpr uint32_t groups = TT_DSV41_HEADS / TT_DSV41_GROUP_HEADS,
                       pieces = TT_DSV41_ATTN_CHUNKS / TT_DSV41_ATTN_PV_CHUNKS, piece = TT_DSV41_MERGE_O_BYTES / pieces,
                       stats = TT_DSV41_MERGE_STATS_BYTES;
    const uint32_t out = dsv41_pf_out(t), nocs[2] = {NOC0_BASE, NOC1_BASE},
                   locals[2] = {noc_local_coord(NOC0_BASE), noc_local_coord(NOC1_BASE)};
    uint32_t partials = 0;
    for (uint32_t m = 0; m < TT_DSV41_ROW_UNITS; ++m) {
        if (!dsv41_pf_has_partial(selected, m)) {
            continue;
        }
        const uint32_t on = job.pull_nocs >> m & 1u, noc = nocs[on], local = locals[on], coord = job.members[m];
        for (uint32_t j = 0; j < TT_DSV41_UNIT_MERGES; ++j) {
            const uint32_t g = TT_DSV41_UNIT_MERGES * job.unit + j, in = dsv41_pf_merge_in(j, partials);
            for (uint32_t p = 0; p < pieces; ++p) {
                noc_read(noc, local, coord, out + (p * groups + g) * piece, in + p * piece, piece,
                         DSV41_SHARED_POLL_ID);
            }
            for (uint32_t k = 0; k < 2u; ++k) {
                noc_read(noc, local, coord, out + TT_DSV41_ATTN_O_BYTES + k * TT_DSV41_ATTN_HEAD_ROWS_BYTES + g * stats,
                         in + TT_DSV41_MERGE_O_BYTES + k * stats, stats, DSV41_SHARED_POLL_ID);
            }
        }
        ++partials;
    }
    noc_wait_reads(NOC0_BASE, DSV41_SHARED_POLL_ID);
    noc_wait_reads(NOC1_BASE, DSV41_SHARED_POLL_ID);
    FENCE();
    return partials;
}

// The member's two merges of a row (decode's, dsv41_unit_merges) over its `partials` pulled partials, under its run's
// layer's sinks.
static void pf_merges(const volatile TtDsv41PfTask &task, uint32_t partials) {
    volatile TtDsv41MergeJob &job = *(volatile TtDsv41MergeJob *)TT_DSV41_PF_JOB_ADDR;
    job.passes = TT_DSV41_UNIT_MERGES;
    job.partials = partials;
    job.scale_bits = task.scale_bits;
    job.sink_addr = TT_DSV41_PF_SINKS_ADDR;
    job.rope_addr = (uint32_t)&task.rope[0];
    job.weights_addr = TT_DSV41_PF_MERGE_WEIGHTS_ADDR;
    job.output_addr = TT_DSV41_PF_MERGE_OUT_ADDR;
    job.cycles_addr = TT_DSV41_PF_CYCLES_ADDR;
    job.in_stride = dsv41_pf_merge_in(1u, 0u) - dsv41_pf_merge_in(0u, 0u);
    job.sink_stride = TT_DSV41_MERGE_STATS_BYTES;
    job.output_stride = TT_DSV41_MERGE_OUT_BYTES;
    for (uint32_t u = 0; u < TT_DSV41_ROW_UNITS; ++u) {
        job.o_addr[u] = dsv41_pf_merge_in(0u, u);
        job.stats_addr[u] = dsv41_pf_merge_in(0u, u) + TT_DSV41_MERGE_O_BYTES;
    }
    settle((uint32_t)&job.cycles_addr);
    dsv41_merge_run(job);
    repack_step_end();
}

// A check launch's copy of a task's merges' outputs (TtDsv41PfRunJob debug_addr).
static void pf_debug_out(const volatile TtDsv41PfRunJob &job, uint32_t row) {
    constexpr uint32_t bytes = TT_DSV41_UNIT_MERGES * TT_DSV41_MERGE_OUT_BYTES;
    if (job.debug_addr == 0u) {
        return;
    }
    noc_write_ordered(NOC0_BASE, noc_local_coord(NOC0_BASE), job.kv_coord[dsv41_pf_task_channel(row)],
                      job.debug_addr + (row * TT_DSV41_ROW_UNITS + job.unit) * bytes, TT_DSV41_PF_MERGE_OUT_ADDR, bytes,
                      DSV41_SHARED_WRITE_ID);
    noc_wait_done(NOC0_BASE, DSV41_SHARED_WRITE_ID);
}

// The member's two merges of a row to the row's chain (TtDsv41PfRunJob o_out, its run's layer
// tt_nonce_add(o_layer, `run_count`), the run's dsv41_pf_run_count), as decode's dsv41_merges_out sends a
// unit's: merge j is head group g = TT_DSV41_UNIT_MERGES unit + j's o piece, to the chip at place g of the chain's
// block, its header the layer, the row's home place and its row there (TtDsv41QHeader, the task's home). On the grid's
// routes through the chip's pumps, merge j's first hop lane j's, the producer's lines and the pieces' stages the
// member's own; claims, credit reads and pieces all on NoC 0's write buffer, BRISC's (TRISC0 holds the atomic one).
// Sent, not acknowledged: the chain's lander flags a piece where it lands. A row on no chain sends none.
static void pf_o_out(const volatile TtDsv41PfRunJob &job, const volatile TtDsv41PfTask &task, uint32_t run_count) {
    if (task.home == TT_DSV41_PF_NO_HOME) {
        return;
    }
    const volatile TtDsv41PfSender &sender = *(const volatile TtDsv41PfSender *)TT_DSV41_PF_SENDER_ADDR;
    const TtDsv41PfHome home = dsv41_pf_home(task.home);
    if (home.block >= TT_EP32_CHIPS / TT_DSV41_BLOCK_CHIPS) {
        ep32_fail(TT_EP32_ERROR_PIECE);
        return;
    }
    TtDsv41Pumps pumps;
    copy_words(&pumps, &sender.pumps, sizeof(pumps));
    const auto stage = [](uint32_t j) { return TT_DSV41_PF_O_STAGES_ADDR + j * TT_DSV41_PIECE_STAGE_BYTES; };
    uint32_t count[TT_EP32_PUMP_NEXT] = {}, chip[TT_DSV41_UNIT_MERGES], q[TT_DSV41_UNIT_MERGES];
    for (uint32_t j = 0; j < TT_DSV41_UNIT_MERGES; ++j) {
        chip[j] = sender.block_chips[home.block * TT_DSV41_BLOCK_CHIPS + TT_DSV41_UNIT_MERGES * job.unit + j];
        q[j] = pumps.next[j % 2u][chip[j]];
        if (q[j] >= pumps.count) {
            ep32_fail(TT_EP32_ERROR_PIECE);
            return;
        }
        ++count[q[j]];
        volatile TtDsv41QHeader &h = *(volatile TtDsv41QHeader *)stage(j);
        h.nonce = tt_nonce_add(job.o_layer, run_count);
        h.place = home.place;
        store_settled((uint32_t)&h.row, home.row);
    }
    Dsv41Producer p = dsv41_producer(TT_DSV41_PF_O_LINES_ADDR, NOC0_BASE, DSV41_SHARED_POLL_ID, DSV41_SHARED_POLL_ID);
    if (!dsv41_claim<NOC_WRITE_BUF>(pumps, p, count)) {
        return;
    }
    for (uint32_t left = (1u << TT_DSV41_UNIT_MERGES) - 1u; left;) {
        for (uint32_t bits = left; bits; bits &= bits - 1u) {
            const uint32_t j = uint32_t(__builtin_ctz(bits));
            if (!dsv41_room<NOC_WRITE_BUF>(pumps, p, q[j])) {
                continue;
            }
            dsv41_stage_tail(pumps, p, q[j], stage(j), TT_DSV41_PIECE_O, tt_pump_route(0u, 0u, TT_EP32_PUMP_GRID),
                             1u << chip[j]);
            dsv41_put(pumps, p, q[j], TT_DSV41_PF_MERGE_OUT_ADDR + j * TT_DSV41_MERGE_OUT_BYTES,
                      TT_DSV41_MERGE_OUT_BYTES, stage(j), TT_DSV41_PIECE_STAGE_BYTES, NOC_WRITE_BUF,
                      DSV41_SHARED_WRITE_ID);
            left &= ~(1u << j);
        }
    }
    noc_wait_accepted(NOC0_BASE, NOC_WRITE_BUF);
    while (!noc_writes_sent(NOC0_BASE, DSV41_SHARED_WRITE_ID)) {
    }
}

// Whether a member that sends its rows' o has a sender's descriptor: its chip's pumps.
static bool pf_sender_ok() {
    const volatile TtDsv41PfSender &sender = *(const volatile TtDsv41PfSender *)TT_DSV41_PF_SENDER_ADDR;
    return sender.pumps.count != 0u && sender.pumps.count <= TT_EP32_PUMP_NEXT;
}

static bool pf_run_ok(const volatile TtDsv41PfRunJob &job) {
    if (job.o_out > 1u || (job.o_out && !pf_sender_ok())) {
        return false;
    }
    if (job.q_pieces > 1u || (job.q_pieces && job.q_dram == 0u)) {
        return false;
    }
    // A run past the step's window runs reads its rows' RoPE lines from the YaRN table the job names.
    if (job.rope_tiles && job.window_runs < job.runs && (job.rope_yarn == 0u || job.rope_yarn % 64u)) {
        return false;
    }
    // A walk's steps: at least one; a later step's positions and RoPE rows are the member's to make.
    const uint32_t steps = pf_steps();
    if (!dsv41_pf_steps_ok(steps) || job.runs == 0u || !dsv41_pf_group_ok(pf_run_group(job)) ||
        job.runs % pf_run_group(job) != 0u || job.slots != dsv41_pf_group_slots(pf_run_group(job)) ||
        !dsv41_pf_slots_ok(job.slots) || !dsv41_pf_rope_tiles_ok(job.rope_tiles) || (job.rope_tiles && !job.q_pieces) ||
        (steps > 1u && !job.rope_tiles)) {
        return false;
    }
    const bool several = pf_runs(job) > 1u, tabled = job.sinks_addr != 0u || job.kv_norm_addr != 0u;
    if ((several && (!job.q_pieces || !tabled)) || (job.flag_launch && !several)) {
        return false;
    }
    if (tabled &&
        !(pf_table_row_ok(pf_sinks_table, job.sinks_addr) && pf_table_row_ok(pf_kv_norm_table, job.kv_norm_addr))) {
        return false;
    }
    if (job.unit >= TT_DSV41_ROW_UNITS || job.quad >= TT_DSV41_PF_MAX_QUADS || job.datums_noc != 0u || job.cache > 1u ||
        job.pull_nocs >> TT_DSV41_ROW_UNITS || job.face_slot + (several ? job.slots : 1u) > TT_DSV41_PF_FACE_SLOTS ||
        job.debug_addr % 64u || job.q_dram % 64u) {
        return false;
    }
    if (job.stream_cycles && (job.stream_strips == 0u || job.stream_strips > TT_DSV41_PF_MAX_STRIPS)) {
        return false;
    }
    for (uint32_t k = 0; job.stream_cycles && k < job.stream_strips; ++k) {
        const volatile TtDsv41PfStrip &strip = ((const volatile TtDsv41PfStrip *)TT_DSV41_PF_STRIPS_ADDR)[k];
        if (!tt_bh_dram_tile(strip.coord) || strip.addr % 64u || strip.bytes == 0u || strip.bytes % 64u ||
            strip.bytes > TT_DSV41_GATE_UP_STRIP_BYTES ||
            uint64_t(strip.addr) + strip.bytes > TT_BH_DRAM_CHANNEL_BYTES) {
            return false;
        }
    }
    for (uint32_t c = 0; c < TT_BH_DRAM_CHANNELS; ++c) {
        if (!tt_bh_dram_tile(job.kv_coord[c])) {
            return false;
        }
    }
    if (job.cache_first % TT_DSV41_PF_CHUNK_ENTRIES || job.cache_first >= TT_DSV41_PF_CACHE_ENTRIES ||
        job.fills > TT_DSV41_PF_MAX_FILLS ||
        !dsv41_pf_schedule_ok(job.index_layers[0], job.index_layers[1], job.candidate_layer, job.cache_first,
                              job.cache_stride)) {
        return false;
    }
    if (job.rows == 0u || job.rows > TT_DSV41_PF_MAX_ROWS / pf_runs(job) ||
        !dsv41_pf_last_rows_ok(job.rows, job.last_rows) || !dsv41_pf_selects_all_ok(job.selects_all, job.rope_tiles) ||
        job.ring_channel >= TT_BH_DRAM_CHANNELS || job.ring_addr % 64u ||
        uint64_t(job.ring_addr) + job.runs * TT_DSV41_PF_STAGED_BYTES > TT_BH_DRAM_CHANNEL_BYTES) {
        return false;
    }
    for (uint32_t k = 0; k < job.fills; ++k) {
        if (!pf_fill_ok(((const volatile TtDsv41PfFill *)TT_DSV41_PF_FILLS_ADDR)[k])) {
            return false;
        }
    }
    return true;
}

// A unit of the member's team, as the leaf has it: the member off the rows for the job's hold, its DRAM side kept
// going.
static void pf_hold(const volatile TtDsv41PfRunJob &job, PfDram &dram) {
    const uint32_t begin = wall_clock();
    while (wall_clock() - begin < job.hold_cycles) {
        pf_dram_service(job, dram);
    }
}

// A gap between BRISC's kernels where the Tensix is in the step's state (the job's start, or after a unit's or the
// merges' repack_step_end; not after a conversion, whose packer state an entry made there hangs on): the member's DRAM
// side served and TRISC0's words taken.
static void pf_gap(const volatile TtDsv41PfRunJob &job, PfDram &dram, PfWords &words) {
    pf_dram_service(job, dram);
    pf_words(job, words);
}

// The member's deals in turn, each as TRISC0 hands it over, to the end: a row's conversion, unit, pulls and merges, or
// a hold; a window member's cued entries at the gaps between them (a part's cycles are without them). A selected unit
// takes its share of the row's selections (dsv41_unit_keys), with none it has no unit. Returns whether
// every task read was the row's and one the member can run.
static bool pf_run_deals(const volatile TtDsv41PfRunJob &job, PfDram &dram,
                         uint32_t (&stats)[TT_DSV41_PF_BRISC_STATS]) {
    const uint32_t unit = job.unit;
    const bool window = dsv41_unit_keys(TT_DSV41_PF_ROW_KEYS, unit) == 0u;
    PfWords words{{}, 0u, 0u, 0u, 0u, 0u, job.kv_norm_addr ? pf_no_run : 0u, {}};
    // The run whose layer's sinks the member holds: those of a job that names no table are host-landed.
    uint32_t sinks_run = words.run;
    // BRISC's place in the launch's rows.
    TtDsv41PfRunAt place{};
    for (uint32_t n = 0, t = 0;; ++n) {
        uint32_t at = wall_clock(), entry = words.entry;
        const uint32_t began = at;
        const auto lap = [&](uint32_t stat) {
            const uint32_t now = wall_clock();
            stats[stat] += now - at - (words.entry - entry);
            at = now;
            entry = words.entry;
        };
        do {
            pf_gap(job, dram, words);
        } while (words.taken == words.kept);
        const uint32_t dealt = words.deals[words.taken++ % pf_deals_ahead];
        lap(TT_DSV41_PF_STAT_GATHER_WAIT);
        if (dealt == TT_DSV41_PF_DEAL_END && !dsv41_job_failed()) {
            pf_steps_done(pf_steps());
        }
        if (dealt == TT_DSV41_PF_DEAL_END || dsv41_job_failed()) {
            return true;
        }
        if (dealt == TT_DSV41_PF_DEAL_HOLD) {
            pf_hold(job, dram);
            lap(TT_DSV41_PF_STAT_HOLD);
            mailbox_push(MAILBOX_TRISC(0u), wall_clock());
            continue;
        }
        const volatile TtDsv41PfTask &task = pf_task(t);
        if (!pf_member_to(job, place, dealt, TT_DSV41_PF_READER_ROWS)) {
            return false;
        }
        const uint32_t run = place.run, selected = pf_selected(job, place, task);
        const uint32_t keys = dsv41_unit_keys(selected, unit),
                       tiles = window ? TT_DSV41_WINDOW_TILES : pf_key_tiles(keys);
        pf_steps_done(place.step);
        if (task.row != dsv41_pf_at_slot_row(place, job.slots, job.rows, dealt) || run >= pf_runs(job) ||
            task.q >= TT_DSV41_PF_QS || task.selected > TT_DSV41_PF_ROW_KEYS ||
            (!job.cache && selected != 0u && selected != TT_DSV41_PF_ROW_KEYS)) {
            return false;
        }
        if (job.q_pieces && !window && keys != 0u) {
            pf_q_scale_in(t);
        }
        if (!window) {
            pf_selected_runs(t, keys);
        }
        if (tiles != 0u && !pf_masks(t, tiles)) {
            return false;
        }
        if (keys != 0u) {
            pf_convert(dsv41_pf_staged(t), tiles);
        }
        if (window) {
            pf_window_convert(dsv41_pf_staged(0u));
        }
        lap(TT_DSV41_PF_STAT_CONVERT);
        mailbox_push(MAILBOX_TRISC(0u), wall_clock());
        pf_dram_service(job, dram);
        if (tiles != 0u) {
            pf_unit(task, t, tiles, pf_q_addr(job, task, t));
        }
        pf_done_out(job, t + 1u, task.scale_bits);
        lap(TT_DSV41_PF_STAT_UNIT);
        do {
            pf_gap(job, dram, words);
        } while (!pf_row_done(unit, t + 1u));
        if (job.q_pieces && !window) {
            store_settled((uint32_t)&((volatile TtDsv41PfTask *)dsv41_pf_task(t))->scale_bits,
                          PHYS_RD32(dsv41_pf_done(0u) + 4u + 4u * (t % 2u)));
        }
        lap(TT_DSV41_PF_STAT_ROW_WAIT);
        const uint32_t partials = pf_pulls(job, t, selected);
        lap(TT_DSV41_PF_STAT_PULL);
        pf_gap(job, dram, words);
        if (run != sinks_run) {
            constexpr uint32_t sinks = TT_DSV41_UNIT_MERGES * TT_DSV41_MERGE_STATS_BYTES;
            words.tables += pf_table_in(job, pf_sinks_table, job.sinks_addr, place.of_step, unit * sinks,
                                        TT_DSV41_PF_SINKS_ADDR, sinks);
            sinks_run = run;
        }
        pf_merges(task, partials);
        pf_debug_out(job, dealt);
        lap(TT_DSV41_PF_STAT_MERGE);
        if (job.o_out) {
            pf_o_out(job, task, dsv41_pf_at_count(place));
            if (dsv41_job_failed()) {
                return true;
            }
            lap(TT_DSV41_PF_STAT_O_OUT);
        }
        stats[TT_DSV41_PF_STAT_ROWS] = ++t;
        stats[TT_DSV41_PF_STAT_LAST_ROW] = dealt;
        stats[TT_DSV41_PF_STAT_ROWS_END] = at - dram.stream.begin;
        stats[TT_DSV41_PF_STAT_ROWS_TIME] += at - began;
        stats[TT_DSV41_PF_STAT_ENTRY] = words.entry;
        stats[TT_DSV41_PF_STAT_Q_IN] = words.q_in;
        stats[TT_DSV41_PF_STAT_TABLES] = words.tables;
    }
}

// The home chip's leaf on a member (TtDsv41PfRunJob): BRISC, the math server and TRISC2 run its rows' conversions,
// units and merges in turn; TRISC0 takes the quad's deals and gathers ahead of them (dsv41_pf_gather_main).
static void dsv41_pf_run(const volatile TtDsv41PfRunJob &job) {
    FENCE(); // The host's tables, behind the data cache.
    if (!pf_run_ok(job)) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    volatile uint32_t *ones = (volatile uint32_t *)TT_DSV41_PF_ONES_ADDR;
    for (uint32_t w = 0; w < TT_DSV41_ATTN_ONES_BYTES / 4u; ++w) {
        ones[w] = w < TT_MVMUL_TILE_DIM / 4u ? 0x7F7F7F7Fu : 0x40404040u;
    }
    pf_clear_ids();
    for (uint32_t w = 0; w < 2u * 64u / 4u; ++w) {
        PHYS_WR32(TT_DSV41_PF_RUNS_ADDR + 4u * w, 0u);
    }
    store_settled(TT_DSV41_PF_FLAG_OUT_ADDR, job.nonce);
    store_settled(TT_DSV41_PF_ORDER_ADDR, 0u);
    uint32_t stats[TT_DSV41_PF_BRISC_STATS];
    // Through a volatile pointer: zeroed by its loop, not a memset call.
    for (volatile uint32_t *stat = stats; stat != stats + TT_DSV41_PF_BRISC_STATS; ++stat) {
        *stat = 0u;
    }
    const uint32_t begin = wall_clock();
    PfDram dram{{begin, 0u, 0u, {}, 0u, 0u, 0u, 0u}, {begin, 0u, 0u, 0u, {}}};
    trisc_start(1u, dsv41_math_start);
    trisc_launch(0u, dsv41_pf_gather_start);
    mailbox_push(MAILBOX_TRISC(0u), (uint32_t)&job);
    const bool ok = pf_run_deals(job, dram, stats);
    trisc_halt(0u);
    trisc_stop(1u);
    cfg(120u, uint32_t(DataFormat::BF16));
    hc_dots_end();
    while (dram.fill.landed != job.fills) {
        pf_dram_service(job, dram);
    }
    PfStream &stream = dram.stream;
    stats[TT_DSV41_PF_STAT_ALL] = wall_clock() - begin;
    stats[TT_DSV41_PF_STAT_FILL_END] = dram.fill.end;
    stats[TT_DSV41_PF_STAT_STREAM_BYTES] = stream.landed;
    if (job.stream_cycles) {
        const uint32_t due = pf_stream_due(job, stream);
        stats[TT_DSV41_PF_STAT_STREAM_HELD] = stream.held;
        stats[TT_DSV41_PF_STAT_STREAM_LATE] = stream.late;
        stats[TT_DSV41_PF_STAT_STREAM_BEHIND] =
            stats[TT_DSV41_PF_STAT_ALL] > due ? stats[TT_DSV41_PF_STAT_ALL] - due : 0u;
    }
    pf_stream_end(stream);
    for (uint32_t i = 0; i < TT_DSV41_PF_BRISC_STATS; ++i) {
        PHYS_WR32(TT_DSV41_PF_STATS_ADDR + 4u * i, stats[i]);
    }
    if (!ok) {
        ep32_fail(TT_EP32_ERROR_JOB);
    }
}

// The run's compress jobs counted done in order, by the count lines of its `compressors` compressors on this tile
// (job j is compressor j mod compressors' j / compressors'th), as of the last fence.
static uint32_t pf_jobs_counted(uint32_t compressors) {
    uint32_t jobs = ~0u;
    for (uint32_t c = 0; c < compressors; ++c) {
        const uint32_t next = PHYS_RD32(dsv41_pf_deal_made(c)) * compressors + c;
        jobs = next < jobs ? next : jobs;
    }
    return jobs;
}

// The launch's rows the job deals: its runs' (TtDsv41PfDealJob runs).
static uint32_t pf_deal_runs(const volatile TtDsv41PfDealJob &job) {
    return dsv41_pf_launch_row(job.runs, pf_steps(), 0u);
}
static uint32_t pf_deal_rows(const volatile TtDsv41PfDealJob &job) {
    return dsv41_pf_launch_row(job.rows, pf_deal_runs(job), 0u);
}

// The run's rows that may be dealt, `since` cycles from the dealer's start: none under the compressors' lead, then
// those whose compress jobs are all counted done (the gate of the run's own entries; every row with no compressor).
static uint32_t pf_deal_covered(const volatile TtDsv41PfDealJob &job, uint32_t since) {
    if (since < job.lead_cycles) {
        return 0u;
    }
    if (job.compressors == 0u) {
        return pf_deal_rows(job);
    }
    return dsv41_pf_jobs_rows(job.position, job.rows, pf_jobs_counted(job.compressors));
}

// The dealer's wall clock `now` into row `row`'s flag line of place `place` (TtDsv41PfQFlag dealer).
static void pf_deal_stamp(uint32_t row, uint32_t place, uint32_t now) {
    PHYS_WR32(dsv41_pf_deal_q_flag(row, place) + __builtin_offsetof(TtDsv41PfQFlag, dealer), now);
}

// Whether the job's rows' q come from their chains (TtDsv41PfDealJob q_gate).
static bool pf_deal_gated(const volatile TtDsv41PfDealJob &job) {
    return job.q_gate[0].layer != 0u;
}

// Whether flag line `line`'s places all hold `layer` (dsv41_pf_deal_q_flag, the chip's landers'), as of the last
// fence.
static bool pf_deal_q_whole(uint32_t line, uint32_t layer) {
    for (uint32_t p = 0; p < TT_DSV41_BLOCK_CHIPS; ++p) {
        if (PHYS_RD32(dsv41_pf_deal_q_flag(line, p)) != layer) {
            return false;
        }
    }
    return true;
}

// Whether a place's line of flag line `line`, whose row is not dealt yet, holds `next`, the layer of its slot's next
// run: a piece of that run landed ahead of this one's deal. It fails the job, the launch row `row` and the place in
// the stats.
static bool pf_deal_q_ahead(uint32_t line, uint32_t next, uint32_t row) {
    for (uint32_t p = 0; p < TT_DSV41_BLOCK_CHIPS; ++p) {
        if (PHYS_RD32(dsv41_pf_deal_q_flag(line, p)) != next) {
            continue;
        }
        PHYS_WR32(TT_DSV41_PF_DEAL_STATS_ADDR + 4u * TT_DSV41_PF_DEAL_STAT_AHEAD_PLACE, p);
        store_settled(TT_DSV41_PF_DEAL_STATS_ADDR + 4u * TT_DSV41_PF_DEAL_STAT_AHEAD, row + 1u);
        ep32_fail(TT_EP32_ERROR_PIECE);
        return true;
    }
    return false;
}

// The launch's rows from `from` on whose q pieces are all flagged by their run's gate (its layer in its slot's gate's
// lines), in order, as of the last fence: the first row that lacks one, or whose line holds its slot's next run's
// layer (pf_deal_q_ahead). Each row seen whole is stamped `now` in its own slot's line. `at` is the walk's place,
// moved with it.
static uint32_t pf_deal_q_rows(const volatile TtDsv41PfDealJob &job, TtDsv41PfRunAt &at, uint32_t from, uint32_t now) {
    const uint32_t run_rows = job.rows, rows = pf_deal_rows(job), slots = job.slots;
    while (from < rows) {
        if (!pf_run_to(at, job.runs, run_rows, from, TT_DSV41_PF_DEAL_ORDER_ADDR, TT_DSV41_PF_READER_GATE)) {
            return from;
        }
        // The run that takes the slot again, the launch's slots on.
        const TtDsv41PfRunAt again = dsv41_pf_run_on(at, slots, job.runs, run_rows);
        // The run's rows that are rows (dsv41_pf_step_rows): the walk goes on from the run's end.
        const uint32_t slot = dsv41_pf_run_slot(slots, at.run),
                       end = at.first + dsv41_pf_step_rows(at.step, pf_steps(), run_rows, job.last_rows),
                       gate = job.q_gate[slot].layer, layer = tt_nonce_add(gate, dsv41_pf_at_count(at) - slot),
                       next = tt_nonce_add(gate, dsv41_pf_at_count(again) - slot),
                       lines = dsv41_pf_launch_row(run_rows, job.q_gate[slot].lines, 0u);
        for (; from < end; ++from) {
            const uint32_t line = lines + from - at.first;
            if (!pf_deal_q_whole(line, layer)) {
                (void)pf_deal_q_ahead(line, next, from);
                return from;
            }
            pf_deal_stamp(dsv41_pf_at_slot_row(at, slots, run_rows, from), TT_DSV41_PF_Q_FLAG_WHOLE, now);
        }
        from = at.first + run_rows;
    }
    return rows;
}

// Whether the job has runs whose entries its chains make (TtDsv41PfDealJob source_runs), and whether they are ones
// the dealer gates: runs of a step of a gated job with no compressor of its own, whose rows are whole jobs of whole
// pairs with a flag line each.
static bool pf_deal_sources(const volatile TtDsv41PfDealJob &job) {
    return (job.source_runs[0] | job.source_runs[1]) != 0u;
}
static bool pf_deal_sources_ok(const volatile TtDsv41PfDealJob &job) {
    const uint32_t sources[2] = {job.source_runs[0], job.source_runs[1]};
    for (uint32_t r = job.runs; r < 64u; ++r) {
        if (dsv41_pf_source_run(sources, r)) {
            return false;
        }
    }
    return pf_deal_gated(job) && job.compressors == 0u && job.position % 2u == 0u &&
           job.rows % TT_DSV41_PF_JOB_ROWS == 0u && job.rows / TT_DSV41_PF_JOB_ROWS <= TT_DSV41_PF_DEAL_JOBS;
}

// The launch's rows from `from` on whose own entries are in, in order, as of the last fence: every row of a run
// whose chains make none, and of a source run (TtDsv41PfDealJob source_runs) the rows of its jobs whose flag lines
// hold the run's layer (dsv41_pf_deal_job, the chip's landers'), up to the first job lacking, the jobs those of the
// run's rows that are rows (dsv41_pf_step_rows). `at` is the walk's place, moved with it.
static uint32_t pf_deal_made_rows(const volatile TtDsv41PfDealJob &job, TtDsv41PfRunAt &at, uint32_t from) {
    const uint32_t run_rows = job.rows, rows = pf_deal_rows(job);
    const uint32_t sources[2] = {job.source_runs[0], job.source_runs[1]};
    while (from < rows) {
        if (!pf_run_to(at, job.runs, run_rows, from, TT_DSV41_PF_DEAL_ORDER_ADDR, TT_DSV41_PF_READER_MADE)) {
            return from;
        }
        const uint32_t slot = dsv41_pf_run_slot(job.slots, at.run),
                       end = at.first + dsv41_pf_step_rows(at.step, pf_steps(), run_rows, job.last_rows),
                       layer = tt_nonce_add(job.q_gate[slot].layer, dsv41_pf_at_count(at) - slot);
        const bool source = dsv41_pf_source_run(sources, at.of_step);
        while (source && from < end &&
               PHYS_RD32(dsv41_pf_deal_job((from - at.first) / TT_DSV41_PF_JOB_ROWS)) == layer) {
            from += TT_DSV41_PF_JOB_ROWS;
        }
        if (source && from < end) {
            return from;
        }
        from = at.first + run_rows;
    }
    return rows;
}

// Whether the job has a scan's tops (TtDsv41PfDealJob top_pieces), and whether they are ones the dealer gates rows
// by: a gated job's, each selecting set's flag lines among the tile's, its steps and rows a step the selections'
// range's.
static bool pf_deal_tops(const volatile TtDsv41PfDealJob &job) {
    return job.top_pieces != 0u;
}
static bool pf_deal_tops_ok(const volatile TtDsv41PfDealJob &job) {
    return pf_deal_gated(job) && job.top_rounds != 0u && job.top_sets != 0u &&
           dsv41_pf_selection_held(pf_steps(), 0u, job.top_sets - 1u) &&
           dsv41_pf_top_lines_ok(job.top_sets, job.top_pieces) && job.rows <= TT_DSV41_PF_Q_ROWS &&
           pf_steps() <= TT_DSV41_PF_SELECTION_STEPS;
}

// The rows of a step that the flag lines of its selecting set `set` name (bit row % 32 of word row / 32 of `named`),
// as of the last fence: a line under one of the step's and set's rounds' nonces, the first `base`.
static void pf_deal_tops_named(const volatile TtDsv41PfDealJob &job, uint32_t set, uint32_t base,
                               volatile uint32_t *named) {
    for (uint32_t p = 0; p < job.top_pieces; ++p) {
        const volatile uint32_t *line =
            (const volatile uint32_t *)dsv41_pf_deal_top(dsv41_pf_top_lines(set, job.top_pieces) + p);
        const uint32_t nonce = line[0], rows = line[3] & 0xFFFFu;
        const bool own = ((nonce ^ base) & ~TT_NONCE_COUNT_MASK) == 0u &&
                         ((nonce - base) & TT_NONCE_COUNT_MASK) < job.top_rounds && rows <= TT_DSV41_PF_TOP_ROWS;
        for (uint32_t i = 0; own && i < rows; ++i) {
            const uint32_t row = (line[2] >> 16u * i & 0xFFFFu) % TT_DSV41_PF_Q_ROWS;
            named[row / 32u] |= 1u << row % 32u;
        }
    }
}

// The rows from launch row `from` to `end` of the run at `at`, of selecting set `set`, whose selections are in, in
// order: a row under the select-all rule at the run's source's ratio, which takes none, and a row a flag line names
// (pf_deal_tops_named).
static uint32_t pf_deal_run_tops(const volatile TtDsv41PfDealJob &job, const TtDsv41PfRunAt &at, uint32_t set,
                                 uint32_t from, uint32_t end) {
    // Volatile: zeroed by its loop, not a memset call.
    volatile uint32_t named[TT_DSV41_PF_Q_ROWS / 32u];
    for (uint32_t w = 0; w < TT_DSV41_PF_Q_ROWS / 32u; ++w) {
        named[w] = 0u;
    }
    pf_deal_tops_named(job, set, tt_nonce_add(job.nonce, (at.step * job.top_sets + set) * job.top_rounds), named);
    const uint32_t ratio = dsv41_layer_ratio(job.index_layers[0], job.index_layers[1], job.candidate_layer, at.of_step);
    for (; from < end; ++from) {
        const uint32_t row = from - at.first,
                       sees =
                           dsv41_pf_select_all(dsv41_pf_at_group_position(at, 1u, job.position, job.rows, from), ratio);
        if (sees > TT_DSV41_PF_ROW_KEYS && (named[row / 32u] >> row % 32u & 1u) == 0u) {
            break;
        }
    }
    return from;
}

// The launch's rows from `from` on whose selections are in, in order, as of the last fence: every row of a run that
// reads no selecting set of the range (a layer before the job's select_layer), and of any other the rows
// pf_deal_run_tops gives, up to the first lacking. `at` is the walk's place, moved with it.
static uint32_t pf_deal_top_rows(const volatile TtDsv41PfDealJob &job, TtDsv41PfRunAt &at, uint32_t from) {
    const uint32_t run_rows = job.rows, rows = pf_deal_rows(job);
    while (from < rows) {
        if (!pf_run_to(at, job.runs, run_rows, from, TT_DSV41_PF_DEAL_ORDER_ADDR, TT_DSV41_PF_READER_TOPS)) {
            return from;
        }
        const uint32_t end = at.first + dsv41_pf_step_rows(at.step, pf_steps(), run_rows, job.last_rows),
                       set = dsv41_pf_selection_set(job.index_layers[0], job.index_layers[1], job.select_layer,
                                                    at.of_step);
        from = set < job.top_sets ? pf_deal_run_tops(job, at, set, from, end) : end;
        if (from < end) {
            return from;
        }
        from = at.first + run_rows;
    }
    return rows;
}

// Whether the job's runs and their gates are ones the dealer deals: a gate a run slot of a gated job, each on a
// slot's lines; several runs only of gated rows with no compressor.
static bool pf_deal_runs_ok(const volatile TtDsv41PfDealJob &job) {
    const uint32_t runs = pf_deal_runs(job), slots = runs < job.slots ? runs : job.slots;
    if (!dsv41_pf_steps_ok(pf_steps()) || runs == 0u || (runs > 1u && (!pf_deal_gated(job) || job.compressors)) ||
        !dsv41_pf_slots_ok(job.slots)) {
        return false;
    }
    if (pf_deal_sources(job) && !pf_deal_sources_ok(job)) {
        return false;
    }
    for (uint32_t slot = 0; pf_deal_gated(job) && slot < slots; ++slot) {
        if (job.q_gate[slot].layer == 0u || job.q_gate[slot].lines >= slots) {
            return false;
        }
    }
    return true;
}

// Whether the job's last step's rows (TtDsv41PfDealJob last_rows) are ones the dealer deals: a part step only of
// rows with no compressor, whose cover counts whole steps.
static bool pf_deal_part_ok(const volatile TtDsv41PfDealJob &job) {
    return dsv41_pf_last_rows_ok(job.rows, job.last_rows) && (job.last_rows == job.rows || job.compressors == 0u);
}

// Engram's server alone (dsv41_prefill_map.h, Engram's lookups in a prefill launch), on TRISC1 of a home block's
// chip's owner TT_DSV41_ENGRAM_SERVER: the job's steps in turn, each decode's server's step (engram_serve) under the
// step's nonce, on decode's server's initiator and transactions of NoC 0, cleared first. The tile has no asker and
// no go line: a step's sections wait on their askers' lines alone, and its stamps, step 0's, count from the
// server's start of the step.
extern "C" void dsv41_pf_engram_serve_main() {
    constexpr uint32_t ids[] = {DSV41_ENGRAM_READ_ID, DSV41_ENGRAM_CLAIM_ID, DSV41_ENGRAM_CREDIT_ID,
                                DSV41_ENGRAM_PUT_ID, DSV41_ENGRAM_WRITE_ID};
    TtDsv41EngramOwnerJob job;
    copy_words(&job, (const volatile TtDsv41EngramOwnerJob *)mailbox_pop(MAILBOX_BRISC), sizeof(job));
    const uint32_t local = noc_local_coord(NOC0_BASE), launch = job.nonce;
    for (const uint32_t id : ids) {
        noc_clear_outstanding(NOC0_BASE, id);
    }
    Dsv41Producer serves =
        dsv41_producer(TT_DSV41_ENGRAM_SERVE_LINES_ADDR, NOC0_BASE, DSV41_ENGRAM_CLAIM_ID, DSV41_ENGRAM_CREDIT_ID);
    bool served = true;
    for (uint32_t step = 0; served && step < job.steps; ++step) {
        job.nonce = tt_nonce_add(launch, step * TT_DSV41_STEP_NONCES);
        store_settled(TT_DSV41_ENGRAM_GO_ADDR, wall_clock());
        served = engram_serve(job, serves, local, 0u);
    }
    noc_wait_accepted(NOC0_BASE, DSV41_ENGRAM_BUF);
    while (!noc_writes_sent(NOC0_BASE, DSV41_ENGRAM_PUT_ID)) {
    }
    mailbox_push(MAILBOX_BRISC, 0u);
}

TT_TRISC_ENTRY(dsv41_pf_engram_serve_start, dsv41_pf_engram_serve_main);

// Whether the server runs the job: decode's rule of a step of the lookups (engram_job_runs) on the server's tile of a
// chip of the launch's home block, its steps a prefill launch's.
static bool pf_engram_serve_runs(TtDsv41EngramOwnerJob job) {
    const uint32_t steps = job.steps;
    job.steps = 1u;
    return dsv41_pf_steps_ok(steps) && engram_job_runs(job) &&
           job.asker % TT_DSV41_CHIP_OWNERS == TT_DSV41_ENGRAM_SERVER &&
           job.place / TT_DSV41_BLOCK_CHIPS == poll_word(TT_DSV41_PF_ENGRAM_HOME_ADDR);
}

// The server started from the job at `posted`, on the tile's BRISC. False, the job failed (TT_EP32_ERROR_JOB), for a
// job it does not run.
static bool pf_engram_serve_begin(const volatile TtDsv41EngramOwnerJob &posted) {
    TtDsv41EngramOwnerJob job;
    copy_words(&job, &posted, sizeof(job));
    if (!pf_engram_serve_runs(job)) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return false;
    }
    trisc_launch(1u, dsv41_pf_engram_serve_start);
    mailbox_push(MAILBOX_TRISC(1u), (uint32_t)&posted);
    return true;
}

static void pf_engram_serve_join() {
    (void)mailbox_pop(MAILBOX_TRISC(1u));
    trisc_halt(1u);
}

// A job of kind TT_EP32_KIND_DSV41_ENGRAM_OWNER on the prefill image (dsv41_engram_owner): the server, to its end.
static void pf_engram_server(const volatile TtDsv41EngramOwnerJob &posted) {
    if (pf_engram_serve_begin(posted)) {
        pf_engram_serve_join();
    }
}

// Whether the run's dealer's tile serves its chip's buckets too, started then: the host laid the server's job under
// the launch's nonce (TT_DSV41_PF_ENGRAM_JOB_ADDR).
static bool pf_deal_serves(uint32_t launch) {
    const volatile TtDsv41EngramOwnerJob &server = *(const volatile TtDsv41EngramOwnerJob *)TT_DSV41_PF_ENGRAM_JOB_ADDR;
    return server.nonce == launch && pf_engram_serve_begin(server);
}

// The run's dealer (TtDsv41PfDealJob): each quad's asks answered in turn with the next of the launch's rows (its
// runs' in turn, a part step's up to its last row), a hold where the quad's record has one due by the rows dealt, or
// the end once the rows are out; it ends when every quad has its end. A sweep of the quads begins behind the quad
// the last sweep answered last: where a gate lets fewer rows through than the quads ask for (a scan's tops at a long
// context), every asking quad still takes a row of every run, which a member's order rests on
// (dsv41_pf_order_holds). A deal's word goes from a line of its own, reused once the writes before it are
// acknowledged. An ask for a row that may not be dealt yet (pf_deal_covered, pf_deal_q_rows, pf_deal_made_rows) stays
// unanswered until it may, but a quad's second ask where the run of its first row has no row left: its window member
// holds that first row until the ask is answered (dsv41_pf_gather_main), and the next run's rows wait on that row's
// o, so the ask is answered with a hold and the quad asks again.
static void dsv41_pf_deal_run(const volatile TtDsv41PfDealJob &job) {
    FENCE(); // The host's records, behind the data cache.
    if (!pf_deal_runs_ok(job) || job.rows == 0u || job.rows > TT_DSV41_PF_MAX_ROWS / pf_deal_runs(job) ||
        job.quads == 0u || job.quads > TT_DSV41_PF_MAX_QUADS || job.compressors > TT_DSV41_PF_MAX_COMPRESSORS ||
        (pf_deal_gated(job) && job.rows > TT_DSV41_PF_Q_ROWS) || !pf_deal_part_ok(job) ||
        (pf_deal_tops(job) && !pf_deal_tops_ok(job))) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    const uint32_t rows = pf_deal_rows(job);
    const volatile TtDsv41PfDealQuad *quads = (const volatile TtDsv41PfDealQuad *)TT_DSV41_PF_DEAL_QUADS_ADDR;
    const bool serves = pf_deal_serves(job.nonce);
    const uint32_t local = noc_local_coord(PF_DEAL_NOC), begin = wall_clock();
    // Volatile: zeroed by its loop, not a memset call.
    volatile uint32_t asks[TT_DSV41_PF_MAX_QUADS], held[TT_DSV41_PF_MAX_QUADS];
    for (uint32_t q = 0; q < job.quads; ++q) {
        asks[q] = 0u;
        held[q] = 0u;
    }
    uint32_t first = 0, gated = 0, last = 0, q_rows = pf_deal_gated(job) ? 0u : rows,
             made_rows = pf_deal_sources(job) ? 0u : rows, top_rows = pf_deal_tops(job) ? 0u : rows;
    // The places of the gates' walks and of the deals. The runs dealt whole and the steps they end go to the tile's
    // stat and loop line, as a walk's print and a stopped launch's report read them.
    TtDsv41PfRunAt gate{}, jobs{}, tops{}, deal{};
    bool waiting = false;
    PHYS_WR32(TT_DSV41_PF_DEAL_ORDER_ADDR, 0u);
    PHYS_WR32(TT_DSV41_PF_DEAL_STATS_ADDR + 4u * TT_DSV41_PF_DEAL_STAT_AHEAD, 0u);
    PHYS_WR32(TT_DSV41_PF_DEAL_STATS_ADDR + 4u * TT_DSV41_PF_DEAL_STAT_RUNS, 0u);
    PHYS_WR32(TT_DSV41_PF_DEAL_STATS_ADDR + 4u * TT_DSV41_PF_DEAL_STAT_MADE_ROWS, made_rows);
    for (uint32_t next = 0, ended = 0, deals = 0, turn = 0; ended < job.quads;) {
        FENCE();
        if (q_rows < rows) {
            q_rows = pf_deal_q_rows(job, gate, q_rows, wall_clock());
            PHYS_WR32(TT_DSV41_PF_DEAL_STATS_ADDR + 4u * TT_DSV41_PF_DEAL_STAT_Q_ROWS, q_rows);
        }
        if (made_rows < rows) {
            made_rows = pf_deal_made_rows(job, jobs, made_rows);
            PHYS_WR32(TT_DSV41_PF_DEAL_STATS_ADDR + 4u * TT_DSV41_PF_DEAL_STAT_MADE_ROWS, made_rows);
        }
        // A set's flag lines are many: they are walked only where the deal stands at them.
        if (top_rows < rows && top_rows <= next) {
            top_rows = pf_deal_top_rows(job, tops, top_rows);
        }
        if (dsv41_job_failed()) {
            return;
        }
        const uint32_t since = wall_clock() - begin, made = pf_deal_covered(job, since),
                       landed = made_rows < q_rows ? made_rows : q_rows,
                       flagged = landed < top_rows ? landed : top_rows, covered = made < flagged ? made : flagged;
        gated += waiting ? since - last : 0u;
        last = since;
        waiting = false;
        uint32_t answered = turn;
        for (uint32_t k = 0; k < job.quads; ++k) {
            const uint32_t q = turn + k < job.quads ? turn + k : turn + k - job.quads;
            const uint32_t ask = asks[q];
            if (PHYS_RD32(dsv41_pf_deal_ask(q)) == ask) {
                continue;
            }
            const volatile TtDsv41PfDealQuad &quad = quads[q];
            const uint32_t holds = held[q];
            const bool hold = holds < quad.holds && next >= quad.hold_at[holds];
            // The quad's second ask after a first row, the run's rows out and the next run's first not to be dealt yet.
            const bool run_out =
                ask == 1u && holds == 0u && next < rows && next >= covered && next >= deal.first + job.rows;
            const uint32_t dealt = hold || run_out ? TT_DSV41_PF_DEAL_HOLD : next < rows ? next : TT_DSV41_PF_DEAL_END;
            if (dealt < TT_DSV41_PF_DEAL_HOLD && dealt >= covered) {
                waiting = true;
                continue;
            }
            first = dealt == 0u ? since : first;
            const bool row = dealt < TT_DSV41_PF_DEAL_HOLD;
            if (row &&
                !pf_run_to(deal, job.runs, job.rows, dealt, TT_DSV41_PF_DEAL_ORDER_ADDR, TT_DSV41_PF_READER_DEAL)) {
                return;
            }
            if (row && pf_deal_gated(job)) {
                pf_deal_stamp(dsv41_pf_at_slot_row(deal, job.slots, job.rows, dealt), TT_DSV41_PF_Q_FLAG_DEALT,
                              begin + since);
            }
            held[q] = holds + (hold ? 1u : 0u);
            next += row ? 1u : 0u;
            if (row && next == deal.first + dsv41_pf_step_rows(deal.step, pf_steps(), job.rows, job.last_rows)) {
                const TtDsv41PfRunAt on = dsv41_pf_run_next(deal, job.runs, job.rows);
                next = on.first;
                PHYS_WR32(TT_DSV41_PF_DEAL_STATS_ADDR + 4u * TT_DSV41_PF_DEAL_STAT_RUNS, on.run);
                pf_steps_done(on.step);
            }
            ended += dealt == TT_DSV41_PF_DEAL_END ? 1u : 0u;
            asks[q] = ask + 1u;
            answered = q + 1u;
            const uint32_t line = TT_DSV41_PF_DEAL_OUT_ADDR + deals % TT_DSV41_PF_DEAL_OUT_LINES * 16u;
            if (deals++ % TT_DSV41_PF_DEAL_OUT_LINES == 0u) {
                noc_wait_done(PF_DEAL_NOC, DSV41_SHARED_WRITE_ID);
            }
            store_settled(line, dsv41_pf_deal_word(ask, dealt));
            for (uint32_t m = 0; m < TT_DSV41_ROW_UNITS; ++m) {
                noc_write_ordered(PF_DEAL_NOC, local, quad.members[m], dsv41_pf_deal(ask), line, 16u,
                                  DSV41_SHARED_WRITE_ID);
            }
        }
        turn = answered < job.quads ? answered : 0u;
    }
    noc_wait_done(PF_DEAL_NOC, DSV41_SHARED_WRITE_ID);
    PHYS_WR32(TT_DSV41_PF_DEAL_STATS_ADDR + 4u * TT_DSV41_PF_DEAL_STAT_FIRST, first);
    PHYS_WR32(TT_DSV41_PF_DEAL_STATS_ADDR + 4u * TT_DSV41_PF_DEAL_STAT_GATED, gated);
    PHYS_WR32(TT_DSV41_PF_DEAL_STATS_ADDR + 4u * TT_DSV41_PF_DEAL_STAT_ALL, wall_clock() - begin);
    if (serves) {
        pf_engram_serve_join();
    }
}

// decode's dsv41_compress_index with wk resident: its strips lie at the job's stage_addr in the compressor's L1 (the
// host's), where decode streams them from DRAM a job; the keys' norm, RoPE and pack are decode's, line for line. The
// cycles under wk's strips are added to `wk`.
static void pf_compress_index(const volatile TtDsv41CompressJob &job, uint32_t keys, uint32_t &wk) {
    constexpr uint32_t k_tiles = TT_DSV41_HEAD_DIM / TT_MVMUL_TILE_DIM, key_bytes = TT_DSV41_INDEX_DIM * 2u;
    const uint32_t user_rows = job.rows, rows = user_rows * index_key_rows;
    const uint32_t totals = job.scratch_addr + user_rows * key_bytes, begin = wall_clock();
    matmul_begin<DataFormat::BF16, TT_EP32_INPUT_BLOCKS, DataFormat::BF16, false>(k_tiles);
    for (uint32_t s = 0; s < index_key_rows; ++s) {
        matmul_block_dst<DataFormat::BF16, TT_EP32_INPUT_BLOCKS, true>(
            job.stage_addr + s * TT_DSV41_COMPRESS_WK_STRIP_BYTES, job.latent_addr, k_tiles);
        pack_rows_strided(0u, user_rows, job.scratch_addr + s * 32u, key_bytes);
    }
    matmul_end();
    wk += wall_clock() - begin;
    pack_config(true, true, false);
    math_pack_config(DataFormat::BFP8, DataFormat::BF16, DataFormat::FP32, true);
    FENCE();
    faces_to_dst(DataFormat::BF16, job.scratch_addr, 0u, user_rows / 2u);
    merge_dst_setup();
    merge_unpack(job.knorm_addr, index_key_rows, index_weight_row);
    for (uint32_t k = 0; k < keys; ++k) {
        merge_unpack(job.rope_addr + k * TT_DSV41_COMPRESS_ROPE_BYTES, TT_DSV41_MERGE_ROPE_CHUNKS,
                     index_rope_row + 4u * k);
    }
    wait_tensix(WAIT_UNPACK0);
    PHYS_WR32(PC_BUF(1u), DSV41_MATH_INDEX_NORM);
    PHYS_WR32(PC_BUF(1u), keys);
    pcbuf_wait_idle(1u);
    pack_dst_rows(index_total_row, 4u * keys, totals, 64u);
    FENCE();
    PHYS_WR32(PC_BUF(1u), DSV41_MATH_INDEX_ENTRY);
    PHYS_WR32(PC_BUF(1u), keys);
    for (uint32_t k = 0; k < keys; ++k) {
        const float total = *(const volatile float *)(totals + k * 4u * 64u);
        PHYS_WR32(PC_BUF(1u), std::bit_cast<uint32_t>(dsv41_inverse_rms(total, TT_DSV41_INDEX_DIM)));
    }
    pcbuf_wait_idle(1u);
    math_pack_config(DataFormat::BFP8, DataFormat::BF16, DataFormat::BF16, true);
    pack_bfp_config(DataFormat::BFP4, rows * TT_MVMUL_TILE_DIM);
    pack_dst_rows(0u, rows, job.index_addr, 32u);
    FENCE();
    pack_source_y_stride(0u);
    math_pack_config(DataFormat::BFP8, DataFormat::BFP8, DataFormat::FP32, true);
    pack_config(true, true, false);
}

// A compressor's kernel job of `n` rows, of its areas' TT_DSV41_PF_JOB_ROWS: decode's dsv41_compress_tail for a
// count below the job's rows (the norm's weights in Dst, the last row first where it leaves state), then decode's
// dsv41_compress_pass over the resident wk (pf_compress_index), with no index chunk written: from an odd position at
// ratio 2 the first row's pair's state from the ring, each row (decode's rows, entry and main KV write, unchanged),
// the index keys, the writes acknowledged. Returns the job's new entries; its cycles by part to `stats`.
static uint32_t pf_compress_job(const volatile TtDsv41CompressJob &c, uint32_t n,
                                uint32_t (&stats)[TT_DSV41_PFC_STATS]) {
    const uint32_t begin = wall_clock(), e = dsv41_compress_entry0(c);
    merge_dst_setup();
    merge_unpack(c.norm_addr, TT_DSV41_ATTN_CHUNKS, kv_weight_row);
    const bool tail = c.ratio == 2u && (c.position + n) % 2u == 1u;
    if (tail) {
        dsv41_compress_row_in(c, n - 1u);
    }
    if (c.ratio == 2u && c.position % 2u == 1u) {
        mvmul_read_strip(DramRef{c.state_coord, dsv41_compress_state_slot(c, c.position - 1u)}, 0u,
                         TT_DSV41_COMPRESS_STATE_BYTES, c.state_addr, DSV41_SHARED_POLL_ID);
        noc_wait_reads(NOC0_BASE, DSV41_SHARED_POLL_ID);
    }
    uint32_t k = 0;
    for (uint32_t j = 0; j < (tail ? n - 1u : n); ++j) {
        if (!dsv41_compress_row_in(c, j)) {
            continue;
        }
        merge_dst_setup();
        merge_unpack(c.rope_addr + k * TT_DSV41_COMPRESS_ROPE_BYTES, TT_DSV41_MERGE_ROPE_CHUNKS, kv_rope_row);
        wait_tensix(WAIT_UNPACK0);
        dsv41_compress_entry(c.latent_addr + k * 32u, c.entries_addr + k * TT_DSV41_COMPRESS_ENTRY_BYTES,
                             c.scratch_addr);
        dsv41_compress_kv_write(c, k, e + k);
        ++k;
    }
    const uint32_t rows = wall_clock();
    uint32_t wk = 0;
    if (k != 0u) {
        pf_compress_index(c, k, wk);
    }
    const uint32_t keys = wall_clock();
    noc_wait_done(NOC0_BASE, DSV41_SHARED_WRITE_ID);
    stats[TT_DSV41_PFC_STAT_ROWS] += rows - begin;
    stats[TT_DSV41_PFC_STAT_WK] += wk;
    stats[TT_DSV41_PFC_STAT_KEYS] += keys - rows - wk;
    stats[TT_DSV41_PFC_STAT_ACKS] += wall_clock() - keys;
    return k;
}

// Job `j`'s `keys` new entries, as the kernel packed them, to their places in the cache's lay on their cache tiles
// (an entry's exponents, then its datums; none without the job's cache) and its packed index keys to the dealer's
// tile; acknowledged.
static void pf_compress_out(const volatile TtDsv41PfCompressJob &job, const volatile TtDsv41CompressJob &c, uint32_t j,
                            uint32_t keys) {
    constexpr uint32_t exps = TT_DSV41_ATTN_CHUNKS;
    const volatile uint32_t *tiles = (const volatile uint32_t *)TT_DSV41_PFC_TILES_ADDR;
    const uint32_t local = noc_local_coord(NOC0_BASE), first = dsv41_compress_entry0(c);
    for (uint32_t k = 0; job.cache && k < keys; ++k) {
        const uint32_t place = dsv41_pf_cache_place(job.cache_first, first + k),
                       coord = tiles[dsv41_pf_cache_tile(place)],
                       entry = c.entries_addr + k * TT_DSV41_COMPRESS_ENTRY_BYTES;
        const TtDsv41PfCached at = dsv41_pf_cached(place);
        noc_write_ordered(NOC0_BASE, local, coord, at.exps, entry, exps, DSV41_SHARED_WRITE_ID);
        noc_write_ordered(NOC0_BASE, local, coord, at.datums, entry + exps, TT_DSV41_PF_ENTRY_DATUM_BYTES,
                          DSV41_SHARED_WRITE_ID);
    }
    if (keys != 0u) {
        noc_write_ordered(NOC0_BASE, local, job.dealer, dsv41_pf_keys(j), c.index_addr, TT_DSV41_PF_KEYS_BYTES,
                          DSV41_SHARED_WRITE_ID);
    }
    noc_wait_done(NOC0_BASE, DSV41_SHARED_WRITE_ID);
}

static void pf_stall(uint32_t cycles) {
    const uint32_t begin = wall_clock();
    while (wall_clock() - begin < cycles) {
    }
}

static bool pf_compress_ok(const volatile TtDsv41PfCompressJob &job, const volatile TtDsv41CompressJob &c) {
    constexpr TtDsv41CompressJob areas = dsv41_pf_compress_areas();
    if (!dsv41_pf_compressors_ok(job.tiles) || job.tile >= job.tiles || job.rows == 0u ||
        job.rows > TT_DSV41_PF_MAX_ROWS || dsv41_pf_jobs(job.position, job.rows) > TT_DSV41_PF_MAX_JOBS ||
        job.block_dram % 64u || job.cache_first % TT_DSV41_PF_CHUNK_ENTRIES || job.cache > 1u) {
        return false;
    }
    const uint64_t end = uint64_t(job.cache_first) + (job.position + job.rows) / (c.ratio == 2u ? 2u : 1u);
    return dsv41_compress_job_ok(c) && c.passes == 1u && c.rows == areas.rows && c.kv_addr == areas.kv_addr &&
           c.scales_addr == areas.scales_addr && c.rope_addr == areas.rope_addr && c.index_mask == 0u &&
           (job.cache == 0u || end <= TT_DSV41_PF_CACHE_ENTRIES);
}

// The run's compressor (TtDsv41PfCompressJob): its jobs in turn on BRISC and the math server, each one's block read
// from DRAM, the kernel's job at its position, its entries and keys sent, then its count to the dealer (from a line
// that the next job's acknowledged writes free).
static void dsv41_pf_compress_run(const volatile TtDsv41PfCompressJob &job) {
    const volatile TtDsv41CompressJob &c = *(const volatile TtDsv41CompressJob *)TT_DSV41_PFC_KERNEL_ADDR;
    FENCE(); // The host's kernel job and tiles, behind the data cache.
    if (!pf_compress_ok(job, c)) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    const uint32_t jobs = dsv41_pf_jobs(job.position, job.rows), local = noc_local_coord(NOC0_BASE);
    uint32_t stats[TT_DSV41_PFC_STATS];
    // Through a volatile pointer: zeroed by its loop, not a memset call.
    for (volatile uint32_t *stat = stats; stat != stats + TT_DSV41_PFC_STATS; ++stat) {
        *stat = 0u;
    }
    const uint32_t begin = wall_clock();
    trisc_start(1u, dsv41_math_start);
    for (uint32_t j = job.tile, done = 0; j < jobs; j += job.tiles) {
        if (j == job.stall_job) {
            pf_stall(job.stall_cycles);
        }
        const TtDsv41PfJobRows rows = dsv41_pf_job_rows(job.position, job.rows, j);
        const uint32_t at = wall_clock();
        mvmul_read_strip(DramRef{c.kv_coord[j % TT_BH_DRAM_CHANNELS], dsv41_pf_block_dram(job.block_dram, j)}, 0u,
                         TT_DSV41_PF_BLOCK_BYTES, TT_DSV41_PFC_BLOCK_ADDR, DSV41_SHARED_POLL_ID);
        noc_wait_reads(NOC0_BASE, DSV41_SHARED_POLL_ID);
        FENCE(); // The block landed behind the data cache.
        store_settled((uint32_t)&c.position, rows.first);
        const uint32_t read = wall_clock();
        const uint32_t keys = pf_compress_job(c, rows.count, stats);
        const uint32_t made = wall_clock();
        pf_compress_out(job, c, j, keys);
        store_settled(TT_DSV41_PFC_MADE_OUT_ADDR, ++done);
        noc_write_ordered(NOC0_BASE, local, job.dealer, dsv41_pf_deal_made(job.tile), TT_DSV41_PFC_MADE_OUT_ADDR, 16u,
                          DSV41_SHARED_WRITE_ID);
        const uint32_t out = wall_clock();
        stats[TT_DSV41_PFC_STAT_READ] += read - at;
        stats[TT_DSV41_PFC_STAT_OUT] += out - made;
        stats[TT_DSV41_PFC_STAT_JOBS] = done;
        stats[TT_DSV41_PFC_STAT_FIRST] = done == 1u ? out - begin : stats[TT_DSV41_PFC_STAT_FIRST];
        stats[TT_DSV41_PFC_STAT_LAST] = out - begin;
    }
    noc_wait_done(NOC0_BASE, DSV41_SHARED_WRITE_ID);
    trisc_stop(1u);
    stats[TT_DSV41_PFC_STAT_ALL] = wall_clock() - begin;
    for (uint32_t i = 0; i < TT_DSV41_PFC_STATS; ++i) {
        PHYS_WR32(TT_DSV41_PFC_STATS_ADDR + 4u * i, stats[i]);
    }
}

// A list of reads from DRAM (TtDsv41PfFill at `list`) in turn, a few in flight, on BRISC's shared poll transaction.
static void pf_reads_in(uint32_t list, uint32_t count) {
    constexpr uint32_t flight = 8u;
    const volatile TtDsv41PfFill *reads = (const volatile TtDsv41PfFill *)list;
    for (uint32_t i = 0; i < count; ++i) {
        mvmul_read_strip(DramRef{reads[i].coord, reads[i].addr}, 0u, reads[i].bytes, reads[i].dst,
                         DSV41_SHARED_POLL_ID);
        if (i % flight == flight - 1u) {
            noc_wait_reads(NOC0_BASE, DSV41_SHARED_POLL_ID);
        }
    }
    noc_wait_reads(NOC0_BASE, DSV41_SHARED_POLL_ID);
}

// Compress job `j`'s keys, from its block of the keys' table, into the holder's chunks of the tail they fall in.
// False for a key of the holder's shards past its chunks.
static bool pf_hold_place(const volatile TtDsv41PfHoldJob &job, uint32_t j) {
    const TtDsv41PfJobKeys made = dsv41_pf_job_keys(dsv41_pf_job_rows(job.position, job.rows, j), job.ratio);
    for (uint32_t c = 0; made.keys != 0u && c < dsv41_index_key_chunks(made.entry, made.keys); ++c) {
        const uint32_t chunk = made.entry / TT_DSV41_INDEX_CHUNK_KEYS + c,
                       shard = chunk % TT_DSV41_BLOCK_CHIPS - job.shard, at = chunk / TT_DSV41_BLOCK_CHIPS - job.chunk;
        if (shard >= job.shards) {
            continue;
        }
        if (at >= job.chunks) {
            return false;
        }
        dsv41_index_keys_place(TT_DSV41_PFH_TAIL_ADDR + (shard * job.chunks + at) * TT_DSV41_INDEX_CHUNK_BYTES, c,
                               dsv41_pf_keys(j), TT_DSV41_PF_JOB_ROWS, made.entry, made.keys);
    }
    return true;
}

// Whether the run's jobs are ones the holder counts: its compressors', or with none the chip's landers' flagged ones
// (dsv41_pf_hold_flagged_ok).
static bool pf_hold_jobs_ok(const volatile TtDsv41PfHoldJob &job) {
    return job.compressors != 0u ? dsv41_pf_compressors_ok(job.compressors)
                                 : dsv41_pf_hold_flagged_ok(job.position, job.rows, job.ratio);
}

static bool pf_hold_ok(const volatile TtDsv41PfHoldJob &job) {
    return job.rows != 0u && job.rows <= TT_DSV41_PF_MAX_ROWS &&
           dsv41_pf_jobs(job.position, job.rows) <= TT_DSV41_PF_MAX_JOBS && (job.ratio == 1u || job.ratio == 2u) &&
           pf_hold_jobs_ok(job) && job.shards != 0u && job.shard + job.shards <= TT_DSV41_BLOCK_CHIPS &&
           job.chunks != 0u && job.shards * job.chunks <= TT_DSV41_PFH_MAX_CHUNKS;
}

// The run's first jobs whose keys are in the keys' table, `placed` of them placed already, as of the last fence: those
// its compressors count done, or with no compressor those whose flag lines hold the job's nonce, in order
// (dsv41_pf_deal_job: pf_lander_keys' flags).
static uint32_t pf_hold_made(const volatile TtDsv41PfHoldJob &job, uint32_t placed, uint32_t jobs) {
    if (job.compressors != 0u) {
        const uint32_t counted = pf_jobs_counted(job.compressors);
        return counted < jobs ? counted : jobs;
    }
    while (placed < jobs && PHYS_RD32(dsv41_pf_deal_job(placed)) == job.nonce) {
        ++placed;
    }
    return placed;
}

// The run's holder (TtDsv41PfHoldJob): its tail's chunks in from index K, each compress job's keys placed once the
// job is counted (pf_hold_made), the jobs placed counted in its placed line after their keys are in L1, then the
// chunks written back.
static void dsv41_pf_hold_run(const volatile TtDsv41PfHoldJob &job) {
    FENCE(); // The host's reads, behind the data cache.
    if (!pf_hold_ok(job)) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    const volatile TtDsv41PfFill *chunks = (const volatile TtDsv41PfFill *)TT_DSV41_PFH_READS_ADDR;
    const uint32_t count = job.shards * job.chunks, jobs = dsv41_pf_jobs(job.position, job.rows);
    const uint32_t begin = wall_clock();
    PHYS_WR32(TT_DSV41_PFH_PLACED_ADDR + 4u, 0u);
    store_settled(TT_DSV41_PFH_PLACED_ADDR, job.nonce);
    pf_reads_in(TT_DSV41_PFH_READS_ADDR, count);
    const uint32_t read = wall_clock();
    uint32_t placing = 0, last = read;
    for (uint32_t placed = 0; placed < jobs;) {
        FENCE(); // The chunks, the keys and their counts land behind the data cache.
        const uint32_t through = pf_hold_made(job, placed, jobs);
        if (through == placed) {
            continue;
        }
        const uint32_t at = wall_clock();
        for (; placed < through; ++placed) {
            if (!pf_hold_place(job, placed)) {
                ep32_fail(TT_EP32_ERROR_JOB);
                return;
            }
        }
        FENCE();
        store_settled(TT_DSV41_PFH_PLACED_ADDR + 4u, placed);
        last = wall_clock();
        placing += last - at;
    }
    const uint32_t local = noc_local_coord(NOC0_BASE);
    for (uint32_t i = 0; i < count; ++i) {
        noc_write_ordered(NOC0_BASE, local, chunks[i].coord, chunks[i].addr, chunks[i].dst, chunks[i].bytes,
                          DSV41_SHARED_WRITE_ID);
    }
    noc_wait_done(NOC0_BASE, DSV41_SHARED_WRITE_ID);
    const uint32_t end = wall_clock();
    PHYS_WR32(TT_DSV41_PFH_STATS_ADDR + 4u * TT_DSV41_PFH_STAT_READ, read - begin);
    PHYS_WR32(TT_DSV41_PFH_STATS_ADDR + 4u * TT_DSV41_PFH_STAT_PLACE, placing);
    PHYS_WR32(TT_DSV41_PFH_STATS_ADDR + 4u * TT_DSV41_PFH_STAT_WRITE, end - last);
    PHYS_WR32(TT_DSV41_PFH_STATS_ADDR + 4u * TT_DSV41_PFH_STAT_LAST, last - begin);
    PHYS_WR32(TT_DSV41_PFH_STATS_ADDR + 4u * TT_DSV41_PFH_STAT_ALL, end - begin);
}

// The transaction of the kernel's ring's first slot, which pf_clear_ids leaves.
#define PFS_RING_ID 0u

// A round's quads' q and weights from DRAM, the run's first quad's at `q_dram`, to its segments' q (a quad's tail
// segment shares its q), landed.
static void pf_scan_q_in(const volatile TtDsv41ScanJob &k, const volatile TtDsv41PfScanRound &round, uint32_t q_dram) {
    for (uint32_t i = 0; i < round.quads; ++i) {
        const uint32_t quad = round.quad[i];
        mvmul_read_strip(DramRef{k.coord[quad % TT_BH_DRAM_CHANNELS], dsv41_pfs_q_dram(q_dram, quad)}, 0u,
                         TT_DSV41_PFS_Q_BYTES, round.segment[i].q_addr, DSV41_SHARED_POLL_ID);
    }
    noc_wait_reads(NOC0_BASE, DSV41_SHARED_POLL_ID);
}

// Whether the first words of the `lines` 16 B lines at `at` all hold `word`.
static bool pf_lines_hold(uint32_t at, uint32_t lines, uint32_t word) {
    for (uint32_t i = 0; i < lines; ++i) {
        if (PHYS_RD32(at + i * 16u) != word) {
            return false;
        }
    }
    return true;
}

// A launch's scan's round's q gate: until every index piece's flag line of the round's quads' halves of step `step`
// (dsv41_pf_index_flag, on the holder's tile) holds `layer`, the layer of the turn's set in the step. A half's lines
// are read tile to tile into the round's first segment's q, which the q's read then takes.
static void pf_scan_q_gate(const volatile TtDsv41PfScanJob &job, const volatile TtDsv41PfScanRound &round,
                           uint32_t step, uint32_t layer) {
    const uint32_t local = noc_local_coord(NOC0_BASE), stage = round.segment[0].q_addr;
    for (uint32_t i = 0; i < round.quads;) {
        const uint32_t half = (round.quad[i] * TT_DSV41_PF_JOB_ROWS - step * job.step_rows) / TT_DSV41_SHARED_TILE_ROWS;
        noc_read(NOC0_BASE, local, job.holder, dsv41_pf_index_flag(half, 0u, 0u), stage, TT_DSV41_PF_INDEX_HALF_BYTES,
                 DSV41_SHARED_POLL_ID);
        noc_wait_reads(NOC0_BASE, DSV41_SHARED_POLL_ID);
        FENCE(); // The lines landed behind the data cache.
        i += pf_lines_hold(stage, TT_DSV41_PF_INDEX_HALF_BYTES / 16u, layer) ? 1u : 0u;
    }
}

// A round's tail in: the holder's placed line read until it counts the round's gate (none: the gate off), then the
// chunks of the round's tail segments' groups, tile to tile. The cycles at the gate are added to `gate`.
static void pf_scan_tail_in(const volatile TtDsv41PfScanJob &job, const volatile TtDsv41PfScanRound &round,
                            uint32_t &gate) {
    const volatile TtDsv41ScanSegment &tail = round.segment[round.bases];
    const uint32_t local = noc_local_coord(NOC0_BASE), begin = wall_clock();
    for (bool open = round.gate == 0u; !open;) {
        noc_read(NOC0_BASE, local, job.holder, TT_DSV41_PFH_PLACED_ADDR, TT_DSV41_PFS_PLACED_ADDR, 16u,
                 DSV41_SHARED_POLL_ID);
        noc_wait_reads(NOC0_BASE, DSV41_SHARED_POLL_ID);
        FENCE(); // The line landed behind the data cache.
        open =
            PHYS_RD32(TT_DSV41_PFS_PLACED_ADDR) == job.nonce && PHYS_RD32(TT_DSV41_PFS_PLACED_ADDR + 4u) >= round.gate;
    }
    gate += wall_clock() - begin;
    for (uint32_t c = 0; c < 2u * tail.groups; ++c) {
        noc_read(NOC0_BASE, local, job.holder, job.holder_tail + c * TT_DSV41_INDEX_CHUNK_BYTES,
                 tail.keys_addr + c * TT_DSV41_INDEX_CHUNK_BYTES, TT_DSV41_INDEX_CHUNK_BYTES, DSV41_SHARED_POLL_ID);
    }
    noc_wait_reads(NOC0_BASE, DSV41_SHARED_POLL_ID);
    FENCE();
}

// A part of the kernel's job `k` over its `segments` segments from `segments_addr`, as a job of its own (as decode
// scans a user's new entries' group): with `counted` the packer counts its slots for the select's forwards, else
// their count is the caller's to set; a tail's groups are resident.
static TtDsv41ScanJob pf_scan_part_job;
static void pf_scan_part(const volatile TtDsv41ScanJob &k, uint32_t segments_addr, uint32_t segments, bool counted) {
    TtDsv41ScanJob &part = pf_scan_part_job;
    copy_words(&part, &k, sizeof(part));
    part.segments_addr = segments_addr;
    part.segments = segments;
    if (!counted) {
        part.staged_addr = 0u;
        part.ring_groups = 0u;
        part.spill_stages = 0u;
    }
    settle((uint32_t)&part + uint32_t(sizeof(part)) - 4u);
    Dsv41ScanFetch fetch = dsv41_scan_prefetch(part);
    dsv41_scan_run(part, fetch);
}

// The kernel's counts of a round's exact tau_s (dsv41_select_kths, its times' sixteenth word: reading, then on the
// SFPU), added to `stats`.
static void pf_scan_exact(const volatile TtDsv41ScanJob &k, uint32_t (&stats)[TT_DSV41_PFS_STATS]) {
    if (k.kth_addr == 0u || k.collects == 0u) {
        return;
    }
    const uint32_t counts = PHYS_RD32(k.times_addr + 60u);
    stats[TT_DSV41_PFS_STAT_EXACT_READ] += counts & 0xFFFFu;
    stats[TT_DSV41_PFS_STAT_EXACT_KTH] += counts >> 16;
}

// A round's scan on the kernel's job `k` (its segments, collects, sends and nonce set), its select started: the scan
// in two parts, the quads' segments of the key block, then, once the tail is in (pf_scan_tail_in), their tail
// segments, whose slots are counted for the select's forwards when all are packed; then its collects' tau_s on the
// SFPU. Its cycles scanning, at the gate and reading the tail are added to `stats`. Returns the scan's end.
static uint32_t pf_scan_scores(const volatile TtDsv41PfScanJob &job, const volatile TtDsv41ScanJob &k,
                               const volatile TtDsv41PfScanRound &round, uint32_t (&stats)[TT_DSV41_PFS_STATS]) {
    const uint32_t begin = wall_clock();
    trisc_start(1u, dsv41_math_start);
    if (k.staged_addr) {
        dsv41_select_start(k);
    }
    if (round.bases) {
        pf_scan_part(k, (uint32_t)&round.segment[0], round.bases, true);
    }
    const uint32_t based = wall_clock();
    uint32_t gate = 0, tail = based;
    if (round.tails) {
        pf_scan_tail_in(job, round, gate);
        tail = wall_clock();
        pf_scan_part(k, (uint32_t)&round.segment[round.bases], round.tails, false);
        store_settled(k.slots_addr, dsv41_scan_run_groups(k));
    }
    const uint32_t end = wall_clock();
    dsv41_select_kths(k);
    pf_scan_exact(k, stats);
    trisc_stop(1u);
    cfg(120u, uint32_t(DataFormat::BF16));
    hc_dots_end();
    stats[TT_DSV41_PFS_STAT_DOTS] += (based - begin) + (end - tail);
    stats[TT_DSV41_PFS_STAT_GATE] += gate;
    stats[TT_DSV41_PFS_STAT_TAIL] += tail - based - gate;
    return end;
}

// A scanner's round on the kernel's job `k`: decode's dsv41_scan_bench line for line, but for its scan
// (pf_scan_scores).
static void pf_scan_round(const volatile TtDsv41PfScanJob &job, const volatile TtDsv41ScanJob &k,
                          const volatile TtDsv41PfScanRound &round, uint32_t (&stats)[TT_DSV41_PFS_STATS]) {
    if (!dsv41_scan_job_ok(k)) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    const uint32_t end = pf_scan_scores(job, k, round, stats);
    if (k.staged_addr == 0u) {
        return;
    }
    PHYS_WR32(k.times_addr, end);
    trisc_launch(2u, dsv41_select_filter1_start);
    mailbox_push(MAILBOX_TRISC(2u), (uint32_t)&k);
    dsv41_select_filter(k, 0u);
    while (!mailbox_ready(MAILBOX_TRISC(2u))) {
    }
    (void)mailbox_pop(MAILBOX_TRISC(2u));
    trisc_halt(2u);
    dsv41_select_end();
}

// `bytes` from `src` to `dst` on the tile `coord`, then, once they are acknowledged, the `flag_bytes` at `flag_src` to
// `flag_dst` there: BRISC's, on NoC 0 (TRISC0 holds NoC 1), on a dynamic virtual channel as a lander's writes into the
// router tiles' column are (lander_column_write).
static void pf_scan_flagged_write(uint32_t coord, uint32_t dst, uint32_t src, uint32_t bytes, uint32_t flag_dst,
                                  uint32_t flag_src, uint32_t flag_bytes) {
    const uint32_t local = noc_local_coord(NOC0_BASE);
    for (uint32_t done = 0; done < bytes; done += NOC_PACKET_BYTES) {
        const uint32_t n = bytes - done < NOC_PACKET_BYTES ? bytes - done : NOC_PACKET_BYTES;
        noc_write(NOC0_BASE, local, coord, dst + done, src + done, n, DSV41_SHARED_WRITE_ID, true);
    }
    noc_wait_done(NOC0_BASE, DSV41_SHARED_WRITE_ID);
    noc_write(NOC0_BASE, local, coord, flag_dst, flag_src, flag_bytes, DSV41_SHARED_WRITE_ID, true);
    noc_wait_done(NOC0_BASE, DSV41_SHARED_WRITE_ID);
}

// A twin sender's place's tau lines of the round `layer`, once every block row's is in (its unscanned users' its
// own, as dsv41_scan_send_taus writes them), to its chip's router tile of its place and then that tile's flag, as a
// hub's lander lands the place's tau piece (lander_tau): the chip's other shard's sender reads them there.
static void pf_scan_twin_taus(const volatile TtDsv41MoeJob &sender, const volatile TtDsv41StepScan &d, uint32_t layer) {
    const uint32_t lines = dsv41_block_rows(sender.users), place = sender.places[sender.chip] % TT_DSV41_BLOCK_CHIPS,
                   at = d.send_addr + 16u * place * lines;
    dsv41_unscanned_lines(d, lines, [&](uint32_t r) { dsv41_select_stage_line(at + 16u * r, layer, 0u, 0u, 0u); });
    for (uint32_t r = 0; r < lines; ++r) {
        while (poll_word(at + 16u * r) != layer) {
        }
    }
    pf_scan_flagged_write(sender.router_coord[place], TT_DSV41_ROUTER_INDEX_TAU_ADDR, at, 16u * lines,
                          TT_DSV41_ROUTER_INDEX_TAU_FLAG_ADDR, at, 16u);
}

// A twin sender's place's swap lines of the round `layer`, once every block row's flag is in (its unscanned users'
// lines zero and flagged by itself, as dsv41_scan_send_swap leaves them), to its chip's router tile of its place and
// then their pieces' flags, as a hub's lander lands the place's histogram pieces (lander_hist).
static void pf_scan_twin_swap(const volatile TtDsv41MoeJob &sender, const volatile TtDsv41StepScan &d, uint32_t layer) {
    const uint32_t lines = dsv41_block_rows(sender.users), place = sender.places[sender.chip] % TT_DSV41_BLOCK_CHIPS;
    dsv41_unscanned_lines(d, lines, [&](uint32_t r) {
        for (uint32_t w = 0; w < TT_DSV41_SELECT_SWAP_BYTES; w += 4u) {
            PHYS_WR32(d.job.swap_addr + r * TT_DSV41_SELECT_SWAP_BYTES + w, 0u);
        }
        store_settled(d.job.swap_flags_addr + 16u * r, layer);
    });
    for (uint32_t r = 0; r < lines; ++r) {
        while (poll_word(d.job.swap_flags_addr + 16u * r) != layer) {
        }
    }
    pf_scan_flagged_write(sender.router_coord[place], TT_DSV41_ROUTER_INDEX_HIST_ADDR, d.job.swap_addr,
                          lines * TT_DSV41_SELECT_SWAP_BYTES, TT_DSV41_ROUTER_INDEX_HIST_FLAGS_ADDR,
                          d.job.swap_flags_addr, 16u * dsv41_swap_pieces(lines));
}

// A step scanner's round on its descriptor `d` (its kernel's job's segments, collects, sends and nonce, and its acks
// and unscanned users set): decode's dsv41_step_scan from its scan on, but for the scan itself (pf_scan_scores) and
// its inputs, which the round has by now. BRISC, TRISC2 and TRISC0 filter parts 0 to 2; a shard's sender gathers the
// block's tau lines and swaps its histograms by decode's senders, a twin's lines first to its own chip's router tile;
// once TRISC0 has emitted, the collects' runs homed on other chips go out as positions pieces, and the round ends
// with the select, its home collects' tops in their results. BRISC's clocks to the kernel's times as decode's step
// leaves them: the round's begin (word 8), its filter part and TRISC2's done (9), TRISC0's emit seen (4), the
// positions sent (5) and the select's end (2).
static void pf_scan_step_round(const volatile TtDsv41PfScanJob &job, const volatile TtDsv41StepScan &d,
                               const volatile TtDsv41PfScanRound &round, uint32_t (&stats)[TT_DSV41_PFS_STATS]) {
    const volatile TtDsv41MoeJob &sender = *(const volatile TtDsv41MoeJob *)TT_DSV41_PFS_SENDER_ADDR;
    const volatile TtDsv41ScanJob &k = d.job;
    if (!dsv41_scan_job_ok(k)) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    const uint32_t layer = k.nonce, place = sender.places[sender.chip] % TT_DSV41_BLOCK_CHIPS;
    PHYS_WR32(k.times_addr + 32u, wall_clock());
    PHYS_WR32(k.times_addr, pf_scan_scores(job, k, round, stats));
    trisc_launch(2u, dsv41_select_filter1_start);
    mailbox_push(MAILBOX_TRISC(2u), (uint32_t)&k);
    if (d.send_addr) {
        if (job.step & TT_DSV41_PFS_STEP_TWIN) {
            pf_scan_twin_taus(sender, d, layer);
        }
        dsv41_scan_send_taus(sender, d, place, layer);
    }
    dsv41_select_filter(k, 0u);
    while (!mailbox_ready(MAILBOX_TRISC(2u))) {
    }
    (void)mailbox_pop(MAILBOX_TRISC(2u));
    trisc_halt(2u);
    PHYS_WR32(k.times_addr + 36u, wall_clock());
    if (d.send_addr) {
        if (job.step & TT_DSV41_PFS_STEP_TWIN) {
            pf_scan_twin_swap(sender, d, layer);
        }
        dsv41_scan_send_swap(sender, d, place, layer);
    }
    dsv41_select_send_emitted(sender, k, layer, 0u);
    PHYS_WR32(k.times_addr + 20u, wall_clock());
    dsv41_select_end();
    PHYS_WR32(k.times_addr + 8u, wall_clock());
}

// The run's row whose result a scanner owns as its round's collect c (TT_DSV41_PFS_OWNS_ADDR), from the run's first
// scanned row on; job.rows where it owns none of the run's.
static uint32_t pf_scan_owned(const volatile TtDsv41PfScanJob &job, const volatile TtDsv41PfScanRound &round,
                              uint32_t c) {
    const uint32_t own = ((const volatile uint32_t *)TT_DSV41_PFS_OWNS_ADDR)[c];
    if (own == TT_DSV41_PFS_NOT_OWNED) {
        return job.rows;
    }
    const uint32_t position =
        (job.position / TT_DSV41_PF_JOB_ROWS + round.quad[own >> 8]) * TT_DSV41_PF_JOB_ROWS + (own & 0xFFu);
    return position < job.position + job.scanned || position >= job.position + job.rows ? job.rows
                                                                                        : position - job.position;
}

// The results a scanner owns of a round's collects, the row's positions to its selected tasks in its chip's DRAM, a
// unit's a write of whole lines; acknowledged.
static void pf_scan_out(const volatile TtDsv41PfScanJob &job, const volatile TtDsv41ScanJob &k,
                        const volatile TtDsv41PfScanRound &round) {
    const volatile TtDsv41ScanCollect *collects = (const volatile TtDsv41ScanCollect *)k.collects_addr;
    const uint32_t local = noc_local_coord(NOC0_BASE);
    for (uint32_t c = 0; c < round.collects; ++c) {
        const uint32_t row = pf_scan_owned(job, round, c);
        if (row == job.rows) {
            continue;
        }
        for (uint32_t u = 1u; u < TT_DSV41_ROW_UNITS; ++u) {
            noc_write_ordered(NOC0_BASE, local, k.coord[dsv41_pf_task_channel(row)],
                              dsv41_pf_task_dram(row, u) + __builtin_offsetof(TtDsv41PfTask, positions),
                              collects[c].selector_addr + dsv41_unit_first(u) * 4u,
                              dsv41_unit_keys(TT_DSV41_PF_ROW_KEYS, u) * 4u, DSV41_SHARED_WRITE_ID);
        }
    }
    noc_wait_done(NOC0_BASE, DSV41_SHARED_WRITE_ID);
}

// A result's TT_DSV41_SELECT_TOP positions at `top` put in ascending order in place, settled for the NoC: a radix
// sort, PF_TOP_SORT_BITS of a position a pass, between the result and a copy of one on the stack (an image's .bss is
// its member part's, which has no room for one; a heap sort in place was 92 us a row, most of an owner's round at a
// long context). The passes are odd, so the last leaves the copy, written back.
// A position is an entry of a stream, under TT_DSV41_ROPE_POSITIONS. Its frame is within a TRISC's 4 KiB stack
// (pf_tops_sort).
#define PF_TOP_SORT_BITS 7u
#define PF_TOP_SORT_PASSES 3u
static_assert(PF_TOP_SORT_PASSES % 2u == 1u && TT_DSV41_ROPE_POSITIONS <= 1u << PF_TOP_SORT_BITS * PF_TOP_SORT_PASSES &&
              TT_DSV41_SELECT_TOP <= UINT16_MAX);
static void pf_top_sort(uint32_t top) {
    constexpr uint32_t n = TT_DSV41_SELECT_TOP, digits = 1u << PF_TOP_SORT_BITS;
    volatile uint32_t copy[n];
    volatile uint32_t *const result = (volatile uint32_t *)top;
    volatile uint32_t *from = result, *to = copy;
    FENCE(); // TRISC0's result, behind the data cache.
    for (uint32_t shift = 0; shift < PF_TOP_SORT_BITS * PF_TOP_SORT_PASSES; shift += PF_TOP_SORT_BITS) {
        // A digit's count of positions, then the place of its next. Volatile: zeroed by its loop, not a memset call.
        volatile uint16_t at[digits];
        for (uint32_t d = 0; d < digits; ++d) {
            at[d] = 0u;
        }
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t d = from[i] >> shift & (digits - 1u);
            at[d] = uint16_t(at[d] + 1u);
        }
        for (uint32_t d = 0, first = 0; d < digits; ++d) {
            const uint32_t count = at[d];
            at[d] = uint16_t(first);
            first += count;
        }
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t value = from[i], d = value >> shift & (digits - 1u), place = at[d];
            to[place] = value;
            at[d] = uint16_t(place + 1u);
        }
        volatile uint32_t *const sorted = to;
        to = from;
        from = sorted;
    }
    for (uint32_t i = 0; i < n; ++i) {
        result[i] = copy[i];
    }
    settle(top + 4u * (n - 1u));
}

// A TRISC beside BRISC behind a round's select: one top put in order (pf_top_sort), then told.
extern "C" void pf_top_sort_main() {
    const uint32_t top = mailbox_pop(MAILBOX_BRISC);
    pf_top_sort(top);
    mailbox_push(MAILBOX_BRISC, top);
    for (;;) {
    }
}

TT_TRISC_ENTRY(pf_top_sort_start, pf_top_sort_main);

// A round's `count` tops put in order, three at a time: one on BRISC and one each on TRISC0 and TRISC2, which the
// round's select has left halted (dsv41_select_end, the filter's part).
static void pf_tops_sort(const uint32_t *tops, uint32_t count) {
    constexpr uint32_t cores = 3u;
    for (uint32_t done = 0; done < count; done += cores) {
        const uint32_t batch = count - done < cores ? count - done : cores;
        for (uint32_t h = 1; h < batch; ++h) {
            trisc_launch(2u * (h - 1u), pf_top_sort_start);
            mailbox_push(MAILBOX_TRISC(2u * (h - 1u)), tops[done + h]);
        }
        pf_top_sort(tops[done]);
        for (uint32_t h = 1; h < batch; ++h) {
            while (!mailbox_ready(MAILBOX_TRISC(2u * (h - 1u)))) {
            }
            (void)mailbox_pop(MAILBOX_TRISC(2u * (h - 1u)));
            trisc_halt(2u * (h - 1u));
        }
    }
}

// Where a scanner's results of a round go in a launch's scan (TtDsv41PfScanJob sets): the selections' range's slots
// of a step and selecting set (TtDsv41PfTopHeader selection), the step's first row, and the set's first flag line.
// Any other scan's go to the rows' tasks (selection 0).
struct PfTopsTo {
    uint32_t selection, first, lines;
};

// The results a scanner owns of a round's collects to the run's home chip (TtDsv41PfScanJob top_home) as top pieces
// (TtDsv41PfTopHeader: TT_DSV41_PF_TOP_ROWS rows each in the collects' order, pieces round.tops on, under the round's
// nonce) on the block's routes through its chip's pumps, as decode's members send their positions pieces
// (dsv41_select_send_positions), a piece's lane by its turn; the producer's lines and the pieces' stages are the
// scanner's own. Sent, not acknowledged: the home chip's lander flags a piece once the rows' tasks hold it. With
// `to`'s selection the tops are sorted first (pf_tops_sort, its cycles added to `sort`), a row the row of its step; a
// row of another step fails the job.
static void pf_scan_tops(const volatile TtDsv41PfScanJob &job, const volatile TtDsv41ScanJob &k,
                         const volatile TtDsv41PfScanRound &round, const PfTopsTo &to, uint32_t &sort) {
    const volatile TtDsv41MoeJob &sender = *(const volatile TtDsv41MoeJob *)TT_DSV41_PFS_SENDER_ADDR;
    const volatile TtDsv41ScanCollect *collects = (const volatile TtDsv41ScanCollect *)k.collects_addr;
    const uint32_t place = sender.places[sender.chip], own = place % TT_DSV41_BLOCK_CHIPS,
                   local = noc_local_coord(NOC0_BASE);
    TtDsv41Pumps pumps;
    copy_words(&pumps, &sender.pumps, sizeof(pumps));
    const auto stage = [](uint32_t i) { return TT_DSV41_PFS_TOP_STAGES_ADDR + i * TT_DSV41_PIECE_STAGE_BYTES; };
    uint32_t pieces = 0, src[TT_DSV41_PFS_TOP_PIECES][TT_DSV41_PF_TOP_ROWS], count[TT_EP32_PUMP_NEXT] = {};
    // The rows it owns of the round and their tops.
    uint32_t owned = 0, rows[TT_DSV41_SELECT_COLLECTS], tops[TT_DSV41_SELECT_COLLECTS];
    for (uint32_t c = 0; c < round.collects; ++c) {
        const uint32_t row = pf_scan_owned(job, round, c);
        if (row == job.rows) {
            continue;
        }
        if (to.selection != 0u && (row < to.first || row - to.first >= TT_DSV41_PF_Q_ROWS)) {
            ep32_fail(TT_EP32_ERROR_JOB);
            return;
        }
        rows[owned] = row;
        tops[owned] = collects[c].selector_addr;
        ++owned;
    }
    if (to.selection != 0u) {
        const uint32_t sorting = wall_clock();
        pf_tops_sort(tops, owned);
        sort += wall_clock() - sorting;
    }
    for (uint32_t i = 0; i < owned; ++i) {
        const uint32_t row = rows[i];
        volatile TtDsv41PfTopHeader *h = pieces ? (volatile TtDsv41PfTopHeader *)stage(pieces - 1u) : nullptr;
        if (!h || h->rows == TT_DSV41_PF_TOP_ROWS) {
            h = (volatile TtDsv41PfTopHeader *)stage(pieces);
            for (volatile uint32_t *word = (volatile uint32_t *)h; word != (volatile uint32_t *)(h + 1); ++word) {
                *word = 0u;
            }
            h->nonce = k.nonce;
            h->place = uint16_t(own);
            h->piece = to.lines + round.tops + pieces;
            h->selection = to.selection;
            ++count[dsv41_block_next(pumps, pieces % 2u, job.top_home)];
            ++pieces;
        }
        h->row[h->rows] = uint16_t(row - to.first);
        src[pieces - 1u][h->rows] = tops[i];
        h->rows = uint16_t(h->rows + 1u);
    }
    if (pieces == 0u) {
        return;
    }
    Dsv41Producer p =
        dsv41_producer(TT_DSV41_PFS_TOP_LINES_ADDR, NOC0_BASE, DSV41_SHARED_POLL_ID, DSV41_SHARED_POLL_ID);
    if (!dsv41_claim(pumps, p, count)) {
        return;
    }
    noc_reserve_ordered_unacked_writes(NOC0_BASE, DSV41_HIDDEN_BUF, local);
    for (uint32_t left = (1u << pieces) - 1u; left;) {
        for (uint32_t bits = left; bits; bits &= bits - 1u) {
            const uint32_t i = uint32_t(__builtin_ctz(bits)), q = dsv41_block_next(pumps, i % 2u, job.top_home);
            if (!dsv41_room(pumps, p, q)) {
                continue;
            }
            dsv41_stage_tail(pumps, p, q, stage(i), TT_DSV41_PIECE_PF_TOP, tt_pump_route(0u, 0u, TT_EP32_PUMP_BLOCK),
                             1u << sender.block_chips[place - own + job.top_home]);
            dsv41_put_runs(
                pumps, p, q, src[i], ((const volatile TtDsv41PfTopHeader *)stage(i))->rows,
                [](uint32_t) { return TT_DSV41_PF_TOP_BYTES; }, stage(i), TT_DSV41_PIECE_STAGE_BYTES, DSV41_HIDDEN_BUF,
                DSV41_SHARED_WRITE_ID);
            left &= ~(1u << i);
        }
    }
    noc_wait_accepted(NOC0_BASE, DSV41_HIDDEN_BUF);
    while (!noc_writes_sent(NOC0_BASE, DSV41_SHARED_WRITE_ID)) {
    }
}

// Whether a scanner whose tops go to another chip has a sender's descriptor that reaches it: a chip of the step at a
// place of the home's block that is not the home's (but a step scanner's shard's, which the chip that is two shards
// has under the home's: a top it sent the home's lander would refuse), and on each lane a pump of the chip's for the
// home.
static bool pf_scan_sender_ok(const volatile TtDsv41PfScanJob &job) {
    const volatile TtDsv41MoeJob &sender = *(const volatile TtDsv41MoeJob *)TT_DSV41_PFS_SENDER_ADDR;
    if (sender.chip >= TT_EP32_CHIPS || sender.pumps.count > TT_EP32_PUMP_NEXT ||
        (!job.step && sender.places[sender.chip] % TT_DSV41_BLOCK_CHIPS == job.top_home)) {
        return false;
    }
    TtDsv41Pumps pumps;
    copy_words(&pumps, &sender.pumps, sizeof(pumps));
    return dsv41_block_next(pumps, 0u, job.top_home) < pumps.count &&
           dsv41_block_next(pumps, 1u, job.top_home) < pumps.count;
}

// Whether a step scanner's round's collects are ones its round runs: each homed at a place of the block, a home
// collect (homed at the scanner's shard's place) with its top in its result, whole lines, and no units (its row's are
// on the run's home chip); only a sender's round has acks, its collectors' table there.
static bool pf_scan_step_round_ok(const volatile TtDsv41PfScanRound &round) {
    const volatile TtDsv41MoeJob &sender = *(const volatile TtDsv41MoeJob *)TT_DSV41_PFS_SENDER_ADDR;
    const volatile TtDsv41StepScan &d = *(const volatile TtDsv41StepScan *)TT_DSV41_PFS_STEP_ADDR;
    const volatile TtDsv41ScanCollect *collects = (const volatile TtDsv41ScanCollect *)round.collects_addr;
    const uint32_t place = sender.places[sender.chip] % TT_DSV41_BLOCK_CHIPS;
    if (round.acks != 0u && (d.send_addr == 0u || d.collectors_addr == 0u)) {
        return false;
    }
    for (uint32_t c = 0; c < round.collects; ++c) {
        const bool home = collects[c].home_addr != 0u;
        if (collects[c].home >= TT_DSV41_BLOCK_CHIPS || (collects[c].home == place) != home ||
            (home && (collects[c].selector_addr != collects[c].home_addr || collects[c].home_addr % 64u ||
                      collects[c].units[0] != 0u))) {
            return false;
        }
    }
    return true;
}

// Whether a round's own counts and tables hold: its quads' segments of the key block and of the tail (each all of
// its quads or none), a select's collects and sends where the kernel's job selects (a scanner may collect no row: a
// step's, and one of a shard cut in more key blocks than a round has rows), and the results it owns whole lines.
static bool pf_scan_round_ok(const volatile TtDsv41PfScanJob &job, const volatile TtDsv41ScanJob &k,
                             const volatile TtDsv41PfScanRound &round) {
    const volatile TtDsv41ScanCollect *collects = (const volatile TtDsv41ScanCollect *)round.collects_addr;
    const volatile uint32_t *owns = (const volatile uint32_t *)TT_DSV41_PFS_OWNS_ADDR;
    const bool selects = k.staged_addr != 0u && round.quads != 0u;
    if (round.quads > TT_DSV41_PFS_SEGMENTS || (round.bases != 0u && round.bases != round.quads) ||
        (round.tails != 0u && round.tails != round.quads) || (round.quads != 0u && round.bases + round.tails == 0u) ||
        (round.tails != 0u && (!selects || job.holder == 0u || job.holder_tail % 64u)) ||
        round.collects > TT_DSV41_SELECT_COLLECTS || (round.collects != 0u && !selects) ||
        (round.collects != 0u && (round.collects_addr == 0u || round.collects_addr % 16u)) ||
        (selects && (round.sends_addr == 0u || round.sends_addr % 16u)) ||
        round.tops + TT_DSV41_PFS_TOP_PIECES > TT_DSV41_PF_TOP_PIECES) {
        return false;
    }
    for (uint32_t c = 0; c < round.collects; ++c) {
        if (owns[c] != TT_DSV41_PFS_NOT_OWNED &&
            ((owns[c] >> 8) >= round.quads || (owns[c] & 0xFFu) >= TT_DSV41_PF_JOB_ROWS ||
             collects[c].selector_addr % 64u)) {
            return false;
        }
    }
    return !job.step || pf_scan_step_round_ok(round);
}

// Whether a step scanner's descriptor is one its rounds run: a selecting job through the collect whose tops go to
// another chip, a sender's lines and collectors aligned, a twin a sender, the block's shape one decode's senders run.
static bool pf_scan_step_ok(const volatile TtDsv41PfScanJob &job, const volatile TtDsv41StepScan &d) {
    const volatile TtDsv41MoeJob &sender = *(const volatile TtDsv41MoeJob *)TT_DSV41_PFS_SENDER_ADDR;
    return (job.step & ~(TT_DSV41_PFS_STEP | TT_DSV41_PFS_STEP_TWIN)) == 0u && (job.step & TT_DSV41_PFS_STEP) &&
           job.top_home < TT_DSV41_BLOCK_CHIPS && d.job.staged_addr != 0u &&
           d.job.through == TT_DSV41_SELECT_THROUGH_COLLECT && d.job.block_select == 0u && d.send_addr % 16u == 0u &&
           (d.send_addr != 0u || (job.step & TT_DSV41_PFS_STEP_TWIN) == 0u) && d.collectors_addr % 16u == 0u &&
           sender.user_rows == TT_DSV41_PF_JOB_ROWS &&
           dsv41_shape_runs(dsv41_step_shape(sender.users, sender.user_rows));
}

// A scanner's turn over its rounds (TtDsv41PfScanPasses): a step's round of a selecting set, the turns counted. A
// launch's scan takes a step's rounds once a set, a set after another; any other, its rounds once.
struct PfScanTurn {
    uint32_t step, set, round, turn;
};
static PfScanTurn pf_scan_turn_next(const PfScanTurn &t, const TtDsv41PfScanPasses &passes) {
    if (t.round + 1u < passes.rounds) {
        return {t.step, t.set, t.round + 1u, t.turn + 1u};
    }
    if (t.set + 1u < passes.sets) {
        return {t.step, t.set + 1u, 0u, t.turn + 1u};
    }
    return {t.step + 1u, 0u, 0u, t.turn + 1u};
}

static bool pf_scan_ok(const volatile TtDsv41PfScanJob &job, const volatile TtDsv41ScanJob &k) {
    const volatile TtDsv41PfScanRound *rounds = (const volatile TtDsv41PfScanRound *)TT_DSV41_PFS_ROUNDS_ADDR;
    TtDsv41PfScanJob own;
    copy_words(&own, &job, sizeof(own));
    if (!dsv41_pfs_sets_ok(own)) {
        return false;
    }
    if (job.rounds == 0u || job.rounds > TT_DSV41_PFS_LAUNCH_ROUNDS || job.key_reads > TT_DSV41_PFS_MAX_READS ||
        job.q_dram % 64u || (job.key_reads != 0u && k.ring_groups != 0u) || k.passes != 1u || job.rows == 0u ||
        job.rows > TT_DSV41_PF_MAX_ROWS || job.scanned >= job.rows ||
        (k.staged_addr != 0u && k.ready_addr != TT_DSV41_PFS_READY_ADDR) || job.top_home > TT_DSV41_BLOCK_CHIPS ||
        (job.top_home < TT_DSV41_BLOCK_CHIPS && !pf_scan_sender_ok(job)) ||
        (job.step && !pf_scan_step_ok(job, *(const volatile TtDsv41StepScan *)TT_DSV41_PFS_STEP_ADDR))) {
        return false;
    }
    for (uint32_t r = 0; r < job.rounds; ++r) {
        if (!pf_scan_round_ok(job, k, rounds[r])) {
            return false;
        }
    }
    return true;
}

// The run's scanner (TtDsv41PfScanJob): its key block in, then its rounds in turn, each decode's scan and select
// over the round's segments (pf_scan_round) once their q has landed, then the results it owns to the rows' tasks, its
// own chip's (pf_scan_out) or by top pieces the home chip's (pf_scan_tops). It ends at a round that fails.
static void dsv41_pf_scan_run(const volatile TtDsv41PfScanJob &job) {
    const volatile TtDsv41StepScan &d = *(const volatile TtDsv41StepScan *)TT_DSV41_PFS_STEP_ADDR;
    const volatile TtDsv41ScanJob &k = job.step ? d.job : *(const volatile TtDsv41ScanJob *)TT_DSV41_PFS_KERNEL_ADDR;
    const volatile TtDsv41PfScanRound *rounds = (const volatile TtDsv41PfScanRound *)TT_DSV41_PFS_ROUNDS_ADDR;
    FENCE(); // The host's kernel job, rounds and reads, behind the data cache.
    if (!pf_scan_ok(job, k)) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    if (job.step) {
        // Decode's senders go by the member job's shape (dsv41_unscanned_lines).
        const volatile TtDsv41MoeJob &sender = *(const volatile TtDsv41MoeJob *)TT_DSV41_PFS_SENDER_ADDR;
        dsv41_job_shape = dsv41_step_shape(sender.users, sender.user_rows);
    }
    // A launch's scanner holds the image's tail, the select's cuts with it. A run's cut is of entries, and the
    // scan's alone: no filter of it runs past this function.
    store_settled((uint32_t)&dsv41_tail_pull_best, job.sets ? (uint32_t)&dsv41_select_pull_best : 0u);
    store_settled((uint32_t)&dsv41_tail_room_cut, job.sets && !k.block_select ? (uint32_t)&dsv41_select_room_cut : 0u);
    pf_clear_ids();
    noc_clear_outstanding(NOC0_BASE, PFS_RING_ID);
    uint32_t stats[TT_DSV41_PFS_STATS];
    // Through a volatile pointer: zeroed by its loop, not a memset call.
    for (volatile uint32_t *stat = stats; stat != stats + TT_DSV41_PFS_STATS; ++stat) {
        *stat = 0u;
    }
    const uint32_t begin = wall_clock();
    pf_reads_in(TT_DSV41_PFS_READS_ADDR, job.key_reads);
    stats[TT_DSV41_PFS_STAT_KEYS] = wall_clock() - begin;
    const TtDsv41PfScanPasses passes = dsv41_pfs_passes(job.sets, job.rounds, job.step_rounds);
    for (PfScanTurn t{}; t.step * passes.rounds < job.rounds; t = pf_scan_turn_next(t, passes)) {
        const uint32_t r = t.step * passes.rounds + t.round;
        if (rounds[r].quads == 0u) {
            continue;
        }
        const uint32_t set = job.set_first + t.set;
        const PfTopsTo to = job.sets ? PfTopsTo{1u + t.step * TT_DSV41_PF_SELECTION_SETS + set, t.step * job.step_rows,
                                                dsv41_pf_top_lines(set, job.set_pieces)}
                                     : PfTopsTo{0u, 0u, 0u};
        const uint32_t at = wall_clock();
        if (job.sets) {
            pf_scan_q_gate(job, rounds[r], t.step,
                           tt_nonce_add(job.nonce, t.step * TT_DSV41_STEP_NONCES + job.set_layer[t.set]));
        }
        pf_scan_q_in(k, rounds[r], job.q_dram + t.set * job.set_q);
        store_settled((uint32_t)&k.segments_addr, (uint32_t)&rounds[r].segment[0]);
        store_settled((uint32_t)&k.segments, rounds[r].bases + rounds[r].tails);
        store_settled((uint32_t)&k.collects, rounds[r].collects);
        store_settled((uint32_t)&k.collects_addr, rounds[r].collects_addr);
        store_settled((uint32_t)&k.sends_addr, rounds[r].sends_addr);
        store_settled((uint32_t)&k.nonce, tt_nonce_add(job.nonce, job.set_first * job.step_rounds + t.turn));
        const uint32_t in = wall_clock();
        if (job.step) {
            PHYS_WR32((uint32_t)&d.unscanned[0], rounds[r].unscanned[0]);
            PHYS_WR32((uint32_t)&d.unscanned[1], rounds[r].unscanned[1]);
            store_settled((uint32_t)&d.acks, rounds[r].acks);
            pf_scan_step_round(job, d, rounds[r], stats);
        } else {
            pf_scan_round(job, k, rounds[r], stats);
        }
        // A failed round has no result: nothing of it or of a later round is written to a task.
        if (dsv41_job_failed()) {
            break;
        }
        const uint32_t done = wall_clock();
        if (job.top_home < TT_DSV41_BLOCK_CHIPS) {
            pf_scan_tops(job, k, rounds[r], to, stats[TT_DSV41_PFS_STAT_SORT]);
        } else {
            pf_scan_out(job, k, rounds[r]);
        }
        if (dsv41_job_failed()) {
            break;
        }
        stats[TT_DSV41_PFS_STAT_Q] += in - at;
        stats[TT_DSV41_PFS_STAT_SCAN] += done - in;
        stats[TT_DSV41_PFS_STAT_OUT] += wall_clock() - done;
    }
    store_settled((uint32_t)&dsv41_tail_room_cut, 0u);
    stats[TT_DSV41_PFS_STAT_ALL] = wall_clock() - begin;
    for (uint32_t i = 0; i < TT_DSV41_PFS_STATS; ++i) {
        PHYS_WR32(TT_DSV41_PFS_STATS_ADDR + 4u * i, stats[i]);
    }
}

// Where unit `unit`'s slice of row `row`'s top of a piece of header `h` goes in the home chip's DRAM: the row's
// task's positions, or with the piece's selection the row's slot of the selections' range.
static uint32_t pf_top_dram(const TtDsv41PfTopHeader &h, uint32_t row, uint32_t unit) {
    if (h.selection == 0u) {
        return dsv41_pf_task_dram(row, unit) + __builtin_offsetof(TtDsv41PfTask, positions);
    }
    return dsv41_pf_selection_dram(dsv41_pf_top_step(h.selection), dsv41_pf_top_set(h.selection), row) +
           dsv41_unit_first(unit) * 4u;
}

// A top piece at `slot` of a hub's land ring on the run's home chip (TtDsv41PfTopHeader; the lander's arm of
// dsv41_lander_main): each row's top, its selected units' slices from the ring's lines to the row's tasks in the
// chip's DRAM, or to its slot of the selections' range (pf_top_dram), on NoC 0 (from `local0`), and once every one is
// acknowledged the piece's flag to its line on the run's
// dealer on NoC 1 (from `local1`). A piece that names no place, row or piece of a run of the launch is refused whole.
static void pf_lander_top(const TtDsv41LanderJob &job, uint32_t local0, uint32_t local1, uint32_t slot) {
    TtDsv41PfTopHeader h;
    copy_words(&h, (const volatile TtDsv41PfTopHeader *)(slot + TT_DSV41_PIECE_HEADER_AT), sizeof(h));
    bool named = h.place < TT_DSV41_BLOCK_CHIPS && h.place != job.place && h.rows != 0u &&
                 h.rows <= TT_DSV41_PF_TOP_ROWS && h.piece < TT_DSV41_PF_TOP_PIECES &&
                 dsv41_pf_top_selection_ok(h.selection) && ((h.nonce ^ job.nonce) & ~TT_NONCE_COUNT_MASK) == 0u;
    for (uint32_t i = 0; named && i < h.rows; ++i) {
        named = h.row[i] < (h.selection ? TT_DSV41_PF_Q_ROWS : TT_DSV41_PF_MAX_ROWS);
    }
    if (!named) {
        ep32_fail(TT_EP32_ERROR_PIECE);
        return;
    }
    for (uint32_t i = 0; i < h.rows; ++i) {
        const uint32_t row = h.row[i], top = slot + i * TT_DSV41_PF_TOP_BYTES,
                       coord = tt_bh_dram_coord(dsv41_pf_task_channel(row), h.piece % TT_BH_DRAM_ENDPOINTS);
        for (uint32_t u = 1u; u < TT_DSV41_ROW_UNITS; ++u) {
            noc_write_ordered(NOC0_BASE, local0, coord, pf_top_dram(h, row, u), top + dsv41_unit_first(u) * 4u,
                              dsv41_unit_keys(TT_DSV41_PF_ROW_KEYS, u) * 4u, DSV41_LANDER_WRITE_ID);
        }
    }
    noc_wait_done(NOC0_BASE, DSV41_LANDER_WRITE_ID);
    dsv41_select_stage_line(DSV41_LANDER_FLAG_STAGE, h.nonce, h.piece, h.row[0] | uint32_t(h.row[1]) << 16,
                            h.rows | uint32_t(h.place) << 16);
    lander_column_write(local1, job.owner_coord[TT_DSV41_DEALER], dsv41_pf_deal_top(h.piece), DSV41_LANDER_FLAG_STAGE,
                        16u);
}

// Whether a line or table laid under `laid` is of the lander's launch `launch`: the launch's own nonce, or on the
// park's image that of a step of it, a make's first.
static bool pf_lander_launch(uint32_t laid, uint32_t launch) {
#if defined(TT_FW_PF_PARK)
    return dsv41_pf_step_index(launch, laid, TT_DSV41_PF_MAX_STEPS) != TT_DSV41_PF_MAX_STEPS;
#else
    return laid == launch;
#endif
}

// The run rows of step `step` whose q pieces a hub lands by its home line `line`: the step's rows that are rows
// (dsv41_pf_step_rows, the line's last_rows), and none of a step past the launch's (the hub's own loop line's steps)
// or by a line whose rows, last step's rows or slots are no launch's.
static uint32_t pf_lander_rows(const TtDsv41PfHomeLine &line, uint32_t step) {
    const uint32_t steps = pf_steps();
    if (step >= steps || line.rows > TT_DSV41_PF_Q_ROWS || !dsv41_pf_last_rows_ok(line.rows, line.last_rows) ||
        !dsv41_pf_slots_ok(line.slots)) {
        return 0u;
    }
    return dsv41_pf_step_rows(step, steps, line.rows, line.last_rows);
}

// Whether an entries piece `h` is one a hub of the run's home chip lands, by its home line `line` and its table `t`:
// of the launch, at a pass `pass` of step `step` (the step's run, its chains' pass) whose compressors run, for a
// source whose lay `lay` the table holds (pf_hub_source), a job of the run at `position` that holds a row of the step
// (pf_lander_rows) with the entries and state its rows that are rows and the pass's ratio `ratio` give it
// (dsv41_pf_job_are), inside the cache, the source's pages and its keys' range.
static bool pf_entries_ok(const TtDsv41LanderJob &job, const TtDsv41PfHomeLine &line,
                          const volatile TtDsv41PfHubEntries &t, const TtDsv41PfHubSource &lay,
                          const TtDsv41PfEntriesHeader &h, uint32_t step, uint32_t pass, uint32_t ratio,
                          uint32_t position) {
    constexpr uint32_t rows = TT_DSV41_PF_JOB_ROWS;
    const uint32_t lo = t.index_layers[0], hi = t.index_layers[1], candidate = t.candidate_layer,
                   are = dsv41_pf_job_are(h.row, pf_lander_rows(line, step));
    if (!pf_lander_launch(line.nonce, job.nonce) || t.nonce != line.nonce ||
        ((h.nonce ^ line.nonce) & ~TT_NONCE_COUNT_MASK) != 0u || pass >= line.runs || step >= pf_steps() ||
        line.rows > TT_DSV41_PF_Q_ROWS) {
        return false;
    }
    if (!dsv41_layer_compresses(lo, hi, candidate, pass) || lay.page == 0u || t.ring_channel >= TT_BH_DRAM_CHANNELS ||
        lay.ring_dram % 64u || lay.keys_dram % 16u || lay.cache_first % TT_DSV41_PF_CHUNK_ENTRIES ||
        (position - t.position) / rows >= TT_DSV41_PF_KEYS_JOBS) {
        return false;
    }
    if (h.place >= TT_DSV41_BLOCK_CHIPS || h.row % rows || are == 0u || position % 2u || h.entry != position / ratio ||
        h.entries != are / ratio || h.state != (ratio == 2u ? 1u : 0u) ||
        (h.state && h.position != position + dsv41_pf_job_state_row(are))) {
        return false;
    }
    if (h.entries == 0u) {
        return true;
    }
    const uint32_t last = h.entry + h.entries - 1u;
    return t.uncached <= 1u && (t.uncached || uint64_t(lay.cache_first) + last < TT_DSV41_PF_CACHE_ENTRIES) &&
           last / TT_DSV41_KV_PAGE_ENTRIES < TT_DSV41_PF_SOURCE_PAGES;
}

// The lay of the schedule's source `source` in the hubs' table `t`: a lay of no page for a source the table holds
// none of.
static TtDsv41PfHubSource pf_hub_source(const volatile TtDsv41PfHubEntries &t, uint32_t source) {
    TtDsv41PfHubSource lay{0u, 0u, 0u, 0u};
    if (source < TT_DSV41_PF_SOURCE_LAYS && source < t.sources) {
        copy_words(&lay, &t.source[source], sizeof(lay));
    }
    return lay;
}

// An entries piece `h` at `slot` of a hub's land ring on a launch's scanning chip (its table `t`, TtDsv41PfHubEntries
// scan), taken at `taken`: the job's keys to the chip's holder's keys' table at the job's place among the launch's,
// and once they are acknowledged the job's flag, the launch's nonce, to its line there, both on NoC 1 (from
// `local1`). A piece that is no whole-step job's of the chip's source's layer is refused; a ratio-2 job's carries its
// state before its entries, and the job a prompt ends in may complete none.
static void pf_lander_keys(const TtDsv41LanderJob &job, const volatile TtDsv41PfHubEntries &t,
                           const TtDsv41PfEntriesHeader &h, uint32_t taken, uint32_t local0, uint32_t local1,
                           uint32_t slot) {
    constexpr uint32_t rows = TT_DSV41_PF_JOB_ROWS;
    const uint32_t lo = t.index_layers[0], hi = t.index_layers[1], candidate = t.candidate_layer;
    const uint32_t count = (h.nonce - t.nonce) & TT_NONCE_COUNT_MASK, step = count / TT_DSV41_STEP_NONCES,
                   pass = count % TT_DSV41_STEP_NONCES - t.first, row = step * t.step_rows + h.row,
                   ratio = dsv41_layer_ratio(lo, hi, candidate, pass), state = ratio == 2u ? 1u : 0u;
    if (!pf_lander_launch(t.nonce, job.nonce) || ((h.nonce ^ t.nonce) & ~TT_NONCE_COUNT_MASK) != 0u ||
        pass + 1u != t.scan || !dsv41_layer_compresses(lo, hi, candidate, pass) || h.row % rows ||
        h.row >= t.step_rows || t.step_rows % rows || row / rows >= TT_DSV41_PF_DEAL_JOBS || h.state != state ||
        h.entry != (t.position + row) / ratio || h.entries > rows / ratio || (h.entries == 0u && ratio == 1u)) {
        ep32_fail(TT_EP32_ERROR_PIECE);
        return;
    }
    const uint32_t holder = job.owner_coord[TT_DSV41_PF_SCAN_HOLDER];
    lander_column_write(local1, holder, dsv41_pf_keys(row / rows),
                        slot + state * TT_DSV41_COMPRESS_STATE_BYTES + rows / ratio * TT_DSV41_COMPRESS_ENTRY_BYTES,
                        TT_DSV41_PF_KEYS_BYTES);
    dsv41_select_stage_line(DSV41_LANDER_FLAG_STAGE, t.nonce, taken, local0, h.place | uint32_t(h.user) << 16);
    lander_column_write(local1, holder, dsv41_pf_deal_job(row / rows), DSV41_LANDER_FLAG_STAGE, 16u);
}

// An index q piece's quads' parts at `slot` (place `place`'s pairs of dim chunk `c`, `users` quads from `quad` of
// selecting set `set`): each quad's exponents and datums to their lines of the quad's slot.
static void pf_index_q_land(uint32_t local0, uint32_t slot, uint32_t set, uint32_t quad, uint32_t users, uint32_t place,
                            uint32_t c) {
    constexpr uint32_t rows = TT_DSV41_PF_JOB_ROWS, pairs = dsv41_index_chip_pairs(rows);
    for (uint32_t u = 0; u < users; ++u) {
        const uint32_t piece = slot + u * dsv41_index_piece_bytes(rows), at = dsv41_pf_scan_q_dram(set, quad + u),
                       dram = tt_bh_dram_coord((quad + u) % TT_BH_DRAM_CHANNELS, place % TT_BH_DRAM_ENDPOINTS);
        noc_write_ordered(NOC0_BASE, local0, dram, at + dsv41_scan_q_exp_at(place * pairs, c), piece, pairs,
                          DSV41_LANDER_WRITE_ID);
        noc_write_ordered(NOC0_BASE, local0, dram, at + dsv41_scan_q_datums_at(place * pairs, c), piece + pairs,
                          pairs * (TT_MVMUL_TILE_DIM / 2u), DSV41_LANDER_WRITE_ID);
    }
}

// A weights piece's quads' parts at `slot` (place `place`'s heads, FP32 [row][head], `users` quads from `quad` of
// selecting set `set`): each row's heads turned BF16 in the land slot, in the half of the row's 16 B that is theirs
// of their line of the quad's weights (dsv41_index_w_at), the other half zero; then each line to the quad's slot.
static void pf_index_w_land(uint32_t local0, uint32_t slot, uint32_t set, uint32_t quad, uint32_t users,
                            uint32_t place) {
    constexpr uint32_t rows = TT_DSV41_PF_JOB_ROWS, heads = TT_DSV41_INDEX_CHIP_HEADS,
                       weights = dsv41_index_q_spans(rows) * TT_DSV41_SCAN_SPAN_BYTES;
    for (uint32_t i = 0; i < users * rows; ++i) {
        volatile uint32_t *f = (volatile uint32_t *)(slot + i * 16u);
        const uint32_t side = dsv41_index_w_at(rows, place * heads, i % rows) % 8u / 4u,
                       low = dsv41_bf16_rne(f[0]) | uint32_t(dsv41_bf16_rne(f[1])) << 16,
                       high = dsv41_bf16_rne(f[2]) | uint32_t(dsv41_bf16_rne(f[3])) << 16;
        f[2u - 2u * side] = 0u;
        f[3u - 2u * side] = 0u;
        f[2u * side] = low;
        f[2u * side + 1u] = high;
    }
    settle(slot + users * rows * 16u - 4u);
    for (uint32_t i = 0; i < users * rows; ++i) {
        const uint32_t u = i / rows, line = dsv41_index_w_at(rows, place * heads, i % rows) / 8u * 16u;
        noc_write_ordered(
            NOC0_BASE, local0, tt_bh_dram_coord((quad + u) % TT_BH_DRAM_CHANNELS, place % TT_BH_DRAM_ENDPOINTS),
            dsv41_pf_scan_q_dram(set, quad + u) + weights + line, slot + i * 16u, 16u, DSV41_LANDER_WRITE_ID);
    }
}

// An index piece of `kind` at `slot` of a hub's land ring on a launch's scanning chip (TtDsv41PfIndexHeader; the
// lander's arm of dsv41_lander_main, in the place of decode's lander_index): its quads' parts to their slots of its
// layer's selecting set's q in the chip's DRAM on NoC 0 (from `local0`; pf_index_q_land, pf_index_w_land), and once
// they are acknowledged the piece's flag, its layer, to its line on the chip's holder's tile on NoC 1 (from `local1`).
// A piece on a hub whose table is no scanning chip's, one that is none of an index layer of the chip's source (its
// set counted from the source's layer, the table's `scan`), or one whose rows are no half's of a step of the launch
// inside a set's quads, is refused. Out of
// line: the lander's loop inlines its other arms as it did without this one.
[[gnu::noinline]] static void pf_lander_index(const TtDsv41LanderJob &job, uint32_t kind, uint32_t local0,
                                              uint32_t local1, uint32_t slot) {
    constexpr uint32_t rows = TT_DSV41_PF_JOB_ROWS, half = TT_DSV41_SHARED_TILE_ROWS;
    const volatile TtDsv41PfHubEntries &t = *(const volatile TtDsv41PfHubEntries *)TT_DSV41_PF_HUB_ENTRIES_ADDR;
    const uint32_t taken = wall_clock();
    TtDsv41PfIndexHeader h;
    copy_words(&h, (const volatile TtDsv41PfIndexHeader *)(slot + TT_DSV41_PIECE_HEADER_AT), sizeof(h));
    const uint32_t lo = t.index_layers[0], hi = t.index_layers[1], candidate = t.candidate_layer;
    const uint32_t count = (h.nonce - t.nonce) & TT_NONCE_COUNT_MASK, step = count / TT_DSV41_STEP_NONCES,
                   pass = count % TT_DSV41_STEP_NONCES - t.first, own = t.scan - 1u,
                   set = dsv41_pf_selection_set(lo, hi, own, pass), row = step * t.step_rows + h.row;
    if (t.scan == 0u || !pf_lander_launch(t.nonce, job.nonce) || ((h.nonce ^ t.nonce) & ~TT_NONCE_COUNT_MASK) != 0u ||
        count % TT_DSV41_STEP_NONCES < t.first || !dsv41_index_layer(lo, hi, pass) ||
        dsv41_layer_source(lo, hi, candidate, pass) != dsv41_layer_source(lo, hi, candidate, own) ||
        set >= TT_DSV41_PF_SELECTION_SETS || h.place >= TT_DSV41_BLOCK_CHIPS || h.row % half || h.rows == 0u ||
        h.rows > half || h.row + h.rows > t.step_rows || row + h.rows > TT_DSV41_PF_Q_ROWS) {
        ep32_fail(TT_EP32_ERROR_PIECE);
        return;
    }
    const uint32_t users = (h.rows + rows - 1u) / rows,
                   piece = kind == TT_DSV41_PIECE_INDEX_Q ? h.piece % TT_DSV41_INDEX_Q_JOBS : TT_DSV41_INDEX_Q_JOBS;
    if (kind == TT_DSV41_PIECE_INDEX_Q) {
        pf_index_q_land(local0, slot, set, row / rows, users, h.place, piece);
    } else {
        pf_index_w_land(local0, slot, set, row / rows, users, h.place);
    }
    noc_wait_done(NOC0_BASE, DSV41_LANDER_WRITE_ID);
    dsv41_select_stage_line(DSV41_LANDER_FLAG_STAGE, h.nonce, taken, local0, h.place | piece << 16);
    lander_column_write(local1, job.owner_coord[TT_DSV41_PF_SCAN_HOLDER],
                        dsv41_pf_index_flag(h.row / half, h.place, piece), DSV41_LANDER_FLAG_STAGE, 16u);
}

// An entries piece at `slot` of a hub's land ring on the run's home chip (TtDsv41PfEntriesHeader; the lander's arm of
// dsv41_lander_main, by the hub's TtDsv41PfHomeLine and TtDsv41PfHubEntries): each entry to its place of the cache's
// lay on its cache tile and to its chunk of the stream's main KV, the state to its slot of the stream's ring and the
// job's keys to its source's keys' range, on NoC 0 (from `local0`), each by the lay of the pass's source
// (TtDsv41PfHubSource); the job's keys to the run's dealer's table on NoC 1 (from `local1`); and once every one is
// acknowledged the job's flag to its line on the dealer. A piece that is none of the launch's is refused whole.
// Of the payload's entries the header's are the stream's, the first (a part step's last job's are fewer), and the
// keys follow the payload's.
// The state is written only of a job that no later job of the run shares its slot with (dsv41_pf_state_lands): a
// run's pieces land through several hubs in any order, and with one writer a slot a step the ring after a step is
// the stream's.
static void pf_lander_entries(const TtDsv41LanderJob &job, uint32_t local0, uint32_t local1, uint32_t slot) {
    constexpr uint32_t exps = TT_DSV41_ATTN_CHUNKS, datums = TT_DSV41_PF_ENTRY_DATUM_BYTES,
                       chunk_exps = TT_DSV41_KV_CHUNK_ENTRIES * exps, id = DSV41_LANDER_WRITE_ID;
    const uint32_t taken = wall_clock();
    TtDsv41PfHomeLine line;
    copy_words(&line, (const volatile TtDsv41PfHomeLine *)TT_DSV41_PF_LINE_ADDR, sizeof(line));
    const volatile TtDsv41PfHubEntries &t = *(const volatile TtDsv41PfHubEntries *)TT_DSV41_PF_HUB_ENTRIES_ADDR;
    TtDsv41PfEntriesHeader h;
    copy_words(&h, (const volatile TtDsv41PfEntriesHeader *)(slot + TT_DSV41_PIECE_HEADER_AT), sizeof(h));
    if (t.scan != 0u) {
        pf_lander_keys(job, t, h, taken, local0, local1, slot);
        return;
    }
    const uint32_t lo = t.index_layers[0], hi = t.index_layers[1], candidate = t.candidate_layer;
    const uint32_t count = (h.nonce - line.nonce) & TT_NONCE_COUNT_MASK, step = count / TT_DSV41_STEP_NONCES,
                   pass = count % TT_DSV41_STEP_NONCES - line.first, ratio = dsv41_layer_ratio(lo, hi, candidate, pass),
                   position = t.position + step * line.rows + h.row;
    const TtDsv41PfHubSource lay = pf_hub_source(t, dsv41_layer_source(lo, hi, candidate, pass));
    if (!pf_entries_ok(job, line, t, lay, h, step, pass, ratio, position)) {
        ep32_fail(TT_EP32_ERROR_PIECE);
        return;
    }
    const uint32_t endpoint = h.place % TT_BH_DRAM_ENDPOINTS, dealer = job.owner_coord[TT_DSV41_DEALER],
                   entries = slot + h.state * TT_DSV41_COMPRESS_STATE_BYTES,
                   keys = entries + TT_DSV41_PF_JOB_ROWS / ratio * TT_DSV41_COMPRESS_ENTRY_BYTES,
                   ring = tt_bh_dram_coord(t.ring_channel, endpoint);
    for (uint32_t k = 0; k < h.entries; ++k) {
        const uint32_t e = h.entry + k, entry = entries + k * TT_DSV41_COMPRESS_ENTRY_BYTES,
                       at = e % TT_DSV41_KV_CHUNK_ENTRIES;
        const TtDsv41DramChunk chunk = dsv41_kv_chunk(dsv41_pf_entry_page(lay.page, e), e);
        const uint32_t kv = tt_bh_dram_coord(chunk.channel, endpoint);
        if (t.uncached == 0u) {
            const uint32_t place = dsv41_pf_cache_place(lay.cache_first, e), tile = t.tiles[dsv41_pf_cache_tile(place)];
            const TtDsv41PfCached cached = dsv41_pf_cached(place);
            noc_write_ordered(NOC0_BASE, local0, tile, cached.exps, entry, exps, id);
            noc_write_ordered(NOC0_BASE, local0, tile, cached.datums, entry + exps, datums, id);
        }
        noc_write_ordered(NOC0_BASE, local0, kv, chunk.addr + at * exps, entry, exps, id);
        noc_write_ordered(NOC0_BASE, local0, kv, chunk.addr + chunk_exps + at * datums, entry + exps, datums, id);
    }
    if (h.state && dsv41_pf_state_lands(h.row, pf_lander_rows(line, step))) {
        noc_write_ordered(NOC0_BASE, local0, ring,
                          lay.ring_dram + dsv41_state_slot(h.position) * TT_DSV41_COMPRESS_STATE_BYTES, slot,
                          TT_DSV41_COMPRESS_STATE_BYTES, id);
    }
    // The keys leave the land ring at their DRAM place's offset within 16 B.
    noc_write_ordered(NOC0_BASE, local0, ring,
                      lay.keys_dram + (position - t.position) / TT_DSV41_PF_JOB_ROWS * TT_DSV41_PF_KEYS_BYTES, keys,
                      TT_DSV41_PF_KEYS_BYTES, id);
    lander_column_write(local1, dealer, dsv41_pf_keys(h.row / TT_DSV41_PF_JOB_ROWS), keys, TT_DSV41_PF_KEYS_BYTES);
    noc_wait_done(NOC0_BASE, id);
    dsv41_select_stage_line(DSV41_LANDER_FLAG_STAGE, h.nonce, taken, local0, h.place | uint32_t(h.user) << 16);
    lander_column_write(local1, dealer, dsv41_pf_deal_job(h.row / TT_DSV41_PF_JOB_ROWS), DSV41_LANDER_FLAG_STAGE, 16u);
}

// The lander's NoC 0 write transaction of its q pieces of parity `k`.
static uint32_t pf_lander_id(uint32_t k) {
    return k ? DSV41_LANDER_WRITE2_ID : DSV41_LANDER_WRITE_ID;
}

// Waits until the lander's last flag has left its flag stage.
static void pf_lander_stage_free() {
    noc_wait_accepted(NOC1_BASE, DSV41_LANDER_BUF);
    while (!noc_writes_sent(NOC1_BASE, DSV41_LANDER_COLUMN_ID)) {
    }
}

// A q piece's flag (TtDsv41PfQFlag: its layer, when the lander took it and the hub) to its line on the run's dealer
// on NoC 1 (from `local1`), from the lander's flag stage, which the flag before it has left (the lander's loop waits
// for that after each piece, pf_lander_stage_free otherwise); no flag for line 0. Flags are a line each and wait for
// no write on NoC 1, so they go as the lander's column writes that are no flag.
static void pf_lander_flag(const TtDsv41LanderJob &job, uint32_t local0, uint32_t local1, const PfLanderFlag &flag) {
    if (flag.line == 0u) {
        return;
    }
    dsv41_select_stage_line(DSV41_LANDER_FLAG_STAGE, flag.layer, flag.taken, local0, 0u);
    noc_write_ctrl_on(NOC1_BASE, DSV41_LANDER_BUF, NOC_CMD_WR | NOC_CMD_RESP_MARKED, local1,
                      job.owner_coord[TT_DSV41_DEALER], flag.line, DSV41_LANDER_FLAG_STAGE, 16u,
                      DSV41_LANDER_COLUMN_ID);
}

// The flag held under write transaction `k`, taken from `flags` to be sent, once that transaction's writes are
// acknowledged: its piece's and, since the next piece under it waits for this, no later one's. With `wait` it waits
// for them; else, and with none held, no flag (line 0). The lander's NoC 0 write buffer has taken its last request
// (its loop waits for that after each piece), so the count read is after it (tt-isa-documentation's NoC/Counters.md).
static PfLanderFlag pf_lander_due(PfLanderFlags &flags, uint32_t k, bool wait) {
    const PfLanderFlag due = flags.held[k];
    if (due.line == 0u) {
        return due;
    }
    while (!noc_idle(NOC0_BASE, pf_lander_id(k))) {
        if (!wait) {
            return {0u, 0u, 0u};
        }
    }
    flags.held[k].line = 0u;
    return due;
}

static void pf_lander_flags(const TtDsv41LanderJob &job, uint32_t local0, uint32_t local1, PfLanderFlags &flags,
                            bool wait) {
    for (uint32_t k = 0; k < 2u; ++k) {
        const PfLanderFlag due = pf_lander_due(flags, k, wait);
        if (due.line == 0u) {
            continue;
        }
        pf_lander_flag(job, local0, local1, due);
        pf_lander_stage_free();
    }
}

// A q piece at `slot` of a hub's land ring on a run's home chip (the lander's arm of dsv41_lander_main; the hub's
// TtDsv41PfHomeLine): its exponents, datums and kv slot to its place in its row's slot in the chip's DRAM on NoC 0
// (from `local0`), under the write transaction of the piece's parity, and its flag held in `flags` until they are
// acknowledged. The lander takes its next piece once the writes have left the ring; a held flag goes when the lander
// next uses its transaction, finds its ring empty or ends (pf_lander_flags). With the home line's `flag_first` (a
// bench's control) the flag goes at the take and the writes that many cycles after it. False on a hub with no home
// line of the launch; a piece that names no place, row or layer of the launch's runs is refused, a row past the
// prompt's end with them: its run row is held to its step's rows (pf_lander_rows), taken once a step, the home line
// being the launch's through the lander's job: the lander reads it until a piece finds it the launch's, and keeps
// it (PfLanderFlags). A piece's run is its layer's step (the hub's own loop line's steps, a step
// TT_DSV41_STEP_NONCES of the nonce) and in it its layer's place after the home line's first run's (the line's `runs`
// a step's), and its row its run slot's (dsv41_pf_slot_row), which its slot and flag lines are laid by.
static bool pf_lander_q(const TtDsv41LanderJob &job, uint32_t local0, uint32_t local1, uint32_t slot,
                        PfLanderFlags &flags) {
    constexpr uint32_t exps = TT_DSV41_Q_PIECE_EXPS;
    const uint32_t taken = wall_clock();
    TtDsv41PfHomeLine &line = flags.line;
#if defined(TT_FW_PF_PARK)
    // A standing launch's home line is a make's: read a piece, its step's rows with it.
    flags.lined = false;
    flags.step = 0u;
#endif
    if (!flags.lined) {
        copy_words(&line, (const volatile TtDsv41PfHomeLine *)TT_DSV41_PF_LINE_ADDR, sizeof(line));
        flags.lined = pf_lander_launch(line.nonce, job.nonce);
    }
    if (!flags.lined) {
        return false;
    }
    const volatile TtDsv41QHeader &h = *(const volatile TtDsv41QHeader *)(slot + TT_DSV41_PIECE_HEADER_AT);
    const uint32_t p = h.place, layer = h.nonce, in_run = h.reserved[0],
                   count = (layer - line.nonce) & TT_NONCE_COUNT_MASK, step = count / TT_DSV41_STEP_NONCES,
                   of_step = count % TT_DSV41_STEP_NONCES - line.first,
                   run = dsv41_pf_launch_row(line.runs, step, of_step);
    if (flags.step != step + 1u) {
        flags.rows = pf_lander_rows(line, step);
        flags.step = step + 1u;
    }
    if (p >= TT_DSV41_BLOCK_CHIPS || in_run >= flags.rows || of_step >= line.runs || line.q_dram % 64u) {
        ep32_fail(TT_EP32_ERROR_PIECE);
        return true;
    }
    const uint32_t row = dsv41_pf_launch_row(line.rows, dsv41_pf_run_slot(line.slots, run), in_run);
    const uint32_t k = flags.pieces++ % 2u, id = pf_lander_id(k);
    const PfLanderFlag flag{dsv41_pf_deal_q_flag(row, p), layer, taken};
    pf_lander_flag(job, local0, local1, pf_lander_due(flags, k, true));
    if (line.flag_first) {
        pf_lander_stage_free();
        pf_lander_flag(job, local0, local1, flag);
        while (wall_clock() - taken < line.flag_first) {
        }
    }
    const uint32_t coord = tt_bh_dram_coord(dsv41_pf_task_channel(row), p % TT_BH_DRAM_ENDPOINTS),
                   at = dsv41_pf_q_slot_dram(line.q_dram, row);
    // The first write leaves the buffer as noc_reserve_ordered_writes would, to the piece's endpoint.
    noc_write_ordered(NOC0_BASE, local0, coord, at + dsv41_pf_q_slot_exps(p), slot, exps, id);
    noc_write_reserved(NOC0_BASE, NOC_WRITE_BUF, at + dsv41_pf_q_slot_datums(p), slot + exps, exps * TT_MVMUL_TILE_DIM,
                       id);
    noc_write_reserved(NOC0_BASE, NOC_WRITE_BUF, at + dsv41_pf_q_slot_kv(p), slot + TT_DSV41_Q_PIECE_BYTES,
                       TT_DSV41_KV_SLOT_BYTES, id);
    flags.held[k] = line.flag_first ? PfLanderFlag{0u, 0u, 0u} : flag;
    return true;
}

// The expert stage by expert (dsv41_prefill_map.h): the prefill image's dispatch,
// landing and dealing on a chain's chip, entered by image where decode's are called (dsv41_fw.cpp). A caster parks
// every row at the park rows its dealer grants it; the dealer makes a layer's deal once its routes are all in and
// releases a team's lines as their units' rows fill the park; a team's members run decode's turn loop on its lines,
// each line taken here.

// The one cohort a launch runs.
constexpr uint32_t pf_cohort = 0u;

// The stage's set of the layer `nonce` (dsv41_pf_set) in the step of nonce `step`. In a group a set is a half's: the
// group's cohorts are two halves, whose passes of a layer lie side by side in the step's passes (a group of two's
// halves are its cohorts), so a pass's half and its layer's parity are two bits of its count from the step's nonce;
// a launch's nonce is odd, so not of the nonce itself. The sets in turn, each taken again by its half's layer after
// the next. Where a deal takes a pair (pf_deal_shift) a set is a pair's, its two passes': a group of two's layer's,
// a group of four's half's layer's, which pf_group_take requires of a group past two.
static uint32_t pf_set_of(uint32_t step, uint32_t nonce) {
    static_assert(TT_DSV41_PF_SETS == 2u * TT_DSV41_PF_SET_LAYERS && TT_DSV41_PF_SETS == 4u);
    const uint32_t pass = (nonce - step) & TT_NONCE_COUNT_MASK;
    return pf_group_shift ? dsv41_pf_group_set(pf_deal_shift, pass) : dsv41_pf_set(pf_cohort, nonce);
}

// A team's unit's rows from its expert's park of the layer `nonce`, and what is left to do once their tails are in.
#if !defined(TT_FW_UNIT_ROWS)
static void pf_read_parked(const volatile TtDsv41MoeJob &job, uint32_t nonce, uint32_t expert, uint32_t first,
                           uint32_t rows) {
    dsv41_read_parked<dsv41_park_coord, dsv41_pf_park_row_dram>(pf_set_of(job.nonce, nonce), expert, first, rows);
}
static void pf_rows_in(const volatile TtDsv41MoeJob &, ByteRing &, uint32_t) {}
#else
// The 64-row unit's: the member's share of each row (TT_DSV41_U64_SLOT_*), three reads of a row from its one
// endpoint: the 64 B of the row's exponents that hold the share's (two members'), the share's datums, the tail. A
// slot's phase is its park row's, so each lands at its source's offset mod 64. The three are packets of their own,
// which land in no order (a tail before its row's datums, measured), so a unit's slots are whole once none of its
// reads is outstanding (pf_rows_in), fewer than the count's 256 (noc_idle). The share is a team of ten's:
// TT_DSV41_MOE_SHARE_CHUNKS chunks from that many times the member.
static void pf_read_parked(const volatile TtDsv41MoeJob &job, uint32_t nonce, uint32_t expert, uint32_t first,
                           uint32_t rows) {
    constexpr uint32_t exps = TT_DSV41_U64_SLOT_EXPONENTS, datums = TT_DSV41_MOE_SHARE_CHUNKS * TT_MVMUL_TILE_DIM;
    static_assert(exps == TT_DSV41_MOE_SHARE_CHUNKS && TT_DSV41_ROW_BYTES - TT_DSV41_DIM == 10u * exps &&
                  3u * TT_DSV41_MOE_SLOTS < 256u);
    const uint32_t member = job.member;
    if (job.share_chunks != TT_DSV41_MOE_SHARE_CHUNKS || job.share_first != member * TT_DSV41_MOE_SHARE_CHUNKS) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    const uint32_t local = noc_local_coord(NOC0_BASE), set = pf_set_of(job.nonce, nonce);
    for (uint32_t t = 0; t < rows; ++t) {
        const uint32_t slot = dsv41_slot_addr(t), coord = dsv41_park_coord(expert, first + t),
                       row = dsv41_pf_park_row_dram(set, expert, first + t);
        store_settled(slot + TT_DSV41_MOE_SLOT_TAIL, 0u);
        dsv41_pull_as(local, coord, row + (member & ~1u) * exps, slot, 2u * exps, DSV41_PARK_READ_ID);
        dsv41_pull_as(local, coord, row + TT_DSV41_ROW_BYTES - TT_DSV41_DIM + member * datums, slot + 2u * exps, datums,
                      DSV41_PARK_READ_ID);
        dsv41_pull_as(local, coord, row + TT_DSV41_ROW_BYTES, slot + TT_DSV41_MOE_SLOT_TAIL,
                      uint32_t(sizeof(TtDsv41SlotTail)), DSV41_PARK_READ_ID);
    }
}
// Waits for the unit's reads, reading strips meanwhile. An even member's exponents landed in its slots' first
// halves: to the second, before the share's datums.
static void pf_rows_in(const volatile TtDsv41MoeJob &job, ByteRing &r, uint32_t rows) {
    while (!noc_idle(NOC0_BASE, DSV41_PARK_READ_ID)) {
        byte_ring_pump(r);
    }
    if (job.member & 1u) {
        return;
    }
    for (uint32_t t = 0; t < rows; ++t) {
        copy_words((void *)(dsv41_slot_addr(t) + TT_DSV41_U64_SLOT_EXPONENTS), (const void *)dsv41_slot_addr(t),
                   TT_DSV41_U64_SLOT_EXPONENTS);
    }
}
#endif

static volatile TtDsv41PfTakenHead &pf_taken_head() {
    return *(volatile TtDsv41PfTakenHead *)TT_DSV41_PF_TAKEN_ADDR;
}

// Whether the team's line of its sequence's place `place` is in.
static bool pf_line_in(const volatile TtDsv41MoeJob &job, uint32_t place) {
    FENCE();
    return !tt_nonce_before(PHYS_RD32(dsv41_line_addr(job.lines_addr, place, job.team)),
                            tt_nonce_add(job.nonce, place));
}

// Waits until the first `rows` slots' tails hold the layer `nonce`, reading strips meanwhile. By equality: a park row
// its deal never wrote holds another layer's nonce, a later one's too once a set is taken again. Where a deal takes a
// pair a row is of the unit's pass or of the one after (pf_unit_row).
static void pf_wait_tails(ByteRing &r, uint32_t slots, uint32_t rows, uint32_t nonce) {
    for (uint32_t t = 0; t < rows;) {
        FENCE();
        while (t < rows && pf_unit_row(PHYS_RD32(dsv41_slot_tail(slots, t)), nonce)) {
            ++t;
        }
        byte_ring_pump(r);
    }
}

// The member's base a line's held expert `named` names: decode's table's (dsv41_named_base) for the experts it
// holds, past them the member's held bases' (TtDsv41PfHeldBases); one the member has no base for fails
// TT_EP32_ERROR_JOB and reads as the base read ahead.
static TtDsv41Base pf_named_base(const ByteRing &r, uint32_t named) {
    if (named < TT_DSV41_MOE_BASES) {
        return dsv41_named_base(r, named);
    }
    const volatile TtDsv41PfHeldBases &held = *(const volatile TtDsv41PfHeldBases *)TT_DSV41_PF_HELD_BASES_ADDR;
    const uint32_t at = named - TT_DSV41_MOE_BASES;
    if (at >= held.count || held.count > TT_DSV41_PF_HELD_BASES) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return r.ahead;
    }
    const volatile TtDsv41Base &base = held.base[at];
    return {base.lane, {base.endpoint[0], base.endpoint[1]}, 0u, base.addr, base.stride};
}

// The ring's unit after `unit`, the prefill image's entry in dsv41_moe's turn loop where decode's is
// dsv41_plan_next: the unit a line's NEXT names from that held expert's base (pf_named_base), and decode's plan of a
// line that names none.
static void pf_plan_next(const volatile TtDsv41MoeJob &job, ByteRing &r, uint32_t pass, uint32_t unit,
                         const TtDsv41DealLine &line) {
    if (line.flags & TT_DSV41_LINE_NEXT) {
        byte_ring_plan(r, unit + 1u, pass, pf_named_base(r, line.next));
        return;
    }
    dsv41_plan_next(job, r, pass, unit, line);
}

// Whether a group's member may take its first line of pass `pass` (the order rule, dsv41_fw.cpp): the chip's summers'
// count at its owners (TT_DSV41_OWNER_ATTN_CREDIT_ADDR, an owner a member in turn) shows the block's rows through the
// attention of the pass before, the launch's steps before counted as a window job counts them. Polled into `stage`,
// 16 B the member has free, under the park's read transaction, which no unit has out between two layers. Always in a
// launch of one cohort, whose lines follow that attention by their rows.
static bool pf_lines_credited(const volatile TtDsv41MoeJob &job, uint32_t pass, uint32_t stage, bool &polling) {
    if (pf_group_shift == 0u) {
        return true;
    }
    // Under W + N: the chip's q_b jobs of the window before the pass are done, every front slot's, as a wo_a part
    // waits for them (dsv41_q_b_done) and into the same stage, under the park's read transaction. The member's
    // window is then free of the casts, and the home chip holds the pass before's rows while the units run.
    if (pf_under) {
        const PfFront front(true);
        const uint32_t p = job.places[job.chip] % TT_DSV41_BLOCK_CHIPS, slots = dsv41_job_shape.slots;
        return dsv41_words_ready(
            1u, slots, [&](uint32_t) { return uint32_t(job.router_coord[p]); }, TT_DSV41_ROUTER_Q_B_DONE_ADDR,
            TT_DSV41_MOE_PART_STAGE_ADDR, DSV41_PARK_READ_ID,
            TT_DSV41_Q_B_ROLE_JOBS * dsv41_window_slot_waves(job, pass, slots - 1u), polling);
    }
    const uint32_t due = dsv41_job_shape.block_rows * (dsv41_windows_before(job) + pass);
    return dsv41_words_poll(
        1u, 1u, [&](uint32_t) { return uint32_t(job.owner_coord[job.member % TT_DSV41_CHIP_OWNERS]); },
        TT_DSV41_OWNER_ATTN_CREDIT_ADDR, stage, DSV41_PARK_READ_ID, polling,
        [&](uint32_t count) { return count >= due; });
}

// Whether the member reads no strip. Under W + N a team outside the unit teams (dsv41_pf_under_teams) takes no
// unit, a repacker's among them (its window holds its group's o through the units), so a unit its members read ahead
// would be dropped at the team's END line, every pass.
static bool pf_no_strips(const volatile TtDsv41MoeJob &job) {
    return pf_under && !(dsv41_pf_under_teams >> job.team & 1u);
}

// The ring's reads in flight under the prefill image, the job's: none on a member that reads no strip, whose ring's
// runs then stay as they lie. Such a member's unit without a row must drop its strips (TT_DSV41_STREAM_DROP), which
// would never land: a launch that runs them fails TT_EP32_ERROR_JOB.
static bool pf_ring_flight(const volatile TtDsv41MoeJob &job, ByteRing &r) {
    if (!pf_no_strips(job)) {
        return true;
    }
    if (!(job.stream & TT_DSV41_STREAM_DROP)) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return false;
    }
    r.flight = 0u;
    r.boost = 0u;
    return true;
}

// The rows of the team's next line of layer `pass` once landed, and the line in `line`: the prefill image's entry in
// dsv41_moe's turn loop where decode's is dsv41_wait_rows, its arguments that one's. A line is a whole unit of a held
// expert, its rows in the park (dsv41_pf_deal_line), or the one line of a team with no unit in the layer
// (dsv41_pf_end_line), which runs as the loop's unit without a row. The layer's first line is waited for running
// `idle`, gives the layer's pace, and starts the ring over when its expert is not the one read ahead; a later line is
// the unit the line before named, its ring planned from that. A unit's rows are read into the slots once the unit
// before is sent (the NCRISC reads the slots' tails until then), every unit past the launch's first. Each line taken
// goes into the member's record (TtDsv41PfTaken). A line that is neither, or of another layer, or of a deal of other
// rows a unit than the image's, fails TT_EP32_ERROR_EXPERT_PAIRS; a launch whose chain line states other rows a unit
// than the image's fails TT_EP32_ERROR_JOB.
template<typename Idle>
static uint32_t pf_wait_rows(const volatile TtDsv41MoeJob &job, ByteRing &r, uint32_t pass, uint32_t nonce,
                             uint32_t unit, bool first, uint32_t &seq, TtDsv41DealLine &line, Idle idle) {
    constexpr uint32_t slots = TT_DSV41_MOE_SLOTS;
    volatile TtDsv41PfTakenHead &head = pf_taken_head();
    volatile TtDsv41PfTaken &entry = *(volatile TtDsv41PfTaken *)dsv41_pf_taken(head.count);
    const TtDsv41DealLine before = line;
    // A group's line lies ready a pass ahead: the member runs the pass before's work until the summers hold its
    // window jobs' words, the count polled into the record's entry the line will take.
    bool credit_polling = false;
    if (first) {
        pf_back_hold(pf_under);
    }
    while (first && !pf_lines_credited(job, pass, (uint32_t)&entry, credit_polling)) {
        // The poll's response first: the member's casts count their broadcasts on this transaction (broadcast_id) and
        // clear it, and a response after a cast's clear would leave its count off for good.
        noc_wait_outstanding_id(DSV41_PARK_READ_ID);
        idle();
    }
    const uint32_t queued = pf_line_in(job, seq) ? TT_DSV41_PF_TAKEN_QUEUED : 0u;
    line = first ? dsv41_take_line(job, r, seq, idle) : dsv41_take_line(job, r, seq, [] {});
    const uint32_t taken = wall_clock(), rows = line.rows, parked = line.unit, expert = line.expert;
    const bool none = rows == 0u, follows = (before.flags & TT_DSV41_LINE_NEXT) && before.next == expert;
    // The turn's waits count from its line.
    r.strip_wait[0] = 0u;
    r.strip_wait[1] = 0u;
    r.flag_wait[0] = 0u;
    r.flag_wait[1] = 0u;
    entry.unit = line.unit;
    entry.expert = line.expert;
    entry.rows = line.rows;
    entry.layer = line.layer;
    entry.flags = line.flags;
    entry.next = line.next;
    entry.marks = uint8_t(queued | (none ? 0u : TT_DSV41_PF_TAKEN_READING));
    entry.taken = taken;
    entry.restart = 0u;
    entry.read = 0u;
    store_settled((uint32_t)&head.count, head.count + 1u);
    // Under W + N a repacker's window holds its group's o through its team's units: it takes none, and neither
    // does another member of a team outside the unit teams, which reads no strip.
    if (!none && pf_no_strips(job)) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return slots;
    }
    const bool named = none ? first && parked == 0u && (line.flags & TT_DSV41_LINE_LAST)
                            : (first || follows) && dsv41_unit_parks(parked, rows, slots, 0u, TT_DSV41_PF_PARK_ROWS);
    if (!named || line.layer != uint8_t(pass) || line.reserved[0] != slots) {
        ep32_fail(TT_EP32_ERROR_EXPERT_PAIRS);
        return slots;
    }
    const volatile TtDsv41PfChainLine &chain = *(const volatile TtDsv41PfChainLine *)TT_DSV41_PF_LINE_ADDR;
    if (!pf_launch_runs(chain.nonce, job.nonce, job.step_ends) || chain.unit_rows != slots) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return slots;
    }
    if (first) {
        dsv41_timeline(pass)[0] = taken;
        byte_ring_busy(r, line.busy, line.units);
    }
    if (none) {
        return 0u;
    }
    if (job.rows_addr != TT_DSV41_MOE_ROWS_ADDR) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return slots;
    }
    const uint32_t restart = wall_clock();
    if (first) {
        byte_ring_rebase(r, unit, pf_named_base(r, expert));
    }
    const bool restarted = r.dealt_unit == unit;
    entry.restart = dsv41_pf_taken_ticks(restarted ? wall_clock() - restart : 0u);
    if (unit) {
        byte_ring_wait_flags(r, TT_DSV41_MOE_UNIT_SENT_ADDR, 1u, tt_nonce_add(job.nonce, unit - 1u));
    }
    const uint32_t read = wall_clock();
    pf_read_parked(job, nonce, expert, (parked - 1u) * slots, rows);
    pf_wait_tails(r, job.rows_addr, rows, nonce);
    pf_rows_in(job, r, rows);
    entry.read = dsv41_pf_taken_ticks(wall_clock() - read);
    entry.marks = uint8_t(queued | (restarted ? TT_DSV41_PF_TAKEN_RESTART : 0u));
    return rows;
}

// The entries piece of a chain's scanner's compress job `c` of layer `layer`, run for chip user `user` with `keys` new
// entries, `are` of its rows rows from run row `row`, to chip `to` on the grid's routes, as a repacker sends a row's
// q piece (dsv41_q_repack), the piece's parts in order as runs of one slot.
static void pf_entries_to(const volatile TtDsv41MoeJob &job, const volatile TtDsv41CompressJob &c, uint32_t to,
                          uint32_t user, uint32_t keys, uint32_t layer, uint32_t row, uint32_t are) {
    TtDsv41Pumps pumps;
    copy_words(&pumps, &job.pumps, sizeof(pumps));
    const uint32_t q = pumps.next[user % 2u][to];
    if (q == TT_EP32_PUMP_LAND || q >= pumps.count) {
        ep32_fail(TT_EP32_ERROR_PIECE);
        return;
    }
    Dsv41Producer p =
        dsv41_producer(TT_DSV41_MOE_PUMP_LINES_ADDR, NOC0_BASE, DSV41_SHARED_POLL_ID, DSV41_SHARED_POLL_ID);
    uint32_t count[TT_EP32_PUMP_NEXT];
    // Through a volatile pointer: zeroed by its loop, not a memset call.
    for (volatile uint32_t *pump = count; pump != count + TT_EP32_PUMP_NEXT; ++pump) {
        *pump = 0u;
    }
    count[q] = 1u;
    if (!dsv41_claim(pumps, p, count)) {
        return;
    }
    noc_reserve_ordered_unacked_writes(NOC0_BASE, DSV41_HIDDEN_BUF, noc_local_coord(NOC0_BASE));
    while (!dsv41_room(pumps, p, q)) {
    }
    const uint32_t state = c.ratio == 2u ? 1u : 0u, state_row = dsv41_pf_job_state_row(are);
    const uint32_t stage = TT_DSV41_MOE_PIECE_TAILS_ADDR;
    volatile TtDsv41PfEntriesHeader &h = *(volatile TtDsv41PfEntriesHeader *)stage;
    h.nonce = layer;
    h.place = uint16_t(job.places[job.chip] % TT_DSV41_BLOCK_CHIPS);
    h.user = uint16_t(user);
    h.row = row;
    h.entry = dsv41_compress_entry0(c);
    h.entries = uint16_t(are / c.ratio);
    h.state = uint16_t(state);
    h.position = state ? c.position + state_row : 0u;
    h.reserved[0] = 0u;
    h.reserved[1] = 0u;
    dsv41_stage_tail(pumps, p, q, stage, TT_DSV41_PIECE_PF_ENTRIES, tt_pump_route(0u, 0u, TT_EP32_PUMP_GRID), 1u << to);
    // The state of the last even row that is a row, staged where the kernel left it for its ring's write.
    const uint32_t src[3] = {c.states_addr + state_row / 2u * TT_DSV41_COMPRESS_STATE_BYTES, c.entries_addr,
                             c.index_addr};
    const uint32_t bytes[3] = {TT_DSV41_COMPRESS_STATE_BYTES, keys * TT_DSV41_COMPRESS_ENTRY_BYTES,
                               dsv41_compress_keys_bytes(c.rows)};
    const uint32_t first = 1u - state;
    dsv41_put_runs(
        pumps, p, q, src + first, 3u - first, [&](uint32_t i) { return bytes[first + i]; }, stage,
        TT_DSV41_PIECE_STAGE_BYTES, DSV41_HIDDEN_BUF, DSV41_SHARED_WRITE_ID);
    noc_wait_accepted(NOC0_BASE, DSV41_HIDDEN_BUF);
    noc_wait_accepted(NOC0_BASE, NOC_WRITE_BUF);
    noc_wait_done(NOC0_BASE, DSV41_SHARED_WRITE_ID);
    // The piece is unacknowledged: its stage and its parts are the job's next layer's once they have left L1.
    while (!noc_writes_sent(NOC0_BASE, DSV41_SHARED_WRITE_ID)) {
    }
}

// The chip that scans the stream of the source of the member's window of layer nonce `layer`, by its chain line's
// `scan` word (dsv41_pf_line_scan; TT_EP32_CHIPS: none). A window's layer is its job's nonce and its pass plus one
// (dsv41_moe).
#if defined(TT_FW_PF_INDEX)
static uint32_t pf_scan_chip(const volatile TtDsv41MoeJob &job, uint32_t scan, uint32_t layer) {
    const uint32_t pass = ((layer - job.nonce) & TT_NONCE_COUNT_MASK) - 1u;
    return dsv41_pf_line_scan(scan, dsv41_layer_source(job.index_layers[0], job.index_layers[1], job.candidate_layer,
                                                       dsv41_pass_layer(pass)));
}
#endif

// A chain's scanner's compress job `c` of layer `layer`, run for chip user `user` with `keys` new entries: its entries
// piece (TtDsv41PfEntriesHeader) to the run's home chip by the member's chain line (pf_entries_to), and then to the
// chip that scans its source's stream too (the line's `scan`, for its keys; under the 64-row image a ratio-1 job's
// alone). It fails a job whose block names a
// page table or an index chunk (the chain holds none of its stream's), and one from an odd position: its first
// pair's state would be another job's. A part step's job sends no piece where none of its
// rows is a row, and where the prompt ends in it the entries and the state of its rows that are rows
// (TtDsv41PfEntriesHeader).
static void pf_entries_out(const volatile TtDsv41MoeJob &job, const volatile TtDsv41CompressJob &c, uint32_t user,
                           uint32_t keys, uint32_t layer) {
    TtDsv41PfChainLine line;
    copy_words(&line, (const volatile TtDsv41PfChainLine *)TT_DSV41_PF_LINE_ADDR, sizeof(line));
#if defined(TT_FW_PF_INDEX)
    const uint32_t scan = pf_scan_chip(job, line.scan, layer);
#else
    const uint32_t &scan = line.scan;
#endif
    if (!pf_launch_runs(line.nonce, job.nonce, job.step_ends) || line.home >= TT_EP32_CHIPS || line.home == job.chip ||
        scan > TT_EP32_CHIPS || scan == job.chip || scan == line.home || c.table_addr != 0u || c.index_mask != 0u ||
        c.position % 2u != 0u || keys != c.rows / c.ratio || c.rows != TT_DSV41_PF_JOB_ROWS) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    const uint32_t own = job.places[job.chip] % TT_DSV41_BLOCK_CHIPS,
                   row = line.first_row + dsv41_chip_block_row(dsv41_job_shape, own, user * c.rows),
                   are = pf_chain_rows(job.nonce, job.step_ends, row - line.first_row, c.rows);
    if (are == 0u) {
        return;
    }
    pf_entries_to(job, c, line.home, user, keys, layer, row, are);
#if defined(TT_FW_PF_INDEX)
    const bool scanned = scan < TT_EP32_CHIPS;
#else
    const bool scanned = c.ratio == 1u && scan < TT_EP32_CHIPS;
#endif
    if (scanned && !dsv41_job_failed()) {
        pf_entries_to(job, c, scan, user, keys, layer, row, are);
    }
}

// A chain's index piece of `kind` of layer `layer` (its half's piece `piece`, `bytes` at `out`: an index q job's
// users' or the half's weights') to the chip that scans the layer's source's stream, by the member's chain line's
// `scan` (pf_scan_chip), once, on the grid's routes: its header (TtDsv41PfIndexHeader) names its half's first run row
// and how many of the half's rows are rows. A half with none sends no piece.
#if defined(TT_FW_PF_INDEX)
static void pf_index_out(const volatile TtDsv41MoeJob &job, uint32_t kind, uint32_t piece, uint32_t out, uint32_t bytes,
                         uint32_t layer) {
    static_assert(TT_EP32_PUMP_NEXT <= TT_DSV41_MOE_PIECES);
    TtDsv41PfChainLine line;
    copy_words(&line, (const volatile TtDsv41PfChainLine *)TT_DSV41_PF_LINE_ADDR, sizeof(line));
    TtDsv41Pumps pumps;
    copy_words(&pumps, &job.pumps, sizeof(pumps));
    const uint32_t scan = pf_scan_chip(job, line.scan, layer), lane = piece % 2u,
                   q = scan < TT_EP32_CHIPS ? pumps.next[lane][scan] : TT_EP32_PUMP_LAND;
    if (!pf_launch_runs(line.nonce, job.nonce, job.step_ends) || q == TT_EP32_PUMP_LAND || q >= pumps.count) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    const uint32_t h = kind == TT_DSV41_PIECE_INDEX_Q ? piece / TT_DSV41_INDEX_Q_JOBS : piece,
                   first = dsv41_wave_first(dsv41_job_shape, dsv41_slot_wave(h)),
                   are = pf_chain_rows(job.nonce, job.step_ends, first, dsv41_wave_block_rows(dsv41_job_shape));
    if (are == 0u) {
        return;
    }
    Dsv41Producer p =
        dsv41_producer(TT_DSV41_MOE_PUMP_LINES_ADDR, NOC0_BASE, DSV41_SHARED_POLL_ID, DSV41_SHARED_POLL_ID);
    const uint32_t header[8] = {
        layer, job.places[job.chip] % TT_DSV41_BLOCK_CHIPS, line.first_row + first, piece, are, 0u, 0u, 0u};
    noc_reserve_ordered_unacked_writes(NOC0_BASE, DSV41_HIDDEN_BUF, noc_local_coord(NOC0_BASE));
    dsv41_put_to(pumps, p, lane, 1u << scan, kind, header, TT_DSV41_MOE_PIECE_TAILS_ADDR, out, bytes, DSV41_HIDDEN_BUF,
                 DSV41_SHARED_WRITE_ID);
    noc_wait_accepted(NOC0_BASE, DSV41_HIDDEN_BUF);
    // The piece is unacknowledged: its stage and its bytes are the member's next job's once they have left L1.
    while (!noc_writes_sent(NOC0_BASE, DSV41_SHARED_WRITE_ID)) {
    }
}
#endif

// The member's record's last line, the turn's: its place, the wall clock it was taken at and its stamps' line.
static uint32_t pf_turn() {
    return pf_taken_head().count - 1u;
}
static uint32_t pf_turn_taken(uint32_t turn) {
    return ((const volatile TtDsv41PfTaken *)dsv41_pf_taken(turn))->taken;
}
static volatile TtDsv41PfUnitStamp &pf_turn_stamp(uint32_t turn) {
    return *(volatile TtDsv41PfUnitStamp *)dsv41_pf_stamp(turn);
}

// The turn's stamp of its team's token flags in, the prefill image's entry in dsv41_moe's turn loop past that wait.
static void pf_stamp_tokens() {
    const uint32_t turn = pf_turn();
    pf_turn_stamp(turn).tokens = dsv41_pf_taken_ticks(wall_clock() - pf_turn_taken(turn));
}

// The turn's stamps at its end, the prefill image's entry in dsv41_moe's turn loop past the turn's downs: the waits
// the ring counted since the turn's line (pf_wait_rows) and the turn's clocks from that line taken, the hidden
// layer's two decode's own (the profile's words of the pass).
static void pf_stamp_turn(const ByteRing &r, uint32_t pass) {
    const uint32_t turn = pf_turn(), taken = pf_turn_taken(turn), done = wall_clock();
    const volatile uint32_t *hidden =
        (const volatile uint32_t *)TT_EP32_PROFILE_ADDR + 2u * (pass % TT_DSV41_MOE_PROFILE_PASSES);
    volatile TtDsv41PfUnitStamp &stamp = pf_turn_stamp(turn);
    stamp.sent = dsv41_pf_taken_ticks(r.flag_wait[1]);
    stamp.flags = dsv41_pf_taken_ticks(r.flag_wait[0]);
    stamp.gate_up = dsv41_pf_taken_ticks(r.strip_wait[0]);
    stamp.down = dsv41_pf_taken_ticks(r.strip_wait[1]);
    stamp.shared = dsv41_pf_taken_ticks(hidden[0] - taken);
    stamp.hidden = dsv41_pf_taken_ticks(hidden[1] - taken);
    stamp.done = dsv41_pf_taken_ticks(done - taken);
}

// `bytes` from `src` to `dst` on the tile itself, in address order and the last word settled: a line between a
// caster and a dealer of one tile, whole to its reader as a NoC write lands one.
static void pf_own_write(uint32_t dst, uint32_t src, uint32_t bytes) {
    for (uint32_t i = 0; i + 4u < bytes; i += 4u) {
        PHYS_WR32(dst + i, PHYS_RD32(src + i));
    }
    store_settled(dst + bytes - 4u, PHYS_RD32(src + bytes - 4u));
}

static volatile TtDsv41PfAsk &pf_ask_stage() {
    return *(volatile TtDsv41PfAsk *)TT_DSV41_PF_ASK_STAGE_ADDR;
}
static volatile TtDsv41PfCastStats &pf_cast_stats() {
    return *(volatile TtDsv41PfCastStats *)TT_DSV41_PF_CAST_STATS_ADDR;
}

static const volatile TtDsv41PfCasterLine &pf_caster_line() {
    return *(const volatile TtDsv41PfCasterLine *)TT_DSV41_PF_CASTER_ADDR;
}

// Whether the tile holds a caster's line of the launch its job of ends `step_ends` runs a step of under `nonce` (a
// lander's job is the launch's own); one with none fails TT_EP32_ERROR_JOB.
static bool pf_caster_runs(uint32_t nonce, uint32_t step_ends) {
    if (pf_launch_runs(pf_caster_line().nonce, nonce, step_ends) && pf_caster_line().id < TT_DSV41_PF_CASTERS) {
        return true;
    }
    ep32_fail(TT_EP32_ERROR_JOB);
    return false;
}

// Whether the caster's request it is about to make is the one its line's control bends.
static bool pf_bent(const volatile TtDsv41PfCasterLine &line, uint32_t control) {
    return line.control == control && pf_cast_stats().requests == line.at;
}

// A control's caster that leaves a line unwritten: it stays here, its state said.
static void pf_withhold() {
    store_settled((uint32_t)&pf_cast_stats().state, TT_DSV41_PF_CAST_WITHHELD);
    for (;;) {
    }
}

// No row wanted in the caster's request stage.
static void pf_want_none() {
    for (uint32_t h = 0; h < TT_DSV41_PF_HELD; ++h) {
        pf_ask_stage().request.rows[h] = 0u;
    }
}

// One more row of held expert `held` wanted.
static void pf_want(uint32_t held) {
    volatile uint8_t &rows = pf_ask_stage().request.rows[held];
    rows = uint8_t(rows + 1u);
}

// The caster's request of the rows its stage wants, of the deal of the layer `deal`, from the tile `coord`: written
// to its line on the dealer by `write` (a destination there, a source here, bytes) once `acked` has seen every write
// of the caster to the dealer acknowledged, its done line before among them. Returns its sequence.
template<typename Write, typename Acked>
static uint32_t pf_request(uint32_t deal, uint32_t coord, Write write, Acked acked) {
    const volatile TtDsv41PfCasterLine &line = pf_caster_line();
    volatile TtDsv41PfAsk &stage = pf_ask_stage();
    volatile TtDsv41PfCastStats &stats = pf_cast_stats();
    const uint32_t seq = tt_nonce_add(line.nonce, stats.requests + 1u);
    stage.request.cohort = uint8_t(pf_cohort);
    stage.request.nonce = pf_bent(line, TT_DSV41_PF_CAST_DEAL) ? tt_nonce_add(deal, line.ahead) : deal;
    stage.request.coord = coord;
    store_settled((uint32_t)&stage.request.seq, seq);
    if (pf_bent(line, TT_DSV41_PF_CAST_NO_REQUEST)) {
        pf_withhold();
    }
    acked();
    stats.asked = wall_clock();
    store_settled((uint32_t)&stats.state, TT_DSV41_PF_CAST_ASKED);
    write(dsv41_pf_ask(line.id), (uint32_t)&stage, uint32_t(sizeof(TtDsv41PfRequest)));
    return seq;
}

// The caster's grant of its request `seq` once in (its sequence in its grant line), the request's stamps kept: its
// cycles from its write, and those of them spent here.
static void pf_granted(uint32_t seq) {
    volatile TtDsv41PfCastStats &stats = pf_cast_stats();
    const uint32_t begin = wall_clock();
    while (poll_word(TT_DSV41_PF_GRANT_ADDR + offsetof(TtDsv41PfGrant, seq)) != seq) {
    }
    const uint32_t now = wall_clock();
    volatile uint32_t *sample =
        (volatile uint32_t *)(TT_DSV41_PF_CAST_SAMPLES_ADDR + stats.requests % TT_DSV41_PF_CAST_SAMPLES * 8u);
    sample[0] = now - stats.asked;
    sample[1] = now - begin;
    stats.waited = stats.waited + (now - begin);
    store_settled((uint32_t)&stats.state, TT_DSV41_PF_CAST_PARKING);
}

// The caster's next park row of held expert `held`, off its grant.
static uint32_t pf_take_row(uint32_t held) {
    volatile uint16_t &first = ((volatile TtDsv41PfGrant *)TT_DSV41_PF_GRANT_ADDR)->first[held];
    const uint32_t row = first;
    first = uint16_t(row + 1u);
    return row;
}

// The caster's request `seq` done, every park write of its rows acknowledged: its done line to the dealer by `write`.
template<typename Write> static void pf_done(uint32_t seq, Write write) {
    const volatile TtDsv41PfCasterLine &line = pf_caster_line();
    volatile TtDsv41PfAsk &stage = pf_ask_stage();
    volatile TtDsv41PfCastStats &stats = pf_cast_stats();
    store_settled((uint32_t)&stage.done, seq);
    if (pf_bent(line, TT_DSV41_PF_CAST_NO_DONE)) {
        pf_withhold();
    }
    write(dsv41_pf_ask(line.id) + offsetof(TtDsv41PfAsk, done), (uint32_t)&stage.done, 16u);
    stats.requests = stats.requests + 1u;
    store_settled((uint32_t)&stats.state, TT_DSV41_PF_CAST_IDLE);
}

// User u's rank k's slot of `layer`, by the owner's picks word: its route's (the dispatch has waited for the layer's),
// or the owner's table's pick, a release expert, in the slot where it is homed. No picks, or a slot of no chip, fails
// TT_EP32_ERROR_JOB.
static uint32_t pf_slot(const TtDsv41OwnerJob &job, uint32_t u, uint32_t k, uint32_t layer) {
    const uint32_t layers = *(const volatile uint32_t *)TT_DSV41_OWNER_PICKS_ADDR;
    if (layers == 0u) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return 0u;
    }
    const uint32_t e = layers == TT_DSV41_OWNER_PICKS_ROUTE
                           ? ((const volatile TtDsv41Route *)TT_DSV41_OWNER_ROUTES_ADDR)[u].slot[k]
                           : dsv41_pf_home_slot(*(const volatile uint16_t *)dsv41_owner_pick(layer % layers, u, k));
    if (e < dsv41_pf_slot(job.chips, 0u)) {
        return e;
    }
    ep32_fail(TT_EP32_ERROR_JOB);
    return 0u;
}

// owner_user by slots: user u's slots of `layer`, and the chips of those not on this chip by the pump of each's first
// hop. A user that is no row (`none`) has no slot.
static void pf_user(const TtDsv41OwnerJob &job, uint32_t u, uint32_t layer, bool none, OwnerUser &user) {
    const uint32_t lane = (u + layer) % 2u, top_k = none ? 0u : owner_top_k(job, layer);
    for (uint32_t q = 0; q < TT_EP32_PUMP_NEXT; ++q) {
        user.dests[q] = 0u;
    }
    for (uint32_t k = 0; k < TT_DSV41_TOP_K; ++k) {
        const uint32_t e = k < top_k ? pf_slot(job, u, k, layer) : TT_DSV41_NO_SLOT;
        const uint32_t chip = e / TT_DSV41_PF_HELD;
        user.expert[k] = e;
        if (e != TT_DSV41_NO_SLOT && chip != job.chip) {
            user.dests[job.pumps.next[lane][chip]] |= 1u << chip;
        }
    }
}

// The owner's counts of `layer` (nonce `nonce`), its rows a slot, of its users that are rows (no bit of `none`): its
// chip's held experts' as a marker to the chip's dealer by `write` (`over`, a control's: one row more of the first),
// and all of them as a marker piece a first hop to the other chips.
template<typename Write>
static void pf_send_counts(const TtDsv41OwnerJob &job, Dsv41Producer &p, uint32_t layer, uint32_t nonce, bool over,
                           uint32_t none, Write write) {
    volatile uint8_t *rows = (volatile uint8_t *)TT_DSV41_PF_COUNTS_ADDR;
    // Where a deal takes a pair the counts are the pair's: its first pass's stay for its second's, which sends them.
    for (uint32_t e = 0; !dsv41_pf_deal_later(pf_deal_shift, layer) && e < TT_DSV41_PF_COUNTS_BYTES; ++e) {
        rows[e] = 0u;
    }
    const uint32_t top_k = owner_top_k(job, layer);
    for (uint32_t i = 0; i < job.users * top_k; ++i) {
        if (none >> i / top_k & 1u) {
            continue;
        }
        const uint32_t e = pf_slot(job, i / top_k, i % top_k, layer);
        if (rows[e] == 0xFFu) {
            ep32_fail(TT_EP32_ERROR_EXPERT_PAIRS);
            return;
        }
        rows[e] = uint8_t(rows[e] + 1u);
    }
    if (layer != dsv41_pf_deal_last(pf_deal_shift, layer)) {
        return;
    }
    volatile TtDsv41PfMarker &marker = *(volatile TtDsv41PfMarker *)TT_DSV41_PF_MARKER_STAGE_ADDR;
    for (uint32_t h = 0; h < TT_DSV41_PF_HELD; ++h) {
        marker.rows[h] = uint8_t(rows[dsv41_pf_slot(job.chip, h)] + (over && h == 0u ? 1u : 0u));
    }
    store_settled((uint32_t)&marker.nonce, nonce);
    write(dsv41_pf_marker(pf_set_of(job.nonce, nonce), job.owner), TT_DSV41_PF_MARKER_STAGE_ADDR,
          uint32_t(sizeof(TtDsv41PfMarker)));
    const uint32_t header[8] = {nonce, job.owner, 0u, 0u, 0u, 0u, 0u, 0u};
    dsv41_put_grid(job.pumps, p, layer % 2u, job.chip, job.chips, TT_DSV41_PIECE_MARKER, header,
                   TT_DSV41_OWNER_MARKER_TAILS_ADDR, TT_DSV41_PF_COUNTS_ADDR, TT_DSV41_PF_COUNTS_BYTES, DSV41_OWNER_BUF,
                   DSV41_OWNER_PUMP_ID);
}

// The owner's TRISC0 through the layer `nonce`, its rows parked or on their way: in a group its x_ffn pieces of the
// layer out too, which nothing else orders before the columns are written again; then every write of its out of L1
// and its parked word (TT_DSV41_PF_PARKED_ADDR; the order rule, dsv41_fw.cpp).
static void pf_parked(const TtDsv41OwnerJob &job, Dsv41Producer &p, uint32_t nonce, OwnerSent &s) {
    const uint32_t pieces = dsv41_owner_column_rows(job.chip_users) / TT_DSV41_AG8_ROWS;
    for (uint32_t j = 0; pf_group_shift != 0u && j < pieces; ++j) {
        while (tt_nonce_before(s.ag8[j], nonce)) {
            owner_send_ag8(job, p, s);
        }
    }
    noc_wait_done(NOC1_BASE, DSV41_OWNER_ID);
    noc_wait_accepted(NOC1_BASE, DSV41_OWNER_BUF);
    while (!noc_writes_sent(NOC1_BASE, DSV41_OWNER_PUMP_ID)) {
    }
    store_settled(TT_DSV41_PF_PARKED_ADDR, nonce);
}

// The owner's dispatch of a layer by expert, on its TRISC0 in place of owner_dispatch: its users' rows as BRISC hands
// them over, the counts once every user's route of the layer is in, and for each new batch the rows to other chips
// as decode's row pieces through the pumps. The batch's rows of this chip's held experts go by one request: the rows
// wanted of each, written before the pieces go and granted by the time they are out, then each row with its tail to
// its park row, every write acknowledged, and the request's done line.
static void pf_dispatch(const TtDsv41OwnerJob &job, Dsv41Producer &p, uint32_t local, uint32_t layer, OwnerSent &s) {
    const uint32_t nonce = tt_nonce_add(job.nonce, layer), all = low_bits(job.users), set = pf_set_of(job.nonce, nonce);
    const volatile uint32_t *ready_layer = (const volatile uint32_t *)TT_DSV41_OWNER_READY_ADDR;
    const volatile TtDsv41Route *routes = (const volatile TtDsv41Route *)TT_DSV41_OWNER_ROUTES_ADDR;
    const bool own = job.owner % TT_DSV41_CHIP_OWNERS == TT_DSV41_DEALER;
    const auto write = [&](uint32_t dst, uint32_t src, uint32_t bytes) {
        if (own) {
            pf_own_write(dst, src, bytes);
            return;
        }
        noc_write(NOC1_BASE, local, job.owner_coord[TT_DSV41_DEALER], dst, src, bytes, DSV41_OWNER_ID, true);
    };
    const auto acked = [] { noc_wait_done(NOC1_BASE, DSV41_OWNER_ID); };
    if (!pf_caster_runs(job.nonce, job.step_ends)) {
        return;
    }
    const bool over = pf_caster_line().control == TT_DSV41_PF_CAST_MARKER;
    // Its users past the prompt's end: no count, no piece and no park row is theirs (dsv41_pf_row_none).
    const uint32_t none = pf_users_none(job);
    uint32_t sent = 0;
    bool counted = false;
    OwnerUser users[TT_DSV41_OWNER_USERS];
    while (sent != all) {
        owner_send_ag8(job, p, s);
        FENCE();
        uint32_t routed = 0, ready = 0, count[TT_EP32_PUMP_NEXT];
        for (uint32_t u = 0; u < job.users; ++u) {
            routed |= uint32_t(routes[u].nonce == nonce) << u;
            ready |= uint32_t(!(sent >> u & 1u) && ready_layer[u] == nonce) << u;
        }
        ready &= routed;
        if (!counted && routed == all) {
            pf_send_counts(job, p, layer, nonce, over, none, write);
            *(volatile uint32_t *)(TT_DSV41_OWNER_PROFILE_ADDR + layer % TT_DSV41_MOE_PROFILE_PASSES * 16u + 12u) =
                wall_clock();
            counted = true;
        }
        for (uint32_t q = 0; q < TT_EP32_PUMP_NEXT; ++q) {
            count[q] = 0u;
        }
        pf_want_none();
        bool mine = false;
        for (uint32_t bits = ready; bits; bits &= bits - 1u) {
            const uint32_t u = uint32_t(__builtin_ctz(bits));
            pf_user(job, u, layer, none >> u & 1u, users[u]);
            for (uint32_t q = 0; q < job.pumps.count; ++q) {
                count[q] += users[u].dests[q] ? 1u : 0u;
            }
            for (uint32_t k = 0; k < TT_DSV41_TOP_K; ++k) {
                if (users[u].expert[k] / TT_DSV41_PF_HELD == job.chip) {
                    pf_want(users[u].expert[k] % TT_DSV41_PF_HELD);
                    mine = true;
                }
            }
        }
        if (!dsv41_claim(job.pumps, p, count)) {
            return;
        }
        const uint32_t seq = mine ? pf_request(nonce, noc_local_coord(NOC0_BASE), write, acked) : 0u;
        // Each pump's next user, from its bits left in `pending`.
        uint32_t pending[TT_EP32_PUMP_NEXT], left = 0;
        for (uint32_t q = 0; q < job.pumps.count; ++q) {
            pf_cast_stats().claims = pf_cast_stats().claims + (count[q] ? 1u : 0u);
            pending[q] = 0u;
            for (uint32_t bits = ready; bits; bits &= bits - 1u) {
                const uint32_t u = uint32_t(__builtin_ctz(bits));
                pending[q] |= users[u].dests[q] ? 1u << u : 0u;
            }
            left |= pending[q];
        }
        while (left) {
            left = 0u;
            for (uint32_t q = 0; q < job.pumps.count; ++q) {
                while (pending[q] && dsv41_room(job.pumps, p, q)) {
                    const uint32_t u = uint32_t(__builtin_ctz(pending[q]));
                    const uint32_t stage =
                        TT_DSV41_OWNER_PIECE_TAILS_ADDR + (u * TT_EP32_PUMP_NEXT + q) * TT_DSV41_PIECE_STAGE_BYTES;
                    uint32_t experts[4];
                    for (uint32_t w = 0; w < 3u; ++w) {
                        experts[w] = users[u].expert[2u * w] | users[u].expert[2u * w + 1u] << 16;
                    }
                    experts[3] = PHYS_RD32(dsv41_row_scale_addr(dsv41_owner_row(u)));
                    dsv41_stage(job.pumps, p, q, stage, TT_DSV41_PIECE_ROW, users[u].dests[q], nonce, job.owner, u, 0u,
                                experts);
                    const uint32_t runs[2] = {dsv41_owner_row(u), (uint32_t)&routes[u]};
                    dsv41_put_runs(
                        job.pumps, p, q, runs, 2u,
                        [](uint32_t i) { return i ? uint32_t(sizeof(TtDsv41Route)) : TT_DSV41_ROW_BYTES; }, stage,
                        TT_DSV41_PIECE_STAGE_BYTES, DSV41_OWNER_BUF, DSV41_OWNER_PUMP_ID);
                    pending[q] &= pending[q] - 1u;
                }
                left |= pending[q];
            }
        }
        if (mine) {
            pf_granted(seq);
        }
        for (uint32_t i = 0; mine && i < job.users * TT_DSV41_TOP_K; ++i) {
            const uint32_t u = i / TT_DSV41_TOP_K, k = i % TT_DSV41_TOP_K, e = users[u].expert[k];
            if (!(ready >> u & 1u) || e / TT_DSV41_PF_HELD != job.chip) {
                continue;
            }
            const uint32_t h = e % TT_DSV41_PF_HELD, parked = pf_take_row(h), row = dsv41_owner_row(u);
            dsv41_stage_tail(row, nonce, std::bit_cast<uint32_t>(routes[u].weight[k]), job.owner, u, k);
            owner_park_write(dsv41_park_coord(h, parked), dsv41_pf_park_dram(set, h, parked),
                             row - dsv41_park_shift(parked));
        }
        if (mine) {
            pf_done(seq, write);
        }
        sent |= ready;
    }
    pf_parked(job, p, nonce, s);
    *(volatile uint32_t *)(TT_DSV41_OWNER_PROFILE_ADDR + layer % TT_DSV41_MOE_PROFILE_PASSES * 16u) = wall_clock();
}

// A row piece at `slot` on a chain's chip, the lander's arm in place of lander_row: its rows of this chip's held
// experts by one request (from the lander's NoC 1 coordinate `local1` into the owners' column), then the row with
// each rank's tail to that rank's park row (from `local0`), each write acknowledged, and the request's done line.
static void pf_land_row(const TtDsv41LanderJob &job, uint32_t local0, uint32_t local1, uint32_t slot) {
    TtDsv41PieceHeader h;
    copy_words(&h, (const volatile TtDsv41PieceHeader *)(slot + TT_DSV41_PIECE_HEADER_AT), sizeof(h));
    if (!dsv41_row_named(h.owner, h.user, 0u, 0u) || !pf_caster_runs(job.nonce, 0u)) {
        return;
    }
    const auto write = [&](uint32_t dst, uint32_t src, uint32_t bytes) {
        lander_column_write(local1, job.owner_coord[TT_DSV41_DEALER], dst, src, bytes);
    };
    const auto acked = [] {
        noc_wait_accepted(NOC1_BASE, DSV41_LANDER_BUF);
        while (!noc_idle(NOC1_BASE, DSV41_LANDER_COLUMN_ID)) {
        }
    };
    const volatile uint32_t *weights =
        (const volatile uint32_t *)(slot + TT_DSV41_ROW_BYTES + offsetof(TtDsv41Route, weight));
    uint32_t mine = 0u;
    pf_want_none();
    for (uint32_t k = 0; k < TT_DSV41_TOP_K; ++k) {
        if (h.experts[k] / TT_DSV41_PF_HELD == job.chip) {
            mine |= 1u << k;
            pf_want(h.experts[k] % TT_DSV41_PF_HELD);
        }
    }
    if (!mine) {
        ep32_fail(TT_EP32_ERROR_PIECE);
        return;
    }
    const uint32_t seq = pf_request(h.nonce, local0, write, acked), set = pf_set_of(job.nonce, h.nonce);
    pf_granted(seq);
    PHYS_WR32(dsv41_row_scale_addr(slot), std::bit_cast<uint32_t>(h.scale));
    for (uint32_t bits = mine; bits; bits &= bits - 1u) {
        const uint32_t k = uint32_t(__builtin_ctz(bits)), t = h.experts[k] % TT_DSV41_PF_HELD, parked = pf_take_row(t);
        dsv41_stage_tail(slot, h.nonce, weights[k], h.owner, h.user, k);
        lander_park_write(local0, dsv41_park_coord(t, parked), dsv41_pf_park_dram(set, t, parked),
                          slot - dsv41_park_shift(parked));
    }
    pf_done(seq, write);
}

// A marker piece at `slot`, the lander's arm in place of lander_marker: its owner's rows of this chip's held experts
// into the chip's dealer's markers of the layer's set, a marker staged over the piece's sums of squares.
static void pf_land_marker(const TtDsv41LanderJob &job, uint32_t local1, uint32_t slot) {
    const volatile TtDsv41PieceHeader &h = *(const volatile TtDsv41PieceHeader *)(slot + TT_DSV41_PIECE_HEADER_AT);
    if (!dsv41_row_named(h.owner, 0u, 0u, 0u)) {
        return;
    }
    volatile TtDsv41PfMarker &marker = *(volatile TtDsv41PfMarker *)(slot + TT_DSV41_ROW_BYTES);
    const volatile uint8_t *rows = (const volatile uint8_t *)slot + dsv41_pf_slot(job.chip, 0u);
    for (uint32_t held = 0; held < TT_DSV41_PF_HELD; ++held) {
        marker.rows[held] = rows[held];
    }
    store_settled((uint32_t)&marker.nonce, h.nonce);
    lander_column_write(local1, job.owner_coord[TT_DSV41_DEALER],
                        dsv41_pf_marker(pf_set_of(job.nonce, h.nonce), h.owner), (uint32_t)&marker,
                        uint32_t(sizeof(TtDsv41PfMarker)));
}

static volatile TtDsv41PfDealer &pf_dealer() {
    return *(volatile TtDsv41PfDealer *)TT_DSV41_PF_DEALER_ADDR;
}

// The dealer's stop: why, at which caster and held expert, in its state; then the job's failure `error`.
static bool pf_stop(uint32_t stop, uint32_t caster, uint32_t held, TtEp32Error error) {
    volatile TtDsv41PfDealer &d = pf_dealer();
    d.stop_caster = uint16_t(caster);
    d.stop_held = uint16_t(held);
    store_settled((uint32_t)&d.stop, stop);
    ep32_fail(error);
    return false;
}

// The dealer's table of the launch (TtDsv41PfCasters), host-laid.
static const volatile TtDsv41PfCasters &pf_casters() {
    return *(const volatile TtDsv41PfCasters *)TT_DSV41_PF_CASTERS_ADDR;
}

// The chip's casters at its dealer: the sequence of each one's last request granted, the held experts that grant
// holds rows of (bit h; the caster's request line may hold its next request by the time the dealer sees it done),
// and a bit each whose rows of that grant are not all in the park yet.
struct PfCasters {
    uint32_t seen[TT_DSV41_PF_CASTERS];
    uint32_t wants[TT_DSV41_PF_CASTERS];
    uint32_t open;
};
static_assert(TT_DSV41_PF_HELD <= 32u, "a grant's held experts in a word");

// Caster i's lines at the dealer, which serves the deal of the layer `deal` (`more`: the launch's layers after it).
// Its done line first closes its open grant; a request line whose sequence moved is whole (the sequence lands
// last). One of this deal is granted: each wanted expert's first row the rows granted of it so far, the grant written
// to the caster's tile from the caster's stage here (the dealer's tile's own dispatcher's by stores), acknowledged
// before the caster's next request can come. One of a later deal that may be live with this one, the next layer's or
// this deal's set's next (TT_DSV41_PF_SET_LAYERS on), is left ungranted for that deal. Anything else stops the
// dealer by name (TtDsv41PfStop).
static bool pf_serve(PfCasters &c, uint32_t i, uint32_t local, uint32_t deal, uint32_t passes, uint32_t more) {
    const volatile TtDsv41PfAsk &ask = *(const volatile TtDsv41PfAsk *)dsv41_pf_ask(i);
    const volatile TtDsv41PfCasters &table = pf_casters();
    volatile TtDsv41PfDealer &d = pf_dealer();
    // The sequence before the done line: a caster writes its next request after its done line is acknowledged.
    const uint32_t bit = 1u << i, seq = poll_word((uint32_t)&ask.request.seq);
    if ((c.open & bit) && poll_word((uint32_t)&ask.done) == c.seen[i]) {
        c.open &= ~bit;
    }
    if (seq == c.seen[i]) {
        return true;
    }
    if (c.open & bit) {
        return pf_stop(TT_DSV41_PF_STOP_TWICE, i, 0u, TT_EP32_ERROR_JOB);
    }
    if (seq != tt_nonce_add(c.seen[i], 1u)) {
        return pf_stop(TT_DSV41_PF_STOP_SEQUENCE, i, 0u, TT_EP32_ERROR_JOB);
    }
    if (i >= table.count || ask.request.coord != table.coord[i]) {
        return pf_stop(TT_DSV41_PF_STOP_CASTER, i, 0u, TT_EP32_ERROR_JOB);
    }
    // `passes`: the deal's own (a pair's first pass takes both passes' requests; its second has none of its own).
    const uint32_t nonce = ask.request.nonce, ahead = (nonce - deal) & TT_NONCE_COUNT_MASK;
    if (ahead >= passes && ahead <= passes - 1u + (TT_DSV41_PF_SET_LAYERS << pf_deal_shift) && ahead <= more) {
        return true;
    }
    if (ahead >= passes || ask.request.cohort != pf_cohort) {
        return pf_stop(TT_DSV41_PF_STOP_DEAL, i, 0u, TT_EP32_ERROR_JOB);
    }
    volatile TtDsv41PfGrant &grant = *(volatile TtDsv41PfGrant *)dsv41_pf_grant_stage(i);
    uint32_t wants = 0u;
    for (uint32_t h = 0; h < TT_DSV41_PF_HELD; ++h) {
        const uint32_t rows = ask.request.rows[h], first = d.granted[h];
        if (rows && h >= table.held) {
            return pf_stop(TT_DSV41_PF_STOP_HELD, i, h, TT_EP32_ERROR_JOB);
        }
        if (first + rows > table.park_rows) {
            return pf_stop(TT_DSV41_PF_STOP_PARK, i, h, TT_EP32_ERROR_EXPERT_PAIRS);
        }
        grant.first[h] = uint16_t(first);
        d.granted[h] = uint16_t(first + rows);
        wants |= uint32_t(rows != 0u) << h;
    }
    store_settled((uint32_t)&grant.seq, seq);
    if (i == TT_DSV41_DEALER) {
        pf_own_write(TT_DSV41_PF_GRANT_ADDR, (uint32_t)&grant, uint32_t(sizeof(TtDsv41PfGrant)));
    } else {
        noc_write(NOC0_BASE, local, table.coord[i], TT_DSV41_PF_GRANT_ADDR, (uint32_t)&grant,
                  uint32_t(sizeof(TtDsv41PfGrant)), DSV41_DEAL_WRITE_ID, true);
    }
    c.seen[i] = seq;
    c.wants[i] = wants;
    c.open |= bit;
    d.grants = d.grants + 1u;
    return true;
}

// Whether the markers of the layer `nonce` of every owner the owners' table names are in, in the set `set`.
static bool pf_markers_in(uint32_t owners, uint32_t set, uint32_t nonce) {
    FENCE();
    for (uint32_t o = 0; o < owners; ++o) {
        if (dsv41_pf_owner_counts(o) &&
            PHYS_RD32(dsv41_pf_marker(set, o) + offsetof(TtDsv41PfMarker, nonce)) != nonce) {
            return false;
        }
    }
    return true;
}

// The chip's held experts' rows of that deal into the dealer's state, each the sum of those owners' markers'; rows
// of an expert past the `held` the chip holds stop the dealer.
static bool pf_sum(uint32_t owners, uint32_t set, uint32_t held) {
    volatile TtDsv41PfDealer &d = pf_dealer();
    // Summed in locals, the owners in turn: a store a held expert, at the end or at a stop.
    uint16_t sum[TT_DSV41_PF_HELD];
    for (uint32_t h = 0; h < TT_DSV41_PF_HELD; ++h) {
        sum[h] = d.marker_rows[h];
    }
    uint32_t over = TT_DSV41_PF_HELD;
    for (uint32_t o = 0; o < owners && over == TT_DSV41_PF_HELD; ++o) {
        if (!dsv41_pf_owner_counts(o)) {
            continue;
        }
        const volatile TtDsv41PfMarker &marker = *(const volatile TtDsv41PfMarker *)dsv41_pf_marker(set, o);
        for (uint32_t h = 0; h < TT_DSV41_PF_HELD && over == TT_DSV41_PF_HELD; ++h) {
            const uint32_t rows = marker.rows[h];
            over = rows && h >= held ? h : over;
            sum[h] = uint16_t(sum[h] + (over == TT_DSV41_PF_HELD ? rows : 0u));
        }
    }
    for (uint32_t h = 0; h < TT_DSV41_PF_HELD; ++h) {
        d.marker_rows[h] = sum[h];
    }
    return over == TT_DSV41_PF_HELD || pf_stop(TT_DSV41_PF_STOP_HELD, TT_DSV41_PF_CASTERS, over, TT_EP32_ERROR_JOB);
}

// The teams' taken words read again (dealer_retake) and as last read (dealer_taken): a word below its team's last or
// past the layer's lines is the dealer's stop by name.
static bool pf_retake(const volatile TtDsv41OwnerJob &job, DealerSeq &s, uint32_t local) {
    return dealer_retake(job, s, local) || pf_stop(TT_DSV41_PF_STOP_TAKEN, TT_DSV41_PF_CASTERS, 0u, TT_EP32_ERROR_JOB);
}
static bool pf_taken(DealerSeq &s) {
    return dealer_taken(s) || pf_stop(TT_DSV41_PF_STOP_TAKEN, TT_DSV41_PF_CASTERS, 0u, TT_EP32_ERROR_JOB);
}

// Holds the dealer until every team has taken its lines of the deal before on the set `set` (pf_retake: its
// units' rows are out of the park, which the deal to come writes again), the team and the place it waits for in its
// state. A set no deal took has none.
static bool pf_set_taken(const volatile TtDsv41OwnerJob &job, DealerSeq &s, uint32_t local, uint32_t set) {
    volatile TtDsv41PfDealer &d = pf_dealer();
    for (uint32_t t = 0; t < TT_DSV41_CHIP_EXPERTS; ++t) {
        const uint32_t end = d.set_end[set][t] + pf_casters().wait_past;
        while (d.set_end[set][t] != 0u && s.taken[t] < end) {
            d.wait_place = end;
            store_settled((uint32_t)&d.wait_team, t + 1u);
            if (!pf_retake(job, s, local)) {
                return false;
            }
        }
    }
    store_settled((uint32_t)&d.wait_team, 0u);
    return true;
}

// Each held expert's mark of the deal into the dealer's state: the rows granted of it, or the lowest first row of an
// open grant that holds rows of it. Its park is whole below the mark, every write acknowledged.
static void pf_marks(const PfCasters &c) {
    volatile TtDsv41PfDealer &d = pf_dealer();
    for (uint32_t h = 0; h < TT_DSV41_PF_HELD; ++h) {
        d.mark[h] = d.granted[h];
    }
    for (uint32_t open = c.open; open; open &= open - 1u) {
        const uint32_t i = uint32_t(__builtin_ctz(open));
        const volatile TtDsv41PfGrant &grant = *(const volatile TtDsv41PfGrant *)dsv41_pf_grant_stage(i);
        for (uint32_t wants = c.wants[i]; wants; wants &= wants - 1u) {
            const uint32_t h = uint32_t(__builtin_ctz(wants)), first = grant.first[h], mark = d.mark[h];
            d.mark[h] = uint16_t(first < mark ? first : mark);
        }
    }
}

// The made deal's table, the dealer's own: the team of each of its units (dsv41_pf_deal).
static uint8_t *pf_deal_teams() {
    return (uint8_t *)TT_DSV41_PF_DEAL_TEAMS_ADDR;
}

// A made deal at the dealer: the rows of each held expert, the owners' markers', and each team's next unit of it
// (the deal's units for none).
struct PfDeal {
    uint16_t rows[TT_DSV41_PF_HELD];
    uint32_t next[TT_DSV41_CHIP_EXPERTS];
};

// Makes the layer's deal, its owners' markers all in (dsv41_pf_deal): by a fresh read of the teams' taken words,
// into the dealer's table and state. A deal of more units than the table holds stops the dealer.
static bool pf_make_deal(const volatile TtDsv41OwnerJob &job, DealerSeq &s, uint32_t local, PfDeal &deal) {
    volatile TtDsv41PfDealer &d = pf_dealer();
    if (!pf_retake(job, s, local)) {
        return false;
    }
    uint32_t pending[TT_DSV41_CHIP_EXPERTS];
    uint16_t count[TT_DSV41_CHIP_EXPERTS];
    for (uint32_t h = 0; h < TT_DSV41_PF_HELD; ++h) {
        deal.rows[h] = d.marker_rows[h];
    }
    const uint32_t units = dsv41_pf_units(deal.rows, TT_DSV41_MOE_SLOTS);
    if (units > TT_DSV41_PF_DEAL_UNITS) {
        return pf_stop(TT_DSV41_PF_STOP_UNITS, TT_DSV41_PF_CASTERS, 0u, TT_EP32_ERROR_EXPERT_PAIRS);
    }
    for (uint32_t t = 0; t < TT_DSV41_CHIP_EXPERTS; ++t) {
        pending[t] = d.cast[t] - s.taken[t];
    }
    dsv41_pf_deal(deal.rows, TT_DSV41_MOE_SLOTS, pf_casters().unit_teams, pending, pf_deal_teams(), count);
    for (uint32_t t = 0; t < TT_DSV41_CHIP_EXPERTS; ++t) {
        deal.next[t] = dsv41_pf_team_unit(pf_deal_teams(), units, t, 0u);
        d.team_units[t] = count[t];
        d.team_cast[t] = 0u;
    }
    d.units = uint16_t(units);
    d.made = 1u;
    return true;
}

// The line `line` to team t's members at the team's next place, which the caller has seen has room.
static void pf_cast_line(const volatile TtDsv41OwnerJob &job, const Dsv41Caster &c, DealerSeq &s, uint32_t t,
                         const TtDsv41DealLine &line) {
    constexpr uint32_t stage = TT_DSV41_OWNER_DEAL_STAGE_ADDR;
    volatile TtDsv41PfDealer &d = pf_dealer();
    const uint32_t place = d.cast[t];
    dealer_stage_line(stage, line);
    dsv41_cast(c, tt_noc_rect_swap(job.team_rect[t]), job.team_tiles[t],
               dsv41_line_addr(TT_DSV41_MOE_LINES_ADDR, place, t), stage, uint32_t(sizeof(TtDsv41DealLine)));
    d.cast[t] = place + 1u;
    d.team_cast[t] = uint16_t(d.team_cast[t] + 1u);
    d.lines = d.lines + 1u;
    s.end = place + 1u > s.end ? place + 1u : s.end;
}

// What became of a team's next line of the deal.
enum PfRelease : uint32_t {
    PF_RELEASE_NONE, // It has none left, or its unit's rows do not lie below their mark yet.
    PF_RELEASE_CAST,
    PF_RELEASE_ROOM, // Its rows lie below their mark and the team has no room for a line.
};

// Team t's next line of the made deal, in the team's order: cast once its unit's rows lie below its expert's mark
// and the team has room for a line (dealer_room, by the taken words as last read). The dealer does not wait for room
// here: one that waited would grant nothing, a lander at an ungranted request holds the column pieces behind it, and
// the teams' forwards need those landers.
static PfRelease pf_release(const volatile TtDsv41OwnerJob &job, const Dsv41Caster &c, DealerSeq &s, PfDeal &deal,
                            uint32_t layer, uint32_t t) {
    constexpr uint32_t slots = TT_DSV41_MOE_SLOTS;
    volatile TtDsv41PfDealer &d = pf_dealer();
    const volatile TtDsv41PfCasters &table = pf_casters();
    const uint32_t bend = d.deals == 0u ? uint32_t(table.bend) : uint32_t(TT_DSV41_PF_DEAL_PLAIN);
    const uint32_t mine = d.team_units[t], sent = d.team_cast[t], lines = mine ? mine : 1u, units = d.units,
                   seq = tt_nonce_add(s.start, d.cast[t]);
    const bool kept = bend == TT_DSV41_PF_DEAL_NO_LAST && t == table.bend_at && sent + 1u == lines;
    if (sent == lines || kept) {
        return PF_RELEASE_NONE;
    }
    TtDsv41DealLine line =
        mine ? dsv41_pf_deal_line(deal.rows, slots, pf_deal_teams(), units, mine, seq, layer, t, deal.next[t])
             : dsv41_pf_end_line(slots, units, seq, layer);
    const uint32_t whole = mine ? (line.unit - 1u) * slots + line.rows : 0u;
    if (mine && d.mark[line.expert] < whole) {
        return PF_RELEASE_NONE;
    }
    if (!dealer_room(s, t, d.cast[t])) {
        return PF_RELEASE_ROOM;
    }
    if (bend == TT_DSV41_PF_DEAL_ROW_OVER && mine && line.expert == table.bend_at && whole == deal.rows[line.expert]) {
        line.rows = uint8_t(line.rows + 1u);
    }
    pf_cast_line(job, c, s, t, line);
    deal.next[t] = dsv41_pf_team_unit(pf_deal_teams(), units, t, deal.next[t] + 1u);
    return PF_RELEASE_CAST;
}

// Every line of the made deal that may go, team by team (pf_release); whether one stayed for want of room.
static bool pf_release_lines(const volatile TtDsv41OwnerJob &job, const Dsv41Caster &c, DealerSeq &s, PfDeal &deal,
                             uint32_t layer) {
    bool stayed = false;
    for (uint32_t t = 0; t < TT_DSV41_CHIP_EXPERTS; ++t) {
        PfRelease released = PF_RELEASE_CAST;
        while (released == PF_RELEASE_CAST) {
            released = pf_release(job, c, s, deal, layer, t);
        }
        stayed = stayed || released == PF_RELEASE_ROOM;
    }
    return stayed;
}

// A layer's deal at the prefill dealer, once the teams have taken its set's deal before (pf_set_taken). It serves the
// casters' lines in turn (pf_serve). Once the owners' markers are all in it makes the deal (pf_make_deal) and, when
// a grant or a done line moved a mark, releases the lines whose units' rows fill (pf_release_lines). No line goes
// before the markers: a team's first line of a layer ends its members' work for the layer's routes in decode's turn
// loop (the window, the attention site and the reductions run while a member waits for that line, and the layer's
// last routes wait for them), so a line ahead of the routes stops the layer while unit teams hold dense roles. The
// deal is whole once the rows granted of every held expert are the markers' and no grant is open, so every row of
// the layer is in the park: its last lines go as their teams have room, and only then does the dealer wait for
// room. The casters' requests past the markers' rows of an expert stop the dealer.
static bool pf_deal_layer(const volatile TtDsv41OwnerJob &job, const Dsv41Caster &c, PfCasters &casters, DealerSeq &s,
                          uint32_t layer) {
    volatile TtDsv41PfDealer &d = pf_dealer();
    volatile uint32_t *stamp =
        (volatile uint32_t *)(TT_DSV41_OWNER_DEAL_PROFILE_ADDR + layer % TT_DSV41_MOE_PROFILE_PASSES * 16u);
    const uint32_t owners = TT_DSV41_CHIP_OWNERS * job.chips, nonce = tt_nonce_add(s.start, layer),
                   set = pf_set_of(s.start, nonce), at = layer % TT_DSV41_PF_DEAL_LAYERS;
    // Where a deal takes a pair, the pair's first pass deals both passes' rows, its owners' markers under the
    // second's nonce; the second has an END line a team and no row: it waits for no set (its own pair's lines are
    // not taken yet) and marks none.
    const bool later = dsv41_pf_deal_later(pf_deal_shift, layer);
    const uint32_t passes = later ? 1u : 1u << pf_deal_shift,
                   marked_by = tt_nonce_add(s.start, dsv41_pf_deal_last(pf_deal_shift, layer));
    for (uint32_t h = 0; h < TT_DSV41_PF_HELD; ++h) {
        d.granted[h] = 0u;
        d.marker_rows[h] = 0u;
        d.mark[h] = 0u;
    }
    d.marked = 0u;
    d.made = 0u;
    d.stayed[at] = 0u;
    d.first_grant[at] = 0u;
    store_settled((uint32_t)&d.nonce, nonce);
    if (!later && !pf_set_taken(job, s, c.local, set)) {
        return false;
    }
    const uint32_t before = d.lines, ungranted = d.grants;
    uint32_t grants = d.grants, open = casters.open;
    PfDeal deal;
    bool marked = false, whole = false, stayed = false, moved = false, cast = false;
    while (!whole) {
        const uint32_t begin = wall_clock(), lines = d.lines;
        for (uint32_t i = 0; i < TT_DSV41_PF_CASTERS; ++i) {
            if (!pf_serve(casters, i, c.local, nonce, passes, job.layers - 1u - layer)) {
                return false;
            }
        }
        moved = moved || d.grants != grants || casters.open != open;
        if (grants == ungranted && d.grants != grants) {
            d.first_grant[at] = wall_clock();
        }
        grants = d.grants;
        open = casters.open;
        if (!marked && (later || pf_markers_in(owners, set, marked_by))) {
            const uint32_t in = wall_clock();
            if (!later && !pf_sum(owners, set, pf_casters().held)) {
                return false;
            }
            const uint32_t summed = wall_clock();
            if (!pf_make_deal(job, s, c.local, deal)) {
                return false;
            }
            stamp[0] = wall_clock();
            d.deal_cycles = d.deal_cycles + (stamp[0] - in);
            d.sum_cycles = d.sum_cycles + (summed - in);
            marked = true;
            moved = true;
            store_settled((uint32_t)&d.marked, 1u);
        }
        if (stayed && !pf_retake(job, s, c.local)) {
            return false;
        }
        if (marked && (moved || stayed)) {
            pf_marks(casters);
            moved = false;
            stayed = pf_release_lines(job, c, s, deal, layer);
        }
        d.stayed[at] = d.stayed[at] + (stayed ? 1u : 0u);
        if (!cast && d.lines != before) {
            stamp[1] = wall_clock();
            cast = true;
        }
        const uint32_t cycles = wall_clock() - begin;
        volatile TtDsv41PfScans &scans = d.lines != lines ? d.deal_scans : d.scans;
        scans.count = scans.count + 1u;
        scans.most = cycles > scans.most ? cycles : scans.most;
        scans.cycles = scans.cycles + cycles;
        whole = marked && casters.open == 0u;
        for (uint32_t h = 0; marked && h < TT_DSV41_PF_HELD; ++h) {
            if (d.granted[h] > d.marker_rows[h]) {
                return pf_stop(TT_DSV41_PF_STOP_OVER, TT_DSV41_PF_CASTERS, h, TT_EP32_ERROR_EXPERT_PAIRS);
            }
            whole = whole && d.granted[h] == d.marker_rows[h];
        }
    }
    const uint32_t whole_at = wall_clock();
    pf_marks(casters);
    while (pf_release_lines(job, c, s, deal, layer)) {
        if (!pf_retake(job, s, c.local)) {
            return false;
        }
    }
    uint32_t parked = 0u;
    for (uint32_t h = 0; h < TT_DSV41_PF_HELD; ++h) {
        parked += d.marker_rows[h];
    }
    stamp[2] = wall_clock();
    if (!cast) {
        stamp[1] = stamp[2];
    }
    stamp[3] = parked;
    d.deal_most = stamp[2] - whole_at > d.deal_most ? stamp[2] - whole_at : d.deal_most;
    for (uint32_t t = 0; !later && t < TT_DSV41_CHIP_EXPERTS; ++t) {
        d.set_end[set][t] = d.cast[t];
    }
    store_settled((uint32_t)&d.deals, d.deals + 1u);
    dealer_read_taken(job, c.local);
    return pf_taken(s);
}

// Whether the dealer's table is that of the launch the job runs a step of and one it runs: experts held that a member
// has bases for, a set's park rows the park holds, unit teams among the chip's, casters in its lines.
static bool pf_table_runs(const volatile TtDsv41OwnerJob &job) {
    const volatile TtDsv41PfCasters &table = pf_casters();
    if (pf_launch_runs(table.nonce, job.nonce, job.step_ends) && table.held != 0u &&
        table.held <= TT_DSV41_CHIP_EXPERTS + TT_DSV41_PF_COPIES && table.park_rows != 0u &&
        table.park_rows <= TT_DSV41_PF_PARK_ROWS && table.unit_teams != 0u &&
        table.unit_teams < 1u << TT_DSV41_CHIP_EXPERTS && table.count <= TT_DSV41_PF_CASTERS) {
        return true;
    }
    return pf_stop(TT_DSV41_PF_STOP_TABLE, TT_DSV41_PF_CASTERS, 0u, TT_EP32_ERROR_JOB);
}

// A control's dealer (TT_DSV41_PF_DEAL_LATE) at its start of a step: held until a caster's request line's sequence
// has passed its done word, so that the request is in its line before the dealer reads it.
static void pf_hold_for_request() {
    for (bool open = false; !open;) {
        for (uint32_t i = 0; i < TT_DSV41_PF_CASTERS; ++i) {
            const volatile TtDsv41PfAsk &ask = *(const volatile TtDsv41PfAsk *)dsv41_pf_ask(i);
            const uint32_t done = poll_word((uint32_t)&ask.done);
            open = open || poll_word((uint32_t)&ask.request.seq) != done;
        }
    }
}

// The dealer's start of a step: what the step before left on the chip that this one begins again, put back by the
// dealer, their one reader. In a looped launch it starts behind the step edge: every tile of the launch has ended the
// step before, so no caster's request is open and no line is untaken. At a launch's first step it lays what the host
// laid.
// - Each team's places (its next, and the place past its last line of a set's deal before): a team's sequence begins
//   again at the step's nonce.
// - Each caster's last request seen: its line's done word, which runs on over the launch's steps with the caster's
//   sequence. A request of the step begun that is already open in its line is kept for the step's scans
//   (dsv41_pf_open_of_step): a row piece of the step may reach a chip's lander before the chip's dealer starts it,
//   and the line orders the two. A done word that is no count of the launch's nonce, or an open request that is no
//   such one (a request no step served), stops the dealer by name.
// - Each team's taken word at its member 0, the step's nonce: its first place. A member's end of a step is not
//   ordered against its chip's dealer's last read of that step, so the member leaves the word. Of its own taken word
//   a member reads nothing, and stores it only when its team has taken a line (dsv41_moe), which follows a cast; no
//   cast and no read of the words goes before these writes are acknowledged. Each goes from the line its team's
//   reads land in.
static bool pf_step_begin(const volatile TtDsv41OwnerJob &job, uint32_t local, PfCasters &casters) {
    volatile TtDsv41PfDealer &d = pf_dealer();
    const volatile TtDsv41PfCasters &table = pf_casters();
    const uint32_t first = dsv41_first_units(job.step_ends);
    if (table.bend == TT_DSV41_PF_DEAL_LATE && job.nonce != table.nonce) {
        pf_hold_for_request();
    }
    for (uint32_t i = 0; i < TT_DSV41_PF_SETS * TT_DSV41_CHIP_EXPERTS; ++i) {
        d.set_end[i / TT_DSV41_CHIP_EXPERTS][i % TT_DSV41_CHIP_EXPERTS] = 0u;
    }
    for (uint32_t t = 0; t < TT_DSV41_CHIP_EXPERTS; ++t) {
        d.cast[t] = 0u;
    }
    casters.open = 0u;
    for (uint32_t i = 0; i < TT_DSV41_PF_CASTERS; ++i) {
        const volatile TtDsv41PfAsk &ask = *(const volatile TtDsv41PfAsk *)dsv41_pf_ask(i);
        const uint32_t done = poll_word((uint32_t)&ask.done), seq = poll_word((uint32_t)&ask.request.seq);
        const bool open = seq != done;
        if (((done ^ table.nonce) & ~TT_NONCE_COUNT_MASK) ||
            (open && !dsv41_pf_open_of_step(seq, done, ask.request.nonce, job.nonce, first, job.layers))) {
            return pf_stop(TT_DSV41_PF_STOP_OPEN, i, 0u, TT_EP32_ERROR_JOB);
        }
        d.kept = d.kept + (open ? 1u : 0u);
        casters.seen[i] = done;
        casters.wants[i] = 0u;
    }
    d.begun = wall_clock();
    if (table.bend == TT_DSV41_PF_DEAL_NO_TAKEN && job.nonce != table.nonce) {
        return true;
    }
    for (uint32_t t = 0; t < TT_DSV41_CHIP_EXPERTS; ++t) {
        volatile TtDsv41PfTakenLine &line =
            *(volatile TtDsv41PfTakenLine *)(TT_DSV41_OWNER_DEAL_TAKEN_ADDR + t * sizeof(TtDsv41PfTakenLine));
        line.zero[0] = 0u;
        line.zero[1] = 0u;
        line.zero[2] = 0u;
        store_settled((uint32_t)&line.nonce, job.nonce);
        noc_write(NOC0_BASE, local, job.team_coord[t], TT_DSV41_MOE_TAKEN_ADDR, (uint32_t)&line,
                  uint32_t(sizeof(TtDsv41PfTakenLine)), DSV41_DEAL_WRITE_ID, true);
    }
    noc_wait_done(NOC0_BASE, DSV41_DEAL_WRITE_ID);
    return true;
}

// The chip's dealer by expert, the NCRISC of the chip's owner TT_DSV41_DEALER in place of dsv41_dealer_main: layer
// by layer the casters' requests granted, the layer's deal made and its lines released (pf_deal_layer), each team's
// lines at the places of its own sequence.
extern "C" void dsv41_pf_dealer_main() {
    const volatile TtDsv41OwnerJob &job = *(const volatile TtDsv41OwnerJob *)PHYS_RD32(TT_DSV41_OWNER_DEAL_JOB_ADDR);
    const Dsv41Caster c{NOC0_BASE, NOC_WRITE_BUF, DSV41_DEAL_CAST_ID, noc_local_coord(NOC0_BASE)};
    const uint32_t first = dsv41_first_units(job.step_ends);
    PfCasters casters;
    DealerSeq s;
    s.start = job.nonce;
    s.next = 0u;
    s.end = 0u;
    for (uint32_t t = 0; t < TT_DSV41_CHIP_EXPERTS; ++t) {
        s.taken[t] = 0u;
    }
    bool ok = first >= job.layers || (pf_table_runs(job) && pf_step_begin(job, c.local, casters));
    for (uint32_t layer = first; ok && layer < job.layers; ++layer) {
        ok = pf_deal_layer(job, c, casters, s, layer);
    }
    noc_wait_done(NOC0_BASE, DSV41_DEAL_WRITE_ID);
    store_settled(TT_DSV41_OWNER_DEAL_DONE_ADDR, s.start);
    for (;;) {
    }
}

TT_NCRISC_ENTRY(dsv41_pf_dealer_start, dsv41_pf_dealer_main);

// `bytes` of the chip's token table from `addr` to the L1 stage `stage`, whole 64 B lines, landed: on the owner's
// BRISC at its end of a step, through the initiator and under the transaction of its positions' writes
// (owner_positions_out), waited by the transaction's outstanding count.
static void pf_tokens_read(uint32_t addr, uint32_t stage, uint32_t bytes) {
    noc_read_on(NOC0_BASE, DSV41_POSITIONS_BUF, noc_local_coord(NOC0_BASE),
                tt_bh_dram_coord(TT_DSV41_PF_TOKENS_CHANNEL, 0u), addr, stage, bytes, DSV41_POSITIONS_ID);
    noc_wait_accepted(NOC0_BASE, DSV41_POSITIONS_BUF);
    while (!noc_idle(NOC0_BASE, DSV41_POSITIONS_ID)) {
    }
    FENCE();
}

// A column owner's users' lines for the launch `launch`'s step of nonce `next`, the prefill image's body of the step
// edge's owner hook: called on the owner's BRISC once every chip of the launch has ended the step before, the tile's
// other cores halted, and the only writer of a step word. Two reads of the chip's token table in turn
// (TtDsv41PfTokenHeader): its header, held to the launch's nonce, to the step's index under the steps it holds and to
// rows a step before the second is issued, then the owner's half of the step's tokens with the line before it, which
// lands over the header and ends with the tokens before the half's first row. Each line takes its rows' tokens, its
// history (the tokens before its first row, the nearest first: Engram's lookbacks) and its position, which is the
// header's, the step's index times a step's rows and the line's first block row on: nothing of it is what stood in
// the line, so a hook run twice lays the same words. The lines' positions then
// go to the schedule's words on every channel (owner_positions_out: the chains' members read their users' positions
// there each pass; this is their one writer a step, the host's lay at a launch's first), and last each line's step
// word, which its rows' summers start on. False, with no step word stored, for a header that fails, a token past the
// vocabulary or a schedule no host laid: the stages hold what was read.
static bool dsv41_owner_lines_next(const volatile TtDsv41OwnerJob &job, uint32_t launch, uint32_t next) {
    constexpr uint32_t history = TT_DSV41_LINE_HISTORY;
    const volatile TtDsv41PfTokenHeader &header =
        *(const volatile TtDsv41PfTokenHeader *)TT_DSV41_PF_TOKENS_HEADER_STAGE_ADDR;
    const volatile uint32_t *tokens = (const volatile uint32_t *)TT_DSV41_PF_TOKENS_STAGE_ADDR;
    // Word i is the token of the half's row i - history.
    const volatile uint32_t *before = tokens - history;
    const uint32_t user_rows = job.user_rows, rows = dsv41_owner_column_rows(job.chip_users),
                   owner = job.owner % TT_DSV41_CHIP_OWNERS;
    if (rows * 4u != TT_DSV41_PF_TOKENS_STAGE_END - TT_DSV41_PF_TOKENS_STAGE_ADDR) {
        return false;
    }
    noc_clear_outstanding(NOC0_BASE, DSV41_POSITIONS_ID);
    pf_tokens_read(TT_DSV41_PF_TOKENS_DRAM_ADDR, TT_DSV41_PF_TOKENS_HEADER_STAGE_ADDR, sizeof(TtDsv41PfTokenHeader));
#if defined(TT_FW_PF_PARK)
    // A standing launch's header is a make's, under its first step's nonce.
    const uint32_t made = header.nonce;
    if (dsv41_pf_step_index(launch, made, TT_DSV41_PF_MAX_STEPS) == TT_DSV41_PF_MAX_STEPS) {
        return false;
    }
#else
    const uint32_t made = launch;
#endif
    const uint32_t steps = header.steps, index = dsv41_pf_step_index(made, next, steps);
    const uint32_t first = header.position + index * header.step_rows + owner * rows;
    if (header.nonce != made || index >= steps || header.step_rows == 0u) {
        return false;
    }
    pf_tokens_read(dsv41_pf_tokens_dram(dsv41_block_rows(job.chip_users), index, owner) - TT_DSV41_PF_TOKENS_LEAD_BYTES,
                   TT_DSV41_PF_TOKENS_HEADER_STAGE_ADDR, TT_DSV41_PF_TOKENS_LEAD_BYTES + rows * 4u);
    // A staged id is an image's row's (dsv41_dram_staged).
    for (uint32_t i = 0; i < history + rows; ++i) {
        if (before[i] >= dsv41_dram_vocab + dsv41_dram_staged_rows) {
            return false;
        }
    }
    for (uint32_t r = 0; r < rows; ++r) {
        volatile TtDsv41UserLine &line = *(volatile TtDsv41UserLine *)dsv41_owner_user_line(r / user_rows);
        line.token[r % user_rows] = tokens[r];
        line.position = first + r - r % user_rows;
    }
    for (uint32_t i = 0; i < rows / user_rows * history; ++i) {
        volatile TtDsv41UserLine &line = *(volatile TtDsv41UserLine *)dsv41_owner_user_line(i / history);
        line.history[i % history] = before[i / history * user_rows + history - 1u - i % history];
    }
    owner_positions_out(job);
    if (dsv41_job_failed()) {
        return false;
    }
    for (uint32_t u = 0; u < rows / user_rows; ++u) {
        ((volatile TtDsv41UserLine *)dsv41_owner_user_line(u))->step = next;
    }
    settle(dsv41_owner_user_line(rows / user_rows - 1u));
    return true;
}

#include "prefill/dsv41_pf_unit_fw.cpp"
#include "npf/npf_fw.cpp"

static_assert(TT_FW_HOME_START == TT_DSV41_PF_HOME_PART_ADDR && TT_FW_HOME_LIMIT == TT_DSV41_PF_HOME_PART_END,
              "rules.py links the prefill image's home part in the L1 for it");

// The home chip's kinds' jobs (dsv41_pf_home_kind); false for any other kind. The first function of the image's home
// part (rules.py, brisc.ld), which only such a job's tile holds: the rest of the image reaches it only as
// __home_entry, the linker's symbol, so the build's split (tools/image_tail.py) places there all only these jobs
// call, and never inlined, as dsv41_owner_run.
extern "C" [[gnu::noinline]] bool dsv41_pf_home_run(uint32_t kind, const volatile uint32_t *job) {
    if (kind == TT_EP32_KIND_DSV41_PF_RUN) {
        dsv41_pf_run(*(const volatile TtDsv41PfRunJob *)job);
        return true;
    }
    if (kind == TT_EP32_KIND_DSV41_PF_COMPRESS) {
        dsv41_pf_compress_run(*(const volatile TtDsv41PfCompressJob *)job);
        return true;
    }
    if (kind == TT_EP32_KIND_DSV41_PF_DEAL) {
        dsv41_pf_deal_run(*(const volatile TtDsv41PfDealJob *)job);
        return true;
    }
    if (kind == TT_EP32_KIND_DSV41_PF_HOLD) {
        dsv41_pf_hold_run(*(const volatile TtDsv41PfHoldJob *)job);
        return true;
    }
    return false;
}
extern "C" bool __home_entry(uint32_t kind, const volatile uint32_t *job);

#if defined(TT_FW_PF_PARK)
// Whether a tile's job of `kind` is a standing launch's by its loop line (TT_DSV41_PF_WAIT_GO), which every load of
// such a kind lays (dsv41_pf_wait_kind).
static bool pf_tile_waits(uint32_t kind) {
    return dsv41_pf_wait_kind(kind) && poll_word(TT_DSV41_LOOP_ADDR + offsetof(TtDsv41Loop, go)) != 0u;
}

static bool pf_tail_job(uint32_t kind, const volatile uint32_t *job);

// A waiting tile's jobs in turn, to no end: each once the loop line's go is unlike the one the tile last took (from
// the load, TT_DSV41_PF_WAIT_GO), as the job's words then lie at `job`, and its end posted as a launch's, the tile's
// result under the job's nonce, before the go is read again. A failed job is the tile's last. False for a job of no
// kind of the tail's.
static bool pf_wait_jobs(const volatile uint32_t *job) {
    volatile TtEp32Result &result = *(volatile TtEp32Result *)TT_EP32_RESULT_ADDR;
    for (uint32_t taken = TT_DSV41_PF_WAIT_GO;;) {
        uint32_t go = poll_word(TT_DSV41_LOOP_ADDR + offsetof(TtDsv41Loop, go));
        while (go == taken) {
            go = poll_word(TT_DSV41_LOOP_ADDR + offsetof(TtDsv41Loop, go));
        }
        taken = go;
        if (!pf_tail_job(job[2], job)) {
            return false;
        }
        if (!dsv41_job_failed()) {
            result.end = wall_clock();
        }
        store_settled((uint32_t)&result.nonce, job[0]);
        while (dsv41_job_failed()) {
        }
    }
}

// The prefill image's tail entry (rules.py): its own kinds, the home chip's through their part's entry, then
// decode's (dsv41_tail_run, here an ordinary function of the tail); a waiting tile's in turn (pf_wait_jobs).
extern "C" bool dsv41_prefill_tail_run(uint32_t kind, const volatile uint32_t *job) {
    return pf_tile_waits(kind) ? pf_wait_jobs(job) : pf_tail_job(kind, job);
}
static bool pf_tail_job(uint32_t kind, const volatile uint32_t *job) {
#else
// The prefill image's tail entry (rules.py): its own kinds, the home chip's through their part's entry, then
// decode's (dsv41_tail_run, here an ordinary function of the tail).
extern "C" bool dsv41_prefill_tail_run(uint32_t kind, const volatile uint32_t *job) {
#endif
    if (dsv41_pf_home_kind(kind)) {
        return __home_entry(kind, job);
    }
    if (kind == TT_EP32_KIND_DSV41_PF_SCAN) {
        dsv41_pf_scan_run(*(const volatile TtDsv41PfScanJob *)job);
        return true;
    }
    if (kind == TT_EP32_KIND_DSV41_PF_UNIT_LEAF) {
        dsv41_pf_unit_leaf(*(const volatile TtDsv41PfUnitLeafJob *)job);
        return true;
    }
    return dsv41_tail_run(kind, job);
}

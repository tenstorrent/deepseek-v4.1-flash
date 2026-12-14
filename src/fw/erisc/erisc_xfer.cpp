// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// ERISC1 transfers (eth_abi.h, TtXferConfig): the static ones and the routed ones on their tracks at once. Each loop
// pass of a static transfer sends ready heads of the TX streams, the oldest wave's first, while the TX queue takes
// them, and takes the landed heads of the RX streams, landing them and pushing them on.
#include "fw/erisc/erisc.h"

#define DATA_TXQ ETH_TXQ0
#define LINE_TXQ ETH_TXQ1
// NoC 1 initiators, each reserved for writes: landings on one, and each push on its own, so that none waits for the
// others' data to leave L1 (the engine reads nothing over the NoC, so the read initiator takes a push). All are
// acknowledged under LAND_ID.
#define LAND_BUF NOC_WRITE_BUF
#define LAND_ID 0u
static constexpr uint32_t push_buf[TT_XFER_PUSHES] = {2u, 3u, NOC_READ_BUF};

// The tracks (eth_abi.h) are coroutines: the static transfers' on the entry stack, each routed track's on a stack of
// its own at the bottom of the 8 KiB data RAM (erisc_entry.S), above the tracks' state. Each yields to the next one
// still running wherever it waits.
struct Tracks {
    uint32_t sp[TT_XFER_TRACKS]; // The stack pointer each track left off at.
    uint32_t at;                 // The running track: 0 static, the rest routed.
    uint32_t running;            // Bit t: track t still runs.
};
#define TRACKS (*(volatile Tracks *)0xFFB00000u)
// A routed track's frames take about 1.4 KB (-fstack-usage); the static one's, from the top, about 5.2 KB, which
// leaves the two routed stacks at most 0x5C0 each.
#define ROUTED_STACK_BYTES 0x5C0u
#define ROUTED_STACK_TOP(t) (0xFFB00020u + (t) * ROUTED_STACK_BYTES)
static_assert(sizeof(Tracks) <= 0x20u);

// Saves the running track's return address and callee-saved registers on its stack and its sp at `save`, then
// resumes the track whose sp is `resume` as if its own call returned.
extern "C" __attribute__((naked, noinline)) void switch_track(volatile uint32_t *save, uint32_t resume) {
    __asm__ volatile("addi sp, sp, -64\n"
                     "sw ra, 0(sp)\n"
                     "sw s0, 4(sp)\n"
                     "sw s1, 8(sp)\n"
                     "sw s2, 12(sp)\n"
                     "sw s3, 16(sp)\n"
                     "sw s4, 20(sp)\n"
                     "sw s5, 24(sp)\n"
                     "sw s6, 28(sp)\n"
                     "sw s7, 32(sp)\n"
                     "sw s8, 36(sp)\n"
                     "sw s9, 40(sp)\n"
                     "sw s10, 44(sp)\n"
                     "sw s11, 48(sp)\n"
                     "sw sp, 0(a0)\n"
                     "mv sp, a1\n"
                     "lw ra, 0(sp)\n"
                     "lw s0, 4(sp)\n"
                     "lw s1, 8(sp)\n"
                     "lw s2, 12(sp)\n"
                     "lw s3, 16(sp)\n"
                     "lw s4, 20(sp)\n"
                     "lw s5, 24(sp)\n"
                     "lw s6, 28(sp)\n"
                     "lw s7, 32(sp)\n"
                     "lw s8, 36(sp)\n"
                     "lw s9, 40(sp)\n"
                     "lw s10, 44(sp)\n"
                     "lw s11, 48(sp)\n"
                     "addi sp, sp, 64\n"
                     "ret\n");
}

// The next track after the running one that still runs, the running one itself if none.
static uint32_t next_track() {
    const uint32_t at = TRACKS.at, running = TRACKS.running;
    for (uint32_t i = 1; i < TT_XFER_TRACKS; ++i) {
        const uint32_t t = at + i < TT_XFER_TRACKS ? at + i : at + i - TT_XFER_TRACKS;
        if (running >> t & 1u) {
            return t;
        }
    }
    return at;
}

static void switch_tracks(uint32_t to) {
    const uint32_t from = TRACKS.at;
    TRACKS.at = to;
    switch_track(&TRACKS.sp[from], TRACKS.sp[to]);
}

// Lets the next track that still runs go on until it waits; returns whether one did.
static bool yield() {
    const uint32_t to = next_track();
    if (to == TRACKS.at) {
        return false;
    }
    switch_tracks(to);
    return true;
}

// Ends the running track, the others running on.
[[noreturn]] static void end_track() {
    const uint32_t to = next_track();
    TRACKS.running = TRACKS.running & ~(1u << TRACKS.at);
    if (to != TRACKS.at) {
        switch_tracks(to);
    }
    for (;;) {
    }
}

// The wall clock once it reaches `at` (wait_for_start), the other track running meanwhile.
static uint32_t wait_until(uint32_t at) {
    for (;;) {
        const uint32_t now = PHYS_RD32(WALL_CLOCK);
        if (int32_t(now - at) >= 0) {
            return now;
        }
        yield();
    }
}

// A track's lines (eth_abi.h): where the peer writes its hello, and the stage this end sends its own from.
struct Lines {
    uint32_t hello, stage;
};
static constexpr Lines track_lines[TT_XFER_TRACKS] = {{TT_ETH_HELLO_ADDR, TT_ETH_STAGE_ADDR},
                                                      {TT_ROUTE_HELLO_ADDR(1u), TT_ROUTE_HELLO_STAGE(1u)},
                                                      {TT_ROUTE_HELLO_ADDR(2u), TT_ROUTE_HELLO_STAGE(2u)}};
static_assert(TT_XFER_TRACKS == 3u);

// Waits for the peer's hello to pass `line`, the other track running meanwhile.
static void wait_hello(const Lines &lines, uint32_t line, uint32_t hello) {
    while (read_line(lines.hello, hello) <= line) {
        yield();
    }
}

// A push or a watched landing longer than a NoC packet lands its packets in any order (NoC/Ordering.md), so its
// payload goes alone under a transaction of its own, and its tail once that is done. Transactions 1 to TAIL_IDS. A push
// initiator keeps the last payload's transaction until its tail goes; a push in between counts under it too, which only
// delays that tail.
#define TAIL_IDS 8u
struct Tails {
    uint32_t busy; // Bit id - 1 for each transaction in flight.
    uint32_t buf[TAIL_IDS], coord[TAIL_IDS], dst[TAIL_IDS], src[TAIL_IDS];
    uint32_t land_writes; // Under LAND_ID since it was last seen idle.
};

// Room for `writes` more under transaction `id`, `issued` of them since it was last seen idle: the NoC keeps the
// outstanding count in 8 bits (noc_idle).
static void id_room(uint32_t id, uint32_t &issued, uint32_t writes) {
    if (issued + writes < 256u) {
        issued += writes;
        return;
    }
    while (!noc_idle(NOC1_BASE, id)) {
    }
    issued = writes;
}

static void land_room(Tails &t, uint32_t writes) {
    id_room(LAND_ID, t.land_writes, writes);
}

// The free transactions' count, and the first of them (TAIL_IDS if none).
static uint32_t free_tails(const Tails &t) {
    uint32_t free = 0;
    for (uint32_t i = 0; i < TAIL_IDS; ++i) {
        free += !(t.busy >> i & 1u);
    }
    return free;
}

static uint32_t first_free_tail(const Tails &t) {
    uint32_t i = 0;
    while (i < TAIL_IDS && t.busy >> i & 1u) {
        ++i;
    }
    return i;
}

// Writes the tail of each push whose payload is done.
static void write_tails(Tails &t) {
    for (uint32_t i = 0; i < TAIL_IDS; ++i) {
        if (!(t.busy >> i & 1u)) {
            continue;
        }
        noc_wait_accepted(NOC1_BASE, t.buf[i]);
        if (!noc_idle(NOC1_BASE, i + 1u)) {
            continue;
        }
        land_room(t, 1u);
        noc_write_reserved_tagged_to(NOC1_BASE, t.buf[i], t.coord[i], t.dst[i], t.src[i], TT_XFER_TAIL_BYTES, LAND_ID);
        t.busy &= ~(1u << i);
    }
}

// A stream's next entry, in the lists' copy in local data RAM, and the entries left.
template<typename Entry> struct Head {
    const Entry *entry;
    uint32_t left;
};

// A wave of a transfer (eth_abi.h): its index, what its tags add to the lists', and where its slots and landings lie
// past the lists'.
struct Wave {
    uint32_t index, offset, slot, land;
};

// Where the next TtXferEvent goes, `end` when the run is not traced or the region is full.
struct Trace {
    uint32_t at, end;
};

static void trace(Trace &t, uint32_t kind, uint32_t stream, uint32_t left) {
    if (t.at == t.end) {
        return;
    }
    PHYS_WR32(t.at, PHYS_RD32(WALL_CLOCK));
    PHYS_WR32(t.at + 4u, kind << 24 | stream << 16 | left);
    t.at += sizeof(TtXferEvent);
}

// A TX entry's tag and `ready` in wave `w`: a single producer's ready is its tag.
static uint32_t wave_tag(const TtXferTx &e, const Wave &w) {
    return tt_nonce_add(e.tag, w.offset);
}

static uint32_t wave_ready(const TtXferTx &e, const Wave &w) {
    return e.ready == e.tag ? wave_tag(e, w) : e.ready;
}

// Whether the stream's head in wave `w` is ready: its tail lines hold its `ready` and its tag.
static bool head_ready(const Head<TtXferTx> &h, const Wave &w) {
    const TtXferTx &e = *h.entry;
    const uint32_t tail = e.src + w.slot + e.bytes - TT_XFER_TAIL_BYTES;
    return PHYS_RD32(tail) == wave_ready(e, w) && PHYS_RD32(tail + 16u) == wave_tag(e, w);
}

// A long piece's payload to `addr` on `coord` under a free transaction, its tail to follow.
static void write_split(Tails &t, uint32_t buf, uint32_t coord, uint32_t addr, const TtXferRx &e) {
    const uint32_t i = first_free_tail(t);
    noc_write_reserved_tagged_to(NOC1_BASE, buf, coord, addr, e.slot, e.bytes, i + 1u);
    t.busy |= 1u << i;
    t.buf[i] = buf;
    t.coord[i] = coord;
    t.dst[i] = addr + e.bytes;
    t.src[i] = e.slot + e.bytes;
}

// Pushes a long piece, and lands it if its worker watches its tail, unless too few transactions are free.
static __attribute__((noinline)) bool receive_split(const TtXferRx &e, Tails &t) {
    const bool watched = e.land_coord != TT_XFER_NONE && e.land_bytes > e.bytes;
    uint32_t writes = watched;
    for (uint32_t p = 0; p < TT_XFER_PUSHES; ++p) {
        writes += e.push_coord[p] != TT_XFER_NONE;
    }
    if (free_tails(t) < writes) {
        return false;
    }
    for (uint32_t p = 0; p < TT_XFER_PUSHES; ++p) {
        if (e.push_coord[p] != TT_XFER_NONE) {
            write_split(t, push_buf[p], tt_xfer_push_tile(e.push_coord[p]), e.push_addr[p], e);
        }
    }
    if (watched) {
        write_split(t, LAND_BUF, e.land_coord, e.land_addr, e);
    } else if (e.land_coord != TT_XFER_NONE) {
        land_room(t, 1u);
        noc_write_reserved_tagged_to(NOC1_BASE, LAND_BUF, e.land_coord, e.land_addr, e.slot, e.land_bytes, LAND_ID);
    }
    return true;
}

// Stream s's waves in a credit or sent line's packed word (eth_abi.h).
static uint32_t stream_waves(uint32_t packed, uint32_t s) {
    return packed >> 8u * s & 0xFFu;
}

// The waves push `push`'s stream has sent of the transfer of `nonce` (its end's sent line here, eth_abi.h).
static uint32_t sent_by(uint32_t push, uint32_t nonce) {
    const uint32_t channel = (tt_xfer_push_tile(push) & 63u) - 20u;
    return stream_waves(read_line(TT_XFER_SENT_ADDR(channel), nonce), tt_xfer_push_stream(push));
}

// RX entry `l` in wave `w`.
static TtXferRx wave_rx(const TtXferRx &l, const Wave &w) {
    TtXferRx e = l;
    e.slot += w.slot;
    e.tag = tt_nonce_add(l.tag, w.offset);
    e.land_addr += e.land_coord == TT_XFER_NONE ? 0u : w.land;
    for (uint32_t p = 0; p < TT_XFER_PUSHES; ++p) {
        e.push_addr[p] += e.push_coord[p] == TT_XFER_NONE ? 0u : w.slot;
    }
    return e;
}

// Whether each stream `e` pushes to has sent the wave `sets` before `w`, whose slots `w` takes.
static bool pushes_free(const TtXferRx &e, const Wave &w, uint32_t sets, uint32_t nonce) {
    for (uint32_t p = 0; p < TT_XFER_PUSHES && w.index >= sets; ++p) {
        if (e.push_coord[p] != TT_XFER_NONE && sent_by(e.push_coord[p], nonce) + sets <= w.index) {
            return false;
        }
    }
    return true;
}

// Lands and pushes the stream's head of wave `w` if its last tail line holds its tag, its pushes' slots are free and a
// long piece's pushes have their transactions.
static bool receive_next(Head<TtXferRx> &h, Tails &t, const Wave &w, uint32_t sets, uint32_t nonce) {
    if (!h.left) {
        return false;
    }
    const TtXferRx e = wave_rx(*h.entry, w);
    if (PHYS_RD32(e.slot + e.bytes + 16u) != e.tag || !pushes_free(e, w, sets, nonce)) {
        return false;
    }
    if (e.bytes + TT_XFER_TAIL_BYTES > NOC_PACKET_BYTES) {
        if (!receive_split(e, t)) {
            return false;
        }
    } else {
        land_room(t, TT_XFER_PUSHES + 1u);
        for (uint32_t p = 0; p < TT_XFER_PUSHES; ++p) {
            if (e.push_coord[p] != TT_XFER_NONE) {
                noc_write_reserved_tagged_to(NOC1_BASE, push_buf[p], tt_xfer_push_tile(e.push_coord[p]), e.push_addr[p],
                                             e.slot, e.bytes + TT_XFER_TAIL_BYTES, LAND_ID);
            }
        }
        if (e.land_coord != TT_XFER_NONE) {
            noc_write_reserved_tagged_to(NOC1_BASE, LAND_BUF, e.land_coord, e.land_addr, e.slot, e.land_bytes, LAND_ID);
        }
    }
    ++h.entry;
    --h.left;
    return true;
}

// The result of transfer `run` and the line telling the peer this end is done with it, the track's `line`th; a later
// round keeps the first's start.
static void finish_transfer(const Lines &lines, uint32_t run, uint32_t line, uint32_t nonce, uint32_t hello,
                            const TtEthBenchResult &r, uint32_t round) {
    volatile TtEthBenchResult &result = *(volatile TtEthBenchResult *)TT_XFER_RESULT_ADDR(run);
    result.sent = (round ? result.sent : 0u) + r.sent;
    result.received = (round ? result.received : 0u) + r.received;
    result.start = round ? result.start : r.start;
    result.end = r.end;
    result.error = r.error;
    FENCE();
    result.nonce = nonce;
    while (txq_busy(LINE_TXQ)) {
    }
    send_line(LINE_TXQ, lines.stage, lines.hello, line + 2u, hello);
}

// Writes {waves, nonce}, the streams' packed, to this end's sent line (eth_abi.h), here and on each end of the chip in
// `notify`.
static void post_sent(uint32_t waves, uint32_t nonce, uint32_t channel, uint32_t notify, Tails &t) {
    constexpr uint32_t stage = TT_ETH_STAGE_ADDR + 32u;
    const uint32_t line = TT_XFER_SENT_ADDR(channel);
    PHYS_WR32(line, waves);
    PHYS_WR32(line + 4u, nonce);
    noc_wait_accepted(NOC1_BASE, LAND_BUF);
    stage_line(stage, waves, nonce, 0u, 0u);
    for (uint32_t c = 0; c < TT_A2A_CHANNELS; ++c) {
        if (notify >> c & 1u) {
            land_room(t, 1u);
            noc_write_reserved_tagged_to(NOC1_BASE, LAND_BUF, eth_coord(c), line, stage, 16u, LAND_ID);
        }
    }
}

// Re-presents a stream's own pieces for wave `w`, payload unchanged (TtXferConfig refeed).
static void refeed(const Head<TtXferTx> &h, const Wave &w) {
    for (uint32_t i = 0; i < h.left; ++i) {
        const TtXferTx &e = h.entry[i];
        const uint32_t tail = e.src + w.slot + e.bytes - TT_XFER_TAIL_BYTES;
        PHYS_WR32(tail + 16u, wave_tag(e, w));
        PHYS_WR32(tail, wave_ready(e, w));
    }
}

// The streams' waves in a credit or sent line's packed word.
static uint32_t pack_waves(const uint32_t *waves) {
    uint32_t packed = 0;
    for (uint32_t s = 0; s < TT_XFER_STREAMS; ++s) {
        packed |= waves[s] << 8u * s;
    }
    return packed;
}

// A routed track's landings and pushes alternate between two transactions past the tails' (credits); its lines take
// a third, so that no track waits on another's writes. Track t's three follow track t - 1's.
struct RouteIds {
    uint32_t epoch[2], line;
};
static constexpr RouteIds route_ids(uint32_t track) {
    const uint32_t first = TAIL_IDS + 1u + (track - 1u) * 3u;
    return {{first, first + 1u}, first + 2u};
}
// A tree row's branch before its last goes under its own transaction, waited for at once, so tracks share it.
#define BRANCH_ID 15u
static_assert(route_ids(TT_XFER_TRACKS - 1u).line < BRANCH_ID);

// A routed transfer's ring (eth_abi.h, TtRouteConfig): its next slot, its bounds, and the pieces through it.
struct Ring {
    uint32_t at, base, end, count;
};

static Ring ring_of(uint32_t base, uint32_t slots, uint32_t slot_bytes) {
    return {base, base, base + slots * slot_bytes, 0u};
}

static void ring_step(Ring &r, uint32_t slot_bytes) {
    ++r.count;
    r.at = r.at + slot_bytes == r.end ? r.base : r.at + slot_bytes;
}

// A count of up to 32 bits that `seen` gives the low 16 of, `count` being at most 65535 past it.
static uint32_t widen(uint32_t count, uint32_t seen) {
    return count - uint16_t(count - seen);
}

// A reserved initiator (noc_reserve_sized_writes) and its fields as last set, so that a write sets only those that
// change: each costs a register store. The static track's writes set them too, so a yield forgets them.
struct RouteBuf {
    uint32_t buf, coord, bytes, id;
};

static void forget(RouteBuf &b) {
    b.coord = TT_XFER_NONE;
    b.bytes = TT_XFER_NONE;
    b.id = TT_XFER_NONE;
}

static void route_write(RouteBuf &b, uint32_t coord, uint32_t dst, uint32_t src, uint32_t bytes, uint32_t id) {
    noc_wait_accepted(NOC1_BASE, b.buf);
    if (b.coord != coord) {
        noc_wr(NOC1_BASE, b.buf, NOC_RET_ADDR_HI, coord);
        b.coord = coord;
    }
    if (b.bytes != bytes) {
        noc_wr(NOC1_BASE, b.buf, NOC_AT_LEN_BE, bytes);
        b.bytes = bytes;
    }
    if (b.id != id) {
        noc_wr(NOC1_BASE, b.buf, NOC_PACKET_TAG, id << 10);
        b.id = id;
    }
    noc_wr(NOC1_BASE, b.buf, NOC_TARG_ADDR_LO, src);
    noc_wr(NOC1_BASE, b.buf, NOC_RET_ADDR_LO, dst);
    noc_wr(NOC1_BASE, b.buf, NOC_CMD_CTRL, 1u);
}

// Writes the 16-byte line {w0, w1, w2, w3} staged at `stage` to `addr` on `coord`, once the stage's write before has
// left it, under transaction `id` (`issued` since it was last seen idle).
static void route_line(uint32_t id, uint32_t &issued, RouteBuf &b, uint32_t stage, uint32_t coord, uint32_t addr,
                       uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3) {
    noc_wait_accepted(NOC1_BASE, b.buf);
    stage_line(stage, w0, w1, w2, w3);
    id_room(id, issued, 1u);
    route_write(b, coord, addr, stage, 16u, id);
}

// Renumbers both tag words of the piece tail at `tail`, for a NoC write to read next (stage_line): the two lines may
// be processed in either order, so each is read back.
static void retag(uint32_t tail, uint32_t tag) {
    PHYS_WR32(tail, tag);
    PHYS_WR32(tail + 16u, tag);
    const uint32_t first = PHYS_RD32(tail), second = PHYS_RD32(tail + 16u);
    __asm__ volatile("" : : "r"(first), "r"(second));
    FENCE();
}

// A tree row's tail renumbered as retag does, its dests cut to a branch's.
static void retag_tree(uint32_t tail, uint32_t tag, uint32_t dests) {
    PHYS_WR32(tail + __builtin_offsetof(TtRouteTail, dests), dests);
    retag(tail, tag);
}

// Stages a marker's tail {tag, 0, 0, 0, tag, kind, 0, 0} at `stage`, once its write before has left it.
static void stage_mark(const RouteBuf &b, uint32_t stage, uint32_t tag, uint32_t kind) {
    noc_wait_accepted(NOC1_BASE, b.buf);
    stage_line(stage + 16u, tag, kind, 0u, 0u);
    stage_line(stage, tag, 0u, 0u, 0u);
}

// Each ring's pieces, the low 8 bits of each, for a host that finds the run stuck.
static uint32_t pack_counts(const Ring *rings) {
    uint32_t packed = 0;
    for (uint32_t s = 0; s < TT_ROUTE_STREAMS; ++s) {
        packed |= (rings[s].count & 0xFFu) << 8u * s;
    }
    return packed;
}

// Transfer `run`, routed (eth_abi.h, TtRouteConfig `c`) on track `track`, its tags `nonce` on, from `start`. A pass
// costs its L1 and register accesses, 10 to 15 cycles each under the links' traffic, so a piece takes as few as it
// can, and a push's freed line or the landing's credit is read only when its ring looks full.
static TtEthBenchResult run_routed(uint32_t track, uint32_t run, const TtRouteConfig &c, uint32_t nonce,
                                   uint32_t start) {
    const RouteIds ids = route_ids(track);
    const uint32_t credit_line = TT_ROUTE_CREDIT_ADDR(track), land_line = TT_ROUTE_LAND_CREDIT_ADDR(track);
    const uint32_t slots = c.slots, slot_bytes = c.slot_bytes, row_bytes = c.row_bytes,
                   piece = row_bytes + TT_XFER_TAIL_BYTES, waves = c.waves;
    const uint32_t credit_stage = c.stage, freed_stage = credit_stage + 16u;
    const uint32_t mark_stage = freed_stage + TT_ROUTE_STREAMS * 16u;
    const uint32_t batch = slots > 1u ? slots / 2u : 1u;
    Ring tx[TT_ROUTE_STREAMS], rx[TT_ROUTE_STREAMS], push[TT_ROUTE_PUSHES];
    Ring land = ring_of(c.land_addr, c.land_slots, slot_bytes);
    // taken[s]: the peer's pieces taken of TX stream s, as last read; posted[s]: its slots freed to its feeder.
    // credited[s] and scrub[s]: RX stream s's pieces credited to the peer, and the slot of the first of those not.
    // branch[s]: the dests RX stream s's head tree row has still to go to, 0 before it starts.
    uint32_t tx_marks[TT_ROUTE_STREAMS], rx_marks[TT_ROUTE_STREAMS], taken[TT_ROUTE_STREAMS], posted[TT_ROUTE_STREAMS],
        credited[TT_ROUTE_STREAMS], scrub[TT_ROUTE_STREAMS], closed[TT_ROUTE_STREAMS], branch[TT_ROUTE_STREAMS];
    for (uint32_t s = 0; s < TT_ROUTE_STREAMS; ++s) {
        tx[s] = ring_of(c.tx[s].ring, slots, slot_bytes);
        rx[s] = ring_of(c.rx_ring[s], slots, slot_bytes);
        tx_marks[s] = s < c.tx_streams ? 0u : waves;
        rx_marks[s] = s < c.rx_streams ? 0u : waves;
        taken[s] = 0u;
        posted[s] = 0u;
        credited[s] = 0u;
        scrub[s] = c.rx_ring[s];
        closed[s] = 0u;
        branch[s] = 0u;
    }
    // freed[p]: push p's slots freed, as last read; land_taken: the consumer's landings taken, as last read.
    uint32_t freed[TT_ROUTE_PUSHES], land_taken = 0;
    for (uint32_t p = 0; p < TT_ROUTE_PUSHES; ++p) {
        push[p] = ring_of(c.push[p].ring, c.push[p].slots, slot_bytes);
        freed[p] = 0u;
    }
    volatile TtEthBenchResult &progress = *(volatile TtEthBenchResult *)TT_XFER_RESULT_ADDR(run);
    uint32_t line_writes = 0, branch_writes = 0;
    RouteBuf land_buf{LAND_BUF, TT_XFER_NONE, TT_XFER_NONE, TT_XFER_NONE}, push_bufs[TT_ROUTE_PUSHES];
    for (uint32_t p = 0; p < TT_ROUTE_PUSHES; ++p) {
        push_bufs[p] = {push_buf[p], TT_XFER_NONE, TT_XFER_NONE, TT_XFER_NONE};
    }
    // The TX stream whose head is looked at first.
    uint32_t next = 0, forwarded = 0, error = TT_ROUTE_ERROR_NONE;
    // The transaction the landings and pushes go under, the one closed for a credit (TT_XFER_NONE for none) covering
    // each RX stream's pieces up to closed[s], and the pieces taken since the last closed.
    uint32_t epoch = ids.epoch[0], closing = TT_XFER_NONE, open = 0;
    const auto push_room = [&](uint32_t p) {
        if (push[p].count - freed[p] >= c.push[p].slots) {
            freed[p] = read_line(c.push[p].freed_line, nonce);
        }
        return push[p].count - freed[p] < c.push[p].slots;
    };
    const auto landing_room = [&]() {
        if (land.count - land_taken >= c.land_slots) {
            land_taken = read_line(land_line, nonce);
        }
        return land.count - land_taken < c.land_slots;
    };
    // The indexed landing's credit counts the waves whose places are free again (land_taken unused by a ring).
    const auto places_free = [&](uint32_t wave) {
        if (wave - land_taken >= c.land_sets) {
            land_taken = read_line(land_line, nonce);
        }
        return wave - land_taken < c.land_sets;
    };
    // RX stream s's head tree row at `slot` to each push whose subtree holds some of its dests, then the landing, in
    // turn: each copy renumbers the tail, so a branch's write has read the slot out before the next. False while a
    // branch waits for room or on an error. Out of line, which keeps the loop's code small.
    const auto send_tree = [&](uint32_t s, uint32_t slot, uint32_t lane) __attribute__((noinline)) {
        const uint32_t tail = slot + row_bytes;
        while (branch[s]) {
            uint32_t p = 0;
            while (p < c.pushes && !(branch[s] & c.subtree[p][lane])) {
                ++p;
            }
            const uint32_t dests = p < c.pushes ? branch[s] & c.subtree[p][lane] : branch[s];
            if (p == c.pushes && (dests != 1u << c.chip || !c.land_slots)) {
                error = TT_ROUTE_ERROR_ROUTE;
                return false;
            }
            if (p < c.pushes ? !push_room(p) : !landing_room()) {
                return false;
            }
            const bool last = dests == branch[s];
            RouteBuf &b = p < c.pushes ? push_bufs[p] : land_buf;
            Ring &to = p < c.pushes ? push[p] : land;
            retag_tree(tail, tt_nonce_add(nonce, to.count), dests);
            if (!last) {
                id_room(BRANCH_ID, branch_writes, 1u);
            }
            route_write(b, p < c.pushes ? c.push[p].coord : c.land_coord, to.at, slot, piece, last ? epoch : BRANCH_ID);
            ring_step(to, slot_bytes);
            branch[s] &= ~dests;
            if (!last) {
                noc_wait_accepted(NOC1_BASE, b.buf);
                while (!noc_writes_sent(NOC1_BASE, BRANCH_ID)) {
                }
            }
        }
        return true;
    };
    for (;;) {
        if (yield()) {
            forget(land_buf);
            for (RouteBuf &b : push_bufs) {
                forget(b);
            }
        }
        // The RX queue and other ends' writes land in L1 behind the L0 data cache (erisc.h, poll_word).
        FENCE();
        bool moved = false;
        // A TX slot is free again once the peer has taken its piece: the TX queue may read a piece out again to resend
        // it, and tells nothing of when it is done (EthernetTxRx.md). Every freed slot goes to the feeder as the
        // peer's credit brings it: a slot held back could be the one a feeder's marker waits for while the peer holds
        // the stream at its own.
        if (PHYS_RD32(credit_line + 4u) == nonce) {
            const uint32_t low = PHYS_RD32(credit_line), high = PHYS_RD32(credit_line + 8u);
            const uint32_t packed[TT_ROUTE_STREAMS] = {low & 0xFFFFu, low >> 16, high & 0xFFFFu, high >> 16};
            for (uint32_t s = 0; s < c.tx_streams; ++s) {
                taken[s] = widen(tx[s].count, packed[s]);
                if (taken[s] != posted[s]) {
                    route_line(ids.line, line_writes, land_buf, freed_stage + s * 16u, c.tx[s].freed_coord,
                               c.tx[s].freed_addr, taken[s], nonce, 0u, 0u);
                    posted[s] = taken[s];
                }
            }
        }
        // The TX streams' ready heads in turn, while the TX queue takes them. A feeder's write lands the tail's two
        // lines in either order (tt-isa-documentation NoC/Ordering.md), so both hold the tag.
        while (!txq_busy(DATA_TXQ)) {
            uint32_t pick = TT_ROUTE_STREAMS;
            for (uint32_t i = 0; i < c.tx_streams && pick == TT_ROUTE_STREAMS; ++i) {
                const uint32_t s = next + i < c.tx_streams ? next + i : next + i - c.tx_streams;
                const uint32_t tail = tx[s].at + row_bytes, tag = tt_nonce_add(nonce, tx[s].count);
                if (tx_marks[s] < waves && tx[s].count - taken[s] < slots && PHYS_RD32(tail + 16u) == tag &&
                    PHYS_RD32(tail) == tag) {
                    pick = s;
                }
            }
            if (pick == TT_ROUTE_STREAMS) {
                break;
            }
            next = pick + 1u == c.tx_streams ? 0u : pick + 1u;
            const uint32_t slot = tx[pick].at, peer = c.tx[pick].peer_ring + (slot - tx[pick].base);
            if ((PHYS_RD32(slot + row_bytes + 20u) & 0xFFu) == TT_ROUTE_KIND_MARK) {
                eth_send_free(DATA_TXQ, slot + row_bytes, peer + row_bytes, TT_XFER_TAIL_BYTES);
                ++tx_marks[pick];
            } else {
                eth_send_free(DATA_TXQ, slot, peer, piece);
            }
            ring_step(tx[pick], slot_bytes);
            moved = true;
        }
        // Each RX stream's landed heads, in order, each landed or pushed on while its target has room. Past a ring of
        // pieces since its credit, the next slot is one not yet credited, its tail renumbered.
        for (uint32_t s = 0; s < c.rx_streams && error == TT_ROUTE_ERROR_NONE; ++s) {
            while (rx_marks[s] < waves && rx_marks[s] == forwarded && rx[s].count - credited[s] < slots) {
                const uint32_t slot = rx[s].at, tail = slot + row_bytes;
                if (!branch[s] && PHYS_RD32(tail + 16u) != tt_nonce_add(nonce, rx[s].count)) {
                    break;
                }
                const uint32_t route = PHYS_RD32(tail + 4u), kind = PHYS_RD32(tail + 20u);
                const uint32_t dest = route & 0xFFu, lane = route >> 8 & 1u;
                if ((kind & 0xFFu) == TT_ROUTE_KIND_MARK) {
                    ++rx_marks[s];
                } else if (route & TT_ROUTE_TREE) {
                    if (!branch[s]) {
                        branch[s] = PHYS_RD32(tail + __builtin_offsetof(TtRouteTail, dests));
                        if (!branch[s]) {
                            error = TT_ROUTE_ERROR_ROUTE;
                            break;
                        }
                    }
                    if (!send_tree(s, slot, lane)) {
                        break;
                    }
                } else if (dest == c.chip && c.land_slots) {
                    if (!landing_room()) {
                        break;
                    }
                    retag(tail, tt_nonce_add(nonce, land.count));
                    route_write(land_buf, c.land_coord, land.at, slot, piece, epoch);
                    ring_step(land, slot_bytes);
                } else if (dest == c.chip) {
                    if (!places_free(kind >> 8)) {
                        break;
                    }
                    retag(tail, tt_nonce_add(nonce, kind >> 8));
                    route_write(land_buf, c.land_coord, c.land_addr + PHYS_RD32(tail + 12u), slot, piece, epoch);
                } else {
                    const uint32_t p = c.route[dest][lane];
                    if (p >= c.pushes) {
                        error = TT_ROUTE_ERROR_ROUTE;
                        break;
                    }
                    if (!push_room(p)) {
                        break;
                    }
                    retag(tail, tt_nonce_add(nonce, push[p].count));
                    route_write(push_bufs[p], c.push[p].coord, push[p].at, slot, piece, epoch);
                    ring_step(push[p], slot_bytes);
                }
                ring_step(rx[s], slot_bytes);
                ++open;
                moved = true;
            }
        }
        // Wave `forwarded`'s marker on into each push and the landing, once every RX stream has given it.
        bool marked = forwarded < waves;
        for (uint32_t s = 0; s < c.rx_streams; ++s) {
            marked = marked && rx_marks[s] > forwarded;
        }
        for (uint32_t p = 0; p < c.pushes && marked; ++p) {
            marked = push_room(p);
        }
        marked = marked && (!c.land_slots || landing_room());
        if (marked) {
            const uint32_t kind = TT_ROUTE_KIND_MARK | forwarded << 8;
            for (uint32_t p = 0; p < c.pushes; ++p) {
                const uint32_t stage = mark_stage + p * TT_XFER_TAIL_BYTES;
                stage_mark(push_bufs[p], stage, tt_nonce_add(nonce, push[p].count), kind);
                route_write(push_bufs[p], c.push[p].coord, push[p].at + row_bytes, stage, TT_XFER_TAIL_BYTES, epoch);
                ring_step(push[p], slot_bytes);
            }
            if (c.land_slots) {
                const uint32_t stage = mark_stage + TT_ROUTE_PUSHES * TT_XFER_TAIL_BYTES;
                stage_mark(land_buf, stage, tt_nonce_add(nonce, land.count), kind);
                route_write(land_buf, c.land_coord, land.at + row_bytes, stage, TT_XFER_TAIL_BYTES, epoch);
                ring_step(land, slot_bytes);
            }
            ++forwarded;
            moved = true;
        }
        // The peer's credit for the slots taken, once their landings and pushes have left them: the writes since the
        // last credit close under their transaction, new ones go under the other, and the closed one's pieces are
        // credited once its writes have read them out.
        if (closing != TT_XFER_NONE && noc_writes_sent(NOC1_BASE, closing)) {
            while (txq_busy(LINE_TXQ)) {
            }
            // A slot's tail renumbered for a landing or push could pass for a later piece of its own stream.
            for (uint32_t s = 0; s < c.rx_streams; ++s) {
                for (; credited[s] != closed[s]; ++credited[s]) {
                    PHYS_WR32(scrub[s] + row_bytes + 16u, 0u);
                    scrub[s] = scrub[s] + slot_bytes == rx[s].end ? rx[s].base : scrub[s] + slot_bytes;
                }
            }
            const uint32_t low = (credited[0] & 0xFFFFu) | credited[1] << 16;
            const uint32_t high = (credited[2] & 0xFFFFu) | credited[3] << 16;
            stage_line(credit_stage, low, nonce, high, 0u);
            eth_send(LINE_TXQ, credit_stage, credit_line, 16u);
            closing = TT_XFER_NONE;
        }
        if (closing == TT_XFER_NONE && open && (open >= batch || !moved)) {
            for (uint32_t s = 0; s < TT_ROUTE_STREAMS; ++s) {
                closed[s] = rx[s].count;
            }
            // Reading back the initiators' NOC_CMD_CTRL orders the counter reads after the epoch's last write
            // (tt-isa-documentation NoC/Counters.md).
            noc_wait_accepted(NOC1_BASE, LAND_BUF);
            for (uint32_t p = 0; p < c.pushes; ++p) {
                noc_wait_accepted(NOC1_BASE, push_buf[p]);
            }
            closing = epoch;
            epoch = epoch == ids.epoch[0] ? ids.epoch[1] : ids.epoch[0];
            open = 0;
        }
        if (moved) {
            progress.sent = pack_counts(tx);
            progress.received = pack_counts(rx);
            continue;
        }
        bool done = forwarded == waves && closing == TT_XFER_NONE;
        for (uint32_t s = 0; s < TT_ROUTE_STREAMS; ++s) {
            done = done && tx_marks[s] == waves && rx_marks[s] == waves;
        }
        const bool idle = done && noc_idle(NOC1_BASE, ids.line) && noc_idle(NOC1_BASE, ids.epoch[0]) &&
                          noc_idle(NOC1_BASE, ids.epoch[1]) && noc_idle(NOC1_BASE, BRANCH_ID);
        if (error != TT_ROUTE_ERROR_NONE || idle) {
            break;
        }
    }
    const uint32_t end = PHYS_RD32(WALL_CLOCK);
    while (txq_busy(DATA_TXQ)) {
    }
    TtEthBenchResult result{};
    for (uint32_t s = 0; s < TT_ROUTE_STREAMS; ++s) {
        result.sent += tx[s].count;
        result.received += rx[s].count;
    }
    result.start = start;
    result.end = end;
    result.error = error;
    return result;
}

// Transfer `run`'s start once it is posted, then cleared for the next layer's (eth_abi.h); 0 for a transfer that
// leaves this end out, once its result and line are done.
static uint32_t take_start(const Lines &lines, uint32_t run, uint32_t line, uint32_t nonce, uint32_t hello) {
    volatile TtXferConfig &posted = *(volatile TtXferConfig *)TT_XFER_CONFIG_ADDR(run);
    if (posted.idle) {
        wait_hello(lines, line, hello);
        finish_transfer(lines, run, line, nonce, hello, TtEthBenchResult{}, 0u);
        return 0u;
    }
    uint32_t start = posted.start;
    for (; !start; start = posted.start) {
        FENCE();
        yield();
    }
    posted.start = 0u;
    return start;
}

// Routed transfer `run` (eth_abi.h), routed track `track`'s `line`th, of the layer whose tags are the config's plus
// `offset`, as run_transfer.
static __attribute__((noinline)) void run_routed_transfer(uint32_t track, uint32_t run, uint32_t line, uint32_t offset,
                                                          uint32_t hello) {
    const Lines &lines = track_lines[track];
    const uint32_t nonce = tt_nonce_add(((const volatile TtXferConfig *)TT_XFER_CONFIG_ADDR(run))->nonce, offset);
    const uint32_t posted = take_start(lines, run, line, nonce, hello);
    if (!posted) {
        return;
    }
    TtRouteConfig c;
    for (uint32_t i = 0; i < sizeof(TtRouteConfig) / 4u; ++i) {
        ((volatile uint32_t *)&c)[i] = PHYS_RD32(TT_XFER_LIST_ADDR(run) + i * 4u);
    }
    const uint32_t start = wait_until(posted);
    // The peer is done with the routed transfer before, whose rings this one shares.
    wait_hello(lines, line, hello);
    finish_transfer(lines, run, line, nonce, hello, run_routed(track, run, c, nonce, start), 0u);
}

// Round `round` of static transfer `run` (eth_abi.h), the static track's `line`th, of the layer whose tags are the
// lists' plus `offset`: its config and lists once its start is posted, then every piece once the peer is done with the
// one before, then its result and a line telling the peer so. `hello` is the nonce of the lines. Returns the
// transfer's rounds.
static __attribute__((noinline)) uint32_t run_transfer(uint32_t run, uint32_t line, uint32_t offset, uint32_t hello,
                                                       uint32_t round) {
    const Lines &lines = track_lines[0];
    const uint32_t nonce = tt_nonce_add(((const volatile TtXferConfig *)TT_XFER_CONFIG_ADDR(run))->nonce, offset);
    const uint32_t posted = take_start(lines, run, line, nonce, hello);
    if (!posted) {
        return 1u;
    }
    // The config never changes in a launch but for its start.
    TtXferConfig config;
    for (uint32_t i = 0; i < sizeof(TtXferConfig) / 4u; ++i) {
        ((volatile uint32_t *)&config)[i] = ((const volatile uint32_t *)TT_XFER_CONFIG_ADDR(run))[i];
    }
    const uint32_t rounds = config.rounds ? config.rounds : 1u;
    const uint32_t streams = config.tx_streams, rx_streams = config.rx_streams, list_addr = TT_XFER_LIST_ADDR(run);
    uint32_t lists[TT_XFER_LIST_BYTES / 4u];
    for (uint32_t i = 0; i < TT_XFER_LIST_BYTES / 4u; ++i) {
        ((volatile uint32_t *)lists)[i] = PHYS_RD32(list_addr + i * 4u);
    }
    const auto local_list = [&](uint32_t addr) { return (uint8_t *)lists + (addr - list_addr); };
    Head<TtXferTx> tx[TT_XFER_STREAMS];
    Head<TtXferRx> rx[TT_XFER_STREAMS];
    uint32_t sends = 0, receives = 0;
    for (uint32_t s = 0; s < TT_XFER_STREAMS; ++s) {
        tx[s] = {(const TtXferTx *)local_list(config.tx_list[s]), s < config.tx_streams ? config.tx_count[s] : 0u};
        rx[s] = {(const TtXferRx *)local_list(config.rx_list[s]), s < config.rx_streams ? config.rx_count[s] : 0u};
        sends += tx[s].left;
        receives += rx[s].left;
    }
    // The layer's and round's tags; a counted piece's `ready` is its producers' count.
    offset += round * config.round_step;
    for (uint32_t s = 0; s < TT_XFER_STREAMS; ++s) {
        TtXferTx *t = (TtXferTx *)tx[s].entry;
        for (uint32_t i = 0; i < tx[s].left; ++i) {
            t[i].ready = t[i].ready == t[i].tag ? tt_nonce_add(t[i].ready, offset) : t[i].ready;
            t[i].tag = tt_nonce_add(t[i].tag, offset);
        }
        TtXferRx *r = (TtXferRx *)rx[s].entry;
        for (uint32_t i = 0; i < rx[s].left; ++i) {
            r[i].tag = tt_nonce_add(r[i].tag, offset);
        }
    }
    const uint32_t start = wait_until(posted);
    // The peer is done with the transfer before, whose slots this one may share (eth_abi.h).
    wait_hello(lines, line, hello);
    const volatile TtXferTrace &asked = *(const volatile TtXferTrace *)TT_XFER_TRACE_ADDR;
    constexpr uint32_t events = TT_XFER_TRACE_ADDR + sizeof(TtXferTrace);
    // A later round's events follow the rounds' before.
    const uint32_t first = events + (round ? asked.count : 0u) * sizeof(TtXferEvent);
    Trace t{first, asked.run == run ? TT_XFER_TRACE_END : first};
    const uint32_t waves = config.waves, sets = config.slot_sets;
    const uint32_t channel = (noc_local_coord(NOC1_BASE) & 63u) - 20u;
    const auto wave = [&](uint32_t i) {
        return Wave{i, i * config.wave_step, i % sets * config.slot_stride, i % 2u * config.land_parity};
    };
    // The wave after `w`, without wave()'s divide.
    const uint32_t span = sets * config.slot_stride;
    const auto next = [&](const Wave &w) {
        const uint32_t slot = w.slot + config.slot_stride;
        return Wave{w.index + 1u, w.offset + config.wave_step, slot == span ? 0u : slot,
                    w.land ? 0u : config.land_parity};
    };
    // Each stream's lists, the wave it is on, the waves whose TX slots it has freed (its peer's credit shows them
    // landed) and the waves it has credited the peer; a stream with no pieces is done with every wave. One wave runs
    // without credits. `open` counts the cursors short of the last wave.
    const uint32_t credits_from = waves > 1u ? 0u : waves, credit_every = (sets + 1u) / 2u;
    Head<TtXferTx> tx_first[TT_XFER_STREAMS];
    Head<TtXferRx> rx_first[TT_XFER_STREAMS];
    Wave tx_at[TT_XFER_STREAMS], rx_at[TT_XFER_STREAMS];
    uint32_t tx_wave[TT_XFER_STREAMS], rx_wave[TT_XFER_STREAMS], freed[TT_XFER_STREAMS], credited[TT_XFER_STREAMS];
    uint32_t open = 0;
    for (uint32_t s = 0; s < TT_XFER_STREAMS; ++s) {
        tx_first[s] = tx[s];
        rx_first[s] = rx[s];
        tx_at[s] = wave(0u);
        rx_at[s] = wave(0u);
        tx_wave[s] = tx[s].left ? 0u : waves;
        rx_wave[s] = rx[s].left ? 0u : waves;
        freed[s] = tx[s].left ? credits_from : waves;
        credited[s] = rx[s].left ? credits_from : waves;
        open += (tx_wave[s] < waves) + (rx_wave[s] < waves) + (freed[s] < waves) + (credited[s] < waves);
    }
    const auto step = [&](uint32_t &cursor) { open -= ++cursor == waves; };
    // The result shows each stream's waves sent, freed, landed and credited while the run is in progress.
    volatile TtEthBenchResult &progress = *(volatile TtEthBenchResult *)TT_XFER_RESULT_ADDR(run);
    progress.sent = pack_waves(tx_wave);
    progress.credit = pack_waves(freed);
    progress.received = pack_waves(rx_wave);
    progress.credited = pack_waves(credited);
    Tails tails;
    tails.busy = 0u;
    tails.land_writes = 0u;
    for (; open || tails.busy; yield()) {
        // The RX queue and other ends' pushes land in L1 behind the L0 data cache (erisc.h, poll_word).
        FENCE();
        // The TX queue reads a piece after its command is done, so a stream's TX slots of a wave are free once the
        // peer has landed it: the wave `sets` on takes them. One wave runs without credits.
        const uint32_t credit = waves > 1u ? read_line(TT_ETH_CREDIT_ADDR, nonce) : ~0u;
        bool freeing = false;
        for (uint32_t s = 0; s < streams; ++s) {
            for (; freed[s] < tx_wave[s] && freed[s] < stream_waves(credit, s); step(freed[s])) {
                if (config.refeed && config.own_streams >> s & 1u && freed[s] + sets < waves) {
                    refeed(tx_first[s], wave(freed[s] + sets));
                }
                freeing = true;
            }
        }
        if (freeing) {
            post_sent(pack_waves(freed), nonce, channel, config.sent_notify, tails);
            progress.credit = pack_waves(freed);
        }
        // The oldest wave's ready head first, so that relayed pieces do not queue behind later waves' own ones.
        while (!txq_busy(DATA_TXQ)) {
            uint32_t pick = TT_XFER_STREAMS;
            for (uint32_t s = 0; s < streams; ++s) {
                const bool sendable = tx_wave[s] < waves && tx_wave[s] < stream_waves(credit, s) + sets;
                if (sendable && (pick == TT_XFER_STREAMS || tx_wave[s] < tx_wave[pick]) &&
                    head_ready(tx[s], tx_at[s])) {
                    pick = s;
                }
            }
            if (pick == TT_XFER_STREAMS) {
                break;
            }
            const Wave &w = tx_at[pick];
            const TtXferTx &e = *tx[pick].entry;
            eth_send(DATA_TXQ, e.src + w.slot, e.dst + w.slot, e.bytes);
            ++tx[pick].entry;
            --tx[pick].left;
            trace(t, TT_XFER_EVENT_SEND, pick, tx[pick].left);
            if (!tx[pick].left) {
                step(tx_wave[pick]);
                tx_at[pick] = next(tx_at[pick]);
                tx[pick] = tx_wave[pick] < waves ? tx_first[pick] : tx[pick];
                progress.sent = pack_waves(tx_wave);
            }
        }
        // A stream's RX slots of a wave are free once its landings and pushes have been acknowledged: when a stream
        // has landed half its sets of waves past its credit, or its last, no more land until they have. A stream
        // lands up to the end of its wave in a pass, so that its credit can go out between waves.
        bool crediting = false;
        for (uint32_t s = 0; s < rx_streams; ++s) {
            crediting |= rx_wave[s] > credited[s] && (rx_wave[s] == waves || rx_wave[s] >= credited[s] + credit_every);
        }
        for (uint32_t s = 0; s < rx_streams && !crediting; ++s) {
            while (rx_wave[s] < waves && receive_next(rx[s], tails, rx_at[s], sets, nonce)) {
                trace(t, TT_XFER_EVENT_LAND, s, rx[s].left);
                if (!rx[s].left) {
                    step(rx_wave[s]);
                    rx_at[s] = next(rx_at[s]);
                    rx[s] = rx_wave[s] < waves ? rx_first[s] : rx[s];
                    progress.received = pack_waves(rx_wave);
                    break;
                }
            }
        }
        if (tails.busy) {
            write_tails(tails);
        }
        if (crediting && !tails.busy && noc_idle(NOC1_BASE, LAND_ID)) {
            for (uint32_t s = 0; s < TT_XFER_STREAMS; ++s) {
                while (credited[s] < rx_wave[s]) {
                    step(credited[s]);
                }
            }
            while (txq_busy(LINE_TXQ)) {
            }
            send_line(LINE_TXQ, TT_ETH_STAGE_ADDR + 16u, TT_ETH_CREDIT_ADDR, pack_waves(credited), nonce);
            progress.credited = pack_waves(credited);
        }
    }
    while (!noc_idle(NOC1_BASE, LAND_ID)) {
    }
    const uint32_t end = PHYS_RD32(WALL_CLOCK);
    while (txq_busy(DATA_TXQ)) {
    }
    if (asked.run == run) {
        ((volatile TtXferTrace *)TT_XFER_TRACE_ADDR)->count = (t.at - events) / sizeof(TtXferEvent);
    }
    TtEthBenchResult result{};
    result.sent = sends * waves;
    result.received = receives * waves;
    result.start = start;
    result.end = end;
    finish_transfer(lines, run, line, tt_nonce_add(nonce, round + 1u - rounds), hello, result, round);
    return rounds;
}

// Every round of the track's transfers first to end - 1 but those in `skip`, a group joined round by round (TtXferLoop
// joined), each `lags` lagged, from the track's `line`th line (run_transfer); returns the line after.
static uint32_t run_rounds(uint32_t track, uint32_t first, uint32_t end, uint32_t skip, uint32_t lags, uint32_t line,
                           uint32_t offset, uint32_t hello) {
    const auto lag = [&](uint32_t run) { return lags >> (run * TT_XFER_LAG_BITS) & ((1u << TT_XFER_LAG_BITS) - 1u); };
    uint32_t rounds = 1u, most = 0u;
    for (uint32_t run = first; run < end; ++run) {
        most = lag(run) > most ? lag(run) : most;
    }
    for (uint32_t at = 0; at < rounds + most; ++at) {
        for (uint32_t run = first; run < end; ++run) {
            // The rounds are a transfer's own, the same for each of the group (load_xfers), learned at its first.
            const uint32_t round = at - lag(run);
            if (skip >> run & 1u || at < lag(run) || round >= rounds) {
                continue;
            }
            if (track) {
                run_routed_transfer(track, run, line++, offset, hello);
                continue;
            }
            const uint32_t own = run_transfer(run, line++, offset, hello, round);
            rounds = own > rounds ? own : rounds;
        }
    }
    return line;
}

// The track's transfers first to end - 1 but those in `skip`, each group of joined ones round by round; returns the
// line after.
static uint32_t run_span(uint32_t track, uint32_t first, uint32_t end, uint32_t joined, uint32_t skip, uint32_t lags,
                         uint32_t line, uint32_t offset, uint32_t hello) {
    for (uint32_t run = first; run < end;) {
        uint32_t next = run + 1u;
        while (next < end && joined >> next & 1u) {
            ++next;
        }
        line = run_rounds(track, run, next, skip, lags, line, offset, hello);
        run = next;
    }
    return line;
}

// The launch's transfers on track `track` (eth_abi.h), in order, after a hello on the track's line.
static void run_track(uint32_t track) {
    const uint32_t nonce = ((const volatile TtXferConfig *)TT_XFER_CONFIG_ADDR(0u))->nonce;
    uint32_t runs = 0, others = 0;
    for (; runs < TT_XFER_RUNS && ((const volatile TtXferConfig *)TT_XFER_CONFIG_ADDR(runs))->nonce; ++runs) {
        others |= (((const volatile TtXferConfig *)TT_XFER_CONFIG_ADDR(runs))->routed != track) << runs;
    }
    if (others == (1u << runs) - 1u) {
        return;
    }
    const Lines &lines = track_lines[track];
    send_line(LINE_TXQ, lines.stage, lines.hello, 1u, nonce);
    wait_hello(lines, 0u, nonce);
    const volatile TtXferLoop &loop = *(const volatile TtXferLoop *)TT_XFER_LOOP_ADDR;
    const uint32_t layers = loop.layers, step = loop.step, looped = loop.looped, lead = loop.lead, lags = loop.lags;
    uint32_t line = 0;
    for (uint32_t s = 0; s < loop.steps; ++s) {
        const uint32_t epoch = s * (layers + 1u) * step;
        line = run_span(track, looped - lead, looped, loop.joined, others, lags, line, epoch - step, nonce);
        for (uint32_t layer = 0; layer < layers; ++layer) {
            const uint32_t skip = (layer == 0u ? loop.skip_first : 0u) | (layer + 1u == layers ? loop.skip_last : 0u);
            line = run_span(track, 0u, looped, loop.joined, skip | others, lags, line, epoch + layer * step, nonce);
        }
        line = run_span(track, looped, runs, loop.joined, others, lags, line, epoch + (layers - 1u) * step, nonce);
    }
}

extern "C" [[noreturn]] void routed_track() {
    run_track(TRACKS.at);
    end_track();
}

extern "C" void erisc_main() {
    const uint32_t local = noc_local_coord(NOC1_BASE);
    noc_reserve_sized_writes(NOC1_BASE, LAND_BUF, local, 0u, LAND_ID);
    for (uint32_t p = 0; p < TT_XFER_PUSHES; ++p) {
        noc_reserve_sized_writes(NOC1_BASE, push_buf[p], local, 0u, LAND_ID);
    }
    // Each routed track starts in routed_track as if its switch_track call returned there.
    for (uint32_t t = 1; t < TT_XFER_TRACKS; ++t) {
        volatile uint32_t *frame = (volatile uint32_t *)(ROUTED_STACK_TOP(t) - 64u);
        for (uint32_t i = 0; i < 16u; ++i) {
            frame[i] = 0u;
        }
        frame[0] = uint32_t(&routed_track);
        TRACKS.sp[t] = ROUTED_STACK_TOP(t) - 64u;
    }
    TRACKS.at = 0u;
    TRACKS.running = (1u << TT_XFER_TRACKS) - 1u;
    run_track(0u);
    end_track();
}

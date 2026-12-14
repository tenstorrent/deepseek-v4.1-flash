// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// ERISC1 all-gather within a group of chips (eth_abi.h, TtAgConfig). Every ETH end of a chip runs this loop for its
// direction and lane:
// - TX: send the next piece another end pushed into a relay ring (first, as it has further to go), else the next of
//   this chip's own, filled into a TX slot over NoC 1, once the peer has a free RX slot. A relay or TX slot is free
//   again once its piece has landed at the peer; freed relay slots are posted back to the end that filled them.
// - RX: take the peer's pieces in order; land each in the destination worker and push those with hops left into the
//   targets' next relay slots. An RX slot is done once all its writes are acknowledged; credit the peer with the
//   prefix of RX slots done and the pieces seen.
// Every slot is wide (eth_abi.h): a piece's payload ends 32 bytes before the slot's end, followed by its trailer, so a
// received piece is pushed on with its push trailer in place of the ETH one.
#include "fw/erisc/erisc.h"

// Pieces go on TX queue 0 and the lines on TX queue 1, so a credit never waits behind pieces the queue has taken.
#define DATA_TXQ ETH_TXQ0
#define LINE_TXQ ETH_TXQ1
// NoC 1 initiators: reads and posted lines on the defaults, landings and pushes each on one of their own.
#define LAND_BUF 2u
#define PUSH_BUF 3u
// NoC 1 transactions: fills of TX slots, one id each; an RX slot's landing and pushes, by slot; posted lines.
#define FILL_IDS 8u
#define LAND_ID 8u
#define LAND_IDS 4u
#define POST_ID 12u
// Sends in flight to the peer, remembered so their landing frees the right kind of slot.
#define SENT_RING 64u

struct Ag {
    TtAgConfig config;
    uint32_t payload, pieces, local, wide;
    uint32_t sent, sent_rx, credit, landed, noted; // Sends, the peer's done prefix and landed count.
    uint32_t own, filled, own_sent, own_landed;    // This chip's pieces: next, filled, sent, landed.
    uint32_t relayed[TT_AG_RELAY_RINGS], relay_landed[TT_AG_RELAY_RINGS]; // Relay slots sent and landed, by ring.
    uint32_t seen, seen_rx, done, done_rx, credited, acked;
    // Pieces pushed to each target, and the relay slots it has freed, as last read.
    uint32_t pushed[TT_AG_PUSH_TARGETS], push_freed[TT_AG_PUSH_TARGETS];
    TtAgTrailer own_trailer[TT_AG_MAX_SLOTS];
    uint8_t sent_from[SENT_RING]; // Per send, 0 for this chip's piece, else 1 + its relay ring.
};

// A fan end relays nothing, so posts no lines: its second target takes the posted lines' initiator.
static uint32_t push_buf(uint32_t target) {
    return target ? NOC_WRITE_BUF : PUSH_BUF;
}

static uint32_t own_end(const Ag &a, uint32_t index) {
    return TT_ETH_TX_ADDR + (index + 1u) * a.wide - TT_AG_PUSH_BYTES;
}

static uint32_t rx_end(const Ag &a, uint32_t index) {
    return a.config.rx_addr + (index + 1u) * a.wide - TT_AG_PUSH_BYTES;
}

static uint32_t relay_end(const Ag &a, uint32_t ring, uint32_t index) {
    return a.config.relay_addr + (ring * a.config.relay_slots + index + 1u) * a.wide - TT_AG_PUSH_BYTES;
}

static uint32_t push_tag(const Ag &a, uint32_t count) {
    return (a.config.nonce ^ TT_AG_PUSH_TAG) + count + 1u;
}

// The route the peer receives: TT_AG_FAR becomes one more hop if the piece crosses the far side this way, else none.
static uint32_t send_route(const Ag &a, uint32_t route) {
    if (ag_route_hops(route) != TT_AG_FAR) {
        return route;
    }
    const uint32_t piece = ag_route_piece(route);
    const bool far = (a.config.far_mask >> piece & 1u) == a.config.direction;
    return ag_route(ag_route_position(route), far ? 1u : 0u, piece);
}

// Fills the next TX slot with this chip's next piece of the lane.
static void fill_own(Ag &a) {
    const uint32_t piece = 2u * a.own + a.config.lane, offset = piece * a.payload;
    const uint32_t bytes = a.config.message - offset < a.payload ? a.config.message - offset : a.payload;
    const uint32_t index = a.filled % a.config.tx_slots;
    noc_read(NOC1_BASE, a.local, a.config.src_worker, a.config.src_addr + offset, own_end(a, index) - bytes, bytes,
             a.filled % FILL_IDS);
    a.own_trailer[index] = TtAgTrailer{0u, ag_route(a.config.position, a.config.own_hops, piece), offset, bytes};
    ++a.own;
    ++a.filled;
}

// Sends the piece ending at `end` with its ETH trailer into the peer's next RX slot.
static void send(Ag &a, uint32_t end, const TtAgTrailer &trailer, uint32_t from) {
    stage_line(end, a.config.nonce + a.sent + 1u, send_route(a, trailer.route), trailer.offset, trailer.bytes);
    const uint32_t bytes = trailer.bytes + TT_ETH_TRAILER_BYTES;
    eth_send(DATA_TXQ, end + TT_ETH_TRAILER_BYTES - bytes, rx_end(a, a.sent_rx) + TT_ETH_TRAILER_BYTES - bytes, bytes);
    a.sent_from[a.sent % SENT_RING] = uint8_t(from);
    a.sent_rx = next_slot(a.sent_rx, a.config.rx_slots);
    ++a.sent;
}

// Sends the next piece of the first relay ring it has landed in, else this chip's next filled piece; false if none
// is ready.
static bool send_next(Ag &a) {
    for (uint32_t ring = 0; ring < a.config.relays; ++ring) {
        const uint32_t end = relay_end(a, ring, a.relayed[ring] % a.config.relay_slots);
        const uint32_t tag = push_tag(a, a.relayed[ring]);
        if (PHYS_RD32(end) == tag && PHYS_RD32(end + 16u) == tag) {
            const TtAgTrailer trailer{0u, PHYS_RD32(end + 4u), PHYS_RD32(end + 8u), PHYS_RD32(end + 12u)};
            send(a, end, trailer, 1u + ring);
            ++a.relayed[ring];
            return true;
        }
    }
    if (a.own_sent < a.filled && noc_idle(NOC1_BASE, a.own_sent % FILL_IDS)) {
        const uint32_t index = a.own_sent % a.config.tx_slots;
        send(a, own_end(a, index), a.own_trailer[index], 0u);
        ++a.own_sent;
        return true;
    }
    return false;
}

// Sends a piece if the TX queue is idle and the peer has a free RX slot, so that receiving never waits behind a send.
static void try_send(Ag &a) {
    if (a.sent < a.config.tx_pieces && a.sent - a.credit < a.config.rx_slots && !txq_busy(DATA_TXQ)) {
        send_next(a);
    }
}

// Whether `target` has a free relay slot for this end, rereading its freed line once it seems full.
static bool push_room(Ag &a, uint32_t target) {
    if (a.pushed[target] - a.push_freed[target] < a.config.relay_slots) {
        return true;
    }
    const uint32_t line = TT_AG_FREED_ADDR + target * 16u;
    a.push_freed[target] = PHYS_RD32(line + 4u) == a.config.nonce ? PHYS_RD32(line) : 0u;
    return a.pushed[target] - a.push_freed[target] < a.config.relay_slots;
}

// Takes the peer's next piece if it has landed and its targets have free relay slots: lands it in the destination
// worker and pushes it on. A fan end pushes every piece to both targets, so their counts and push tags agree.
static bool receive_next(Ag &a) {
    const uint32_t index = a.seen_rx, end = rx_end(a, index);
    if (PHYS_RD32(end) != a.config.nonce + a.seen + 1u) {
        return false;
    }
    const uint32_t route = PHYS_RD32(end + 4u), hops = ag_route_hops(route);
    const uint32_t targets = a.config.fan ? TT_AG_PUSH_TARGETS : hops ? 1u : 0u;
    for (uint32_t target = 0; target < targets; ++target) {
        if (!push_room(a, target)) {
            return false;
        }
    }
    const uint32_t offset = PHYS_RD32(end + 8u), bytes = PHYS_RD32(end + 12u);
    const uint32_t id = LAND_ID + index % LAND_IDS;
    if (targets) {
        const uint32_t tag = push_tag(a, a.pushed[0]);
        const uint32_t next =
            ag_route(ag_route_position(route), a.config.fan ? TT_AG_FAR : hops - 1u, ag_route_piece(route));
        stage_line(end + 16u, tag, next, offset, bytes);
        stage_line(end, tag, next, offset, bytes);
        for (uint32_t target = 0; target < targets; ++target) {
            const uint32_t slot = relay_end(a, a.config.push_ring[target], a.pushed[target] % a.config.relay_slots);
            noc_write_reserved(NOC1_BASE, push_buf(target), slot - bytes, end - bytes, bytes + TT_AG_PUSH_BYTES, id);
            ++a.pushed[target];
        }
    }
    noc_write_reserved(NOC1_BASE, LAND_BUF, a.config.dst_addr + ag_route_position(route) * a.config.message + offset,
                       end - bytes, bytes, id);
    a.seen_rx = next_slot(index, a.config.rx_slots);
    ++a.seen;
    return true;
}

// The peer's credit line: the prefix of its RX slots done, the nonce, and the pieces it has seen. Landed sends free
// their slots; freed relay slots are posted to the ends that filled them.
static void read_credit(Ag &a) {
    if (PHYS_RD32(TT_ETH_CREDIT_ADDR + 4u) == a.config.nonce) {
        a.credit = PHYS_RD32(TT_ETH_CREDIT_ADDR);
        a.landed = PHYS_RD32(TT_ETH_CREDIT_ADDR + 8u);
    }
    const uint32_t relay_landed[TT_AG_RELAY_RINGS] = {a.relay_landed[0], a.relay_landed[1]};
    for (; a.noted < a.landed; ++a.noted) {
        const uint32_t from = a.sent_from[a.noted % SENT_RING];
        if (from) {
            ++a.relay_landed[from - 1u];
        } else {
            ++a.own_landed;
        }
    }
    for (uint32_t ring = 0; ring < a.config.relays; ++ring) {
        if (a.relay_landed[ring] == relay_landed[ring]) {
            continue;
        }
        const uint32_t stage = TT_AG_FREED_STAGE_ADDR + ring * 16u;
        stage_line(stage, a.relay_landed[ring], a.config.nonce, 0u, 0u);
        noc_write(NOC1_BASE, a.local, eth_coord(a.config.producer[ring]),
                  TT_AG_FREED_ADDR + a.config.producer_line[ring] * 16u, stage, 16u, POST_ID, false);
    }
}

// The state lives on the stack, in the local data RAM; volatile stores keep the compiler from calling memset.
static void zero_words(void *at, uint32_t bytes) {
    volatile uint32_t *word = (volatile uint32_t *)at;
    for (uint32_t i = 0; i < bytes / 4u; ++i) {
        word[i] = 0;
    }
}

extern "C" void erisc_main() {
    Ag a;
    zero_words(&a, sizeof(a));
    const auto *posted = (const volatile uint32_t *)TT_ETH_CONFIG_ADDR;
    auto *config = (uint32_t *)&a.config;
    for (uint32_t i = 0; i < sizeof(TtAgConfig) / 4u; ++i) {
        config[i] = posted[i];
    }
    a.payload = a.config.slot_bytes - TT_ETH_TRAILER_BYTES;
    a.wide = a.payload + TT_AG_PUSH_BYTES;
    a.pieces = (a.config.message + a.payload - 1u) / a.payload;
    a.local = noc_local_coord(NOC1_BASE);
    noc_reserve_writes(NOC1_BASE, LAND_BUF, a.local, a.config.dst_worker, true);
    for (uint32_t target = 0; target < TT_AG_PUSH_TARGETS && a.config.push[target] != TT_AG_NONE; ++target) {
        noc_reserve_writes(NOC1_BASE, push_buf(target), a.local, eth_coord(a.config.push[target]), true);
    }
    volatile TtEthBenchResult &result = *(volatile TtEthBenchResult *)TT_ETH_RESULT_ADDR;
    const uint32_t hello_stage = TT_ETH_STAGE_ADDR, credit_stage = TT_ETH_STAGE_ADDR + 16u;
    const uint32_t rx_slots = a.config.rx_slots, tx_pieces = a.config.tx_pieces, rx_pieces = a.config.rx_pieces;
    const uint32_t own_pieces = (a.pieces + 1u - a.config.lane) / 2u;

    send_line(LINE_TXQ, hello_stage, TT_ETH_HELLO_ADDR, 1u, a.config.nonce);
    while (read_line(TT_ETH_HELLO_ADDR, a.config.nonce) != 1u) {
    }
    const uint32_t start = wait_for_start(((const volatile TtAgConfig *)TT_ETH_CONFIG_ADDR)->start);
    uint32_t complete = rx_pieces ? 0u : start;
    while (a.sent < tx_pieces || a.credit < tx_pieces || a.credited < rx_pieces) {
        // The RX queue and the other ends' NoC writes land in L1 behind the L0 data cache (erisc.h, poll_word).
        FENCE();
        // The credit line frees peer RX slots, TX slots and relay slots: read it once half of any is in use.
        if (a.sent - a.credit >= rx_slots / 2u || a.sent - a.noted >= a.config.relay_slots / 2u ||
            a.filled - a.own_landed >= a.config.tx_slots || a.sent == tx_pieces) {
            read_credit(a);
        }
        try_send(a);
        while (a.own < own_pieces && a.filled - a.own_landed < a.config.tx_slots && a.filled - a.own_sent < FILL_IDS) {
            fill_own(a);
        }
        bool received = false;
        while (a.seen < rx_pieces && receive_next(a)) {
            received = true;
            try_send(a);
        }
        while (a.done < a.seen && noc_idle(NOC1_BASE, LAND_ID + a.done_rx % LAND_IDS)) {
            a.done_rx = next_slot(a.done_rx, rx_slots);
            ++a.done;
        }
        if (!complete && a.done == rx_pieces) {
            complete = PHYS_RD32(WALL_CLOCK);
        }
        // Credits and landed counts go in batches, and at once when nothing more has arrived.
        const bool batch = a.done - a.credited >= TT_AG_CREDIT_BATCH || a.seen - a.acked >= TT_AG_CREDIT_BATCH ||
                           (!received && (a.credited < a.done || a.acked < a.seen));
        if (batch && !txq_busy(LINE_TXQ)) {
            stage_line(credit_stage, a.done, a.config.nonce, a.seen, 0u);
            eth_send(LINE_TXQ, credit_stage, TT_ETH_CREDIT_ADDR, 16u);
            a.credited = a.done;
            a.acked = a.seen;
            result.credited = a.credited;
        }
    }
    result.start = start;
    result.end = complete;
    FENCE();
    result.nonce = a.config.nonce;
    for (;;) {
    }
}

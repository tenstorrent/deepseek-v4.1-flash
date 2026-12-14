// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// ERISC1 all-to-all over the Galaxy grid (eth_abi.h, TtA2aConfig). Every ETH end of a chip runs this loop:
// - TX: fill the next TX slot over NoC 1, from a piece another end of this chip hands over (first) or from this
//   chip's own messages, then send it with its trailer once the fill has landed and the peer has a free RX slot.
//   A TX slot is free again once its piece has landed at the peer, so the TX slots only cover the link's latency.
// - RX: take the peer's pieces in order; land a piece for this chip in its worker's L1, or hand it to the end it
//   leaves on, which reports when it has copied it. Credit the peer with the pieces landed and the prefix of RX
//   slots done.
// Routes go line first, then around the ring: lane 0 for a first ring step and lane 1 for a second, so a piece on
// lane 1 always ends at the next chip and the ends' waits form no cycle.
#include "fw/erisc/erisc.h"

// Pieces go on TX queue 0 and the lines on TX queue 1, so a credit never waits behind pieces the queue has taken.
#define DATA_TXQ ETH_TXQ0
#define LINE_TXQ ETH_TXQ1
// NoC 1 transactions: fills of TX slots, one id each; landings of RX slots, by slot; posted lines.
#define FILL_IDS 8u
#define LAND_ID 8u
#define LAND_IDS 4u
#define POST_ID 12u

struct TxSlot {
    TtA2aTrailer trailer;
    uint32_t from; // ETH NoC coord of the end that handed the piece over, or 0 for this chip's own.
    uint32_t from_slot;
    uint32_t from_tag;
    uint32_t filled_at, sent_at;
};

struct RxSlot {
    uint32_t freed; // The freed tag to wait for, or 0 for a landing.
    uint32_t seen_at;
};

struct A2a {
    TtA2aConfig config;
    uint32_t payload, pieces, local;
    uint32_t own[2]; // Per lane, the destinations whose own pieces leave on this end.
    uint32_t sent, filled, credit, landed;
    uint32_t seen, done, credited, acked;
    uint32_t sent_tx, sent_rx, filled_tx, seen_rx, done_rx; // The counts above modulo the TX or RX slots.
    uint32_t iteration, dest, piece;                        // This chip's next own piece.
    uint32_t taken[TT_A2A_CHANNELS];                        // Descriptors taken from each inbound end.
    uint32_t posted[TT_A2A_CHANNELS];                       // Descriptors posted to each outbound end.
    uint32_t relays, relay[TT_A2A_CHANNELS], scan;          // The inbound ends that hand this end pieces.
    uint32_t noted, noted_tx;                               // Landed pieces whose latency the profile has counted.
    uint32_t copied, copied_tx;                             // Fills whose NoC read the profile has seen complete.
    TxSlot tx[TT_A2A_MAX_SLOTS];
    RxSlot rx[TT_A2A_MAX_SLOTS];
    TtA2aProfile profile;
};

static bool ring_channel(const A2a &a, uint32_t channel) {
    return (a.config.ring_channels >> channel) & 1u;
}

static uint32_t slot_end(uint32_t base, const A2a &a, uint32_t index) {
    return base + (index + 1u) * a.config.slot_bytes;
}

// The channel a piece for `dest` leaves this chip on: `arrived` is the channel it came in on, or TT_A2A_LOCAL.
static uint32_t out_channel(const A2a &a, uint32_t dest, uint32_t lane, uint32_t arrived) {
    const uint32_t first = a.config.route[dest][0];
    if (first == TT_A2A_LOCAL) {
        return TT_A2A_LOCAL;
    }
    if (ring_channel(a, first)) {
        lane = arrived != TT_A2A_LOCAL && ring_channel(a, arrived) ? 1u : 0u;
    }
    return a.config.route[dest][lane];
}

static uint32_t piece_bytes(const A2a &a, uint32_t piece) {
    const uint32_t at = piece * a.payload;
    return a.config.message - at < a.payload ? a.config.message - at : a.payload;
}

// Own pieces go one to each other chip in turn, starting from the next chip, so the chips' sends spread over the
// grid's links instead of all heading for one chip at a time.
static void advance_own(A2a &a) {
    if (++a.dest == a.config.chips) {
        a.dest = 0;
    }
    if (a.dest == a.config.chip && ++a.piece == a.pieces) {
        a.piece = 0;
        ++a.iteration;
    }
}

// Advances to this end's next own piece; false once every iteration is through.
static bool next_own(A2a &a) {
    while (a.iteration < a.config.iterations) {
        if ((a.own[a.piece & 1u] >> a.dest) & 1u) {
            return true;
        }
        advance_own(a);
    }
    return false;
}

static void fill(A2a &a, uint32_t source, uint32_t src, const TtA2aTrailer &trailer) {
    const uint32_t end = slot_end(TT_ETH_TX_ADDR, a, a.filled_tx) - TT_ETH_TRAILER_BYTES;
    noc_read(NOC1_BASE, a.local, source, src, end - trailer.bytes, trailer.bytes, a.filled % FILL_IDS);
    a.tx[a.filled_tx].trailer = trailer;
    a.tx[a.filled_tx].filled_at = cycles();
    a.filled_tx = next_slot(a.filled_tx, a.config.tx_slots);
    ++a.filled;
}

// Fills the next TX slot from a handed-over piece, else from this chip's own messages; false if neither is ready.
static bool fill_next(A2a &a) {
    FENCE();
    for (uint32_t step = 0; step < a.relays; ++step) {
        const uint32_t at = a.scan + step < a.relays ? a.scan + step : a.scan + step - a.relays;
        const uint32_t c = a.relay[at];
        const uint32_t entry = TT_A2A_QUEUE_ADDR + (c * TT_A2A_MAX_SLOTS + a.taken[c] % TT_A2A_MAX_SLOTS) * 16u;
        const uint32_t tag = a.config.nonce + a.taken[c] + 1u;
        if (PHYS_RD32(entry) != tag) {
            continue;
        }
        const TtA2aTrailer trailer{0u, PHYS_RD32(entry + 4u), PHYS_RD32(entry + 8u), PHYS_RD32(entry + 12u) & 0xFFFFu};
        const uint32_t from_slot = PHYS_RD32(entry + 12u) >> 16;
        TxSlot &slot = a.tx[a.filled_tx];
        slot.from = eth_coord(c);
        slot.from_slot = from_slot;
        slot.from_tag = tag;
        fill(a, slot.from, slot_end(a.config.rx_addr, a, from_slot) - TT_ETH_TRAILER_BYTES - trailer.bytes, trailer);
        ++a.taken[c];
        a.scan = at + 1u == a.relays ? 0u : at + 1u;
        return true;
    }
    if (!next_own(a)) {
        return false;
    }
    const uint32_t dest = a.dest, offset = a.piece * a.payload;
    const TtA2aTrailer trailer{0u, dest | a.config.chip << 8 | (a.piece & 1u) << 16, offset, piece_bytes(a, a.piece)};
    a.tx[a.filled_tx].from = 0;
    fill(a, a.config.workers[dest % TT_A2A_WORKERS],
         a.config.src_addr + dest / TT_A2A_WORKERS * a.config.message + offset, trailer);
    advance_own(a);
    return true;
}

static void send_next(A2a &a) {
    const uint32_t index = a.sent_tx;
    const TxSlot &slot = a.tx[index];
    const uint32_t end = slot_end(TT_ETH_TX_ADDR, a, index);
    stage_line(end - TT_ETH_TRAILER_BYTES, a.config.nonce + a.sent + 1u, slot.trailer.route, slot.trailer.offset,
               slot.trailer.bytes);
    const uint32_t bytes = slot.trailer.bytes + TT_ETH_TRAILER_BYTES;
    eth_send(DATA_TXQ, end - bytes, slot_end(a.config.rx_addr, a, a.sent_rx) - bytes, bytes);
    if (slot.from) {
        const uint32_t stage = TT_A2A_FREED_STAGE_ADDR + index * 16u;
        stage_line(stage, slot.from_tag, 0u, 0u, 0u);
        noc_write(NOC1_BASE, a.local, slot.from, TT_A2A_FREED_ADDR + slot.from_slot * 16u, stage, 16u, POST_ID, false);
    }
    const uint32_t now = cycles();
    a.tx[index].sent_at = now;
    a.profile.fill_latency += now - slot.filled_at;
    a.profile.relay_fill_latency += slot.from ? now - slot.filled_at : 0u;
    a.profile.relay_fills += slot.from ? 1u : 0u;
    a.sent_tx = next_slot(index, a.config.tx_slots);
    a.sent_rx = next_slot(a.sent_rx, a.config.rx_slots);
    ++a.sent;
}

// Takes the peer's next piece if it has landed: lands it here or hands it to the end it leaves on.
static bool receive_next(A2a &a) {
    const uint32_t index = a.seen_rx;
    const uint32_t trailer = slot_end(a.config.rx_addr, a, index) - TT_ETH_TRAILER_BYTES;
    if (poll_word(trailer) != a.config.nonce + a.seen + 1u) {
        return false;
    }
    const uint32_t route = PHYS_RD32(trailer + 4u), offset = PHYS_RD32(trailer + 8u);
    const uint32_t bytes = PHYS_RD32(trailer + 12u);
    const uint32_t dest = route & 0xFFu, source = (route >> 8) & 0xFFu;
    const uint32_t out = out_channel(a, dest, (route >> 16) & 1u, a.config.channel);
    if (out == TT_A2A_LOCAL) {
        noc_write(NOC1_BASE, a.local, a.config.workers[source % TT_A2A_WORKERS],
                  a.config.dst_addr + source / TT_A2A_WORKERS * a.config.message + offset, trailer - bytes, bytes,
                  LAND_ID + index % LAND_IDS, true);
        a.rx[index].freed = 0;
    } else {
        const uint32_t tag = a.config.nonce + a.posted[out] + 1u;
        const uint32_t stage = TT_A2A_DESC_STAGE_ADDR + index * 16u;
        // Tags count per outbound end, so the slot's last freed tag can equal this one.
        store_for_txq(TT_A2A_FREED_ADDR + index * 16u, 0u);
        stage_line(stage, tag, route, offset, bytes | index << 16);
        noc_write(NOC1_BASE, a.local, eth_coord(out),
                  TT_A2A_QUEUE_ADDR + (a.config.channel * TT_A2A_MAX_SLOTS + a.posted[out] % TT_A2A_MAX_SLOTS) * 16u,
                  stage, 16u, POST_ID, false);
        ++a.posted[out];
        a.rx[index].freed = tag;
    }
    a.rx[index].seen_at = cycles();
    a.seen_rx = next_slot(index, a.config.rx_slots);
    ++a.seen;
    return true;
}

// The peer's credit line: the prefix of its RX slots done, the nonce, and the pieces landed.
static void read_credit(A2a &a) {
    if (poll_word(TT_ETH_CREDIT_ADDR + 4u) == a.config.nonce) {
        a.credit = PHYS_RD32(TT_ETH_CREDIT_ADDR);
        a.landed = PHYS_RD32(TT_ETH_CREDIT_ADDR + 8u);
    }
    const uint32_t now = cycles();
    for (; a.noted < a.landed; ++a.noted) {
        a.profile.landed_latency += now - a.tx[a.noted_tx].sent_at;
        a.noted_tx = next_slot(a.noted_tx, a.config.tx_slots);
    }
}

static bool rx_slot_done(const A2a &a, uint32_t index) {
    if (!a.rx[index].freed) {
        return noc_idle(NOC1_BASE, LAND_ID + index % LAND_IDS);
    }
    return poll_word(TT_A2A_FREED_ADDR + index * 16u) == a.rx[index].freed;
}

// The state lives on the stack, in the local data RAM; volatile stores keep the compiler from calling memset.
static void zero_words(void *at, uint32_t bytes) {
    volatile uint32_t *word = (volatile uint32_t *)at;
    for (uint32_t i = 0; i < bytes / 4u; ++i) {
        word[i] = 0;
    }
}

extern "C" void erisc_main() {
    A2a a;
    zero_words(&a, sizeof(a));
    const auto *posted = (const volatile uint32_t *)TT_ETH_CONFIG_ADDR;
    auto *config = (uint32_t *)&a.config;
    for (uint32_t i = 0; i < sizeof(TtA2aConfig) / 4u; ++i) {
        config[i] = posted[i];
    }
    a.payload = a.config.slot_bytes - TT_ETH_TRAILER_BYTES;
    a.pieces = (a.config.message + a.payload - 1u) / a.payload;
    a.dest = a.config.chip + 1u == a.config.chips ? 0u : a.config.chip + 1u;
    a.local = noc_local_coord(NOC1_BASE);
    for (uint32_t dest = 0; dest < a.config.chips; ++dest) {
        for (uint32_t lane = 0; lane < 2u; ++lane) {
            const bool own = dest != a.config.chip && out_channel(a, dest, lane, TT_A2A_LOCAL) == a.config.channel;
            a.own[lane] |= uint32_t(own) << dest;
        }
    }
    for (uint32_t c = 0; c < TT_A2A_CHANNELS; ++c) {
        if ((a.config.relay_channels >> c) & 1u) {
            a.relay[a.relays++] = c;
        }
    }
    volatile TtEthBenchResult &result = *(volatile TtEthBenchResult *)TT_ETH_RESULT_ADDR;
    const uint32_t hello_stage = TT_ETH_STAGE_ADDR, credit_stage = TT_ETH_STAGE_ADDR + 16u;
    const uint32_t tx_slots = a.config.tx_slots, rx_slots = a.config.rx_slots;

    send_line(LINE_TXQ, hello_stage, TT_ETH_HELLO_ADDR, 1u, a.config.nonce);
    while (read_line(TT_ETH_HELLO_ADDR, a.config.nonce) != 1u) {
    }
    const uint32_t start = wait_for_start(((const volatile TtA2aConfig *)TT_ETH_CONFIG_ADDR)->start);
    const uint32_t tx_pieces = a.config.tx_pieces, rx_pieces = a.config.rx_pieces;
    while (a.sent < tx_pieces || a.credit < tx_pieces || a.credited < rx_pieces) {
        ++a.profile.passes;
        const uint32_t at_send = cycles();
        if (a.filled - a.landed >= tx_slots || a.sent - a.credit >= rx_slots || a.sent == tx_pieces) {
            read_credit(a);
            result.credit = a.credit;
        }
        if (a.sent < a.filled) {
            const bool credit = a.sent - a.credit < rx_slots;
            const bool filled = credit && noc_idle(NOC1_BASE, a.sent % FILL_IDS);
            const bool busy = filled && txq_busy(DATA_TXQ);
            a.profile.send_credit += !credit;
            a.profile.send_fill += credit && !filled;
            a.profile.send_txq += busy;
            if (filled && !busy) {
                send_next(a);
                result.sent = a.sent;
            }
        }
        if (a.copied < a.filled && noc_idle(NOC1_BASE, a.copied % FILL_IDS)) {
            const TxSlot &slot = a.tx[a.copied_tx];
            const uint32_t spent = cycles() - slot.filled_at;
            a.profile.copy_latency += spent;
            a.profile.relay_copy_latency += slot.from ? spent : 0u;
            a.copied_tx = next_slot(a.copied_tx, tx_slots);
            ++a.copied;
        }
        const uint32_t at_fill = cycles();
        a.profile.send_cycles += at_fill - at_send;
        if (a.filled < tx_pieces) {
            const bool slot = a.filled - a.landed < tx_slots;
            const bool ids = slot && a.filled - a.sent < FILL_IDS;
            a.profile.fill_landed += !slot;
            a.profile.fill_ids += slot && !ids;
            a.profile.fill_empty += ids && !fill_next(a);
        }
        const uint32_t at_receive = cycles();
        a.profile.fill_cycles += at_receive - at_fill;
        if (a.seen < rx_pieces) {
            const bool received = receive_next(a);
            a.profile.receive_empty += !received;
            if (received) {
                result.received = a.seen;
            }
        }
        const uint32_t at_done = cycles();
        a.profile.receive_cycles += at_done - at_receive;
        while (a.done < a.seen && rx_slot_done(a, a.done_rx)) {
            a.profile.done_latency += cycles() - a.rx[a.done_rx].seen_at;
            a.done_rx = next_slot(a.done_rx, rx_slots);
            ++a.done;
        }
        a.profile.done_wait += a.done < a.seen;
        const uint32_t at_credit = cycles();
        a.profile.done_cycles += at_credit - at_done;
        const bool batch = a.done - a.credited >= TT_A2A_CREDIT_BATCH || a.seen - a.acked >= TT_A2A_LANDED_BATCH ||
                           (a.done == rx_pieces && a.credited < a.done);
        if (batch && !txq_busy(LINE_TXQ)) {
            stage_line(credit_stage, a.done, a.config.nonce, a.seen, 0u);
            eth_send(LINE_TXQ, credit_stage, TT_ETH_CREDIT_ADDR, 16u);
            a.credited = a.done;
            a.acked = a.seen;
            result.credited = a.credited;
        }
        a.profile.credit_cycles += cycles() - at_credit;
    }
    const uint32_t end = PHYS_RD32(WALL_CLOCK);
    result.start = start;
    result.end = end;
    volatile uint32_t *profile_out = (volatile uint32_t *)TT_A2A_PROFILE_ADDR;
    const uint32_t *profile_words = (const uint32_t *)&a.profile;
    for (uint32_t i = 0; i < sizeof(a.profile) / 4u; ++i) {
        profile_out[i] = profile_words[i];
    }
    FENCE();
    result.nonce = a.config.nonce;
    for (;;) {
    }
}

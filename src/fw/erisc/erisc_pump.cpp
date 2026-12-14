// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// ERISC1 pump (eth_abi.h, TtPumpConfig): its producer's pieces out, the peer's pieces in, and the counts between.
#include "fw/erisc/erisc.h"
#include "fw/noc.h"

// The landed line's NoC writes and producer p's freed line's, each on its own transaction.
#define LANDED_ID 1u
#define FREED_ID(p) (2u + (p))
static_assert(FREED_ID(TT_PUMP_PRODUCERS) <= 16u);

// Whether the piece tagged `tag` is in the slot at `slot`: both its tail lines carry the tag, and a piece lands in
// order.
static bool piece_in(uint32_t slot, uint32_t piece_bytes, uint32_t tag) {
    const uint32_t tail = slot + piece_bytes - TT_XFER_TAIL_BYTES;
    return PHYS_RD32(tail + 16u) == tag && PHYS_RD32(tail) == tag;
}

// Posts {value, nonce} staged at `stage` to `addr` on `coord`, unless the line's last write has not left its stage.
static bool post_line(uint32_t local, uint32_t stage, uint32_t coord, uint32_t addr, uint32_t value, uint32_t nonce,
                      uint32_t id) {
    if (!noc_writes_sent(NOC1_BASE, id)) {
        return false;
    }
    stage_line(stage, value, nonce, 0u, 0u);
    noc_write_ordered(NOC1_BASE, local, coord, addr, stage, 16u, id);
    return true;
}

extern "C" void erisc_main() {
    const auto &posted = *(const volatile TtPumpConfig *)TT_ETH_CONFIG_ADDR;
    // In local data RAM, which the loop reads without contending for L1.
    TtPumpConfig c;
    copy_words(&c, &posted, sizeof(c));
    volatile TtPumpResult &result = *(volatile TtPumpResult *)TT_ETH_RESULT_ADDR;
    const uint32_t local = noc_local_coord(NOC1_BASE);
    const uint32_t hello_stage = TT_ETH_STAGE_ADDR, credit_stage = TT_ETH_STAGE_ADDR + 16u;
    const uint32_t landed_stage = TT_ETH_STAGE_ADDR + 32u;
    send_line(ETH_TXQ1, hello_stage, TT_ETH_HELLO_ADDR, 1u, c.nonce);
    while (read_line(TT_ETH_HELLO_ADDR, c.nonce) != 1u) {
    }
    uint32_t start = posted.start;
    for (; !start; start = posted.start) {
        FENCE();
    }
    while (int32_t(PHYS_RD32(WALL_CLOCK) - start) < 0) {
    }
    // sent: pieces sent; credit: the peer's taken, as last read; freed: the credit posted to every producer,
    // posted_freed[p] to producer p. arrived: pieces in the RX ring; landed: those posted to the hub; credited: the
    // hub's taken sent on to the peer.
    uint32_t sent = c.count_base, credit = c.count_base, freed = c.count_base, arrived = c.count_base;
    uint32_t landed = c.count_base, credited = c.count_base;
    uint32_t tx_slot = 0, rx_slot = 0, arrived_slot = 0, first = 0, last = 0;
    // fp: the producer whose freed line is next; sweep: the least posted to the producers so far in this sweep.
    uint32_t fp = 0, sweep = 0;
    uint32_t posted_freed[TT_PUMP_PRODUCERS];
    for (uint32_t p = 0; p < TT_PUMP_PRODUCERS; ++p) {
        ((volatile uint32_t *)posted_freed)[p] = c.count_base;
    }
    const auto send = [&] {
        if (sent - credit < c.rx_slots && !txq_busy(ETH_TXQ0)) {
            const uint32_t slot = c.tx_ring + tx_slot * c.slot_bytes;
            if (piece_in(slot, c.piece_bytes, tt_pump_piece_tag(c.tx_tag, sent))) {
                eth_send_free(ETH_TXQ0, slot, c.peer_rx_ring + rx_slot * c.slot_bytes, c.piece_bytes);
                ++sent;
                tx_slot = next_slot(tx_slot, c.tx_slots);
                rx_slot = next_slot(rx_slot, c.rx_slots);
            }
        }
    };
    // claimed: the producers' claims, read once the stop has shown, when no more come.
    bool stop = false;
    uint32_t claimed = 0;
    while (!stop || sent != claimed || credit != sent || credited != arrived || (c.producers && freed != credit)) {
        FENCE();
        if (stop || PHYS_RD32(TT_PUMP_STOP_ADDR) == c.nonce) {
            stop = true;
            claimed = PHYS_RD32(TT_PUMP_CLAIM_ADDR);
        }
        send();
        if (PHYS_RD32(TT_ETH_CREDIT_ADDR + 4u) == c.nonce) {
            credit = PHYS_RD32(TT_ETH_CREDIT_ADDR);
        }
        // One producer's freed line an iteration: each post is a NoC write, and posting every producer's on each credit
        // stretches the loop that sends and lands the pieces.
        if (c.producers) {
            if (posted_freed[fp] != credit && post_line(local, TT_PUMP_STAGE_ADDR(fp), c.producer_coord[fp],
                                                        c.producer_addr[fp], credit, c.nonce, FREED_ID(fp))) {
                posted_freed[fp] = credit;
            }
            // The furthest behind the credit, counted from it: the counts wrap at 2^32.
            sweep = credit - posted_freed[fp] > credit - sweep ? posted_freed[fp] : sweep;
            fp = next_slot(fp, c.producers);
            if (fp == 0u) {
                freed = sweep;
                sweep = credit;
            }
        }
        // Twice a pass: a pass takes about a piece's time on the link, which a piece missing one check would lose.
        send();
        while (piece_in(c.rx_ring + arrived_slot * c.slot_bytes, c.piece_bytes, tt_pump_piece_tag(c.rx_tag, arrived))) {
            last = PHYS_RD32(WALL_CLOCK);
            first = arrived != c.count_base ? first : last;
            ++arrived;
            arrived_slot = next_slot(arrived_slot, c.rx_slots);
        }
        if (arrived != landed && post_line(local, landed_stage, c.hub_coord, c.hub_addr, arrived, c.nonce, LANDED_ID)) {
            landed = arrived;
        }
        if (PHYS_RD32(TT_PUMP_TAKEN_ADDR + 4u) == c.nonce) {
            const uint32_t taken = PHYS_RD32(TT_PUMP_TAKEN_ADDR);
            if (taken != credited && !txq_busy(ETH_TXQ1)) {
                send_line(ETH_TXQ1, credit_stage, TT_ETH_CREDIT_ADDR, taken, c.nonce);
                credited = taken;
            }
        }
        result.sent = sent;
        result.credit = credit;
        result.landed = landed;
        result.credited = credited;
    }
    const uint32_t end = PHYS_RD32(WALL_CLOCK);
    for (uint32_t id = LANDED_ID; id < FREED_ID(c.producers); ++id) {
        while (!noc_idle(NOC1_BASE, id)) {
        }
    }
    result.start = start;
    result.end = end;
    result.first = first;
    result.last = last;
    FENCE();
    result.nonce = c.nonce;
    for (;;) {
    }
}

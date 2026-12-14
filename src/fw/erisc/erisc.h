// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// ERISC1 helpers: TT-link L1 write packets on TX queues 0 and 1, and NoC 1, the NoC ERISC1 drives while ERISC0's
// base firmware drives NoC 0 (tt-isa-documentation BlackholeA0/EthernetTile/EthernetTxRx.md). A TX queue resends until
// acknowledged and transfers on one queue land in order, so a piece's trailer tag landing means the piece has landed.
#pragma once

#include "fw/ckernel_ops.h"
#include "fw/eth_abi.h"
#include "fw/fw.h"
#include "fw/noc.h"

#define ETH_TXQ0 0xFFB90000u
#define ETH_TXQ1 0xFFB91000u
#define ETH_TXQ_CMD 0x04u
#define ETH_TXQ_STATUS 0x08u
#define ETH_TXQ_TRANSFER_START_ADDR 0x14u
#define ETH_TXQ_TRANSFER_SIZE_BYTES 0x18u
#define ETH_TXQ_DEST_ADDR 0x1Cu
#define ETH_TXQ_CMD_L1_WRITE 0x2u
#define ETH_TXQ_STATUS_CMD_ONGOING (1u << 16)

static inline uint32_t cycles() {
    uint32_t value;
    __asm__ volatile("csrr %0, 0xC00" : "=r"(value));
    return value;
}

// Reading CMD before STATUS orders the poll after the previous CMD write (EthernetTxRx.md, ETH_TXQ_CMD).
static inline bool txq_busy(uint32_t txq) {
    PHYS_RD32(txq + ETH_TXQ_CMD);
    return PHYS_RD32(txq + ETH_TXQ_STATUS) & ETH_TXQ_STATUS_CMD_ONGOING;
}

// eth_send once txq_busy has shown the queue free.
static inline void eth_send_free(uint32_t txq, uint32_t src, uint32_t dst, uint32_t bytes) {
    PHYS_WR32(txq + ETH_TXQ_TRANSFER_START_ADDR, src);
    PHYS_WR32(txq + ETH_TXQ_DEST_ADDR, dst);
    PHYS_WR32(txq + ETH_TXQ_TRANSFER_SIZE_BYTES, bytes);
    PHYS_WR32(txq + ETH_TXQ_CMD, ETH_TXQ_CMD_L1_WRITE);
}

// TX queue `txq` writes [src, src + bytes) to the peer's L1 at `dst`, through the peer's RX queue of the same number.
static inline void eth_send(uint32_t txq, uint32_t src, uint32_t dst, uint32_t bytes) {
    while (txq_busy(txq)) {
    }
    eth_send_free(txq, src, dst, bytes);
}

// Stores `value` to L1 so that the TX queue, told to send it next, reads it (store_settled).
static inline void store_for_txq(uint32_t addr, uint32_t value) {
    store_settled(addr, value);
}

// Sends {value, nonce} to the peer's 16-byte line at `line`, staged at `stage`; each caller owns its stage words.
static inline void send_line(uint32_t txq, uint32_t stage, uint32_t line, uint32_t value, uint32_t nonce) {
    PHYS_WR32(stage + 4u, nonce);
    store_for_txq(stage, value);
    eth_send(txq, stage, line, 16u);
}

// A store a NoC write or the TX queue reads next: the reader is told through another memory region, which can
// overtake a fenced store, so the word is read back first (tt-isa-documentation BlackholeA0/TensixTile/BabyRISCV/
// MemoryOrdering.md). Stores to one 16-byte line are processed in order, so earlier words of the line land first.
static inline void stage_line(uint32_t addr, uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3) {
    PHYS_WR32(addr + 4u, w1);
    PHYS_WR32(addr + 8u, w2);
    PHYS_WR32(addr + 12u, w3);
    store_for_txq(addr, w0);
}

static inline uint32_t next_slot(uint32_t index, uint32_t slots) {
    return index + 1u == slots ? 0u : index + 1u;
}

// The NoC coordinate of this chip's ETH tile on `channel` (eth_abi.h).
static inline uint32_t eth_coord(uint32_t channel) {
    return (20u + channel) | TT_ETH_Y << 6;
}

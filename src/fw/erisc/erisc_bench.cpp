// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// ERISC1 link bench (eth_abi.h): each end streams pieces into its peer's RX slots and counts the peer's.
#include "fw/erisc/erisc.h"

// Credits go back in batches of this many pieces, and at the last.
#define CREDIT_BATCH 4u

static uint32_t slot_trailer(uint32_t base, const TtEthBenchConfig &config, uint32_t piece) {
    return base + piece % config.slots * config.bytes + config.bytes - TT_ETH_TRAILER_BYTES;
}

extern "C" void erisc_main() {
    const auto &posted = *(const volatile TtEthBenchConfig *)TT_ETH_CONFIG_ADDR;
    const TtEthBenchConfig config{posted.nonce, posted.slots, posted.bytes, posted.pieces};
    volatile TtEthBenchResult &result = *(volatile TtEthBenchResult *)TT_ETH_RESULT_ADDR;
    const uint32_t hello_stage = TT_ETH_STAGE_ADDR, credit_stage = TT_ETH_STAGE_ADDR + 16u;

    send_line(ETH_TXQ0, hello_stage, TT_ETH_HELLO_ADDR, 1u, config.nonce);
    while (read_line(TT_ETH_HELLO_ADDR, config.nonce) != 1u) {
    }
    const uint32_t start = PHYS_RD32(WALL_CLOCK);
    uint32_t sent = 0, received = 0, credited = 0;
    // Ping: with no piece bytes, each end sends its credit line k + 1 once the peer's k has landed, so a round takes
    // one line's trip one way.
    for (uint32_t k = 1; !config.bytes && k <= config.pieces; ++k) {
        send_line(ETH_TXQ0, credit_stage, TT_ETH_CREDIT_ADDR, k, config.nonce);
        while (read_line(TT_ETH_CREDIT_ADDR, config.nonce) < k) {
        }
        credited = k;
    }
    while (config.bytes && (sent < config.pieces || credited < config.pieces)) {
        const uint32_t credit = read_line(TT_ETH_CREDIT_ADDR, config.nonce);
        if (sent < config.pieces && sent - credit < config.slots && !txq_busy(ETH_TXQ0)) {
            const uint32_t trailer = slot_trailer(TT_ETH_TX_ADDR, config, sent);
            store_for_txq(trailer, config.nonce + sent + 1u);
            const uint32_t src = trailer + TT_ETH_TRAILER_BYTES - config.bytes;
            eth_send(ETH_TXQ0, src, src + TT_ETH_SLOT_SPAN, config.bytes);
            ++sent;
            result.sent = sent;
            result.credit = credit;
        }
        if (received < config.pieces &&
            poll_word(slot_trailer(TT_ETH_RX_ADDR, config, received)) == config.nonce + received + 1u) {
            ++received;
            result.received = received;
        }
        const bool batch = received - credited >= CREDIT_BATCH || (received == config.pieces && credited < received);
        if (batch && !txq_busy(ETH_TXQ0)) {
            send_line(ETH_TXQ0, credit_stage, TT_ETH_CREDIT_ADDR, received, config.nonce);
            credited = received;
            result.credited = credited;
        }
    }
    while (read_line(TT_ETH_CREDIT_ADDR, config.nonce) < config.pieces) {
    }
    const uint32_t end = PHYS_RD32(WALL_CLOCK);
    result.start = start;
    result.end = end;
    result.received = received;
    FENCE();
    result.nonce = config.nonce;
    for (;;) {
    }
}

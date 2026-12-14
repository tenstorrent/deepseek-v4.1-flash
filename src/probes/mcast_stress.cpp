// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// BRISC NoC multicast stress (mcast_stress.h): a multicaster's rounds go out as ep32_fw.cpp's broadcast_send, each
// NoC's acknowledgements waited for on its counter and its transaction's outstanding count cleared after; a reader's
// keep `depth` reads in flight as dram_bench.cpp does; a writer's and a poller's as dsv41's unit copies and summers.
#include "probes/mcast_stress.h"
#include "fw/noc.h"

static constexpr uint32_t nocs[2] = {NOC1_BASE, NOC0_BASE};

static void multicast_round(const volatile TtMcastStressConfig &c) {
    const uint32_t flags = c.flags, bytes = c.bytes, packet = c.packet;
    const uint32_t ctrl = NOC_CMD_WR | NOC_CMD_RESP_MARKED | NOC_CMD_BRCST_PACKET |
                          (flags & TT_MCAST_STRESS_LOOPBACK ? NOC_CMD_BRCST_SRC_INCLUDE : 0u) |
                          (flags & TT_MCAST_STRESS_RESERVE ? NOC_CMD_PATH_RESERVE : 0u);
    uint32_t acks[2], requests[2] = {0u, 0u};
    for (uint32_t n = 0; n < 2u; ++n) {
        acks[n] = noc_write_acks(nocs[n]);
    }
    for (uint32_t n = 0; n < 2u; ++n) {
        const uint32_t rect = c.rect[n], local = noc_local_coord(nocs[n]);
        for (uint32_t done = 0; rect && done < bytes; done += packet, ++requests[n]) {
            const uint32_t count = bytes - done < packet ? bytes - done : packet;
            const bool linked = flags & TT_MCAST_STRESS_LINKED && done + count < bytes;
            noc_write_ctrl(nocs[n], ctrl | (linked ? NOC_CMD_VC_LINKED : 0u), local, rect,
                           TT_MCAST_STRESS_DST_ADDR + done, TT_MCAST_STRESS_SRC_ADDR + done, count, TT_MCAST_STRESS_ID);
        }
    }
    for (uint32_t n = 0; n < 2u; ++n) {
        while (noc_write_acks(nocs[n]) - acks[n] < requests[n] * c.tiles[n]) {
        }
        noc_clear_outstanding(nocs[n], TT_MCAST_STRESS_ID);
    }
    if (flags & TT_MCAST_STRESS_FLAG && c.rect[0]) {
        const uint32_t before = noc_write_acks(nocs[0]);
        noc_write_ctrl(nocs[0], ctrl, noc_local_coord(nocs[0]), c.rect[0], TT_MCAST_STRESS_DST_ADDR + bytes,
                       TT_MCAST_STRESS_CONFIG_ADDR, 4u, TT_MCAST_STRESS_ID);
        while (noc_write_acks(nocs[0]) - before < c.tiles[0]) {
        }
        noc_clear_outstanding(nocs[0], TT_MCAST_STRESS_ID);
    }
}

static void read_round(const volatile TtMcastStressConfig &c) {
    const uint32_t noc = noc_base(c.noc), coord = c.coord, piece = c.piece, depth = c.depth;
    const uint32_t local = noc_local_coord(noc);
    uint32_t slot = 0;
    for (uint32_t done = 0; done < c.bytes; done += piece) {
        while (!noc_idle(noc, slot)) {
        }
        noc_read(noc, local, coord, c.addr + done, TT_MCAST_STRESS_RING_ADDR + slot * piece, piece, slot);
        slot = slot + 1u == depth ? 0u : slot + 1u;
    }
    for (uint32_t id = 0; id < depth; ++id) {
        while (!noc_idle(noc, id)) {
        }
    }
}

static void write_round(const volatile TtMcastStressConfig &c) {
    const uint32_t noc = noc_base(c.noc), local = noc_local_coord(noc), piece = c.piece;
    for (uint32_t done = 0; done < c.bytes; done += piece) {
        const uint32_t count = c.bytes - done < piece ? c.bytes - done : piece;
        noc_write_ordered(noc, local, c.coord, c.addr + done, TT_MCAST_STRESS_SRC_ADDR + done, count,
                          TT_MCAST_STRESS_WRITE_ID);
    }
    if (c.flags & TT_MCAST_STRESS_ACKED) {
        noc_wait_done(noc, TT_MCAST_STRESS_WRITE_ID);
        return;
    }
    while (!noc_writes_sent(noc, TT_MCAST_STRESS_WRITE_ID)) {
    }
}

static void poll_round(const volatile TtMcastStressConfig &c) {
    const uint32_t noc = noc_base(c.noc);
    noc_read(noc, noc_local_coord(noc), c.coord, c.addr, TT_MCAST_STRESS_RING_ADDR, c.bytes, TT_MCAST_STRESS_POLL_ID);
    noc_wait_reads(noc, TT_MCAST_STRESS_POLL_ID);
}

extern "C" void brisc_main() {
    const auto &c = *(const volatile TtMcastStressConfig *)TT_MCAST_STRESS_CONFIG_ADDR;
    volatile TtMcastStressResult &result = *(volatile TtMcastStressResult *)TT_MCAST_STRESS_RESULT_ADDR;
    wait_for_start(c.start);
    const uint32_t nonce = c.nonce, role = c.role;
    for (uint32_t rounds = 0; role != TT_MCAST_STRESS_IDLE;) {
        FENCE(); // The host posts the stop.
        if (c.stop) {
            break;
        }
        if (role == TT_MCAST_STRESS_MCAST) {
            multicast_round(c);
        } else if (role == TT_MCAST_STRESS_WRITE) {
            write_round(c);
        } else if (role == TT_MCAST_STRESS_POLL) {
            poll_round(c);
        } else {
            read_round(c);
        }
        result.rounds = ++rounds;
    }
    FENCE();
    result.nonce = nonce;
}

// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// BRISC DRAM bench (dram_bench.h): keeps `depth` reads in flight, each on its own NoC 0 transaction id, reusing a
// ring slot once its read has landed. The source is any NoC address, a DRAM channel's or (addr_mid) a host page's
// through the PCIe tile.
#include "probes/dram_bench.h"
#include "fw/noc.h"

extern "C" void brisc_main() {
    const auto &posted = *(const volatile TtDramBenchConfig *)TT_DRAM_BENCH_CONFIG_ADDR;
    volatile TtDramBenchResult &result = *(volatile TtDramBenchResult *)TT_DRAM_BENCH_RESULT_ADDR;
    const uint32_t began = wait_for_start(posted.start);
    const uint32_t nonce = posted.nonce, coord = posted.coord, addr = posted.addr, bytes = posted.bytes;
    const uint32_t piece = posted.piece, stride = posted.stride, depth = posted.depth, mid = posted.addr_mid;
    const uint32_t local = noc_local_coord(NOC0_BASE);
    uint32_t slot = 0;
    for (uint32_t done = 0, at = addr; done < bytes; done += piece, at += stride) {
        while (!noc_idle(NOC0_BASE, slot)) {
        }
        noc_wait_accepted(NOC0_BASE, NOC_READ_BUF);
        noc_wr(NOC0_BASE, NOC_READ_BUF, NOC_CTRL, NOC_CMD_RD);
        noc_wr(NOC0_BASE, NOC_READ_BUF, NOC_TARG_ADDR_LO, at);
        noc_wr(NOC0_BASE, NOC_READ_BUF, NOC_TARG_ADDR_MID, mid);
        noc_wr(NOC0_BASE, NOC_READ_BUF, NOC_TARG_ADDR_HI, coord);
        noc_wr(NOC0_BASE, NOC_READ_BUF, NOC_RET_ADDR_LO, TT_DRAM_BENCH_RING_ADDR + slot * piece);
        noc_wr(NOC0_BASE, NOC_READ_BUF, NOC_RET_ADDR_MID, 0u);
        noc_wr(NOC0_BASE, NOC_READ_BUF, NOC_RET_ADDR_HI, local);
        noc_wr(NOC0_BASE, NOC_READ_BUF, NOC_PACKET_TAG, slot << 10);
        noc_wr(NOC0_BASE, NOC_READ_BUF, NOC_AT_LEN_BE, piece);
        noc_wr(NOC0_BASE, NOC_READ_BUF, NOC_CMD_CTRL, 1u);
        slot = slot + 1u == depth ? 0u : slot + 1u;
    }
    for (uint32_t id = 0; id < depth; ++id) {
        while (!noc_idle(NOC0_BASE, id)) {
        }
    }
    result.start = began;
    result.end = PHYS_RD32(WALL_CLOCK);
    FENCE();
    result.nonce = nonce;
}

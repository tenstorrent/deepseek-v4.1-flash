// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// NoC multicast stress (mcast_stress.cpp), shared by the host and the BRISC image: each worker takes a role, the
// multicasters broadcasting as the EP32 hubs do (ep32_fw.cpp, ep32_hub) beside DRAM readers streaming as the attention
// and qkv readers do, until the host posts `stop`. Every worker counts its rounds in its result, so that the host sees
// one stop advancing. It starts once the host has written `start` and the tile's wall clock has reached it.
#pragma once

#include <stdint.h>

#define TT_MCAST_STRESS_CONFIG_ADDR 0x8000u
#define TT_MCAST_STRESS_RESULT_ADDR 0x8100u
#define TT_MCAST_STRESS_RING_ADDR 0x10000u
#define TT_MCAST_STRESS_RING_BYTES 0x100000u
#define TT_MCAST_STRESS_SRC_ADDR 0x110000u
#define TT_MCAST_STRESS_DST_ADDR 0x140000u
#define TT_MCAST_STRESS_MAX_BYTES 0x30000u
#define TT_MCAST_STRESS_MAX_DEPTH 16u
// The multicasts' transaction ID, the writers' and the pollers'.
#define TT_MCAST_STRESS_ID 1u
#define TT_MCAST_STRESS_WRITE_ID 2u
#define TT_MCAST_STRESS_POLL_ID 3u

#define TT_MCAST_STRESS_IDLE 0u
#define TT_MCAST_STRESS_MCAST 1u
#define TT_MCAST_STRESS_READ 2u
#define TT_MCAST_STRESS_WRITE 3u
#define TT_MCAST_STRESS_POLL 4u

// Multicaster flags.
#define TT_MCAST_STRESS_RESERVE 1u  // NOC_CMD_PATH_RESERVE.
#define TT_MCAST_STRESS_LOOPBACK 2u // NOC_CMD_BRCST_SRC_INCLUDE.
#define TT_MCAST_STRESS_FLAG 4u     // A 4-byte ready flag on the first NoC after each round's data, as hubs send.
#define TT_MCAST_STRESS_LINKED 8u   // Each NoC's requests of a round one transaction (NOC_CMD_VC_LINKED).
// Writer flags.
#define TT_MCAST_STRESS_ACKED 16u // A round waits for its writes' acknowledgements, not only for their data sent.

struct TtMcastStressConfig {
    uint32_t nonce;
    uint32_t start; // Wall clock, low word; 0 until the host releases the chip's workers.
    uint32_t stop;  // Nonzero once the host ends the run.
    uint32_t role;
    // A multicaster's round: `bytes` from the source to every worker of rect[n] (tt_noc_rect of NoC n, 0 for a NoC it
    // leaves out, tiles[n] of them acknowledging) on each NoC, NoC 1 first, in requests of `packet` bytes.
    uint32_t rect[2];
    uint32_t tiles[2];
    uint32_t bytes;
    uint32_t packet;
    uint32_t flags;
    // A reader's round: `bytes` of DRAM at `coord` from `addr` in pieces of `piece`, `depth` in flight on NoC `noc`. A
    // writer's: `bytes` from the source to DRAM at `coord` from `addr` in ordered writes of `piece` (as dsv41's unit
    // copies), then its data sent or, TT_MCAST_STRESS_ACKED, acknowledged. A poller's: `bytes` from `addr` of tile
    // `coord`, one read at a time (as a summer polls).
    uint32_t noc;
    uint32_t coord;
    uint32_t addr;
    uint32_t piece;
    uint32_t depth;
};

struct TtMcastStressResult {
    uint32_t nonce;  // The run's once the worker has stopped.
    uint32_t rounds; // Rounds done so far.
};

// A host run's setup (mcast-stress): the multicasters' flags (by default as ep32_fw.cpp's broadcast_send), which of the
// wave layer's broadcasters broadcast (bit i: the i-th, tt_mcast_stress.cpp), each one's bytes a round on a NoC (0: its
// own) in requests of `packet`, then how many of the other workers write DRAM (`write_bytes` a round in writes of
// `write_piece` on NoC write_noc, acknowledged with `acked`) and poll the chip's first worker (16 B a read on NoC
// poll_noc), and how many of the rest read DRAM (UINT32_MAX: all), on NoC reader_noc in pieces of `piece`.
struct TtMcastStressOptions {
    uint32_t flags = TT_MCAST_STRESS_RESERVE | TT_MCAST_STRESS_LOOPBACK | TT_MCAST_STRESS_FLAG | TT_MCAST_STRESS_LINKED;
    uint32_t casters = 31u;
    uint32_t bytes = 0;
    uint32_t packet = 8192u;
    uint32_t readers = UINT32_MAX;
    uint32_t reader_noc = 0;
    uint32_t piece = 8192u;
    uint32_t writers = 0;
    uint32_t write_bytes = 102400u;
    uint32_t write_piece = 16384u;
    uint32_t write_noc = 0;
    uint32_t acked = 0;
    uint32_t pollers = 0;
    uint32_t poll_noc = 0;
    uint32_t seconds = 20;
    uint32_t runs = 1;
};

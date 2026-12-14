// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// DRAM bench (dram_bench.cpp), shared by the host and the BRISC image: a worker streams `bytes` of DRAM at NoC
// coordinate `coord`, pieces of `piece` bytes `stride` apart from `addr`, into a ring of `depth` requests in its L1,
// over NoC 0. It starts once the
// host has written `start` and the tile's wall clock has reached it, so a chip's workers start together.
#pragma once

#include <stdint.h>

#define TT_DRAM_BENCH_CONFIG_ADDR 0x8000u
#define TT_DRAM_BENCH_RESULT_ADDR 0x8100u
#define TT_DRAM_BENCH_RING_ADDR 0x10000u
#define TT_DRAM_BENCH_RING_BYTES 0x100000u
// One NoC transaction id per request in flight.
#define TT_DRAM_BENCH_MAX_DEPTH 16u
#define TT_DRAM_BENCH_MAX_PIECE 16384u

struct TtDramBenchConfig {
    uint32_t nonce;
    uint32_t coord;
    uint32_t addr;
    uint32_t bytes;
    uint32_t piece;
    uint32_t stride;
    uint32_t depth;
    uint32_t start; // Wall clock, low word; 0 until the host releases the chip's workers.
    uint32_t addr_mid; // The source address's bits 32 to 63: 0 in DRAM, a pinned host page's above it (host-read-bench).
};

struct TtDramBenchResult {
    uint32_t nonce;
    uint32_t start; // Wall clock when the first request went out.
    uint32_t end;   // Wall clock when the last request's data had landed.
};

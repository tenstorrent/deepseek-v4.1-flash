// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// NoC requests from a RISCV through its tile's NIU, on the NoC whose registers start at `noc` (NOC0_BASE or NOC1_BASE):
// reads on command buffer 0, writes on command buffer 1, atomics on command buffer 2 (tt-isa-documentation
// BlackholeA0/NoC/ MemoryMap.md, Atomics.md).
#pragma once

#include <stdint.h>

#include "fw/ckernel_ops.h"
#include "fw/constants.h"
#include "fw/fw.h"

#define NOC_COUNTERS 0x200u
#define NOC_REQS_OUTSTANDING_ID0 16u
#define NOC_WRITE_REQS_OUTGOING_ID0 32u
#define NOC_READ_BUF 0u
#define NOC_WRITE_BUF 1u
#define NOC_ATOMIC_BUF 2u
#define NOC_CMD_RD 0x0u
#define NOC_CMD_AT 0x1u
#define NOC_CMD_WR 0x2u
#define NOC_CMD_RESP_MARKED 0x10u
#define NOC_CMD_BRCST_PACKET 0x20u
#define NOC_CMD_VC_LINKED 0x40u
#define NOC_CMD_VC_STATIC 0x80u
#define NOC_CMD_PATH_RESERVE 0x100u
#define NOC_CMD_BRCST_SRC_INCLUDE 0x20000u
// With NOC_CMD_VC_STATIC, the virtual channel's buddy bit (bit 13) and class bits (14 and 15) (NoC/MemoryMap.md).
#define NOC_CMD_STATIC_VC(vc) ((vc) << 13)
// Counter NIU_MST_WR_ACK_RECEIVED, and the register that clears transaction IDs' outstanding counts (NoC/Counters.md;
// Blackhole's NoC/MemoryMap.md, as Wormhole's sits at 0x050).
#define NOC_WRITE_ACKS 1u
#define NOC_CLEAR_OUTSTANDING 0x060u
// A packet carries at most this many bytes; the NIU splits longer writes (NoC/Counters.md, Automatic request
// splitting).
#define NOC_PACKET_BYTES TT_NOC_PACKET_BYTES

// NoC 1's registers for a nonzero `noc`, else NoC 0's.
static inline uint32_t noc_base(uint32_t noc) {
    return noc ? NOC1_BASE : NOC0_BASE;
}

static inline void noc_wr(uint32_t noc, uint32_t buf, uint32_t reg, uint32_t value) {
    PHYS_WR32(noc + buf * NOC_CMD_BUF_OFFSET + reg, value);
}

static inline void noc_wait_accepted(uint32_t noc, uint32_t buf) {
    while (PHYS_RD32(noc + buf * NOC_CMD_BUF_OFFSET + NOC_CMD_CTRL)) {
    }
}

// Whether command buffer `buf` has taken its last command, and so is free for another.
static inline bool noc_accepted(uint32_t noc, uint32_t buf) {
    return !PHYS_RD32(noc + buf * NOC_CMD_BUF_OFFSET + NOC_CMD_CTRL);
}

static inline uint32_t noc_local_coord(uint32_t noc) {
    return PHYS_RD32(noc + NOC_ID_LOGICAL) & 0xFFFu;
}

// Requests still outstanding under transaction `id` (NoC/Counters.md: 8 bits, so keep fewer than 256 in flight).
static inline bool noc_idle(uint32_t noc, uint32_t id) {
    return !(PHYS_RD32(noc + NOC_COUNTERS + (NOC_REQS_OUTSTANDING_ID0 + id) * 4u) & 0xFFu);
}

// Whether every write under transaction `id` has read its data out of L1, so that its source may be reused, acked or
// not (NoC/Counters.md, NIU_MST_WRITE_REQS_OUTGOING_ID).
static inline bool noc_writes_sent(uint32_t noc, uint32_t id) {
    return !(PHYS_RD32(noc + NOC_COUNTERS + (NOC_WRITE_REQS_OUTGOING_ID0 + id) * 4u) & 0xFFu);
}

// Waits until the acknowledged writes and atomics under `id` are done. Reading back both initiators' NOC_CMD_CTRL
// first orders the counter read after the last request (NoC/Counters.md).
static inline void noc_wait_done(uint32_t noc, uint32_t id) {
    noc_wait_accepted(noc, NOC_WRITE_BUF);
    noc_wait_accepted(noc, NOC_ATOMIC_BUF);
    while (!noc_idle(noc, id)) {
    }
}

// Waits until the reads under `id` have landed.
static inline void noc_wait_reads(uint32_t noc, uint32_t id) {
    noc_wait_accepted(noc, NOC_READ_BUF);
    while (!noc_idle(noc, id)) {
    }
}

// Local [dst, dst + bytes) receives [src, src + bytes) at `coord` on command buffer `buf`, under transaction `id`;
// `local` is noc_local_coord(noc).
static inline void noc_read_on(uint32_t noc, uint32_t buf, uint32_t local, uint32_t coord, uint32_t src, uint32_t dst,
                               uint32_t bytes, uint32_t id) {
    noc_wait_accepted(noc, buf);
    noc_wr(noc, buf, NOC_CTRL, NOC_CMD_RD);
    noc_wr(noc, buf, NOC_TARG_ADDR_LO, src);
    noc_wr(noc, buf, NOC_TARG_ADDR_MID, 0u);
    noc_wr(noc, buf, NOC_TARG_ADDR_HI, coord);
    noc_wr(noc, buf, NOC_RET_ADDR_LO, dst);
    noc_wr(noc, buf, NOC_RET_ADDR_MID, 0u);
    noc_wr(noc, buf, NOC_RET_ADDR_HI, local);
    noc_wr(noc, buf, NOC_PACKET_TAG, id << 10);
    noc_wr(noc, buf, NOC_AT_LEN_BE, bytes);
    noc_wr(noc, buf, NOC_CMD_CTRL, 1u);
}

static inline void noc_read(uint32_t noc, uint32_t local, uint32_t coord, uint32_t src, uint32_t dst, uint32_t bytes,
                            uint32_t id) {
    noc_read_on(noc, NOC_READ_BUF, local, coord, src, dst, bytes, id);
}

// A write request on command buffer `buf`.
static inline void noc_write_ctrl_on(uint32_t noc, uint32_t buf, uint32_t ctrl, uint32_t local, uint32_t coord,
                                     uint32_t dst, uint32_t src, uint32_t bytes, uint32_t id) {
    noc_wait_accepted(noc, buf);
    noc_wr(noc, buf, NOC_CTRL, ctrl);
    noc_wr(noc, buf, NOC_TARG_ADDR_LO, src);
    noc_wr(noc, buf, NOC_TARG_ADDR_MID, 0u);
    noc_wr(noc, buf, NOC_TARG_ADDR_HI, local);
    noc_wr(noc, buf, NOC_RET_ADDR_LO, dst);
    noc_wr(noc, buf, NOC_RET_ADDR_MID, 0u);
    noc_wr(noc, buf, NOC_RET_ADDR_HI, coord);
    noc_wr(noc, buf, NOC_PACKET_TAG, id << 10);
    noc_wr(noc, buf, NOC_AT_LEN_BE, bytes);
    noc_wr(noc, buf, NOC_CMD_CTRL, 1u);
}

static inline void noc_write_ctrl(uint32_t noc, uint32_t ctrl, uint32_t local, uint32_t coord, uint32_t dst,
                                  uint32_t src, uint32_t bytes, uint32_t id) {
    noc_write_ctrl_on(noc, NOC_WRITE_BUF, ctrl, local, coord, dst, src, bytes, id);
}

// [dst, dst + bytes) at `coord` receives local [src, src + bytes); acknowledged under `id` when `acked`. Never inline:
// inline writes to L1 are unsafe on Blackhole (NoC/MemoryMap.md, NOC_CMD_WR_INLINE).
static inline void noc_write(uint32_t noc, uint32_t local, uint32_t coord, uint32_t dst, uint32_t src, uint32_t bytes,
                             uint32_t id, bool acked) {
    noc_write_ctrl(noc, NOC_CMD_WR | (acked ? NOC_CMD_RESP_MARKED : 0u), local, coord, dst, src, bytes, id);
}

// An acknowledged noc_write on a static virtual channel: such writes from one tile to another land in the order issued
// (WormholeB0/NoC/Ordering.md), so a count posted again and again never goes back.
static inline void noc_write_ordered_on(uint32_t noc, uint32_t buf, uint32_t local, uint32_t coord, uint32_t dst,
                                        uint32_t src, uint32_t bytes, uint32_t id) {
    noc_write_ctrl_on(noc, buf, NOC_CMD_WR | NOC_CMD_RESP_MARKED | NOC_CMD_VC_STATIC | NOC_CMD_STATIC_VC(0u), local,
                      coord, dst, src, bytes, id);
}

static inline void noc_write_ordered(uint32_t noc, uint32_t local, uint32_t coord, uint32_t dst, uint32_t src,
                                     uint32_t bytes, uint32_t id) {
    noc_write_ordered_on(noc, NOC_WRITE_BUF, local, coord, dst, src, bytes, id);
}

// Write acknowledgements received; reading NOC_CMD_CTRL first orders the read after the last request (NoC/Counters.md).
static inline uint32_t noc_write_acks(uint32_t noc) {
    PHYS_RD32(noc + NOC_WRITE_BUF * NOC_CMD_BUF_OFFSET + NOC_CMD_CTRL);
    return PHYS_RD32(noc + NOC_COUNTERS + NOC_WRITE_ACKS * 4u);
}

// Every tile of `rect` (tt_noc_rect) receives the write, the initiator too if it is one of them. Without `reserve` its
// path is not reserved first, and software keeps broadcasts that could contend off the same NoC (NoC/MemoryMap.md,
// NOC_CMD_PATH_RESERVE). With `linked` the next request continues this one's transaction, on its path and virtual
// channel (NOC_CMD_VC_LINKED). Each tile acknowledges each request (noc_write_acks), which leaves `id`'s outstanding
// count unusable until it is cleared (noc_clear_outstanding).
static inline void noc_multicast_on(uint32_t noc, uint32_t buf, uint32_t local, uint32_t rect, uint32_t dst,
                                    uint32_t src, uint32_t bytes, uint32_t id, bool reserve, bool linked) {
    const uint32_t ctrl = NOC_CMD_WR | NOC_CMD_RESP_MARKED | NOC_CMD_BRCST_PACKET | NOC_CMD_BRCST_SRC_INCLUDE |
                          (reserve ? NOC_CMD_PATH_RESERVE : 0u) | (linked ? NOC_CMD_VC_LINKED : 0u);
    noc_write_ctrl_on(noc, buf, ctrl, local, rect, dst, src, bytes, id);
}

static inline void noc_multicast(uint32_t noc, uint32_t local, uint32_t rect, uint32_t dst, uint32_t src,
                                 uint32_t bytes, uint32_t id, bool reserve, bool linked) {
    noc_multicast_on(noc, NOC_WRITE_BUF, local, rect, dst, src, bytes, id, reserve, linked);
}

// Transaction `id`'s outstanding count (NoC/Counters.md): a broadcast request counts it up once and each tile's
// acknowledgement down once.
static inline uint32_t noc_outstanding(uint32_t noc, uint32_t id) {
    return PHYS_RD32(noc + NOC_COUNTERS + (NOC_REQS_OUTSTANDING_ID0 + id) * 4u) & 0xFFu;
}

// Waits until `requests` broadcast requests from command buffer `buf` under transaction `id`, issued while its count
// stood at `before`, are acknowledged by each of `tiles` tiles; requests * tiles below 256.
static inline void noc_wait_broadcast(uint32_t noc, uint32_t buf, uint32_t id, uint32_t before, uint32_t requests,
                                      uint32_t tiles) {
    noc_wait_accepted(noc, buf);
    while (((before + requests - noc_outstanding(noc, id)) & 0xFFu) < requests * tiles) {
    }
}

static inline void noc_clear_outstanding(uint32_t noc, uint32_t id) {
    PHYS_WR32(noc + NOC_CLEAR_OUTSTANDING, 1u << id);
}

// The word at `addr` (L1) on `coord` gains `value`; its previous value lands at local `result` under transaction `id`,
// issued on command buffer `buf`.
static inline void noc_atomic_add_on(uint32_t noc, uint32_t buf, uint32_t local, uint32_t coord, uint32_t addr,
                                     uint32_t result, uint32_t value, uint32_t id) {
    noc_wait_accepted(noc, buf);
    noc_wr(noc, buf, NOC_CTRL, NOC_CMD_AT | NOC_CMD_RESP_MARKED);
    noc_wr(noc, buf, NOC_TARG_ADDR_LO, addr);
    noc_wr(noc, buf, NOC_TARG_ADDR_MID, 0u);
    noc_wr(noc, buf, NOC_TARG_ADDR_HI, coord);
    noc_wr(noc, buf, NOC_RET_ADDR_LO, result);
    noc_wr(noc, buf, NOC_RET_ADDR_MID, 0u);
    noc_wr(noc, buf, NOC_RET_ADDR_HI, local);
    noc_wr(noc, buf, NOC_PACKET_TAG, id << 10);
    noc_wr(noc, buf, NOC_AT_LEN_BE, NOC_AT_INCR_GET | ((addr >> 2) & 3u));
    noc_wr(noc, buf, NOC_AT_DATA, value);
    noc_wr(noc, buf, NOC_CMD_CTRL, 1u);
}

static inline void noc_atomic_add(uint32_t noc, uint32_t local, uint32_t coord, uint32_t addr, uint32_t result,
                                  uint32_t value, uint32_t id) {
    noc_atomic_add_on(noc, NOC_ATOMIC_BUF, local, coord, addr, result, value, id);
}

static inline void noc_atomic_increment(uint32_t noc, uint32_t local, uint32_t coord, uint32_t addr, uint32_t result,
                                        uint32_t id) {
    noc_atomic_add(noc, local, coord, addr, result, 1u, id);
}

// Initiator `buf` reserved for writes from this tile to `coord`: the fields that stay put are written once, and
// noc_write_reserved fills in the rest (tt-isa-documentation BlackholeA0/NoC/MemoryMap.md, NIU Request Initiators).
static inline void noc_reserve_writes(uint32_t noc, uint32_t buf, uint32_t local, uint32_t coord, bool acked) {
    noc_wait_accepted(noc, buf);
    noc_wr(noc, buf, NOC_CTRL, NOC_CMD_WR | (acked ? NOC_CMD_RESP_MARKED : 0u));
    noc_wr(noc, buf, NOC_TARG_ADDR_MID, 0u);
    noc_wr(noc, buf, NOC_TARG_ADDR_HI, local);
    noc_wr(noc, buf, NOC_RET_ADDR_MID, 0u);
    noc_wr(noc, buf, NOC_RET_ADDR_HI, coord);
}

// Read initiator `buf` reserved for reads from `coord` into local L1 under transaction `id` (noc_read_reserved), the
// rest of its setup left alone between them.
static inline void noc_reserve_reads(uint32_t noc, uint32_t buf, uint32_t local, uint32_t coord, uint32_t id) {
    noc_wait_accepted(noc, buf);
    noc_wr(noc, buf, NOC_CTRL, NOC_CMD_RD);
    noc_wr(noc, buf, NOC_TARG_ADDR_MID, 0u);
    noc_wr(noc, buf, NOC_TARG_ADDR_HI, coord);
    noc_wr(noc, buf, NOC_RET_ADDR_MID, 0u);
    noc_wr(noc, buf, NOC_RET_ADDR_HI, local);
    noc_wr(noc, buf, NOC_PACKET_TAG, id << 10);
}

// The reserved read initiator's next reads (noc_reserve_reads) come from `coord`.
static inline void noc_retarget_reads(uint32_t noc, uint32_t buf, uint32_t coord) {
    noc_wait_accepted(noc, buf);
    noc_wr(noc, buf, NOC_TARG_ADDR_HI, coord);
}

static inline void noc_read_reserved(uint32_t noc, uint32_t buf, uint32_t src, uint32_t dst, uint32_t bytes) {
    noc_wait_accepted(noc, buf);
    noc_wr(noc, buf, NOC_TARG_ADDR_LO, src);
    noc_wr(noc, buf, NOC_RET_ADDR_LO, dst);
    noc_wr(noc, buf, NOC_AT_LEN_BE, bytes);
    noc_wr(noc, buf, NOC_CMD_CTRL, 1u);
}

// noc_reserve_reads for reads of `bytes` each (noc_read_next): a read then writes its two addresses only.
static inline void noc_reserve_reads_of(uint32_t noc, uint32_t buf, uint32_t local, uint32_t coord, uint32_t id,
                                        uint32_t bytes) {
    noc_reserve_reads(noc, buf, local, coord, id);
    noc_wr(noc, buf, NOC_AT_LEN_BE, bytes);
}

static inline void noc_read_next(uint32_t noc, uint32_t buf, uint32_t src, uint32_t dst) {
    noc_wait_accepted(noc, buf);
    noc_wr(noc, buf, NOC_TARG_ADDR_LO, src);
    noc_wr(noc, buf, NOC_RET_ADDR_LO, dst);
    noc_wr(noc, buf, NOC_CMD_CTRL, 1u);
}

// noc_reserve_writes, acknowledged, on a static virtual channel: its writes to one tile land in the order issued
// (noc_write_ordered).
static inline void noc_reserve_ordered_writes(uint32_t noc, uint32_t buf, uint32_t local) {
    noc_reserve_writes(noc, buf, local, 0u, true);
    noc_wr(noc, buf, NOC_CTRL, NOC_CMD_WR | NOC_CMD_RESP_MARKED | NOC_CMD_VC_STATIC | NOC_CMD_STATIC_VC(0u));
}

static inline void noc_write_reserved(uint32_t noc, uint32_t buf, uint32_t dst, uint32_t src, uint32_t bytes,
                                      uint32_t id) {
    noc_wait_accepted(noc, buf);
    noc_wr(noc, buf, NOC_TARG_ADDR_LO, src);
    noc_wr(noc, buf, NOC_RET_ADDR_LO, dst);
    noc_wr(noc, buf, NOC_PACKET_TAG, id << 10);
    noc_wr(noc, buf, NOC_AT_LEN_BE, bytes);
    noc_wr(noc, buf, NOC_CMD_CTRL, 1u);
}

// noc_reserve_writes on a static virtual channel, unacknowledged, for noc_write_reserved_tagged_to: its writes to one
// tile land in the order issued (noc_write_ordered), they leave NOC_WRITE_ACKS to the tile's other initiators, and
// noc_writes_sent tells when their sources are free.
static inline void noc_reserve_ordered_unacked_writes(uint32_t noc, uint32_t buf, uint32_t local) {
    noc_reserve_writes(noc, buf, local, 0u, false);
    noc_wr(noc, buf, NOC_CTRL, NOC_CMD_WR | NOC_CMD_VC_STATIC | NOC_CMD_STATIC_VC(0u));
}

// noc_reserve_writes, acknowledged, for writes of `bytes` under transaction `id` by noc_write_reserved_again.
static inline void noc_reserve_sized_writes(uint32_t noc, uint32_t buf, uint32_t local, uint32_t bytes, uint32_t id) {
    noc_reserve_writes(noc, buf, local, 0u, true);
    noc_wr(noc, buf, NOC_PACKET_TAG, id << 10);
    noc_wr(noc, buf, NOC_AT_LEN_BE, bytes);
}

// noc_write_reserved_to with the write's length, under transaction `id`.
static inline void noc_write_reserved_tagged_to(uint32_t noc, uint32_t buf, uint32_t coord, uint32_t dst, uint32_t src,
                                                uint32_t bytes, uint32_t id) {
    noc_wait_accepted(noc, buf);
    noc_wr(noc, buf, NOC_RET_ADDR_HI, coord);
    noc_wr(noc, buf, NOC_TARG_ADDR_LO, src);
    noc_wr(noc, buf, NOC_RET_ADDR_LO, dst);
    noc_wr(noc, buf, NOC_PACKET_TAG, id << 10);
    noc_wr(noc, buf, NOC_AT_LEN_BE, bytes);
    noc_wr(noc, buf, NOC_CMD_CTRL, 1u);
}

// noc_write_reserved_again to `coord`, with one wait for the initiator: each wait reads CMD_CTRL over the NoC
// register path, about 10 cycles even when the initiator is free.
static inline void noc_write_reserved_to(uint32_t noc, uint32_t buf, uint32_t coord, uint32_t dst, uint32_t src) {
    noc_wait_accepted(noc, buf);
    noc_wr(noc, buf, NOC_RET_ADDR_HI, coord);
    noc_wr(noc, buf, NOC_TARG_ADDR_LO, src);
    noc_wr(noc, buf, NOC_RET_ADDR_LO, dst);
    noc_wr(noc, buf, NOC_CMD_CTRL, 1u);
}

// The reserved initiator's last write again, to `coord`.
static inline void noc_write_reserved_again_to(uint32_t noc, uint32_t buf, uint32_t coord) {
    noc_wait_accepted(noc, buf);
    noc_wr(noc, buf, NOC_RET_ADDR_HI, coord);
    noc_wr(noc, buf, NOC_CMD_CTRL, 1u);
}

static inline void noc_write_reserved_again(uint32_t noc, uint32_t buf, uint32_t dst, uint32_t src) {
    noc_wait_accepted(noc, buf);
    noc_wr(noc, buf, NOC_TARG_ADDR_LO, src);
    noc_wr(noc, buf, NOC_RET_ADDR_LO, dst);
    noc_wr(noc, buf, NOC_CMD_CTRL, 1u);
}

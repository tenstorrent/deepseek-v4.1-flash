// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// General firmware helpers/constants that are minimally project-specific and likely to be useful for
// arbitrary device-side code (e.g. other workloads or probes)
#pragma once

#include <stdint.h>

#define PHYS_RD32(addr) (*(volatile uint32_t *)(addr))
#define PHYS_WR32(addr, data)                                                                                          \
    do {                                                                                                               \
        *(volatile uint32_t *)(addr) = data;                                                                           \
    } while (0)

#define FENCE() __asm__ volatile("fence rw, rw" ::: "memory")

#define NOC0_BASE 0xFFB20000u
#define NOC1_BASE 0xFFB30000u
#define WALL_CLOCK 0xFFB121F0u // WALL_CLOCK_0: the low word of the tile's wall clock.
#define NOC_OVERLAY_BASE 0xFFB40000u
#define TENSIX_REGFILE_BASE 0xFFE00000u
#define TENSIX_INST_BASE 0xFFE40000u
#define TENSIX_CFG_BASE 0xFFEF0000u

#define NOC_TARG_ADDR_LO 0x000u
#define NOC_TARG_ADDR_MID 0x004u
#define NOC_TARG_ADDR_HI 0x008u
#define NOC_RET_ADDR_LO 0x00Cu
#define NOC_RET_ADDR_MID 0x010u
#define NOC_RET_ADDR_HI 0x014u
#define NOC_PACKET_TAG 0x018u
#define NOC_CTRL 0x01Cu
#define NOC_AT_LEN_BE 0x020u
#define NOC_AT_DATA 0x028u
#define NOC_CMD_CTRL 0x040u
#define NOC_ID_LOGICAL 0x148u

#define NOC_CMD_BUF_OFFSET 0x800u
#define NOC_AT_INCR_GET 0x107Cu // NOC_AT_WRAP(31) | NOC_AT_INS_INCR_GET

#define STALL_SYNC (1 << 1)
#define STALL_PACK (1 << 2)
#define STALL_UNPACK (1 << 3)
#define STALL_THCON (1 << 5)
#define STALL_MATH (1 << 6)
#define STALL_CFG (1 << 7)
#define STALL_SFPU (1 << 8)
#define WAIT_UNPACK0 (1 << 1)
#define WAIT_UNPACK1 (1 << 2)
#define WAIT_PACK (1 << 3)
#define WAIT_FPU (1 << 4)
#define WAIT_SFPU (1 << 11)
// SEMWAIT conditions: keep waiting while a selected semaphore is 0, or at its max.
#define SEM_WHILE_ZERO (1 << 0)
#define SEM_WHILE_MAX (1 << 1)
#define SEMWAIT_WHILE_ZERO 1u
#define SEMWAIT_WHILE_MAX 2u

#define SOFT_RESET 0xFFB121B0u
#define SOFT_RESET_TRISC(i) (0x1000u << (i))
#define TRISC_RESET_PC(i) (0xFFB12228u + 4u * (i))
#define TRISC_RESET_PC_OVERRIDE 0xFFB12234u
#define SOFT_RESET_NCRISC (1u << 18)
#define NCRISC_RESET_PC 0xFFB12238u
#define NCRISC_RESET_PC_OVERRIDE 0xFFB1223Cu
// BRISC pushes to TRISC i's PCBuf at PC_BUF(i); a TRISC pops its own at PC_BUF(0).
#define PC_BUF(i) (0xFFE80000u + 0x10000u * (i))
// Mailboxes between BRISC (0) and TRISC i (1 + i), Mailboxes.md: a RISCV pushes to core c at MAILBOX(c) and pops
// what core c pushed it at MAILBOX(c), or reads at MAILBOX(c) + 4 whether there is any. A writer holds 4 values at
// most across its mailboxes.
#define MAILBOX(c) (0xFFEC0000u + 0x1000u * (c))
#define MAILBOX_BRISC 0u
#define MAILBOX_TRISC(i) (1u + (i))

enum class DataFormat : uint32_t {
    FP32 = 0u,
    TF32 = 4u,
    BF16 = 5u,
    BFP8 = 6u,
    BFP4 = 7u
};

enum class L1Base : uint32_t {
    Pack = 69,
    Unpack0 = 76,
    Unpack1 = 124
};

static inline void tensix_instruction(uint32_t instruction) {
    // Replace with __builtin_rvtt_submit(uint32_t opcode) when SFPI supports it:
    // https://github.com/tenstorrent/tt-metal/issues/56906
    // Select after inlining/constant propagation; runtime operands use the instruction port.
    if (__builtin_constant_p(instruction)) {
        INSTRUCTION_WORD(instruction);
    } else {
        PHYS_WR32(TENSIX_INST_BASE, instruction);
    }
}

static inline uint32_t pack_u16(uint32_t low, uint32_t high) {
    if (__builtin_constant_p(low) && __builtin_constant_p(high)) {
        return (low & 0xFFFFu) | (high << 16);
    }
    // BH supports PACK, but not the full Zbkb extension required by GCC's pattern.
    // SFPI support for the BH subset would let us replace this inline assembly:
    // https://github.com/tenstorrent/tt-metal/issues/56904
    uint32_t result;
    __asm__(".insn r 0x33, 4, 0x04, %0, %1, %2" : "=r"(result) : "r"(low), "r"(high));
    return result;
}

// Orders the stores to L1 up to the last one, to `addr`, before what follows, so that a reader told next through
// another memory region (a NoC command, a TX queue, a mailbox) reads them: a fence only emits a store, and the other
// region can overtake it. Reading the word back and consuming the result waits for that store's processing, and L1
// processes one core's stores in order (tt-isa-documentation BlackholeA0/TensixTile/BabyRISCV/MemoryOrdering.md, after
// "There is no general mechanism").
static inline void settle(uint32_t addr) {
    const uint32_t landed = PHYS_RD32(addr);
    __asm__ volatile("" : : "r"(landed));
    FENCE();
}

static inline void store_settled(uint32_t addr, uint32_t value) {
    PHYS_WR32(addr, value);
    settle(addr);
}

// Words a NoC writer leaves in L1 sit behind the L0 data cache, which only a fence flushes (tt-isa-documentation
// BlackholeA0/TensixTile/BabyRISCV/README.md, L0 Data Cache): every poll of one starts with one.
static inline uint32_t poll_word(uint32_t addr) {
    FENCE();
    return PHYS_RD32(addr);
}

// A line {value, nonce} a writer posts again and again: its value once it carries `nonce`, else 0, as of the last
// fence.
static inline uint32_t line_value(uint32_t line, uint32_t nonce) {
    return PHYS_RD32(line + 4u) == nonce ? PHYS_RD32(line) : 0u;
}

static inline uint32_t read_line(uint32_t line, uint32_t nonce) {
    FENCE();
    return line_value(line, nonce);
}

// Copies `bytes` (whole words) from `src` word by word, so that a volatile struct lands in local data RAM without a
// memcpy call.
static inline void copy_words(void *dst, const volatile void *src, uint32_t bytes) {
    for (uint32_t i = 0; i < bytes / 4u; ++i) {
        ((uint32_t *)dst)[i] = ((const volatile uint32_t *)src)[i];
    }
}

// Waits for a NoC writer to set `word` to `value`; the fence keeps each read from hitting a stale cache line.
static inline void wait_for_word(const volatile uint32_t &word, uint32_t value) {
    for (;;) {
        FENCE();
        if (word == value) {
            return;
        }
    }
}

// Waits for NoC counts at `addr` to reach `count`, then zeroes it for its next use.
static inline void take_count(uint32_t addr, uint32_t count) {
    volatile uint32_t &arrived = *(volatile uint32_t *)addr;
    wait_for_word(arrived, count);
    arrived = 0u;
}

// Waits for the host to post a nonzero wall-clock time at `start`, then for the wall clock to reach it; returns the
// time it read when it did.
static inline uint32_t wait_for_start(const volatile uint32_t &start) {
    uint32_t at = 0;
    while (!at) {
        FENCE();
        at = start;
    }
    uint32_t now = PHYS_RD32(WALL_CLOCK);
    while (int32_t(now - at) < 0) {
        now = PHYS_RD32(WALL_CLOCK);
    }
    return now;
}

// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Host <-> device ABI of the DSL firmware: one resident image holding every DSL kernel. The host writes
// a list of kernel calls and their launch arguments into the control block of every core of a launch,
// then the GO word. The firmware runs the calls in order, drains the NOC, and publishes DONE with the
// same GO word. A failed DSL check ends the launch with result 0xDEAD0000 | line and parks the core.
#pragma once

#include <stdint.h>

#define DSL_FW_END 0x1C000u // image limit: text, rodata, data, bss
#define DSL_CTRL_ADDR 0x1C000u
#define DSL_CTRL_SIZE 0x14000u
#define DSL_L1_ALLOC_BASE 0x30000u
#define DSL_L1_END 0x180000u

#define DSL_MAX_CALLS 64u
#define DSL_FAIL 0xDEAD0000u

struct DslCall {
    uint32_t kernel; // index into the generated kernel table
    uint32_t first;  // first launch-argument word of the call in DslCtrl::args
    uint32_t count;  // launch-argument words of the call
    uint32_t reserved;
};

struct DslCtrl {
    uint32_t go;     // written by the host last: a launch sequence number, never 0
    uint32_t done;   // the GO word of the last finished launch, written by the firmware
    uint32_t result; // 0, or the first failing call's result
    uint32_t calls;
    uint32_t cycles; // wall-clock cycles of the launch, NOC drain included
    uint32_t failed_call;
    uint32_t reserved[2];
    DslCall call[DSL_MAX_CALLS];
    uint32_t args[(DSL_CTRL_SIZE - 32u - DSL_MAX_CALLS * sizeof(DslCall)) / 4u];
};

static_assert(sizeof(DslCtrl) == DSL_CTRL_SIZE);
static_assert(DSL_CTRL_ADDR + DSL_CTRL_SIZE <= DSL_L1_ALLOC_BASE);

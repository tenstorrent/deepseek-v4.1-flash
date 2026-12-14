/* SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc. */
/* SPDX-License-Identifier: Apache-2.0 */

ENTRY(_start)

SECTIONS
{
    . = 0;
    .text : {
        KEEP(*(.text.boot))
        boot_end = .;
        /* tt-metal's low L1 layout: a boot jump at 0, the NOC atomic return value at 4, the L1 barrier at 12, and at
           0x10-0x1F the ARC firmware's throttle state (MEM_L1_ARC_FW_SCRATCH), which it writes at any time. */
        . = 0x20;
        *(.text*)
    }
    ASSERT(boot_end <= 4, "BRISC boot code is more than one jump")
    .rodata : {
        *(.rodata*)
        *(.srodata*)
    }
    .data : {
        *(.data*)
        *(.sdata*)
    }
    /* _start zeroes [__bss_start, __bss_end). */
    .bss : {
        __bss_start = .;
        *(.bss*)
        *(.sbss*)
        *(.scommon)
        *(COMMON)
        . = ALIGN(4);
        __bss_end = .;
    }
    ASSERT(. <= 0x1C000, "DSL firmware image (with .bss) overlaps its control block at DSL_CTRL_ADDR")
    /* Nothing runs static constructors: every global must be constant-initialized. */
    .init_array : {
        *(.init_array*)
        *(.ctors*)
    }
    ASSERT(SIZEOF(.init_array) == 0, "DSL firmware has a dynamically initialized global")
}

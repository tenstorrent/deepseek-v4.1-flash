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
    __member_end = .;
    /* An image's tail: the sections its build renames .tail* (tools/image_tail.py), which nothing before it references
       but as __tail_entry, so a tile that never calls that runs on the image up to __member_end. */
    .tail : {
        __tail_entry = .;
        *(.tail.entry)
        *(.tail*)
    }
    __image_end = .;
    /* Each image's link command defines __image_limit, the first L1 byte its data uses, one with a tail
       __member_limit, the first of a tile loaded without it, one with a high part its L1 from __high_start to
       __high_limit, and one with an owners' or a benches' part its L1 from __owner_start to __owner_limit or from
       __bench_start to __bench_limit, and one with a home part its L1 from __home_start to __home_limit. */
    PROVIDE(__member_limit = __image_limit);
    PROVIDE(__high_start = __image_limit);
    PROVIDE(__high_limit = __image_limit);
    PROVIDE(__owner_start = __image_limit);
    PROVIDE(__owner_limit = __image_limit);
    PROVIDE(__bench_start = __image_limit);
    PROVIDE(__bench_limit = __image_limit);
    PROVIDE(__home_start = __image_limit);
    PROVIDE(__home_limit = __image_limit);
    /* An image's home part: the sections its build renames .home* (tools/image_tail.py), all only __home_entry
       reaches, so only a tile that calls that is loaded with it, at __home_start. In the image's file it follows the
       benches' part's whole L1. */
    .home __home_start : AT(__image_limit + (__high_limit - __high_start) + (__owner_limit - __owner_start) +
                            (__bench_limit - __bench_start)) {
        __home_entry = .;
        *(.home.entry)
        *(.home*)
    }
    __home_end = .;
    /* An image's benches' part: the sections its build renames .bench* (tools/image_tail.py), all only __bench_entry
       reaches, so only a tile that calls that is loaded with it, at __bench_start. In the image's file it follows the
       owners' part's whole L1. */
    .bench __bench_start : AT(__image_limit + (__high_limit - __high_start) + (__owner_limit - __owner_start)) {
        __bench_entry = .;
        *(.bench.entry)
        *(.bench*)
    }
    __bench_end = .;
    /* An image's owners' part: the sections its build renames .owner* (tools/image_tail.py), all only __owner_entry
       reaches, so only a tile that calls that is loaded with it, at __owner_start. In the image's file it follows the
       high part's whole L1. */
    .owner __owner_start : AT(__image_limit + (__high_limit - __high_start)) {
        __owner_entry = .;
        *(.owner.entry)
        *(.owner*)
    }
    __owner_end = .;
    /* An image's high part: the sections its build renames .high* (tools/image_tail.py), which nothing else references
       but as __high_entry, so only a tile that calls that is loaded with it, at __high_start. In the image's file it
       lies from __image_limit. */
    .high __high_start : AT(__image_limit) {
        __high_entry = .;
        *(.high.entry)
        *(.high*)
    }
    __high_end = .;
    ASSERT(__member_end <= __member_limit, "BRISC image (with .bss) before its tail reaches __member_limit")
    ASSERT(__image_end <= __image_limit, "BRISC image (with .bss) reaches __image_limit")
    ASSERT(__high_end <= __high_limit, "BRISC image's high part reaches __high_limit")
    ASSERT(__owner_end <= __owner_limit, "BRISC image's owners' part reaches __owner_limit")
    ASSERT(__bench_end <= __bench_limit, "BRISC image's benches' part reaches __bench_limit")
    ASSERT(__home_end <= __home_limit, "BRISC image's home part reaches __home_limit")
}

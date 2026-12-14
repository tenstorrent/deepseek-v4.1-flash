/* SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc. */
/* SPDX-License-Identifier: Apache-2.0 */

/* ERISC1 images load at TT_ETH_FW_ADDR (eth_abi.h); _start comes first, where the reset PC points. */
ENTRY(_start)

SECTIONS
{
    . = 0x6C000;
    .text : {
        *(.text.start)
        *(.text*)
    }
    .rodata : {
        *(.rodata*)
    }
    .data : {
        *(.data*)
    }
    .bss : {
        *(.bss*)
        *(COMMON)
    }
}

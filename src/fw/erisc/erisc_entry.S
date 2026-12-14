// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// ERISC1's stack is the top of its 8 KiB local data RAM at 0xFFB00000.
.section .text.start
.global _start
.extern erisc_main

_start:
    li sp, 0xFFB02000
    call erisc_main
loop:
    j loop

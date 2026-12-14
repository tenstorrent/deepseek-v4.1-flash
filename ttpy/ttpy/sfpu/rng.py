# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The rand fill program (`rng_fill` kernel).

The kernel unpacks the lane page (lane numbers 0..31) to Dst row 0 before the prologue, and keeps
LReg 6 = the row group's first index (page * 1024 + k0 + 32 * group) across row groups: the body
reads it and advances it by 32. Per lane: h = wang(wang(index) ^ k1); the top 24 bits are a uniform
u in [0, 1) (exact), v = low + u * scale (SFPMAD), truncated to bf16 for bf16 outputs, then clamped
to [lo, hi], the extreme representable values inside [low, high).

Every per-call value is a parameter slot (low, scale * 2^-24, lo, hi, k1), loaded by patched
prologue immediates (`fill_slots`), so the program is one of two templates (bf16 / fp32).
"""

from . import ir
from .asm import MODE_FP32, MODE_INT32, Program
from .compile import Env, build
from .ir import Graph, input, load, output, param, pinned, store

FILL_SLOTS = 5


def wang(k):
    """Thomas Wang's 32-bit integer hash (shifts, adds and xors only)."""
    k = ~k + (k << 15)
    k = k ^ k.shr(12)
    k = k + (k << 2)
    k = k ^ k.shr(4)
    k = k + (k << 3) + (k << 11)
    return k ^ k.shr(16)


def fill(bf16):
    """The fill program template (slots: FILL_SLOTS)."""
    p = Program(MODE_FP32)

    def body():
        lane = pinned(load(MODE_INT32, 0)).bits()
        k1 = pinned(param(4)).bits()
        first = input(6).bits()
        h = wang(wang(first + lane) ^ k1)
        output((first + 32).float(), 6)
        u = h.shr(8).signmag_to_float()
        v = u * param(1) + param(0)
        if bf16:
            v = (v.bits() & 0xFFFF0000).float()
        v = v.min(param(3)).max(param(2))
        store(v, MODE_FP32, 0, True, None)

    g, _ = ir.trace(Graph(MODE_FP32, False), body)
    build(p, g, Env([0, 1, 2, 3, 4, 5]))
    return p


def fill_slots(k1, lowb, scaleb, lo, hi):
    return [lowb, scaleb, lo, hi, k1]

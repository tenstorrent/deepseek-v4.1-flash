# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The eltwise unary kernel's program around the ops: the datum is loaded into LReg 0 and stored back
from LReg 0 (the chain-linking contract, `select.link`), subnormal inputs flush to zero, NaN inputs
pass through where the op declares it, results round to bf16 when the output is."""

from .. import ir
from ..asm import MODE_INT32, Program
from ..compile import Env, build
from ..ir import Graph, load, store
from ..math import fix_nan


def ftz(x):
    """Tiles reach Dst unflushed: a subnormal input becomes +0 (zeros keep their sign)."""
    return (x.exponent_field().eq0() & x.mantissa(False).ne0()).select(0.0, x)


def round_bf16_rne(x):
    """x rounded to nearest-even bf16 (the low 16 bits cleared)."""
    b = x.bits()
    half = (b.shr(16) & 1) + 0x7FFF
    return ((b + half) & 0xFFFF0000).float()


def reload_x():
    """The input datum again (re-read from Dst, which still holds the op's input), flushed."""
    x = load(ir.mode(), 0)
    return ftz(x) if ir.mode() != MODE_INT32 else x


def env():
    """Registers of unary programs: LReg 0 (the datum) last."""
    return Env([1, 2, 3, 4, 5, 6, 0])


class Item:
    """One op of a chain."""

    __slots__ = ("f", "exact", "ftz", "nan", "slot_base")

    def __init__(self, f, exact, ftz, nan, slot_base):
        self.f = f
        self.exact = exact
        self.ftz = ftz
        self.nan = nan
        self.slot_base = slot_base


def program(items, mode, round_, unsigned):
    """The program of a chain of ops: load, per op (store between ops, flush, op, NaN pass-through,
    rounding), the final store."""
    p = Program(mode)
    p.in_prologue(lambda p: p.enable_all())

    def body():
        x = load(mode, 0, 0)
        for i, it in enumerate(items):
            if i > 0:
                store(x, mode, 0, False, 0)
            ir.set_slot_base(it.slot_base)
            if mode != MODE_INT32 and it.ftz:
                x = ftz(x)
            inp = x
            y = it.f(x)
            if it.nan and mode != MODE_INT32:
                y = fix_nan(inp, y)
            if round_ and not it.exact:
                y = round_bf16_rne(y)
            x = y
        store(x, mode, 0, True, 0)

    g, _ = ir.trace(Graph(mode, unsigned), body)
    build(p, g, env())
    return p

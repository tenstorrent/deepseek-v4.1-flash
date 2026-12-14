# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Programs for the binary kernel's PROGRAM op: the catalogue and the program around the generators
in `ops` and `backward`.

A generator is a function of the operands (fp32 after the kernel's input conversion, flushed to zero
unless the program takes integers) to the result. The kernel leaves operand k in LReg k and expects
the result in LReg 0; the prologue runs once per row group.
"""

from .. import ir
from ..asm import MODE_FP32, Program, Unknown
from ..compile import Env, build
from ..ir import Graph, input, load, output, store
from ..unary.frame import ftz


class Def:
    """One binary-kernel program as the host runs it (the catalogue of precompiled programs)."""

    __slots__ = ("name", "n", "ftz", "select", "variants")

    def __init__(self, name, n, ftz, select=None, variants=("",)):
        self.name = name
        self.n = n
        self.ftz = ftz
        self.select = select
        self.variants = tuple(variants)

    def sel(self, select, variants):
        self.select = select
        self.variants = tuple(variants)
        return self

    def discrete(self, variants):
        self.variants = tuple(variants)
        return self


def defn(name, n, ftz):
    return Def(name, n, ftz)


def _gens():
    from . import backward, ops
    return list(ops.GENS) + list(backward.GENS)


def _defs():
    from . import backward, ops
    return list(ops.DEFS) + list(backward.DEFS)


def lookup(name):
    """The generator named `name`."""
    for n, g in _gens():
        if n == name:
            return g
    return None


def def_of(name):
    for d in _defs():
        if d.name == name:
            return d
    return None


def catalogue():
    return _defs()


def env():
    """Registers of binary-kernel programs (the operands start in LRegs 0..n-1)."""
    return Env([1, 2, 3, 4, 5, 6, 0], prologue_per_row=True)


def template(name, n_operands, params, flush):
    """The program `name` for n operands with its patch sites (params: the variant of a parametric
    program; float operands are flushed to zero first unless `flush` is false)."""
    g = lookup(name)
    if g is None:
        raise Unknown()
    p = Program(MODE_FP32)
    p.enable_all()

    def body():
        xs = [ftz(input(k)) if flush else input(k) for k in range(n_operands)]
        y = g(xs, params)
        output(y, 0)

    graph, _ = ir.trace(Graph(MODE_FP32, False), body)
    build(p, graph, env())
    return p


def build_program(name, n_operands, params, flush):
    p = template(name, n_operands, params, flush)
    return p.prologue, p.body


# The kernel adds the current row group to every SFPLOAD / SFPSTORE address in a program: operand k
# sits at Dst rows 64k, and rows 192 + 64 s (s = 0..3) are free for spills.

RAW = 4  # SFPLOAD / SFPSTORE mode: raw 32 bits


def reload(k):
    """Operand k as unpacked (before the kernel's int -> float conversion; not flushed)."""
    return load(RAW, 64 * k)


def spill(v, slot):
    """v kept in Dst spill slot s (0..3) instead of a register; read back with `unspill`."""
    store(v, RAW, 192 + 64 * slot, False, None)


def unspill(slot):
    return load(RAW, 192 + 64 * slot)

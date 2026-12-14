# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Eltwise unary programs (the generic unary kernel): the catalogue and the program around the ops
(`frame`); the ops themselves are in `ops`.

Every op is a function of the datum (fp32, or int32 in the integer modes) to the result: the program
loads the datum into LReg 0, runs the op(s) and stores LReg 0 back.
"""

from .. import ir
from ..asm import MODE_BF16, MODE_FP32, MODE_INT32, Program, Unknown
from ..compile import build
from ..ir import Graph, input, output
from ..params import Params
from . import frame

# Data types an op supports (the catalogue: which programs are precompiled).
DT_F = 1  # bf16 / fp32 / bfp8 (Dst modes bf16, fp32, fp32 -> bf16)
DT_I = 2  # int32
DT_U = 4  # uint32 (and the narrow-unsigned programs for uint16 / uint8)


class UnaryDef:
    """One unary op: how its program is shaped and selected.

    build(x, params) -> y; select(mode, unsigned, params, slots) -> variant key (parametric ops)."""

    __slots__ = ("name", "build", "exact", "ftz", "nan_passthrough", "select", "variants", "dtypes")

    def __init__(self, name, build, exact, ftz, nan, select=None, variants=("",), dtypes=DT_F):
        self.name = name
        self.build = build
        self.exact = exact
        self.ftz = ftz
        self.nan_passthrough = nan
        self.select = select
        self.variants = tuple(variants)
        self.dtypes = dtypes

    def sel(self, select, variants):
        self.select = select
        self.variants = tuple(variants)
        return self

    def discrete(self, variants):
        self.variants = tuple(variants)
        return self

    def dt(self, dtypes):
        self.dtypes = dtypes
        return self

    def modes(self):
        """The (Dst mode, bf16 rounding, uint32) combinations the op's programs exist for."""
        out = []
        if self.dtypes & DT_F:
            out += [(MODE_BF16, True, False), (MODE_FP32, False, False), (MODE_FP32, True, False)]
        if self.dtypes & DT_I:
            out.append((MODE_INT32, False, False))
        if self.dtypes & DT_U:
            out.append((MODE_INT32, False, True))
        return out


_BY_NAME = None


def lookup(name):
    """The op named `name`, or None."""
    global _BY_NAME
    if _BY_NAME is None:
        from .ops import OPS
        by = {}
        for d in OPS:
            by.setdefault(d.name, d)
        _BY_NAME = by
    return _BY_NAME.get(name)


def all_ops():
    from .ops import OPS
    return OPS


def program_template(items, mode, round_bf16, unsigned):
    """The template of a chain of (op name, build params, first parameter slot) items, with its patch
    sites (parametric ops get their variant in the params and number their slots from the item's
    first slot)."""
    defs = []
    for name, _, _ in items:
        d = lookup(name)
        if d is None:
            raise Unknown()
        defs.append(d)
    frame_items = []
    for (name, ps, base), d in zip(items, defs):
        frame_items.append(frame.Item(lambda x, d=d, ps=ps: d.build(x, ps), d.exact, d.ftz, d.nan_passthrough, base))
    return frame.program(frame_items, mode, round_bf16, unsigned)


def program_items(items, mode, round_bf16, unsigned):
    p = program_template([(n, ps, 0) for n, ps in items], mode, round_bf16, unsigned)
    return p.prologue, p.body


def program(name, mode, round_bf16, params, unsigned):
    return program_items([(name, params)], mode, round_bf16, unsigned)


def narrow_template(name, params):
    """The op's integer program for 16 / 8-bit unsigned tiles, run by the binary kernel's PROGRAM op
    (which widens them): no load / store, the datum is LReg 0."""
    from .. import binary
    d = lookup(name)
    if d is None:
        raise Unknown()
    p = Program(MODE_INT32)
    p.enable_all()

    def body():
        y = d.build(input(0), params)
        output(y, 0)

    g, _ = ir.trace(Graph(MODE_INT32, True), body)
    build(p, g, binary.env())
    return p


def narrow_program(name, params):
    p = narrow_template(name, params)
    return p.prologue, p.body


def variant_params(key):
    """The build params of a variant key `k=v,...` (string / bool values)."""
    items = []
    for kv in key.split(","):
        if not kv:
            continue
        k, _, v = kv.partition("=")
        items.append((k, True if v == "true" else False if v == "false" else v))
    return Params(items)

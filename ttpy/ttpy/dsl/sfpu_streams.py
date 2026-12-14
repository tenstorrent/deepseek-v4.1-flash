# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""SFPU streams the DSL names, and the DSL's `@sfpu` sections.

The caller-constant placeholders, how a stream written as values is built (`stream_ex`, on ttpy.sfpu),
and the parameterized stream tables the DSL's `streams.NAME(...)` catalog names (CATALOG: part of the
declared runtime surface).

An `@sfpu` section of a kernel is lowered by the front end (front.py `sfpu_def`) to an `SfpuSection`:
statements over expression trees, evaluated here directly on ttpy.sfpu's value IR (`ir.trace`) and
compiled in-process (`SfpuSection.program`).
"""

from ..sfpu import ir, math
from ..sfpu.asm import MODE_FP32, Program
from ..sfpu.compile import Env, build

# Parameterized stream tables: name, index parameters (entry index = sum of param_i << i). The DSL's
# stream catalog (`streams.NORM_SUMSQ(rms=.., res=.., edge=..)`) reads this list.
CATALOG = [
    ("NORM_SUM", ["res", "edge"]),
    ("NORM_SUMSQ", ["rms", "res", "edge"]),
    ("NORM_PRE", ["rms", "res", "edge"]),
    ("NORM_OUT", ["rms", "res", "gamma", "beta"]),
    ("NORM_POST_ACC", ["s1"]),
    ("NORM_POST_STATS", ["rms"]),
    ("REDUCE_ROWS_SUM", ["s1"]),
    ("ACC_W", ["s1"]),
    ("SM_MAX", ["scale", "mask", "pad_w", "pad_h"]),
    ("SM_EXP", ["scale", "mask", "pad_w", "pad_h"]),
    ("SM_OUT_RECOMPUTE", ["scale", "mask"]),
    ("RD_ACC", ["op:2", "kind:2", "edge:2", "first"]),
    ("RD_FIN", ["fin", "sqrt", "om:2"]),
    ("BN_ACC", ["pass1", "edge:2", "first"]),
    ("GN_ACC", ["pass1", "edge:2", "first"]),
]

# Typed signatures of library streams as value functions (the value layer, flow.py): NAME ->
# (kind, parameters, results[, covered entries]). kind: "rows" (replayed per row group: `rows`) or "once". A parameter is
# (name, block) or (name, block, table parameter): with a table parameter the stream reads the operand
# only when that parameter is true (SM_MAX(mask=...) reads its mask operand only with mask). Results are
# the blocks the stream stores, in order (SM_EXP: e in W, the running sum in A). A block is a name, or
# ("idx", [block per table entry]) for tables whose entries differ only in the block, or
# ("param", name, [block when false, block when true]). An optional fourth element is the condition on the
# table parameters of the entries the signature covers (SM_MAX with both padding edges reads a combined
# mask in B: no value signature). Library streams have fixed blocks: their values are precolored and the
# value layer only checks that the places fit.
SIGNATURES = {
    "SM_MAX": ("rows", [("acc", "A"), ("x", "W"), ("mask", "RB", "mask"), ("pad_w", "M", "pad_w"),
                        ("pad_h", "G", "pad_h")], ["A"], "not (pad_w and pad_h)"),
    "SM_EXP": ("rows", [("acc", "A"), ("x", "W"), ("max", "S1"), ("mask", "RB", "mask"), ("pad_w", "M", "pad_w"),
                        ("pad_h", "G", "pad_h")], ["W", "A"], "not (pad_w and pad_h)"),
    "SM_OUT_RECOMPUTE": ("rows", [("x", "W"), ("max", "S1"), ("rsum", "S2"), ("mask", "RB", "mask")], ["W"]),
    "SM_OUT": ("rows", [("e", "W"), ("rsum", "S2")], ["W"]),
    "SM_RECIP": ("rows", [("sum", "A")], ["S2"]),
    "FILL_NEG_INF_A": ("rows", [], ["A"]),
    "ZERO_A": ("rows", [], ["A"]),
    "ZERO_W": ("rows", [], ["W"]),
    "COPY_A_S1": ("rows", [("x", "A")], ["S1"]),
    "COPY_A_W": ("rows", [("x", "A")], ["W"]),
    "REDUCE_ROWS_MAX_A": ("once", [("x", "A")], ["A"]),
    "REDUCE_ROWS_SUM": ("once", [("x", ("param", "s1", ["A", "S1"]))], [("param", "s1", ["A", "S1"])]),
    "REDUCE_COLS": ("once", [("x", "A")], ["A"]),
    "BCAST_ROW0": ("once", [("x", ("idx", ["G", "B", "RB"]))], [("idx", ["G", "B", "RB"])]),
    "BCAST_COL0": ("once", [("x", ("idx", ["A", "S1", "S2"]))], [("idx", ["A", "S1", "S2"])]),
    "RD_COMBINE": ("once", [("records", "W")], ["W"]),
    "SUM_RECORDS": ("once", [("records", "W")], ["W"]),
}

# Placeholder bits of the caller constants (NaN payloads no stream constant can equal).
PH = [0x7FC0A001, 0x7FC0A002, 0x7FC0A003]


def stream_ex(ncaller, f):
    """A stream written as values: `ncaller` of the caller constants declared."""
    p = Program(MODE_FP32).with_constants([(11 + i, PH[i]) for i in range(ncaller)])
    p.in_prologue(lambda p: p.enable_all())
    g, _ = ir.trace(ir.Graph(MODE_FP32, False), f)
    build(p, g, Env([0, 1, 2, 3, 4, 5, 6]))
    return p


# ---- the DSL's @sfpu sections --------------------------------------------------------------------
#
# Expressions: ("f", value) a constant, ("ld", block) a Dst load, ("in", lreg) a caller constant,
# ("ref", name) a value named earlier, ("add" | "sub" | "mul", a, b), ("rounded", x),
# ("rsqrt_newton", x), ("select_ne0", c, if_nonzero, otherwise).
# Statements: ("let", name, expr), ("st", expr, block), ("st_last", expr, block).

class SfpuSection:
    def __init__(self, name, callers, body):
        self.name = name  # the stream constant (DSL_<NAME>)
        self.callers = callers  # caller constants declared (K_A, K_B, K_C)
        self.body = body

    def blocks(self):
        """Dst blocks (64-row units) the stream loads or stores (a values.Mask)."""
        from .values import Mask

        out, st = set(), set()

        def walk(e):
            if e[0] == "ld":
                out.add(e[1] // 64)
            elif e[0] not in ("f", "in", "ref"):
                for a in e[1:]:
                    walk(a)

        for s in self.body:
            if s[0] == "let":
                walk(s[2])
            else:
                walk(s[1])
                st.add(s[2] // 64)
        return Mask(out, st)

    def program(self):
        """The section compiled by ttpy.sfpu (a row stream)."""

        def f():
            env = {}
            for s in self.body:
                if s[0] == "let":
                    env[s[1]] = value(s[2], env)
                else:
                    v = value(s[1], env)
                    ir.store(v, MODE_FP32, s[2], s[0] == "st_last", None)

        return stream_ex(self.callers, f)


def value(e, env):
    op = e[0]
    if op == "f":
        return ir.k(e[1])
    if op == "ld":
        return ir.load(MODE_FP32, e[1])
    if op == "in":
        return ir.input(e[1])
    if op == "ref":
        return env[e[1]]
    if op in ("add", "sub", "mul"):
        x = value(e[1], env)
        y = value(e[2], env)
        return x + y if op == "add" else x - y if op == "sub" else x * y
    if op == "rounded":
        return value(e[1], env).rounded()
    if op == "rsqrt_newton":
        return math.rsqrt_newton(value(e[1], env))
    if op == "select_ne0":
        c = value(e[1], env).ne0()
        x = value(e[2], env)
        return c.select(x, value(e[3], env))
    raise ValueError(f"@sfpu section: unknown operation {op}")

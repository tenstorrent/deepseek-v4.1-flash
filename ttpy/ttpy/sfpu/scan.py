# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The scan kernel's SFPU programs (cumsum / cumprod in fp32 or int32 on the SFPU), as value code
(ttpy.sfpu.ir): built on the host per launch shape and cached (`programs`), run once per tile by the kernel.

Dst layout (64-row blocks): ACC 0 (the output tile, packed), IN 64 (the input tile), C 128 (OUTER:
the Kahan compensations), STATE 192 (H / W: the running totals and compensations), LANE 256 (W, product
and reverse scans: the lane-index tile, int bits (c % 16) / 2).

- OUTER (the scan dim is an outer dim): tiles accumulate elementwise.
- H (down the rows of a column of tiles): each group of four rows is transposed (SFPTRANSP) so that every
  register holds one whole tile row, then the rows are accumulated strictly in order, as torch does.
- W (along the columns of a row of tiles): within a face row the prefix of a forward sum is a
  Hillis-Steele scan over lanes (lane shifts), the carry between faces and tiles accumulated in order;
  products and reverse scans go lane by lane, in order (predicated on the lane index).
Sums use Kahan compensation unless `plain`; the compensation is dropped (set to 0) once the total or the
compensation is not finite, so +-inf / NaN propagate as in a plain running sum. Reverse scans skip the
padding rows / columns of the last tile (they come first).

Each float operation is one fixed instruction (SFPADD for sums, SFPMUL for products,
SFPMAD for the finiteness probe), so the rounding of every result is fixed.
"""

import functools

from . import ir
from .asm import MODE_FP32, MODE_INT32, Program
from .compile import Env, build
from .ir import VI, add_op, bits, load, mad_op, mul_op, store

ACC, IN, C, STATE, LANE = 0, 64, 128, 192, 256
OUTER, H, W = 0, 1, 2
ZERO = 0
ONE = 0x3F800000


class _Ops:
    """The scan's arithmetic for one launch (sum / product, float / int, Kahan)."""

    def __init__(self, prod, kahan, int32):
        self.prod, self.kahan, self.int = prod, kahan, int32
        self.mode = MODE_INT32 if int32 else MODE_FP32

    def ld(self, addr):
        return load(self.mode, addr)

    def st(self, v, addr):
        store(v, self.mode, addr)

    def combine(self, a, b):
        """a op b (the running value first)."""
        if self.int:
            return ir.V((VI(a.i) + VI(b.i)).i)
        if self.prod:
            return mul_op(a, b)
        return add_op(a, b)

    def kahan_step(self, acc, c, x):
        """(acc + x, its compensation) with compensation c; the compensation reset where the total or the
        compensation is not finite."""
        y = add_op(x, c, negate_c=True)
        t = add_op(acc, y)
        c = add_op(t, acc, negate_c=True)
        c = add_op(c, y, negate_c=True)
        y = mul_op(t, bits(ZERO))
        y = mad_op(c, bits(ZERO), y)
        c = y.ne0().select(bits(ZERO), c)
        return t, c


def _init(ops, mode, identity):
    """Running totals at the identity, compensations at 0 (H / W, per unit)."""
    v = ir.loadi(identity)
    for g in range(8 if mode == W else 1):
        ops.st(v, STATE + 4 * g)
        ops.st(bits(ZERO), STATE + 4 * g + 2)


def _outer(ops, first):
    for v in range(0, 64, 2):
        x = ops.ld(IN + v)
        if first:
            ops.st(x, ACC + v)
            if ops.kahan:
                ops.st(bits(ZERO), C + v)
            continue
        acc = ops.ld(ACC + v)
        if ops.kahan:
            c = ops.ld(C + v)
            acc, c = ops.kahan_step(acc, c, x)
            ops.st(c, C + v)
        else:
            acc = ops.combine(acc, x)
        ops.st(acc, ACC + v)


def _h(ops, reverse, rows, first):
    cs = (0, 2, 16, 18)
    for gi in range(8):
        g = 7 - gi if reverse else gi
        off = (g >> 2) * 32 + (g & 3) * 4
        r = list(ir.sfptransp(*[ops.ld(IN + c + off) for c in cs]))
        acc = ops.ld(STATE)
        c = ops.ld(STATE + 2)
        for ki in range(4):
            kk = 3 - ki if reverse else ki
            if 4 * g + kk < rows:
                if first:
                    acc = r[kk]
                    first = False
                elif ops.kahan:
                    acc, c = ops.kahan_step(acc, c, r[kk])
                else:
                    acc = ops.combine(acc, r[kk])
            r[kk] = acc
        ops.st(acc, STATE)
        ops.st(c, STATE + 2)
        out = ir.sfptransp(*r)
        for v, cc in zip(out, cs):
            ops.st(v, ACC + cc + off)
    return first


def _rot(v, n=1):
    for _ in range(n):
        v = v.rotate()
    return v


def _seq_lanes(ops, reverse, first, valid, l0, l1, state, lane):
    """Products and reverse scans of one face row (l0 / l1: LRegs 0 / 1, its two halves), lane by lane in
    order: lane kk (datums 2 kk, 2 kk + 1) takes the running value from lane kk - 1 (reversed: kk + 1), the
    first lane from the state."""
    r = [l0, l1]
    ra, rb = (1, 0) if reverse else (0, 1)

    def op(a, b):
        """`x = prev op x` (prev first)."""
        if ops.int:
            return ir.V((VI(b.i) + VI(a.i)).i)
        return mul_op(a, b) if ops.prod else add_op(a, b)

    for i in range(8):
        kk = 7 - i if reverse else i
        prev = state if i == 0 else _rot(r[0], 7) if reverse else r[1].shift()
        cond = (VI(lane.i) + ((-kk) & 0xFFFFFFFF)).eq0()
        ca = 2 * kk + (1 if reverse else 0)
        cb = 2 * kk + (0 if reverse else 1)
        if (valid >> ca) & 1 == 0:
            r[ra] = cond.select(prev, r[ra])
        elif first:
            first = False
        else:
            r[ra] = cond.select(op(prev, r[ra]), r[ra])
        if (valid >> cb) & 1 == 0:
            r[rb] = cond.select(r[ra], r[rb])
        elif first:
            first = False
        else:
            r[rb] = cond.select(op(r[ra], r[rb]), r[rb])
    state = _rot(r[0], 7) if reverse else _rot(r[1])
    return first, r[0], r[1], state


def _w(ops, reverse, cols, first):
    seq = ops.prod or reverse
    first_in = first
    for g in range(8):
        off = (g >> 2) * 32 + (g & 3) * 4
        st = STATE + 4 * g
        first_g = first_in
        for hi in range(2):
            half = 1 - hi if reverse else hi
            e = IN + off + 16 * half
            l0 = ops.ld(e)
            l1 = ops.ld(e + 2)
            if seq:
                c0 = 16 * half
                valid = 0xFFFF if cols >= c0 + 16 else (1 << (cols - c0)) - 1 if cols > c0 else 0
                state = ops.ld(st)
                lane_v = ops.ld(LANE)
                first_g, l0, l1, state = _seq_lanes(ops, reverse, first_g, valid, l0, l1, state, lane_v)
                ops.st(state, st)
                ops.st(l0, ACC + off + 16 * half)
                ops.st(l1, ACC + off + 16 * half + 2)
                continue
            p = ops.combine(l0, l1)
            tot = p
            step = 1
            while step < 8:
                t = p
                for _ in range(step):
                    t = t.shift()
                p = ops.combine(p, t)
                step <<= 1
            t = p.shift()
            l0 = ops.combine(l0, t)
            l1 = ops.combine(l0, ops.ld(e + 2))
            # the face row's total in every lane: rotations
            t = _rot(tot)
            tot = ops.combine(tot, t)
            t = _rot(tot, 2)
            tot = ops.combine(tot, t)
            t = _rot(tot, 4)
            tot = ops.combine(tot, t)
            state = ops.ld(st)
            l0 = ops.combine(l0, state)
            l1 = ops.combine(l1, state)
            ops.st(l0, ACC + off + 16 * half)
            ops.st(l1, ACC + off + 16 * half + 2)
            if ops.kahan:
                c = ops.ld(st + 2)
                state, c = ops.kahan_step(state, c, tot)
                ops.st(c, st + 2)
            else:
                state = ops.combine(state, tot)
            ops.st(state, st)
        if g == 7:
            first = first_g
    return first


def _compile(ops, f):
    p = compile_program(ops, f)
    return tuple(p.prologue), tuple(p.body)


def compile_program(ops, f):
    p = Program(ops.mode)
    p.cc_entry_off = True  # condition codes disabled between programs (SFPENCC regions)
    g, _ = ir.trace(ir.Graph(ops.mode, False), f)
    build(p, g, Env([0, 1, 2, 3, 4, 5, 6]))
    return p


KINDS = {"kahan": (False, True, False), "plain": (False, False, False), "prod": (True, False, False),
         "int": (False, False, True)}  # (prod, kahan, int32) of the kernel's `kind` variants


def tile_program(mode, kind, first):
    """The `asm.Program` of a forward full tile (compiled into the kernel images as code: the common case,
    pushed at about a word per cycle)."""
    prod, kahan, int32 = KINDS[kind]
    ops = _Ops(prod, kahan, int32)
    f = {OUTER: lambda: _outer(ops, first), H: lambda: _h(ops, False, 32, first),
         W: lambda: _w(ops, False, 32, first)}[mode]
    return compile_program(ops, f)


@functools.lru_cache(maxsize=256)
def program(kind, mode, reverse, prod, kahan, int32, first=False, valid=32):
    """(prologue, body) words of one program: kind "init" (a unit's running state) or "tile" (one tile:
    `first` of its unit, `valid` rows (H) / columns (W) of it)."""
    ops = _Ops(prod, kahan, int32)
    if kind == "init":
        return _compile(ops, lambda: _init(ops, mode, ONE if prod else ZERO))
    if mode == OUTER:
        return _compile(ops, lambda: _outer(ops, first))
    if mode == H:
        return _compile(ops, lambda: _h(ops, reverse, valid, first))
    return _compile(ops, lambda: _w(ops, reverse, valid, first))

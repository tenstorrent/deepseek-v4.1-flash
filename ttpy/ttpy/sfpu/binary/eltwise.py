# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The binary eltwise kernel's SFPU programs: every op of the binary / ternary family with its operand
conversions and pre-activations, the fused activation and the output conversion, as one program per
(spec) that the kernel replays per SFPU row group: operand k is in Dst rows 64 k (raw 32-bit cells: fp32
bits for float formats, integer bits otherwise), the result is stored to row 0 with the row group
advanced (AddrMod 7). Also the SFPU pass after the FPU op (`fpu_post`).

Value code (ttpy.sfpu.ir): each float operation is one fixed instruction
(SFPADD `fadd`, SFPMUL `fmul`, SFPMAD
`fmad` / `fnmsub`); integer and bit operations are exact, so any sequence computing the same bits is
the same. Programs are built on the host on first use per structural spec and cached
(`ttpy.sfpu.runtime.eltwise`); per-call values (alpha, rtol / atol, relu limits) are parameter slots.
"""

import threading

from .. import ir
from ..asm import MODE_FP32, MODE_INT32, Program, Rejected, Slots, patch
from ..compile import Env, build
from ..ir import V, VI, add_op, bits, load, mad_op, mul_op, param, store
from ..unary.frame import ftz

# ---- codes (ops, activations, Fmt wire codes) -----------------------------------------------------

(ADD, SUB, RSUB, MUL, DIV, SQUARED_DIFFERENCE, MAXIMUM, MINIMUM, EQ, NE, LT, LE, GT, GE, LOGICAL_AND, LOGICAL_OR,
 LOGICAL_XOR, BITWISE_AND, BITWISE_OR, BITWISE_XOR, LEFT_SHIFT, RIGHT_SHIFT, WHERE, ADDCMUL, ADDCDIV, LERP, COPY,
 LOGICAL_RIGHT_SHIFT, DIV_TRUNC, DIV_FLOOR, IDIV_TRUNC, IDIV_FLOOR, MAC, ADDALPHA, SUBALPHA, PRELU, CLAMP, ISCLOSE,
 ISCLOSE_NAN, FMOD, REMAINDER, DIV_NO_NAN, NEXTAFTER, IFMOD, IREMAINDER, GCD, LCM, PROGRAM) = range(48)
KIND_FLOAT, KIND_INT32, KIND_UINT32 = 0, 1, 2
CONV_INT_TO_FLOAT, CONV_UINT_TO_FLOAT = 1, 2
ACT_NONE, ACT_RELU, ACT_NEG, ACT_SQUARE, ACT_RECIP, ACT_RELU_MAX, ACT_RELU_MIN, ACT_ABS = range(8)
BF16, FP32, INT32, BFP8, BFP4, UINT16, UINT8 = range(7)

RAW = 4  # SFPLOAD / SFPSTORE: raw 32 bits through the fp32 cell encoding
SWAP = 9  # SFPSTORE: halves swapped (a raw uint16 / bf16 result in the low half, packed as uint16)

ABS = 0x7FFFFFFF
INF = 0x7F800000
ONEF = 0x3F800000
M32 = 0xFFFFFFFF


class Spec:
    """What a program computes. `program`: (name, variant key) of a binary-family program (op PROGRAM);
    `fpu`: None, or whether the FPU pass negates (the SFPU pass after the FPU op)."""

    __slots__ = ("op", "kind", "out", "act", "n", "conv", "pre_act", "where_float", "program", "ftz", "fpu")

    def __init__(self, op, kind, out, act=ACT_NONE, n=2, conv=(0, 0, 0), pre_act=(0, 0, 0), where_float=False,
                 program=None, ftz=True, fpu=None):
        self.op, self.kind, self.out, self.act, self.n = op, kind, out, act, n
        self.conv, self.pre_act = tuple(conv), tuple(pre_act)
        self.where_float = bool(where_float)
        self.program, self.ftz, self.fpu = program, bool(ftz), fpu

    def key(self):
        return tuple(getattr(self, s) for s in self.__slots__)

    @property
    def is_float(self):
        return self.kind == KIND_FLOAT

    @property
    def recip_flush(self):
        """bf16-family (and narrow integer) outputs: the device conventions of bf16 division."""
        return self.out not in (FP32, INT32)

    @property
    def float_to_int(self):
        """A float op with an integer output converts the value (not a 0 / 1 result)."""
        return self.is_float and not (EQ <= self.op <= LOGICAL_XOR) and self.op not in (ISCLOSE, ISCLOSE_NAN)


# ---- value helpers -------------------------------------------------------------------------------------

def I(x):  # noqa: E743 (the integer view)
    return x.bits() if isinstance(x, V) else ir._vi(x)


def F(x):
    return x.float() if isinstance(x, VI) else ir._v(x)


def fadd(a, b):
    """SFPADD a + b."""
    return add_op(F(a), F(b))


def fsub(a, b):
    """SFPADD a - b."""
    return add_op(F(a), F(b), negate_c=True)


def fmul(a, b):
    """SFPMUL a * b."""
    return mul_op(F(a), F(b))


def fmad(a, b, c):
    """SFPMAD a * b + c."""
    return mad_op(F(a), F(b), F(c))


def fnmsub(a, b, c):
    """SFPMAD c - a * b."""
    return mad_op(F(a), F(b), F(c), negate_product=True)


def sel(c, a, b):
    """Per lane: a where c holds, else b (raw bits)."""
    return c.select_i(I(a), I(b))


def lt0(x):
    """The sign bit is set (-0 included)."""
    return F(x).signbit()


def ge0(x):
    return ~lt0(x)


def ne0(x):
    """Any bit set (-0 included)."""
    return F(x).ne0()


def eq0(x):
    """All bits clear."""
    return F(x).eq0()


def gt(a, b):
    """a > b in the sign-magnitude order of the bits (SFPGT)."""
    return F(a).gt(F(b))


def le(a, b):
    return F(a).le(F(b))


def sign_of(x):
    return I(x).shr(31).shl(31)


def is_nan(x):
    return gt(I(x) & ABS, bits(INF))


def nonzero(x, is_float):
    """x != 0 (floats: -0 is zero)."""
    return ne0(I(x) & ABS) if is_float else ne0(x)


def canon_zero(x):
    """-0 -> +0."""
    return sel(eq0(I(x) & ABS), 0, x)


def int_key(x, unsigned):
    """Signed (or unsigned) int32 -> a key in the comparators' sign-magnitude order."""
    x = I(x)
    if unsigned:
        x = ~(x ^ ABS)
    return x ^ x.sar(31).shr(1)


def int_unkey(x, unsigned):
    x = int_key(x, False)
    return ~(x ^ ABS) if unsigned else x


def mask(c):
    """A condition as a lane mask (all ones / zero)."""
    return sel(c, M32, 0)


def to_bool(c, float_result):
    return sel(c, ONEF if float_result else 1, 0)


def round_bf16(x):
    """fp32 bits rounded to nearest-even bf16 in the high half (low half not cleared)."""
    x = I(x)
    return x + x.shl(15).shr(31) + 0x7FFF


def to_bf16(x):
    return round_bf16(x).shr(16).shl(16)


def shr_arith_by(x, n):
    """x >> n (arithmetic) for n in 0..31 (a run-time value)."""
    s = I(x).sar(31)
    return (I(x) ^ s).shl_by(ir._vi(0) - n) ^ s


# ---- Dst spill slots ------------------------------------------------------------------------------------

class Spill:
    """Values kept in Dst instead of LRegs (the compiler never spills by itself): a slot is a 64-row block
    offset past the operands (rows 64 k hold operand k; the row group's RWC is added), stored and loaded
    raw (exact)."""

    def __init__(self, n_ops):
        self.free = [256, 320, 384, 448, 192] + ([128] if n_ops <= 2 else [])

    def put(self, v):
        if not self.free:
            raise Rejected("eltwise program: out of Dst spill slots")
        row = self.free.pop(0)
        store(F(v), RAW, row)
        return row

    def get(self, row):
        return I(load(RAW, row))

    def drop(self, *rows):
        for row in rows:
            self.free.insert(0, row)


SP = None  # the program being traced


# ---- arithmetic ------------------------------------------------------------------------------------------

def newton_recip(b):
    """~1 / b: SFPARECIP, then three Newton steps (r += r (1 - b r))."""
    r = F(b).recip_approx()
    one = bits(ONEF)
    for _ in range(3):
        e = fnmsub(b, r, one)
        r = fmad(r, e, r)
    return r


def div_float(a, b, recip_flush):
    ha, hb = SP.put(a), SP.put(b)
    r = div_float_h(a, b, ha, hb, recip_flush)
    SP.drop(ha, hb)
    return r


def div_float_h(a, b, ha, hb, recip_flush):
    """a / b (also spilled to Dst slots ha, hb) correctly rounded for normal operands (mantissas divided in [1, 2): Newton reciprocal, then a
    residual from exact 12-bit partial products; the exponent difference added back; results below the
    normal range flush to zero). Device conventions kept: zero / inf / NaN operands follow a * recip(b),
    and |b| > 2^126 gives a * 0 on bf16-family outputs (the hardware reciprocal underflows there)."""
    a, b = I(a), I(b)
    hk = SP.put(F(a).exponent_field() - F(b).exponent_field())
    am = F(a).with_exponent(127)
    bm = F(b).with_exponent(127)
    r = newton_recip(bm)
    q0 = fmul(am, r)
    bh = I(bm).shr(12).shl(12)
    bl = fsub(bm, bh)
    qh = I(q0).shr(12).shl(12)
    ql = fsub(q0, qh)
    t = am
    for x, y in ((bh, qh), (bh, ql), (bl, qh), (bl, ql)):
        t = fnmsub(x, y, t)
    q = fmad(r, t, q0)
    kexp = SP.get(hk)
    SP.drop(hk)
    e = F(q).exponent_field() + kexp
    res = I(q) + kexp.shl(23)
    res = sel(lt0(e + (-1)), 0, res)
    res = sel(ge0(e + (-255)), sign_of(q) | INF, res)
    a, b = SP.get(ha), SP.get(hb)
    sp = fmul(a, F(b).recip_approx())  # special operands: a * recip(b)
    absb = b & ABS
    lim = ir.loadi(0x7E800001) if recip_flush else bits(INF)
    res = sel(ge0(absb - I(lim)), sp, res)
    ea = F(a).exponent_field()
    res = sel(eq0(ea), sp, res)
    res = sel(eq0(ea + (-255)), sp, res)
    res = sel(eq0(F(b).exponent_field()), sp, res)
    res = sel(ge0(absb - INF + (-1)), b, res)  # b NaN
    return res


def mul_int(a, b):
    """32-bit wrapping integer product."""
    a, b = I(a), I(b)
    al, ah = a & 0xFFFF, a.shr(16)
    bl, bh = b & 0xFFFF, b.shr(16)
    r = (ah.mul24(bl, False) + al.mul24(bh, False)).shl(16)
    r = al.mul24(bl, False) + r
    return al.mul24(bl, True).shl(23) + r


def uint_to_float(x):
    """uint32 -> fp32 (RNE): x = hi * 2^16 + lo, both parts exact."""
    x = I(x)
    hi = fmul(x.shr(16).signmag_to_float(), bits(0x47800000))
    lo = x.shl(16).shr(16).signmag_to_float()
    return fadd(lo, hi)


def convert_input(x, conv):
    if conv == CONV_INT_TO_FLOAT:
        # sign | float(|x|), |x| an unsigned magnitude (INT_MIN included)
        return I(uint_to_float(I(x).abs())) | sign_of(x)
    if conv == CONV_UINT_TO_FLOAT:
        return uint_to_float(x)
    return x


def float_to_int(x):
    """fp32 -> int32, truncating toward zero."""
    x = I(x)
    sh = (x.shr(23) & 0xFF) + (-150)
    m = x.shl(9).shr(9) | 0x800000
    v = m.shl_by(sh)
    v = sel(lt0((x & ABS) - ONEF), 0, v)
    return sel(lt0(x), ir._vi(0) - v, v)


TRUNC, FLOOR, IFMOD_M, IREM_M = range(4)


def idiv(a, b, mode, unsigned):
    """Exact int32 division (truncating / flooring) or remainder: a float estimate of |a| / |b| refined
    twice with exact integer residuals. Division by zero is undefined."""
    hA, hB = SP.put(a), SP.put(b)
    ua, ub = (I(a), I(b)) if unsigned else (I(a).abs(), I(b).abs())
    hua, hub = SP.put(ua), SP.put(ub)
    r = newton_recip(uint_to_float(ub))
    hr = SP.put(r)
    q = float_to_int(fmul(uint_to_float(ua), r))
    hq = SP.put(q)
    rem = SP.get(hua) - mul_int(q, SP.get(hub))
    q = float_to_int(fmul(convert_input(rem, CONV_INT_TO_FLOAT), SP.get(hr))) + SP.get(hq)  # q2 = q1 + trunc(r / |b|)
    SP.drop(hr, hq)
    hq = SP.put(q)
    rem = SP.get(hua) - mul_int(q, SP.get(hub))
    q = SP.get(hq)
    ub = SP.get(hub)
    SP.drop(hua, hub, hq)
    neg = lt0(rem)  # final adjustment: 0 <= r < |b|
    q = sel(neg, q + (-1), q)
    rem = sel(neg, rem + ub, rem)
    t = rem - ub
    big = ge0(t)
    q = sel(big, q + 1, q)
    rem = sel(big, t, rem)
    a0, b0 = SP.get(hA), SP.get(hB)
    SP.drop(hA, hB)
    if unsigned:
        out = q if mode in (TRUNC, FLOOR) else rem
    elif mode in (IFMOD_M, IREM_M):
        rem = sel(lt0(a0), ir._vi(0) - rem, rem)  # the remainder takes a's sign
        if mode == IREM_M:
            rem = sel(lt0(rem ^ b0) & ne0(rem), rem + b0, rem)  # ... then b's
        out = rem
    else:
        s = lt0(a0 ^ b0)
        q = sel(s, ir._vi(0) - q, q)
        if mode == FLOOR:
            q = sel(s & ne0(rem), q + (-1), q)
        out = q
    return out


def trunc_float(x):
    """trunc(x) as a float."""
    x = I(x)
    x = sel(lt0((x & ABS) - ONEF), x & 0x80000000, x)  # |x| < 1: the sign only
    e = (x.shr(23) & 0xFF) + (-150)  # exponent - 23
    m = ir._vi(M32).shl_by(ir._vi(0) - e)
    return sel(lt0(e), x & m, x)


def floor_float(x):
    t = trunc_float(x)
    return sel(lt0(x) & ne0(t ^ I(x)), fsub(t, bits(ONEF)), t)


def fmod_float(a, b, recip_flush):
    """fmod(a, b): the truncated quotient; a - q b formed exactly from 12-bit partial products, corrected by
    one |b| step."""
    ha, hb = SP.put(a), SP.put(b)
    q = trunc_float(div_float_h(a, b, ha, hb, recip_flush))
    b = SP.get(hb)
    qh = q.shr(12).shl(12)
    ql = fsub(q, qh)
    bh = b.shr(12).shl(12)
    bl = fsub(b, bh)
    r = SP.get(ha)
    for x, y in ((qh, bh), (qh, bl), (ql, bh), (ql, bl)):
        r = fnmsub(x, y, r)
    absb = b & ABS
    a = SP.get(ha)
    SP.drop(ha, hb)
    cs = sign_of(a) | absb  # copysign(|b|, a)
    r = sel(lt0(I(r) ^ a) & ne0(I(r) & ABS), fadd(r, cs), r)
    return sel(ge0((I(r) & ABS) - absb), fsub(r, cs), r)


def ctz_minus31(x):
    """-(trailing zeros of x)."""
    x = I(x)
    return ((ir._vi(0) - x) & x).lz() + (-31)


def gcd_int(a, b):
    """gcd(|a|, |b|): binary GCD, a fixed iteration count, lanes predicated."""
    ua, ub = I(a).abs(), I(b).abs()
    hua, hub = SP.put(ua), SP.put(ub)
    hk = SP.put(ctz_minus31(ua | ub))
    x, y = ua.shl_by(ctz_minus31(ua)), ub
    for _ in range(62):
        live = ne0(y) & ne0(x)
        yy = y.shl_by(ctz_minus31(y))  # both odd now
        mn, mx = F(x).min(F(yy)), F(x).max(F(yy))
        x, y = sel(live, mn, x), sel(live, I(mx) - I(mn), y)
    g = x.shl_by(ir._vi(0) - SP.get(hk))
    ua, ub = SP.get(hua), SP.get(hub)
    SP.drop(hk, hub)
    g = sel(eq0(ua), ub, g)
    return sel(eq0(ub), ua, g), hua


# ---- the op ----------------------------------------------------------------------------------------------

def compute(s, xs, rows, ps):
    """The op on the converted operands `xs` (rows: the operands' Dst rows as stored, for the ops that
    re-read one); None for an unknown op."""
    op = s.op
    isf = s.is_float
    uns = s.kind == KIND_UINT32
    bool_float = isf and s.out not in (INT32, UINT16, UINT8)
    a = xs[0]
    b = xs[1] if len(xs) > 1 else None
    c = xs[2] if len(xs) > 2 else None
    if op == ADD:
        return fadd(a, b) if isf else I(a) + I(b)
    if op == SUB:
        return fsub(a, b) if isf else I(a) - I(b)
    if op == RSUB:
        return fsub(b, a) if isf else I(b) - I(a)
    if op == MUL:
        return fmul(a, b) if isf else mul_int(a, b)
    if op == DIV:
        return div_float(a, b, s.recip_flush)
    if op == SQUARED_DIFFERENCE:
        if not isf:
            d = I(a) - I(b)
            return mul_int(d, d)
        d = fsub(a, b)
        if s.recip_flush:
            d = to_bf16(d)  # bf16: the difference rounds to bf16 before the square
        return fmul(d, d)
    if op in (MAXIMUM, MINIMUM):
        # SFPSWAP orders by sign-magnitude bits: -0 < +0, a NaN acts as +-inf of its sign
        if not isf:
            a, b = int_key(a, uns), int_key(b, uns)
        r = F(a).max(F(b)) if op == MAXIMUM else F(a).min(F(b))
        return r if isf else int_unkey(r, uns)
    if op in (EQ, NE, LT, LE, GT, GE):
        if isf:
            a, b = canon_zero(a), canon_zero(b)
            nan = is_nan(a) | is_nan(b)
        else:
            a, b = int_key(a, uns), int_key(b, uns)
            nan = None
        r = {GT: lambda: gt(a, b), LT: lambda: gt(b, a), LE: lambda: le(a, b), GE: lambda: le(b, a)}.get(
            op, lambda: le(a, b) & le(b, a))()
        if nan is not None:
            r = r & ~nan
        if op == NE:
            r = ~r
        return to_bool(r, bool_float)
    if op in (LOGICAL_AND, LOGICAL_OR, LOGICAL_XOR):
        x, y = nonzero(a, isf), nonzero(b, isf)
        if op == LOGICAL_AND:
            r = x & y
        elif op == LOGICAL_OR:
            r = x | y
        else:
            r = ne0(mask(x) ^ mask(y))  # (a condition `(x & ~y) | (~x & y)` nests complements: compile.py)
        return to_bool(r, bool_float)
    if op == BITWISE_AND:
        return I(a) & I(b)
    if op == BITWISE_OR:
        return I(a) | I(b)
    if op == BITWISE_XOR:
        return I(a) ^ I(b)
    if op in (LEFT_SHIFT, LOGICAL_RIGHT_SHIFT):
        # amounts outside 0..31 (negative included) shift everything out
        out = ne0(I(b).shr(5))
        n = I(b) if op == LEFT_SHIFT else ir._vi(0) - I(b)
        return sel(out, 0, I(a).shl_by(n))
    if op == RIGHT_SHIFT:
        # amounts outside 0..31 (as unsigned) act as 31
        n = sel(ne0(I(b).shr(5)), 31, b)
        return I(a).shl_by(ir._vi(0) - n) if uns else shr_arith_by(a, n)
    if op == WHERE:
        return sel(nonzero(a, s.where_float), b, c)
    if op == ADDCMUL:
        if isf:
            return fmad(fmul(b, ps[0]), c, a)
        return mul_int(b, c)  # the frame finishes a + value * (b * c)
    if op == ADDCDIV:
        # value * b in fp32 (torch's order), then / c; the frame adds a
        return div_float(fmul(b, ps[0]), c, s.recip_flush)
    if op == LERP:
        return fmad(c, fsub(b, a), a)
    if op in (DIV_TRUNC, DIV_FLOOR):
        ha, hb = SP.put(a), SP.put(b)
        q = div_float_h(a, b, ha, hb, s.recip_flush)
        b = SP.get(hb)
        SP.drop(ha, hb)
        if s.recip_flush:
            q = to_bf16(q)  # bf16 outputs round the quotient to bf16 before rounding_mode
        if op == DIV_TRUNC:
            return trunc_float(q)
        r = floor_float(q)
        if s.recip_flush:
            r = sel(is_nan(b), 0, r)  # bf16 floor division: a NaN divisor gives 0
        return r
    if op == IDIV_TRUNC:
        return idiv(a, b, TRUNC, uns)
    if op == IDIV_FLOOR:
        return idiv(a, b, FLOOR, uns)
    if op == IFMOD:
        return idiv(a, b, IFMOD_M, uns)
    if op == IREMAINDER:
        return idiv(a, b, IREM_M, uns)
    if op == GCD:
        g, hua = gcd_int(a, b)
        SP.drop(hua)
        return g
    if op == LCM:
        g, hua = gcd_int(a, b)
        ua = SP.get(hua)
        SP.drop(hua)
        q = idiv(ua, g, TRUNC, True)  # |a| / g, exact
        r = mul_int(q, I(rows(1)).abs())  # * |b|
        # lcm(0, 0) = 0. (Testing idiv's second quotient estimate, left
        # in the row meant for g, gives 0 when that estimate rounds down to 0: lcm(55, 110) would be 0.)
        return sel(eq0(g), 0, r)
    if op == MAC:
        if isf:
            return fmad(a, b, c)  # fused, as SFPMAD
        return mul_int(a, b) + I(rows(2))
    if op in (ADDALPHA, SUBALPHA):
        t = fmul(b, ps[0])
        return fadd(a, t) if op == ADDALPHA else fsub(a, t)
    if op == PRELU:
        return sel(lt0(a), fmul(b, a), a)
    if op == CLAMP:
        if not isf:
            a, b, c = int_key(a, uns), int_key(b, uns), int_key(c, uns)
        r = F(F(a).max(F(b))).min(F(c))
        return r if isf else int_unkey(r, uns)
    if op in (ISCLOSE, ISCLOSE_NAN):
        # as lane masks: an `|` of conjunctions with complements does not lower to one condition (compile.py)
        a, b = canon_zero(a), canon_zero(b)
        eq = mask(le(a, b) & le(b, a) & ~is_nan(a))  # exact equality (-0 == +0, NaN excluded)
        d = I(fsub(a, b)) & ABS
        tol = fmad(I(b) & ABS, ps[0], ps[1])
        inf = bits(INF)
        r = mask(le(d, tol) & gt(inf, I(a) & ABS) & gt(inf, I(b) & ABS))  # |a - b| <= atol + rtol |b|, finite
        r = r | eq
        if op == ISCLOSE_NAN:
            r = r | mask(is_nan(a) & is_nan(b))
        return to_bool(ne0(r), bool_float)
    if op == FMOD:
        return fmod_float(a, b, s.recip_flush)
    if op == REMAINDER:
        hb = SP.put(b)
        r = fmod_float(a, b, s.recip_flush)
        b = SP.get(hb)
        SP.drop(hb)
        return sel(lt0(I(r) ^ I(b)) & ne0(I(r) & ABS), fadd(r, b), r)  # sign opposite to b: r += b
    if op == DIV_NO_NAN:
        ha, hb = SP.put(a), SP.put(b)
        r = div_float_h(a, b, ha, hb, s.recip_flush)
        b = SP.get(hb)
        SP.drop(ha, hb)
        r = sel(eq0(I(b) & ABS), 0, r)  # zero divisor: 0
        if s.recip_flush:
            r = sel(is_nan(b), 0, r)  # bf16: a NaN divisor gives 0 too
        return r
    if op == NEXTAFTER:
        step = 0x10000 if s.recip_flush else 1
        away = sel(gt(b, a), M32, 0) ^ I(a).sar(31)  # step away from zero
        r = sel(eq0(away), I(a) - step, I(a) + step)
        r = sel(eq0(I(a) & ABS), sign_of(b), r)  # a == +-0: the flushed neighbour is a zero with b's sign
        ca, cb = canon_zero(a), canon_zero(b)
        r = sel(le(ca, cb) & le(cb, ca), b, r)  # a == b: b
        r = sel(is_nan(a) | is_nan(b), fadd(a, b), r)  # NaN in: NaN out
        return sel(eq0(F(r).exponent_field()), sign_of(r), r)  # a subnormal result flushes to a signed zero
    if op == COPY:
        return a
    if op == PROGRAM:
        return program_op(s, xs)
    return None


def program_op(s, xs):
    """A binary-family program (binary/ops.py, backward.py: `gen(xs, params)`) or a unary op's integer
    program for narrow unsigned data (unary/ops.py: `build(x, params)`), its parameter slots from 2."""
    from .. import unary
    from . import lookup
    kind, name, variant = s.program
    ir.set_slot_base(2)
    if kind == "narrow":
        d = unary.lookup(name)
        if d is None:
            raise Rejected(f"unknown unary op {name!r}")
        return d.build(F(xs[0]), unary.variant_params(variant))
    g = lookup(name)
    if g is None:
        raise Rejected(f"unknown binary-kernel program {name!r}")
    ys = [ftz(F(x)) if s.ftz else F(x) for x in xs]
    return g(ys, unary.variant_params(variant))


def program_request(kind, name, n, params, ftz=True):
    """(Spec.program, its slot values) of a binary-family program `name` for n operands ("binary") or a
    unary op's narrow-unsigned program ("narrow"); params: a select.Params."""
    from .. import select, unary
    from . import def_of, lookup
    sl = Slots()
    if kind == "narrow":
        d = unary.lookup(name)
        if d is None:
            raise Rejected(f"unknown unary op {name!r}")
        key = select.unary_variant(d, params, MODE_INT32, True, sl)
    else:
        if lookup(name) is None:
            raise Rejected(f"unknown binary-kernel program {name!r}")
        d = def_of(name)
        if d is not None and d.select is not None:
            key = d.select(params, sl)
        else:
            key = select.discrete_key(params)
            if key is None:
                raise Rejected("numeric parameters for a program without parameter slots")
    return (kind, name, key), tuple(sl.values())


def activation(s, x, act, ps):
    isf = s.is_float
    if act == ACT_RELU:
        return sel(lt0(x), 0, x)
    if act == ACT_NEG:
        return -F(x) if isf else ir._vi(0) - I(x)
    if act == ACT_SQUARE:
        return fmul(x, x) if isf else mul_int(x, x)
    if act == ACT_RECIP:
        return div_float(bits(ONEF), x, s.recip_flush)
    if act == ACT_RELU_MAX:
        # uint32 values >= 2^31 are above any limit
        x = sel(lt0(x), ps[0] if s.kind == KIND_UINT32 else 0, x)
        return F(x).min(F(ps[0]))
    if act == ACT_RELU_MIN:
        return F(x).max(F(ps[0]))
    if act == ACT_ABS:
        return I(x) & ABS if isf else I(x).abs()
    return x


def store_result(s, x):
    """x in the output format's Dst bits, stored to the row group's block 0 (advancing the row group)."""
    int_result = not s.is_float
    int_conv = CONV_UINT_TO_FLOAT if s.kind == KIND_UINT32 else CONV_INT_TO_FLOAT
    mode = RAW
    if s.out in (BF16, BFP8, BFP4):
        if int_result:
            x = convert_input(x, int_conv)
        x = round_bf16(x).shr(16)
        if s.op == PROGRAM and s.out == BF16:
            mode = SWAP  # raw uint16 packer: NaN kept
        else:
            x = x.shl(16)  # packer: NaN -> +-inf, zero / denormal -> +0 (device convention)
    elif s.out == FP32:
        if int_result:
            x = convert_input(x, int_conv)
    else:  # INT32, UINT16 (packed from the low half: SWAP), UINT8 (the packer saturates to 0..255)
        if not int_result and s.float_to_int:
            x = float_to_int(x)
        if s.out == UINT16:
            mode = SWAP
    store(F(x), mode, 0, True)


def build_body(s):
    """Trace the program of spec `s` (inside ir.trace)."""
    global SP
    SP = Spill(s.n)
    ps = [param(0), param(1)]
    for k in range(s.n):
        if s.pre_act[k] != ACT_NONE:
            # pre-activations go back to the operand's rows (the kernel then re-unpacks it every unit)
            store(F(activation(s, convert_input(load(RAW, 64 * k), s.conv[k]), s.pre_act[k], ps)), RAW, 64 * k)
    xs = []
    for k in range(s.n):
        x = load(RAW, 64 * k)
        xs.append(x if s.pre_act[k] != ACT_NONE else convert_input(x, s.conv[k]))

    def rows(k):
        return load(RAW, 64 * k)
    if s.op == ADDCMUL and not s.is_float:
        r = compute(s, xs, rows, ps)
        r = mul_int(r, ps[0]) + I(rows(0))
    elif s.op == ADDCDIV:
        ha = SP.put(xs[0])
        r = compute(s, xs, rows, ps)
        # a + value * b / c. (a is the converted operand: re-reading a and converting it again would, for an int32 a,
        # clobber the quotient with a's sign: a + +-0.)
        r = fadd(SP.get(ha), r)
        SP.drop(ha)
    else:
        r = compute(s, xs, rows, ps)
    if r is None:
        raise Rejected(f"unknown eltwise op {s.op}")
    store_result(s, activation(s, r, s.act, ps))


def build_fpu_post(s):
    """The SFPU pass after the FPU op (Dst block 0 holds the exact FPU result; the bf16 packer rounds it
    half away from zero, as a 16-bit Dst would hold it). Negation, relu and abs commute with that
    sign-symmetric rounding, so for a bf16 output they work on the exact value and the packer rounds
    afterwards; otherwise the pass rounds the same way first: for another fused activation (so that
    `act(op(a, b))` is the activation of the plain op's output, then rounded to bf16 as on the SFPU
    path) and for block-float outputs (whose packer truncates fp32 to bf16 before sharing exponents)."""
    global SP
    SP = Spill(1)
    ps = [param(0), param(1)]
    commutes = s.act in (ACT_NONE, ACT_RELU, ACT_ABS, ACT_NEG)
    x = load(RAW, 0)
    if not commutes or s.out != BF16:
        x = (I(x) + 0x8000).shr(16).shl(16)
    if s.fpu:
        x = -F(x)
    x = activation(s, x, s.act, ps)
    if commutes:
        store(F(x), RAW, 0, True)
    else:
        store_result(s, x)


def env():
    return Env([1, 2, 3, 4, 5, 6, 0])


def template(s):
    """The program of spec `s` with parameter slots 0, 1 (the op's values: param0, param1) and, for a
    PROGRAM op, the program's own from slot 2."""
    p = Program(MODE_FP32)
    p.in_prologue(lambda p: p.enable_all())
    narrow = s.program is not None and s.program[0] == "narrow"
    g, _ = ir.trace(ir.Graph(MODE_INT32 if narrow else MODE_FP32, narrow or s.kind == KIND_UINT32),
                    lambda: build_fpu_post(s) if s.fpu is not None else build_body(s))
    build(p, g, env())
    return p


_lock = threading.Lock()
_templates = {}


def program(s, param0=0, param1=0, slots=()):
    """(prologue, body) of spec `s` with its parameter values (`slots`: a PROGRAM op's own)."""
    key = s.key()
    t = _templates.get(key)
    if t is None:
        with _lock:
            t = _templates.get(key)
            if t is None:
                p = template(s)
                t = (tuple(p.prologue), tuple(p.body), tuple(p.patches))
                _templates[key] = t
    pro, body, patches = t
    if not patches:
        return pro, body
    vals = [param0 & M32, param1 & M32] + [v & M32 for v in slots]
    pro, body = list(pro), list(body)
    patch(pro, patches, False, vals)
    patch(body, patches, True, vals)
    return tuple(pro), tuple(body)

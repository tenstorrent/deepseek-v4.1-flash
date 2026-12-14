# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The unary op programs: each op is a function of the datum `x` (fp32, or int32 in the integer modes)
returning the result; parametric ops read their per-call values with `param`.

`ir.mode()` is the Dst mode (MODE_BF16, MODE_FP32, MODE_INT32), `ir.unsigned()` the uint32 flag; a
parametric op's `select` maps the call's parameters to a template variant (`v=...` in the build
params) and the slot values.
"""

import math as _pymath

from .. import fmath, ir
from .. import math as m
from ..asm import MODE_BF16, MODE_FP32, MODE_INT32, Rejected, bits_f32, f32_bits
from ..ir import _vi, bits, k, param
from ..math import BASE_10, BASE_2, BASE_E, flt_max, inf, nan, neg_inf
from . import DT_F, DT_I, DT_U, UnaryDef
from .frame import reload_x


def defn(name, build, exact, ftz, nan_):
    return UnaryDef(name, build, exact, ftz, nan_)


def var(ps):
    """The variant a template build is for (`v=...`)."""
    return ps.s("v") or ""


N_KEYS = tuple(f"v=n{i}" for i in range(33))
POLY_KEYS = N_KEYS[1:]


def var_n(ps):
    v = var(ps)
    assert v.startswith("n"), "variant n<k>"
    return int(v[1:])


def scalar_slots(mode, ps, names, s):
    for n, d in names:
        v = ps.f_or(n, d)
        if mode == MODE_INT32:
            s.raw(int_u32(v))
        else:
            s.f(v)


def op(name, build):
    return defn(name, build, False, True, False)


def exact(name, build):
    return defn(name, build, True, True, False)


def exact_nan(name, build):
    return defn(name, build, True, True, True)


# ---- helpers ------------------------------------------------------------------------------------

def as_dtype(mode, v):
    """A scalar as torch casts it to the tensor's dtype (bf16 tensors: nearest-even bf16)."""
    if mode != MODE_BF16:
        return v
    b = f32_bits(v)
    if (b & 0x7FFFFFFF) > 0x7F800000:
        return bits_f32(b | 0x00400000)
    r = (b + 0x7FFF + ((b >> 16) & 1)) & 0xFFFF0000
    return bits_f32(r)


def int_u32(v):
    """Python's `int(v) & 0xFFFFFFFF` (truncation toward zero)."""
    t = -v if v < 0.0 else v
    if t < 9.0e15:
        low = _sat_u64(t) & 0xFFFFFFFF
    else:
        if _pymath.isinf(t) or t != t:
            low = 0 if t != t else _inf_low(t)
        else:
            mant, exp_ = _decompose(t)
            shift = exp_ - 1075
            low = 0 if shift >= 64 else ((mant << shift) & 0xFFFFFFFF)
    return ((-low) & 0xFFFFFFFF) if v < 0.0 else low


def _sat_u64(t):
    if t != t:
        return 0
    return int(t)


def _decompose(t):
    import struct
    b = struct.unpack("<Q", struct.pack("<d", t))[0]
    mant = (b & ((1 << 52) - 1)) | (1 << 52)
    return mant, (b >> 52) & 0x7FF


def _inf_low(t):
    # Inf: exponent field 0x7FF, shift 972 >= 64 -> 0
    return 0


def int_mode():
    return ir.mode() == MODE_INT32


def clamp_lo(x, lo):
    return x.lt(lo).select(lo, x)


def clamp_hi(x, hi):
    return x.gt(hi).select(hi, x)


def int_clamp(x, lo, hi):
    u = ir.unsigned()
    if lo is not None:
        x = m.int_lt(x, lo, u).is_neg().select_i(lo, x)
    if hi is not None:
        x = m.int_lt(hi, x, u).is_neg().select_i(hi, x)
    return x


def flag(c):
    one = bits(1) if int_mode() else k(1.0)
    return c.select(one, 0.0)


# ---- sign / bit manipulation (exact) --------------------------------------------------------------

def identity(x, _):
    return x


def neg(x, _):
    return (-x.bits()).float() if int_mode() else -x


def abs_(x, _):
    return x.bits().abs().float() if int_mode() else x.abs()


def sign(x, _):
    if int_mode():
        return x.ne0().select(x.signbit().select_i(-1, 1).float(), x)
    a = x.abs()
    return a.ne0().select(a.gt(inf()).select(0.0, k(1.0).copysign(x)), x)


def signbit(x, _):
    return flag(x.signbit())


def zero_parts(x):
    if not int_mode():
        return x.abs(), x
    if ir.unsigned():
        return x, bits(0)
    return x, x


def nonzero_number(z):
    return z.ne0() if int_mode() else (z.ne0() & z.le(inf()))


def eqz(x, _):
    return flag(zero_parts(x)[0].eq0())


def nez(x, _):
    return flag(zero_parts(x)[0].ne0())


def gtz(x, _):
    z, s = zero_parts(x)
    return flag(nonzero_number(z) & ~s.signbit())


def ltz(x, _):
    z, s = zero_parts(x)
    return flag(nonzero_number(z) & s.signbit())


def ge_le(x, ge):
    if int_mode():
        uns = ir.unsigned()
        if not uns and ge:
            c = ~x.signbit()
        elif not uns:
            c = x.signbit() | x.eq0()
        elif ge:
            return bits(1)
        else:
            c = x.eq0()
        return flag(c)
    t = x.abs()
    d = t.eq0().select(1.0, 0.0)
    return (t.le(inf()) & (~x.signbit() if ge else x.signbit())).select(1.0, d)


def gez(x, _):
    return ge_le(x, True)


def lez(x, _):
    return ge_le(x, False)


def isinf_cond(x, sign_):
    t = x.abs()
    c = t.le(inf()) & t.gt(flt_max())
    if sign_ is not None:
        c = c & (x.signbit() if sign_ else ~x.signbit())
    return flag(c)


def isfinite(x, _):
    return flag(x.abs().le(flt_max()))


def isinf(x, _):
    return isinf_cond(x, None)


def isposinf(x, _):
    return isinf_cond(x, False)


def isneginf(x, _):
    return isinf_cond(x, True)


def isnan(x, _):
    return flag(x.is_nan())


def logical_not(x, _):
    return flag(x.eq0() if int_mode() else x.is_zero())


# ---- piecewise linear (exact) ---------------------------------------------------------------------

def relu(x, _):
    if ir.unsigned():
        return x
    return x.signbit().select(0.0, x)


def int_relu_max(x, hi):
    lo = None if ir.unsigned() else _vi(0)
    return int_clamp(x.bits(), lo, hi).float()


def relu6(x, _):
    if int_mode():
        return int_relu_max(x, _vi(6))
    return clamp_hi(x.signbit().select(0.0, x), 6.0)


def relu_max_sel(mode, _u, ps, s):
    scalar_slots(mode, ps, (("upper_limit", float("nan")),), s)
    return ""


def relu_max(x, _):
    if int_mode():
        return int_relu_max(x, param(0).bits())
    return clamp_hi(x.signbit().select(0.0, x), param(0))


def relu_min_sel(mode, _u, ps, s):
    scalar_slots(mode, ps, (("lower_limit", float("nan")),), s)
    return ""


def relu_min(x, _):
    if int_mode():
        return int_clamp(x.bits(), param(0).bits(), None).float()
    return clamp_lo(x, param(0))


def hardtanh_sel(mode, _u, ps, s):
    scalar_slots(mode, ps, (("min_val", -1.0), ("max_val", 1.0)), s)
    return ""


def hardtanh(x, _):
    return clamp_hi(clamp_lo(x, param(0)), param(1))


def threshold_sel(_m, _u, ps, s):
    s.f(ps.f("threshold"))
    value = ps.f("value")
    s.f(0.0 if value == 0.0 else value)
    return ""


def threshold(x, _):
    return x.le(param(0)).select(param(1), x)


def heaviside_sel(_m, _u, ps, s):
    s.f(ps.f("value"))
    return ""


def heaviside(x, _):
    t = x.abs()
    d = (~x.signbit() & t.le(inf())).select(1.0, 0.0)
    return t.eq0().select(param(0), d)


def shrink_sel(mode, _u, ps, s):
    lambd = as_dtype(mode, ps.f_or("lambd", 0.5))
    s.f(lambd)
    s.f(-lambd)
    return ""


def hardshrink(x, _):
    return x.abs().le(param(0)).select(0.0, x)


def softshrink(x, _):
    lambd, neg_lambd = param(0), param(1)
    t = x.abs()
    x = x.gt(lambd).select(x - lambd, x)
    x = x.lt(neg_lambd).select(x + lambd, x)
    return t.le(lambd).select(0.0, x)


def leaky_relu_sel(mode, _u, ps, s):
    if mode != MODE_INT32:
        s.f(ps.f_or("negative_slope", 0.01))
    return ""


def leaky_relu(x, _):
    if int_mode():
        return x
    return x.signbit().select(x * param(0), x)


def fill_sel(mode, _u, ps, s):
    v = ps.f("fill_value")
    if mode == MODE_INT32:
        s.raw(int_u32(v))
        return ""
    b = f32_bits(v) & 0x7FFFFFFF if v == 0.0 else f32_bits(v)
    if mode == MODE_BF16:
        b &= 0xFFFF0000
    s.raw(b)
    return ""


def fill(_x, _):
    return param(0)


# ---- arithmetic ---------------------------------------------------------------------------------

def square(x, _):
    if int_mode():
        return m.isquare(x.bits()).float()
    return x * x


def deg2rad(x, _):
    return x * (m.PI / 180.0)


def rad2deg(x, _):
    return x * (180.0 / m.PI)


def reciprocal(x, _):
    d = m.recip(x, True)
    if ir.mode() == MODE_FP32:
        return (x.abs().le(inf()) & x.signbit()).select(d.neg_abs(), d)
    return d


# ---- exponentials and the math library -----------------------------------------------------------

def exp(x, _):
    return m.exp(x, True)


def expm1(x, _):
    return m.expm1(x)


def exp2(x, _):
    return m.exp2(x)


def log(x, _):
    return m.log(x, BASE_E, True)


def log2(x, _):
    return m.log(x, BASE_2, True)


def log10(x, _):
    return m.log(x, BASE_10, True)


def log1p(x, _):
    return m.log1p(x)


def sqrt(x, _):
    return m.sqrt(x)


def rsqrt(x, _):
    return m.rsqrt(x)


def cbrt(x, _):
    return m.cbrt(x)


def sigmoid(x, _):
    return m.sigmoid(x)


def tanh(x, _):
    return m.tanh(x)


def erf(x, _):
    return m.erf(x)


def erfc(x, _):
    return m.erfc(x)


def sin(x, _):
    return m.sincos(x, False)


def cos(x, _):
    return m.sincos(x, True)


def tan(x, _):
    return m.tan(x)


def atan(x, _):
    return m.atan(x)


def asin(x, _):
    return m.asin(x)


def acos(x, _):
    return m.acos(x)


def sinh(x, _):
    return m.sinh(x)


def cosh(x, _):
    return m.cosh(x)


def asinh(x, _):
    return m.asinh(x)


def acosh(x, _):
    return m.acosh(x)


def atanh(x, _):
    return m.atanh(x)


# ---- rounding (exact) -----------------------------------------------------------------------------

def round_parts(a):
    """rint(a) for a = |x| < 2^23 (nearest-even); larger a (and Inf/NaN) pass through."""
    r = (a + 8388608.0) - 8388608.0
    return a.gt(8388607.5).select(a, r)


FLOOR, CEIL, TRUNC, FRAC = range(4)


def rounding(x, kind):
    a = x.abs()
    r = round_parts(a)
    tr = r.gt(a).select(r - 1.0, r)
    if kind == FLOOR:
        r = x.signbit().select(a.gt(r).select(r + 1.0, r), tr)
    elif kind == CEIL:
        r = (~x.signbit()).select(a.gt(r).select(r + 1.0, r), tr)
    else:
        r = tr
    t = r.copysign(x)
    if kind == FRAC:
        return a.gt(flt_max()).select(nan(), x - t)
    return t


def floor(x, _):
    return rounding(x, FLOOR)


def ceil(x, _):
    return rounding(x, CEIL)


def trunc(x, _):
    return rounding(x, TRUNC)


def frac(x, _):
    return rounding(x, FRAC)


def _sat_i32(v):
    """Rust's saturating `f64 as i32`."""
    if v != v:
        return 0
    if v >= 2147483647.0:
        return 2147483647
    if v <= -2147483648.0:
        return -2147483648
    return int(v)


def round_sel(_m, _u, ps, s):
    dec = _sat_i32(ps.f_or("decimals", 0.0))
    if dec == 0:
        return "v=zero"
    s.f(fmath.pow10(min(abs(dec), 2147483647)))
    return "v=pos" if dec > 0 else "v=neg"


def round_(x, ps):
    pw = param(0)
    v = var(ps)
    if v == "pos":
        t = x * pw
    elif v == "neg":
        t = m.div(x, pw, False)
    else:
        t = x
    t = round_parts(t.abs()).copysign(t)
    if v == "pos":
        return t.abs().gt(flt_max()).select(t, m.div(t, pw, False))
    if v == "neg":
        return t * pw
    return t


# ---- clamps with scalar bounds ----------------------------------------------------------------

def clamp_sel(mode, _u, ps, s):
    lo, hi = ps.opt_f("lo"), ps.opt_f("hi")
    for v in (lo, hi):
        if v is not None:
            if mode == MODE_INT32:
                s.raw(int_u32(v))
            else:
                s.f(v)
    if lo is not None and hi is not None:
        return "v=both"
    if lo is not None:
        return "v=lo"
    if hi is not None:
        return "v=hi"
    return "v=none"


def clamp(x, ps):
    v = var(ps)
    lo = param(0) if v in ("both", "lo") else None
    hi = param(1) if v == "both" else param(0) if v == "hi" else None
    if int_mode():
        return int_clamp(x.bits(), None if lo is None else lo.bits(), None if hi is None else hi.bits()).float()
    if lo is not None:
        x = clamp_lo(x, lo)
    return x if hi is None else clamp_hi(x, hi)


# ---- activations ----------------------------------------------------------------------------------

def silu(x, _):
    d = x * m.sigmoid(x)
    if ir.mode() == MODE_BF16:
        return d.abs().le(bits(0x00800000)).select(0.0, d)
    return d


def div_const(a, c):
    q = a * (1.0 / c)
    return q + (a - q * c) * (1.0 / c)


def ramp(x, d, hi):
    e = x + d
    return clamp_hi(e.signbit().select(0.0, e), hi)


def hardsigmoid(x, _):
    return div_const(ramp(x, 3.0, 6.0), 6.0)


def hardswish(x, _):
    t = div_const(x * ramp(x, 3.0, 6.0), 6.0)
    return x.gt(3.0).select(x, t)


def hardmish(x, _):
    return x * (ramp(x, 2.0, 2.0) * 0.5)


def softsign(x, _):
    return x * m.recip(x.abs() + 1.0, True)


def tanhshrink(x, _):
    d = x - m.tanh(x)
    z = x * x
    tail = m.horner(z, m.coefs("tanh_tail", 0.0, 1.0, 9)) * z * x
    return x.abs().lt(1.0).select(-tail, d)


def log_sigmoid(x, _):
    l = m.log1p(m.exp(x.neg_abs(), True))
    x = reload_x()
    return x.signbit().select(x - l, -l)


def softplus_sel(_m, _u, ps, s):
    beta = ps.f_or("beta", 1.0)
    threshold_ = ps.f_or("threshold", 20.0)
    if beta == 0.0:
        return "v=inf"
    if beta != 1.0:
        s.f(beta)
    s.f(threshold_)
    return "v=one" if beta == 1.0 else "v=gen"


def softplus(x, ps):
    v = var(ps)
    if v == "inf":
        return inf()
    one = v == "one"
    beta = k(1.0) if one else param(0)
    thr = param(0) if one else param(1)
    d = m.log1p(m.exp(x * beta, True))
    d = d if one else m.div(d, beta, False)
    x = reload_x()
    return (x * beta).gt(thr).select(x, d)


def alpha_sel(_m, _u, ps, s):
    s.f(ps.f_or("alpha", 1.0))
    return ""


def elu(x, _):
    return x.signbit().select(m.expm1(x) * param(0), x)


def celu_sel(_m, _u, ps, s):
    alpha = ps.f_or("alpha", 1.0)
    if alpha == 1.0:
        return "v=one"
    s.f(alpha)
    return "v=gen"


def celu(x, ps):
    one = var(ps) == "one"
    alpha = k(1.0) if one else param(0)
    t = x if one else m.div(x, alpha, False)
    return x.signbit().select(m.expm1(t) * alpha, x)


SELU_SCALE = 1.0507009873554805
SELU_ALPHA = 1.6732632423543772


def selu_sel(_m, _u, ps, s):
    scale = ps.f_or("scale", SELU_SCALE)
    alpha = ps.f_or("alpha", SELU_ALPHA)
    s.f(scale * alpha)
    s.f(scale)
    return ""


def selu(x, _):
    return x.signbit().select(m.expm1(x) * param(0), x * param(1))


EXP_M40 = 4.248354255291589e-18


def mish(x, _):
    u = m.exp(x, True)
    n = u * (u + 2.0)
    q = x * m.div(n, n + 2.0, False)
    q = x.gt(20.0).select(x, q)
    return x.lt(-40.0).select(x * m.exp(x + 40.0, True) * EXP_M40, q)


def softcap_sel(_m, _u, ps, s):
    cap = ps.f_or("cap", 50.0)
    if cap == 0.0:
        raise Rejected("SOFTCAP requires a non-zero beta")
    s.f(cap)
    return ""


def softcap(x, _):
    cap = param(0)
    return m.tanh(m.div(x, cap, False)) * cap


def rpow_sel(_m, _u, ps, s):
    base = ps.f("exponent")
    if base == 0.0:
        return "v=zero"
    lb = _log2(abs(base))
    hi = m.f32r(lb)
    s.f(hi)
    corr = lb != hi or not fmath.is_integer(lb)
    if corr:
        s.f(lb - hi)
    if not corr:
        return "v=exact_neg" if base < 0.0 else "v=exact_pos"
    return "v=corr_neg" if base < 0.0 else "v=corr_pos"


def _log2(x):
    if x == _pymath.inf:
        return _pymath.inf
    if x != x:
        return x
    return fmath.log2(x)


def rpow(x, ps):
    v = var(ps)
    if v == "zero":
        d = x.signbit().select(inf(), 0.0)
        if ir.mode() == MODE_BF16:
            one = x.signbit().select(nan(), 1.0)
        else:
            one = k(1.0)
        return m.fix_nan(x, x.is_zero().select(one, d))
    y = x * param(0)
    d = m.exp2(y)
    if v.startswith("corr"):
        lo = (x.mul_sub(param(0), y) + x * param(1)) * m.LN2
        d = y.abs().lt(126.0).select(d + d * lo, d)
    if v.endswith("neg"):
        a = x.abs()
        r = round_parts(a)
        d = (r - a).ne0().select(nan(), d)
        h = r * 0.5
        d = (round_parts(h) - h).ne0().select(-d, d)
    return d


def logit_sel(_m, _u, ps, s):
    e = ps.opt_f("eps")
    if e is None:
        return "v=none"
    lo, hi = (e, 1.0 - e) if e <= 0.5 else (1.0 - e, e)
    s.f(lo)
    s.f(hi)
    return "v=eps"


def logit(x, ps):
    eps = var(ps) == "eps"

    def clamp_(x):
        return x.lt(param(0)).select(param(0), clamp_hi(x, param(1))) if eps else x

    x0 = clamp_(x)
    d = m.ln(x0) - m.log1p(-x0)
    x = clamp_(reload_x())
    mid = x.le(0.75) & x.ge(0.25)
    d = mid.select(m.log1p(m.div((x + x) - 1.0, 1.0 - x, False)), d)
    d = x.signbit().select(nan(), d)
    d = x.gt(1.0).select(nan(), d)
    t = x.abs()
    d = t.eq0().select(neg_inf(), d)
    return (t - 1.0).eq0().select(inf(), d)


def gelu(x, ps):
    if ps.b("tanh"):
        s = (x + (x * x * x * 0.044715).rounded()) * 0.7978845608028654
        return x * 0.5 * (m.tanh(s) + 1.0)
    d = m.erf(x * 0.7071067811865475) + 1.0
    x = reload_x()
    return x * 0.5 * d


# ---- pow with a scalar exponent -------------------------------------------------------------------

def int_pow(x, n):
    """x^n for integer n >= 1 by square-and-multiply."""
    b = x
    d = None
    while True:
        if n & 1:
            d = b if d is None else d * b
        n >>= 1
        if n == 0:
            return d
        b = b * b


POW_INT_KEYS = tuple(f"v=p{i}" for i in range(1, 17)) + tuple(f"v=m{i}" for i in range(1, 17))
POW_VARIANTS = ("v=zero", "v=sqrt", "v=odd_pos", "v=odd_neg", "v=even_pos", "v=even_neg", "v=frac_pos",
                "v=frac_neg") + POW_INT_KEYS


def pow_sel(_m, _u, ps, s):
    e = ps.f("exponent")
    if e == 0.0:
        return "v=zero"
    is_int = fmath.is_integer(e)
    if is_int and abs(e) <= 16.0:
        n = int(abs(e))
        return POW_INT_KEYS[n - 1 + (16 if e < 0.0 else 0)]
    if e == 0.5:
        return "v=sqrt"
    s.f(e)
    odd = fmath.is_odd_integer(e)
    if odd:
        return "v=odd_pos" if e > 0.0 else "v=odd_neg"
    if is_int:
        return "v=even_pos" if e > 0.0 else "v=even_neg"
    return "v=frac_pos" if e > 0.0 else "v=frac_neg"


def pow_scalar(x, ps):
    v = var(ps)
    if v == "zero":
        return k(1.0)
    if v[:1] in ("p", "m") and v[1:].isdigit():
        n = int(v[1:])
        if v.startswith("p"):
            return int_pow(x, n)
        r = m.recip(x, True)
        t = x.abs()
        r = (t.gt(bits(0x7E7FFFFF)) & t.lt(bits(0x7E800001))).select(bits(0x00800000).copysign(x), r)
        return int_pow(r, n)
    if v == "sqrt":
        return m.sqrt(x)
    odd = v.startswith("odd")
    is_int = not v.startswith("frac")
    positive = v.endswith("pos")
    d = m.exp(m.ln(x.abs()) * param(0), True)
    x = reload_x()
    a = x.abs()
    d = a.eq0().select(k(0.0) if positive else inf() if is_int else nan(), d)
    d = a.gt(flt_max()).select(inf() if positive else k(0.0), d)
    d = m.fix_nan(x, d)
    if odd:
        return x.signbit().select(-d, d)
    if not is_int:
        return (x.signbit() & x.abs().ne0()).select(nan(), d)
    return d


# ---- scalar maximum / minimum -------------------------------------------------------------------

def scalar_sel(mode, _u, ps, s):
    scalar_slots(mode, ps, (("scalar", float("nan")),), s)
    return ""


def minmax(x, mx):
    s = param(0)
    if int_mode():
        xi, si = x.bits(), s.bits()
        lt = m.int_lt(xi, si, ir.unsigned()) if mx else m.int_lt(si, xi, ir.unsigned())
        return lt.is_neg().select(s, x)
    return x.lt(s).select(s, x) if mx else x.gt(s).select(s, x)


def maximum(x, _):
    return minmax(x, True)


def minimum(x, _):
    return minmax(x, False)


# ---- scalar arithmetic (unary_chain building blocks) ----------------------------------------------

def add_scalar(x, _):
    return x + param(0)


def sub_scalar(x, _):
    return x - param(0)


def rsub_scalar(x, _):
    return param(0) - x


def mul_scalar(x, _):
    return x * param(0)


def div_scalar(x, _):
    return m.div(x, param(0), False)


def mac_sel(_m, _u, ps, s):
    s.f(ps.f("a"))
    s.f(ps.f("b"))
    return ""


def mac(x, _):
    return x * param(0) + param(1)


# ---- integer bitwise ops with a scalar operand ----------------------------------------------------

def bitwise_sel(_m, _u, ps, s):
    s.raw(int_u32(ps.f("scalar")))
    return ""


def shift_sel(left, unsigned, ps):
    s = fmath.trunc(ps.f("scalar"))
    if s <= 0.0:
        return N_KEYS[0]
    if not left and not unsigned:
        return N_KEYS[int(min(s, 31.0))]
    return N_KEYS[int(min(s, 32.0))]


def shl_sel(_m, unsigned, ps, _s):
    return shift_sel(True, unsigned, ps)


def shr_sel(_m, unsigned, ps, _s):
    return shift_sel(False, unsigned, ps)


def bitwise_and(x, _):
    return (x.bits() & param(0).bits()).float()


def bitwise_or(x, _):
    return (x.bits() | param(0).bits()).float()


def bitwise_xor(x, _):
    return (x.bits() ^ param(0).bits()).float()


def bitwise_shl(x, ps):
    s = var_n(ps)
    return bits(0) if s >= 32 else x.bits().shl(s).float()


def bitwise_shr(x, ps):
    s = var_n(ps)
    if ir.unsigned():
        return bits(0) if s >= 32 else x.bits().shr(s).float()
    return x.bits().sar(min(s, 31)).float()


def bitwise_not(x, _):
    return (~x.bits()).float()


# ---- rdiv, remainder, fmod with scalars -----------------------------------------------------------

def div_specials(a, b):
    r = m.recip(b, True)
    q0 = a * r
    q = q0 + (a - b * q0) * r
    q = q0.abs().gt(flt_max()).select(q0, q)
    return r.abs().eq0().select(q0, q)


def rdiv_sel(_m, _u, ps, s):
    rm = ps.s("rounding_mode")
    if rm is None:
        key = "v=none"
    elif rm == "floor":
        key = "v=floor"
    elif rm == "trunc":
        key = "v=trunc"
    else:
        raise Rejected("rdiv: unsupported rounding_mode")
    s.f(ps.f("value"))
    return key


def rdiv(x, ps):
    d = div_specials(param(0), x)
    v = var(ps)
    if v == "floor":
        return rounding(d, FLOOR)
    if v == "trunc":
        return rounding(d, TRUNC)
    return d


def modulo_sel(mode, _u, ps, sl):
    scalar = ps.f("scalar")
    if mode == MODE_INT32:
        if scalar <= 0.0:
            raise Rejected("remainder: Divisor must be positive for unsigned integer inputs")
        raise Rejected("ttnn-regen: ttnn.remainder(uint32 operand) not implemented")
    s = as_dtype(mode, scalar)
    if s == 0.0:
        return "v=zero"
    sl.f(s)
    return "v=pos" if s > 0.0 else "v=neg"


def modulo(x, ps, python_style):
    if int_mode():
        raise Rejected("ttnn-regen: ttnn.remainder(uint32 operand) not implemented")
    v = var(ps)
    if v == "zero":
        return nan()
    s = param(0)
    n = rounding(m.div(x, s, False), FLOOR if python_style else TRUNC)
    r = x - n * s
    if python_style and v == "pos":
        r = r.signbit().select(r + s, r)
        r = r.ge(s).select(r - s, r)
    elif python_style:
        r = r.gt(0.0).select(r + s, r)
    return m.fix_nan(x, r)


def remainder(x, ps):
    return modulo(x, ps, True)


def fmod(x, ps):
    return modulo(x, ps, False)


def prelu(x, _):
    return x.signbit().select(x * param(0), x)


# ---- polyval: Horner's rule in fp32 (coefficients highest degree first) ---------------------------

POLY_MAX = 64
POLY_LONG_KEYS = tuple(f"v=n{i}" for i in range(33, 65))


def polyval_sel(_m, _u, ps, s):
    cs = ps.t("coeffs")
    if not cs:
        raise Rejected("polyval requires at least one coefficient")
    if len(cs) > POLY_MAX:
        raise Rejected("ttnn-regen: polyval with more than 64 coefficients not implemented")
    for c in cs:
        s.f(c)
    return N_KEYS[len(cs)] if len(cs) < len(N_KEYS) else POLY_LONG_KEYS[len(cs) - len(N_KEYS)]


def polyval(x, ps):
    n = var_n(ps)
    d = param(0)
    for i in range(1, n):
        d = d * x + param(i)
    return d


# ---- erfinv ---------------------------------------------------------------------------------------

def erfinv_core(x):
    w = -m.ln((1.0 - x) * (x + 1.0))
    central = m.horner(w - 2.5, m.coefs("erfinv_central", -2.5, 2.5, 9))
    tail = m.horner(m.sqrt(w) - 3.0, m.coefs("erfinv_tail", -0.77, 1.2, 9))
    return w.lt(5.0).select(central, tail) * x


def erfinv(x, _):
    d = erfinv_core(x)
    a = x.abs()
    d = a.gt(1.0).select(nan(), d)
    return (a - 1.0).eq0().select(inf().copysign(x), d)


# ---- xielu ----------------------------------------------------------------------------------------

XIELU_BETA = 0.5
XIELU_EPS = -1e-6


def xielu_sel(_m, _u, ps, s):
    s.f(ps.f_or("alpha_p", 0.8))
    s.f(ps.f_or("alpha_n", 0.8))
    return ""


def xielu(x, _):
    alpha_p, alpha_n = param(0), param(1)
    e = x.gt(XIELU_EPS).select(XIELU_EPS, x)
    r = (m.expm1(e) - x) * alpha_n + x * XIELU_BETA
    return x.gt(0.0).select(((x * alpha_p).rounded() + XIELU_BETA) * x, r)


FIU = DT_F | DT_I | DT_U
CLAMP_KEYS = ("v=both", "v=lo", "v=hi", "v=none")

OPS = (
    # sign / bit manipulation
    exact("ttnn.identity", identity).dt(FIU),
    exact("ttnn.neg", neg).dt(DT_F | DT_I),
    exact("ttnn.abs", abs_).dt(FIU),
    exact("ttnn.sign", sign),
    exact("ttnn.signbit", signbit).dt(DT_F | DT_I),
    exact("ttnn.eqz", eqz).dt(FIU),
    exact("ttnn.nez", nez).dt(FIU),
    exact("ttnn.gtz", gtz).dt(FIU),
    exact("ttnn.ltz", ltz).dt(FIU),
    exact("ttnn.gez", gez).dt(FIU),
    exact("ttnn.lez", lez).dt(FIU),
    exact("ttnn.isfinite", isfinite),
    exact("ttnn.isinf", isinf),
    exact("ttnn.isposinf", isposinf),
    exact("ttnn.isneginf", isneginf),
    exact("ttnn.isnan", isnan),
    exact("ttnn.logical_not", logical_not).dt(FIU),
    # piecewise linear
    exact_nan("ttnn.relu", relu).dt(FIU),
    exact_nan("ttnn.relu6", relu6).dt(FIU),
    exact_nan("ttnn.relu_max", relu_max).dt(FIU).sel(relu_max_sel, ("",)),
    exact_nan("ttnn.relu_min", relu_min).dt(FIU).sel(relu_min_sel, ("",)),
    exact_nan("ttnn.hardtanh", hardtanh).sel(hardtanh_sel, ("",)),
    exact_nan("ttnn.threshold", threshold).sel(threshold_sel, ("",)),
    exact("ttnn.heaviside", heaviside).sel(heaviside_sel, ("",)),
    exact("ttnn.hardshrink", hardshrink).sel(shrink_sel, ("",)),
    defn("ttnn.softshrink", softshrink, False, True, True).sel(shrink_sel, ("",)),
    op("ttnn.leaky_relu", leaky_relu).dt(DT_F | DT_U).sel(leaky_relu_sel, ("",)),
    exact("ttnn.fill", fill).dt(FIU).sel(fill_sel, ("",)),
    # arithmetic
    op("ttnn.square", square).dt(FIU),
    op("ttnn.deg2rad", deg2rad),
    op("ttnn.rad2deg", rad2deg),
    op("ttnn.reciprocal", reciprocal),
    # exponentials and the math library
    op("ttnn.exp", exp),
    op("ttnn.expm1", expm1),
    op("ttnn.exp2", exp2),
    op("ttnn.log", log),
    op("ttnn.log2", log2),
    op("ttnn.log10", log10),
    op("ttnn.log1p", log1p),
    op("ttnn.sqrt", sqrt),
    op("ttnn.rsqrt", rsqrt),
    op("ttnn.cbrt", cbrt),
    op("ttnn.sigmoid", sigmoid),
    op("ttnn.sigmoid_accurate", sigmoid),
    op("ttnn.tanh", tanh),
    op("ttnn.erf", erf),
    op("ttnn.erfc", erfc),
    op("ttnn.sin", sin),
    op("ttnn.cos", cos),
    op("ttnn.tan", tan),
    op("ttnn.atan", atan),
    op("ttnn.asin", asin),
    op("ttnn.acos", acos),
    op("ttnn.sinh", sinh),
    op("ttnn.cosh", cosh),
    op("ttnn.asinh", asinh),
    op("ttnn.acosh", acosh),
    op("ttnn.atanh", atanh),
    # rounding
    exact("ttnn.floor", floor),
    exact("ttnn.ceil", ceil),
    exact("ttnn.trunc", trunc),
    exact("ttnn.frac", frac),
    op("ttnn.round", round_).sel(round_sel, ("v=zero", "v=pos", "v=neg")),
    # clamps
    exact_nan("ttnn.clamp", clamp).dt(FIU).sel(clamp_sel, CLAMP_KEYS),
    exact_nan("ttnn.clip", clamp).dt(FIU).sel(clamp_sel, CLAMP_KEYS),
    # activations
    op("ttnn.silu", silu),
    op("ttnn.swish", silu),
    op("ttnn.hardsigmoid", hardsigmoid),
    op("ttnn.hardswish", hardswish),
    op("ttnn.hardmish", hardmish),
    op("ttnn.softsign", softsign),
    op("ttnn.tanhshrink", tanhshrink),
    op("ttnn.log_sigmoid", log_sigmoid),
    op("ttnn.softplus", softplus).sel(softplus_sel, ("v=inf", "v=one", "v=gen")),
    op("ttnn.elu", elu).sel(alpha_sel, ("",)),
    op("ttnn.celu", celu).sel(celu_sel, ("v=one", "v=gen")),
    op("ttnn.selu", selu).sel(selu_sel, ("",)),
    op("ttnn.mish", mish),
    op("ttnn.softcap", softcap).sel(softcap_sel, ("",)),
    op("ttnn.rpow", rpow).sel(rpow_sel, ("v=zero", "v=exact_pos", "v=exact_neg", "v=corr_pos", "v=corr_neg")),
    op("ttnn.logit", logit).sel(logit_sel, ("v=none", "v=eps")),
    op("ttnn.gelu", gelu).discrete(("tanh=false", "tanh=true")),
    op("ttnn.pow", pow_scalar).sel(pow_sel, POW_VARIANTS),
    # scalar maximum / minimum
    exact_nan("ttnn.maximum", maximum).dt(FIU).sel(scalar_sel, ("",)),
    exact_nan("ttnn.minimum", minimum).dt(FIU).sel(scalar_sel, ("",)),
    # scalar arithmetic
    op("unary.add_scalar", add_scalar).sel(scalar_sel, ("",)),
    op("unary.sub_scalar", sub_scalar).sel(scalar_sel, ("",)),
    op("unary.rsub_scalar", rsub_scalar).sel(scalar_sel, ("",)),
    op("unary.mul_scalar", mul_scalar).sel(scalar_sel, ("",)),
    op("unary.div_scalar", div_scalar).sel(scalar_sel, ("",)),
    op("unary.mac", mac).sel(mac_sel, ("",)),
    # integer bitwise
    exact("ttnn.bitwise_and", bitwise_and).dt(DT_I | DT_U).sel(bitwise_sel, ("",)),
    exact("ttnn.bitwise_or", bitwise_or).dt(DT_I | DT_U).sel(bitwise_sel, ("",)),
    exact("ttnn.bitwise_xor", bitwise_xor).dt(DT_I | DT_U).sel(bitwise_sel, ("",)),
    exact("ttnn.bitwise_left_shift", bitwise_shl).dt(DT_I | DT_U).sel(shl_sel, N_KEYS),
    exact("ttnn.logical_left_shift", bitwise_shl).dt(DT_I | DT_U).sel(shl_sel, N_KEYS),
    exact("ttnn.bitwise_right_shift", bitwise_shr).dt(DT_I | DT_U).sel(shr_sel, N_KEYS),
    exact("ttnn.bitwise_not", bitwise_not).dt(DT_I | DT_U),
    # rdiv, remainder, fmod, prelu
    op("ttnn.rdiv", rdiv).sel(rdiv_sel, ("v=none", "v=floor", "v=trunc")),
    op("ttnn.remainder", remainder).dt(DT_F | DT_U).sel(modulo_sel, ("v=zero", "v=pos", "v=neg")),
    op("ttnn.fmod", fmod).sel(modulo_sel, ("v=zero", "v=pos", "v=neg")),
    op("ttnn.prelu", prelu).sel(scalar_sel, ("",)),
    # typecast between float formats: the framework rounds on store
    defn("unary.convert_float", identity, False, False, False),
    op("ttnn.polyval", polyval).sel(polyval_sel, POLY_KEYS),
    op("ttnn.erfinv", erfinv),
    op("ttnn.xielu", xielu).sel(xielu_sel, ("",)),
)

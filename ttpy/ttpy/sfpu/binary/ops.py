# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Binary-kernel programs: pow, logaddexp, atan2, the GLU family, the gamma
family, Bessel functions, integer pow / remainder, typecasts."""

from .. import fmath
from .. import math as m
from ..asm import Rejected
from ..ir import _vi, bits, k, param
from ..math import BASE_E, PI, fix_nan, flt_max, inf, nan, neg_inf
from . import Def, reload, spill, unspill
from ..unary.ops import int_pow


def is_integer_odd(y):
    """y - rint(y) (0 for integers; forced to 0 for |y| >= 2^22) and the parity of rint(y) in bit 0."""
    r = y + m.MAGIC
    frac = y - (r - m.MAGIC)
    big = y.abs().gt(4194304.0)
    return big.select(0.0, frac), big.select(0.0, r).bits() & 1


# ---- pow(x, y) -----------------------------------------------------------------------------------------

def pow_(xs, _):
    x, y = xs[0], xs[1]
    e = m.exp(m.ln(x.abs()) * y, True)
    a = x.abs()
    e = a.eq0().select(y.signbit().select(inf(), 0.0), e)
    e = a.gt(flt_max()).select(y.signbit().select(0.0, inf()), e)
    frac, odd = is_integer_odd(y)
    neg = x.signbit()
    e = (neg & odd.ne0()).select(-e, e)
    e = (neg & frac.ne0() & a.ne0()).select(nan(), e)
    e = fix_nan(y, fix_nan(x, e))
    ay = y.abs()
    e = ay.eq0().select(1.0, e)
    e = (ay.gt(flt_max()) & ay.lt(bits(0x7F800001)) & (a - 1.0).eq0()).select(1.0, e)
    return (x - 1.0).eq0().select(1.0, e)


# ---- logaddexp / logaddexp2 ----------------------------------------------------------------------------

def _logaddexp_impl(xs, base2):
    a, b = xs[0], xs[1]
    t = a - b
    nan_diff = t.is_nan()
    a, b, t = nan_diff.select(a + b, a), nan_diff.select(a + b, b), nan_diff.select(neg_inf(), t)
    mx = a.max(b)
    t = t.neg_abs()
    e = m.exp2(t) if base2 else m.exp(t, True)
    v = m.log1p(e)
    return mx + ((v * m.LOG2_E).rounded() if base2 else v)


def logaddexp(xs, _):
    return _logaddexp_impl(xs, False)


def logaddexp2(xs, _):
    return _logaddexp_impl(xs, True)


# ---- xlogy, hypot, atan2, ldexp --------------------------------------------------------------------------

def xlogy(xs, _):
    return xs[0] * m.log(xs[1], BASE_E, True)


def hypot(xs, _):
    a, b = xs[0], xs[1]
    return m.sqrt((a * a).rounded() + (b * b).rounded())


def atan2(xs, _):
    y, x = xs[0], xs[1]
    ay, ax = y.abs(), x.abs()
    lo, hi = ax.min(ay), ax.max(ay)
    q = m.div(lo, hi, False)
    q = hi.gt(flt_max()).select(0.0, q)
    q = lo.gt(flt_max()).select(1.0, q)
    q = hi.eq0().select(0.0, q)
    d = m.atan01(q)
    d = ay.gt(ax).select(PI / 2.0 - d, d)
    d = x.signbit().select(PI - d, d)
    d = y.signbit().select(-d, d)
    return fix_nan(y, fix_nan(x, d))


def ldexp(xs, _):
    return xs[0] * m.exp2(xs[1])


def snake_beta(xs, _):
    x, alpha, beta = xs[0], xs[1], xs[2]
    s = m.sincos(x * alpha, False)
    return x + m.div(s * s, beta, False)


def bias_gelu_fast(xs, _):
    t = xs[0] + xs[1]
    return m.sigmoid(t * 1.702) * t


# ---- integer power ---------------------------------------------------------------------------------------

IPOW_KEYS = tuple(f"v=n{i}" for i in range(32))
IPOW_VARIANTS = IPOW_KEYS + ("v=big",)


def ipow_sel(ps, s):
    n = ps.i("n")
    if n < 0:
        raise Rejected("ttnn.pow does not support negative integer powers of integer inputs")
    if n < 32:
        return IPOW_KEYS[n]
    mm = n % (1 << 30)
    if mm == 0:
        mm = 1 << 30
    s.raw(mm)
    return "v=big"


def ipow(xs, ps):
    x = xs[0].bits()
    v = ps.s("v") or ""
    if v == "big":
        r = _vi(1)
        b = x
        for bit in range(31):
            d = m.imul(r, b)
            r = param(0).bits().shl(31 - bit).is_neg().select_i(d, r)
            if bit < 30:
                b = m.isquare(b)
        return (x & 1).eq0().select_i(0, r).float()
    assert v.startswith("n"), "ipow variant"
    n = int(v[1:])
    if n == 0:
        return bits(1)
    b = x
    r = None
    while True:
        if n & 1:
            r = b if r is None else m.imul(r, b)
        n >>= 1
        if n == 0:
            return r.float()
        b = m.isquare(b)


# ---- unsigned integer remainder ----------------------------------------------------------------------

def urem(xs, _):
    a, b = xs[0].bits(), xs[1].bits()
    r = _vi(0)
    t = a
    for _ in range(32):
        r = (r << 1) | t.shr(31)
        t = t << 1
        d = r - b
        r = (~d.is_neg()).select_i(d, r)
    d = a - b
    return b.is_neg().select_i((a.is_neg() & ~d.is_neg()).select_i(d, a), r).float()


# ---- GLU family ------------------------------------------------------------------------------------------

def mul_float(xs, _):
    return xs[0] * xs[1]


def mul_int(xs, _):
    return m.imul(xs[0].bits(), xs[1].bits()).float()


def situ_glu_sel(ps, s):
    beta1, beta2 = ps.f("beta1"), ps.f("beta2")
    s.f(fmath.fdiv(1.0, beta2))
    s.f(beta2)
    s.f(fmath.fdiv(1.0, beta1))
    s.f(beta1)
    return ""


def situ_glu(xs, _):
    g, u = xs[0], xs[1]
    tu = m.tanh(u * param(0)) * param(1)
    tg = m.tanh(g * param(2)) * param(3)
    return m.sigmoid(g) * tg * tu


def clamped_silu_glu_sel(ps, s):
    limit = ps.f("limit")
    s.f(limit)
    s.f(-limit)
    return ""


def clamped_silu_glu(xs, _):
    limit, neg_limit = param(0), param(1)
    g = xs[0].gt(limit).select(limit, xs[0])
    u = xs[1].gt(limit).select(limit, xs[1])
    u = u.lt(neg_limit).select(neg_limit, u)
    return g * m.sigmoid(g) * u


# ---- gamma family ----------------------------------------------------------------------------------------

def _shift_up(z, acc, to, steps, step):
    for _ in range(steps):
        c = z.lt(to)
        acc = c.select(step(acc, z), acc)
        z = c.select(z + 1.0, z)
    return z, acc


def _frac_part(x):
    return x - ((x + m.MAGIC) - m.MAGIC)


def lgamma(xs, _):
    x = xs[0]
    spill(x, 0)
    y = x.signbit().select(1.0 - x, x)
    spill(y, 1)
    z, pr = _shift_up(y, k(1.0), 8.0, 8, lambda pr, z: pr * z)
    spill(pr, 2)
    lz = m.ln(z)
    stirling = ((z - 0.5) * lz).rounded() - z + 0.9189385332046727
    r = m.recip(z, False)
    t = r * r
    q = (m.horner(t, (1.0 / 12.0, -1.0 / 360.0, 1.0 / 1260.0, -1.0 / 1680.0)) * r).rounded()
    res = stirling + q - m.ln(unspill(2))
    y = unspill(1)
    for c, nm in ((1.0, "lgamma1"), (2.0, "lgamma2")):
        d = y - c
        res = d.abs().lt(0.2500001).select(m.horner(d, m.coefs(nm, -0.25, 0.25, 10)) * d, res)
    x = unspill(0)
    refl = (1.1447298858494002 - m.ln(m.sincos(_frac_part(x) * PI, False).abs())) - res
    res = x.signbit().select(refl, res)
    x = unspill(0)
    res = (_frac_part(x).abs().eq0() & x.le(0.0)).select(inf(), res)
    a = x.abs()
    res = (a.gt(4194304.0) & x.signbit()).select(inf(), res)
    return a.gt(flt_max()).select(a, res)


def digamma(xs, _):
    z, acc = _shift_up(xs[0], k(0.0), 8.0, 8, lambda acc, z: acc + m.recip(z, False))
    spill(acc, 0)
    lz = m.ln(z)
    r = m.recip(z, False)
    t = r * r
    q = (m.horner(t, (1.0 / 12.0, -1.0 / 120.0, 1.0 / 252.0, -1.0 / 240.0, 1.0 / 132.0)) * t).rounded()
    res = (lz + r * -0.5) - q - unspill(0)
    x = reload(0)
    res = x.gt(flt_max()).select(x, res)
    return x.eq0().select(neg_inf(), res)


def _bessel(x, order):
    if order == 1:
        x = x.lt(-88.5).select(-88.5, x.gt(88.5).select(88.5, x))
    series, asym = ("i0_series", "i0_asym") if order == 0 else ("i1_series", "i1_asym")
    a = x.abs()
    r = m.horner(x * x * 0.25, m.coefs(series, 0.0, 16.0, 8))
    if order == 1:
        r = r * x * 0.5
    big = m.rsqrt(a) * m.horner(m.recip(a, False), m.coefs(asym, 1.0 / 90.0, 0.125, 6))
    h = a * 0.5
    e = m.exp(h.gt(80.0).select(80.0, h), False)
    big = a.gt(100.0).select(inf(), big * e * e)
    if order == 1:
        big = x.signbit().select(-big, big)
    r = a.gt(8.0).select(big, r)
    return a.gt(flt_max()).select(a if order == 0 else x, r)


def i0(xs, _):
    return _bessel(xs[0], 0)


def i1(xs, _):
    return _bessel(xs[0], 1)

BERNOULLI = (1.0 / 6.0, -1.0 / 30.0, 1.0 / 42.0, -1.0 / 30.0, 5.0 / 66.0)


def _factorial(n):
    out = 1
    for i in range(1, n + 1):
        out *= i
    return out

POLYGAMMA_KEYS = tuple(f"v=n{i}" for i in range(1, 11))


def polygamma_sel(ps, _):
    n = ps.i("n")
    if not 1 <= n <= 10:
        raise Rejected("ttnn.polygamma: k must be between 1 and 10")
    return POLYGAMMA_KEYS[n - 1]


def polygamma(xs, ps):
    v = ps.s("v")
    assert v is not None and v.startswith("n"), "polygamma variant"
    n = int(v[1:])
    x = xs[0]
    z, acc = _shift_up(x, k(0.0), 10.0, 10, lambda acc, z: acc + int_pow(m.recip(z, True), n + 1).rounded())
    u = m.recip(z, True)
    un = int_pow(u * 16.0, n)
    cs = [1.0 / float(n), 0.5]
    for i0_, b in enumerate(BERNOULLI):
        i = i0_ + 1
        c = b * float(_factorial(n + 2 * i - 1)) / float(_factorial(2 * i) * _factorial(n))
        cs.append(c)
        if i < len(BERNOULLI):
            cs.append(0.0)
    sign = 1.0 if n % 2 == 1 else -1.0
    scale = sign * float(_factorial(n))
    s16 = fmath.powi(16.0, -n)
    scaled = [c * scale * s16 for c in cs]
    q = (m.horner(u, scaled) * un).rounded()
    res = acc * scale + q
    return x.gt(flt_max()).select(fix_nan(x, k(0.0)), res)


def div_or_zero(xs, _):
    return xs[1].eq0().select(0.0, m.div(xs[0], xs[1], False))


# ---- typecast --------------------------------------------------------------------------------------------

I32_MIN = 0x80000000
I32_MAX = 0x7FFFFFFF
U32_MAX = 0xFFFFFFFF


def _int_name(ps, key):
    v = ps.s(key)
    if v in ("int32", "uint32", "uint16", "uint8"):
        return v
    raise Rejected("typecast: unknown integer type")


def f2i(xs, ps):
    out = _int_name(ps, "out")
    x = xs[0] + 0.5 if ps.b("round_half") else xs[0]
    e = x.exponent()
    mag = x.mantissa(True).shl_by(e - 23)
    mag = e.is_neg().select_i(0, mag)
    limit, sat_pos = {"int32": (31, I32_MAX), "uint32": (32, U32_MAX), "uint16": (16, 0xFFFF)}.get(out, (31, I32_MAX))
    e = e - limit
    signed_like = out in ("int32", "uint8")
    sat = x.signbit().select_i(I32_MIN, sat_pos) if signed_like else _vi(sat_pos)
    mag = (~e.is_neg()).select_i(sat, mag)
    if signed_like:
        r = (x.signbit() & e.is_neg()).select_i(-mag, mag)
    else:
        r = x.signbit().select_i(0, mag)
    return (r & 0xFF).float() if out == "uint8" else r.float()


def i2i(xs, ps):
    src, out = _int_name(ps, "src"), _int_name(ps, "out")
    x = xs[0].bits()
    if out == "uint8":
        return (x & 0xFF).float()
    if src == "int32" and out in ("uint32", "uint16"):
        x = x.is_neg().select_i(0, x)
    if out == "uint16" and src in ("int32", "uint32"):
        x = x.shr(16).ne0().select_i(0xFFFF, x)
    if out == "int32" and src == "uint32":
        x = x.is_neg().select_i(I32_MAX, x)
    return x.float()

GENS = [
    ("pow", pow_),
    ("logaddexp", logaddexp),
    ("logaddexp2", logaddexp2),
    ("xlogy", xlogy),
    ("hypot", hypot),
    ("atan2", atan2),
    ("ldexp", ldexp),
    ("snake_beta", snake_beta),
    ("bias_gelu_fast", bias_gelu_fast),
    ("ipow", ipow),
    ("urem", urem),
    ("mul_float", mul_float),
    ("mul_int", mul_int),
    ("situ_glu", situ_glu),
    ("clamped_silu_glu", clamped_silu_glu),
    ("lgamma", lgamma),
    ("digamma", digamma),
    ("i0", i0),
    ("i1", i1),
    ("polygamma", polygamma),
    ("div_or_zero", div_or_zero),
    ("tc.f2i", f2i),
    ("tc.i2i", i2i),
]

DEFS = [
    Def("pow", 2, True),
    Def("logaddexp", 2, True),
    Def("logaddexp2", 2, True),
    Def("xlogy", 2, True),
    Def("hypot", 2, True),
    Def("atan2", 2, True),
    Def("ldexp", 2, True),
    Def("snake_beta", 3, True),
    Def("bias_gelu_fast", 2, True),
    Def("ipow", 1, False).sel(ipow_sel, IPOW_VARIANTS),
    Def("urem", 2, False),
    Def("mul_float", 2, True),
    Def("mul_int", 2, False),
    Def("situ_glu", 2, True).sel(situ_glu_sel, ("",)),
    Def("clamped_silu_glu", 2, True).sel(clamped_silu_glu_sel, ("",)),
    Def("lgamma", 1, True),
    Def("digamma", 1, True),
    Def("i0", 1, True),
    Def("i1", 1, True),
    Def("polygamma", 1, True).sel(polygamma_sel, POLYGAMMA_KEYS),
    Def("div_or_zero", 2, True),
    Def("tc.f2i", 1, True).discrete(("out=int32", "out=uint32", "out=uint16", "out=uint8", "out=int32,round_half=false",
                                     "out=int32,round_half=true", "out=uint32,round_half=false",
                                     "out=uint32,round_half=true", "out=uint16,round_half=false",
                                     "out=uint16,round_half=true", "out=uint8,round_half=false",
                                     "out=uint8,round_half=true")),
    Def("tc.i2i", 1, False).discrete(("out=int32,src=int32", "out=int32,src=uint32", "out=int32,src=uint16",
                                      "out=int32,src=uint8", "out=uint32,src=int32", "out=uint32,src=uint32",
                                      "out=uint32,src=uint16", "out=uint32,src=uint8", "out=uint16,src=int32",
                                      "out=uint16,src=uint32", "out=uint16,src=uint16", "out=uint16,src=uint8",
                                      "out=uint8,src=int32", "out=uint8,src=uint32", "out=uint8,src=uint16",
                                      "out=uint8,src=uint8")),
]

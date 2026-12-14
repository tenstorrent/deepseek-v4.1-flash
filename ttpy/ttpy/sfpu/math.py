# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The SFPU math library: fp32 functions of lane values (`V`), shared by the op programs.

Results aim at a few fp32 ULP (far below half a bf16 ULP), so bf16 outputs round correctly except
at near-ties. Polynomial coefficients are frozen in `coefs` (no fitting at run time). The operation
order (and so every rounding) is the one the ops were verified with on ttsim; `.rounded()` marks
products that are rounded before an add on purpose.
"""

from .asm import bits_f32, f32_bits
from .coefs import COEFS
from .ir import _vi, bits, k

# 1.5 * 2^23: x + MAGIC rounds x to an integer held in the low mantissa bits.
MAGIC = 12582912.0
INF = 0x7F800000
NEG_INF = 0xFF800000
QNAN = 0x7FC00000
FLT_MAX = 0x7F7FFFFF  # |x| above it is Inf or NaN

LN2 = 0.6931471805599453
INV_LN2 = 1.0 / LN2
SQRT2 = 1.4142135623730951
LOG10_2 = 0.30102999566398120
LOG10_E = 0.4342944819032518
LOG2_E = 1.0 / LN2
PI = 3.141592653589793
TAN_PI_8 = 0.41421356237309503  # math.tan(math.pi / 8)


def hi16(x):
    """x rounded to fp32, low 8 mantissa bits cleared (16 significant bits)."""
    return bits_f32(f32_bits(x) & 0xFFFFFF00)


def ln2_hi():
    """Cody-Waite split: LN2_HI has 16 significant bits so n * LN2_HI is exact."""
    return hi16(LN2)


def ln2_lo():
    return LN2 - ln2_hi()


def f32r(x):
    """x rounded to fp32."""
    return bits_f32(f32_bits(x))


def inf():
    return bits(INF)


def neg_inf():
    return bits(NEG_INF)


def nan():
    return bits(QNAN)


def flt_max():
    return bits(FLT_MAX)


def fix_nan(x, d):
    """x where x is NaN, else d (NaN propagation)."""
    return x.is_nan().select(x, d)


# ---- polynomials -----------------------------------------------------------------------------------

def horner(x, cs):
    """c0 + c1 x + ... + cn x^n (coefficients low to high), Horner's rule with one SFPMAD per step."""
    d = k(cs[-1])
    for c in reversed(cs[:-1]):
        d = d * x + c
    return d


def coefs(name, lo, hi, degree):
    """Frozen polynomial coefficients (low to high) of `name` on [lo, hi]."""
    for n, l, h, deg, cs in COEFS:
        if n == name and l == lo and h == hi and deg == degree and _same(l, lo) and _same(h, hi):
            return cs
    raise KeyError(f"no frozen coefficients for {name} on [{lo}, {hi}] degree {degree}")


def _same(a, b):
    import struct
    return struct.pack("<d", a) == struct.pack("<d", b)


# ---- reciprocal / division -------------------------------------------------------------------------

def _newton_recip(x, d):
    for _ in range(3):
        e = 1.0 - x * d
        d = d + d * e
    return d


def recip_plain(x):
    """1/x for x whose reciprocal's Newton terms stay normal (|x| in ~[2^-60, 2^60])."""
    return _newton_recip(x, x.recip_approx())


def recip(x, specials):
    """1/x, ~correctly rounded fp32 (`specials`: 1/+-0 = +-Inf; |x| >= 2^126, Inf and NaN give +0)."""
    m = x.with_exponent(127)
    rm = _newton_recip(m, m.recip_approx())
    d = (rm.bits() - (x.exponent() << 23)).float()
    if not specials:
        return d
    a = x.abs()
    d = a.gt(bits(0x7E7FFFFF)).select(0.0, d)
    return a.eq0().select(inf().copysign(x), d)


def div(a, b, plain):
    """a / b via an accurate reciprocal and one residual correction (`plain`: `recip_plain`)."""
    r = recip_plain(b) if plain else recip(b, False)
    q0 = a * r
    q = q0 + (a - b * q0) * r
    return q0.abs().gt(flt_max()).select(q0, q)


# ---- exp family -------------------------------------------------------------------------------------

EXP_HI = 88.72283935546875  # largest float with finite exp
EXP_LO = -87.33654022216797  # exp(x) < 2^-126 below this


def exp_reduce(x):
    """x = n ln2 + r, |r| <= ln2/2: (n << 23 as raw bits, r in fp32)."""
    nf = x * INV_LN2 + MAGIC
    n23 = nf.bits() << 23
    nf = nf - MAGIC
    r = x - nf * ln2_hi()
    return n23, r - nf * ln2_lo()


def expm1_poly(r):
    """e^r - 1 for |r| <= ~0.35."""
    return r + r * r * horner(r, coefs("expm1_tail", -0.35, 0.35, 5))


def exp(x, specials):
    """e^x (fp32, ~1-2 ULP). With specials: overflow -> +Inf, results below 2^-126 -> +0, NaN -> NaN."""
    n23, r = exp_reduce(x)
    d = ((expm1_poly(r) + 1.0).bits() + n23).float()
    return exp_specials(x, d, 0.0, EXP_HI, EXP_LO) if specials else d


def exp_specials(x, d, low_value, hi, lo):
    d = x.gt(hi).select(inf(), d)
    d = x.lt(lo).select(low_value, d)
    return fix_nan(x, d)


def exp2(x):
    """2^x = 2^n (1 + f P(f)), n = rint(x), f = x - n (exact)."""
    kk = x + MAGIC
    f = x - (kk - MAGIC)
    p = horner(f, coefs("exp2m1", -0.5, 0.5, 6)) * f + 1.0
    d = (p.bits() + (kk.bits() << 23)).float()
    return exp_specials(x, d, 0.0, 127.99999237060547, -126.0)


def expm1(x):
    """e^x - 1, accurate near 0."""
    n23, r = exp_reduce(x)
    q = expm1_poly(r)
    s = (n23 + 0x3F000000).float()
    h = q * s + (s - 0.5)
    d = n23.ne0().select(h + h, q)
    return exp_specials(x, d, -1.0, EXP_HI, EXP_LO)


# ---- logarithms ---------------------------------------------------------------------------------------

def log_parts(x):
    """For finite x > 0: x = 2^E (1 + f) with 1 + f in [sqrt(2)/2, sqrt(2)): (float(E), log1p(f))."""
    e = x.exponent()
    m = x.with_exponent(127)
    big = m.gt(SQRT2)
    m = big.select(m.with_exponent(126), m)
    e = big.select_i(e + 1, e)
    return e.to_float(), log1p_kernel(m - 1.0)


def log1p_kernel(f):
    """log1p(f) for f in [sqrt(2)/2 - 1, sqrt(2) - 1]: f - s (f - T(s^2)), s = f / (2 + f)."""
    s = f * recip_plain(f + 2.0)
    z = s * s
    t = (horner(z, coefs("log1p_tail", 0.0, 0.0295, 3)) * z).rounded()
    return f - s * (f - t)


def log_specials(x, d):
    """log(-x) = NaN, log(+-0) = -Inf, log(+Inf) = +Inf, NaN -> NaN."""
    d = x.signbit().select(nan(), d)
    d = x.is_zero().select(neg_inf(), d)
    d = x.gt(flt_max()).select(x, d)
    return fix_nan(x, d)


BASE_E, BASE_2, BASE_10 = "e", "2", "10"


def log(x, base, specials):
    """log(x) in `base` (BASE_E, BASE_2, BASE_10)."""
    e, l = log_parts(x)
    if base == BASE_E:
        d = l + e * ln2_lo() + e * ln2_hi()
    elif base == BASE_2:
        d = e + l * LOG2_E
    else:
        hi = hi16(LOG10_2)
        d = (l * LOG10_E).rounded() + e * (LOG10_2 - hi) + e * hi
    return log_specials(x, d) if specials else d


def ln(x):
    return log(x, BASE_E, False)


def log1p(x):
    """log(1 + x) = log(u) x / (u - 1) with u = 1 + x (Goldberg); x where u == 1; the kernel's
    series for |x| < 0.29."""
    d = ln(x + 1.0)
    q = (x + 1.0) - 1.0
    d = (q.ne0() & x.le(16777216.0)).select(d * div(x, q, False), d)
    d = q.eq0().select(x, d)
    d = x.abs().lt(0.29).select(log1p_kernel(x), d)
    d = log_specials(x + 1.0, d)
    return x.gt(flt_max()).select(x, d)


# ---- roots ----------------------------------------------------------------------------------------------

def rsqrt_newton(x):
    """~1/sqrt(x) for finite x > 0 (fp32 accurate): the magic seed, three Newton steps."""
    y = (_vi(0x5F3759DF) - x.bits().shr(1)).float()
    for _ in range(3):
        e = 1.0 - x * y * y
        y = y + y * 0.5 * e
    return y


def sqrt_core(x):
    y = rsqrt_newton(x)
    s = x * y
    return s + y * 0.5 * (x - s * s)


def sqrt(x):
    """sqrt(+-0) = +-0, sqrt(+Inf) = +Inf, x < 0 -> NaN."""
    return root_specials(x, sqrt_core(x), False)


def rsqrt(x):
    """1/sqrt(x): +-0 -> +-Inf, +Inf -> 0, x < 0 -> NaN."""
    y = rsqrt_newton(x)
    e = 1.0 - x * y * y
    return root_specials(x, y + y * 0.5 * e, True)


def root_specials(x, d, zero_is_inf):
    d = x.signbit().select(nan(), d)
    d = x.is_zero().select(inf().copysign(x) if zero_is_inf else x, d)
    d = x.gt(flt_max()).select(k(0.0) if zero_is_inf else x, d)
    return fix_nan(x, d)


def cbrt(x):
    """cbrt(x) = sign(x) exp(log|x| / 3), refined by one Newton step on |x|."""
    a = x.abs()
    d = exp(ln(a) * (1.0 / 3.0), False)
    r = recip_plain(d)
    t = (a * (r * r)).rounded() - d
    d = (d + t * (1.0 / 3.0)).copysign(x)
    d = a.eq0().select(x, d)
    return a.gt(flt_max()).select(x, d)


# ---- sigmoid / tanh ---------------------------------------------------------------------------------

def sigmoid(x):
    return fix_nan(x, recip(exp(-x, True) + 1.0, True))


def tanh_tail(x):
    """tanh(x) - x = x^3 Q(x^2) for |x| < 0.6 (rounded on its own)."""
    z = x * x
    return (horner(z, coefs("tanh_tail", 0.0, 0.36, 6)) * z * x).rounded()


def tanh(x):
    a2 = x.abs() + x.abs()
    a2 = a2.gt(20.0).select(20.0, a2)
    z = recip(exp(a2, False) + 1.0, True)
    d = (1.0 + z * -2.0).copysign(x)
    a = x.abs()
    d = a.lt(0.6).select(tanh_tail(x) + x, d)
    d = a.eq0().select(x, d)
    return fix_nan(x, d)


# ---- error function -------------------------------------------------------------------------------

ERFC_MAX = 9.194549449134672


def erfc_pos(a):
    """erfc(a) for a >= 0.8: exp(-a^2) R(1 / (1 + a/2)), with a^2 = hi + lo."""
    t = recip_plain(a * 0.5 + 1.0)
    r = horner(t, coefs("erfc_scaled", 1.0 / 6.5, 1.0 / 1.4, 10))
    hi = a * a
    ah = (a.bits() & 0xFFFFF000).float()
    al = a - ah
    lo = ah * ah - hi
    lo = lo + (ah + ah) * al
    lo = lo + al * al
    r = r - r * lo
    d = exp(-hi, False) * r
    return a.gt(ERFC_MAX).select(0.0, d)


def erf_small(x, a):
    return (horner(a * a, coefs("erf_odd", 0.0, 0.64, 7)) * x).rounded()


def erf(x):
    a = x.abs()
    d = a.lt(0.8).select(erf_small(x, a), (1.0 - erfc_pos(a)).copysign(x))
    return fix_nan(x, d)


def erfc(x):
    a = x.abs()
    big = erfc_pos(a)
    big = x.signbit().select(2.0 - big, big)
    return fix_nan(x, a.lt(0.8).select(1.0 - erf_small(x, a), big))


# ---- trigonometric --------------------------------------------------------------------------------

TWO_OVER_PI = 2.0 / PI
PIO2 = PI / 2.0
TRIG_MAX = 32768.0


def _pio2_parts():
    p1 = hi16(PIO2)
    p2 = hi16(PIO2 - p1)
    return p1, p2, PIO2 - p1 - p2


def trig_reduce(x):
    """x = n pi/2 + r, |r| <= pi/4: (rint(x 2/pi) + MAGIC, whose low bits are n; r in fp32)."""
    p1, p2, p3 = _pio2_parts()
    kk = x * TWO_OVER_PI + MAGIC
    nf = kk - MAGIC
    return kk, x - nf * p1 - nf * p2 - nf * p3


def sin_poly(r, z):
    return r + horner(z, coefs("sin_tail", 0.0, 0.6169, 3)) * z * r


def cos_poly(z):
    t = (horner(z, coefs("cos_tail", 0.0, 0.6169, 3)) * z).rounded() + -0.5
    return 1.0 + t * z


def sincos(x, cosine):
    kk, r = trig_reduce(x)
    n = kk.bits() + 1 if cosine else kk.bits()
    z = r * r
    d = (n & 1).ne0().select(cos_poly(z), sin_poly(r, z))
    d = (n & 2).ne0().select(-d, d)
    return trig_specials(x, d, not cosine)


def trig_specials(x, d, odd):
    d = x.is_inf_or_nan().select(nan(), d)
    return x.is_zero().select(x, d) if odd else d


def tan(x):
    kk, r = trig_reduce(x)
    z = r * r
    s, c = sin_poly(r, z), cos_poly(z)
    odd = (kk.bits() & 1).ne0()
    num = odd.select(-c, s)
    den = odd.select(s, c)
    return trig_specials(x, div(num, den, False), True)


def atan_core(t):
    """atan(t) for t >= 0 (t may be Inf)."""
    big = t.gt(1.0)
    r = atan01(big.select(recip(t, True), t))
    return big.select(PI / 2.0 - r, r)


def atan01(t):
    """atan(t) for t in [0, 1]."""
    hi = t.gt(TAN_PI_8)
    t = hi.select(recip_plain(t + 1.0) * (t - 1.0), t)
    z = t * t
    return hi.select(PI / 4.0, 0.0) + (t + horner(z, coefs("atan_tail", 0.0, 0.1716, 6)) * z * t)


def atan(x):
    return fix_nan(x, atan_core(x.abs()).copysign(x))


def asin(x):
    a = x.abs()
    t = a * rsqrt_newton((1.0 - a) * (a + 1.0))
    d = atan_core(t).copysign(x)
    z = x * x
    d = a.lt(0.5).select(x + horner(z, coefs("asin_tail", 0.0, 0.25, 6)) * z * x, d)
    d = a.eq0().select(x, d)
    d = (a - 1.0).eq0().select(k(PI / 2.0).copysign(x), d)
    return a.gt(1.0).select(nan(), d)


def acos(x):
    r = atan_core(sqrt_core(div(1.0 - x, x + 1.0, False)))
    d = r + r
    d = x.abs().eq0().select(PI / 2.0, d)
    d = (x + 1.0).eq0().select(PI, d)
    return x.abs().gt(1.0).select(nan(), d)


# ---- hyperbolic -----------------------------------------------------------------------------------

SINH_HI = 89.41598629223294


def exp_half(a):
    """e^a / 2 for 0 <= a < ~89.4."""
    t = a.gt(88.0).select(a - LN2, a)
    d = exp(t, False)
    return a.le(88.0).select(d * 0.5, d)


def sinh_cosh(x, cosh):
    a = x.abs()
    a = a.gt(SINH_HI).select(SINH_HI, a)
    e = exp_half(a)
    d = recip(e, True) * (0.25 if cosh else -0.25) + e
    if not cosh:
        z = a * a
        d = a.lt(1.0).select(a + horner(z, coefs("sinh_tail", 0.0, 1.0, 4)) * z * a, d)
    d = x.abs().gt(SINH_HI).select(inf(), d)
    if not cosh:
        d = d.copysign(x)
    return fix_nan(x, d)


# ---- integers -------------------------------------------------------------------------------------

def int_lt(a, b, unsigned):
    """Sign bit of the result = (a < b) for two's complement (or unsigned) 32-bit integers."""
    if unsigned:
        return int_lt(a ^ 0x80000000, b ^ 0x80000000, False)
    d = a - b
    return d ^ ((a ^ b) & (a ^ d))


def imul(a, b):
    """a * b mod 2^32 from 16-bit halves."""
    al = a & 0xFFFF
    bl = b & 0xFFFF
    hi = a.shr(16).mul24(bl, False) + al.mul24(b.shr(16), False)
    d = (hi << 16) + al.mul24(bl, False)
    return d + (al.mul24(bl, True) << 23)


def isquare(a):
    """a * a mod 2^32."""
    al = a & 0xFFFF
    d = (a.shr(16).mul24(al, False) << 17) + al.mul24(al, False)
    return d + (al.mul24(al, True) << 23)


def sinh(x):
    return sinh_cosh(x, False)


def cosh(x):
    return sinh_cosh(x, True)


def asinh(x):
    a = x.abs()
    d = a.gt(65536.0).select(ln(a) + LN2, ln(sqrt_core(a.mul_add(a, 1.0)) + a))
    z = a * a
    d = a.lt(0.75).select(a + horner(z, coefs("asinh_tail", 0.0, 0.5625, 8)) * z * a, d)
    d = d.copysign(x)
    d = a.gt(flt_max()).select(x, d)
    d = a.eq0().select(x, d)
    return fix_nan(x, d)


def acosh(x):
    d = x.gt(65536.0).select(ln(x) + LN2, ln(sqrt_core(x * x - 1.0) + x))
    t = x - 1.0
    q = sqrt_core(t + t) * horner(t, coefs("acosh_q", 0.0, 1.0, 7))
    d = x.lt(2.0).select(t.eq0().select(0.0, q), d)
    d = x.lt(1.0).select(nan(), d)
    d = x.gt(flt_max()).select(x, d)
    return fix_nan(x, d)


def atanh(x):
    a = x.abs()
    t = 1.0 - a
    d = ln((a + 1.0) * recip(t, False)) * 0.5
    z = a * a
    d = a.lt(0.5).select(a + horner(z, coefs("atanh_tail", 0.0, 0.25, 6)) * z * a, d)
    d = d.copysign(x)
    d = (a - 1.0).eq0().select(inf().copysign(x), d)
    d = a.gt(1.0).select(nan(), d)
    d = a.eq0().select(x, d)
    return fix_nan(x, d)

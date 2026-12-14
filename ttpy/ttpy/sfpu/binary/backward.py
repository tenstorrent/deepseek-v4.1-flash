# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Backward-op programs for the binary kernel. Unary gradients take (grad, x);
the binary ones (grad, a, b)."""

from .. import math as m
from ..ir import bits, param
from ..math import BASE_E, fix_nan, flt_max, inf, nan
from . import Def, reload, spill, unspill
from ..unary.ops import erfinv_core


def abs_bw(xs, _):
    g, x = xs[0], xs[1]
    return g * x.abs().ne0().select(x.signbit().select(-1.0, 1.0), 0.0)


def erfinv_bw(xs, _):
    g, x = xs[0], xs[1]
    r = erfinv_core(x)
    e = m.exp(r * r, True) * 0.8862269254527579
    a = x.abs()
    e = (a - 1.0).eq0().select(inf(), e)
    e = a.gt(1.0).select(nan(), e)
    return g * e


def exp_bw(xs, _):
    return xs[0] * m.exp(xs[1], True)


def neg_bw(xs, _):
    return -xs[0]


def sqrt_bw(xs, _):
    s = m.sqrt(xs[1])
    return m.div(xs[0], s + s, False)


def rsqrt_bw(xs, _):
    r = m.rsqrt(xs[1])
    return xs[0] * (r * r * r * -0.5)


def reciprocal_bw(xs, _):
    r = m.recip(xs[1], True)
    return xs[0] * -(r * r)


def erf_bw(xs, _):
    x = xs[1]
    return xs[0] * (m.exp(-(x * x), True) * 1.1283791670955126)


def sigmoid_bw(xs, _):
    s = m.recip(m.exp(-xs[1], True) + 1.0, True)
    return xs[0] * (1.0 - s) * s


def tanh_bw(xs, _):
    g, x = xs[0], xs[1]
    t = x.neg_abs()
    t = t + t
    e = m.exp(t, True)
    den = (e + 1.0) * (e + 1.0)
    e4 = e * 4.0
    h = m.exp(t * 0.5, False)
    h = h + h
    e4 = (t.lt(-86.0) & t.gt(-174.0)).select(h * h, e4)
    q = m.div(g * e4, den, False)
    q = e4.eq0().select(0.0, q)
    return e4.gt(flt_max()).select(0.0, q)


def silu_bw(xs, _):
    g, x = xs[0], xs[1]
    e = m.exp(x.neg_abs(), True)
    r = m.recip_plain(e + 1.0)
    er = e * r
    neg = x.signbit()
    s, one_minus_s = neg.select(er, r), neg.select(r, er)
    return g * (s * (x * one_minus_s + 1.0))


def gelu_bw(xs, _):
    g, x = xs[0], xs[1]
    spill(g, 0)
    u = x * -0.7071067811865475
    p = m.erfc(u) * 0.5
    p = p + m.exp(-(u * u), True) * u * -0.5641895835477563
    p = u.lt(bits(0xFF7FFFFF)).select(1.0, p)
    p = u.gt(flt_max()).select(0.0, p)
    return fix_nan(u, p) * unspill(0)

GELU_BETA = 0.7978845608028654
GELU_KAPPA = 0.044715


def gelu_tanh_bw(xs, _):
    g, x = xs[0], xs[1]
    spill(g, 0)
    x2 = x * x
    z = (x2 * GELU_KAPPA * x + x) * GELU_BETA
    dz = (x2 * 0.134145).rounded() + 1.0
    c = z.neg_abs() * 2.0
    low = c.lt(-80.0)
    e = low.select(0.0, m.exp(low.select(-80.0, c), False))
    r = m.recip_plain(e + 1.0)
    half = z.signbit().select(e * r, r)
    s = e * r * r * 1.5957691216057308
    d = dz * s * x + half
    d = x.gt(flt_max()).select(1.0, d)
    d = x.lt(bits(0xFF7FFFFF)).select(0.0, d)
    return fix_nan(x, d) * unspill(0)


def div_a(xs, _):
    return m.div(xs[0], xs[1], False)


def div_b(xs, _):
    return -(m.div(xs[0], xs[2], False) * m.div(xs[1], xs[2], False))


def addcmul_b(xs, _):
    return xs[0] * param(0) * xs[2]


def addcmul_c(xs, _):
    return xs[0] * param(0) * xs[1]


def addcdiv_b(xs, _):
    return m.div(xs[0] * param(0), xs[2], False)


def addcdiv_c(xs, _):
    return m.div(xs[0] * param(0), xs[2], False) * m.div(xs[1], xs[2], False)


def xlogy_a(xs, _):
    g, b = xs[0], xs[2]
    d = g * m.log(b, BASE_E, True)
    d = g.abs().eq0().select(0.0, d)
    d = fix_nan(b, d)
    return (reload(1).abs().eq0() & b.le(0.0)).select(0.0, d)


def prod_bw(xs, _):
    x, p, n = xs[0], xs[1], xs[2]
    q = n.ne0().select(0.0, m.div(p, x, False))
    return x.abs().eq0().select((n - 1.0).ne0().select(0.0, p), q)


def scaled_mul(xs, _):
    return xs[0] * param(0) * xs[1]

GENS = [
    ("bw.abs", abs_bw),
    ("bw.erfinv", erfinv_bw),
    ("bw.exp", exp_bw),
    ("bw.neg", neg_bw),
    ("bw.sqrt", sqrt_bw),
    ("bw.rsqrt", rsqrt_bw),
    ("bw.reciprocal", reciprocal_bw),
    ("bw.erf", erf_bw),
    ("bw.sigmoid", sigmoid_bw),
    ("bw.tanh", tanh_bw),
    ("bw.silu", silu_bw),
    ("bw.gelu", gelu_bw),
    ("bw.gelu_tanh", gelu_tanh_bw),
    ("bw.div_a", div_a),
    ("bw.div_b", div_b),
    ("bw.addcmul_b", addcmul_b),
    ("bw.addcmul_c", addcmul_c),
    ("bw.addcdiv_b", addcdiv_b),
    ("bw.addcdiv_c", addcdiv_c),
    ("bw.xlogy_a", xlogy_a),
    ("bw.prod", prod_bw),
    ("bw.scaled_mul", scaled_mul),
]


def value_sel(ps, s):
    s.f(ps.f("value"))
    return ""


def neg_value_sel(ps, s):
    s.f(-ps.f("value"))
    return ""

DEFS = [
    Def("bw.abs", 2, True),
    Def("bw.erfinv", 2, True),
    Def("bw.exp", 2, True),
    Def("bw.neg", 2, True),
    Def("bw.sqrt", 2, True),
    Def("bw.rsqrt", 2, True),
    Def("bw.reciprocal", 2, True),
    Def("bw.erf", 2, True),
    Def("bw.sigmoid", 2, True),
    Def("bw.tanh", 2, True),
    Def("bw.silu", 2, True),
    Def("bw.gelu", 2, True),
    Def("bw.gelu_tanh", 2, True),
    Def("bw.div_a", 2, True),
    Def("bw.div_b", 3, True),
    Def("bw.addcmul_b", 3, True).sel(value_sel, ("",)),
    Def("bw.addcmul_c", 3, True).sel(value_sel, ("",)),
    Def("bw.addcdiv_b", 3, True).sel(value_sel, ("",)),
    Def("bw.addcdiv_c", 3, True).sel(neg_value_sel, ("",)),
    Def("bw.xlogy_a", 3, True),
    Def("bw.prod", 3, True),
    Def("bw.scaled_mul", 2, True).sel(value_sel, ("",)),
]

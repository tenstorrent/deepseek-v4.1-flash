# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""f64 functions of op parameters (values computed from a parameter at selection time)."""

import math

log2 = math.log2
ln = math.log
exp = math.exp
sqrt = math.sqrt


def powi(x, n):
    """x ** n by repeated squaring (compiler-rt's `__powidf2`, what Rust's `f64::powi` calls)."""
    recip = n < 0
    r = 1.0
    while True:
        if n & 1:
            r *= x
        n = int(n / 2)  # C division: toward zero
        if n == 0:
            break
        x *= x
    return 1.0 / r if recip else r


def pow10(n):
    """10.0 ** n for small integer n (exact for |n| <= 22)."""
    assert -22 <= n <= 22, "pow10: exact range only"
    v = 1.0
    for _ in range(abs(n)):
        v *= 10.0
    return 1.0 / v if n < 0 else v


def trunc(x):
    """x rounded toward zero."""
    if not abs(x) < 4503599627370496.0:
        return x
    t = float(int(x))
    if t == 0.0 and math.copysign(1.0, x) < 0:
        return -0.0
    return t


def is_integer(x):
    return math.isfinite(x) and trunc(x) == x


def is_odd_integer(x):
    return is_integer(x) and abs(x) < 9007199254740992.0 and int(x) & 1 == 1


def fdiv(a, b):
    """a / b with IEEE semantics (x / 0 is +-Inf or NaN, not an exception)."""
    try:
        return a / b
    except ZeroDivisionError:
        if a != a or a == 0.0:
            return math.nan
        return math.copysign(math.inf, a) * math.copysign(1.0, b)

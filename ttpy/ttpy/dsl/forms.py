# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Affine index forms modulo a ring's slot count: which slot of a read-ahead ring an index names
Shared by the inference (infer_rr.py)
and the checks (check_rr.py), which each track their own state with it.

A form is `(terms, c)`: `sum(k * atom) + c` with the coefficients and `c` taken modulo n (the slot of
index `i` is `i % n`; n is a compile-time constant). Atoms are loop variables, other variables,
module constants and launch arguments, or an opaque subexpression of those (`i * j`, `a.w // 2`); an
atom's bindings are kept so that a form can be invalidated when one of them changes. `None` is the
unknown form (any slot).

Two forms name the same slot when their difference is the constant 0 (mod n), different slots when
it is another constant; anything else is unknown. At a loop's back-edge the loop variable advances
by one, so a form of the previous iteration is the same expression with `c - k` (`k` the variable's
coefficient): `xs[i + 1]` read in iteration i is `xs[i]` in iteration i + 1, exactly.
"""


class Form:
    __slots__ = ("terms", "c", "binds")

    def __init__(self, terms, c, binds):
        self.terms = terms  # tuple of (atom key, coefficient mod n), sorted, no zero coefficients
        self.c = c
        self.binds = binds  # frozenset of the bindings the atoms read

    def key(self):
        return (self.terms, self.c)

    def __eq__(self, o):
        return isinstance(o, Form) and self.key() == o.key()

    def __hash__(self):
        return hash(self.key())

    def __repr__(self):
        return " + ".join([f"{k}*{a}" for a, k in self.terms] + [str(self.c)])


def _mk(terms, c, binds, n):
    acc = {}
    for a, k in terms:
        acc[a] = (acc.get(a, 0) + k) % n
    t = tuple(sorted((a, k) for a, k in acc.items() if k))
    return Form(t, c % n, frozenset(binds))


def _const(x):
    if x.kind == "lit" and isinstance(x.value, int) and not isinstance(x.value, bool):
        return x.value
    if x.kind == "const" and isinstance(getattr(x, "value", None), int):
        return x.value
    return None


def _atom(x):
    """(key, bindings) of an opaque subexpression, None when it is not a stable value."""
    if x.kind == "var":
        return f"{x.b.name}#{x.b.id}", {x.b}
    if x.kind == "const":
        return f"const:{x.name}", set()
    if x.kind == "arg" and x.akind == "u32" and not x.count:
        return f"arg:{x.field}", set()
    if x.kind in ("bin", "builtin"):
        parts = [x.a, x.b] if x.kind == "bin" else x.args
        keys, bs = [], set()
        for p in parts:
            c = _const(p)
            if c is not None:
                keys.append(str(c))
                continue
            r = _atom(p)
            if r is None:
                return None
            keys.append(r[0])
            bs |= r[1]
        op = x.op if x.kind == "bin" else x.name
        return f"({op} {' '.join(keys)})", bs
    return None


def form_of(x, n):
    """The form of index expression x modulo n (None: unknown)."""
    if x is None:
        return None
    c = _const(x)
    if c is not None:
        return _mk((), c, (), n)
    if x.kind == "bin" and x.op in ("+", "-"):
        a, b = form_of(x.a, n), form_of(x.b, n)
        if a is not None and b is not None:
            s = 1 if x.op == "+" else -1
            return _mk(a.terms + tuple((t, s * k) for t, k in b.terms), a.c + s * b.c, a.binds | b.binds, n)
    if x.kind == "bin" and x.op == "*":
        for p, q in ((x.a, x.b), (x.b, x.a)):
            k = _const(p)
            if k is not None:
                f = form_of(q, n)
                if f is not None:
                    return _mk(tuple((t, k * kk) for t, kk in f.terms), k * f.c, f.binds, n)
    if x.kind == "bin" and x.op == "%":
        m = _const(x.b)
        if m and m % n == 0:  # (a % m) % n == a % n when n divides m
            return form_of(x.a, n)
    r = _atom(x)
    if r is None:
        return None
    return _mk(((r[0], 1),), 0, r[1], n)


def same_slot(f, g):
    """True: the same slot; False: different slots; None: unknown."""
    if f is None or g is None:
        return None
    if f.terms != g.terms:
        return None
    return f.c == g.c


def shift(f, b, n):
    """The form, issued in the previous iteration of a loop over b, seen from the next one."""
    if f is None:
        return None
    key = f"{b.name}#{b.id}"
    k = dict(f.terms).get(key)
    if k is None:
        return f
    return Form(f.terms, (f.c - k) % n, f.binds)


def mentions(f, bs):
    return f is not None and any(b in bs for b in f.binds)


def rebase(f, b, lo, n):
    """A form from before a loop over b (from lo), as seen from its first iteration: `f + b - lo` (equal
    to f there, b being lo, and shifting keeps it exact in the later ones), so that it compares with the
    loop's indexes in b: a read of xs[lo] before the loop is xs[b] of its first iteration."""
    if f is None or lo is None:
        return f
    return _mk(f.terms + ((f"{b.name}#{b.id}", 1),) + tuple((a, -k) for a, k in lo.terms), f.c - lo.c,
               f.binds | lo.binds | {b}, n)


def show(x):
    """An index expression as DSL text (for messages)."""
    if x.kind == "var":
        return x.b.name
    if x.kind == "lit":
        return str(x.value)
    if x.kind == "const":
        return x.name
    if x.kind == "arg":
        return f"a.{x.field}"
    if x.kind == "bin":
        return f"{show(x.a)} {x.op} {show(x.b)}"
    return "..."


def exit_bound(loop, n, assigned):
    """The form of a `for` loop's variable after the loop (its upper bound: the loop ran to the end),
    when that is exact: no `break`, the bound not changed in the body, and hi >= lo (lo = 0, or hi =
    lo + count), so that a loop of no iteration leaves the variable's head value at lo = hi. None:
    unknown."""
    b, lo, hi = getattr(loop, "b", None), getattr(loop, "lo", None), getattr(loop, "hi", None)
    if b is None or hi is None:
        return None
    stack = list(loop.body)
    while stack:
        y = stack.pop()
        if not hasattr(y, "kind"):
            continue
        if y.kind == "break":
            return None
        for v in y.__dict__.values():
            if hasattr(v, "kind"):
                stack.append(v)
            elif isinstance(v, list):
                stack.extend(x for x in v if hasattr(x, "kind"))
    lo_f = form_of(lo, n)
    ordered = _const(lo) == 0 or (hi.kind == "bin" and hi.op == "+" and lo_f is not None and
                                  form_of(hi.a, n) == lo_f and _atom(hi.a) == _atom(lo))
    f = form_of(hi, n)
    if not ordered or f is None or mentions(f, assigned) or b in f.binds:
        return None
    return f


def at_exit(f, b, hi, n):
    """A loop-head form after the loop, the loop variable b replaced by its final value hi (a form)."""
    if f is None or hi is None:
        return f
    key = f"{b.name}#{b.id}"
    k = dict(f.terms).get(key)
    if k is None:
        return f
    rest = tuple((a, kk) for a, kk in f.terms if a != key)
    return _mk(rest + tuple((a, k * kk) for a, kk in hi.terms), f.c + k * hi.c, (f.binds - {b}) | hi.binds, n)


def varies(body, b, ring, n):
    """Whether an index of ring (a binding) in a loop body depends on the loop variable b (mod n): only
    then are the uses from before the loop rebased on it (a constant form is exact as it is, and stays
    comparable with indexes that do not depend on b)."""
    key = f"{b.name}#{b.id}"
    stack = list(body)
    while stack:
        y = stack.pop()
        if not hasattr(y, "kind"):
            continue
        if y.kind == "rslot" and y.ring.kind == "var" and y.ring.b is ring:
            f = form_of(y.idx, n)
            if f is None or key in dict(f.terms):
                return True
        for v in y.__dict__.values():
            if hasattr(v, "kind"):
                stack.append(v)
            elif isinstance(v, (list, tuple)):
                stack.extend(x for x in v if hasattr(x, "kind"))
    return False

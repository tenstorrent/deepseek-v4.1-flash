# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Value def-before-use tracking: the part of the hazard model both checkers share (tcheck.py for
library modules at the instruction level, check_values.py for kernels at the operation level).

A *place* (a Dst block or Dst as a whole, the bytes of a scratch L1 slot, ...) holds definitions:
"the value written at line L by `what`", each over a byte / row range (`lo`, `hi`; None = unknown
bound, i.e. as wide as possible) and with whether anything read it yet. Two rules:

- **use before definition:** a read of a tracked place that no definition overlaps (on any path)
  reads garbage: a use moved before the operation that produces it.
- **dead definition:** a definition overwritten (a later write covering its whole range) or still
  unread when the place's life ends (the end of the function for scratch) was never used: an
  operation moved after its use, a result dropped. This generalizes the dead-configuration rule.

Places that are not scratch (inputs, outputs, state the caller sees) are not tracked. Paths merge
generously so that only must-errors are reported: a definition counts as defined if it reaches on
some path, and as used if some path used it (`join`). Only places a caller `track`s are checked.
"""


import itertools


def overlap(alo, ahi, blo, bhi):
    """[alo, ahi) and [blo, bhi) may overlap (None bounds: unknown, as wide as possible)."""
    if alo is None or blo is None:
        return True
    return (ahi is None or blo < ahi) and (bhi is None or alo < bhi)


def covers(lo, hi, dlo, dhi):
    """[lo, hi) certainly covers [dlo, dhi) (all bounds known)."""
    return None not in (lo, hi, dlo, dhi) and lo <= dlo and dhi <= hi


_instances = itertools.count()


def instance(*key):
    """A group for the definitions one execution of an operation writes (Values.define)."""
    return key + (next(_instances),)


class Values:
    """Definitions per tracked place: place -> {(line, what, lo, hi): group}. A *group* is the
    operation that wrote the definition: an operation writing several places (an SFPU stream storing
    two Dst blocks) is used when any of them is read; the others are its by-products, not dead."""

    def __init__(self):
        self.p = {}
        self.used = set()  # groups some read used
        self.lost = []  # (place, definition, group): overwritten before any read of it (dead unless its group is used)

    def copy(self):
        v = Values()
        v.p = {k: dict(d) for k, d in self.p.items()}
        v.used = set(self.used)
        v.lost = list(self.lost)
        return v

    def track(self, place):
        self.p.setdefault(place, {})

    def tracked(self, place):
        return place in self.p

    def define(self, place, lo, hi, line, what, must=None, group=None):
        """A write of (possibly) [lo, hi) of `place`, certainly of `must` ((lo, hi) or None: nothing
        certain, e.g. a write of part of a region), by the operation `group` (default: this write
        alone). Returns the unread definitions it certainly overwrites entirely whose operation nothing
        used (dead); those of a multi-place operation none of whose places was read yet are kept in
        `lost`, decided by `dead_at_end`."""
        d = self.p.get(place)
        if d is None:
            return []
        dead = []
        k = (line, what, lo, hi)
        g = ("one", next(_instances)) if group is None else group
        if must is not None:
            for old in [o for o in d if covers(must[0], must[1], o[2], o[3])]:
                og = d.pop(old)
                if og in self.used:
                    continue
                if og[0] == "one":
                    dead.append(old)
                else:
                    self.lost.append((place, old, og))
        d[k] = g
        return dead

    def use(self, place, lo=None, hi=None):
        """A read of [lo, hi): marks the definitions it may read used; False when none may (a read of a
        tracked place nothing defined)."""
        d = self.p.get(place)
        if d is None:
            return True
        hit = False
        for k, g in d.items():
            if overlap(lo, hi, k[2], k[3]):
                self.used.add(g)
                hit = True
        return hit

    def defined(self, place):
        return bool(self.p.get(place))

    def unread(self, place):
        """The place's definitions whose operation nothing used."""
        return [k for k, g in self.p.get(place, {}).items() if g not in self.used]

    def dead_at_end(self):
        """(place, definition) of every write whose operation nothing used: still held, or lost."""
        out = [(pl, k) for pl, d in self.p.items() for k, g in d.items() if g not in self.used]
        return out + [(pl, k) for pl, k, g in self.lost if g not in self.used]

    def join(self, o):
        for place, od in o.p.items():
            d = self.p.get(place)
            if d is None:
                self.p[place] = dict(od)
            else:
                for k, g in od.items():
                    d.setdefault(k, g)
        self.used |= o.used
        self.lost += [x for x in o.lost if x not in self.lost]


# ---- path conditions: "defined on the paths where ..." ----
# A *condition set* is a set of clauses (frozensets of literals (condition key, polarity)) under any
# of which a fact holds: ALWAYS = {{}} (on every path), NEVER = {}. Merging two branches of `if c`
# adds c / not c to their clauses, so correlated branches later match up (a kernel may write its output
# slot inside a loop under `not restage` and after it under `restage`: written on every path).
# Conditions are kept only for stable values (launch arguments, constants, bindings never
# reassigned); other branches merge as "on both".

ALWAYS = frozenset({frozenset()})
NEVER = frozenset()


def simplify(cs):
    """Drop contradictory clauses, resolve pairs differing in one literal's polarity, absorb supersets."""
    cs = {c for c in cs if not any((k, not p) in c for k, p in c)}
    changed = True
    while changed:
        changed = False
        for a in list(cs):
            for k, p in a:
                b = (a - {(k, p)}) | {(k, not p)}
                if b in cs:
                    r = a - {(k, p)}
                    if r not in cs:
                        cs.add(r)
                        changed = True
        keep = {c for c in cs if not any(o < c for o in cs)}
        if keep != cs:
            cs = keep
            changed = True
    return frozenset(cs)


def branch_join(a, b, lit):
    """The condition set after `if c` (lit = (key, True), or None when c is unstable) whose then branch
    leaves a and else branch b."""
    if lit is None:
        return simplify({x | y for x in a for y in b})
    k, p = lit
    return simplify({x | {(k, p)} for x in a} | {y | {(k, not p)} for y in b})


def always(cs):
    return frozenset() in cs


class Mask(frozenset):
    """The Dst blocks an SFPU stream touches (a frozenset: what the ordering inference needs), with
    which it reads (`reads`: SFPLOAD) and writes (`writes`: SFPSTORE), for the value model."""

    def __new__(cls, reads, writes):
        m = super().__new__(cls, frozenset(reads) | frozenset(writes))
        m.reads, m.writes = frozenset(reads), frozenset(writes)
        return m

    def __reduce__(self):
        return (Mask, (self.reads, self.writes))

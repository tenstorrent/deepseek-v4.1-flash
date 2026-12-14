# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Ordering inference of read-ahead rings (`k.l1.ring(n, fmt, read_ahead=True)`, ext_rr.py); mixed into
infer.Infer. State: `self.s.rr = {ring place: [Use]}`.

Every access to a ring slot `xs[i]` is tracked as a *use* while it may still be in progress: a NOC
read into the slot or a NOC write from it (until the slot is waited for), a queued Tensix operation
reading it (until the queue is drained), a RISC view (while its `with` block runs). Indexes are
affine forms modulo the slot count (forms.py), so `xs[i + 1]` and `xs[i]` are different slots and,
across a loop's back-edge, `xs[i + 1]` of iteration i is `xs[i]` of iteration i + 1.

Before an access, what it conflicts with (one of the two writes the slot, and the slots may be the
same) is waited for: in-flight transfers by a wait on that slot's transaction id only (`xs.wait(i)`,
which leaves the other slots' reads in flight), queued Tensix work by draining the queue. So the wait
for item i lands right before its first use, after the read of item i + 1 was issued. A use whose
slot is unknown waits for the whole ring. A transfer whose slot may be the waited one but is not
known to be stays tracked, remembering that it is not in that slot (its *exclusions*).

Rejected: a read into the slot of an earlier read nothing used yet (more reads in flight than the
ring has slots: the earlier data would be lost), any access to the slot of an open RISC view of it,
and packs into ring slots (they are filled by NOC reads).
"""

from . import forms
from .front import DslError
from .ir import N

# what an access does to its slot: writes it (True) or only reads it
WRITES = {"read": True, "write": False, "tq": False, "ref": False, "mut": True, "view": False, "view_mut": True,
          "piece": True}
NOC = ("read", "write", "piece")
EXACT = 1 << 32  # forms modulo 2^32: the item itself, not only its slot (pieces of one item)
FORGET = ()  # uses whose conflicts the inference ignores: only to test check.py alone


class Use:
    __slots__ = ("form", "mode", "site", "excl", "line", "exact")

    def __init__(self, form, mode, site, line, excl=frozenset(), exact=None):
        self.form, self.mode, self.site, self.line, self.excl = form, mode, site, line, excl
        self.exact = exact  # a piece read: the item's index (forms.form_of mod EXACT), None when unknown

    def key(self):
        return (self.site, self.mode, self.form)


def copy_rr(rr):
    return {k: [Use(u.form, u.mode, u.site, u.line, u.excl, u.exact) for u in v] for k, v in rr.items()}


def walk(x):
    if isinstance(x, N):
        yield x
        for v in x.__dict__.values():
            yield from walk(v)
    elif isinstance(x, (list, tuple)):
        for v in x:
            yield from walk(v)


def may_same(u, f):
    """Whether use u may be on the slot of form f (it is not known to be elsewhere)."""
    s = forms.same_slot(u.form, f)
    if s is False:
        return False
    return not any(forms.same_slot(x, f) is True for x in u.excl)


def describe(mode):
    return {"read": "a NOC read into it", "piece": "a NOC read into it", "write": "a NOC write from it",
            "tq": "a queued Tensix operation",
            "view": "a RISC view", "view_mut": "a RISC view", "ref": "a RISC read", "mut": "a RISC write"}[mode]


class InferRR:
    rr_rings = None  # ring place -> (binding, n)

    def rr_key(self, ring):
        return self.place(ring)

    def rr_n(self, ring):
        return ring.b.ring_n

    # ---- statements ----
    def rr_stmt(self, st, rest):
        """Statements that touch read-ahead ring slots (None: none, or already handled)."""
        if self.rr_rings is None:
            self.rr_rings = {}
        k = st.kind
        x = getattr(st, "x", None)
        if k == "let" and x is not None and x.kind == "rring_new":
            key = self.place(N("var", st.at, ty="ReadRing", b=st.bs[0]))
            self.rr_rings[key] = (st.bs[0], x.n)
            self.s.rr[key] = []
            self.declared.add(st.bs[0])
            return [st]
        if k == "eval" and x is not None and x.kind == "rrnoc":
            mode = "write" if x.op in ("write", "write_pieces") else "piece" if getattr(x, "piece", False) else "read"
            out = self.before(st, st.at) + self.rr_before(x.slot, mode, st.at)
            out.append(st)
            self.rr_add(x.slot, mode, st.at)
            return out
        if k == "with" and not getattr(st, "_rr", False):
            views = [x for _b, x in st.items if x.kind == "rview" and x.target.kind == "rslot"]
            if views:
                # a RISC view of a ring slot: a use of it while the block runs
                st._rr = True
                out = []
                for x in views:
                    out += self.rr_before(x.target, "view_mut" if x.mut else "view", x.at)
                for x in views:
                    self.rr_add(x.target, "view_mut" if x.mut else "view", x.at)
                out += self.stmt(st, rest)
                sites = {(x.at.line, x.at.col) for x in views}
                for key in self.s.rr:
                    self.s.rr[key] = [u for u in self.s.rr[key] if not (u.mode in ("view", "view_mut") and u.site in sites)]
                return out
        if k == "assign" and not getattr(st, "_rr", False):
            self.rr_assigned(st)
        if getattr(st, "_rr", False) or k not in ("eval", "let", "assign", "check", "return"):
            return None
        accs = self.rr_accesses(st)
        if not accs:
            return None
        st._rr = True
        out = []
        for slot, mode in accs:
            out += self.rr_before(slot, mode, st.at)
        out += self.stmt(st, rest)
        for slot, mode in accs:
            if mode == "tq" and self.s.q is not None:
                self.rr_add(slot, mode, st.at)
        return out

    def rr_accesses(self, st):
        """(ring slot, mode) of the ring slots a simple statement accesses."""
        out = []
        for y in walk(st):
            if y.kind == "top":
                for m, a in y.args:
                    if a is not None and a.kind == "rslot":
                        if m == "mut":
                            raise DslError("a read-ahead ring's slots are filled by NOC reads: pack into a slot of "
                                           "your own (k.l1.tile(fmt))", a.at)
                        out.append((a, "tq"))
            elif y.kind == "call":
                for m, a in y.args:
                    if a is not None and a.kind == "rslot":
                        raise DslError(f"{y.fn}: a read-ahead ring's slot goes to NOC transfers, Tensix operations "
                                       "and views (with xs[i].as_u32() as v), not to other calls", a.at)
        return out

    def rr_assigned(self, st):
        """An assignment changes a variable: forms that read it are no longer known."""
        t = st.target
        if t.kind != "var":
            return
        for key, us in self.s.rr.items():
            for u in us:
                if forms.mentions(u.form, {t.b}):
                    u.form = None
                if forms.mentions(u.exact, {t.b}):
                    u.exact = None
                u.excl = frozenset(f for f in u.excl if not forms.mentions(f, {t.b}))

    # ---- waits ----
    def rr_before(self, slot, mode, at):
        """Waits / drains before an access of `slot` in `mode`."""
        key = self.rr_key(slot.ring)
        n = self.rr_n(slot.ring)
        f = forms.form_of(slot.idx, n)
        exact = forms.form_of(slot.idx, EXACT)
        wait = drain = False
        for u in self.s.rr.get(key, []):
            if not (WRITES[u.mode] or WRITES[mode]) or not may_same(u, f) or u.mode in FORGET:
                continue
            if mode == "piece" and u.mode == "piece" and exact is not None and u.exact == exact:
                continue  # pieces of one item: one transaction id, waited together before the item's use
            if u.mode in NOC:
                if mode in ("read", "piece") and u.mode in ("read", "piece") and forms.same_slot(u.form, f) is True:
                    raise DslError(f"{self.rr_show(slot)} is read into the slot of the read at line {u.line}, which nothing "
                                   f"has used yet: more reads in flight than the ring's {n} slots (its data would be lost)",
                                   at)
                wait = True
            elif u.mode == "tq":
                drain = True
            else:
                raise DslError(f"{self.rr_show(slot)} may be the slot of the RISC view opened at line {u.line}: "
                               f"{describe(mode)} here would race it", at)
        out = []
        if drain:
            out += self.drain(at)
        if wait:
            out += self.rr_wait(key, slot, f, at)
        return out

    def rr_wait(self, key, slot, f, at):
        rb, n = self.rr_rings[key]
        ring = N("var", at, ty="ReadRing", b=rb)
        if f is None:
            self.s.rr[key] = [u for u in self.s.rr[key] if u.mode not in NOC]
            return [N("eval", at, x=N("rring_wait", at, ring=ring, idx=None))]
        keep = []
        for u in self.s.rr[key]:
            if u.mode in NOC:
                s = forms.same_slot(u.form, f)
                if s is True:
                    continue
                if s is None:
                    u.excl = u.excl | {f}
            keep.append(u)
        self.s.rr[key] = keep
        return [N("eval", at, x=N("rring_wait", at, ring=ring, idx=slot.idx))]

    def rr_add(self, slot, mode, at):
        key = self.rr_key(slot.ring)
        f = forms.form_of(slot.idx, self.rr_n(slot.ring))
        us = self.s.rr.setdefault(key, [])
        u = Use(f, mode, (at.line, at.col), at.line, exact=forms.form_of(slot.idx, EXACT) if mode == "piece" else None)
        old = next((v for v in us if v.key() == u.key()), None)
        if old is None:
            us.append(u)
        elif old.exact != u.exact:
            old.exact = None

    def rr_drained(self):
        for key in self.s.rr:
            self.s.rr[key] = [u for u in self.s.rr[key] if u.mode != "tq"]

    def rr_close(self, at):
        out = []
        for key, us in list(self.s.rr.items()):
            if any(u.mode in NOC for u in us):
                rb, _n = self.rr_rings[key]
                out.append(N("eval", at, x=N("rring_wait", at, ring=N("var", at, ty="ReadRing", b=rb), idx=None)))
                self.s.rr[key] = [u for u in us if u.mode not in NOC]
        return out

    def rr_show(self, slot):
        return f"{slot.ring.b.name}[{forms.show(slot.idx)}]"

    # ---- merges and loops ----
    def rr_merge(self, m, s1, s2):
        m.rr = merge_rr(s1.rr, s2.rr)

    def rr_loop_enter(self, st):
        """Uses from before a `for` loop, seen from its first iteration (forms.rebase: exact)."""
        b = getattr(st, "b", None)
        if b is None or not self.s.rr:
            return
        for key, us in self.s.rr.items():
            rb, n = self.rr_rings[key]
            if not forms.varies(st.body, b, rb, n):
                continue
            lo = forms.form_of(st.lo, n)
            for u in us:
                u.form = forms.rebase(u.form, b, lo, n)
                u.excl = frozenset(forms.rebase(x, b, lo, n) for x in u.excl)

    def rr_loop_diff(self, entry, exit_, loop):
        """The loop head's uses (None: the same as at the entry): the entry's and, advanced by one
        iteration, those the body leaves."""
        back = advance(exit_.rr, loop, self.assigned_in(loop), self.rr_rings)
        head = merge_rr(entry.rr, back)
        return None if same_rr(head, entry.rr) else head

    def rr_loop_exit(self, loop):
        self.s.rr = leave(self.s.rr, loop, self.assigned_in(loop), self.rr_rings)


def merge_rr(a, b):
    out = {}
    for key in list(a) + [k for k in b if k not in a]:  # (in order: the generated C++ is deterministic)
        us = {}
        for u in a.get(key, []) + b.get(key, []):
            k = u.key()
            if k in us:
                v = us[k]
                us[k] = Use(v.form, v.mode, v.site, v.line, v.excl & u.excl, v.exact if v.exact == u.exact else None)
            else:
                us[k] = Use(u.form, u.mode, u.site, u.line, u.excl, u.exact)
        out[key] = list(us.values())
    return out


def same_rr(a, b):
    def norm(r):
        return {k: {u.key(): (u.excl, u.exact) for u in v} for k, v in r.items() if v}

    return norm(a) == norm(b)


def advance(rr, loop, assigned, rings):
    """Uses left at the end of an iteration, as seen from the next one."""
    b = getattr(loop, "b", None)
    out = {}
    for key, us in rr.items():
        n = rings[key][1] if key in rings else None
        vs = []
        for u in us:
            def adv(f):
                if f is None or forms.mentions(f, assigned - {b}):
                    return None
                return forms.shift(f, b, n) if b is not None else f
            excl = frozenset(g for g in (adv(x) for x in u.excl) if g is not None)
            # the item of a piece is another one in the next iteration when its index changes
            ex = None if u.exact is None or forms.mentions(u.exact, assigned | ({b} if b is not None else set())) \
                else u.exact
            vs.append(Use(adv(u.form), u.mode, u.site, u.line, excl, ex))
        out[key] = vs
    return out


def leave(rr, loop, assigned, rings):
    """Uses after a loop: the loop variable is its upper bound there when that is exact
    (forms.exit_bound), the forms of other variables it changes are unknown."""
    b = getattr(loop, "b", None)
    gone = set(assigned)
    if b is not None:
        gone.add(b)
    out = {}
    for key, us in rr.items():
        n = rings[key][1]
        hi = forms.exit_bound(loop, n, assigned)

        def fin(f):
            f = forms.at_exit(f, b, hi, n) if b is not None else f
            return None if forms.mentions(f, gone) else f
        vs = {}
        for u in us:
            f = fin(u.form)
            excl = frozenset(g for g in (fin(x) for x in u.excl) if g is not None)
            ex = None if forms.mentions(u.exact, gone) else u.exact
            v = Use(f, u.mode, u.site, u.line, excl, ex)
            if v.key() in vs:
                excl = vs[v.key()].excl & excl
                v = Use(f, u.mode, u.site, u.line, excl, ex if vs[v.key()].exact == ex else None)
            vs[v.key()] = v
        out[key] = list(vs.values())
    return out

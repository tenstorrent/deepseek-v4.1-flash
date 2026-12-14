# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Ordering inference for the IR extensions (ext.py): declared rings, pure helpers. Mixed into
infer.Infer.

**Rings** (`k.l1.ring(n, fmt)`). A ring owns one transaction id. Its transfers (`k.noc.read(src,
out[i])`, `k.noc.write(out[i], dst)`) are tracked as in-flight *entries* (slot index expression,
mode, and the loop whose earlier iteration issued it). Before an access to a slot (a transfer) the
ring is waited for (all its transfers: one id) when an entry may touch the same
slot: different literal indices never do, and neither does the entry of an earlier iteration of a
loop `L` whose index is the same expression, strictly increasing in `L`'s variable (`out[t]` in
`for t ...`). This is the declared-ring pipelining: a ring's transfers carry across the back-edge
and overlap the next iterations, with no annotation; `k.l1.ring(n, fmt, overlap=False)` turns it
off (every transfer is waited right after it is issued). The wait is a barrier on the ring's id, so
it may sit inside a loop for the loop's own earlier transfers (the entries at a loop head are those
from before it and, tagged, those an iteration leaves); a wait for transfers from before the loop is
placed before it.

**Pure helpers** are lowered to closures.
"""

from .ir import Binding, N


def V(b, at):
    return N("var", at, ty=b.ty, b=b)


def walk(x):
    if isinstance(x, N):
        yield x
        for v in x.__dict__.values():
            yield from walk(v)
    elif isinstance(x, (list, tuple)):
        for v in x:
            yield from walk(v)


class Entry:
    __slots__ = ("idx", "key", "mode", "tag", "line", "seq")
    n = 0

    def __init__(self, idx, key, mode, tag, line, seq=None):
        self.idx, self.key, self.mode, self.tag, self.line = idx, key, mode, tag, line
        if seq is None:
            Entry.n += 1
            seq = Entry.n
        self.seq = seq

    def sig(self):
        return (self.key, self.mode, id(self.tag) if self.tag is not None else None)


def ekey(x):
    """A structural key of an index expression (None: not comparable)."""
    if x is None:
        return None
    if x.kind == "lit":
        return f"lit:{x.value}"
    if x.kind == "var":
        return f"var:{x.b.name}#{x.b.id}"
    if x.kind == "const":
        return f"const:{x.name}"
    if x.kind == "arg":
        return f"arg:{x.field}"
    if x.kind == "bin":
        a, b = ekey(x.a), ekey(x.b)
        return None if a is None or b is None else f"({a}{x.op}{b})"
    return None


def copy_rings(r):
    return {k: [Entry(e.idx, e.key, e.mode, e.tag, e.line, e.seq) for e in v] for k, v in r.items()}


class InferExt:
    """Mixed into infer.Infer (state: self.s.rings = {ring place: [Entry]})."""

    def ext_init(self):
        self.ring_binds = {}  # ring place -> binding
        self.ring_overlap = {}  # ring place -> pipelining on
        self.loop_stack = []
        self.loop_ctx = []  # per loop being analyzed: {"seq0", "causes": {ring: {"own", "foreign"}}}

    # ---- statements ----
    def ext_stmt(self, st, rest):
        k = st.kind
        x = getattr(st, "x", None)
        at = st.at
        if k == "helper" and st.ret is not None and self.pure(st):
            return [self.closure(st)]
        if k == "let" and x is not None:
            if x.kind == "tring_new":
                t = self.alloc(at, "a ring")
                x.txn = V(t, at)
                key = self.place(N("var", at, ty="TileRing", b=st.bs[0]))
                self.ring_binds[key] = st.bs[0]
                self.ring_overlap[key] = getattr(x, "overlap", True)
                self.s.rings[key] = []
                self.declared.add(st.bs[0])
                return [st]
            if x.kind == "landed":
                for b in st.bs:
                    self.declared.add(b)
                return self.before(st, at) + self.ring_before(x, at) + [st]
        if k == "assign" and x is not None and x.kind == "landed":
            return self.before(st, at) + self.ring_before(x, at) + [st]
        if k == "eval" and x is not None:
            if x.kind == "rnoc":
                out = self.before(st, at) + self.ring_before(x, at)
                key = self.place(x.tile.ring)
                mode = "mut" if x.op == "read" else "ref"
                self.s.rings.setdefault(key, []).append(Entry(x.tile.idx, ekey(x.tile.idx), mode, None, at.line))
                out.append(st)
                if not self.ring_overlap.get(key, True):
                    out += self.ring_wait(key, at)
                return out
        return None

    def pure(self, h):
        for x in walk(h.body):
            if x.kind in ("noc", "top", "rnoc", "exchange2", "tinit", "ring_send",
                          "ring_acquire", "hcall", "with"):
                return False
        return True

    def closure(self, h):
        from .infer import subst

        # a parameter used as a condition (`x if first else y`, `not first`, `a and first`) is a bool
        conds = set()
        for y in list(walk(h.body)) + list(walk(h.ret)):
            for c in ([y.c] if y.kind == "ifx" else [y.a] if y.kind == "not" and y.ty == "bool" else
                      list(y.vals) if y.kind == "boolop" else []):
                if c.kind == "param":
                    conds.add(c.name)
        env = {}
        params = []
        ptypes = getattr(h, "ptypes", None) or {}
        for p in h.params:
            # an annotated parameter has its type (`rf: Fmt`), else a condition's is bool and the rest u32
            ty = ptypes.get(p) or ("bool" if p in conds else "u32")
            b = Binding(p, ty, False, h.at.line)
            params.append(b)
            env[p] = N("var", h.at, ty=ty, b=b)
        for y in walk(h.body):
            if y.kind == "let":
                for b in y.bs:
                    self.declared.add(b)
        return N("closure", h.at, name=h.name, params=params, body=subst(h.body, env), ret=subst(h.ret, env),
                 ret_line=h.ret_line)

    # ---- rings ----
    def ring_accesses(self, x):
        """(ring place, index expression, mode) of the ring slots a statement's expression touches."""
        out = []
        for y in walk(x):
            if y.kind == "rnoc":
                out.append((self.place(y.tile.ring), y.tile.idx, "mut" if y.op == "read" else "ref"))
        return out

    def ring_before(self, x, at):
        out = []
        for key, idx, mode in self.ring_accesses(x):
            hit = self.ring_conflict(key, idx, mode)
            if hit:
                self.note_causes(key, hit)
                out += self.ring_wait(key, at)
        return out

    def note_causes(self, key, hit):
        """For each loop being analyzed: is this wait for its own transfers (issued in it, or tagged by
        it or a loop inside it) or only for transfers from before it (then it belongs before it)?"""
        for i, ctx in enumerate(self.loop_ctx):
            inner = self.loop_stack[i:]
            own = any(e.seq >= ctx["seq0"] or (e.tag is not None and any(e.tag is l for l in inner)) for e in hit)
            ctx["causes"].setdefault(key, set()).add("own" if own else "foreign")

    def ring_conflict(self, key, idx, mode):
        """The entries an access of slot idx conflicts with."""
        k = ekey(idx)
        hit = []
        for e in self.s.rings.get(key, []):
            if e.mode != "mut" and mode != "mut":
                continue
            if e.key is None or k is None:
                hit.append(e)
                continue
            if e.tag is not None and e.tag in self.loop_stack and e.key == k and self.distinct(idx, e.tag):
                continue  # an earlier iteration's slot
            if e.key != k and e.key.startswith("lit:") and k.startswith("lit:"):
                continue
            hit.append(e)
        return hit

    def distinct(self, idx, loop):
        """idx takes a different value in every iteration of `loop` (strictly increasing in its variable)."""
        lb = getattr(loop, "b", None)
        if lb is None:
            return False
        assigned = self.assigned_in(loop)

        def inv(e):
            return all(v.b is not lb and v.b not in assigned for v in walk(e) if v.kind == "var")

        if idx.kind == "var":
            return idx.b is lb
        if idx.kind == "bin" and idx.op in ("+", "-"):
            if idx.a.kind == "var" and idx.a.b is lb and inv(idx.b):
                return True
            if idx.op == "+" and idx.b.kind == "var" and idx.b.b is lb and inv(idx.a):
                return True
        return False

    def assigned_in(self, loop):
        c = getattr(loop, "_assigned", None)
        if c is None:
            c = {y.target.b for y in walk(loop.body) if y.kind == "assign" and y.target.kind == "var"} | \
                {b for y in walk(loop.body) if y.kind == "let" for b in y.bs}
            loop._assigned = c
        return c

    def ring_wait(self, key, at):
        if not self.s.rings.get(key):
            return []
        self.s.rings[key] = []
        rb = self.ring_binds[key]
        return [N("eval", at, x=N("ring_wait", at, ring=V(rb, at)))]

    def ring_waits_all(self, at):
        out = []
        for key in list(self.s.rings):
            out += self.ring_wait(key, at)
        return out

    # ---- loops / merges ----
    def ring_loop_enter(self):
        self.loop_ctx.append({"seq0": Entry.n + 1, "causes": {}})

    def ring_loop_leave(self):
        return self.loop_ctx.pop()["causes"]

    def ring_loop_diff(self, entry, exit_, loop, causes):
        # the loop head's entries: those before the loop and, tagged, those an iteration leaves (a may-be-
        # in-flight set: an iteration that waits for some leaves fewer, which is fine for a barrier). A
        # body that waits for entries from before the loop gets that wait before the loop instead (else
        # every iteration would wait, and for its own earlier transfers too)
        waits = []
        new = []
        for key, es in exit_.rings.items():
            have = {e.sig() for e in entry.rings.get(key, [])}
            for e in es:
                tagged = Entry(e.idx, e.key, e.mode, loop if e.tag is None else e.tag, e.line, e.seq)
                if tagged.sig() not in have and e.sig() not in have:
                    new.append((key, tagged))
        if not new:  # decided once the head's entries are stable
            waits = [key for key, c in causes.items() if c == {"foreign"} and entry.rings.get(key)]
        return waits, new

    def ring_loop_apply(self, waits, new, at):
        out = []
        for key in waits:
            out += self.ring_wait(key, at)
        for key, e in new:
            if key in waits:
                continue
            self.s.rings.setdefault(key, []).append(e)
        return out

    def ring_loop_exit(self, loop):
        for key, es in self.s.rings.items():
            out, seen = [], set()
            for e in es:
                if e.tag is loop:
                    e = Entry(None, None, e.mode, None, e.line)
                if e.sig() not in seen:
                    seen.add(e.sig())
                    out.append(e)
            self.s.rings[key] = out

    def ring_merge(self, m, s1, s2):
        r = {}
        for key in set(s1.rings) | set(s2.rings):
            out, seen = [], set()
            for e in s1.rings.get(key, []) + s2.rings.get(key, []):
                if e.sig() not in seen:
                    seen.add(e.sig())
                    out.append(e)
            r[key] = out
        m.rings = r

    def ext_close(self, at):
        return self.ring_waits_all(at)

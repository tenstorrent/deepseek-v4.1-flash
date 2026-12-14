# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Hazard checks of read-ahead rings (ext_rr.py) on the lowered IR, independent of the inference
(infer_rr.py); mixed into check.Checker. State: `self.s.rr = {ring place: [(form, mode, line, excl)]}`.

A NOC transfer on a ring slot (`xs.read(i, ...)`, `xs.write(i, ...)`) is in flight until a wait on
that slot (`xs.wait(i)`: the slot of the same form, forms.py) or on the whole ring; a queued Tensix
operation reading a slot (an unpack, `eltwise_tile`) until the queue is waited for; a RISC view
while its block runs. An access to a slot that may be the slot of one of these, where one of the
two writes it, is an error at the access's line: a use while a read into the slot may be in flight,
a read into a slot a queued unpack or an unwaited write may still read, a read into the slot of an
earlier read nothing used (more reads in flight than slots). A wait on slot i also clears what may
be in slot i without being known to (it is then known not to be there, or done). Loops are checked
from the uses an iteration leaves, advanced by one iteration (`xs[i + 1]` becomes `xs[i]`), until
the loop head is stable; the uses before a `for` loop are rebased on its variable (exactly).
"""

from . import forms
from .front import DslError

WRITES = {"read": True, "write": False, "tq": False, "ref": False, "mut": True, "view": False, "view_mut": True,
          "piece": True}
NOC = ("read", "write", "piece")
WHAT = {"read": "the NOC read into it", "piece": "the NOC read into it", "write": "the NOC write from it",
        "tq": "a queued Tensix operation",
        "view": "the RISC view", "view_mut": "the RISC view"}
QUEUE_TYS = ("Queue", "QueueFpu16", "QueueUnary", "QueueFpu32", "QueueTf32")
TENSIX_RECV = QUEUE_TYS + ("Drained", "DrainedFpu16", "DrainedUnary", "DrainedFpu32", "DrainedTf32")


class CheckRR:
    def rr_slot_key(self, slot):
        return self.rr_ring(slot.ring)

    def rr_ring(self, ring):
        key, n = self.place(ring), ring.b.ring_n
        if not hasattr(self, "rr_ns"):
            self.rr_ns, self.rr_bind = {}, {}
        self.rr_ns[key] = n
        self.rr_bind[key] = ring.b
        return key, n

    def rr_hit(self, key, f, mode):
        for e in self.s.rr.get(key, []):
            ef, emode, line, excl = e
            if not (WRITES[emode] or WRITES[mode]):
                continue
            if mode == "piece" and emode == "piece":
                continue  # pieces filling an item (which item: checked by the inference, infer_rr.py)
            if forms.same_slot(ef, f) is False or any(forms.same_slot(x, f) is True for x in excl):
                continue
            return e
        return None

    def rr_access(self, slot, mode, at, what):
        key, n = self.rr_slot_key(slot)
        f = forms.form_of(slot.idx, n)
        if WRITES[mode] and key in getattr(self, "frozen", {}):
            line, why = self.frozen[key]
            self.err(f"{self.rr_show(slot)} is read-only from line {line} on ({why}): {what} cannot write it here", at)
        e = self.rr_hit(key, f, mode)
        if e is not None:
            ef, emode, line, _ = e
            if mode in ("read", "piece") and emode in ("read", "piece") and forms.same_slot(ef, f) is True:
                self.err(f"{self.rr_show(slot)} is read into the slot of the read at line {line}, which nothing has "
                         f"used: more reads in flight than the ring's {n} slots", at)
            self.err(f"{self.rr_show(slot)} may be the slot of {WHAT[emode]} at line {line} (in progress until "
                     f"{'its slot is waited for' if emode in NOC else 'the Tensix queue is drained' if emode == 'tq' else 'its block ends'}): "
                     f"{what} here would race it", at)
        return key, f

    def rr_show(self, slot):
        return f"{slot.ring.b.name}[{forms.show(slot.idx)}]"

    def rr_add(self, key, f, mode, line):
        es = self.s.rr.setdefault(key, [])
        e = (f, mode, line, frozenset())
        if not any(x[:3] == e[:3] for x in es):
            es.append(e)

    # ---- expressions ----
    def ev_rring_new(self, e):
        from .check import Val

        self.ev(e.slots)
        return Val()

    def ev_rslot(self, e):
        from .check import Val

        self.ev(e.ring)
        self.ev(e.idx)
        return Val()

    def ev_rrnoc(self, e):
        from .check import Val

        self.ev(e.slot)
        self.ev(e.off)
        if e.op == "read_range":
            self.ev(e.start)
            self.ev(e.count)
        elif e.op in ("read_pieces", "write_pieces"):
            self.ev(e.n)
            self.ev(e.fn)
        else:
            self.ev(e.addr)
            self.ev(e.len)
        mode = "write" if e.op in ("write", "write_pieces") else "piece" if getattr(e, "piece", False) else "read"
        key, f = self.rr_access(e.slot, mode, e.at, "a NOC read into it" if mode == "read" else "a NOC write from it")
        self.rr_add(key, f, mode, e.at.line)
        return Val()

    def ev_rring_wait(self, e):
        from .check import Val

        self.ev(e.ring)
        key, n = self.rr_ring(e.ring)
        es = self.s.rr.get(key, [])
        if e.idx is None:
            self.s.rr[key] = [x for x in es if x[1] not in NOC]
            return Val()
        self.ev(e.idx)
        f = forms.form_of(e.idx, n)
        out = []
        for x in es:
            if x[1] in NOC:
                s = forms.same_slot(x[0], f)
                if s is True:
                    continue
                if s is None and f is not None:
                    x = (x[0], x[1], x[2], x[3] | {f})
            out.append(x)
        self.s.rr[key] = out
        return Val()

    def rr_call(self, e):
        """Ring slots passed to a call: a queued Tensix operation (an entry until the queue is drained) or
        a synchronous use (checked only). A queue's wait drains the Tensix."""
        if e.recv is not None and e.recv.ty in QUEUE_TYS and e.fn == "wait":
            for key in self.s.rr:
                self.s.rr[key] = [x for x in self.s.rr[key] if x[1] != "tq"]
            return
        tensix = (e.recv is not None and e.recv.ty in TENSIX_RECV) or any(
            a is not None and a.ty in QUEUE_TYS for _m, a in e.args)
        for m, a in e.args:
            if a is None or a.kind != "rslot":
                continue
            if tensix:
                if m == "mut":
                    self.err("a read-ahead ring's slot written by the Tensix (its slots are filled by NOC reads)", a.at)
                key, f = self.rr_access(a, "tq", a.at, f"{e.fn} (a queued Tensix read)")
                self.rr_add(key, f, "tq", e.at.line)
            else:
                self.rr_access(a, "mut" if m == "mut" else "ref", a.at, f"{e.fn}()")

    def ev_rview(self, e):
        """A typed RISC view (ext_views.py): an access of its slot when it is opened; a view of a ring
        slot is a use of the slot until its block ends (rr_view_end)."""
        from .check import Val

        self.ev(e.target)
        if e.target.kind == "rslot":
            mode = "view_mut" if e.mut else "view"
            key, f = self.rr_access(e.target, mode, e.at, "a RISC view of it")
            self.rr_add(key, f, mode, e.at.line)
        else:
            p = self.place(e.target)
            if p:
                self.access(p, "mut" if e.mut else "ref", e.at, "a RISC view")
        return Val()

    def rr_view_end(self, e):
        key, _n = self.rr_slot_key(e.target)
        self.s.rr[key] = [x for x in self.s.rr.get(key, []) if not (x[1] in ("view", "view_mut") and x[2] == e.at.line)]

    # ---- merges, loops, the end ----
    def rr_merge(self, s, a, b):
        s.rr = merge(a.rr, b.rr)

    def rr_assigned(self, b):
        for key, es in self.s.rr.items():
            self.s.rr[key] = [(None if forms.mentions(f, {b}) else f, m, line,
                               frozenset(x for x in excl if not forms.mentions(x, {b}))) for f, m, line, excl in es]

    def rr_loop_enter(self, st):
        b = getattr(st, "b", None)
        if b is None:
            return
        for key, es in self.s.rr.items():
            n = self.rr_ring_n(key)
            if not es or not forms.varies(st.body, b, self.rr_bind[key], n):
                continue
            lo = forms.form_of(st.lo, n)
            self.s.rr[key] = [(forms.rebase(f, b, lo, n), m, line, frozenset(forms.rebase(x, b, lo, n) for x in excl))
                              for f, m, line, excl in es]

    def rr_ring_n(self, key):
        return self.rr_ns[key]

    def rr_loop_head(self, before, after, loop, head):
        """Merge the uses an iteration leaves (advanced by one iteration) into the head: changed?"""
        assigned = self.loop_assigned(loop)
        b = getattr(loop, "b", None)
        back = {}
        for key, es in after.rr.items():
            n = self.rr_ring_n(key)

            def adv(f):
                if f is None or forms.mentions(f, assigned - {b}):
                    return None
                return forms.shift(f, b, n) if b is not None else f
            back[key] = [(adv(f), m, line, frozenset(g for g in (adv(x) for x in excl) if g is not None))
                         for f, m, line, excl in es]
        merged = merge(before.rr, back)
        head.rr = merged
        self.rr_last_head = merged
        self.rr_changed = norm(merged) != norm(before.rr)
        return self.rr_changed

    def rr_loop_exit(self, loop):
        if getattr(self, "rr_changed", False):
            self.err("internal: the read-ahead ring uses at this loop's head did not converge", loop.at)
        head = getattr(self, "rr_last_head", None)
        rr = merge(self.s.rr if head is None else head, {})
        assigned = set(self.loop_assigned(loop))
        b = getattr(loop, "b", None)
        gone = assigned | ({b} if b is not None else set())
        out = {}
        for key, es in rr.items():
            n = self.rr_ring_n(key)
            hi = forms.exit_bound(loop, n, assigned)  # the loop variable's value after the loop, when exact

            def fin(f):
                f = forms.at_exit(f, b, hi, n) if b is not None else f
                return None if forms.mentions(f, gone) else f
            out[key] = merge({key: [(fin(f), m, line, frozenset(g for g in (fin(x) for x in excl) if g is not None))
                                    for f, m, line, excl in es]}, {})[key]
        self.s.rr = out
        self.rr_last_head = None

    def loop_assigned(self, loop):
        c = getattr(loop, "_assigned_rr", None)
        if c is None:
            c = set()
            stack = list(loop.body)
            while stack:
                y = stack.pop()
                if not hasattr(y, "kind"):
                    continue
                if y.kind == "assign" and y.target.kind == "var":
                    c.add(y.target.b)
                if y.kind in ("let",):
                    c.update(y.bs)
                if y.kind == "for":
                    c.add(y.b)
                for v in y.__dict__.values():
                    if hasattr(v, "kind"):
                        stack.append(v)
                    elif isinstance(v, list):
                        stack.extend(x for x in v if hasattr(x, "kind"))
            loop._assigned_rr = c
        return c

    def rr_end(self, at):
        for key, es in self.s.rr.items():
            for f, m, line, _ in es:
                if m in NOC:
                    self.err(f"{self.pretty(key)}: the transfer at line {line} may still be in flight here (wait for "
                             "the ring first)", at)


def merge(a, b):
    out = {}
    for key in set(a) | set(b):
        d = {}
        for f, m, line, excl in a.get(key, []) + b.get(key, []):
            k = (f, m, line)
            d[k] = d[k] & excl if k in d else excl
        out[key] = [(f, m, line, excl) for (f, m, line), excl in d.items()]
    return out


def norm(r):
    return {k: {(f, m, line): excl for f, m, line, excl in v} for k, v in r.items() if v}

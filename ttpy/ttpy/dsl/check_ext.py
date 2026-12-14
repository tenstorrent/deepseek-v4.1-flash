# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Hazard checks of the IR extensions (ext.py), on the lowered IR, independent of the inference.
Mixed into check.Checker; state in check.State (rings).

- **Rings.** A transfer on a ring slot is in flight from its issue to the next wait of the ring. No
  slot is accessed (read into, written from) while a conflicting transfer on the same
  slot may be in flight. Slots are the same when the index expressions are, different when they are
  different literals or the same expression in different iterations of a loop it strictly increases
  in (the declared-ring pipelining); anything else may be the same slot. Loops are checked with the
  transfers an iteration leaves in flight at the head of the next.
"""

from .infer_ext import ekey


class CheckExt:
    # ---- helpers ----
    def ring_key(self, ring):
        return self.place(ring)

    def ring_hit(self, key, idx, mode):
        k = ekey(idx)
        for e in self.s.rings.get(key, []):
            ek, emode, tag, line = e
            if emode != "mut" and mode != "mut":
                continue
            if ek is None or k is None:
                return e
            if tag is not None and tag in self.loop_nodes and ek == k and self.iter_distinct(idx, tag):
                continue
            if ek != k and ek.startswith("lit:") and k.startswith("lit:"):
                continue
            return e
        return None

    def iter_distinct(self, idx, loop):
        lb = getattr(loop, "b", None)
        if lb is None:
            return False
        assigned = getattr(loop, "_assigned_chk", None)
        if assigned is None:
            assigned = set()
            stack = list(loop.body)
            while stack:
                y = stack.pop()
                if not hasattr(y, "kind"):
                    continue
                if y.kind == "assign" and y.target.kind == "var":
                    assigned.add(y.target.b)
                if y.kind == "let":
                    assigned.update(y.bs)
                for v in y.__dict__.values():
                    if hasattr(v, "kind"):
                        stack.append(v)
                    elif isinstance(v, list):
                        stack.extend(x for x in v if hasattr(x, "kind"))
            loop._assigned_chk = assigned

        def inv(e):
            if e.kind == "var":
                return e.b is not lb and e.b not in assigned
            return all(inv(v) for v in e.__dict__.values() if hasattr(v, "kind"))

        if idx.kind == "var":
            return idx.b is lb
        if idx.kind == "bin" and idx.op in ("+", "-"):
            if idx.a.kind == "var" and idx.a.b is lb and inv(idx.b):
                return True
            if idx.op == "+" and idx.b.kind == "var" and idx.b.b is lb and inv(idx.a):
                return True
        return False

    def ring_access(self, tile, mode, at, what):
        key = self.ring_key(tile.ring)
        e = self.ring_hit(key, tile.idx, mode)
        if e is not None:
            verb = "read into" if e[1] == "mut" else "written out"
            self.err(f"{self.pretty(key)}[{self.show(tile.idx)}] may be the slot being {verb} by the transfer at line "
                     f"{e[3]} (in flight until the ring is waited for): {what} here would race it", at)
        return key

    def show(self, x):
        if x.kind == "var":
            return x.b.name
        if x.kind == "lit":
            return str(x.value)
        if x.kind == "bin":
            return f"{self.show(x.a)} {x.op} {self.show(x.b)}"
        return "..."

    # ---- statements ----
    def st_closure(self, st):
        self.decl.append(list(st.params))
        self.block(st.body)
        self.ev(st.ret)
        self.end_block(st.ret_line or st.at.end_line)

    # ---- expressions ----
    def ev_rnoc(self, e):
        from .check import Val
        self.ev(e.addr)
        self.ev(e.tile.idx)
        self.ev(e.len)
        mode = "mut" if e.op == "read" else "ref"
        key = self.ring_access(e.tile, mode, e.at, "a NOC read into it" if e.op == "read" else "a NOC write from it")
        self.s.rings.setdefault(key, []).append((ekey(e.tile.idx), mode, None, e.at.line))
        return Val()

    def ev_ring_wait(self, e):
        from .check import Val
        self.s.rings[self.ring_key(e.ring)] = []
        return Val()

    def ev_tring_new(self, e):
        from .check import Val
        self.ev(e.take)
        self.consume(e.txn, "moved into the ring")
        return Val()

    # ---- merges ----
    def ext_merge(self, s, a, b, at):
        s.rings = {}
        for key in set(a.rings) | set(b.rings):
            es = list(a.rings.get(key, []))
            es += [x for x in b.rings.get(key, []) if x not in es]
            s.rings[key] = es

    def ext_loop_head(self, before, after, loop):
        """The head state after one iteration: (changed, merged head). Ring entries the iteration
        leaves join the head, tagged with the loop."""
        changed = False
        head = before.copy()
        for key, es in after.rings.items():
            cur = head.rings.setdefault(key, [])
            for (k, mode, tag, line) in es:
                t = (k, mode, loop if tag is None else tag, line)
                if t not in cur and (k, mode, tag, line) not in cur:
                    cur.append(t)
                    changed = True
        changed |= self.rr_loop_head(before, after, loop, head)
        return changed, head

    def ext_loop_exit(self, loop):
        self.rr_loop_exit(loop)
        for key, es in self.s.rings.items():
            out = []
            for (k, mode, tag, line) in es:
                e = (None, mode, None, line) if tag is loop else (k, mode, tag, line)
                if e not in out:
                    out.append(e)
            self.s.rings[key] = out

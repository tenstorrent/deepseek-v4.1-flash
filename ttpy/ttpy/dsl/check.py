# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Hazard checks on the typed kernel IR (the primary checks: they do not depend on the backend).

A flow-sensitive abstract interpretation of the kernel body, with helpers and static loops inlined
at every use:

- **Ownership of L1 places** (slots, struct fields holding slots). An asynchronous agent holds
  borrows of the places it works on: a NOC transfer (`Pending`) from the call that starts it to its
  `.wait()`, a Tensix queue (`Queue`) from the call that queues work on a place to the queue's
  `.wait()`. While held, a place is not usable: no access at all while it is being written (a NOC
  read into it, a pack into it), no write while it is being read (a NOC write from it, an unpack of
  it). A borrower must be waited for: dropping it (expression statement, overwriting its variable,
  leaving its scope, ending the kernel) is an error.
- **Linear tokens** (`Txn`, `Pending`, `Queue`, `Drained`): passing one by value or calling a
  consuming method uses it up; a later use is an error until it is reassigned. A loop body must
  leave every outer token it consumed replaced (otherwise the next iteration would reuse it).
  This also makes Tensix configuration writes safe: they exist only on `Drained`, which is consumed
  by `.queue()` and given back by the queue's `.wait()`.
- **References handed out by a container** (a write ring's slot) die when handed back (`send`).
- **Core-group rounds** (dsl::Mailbox): each round at most once on every path, no round
  under member-dependent control flow (uniformity: values derived from per-core launch arguments
  are *varying*, and so is anything assigned under a varying condition), no round in a loop other
  than the single-trip `k.units()` loop. The mailbox takes ownership of its slots.
- **Values** (check_values.py, the model in values.py shared with tcheck.py): Dst blocks and scratch
  L1 slots hold definitions; a read of nothing, a definition overwritten or left unread is rejected.
- **Path conditions** (values.py): what a write-ring slot holds is tracked per branch condition
  (stable conditions: launch arguments, constants, bindings never reassigned), so a slot written
  under `not c` in one place and under `c` in another counts as written, and a pack deleted on one
  branch does not.
"""

from . import hal
from .check_ext import CheckExt
from .check_rr import CheckRR
from .check_values import CheckValues
from .front import DslError
from .ir import BORROWERS, LINEAR, At, N
from .infer import walk
from .values import ALWAYS, NEVER, Values, always, branch_join


class Borrow:
    def __init__(self, place, mode, line, what):
        self.place, self.mode, self.line, self.what = place, mode, line, what


class Val:
    """An abstract value: `live` for an in-flight agent (a NOC transfer, a Tensix queue, a RISC view)
    with the borrows it holds; `alias`: the place a reference points into."""

    def __init__(self, borrows=(), alias=None, live=False):
        self.borrows = list(borrows)
        self.alias = alias
        self.live = live


class State:
    def __init__(self):
        self.moved = {}  # binding id -> (line, how)
        self.holders = {}  # binding id -> [Borrow]
        self.names = {}  # binding id -> name
        self.aliases = {}  # binding id -> owner place
        self.dead = {}  # binding id -> (line, why)
        self.varying = set()
        self.rounds = {frozenset()}
        self.qdepth = {}  # queue binding -> block depths where its open queues were opened (a stack)
        self.rings = {}  # ring place -> [(index key, mode, loop tag, line)] in flight (check_ext.py)
        self.rr = {}  # read-ahead ring place -> [(form, mode, line, exclusions)] in progress (check_rr.py)
        self.acq = {}  # write-ring slot binding -> [acquire line, written, written out by a helper]
        self.vals = Values()  # Dst values (check_values.py)

    def copy(self):
        s = State()
        s.moved = dict(self.moved)
        s.holders = {k: list(v) for k, v in self.holders.items()}
        s.names = self.names
        s.aliases = dict(self.aliases)
        s.dead = dict(self.dead)
        s.varying = set(self.varying)
        s.rounds = set(self.rounds)
        s.qdepth = {k: list(v) for k, v in self.qdepth.items()}
        s.rings = {k: list(v) for k, v in self.rings.items()}
        s.rr = {k: list(v) for k, v in self.rr.items()}
        s.acq = {k: list(v) for k, v in self.acq.items()}
        s.vals = self.vals.copy()
        return s


def overlaps(a, b):
    """Places overlap when one contains the other; byte ranges of one slot (`slot.@lo:hi`, from
    slot.at(off, n[, cap])) only when the ranges intersect."""
    if a == b or a.startswith(b + ".") or b.startswith(a + "."):
        return True
    ra, rb = a.rpartition(".@"), b.rpartition(".@")
    if ra[1] and rb[1] and ra[0] == rb[0]:
        (alo, ahi), (blo, bhi) = (map(int, ra[2].split(":")), map(int, rb[2].split(":")))
        return alo < bhi and blo < ahi
    return False


class Checker(CheckExt, CheckRR, CheckValues):
    def __init__(self, module):
        self.m = module
        self.s = State()
        self.env = [{}]  # helper / static parameter -> (expr, env index)
        self.helpers = {}
        self.ctl_var = 0
        self.loops = []
        self.decl = [[]]  # bindings declared per block
        self.reopening = False
        self.loop_nodes = []  # loops being checked (ring slots of earlier iterations)
        self.touched = {}  # place -> first line that used it (gather destinations are used only after their round)
        # places read-only from a point of the kernel on (in program order, over every path): the source of a local
        # copy (not held while the copy is in flight) -> (line, why)
        self.frozen = {}

    def freeze(self, place, at, why):
        if place:
            self.frozen.setdefault(place, (at.line, why))

    def ev_local_addr(self, e):
        self.ev(e.slot)
        self.ev(e.off)
        self.ev(e.n)
        p = self.place(e.slot)
        if p:
            self.access(p, "ref", e.at, "a local copy from it")
            self.freeze(p, e.at, "the source of a local copy (not held while the copy is in flight)")
        return Val()

    def run(self):
        k = self.m.kernel
        self.mutable = {x.target.b.id for x in walk(k.body) if x.kind == "assign" and x.target.kind == "var"}
        self.values_start()
        self.block(k.body)
        self.rr_end(_At(k.at.end_line))
        self.end_block(k.at.end_line)
        self.values_end(_At(k.at.end_line))

    def err(self, msg, at):
        raise DslError(msg, at)

    # ---- path conditions (values.py) ----
    def cond_key(self, e):
        """A hashable key of a condition whose value cannot change during the kernel (launch arguments,
        constants, bindings never reassigned); None otherwise."""
        k = e.kind
        if k == "lit":
            return ("lit", repr(e.value))
        if k == "const":
            return ("const", e.name, repr(e.value))
        if k == "enum":
            return ("enum", e.enum, e.member)
        if k == "var":
            return None if e.b.id in self.mutable or e.b.ty in LINEAR else ("var", e.b.id)
        if k in ("arg", "field"):
            base = getattr(e, "base", None)
            bk = self.cond_key(base) if isinstance(base, N) else repr(base)
            return None if bk is None else (k, bk, getattr(e, "field", None), getattr(e, "name", None))
        if k in ("bin", "cmp"):
            a, b = self.cond_key(e.a), self.cond_key(e.b)
            return None if a is None or b is None else (k, e.op, a, b)
        if k == "not":
            a = self.cond_key(e.a)
            return None if a is None else ("not", a)
        if k in ("boolop", "builtin"):
            xs = [self.cond_key(v) for v in (e.vals if k == "boolop" else e.args)]
            return None if None in xs else (k, getattr(e, "op", None) or e.name, tuple(xs))
        return None

    def cond_lit(self, e):
        """(key, polarity) of a branch condition (`not c` and `a != b` are c / a == b negated), or None."""
        pol = True
        while e.kind == "not":
            e, pol = e.a, not pol
        if e.kind == "cmp" and e.op == "!=":
            key = self.cond_key(N("cmp", e.at, op="==", a=e.a, b=e.b))
            return None if key is None else (key, not pol)
        key = self.cond_key(e)
        return None if key is None else (key, pol)

    # ---- places ----
    def place(self, e):
        if e.kind == "var":
            self.s.names[e.b.id] = e.b.name
            return f"{e.b.name}#{e.b.id}"
        if e.kind == "field":
            p = self.place(e.base)
            return p and f"{p}.{e.name}"
        if e.kind == "index":
            return self.place(e.base)
        if e.kind == "srange":
            p = self.place(e.slot)
            return p and (f"{p}.@{e.lo}:{e.hi}" if e.hi is not None else p)
        if e.kind == "param":
            ex, envi = self.lookup_param(e.name)
            saved = self.env
            self.env = self.env[: envi + 1]
            try:
                return self.place(ex)
            finally:
                self.env = saved
        return None

    def pretty(self, place):
        return ".".join(p.split("#")[0] for p in place.split("."))

    def lookup_param(self, name):
        for i in range(len(self.env) - 1, -1, -1):
            if name in self.env[i]:
                return self.env[i][name]
        raise DslError(f"internal: unbound parameter {name}")

    def access(self, place, mode, at, what, extra=()):
        """Use `place` (mode mut / ref) now: conflicts with every live borrow of it."""
        self.touched.setdefault(place, at.line)
        if mode == "mut":
            for fp, (line, why) in self.frozen.items():
                if overlaps(fp, place):
                    self.err(f"{self.pretty(fp)} is read-only from line {line} on ({why}): {what} cannot write it here", at)
        self.acq_access(place, mode, what)
        self.values_access(place, mode, at, what)
        live = [(h, b) for h, bs in self.s.holders.items() for b in bs] + [(None, b) for b in extra]
        for h, b in live:
            if overlaps(b.place, place) and (mode == "mut" or b.mode == "mut"):
                who = self.s.names.get(h, "a pending transfer") if h is not None else "this same transfer"
                verb = "written" if b.mode == "mut" else "read"
                fix = "wait for it first" if h is not None else "use another slot"
                self.err(f"{self.pretty(place)} is being {verb} by {b.what} (line {b.line}, held by {who}) and "
                         f"cannot be {'written' if mode == 'mut' else 'read'} here: {fix}", at)

    def use_var(self, e):
        b = e.b
        if b.id in self.s.moved:
            line, how = self.s.moved[b.id]
            self.err(f"{b.name} was used up at line {line} ({how}) and not reassigned since", e.at)
        if b.id in self.s.dead:
            line, why = self.s.dead[b.id]
            self.err(f"{b.name} is no longer valid: it was {why} at line {line}", e.at)

    def consume(self, e, how):
        if e.kind == "var" and (e.ty in LINEAR or e.ty in ("Slot", "Group")):
            if e.b.id in self.s.holders and e.ty not in BORROWERS:
                pass
            self.s.moved[e.b.id] = (e.at.line, how)
        elif e.kind in ("array", "tuple"):
            for x in e.elts:
                self.consume(x, how)
        elif e.kind == "param":
            ex, envi = self.lookup_param(e.name)
            saved = self.env
            self.env = self.env[: envi + 1]
            self.consume(ex, how)
            self.env = saved

    def is_var(self, e):
        if e is None:
            return False
        if e.var:
            return True
        if e.kind == "var":
            return e.b.id in self.s.varying
        if e.kind == "param":
            ex, envi = self.lookup_param(e.name)
            saved = self.env
            self.env = self.env[: envi + 1]
            r = self.is_var(ex)
            self.env = saved
            return r
        for v in e.__dict__.values():
            if hasattr(v, "kind") and self.is_var(v):
                return True
            if isinstance(v, list):
                for x in v:
                    if hasattr(x, "kind") and self.is_var(x):
                        return True
                    if isinstance(x, tuple) and any(hasattr(y, "kind") and self.is_var(y) for y in x):
                        return True
        return False

    # ---- statements ----
    def block(self, body):
        for st in body:
            getattr(self, "st_" + st.kind)(st)

    def scoped(self, body, end_line):
        self.decl.append([])
        self.block(body)
        self.end_block(end_line)

    def end_block(self, line):
        # a Tensix queue opened in this block is scoped to the block
        depth = len(self.decl)
        for bid, stack in self.s.qdepth.items():
            while stack and stack[-1] >= depth:
                stack.pop()
                if bid in self.s.holders and bid not in self.s.moved:
                    self.err(f"{self.s.names.get(bid, '?')}: a Tensix queue opened in this block is still in flight "
                             "at its end (drain it in the block)", _At(line))
        for b in self.decl.pop() if len(self.decl) > 1 else self.decl[-1]:
            if b.id in self.s.holders and b.id not in self.s.moved and b.ty in BORROWERS:
                bs = self.s.holders[b.id]
                what = f"{bs[0].what} (line {bs[0].line})" if bs else "it"
                self.err(f"{b.name} (line {b.line}) is still in flight at the end of its scope: {what} was never "
                         "waited for", _At(line))
            if b.id in self.s.acq and not self.s.acq[b.id][2]:
                self.err(f"{b.name} (acquired from the write ring at line {self.s.acq[b.id][0]}) is never sent: send it "
                         "(ring.send) in the block that acquired it, or its tile is never written out", _At(line or self.s.acq[b.id][0]))
            self.s.acq.pop(b.id, None)
            self.s.holders.pop(b.id, None)
            self.s.moved.pop(b.id, None)

    def acq_bind(self, b, x, at):
        """A write-ring slot (`o = ring.acquire()`): written, then sent (or handed to a helper that writes
        it out) in the block that acquired it."""
        if b.id in self.s.acq and not self.s.acq[b.id][2]:
            self.err(f"{b.name} is acquired again before the slot acquired at line {self.s.acq[b.id][0]} was sent", at)
        self.s.acq.pop(b.id, None)
        if x is not None and x.kind == "call" and x.fn == "acquire" and x.recv is not None and x.recv.ty == "Ring":
            self.s.acq[b.id] = [at.line, NEVER, False]  # [line, paths that wrote it (values.py), written out]

    def acq_access(self, place, mode, what):
        bid = place.split(".")[0].rpartition("#")[2]
        acq = self.s.acq.get(int(bid)) if bid.isdigit() else None
        if acq is None:
            return
        if what.split(".")[0].startswith(("Queue", "Drained")) or what in ("eltwise_tile", "pack"):
            if mode == "mut":  # a pack into it (the pack base configuration: neither)
                acq[1] = ALWAYS
        else:
            acq[1], acq[2] = ALWAYS, True  # a helper that writes it out (write_rm_tile)

    def declare(self, b):
        self.decl[-1].append(b)

    def bind(self, b, v, at):
        """Bind the value `v` to binding `b` (new or reassigned)."""
        if b.id in self.s.holders and b.id not in self.s.moved:
            hs = self.s.holders[b.id]
            what = f" ({hs[0].what}, line {hs[0].line})" if hs else ""
            self.err(f"{b.name} is overwritten while it is in flight{what}: wait for it first", at)
        self.s.names[b.id] = b.name
        self.s.moved.pop(b.id, None)
        self.s.dead.pop(b.id, None)
        self.s.holders.pop(b.id, None)
        if v.live:
            self.s.holders[b.id] = v.borrows
            if b.ty in ("Queue", "QueueFpu16", "QueueUnary", "QueueFpu32", "QueueTf32") and not self.reopening:
                self.s.qdepth.setdefault(b.id, []).append(len(self.decl))
        if v.alias:
            self.s.aliases[b.id] = v.alias
        if self.ctl_var:
            self.s.varying.add(b.id)

    def st_args(self, st):
        self.declare(st.b)

    def st_let(self, st):
        v = self.ev(st.x)
        if st.x.kind in ("var", "param"):
            self.consume(st.x, f"moved into {st.bs[0].name}")
        if st.pat == "one":
            b = st.bs[0]
            self.declare(b)
            if self.is_var(st.x):
                self.s.varying.add(b.id)
            self.bind(b, v, st.at)
            self.acq_bind(b, st.x, st.at)
            self.values_bind(b, st.x)
            return
        fresh = getattr(st, "fresh", [True] * len(st.bs))
        for b, f in zip(st.bs, fresh):
            if f:
                self.declare(b)
            alias = v.alias if (st.x.kind == "exchange" and b.ty == "&Slot") else None
            self.bind(b, Val((), alias), st.at)

    def st_assign(self, st):
        v = self.ev(st.x)
        t = st.target
        if t.kind == "var":
            if st.op is None:
                if st.x.kind in ("var", "param"):
                    self.consume(st.x, f"moved into {t.b.name}")
                self.reopening = getattr(st, "reopen", False)  # in place: the outer variable, not a new scope
                if self.reopening:
                    # queues opened (and, as bind checks, drained) in this block are done with
                    stack = self.s.qdepth.get(t.b.id, [])
                    while stack and stack[-1] >= len(self.decl):
                        stack.pop()
                self.bind(t.b, v, st.at)
                self.acq_bind(t.b, st.x, st.at)
                self.reopening = False
            self.rr_assigned(t.b)
            if self.ctl_var or self.is_var(st.x):
                self.s.varying.add(t.b.id)
            return
        p = self.place(t)
        if p:
            self.access(p, "mut", t.at, "an assignment")
        self.ev(t)

    def st_eval(self, st):
        v = self.ev(st.x)
        if v.live or st.x.ty in BORROWERS:
            what = v.borrows[0].what if v.borrows else st.x.ty
            self.err(f"{what} is dropped while in flight: wait for it (`.wait()`) or keep it in a variable", st.x.at)

    def st_check(self, st):
        self.ev(st.x)

    def st_return(self, st):
        if st.x is not None:
            self.ev(st.x)
        live = [(h, bs) for h, bs in self.s.holders.items() if h not in self.s.moved]
        if live:
            h, bs = live[0]
            what = f" ({bs[0].what}, line {bs[0].line})" if bs else ""
            self.err(f"return while {self.s.names.get(h, '?')} is in flight{what}", st.at)
        self.rr_end(st.at)

    def st_break(self, st):
        pass

    def st_continue(self, st):
        pass

    def st_with(self, st):
        """with slot.as_u32_mut() as v: the view holds the slot (no NOC / Tensix use of it) until the
        block ends."""
        self.decl.append([])
        for b, x in st.items:
            self.ev(x)
            mode = "mut"
            if x.kind == "rview":  # a typed view (ext_views.py); of a read-ahead ring's slot: check_rr.py
                p = self.place(x.target) if x.target.kind != "rslot" else None
                mode = "mut" if x.mut else "ref"
            else:
                p = self.place(x.recv) if x.kind == "call" and x.recv is not None else None
            self.declare(b)
            self.bind(b, Val([Borrow(p, mode, st.at.line, "a RISC view")] if p else [], live=True), st.at)
        self.block(st.body)
        for b, x in st.items:
            self.s.holders.pop(b.id, None)
            if x.kind == "rview" and x.target.kind == "rslot":
                self.rr_view_end(x)
        self.end_block(st.at.end_line)

    def st_inline(self, st):
        self.block(st.body)  # emitted on one line; scoping as written

    def st_static_copies(self, st):
        for c in st.copies:
            self.st_block(c)

    def st_block(self, st):
        self.scoped(st.body, st.at.end_line)

    def st_helper(self, st):
        self.helpers[st.name] = st

    def st_if(self, st):
        self.ev(st.cond)
        var = self.is_var(st.cond)
        self.ctl_var += var
        base = self.s
        self.s = base.copy()
        self.scoped(st.then, st.at.end_line)
        a = self.s
        self.s = base.copy()
        if st.orelse:
            if st.elif_:
                self.decl.append([])
                self.st_if(st.orelse[0])
                self.end_block(st.at.end_line)
            else:
                self.scoped(st.orelse, st.at.end_line)
        b = self.s
        self.ctl_var -= var
        self.s = self.merge(a, b, st)

    def merge(self, a, b, st):
        s = a.copy()
        for k, v in b.moved.items():
            s.moved.setdefault(k, v)
        for k in set(a.holders) | set(b.holders):
            ina, inb = k in a.holders and k not in a.moved, k in b.holders and k not in b.moved
            ha, hb = a.holders.get(k, []), b.holders.get(k, [])
            if ina != inb:
                bs = ha or hb
                what = f" ({bs[0].what}, line {bs[0].line})" if bs else ""
                self.err(f"{a.names.get(k, '?')} is in flight after this `if` on one branch only{what}: wait for it "
                         "inside the branch", st.at)
            s.holders[k] = ha + [x for x in hb if x not in ha]
        for k, v in b.dead.items():
            s.dead.setdefault(k, v)
        s.aliases.update(b.aliases)
        s.varying |= b.varying
        s.rounds = a.rounds | b.rounds
        s.acq = {}
        s.vals = a.vals.copy()
        s.vals.join(b.vals)
        lit = self.cond_lit(st.cond)
        for k in set(a.acq) | set(b.acq):  # held on either side; written out only if on both
            # written: on the paths where (path conditions, values.py): the branches of a kernel often
            # correlate (a kernel may write its output slot in a loop under `not restage` and after it under
            # `restage`), so the conditions are kept and matched up
            va, vb = a.acq.get(k), b.acq.get(k)
            w = branch_join(va[1], vb[1], lit) if va and vb else (va or vb)[1]
            s.acq[k] = [(va or vb)[0], w, (va or vb)[2] and (vb or va)[2]]
        self.ext_merge(s, a, b, st.at)
        self.rr_merge(s, a, b)
        return s

    def loop(self, st, kind, cond):
        var = self.is_var(cond)
        self.ctl_var += var
        self.loops.append(kind)
        before = self.s.copy()
        outer = {b.id for blk in self.decl for b in blk}
        self.loop_nodes.append(st)
        self.rr_loop_enter(st)
        for _ in range(4):
            start = self.s.copy()
            self.scoped(st.body, st.at.end_line)
            changed, head = self.ext_loop_head(start, self.s, st)
            if not changed:
                break
            self.s = head
        self.loop_nodes.pop()
        for key, es in before.rings.items():  # a loop may run no iteration
            cur = self.s.rings.setdefault(key, [])
            cur += [e for e in es if e not in cur]
        self.ext_loop_exit(st)
        for bid, (line, how) in self.s.moved.items():
            if bid not in before.moved and bid in outer:
                self.err(f"{self.s.names.get(bid, '?')} is used up inside the loop (line {line}, {how}) and not "
                         "replaced before the next iteration", st.at)
        for bid, bs in self.s.holders.items():
            live_before = bid in before.holders and bid not in before.moved
            if bid not in self.s.moved and not live_before and bid in outer:
                self.err(f"{self.s.names.get(bid, '?')} is still in flight at the end of the loop body "
                         f"({bs[0].what}, line {bs[0].line})", st.at)
        self.s.rounds = self.s.rounds | before.rounds
        self.loops.pop()
        self.ctl_var -= var

    def st_for(self, st):
        self.ev(st.lo)
        self.ev(st.hi)
        self.decl.append([st.b])
        self.loop(st, st.loop, st.hi if st.loop != "units" else None)
        self.decl.pop()

    def st_while(self, st):
        self.ev(st.cond)
        self.loop(st, "loop", st.cond)

    def st_static(self, st):
        for item in st.items:
            self.env.append({n: (x, len(self.env) - 1) for n, x in zip(st.names, item)})
            self.scoped(st.body, st.at.end_line)
            self.env.pop()

    # ---- expressions ----
    def ev(self, e):
        m = getattr(self, "ev_" + e.kind, None)
        if m is not None:
            return m(e)
        for v in e.__dict__.values():
            if hasattr(v, "kind"):
                self.ev(v)
            elif isinstance(v, list):
                for x in v:
                    if hasattr(x, "kind"):
                        self.ev(x)
        return Val()

    def ev_var(self, e):
        self.use_var(e)
        return Val(alias=self.s.aliases.get(e.b.id))

    def ev_param(self, e):
        ex, envi = self.lookup_param(e.name)
        saved = self.env
        self.env = self.env[: envi + 1]
        try:
            return self.ev(ex)
        finally:
            self.env = saved

    def ev_lambda(self, e):
        return self.ev(e.body)

    def holder_of(self, x):
        if x.kind == "var":
            return x.b.id
        if x.kind == "param":
            ex, envi = self.lookup_param(x.name)
            return self.holder_of(ex)
        return None

    def ev_call(self, e):
        self.values_call(e)
        what = f"{e.recv.ty + '.' if e.recv is not None else ''}{e.fn}"
        self.rr_call(e)
        rv = self.ev(e.recv) if e.recv is not None else Val()
        carried = []
        target = None
        if e.recv is not None and e.consumes:
            h = self.holder_of(e.recv)
            if h is not None:
                carried = self.s.holders.pop(h, [])
                self.consume(e.recv, f"by .{e.fn}()")
            else:
                carried = rv.borrows
        elif e.recv is not None and e.recv.ty in BORROWERS:
            target = self.holder_of(e.recv)
        rp = self.place(e.recv) if e.recv is not None else None
        if rp and e.recv.ty == "Slot":
            self.access(rp, "mut" if (e.recv.ty, e.fn) in hal.RECV_MUT else "ref", e.recv.at, what)
        new = []
        for mode, x in e.args:
            if x is None:
                continue
            v = self.ev(x)
            if mode in ("mut", "ref"):
                if x.ty in BORROWERS and mode == "mut":
                    target = self.holder_of(x)
                    continue
                p = self.place(x)
                if p is not None and x.ty in ("Slot", "&mut Slot", "&Slot", "Params", "Plan", "Local", None) \
                        and x.ty not in BORROWERS:
                    self.access(p, mode, x.at, what, carried + new)
                    new.append(Borrow(p, mode, e.at.line, self.describe(e, mode)))
                elif v.alias is not None:
                    new.append(Borrow(v.alias, mode, e.at.line, self.describe(e, mode)))
            elif x.ty in LINEAR or x.ty == "Slot":
                p = self.place(x) if x.ty == "Slot" else None
                if p is not None:
                    self.access(p, "mut", x.at, what, carried + new)  # given up: nothing may still use it
                self.consume(x, f"passed to {what}")
        if (e.recv is not None) and (e.recv.ty, e.fn) in hal.INVALIDATES and rp:
            why = hal.INVALIDATES[(e.recv.ty, e.fn)]
            for bid, owner in list(self.s.aliases.items()):
                if owner == rp:
                    self.s.dead[bid] = (e.at.line, why)
                    del self.s.aliases[bid]
                    acq = self.s.acq.pop(bid, None)
                    if acq is not None and not always(acq[1]):
                        self.err(f"{self.s.names.get(bid, '?')} (acquired at line {acq[0]}) is sent without anything "
                                 "written into it: the ring would write out the slot's stale contents", e.at)
        if e.ty in BORROWERS:
            return Val(carried + new, live=True)
        if target is not None:
            self.s.holders.setdefault(target, []).extend(new)
        alias = rp if e.ty == "&mut Slot" else None
        return Val((), alias)

    def describe(self, e, mode):
        if e.ty == "Pending" or (e.recv is not None and e.recv.ty == "Pending"):
            return "a NOC read" if mode == "mut" else "a NOC write"
        if e.fn in ("eltwise_tile", "pack", "unpack", "unpack_srca_at", "unpack_dst_at", "unpack_bcast_at",
                    "unpack_unit_at", "eltwise", "unpack_operand", "eltwise_at", "addend_at", "product_at"):
            return "a queued pack" if mode == "mut" else "a queued unpack"
        return f"{e.fn}()"

    def ev_struct(self, e):
        for _, x in e.fields:
            self.ev(x)
            if x.kind in ("var", "param"):
                self.consume(x, f"moved into a {e.name}")
        return Val()

    def ev_ring(self, e):
        self.ev(e.txns)
        self.ev(e.slots)
        self.consume(e.txns, "moved into the write ring")
        self.consume(e.slots, "moved into the write ring")
        return Val()

    def ev_group_new(self, e):
        self.ev(e.recv)
        self.ev(e.ret)
        self.consume(e.recv, "owned by the group mailbox")
        self.consume(e.ret, "owned by the group mailbox")
        return Val()

    def ev_split(self, e):
        self.ev(e.txns)
        return Val()

    def ev_hcall(self, e):
        h = self.helpers[e.name]
        self.env.append({p: (a, len(self.env) - 1) for p, a in zip(h.params, e.args)})
        self.decl.append([])
        try:
            self.block(h.body)
            v = self.ev(h.ret) if h.ret is not None else Val()
            self.end_block(h.at.end_line)
        except DslError as err:
            if err.at is not None and err.at.line != e.at.line:
                err.msg += f" [in {e.name}(), called at line {e.at.line}]"
            raise
        finally:
            self.env.pop()
        return v

    def ev_gather(self, e):
        self.ev(e.txn)
        self.consume(e.txn, "passed to gather")
        d = self.place(e.dst)
        if d in self.touched:
            self.err(f"gather: {self.pretty(d)} is used at line {self.touched[d]} before this round, but peers may write "
                     "it as soon as they reach the round: a gather's destination is used only after it", e.at)
        p = self.place(e.src)
        if p:
            self.access(p, "ref", e.src.at, "gather")
        if d:
            self.access(d, "mut", e.dst.at, "gather")
        self.ev(e.part)
        if e.repeat:
            self.ev(e.repeat[0])
            self.ev(e.repeat[1])
        if e.among:
            self.ev(e.among[0])
            self.ev(e.among[1])
        if self.ctl_var:
            self.err("group round under member-dependent control flow: every member must run the same rounds "
                     "(a condition or loop bound here depends on a per-core value)", e.at)
        if any(k != "units" for k in self.loops):
            self.err("group round inside a loop: a round runs once per launch (only the single-trip "
                     "k.units() loop may contain rounds)", e.at)
        new = set()
        for path in self.s.rounds:
            if e.round in path:
                self.err(f"group round {e.round} may run twice on one path (each round has its own counter, which "
                         "reaches the group size once per launch)", e.at)
            new.add(path | {e.round})
        self.s.rounds = new
        return Val((), None)

    def ev_exchange(self, e):
        self.ev(e.txn)
        self.consume(e.txn, "passed to exchange")
        p = self.place(e.src)
        if p:
            self.access(p, "ref", e.src.at, "exchange")
        self.ev(e.record)
        if self.ctl_var:
            self.err("group round under member-dependent control flow: every member must run the same rounds "
                     "(a condition or loop bound here depends on a per-core value)", e.at)
        if any(k != "units" for k in self.loops):
            self.err("group round inside a loop: a round runs once per launch (only the single-trip "
                     "k.units() loop may contain rounds)", e.at)
        new = set()
        for path in self.s.rounds:
            if e.round in path:
                self.err(f"group round {e.round} may run twice on one path (each round has its own counter, which "
                         "reaches the group size once per launch)", e.at)
            new.add(path | {e.round})
        self.s.rounds = new
        return Val((), self.place(e.group))


class _At(At):  # an ir.At (DslError would otherwise wrap it and report line 0)
    def __init__(self, line):
        self.line, self.col, self.end_line, self.end_col = line, 0, line, None


def check(module):
    Checker(module).run()

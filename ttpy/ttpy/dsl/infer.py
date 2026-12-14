# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Ordering inference: lowers the inferred-ordering surface to the explicit IR, which
check.py then verifies independently and the backends emit.

The kernel states intent: NOC transfers (`k.noc.read(src, slot, len)`), Tensix operations
(`unpack`, `rows`, `once`, `pack(slot, fmt)`, `eltwise_tile`), group rounds (`group.exchange(rec)`),
the units loop. This pass decides, statically and per program point:

- **Transaction ids and NOC batches.** A transfer joins the open batch of its loop level (one
  transaction id, one wait for all) or opens a new one with a free id; running out of ids is an
  error. A batch is waited *lazily*: right before the first access that conflicts with a slot it
  holds (a read into a slot conflicts with any use of it; a write from a slot with writes to it), at
  the end of the block that opened it, before a loop whose body conflicts with it, and at the end of
  the kernel.
- **Tensix queues.** The first Tensix operation opens a queue on the drained thread; the queue is
  drained only when something conflicts with what it holds (a RISC view, a NOC transfer or a ring
  send touching a slot it unpacks or packs), when the thread must be drained for configuration, at
  the end of the block that opened it, before a loop whose body would drain it, and at the end.
- **Configuration.** The pack base and format a `pack` needs are tracked; when they differ, the
  write is placed at the last drained point before the queue that packs (lookahead over the
  straight-line run of Tensix operations), not in the middle of the queue.
- **Dst reuse.** An unpack after an SFPU stream or a pack in the same queue gets `sync_dst` first.
- **Group rounds** are numbered in program order; both sides of a branch must run the same number.
- **`prefetch=True`** on a transfer at the top of the units loop issues the first unit's transfer
  early (right after its operands exist, in the setup's batch) and the others in the loop.

Merges: at the end of each branch, batches / the queue still in flight there but not on the other
side are waited / drained; a loop's entry state is made equal to its body's exit state (waits,
drains and configuration hoisted before the loop when needed).
"""

from . import hal
from .front import DslError
from .ir import At, Binding, N  # noqa: F401

QUEUE_TY = {"sfpu": ("Drained", "Queue"), "fpu16": ("DrainedFpu16", "QueueFpu16"),
            "unary": ("DrainedUnary", "QueueUnary"), "fpu32": ("DrainedFpu32", "QueueFpu32"),
            "tf32": ("DrainedTf32", "QueueTf32")}
TENSIX_TY = {"sfpu": "TensixSfpu", "fpu16": "TensixFpu16", "unary": "TensixUnary", "fpu32": "TensixFpu32",
             "tf32": "TensixTf32"}
TENSIX_INIT = {"sfpu": "init_sfpu", "fpu16": "init_fpu", "unary": "init_unary", "fpu32": "init_fpu32",
               "tf32": "init_mm_tf32"}
# the TF32 matmul pipeline's Dst writers (rows 0..63: block 0) and their HAL methods
MM_TF32 = {"mm_zero": "zero_dst", "mm_addend": "addend_at", "mm_product": "product_at"}
# Tensix operations per pipeline (k.sfpu_init / k.unary_init / k.fpu32_init / k.tf32_init)
UNIT_OPS = {"sfpu": ("unpack", "unpack_srca", "unpack_dst", "unpack_bcast", "unpack_operand", "rows", "once", "pack",
                     "set_const"),
            "unary": ("unpack_unit", "rows", "pack"),
            "fpu32": ("eltwise32", "rows", "pack"),
            "tf32": ("mm_zero", "mm_addend", "mm_product", "pack")}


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


def conflicts(holds, accs):
    for p, m in holds:
        for q, n in accs:
            if overlaps(p, q) and (m == "mut" or n == "mut"):
                return True
    return False


class Batch:
    def __init__(self, p, txn, depth, line):
        self.p, self.txn, self.depth, self.line = p, txn, depth, line
        self.holds = []


class State:
    def __init__(self):
        self.batches = []  # open batches
        self.free = []  # free transaction ids (bindings)
        self.q = None  # None: drained; else {"holds", "dirty", "depth"}
        self.base = None  # pack base (place key) when known
        self.fmt = None  # pack format (code) when known
        self.round = 0
        self.named = frozenset()  # named group rounds run on this path (union over merged paths)
        self.rings = {}  # declared rings: place -> in-flight entries (infer_ext.py)
        self.rr = {}  # read-ahead rings: place -> uses in progress (infer_rr.py)

    def copy(self):
        s = State()
        s.batches = []
        for b in self.batches:
            c = Batch(b.p, b.txn, b.depth, b.line)
            c.holds = list(b.holds)
            s.batches.append(c)
        s.free = list(self.free)
        s.q = None if self.q is None else {"holds": list(self.q["holds"]), "dirty": self.q["dirty"], "depth": self.q["depth"],
                                           "id": self.q["id"]}
        s.base, s.fmt, s.round = self.base, self.fmt, self.round
        s.named = self.named
        from .infer_ext import copy_rings

        s.rings = copy_rings(self.rings)
        from .infer_rr import copy_rr

        s.rr = copy_rr(self.rr)
        return s

    def batch(self, p):
        return next((b for b in self.batches if b.p is p), None)


def V(b, at):
    return N("var", at, ty=b.ty, b=b)


def call(at, fn, recv, args, ty=None, consumes=False):
    return N("call", at, ty=ty, fn=fn, recv=recv, args=args, consumes=consumes)


def subst(x, env, tag=False):
    """Copy of IR tree `x` with params replaced per `env` (name -> node; with `tag`, the copy of the
    node remembers the parameter, for macro emission) and bindings renamed (Binding -> Binding)."""
    if isinstance(x, N):
        if x.kind == "param" and x.name in env:
            v = subst(env[x.name], {})
            if tag:
                v._param = x.name
            return v
        if x.kind == "var" and x.b in env and isinstance(env[x.b], N):
            return subst(env[x.b], {})
        y = N.__new__(N)
        y.__dict__.update({k: subst(v, env, tag) for k, v in x.__dict__.items()})
        return y
    if isinstance(x, Binding) and x in env:
        return env[x]
    if isinstance(x, list):
        return [subst(v, env, tag) for v in x]
    if isinstance(x, tuple):
        return tuple(subst(v, env, tag) for v in x)
    return x


ALL_BLOCKS = frozenset(range(8))


UNKNOWN_RW = (frozenset(), ALL_BLOCKS, ALL_BLOCKS, frozenset())  # a stream whose words are not known


def rw_join(a, b):
    """Either of two streams' Dst blocks (read for sure, may read, may write, write for sure); None: no
    stream (NONE)."""
    if a is None or b is None:
        return a if b is None else b
    return (a[0] & b[0], a[1] | b[1], a[2] | b[2], a[3] & b[3])


def walk(x):
    if isinstance(x, N):
        yield x
        for v in x.__dict__.values():
            yield from walk(v)
    elif isinstance(x, (list, tuple)):
        for v in x:
            yield from walk(v)


from .infer_ext import InferExt  # noqa: E402
from .infer_rr import InferRR  # noqa: E402


class Infer(InferExt, InferRR):
    def __init__(self, kernel, lines):
        self.k = kernel
        self.lines = lines
        self.s = State()
        self.depth = 0
        self.n = 0
        self.kind = None  # tensix init kind
        self.out_fmt = None
        self.d = self.q = self.run = self.local = None
        self.aliases = {}  # binding -> place key of a ring slot
        self.acquires = 0
        self.ring = None
        self.group = None
        self.declared = set()
        self.row_streams = set()  # bindings used with rows(): copied to BRISC local RAM
        self.cur_let = None
        self.helpers = {}
        self.qn = 0  # queue identities (each queue opened is a new binding)
        self.stream_masks = {}  # stream bindings -> Dst blocks they may touch
        self.stream_rws = {}  # stream bindings -> Dst blocks (read for sure, may read, may write, write for sure)
        self.meta = {}  # stream catalog masks (set by infer())
        self.ext_init()

    def b(self, name, ty):
        self.n += 1
        return Binding(f"__{name}{self.n}" if name in ("p",) else f"__{name}", ty, False, 0)

    # ---- entry ----
    def run_kernel(self):
        k = self.k
        at = k.at
        for x in walk(k.body):
            if x.kind == "top" and x.op == "rows":
                for y in walk(x.args):
                    if y.kind == "var":
                        self.row_streams.add(y.b)
        body = self.prefetch(k.body)
        txns = [Binding(f"__t{i}", "Txn", False, at.line) for i in range(4)]
        self.s.free = list(txns)
        pre = [N("let", at, bs=txns, pat="array", x=N("split", at, ty="[Txn;4]", txns=N("res", at, ty="Txns", name="txn")))]
        hprog = any(x.kind in ("hprog", "hprog_l1") for x in walk(k.body))
        if self.row_streams or hprog:
            # host programs (k.program): up to 640 words in local RAM
            self.local = Binding("__local", "Local", False, at.line)
            pre.append(N("let", at, bs=[self.local], pat="one", x=N("local_ram", at, ty="Local", n=640 if hprog else 256)))
        out = pre + self.block(body, top=True)
        ret = out.pop() if out and out[-1].kind == "return" else None
        end = _At(k.at.end_line)
        out += self.close_all(end)
        out.append(ret or N("return", end, x=N("lit", end, ty="u32", value=0)))
        k.body = out
        k.inferred = False
        return k

    # ---- prefetch: loop peeling of the first unit's transfers ----
    def prefetch(self, body):
        out = list(body)
        for x in walk(out):
            if x.kind == "units":
                for s in x.body:
                    self.check_prefetch_nested(s, top=True)
            elif x.kind == "noc" and x.prefetch and not getattr(x, "_ok", False):
                raise DslError("prefetch=True is for transfers at the top of the units loop (its first unit is "
                               "issued during the setup, the others in the loop)", x.at)
        idx = next((i for i, st in enumerate(out) if st.kind == "units"), None)
        if idx is None:
            return out
        st = out[idx]
        new_body, hoisted = [], []
        if True:
            for s in st.body:
                pf = self.prefetch_of(s)
                if pf is None:
                    new_body.append(s)
                    continue
                first = st.first
                h = subst(s, {st.b: first})
                if any(x.kind == "var" and x.b is st.b for x in walk(h)):
                    raise DslError("prefetch: the transfer depends on the unit only through its index", s.at)
                if st.shape == "single":
                    cond = N("cmp", s.at, ty="bool", op=">", a=st.count, b=N("lit", s.at, ty="u32", value=0))
                    h = N("if", s.at, cond=cond, then=[h], orelse=[], elif_=False, else_line=None, preopen=True)
                    ne = N("cmp", s.at, ty="bool", op="!=", a=V(st.b, s.at), b=first)
                    new_body.append(N("if", s.at, cond=ne, then=[s], orelse=[], elif_=False, else_line=None))
                hoisted.append(h)
            st.body = new_body
            outer = {b for t in out[:idx] for b in (t.bs if t.kind == "let" else [t.b] if t.kind == "args" else [])}
            for h in hoisted:
                frees = {x.b for x in walk(h) if x.kind == "var"}
                lam = {b for x in walk(h) if x.kind == "lambda" for b in x.params}
                inner = [b for b in frees - lam if b not in outer]
                if inner:
                    raise DslError(f"prefetch: {inner[0].name} is computed inside the units loop, so the first unit's "
                                   "transfer cannot be issued before it (compute it before the loop)", h.at)
                pos = 0
                for j, t in enumerate(out[:idx]):
                    if t.kind in ("let", "args") and any(b in frees for b in (t.bs if t.kind == "let" else [t.b])):
                        pos = j + 1
                line = out[pos - 1].at.end_line if pos > 0 else self.k.at.line
                out.insert(pos, N("inline", _At(line), line=line, body=[h], scoped=False))
                idx += 1
        return out

    def check_prefetch_nested(self, s, top):
        pf = self.prefetch_of(s) if top else None
        if pf is not None:
            pf._ok = True

    def prefetch_of(self, s):
        if s.kind == "eval" and s.x.kind == "noc" and s.x.prefetch:
            return s.x
        if s.kind == "if" and not s.orelse and len(s.then) == 1:
            inner = self.prefetch_of(s.then[0])
            if inner is not None:
                return inner
        return None

    # ---- places and accesses ----
    def place(self, x):
        if x is None:
            return None
        if x.kind == "var":
            if x.b in self.aliases:
                return self.aliases[x.b]
            return f"{x.b.name}#{x.b.id}"
        if x.kind == "field":
            p = self.place(x.base)
            return p and f"{p}.{x.name}"
        if x.kind == "index":
            return self.place(x.base)
        if x.kind == "srange":
            p = self.place(x.slot)
            return p and (f"{p}.@{x.lo}:{x.hi}" if x.hi is not None else p)
        return None

    def accesses(self, st):
        """(place, mode) a statement accesses outside the Tensix queue's own ordering, and whether
        it holds Tensix operations (so queue holds do not conflict with those)."""
        accs, tops = [], []
        for x in walk(st):
            if x.kind == "call":
                if x.recv is not None and x.recv.ty == "Slot":
                    p = self.place(x.recv)
                    if p:
                        accs.append((p, "mut" if (x.recv.ty, x.fn) in hal.RECV_MUT else "ref"))
                for m, a in x.args:
                    if m in ("mut", "ref") and a is not None and a.ty in ("Slot", "Params", "&mut Slot", "&Slot"):
                        p = self.place(a)
                        if p:
                            accs.append((p, m))
                    elif m == "v" and a is not None and a.ty == "Slot":
                        p = self.place(a)  # a slot given up (Table.over): ordered like a write of it
                        if p:
                            accs.append((p, "mut"))
            elif x.kind == "noc":
                for m, a in x.args:
                    if m in ("mut", "ref"):
                        p = self.place(a)
                        if p:
                            accs.append((p, m))
            elif x.kind == "top":
                for m, a in x.args:
                    if m in ("mut", "ref"):
                        p = self.place(a)
                        if p:
                            tops.append((p, m))
            elif x.kind in ("ring_send", "ring_acquire"):
                accs.append((self.place(x.ring), "mut"))
            elif x.kind == "exchange2":
                accs.append((self.place(x.src), "ref"))
            elif x.kind == "gather2":
                accs.append((self.place(x.src), "ref"))
                accs.append((self.place(x.dst), "mut"))
            elif x.kind == "with":
                for _, v in x.items:
                    if v.kind == "rview":  # a typed view: read-only ones conflict only with writers
                        p = self.place(v.target)  # (a read-ahead ring's slot: infer_rr.py)
                        if p:
                            accs.append((p, "mut" if v.mut else "ref"))
                    else:
                        accs.append((self.place(v.recv), "mut"))
            elif x.kind == "local_addr":  # the source of a local copy (read-only from then on: check.py)
                p = self.place(x.slot)
                if p:
                    accs.append((p, "ref"))
        return accs, tops

    # ---- NOC ----
    def alloc(self, at, what):
        if not self.s.free:
            raise DslError(f"{what}: no transaction id left (4 in all; in use: "
                           f"{', '.join(f'a batch from line {b.line}' for b in self.s.batches) or 'ring / group'}); "
                           "wait for something earlier or use fewer concurrent transfers", at)
        return self.s.free.pop(0)

    def wait(self, b, at):
        self.s.batches.remove(b)
        self.s.free.append(b.txn)
        self.s.free.sort(key=lambda t: t.name)
        return [N("assign", at, target=V(b.txn, at), x=call(at, "wait", V(b.p, at), [("noc", None)], "Txn", True), op=None)]

    def open_batch(self, at):
        t = self.alloc(at, "a NOC transfer")
        self.n += 1
        p = Binding(f"__p{self.n}", "Pending", False, at.line)
        b = Batch(p, t, self.depth, at.line)
        self.s.batches.append(b)
        return b, [N("let", at, bs=[p], pat="one",
                     x=call(at, "batch", N("res", at, ty="Noc", name="noc"), [("v", V(t, at))], "Pending"))]

    def noc(self, x, at):
        out = []
        b = next((b for b in reversed(self.s.batches) if b.depth == self.depth), None)
        if b is None:
            b, o = self.open_batch(at)
            out += o
        for m, a in x.args:
            if m in ("mut", "ref"):
                b.holds.append((self.place(a), m))
        args = [(m, a) for m, a in x.args]
        out.append(N("assign", at, target=V(b.p, at), x=call(at, x.op, V(b.p, at), args, "Pending", True), op=None))
        return out


    # ---- Tensix ----
    def drain(self, at):
        if self.s.q is None:
            return []
        self.s.q = None
        self.rr_drained()
        return [N("assign", at, target=V(self.d, at), x=call(at, "wait", V(self.q, at), [], self.d.ty, True), op=None)]

    def open_q(self, at):
        self.qn += 1
        self.s.q = {"holds": [], "dirty": frozenset(), "depth": self.depth, "id": self.qn}
        return [N("assign", at, target=V(self.q, at), x=call(at, "queue", V(self.d, at), [], self.q.ty, True), op=None)]

    def config(self, slot, fmt, at, off=None, pack=None):
        """Writes making the pack base `slot` (at byte offset `off`: a tile of it) / format `fmt`
        current (thread drained)."""
        out = []
        key = self.place(slot)
        fkey = self.fmt_key(fmt)
        if fkey != self.s.fmt:
            out.append(N("eval", at, x=call(at, "set_pack_fmt", V(self.d, at), [("v", fmt)])))
            self.s.fmt = fkey
        if off is not None:
            # a tile of a slot: the base differs per use (no place key matches it later)
            out.append(N("eval", at, x=call(at, "set_l1_base_at", V(self.d, at),
                                            [("v", N("enum", at, ty="L1Base", enum="L1Base", member="Pack")),
                                             ("ref", slot), ("v", off)])))
            self.s.base = ("at", key, id(pack))  # current until that pack is issued
        elif key != self.s.base:
            out.append(N("eval", at, x=call(at, "set_l1_base", V(self.d, at),
                                            [("v", N("enum", at, ty="L1Base", enum="L1Base", member="Pack")), ("ref", slot)])))
            self.s.base = key
        return out

    def fmt_key(self, f):
        if f.kind == "enum":
            return f"{f.enum}::{f.member}"
        if f.kind == "var":
            return f"{f.b.name}#{f.b.id}"
        return repr(f)

    def pack_target(self, st):
        """(slot, fmt) of a pack statement."""
        x = st.x
        slot = x.args[0][1]
        fmt = x.args[1][1] if len(x.args) > 1 else self.out_fmt
        return slot, fmt, getattr(x, "off", None)

    def lookahead_pack(self, rest):
        """The pack ending the straight-line run of Tensix operations starting at `rest`, if any."""
        for st in rest:
            if st.kind == "eval" and st.x.kind == "top":
                if st.x.op == "pack":
                    return st
                continue
            if st.kind in ("if", "for", "while", "static") and self.only_tops(st):
                continue
            return None
        return None

    def only_tops(self, st):
        """Only Tensix operations (no pack) and pure computation: the run of the queue continues."""
        for x in walk(st):
            if x.kind in ("noc", "with", "ring_send", "ring_acquire", "exchange2", "tinit", "return", "units") or \
                    (x.kind == "top" and x.op in ("pack", "eltwise_tile")):
                return False
            if x.kind == "call" and any(m in ("noc", "noc_mut", "txn", "mut") for m, _ in x.args):
                return False
            if x.kind == "call" and x.recv is not None and (x.recv.ty, x.fn) in hal.RECV_MUT:
                return False
        return True

    def top(self, x, at, rest):
        out = []
        if self.kind is None:
            raise DslError(f"{x.op}: no Tensix init before it (k.sfpu_init / k.fpu_init)", at)
        if x.op == "eltwise_tile":
            if self.kind != "fpu16":
                raise DslError("eltwise_tile needs k.fpu_init", at)
            out += self.drain(at)
            args = [(m, a) for m, a in x.args]
            self.qn += 1
            self.s.q = {"holds": [(self.place(a), m) for m, a in x.args if m in ("mut", "ref") and self.place(a)], "dirty": ALL_BLOCKS, "id": self.qn,
                        "depth": self.depth}
            out.append(N("assign", at, target=V(self.q, at), x=call(at, "eltwise_tile", V(self.d, at), args, "QueueFpu16", True), op=None))
            return out
        if self.kind not in UNIT_OPS or x.op not in UNIT_OPS[self.kind]:
            need = [k for k, ops in UNIT_OPS.items() if x.op in ops]
            raise DslError(f"{x.op} needs {' or '.join(f'k.{k}_init' for k in need) or 'another Tensix init'}", at)
        # the pack ending this run decides the configuration: set it at the last drained point
        nxt = N("eval", at, x=x) if x.op == "pack" else self.lookahead_pack(rest)
        if nxt is not None:
            slot, fmt, off = self.pack_target(nxt)
            ready = all(v.b in self.declared or v.b in self.aliases for v in walk(slot) if v.kind == "var")
            if off is not None:
                ready = ready and all(v.b in self.declared for v in walk(off) if v.kind == "var")
            want = self.place(slot) if off is None else ("at", self.place(slot), id(nxt.x))
            need = self.fmt_key(fmt) != self.s.fmt or want != self.s.base
            if need and (ready or x.op == "pack"):
                out += self.drain(at)
                out += self.config(slot, fmt, at, off, nxt.x)
        if self.s.q is not None and self.s.q["depth"] < self.depth and x.op == "pack":
            out += self.drain(at)  # a queue from outside the loop cannot hold a new packed slot per iteration
        if self.s.q is None:
            out += self.open_q(at)
        q = self.s.q
        qv = V(self.q, at)
        if x.op.startswith("unpack") or x.op in MM_TF32:
            # Dst reuse: wait for the SFPU / packer only when they may still use the unpack's block
            blk = x.args[-1][1] if x.args else None
            target = 0 if x.op == "unpack_unit" or x.op in MM_TF32 else \
                int(blk.member[1:]) if blk.kind == "enum" else None
            if q["dirty"] and (target is None or target in q["dirty"]):
                out.append(N("eval", at, x=call(at, "sync_dst", qv, [])))
                q["dirty"] = frozenset()
        args = [(m, a) for m, a in x.args]
        for m, a in args:
            if m in ("mut", "ref") and self.place(a):  # (read-ahead ring slots: infer_rr.py)
                q["holds"].append((self.place(a), m))
        # Pack after unpack with no SFPU work between (a conversion through the packer): the SFPU pipeline's
        # pack waits only for the SFPU, so an SFPU no-op behind a wait for the unpacker / FPU orders it.
        if self.kind == "sfpu":
            if x.op.startswith("unpack"):
                q["unpacked"] = True
            elif x.op in ("rows", "once"):
                q["unpacked"] = False
            elif x.op == "pack" and q.get("unpacked"):
                out.append(N("eval", at, x=call(at, "sfpu_barrier", qv, [])))
                q["unpacked"] = False
        if x.op in ("unpack", "unpack_operand"):
            c = call(at, x.op, None, [("mut", qv)] + args)
        elif x.op in MM_TF32:
            c = call(at, MM_TF32[x.op], qv, args)
        elif x.op == "eltwise32":
            c = call(at, "eltwise_at", qv, args)
            q["dirty"] = q["dirty"] | {0}  # the FPU writes Dst block 0
        elif x.op in ("unpack_srca", "unpack_dst", "unpack_bcast", "unpack_unit"):
            c = call(at, x.op + "_at", qv, args)
        elif x.op in ("rows", "once"):
            c = call(at, "rows_lreg" if len(args) == 3 else x.op, V(self.run, at), [("mut", qv)] + args)
            q["dirty"] = q["dirty"] | self.stream_blocks(x.args[0][1])
            c.dst = (x.op, self.stream_rw(x.args[0][1]))
        elif x.op == "pack" and getattr(x, "off", None) is not None:
            c = call(at, "pack_at", qv, [args[0], ("v", x.off)])
            q["dirty"] = q["dirty"] | {0}
            self.s.base = None  # the next pack into a tile of a slot (this one, next iteration) sets its own base
        elif x.op == "pack":
            c = call(at, "pack", qv, args[:1])
            q["dirty"] = q["dirty"] | {0}  # the packer reads Dst block 0
        elif x.op == "set_const":
            c = call(at, "set_const", call(at, "sfpu", qv, [], "Sfpu"), args)
        else:
            raise DslError(f"internal: top {x.op}", at)
        if x.op == "mm_product":
            c.dst = ("acc", 0)  # Dst block 0 += a @ b
        elif x.op in ("unpack_unit", "eltwise32") or x.op in MM_TF32:
            c.dst = ("unpack", 0)  # a unit into Dst rows 0..63 / the FPU's result: block 0 written
        elif x.op.startswith("unpack"):
            blk = x.args[-1][1]
            c.dst = ("unpack", int(blk.member[1:]) if blk.kind == "enum" else None)
        elif x.op == "pack":
            c.dst = ("pack", 0)
        out.append(N("eval", at, x=c))
        return out

    def tinit(self, x, at):
        if self.kind is not None:
            raise DslError("one Tensix init per kernel", at)
        self.kind = x.unit
        dty, qty = QUEUE_TY[x.unit]
        tt = Binding("__tensix", TENSIX_TY[x.unit], False, at.line)
        self.d = Binding("__d", dty, False, at.line)
        self.q = Binding("__q", qty, False, at.line)
        fn = TENSIX_INIT[x.unit]
        out = [N("let", at, bs=[tt], pat="one", x=call(at, fn, N("res", at, ty="Tensix", name="tensix"), x.args, tt.ty))]
        if x.unit == "unary":
            # BRISC pushes stall on a full Tensix FIFO where the NOC has latency (hardware, ttsim-perf): there a
            # read issued before the init (the first unit's) is still in flight, and the queue needs no
            # throttle points (functional ttsim does not stall pushes)
            first, n = getattr(x, "rr_ids", (4, 0))  # the read-ahead rings' transaction ids (front: ext_rr.py)
            stalls = call(at, "any_outstanding", N("res", at, ty="Noc", name="noc"),
                          [("v", N("lit", at, ty="u32", value=first)), ("v", N("lit", at, ty="u32", value=n))], "bool")
            out.append(N("eval", at, x=call(at, "set_push_backpressure", V(tt, at), [("v", stalls)])))
        out.append(N("let", at, bs=[self.d], pat="one", x=call(at, "drain", V(tt, at), [], dty)))
        self.out_fmt = x.args[-1][1] if x.args else N("enum", at, ty="Fmt", enum="Fmt", member="Fp32")
        self.s.fmt = self.fmt_key(self.out_fmt)
        if x.unit in ("sfpu", "unary", "fpu32"):
            self.run = Binding("__run", "Runner", False, at.line)
            out.append(N("let", at, bs=[self.run], pat="one", x=N("struct", at, ty="Runner", name="Runner",
                                                                   fields=[("last", N("lit", at, value=None))])))
        return out

    # ---- conflicts: wait / drain before a statement ----
    def before(self, st, at):
        out = []
        accs, tops = self.accesses(st)
        x = getattr(st, "x", None)
        overwrite = None  # a statement that only writes a slot: a NOC read into it, a pack into it
        if st.kind == "eval" and x is not None and x.kind == "noc" and x.op in ("read", "read_pieces", "read_range"):
            overwrite = [(self.place(a), "mut") for m, a in x.args if m == "mut"]
        elif st.kind == "eval" and x is not None and x.kind == "top" and x.op == "pack" and getattr(x, "off", None) is None:
            overwrite = [(self.place(x.args[0][1]), "mut")]  # (a pack into one tile writes only part of it)
        for b in list(self.s.batches):
            if conflicts(b.holds, accs + tops):
                # a use of the slot would have waited for the batch already: still held means unused
                dead = [h for h in b.holds if overwrite and h[1] == "mut" and conflicts([h], overwrite)]
                if dead:
                    raise DslError(f"the data read into {dead[0][0].split('#')[0]} by the transfer at line {b.line} is "
                                   "overwritten here before anything uses it", at)
                out += self.wait(b, at)
        if self.s.q is not None and conflicts(self.s.q["holds"], accs):
            out += self.drain(at)
        return out

    def close_all(self, at):
        out = []
        for b in list(self.s.batches):
            out += self.wait(b, at)
        out += self.drain(at)
        if self.ring is not None:
            out.append(N("eval", at, x=call(at, "finish", V(self.ring, at), [("noc", None)])))
            self.ring = None
        out += self.ext_close(at)
        out += self.rr_close(at)
        return out

    # ---- blocks ----
    def block(self, body, top=False, end_line=None):
        out = []
        self.depth += 0
        opened = len(self.s.batches)
        before_ids = {b.p for b in self.s.batches}
        q_before = self.s.q["id"] if self.s.q is not None else None
        for i, st in enumerate(body):
            out += self.stmt(st, body[i + 1:])
        if not top:
            end = _At(end_line or (body[-1].at.end_line if body else 0))
            for b in list(self.s.batches):
                if b.p not in before_ids:
                    out += self.wait(b, end)
            if self.s.q is not None and self.s.q["id"] != q_before:
                out += self.drain(end)  # a queue opened in this block (scoped to the block)
        return out

    def stmt(self, st, rest):
        at = st.at
        k = st.kind
        r = self.rr_stmt(st, rest)
        if r is not None:
            return r
        r = self.ext_stmt(st, rest)
        if r is not None:
            return r
        if k in ("if",):
            return self.st_if(st)
        if k in ("for", "while"):
            return self.st_loop(st)
        if k == "units":
            return self.st_units(st)
        if k == "static":
            return self.st_static(st)
        if k == "inline":
            st.body = self.block_inline(st.body, rest)
            return [st]
        if k == "with":
            return self.st_with(st)
        if k == "helper":
            self.helpers[st.name] = st
            return []
        if k == "eval" and getattr(st, "x", None) is not None and st.x.kind == "hcall":
            return self.inline_helper(st.x, rest)
        if k == "eval" and getattr(st, "x", None) is not None and st.x.kind == "gather2":
            return self.before(st, at) + self.gather(st)
        out = self.before(st, at)
        x = getattr(st, "x", None)
        if k == "eval" and x is not None and x.kind == "noc":
            return out + self.noc(x, at)
        if k == "eval" and x is not None and x.kind == "top":
            return out + self.top(x, at, rest)
        if k == "eval" and x is not None and x.kind == "tinit":
            return out + self.tinit(x, at)
        if k == "eval" and x is not None and x.kind == "ring_send":
            out += self.drain_if_holds(self.place(x.ring), at)
            ring = x.ring
            out.append(N("eval", at, x=call(at, "send", ring, [("noc_mut", None)] + x.args)))
            return out
        if k == "eval" and x is not None and x.kind == "call" and any(m == "txn" for m, _ in x.args):
            t = self.alloc(at, x.fn)
            x.args = [("v", V(t, at)) if m == "txn" else (m, a) for m, a in x.args]
            self.s.free.insert(0, t)
            self.s.free.sort(key=lambda t: t.name)
            return out + [N("assign", at, target=V(t, at), x=x, op=None)]
        if k == "return":
            return out + self.close_all(at) + [st]
        if k == "let":
            return out + self.st_let(st)
        if k == "args":
            self.declared.add(st.b)
            return out + [st]
        return out + [self.lower_expr_stmt(st)]

    def block_inline(self, body, rest):
        out = []
        for i, st in enumerate(body):
            out += self.stmt(st, body[i + 1:] + list(rest))
        return out

    def inline_helper(self, x, rest):
        """A helper call: its body inlined in place (no block, no state boundary: what it leaves in
        flight stays in flight), its locals renamed fresh, emitted on the call's line."""
        h = self.helpers.get(x.name)
        if h is None:
            raise DslError(f"helper {x.name} is not defined before this call", x.at)
        if h.ret is not None:
            raise DslError(f"helper {x.name} returns a value: helpers with inferred ordering are statements", x.at)
        env = dict(zip(h.params, x.args))
        for y in walk(h.body):
            if y.kind == "let":
                for b in y.bs:
                    self.n += 1
                    env[b] = Binding(f"{b.name}_{x.name}{self.n}", b.ty, b.var, b.line)
                    env[b].__dict__.update({k: v for k, v in b.__dict__.items() if k not in ("id", "name")})
            elif y.kind in ("for",):
                self.n += 1
                env[y.b] = Binding(f"{y.b.name}_{x.name}{self.n}", y.b.ty, y.b.var, y.b.line)
        for y in walk(h.body):
            if y.kind == "lambda":
                for b in y.params:
                    self.n += 1
                    env[b] = Binding(f"{b.name}_{self.n}", b.ty, b.var, b.line)
        body = subst(h.body, env)
        lowered = self.block_inline(body, rest)
        return [N("inline", x.at, line=x.at.line, body=lowered, scoped=False, outline=getattr(h, "outline", False))]

    def drain_if_holds(self, place, at):
        if self.s.q is not None and conflicts(self.s.q["holds"], [(place, "mut")]):
            return self.drain(at)
        return []

    def lower_expr_stmt(self, st):
        st.x = self.lower_x(st.x, st.at) if getattr(st, "x", None) is not None else None
        return st

    def stream_blocks(self, s):
        """Dst blocks an SFPU stream value may read or write (all, when unknown)."""
        if s is None:
            return ALL_BLOCKS
        if s.kind == "var":
            return self.stream_masks.get(s.b, ALL_BLOCKS)
        if s.kind == "ifx":
            return self.stream_blocks(s.a) | self.stream_blocks(s.b)
        if s.kind == "lreg" and s.name == "NONE":
            return frozenset()
        return self.stream_mask_of(s)

    def stream_mask_of(self, x):
        """Mask of a stream expression from the catalog of stream words (streams.X, streams.X[i])."""
        meta = self.meta
        if x.kind == "stream":
            v = meta.get(x.name)
            if v is None:
                return ALL_BLOCKS
            return frozenset().union(*v) if isinstance(v, list) else v
        if x.kind == "index" and x.base.kind == "stream":
            v = meta.get(x.base.name)
            if not isinstance(v, list):
                return ALL_BLOCKS
            if x.idx.kind == "lit":
                return v[x.idx.value] if x.idx.value < len(v) else ALL_BLOCKS
            return frozenset().union(*v)
        if x.kind == "ifx":
            return self.stream_mask_of(x.a) | self.stream_mask_of(x.b)
        if x.kind == "lreg" and x.name == "NONE":
            return frozenset()
        return ALL_BLOCKS

    # ---- Dst values (check_values.py): the blocks a Tensix operation reads and writes ----
    def stream_rw(self, s):
        """The Dst blocks an SFPU stream value (one of several streams, or a table entry not known
        statically) reads for sure, may read, may write, writes for sure; None for NONE."""
        if s is None:
            return UNKNOWN_RW
        if s.kind == "var":
            return self.stream_rws.get(s.b, UNKNOWN_RW)
        if s.kind == "ifx":
            return rw_join(self.stream_rw(s.a), self.stream_rw(s.b))
        if s.kind == "lreg" and s.name == "NONE":
            return None
        return self.stream_rw_of(s)

    def stream_rw_of(self, x):
        """stream_rw of a stream expression from the catalog of stream words."""
        def one(v):
            if not hasattr(v, "reads"):
                return UNKNOWN_RW
            return (v.reads, v.reads, v.writes, v.writes)

        meta = self.meta
        if x.kind == "stream":
            v = meta.get(x.name)
            if isinstance(v, list):
                out = None
                for m in v:
                    out = rw_join(out, one(m))
                return out
            return one(v)
        if x.kind == "index" and x.base.kind == "stream":
            v = meta.get(x.base.name)
            if not isinstance(v, list):
                return one(None)
            if x.idx.kind == "lit":
                return one(v[x.idx.value] if x.idx.value < len(v) else None)
            out = None
            for m in v:
                out = rw_join(out, one(m))
            return out
        if x.kind == "ifx":
            return rw_join(self.stream_rw_of(x.a), self.stream_rw_of(x.b))
        if x.kind == "lreg" and x.name == "NONE":
            return None
        return one(None)

    def lower_x(self, x, at):
        if x.kind == "hprog":
            return call(at, "host_stream", None, [("mut", V(self.local, at)), ("mut", x.spill), ("ref", x.pro),
                                                  ("ref", x.body)], "S")
        if x.kind == "hprog_l1":
            return call(at, "host_stream_l1", None, [("mut", V(self.local, at)), ("mut", x.spill), ("ref", x.slot),
                                                     ("v", x.npro), ("v", x.n)], "S")
        if x.kind == "stream_decl":
            if self.cur_let is not None:
                self.stream_masks[self.cur_let] = self.stream_masks.get(self.cur_let, frozenset()) | self.stream_mask_of(x.x)
                self.stream_rws[self.cur_let] = rw_join(self.stream_rws.get(self.cur_let), self.stream_rw_of(x.x))
            row = self.cur_let in self.row_streams
            if row:
                return call(at, "add", V(self.local, at), [("ref", x.x)], "S")
            return call(at, "rodata", None, [("ref", x.x)], "S")
        if x.kind == "ifx":
            x.a, x.b = self.lower_x(x.a, at), self.lower_x(x.b, at)
            if self.cur_let is not None and x.a.kind != "call" and x.b.kind != "call":
                pass
        return x

    def st_let(self, st):
        x = st.x
        at = st.at
        for b in st.bs:
            self.declared.add(b)
        if x.kind == "ring_new":
            ts = [self.alloc(at, "a write ring"), self.alloc(at, "a write ring")]
            self.ring = st.bs[0]
            st.x = N("ring", at, ty="Ring", txns=N("array", at, ty="[Txn;2]", elts=[V(t, at) for t in ts]),
                     slots=N("array", at, ty="[Slot;2]", elts=x.slots))
            return [st]
        if x.kind == "ring_acquire":
            self.acquires += 1
            self.aliases[st.bs[0]] = f"{self.place(x.ring)}.slot{self.acquires}"
            st.x = call(at, "acquire", x.ring, [("noc", None)], "&mut Slot")
            st.bs[0].ty = "&mut Slot"
            return [st]
        if x.kind == "group_new":
            self.group = st.bs[0]
            return [st]
        if x.kind == "exchange2":
            return self.exchange(st)
        if x.kind == "gather2":
            return self.gather(st)
        if x.kind == "tinit":
            raise DslError("k.sfpu_init / k.fpu_init is a statement", at)
        self.cur_let = st.bs[0] if len(st.bs) == 1 else None
        st.x = self.lower_x(x, at)
        self.cur_let = None
        return [st]

    def exchange(self, st):
        x, at = st.x, st.at
        g = self.group
        if g is None:
            raise DslError("exchange: no group (k.group(...) in the grouped shape)", at)
        src = x.src
        size = getattr(src.b, "size", None) if src.kind == "var" else None
        info = self.group_info
        sx = getattr(x, "size", None)  # exchange(..., size=n): a run-time record size
        if sx is not None:
            size = None
        elif size is None:
            raise DslError("exchange: the record slot needs a constant size (l1.take(<const>)), or give its bytes "
                           "(exchange(rec, size=n))", x.src.at)
        if size is not None and not isinstance(info["round_bytes"], int):
            raise DslError("exchange: a constant record size with a run-time round_bytes: give it as size=", x.src.at)
        if size is not None and (size % 16 or size * info["max_members"] > info["round_bytes"]):
            raise DslError(f"exchange: a {size}-byte record per member x {info['max_members']} members does not fit a "
                           f"round of {info['round_bytes']} bytes (records are 16-byte multiples)", x.src.at)
        if x.round_expr is not None:
            # named rounds: a fixed index; at most once on every path
            rname = x.round_expr.value if x.round_expr.kind == "lit" else None
            if rname not in x.names:
                raise DslError(f"group round: {rname!r} is not one of the group's rounds {x.names}", at)
            r = x.names.index(rname)
            if rname in self.s.named:
                raise DslError(f"group round {rname!r} may run twice on one path (each round has its own flags, "
                               "which every member raises once per launch)", at)
            self.s.named = self.s.named | {rname}
        else:
            r = self.s.round
            if r >= info["rounds"]:
                raise DslError(f"group round {r} but the launch arguments have flags for {info['rounds']} rounds", at)
            self.s.round += 1
        t = self.alloc(at, "a group round")
        self.s.free.insert(0, t)
        self.s.free.sort(key=lambda t: t.name)
        args = info["args"]
        me = N("arg", at, ty="u32", var=True, base=N("var", at, ty="Args", b=args), field="me", akind="u32", count=None)
        sz = N("lit", at, ty="u32", value=size) if size is not None else \
            N("checked16", at, ty="u32", n=sx)  # a 16-byte multiple (checked); the mailbox checks it fits the round
        rec = N("tuple", at, ty=("u32", "u32", "u32"), elts=[N("lit", at, ty="u32", value=0),
                                                            N("bin", at, ty="u32", var=True, op="*", a=me, b=sz),
                                                            sz])
        ex = N("exchange", at, ty=("Txn", "&Slot", "u32"), group=V(g, at), txn=V(t, at), src=src, round=r, record=rec,
               to=getattr(x, "to", None), scatter=getattr(x, "scatter", None), me=me, size=size if size is not None else sz)
        bs = [t] + list(st.bs)
        for b in st.bs:
            self.declared.add(b)
        return [N("let", at, bs=bs, pat="tuple", x=ex, fresh=[False] + [True] * len(st.bs))]

    def gather(self, st):
        x, at = st.x, st.at
        g = self.group
        if g is None:
            raise DslError("gather: no group (k.group(...) in the grouped shape)", at)
        rname = x.round_expr.value
        r = x.names.index(rname)
        if rname in self.s.named:
            raise DslError(f"group round {rname!r} may run twice on one path (each round has its own flags, "
                           "which every member raises once per launch)", at)
        self.s.named = self.s.named | {rname}
        t = self.alloc(at, "a group round")
        self.s.free.insert(0, t)
        self.s.free.sort(key=lambda t: t.name)
        me = N("arg", at, ty="u32", var=True, base=N("var", at, ty="Args", b=self.group_info["args"]), field="me",
               akind="u32", count=None)
        ga = N("gather", at, ty=("Txn",), group=V(g, at), txn=V(t, at), src=x.src, dst=x.dst, part=x.part, round=r,
               repeat=x.repeat, among=x.among, me=me)
        return [N("let", at, bs=[t], pat="tuple", x=ga, fresh=[False])]

    # ---- compound statements ----
    def st_if(self, st):
        at = st.at
        # only the condition's conflicts here: the branches handle theirs (a drain on one side does not
        # stop the queue on the other, see the merge)
        out = self.before(N("eval", at, x=st.cond), at)
        if getattr(st, "preopen", False) and not any(b.depth == self.depth for b in self.s.batches):
            _, o = self.open_batch(at)
            out += o
        base = self.s
        self.s = base.copy()
        then_line = st.then[-1].at.end_line if st.then else at.line
        then = self.block(st.then, end_line=then_line)
        s1 = self.s
        self.s = base.copy()
        orelse = self.block(st.orelse, end_line=at.end_line) if st.orelse else []
        s2 = self.s
        # equalize: in flight on one side only -> wait / drain at the end of that side
        then_end, else_end = _At(then_line), _At(at.end_line)
        for b in list(s1.batches):
            if s2.batch(b.p) is None:
                self.s = s1
                then += self.wait(b, then_end)
        for b in list(s2.batches):
            if s1.batch(b.p) is None:
                self.s = s2
                orelse += self.wait(b, else_end)
        if (s1.q is None) != (s2.q is None):
            # in flight on one side only: drain at the end of that side (a queue is scoped to its
            # block: it cannot be re-opened into the variable of the other side)
            self.s = s1 if s1.q is not None else s2
            if s1.q is not None:
                then += self.drain(then_end)
            else:
                orelse += self.drain(else_end)
        if s1.round != s2.round:
            raise DslError(f"the two sides of this `if` run different numbers of group rounds ({s1.round - base.round} and "
                           f"{s2.round - base.round}): the round numbers after it would depend on the path", at)
        m = s1.copy()
        for b in m.batches:
            o = s2.batch(b.p)
            b.holds += [h for h in o.holds if h not in b.holds]
        if m.q is not None:
            m.q["holds"] += [h for h in s2.q["holds"] if h not in m.q["holds"]]
            m.q["dirty"] = m.q["dirty"] | s2.q["dirty"]
        m.named = s1.named | s2.named
        self.ring_merge(m, s1, s2)
        self.rr_merge(m, s1, s2)
        m.base = s1.base if s1.base == s2.base else None
        m.fmt = s1.fmt if s1.fmt == s2.fmt else None
        self.s = m
        st.then, st.orelse = then, orelse
        st.then_line = then_line
        if not orelse:
            st.else_line = None
        if st.elif_ and not (len(orelse) == 1 and orelse[0].kind == "if"):
            st.elif_ = False
        return out + [st]

    def before_compound(self, st):
        """Before a compound statement: wait / drain what its contents conflict with (they cannot
        consume an outer batch / queue only on some paths)."""
        return self.before(st, st.at)

    def st_loop(self, st):
        at = st.at
        out = []
        if getattr(st, "b", None) is not None:
            self.declared.add(st.b)  # the loop variable (a pack offset may use it)
        orig = subst(st.body, {})  # lowering rewrites nodes: every attempt starts from a fresh copy
        self.rr_loop_enter(st)
        for _ in range(6):
            pre = self.before_compound_loop(st)
            out += pre
            entry = self.s.copy()
            self.depth += 1
            self.loop_stack.append(st)
            self.ring_loop_enter()
            body = self.block(subst(orig, {}), end_line=at.end_line)
            causes = self.ring_loop_leave()
            self.loop_stack.pop()
            self.depth -= 1
            exit_ = self.s
            ring_waits, ring_new = self.ring_loop_diff(entry, exit_, st, causes)
            rr_head = self.rr_loop_diff(entry, exit_, st)
            retry = []
            for b in entry.batches:
                if exit_.batch(b.p) is None:
                    retry.append(("wait", b))
            if entry.q is not None and exit_.q is None:
                retry.append(("drain", None))
            cfg = []
            # unknown (None) at the loop head covers any exit value
            if entry.fmt is not None and entry.fmt != exit_.fmt:
                cfg.append("fmt")
            elif entry.fmt is None and exit_.fmt is not None and (entry.q is None or exit_.q is None) and \
                    self.invariant_fmt(exit_.fmt, st) and exit_.fmt in self.fmt_nodes:
                cfg.append("fmt")  # unknown at the head, one format at the end: set once before the loop
            if entry.base is not None and entry.base != exit_.base:
                cfg.append("base")
            dirty_diff = entry.q is not None and exit_.q is not None and not (exit_.q["dirty"] <= entry.q["dirty"])
            # holds an outer queue / batch gains in the body are held at the next iteration's start
            holds_diff = []
            if entry.q is not None and exit_.q is not None:
                new = [h for h in exit_.q["holds"] if h not in entry.q["holds"]]
                if new:
                    holds_diff.append((None, new))
            for b in entry.batches:
                eb = exit_.batch(b.p)
                if eb is not None:
                    new = [h for h in eb.holds if h not in b.holds]
                    if new:
                        holds_diff.append((b.p, new))
            if not retry and not cfg and not dirty_diff and not holds_diff and not ring_waits and not ring_new and \
                    rr_head is None:
                st.body = body
                self.s = entry
                self.ring_loop_exit(st)
                self.rr_loop_exit(st)
                return out + [st]
            self.s = entry
            if rr_head is not None:
                self.s.rr = rr_head
            out += self.ring_loop_apply(ring_waits, ring_new, at)
            for kind, b in retry:
                if kind == "wait":
                    out += self.wait(self.s.batch(b.p), at)
                else:
                    out += self.drain(at)
            if dirty_diff:
                self.s.q["dirty"] = self.s.q["dirty"] | exit_.q["dirty"]
            for p, new in holds_diff:
                if p is None:
                    if self.s.q is not None:
                        self.s.q["holds"] += new
                else:
                    sb = self.s.batch(p)
                    if sb is not None:
                        sb.holds += new
            if cfg:
                if "fmt" in cfg:
                    # a loop-invariant format the body leaves: set before the loop when drained
                    if self.s.q is None and exit_.fmt is not None and self.invariant_fmt(exit_.fmt, st):
                        out += self.config_fmt_key(exit_.fmt, at)
                    else:
                        self.s.fmt = None
                if "base" in cfg:
                    self.s.base = None
        raise DslError("internal: loop state did not converge", at)

    def invariant_fmt(self, key, st):
        assigned = {x.target.b for x in walk(st.body) if x.kind == "assign" and x.target.kind == "var"} | \
                   {b for x in walk(st.body) if x.kind == "let" for b in x.bs}
        return not any(f"{b.name}#{b.id}" == key for b in assigned)

    def config_fmt_key(self, key, at):
        f = self.fmt_nodes.get(key)
        if f is None:
            self.s.fmt = None
            return []
        self.s.fmt = key
        return [N("eval", at, x=call(at, "set_pack_fmt", V(self.d, at), [("v", f)]))]

    def before_compound_loop(self, st):
        return self.before(st, st.at)

    def st_units(self, st):
        at = st.at
        if st.shape in ("grouped", "mesh"):
            # exactly one unit: a one-trip loop (so `continue` / `break` keep their meaning)
            one = N("bin", at, ty="u32", op="+", a=st.first, b=N("lit", at, ty="u32", value=1))
            loop = N("for", at, b=st.b, lo=st.first, hi=one, body=st.body, loop="units", count=None, group=None)
            self.declared.add(st.b)
            return self.st_loop(loop)
        loop = N("for", at, b=st.b, lo=st.first, hi=N("bin", at, ty="u32", op="+", a=st.first, b=st.count),
                 body=st.body, loop="range", count=None, group=None)
        self.declared.add(st.b)
        return self.st_loop(loop)

    def st_static(self, st):
        at = st.at
        copies = []
        for item in st.items:
            env = {n: x for n, x in zip(st.names, item)}
            body = subst(st.body, env, tag=True)
            lowered = self.block(body, end_line=at.end_line)
            copies.append(N("block", at, body=lowered))
        return [N("static_copies", at, names=st.names, items=st.items, copies=copies)]

    def st_with(self, st):
        out = self.before(st, st.at)
        for b, _ in st.items:
            self.declared.add(b)
        st.body = self.block(st.body, end_line=st.at.end_line)
        return out + [st]


class _At(At):
    def __init__(self, line):
        self.line, self.col, self.end_line, self.end_col = line, 0, line, None


def infer(module, lines, group_info=None, stream_meta=None):
    k = module.kernel
    inf = Infer(k, lines)
    inf.group_info = group_info
    inf.meta = dict(stream_meta or {})
    inf.fmt_nodes = {}
    for x in walk(k.body):
        if x.kind in ("enum", "var") and x.ty == "Fmt":
            inf.fmt_nodes[inf.fmt_key(x)] = x
    inf.run_kernel()
    return module

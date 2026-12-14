# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Instruction-level checks of DSL library modules (`@tensix` functions, tlib.py).

An abstract interpreter runs every exported function of a library (and its init) from the engine's
declared state, inlining the helpers it calls (with their argument values, so instruction fields
are known), unrolling small constant loops and running other loops twice (loop-carried hazards),
merging branches conservatively. It models the Tensix as the units BRISC's thread feeds: Unpacker 0
and 1, the Matrix Unit (FPU), the Vector Unit (SFPU), the Packer, the Scalar Unit (THCON), the
Configuration and Sync units, and BRISC itself. Instructions issue in order and run concurrently;
`STALLWAIT(B, C)` blocks the thread at the first B instruction until the C units finished what was
issued before it (and, transitively, what those waited for); the `wait(mask)` handshake makes BRISC
wait the same way; SrcA / SrcB banks hand over through their valid bits. Rejected, at the line:

- **Dst:** a unit reading Dst while another unit's write may still be in flight, or writing it while
  another unit may still read it (no STALLWAIT / wait orders them).
- **SrcA / SrcB:** an FPU instruction that takes or releases a bank no unpack filled (it would wait
  forever), a third unpack into the two banks before the FPU released one, banks left valid at the
  end of a function, paths that leave different numbers of banks.
- **LRegs:** a read of an LReg nothing wrote (fixed constants 8, 9, 10, 15 and the programmable
  11..14 excepted), a body reading an LReg its contract (`lregs_in`) does not list, a `preserve`d
  LReg changed, a body called with SFPU condition codes enabled or with constant registers other
  than its `constants`, condition codes left enabled; an SFPU instruction reading an LReg the
  previous SFPU instruction writes a cycle late (an SFPMAD-family result) in a way Blackhole's stall
  logic misses (SFPMAD.md: the compiler's gap is missing, e.g. between two fragments); with the lane
  configuration's ENABLE_DEST_INDEX on, swaps move LRegs 4..7 too.
- **Configuration:** a BRISC configuration write (`cfg`, `set_base`) while a unit that reads that
  register may still be running; an unpack whose mode (to SrcA / to Dst) or source base is unknown.
- **BRISC memory ordering:** BRISC loading L1 bytes a pack or a NOC transfer wrote, after it learnt
  they landed, with no `fence()` since; a unit or a NOC transfer reading (or overwriting) bytes BRISC
  stored with no `fence()` in between (its stores may still be draining). Inferred like the waits.
- **Ring slots:** a ring slot taken and not released before the ring finishes.
- **Dead configuration:** a configuration register, L1 base or address counter (`cfg`,
  `set_base`, SETADC / SETADCXX) written again before any instruction of a unit that reads it ran:
  the first write had no effect (an operation reordered past its use, e.g. a counter set after the
  unpack meant to use it).
- **Values (values.py, shared with the kernel checker):** Dst is scratch: a read of Dst nothing in
  the function wrote, or a Dst write nothing reads before the function returns (a pack moved before
  the SFPU work producing its rows); rows are not tracked, so a write is dead only when no read
  follows it at all. The bytes of `Scratch` slot parameters (tlib: SlotMut whose contents are
  undefined on entry and dead on return) hold definitions over byte ranges (value ranges of the
  offsets and lengths: `min`, loop bounds, call arguments): a read no definition overlaps, a write
  certainly covering an unread definition, a definition unread at the return. Address counters: a
  SETADC* value incremented (INCADC*) before any instruction of its unit used it. SrcA / SrcB: a
  bank released (CLEARDVALID) before any FPU instruction read it.
- **Replay:** `play` of a body the buffer does not hold (never recorded, or overwritten since), a
  recording that is not straight-line Tensix instructions or does not fit the buffer.
- **L1:** BRISC reading a slot a pack may still write, writing one an unpack or pack may still use,
  Tensix or BRISC touching a slot a library NOC transfer is still using, a NOC transfer into a slot
  the Tensix may still read, a transaction id reused while in flight, a ring slot used after release.
- **Engine state:** at the end of every exported function the Tensix data units are idle (BRISC
  waited for them), no NOC transfer is in flight, and the engine's declared state (SFPU constant
  registers, control word, replay bodies) holds again; the init establishes it.

**Synchronization is inferred** (`check_lib`), as the SFPU compiler inserts its gaps: a hazard
whose fix is a wait is not an error but a place to put one. A unit reaching Dst (or THCON an L1
base register) while another unit's access may still be in flight gets `STALLWAIT(its block bit,
the other unit's condition bit)`; BRISC touching L1 a unit may still use, releasing a ring slot an
unpacker may still read, or returning with Tensix work in flight gets `wait(mask)`. The wait goes
right before the statement holding the hazard, in the innermost function that is not an SFPU
fragment, hoisted out of the loops that issue none of the waited-for units' instructions (so it runs
once, not per trip); the checker then runs again from scratch until nothing is missing. Hand-written
`stallwait` / `wait` remain as an escape hatch for orderings the model does not cover, and are
checked like everything else. `NO_INFER` turns the inference off.
"""

import os

from ..sfpu import asm as sfpu_asm, isa as sfpu_isa
from .front import DslError
from .ir import At, N
from .values import Values

U0, U1, FPU, SFPU, PACK, THCON, CFGU, SYNC, RISC = "unpacker 0", "unpacker 1", "FPU", "SFPU", "packer", \
    "THCON", "config unit", "sync unit", "BRISC"
DATA = (U0, U1, FPU, SFPU, PACK)
TENSIX = (U0, U1, FPU, SFPU, PACK, THCON, CFGU, SYNC)
# STALLWAIT block mask bits (B0..B8) and condition bits (C0..C12), Blackhole
BLOCK = {0: (THCON, PACK, U0, U1), 2: (PACK,), 3: (U0, U1), 5: (THCON,), 6: (FPU,), 7: (CFGU,), 8: (SFPU,)}
COND = {0: THCON, 1: U0, 2: U1, 3: PACK, 4: FPU, 11: SFPU, 12: CFGU}
WAIT_NAME = {U0: "WAIT_UNPACK0", U1: "WAIT_UNPACK1", PACK: "WAIT_PACK", FPU: "WAIT_FPU", SFPU: "WAIT_SFPU", THCON: "THCON"}
STALL_NAME = {SFPU: "STALL_SFPU", PACK: "STALL_PACK", THCON: "STALL_THCON", FPU: "STALL_MATH", U0: "STALL_UNPACK",
              U1: "STALL_UNPACK", CFGU: "STALL_CFG"}
# BRISC configuration writes: register -> units reading it (unlisted registers: every data unit)
CFG_UNITS = {1: (FPU, SFPU, PACK), 12: (PACK,), 18: (PACK,), 64: (U0,), 65: (U0,), 68: (U0,), 69: (PACK,),
             70: (PACK,), 71: (PACK,), 72: (U0,), 73: (U0,), 76: (U0,), 86: (U0,), 112: (U1,), 113: (U1,),
             120: (U1,), 121: (U1,), 124: (U1,)}
BASE_REG = {69: PACK, 76: U0, 124: U1}
FIXED_LREGS = (8, 9, 10, 15)
CONST_LREGS = (11, 12, 13, 14)
REPLAY_SIZE = 32
UNROLL = 16
# the STALLWAIT block bit and condition bit of each unit
STALL_BIT = {SFPU: 8, PACK: 2, THCON: 5, FPU: 6, U0: 3, U1: 3, CFGU: 7}
COND_BIT = {u: c for c, u in COND.items()}
NO_INFER = False
INFER_LIMIT = 400


class NeedSync(Exception):
    """A hazard a wait fixes: ("stallwait", block bit, condition mask) or ("wait", mask), and where."""

    def __init__(self, fix, place, msg, at):
        super().__init__(msg)
        self.fix, self.place, self.msg, self.at = fix, place, msg, at

# address counter instructions: name -> ((channel, dimension) of fields 1..4, sets (else increments));
# dimensions X Y Z W = 0..3; a set's bit mask has bit 2 * channel + (dimension & 1)
ADC_FIELDS = {"setadcxy": (((1, 1), (1, 0), (0, 1), (0, 0)), True), "setadczw": (((1, 3), (1, 2), (0, 3), (0, 2)), True),
              "incadcxy": (((1, 1), (1, 0), (0, 1), (0, 0)), False), "incadczw": (((1, 3), (1, 2), (0, 3), (0, 2)), False)}
CFG_ONLY = {"setadc", "setadcxx", "setadcxy", "setadczw", "incadczw", "incadcxy", "addrcrxy", "addrcrzw", "setrwc",
            "incrwc", "setc16", "nop", "dmanop"}
FPU_INSNS = {"mvmul", "mova2d", "movb2d", "zeroacc", "zerosrc", "cleardvalid", "elwadd", "elwsub", "elwmul", "gmpool",
             "gapool", "transpsrcb"}
SFPU_RW = {  # name: (read field indices, write field indices)
    "sfpmad": ((0, 1, 2), (3,)), "sfpmul": ((0, 1, 2), (3,)), "sfpadd": ((0, 1, 2), (3,)),
    "sfpaddi": ((1,), (1,)), "sfpmuli": ((1,), (1,)), "sfpmov": ((1,), (2,)), "sfpswap": ((1, 2), (1, 2)),
    "sfpshft2": ((1,), (2,)), "sfparecip": ((1,), (2,)), "sfp_stoch_rnd": ((3,), (4,)),
}


class Frame:
    """An inlined call with an LReg contract."""

    def __init__(self, fn, ins):
        self.fn, self.ins, self.written = fn, set(ins), set()


class S:
    """Abstract machine state on one path."""

    def __init__(self):
        self.issued = {u: 0 for u in TENSIX}
        self.line = {u: 0 for u in TENSIX}
        self.vc = {u: {} for u in TENSIX + (RISC,)}
        self.start = {u: {} for u in TENSIX}
        self.pend = []  # (block units, {w: seq}, {w: start snapshot}, line)
        self.dst_w, self.dst_r = {}, {}
        self.src = {"A": [], "B": []}  # outstanding valid banks: (seq, line, start snapshot)
        self.lreg = [None] * 16  # None undefined, else (version, constant or None)
        for r in FIXED_LREGS:
            self.lreg[r] = (0, None)
        self.cc = False
        self.ctrl = None
        self.mad = None  # (LReg written a cycle late by the last SFPU instruction | "any", line)
        self.cfgv = {}
        self.base = {}  # unit -> slot key
        self.l1 = {}  # slot key -> {(r|w, unit, lo, hi): (seq, line)}: Tensix accesses by byte range
        self.noc = {}  # id -> [(slot key, "read" | "write", line, lo, hi)]
        self.replays = {}  # slot -> (body name, count, arg values)
        self.env = {}
        self.released = set()  # ring slot keys handed back
        self.u0dst = None  # unpacker 0 writes Dst (True) or SrcA (False), from configuration register 72
        self.wrcfg = None  # (unit, line) of a WRCFG (set_base_pipelined) no instruction followed yet
        self.unread = {}  # configuration key -> (line, units reading it): written, not used yet
        self.fresh = []  # (slot key, lo, hi, line, ("pack", seq) | ("noc", id)): L1 bytes no fence() followed
        self.stores = []  # (slot key, lo, hi, line): BRISC stores no fence() followed
        self.taken = []  # ring slots taken, not released
        self.srcread = set()  # SrcA / SrcB banks (the seq of their unpack) an FPU instruction read
        self.vals = Values()  # value definitions of scratch places (values.py): Dst, Scratch slots' bytes
        self.rng = {}  # binding id -> (lo, hi) bounds of an unknown integer (hi None: unbounded)
        self.brng = {}  # unit -> (lo, hi) the L1 bytes its base covers (values.py ranges)

    def copy(self):
        s = S()
        s.issued, s.line = dict(self.issued), dict(self.line)
        s.vc = {u: dict(v) for u, v in self.vc.items()}
        s.start = {u: dict(v) for u, v in self.start.items()}
        s.pend = list(self.pend)
        s.dst_w, s.dst_r = dict(self.dst_w), dict(self.dst_r)
        s.src = {k: list(v) for k, v in self.src.items()}
        s.lreg = list(self.lreg)
        s.cc, s.ctrl, s.cfgv, s.base = self.cc, self.ctrl, dict(self.cfgv), dict(self.base)
        s.mad = self.mad
        s.l1 = {k: dict(v) for k, v in self.l1.items()}
        s.noc = {k: list(v) for k, v in self.noc.items()}
        s.replays, s.env = dict(self.replays), dict(self.env)
        s.u0dst = self.u0dst
        s.wrcfg = self.wrcfg
        s.unread = dict(self.unread)
        s.fresh, s.stores, s.taken = list(self.fresh), list(self.stores), list(self.taken)
        s.released = set(self.released)
        s.vals = self.vals.copy()
        s.srcread = set(self.srcread)
        s.rng, s.brng = dict(self.rng), dict(self.brng)
        return s


DST = ("dst",)  # Dst as one place of the value model (rows are not tracked: reads and writes anywhere)


def walk_stmts(x):
    """Every IR node under x (not into called functions)."""
    if isinstance(x, N):
        yield x
        for v in x.__dict__.values():
            yield from walk_stmts(v)
    elif isinstance(x, list):
        for v in x:
            yield from walk_stmts(v)


def hull(a, b):
    """The smallest interval holding intervals a and b ((lo, hi), hi None: unbounded)."""
    return (min(a[0], b[0]), None if a[1] is None or b[1] is None else max(a[1], b[1]))


def eqv(a, b):
    return a if a == b else None


class Checker:
    def __init__(self, lib, m):
        self.lib, self.m = lib, m
        self.seq = 0
        self.frames = []
        self.ver = 0
        self.ename, self.decl = m.engine
        self.ring_n = 0
        self.path = []  # (function, statement list, index) of the statements being run
        self.infer = not NO_INFER


    def err(self, msg, at):
        e = DslError(msg, at)
        e.path, e.lines = self.lib.path, self.lib.lines
        raise e

    # ---- the engine's state ----
    def invariant(self):
        s = S()
        for r, v in self.decl["constants"].items():
            s.lreg[r] = (0, v)
        for r in CONST_LREGS:
            if s.lreg[r] is None:
                s.lreg[r] = (0, None)
        s.ctrl = self.decl["control"]
        for slot, name in self.decl["replays"].items():
            s.replays[slot] = (name, self.count(self.lib.fns[name]), ())
        return s

    def init_state(self):
        s = S()
        for r in CONST_LREGS:
            s.lreg[r] = (0, None)
        return s

    def count(self, fn):
        """Instructions of a straight-line body (a replay recording)."""
        n = 0
        for st in fn.body:
            x = st.x if st.kind == "eval" else None
            if x is None or x.kind not in ("tinsn", "lcall"):
                self.err(f"{fn.name} is recorded into the replay buffer: only Tensix instructions (and bodies of "
                         "them), no BRISC work or control flow", st.at)
            n += 1 if x.kind == "tinsn" else self.count(x.fn)
        return n

    lower = {}  # binding id -> lower bound asserted on a function parameter (`assert n >= 1`)

    def facts(self, x):
        if x.kind == "boolop" and x.op == "&&":
            for v in x.vals:
                self.facts(v)
        elif x.kind == "cmp" and x.a.kind == "var" and x.op in (">=", ">") and x.b.kind in ("lit", "const") \
                and isinstance(x.b.value, int):
            b = x.a.b
            if any(b is p for fn in self.m.fns for p in fn.bindings):  # parameters are never reassigned
                self.lower[b.id] = x.b.value + (1 if x.op == ">" else 0)

    def run(self, only=None):
        for fn in self.m.fns:
            if only is not None and fn is not only:
                continue
            if fn.init:
                s = self.init_state()
                self.function(fn, s)
                self.exit_checks(fn, s, establish=True)
            elif fn.engine:
                s = self.invariant()
                self.function(fn, s)
                self.exit_checks(fn, s)

    def function(self, fn, s):
        for b in fn.bindings:
            s.env[b.id] = ("slot", b.id) if b.ty in ("&Slot", "&mut Slot") else None
            if b.name in getattr(fn, "scratch", ()):
                s.vals.track(("l1", b.id))
        s.vals.track(DST)
        self.top = fn
        self.loopvars = set()
        self.cur = fn
        self.path = []
        self.block(fn.body, s)
        if fn.ret_x is not None:
            self.path.append((fn, fn.body, len(fn.body)))  # (a wait it needs goes before the return)
            self.ev(fn.ret_x, s)
            self.path.pop()

    # ---- inferred synchronization ----
    def hazard(self, fix, msg, at, end_of=None):
        """A missing wait: an error without inference, else a place for it (NeedSync)."""
        if not self.infer:
            self.err(msg, at)
        if end_of is not None:
            place = (end_of.body, len(end_of.body), end_of.node.end_lineno)
        else:
            place = self.place(fix)
        if place is None:
            self.err(msg, at)
        raise NeedSync(fix, place, msg, at)

    def place(self, fix):
        """(statement list, index, line) where the wait goes: before the statement holding the hazard, in
        the innermost function that is not an SFPU fragment, out of the loops that issue none of the
        waited-for units' instructions, and out of helpers to their call when nothing before it in the
        helper is waited for or needs the wait (the waited-for or blocked units' instructions; for a
        BRISC wait, any Tensix work)."""
        frames = [f for f in self.path if getattr(f[0], "sfpu", None) is None]
        if not frames:
            return None
        if fix[0] == "stallwait":
            cond, held = fix[2], set(BLOCK[fix[1]])
        elif fix[0] == "fence":  # out of loops and helpers that write no L1 (packs, NOC reads)
            cond, held = 0, set()
        else:
            cond, held = fix[1], set(TENSIX)
        producers = ({u for c, u in COND.items() if cond >> c & 1} if fix[0] != "fence" else
                     {PACK, "NOC"} if fix[1] == "load" else {"STORE"})
        k = len(frames) - 1
        while True:
            fn = frames[k][0]
            j = k
            while j > 0 and frames[j - 1][0] is fn:
                j -= 1
            best, reach = k, True
            for i in range(k - 1, j - 1, -1):
                st = frames[i][1][frames[i][2]]
                if st.kind in ("for", "while"):
                    if self.units_of(st.body) & producers:
                        reach = False
                        break
                    best = i
                elif st.kind != "if":
                    reach = False
                    break
            _f, body, idx = frames[j]
            if reach and j > 0 and not (self.units_of(body[:idx]) & (held | producers)):
                k = j - 1  # the helper's first statements do not need it: before its call
                continue
            _f, body, idx = frames[best]
            line = body[idx].at.line if idx < len(body) else fn.node.end_lineno
            return (body, idx, line)

    def units_of(self, x, seen=None):
        """Units a statement list / IR subtree issues instructions to (statically, through calls)."""
        seen = set() if seen is None else seen
        out = set()
        if isinstance(x, list):
            for y in x:
                out |= self.units_of(y, seen)
            return out
        if not isinstance(x, N):
            return out
        if x.kind == "tinsn":
            out |= self.insn_units(x)
        elif x.kind == "tseq":
            out.add(SFPU)
        elif x.kind == "lcall" or (x.kind == "prim" and x.name in ("play", "record")):
            fn = x.fn if x.kind == "lcall" else x.body
            if fn.name not in seen:
                seen.add(fn.name)
                out |= self.units_of(fn.body, seen)
        elif x.kind == "prim" and x.name == "set_base_pipelined":
            out |= {THCON, CFGU}
        elif x.kind == "prim" and x.name in ("noc_read", "noc_write"):
            out.add("NOC")
        elif x.kind == "slotm" and x.name == "set_word":
            out.add("STORE")
        for v in x.__dict__.values():
            if isinstance(v, (N, list)) and v is not getattr(x, "fn", None):
                out |= self.units_of(v, seen)
        return out

    @staticmethod
    def insn_units(x):
        n = x.op
        if n.startswith("sfp"):
            return {SFPU}
        if n == "pacr":
            return {PACK}
        if n == "unpacr":
            a = x.args[0]
            return {U1} if a.kind == "lit" and a.value == 1 else {U0} if a.kind == "lit" else {U0, U1}
        if n in FPU_INSNS:
            return {FPU}
        if n == "setdmareg":
            return {THCON}
        if n == "wrcfg":
            return {CFGU}
        return set()

    def apply(self, e):
        body, idx, line = e.place
        at = At(None)
        at.line = at.end_line = line
        if e.fix[0] == "stallwait":
            _k, blk, cond = e.fix
            if idx > 0 and getattr(body[idx - 1], "inferred", None) == ("stallwait", blk):
                old = body[idx - 1].x.args[1]
                old.value |= cond  # the same block bit at the same place: one STALLWAIT for both
                return
            x = N("tinsn", at, op="stallwait", args=[N("lit", at, ty="u32", value=1 << blk),
                                                    N("lit", at, ty="u32", value=cond)])
            st = N("eval", at, x=x)
            st.inferred = ("stallwait", blk)
        elif e.fix[0] == "fence":
            st = N("eval", at, x=N("prim", at, ty=None, name="fence", args=[]))
            st.inferred = ("fence",)
        else:
            _k, mask = e.fix
            if idx > 0 and getattr(body[idx - 1], "inferred", None) == ("wait",):
                body[idx - 1].x.args[0].value |= mask
                return
            x = N("prim", at, ty=None, name="wait", args=[N("lit", at, ty="u32", value=mask)])
            st = N("eval", at, x=x)
            st.inferred = ("wait",)
        body.insert(idx, st)
        self.inserted.append((e.fix, line))

    def exit_checks(self, fn, s, establish=False):
        at = At(fn.node)
        at.line = fn.node.end_lineno
        busy = [u for u in DATA if s.vc[RISC].get(u, 0) < s.issued[u]]
        if busy:
            u = busy[0]
            self.hazard(("wait", sum(1 << COND_BIT[x] for x in busy)),
                        f"{fn.name} returns while {u} work (line {s.line[u]}) may still run: wait({WAIT_NAME[u]} | ...) "
                        "before returning (engine operations are synchronous)", at, end_of=fn)
        for k, v in s.src.items():
            if v:
                self.err(f"{fn.name} returns with {len(v)} Src{k} bank(s) still valid (unpacked at line {v[0][1]}, never "
                         "released by the FPU)", at)
        pend = [(i, e) for i, es in s.noc.items() for e in es]
        if pend:
            i, (slot, kind, line, _lo, _hi) = pend[0]
            self.err(f"{fn.name} returns with the NOC {kind} at line {line} (id {i}) still in flight: noc_wait it", at)
        if s.cc:
            self.err(f"{fn.name} returns with SFPU condition codes enabled (sfpencc(0, 0, 0, 10) restores all lanes)", at)
        for place in list(s.vals.p):
            if place == DST and establish:
                continue  # the init clears Dst for the methods (zeroacc)
            dead = s.vals.unread(place)
            if dead:
                line, w, lo, hi = min(dead, key=lambda k: k[0])
                a2 = At(None)
                a2.line = a2.end_line = line
                self.err(f"the {w} at line {line} writes {self.vname(place, lo, hi)}, and nothing reads them before "
                         f"{fn.name} returns ({'Dst' if place == DST else 'the slot'} is scratch: a result dropped, "
                         "or its use moved before it?)", a2)
        what = "establish" if establish else "restore"
        for r, v in self.decl["constants"].items():
            got = s.lreg[r][1] if s.lreg[r] else None
            if got != v:
                self.err(f"{fn.name} must {what} the engine's LReg {r} = {v:#010x} (it is "
                         f"{'unknown' if got is None else hex(got)} here)", at)
        if s.ctrl != self.decl["control"]:
            self.err(f"{fn.name} must {what} the SFPU control word {self.decl['control']} "
                     f"(sfpconfig(..., 15, 1); it is {s.ctrl} here)", at)
        for slot, name in self.decl["replays"].items():
            got = s.replays.get(slot)
            if not got or got[0] != name:
                self.err(f"{fn.name} must {what} the replay buffer's body {name} at slot {slot} "
                         f"({'overwritten' if got else 'not recorded'} here)", at)

    # ---- statements ----
    def block(self, body, s):
        for i, st in enumerate(body):
            self.path.append((self.cur, body, i))
            self.stmt(st, s)
            self.path.pop()

    def stmt(self, st, s):
        k = st.kind
        if k == "let":
            v = self.ev(st.x, s)
            if st.pat == "one":
                b = st.bs[0]
                s.env[b.id] = v
                s.rng[b.id] = self.rng(st.x, s)
                if st.x.kind == "prim" and st.x.name == "read_ring":
                    s.env[b.id] = ("ring", st.x.id, st.x.n, self.ev_quiet(st.x.args[0], s))
                if st.x.kind == "ringm" and st.x.name == "take":
                    s.env[b.id] = v
            else:
                for b in st.bs:
                    s.env[b.id] = None
        elif k == "assign":
            v = self.ev(st.x, s)
            t = st.target
            if t.kind == "var":
                s.rng[t.b.id] = self.rng(st.x if st.op is None else N("bin", st.at, op=st.op, a=t, b=st.x), s)
                s.env[t.b.id] = v if st.op is None else self.binop(st.op, s.env.get(t.b.id), v)
            else:
                self.ev(t, s)
        elif k in ("eval", "check"):
            self.ev(st.x, s)
            if k == "check":
                self.facts(st.x)
        elif k == "if":
            c = self.ev(st.cond, s)
            if c is not None and not isinstance(c, tuple):
                self.block(st.then if c else st.orelse, s)
                return
            a = s.copy()
            self.block(st.then, a)
            self.block(st.orelse, s)
            self.join(s, a, st)
        elif k == "for":
            lo, hi = self.ev(st.lo, s), self.ev(st.hi, s)
            if isinstance(lo, int) and isinstance(hi, int) and hi - lo <= UNROLL:
                for i in range(lo, hi):
                    s.env[st.b.id] = i
                    self.block(st.body, s)
                return
            self.loop(st, s, st.b)
        elif k == "while":
            if self.ev(st.cond, s) is True:
                # the first trip is certain (e.g. `while chunk < count` after `assert count >= 1`)
                self.block(st.body, s)
                self.ev(st.cond, s)
            self.loop(st, s, None)
        elif k == "return":
            if st.x is not None:
                self.ev(st.x, s)
        elif k in ("break", "continue"):
            self.err("break / continue in @tensix functions: use the loop condition", st.at)
        else:
            self.err(f"unsupported statement in a @tensix function ({k})", st.at)

    def loop(self, st, s, b):
        skip = s.copy()
        # integers the body assigns take values the two trips do not show: unbounded in value ranges
        self.loopvars |= {y.target.b.id for y in walk_stmts(st.body) if y.kind == "assign" and y.target.kind == "var"}
        if b is not None:
            lo, hi = self.rng(st.lo, s), self.rng(st.hi, s)
            s.rng[b.id] = (lo[0], None if hi[1] is None else max(lo[0], hi[1] - 1))
        for _ in range(2):
            if b is not None:
                s.env[b.id] = None
            self.block(st.body, s)
            if st.kind == "while":
                self.ev(st.cond, s)
        self.join(s, skip, st)

    def join(self, s, o, st):
        for k in ("A", "B"):
            if len(s.src[k]) != len(o.src[k]):
                self.err(f"paths joining here leave {len(s.src[k])} and {len(o.src[k])} valid Src{k} banks", st.at)
        # L1 accesses BRISC already knows complete on their own path can no longer conflict with BRISC:
        # drop them before the paths' knowledge merges (else the other path's weaker knowledge applies)
        for x in (s, o):
            for k in list(x.l1):
                x.l1[k] = {r: q for r, q in x.l1[k].items() if x.vc[RISC].get(r[1], 0) < q[0]}
        # knowledge "all of u's work so far is complete" survives a join only when it holds on both paths
        # (then it covers the later of the two paths' last instructions); otherwise the older bound
        iu = {u: max(s.issued[u], o.issued[u]) for u in TENSIX}

        def merged(a, b):
            out = {}
            for u in TENSIX:
                sy = a.get(u, 0) >= s.issued[u] and b.get(u, 0) >= o.issued[u]
                out[u] = iu[u] if sy else min(a.get(u, 0), b.get(u, 0))
            return out

        for x in TENSIX + (RISC,):
            s.vc[x] = merged(s.vc[x], o.vc[x])
        for u in TENSIX:
            s.start[u] = merged(s.start[u], o.start[u])
        for u in TENSIX:
            s.issued[u] = iu[u]
            s.line[u] = max(s.line[u], o.line[u])
        s.pend = s.pend + [p for p in o.pend if p not in s.pend]  # a latched wait resolves later on either path
        for d, od in ((s.dst_w, o.dst_w), (s.dst_r, o.dst_r)):
            for u, v in od.items():
                if u not in d or d[u][0] < v[0]:
                    d[u] = v
        for i in range(16):
            a, c = s.lreg[i], o.lreg[i]
            if a is None or c is None:
                s.lreg[i] = None
            elif a != c:
                self.ver += 1
                s.lreg[i] = (self.ver, eqv(a[1], c[1]))
        s.cc = s.cc or o.cc
        s.ctrl = eqv(s.ctrl, o.ctrl)
        if s.mad != o.mad:
            m = s.mad or o.mad
            s.mad = m if s.mad is None or o.mad is None else ("any", m[1])
        s.cfgv = {r: eqv(v, o.cfgv.get(r)) for r, v in s.cfgv.items()}
        s.base = {u: v for u, v in s.base.items() if o.base.get(u) == v}
        for k, v in o.l1.items():
            e = s.l1.setdefault(k, {})
            for r, q in v.items():
                if q[0] > e.get(r, (0, 0))[0]:
                    e[r] = q
        for i, es in o.noc.items():
            s.noc[i] = list(dict.fromkeys(s.noc.get(i, []) + es))
        s.u0dst = eqv(s.u0dst, o.u0dst)
        s.unread = {k: v for k, v in s.unread.items() if k in o.unread}  # unread on both paths
        s.fresh = list(dict.fromkeys(s.fresh + o.fresh))
        s.stores = list(dict.fromkeys(s.stores + o.stores))
        s.taken = list(dict.fromkeys(s.taken + o.taken))
        s.replays = {k: v for k, v in s.replays.items() if o.replays.get(k) == v}
        s.env = {k: v if o.env.get(k) == v else None for k, v in s.env.items()}
        s.released |= o.released
        s.vals.join(o.vals)
        s.srcread |= o.srcread
        s.rng = {k: hull(v, o.rng[k]) for k, v in s.rng.items() if k in o.rng}
        s.brng = {u: (v[0],) + hull(v[1:], o.brng[u][1:]) for u, v in s.brng.items()
                  if u in o.brng and o.brng[u][0] == v[0]}

    # ---- issue model ----
    # ---- BRISC memory ordering (fence) ----
    def landed(self, s, e):
        kind, v = e[4]
        return s.vc[RISC].get(PACK, 0) >= v if kind == "pack" else v not in s.noc

    def fence_load(self, s, key, lo, hi, at, what):
        for e in s.fresh:
            if e[0] == key and self.landed(s, e) and self.overlap((lo, hi), (e[1], e[2])):
                self.hazard(("fence", "load"), f"{what}: BRISC loads {self.slot_name(key)} bytes the "
                            f"{'packer' if e[4][0] == 'pack' else 'NOC'} wrote (line {e[3]}) with no fence() since they "
                            "landed", at)

    def fence_store(self, s, key, lo, hi, at, what):
        for k, slo, shi, line in s.stores:
            if k == key and self.overlap((lo, hi), (slo, shi)):
                self.hazard(("fence", "store"), f"{what} uses {self.slot_name(key)} bytes BRISC stored at line {line} with no "
                            "fence() since (the stores may still be draining)", at)

    # ---- values (values.py): definitions of scratch places and their uses ----
    def topline(self, at):
        """The line of the exported function's statement running now (instructions sit in helpers)."""
        top = [f for f in self.path if f[0] is self.path[0][0]][-1] if self.path else None
        return top[1][top[2]].at.line if top and top[2] < len(top[1]) else at.line

    def vname(self, place, lo, hi):
        if place == DST:
            return "Dst"
        if lo is None:
            return f"{self.slot_name(place[1])} bytes"
        return f"{self.slot_name(place[1])} bytes [{lo}, {'end' if hi is None else hi})"

    def vdefine(self, s, place, rng, at, what, must=False):
        """A write of the byte range rng = (lo, hi, must lo, must hi) (brange) of a place; `must`: it
        certainly writes all of the must range (else only some part of the range)."""
        line = self.topline(at)
        tag = f"{what} (line {at.line})" if line != at.line else what  # (keyed by the exported function's line)
        lo, hi = rng[:2]
        for k in s.vals.define(place, lo, hi, line, tag, rng[2:] if must else None):
            self.err(f"{what} overwrites {self.vname(place, k[2], k[3])} the {k[1]} at line {k[0]} wrote before anything "
                     "read them (that write is dead: an operation moved past its use?)"
                     + (f"; in {self.top.name}: line {line}" if line != at.line else ""), at)

    def vuse(self, s, place, lo, hi, at, what):
        if not s.vals.use(place, lo, hi):
            line = self.topline(at)
            why = ("Dst is scratch: a function reads only what it wrote" if place == DST else
                   "a Scratch slot holds nothing on entry")
            self.err(f"{what} reads {self.vname(place, lo, hi)}, which nothing in {self.top.name} wrote before (a use "
                     f"moved before its definition? {why})"
                     + (f"; in {self.top.name}: line {line}" if line != at.line else ""), at)

    def config_write(self, s, key, units, at, what, value=None):
        """A write of configuration `key` (read by `units`): the previous write must have been used,
        unless it wrote the same known value (a restore repeated by a loop's next trip)."""
        old = s.unread.get(key)
        if old is not None and value is not None and old[3] == value:
            old = None
        top = [f for f in self.path if f[0] is self.path[0][0]][-1] if self.path else None
        where = top[1][top[2]].at.line if top and top[2] < len(top[1]) else at.line
        if old is not None:
            self.err(f"{what} overwrites the value written at line {old[0]} before any {' / '.join(sorted(old[1]))} "
                     f"instruction used it (that write has no effect: an operation moved past its use?)"
                     + (f"; in {top[0].name}: the writes come from its lines {old[2]} and {where}"
                        if top and where != at.line else ""), at)
        s.unread[key] = (at.line, frozenset(units), where, value)

    def counters(self, s, name, a, at):
        """SETADCXY / SETADCZW set address counters (dead when set again or incremented before an
        instruction of their unit used them); INCADCXY / INCADCZW increment them (the value set before
        must have been used: else the set and the increment act as one different set, an increment
        moved before the instruction it is for)."""
        dims, setter = ADC_FIELDS[name]
        units = [x for b, x in ((1, U0), (2, U1), (4, PACK)) if a[0] & b]
        for i, (ch, dim) in enumerate(dims):
            v = a[1 + i]
            if setter:
                mask = a[5]
                if mask is None or not mask >> (2 * ch + dim % 2) & 1:
                    continue
            elif v == 0:
                continue
            for x in units:
                key = ("adc", x, ch, dim)
                if setter:
                    self.config_write(s, key, (x,), at, f"{name}(...)", v)
                elif key in s.unread:
                    old = s.unread[key]
                    self.err(f"{name}(...) increments the {x}'s address counter {'XYZW'[dim]}{ch} the write at line "
                             f"{old[0]} set before any {x} instruction used it (an increment moved before the "
                             f"instruction it advances past?)" + (f"; in {self.top.name}: the writes come from its lines "
                                                                  f"{old[2]} and {self.topline(at)}"
                                                                  if old[2] != self.topline(at) else ""), at)

    def issue(self, s, u, at, pre=None):
        self.seq += 1
        for p in list(s.pend):
            if u in p[0]:
                s.pend.remove(p)
                for x in TENSIX:
                    self.sync(s, x, p[1], p[2])
        if pre:
            pre()
        s.start[u] = dict(s.vc[u])
        s.issued[u] = self.seq
        if s.unread:
            s.unread = {k: v for k, v in s.unread.items() if u not in v[1]}
        s.line[u] = at.line
        return self.seq

    def sync(self, s, x, done, starts):
        """`x` (a unit or BRISC) knows `done` ({unit: seq}) finished, and what those waited for."""
        for w, q in done.items():
            if s.vc[x].get(w, 0) < q:
                s.vc[x][w] = q
            for y, r in starts.get(w, {}).items():
                if s.vc[x].get(y, 0) < r:
                    s.vc[x][y] = r

    def synced(self, s, x, u):
        return s.vc[x].get(u, 0) >= s.issued[u]

    def dst(self, s, u, write, at, what):
        vc = s.vc[u]
        for v, (q, line) in s.dst_w.items():
            if v != u and vc.get(v, 0) < q:
                self.hazard(("stallwait", STALL_BIT[u], 1 << COND_BIT[v]),
                            f"{what}: {u} {'writes' if write else 'reads'} Dst while the {v}'s Dst write at line {line} may "
                            f"still be in flight (STALLWAIT({STALL_NAME.get(u, u)}, {WAIT_NAME.get(v, v)}) first)", at)
        if write:
            for v, (q, line) in s.dst_r.items():
                if v != u and vc.get(v, 0) < q:
                    self.hazard(("stallwait", STALL_BIT[u], 1 << COND_BIT[v]),
                                f"{what}: {u} writes Dst while the {v} may still read it (line {line}; "
                                f"STALLWAIT({STALL_NAME.get(u, u)}, {WAIT_NAME.get(v, v)}) first)", at)
        (s.dst_w if write else s.dst_r)[u] = (self.seq, at.line)
        if write:
            self.vdefine(s, DST, (None, None, None, None), at, f"{what} ({u})")
        else:
            self.vuse(s, DST, None, None, at, f"{what} ({u})")

    # ---- LRegs ----
    def lread(self, s, r, at, what):
        if r is None:
            return
        if s.lreg[r] is None:
            self.err(f"{what} reads LReg {r}, which nothing wrote" + self.contract_hint(), at)
        if r < 8:
            for f in reversed(self.frames):
                if r in f.written:
                    break
                if r not in f.ins:
                    self.err(f"{what}: {f.fn.name} reads LReg {r} from its caller, but its contract has "
                             f"lregs_in={tuple(sorted(f.ins))}", at)
                break

    def contract_hint(self):
        return f" (in {self.frames[-1].fn.name}: missing from lregs_in?)" if self.frames else ""

    def lwrite(self, s, r, at, value=None):
        if r is None:
            for i in range(8):
                self.ver += 1
                s.lreg[i] = (self.ver, None)
            return
        if r >= 8:
            return  # constant registers: written only through sfpconfig
        self.ver += 1
        s.lreg[r] = (self.ver, value)
        for f in self.frames:
            f.written.add(r)

    def gap(self, name, a, s, at):
        """Blackhole misses some reads of an SFPMAD-family result on the next cycle (SFPMAD.md)."""
        try:
            w = sfpu_isa.encode(name, *[0 if v is None else v for v in a])
        except (KeyError, ValueError, TypeError):
            s.mad = None
            return
        reads = sfpu_asm.undetected_reads(w)
        if s.mad is not None and reads:
            r, line = s.mad
            if r == "any" or r in reads:
                self.err(f"{name}(...) reads LReg {r if r != 'any' else 'a register'} the SFPMAD-family instruction "
                         f"at line {line} writes a cycle late, which Blackhole's stall logic misses: a gap (SFPNOP) "
                         "is needed in between", at)
        d = sfpu_asm.two_cycle_dest(w)
        s.mad = None if d is None else (d, at.line)

    def index_bank(self, s, r, at, what):
        """Blackhole erratum TEN-2932: with ENABLE_DEST_INDEX on, a result written to LRegs 4..7 by
        anything but a load / swap / transpose is an undefined value."""
        if r is not None and 4 <= r < 8 and s.ctrl is not None and s.ctrl & 4:
            self.err(f"{what} writes LReg {r} while the lane configuration's ENABLE_DEST_INDEX is on (Blackhole "
                     "TEN-2932: the result is undefined; only loads, swaps and transposes write LRegs 4..7 then)", at)

    def sfpu(self, name, a, s, at):
        what = f"{name}(...)"
        self.gap(name, a, s, at)
        if name == "sfpswap" and (s.ctrl is None or s.ctrl & 4):
            # ENABLE_DEST_INDEX: the paired index registers swap along
            _imm, c, d, _mod = a
            for r in (c, d):
                self.lread(s, r, at, what)
            for r in (c, d):
                if r is not None:
                    self.lread(s, 4 + (r & 3), at, what)
                    self.lwrite(s, 4 + (r & 3), at)
                    if r < 4:
                        self.lwrite(s, r, at)
            return
        if name == "sfpload":
            self.dst(s, SFPU, False, at, what)
            self.lwrite(s, a[0], at)
        elif name == "sfpstore":
            self.lread(s, a[0], at, what)
            self.dst(s, SFPU, True, at, what)
        elif name == "sfploadi":
            r, mod, imm = a
            if r is None:
                self.err(f"{what}: the LReg is a compile-time constant", at)
            old = s.lreg[r] if r is not None else None
            if mod == 0 and imm is not None:
                v = imm << 16
            elif mod == 8 and imm is not None:
                v = (imm << 16) | ((old[1] & 0xFFFF) if old and old[1] is not None else 0)
            elif mod == 10:
                if old is None:
                    self.err(f"{what}: the low half of LReg {r} without its upper half (sfploadi(r, 8, hi) first)", at)
                v = ((old[1] & 0xFFFF0000) | imm) if old[1] is not None and imm is not None else None
            else:
                v = None
            self.lwrite(s, r, at, v)
        elif name in SFPU_RW:
            rd, wr = SFPU_RW[name]
            for i in rd:
                self.lread(s, a[i], at, what)
            for i in wr:
                self.index_bank(s, a[i], at, what)
                self.lwrite(s, a[i], at)
        elif name == "sfpiadd" or name in ("sfpsetexp", "sfpsetsgn"):
            imm, c, d, mod = a
            self.lread(s, c, at, what)
            if mod is None or not mod & 1:
                self.lread(s, d, at, what)
            self.index_bank(s, d, at, what)
            self.lwrite(s, d, at)
        elif name == "sfptransp":
            for g in (range(0, 4), range(4, 8)):
                full = any(s.lreg[i] is not None for i in g)  # lanes move between the four: partly defined
                for i in g:
                    self.ver += 1
                    s.lreg[i] = (self.ver, None) if full else None
                    for f in self.frames:
                        f.written.add(i)
        elif name == "sfpencc":
            imm, _c, _d, mod = a
            if imm is None:
                self.err(f"{what}: compile-time fields", at)
            s.cc = imm != 0
        elif name == "sfpsetcc":
            self.lread(s, a[1], at, what)
            if not s.cc:
                self.err(f"{what}: condition codes are not enabled (sfpencc(3, 0, 0, 10) first)", at)
        elif name == "sfpconfig":
            imm, dest, mod = a
            if dest in CONST_LREGS:
                self.lread(s, 0, at, what)
                self.ver += 1
                s.lreg[dest] = (self.ver, s.lreg[0][1])
            elif dest == 15:
                s.ctrl = imm if mod == 1 else None
            else:
                self.err(f"{what}: configuration destination {dest} has no model (11..14, 15)", at)
        elif name == "sfpnop":
            s.mad = None
        else:
            self.err(f"{name}: no hazard model for this SFPU instruction (add it to tcheck.py)", at)

    # ---- instructions ----
    def tinsn(self, x, s, recording):
        name = x.op
        a = [self.ev(v, s) for v in x.args]
        a = [v if isinstance(v, int) else None for v in a]
        at = x.at
        if recording:
            return
        if s.wrcfg is not None:
            unit, line = s.wrcfg
            s.wrcfg = None
            if unit in self.insn_units(x):
                self.err(f"{name}: the {unit} consumes the L1 base the WRCFG at line {line} (set_base_pipelined) writes "
                         "on the next cycle: one instruction must come between (WRCFG.md)", at)
        if name == "stallwait":
            blk, cond = a
            if blk is None or cond is None:
                self.err("stallwait: the block and condition masks are compile-time constants", at)
            # a STALLWAIT does not pass the wait gate while an earlier one is latched: those resolve first
            for p in s.pend:
                for xu in TENSIX:
                    self.sync(s, xu, p[1], p[2])
            s.pend = []
            self.issue(s, SYNC, at)
            units = set(u for b, us in BLOCK.items() if blk >> b & 1 for u in us)
            waits = [u for c, u in COND.items() if cond >> c & 1]
            s.pend.append((frozenset(units), {w: s.issued[w] for w in waits}, {w: dict(s.start[w]) for w in waits}, at.line))
            return
        if name in CFG_ONLY:
            if name in ("setadc", "setadcxx") and a[0] is not None:
                units = [x for b, x in ((1, U0), (2, U1), (4, PACK)) if a[0] & b]
                for x in units:
                    key = ("adc", x, a[1], a[2]) if name == "setadc" else ("adcxx", x)
                    v = a[3] if name == "setadc" else (a[1], a[2])
                    if None not in key:
                        self.config_write(s, key, (x,), at, f"{name}(...)", None if v is None or None in (v if
                                          isinstance(v, tuple) else ()) else v)
            if name in ADC_FIELDS and a[0] is not None:
                self.counters(s, name, a, at)
            self.issue(s, SYNC, at)
            return
        if name in ("setdmareg",):
            self.issue(s, THCON, at)
            return
        if name == "wrcfg":
            self.issue(s, CFGU, at)
            return
        if name == "unpacr":
            u = U0 if a[0] == 0 else U1 if a[0] == 1 else None
            if u is None:
                self.err("unpacr: the unpacker (field 0) is a compile-time constant", at)
            to_dst = False
            if u == U0:
                if s.u0dst is None:
                    self.err("unpacr: unpacker 0's mode (configuration register 72: to SrcA or to Dst) is unknown here "
                             "(configure it in this function)", at)
                to_dst = s.u0dst
            seq = self.issue(s, u, at)
            self.l1_tensix(s, u, at, write=False)
            if to_dst:
                self.dst(s, u, True, at, "unpacr")
            elif a[6]:
                k = "A" if u == U0 else "B"
                if len(s.src[k]) >= 2:
                    self.err(f"unpacr: a third Src{k} bank filled before the FPU released one (both banks still valid "
                             f"from lines {s.src[k][0][1]} and {s.src[k][1][1]}): the thread would wait forever", at)
                s.src[k].append((seq, at.line, dict(s.start[u])))
            return
        if name == "pacr":
            self.issue(s, PACK, at)
            self.dst(s, PACK, False, at, "pacr")
            self.l1_tensix(s, PACK, at, write=True)
            return
        if name in FPU_INSNS:
            takes, frees = self.fpu_src(name, a, at)

            def pre():
                for k in sorted(set(takes) | set(frees)):
                    if not s.src[k]:
                        self.err(f"{name}: the FPU needs a valid Src{k} bank, and no unpack filled one: it would wait "
                                 "forever", at)
                for k in frees:
                    seq, line, start = s.src[k][0]
                    self.sync(s, FPU, {U0 if k == "A" else U1: seq}, {U0 if k == "A" else U1: start})

            self.issue(s, FPU, at, pre)
            for k in takes:
                s.srcread.add(s.src[k][0][0])
            for k in frees:
                seq, line, _st = s.src[k].pop(0)
                if seq not in s.srcread:
                    self.err(f"{name} releases the Src{k} bank the unpack at line {line} filled before any FPU "
                             "instruction read it (that unpack is dead: a move moved past the release?)", at)
            if name in ("mvmul", "elwadd", "elwsub", "elwmul"):
                self.dst(s, FPU, False, at, name)
            if name not in ("cleardvalid", "zerosrc"):
                self.dst(s, FPU, True, at, name)
            return
        if name.startswith("sfp"):
            self.issue(s, SFPU, at)
            self.sfpu(name, a, s, at)
            return
        self.err(f"{name}: no hazard model for this Tensix instruction (add it to tcheck.py)", at)

    def fpu_src(self, name, a, at):
        """(banks read, banks released) of an FPU instruction."""
        if name == "mvmul":
            c = a[0]
            if c is None:
                self.err("mvmul: clear_dvalid is a compile-time constant", at)
            return ("A", "B"), tuple(k for b, k in ((1, "A"), (2, "B")) if c & b)
        if name == "mova2d":
            return ("A",), ()
        if name == "movb2d":
            return ("B",), ()
        if name == "cleardvalid":
            c = a[0]
            if c is None:
                self.err("cleardvalid: compile-time fields", at)
            return (), tuple(k for b, k in ((1, "A"), (2, "B")) if c & b)
        if name in ("elwadd", "elwsub", "elwmul"):
            c = a[0]
            return ("A", "B"), tuple(k for b, k in ((1, "A"), (2, "B")) if (c or 0) & b)
        return (), ()

    # ---- L1 (byte ranges: None bounds = to the end / unknown) ----
    @staticmethod
    def overlap(a, b):
        (alo, ahi), (blo, bhi) = a, b
        if None in (alo, blo):
            return True
        return (ahi is None or blo < ahi) and (bhi is None or alo < bhi)

    def l1_tensix(self, s, u, at, write):
        base = s.base.get(u)
        if base is None:
            self.err(f"{'pacr' if write else 'unpacr'}: the {u}'s L1 base is not set in this function (set_base)", at)
        key, lo, hi = base
        for i, es in s.noc.items():
            for k2, kind, line, nlo, nhi in es:
                if k2 == key and (write or kind == "read") and self.overlap((lo, hi), (nlo, nhi)):
                    self.err(f"the {u} {'writes' if write else 'reads'} {self.slot_name(key)} while the NOC {kind} at "
                             f"line {line} (id {i}) may still use it: noc_wait first", at)
        if key in s.released:
            self.err(f"the {u} uses a ring slot after it was released", at)
        self.fence_store(s, key, lo, hi, at, "pacr" if write else "unpacr")
        if write:
            s.fresh.append((key, lo, hi, at.line, ("pack", self.seq)))
        s.l1.setdefault(key, {})[("w" if write else "r", u, lo, hi)] = (self.seq, at.line)
        b = s.brng.get(u)
        if not isinstance(key, tuple) and b is not None and b[0] == key:
            place = ("l1", key)
            if write:
                acc = s.cfgv.get(71)  # the packer adds into L1 (pack_config's l1_accumulate)
                if acc is not None and acc & 0x80000:
                    self.vuse(s, place, b[1], b[2], at, "pacr (L1 accumulate)")
                elif acc is None:
                    s.vals.use(place, b[1], b[2])
                self.vdefine(s, place, (b[1], b[2], 0, 0), at, "pacr")  # (some rows of the base's range)
            else:
                self.vuse(s, place, b[1], b[2], at, "unpacr")

    def slot_name(self, key):
        if isinstance(key, tuple):
            return "a ring slot"
        for fn in self.m.fns:
            for b in fn.bindings:
                if b.id == key:
                    return b.name
        return "the slot"

    def l1_risc(self, s, key, lo, hi, write, at, what, same_id=None):
        for (kind, u, alo, ahi), (q, line) in s.l1.get(key, {}).items():
            if (kind == "w" or write) and s.vc[RISC].get(u, 0) < q and self.overlap((lo, hi), (alo, ahi)):
                self.hazard(("wait", 1 << COND_BIT[u]),
                            f"{what}: BRISC {'writes' if write else 'reads'} {self.slot_name(key)} while the {u} may still "
                            f"{'write' if kind == 'w' else 'read'} it (line {line}; wait({WAIT_NAME[u]}) first)", at)
        for i, es in s.noc.items():
            if i == same_id:
                continue  # one batch: its transfers complete together (disjoint pieces by construction)
            for k2, kind, line, nlo, nhi in es:
                if k2 == key and (write or kind == "read") and self.overlap((lo, hi), (nlo, nhi)):
                    self.err(f"{what}: BRISC {'writes' if write else 'reads'} {self.slot_name(key)} while the NOC {kind} "
                             f"at line {line} (id {i}) may still use it: noc_wait first", at)

    def slot_key(self, v, at, what):
        if isinstance(v, tuple) and v[0] == "slot":
            return v[1]
        if isinstance(v, tuple) and v[0] == "rslot":
            return v
        self.err(f"{what}: not a slot of this function", at)

    # ---- expressions ----
    def ev_quiet(self, x, s):
        return self.ev(x, s)

    def rng(self, x, s):
        """Bounds (lo, hi) of an integer expression (hi None: unbounded; u32 wrap-around: unbounded),
        for the byte ranges of the value model. Pure: evaluates no instruction."""
        k = x.kind
        if k in ("lit", "const"):
            v = x.value
            return (int(v), int(v)) if isinstance(v, (int, bool)) else (0, None)
        if k == "var":
            v = s.env.get(x.b.id)
            if x.b.id in self.loopvars:
                return (0, None)
            if isinstance(v, int):
                return (int(v), int(v))
            return s.rng.get(x.b.id, (0, None))
        if k == "bin":
            (alo, ahi), (blo, bhi) = self.rng(x.a, s), self.rng(x.b, s)
            top = None in (ahi, bhi)
            if x.op == "+":
                return (alo + blo, None if top else ahi + bhi)
            if x.op == "*":
                return (alo * blo, None if top else ahi * bhi)
            if x.op == "-":
                return (alo - bhi, None if ahi is None else ahi - blo) if bhi is not None and alo >= bhi else (0, None)
            if x.op == "/":
                return (alo // bhi if bhi else 0, None if ahi is None or blo <= 0 else ahi // blo)
            if x.op == "%":
                return (0, None if bhi is None else bhi - 1) if ahi is None or bhi is None or ahi >= blo else (alo, ahi)
            if x.op == "&":
                return (0, ahi if bhi is None else bhi if ahi is None else min(ahi, bhi))
            if x.op == ">>":
                return (alo >> bhi if bhi is not None else 0, None if ahi is None else ahi >> blo)
            if x.op == "<<":
                return (alo << blo, None if top or ahi << bhi > 0xFFFFFFFF else ahi << bhi)
            return (0, None)
        if k == "builtin" and x.name in ("min", "max", "cdiv") and len(x.args) == 2:
            (alo, ahi), (blo, bhi) = self.rng(x.args[0], s), self.rng(x.args[1], s)
            if x.name == "min":
                return (min(alo, blo), bhi if ahi is None else ahi if bhi is None else min(ahi, bhi))
            if x.name == "max":
                return (max(alo, blo), None if None in (ahi, bhi) else max(ahi, bhi))
            return (-(-alo // bhi) if bhi else 0, None if ahi is None or blo <= 0 else -(-ahi // blo))
        if k == "ifx":
            return hull(self.rng(x.a, s), self.rng(x.b, s))
        return (0, None)

    def brange(self, off, ln, s):
        """The byte range of `ln` bytes at offset `off` (expressions; ln None: to the end): (lo, hi) it
        may touch, then (lo, hi) it certainly touches (hi <= lo: nothing certain)."""
        lo, ohi = self.rng(off, s)
        if ln is None:
            return lo, None, 0, 0
        llo, lhi = self.rng(ln, s)
        if ohi is None:
            return lo, None, 0, 0
        return lo, None if lhi is None else ohi + lhi, ohi, lo + llo

    def binop(self, op, a, b):
        if not (isinstance(a, int) and isinstance(b, int)) or isinstance(a, bool) or isinstance(b, bool):
            return None
        try:
            r = {"+": a + b, "-": a - b, "*": a * b, "/": a // b if b else None, "%": a % b if b else None,
                 "<<": a << b, ">>": a >> b, "&": a & b, "|": a | b, "^": a ^ b}[op]
        except (ValueError, KeyError):
            return None
        return None if r is None else r & 0xFFFFFFFF

    def ev(self, x, s, recording=False):
        k = x.kind
        if k == "lit":
            return x.value if isinstance(x.value, (int, bool)) else None
        if k == "const":
            return x.value if isinstance(x.value, int) else None
        if k == "var":
            return s.env.get(x.b.id)
        if k == "bin":
            return self.binop(x.op, self.ev(x.a, s), self.ev(x.b, s))
        if k == "cmp":
            a, b = self.ev(x.a, s), self.ev(x.b, s)
            if isinstance(a, int) and isinstance(b, int):
                return {"==": a == b, "!=": a != b, "<": a < b, "<=": a <= b, ">": a > b, ">=": a >= b}[x.op]
            # a constant against a parameter with an asserted lower bound (`assert count >= 1`)
            lo = self.lower.get(x.b.b.id) if x.b.kind == "var" else None
            if isinstance(a, int) and lo is not None and x.op in ("<", "<=") and (a < lo if x.op == "<" else a <= lo):
                return True
            return None
        if k == "not":
            a = self.ev(x.a, s)
            if isinstance(a, bool):
                return not a
            return (~a) & 0xFFFFFFFF if isinstance(a, int) else None
        if k == "boolop":
            vs = [self.ev(v, s) for v in x.vals]
            if all(isinstance(v, bool) for v in vs):
                return all(vs) if x.op == "&&" else any(vs)
            return None
        if k == "ifx":
            c = self.ev(x.c, s)
            a, b = self.ev(x.a, s), self.ev(x.b, s)
            return (a if c else b) if isinstance(c, bool) else eqv(a, b)
        if k == "builtin":
            a = [self.ev(v, s) for v in x.args]
            if all(isinstance(v, int) for v in a):
                if x.name == "min":
                    return min(a)
                if x.name == "max":
                    return max(a)
                if x.name == "cdiv":
                    return -(-a[0] // a[1])
            return None
        if k in ("neg", "index", "field", "array", "array_rep", "tuple"):
            for v in x.__dict__.values():
                if isinstance(v, N):
                    self.ev(v, s)
            return None
        if k == "tinsn":
            return self.tinsn(x, s, recording)
        if k == "tseq":
            for i in x.insns:
                self.tinsn(i, s, recording)
            return None
        if k == "prim":
            return self.prim(x, s)
        if k == "slotm":
            return self.slotm(x, s)
        if k == "ringm":
            return self.ringm(x, s)
        if k == "lcall":
            return self.lcall(x, s)
        if k == "call":
            for _, v in x.args:
                if v is not None:
                    self.ev(v, s)
            return None
        return None

    def prim(self, x, s):
        n = x.name
        at = x.at
        if n in ("record", "play"):
            slot = self.ev(x.args[0], s)
            if not isinstance(slot, int):
                self.err(f"{n}: the replay slot is a compile-time constant", at)
            body = x.body
            count = self.count(body)
            x.count = count
            args = tuple(self.ev(v, s) for v in x.bargs)
            if n == "record":
                if slot + count > REPLAY_SIZE:
                    self.err(f"record: {body.name} ({count} instructions) at slot {slot} does not fit the "
                             f"{REPLAY_SIZE}-entry replay buffer", at)
                self.issue(s, SYNC, at)
                for k2 in [k2 for k2, (nm, c, _a) in s.replays.items() if k2 < slot + count and slot < k2 + c]:
                    del s.replays[k2]
                s.replays[slot] = (body.name, count, args)
                return None
            got = s.replays.get(slot)
            if got is None or got[0] != body.name:
                where = "holds " + got[0] if got else "holds no recording starting there"
                self.err(f"play: replay slot {slot} {where}, not {body.name} (recorded bodies are overwritten by "
                         "later recordings that overlap them)", at)
            if got[2] != args:
                self.err(f"play: {body.name} was recorded with other arguments ({got[2]})", at)
            self.call_body(body, list(x.bargs), s, at)
            return None
        a = [self.ev(v, s) for v in x.args]
        if n == "cfg":
            reg, val = a
            if not isinstance(reg, int):
                self.err("cfg: the register is a compile-time constant", at)
            if reg in BASE_REG:
                self.err(f"cfg({reg}): an L1 base register: use set_base(reg, slot, offset)", at)
            s.cfgv[reg] = val if isinstance(val, int) else None
            self.config_write(s, ("cfg", reg), CFG_UNITS.get(reg, DATA), at, f"cfg({reg}, ...)",
                              val if isinstance(val, int) else None)
            if reg == 72:
                s.u0dst = bool(val >> 11 & 1) if isinstance(val, int) else None
            return None
        if n in ("set_base", "set_base_pipelined"):
            reg = a[0]
            if reg not in BASE_REG:
                self.err(f"{n}: register {reg} is not an L1 base (69 packer, 76 unpacker 0, 124 unpacker 1)", at)
            key = self.slot_key(a[1], at, n)
            off = a[2] if isinstance(a[2], int) and not isinstance(key, tuple) else None
            ln = a[3] if len(a) == 4 and isinstance(a[3], int) else None
            if n == "set_base_pipelined":
                self.issue(s, THCON, at)
                unit = BASE_REG[reg]
                if unit == PACK and s.vc[THCON].get(unit, 0) < s.issued[unit]:
                    # THCON rewrites the packer's L1 base while a pack may still write through it (tt-lab:
                    # "finish the previous pack before changing its configuration"; unpacks take their base
                    # when they start)
                    self.hazard(("stallwait", STALL_BIT[THCON], 1 << COND_BIT[unit]),
                                f"{n}: THCON writes the {unit}'s L1 base while the {unit}'s work at line {s.line[unit]} may "
                                f"still use it (STALLWAIT(STALL_THCON, {WAIT_NAME[unit]}) first)", at)
                self.issue(s, THCON, at)
                self.issue(s, CFGU, at)
                s.wrcfg = (unit, at.line)  # WRCFG.md: the next instruction must not consume it
            s.base[BASE_REG[reg]] = (key, off, None if off is None or ln is None else off + ln)
            s.brng[BASE_REG[reg]] = (key,) + self.brange(x.args[2], x.args[3] if len(x.args) == 4 else None, s)[:2]
            self.config_write(s, ("base", BASE_REG[reg]), (BASE_REG[reg],), at, f"{n}(...)",
                              s.base[BASE_REG[reg]] if None not in s.base[BASE_REG[reg]][1:2] else None)
            return None
        if n == "wait":
            mask = a[0]
            if not isinstance(mask, int):
                self.err("wait: the mask is a compile-time constant", at)
            s.mad = None
            waits = [u for c, u in COND.items() if mask >> c & 1]
            done = {w: s.issued[w] for w in waits}
            starts = {w: dict(s.start[w]) for w in waits}
            self.issue(s, SYNC, at)
            self.issue(s, THCON, at)
            for xu in TENSIX + (RISC,):
                self.sync(s, xu, done, starts)
            s.vc[RISC][THCON] = s.issued[THCON]
            s.vc[RISC][SYNC] = s.issued[SYNC]
            return None
        if n == "fence":
            s.stores = []
            s.fresh = [e for e in s.fresh if not self.landed(s, e)]
            return None
        if n == "wall_clock":
            return None
        if n == "local":
            k = self.slot_key(a[0], at, n)
            return ("local", k, a[1] if isinstance(a[1], int) else None)
        if n == "noc_id":
            return ("id", x.id)
        if n in ("noc_read", "noc_write"):
            i = a[1][1] if isinstance(a[1], tuple) else None
            sk = 3 if n == "noc_read" else 2
            key = self.slot_key(a[sk], at, n)
            off, ln = a[sk + 1], a[5]
            lo = off if isinstance(off, int) and not isinstance(key, tuple) else None
            hi = lo + ln if lo is not None and isinstance(ln, int) else None
            self.l1_risc(s, key, lo, hi, n == "noc_read", at, n, same_id=i)
            self.fence_store(s, key, lo, hi, at, n)
            if n == "noc_read":
                s.fresh.append((key, lo, hi, at.line, ("noc", i)))
            if n == "noc_write" and isinstance(a[4], tuple) and a[4][0] == "local":
                _, dk, dlo = a[4]
                dhi = dlo + ln if isinstance(dlo, int) and isinstance(ln, int) else None
                self.l1_risc(s, dk, dlo, dhi, True, at, n)
                self.fence_store(s, dk, dlo, dhi, at, n)
                s.fresh.append((dk, dlo, dhi, at.line, ("noc", i)))
                s.noc.setdefault(i, []).append((dk, "read", at.line, dlo, dhi))
            s.noc.setdefault(i, []).append((key, "read" if n == "noc_read" else "write", at.line, lo, hi))
            if not isinstance(key, tuple):
                r = self.brange(x.args[sk + 1], x.args[5], s)
                if n == "noc_read":
                    self.vdefine(s, ("l1", key), r, at, "noc_read", must=True)
                else:
                    self.vuse(s, ("l1", key), r[0], r[1], at, "noc_write")
            d = x.args[4]
            if n == "noc_write" and d.kind == "prim" and d.name == "local":
                dk = self.slot_key(self.ev(d.args[0], s), at, n)
                if not isinstance(dk, tuple):
                    self.vdefine(s, ("l1", dk), self.brange(d.args[1], x.args[5], s), at, "noc_write (local)", must=True)
            return None
        if n == "noc_wait":
            i = a[1][1] if isinstance(a[1], tuple) else None
            s.noc.pop(i, None)
            return None
        if n == "read_ring":
            return None
        self.err(f"{n}: unknown primitive", at)

    def slotm(self, x, s):
        a = [self.ev(v, s) for v in x.args]
        if x.name == "len":
            return None
        key = self.slot_key(self.ev(x.slot, s), x.at, x.name)
        off = a[0] if isinstance(a[0], int) else None
        hi = None if off is None else off + (2 if x.name == "half" else 4)
        self.l1_risc(s, key, off, hi, x.name == "set_word", x.at, f"{x.name}()")
        if x.name == "set_word":
            s.stores.append((key, off, hi, x.at.line))
        else:
            self.fence_load(s, key, off, hi, x.at, f"{x.name}()")
        if not isinstance(key, tuple):
            r = self.brange(x.args[0], N("lit", x.at, value=2 if x.name == "half" else 4), s)
            if x.name == "set_word":
                self.vdefine(s, ("l1", key), r, x.at, "set_word()", must=True)
            else:
                self.vuse(s, ("l1", key), r[0], r[1], x.at, f"{x.name}()")
        return None

    def ringm(self, x, s):
        r = self.ev(x.ring, s)
        if not (isinstance(r, tuple) and r[0] == "ring"):
            self.err("not a read ring", x.at)
        for v in x.args:
            self.ev(v, s)
        if x.name == "take":
            self.ring_n += 1
            s.taken.append(("rslot", r[1], self.ring_n))
            return ("rslot", r[1], self.ring_n)
        if x.name == "finish":
            if s.taken:
                self.err("finish: a ring slot taken in this function was never released (the ring's next fetch "
                         "would overwrite it while it is in use, and its slot count drifts)", x.at)
        if x.name == "release":
            key = self.ev(x.args[0], s)
            if not (isinstance(key, tuple) and key[0] == "rslot"):
                self.err("release(the slot take() returned)", x.at)
            if key in s.released:
                self.err("release: this ring slot was already released", x.at)
            for (kind, u, _lo, _hi), (q, line) in s.l1.get(key, {}).items():
                if True:
                    if kind == "r" and s.vc[RISC].get(u, 0) < q:
                        self.hazard(("wait", 1 << COND_BIT[u]), f"release: the {u} may still read this ring slot (line {line}); the next fetch would "
                                 f"overwrite it (wait({WAIT_NAME[u]}) first)", x.at)
            s.released.add(key)
            s.taken = [t for t in s.taken if t != key]
        return None

    def lcall(self, x, s):
        fn = x.fn
        return self.call_body(fn, list(x.args), s, x.at)

    def call_body(self, fn, args, s, at):
        vals = [self.ev(v, s) for v in args]
        kw = fn.kw
        if kw:
            if s.cc:
                self.err(f"{fn.name} requires all SFPU lanes enabled, but condition codes are enabled here", at)
            for r in kw.get("lregs_in", ()):
                if s.lreg[r] is None:
                    self.err(f"{fn.name} reads LReg {r} (its lregs_in), which nothing wrote here", at)
            for r, v in kw.get("constants", {}).items():
                got = s.lreg[r][1] if s.lreg[r] else None
                if got != v:
                    self.err(f"{fn.name} needs LReg {r} = {v:#010x}; here it is {'unknown' if got is None else hex(got)}", at)
        saved = {r: s.lreg[r] for r in kw.get("preserve", ())}
        inner = {}
        for b, v, x in zip(fn.bindings, vals, args):
            inner[b.id] = v
            s.rng[b.id] = self.rng(x, s)
        old_env = s.env
        s.env = dict(old_env)
        s.env.update(inner)
        if kw:
            self.frames.append(Frame(fn, kw.get("lregs_in", ())))
        saved_cur = getattr(self, "cur", None)
        self.cur = fn
        self.block(fn.body, s)
        r = self.ev(fn.ret_x, s) if fn.ret_x is not None else None
        self.cur = saved_cur
        if kw:
            self.frames.pop()
        for b in fn.bindings:
            s.env.pop(b.id, None)
        s.env = {k: v for k, v in s.env.items() if k in old_env} | {k: old_env[k] for k in old_env if k not in s.env}
        for reg, v in saved.items():
            if s.lreg[reg] != v:
                self.err(f"{fn.name} must preserve LReg {reg} (its contract), but writes it", at)
        for reg in kw.get("lregs_out", ()):
            if s.lreg[reg] is None:
                self.err(f"{fn.name} leaves its output LReg {reg} undefined", at)
        return r


def check_lib(lib, m):
    """Check a library module, inserting the waits it is missing (module docstring); returns the
    inserted ones [((kind, ...), line)]."""
    inserted = []
    # one exported function at a time (a fix re-runs only it), then all of them (a fix inside a shared
    # helper reaches the others)
    order = [fn for fn in m.fns if fn.init or fn.engine] + [None]
    k = 0
    for _ in range(INFER_LIMIT):
        c = Checker(lib, m)
        c.inserted = inserted
        try:
            c.run(order[k])
            if order[k] is None:
                return inserted
            k += 1
            continue
        except NeedSync as e:
            if os.environ.get("TTR_TCHECK_DEBUG"):
                print("infer", e.fix, "at line", e.place[2], "for", e.msg[:150])
            c.apply(e)
    c.err("synchronization inference did not converge", None)

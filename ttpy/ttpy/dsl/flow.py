# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The value layer: value kernels scheduled and lowered to the effect surface.

A value kernel states values and how they are computed; where they live (L1 slots, Dst blocks), how deep
they are buffered, the Tensix init, the caller constants and when transfers are issued are this module's
decisions. One lowering covers every value kernel:

    for t in k.units(lookahead=1):                   # a pipelined loop (eltwise_binary, scale_tiles)
        x = k.noc.read(a.src[t], Fmt.Bf16)            # a tile value, read one item ahead
        y = scale_s(x, from_bits(a.scale))            # an @sfpu value function: a Dst value
        k.noc.write(pack(y, Fmt.Bf16), a.dst[t])      # the effect: the packed tile to DRAM

    for u in k.units(resident=flag):                 # a unit loop (softmax)
        xs = [k.noc.read(a.src[base + j], fmt) for j in range(n)]   # an array of tile values
        acc = fill()                                  # a library stream's value (precolored: A)
        for j in range(n):
            acc = smax(acc, xs[j])                    # loop-carried: updated in place
        ...

The IR: L1 values (Tile: a read tile, a scratch tile; Arr: arrays of tiles), Dst values
(Var: one value and its in-place updates, in a block fixed by a signature or a pack, or allocated), lazy
values (array elements, row broadcasts, run-time choices, FPU ops, packs) and the Tensix operations on Dst
values (Op: position, the Vars read and defined, the blocks written). One walker binds names (helpers
inlined, branches merged, conditions tracked) and emits each value statement where it stands; what needs
placement first is left in Holes. Placement is one pass per units loop (Lower.schedule): Dst blocks for
the loop's operations (fixed blocks reserved, the others in place where an input dies, else the lowest
free block), the loop's constants and streams, and, when the loop reads single tiles, its modulo
schedule (reads L items ahead into rings of L + 1 slots, the first L peeled before the loop, written
tiles through two-slot write rings). Arrays are placed by residency (all tiles in L1, read at the top of
the unit, or one slot re-read at each use; both under the host's run-time flag). The ordering inference,
the checks and the backend are the existing ones, so value kernels and effect kernels coexist.

Checks (compile errors naming the value): a value is bound once (an update `acc = f(acc, ...)` consumes it
and keeps its Dst block) and used; no operation overwrites the block of a value still used later; a Dst
operand is in the block its stream takes it in; a value defined under a run-time condition, and a stream
bound under one, is used only where the condition provably holds (a truth table over the kernel's flags);
arrays are defined by a loop over their whole length before use; the hints must fit (lookahead + 1 <= 8
slots, `@kernel(l1_budget=bytes)`, eight Dst blocks, four write transaction ids); one Tensix pipeline per
kernel, its init derived from the written tiles' formats.
"""

import ast
import copy
import struct

from .sfpu_streams import SIGNATURES

BLOCKS = ["W", "A", "S1", "S2", "M", "RB", "G", "B"]
CONST_REGS = ["LABS", "LRND", "LONEF"]
TILE_BYTES = {"Bf16": 2048, "Fp32": 4096, "Bfp8": 1088, "Bfp4": 576}
MAX_RING = 8
PROGRAM_SPILL = 4096  # bytes: a host program's body from the launch arguments, when longer than BRISC local RAM


def _err(msg, node):
    from .front import DslError

    return DslError(msg, node)


def _names(node):
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}


def _at(node, line):
    for n in ast.walk(node):
        if "lineno" in n._attributes:
            if not hasattr(n, "lineno") or getattr(n, "_vl_new", False):
                n.lineno, n.end_lineno, n.col_offset, n.end_col_offset = line, line, 0, 0
    return node


def _new(node):
    for n in ast.walk(node):
        if "lineno" in n._attributes and not hasattr(n, "lineno"):
            n._vl_new = True
    return node


def tmpl(src, line, **subst):
    """Statements parsed from `src` with the names in `subst` replaced by AST nodes (kept with their own
    source locations, so errors inside them point at the user's line); new nodes get `line`."""
    body = ast.parse(src).body
    for st in body:
        for n in ast.walk(st):
            for a in n._attributes:
                if hasattr(n, a):
                    delattr(n, a)

    class R(ast.NodeTransformer):
        def visit_Name(self, n):
            if n.id in subst:
                return copy.deepcopy(subst[n.id])
            return n

    out = []
    for st in body:
        st = R().visit(st)
        _new(st)
        out.append(_at(st, line))
    return out


def texpr(src, line, **subst):
    return tmpl(src, line, **subst)[0].value


def replace_name(node, name, by):
    node = copy.deepcopy(node)

    class R(ast.NodeTransformer):
        def visit_Name(self, n):
            return copy.deepcopy(by) if n.id == name else n

    return R().visit(node)

CONST_KW = dict(zip(("k_a", "k_b", "k_c"), CONST_REGS))
PROGRAM_BLOCKS = (0, 1, 2)  # a host program's operands: W, A, S1 (its result: W)  # a binding's caller constants
RISC_FNS = ("build_mask", "col0_record", "col0_expand")


def _true():
    return ast.Constant(value=True)


def _not(e):
    if isinstance(e, ast.UnaryOp) and isinstance(e.op, ast.Not):
        return e.operand
    return ast.UnaryOp(op=ast.Not(), operand=e)


def _and(cs):
    cs = [c for c in cs if not (isinstance(c, ast.Constant) and c.value is True)]
    if not cs:
        return _true()
    return cs[0] if len(cs) == 1 else ast.BoolOp(op=ast.And(), values=list(cs))


def _or(cs):
    return cs[0] if len(cs) == 1 else ast.BoolOp(op=ast.Or(), values=list(cs))


def _src(e):
    return ast.unparse(e)


# ---- conditions: a truth table over the kernel's flags ----------------------------------------------

class Logic:
    """Implication between run-time conditions. Names bound once at kernel level to a boolean expression
    are expanded; every other leaf (a flag field, a comparison, the loop's tile test) is an atom."""

    def __init__(self, defs, static):
        self.defs = defs
        self.static = static

    def expand(self, e, depth=0):
        if depth > 20:
            return e
        if isinstance(e, ast.Name) and e.id in self.defs:
            return self.expand(self.defs[e.id], depth + 1)
        if isinstance(e, ast.BoolOp):
            return ast.BoolOp(op=e.op, values=[self.expand(v, depth) for v in e.values])
        if isinstance(e, ast.UnaryOp) and isinstance(e.op, ast.Not):
            return ast.UnaryOp(op=e.op, operand=self.expand(e.operand, depth))
        if isinstance(e, ast.Compare) and len(e.ops) == 1 and isinstance(e.ops[0], ast.NotEq):
            return ast.UnaryOp(op=ast.Not(), operand=ast.Compare(left=e.left, ops=[ast.Eq()],
                                                                  comparators=e.comparators))
        return e

    def atoms(self, e, out):
        if isinstance(e, ast.BoolOp):
            for v in e.values:
                self.atoms(v, out)
        elif isinstance(e, ast.UnaryOp) and isinstance(e.op, ast.Not):
            self.atoms(e.operand, out)
        elif isinstance(e, ast.Constant):
            pass
        elif self.static(e) is None:
            out.setdefault(ast.dump(e), len(out))

    def ev(self, e, idx, bits):
        if isinstance(e, ast.BoolOp):
            vals = (self.ev(v, idx, bits) for v in e.values)
            return all(vals) if isinstance(e.op, ast.And) else any(vals)
        if isinstance(e, ast.UnaryOp) and isinstance(e.op, ast.Not):
            return not self.ev(e.operand, idx, bits)
        if isinstance(e, ast.Constant):
            return bool(e.value)
        s = self.static(e)
        if s is not None:
            return bool(s)
        return bool(bits >> idx[ast.dump(e)] & 1)

    def _rows(self, es):
        es = [self.expand(e) for e in es]
        idx = {}
        for e in es:
            self.atoms(e, idx)
        if len(idx) > 16:
            return None, es, idx
        return range(1 << len(idx)), es, idx

    def implies(self, path, c):
        rows, es, idx = self._rows(list(path) + [c])
        if rows is None:
            return False
        for bits in rows:
            if all(self.ev(p, idx, bits) for p in es[:-1]) and not self.ev(es[-1], idx, bits):
                return False
        return True

    def sat(self, path):
        rows, es, idx = self._rows(list(path))
        if rows is None:
            return True
        return any(all(self.ev(p, idx, bits) for p in es) for bits in rows)


# ---- values ----------------------------------------------------------------------------------------

class Var:
    """A Dst variable: one value and its in-place updates, in one block. The block is given (a library
    stream's signature, a pack: W) or None until the placement pass allocates one."""

    def __init__(self, name, block, node):
        self.name, self.block, self.node = name, block, node
        self.defs, self.uses = [], []  # (position, node)


class Dst:
    def __init__(self, var, cond, emit=None):
        self.var, self.cond, self.emit = var, cond, emit  # emit: (body list, Hole) where its run starts


class Arr:
    """An array of tile values: 'read' (tiles read from a tensor), 'def' (defined element by element),
    'rows' (ROW_MAJOR rows of 32 datums, compacted for row broadcasts)."""

    def __init__(self, name, kind, node, length, fmt, cond, resident):
        self.name, self.kind, self.node, self.length, self.fmt = name, kind, node, length, fmt
        self.cond, self.resident = cond, resident
        self.slot = None
        self.src = None  # read: (index variable, source AST)
        self.defined = kind != "def"
        self.used = False
        self.stage = None


class Tile:
    """An L1 tile value: a scratch slot (`slot`) or a view (`place`). A tile read in a pipelined loop
    (`read`: its source and the line of its statement) has its place set by the loop's schedule."""

    def __init__(self, name, node, place, fmt, cond, slot=None, kernel_level=False):
        self.name, self.node, self.place, self.fmt, self.cond = name, node, place, fmt, cond
        self.slot, self.kernel_level = slot, kernel_level
        self.eager = None  # kernel-level tiles used in Dst: (hole, value) of their one unpack
        self.used = False
        self.read = None


class Hole:
    """Statements placed later (the init, bindings, slot acquires, emission waiting for placement)."""

    def __init__(self, line=None):
        self.stmts = []
        self.line = line


class Binding:
    """A stream binding `s = k.stream(spec) if c else ...`: alternatives (conditions, spec node)."""

    def __init__(self, name, node, alts):
        self.name, self.node, self.alts = name, node, alts


class Sig:
    def __init__(self, name, kind, params, results):
        self.name, self.kind, self.params, self.results = name, kind, params, results  # params: (pname, block, read cond)


class Loop:
    def __init__(self, start):
        self.start, self.end = start, None


class Op:
    """A Tensix operation on Dst values at a program position: the Vars it reads (`ins`) and defines
    (`outs`, and the unpacks of its L1 operands), and blocks it writes otherwise (`extra`: a library
    stream's unpacked operands). The input of Dst placement and of the overwrite check; `fill` emits it once
    its blocks are placed."""

    def __init__(self, pos, ins, outs, what, node, fill=None):
        self.pos, self.ins, self.outs, self.what, self.node, self.fill = pos, ins, outs, what, node, fill
        self.unpacks = []  # (L1 tile, its Var)
        self.extra = set()
        self.hprog = False  # a host-built program (its stream is the program's binding)

    def defines(self):
        return self.outs + [v for _, v in self.unpacks]


class Sched:
    """The schedule state of a units loop: its Tensix operations (Dst placement), and when it is pipelined
    (`lookahead=`, or tile reads) its tile reads (issued `la` items ahead), write rings and L1 charges."""

    def __init__(self, st, la, pipelined):
        self.st, self.la, self.pipelined = st, la, pipelined
        self.reads = []  # (tile, hole at its statement)
        self.ops = []
        self.unpacked = {}  # id(tile) -> the Var of its unpack (once per iteration)
        self.rings = []  # the write rings' statements (two slots and the ring each)
        self.charges = []  # (value name, node, slots, fmt): the L1 budget, in placement order


# ---- the lowering ----------------------------------------------------------------------------------

def applies(front, fn):
    """A value kernel: tile reads bound to names, @sfpu value functions or bound streams called on values,
    or a units loop with a schedule hint (effect kernels pass through)."""
    k = fn.args.args[0].arg
    for n in ast.walk(fn):
        if isinstance(n, ast.Assign) and isinstance(n.value, ast.Call) and ast.unparse(n.value.func).endswith("noc.read"):
            return True
        if isinstance(n, ast.Call) and ast.unparse(n.func) in front.sfpu_fns:
            return True
    bound = set()
    for n in ast.walk(fn):
        if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name) and \
                any(isinstance(c, ast.Call) and ast.unparse(c.func) == f"{k}.stream" for c in ast.walk(n.value)):
            bound.add(n.targets[0].id)
    for n in ast.walk(fn):
        if isinstance(n, ast.Call):
            if isinstance(n.func, ast.Name) and n.func.id in bound:
                return True
            if isinstance(n.func, ast.Call) and not ast.unparse(n.func.func).startswith(f"{k}."):
                return True
            if ast.unparse(n.func) == f"{k}.units" and n.keywords:
                return True
    return False


class Lower:
    """The lowering of one value kernel (lower() is the entry)."""

    def __init__(self, front, fn):
        self.f = front
        self.fn = fn
        self.k = fn.args.args[0].arg
        self.used_names = {n.id for n in ast.walk(fn) if isinstance(n, ast.Name)} | \
            {n.name for n in ast.walk(fn) if isinstance(n, ast.FunctionDef)} | set(front.sfpu_fns)
        # kernel-level names bound only to be a binding's caller constant (k_a=name): the binding takes the
        # expression, the statement is dropped
        top = {st.targets[0].id for st in fn.body if isinstance(st, ast.Assign) and len(st.targets) == 1 and
               isinstance(st.targets[0], ast.Name)}
        self.drop_plain = {kw.value.id for n in ast.walk(fn) if isinstance(n, ast.Call) and _src(n.func) == f"{self.k}.stream"
                           for kw in n.keywords if kw.arg in CONST_KW and isinstance(kw.value, ast.Name) and
                           kw.value.id in top}
        self.sched = None  # the units loop being lowered
        self.run = None  # the Hole of the current Tensix run's first operation
        self.pipeline = None  # the Tensix pipeline: ("sfpu", pack fmt) / ("fpu", x fmt, y fmt, out fmt)
        self.init_done = False
        self.budget = None
        self.l1_bytes = 0
        self.over = None
        deco = [d for d in fn.decorator_list if isinstance(d, ast.Call) and getattr(d.func, "id", None) == "kernel"]
        for kw in deco[0].keywords if deco else []:
            if kw.arg == "l1_budget":
                self.budget = front.const_eval(kw.value)
                if self.budget is None:
                    raise _err("l1_budget=: a compile-time number of bytes", kw.value)
        self.bindings = {}
        self.consts = {}  # register -> (bits AST, node)
        self.bool_defs = {}
        self.plain_helpers = {}
        self.value_helpers = {}
        self.groups = set()
        self.pos = 0
        self.vars = []
        self.loops = []
        self.ops = []  # every Tensix operation on Dst values (Op), in program order
        self.decls = []  # (statements, names they depend on)
        self.pre_loop = Hole()
        self.binding_hole = Hole()
        self.cbind = {}  # compiler-bound streams: key -> (name, spec src, [conditions])
        self.first_tensix = None
        self.top_i = 0
        self.rings = {}
        self.scratch = []  # [name, fmt dump, free]
        self.rec_slots = []
        self.expand = None
        self.units_loop = None
        self.env = [{}]
        self.args_name = None
        self.resident = None
        self.loop_assigned = set()
        self.slot_names = set()
        self.tbs = {}
        self.unit_var = None
        self.static_defs = {}
        self.loop_stack = []  # (loop, its range bound) of the value loops being lowered
        self.pending_arrays = []  # (array, the loop defining its elements)
        self.risc_inlined = set()  # plain helpers inlined as RISC value functions (their definitions dropped)
        self.hprogs = {}  # name -> (its k.program(prologue, body) call, its spill slot once placed)
        self.stmt_i = 0  # the top-level statement of the units loop's body being lowered

    def fresh(self, base):
        n, i = base, 1
        while n in self.used_names:
            i += 1
            n = f"{base}{i}"
        self.used_names.add(n)
        return n

    def static(self, e):
        for _ in range(6):
            names = _names(e) & set(self.static_defs)
            if not names:
                break
            for n in names:
                e = replace_name(e, n, self.static_defs[n])
        v = self.f.static_eval(e)
        return v if isinstance(v, bool) else None

    # ---- names ----
    def lookup(self, name):
        for s in reversed(self.env):
            if name in s:
                return s[name]
        return None

    def bind(self, name, v):
        self.env[-1][name] = v

    def subst(self, node):
        """An AST with the plain (substituted) parameters of the value helpers being inlined replaced."""
        node = copy.deepcopy(node)
        for s in reversed(self.env):
            for name, v in s.items():
                if isinstance(v, tuple) and v[0] == "ast":
                    node = replace_name(node, name, v[1])
        return node

    # ---- the kernel body ----
    def lower(self):
        body = self.fn.body
        self.logic = Logic(self.bool_defs, self.static)
        out = []
        last_binding = None
        for i, st in enumerate(body):
            self.top_i = len(out)
            if isinstance(st, ast.Expr) and isinstance(st.value, ast.Constant):
                out.append(st)
                continue
            if isinstance(st, ast.Assign) and isinstance(st.value, ast.Attribute) and self.f.is_k(st.value.value) \
                    and st.value.attr == "args":
                self.args_name = st.targets[0].id
            self.note_bool(st)
            self.note_decl(st)
            if self.hprog_binding(st):
                continue
            b = self.binding_stmt(st)
            if b is not None:
                out.append(b)
                last_binding = len(out)
                continue
            if isinstance(st, ast.FunctionDef):
                if self.is_value_helper(st):
                    self.value_helpers[st.name] = st
                    continue
                self.plain_helpers[st.name] = st
                out.append(st)
                continue
            if isinstance(st, ast.For) and self.is_units(st):
                self.top_i = len(out)
                out.append(self.pre_loop)
                self.top_i = len(out)
                out.append(self.units(st))
                continue
            if isinstance(st, ast.If) and self.static(st.test) is not None:
                taken = st.body if self.static(st.test) else st.orelse
                for s2 in taken:
                    b = self.binding_stmt(s2)
                    if b is not None:
                        out.append(b)
                        last_binding = len(out)
                        continue
                    if isinstance(s2, ast.FunctionDef) and self.is_value_helper(s2):
                        self.value_helpers[s2.name] = s2
                        continue
                    if isinstance(s2, ast.Assign) and isinstance(s2.value, ast.Call) and \
                            ast.unparse(s2.value.func) == f"{self.k}.group":
                        self.groups.add(s2.targets[0].id)
                    self.note_decl(s2)
                    self.top_i = len(out)
                    out += self.stmt(s2, [])
                continue
            if isinstance(st, ast.If) and self.static(st.test) is not None and not self.has_values(st):
                for s2 in (st.body if self.static(st.test) else st.orelse):
                    if isinstance(s2, ast.Assign) and isinstance(s2.value, ast.Call) and \
                            ast.unparse(s2.value.func) == f"{self.k}.group":
                        self.groups.add(s2.targets[0].id)
                out.append(st)
                continue
            out += self.stmt(st, [])
        if self.units_loop is None:
            raise _err(f"a value kernel streams its values through `for u in {self.k}.units(...)`", self.fn)
        self.check_dst()
        self.check_used()
        # compiler-bound streams after the kernel's own bindings, the init and the caller constants before
        # the first Tensix operation, the L1 slots where their sizes are known
        for name, spec, conds in self.cbind.values():
            line = self.cbind_line
            guard = self.simplify(conds)
            if guard is None:
                self.binding_hole.stmts += _floats(tmpl(f"{name} = {self.k}.stream({spec})", line))
            else:
                self.binding_hole.stmts += _floats(tmpl(f"{name} = {self.k}.stream({spec}) if G else NONE", line, G=guard))
        out.insert(last_binding if last_binding is not None else 0, self.binding_hole)
        if self.first_tensix is not None and not self.init_done:
            at = self.first_tensix + (1 if last_binding is not None and last_binding <= self.first_tensix else 0)
            out[at:at] = _floats(self.init(self.init_line))
        out = [st for st in out if not (isinstance(st, ast.FunctionDef) and st.name in self.risc_inlined)]
        out = self.place_decls(out)
        out = self.flatten(out)
        self.fix_lines(out, self.fn.lineno)
        return out

    def init(self, line):
        """The Tensix init (its modes from the values' formats) and the caller constants set once."""
        if self.pipeline is None:
            raise _err("SFPU work and no packed tile written out: the pipeline's pack format is the written "
                       "tiles'", self.fn)
        self.init_done = True
        p = self.pipeline
        if p[0] == "sfpu":
            out = tmpl(f"{self.k}.sfpu_init(F)", line, F=p[1])
        elif p[0] == "unary":
            out = tmpl(f"{self.k}.unary_init(X, Z)", line, X=p[1], Z=p[2])
        elif p[0] == "fpu32":
            out = tmpl(f"{self.k}.fpu32_init(X, Y, Z)", line, X=p[1], Y=p[2], Z=p[3])
        else:
            out = tmpl(f"{self.k}.fpu_init(X, Y, Z)", line, X=p[1], Y=p[2], Z=p[3])
        for reg, (bits, node) in self.consts.items():
            out += tmpl(f"set_const({reg}, B)", line, B=bits)
        return out

    def want_pipeline(self, p, node):
        """One Tensix pipeline per kernel, typestate from the values: SFPU work packing the first written
        tile's format, or FPU eltwise work with fixed operand and output formats."""
        if self.pipeline is None:
            self.pipeline = p
            return
        if p[0] != self.pipeline[0]:
            raise _err(f"one Tensix pipeline per kernel: this {p[0].upper()} work follows {self.pipeline[0].upper()} "
                       "work", node)
        if p[0] in ("fpu", "fpu32", "unary") and [ast.dump(x) for x in p[1:]] != [ast.dump(x) for x in self.pipeline[1:]]:
            raise _err(f"the {'FPU' if p[0] == 'fpu' else 'unary'} pipeline's formats are fixed per kernel: every "
                       f"{'eltwise' if p[0] == 'fpu' else 'program'} has the same operand and output formats", node)

    def fix_lines(self, body, lo):
        """Statement lines in order (the backend is line-preserving: a statement's line is where its C++
        goes). Statements the compiler placed (declarations, bindings, the init, the unit's reads) take the
        line of the next statement; any other statement before the current line moves onto it."""
        for i, s in enumerate(body):
            if not hasattr(s, "lineno"):
                _set_lines(s, lo)
            elif getattr(s, "_float", False):
                nxt = next((t.lineno for t in body[i + 1:] if not getattr(t, "_float", False) and hasattr(t, "lineno")), lo)
                _set_lines(s, max(lo, nxt))
            elif s.lineno < lo:
                _set_lines(s, lo)
            else:
                end = s.lineno
                for field in ("body", "orelse"):
                    sub = getattr(s, field, None)
                    if isinstance(sub, list) and sub and not isinstance(s, ast.FunctionDef):
                        self.fix_lines(sub, s.lineno)
                        end = max(end, max(x.end_lineno or x.lineno for x in sub))
                s.end_lineno = max(s.end_lineno or s.lineno, end)
            lo = max(lo, s.end_lineno or s.lineno)

    def simplify(self, conds):
        """A short condition equal to the disjunction of the conjunctions `conds` (None: always): conjuncts
        and disjuncts dropped while the truth table stays the same."""
        if not conds or any(not c for c in conds):
            return None
        full = _or([_and(c) for c in conds])
        ds = [list(c) for c in conds]

        def same(cand):
            e = _or([_and(c) for c in cand]) if cand else ast.Constant(value=False)
            return self.logic.implies([full], e) and self.logic.implies([e], full)

        for d in ds:
            for c in list(d):
                trial = [x if x is not d else [y for y in d if y is not c] for x in ds]
                if len(d) > 1 and same(trial):
                    d.remove(c)
        uniq = []
        for d in ds:
            if all(ast.dump(_and(d)) != ast.dump(_and(u)) for u in uniq):
                uniq.append(d)
        for d in list(uniq):
            rest = [u for u in uniq if u is not d]
            if rest and same(rest):
                uniq = rest
        return _or([_and(c) for c in uniq])

    def flatten(self, xs):
        out = []
        for x in xs:
            if isinstance(x, Hole):
                out += self.flatten(x.stmts)
                continue
            for field in ("body", "orelse"):
                if hasattr(x, field) and isinstance(getattr(x, field), list) and not isinstance(x, ast.FunctionDef):
                    setattr(x, field, self.flatten(getattr(x, field)))
            out.append(x)
        return out

    def place_decls(self, out):
        """Each L1 declaration right after the last top-level statement defining a name its size uses, so the
        first unit's prefetched reads overlap the setup."""
        assigned = []
        for st in out:
            names = set()
            if isinstance(st, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
                for n in ast.walk(st):
                    if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
                        names.add(n.id)
            assigned.append(names)
        at = {}
        first = next((i + 1 for i, names in enumerate(assigned) if self.args_name in names), 0)
        # after the kernel's checks of its arguments (a read must not run before its sizes are checked)
        for i, st in enumerate(out[:self.units_index(out)]):
            if isinstance(st, ast.Assert) or (isinstance(st, ast.If) and st.body and
                                              all(isinstance(x, ast.Assert) for x in st.body)):
                first = max(first, i + 1)
        # slots whose size differs between the cores (it depends on a `varying` launch field) go after every
        # slot of the kernel's own: peers address a group mailbox at the same L1 offset on every member
        vary, last_l1 = set(), first
        for i, st in enumerate(out[:self.units_index(out)]):
            if isinstance(st, Hole):
                continue
            if isinstance(st, ast.Assign):
                refs = {n.attr for n in ast.walk(st.value) if isinstance(n, ast.Attribute) and
                        isinstance(n.value, ast.Name) and n.value.id == self.args_name}
                if refs & self.f.varying or _names(st.value) & vary:
                    vary |= assigned[i]
            if any(isinstance(c, ast.Call) and (_src(c.func).startswith(f"{self.k}.l1.") or
                                                _src(c.func) == f"{self.k}.group") for c in ast.walk(st)):
                last_l1 = i + 1
        for stmts, deps in self.decls:
            pos = first
            for i, names in enumerate(assigned):
                if names & deps:
                    pos = i + 1
            if deps & vary:
                pos = max(pos, last_l1)
            if pos > self.units_index(out):
                pos = self.units_index(out)
            at.setdefault(pos, []).extend(stmts)
        res = []
        for i in range(len(out) + 1):
            for s in at.get(i, []):
                res.append(s)
            if i < len(out):
                res.append(out[i])
        return res

    def units_index(self, out):
        for i, st in enumerate(out):
            if st is self.pre_loop:
                return i
        return len(out)

    def note_bool(self, st):
        if isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name):
            v = st.value
            if isinstance(v, (ast.BoolOp, ast.Compare)) or (isinstance(v, ast.UnaryOp) and isinstance(v.op, ast.Not)) \
                    or (isinstance(v, ast.Attribute) and _src(v).startswith(f"{self.args_name}.flags")) \
                    or (isinstance(v, ast.Attribute) and isinstance(v.value, ast.Name) and v.value.id in self.bool_defs.get("__flags__", ())):
                self.bool_defs[st.targets[0].id] = v
            if isinstance(v, ast.Attribute) and _src(v) == f"{self.args_name}.flags":
                self.bool_defs.setdefault("__flags__", set()).add(st.targets[0].id)

    def has_values(self, st):
        for n in ast.walk(st):
            if isinstance(n, ast.Call) and self.is_value_call(n):
                return True
            if isinstance(n, ast.ListComp):
                return True
        return False

    def is_value_call(self, c):
        fname = _src(c.func)
        if isinstance(c.func, ast.Name) and (c.func.id in self.bindings or c.func.id in self.value_helpers or
                                             c.func.id in RISC_FNS or c.func.id in ("pack", "bcast_rows", "eltwise",
                                                                                    "unpacked") or
                                             c.func.id in self.f.sfpu_fns or c.func.id in self.hprogs):
            return True
        if fname == f"{self.k}.noc.read_rows" or (fname == f"{self.k}.noc.read" and _tile_read_call(c)):
            return True
        if isinstance(c.func, ast.Name):
            v = self.lookup(c.func.id)
            if isinstance(v, tuple) and v[0] == "stream":
                return True
        if isinstance(c.func, ast.Call) and isinstance(c.func.func, ast.Name) and c.func.func.id in self.plain_helpers:
            return True
        if self.is_risc_fn(c):
            return True
        if isinstance(c.func, ast.Attribute) and c.func.attr == "exchange" and isinstance(c.func.value, ast.Name) and \
                c.func.value.id in self.groups:
            return True
        return False

    def is_risc_fn(self, c):
        """A plain helper called on a tile value: a RISC value function (risc_fn)."""
        return isinstance(c.func, ast.Name) and c.func.id in self.plain_helpers and bool(c.args) and \
            self.is_value_expr(c.args[0])

    def is_value_helper(self, fdef):
        for n in ast.walk(fdef):
            if isinstance(n, ast.Call) and self.is_value_call(n):
                return True
        return False

    def is_units(self, st):
        it = st.iter
        return isinstance(it, ast.Call) and _src(it.func) == f"{self.k}.units"

    # ---- stream bindings ----
    def hprog_binding(self, st):
        """op = k.program(prologue, body): a host-built SFPU program (Words launch arguments) as a value function;
        the compiler copies it once in the prologue of the loop that runs it (with an L1 spill slot)."""
        progs = (f"{self.k}.program", f"{self.k}.program_from")
        if not (isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name) and
                any(isinstance(c, ast.Call) and _src(c.func) in progs for c in ast.walk(st.value))):
            return False

        def check(e):
            if isinstance(e, ast.IfExp):
                check(e.body)
                check(e.orelse)
                return
            if isinstance(e, ast.Call) and _src(e.func) == progs[0] and len(e.args) == 2 and not e.keywords:
                return
            if isinstance(e, ast.Call) and _src(e.func) == progs[1] and len(e.args) == 4 and not e.keywords and \
                    self.f.const_eval(e.args[3]) is not None:
                return
            raise _err(f"op = {self.k}.program(prologue, body): a host-built SFPU program from two Words launch "
                       f"arguments, a value function op(x, ...); {self.k}.program_from(buffer, n_prologue, n, max_bytes): "
                       "one of n words read from a buffer (`X if c else Y` chooses at run time)", e)

        check(st.value)
        self.hprogs[st.targets[0].id] = (st.value, None)
        self.used_names.add(st.targets[0].id)
        return True

    def binding_stmt(self, st):
        if not (isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name)):
            return None
        if not any(isinstance(c, ast.Call) and _src(c.func) == f"{self.k}.stream" for c in ast.walk(st.value)):
            return None
        name = st.targets[0].id
        alts = []

        def walk(e, conds):
            if isinstance(e, ast.IfExp):
                s = self.static(e.test)
                if s is not None:
                    return walk(e.body if s else e.orelse, conds)
                walk(e.body, conds + [e.test])
                walk(e.orelse, conds + [_not(e.test)])
                return
            if isinstance(e, ast.Name) and e.id == "NONE":
                return
            if isinstance(e, ast.Call) and _src(e.func) == f"{self.k}.stream":
                if len(e.args) != 1:
                    raise _err(f"{self.k}.stream(streams.NAME...): one stream", e)
                for kw in e.keywords:
                    if kw.arg not in CONST_KW:
                        raise _err(f"{self.k}.stream(spec, k_a=, k_b=, k_c=): the caller constants the stream runs with",
                                   kw.value)
                    bits = self.bits(self.resolve_plain(kw.value))
                    reg = CONST_KW[kw.arg]
                    if reg in self.consts and ast.dump(self.consts[reg][0]) != ast.dump(bits):
                        raise _err(f"{name}: caller constant {kw.arg} differs from the one bound at line "
                                   f"{self.consts[reg][1].lineno} (one value per kernel)", kw.value)
                    self.consts.setdefault(reg, (bits, kw.value))
                alts.append((conds, e.args[0], e))
                return
            raise _err("a stream binding: k.stream(streams.NAME...), `X if c else Y`, NONE", e)

        walk(st.value, [])
        self.bindings[name] = Binding(name, st, alts)

        class Strip(ast.NodeTransformer):
            def visit_Call(s2, c):
                s2.generic_visit(c)
                if _src(c.func) == f"{self.k}.stream":
                    c.keywords = []
                return c

        st2 = Strip().visit(copy.deepcopy(st))
        self.used_names.add(name)
        return st2

    def resolve_plain(self, e):
        """Names bound at kernel level to a plain expression used only as a stream's caller constant."""
        if isinstance(e, ast.Name):
            for st in self.fn.body:
                if isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name) and \
                        st.targets[0].id == e.id:
                    return st.value
        return e

    def bits(self, e):
        if isinstance(e, ast.Call) and getattr(e.func, "id", None) == "from_bits" and len(e.args) == 1:
            return e.args[0]
        if isinstance(e, ast.Constant) and isinstance(e.value, float):
            n = ast.Constant(value=struct.unpack("<I", struct.pack("<f", e.value))[0])
            return ast.copy_location(n, e)
        n = ast.Call(func=ast.Name(id="bits", ctx=ast.Load()), args=[e], keywords=[])
        ast.copy_location(n, e)
        ast.copy_location(n.func, e)
        return n

    def sig(self, spec, node):
        """The signature of a bound stream's spec (streams.NAME, streams.NAME(kw=...), streams.NAME[i])."""
        kws, idx = {}, None
        e = spec
        if isinstance(e, ast.Call):
            kws = {kw.arg: kw.value for kw in e.keywords}
            e = e.func
        elif isinstance(e, ast.Subscript):
            idx = e.slice
            e = e.value
        if not (isinstance(e, ast.Attribute) and isinstance(e.value, ast.Name) and e.value.id == "streams"):
            raise _err("a stream spec: streams.NAME, streams.NAME(...), streams.NAME[i]", spec)
        name = e.attr
        if name not in SIGNATURES:
            raise _err(f"streams.{name} has no value signature (sfpu_streams.SIGNATURES): it is not a value function",
                       spec)
        kind, params, results = SIGNATURES[name][:3]
        if len(SIGNATURES[name]) > 3:
            cover = ast.parse(SIGNATURES[name][3], mode="eval").body
            for p in {n.id for n in ast.walk(cover) if isinstance(n, ast.Name)}:
                cover = replace_name(cover, p, kws.get(p, ast.Constant(value=False)))
            if self.static(cover) is False or (self.static(cover) is None and not self.logic.implies([], cover)):
                raise _err(f"streams.{name}: this entry has no value signature (covered: {SIGNATURES[name][3]})", spec)

        def block(b):
            if isinstance(b, str):
                return BLOCKS.index(b)
            if b[0] == "idx":
                i = self.f.const_eval(idx) if idx is not None else None
                if i is None:
                    raise _err(f"streams.{name}[i]: its block depends on i, a compile-time index here", spec)
                return BLOCKS.index(b[1][i])
            v = kws.get(b[1])
            s = None if v is None else self.static(v)
            if s is None:
                raise _err(f"streams.{name}({b[1]}=...): its block depends on {b[1]}, a compile-time flag here", spec)
            return BLOCKS.index(b[2][int(s)])

        ps = []
        for p in params:
            rc = _true()
            if len(p) == 3:
                rc = kws.get(p[2], ast.Constant(value=False))
            ps.append((p[0], block(p[1]), rc))
        return Sig(name, kind, ps, [block(r) for r in results])

    # ---- statements ----
    def stmt(self, st, path):
        """The lowered statements of st (a list; Holes allowed). A Tensix run (where a written value's slot
        is acquired) ends at any statement other than a value assignment, and around loops and branches."""
        if isinstance(st, ast.Expr) and isinstance(st.value, ast.Constant):
            return []
        if not (isinstance(st, ast.Assign) and self.is_value_assign(st)):
            self.run = None
        out = self.stmt1(st, path)
        if isinstance(st, (ast.For, ast.If)):
            self.run = None
        return out

    def stmt1(self, st, path):
        if isinstance(st, ast.FunctionDef):
            if self.is_value_helper(st):
                self.value_helpers[st.name] = st
                return []
            self.plain_helpers[st.name] = st
            return [st]
        if isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name) and \
                st.targets[0].id in self.drop_plain and not self.env[1:]:
            return []
        if isinstance(st, ast.For):
            if self.is_units(st):
                raise _err("one units loop per kernel", st)
            if self.has_values(st):
                return self.inner_loop(st, path)
            self.check_plain(st)
            return [st]
        if isinstance(st, ast.If):
            s = self.static(st.test)
            if s is not None:
                out = []
                for s2 in (st.body if s else st.orelse):
                    out += self.stmt(s2, path)
                return out
            if not self.has_values(st):
                self.check_plain(st)
                return [self.subst(st)]
            return self.branch(st, path)
        if isinstance(st, ast.Assign) and self.is_value_assign(st):
            return self.assign(st, path)
        if isinstance(st, ast.Expr) and isinstance(st.value, ast.Call) and _src(st.value.func) == f"{self.k}.noc.write" \
                and st.value.args and self.is_value_expr(st.value.args[0]):
            return self.write(st, path)
        if isinstance(st, ast.Return):
            raise _err("return in a value region: only value helpers return (their value)", st)
        self.check_plain(st)
        return [self.subst(st)]

    def check_plain(self, st):
        for n in ast.walk(st):
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load):
                v = self.lookup(n.id)
                if v is not None and not (isinstance(v, tuple) and v[0] in ("ast", "stream")):
                    raise _err(f"{n.id} is a value: values are used by value operations (streams, pack, writes), not "
                               "by plain code", n)
            if isinstance(n, ast.Call) and self.is_value_call(n):
                raise _err("a value operation in plain code (its result is a value: bind it to a name)", n)

    def is_value_assign(self, st):
        if len(st.targets) != 1:
            return False
        t = st.targets[0]
        if isinstance(t, ast.Subscript):
            return isinstance(t.value, ast.Name) and isinstance(self.lookup(t.value.id), Arr)
        if isinstance(t, ast.Tuple):
            return self.is_value_expr(st.value)
        return self.is_value_expr(st.value)

    def is_value_expr(self, e):
        if isinstance(e, ast.Call):
            return self.is_value_call(e)
        if isinstance(e, ast.ListComp):
            return True
        if isinstance(e, ast.BinOp) and isinstance(e.op, ast.Mult) and isinstance(e.left, ast.List) and \
                len(e.left.elts) == 1 and isinstance(e.left.elts[0], ast.Constant) and e.left.elts[0].value is None:
            return True
        if isinstance(e, ast.IfExp):
            return any(self.is_value_expr(x) for x in (e.body, e.orelse))
        if isinstance(e, ast.BinOp) and isinstance(e.op, (ast.Add, ast.Sub)):
            return all(self.is_value_expr(x) for x in (e.left, e.right))
        if isinstance(e, ast.Name):
            v = self.lookup(e.id)
            return v is not None and not (isinstance(v, tuple) and v[0] in ("ast", "stream"))
        if isinstance(e, ast.Subscript) and isinstance(e.value, ast.Name):
            return isinstance(self.lookup(e.value.id), Arr)
        return False

    # ---- the units loop ----
    def units(self, st):
        if self.units_loop is not None:
            raise _err("one units loop per kernel", st)
        if not isinstance(st.target, ast.Name):
            raise _err(f"for u in {self.k}.units(...)", st)
        self.units_loop = st
        res, la = _true(), None
        if len(st.iter.args) > 1:
            raise _err(f"{self.k}.units(n, lookahead=, resident=): the core's units, or n units 0..n", st.iter)
        for kw in st.iter.keywords:
            if kw.arg == "lookahead":
                la = self.f.const_eval(kw.value)
                if la is None:
                    raise _err("k.units(lookahead=n): n a compile-time number of items read ahead", kw.value)
                continue
            if kw.arg != "resident":
                raise _err("k.units(lookahead=n, resident=flag): how far its tile reads run ahead, where its arrays "
                           "live", kw.value)
            res = kw.value
            s = self.static(res)
            if s is not None:
                res = ast.Constant(value=s)
        if self.args_name is None:
            raise _err("units(): `a = k.args` first", st)
        self.resident = res
        self.unit_var = st.target.id
        a = ast.Name(id=self.args_name, ctx=ast.Load())
        # the units: n units 0..n (k.units(n)), or the core's first..first + count
        if st.iter.args:
            self.unit_range = (ast.Constant(value=0), st.iter.args[0])
        else:
            self.unit_range = (texpr("A.first", st.lineno, A=a), texpr("A.count", st.lineno, A=a))
        self.stmt_assigns = [self.assigned(s2) for s2 in st.body]
        self.written_names = {c.args[0].id for c in ast.walk(st) if isinstance(c, ast.Call) and
                              _src(c.func) == f"{self.k}.noc.write" and c.args and isinstance(c.args[0], ast.Name)}
        self.loop_assigned = {n.id for n in ast.walk(st) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
        self.loop_assigned |= set().union(*self.stmt_assigns) if self.stmt_assigns else set()
        self.plain_defs = {}
        for s2 in st.body:
            if isinstance(s2, ast.Assign) and len(s2.targets) == 1 and isinstance(s2.targets[0], ast.Name):
                self.plain_defs[s2.targets[0].id] = s2.value
        self.env.append({})
        self.unit_depth = len(self.env)
        self.sched = Sched(st, la or 0, la is not None or self.tile_reads(st))
        lp = Loop(self.pos)
        self.loops.append(lp)
        self.unit_top = []  # the arrays' reads at the top of the unit
        body = []
        self.after = []  # a Hole after each top-level statement of the body (reads of the next unit)
        for i, s2 in enumerate(st.body):
            if isinstance(s2, ast.Assign) and len(s2.targets) == 1 and isinstance(s2.targets[0], ast.Name) and \
                    not self.is_value_assign(s2):
                self.plain_defs[s2.targets[0].id] = s2.value
            self.stmt_i = i
            body += self.stmt(s2, [])
            h = Hole()
            body.append(h)
            self.after.append(h)
        lp.end = self.pos
        self.pos += 1
        for n, v in self.env[-1].items():
            if isinstance(v, Tile) and v.read is not None and not v.used:
                raise _err(f"{n} is never used: a value nobody reads (delete it, or write it out)", v.node)
        self.env.pop()
        self.pre_loop.stmts += _floats(self.schedule())
        self.sched = None
        it = copy.deepcopy(st.iter)
        it.keywords = []
        if it.args:
            it = texpr("range(N)", st.lineno, N=it.args[0])
        loop = ast.For(target=st.target, iter=it, body=self.unit_top + body, orelse=[], type_comment=None)
        ast.copy_location(loop, st)
        loop.end_lineno = st.end_lineno
        return loop

    def assigned(self, st):
        """The names a statement assigns: stored names, the lists whose elements it stores, and what the plain
        helpers it calls assign (their nonlocal names and the outer lists they store into)."""
        out = set()
        for n in ast.walk(st):
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
                out.add(n.id)
            if isinstance(n, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
                for t in (n.targets if isinstance(n, ast.Assign) else [n.target]):
                    while isinstance(t, ast.Subscript):
                        t = t.value
                    if isinstance(t, ast.Name):
                        out.add(t.id)
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in self.plain_helpers:
                h = self.plain_helpers[n.func.id]
                local = {a.arg for a in h.args.args} | {x.id for x in ast.walk(h) if isinstance(x, ast.Name) and
                                                        isinstance(x.ctx, ast.Store)}
                nonloc = {nm for x in ast.walk(h) if isinstance(x, ast.Nonlocal) for nm in x.names}
                out |= (self.assigned(ast.Module(body=h.body, type_ignores=[])) - local) | nonloc
        return out

    def tile_reads(self, st):
        """Whether the loop body reads single tiles (pipelined) at its top level."""
        for s2 in st.body:
            if isinstance(s2, (ast.For, ast.If, ast.While, ast.FunctionDef)):
                continue
            arrays = {id(n.elt) for n in ast.walk(s2) if isinstance(n, ast.ListComp)}
            for n in ast.walk(s2):
                if isinstance(n, ast.Call) and _src(n.func) == f"{self.k}.noc.read" and id(n) not in arrays and \
                        _tile_read_call(n):
                    return True
        return False

    # ---- pipelined loops: the modulo schedule ----
    def tile_read(self, e, name, path, out):
        """x = k.noc.read(tile, fmt[, bytes=n, reuse=True]) in a pipelined loop: a tile value whose read the
        loop's schedule issues `lookahead` items ahead into a ring of lookahead + 1 slots (a plain slot with
        lookahead 0). Under a run-time condition (loop-invariant) it is read where the condition holds; with
        reuse=True it is read again only when its address changes (a broadcast operand), the slot it is in
        advancing with each read."""
        if self.units_loop is None:
            raise _err("a value statement outside a loop: values stream through a loop over k.units(...)", e)
        if self.sched is None or self.loop_stack:
            raise _err(f"a tile read in an inner loop: tiles are read once per iteration (pipelined), arrays by "
                       f"[{self.k}.noc.read(t[j], fmt) for j in range(n)]", e)
        if not _tile_read_call(e):
            raise _err(f"x = {self.k}.noc.read(tensor tile, fmt[, bytes=n, reuse=True]): a tile value of the format "
                       "(n bytes of it read; read again only when its address changes)", e)
        for c in path:
            dep = _names(c) & self.loop_assigned
            if dep:
                raise _err(f"a tile read under a condition on {sorted(dep)[0]}, computed in the loop: a conditional "
                           "read's condition is loop-invariant (it is read ahead under it)", e)
        p = self.sched
        self.run = None
        kws = {kw.arg: kw.value for kw in e.keywords}
        v = Tile(name or self.fresh(f"v{e.lineno}"), e, None, self.subst(e.args[1]), list(path))
        v.read = (self.subst(e.args[0]), self.st_line)
        v.nbytes = self.subst(kws["bytes"]) if "bytes" in kws else None
        v.reuse = False
        if "reuse" in kws:
            if not (isinstance(kws["reuse"], ast.Constant) and kws["reuse"].value is True):
                raise _err("reuse=True: the tile is read again only when its address changes", kws["reuse"])
            v.reuse = True
            v.key = _address_key(v.read[0])
            if v.key is None:
                raise _err("reuse=True: the address is X.locate(page)[.offset(bytes)] or X[page] (the compiler "
                           "compares the page and the offset with the last read's)", e.args[0])
        v.stmt_i = self.stmt_i
        v.fresh_flag, v.kept = None, []
        if v.reuse:
            v.slot = self.fresh(f"{v.name}s")
            v.g = self.fresh(f"{v.slot}_g")
            v.place = texpr(f"{v.slot}[{v.g}]", self.st_line)
        elif p.la:
            v.slot = self.fresh(f"{v.name}s")
            v.place = texpr(f"{v.slot}[{self.unit_var}]", self.st_line)
        else:
            v.slot = self.fresh(f"{v.name}_l1")
            v.place = texpr(v.slot, self.st_line)
        h = Hole()
        out.append(h)
        p.reads.append((v, h))
        return v

    def risc_fn(self, e, name, path, out):
        """y = f(x, ...): a plain helper run on L1 tile value x (RISC work through views of it, in place); y is
        the tile after it, of format fmt= (default: x's). On a tile read with reuse=True it runs only when the
        tile was just read (the value is reused with the tile)."""
        self.run = None
        fmt = None
        for kw in e.keywords:
            if kw.arg != "fmt":
                raise _err(f"{e.func.id}(tile, ..., fmt=f): a RISC value function on an L1 tile, its result's format",
                           kw.value)
            fmt = self.subst(kw.value)
        x = self.vexpr(e.args[0], name, path, out)
        if not isinstance(x, Tile) or x.place is None:
            raise _err(f"{e.func.id}(x, ...): a RISC value function takes an L1 tile value (a read tile) first",
                       e.args[0])
        x.used = True
        # inlined here, the tile parameter naming x's place (helpers do not take slots)
        h = self.plain_helpers[e.func.id]
        params = [prm.arg for prm in h.args.args]
        if len(params) != len(e.args):
            raise _err(f"{h.name} takes {len(params)} arguments", e)
        stmts = [copy.deepcopy(b) for b in h.body if not (isinstance(b, ast.Expr) and isinstance(b.value, ast.Constant))]
        if any(isinstance(n, ast.Return) for b in stmts for n in ast.walk(b)):
            raise _err(f"{h.name}: a RISC value function works on its tile in place and returns nothing", h)
        args = [x.place] + [self.subst(a) for a in e.args[1:]]
        for prm, arg in zip(params, args):
            stmts = [replace_name(b, prm, arg) for b in stmts]
        self.risc_inlined.add(h.name)
        src = self.base_read(x)
        if src is not None and src.reuse:
            if src.fresh_flag is None:
                src.fresh_flag = self.fresh(f"{src.slot}_fresh")
            g = tmpl(f"if {src.fresh_flag}:\n    pass", e.lineno)[0]
            g.body = stmts
            stmts = [g]
        out += stmts
        y = Tile(name, e, x.place, fmt if fmt is not None else x.fmt, list(x.cond), slot=x.slot)
        y.src_read = src
        if src is not None and fmt is not None and ast.dump(fmt) != ast.dump(x.fmt):
            src.grows = True  # converted in place into another format: its slot holds the larger tile
        return y

    def base_read(self, x):
        """The tile read a tile value comes from (through RISC value functions), or None."""
        if not isinstance(x, Tile):
            return None
        return getattr(x, "src_read", None) or (x if x.read is not None else None)

    def call_sfpu(self, e, name, path, out):
        """An @sfpu value function on tiles (L1 values are unpacked at their first use in the iteration) and
        f32 caller constants: its result is a Dst value whose block the placement pass allocates."""
        fname = e.func.id
        if self.sched is None or path or len(self.env) != self.unit_depth:
            if self.units_loop is None:
                raise _err("a value statement outside a loop: values stream through a loop over k.units(...)", e)
            raise _err("value statements under a branch or an inner loop are not supported yet", e)
        params = self.f.sfpu_fns[fname].args.args
        if len(e.args) != len(params) or e.keywords:
            raise _err(f"{fname} takes {len(params)} arguments", e)
        ins, consts = [], []
        for prm, a in zip(params, e.args):
            if prm.annotation is None:
                ins.append((self.vexpr(a, None, path, out), a))
            else:
                consts.append(self.bits(a))
        line = self.st_line
        hole = Hole(line)
        out.append(hole)
        pos = self.pos
        self.pos += 1
        op = Op(pos, [], [], fname, e, lambda: self.fill_sfpu(op))
        op.consts, op.hole, op.stmt_i = consts, hole, self.stmt_i
        for x, a in ins:
            if isinstance(x, Tile):
                var = self.sched.unpacked.get(id(x))
                if var is None:
                    var = Var(f"{x.name}@dst", None, a)
                    var.defs.append((pos, a))
                    self.vars.append(var)
                    self.sched.unpacked[id(x)] = var
                    op.unpacks.append((x, var))
            elif isinstance(x, Dst):
                var = x.var
            else:
                raise _err(f"{_src(a)}: an @sfpu function takes tiles (L1 or Dst values)", a)
            var.uses.append((pos, e))
            op.ins.append(var)
        res = Var(None, None, e)
        res.defs.append((pos, e))
        self.vars.append(res)
        op.outs.append(res)
        self.sched.ops.append(op)
        self.ops.append(op)
        self.tensix_top()
        return Dst(res, list(path), (out, self.run_start(hole)))

    def call_hprog(self, e, name, path, out):
        """A host-built program on tiles: operand i in Dst block W, A, S1 (L1 tiles unpacked there at their first
        use in the iteration: by `unpacked(x, mode)`'s path, else by format; an operand defined under a condition
        only where it holds; None: absent), its result in W. A program of one L1 tile runs on the unary pipeline
        (its Dst mode from the tile's and the pack's formats, the mode the host built the program for)."""
        fname = e.func.id
        if self.sched is None or self.loop_stack:
            if self.units_loop is None:
                raise _err("a value statement outside a loop: values stream through a loop over k.units(...)", e)
            raise _err("a host program in an inner loop: it runs once per iteration", e)
        if not 1 <= len(e.args) <= len(PROGRAM_BLOCKS) or e.keywords:
            raise _err(f"{fname}(x, ...): a host program takes one to {len(PROGRAM_BLOCKS)} tiles (in Dst blocks "
                       f"{', '.join(BLOCKS[b] for b in PROGRAM_BLOCKS)})", e)
        ins = [(self.vexpr(a, None, path, out), a) for a in e.args]
        hole = Hole(self.st_line)
        out.append(hole)
        pos = self.pos
        self.pos += 1
        op = Op(pos, [], [], fname, e, lambda: self.fill_sfpu(op))
        op.consts, op.hole, op.hprog, op.stream, op.stmt_i = [], hole, True, fname, self.stmt_i
        op.how = {}
        for i, (x, a) in enumerate(ins):
            blk = PROGRAM_BLOCKS[i]
            how = None
            if isinstance(x, tuple) and x[0] == "none":
                continue
            if isinstance(x, tuple) and x[0] == "conv":
                _, x, m, keep, _ = x
                how = (m, keep)
            if isinstance(x, Tile):
                var = self.sched.unpacked.get(id(x))
                if var is None:
                    var = Var(f"{x.name}@dst", blk, a)
                    var.defs.append((pos, a))
                    self.vars.append(var)
                    self.sched.unpacked[id(x)] = var
                    op.unpacks.append((x, var))
                    op.how[id(var)] = how
            elif isinstance(x, Dst):
                var = x.var
            else:
                raise _err(f"{_src(a)}: a host program takes tiles (L1 or Dst values)", a)
            if var.block is not None and var.block != blk:
                raise _err(f"{_src(a)} is in {BLOCKS[var.block]}; {fname} takes operand {i} in {BLOCKS[blk]}", a)
            var.block = blk
            var.uses.append((pos, e))
            op.ins.append(var)
        res = Var(None, PROGRAM_BLOCKS[0], e)
        res.defs.append((pos, e))
        if len(ins) == 1 and isinstance(ins[0][0], Tile):
            res.unary_src = ins[0][0]
        self.vars.append(res)
        op.outs.append(res)
        self.sched.ops.append(op)
        self.ops.append(op)
        self.tensix_top()
        return Dst(res, list(path), (out, self.run_start(hole)))

    def fill_sfpu(self, op):
        p, line = self.sched, op.hole.line
        for x, var in op.unpacks:
            if self.pipeline[0] == "unary":
                op.hole.stmts += tmpl("unpack_unit(X)", line, X=x.place)  # the unit, by the init's path
                continue
            m, keep = (getattr(op, "how", {}).get(id(var)) or (None, None))
            if m is not None:
                st = tmpl(f"unpack_operand(X, M, {BLOCKS[var.block]}, fmt=F)", line, X=x.place, M=m, F=x.fmt)
            else:
                st = tmpl(f"unpack(X, {BLOCKS[var.block]})", line, X=x.place)
            src = self.base_read(x)
            if keep is not None and src is not None and src.reuse:
                # its Dst copy survives the program (keep): unpacked again only after the tile is read again
                kept = self.fresh(f"{src.slot}_kept")
                src.kept.append(kept)
                g = tmpl(f"if not ({kept} and K):\n    pass", line, K=keep)[0]
                g.body = st + tmpl(f"{kept} = True", line)
                st = [g]
            c = self.def_cond(x.cond)
            if c is not None:  # an operand defined under a condition: absent where it does not hold
                g = tmpl("if C:\n    pass", line, C=c)[0]
                g.body = st
                st = [g]
            op.hole.stmts += st
        op.hole.stmts += getattr(op, "after_unpack", [])  # reads of the next item (schedule)
        for reg, b in p.in_body.get(id(op), []):
            if p.set_regs.get(reg) != ast.dump(b):
                op.hole.stmts += tmpl(f"set_const({reg}, B)", line, B=b)
                p.set_regs[reg] = ast.dump(b)
        op.hole.stmts += tmpl(f"rows({op.stream})", line)

    def fill_fpu32(self, op):
        x, y = op.l1
        op.hole.stmts += tmpl("eltwise32(ELW, X, Y)", op.hole.line, ELW=op.elw, X=x.place, Y=y.place)
        op.hole.stmts += getattr(op, "after_unpack", [])

    def schedule(self):
        """The placement of a units loop's values, and its prologue (the statements before the loop). Dst:
        the blocks of the loop's operations (fixed by signatures and packs, the rest allocated). A pipelined
        loop is modulo-scheduled with the iteration as the initiation interval: a tile read goes in stage -L
        (its ring declared in the prologue, the first L items read there under `count > i`); item t + L is
        issued where the iteration reads its first tile when the address is a function of t, or, for an
        address carried across iterations (L = 1), once the iteration has updated what it depends on and
        waited for item t (its first unpack). The Tensix work is in stage 0 (unpacks at the first use); a written tile in stage +1 (its write
        ring's send overlaps the next iteration). Prologue order: the read slots, the write rings, the peeled
        reads (they overlap the rest of the setup), the init and the constants set once (when the loop holds
        the first Tensix work), the value functions' streams and the host programs."""
        p = self.sched
        st, la, t = p.st, p.la, self.unit_var
        line = st.lineno
        lo, n = self.unit_range
        pro = []
        if la + 1 > MAX_RING and p.reads:
            v = p.reads[0][0]
            raise _err(f"{v.name}: lookahead={la} needs {la + 1} slots, at most {MAX_RING} (each slot of a "
                       "read-ahead ring has its own transaction id)", v.node)
        sfpu = [o for o in p.ops if o.fill is not None]
        if sfpu and self.pipeline is None:
            raise _err("SFPU work whose result is never packed", sfpu[0].node)
        unary = self.pipeline is not None and self.pipeline[0] == "unary"
        reads = []  # (tile, source, byte count, the statement after which item t + L is issued (None: the top), key)
        state = Hole()  # the reuse reads' state (declared once the fills have made their flags)
        for v, _ in p.reads:
            src = self.expand_loop(v.read[0], v.stmt_i)
            nb = self.expand_loop(v.nbytes, v.stmt_i) if v.nbytes is not None else None
            key = [self.expand_loop(x, v.stmt_i) for x in v.key] if v.reuse else None
            if _names(v.fmt) & self.loop_assigned:
                raise _err(f"{v.name}: the format of a read is loop-invariant", v.fmt)
            dep = (self.free_names(src) | (self.free_names(nb) if nb is not None else set())) & \
                (self.loop_assigned - {t})
            after = None
            if v.reuse and la != 1:
                raise _err(f"{v.name}: reuse=True reads one item ahead (k.units(lookahead=1))", v.node)
            if la and dep:
                early = sorted(d for d in dep if any(d in self.stmt_assigns[i] for i in range(v.stmt_i + 1)))
                if early:
                    raise _err(f"{v.name} cannot be read {la} ahead: its address depends on {early[0]}, computed in "
                               "the loop before the read (lookahead= reads items ahead of their iteration)", v.read[0])
                if la != 1:
                    raise _err(f"{v.name}: its address depends on {sorted(dep)[0]}, carried across iterations: it is "
                               "read one item ahead (lookahead=1), right after the iteration updates it", v.read[0])
                after = max(i for i, names in enumerate(self.stmt_assigns) if names & dep)
            # the unary pipeline unpacks whole 4 KiB units: its slots are units, whatever the format
            # (and a tile a RISC value function converts in place: the larger format's, 4 KiB)
            sfmt = ast.parse("Fmt.Fp32", mode="eval").body if unary or getattr(v, "grows", False) else v.fmt
            if nb is None and ast.dump(sfmt) != ast.dump(v.fmt):
                nb = self.tile_bytes(v.fmt, line)
            reads.append((v, src, nb, after, key))
            if la:
                pro += tmpl(f"{v.slot} = {self.k}.l1.ring({la + 1}, FMT, read_ahead=True)", line, FMT=sfmt)
            else:
                pro += tmpl(f"{v.slot} = {self.k}.l1.tile(FMT)", line, FMT=sfmt)
            self.charge(v.name, v.node, la + 1, sfmt)
        for name, node, cnt, fmt in p.charges:
            self.charge(name, node, cnt, fmt)
        progs, prog_reads = [], []
        for o in sfpu:
            if o.hprog and o.stream not in progs:
                progs.append(o.stream)
                expr = self.hprogs[o.stream][0]
                alts = self.program_alts(expr, [])
                caps = [self.f.const_eval(c.args[3]) for _, c in alts if _src(c.func).endswith("program_from")]
                spill = self.fresh(f"{o.stream}_spill")
                # a body too long for BRISC local RAM runs from L1 (launch arguments: at most 4 KiB)
                pro += tmpl(f"{spill} = {self.k}.l1.bytes({max([PROGRAM_SPILL] + caps)})", line)
                self.charge(spill, o.node, 1, ast.Constant(value=None))
                slots = {}
                for conds, c in alts:
                    if _src(c.func).endswith("program_from"):
                        hp = self.fresh(f"{o.stream}_l1")
                        slots[id(c)] = hp
                        pro += tmpl(f"{hp} = {self.k}.l1.bytes(CAP)", line, CAP=c.args[3])
                        self.charge(hp, o.node, 1, ast.Constant(value=None))
                        rd = tmpl(f"{self.k}.noc.read(BUF.locate(0), {hp}.at(0, 4 * N, CAP))", line, BUF=c.args[0],
                                  N=c.args[2], CAP=c.args[3])
                        cond = _and(conds)
                        if not self.is_const(cond):
                            g = tmpl("if C:\n    pass", line, C=cond)[0]
                            g.body = rd
                            rd = [g]
                        prog_reads += rd
                self.hprogs[o.stream] = (expr, (spill, slots))
        pro += p.rings
        pro.append(state)
        self.place_dst(p.ops)
        p.in_body, p.set_regs = self.pipe_constants(sfpu), {}
        if self.budget is not None and self.l1_bytes > self.budget:
            raise _err(f"{self.over[0]}: the values' L1 slots need {self.l1_bytes} bytes, over the kernel's "
                       f"l1_budget={self.budget} (lower lookahead=, or raise the budget)", self.over[1])

        def read(v, src, nb, key, item, at, peeled):
            """Item `item`'s read of v (a reuse read: into the item after its current one when its address
            changed, recording the address)."""
            kw = ", bytes=NB" if nb is not None else ""
            sub = (lambda x: replace_name(x, t, item))
            if not v.reuse:
                return tmpl(f"{self.k}.noc.read(SRC, {v.slot}[I]{kw})", at, SRC=sub(src), I=item,
                            NB=sub(nb) if nb is not None else None)
            ks = [self.fresh(f"{v.slot}_k{i}") for i in range(len(key))] if not hasattr(v, "keys") else v.keys
            v.keys = ks
            # the address's page and offset, evaluated once: compared with the last read's, read, recorded
            ts = [self.fresh(f"{v.slot}_a{i}") for i in range(len(key))]
            pre = []
            for tn, kx in zip(ts, key):
                pre += tmpl(f"{tn} = K", at, K=sub(kx))
            src2 = _address_with(sub(src), [ast.Name(id=tn, ctx=ast.Load()) for tn in ts])
            body = tmpl(f"{self.k}.noc.read(SRC, {v.slot}[{'0' if peeled else v.g + ' + 1'}]{kw})", at, SRC=src2,
                        NB=sub(nb) if nb is not None else None)
            for kn, tn in zip(ks, ts):
                body += tmpl(f"{kn} = {tn}", at)
            if not peeled:
                body += tmpl(f"{v.fetched} = True", at)
                g = tmpl("if C:\n    pass", at, C=_or([texpr(f"{tn} != {kn}", at) for kn, tn in zip(ks, ts)]))[0]
                g.body = body
                body = [g]
            body = pre + body
            cond = self.def_cond(v.cond)
            if cond is None:
                return body
            g = tmpl("if C:\n    pass", at, C=cond)[0]
            g.body = body
            return [g]

        for v, *_ in reads:
            if v.reuse:
                v.fetched = self.fresh(f"{v.slot}_fetched")
        # the reads: the first `la` items before the loop; item t + la where the iteration reads its first tile,
        # or, for a carried address, once the iteration has updated it and waited for item t
        if la and reads:
            end = self.fresh(f"{t}_end")
            pro += tmpl(f"{end} = LO + N" if not self.is_const(lo) else f"{end} = N", line, LO=lo, N=n)
            for i in range(la):
                first = lo if i == 0 else texpr(f"LO + {i}", line, LO=lo)
                guard = tmpl(f"if N > {i}:\n    pass", line, N=n)[0]
                guard.body = []
                for v, src, nb, _, key in reads:
                    guard.body += read(v, src, nb, key, first, line, True)
                pro.append(guard)
            groups = {}
            for r in reads:
                groups.setdefault(r[3], []).append(r)
            for after, rs in groups.items():
                at = rs[0][0].read[1]
                nxt = texpr(f"{t} + {la}", at)
                guard = tmpl(f"if {t} + {la} < {end}:\n    pass", at)[0]
                guard.body = []
                for v, src, nb, _, key in rs:
                    guard.body += read(v, src, nb, key, nxt, v.read[1] if after is None else at, False)
                guard.end_lineno = max(x.end_lineno for x in guard.body)  # the block closes after its last read
                if after is None:
                    next(h for v, h in p.reads if v is rs[0][0]).stmts.append(guard)
                else:
                    # once item t is waited for (its first use): one transfer per ring in flight while the
                    # iteration computes (two cost 7% on memory-bound unary ops, ttsim-perf)
                    use = next((o for o in p.ops if any(self.base_read(x) is r[0] for x in self.l1_ins(o) for r in rs)),
                               None)
                    if use is not None and use.stmt_i > after:
                        use.after_unpack = getattr(use, "after_unpack", []) + [guard]
                    else:
                        self.after[after].stmts.append(_float(guard))
        elif not la:
            for (v, h), (_, _, nb, _, _) in zip(p.reads, reads):
                nb = v.nbytes if v.nbytes is not None else nb  # read where it stands: the names as they are
                kw = ", bytes=NB" if nb is not None else ""
                h.stmts += tmpl(f"{self.k}.noc.read(SRC, {v.slot}{kw})", v.read[1], SRC=v.read[0], NB=nb)
        pro += prog_reads
        if p.pipelined and self.pipeline is not None and not self.init_done and self.first_tensix == self.top_i:
            pro += self.init(line)
        streams = {}
        for o in sfpu:
            if o.hprog or o.what == "eltwise32":
                continue
            key = (o.what, tuple(x.block for x in o.ins), o.outs[0].block)
            if key not in streams:
                inst = self.f.sfpu_instance(o.what, key[1], key[2], len(o.consts), o.node)
                streams[key] = self.fresh(f"{o.what}_st")
                pro += tmpl(f"{streams[key]} = {self.k}.stream({inst})", line)
            o.stream = streams[key]
        for name in progs:
            expr, (spill, slots) = self.hprogs[name]
            pro += tmpl(f"{name} = E", line, E=self.program_expr(expr, spill, slots))
        for o in sfpu:
            o.fill()
        # the reuse reads' state, and its update at the end of the iteration (the item read ahead is current)
        tail = []
        for v, *_ in reads:
            if not v.reuse:
                continue
            state.stmts += tmpl(f"{v.g}: u32 = 0\n{v.fetched}: bool = False", line)
            for kn in v.keys:
                state.stmts += tmpl(f"{kn}: u32 = 0", line)
            if v.fresh_flag is not None:
                state.stmts += tmpl(f"{v.fresh_flag}: bool = True", line)
                tail += tmpl(f"{v.fresh_flag} = {v.fetched}", line)
            for kept in v.kept:
                state.stmts += tmpl(f"{kept}: bool = False", line)
            g = tmpl(f"if {v.fetched}:\n    {v.g} += 1\n    {v.fetched} = False", line)[0]
            for kept in v.kept:
                g.body += tmpl(f"{kept} = False", line)
            tail.append(g)
        if tail:
            self.after[-1].stmts += _floats(tail)
        return pro

    def l1_ins(self, o):
        """The L1 tiles operation o reads (its unpacks, an FPU op's operands)."""
        return [x for x, _ in o.unpacks] + list(getattr(o, "l1", []))

    def free_names(self, e, seen=None):
        """The names e depends on, through the plain helpers it calls (their free names)."""
        seen = set() if seen is None else seen
        out = _names(e)
        for c in ast.walk(e):
            if isinstance(c, ast.Call) and isinstance(c.func, ast.Name) and c.func.id in self.plain_helpers and \
                    c.func.id not in seen:
                seen.add(c.func.id)
                h = self.plain_helpers[c.func.id]
                local = {a.arg for a in h.args.args} | {x.id for x in ast.walk(h) if isinstance(x, ast.Name) and
                                                        isinstance(x.ctx, ast.Store)}
                for b in h.body:
                    out |= self.free_names(b, seen) - local
        return out

    def program_alts(self, e, conds):
        """The alternatives of a program binding: [(conditions, k.program / k.program_from call)]."""
        if isinstance(e, ast.IfExp):
            return self.program_alts(e.body, conds + [e.test]) + self.program_alts(e.orelse, conds + [_not(e.test)])
        return [(conds, e)]

    def program_expr(self, e, spill, slots):
        """The effect form of a program binding: k.program(prologue, body, spill), k.program_l1(slot, n_prologue,
        n, spill) for a program read from a buffer."""
        if isinstance(e, ast.IfExp):
            r = ast.IfExp(test=e.test, body=self.program_expr(e.body, spill, slots),
                          orelse=self.program_expr(e.orelse, spill, slots))
            return ast.copy_location(r, e)
        if _src(e.func).endswith("program_from"):
            return texpr(f"{self.k}.program_l1({slots[id(e)]}, NP, N, {spill})", e.lineno, NP=e.args[1], N=e.args[2])
        return texpr(f"{self.k}.program(P, B, {spill})", e.lineno, P=e.args[0], B=e.args[1])

    def expand_loop(self, e, before):
        """e with the loop's plain names defined once, by a top-level statement before statement `before` of
        the body, replaced by their definitions (an address read ahead is computed where it is issued)."""
        once = {}
        for i, s2 in enumerate(self.units_loop.body[:before]):
            if isinstance(s2, ast.Assign) and len(s2.targets) == 1 and isinstance(s2.targets[0], ast.Name) and \
                    not self.is_value_assign(s2):
                nm = s2.targets[0].id
                if sum(nm in names for names in self.stmt_assigns) == 1:
                    once[nm] = s2.value
        for _ in range(8):
            names = _names(e) & set(once)
            if not names:
                break
            for nm in names:
                e = replace_name(e, nm, once[nm])
        return e

    def run_start(self, hole):
        """The hole of the first operation of the current Tensix run (a written value's slot is acquired
        there: before the run, not in its middle, where it would wait for the Tensix queue)."""
        if self.run is None:
            self.run = hole
        return self.run

    def charge(self, name, node, n, fmt):
        """The L1 budget (`@kernel(l1_budget=bytes)`): n slots of fmt (4 KiB for a run-time format)."""
        fb = TILE_BYTES.get(getattr(fmt, "attr", None), 4096) if _src(fmt).startswith("Fmt.") else 4096
        self.l1_bytes += n * ((fb + 63) // 64 * 64)
        if self.budget is not None and self.l1_bytes > self.budget and self.over is None:
            self.over = (name, node)

    def pipe_constants(self, ops):
        """The caller constants of the @sfpu calls (argument i: register i): set once with the init when every
        call agrees on a loop-invariant value, else before each call where it changes."""
        per_reg = {}
        for o in ops:
            for i, b in enumerate(o.consts):
                per_reg.setdefault(CONST_REGS[i], []).append((o, b))
        in_body = {}
        for reg, uses in per_reg.items():
            dumps = {ast.dump(b) for _, b in uses}
            inv = all(not (_names(b) & self.loop_assigned) for _, b in uses)
            if len(dumps) == 1 and inv and (reg not in self.consts or ast.dump(self.consts[reg][0]) in dumps):
                self.consts.setdefault(reg, (uses[0][1], uses[0][0].node))
                continue
            if reg in self.consts:
                raise _err(f"caller constant {reg}: a bound stream needs it for the whole kernel", uses[0][0].node)
            for o, b in uses:
                in_body.setdefault(id(o), []).append((reg, b))
        return in_body

    def place_dst(self, ops):
        """Dst placement: the blocks of the values no signature or pack fixes, per iteration. Backwards from
        the fixed blocks (a pack's W), an operation's result passes its block to an input that dies at it
        (in place: linearity proves the old value dead); otherwise the lowest free block not reserved for
        another value. The overwrite check (check_dst) then covers every value, fixed or placed."""
        vs = []
        for o in ops:
            for v in o.ins + o.outs:
                if v not in vs:
                    vs.append(v)
        last = {id(v): max([q for q, _ in v.uses], default=-1) for v in vs}
        hint = {id(v): v.block for v in vs if v.block is not None}
        for o in reversed(ops):
            for r in o.outs:
                if id(r) in hint:
                    for x in o.ins:
                        if last[id(x)] == o.pos and x.block is None and id(x) not in hint:
                            hint[id(x)] = hint[id(r)]
                            break
        placed, live = set(), {}
        # the library streams' blocks (their values may live across the loop) are not allocated to others
        fixed = set()
        for o in ops:
            if o.fill is None:
                fixed |= {v.block for v in o.ins + o.outs} | o.extra

        def place(v, node):
            if v.block is None:
                want = hint.get(id(v))
                reserved = {h for k2, h in hint.items() if k2 != id(v) and k2 not in placed} | fixed
                free = [i for i in range(8) if i not in live]
                b = want if want is not None and want not in live else \
                    next((i for i in free if i not in reserved), free[0] if free else None)
                if b is None:
                    raise _err(f"{v.name.split('@')[0]}: no free Dst block (eight live: "
                               f"{', '.join(str(live[i].name) for i in sorted(live))})", node)
                v.block = b
            placed.add(id(v))
            live[v.block] = v

        for o in ops:
            for b, v in list(live.items()):
                if last[id(v)] < o.pos:
                    del live[b]
            for x in o.ins:
                if id(x) not in placed:
                    place(x, o.node)
            for x in o.ins:
                if last[id(x)] == o.pos:
                    live.pop(x.block, None)
            for r in o.outs:
                place(r, o.node)

    def inner_loop(self, st, path):
        it = st.iter
        if not (isinstance(it, ast.Call) and _src(it.func) == "range" and isinstance(st.target, ast.Name)):
            raise _err("value statements loop over range(n)", st)
        lp = Loop(self.pos)
        self.loops.append(lp)
        self.env.append({})
        self.bind(st.target.id, ("ast", ast.Name(id=st.target.id, ctx=ast.Load())))
        # names updated in the loop: defined before it (the loop-carried values)
        before = {}
        for n in ast.walk(st):
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
                v = self.lookup(n.id)
                if v is not None and not isinstance(v, tuple):
                    before[n.id] = v
        self.loop_stack = self.loop_stack + [(st, it.args[-1] if len(it.args) <= 2 else None)]
        body = []
        for s2 in st.body:
            body += self.stmt(s2, path)
        self.loop_stack.pop()
        for arr, lnode in self.pending_arrays:
            if lnode is st:
                arr.defined = True
        carried = {n: v for n, v in self.env[-1].items() if n in before}
        self.env.pop()
        for n, v in carried.items():
            self.rebind_outer(n, v)
        lp.end = self.pos
        self.pos += 1
        loop = ast.For(target=st.target, iter=self.subst(it), body=body, orelse=[], type_comment=None)
        ast.copy_location(loop, st)
        loop.end_lineno = st.end_lineno
        return [loop]

    def rebind_outer(self, name, v):
        for s in reversed(self.env):
            if name in s:
                s[name] = v
                return
        self.env[-1][name] = v

    def branch(self, st, path):
        t = self.subst(st.test)
        arms = []
        outs = []
        for body, c in ((st.body, t), (st.orelse, _not(t))):
            self.env.append({})
            o = []
            for s2 in body:
                o += self.stmt(s2, path + [c])
            arms.append(self.env.pop())
            outs.append(o)
        # merge: an update in either arm keeps the variable; a name new in one arm is defined under its test
        names = set(arms[0]) | set(arms[1])
        for n in names:
            if isinstance(arms[0].get(n), tuple) or isinstance(arms[1].get(n), tuple):
                continue
            old = self.lookup(n)
            a0, a1 = arms[0].get(n, old), arms[1].get(n, old)
            if a0 is None or a1 is None:
                v = a0 if a0 is not None else a1
                c = t if a0 is not None else _not(t)
                v = copy.copy(v)
                if hasattr(v, "cond"):
                    v.cond = list(v.cond) + [c] if isinstance(v.cond, list) else [c]
                self.rebind_outer(n, v) if old is not None else self.bind(n, v)
                continue
            if isinstance(a0, Dst) and isinstance(a1, Dst):
                if a0.var is not a1.var:
                    if a0.var.block != a1.var.block:
                        raise _err(f"{n} is in {BLOCKS[a0.var.block]} on one branch and {BLOCKS[a1.var.block]} on the "
                                   "other: a value keeps one place", st)
                    self.merge_vars(a1.var, a0.var)
                v = Dst(a0.var, [])
                self.rebind_outer(n, v) if old is not None else self.bind(n, v)
                continue
            raise _err(f"{n}: defined differently on the two branches (a name holds one kind of value)", st)
        node = ast.If(test=t, body=outs[0] or [ast.Pass()], orelse=outs[1])
        ast.copy_location(node, st)
        node.end_lineno = st.end_lineno
        return [node]

    def merge_vars(self, a, b):
        """Variable a becomes b (the value of a name after a branch that defines it on both arms)."""
        b.defs += a.defs
        b.uses += a.uses
        a.alias = b
        if a in self.vars:
            self.vars.remove(a)

    # ---- assignments ----
    def assign(self, st, path):
        out = []
        self.st_line = st.lineno
        t = st.targets[0]
        if isinstance(t, ast.Subscript):
            arr = self.lookup(t.value.id)
            if arr.kind != "def":
                raise _err(f"{arr.name} is an array of read tiles: its elements are not assigned", t)
            ls = self.loop_stack
            if not ls or not isinstance(t.slice, ast.Name) or t.slice.id != ls[-1][0].target.id or \
                    ls[-1][1] is None or ast.dump(self.subst(ls[-1][1])) != ast.dump(arr.length):
                raise _err(f"{arr.name}[j] = ...: elements are defined in a loop over range({_src(arr.length)}), "
                           f"j the loop variable", t)
            if arr.defined:
                raise _err(f"{arr.name}'s elements are already defined (values are immutable)", t)
            v = self.vexpr(st.value, None, path, out)
            if not (isinstance(v, tuple) and v[0] == "pack"):
                raise _err(f"{arr.name}[j] = pack(value, fmt): an array element is a packed tile", st.value)
            _, d, fmt, pnode = v
            arr.fmt = fmt
            if arr.slot is None:
                self.array_slot(arr, fmt)
            out += self.emit_pack(d, fmt, texpr(f"{arr.slot}[J]", st.lineno, J=self.subst(t.slice)), pnode, path)
            arr.defined = "pending"
            self.pending_arrays = self.pending_arrays + [(arr, ls[-1][0])]
            self.after_loop(ls[-1][0], arr)
            return out
        if isinstance(t, ast.Tuple):
            names = [e.id if isinstance(e, ast.Name) else None for e in t.elts]
            start = self.pos
            v = self.vexpr(st.value, None, path, out, targets=names)
            if not isinstance(v, list) or len(v) != len(names):
                raise _err(f"{len(names)} names for {1 if not isinstance(v, list) else len(v)} results", st)
            for n, x in zip(names, v):
                if n is None or n == "_":
                    continue
                self.define(n, x, t, st, consumed=self.consumed_since(start), path=path)
            return out
        name = t.id
        start = self.pos
        v = self.vexpr(st.value, name, path, out, targets=[name])
        if isinstance(v, tuple) and v[0] == "pack" and name in getattr(self, "written_names", ()):
            # o = pack(value, fmt), sent by a later k.noc.write(o, ...): packed here, into a write-ring slot
            r, slot = self.pack_out(v, st, st.value, path, out)
            o = Tile(name, st.value, ast.Name(id=slot, ctx=ast.Load()), v[2], list(path), slot=slot)
            o.ring = r
            self.run = None
            self.define(name, o, t, st, consumed=set(), path=path)
            return out
        if isinstance(v, list):
            raise _err(f"{name}: the stream returns {len(v)} results (bind them: a, b = ...)", st.value)
        self.define(name, v, t, st, consumed=self.consumed_since(start), path=path)
        return out

    def consumed_since(self, start):
        return {var for var in self.vars if any(p >= start for p, _ in var.uses)}

    def after_loop(self, loop_node, arr):
        arr.def_loop = loop_node

    def define(self, name, v, tnode, st, consumed, path=None):
        old = self.lookup(name)
        if old is not None and not (isinstance(old, tuple) and old[0] in ("ast", "stream")):
            if isinstance(v, Dst) and isinstance(old, Dst) and old.var in consumed:
                if v.var.block != old.var.block:
                    raise _err(f"{name} is updated into {BLOCKS[v.var.block]} but lives in {BLOCKS[old.var.block]}: an "
                               "updated (loop-carried) value keeps its Dst place", tnode)
                emit = v.emit
                if path is not None and len(path) > len(old.cond) and old.emit is not None:
                    emit = old.emit  # an update under a branch continues the value's run (its written slot)
                if v.var is not old.var:
                    self.merge_vars(v.var, old.var)
                    v = Dst(old.var, old.cond, emit)
                v.cond = old.cond  # an update on a branch keeps the variable defined where it was
                v.emit = emit
                self.rebind_outer(name, v)
                return
            onode = old.var.node if isinstance(old, Dst) else getattr(old, "node", st)
            raise _err(f"{name} is already a value (line {onode.lineno}): "
                       "values are immutable (bind a new name; an update consumes the value: acc = f(acc, ...))", tnode)
        if isinstance(v, Dst):
            v.var.name = name
            v.var.node = tnode
        elif isinstance(v, (Arr, Tile)):
            v.name = name
        if isinstance(v, Tile) and v.kernel_level and v.eager is not None and self.passed_to_streams(name):
            self.free_scratch(v.slot)  # unpacked where it is defined: its L1 tile is free after that
        self.bind(name, ("val", v) if isinstance(v, tuple) else v)

    def passed_to_streams(self, name):
        for n in ast.walk(self.fn):
            if isinstance(n, ast.Call) and not (isinstance(n.func, ast.Name) and n.func.id in RISC_FNS + ("pack",)) and \
                    any(isinstance(x, ast.Name) and x.id == name for x in n.args):
                return True
        return False

    # ---- value expressions ----
    def vexpr(self, e, name, path, out, targets=None):
        """The value of e: a Dst, an Arr, a Tile, ('elem', arr, idx), ('bcast', x), ('if', c, x, y), ('none',),
        ('fpu', op, x, y, node), ('pack', value, fmt, node) or a list of Dst (several results). Emits what it computes into out."""
        if isinstance(e, ast.Constant) and e.value is None:
            return ("none",)
        if isinstance(e, ast.Name):
            v = self.lookup(e.id)
            if v is None:
                raise _err(f"{e.id} is not a value here", e)
            if isinstance(v, tuple) and v[0] == "ast":
                return self.vexpr(v[1], name, path, out)
            if isinstance(v, tuple) and v[0] == "val":
                return v[1]
            if isinstance(v, tuple):
                raise _err(f"{e.id} is a stream, not a value", e)
            if isinstance(v, (Arr, Tile)) and not (isinstance(v, Tile) and v.kernel_level):
                v.used = True
            return v
        if isinstance(e, ast.Subscript):
            arr = self.vexpr(e.value, None, path, out)
            if not isinstance(arr, Arr):
                raise _err(f"{_src(e.value)} is not an array of tile values", e.value)
            arr.used = True
            if arr.kind == "def" and arr.defined is not True:
                raise _err(f"{arr.name}[...] is used before the loop that defines its elements ends", e)
            return ("elem", arr, self.subst(e.slice), e)
        if isinstance(e, ast.IfExp):
            s = self.static(e.test)
            if s is not None:
                return self.vexpr(e.body if s else e.orelse, name, path, out)
            c = self.subst(e.test)
            if isinstance(e.orelse, ast.Constant) and e.orelse.value is None and self.eager_expr(e.body):
                # a value defined under a run-time condition
                inner = []
                v = self.vexpr(e.body, name, path + [c], inner)
                if inner:
                    g = ast.If(test=c, body=inner, orelse=[])
                    ast.copy_location(g, e)
                    out.append(g)
                return v
            x = self.vexpr(e.body, None, path + [c], out)
            y = self.vexpr(e.orelse, None, path + [_not(c)], out)
            for z, ze in ((x, e.body), (y, e.orelse)):
                if not self.lazy(z):
                    raise _err("a run-time choice between computed values: write it as an if statement", ze)
            return ("if", c, x, y)
        if isinstance(e, ast.ListComp):
            return self.read_array(e, name, path, out)
        if isinstance(e, ast.BinOp) and isinstance(e.op, (ast.Add, ast.Sub)):
            op = ast.Attribute(value=ast.Name(id="FpuOp", ctx=ast.Load()), attr="Add" if isinstance(e.op, ast.Add) else "Sub",
                               ctx=ast.Load())
            ast.copy_location(op, e)
            ast.fix_missing_locations(op)
            return self.fpu(op, e.left, e.right, e, path, out)
        if isinstance(e, ast.BinOp) and isinstance(e.op, ast.Mult):
            n = self.subst(e.right)
            self.invariant(n, name or "the array", e.right, "length")
            return Arr(name, "def", e, n, None, list(path), _true())
        if not isinstance(e, ast.Call):
            raise _err("a value expression: a stream call, pack(v, fmt), k.noc.read, bcast_rows(x), arrays", e)
        fname = _src(e.func)
        if fname == f"{self.k}.noc.read":
            return self.tile_read(e, name, path, out)
        if fname == "eltwise":
            if len(e.args) != 3 or e.keywords:
                raise _err("eltwise(op, x, y): the FPU's elementwise op on two L1 tiles", e)
            return self.fpu(e.args[0], e.args[1], e.args[2], e, path, out)
        if isinstance(e.func, ast.Name) and e.func.id in self.f.sfpu_fns:
            return self.call_sfpu(e, name, path, out)
        if isinstance(e.func, ast.Name) and e.func.id in self.hprogs:
            return self.call_hprog(e, name, path, out)
        if fname == f"{self.k}.noc.read_rows":
            return self.read_rows(e, name, path, out)
        if fname == "pack":
            if len(e.args) != 2 or e.keywords:
                raise _err("pack(value, fmt): the L1 tile of a Dst value", e)
            d = self.vexpr(e.args[0], None, path, out)
            if not isinstance(d, Dst) and not (isinstance(d, tuple) and d[0] == "fpu"):
                raise _err(f"{_src(e.args[0])} is not a Dst value: pack takes one", e.args[0])
            return ("pack", d, self.subst(e.args[1]), e)
        if fname == "unpacked":
            kws = {kw.arg: kw.value for kw in e.keywords}
            if len(e.args) != 2 or set(kws) - {"keep"}:
                raise _err("unpacked(x, mode, keep=flag): L1 tile x as unpack path `mode` delivers it to Dst (0 SrcA, "
                           "1 Dst, 2 to 4 a SrcB row / column / datum-0 broadcast), its copy kept while x is unchanged "
                           "when flag holds", e)
            x = self.vexpr(e.args[0], None, path, out)
            if not isinstance(x, Tile):
                raise _err(f"{_src(e.args[0])}: unpacked takes an L1 tile value", e.args[0])
            return ("conv", x, self.subst(e.args[1]), self.subst(kws["keep"]) if "keep" in kws else None, e)
        if fname == "bcast_rows":
            if len(e.args) != 1:
                raise _err("bcast_rows(x): row 0 of x broadcast down the tile", e)
            x = self.vexpr(e.args[0], None, path, out)
            if not (isinstance(x, tuple) and x[0] == "elem"):
                raise _err("bcast_rows(x): x an element of an array of tiles or rows", e.args[0])
            return ("bcast", x)
        if isinstance(e.func, ast.Name) and e.func.id in RISC_FNS:
            return self.risc(e, name, path, out)
        if self.is_risc_fn(e):
            return self.risc_fn(e, name, path, out)
        if isinstance(e.func, ast.Attribute) and e.func.attr == "exchange":
            return self.exchange(e, name, path, out)
        if isinstance(e.func, ast.Name) and e.func.id in self.value_helpers:
            return self.inline(e, name, path, out)
        return self.call_stream(e, path, out, targets)

    def fpu(self, opnode, xe, ye, e, path, out):
        """An FPU value: op on two L1 tiles, computed by the pack that packs it; with a run-time op (an ElwTile:
        elw_tile(code)) a Dst value in W on the 32-bit FPU pipeline (k.fpu32_init), which SFPU programs may
        then update."""
        x, y = self.vexpr(xe, None, path, out), self.vexpr(ye, None, path, out)
        for z, ze in ((x, xe), (y, ye)):
            if not isinstance(z, Tile):
                raise _err(f"{_src(ze)}: the FPU's operands are L1 tiles", ze)
        if not self.is_elw(opnode):
            return ("fpu", opnode, x, y, e)
        if self.sched is None or self.loop_stack:
            raise _err("eltwise(elw, x, y): once per iteration of a units loop", e)
        hole = Hole(self.st_line)
        out.append(hole)
        pos = self.pos
        self.pos += 1
        op = Op(pos, [], [], "eltwise32", e, lambda: self.fill_fpu32(op))
        op.l1, op.elw, op.hole, op.stmt_i, op.consts = [x, y], self.subst(opnode), hole, self.stmt_i, []
        x.used = y.used = True
        res = Var(None, 0, e)
        res.defs.append((pos, e))
        res.fpu32 = (x.fmt, y.fmt)
        self.vars.append(res)
        op.outs.append(res)
        self.sched.ops.append(op)
        self.ops.append(op)
        self.tensix_top()
        return Dst(res, list(path), (out, self.run_start(hole)))

    def is_elw(self, opnode):
        """An ElwTile operand: elw_tile(code), or a name bound to one."""
        if isinstance(opnode, ast.Call):
            return _src(opnode.func) == "elw_tile"
        if isinstance(opnode, ast.Name):
            return any(isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name) and
                       n.targets[0].id == opnode.id and isinstance(n.value, ast.Call) and _src(n.value.func) == "elw_tile"
                       for n in ast.walk(self.fn))
        return False

    def eager_expr(self, e):
        return isinstance(e, (ast.ListComp, ast.Call)) and not (isinstance(e, ast.Call) and _src(e.func) == "bcast_rows")

    def lazy(self, v):
        return isinstance(v, (tuple, Tile)) and (not isinstance(v, tuple) or v[0] in ("elem", "bcast", "if", "none"))

    def invariant(self, node, vname, at, what):
        names = _names(node) & (self.loop_assigned | {self.unit_var} if self.units_loop else set())
        if names:
            raise _err(f"{vname}: its {what} depends on {sorted(names)[0]}, computed in the units loop (L1 is laid out "
                       "once, before the loop)", at)

    # ---- arrays ----
    def read_array(self, e, name, path, out):
        if len(e.generators) != 1 or e.generators[0].ifs or not isinstance(e.generators[0].target, ast.Name):
            raise _err("[k.noc.read(t[j], fmt) for j in range(n)]: one generator", e)
        g = e.generators[0]
        if not (isinstance(g.iter, ast.Call) and _src(g.iter.func) == "range" and len(g.iter.args) == 1):
            raise _err("an array of reads: for j in range(n)", g.iter)
        r = e.elt
        if not (isinstance(r, ast.Call) and _src(r.func) == f"{self.k}.noc.read" and len(r.args) == 2):
            raise _err("an array of reads: [k.noc.read(tensor tile, fmt) for j in range(n)]", r)
        n = self.subst(g.iter.args[0])
        name = name or self.fresh("arr")
        self.invariant(n, name, g.iter, "length")
        fmt = self.subst(r.args[1])
        self.invariant(fmt, name, r.args[1], "format")
        arr = Arr(name, "read", e, n, fmt, list(path), self.resident)
        arr.src = (g.target.id, self.subst(r.args[0]))
        self.array_slot(arr, fmt)
        # resident: the whole array at the top of the unit (the first unit's during the setup)
        if not (isinstance(self.resident, ast.Constant) and self.resident.value is False):
            j = g.target.id
            src = self.hoistable(arr.src[1], name, r.args[0], j)
            line = e.lineno
            tb = self.tile_bytes(fmt, line)
            lam = tmpl(f"{self.k}.noc.read_pieces({arr.slot}, N, lambda {j}: (SRC, {j} * TB, TB), "
                       "prefetch=True)", line, N=n, SRC=src, TB=tb)[0]
            guard = _and(([self.resident] if not self.is_const(self.resident) else []) + list(path))
            if isinstance(guard, ast.Constant):
                self.unit_top.append(_float(lam))
            else:
                st = ast.If(test=guard, body=[lam], orelse=[])
                ast.copy_location(st, e)
                st.end_lineno = e.end_lineno
                self.unit_top.append(_float(_new_at(st, line)))
        return arr

    def is_const(self, e):
        return isinstance(e, ast.Constant)

    def hoistable(self, src, name, at, j):
        """The read's source with the unit's own plain names (base = f(u)) replaced by their definitions."""
        for _ in range(8):
            names = _names(src) & set(self.plain_defs)
            if not names:
                break
            for n in names:
                src = replace_name(src, n, self.plain_defs[n])
        left = _names(src) & (self.loop_assigned - {self.unit_var, j})
        if left:
            raise _err(f"{name}: read at the top of the unit, its address cannot depend on {sorted(left)[0]}", at)
        return src

    def array_slot(self, arr, fmt):
        slot = self.slot_name(arr.name)
        arr.slot = slot
        line = arr.node.lineno
        if arr.kind == "read":
            res = arr.resident
            size = arr.length if self.is_const(res) and res.value else texpr("N if R else 1", line, N=arr.length, R=res)
        else:
            size = arr.length
        cond = self.def_cond(arr.cond)
        if cond is not None:
            size = texpr("S if C else 0", line, S=size, C=cond)
        stmts = tmpl(f"{slot} = {self.k}.l1.tiles(S, F)", line, S=size, F=fmt)
        self.decl(stmts)

    def def_cond(self, conds):
        cs = [c for c in conds if not self.is_const(c)]
        return _and(cs) if cs else None

    def tile_bytes(self, fmt, line):
        """The byte size of a tile of fmt: a run-time format's computed once, before the loops (the
        transfers of every tile use it)."""
        if _src(fmt).startswith("Fmt."):
            return texpr("F.tile_bytes()", line, F=fmt)
        key = ast.dump(fmt)
        if key not in self.tbs:
            base = (fmt.attr if isinstance(fmt, ast.Attribute) else _src(fmt)).replace("_fmt", "")
            name = self.fresh(f"{base}_tb")
            self.tbs[key] = name
            self.decl(tmpl(f"{name} = F.tile_bytes()", line, F=fmt))
        return ast.Name(id=self.tbs[key], ctx=ast.Load())

    def decl(self, stmts):
        deps = set()
        for s in stmts:
            deps |= _names(s)
            _float(s)
        self.decls.append((stmts, deps))

    def slot_name(self, name):
        """A value's L1 slot takes the value's name (values do not reach the generated code)."""
        if name and name not in self.slot_names:
            self.slot_names.add(name)
            self.used_names.add(name)
            return name
        return self.fresh(f"{name or 'arr'}_l1")

    def read_rows(self, e, name, path, out):
        self.run = None
        if len(e.args) != 4 or e.keywords:
            raise _err(f"{self.k}.noc.read_rows(tensor, first page, n, fmt): n ROW_MAJOR rows of 32 datums", e)
        buf, first, n, fmt = (self.subst(x) for x in e.args)
        name = name or self.fresh("rows")
        self.invariant(n, name, e.args[2], "length")
        arr = Arr(name, "rows", e, n, fmt, list(path), _true())
        slot = self.slot_name(name)
        stage = self.fresh("stage")
        arr.slot, arr.stage = slot, stage
        line = e.lineno
        cond = self.def_cond(path)
        size = texpr("Params.bytes(N, F)", line, N=n, F=fmt)
        ssize = ast.Constant(value=16 * 256)
        if cond is not None:
            size = texpr("S if C else 0", line, S=size, C=cond)
            ssize = texpr("S if C else 0", line, S=ssize, C=cond)
        self.decl(tmpl(f"{stage} = {self.k}.l1.bytes(S)", line, S=ssize))
        self.decl(tmpl(f"{slot} = Params(slot={self.k}.l1.bytes(S), fmt=F, per_use=False)", line, S=size, F=fmt))
        out += tmpl(f"load_params({slot}, BUF, True, 32, FIRST, N, 0xFFFFFFFF, {stage})", line, BUF=buf, FIRST=first, N=n)
        return arr

    # ---- RISC value functions, scratch tiles, group rounds ----
    def scratch_tile(self, line):
        for s in self.scratch:
            if s[1]:
                s[1] = False
                return s[0]
        name = self.fresh("tile32" if not self.scratch else f"tile32_{len(self.scratch)}")
        self.decl(tmpl(f"{name} = {self.k}.l1.tile(Fmt.Fp32)", line))
        self.scratch.append([name, False])
        return name

    def free_scratch(self, name):
        for s in self.scratch:
            if s[0] == name:
                s[1] = True

    def l1_operand(self, v, line, path, out):
        """An L1 tile a RISC function reads: a scratch tile, or a pack into a scratch tile."""
        if isinstance(v, tuple) and v[0] == "pack":
            _, d, fmt, node = v
            slot = self.scratch_tile(line)
            out += self.emit_pack(d, fmt, ast.Name(id=slot, ctx=ast.Load()), node, path)
            return slot, True
        if isinstance(v, Tile) and v.slot:
            return v.slot, False
        raise _err("an L1 tile here: pack(value, fmt) or a RISC value function's result", None)

    def risc(self, e, name, path, out):
        self.run = None
        fn = e.func.id
        line = e.lineno
        if fn == "build_mask":
            if len(e.args) != 2:
                raise _err("build_mask(rows valid, columns valid): an fp32 tile, 1.0 outside the valid region", e)
            slot = self.scratch_tile(line)
            out += tmpl(f"build_mask({slot}, R, C)", line, R=self.subst(e.args[0]), C=self.subst(e.args[1]))
            t = Tile(name, e, ast.Name(id=slot, ctx=ast.Load()), ast.parse("Fmt.Fp32", mode="eval").body, list(path),
                     slot=slot, kernel_level=self.units_loop is None)
            if t.kernel_level:
                h = Hole()
                out.append(h)
                t.eager = (h, None, self.pos, self.top_i)
                self.pos += 1
            return t
        if len(e.args) != 1:
            raise _err(f"{fn}(tile)", e)
        src = self.vexpr(e.args[0], None, path, out)
        sslot, temp = self.l1_operand(src, line, path, out)
        if fn == "col0_record":
            if not self.rec_slots:
                self.rec_slots.append(self.fresh("rec"))
                self.decl(tmpl(f"{self.rec_slots[0]} = {self.k}.l1.bytes(128)", line))
            dst = self.rec_slots[0]
        else:
            if self.expand is None:
                self.expand = self.fresh("expand")
                self.decl(tmpl(f"{self.expand} = {self.k}.l1.tile(Fmt.Fp32)", line))
                # the expansion's other datums stay zero: the tile is zeroed once, during the setup
                z = self.cstream(("ZERO_W",), "zero_w", "streams.ZERO_W", [[]])
                self.tensix_top()
                self.pre_loop.stmts += _floats(tmpl(f"rows({z})\npack({self.expand}, Fmt.Fp32)", self.units_loop.lineno))
            dst = self.expand
        out += tmpl(f"{fn}({sslot}, {dst})", line)
        if temp:
            self.free_scratch(sslot)
        return Tile(name, e, ast.Name(id=dst, ctx=ast.Load()), ast.parse("Fmt.Fp32", mode="eval").body, list(path),
                    slot=dst)

    def exchange(self, e, name, path, out):
        self.run = None
        g = e.func.value.id
        if len(e.args) != 1:
            raise _err(f"{g}.exchange(record, round=name): the group's records of the round", e)
        rec = self.vexpr(e.args[0], None, path, out)
        if not (isinstance(rec, Tile) and rec.slot in self.rec_slots):
            raise _err(f"{g}.exchange: the record of col0_record(...)", e.args[0])
        mb, base = self.fresh("mailbox"), self.fresh("mbase")
        kws = [ast.keyword(arg=kw.arg, value=self.subst(kw.value)) for kw in e.keywords]
        call = ast.Call(func=e.func, args=[ast.Name(id=rec.slot, ctx=ast.Load())], keywords=kws)
        ast.copy_location(call, e)
        out += tmpl(f"{mb}, {base} = C", e.lineno, C=call)
        return Tile(name, e, texpr(f"{mb}.tile(Fmt.Fp32, at={base})", e.lineno), ast.parse("Fmt.Fp32", mode="eval").body,
                    list(path))

    def cstream(self, key, base, spec, conds):
        """A compiler-bound helper stream (bound when one of `conds` holds)."""
        if key not in self.cbind:
            self.cbind[key] = (self.fresh(base), spec, [])
            if not hasattr(self, "cbind_line"):
                self.cbind_line = self.fn.body[0].lineno
        for c in conds:
            c2 = [x for x in c if not (_names(x) & (self.loop_assigned | {self.unit_var}))]
            if all(ast.dump(_and(c2)) != ast.dump(_and(o)) for o in self.cbind[key][2]):
                self.cbind[key][2].append(c2)
        return self.cbind[key][0]

    def note_decl(self, st):
        if isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name):
            name, v = st.targets[0].id, st.value
            if not isinstance(v, (ast.Call, ast.ListComp)) and self.f.static_eval(v) is not None or \
                    (isinstance(v, (ast.Compare, ast.BoolOp)) and any(isinstance(n, ast.Attribute) and
                                                                   self.f.is_k(n.value) for n in ast.walk(v))):
                self.static_defs[name] = v

    # ---- value helpers ----
    def inline(self, e, name, path, out):
        fdef = self.value_helpers[e.func.id]
        params = [p.arg for p in fdef.args.args]
        if len(e.args) != len(params) or e.keywords:
            raise _err(f"{fdef.name} takes {len(params)} arguments", e)
        frame = {}
        for p, a in zip(params, e.args):
            if isinstance(a, ast.Name) and isinstance(self.lookup(a.id), tuple) and self.lookup(a.id)[0] == "stream":
                frame[p] = self.lookup(a.id)
            elif isinstance(a, ast.Name) and a.id in self.bindings:
                frame[p] = ("stream", a.id)
            elif self.is_value_expr(a):
                frame[p] = ("val", self.vexpr(a, None, path, out))
            else:
                frame[p] = ("ast", self.subst(a))
        self.env.append(frame)
        result = None
        for s in fdef.body:
            if isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant):
                continue
            if isinstance(s, ast.Return):
                result = self.vexpr(s.value, name, path, out)
                break
            if isinstance(s, ast.Assign) and self.is_value_assign(s):
                out += self.assign(s, path)
                continue
            raise _err(f"{fdef.name}: a value helper holds value statements and returns a value", s)
        frame_vals = self.env.pop()
        for n, v in frame_vals.items():
            if n not in params and isinstance(v, (Dst, Tile)) and not self.is_used(v):
                raise _err(f"{n} is never used: a value nobody reads (delete it, or write it out)", v.node if
                           isinstance(v, Tile) else v.var.node)
        if result is None:
            raise _err(f"{fdef.name}: a value helper returns its value", fdef)
        return result

    def is_used(self, v):
        if isinstance(v, Dst):
            return bool(v.var.uses)
        return v.used

    # ---- stream calls ----
    def callee(self, f, path):
        """The alternatives of a callee: [(binding name, conditions)] and the stream expression to emit."""
        if isinstance(f, ast.Name):
            v = self.lookup(f.id)
            if isinstance(v, tuple) and v[0] == "stream":
                return [(v[1], [])], ast.Name(id=v[1], ctx=ast.Load())
            if f.id in self.bindings:
                return [(f.id, [])], f
            raise _err(f"{f.id} is not a bound stream (k.stream(...)) or a value helper", f)
        if isinstance(f, ast.Call) and isinstance(f.func, ast.Name) and f.func.id in self.plain_helpers:
            h = self.plain_helpers[f.func.id]
            rets = [s for s in h.body if isinstance(s, ast.Return)]
            if len(rets) != 1 or len(h.body) - (1 if isinstance(h.body[0], ast.Expr) else 0) != 1:
                raise _err(f"{h.name}: a stream choice returns one expression (s_a if c else s_b)", h)
            params = [p.arg for p in h.args.args]
            if len(params) != len(f.args):
                raise _err(f"{h.name} takes {len(params)} arguments", f)
            expr = rets[0].value
            for p, a in zip(params, f.args):
                expr = replace_name(expr, p, self.subst(a))
            alts = []

            def walk(x, conds):
                if isinstance(x, ast.IfExp):
                    s = self.static(x.test)
                    if s is not None:
                        return walk(x.body if s else x.orelse, conds)
                    walk(x.body, conds + [x.test])
                    walk(x.orelse, conds + [_not(x.test)])
                    return
                if isinstance(x, ast.Name):
                    v = self.lookup(x.id)
                    if isinstance(v, tuple) and v[0] == "stream":
                        alts.append((v[1], conds))
                        return
                    if x.id in self.bindings:
                        alts.append((x.id, conds))
                        return
                raise _err(f"{h.name}: chooses between bound streams (s_a if c else s_b)", x)

            walk(expr, [])
            emit = ast.Call(func=f.func, args=[self.stream_arg(a) for a in f.args], keywords=[])
            ast.copy_location(emit, f)
            return alts, emit
        raise _err("a stream call: s(values...) with s bound by k.stream, or a helper choosing one", f)

    def stream_arg(self, a):
        if isinstance(a, ast.Name):
            v = self.lookup(a.id)
            if isinstance(v, tuple) and v[0] == "stream":
                return ast.Name(id=v[1], ctx=ast.Load())
        return self.subst(a)

    def call_stream(self, e, path, out, targets):
        alts, emit = self.callee(e.func, path)
        line = e.lineno
        cands = []  # (signature, path of the alternative)
        for bname, conds in alts:
            b = self.bindings[bname]
            p_alt = path + conds
            bound = _or([_and(c) for c, _, _ in b.alts]) if b.alts else ast.Constant(value=False)
            if not self.logic.implies(p_alt, bound):
                where = " or ".join(_src(_and(c)) for c, _, _ in b.alts if c) or "never"
                raise _err(f"{bname} is bound only when {where}: it may run here unbound", e)
            for c, spec, _ in b.alts:
                if self.logic.sat(p_alt + c):
                    cands.append((self.sig(spec, spec), p_alt + c, bname))
        s0 = cands[0][0]
        for s, _, bname in cands[1:]:
            if s.kind != s0.kind or [p[1] for p in s.params] != [p[1] for p in s0.params] or s.results != s0.results:
                raise _err(f"{bname} ({s.name}) and {cands[0][2]} ({s0.name}) have different signatures: a run-time "
                           "choice is between streams of one signature", e)
        if len(e.args) != len(s0.params) or e.keywords:
            raise _err(f"{s0.name} takes {len(s0.params)} values ({', '.join(p[0] for p in s0.params)})", e)
        hole = Hole(line)
        out.append(hole)
        pos = self.pos
        self.pos += 1
        writes = set(s0.results)
        uses = []
        reads = []
        unpacks = []
        for i, (pname, blk, _) in enumerate(s0.params):
            a = e.args[i]
            v = self.vexpr(a, None, path, out)
            read_paths = [p + [self.subst(s.params[i][2])] for s, p, _ in cands
                          if self.logic.sat(p + [self.subst(s.params[i][2])])]
            if not read_paths:
                continue  # no variant reads it
            for rp in read_paths:
                self.check_defined(v, rp, a, s0.name, pname)
            if isinstance(v, Tile) and v.kernel_level:
                v = self.materialize_kernel_tile(v, blk, a)
            if isinstance(v, Dst):
                if v.var.block != blk:
                    raise _err(f"{_src(a)} is in {BLOCKS[v.var.block]}; {s0.name} takes {pname} in {BLOCKS[blk]}", a)
                uses.append(v.var)
                continue
            if isinstance(v, (Arr, list)) or (isinstance(v, tuple) and v[0] == "pack"):
                raise _err(f"{_src(a)}: {s0.name} takes {pname} as a tile in Dst (an array element, a tile, a Dst value)", a)
            # an L1 operand: unpacked into the block where the stream takes it
            rcs = {ast.dump(self.subst(s.params[i][2])) for s, _, _ in cands}
            if len(rcs) != 1:
                raise _err(f"{_src(a)}: read by some variants of the choice only (the variants must agree on the "
                           "L1 operands they read)", a)
            rc = self.subst(cands[0][0].params[i][2])
            st = self.materialize(v, blk, path, line, reads, a)
            if not self.is_const(rc) and self.leaf_outside(v, path, rc):
                g = ast.If(test=rc, body=st, orelse=[])
                ast.copy_location(g, a)
                st = [g]
            elif self.is_const(rc) and not rc.value:
                st = []
            unpacks += st
            writes.add(blk)
        out += self.read_stmts(reads, path, line)
        out += unpacks
        self.tensix_top()
        out += tmpl(f"{'rows' if s0.kind == 'rows' else 'once'}(S)", line, S=emit)
        for var in uses:
            var.uses.append((pos, e))
        results = []
        for r in s0.results:
            var = None
            for u in uses:
                if u.block == r and targets and u.name in targets:
                    var = u  # an update: in place
            if var is None:
                var = Var(None, r, e)
                self.vars.append(var)
            var.defs.append((pos, e))
            results.append(Dst(var, list(path), (out, self.run_start(hole))))
        op = Op(pos, uses, [d.var for d in results], s0.name, e)
        op.extra = writes
        self.ops.append(op)
        if self.sched is not None:
            self.sched.ops.append(op)
        return results[0] if len(results) == 1 else results

    def leaf_outside(self, v, path, rc):
        """Whether materializing v under `path` could unpack a tile where the stream does not read it."""
        def leaves(x, p):
            if isinstance(x, tuple) and x[0] == "if":
                yield from leaves(x[2], p + [x[1]])
                yield from leaves(x[3], p + [_not(x[1])])
            elif isinstance(x, tuple) and x[0] == "none":
                return
            else:
                yield p

        return any(self.logic.sat(p + [_not(rc)]) for p in leaves(v, list(path)))

    def check_defined(self, v, rp, node, sname, pname):
        what = _src(node)
        if isinstance(v, tuple):
            if v[0] == "none":
                if self.logic.sat(rp):
                    raise _err(f"{what} may be absent (None) where {sname} reads {pname} (when {_src(_and(rp)) or 'always'})",
                               node)
                return
            if v[0] == "if":
                self.check_defined(v[2], rp + [v[1]], node, sname, pname)
                self.check_defined(v[3], rp + [_not(v[1])], node, sname, pname)
                return
            if v[0] == "bcast":
                return self.check_defined(v[1], rp, node, sname, pname)
            if v[0] == "elem":
                arr = v[1]
                c = self.def_cond(arr.cond)
                if c is not None and self.logic.sat(rp) and not self.logic.implies(rp, c):
                    raise _err(f"{arr.name} is defined only when {_src(c)}; {sname} may read {pname} from it when it is not",
                               node)
                return
            return
        c = self.def_cond(v.cond) if isinstance(v, (Tile, Dst)) else None
        if c is not None and self.logic.sat(rp) and not self.logic.implies(rp, c):
            nm = v.name if isinstance(v, Tile) else v.var.name
            raise _err(f"{nm} is defined only when {_src(c)}; {sname} may read it as {pname} when it is not", node)

    def materialize_kernel_tile(self, v, blk, node):
        """A kernel-level tile used in Dst: unpacked once where it is defined, then a Dst value for the kernel."""
        hole, d, pos, top = v.eager
        if d is None:
            var = Var(v.name, blk, v.node)
            var.defs.append((pos, v.node))
            self.vars.append(var)
            d = Dst(var, list(v.cond))
            hole.stmts += tmpl(f"unpack({v.slot}, {BLOCKS[blk]})", v.node.lineno)
            self.tensix_top(v.node.lineno, top)
            self.ops.append(Op(pos, [], [var], "unpack", v.node))
            v.eager = (hole, d, pos, top)
            self.free_scratch(v.slot)
        elif d.var.block != blk:
            raise _err(f"{v.name} is in {BLOCKS[d.var.block]}; here it is taken in {BLOCKS[blk]}", node)
        v.used = True
        d.var.uses.append((self.pos, node))
        return d

    def tensix_top(self, line=None, top=None):
        top = self.top_i if top is None else top
        if self.first_tensix is None or top < self.first_tensix:
            self.first_tensix = top
            self.init_line = line if line is not None else (self.units_loop.lineno if self.units_loop else
                                                            self.fn.body[0].lineno)

    def place(self, x, path, line):
        """How an unpack names array element / tile x."""
        if isinstance(x, Tile):
            x.used = True
            return x.place
        _, arr, idx, _ = x
        if arr.kind == "read":
            res = self.res_known(path)
            if res is True:
                return texpr(f"{arr.slot}[I]", line, I=idx)
            if res is False:
                return texpr(f"{arr.slot}[0]", line)
            return texpr(f"{arr.slot}[I if R else 0]", line, I=idx, R=self.resident)
        return texpr(f"{arr.slot}[I]", line, I=idx)

    def res_known(self, path):
        r = self.resident
        if self.is_const(r):
            return bool(r.value)
        if self.logic.implies(path, r):
            return True
        if self.logic.implies(path, _not(r)):
            return False
        return None

    def materialize(self, v, blk, path, line, reads, node):
        """Statements unpacking L1 value v into block blk (arrays read at this use are added to reads)."""
        B = BLOCKS[blk]
        if isinstance(v, tuple) and v[0] == "none":
            return []
        if isinstance(v, tuple) and v[0] == "if":
            a = self.materialize(v[2], blk, path + [v[1]], line, reads, node)
            b = self.materialize(v[3], blk, path + [_not(v[1])], line, reads, node)
            s = self.static(v[1])
            if s is not None:
                return a if s else b
            if self.logic.implies(path, v[1]):
                return a
            if self.logic.implies(path, _not(v[1])):
                return b
            g = ast.If(test=v[1], body=a or [ast.Pass()], orelse=b)
            ast.copy_location(g, node)
            return [g]
        if isinstance(v, Tile):
            return tmpl(f"unpack(X, {B})", line, X=self.place(v, path, line))
        if isinstance(v, tuple) and v[0] == "elem":
            self.note_read(v, reads, path)
            return tmpl(f"unpack(X, {B})", line, X=self.place(v, path, line))
        if isinstance(v, tuple) and v[0] == "bcast":
            x = v[1]
            arr = x[1]
            if arr.kind == "rows":
                bf = tmpl(f"unpack_bcast({arr.slot}.slot.tile(Fmt.Bf16, at={arr.slot}.off(I)), Bcast.Row, {B})", line, I=x[2])
                fp = tmpl(f"unpack_dst({arr.slot}.slot.tile(Fmt.Fp32, at={arr.slot}.off(I)), {B})", line, I=x[2])
            else:
                self.note_read(x, reads, path)
                p = self.place(x, path, line)
                bf = tmpl(f"unpack_bcast(X, Bcast.Row, {B})", line, X=p)
                fp = tmpl(f"unpack(X, {B})", line, X=p)
            fmt = arr.fmt
            if _src(fmt) == "Fmt.Bf16":
                return bf
            idx = {"G": 0, "B": 1, "RB": 2}.get(B)
            if idx is None:
                raise _err(f"bcast_rows into {B}: the SFPU broadcasts rows into G, B or RB", node)
            nb = texpr("F != Fmt.Bf16", line, F=fmt)
            bc = self.cstream(("BCAST_ROW0", idx), f"bcast_{B.lower()}", f"streams.BCAST_ROW0[{idx}]",
                              [path + [nb]])
            fp += tmpl(f"once({bc})", line)
            if _src(fmt).startswith("Fmt."):
                return fp
            g = ast.If(test=texpr("F == Fmt.Bf16", line, F=fmt), body=bf, orelse=fp)
            ast.copy_location(g, node)
            return [g]
        raise _err(f"{_src(node)}: not a tile", node)

    def note_read(self, x, reads, path):
        _, arr, idx, _ = x
        if arr.kind == "read" and self.res_known(path) is not True:
            if all(r[0] is not arr for r in reads):
                reads.append((arr, idx))

    def read_stmts(self, reads, path, line):
        """The tiles of non-resident arrays read at this use (one batch)."""
        if not reads:
            return []
        stmts = []
        for arr, idx in reads:
            j, src = arr.src
            s = tmpl(f"{self.k}.noc.read(SRC, {arr.slot})", line, SRC=replace_name(src, j, idx))
            c = self.def_cond(arr.cond)
            if c is not None and not self.logic.implies(path, c):
                g = ast.If(test=c, body=s, orelse=[])
                ast.copy_location(g, s[0])
                s = [g]
            stmts += s
        if self.res_known(path) is None:
            g = ast.If(test=_not(self.resident), body=stmts, orelse=[])
            ast.copy_location(g, stmts[0])
            return [g]
        return stmts

    # ---- packs and writes ----
    def emit_pack(self, d, fmt, slot, node, path, line=None):
        """A pack of Dst value d (precolored W: the packer packs block W)."""
        if d.var.block is None:
            d.var.block = 0
        if d.var.block != 0:
            raise _err(f"{d.var.name} is in Dst block {BLOCKS[d.var.block]}; a pack packs block W", node)
        d.var.uses.append((self.pos, node))
        self.pos += 1
        self.tensix_top()
        line = node.lineno if line is None else line
        if self.pipeline is not None and self.pipeline[0] == "sfpu" and ast.dump(fmt) == ast.dump(self.pipeline[1]):
            return tmpl("pack(S)", line, S=slot)
        if self.pipeline is not None and self.pipeline[0] in ("unary", "fpu32"):
            return tmpl("pack(S)", line, S=slot)  # these pipelines pack the format of their init
        return tmpl("pack(S, F)", line, S=slot, F=fmt)

    def write(self, st, path):
        c = st.value
        nbytes = None
        for kw in c.keywords:
            if kw.arg != "bytes":
                raise _err("k.noc.write(..., bytes=n): the bytes written (a ROW_MAJOR chunk)", kw.value)
            nbytes = kw.value
        if len(c.args) != 2:
            raise _err(f"{self.k}.noc.write(pack(value, fmt), tensor tile)", c)
        out = []
        self.st_line = st.lineno
        v = self.vexpr(c.args[0], None, path, out)
        if isinstance(v, Dst):
            raise _err(f"{v.var.name or _src(c.args[0])} is a Dst value: pack(value, fmt) makes the L1 tile a write sends",
                       c.args[0])
        if isinstance(v, Tile) and getattr(v, "ring", None) is not None:
            # a tile packed by its own statement (o = pack(value, fmt)): the write sends its slot
            v.used = True
            tb = self.subst(nbytes) if nbytes is not None else self.tile_bytes(v.fmt, st.lineno)
            out += tmpl(f"{v.ring}.send(DST, TB)", st.lineno, DST=self.subst(c.args[1]), TB=tb)
            self.run = None
            return out
        if not (isinstance(v, tuple) and v[0] == "pack"):
            raise _err(f"{_src(c.args[0])}: a write sends a packed tile (pack(value, fmt))", c.args[0])
        _, d, fmt, node = v
        r, o = self.pack_out(v, st, c.args[0], path, out)
        tb = self.subst(nbytes) if nbytes is not None else self.tile_bytes(fmt, st.lineno)
        out += tmpl(f"{r}.send(DST, TB)", st.lineno, DST=self.subst(c.args[1]), TB=tb)
        self.run = None
        return out

    def pack_out(self, v, st, vnode, path, out):
        """The pack of a written value into a slot of its write ring (acquired where the value's Tensix run
        starts): (ring, slot name)."""
        _, d, fmt, node = v
        fpu = isinstance(d, tuple) and d[0] == "fpu"
        usrc = None if fpu else getattr(d.var, "unary_src", None)
        f32 = None if fpu else getattr(d.var, "fpu32", None)
        self.want_pipeline(("fpu", d[2].fmt, d[3].fmt, fmt) if fpu else ("unary", usrc.fmt, fmt) if usrc is not None
                           else ("fpu32", f32[0], f32[1], fmt) if f32 is not None else ("sfpu", fmt), node)
        r = self.write_ring(fmt, st, vnode)
        slot = self.fresh("o")
        o = ast.Name(id=slot, ctx=ast.Load())
        line = self.st_line
        if fpu:
            # the FPU's eltwise op packs its result: the slot is acquired right before it
            _, op, x, y, _ = d
            out += tmpl(f"{slot} = {r}.acquire()", line)
            out += tmpl("eltwise_tile(OP, X, Y, S)", line, OP=op, X=x.place, Y=y.place, S=o)
            self.tensix_top()
        else:
            if d.emit is None or d.emit[0] is None:
                raise _err(f"{d.var.name}: a written value is computed in the iteration that writes it", vnode)
            # the slot is acquired where the operation computing the value starts (before its unpacks)
            d.emit[1].stmts += tmpl(f"{slot} = {r}.acquire()", d.emit[1].line)
            out += self.emit_pack(d, fmt, o, node, path, line if self.sched and self.sched.pipelined else None)
        return r, slot

    def write_ring(self, fmt, st, node):
        """The two-slot write ring of written tiles of fmt (a write overlaps the next tile's work); each holds
        two of the four batch transaction ids."""
        key = ast.dump(fmt)
        if key not in self.rings:
            if len(self.rings) == 2:
                raise _err(f"{_src(node)}: no transaction ids left to write it behind (two write rings hold all four)",
                           node)
            o0, o1, r = self.fresh("o0"), self.fresh("o1"), self.fresh("outs")
            slots = tmpl(f"{o0} = {self.k}.l1.tile(F)\n{o1} = {self.k}.l1.tile(F)", st.lineno, F=fmt)
            ring = tmpl(f"{r} = {self.k}.write_ring({o0}, {o1})", self.units_loop.lineno)
            if self.sched is not None and self.sched.pipelined:
                self.sched.rings += slots + ring
                self.sched.charges.append((_src(node), node, 2, fmt))
            else:
                self.decl(slots)
                self.pre_loop.stmts += _floats(ring)
            self.rings[key] = r
        return self.rings[key]

    # ---- checks ----
    def check_dst(self):
        """No operation overwrites the block of a value still used after it (loops extend a value's life over
        the loops it is used in but defined outside of)."""
        spans = []
        for var in self.vars:
            if getattr(var, "alias", None) is not None or not var.defs or var.block is None:
                continue
            start = min(p for p, _ in var.defs)
            end = max([p for p, _ in var.uses] + [start])
            for lp in self.loops:
                if lp.end is None:
                    continue
                if any(lp.start <= p <= lp.end for p, _ in var.uses + var.defs) and start < lp.start:
                    end = max(end, lp.end)
            spans.append((var, start, end))
        def res(v):
            while getattr(v, "alias", None) is not None:
                v = v.alias
            return v

        for o in self.ops:
            own = {id(res(v)) for v in o.defines()}
            blocks = {res(v).block for v in o.defines()} | o.extra
            for var, start, end in spans:
                if id(var) in own or var.block not in blocks:
                    continue
                if start < o.pos < end:
                    later = min((p for p, _ in var.uses if p > o.pos), default=None)
                    use = next((n for p, n in var.uses if p == later), None)
                    raise _err(f"{var.name} (in {BLOCKS[var.block]}) is overwritten by {o.what} here while still used"
                               + (f" (line {use.lineno})" if use is not None else " (in the loop)"), o.node)

    def check_used(self):
        for s in self.env:
            for n, v in s.items():
                if isinstance(v, Dst) and not v.var.uses:
                    raise _err(f"{n} is never used: a value nobody reads (delete it, or write it out)", v.var.node)
                if isinstance(v, (Arr, Tile)) and not v.used and not (isinstance(v, Tile) and v.eager and v.eager[1]):
                    raise _err(f"{n} is never used: a value nobody reads (delete it, or write it out)", v.node)
        for var in self.vars:
            if not var.uses and var.name and getattr(var, "alias", None) is None:
                raise _err(f"{var.name} is never used: a value nobody reads (delete it, or write it out)", var.node)


def _tile_read_call(c):
    """k.noc.read(tile, fmt[, bytes=n]): a tile value (n bytes of it read: a ROW_MAJOR chunk). With bytes=, the
    effect form k.noc.read(src, slot item, bytes=n) is told apart by its destination (a ring item, a slice)."""
    if len(c.args) != 2 or any(kw.arg not in ("bytes", "reuse") for kw in c.keywords):
        return False
    return not c.keywords or not isinstance(c.args[1], (ast.Subscript, ast.Call))


def _address_key(src):
    """The (page, byte offset) expressions of a tile read's address X.locate(page)[.offset(bytes)] / X[page]."""
    off = None
    if isinstance(src, ast.Call) and isinstance(src.func, ast.Attribute) and src.func.attr == "offset" and \
            len(src.args) == 1:
        off, src = src.args[0], src.func.value
    if isinstance(src, ast.Call) and isinstance(src.func, ast.Attribute) and src.func.attr == "locate" and \
            len(src.args) == 1:
        page = src.args[0]
    elif isinstance(src, ast.Subscript):
        page = src.slice
    else:
        return None
    return [page] + ([off] if off is not None else [])


def _address_with(src, key):
    """Address X.locate(page)[.offset(bytes)] / X[page] (_address_key's forms) with its page and offset replaced."""
    src = copy.deepcopy(src)
    if len(key) == 2:
        src.args[0] = key[1]
        loc = src.func.value
    else:
        loc = src
    if isinstance(loc, ast.Subscript):
        loc.slice = key[0]
    else:
        loc.args[0] = key[0]
    return src


def _floats(sts):
    for st in sts:
        st._float = True
    return sts


def _float(st):
    st._float = True
    return st


def _set_lines(st, line):
    for n in ast.walk(st):
        if "lineno" in n._attributes:
            n.lineno, n.end_lineno = line, line
            if not hasattr(n, "col_offset"):
                n.col_offset, n.end_col_offset = 0, 0


def _new_at(st, line):
    for n in ast.walk(st):
        if "lineno" in n._attributes and not hasattr(n, "lineno"):
            n.lineno, n.end_lineno, n.col_offset, n.end_col_offset = line, line, 0, 0
    return st


def lower(front, fn):
    """The kernel body with its values scheduled and lowered to the effect surface (unchanged for an
    effect kernel)."""
    if not applies(front, fn):
        return fn.body
    return Lower(front, fn).lower()

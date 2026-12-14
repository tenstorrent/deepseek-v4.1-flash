# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""DSL library modules with an instruction-level Tensix surface (`ttpy/dsl/lib/<name>.py`).

A library module holds `@tensix` functions: straight Python syntax over u32 / f32 values (loops,
branches, arrays) whose statements are Tensix instructions by their ISA names with named fields
(`mvmul(clear_dvalid=0, instr_mod19=1, addr_mode=2, dst=8)`, the builders of ckernel_ops.h except the
SFPU's; omitted fields are 0, constant values are checked against the field width, an instruction
of more than two fields takes keywords only), typed constants (`BF16: Fmt = 5`; `Fmt`, `Stall`,
`Wait`, `Base`: an argument of another type, or a bare integer, is rejected at the line), and a few
primitives: configuration writes (`cfg`, `set_base`, `set_base_pipelined`), the BRISC/Tensix
handshake (`wait(mask)`), replay recording and playback by body (`record(slot, body)`,
`play(slot, body)`), slot word access (`x.word(off)`, `x.half(off)`, `x.set_word(off, v)`), and
library NOC transfers (`noc_read` / `noc_write` / `noc_wait`, `read_ring`), the SFPU's constant
registers and control word (`sfpu_constant(reg, bits)`, `sfpu_control(word)`). This is the level
tt-lab's firmware is written at: exact instruction sequences, fixed operation order, MOP-free replay
programs.

SFPU code is value code: `@sfpu(inputs=..., outputs=..., constants=..., preserve=...)` fragments and
`@sfpu_helper` helpers in the style of tt-lab's `kernels.sfpu` (ttpy.sfpu.lang: named values, LRegs
allocated and instruction gaps inserted by the compiler, fixed registers only in the entry / exit
contract). A fragment's `u32` parameters are scalars (Dst offsets, 32-bit immediates, address
modifiers) known at run time; it compiles in-process to Tensix instructions whose fields are those
expressions, and tcheck.py checks them like any other instruction. There is no raw SFPU instruction,
no `sfpnop` and no LReg number in library source.

The module declares its engine (a class deriving `Engine`): the Tensix state its exported functions
assume at entry and restore at exit (SFPU constant registers, the SFPU control word, the replay
buffer's bodies). Functions whose first parameter is the engine are its methods, exposed to kernels
(`e = k.tensix.<init>()`, `e.<method>(...)`); the init function establishes the state. tcheck.py
verifies every function at the instruction level.

The C++ is line preserving, like kernels': device fail lines are library lines.
"""

import ast
import os
import re

from ..sfpu import lang as sfpu_lang
from ..sfpu.scalar import Scalar
from .front import DslError, Front
from .ir import At, Line, N
from .c import C, SCALAR, const_decl

ANN = {"Slot": "&Slot", "SlotMut": "&mut Slot", "Scratch": "&mut Slot", "u32": "u32", "f32": "f32", "bool": "bool", "NocAddr": "NocAddr",
       "Noc": "Noc", "Tensix": "Tensix"}
# typed integer constants: data formats, STALLWAIT block / condition masks (wait() takes Wait too), L1 base
# registers. `|` of two of one type is that type; other arithmetic on them is plain u32.
TYPES = ("Fmt", "Stall", "Wait", "Base")
for _t in TYPES:
    ANN[_t] = _t
TYPED_FIELDS = {("stallwait", "stall_res"): "Stall", ("stallwait", "wait_res"): "Wait"}
TYPED_PRIMS = {("wait", 0): "Wait", ("set_base", 0): "Base", ("set_base_pipelined", 0): "Base"}
MODE = {"&Slot": "ref:Slot", "&mut Slot": "mut:Slot", "u32": "v:u32", "f32": "v:f32", "bool": "v:bool",
        "NocAddr": "v:NocAddr", "Noc": "noc_mut"}
# primitives: name -> argument count (None: variadic)
PRIMS = {"cfg": 2, "set_base": (3, 4), "set_base_pipelined": (3, 4), "wait": 1, "fence": 0, "wall_clock": 0,
         "record": None, "play": None, "noc_id": 0, "noc_read": 6, "noc_write": 6, "noc_wait": 2, "local": 2, "read_ring": 3,
         "sfpu_constant": 2, "sfpu_control": 1}
SFPU_KW = ("inputs", "outputs", "constants", "preserve")


NOC_IDS = range(4, 16)  # the library's transaction ids (kernels' inferred ordering uses 0..3)


def ckernel_ops_path():
    """tt-lab's Tensix instruction builders (src/fw/ckernel_ops.h of this repository)."""
    path = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "src",
                                         "fw", "ckernel_ops.h"))
    if not os.path.exists(path):
        raise DslError(f"tt-lab's ckernel_ops.h not found at {path}")
    return path


_INSNS = None


def snake(n):
    """A ckernel_ops.h field name as a keyword: CfgContext -> cfg_context, Ch1_Y -> ch1_y."""
    return re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", n).lower()


def insns():
    """Tensix instruction builders: lowercase name -> [(keyword, width)] in field order (tt-lab's
    ckernel_ops.h TT_OP_* builders; widths from its _VALID checks)."""
    global _INSNS
    if _INSNS is None:
        text = open(ckernel_ops_path()).read().replace("\\\n", " ")
        widths = {}
        for m in re.finditer(r"#define TT_(\w+)_VALID\([^)]*\)\s*\(([^\n]*)", text):
            widths[m.group(1).lower()] = {a: int(w) for a, w in re.findall(r"is_valid\((\w+), (\d+)\)", m.group(2))}
        _INSNS = {}
        for m in re.finditer(r"#define TT_OP_(\w+)(?:\(([^)]*)\))?\s", text):
            name = m.group(1).lower()
            ps = [p.strip() for p in (m.group(2) or "").split(",") if p.strip()]
            _INSNS[name] = [(snake(p), widths.get(name, {}).get(p)) for p in ps]
    return _INSNS


class Fn:
    def __init__(self, name, node, params, ret, kw, engine):
        self.name, self.node, self.params, self.ret, self.kw, self.engine = name, node, params, ret, kw, engine
        self.body = None
        self.bindings = []


class TLib(Front):
    """Front end of a library module (reuses the kernel front end's expressions and statements)."""

    def __init__(self, path):
        super().__init__(path, None)
        self.inferred = True
        self.fns = {}  # name -> Fn
        self.engine = None  # (class name, {"constants", "control", "replays", "init"})
        self.noc_sites = {}  # node id -> transaction id
        self.next_id = NOC_IDS[0]
        self.sfpu_helpers = {}  # name -> FunctionDef (@sfpu_helper)
        self.ctypes = {}  # typed module constant -> its type (TYPES)
        self.stem = os.path.splitext(os.path.basename(path))[0]

    # ---- module ----
    def module(self):
        tree = ast.parse(self.src, self.path)
        consts = []
        defs = []
        for node in tree.body:
            if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                continue
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                if not (isinstance(node, ast.ImportFrom) and node.module == "ttpy.dsl"):
                    raise DslError("library modules import only from ttpy.dsl", node)
                continue
            if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
                t = ast.unparse(node.annotation)
                v = self.const_eval(node.value)
                if t not in TYPES or v is None:
                    raise DslError(f"typed constant {node.target.id}: one of {', '.join(TYPES)} = a compile-time "
                                   "integer", node)
                self.consts[node.target.id] = v
                self.ctypes[node.target.id] = t
                consts.append((node.target.id, v, node.lineno))
                continue
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                name = node.targets[0].id
                v = self.const_eval(node.value)
                if v is None:
                    v = self.fconst_eval(node.value)
                    if v is None:
                        raise DslError(f"module constant {name}: a compile-time integer or float expression", node.value)
                    self.fconsts[name] = v
                else:
                    self.consts[name] = v
                consts.append((name, v, node.lineno))
                continue
            if isinstance(node, ast.ClassDef) and [getattr(b, "id", None) for b in node.bases] == ["Engine"]:
                defs.append(node)
                continue
            if isinstance(node, ast.FunctionDef):
                defs.append(node)
                continue
            raise DslError(f"unsupported at library module level: {type(node).__name__}", node)
        # declarations first (functions may call later ones; the engine names its replay bodies)
        for node in defs:
            if isinstance(node, ast.ClassDef):
                self.engine_decl(node)
        for node in defs:
            if isinstance(node, ast.FunctionDef):
                self.fn_decl(node)
        if self.engine is None:
            raise DslError("a library module declares its engine: class <Name>(Engine): ...", tree)
        for name, (_ty, decl) in [(self.engine[0], self.engine)]:
            for slot, body in decl["replays"].items():
                if body not in self.fns:
                    raise DslError(f"engine replay body {body!r} is not a @tensix function of this module", decl["node"])
        for fn in self.fns.values():
            if fn.sfpu is not None:
                self.sfpu_body(fn)
            else:
                self.fn_body(fn)
        return N("lib", At(tree), consts=consts, fns=list(self.fns.values()), engine=self.engine)

    def engine_decl(self, node):
        if self.engine is not None:
            raise DslError("one engine per library module", node)
        decl = {"constants": {}, "control": 0, "replays": {}, "init": None, "node": node}
        for st in node.body:
            if isinstance(st, ast.Expr) and isinstance(st.value, ast.Constant):
                continue
            if not (isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name)):
                raise DslError("an engine declares constants = {...}, control = n, replays = {...}, init = name", st)
            k = st.targets[0].id
            if k == "constants":
                decl[k] = {self.const_eval(a): self.const_eval(b) for a, b in zip(st.value.keys, st.value.values)}
                if any(r not in (11, 12, 13, 14) or v is None for r, v in decl[k].items()):
                    raise DslError("constants: {LReg 11..14: FP32 bits}", st.value)
            elif k == "control":
                decl[k] = self.const_eval(st.value)
            elif k == "replays":
                decl[k] = {self.const_eval(a): b.id for a, b in zip(st.value.keys, st.value.values)}
            elif k == "init":
                decl[k] = st.value.id
            else:
                raise DslError(f"unknown engine field {k!r} (constants, control, replays, init)", st)
        if decl["init"] is None:
            raise DslError("the engine names its init function: init = <@tensix function taking the Tensix>", node)
        self.engine = (node.name, decl)

    def fn_decl(self, node):
        dnames = [getattr(d.func if isinstance(d, ast.Call) else d, "id", None) for d in node.decorator_list]
        if dnames == ["sfpu_helper"]:
            self.sfpu_helpers[node.name] = node
            return
        if dnames == ["sfpu"]:
            return self.sfpu_decl(node)
        deco = [d for d in node.decorator_list if getattr(d.func if isinstance(d, ast.Call) else d, "id", None) == "tensix"]
        if not deco or len(node.decorator_list) != 1:
            raise DslError("library functions are @tensix functions, @sfpu fragments or @sfpu_helper helpers", node)
        kw = {}
        if isinstance(deco[0], ast.Call):
            for k in deco[0].keywords:
                if k.arg in ("lregs_in", "lregs_out", "preserve"):
                    kw[k.arg] = tuple(self.const_eval(e) for e in k.value.elts)
                elif k.arg == "constants":
                    kw[k.arg] = {self.const_eval(a): self.const_eval(b) for a, b in zip(k.value.keys, k.value.values)}
                else:
                    raise DslError(f"@tensix({k.arg}=...): lregs_in, lregs_out, preserve, constants", k.value)
        params = []
        scratch = set()  # `Scratch` parameters: SlotMut whose bytes hold nothing on entry and are dead on return
        ename = self.engine[0]
        engine = False
        for i, a in enumerate(node.args.args):
            if a.annotation is None:
                raise DslError(f"parameter {a.arg} needs a type ({', '.join(ANN)}, {ename})", a)
            t = ast.unparse(a.annotation)
            if t == ename:
                if i != 0:
                    raise DslError(f"the engine ({ename}) is the first parameter (the method receiver)", a)
                engine = True
                params.append((a.arg, ename))
                continue
            m = re.fullmatch(r"Array\[(u32|f32), (\d+)\]", t)
            if m:
                params.append((a.arg, f"[{m.group(1)};{m.group(2)}]"))  # a local array, by reference
                continue
            if t not in ANN:
                raise DslError(f"parameter type {t}: one of {', '.join(ANN)}, Array[u32 | f32, n], {ename}", a.annotation)
            params.append((a.arg, ANN[t]))
            if t == "Scratch":
                scratch.add(a.arg)
        ret = ast.unparse(node.returns) if node.returns is not None else None
        if ret is not None and ret not in ("u32", "f32", "bool", ename):
            raise DslError(f"return type {ret}: u32, f32, bool (or the engine, from its init)", node.returns)
        if node.name in self.fns:
            raise DslError(f"{node.name} is defined twice", node)
        is_init = node.name == self.engine[1]["init"]
        if is_init and (params[:1] != [(params[0][0], "Tensix")] if params else True):
            raise DslError("the engine's init takes the Tensix: def init(t: Tensix) -> Engine", node)
        if is_init and ret != ename:
            raise DslError(f"the engine's init returns the engine (-> {ename})", node)
        f = Fn(node.name, node, params, ret, kw, engine)
        f.init = is_init
        f.scratch = scratch
        f.sfpu = None
        self.fns[node.name] = f

    # ---- SFPU fragments (ttpy.sfpu.lang) ----
    def sfpu_decl(self, node):
        d = node.decorator_list[0]
        spec = {"inputs": {}, "outputs": {}, "constants": {}, "preserve": ()}
        for k in (d.keywords if isinstance(d, ast.Call) else ()):
            if k.arg not in SFPU_KW:
                raise DslError(f"@sfpu({k.arg}=...): {', '.join(SFPU_KW)}", k.value)
            try:
                v = ast.literal_eval(k.value)
            except ValueError:
                v = None
            if k.arg == "preserve":
                ok = isinstance(v, tuple) and all(isinstance(r, int) and 0 <= r < 8 for r in v)
            elif k.arg == "constants":
                ok = isinstance(v, dict) and all(r in (11, 12, 13, 14) and isinstance(b, int) for r, b in v.items())
            else:
                ok = isinstance(v, dict) and all(isinstance(n, str) and isinstance(r, int) and (0 <= r < 8 or
                                                 (k.arg == "inputs" and 11 <= r <= 14)) for n, r in v.items())
            if not ok:
                raise DslError(f"@sfpu({k.arg}=...): " + {"preserve": "a tuple of LRegs 0..7",
                                                          "constants": "{LReg 11..14: bits}"}.get(
                    k.arg, "{name: LReg 0..7}"), k.value)
            spec[k.arg] = v
        params = []
        for a in node.args.args:
            if a.annotation is None:
                if a.arg not in spec["inputs"]:
                    raise DslError(f"{node.name}: {a.arg} is an LReg value (list it in inputs={{...}}) or a u32 "
                                   "scalar (annotate it)", a)
                continue
            t = ast.unparse(a.annotation)
            if t != "u32":
                raise DslError(f"{node.name}: a fragment's scalar parameters are u32 (Dst offsets, immediates), "
                               f"got {t}", a.annotation)
            params.append((a.arg, "u32"))
        if node.returns is not None:
            raise DslError(f"{node.name}: a fragment returns its outputs' values (outputs={{name: LReg}}), no "
                           "return type", node.returns)
        if node.name in self.fns:
            raise DslError(f"{node.name} is defined twice", node)
        kw = {"lregs_in": tuple(spec["inputs"].values()), "lregs_out": tuple(spec["outputs"].values()),
              "preserve": tuple(spec["preserve"]), "constants": dict(spec["constants"]), "sfpu": True}
        f = Fn(node.name, node, params, None, kw, False)
        f.init = False
        f.sfpu = spec
        self.fns[node.name] = f

    def sfpu_body(self, fn):
        """Compile a fragment (in-process, ttpy.sfpu.lang) into its Tensix instructions: tinsn statements
        whose run-time fields are expressions of the u32 parameters."""
        self.scopes = [{}]
        for name, ty in fn.params:
            fn.bindings.append(self.declare(name, ty, False, fn.node.lineno))
        spec = fn.sfpu
        consts = {k: v for k, v in self.consts.items() if isinstance(v, int)}
        try:
            frag = sfpu_lang.compile_fragment(
                fn.node, scalars={n: Scalar.param(n) for n, _ in fn.params}, inputs=spec["inputs"],
                outputs=spec["outputs"], constants=spec["constants"], preserve=spec["preserve"],
                helpers=self.sfpu_helpers, consts=consts, control=self.engine[1]["control"])
        except sfpu_lang.FragmentError as e:
            raise DslError(e.msg, Line(e.line or fn.node.lineno)) from None
        lo, hi = fn.node.lineno, fn.node.end_lineno
        body = []
        last = lo
        for nm, fields, line in frag.insns:
            # the C++ is line preserving: an instruction never goes on a line before the previous one's
            # (a region's closing SFPENCC carries its `with` line)
            line = max(line if line is not None and lo <= line <= hi else lo, last)
            last = line
            at = At(Line(line))
            args = [N("lit", at, ty="u32", value=v) if isinstance(v, int) else self.scalar_expr(v, line) for v in fields]
            body.append(N("eval", at, x=N("tinsn", at, op=nm, args=args)))
        fn.body = body
        fn.ret_x = None
        fn.ret_line = None
        fn.fragment = frag
        self.scopes = []

    def scalar_expr(self, s, line):
        node = ast.parse(s.source(), mode="eval").body
        for n in ast.walk(node):
            n.lineno = n.end_lineno = line
            n.col_offset, n.end_col_offset = 0, None
        return self.expr(node)

    def fn_body(self, fn):
        self.scopes = [{}]
        for name, ty in fn.params:
            b = self.declare(name, ty, False, fn.node.lineno)
            fn.bindings.append(b)
        body = fn.node.body
        if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
            body = body[1:]
        ret = None
        if body and isinstance(body[-1], ast.Return):
            body, ret = body[:-1], body[-1]
        self.cur_fn = fn
        fn.body = self.block(body)
        fn.ret_x = self.expr(ret.value) if ret is not None and ret.value is not None else None
        fn.ret_line = ret.lineno if ret is not None else None
        if fn.ret is not None and fn.ret != self.engine[0] and fn.ret_x is None:
            raise DslError(f"{fn.name} returns {fn.ret}: end with `return <value>`", fn.node)
        if fn.ret_x is not None and fn.ret_x.ty and fn.ret_x.ty != fn.ret:
            raise DslError(f"{fn.name} returns {fn.ret}, this is a {fn.ret_x.ty}", ret.value)
        self.scopes = []

    def st_Assign(self, st):
        r = super().st_Assign(st)
        if getattr(r, "kind", None) == "let" and r.pat == "one":
            x = r.x
            if x.kind == "prim" and x.name == "read_ring":
                r.bs[0].ring_slot = x.args[0]
            if x.kind == "ringm" and x.name == "take":
                r.bs[0].ring = x.ring
        elif getattr(r, "kind", None) == "assign" and r.x.kind in ("prim", "ringm") and r.x.ty in ("ReadRing", "RingSlot", "NocToken"):
            raise DslError(f"{ast.unparse(st.targets[0])} is assigned twice: rings, ring slots and NOC tokens are "
                           "bound once (a new name per transfer)", st)
        return r

    # ---- expressions ----
    def ex_Name(self, node):
        n = node.id
        if n in self.ctypes and self.lookup(n) is None:
            return N("const", At(node), ty=self.ctypes[n], name=n, value=self.consts[n])
        return super().ex_Name(node)

    def typed(self, x, want, node, what):
        """x where a `want` (u32 or a typed constant) is expected."""
        if want in TYPES:
            if x.ty != want:
                got = "an integer" if x.ty in ("u32", None) else f"a {x.ty}"
                raise DslError(f"{what} is a {want}, got {got}: use the module's {want} constants", node)
        elif x.ty in TYPES:
            raise DslError(f"{what} is an integer field, got a {x.ty}", node)
        elif x.ty not in ("u32", None):
            raise DslError(f"{what}: expected u32, got {x.ty}", node)

    def ex_BinOp(self, node):
        names = {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}
        if names & set(self.ctypes) or any(self.lookup(n) is not None and self.lookup(n).ty in TYPES for n in names):
            a, b = self.expr(node.left), self.expr(node.right)
            if a.ty in TYPES or b.ty in TYPES:
                if isinstance(node.op, ast.BitOr) and a.ty == b.ty:
                    return N("bin", At(node), ty=a.ty, var=False, op="|", a=a, b=b)
                ops = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.LShift: "<<", ast.RShift: ">>",
                       ast.BitAnd: "&", ast.BitOr: "|", ast.FloorDiv: "/", ast.Mod: "%"}
                if type(node.op) not in ops:
                    raise DslError("operators on typed constants: | (one type), or integer arithmetic", node)
                return N("bin", At(node), ty="u32", var=False, op=ops[type(node.op)], a=a, b=b)
        return self._ex_BinOp_plain(node)

    def _ex_BinOp_plain(self, node):
        if isinstance(node.op, ast.Mult) and isinstance(node.left, ast.List) and len(node.left.elts) == 1:
            n = self.const_eval(node.right)
            if n is None:
                raise DslError("[x] * n: n is a compile-time constant", node.right)
            x = self.expr(node.left.elts[0])
            return N("array_rep", At(node), ty=f"[{x.ty};{n}]", x=x, n=n)
        return super().ex_BinOp(node)

    def ex_Call(self, node):
        f = node.func
        if isinstance(f, ast.Name):
            name = f.id
            if name in insns():
                return self.insn(name, node)
            if name in PRIMS:
                return self.prim(name, node)
            if name in self.fns:
                return self.lcall(self.fns[name], [self.expr(a) for a in node.args], node)
        if isinstance(f, ast.Attribute):
            recv = self.expr(f.value)
            if recv.ty == self.engine[0] and f.attr in self.fns:
                return self.lcall(self.fns[f.attr], [recv] + [self.expr(a) for a in node.args], node)
            if recv.ty in ("&Slot", "&mut Slot"):
                return self.slot_method(recv, f.attr, node)
            if recv.ty == "ReadRing":
                return self.ring_method(recv, f.attr, node)
            if recv.ty == "Noc" and f.attr in ("read", "write"):
                raise DslError("library NOC transfers: noc_read / noc_write / noc_wait (a fixed library id each)", node)
        return super().ex_Call(node)

    def insn(self, name, node):
        ps = insns()[name]
        fields = [p for p, _w in ps]
        if name == "replay":
            raise DslError("replay: use record(slot, body) / play(slot, body) (the checker tracks the buffer's bodies)", node)
        if name.startswith("sfp"):
            raise DslError(f"{name}: SFPU code is value code in @sfpu fragments (LRegs allocated and gaps inserted by "
                           "the compiler; no raw SFPU instructions, LReg numbers or sfpnop in library source)", node)
        if node.args and len(ps) > 2:
            raise DslError(f"{name}: name the fields ({', '.join(f + '=' for f in fields)}; omitted ones are 0)", node)
        if node.args and (node.keywords or len(node.args) != len(ps)):
            raise DslError(f"{name} takes {len(ps)} fields ({', '.join(fields)}), got {len(node.args)}", node)
        given = dict(zip(fields, node.args))
        for k in node.keywords:
            if k.arg not in fields:
                raise DslError(f"{name} has no field {k.arg!r} (fields: {', '.join(fields)})", k.value)
            if k.arg in given:
                raise DslError(f"{name}: field {k.arg} given twice", k.value)
            given[k.arg] = k.value
        at = At(node)
        args = []
        for f, w in ps:
            a = given.get(f)
            if a is None:
                if (name, f) in TYPED_FIELDS:
                    raise DslError(f"{name}: {f}= (a {TYPED_FIELDS[name, f]}) is required", node)
                args.append(N("lit", at, ty="u32", value=0))
                continue
            x = self.expr(a)
            self.typed(x, TYPED_FIELDS.get((name, f), "u32"), a, f"{name}: {f}")
            v = self.const_eval(a)
            if v is not None and w is not None and not 0 <= v < (1 << w):
                raise DslError(f"{name}: {f} = {v} does not fit its {w}-bit field", a)
            args.append(x)
        return N("tinsn", at, op=name, args=args)

    def prim(self, name, node):
        n = PRIMS[name]
        if n is not None and len(node.args) not in (n if isinstance(n, tuple) else (n,)):
            raise DslError(f"{name} takes {' or '.join(map(str, n)) if isinstance(n, tuple) else n} arguments", node)
        if name in ("sfpu_constant", "sfpu_control"):
            return self.sfpu_config(name, node)
        if name in ("record", "play"):
            if len(node.args) < 2 or not isinstance(node.args[1], ast.Name) or node.args[1].id not in self.fns:
                raise DslError(f"{name}(replay slot, <@tensix body>, body arguments...)", node)
            body = self.fns[node.args[1].id]
            return N("prim", At(node), name=name, args=[self.expr(node.args[0])], body=body,
                     bargs=[self.expr(a) for a in node.args[2:]])
        args = [self.expr(a) for a in node.args]
        for i, (a, x) in enumerate(zip(node.args, args)):
            if (name, i) in TYPED_PRIMS:
                self.typed(x, TYPED_PRIMS[name, i], a, f"{name}: argument {i + 1}")
        ty = {"wall_clock": "u32", "noc_id": "NocId", "local": "NocAddr", "read_ring": "ReadRing"}.get(name)
        x = N("prim", At(node), ty=ty, name=name, args=args)
        if name in ("set_base", "set_base_pipelined", "local", "noc_read", "noc_write", "read_ring"):
            si = {"noc_read": 3, "noc_write": 2, "read_ring": 0}.get(name, 1 if name != "local" else 0)
            if args[si].ty not in ("&Slot", "&mut Slot", "RingSlot"):
                raise DslError(f"{name}: argument {si + 1} is a slot (or a ring slot), got {args[si].ty}", node.args[si])
        if name in ("noc_read", "noc_write", "noc_wait") and args[1].ty != "NocId":
            raise DslError(f"{name}: argument 2 is a library transaction id (from noc_id())", node.args[1])
        if name == "noc_id":
            x.id = self.alloc_ids(1, node)
        if name == "read_ring":
            n = self.const_eval(node.args[1])
            if n is None or not 2 <= n <= 4:
                raise DslError("read_ring(slot, n, bytes): n (2..4) is a compile-time constant", node.args[1])
            x.id = self.alloc_ids(n, node)
            x.n = n
        return x

    def sfpu_config(self, name, node):
        """`sfpu_constant(reg, bits)`: LReg 11..14 = bits (through LReg 0 and SFPCONFIG);
        `sfpu_control(word)`: the SFPU control word (lane configuration). Compile-time values."""
        vals = [self.const_eval(a) for a in node.args]
        if any(v is None for v in vals):
            raise DslError(f"{name}: compile-time arguments", node)
        at = At(node)

        def ins(op, *fs):
            return N("tinsn", at, op=op, args=[N("lit", at, ty="u32", value=v) for v in fs])

        if name == "sfpu_control":
            if not 0 <= vals[0] < 0x10000:
                raise DslError("sfpu_control(word): a 16-bit control word", node)
            seq = [ins("sfpconfig", vals[0], 15, 1)]
        else:
            reg, b = vals
            if reg not in (11, 12, 13, 14) or not 0 <= b <= 0xFFFFFFFF:
                raise DslError("sfpu_constant(reg, bits): LReg 11..14, 32-bit bits", node)
            if b & 0xFFFF == 0:
                seq = [ins("sfploadi", 0, 0, b >> 16)]
            else:
                seq = [ins("sfploadi", 0, 8, b >> 16), ins("sfploadi", 0, 10, b & 0xFFFF)]
            seq.append(ins("sfpconfig", 0, reg, 0))
        return N("tseq", at, ty=None, insns=seq)

    def alloc_ids(self, n, node):
        first = self.next_id
        if first + n - 1 > NOC_IDS[-1]:
            raise DslError(f"library NOC transaction ids exhausted ({len(NOC_IDS)}: ids {NOC_IDS[0]}..{NOC_IDS[-1]})", node)
        self.next_id += n
        return first

    def slot_method(self, recv, name, node):
        want = {"word": 1, "half": 1, "set_word": 2, "len": 0}
        if name not in want or len(node.args) != want[name]:
            raise DslError("slot methods: word(off), half(off), set_word(off, v), len()", node)
        if name == "set_word" and recv.ty != "&mut Slot":
            raise DslError(f"set_word on a read-only slot ({ast.unparse(node.func.value)} is a Slot, not SlotMut)", node)
        args = [self.expr(a) for a in node.args]
        for a, x in zip(node.args, args):
            if x.ty not in ("u32", None):
                raise DslError(f"{name}: expected u32, got {x.ty}", a)
        return N("slotm", At(node), ty=None if name == "set_word" else "u32", slot=recv, name=name, args=args)

    def ring_method(self, recv, name, node):
        want = {"fetch": 2, "take": 1, "release": 1, "finish": 0}
        if name not in want or len(node.args) != want[name]:
            raise DslError("read ring: fetch(noc, src), take(noc) -> slot, release(slot), finish()", node)
        args = [self.expr(a) for a in node.args]
        return N("ringm", At(node), ty="RingSlot" if name == "take" else None, ring=recv, name=name, args=args)

    def lcall(self, fn, args, node):
        if node.keywords:
            raise DslError(f"{fn.name}: positional arguments", node)
        if len(args) != len(fn.params):
            raise DslError(f"{fn.name} takes {len(fn.params)} arguments, got {len(args)}", node)
        for (pn, pt), a, an in zip(fn.params, args, [None] * (len(args) - len(node.args)) + list(node.args)):
            if pt in TYPES or a.ty in TYPES:
                self.typed(a, pt, an or node, f"{fn.name}: {pn}")
                continue
            ok = a.ty is None or a.ty == pt or (pt == "&Slot" and a.ty == "&mut Slot")
            if not ok:
                raise DslError(f"{fn.name}: {pn} is a {pt}, got {a.ty}", an or node)
        return N("lcall", At(node), ty=fn.ret, fn=fn, args=args)

    # ---- the kernel-side view: methods on the engine type, its init on the Tensix ----
    def surface(self):
        """(METHODS entries, CONSUMES entries) for kernels importing this library."""
        ename = self.engine[0]
        methods, consumes = {}, set()
        for fn in self.fns.values():
            if fn.init:
                methods[("Tensix", fn.name)] = ([], ename)
                consumes.add(("Tensix", fn.name))
            elif fn.engine:
                methods[(ename, fn.name)] = ([MODE[t] for _, t in fn.params[1:]], fn.ret)
        return methods, consumes


C_TY = {"&Slot": "const dsl::L1Slot &", "&mut Slot": "dsl::L1Slot &", "u32": "uint32_t", "f32": "float", "bool": "bool",
        "NocAddr": "dsl::NocAddr", "Noc": "dsl::Noc &", **{t: "uint32_t" for t in TYPES}}


class TC(C):
    """C++ for a library module, a header in namespace `<lib>_lib`: the engine struct (its methods declared
    up front, defined out of line at their own lines), its init function, private helpers, all inline.

    A helper called with compile-time arguments only (`unpack0_block(0)`, `sfpu_swiglu_body(2)`) gets a copy
    specialized to them (`unpack0_block__0`, appended after the module), so its instructions are inline
    `.ttinsn` words in the BRISC code rather than run-time pushes."""

    subst = {}  # binding id -> value (inside a specialized copy)
    specs = None  # name -> (Fn, values): the copies to emit (shared by the nested emitters)

    def module(self, m, path, name):
        if self.specs is None:
            self.specs = {}
        self.decls = []
        for cname, val, line in m.consts:
            self.emit(line, const_decl(cname, val))
        ename, decl = m.engine
        self.ename = ename
        methods = []
        for fn in m.fns:
            sig = self.fn(fn)
            if fn.engine and not fn.init:
                methods.append(sig + ";")
        body = self.body_text()
        specs = self.emit_specs()
        head = ["#pragma once", '#include "dsl/hal.h"', f"namespace {name}_lib {{",
                f"// the Tensix as `{decl['init']}` leaves it (checked: every method restores it)",
                f"struct {ename} {{ {' '.join(methods)} }};"]
        head += [d + ";" for d in self.decls]
        head.append(f'#line 1 "{path}"')
        return "\n".join(head) + "\n" + body + "\n" + "\n".join(specs) + "\n} // namespace\n"

    def cval(self, e):
        """The value of an expression known at compile time here (substituted parameters included)."""
        k = e.kind
        if k == "lit":
            return e.value if isinstance(e.value, (int, bool)) else None
        if k == "const":
            return e.value if isinstance(e.value, int) else None
        if k == "var":
            return self.subst.get(e.b.id)
        if k in ("bin", "cmp"):
            a, b = self.cval(e.a), self.cval(e.b)
            if a is None or b is None or isinstance(a, bool) or isinstance(b, bool):
                return None
            if k == "cmp":
                return {"==": a == b, "!=": a != b, "<": a < b, "<=": a <= b, ">": a > b, ">=": a >= b}[e.op]
            try:
                r = {"+": a + b, "-": a - b, "*": a * b, "/": a // b, "%": a % b, "<<": a << b, ">>": a >> b,
                     "&": a & b, "|": a | b, "^": a ^ b}[e.op]
            except (KeyError, ZeroDivisionError):
                return None
            return r & 0xFFFFFFFF
        if k == "ifx":
            c = self.cval(e.c)
            return (self.cval(e.a) if c else self.cval(e.b)) if isinstance(c, bool) else None
        if k == "not":
            a = self.cval(e.a)
            return (not a) if isinstance(a, bool) else None
        if k == "builtin" and e.name in ("min", "max"):
            vs = [self.cval(v) for v in e.args]
            return None if any(v is None or isinstance(v, bool) for v in vs) else (min(vs) if e.name == "min" else max(vs))
        return None

    def specializable(self, fn):
        if fn.engine or fn.init or not fn.params or any(t not in ("u32", "bool") + TYPES for _n, t in fn.params):
            return False
        ids = {b.id for b in fn.bindings}

        def assigns(x):
            if isinstance(x, list):
                return any(assigns(y) for y in x)
            if not isinstance(x, N):
                return False
            if x.kind == "assign" and x.target.kind == "var" and x.target.b.id in ids:
                return True
            return any(assigns(v) for v in x.__dict__.values() if isinstance(v, (N, list)))

        return not assigns(fn.body)

    def is_const(self, e):
        k = e.kind
        if k in ("lit", "const"):
            return True
        if k == "var":
            return e.b.id in self.subst
        if k == "bin":
            return self.is_const(e.a) and self.is_const(e.b)
        return self.cval(e) is not None

    def x_var(self, e):
        if e.b.id in self.subst:
            v = self.subst[e.b.id]
            return ("true" if v else "false") if isinstance(v, bool) else f"{v}u"
        return super().x_var(e)

    def emit_specs(self):
        out, done = [], set()
        while True:
            todo = [k for k in self.specs if k not in done]
            if not todo:
                return out
            for name in todo:
                done.add(name)
                fn, vals = self.specs[name]
                sub = TC(self.lines)
                sub.specs = self.specs
                sub.ename = self.ename
                sub.decls = self.decls
                sub.subst = {b.id: v for b, v in zip(fn.bindings, vals)}
                sub.fn(fn, name=name)
                out.append(" ".join(t.strip() for t in sub.out if t.strip()))

    def param(self, ty, name):
        if ty.startswith("["):
            elem, n = ty[1:-1].split(";")
            return f"dsl::Array<{SCALAR[elem.strip()]}, {n.strip()}> &{name}"
        return f"{C_TY[ty]} {name}"

    def fn(self, fn, name=None):
        """Emit one function at its lines; returns its declaration (the signature)."""
        node = fn.node
        line = node.lineno
        ps = [self.param(ty, b.name) for (_p, ty), b in zip(fn.params, fn.bindings)
              if ty not in (self.ename, "Tensix") and b.id not in self.subst]
        ret = {None: "void", "u32": "uint32_t", "f32": "float", "bool": "bool"}.get(fn.ret, self.ename)
        me = fn.bindings[0].name if fn.bindings else None
        if fn.init:
            sig = f"{ret} {fn.name}(dsl::Tensix {me}{''.join(', ' + p for p in ps)})"
            self.decls.append("inline " + sig)
            self.emit(line, f"inline {sig} {{")
        elif fn.engine:
            sig = f"{ret} {fn.name}({', '.join(ps)})"
            self.emit(line, f"inline {ret} {self.ename}::{fn.name}({', '.join(ps)}) {{ [[maybe_unused]] {self.ename} &{me} = *this;")
        else:
            sig = f"{ret} {name or fn.name}({', '.join(ps)})"
            self.decls.append("[[gnu::always_inline]] inline " + sig)
            self.emit(line, f"[[gnu::always_inline]] inline {sig} {{")
        self.scoped(lambda: self.block(fn.body))
        end = node.end_lineno
        if fn.ret_x is not None:
            self.emit(fn.ret_line, f"return {self.x(fn.ret_x)};")
        if fn.init:
            self.emit(end, f"(void){me}; return {self.ename}{{}}; }}")
        else:
            self.emit(end, "}")
        return sig

    def block(self, body):
        # line-preserving output: a block's statements are emitted in line order, so they must be in it
        prev = 0
        for st in body:
            if st.at.line < prev:
                raise DslError(f"internal: statement at line {st.at.line} follows line {prev} (the C++ would reorder "
                               "them)", st.at)
            prev = st.at.line
        super().block(body)

    # ---- expressions ----
    def x_array_rep(self, e):
        return f"dsl::array_rep<{SCALAR[e.x.ty]}, {e.n}>({self.x(e.x)})"

    def insn(self, e):
        args = ", ".join(self.x(a) for a in e.args)
        return e.op.upper() + (f"({args})" if insns()[e.op] else "")

    def x_tinsn(self, e):
        if all(self.is_const(a) for a in e.args):
            return f"TTI_{self.insn(e)}"
        return f"dsl::push(TT_OP_{self.insn(e)})"

    def x_tseq(self, e):
        return "({ " + " ".join(self.x(i) + ";" for i in e.insns) + " })"

    def x_prim(self, e):
        a = [self.x(x) for x in e.args]
        n = e.name
        if n == "cfg":
            return f"dsl::cfg({a[0]}, {a[1]})"
        if n in ("set_base", "set_base_pipelined"):
            slot, off = self.slot_arg(e.args[1], a[2])
            if len(a) == 4:
                return f"({{ DSL_CHECK({off} + {a[3]} <= {slot}.len()); dsl::{n}({a[0]}, {slot}, {off}); }})"
            return f"dsl::{n}({a[0]}, {slot}, {off})"
        if n == "wait":
            return f"dsl::wait({a[0]})"
        if n == "fence":
            return "dsl::fence()"
        if n == "wall_clock":
            return "uint32_t(dsl::wall_clock())"
        if n == "local":
            slot, off = self.slot_arg(e.args[0], a[1])
            return f"dsl::local({slot}, {off})"
        if n == "noc_id":
            return f"dsl::txn({e.id}u)"
        if n == "noc_read":
            slot, off = self.slot_arg(e.args[3], a[4])
            return f"dsl::read({a[0]}, {a[1]}, {a[2]}, {slot}, {off}, {a[5]})"
        if n == "noc_write":
            slot, off = self.slot_arg(e.args[2], a[3])
            return f"dsl::write({a[0]}, {a[1]}, {slot}, {off}, {a[4]}, {a[5]})"
        if n == "noc_wait":
            return f"{a[0]}.barrier_raw({a[1]})"
        if n == "read_ring":
            return f"dsl::ReadRing({e.id}u, {e.n}u, {a[2]})"
        if n == "record":
            return f"({{ TTI_REPLAY({a[0]}, {e.count}, 0, 1); {self.body_call(e)}; }})"
        if n == "play":
            return f"TTI_REPLAY({a[0]}, {e.count}, 0, 0)"
        raise AssertionError(n)

    def body_call(self, e):
        return f"{e.body.name}({', '.join(self.x(x) for x in e.bargs)})"

    def slot_arg(self, x, off):
        if x.ty == "RingSlot":
            return self.x(x.b.ring.b.ring_slot), f"({self.x(x)} + {off})"
        return self.x(x), off

    def x_slotm(self, e):
        s = self.x(e.slot)
        a = [self.x(x) for x in e.args]
        if e.name == "len":
            return f"{s}.len()"
        if e.name == "set_word":
            return f"dsl::set_word({s}, {a[0]}, {a[1]})"
        return f"dsl::{e.name}({s}, {a[0]})"

    def x_ringm(self, e):
        r = self.x(e.ring)
        a = [self.x(x) for x in e.args]
        if e.name == "fetch":
            return f"{r}.fetch({a[0]}, {a[1]}, {self.x(e.ring.b.ring_slot)})"
        if e.name == "take":
            return f"{r}.take({a[0]})"
        if e.name == "release":
            return f"{r}.release()"
        return f"{r}.finish()"

    def x_lcall(self, e):
        fn = e.fn
        a = [self.x(x) for x in e.args]
        if fn.engine:
            return f"{a[0]}.{fn.name}({', '.join(a[1:])})"
        if self.specs is not None and self.specializable(fn):
            vals = [self.cval(x) for x in e.args]
            if all(v is not None for v in vals):
                name = fn.name + "__" + "_".join(str(int(v)) for v in vals)
                self.specs.setdefault(name, (fn, vals))
                return f"{name}()"
        return f"{fn.name}({', '.join(a)})"


def compile_lib_c(path, name):
    f, m = load(path)
    c = TC(f.lines)
    c.specs = {}
    return c.module(m, path, name)


def load(path):
    """Parse and check a library module: (TLib, module IR)."""
    from .tcheck import check_lib

    f = TLib(path)
    try:
        m = f.module()
        f.inferred = check_lib(f, m)
    except DslError as e:
        if not hasattr(e, "path"):
            e.path, e.lines = path, f.lines
        raise
    return f, m


_LIBS = {}


def for_kernel(name, kernel_path):
    """The library `lib/<name>.py` a kernel imports (cached per process): next to the kernel's directory
    (a project's own libraries), else ttpy.dsl's (ttpy/dsl/lib)."""
    path = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(kernel_path)), "..", "lib", name + ".py"))
    if not os.path.exists(path):
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "lib", name + ".py")
    if not os.path.exists(path):
        raise DslError(f"no library module {path}")
    if path not in _LIBS:
        _LIBS[path] = load(path)
    return path, _LIBS[path]


# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Front end: Python syntax (parsed with `ast`, never executed) -> typed kernel IR (ir.py).

Checks done here (static, local): names and scopes, launch-argument fields against
the schema (in-file, or <args-dir>/<schema>.args), enum members (Dst blocks 0..7), argument kinds the HAL surface declares
(hal.py; e.g. a raw u32 where a Fmt is expected), variables rebound to another type (a `Pending`
where a `Txn` was: a missing `.wait()`), L1 budgets decidable from the source, and the static parts
of the core-group protocol (rounds against the schema's counters, constant in-range rounds, disjoint
in-bounds member records). Flow-sensitive checks (ownership of L1 slots, linear tokens, group rounds
per path, uniformity) are in check.py.
"""

import ast
import copy
import difflib
import os
import re

from . import hal
from .ir import At, Binding, Line, N


class DslError(Exception):
    def __init__(self, msg, at=None):
        super().__init__(msg)
        self.msg = msg
        if at is not None and not isinstance(at, At):
            at = At(at)
        self.at = at


def render(path, src_lines, e):
    at = e.at or At(None)
    line = src_lines[at.line - 1] if 0 < at.line <= len(src_lines) else ""
    end = at.end_col if (at.end_col is not None and at.end_line == at.line) else len(line.rstrip())
    width = max(1, end - at.col)
    return f"{path}:{at.line}:{at.col + 1}: error: {e.msg}\n    {line.rstrip()}\n    {' ' * at.col}{'^' * width}\n"


def parse_args_schema(path):
    """The kernel struct of an <args-dir>/*.args file: (name, {field: (kind, count)})."""
    items, cur, kname = {}, None, None
    for raw in open(path):
        line = raw.split("#")[0].strip()
        if not line:
            continue
        parts = line.split()
        if parts[0] in ("kernel", "struct"):
            cur = items.setdefault(parts[1], {})
            if parts[0] == "kernel":
                kname = parts[1]
        elif parts[0] == "end":
            cur = None
        elif cur is not None and len(parts) == 2:
            kind, name = parts
            m = re.match(r"(\w+)\[(\d+)\]", name)
            cur[m.group(1) if m else name] = (kind, int(m.group(2)) if m else None)
    return kname, items[kname]


BINOPS = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.FloorDiv: "/", ast.Mod: "%", ast.LShift: "<<",
          ast.RShift: ">>", ast.BitAnd: "&", ast.BitOr: "|", ast.BitXor: "^"}
CMPOPS = {ast.Eq: "==", ast.NotEq: "!=", ast.Lt: "<", ast.LtE: "<=", ast.Gt: ">", ast.GtE: ">="}
PYOPS = {"+": lambda a, b: a + b, "-": lambda a, b: a - b, "*": lambda a, b: a * b, "/": lambda a, b: a // b,
         "%": lambda a, b: a % b, "<<": lambda a, b: a << b, ">>": lambda a, b: a >> b, "&": lambda a, b: a & b,
         "|": lambda a, b: a | b, "^": lambda a, b: a ^ b}


# The inferred-ordering surface: Tensix operations the kernel states as intent (the compiler
# opens / drains queues, orders Dst reuse, sets pack bases and formats); argument modes as in hal.py.
TOPS = {
    "unpack": ["ref:Slot", "v:u32", "v:Fmt", "v:DstBlock"],
    "unpack_srca": ["ref:Slot", "v:u32", "v:Fmt", "v:DstBlock"],
    "unpack_dst": ["ref:Slot", "v:u32", "v:Fmt", "v:DstBlock"],
    "unpack_bcast": ["ref:Slot", "v:u32", "v:Fmt", "v:Bcast", "v:DstBlock"],
    "rows": ["v:S"],
    "once": ["v:S"],
    "pack": ["mut:Slot"],
    "set_const": ["v", "v:u32"],
    "eltwise_tile": ["v:FpuOp", "ref:Slot", "ref:Slot", "mut:Slot"],
    "unpack_unit": ["ref:Slot", "v:u32"],
    "unpack_operand": ["ref:Slot", "v:u32", "v:Fmt", "v:u32", "v:DstBlock"],
    "eltwise32": ["ref:ElwTile", "ref:Slot", "v:u32", "ref:Slot", "v:u32"],
    "mm_zero": [],
    "mm_addend": ["ref:Slot", "v:u32"],
    "mm_product": ["ref:Slot", "v:u32", "ref:Slot", "v:u32"],
}
# Inferred-ordering NOC operations (HAL `Pending` argument order, without the transaction id)
# C++ keywords that are Python identifiers: not DSL names (the C++ uses DSL names as they are)
CPP_KEYWORDS = {"alignas", "alignof", "and_eq", "asm", "auto", "bitand", "bitor", "bool", "case", "catch", "char",
                "char8_t", "char16_t", "char32_t", "compl", "concept", "const", "consteval", "constexpr", "constinit",
                "const_cast", "co_await", "co_return", "co_yield", "decltype", "default", "delete", "do", "double",
                "dynamic_cast", "enum", "explicit", "export", "extern", "float", "friend", "goto", "inline", "int",
                "long", "mutable", "namespace", "new", "noexcept", "not_eq", "nullptr", "operator", "or_eq",
                "private", "protected", "public", "register", "reinterpret_cast", "requires", "short", "signed",
                "sizeof", "static", "static_assert", "static_cast", "struct", "switch", "template", "this",
                "thread_local", "throw", "typedef", "typeid", "typename", "union", "unsigned", "using", "virtual",
                "void", "volatile", "wchar_t", "xor", "xor_eq"}

NOC_OPS = {
    "read": ["noc_mut", "v:NocAddr", "mut:Slot", "v:u32"],
    "write": ["noc_mut", "ref:Slot", "v:NocAddr", "v:u32"],
    "read_pieces": ["noc_mut", "mut:Slot", "v:u32", "v"],
    "write_pieces": ["noc_mut", "ref:Slot", "v:u32", "v"],
}


# f32 builtins: fused multiply-add, FP32 bits <-> f32, integer -> f32 (BRISC's FPU; no division)
F32_BUILTINS = ("fma", "bits", "from_bits", "float")
def value_layer_only(node, what, value_form):
    """Effect constructs only the value layer emits (flow.py marks the nodes it makes): a kernel writes the
    value form instead."""
    if not getattr(node, "_vl_new", False):
        raise DslError(f"{what} is the value layer's: write {value_form}", node)


HELPER_PARAM_TYPES = ("u32", "f32", "bool", "Fmt", "NocAddr", "Buffer")  # annotations a helper parameter may carry


def f32_round(v):
    """A Python float literal as the nearest f32 to its decimal text (round to nearest even, once:
    going through the double could round twice)."""
    from fractions import Fraction

    return fraction_to_f32(Fraction(repr(v))) if v else 0.0


def fraction_to_f32(q):
    """An exact rational rounded once to the nearest f32 (ties to even); normal range only."""
    import struct
    from fractions import Fraction

    if q == 0:
        return 0.0
    sign, q = (-1.0 if q < 0 else 1.0), abs(q)
    e = q.numerator.bit_length() - q.denominator.bit_length()
    while Fraction(2) ** e > q:
        e -= 1
    while Fraction(2) ** (e + 1) <= q:
        e += 1
    m = q / Fraction(2) ** (e - 23)  # in [2^23, 2^24)
    n = m.numerator // m.denominator
    rem = m - n
    if rem > Fraction(1, 2) or (rem == Fraction(1, 2) and n % 2):
        n += 1
    if not -126 <= e <= 127:
        raise ValueError("float constant outside the normal f32 range")
    v = sign * float(n) * 2.0 ** (e - 23)
    return struct.unpack("<f", struct.pack("<f", v))[0]


from .surface import Surface  # noqa: E402  (after DslError: it imports it)
from .ext import FrontExt  # noqa: E402
from .ext_rr import FrontRR  # noqa: E402
from .ext_views import FrontViews, view_elem  # noqa: E402
from .ext_dm import FrontDM  # noqa: E402


def _walk_nodes(x):
    from .infer import walk
    return walk(x)


def load_catalog():
    """Parameterized SFPU stream tables (sfpu_streams.py CATALOG): name -> parameter
    specs, "name" (one bit) or "name:n" (an n-bit field), packed into the table index from bit 0 in order."""
    from .sfpu_streams import CATALOG

    return {name: list(ps) for name, ps in CATALOG}


class Front(Surface, FrontExt, FrontRR, FrontViews, FrontDM):
    def __init__(self, path, args_dir, shape=None, variant=None):
        self.variant = dict(variant) if variant else None  # compile-time variant values (variants=)
        self.variants = {}
        self.shape = shape  # launch shape being compiled (kernels with shapes=(...))
        self.sfpu_sections = []  # @sfpu sections, lowered (sfpu_streams.SfpuSection: compiled by ttpy.sfpu)
        self.sfpu_streams = {}  # section name -> stream constant
        self.sfpu_meta = {}  # stream constant -> Dst blocks it touches
        self.sfpu_fns = {}  # @sfpu value functions (parameters: tiles, f32 constants): compiled per call site (flow.py)
        self.arg_classes = {}  # in-file launch-argument classes
        self.argtypes = {}  # typed launch-argument fields: name -> (kind, names)
        self.args_text = None  # generated .args text (in-file schema)
        self.fmt_bindings = {}
        self.l1_region = None
        self.scratch_field = None
        self.conds = []  # source of the dynamic conditions enclosing the code being compiled
        self.catalog = load_catalog()
        self.inferred = False
        self.path = path
        self.src = open(path).read()
        self.lines = self.src.splitlines()
        self.args_dir = args_dir
        self.consts = {}
        self.fconsts = {}  # f32 module constants
        self.libs = []  # (name, path, TLib, module IR) of imported DSL libraries
        self.scopes = []
        self.params = []  # stack of helper / static parameter name sets
        self.helpers = {}
        self.group = None
        self.tensix_init = None  # line of the call that configured (consumed) k.tensix
        self.group_binding = None
        self.param_types = {}  # static-loop names: (type when every item agrees, varying)
        self.param_items = {}  # static-loop names: their items' expressions
        self.helper_ctx = []  # (scope index, nonlocal names) of the helpers being compiled
        self.kname = None
        self.schema = None
        self.varying = set()

    # ---- module ----
    def module(self):
        tree = ast.parse(self.src, self.path)
        consts, kernel = [], None
        for node in tree.body:
            if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                continue
            if isinstance(node, ast.ImportFrom) and node.module == "lib":
                # DSL library modules (ttpy/dsl/lib/<name>.py, tlib.py): their engine's methods
                from . import tlib

                for alias in node.names:
                    path, (lf, lm) = tlib.for_kernel(alias.name, self.path)
                    methods, consumes = lf.surface()
                    hal.METHODS.update(methods)
                    hal.CONSUMES.update(consumes)
                    self.libs.append((alias.name, path, lf, lm))
                continue
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                if not (isinstance(node, ast.ImportFrom) and node.module == "ttpy.dsl"):
                    raise DslError("kernels import only from ttpy.dsl and DSL libraries (`from lib import <name>`)", node)
                continue
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                name = node.targets[0].id
                val = self.const_eval(node.value)
                if val is None:
                    fv = self.fconst_eval(node.value)
                    if fv is not None:
                        self.fconsts[name] = fv
                        consts.append((name, fv, node.lineno))
                        continue
                    raise DslError(f"module constant {name} must be a compile-time integer or float expression", node.value)
                self.consts[name] = val
                consts.append((name, val, node.lineno))
                continue
            if isinstance(node, ast.ClassDef) and [getattr(b, "id", None) for b in node.bases] == ["Args"]:
                self.args_class(node)
                continue
            if isinstance(node, ast.FunctionDef) and any(
                    getattr(d.func if isinstance(d, ast.Call) else d, "id", None) == "sfpu" for d in node.decorator_list):
                self.sfpu_def(node)
                continue
            if isinstance(node, ast.FunctionDef):
                if kernel is not None:
                    raise DslError("a kernel module defines one @kernel function (helpers go inside it)", node)
                kernel = self.kernel(node)
                continue
            raise DslError(f"unsupported at module level: {type(node).__name__}", node)
        if kernel is None:
            raise DslError("no @kernel function", tree)
        return N("module", At(tree), consts=consts, kernel=kernel, libs=[n for n, _p, _f, _m in self.libs])

    # ---- @sfpu sections: SFPU value code, lowered to expression trees on ttpy.sfpu's value IR (sfpu_streams.py) ----
    SFPU_BLOCKS = {"W": 0, "A": 64, "S1": 128, "S2": 192, "M": 256, "RB": 320, "G": 384, "B": 448}
    SFPU_CALLER = {"K_A": 11, "K_B": 12, "K_C": 13}
    SFPU_FNS = {"rsqrt_newton": 1, "ne0": 1}

    def sfpu_def(self, fn):
        """@sfpu(callers=3) def name(): value code on the current SFPU row group of Dst blocks W, A, S1,
        S2, M, RB, G, B (64-row blocks of 32-bit Dst), caller constants K_A, K_B, K_C. Becomes the
        row stream `name` (a constant: k.stream(name))."""
        deco = next(d for d in fn.decorator_list if getattr(d.func if isinstance(d, ast.Call) else d, "id", None) == "sfpu")
        callers = 3
        if isinstance(deco, ast.Call):
            for kw in deco.keywords:
                if kw.arg != "callers" or self.const_eval(kw.value) not in (0, 1, 2, 3):
                    raise DslError("@sfpu(callers=0..3): how many of K_A, K_B, K_C the stream reads", kw.value)
                callers = self.const_eval(kw.value)
        if fn.args.args:
            self.sfpu_value_fn(fn, deco)
            return
        self.sfpu_section(f"DSL_{fn.name.upper()}", fn.name, callers, fn.body, fn)

    def sfpu_value_fn(self, fn, deco):
        """@sfpu def f(x, y, c: f32): value code returning one tile value. Unannotated parameters are tiles
        (in Dst blocks the value layer allocates), `f32` parameters caller constants (set by the value layer
        from the call's arguments)."""
        if isinstance(deco, ast.Call) and deco.keywords:
            raise DslError("an @sfpu value function takes its constants as f32 parameters (no callers=)", deco)
        scalars = [a for a in fn.args.args if a.annotation is not None]
        for a in scalars:
            if ast.unparse(a.annotation) != "f32":
                raise DslError("an @sfpu parameter is a tile (no annotation) or a constant (`: f32`)", a.annotation)
        if len(scalars) > 3:
            raise DslError("an @sfpu value function takes at most three f32 constants (the caller constants)", scalars[3])
        if not fn.body or not isinstance(fn.body[-1], ast.Return) or fn.body[-1].value is None:
            raise DslError("an @sfpu value function ends with `return value`", fn)
        for st in fn.body[:-1]:
            if isinstance(st, ast.Expr) and isinstance(st.value, ast.Constant) and isinstance(st.value.value, str):
                continue
            if not (isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name)):
                raise DslError("an @sfpu value function is `name = value` statements and `return value`", st)
        for st in fn.body:
            for n in ast.walk(st):
                if isinstance(n, ast.Call) and getattr(n.func, "id", None) in ("load", "store", "store_last"):
                    raise DslError("an @sfpu value function names its tiles as parameters (no load / store)", n)
        self.sfpu_fns[fn.name] = fn

    def sfpu_instance(self, fname, in_blocks, out_block, nconst, node):
        """The row stream of @sfpu value function `fname` with its tile parameters in Dst blocks `in_blocks`
        and its value stored to `out_block`: a stream constant (and its name for k.stream)."""
        fn = self.sfpu_fns[fname]
        names = list(self.SFPU_BLOCKS)
        tag = "" if set(in_blocks) | {out_block} == {0} else "_" + "".join(names[b] for b in in_blocks) + "_" + names[out_block]
        pyname = fname + tag
        if pyname in self.sfpu_streams:
            return pyname
        tiles = [a.arg for a in fn.args.args if a.annotation is None]
        consts = [a.arg for a in fn.args.args if a.annotation is not None]
        sub = {p: ast.Call(func=ast.Name(id="load", ctx=ast.Load()), args=[ast.Name(id=names[b], ctx=ast.Load())],
                           keywords=[]) for p, b in zip(tiles, in_blocks)}
        sub.update({p: ast.Name(id=["K_A", "K_B", "K_C"][i], ctx=ast.Load()) for i, p in enumerate(consts)})

        class R(ast.NodeTransformer):
            def visit_Name(self, n):
                return ast.copy_location(copy.deepcopy(sub[n.id]), n) if n.id in sub else n

        body = [R().visit(copy.deepcopy(st)) for st in fn.body[:-1]]
        ret = fn.body[-1]
        store = ast.Expr(value=ast.Call(func=ast.Name(id="store_last", ctx=ast.Load()),
                                        args=[R().visit(copy.deepcopy(ret.value)), ast.Name(id=names[out_block], ctx=ast.Load())],
                                        keywords=[]))
        ast.copy_location(store, ret)
        ast.fix_missing_locations(store)
        for st in body + [store]:
            ast.fix_missing_locations(st)
        self.sfpu_section(f"DSL_{pyname.upper()}", pyname, len(consts), body + [store], fn)
        return pyname

    def sfpu_section(self, name, pyname, callers, stmts, fn):
        body = []
        env = set()
        stored_last = False
        for st in stmts:
            if isinstance(st, ast.Expr) and isinstance(st.value, ast.Constant) and isinstance(st.value.value, str):
                continue
            if isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name):
                body.append(("let", st.targets[0].id, self.sx(st.value, env, callers)))
                env.add(st.targets[0].id)
                continue
            if isinstance(st, ast.Expr) and isinstance(st.value, ast.Call) and getattr(st.value.func, "id", None) in ("store", "store_last"):
                c = st.value
                if len(c.args) != 2:
                    raise DslError(f"{c.func.id}(value, block)", c)
                blk = self.sfpu_block(c.args[1])
                body.append(("st" if c.func.id == "store" else "st_last", self.sx(c.args[0], env, callers), blk))
                stored_last = stored_last or c.func.id == "store_last"
                continue
            raise DslError("an @sfpu section is `name = value`, store(value, block), store_last(value, block)", st)
        if not stored_last:
            raise DslError("a row stream ends with store_last(value, block) (it advances the Dst row group)", fn)
        from .sfpu_streams import SfpuSection

        sec = SfpuSection(name, callers, body)
        self.sfpu_sections.append(sec)
        self.sfpu_streams[pyname] = name
        self.sfpu_meta[name] = sec.blocks()

    def sfpu_block(self, node):
        if isinstance(node, ast.Name) and node.id in self.SFPU_BLOCKS:
            return self.SFPU_BLOCKS[node.id]
        raise DslError(f"a Dst block: {', '.join(self.SFPU_BLOCKS)}", node)

    def sx(self, e, env, callers):
        if isinstance(e, ast.Constant) and isinstance(e.value, (int, float)) and not isinstance(e.value, bool):
            return ("f", float(e.value))
        if isinstance(e, ast.Name):
            if e.id in env:
                return ("ref", e.id)
            if e.id in self.SFPU_CALLER:
                if self.SFPU_CALLER[e.id] - 11 >= callers:
                    raise DslError(f"{e.id} is not one of this section's {callers} caller constants", e)
                return ("in", self.SFPU_CALLER[e.id])
            if e.id in self.SFPU_BLOCKS:
                raise DslError(f"{e.id} is a Dst block, not a value: load({e.id})", e)
            raise DslError(f"name {e.id!r} is not defined in this @sfpu section", e)
        if isinstance(e, ast.BinOp) and type(e.op) in (ast.Add, ast.Sub, ast.Mult):
            op = {ast.Add: "add", ast.Sub: "sub", ast.Mult: "mul"}[type(e.op)]
            return (op, self.sx(e.left, env, callers), self.sx(e.right, env, callers))
        if isinstance(e, ast.Call) and isinstance(e.func, ast.Attribute) and e.func.attr == "rounded" and not e.args:
            return ("rounded", self.sx(e.func.value, env, callers))
        if isinstance(e, ast.Call) and isinstance(e.func, ast.Name):
            f = e.func.id
            if f == "load" and len(e.args) == 1:
                return ("ld", self.sfpu_block(e.args[0]))
            if f == "select" and len(e.args) == 3:
                c = e.args[0]
                if not (isinstance(c, ast.Call) and getattr(c.func, "id", None) == "ne0"):
                    raise DslError("select(ne0(x), if_nonzero, otherwise)", c)
                return ("select_ne0", self.sx(c.args[0], env, callers), self.sx(e.args[1], env, callers),
                        self.sx(e.args[2], env, callers))
            if f in self.SFPU_FNS and len(e.args) == self.SFPU_FNS[f] and f != "ne0":
                return (f,) + tuple(self.sx(a, env, callers) for a in e.args)
            raise DslError(f"{f}: not an SFPU operation here (load, select(ne0(..)), rsqrt_newton, .rounded())", e)
        raise DslError("SFPU value code: numbers, names, + - *, load(block), select(ne0(x), a, b), "
                       "rsqrt_newton(x), x.rounded()", e)

    def kernel(self, fn):
        deco = [d for d in fn.decorator_list if isinstance(d, ast.Call) and getattr(d.func, "id", None) == "kernel"]
        if not deco:
            raise DslError("the kernel function needs @kernel(args=...)", fn)
        opts = {kw.arg: kw.value for kw in deco[0].keywords}
        if "args" not in opts:
            raise DslError('@kernel needs args=<Args class> or args="<schema>" (<args-dir>/<schema>.args)', deco[0])
        if isinstance(opts["args"], ast.Name):
            # an in-file schema: named after the kernel file
            self.use_args_class(opts["args"].id, opts["args"])
            self.args_file = os.path.splitext(os.path.basename(self.path))[0]
        else:
            self.args_file = opts["args"].value
            path = os.path.join(self.args_dir, self.args_file + ".args")
            if not os.path.exists(path):
                raise DslError(f"no launch-argument schema {path}", opts["args"])
            self.args_struct, self.schema = parse_args_schema(path)
        if "varying" in opts:
            self.varying = {e.value for e in opts["varying"].elts}
            for v in sorted(self.varying):
                if v not in self.schema:
                    raise DslError(f"varying field {v!r} is not in {self.args_file}.args", opts["varying"])
        if len(fn.args.args) != 1:
            raise DslError("a kernel takes one parameter (the launch context)", fn)
        ordering = opts["ordering"].value if "ordering" in opts else "inferred"
        if ordering not in ("inferred", "explicit"):
            raise DslError('ordering="inferred" (default) or "explicit"', opts["ordering"])
        self.inferred = ordering == "inferred"
        self.shapes = tuple(e.value for e in opts["shapes"].elts) if "shapes" in opts else ("single",)
        for s in self.shapes:
            if s not in ("single", "grouped", "mesh"):
                raise DslError(f"launch shape {s!r}: single, grouped or mesh", opts["shapes"])
        if "variants" in opts:
            v = opts["variants"]
            if not isinstance(v, ast.Dict):
                raise DslError('variants={"name": ("value", ...), ...}', v)
            for kn, vals in zip(v.keys, v.values):
                names = tuple(e.value for e in getattr(vals, "elts", [])) if isinstance(vals, ast.Tuple) else ()
                if not (isinstance(kn, ast.Constant) and isinstance(kn.value, str)) or not names or \
                        any(not isinstance(x, str) for x in names):
                    raise DslError('variants={"name": ("value", ...)}: string names and values', kn or v)
                self.variants[kn.value] = names
        if self.variant is None:
            self.variant = {k: vals[0] for k, vals in self.variants.items()}
        if self.shape is None:
            self.shape = self.shapes[0]
        if self.shape not in self.shapes:
            raise DslError(f"no launch shape {self.shape!r} in shapes={self.shapes}", fn)
        self.kname = fn.args.args[0].arg
        self.scopes.append({})
        self.top_depth = len(self.scopes)
        from . import flow

        body = self.block(flow.lower(self, fn))
        self.scopes.pop()
        name = fn.name if self.shape == self.shapes[0] else f"{fn.name}_{self.shape}"
        for k, vals in self.variants.items():
            if self.variant[k] != vals[0]:
                name += f"_{self.variant[k]}"
        return N("kernel", At(fn), name=name, args_struct=self.args_struct, args_file=self.args_file, body=body,
                 writes_args=self.group is not None, inferred=self.inferred, shape=self.shape, shapes=self.shapes,
                 variant=dict(self.variant), variants=dict(self.variants))

    # ---- helpers ----
    def lookup(self, name):
        for s in reversed(self.scopes):
            if name in s:
                return s[name]
        return None

    def declare(self, name, ty, var, line):
        if name in CPP_KEYWORDS:
            raise DslError(f"{name} is a C++ keyword: not a DSL name", Line(line))
        b = Binding(name, ty, var, line)
        self.scopes[-1][name] = b
        return b

    def is_param(self, name):
        return any(name in p for p in self.params)

    def const_eval(self, node):
        if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
            return node.value
        if isinstance(node, ast.Name) and node.id in self.consts:
            return self.consts[node.id]
        if isinstance(node, ast.BinOp) and type(node.op) in BINOPS:
            a, b = self.const_eval(node.left), self.const_eval(node.right)
            if a is not None and b is not None:
                return PYOPS[BINOPS[type(node.op)]](a, b)
        return None

    def fconst_eval(self, node):
        """A compile-time float expression (a float literal, earlier float / integer constants, + - * /,
        unary -), computed exactly and rounded once to f32: `1.0 / 2880` is the f32 a single division
        gives. None when the expression has no float literal or is not constant."""
        from fractions import Fraction

        has_float = any(isinstance(n, ast.Constant) and isinstance(n.value, float) or
                        (isinstance(n, ast.Name) and n.id in self.fconsts) for n in ast.walk(node))
        if not has_float:
            return None

        def ev(n):
            if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool):
                return Fraction(repr(n.value)) if isinstance(n.value, float) else Fraction(n.value)
            if isinstance(n, ast.Name) and n.id in self.fconsts:
                return Fraction(self.fconsts[n.id])
            if isinstance(n, ast.Name) and n.id in self.consts:
                return Fraction(self.consts[n.id])
            if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
                v = ev(n.operand)
                return None if v is None else -v
            if isinstance(n, ast.BinOp) and type(n.op) in (ast.Add, ast.Sub, ast.Mult, ast.Div):
                a, b = ev(n.left), ev(n.right)
                if a is None or b is None or (isinstance(n.op, ast.Div) and b == 0):
                    return None
                return {ast.Add: a + b, ast.Sub: a - b, ast.Mult: a * b}.get(type(n.op)) if not isinstance(n.op, ast.Div) else a / b
            return None

        q = ev(node)
        return None if q is None else fraction_to_f32(q)

    def linear(self, node):
        """`c * x` / `x * c` / `x` / `c` as (coefficient, symbol source)."""
        c = self.const_eval(node)
        if c is not None:
            return (c, "")
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
            for a, b in ((node.left, node.right), (node.right, node.left)):
                k = self.const_eval(a)
                if k is not None:
                    return (k, ast.unparse(b))
        return (1, ast.unparse(node))

    def is_k(self, node):
        return isinstance(node, ast.Name) and node.id == self.kname

    # ---- statements ----
    def block(self, body):
        out = []
        for st in body:
            r = self.stmt(st)
            if isinstance(r, list):
                out.extend(r)
            elif r is not None:
                out.append(r)
        return out

    def scoped(self, body):
        self.scopes.append({})
        r = self.block(body)
        self.scopes.pop()
        return r

    def stmt(self, st):
        m = getattr(self, "st_" + type(st).__name__, None)
        if m is None:
            raise DslError(f"unsupported statement: {type(st).__name__}", st)
        return m(st)

    def st_Expr(self, st):
        if isinstance(st.value, ast.Constant) and isinstance(st.value.value, str):
            return None
        return N("eval", At(st), x=self.expr(st.value))

    def st_Pass(self, st):
        return None

    def cond(self, node):
        """A condition: a bool (a u32 is not one: Python's truthiness is not the DSL's)."""
        x = self.expr(node)
        if x.ty in ("u32", "f32"):
            raise DslError(f"a {x.ty} is not a condition: compare it ({ast.unparse(node)} != 0)", node)
        return x

    def st_Assert(self, st):
        return N("check", At(st), x=self.cond(st.test))

    def st_Return(self, st):
        if self.params:
            raise DslError("`return` only as a helper's last statement", st)
        return N("return", At(st), x=self.expr(st.value) if st.value else None)

    def st_Break(self, st):
        return N("break", At(st))

    def st_Continue(self, st):
        if self.params and "__static__" in self.params[-1]:
            raise DslError("`continue` inside a static loop (it is unrolled): use `if` around the body", st)
        return N("continue", At(st))

    def st_Nonlocal(self, st):
        for n in st.names:
            if self.lookup(n) is None:
                raise DslError(f"nonlocal {n}: no such variable before this helper", st)
        return None

    def st_AugAssign(self, st):
        op = BINOPS.get(type(st.op))
        if op is None:
            raise DslError("unsupported operator (integers: + - * // % << >> & | ^)", st)
        t, x = self.target(st.target), self.expr(st.value)
        if "f32" in (t.ty, x.ty):
            if t.ty != x.ty:
                raise DslError(f"{ast.unparse(st.target)} is a {t.ty}, this {op}= a {x.ty}: no implicit conversion", st.value)
            if op not in ("+", "-", "*"):
                raise DslError(f"f32 {op}=: f32 has + - * only", st)
        return N("assign", At(st), target=t, x=x, op=op)

    def st_AnnAssign(self, st):
        return self.assign_name(st.target, self.expr(st.value), st, ast.unparse(st.annotation))

    def st_Assign(self, st):
        if len(st.targets) != 1:
            raise DslError("chained assignment", st)
        t = st.targets[0]
        if isinstance(st.value, ast.Attribute) and self.is_k(st.value.value) and st.value.attr == "args":
            b = self.declare(t.id, "Args", False, st.lineno)
            return [N("args", At(st), b=b, struct=self.args_struct)] + self.args_prologue(st, b)
        if isinstance(t, ast.Tuple):
            return self.assign_tuple(t, st)
        sv = self.static_eval(st.value) if isinstance(t, ast.Name) else None
        if sv is not None and isinstance(sv, (bool, str)) and self.lookup(t.id) is None:
            # a compile-time value (launch shape, variant): no code; folds in conditions
            b = self.declare(t.id, "bool" if isinstance(sv, bool) else "str", False, st.lineno)
            b.static_value = sv
            return None
        x = self.expr(st.value)
        if x.kind == "table_new":
            return self.table_let(t, x, st)
        if isinstance(t, ast.Name) and x.kind in ("flagset", "tview"):
            # compile-time aliases: a flag set, a tensor view (no code)
            if self.lookup(t.id) is not None:
                raise DslError(f"{t.id} is already defined", t)
            b = self.declare(t.id, x.ty, x.var, st.lineno)
            b.alias = x
            return None
        if isinstance(t, ast.Name):
            pre = getattr(x, "pre", None) or []
            r = self.assign_name(t, x, st)
            if r.kind == "let" and x.kind in ("tring_new", "rring_new"):
                r.bs[0].ring_fmt = x.fmt
                if x.kind == "rring_new":
                    r.bs[0].ring_n, r.bs[0].ring_tiles = x.n, x.tiles
            if r.kind == "let" and x.kind == "call" and x.fn == "take":
                r.bs[0].tiles = getattr(x, "tiles", None)
                if getattr(x, "static_size", None) is not None:
                    r.bs[0].size = x.static_size
                when = getattr(x, "when", None)
                if when is not None and self.static_eval([k for k in st.value.keywords if k.arg == "when"][0].value) is None:
                    wnode = [k for k in st.value.keywords if k.arg == "when"][0].value
                    r.bs[0].when = ast.unparse(wnode)
                    if isinstance(wnode, ast.BoolOp) and isinstance(wnode.op, ast.Or):
                        r.bs[0].when_alts = tuple(ast.unparse(v) for v in wnode.values)
                if pre:
                    return pre + [r]
            v = st.value
            if r.kind == "let" and isinstance(v, ast.Call) and isinstance(v.func, ast.Attribute) and v.func.attr == "take":
                r.bs[0].size = self.const_eval(v.args[0]) if v.args else None  # static slot size, when constant
            return r
        tx = self.target(t)
        self.view_store(tx, x, t)
        return N("assign", At(st), target=tx, x=x, op=None)

    def lookup_assign(self, name):
        """The binding an assignment rebinds: inside a helper, only its own locals and its `nonlocal`
        names (Python's rule; everything else assigned there is a new local)."""
        if self.helper_ctx and name not in self.helper_ctx[-1][1]:
            for s in reversed(self.scopes[self.helper_ctx[-1][0]:]):
                if name in s:
                    return s[name]
            return None
        return self.lookup(name)

    def assign_name(self, t, x, st, ann=None):
        name = t.id
        if self.is_param(name):
            raise DslError(f"{name} is a helper parameter (read-only); assign an outer variable with `nonlocal`", t)
        ty = ann or x.ty
        old = self.lookup_assign(name)
        if old is None:
            b = self.declare(name, ty, x.var, st.lineno)
            if x.kind == "group_new":
                self.group_binding = b
            elif x.kind == "local_ram" and len(self.scopes) > 1 and False:
                pass
            return N("let", At(st), bs=[b], pat="one", x=x)
        if old.ty and ty and old.ty != ty:
            hint = ""
            if old.ty == "Txn" and ty == "Pending":
                hint = ": missing `.wait()`? (the transfer would still be in flight)"
            raise DslError(f"{name} is a {old.ty} (line {old.line}), this assigns a {ty}{hint}", st.value)
        if getattr(old, "static_value", None) is not None:
            raise DslError(f"{name} = {old.static_value!r} (line {old.line}) made {name} a compile-time constant; a run-time "
                           f"flag is declared `{name}: bool = {old.static_value!r}`", t)
        old.var = old.var or x.var
        return N("assign", At(st), target=N("var", At(t), ty=old.ty, b=old), x=x, op=None)

    def assign_tuple(self, t, st):
        names = [e.id for e in t.elts]
        x = self.expr(st.value)
        if isinstance(x.ty, str) and x.ty.startswith("["):
            elem = x.ty[1:].split(";")[0]
            n = int(x.ty.split(";")[1][:-1])
            if n != len(names):
                raise DslError(f"{len(names)} names for {n} values", t)
            if any(self.lookup(nm) for nm in names):
                raise DslError("array destructuring declares new names", t)
            bs = [self.declare(nm, elem, x.var, st.lineno) for nm in names]
            return N("let", At(st), bs=bs, pat="array", x=x)
        tys = x.ty if isinstance(x.ty, tuple) else (None,) * len(names)
        if len(tys) != len(names):
            raise DslError(f"{len(names)} names for {len(tys)} values", t)
        bs = []
        for nm, ty in zip(names, tys):
            old = self.lookup_assign(nm)
            if old is not None:
                if old.ty and ty and old.ty != ty:
                    raise DslError(f"{nm} is a {old.ty} (line {old.line}), this assigns a {ty}", t)
                bs.append(("old", old))
            else:
                bs.append(("new", (nm, ty)))
        out = []
        for kind, v in bs:
            out.append(v if kind == "old" else self.declare(v[0], v[1], x.var, st.lineno))
        fresh = [kind == "new" for kind, _ in bs]
        if getattr(x, "root_only", None):
            # a one-sided round's mailbox holds the records only on the receiving member
            out[0].when = x.root_only
        return N("let", At(st), bs=out, pat="tuple", x=x, fresh=fresh)

    def target(self, t):
        if isinstance(t, ast.Subscript):
            base = self.expr(t.value)
            if view_elem(base.ty) is not None:
                return self.view_subscript(base, t, store=True)
            ty = {"View": "u32"}.get(base.ty, "u32" if str(base.ty).startswith("[u32") else
                                      "f32" if str(base.ty).startswith("[f32") else None)
            return N("index", At(t), ty=ty, base=base, idx=self.expr(t.slice))
        return self.expr(t)

    def static_eval(self, e):
        """The compile-time value of a condition (bool / str / int), or None when it depends on run-time
        values: launch shape and variants, constants, static aliases, ==, !=, in, and, or, not."""
        if not self.inferred:
            return None
        if isinstance(e, ast.Constant) and isinstance(e.value, (bool, str, int)):
            return e.value
        if isinstance(e, ast.Attribute) and self.is_k(e.value):
            if e.attr in ("grouped", "mesh"):
                return self.shape_is(e.attr)
            if e.attr in self.variants:
                return self.variant[e.attr]
            return None
        if isinstance(e, ast.Name):
            b = self.lookup(e.id)
            if b is not None:
                return getattr(b, "static_value", None)
            return self.consts.get(e.id)
        if isinstance(e, ast.Tuple):
            vals = [self.static_eval(x) for x in e.elts]
            return None if any(v is None for v in vals) else tuple(vals)
        if isinstance(e, ast.UnaryOp) and isinstance(e.op, ast.Not):
            v = self.static_eval(e.operand)
            return None if v is None else not v
        if isinstance(e, ast.BoolOp):
            vals = [self.static_eval(x) for x in e.values]
            if isinstance(e.op, ast.And):
                if any(v is False for v in vals):
                    return False
                return True if all(v is True for v in vals) else None
            if any(v is True for v in vals):
                return True
            return False if all(v is False for v in vals) else None
        if isinstance(e, ast.Compare) and len(e.ops) == 1:
            a, b = self.static_eval(e.left), self.static_eval(e.comparators[0])
            if a is None or b is None:
                return None
            op = type(e.ops[0])
            if op is ast.Eq:
                return a == b
            if op is ast.NotEq:
                return a != b
            if op is ast.In and isinstance(b, tuple):
                return a in b
            if op is ast.NotIn and isinstance(b, tuple):
                return a not in b
        return None

    def shape_is(self, attr):
        """`k.grouped`: the launch has a core group (the grouped and mesh shapes); `k.mesh`: it spans chips."""
        return self.shape in ("grouped", "mesh") if attr == "grouped" else self.shape == "mesh"

    def static_shape_test(self, t):
        """`k.grouped` / `k.mesh` / `not ...`: decided per launch shape at compile time."""
        neg = isinstance(t, ast.UnaryOp) and isinstance(t.op, ast.Not)
        e = t.operand if neg else t
        if isinstance(e, ast.Attribute) and self.is_k(e.value) and e.attr in ("grouped", "mesh"):
            return self.shape_is(e.attr) != neg
        return None

    def st_If(self, st):
        s = self.static_eval(st.test)
        if s is not None and not isinstance(s, bool):
            s = None
        if s is not None:
            # static: the chosen branch is compiled in place (no scope), the other is dropped
            if not s:
                return self.block(st.orelse)
            self.conds.append(ast.unparse(st.test))
            out = self.block(st.body)
            self.conds.pop()
            return out
        c = self.cond(st.test)
        conds = [ast.unparse(st.test)] + ([ast.unparse(v) for v in st.test.values]
                                          if isinstance(st.test, ast.BoolOp) and isinstance(st.test.op, ast.And) else [])
        self.conds += conds
        then = self.scoped(st.body)
        del self.conds[len(self.conds) - len(conds):]
        # an else branch on the then branch's last line (generated by the value layer: flow.py) is
        # emitted after the then branch's text
        then_end = max((getattr(s, "end_lineno", None) or s.lineno for s in st.body), default=st.lineno)
        one_line = bool(st.orelse) and st.orelse[0].lineno <= then_end
        elif_ = bool(st.orelse) and len(st.orelse) == 1 and isinstance(st.orelse[0], ast.If) and not one_line \
            and self.lines[st.orelse[0].lineno - 1].lstrip().startswith("elif")
        if elif_:
            orelse = self.st_If(st.orelse[0])
            if isinstance(orelse, list):
                elif_ = False  # a compile-time `elif` condition: its chosen branch (or none) is the else block
            else:
                orelse = [orelse]
        else:
            orelse = self.scoped(st.orelse)
        return N("if", At(st), cond=c, then=then, orelse=orelse, elif_=elif_,
                 else_line=st.orelse[0].lineno if st.orelse and not one_line else None)

    def st_With(self, st):
        """with slot.as_u32_mut() as v, ...: RISC views of slots, valid inside the block."""
        self.scopes.append({})
        items = []
        for it in st.items:
            if not isinstance(it.optional_vars, ast.Name):
                raise DslError("with <view> as <name>", it.context_expr)
            x = self.view_item(it.context_expr)
            if view_elem(x.ty) is None:
                raise DslError(f"with: expected a RISC view of a slot (slot.as_u32_mut(), slot.as_f32(), ...), got {x.ty}",
                               it.context_expr)
            b = self.declare(it.optional_vars.id, x.ty, x.var, st.lineno)
            b.view_of = x.target if x.kind == "rview" else x.recv
            items.append((b, x))
        body = self.block(st.body)
        self.scopes.pop()
        return N("with", At(st), items=items, body=body)

    def st_While(self, st):
        c = self.cond(st.test)
        return N("while", At(st), cond=c, body=self.scoped(st.body))

    def st_For(self, st):
        it = st.iter
        if not isinstance(it, ast.Call):
            raise DslError("for loops run over range(...), k.units(...) or static(...)", it)
        if ast.unparse(it.func) == "reversed":
            # reversed(range(...)): RISC work over a range from the top down (in-place widening); the
            # ordering inference models loops counting up, so no transfers or Tensix work inside
            if len(it.args) != 1 or not (isinstance(it.args[0], ast.Call) and ast.unparse(it.args[0].func) == "range"):
                raise DslError("reversed(range(...)) only", it)
            inner = ast.For(target=st.target, iter=it.args[0], body=st.body, orelse=st.orelse)
            ast.copy_location(inner, st)
            n = self.st_For(inner)
            for y in _walk_nodes(n.body):
                if y.kind in ("noc", "top", "rrnoc", "ring_send", "ring_acquire", "exchange", "exchange2", "tinit",
                              "hcall"):
                    raise DslError("a reversed loop does RISC work only (no transfers, Tensix work or helpers)", st)
                if y.kind == "rview" and y.target.kind == "rslot":
                    raise DslError("a reversed loop does not open views of ring items (their slots are told apart "
                                   "for loops counting up)", st)
            n.rev = True
            return n
        fname = ast.unparse(it.func)
        if fname == "static":
            return self.static_for(st)
        if self.inferred and fname == f"{self.kname}.units":
            return self.units_loop(st)
        if fname not in ("range", f"{self.kname}.units"):
            raise DslError(f"for loops run over range(...), {self.kname}.units(...) or static(...), not {fname}", it)
        if not isinstance(st.target, ast.Name):
            raise DslError("the loop binds one name", st.target)
        args = [self.expr(a) for a in it.args]
        if fname == "range":
            if len(args) == 1:
                lo, hi = N("lit", At(it), ty="u32", value=0), args[0]
            elif len(args) == 2:
                lo, hi = args
            else:
                raise DslError("range(n) or range(lo, hi) (no step)", it)
            kind = "range"
        else:
            if len(args) != 2:
                raise DslError(f"{self.kname}.units(first, count)", it)
            lo, n = args
            hi = N("bin", At(it), ty="u32", var=lo.var or n.var, op="+", a=lo, b=n)
            kind = "units"
        self.scopes.append({})
        b = self.declare(st.target.id, "u32", lo.var or hi.var, st.lineno)
        body = self.block(st.body)
        self.scopes.pop()
        return N("for", At(st), b=b, lo=lo, hi=hi, body=body, loop=kind, count=args[1] if kind == "units" else None,
                 group=self.group_binding if self.group else None)

    def units_loop(self, st):
        """for u in k.units(): the core's work units. Single shape: first..first + count. Grouped
        shape: exactly one unit (first), so the body runs once and may contain group rounds."""
        if st.iter.args or not isinstance(st.target, ast.Name):
            raise DslError(f"for u in {self.kname}.units(): (the units come from the launch arguments)", st.iter)
        args = next((b for s in self.scopes for b in s.values() if b.ty == "Args"), None)
        if args is None or "first" not in self.schema or "count" not in self.schema:
            raise DslError("units(): the launch arguments need `first` and `count` (and `a = k.args` first)", st.iter)
        av = N("var", At(st.iter), ty="Args", b=args)
        first = N("arg", At(st.iter), ty="u32", base=av, field="first", akind="u32", count=None)
        count = N("arg", At(st.iter), ty="u32", base=av, field="count", akind="u32", count=None)
        self.scopes.append({})
        b = self.declare(st.target.id, "u32", False, st.lineno)
        body = self.block(st.body)
        self.scopes.pop()
        return N("units", At(st), b=b, first=first, count=count, body=body, shape=self.shape)

    def static_for(self, st):
        tgt = [st.target] if isinstance(st.target, ast.Name) else list(st.target.elts)
        names = [t.id for t in tgt]
        items = []
        for item in st.iter.args:
            elts = item.elts if isinstance(item, ast.Tuple) else [item]
            if len(elts) != len(names):
                raise DslError(f"static item has {len(elts)} values for {len(names)} names", item)
            items.append([self.expr(x) for x in elts])
        for i, nm in enumerate(names):
            tys = {it[i].ty for it in items}
            self.param_types[nm] = (tys.pop() if len(tys) == 1 else None, any(it[i].var for it in items))
            self.param_items[nm] = [it[i] for it in items]
        self.params.append(set(names) | {"__static__"})
        body = self.scoped(st.body)
        self.params.pop()
        return N("static", At(st), names=names, items=items, body=body)

    def st_FunctionDef(self, fn):
        """A helper, inlined at every call (it sees the variables defined before it and assigns them
        with `nonlocal`); its parameters are read-only.

        `@outline`: checked as inlined at every call (the ordering inference and every check see the
        inlined body), but each call is emitted as its own non-inlined function (`dsl::outline`),
        so a big kernel's register allocation sees small functions."""
        outline = False
        for dec in fn.decorator_list:
            if isinstance(dec, ast.Name) and dec.id == "outline" and not outline:
                outline = True
            else:
                raise DslError("helpers take no decorators but @outline", dec)
        if outline:
            if fn.body and isinstance(fn.body[-1], ast.Return):
                raise DslError("an @outline helper returns no value (value helpers are expressions, inlined)",
                               fn.body[-1])
            loops = (ast.For, ast.While, ast.AsyncFor)

            def jumps(nodes, in_loop):
                for x in nodes:
                    if isinstance(x, (ast.Break, ast.Continue)) and not in_loop:
                        raise DslError("@outline helper: break / continue only of loops inside it", x)
                    if isinstance(x, ast.Return):
                        raise DslError("@outline helper: no return (its call is a function of its own)", x)
                    if isinstance(x, (ast.FunctionDef, ast.Lambda)):
                        continue
                    inner = in_loop or isinstance(x, loops)
                    jumps(list(ast.iter_child_nodes(x)), inner)

            jumps(fn.body, False)
        params = [a.arg for a in fn.args.args]
        # annotated parameters are typed in the body (`def read(src: NocAddr, fmt: Fmt)`): methods and
        # operations that need the type (a NOC address read into a slot range, a buffer's pages) check it
        # at the DSL line; unannotated ones stay untyped (their uses are checked after inlining)
        saved = {}
        for a in fn.args.args:
            if a.annotation is None:
                continue
            ty = a.annotation.id if isinstance(a.annotation, ast.Name) else None
            if ty not in HELPER_PARAM_TYPES:
                raise DslError(f"a helper parameter is annotated with one of {', '.join(HELPER_PARAM_TYPES)}",
                               a.annotation)
            saved[a.arg] = self.param_types.get(a.arg)
            self.param_types[a.arg] = (ty, True)
        self.params.append(set(params))
        nonlocals = {n for st in ast.walk(fn) if isinstance(st, ast.Nonlocal) for n in st.names}
        self.helper_ctx.append((len(self.scopes), nonlocals))
        body = fn.body
        ret = None
        if body and isinstance(body[-1], ast.Return):
            body, ret = body[:-1], body[-1]
        self.scopes.append({})
        b = self.block(body)
        r = self.expr(ret.value) if ret is not None and ret.value is not None else None
        self.scopes.pop()
        self.params.pop()
        self.helper_ctx.pop()
        for n, old in saved.items():
            if old is None:
                self.param_types.pop(n, None)
            else:
                self.param_types[n] = old
        h = N("helper", At(fn), name=fn.name, params=params, body=b, ret=r, ret_line=ret.lineno if ret else None,
              outline=outline, ptypes={a.arg: a.annotation.id for a in fn.args.args if isinstance(a.annotation, ast.Name)})
        self.helpers[fn.name] = h
        return h

    def value_helper(self, h, args, node):
        """A helper returning a value (inferred ordering): pure, so it is inlined as the expression of its
        return, its `name = expr` locals substituted (`def tile(j): return base + j * stride`)."""
        from .infer import subst, walk

        env = dict(zip(h.params, args))
        for st in h.body:
            if st.kind != "let" or st.pat != "one" or len(st.bs) != 1:
                raise DslError(f"helper {h.name} returns a value, so it is an expression: only `name = expr` "
                               "before its return", st.at)
            env[st.bs[0]] = subst(st.x, env)
        x = subst(h.ret, env)
        for y in walk(x):
            if y.kind in ("noc", "top", "ring_send", "ring_acquire", "exchange", "tinit", "stream_decl", "hprog",
                          "hprog_l1") or \
                    (y.kind == "call" and any(m in ("mut", "noc", "noc_mut", "txn") for m, _ in y.args)):
                raise DslError(f"helper {h.name} returns a value, so it is an expression: no NOC, Tensix or "
                               "mutating calls in it", node)
        return x

    # ---- expressions ----
    def expr(self, node):
        m = getattr(self, "ex_" + type(node).__name__, None)
        if m is None:
            raise DslError(f"unsupported expression: {type(node).__name__}", node)
        return m(node)

    def ex_Constant(self, node):
        v = node.value
        if isinstance(v, bool):
            return N("lit", At(node), ty="bool", value=v)
        if v is None:
            return N("lit", At(node), value=None)
        if isinstance(v, str) and self.inferred:
            return N("lit", At(node), ty="str", value=v)
        if isinstance(v, int):
            if not 0 <= v < 2**32:
                raise DslError("integer literal out of u32 range", node)
            return N("lit", At(node), ty="u32", value=v)
        if isinstance(v, float):
            return N("lit", At(node), ty="f32", value=f32_round(v))
        raise DslError("only integer, float (f32) and boolean literals", node)

    def ex_Name(self, node):
        n = node.id
        if self.is_param(n):
            ty, var = self.param_types.get(n, (None, False))
            return N("param", At(node), ty=ty, var=var, name=n)
        b = self.lookup(n)
        if b is not None:
            if getattr(b, "alias", None) is not None:
                return b.alias
            if getattr(b, "static_value", None) is not None:
                v = b.static_value
                return N("lit", At(node), ty="bool" if isinstance(v, bool) else "str", value=v)
            when = getattr(b, "when", None)
            if when is not None and when not in self.conds and not any(
                    alt in self.conds for alt in getattr(b, "when_alts", ())):
                raise DslError(f"{n} exists only when {when} (k.l1 ..., when={when}): use it under `if {when}:`", node)
            return N("var", At(node), ty=b.ty, var=b.var, b=b)
        if n in self.consts:
            return N("const", At(node), ty="u32", name=n, value=self.consts[n])
        if n in self.fconsts:
            return N("const", At(node), ty="f32", name=n, value=self.fconsts[n])
        if n in hal.LREGS:
            return N("lreg", At(node), ty="LReg", name=n)
        if n in hal.GLOBALS:
            return N("lreg", At(node), ty=hal.GLOBALS[n], name=n)
        if n in self.sfpu_streams:
            return N("stream", At(node), ty="Stream", name=self.sfpu_streams[n])
        if self.inferred:
            role = self.dst_role(node)
            if role is not None:
                return role
        if n == self.kname:
            raise DslError(f"use {self.kname}.<resource>", node)
        known = [k for s in self.scopes for k in s] + list(self.consts)
        close = difflib.get_close_matches(n, known, 1)
        raise DslError(f"name {n!r} is not defined here" + (f" (did you mean {close[0]!r}?)" if close else ""), node)

    def ex_Attribute(self, node):
        base = node.value
        if self.is_k(base) and node.attr in ("grouped", "mesh") and self.inferred:
            return N("lit", At(node), ty="bool", value=self.shape_is(node.attr))  # the launch shape (static)
        if self.is_k(base) and node.attr in self.variants:
            return N("lit", At(node), ty="str", value=self.variant[node.attr])  # a variant (static)
        if self.is_k(base):
            res = {"noc": "Noc", "l1": "L1Claim", "tensix": "Tensix", "txn": "Txns"}
            if node.attr not in res:
                raise DslError(f"{self.kname}.{node.attr}: the launch context has args, noc, l1, tensix, txn", node)
            return N("res", At(node), ty=res[node.attr], name=node.attr)
        if isinstance(base, ast.Name) and base.id in hal.ENUMS:
            members = hal.ENUMS[base.id]
            if node.attr not in members:
                raise DslError(f"{base.id}.{node.attr} does not exist ({base.id}: {', '.join(members)})", node)
            return N("enum", At(node), ty=base.id, enum=base.id, member=node.attr)
        if isinstance(base, ast.Name) and base.id == "streams":
            return N("stream", At(node), ty="Streams", name=node.attr)
        b = self.expr(base)
        if b.kind == "tview" and node.attr == "T":
            return self.view_T(b, node)
        if b.kind == "flagset":
            return self.flag_attr(b, node)
        if b.ty == "Args" and node.attr in self.argtypes:
            t = self.typed_arg(b, node)
            if t is not None:
                return t
        if b.ty == "Args":
            f = self.schema.get(node.attr)
            if f is None:
                close = difflib.get_close_matches(node.attr, list(self.schema), 1)
                raise DslError(f"{self.args_file}.args has no field {node.attr!r}" +
                               (f" (did you mean {close[0]!r}?)" if close else ""), node)
            kind, count = f
            ty = {"u32": "u32" if count is None else f"[u32;{count}]", "buffer": "Buffer", "words": "Words"}.get(kind)
            return N("arg", At(node), ty=ty, var=node.attr in self.varying, base=b, field=node.attr, akind=kind,
                     count=count)
        fty = hal.FIELDS.get((b.ty, node.attr))
        if b.ty in ("Txns",) and node.attr in ("t0",):
            fty = "Txn"
        return N("field", At(node), ty="u32" if fty == "usize" else fty, var=b.var, base=b, name=node.attr,
                 usize=fty == "usize")

    def ex_Subscript(self, node):
        b = self.expr(node.value)
        if b.ty == "Table":
            return self.table_index(b, node)
        if view_elem(b.ty) is not None:
            return self.view_subscript(b, node)
        v = self.view_index(b, node) if self.inferred else None
        if v is not None:
            return v
        ty = {"Streams": "Stream", "View": "u32"}.get(b.ty, "u32" if str(b.ty).startswith("[u32") else
                                                       "f32" if str(b.ty).startswith("[f32") else None)
        return N("index", At(node), ty=ty, var=b.var, base=b, idx=self.expr(node.slice))

    def ex_BinOp(self, node):
        if isinstance(node.op, ast.Mult) and isinstance(node.left, ast.List):
            # [x] * n: an array of n copies (n a compile-time constant)
            n = self.const_eval(node.right)
            if len(node.left.elts) != 1 or n is None or not 1 <= n <= 1024:
                raise DslError("an array is [x, y, ...] or [x] * n (n a compile-time constant 1..1024)", node)
            x = self.expr(node.left.elts[0])
            return N("array", At(node), ty=f"[{x.ty};{n}]", var=x.var, elts=[x] * n)
        a, b = self.expr(node.left), self.expr(node.right)
        if isinstance(a.ty, str) and a.ty.startswith("[") or isinstance(b.ty, str) and b.ty.startswith("["):
            raise DslError("arithmetic on an array (an array is [x, y, ...] or [x] * n)", node)
        if "f32" in (a.ty, b.ty):
            return self.f32_bin(node, a, b)
        if isinstance(node.op, ast.Div):
            raise DslError("`/` on integers: use `//` (device integers are u32)", node)
        op = BINOPS.get(type(node.op))
        if op is None:
            raise DslError("unsupported operator", node)
        return N("bin", At(node), ty="u32", var=a.var or b.var, op=op, a=a, b=b)

    def f32_bin(self, node, a, b):
        """f32 arithmetic on BRISC's FPU: + - * (one instruction each, the hardware's rounding)."""
        if a.ty != b.ty:
            u = a if a.ty != "f32" else b
            raise DslError(f"an f32 combined with a {u.ty}: no implicit conversion "
                           "(float(u) converts an integer, from_bits(u) reinterprets FP32 bits)", node)
        if isinstance(node.op, ast.Div):
            raise DslError("f32 `/`: BRISC's FPU has no divider (multiply by recip_approx(x))", node)
        if type(node.op) not in (ast.Add, ast.Sub, ast.Mult):
            raise DslError("f32 operators: + - * (bits(x) for the FP32 bits)", node)
        return N("bin", At(node), ty="f32", var=a.var or b.var, op=BINOPS[type(node.op)], a=a, b=b)

    def ex_UnaryOp(self, node):
        a = self.expr(node.operand)
        if isinstance(node.op, (ast.Not, ast.Invert)):
            if a.ty == "f32":
                raise DslError("`~` / `not` on an f32 (bits(x) for its FP32 bits)", node)
            if isinstance(node.op, ast.Not) and a.ty == "u32":
                raise DslError(f"`not` on a u32 (a u32 is not a condition: {ast.unparse(node.operand)} == 0)", node)
            return N("not", At(node), ty="bool" if isinstance(node.op, ast.Not) else a.ty, var=a.var, a=a)
        if isinstance(node.op, ast.USub) and a.ty == "f32":
            if a.kind == "lit":
                return N("lit", At(node), ty="f32", value=-a.value)
            return N("neg", At(node), ty="f32", var=a.var, a=a)
        raise DslError("unsupported unary operator (u32 has no negation)", node)

    def ex_BoolOp(self, node):
        s = self.static_eval(node)
        if isinstance(s, bool):
            return N("lit", At(node), ty="bool", value=s)
        is_and = isinstance(node.op, ast.And)
        # static operands that do not decide the result drop out (True in `and`, False in `or`)
        dyn = [v for v in node.values if self.static_eval(v) is not (True if is_and else False)]
        if len(dyn) == 1:
            return self.expr(dyn[0])
        vals = [self.cond(v) for v in dyn]
        return N("boolop", At(node), ty="bool", var=any(v.var for v in vals), op="&&" if isinstance(node.op, ast.And) else "||",
                 vals=vals)

    def ex_Compare(self, node):
        if len(node.ops) != 1:
            raise DslError("chained comparison", node)
        c = self.choice_compare(node)
        if c is not None:
            return c
        s = self.static_eval(node)
        if isinstance(s, bool):
            return N("lit", At(node), ty="bool", value=s)
        a, b = self.expr(node.left), self.expr(node.comparators[0])
        if "f32" in (a.ty, b.ty) and a.ty != b.ty:
            raise DslError(f"comparing an f32 with a {b.ty if a.ty == 'f32' else a.ty}: no implicit conversion", node)
        return N("cmp", At(node), ty="bool", var=a.var or b.var, op=CMPOPS[type(node.ops[0])], a=a, b=b)

    def ex_IfExp(self, node):
        s = self.static_eval(node.test)
        if isinstance(s, bool):
            return self.expr(node.body if s else node.orelse)  # only the chosen side is compiled
        c = self.cond(node.test)
        self.conds.append(ast.unparse(node.test))
        a = self.expr(node.body)
        self.conds.pop()
        b = self.expr(node.orelse)
        if "f32" in (a.ty, b.ty) and a.ty != b.ty:
            raise DslError(f"a conditional expression of a {a.ty} and a {b.ty}", node)
        return N("ifx", At(node), ty=a.ty or b.ty, var=c.var or a.var or b.var, c=c, a=a, b=b)

    def ex_Tuple(self, node):
        es = [self.expr(e) for e in node.elts]
        return N("tuple", At(node), ty=tuple(e.ty for e in es), var=any(e.var for e in es), elts=es)

    def ex_List(self, node):
        es = [self.expr(e) for e in node.elts]
        return N("array", At(node), ty=f"[{es[0].ty if es else None};{len(es)}]", var=any(e.var for e in es), elts=es)

    def ex_Lambda(self, node):
        params = [a.arg for a in node.args.args]
        self.scopes.append({})
        bs = [self.declare(p, "u32", False, node.lineno) for p in params]
        body = self.expr(node.body)
        self.scopes.pop()
        return N("lambda", At(node), var=body.var, params=bs, body=body)

    # ---- calls ----
    def ex_Call(self, node):
        f = node.func
        if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) and f.value.id == "streams":
            return self.catalog_stream(node)
        if isinstance(f, ast.Attribute):
            if self.is_k(f.value):
                return self.k_call(f.attr, node)
            if isinstance(f.value, ast.Name) and f.value.id == "Params" and f.attr == "bytes":
                return self.fn_call("Params.bytes", node)
            return self.method(self.expr(f.value), f.attr, node)
        if not isinstance(f, ast.Name):
            raise DslError("unsupported call", node)
        name = f.id
        if self.inferred and name in TOPS:
            t = self.top_v3(name, node)
            return t if t is not None else self.top(name, node)
        if name in self.helpers:
            h = self.helpers[name]
            if len(node.args) != len(h.params) or node.keywords:
                raise DslError(f"{name} takes {len(h.params)} positional arguments", node)
            args = [self.expr(a) for a in node.args]
            if self.inferred and h.ret is not None:
                return self.value_helper(h, args, node)
            return N("hcall", At(node), ty=h.ret.ty if h.ret is not None else None, var=any(a.var for a in args),
                     name=name, args=args)
        if name in ("min", "max", "cdiv", "int", "len", "clip", "stamp", "clz", "mulhi") + F32_BUILTINS:
            args = [self.expr(a) for a in node.args]
            arity = {"int": 1, "len": 1, "stamp": 1, "clz": 1, "clip": 3, "fma": 3, "bits": 1, "from_bits": 1, "float": 1}
            if len(args) != arity.get(name, 2):
                raise DslError(f"{name}: wrong number of arguments", node)
            return N("builtin", At(node), ty=self.builtin_ty(name, args, node), var=any(a.var for a in args), name=name,
                     args=args)
        if name in hal.STRUCTS:
            fields = hal.STRUCTS[name]
            got = [kw.arg for kw in node.keywords]
            if node.args or set(got) != set(fields):
                raise DslError(f"{name}(...) takes keyword fields {', '.join(fields)}", node)
            fs = []
            for kw in node.keywords:
                x = self.expr(kw.value)
                self.check_ty(fields[kw.arg], x, kw.value, f"{name}.{kw.arg}")
                fs.append((kw.arg, x))
            return N("struct", At(node), ty=name, name=name, fields=fs)
        if name == "WriteRing":
            a, b = [self.expr(x) for x in node.args]
            return N("ring", At(node), ty="Ring", txns=a, slots=b)
        if name in hal.FUNCTIONS:
            return self.fn_call(name, node)
        raise DslError(f"unknown function {name!r}", node)

    def builtin_ty(self, name, args, node):
        """Result type of a builtin; f32 operands only where the builtin is defined on them."""
        tys = [a.ty for a in args]
        want = {"fma": "f32", "bits": "f32", "from_bits": "u32", "float": "u32"}.get(name)
        if want is not None:
            for t in tys:
                if t is not None and t != want:
                    raise DslError(f"{name}: expected {want}, got {t}", node)
            return {"bits": "u32", "from_bits": "f32", "float": "f32"}.get(name, "f32")
        if name in ("min", "max") and "f32" in tys:
            if tys[0] != tys[1]:
                raise DslError(f"{name} of a {tys[0]} and a {tys[1]}: no implicit conversion", node)
            return "f32"
        if "f32" in tys:
            hint = " (bits(x) for its FP32 bits)" if name == "int" else ""
            raise DslError(f"{name}: not defined on f32{hint}", node)
        return "u32"

    def top(self, name, node):
        if name == "pack" and node.args and not node.keywords:
            x0 = self.expr(node.args[0])
            if x0.kind == "tref":
                # pack(slot[k][, fmt]): into one tile of a slot (pack base set at the tile)
                if len(node.args) > 2:
                    raise DslError("pack(slot[k], fmt)", node)
                args = [("mut", x0.slot)]
                if len(node.args) == 2:
                    fmt = self.expr(node.args[1])
                    self.check_ty("Fmt", fmt, node.args[1], "pack")
                    args.append(("v", fmt))
                n = N("top", At(node), op="pack", args=args, var=x0.var or any(x.var for _, x in args))
                n.off = x0.off
                return n
        modes = list(TOPS[name])
        if name == "rows" and len(node.args) == 2:
            raise DslError("rows(stream) or rows(stream, lreg, value): an LReg needs its value", node)
        if name == "rows" and len(node.args) == 3:
            modes += ["v:u32", "v:u32"]  # rows(prog, lreg, value): LReg lreg = value before the first row group
        if name == "pack" and len(node.args) == 2:
            modes.append("v:Fmt")  # pack(slot, fmt): the pack format for this pack
        args = self.call_args(modes, node, name)
        return N("top", At(node), op=name, args=args, var=any(x.var for _, x in args if x is not None))

    def check_ty(self, want, x, node, what):
        if want in ("View", "ViewMut"):
            if x.ty is None and x.kind == "param":
                return  # a helper parameter: checked where it is given its argument, after inlining
            v = view_elem(x.ty) if x.ty != "View" else None
            if v is None or (want == "ViewMut" and not v[1]):
                kind = "a mutable typed view (with <slot>.as_u32_mut() as v)" if want == "ViewMut" else \
                    "a typed view (with <slot>.as_u32() as v)"
                raise DslError(f"{what}: expected {kind}, got {x.ty}", node)
            return
        if want and x.ty and want != x.ty and not (want == "Slot" and x.ty in ("&mut Slot", "&Slot")):
            hint = ""
            if want == "Fmt" and x.ty == "u32":
                hint = " (a format code from the launch arguments: convert it with fmt(...), which checks it)"
            raise DslError(f"{what}: expected {want}, got {x.ty}{hint}", node)

    def call_args(self, modes, node, what):
        user = list(node.args)
        pending_off = None
        if node.keywords:
            raise DslError(f"{what}: positional arguments only", node.keywords[0].value)
        out = []
        for m in modes:
            mode, _, want = m.partition(":")
            if mode in ("noc_mut", "noc"):
                out.append((mode, None))
                continue
            if self.inferred and want == "Txn":
                out.append(("txn", None))  # a transaction id the compiler allocates
                continue
            if pending_off is not None:
                out.append(("v", pending_off))  # the offset of a tile reference given for (slot, offset)
                pending_off = None
                continue
            if not user:
                raise DslError(f"{what}: too few arguments (expected {len([x for x in modes if not x.startswith('noc')])})", node)
            a = user.pop(0)
            x = self.expr(a)
            if x.kind == "tref" and mode in ("mut", "ref") and want == "Slot":
                nxt = modes[len(out) + 1] if len(out) + 1 < len(modes) else None
                if nxt != "v:u32":
                    raise DslError(f"{what}: a whole slot here, not a tile of one", a)
                pending_off = x.off
                out.append((mode, x.slot))
                continue
            if want in ("View", "ViewMut") and x.ty == "View":
                # the HAL's slice view of a plain slot (as_u32_mut()): passed as (address, bytes)
                x = N("viewtuple", x.at, ty="ViewMut[u32]", var=x.var, x=x)
            self.check_ty(want or None, x, a, what)
            out.append((mode, x))
        if user:
            raise DslError(f"{what}: too many arguments", user[0])
        return out

    def fn_call(self, key, node):
        modes, ret = hal.FUNCTIONS[key]
        args = self.call_args(modes, node, key)
        return N("call", At(node), ty=ret, var=any(x.var for _, x in args if x is not None), fn=key, recv=None,
                 args=args, consumes=False)

    def method(self, recv, name, node):
        if self.inferred and self.is_view_method(recv, name):
            return self.slot_view(recv, name, node)
        if self.inferred and recv.ty == "L1Claim" and name in ("tile", "tiles", "bytes"):
            return self.l1_alloc(name, node)
        if self.inferred and recv.ty == "L1Claim" and name == "table":
            return self.l1_table(node)
        if self.inferred and recv.ty == "L1Claim" and name == "ring":
            return self.l1_ring(node)
        if self.inferred and recv.ty == "Buffer" and name == "tiles":
            return self.buffer_tiles(recv, node)
        if self.inferred and recv.ty in ("Slot", "&Slot", "&mut Slot") and name == "tile":
            return self.slot_tile(recv, node)
        if self.inferred and recv.ty in ("Slot", "&Slot", "&mut Slot") and name == "at":
            return self.slot_at(recv, node)
        if self.inferred and recv.ty == "Noc":
            return self.noc_op(name, node)
        if self.inferred and recv.ty == "Ring":
            if name == "acquire" and not node.args:
                return N("ring_acquire", At(node), ty="&mut Slot", ring=recv)
            if name == "send":
                args = self.call_args(["v:NocAddr", "v:u32"], node, "Ring.send")
                return N("ring_send", At(node), ring=recv, args=args)
            raise DslError("a write ring has acquire() and send(dst, len)", node.func)
        if self.inferred and recv.ty == "Group" and name == "gather":
            return self.gather(recv, node)
        if self.inferred and recv.ty == "Group":
            kw = {k.arg: k.value for k in node.keywords}
            if name != "exchange" or len(node.args) != 1 or set(kw) - {"round", "to", "scatter", "size"} or \
                    ("to" in kw and "scatter" in kw):
                raise DslError("group.exchange(record slot[, round=\"name\"][, to=member | scatter=(lambda j: (member, "
                               "src offset, offset in the record, len), n)][, size=bytes]): publish this member's record, "
                               "wait", node)
            to = scatter = None
            if "to" in kw:
                # one-sided: every member's record to member `to` only; the mailbox is valid only there
                to = self.expr(kw["to"])
                if to.var:
                    raise DslError("to=: the receiving member is the same on every member (not a per-core value)", kw["to"])
            if "scatter" in kw:
                # (f, n): n pieces, n a constant; (f, n, most): a run-time n <= most (checked)
                sc = kw["scatter"]
                ok = isinstance(sc, ast.Tuple) and len(sc.elts) in (2, 3) and isinstance(sc.elts[0], ast.Lambda) \
                    and len(sc.elts[0].args.args) == 1
                most = self.const_eval(sc.elts[-1]) if ok else None
                if not ok or most is None or (len(sc.elts) == 2 and most is None):
                    raise DslError("scatter=(lambda j: (member, src offset, offset in the record, len), n): n pieces, "
                                   "n a compile-time constant (or (lambda, n, most): a run-time n <= most)", sc)
                if len(sc.elts) == 3:
                    nx = self.expr(sc.elts[1])
                    if nx.ty not in ("u32", None):
                        raise DslError("scatter: n is a u32", sc.elts[1])
                    scatter = (self.expr(sc.elts[0]), most, nx)
                else:
                    scatter = (self.expr(sc.elts[0]), most)
            src = self.expr(node.args[0])
            self.check_ty("Slot", src, node.args[0], "exchange")
            names = self.group.get("names") if self.group else None
            rexpr = None
            if "round" in kw:
                rexpr = self.expr(kw["round"])
                if names is None:
                    raise DslError("round=: the group has no named rounds (k.group(..., rounds=(...)))", kw["round"])
                if rexpr.kind == "lit" and rexpr.value not in names:
                    raise DslError(f"round={rexpr.value!r}: not one of the group's rounds {names}", kw["round"])
                if rexpr.kind not in ("lit", "param"):
                    raise DslError("round=: a round name (a string, or a helper parameter given one)", kw["round"])
            elif names is not None:
                raise DslError(f"the group has named rounds {names}: exchange(rec, round=...)", node)
            size = None
            if "size" in kw:
                # the record's bytes when the slot's size is not a constant (the same on every member)
                size = self.expr(kw["size"])
                if size.ty not in ("u32", None) or size.var:
                    raise DslError("size=: the record's bytes, the same on every member (not a per-core value)", kw["size"])
            x = N("exchange2", At(node), ty=("&Slot", "u32"), group=recv, src=src, round_expr=rexpr, names=names, to=to,
                  scatter=scatter, size=size)
            if to is not None:
                x.root_only = f"{self.group['args'].name}.me == {ast.unparse(kw['to'])}" if self.group.get("args") else None
            return x
        return self.method_v1(recv, name, node)

    def noc_op(self, name, node):
        x = self.noc_ext(name, node)
        if x is not None:
            return x
        if name not in NOC_OPS:
            raise DslError(f"noc.{name}: the NOC has read(src, slot, len), write(slot, dst, len), "
                           "read_pieces(slot, n, piece)", node.func)
        prefetch = False
        kws = []
        for kw in node.keywords:
            if kw.arg != "prefetch" or not isinstance(kw.value, ast.Constant):
                raise DslError("noc operations take prefetch=True/False only", kw.value)
            prefetch = bool(kw.value.value)
        node = ast.Call(func=node.func, args=node.args, keywords=kws, lineno=node.lineno, col_offset=node.col_offset,
                        end_lineno=node.end_lineno, end_col_offset=node.end_col_offset)
        if len(node.args) == 2 and name in ("read", "write"):
            return self.noc_v3(name, node, prefetch)
        args = self.call_args(NOC_OPS[name], node, f"noc.{name}")
        return N("noc", At(node), op=name, args=args, prefetch=prefetch,
                 var=any(x.var for _, x in args if x is not None))

    def method_v1(self, recv, name, node):
        if recv.ty == "Region" and name == "slots":
            n = self.const_eval(node.args[0])
            if n is None:
                raise DslError("slots(n, size): n must be a compile-time constant", node.args[0])
            size = self.expr(node.args[1])
            self.check_budget(node, n, node.args[1])
            return N("slots", At(node), ty=f"[Slot;{n}]", var=size.var, region=recv, n=n, size=size)
        if recv.ty == "Txns" and name == "split":
            return N("split", At(node), ty="[Txn;4]", txns=recv)
        if recv.ty == "Group" and name == "exchange":
            return self.exchange(recv, node)
        if recv.kind == "res" and recv.ty == "Tensix":
            self.claim_tensix(f"{self.kname}.tensix.{name}()", node)
        sig = hal.METHODS.get((recv.ty, name))
        if sig is None:
            names = sorted(k[1] for k in hal.METHODS if k[0] == recv.ty)
            if recv.ty is not None and names:
                close = difflib.get_close_matches(name, names, 1)
                raise DslError(f"{recv.ty} has no method {name!r}" + (f" (did you mean {close[0]!r}?)" if close else ""), node.func)
            raise DslError(f"method {name!r} on a value of unknown type ({recv.ty}): the DSL needs its signature (hal.py)", node.func)
        modes, ret = sig
        args = self.call_args(modes, node, f"{recv.ty}.{name}")
        return N("call", At(node), ty=ret, var=recv.var or any(x.var for _, x in args if x is not None), fn=name,
                 recv=recv, args=args, consumes=(recv.ty, name) in hal.CONSUMES)

    def gather(self, recv, node):
        """group.gather(src, dst, part, round="name"[, repeat=(n, stride)][, among=(first, count)]): every
        member m writes its slice (the first part(m + 1) - part(m) bytes of `src`; with `repeat`, n such
        slices at multiples of that length) straight into every member's `dst` at part(m) (+ i * stride).
        `part` is a lambda of the member index; the slices are disjoint because it is non-decreasing
        (checked at run time, with part(members) <= stride or the slot's end). With `among`, only members
        first .. first + count gather, which must include this member and share its chip (checked at run
        time). Peers may write `dst` as soon as they reach the round, so the kernel must not use `dst`
        before it (checked)."""
        kw = {k.arg: k.value for k in node.keywords}
        if len(node.args) != 3 or "round" not in kw or set(kw) - {"round", "repeat", "among"}:
            raise DslError('group.gather(src slot, dst slot, lambda m: <byte offset of member m>, round="name"'
                           '[, repeat=(n, stride)][, among=(first, count)])', node)
        src, dst = self.expr(node.args[0]), self.expr(node.args[1])
        self.check_ty("Slot", src, node.args[0], "gather")
        self.check_ty("Slot", dst, node.args[1], "gather")
        lam = node.args[2]
        if not (isinstance(lam, ast.Lambda) and len(lam.args.args) == 1):
            raise DslError("gather: the partition is a lambda of the member index (lambda m: ...): member m's "
                           "slice starts at part(m) and ends at part(m + 1)", lam)
        part = self.expr(lam)
        names = self.group.get("names") if self.group else None
        rexpr = self.expr(kw["round"])
        if names is None:
            raise DslError("round=: the group has no named rounds (k.group(..., rounds=(...)))", kw["round"])
        if rexpr.kind != "lit" or rexpr.value not in names:
            raise DslError(f"round=: one of the group's rounds {names}", kw["round"])
        rep = None
        if "repeat" in kw:
            r = kw["repeat"]
            if not (isinstance(r, ast.Tuple) and len(r.elts) == 2):
                raise DslError("repeat=(n, dst stride): n slices per member", r)
            rep = (self.expr(r.elts[0]), self.expr(r.elts[1]))
        among = None
        if "among" in kw:
            r = kw["among"]
            if not (isinstance(r, ast.Tuple) and len(r.elts) == 2):
                raise DslError("among=(first, count): the members that gather, on this member's chip", r)
            among = (self.expr(r.elts[0]), self.expr(r.elts[1]))
        return N("gather2", At(node), ty=None, group=recv, src=src, dst=dst, part=part, round_expr=rexpr, names=names,
                 repeat=rep, among=among, var=src.var or dst.var)

    def claim_tensix(self, what, node):
        """The Tensix is configured once per kernel: an init consumes it (k.sfpu_init / k.fpu_init, or a
        library engine such as k.tensix.init_gptoss()); a second one would drive a thread whose
        configuration and queued work the first still owns."""
        if self.tensix_init is not None:
            raise DslError(f"{what}: the Tensix is configured once per kernel (already by {self.tensix_init[0]} "
                           f"at line {self.tensix_init[1]})", node)
        self.tensix_init = (what, node.lineno)

    def check_budget(self, node, n, size_node):
        region = node.func.value
        if isinstance(region, ast.Call) and isinstance(region.func, ast.Attribute) and region.func.attr == "scratch":
            total, size = self.linear(region.args[1]), self.linear(size_node)
            if total[1] == size[1] and n * size[0] > total[0]:
                sym = f" * {size[1]}" if size[1] else ""
                raise DslError(f"L1: {n} slots of {size[0]}{sym} bytes need {n * size[0]}{sym}, the scratch region "
                               f"has {total[0]}{sym}", node)

    def k_call(self, name, node):
        if self.inferred:
            if name == "unary_init":
                # the unary pipeline: one input unit straight into Dst (16-bit cells for bf16 / bfp8_b in and
                # out, else 32-bit), a host-built SFPU program, pack
                self.claim_tensix(f"{self.kname}.{name}", node)
                args = self.call_args(["v:Fmt"] * 2, node, f"{self.kname}.{name}")
                t = N("tinit", At(node), unit="unary", args=args)
                first = 4
                t.rr_ids = (first, getattr(self, "rr_next_id", first) - first)  # rings declared so far
                return t
            if name == "fpu32_init":
                # FPU eltwise ops into a 32-bit Dst (x in SrcA, y in SrcB, the packer's output format), with SFPU
                # passes over the result: the value layer's (flow.py), not a kernel's
                value_layer_only(node, f"{self.kname}.fpu32_init", "the pipeline of eltwise(elw_tile(code), x, y)")
                self.claim_tensix(f"{self.kname}.{name}", node)
                args = self.call_args(["v:Fmt"] * 3, node, f"{self.kname}.{name}")
                return N("tinit", At(node), unit="fpu32", args=args)
            if name == "tf32_init":
                # fp32 matrix products: TF32 operands, all four fidelity phases into an FP32 Dst, fp32 tiles packed
                self.claim_tensix(f"{self.kname}.{name}", node)
                self.call_args([], node, f"{self.kname}.{name}")
                return N("tinit", At(node), unit="tf32", args=[])
            if name == "program":
                return self.host_program(node)
            if name == "program_l1":
                return self.host_program_l1(node)
            if name in ("sfpu_init", "fpu_init"):
                self.claim_tensix(f"{self.kname}.{name}", node)
                n = 1 if name == "sfpu_init" else 3
                args = self.call_args(["v:Fmt"] * n, node, f"{self.kname}.{name}")
                return N("tinit", At(node), unit="sfpu" if n == 1 else "fpu16", args=args)
            if name == "stream":
                if len(node.args) != 1:
                    raise DslError("stream(<stream from streams.*>)", node)
                x = self.expr(node.args[0])
                if x.ty not in ("Stream", "Streams"):
                    raise DslError(f"stream: expected a stream from streams.*, got {x.ty}", node.args[0])
                return N("stream_decl", At(node), ty="S", x=x, var=x.var)
            if name == "write_ring":
                xs = [self.expr(a) for a in node.args]
                if len(xs) != 2 or any(x.kind != "var" for x in xs):
                    raise DslError("write_ring(slot, slot): two output slots", node)
                return N("ring_new", At(node), ty="Ring", slots=xs)
            if name == "group":
                return self.group_new2(node)
        if name == "local_ram":
            n = self.const_eval(node.args[0])
            if n is None:
                raise DslError("local_ram(n): n is a compile-time constant", node)
            return N("local_ram", At(node), ty="Local", n=n)
        if name == "group_mailbox":
            return self.group_mailbox(node)
        raise DslError(f"{self.kname}.{name}: unknown", node)

    def group_new2(self, node):
        if not self.shape_is("grouped"):
            raise DslError("a core group exists only in the grouped and mesh launch shapes (inside `if k.grouped:`)", node)
        kw = {k.arg: k.value for k in node.keywords}
        names = None
        if "rounds" in kw:
            r = kw.pop("rounds")
            names = tuple(e.value for e in r.elts) if isinstance(r, ast.Tuple) else None
            if not names or any(not isinstance(n, str) for n in names) or len(set(names)) != len(names):
                raise DslError('rounds=("name", ...): distinct round names', r)
        if len(node.args) != 2 or set(kw) != {"round_bytes", "max_members"}:
            raise DslError("group(recv slot, ret slot, round_bytes=<const>, max_members=<const>[, rounds=(names)])", node)
        rb, mm = self.const_eval(kw["round_bytes"]), self.const_eval(kw["max_members"])
        if mm is None:
            raise DslError("group: max_members is a compile-time constant", node)
        # round_bytes: a constant, or a run-time size the same on every member (records then give their
        # size: exchange(rec, size=n); the mailbox checks every record against the round at run time)
        rbx = self.expr(kw["round_bytes"])
        if rb is None and (rbx.ty not in ("u32", None) or rbx.var):
            raise DslError("group: round_bytes is a u32 the same on every member (not a per-core value)", kw["round_bytes"])
        for f, kind in (("peers", "words"), ("me", "u32"), ("sync", "u32")):
            if self.schema.get(f, (None,))[0] != kind:
                raise DslError(f"a group kernel's launch arguments need `{kind} {f}` ({self.args_file}.args)", node)
        if "me" not in self.varying:
            raise DslError("`me` must be declared varying in @kernel(varying=...)", node)
        if self.group:
            raise DslError("one group per kernel", node)
        args = next((b for s in self.scopes for b in s.values() if b.ty == "Args"), None)
        recv, ret = self.expr(node.args[0]), self.expr(node.args[1])
        if self.shape == "mesh" and names is None:
            raise DslError("a mesh group names its rounds: rounds=(...)", node)
        # a member raises one flag per sender and round
        rounds = len(names) if names is not None else self.schema["sync"][1] // mm
        if rounds * mm > self.schema["sync"][1]:
            raise DslError(f"{rounds} rounds of {mm} members need {rounds * mm} sync words but the launch arguments "
                           f"have sync[{self.schema['sync'][1]}]", node)
        self.group = {"rounds": rounds, "round_bytes": rb, "max_members": mm, "args": args, "names": names}
        return N("group_new", At(node), ty="Group", recv=recv, ret=ret, rounds=rounds,
                 round_bytes=rb if rb is not None else rbx, max_members=mm, args=args)

    def group_mailbox(self, node):
        kw = {k.arg: k.value for k in node.keywords}
        need = ("recv", "ret", "rounds", "round_bytes", "max_members")
        if set(kw) != set(need) or node.args:
            raise DslError(f"group_mailbox takes keywords {', '.join(need)}", node)
        rounds, rb, mm = (self.const_eval(kw[k]) for k in ("rounds", "round_bytes", "max_members"))
        if None in (rounds, rb, mm):
            raise DslError("group_mailbox: rounds, round_bytes, max_members are compile-time constants", node)
        for f, kind in (("peers", "words"), ("me", "u32"), ("sync", "u32")):
            if self.schema.get(f, (None,))[0] != kind:
                raise DslError(f"a group kernel's launch arguments need `{kind} {f}` ({self.args_file}.args)", node)
        if self.schema["sync"][1] != rounds * mm:
            raise DslError(f"{rounds} group rounds of {mm} members but {self.args_file}.args has "
                           f"sync[{self.schema['sync'][1]}] flags (one per round and member)", kw["rounds"])
        if "me" not in self.varying:
            raise DslError("`me` must be declared varying in @kernel(varying=...)", node)
        if self.group:
            raise DslError("one group mailbox per kernel", node)
        args = next((b for s in self.scopes for b in s.values() if b.ty == "Args"), None)
        if args is None:
            raise DslError("the launch arguments (`a = k.args`) come first", node)
        self.group = {"rounds": rounds, "round_bytes": rb, "max_members": mm}
        return N("group_new", At(node), ty="Group", recv=self.expr(kw["recv"]), ret=self.expr(kw["ret"]), rounds=rounds,
                 round_bytes=rb, max_members=mm, args=args)

    def exchange(self, recv, node):
        """t, view, base = group.exchange(t, src, round=r, record=(src offset, me * C, len))."""
        kw = {k.arg: k.value for k in node.keywords}
        if len(node.args) != 2 or set(kw) != {"round", "record"}:
            raise DslError("exchange(txn, src, round=<const>, record=(src offset, me * size, len))", node)
        g = self.group
        r = self.const_eval(kw["round"])
        if r is None:
            raise DslError("the round is a compile-time constant (rounds are checked statically)", kw["round"])
        if not 0 <= r < g["rounds"]:
            raise DslError(f"round {r} out of range: the mailbox has {g['rounds']} rounds", kw["round"])
        rec = kw["record"]
        if not (isinstance(rec, ast.Tuple) and len(rec.elts) == 3):
            raise DslError("record=(src offset, me * size, len)", rec)
        coef, sym = self.linear(rec.elts[1])
        ln = self.const_eval(rec.elts[2])
        is_me = sym.endswith(".me") and self.lookup(sym.split(".")[0]) is not None \
            and self.lookup(sym.split(".")[0]).ty == "Args"
        if not is_me or ln is None or ln > coef or coef * g["max_members"] > g["round_bytes"]:
            raise DslError(f"member records must be disjoint and inside the round: offset `me * C` with len <= C and "
                           f"C * max_members ({g['max_members']}) <= round_bytes ({g['round_bytes']})", rec)
        t, src = self.expr(node.args[0]), self.expr(node.args[1])
        self.check_ty("Txn", t, node.args[0], "exchange")
        self.check_ty("Slot", src, node.args[1], "exchange")
        return N("exchange", At(node), ty=("Txn", "&Slot", "u32"), group=recv, txn=t, src=src, round=r,
                 record=self.expr(rec))

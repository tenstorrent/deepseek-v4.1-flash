# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""SFPU fragments from Python-shaped source, in the style of tt-lab's `tools/sfpu.py` (its
`kernels.sfpu`): the source is parsed, never executed.

    def sfpu_moe_reduce_next_body(scale_bits, acc0, acc1):     # inputs={"acc0": 4, "acc1": 5}
        a = sfpload(0, fmt="bf16")
        b = sfpload(2, fmt="bf16")
        scale = sfploadi(scale_bits)                           # a run-time 32-bit immediate
        out0 = sfpmad(a, scale, acc0)
        out1 = sfpmad(b, scale, acc1)
        return out0, out1                                      # outputs={"out0": 4, "out1": 5}

LRegs have value semantics: a name is rebound, never overwritten; the compiler allocates LRegs 0..7
(`compile`), inserts the copies the entry / exit contract needs and the instruction gaps the hardware
needs. There is no `sfpnop`, no register number in the source. Each operation is the instruction
tt-lab's compiler emits for it (SFPADD for `sfpadd`, SFPMUL for `sfpmul`, SFPMAD for `sfpmad`, no
fusion), in source order apart from register moves, so the results are the same bits.

Scalar parameters (Dst offsets, 32-bit immediates for `sfploadi`, `sfpiadd` immediates, address
modifiers) are ints when known, else run-time `Scalar`s; the fragment's instruction fields carry
them (`Fragment.insns`), and the caller pushes those instructions with the fields evaluated.

Surface:
- `sfpload(offset, fmt="fp32"|"bf16"|"int32", addrmod=0)`, `sfpstore(value, offset, fmt=..., addrmod=0)`;
- `sfploadi(bits)`: a register holding the bits (a caller / fixed constant register when one holds
  them); `ZERO`; `LANE` (LReg 15: 2 * lane);
- `sfpadd(a, b, negate_b=False)`, `sfpmul(a, b)`, `sfpmad(a, b, c, negate_product=False)`,
  `sfpmuli(a, bf16_imm)`, `sfpneg`, `sfpsetsgn(a, sign=0|1)`, `sfprecip`, `sfpmin` / `sfpmax`
  (SFPSWAP against a value, usually a constant register), `sfpround(a, fmt="bf16",
  rounding="nearest")`, `sfpsetexp(a, exponent)`, `sfpiadd(a, imm)` (raw bits + a signed 12-bit
  immediate), `sfpshft2(a, mode="rotate")`;
- `sfptransp(a, b, c, d)` / eight values (an operand may be None: lanes the program ignores);
- `sfpswap(a, b, mode=m)` -> (a', b'): the registers' new contents; with `index=(ia, ib)`:
  -> (a', b', ia', ib'), the argmin / argmax form (ENABLE_DEST_INDEX, switched on around the run of
  these by the compiler);
- condition-code regions: `with sfpiadd(test, imm, cc="gte0"|"lt0"):` and `with sfpsetcc(x,
  cc="lt0"|"gte0"|"eq0"|"ne0"):` (nestable): a name rebound inside keeps its old value on the lanes
  the condition excludes; names first bound inside are local to the region;
- helpers (`helpers={name: FunctionDef}`), inlined: plain arguments, a final `return`;
- scalar arithmetic `+ - * // % << >> & |` on scalar parameters and ints, `add32` / `sub32`.
"""

import ast

from . import ir, isa
from .asm import MODE_BF16, MODE_FP32, MODE_INT32, FIXED_CONSTANTS, Program, Rejected
from .compile import Env, build
from .ir import C, V, VI
from .scalar import Scalar, binop

FMT = {"fp32": MODE_FP32, "bf16": MODE_BF16, "int32": MODE_INT32}
CC = ("lt0", "gte0", "eq0", "ne0")
_OPCODE = {op: name for name, (op, _f) in isa.ENCODINGS.items()}


class FragmentError(Exception):
    """A fragment the compiler rejects, at a source line."""

    def __init__(self, msg, line=None):
        super().__init__(msg)
        self.msg, self.line = msg, line


class Fragment:
    """A compiled fragment: `insns` = [(name, [field value, ...], line)] in ckernel_ops.h field
    order, a field an int or a run-time `Scalar`; `program` the underlying `asm.Program`."""

    def __init__(self, name, program):
        self.name, self.program = name, program
        self.insns = []
        for k, w in enumerate(program.body):
            nm = _OPCODE[w >> 24]
            fields = [(w >> shift) & ((1 << width) - 1) for _f, shift, width in isa.ENCODINGS[nm][1]]
            for f, s in program.fields.get(k, {}).items():
                names = [x[0] for x in isa.ENCODINGS[nm][1]]
                fields[names.index(f)] = s
            line = program.lines[k] if k < len(program.lines) else None
            self.insns.append((nm, fields, line))

    def words(self, env=None):
        """The instruction words with the run-time fields evaluated under `env` ({name: int})."""
        out = []
        for nm, fields, _ in self.insns:
            vals = [f.eval(env or {}) if isinstance(f, Scalar) else f for f in fields]
            out.append(isa.encode(nm, *vals))
        return out

    def __len__(self):
        return len(self.insns)


def compile_fragment(fn, scalars=None, inputs=None, outputs=(), constants=None, preserve=(), helpers=None,
                     consts=None, entry_gap=True, cc_entry_off=True, control=0):
    """Compile `fn` (an ast.FunctionDef) into a Fragment.

    - `scalars`: {parameter: int | Scalar} (the rest of the parameters are LReg inputs);
    - `inputs`: {parameter: LReg 0..7 (or 11..14)} where the caller leaves each value;
    - `outputs`: {name: LReg} (the returned names) or a tuple of LRegs (the returned values in order);
    - `constants`: {LReg 11..14: bits} the caller holds; `preserve`: LRegs the fragment leaves intact;
    - `helpers`: {name: FunctionDef} inlined at calls; `consts`: {name: int} module constants;
    - `entry_gap`: the caller's last SFPU instruction may have a pending two-cycle result;
    - `cc_entry_off`: the caller runs with condition codes disabled (regions: SFPENCC brackets);
    - `control`: the caller's SFPU control word (indexed swaps switch ENABLE_DEST_INDEX on and back).
    """
    scalars = dict(scalars or {})
    inputs = dict(inputs or {})
    constants = dict(constants or {})
    p = Program(MODE_FP32).with_constants(sorted(constants.items()))
    p.free_consts = []  # never load constant registers: they are the caller's
    p.precise_gaps = True
    p.cc_entry_off = cc_entry_off
    p.control = control
    p.last_two_cycle = bool(entry_gap)
    p.last_dest = None
    names = [a.arg for a in fn.args.args]
    for n in names:
        if n not in scalars and n not in inputs:
            raise FragmentError(f"{fn.name}: parameter {n} is neither a scalar nor an input (inputs={{...}})", fn.lineno)
    for n in inputs:
        if n not in names:
            raise FragmentError(f"{fn.name}: input {n} is not a parameter", fn.lineno)
    it = Interp(fn.name, helpers or {}, consts or {}, p, constants)
    g = ir.Graph(MODE_FP32, False)

    def body():
        env = dict(scalars)
        for n, r in inputs.items():
            env[n] = ir.input(r)
        res = it.run(fn, env)
        if isinstance(outputs, dict):
            got = res if isinstance(res, tuple) else (() if res is None else (res,))
            want = list(outputs)
            if (it.ret_names or []) != want:
                raise FragmentError(f"{fn.name}: return {', '.join(want)} (the outputs' names, in order)",
                                    it.ret_line or fn.lineno)
            for v, r in zip(got, outputs.values()):
                ir.output(it.vec(v, it.ret_line), r)
        else:
            vals = res if isinstance(res, tuple) else (() if res is None else (res,))
            if len(vals) != len(outputs):
                raise FragmentError(f"{fn.name}: return one value per output register ({len(outputs)})",
                                    it.ret_line or fn.lineno)
            for v, r in zip(vals, outputs):
                ir.output(it.vec(v, it.ret_line), r)

    ir.trace(g, body)
    regs = [r for r in range(8) if r not in preserve]  # LReg 7 too: fragments load no constants at uses
    try:
        build(p, g, Env(regs, preserve=preserve))
    except Rejected as e:
        raise FragmentError(f"{fn.name}: {e.msg}", fn.lineno) from None
    except Exception as e:  # out of LRegs and the like
        raise FragmentError(f"{fn.name}: {e}", fn.lineno) from None
    p.line = fn.end_lineno
    p.finish()
    return Fragment(fn.name, p)


class Interp:
    """Evaluates fragment source on SFPU values (`ir`), scalars and ints."""

    def __init__(self, name, helpers, consts, program, constants):
        self.name, self.helpers, self.consts, self.p = name, helpers, consts, program
        self.constants = constants
        self.cond = None  # the enclosing regions' condition
        self.depth = 0  # helper inlining depth
        self.ret_names = None
        self.ret_line = None
        self.call_line = None  # the outermost helper call being inlined

    def err(self, msg, node):
        raise FragmentError(msg, getattr(node, "lineno", None))

    def run(self, fn, env):
        body = fn.body
        if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
            body = body[1:]
        ret = None
        if body and isinstance(body[-1], ast.Return):
            body, ret = body[:-1], body[-1]
        self.block(body, env)
        if ret is None or ret.value is None:
            return None
        if self.depth == 0:
            self.ret_line = ret.lineno
            elts = ret.value.elts if isinstance(ret.value, ast.Tuple) else [ret.value]
            self.ret_names = [e.id if isinstance(e, ast.Name) else None for e in elts]
        return self.expr(ret.value, env)

    def block(self, body, env):
        for st in body:
            self.stmt(st, env)

    def line(self, node):
        """Instructions get the line of the statement they come from (inside a helper: its call's)."""
        ir._g().cur_line = self.call_line if self.depth > 0 else getattr(node, "lineno", None)

    def stmt(self, st, env):
        self.line(st)
        if isinstance(st, ast.Expr):
            if isinstance(st.value, ast.Constant) and isinstance(st.value.value, str):
                return
            if not isinstance(st.value, ast.Call):
                self.err("a statement is a call (sfpstore(...)) or an assignment", st)
            self.expr(st.value, env)
        elif isinstance(st, ast.Assign):
            if len(st.targets) != 1:
                self.err("one assignment target", st)
            self.assign(st.targets[0], self.expr(st.value, env), env, st)
        elif isinstance(st, ast.With):
            self.region(st, env)
        elif isinstance(st, ast.Pass):
            pass
        elif isinstance(st, ast.Return):
            self.err("return is the last statement", st)
        else:
            self.err(f"unsupported in an SFPU fragment: {type(st).__name__} (no loops or branches: "
                     "the lanes' conditions are `with` regions)", st)

    def assign(self, t, v, env, st):
        if isinstance(t, ast.Name):
            self.bind(t.id, v, env, st)
        elif isinstance(t, ast.Tuple) and all(isinstance(e, ast.Name) for e in t.elts):
            if not isinstance(v, tuple) or len(v) != len(t.elts):
                self.err(f"{len(t.elts)} names for {len(v) if isinstance(v, tuple) else 1} value(s)", st)
            names = [e.id for e in t.elts]
            if len(set(names)) != len(names):
                self.err("a name bound twice in one assignment", st)
            for n, x in zip(names, v):
                self.bind(n, x, env, st)
        else:
            self.err("assign to names", st)

    def bind(self, n, v, env, st):
        if n in ("ZERO", "LANE") or n in self.consts:
            self.err(f"{n} is a constant", st)
        if self.cond is not None and n in env and not isinstance(env[n], V) and isinstance(v, V):
            self.err(f"{n}: a scalar rebound as a vector inside a region", st)
        env[n] = v

    def region(self, st, env):
        if len(st.items) != 1 or st.items[0].optional_vars is not None or not isinstance(st.items[0].context_expr, ast.Call):
            self.err("with sfpiadd(test, imm, cc=...) / with sfpsetcc(x, cc=...):", st)
        call = st.items[0].context_expr
        f = call.func.id if isinstance(call.func, ast.Name) else None
        kw = {k.arg: k.value for k in call.keywords}
        cc = kw.get("cc")
        cc = cc.value if isinstance(cc, ast.Constant) else None
        if f == "sfpiadd":
            if len(call.args) != 2 or cc not in ("lt0", "gte0") or set(kw) != {"cc"}:
                self.err("with sfpiadd(test, imm, cc='gte0' | 'lt0'):", call)
            x = ir.iadd_imm(self.vec(self.expr(call.args[0], env), call), self.imm12(call.args[1], env))
            c = x.signbit() if cc == "lt0" else ~x.signbit()
        elif f == "sfpsetcc":
            if len(call.args) != 1 or cc not in CC or set(kw) != {"cc"}:
                self.err("with sfpsetcc(x, cc='lt0' | 'gte0' | 'eq0' | 'ne0'):", call)
            x = self.vec(self.expr(call.args[0], env), call)
            c = {"lt0": x.signbit(), "gte0": ~x.signbit(), "eq0": x.eq0(), "ne0": x.ne0()}[cc]
        else:
            self.err("a region is with sfpiadd(...) or with sfpsetcc(...)", st)
        outer = self.cond
        self.cond = c if outer is None else outer & c
        inner = dict(env)
        self.block(st.body, inner)
        cond = self.cond
        self.cond = outer
        for n, v in inner.items():
            if n in env and env[n] is not v:
                old = env[n]
                if not isinstance(v, V) or not isinstance(old, V):
                    self.err(f"{n}: only vectors are rebound inside a region", st)
                self.line(st)
                env[n] = cond.select(v, old)

    # ---- expressions ----
    def vec(self, v, node):
        if isinstance(v, VI):
            return v.float()
        if not isinstance(v, V):
            self.err(f"expected a vector value, got {type(v).__name__}", node)
        return v

    def scalar(self, v, node):
        if isinstance(v, bool) or not isinstance(v, (int, Scalar)):
            self.err("expected a scalar (an offset, an immediate)", node)
        return v

    def imm12(self, x, env):
        v = self.scalar(self.expr(x, env), x)
        if isinstance(v, int):
            if not -2048 <= (v if v < 0x80000000 else v - (1 << 32)) < 2048:
                self.err("sfpiadd: a signed 12-bit immediate", x)
            return v if v < 0x80000000 else v - (1 << 32)
        return v

    def expr(self, x, env):
        if isinstance(x, ast.Constant):
            if isinstance(x.value, bool) or not isinstance(x.value, int):
                if x.value is None:
                    return None
                self.err("integer constants only", x)
            return x.value
        if isinstance(x, ast.Name):
            n = x.id
            if n in env:
                return env[n]
            if n == "ZERO":
                return ir.bits(0)
            if n == "LANE":
                return ir.input(15)
            if n in self.consts:
                return self.consts[n]
            self.err(f"unknown name {n}", x)
        if isinstance(x, ast.Tuple):
            return tuple(self.expr(e, env) for e in x.elts)
        if isinstance(x, ast.UnaryOp) and isinstance(x.op, ast.USub):
            v = self.scalar(self.expr(x.operand, env), x)
            return binop("-", 0, v)
        if isinstance(x, ast.BinOp):
            ops = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.FloorDiv: "//", ast.Mod: "%", ast.LShift: "<<",
                   ast.RShift: ">>", ast.BitAnd: "&", ast.BitOr: "|", ast.BitXor: "^"}
            op = ops.get(type(x.op))
            if op is None:
                self.err("scalar operators: + - * // % << >> & | ^", x)
            a, b = self.expr(x.left, env), self.expr(x.right, env)
            if isinstance(a, (V, VI)) or isinstance(b, (V, VI)):
                self.err("vectors use the instruction calls (sfpadd, sfpmul, ...), not operators", x)
            return binop(op, self.scalar(a, x.left), self.scalar(b, x.right))
        if isinstance(x, ast.Call):
            return self.call(x, env)
        self.err(f"unsupported expression {type(x).__name__}", x)

    def call(self, x, env):
        if not isinstance(x.func, ast.Name):
            self.err("calls of SFPU operations and helpers by name", x)
        f = x.func.id
        if f in self.helpers:
            return self.helper(self.helpers[f], x, env)
        m = getattr(self, "op_" + f, None)
        if m is None:
            hint = " (gaps are inserted by the compiler)" if f == "sfpnop" else ""
            self.err(f"unknown SFPU operation {f}{hint}", x)
        args = [self.expr(a, env) for a in x.args]
        kw = {}
        for k in x.keywords:
            v = k.value
            if isinstance(v, ast.Constant) and isinstance(v.value, (str, bool)):
                kw[k.arg] = v.value
            elif k.arg == "index" and isinstance(v, ast.Tuple):
                kw[k.arg] = tuple(self.expr(e, env) for e in v.elts)
            else:
                kw[k.arg] = self.expr(v, env)
        self.line(x)
        try:
            return m(x, *args, **kw)
        except TypeError as e:
            self.err(f"{f}: {e}", x)

    def helper(self, fn, x, env):
        if x.keywords:
            self.err("helpers take positional arguments", x)
        names = [a.arg for a in fn.args.args]
        if len(names) != len(x.args):
            self.err(f"{fn.name} takes {len(names)} arguments", x)
        if self.depth > 16:
            self.err("helpers nest too deep (recursion?)", x)
        inner = {n: self.expr(a, env) for n, a in zip(names, x.args)}
        if self.depth == 0:
            self.call_line = x.lineno
        self.depth += 1
        try:
            return self.run(fn, inner)
        finally:
            self.depth -= 1
            self.line(x)

    def fmt(self, fmt, x):
        if fmt not in FMT:
            self.err("fmt: 'fp32', 'bf16' or 'int32'", x)
        return FMT[fmt]

    def offset(self, v, x):
        v = self.scalar(v, x)
        if isinstance(v, int) and not 0 <= v < 0x2000:
            self.err("a Dst offset is 0..8191", x)
        return v

    def no_region(self, what, x):
        if self.cond is not None:
            self.err(f"{what} inside a condition-code region", x)

    # ---- operations ----
    def op_sfpload(self, x, offset, fmt="fp32", addrmod=0):
        return ir.load(self.fmt(fmt, x), self.offset(offset, x), addrmod=self.scalar(addrmod, x))

    def op_sfpstore(self, x, value, offset, fmt="fp32", addrmod=0):
        self.no_region("sfpstore (masked stores are not supported)", x)
        ir.store(self.vec(value, x), self.fmt(fmt, x), self.offset(offset, x), addrmod=self.scalar(addrmod, x))

    def op_sfploadi(self, x, b):
        b = self.scalar(b, x)
        if isinstance(b, int):
            b &= 0xFFFFFFFF
            if any(fb == b for _r, fb in FIXED_CONSTANTS) or b in self.constants.values():
                return ir.bits(b)  # read the constant register
        return ir.loadi(b)

    def op_sfpadd(self, x, a, b, negate_b=False):
        return ir.add_op(self.vec(a, x), self.vec(b, x), negate_b)

    def op_sfpmul(self, x, a, b):
        return ir.mul_op(self.vec(a, x), self.vec(b, x))

    def op_sfpmad(self, x, a, b, c, negate_product=False):
        return ir.mad_op(self.vec(a, x), self.vec(b, x), self.vec(c, x), negate_product)

    def op_sfpmuli(self, x, a, imm):
        if not isinstance(imm, int) or not 0 <= imm < 0x10000:
            self.err("sfpmuli: a 16-bit BF16 immediate", x)
        return ir.muli(self.vec(a, x), imm)

    def op_sfpneg(self, x, a):
        return -self.vec(a, x)

    def op_sfpsetsgn(self, x, a, sign=0):
        if sign not in (0, 1):
            self.err("sfpsetsgn: sign=0 or 1", x)
        return self.vec(a, x).neg_abs() if sign else self.vec(a, x).abs()

    def op_sfprecip(self, x, a):
        return self.vec(a, x).recip_approx()

    def op_sfpmin(self, x, a, b):
        return self.vec(a, x).min(self.vec(b, x))

    def op_sfpmax(self, x, a, b):
        return self.vec(a, x).max(self.vec(b, x))

    def op_sfpround(self, x, a, fmt="bf16", rounding="nearest"):
        if fmt != "bf16" or rounding != "nearest":
            self.err("sfpround: fmt='bf16', rounding='nearest'", x)
        return self.vec(a, x).round_bf16_away()

    def op_sfpsetexp(self, x, a, exponent):
        return self.vec(a, x).with_exponent_of(self.vec(exponent, x).bits())

    def op_sfpiadd(self, x, a, imm, cc=None):
        if cc is not None:
            self.err("sfpiadd(..., cc=...) sets condition codes: use it as `with sfpiadd(...):`", x)
        v = self.scalar(imm, x)
        if isinstance(v, int):
            v = v - (1 << 32) if v >= 0x80000000 else v
            if not -2048 <= v < 2048:
                self.err("sfpiadd: a signed 12-bit immediate", x)
            if v == 0:
                return self.vec(a, x).copy()  # the same bits, in a register of its own
        return ir.iadd_imm(self.vec(a, x), v).float()

    def op_sfpshft2(self, x, a, mode="rotate"):
        if mode != "rotate":
            self.err("sfpshft2: mode='rotate'", x)
        return self.vec(a, x).rotate()

    def op_sfptransp(self, x, *vs):
        if len(vs) not in (4, 8):
            self.err("sfptransp takes four or eight values", x)
        self.no_region("sfptransp", x)
        return ir.sfptransp(*[None if v is None else self.vec(v, x) for v in vs])

    def op_sfpswap(self, x, a, b, mode=1, index=None):
        if not isinstance(mode, int) or not 1 <= mode <= 9:
            self.err("sfpswap: mode=1..9 (the min / max modes)", x)
        if index is not None:
            self.no_region("an indexed sfpswap", x)
            if not isinstance(index, tuple) or len(index) != 2:
                self.err("sfpswap(..., index=(ia, ib))", x)
            return ir.sfpswap_indexed(self.vec(a, x), self.vec(b, x), self.vec(index[0], x), self.vec(index[1], x),
                                      mode)
        vd, vc = ir.sfpswap(self.vec(a, x), self.vec(b, x), mode)
        return vc, vd

    def op_add32(self, x, a, b):
        return binop("+", self.scalar(a, x), self.scalar(b, x))

    def op_sub32(self, x, a, b):
        return binop("-", self.scalar(a, x), self.scalar(b, x))

    def op_setrwc(self, x, *a, **k):
        self.err("setrwc: a Tensix instruction, issued by the caller around the fragment", x)


def parse(src, filename="<sfpu>"):
    """{name: FunctionDef} of a module's functions (fragments and helpers)."""
    tree = ast.parse(src, filename)
    return {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}


_ = C  # (conditions come from V methods)

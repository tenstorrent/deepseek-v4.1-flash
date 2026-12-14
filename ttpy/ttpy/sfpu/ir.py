# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The front end: SFPU programs written as values.

A program is traced: op and math code computes with `V` (an fp32 lane value), `VI` (the same 32
bits viewed as an integer) and `C` (a lane condition), small handles into a graph being recorded on
the current thread (`trace`). Nothing is emitted while tracing; the back end (`compile`) turns the
graph into instruction words. LRegs have value semantics: a value is never overwritten, the back
end picks its register.

The graph is one basic block: a DAG of value-numbered nodes, hash-consed (the same operation on the
same operands is one node, so common subexpressions are shared) with exact folds only (see
`Graph.add`). SFPU programs have no control flow: a conditional is `C.select`, which the back end
lowers to predication (the CC stack), and loops (Horner, square-and-multiply) unroll while tracing.

Numerics are the hardware's: `a * b + c` fuses into one SFPMAD when the product has no other use
(write `(a * b).rounded()` to keep a separately rounded product, `a.mul_add(b, c)` to fuse a shared
one); comparisons (`gt`, `lt`, ...) are SFPGT / SFPLE, which on Blackhole order the raw 32 bits as
sign-magnitude numbers (the float order, with -0 below +0 and NaN beyond Inf); `V.signbit`,
`V.eq0` test the raw bits.
"""

import threading

from .asm import f32_bits

M32 = 0xFFFFFFFF
NONE = 0xFFFFFFFF  # no operand

# ---- operations (their order does not matter for the output) ----
(In, Const, Param, Load, Mad, Mov, SetSgn, CopySgn, IAbs, Arecip, ExExp, ExMan, SetExp, SetExpReg,
 SetManReg, IAddI, IAdd, ISub, Shl, Sar, ShlReg, And, Or, Xor, Not, Lz, Cast, StochRnd, Mul24, Min,
 Max, Select, CcSet, CcGt, CcLe, CcAnd, CcNot, Store, Out, Pin, Raw, Rot, SwapD, SwapC, Transp,
 TOut, LoadI, MulI, ArgSwap) = range(49)

OP_NAMES = ("In Const Param Load Mad Mov SetSgn CopySgn IAbs Arecip ExExp ExMan SetExp SetExpReg "
            "SetManReg IAddI IAdd ISub Shl Sar ShlReg And Or Xor Not Lz Cast StochRnd Mul24 Min Max "
            "Select CcSet CcGt CcLe CcAnd CcNot Store Out Pin Raw Rot SwapD SwapC Transp TOut LoadI MulI ArgSwap").split()

_NARGS = [1] * 49
for _o in (In, Const, Param, Load, LoadI):
    _NARGS[_o] = 0
for _o in (Mad, Select):
    _NARGS[_o] = 3
for _o in (CopySgn, SetExpReg, SetManReg, IAdd, ISub, ShlReg, And, Or, Xor, Mul24, Min, Max, CcGt, CcLe, CcAnd,
           SwapD, SwapC):
    _NARGS[_o] = 2
NARGS = tuple(_NARGS)

COND_OPS = frozenset((CcSet, CcGt, CcLe, CcAnd, CcNot))
SIDE_EFFECT_OPS = frozenset((Store, Out, Pin))
UNIQUE_OPS = frozenset((Load, Store, Out, Pin, Transp, ArgSwap))
MULTI_OPS = frozenset((Transp, ArgSwap))  # several results (TOut nodes); operands in n[5] (NONE: don't care)


def args(n):
    """The operand ids of node tuple n = (op, a, b, c, imm) (a transpose / indexed swap: (op, .., operands))."""
    if n[0] in MULTI_OPS:
        return tuple(x for x in n[5] if x != NONE)
    k = NARGS[n[0]]
    if k == 0:
        return ()
    if k == 1:
        return (n[1],)
    if k == 2:
        return (n[1], n[2])
    return (n[1], n[2], n[3])


class Graph:
    """The recorded program."""

    def __init__(self, mode=0, unsigned=False):
        self.nodes = []  # (op, a, b, c, imm)
        self.map = {}
        self.keep = []  # products that must not fuse into an add (`V.rounded`)
        self.pro = []  # nodes traced inside `prologue`
        self.seq = 0
        self.in_prologue = False
        self.slot_base = 0  # added to parameter slot numbers (`param`)
        self.mode = mode  # Dst mode of the datum (unary programs)
        self.unsigned = unsigned  # integer programs on uint32 data
        self.lines = []  # source line of each node (fragments: `lang`), None when untracked
        self.cur_line = None
        self.sym = {}  # node -> {instruction field: Scalar}: run-time fields of loads / stores

    def konst(self, i):
        n = self.nodes[i]
        return n[4] if n[0] == Const else None

    def add(self, n):
        """Record a node (or find the equal one), folding what is exact."""
        f = self.fold(n)
        if f is not None:
            return f
        op = n[0]
        unique = op in UNIQUE_OPS
        if not unique:
            i = self.map.get(n)
            if i is not None:
                if self.pro[i] == self.in_prologue or op != Pin:
                    return i
        i = len(self.nodes)
        self.nodes.append(n)
        self.lines.append(self.cur_line)
        self.keep.append(False)
        self.pro.append(self.in_prologue)
        if not unique:
            self.map[n] = i
        return i

    def _c(self, v):
        return self.add((Const, NONE, NONE, NONE, v & M32))

    def fold(self, n):
        """Exact folds: integer arithmetic on constants, double negations, a select between equal values."""
        if len(n) != 5:
            return None
        op, a, b, c, imm = n
        if not isinstance(imm, int):
            return None  # a run-time immediate (`scalar.Scalar`)
        nargs = NARGS[op]
        ka = self.konst(a) if nargs >= 1 and a != NONE else None
        kb = self.konst(b) if nargs >= 2 and b != NONE else None
        if op == IAddI:
            if ka is not None:
                return self._c(ka + imm)
            return a if imm == 0 else None
        if op == IAdd:
            return self._c(ka + kb) if ka is not None and kb is not None else None
        if op == ISub:
            return self._c(ka - kb) if ka is not None and kb is not None else None
        if op in (And, Or, Xor):
            if ka is not None and kb is not None:
                return self._c(ka & kb if op == And else ka | kb if op == Or else ka ^ kb)
            return None
        if op == Not:
            return self._c(~ka) if ka is not None else None
        if op == Shl:
            if ka is not None:
                s = _i32(imm)
                return self._c(0 if s >= 32 or s <= -32 else (ka << s) if s >= 0 else (ka >> -s))
            return a if imm == 0 else None
        if op == Sar:
            if ka is not None:
                return self._c(_i32(ka) >> min(_i32(imm), 31))
            return a if imm == 0 else None
        if op == Mov and imm == 1:
            if ka is not None:
                return self._c(ka ^ 0x80000000)
            inner = self.nodes[a]
            return inner[1] if inner[0] == Mov and inner[4] == 1 else None
        if op == Mov and imm == 0:
            return a
        if op == SetSgn:
            if ka is not None:
                return self._c((ka & 0x7FFFFFFF) | (imm << 31))
            inner = self.nodes[a]
            if inner[0] == SetSgn:
                return self.add((op, inner[1], b, c, imm))
            return None
        if op == Select:
            return b if b == c else None
        if op == CcNot:
            inner = self.nodes[a]
            iop = inner[0]
            if iop == CcNot:
                return inner[1]
            if iop == CcSet:
                return self.add((CcSet, inner[1], inner[2], inner[3], inner[4] ^ 4))
            if iop == CcGt:
                return self.add((CcLe,) + inner[1:])
            if iop == CcLe:
                return self.add((CcGt,) + inner[1:])
            return None
        return None


def _i32(x):
    x &= M32
    return x - (1 << 32) if x & 0x80000000 else x


# ---- the tracing context -----------------------------------------------------------------------

_ctx = threading.local()


def _g():
    g = getattr(_ctx, "g", None)
    if g is None:
        raise RuntimeError("SFPU values are used inside ir.trace")
    return g


def trace(g, f):
    """Record a program: `f()` runs with graph `g` as the current one (nested traces are allowed:
    the outer graph is restored afterwards, also when `f` raises). Returns (g, f's result)."""
    outer = getattr(_ctx, "g", None)
    _ctx.g = g
    try:
        out = f()
    finally:
        _ctx.g = outer
    return g, out


def mode():
    """The current program's Dst mode (unary programs)."""
    return _g().mode


def unsigned():
    return _g().unsigned


def set_slot_base(base):
    """Number the following `param` slots from `base` (the op's first slot in a chain)."""
    _g().slot_base = base


def _node(op, a=NONE, b=NONE, c=NONE, imm=0):
    return _g().add((op, a, b, c, imm))


def _konst_id(b):
    return _node(Const, imm=b & M32)


# ---- value handles -------------------------------------------------------------------------------

def bits(b):
    """A constant as raw bits (`bits(0x7F7FFFFF)`)."""
    return V(_konst_id(b))


def k(v):
    """An fp32 constant (rounded to nearest)."""
    return bits(f32_bits(v))


def param(i):
    """Parameter slot `i` of the op being traced (numbered after the previous ops' slots in a chain)."""
    g = _g()
    return V(g.add((Param, NONE, NONE, NONE, i + g.slot_base)))


def input(r):  # noqa: A001 (the SFPU's live-in register)
    """The value the kernel left in LReg `r` (an operand, or a caller constant register 11..14)."""
    return V(_node(In, imm=r))


def _ldst_imm(g, mode, addr, addrmod):
    """(imm, {field: Scalar}) of a load / store: mode | addr << 8 | addrmod << 24 (constant parts)."""
    sym = {}
    if not isinstance(addr, int):
        sym["dest_reg_addr"] = addr
        addr = 0
    if not isinstance(addrmod, int):
        sym["sfpu_addr_mode"] = addrmod
        addrmod = 0
    assert 0 <= addr < 0x2000 and 0 <= addrmod < 8, "Dst offset 0..8191, address modifier 0..7"
    return mode | (addr << 8) | (addrmod << 24), sym


def load(mode, addr, reg=None, addrmod=0):
    """SFPLOAD from Dst row offset `addr` in `mode` (loads are ordered with stores; never merged);
    `reg`: the register it must be loaded into (a kernel contract, e.g. the unary datum in LReg 0);
    `addr` / `addrmod` may be run-time `Scalar`s (fragments)."""
    g = _g()
    g.seq += 1
    imm, sym = _ldst_imm(g, mode, addr, addrmod)
    i = g.add((Load, NONE, g.seq, NONE if reg is None else reg, imm))
    if sym:
        g.sym[i] = sym
    return V(i)


def load_ex(mode, addr, reg):
    return load(mode, addr, reg)


def store(v, mode, addr, last=False, reg=None, addrmod=0):
    """SFPSTORE of v to Dst row offset `addr` (`last`: the body's final store, advancing the row
    group); `reg`: the register it must be stored from (the chain-linking contract), if any;
    `addr` / `addrmod` may be run-time `Scalar`s (fragments)."""
    g = _g()
    g.seq += 1
    imm, sym = _ldst_imm(g, mode, addr, addrmod)
    i = g.add((Store, _v(v).i, g.seq, NONE if reg is None else reg, imm | (int(bool(last)) << 31)))
    if sym:
        g.sym[i] = sym


def output(v, r):
    """v must be in LReg `r` when the program ends (a kernel's result register)."""
    _node(Out, _v(v).i, imm=r)


def pinned(v):
    """v computed in the prologue and kept in an LReg for the whole body."""
    g = _g()
    was = g.in_prologue
    g.in_prologue = True
    i = g.add((Pin, _v(v).i, NONE, NONE, 0))
    g.in_prologue = was
    return V(i)


def prologue(f):
    """Nodes traced in `f()` are computed in the prologue (once per tile / row group sequence)."""
    g = _g()
    was = g.in_prologue
    g.in_prologue = True
    try:
        return f()
    finally:
        _g().in_prologue = was


def _v(x):
    """Anything that converts to a lane value: a V, a VI (same bits), a number (fp32 constant)."""
    if isinstance(x, V):
        return x
    if isinstance(x, VI):
        return V(x.i)
    if isinstance(x, (int, float)) and not isinstance(x, bool):
        return k(float(x))
    raise TypeError(f"not an SFPU value: {x!r}")


def _vi(x):
    """Integer operands: a VI, a V (same bits) or an integer constant (two's complement)."""
    if isinstance(x, VI):
        return x
    if isinstance(x, V):
        return VI(x.i)
    if isinstance(x, int) and not isinstance(x, bool):
        return VI(_konst_id(x & M32))
    raise TypeError(f"not an SFPU integer value: {x!r}")


def _mad(a, b, c, na, nc):
    return V(_node(Mad, a.i, b.i, c.i, int(na) | (int(nc) << 1)))


MAD_ADD = 4  # Mad imm: emit SFPADD (a * 1.0 + c: the two-operand adder, its own rounding model)
MAD_MUL = 8  # Mad imm: emit SFPMUL (a * b + 0)


def add_op(a, c, negate_c=False):
    """SFPADD: a + c (a - c), the instruction tt-lab's `sfpadd` is (not fused, not an SFPMAD)."""
    return V(_node(Mad, _v(a).i, _one().i, _v(c).i, (int(bool(negate_c)) << 1) | MAD_ADD))


def mul_op(a, b):
    """SFPMUL: a * b, the instruction tt-lab's `sfpmul` is (rounded on its own, not an SFPMAD)."""
    return V(_node(Mad, _v(a).i, _v(b).i, _zero().i, MAD_MUL))


def mad_op(a, b, c, negate_product=False):
    """SFPMAD: a * b + c (c - a * b), one rounding."""
    return V(_node(Mad, _v(a).i, _v(b).i, _v(c).i, int(bool(negate_product))))


def _zero():
    return bits(0)


def _one():
    return bits(0x3F800000)


class V:
    """An fp32 lane value (any 32 bits; float arithmetic on it)."""

    __slots__ = ("i",)

    def __init__(self, i):
        self.i = i

    def __eq__(self, o):
        return type(o) is V and o.i == self.i

    def __hash__(self):
        return hash(("V", self.i))

    def __repr__(self):
        return f"V({self.i})"

    def _un(self, op, imm):
        return V(_node(op, self.i, imm=imm))

    def bits(self):
        """The bits as an integer."""
        return VI(self.i)

    def rounded(self):
        """This product rounds on its own (it does not fuse into an add)."""
        _g().keep[self.i] = True
        return self

    def mul_add(self, b, c):
        """self * b + c with one rounding (SFPMAD), whatever else reads the product."""
        b = _v(b)
        c = _v(c)
        return _mad(self, b, c, False, False)

    def mul_sub(self, b, c):
        """self * b - c with one rounding."""
        b = _v(b)
        c = _v(c)
        return _mad(self, b, c, False, True)

    def copy(self):
        """The value in a register of its own (SFPMOV)."""
        return self._un(Mov, 2)

    def abs(self):
        return self._un(SetSgn, 0)

    def neg_abs(self):
        return self._un(SetSgn, 1)

    def copysign(self, sign):
        return V(_node(CopySgn, self.i, _v(sign).i))

    def recip_approx(self):
        return self._un(Arecip, 0)

    def exponent(self):
        """The unbiased exponent (exponent field - 127), as an integer."""
        return VI(self._un(ExExp, 1).i)

    def exponent_field(self):
        return VI(self._un(ExExp, 0).i)

    def mantissa(self, hidden):
        return VI(self._un(ExMan, int(bool(hidden))).i)

    def with_exponent(self, e):
        assert 0 <= e < 256
        return self._un(SetExp, e)

    def with_exponent_of(self, e):
        return V(_node(SetExpReg, self.i, e.i))

    def with_mantissa_of(self, m):
        return V(_node(SetManReg, self.i, _v(m).i))

    def round_bf16_away(self):
        return self._un(StochRnd, 1)

    def to_int16(self, signed, trunc):
        return VI(self._un(StochRnd, ((2 if trunc else 0) << 8) | (7 if signed else 6)).i)

    # ---- conditions

    def _cc(self, m):
        return C(_node(CcSet, self.i, imm=m))

    def signbit(self):
        return self._cc(0)

    def eq0(self):
        return self._cc(6)

    def ne0(self):
        return self._cc(2)

    def is_zero(self):
        return self.abs().eq0()

    def is_nan(self):
        return self.abs().gt(float("inf"))

    def is_inf_or_nan(self):
        return self.abs().gt(bits(0x7F7FFFFF))

    def gt(self, y):
        return C(_node(CcGt, self.i, _v(y).i))

    def lt(self, y):
        return C(_node(CcGt, _v(y).i, self.i))

    def le(self, y):
        return C(_node(CcLe, self.i, _v(y).i))

    def ge(self, y):
        return C(_node(CcLe, _v(y).i, self.i))

    def eq(self, y):
        return (self - _v(y)).eq0()

    def ne(self, y):
        return (self - _v(y)).ne0()

    def rotate(self):
        """Within each group of eight lanes, lane i gets lane i - 1's value (lane 0 lane 7's): SFPSHFT2's
        subvector rotate (`sfpshft2(x, mode="rotate")`)."""
        return self._un(Rot, 0)

    def shift(self):
        """Within each group of eight lanes, lane i gets lane i - 1's value (lane 0 gets 0): SFPSHFT2's
        subvector shift (`sfpshft2(x, mode="shift")`)."""
        return self._un(Rot, 1)

    def min(self, y):
        return V(_node(Min, self.i, _v(y).i))

    def max(self, y):
        return V(_node(Max, self.i, _v(y).i))

    # ---- operators

    def __add__(self, o):
        o = _v(o)
        return _mad(self, _one(), o, False, False)

    def __radd__(self, o):
        return _v(o) + self

    def __sub__(self, o):
        o = _v(o)
        return _mad(self, _one(), o, False, True)

    def __rsub__(self, o):
        return _v(o) - self

    def __mul__(self, o):
        o = _v(o)
        return _mad(self, o, _zero(), False, False)

    def __rmul__(self, o):
        return _v(o) * self

    def __neg__(self):
        return self._un(Mov, 1)


class VI:
    """The same 32 bits as an integer (two's complement arithmetic, bitwise ops, shifts)."""

    __slots__ = ("i",)

    def __init__(self, i):
        self.i = i

    def __eq__(self, o):
        return type(o) is VI and o.i == self.i

    def __hash__(self):
        return hash(("VI", self.i))

    def __repr__(self):
        return f"VI({self.i})"

    def _un(self, op, imm):
        return VI(_node(op, self.i, imm=imm & M32))

    def float(self):
        """The bits as a float."""
        return V(self.i)

    def shl(self, n):
        """Logical shift left by n (n < 0: right)."""
        assert -2048 <= n < 2048
        if n >= 32 or n <= -32:
            return _vi(0)
        return self._un(Shl, n)

    def shr(self, n):
        return self.shl(-n)

    def sar(self, n):
        return self._un(Sar, min(n, 31))

    def shl_by(self, amount):
        return VI(_node(ShlReg, self.i, amount.i))

    def abs(self):
        return self._un(IAbs, 0)

    def lz(self):
        return self._un(Lz, 0)

    def signmag_to_float(self):
        return V(self._un(Cast, 0).i)

    def to_signmag(self):
        return self._un(Cast, 3)

    def to_float(self):
        return self.to_signmag().signmag_to_float()

    def mul24(self, b, hi):
        return VI(_node(Mul24, self.i, _vi(b).i, imm=int(bool(hi))))

    def signbit(self):
        return self.float().signbit()

    def is_neg(self):
        return self.float().signbit()

    def eq0(self):
        return self.float().eq0()

    def ne0(self):
        return self.float().ne0()

    # ---- operators

    def __add__(self, o):
        o = _vi(o)
        kk = _g().konst(o.i)
        if kk is not None:
            s = _i32(kk)
            if -2048 <= s < 2048:
                return self._un(IAddI, kk)
        return VI(_node(IAdd, self.i, o.i))

    def __radd__(self, o):
        return _vi(o) + self

    def __sub__(self, o):
        o = _vi(o)
        kk = _g().konst(o.i)
        if kk is not None:
            s = _i32(-_i32(kk))
            if -2048 <= s < 2048:
                return self._un(IAddI, s)
        return VI(_node(ISub, self.i, o.i))

    def __rsub__(self, o):
        return _vi(o) - self

    def __and__(self, o):
        return VI(_node(And, self.i, _vi(o).i))

    def __rand__(self, o):
        return _vi(o) & self

    def __or__(self, o):
        return VI(_node(Or, self.i, _vi(o).i))

    def __ror__(self, o):
        return _vi(o) | self

    def __xor__(self, o):
        return VI(_node(Xor, self.i, _vi(o).i))

    def __rxor__(self, o):
        return _vi(o) ^ self

    def __invert__(self):
        return self._un(Not, 0)

    def __lshift__(self, n):
        return self.shl(n)

    def __neg__(self):
        return _vi(0) - self


class C:
    """A lane condition: `select` picks per lane."""

    __slots__ = ("i",)

    def __init__(self, i):
        self.i = i

    def __eq__(self, o):
        return type(o) is C and o.i == self.i

    def __hash__(self):
        return hash(("C", self.i))

    def __repr__(self):
        return f"C({self.i})"

    def select(self, a, b):
        """Per lane: `a` where the condition holds, else `b`."""
        a = _v(a)
        b = _v(b)
        return V(_node(Select, self.i, a.i, b.i))

    def select_i(self, a, b):
        a = _vi(a)
        b = _vi(b)
        return VI(_node(Select, self.i, a.i, b.i))

    def __and__(self, o):
        return C(_node(CcAnd, self.i, o.i))

    def __invert__(self):
        return C(_node(CcNot, self.i))

    def __or__(self, o):
        return ~(~self & ~o)


def sfpswap(a, b, mode=1):
    """SFPSWAP's min / max by the sign-magnitude order of the bits, per lane group (`mode`, the
    instruction's Mod1: 1 every lane, 2..8 the subvector modes, 9 every lane reversed): (the value
    SFPSWAP leaves in VD, the value it leaves in VC) with a in VC and b in VD. Mode 1: (min, max)."""
    a, b = _v(a), _v(b)
    if mode == 1:
        return a.min(b), a.max(b)
    assert 2 <= mode <= 9, "SFPSWAP min / max modes are 1..9"
    return V(_node(SwapD, a.i, b.i, imm=mode)), V(_node(SwapC, a.i, b.i, imm=mode))


def sfptransp(*vs):
    """SFPTRANSP of four (LRegs 0..3) or eight (0..7) values: viewing each as 4 x 8 lanes, the column
    groups of the stacked values are transposed (ISA SFPTRANSP.md). The operands are moved into
    LRegs 0..n-1; every other value in LRegs 0..7 must be dead there (the instruction rewrites all
    eight). An operand may be None: whatever that register holds (lanes the program ignores).
    Unconditional: not inside a select."""
    assert len(vs) in (4, 8), "sfptransp takes four or eight values"
    ids = tuple(NONE if v is None else _v(v).i for v in vs)
    g = _g()
    t = g.add((Transp, NONE, NONE, NONE, len(ids), ids))
    return tuple(V(g.add((TOut, t, NONE, NONE, k))) for k in range(len(ids)))


def sfpswap_indexed(a, b, ia, ib, mode=1):
    """SFPSWAP's min / max with the lane configuration's ENABLE_DEST_INDEX (argmin / argmax): values
    a (VC) and b (VD) in LRegs 0..3, their indices ia / ib in the paired LRegs 4..7 (VC + 4, VD + 4),
    swapped along with the values. Returns the four registers' new contents in the same order
    (a, b, ia, ib). The back end places the operands and switches the lane configuration on around a
    run of these (SFPCONFIG; nothing else may write LRegs 4..7 meanwhile)."""
    assert 1 <= mode <= 9, "SFPSWAP min / max modes are 1..9"
    ids = tuple(_v(v).i for v in (a, b, ia, ib))
    g = _g()
    t = g.add((ArgSwap, NONE, NONE, NONE, mode, ids))
    return tuple(V(g.add((TOut, t, NONE, NONE, k))) for k in range(4))


def loadi(b):
    """SFPLOADI: the 32 bits `b` (an int, or a run-time `Scalar`: two halfword loads) in a register of
    their own (unlike `bits`, which may read a constant register or load at each use)."""
    return V(_node(LoadI, imm=b & M32 if isinstance(b, int) else b))


def muli(a, imm16):
    """SFPMULI: a * the BF16 immediate `imm16` (in place: the result takes a's register)."""
    assert 0 <= imm16 < 0x10000
    return V(_node(MulI, _v(a).i, imm=imm16))


def iadd_imm(a, imm):
    """Raw bits + a signed 12-bit immediate, an int or a run-time `Scalar` (SFPIADD)."""
    if isinstance(imm, int):
        return _vi(a) + imm
    return VI(_node(IAddI, _vi(a).i, imm=imm))

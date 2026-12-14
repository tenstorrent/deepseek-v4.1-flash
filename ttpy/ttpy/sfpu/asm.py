# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The emitter: SFPU instruction words, the internals of the compiler's back end (`compile`):
encodings, the shortest `SFPLOADI`, constant registers, parameter-slot patch sites, the SFPMAD hazard
NOPs, the replay-fit check. Op and math code never calls it; it writes values (`ir`). Hand-placed
streams use it for the few sequences that name registers on purpose (lane shuffles through
SFPTRANSP / SFPSHFT2).

A program is a list of 32-bit Tensix instruction words in two parts: a prologue pushed once per tile
(or per row group on the binary kernel) and a body pushed once per SFPU row group. Per-call values
are parameter slots (`Patch`): the host fills them into a template.

Registers: LRegs 0..7 are writable (LReg 7 is the compiler's constant scratch); 8 = 0.8373,
9 = +0.0, 10 = +1.0 are read-only; 11..14 hold constants loaded in the prologue (`SFPCONFIG`
broadcast) or supplied by the caller (`Program.with_constants`) and are read-only in the body.

Semantics are ttsim's (Blackhole) and tt-isa-documentation's BlackholeA0.
"""

import struct

from . import isa

L0, L1, L2, L3, L4, L5, L6, L7 = range(8)
K0_8373 = 8  # read-only 0.8373 (0x3F56594B)
ZERO = 9  # read-only +0.0
ONE = 10  # read-only +1.0

# Dst cell modes (SFPLOAD / SFPSTORE instr_mod0)
MODE_BF16 = 2
MODE_FP32 = 3
MODE_INT32 = 4

# AddrMod 7 is Dst += 2 (configured by the kernels): the last store of a body advances the row group.
ADDRMOD_NEXT = 7

# Replay buffer length: bodies up to this many words replay without BRISC pushes.
REPLAY_LEN = 32

# Fixed read-only registers and their bit patterns.
FIXED_CONSTANTS = ((K0_8373, 0x3F56594B), (ZERO, 0), (ONE, 0x3F800000))

# Most parameter slots one program takes.
MAX_SLOTS = 64


def f32_bits(x):
    """x rounded to fp32 (nearest even; overflow to +-Inf), as raw bits."""
    try:
        return struct.unpack("<I", struct.pack("<f", x))[0]
    except OverflowError:
        return 0xFF800000 if x < 0 else 0x7F800000


def bits_f32(b):
    return struct.unpack("<f", struct.pack("<I", b & 0xFFFFFFFF))[0]


# Lane conditions on the raw bits of a register (SFPSETCC instr_mod1).
CC_LT0 = 0  # sign bit set (includes -0)
CC_NE0 = 2  # any bit set
CC_GTE0 = 4  # sign bit clear
CC_EQ0 = 6  # all bits zero

# SFPMAD-family instructions (two-cycle results).
TWO_CYCLE = frozenset((0x84, 0x85, 0x86, 0x74, 0x75, 0x98))
# Readers the Blackhole stall logic misses (SFPMAD.md "Instruction scheduling").
UNDETECTED_READERS = frozenset((0x79, 0x7A, 0x82, 0x83, 0x89, 0x7E, 0x7F, 0x92, 0x94, 0x71))
SFPNOP = isa.SFPNOP


def needs_nop(prev, nxt):
    """True when `prev` is an SFPMAD-family instruction and `nxt` a reader the hardware does not
    stall for: an SFPNOP must separate them."""
    return (prev >> 24) in TWO_CYCLE and (nxt >> 24) in UNDETECTED_READERS


def undetected_reads(w):
    """The LRegs instruction word `w` reads that Blackhole's SFPMAD stall logic does not see
    (SFPMAD.md "Instruction scheduling"): a two-cycle result there needs a gap before `w`."""
    op = w >> 24
    c, d, mod = (w >> 8) & 0xF, (w >> 4) & 0xF, w & 0xF
    if op == 0x79:  # SFPIADD reads VD unless its immediate form
        return {d} if not mod & 1 else set()
    if op == 0x7A:  # SFPSHFT
        return {c, d}
    if op in (0x82, 0x83, 0x89):  # SFPSETEXP / SFPSETMAN / SFPSETSGN without _MOD1_ARG_IMM read VD
        return {d} if not mod & 1 else set()
    if op == 0x92:  # SFPSWAP's compare modes
        return {c, d} if mod != 0 else set()
    if op == 0x94:  # SFPSHFT2 (shuffle modes, conservatively every mode)
        return {c, d}
    if op == 0x71:  # SFPLOADI lower half (keeps the upper half; the compiler writes the upper half first,
        # so the upper-half load's kept half is overwritten next and needs no gap)
        return {(w >> 20) & 0xF} if (w >> 16) & 0xF == 10 else set()
    if op in (0x7E, 0x7F):  # SFPAND / SFPOR with USE_VB
        return {c, d}
    if op == 0x91:  # SFPCONFIG reads LReg 0
        return {0}
    if op == 0x99:  # SFPARECIP's conditional mode (it reads VB, the stall logic checks VD)
        return {c, d} if mod else set()
    return set()


def two_cycle_dest(w):
    """The LReg an SFPMAD-family instruction writes a cycle late, else None."""
    return (w >> 4) & 0xF if (w >> 24) in TWO_CYCLE else None


class SfpuError(RuntimeError):
    """A program that cannot be built."""


class OutOfLRegs(SfpuError):
    """The program needs more LRegs than there are (the compiler does not spill on its own)."""

    def __init__(self, msg="SFPU program out of LRegs"):
        super().__init__(msg)


class Rejected(SfpuError):
    """The op rejects these parameters / this mode (the host raises)."""

    def __init__(self, msg):
        super().__init__(msg)
        self.msg = msg


class Unknown(SfpuError):
    """No such op or program."""

    def __init__(self, msg="unknown SFPU program"):
        super().__init__(msg)


class Slots:
    """Per-call parameter slot values, in slot order."""

    __slots__ = ("v",)

    def __init__(self):
        self.v = []

    @property
    def n(self):
        return len(self.v)

    def raw(self, b):
        if len(self.v) >= MAX_SLOTS:
            raise IndexError("too many parameter slots")
        self.v.append(b & 0xFFFFFFFF)

    def f(self, x):
        self.raw(f32_bits(x))

    def values(self):
        return self.v


class Patch:
    """A patchable 32-bit immediate: a two-halfword SFPLOADI (upper half at word `at`, lower half at
    `at + 1`) whose immediates are parameter slot `slot`'s value, filled in by the host per call
    (`patch`). The template holds zeros there."""

    __slots__ = ("body", "at", "slot")

    def __init__(self, body, at, slot):
        self.body = body
        self.at = at
        self.slot = slot

    def __eq__(self, o):
        return isinstance(o, Patch) and (self.body, self.at, self.slot) == (o.body, o.at, o.slot)

    def __hash__(self):
        return hash((self.body, self.at, self.slot))

    def __repr__(self):
        return f"Patch({self.body}, {self.at}, {self.slot})"


def patch(words, patches, body, values):
    """Write slot values into a stream's patch sites (`body` selects which stream `words` is), in
    place. Each site gets the shortest SFPLOADI form for its value (a one-word form drops the site's
    second word)."""
    sites = sorted((p for p in patches if p.body == body), key=lambda p: p.at, reverse=True)
    for p in sites:
        v = values[p.slot]
        at = p.at
        d = (words[at] >> 20) & 0xF
        if v & 0xFFFF == 0:
            words[at:at + 2] = [isa.sfploadi(d, 0, v >> 16)]
        elif v < 0x10000:
            words[at:at + 2] = [isa.sfploadi(d, 2, v)]
        elif v >= 0xFFFF8000:
            words[at:at + 2] = [isa.sfploadi(d, 4, v & 0xFFFF)]
        else:
            words[at] = isa.sfploadi(d, 8, v >> 16)
            words[at + 1] = isa.sfploadi(d, 10, v & 0xFFFF)


class Program:
    """An SFPU program under construction."""

    def __init__(self, mode):
        self.mode = mode
        self.prologue = []
        self.body = []
        self._in_prologue = False
        self.free_consts = [11, 12, 13, 14]
        self.consts = []  # (bits, reg)
        self.last_two_cycle = False
        self.patches = []
        # fragments (`lang`)
        self.fields = {}  # body word index -> {field name: run-time Scalar}
        self.lines = []  # body word index -> source line (None: untracked)
        self.line = None  # the line words are emitted for now
        self.precise_gaps = False  # gap only before a reader of the two-cycle result's LReg
        self.last_dest = None  # that LReg (None: unknown, e.g. the caller's last instruction)
        self.cc_entry_off = False  # the caller runs with condition codes disabled (SFPENCC regions)
        self.control = 0  # the caller's SFPU control word (the lane configuration)
        self.dest_index = False  # ENABLE_DEST_INDEX switched on (indexed swaps)

    def clone(self):
        p = Program.__new__(Program)
        p.mode = self.mode
        p.prologue = list(self.prologue)
        p.body = list(self.body)
        p._in_prologue = self._in_prologue
        p.free_consts = list(self.free_consts)
        p.consts = list(self.consts)
        p.last_two_cycle = self.last_two_cycle
        p.patches = list(self.patches)
        p.fields = dict(self.fields)
        p.lines = list(self.lines)
        p.line = self.line
        p.precise_gaps = self.precise_gaps
        p.last_dest = self.last_dest
        p.cc_entry_off = self.cc_entry_off
        p.control = self.control
        p.dest_index = self.dest_index
        return p

    def with_constants(self, constants):
        """Declare caller-supplied constants in LRegs 11..14 (`[(reg, bits)]`): matching constants
        reuse them, nothing is emitted for them, and they are not handed out otherwise."""
        for r, b in constants:
            assert 11 <= r <= 14, "caller constants live in LRegs 11..14"
            assert r in self.free_consts, "constant register declared twice"
            self.free_consts.remove(r)
            self.consts.append((b, r))
        return self

    def body_len(self):
        return len(self.body)

    def fits_replay(self):
        return len(self.body) <= REPLAY_LEN

    # ---- constants ---------------------------------------------------------------------------

    def caller_const(self, b):
        """The constant register (fixed, caller-supplied or loaded) already holding `b`."""
        for r, fb in FIXED_CONSTANTS:
            if fb == b:
                return r
        for cb, r in self.consts:
            if cb == b:
                return r
        return None

    def take_const_reg(self):
        return self.free_consts.pop(0) if self.free_consts else None

    def prologue_const(self, r, b):
        self.consts.append((b, r))
        saved = self._in_prologue
        self._in_prologue = True
        self.loadi(L0, b)
        self.emit(isa.sfpconfig(0, r, 0))
        self._in_prologue = saved

    def prologue_param(self, r, slot):
        saved = self._in_prologue
        self._in_prologue = True
        self.loadi_slot(L0, slot)
        self.emit(isa.sfpconfig(0, r, 0))
        self._in_prologue = saved

    # ---- parameter slots ---------------------------------------------------------------------

    def loadi_slot(self, d, slot):
        """LReg d = parameter slot `slot`: the two-halfword SFPLOADI, its immediates patched per call."""
        self.emit(isa.sfploadi(d, 8, 0))
        body = not self._in_prologue
        at = (len(self.body) if body else len(self.prologue)) - 1
        self.emit(isa.sfploadi(d, 10, 0))
        self.patches.append(Patch(body, at, slot))

    # ---- plumbing ----------------------------------------------------------------------------

    def emit(self, word):
        """Append one instruction word to the current stream, inserting an SFPNOP after a two-cycle
        result when this instruction is an undetected reader. (None after SFPSWAP: the hardware
        stalls the next instruction itself.)"""
        opcode = word >> 24
        out = self.prologue if self._in_prologue else self.body
        if self.dest_index and opcode not in (0x92, 0x8C, 0x8F) and not self._in_prologue:
            self.dest_index_off()
        if self.precise_gaps:
            if self.last_two_cycle and (self.last_dest is None and undetected_reads(word)
                                        or self.last_dest in undetected_reads(word)):
                self._append(out, SFPNOP)
            self._append(out, word)
            self.last_two_cycle = opcode in TWO_CYCLE
            self.last_dest = two_cycle_dest(word)
            return
        if self.last_two_cycle and opcode in UNDETECTED_READERS:
            out.append(SFPNOP)
        out.append(word)
        self.last_two_cycle = opcode in TWO_CYCLE

    def _append(self, out, word):
        out.append(word)
        if out is self.body:
            self.lines.append(self.line)

    def mark(self, fields):
        """The last body word's run-time fields ({field name: Scalar})."""
        if fields:
            self.fields[len(self.body) - 1] = dict(fields)

    def dest_index_on(self):
        """Switch the lane configuration's ENABLE_DEST_INDEX on (indexed SFPSWAPs follow)."""
        if not self.dest_index:
            self.emit(isa.sfpconfig(self.control | 4, 15, 1))
            self.dest_index = True

    def dest_index_off(self):
        if self.dest_index:
            self.dest_index = False
            self.emit(isa.sfpconfig(self.control, 15, 1))

    def finish(self):
        """End of a fragment: the lane configuration as the caller had it."""
        self.dest_index_off()

    def in_prologue(self, f):
        """Emit into the prologue while `f(self)` runs."""
        saved = self._in_prologue
        self._in_prologue = True
        try:
            return f(self)
        finally:
            self._in_prologue = saved

    # ---- data movement -----------------------------------------------------------------------

    def load_ex(self, d, mode, addr, addrmod):
        self.emit(isa.sfpload(d, mode, addrmod, addr))

    def load(self, d):
        self.load_ex(d, self.mode, 0, 0)

    def store_ex(self, d, mode, addr, last, addrmod=0):
        self.emit(isa.sfpstore(d, mode, ADDRMOD_NEXT if last else addrmod, addr))

    def store(self, d):
        self.store_ex(d, self.mode, 0, False)

    def store_last(self, d):
        self.store_ex(d, self.mode, 0, True)

    def loadi(self, d, b):
        """LReg d = bits (enabled lanes), in the shortest SFPLOADI form."""
        if b & 0xFFFF == 0:
            self.emit(isa.sfploadi(d, 0, b >> 16))
        elif b < 0x10000:
            self.emit(isa.sfploadi(d, 2, b))
        elif b >= 0xFFFF8000:
            self.emit(isa.sfploadi(d, 4, b & 0xFFFF))
        else:
            self.emit(isa.sfploadi(d, 8, b >> 16))
            self.emit(isa.sfploadi(d, 10, b & 0xFFFF))

    def loadf(self, d, value):
        self.loadi(d, f32_bits(value))

    def _std(self, name, imm12, c, d, mod1):
        self.emit(isa.encode(name, imm12 & 0xFFF, c, d, mod1))

    def mov(self, c, d):
        """d = c (no instruction when c == d)."""
        if c != d:
            self._std("sfpmov", 0, c, d, 0)

    # ---- float arithmetic --------------------------------------------------------------------

    def mad_ex(self, a, b, c, d, neg_a, neg_c):
        """d = (+-a) * b + (+-c), one rounding."""
        self.emit(isa.sfpmad(a, b, c, d, int(bool(neg_a)) | (int(bool(neg_c)) << 1)))

    def mad(self, a, b, c, d):
        self.mad_ex(a, b, c, d, False, False)

    def nmad(self, a, b, c, d):
        self.mad_ex(a, b, c, d, True, False)

    def msub(self, a, b, c, d):
        self.mad_ex(a, b, c, d, False, True)

    def mul(self, a, b, d):
        self.mad(a, b, ZERO, d)

    def add(self, a, c, d):
        self.mad(a, ONE, c, d)

    def sub(self, a, c, d):
        self.mad_ex(a, ONE, c, d, False, True)

    def neg(self, c, d):
        self._std("sfpmov", 0, c, d, 1)

    def abs(self, c, d):
        self._std("sfpabs", 0, c, d, 1)

    def iabs(self, c, d):
        self._std("sfpabs", 0, c, d, 0)

    def setsgn(self, c, d, sign):
        self._std("sfpsetsgn", sign, c, d, 1)

    def copysgn(self, mag, sign_src_dest):
        self._std("sfpsetsgn", 0, mag, sign_src_dest, 0)

    def mul24(self, a, b, d, hi):
        self.emit(isa.sfpmul24(a, b, ZERO, d, int(bool(hi))))

    def recip_approx(self, c, d):
        self._std("sfparecip", 0, c, d, 0)

    # ---- field manipulation ------------------------------------------------------------------

    def exexp_ex(self, c, d, debias):
        self._std("sfpexexp", 0, c, d, 0 if debias else 1)

    def exexp(self, c, d):
        self.exexp_ex(c, d, True)

    def exman_ex(self, c, d, hidden):
        self._std("sfpexman", 0, c, d, 0 if hidden else 1)

    def setexp_imm(self, c, d, exp):
        self._std("sfpsetexp", exp, c, d, 1)

    def setexp_reg(self, c, d):
        self._std("sfpsetexp", 0, c, d, 0)

    def setman_reg(self, c, d):
        self._std("sfpsetman", 0, c, d, 0)

    def divp2(self, c, d, add):
        self._std("sfpdivp2", add & 0xFF, c, d, 1)

    # ---- integer / bit ops -------------------------------------------------------------------

    def iadd_imm(self, c, d, imm):
        assert -2048 <= imm < 2048
        self._std("sfpiadd", imm, c, d, 5)

    def iadd(self, c, d):
        self._std("sfpiadd", 0, c, d, 4)

    def isub(self, c, d):
        self._std("sfpiadd", 0, c, d, 6)

    def shl(self, c, d, amount):
        self._std("sfpshft", amount, c, d, 5)

    def sar(self, c, d, amount):
        self._std("sfpshft", -amount, c, d, 7)

    def shl_reg(self, c, d):
        self._std("sfpshft", 0, c, d, 0)

    def and_(self, c, d):
        self._std("sfpand", 0, c, d, 0)

    def or_(self, c, d):
        self._std("sfpor", 0, c, d, 0)

    def xor(self, c, d):
        self._std("sfpxor", 0, c, d, 0)

    def not_(self, c, d):
        self._std("sfpnot", 0, c, d, 0)

    def lz(self, c, d):
        self._std("sfplz", 0, c, d, 0)

    def int_to_float(self, c, d):
        self.emit(isa.sfpcast(c, d, 0))

    def twos_to_signmag(self, c, d):
        self.emit(isa.sfpcast(c, d, 3))

    def float_to_int16(self, c, d, signed, trunc):
        self.emit(isa.sfp_stoch_rnd(2 if trunc else 0, 0, ZERO, c, d, 7 if signed else 6))

    def round_bf16_away(self, c, d):
        self.emit(isa.sfp_stoch_rnd(0, 0, ZERO, c, d, 1))

    # ---- min / max ---------------------------------------------------------------------------

    def minmax(self, c, d):
        """d = min(c, d), c = max(c, d) by sign-magnitude total order."""
        self._std("sfpswap", 0, c, d, 1)

    # ---- lane predication --------------------------------------------------------------------

    def enable_all(self):
        self._std("sfpencc", 3, L0, L0, 10)

    def setcc(self, c, cond):
        self._std("sfpsetcc", 0, c, L0, cond)

    def cc_gt(self, c, d):
        assert d < 12, "SFPGT: VD 12..15 select the backdoor load (SFPGT.md)"
        self._std("sfpgt", 0, c, d, 1)

    def cc_le(self, c, d):
        assert d < 12, "SFPLE: VD 12..15 select the backdoor load (SFPLE.md)"
        self._std("sfple", 0, c, d, 1)

    def cc_iadd(self, c, d, imm, cond):
        assert -2048 <= imm < 2048
        m = {CC_LT0: 1, CC_GTE0: 9}[cond]
        self._std("sfpiadd", imm, c, d, m)

    def cc_isub(self, c, d, cond):
        m = {CC_LT0: 2, CC_GTE0: 10}[cond]
        self._std("sfpiadd", 0, c, d, m)

    def cc_exp_ge0(self, c, d):
        self._std("sfpexexp", 0, c, d, 10)

    def pushc(self):
        self._std("sfppushc", 0, L0, L0, 0)

    def popc(self):
        self._std("sfppopc", 0, L0, L0, 0)

    def compc(self):
        self._std("sfpcompc", 0, L0, L0, 0)

    def nop(self):
        self.emit(SFPNOP)

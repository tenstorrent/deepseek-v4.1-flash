# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""SFPU fragments in the style of tt-lab's `tools/sfpu.py`: Python-shaped source on values, with
declared fixed-register entry / exit contracts.

    from ttpy.sfpu.fragment import fragment, sfpload, sfpstore, sfpadd, sfpmad, sfptransp

    def partial_sum(k0, k1):                    # the inputs, by name
        a = sfpmul(sfpload(0, fmt="bf16"), k0)
        ...
        a, b, c, d = sfptransp(a, b, c, d)
        return sfpadd(sfpadd(d, c), sfpadd(b, a))

    prog = fragment(partial_sum, inputs={"k0": 6, "k1": 7}, outputs=(4,))

LRegs have value semantics: a name is rebound, never overwritten; the compiler (`compile`) allocates
LRegs, inserts the copies a contract needs, and the instruction gaps the hardware needs (there is no
`sfpnop`). Program order of loads and stores is kept.

Contracts:
- `inputs={name: lreg}`: values the caller leaves in LRegs (0..7, or caller constants 11..14);
- `outputs=(lreg, ...)` (or `{name: lreg}`): where the returned values must be at the end;
- `constants={lreg: bits}`: caller-loaded constants in LRegs 11..14; `sfploadi` of the same bits
  reads them;
- `preserve=(lreg, ...)`: LRegs the fragment must not write (also when an input there dies);
- `entry_gap=True`: the caller's last instruction may be a pending SFPMAD result, so a first
  instruction the hardware does not stall for gets a gap.

The fragment is the body of an `asm.Program` (no prologue unless constants must be loaded).
"""

from . import ir
from .asm import MODE_BF16, MODE_FP32, MODE_INT32, Program
from .compile import Env, build
from .ir import Graph, V, bits, input, load, output, sfpswap, sfptransp, store  # noqa: F401

FMT = {"fp32": MODE_FP32, "bf16": MODE_BF16, "int32": MODE_INT32}


def ZERO():  # noqa: N802 (the architectural constant register's name)
    return bits(0)


def sfpload(offset, fmt="fp32"):
    return load(FMT[fmt], offset)


def sfpstore(value, offset, fmt="fp32", last=False):
    store(value, FMT[fmt], offset, last)


def sfploadi(b):
    """The raw 32-bit pattern `b` in every lane."""
    return bits(b)


def sfpadd(a, b, negate_b=False):
    return a - b if negate_b else a + b


def sfpmul(a, b):
    return a * b


def sfpmad(a, b, c, negate_product=False):
    """a * b + c (c - a * b with negate_product), one rounding."""
    if negate_product:
        return (-a).mul_add(b, c)
    return a.mul_add(b, c)


def sfpabs(a):
    return a.abs()


def sfpneg(a):
    return -a


def sfpsetsgn(a, sign):
    return a.neg_abs() if sign else a.abs()


def sfprecip(a):
    return a.recip_approx()


def sfpmin(a, b):
    return a.min(b)


def sfpmax(a, b):
    return a.max(b)


def sfpiadd(a, imm):
    """Raw bits + a signed 12-bit immediate (no flags)."""
    return (a.bits() + imm).float()


def sfpsetexp(a, exponent):
    """a with the exponent field set to the low 8 bits of `exponent`."""
    return a.with_exponent_of(exponent.bits())


def sfpshft2(a, mode="rotate"):
    assert mode == "rotate", "sfpshft2: mode='rotate' only"
    return a.rotate()


def fragment(f, inputs=None, outputs=(), constants=None, preserve=(), entry_gap=True, mode=MODE_FP32):
    """Compile `f(**inputs)` into a Program under the given contracts; `f` returns the outputs' values
    (one value, a tuple in `outputs` order, or a dict when `outputs` is a dict)."""
    inputs = dict(inputs or {})
    constants = dict(constants or {})
    p = Program(mode).with_constants(sorted(constants.items()))
    if entry_gap:
        p.last_two_cycle = True

    def body():
        res = f(**{n: input(r) for n, r in inputs.items()})
        if isinstance(outputs, dict):
            for n, r in outputs.items():
                output(res[n], r)
        else:
            vals = res if isinstance(res, (tuple, list)) else (() if res is None else (res,))
            assert len(vals) == len(outputs), "fragment: return one value per output register"
            for v, r in zip(vals, outputs):
                output(v, r)

    g, _ = ir.trace(Graph(mode, False), body)
    regs = [r for r in (0, 1, 2, 3, 4, 5, 6) if r not in preserve]
    build(p, g, Env(regs, preserve=preserve))
    return p

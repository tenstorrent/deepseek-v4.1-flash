# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""ttpy kernel DSL.

Kernels are Python *syntax*, compiled ahead of time by `python -m ttpy.dsl` into C++ on the DSL HAL
(src/dsl/hal.h), built into the DSL firmware. The source is parsed, never executed: the names below exist only
so that a kernel module can be imported (e.g. by host code sharing its constants) and so editors
resolve them. Calling a kernel from Python is an error.
"""


def kernel(**_opts):
    def wrap(fn):
        def refuse(*_a, **_k):
            raise RuntimeError(f"{fn.__name__} is a device kernel: it is compiled ahead of time, not called")

        refuse.__name__ = fn.__name__
        refuse.__doc__ = fn.__doc__
        return refuse

    return wrap


def sfpu(fn=None, **_opts):
    """@sfpu sections: SFPU value code compiled ahead of time by ttpy.sfpu (inert when imported)."""
    return fn if fn is not None else (lambda f: f)


class _Enum:
    def __getattr__(self, name):
        return name


Fmt = FpuOp = DstBlock = Bcast = L1Base = streams = _Enum()


class Args:
    """Base of in-file launch-argument schemas (class X(Args): name: type ...)."""


def Flags(*names):
    return names


def Choice(*names):
    return names


u32 = Words = Buffer = Scratch = int


def cdiv(a, b):
    return -(-a // b)


def stamp(i):
    pass


def clip(total, start, want):
    return 0 if start >= total else min(total - start, want)
# Dst roles (SFPU stream conventions) and the SFPU caller constants
W, A, S1, S2, M, RB, G, B = range(8)
K_A, K_B, K_C = 11, 12, 13
LABS = LRND = LONEF = None


# f32 on BRISC's FPU (kernel code only; host-side stand-ins so a kernel module imports): fused
# multiply-add, FP32 bits <-> f32, and tt-lab's approximations (src/dsl/hal.h)
def fma(a, b, c):
    return a * b + c


def bits(x):
    import struct

    return struct.unpack("<I", struct.pack("<f", x))[0]


def from_bits(u):
    import struct

    return struct.unpack("<f", struct.pack("<I", u))[0]


def rsqrt_approx(x):
    return x ** -0.5


def recip_approx(x):
    return 1.0 / x


def exp_approx(x):
    import math

    return math.exp(x) if x <= 0 else 0.0


# library modules (ttpy/dsl/lib, tlib.py): @tensix functions, the engine declaration, parameter types
def tensix(fn=None, **_opts):
    """@tensix library functions: compiled ahead of time (inert when imported)."""
    return fn if fn is not None else (lambda f: f)


def sfpu_helper(fn):
    """@sfpu_helper SFPU value helpers of library fragments (inlined; inert when imported). Library
    `@sfpu(inputs=..., outputs=...)` fragments use `sfpu` above."""
    return fn


class Engine:
    """Base of a library module's engine declaration (class X(Engine): constants, control, replays, init)."""


Slot = SlotMut = Scratch = Noc = NocAddr = Tensix = Fmt = Stall = Wait = Base = int
f32 = float

# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Run-time scalars: u32 expressions of a fragment's scalar parameters.

An SFPU fragment (`lang`) takes scalar parameters besides its LReg values: Dst offsets, 32-bit
immediates, address modifiers, integer-add immediates. A parameter the caller knows only at run time
is a `Scalar`; arithmetic on it builds an expression (`query + 2`, `(scale >> 16)`), and the compiled
fragment carries it in the instruction field it fills (`Program.fields`). The caller's back end
evaluates the expression where it pushes the instruction (a constant field is part of the word).

Values are u32 (wrapping), like the DSL's and C's `uint32_t`.
"""

M32 = 0xFFFFFFFF

_PREC = {"|": 1, "^": 2, "&": 3, "<<": 4, ">>": 4, "+": 5, "-": 5, "*": 6, "//": 6, "%": 6}


class Scalar:
    """A u32 expression: ("param", name) or (op, a, b) with a / b Scalars or ints."""

    __slots__ = ("op", "a", "b")

    def __init__(self, op, a, b=None):
        self.op, self.a, self.b = op, a, b

    @staticmethod
    def param(name):
        return Scalar("param", name)

    def key(self):
        if self.op == "param":
            return ("param", self.a)
        return (self.op, _key(self.a), _key(self.b))

    def __eq__(self, o):
        return isinstance(o, Scalar) and self.key() == o.key()

    def __hash__(self):
        return hash(self.key())

    def __repr__(self):
        return f"Scalar({self.source()})"

    def params(self):
        """The parameter names this expression reads."""
        if self.op == "param":
            return {self.a}
        out = set()
        for x in (self.a, self.b):
            if isinstance(x, Scalar):
                out |= x.params()
        return out

    def source(self, prec=0):
        """The expression as Python / C source (u32 operators; `//` is printed as `/`)."""
        if self.op == "param":
            return self.a
        p = _PREC[self.op]
        a = self.a.source(p) if isinstance(self.a, Scalar) else str(self.a)
        b = self.b.source(p + 1) if isinstance(self.b, Scalar) else str(self.b)
        s = f"{a} {self.op} {b}"
        return f"({s})" if p < prec else s

    def eval(self, env):
        """The value under `env` ({name: int})."""
        if self.op == "param":
            return env[self.a] & M32
        a = self.a.eval(env) if isinstance(self.a, Scalar) else self.a
        b = self.b.eval(env) if isinstance(self.b, Scalar) else self.b
        return _apply(self.op, a, b)

    def _bin(self, op, o, rev=False):
        if not isinstance(o, (int, Scalar)) or isinstance(o, bool):
            return NotImplemented
        return binop(op, o, self) if rev else binop(op, self, o)

    def __add__(self, o):
        return self._bin("+", o)

    def __radd__(self, o):
        return self._bin("+", o, True)

    def __sub__(self, o):
        return self._bin("-", o)

    def __rsub__(self, o):
        return self._bin("-", o, True)

    def __mul__(self, o):
        return self._bin("*", o)

    def __rmul__(self, o):
        return self._bin("*", o, True)

    def __floordiv__(self, o):
        return self._bin("//", o)

    def __mod__(self, o):
        return self._bin("%", o)

    def __lshift__(self, o):
        return self._bin("<<", o)

    def __rshift__(self, o):
        return self._bin(">>", o)

    def __and__(self, o):
        return self._bin("&", o)

    def __rand__(self, o):
        return self._bin("&", o, True)

    def __or__(self, o):
        return self._bin("|", o)

    def __ror__(self, o):
        return self._bin("|", o, True)

    def __xor__(self, o):
        return self._bin("^", o)


def _key(x):
    return x.key() if isinstance(x, Scalar) else x


def _apply(op, a, b):
    if op == "+":
        r = a + b
    elif op == "-":
        r = a - b
    elif op == "*":
        r = a * b
    elif op == "//":
        r = a // b
    elif op == "%":
        r = a % b
    elif op == "<<":
        r = a << b if b < 32 else 0
    elif op == ">>":
        r = a >> b
    elif op == "&":
        r = a & b
    elif op == "|":
        r = a | b
    elif op == "^":
        r = a ^ b
    else:
        raise ValueError(op)
    return r & M32


def binop(op, a, b):
    """a op b on ints (folded, u32) or Scalars (an expression; exact identities folded)."""
    if isinstance(a, int) and isinstance(b, int):
        return _apply(op, a & M32, b & M32)
    if op in ("+", "-", "<<", ">>", "|", "^") and b == 0:
        return a
    if op == "+" and a == 0:
        return b
    if op == "*" and (a == 1 or b == 1):
        return b if a == 1 else a
    return Scalar(op, a, b)


def is_scalar(x):
    return isinstance(x, Scalar)

# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The run-time API: SFPU programs for a host's op calls, compiled on first use and cached.

This is ttpy's one sanctioned run-time compile: unary /
binary op chains are combinatorial, so a program is selected per (chain, parameters) on its first
call and kept. A request goes through `select` (a template variant per op, its parameter slots filled
in, chains linked); the template itself is compiled the first time any request needs it
(`precompiled.find`). Requests are cached by their exact parameter values (-0.0 and 0.0, 1 and 1.0
and True are different keys): a hit costs one key and a dict lookup and returns the same tuples.

Every function returns `(prologue, body)`: tuples of 32-bit instruction words.

Parameters are sequences of (name, value) pairs (any order); values are None, bool, int, float, str
or a tuple / list of numbers.
"""

import struct
import threading

from . import select as _select
from .asm import SfpuError, OutOfLRegs, Rejected, Unknown  # noqa: F401 (re-exported)
from .params import Params

CACHE_LIMIT = 8192  # above this many distinct requests the cache starts over (per-call seeds)

_lock = threading.Lock()
_cache = {}
_stats = {"hits": 0, "table": 0, "patched": 0, "linked": 0, "built": 0}
_built_keys = []


class NotImplementedProgram(SfpuError, NotImplementedError):
    """A request ttnn-regen does not implement (a `Rejected` whose message starts with
    "ttnn-regen:")."""


def _kv(v):
    if v is None:
        return None
    t = type(v)
    if t is bool:
        return ("b", v)
    if t is int:
        return ("i", v)
    if t is float:
        return ("f", struct.pack("<d", v))
    if t is str:
        return ("s", v)
    if isinstance(v, (tuple, list)):
        return ("t", tuple(struct.pack("<d", float(x)) for x in v))
    if isinstance(v, bool):
        return ("b", bool(v))
    if isinstance(v, int):
        return ("i", int(v))
    if isinstance(v, float):
        return ("f", struct.pack("<d", float(v)))
    raise TypeError(f"SFPU program parameter of type {type(v).__name__}")


def _pkey(params):
    return tuple((k, _kv(v)) for k, v in params)


def _norm(v):
    """A parameter value as the selection sees it (numpy scalars and the like as Python numbers)."""
    if v is None or type(v) in (bool, int, float, str):
        return v
    if isinstance(v, bool):
        return bool(v)
    if isinstance(v, int):
        return int(v)
    if isinstance(v, float):
        return float(v)
    if isinstance(v, (tuple, list)):
        return tuple(float(x) for x in v)
    raise TypeError(f"SFPU program parameter of type {type(v).__name__}")


def _params(params):
    return Params(tuple((k, _norm(v)) for k, v in params))


def _cached(key, make):
    r = _cache.get(key)
    if r is not None:
        _stats["hits"] += 1
        return r
    with _lock:
        r = _cache.get(key)
        if r is not None:
            _stats["hits"] += 1
            return r
        try:
            sel = make()
        except Rejected as e:
            if e.msg.startswith("ttnn-regen:"):
                raise NotImplementedProgram(e.msg) from None
            raise
        _stats[sel.source] += 1
        if sel.source == _select.BUILT and len(_built_keys) < 4096:
            _built_keys.append(repr(key))
        r = (sel.prologue, sel.body)
        if len(_cache) >= CACHE_LIMIT:
            _cache.clear()
        _cache[key] = r
        return r


def unary(items, mode, round_bf16, unsigned=False):
    """The eltwise unary kernel's program for a chain of (op name, params) items."""
    key = ("u", mode, bool(round_bf16), bool(unsigned), tuple((n, _pkey(ps)) for n, ps in items))
    return _cached(key, lambda: _select.unary([(n, _params(ps)) for n, ps in items], mode, bool(round_bf16),
                                              bool(unsigned)))


def narrow(name, params):
    """A unary op's program for 16 / 8-bit unsigned tiles (run by the binary kernel)."""
    key = ("n", name, _pkey(params))
    return _cached(key, lambda: _select.narrow(name, _params(params)))


def binary(name, n_operands, params=(), ftz=True):
    """The binary kernel's PROGRAM op `name` for n operands."""
    key = ("b", n_operands, bool(ftz), name, _pkey(params))
    return _cached(key, lambda: _select.binary(name, n_operands, _params(params), bool(ftz)))


def _program_req(req):
    """(kind, name, n, Params, ftz) of a program request ("binary", name, n, params, ftz) /
    ("narrow", name, params)."""
    if req[0] == "narrow":
        return "narrow", req[1], 1, _params(req[2]), False
    return "binary", req[1], req[2], _params(req[3]), bool(req[4])


def binary_request(name, n_operands, params=(), ftz=True):
    """Binary-family program `name` for the eltwise kernel, as a request for `eltwise`: its variant is
    selected now (an unknown program or rejected parameters raise here, as `binary` would)."""
    req = ("binary", name, n_operands, tuple(params), bool(ftz))
    key = ("bq",) + req[1:3] + (_pkey(params), req[4])
    if key not in _cache:
        from .binary import eltwise as _e
        kind, nm, n, ps, f = _program_req(req)
        try:
            _e.program_request(kind, nm, n, ps, f)
        except Rejected as e:
            if e.msg.startswith("ttnn-regen:"):
                raise NotImplementedProgram(e.msg) from None
            raise
        _cache[key] = True
    return req


def narrow_request(name, params):
    """A unary op's program for 16 / 8-bit unsigned data on the eltwise kernel, as a request for
    `eltwise` (selected now)."""
    req = ("narrow", name, tuple(params))
    key = ("nq", name, _pkey(params))
    if key not in _cache:
        from .binary import eltwise as _e
        kind, nm, n, ps, f = _program_req(req)
        try:
            _e.program_request(kind, nm, n, ps, f)
        except Rejected as e:
            if e.msg.startswith("ttnn-regen:"):
                raise NotImplementedProgram(e.msg) from None
            raise
        _cache[key] = True
    return req


def eltwise(op, kind, out, act=0, n=2, conv=(0, 0, 0), pre_act=(0, 0, 0), where_float=False, fpu=None, param0=0,
            param1=0, program=None):
    """The eltwise kernel's program (prologue, body): op `op` (eltwise.py's op codes) of compute kind
    `kind` with output format `out` (an Fmt wire code), fused activation `act`, n operands with their input
    conversions and pre-activations, the op's 32-bit parameters; `fpu`: None, or the SFPU pass after the
    FPU op (True: negating); `program`: a request (`binary_request` / `narrow_request`) for op PROGRAM."""
    preq = None if program is None else (program[0], program[1], program[2], _pkey(program[3]), program[4]) \
        if program[0] == "binary" else ("narrow", program[1], _pkey(program[2]))
    key = ("e", op, kind, out, act, n, tuple(conv), tuple(pre_act), bool(where_float), fpu, param0 & 0xFFFFFFFF,
           param1 & 0xFFFFFFFF, preq)

    def make():
        from .binary import eltwise as _e
        prog, slots, f = None, (), True
        if program is not None:
            kind_, nm, n_, ps, f = _program_req(program)
            prog, slots = _e.program_request(kind_, nm, n_, ps, f)
        spec = _e.Spec(op, kind, out, act, n, tuple(conv), tuple(pre_act), where_float, prog, f, fpu)
        pro, body = _e.program(spec, param0, param1, slots)
        return _select.Selected(pro, body, _select.PATCHED)

    return _cached(key, make)


def rng_fill(bf16, k1, lowb, scaleb, lo, hi):
    """The rand fill program for these values (the template's prologue with the values filled in)."""
    return _select.rng_fill(bool(bf16), k1 & 0xFFFFFFFF, lowb & 0xFFFFFFFF, scaleb & 0xFFFFFFFF,
                            lo & 0xFFFFFFFF, hi & 0xFFFFFFFF)


def stats():
    """Selection counters: {"hits", "table", "patched", "linked", "built": n, "built_keys": [...],
    "templates": n}. "built" counts programs the builder made for a request (a chain whose ops need
    more constants than linking can place); "templates" the templates compiled so far."""
    from . import precompiled
    d = dict(_stats)
    d["built_keys"] = list(_built_keys)
    d["templates"] = precompiled.compiled
    return d


def unary_ops():
    """The unary op catalogue: (name, dtype flags: 1 float, 2 int32, 4 uint32) of every op with an
    SFPU program."""
    from .unary import all_ops
    return [(d.name, d.dtypes) for d in all_ops()]


def clear():
    """Forget every cached request (tests)."""
    with _lock:
        _cache.clear()

# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Templates: every program whose words do not depend on a per-call value, keyed by
(kind, name, variant params, mode, round, unsigned, operand count, ftz).

The catalogue is ttpy's own: every unary op x its variants x the Dst modes of its data types
(`UnaryDef.variants`, `modes`), the narrow-unsigned programs of the ops that take uint32, every
binary-kernel program x its variants (`binary.catalogue`), the rand fill. Parametric programs are
templates: their per-call values are parameter slots (patch sites).

A template is compiled the first time it is asked for and kept for the life of the process (the run
time's one sanctioned compile). A catalogue combination
whose build is rejected has no entry, as do keys outside the catalogue.
"""

import threading

from .asm import MODE_FP32, MODE_INT32, SfpuError

UNARY, NARROW, BINARY, RNG = "Unary", "Narrow", "Binary", "Rng"
KIND_ORDER = {UNARY: 0, NARROW: 1, BINARY: 2, RNG: 3}


class Entry:
    """One template: its words and patch sites (shared; never modified)."""

    __slots__ = ("key", "prologue", "body", "patches")

    def __init__(self, key, prologue, body, patches):
        self.key = key
        self.prologue = tuple(prologue)
        self.body = tuple(body)
        self.patches = tuple(patches)


_lock = threading.RLock()
_cache = {}
_keys = None
compiled = 0  # templates compiled so far (statistics)


def catalogue_keys():
    """Every catalogue key, as a dict key -> builder (no build happens here)."""
    global _keys
    if _keys is not None:
        return _keys
    from . import binary, rng, unary
    keys = {}
    for d in unary.all_ops():
        for v in d.variants:
            for mode, round_, uns in d.modes():
                keys[(UNARY, d.name, v, mode, round_, uns, 0, False)] = (
                    lambda name=d.name, v=v, mode=mode, r=round_, u=uns:
                    unary.program_template([(name, unary.variant_params(v), 0)], mode, r, u))
            if d.dtypes & unary.DT_U:
                keys[(NARROW, d.name, v, MODE_INT32, False, True, 0, False)] = (
                    lambda name=d.name, v=v: unary.narrow_template(name, unary.variant_params(v)))
    for d in binary.catalogue():
        for v in d.variants:
            keys[(BINARY, d.name, v, MODE_FP32, False, False, d.n, d.ftz)] = (
                lambda d=d, v=v: binary.template(d.name, d.n, unary.variant_params(v), d.ftz))
    for bf16 in (False, True):
        keys[(RNG, "fill", "bf16=true" if bf16 else "bf16=false", MODE_FP32, False, False, 0, False)] = (
            lambda bf16=bf16: rng.fill(bf16))
    _keys = keys
    return keys


def find(key):
    """The entry with this key (compiled on first use), or None."""
    e = _cache.get(key, _MISSING)
    if e is not _MISSING:
        return e
    with _lock:
        e = _cache.get(key, _MISSING)
        if e is not _MISSING:
            return e
        builder = catalogue_keys().get(key)
        e = None
        if builder is not None:
            try:
                p = builder()
            except SfpuError:
                p = None
            if p is not None:
                global compiled
                compiled += 1
                e = Entry(key, p.prologue, p.body, p.patches)
        _cache[key] = e
        return e


_MISSING = object()


def unary(name, mode, round_, unsigned):
    return unary_variant(name, "", mode, round_, unsigned)


def unary_variant(name, params, mode, round_, unsigned):
    """The unary-kernel template of an op's variant `params` (`k=v,...`)."""
    return find((UNARY, name, params, mode, bool(round_), bool(unsigned), 0, False))


def narrow(name):
    return narrow_variant(name, "")


def narrow_variant(name, params):
    return find((NARROW, name, params, MODE_INT32, False, True, 0, False))


def rng(bf16):
    e = find((RNG, "fill", "bf16=true" if bf16 else "bf16=false", MODE_FP32, False, False, 0, False))
    assert e is not None, "rng fill template"
    return e


def binary(name, n, params, ftz):
    return find((BINARY, name, params, MODE_FP32, False, False, n, bool(ftz)))


def sort_key(key):
    """The table order (kind, name, params, mode, round, unsigned, n, ftz)."""
    return (KIND_ORDER[key[0]],) + tuple(key[1:])


def all_entries():
    """Every catalogue entry, compiled (sorted by key), and the rejected keys."""
    out, rejected = [], []
    for key in sorted(catalogue_keys(), key=sort_key):
        e = find(key)
        if e is None:
            rejected.append(key)
        else:
            out.append(e)
    return out, rejected

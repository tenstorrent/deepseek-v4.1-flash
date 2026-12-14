# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Op parameters: named values sorted by name (the host's `params` dicts).

Values are Python objects: `float`, `int`, `bool`, `None`, `str`, or a tuple / list of numbers.
"""


class Params:
    __slots__ = ("items",)

    def __init__(self, items=()):
        # [(name, value)] sorted by name (a later duplicate is kept after the earlier one, a
        # stable sort)
        self.items = sorted(items, key=lambda kv: kv[0])

    @staticmethod
    def of(mapping_or_pairs):
        if isinstance(mapping_or_pairs, Params):
            return mapping_or_pairs
        if isinstance(mapping_or_pairs, dict):
            return Params(mapping_or_pairs.items())
        return Params(tuple((k, v) for k, v in mapping_or_pairs))

    def with_(self, name, v):
        return Params(self.items + [(name, v)])

    def get(self, name, missing=None):
        for k, v in self.items:
            if k == name:
                return v
        return missing

    def has(self, name):
        return any(k == name for k, _ in self.items)

    def f(self, name):
        """A numeric parameter as a float (ints and bools converted); raises when missing."""
        v = self.opt_f(name)
        if v is None:
            raise KeyError(f"missing numeric parameter {name}")
        return v

    def opt_f(self, name):
        """A numeric parameter, None when absent or None."""
        v = self.get(name)
        if isinstance(v, bool):
            return float(v)
        if isinstance(v, (int, float)):
            return float(v)
        return None

    def f_or(self, name, default):
        return default if not self.has(name) else self.f(name)

    def i(self, name):
        v = self.get(name)
        if isinstance(v, bool) or v is None or isinstance(v, (str, tuple, list)):
            raise KeyError(f"missing integer parameter {name}")
        if isinstance(v, float):
            return _trunc_i64(v)
        return int(v)

    def b(self, name):
        if not self.has(name):
            return False
        v = self.get(name)
        if v is None:
            return False
        if isinstance(v, bool):
            return v
        if isinstance(v, (int, float)):
            return v != 0
        raise TypeError(f"parameter {name} is not a bool")

    def s(self, name):
        v = self.get(name)
        return v if isinstance(v, str) else None

    def t(self, name):
        v = self.get(name)
        if isinstance(v, (tuple, list)):
            return tuple(float(x) for x in v)
        raise KeyError(f"missing tuple parameter {name}")


def _trunc_i64(v):
    """Rust's saturating `f64 as i64`."""
    if v != v:
        return 0
    if v >= 9.223372036854775807e18:
        return (1 << 63) - 1
    if v <= -9.223372036854775808e18:
        return -(1 << 63)
    return int(v)

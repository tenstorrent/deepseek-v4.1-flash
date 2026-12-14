# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The typed kernel IR: the stable middle layer between the front end (front.py, Python syntax) and
the C backend (c.py). The hazard checks (check.py) run on this IR, so they do not depend on the
backend.

A node is `N(kind, at, **fields)`; expressions also carry `ty` (DSL type, None when unknown) and
`var` (member-varying: the value may differ between the cores of a group). Variables are resolved
to *bindings* (`name#id`), so shadowing and helper inlining need no renaming downstream.

Expression kinds and fields:
    lit(value)                 integer / bool / None literal
    enum(enum, member)         Fmt.Bf16, DstBlock.B3, ...
    var(b)                     a binding (b.name, b.id, b.ty)
    param(name)                a helper parameter / static-loop item (substituted at each use)
    const(name, value)         module constant
    lreg(name)                 SFPU constant register name
    res(name)                  launch resource: noc, l1, tensix, txn
    arg(base, field, kind)     launch-argument field (kind u32 / u32[n] / buffer / words)
    field(base, name, usize)   struct field
    index(base, idx)           subscript
    bin(op, a, b) cmp(op, a, b) not(a) boolop(op, vals) ifx(c, a, b) tuple(elts) array(elts)
    lambda(params, body)
    call(fn, recv, args, consumes)   method (recv not None) or function; args = [(mode, x)] with
                               modes v / mut / ref / noc_mut / noc (hal.py); `consumes`: the method
                               takes its receiver by value
    slots(region, n, size)     n slots of `size` bytes from an L1 region
    split(txns)                the four transaction ids
    builtin(name, args)        min / max / cdiv / int / len
    struct(name, fields)       struct literal
    ring(txns, slots) runner() local_ram(n) stream(name)
    group_new(recv, ret, rounds, round_bytes, max_members, args)   core-group mailbox
    exchange(group, txn, src, round, record)   publish this member's record of a round, wait for all
    hcall(name, args)          helper call (inlined)

Statement kinds:
    args(b, struct)  let(bs, pat, x)  assign(target, x, op)  eval(x)  check(x)  return(x)
    if(cond, then, orelse, elif_)  for(b, lo, hi, body, loop)  while(cond, body)  break  continue
    helper(name, params, body, ret)  static(names, items, body)
Module: N("module", consts, kernel) with kernel = N("kernel", name, args_struct, args_file, body,
writes_args).
"""

LINEAR = {"Txn", "Pending", "Queue", "QueueFpu16", "Drained", "DrainedFpu16"}
BORROWERS = {"Pending", "Queue", "QueueFpu16"}


class At:
    __slots__ = ("line", "col", "end_line", "end_col")

    def __init__(self, node):
        self.line = getattr(node, "lineno", 0)
        self.col = getattr(node, "col_offset", 0)
        self.end_line = getattr(node, "end_lineno", self.line)
        self.end_col = getattr(node, "end_col_offset", None)


class Line:
    """An AST-like position of a whole source line (nodes built without one: a fragment's instructions)."""

    def __init__(self, line):
        self.lineno = self.end_lineno = line
        self.col_offset = 0
        self.end_col_offset = None


class Binding:
    _n = 0

    def __init__(self, name, ty, var, line):
        Binding._n += 1
        self.id = Binding._n
        self.name, self.ty, self.var, self.line = name, ty, var, line

    def __repr__(self):
        return f"{self.name}#{self.id}"


class N:
    def __init__(self, kind, at, ty=None, var=False, **kw):
        self.kind, self.at, self.ty, self.var = kind, at, ty, var
        self.__dict__.update(kw)

    def __repr__(self):
        fs = ", ".join(f"{k}={v!r}" for k, v in self.__dict__.items() if k not in ("kind", "at"))
        return f"{self.kind}({fs})"

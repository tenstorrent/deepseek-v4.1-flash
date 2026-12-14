# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Front end of descriptor tables; mixed into front.Front.

    d = k.l1.table(a.desc, a.desc_words)     # the words of a DRAM buffer, read into L1 scratch once
    n = d[0]                                 # word i (a u32; bounds-checked L1 load)
    b = d.buffer(d[k + 14])                  # the buffer descriptor at word i (a Buffer: b[page], ...)

A table is for op descriptors larger than the launch arguments (a variable number of tensors, maps, a
tile plan): the host writes them to a DRAM buffer, the kernel reads it into a slot of its scratch (in
pieces of at most 16 KiB, waited for), and the slot becomes the table: nothing can name it after, so the
words stay unchanged for the rest of the launch (the slot is consumed by `Table::over`, a `v:Slot`
argument the inference orders like a write of it).
"""

import ast

from .front import DslError
from .ir import At, N

NOC_PIECE = 16384  # bytes per NOC read of the table


def lit(at, v, ty="u32"):
    return N("lit", at, ty=ty, value=v)


def binop(at, op, a, b):
    return N("bin", at, ty="u32", var=a.var or b.var, op=op, a=a, b=b)


def call(at, fn, recv, args, ty=None):
    return N("call", at, ty=ty, fn=fn, recv=recv, args=args, consumes=False, var=False)


class FrontDM:
    table_n = 0

    def l1_table(self, node):
        """k.l1.table(buffer, words): a table of `words` u32 words read from page 0 of `buffer`."""
        if getattr(self, "l1_region", None) is None:
            raise DslError(f"{self.kname}.l1: the launch arguments need a Scratch field (and `a = {self.kname}.args` first)", node)
        if len(node.args) != 2 or node.keywords:
            raise DslError("k.l1.table(buffer, words): the words of a DRAM buffer, read into L1 once", node)
        buf, words = (self.expr(a) for a in node.args)
        if buf.ty != "Buffer":
            raise DslError(f"k.l1.table: the table's source is a Buffer launch argument, not a {buf.ty}", node.args[0])
        self.check_ty("u32", words, node.args[1], "k.l1.table")
        return N("table_new", At(node), ty="TableNew", buf=buf, words=words, var=buf.var or words.var)

    def table_let(self, t, x, st):
        """name = k.l1.table(...): the slot (a hidden name), its reads (pieces of NOC_PIECE bytes), the table."""
        if not isinstance(t, ast.Name):
            raise DslError("a table is bound to a name: d = k.l1.table(buffer, words)", t)
        if self.lookup(t.id) is not None:
            raise DslError(f"{t.id} is already defined: a table is bound once", t)
        if len(self.scopes) != self.top_depth or self.helper_ctx:
            raise DslError("k.l1.table: at the kernel's top level (its slot is part of the L1 layout)", st)
        at = At(st)
        self.table_n += 1  # (an instance counter: the generated names do not depend on earlier compiles)
        tag = self.table_n
        nbytes = binop(at, "*", x.words, lit(at, 4))
        sb = self.declare(f"__table{tag}", "Slot", x.var, st.lineno)
        take = N("call", at, ty="Slot", fn="take", recv=N("var", at, ty="Region", b=self.l1_region),
                 args=[("v", binop(at, "*", binop(at, "/", binop(at, "+", nbytes, lit(at, 63)), lit(at, 64)),
                                   lit(at, 64)))], consumes=False, var=x.var)
        take.tiles, take.static_size, take.when, take.pre = None, None, None, []
        out = [N("let", at, bs=[sb], pat="one", x=take)]
        # for c in range(cdiv(nbytes, NOC_PIECE)): read piece c (each waited before the next: setup only)
        self.scopes.append({})
        cb = self.declare(f"__tc{tag}", "u32", x.var, st.lineno)
        self.scopes.pop()
        cv = N("var", at, ty="u32", b=cb)
        off = binop(at, "*", cv, lit(at, NOC_PIECE))
        left = binop(at, "-", nbytes, off)
        ln = N("builtin", at, ty="u32", var=True, name="min", args=[left, lit(at, NOC_PIECE)])
        rng = N("srange", at, ty="Slot", var=True, slot=N("var", at, ty="Slot", b=sb), off=off, n=ln, cap=None,
                lo=None, hi=None)
        src = call(at, "offset", call(at, "locate", x.buf, [("v", lit(at, 0))], "NocAddr"), [("v", off)], "NocAddr")
        src.consumes = True
        read = N("eval", at, x=N("noc", at, op="read_range", args=[("noc_mut", None), ("mut", rng), ("v", off), ("v", src),
                                                                    ("v", ln)], prefetch=False, var=True))
        hi = N("builtin", at, ty="u32", var=x.var, name="cdiv", args=[nbytes, lit(at, NOC_PIECE)])
        out.append(N("for", at, b=cb, lo=lit(at, 0), hi=hi, body=[read], loop="range", count=None, group=None))
        tb = self.declare(t.id, "Table", x.var, st.lineno)
        over = N("call", at, ty="Table", fn="Table.over", recv=None,
                 args=[("v", N("var", at, ty="Slot", b=sb)), ("v", x.words)], consumes=False, var=x.var)
        out.append(N("let", at, bs=[tb], pat="one", x=over))
        return out

    def table_index(self, b, node):
        """d[i]: word i of a table."""
        if isinstance(node.slice, (ast.Slice, ast.Tuple)):
            raise DslError("a table's word is d[i] (one u32 index)", node)
        i = self.expr(node.slice)
        if i.ty not in ("u32", None):
            raise DslError(f"a table index is a u32, not a {i.ty}", node.slice)
        x = call(At(node), "get", b, [("v", i)], "u32")
        x.var = b.var or i.var
        return x

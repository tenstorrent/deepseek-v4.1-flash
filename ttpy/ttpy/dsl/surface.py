# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The typed surface: in-file launch-argument schemas with typed fields, the compiler-assigned L1
layout, tile views over tensors and L1 slots, Dst roles, and the stream catalog. Mixed into the front
end (front.Front); most constructs lower to IR the later passes already know.

    class NormArgs(Args):                       # one source for the device reader, the C++ writer,
        flags: Flags("rms", "res", ...)         #   the Python twin (generated)
        in_fmt: Fmt                             # a format code on the wire, a checked Fmt in the kernel
        op: Choice("add", "sub")                # a small enum: a.op == "add"
        wt: u32
        sync: u32[2]
        peers: Words
        l1: Scratch                             # the L1 scratch region (address, bytes): k.l1
        input: Buffer

    x = k.l1.tiles(n, a.in_fmt)                 # n tiles of a format (64-byte aligned, declaration order)
    r = k.l1.tiles(n, a.res_fmt, when=f.res)    # absent (0 bytes) unless f.res; used only under `if f.res`
    stage = k.l1.bytes(4096)
    X = a.input.tiles(a.wt)                     # tile view of a tensor, rows of a.wt tiles: X[u, j], X[u, j0:j1]
    k.noc.read(X[u, j0:j0 + n], x)              # n tiles into x (read_pieces), no lambdas, no byte offsets
    unpack(x[kk], W)                            # a tile of the slot (its format), into the Dst role W
    s = k.stream(streams.NORM_SUMSQ(rms=True, res=f.res, edge=False))   # by parameters, not bit indices
"""

import ast

from .front import DslError
from .ir import At, N

# Dst roles of the SFPU streams: 32-bit Dst in eight 64-row blocks
DST_ROLES = {"W": 0, "A": 1, "S1": 2, "S2": 3, "M": 4, "RB": 5, "G": 6, "B": 7}
FMT_CODES = {"Bf16": 0, "Fp32": 1, "Int32": 2, "Bfp8": 3, "Bfp4": 4, "Uint16": 5, "Uint8": 6}  # Fmt wire codes
# the formats a plain `Fmt` field accepts (the runtime's `fmt`); `Fmt("Bf16", "Int32", ...)` lists its own
DEFAULT_FMTS = ("Bf16", "Fp32", "Bfp8")


def lit(at, v, ty="u32"):
    return N("lit", at, ty=ty, value=v)


def binop(at, op, a, b):
    return N("bin", at, ty="u32", var=a.var or b.var, op=op, a=a, b=b)


def call(at, fn, recv, args, ty=None, var=False):
    return N("call", at, ty=ty, fn=fn, recv=recv, args=args, consumes=False, var=var)


def align64(at, x):
    return binop(at, "*", binop(at, "/", binop(at, "+", x, lit(at, 63)), lit(at, 64)), lit(at, 64))


class Surface:
    # ---- launch-argument classes ----
    def args_class(self, node):
        """class X(Args): fields in wire order -> self.arg_classes[name] = (fields, consts, args text)."""
        fields, consts = [], []
        for st in node.body:
            if isinstance(st, ast.Expr) and isinstance(st.value, ast.Constant):
                continue
            if not (isinstance(st, ast.AnnAssign) and isinstance(st.target, ast.Name) and st.value is None):
                raise DslError("launch-argument fields: `name: type` (u32, u32[N], Fmt, Flags(...), Choice(...), "
                               "Words, Buffer, Scratch)", st)
            name, t = st.target.id, st.annotation
            if isinstance(t, ast.Name) and t.id in ("u32", "Fmt", "Words", "Buffer", "Scratch"):
                fields.append((name, t.id, None, None))
            elif isinstance(t, ast.Subscript) and getattr(t.value, "id", None) == "u32":
                n = self.const_eval(t.slice)
                if n is None:
                    raise DslError("u32[N]: N is a compile-time constant", t)
                fields.append((name, "u32", n, None))
            elif isinstance(t, ast.Call) and getattr(t.func, "id", None) == "Fmt":
                names = [a.value for a in t.args if isinstance(a, ast.Constant) and isinstance(a.value, str)]
                if len(names) != len(t.args) or not names or len(set(names)) != len(names) or t.keywords:
                    raise DslError("Fmt(\"Bf16\", ...): the formats this field accepts (distinct names)", t)
                for nm in names:
                    if nm not in FMT_CODES:
                        raise DslError(f"Fmt: no format {nm!r} ({', '.join(FMT_CODES)})", t)
                fields.append((name, "Fmt", None, names))
            elif isinstance(t, ast.Call) and getattr(t.func, "id", None) in ("Flags", "Choice"):
                names = [a.value for a in t.args if isinstance(a, ast.Constant) and isinstance(a.value, str)]
                if len(names) != len(t.args) or len(set(names)) != len(names) or not names:
                    raise DslError(f"{t.func.id}(\"name\", ...): distinct string names", t)
                if t.func.id == "Flags" and len(names) > 32:
                    raise DslError("Flags: at most 32", t)
                fields.append((name, t.func.id, None, names))
                for i, nm in enumerate(names):
                    consts.append((f"{name}_{nm}".upper(), (1 << i) if t.func.id == "Flags" else i))
            else:
                raise DslError("field type: u32, u32[N], Fmt, Flags(...), Choice(...), Words, Buffer, Scratch", t)
        if not fields:
            raise DslError("a launch-argument class needs fields", node)
        lines = [f"# Generated from {self.path} (class {node.name}) by ttpy.dsl. Do not edit."]
        for c, v in consts:
            lines.append(f"const {c} {v}")
        lines.append(f"kernel {node.name}")
        for name, kind, n, _ in fields:
            if kind == "Scratch":
                lines += [f"  u32 {name}", f"  u32 {name}_bytes"]
            elif kind == "Words":
                lines.append(f"  words {name}")
            elif kind == "Buffer":
                lines.append(f"  buffer {name}")
            else:
                lines.append(f"  u32 {name}" + (f"[{n}]" if n else ""))
        lines.append("end")
        self.arg_classes[node.name] = (fields, consts, "\n".join(lines) + "\n")

    def use_args_class(self, name, node):
        if name not in self.arg_classes:
            raise DslError(f"no launch-argument class {name} in this file", node)
        fields, consts, text = self.arg_classes[name]
        self.args_struct = name
        self.args_text = text
        self.schema = {}
        self.argtypes = {}
        for fname, kind, n, names in fields:
            if kind == "Scratch":
                self.schema[fname] = ("u32", None)
                self.schema[fname + "_bytes"] = ("u32", None)
                self.scratch_field = fname
            elif kind == "Words":
                self.schema[fname] = ("words", None)
            elif kind == "Buffer":
                self.schema[fname] = ("buffer", None)
            else:
                self.schema[fname] = ("u32", n)
            self.argtypes[fname] = (kind, names)

    def typed_arg(self, b, node):
        """a.<field> for typed fields (None: plain)."""
        kind, names = self.argtypes.get(node.attr, (None, None))
        if kind == "Fmt":
            fb = self.fmt_bindings.get(node.attr)
            return N("var", At(node), ty="Fmt", var=False, b=fb)
        if kind == "Flags":
            return N("flagset", At(node), ty="Flags", field=node.attr, names=names, base=b)
        if kind == "Choice":
            raw = N("arg", At(node), ty="u32", var=node.attr in self.varying, base=b, field=node.attr, akind="u32", count=None)
            raw.choice = names
            return raw
        if kind == "Scratch":
            raise DslError(f"{node.attr} is the L1 scratch region: use {self.kname}.l1", node)
        return None

    def args_prologue(self, st, b):
        """Statements after `a = k.args`: checked formats; the scratch region."""
        out = []
        self.fmt_bindings = {}
        av = N("var", At(st), ty="Args", b=b)
        for fname, (kind, _) in self.argtypes.items():
            if kind == "Fmt":
                fb = self.declare(f"__fmt_{fname}", "Fmt", False, st.lineno)
                self.fmt_bindings[fname] = fb
                raw = N("arg", At(st), ty="u32", var=False, base=av, field=fname, akind="u32", count=None)
                names = self.argtypes[fname][1]
                if names is None or tuple(names) == DEFAULT_FMTS:
                    conv = call(At(st), "fmt", None, [("v", raw)], "Fmt")
                else:
                    mask = sum(1 << FMT_CODES[nm] for nm in names)  # checked at entry: a code outside the list fails
                    conv = call(At(st), "fmt_in", None, [("v", raw), ("v", lit(At(st), mask))], "Fmt")
                out.append(N("let", At(st), bs=[fb], pat="one", x=conv))
        if getattr(self, "scratch_field", None):
            f = self.scratch_field
            rb = self.declare("__l1", "Region", False, st.lineno)
            addr = N("arg", At(st), ty="u32", base=av, field=f, akind="u32", count=None)
            size = N("arg", At(st), ty="u32", base=av, field=f + "_bytes", akind="u32", count=None)
            region = call(At(st), "scratch", N("res", At(st), ty="L1Claim", name="l1"), [("v", addr), ("v", size)], "Region")
            out.append(N("let", At(st), bs=[rb], pat="one",
                         x=call(At(st), "align", region, [("v", lit(At(st), 64))], "Region")))
            self.l1_region = rb
        return out

    def flag_attr(self, fs, node):
        if node.attr not in fs.names:
            raise DslError(f"{fs.field} has no flag {node.attr!r} ({', '.join(fs.names)})", node)
        bit = 1 << fs.names.index(node.attr)
        raw = N("arg", At(node), ty="u32", var=fs.field in self.varying, base=fs.base, field=fs.field, akind="u32", count=None)
        return N("cmp", At(node), ty="bool", var=raw.var, op="!=", a=binop(At(node), "&", raw, lit(At(node), bit)),
                 b=lit(At(node), 0))

    def choice_compare(self, node):
        """a.op == "add": a Choice field against one of its names."""
        if len(node.ops) != 1 or type(node.ops[0]) not in (ast.Eq, ast.NotEq):
            return None
        left, right = node.left, node.comparators[0]
        if isinstance(left, ast.Constant) and isinstance(left.value, str):
            left, right = right, left
        if not (isinstance(right, ast.Constant) and isinstance(right.value, str)):
            return None
        x = self.expr(left)
        names = getattr(x, "choice", None)
        if names is None:
            raise DslError("a string compares only with a Choice launch argument", node)
        if right.value not in names:
            raise DslError(f"{right.value!r} is not one of {', '.join(names)}", right)
        op = "==" if isinstance(node.ops[0], ast.Eq) else "!="
        return N("cmp", At(node), ty="bool", var=x.var, op=op, a=x, b=lit(At(node), names.index(right.value)))

    # ---- L1 layout ----
    def l1_alloc(self, name, node):
        """k.l1.tile(fmt) / tiles(n, fmt) / bytes(n) / slots(n, size), when=cond, align=bytes."""
        if getattr(self, "l1_region", None) is None:
            raise DslError(f"{self.kname}.l1: the launch arguments need a Scratch field (and `a = {self.kname}.args` first)", node)
        kw = {k.arg: k.value for k in node.keywords}
        for k in kw:
            if k not in ("when", "align"):
                raise DslError(f"{name}: keywords when=<condition>, align=<bytes>", kw[k])
        at = At(node)
        args = [self.expr(a) for a in node.args]
        fmt = count = None
        if name == "tile" and len(args) == 1:
            fmt, count = args[0], lit(at, 1)
        elif name == "tiles" and len(args) == 2:
            count, fmt = args
        elif name == "bytes" and len(args) == 1:
            size = args[0]
        else:
            raise DslError("k.l1.tile(fmt), tiles(n, fmt), bytes(n)", node)
        if fmt is not None:
            self.check_ty("Fmt", fmt, node, f"l1.{name}")
            size = binop(at, "*", count, call(at, "tile_bytes", fmt, [], "u32"))
        size = align64(at, size)
        when = None
        if "when" in kw and self.static_eval(kw["when"]) is not True:  # statically true: always present
            when = self.expr(kw["when"])
            size = N("ifx", at, ty="u32", var=when.var, c=when, a=size, b=lit(at, 0))
        pre = []
        if "align" in kw:
            al = self.const_eval(kw["align"])
            if al is None or al & (al - 1) or al < 64:
                raise DslError("align=: a power of two >= 64", kw["align"])
            rv = N("var", at, ty="Region", b=self.l1_region)
            pre.append(N("assign", at, target=rv, x=call(at, "align", N("var", at, ty="Region", b=self.l1_region),
                                                        [("v", lit(at, al))], "Region"), op=None))
        x = call(at, "take", N("var", at, ty="Region", b=self.l1_region), [("v", size)], "Slot")
        x.tiles = (fmt, count) if fmt is not None else None
        x.static_size = self.const_eval(node.args[0]) if name == "bytes" else None
        x.when = when
        x.pre = pre
        return x

    # ---- tile views ----
    def buffer_tiles(self, b, node):
        """a.input.tiles(per_row): a 2-D tile view (rows of per_row tiles)."""
        if node.keywords:
            return self.buffer_tiles_ext(b, node)
        if len(node.args) != 1:
            raise DslError("tiles(tiles per row)", node)
        return N("tview", At(node), ty="TileView", buf=b, per_row=self.expr(node.args[0]), var=b.var)

    def view_index(self, b, node):
        """X[i] / X[u, j] / X[u, j0:j1] on a tensor view; s[k] / s[k0:k1] on a slot of tiles."""
        at = At(node)
        sl = node.slice
        idx = list(sl.elts) if isinstance(sl, ast.Tuple) else [sl]
        if b.ty == "ReadRing":
            return self.rring_index(b, node)
        if b.kind == "rslot":
            return self.rslot_tile(b, node)
        if b.ty == "TileRing":
            return self.ring_index(b, node)
        if b.ty == "TileView":
            v = self.view_index_ext(b, node)
            if v is not None:
                return v
        if b.ty in ("Buffer", "TileView"):
            per_row = b.per_row if b.ty == "TileView" else None
            buf = b.buf if b.ty == "TileView" else b
            if len(idx) != (2 if per_row is not None else 1):
                raise DslError("a tensor's tile view takes [tile]; a 2-D view (x.tiles(per_row)) [row, col]", node)
            last = idx[-1]
            if isinstance(last, ast.Slice):
                if last.step is not None or last.lower is None or last.upper is None:
                    raise DslError("tile ranges are [lo:hi] with both bounds", last)
                lo, hi = self.expr(last.lower), self.expr(last.upper)
                base = lo if per_row is None else binop(at, "+", binop(at, "*", self.expr(idx[0]), per_row), lo)
                return N("trange", at, ty="TileRange", buf=buf, start=base, count=binop(at, "-", hi, lo),
                         var=base.var or hi.var)
            t = self.expr(last) if per_row is None else binop(at, "+", binop(at, "*", self.expr(idx[0]), per_row),
                                                                self.expr(last))
            return call(at, "locate", buf, [("v", t)], "NocAddr", var=t.var or buf.var)
        tiles = getattr(getattr(b, "b", None), "tiles", None)
        if b.ty == "Slot" and tiles is not None:
            fmt, count = tiles
            if len(idx) != 1:
                raise DslError("a slot of tiles takes [k] or [k0:k1]", node)
            tb = call(at, "tile_bytes", fmt, [], "u32")
            if isinstance(idx[0], ast.Slice):
                lo, hi = self.expr(idx[0].lower), self.expr(idx[0].upper)
                return N("tslice", at, ty="TileSlice", slot=b, start=lo, count=binop(at, "-", hi, lo), fmt=fmt, tb=tb)
            k = self.expr(idx[0])
            return N("tref", at, ty="TileRef", slot=b, off=binop(at, "*", k, tb), fmt=fmt, var=k.var)
        return None

    def slot_at(self, recv, node):
        """slot.at(off, n[, cap]): n bytes of a slot at byte offset off; with a cap, n <= cap is checked at
        run time and the range is [off, off + cap). Transfers into disjoint constant ranges of one slot
        are independent places (one can be in flight while the other is used)."""
        if not 2 <= len(node.args) <= 3 or node.keywords:
            raise DslError("slot.at(byte offset, bytes[, cap])", node)
        off, n = self.expr(node.args[0]), self.expr(node.args[1])
        cap = self.expr(node.args[2]) if len(node.args) == 3 else None
        lo = self.const_eval(node.args[0])
        size = self.const_eval(node.args[2] if cap is not None else node.args[1])
        hi = lo + size if lo is not None and size is not None else None
        return N("srange", At(node), ty="Slot", var=off.var or n.var, slot=recv, off=off, n=n, cap=cap, lo=lo, hi=hi)

    def slot_tile(self, recv, node):
        """slot.tile(fmt, at=offset): the tile of format fmt at a byte offset of a slot (a bytes slot, a
        Params row block, the group mailbox)."""
        if len(node.args) != 1 or any(k.arg != "at" for k in node.keywords):
            raise DslError("slot.tile(fmt, at=byte offset)", node)
        fmt = self.expr(node.args[0])
        self.check_ty("Fmt", fmt, node.args[0], "slot.tile")
        off = self.expr(node.keywords[0].value) if node.keywords else lit(At(node), 0)
        return N("tref", At(node), ty="TileRef", slot=recv, off=off, fmt=fmt, var=recv.var or off.var)

    def tile_operand(self, x, node):
        """(slot, offset, fmt) of a tile operand: a TileRef, or a slot of one tile / of tiles (tile 0)."""
        if x.kind == "tref":
            return x.slot, x.off, x.fmt
        if x.kind == "rslot":
            return x, lit(At(node), 0), self.ring_binding(x.ring, node).ring_fmt  # tile 0 of a ring's slot
        tiles = getattr(getattr(x, "b", None), "tiles", None)
        if x.ty == "Slot" and tiles is not None:
            return x, lit(At(node), 0), tiles[0]
        return None

    def noc_v3(self, name, node, prefetch):
        """k.noc.read(src view, dst slot) / write(src slot or tile, dst tile)."""
        at = At(node)
        src, dst = (self.expr(a) for a in node.args)
        if name == "read" and dst.kind == "srange":
            if src.ty != "NocAddr":
                raise DslError("noc.read(NOC address, slot.at(off, n))", node)
            n = dst.n if dst.cap is None else N("capped", at, ty="u32", n=dst.n, cap=dst.cap)
            # written by the transfer ("mut" to the checks); the slot is passed by read-only reference
            return N("noc", at, op="read_range", args=[("noc_mut", None), ("mut", dst), ("v", dst.off), ("v", src), ("v", n)],
                     prefetch=prefetch, var=src.var or dst.var)
        if name == "write" and src.kind == "srange":
            if dst.ty != "NocAddr":
                raise DslError("noc.write(slot.at(off, n), NOC address)", node)
            n = src.n if src.cap is None else N("capped", at, ty="u32", n=src.n, cap=src.cap)
            return N("noc", at, op="write_at", args=[("noc_mut", None), ("ref", src), ("v", src.off), ("v", dst), ("v", n)],
                     prefetch=prefetch, var=src.var or dst.var)
        if name == "read":
            if src.ty == "TileRange":
                slot, start, fmt = (dst.slot, dst.start, dst.fmt) if dst.kind == "tslice" else \
                    (dst, lit(at, 0), getattr(getattr(dst, "b", None), "tiles", (None,))[0])
                if fmt is None:
                    raise DslError("a range of tiles reads into a slot of tiles (k.l1.tiles)", node.args[1])
                self.scopes.append({})
                i = self.declare("__i", "u32", False, node.lineno)
                self.scopes.pop()
                iv = N("var", at, ty="u32", b=i)
                tb = call(at, "tile_bytes", fmt, [], "u32")
                body = N("tuple", at, ty=("NocAddr", "u32", "u32"),
                         elts=[call(at, "locate", src.buf, [("v", binop(at, "+", src.start, iv))], "NocAddr"),
                               binop(at, "*", binop(at, "+", start, iv), tb), tb])
                fn = N("lambda", at, var=src.var, params=[i], body=body)
                return N("noc", at, op="read_pieces", args=[("noc_mut", None), ("mut", slot), ("v", src.count), ("v", fn)],
                         prefetch=prefetch, var=src.var)
            op = self.tile_operand(dst, node)
            if src.ty != "NocAddr" or op is None:
                raise DslError("noc.read(tensor tile or tile range, slot / tile)", node)
            slot, off, fmt = op
            if dst.kind == "tref":
                tb = call(at, "tile_bytes", fmt, [], "u32")
                body = N("tuple", at, ty=("NocAddr", "u32", "u32"), elts=[src, off, tb])
                self.scopes.append({})
                i = self.declare("__i", "u32", False, node.lineno)
                self.scopes.pop()
                fn = N("lambda", at, var=src.var, params=[i], body=body)
                return N("noc", at, op="read_pieces", args=[("noc_mut", None), ("mut", slot), ("v", lit(at, 1)), ("v", fn)],
                         prefetch=prefetch, var=src.var)
            return N("noc", at, op="read", args=[("noc_mut", None), ("v", src), ("mut", slot),
                                                   ("v", call(at, "tile_bytes", fmt, [], "u32"))], prefetch=prefetch, var=src.var)
        if name == "write":
            op = self.tile_operand(src, node)
            if dst.ty == "TileRange" and op is not None:
                # consecutive tiles of the slot from `src` on to a range of tensor tiles (one batch)
                slot, off, fmt = op
                tb = call(at, "tile_bytes", fmt, [], "u32")
                self.scopes.append({})
                i = self.declare("__i", "u32", False, node.lineno)
                self.scopes.pop()
                iv = N("var", at, ty="u32", b=i)
                body = N("tuple", at, ty=("NocAddr", "u32", "u32"),
                         elts=[call(at, "locate", dst.buf, [("v", binop(at, "+", dst.start, iv))], "NocAddr"),
                               binop(at, "+", off, binop(at, "*", iv, tb)), tb])
                fn = N("lambda", at, var=dst.var, params=[i], body=body)
                return N("noc", at, op="write_pieces", args=[("noc_mut", None), ("ref", slot), ("v", dst.count), ("v", fn)],
                         prefetch=prefetch, var=dst.var)
            if dst.ty != "NocAddr" or op is None:
                raise DslError("noc.write(slot / tile of a slot, tensor tile)", node)
            slot, off, fmt = op
            tb = call(at, "tile_bytes", fmt, [], "u32")
            if src.kind == "tref":
                return N("noc", at, op="write_at", args=[("noc_mut", None), ("ref", slot), ("v", off), ("v", dst), ("v", tb)],
                         prefetch=prefetch, var=dst.var)
            return N("noc", at, op="write", args=[("noc_mut", None), ("ref", slot), ("v", dst), ("v", tb)],
                     prefetch=prefetch, var=dst.var)
        raise DslError("noc.read(src, dst) / noc.write(src, dst)", node)

    # ---- Dst roles and tile operands of Tensix operations ----
    def dst_role(self, node):
        if isinstance(node, ast.Name) and node.id in DST_ROLES:
            return N("enum", At(node), ty="DstBlock", enum="DstBlock", member=f"B{DST_ROLES[node.id]}")
        return None

    def top_v3(self, name, node):
        """unpack(tile, role) / unpack_srca(tile, role) / unpack_dst(tile, role) / unpack_bcast(tile, Bcast, role);
        unpack_unit(unit) (k.unary_init: a 4 KiB unit of a slot into Dst rows 0..63)."""
        if name == "unpack_unit":
            if len(node.args) != 1 or node.keywords:
                raise DslError("unpack_unit(slot or ring item): one 4 KiB input unit into Dst", node)
            x = self.expr(node.args[0])
            if x.kind == "rslot":
                slot, off = x, lit(At(node), 0)
            elif x.ty in ("Slot", "&Slot", "&mut Slot") and x.kind != "tref":
                slot, off = x, lit(At(node), 0)
            else:
                raise DslError("unpack_unit(x): a slot or a read-ahead ring item (xs[i]), not a tile of one", node.args[0])
            return N("top", At(node), op="unpack_unit", args=[("ref", slot), ("v", off)], var=slot.var)
        if name == "unpack_operand":
            # unpack_operand(tile, mode, role, fmt=f): the path chosen at run time (the runtime's unpack_operand: 0
            # SrcA, 1 Dst, 2..4 a SrcB row / column / scalar broadcast)
            if len(node.args) != 3 or [kw.arg for kw in node.keywords] != ["fmt"]:
                raise DslError("unpack_operand(tile, mode, role, fmt=<the tile's format>)", node)
            x = self.expr(node.args[0])
            op = self.tile_operand(x, node)
            if op is None:
                raise DslError("unpack_operand(tile, ...): a tile of a slot (x[k]) or a one-tile slot", node.args[0])
            slot, off, _ = op
            fmt = self.expr(node.keywords[0].value)
            self.check_ty("Fmt", fmt, node.keywords[0].value, "unpack_operand")
            mode = self.expr(node.args[1])
            self.check_ty("u32", mode, node.args[1], "unpack_operand")
            role = self.dst_role(node.args[2])
            if role is None:
                role = self.expr(node.args[2])
                if role.ty != "DstBlock" and role.kind != "param":
                    raise DslError("unpack_operand: a Dst role (W, A, S1, ...)", node.args[2])
            args = [("ref", slot), ("v", off), ("v", fmt), ("v", mode), ("v", role)]
            return N("top", At(node), op=name, args=args, var=any(a.var for _, a in args if a is not None))
        if name in ("mm_addend", "mm_product"):
            # k.tf32_init: mm_addend(d) Dst = the fp32 tile d; mm_product(a, b) Dst += a @ b
            want = 1 if name == "mm_addend" else 2
            if len(node.args) != want or node.keywords:
                raise DslError(f"{name}({'d' if want == 1 else 'a, b'}): fp32 tiles", node)
            args = []
            for a in node.args:
                op = self.tile_operand(self.expr(a), node)
                if op is None:
                    raise DslError(f"{name}: the operands are tiles of slots (x[k]) or one-tile slots", a)
                args += [("ref", op[0]), ("v", op[1])]
            return N("top", At(node), op=name, args=args, var=any(a.var for _, a in args if a is not None))
        if name == "eltwise32":
            # eltwise32(elw, x, y) (k.fpu32_init): Dst block 0 = x (op) y per the ElwTile (elw_tile(code)); the
            # value layer's (a kernel writes eltwise(elw_tile(code), x, y) on L1 tile values)
            from .front import value_layer_only

            value_layer_only(node, "eltwise32", "eltwise(elw_tile(code), x, y) on L1 tile values")
            if len(node.args) != 3 or node.keywords:
                raise DslError("eltwise32(elw, x tile, y tile)", node)
            elw = self.expr(node.args[0])
            self.check_ty("ElwTile", elw, node.args[0], "eltwise32")
            args = [("ref", elw)]
            for a in node.args[1:]:
                op = self.tile_operand(self.expr(a), node)
                if op is None:
                    raise DslError("eltwise32: the operands are tiles of slots (x[k]) or one-tile slots", a)
                args += [("ref", op[0]), ("v", op[1])]
            return N("top", At(node), op=name, args=args, var=any(a.var for _, a in args if a is not None))
        if name not in ("unpack", "unpack_srca", "unpack_dst", "unpack_bcast"):
            return None
        want = 3 if name == "unpack_bcast" else 2
        if len(node.args) != want:
            return None
        role = self.dst_role(node.args[-1])
        if role is None:
            r = self.expr(node.args[-1])
            if r.ty != "DstBlock" and r.kind != "param":  # a helper parameter: checked where inlined
                return None
            role = r
        x = self.expr(node.args[0])
        op = self.tile_operand(x, node)
        if op is None:
            raise DslError(f"{name}(tile, role): a tile of a slot (x[k]) or a one-tile slot", node.args[0])
        slot, off, fmt = op
        if len(node.keywords) == 1 and node.keywords[0].arg == "fmt":
            fmt = self.expr(node.keywords[0].value)  # the tile's format, when it differs from the slot's
        args = [("ref", slot), ("v", off), ("v", fmt)]
        if name == "unpack_bcast":
            args.append(("v", self.expr(node.args[1])))
        args.append(("v", role))
        return N("top", At(node), op=name, args=args, var=any(a.var for _, a in args if a is not None))

    # ---- host-built SFPU programs ----
    def host_program(self, node):
        """k.program(prologue, body, spill): a row stream from launch-argument words (Words fields: an SFPU
        program the host built, e.g. with ttpy.sfpu). Checked at run time to be SFPU instructions only; a
        body longer than the replay buffer is copied to BRISC local RAM, or into `spill` (an L1 slot of the
        kernel's, used for nothing else) when it does not fit. Its Dst use is not known statically."""
        if len(node.args) != 3 or node.keywords:
            raise DslError(f"{self.kname}.program(prologue, body, spill): two Words launch arguments and an L1 slot", node)
        pro, body, spill = (self.expr(a) for a in node.args)
        for x, a in ((pro, node.args[0]), (body, node.args[1])):
            if x.kind != "arg" or x.akind != "words":
                raise DslError(f"{self.kname}.program: the prologue and body are Words launch arguments", a)
        if spill.kind != "var" or spill.ty != "Slot":
            raise DslError(f"{self.kname}.program: spill is an L1 slot (k.l1.bytes(n))", node.args[2])
        self.has_program = True
        return N("hprog", At(node), ty="S", pro=pro, body=body, spill=spill, var=True)

    def host_program_l1(self, node):
        """k.program_l1(slot, n_prologue, n, spill): k.program of n words (the first n_prologue the prologue)
        that the kernel read into `slot` (a program too long for the launch arguments)."""
        if len(node.args) != 4 or node.keywords:
            raise DslError(f"{self.kname}.program_l1(slot, n_prologue, n, spill)", node)
        slot, npro, n, spill = (self.expr(a) for a in node.args)
        for x, a in ((slot, node.args[0]), (spill, node.args[3])):
            if x.kind != "var" or x.ty != "Slot":
                raise DslError(f"{self.kname}.program_l1: an L1 slot", a)
        for x, a in ((npro, node.args[1]), (n, node.args[2])):
            self.check_ty("u32", x, a, "program_l1")
        self.has_program = True
        return N("hprog_l1", At(node), ty="S", slot=slot, npro=npro, n=n, spill=spill, var=True)

    # ---- the stream catalog ----
    def catalog_stream(self, node):
        """streams.NAME(param=..., ...): the table entry for those parameters."""
        f = node.func
        name = f.attr
        params = self.catalog.get(name)
        if params is None:
            raise DslError(f"streams.{name} is not a parameterized stream table (ttpy/dsl/sfpu_streams.py CATALOG)", node)
        # a parameter is "name" (one bit) or "name:n" (an n-bit field), packed from bit 0 in order
        spec = [(q.partition(":")[0], int(q.partition(":")[2] or 1)) for q in params]
        given = {kw.arg: kw.value for kw in node.keywords}
        if node.args or set(given) != {q for q, _ in spec}:
            raise DslError(f"streams.{name}({', '.join(q + '=' for q, _ in spec)})", node)
        at = At(node)
        idx = None
        var = False
        shift = 0
        for q, bits in spec:
            v = self.expr(given[q])
            var = var or v.var
            c = self.const_eval(given[q])
            if bits == 1 or c is not None:
                if c is not None and not 0 <= c < (1 << bits):
                    raise DslError(f"streams.{name}: {q}={c} does not fit its {bits}-bit field (0..{(1 << bits) - 1})", given[q])
                field = N("builtin", at, ty="u32", var=v.var, name="int", args=[v])
            else:
                field = N("capped", at, ty="u32", n=v, cap=lit(at, (1 << bits) - 1))  # checked at run time
            term = binop(at, "<<", field, lit(at, shift))
            idx = term if idx is None else binop(at, "|", idx, term)
            shift += bits
        base = N("stream", at, ty="Streams", name=name)
        return N("index", at, ty="Stream", var=var, base=base, idx=idx)

# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Front end of read-ahead rings; mixed into
front.Front. Ordering inference: infer_rr.py; hazard checks: check_rr.py; C++: c.py.

    xs = k.l1.ring(2, fmt, read_ahead=True)          # 2 slots of one tile; tiles=m: m tiles per slot
    k.noc.read(X[t0], xs[t0])                        # the first read, peeled before the loop
    for t in range(t0, t1):
        if t + 1 < t1:
            k.noc.read(X[t + 1], xs[t + 1])         # in flight while xs[t] is used
        unpack(xs[t], W)                             # waited for right before (only slot t % 2)

`xs[i]` is the slot of item i: slot i % n (n a compile-time constant), each with its own transaction
id; `xs[i][j]` is tile j of it. Reads into a slot (`noc.read(X[...], xs[i])`, a range of tiles
`noc.read(X[r, c0:c1], xs[i])`, one tile `xs[i][j]`, pieces gathered from anywhere
`noc.read_pieces(xs[i], n, lambda j: (src, offset in the item, bytes))`), writes from it (`noc.write(xs[i][j], Y[...])`,
pieces `noc.write_pieces(xs[i], n, lambda j: (dst, offset in the item, bytes))`),
Tensix operations on it (`unpack(xs[i][j], role)`, `eltwise_tile(op, xs[i], ys[i], z)`) and RISC views
(`with xs[i].as_u32() as v`) are the accesses.
"""

import ast

from .front import DslError
from .ir import At, N


def lit(at, v, ty="u32"):
    return N("lit", at, ty=ty, value=v)


def binop(at, op, a, b):
    return N("bin", at, ty="u32", var=a.var or b.var, op=op, a=a, b=b)


def call(at, fn, recv, args, ty=None):
    return N("call", at, ty=ty, fn=fn, recv=recv, args=args, consumes=False)


def align64(at, x):
    return binop(at, "*", binop(at, "/", binop(at, "+", x, lit(at, 63)), lit(at, 64)), lit(at, 64))


RR_MAX = 8  # slots of a read-ahead ring (its transaction ids come from the library range 4..15)


class FrontRR:
    def rring_new(self, node, kw):
        """k.l1.ring(n, fmt[, tiles=m], read_ahead=True): n slots of m tiles (default 1), slot i % n holding
        item i of a stream; each slot has its own transaction id (of the library range), so item i + 1's
        read stays in flight while item i is waited for and used."""
        at = At(node)
        v = kw.pop("read_ahead")
        if not (isinstance(v, ast.Constant) and v.value is True):
            raise DslError("read_ahead=True (a ring of tiles without it is k.l1.ring(n, fmt))", v)
        tiles_node = kw.pop("tiles", None)
        bytes_node = kw.pop("bytes", None)
        if bytes_node is not None:
            # k.l1.ring(n, bytes=b, read_ahead=True): n slots of b bytes, filled by pieces (xs[i].at(off, len))
            if kw or tiles_node is not None or len(node.args) != 1:
                raise DslError("k.l1.ring(n, bytes=b, read_ahead=True): n slots of b bytes (no format, no tiles=)", node)
        elif kw or len(node.args) != 2:
            raise DslError("k.l1.ring(n, fmt[, tiles=m], read_ahead=True): n slots of m tiles", node)
        n = self.const_eval(node.args[0])
        if n is None or not (1 if bytes_node is not None else 2) <= n <= RR_MAX:
            raise DslError(f"a read-ahead ring's slot count is a compile-time constant 2..{RR_MAX} (its slots are told "
                           "apart statically: item i is in slot i % n)", node.args[0])
        if bytes_node is not None:
            fmt, tb = None, None
            tiles = self.expr(bytes_node)
            self.check_ty("u32", tiles, bytes_node, "bytes=")
        else:
            fmt = self.expr(node.args[1])
            if fmt.ty != "Fmt":
                raise DslError(f"ring: expected a tile format (Fmt), got {fmt.ty}", node.args[1])
            tiles = self.expr(tiles_node) if tiles_node is not None else lit(at, 1)
            self.check_ty("u32", tiles, tiles_node if tiles_node is not None else node, "tiles=")
            tb = call(at, "tile_bytes", fmt, [], "u32")
        if getattr(self, "rr_next_id", None) is None:
            # after the transaction ids of the library modules this kernel imports (tlib.NOC_IDS)
            self.rr_next_id = max([4] + [lf.next_id for _n, _p, lf, _m in self.libs])
        first = self.rr_next_id
        if first + n > 16:
            raise DslError(f"a read-ahead ring of {n} slots needs {n} transaction ids; {max(0, 16 - first)} of the "
                           "library range (4..15) are left", node)
        self.rr_next_id += n
        size = align64(at, binop(at, "*", tiles, tb) if tb is not None else tiles)
        slots = N("slots", at, ty=f"[Slot;{n}]", var=size.var, region=N("var", at, ty="Region", b=self.l1_region), n=n,
                  size=size)
        return N("rring_new", at, ty="ReadRing", slots=slots, n=n, tiles=tiles, tb=tb, fmt=fmt, first=first)

    def ring_binding(self, ring, node):
        """The binding of a ring expression: a ring variable, or a static-loop name whose items are rings of
        one format and tile count (the copies are lowered with each item's own ring)."""
        if ring.kind != "param":
            return ring.b
        its = getattr(self, "param_items", {}).get(ring.name) or []
        bs = [x.b for x in its if x.kind == "var" and x.ty == "ReadRing"]
        if not bs or len(bs) != len(its):
            raise DslError(f"{ring.name}: a static loop's items are all read-ahead rings, or none", node)
        f0 = bs[0]
        for b in bs[1:]:
            if repr(b.ring_fmt) != repr(f0.ring_fmt) or repr(getattr(b, "ring_tiles", None)) != repr(getattr(f0, "ring_tiles", None)):
                pass  # (sizes are re-derived per copy when lowered; the front end needs one format)
        return f0

    def rring_index(self, b, node):
        """xs[i]: the slot of item i (slot i % n) of a read-ahead ring."""
        if isinstance(node.slice, (ast.Slice, ast.Tuple)):
            raise DslError("a read-ahead ring's item is xs[i] (one index: slot i % n)", node)
        idx = self.expr(node.slice)
        if idx.ty not in ("u32", None):
            raise DslError(f"a ring index is a u32, not a {idx.ty}", node.slice)
        return N("rslot", At(node), ty="&Slot", ring=b, idx=idx, var=idx.var or b.var)

    def rslot_tile(self, b, node):
        """xs[i][j]: tile j of item i's slot."""
        if isinstance(node.slice, (ast.Slice, ast.Tuple)):
            raise DslError("a tile of a ring slot is xs[i][j] (one index)", node)
        fmt = self.ring_binding(b.ring, node).ring_fmt
        if fmt is None:
            raise DslError("a ring of byte slots (bytes=) has no tiles: xs[i].at(offset, bytes)", node)
        j = self.expr(node.slice)
        tb = call(At(node), "tile_bytes", fmt, [], "u32")
        return N("tref", At(node), ty="TileRef", slot=b, off=binop(At(node), "*", j, tb), fmt=fmt, var=b.var or j.var)

    def rr_noc(self, name, node, src, dst, kw):
        """noc.read(src, xs[i] / xs[i][j]) and noc.write(xs[i] / xs[i][j], dst) (None: not a read-ahead ring)."""
        at = At(node)
        side = dst if name == "read" else src
        if side.kind == "srange" and side.slot.kind == "rslot":
            # a piece of an item: xs[i].at(off, n[, cap]) (several reads may fill one item before its use)
            other = src if name == "read" else dst
            burst = kw.pop("burst", None) if name == "write" else None
            if kw:
                raise DslError(f"noc.{name} on a piece of a ring item: its length is the piece's (no keywords"
                               f"{'' if name == 'read' else ' but burst=True'})", node)
            if burst is not None and not (isinstance(burst, ast.Constant) and burst.value is True):
                raise DslError("burst= is the constant True (one write of at most 8 KiB, not waiting for the "
                               "command's acceptance)", burst)
            if name == "read" and other.kind == "srange" and other.slot.kind != "rslot":
                # a local copy: the source is a byte range of one of this core's slots (`zero.at(off, n)`, at
                # least the piece's length). The source is not held while the copy is in flight, so the slot
                # is read-only from its first copy on (check.py: `frozen`)
                other = N("local_addr", at, ty="NocAddr", slot=other.slot, off=other.off, n=other.n, var=other.var)
            if other.ty not in ("NocAddr", None):  # (None: a helper parameter, checked where inlined)
                raise DslError(f"noc.{name} on a piece of a ring item: the other side is a NOC address, not a {other.ty}",
                               node)
            ln = side.n if side.cap is None else N("capped", at, ty="u32", n=side.n, cap=side.cap)
            x = N("rrnoc", at, op=name, slot=side.slot, off=side.off, addr=other, len=ln, var=other.var or side.var)
            x.piece = True
            x.burst = burst is not None
            return x
        if side.kind == "tref" and side.slot.kind == "rslot":
            slot = side.slot
        elif side.kind == "rslot":
            slot = side
        else:
            return None
        if "prefetch" in kw:
            raise DslError("prefetch=: not on read-ahead rings (issue the first read before the loop)", kw["prefetch"])
        fmt = self.ring_binding(slot.ring, node).ring_fmt
        if fmt is None:
            raise DslError(f"noc.{name} on a ring of byte slots: a piece of an item, xs[i].at(offset, bytes)", node)
        tb = call(at, "tile_bytes", fmt, [], "u32")
        off = side.off if side.kind == "tref" else lit(at, 0)
        other = src if name == "read" else dst
        if name == "read" and other.ty == "TileRange":
            if side.kind == "tref" or "bytes" in kw:
                raise DslError("a range of tiles reads into a whole ring slot (xs[i], from its tile 0)", node)
            return N("rrnoc", at, op="read_range", slot=slot, off=off, buf=other.buf, start=other.start, count=other.count,
                     tb=tb, var=other.var or slot.var)
        if other.ty != "NocAddr":
            raise DslError(f"noc.{name} on a ring slot: the other side is a tensor tile (X[...]){' or a range of tiles' if name == 'read' else ''}, "
                           f"not a {other.ty}", node)
        ln = self.expr(kw["bytes"]) if "bytes" in kw else tb
        return N("rrnoc", at, op=name, slot=slot, off=off, addr=other, len=ln, var=other.var or slot.var)

    def rr_read_pieces(self, node, name="read_pieces"):
        """noc.read_pieces(xs[i], n, lambda j: (src NOC address, byte offset in the item, bytes)): n pieces
        gathered into item i (e.g. a batch of tiles at strided tensor positions), all under the item's
        transaction id; noc.write_pieces(xs[i], n, lambda j: (dst NOC address, byte offset in the item,
        bytes)): n pieces of item i scattered (e.g. row pieces staged by RISC views), in flight until the
        slot is reused (None: not a read-ahead ring)."""
        root = node.args[0] if node.args else None
        while isinstance(root, ast.Subscript):
            root = root.value
        if len(node.args) != 3 or not isinstance(root, ast.Name) or root is node.args[0]:
            return None
        b = self.lookup(root.id)
        if b is None or b.ty != "ReadRing":
            return None
        at = At(node)
        for kw in node.keywords:
            raise DslError(f"{name} on a ring item takes no keywords (issue the first read before the loop)", kw.value)
        slot = self.expr(node.args[0])
        if slot.kind != "rslot":
            raise DslError(f"{name} {'fills' if name == 'read_pieces' else 'sends from'} a whole ring item: xs[i]",
                           node.args[0])
        n = self.expr(node.args[1])
        self.check_ty("u32", n, node.args[1], name)
        lam = node.args[2]
        what = "src" if name == "read_pieces" else "dst"
        if not (isinstance(lam, ast.Lambda) and len(lam.args.args) == 1 and isinstance(lam.body, ast.Tuple)
                and len(lam.body.elts) == 3):
            raise DslError(f"{name}(xs[i], n, lambda j: ({what} NOC address, offset in the item, bytes))", lam)
        fn = self.expr(lam)
        src_ty = fn.body.elts[0].ty
        if src_ty not in ("NocAddr", None):
            raise DslError(f"a piece's {'source' if what == 'src' else 'destination'} is a NOC address (a tensor tile "
                           f"X[...], .offset(n)), not a {src_ty}", lam.body.elts[0])
        return N("rrnoc", at, op=name, slot=slot, off=lit(at, 0), n=n, fn=fn, var=slot.var or n.var or fn.var)

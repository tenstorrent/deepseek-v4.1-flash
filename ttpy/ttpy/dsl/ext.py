# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""IR extensions of the effect surface: the front end of

- **declared rings** (`k.l1.ring(n, fmt)`: n tiles under one transaction id whose slots are distinct
  places, so transfers on them pipeline across loop iterations);
- **strided views** (`X = buf.tiles(per_row, batch=stride)`, `X[b, r, c]` and transposed views
  `X.T[b, c, r]`: one tile of a tensor);
- **pure helpers** (a nested def ending in `return`, with no transfers or Tensix work: a closure).

The ordering inference of these resources is in infer_ext.py, their hazard checks in check_ext.py.
"""

import ast

from .front import DslError
from .ir import At, N


def lit(at, v, ty="u32"):
    return N("lit", at, ty=ty, value=v)


def binop(at, op, a, b):
    return N("bin", at, ty="u32", var=a.var or b.var, op=op, a=a, b=b)


def align64(at, x):
    return binop(at, "*", binop(at, "/", binop(at, "+", x, lit(at, 63)), lit(at, 64)), lit(at, 64))


def call(at, fn, recv, args, ty=None, var=False):
    return N("call", at, ty=ty, fn=fn, recv=recv, args=args, consumes=False, var=var)


class FrontExt:
    """Mixed into front.Front."""

    # ---- L1: declared rings ----
    def l1_ring(self, node):
        """k.l1.ring(n, fmt[, overlap=False]): n tiles (a TileRing: one transaction id, slots indexed out[i])."""
        if getattr(self, "l1_region", None) is None:
            raise DslError(f"{self.kname}.l1: the launch arguments need a Scratch field (and `a = {self.kname}.args` first)", node)
        at = At(node)
        kw = {k.arg: k.value for k in node.keywords}
        if "read_ahead" in kw:
            return self.rring_new(node, kw)
        overlap = True
        if "overlap" in kw:
            v = kw.pop("overlap")
            if not (isinstance(v, ast.Constant) and isinstance(v.value, bool)):
                raise DslError("overlap=True / False: on a ring of tiles (its transfers pipeline across loop iterations "
                               "unless False)", v)
            overlap = v.value
        if kw or len(node.args) != 2:
            raise DslError("k.l1.ring(n, fmt): n tiles", node)
        n = self.expr(node.args[0])
        fmt = self.expr(node.args[1])
        if fmt.ty != "Fmt":
            raise DslError(f"ring: expected a tile format, got {fmt.ty}", node.args[1])
        tb = call(at, "tile_bytes", fmt, [], "u32")
        size = binop(at, "*", n, tb)
        take = call(at, "take", N("var", at, ty="Region", b=self.l1_region), [("v", align64(at, size))], "Slot")
        return N("tring_new", at, ty="TileRing", take=take, n=n, tb=tb, fmt=fmt, txn=None, overlap=overlap)

    def ring_index(self, b, node):
        """out[i]: tile i of a TileRing."""
        if isinstance(node.slice, (ast.Slice, ast.Tuple)):
            raise DslError("a ring tile is out[i] (one index)", node)
        idx = self.expr(node.slice)
        return N("rtile", At(node), ty="RingTile", ring=b, idx=idx, var=idx.var)

    # ---- strided views ----
    def buffer_tiles_ext(self, b, node):
        """a.x.tiles(per_row[, batch=stride]): a 2-D tile view, or 3-D [batch, row, col]."""
        kw = {k.arg: k.value for k in node.keywords}
        if len(node.args) != 1 or set(kw) - {"batch"}:
            raise DslError("tiles(tiles per row[, batch=pages per batch])", node)
        bs = self.expr(kw["batch"]) if "batch" in kw else None
        return N("tview", At(node), ty="TileView", buf=b, per_row=self.expr(node.args[0]), var=b.var, batch=bs, T=False)

    def view_T(self, b, node):
        if b.per_row is None:
            raise DslError(".T: a transposed view needs rows (x.tiles(per_row))", node)
        v = N("tview", At(node), ty="TileView", buf=b.buf, per_row=b.per_row, var=b.var, batch=getattr(b, "batch", None),
              T=not getattr(b, "T", False))
        return v

    def view_index_ext(self, b, node):
        """[b,] r, c on a batched / transposed view: None to fall back."""
        batch = getattr(b, "batch", None)
        tr = getattr(b, "T", False)
        sl = node.slice
        idx = list(sl.elts) if isinstance(sl, ast.Tuple) else [sl]
        nslices = sum(isinstance(i, ast.Slice) for i in idx)
        if nslices > 1:
            raise DslError("a tile view takes [row, col] or [row, c0:c1]: windows of two ranges are not supported",
                           node)
        if batch is None and not tr:
            return None
        at = At(node)
        want = 3 if batch is not None else 2
        if len(idx) != want:
            raise DslError(f"this view takes [{'batch, ' if batch is not None else ''}row, col] "
                           f"({'a batched' if batch is not None else 'a 2-D'} view of {want} indices)", node)
        off = None
        if batch is not None:
            if isinstance(idx[0], ast.Slice):
                raise DslError("the batch index is one batch, not a range", idx[0])
            off = binop(at, "*", self.expr(idx[0]), batch)
            idx = idx[1:]
        if nslices:
            raise DslError("a batched or transposed view takes one tile ([batch, ]row, col)", node)
        x, y = idx
        per_row = b.per_row
        xe, ye = self.expr(x), self.expr(y)
        r, c = (ye, xe) if tr else (xe, ye)
        page = binop(at, "+", binop(at, "*", r, per_row), c)
        if off is not None:
            page = binop(at, "+", off, page)
        return call(at, "locate", b.buf, [("v", page)], "NocAddr", var=page.var or b.buf.var)

    # ---- NOC on rings ----
    def noc_ext(self, name, node):
        """noc.landed(tile); noc.read(src, ring tile[, bytes=n]); noc.write(ring tile, dst): None to fall back."""
        at = At(node)
        if name == "landed":
            if len(node.args) != 1 or node.keywords:
                raise DslError("noc.landed(ring tile): whether its transfers completed (does not wait)", node)
            t = self.expr(node.args[0])
            if t.kind != "rtile":
                raise DslError("noc.landed takes a ring tile (k.l1.ring(n, fmt)[i])", node.args[0])
            return N("landed", at, ty="bool", tile=t)
        if name in ("read_pieces", "write_pieces"):
            return self.rr_read_pieces(node, name)
        if name not in ("read", "write") or len(node.args) != 2:
            return None
        kw = {k.arg: k.value for k in node.keywords}
        if set(kw) - {"bytes", "prefetch", "burst"}:
            return None
        src, dst = (self.expr(a) for a in node.args)
        r = self.rr_noc(name, node, src, dst, kw)
        if r is not None:
            return r
        if "burst" in kw:
            raise DslError("burst=True: on a NOC write from a piece of a read-ahead ring item (xs[i].at(off, n))",
                           kw["burst"])
        ring_t = dst if name == "read" else src
        if ring_t.kind != "rtile":
            if "bytes" in kw:
                raise DslError("bytes=: transfers on ring tiles only", kw["bytes"])
            return None
        if "prefetch" in kw:
            raise DslError("prefetch=: not on rings (their transfers pipeline by themselves)", kw["prefetch"])
        other = src if name == "read" else dst
        if other.ty != "NocAddr":
            raise DslError(f"noc.{name} on a ring tile: the other side is a tensor tile (X[...]), not a {other.ty}", node)
        ln = self.expr(kw["bytes"]) if "bytes" in kw else call(at, "tile_bytes", self.ring_fmt(ring_t.ring), [], "u32")
        return N("rnoc", at, op=name, tile=ring_t, addr=other, len=ln, var=other.var or ring_t.var)

    def ring_fmt(self, r):
        b = r.b
        return b.ring_fmt

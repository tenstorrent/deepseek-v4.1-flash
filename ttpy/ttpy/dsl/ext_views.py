# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Front end of typed RISC views of slots;
mixed into front.Front.

    with x.as_f32() as v, y.as_f32_mut() as w:     # read-only / mutable views, valid in the block
        for i in range(len(v)):
            w[i] = v[i] * SCALE
    with xs[t].as_u16() as h:                       # a read-ahead ring's slot (ext_rr.py)
        key = h[j] ^ 0x8000

Views: `as_u32[_mut]()`, `as_f32[_mut]()` (FP32 data), `as_u16[_mut]()` (16-bit words, read as u32,
stored as the low 16 bits), `as_u8[_mut]()` (bytes, likewise), `as_bf16[_mut]()` (bf16 data, read as f32 exactly, stored rounded to
nearest even). `slot.as_u32_mut()` of a plain slot stays the HAL's view (and its `fill`). Indexes are
u32 (bounds-checked at run time; a constant index into a slot of known size at compile time);
element types are checked on assignment (no implicit conversion). A view is a RISC access of its
slot: the inference waits for transfers and drains queued Tensix work that conflict with it before
the `with` (a read-only view conflicts only with writers), and nothing may write the slot (a
read-only view) or touch it (a mutable view) while the block runs.
"""

import ast

from .front import DslError
from .ir import At, N

VIEWS = {"as_u32": ("u32", False), "as_u32_mut": ("u32", True), "as_f32": ("f32", False), "as_f32_mut": ("f32", True),
         "as_u16": ("u16", False), "as_u16_mut": ("u16", True), "as_bf16": ("bf16", False),
         "as_bf16_mut": ("bf16", True), "as_u8": ("u8", False), "as_u8_mut": ("u8", True)}
ELEM_BYTES = {"u32": 4, "f32": 4, "u16": 2, "bf16": 2, "u8": 1}
TILE_BYTES = {"Bf16": 2048, "Fp32": 4096, "Bfp8": 1088}


def view_elem(ty):
    """(element, mutable) of a view type (`View[f32]`, `ViewMut[u16]`; `View`: the HAL's u32 view), or None."""
    if ty == "View":
        return ("u32", True)
    if isinstance(ty, str) and ty.startswith("View") and ty.endswith("]"):
        return (ty[ty.index("[") + 1:-1], ty.startswith("ViewMut"))
    return None


def value_ty(elem):
    return "f32" if elem in ("f32", "bf16") else "u32"


class FrontViews:
    in_with = False

    def is_view_method(self, recv, name):
        if name not in VIEWS or recv.ty not in ("Slot", "&Slot", "&mut Slot"):
            return False
        # (a plain slot's as_u32_mut: the HAL's view; a write ring's acquired slot has only the typed one)
        return recv.kind == "rslot" or name != "as_u32_mut" or recv.ty == "&mut Slot"

    def slot_view(self, recv, name, node):
        if node.args or node.keywords:
            raise DslError(f"{name}() takes no arguments", node)
        if not self.in_with:
            raise DslError(f"a typed view is bound by a `with` block: with <slot>.{name}() as v: ...", node)
        elem, mut = VIEWS[name]
        return N("rview", At(node), ty=f"View{'Mut' if mut else ''}[{elem}]", target=recv, elem=elem, mut=mut,
                 var=recv.var)

    def view_item(self, node):
        """A `with` item's view expression."""
        self.in_with = True
        try:
            return self.expr(node)
        finally:
            self.in_with = False

    def view_subscript(self, b, node, store=False):
        """v[i]: an element (u16 / u8 read as u32, bf16 as f32); the index is a u32."""
        elem, mut = view_elem(b.ty)
        if isinstance(node.slice, (ast.Slice, ast.Tuple)):
            raise DslError("a view element is v[i] (one u32 index)", node)
        idx = self.expr(node.slice)
        if idx.ty not in ("u32", None):
            raise DslError(f"a view index is a u32, not a {idx.ty}", node.slice)
        if store and not mut:
            raise DslError(f"{ast.unparse(node.value)} is a read-only view: as_{elem}_mut() to write it", node)
        c = self.const_eval(node.slice)
        size = self.view_bytes(b)
        if c is not None and size is not None and (c + 1) * ELEM_BYTES[elem] > size:
            raise DslError(f"index {c} is outside the view ({size // ELEM_BYTES[elem]} {elem} elements)", node.slice)
        return N("index", At(node), ty=value_ty(elem), var=b.var or idx.var, base=b, idx=idx)

    def view_store(self, t, x, node):
        """An element assignment: the value's type is the element's."""
        if t.kind == "index" and view_elem(t.base.ty) is not None and x.ty is not None and x.ty != t.ty:
            elem = view_elem(t.base.ty)[0]
            hint = " (float(u) converts an integer, from_bits(u) reinterprets FP32 bits)" if t.ty == "f32" else \
                " (bits(x) for its FP32 bits)"
            raise DslError(f"{ast.unparse(node)} is a {elem} element ({t.ty}), this assigns a {x.ty}: no implicit "
                           f"conversion{hint}", node)

    def view_bytes(self, v):
        """The byte size of a view's slot when it is known at compile time."""
        if v.kind != "var":
            return None
        src = getattr(v.b, "view_of", None)
        if src is None:
            return None
        if src.kind == "var":
            if getattr(src.b, "size", None) is not None:
                return src.b.size
            t = getattr(src.b, "tiles", None)
            if t and t[0].kind == "enum" and t[1].kind == "lit":
                return TILE_BYTES.get(t[0].member, 0) * t[1].value or None
        if src.kind == "rslot":
            if src.ring.kind != "var":
                return None
            r = src.ring.b
            f, m = r.ring_fmt, getattr(r, "ring_tiles", None)
            if f is not None and f.kind == "enum" and m is not None and m.kind == "lit":
                return TILE_BYTES.get(f.member, 0) * m.value or None
        return None

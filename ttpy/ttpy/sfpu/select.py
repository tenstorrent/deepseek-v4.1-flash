# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Program selection: what the host calls per op setup.

- a parametric op's `select` maps the call's parameters to a template variant (the structural
  cases: which bounds are given, an integer exponent, a shift amount, ...) and the values of its
  parameter slots, which are written into the template's patched SFPLOADI immediates (`asm.patch`);
- a unary chain is linked from the ops' templates (`link`): their constant registers are merged and
  renumbered (values that do not fit are loaded into a dead register at their uses), the bodies
  concatenated between stores.

The builder runs (`BUILT`) only for what has no template: a chain whose ops need more than four
distinct constants, or a request outside the catalogue.
"""

from . import binary as _binary
from . import isa, precompiled
from . import unary as _unary
from .asm import ADDRMOD_NEXT, L0, MODE_FP32, MODE_INT32, Program, Rejected, Slots, Unknown, needs_nop, patch
from .params import Params

TABLE, PATCHED, LINKED, BUILT = "table", "patched", "linked", "built"


class Selected:
    """A selected program: (prologue, body) word tuples and where it came from."""

    __slots__ = ("prologue", "body", "source")

    def __init__(self, prologue, body, source):
        self.prologue = prologue
        self.body = body
        self.source = source


def fill(e, slots):
    """A template with its slot values filled in (only the streams that have patch sites are copied)."""
    if not e.patches:
        return Selected(e.prologue, e.body, TABLE)
    prologue, body = e.prologue, e.body
    vals = slots.values()
    if any(not p.body for p in e.patches):
        w = list(prologue)
        patch(w, e.patches, False, vals)
        prologue = tuple(w)
    if any(p.body for p in e.patches):
        w = list(body)
        patch(w, e.patches, True, vals)
        body = tuple(w)
    return Selected(prologue, body, PATCHED)


def built(p, slots):
    patches = p.patches
    p.patches = []
    pro, body = list(p.prologue), list(p.body)
    patch(pro, patches, False, slots.values())
    patch(body, patches, True, slots.values())
    return Selected(tuple(pro), tuple(body), BUILT)


def discrete_key(ps):
    """`k=v,...` of discrete (string, bool) parameters, the variant key; None when a parameter is
    numeric."""
    out = []
    for k, v in ps.items:
        if isinstance(v, str):
            out.append(f"{k}={v}")
        elif v is True:
            out.append(f"{k}=true")
        elif v is False:
            out.append(f"{k}=false")
        else:
            return None
    return ",".join(out)


def unary_variant(d, ps, mode, unsigned, slots):
    if d.select is not None:
        return d.select(mode, unsigned, ps, slots)
    k = discrete_key(ps)
    if k is None:
        raise Rejected("numeric parameters for an op without parameter slots")
    return k


def unary(items, mode, round_, unsigned, use_templates=True):
    """The eltwise unary kernel's program for a chain of (op name, Params) items."""
    keys, slots, entries = [], [], []
    for name, ps in items:
        d = _unary.lookup(name)
        if d is None:
            raise Unknown()
        s = Slots()
        key = unary_variant(d, ps, mode, unsigned, s)
        entries.append(precompiled.unary_variant(name, key, mode, round_, unsigned))
        keys.append(key)
        slots.append(s)
    if use_templates and len(entries) == 1 and entries[0] is not None:
        return fill(entries[0], slots[0])
    if use_templates and all(e is not None for e in entries):
        segs = [fill(e, s) for e, s in zip(entries, slots)]
        linked = link(segs, mode)
        if linked is not None:
            return Selected(linked[0], linked[1], LINKED)
    vps = [_unary.variant_params(k) for k in keys]
    allv = Slots()
    tmpl = []
    for (name, _), vp, s in zip(items, vps, slots):
        if allv.n + s.n > 64:
            raise Rejected("ttnn-regen: unary chain with too many parameters not implemented")
        tmpl.append((name, vp, allv.n))
        for v in s.values():
            allv.raw(v)
    p = _unary.program_template(tmpl, mode, round_, unsigned)
    return built(p, allv)


def narrow(name, ps):
    """A unary op's program for 16 / 8-bit unsigned tiles (binary kernel)."""
    d = _unary.lookup(name)
    if d is None:
        raise Unknown()
    s = Slots()
    key = unary_variant(d, ps, MODE_INT32, True, s)
    e = precompiled.narrow_variant(name, key)
    if e is not None:
        return fill(e, s)
    p = _unary.narrow_template(name, _unary.variant_params(key))
    return built(p, s)


def binary(name, n, ps, ftz):
    """The binary kernel's PROGRAM op `name` for n operands."""
    s = Slots()
    d = _binary.def_of(name)
    if d is not None and d.select is not None:
        key = d.select(ps, s)
    else:
        key = discrete_key(ps)
        if key is None:
            raise Rejected("numeric parameters for a program without parameter slots")
    e = precompiled.binary(name, n, key, ftz)
    if e is not None:
        return fill(e, s)
    p = _binary.template(name, n, _unary.variant_params(key), ftz)
    return built(p, s)


def rng_fill(bf16, k1, lowb, scaleb, lo, hi):
    """The rand fill program for these values: the template's prologue with the slots filled in, and
    its body."""
    from .rng import fill_slots
    e = precompiled.rng(bf16)
    pro = list(e.prologue)
    patch(pro, e.patches, False, fill_slots(k1, lowb, scaleb, lo, hi))
    return tuple(pro), e.body


# ---- linking ---------------------------------------------------------------------------------------

# Opcodes whose bits 8..11 are not a register read (immediates, Dst addresses, the config target) or
# that have no register operand.
NO_C_FIELD = frozenset((0x70, 0x71, 0x72, 0x73, 0x74, 0x75, 0x91, 0x8F))
# MAD-format opcodes: register reads in bits 16..19 (a), 12..15 (b), 8..11 (c).
MAD_FORMAT = frozenset((0x84, 0x85, 0x86, 0x98))
STOCH_RND = 0x8E
COMPARES = frozenset((0x96, 0x97))


def read_fields(op):
    if op in NO_C_FIELD:
        return ()
    if op in MAD_FORMAT:
        return (8, 12, 16)
    if op == STOCH_RND:
        return (8, 12)
    return (8,)


def effects(w, depth):
    """LRegs 0..7 (bit mask) a body word reads, and those it overwrites on every lane."""
    op = w >> 24

    def bit(r):
        return 1 << r if r < 8 else 0

    def f(sh):
        return (w >> sh) & 0xF

    m = w & 0xF
    reads = writes = 0
    d_read = False
    if op == 0x70:
        writes = bit(f(20))
    elif op == 0x71:
        writes = bit(f(20))
        d_read = (w >> 16) & 0xF in (8, 10)
    elif op == 0x72:
        reads = bit(f(20))
    elif op in (0x87, 0x88, 0x8A, 0x8B, 0x8F, 0x91):
        pass
    elif op == 0x7B:
        reads = bit(f(8))
    elif op in (0x96, 0x97):
        reads = bit(f(8)) | bit(f(4))
    elif op == 0x92:
        reads = bit(f(8)) | bit(f(4))
        writes = bit(f(8)) | bit(f(4))
        d_read = True
    else:
        for sh in read_fields(op):
            reads |= bit(f(sh))
        writes = bit(f(4))
        if op == 0x89:
            d_read = m & 1 == 0
        elif op == 0x82:
            d_read = m != 1
        elif op in (0x83, 0x7E, 0x7F, 0x8D):
            d_read = True
        elif op == 0x79:
            d_read = m & 1 == 0
        elif op == 0x7A:
            d_read = m & 4 == 0
        elif op in (0x74, 0x75):
            d_read = True
    if d_read:
        reads |= writes
    if depth > 0:
        reads |= writes
        writes = 0
    return reads, writes


def dead_before(inner):
    """The registers each instruction of a segment's inner body may use as scratch."""
    depth = 0
    depths = []
    for w in inner:
        op = w >> 24
        if op == 0x88:
            depth = max(depth - 1, 0)
        depths.append(depth)
        if op == 0x87:
            depth += 1
    live = 1
    dead = [0] * len(inner)
    for j in range(len(inner) - 1, -1, -1):
        r, k = effects(inner[j], depths[j])
        live = r | (live & ~k & 0xFFFF)
        dead[j] = ~live & 0xFF
    return dead


def const_reads(w):
    """The constant registers (11..14) a body word reads: [(field shift, register)]."""
    op = w >> 24
    shifts = list(read_fields(op))
    if op in COMPARES:
        shifts.append(4)
    out = []
    for sh in shifts:
        r = (w >> sh) & 0xF
        if 11 <= r <= 14:
            out.append((sh, r))
    return out


def _emit_renumbered(out, w, mapping, dead):
    """Append a body word with its constant registers renumbered by `mapping` ([(from, ("reg", t) |
    ("load", v))]), loading evicted ones into registers of `dead` first. False when that fails."""
    op = w >> 24
    d = (w >> 4) & 0xF
    if op not in NO_C_FIELD and op not in COMPARES and 11 <= d <= 14:
        return False
    word = w
    loads = []
    free = [dead]

    def scratch(src):
        for x, s in loads:
            if x == src:
                return s
        for s in (7, 6, 5, 4, 3, 2, 1, 0):
            if free[0] & (1 << s):
                free[0] &= ~(1 << s)
                loads.append((src, s))
                return s
        return None

    for sh, r in const_reads(w):
        to = None
        for frm, t in mapping:
            if frm == r:
                to = t
                break
        if to is None:
            return False
        if to[0] == "reg" and sh == 4 and to[1] >= 12:
            t = scratch(to)
        elif to[0] == "reg":
            t = to[1]
        else:
            t = scratch(to)
        if t is None:
            return False
        word = (word & ~(0xF << sh)) | (t << sh)
    for src, s in loads:
        q = Program(MODE_FP32)
        if src[0] == "load":
            q.loadi(s, src[1])
        else:
            q.mov(src[1], s)
        for lw in q.body:
            if out and needs_nop(out[-1], lw):
                out.append(isa.SFPNOP)
            out.append(lw)
    if out and needs_nop(out[-1], word):
        out.append(isa.SFPNOP)
    out.append(word)
    return True


def prologue_constants(pro):
    """The constant loads of a unary template's prologue: SFPENCC, then per constant SFPLOADI L0 (one
    or two words) and SFPCONFIG reg. None for anything else."""
    encc = isa.sfpencc(3, 0, 0, 10)
    if not pro or pro[0] != encc:
        return None
    out = []
    l0 = 0
    for w in pro[1:]:
        op = w >> 24
        if op == 0x71 and (w >> 20) & 0xF == 0:
            imm = w & 0xFFFF
            m = (w >> 16) & 0xF
            if m == 0:
                l0 = imm << 16
            elif m == 2:
                l0 = imm
            elif m == 4:
                l0 = (imm - 0x10000 if imm & 0x8000 else imm) & 0xFFFFFFFF
            elif m == 8:
                l0 = (imm << 16) | (l0 & 0xFFFF)
            elif m == 10:
                l0 = (l0 & 0xFFFF0000) | imm
            else:
                return None
        elif op == 0x91:
            reg = (w >> 4) & 0xF
            if not 11 <= reg <= 14 or w != isa.sfpconfig(0, reg, 0):
                return None
            out.append((reg, l0))
        elif op == 0x8F:
            pass
        else:
            return None
    return out


def link(segs, mode):
    """Link single-op unary programs (slots filled in) into one chain program: the ops run in order on
    LReg 0 with the intermediate stored back to Dst between them. None when that fails."""
    load = isa.sfpload(L0, mode, 0, 0)
    store_last = isa.sfpstore(L0, mode, ADDRMOD_NEXT, 0)
    store = isa.sfpstore(L0, mode, 0, 0)
    parts = []
    for s in segs:
        b = s.body
        if len(b) < 2 or b[0] != load or b[-1] != store_last:
            return None
        inner = b[1:-1]
        consts = prologue_constants(s.prologue)
        if consts is None:
            return None
        parts.append((inner, consts, dead_before(inner)))
    values = []  # [value, uses, evictable]
    for inner, consts, dead in parts:
        for _, v in consts:
            if not any(x[0] == v for x in values):
                values.append([v, 0, True])
        for j, w in enumerate(inner):
            reads = const_reads(w)
            for _, r in reads:
                v = None
                for reg, cv in consts:
                    if reg == r:
                        v = cv
                        break
                if v is None:
                    return None
                x = None
                for y in values:
                    if y[0] == v:
                        x = y
                        break
                if x is None:
                    return None
                x[1] += 1
                if bin(dead[j]).count("1") < len(reads):
                    x[2] = False
    keep = [x[0] for x in values if not x[2]]
    if len(keep) > 4:
        return None
    rest = [x for x in values if x[2]]
    rest.sort(key=lambda x: -x[1])
    for x in rest:
        if len(keep) < 4:
            keep.append(x[0])
    merged = [x[0] for x in values if x[0] in keep]
    body = [load]
    for i, (inner, consts, dead) in enumerate(parts):
        mapping = []
        for r, v in consts:
            if v in merged:
                mapping.append((r, ("reg", 11 + merged.index(v))))
            else:
                mapping.append((r, ("load", v)))
        if i > 0:
            body.append(store)
        for j, w in enumerate(inner):
            if not _emit_renumbered(body, w, mapping, dead[j]):
                return None
    body.append(store_last)
    p = Program(mode)

    def pro(p):
        p.enable_all()
        for j, v in enumerate(merged):
            p.loadi(L0, v)
            p.emit(isa.sfpconfig(0, 11 + j, 0))
    p.in_prologue(pro)
    return tuple(p.prologue), tuple(body)


__all__ = ["Selected", "unary", "narrow", "binary", "rng_fill", "link", "discrete_key", "Params",
           "TABLE", "PATCHED", "LINKED", "BUILT"]

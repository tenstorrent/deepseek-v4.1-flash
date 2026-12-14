# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The back end: a traced `Graph` to instruction words (into an `asm.Program`, the emitter).

1. Clean-up. Dead nodes go; `a * b + c` fuses into one SFPMAD where the product has no other use
   (unless it was marked `V.rounded`).
2. Regions. Every `select(c, a, b)` is a predicated region: `b` is put in the result's register
   (its own register when this is `b`'s last use), then SFPPUSHC, the condition narrows the lanes,
   `a` is computed into that register, SFPPOPC. Nodes used only by `a` sink into the region (nested
   selects nest on the CC stack), so `a`'s last instruction writes the result register directly.
   Lane moves (SFPSHFT2 rotate / shift, SFPTRANSP) never sink: under predication they would write only
   the enabled lanes, and a later move would read the others.
   Later selects on the same condition join the region when their inputs are ready by then.
3. Constants. The four constant registers (11..14, loaded in the prologue) go to the constants and
   parameter slots that save the most body words; the fixed 0 / 1.0 / 0.8373 are free; any other
   constant is loaded right before its use (LReg 7) in the shortest SFPLOADI.
4. Allocation. One pass over the schedule with each value's last use known: a result takes a
   register an operand frees at that instruction (two-address forms: the tied operand's), hints
   place values the kernel needs in a fixed register (the unary datum in LReg 0). Under pressure a
   value whose operands are still live is dropped and recomputed at its next use
   (rematerialization, up to two levels deep), and inside a predicated region a value that dies
   before the region writes its result may live in the result's register (register lending).
   Running out of LRegs after that is an error (no spills to Dst; `build` retries with else-chains
   and region merging off first).

The hazard NOPs come from the emitter (`Program.emit`).
"""

import bisect
import os

from . import isa
from .asm import CC_EQ0, CC_GTE0, CC_LT0, CC_NE0, FIXED_CONSTANTS, L7, OutOfLRegs, Rejected
from .ir import (NONE, CcAnd, CcGt, CcLe, CcNot, CcSet, COND_OPS, Const, CopySgn, In, IAbs, IAdd,
                 IAddI, ISub, And, Arecip, Cast, ExExp, ExMan, Load, Lz, Mad, Max, Min, Mov, Mul24,
                 Not, Or, Out, Param, Pin, Sar, Select, SetExp, SetExpReg, SetManReg, SetSgn, Shl,
                 ShlReg, Store, StochRnd, Xor, args, SIDE_EFFECT_OPS, Rot, SwapC, SwapD, TOut, Transp,
                 LoadI, MulI, ArgSwap)
from .scalar import Scalar

ONE_BITS = 0x3F800000
TOP = 0
NEVER = (1 << 64) - 1  # usize::MAX
KEEP = NEVER - 1

# events: (kind, x)
EV_NODE, EV_BEGIN, EV_DONE, EV_ELSE, EV_END = range(5)

HOME_BODY = -1  # a constant loaded at each use (else: the constant register)

_DEBUG = bool(os.environ.get("TTR_SFPU_DEBUG"))


class Env:
    """What the program may use."""

    __slots__ = ("regs", "prologue_per_row", "merge_regions", "else_chains", "preserve")

    def __init__(self, regs, prologue_per_row=False, merge_regions=True, else_chains=True, preserve=()):
        # LRegs the allocator may hand out, in order of preference (never LReg 7, the constant
        # scratch). Live-in registers are added by their `ir.input` nodes.
        self.regs = list(regs)
        # the prologue runs once per row group (the binary kernel): a constant register costs as
        # much as body words
        self.prologue_per_row = prologue_per_row
        # join later selects on the same condition into one region
        self.merge_regions = merge_regions
        # lower `c1 ? a : (c2 ? a2 : b2)` as one region with SFPCOMPC
        self.else_chains = else_chains
        # LRegs the program must leave as it found them (an entry contract): never written, also
        # when a live-in value there dies
        self.preserve = tuple(preserve)

    def replace(self, **kw):
        e = Env(self.regs, self.prologue_per_row, self.merge_regions, self.else_chains, self.preserve)
        for k, v in kw.items():
            setattr(e, k, v)
        return e


class Region:
    __slots__ = ("cond", "parent", "depth", "selects", "merged_into")

    def __init__(self, cond, parent, depth, selects):
        self.cond = cond
        self.parent = parent
        self.depth = depth
        self.selects = selects
        self.merged_into = None


def loadi_len(b):
    return 1 if (b & 0xFFFF == 0 or b < 0x10000 or b >= 0xFFFF8000) else 2


def _is_leaf_const(nd):
    return nd[0] == Const or nd[0] == Param


SIMPLE_REMAT = frozenset((Mad, Mov, SetSgn, IAddI, Shl, Sar, Not, Lz, ExExp, ExMan, SetExp, Cast, IAbs,
                          Arecip, Mul24, LoadI))


class Comp:
    def __init__(self, g, env):
        self.g = g
        self.nodes = list(g.nodes)
        self.live = []
        self.uses = []
        self.users = []
        self.owner = []
        self.cond_ctx = []
        self.regions = []
        self.region_of = []
        self.else_of = []
        self.else_parent = []
        self.root_of = []
        self.events = []
        self.pos_of_node = []
        self.pos_begin = []
        self.last_use = []
        self.use_pos = []
        self.write_first = []
        self.evicted = []
        self.remat_at = []
        self.protect = []
        self.pos = 0
        self.open_selects = []
        self.lent_from = [None] * 8
        self.home = []
        self.hint = []
        self.reg_of = []
        self.holder = [None] * 8
        self.alias = []
        self.pinned = [False] * 8
        self.allowed = [False] * 8
        self.pref = list(env.regs)
        self.extra_pops = []
        self.depth = 0
        self.max_depth = 0
        self.ccfused = set()  # SFPIADDs whose only use is a sign condition: one SFPIADD that sets the CC

    def n(self, i):
        return self.nodes[i]

    def is_const(self, i, b):
        nd = self.nodes[i]
        return nd[0] == Const and nd[4] == b

    def is_leaf(self, i):
        """A value read from a register it does not own (constants, parameters, caller constant registers)."""
        nd = self.nodes[i]
        op = nd[0]
        return op == Const or op == Param or (op == In and nd[4] >= 8)

    def mark_live(self):
        n = len(self.nodes)
        live = [False] * n
        nodes = self.nodes
        for i in range(n - 1, -1, -1):
            nd = nodes[i]
            if nd[0] in SIDE_EFFECT_OPS:
                live[i] = True
            if live[i] and nd[0] != Pin:
                for a in args(nd):
                    live[a] = True
        uses = [0] * n
        for i in range(n):
            if live[i]:
                for a in args(nodes[i]):
                    uses[a] += 1
        self.live = live
        self.uses = uses

    def fuse(self):
        """`a * b + c` with an unshared product: one SFPMAD."""
        g = self.g

        def is_product(i):
            p = self.nodes[i]
            return (p[0] == Mad and self.is_const(p[3], 0) and p[4] & 14 == 0 and self.uses[i] == 1
                    and not g.keep[i] and not g.pro[i])

        for i in range(len(self.nodes)):
            if not self.live[i]:
                continue
            nd = self.nodes[i]
            if nd[0] != Mad or not self.is_const(nd[2], ONE_BITS) or g.pro[i] or nd[4] & 12:
                continue
            na, nc = nd[4] & 1 != 0, nd[4] & 2 != 0
            if is_product(nd[3]):
                p = self.nodes[nd[3]]
                fused = (p, nd[3], nd[1], (p[4] & 1 != 0) ^ nc, na)
            elif is_product(nd[1]):
                p = self.nodes[nd[1]]
                fused = (p, nd[1], nd[3], (p[4] & 1 != 0) ^ na, nc)
            else:
                fused = None
            if fused is not None:
                p, pid, add, neg_prod, neg_add = fused
                self.nodes[i] = (Mad, p[1], p[2], add, int(neg_prod) | (int(neg_add) << 1))
                self.uses[pid] = 0
                self.live[pid] = False
        self.mark_live()

    def find(self, b):
        while b != TOP:
            m = self.regions[b - 1].merged_into
            if m is None:
                return b
            b = m
        return TOP

    def parent(self, b):
        return self.find(self.regions[b - 1].parent)

    def rdepth(self, b):
        return 0 if b == TOP else self.regions[b - 1].depth

    def lca(self, a, b):
        a, b = self.find(a), self.find(b)
        while a != b:
            if self.rdepth(a) >= self.rdepth(b):
                a = TOP if a == TOP else self.parent(a)
            else:
                b = self.parent(b)
        return a

    def fuse_cc(self):
        """A sign condition on `x + imm` (SFPIADD) with no other use of the sum: the SFPIADD sets the lane
        flags itself (instr_mod1 CC modes), as tt-lab's `with sfpiadd(test, imm, cc=...)`."""
        for c in range(len(self.nodes)):
            nd = self.nodes[c]
            if not self.live[c] or nd[0] != CcSet or nd[4] not in (0, 4):
                continue
            x = nd[1]
            if self.nodes[x][0] == IAddI and self.uses[x] == 1:
                self.ccfused.add(x)

    def build_users(self):
        n = len(self.nodes)
        users = [[] for _ in range(n)]
        for i in range(n):
            if not self.live[i]:
                continue
            for k, a in enumerate(args(self.nodes[i])):
                users[a].append((i, k))
        self.users = users

    def regions_pass(self):
        """Owner block of every node (the innermost region all its uses are in) and the regions."""
        n = len(self.nodes)
        self.owner = [TOP] * n
        self.cond_ctx = [TOP] * n
        self.region_of = [0] * n
        g = self.g
        for i in range(n - 1, -1, -1):
            if not self.live[i]:
                continue
            nd = self.nodes[i]
            if nd[0] in COND_OPS:
                ctx = None
                for u, _ in self.users[i]:
                    c = self.cond_ctx[u] if self.nodes[u][0] in COND_OPS else self.owner[u]
                    ctx = c if ctx is None else self.lca(ctx, c)
                self.cond_ctx[i] = TOP if ctx is None else ctx
                continue
            op = nd[0]
            # (lane moves: a rotate / shift under predication writes only the enabled lanes, so a value moved
            # across lanes, and every value it moves, is computed unpredicated)
            pinned_op = op in (In, Const, Param, Load, Store, Out, Pin, Transp, TOut, ArgSwap, Rot)
            own = TOP
            if not pinned_op and not g.pro[i]:
                ctx = None
                for u, k in self.users[i]:
                    un = self.nodes[u]
                    uop = un[0]
                    if uop == Select and k == 1:
                        c = self.region_of[u]
                    elif uop == Select:
                        c = self.owner[u]
                    elif uop in (Store, Out, Pin):
                        c = TOP
                    elif uop in COND_OPS:
                        c = self.cond_ctx[u]
                    else:
                        c = self.owner[u]
                    ctx = c if ctx is None else self.lca(ctx, c)
                own = TOP if ctx is None else ctx
            self.owner[i] = own
            if op == Select:
                depth = self.rdepth(own) + 1
                self.regions.append(Region(nd[1], own, depth, [i]))
                self.region_of[i] = len(self.regions)

    def in_subtree(self, blk, b):
        while True:
            blk = self.find(blk)
            if blk == b:
                return True
            if blk == TOP:
                return False
            blk = self.parent(blk)

    def anchor(self, r):
        return self.regions[r - 1].selects[0]

    def merge(self):
        """Join later selects on the same condition into earlier regions."""
        nr = len(self.regions)
        order = sorted(range(1, nr + 1), key=self.anchor)
        regs = self.regions
        for idx, r1 in enumerate(order):
            if regs[r1 - 1].merged_into is not None:
                continue
            a1 = self.anchor(r1)
            for r2 in order[idx + 1:]:
                if (regs[r2 - 1].merged_into is not None or regs[r2 - 1].cond != regs[r1 - 1].cond
                        or self.find(regs[r2 - 1].parent) != self.find(regs[r1 - 1].parent)):
                    continue
                if self.can_join(r1, a1, r2):
                    s2 = self.anchor(r2)
                    regs[r2 - 1].merged_into = r1
                    regs[r1 - 1].selects.append(s2)

    def can_join(self, r1, a1, r2):
        s2 = self.anchor(r2)
        sel1 = self.regions[r1 - 1].selects

        def ready(x):
            return x < a1 or self.is_leaf(x) or x in sel1

        b2 = self.nodes[s2][3]
        if not ready(b2):
            return False
        a2 = self.nodes[s2][2]
        if not self.in_subtree(self.owner[a2], r2) and not ready(a2):
            return False
        for i in range(a1 + 1, s2):
            if not self.live[i] or self.nodes[i][0] in COND_OPS or self.is_leaf(i):
                continue
            if self.in_subtree(self.owner[i], r2):
                for x in args(self.nodes[i]):
                    if not ready(x) and not self.in_subtree(self.owner[x], r2) and self.nodes[x][0] not in COND_OPS:
                        return False
        return True

    def schedule(self, env):
        """The schedule: trace order, regions placed at their first select."""
        n = len(self.nodes)
        nb = len(self.regions) + 1
        items = [[] for _ in range(nb)]
        self.root_of = [NONE] * n
        self.else_of = [0] * nb
        self.else_parent = [0] * nb
        g = self.g
        for r in range(1, nb):
            reg = self.regions[r - 1]
            if (not env.else_chains or reg.merged_into is not None or len(reg.selects) != 1
                    or not self.simple_cond(reg.cond)):
                continue
            s = reg.selects[0]
            b = self.nodes[s][3]
            if self.nodes[b][0] != Select or self.uses[b] != 1 or g.pro[b]:
                continue
            r2 = self.region_of[b]
            reg2 = self.regions[r2 - 1]
            if (reg2.merged_into is not None or len(reg2.selects) != 1 or reg2.cond == reg.cond
                    or self.find(reg2.parent) != self.find(reg.parent) or self.else_of[r2] != 0
                    or self.else_parent[r] != 0):
                continue
            self.else_of[r] = r2
            self.else_parent[r2] = r
        for i in range(n):
            if not self.live[i] or g.pro[i]:
                continue
            nd = self.nodes[i]
            op = nd[0]
            if op in COND_OPS or op == Const or op == Param or op == In or op == Pin or i in self.ccfused:
                continue
            blk = self.find(self.owner[i])
            if op == Select:
                r = self.find(self.region_of[i])
                items[r].append((i, (EV_DONE, i), 1))
                if self.region_of[i] == r:
                    ep = self.else_parent[r]
                    if ep != 0:
                        outer = self.regions[ep - 1].selects[0]
                        items[ep].append((outer, (EV_ELSE, r), 2))
                        self.root_of[i] = outer
                    else:
                        parent = self.find(self.regions[r - 1].parent)
                        items[parent].append((i, (EV_BEGIN, r), 0))
                a = nd[2]
                if (not self.is_leaf(a) and self.nodes[a][0] != In and self.find(self.owner[a]) == r
                        and not g.pro[a]):
                    self.root_of[a] = i
            else:
                items[blk].append((i, (EV_NODE, i), 0))
        for it in items:
            it.sort(key=lambda t: (t[0], t[2]))
        events = []
        self._flatten(items, TOP, events)
        self.events = events

    def _flatten(self, items, b, out):
        for _, e, _ in items[b]:
            kind = e[0]
            if kind == EV_BEGIN:
                out.append(e)
                self._flatten(items, e[1], out)
                out.append((EV_END, e[1]))
            elif kind == EV_ELSE:
                out.append(e)
                self._flatten(items, e[1], out)
            else:
                out.append(e)

    def simple_cond(self, c):
        nd = self.nodes[c]
        if nd[0] == CcAnd:
            return self.simple_cond(nd[1]) and self.simple_cond(nd[2])
        if nd[0] == CcNot:
            return self.nodes[nd[1]][0] not in (CcAnd, CcNot)
        return True

    def eff_b(self, s, r):
        """The value a select leaves on the lanes where its condition fails."""
        b = self.nodes[s][3]
        if self.nodes[b][0] == Select and b in self.regions[r - 1].selects:
            return self.eff_b(b, r)
        r2 = self.else_of[r] if r < len(self.else_of) else 0
        if r2 != 0 and self.regions[r2 - 1].selects[0] == b:
            return self.eff_b(b, r2)
        return b

    def cond_leaves(self, c, out):
        v = []
        self.cond_operands(c, v)
        out.extend(x for x, _ in v)

    def cond_operands(self, c, out):
        nd = self.nodes[c]
        op = nd[0]
        if op == CcAnd:
            self.cond_operands(nd[1], out)
            self.cond_operands(nd[2], out)
        elif op == CcNot:
            self.cond_operands(nd[1], out)
        elif op == CcSet:
            x = nd[1]
            out.append((self.nodes[x][1] if x in self.ccfused else x, False))
        else:
            out.append((nd[1], True))
            out.append((nd[2], False))

    def _event_reads(self, e):
        kind, x = e
        xs = []
        if kind == EV_NODE:
            xs.extend(args(self.nodes[x]))
        elif kind == EV_BEGIN:
            for s in self.regions[x - 1].selects:
                xs.append(self.eff_b(s, x))
            self.cond_leaves(self.regions[x - 1].cond, xs)
        elif kind == EV_DONE:
            a = self.nodes[x][2]
            if self.root_of[a] != x:
                xs.append(a)
        elif kind == EV_ELSE:
            self.cond_leaves(self.regions[x - 1].cond, xs)
        return xs

    def liveness(self):
        n = len(self.nodes)
        last_use = [NEVER] * n
        self.pos_of_node = [NEVER] * n
        self.pos_begin = [NEVER] * (len(self.regions) + 1)
        use_pos = [[] for _ in range(n)]

        def use_at(x, pos):
            e = last_use[x]
            if e == NEVER or e < pos:
                last_use[x] = pos

        for pos, e in enumerate(self.events):
            kind, x = e
            if kind == EV_NODE:
                self.pos_of_node[x] = pos
                for a in args(self.nodes[x]):
                    use_at(a, pos)
            elif kind == EV_BEGIN:
                r = x
                self.pos_begin[r] = pos
                for s in list(self.regions[r - 1].selects):
                    self.pos_of_node[s] = pos
                    use_at(self.eff_b(s, r), pos)
                leaves = []
                self.cond_leaves(self.regions[r - 1].cond, leaves)
                for y in leaves:
                    use_at(y, pos)
            elif kind == EV_DONE:
                a = self.nodes[x][2]
                if self.root_of[a] != x:
                    use_at(a, pos)
            elif kind == EV_ELSE:
                s2 = self.regions[x - 1].selects[0]
                self.pos_of_node[s2] = pos
                leaves = []
                self.cond_leaves(self.regions[x - 1].cond, leaves)
                for y in leaves:
                    use_at(y, pos)
        self.last_use = last_use
        for pos, e in enumerate(self.events):
            for y in self._event_reads(e):
                u = use_pos[y]
                if not u or u[-1] != pos:
                    u.append(pos)
        self.use_pos = use_pos
        self.first_writes()
        g = self.g
        for i in range(n - 1, -1, -1):
            t = self.root_of[i]
            if t == NONE or not self.live[i] or self.nodes[i][0] != Select:
                continue
            b = self.nodes[i][3]
            bn = self.nodes[b]
            if (not self.is_leaf(b) and bn[0] not in (In, Load, Pin) and self.root_of[b] == NONE and not g.pro[b]
                    and self.find(self.owner[b]) == self.find(self.region_of[t])
                    and self.last_use[b] <= self.write_first[i]):
                self.root_of[b] = t
        self.first_writes()
        for i in range(n):
            if self.live[i] and (self.nodes[i][0] == Pin or g.pro[i]):
                self.last_use[i] = KEEP

    def first_writes(self):
        n = len(self.nodes)
        wf = [NEVER] * n
        for pos, (kind, x) in enumerate(self.events):
            if kind == EV_DONE:
                wf[x] = pos
        for v in range(n):
            s = self.root_of[v]
            if s != NONE and self.live[v]:
                p = self.pos_of_node[v]
                if p < wf[s]:
                    wf[s] = p
        self.write_first = wf

    def write_pos(self, s):
        return self.write_first[s]

    def hints(self):
        n = len(self.nodes)
        hint = [None] * n
        self.hint = hint
        for i in range(n - 1, -1, -1):
            if not self.live[i]:
                continue
            nd = self.nodes[i]
            op = nd[0]
            if op == Out:
                hint[nd[1]] = nd[4]
            elif op == Store and nd[3] != NONE:
                if hint[nd[1]] is None:
                    hint[nd[1]] = nd[3]
            elif op == Transp:
                # each operand where the transpose wants it (a value transposed once)
                for k, x in enumerate(nd[5]):
                    if (x != NONE and not self.is_leaf(x) and hint[x] is None
                            and all(u == i for u, _ in self.users[x])):
                        hint[x] = k  # its first place (copies go to the others)
            elif op == ArgSwap:
                for k, x in zip((0, 1, 4, 5), nd[5]):
                    if not self.is_leaf(x) and hint[x] is None:
                        hint[x] = k
            h = hint[i]
            if h is None:
                continue

            def pass_(x):
                if not self.is_leaf(x) and self.uses[x] == 1 and hint[x] is None:
                    hint[x] = h

            if op == Select:
                b = nd[3]
                only_here = all(u == i or self.nodes[u][0] in COND_OPS for u, _ in self.users[b])
                if not self.is_leaf(b) and only_here and hint[b] is None:
                    hint[b] = h
            elif op in (Mad, Mov, SetSgn, IAddI, Shl, Sar, Not, Cast):
                pass_(nd[1])
            elif op in (IAdd, And, Or, Xor, Min, Max):
                pass_(nd[1])
                pass_(nd[2])
            elif op in (CopySgn, SetExpReg, SetManReg, ISub):
                pass_(nd[2])
            elif op == ShlReg:
                pass_(nd[1])

    def homes(self, p, env):
        """Constant registers for the constants / parameters that save the most."""
        n = len(self.nodes)
        self.home = [None] * n
        benefit = [0] * n

        def cost(x):
            nd = self.nodes[x]
            return 2 if nd[0] == Param else loadi_len(nd[4])

        def fixed(x):
            nd = self.nodes[x]
            if nd[0] != Const:
                return None
            for r, b in FIXED_CONSTANTS:
                if b == nd[4]:
                    return r
            return None

        for kind, x in self.events:
            if kind == EV_NODE:
                for y in args(self.nodes[x]):
                    if _is_leaf_const(self.nodes[y]):
                        benefit[y] += cost(y)
            elif kind == EV_BEGIN:
                for s in self.regions[x - 1].selects:
                    b = self.eff_b(s, x)
                    if _is_leaf_const(self.nodes[b]):
                        benefit[b] += cost(b) - 1
                leaves = []
                self.cond_operands(self.regions[x - 1].cond, leaves)
                for y, vd in leaves:
                    if _is_leaf_const(self.nodes[y]):
                        benefit[y] += cost(y) - int(vd)
            elif kind == EV_DONE:
                a = self.nodes[x][2]
                if _is_leaf_const(self.nodes[a]):
                    benefit[a] += cost(a) - 1
            elif kind == EV_ELSE:
                leaves = []
                self.cond_operands(self.regions[x - 1].cond, leaves)
                for y, vd in leaves:
                    if _is_leaf_const(self.nodes[y]):
                        benefit[y] += cost(y) - int(vd)
        cands = []
        for i in range(n):
            nd = self.nodes[i]
            if not self.live[i] or not _is_leaf_const(nd):
                continue
            r = fixed(i)
            if r is not None:
                self.home[i] = r
                continue
            if benefit[i] == 0:
                continue
            if nd[0] == Const:
                r = p.caller_const(nd[4])
                if r is not None:
                    self.home[i] = r
                    continue
            prologue_cost = cost(i) + 1 if env.prologue_per_row else 0
            cands.append((benefit[i] - prologue_cost, i))
        cands.sort(key=lambda t: (-t[0], t[1]))
        for b, i in cands:
            if b > 0:
                r = p.take_const_reg()
                if r is not None:
                    nd = self.nodes[i]
                    if nd[0] == Param:
                        p.prologue_param(r, nd[4])
                    else:
                        p.prologue_const(r, nd[4])
                    self.home[i] = r
                    continue
            self.home[i] = HOME_BODY

    # ---- allocation and emission ---------------------------------------------------------------

    def free_reg(self, prefer, avoid):
        if prefer is not None and prefer < 8 and self.allowed[prefer] and self.holder[prefer] is None \
                and prefer not in avoid:
            return prefer
        for r in self.pref:
            if self.allowed[r] and self.holder[r] is None and r not in avoid:
                return r
        return None

    def remat_ok_ex(self, v, nxt, extend):
        return self.remat_depth(v, nxt, extend, 2)

    def remat_depth(self, v, nxt, extend, depth):
        nd = self.nodes[v]
        if nd[0] not in SIMPLE_REMAT or self.root_of[v] != NONE or self.g.pro[v]:
            return False
        for x in args(nd):
            if self.is_leaf(x):
                continue
            lu = self.last_use[x]
            if lu != NEVER and lu >= nxt:
                continue
            if extend and self.held(x):
                continue
            if extend and depth > 0 and self.remat_depth(x, nxt, extend, depth - 1):
                continue
            return False
        return True

    def plan_remat(self, v, nxt):
        for x in args(self.nodes[v]):
            if self.is_leaf(x):
                continue
            lu = self.last_use[x]
            if lu != NEVER and lu >= nxt:
                continue
            if self.held(x):
                self.last_use[x] = nxt
            else:
                self.evicted[x] = True
                self.reg_of[x] = None
                self.last_use[x] = nxt
                self.plan_remat(x, nxt)
            u = self.use_pos[x]
            i = bisect.bisect_left(u, nxt)
            if i == len(u) or u[i] != nxt:
                u.insert(i, nxt)

    def held(self, x):
        if self.alias[x] or self.evicted[x]:
            return False
        r = self.reg_of[x]
        return r is not None and r < 8 and self.holder[r] == x and not self.pinned[r]

    def lendable(self, r, life):
        s = self.holder[r]
        if s is None:
            return None
        if s == NONE or s not in self.open_selects or self.lent_from[r] is not None or self.pinned[r]:
            return None
        w = self.write_first[s]
        if w == NEVER or self.pos >= w or life > w:
            return None
        for v, rv in enumerate(self.reg_of):
            if rv == r and v != s and self.live[v] and self.last_use[v] != NEVER and self.last_use[v] >= self.pos:
                return None
        return s

    def lent_ok(self, r, life):
        s = self.lent_from[r]
        return True if s is None else life <= self.write_first[s]

    def unlend(self, r):
        s = self.lent_from[r]
        if s is not None:
            self.lent_from[r] = None
            lu = self.last_use[s]
            live = (lu != NEVER and lu > self.pos) or s in self.open_selects
            self.holder[r] = s if live else None

    def grab(self, prefer, avoid):
        return self.grab_for(prefer, avoid, self.pos)

    def grab_for(self, prefer, avoid, life):
        r = self.free_reg(prefer, avoid)
        if r is not None:
            return r
        if life == NEVER:
            life = self.pos
        for r in range(8):
            if not self.allowed[r] or r in avoid:
                continue
            s = self.lendable(r, life)
            if s is not None:
                self.lent_from[r] = s
                self.holder[r] = None
                return r
        pos = self.pos
        best = None
        for extend in (False, True):
            if best is not None:
                break
            for r in range(8):
                v = self.holder[r]
                if v is None:
                    continue
                if v == NONE or not self.allowed[r] or self.pinned[r] or r in avoid:
                    continue
                if self.alias[v] or v in self.protect or self.reg_of[v] != r:
                    continue
                nxt = None
                for u in self.use_pos[v]:
                    if u > pos:
                        nxt = u
                        break
                if nxt is None:
                    continue
                if not self.remat_ok_ex(v, nxt, extend):
                    continue
                if best is None or nxt > best[0]:
                    best = (nxt, r, v)
        if best is None and _DEBUG:
            for r in range(8):
                v = self.holder[r]
                if v is not None:
                    print(f"  L{r}: {'temp' if v == NONE else v}")
        if best is None:
            raise OutOfLRegs()
        nxt, r, v = best
        self.plan_remat(v, nxt)
        self.holder[r] = None
        self.reg_of[v] = None
        self.evicted[v] = True
        return r

    def ensure(self, p, x):
        """x in a register (recomputed if it was evicted)."""
        if self.is_leaf(x) or not self.evicted[x] or self.reg_of[x] is not None:
            return
        nd = self.nodes[x]
        xs = args(nd)
        saved = len(self.protect)
        self.protect.extend(xs)
        self.protect.append(x)
        for a in xs:
            self.ensure(p, a)
        d = self.grab_for(self.hint[x], (), self.last_use[x])
        self.holder[d] = x
        self.reg_of[x] = d
        temps = []
        regs = self.operands(p, xs, None, temps)
        self.insn(p, nd, d, regs)
        self.free_temps(temps)
        del self.protect[saved:]
        self.evicted[x] = False
        for a in xs:
            if not self.is_leaf(a) and self.last_use[a] == self.pos and a not in self.protect:
                self.release(a)
        if self.depth > 0:
            self.remat_at.append((x, self.depth))

    def alloc(self, v, avoid):
        r = self.grab_for(self.hint[v], avoid, self.last_use[v])
        self.holder[r] = v
        self.reg_of[v] = r
        return r

    def release(self, v):
        if self.alias[v]:
            return
        r = self.reg_of[v]
        if r is not None and r < 8 and self.holder[r] == v and not self.pinned[r]:
            self.holder[r] = None
            self.unlend(r)

    def release_dying(self, pos, ids):
        for x in ids:
            if self.last_use[x] == pos:
                self.release(x)

    def load_leaf(self, p, x, d):
        nd = self.nodes[x]
        op = nd[0]
        if op == Param:
            p.loadi_slot(d, nd[4])
        elif op == Const:
            p.loadi(d, nd[4])
        elif op == In:
            p.mov(nd[4], d)
        else:
            raise AssertionError("load_leaf")

    def leaf_reg(self, x):
        nd = self.nodes[x]
        if nd[0] == In:
            return nd[4]
        h = self.home[x]
        if h is not None and h != HOME_BODY:
            return h
        return None

    def materialize(self, p, x, d):
        if self.is_leaf(x):
            r = self.leaf_reg(x)
            if r is not None:
                p.mov(r, d)
            else:
                self.load_leaf(p, x, d)
        else:
            r = self.reg_of[x]
            assert r is not None, "value has a register"
            p.mov(r, d)

    def evict(self, p, r):
        w = self.holder[r]
        if w is not None:
            assert self.depth == 0, "register move inside a predicated region"
            f = self.grab_for(None, (r,), NEVER)
            p.mov(r, f)
            self.holder[f] = w
            self.holder[r] = None
            for v in range(len(self.reg_of)):
                if self.reg_of[v] == r:
                    self.reg_of[v] = f

    def operands(self, p, xs, spare, temps):
        out = []
        loaded = []
        l7 = True
        for x in xs:
            if self.is_leaf(x):
                r = self.leaf_reg(x)
                if r is not None:
                    out.append(r)
                    continue
                found = None
                for y, ry in loaded:
                    if y == x:
                        found = ry
                        break
                if found is not None:
                    out.append(found)
                    continue
                if l7 and self.holder[7] is None:
                    l7 = False
                    r = 7
                elif spare is not None:
                    r = spare
                    spare = None
                else:
                    r = self.grab(None, ())
                    self.holder[r] = NONE
                    temps.append(r)
                self.load_leaf(p, x, r)
                loaded.append((x, r))
                out.append(r)
            else:
                r = self.reg_of[x]
                if r is None:
                    raise AssertionError(f"node {x} has no register")
                out.append(r)
        return out

    def free_temps(self, temps):
        for t in temps:
            self.holder[t] = None
            self.unlend(t)

    def dest(self, i, pos, xs, tied):
        s = self.root_of[i]
        if s != NONE:
            r = self.reg_of[s]
            assert r is not None, "select register"
            self.reg_of[i] = r
            self.alias[i] = True
            return r, False
        life = self.last_use[i]
        if life == NEVER:
            life = pos

        def dies(x):
            if self.is_leaf(x) or self.last_use[x] != pos or self.alias[x]:
                return False
            r = self.reg_of[x]
            return r is not None and r < 8 and self.allowed[r] and self.holder[r] == x and not self.pinned[r] and self.lent_ok(r, life)

        hint = self.hint[i]
        if tied is not None:
            x = xs[tied]
            if dies(x):
                r = self.reg_of[x]
                self.holder[r] = i
                self.reg_of[i] = r
                return r, False
            avoid = [self.reg_of[a] for a in xs if not self.is_leaf(a) and self.reg_of[a] is not None]
            r = self.grab_for(hint, avoid, self.last_use[i])
            self.holder[r] = i
            self.reg_of[i] = r
            return r, False
        best = None
        for x in xs:
            if dies(x):
                r = self.reg_of[x]
                if best is None or r == hint:
                    best = r
        if best is not None:
            r = best
            if hint is None or hint == r or self.holder[hint] is not None or not self.allowed[hint]:
                self.holder[r] = i
                self.reg_of[i] = r
                return r, False
        r = self.grab_for(hint, (), self.last_use[i])
        self.holder[r] = i
        self.reg_of[i] = r
        return r, True

    def emit_node(self, p, i, pos):
        nd = self.nodes[i]
        op = nd[0]
        xs = args(nd)
        temps = []
        if op == Load:
            if nd[3] != NONE:
                r = nd[3]
                self.evict(p, r)
                self.holder[r] = i
                self.reg_of[i] = r
            else:
                r = self.dest(i, pos, (), None)[0]
            p.load_ex(r, nd[4] & 0xFF, (nd[4] >> 8) & 0x1FFF, (nd[4] >> 24) & 7)
            p.mark(self.g.sym.get(i))
        elif op == Store or op == Out:
            want = nd[4] if op == Out else (nd[3] if nd[3] != NONE else None)
            x = nd[1]
            if want is not None:
                w = want
                have = None if self.is_leaf(x) else self.reg_of[x]
                if have != w:
                    self.evict(p, w)
                    self.materialize(p, x, w)
                    if not self.is_leaf(x):
                        self.release(x)
                        self.alias[x] = False
                        self.reg_of[x] = w
                        self.holder[w] = x
                    else:
                        self.holder[w] = i
                r = w
            else:
                r = self.operands(p, (x,), None, temps)[0]
                if r >= (12 if p.precise_gaps and op == Store else 8):  # SFPSTORE reads LRegs 0..11
                    p.mov(r, L7)
                    r = 7
            if op == Store:
                p.store_ex(r, nd[4] & 0xFF, (nd[4] >> 8) & 0x1FFF, (nd[4] >> 31) != 0, (nd[4] >> 24) & 7)
                p.mark(self.g.sym.get(i))
            else:
                self.pinned[r] = True
            self.free_temps(temps)
            self.release_dying(pos, xs)
            if op == Store and self.is_leaf(x) and want is not None:
                self.holder[r] = None
            return
        elif op in (Min, Max, SwapD, SwapC):
            self.emit_swap(p, i, pos)
            return
        elif op == Transp:
            self.emit_transp(p, i, pos)
            return
        elif op == ArgSwap:
            self.emit_argswap(p, i, pos)
            return
        elif op == TOut:
            # placed by its transpose
            if self.last_use[i] == NEVER:
                self.release(i)
            return
        else:
            if op in (CopySgn, SetExpReg, SetManReg, ISub):
                tied = 1
            elif op == MulI:
                tied = 0
            elif op == ShlReg:
                tied = 0
            elif op in (IAdd, And, Or, Xor):
                def dies(x):
                    return not self.is_leaf(x) and self.last_use[x] == pos and not self.alias[x]
                if self.is_leaf(xs[0]) or (not dies(xs[0]) and dies(xs[1]) and not self.is_leaf(xs[1])):
                    tied = 1
                else:
                    tied = 0
            else:
                tied = None
            d, spare = self.dest(i, pos, xs, tied)
            if spare and tied is None and not any(not self.is_leaf(a) and self.reg_of[a] == d for a in xs):
                spare = d
            else:
                spare = None
            if tied is not None:
                others = [a for j, a in enumerate(xs) if j != tied]
                tied_x = xs[tied]
            else:
                others = list(xs)
                tied_x = None
            regs = self.operands(p, others, spare, temps)
            fin = None
            if tied_x is not None:
                have = None if self.is_leaf(tied_x) else self.reg_of[tied_x]
                if have != d:
                    if d in regs:
                        t = self.grab(None, ())
                        self.holder[t] = NONE
                        temps.append(t)
                        fin = d
                        d = t
                    self.materialize(p, tied_x, d)
            self.insn(p, nd, d, regs)
            if fin is not None:
                p.mov(d, fin)
        self.free_temps(temps)
        self.release_dying(pos, xs)
        if self.last_use[i] == NEVER:
            self.release(i)

    def insn(self, p, nd, d, regs):
        c0 = regs[0] if regs else 0
        op = nd[0]
        imm = nd[4]
        if op == Mad and imm & 4:  # SFPADD: VA = 1.0
            p.emit(isa.sfpadd(10, c0, regs[2], d, imm & 3))
        elif op == Mad and imm & 8:  # SFPMUL: VC = 0
            p.emit(isa.sfpmul(c0, regs[1], 9, d, imm & 1))
        elif op == Mad:
            p.mad_ex(c0, regs[1], regs[2], d, imm & 1 != 0, imm & 2 != 0)
        elif op == Mov:
            if imm == 1:
                p.neg(c0, d)
            else:
                p.mov(c0, d)
        elif op == SetSgn:
            p.setsgn(c0, d, imm)
        elif op == CopySgn:
            p.copysgn(c0, d)
        elif op == IAbs:
            p.iabs(c0, d)
        elif op == Arecip:
            p.recip_approx(c0, d)
        elif op == ExExp:
            p.exexp_ex(c0, d, imm == 1)
        elif op == ExMan:
            p.exman_ex(c0, d, imm == 1)
        elif op == SetExp:
            p.setexp_imm(c0, d, imm)
        elif op == SetExpReg:
            p.setexp_reg(c0, d)
        elif op == SetManReg:
            p.setman_reg(c0, d)
        elif op == IAddI:
            if isinstance(imm, Scalar):
                p._std("sfpiadd", 0, c0, d, 5)
                p.mark({"imm12_math": imm & 0xFFF})
            else:
                p.iadd_imm(c0, d, _i32(imm))
        elif op == LoadI:
            if isinstance(imm, Scalar):
                p.emit(isa.sfploadi(d, 8, 0))
                p.mark({"imm16": imm >> 16})
                p.emit(isa.sfploadi(d, 10, 0))
                p.mark({"imm16": imm & 0xFFFF})
            else:
                p.loadi(d, imm)
        elif op == MulI:
            p.emit(isa.sfpmuli(imm, d, 0))
        elif op == IAdd:
            p.iadd(c0, d)
        elif op == ISub:
            p.isub(c0, d)
        elif op == Shl:
            p.shl(c0, d, _i32(imm))
        elif op == Sar:
            p.sar(c0, d, _i32(imm))
        elif op == ShlReg:
            p.shl_reg(c0, d)
        elif op == And:
            p.and_(c0, d)
        elif op == Or:
            p.or_(c0, d)
        elif op == Xor:
            p.xor(c0, d)
        elif op == Not:
            p.not_(c0, d)
        elif op == Lz:
            p.lz(c0, d)
        elif op == Cast:
            p.emit(isa.sfpcast(c0, d, imm))
        elif op == StochRnd:
            p.emit(isa.sfp_stoch_rnd(imm >> 8, 0, 9, c0, d, imm & 0xFF))
        elif op == Mul24:
            p.mul24(c0, regs[1], d, imm == 1)
        elif op == Rot:
            p.emit(isa.sfpshft2(0, c0, d, 4 if imm else 3))  # (imm 1: the lane shift)
        else:
            raise AssertionError(f"emit op {op}")

    def emit_swap(self, p, i, pos):
        """Min / max: one SFPSWAP leaves min in VD and max in VC (both results, if both are used)."""
        nd = self.nodes[i]
        a, b = nd[1], nd[2]
        if self.reg_of[i] is not None:
            self.release_dying(pos, (a, b))
            return
        partner_op = {Min: Max, Max: Min, SwapD: SwapC, SwapC: SwapD}[nd[0]]
        partner = None
        for j, m in enumerate(self.nodes):
            if self.live[j] and m[0] == partner_op and ((m[1], m[2]) == (a, b) or (m[1], m[2]) == (b, a)) \
                    and (partner_op in (Min, Max) or m[4] == nd[4]):
                partner = j
                break
        partner_pos = self.pos_of_node[partner] if partner is not None else pos
        if p.precise_gaps and partner is None and nd[0] in (Min, Max) and self.depth == 0:
            # min / max against a constant register: it is VC (SFPSWAP does not write LRegs >= 8), the
            # other value VD, which gets the min (mode 1) or the max (mode 9)
            ka = self.leaf_reg(a) if self.is_leaf(a) else None
            kb = self.leaf_reg(b) if self.is_leaf(b) else None
            k, x = (ka, b) if ka is not None and ka >= 8 else (kb, a) if kb is not None and kb >= 8 else (None, None)
            if k is not None and not self.is_leaf(x):
                r = self.reg_of[x]
                if (self.last_use[x] <= pos and not self.alias[x] and r is not None and r < 8 and self.allowed[r] and self.holder[r] == x
                        and not self.pinned[r]):
                    self.holder[r] = None
                    vd = r
                else:
                    vd = self.grab_for(self.hint[i], (), self.last_use[i])
                    p.mov(r, vd)
                p._std("sfpswap", 0, k, vd, 1 if nd[0] == Min else 9)
                self.holder[vd] = i
                self.reg_of[i] = vd
                if self.last_use[x] <= pos and not self.alias[x]:
                    self.release(x)
                if self.last_use[i] == NEVER:
                    self.release(i)
                return
        regs = [0, 0]
        for k, x in enumerate((a, b)):
            free_after = False
            if not self.is_leaf(x) and not self.alias[x] and self.last_use[x] <= max(partner_pos, pos) \
                    and (k == 0 or a != b):
                r = self.reg_of[x]
                free_after = r is not None and r < 8 and self.allowed[r] and self.holder[r] == x and not self.pinned[r]
            if free_after:
                r = self.reg_of[x]
                self.holder[r] = NONE
                regs[k] = r
            else:
                r = self.grab_for(None, regs[:k], NEVER)
                self.holder[r] = NONE
                self.materialize(p, x, r)
                regs[k] = r
        vc, vd = regs
        if nd[0] in (Min, Max):
            p.minmax(vc, vd)
        else:
            p._std("sfpswap", 0, vc, vd, nd[4])
        if nd[0] in (Min, SwapD):
            min_id, max_id = i, partner
        else:
            min_id, max_id = partner, i
        self.holder[vc] = None
        self.holder[vd] = None
        for v, r in ((min_id, vd), (max_id, vc)):
            if v is not None and self.live[v]:
                self.holder[r] = v
                self.reg_of[v] = r
        for x in (a, b):
            if not self.is_leaf(x) and self.last_use[x] <= pos and not self.alias[x]:
                self.release(x)
        if self.last_use[i] == NEVER:
            self.release(i)

    def emit_transp(self, p, i, pos):
        """SFPTRANSP: the operands moved into LRegs 0..n-1 (parallel copies), every other value in LRegs
        0..7 dead, the results left in LRegs 0..n-1."""
        nd = self.nodes[i]
        xs = nd[5]
        n = len(xs)
        if self.depth > 0:
            raise Rejected("sfptransp is unconditional (not inside a select)")
        if self.preserve & set(range(8)):
            raise Rejected("sfptransp rewrites LRegs 0..7, some of which are preserved")
        real = [x for x in xs if x != NONE]
        for x in real:
            if not self.is_leaf(x) and self.last_use[x] > pos:
                raise Rejected("a transposed value is read after sfptransp (it rewrites every LReg 0..7)")
        for r in range(8):
            v = self.holder[r]
            if v is None or v in real:
                continue
            if v == NONE or self.pinned[r] or (self.last_use[v] != NEVER and self.last_use[v] > pos):
                raise Rejected("a value lives across sfptransp, which rewrites every LReg 0..7")
        src = []
        for x in xs:
            if x == NONE:
                src.append(None)
            elif self.is_leaf(x):
                src.append(("leaf", x))
            else:
                src.append(("reg", self.reg_of[x]))
        moves = {dst: s for dst, s in enumerate(src) if s is not None and s != ("reg", dst)}
        self.parallel_moves(p, moves, n)
        p.emit(isa.sfptransp(0, 0, 0, 0))
        for x in real:
            if not self.is_leaf(x):
                self.reg_of[x] = None
        for r in range(8):
            self.holder[r] = None
        for j, m in enumerate(self.nodes):
            if m[0] == TOut and m[1] == i and self.live[j]:
                self.holder[m[4]] = j
                self.reg_of[j] = m[4]

    def parallel_moves(self, p, moves, n):
        """Registers {dst: ("reg", r) | ("leaf", x)} at once (a cycle goes through a scratch LReg)."""
        moves = dict(moves)
        while moves:
            ready = next((d for d in moves if ("reg", d) not in moves.values()), None)
            if ready is None:
                used = {s[1] for s in moves.values() if s[0] == "reg"}
                scratch = next((r for r in range(n, 8) if r not in used), None)
                if scratch is None and n == 8:
                    scratch = self.free_reg(None, tuple(moves) + tuple(used))
                if scratch is None:
                    raise Rejected("sfptransp operand shuffle needs a scratch LReg")
                old = next(s for s in moves.values() if s[0] == "reg")
                p.mov(old[1], scratch)
                moves = {d: (("reg", scratch) if s == old else s) for d, s in moves.items()}
                continue
            s = moves.pop(ready)
            if s[0] == "reg":
                p.mov(s[1], ready)
            else:
                self.materialize(p, s[1], ready)

    def emit_argswap(self, p, i, pos):
        """An indexed SFPSWAP: values in VC / VD (LRegs 0..3), their indices in VC + 4 / VD + 4."""
        nd = self.nodes[i]
        a, b, ia, ib = nd[5]
        if self.depth > 0:
            raise Rejected("an indexed sfpswap is unconditional (not inside a select)")
        for x in nd[5]:
            if self.is_leaf(x) or (self.last_use[x] != NEVER and self.last_use[x] > pos):
                raise Rejected("an indexed sfpswap's operand is a constant or is read afterwards (it is "
                               "swapped in place)")
        if len(set(nd[5])) != 4:
            raise Rejected("an indexed sfpswap takes four distinct values")
        ra, rb = self.reg_of[a], self.reg_of[b]
        if not (ra is not None and rb is not None and ra < 4 and rb < 4 and ra != rb):
            ra, rb = 0, 1
        want = {ra: a, rb: b, ra + 4: ia, rb + 4: ib}
        if any(r in self.preserve or self.pinned[r] for r in want):
            raise Rejected("an indexed sfpswap needs LRegs that are preserved")
        for r, x in want.items():
            v = self.holder[r]
            if v is not None and v not in nd[5]:
                if v == NONE:
                    raise Rejected("an indexed sfpswap needs a register in use")
                self.evict(p, r)
        moves = {r: ("reg", self.reg_of[x]) for r, x in want.items() if self.reg_of[x] != r}
        self.parallel_moves(p, moves, 8)
        p.dest_index_on()
        p._std("sfpswap", 0, ra, rb, nd[4])
        for x in nd[5]:
            r = self.reg_of[x]
            if r is not None and self.holder[r] == x:
                self.holder[r] = None
            self.reg_of[x] = None
        for r in want:
            self.holder[r] = None
        for j, m in enumerate(self.nodes):
            if m[0] == TOut and m[1] == i and self.live[j]:
                r = (ra, rb, ra + 4, rb + 4)[m[4]]
                self.holder[r] = j
                self.reg_of[j] = r
                if self.last_use[j] == NEVER:
                    self.release(j)

    def eval_cond(self, p, c, invert, r):
        """Narrow the enabled lanes by condition c (inverted: by its complement)."""
        nd = self.nodes[c]
        op = nd[0]
        if op == CcNot:
            self.eval_cond(p, nd[1], not invert, r)
        elif op == CcAnd:
            if invert:
                # ~(A & B): push, narrow by A and B, SFPCOMPC (the flags become top & ~flags, top the state
                # at the push). The push stays on the stack until the region ends, so a second complemented
                # conjunction inside A or B would leave its own push on top and this SFPCOMPC would
                # complement against it (e.g. `(a & ~b) | (~a & b)` lowered to `~a & b`).
                if getattr(self, "in_compc", False):
                    raise Rejected("a condition with a complemented conjunction inside another (e.g. an `|` "
                                   "of conditions that use `&` / `~`) is not supported: build it from "
                                   "integer masks instead")
                p.pushc()
                self.depth += 1
                self.max_depth = max(self.max_depth, self.depth)
                self.extra_pops[r] += 1
                self.in_compc = True
            self.eval_cond(p, nd[1], False, r)
            self.eval_cond(p, nd[2], False, r)
            if invert:
                self.in_compc = False
                p.compc()
        elif op == CcSet and nd[1] in self.ccfused:
            x = self.nodes[nd[1]]
            src, imm = x[1], x[4]
            temps = []
            rs = self.operands(p, (src,), None, temps)[0]
            m = nd[4] ^ (4 if invert else 0)
            cc = CC_LT0 if m == 0 else CC_GTE0
            if (not self.is_leaf(src) and self.last_use[src] == self.pos and rs < 8 and self.holder[rs] == src
                    and not self.alias[src] and not self.pinned[rs] and self.allowed[rs]):
                d = rs  # the operand dies here: the sum takes its register
            else:
                d = self.grab(None, ())
                self.holder[d] = NONE
                temps.append(d)
            if isinstance(imm, Scalar):
                p.cc_iadd(rs, d, 0, cc)
                p.mark({"imm12_math": imm & 0xFFF})
            else:
                p.cc_iadd(rs, d, _i32(imm), cc)
            self.free_temps(temps)
        elif op == CcSet:
            temps = []
            regs = self.operands(p, (nd[1],), None, temps)
            m = nd[4] ^ (4 if invert else 0)
            cc = {0: CC_LT0, 2: CC_NE0, 4: CC_GTE0}.get(m, CC_EQ0)
            p.setcc(regs[0], cc)
            self.free_temps(temps)
        elif op == CcGt or op == CcLe:
            gt = (op == CcGt) != invert
            x, y = nd[1], nd[2]
            temps = []
            rx = self.reg_of[x] if not self.is_leaf(x) else None
            if not self.is_leaf(x) and rx is not None and rx < 8:
                xr = rx
            else:
                lr = self.leaf_reg(x)
                if lr is not None and self.is_leaf(x) and lr < 12:
                    xr = lr
                else:
                    self.materialize(p, x, 7)
                    xr = 7
            if self.is_leaf(y) and self.leaf_reg(y) is None:
                t = self.grab(None, ())
                self.holder[t] = NONE
                temps.append(t)
                if xr == 7:
                    self.load_leaf(p, y, t)
                    yr = t
                else:
                    self.free_temps(temps)
                    temps = []
                    self.load_leaf(p, y, L7)
                    yr = 7
            else:
                yr = self.operands(p, (y,), None, temps)[0]
            if gt:
                p.cc_gt(yr, xr)
            else:
                p.cc_le(yr, xr)
            self.free_temps(temps)
        else:
            raise AssertionError(f"condition {op}")

    def begin(self, p, r, pos):
        sels = list(self.regions[r - 1].selects)
        for s in sels:
            b0 = self.nodes[s][3]
            if self.else_of[r] != 0 and self.regions[self.else_of[r] - 1].selects[0] == b0:
                b = self.eff_b(s, r)
            else:
                b = b0
            outer = self.root_of[s]
            if outer != NONE:
                ro = self.reg_of[outer]
                assert ro is not None, "outer select register"
                self.reg_of[s] = ro
                self.alias[s] = True
                eb = self.eff_b(s, r)
                have = None if self.is_leaf(eb) else self.reg_of[eb]
                if have != ro:
                    self.materialize(p, eb, ro)
                continue
            elif self.nodes[b][0] == Select and b in sels:
                rb = self.reg_of[b]
                lu = self.last_use[b]
                if (lu == NEVER or lu <= self.write_pos(s)) and not self.alias[b]:
                    self.holder[rb] = s
                    self.alias[b] = True
                    self.reg_of[s] = rb
                    continue
                eb = self.eff_b(s, r)
                d = self.alloc(s, ())
                self.materialize(p, eb, d)
            elif (not self.is_leaf(b) and self.last_use[b] <= self.write_pos(s) and not self.alias[b]
                  and self._own_reg_ok(b)):
                rb = self.reg_of[b]
                self.holder[rb] = s
                self.alias[b] = True
                self.reg_of[s] = rb
                continue
            elif (self.depth == 0 and not self.is_leaf(b) and self.hint[s] is not None
                  and self.reg_of[b] == self.hint[s] and self.held(b) and self.free_reg(None, ()) is not None):
                rb = self.reg_of[b]
                f = self.free_reg(None, (rb,))
                p.mov(rb, f)
                self.holder[f] = b
                self.reg_of[b] = f
                self.holder[rb] = s
                self.reg_of[s] = rb
            else:
                d = self.alloc(s, ())
                self.materialize(p, b, d)
        if self.depth == 0 and p.cc_entry_off:
            p.enable_all()  # the caller runs with condition codes off: SFPENCC brackets the region
        else:
            p.pushc()
        self.depth += 1
        self.max_depth = max(self.max_depth, self.depth)
        cond = self.regions[r - 1].cond
        self.eval_cond(p, cond, False, r)
        self.open_selects.extend(sels)
        leaves = []
        self.cond_leaves(cond, leaves)
        for s in sels:
            leaves.append(self.eff_b(s, r))
        for x in leaves:
            if not self.is_leaf(x) and self.last_use[x] == pos:
                self.release(x)

    def event_line(self, e):
        kind, x = e
        lines = self.g.lines
        if kind in (EV_NODE, EV_DONE):
            return lines[x] if x < len(lines) else None
        s = self.regions[x - 1].selects[0]
        return lines[s] if s < len(lines) else None

    def _own_reg_ok(self, b):
        rb = self.reg_of[b]
        return (rb is not None and rb < 8 and self.holder[rb] == b and not self.pinned[rb]
                and self.lent_from[rb] is None)

    def done(self, p, s, pos):
        a = self.nodes[s][2]
        if self.root_of[a] != s:
            d = self.reg_of[s]
            have = None if self.is_leaf(a) else self.reg_of[a]
            if have != d:
                self.materialize(p, a, d)
            if not self.is_leaf(a) and self.last_use[a] == pos:
                self.release(a)

    def run(self, p, env):
        n = len(self.nodes)
        self.reg_of = [None] * n
        self.alias = [False] * n
        self.evicted = [False] * n
        self.extra_pops = [0] * (len(self.regions) + 1)
        self.preserve = frozenset(env.preserve)
        for r in env.regs:
            if r not in self.preserve:
                self.allowed[r] = True
        for i in range(n):
            nd = self.nodes[i]
            if self.live[i] and nd[0] == In and nd[4] < 8:
                r = nd[4]
                if r not in self.preserve:
                    self.allowed[r] = True
                self.holder[r] = i
                self.reg_of[i] = r
        for i in range(n):
            nd = self.nodes[i]
            if self.live[i] and nd[0] == In and nd[4] < 8 and self.last_use[i] == NEVER:
                self.release(i)
        for i in range(n):
            nd = self.nodes[i]
            if not self.live[i] or nd[0] != Pin:
                continue
            r = None
            for rr in reversed(env.regs):
                if rr != 0 and self.holder[rr] is None:
                    r = rr
                    break
            if r is None:
                raise OutOfLRegs()
            self.holder[r] = i
            self.reg_of[i] = r
            self.pinned[r] = True
            x = self.nodes[nd[1]]

            def pro(p, x=x, r=r):
                if x[0] == Load:
                    p.load_ex(r, x[4] & 0xFF, (x[4] >> 8) & 0xFFFF, 0)
                elif x[0] == Param:
                    p.loadi_slot(r, x[4])
                elif x[0] == Const:
                    p.loadi(r, x[4])
                else:
                    raise AssertionError("pinned values are loads, parameters or constants")
            p.in_prologue(pro)
        events = self.events
        for pos, e in enumerate(events):
            kind, x = e
            if _DEBUG:
                print(pos, e, self.holder)
            self.pos = pos
            reads = self._event_reads(e)
            if kind == EV_NODE:
                reads.append(x)
            self.protect = list(reads)
            p.line = self.event_line(e)
            for y in reads:
                self.ensure(p, y)
            if kind == EV_NODE:
                self.emit_node(p, x, pos)
            elif kind == EV_BEGIN:
                self.begin(p, x, pos)
            elif kind == EV_DONE:
                self.done(p, x, pos)
            elif kind == EV_ELSE:
                r2 = x
                r = self.else_parent[r2]
                p.compc()
                cond = self.regions[r2 - 1].cond
                self.eval_cond(p, cond, False, r)
                s = self.regions[r - 1].selects[0]
                s2 = self.regions[r2 - 1].selects[0]
                self.reg_of[s2] = self.reg_of[s]
                self.alias[s2] = True
                self.open_selects.append(s2)
                leaves = []
                self.cond_leaves(cond, leaves)
                for y in leaves:
                    if not self.is_leaf(y) and self.last_use[y] == pos:
                        self.release(y)
            else:  # EV_END
                r = x
                for _ in range(self.extra_pops[r]):
                    p.popc()
                if self.depth - self.extra_pops[r] == 1 and p.cc_entry_off:
                    p._std("sfpencc", 0, 0, 0, 10)
                else:
                    p.popc()
                k = len(self.regions[r - 1].selects) + (1 if self.else_of[r] != 0 else 0)
                del self.open_selects[len(self.open_selects) - k:]
                self.depth -= 1 + self.extra_pops[r]
                depth = self.depth
                keep = []
                for v, d in self.remat_at:
                    if d > depth:
                        rv = self.reg_of[v]
                        if rv is not None and self.holder[rv] == v:
                            self.holder[rv] = None
                        self.reg_of[v] = None
                        self.evicted[v] = True
                    else:
                        keep.append((v, d))
                self.remat_at = keep
                for s in list(self.regions[r - 1].selects):
                    if self.last_use[s] == NEVER:
                        self.release(s)
        if self.max_depth > 7:
            raise Rejected("SFPU program nests predication deeper than the CC stack")


def _i32(x):
    x &= 0xFFFFFFFF
    return x - (1 << 32) if x & 0x80000000 else x


def compile_graph(p, g, env):
    """Compile a traced program into `p` (prologue constant loads and the body, appended)."""
    c = Comp(g, env)
    c.mark_live()
    c.fuse()
    if p.precise_gaps:
        c.fuse_cc()
    c.build_users()
    c.regions_pass()
    if env.merge_regions:
        c.merge()
    c.schedule(env)
    c.liveness()
    c.hints()
    c.homes(p, env)
    c.run(p, env)


def build(p, g, env):
    """Compile with the default strategy; when that runs out of registers, again without else
    chains, then also without joining regions (both keep values live longer). `p` is updated in
    place."""
    snapshot = p.clone()
    tries = (env, env.replace(else_chains=False), env.replace(else_chains=False, merge_regions=False))
    last = None
    for e in tries:
        q = snapshot.clone()
        try:
            compile_graph(q, g, e)
        except OutOfLRegs as err:
            last = err
            continue
        _assign(p, q)
        return
    raise last


def _assign(p, q):
    p.mode = q.mode
    p.prologue = q.prologue
    p.body = q.body
    p._in_prologue = q._in_prologue
    p.free_consts = q.free_consts
    p.consts = q.consts
    p.last_two_cycle = q.last_two_cycle
    p.patches = q.patches
    for k in ("fields", "lines", "line", "precise_gaps", "last_dest", "cc_entry_off", "control", "dest_index"):
        setattr(p, k, getattr(q, k))

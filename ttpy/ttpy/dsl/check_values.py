# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Value def-before-use checks of kernels (check.py's Checker mixin; the model is values.py, shared
with the library checker tcheck.py).

Dst is scratch: its eight 64-row blocks (the roles W, A, S1, S2, M, RB, G, B) hold values the
kernel's Tensix operations define and use. The ordering inference annotates each operation with the
blocks it touches (infer.py: `call.dst`; for SFPU streams from the stream words, values.Mask):

- `unpack*(tile, R)` writes all of block R;
- `rows(s)` / `once(s)` read the blocks the stream loads and write the ones it stores; a row stream
  (`rows`) writes every row of a block it stores without loading it (a whole new value), a `once`
  stream may write only part (column 0, one row);
- `pack(slot)` reads block W;
- an accumulation (`mm_product(a, b)`: Dst += a @ b) reads its block and writes the new value.

A stream storing several blocks computes one result: it is used when any of them is read (softmax's
exponent stream stores W and the running sum A; the streaming pass needs only A).

The kernel's scratch L1 slots (`k.l1.tile / tiles / bytes`) hold values too, at slot granularity:
packs and NOC reads into them, `col0_record` / `col0_expand` write them; unpacks, exchanges, NOC
writes, RISC views and those helpers read them. A pack or a one-tile NOC read into a one-tile slot
replaces its value; other writes may write part of it.

Rejected: an operation reading a block or slot nothing wrote yet (a use moved before its
definition), a whole write over a value nothing read (that value is dead: an operation moved past its
use, a result dropped), and a value still unread when the kernel ends (Dst; L1: a unit's results).
"""

from .values import instance

ROLE = {0: "W", 1: "A", 2: "S1", 3: "S2", 4: "M", 5: "RB", 6: "G", 7: "B"}
BLOCK = range(8)


# kernel helpers writing / reading L1 (surface_hal.py): per argument, "use" (reads it), "def" (writes it),
# "rmw" (reads it, writes part of it)
L1_CALLS = {"col0_record": ("use", "def"), "col0_expand": ("use", "rmw")}
# L1 writes whose value is the point of the operation (a unit's result never read: dead)
L1_RESULTS = {"Queue.pack", "Queue.pack_at", "QueueUnary.pack", "QueueFpu32.pack", "QueueTf32.pack", "Pending.read", "Pending.read_pieces", "col0_record", "col0_expand",
              "build_mask"}
# writes of a whole one-tile slot (a pack, a NOC read of one tile): the value before is gone
WHOLE = {"Queue.pack", "QueueUnary.pack", "QueueFpu32.pack", "QueueTf32.pack", "Pending.read"}
# accesses (check.access `what`) that read a place's value
L1_USES = {"unpack", "exchange", "gather", "a RISC view", "Pending.write", "Pending.write_pieces"}


def place(b):
    return ("dst", b)


class CheckValues:
    def values_start(self):
        self.one_tile = set()
        self.unit_results = set()  # (line, what) of L1 writes that are a unit's results (checked at the end)
        for b in BLOCK:
            self.s.vals.track(place(b))

    def values_call(self, e):
        """The Dst values of a Tensix operation the inference annotated (`e.dst`)."""
        self.values_l1_call(e)
        d = getattr(e, "dst", None)
        if d is None:
            return
        kind, line = d[0], e.at.line
        what = f"{kind}(...)"
        if kind == "unpack":
            blk = d[1]
            for b in (BLOCK if blk is None else (blk,)):
                self.vdef(b, line, e.at, "an unpack", what, kill=blk is not None)
            return
        if kind == "pack":
            self.vuse(d[1], e.at, what)
            return
        if kind == "acc":
            # an accumulation (mm_product: Dst += a @ b): reads the block's value and writes the new one
            self.vuse(d[1], e.at, what)
            self.vdef(d[1], line, e.at, "an accumulation", what, kill=False)
            return
        rw = d[1]
        if rw is None:
            return  # NONE: no stream
        must_r, may_r, may_w, must_w = rw  # (one of several streams / table entries: infer.stream_rw)
        for b in sorted(must_r):
            self.vuse(b, e.at, what)
        for b in may_r - must_r:
            self.s.vals.use(place(b))
        g = instance("stream", line)  # its blocks are one result: used when any of them is read
        for b in sorted(may_w):
            self.vdef(b, line, e.at, f"the stream of {what}", what,
                      kill=kind == "rows" and b in must_w and b not in may_r, group=g)

    def vuse(self, b, at, what):
        if not self.s.vals.use(place(b)):
            self.err(f"{what} reads Dst block {ROLE[b]}, which nothing wrote before it (Dst holds only what this kernel "
                     "wrote: the unpack or stream producing it moved after its use?)", at)

    def vdef(self, b, line, at, by, what, kill, group=None):
        dead = self.s.vals.define(place(b), 0, 64, line, by, (0, 64) if kill else None, group)
        if dead:
            k = dead[0]
            self.err(f"{what} overwrites Dst block {ROLE[b]}, and nothing read the value {k[1]} at line {k[0]} wrote "
                     "there (that write is dead: an operation moved past its use, or a result dropped?)", at)

    # ---- L1 scratch slots (k.l1.tile / tiles / bytes): their values, at slot granularity ----
    def values_bind(self, b, x):
        """`b = k.l1.tile(...)` (a slot taken from the scratch region): tracked, nothing in it yet."""
        if x is not None and x.kind == "call" and x.fn == "take" and x.recv is not None and x.recv.ty == "Region":
            p = f"{b.name}#{b.id}"
            self.s.vals.track(("l1", p))
            tiles = getattr(x, "tiles", None)
            if tiles is not None and tiles[1].kind == "lit" and tiles[1].value == 1:
                self.one_tile.add(p)  # a pack into it writes all of it

    def values_access(self, p, mode, at, what):
        """An access of an L1 place (check.access): what it means for the value of a scratch slot."""
        base = p.split(".")[0]
        pl = ("l1", base)
        if not self.s.vals.tracked(pl) or what in L1_CALLS or "set_l1_base" in what:
            return
        if mode == "ref":
            if what in L1_USES or what.split(".")[-1].startswith("unpack") and what.startswith("Queue"):
                self.l1use(base, at, what)
            else:
                self.s.vals.use(pl)
            return
        if what not in WHOLE:
            self.s.vals.use(pl)  # (a write of part of it, or one that may read it first)
        whole = what in WHOLE and p == base and base in self.one_tile
        self.l1def(base, at, what, whole)

    def l1use(self, base, at, what):
        if not self.s.vals.use(("l1", base)):
            self.err(f"{what} reads {self.pretty(base)}, which nothing wrote before it (a scratch slot holds only what "
                     "this kernel wrote: the operation producing it moved after its use?)", at)

    def l1def(self, base, at, what, whole):
        if what in L1_RESULTS and ("units" in self.loops or what == "build_mask"):
            self.unit_results.add((at.line, what))
        dead = self.s.vals.define(("l1", base), 0, 1, at.line, what, (0, 1) if whole else None)
        if dead:
            k = dead[0]
            self.err(f"{what} overwrites {self.pretty(base)}, and nothing read the value the {k[1]} at line {k[0]} wrote "
                     "there (that write is dead: an operation moved past its use, or a result dropped?)", at)

    def values_l1_call(self, e):
        """Helpers with a known value meaning per argument (the others: access semantics)."""
        sem = L1_CALLS.get(e.fn)
        if sem is None:
            return
        for (mode, x), s in zip(e.args, sem):
            p = self.place(x) if x is not None and mode in ("mut", "ref") else None
            if p is None or not self.s.vals.tracked(("l1", p.split(".")[0])):
                continue
            base = p.split(".")[0]
            if s in ("use", "rmw"):
                self.l1use(base, x.at, e.fn)
            if s in ("def", "rmw"):
                self.l1def(base, x.at, e.fn, False)

    def values_end(self, at):
        # at the end: Dst values, and L1 results of a unit's work (packs, transfers in, records); not
        # what helpers leave in their staging slots, nor setup a shape does not use (norm's post stage
        # packs the combine's expand tile it never needs)
        dead = [(pl, k) for pl, k in self.s.vals.dead_at_end() if pl[0] == "dst" or k[:2] in self.unit_results]
        if dead:
            pl, k = min(dead, key=lambda x: x[1][0])
            where = f"Dst block {ROLE[pl[1]]}" if pl[0] == "dst" else self.pretty(pl[1])
            self.err(f"nothing reads the value {k[1]} at line {k[0]} writes into {where} (a result dropped, or its use "
                     "moved before it?)", type(at)(k[0]))

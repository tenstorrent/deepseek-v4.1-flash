# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""A lane-exact SFPU emulator for the instructions ttpy.sfpu emits (Blackhole semantics: ttsim's
`tensix.cpp` with TT_ARCH_VERSION 1: `sfpu_mad`, sign-magnitude total-order compares, the SFPIADD /
SFPSHFT / SFPSETCC / CC-stack rules, ...), for checking what programs compute without a device.

The emulator runs many 32-lane row groups at once: a register is a list of N lane values (N a multiple
of 32; lane i belongs to row group i // 32). Lane-local instructions treat all N lanes alike;
SFPCONFIG, SFPSHFT2 rotate / shift and SFPTRANSP move data within each 32-lane group, as the hardware does
within its 32 lanes. Dst is modelled per row-group address: `dst[addr]` holds N 32-bit cells (each
group's cells at that address); a bf16-mode store keeps the upper half.
"""

import struct

LANES = 32
M32 = 0xFFFFFFFF


def _f32_bits(x):
    try:
        return struct.unpack("<I", struct.pack("<f", x))[0]
    except OverflowError:
        return 0xFF800000 if x < 0 else 0x7F800000


def _bits_f32(b):
    return struct.unpack("<f", struct.pack("<I", b))[0]


def _i32(x):
    return x - (1 << 32) if x & 0x80000000 else x


def daz(u):
    return u & 0x80000000 if (u & 0x7FFFFFFF) < 0x800000 else u


def sfpu_mad(a, b, c):
    """ttsim `sfpu_mad` (Blackhole)."""
    a_exp = (a >> 23) & 255
    b_exp = (b >> 23) & 255
    c_exp = (c >> 23) & 255
    product_sign = (a ^ b) & 0x80000000
    c_sign = c & 0x80000000
    product_exp = a_exp + b_exp - 127
    if a_exp == 255 or b_exp == 255 or c_exp == 255 or product_exp >= 255:
        invalid_product = ((a & 0x7FFFFFFF) > 0x7F800000 or (b & 0x7FFFFFFF) > 0x7F800000
                           or (a_exp == 255 and b_exp == 0) or (b_exp == 255 and a_exp == 0))
        product_inf = a_exp == 255 or b_exp == 255
        if invalid_product or (c & 0x7FFFFFFF) > 0x7F800000 or (c_exp == 255 and product_inf and c_sign != product_sign):
            return 0x7FC00000
        return c if c_exp == 255 else product_sign | 0x7F800000
    if a_exp == 0 or b_exp == 0 or product_exp < 0:
        return c if c_exp != 0 else c_sign & product_sign
    product = ((a & 0x7FFFFF) | 0x800000) * ((b & 0x7FFFFF) | 0x800000)
    product_man = (product >> 20) | (1 if product & 0xFFFFF else 0)
    c_man = (((c & 0x7FFFFF) | 0x800000) << 3) if c_exp != 0 else 0
    aligned_exp = product_exp
    if product_exp < c_exp:
        shift = c_exp - product_exp
        original = product_man
        product_man = product_man >> shift if shift < 28 else 0
        if product_man:
            product_man |= 1 if ((product_man << shift) & M32) != original else 0
        aligned_exp = c_exp
    elif product_exp > c_exp:
        shift = product_exp - c_exp
        original = c_man
        c_man = c_man >> shift if shift < 27 else 0
        if c_man:
            c_man |= 1 if ((c_man << shift) & M32) != original else 0
    s = (-product_man if product_sign else product_man) + (-c_man if c_sign else c_man)
    if s == 0:
        return product_sign & c_sign
    # the sum scaled by 2^(aligned_exp - 153), rounded once to fp32 (s has at most 30 bits: exact in f64)
    bits64 = (struct.unpack("<Q", struct.pack("<d", float(s)))[0] + ((aligned_exp - 153) << 52)) & ((1 << 64) - 1)
    ret = _f32_bits(struct.unpack("<d", struct.pack("<Q", bits64))[0])
    return ret if ret & 0x7F800000 else ret & 0x80000000


def sfpu_mul(a, b):
    """ttsim `sfpu_mul` (Blackhole: SFPMUL, SFPMULI)."""
    a, b = daz(a), daz(b)
    ret = _f32_bits(_bits_f32(a) * _bits_f32(b))
    if (ret & 0x7FFFFFFF) > 0x7F800000:
        return 0x7FC00000
    ret = daz(ret)
    a_exp = (a >> 23) & 255
    b_exp = (b >> 23) & 255
    if not ret & 0x7FFFFFFF and not (a_exp and b_exp and a_exp + b_exp >= 127):
        ret = 0  # a zero result keeps its sign only if the operand exponents summed into range
    return ret


def sfpu_add(a, b):
    a, b = daz(a), daz(b)
    ret = _f32_bits(_bits_f32(a) + _bits_f32(b))
    if (ret & 0x7FFFFFFF) > 0x7F800000:
        return 0x7FC00000
    return daz(ret)


_RECIP_LUT = (
    127, 125, 123, 121, 119, 117, 116, 114, 112, 110, 109, 107, 105, 104, 102, 100, 99, 97, 96, 94, 93, 91, 90, 88,
    87, 85, 84, 83, 81, 80, 79, 77, 76, 75, 74, 72, 71, 70, 69, 68, 66, 65, 64, 63, 62, 61, 60, 59, 58, 57, 56, 55,
    54, 53, 52, 51, 50, 49, 48, 47, 46, 45, 44, 43, 42, 41, 40, 40, 39, 38, 37, 36, 35, 35, 34, 33, 32, 31, 31, 30,
    29, 28, 28, 27, 26, 25, 25, 24, 23, 23, 22, 21, 21, 20, 19, 19, 18, 17, 17, 16, 15, 15, 14, 14, 13, 12, 12, 11,
    11, 10, 9, 9, 8, 8, 7, 7, 6, 5, 5, 4, 4, 3, 3, 2, 2, 1, 1, 0,
)


def approx_recip(x):
    if x < 0x800000:
        return 0x7F800000
    if x < 0x7E800000:
        return ((253 - (x >> 23)) << 23) | (_RECIP_LUT[(x >> 16) & 0x7F] << 16)
    return 0


def stoch_rnd(src, mod1):
    """Blackhole SFP_STOCH_RND, round to nearest (rnd_mode 0)."""
    round_up = 0x400000
    if mod1 == 1:
        exp = (src >> 23) & 255
        if exp == 0:
            return 0
        if exp == 255:
            return src & 0xFF800000
        discarded = src & 0xFFFF
        v = src - discarded
        if ((discarded << 7) & M32) >= (round_up & ~0x7F):
            v = (v + 0x10000) & M32
        return v
    keep_sign = mod1 & 1
    max_mag = {6: 65535, 7: 32767, 2: 255}.get(mod1, 127)
    sign = src & 0x80000000 if keep_sign else 0
    exp = ((src >> 23) & 255) - 127
    if exp < -1:
        return 0
    if exp >= 16:
        return sign | max_mag
    mag = 0x800000 | (src & 0x7FFFFF)
    mag = mag << exp if exp >= 0 else mag >> -exp
    mag = (mag >> 23) + (1 if (mag & 0x7FFFFF) >= round_up else 0)
    mag = min(mag, max_mag)
    if mag == 0:
        sign = 0
    return (sign + mag) & M32


def smto(x):
    """ttsim `sign_mag32_total_order`."""
    return _i32(x ^ 0x7FFFFFFF) if x & 0x80000000 else _i32(x)


def _lz(x):
    return 32 - x.bit_length()


def _sext12(v):
    return v - 4096 if v & 0x800 else v


class EmuError(Exception):
    pass


class Sfpu:
    """SFPU state for N lanes (N // 32 row groups run in lockstep)."""

    def __init__(self, n=LANES):
        assert n % LANES == 0
        self.n = n
        self.l = [[0] * n for _ in range(16)]
        self.l[8] = [0x3F56594B] * n
        self.l[10] = [0x3F800000] * n
        self.l[15] = [(i % LANES) * 2 for i in range(n)]  # read-only: lane i holds 2 * i
        self.lane_config = 0  # SFPCONFIG 15 (bit 2: ENABLE_DEST_INDEX)
        self.cc = [True] * n
        self.cc_en = False
        self.stack = []
        self.dst = {}

    def mask(self):
        return self.cc if self.cc_en else None

    def _write(self, d, vals):
        if d >= 8:
            raise EmuError(f"write to LReg {d}")
        m = self.mask()
        if m is None:
            self.l[d] = vals
        else:
            self.l[d] = [v if e else o for v, o, e in zip(vals, self.l[d], m)]

    def run(self, words):
        for w in words:
            self.step(w)

    def step(self, w):  # noqa: C901 (one case per opcode, as the hardware's decoder)
        op = w >> 24
        imm12 = (w >> 12) & 0xFFF
        c = (w >> 8) & 0xF
        d = (w >> 4) & 0xF
        mod1 = w & 0xF
        L = self.l
        n = self.n
        if op in (0x70, 0x72):
            r = (w >> 20) & 0xF
            mode = (w >> 16) & 0xF
            addr = w & 0x1FFF
            m = self.mask()
            if op == 0x70:
                cell = self.dst.setdefault(addr, [0] * n)
                if mode == 2:
                    vals = [x & 0xFFFF0000 for x in cell]
                elif mode in (3, 4):
                    vals = list(cell)
                else:
                    raise EmuError(f"load mode {mode}")
                if r < 8:
                    self._write(r, vals)
            else:
                if mode == 2:
                    vals = [daz(x) & 0xFFFF0000 for x in L[r]]
                elif mode == 3:
                    vals = [daz(x) for x in L[r]]
                elif mode == 4:
                    vals = list(L[r])
                else:
                    raise EmuError(f"store mode {mode}")
                cell = self.dst.setdefault(addr, [0] * n)
                self.dst[addr] = vals if m is None else [v if e else o for v, o, e in zip(vals, cell, m)]
        elif op == 0x71:
            r = (w >> 20) & 0xF
            mode = (w >> 16) & 0xF
            imm = w & 0xFFFF
            if mode == 0:
                vals = [imm << 16] * n
            elif mode == 2:
                vals = [imm] * n
            elif mode == 4:
                vals = [(imm - 0x10000 if imm & 0x8000 else imm) & M32] * n
            elif mode == 8:
                vals = [(o & 0xFFFF) | (imm << 16) for o in L[r]]
            elif mode == 10:
                vals = [(o & 0xFFFF0000) | imm for o in L[r]]
            else:
                raise EmuError(f"loadi mode {mode}")
            self._write(r, vals)
        elif op == 0x76:
            imm = imm12 & 0xFF

            def divp2(src):
                e = (src >> 23) & 255
                if mod1 & 1:
                    if e != 255:
                        e = (e + imm) & 255
                else:
                    e = imm
                return (e << 23) | (src & 0x807FFFFF)
            self._write(d, [divp2(x) for x in L[c]])
        elif op == 0x77:
            bias = 0 if mod1 & 1 else 127
            m = self.mask()
            es = [((x >> 23) & 255) - bias for x in L[c]]
            self._write(d, [e & M32 for e in es])
            if mod1 in (10, 2):
                ge = mod1 == 10
                self.cc = [((e >= 0) == ge) if (m is None or me) else cc
                           for e, me, cc in zip(es, m or [True] * n, self.cc)]
        elif op == 0x78:
            hidden = 0 if mod1 else 0x800000
            self._write(d, [(x & 0x7FFFFF) | hidden for x in L[c]])
        elif op == 0x79:
            m = self.mask()
            if mod1 & 1:
                k = _sext12(imm12)
                res = [(x + k) & M32 for x in L[c]]
            elif mod1 & 2:
                res = [(x - y) & M32 for x, y in zip(L[c], L[d])]
            else:
                res = [(x + y) & M32 for x, y in zip(L[c], L[d])]
            if mod1 & 8:
                newcc = [not (v & 0x80000000) for v in res]
            elif not mod1 & 4:
                newcc = [bool(v & 0x80000000) for v in res]
            else:
                newcc = None
            if newcc is not None:
                self.cc = newcc if m is None else [v if e else o for v, o, e in zip(newcc, self.cc, m)]
            self._write(d, res)
        elif op == 0x7A:
            imm = _sext12(imm12)

            def shft(src, cv):
                amount = imm if mod1 & 1 else _i32(cv)
                if amount >= 0:
                    return (src << (amount & 31)) & M32
                amt = (-amount) & 31
                if mod1 & 2:
                    return (_i32(src) >> amt) & M32
                return src >> amt
            srcs = L[c] if mod1 & 4 else L[d]
            self._write(d, [shft(s, cv) for s, cv in zip(srcs, L[c])])
        elif op == 0x7B:
            if not self.cc_en:
                raise EmuError("SFPSETCC with CC disabled")
            new = []
            for x, cc in zip(L[c], self.cc):
                if not cc:
                    new.append(False)
                    continue
                sign = bool(x >> 31)
                v = ((x & 0x7FFFFFFF) != 0 or sign) if mod1 & 2 else sign
                if mod1 & 4:
                    v = not v
                new.append(v)
            self.cc = new
        elif op == 0x7C:
            if mod1 > 2:
                raise EmuError(f"SFPMOV mod {mod1}")
            f = 0x80000000 if mod1 & 1 else 0
            if mod1 == 2:  # every lane, whatever the condition codes
                if d >= 8:
                    raise EmuError(f"write to LReg {d}")
                self.l[d] = list(L[c])
            else:
                self._write(d, [x ^ f for x in L[c]])
        elif op == 0x7D:
            if mod1 & 1:
                self._write(d, [x & 0x7FFFFFFF if x <= 0xFF800000 else x for x in L[c]])
            else:
                self._write(d, [(-x) & M32 if x >= 0x80000000 else x for x in L[c]])
        elif op == 0x7E:
            self._write(d, [x & y for x, y in zip(L[d], L[c])])
        elif op == 0x7F:
            self._write(d, [x | y for x, y in zip(L[d], L[c])])
        elif op == 0x8D:
            self._write(d, [x ^ y for x, y in zip(L[d], L[c])])
        elif op == 0x80:
            self._write(d, [x ^ M32 for x in L[c]])
        elif op == 0x81:
            if mod1:
                raise EmuError("SFPLZ mod")
            self._write(d, [_lz(x) for x in L[c]])
        elif op == 0x82:
            if mod1 == 1:
                self._write(d, [(x & 0x807FFFFF) | ((imm12 << 23) & M32) for x in L[c]])
            elif mod1 == 2:
                self._write(d, [(x & 0x807FFFFF) | (((y >> 23) & 0xFF) << 23) for x, y in zip(L[c], L[d])])
            else:
                self._write(d, [(x & 0x807FFFFF) | ((y & 0xFF) << 23) for x, y in zip(L[c], L[d])])
        elif op == 0x83:
            if mod1 & 1:
                self._write(d, [(x & 0xFF800000) | ((imm12 << 11) & M32) for x in L[c]])
            else:
                self._write(d, [(x & 0xFF800000) | (y & 0x7FFFFF) for x, y in zip(L[c], L[d])])
        elif op == 0x84:
            a = (w >> 16) & 0xF
            b = (w >> 12) & 0xF
            na = 0x80000000 if mod1 & 1 else 0
            nc = 0x80000000 if mod1 & 2 else 0
            self._write(d, [sfpu_mad(x ^ na, y, z ^ nc) for x, y, z in zip(L[a], L[b], L[c])])
        elif op == 0x85:  # SFPADD: (+-b) + (+-c), one of a / b the constant 1.0
            a = (w >> 16) & 0xF
            b = (w >> 12) & 0xF
            if a != 10:
                if b != 10:
                    raise EmuError("SFPADD without LReg 10")
                a, b = b, a
            nb = 0x80000000 if mod1 & 1 else 0
            nc = 0x80000000 if mod1 & 2 else 0
            self._write(d, [sfpu_add(y ^ nb, z ^ nc) for y, z in zip(L[b], L[c])])
        elif op == 0x86:  # SFPMUL: (+-a) * b, c the constant 0
            a = (w >> 16) & 0xF
            b = (w >> 12) & 0xF
            if c != 9 or mod1 > 1:
                raise EmuError("SFPMUL form")
            na = 0x80000000 if mod1 & 1 else 0
            self._write(d, [sfpu_mul(x ^ na, y) for x, y in zip(L[a], L[b])])
        elif op == 0x74:  # SFPMULI
            if mod1:
                raise EmuError("SFPMULI mod")
            imm = ((w >> 8) & 0xFFFF) << 16
            self._write(d, [sfpu_mul(imm, x) for x in L[d]])
        elif op == 0x75:
            imm = ((w >> 8) & 0xFFFF) << 16
            self._write(d, [sfpu_add(imm, x) for x in L[d]])
        elif op == 0x87:
            if len(self.stack) >= 8:
                raise EmuError("CC stack overflow")
            self.stack.append((self.cc_en, list(self.cc)))
        elif op == 0x88:
            if not self.stack:
                raise EmuError("CC stack underflow")
            self.cc_en, self.cc = self.stack.pop()
        elif op == 0x89:
            if mod1 & 1:
                s = (imm12 & 1) << 31
                self._write(d, [(x & 0x7FFFFFFF) | s for x in L[c]])
            else:
                self._write(d, [(x & 0x7FFFFFFF) | (y & 0x80000000) for x, y in zip(L[c], L[d])])
        elif op == 0x8A:
            if mod1 == 0:
                self.cc = [True] * n
            elif mod1 == 10:
                self.cc = [bool((imm12 >> 1) & 1)] * n
                self.cc_en = bool(imm12 & 1)
            else:
                raise EmuError(f"SFPENCC mod {mod1}")
        elif op == 0x8B:
            if not self.cc_en:
                raise EmuError("SFPCOMPC with CC disabled")
            if self.stack:
                top = self.stack[-1][1]
                self.cc = [t and not x for t, x in zip(top, self.cc)]
            else:
                self.cc = [not x for x in self.cc]
        elif op == 0x8E:
            self._write(d, [stoch_rnd(x, mod1) for x in L[c]])
        elif op == 0x8F:
            pass
        elif op == 0x90:
            if mod1 == 0:
                self._write(d, [(x & 0x80000000) | _f32_bits(float(x & 0x7FFFFFFF)) for x in L[c]])
            elif mod1 == 3:
                self._write(d, [(x & 0x80000000) | ((-x) & M32 if x & 0x80000000 else x) for x in L[c]])
            else:
                raise EmuError(f"SFPCAST mod {mod1}")
        elif op == 0x91 and d == 15:
            if mod1 != 1:
                raise EmuError(f"SFPCONFIG {w:08x}")
            if self.mask() is not None and not all(self.cc):
                raise EmuError("SFPCONFIG under a narrowed CC")
            self.lane_config = (w >> 8) & 0xFFFF
        elif op == 0x91:
            if not (11 <= d <= 14 and mod1 == 0):
                raise EmuError(f"SFPCONFIG {w:08x}")
            if self.mask() is not None and not all(self.cc):
                raise EmuError("SFPCONFIG under a narrowed CC")
            l0 = L[0]
            L[d] = [l0[i - (i % LANES) + (i & 7)] for i in range(n)]
        elif op == 0x92:
            if not (mod1 <= 9):
                raise EmuError(f"SFPSWAP mod {mod1}")
            m = self.mask()
            xc, xd = list(L[c]), list(L[d])
            vd_min = {1: 0xFFFFFFFF, 2: 0x0000FFFF, 3: 0x00FF00FF, 4: 0xFF0000FF, 5: 0x000000FF, 6: 0x0000FF00,
                      7: 0x00FF0000, 8: 0xFF000000}.get(mod1, 0)
            for i in range(n):
                if m is not None and not m[i]:
                    continue
                x, y = xc[i], xd[i]
                if mod1 == 0:
                    swap = True
                else:
                    cu, du = smto(x), smto(y)
                    swap = cu < du or (cu == du and cu < 0)
                    if not (vd_min >> (i % LANES)) & 1:
                        swap = not swap
                if swap:
                    if self.lane_config & 4:  # ENABLE_DEST_INDEX: argmin / argmax, indices swap along
                        if c < 4:
                            L[c][i] = y
                        if d < 4:
                            L[d][i] = x
                        ca, da = 4 + (c & 3), 4 + (d & 3)
                        xa, ya = L[ca][i], L[da][i]
                        L[ca][i] = ya
                        if d < 8:
                            L[da][i] = xa
                        continue
                    if c < 8:
                        L[c][i] = y
                    if d < 8:
                        L[d][i] = x
        elif op in (0x96, 0x97):
            if mod1 != 1:
                raise EmuError("SFPLE / SFPGT mod")
            m = self.mask()
            if op == 0x96:
                new = [smto(y) <= smto(x) for x, y in zip(L[c], L[d])]
            else:
                new = [smto(y) > smto(x) for x, y in zip(L[c], L[d])]
            self.cc = new if m is None else [v if e else o for v, o, e in zip(new, self.cc, m)]
        elif op == 0x98:
            a = (w >> 16) & 0xF
            b = (w >> 12) & 0xF
            if mod1 & 1:
                self._write(d, [((x & 0x7FFFFF) * (y & 0x7FFFFF)) >> 23 for x, y in zip(L[a], L[b])])
            else:
                self._write(d, [(x * y) & 0x7FFFFF for x, y in zip(L[a], L[b])])
        elif op == 0x99:
            if mod1:
                raise EmuError("SFPARECIP mod")
            self._write(d, [(x & 0x80000000) | approx_recip(x & 0x7FFFFFFF) for x in L[c]])
        elif op == 0x94:
            if mod1 not in (3, 4):
                raise EmuError(f"SFPSHFT2 mod {mod1}")
            src = L[c]
            if mod1 == 3:  # rotate right by one lane within each group of eight
                rot = [src[i + 7] if i % 8 == 0 else src[i - 1] for i in range(n)]
            else:  # shift right by one lane within each group of eight, 0 into its first lane
                rot = [0 if i % 8 == 0 else src[i - 1] for i in range(n)]
            self._write(d, rot)
        elif op == 0x8C:
            if self.mask() is not None and not all(self.cc):
                raise EmuError("SFPTRANSP under a narrowed CC (not modelled)")
            for base in (0, 4):
                old = [list(L[base + k]) for k in range(4)]
                for i in range(n):
                    g0 = i - (i % LANES)
                    col = i % 8
                    row = (i % LANES) // 8
                    for k in range(4):
                        # register base+k, row `row` <- register base+row, row k (same column)
                        L[base + k][i] = old[row][g0 + k * 8 + col]
        else:
            raise EmuError(f"unknown opcode {op:#x} in {w:08x}")


# ---- running programs the way the kernels do ------------------------------------------------------

class Rng:
    """xorshift64*."""

    def __init__(self, seed):
        self.s = seed & ((1 << 64) - 1)

    def next(self):
        s = self.s
        s ^= s >> 12
        s ^= (s << 25) & ((1 << 64) - 1)
        s ^= s >> 27
        self.s = s
        return ((s * 0x2545F4914F6CDD1D) & ((1 << 64) - 1)) >> 32


SPECIAL_F32 = (
    0x00000000, 0x80000000, 0x3F800000, 0xBF800000, 0x7F800000, 0xFF800000, 0x7FC00000, 0xFFC00000,
    0x00000001, 0x80000001, 0x00800000, 0x80800000, 0x7F7FFFFF, 0xFF7FFFFF, 0x3F000000, 0x40000000,
    0xC0000000, 0x4B400000, 0x42B17218, 0xC2AEAC4F, 0x3F7FFFFF, 0x3F800001, 0x4F000000, 0xCF000000,
)


def inputs(kind, n, seed, exhaustive=False):
    """`n` inputs of a kind ("bf16" patterns as the upper half, "fp32", "int", "uint16"), padded to a
    multiple of 32; `exhaustive` bf16: all 65536 patterns."""
    r = Rng(seed | 1)
    out = []
    if kind == "bf16":
        if exhaustive:
            return [b << 16 for b in range(65536)]
        out.extend(b & 0xFFFF0000 for b in SPECIAL_F32)
        for i in range(n):
            if i % 2 == 0:
                a = r.next()
                e = r.next()
                b = (a & 0x8000FFFF) | ((((e % 40) + 108) << 23) >> 16)
            else:
                b = r.next() >> 16
            out.append((b << 16) & M32)
    elif kind == "fp32":
        out.extend(SPECIAL_F32)
        for i in range(n):
            k = i % 3
            if k == 0:
                a = r.next()
                e = r.next()
                b = (a & 0x807FFFFF) | (((e % 40) + 108) << 23)
            elif k == 1:
                b = r.next() & 0xFFFF0000
            else:
                b = r.next()
            out.append(b)
    elif kind == "int":
        out.extend((0, 1, 2, 3, 0xFFFFFFFF, 0x80000000, 0x7FFFFFFF, 0xFFFF, 0x10000, 255, 256, 6, 7, 31, 32))
        for i in range(n):
            k = i % 3
            if k == 0:
                v = ((r.next() % 2001) - 1000) & M32
            elif k == 1:
                v = r.next() % 70000
            else:
                v = r.next()
            out.append(v)
    elif kind == "uint16":
        out.extend((0, 1, 2, 255, 256, 0xFFFF, 0x8000, 7))
        for _ in range(n):
            out.append(r.next() & 0xFFFF)
    else:
        raise ValueError(kind)
    while len(out) % LANES:
        out.append(out[len(out) % 7])
    return out


def run_unary(prologue, body, cells):
    """The eltwise unary kernel: per 32 lanes, Dst row group 0 holds the inputs, the prologue then the
    body run; the outputs are the cells afterwards."""
    n = len(cells)
    pad = (-n) % LANES
    s = Sfpu(n + pad)
    s.dst[0] = list(cells) + [0] * pad
    s.run(prologue)
    s.run(body)
    return s.dst[0][:n]


def run_binary(prologue, body, operands):
    """The binary kernel's PROGRAM op: the prologue, then operand k in LReg k and Dst rows 64 k, then
    the body; the result is LReg 0."""
    n = min(len(o) for o in operands)
    pad = (-n) % LANES
    s = Sfpu(n + pad)
    s.cc_en = True
    s.run(prologue)
    for k, o in enumerate(operands):
        v = list(o[:n]) + [0] * pad
        s.l[k] = list(v)
        s.dst[64 * k] = list(v)
    s.run(body)
    return s.l[0][:n]


def disasm(w):
    """One instruction word as text (debugging)."""
    op = w >> 24
    names = {0x76: "divp2", 0x77: "exexp", 0x78: "exman", 0x79: "iadd", 0x7A: "shft", 0x7B: "setcc", 0x7C: "mov",
             0x7D: "abs", 0x7E: "and", 0x7F: "or", 0x80: "not", 0x81: "lz", 0x82: "setexp", 0x83: "setman",
             0x87: "pushc", 0x88: "popc", 0x89: "setsgn", 0x8A: "encc", 0x8B: "compc", 0x8D: "xor", 0x8F: "nop",
             0x90: "cast", 0x92: "swap", 0x96: "le", 0x97: "gt", 0x99: "arecip", 0x94: "shft2", 0x8C: "transp"}
    if op == 0x70:
        return f"load   L{(w >> 20) & 15} mode{(w >> 16) & 15} addr{w & 0x1FFF}"
    if op == 0x72:
        return f"store  L{(w >> 20) & 15} mode{(w >> 16) & 15} addr{w & 0x1FFF} am{(w >> 13) & 7}"
    if op == 0x71:
        return f"loadi  L{(w >> 20) & 15} mod{(w >> 16) & 15} {w & 0xFFFF:#06x}"
    if op == 0x84:
        m = w & 15
        return (f"mad    L{(w >> 4) & 15} = {'-' if m & 1 else ''}L{(w >> 16) & 15} * L{(w >> 12) & 15} + "
                f"{'-' if m & 2 else ''}L{(w >> 8) & 15}")
    return f"{names.get(op, '?'):6} d=L{(w >> 4) & 15} c=L{(w >> 8) & 15} imm={(w >> 12) & 0xFFF:#x} mod={w & 15}"

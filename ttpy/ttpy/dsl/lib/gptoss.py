# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The gpt-oss engine: tt-lab's Tensix programs for gpt-oss decode (src/fw/brisc.cpp) as a DSL
library at the instruction level.

The port matches tt-lab's device arithmetic bit for bit, so every function issues tt-lab's instruction
sequence for its step: the broadcast-SrcB MVMUL matvec over 16x16 tiles (BF16 tiles and transposed
BFP8 strips, two Dst accumulation chains folded on the SFPU, packer L1 accumulation of the bias), the
SFPU bodies of `kernels.sfpu` (below, as value code: `@sfpu` fragments compiled by ttpy.sfpu.lang, the
same operations in the same order as tt-lab's), the FP32 unpack-to-Dst layouts of RMSNorm / RoPE /
SwiGLU / the MoE reduction, the SFPU top-4 network, and the attention passes. The kernels
(src/dsl/gpt_oss_*.py) own L1, the orchestration and the exchanges between cores.

Every exported function is synchronous: it ends with the Tensix idle and its NOC transfers done
(tt-lab's `wait_tensix` after each block), checked by ttpy/dsl/tcheck.py together with every Dst /
SrcA / SrcB hand-off, LReg, configuration write and replay play in between.
"""
from ttpy.dsl import tensix, sfpu, sfpu_helper, Engine, Slot, SlotMut, Scratch, Noc, NocAddr, Tensix, u32, f32, Fmt, Stall, Wait, Base

# ---- constants of tt-lab's mapping (src/fw/constants.h) ----
DIM = 2880
TILE = 16
K_TILES = DIM // TILE  # 180
BFP8_STRIP_EXP_BYTES = K_TILES * 16
BFP8_STRIP_BYTES = BFP8_STRIP_EXP_BYTES + K_TILES * 256  # 48960
SWIGLU_TILE_BYTES = 512
MOE_BLOCKS = DIM // 64  # 45
SWIGLU_EXPERT_BYTES = K_TILES * SWIGLU_TILE_BYTES  # 92160
MOE_DOWN4_EXPERT_BYTES = MOE_BLOCKS * SWIGLU_TILE_BYTES  # 23040

# L1 base registers, data formats, STALLWAIT masks (Blackhole; typed: an argument of the wrong kind is
# rejected at the line)
PACK: Base = 69
UNPACK0: Base = 76
UNPACK1: Base = 124
FP32: Fmt = 0
TF32: Fmt = 4
BF16: Fmt = 5
BFP8: Fmt = 6
STALL_THCON: Stall = 1 << 5
WAIT_FPU: Wait = 1 << 4

# address counters (SETADC*): the units whose counters an instruction sets, their channels, dimensions
UNPACKER0_COUNTERS = 1
UNPACKER1_COUNTERS = 2
PACKER_COUNTERS = 4
ALL_COUNTERS = 7
SOURCE = 0  # channel 0: the unpacker's L1 side / the packer's Dst side
DEST = 1  # channel 1: the unpacker's Dst / SrcA side
X = 0
Y = 1
Z = 2
# PACR: address modes and the row interfaces of the final pack of a block (0: all four)
PACK_HOLD = 0
PACK_NEXT = 1
PACK_END = 2
ALL_ROWS = 0
# MVMUL / MOVA2D address modes (configured at init: ADDR_MOD_*), CLEARDVALID / MVMUL bank releases
AM_STEP = 2
AM_LAST = 7
AM_NEXT_ROW = 4
RELEASE_SRCA = 1
RELEASE_BOTH = 3

# matvec weight formats and outputs (the `weights` / `out_mode` arguments of matvec)
W_BF16 = 0
W_BFP8 = 1
OUT_BF16 = 0
OUT_FP32_ACC = 1
OUT_BF16_ACC = 2

# SFPU replay slots recorded at init (tt-lab's hw_init): attention accumulate, squares, scale-weight
ACCUMULATE_REPLAY = 0
SQUARES_REPLAY = 6
SCALE_WEIGHT_REPLAY = 10


class GptOss(Engine):
    """The Tensix as tt-lab's firmware leaves it after `hw_init`: firmware SFPU constants, the
    resident replay bodies. Every method restores it."""
    constants = {11: 0x40E00000, 12: 0xC0E00000, 13: 0x3FB8AA3B, 14: 0x3F317218}
    control = 0
    replays = {ACCUMULATE_REPLAY: sfpu_attention_accumulate_body, SQUARES_REPLAY: sfpu_squares_body,
               SCALE_WEIGHT_REPLAY: sfpu_scale_weight_body}
    init = init_gptoss


# ---- configuration helpers (tt-lab's names) ----
@tensix
def pack_config(read_32b: bool, fp32_out: bool, l1_accumulate: bool):
    cfg(18, 1 if read_32b else 0)
    cfg(70, 0x00000001 if fp32_out else 0x00000551)
    cfg(71, 0x00080000 if l1_accumulate else 0)


@tensix
def pack_source_y_stride(bytes: u32):
    cfg(12, bytes << 16)


@tensix
def math_pack_config(src_a: Fmt, src_b: Fmt, inter: Fmt, fpu_fp32: bool):
    cfg(1, (src_a << 17) | (src_b << 21) | (inter << 25) | ((1 if fpu_fp32 else 0) << 29))


@tensix
def unpack0_config(format: Fmt, x: u32, y: u32, z: u32, transpose: bool, to_dst: bool):
    cfg(64, (x << 16) | 0x10 | format)
    cfg(65, (z << 16) | y)
    cfg(72, format | ((1 if transpose else 0) << 8) | ((1 if to_dst else 0) << 11))
    cfg(73, 0x11 if to_dst else 0x03)
    setc16(5, 0 if to_dst else 4)


@tensix
def unpack0_destination(x: u32):
    cfg(86, (x << 16) | x)


@tensix
def set_pack_output_base_pipelined(out: SlotMut, off: u32):
    set_base_pipelined(PACK, out, off)


# ---- address counters ----
@tensix
def unpack0_block(block: u32):
    """Unpacker 0's source Z: the 64-row block (or tile) it reads next."""
    setadc(cnt_set_mask=UNPACKER0_COUNTERS, channel_index=SOURCE, dimension_index=Z, value=block)


@tensix
def unpack0_dst_row(row: u32):
    """Unpacker 0's destination row counter (Dst / SrcA rows)."""
    setadc(cnt_set_mask=UNPACKER0_COUNTERS, channel_index=DEST, dimension_index=Y, value=row)


@tensix
def unpack0_dst_x(x: u32):
    setadc(cnt_set_mask=UNPACKER0_COUNTERS, channel_index=DEST, dimension_index=X, value=x)


@tensix
def pack_dst_row(row: u32):
    """The packer's Dst row counter."""
    setadc(cnt_set_mask=PACKER_COUNTERS, channel_index=SOURCE, dimension_index=Y, value=row)


@tensix
def unpack0_row_length(elements: u32):
    """Unpacker 0's X range: `elements` datums per row (setadcxx's end is inclusive)."""
    setadcxx(cnt_set_mask=UNPACKER0_COUNTERS, x_end2=elements - 1, x_start=0)


@tensix
def unpack0_row_range(first: u32, last: u32):
    setadcxx(cnt_set_mask=UNPACKER0_COUNTERS, x_end2=last, x_start=first)


@tensix
def reset_dst_rwc():
    setrwc(bit_mask=4)


# ---- pack ----
@tensix
def pack_group(step: u32, rows: u32, last: bool):
    """One PACR of 4 rows (`rows`: the row interfaces, ALL_ROWS = every one); PACK_NEXT advances the Dst
    read, PACK_END finishes the group; `last` ends the packer's output."""
    if last:
        pacr(addr_mode=step, read_intf_sel=rows, last=1)
    else:
        pacr(addr_mode=step, read_intf_sel=rows)


@tensix
def pack_groups(groups: u32, final_rows: u32):
    """`groups` 4-row groups: all but the last advance, the last (rows `final_rows`) ends the output."""
    for i in range(1, groups):
        pack_group(PACK_NEXT, ALL_ROWS, False)
    pack_group(PACK_END, final_rows, True)


@tensix
def pack_output_4_rows():
    pack_group(PACK_HOLD, ALL_ROWS, True)


@tensix
def pack_output_rows(rows: u32):
    pack_group(PACK_END, (1 << rows) - 1, True)


# ---- unpack ----
@tensix
def unpack0_to_srca():
    unpacr(ovrd_thread_id=1, set_dat_valid=1, last=1)


@tensix
def unpack0_to_dst():
    unpacr(ovrd_thread_id=1, last=1)


@tensix
def unpack0_next_row_to_srca():
    unpacr(addr_mode=1, ovrd_thread_id=1, set_dat_valid=1, last=1)


@tensix
def unpack1_to_srcb_next():
    unpacr(unpack_block_selection=1, addr_mode=4, ovrd_thread_id=1, set_dat_valid=1, last=1)


@tensix
def unpack_bf16_to_srca_block(block: u32):
    unpack0_block(block)
    unpack0_to_srca()


@tensix
def unpack_f32_to_dst_block(block: u32, dst_row: u32):
    unpack0_block(block)
    unpack0_dst_row(dst_row * 4)
    unpack0_to_dst()


@tensix
def unpack_f32_to_dst_blocks(first_block: u32, blocks: u32, dst_row: u32):
    unpack0_dst_x(min(blocks, 32) * 64 - 1)
    unpack_f32_to_dst_block(first_block, dst_row)
    if blocks > 32:
        unpack0_dst_x((blocks - 32) * 64 - 1)
        unpack_f32_to_dst_block(first_block + 32, dst_row + 128)


# ---- FPU moves ----
@tensix
def move_srca_to_dst(src_row: u32, dst_row: u32):
    mova2d(src=src_row, instr_mod=2, dst=dst_row)


@tensix
def release_srca():
    cleardvalid(cleardvalid=RELEASE_SRCA)


@tensix
def setup_f32_sfpu_pack(fp32_out: bool):
    """FP32 Dst for the SFPU, packed as FP32 or BF16."""
    math_pack_config(BF16, BF16, FP32 if fp32_out else BF16, True)
    pack_config(True, fp32_out, False)


@tensix
def setup_f32_sfpu(fp32_out: bool):
    """setup_f32_sfpu_pack and unpacker 0 unpacking FP32 rows straight into Dst."""
    setup_f32_sfpu_pack(fp32_out)
    unpack0_config(FP32, 64, 1, 0, False, True)
    unpack0_destination(64)


@tensix
def setup_bf16_unpack0():
    unpack0_config(BF16, 16, 16, 0, False, False)
    unpack0_destination(16)


# ---- init (tt-lab's hw_init, its Tensix part) ----
@tensix
def init_gptoss(t: Tensix) -> GptOss:
    """Unpacker contexts and SrcB descriptor, firmware SFPU constants (LReg11..14), address modes, the
    resident SFPU replay bodies."""
    # reset ADC / RWC state left by earlier kernels (tt-lab starts from reset); X bounds below
    setadcxy(cnt_set_mask=ALL_COUNTERS, bit_mask=15)
    setadczw(cnt_set_mask=ALL_COUNTERS, bit_mask=15)
    setrwc(bit_mask=15)
    cfg(2, 0)
    cfg(20, 0)
    cfg(24, 0x0000FFFF)
    cfg(28, 0x00000100)
    cfg(50, 0x00000100)
    cfg(56, 0x00100000)
    cfg(59, 0x00000100)
    cfg(84, 0x00400040)
    cfg(68, 0)  # reset value tt-lab assumes (no block-float exponent section)
    cfg(112, (64 << 16) | 0x10 | BF16)  # unpack1: BF16, x = 4 B rows of 16
    cfg(113, 0x00000008)
    cfg(120, 0x00000005)
    cfg(121, 0x00000003)
    sfpu_constant(11, 0x40E00000)
    sfpu_constant(12, 0xC0E00000)
    sfpu_constant(13, 0x3FB8AA3B)
    sfpu_constant(14, 0x3F317218)
    sfpu_control(0)
    zerosrc(bank_mask=1, src_mask=3)
    zeroacc(clear_mode=3)
    # address modes (ADDR_MOD_* slots of thread 0) and the unpackers' strides
    setc16(12, 0x0000)
    setc16(28, 0x0000)
    setc16(13, 0x0000)
    setc16(29, 0x0004)
    setc16(14, 0x0110)
    setc16(30, 0x0000)
    setc16(16, 0x8080)
    setc16(32, 0x2000)
    setc16(19, 0x8080)
    setc16(35, 0x8000)
    setc16(37, 0x0000)
    setc16(38, 0x0004)
    setc16(39, 0x0020)
    setadcxx(cnt_set_mask=UNPACKER1_COUNTERS, x_end2=63)
    setadcxx(cnt_set_mask=PACKER_COUNTERS, x_end2=15)
    # resident replay bodies, recorded without executing
    record(ACCUMULATE_REPLAY, sfpu_attention_accumulate_body)
    record(SQUARES_REPLAY, sfpu_squares_body)
    record(SCALE_WEIGHT_REPLAY, sfpu_scale_weight_body)


# ---- matvec (tt-lab: mvmul_*) ----
@tensix
def mvmul_unpack64():
    unpack0_to_srca()
    incadczw(cnt_set_mask=UNPACKER0_COUNTERS, ch0_x=4)
    unpack1_to_srcb_next()


@tensix
def mvmul_step(dst: u32):
    mvmul(instr_mod19=1, addr_mode=AM_STEP, dst=dst)


@tensix
def mvmul_math64(bfp8: bool):
    """Four 16x16 tiles (BF16: two phases each) into the two Dst chains (rows 0 / 8); the last MVMUL
    releases both banks."""
    mvmul_step(0)
    mvmul_step(8)
    mvmul_step(0)
    if bfp8:
        mvmul(clear_dvalid=RELEASE_BOTH, instr_mod19=1, addr_mode=AM_LAST, dst=8)
    else:
        mvmul(instr_mod19=1, addr_mode=AM_NEXT_ROW, dst=8)
        mvmul_step(0)
        mvmul_step(8)
        mvmul_step(0)
        mvmul(clear_dvalid=RELEASE_BOTH, instr_mod19=1, addr_mode=AM_LAST, dst=8)


@tensix
def mvmul_block(bfp8: bool, k_tiles: u32):
    """One 16-row block: the caller set the packer's output and unpacker 0's strip bases."""
    zeroacc(clear_mode=1)
    zeroacc(clear_mode=1, where=1)
    setadcxy(cnt_set_mask=UNPACKER0_COUNTERS | UNPACKER1_COUNTERS, bit_mask=10)
    setadczw(cnt_set_mask=UNPACKER0_COUNTERS, bit_mask=5)
    mvmul_unpack64()
    k = 4
    while k < k_tiles:
        mvmul_unpack64()
        mvmul_math64(bfp8)
        k += 4
    mvmul_math64(bfp8)
    sfpu_mvmul_fold_body()
    pack_group(PACK_HOLD, 1, True)


@tensix
def matvec(e: GptOss, noc: Noc, weights: u32, out_mode: u32, w: NocAddr, bias: NocAddr, k: u32, blocks: u32,
           b: Slot, b_off: u32, stage: Scratch, out: SlotMut, out_off: u32, first_row_block: u32):
    """`blocks` 16-row blocks of `w x` (+ bias): tt-lab's `mvmul_bf16_dram` / `mvmul_bf16_bias_dram` /
    `mvmul_bfp8_dram_range` for one core. The weight strips (`k`-column BF16 Tensix tiles, or BFP8
    2880-column strips) start at `w` and stream through a three-slot read ring in `stage`, two in
    flight. `b` holds the input vector (BF16, `k` values). Block `i`'s 16 outputs go to `out` at
    `out_off + i * 16 * (2 or 4)` (BF16 weights), or in the SwiGLU tile layout at
    `out_off + (row / 4) * 512 + (row % 4) * 32` with `row = first_row_block + i` (BFP8). With an
    `_ACC` output mode the bias (FP32 or BF16, contiguous from `bias`) is read there first and the
    packer adds into it."""
    bfp8 = weights == W_BFP8
    fp32_out = out_mode == OUT_FP32_ACC
    acc = out_mode != OUT_BF16
    bytes = BFP8_STRIP_BYTES if bfp8 else k * 32
    assert k % 64 == 0 and b_off % 16 == 0 and b_off + k * 2 <= b.len() and stage.len() >= 3 * bytes and (not bfp8 or k == DIM)
    out_bytes = ((first_row_block + blocks + 3) // 4) * SWIGLU_TILE_BYTES if bfp8 else blocks * TILE * (4 if fp32_out else 2)
    assert out_off + out_bytes <= out.len()
    if bfp8:
        math_pack_config(BFP8, BF16, BF16, True)
        pack_config(True, False, True)
        unpack0_config(BFP8, 16, 16, 180, True, False)
    else:
        math_pack_config(BF16, BF16, FP32 if fp32_out else BF16, True)
        pack_config(True, fp32_out, acc)
        unpack0_config(BF16, 16, 16, 180, False, False)
    unpack0_destination(16)
    # mvmul_setup_counters
    set_base(UNPACK1, b, b_off)
    unpack0_row_length(1024)
    setrwc(bit_mask=15)
    ring = read_ring(stage, 3, bytes)
    bias_id = noc_id()
    if acc:
        # the bias goes where the packer accumulates, issued ahead of the strips (tt-lab: under the
        # first strip's id); `bias` addresses this core's first row's bias
        if bfp8:
            end = first_row_block + blocks
            row = first_row_block
            while row < end:
                run_end = min((row // 4 + 1) * 4, end)
                noc_read(noc, bias_id, bias.offset((row - first_row_block) * 32), out,
                         out_off + (row // 4) * SWIGLU_TILE_BYTES + (row & 3) * 32, (run_end - row) * 32)
                row = run_end
        else:
            noc_read(noc, bias_id, bias, out, out_off, blocks * TILE * (4 if fp32_out else 2))
    for i in range(min(2, blocks)):
        ring.fetch(noc, w.offset(i * bytes))
    noc_wait(noc, bias_id)  # before the first pack accumulates into it (the strips stay in flight)
    for block in range(blocks):
        strip = ring.take(noc)
        if block + 2 < blocks:
            ring.fetch(noc, w.offset((block + 2) * bytes))
        row = first_row_block + block
        if bfp8:
            set_base(PACK, out, out_off + (row // 4) * SWIGLU_TILE_BYTES + (row & 3) * 32)
        else:
            set_base(PACK, out, out_off + block * TILE * (4 if fp32_out else 2))
        set_base(UNPACK0, strip, 0)
        mvmul_block(bfp8, k // TILE)
        ring.release(strip)
    ring.finish()
    # mvmul_reset_state
    setadcxy(cnt_set_mask=ALL_COUNTERS, bit_mask=10)
    setadczw(cnt_set_mask=ALL_COUNTERS, bit_mask=15)
    setrwc(bit_mask=15)


# ---- elementwise / reduction stages (tt-lab brisc.cpp) ----
@tensix
def copy(e: GptOss, noc: Noc, src: Slot, src_off: u32, dst: SlotMut, dst_off: u32, n: u32):
    """Copy `n` bytes (16-byte aligned offsets) between slots of this core: a NOC transfer to its own L1."""
    assert src_off % 16 == 0 and dst_off % 16 == 0 and src_off + n <= src.len() and dst_off + n <= dst.len()
    if n != 0:
        fence()
        cid = noc_id()
        noc_write(noc, cid, src, src_off, local(dst, dst_off), n)
        noc_wait(noc, cid)
        fence()


@tensix
def word(e: GptOss, src: Slot, off: u32) -> u32:
    """The word at byte `off` of a slot (BRISC; e.g. a selected expert's index)."""
    fence()
    return src.word(off)


@tensix
def mark(e: GptOss, prof: SlotMut, stage: u32):
    """tt-lab's per-stage profile (`profile_stage`): add the wall-clock cycles since the previous mark to
    word `stage` of `prof` (word 15 holds the previous mark, word 14 the first; stage 15 begins)."""
    assert prof.len() >= 64 and stage < 16
    now = wall_clock()
    if stage == 15:
        for i in range(14):
            prof.set_word(4 * i, 0)
        prof.set_word(56, now)
    else:
        prof.set_word(4 * stage, prof.word(4 * stage) + (now - prof.word(60)))
    prof.set_word(60, now)
    fence()


@tensix
def argmax_bf16(e: GptOss, src: Slot, n: u32, first: u32, best: SlotMut, fresh: bool):
    """Greedy sampling on the device: fold `n` BF16 values at `src`, indices `first` on, into `best` (word 0 the
    largest value's order key, word 1 its index; `fresh` starts over). The key orders BF16 bits as numbers with
    -0 as +0, and only a larger key replaces the best, so the first index wins a tie as in the host's argmax
    (BRISC)."""
    assert n % 2 == 0 and 2 * n <= src.len() and best.len() >= 8
    fence()
    key = 0
    index = first
    if not fresh:
        key = best.word(0)
        index = best.word(4)
    # the largest strictly positive value, compared as raw bits (their order for positive BF16), a word of two at
    # a time; a chunk without one takes the order key of every value
    top = 0
    at = 0
    i = 0
    while i < n:
        w = src.word(2 * i)
        if (w & 0x80008000) != 0x80008000:
            lo = w & 0xFFFF
            hi = w >> 16
            if lo < 0x8000:
                if lo > top:
                    top = lo
                    at = i
            if hi < 0x8000:
                if hi > top:
                    top = hi
                    at = i + 1
        i += 2
    if top != 0:
        if (top | 0x8000) > key:
            key = top | 0x8000
            index = first + at
    else:
        i = 0
        while i < n:
            b = (src.word(i // 2 * 4) >> (i % 2 * 16)) & 0xFFFF
            if b == 0x8000:
                b = 0
            kb = b ^ (((0 - (b >> 15)) & 0x7FFF) | 0x8000)
            if kb > key:
                key = kb
                index = first + i
            i += 1
    best.set_word(0, key)
    best.set_word(4, index)
    fence()


@tensix
def widen_bf16(e: GptOss, src: Slot, src_off: u32, dst: SlotMut, dst_off: u32, n: u32):
    """tt-lab `load_token_embedding`'s widening: `n` BF16 values at `src` + `src_off` to FP32 at
    `dst` + `dst_off` (BRISC)."""
    assert src_off % 4 == 0 and n % 2 == 0 and src_off + 2 * n <= src.len() and dst_off + 4 * n <= dst.len()
    fence()
    i = 0
    while i < n:
        v = src.word(src_off + 2 * i)  # two BF16 values per word
        dst.set_word(dst_off + 4 * i, v << 16)
        dst.set_word(dst_off + 4 * i + 4, v & 0xFFFF0000)
        i += 2
    fence()


@tensix
def sum_sq(e: GptOss, x: Slot, x_off: u32, elements: u32, partial: SlotMut) -> u32:
    """tt-lab `sfpu_sum_of_squares`: the SFPU's partial sum of x^2 over `elements` FP32 values at
    `x` + `x_off` (its lane / reduction order); returned as FP32 bits (`partial`: 256 B scratch)."""
    assert x_off % 16 == 0 and x_off + 4 * elements <= x.len() and partial.len() >= 256 and elements <= 64 * 64
    setup_f32_sfpu(True)
    set_base(UNPACK0, x, x_off)
    set_base(PACK, partial, 0)
    whole = elements // 64
    tail = elements % 64
    unpack_f32_to_dst_blocks(0, cdiv(elements, 64), 0)
    sfpu_squares_zero_body()
    for i in range(whole):
        play(SQUARES_REPLAY, sfpu_squares_body)
    if tail != 0:
        sfpu_squares_tail_test(tail)
        sfpu_squares_tail_body()
    reset_dst_rwc()
    sfpu_squares_reduce_body()
    pack_output_4_rows()
    unpack0_row_length(64)
    unpack0_block(0)
    return partial.word(0)


@tensix
def scale_to_bf16(e: GptOss, xw: Slot, wz: u32, scale: u32, out: SlotMut, out_off: u32, elements: u32):
    """tt-lab `sfpu_scale_to_bf16`: out = bf16(x * scale * w) for `elements` FP32 values x at `xw` and
    FP32 weights w at `xw` + `wz` * 256 (both unpacked to Dst from one base)."""
    blocks = cdiv(elements, 64)
    assert wz >= blocks and wz + blocks <= 256 and (wz + blocks) * 256 <= xw.len() and out_off + 2 * elements <= out.len()
    setup_f32_sfpu(False)
    set_base(UNPACK0, xw, 0)
    set_base(PACK, out, out_off)
    unpack_f32_to_dst_blocks(0, blocks, 0)
    unpack_f32_to_dst_blocks(wz, blocks, 256)
    sfpu_scale_weight_setup(scale)
    for i in range(blocks):
        play(SCALE_WEIGHT_REPLAY, sfpu_scale_weight_body)
    pack_source_y_stride(32)
    pack_groups(blocks, (1 << (((elements - 1) % 64) // 16 + 1)) - 1)
    reset_dst_rwc()
    unpack0_row_length(64)
    unpack0_block(0)


@tensix
def add_f32(e: GptOss, dst: SlotMut, dst_off: u32, src: Slot, src_off: u32, elements: u32):
    """tt-lab `add_f32_range`: dst += src over `elements` FP32 values (packer L1 accumulation)."""
    assert dst_off + 4 * elements <= dst.len() and src_off + 4 * elements <= src.len()
    math_pack_config(BF16, BF16, FP32, True)
    pack_config(True, True, True)
    unpack0_config(FP32, 64, 1, 0, False, True)
    unpack0_destination(64)
    set_base(UNPACK0, src, src_off)
    set_base(PACK, dst, dst_off)
    pack_source_y_stride(64)
    blocks = cdiv(elements, 64)
    unpack_f32_to_dst_blocks(0, blocks, 0)
    pack_groups(blocks, (1 << (((elements - 1) % 64) // 16 + 1)) - 1)
    unpack0_block(0)


@tensix
def rope(e: GptOss, src: Slot, cs: Slot, dst: SlotMut, dst_off: u32, heads: u32):
    """tt-lab `sfpu_rope`: `heads` FP32 heads at `src` rotated with the FP32 tables at `cs` (cos at 0,
    sin at 256), packed to BF16 at `dst` + `dst_off`."""
    assert heads <= 64 and src.len() >= heads * 256 and cs.len() >= 512 and dst_off + heads * 128 <= dst.len()
    setup_f32_sfpu(False)
    set_base(UNPACK0, cs, 0)
    unpack0_row_length(64)
    unpack_f32_to_dst_block(0, 256)
    set_base_pipelined(UNPACK0, cs, 256)
    unpack_f32_to_dst_block(0, 260)
    sfpu_rope_coefficients_body()
    set_base_pipelined(UNPACK0, src, 0)
    set_base(PACK, dst, dst_off)
    unpack_f32_to_dst_blocks(0, heads, 0)
    unpack0_row_range(32, 63)  # the swapped halves: sin * (x[32..63], x[0..31])
    for head in range(heads):
        unpack_f32_to_dst_block(head, 256 + head * 4)
    unpack0_row_range(0, 31)
    for head in range(heads):
        unpack_f32_to_dst_block(head, 258 + head * 4)
    for head in range(heads):
        sfpu_rope_body()
    pack_source_y_stride(32)
    pack_groups(heads, ALL_ROWS)
    reset_dst_rwc()
    unpack0_row_length(64)
    unpack0_block(0)


@tensix
def swiglu(e: GptOss, gu: Slot, out: SlotMut, out_off: u32, first: u32, count: u32, out_first: u32):
    """tt-lab `swiglu_blocks`: the gate (at `gu`) and up (at `gu` + 92160) matvec outputs, SwiGLU tile
    layout, of blocks first..first+count, to BF16 at `out` + `out_off` + (block - out_first) * 32."""
    up_z = SWIGLU_EXPERT_BYTES // SWIGLU_TILE_BYTES
    end = first + count
    assert gu.len() >= 2 * SWIGLU_EXPERT_BYTES and out_first <= first and out_off + (end - out_first) * 32 <= out.len() and end <= K_TILES
    math_pack_config(BF16, BF16, BF16, False)
    pack_config(False, False, False)
    unpack0_config(BF16, 16, 16, 0, False, False)
    unpack0_destination(16)
    pack_source_y_stride(32)
    set_base(UNPACK0, gu, 0)
    unpack0_row_length(256)
    unpack0_dst_row(0)
    group = first // 4
    while group * 4 < end:
        group_first = group * 4
        owned_first = max(group_first, first)
        owned_end = min(group_first + 4, end)
        set_pack_output_base_pipelined(out, out_off + (owned_first - out_first) * 32)
        pack_dst_row(owned_first - group_first)
        zeroacc(clear_mode=1)
        unpack_bf16_to_srca_block(group)
        unpack_bf16_to_srca_block(up_z + group)
        move_srca_to_dst(0, 16)  # gate
        release_srca()
        move_srca_to_dst(0, 0)  # up
        release_srca()
        sfpu_swiglu_body(0)
        sfpu_swiglu_body(2)
        pack_output_rows(owned_end - owned_first)
        group += 1
    unpack0_block(0)


@tensix
def moe_reduce(e: GptOss, down4: Slot, scales: Slot, scales_off: u32, out: SlotMut, out_off: u32, first: u32,
               count: u32):
    """tt-lab `moe_reduce_blocks`: out (FP32, at `out` + `out_off` + block * 64) = sum over the four
    selected experts of scale[e] * down4[e] (BF16, SwiGLU tile layout, 23040 B apart at `down4`), blocks
    first..first+count; `scales` holds the four FP32 scale words."""
    end = first + count
    assert down4.len() >= 4 * MOE_DOWN4_EXPERT_BYTES and scales_off + 16 <= scales.len() and out_off + end * 64 <= out.len() and end <= K_TILES
    fence()
    s0 = scales.word(scales_off)
    s1 = scales.word(scales_off + 4)
    s2 = scales.word(scales_off + 8)
    s3 = scales.word(scales_off + 12)
    setup_bf16_unpack0()
    set_base(UNPACK0, down4, 0)
    unpack0_row_length(256)
    unpack0_dst_row(0)
    math_pack_config(BF16, BF16, FP32, True)
    pack_config(True, True, False)
    pack_source_y_stride(64)
    group = first // 4
    while group * 4 < end:
        f = max(group * 4, first)
        l = min(group * 4 + 4, end)
        set_pack_output_base_pipelined(out, out_off + f * TILE * 4)
        pack_dst_row(f - group * 4)
        zeroacc(clear_mode=1)
        unpack_bf16_to_srca_block(group)
        for expert in range(4):
            if expert + 1 < 4:
                unpack_bf16_to_srca_block((expert + 1) * MOE_BLOCKS + group)
            # (the inferred STALLWAIT(MATH, SFPU) here is not in tt-lab: its next MOVA2D can overwrite Dst
            # rows the previous expert's SFPU body has not loaded yet)
            move_srca_to_dst(0, 0)
            release_srca()
            if expert == 0:
                sfpu_moe_reduce_first_body(s0)
            else:
                sfpu_moe_reduce_next_body(s1 if expert == 1 else s2 if expert == 2 else s3)
        sfpu_moe_reduce_store_body()
        pack_output_rows(l - f)
        group += 1
    unpack0_block(0)


@tensix
def router_top4(e: GptOss, logits: Slot, tmp: Scratch, result: SlotMut, experts: u32):
    """tt-lab `moe_top4` for 32 or 128 experts: the SFPU sort network over the FP32 router logits at
    `logits` (`experts` values), the BRISC merge of its sorted lists, and the softmax of the four
    winners (BRISC FPU). Writes indices (4 words) then FP32 scales (4 words) to `result`; `tmp`: 512 B."""
    assert (experts == 32 or experts == 128) and logits.len() >= 4 * experts and tmp.len() >= 512 and result.len() >= 32
    wide = experts == 128
    setup_f32_sfpu(True)
    set_base(UNPACK0, logits, 0)
    set_base(PACK, tmp, 0)
    unpack0_row_length(experts)
    unpack_f32_to_dst_block(0, 0)
    if wide:
        sfpu_router_sort128_body()
        pack_source_y_stride(32)
        pack_output_4_rows()
    else:
        sfpu_router_sort_body()
        pack_source_y_stride(64)
        # only the valid halves: values (rows 0..1 of each group), then indices
        pack_group(PACK_NEXT, 3, False)
        pack_group(PACK_END, 3, True)
    unpack0_row_length(64)
    unpack0_block(0)
    # merge eight sorted four-element lists, replenishing only the winning head
    position = [0] * 8
    head = [0] * 8
    for c in range(8):
        position[c] = 2 * c
        head[c] = tmp.word(8 * c)
    sel = [0] * 4
    idx = [0] * 4
    for rank in range(4):
        best = 0
        value = head[0]
        for c in range(1, 8):
            if from_bits(head[c]) > from_bits(value):
                value = head[c]
                best = c
        pos = position[best]
        sel[rank] = value
        idx[rank] = tmp.word(4 * (pos + (1 if wide else 32)))
        if rank != 3:
            if wide:
                position[best] += 16
            else:
                position[best] += 15 if pos & 1 != 0 else 1
            head[best] = tmp.word(4 * position[best])
    # softmax of the winners (tt-lab moe_top4)
    w = [0.0] * 4
    sum = 0.0
    for i in range(4):
        w[i] = exp_approx(from_bits(sel[i]) - from_bits(sel[0]))
        sum += w[i]
    r = recip_approx(sum)
    for i in range(4):
        result.set_word(4 * i, idx[i])
        result.set_word(16 + 4 * i, bits(w[i] * r))
    fence()


# ---- attention (tt-lab attention_rv32f) ----
# SFPU Q.K scores in 16-key batches, BRISC maxima, SFPU exponentials and partial denominators, BRISC
# sums and reciprocals, SFPU value accumulation in FP32 Dst, BF16 output.
KEY_BATCH = 16
KEY_ROW = 128
SCORE_ROW = KEY_ROW + KEY_BATCH * 4
CHUNK_TOKENS = 256
ROW_BYTES = 128  # one cached head row: 64 BF16
SCORE_STRIDE = 32
GROUP = 8  # query heads per KV head
MAXIMUM_ROW = CHUNK_TOKENS * GROUP // 16
# offsets in the attention scratch slot
KEY_CHUNK = 0
VALUE_CHUNK = CHUNK_TOKENS * ROW_BYTES
SCORES = 2 * CHUNK_TOKENS * ROW_BYTES
DOT = SCORES + CHUNK_TOKENS * SCORE_STRIDE
MAXIMUM = DOT + 8192
ATTENTION_SCRATCH = MAXIMUM + 256  # bytes of scratch attention() needs


@tensix
def load_cache_chunk(noc: Noc, cache: NocAddr, first_token: u32, tokens: u32, kv_head: u32, kv_heads: u32,
                     att: SlotMut, off: u32):
    cid = noc_id()
    if kv_heads != 1:
        for t in range(tokens):
            noc_read(noc, cid, cache.offset(((first_token + t) * kv_heads + kv_head) * ROW_BYTES), att,
                     off + t * ROW_BYTES, ROW_BYTES)
    else:
        noc_read(noc, cid, cache.offset(first_token * ROW_BYTES), att, off, tokens * ROW_BYTES)
    noc_wait(noc, cid)


@tensix
def attn_unpack_setup(att: Slot, off: u32, row_length: u32):
    unpack0_config(BF16, 16, 4, 0, False, False)
    set_base(UNPACK0, att, off, CHUNK_TOKENS * ROW_BYTES)
    unpack0_row_length(row_length)
    unpack0_dst_row(0)


@tensix
def unpack_row():
    unpack0_next_row_to_srca()  # source Z += one cache row


@tensix
def unpack_keys(first_token: u32):
    unpack_bf16_to_srca_block(first_token)


@tensix
def stage_keys():
    for row in range(8):
        move_srca_to_dst(row * 8, KEY_ROW + row * 8)
    release_srca()


@tensix
def scores_tokens(tokens: u32, owned_pair: bool):
    for token in range(tokens):
        key_row = KEY_ROW + token * 4
        score_row = SCORE_ROW + token * 4
        if owned_pair:
            sfpu_attention_load_key_body(key_row)
            sfpu_attention_partial_sum_pair_body(16)
            sfpu_attention_store_four_scores_body(score_row)
        else:
            sfpu_attention_load_key_body(key_row)
            sfpu_attention_partial_sum_body(16)
            sfpu_attention_store_partial_body(score_row)
            sfpu_attention_load_key_body(key_row)
            sfpu_attention_partial_sum_body(48)
            sfpu_attention_load_partial_body(score_row)
            sfpu_reduce_subvec_sum_pair_body()
            sfpu_attention_store_scores_body(score_row)


@tensix
def scores_batch(att: SlotMut, batch: u32, tokens: u32, owned_pair: bool, maximum: Array[f32, 8]):
    """One batch of up to 16 keys: SFPU dot products, packed to DOT; BRISC copies them to SCORES and
    keeps each head's maximum."""
    scores_tokens(tokens, owned_pair)
    pack_dst_row(SCORE_ROW)
    pack_groups(tokens, ALL_ROWS)
    for token in range(tokens):
        for head in range(GROUP // 2):
            even = att.word(DOT + 4 * (token * 64 + head * 16))
            odd = even if owned_pair else att.word(DOT + 4 * (token * 64 + head * 16 + 1))
            att.set_word(SCORES + (batch + token) * SCORE_STRIDE + 4 * head, even)
            att.set_word(SCORES + (batch + token) * SCORE_STRIDE + 4 * (GROUP // 2 + head), odd)
            maximum[head] = max(maximum[head], from_bits(even))
            maximum[GROUP // 2 + head] = max(maximum[GROUP // 2 + head], from_bits(odd))


@tensix
def softmax_scores(att: SlotMut, tokens: u32):
    sfpu_constant(11, 0x3E2AAAAB)
    sfpu_constant(12, 0x3D2AAAAB)
    blocks = cdiv(tokens, 8)
    setup_f32_sfpu(True)
    set_base(UNPACK0, att, MAXIMUM, 256)
    unpack0_row_length(64)
    unpack_f32_to_dst_block(0, MAXIMUM_ROW)
    set_base(PACK, att, SCORES, CHUNK_TOKENS * SCORE_STRIDE)
    set_base_pipelined(UNPACK0, att, SCORES, CHUNK_TOKENS * SCORE_STRIDE)
    unpack0_dst_row(0)  # (also separates the WRCFG from the UNPACR)
    unpack0_block(0)
    unpack0_dst_x(blocks * 64 - 1)
    unpack0_to_dst()
    row = 0
    while row < blocks * 4:
        sfpu_attention_exp_half(0, 0, MAXIMUM_ROW, row)
        sfpu_attention_exp_half(2, 1, MAXIMUM_ROW, row)
        row += 4
    pack_source_y_stride(64)
    pack_groups(blocks, ALL_ROWS)
    sum_blocks = tokens // 8
    if sum_blocks > 1:
        # the partial denominators: eight-token blocks summed by packer L1 accumulation into DOT
        set_base(PACK, att, DOT, 8192)
        pack_group(PACK_NEXT, ALL_ROWS, True)
        pack_config(True, True, True)
        for i in range(1, sum_blocks - 1):
            pack_group(PACK_NEXT, ALL_ROWS, True)
        pack_group(PACK_END, ALL_ROWS, True)
    reset_dst_rwc()
    sfpu_constant(11, 0x40E00000)
    sfpu_constant(12, 0xC0E00000)
    unpack0_row_length(64)


@tensix
def accumulate_head(score: u32):
    sfpu_attention_scale_body(score)
    play(ACCUMULATE_REPLAY, sfpu_attention_accumulate_body)


@tensix
def accumulate_token(att: Slot, token: u32, head_first: u32, heads: u32):
    s = SCORES + token * SCORE_STRIDE + 4 * head_first
    s0 = att.word(s)
    s1 = att.word(s + 4)
    # (the inferred STALLWAIT(MATH, SFPU) before this is not in tt-lab: Dst is checked as one resource, so
    # the FPU waits for the previous token's SFPU accumulation (rows 0..31) before staging row 32)
    move_srca_to_dst(0, 32)
    release_srca()
    sfpu_attention_load_value_body()
    accumulate_head(s0)
    accumulate_head(s1)
    if heads == 8:
        for h in range(2, 8):
            accumulate_head(att.word(s + 4 * h))
    reset_dst_rwc()


@tensix
def accumulate_chunk(att: Slot, tokens: u32, head_first: u32, heads: u32):
    unpack_row()  # prime the first bank; the loop unpacks one bank ahead
    token = 0
    while token + 1 < tokens:
        unpack_row()
        accumulate_token(att, token, head_first, heads)
        token += 1
    accumulate_token(att, token, head_first, heads)


@tensix
def attention(e: GptOss, noc: Noc, kc: NocAddr, vc: NocAddr, sc: NocAddr, first: u32, count: u32, kv_heads: u32,
              sink_first: u32, head_first: u32, heads: u32, query: Slot, query_off: u32, sinks: Slot, att: Scratch,
              out: SlotMut, out_off: u32):
    """tt-lab `attention_rv32f` for one shard: `kv_heads` KV heads (1, or 8 at one tile) over cache tokens
    first..first+count, in chunks of 256 tokens; over 256 tokens the scores spill to the DRAM score cache
    `sc` (count * 32 bytes) between the passes. `query`: this shard's BF16 query heads (8 per KV head,
    from head 0 at `query_off`); `sinks`: the layer's 64 BF16 sinks, of which heads `sink_first`.. belong to this shard's
    KV heads; `heads` (8, or 2 when four shards share a KV head) starting at `head_first` of the group.
    Output: BF16 heads at `out` + `out_off`. `att`: ATTENTION_SCRATCH bytes."""
    assert count >= 1 and att.len() >= ATTENTION_SCRATCH and (heads == 8 or heads == 2)
    assert query_off + kv_heads * GROUP * ROW_BYTES <= query.len() and sinks.len() >= 128
    assert out_off + kv_heads * heads * ROW_BYTES <= out.len()
    owned_pair = heads == 2
    spill = count > CHUNK_TOKENS
    sid = noc_id()
    for kv_head in range(kv_heads):
        sink_base = sink_first + kv_head * GROUP
        local_base = kv_head * GROUP
        # scores
        setup_bf16_unpack0()
        pack_config(True, True, False)
        set_base(PACK, att, DOT, 8192)
        fence()
        maximum = [0.0] * 8
        for h in range(GROUP):
            maximum[h] = from_bits(sinks.half(2 * (sink_base + h)) << 16)
        # attention_stage_query_sfpu
        math_pack_config(BF16, BF16, FP32, False)
        unpack0_row_length(128 if owned_pair else 512)
        set_base(UNPACK0, query, query_off + (local_base + head_first) * ROW_BYTES)
        unpack0_dst_row(0)
        unpack0_to_srca()
        move_srca_to_dst(0, 16)
        if not owned_pair:
            move_srca_to_dst(8, 32)
            move_srca_to_dst(16, 48)
            move_srca_to_dst(24, 64)
        release_srca()
        # hand-placed (tt-lab's): the unpacker's reconfiguration below waits for the MOVA2Ds still reading
        # SrcA; configuration hazards are outside the checker's model (BRISC writes, Auto TTSync)
        stallwait(stall_res=STALL_THCON, wait_res=WAIT_FPU)
        attn_unpack_setup(att, KEY_CHUNK, 1024)
        pack_source_y_stride(64)
        chunk = 0
        while chunk < count:
            cc = min(CHUNK_TOKENS, count - chunk)
            load_cache_chunk(noc, kc, first + chunk, cc, kv_head, kv_heads, att, KEY_CHUNK)
            math_pack_config(BF16, BF16, FP32, True)
            unpack_keys(0)
            batch = 0
            while batch + KEY_BATCH < cc:
                unpack_keys(batch + KEY_BATCH)
                stage_keys()
                scores_batch(att, batch, KEY_BATCH, owned_pair, maximum)
                batch += KEY_BATCH
            stage_keys()
            scores_batch(att, batch, cc - batch, owned_pair, maximum)
            if spill:
                noc_write(noc, sid, att, SCORES, sc.offset(chunk * SCORE_STRIDE), cc * SCORE_STRIDE)
                noc_wait(noc, sid)
            chunk += CHUNK_TOKENS
        # denominators
        den = [0.0] * 8
        for h in range(GROUP):
            den[h] = exp_approx(from_bits(sinks.half(2 * (sink_base + h)) << 16) - maximum[h])
        for i in range(64):
            att.set_word(MAXIMUM + 4 * i, bits(maximum[i & (GROUP - 1)]))
        fence()
        chunk = 0
        while chunk < count:
            cc = min(CHUNK_TOKENS, count - chunk)
            if spill:
                noc_read(noc, sid, sc.offset(chunk * SCORE_STRIDE), att, SCORES, cc * SCORE_STRIDE)
                noc_wait(noc, sid)
            softmax_scores(att, cc)
            reduced = cc // 8 * 8 if cc >= 16 else 0
            if reduced != 0:
                for token in range(8):
                    for hp in range(GROUP // 2):
                        den[2 * hp] += from_bits(att.word(DOT + 4 * (token * GROUP + 2 * hp)))
                        den[2 * hp + 1] += from_bits(att.word(DOT + 4 * (token * GROUP + 2 * hp + 1)))
            for token in range(reduced, cc):
                for hp in range(GROUP // 2):
                    den[2 * hp] += from_bits(att.word(SCORES + token * SCORE_STRIDE + 4 * (2 * hp)))
                    den[2 * hp + 1] += from_bits(att.word(SCORES + token * SCORE_STRIDE + 4 * (2 * hp + 1)))
            if spill:
                noc_write(noc, sid, att, SCORES, sc.offset(chunk * SCORE_STRIDE), cc * SCORE_STRIDE)
                noc_wait(noc, sid)
            chunk += CHUNK_TOKENS
        recip = [0.0] * 8
        for h in range(8):
            recip[h] = recip_approx(den[h])
        # values
        math_pack_config(BF16, BF16, FP32, True)  # FP32 Dst for the SFPU
        sfpu_attention_zero_body()
        math_pack_config(TF32, FP32, FP32, True)
        unpack0_destination(16)
        attn_unpack_setup(att, VALUE_CHUNK, 64)
        chunk = 0
        while chunk < count:
            cc = min(CHUNK_TOKENS, count - chunk)
            if spill:
                noc_read(noc, sid, sc.offset(chunk * SCORE_STRIDE), att, SCORES, cc * SCORE_STRIDE)
                noc_wait(noc, sid)
                fence()
            load_cache_chunk(noc, vc, first + chunk, cc, kv_head, kv_heads, att, VALUE_CHUNK)
            accumulate_chunk(att, cc, head_first, heads)
            unpack0_block(0)
            chunk += CHUNK_TOKENS
        # normalize and pack
        setup_f32_sfpu_pack(False)
        for h in range(heads):
            sfpu_attention_normalize_body(h * 4, bits(recip[head_first + h]))
        set_base(PACK, out, out_off + kv_head * heads * ROW_BYTES)
        pack_source_y_stride(32)
        pack_dst_row(0)
        pack_groups(heads, ALL_ROWS)


# ---- tt-lab's SFPU bodies (src/fw/kernels.sfpu), as value code ----
# The same operations in the same order as tt-lab's: LRegs are allocated, copies and instruction gaps
# inserted by the compiler (ttpy.sfpu.lang); registers are fixed only at entry and exit (the
# contracts). Each body assumes the caller owns Dst, the configuration and the waits around it.


@sfpu()
def sfpu_mvmul_fold_body():
    a = sfpload(0)
    b = sfpload(2)
    c = sfpload(8)
    d = sfpload(10)
    a = sfpadd(a, c)
    b = sfpadd(b, d)
    sfpstore(a, 0)
    sfpstore(b, 2)


@sfpu(outputs={"acc0": 4, "acc1": 5})
def sfpu_moe_reduce_first_body(scale_bits: u32):
    a = sfpload(0, fmt="bf16")
    b = sfpload(2, fmt="bf16")
    scale = sfploadi(scale_bits)
    acc0 = sfpmul(a, scale)
    acc1 = sfpmul(b, scale)
    return acc0, acc1


@sfpu(inputs={"acc0": 4, "acc1": 5}, outputs={"out0": 4, "out1": 5})
def sfpu_moe_reduce_next_body(scale_bits: u32, acc0, acc1):
    a = sfpload(0, fmt="bf16")
    b = sfpload(2, fmt="bf16")
    scale = sfploadi(scale_bits)
    out0 = sfpmad(a, scale, acc0)
    out1 = sfpmad(b, scale, acc1)
    return out0, out1


@sfpu(inputs={"acc0": 4, "acc1": 5})
def sfpu_moe_reduce_store_body(acc0, acc1):
    sfpstore(acc0, 0)
    sfpstore(acc1, 2)


@sfpu(outputs={"scale": 6})
def sfpu_scale_weight_setup(scale_bits: u32):
    scale = sfploadi(scale_bits)
    return scale


@sfpu(inputs={"scale": 6}, preserve=(6,))
def sfpu_scale_weight_body(scale):
    a = sfpload(0)
    b = sfpload(2)
    # inputs and weights occupy the lower and upper halves of FP32 Dst
    c = sfpload(256)
    d = sfpload(258)
    a = sfpmul(a, scale)
    b = sfpmul(b, scale)
    a = sfpmul(a, c)
    b = sfpmul(b, d)
    sfpstore(a, 0)
    sfpstore(b, 2, addrmod=1)  # advance the Dst RWC by four rows


@sfpu(outputs={"e": 4, "f": 5, "g": 6, "h": 7})
def sfpu_rope_coefficients_body():
    e = sfpload(256)
    f = sfpload(258)
    g = sfpload(260)
    h = sfpload(262)
    return e, f, g, h


@sfpu(inputs={"e": 4, "f": 5, "g": 6, "h": 7}, preserve=(4, 5, 6, 7))
def sfpu_rope_body(e, f, g, h):
    a = sfpload(0)
    b = sfpload(2)
    c = sfpload(256)
    d = sfpload(258)
    a = sfpmul(a, e)
    b = sfpmul(b, f)
    a = sfpmad(c, g, a)
    b = sfpmad(d, h, b)
    sfpstore(a, 0)
    sfpstore(b, 2, addrmod=1)


@sfpu(outputs={"acc0": 4, "acc1": 5})
def sfpu_squares_zero_body():
    acc0 = ZERO
    acc1 = ZERO
    return acc0, acc1


@sfpu(inputs={"acc0": 4, "acc1": 5}, outputs={"out0": 4, "out1": 5})
def sfpu_squares_body(acc0, acc1):
    a = sfpload(0)
    b = sfpload(2, addrmod=1)
    out0 = sfpmad(a, a, acc0)
    out1 = sfpmad(b, b, acc1)
    return out0, out1


@sfpu(outputs={"test": 6})
def sfpu_squares_tail_test(tail: u32):
    # 2 * lane - tail: lanes at or past the tail test >= 0 below (tt-lab sfpu_sum_of_squares)
    test = sfpiadd(LANE, 0 - tail)
    return test


@sfpu(inputs={"acc0": 4, "acc1": 5, "test": 6}, outputs={"out0": 4, "out1": 5})
def sfpu_squares_tail_body(acc0, acc1, test):
    a = sfpload(0)
    b = sfpload(2, addrmod=1)
    with sfpiadd(test, 0, cc="gte0"):
        a = ZERO
        b = ZERO
    out0 = sfpmad(a, a, acc0)
    out1 = sfpmad(b, b, acc1)
    return out0, out1


@sfpu(outputs={"v0": 6, "v1": 7})
def sfpu_attention_load_value_body():
    v0 = sfpload(32)
    v1 = sfpload(34)
    return v0, v1


@sfpu(outputs={"scale": 0})
def sfpu_attention_scale_body(scale_bits: u32):
    scale = sfploadi(scale_bits)
    return scale


@sfpu(inputs={"scale": 0, "v0": 6, "v1": 7}, preserve=(6, 7))
def sfpu_attention_accumulate_body(scale, v0, v1):
    # address modifier 1 advances the Dst RWC by four rows; the caller resets it after its last head
    a = sfpload(0)
    b = sfpload(2)
    a = sfpmad(v0, scale, a)
    b = sfpmad(v1, scale, b)
    sfpstore(a, 0)
    sfpstore(b, 2, addrmod=1)


@sfpu(outputs={"k0": 6, "k1": 7})
def sfpu_attention_load_key_body(key: u32):
    # each half reloads the key because the transpose clobbers all eight LRegs
    k0 = sfpload(key)
    k1 = sfpload(key + 2)
    return k0, k1


@sfpu_helper
def attention_transpose_sum(a, b, c, d):
    a, b, c, d = sfptransp(a, b, c, d)
    ab = sfpadd(b, a)
    cd = sfpadd(d, c)
    sum = sfpadd(cd, ab)
    return sum


@sfpu(inputs={"k0": 6, "k1": 7}, outputs={"sum": 4})
def sfpu_attention_partial_sum_body(query: u32, k0, k1):
    q0 = sfpload(query, fmt="bf16")
    q1 = sfpload(query + 2, fmt="bf16")
    a = sfpmul(q0, k0)
    q0 = sfpload(query + 4, fmt="bf16")
    a = sfpmad(q1, k1, a)
    b = sfpmul(q0, k0)
    q1 = sfpload(query + 6, fmt="bf16")
    b = sfpmad(q1, k1, b)
    q0 = sfpload(query + 16, fmt="bf16")
    q1 = sfpload(query + 18, fmt="bf16")
    c = sfpmul(q0, k0)
    q0 = sfpload(query + 20, fmt="bf16")
    c = sfpmad(q1, k1, c)
    d = sfpmul(q0, k0)
    q1 = sfpload(query + 22, fmt="bf16")
    d = sfpmad(q1, k1, d)
    sum = attention_transpose_sum(a, b, c, d)
    return sum


@sfpu(inputs={"k0": 6, "k1": 7}, outputs={"sum": 4})
def sfpu_attention_partial_sum_pair_body(query: u32, k0, k1):
    q0 = sfpload(query, fmt="bf16")
    q1 = sfpload(query + 2, fmt="bf16")
    a = sfpmul(q0, k0)
    q0 = sfpload(query + 4, fmt="bf16")
    a = sfpmad(q1, k1, a)
    b = sfpmul(q0, k0)
    q1 = sfpload(query + 6, fmt="bf16")
    b = sfpmad(q1, k1, b)
    # duplicate heads, not reduction terms: the original tree in each subvector
    sum = attention_transpose_sum(a, b, a, b)
    return sum


@sfpu(inputs={"sum": 4})
def sfpu_attention_store_partial_body(row: u32, sum):
    sfpstore(sum, row)


@sfpu(outputs={"partial": 5})
def sfpu_attention_load_partial_body(row: u32):
    partial = sfpload(row)
    return partial


@sfpu(inputs={"even": 5, "odd": 4}, outputs={"even": 5, "odd": 4})
def sfpu_attention_store_scores_body(row: u32, even, odd):
    odd = sfpmuli(odd, 0x3E00)  # 1/sqrt(64)
    even = sfpmuli(even, 0x3E00)
    sfpstore(even, row)
    sfpstore(odd, row + 2)
    return even, odd


@sfpu()
def sfpu_attention_normalize_body(offset: u32, scale_bits: u32):
    scale = sfploadi(scale_bits)
    a = sfpload(offset)
    b = sfpload(offset + 2)
    a = sfpmul(a, scale)
    b = sfpmul(b, scale)
    sfpstore(a, offset)
    sfpstore(b, offset + 2)


@sfpu_helper
def reduce_subvec_sum(x):
    # sum each eight-lane subvector in the original rotate / add order
    t = sfpshft2(x, mode="rotate")
    x = sfpadd(t, x)
    t = sfpshft2(x, mode="rotate")
    t = sfpshft2(t, mode="rotate")
    x = sfpadd(t, x)
    t = sfpshft2(x, mode="rotate")
    t = sfpshft2(t, mode="rotate")
    t = sfpshft2(t, mode="rotate")
    t = sfpshft2(t, mode="rotate")
    x = sfpadd(t, x)
    return x


@sfpu(inputs={"sum": 4})
def sfpu_attention_store_four_scores_body(row: u32, sum):
    sum = reduce_subvec_sum(sum)
    sum = sfpmuli(sum, 0x3E00)  # 1/sqrt(64)
    sfpstore(sum, row)


@sfpu(inputs={"acc0": 4, "acc1": 5})
def sfpu_squares_reduce_body(acc0, acc1):
    # the caller resets the Dst RWC first (tt-lab: setrwc(dst=0) in the body)
    x = sfpadd(acc1, acc0)
    # replicate then transpose to expose each eight-lane row in a separate vector
    a, b, c, d = sfptransp(x, x, x, x)
    x = sfpadd(b, a)
    x = sfpadd(c, x)
    x = sfpadd(d, x)
    x = reduce_subvec_sum(x)
    sfpstore(x, 0)


@sfpu_helper
def rotate_pair(x, y):
    a = sfpshft2(x, mode="rotate")
    b = sfpshft2(y, mode="rotate")
    return a, b


@sfpu_helper
def reduce_subvec_sum_pair(x, y):
    a, b = rotate_pair(x, y)
    x = sfpadd(a, x)
    y = sfpadd(b, y)
    a, b = rotate_pair(x, y)
    a, b = rotate_pair(a, b)
    x = sfpadd(a, x)
    y = sfpadd(b, y)
    a, b = rotate_pair(x, y)
    a, b = rotate_pair(a, b)
    a, b = rotate_pair(a, b)
    a, b = rotate_pair(a, b)
    x = sfpadd(a, x)
    y = sfpadd(b, y)
    return x, y


@sfpu(inputs={"x": 4, "y": 5}, outputs={"x": 4, "y": 5})
def sfpu_reduce_subvec_sum_pair_body(x, y):
    x, y = reduce_subvec_sum_pair(x, y)
    return x, y


@sfpu()
def sfpu_attention_zero_body():
    sfpstore(ZERO, 0)
    sfpstore(ZERO, 2)
    sfpstore(ZERO, 4)
    sfpstore(ZERO, 6)
    sfpstore(ZERO, 8)
    sfpstore(ZERO, 10)
    sfpstore(ZERO, 12)
    sfpstore(ZERO, 14)
    sfpstore(ZERO, 16)
    sfpstore(ZERO, 18)
    sfpstore(ZERO, 20)
    sfpstore(ZERO, 22)
    sfpstore(ZERO, 24)
    sfpstore(ZERO, 26)
    sfpstore(ZERO, 28)
    sfpstore(ZERO, 30)


@sfpu_helper
def exp_negative(x):
    # nonpositive x; the integer predicate keeps the cutoff at x <= -20. The constant registers the
    # entry contract declares hold some of the broadcasts.
    result = ZERO
    test = sfpadd(x, sfploadi(0x41A00000))
    with sfpiadd(test, -1, cc="gte0"):
        z = sfpmul(x, sfploadi(0x3FB8AA3B))
        magic = sfploadi(0x4B400000)
        rounded = sfpadd(z, magic)
        n = sfpadd(rounded, magic, negate_b=True)
        r = sfpadd(x, sfpmul(n, sfploadi(0x3F317218)), negate_b=True)
        r2 = sfpmul(r, r)
        p = sfpadd(r, sfploadi(0x3F800000))
        p = sfpmad(r2, sfploadi(0x3F000000), p)  # r^2 / 2
        r3 = sfpmul(r, r2)
        r4 = sfpmul(r2, r2)
        p = sfpmad(r3, sfploadi(0x3E2AAAAB), p)  # r^3 / 6
        r5 = sfpmul(r, r4)
        p = sfpmad(r4, sfploadi(0x3D2AAAAB), p)  # r^4 / 24
        p = sfpmad(r5, sfploadi(0x3C088889), p)  # r^5 / 120
        exponent = sfpiadd(rounded, 127)
        scale = sfpsetexp(ZERO, exponent)
        result = sfpmul(scale, p)
    return result


@sfpu(constants={11: 0x3E2AAAAB, 12: 0x3D2AAAAB, 13: 0x3FB8AA3B, 14: 0x3F317218}, outputs={"result": 7})
def sfpu_attention_exp_half(score_off: u32, addrmod: u32, maximum_row: u32, row: u32):
    maximum_off = sub32(add32(maximum_row, score_off), row)
    score = sfpload(score_off)
    maximum = sfpload(maximum_off)
    result = exp_negative(sfpadd(score, maximum, negate_b=True))
    sfpstore(result, score_off, addrmod=addrmod)
    return result


@sfpu(constants={11: 0x40E00000, 12: 0xC0E00000, 13: 0x3FB8AA3B, 14: 0x3F317218})
def sfpu_swiglu_body(offset: u32):
    x = sfpmin(sfpload(16 + offset, fmt="bf16"), sfploadi(0x40E00000))
    z = sfpmul(x, sfploadi(0x3FD9DB23))
    e = exp_negative(sfpsetsgn(z, sign=1))
    denominator = sfpadd(e, sfploadi(0x3F800000))
    r = sfprecip(denominator)
    correction = sfpmad(denominator, r, sfploadi(0x40000000), negate_product=True)
    r = sfpmul(r, correction)
    x = sfpmin(sfpload(16 + offset, fmt="bf16"), sfploadi(0x40E00000))
    with sfpsetcc(x, cc="lt0"):
        r = sfpmul(e, r)
    up = sfpmin(sfpload(offset, fmt="bf16"), sfploadi(0x40E00000))
    up = sfpmax(up, sfploadi(0xC0E00000))
    up = sfpadd(up, sfploadi(0x3F800000))
    result = sfpmul(x, r)
    result = sfpmul(result, up)
    sfpstore(sfpround(result, fmt="bf16", rounding="nearest"), offset, fmt="bf16")


@sfpu()
def sfpu_router_sort128_body():
    """tt-lab `router_top4_sfpu<128>`'s sort network: the 128 router logits (rows 0, 2, 4, 6) with
    their indices; each column keeps and sorts four of every sixteen inputs, then the candidates merge
    into eight sorted four-element lists, values at row 0 and indices at row 2 (raw INT32 stores)."""
    a = sfpload(0)
    b = sfpload(2)
    c = sfpload(4)
    d = sfpload(6)
    ia = sfpiadd(LANE, 0)
    ib = sfpiadd(ia, 1)
    ic = sfpiadd(ia, 64)
    id = sfpiadd(ia, 65)
    a, b, ia, ib = sfpswap(a, b, mode=3, index=(ia, ib))
    c, d, ic, id = sfpswap(c, d, mode=3, index=(ic, id))
    a, c, ia, ic = sfpswap(a, c, mode=3, index=(ia, ic))
    b, d, ib, id = sfpswap(b, d, mode=3, index=(ib, id))
    b, c, ib, ic = sfpswap(b, c, mode=3, index=(ib, ic))
    a, b, c, d, ia, ib, ic, id = sfptransp(a, b, c, d, ia, ib, ic, id)
    a, b, ia, ib = sfpswap(a, b, mode=1, index=(ia, ib))
    c, d, ic, id = sfpswap(c, d, mode=1, index=(ic, id))
    a, b, c, d, ia, ib, ic, id = sfptransp(a, b, c, d, ia, ib, ic, id)
    a, c, ia, ic = sfpswap(a, c, mode=2, index=(ia, ic))
    b, d, ib, id = sfpswap(b, d, mode=2, index=(ib, id))
    a, b, ia, ib = sfpswap(a, b, mode=2, index=(ia, ib))
    c, d, ic, id = sfpswap(c, d, mode=2, index=(ic, id))
    a, b, c, d, ia, ib, ic, id = sfptransp(a, b, c, d, ia, ib, ic, id)
    a, c, ia, ic = sfpswap(a, c, mode=1, index=(ia, ic))
    a, b, c, d, ia, ib, ic, id = sfptransp(a, b, c, d, ia, ib, ic, id)
    a, c, ia, ic = sfpswap(a, c, mode=1, index=(ia, ic))
    b, d, ib, id = sfpswap(b, d, mode=1, index=(ib, id))
    a, b, ia, ib = sfpswap(a, b, mode=1, index=(ia, ib))
    c, d, ic, id = sfpswap(c, d, mode=1, index=(ic, id))
    a, b, c, d, ia, ib, ic, id = sfptransp(a, b, c, d, ia, ib, ic, id)
    sfpstore(a, 0, fmt="int32")
    sfpstore(ia, 2, fmt="int32")


@sfpu()
def sfpu_router_sort_body():
    """tt-lab `router_top4_sfpu<32>`'s sort network: the 32 router logits (rows 0 and 2, FP32) with
    their indices (2 * lane, 2 * lane + 1) sorted by argmax swaps: each column's eight-lane rows end
    as sorted four-element lists, values at rows 0 / 2, indices at 4 / 6 (raw INT32 stores)."""
    a = sfpload(0)
    b = sfpload(2)
    ia = sfpiadd(LANE, 0)
    ib = sfpiadd(ia, 1)
    a, b, ia, ib = sfpswap(a, b, mode=3, index=(ia, ib))
    a, b, c, d, ia, ib, ic, id = sfptransp(a, b, None, None, ia, ib, None, None)
    a, b, ia, ib = sfpswap(a, b, mode=1, index=(ia, ib))
    a, b, c, d, ia, ib, ic, id = sfptransp(a, b, c, d, ia, ib, ic, id)
    a, b, ia, ib = sfpswap(a, b, mode=1, index=(ia, ib))
    sfpstore(a, 0, fmt="int32")
    sfpstore(b, 2, fmt="int32")
    sfpstore(ia, 4, fmt="int32")
    sfpstore(ib, 6, fmt="int32")

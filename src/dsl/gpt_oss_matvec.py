# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""gpt_oss_matvec: one core's rows of a gpt-oss BF16 matvec y = W x (+ bias), tt-lab's mapping
(src/fw/brisc.cpp mvmul_bf16_dram / mvmul_bf16_bias_dram): Q / K / V, attention output,
router, LM head. Host: src/tt_backend.cpp.

W is in tt-lab's .ttq layout: per 16-row block, k / 16 BF16 16x16 Tensix tiles (a "strip"); this
core's strips are contiguous at byte w_off of DRAM page w_page (each page is one core's stripe, in
its own bank). x (BF16, k values) is read into L1 once; the strips stream through a three-strip ring
inside the engine. Outputs go out in chunks of `chunk` blocks (FP32 or BF16; with a bias the packer
accumulates onto it in L1).
"""
from ttpy.dsl import kernel, Args, Choice, Scratch, Buffer, u32
from lib import gptoss

W_BF16 = 0
STRIP_ROWS = 16


class GptOssMatvecArgs(Args):
    out_mode: Choice("bf16", "fp32_acc", "bf16_acc")  # the engine's OUT_* codes, in order
    k: u32  # columns (input values)
    blocks: u32  # 16-row blocks of this core
    chunk: u32  # blocks per output chunk
    w_page: u32  # DRAM page holding this core's strips
    w_off: u32  # byte offset of its first strip in the page
    bias_off: u32  # byte offset of its bias (FP32 / BF16 by out_mode) in the bias tensor
    out_off: u32  # byte offset of its output in the output tensor
    l1: Scratch
    w: Buffer
    x: Buffer
    bias: Buffer
    out: Buffer


@kernel(args=GptOssMatvecArgs)
def gpt_oss_matvec(k):
    a = k.args
    e = k.tensix.init_gptoss()
    mode = 1 if a.out_mode == "fp32_acc" else (2 if a.out_mode == "bf16_acc" else 0)
    ob = STRIP_ROWS * (4 if a.out_mode == "fp32_acc" else 2)  # output bytes per block
    sb = a.k * 32  # strip bytes
    xv = k.l1.bytes(a.k * 2)
    stage = k.l1.bytes(3 * sb)
    out = k.l1.bytes(a.chunk * ob)
    k.noc.read(a.x.locate(0), xv, a.k * 2)
    w = a.w.locate(a.w_page).offset(a.w_off)
    for c in range(cdiv(a.blocks, a.chunk)):
        first = c * a.chunk
        n = min(a.chunk, a.blocks - first)
        e.matvec(W_BF16, mode, w.offset(first * sb), a.bias.locate(0).offset(a.bias_off + first * ob), a.k, n, xv, 0, stage, out, 0, 0)
        k.noc.write(out, a.out.locate(0).offset(a.out_off + first * ob), n * ob)

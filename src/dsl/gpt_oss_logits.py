# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""gpt_oss_logits: final RMSNorm and this core's rows of the LM head (BF16 logits), tt-lab's mapping
(src/fw/brisc.cpp final_logits: 256-block chunks, each written out as it completes; tt-lab
sends them to host memory over PCIe, here to DRAM), and the largest of them with its index (`best`), for the host to
pick the greedy token from every core's.
"""
from ttpy.dsl import kernel, Args, Flags, Scratch, Buffer, Words, u32, bits, from_bits, fma, rsqrt_approx
from lib import gptoss

DIM = 2880
INV_DIM = 1.0 / DIM
NORM_EPS = 1e-5
WZ = 48
NREC = 768
MAX_MEMBERS = 8
MESH_MEMBERS = 32  # four chips of eight cores
CHUNK = 256  # blocks per chunk (tt-lab: the L1 between its matvec output and SwiGLU buffers)
W_BF16 = 0
OUT_BF16 = 0
P_NORM = 1
P_LOGITS = 11
P_IO = 13
P_BEGIN = 15


class GptOssLogitsArgs(Args):
    flags: Flags("profile")
    shards: u32
    r_first: u32
    r_count: u32
    l_first: u32  # this core's LM head row blocks
    l_blocks: u32
    me: u32
    l1: Scratch
    sync: u32[32]  # one flag per round and member
    peers: Words
    x: Buffer  # residual stream (FP32 vector)
    norm_w: Buffer  # output norm weights (FP32)
    w: Buffer  # this core's LM head strips
    logits: Buffer  # BF16 logits
    best: Buffer  # this core's largest logit: its order key and index (16 bytes)
    prof: Buffer


@kernel(args=GptOssLogitsArgs, shapes=("single", "grouped", "mesh"), varying=("me", "r_first", "r_count", "l_first", "l_blocks"))
def gpt_oss_logits(k):
    a = k.args
    f = a.flags
    e = k.tensix.init_gptoss()
    prof = k.l1.bytes(64)
    if f.profile:
        e.mark(prof, P_BEGIN)
    xw = k.l1.bytes((WZ + 45) * 256)
    partial = k.l1.bytes(256)
    nrec = k.l1.bytes(NREC)
    nvec = k.l1.bytes(DIM * 2)
    stage = k.l1.bytes(3 * DIM * 32)
    out = k.l1.bytes(CHUNK * 32)
    best = k.l1.bytes(16)
    if k.mesh:
        # tt-lab across chips: every shard gathers the whole residual and normalizes it alone
        recv = k.l1.bytes(16)
        ret = k.l1.bytes(64)
        group = k.group(recv, ret, rounds=("x",), round_bytes=16, max_members=MESH_MEMBERS)
        assert a.r_first == 180 * a.me // a.shards * 16 and a.r_count == 180 * (a.me + 1) // a.shards * 16 - a.r_first
    elif k.grouped:
        recv = k.l1.bytes(2 * MAX_MEMBERS * NREC)
        ret = k.l1.bytes(64)
        group = k.group(recv, ret, rounds=("norm", "nvec"), round_bytes=MAX_MEMBERS * NREC, max_members=MAX_MEMBERS)
        # the gathers' partitions are the host's slices (tt-lab's mapping)
        assert a.r_first == 45 * a.me // a.shards * 64 and a.r_count == 45 * (a.me + 1) // a.shards * 64 - a.r_first
    n = a.r_count
    xn = DIM if k.mesh else n  # the normalized elements: the whole vector across chips
    if k.mesh:
        k.noc.read(a.x.locate(0).offset(a.r_first * 4), nrec, n * 4)
        group.gather(nrec, xw, lambda m: 180 * m // a.shards * 64, round="x")
        k.noc.read(a.norm_w.locate(0), xw.at(WZ * 256, DIM * 4, 45 * 256))
    else:
        k.noc.read(a.x.locate(0).offset(a.r_first * 4), xw.at(0, n * 4, WZ * 256))
        k.noc.read(a.norm_w.locate(0).offset(a.r_first * 4), xw.at(WZ * 256, n * 4, 45 * 256))
    psum = e.sum_sq(xw, 0, xn, partial)
    s = 0.0  # tt-lab: the shards' partial sums added in shard order, rsqrt(sum / 2880 + 1e-5) (BRISC FPU)
    if k.grouped and not k.mesh:
        mb, base = group.exchange(partial, round="norm")
        for m in range(a.shards):
            s += from_bits(e.word(mb, base + m * 256))
    else:
        s += from_bits(psum)
    scale = bits(rsqrt_approx(fma(s, INV_DIM, NORM_EPS)))
    if k.grouped and not k.mesh:
        e.scale_to_bf16(xw, WZ, scale, nrec, 0, n)
        # every shard's normalized slice straight into place in every shard's vector (groups of 4 row
        # blocks: 5 or 6 x 64 values per shard)
        group.gather(nrec, nvec, lambda m: (45 * m // a.shards) * 128, round="nvec")
    else:
        e.scale_to_bf16(xw, WZ, scale, nvec, 0, xn)
    if f.profile:
        e.mark(prof, P_NORM)
    for c in range(cdiv(a.l_blocks, CHUNK)):
        first = c * CHUNK
        nb = min(CHUNK, a.l_blocks - first)
        e.matvec(W_BF16, OUT_BF16, a.w.locate(0).offset(first * DIM * 32), a.w.locate(0), DIM, nb, nvec, 0, stage, out, 0, 0)
        k.noc.write(out, a.logits.locate(0).offset((a.l_first + first) * 32), nb * 32)
        e.argmax_bf16(out, nb * 16, (a.l_first + first) * 16, best, c == 0)
    k.noc.write(best, a.best.locate(0), 16)
    if f.profile:
        e.mark(prof, P_LOGITS)
        k.noc.write(prof, a.prof.locate(0), 64)

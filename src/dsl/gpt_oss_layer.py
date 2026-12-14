# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""gpt_oss_layer: one gpt-oss decoder layer for one core (shard), tt-lab's mapping (src/fw/brisc.cpp:
rms_norm_to_bf16_vector, attention_phase, run_attention_output_projection, add_projected_to_residual, moe).
Host: src/tt_backend.cpp.

Two stages, compiled as three images (variant `stages`):
- `layer`: both stages in one launch (the residual stays in L1 between them);
- `attn` / `moe`: one stage per launch (the residual goes through DRAM between them).

Attention stage:
    x (FP32 residual stream; layer 0: the token's BF16 embedding row, widened)
    -> RMSNorm (each shard sums its slice; the shards' partial sums meet in the group mailbox, added
       in shard order) -> normalized BF16 vector (slices gathered into place)
    -> Q / K / V matvecs (this shard's heads) + bias, RoPE on Q and K, K / V appended to the KV cache
    -> attention with sinks over the cache window -> this shard's heads (gathered: all heads)
    -> output projection of this shard's residual rows + bias, residual += projected.
MoE stage:
    residual -> post-attention RMSNorm (as above) -> router matvec (all experts, every shard) + bias
    -> SFPU top-4 network, BRISC merge, softmax
    -> per selected expert: gate and up BFP8 matvecs of this shard's hidden blocks + BF16 bias, SwiGLU
       -> hidden slices gathered (all four experts' full hidden vectors on every shard)
    -> per selected expert: down BFP8 matvec of this shard's residual rows + bias
    -> scale-weighted SFPU sum of the four, + residual -> x (FP32) -> DRAM.

Launch shapes: `single` (one core: --tiles 1, all heads) and `grouped` (--tiles 8: shard `me` of the
group, one KV head each). Stage cycles of shard 0 go to `prof` (tt-lab's --profile stages).
"""
from ttpy.dsl import kernel, Args, Flags, Scratch, Buffer, Words, u32, bits, from_bits, fma, rsqrt_approx
from lib import gptoss

DIM = 2880
INV_DIM = 1.0 / DIM
NORM_EPS = 1e-5
QW = 4096
WZ = 48  # x at 0 and the norm weights at WZ * 256 in one slot (one unpack base)
NREC = 768  # a shard's normalized slice: at most 6 x 64 BF16
AREC = 1024  # a shard's attended heads (8 x 64 BF16)
HREC = 4 * 23 * 32  # a shard's hidden slices of the four experts (at most 23 blocks each)
MAX_MEMBERS = 8
MESH_MEMBERS = 32  # four chips of eight cores
ATT_SCRATCH = 82176  # lib/gptoss.py ATTENTION_SCRATCH
STRIP = 48960  # a BFP8 strip (16 rows x 2880)
SWIGLU_EXPERT = 92160  # one expert's gate (or up) output, SwiGLU tile layout
HIDDEN = 5760  # one expert's hidden vector (BF16)
DOWN4 = 23040  # one expert's down output (BF16, SwiGLU tile layout)
W_BF16 = 0
W_BFP8 = 1
OUT_FP32_ACC = 1
OUT_BF16_ACC = 2
# profile stages (tt-lab TT_PROFILE_*)
P_EMBED = 0
P_NORM = 1
P_QKV = 2
P_ROPE = 3
P_KV = 4
P_ATTN = 5
P_PROJ = 6
P_ROUTER = 7
P_EXPERT = 8
P_SWIGLU = 9
P_RESID = 10
P_IO = 13  # ours: DRAM reads / writes of the launch-per-op model (tt-lab keeps these in L1)
P_BEGIN = 15
# the token's words after the RoPE tables in `cs` (tt-lab: dsl_token): its KV cache row, then the (first, count)
# attention windows of the sliding and the full layers
TOKEN_POSITION = 512
TOKEN_SLIDING = 516
TOKEN_FULL = 524
TOKEN_BYTES = 32


class GptOssLayerArgs(Args):
    flags: Flags("embed", "profile")
    shards: u32
    window: u32  # byte offset in `cs` of this layer's attention window: cache rows first..first+count
    r_first: u32  # this shard's residual slice (elements; a multiple of 64) = its down rows
    r_count: u32
    q_first: u32  # this shard's first query head
    q_heads: u32
    kv_heads: u32  # KV heads of this shard (8 at one core, else 1)
    emb_off: u32  # byte offset of the slice in the embedding row
    h_first: u32  # this shard's gate / up row blocks
    h_blocks: u32
    experts: u32  # 32 (20b) or 128 (120b)
    me: u32
    l1: Scratch
    sync: u32[256]  # one flag per round and member
    peers: Words
    emb: Buffer  # the token's embedding row (BF16)
    x: Buffer  # residual stream in (FP32 vector)
    norm_w: Buffer  # attention norm weights (FP32)
    wq: Buffer  # this shard's Q / K / V / O strips
    wk: Buffer
    wv: Buffer
    wo: Buffer
    bq: Buffer  # biases: Q / K / O FP32, V BF16
    bk: Buffer
    bv: Buffer
    bo: Buffer
    cs: Buffer  # RoPE cos / sin tables of this position (64 + 64 FP32), then the token's words (TOKEN_*)
    sinks: Buffer  # the layer's 64 attention sinks (BF16)
    kc: Buffer  # this shard's K / V cache
    vc: Buffer
    sc: Buffer  # this shard's attention score cache (windows over 256 tokens spill their scores here)
    res: Buffer  # residual after attention (FP32 vector; the moe stage's input when run alone)
    moe_norm_w: Buffer  # post-attention norm weights (FP32)
    wr: Buffer  # router weights (BF16 tiles; 120b: the chip's eight 16-expert parts, one per page)
    br: Buffer  # router bias (FP32)
    wg: Buffer  # this shard's gate / up / down strips, expert-major
    wu: Buffer
    wd: Buffer
    bg: Buffer  # gate / up / down biases (BF16, [expert][2880])
    bu: Buffer
    bd: Buffer
    out: Buffer  # residual stream out (FP32 vector)
    prof: Buffer  # profile words (shard 0)


@kernel(args=GptOssLayerArgs, shapes=("single", "grouped", "mesh"), variants={"stages": ("layer", "attn", "moe")},
        varying=("me", "r_first", "r_count", "q_first", "emb_off", "h_first", "h_blocks"))
def gpt_oss_layer(k):
    a = k.args
    f = a.flags
    e = k.tensix.init_gptoss()
    prof = k.l1.bytes(64)
    if f.profile:
        e.mark(prof, P_BEGIN)
    attn = k.stages != "moe"
    moe_stage = k.stages != "attn"
    xw = k.l1.bytes((WZ + 45) * 256)
    partial = k.l1.bytes(256)
    nrec = k.l1.bytes(NREC)
    stage = k.l1.bytes(3 * QW * 32 if attn else 3 * DIM * 32)  # the weight strip ring (shared by the stages)
    if k.mesh:
        # tt-lab across chips: every shard gathers the whole residual and normalizes it alone; Q / K / V are
        # gathered within each KV head's four shards and the attended heads across the mesh; the 120b router's
        # parts within each chip, the 20b router runs whole on every shard
        recv = k.l1.bytes(8 * 16)  # the gathers go into place: no records
        ret = k.l1.bytes(64)
        group = k.group(recv, ret, rounds=("x", "q", "k", "v", "attended", "x2", "router", "hidden"),
                        round_bytes=16, max_members=MESH_MEMBERS)
        assert a.r_first == 180 * a.me // a.shards * 16 and a.r_count == 180 * (a.me + 1) // a.shards * 16 - a.r_first
        assert a.h_first == 180 * a.me // a.shards and a.h_blocks == 180 * (a.me + 1) // a.shards - a.h_first
    elif k.grouped:
        recv = k.l1.bytes(6 * MAX_MEMBERS * 256)  # the norm rounds' 256-byte partial sums (gathers go into place)
        ret = k.l1.bytes(64)
        group = k.group(recv, ret, rounds=("norm", "nvec", "attended", "norm2", "nvec2", "hidden"),
                        round_bytes=MAX_MEMBERS * 256, max_members=MAX_MEMBERS)
        # the gathers' partitions are the host's slices (tt-lab's mapping)
        assert a.r_first == 45 * a.me // a.shards * 64 and a.r_count == 45 * (a.me + 1) // a.shards * 64 - a.r_first
        assert a.h_first == 180 * a.me // a.shards and a.h_blocks == 180 * (a.me + 1) // a.shards - a.h_first
    n = a.r_count
    xn = DIM if k.mesh else n  # the normalized elements: the whole vector across chips
    xoff = a.r_first * 4 if k.mesh else 0  # this shard's residual slice in xw

    if attn:
        nvec = k.l1.bytes(DIM * 2)
        qf = k.l1.bytes(64 * 256)
        qb = k.l1.bytes(64 * 128)
        kf = k.l1.bytes(8 * 256)
        kb = k.l1.bytes(8 * 128)
        vb = k.l1.bytes(8 * 128)
        cs = k.l1.bytes(512 + TOKEN_BYTES)
        sinks = k.l1.bytes(128)
        att = k.l1.bytes(ATT_SCRATCH)
        arec = k.l1.bytes(AREC)
        attended = k.l1.bytes(QW * 2)
        proj = k.l1.bytes(DIM * 4)
        kvw = a.kv_heads * 128  # BF16 K / V row bytes of this shard

        # ---- residual slice in, norm weights ----
        # x and the weights in one slot (one unpack base), as two byte ranges of it
        if k.mesh:
            if f.embed:
                lead = a.emb_off % 64  # a DRAM read keeps the source's 64-byte lane
                k.noc.read(a.emb.locate(0).offset(a.emb_off - lead), nvec, lead + n * 2)
                e.widen_bf16(nvec, lead, nrec, 0, n)
            else:
                k.noc.read(a.x.locate(0).offset(a.r_first * 4), nrec, n * 4)
            group.gather(nrec, xw, lambda m: 180 * m // a.shards * 64, round="x")
            k.noc.read(a.norm_w.locate(0), xw.at(WZ * 256, DIM * 4, 45 * 256))
        elif f.embed:
            k.noc.read(a.norm_w.locate(0).offset(a.r_first * 4), xw.at(WZ * 256, n * 4, 45 * 256))
            if k.grouped:
                # nvec is the "nvec" round's destination: peers may write it any time (staging in nrec)
                k.noc.read(a.emb.locate(0).offset(a.emb_off), nrec, n * 2)
                e.widen_bf16(nrec, 0, xw, 0, n)
            else:
                k.noc.read(a.emb.locate(0).offset(a.emb_off), nvec, n * 2)
                e.widen_bf16(nvec, 0, xw, 0, n)
        else:
            k.noc.read(a.x.locate(0).offset(a.r_first * 4), xw.at(0, n * 4, WZ * 256))
            k.noc.read(a.norm_w.locate(0).offset(a.r_first * 4), xw.at(WZ * 256, n * 4, 45 * 256))
        if f.profile:
            e.mark(prof, P_EMBED)

        # ---- RMSNorm ----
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

        # ---- Q / K / V, RoPE, KV cache ----
        qblocks = a.q_heads * 4
        k.noc.read(a.cs.locate(0), cs, 512 + TOKEN_BYTES)
        e.matvec(W_BF16, OUT_FP32_ACC, a.wq.locate(0), a.bq.locate(0).offset(a.q_first * 256), DIM, qblocks, nvec, 0, stage, qf, 0, 0)
        if f.profile:
            e.mark(prof, P_QKV)
        position = e.word(cs, TOKEN_POSITION)
        first = e.word(cs, a.window)
        count = e.word(cs, a.window + 4)
        if k.mesh:
            # the four shards of a KV head (on one chip) gather only among themselves: this shard's two heads,
            # then the group's eight into place
            assert a.q_heads == 2 and a.q_first == a.me * 2
            kvg = a.me // 4 * 4
            e.rope(qf, cs, arec, 0, a.q_heads)
            group.gather(arec, qb, lambda m: (m - kvg) * 256, round="q", among=(kvg, 4))
            # this shard's K / V block (a quarter of its KV head), the group's blocks into place, the head roped
            e.matvec(W_BF16, OUT_FP32_ACC, a.wk.locate(0), a.bk.locate(0).offset(a.me * 64), DIM, 1, nvec, 0, stage, nrec, 0, 0)
            group.gather(nrec, kf, lambda m: (m - kvg) * 64, round="k", among=(kvg, 4))
            vo = a.me % 2 * 32  # the bias read lands in the DRAM source's 64-byte lane
            e.matvec(W_BF16, OUT_BF16_ACC, a.wv.locate(0), a.bv.locate(0).offset(a.me * 32), DIM, 1, nvec, 0, stage, proj, vo, 0)
            e.copy(proj, vo, nrec, 0, 32)
            group.gather(nrec, vb, lambda m: (m - kvg) * 32, round="v", among=(kvg, 4))
            if f.profile:
                e.mark(prof, P_QKV)
            e.rope(kf, cs, kb, 0, 1)
            if f.profile:
                e.mark(prof, P_ROPE)
            k.noc.write(kb.at(0, 128), a.kc.locate(0).offset(position * 128))
            k.noc.write(vb.at(0, 128), a.vc.locate(0).offset(position * 128))
        else:
            e.rope(qf, cs, qb, 0, a.q_heads)
            if f.profile:
                e.mark(prof, P_ROPE)
            kvblocks = a.kv_heads * 4
            kv_first = a.q_first // 8
            e.matvec(W_BF16, OUT_FP32_ACC, a.wk.locate(0), a.bk.locate(0).offset(kv_first * 256), DIM, kvblocks, nvec, 0, stage, kf, 0, 0)
            if f.profile:
                e.mark(prof, P_QKV)
            e.matvec(W_BF16, OUT_BF16_ACC, a.wv.locate(0), a.bv.locate(0).offset(kv_first * 128), DIM, kvblocks, nvec, 0, stage, vb, 0, 0)
            if f.profile:
                e.mark(prof, P_QKV)
            e.rope(kf, cs, kb, 0, a.kv_heads)
            if f.profile:
                e.mark(prof, P_ROPE)
            k.noc.write(kb, a.kc.locate(0).offset(position * kvw), kvw)
            k.noc.write(vb, a.vc.locate(0).offset(position * kvw), kvw)
        k.noc.read(a.sinks.locate(0), sinks, 128)
        if f.profile:
            e.mark(prof, P_KV)

        # ---- attention over the cache window ----
        if k.mesh:
            group_first = a.q_first // 8 * 8
            e.attention(a.kc.locate(0), a.vc.locate(0), a.sc.locate(0), first, count, 1, group_first, a.q_first - group_first, 2, qb, 0, sinks, att, arec, 0)
            group.gather(arec, attended, lambda m: m * 256, round="attended")
        elif k.grouped:
            e.attention(a.kc.locate(0), a.vc.locate(0), a.sc.locate(0), first, count, a.kv_heads, a.q_first, 0, 8, qb, 0, sinks, att, arec, 0)
            group.gather(arec, attended, lambda m: m * AREC, round="attended")
        else:
            e.attention(a.kc.locate(0), a.vc.locate(0), a.sc.locate(0), first, count, a.kv_heads, 0, 0, 8, qb, 0, sinks, att, attended, 0)
        if f.profile:
            e.mark(prof, P_ATTN)

        # ---- output projection, residual ----
        e.matvec(W_BF16, OUT_FP32_ACC, a.wo.locate(0), a.bo.locate(0).offset(a.r_first * 4), QW, n // 16, attended, 0, stage, proj, 0, 0)
        if f.profile:
            e.mark(prof, P_PROJ)
        e.add_f32(xw, xoff, proj, 0, n)
        if f.profile:
            e.mark(prof, P_RESID)
        k.noc.write(xw.at(xoff, n * 4, WZ * 256), a.res.locate(0).offset(a.r_first * 4))
        if f.profile:
            e.mark(prof, P_IO)

    if moe_stage:
        nvec2 = k.l1.bytes(DIM * 2)  # the "nvec2" round's destination (unused before it)
        rlog = k.l1.bytes(512)
        tmp = k.l1.bytes(512)
        sel = k.l1.bytes(64)
        gu = k.l1.bytes(2 * SWIGLU_EXPERT)
        hid = k.l1.bytes(4 * HIDDEN)
        hrec = k.l1.bytes(HREC)
        down4 = k.l1.bytes(4 * DOWN4)
        moe = k.l1.bytes(DIM * 4)
        if k.mesh:
            xm = k.l1.bytes((WZ + 45) * 256)  # the "x2" round's destination (unused before it)
            rpart = k.l1.bytes(64)  # this shard's 16-expert router part (120b)
        else:
            xm = xw
        rb = n // 16  # down row blocks
        r0 = a.r_first // 16

        # ---- post-attention RMSNorm of the residual (in L1 after the attention stage) ----
        if k.mesh:
            if attn:
                e.copy(xw, xoff, nrec, 0, n * 4)
            else:
                k.noc.read(a.res.locate(0).offset(a.r_first * 4), nrec, n * 4)
            group.gather(nrec, xm, lambda m: 180 * m // a.shards * 64, round="x2")
            k.noc.read(a.moe_norm_w.locate(0), xm.at(WZ * 256, DIM * 4, 45 * 256))
        else:
            if not attn:
                k.noc.read(a.res.locate(0).offset(a.r_first * 4), xm.at(0, n * 4, WZ * 256))
            k.noc.read(a.moe_norm_w.locate(0).offset(a.r_first * 4), xm.at(WZ * 256, n * 4, 45 * 256))
        psum2 = e.sum_sq(xm, 0, xn, partial)
        s2 = 0.0
        if k.grouped and not k.mesh:
            mb2, base2 = group.exchange(partial, round="norm2")
            for m in range(a.shards):
                s2 += from_bits(e.word(mb2, base2 + m * 256))
        else:
            s2 += from_bits(psum2)
        scale2 = bits(rsqrt_approx(fma(s2, INV_DIM, NORM_EPS)))
        if k.grouped and not k.mesh:
            e.scale_to_bf16(xm, WZ, scale2, nrec, 0, n)
            group.gather(nrec, nvec2, lambda m: (45 * m // a.shards) * 128, round="nvec2")
        else:
            e.scale_to_bf16(xm, WZ, scale2, nvec2, 0, xn)
        if f.profile:
            e.mark(prof, P_NORM)

        # ---- router, top 4 ----
        if a.experts == 128:
            if k.mesh:
                # the part of this shard's place on its chip, then the chip's eight parts into place
                p = a.me % MAX_MEMBERS
                e.matvec(W_BF16, OUT_FP32_ACC, a.wr.locate(p), a.br.locate(0).offset(p * 64), DIM, 1, nvec2, 0, stage, rpart, 0, 0)
                group.gather(rpart, rlog, lambda m: (m - (a.me - p)) * 64, round="router", among=(a.me - p, MAX_MEMBERS))
            else:
                for p in range(8):
                    e.matvec(W_BF16, OUT_FP32_ACC, a.wr.locate(p), a.br.locate(0).offset(p * 64), DIM, 1, nvec2, 0, stage, rlog, p * 64, 0)
        else:
            e.matvec(W_BF16, OUT_FP32_ACC, a.wr.locate(0), a.br.locate(0), DIM, 2, nvec2, 0, stage, rlog, 0, 0)
        e.router_top4(rlog, tmp, sel, a.experts)
        if f.profile:
            e.mark(prof, P_ROUTER)

        # ---- gate / up / SwiGLU of this shard's hidden blocks, four experts ----
        hf = a.h_first
        hb = a.h_blocks
        for x4 in range(4):
            ex = e.word(sel, x4 * 4)
            e.matvec(W_BFP8, OUT_BF16_ACC, a.wg.locate(0).offset(ex * hb * STRIP), a.bg.locate(0).offset(ex * DIM * 2 + hf * 32), DIM, hb, nvec2, 0, stage, gu, 0, hf)
            e.matvec(W_BFP8, OUT_BF16_ACC, a.wu.locate(0).offset(ex * hb * STRIP), a.bu.locate(0).offset(ex * DIM * 2 + hf * 32), DIM, hb, nvec2, 0, stage, gu,
                     SWIGLU_EXPERT, hf)
            if f.profile:
                e.mark(prof, P_EXPERT)
            if k.grouped:
                e.swiglu(gu, hrec, x4 * hb * 32, hf, hb, hf)  # this shard's slices, compact (the gather's source)
            else:
                e.swiglu(gu, hid, x4 * HIDDEN, hf, hb, 0)
            if f.profile:
                e.mark(prof, P_SWIGLU)
        if k.grouped:
            # every shard's hidden slices of the four experts straight into place (22 or 23 blocks each)
            group.gather(hrec, hid, lambda m: 180 * m // a.shards * 32, round="hidden", repeat=(4, HIDDEN))

        # ---- down projections of this shard's residual rows, weighted sum, residual ----
        for x4 in range(4):
            ex = e.word(sel, x4 * 4)
            e.matvec(W_BFP8, OUT_BF16_ACC, a.wd.locate(0).offset(ex * rb * STRIP), a.bd.locate(0).offset(ex * DIM * 2 + r0 * 32), DIM, rb, hid, x4 * HIDDEN, stage, down4,
                     x4 * DOWN4, r0)
        if f.profile:
            e.mark(prof, P_EXPERT)
        e.moe_reduce(down4, sel, 16, moe, 0, r0, rb)
        if f.profile:
            e.mark(prof, P_RESID)
        e.add_f32(moe, a.r_first * 4, xm, xoff, n)
        if f.profile:
            e.mark(prof, P_RESID)
        k.noc.write(moe.at(a.r_first * 4, n * 4), a.out.locate(0).offset(a.r_first * 4))  # the slice, in place
        if f.profile:
            e.mark(prof, P_IO)
    if f.profile:
        k.noc.write(prof, a.prof.locate(0), 64)

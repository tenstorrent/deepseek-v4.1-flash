#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-FileCopyrightText: 2023 DeepSeek
# SPDX-License-Identifier: Apache-2.0 AND MIT
# Some functions follow inference/model.py and inference/engram.py of the DeepSeek-V4.1-Flash-1214 checkpoint,
# which are under the MIT License (see NOTICE).
"""CPU torch reference for DeepSeek-V4.1-Flash, built on the release's own inference/ code.

The checkpoint's inference/model.py, engram.py, convert.py and generate.py are imported as they
are; only the CUDA (tilelang) kernels are replaced, by the CPU functions below that follow
inference/kernel.py. Weights are read one tensor at a time from the safetensors (mmap) and kept in
a byte-bounded cache, so a run never holds the 510 GB model. Engram table rows are read by offset.

Dequantization is exact (FP8 E4M3 x UE8M0 per 32x32, FP4 E2M1 x E8M0 per 32 along K, as
convert.py); a weight variant can then fake-quantize classes to the device's BFP8 or BFP4
(pack and unpack exactly as tt-lab requant.cpp, see bfp_qdq).

Deviations from the release (all numerically neutral up to fp32 summation order unless noted):
- fp8_gemm / fp4_gemm: weights are dequantized once to BF16 (exact) and the activation is
  quantized and dequantized with act_quant's FP8 1x32 UE8M0 rule (exact in BF16), then a BF16 GEMM
  with fp32 accumulation. The release multiplies the same exact values per 32-wide K block.
  `check` compares the two paths.
- MoE builds an expert module only when the router picks it (LazyExperts); Engram reads only the
  table rows the hashes name (EngramRows wraps the release ParallelEngramEmbedding).
- NgramHashState takes the token map from TOKEN_MAP (built with the release's
  build_compressed_token_map, sha256 checked) instead of a transformers tokenizer.
- The tilelang FP4 cast is taken as round-to-nearest-even with saturation (cvt.rn.satfinite).

Usage (a development tool: Python with the packages of tools/dsv41_requirements.txt; keep runs light
on a shared host: nice -n 19, timeout):
    dsv41_ref.py selftest
    dsv41_ref.py check --ckpt DIR --layers 3 --tokens 8 --decode 2      # release path vs this reference
    dsv41_ref.py patch-check --ckpt DIR --layer 2 --bfp8 fp8 --bfp4 experts
    dsv41_ref.py image --ckpt DIR --ask ASK --decode 24 [--spans CASE.safetensors,...] [--forced IDS]

Images (the image command): the release's Transformer.forward with its masks (image_mask to the routers,
its inverse to the Engram hashes and adds) and its merge_image_embeddings, generate.generate with its
token types. Deviations there:
- The tower does not run here. A span's rows are given: the rows a served request carried, and with
  --spans the release's own vision.py's and Aligner's, dumped by tools/dsv41_tower_ref.py, a second
  stream on the same tokens. SpanRows
  stands in for the Transformer in merge_image_embeddings: encode_image gives the given IMAGE rows back
  and the three delimiters are read from the span.
- image_processor.py is not imported (it needs Pillow): its token types and image_token_types are
  written here (IMAGE_TYPES, span_types) and held to the dump's own types with --spans.
- The prompt is not rendered or encoded here: its ids are a front's, an image word (bit 31) where the
  release's ids hold image_token_id.
- --forced gives generate's loop another run's tokens in place of the argmax, for those steps.
"""
import argparse
import contextlib
import hashlib
import json
import math
import os
import re
import struct
import sys
import threading
import time
import types
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

TOKEN_MAP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tables", "dsv41_token_map.u32")
TOKEN_MAP_SHA256 = "c60a86322ec17b4142bfef3c57a8d81fb428550cdf487f88a4320cb59fe46481"
E8M0 = torch.float8_e8m0fnu
E4M3 = torch.float8_e4m3fn
FP4X2 = torch.float4_e2m1fn_x2
FP4_GRID = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])


def _libc():
    try:
        import ctypes

        return ctypes.CDLL("libc.so.6")
    except OSError:
        return None  # not glibc (macOS): nothing to tune


def tame_malloc(arenas=4, mmap_threshold=1 << 20):
    """glibc keeps the cache's evicted tensors' memory: an expert in BF16 is 23.6 MB, under the
    32 MB that the dynamic mmap threshold climbs to, so after the first large free they come from
    the per-thread arenas of the prefetch workers and leave holes the heap can't give back
    (cache 150 GB: anonymous RSS grew ~4 GB/min past the full cache; at cache 300 GB the
    run reached 748 GB and was OOM-killed). A fixed threshold (which also stops it moving) puts
    every tensor over 1 MB in its own mapping, returned on free, and few arenas bound the rest."""
    libc = _libc()
    if libc is not None:
        libc.mallopt(-8, arenas)  # M_ARENA_MAX
        libc.mallopt(-3, mmap_threshold)  # M_MMAP_THRESHOLD


def malloc_trim():
    libc = _libc()
    if libc is not None:
        libc.malloc_trim(0)


def rss_gb():
    """(anonymous, file-backed) resident GiB of this process, or None off Linux."""
    try:
        f = dict(line.split(":", 1) for line in open("/proc/self/status"))
        return tuple(round(int(f[k].split()[0]) / 2**20, 1) for k in ("RssAnon", "RssFile"))
    except (OSError, KeyError):
        return None


tame_malloc()

# ---------------------------------------------------------------------------------------------
# CPU replacements for inference/kernel.py


def pow2_ceil(v):
    """kernel.py fast_round_scale: 2^ceil(log2(v)) from the fp32 bits of v (v > 0, normal)."""
    bits = v.float().contiguous().view(torch.int32)
    e = ((bits >> 23) & 0xFF) - 127 + ((bits & 0x7FFFFF) != 0).int()
    return ((e + 127) << 23).view(torch.float32)


def fp4_round(v):
    """Round fp32 values in [-6, 6] to the E2M1 grid, nearest, ties to the even code."""
    a = v.abs()
    step = torch.where(a < 2, 0.5, torch.where(a < 4, 1.0, 2.0))
    return torch.copysign(torch.round(a / step) * step, v)


def act_quant(x, block_size=128, scale_fmt=None, scale_dtype=torch.float32, inplace=False):
    """kernel.py act_quant: FP8 E4M3 per block_size along the last dim, amax floor 1e-4."""
    xf = x.float().unflatten(-1, (-1, block_size))
    amax = xf.abs().amax(-1, keepdim=True).clamp_min(1e-4)
    s = pow2_ceil(amax * (1 / 448.0)) if scale_fmt is not None else amax * (1 / 448.0)
    y = (xf / s).clamp(-448.0, 448.0).to(E4M3)
    if inplace:
        x.copy_((y.float() * s).flatten(-2))
        return x
    return y.flatten(-2), s.squeeze(-1).to(scale_dtype)


def act_qdq(x, block_size=32):
    """The activation a release fp8/fp4 GEMM sees, dequantized (fp32, exact values)."""
    y, s = act_quant(x, block_size, "ue8m0", E8M0)
    return (y.float().unflatten(-1, (-1, block_size)) * s.float().unsqueeze(-1)).flatten(-2)


def fp4_act_quant(x, block_size=32, inplace=False, scale_dtype=E8M0):
    """kernel.py fp4_quant_kernel, in place: E2M1 with an E8M0 (power of 2) or E4M3 scale."""
    assert inplace, "only the in-place quant-dequant is used by model.py"
    xf = x.float().unflatten(-1, (-1, block_size))
    amax = xf.abs().amax(-1, keepdim=True)
    if scale_dtype == E4M3:
        s = (amax.clamp_min(6 * 2.0**-9) / 6.0).to(E4M3).float()
    else:
        s = pow2_ceil(amax.clamp_min(6 * 2.0**-126) * (1 / 6.0))
    x.copy_((fp4_round((xf / s).clamp(-6.0, 6.0)) * s).flatten(-2))
    return x


def unpack_fp4(b):
    """[N, K/2] packed E2M1 (int8 or float4_e2m1fn_x2), low nibble first as convert.py -> fp32 [N, K]."""
    u = b.view(torch.uint8)
    idx = torch.stack([u & 0x0F, u >> 4], dim=-1).flatten(-2).long()
    return FP4_GRID[idx]


def _block_gemm(a, a_s, bf, b_s_rows, bs):
    """sum over K blocks of (A_k . B_k) * sa_k * sb_k, as the fp8/fp4 kernels accumulate."""
    K = a.size(-1)
    M = a.numel() // K
    A = a.reshape(M, K // bs, bs).float()
    B = bf.view(bf.size(0), K // bs, bs)
    part = torch.einsum("mkc,nkc->mnk", A, B)
    c = (part * a_s.reshape(M, K // bs).float()[:, None, :] * b_s_rows[None]).sum(-1)
    return c.to(torch.get_default_dtype()).view(*a.shape[:-1], -1)


def fp8_gemm(a, a_s, b, b_s, scale_dtype=torch.float32, block_size=128):
    sb = b_s.float().repeat_interleave(block_size, 0)[: b.size(0)]
    return _block_gemm(a, a_s, b.float(), sb, block_size)


def fp4_gemm(a, a_s, b, b_s, scale_dtype=torch.float32, act_block_size=128):
    assert act_block_size == 32
    return _block_gemm(a, a_s, unpack_fp4(b), b_s.float(), 32)


def sparse_attn_blocks(q, kv, attn_sink, topk_idxs, softmax_scale):
    """kernel.py sparse_attn_kernel: gathered keys in blocks of 64, online softmax with a -1e30
    floor, P rounded to BF16 before P.V, the sink added to the denominator only."""
    b, m, h, d = q.shape
    topk = topk_idxs.size(-1)
    out = torch.empty_like(q)
    sink = attn_sink.float()
    qc = max(1, (1 << 22) // max(1, h * 64))
    for bi in range(b):
        kvb = kv[bi]
        for m0 in range(0, m, qc):
            qq = q[bi, m0 : m0 + qc].float()
            idx = topk_idxs[bi, m0 : m0 + qc].long()
            n = qq.size(0)
            acc = torch.zeros(n, h, d, dtype=torch.float32)
            ssum = torch.zeros(n, h, dtype=torch.float32)
            smax = torch.full((n, h), -1e30, dtype=torch.float32)
            for t0 in range(0, topk, 64):
                ii = idx[:, t0 : t0 + 64]
                valid = ii >= 0
                kb = kvb[ii.clamp_min(0)].float() * valid.unsqueeze(-1)
                s = torch.einsum("nhd,ntd->nht", qq, kb)
                s = s.masked_fill(~valid.unsqueeze(1), -math.inf) * softmax_scale
                new = torch.maximum(smax, s.amax(-1))
                alpha = torch.exp(smax - new)
                p = torch.exp(s - new.unsqueeze(-1))
                ssum = ssum * alpha + p.sum(-1)
                acc = acc * alpha.unsqueeze(-1) + torch.einsum("nht,ntd->nhd", p.bfloat16().float(), kb)
                smax = new
            ssum = ssum + torch.exp(sink - smax)
            out[bi, m0 : m0 + qc] = (acc / ssum.unsqueeze(-1)).to(q.dtype)
    return out


INDEX_SCORE_BYTES = 4 << 30


def index_inputs(self, x, qr, latent, start_pos):
    """model.py Indexer.forward up to its scores, for rows from any start: the index keys of the groups the rows
    complete appended (`latent`), then the rows' q, the keys their last row sees and the heads' weights."""
    model = sys.modules[type(self).__module__]
    assert model.world_size == 1 and self.freqs_cis is not None
    shared = model.shared_attn
    bsz, seqlen, _ = x.size()
    ratio, rd, end_pos = self.compress_ratio, self.rope_head_dim, start_pos + seqlen
    first, end = start_pos // ratio, end_pos // ratio
    if self.owns_k and latent is not None:
        k = self.k_norm(self.wk(latent))
        model.apply_rotary_emb(k[..., -rd:], self.freqs_cis[first * ratio : end * ratio : ratio])
        model.fp4_act_quant(k, model.fp4_block_size, True)
        self.k_cache[:bsz, first : first + k.size(1)] = k
    if self.owns_k:
        shared.index_k = self.k_cache

    q = self.wq_b(qr).unflatten(-1, (self.n_local_heads, self.index_head_dim))
    model.apply_rotary_emb(q[..., -rd:], self.freqs_cis[start_pos:end_pos])
    model.fp4_act_quant(q, model.fp4_block_size, True)
    weights = self.weights_proj(x) * (self.softmax_scale * self.n_heads**-0.5)
    return q, shared.index_k[:bsz, :end], weights


def index_score_chunks(self, q, index_k, weights):
    """(r0, r1, rows r0 to r1's scores of every key), a chunk of rows at a time. The release's one einsum holds
    [rows, heads, keys] as BF16 twice (the scores and their weighted copy): 2 * 2 * 32 * N * N / ratio bytes at a
    prefill, 123 GiB at 32K tokens and ratio 1, 1.07 TiB at 95K. Here a chunk's scores take INDEX_SCORE_BYTES,
    twice."""
    rows = max(1, INDEX_SCORE_BYTES // (q.element_size() * self.n_local_heads * index_k.size(1)))
    for r0 in range(0, q.size(1), rows):
        r1 = min(q.size(1), r0 + rows)
        score = torch.einsum("bshd,btd->bsht", q[:, r0:r1], index_k)
        yield r0, r1, (score.relu_() * weights[:, r0:r1].unsqueeze(-1)).sum(dim=2)


def indexer_rows(self, x, qr, latent, start_pos, offset):
    """model.py Indexer.forward at a prefill (start_pos 0), its scores a chunk of rows at a time
    (index_score_chunks); the candidates' mask stays whole (a byte a row and key). A row's arithmetic is the
    release's."""
    model = sys.modules[type(self).__module__]
    assert start_pos == 0
    shared = model.shared_attn
    bsz, seqlen, _ = x.size()
    ratio = self.compress_ratio
    q, index_k, weights = index_inputs(self, x, qr, latent, start_pos)
    keys = index_k.size(1)
    topk = min(self.index_topk, keys)
    idxs = torch.empty(bsz, seqlen, topk, dtype=torch.int32)
    if self.is_candidate_source:
        shared.candidates = torch.empty(bsz, seqlen, keys, dtype=torch.bool)
    for r0, r1, score in index_score_chunks(self, q, index_k, weights):
        lens = (torch.arange(r0 + 1, r1 + 1) // ratio).unsqueeze(-1)
        score.masked_fill_(torch.arange(keys) >= lens, -torch.inf)
        if self.is_candidate_source:
            shared.candidates[:, r0:r1] = model.select_candidate_blocks(
                score, lens, self.candidate_topk_blocks, self.candidate_block_size
            )
        elif self.uses_candidates:
            score = score.masked_fill(~shared.candidates[:, r0:r1], -torch.inf)
        top = score.topk(topk, dim=-1, sorted=False).indices.sort(dim=-1).values
        idxs[:, r0:r1] = torch.where(top < lens, top + offset, -1)
    return idxs


# ---------------------------------------------------------------------------------------------
# A chunk of rows past a start. The release's attention takes one row a call once start_pos > 0 (a decode step);
# these take many, each row seeing what its own call would: the same arithmetic up to FP32 summation order by the
# batch's shape. tools/dsv41_state.py's continuation runs them and checks them against the calls.


def window_held(start_pos, window):
    """The ring's rows a chunk from start_pos sees: the window's positions before it but the oldest, which only the
    row before the chunk saw."""
    return min(start_pos, window - 1)


def window_rows(self, x, freqs_cis, start_pos):
    """model.py Attention._window_kv for a chunk past a start: the ring's rows in position order and then the
    chunk's, each row attending the window that ends at itself, oldest first as a decode call lists its ring; the
    chunk's last rows written to the ring."""
    model = sys.modules[type(self).__module__]
    assert start_pos > 0
    bsz, seqlen, _ = x.size()
    win, end_pos = self.window_size, start_pos + seqlen
    kv = self.kv_norm(self.wkv(x))
    model.apply_rotary_emb(kv[..., -self.rope_head_dim :], freqs_cis)
    model.act_quant(kv, model.fp8_block_size, model.scale_fmt, model.scale_dtype, True)
    held = window_held(start_pos, win)
    before = torch.arange(start_pos - held, start_pos)
    source = torch.cat([self.window_kv_cache[:bsz, before % win], kv], dim=1)
    kept = torch.arange(max(start_pos, end_pos - win), end_pos)
    self.window_kv_cache[:bsz, kept % win] = kv[:, kept - start_pos]
    idxs = held + torch.arange(seqlen).unsqueeze(1) - win + 1 + torch.arange(win)
    idxs = torch.where(idxs < 0, -1, idxs)  # before the sequence started
    return source, idxs.int().unsqueeze(0).expand(bsz, -1, -1).contiguous()


def compressor_rows(self, x, start_pos):
    """model.py Compressor.forward for a chunk past a start: a group is pooled when its last member is in the
    chunk, with the members the state held before the chunk, and the members past the last whole group are left in
    the state. A member that waits a call for its group passes through self.waits, the caller's: how the state
    holds a row between two calls (the release: as computed)."""
    assert start_pos > 0
    bsz, seqlen, _ = x.size()
    ratio, dtype = self.compress_ratio, x.dtype
    if ratio == 1:
        return self.norm(self.wkv(x))

    x = x.float()
    kv, score = self.wkv(x), self.wgate(x)
    waiting = torch.arange(start_pos, start_pos + seqlen) % ratio != ratio - 1
    kv[:, waiting], score[:, waiting] = self.waits(kv[:, waiting]), self.waits(score[:, waiting])
    before = start_pos % ratio
    kv = torch.cat([self.kv_state[:bsz, :before], kv], dim=1)
    score = torch.cat([self.score_state[:bsz, :before], score], dim=1)
    remainder = kv.size(1) % ratio
    cutoff = kv.size(1) - remainder
    if remainder:
        kv, self.kv_state[:bsz, :remainder] = kv.split([cutoff, remainder], dim=1)
        score, self.score_state[:bsz, :remainder] = score.split([cutoff, remainder], dim=1)
    if cutoff == 0:
        return None
    kv = kv.unflatten(1, (-1, ratio))
    score = score.unflatten(1, (-1, ratio))
    return self.norm((kv * score.softmax(dim=2)).sum(dim=2).to(dtype))


def compress_rows(self, x, qr, start_pos, offset):
    """model.py Attention._compress_kv for a chunk past a start: the groups the chunk completes appended to the
    cache, each under its first token's RoPE; a row's reach is its selections' (indexer_chunk)."""
    model = sys.modules[type(self).__module__]
    assert start_pos > 0
    shared = model.shared_attn
    bsz, seqlen, _ = x.size()
    ratio = self.compress_ratio
    first, end = start_pos // ratio, (start_pos + seqlen) // ratio
    latent = None
    if self.is_kv_source:
        latent = self.compressor(x, start_pos)
        shared.compress_kv = self.compress_kv_cache
    idxs = self._compress_topk_idxs(x, qr, latent, start_pos, offset, end)
    if latent is not None:
        model.apply_rotary_emb(latent[..., -self.rope_head_dim :], self.freqs_cis[first * ratio : end * ratio : ratio])
        model.fp4_act_quant(latent, 16, True, scale_dtype=E4M3)
        self.compress_kv_cache[:bsz, first:end] = latent
    return shared.compress_kv[:bsz, :end], idxs


def indexer_chunk(self, x, qr, latent, start_pos, offset):
    """model.py Indexer.forward for a chunk past a start: a row's candidate blocks and its top taken over the keys
    it sees alone, as its decode call takes them (torch.topk drops one of two equal scores by the tensor's length,
    so a top over the chunk's keys would break a row's ties another way); -1 past a row's top."""
    model = sys.modules[type(self).__module__]
    assert start_pos > 0
    shared = model.shared_attn
    bsz, seqlen, _ = x.size()
    ratio = self.compress_ratio
    q, index_k, weights = index_inputs(self, x, qr, latent, start_pos)
    keys = index_k.size(1)
    idxs = torch.full((bsz, seqlen, min(self.index_topk, keys)), -1, dtype=torch.int32)
    if self.is_candidate_source:
        shared.candidates = torch.zeros(bsz, seqlen, keys, dtype=torch.bool)
    for r0, r1, scores in index_score_chunks(self, q, index_k, weights):
        for r in range(r0, r1):
            seen = (start_pos + r + 1) // ratio
            score = scores[:, r - r0 : r - r0 + 1, :seen]
            if self.is_candidate_source:
                shared.candidates[:, r : r + 1, :seen] = model.select_candidate_blocks(
                    score, seen, self.candidate_topk_blocks, self.candidate_block_size
                )
            elif self.uses_candidates:
                score = score.masked_fill(~shared.candidates[:, r : r + 1, :seen], -torch.inf)
            topk = min(self.index_topk, seen)
            top = score.topk(topk, dim=-1, sorted=False).indices.sort(dim=-1).values
            idxs[:, r, :topk] = top[:, 0] + offset
    return idxs


@contextlib.contextmanager
def chunk_ports(model):
    """The release's attention taking a chunk of rows past a start, while the block runs."""
    with patched(model.Attention, _window_kv=window_rows, _compress_kv=compress_rows):
        with patched(model.Compressor, forward=compressor_rows), patched(model.Indexer, forward=indexer_chunk):
            yield


def sparse_attn(q, kv, attn_sink, topk_idxs, softmax_scale):
    """sparse_attn_blocks reorganized for the CPU: one fp32 GEMM for every query-key score, the
    selected scores gathered in topk order, the kernel's per-64-block running max (-1e30 floor),
    P rounded to BF16 against that block's running max, rescaled to the final max, then one GEMM
    for P.V. Same arithmetic as the kernel up to fp32 summation order (selftest)."""
    b, m, h, d = q.shape
    n, topk = kv.size(1), topk_idxs.size(-1)
    nblk = (topk + 63) // 64
    out = torch.empty_like(q)
    sink = attn_sink.float()
    qc = max(1, (1 << 25) // max(1, h * n))
    for bi in range(b):
        kvf = kv[bi].float()
        for m0 in range(0, m, qc):
            qq = q[bi, m0 : m0 + qc].float()
            c = qq.size(0)
            ii = topk_idxs[bi, m0 : m0 + qc].long()
            valid = ii >= 0
            ii = ii.clamp_min(0)
            scores = (qq.reshape(c * h, d) @ kvf.T).view(c, h, n)
            sel = scores.gather(-1, ii.unsqueeze(1).expand(c, h, topk))
            sel = sel.masked_fill(~valid.unsqueeze(1), -math.inf) * softmax_scale
            sel = F.pad(sel, (0, nblk * 64 - topk), value=-math.inf).view(c, h, nblk, 64)
            run = torch.cummax(sel.amax(-1).clamp_min(-1e30), dim=-1).values
            p = torch.exp(sel - run.unsqueeze(-1))
            final = run[..., -1]
            corr = torch.exp(run - final.unsqueeze(-1))
            den = (p.sum(-1) * corr).sum(-1) + torch.exp(sink - final)
            w = (p.bfloat16().float() * corr.unsqueeze(-1)).view(c, h, nblk * 64)[..., :topk]
            dense = torch.zeros(c, h, n, dtype=torch.float32).scatter_add_(-1, ii.unsqueeze(1).expand(c, h, topk), w)
            o = (dense.view(c * h, n) @ kvf).view(c, h, d)
            out[bi, m0 : m0 + qc] = (o / den.unsqueeze(-1)).to(q.dtype)
    return out


def hc_split_sinkhorn(mixes, hc_scale, hc_base, hc_mult=4, sinkhorn_iters=20, eps=1e-6):
    """kernel.py hc_split_sinkhorn_kernel."""
    hc = hc_mult
    m = mixes.float()
    pre = torch.sigmoid(m[..., :hc] * hc_scale[0] + hc_base[:hc]) + eps
    post = 2 * torch.sigmoid(m[..., hc : 2 * hc] * hc_scale[1] + hc_base[hc : 2 * hc])
    comb = (m[..., 2 * hc :] * hc_scale[2] + hc_base[2 * hc :]).unflatten(-1, (hc, hc))
    comb = comb.softmax(-1) + eps
    comb = comb / (comb.sum(-2, keepdim=True) + eps)
    for _ in range(sinkhorn_iters - 1):
        comb = comb / (comb.sum(-1, keepdim=True) + eps)
        comb = comb / (comb.sum(-2, keepdim=True) + eps)
    return pre, post, comb


# ---------------------------------------------------------------------------------------------
# Device block floating point (src/weights/requant.cpp:
# pack_bfp_value, bfp_section_error, choose_bfp_exponent, pack_bfp8/4_section)


def _pow2_f32(e):
    """2^e as fp32 for integer tensor e >= -149, built from bits (denormals included)."""
    normal = ((e.clamp_min(-126) + 127) << 23).view(torch.float32)
    denorm = (torch.ones_like(e) << (e + 149).clamp(0, 22)).view(torch.float32)
    return torch.where(e >= -126, normal, denorm)


def _bfp_unpack(x, exp, mbits, significant=None):
    scale = _pow2_f32(exp.int() - 127 - (mbits - 1)).unsqueeze(-1)
    largest = float((1 << mbits) - 1)
    units = x.abs() / scale
    mag = torch.floor(units + 0.5).clamp_max(largest)
    if significant:  # requant.cpp round_magnitude: one rounding, to `significant` bits where the integer is wider
        step = torch.ldexp(torch.ones_like(mag), (torch.frexp(mag).exponent - significant).clamp_min(0))
        kept = torch.floor(units / step + 0.5) * step
        mag = torch.where(kept > largest, torch.floor(largest / step) * step, kept)
    return torch.copysign(mag * scale, x) * (mag != 0)


def lofi(x):
    """A BFP8 value as one LoFi multiplier phase reads it as SrcA: its top 5 significant bits, the
    rest dropped (requant.cpp lofi_truncate_section; a BFP8 magnitude's bits are the float's)."""
    return (x.float().contiguous().view(torch.int32) & ~((1 << 19) - 1)).view(torch.float32)


def bfp_qdq(w, mbits, significant=None):
    """Pack to BFP (16 values along the last dim share one 8-bit exponent, sign + mbits magnitude)
    and unpack, as requant.cpp: exponent = the largest fp32 exponent of the 16, or one less when
    that gives a smaller squared error (ties keep the larger); magnitude = floor(|v| / scale + 0.5)
    in fp32, saturated; a zero magnitude unpacks to +0. With `significant`, magnitudes are rounded
    to that many significant bits (pack_bfp_section_rule's {2, false, significant})."""
    shape = w.shape
    x = w.float().reshape(-1, 16)
    out = torch.empty_like(x)
    for r0 in range(0, x.size(0), 1 << 20):
        xs = x[r0 : r0 + (1 << 20)]
        e_max = ((xs.abs().view(torch.int32) >> 23) & 255).amax(-1)
        q_hi = _bfp_unpack(xs, e_max, mbits, significant)
        q_lo = _bfp_unpack(xs, (e_max - 1).clamp_min(0), mbits, significant)
        err_hi = torch.zeros(xs.size(0), dtype=torch.float64)
        err_lo = torch.zeros(xs.size(0), dtype=torch.float64)
        for i in range(16):  # requant.cpp sums the 16 squared errors in order, in double
            err_hi += (q_hi[:, i].double() - xs[:, i].double()) ** 2
            err_lo += (q_lo[:, i].double() - xs[:, i].double()) ** 2
        use_lo = (e_max > 1) & (err_lo < err_hi)
        out[r0 : r0 + (1 << 20)] = torch.where(use_lo.unsqueeze(-1), q_lo, q_hi)
    return out.view(shape)


def bfp_act(x, bits):
    """An activation as the device rounds it before a pack (src/decode/tt_dsv41.cpp, dsv41_bfp_round_proxy):
    16 values along the last dim on the grid of `bits` magnitude bits under the largest magnitude's
    exponent, ties to even, at most 2^bits - 1 units."""
    v = x.float().reshape(-1, 16)
    exponent = ((v.abs().view(torch.int32) >> 23) & 255).amax(-1, keepdim=True)
    unit = _pow2_f32(exponent - 127 - (bits - 1))
    units = torch.round(v.abs() / unit).clamp_max(float((1 << bits) - 1))
    return (torch.copysign(units * unit, v) * (units != 0)).view(x.shape)


def bfp4_act(x):
    """An activation as the device packs it to BFP4: bfp_act's 3 bits. Entries, index keys and the
    index q; the converter's weights take bfp_qdq."""
    return bfp_act(x, FORMAT_BITS["bfp4"])


FORMAT_BITS = {"bfp8": 7, "bfp8l": 7, "bfp4": 3}
# A class one LoFi phase multiplies packs to the 5 bits that phase reads (src/weights/dsv41_weights.cpp, bfp8_classes).
FORMAT_SIGNIFICANT = {"bfp8": None, "bfp8l": 5, "bfp4": None}
E4M3_MAGS = torch.arange(127, dtype=torch.uint8).view(E4M3).float()  # code 127 is NaN
FP4_MAGS = FP4_GRID[:8].clone()


def code_tables(mags, mbits):
    """For a source format whose magnitude codes ascend with value: row M = a group's largest code,
    column c = an element's code. Q (2, K, K) = the unpacked BFP magnitude with the max exponent
    (0) or one less (1), from _bfp_unpack itself; D = squared error with one less minus with the
    max, as exact integers (every error is a multiple of a fixed power of 2)."""
    k = len(mags)
    e = (mags.view(torch.int32) >> 23) & 255
    x = mags[None].expand(k, k)
    valid = torch.arange(k)[None, :] <= torch.arange(k)[:, None]
    q_hi = _bfp_unpack(x, e, mbits) * valid
    q_lo = _bfp_unpack(x, (e - 1).clamp_min(0), mbits) * valid
    vals = torch.cat([q_hi.flatten(), q_lo.flatten(), mags]).double()
    step = 2.0 ** (float(torch.log2(vals[vals != 0]).floor().min()) - 8)
    d_hi = (q_hi.double() - mags.double()) / step * valid
    d_lo = (q_lo.double() - mags.double()) / step * valid
    assert torch.equal(d_hi, d_hi.round()) and torch.equal(d_lo, d_lo.round()) and d_hi.abs().max() < 2**28
    dd = (d_lo.square() - d_hi.square()).long()
    return torch.stack([q_hi, q_lo]).numpy().reshape(-1), dd.numpy().reshape(-1)


_TABLES = {}


def qdq_shipped(w, s, mbits):
    """BFP pack-unpack of a checkpoint FP8 (E4M3, UE8M0 32x32) or FP4 (E2M1, E8M0 1x32) weight
    from its codes. One power-of-2 scale covers each 16-group, so the pack is scale-equivariant
    and runs through code_tables; the 16-term error sums are exact integers, so ties resolve as in
    requant.cpp's sequential double sum. Returns (BFP values, exact dequantized values), fp32
    numpy [N, K]; bfp_qdq(dequant) gives the same (selftest, patch-check)."""
    if w.dtype == E4M3:
        mags = E4M3_MAGS
        b = w.view(torch.uint8).numpy()
        mag, neg = b & 0x7F, b >= 0x80
        assert int(mag.max()) < 127, "E4M3 NaN in a weight"
        scale = np.repeat(np.repeat(s.float().numpy(), 32, axis=0), 2, axis=1)  # one per 16 along K
    else:
        mags = FP4_MAGS
        u = w.view(torch.uint8).numpy()
        codes = np.empty((u.shape[0], u.shape[1] * 2), np.uint8)
        codes[:, 0::2], codes[:, 1::2] = u & 15, u >> 4
        mag, neg = codes & 7, codes >= 8
        scale = np.repeat(s.float().numpy(), 2, axis=1)
    assert 2.0**-100 <= scale.min() and scale.max() <= 2.0**100, "scale outside the scale-equivariant range"
    key = (w.dtype, mbits)
    if key not in _TABLES:
        _TABLES[key] = code_tables(mags, mbits)
    q, dd = _TABLES[key]
    k, shape = len(mags), mag.shape
    mag = mag.reshape(-1, 16)
    m = mag.max(axis=1).astype(np.int32)
    idx = m[:, None] * k + mag
    lo = (m > 0) & (np.take(dd, idx).sum(axis=1) < 0)
    sc = scale.reshape(-1, 1)
    out = np.take(q, idx + lo[:, None].astype(np.int32) * (k * k)) * sc
    ref = np.take(mags.numpy(), mag) * sc
    neg = neg.reshape(-1, 16)
    return np.where(neg, -out, out).reshape(shape), np.where(neg, -ref, ref).reshape(shape)


# ---------------------------------------------------------------------------------------------
# Tensor classes (fake-quant switches)

CLASS_PATTERNS = {
    "experts": r"(?:layers|mtp)\.\d+\.ffn\.experts\.\d+\.w[123]\.weight",
    "wq_a": r"(?:layers|mtp)\.\d+\.attn\.wq_a\.weight",
    "wq_b": r"(?:layers|mtp)\.\d+\.attn\.wq_b\.weight",
    "wkv": r"(?:layers|mtp)\.\d+\.attn\.wkv\.weight",
    "wo_a": r"(?:layers|mtp)\.\d+\.attn\.wo_a\.weight",
    "wo_b": r"(?:layers|mtp)\.\d+\.attn\.wo_b\.weight",
    "shared": r"(?:layers|mtp)\.\d+\.ffn\.shared_experts\.w[123]\.weight",
    "main_proj": r"mtp\.0\.main_proj\.weight",
    "index_wq_b": r"layers\.\d+\.attn\.indexer\.wq_b\.weight",
    "engram_wkv": r"layers\.\d+\.engram\.wkv\.weight",
    "router": r"(?:layers|mtp)\.\d+\.ffn\.gate\.weight",
    "compressor": r"layers\.\d+\.attn\.compressor\.w(kv|gate)\.weight",
    "index_wk": r"layers\.\d+\.attn\.indexer\.wk\.weight",
    "weights_proj": r"layers\.\d+\.attn\.indexer\.weights_proj\.weight",
    "embed": r"embed\.weight",
    "head": r"head\.weight",
}
CLASS_RES = {k: re.compile(v + "$") for k, v in CLASS_PATTERNS.items()}
ATTN = ["wq_a", "wq_b", "wkv", "wo_a", "wo_b"]
FP8_SET = ATTN + ["shared", "index_wq_b", "engram_wkv"]
ONE_PHASE = FP8_SET + ["compressor", "weights_proj"]  # bfp8_classes' one-phase lines the reference runs
ALIASES = {"attn": ATTN, "fp8": FP8_SET, "none": [], "all": list(CLASS_PATTERNS)}


def tensor_class(name):
    for k, rx in CLASS_RES.items():
        if rx.match(name):
            return k
    return None


def parse_classes(text):
    out = []
    for part in (text or "").split(","):
        part = part.strip()
        if not part:
            continue
        for c in ALIASES.get(part, [part]):
            if c not in CLASS_PATTERNS:
                raise SystemExit(f"unknown tensor class {c!r}; classes: {', '.join(CLASS_PATTERNS)}")
            if c not in out:
                out.append(c)
    return out


ACT_MODES = ("fp8", "bf16", "srcb")
ACT = ["fp8"]  # activation mode of the stream being run (set per stream, read by the patched kernels)


def srcb(x):
    """The device's SrcB view of a BF16 activation: 7 significant bits, the last mantissa bit
    truncated (cleared, so toward zero), as the FPU's SrcB fidelity phase 0 keeps it."""
    b = x.bfloat16().contiguous().view(torch.int16) & -2
    return b.view(torch.bfloat16)


class Variant:
    """A weight format set: class -> 'bfp8' | 'bfp8l' (BFP8 packed to the 5 bits one LoFi phase
    reads) | 'bfp4'; classes not named stay as dequantized. `act`
    is how activations enter weight matmuls: 'fp8' as the release (FP8 1x32 into FP8/FP4-shipped
    weights, BF16 elsewhere), 'bf16' exact BF16 everywhere, 'srcb' BF16 truncated to 7 significant
    bits everywhere (what the device FPU multiplies)."""

    def __init__(self, name, bfp8=(), bfp4=(), act="fp8", bfp8l=()):
        assert act in ACT_MODES
        self.name, self.act = name, act
        self.fmts = {}
        for fmt, classes in (("bfp8", bfp8), ("bfp8l", bfp8l), ("bfp4", bfp4)):
            for c in classes:
                assert c not in self.fmts, f"class {c} in two formats"
                self.fmts[c] = fmt

    def fmt(self, tensor_name):
        return self.fmts.get(tensor_class(tensor_name))

    def spec(self):
        out = {f: sorted(c for c, g in self.fmts.items() if g == f) for f in FORMAT_BITS}
        out["act"] = self.act
        return out


# ---------------------------------------------------------------------------------------------
# Checkpoint access and the weight cache


class Checkpoint:
    def __init__(self, path):
        from safetensors import safe_open

        self.safe_open = safe_open
        self.path = path
        self.map = json.load(open(os.path.join(path, "model.safetensors.index.json")))["weight_map"]
        self.handles = {}

    def _handle(self, name):
        fn = self.map[name]
        if fn not in self.handles:
            self.handles[fn] = self.safe_open(os.path.join(self.path, fn), framework="pt", device="cpu")
        return self.handles[fn]

    def get(self, name):
        return self._handle(name).get_tensor(name)

    def dtype(self, name):
        return self._handle(name).get_slice(name).get_dtype()

    def rows(self, name):
        """np.memmap [rows, row_bytes] (uint8) of a 2-D 1-byte tensor, for reading rows by offset."""
        fn = os.path.join(self.path, self.map[name])
        with open(fn, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            info = json.loads(f.read(n))[name]
        a, b = info["data_offsets"]
        rows, cols = info["shape"]
        assert info["dtype"] in ("F8_E4M3", "F8_E8M0") and b - a == rows * cols
        return np.memmap(fn, dtype=np.uint8, mode="r", offset=8 + n + a, shape=(rows, cols))


def dequant_fp8(w, s):
    """convert.py's wo_a expression: E4M3 times one UE8M0 per 32x32 block, fp32."""
    N, K = w.shape
    assert N % 32 == 0 and K % 32 == 0 and s.shape == (N // 32, K // 32)
    return (w.float().view(N // 32, 32, K // 32, 32) * s.float()[:, None, :, None]).view(N, K)


def dequant_fp4(w, s):
    """E2M1 (two per byte, low nibble first, convert.py) times one E8M0 per 32 along K, fp32."""
    u = w.view(torch.uint8).numpy()
    N, K = u.shape[0], u.shape[1] * 2
    assert s.shape == (N, K // 32)
    codes = np.empty((N, K), np.uint8)
    codes[:, 0::2], codes[:, 1::2] = u & 15, u >> 4
    v = np.take(FP4_GRID.numpy(), codes).reshape(N, K // 32, 32) * s.float().numpy()[..., None]
    return torch.from_numpy(v.reshape(N, K))


class Weights:
    """Dequantized (and fake-quantized) tensors by (name, format, dtype), LRU within a byte budget."""

    def __init__(self, ckpt, budget_gb, workers=8):
        self.ckpt = ckpt
        self.lock = threading.Lock()
        self.workers = workers
        self.budget = int(budget_gb * 2**30)
        self.cache = OrderedDict()
        self.bytes = 0
        self.stats = {}  # (class, fmt) -> patch statistics
        self.prep_s = 0.0

    def shape(self, name):
        shape = self.ckpt._handle(name).get_slice(name).get_shape()
        return [shape[0], shape[1] * 2] if self.ckpt.dtype(name) == "I8" else shape

    def shipped(self, name):
        return self.ckpt.dtype(name) in ("F8_E4M3", "I8")

    def dequant(self, name):
        w = self.ckpt.get(name)
        if w.dtype == E4M3:
            return dequant_fp8(w, self.ckpt.get(name[: -len("weight")] + "scale"))
        if w.dtype == torch.int8:
            return dequant_fp4(w, self.ckpt.get(name[: -len("weight")] + "scale"))
        return w

    def get(self, name, fmt, dtype):
        key = (name, fmt, dtype)
        with self.lock:
            t = self.cache.get(key)
            if t is not None:
                self.cache.move_to_end(key)
                return t
        t0 = time.time()
        if fmt and self.shipped(name) and not FORMAT_SIGNIFICANT[fmt]:
            q, ref = qdq_shipped(self.ckpt.get(name), self.ckpt.get(name[: -len("weight")] + "scale"), FORMAT_BITS[fmt])
            d, r = (q - ref).ravel(), ref.ravel()
            self._record(name, fmt, (int(np.count_nonzero(q != ref)), float(d @ d), float(r @ r)))
            self._put((name, None, dtype), torch.from_numpy(ref).to(dtype))  # the base variant's tensor, free
            w = torch.from_numpy(q)
        elif fmt:
            ref = self.dequant(name).float()
            w = bfp_qdq(ref, FORMAT_BITS[fmt], FORMAT_SIGNIFICANT[fmt])
            d = (w - ref).double()
            self._record(name, fmt, (int((w != ref).sum()), float(d.square().sum()), float(ref.double().square().sum())))
        else:
            w = self.dequant(name)
        t = w.to(dtype)
        if dtype == torch.bfloat16 and w.dtype == torch.float32:
            # exact by construction (selftest covers every path); spot-check the first 64 Ki values
            assert torch.equal(t.view(-1)[:65536].float(), w.view(-1)[:65536]), f"{name}: not exact in BF16"
        with self.lock:
            self.prep_s += time.time() - t0
        self._put(key, t)
        return t

    def _put(self, key, t):
        with self.lock:
            if key not in self.cache:
                self.cache[key] = t
                self.bytes += t.numel() * t.element_size()
            while self.bytes > self.budget and len(self.cache) > 1:
                _, old = self.cache.popitem(last=False)
                self.bytes -= old.numel() * old.element_size()

    def prefetch(self, keys):
        """Prepare (name, fmt, dtype) keys on worker threads (1 torch thread each), into the cache."""
        keys = [k for k in dict.fromkeys(keys) if k not in self.cache]
        if len(keys) < 2 or self.workers < 2:
            return
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            with ThreadPoolExecutor(self.workers) as ex:
                list(ex.map(lambda k: self.get(*k), keys))
        finally:
            torch.set_num_threads(threads)

    def _record(self, name, fmt, numbers):
        changed, err2, ref2 = numbers
        with self.lock:
            self._record_locked(name, fmt, changed, err2, ref2)

    def _record_locked(self, name, fmt, changed, err2, ref2):
        st = self.stats.setdefault((tensor_class(name), fmt), {"tensors": 0, "unchanged": [], "elems": 0,
                                                              "changed": 0, "err2": 0.0, "ref2": 0.0})
        st["tensors"] += 1
        st["elems"] += math.prod(self.shape(name))
        st["changed"] += changed
        st["err2"] += err2
        st["ref2"] += ref2
        if changed == 0:
            st["unchanged"].append(name)

    def patch_report(self, variants, present=None):
        """Every class a variant asks to patch must have changed every tensor it loaded. Classes
        with no tensor in the layers run (`present`) are reported absent, not failed."""
        rows, ok = [], True
        for v in variants:
            for cls, fmt in sorted(v.fmts.items()):
                st = self.stats.get((cls, fmt))
                row = {"variant": v.name, "class": cls, "fmt": fmt}
                if present is not None and cls not in present:
                    row.update(ok=True, absent=True)
                elif not st or not st["tensors"]:
                    row.update(ok=False, error="no tensor of this class was loaded")
                else:
                    row.update(tensors=st["tensors"], changed_frac=st["changed"] / st["elems"],
                               rel_rms=math.sqrt(st["err2"] / max(st["ref2"], 1e-300)),
                               unchanged=st["unchanged"][:4], ok=not st["unchanged"])
                ok &= row["ok"]
                rows.append(row)
        return ok, rows


# ---------------------------------------------------------------------------------------------
# Release import


def _isprime(n):
    """Deterministic Miller-Rabin for n < 3.3e24 (stands in for sympy.isprime)."""
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41):
        if n % p == 0:
            return n == p
    d, r = n - 1, 0
    while d % 2 == 0:
        d //= 2
        r += 1
    for a in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41):
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(r - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def load_token_map(path):
    data = open(path, "rb").read()
    assert hashlib.sha256(data).hexdigest() == TOKEN_MAP_SHA256, f"{path}: sha256 mismatch"
    lookup = np.frombuffer(data, dtype="<u4").astype(np.int64)
    return lookup.tolist(), len(np.unique(lookup))


def import_release(ckpt_path):
    """Import inference/{model,engram,convert,generate}.py with the CPU kernels in place of tilelang."""
    if "model" in sys.modules and getattr(sys.modules["model"], "_dsv41_ref", False):
        return sys.modules["model"], sys.modules["engram"], sys.modules["convert"], sys.modules["generate"]
    sys.dont_write_bytecode = True  # The release's directory stays as the hub's manifest lists it.
    kernel = types.ModuleType("kernel")
    for f in (act_quant, fp4_act_quant, fp8_gemm, fp4_gemm, sparse_attn, hc_split_sinkhorn):
        setattr(kernel, f.__name__, f)
    sympy = types.ModuleType("sympy")
    sympy.isprime = _isprime
    image = types.ModuleType("image_processor")
    image.TEXT, (image.IMAGE_START, image.IMAGE, image.IMAGE_NEW_LINE, image.IMAGE_END) = -1, range(4)
    image.prepare_vl_inputs = None
    vision = types.ModuleType("vision")
    vision.ViT = vision.Aligner = None
    tqdm = types.ModuleType("tqdm")
    tqdm.tqdm, tqdm.trange = (lambda x, **k: x), (lambda *a, **k: range(*a))
    transformers = types.ModuleType("transformers")
    transformers.AutoTokenizer = None
    for name, mod in [("kernel", kernel), ("sympy", sympy), ("image_processor", image), ("vision", vision),
                      ("tqdm", tqdm), ("transformers", transformers)]:
        sys.modules[name] = mod
    sys.path.insert(0, os.path.join(ckpt_path, "inference"))
    import convert
    import engram
    import generate
    import model

    model._dsv41_ref = True
    release_linear = model.linear

    def linear(x, weight, bias=None):
        """model.linear, with BF16-dequantized FP8/FP4 weights still taking their FP8 activation
        (mode fp8), or the activation as BF16 (bf16) or as SrcB sees it (srcb)."""
        mode = ACT[0]
        if weight.dtype not in (E4M3, FP4X2) and getattr(weight, "act_quant", None) is not None:
            assert bias is None
            # FP8-dequantized activations and the weights are exact in BF16, and the CPU BF16 GEMM
            # accumulates in fp32, so this equals the release's per-block fp32 sum up to order
            xq = act_qdq(x, 32).bfloat16() if mode == "fp8" else srcb(x) if mode == "srcb" else x.bfloat16()
            return F.linear(xq, weight).to(torch.get_default_dtype())
        if mode == "srcb" and weight.dtype not in (E4M3, FP4X2):  # BF16-shipped weights: router, compressor, ...
            x = srcb(x).to(x.dtype)
        return release_linear(x, weight, bias)

    release_act_quant = model.act_quant

    def act_quant_o(x, block_size=128, scale_fmt=None, scale_dtype=torch.float32, inplace=False):
        """Attention.forward quantizes o to FP8 before the wo_a einsum (the only 4-D in-place call);
        in the bf16 and srcb modes o enters wo_a as the device feeds it instead."""
        if inplace and x.dim() == 4 and ACT[0] != "fp8":
            if ACT[0] == "srcb":
                x.copy_(srcb(x))
            return x
        return release_act_quant(x, block_size, scale_fmt, scale_dtype, inplace)

    model.linear = linear
    model.act_quant = act_quant_o
    return model, engram, convert, generate


@contextlib.contextmanager
def patched(mod, **attrs):
    old = {k: getattr(mod, k) for k in attrs}
    for k, v in attrs.items():
        setattr(mod, k, v)
    try:
        yield
    finally:
        for k, v in old.items():
            setattr(mod, k, v)


# ---------------------------------------------------------------------------------------------
# The model


class EngramRows(nn.Module):
    """Stands in for ParallelEngramEmbedding: gathers the named rows from the safetensors by offset
    and runs the release module's forward on just those rows."""

    def __init__(self, release_cls, num_embeddings, dim):
        super().__init__()
        with torch.device("meta"):
            self.inner = release_cls(num_embeddings, dim)
        self.w = self.s = None

    def attach(self, ckpt, layer_id):
        self.w = ckpt.rows(f"layers.{layer_id}.engram.embed.weight")
        self.s = ckpt.rows(f"layers.{layer_id}.engram.embed.scale")

    def forward(self, indices):
        uniq, inv = torch.unique(indices, return_inverse=True)
        ids = uniq.numpy()
        w = torch.from_numpy(np.ascontiguousarray(self.w[ids])).view(E4M3)
        s = torch.from_numpy(np.ascontiguousarray(self.s[ids])).view(E8M0)
        self.inner.weight = nn.Parameter(w, requires_grad=False)
        self.inner.scale = nn.Parameter(s, requires_grad=False)
        out = self.inner(inv)
        self.inner.weight = self.inner.scale = None
        return out


class LazyExperts:
    """MoE.experts: builds the release Expert for index i on first use within a forward."""

    def __init__(self, ref, layer_id, variant, release_dtypes):
        self.ref, self.layer_id, self.variant, self.release_dtypes = ref, layer_id, variant, release_dtypes

    def __len__(self):
        return self.ref.args.get_moe_config(self.layer_id)[0]

    def __getitem__(self, i):
        M, args = self.ref.M, self.ref.args
        dtype = FP4X2 if self.release_dtypes else torch.bfloat16
        with torch.device("meta"):
            ex = M.Expert(args.dim, args.moe_inter_dim, dtype=dtype, swiglu_limit=args.swiglu_limit)
        for w in ("w1", "w2", "w3"):
            self.ref.set_param(ex, f"{w}.weight", f"{self.ref.block_name(self.layer_id)}.ffn.experts.{i}.{w}.weight",
                               self.variant, dtype, self.release_dtypes)
        return ex


# image_processor's token types (import_release's stand-in holds the same) and its image_token_types.
IMAGE_TYPES = {"start": 0, "image": 1, "newline": 2, "end": 3}
# src/vision/dsv41_image_wire.h: a span behind a prompt's ids, and the id of a span's position among them.
SPAN_MAGIC, SPAN_HEADER, IMAGE_WORD = 0x49313444, 64, 0x80000000


class SpanImage:
    """image_processor.ImageInput as merge_image_embeddings reads it, with the span's rows in place of the
    patches: `types` the span's token types, `rows` [span, dim] its rows in the span's order."""

    def __init__(self, start, types, rows):
        self.start, self.types, self.rows = start, types, rows
        self.patches, self.n_vit_h, self.n_vit_w = rows[types == IMAGE_TYPES["image"]], 0, 0


class SpanRows:
    """Stands in for the Transformer in the release's merge_image_embeddings where the spans' rows are
    given (a tower's dump, or the rows a served request carried): encode_image gives an image's IMAGE
    rows back, and the three delimiters' embeddings are read from the spans, every span's the same."""

    def __init__(self, sample_images):
        spans = [img for sample in sample_images for img in sample or ()]
        for name in ("start", "end", "newline"):
            rows = torch.cat([img.rows[img.types == IMAGE_TYPES[name]] for img in spans])
            assert (rows == rows[0]).all(), f"the spans' image_{name} rows are not one row"
            setattr(self, f"image_{name}", rows[0])

    @staticmethod
    def encode_image(patches, n_vit_h, n_vit_w):
        return patches


def span_types(t_h, t_w):
    t = IMAGE_TYPES
    return torch.tensor([t["start"]] + ([t["image"]] * t_w + [t["newline"]]) * t_h + [t["end"]], dtype=torch.int64)


def image_word(span_hash, t_h, t_w, index):
    """dsv41_image_word: splitmix64's finish over the hash's first word, the grid and the index."""
    mask = (1 << 64) - 1
    x = int.from_bytes(span_hash[:8], "little") ^ t_h << 48 ^ t_w << 32 ^ index
    x = (x + 0x9E3779B97F4A7C15) & mask
    x = ((x ^ x >> 30) * 0xBF58476D1CE4E5B9) & mask
    x = ((x ^ x >> 27) * 0x94D049BB133111EB) & mask
    low = (x ^ x >> 31) & 0x7FFFFFFF
    return IMAGE_WORD | (0 if low == 0x7FFFFFFF else low)


def read_ask(path, dim, image_token_id):
    """A front's maker's standard input as recorded: the prompt's ids (32-bit words, a span's position an
    image word) and behind them each image's span, a header and its rows (BF16). Returns the release's ids
    (image_token_id at a span's positions), the token types and the spans as SpanImage."""
    data = open(path, "rb").read()
    words = np.frombuffer(data, dtype="<u4", count=len(data) // 4)
    spans_at = np.flatnonzero(words == SPAN_MAGIC)
    count = int(spans_at[0]) if len(spans_at) else len(words)
    ids = words[:count].astype(np.int64)
    worded = (ids & IMAGE_WORD) != 0
    tokens, token_types, images = np.where(worded, image_token_id, ids).tolist(), [-1] * count, []
    at, start = count * 4, 0
    while at != len(data):
        magic, t_h, t_w, rows = struct.unpack_from("<4I", data, at)
        assert magic == SPAN_MAGIC and rows == t_h * (t_w + 1) + 2, f"{path}: no span's header at byte {at}"
        span_hash, at = data[at + 16 : at + 48], at + SPAN_HEADER
        start += int(np.argmax(worded[start:]))
        want = [image_word(span_hash, t_h, t_w, k) for k in range(rows)]
        assert ids[start : start + rows].tolist() == want, f"{path}: span {len(images)}'s words are not its ids"
        values = torch.frombuffer(bytearray(data[at : at + rows * dim * 2]), dtype=torch.bfloat16).view(rows, dim)
        types_ = span_types(t_h, t_w)
        images.append(SpanImage(start, types_, values))
        token_types[start : start + rows] = types_.tolist()
        at, start = at + rows * dim * 2, start + rows
    assert int(worded.sum()) == sum(img.types.numel() for img in images), f"{path}: an image word outside the spans"
    return tokens, token_types, images


class Stream:
    """One weight variant over one batch of sequences, with its own blocks (caches) and state."""

    def __init__(self, ref, variant, release_dtypes=False):
        self.ref, self.variant, self.release_dtypes = ref, variant, release_dtypes
        self.blocks = [None] * ref.args.n_layers
        self.shared = ref.M.SharedAttentionRuntime()
        self.hash = ref.E.NgramHashState(ref.args, ref.layout, None)
        self.ids = self.h = self.pre = self.hashes = self.x = None
        self.image_mask = self.engram_mask = None


class Ref:
    def __init__(self, ckpt_path, max_seq_len=4096, max_batch=1, cache_gb=64, n_layers=None,
                 workers=8, token_map=TOKEN_MAP):
        self.M, self.E, self.C, self.G = import_release(ckpt_path)
        M = self.M
        torch.set_default_dtype(torch.bfloat16)
        cfg = json.load(open(os.path.join(ckpt_path, "inference", "config.json")))
        self.args = M.ModelArgs(**cfg)
        self.args.max_seq_len, self.args.max_batch_size = max_seq_len, max_batch
        self.args.temperature = 0.0
        self.router_probe = None  # variant name whose routing is probed with perturbed scores
        self.router_stats = {}
        # n_layers < 40 runs the first layers then the norm and head: a pipeline smoke test only
        self.run_layers = range(n_layers or self.args.n_layers)
        self.ckpt = Checkpoint(ckpt_path)
        self.weights = Weights(self.ckpt, cache_gb, workers)
        self.log = None  # optional callable for per-layer progress
        token_map = load_token_map(token_map)
        self.E.build_compressed_token_map = lambda tokenizer: token_map
        self.layout = self.E.EngramLayout.from_args(self.args)
        for i, n in enumerate(self.layout.num_embeddings):
            assert sum(sum(p) for p in self.layout.primes[i]) == n, "engram primes do not match the table"
        with torch.device("meta"):
            self.embed = M.ParallelEmbedding(self.args.vocab_size, self.args.dim)
            self.norm = M.RMSNorm(self.args.dim, self.args.norm_eps)
            self.head = M.ParallelHead(self.args.vocab_size, self.args.dim, self.args.norm_eps, self.args.hc_eps)

    # -- parameters --

    def set_param(self, root, pname, cname, variant, dtype, release_dtypes=False):
        """Point root.<pname> at checkpoint tensor cname, prepared for this variant."""
        mod_name, _, leaf = pname.rpartition(".")
        mod = root.get_submodule(mod_name) if mod_name else root
        ck = self.ckpt
        if release_dtypes and dtype in (E4M3, FP4X2):  # the release's own quantized Linear
            w = ck.get(cname)
            w = w.view(FP4X2) if dtype == FP4X2 else w
            s = ck.get(cname[: -len("weight")] + "scale")
            setattr(mod, "weight", nn.Parameter(w, requires_grad=False))
            setattr(mod, "scale", nn.Parameter(s, requires_grad=False))
            mod.weight.scale = mod.scale
            return
        if release_dtypes and ck.dtype(cname) == "F8_E4M3":  # wo_a: convert.py dequantizes to BF16
            setattr(mod, leaf, nn.Parameter(self.C_dequant_wo_a(cname), requires_grad=False))
            return
        fmt = variant.fmt(cname) if variant else None
        t = self.weights.get(cname, fmt, dtype)
        p = nn.Parameter(t, requires_grad=False)
        if leaf == "weight" and isinstance(mod, self.M.Linear) and self.weights.shipped(cname):
            p.act_quant = True  # marks an FP8/FP4-shipped weight for the patched linear
        setattr(mod, leaf, p)

    def C_dequant_wo_a(self, cname):
        """convert.py main(), wo_a branch (block size from the shapes, 32x32 here)."""
        weight, scale = self.ckpt.get(cname), self.ckpt.get(cname[: -len("weight")] + "scale")
        ob, ib = weight.size(0) // scale.size(0), weight.size(1) // scale.size(1)
        weight = weight.unflatten(0, (-1, ob)).unflatten(-1, (-1, ib)).float() * scale[:, None, :, None].float()
        return weight.flatten(2, 3).flatten(0, 1).bfloat16()

    def block_name(self, i):
        """Block i's tensors in the checkpoint: a backbone layer, or past the backbone a drafter stage."""
        n = self.args.n_layers
        if i >= n + self.args.n_mtp_layers:
            raise ValueError(f"block {i}: the release has {n} layers and {self.args.n_mtp_layers} drafter stages")
        return f"layers.{i}" if i < n else f"mtp.{i - n}"

    def build_block(self, i, variant, release_dtypes=False):
        """The release Block (past the backbone a drafter stage, DSparkBlock) with routed experts left to
        LazyExperts and the Engram table to EngramRows; parameters are attached per forward by load_block."""
        M = self.M
        name = self.block_name(i)
        release_engram, real_expert = M.ParallelEngramEmbedding, M.Expert

        def expert(dim, inter, swiglu_limit=0.0, **kw):
            # MoE passes dtype= only for routed experts; the shared expert is built as usual
            return None if "dtype" in kw else real_expert(dim, inter, swiglu_limit=swiglu_limit)

        default = E4M3 if release_dtypes else torch.bfloat16
        with patched(M, Expert=expert, default_dtype=default,
                     ParallelEngramEmbedding=lambda n, d: EngramRows(release_engram, n, d)):
            blk = M.Block(i, self.args, self.layout) if i < self.args.n_layers else M.DSparkBlock(i, self.args)
        blk.specs = {n: p.dtype for n, p in blk.named_parameters() if not n.startswith("engram.embed.")}
        self.unload(blk)
        del blk.ffn._modules["experts"]
        blk.ffn.experts = LazyExperts(self, i, variant, release_dtypes)
        if not release_dtypes:  # prepare the routed experts in parallel once the router has picked them
            gate, weights = blk.ffn.gate, self.weights

            def routed(x, image_mask=None, _fwd=gate.forward):
                w, idx = _fwd(x, image_mask)
                if self.router_probe == variant.name:
                    self.probe_router(gate, x, i, idx)
                names = [f"{name}.ffn.experts.{e}.w{j}.weight" for e in idx.unique().tolist() for j in (1, 2, 3)]
                weights.prefetch([(n, variant.fmt(n), torch.bfloat16) for n in names])
                return w, idx

            gate.forward = routed
        if blk.engram is not None:
            blk.engram.embed.attach(self.ckpt, i)
        return blk

    def probe_router(self, gate, x, layer, idx, rel=7.5e-4):
        """How often the top-6 set changes when the router's scores (or logits) carry a relative
        error of up to `rel` (uniform, seeded per layer), and how often the 6th and 7th biased scores
        lie within 2 rel of the 6th score."""
        logits = self.M.linear(x.float(), gate.weight.float())
        sc = F.softplus(logits).sqrt()
        base = idx.sort(-1).values
        g = torch.Generator().manual_seed(1000 + layer)
        st = self.router_stats.setdefault(layer, {"tokens": 0, "changed_score": 0, "changed_logit": 0, "close": 0})
        for key, pert in (("changed_score", lambda u: sc * (1 + u)),
                          ("changed_logit", lambda u: F.softplus(logits * (1 + u)).sqrt())):
            u = (torch.rand(sc.shape, generator=g, dtype=torch.float32) * 2 - 1) * rel  # not the BF16 default
            sel = (pert(u) + gate.bias).topk(gate.topk, dim=-1).indices.sort(-1).values
            st[key] += int((sel != base).any(-1).sum())
        top = (sc + gate.bias).topk(gate.topk + 1, dim=-1)
        sc6 = sc.gather(-1, top.indices[:, gate.topk - 1 : gate.topk])[:, 0]
        st["close"] += int(((top.values[:, -2] - top.values[:, -1]) < 2 * rel * sc6).sum())
        st["tokens"] += sc.size(0)

    def load_block(self, blk, i, variant, release_dtypes=False):
        name = self.block_name(i)
        if not release_dtypes:
            self.weights.prefetch([(f"{name}.{n}", variant.fmt(f"{name}.{n}"), dt) for n, dt in blk.specs.items()])
        for n, dt in blk.specs.items():
            if release_dtypes and n.endswith(".scale"):
                continue  # set together with its weight
            self.set_param(blk, n, f"{name}.{n}", variant, dt, release_dtypes)

    def unload(self, mod):
        for n, _ in list(mod.named_parameters()):
            mod_name, _, leaf = n.rpartition(".")
            setattr(mod.get_submodule(mod_name) if mod_name else mod, leaf, None)

    # -- forward --

    @torch.inference_mode()
    def embed_streams(self, streams, start_pos, images=None, token_types=None):
        """Transformer.forward up to the first block: the masks, hashes, embedding, the images' spans, hc
        copies, one-hot pre. `images` is a stream's own: each a sample's list of SpanImage, laid by SpanRows."""
        M, args = self.M, self.args
        image_mask = None if token_types is None else token_types >= 0
        engram_mask = None if image_mask is None else ~image_mask
        for st, spans in zip(streams, images or [None] * len(streams)):
            st.image_mask, st.engram_mask = image_mask, engram_mask
            st.hashes = st.hash(st.ids, start_pos, engram_mask)
            self.set_param(self.embed, "weight", "embed.weight", st.variant, torch.bfloat16)
            h = self.embed(st.ids)
            self.unload(self.embed)
            if spans is not None:
                assert start_pos == 0, "image spans must be prefilled in a single chunk"
                M.Transformer.merge_image_embeddings(SpanRows(spans), spans, h)
            st.h = h.unsqueeze(2).repeat(1, 1, args.hc_mult, 1)
            st.pre = M.make_identity_pre_mix(st.h, args.hc_mult)

    @torch.inference_mode()
    def run_layer(self, st, i, start_pos):
        """One iteration of Transformer.forward's layer loop for one stream."""
        if st.blocks[i] is None:
            st.blocks[i] = self.build_block(i, st.variant, st.release_dtypes)
        blk = st.blocks[i]
        self.load_block(blk, i, st.variant, st.release_dtypes)
        self.M.shared_attn = st.shared
        ACT[0] = st.variant.act
        if blk.engram is not None:
            st.h = blk.engram(st.h, st.hashes[:, :, blk.engram.layer_hash_index, :], st.engram_mask)
        st.h, st.pre = blk(st.h, start_pos, st.pre, st.image_mask)
        self.unload(blk)

    @torch.inference_mode()
    def forward(self, streams, start_pos=0, layers=None, images=None, token_types=None):
        """inference/model.py Transformer.forward for every stream, layer by layer, so one layer's
        weights serve all streams. After the last layer sets stream.x, the normed final hidden."""
        last = self.run_layers[-1]
        layers = self.run_layers if layers is None else layers
        self.embed_streams(streams, start_pos, images, token_types)
        for i in layers:
            t0, p0 = time.time(), self.weights.prep_s
            for st in streams:
                self.run_layer(st, i, start_pos)
            if self.log:
                self.log(f"layer {i}: {time.time() - t0:.1f} s, weight prep {self.weights.prep_s - p0:.1f} thread-s, "
                         f"cache {self.weights.bytes / 2**30:.1f} GiB, rss anon/file {rss_gb()}")
        if len(layers) and layers[-1] == last:
            self.finish(streams)
        return streams

    @torch.inference_mode()
    def finish(self, streams):
        """Transformer.forward after the last layer: each stream's x, the normed final hidden."""
        for st in streams:
            self.set_param(self.norm, "weight", "norm.weight", st.variant, torch.bfloat16)
            st.x = self.norm(st.blocks[self.run_layers[-1]].hc_pre(st.h, st.pre))
            self.unload(self.norm)

    @torch.inference_mode()
    def logits(self, stream, x):
        """ParallelHead with full_logits: x [b, s, dim] -> fp32 [b, s, vocab]."""
        self.set_param(self.head, "weight", "head.weight", stream.variant, torch.float32)
        out = self.head(srcb(x) if stream.variant.act == "srcb" else x, full_logits=True)
        self.unload(self.head)
        return out

    def generate(self, variant, prompts, max_new_tokens, eos_id=1, token_types=None, images=None, forced=(),
                 more_images=()):
        """Greedy continuation through the release's generate.generate (temperature 0). Returns the
        completions and the decode logits {position: [b, vocab]}, position = the token predicted - 1.
        `token_types` and `images` are generate's own (a prompt's types, a sample's SpanImage list).
        `forced` (one prompt): the continuation's first tokens are these whatever the logits say, so a
        position's logits are the reference's behind another run's tokens. `more_images`: other rows
        for the same spans, each a stream of its own beside the first on the same tokens (the first's
        argmax, or the forced); their logits are a position's `seen` behind the first's, [streams, b, vocab]."""
        ref = self
        streams = [Stream(self, variant) for _ in range(1 + len(more_images))]
        seen = {}
        assert not forced or len(prompts) == 1

        class Model:
            max_seq_len = ref.args.max_seq_len

            def forward(self, input_ids, start_pos=0, images=None, token_types=None):
                for st in streams:
                    st.ids = input_ids
                sets = None if images is None else [images, *more_images]
                ref.forward(streams, start_pos, images=sets, token_types=token_types)
                logits = [ref.logits(st, st.x[:, -1:])[:, 0] for st in streams]
                last = start_pos + input_ids.size(1) - 1
                seen[last] = torch.stack(logits) if more_images else logits[0]
                k = last + 1 - len(prompts[0])
                token = torch.tensor([forced[k]]) if k < len(forced) else logits[0].argmax(dim=-1)
                if ref.log:
                    ref.log(f"position {last}: the streams' tops {[x.argmax(dim=-1).tolist() for x in logits]}, "
                            f"the next token {token.tolist()}")
                return token, logits[0], None

        return self.G.generate(Model(), prompts, max_new_tokens, eos_id, token_types, images), seen


# ---------------------------------------------------------------------------------------------
# Checks


def selftest():
    """Kernel and BFP checks that need no checkpoint."""
    torch.manual_seed(0)
    res = {}
    # BFP against a literal scalar port of requant.cpp
    def scalar_pack(vals, mbits):
        f32 = np.float32
        maxm = (1 << mbits) - 1

        def unpack(e):
            scale = f32(np.ldexp(f32(1.0), int(e) - 127 - (mbits - 1)))
            out = []
            for v in vals:
                m = min(int(np.floor(f32(abs(v)) / scale + f32(0.5))), maxm)
                out.append(f32(-scale * f32(m)) if np.signbit(v) else f32(scale * f32(m)))
            return out

        def err(q):
            e = 0.0
            for a, b in zip(q, vals):
                e += (float(a) - float(b)) ** 2
            return e

        max_exp = max((int(np.float32(abs(v)).view(np.uint32)) >> 23) & 255 for v in vals)
        if max_exp <= 1:
            return unpack(max_exp)
        hi, lo = unpack(max_exp), unpack(max_exp - 1)
        return lo if err(lo) < err(hi) else hi

    groups = [torch.randn(16) * 10 ** torch.randint(-6, 4, (1,)).item() for _ in range(300)]
    groups += [torch.tensor([0.0] * 15 + [1e-40]), torch.zeros(16), torch.tensor([1.0] * 8 + [-0.0625] * 8),
               torch.tensor([3.0, 1.0, 0.5, 0.25] * 4), torch.tensor([7.5, -7.0] * 8), torch.tensor([448.0, 2**-9] * 8)]
    fp8 = torch.randn(4096, 64).to(E4M3).float() * 2.0 ** torch.randint(-12, 2, (4096, 1)).float()
    groups += list(fp8.view(-1, 16)[:400])
    for mbits in (7, 3):
        x = torch.stack(groups)
        q = bfp_qdq(x, mbits)
        bad = 0
        for g, qg in zip(x, q):
            want = np.array(scalar_pack(g.numpy().astype(np.float32), mbits), dtype=np.float32)
            bad += int(not np.array_equal(want, qg.numpy()))
        res[f"bfp{mbits + 1}_groups_mismatch"] = f"{bad}/{len(groups)}"
    # the code-table path against bfp_qdq on dequantized FP8 / FP4 tensors with mixed scales
    w8 = torch.randn(64, 256).mul(40).clamp(-448, 448).to(E4M3)
    w8.view(torch.uint8)[w8.view(torch.uint8) & 0x7F == 0x7F] = 0x7E
    s8 = (2.0 ** torch.randint(-20, 6, (2, 8)).float()).to(E8M0)
    w4 = torch.randint(-128, 128, (64, 128), dtype=torch.int8)
    s4 = (2.0 ** torch.randint(-20, 6, (64, 8)).float()).to(E8M0)
    for name, w, s, deq in [("fp8", w8, s8, dequant_fp8), ("fp4", w4, s4, dequant_fp4)]:
        for mbits in (7, 3):
            fast, exact = qdq_shipped(w, s, mbits)
            fast, exact = torch.from_numpy(fast), torch.from_numpy(exact)
            assert torch.equal(exact, deq(w, s)), "code dequant differs from dequant_fp8/fp4"
            res[f"codes_vs_general_{name}_bfp{mbits + 1}_mismatch"] = f"{int((fast != bfp_qdq(deq(w, s), mbits)).sum())}/{fast.numel()}"
    w4t = unpack_fp4(w4).view(64, 8, 32) * s4.float()[..., None]
    assert torch.equal(dequant_fp4(w4, s4), w4t.view(64, 256)), "dequant_fp4 differs from unpack_fp4"
    # FP4 grid rounding, ties to even
    t = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 5.9, -0.25, -2.5, 6.0, 0.2])
    res["fp4_round"] = fp4_round(t).tolist()
    assert res["fp4_round"] == [0.0, 1.0, 1.0, 2.0, 2.0, 4.0, 4.0, 6.0, -0.0, -2.0, 6.0, 0.0]
    # act_quant: power-of-2 scales and the E4M3 grid
    x = torch.randn(4, 64).bfloat16() * 3
    y, s = act_quant(x, 32, "ue8m0", E8M0)
    sf = s.float()
    assert torch.equal(sf, torch.exp2(torch.log2(sf).round())), "scale not a power of 2"
    amax = x.float().view(4, 2, 32).abs().amax(-1)
    assert ((amax / sf) <= 448).all() and ((amax / sf) > 224).all(), "scale not minimal"
    # sparse_attn against a dense softmax with the sink (fp32 P)
    q = torch.randn(2, 3, 4, 64).bfloat16()
    kv = torch.randn(2, 150, 64).bfloat16()
    idx = torch.randint(-1, 150, (2, 3, 140)).int()
    sink = torch.randn(4)
    o = sparse_attn(q, kv, sink, idx, 0.125)
    ref = torch.empty_like(o, dtype=torch.float32)
    for b in range(2):
        for m in range(3):
            ii = idx[b, m][idx[b, m] >= 0].long()
            s_ = torch.einsum("hd,td->ht", q[b, m].float(), kv[b, ii].float()) * 0.125
            mx = s_.amax(-1, keepdim=True)
            p = torch.exp(s_ - mx)
            den = p.sum(-1, keepdim=True) + torch.exp(sink[:, None] - mx)
            ref[b, m] = (p @ kv[b, ii].float()) / den
    res["sparse_attn_max_abs_vs_dense"] = float((o.float() - ref).abs().max())
    assert res["sparse_attn_max_abs_vs_dense"] < 2e-2
    ob = sparse_attn_blocks(q, kv, sink, idx, 0.125)
    res["sparse_attn_vs_blocks_max_abs"] = float((o.float() - ob.float()).abs().max())
    res["sparse_attn_vs_blocks_equal"] = float((o == ob).float().mean())
    assert res["sparse_attn_vs_blocks_max_abs"] < 1e-2
    # fp8_gemm / fp4_gemm stubs against dequantized matmuls
    w8 = torch.randn(64, 96).to(E4M3)
    s8 = (2.0 ** torch.randint(-3, 3, (2, 3)).float()).to(E8M0)
    w4 = torch.randint(-128, 127, (64, 48), dtype=torch.int8)
    s4 = (2.0 ** torch.randint(-3, 3, (64, 3)).float()).to(E8M0)
    xa = torch.randn(5, 96).bfloat16()
    a, sa = act_quant(xa, 32, "ue8m0", E8M0)
    for name, got, w in [("fp8", fp8_gemm(a, sa, w8, s8, E8M0, 32), dequant_fp8(w8, s8)),
                         ("fp4", fp4_gemm(a, sa, w4.view(FP4X2), s4, E8M0, 32), dequant_fp4(w4, s4))]:
        want = F.linear(act_qdq(xa, 32), w).bfloat16()
        res[f"{name}_gemm_max_rel"] = float(((got.float() - want.float()).abs() / want.float().abs().clamp_min(1e-3)).max())
    print(json.dumps(res))
    ok = all(v.startswith("0/") for k, v in res.items() if k.endswith("mismatch"))
    print("selftest", "ok" if ok else "FAILED")
    return ok


def _stats(a, b):
    a, b = a.float(), b.float()
    d = a - b
    return {"max_abs": float(d.abs().max()), "rel_rms": float(d.norm() / b.norm().clamp_min(1e-30)),
            "equal_frac": float((a == b).float().mean())}


def check(args):
    """Layers 0..n-1 on a few tokens: the release's quantized Linear path (fp8_gemm / fp4_gemm on
    the checkpoint's own FP8/FP4 tensors, wo_a dequantized by convert.py) against this reference's
    BF16-dequantized weights, then decode steps against the prefill of the same tokens."""
    ref = Ref(args.ckpt, max_seq_len=256, max_batch=1, cache_gb=args.cache_gb, workers=args.threads,
              token_map=args.token_map)
    torch.manual_seed(0)
    ids = torch.tensor([args.ids or [0] + torch.randint(3, 128000, (args.tokens - 1,)).tolist()])
    n, layers = ids.size(1), range(args.layers)
    base = Variant("base")
    out = {"tokens": ids[0].tolist(), "layers": args.layers}
    t0 = time.time()
    rel = Stream(ref, base, release_dtypes=True)
    ours = Stream(ref, base)
    rel.ids = ours.ids = ids
    # per layer: the same input to both paths, outputs compared
    per_layer, after = [], []
    ref.embed_streams([rel, ours], 0)
    for i in layers:
        h_in, pre_in = ours.h, ours.pre
        for st in (rel, ours):
            st.h, st.pre = h_in, pre_in
            ref.run_layer(st, i, 0)
        per_layer.append({"layer": i, "h": _stats(ours.h, rel.h), "pre": _stats(ours.pre, rel.pre)})
        after.append(ours.h)
    out["release_vs_ref_per_layer"] = per_layer
    # decode: prefill n - d tokens then d single steps, against the full prefill above
    d = args.decode
    if d:
        st = Stream(ref, base)
        st.ids = ids[:, : n - d]
        ref.forward([st], 0, layers=layers)
        steps = []
        for k in range(n - d, n):
            st.ids = ids[:, k : k + 1]
            ref.embed_streams([st], k)
            for i in layers:
                ref.run_layer(st, i, k)
                steps.append({"pos": k, "layer": i, "h": _stats(st.h[:, 0], after[i][:, k])})
        out["decode_vs_prefill"] = steps
    out["seconds"] = round(time.time() - t0, 1)
    out["weight_prep_s"] = round(ref.weights.prep_s, 1)
    print(json.dumps(out, indent=1))


def patch_check(args):
    """Load every tensor of the requested classes in one layer (a sample of routed experts) for a
    variant, and report that each changed (a void patch would reproduce the base)."""
    ref = Ref(args.ckpt, max_seq_len=256, cache_gb=args.cache_gb, workers=args.threads, token_map=args.token_map)
    v = Variant("check", parse_classes(args.bfp8), parse_classes(args.bfp4))
    layers = [int(x) for x in args.layer.split(",")]
    names = [n for n in ref.ckpt.map if n in ("embed.weight", "head.weight")
             or any(n.startswith(f"layers.{i}.") for i in layers)]
    t0 = time.time()
    loaded, verified = 0, {}
    for n in sorted(names):
        cls = tensor_class(n)
        if cls not in v.fmts:
            continue
        m = re.search(r"experts\.(\d+)\.", n)
        if cls == "experts" and int(m.group(1)) >= args.experts:
            continue
        q = ref.weights.get(n, v.fmts[cls], torch.bfloat16)
        if cls not in verified and ref.weights.shipped(n):  # the code-table path against the general one
            general = bfp_qdq(ref.weights.dequant(n).float(), FORMAT_BITS[v.fmts[cls]])
            verified[cls] = {"tensor": n, "mismatch": int((q.float() != general).sum())}
        loaded += 1
        ref.weights.cache.clear()
        ref.weights.bytes = 0
    ok, rows = ref.weights.patch_report([v])
    ok &= all(x["mismatch"] == 0 for x in verified.values())
    print(json.dumps({"layers": layers, "loaded": loaded, "ok": ok, "rows": rows, "fast_vs_general": verified,
                      "seconds": round(time.time() - t0, 1)}, indent=1))
    return ok


def image(args):
    """A served image request's prompt through the release's weights: its ids and spans as the front's
    maker took them (--ask), greedy for --decode tokens. --spans: the release's own tower's rows for the
    images in the prompt's order (tools/dsv41_tower_ref.py's files), a second stream on the same tokens
    beside the rows the request carried. --forced: another run's reply, which the continuation follows; a
    step then tells each stream's top token, the forced one's rank and the logits between them."""
    from safetensors import safe_open

    ref = Ref(args.ckpt, max_batch=1, cache_gb=args.cache_gb, workers=args.threads, token_map=args.token_map)
    ref.log = lambda line: print(line, file=sys.stderr, flush=True)
    tokens, token_types, images = read_ask(args.ask, ref.args.dim, ref.args.image_token_id)
    spans = args.spans.split(",") if args.spans else []
    assert not spans or len(spans) == len(images), f"{len(images)} images and {len(spans)} --spans files"
    release = []
    for at, path in enumerate(spans):
        with safe_open(path, framework="pt", device="cpu") as f:
            types_, rows = f.get_tensor("types").long(), f.get_tensor("span")
        assert torch.equal(types_, images[at].types), f"{path}: not image {at}'s grid"
        release.append(SpanImage(images[at].start, types_, rows))
    forced = np.fromfile(args.forced, dtype="<u4").tolist() if args.forced else []
    assert len(tokens) + args.decode <= ref.args.max_seq_len and len(forced) <= args.decode
    t0 = time.time()
    done, seen = ref.generate(Variant("base"), [tokens], args.decode, token_types=[token_types], images=[images],
                              forced=forced, more_images=[[release]] if release else [])
    names = ["the request's rows"] + ["the release's tower's rows"] * bool(release)
    steps = []
    for k, token in enumerate(done[0]):
        step = {"step": k, "token": token, "forced": k < len(forced)}
        for name, logits in zip(names, seen[len(tokens) - 1 + k].float().view(len(names), -1)):
            top = logits.topk(2)
            step[name] = {"top": int(top.indices[0]), "second": int(top.indices[1]),
                          "top_less_second": round(float(top.values[0] - top.values[1]), 4),
                          "top_less_token": round(float(top.values[0] - logits[token]), 4),
                          "rank": int((logits > logits[token]).sum())}
        steps.append(step)
    out = {"ids": len(tokens), "images": [{"start": img.start, "rows": img.types.numel()} for img in images],
           "forced": len(forced), "tokens": done[0], "steps": steps,
           "tokens_at_the_top": {name: sum(step[name]["rank"] == 0 for step in steps) for name in names},
           "seconds": round(time.time() - t0, 1), "weight_prep_s": round(ref.weights.prep_s, 1)}
    print(json.dumps(out, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["selftest", "check", "patch-check", "image"])
    ap.add_argument("--ckpt", help="the release's directory (check, patch-check)")
    ap.add_argument("--token-map", default=TOKEN_MAP)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--cache-gb", type=float, default=16)
    ap.add_argument("--layers", type=int, default=3, help="check: run layers 0..N-1")
    ap.add_argument("--tokens", type=int, default=8)
    ap.add_argument("--ids", type=lambda s: [int(x) for x in s.split(",")], default=None)
    ap.add_argument("--decode", type=int, default=2)
    ap.add_argument("--layer", default="1,2", help="patch-check: layers to load, comma separated")
    ap.add_argument("--experts", type=int, default=4, help="patch-check: routed experts to load")
    ap.add_argument("--ask", help="image: a front's maker's standard input, the prompt's ids and its images' spans")
    ap.add_argument("--spans", help="image: the release's tower's file an image, commas between")
    ap.add_argument("--forced", help="image: a reply's token ids (32-bit words) the continuation follows")
    ap.add_argument("--bfp8", default="fp8")
    ap.add_argument("--bfp4", default="experts")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    if args.cmd == "selftest":
        sys.exit(0 if selftest() else 1)
    if not args.ckpt:
        ap.error("--ckpt is required")
    if args.cmd == "check":
        check(args)
    if args.cmd == "patch-check":
        sys.exit(0 if patch_check(args) else 1)
    if args.cmd == "image":
        if not args.ask:
            ap.error("--ask is required")
        image(args)


if __name__ == "__main__":
    main()

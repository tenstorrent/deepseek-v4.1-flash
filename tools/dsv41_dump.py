#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Per-component activations of the CPU reference (tools/dsv41_ref.py) for the real-weight checks.

One teacher-forced pass over a token sequence (positions 0..n-1, as a prefill) with hooks on the
release's own modules. For each chosen layer every component's inputs and outputs at every position
go to one .safetensors file that tt-lab's reader opens (src/common/safetensors.h): BF16, F32, I32, I64 and
BOOL tensors named L<layer>.<record>, the leading dimension the position unless noted.

    in.streams, in.pre              the block's input streams [n, 4, dim] and the collapse's mix
    engram.in.streams               the streams before the module's add (in.streams is after it)
    engram.rows, .x, .kv, .gate     table rows [n, 24], their values, wkv's keys and value, the gates
    <site>.mix.dots                 hc_fn's 24 dots a position, RMS scaled (site: attn, ffn)
    <site>.mix.pre, .post, .comb    the site's mixes after the Sinkhorn passes
    <site>.x, .xn, .y               the collapse, its norm (the sublayer's input), the sublayer's output
    attn.out.streams, out.streams   the streams after each site's expand; out.pre the next collapse's mix
    attn.q_a, .qr, .q_b, .q         wq_a's output, its norm, wq_b's output, q with RoPE [n, 64, 512]
    attn.kv_raw, .kv_normed         wkv's output and its norm
    attn.window_kv, .window_idxs    the window's keys as cached (RoPE, FP8) and each position's rows
    attn.compress_kv, .compress_idxs  the compressed keys as cached [entries, 512], each position's
                                    selected entries offset by the window's rows (-1: none)
    attn.o, .o_in, .wo_a            the core's output, wo_a's input (inverse RoPE, as it is fed) and output
    compress.kv, .score, .latent    the compressor's columns and its entries before RoPE [entries, 512]
    index.q_b, .q, .weights_proj    index wq_b's output, index q as scored [n, 32, 128], weights_proj
    index.wk, .k_normed, .k         a source's new keys, and the keys scored [entries, 128]
    index.scores, .idxs, .candidates  scores [n, entries] (-inf: masked), the selection, the candidate mask
    ffn.route.logits, .keys         the router's logits and its selection keys (scores plus bias) [n, 384]
    ffn.route.weights, .experts     the routing weights and experts [n, 6]
    ffn.expert_hidden, .expert_out  each rank's weighted hidden [n, 6, 2304] and output [n, 6, dim]
    ffn.shared.hidden, .shared.y    the shared expert's
    final.x, final.logits           after layer 39 (when the run reaches it): the normed hidden, the logits

    dsv41_dump.py --ckpt DIR --layers 0,1,2 --text FILE --tokens 64 --out dump.safetensors
"""
import argparse
import json
import os
import struct
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dsv41_ref as R  # noqa: E402
from dsv41_tok import Tokenizer  # noqa: E402

BOS = 0
DTYPES = {torch.bfloat16: "BF16", torch.float32: "F32", torch.int32: "I32", torch.int64: "I64", torch.bool: "BOOL"}


class RecordedExperts:
    """LazyExperts whose experts report their weighted hidden and output to the dump."""

    def __init__(self, inner, dump):
        self.inner, self.dump = inner, dump

    def __len__(self):
        return len(self.inner)

    def __getitem__(self, i):
        expert = self.inner[i]
        expert.w2.register_forward_hook(lambda mod, args, out: self.dump.expert(i, args[0], out))
        return expert


class Dump:
    """Records of one single-sequence forward: `layer` is the recorded layer the forward is in, `site`
    its mHC site, `scope` the module whose internals the patched torch functions record."""

    def __init__(self, ref, layers):
        self.ref, self.layers, self.records = ref, set(layers), {}
        self.layer = self.site = self.scope = self.topk_input = None
        M = ref.M
        self.patch(M, "sparse_attn", self.sparse_attn)
        self.patch(M, "hc_split_sinkhorn", self.hc_split_sinkhorn)
        self.patch(torch, "einsum", self.einsum)
        self.patch(torch, "sigmoid", self.sigmoid)
        self.patch(M.F, "softplus", self.softplus)
        self.patch(torch.Tensor, "topk", self.topk)
        build = ref.build_block

        def build_block(i, variant, release_dtypes=False):
            block = build(i, variant, release_dtypes)
            if i in self.layers:
                self.attach(block, i)
            return block

        ref.build_block = build_block

    def patch(self, owner, name, wrapper):
        inner = getattr(owner, name)
        setattr(owner, name, lambda *args, **kwargs: wrapper(inner, *args, **kwargs))

    def put(self, name, tensor, batch=True):
        if self.layer is None or tensor is None:
            return
        key = f"L{self.layer}.{name}"
        assert key not in self.records, f"{key} recorded twice"
        if batch:
            assert tensor.size(0) == 1, f"{key}: one sequence a dump"
            tensor = tensor[0]
        self.records[key] = tensor.detach().clone()

    # -- the release's functions, recording inside a recorded layer --

    def sparse_attn(self, inner, q, kv, attn_sink, topk_idxs, softmax_scale):
        o = inner(q, kv, attn_sink, topk_idxs, softmax_scale)
        self.put("attn.q", q)
        self.put("attn.o", o)
        return o

    def hc_split_sinkhorn(self, inner, mixes, *args, **kwargs):
        self.put(f"{self.site}.mix.dots", mixes)
        return inner(mixes, *args, **kwargs)

    def einsum(self, inner, equation, *operands):
        out = inner(equation, *operands)
        if self.layer is not None and equation == "bsgd,grd->bsgr":
            self.put("attn.o_in", operands[0])
            self.put("attn.wo_a", out)
        if self.scope == "indexer" and equation == "bshd,btd->bsht":
            self.put("index.q", operands[0])
            self.put("index.k", operands[1])
        return out

    def sigmoid(self, inner, x):
        out = inner(x)
        if self.scope == "engram":
            self.put("engram.gate", out)
        return out

    def softplus(self, inner, x, *args, **kwargs):
        if self.scope == "gate":
            self.put("ffn.route.logits", x, batch=False)
        return inner(x, *args, **kwargs)

    def topk(self, inner, tensor, *args, **kwargs):
        if self.scope == "gate":
            self.put("ffn.route.keys", tensor, batch=False)
        if self.scope == "indexer":
            self.topk_input = tensor  # the selection's is the indexer's last
        return inner(tensor, *args, **kwargs)

    def expert(self, i, hidden, out):
        rows, rank = torch.where(self.route == i)
        self.expert_hidden[rows, rank] = hidden
        self.expert_out[rows, rank] = out

    # -- hooks on one block --

    def record(self, module, name, batch=True):
        module.register_forward_hook(lambda mod, args, out: self.put(name, out, batch))

    def scoped(self, module, scope, done):
        def enter(mod, args):
            self.scope = scope if self.layer is not None else None

        def leave(mod, args, out):
            if self.scope == scope:
                done(args, out)
            self.scope = None

        module.register_forward_pre_hook(enter)
        module.register_forward_hook(leave)

    def attach(self, block, i):
        forward, hc_mixes, hc_pre, hc_post = block.forward, block.hc_mixes, block.hc_pre, block.hc_post
        attn, ffn = block.attn, block.ffn

        def block_forward(x, start_pos, pre_mix, image_mask, *attn_args):
            self.layer, self.sites = i, iter(("attn", "ffn"))
            self.put("in.streams", x)
            self.put("in.pre", pre_mix)
            out, pre = forward(x, start_pos, pre_mix, image_mask, *attn_args)
            self.put("out.streams", out)
            self.put("out.pre", pre)
            self.layer = None
            return out, pre

        def mixes(x, hc_fn, hc_scale, hc_base):
            self.site = next(self.sites)
            pre, post, comb = hc_mixes(x, hc_fn, hc_scale, hc_base)
            self.put(f"{self.site}.mix.pre", pre)
            self.put(f"{self.site}.mix.post", post)
            self.put(f"{self.site}.mix.comb", comb)
            return pre, post, comb

        def collapse(x, pre_mix):
            y = hc_pre(x, pre_mix)
            self.put(f"{self.site}.x", y)
            return y

        def expand(x, residual, post, comb):
            self.put(f"{self.site}.y", x)
            y = hc_post(x, residual, post, comb)
            if self.site == "attn":
                self.put("attn.out.streams", y)
            return y

        block.forward, block.hc_mixes, block.hc_pre, block.hc_post = block_forward, mixes, collapse, expand
        self.record(block.attn_norm, "attn.xn")
        self.record(block.ffn_norm, "ffn.xn")
        self.attach_attn(attn)
        self.attach_ffn(ffn)
        if block.engram is not None:
            self.attach_engram(block.engram, i)

    def attach_attn(self, attn):
        window_kv, compress_kv = attn._window_kv, attn._compress_kv

        def window(x, freqs_cis, start_pos):
            kv, idxs = window_kv(x, freqs_cis, start_pos)
            self.put("attn.window_kv", kv)
            self.put("attn.window_idxs", idxs)
            return kv, idxs

        def compressed(x, qr, start_pos, offset):
            kv, idxs = compress_kv(x, qr, start_pos, offset)
            self.put("attn.compress_kv", kv)
            self.put("attn.compress_idxs", idxs)
            return kv, idxs

        attn._window_kv, attn._compress_kv = window, compressed
        self.record(attn.wq_a, "attn.q_a")
        self.record(attn.q_norm, "attn.qr")
        self.record(attn.wq_b, "attn.q_b")
        self.record(attn.wkv, "attn.kv_raw")
        self.record(attn.kv_norm, "attn.kv_normed")
        if attn.compressor is not None:
            self.record(attn.compressor.wkv, "compress.kv")
            if attn.compressor.compress_ratio > 1:
                self.record(attn.compressor.wgate, "compress.score")
            self.record(attn.compressor, "compress.latent")
        if attn.indexer is not None:
            self.attach_indexer(attn.indexer)

    def attach_indexer(self, indexer):
        def done(args, idxs):
            self.put("index.idxs", idxs)
            self.put("index.scores", self.topk_input)
            if indexer.is_candidate_source:
                self.put("index.candidates", self.ref.M.shared_attn.candidates)
            self.topk_input = None

        self.scoped(indexer, "indexer", done)
        self.record(indexer.wq_b, "index.q_b")
        self.record(indexer.weights_proj, "index.weights_proj")
        if indexer.owns_k:
            self.record(indexer.wk, "index.wk")
            self.record(indexer.k_norm, "index.k_normed")

    def attach_ffn(self, ffn):
        args = self.ref.args

        def routed(gate_args, out):
            weights, experts = out
            self.put("ffn.route.weights", weights, batch=False)
            self.put("ffn.route.experts", experts, batch=False)
            self.route = experts
            self.expert_hidden = torch.zeros(*experts.shape, args.moe_inter_dim, dtype=torch.bfloat16)
            self.expert_out = torch.zeros(*experts.shape, args.dim, dtype=torch.bfloat16)

        def summed(mod, moe_args, out):
            self.put("ffn.expert_hidden", self.expert_hidden, batch=False)
            self.put("ffn.expert_out", self.expert_out, batch=False)

        def shared(mod, w2_args, out):
            self.put("ffn.shared.hidden", w2_args[0], batch=False)
            self.put("ffn.shared.y", out, batch=False)

        self.scoped(ffn.gate, "gate", routed)
        ffn.experts = RecordedExperts(ffn.experts, self)
        ffn.register_forward_hook(summed)
        ffn.shared_experts.w2.register_forward_hook(shared)

    def attach_engram(self, engram, i):
        # Engram runs before its block's forward (Transformer.forward), so it sets the layer itself.
        def enter(mod, args):
            self.layer, self.scope = i, "engram"
            self.put("engram.in.streams", args[0])
            self.put("engram.rows", args[1])

        def leave(mod, args, out):
            self.layer = self.scope = None

        engram.register_forward_pre_hook(enter)
        engram.register_forward_hook(leave)
        self.record(engram.embed, "engram.x")
        self.record(engram.wkv, "engram.kv")


def save(path, tensors, metadata):
    """A .safetensors file of `tensors` (by name) with string `metadata`."""
    header, blobs, at = {"__metadata__": metadata}, [], 0
    for name in sorted(tensors):
        t = tensors[name].contiguous()
        assert 1 <= t.dim() <= 4, f"{name}: rank {t.dim()}"
        data = (t.view(torch.int16) if t.dtype == torch.bfloat16 else t).numpy().tobytes()
        header[name] = {"dtype": DTYPES[t.dtype], "shape": list(t.shape), "data_offsets": [at, at + len(data)]}
        blobs.append(data)
        at += len(data)
    text = json.dumps(header).encode()
    text += b" " * (-len(text) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(text)))
        f.write(text)
        for blob in blobs:
            f.write(blob)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True, help="the release's directory")
    ap.add_argument("--out", required=True)
    ap.add_argument("--layers", required=True, type=lambda s: [int(x) for x in s.split(",")])
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--ids", type=lambda s: [int(x) for x in s.split(",")], help="token ids, BOS included")
    source.add_argument("--text", help="a UTF-8 file: BOS, then its first --tokens - 1 tokens")
    ap.add_argument("--tokens", type=int, help="with --text: the sequence's length")
    ap.add_argument("--bfp8", default="fp8", help="classes held as BFP8 (dsv41_ref.py's names; none: as released)")
    ap.add_argument("--bfp4", default="experts")
    ap.add_argument("--act", default="srcb", choices=R.ACT_MODES)
    ap.add_argument("--token-map", default=R.TOKEN_MAP)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--cache-gb", type=float, default=16)
    args = ap.parse_args()
    if (args.text is None) != (args.tokens is None):
        ap.error("--tokens goes with --text")
    torch.set_num_threads(args.threads)

    ids = args.ids
    if args.text:
        tok = Tokenizer(os.path.join(args.ckpt, "tokenizer.json"))
        ids = [BOS] + tok.encode(open(args.text, encoding="utf-8").read())[: args.tokens - 1]
        if len(ids) != args.tokens:
            ap.error(f"{args.text} has {len(ids) - 1} tokens, fewer than --tokens - 1")

    ref = R.Ref(args.ckpt, max_seq_len=max(256, len(ids)), max_batch=1, cache_gb=args.cache_gb,
                n_layers=max(args.layers) + 1, workers=args.threads, token_map=args.token_map)
    ref.log = lambda line: print(line, file=sys.stderr, flush=True)
    if min(args.layers) < 0 or max(args.layers) >= ref.args.n_layers:
        ap.error(f"--layers are 0 to {ref.args.n_layers - 1}")
    variant = R.Variant("dump", R.parse_classes(args.bfp8), R.parse_classes(args.bfp4), args.act)
    dump = Dump(ref, args.layers)
    stream = R.Stream(ref, variant)
    stream.ids = torch.tensor([ids])
    ref.forward([stream], 0)
    records = dump.records
    records["tokens"] = torch.tensor(ids, dtype=torch.int32)
    if max(args.layers) == ref.args.n_layers - 1:
        records["final.x"] = stream.x[0]
        records["final.logits"] = ref.logits(stream, stream.x)[0]
    present = {R.tensor_class(n) for n in ref.ckpt.map
               if n == "embed.weight" or any(n.startswith(f"layers.{i}.") for i in ref.run_layers)}
    ok, _ = ref.weights.patch_report([variant], present)
    metadata = {"checkpoint": os.path.basename(os.path.normpath(args.ckpt)), "variant": json.dumps(variant.spec()),
                "layers": ",".join(map(str, args.layers)), "torch": torch.__version__}
    save(args.out, records, metadata)
    for name in sorted(records):
        t = records[name]
        print(f"{name} {DTYPES[t.dtype]} {list(t.shape)}")
    print(f"{len(records)} records of {len(ids)} positions to {args.out}; patch check {'ok' if ok else 'FAILED'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

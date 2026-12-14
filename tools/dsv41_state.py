#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The first token's reference: one prefill on the CPU reference (tools/dsv41_ref.py), the state it leaves at its
end, and one decode step on that state under each format set.

    dsv41_state.py --ckpt DIR --text FILE --tokens N --dir STATE_DIR [--sets R1,R1s --summary NAME]
                   [--layers L] [--threads T] [--cache-gb G] [--blocks] [--keep-rows | --cut SOURCE_DIR]
    dsv41_state.py --ckpt DIR --text FILE --tokens N --dir STATE_DIR --continue ROWS --against SOURCE_DIR
                   [--check ROWS | --tail FIRST[,FIRST...] --tail-layer LAYER] [--sets R2r,R0] [--threads T]
                   [--cache-gb G]
    dsv41_state.py --ckpt DIR --text FILE --tokens M --dir STATE_DIR --past OTHER_STATE_DIR --past-set R2r
                   [--sets R0,R2,R2r] [--threads T] [--cache-gb G]

Prefill: BOS and the text's first N - 1 tokens through the layers as the release ships them (R0), a layer at a time.
After each layer STATE_DIR/prefill/L<layer>.safetensors holds what the layer leaves and STATE_DIR/prefill/h.pt the
streams behind it, so a run that was killed resumes at the first layer without its file. With --blocks its attention
runs as the kernel's port, a block of 64 keys at a time (dsv41_ref.sparse_attn_blocks): linear in N, where the usual
form scores every key of every row (32K tokens: 312 to 487 s a layer; the same arithmetic up to FP32 summation
order), and its index scores a chunk of rows at a time (dsv41_ref.indexer_rows), where the release holds every row's
scores of every key and head at once: without --blocks a prefill's memory grows as N squared (123 GiB of index
scores at 32K tokens, 1.07 TiB at 95K), so run a long one with it and under a memory limit that ends only the run.

    cache.<buffer>     the block's buffers as the release holds them, a user's rows: attn.window_kv_cache [128, 512]
                       (slot = position mod 128), attn.compress_kv_cache [entries, 512], attn.indexer.k_cache
                       [entries, 128], attn.compressor.kv_state and .score_state [ratio, 512]
    raw.window, raw.entries, raw.keys
                       the same rows before the release's cache format: kv after its norm and RoPE, the entry after
                       its norm and RoPE, the index key after its norm and RoPE
    route.keys         the router's selection keys (scores plus bias) of every position [N, 384]

States cut from one prefill. The model is causal, so a prefill of N positions holds the state of every shorter
prefix of its text but for the window's rows, of which a layer keeps the last 128. With --keep-rows the prefill also
writes every position's (rows.window, rows.raw.window) and its tokens (rows.tokens), and the run ends there: a
source of cuts, no decode step. With --cut SOURCE_DIR no prefill runs: STATE_DIR/prefill is SOURCE_DIR's records cut
to their first --tokens positions (the same text; an even count, where a ratio-2 compressor pends nothing), and the
decode step runs on it as on any state. A cut is the long prefill's state at that length, not a prefill's of that
length byte for byte: the layers before the first indexer are (3,000 cut at 2,000: layers 0 and 1), and from there a
row's top 512 drops one of two equal scores by the tensor's length (torch.topk; 761 of 2,000 rows at layer 2) and
a float32 product rounds by the batch's shape (one row at layer 2, 1.6e-5 of rms 11, once the ties are taken by
index), which the later layers carry on.

Decode: the text's next token at position N, once a format set, each on the prefill's caches:

    R0   the release as shipped
    R1e  the routed experts as BFP4, everything else as shipped
    R1   every device weight format: BFP4 experts, the one-phase BFP8 classes packed to 5 bits
    R1s  R1 with the index's scoring path in the device's formats: the index q and the index keys BFP4 a 16 (the
         weights already are R1's); what the scan's formats cost the selection
    R1q  R1s's index q alone (the keys as the release holds them)
    R1k  R1s's index keys alone (the index q as the release quantizes it)
    R1k2 R1k with the keys packed by the converter's rule (the better of a section's two exponents by squared
         error, saturating), not the device's activation pack
    R1s2 R1k2 with the index q in the device's BFP4
    R2   R1 with the caches in the device's formats, from the raw rows: window rows BFP8 a 16 as one LoFi phase
         multiplies them (7 bits stored, 5 used), entries and index keys BFP4 a 16, the pending pair BFP8; the rows
         the step itself adds go the same way
    R2r  R2 with the window rows rounded to those 5 bits at the pack, each value's own 5 significant bits: the
         device's entry's pack (src/decode/dsv41_fw.cpp, window_round_quad), so the set whose caches are the device's bits
    R2s  R2 with the window rows as stored, all 7 bits multiplied: not a device's arithmetic, the truncation's share
    R2rp R2r with the indexer's weights_proj as shipped, R2re R2r with Engram's wkv as shipped: a study's sets, run
         when named, each pricing one class's BFP8 against R2r

STATE_DIR/decode-<set>.safetensors holds the step's records a layer (tools/dsv41_dump.py's names) with final.x and
final.logits; STATE_DIR/summary.json the KLs between the sets, each argmax, the window rows' loss as stored (7 bits)
and as one LoFi phase multiplies them (5 bits), how often the router's keys with their 6 low bits dropped choose
other experts than the exact top 6, and, with R1 and any of R1s, R1q, R1k, R1k2 and R1s2, a layer's selection under that set's
scoring formats against R1's: the entries kept, and the share of R1's attention on the entries missed.

These are one-step KLs on the release's caches: they understate what a device accumulates over a prefill and a
conversation in its own formats.

A continuation past a state. With --continue ROWS neither phase runs: the state at STATE_DIR (its N positions the
release's own) is continued over the text's next ROWS tokens, teacher-forced, under each format set, so the caches
up to N are the release's and only the rows past it are the set's: what a device's loop accumulates from a prefix
it was handed. Past a start the release takes one row a call; the rows run as one chunk through its attention ported
to many rows (dsv41_ref.chunk_ports: each row sees what its own call would). --check runs the first rows again by
the release's own calls and holds the ports to them three ways (CALLS): a row a call the ports give the calls' bits
or the run fails; a layer alone on the calls' inputs is apart by that layer's batch shape; the chunk is apart by
what the layers make of it, which is the release's own spread between any two batch shapes (its prefill's rows and
its decode steps differ as much: at 13K about 5e-4 nats a row and most rows' index selections, since a value moved
across a rounding edge moves an FP4 score by a grid step). A member a compressor leaves waiting for its pair is
held as a restored one is (BFP8 in a device set), so the rows are a decode step, its state stored and restored, and
the next. Engram's rows are the release's as shipped and its projection the set's weight format on the release's
activation. Row k is the token at position N + k and predicts the text's token at N + k + 1: row N + k of
SOURCE_DIR's prefill (the release's own, its h.pt), which the scores are against.

    STATE_DIR/cont-<set>.safetensors
                       tokens [ROWS + 1] (the rows' and the text's next), final.x [ROWS, dim] (the head's input:
                       dsv41_ref.Ref.logits remakes the logits), and what the chunk added to the caches a layer:
                       L<i>.raw.window [ROWS, 512], a source's L<i>.raw.entries and L<i>.raw.keys (the rows before
                       their cache format, as a state's raw.*: with the state's, a state at any even position up to
                       N + ROWS), an index layer's L<i>.selected [ROWS, 512] (entries of its source, -1 none),
                       a drafter's target layer's L<i>.main_hidden [ROWS, dim] (the means over the streams of the
                       layer's input: what the drafter's ring rows of those positions are made from)
    STATE_DIR/cont.json
                       summary.<set>: mean and 99th percentile KL(release || set), the rows whose top token is the
                       release's, the text's mean NLL under each; scores: the same a row; check.<set>: each way's
                       KL(calls || rows), tops apart and final x, and by layer its streams and selections apart;
                       decode_row.<set>: row 0 against the state's decode step

A truncated tail. With --continue, --tail FIRST[,FIRST...] and --tail-layer LAYER add an arm R0t<FIRST> each: R0 on
the same chunk, but from LAYER on the rows from chunk row FIRST (a band) see no window row older than the band's
first, as if no older row had reached those layers: a prefill that runs every row through the layers before LAYER
and only its last rows through the rest, and the rows continued past it. LAYER is past the last compressor, so the
entries and index keys every layer reads are made of every row either way; an arm's rows before its band are the
release's and nothing from LAYER on in the band sees them. Put the prompt's end inside the chunk: the rows before
it from FIRST are the band, the rows past it the reply. An arm leaves its cont-R0t<FIRST>.safetensors as a set does;
cont.json's tail names the arms and scores.R0_chunk holds a row's top, NLL and KL(the chunk's R0 || stream) for
every other stream, so an arm is held to rows of its own batch shape; no --check (the release's calls see the ring).
A band may narrow going up, FIRST+FIRST2@LAYER2: from LAYER2 on its rows are those from FIRST2 (the arm
R0t<FIRST>+<FIRST2>@<LAYER2>), a prefill whose upper layers run fewer rows.

A state past a continuation. With --past OTHER_STATE_DIR and --past-set SET no prefill runs: STATE_DIR/prefill is
the other state's records and the rows SET's continuation added past it, to --tokens positions (even, within the
continuation), and the decode step runs on it as on any state. It is the state a user holds who was handed the
other state and ran SET's formats from there: a device set restores the continuation's caches bit for bit (its raw
rows are the continuation's), and the release's caches hold the added rows in the release's format of them. The
router's keys stay the other state's rows.
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
from safetensors import safe_open

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dsv41_ref as R  # noqa: E402
from dsv41_dump import BOS, Dump, save  # noqa: E402
from dsv41_tok import Tokenizer  # noqa: E402

WINDOW_BITS = 7
RAW_CACHE = {"window": "attn.window_kv_cache", "entries": "attn.compress_kv_cache", "keys": "attn.indexer.k_cache"}
PENDING = ("attn.compressor.kv_state", "attn.compressor.score_state")


def caches_as(window):
    """Every cache in the device's formats, the window rows as one LoFi phase multiplies a 7-bit pack
    ("multiplied"), packed to that phase's 5 bits as the device's entry is ("rounded"), or the 7-bit pack itself
    ("stored")."""
    return {"window": window, "entries": "bfp4", "keys": "bfp4", "pending": "bfp8"}


# What a format set holds in the device's formats, and how: a cache kind (RAW_CACHE's), the compressor's pending
# pair, the index q. The rest is as the release.
DEVICE = {"R0": {}, "R1e": {}, "R1": {}, "R1s": {"keys": "bfp4", "index_q": "bfp4"},
          "R1q": {"index_q": "bfp4"}, "R1k": {"keys": "bfp4"}, "R1k2": {"keys": "bfp4_converter"},
          "R1s2": {"keys": "bfp4_converter", "index_q": "bfp4"},
          "R2": caches_as("multiplied"), "R2r": caches_as("rounded"), "R2s": caches_as("stored")}
# A study's set: R2r with one class of weights as shipped, which prices that class's device format (R2rp the indexer's
# weights_proj, R2re Engram's wkv). Run when named; not among the default sets.
STUDIES = {"R2rp": "weights_proj", "R2re": "engram_wkv"}
DEFAULT_SETS = list(DEVICE)
DEVICE.update({name: caches_as("rounded") for name in STUDIES})
# The sets whose selections are compared with R1's.
SCORING = ["R1s", "R1q", "R1k", "R1k2", "R1s2"]
# The KLs reported, each (the set, its reference).
PAIRS = [("R1e", "R0"), ("R1", "R0"), ("R1s", "R1"), ("R2", "R1"), ("R2", "R0"), ("R2r", "R1"), ("R2r", "R0"),
         ("R2s", "R1"), ("R2", "R2s"), ("R2r", "R2")]


def device_rows(raw, how):
    """Rows `raw` in the device's format `how`."""
    if how == "bfp4":
        return R.bfp4_act(raw)
    if how == "bfp4_converter":
        return R.bfp_qdq(raw.float(), R.FORMAT_BITS["bfp4"])
    if how == "rounded":
        return R.bfp_qdq(raw.float(), WINDOW_BITS, R.FORMAT_SIGNIFICANT["bfp8l"])
    stored = R.bfp_qdq(raw.float(), WINDOW_BITS)
    return {"multiplied": R.lofi(stored), "stored": stored}[how]


class Caches:
    """The release's cache quantizers (model.act_quant on the window's rows, model.fp4_act_quant on entries, index
    keys and the index q), recording what each is given and, where `device` (a DEVICE entry) names its kind,
    writing the device's format in its place."""

    def __init__(self, ref):
        self.device, self.raw, self.keep, self.released = {}, {}, (), {}
        model = ref.M
        act, fp4 = model.act_quant, model.fp4_act_quant

        def act_quant(x, block_size=128, scale_fmt=None, scale_dtype=torch.float32, inplace=False):
            if not (inplace and x.dim() == 3):  # the window's rows are the only 3-D in-place call
                return act(x, block_size, scale_fmt, scale_dtype, inplace)
            return self.cache("window", x, lambda: act(x, block_size, scale_fmt, scale_dtype, True))

        def fp4_act_quant(x, block_size=32, inplace=False, scale_dtype=R.E8M0):
            name = "index_q" if x.dim() == 4 else "entries" if block_size == 16 else "keys"
            return self.cache(name, x, lambda: fp4(x, block_size, inplace, scale_dtype))

        model.act_quant, model.fp4_act_quant = act_quant, fp4_act_quant

    def cache(self, name, x, release):
        assert name not in self.raw, f"{name} quantized twice in a layer"
        self.raw[name] = x.detach().clone()
        if name in self.device:
            x.copy_(device_rows(x, self.device[name]))
            return x
        out = release()
        if name in self.keep:
            self.released[name] = out.detach().clone()
        return out


def shares(q, kv, attn_sink, idxs, softmax_scale):
    """Each listed key's share of every head's attention, a row of q [rows, heads, d] over its keys idxs [rows, k]
    of kv (-1: none), as [rows, heads, k]: the sink in the denominator, as sparse_attn."""
    idxs = idxs.long()
    scores = torch.einsum("rhd,rkd->rhk", q.float(), kv.float()[idxs.clamp_min(0)]) * softmax_scale
    scores = scores.masked_fill((idxs < 0)[:, None], -math.inf)
    top = scores.amax(-1, keepdim=True)
    p = torch.exp(scores - top)
    return p / (p.sum(-1, keepdim=True) + torch.exp(attn_sink.float()[:, None] - top))


class Selections:
    """The release's sparse_attn, recording into `rows` (by layer) what a decode step selects past its window."""

    def __init__(self, ref):
        self.rows = self.layer = None
        model, inner, window = ref.M, ref.M.sparse_attn, ref.args.window_size

        def sparse_attn(q, kv, attn_sink, topk_idxs, softmax_scale):
            if self.rows is not None and topk_idxs.size(-1) > window:
                p = shares(q[0], kv[0], attn_sink, topk_idxs[0], softmax_scale)
                self.rows[self.layer] = topk_idxs[0, 0, window:].long() - window, p[0, :, window:]
            return inner(q, kv, attn_sink, topk_idxs, softmax_scale)

        model.sparse_attn = sparse_attn


def selection_loss(release, device, index_layers):
    """By layer, the device's selection against the release's: the release's entries the device also selects, and
    the release's attention (the mean over heads, and the worst head's) on the entries it misses."""
    lines = []
    for layer in sorted(release):
        entries, p = release[layer]
        valid = entries >= 0
        missed = valid & ~torch.isin(entries, device[layer][0])
        lines.append({"layer": layer, "index_layer": layer in index_layers, "selected": int(valid.sum()),
                      "kept": int((valid & ~missed).sum()),
                      "attention_selected": float(p[:, valid].sum(-1).mean()),
                      "attention_missed": float(p[:, missed].sum(-1).mean()),
                      "attention_missed_worst_head": float(p[:, missed].sum(-1).max())})
    return lines


class GateKeys:
    """The tensor a block's router takes its top-k of: the selection keys of every position."""

    def __init__(self):
        self.inside, self.keys = False, None
        topk = torch.Tensor.topk

        def recorded(tensor, *args, **kwargs):
            if self.inside:
                self.keys = tensor.detach().float().clone()
            return topk(tensor, *args, **kwargs)

        torch.Tensor.topk = recorded

    def attach(self, block):
        block.ffn.gate.register_forward_pre_hook(lambda mod, args: setattr(self, "inside", True))
        block.ffn.gate.register_forward_hook(lambda mod, args, out: setattr(self, "inside", False))


def ring(rows, positions, window):
    """The last `window` of `positions` rows as the window's cache orders them: slot = position mod window."""
    out = torch.zeros(window, rows.size(-1), dtype=rows.dtype)
    for p in range(max(0, positions - window), positions):
        out[p % window] = rows[p]
    return out


def block_buffers(block):
    """A block's caches: its attention's buffers but the RoPE table."""
    return {name: buffer for name, buffer in block.named_buffers()
            if name.startswith("attn.") and not name.endswith("freqs_cis")}


def prefill(ref, caches, ids, directory, keep_rows, log):
    """Phase 1. Returns nothing: the files are the result. With `keep_rows` a layer's file also holds every
    position's window rows and the tokens, what a cut needs (cut_records)."""
    os.makedirs(directory, exist_ok=True)
    n, window = len(ids), ref.args.window_size
    gate = GateKeys()
    build = ref.build_block

    def build_block(i, variant, release_dtypes=False):
        block = build(i, variant, release_dtypes)
        gate.attach(block)
        return block

    ref.build_block = build_block
    stream = R.Stream(ref, R.Variant("R0"))
    stream.ids = torch.tensor([ids])
    ref.embed_streams([stream], 0)
    first = 0
    resume = os.path.join(directory, "h.pt")
    if os.path.exists(resume):
        saved = torch.load(resume)
        assert saved["ids"] == ids, "the prefill files are another prompt's"
        stream.h, stream.pre, first = saved["h"], saved["pre"], saved["layer"] + 1
        vars(stream.shared).update(saved["shared"])  # what the sources behind handed down the stack
        log(f"prefill resumes at layer {first}")
    caches.keep = ("window",) if keep_rows else ()
    for i in range(first, len(ref.run_layers)):
        t0 = time.time()
        caches.raw, caches.released = {}, {}
        ref.run_layer(stream, i, 0)
        records = {"route.keys": gate.keys}
        if keep_rows:
            records.update({"rows.window": caches.released["window"][0], "rows.raw.window": caches.raw["window"][0],
                            "rows.tokens": torch.tensor(ids, dtype=torch.int32)})
        for name, buffer in block_buffers(stream.blocks[i]).items():
            rows = buffer[0]
            if name in (RAW_CACHE["entries"], RAW_CACHE["keys"]):
                rows = rows[: n // stream.blocks[i].attn.compress_ratio]
            records["cache." + name] = rows.clone()
        for name in RAW_CACHE.keys() & caches.raw.keys():
            raw = caches.raw[name]
            records["raw." + name] = ring(raw[0], n, window) if name == "window" else raw[0]
        path = os.path.join(directory, f"L{i}.safetensors")
        save(path + ".tmp", records, {"layer": str(i), "positions": str(n)})
        os.replace(path + ".tmp", path)
        torch.save({"ids": ids, "layer": i, "h": stream.h, "pre": stream.pre, "shared": vars(stream.shared)},
                   resume + ".tmp")
        os.replace(resume + ".tmp", resume)
        stream.blocks[i] = None  # its caches are in the file
        log(f"prefill layer {i}: {time.time() - t0:.1f} s, rss anon/file {R.rss_gb()}")
    ref.build_block = build
    caches.keep = ()


def load(path):
    """A .safetensors file written by dsv41_dump.save, as tensors by name."""
    with safe_open(path, framework="pt", device="cpu") as f:
        return {name: f.get_tensor(name) for name in f.keys()}


def cut_records(records, ids, ratio, window):
    """A layer's prefill records of the first len(ids) positions, from a longer prefill's with every position's
    window rows (--keep-rows): the caches' and the router's rows are those positions' own, the window's rings the
    last `window` of them, and a compressor's pending pair is as built, nothing pending at an even count."""
    n = len(ids)
    if n % 2:
        raise ValueError(f"a cut at {n} positions: an odd count's pending pair is not in the source")
    if "rows.tokens" not in records:
        raise ValueError("the source's prefill was not run with --keep-rows")
    if records["rows.tokens"][:n].tolist() != ids:
        raise ValueError(f"the source's prefill does not begin with these {n} tokens")
    out = {"route.keys": records["route.keys"][:n],
           "cache." + RAW_CACHE["window"]: ring(records["rows.window"], n, window),
           "raw.window": ring(records["rows.raw.window"], n, window)}
    for kind in ("entries", "keys"):
        for name in ("cache." + RAW_CACHE[kind], "raw." + kind):
            if name in records:
                out[name] = records[name][: n // ratio]
    out.update(empty_pending(records))
    return out


def empty_pending(records):
    """A layer's pending pair as built, nothing pending: an even count's."""
    return {"cache." + name: torch.full_like(records["cache." + name], empty)
            for name, empty in zip(PENDING, (0.0, -math.inf)) if "cache." + name in records}


def release_cache(model, kind, rows):
    """Rows before a cache format in the release's format of their kind, as its attention writes them."""
    rows = rows.clone()
    if kind == "window":
        return R.act_quant(rows, model.fp8_block_size, model.scale_fmt, model.scale_dtype, True)
    block, scale = {"entries": (16, R.E4M3), "keys": (model.fp4_block_size, R.E8M0)}[kind]
    return R.fp4_act_quant(rows, block, True, scale)


def past_ring(held, added, n, m, window):
    """The window's ring at m positions: a state's at n with the rows added past it in their slots."""
    out = held.clone()
    for p in range(max(n, m - window), m):
        out[p % window] = added[p - n]
    return out


def past_records(model, records, added, n, m, ratio, window):
    """A layer's prefill records at m positions from a state's at n and the rows its continuation added past it
    (`added` by kind, before their cache format): the raw rows joined, and each cache's added rows in the release's
    format of them, so a set restores the continued state as the continuation held it. The router's keys stay the
    state's n rows: a continuation keeps none."""
    out = {"route.keys": records["route.keys"], **empty_pending(records)}
    for kind, more in added.items():
        cache = "cache." + RAW_CACHE[kind]
        if kind == "window":
            out["raw.window"] = past_ring(records["raw.window"], more, n, m, window)
            out[cache] = past_ring(records[cache], release_cache(model, kind, more[: m - n]), n, m, window)
            continue
        more = more[: m // ratio - n // ratio]
        out["raw." + kind] = torch.cat([records["raw." + kind], more])
        out[cache] = torch.cat([records[cache], release_cache(model, kind, more).to(records[cache].dtype)])
    return out


def past(ref, state, name, ids, directory, log):
    """In place of phase 1: `directory`'s prefill files at len(ids) positions (even) from the state at `state` and
    the rows set `name`'s continuation added past it (its cont-<name>.safetensors)."""
    with safe_open(os.path.join(state, f"cont-{name}.safetensors"), framework="pt") as f:
        n, added = int(f.metadata()["position"]), {key: f.get_tensor(key) for key in f.keys()}
    with safe_open(os.path.join(state, f"decode-{name}.safetensors"), framework="pt") as f:
        tokens = f.get_tensor("tokens")[:n].tolist() + added["tokens"].tolist()
    m = len(ids)
    if m % 2 or m <= n or tokens[:m] != ids:
        raise ValueError(f"{state}'s continuation from {n} positions does not hold these {m} tokens, an even count")
    os.makedirs(directory, exist_ok=True)
    for i in ref.run_layers:
        rows = {kind: added[f"L{i}.raw.{kind}"] for kind in RAW_CACHE if f"L{i}.raw.{kind}" in added}
        records = past_records(ref.M, load(os.path.join(state, "prefill", f"L{i}.safetensors")), rows, n, m,
                               ref.args.compress_ratios[i], ref.args.window_size)
        save(os.path.join(directory, f"L{i}.safetensors"), records, {"layer": str(i), "positions": str(m)})
    log(f"continued from {n} to {m} positions by {state}'s {name} rows")


def cut(ref, source, ids, directory, log):
    """In place of phase 1: `directory`'s prefill files from the longer prefill under `source`."""
    os.makedirs(directory, exist_ok=True)
    for i in ref.run_layers:
        records = cut_records(load(os.path.join(source, "prefill", f"L{i}.safetensors")), ids,
                              ref.args.compress_ratios[i], ref.args.window_size)
        save(os.path.join(directory, f"L{i}.safetensors"), records, {"layer": str(i), "positions": str(len(ids))})
    log(f"cut at {len(ids)} positions from {source}")


def pending_rows(rows, device):
    """A pending pair's rows as `device` (a DEVICE entry) holds them between two steps: from BFP8, or as the
    release's, FP32 as computed."""
    if "pending" not in device:
        return rows
    return R.bfp_qdq(rows.float(), WINDOW_BITS)


def device_caches(records, device):
    """A layer's caches that `device` (a DEVICE entry) names, in the device's formats from their raw rows; the
    pending pair's filled slots from BFP8."""
    out = {RAW_CACHE[name]: device_rows(records["raw." + name], device[name])
           for name in RAW_CACHE if name in device and "raw." + name in records}
    for name in PENDING:
        if "pending" in device and "cache." + name in records:
            state = records["cache." + name].float()
            filled = torch.isfinite(state).all(-1)
            state[filled] = pending_rows(state[filled], device)
            out[name] = state
    return out


def restore(block, records, device):
    """A fresh block's buffers from a layer's prefill file."""
    formatted = device_caches(records, device)
    for name, buffer in block_buffers(block).items():
        rows = formatted.get(name, records["cache." + name])
        buffer[0, : rows.size(0)] = rows.to(buffer.dtype)


def set_variants(sets):
    """Each format set's weight formats."""
    weights = {"R0": {}, "R1e": dict(bfp4=["experts"])}
    for name, shipped in STUDIES.items():
        weights[name] = dict(bfp8l=[c for c in R.ONE_PHASE if c != shipped], bfp4=["experts"])
    one_phase = dict(bfp8l=R.ONE_PHASE, bfp4=["experts"])
    return {name: R.Variant(name, **weights.get(name, one_phase)) for name in sets}


def cut_stream(ref, variant, ids, tokens):
    """A stream at a state's end: Engram's history behind it, `tokens` its next rows."""
    stream = R.Stream(ref, variant)
    stream.hash(torch.tensor([ids]), 0)
    stream.ids = torch.tensor([tokens])
    return stream


def cut_block(ref, stream, i, records, device):
    """Layer i's block of a stream at a state's end: its caches the state's in `device`'s formats, and a member its
    compressor leaves waiting for its group held as a restored one is (pending_rows), so that rows continued past
    the state are a decode step, its state stored and restored, and the next: what a device's loop does."""
    block = stream.blocks[i] = ref.build_block(i, stream.variant)
    restore(block, records, device)
    if block.attn.compressor is not None:
        block.attn.compressor.waits = lambda rows: pending_rows(rows, device)


def kl(p_logits, q_logits):
    """KL(p || q) in nats from logits, in double."""
    p, q = torch.log_softmax(p_logits.double(), -1), torch.log_softmax(q_logits.double(), -1)
    return float((p.exp() * (p - q)).sum())


def decode(ref, caches, selections, sets, ids, token, directory, log):
    """Phase 2: `token` at position len(ids) under each of the format sets `sets`. Returns each set's logits and
    what each selected past its window, by layer."""
    n, layers = len(ids), ref.run_layers
    variants = set_variants(sets)
    dump = Dump(ref, layers)
    streams, records = {}, {name: {} for name in variants}
    selected = {name: {} for name in variants}
    prefilled = [load(os.path.join(directory, "prefill", f"L{i}.safetensors")) for i in layers]
    for name, variant in variants.items():
        stream = streams[name] = cut_stream(ref, variant, ids, [token])
        for i in layers:
            cut_block(ref, stream, i, prefilled[i], DEVICE[name])
    ref.embed_streams(list(streams.values()), n)
    for i in layers:
        t0 = time.time()
        for name, stream in streams.items():
            caches.device, caches.raw, dump.records = DEVICE[name], {}, records[name]
            selections.rows, selections.layer = selected[name], i
            ref.run_layer(stream, i, n)
        caches.device, selections.rows = {}, None
        log(f"decode layer {i}: {time.time() - t0:.1f} s, rss anon/file {R.rss_gb()}")
    ref.finish(list(streams.values()))
    logits = {}
    for name, stream in streams.items():
        logits[name] = ref.logits(stream, stream.x)[0, 0]
        records[name]["final.x"] = stream.x[0]
        records[name]["final.logits"] = logits[name][None]
        records[name]["tokens"] = torch.tensor(ids + [token], dtype=torch.int32)
        metadata = {"variant": json.dumps(variants[name].spec()), "position": str(n), "torch": torch.__version__}
        save(os.path.join(directory, f"decode-{name}.safetensors"), records[name], metadata)
    ok, rows = ref.weights.patch_report(list(variants.values()))
    return logits, selected, ok, rows


def release_call(ref, stream, i, position):
    """Layer i of a stream's one row by the release's own decode call; the member it leaves waiting for its group is
    then held as cut_block says."""
    ref.run_layer(stream, i, position)
    compressor = stream.blocks[i].attn.compressor
    if compressor is None or compressor.compress_ratio == 1:
        return
    slot = position % compressor.compress_ratio
    if slot == compressor.compress_ratio - 1:
        return
    for state in (compressor.kv_state, compressor.score_state):
        state[0, slot] = compressor.waits(state[0, slot])


def ported_call(ref, stream, i, position):
    """Layer i of a stream's rows from `position` through the release's attention ported to many rows."""
    with R.chunk_ports(ref.M):
        ref.run_layer(stream, i, position)


def tail_window(first):
    """dsv41_ref.window_rows at a truncated tail's layer, for a chunk whose rows from `first` on are a band no older
    row reached the layer for: the band's rows see no window row before its first, marked -1 as the release marks a
    ring still filling; the rows before the band keep theirs."""

    def window_rows(self, x, freqs_cis, start_pos):
        source, idxs = R.window_rows(self, x, freqs_cis, start_pos)
        band = R.window_held(start_pos, self.window_size) + first
        idxs[:, first:] = torch.where(idxs[:, first:] < band, -1, idxs[:, first:])
        return source, idxs

    return window_rows


def tail_call(first):
    """ported_call at a truncated tail's layer (tail_window)."""

    def call(ref, stream, i, position):
        with R.chunk_ports(ref.M), R.patched(ref.M.Attention, _window_kv=tail_window(first)):
            ref.run_layer(stream, i, position)

    return call


def tail_steps(text):
    """An arm of --tail, FIRST[+FIRST@LAYER...]: the chunk row its band starts at from the tail's first layer (None)
    and from each LAYER it narrows at."""
    first, *later = text.split("+")
    return [(None, int(first))] + [(int(layer), int(row)) for row, layer in (step.split("@") for step in later)]


def tail_arms(ref, arms, layer, rows):
    """A truncated tail's arms by name, each its steps (layer, the chunk row its band starts at from that layer on).
    The tail's first layer is past the last compressor: an earlier one would leave entries no truncated prefill
    makes. A band only narrows going up: a row above the band at a layer was never at the layers over it."""
    last = max(ref.args.kv_source_layers)
    out = {}
    for arm in arms:
        steps = [(layer if at is None else at, first) for at, first in arm]
        layers, firsts = [at for at, _ in steps], [first for _, first in steps]
        if any(at not in ref.run_layers or at <= last for at in layers) or layers != sorted(set(layers)):
            raise ValueError(f"--tail's layers {layers}: rising layers of the run past the last compressor's ({last})")
        if any(not 0 <= first < rows for first in firsts) or firsts != sorted(firsts):
            raise ValueError(f"--tail {firsts}: a band starts at one of the chunk's {rows} rows and only narrows")
        out["R0t" + "+".join([str(firsts[0])] + [f"{first}@{at}" for at, first in steps[1:]])] = steps
    return out


def tail_first(steps, i):
    """The chunk row an arm's band starts at in layer i; None below the tail's first layer."""
    firsts = [first for at, first in steps if at <= i]
    return firsts[-1] if firsts else None


# How a check runs a chunk's first rows again, a row a call: by the release's own decode calls, what the chunk is
# held to, and through the ports, which must give the calls' bits (a port's arithmetic). A third way, "alone", runs
# each layer's rows as one chunk on the calls' inputs to that layer, so nothing accumulates: a layer's rows are then
# apart from the calls' by that layer's batch shape alone (FP32 summation order, and what the model's own
# quantizers make of a value it moves across a rounding edge), and a port that took the wrong row, pair or position
# for the rows past a chunk's first would stand out at its layer.
CALLS = {"calls": release_call, "ported": ported_call}
CHECKS = [*CALLS, "alone"]


def step_rows(ref, caches, stream, i, start, call):
    """Layer i of a stream's rows a position at a time by `call` (CALLS). A row's selections and candidates stay its
    own between layers (stream.rows)."""
    h, pre, hashes, outs = stream.h, stream.pre, stream.hashes, []
    for p, row in enumerate(stream.rows):
        caches.raw = {}
        stream.h, stream.pre, stream.hashes = h[:, p : p + 1], pre[:, p : p + 1], hashes[:, p : p + 1]
        stream.shared.topk_idxs, stream.shared.candidates = row["topk_idxs"], row["candidates"]
        call(ref, stream, i, start + p)
        row["topk_idxs"], row["candidates"] = stream.shared.topk_idxs, stream.shared.candidates
        outs.append((stream.h, stream.pre))
    stream.h, stream.pre = (torch.cat(parts, dim=1) for parts in zip(*outs))
    stream.hashes = hashes


def selected_entries(idxs, offset):
    """Rows' selections [rows, k] as entries of their source: sparse_attn's indices less the window rows listed
    before the entries (-1: none)."""
    return torch.where(idxs >= 0, idxs - offset, -1)


def relative_rms(a, b):
    return float((a.float() - b.float()).norm() / b.float().norm())


def rows_apart(rows, calls):
    """A layer's rows (their streams, and an index layer's selections or None) against the same rows by the
    release's calls: the streams' relative RMS, the rows whose selections differ and the entries they differ by."""
    apart = {"h_relative_rms": relative_rms(rows[0], calls[0])}
    if calls[1] is not None:
        missed = [len(set(a.tolist()) - set(b.tolist())) for a, b in zip(calls[1], rows[1])]
        apart.update(rows_apart=sum(m > 0 for m in missed), entries_apart=sum(missed))
    return apart


def continuation(ref, caches, sets, tails, ids, tokens, check, directory, log):
    """The text's next tokens past the state's end, teacher-forced, under each format set: one chunk through the
    release's attention ported to many rows, and its first `check` rows again a row a call, each way of CALLS.
    `tails` (tail_arms) adds R0's arms whose bands are truncated from their steps' layers on.
    Returns each set's chunk's stream and its check's streams, what the chunk added to the caches by layer (the rows
    before their cache format, an index layer's selections), and by layer the check's rows apart from the calls'."""
    n, rows, layers, window = len(ids), len(tokens), ref.run_layers, ref.args.window_size
    variants = set_variants(sets)
    devices = {name: DEVICE[name] for name in sets}
    variants.update({name: R.Variant(name) for name in tails})
    devices.update({name: DEVICE["R0"] for name in tails})
    chunks = {name: cut_stream(ref, variant, ids, tokens) for name, variant in variants.items()}
    steps = {name: {how: cut_stream(ref, variant, ids, tokens[:check]) for how in CHECKS}
             for name, variant in variants.items() if check}
    stepped = [stream for by in steps.values() for stream in by.values()]
    for stream in stepped:
        stream.rows = [{"topk_idxs": None, "candidates": None} for _ in range(check)]
    ref.embed_streams([*chunks.values(), *stepped], n)
    added, apart = {name: {} for name in variants}, {name: [] for name in steps}
    held = R.window_held(n, window)
    for i in layers:
        t0 = time.time()
        records = load(os.path.join(directory, "prefill", f"L{i}.safetensors"))
        index_layer = i in ref.args.index_source_layers
        for name in variants:
            caches.device, caches.raw = devices[name], {}
            cut_block(ref, chunks[name], i, records, devices[name])
            if i in ref.args.dspark_target_layer_ids:
                added[name][f"L{i}.main_hidden"] = chunks[name].h.mean(dim=2)[0]
            first = tail_first(tails[name], i) if name in tails else None
            call = ported_call if first is None else tail_call(first)
            call(ref, chunks[name], i, n)
            added[name].update({f"L{i}.raw.{kind}": caches.raw[kind][0] for kind in RAW_CACHE if kind in caches.raw})
            selected = selected_entries(chunks[name].shared.topk_idxs[0], held + rows) if index_layer else None
            if index_layer:
                added[name][f"L{i}.selected"] = selected
            if name not in steps:
                continue
            made = {"chunk": (chunks[name].h[:, :check], selected[:check] if index_layer else None)}
            alone, caches.raw = steps[name]["alone"], {}
            alone.h, alone.pre = steps[name]["calls"].h, steps[name]["calls"].pre
            cut_block(ref, alone, i, records, devices[name])
            ported_call(ref, alone, i, n)
            own = selected_entries(alone.shared.topk_idxs[0], held + check) if index_layer else None
            made["alone"] = alone.h, own
            for how, call in CALLS.items():
                stream = steps[name][how]
                cut_block(ref, stream, i, records, devices[name])
                step_rows(ref, caches, stream, i, n, call)
                own = torch.cat([row["topk_idxs"][0] for row in stream.rows]) if index_layer else None
                made[how] = stream.h, selected_entries(own, window) if index_layer else None
            apart[name].append({"layer": i, **{how: rows_apart(made[how], made["calls"])
                                               for how in ("ported", "alone", "chunk")}})
        caches.device = {}
        log(f"continued layer {i}: {time.time() - t0:.1f} s, rss anon/file {R.rss_gb()}")
    ref.finish([*chunks.values(), *stepped])
    return chunks, steps, added, apart


def release_rows(ref, source, ids, first):
    """A stream that ends as the release's own prefill under `source` does at rows `first` to len(ids) (its h.pt,
    mapped): what a continuation's rows are scored against."""
    saved = torch.load(os.path.join(source, "prefill", "h.pt"), mmap=True)
    last = ref.run_layers[-1]
    if saved["layer"] != last or saved["ids"][: len(ids)] != ids:
        raise ValueError(f"{source}'s prefill did not reach layer {last} over this text's first {len(ids)} tokens")
    stream = R.Stream(ref, R.Variant("R0"))
    stream.blocks[last] = ref.build_block(last, stream.variant)
    stream.h, stream.pre = saved["h"][:, first : len(ids)].clone(), saved["pre"][:, first : len(ids)].clone()
    ref.finish([stream])
    return stream


def log_probabilities(ref, stream, r0, r1):
    """Rows r0 to r1 of a finished stream as log probabilities over the vocabulary, in double."""
    return torch.log_softmax(ref.logits(stream, stream.x[:, r0:r1])[0].double(), -1)


def row_scores(ref, streams, release, targets):
    """A row's numbers, the release's rows' and each stream's against them: the top token, the text's next token's
    NLL, and KL(release || stream), in nats."""
    out = {name: {"top": [], "nll": [], "kl": []} for name in streams}
    out["release"] = {"top": [], "nll": []}
    for r0 in range(0, len(targets), 128):
        text = torch.tensor(targets[r0 : r0 + 128])[:, None]
        p = log_probabilities(ref, release, r0, r0 + len(text))
        out["release"]["top"] += p.argmax(-1).tolist()
        out["release"]["nll"] += (-p.gather(1, text))[:, 0].tolist()
        for name, stream in streams.items():
            q = log_probabilities(ref, stream, r0, r0 + len(text))
            out[name]["top"] += q.argmax(-1).tolist()
            out[name]["nll"] += (-q.gather(1, text))[:, 0].tolist()
            out[name]["kl"] += (p.exp() * (p - q)).sum(-1).tolist()
    return out


def scores_summary(scores, release):
    """A set's rows against the release's: the mean and 99th percentile KL, the rows with the release's top token,
    and the text's mean NLL under each."""
    rows = len(scores["kl"])
    return {"rows": rows, "kl_mean": float(np.mean(scores["kl"])), "kl_p99": float(np.percentile(scores["kl"], 99)),
            "top_agreement": sum(a == b for a, b in zip(scores["top"], release["top"])) / rows,
            "nll_mean": float(np.mean(scores["nll"])), "release_nll_mean": float(np.mean(release["nll"]))}


def check_numbers(ref, chunk, steps, apart):
    """A check's rows, through the ports a row a call, a layer alone and as the chunk's first rows, against the
    release's calls: KL(calls || rows), the rows whose top token differs, the final x's relative RMS and whether its
    bits are the calls'; and by layer the rows apart (rows_apart)."""
    count = steps["calls"].x.size(1)
    p = log_probabilities(ref, steps["calls"], 0, count)
    out = {"rows": count, "layers": apart}
    for how, stream in (("ported", steps["ported"]), ("alone", steps["alone"]), ("chunk", chunk)):
        q = log_probabilities(ref, stream, 0, count)
        kls = (p.exp() * (p - q)).sum(-1)
        x = stream.x[:, :count]
        out[how] = {"kl_mean": float(kls.mean()), "kl_max": float(kls.max()),
                    "tops_apart": int((p.argmax(-1) != q.argmax(-1)).sum()),
                    "x_relative_rms": relative_rms(x, steps["calls"].x), "x_equal": torch.equal(x, steps["calls"].x)}
    return out


def ports_hold(check):
    """Whether a check's rows through the ports a row a call are the release's calls' bits, selections included."""
    return check["ported"]["x_equal"] and not any(layer["ported"].get("rows_apart") for layer in check["layers"])


def continued(ref, caches, args, sets, ids, log):
    """In place of both phases: the continuation past the state at --dir, its files and its numbers.
    STATE_DIR/cont-<set>.safetensors holds the chunk's tokens (and the text's next), its final x a row and what it
    added to the caches; STATE_DIR/cont.json the rows' scores against the release's own rows."""
    n, t0 = args.tokens, time.time()
    with safe_open(os.path.join(args.dir, "prefill", "L0.safetensors"), framework="pt") as f:
        if f.metadata()["positions"] != str(n):
            raise ValueError(f"{args.dir}'s state is of {f.metadata()['positions']} positions, not {n}")
    tails = tail_arms(ref, args.tail, args.tail_layer, args.rows) if args.tail else {}
    release = release_rows(ref, args.against, ids[:-1], n)
    with R.patched(ref.M, sparse_attn=R.sparse_attn_blocks):
        chunks, steps, added, apart = continuation(ref, caches, sets, tails, ids[:n], ids[n:-1], args.check,
                                                   args.dir, log)
    scores = row_scores(ref, chunks, release, ids[n + 1 :])
    summary = {
        "positions": n,
        "rows": args.rows,
        "against": os.path.join(args.against, "prefill", "h.pt"),
        "summary": {name: scores_summary(scores[name], scores["release"]) for name in chunks},
        "check": {name: check_numbers(ref, chunks[name], steps[name], apart[name]) for name in steps},
        "decode_row": {},
        "scores": scores,
    }
    if tails:
        others = {name: stream for name, stream in chunks.items() if name != "R0"}
        scores["R0_chunk"] = row_scores(ref, others, chunks["R0"], ids[n + 1 :])
        summary["tail"] = {"layer": args.tail_layer, "first": {name: arm[0][1] for name, arm in tails.items()},
                           "steps": tails}
    for name, stream in chunks.items():
        records = {"tokens": torch.tensor(ids[n:], dtype=torch.int32), "final.x": stream.x[0], **added[name]}
        metadata = {"variant": json.dumps(stream.variant.spec()), "position": str(n), "torch": torch.__version__}
        save(os.path.join(args.dir, f"cont-{name}.safetensors"), records, metadata)
        decoded = os.path.join(args.dir, f"decode-{name}.safetensors")
        if os.path.exists(decoded):
            with safe_open(decoded, framework="pt") as f:
                step = f.get_tensor("final.logits")[0]
            row = ref.logits(stream, stream.x[:, :1])[0, 0]
            summary["decode_row"][name] = {"kl": kl(step, row), "tops": [int(step.argmax()), int(row.argmax())]}
    ok, summary["weight_patches"] = ref.weights.patch_report([stream.variant for stream in chunks.values()])
    summary["seconds"] = time.time() - t0
    with open(os.path.join(args.dir, "cont.json"), "w") as f:
        json.dump(summary, f)
    print(json.dumps({key: summary[key] for key in summary if key != "scores"}, indent=1))
    held = all(ports_hold(check) for check in summary["check"].values())
    if not held:
        log("the ports a row a call do not give the release's calls' bits: the chunk's rows are not to be used")
    return ok and held


def window_loss(directory, layers):
    """The window rows of every layer against their raw values: relative RMS and bias (the mean signed magnitude
    error over the mean magnitude) as stored in BFP8 and as one LoFi phase multiplies them."""
    sums = {"stored": [0.0, 0.0], "multiplied": [0.0, 0.0]}
    ref2 = magnitude = 0.0
    for i in layers:
        raw = load(os.path.join(directory, "prefill", f"L{i}.safetensors"))["raw.window"].float()
        stored = R.bfp_qdq(raw, WINDOW_BITS)
        for name, rows in (("stored", stored), ("multiplied", R.lofi(stored))):
            sums[name][0] += float((rows - raw).double().square().sum())
            sums[name][1] += float((rows.abs() - raw.abs()).double().sum())
        ref2 += float(raw.double().square().sum())
        magnitude += float(raw.abs().double().sum())
    return {name: {"relative_rms": (err2 / ref2) ** 0.5, "relative_bias": bias / magnitude}
            for name, (err2, bias) in sums.items()}


def key_swaps(directory, layers, top):
    """Rows whose top `top` experts differ between the exact keys and the keys with their 6 low mantissa bits
    dropped (ties to the lower expert in both), over every position and layer: the reference's keys, the device's
    rule (src/decode/tt_dsv41.cpp, dsv41_route_expected)."""
    rows = swapped = 0
    for i in layers:
        keys = load(os.path.join(directory, "prefill", f"L{i}.safetensors"))["route.keys"].numpy()
        dropped = (keys.view(np.uint32) & np.uint32(0xFFFFFFC0)).view(np.float32)
        exact = np.sort(np.argsort(-keys, axis=1, kind="stable")[:, :top], axis=1)
        device = np.sort(np.argsort(-dropped, axis=1, kind="stable")[:, :top], axis=1)
        rows += keys.shape[0]
        swapped += int((exact != device).any(axis=1).sum())
    return {"rows": rows, "swapped": swapped}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True, help="the release's directory")
    ap.add_argument("--dir", required=True, help="the state's directory")
    ap.add_argument("--text", required=True, help="a UTF-8 file: BOS and its first --tokens - 1 tokens are prefilled")
    ap.add_argument("--tokens", required=True, type=int, help="the prefill's length; the next token is decoded")
    ap.add_argument("--sets", default=",".join(DEFAULT_SETS), help="the decode step's format sets")
    ap.add_argument("--summary", default="summary.json", help="the summary's file in the state's directory")
    ap.add_argument("--layers", type=int, help="the first layers only, then the norm and head: a smoke test")
    ap.add_argument("--token-map", default=R.TOKEN_MAP)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--cache-gb", type=float, default=64)
    ap.add_argument("--blocks", action="store_true",
                    help="the prefill's attention a block of 64 keys and its index scores a chunk of rows at a time")
    cuts = ap.add_mutually_exclusive_group()
    cuts.add_argument("--keep-rows", action="store_true",
                      help="the prefill keeps every position's window rows and ends the run: a source for --cut")
    cuts.add_argument("--cut", metavar="SOURCE_DIR",
                      help="no prefill: the state is a --keep-rows prefill's first --tokens positions")
    cuts.add_argument("--past", metavar="OTHER_STATE_DIR",
                      help="no prefill: the state is another's and the rows its continuation added, to --tokens positions")
    ap.add_argument("--past-set", metavar="SET", help="with --past: the format set whose continuation's rows are taken")
    ap.add_argument("--continue", dest="rows", type=int, default=0, metavar="ROWS",
                    help="no prefill and no decode step: the text's next ROWS tokens past the state at --dir")
    ap.add_argument("--against", metavar="SOURCE_DIR",
                    help="with --continue: the prefill of the text whose own rows the continuation is scored against")
    ap.add_argument("--check", type=int, default=0, metavar="ROWS",
                    help="with --continue: its first ROWS rows again a decode call at a time, the chunk's check")
    ap.add_argument("--tail", type=lambda text: [tail_steps(arm) for arm in text.split(",")], metavar="ARM[,ARM...]",
                    help="with --continue: an arm R0t<ARM> each, FIRST[+FIRST@LAYER...]: R0, the chunk's rows from "
                         "FIRST a truncated band, narrowed to a later FIRST from each LAYER on")
    ap.add_argument("--tail-layer", type=int, metavar="LAYER",
                    help="with --tail: the first layer no row older than a band reached")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    sets = args.sets.split(",")
    if not sets or set(sets) - set(DEVICE):
        ap.error(f"--sets takes {', '.join(DEVICE)}")
    if args.rows and (not args.against or args.cut or args.past or args.keep_rows or args.blocks or args.layers):
        ap.error("--continue takes --against and a state as it stands: no --cut, --past, --keep-rows, --blocks or "
                 "--layers")
    if bool(args.past) != bool(args.past_set):
        ap.error("--past and --past-set go together")
    if not args.rows and (args.against or args.check):
        ap.error("--against and --check go with --continue")
    if args.check > args.rows:
        ap.error("--check takes at most --continue's rows")
    if bool(args.tail) != (args.tail_layer is not None):
        ap.error("--tail and --tail-layer go together")
    if args.tail and (not args.rows or args.check or "R0" not in sets):
        ap.error("--tail goes with --continue and R0 among --sets, without --check")

    def log(line):
        print(line, file=sys.stderr, flush=True)

    tok = Tokenizer(os.path.join(args.ckpt, "tokenizer.json"))
    count = args.tokens + args.rows
    ids = [BOS] + tok.encode(open(args.text, encoding="utf-8").read())[:count]
    if len(ids) != count + 1:
        ap.error(f"{args.text} has {len(ids) - 1} tokens, fewer than --tokens and --continue's rows")

    ref = R.Ref(args.ckpt, max_seq_len=count + 128, max_batch=1, cache_gb=args.cache_gb, n_layers=args.layers,
                workers=args.threads, token_map=args.token_map)
    ref.log = log
    caches = Caches(ref)
    if args.rows:
        sys.exit(0 if continued(ref, caches, args, sets, ids, log) else 1)
    ids, token = ids[:-1], ids[-1]
    selections = Selections(ref)
    layers = ref.run_layers
    t0 = time.time()
    attend, index = ref.M.sparse_attn, ref.M.Indexer.forward
    if args.blocks:
        ref.M.sparse_attn, ref.M.Indexer.forward = R.sparse_attn_blocks, R.indexer_rows
    if args.cut:
        cut(ref, args.cut, ids, os.path.join(args.dir, "prefill"), log)
    elif args.past:
        past(ref, args.past, args.past_set, ids, os.path.join(args.dir, "prefill"), log)
    else:
        prefill(ref, caches, ids, os.path.join(args.dir, "prefill"), args.keep_rows, log)
    ref.M.sparse_attn, ref.M.Indexer.forward = attend, index
    if args.keep_rows:
        log(f"prefill of {len(ids)} positions with every position's window rows: {time.time() - t0:.1f} s")
        return
    t1 = time.time()
    logits, selected, ok, patches = decode(ref, caches, selections, sets, ids, token, args.dir, log)
    first = torch.softmax(logits[sets[0]].double(), -1)
    summary = {
        "checkpoint": os.path.basename(os.path.normpath(args.ckpt)),
        "positions": len(ids),
        "prefill_blocks": args.blocks,
        "cut": bool(args.cut),
        "decoded_token": token,
        "argmax": {name: int(l.argmax()) for name, l in logits.items()},
        "top5": {sets[0]: [[int(t), float(p)] for p, t in zip(*first.topk(5))]},
        "kl_nats": {f"{a}|{b}": kl(logits[b], logits[a]) for a, b in PAIRS if a in logits and b in logits},
        **{f"selection_{name}|R1": selection_loss(selected["R1"], selected[name], ref.args.index_source_layers)
           for name in SCORING if "R1" in selected and name in selected},
        "window_rows": window_loss(args.dir, layers),
        "router_keys": key_swaps(args.dir, layers, ref.args.n_activated_experts),
        "weight_patches": patches,
        "seconds": {"prefill": t1 - t0, "decode": time.time() - t1},
    }
    with open(os.path.join(args.dir, args.summary), "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary, indent=1))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

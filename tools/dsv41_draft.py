#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The release's draft pass (DSpark: inference/model.py, Transformer.forward_spec) on the CPU reference
(tools/dsv41_ref.py): its tensors for the device checks, and its acceptance.

    dsv41_draft.py dump    --ckpt DIR --text FILE --tokens N --steps S --out FILE
    dsv41_draft.py streams --ckpt DIR --dir DIR --tokens N --steps K --texts NAME=FILE ...
    dsv41_draft.py accept  --ckpt DIR --dir DIR [--streams DIR] [--continuations]
    dsv41_draft.py report  --dir DIR
    dsv41_draft.py drift   --ckpt DIR --dump FILE [--out FILE]
    dsv41_draft.py compare --dirs LABEL=DIR ...

--formats device (streams, accept; drift's own) runs what it builds in the device's formats as the reference has
them: the routed experts BFP4, the FP8 classes, the compressor, weights_proj and main_proj BFP8 packed to the 5
bits one LoFi phase reads, activations into every matmul cut to SrcB's 7 bits, window and ring rows BFP8 a 16 as one
phase multiplies them, entries and index keys BFP4 a 16 (tools/dsv41_state.py's R1 and R2 with dsv41_dump.py's
activations). Not the device's arithmetic: the proxy's sums, exp and packs are src/decode/tt_dsv41.cpp's.

A draft pass at position p (the release's start_pos) takes the backbone's main_hidden of position p (the means over
the 4 streams of the inputs of layers 37 to 39) and the token the backbone chose for p + 1 (the anchor). Its block's
rows are the anchor and block - 1 noise tokens at positions p + 1 on; row j's output is the draft of position
p + 2 + j, so a block of 5 gives 5 drafts and a verify of the anchor and all of them is 6 rows.

dump: BOS and N - 1 tokens prefilled, then S greedy decode steps, each followed by its draft pass as the release
ships it. One .safetensors (tools/dsv41_dump.py's format), the stages as blocks L40 to L42 with dsv41_dump's records:

    tokens                           the prompt, then the S + 1 tokens the backbone chose
    prefill.main_hidden, .main_x     the prompt's rows [N, 15360], and after main_proj and main_norm [N, 5120]
    seed.L<b>.attn.main_kv_raw, .main_kv_normed   the stage's wkv of main_x and its norm, the prompt's rows
    seed.L<b>.ring                   the stage's ring once seeded [128, 512] (slot = position mod 128; RoPE, FP8)
    S<s>.position, .anchor           the step's p and anchor token
    S<s>.main_hidden, .main_x        position p's rows [1, ...]
    S<s>.L<b>.<record>               the stage's records over the block's rows; attn.kv [128 + block, 512] the rows
                                     attended (the ring with p's row in, then the block's) and attn.idxs which
    S<s>.L<b>.ring                   the ring after the step
    S<s>.head.x, .xn, .logits        the last stage's collapsed rows, their norm, the logits before the Markov bias
    S<s>.markov.embed, .logits       each row's Markov embedding (of the token before its draft) and biased logits
    S<s>.drafts, .confidence         the block's argmaxes [block] and the confidence head's scores

streams: the texts (BOS and N - 1 tokens each) prefilled together, then K decode steps of every text
twice, greedy and sampled at --temperature as the release's sample() with the noise of (--seed, row, position).
DIR/prefill.pt and DIR/gen.pt hold the tokens, main_hidden and final normed row of every position. A killed run
resumes at the prefill's first layer without its file or at the last 16th decode step.

accept: the drafter over those streams, a pass a position (every position's main_x enters the rings, as the
release's loop does): first along the texts, then along the greedy and sampled continuations, with blocks of 4, 5
and 6. A row's results and the stages' router picks go to DIR/accept/<run>-<position>.pt; a killed run resumes
after its last file.

accept --streams DIR follows another run's streams (the drafter in one format set along the backbone of another);
--continuations skips the passes along the texts and seeds the rings from the texts' rows as a prefill does.

report: the acceptance tables from DIR/accept.

drift: the draft passes of a dump again with the drafter in the device's formats, on the dump's own main_hidden
and anchors: each record's relative RMS distance from the dump's, by stage. --out writes those passes' records as a
dump of their own, the reference in the device's formats that tt-lab dsv41-draft-row's limits are held against.

accept and drift --rings folded | one-matrix make the rings' rows from the means by a form of RINGS.
--park bfp8 (with either) holds their product before kv_norm as the park's BFP8 chunks, not its BF16 rows.

compare: tokens a verify along the continuations of several runs, one line a run.
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dsv41_ref as R  # noqa: E402
from dsv41_dump import BOS, Dump, save  # noqa: E402
from dsv41_state import block_buffers, device_rows  # noqa: E402
from dsv41_state import load as load_records  # noqa: E402
from dsv41_tok import Tokenizer  # noqa: E402

BLOCKS = (4, 5, 6)
CHUNK = 128  # positions a file of accept
SPARE = 1024  # positions past the prompt the caches are sized for


def log(line):
    print(line, file=sys.stderr, flush=True)


def write(path, value):
    torch.save(value, path + ".tmp")
    os.replace(path + ".tmp", path)


def reference(args, positions, batch):
    ref = R.Ref(args.ckpt, max_seq_len=positions + SPARE, max_batch=batch, cache_gb=args.cache_gb,
                n_layers=args.layers, workers=args.threads, token_map=args.token_map)
    ref.log = log
    targets = ref.args.dspark_target_layer_ids
    if args.layers:  # a smoke test's backbone is its first layers: the drafter reads the last of them
        targets = ref.args.dspark_target_layer_ids = tuple(range(args.layers - len(targets), args.layers))
    if set(targets) & set(ref.args.engram_layer_ids) or min(targets) < 0:
        raise ValueError(f"target layers {targets}: a target with an Engram module (its mean is read after the "
                         "module's add, model.py:1265-1269) or before layer 0 is not handled")
    return ref


class DeviceCaches:
    """The release's cache quantizers writing the device's formats in their place: a window's or ring's rows
    (act_quant's 3-D in-place calls) BFP8 a 16 as one LoFi phase multiplies them, entries and index keys
    (fp4_act_quant's 3-D calls) BFP4 a 16. The index q (4-D) stays the release's."""

    def __init__(self, ref):
        model = ref.M
        act, fp4 = model.act_quant, model.fp4_act_quant

        def act_quant(x, block_size=128, scale_fmt=None, scale_dtype=torch.float32, inplace=False):
            if not (inplace and x.dim() == 3):
                return act(x, block_size, scale_fmt, scale_dtype, inplace)
            return x.copy_(device_rows(x, "multiplied"))

        def fp4_act_quant(x, block_size=32, inplace=False, scale_dtype=R.E8M0):
            if x.dim() == 4:
                return fp4(x, block_size, inplace, scale_dtype)
            if not inplace:
                raise ValueError("a cache's FP4 rows are quantized in place")
            return x.copy_(device_rows(x, "bfp4"))

        model.act_quant, model.fp4_act_quant = act_quant, fp4_act_quant


FORMATS = {"shipped": {}, "device": dict(bfp8l=R.ONE_PHASE + ["main_proj"], bfp4=["experts"], act="srcb")}


def variant_of(formats, ref):
    """What a run builds in a format set: its weights and activations, and with `device` its caches."""
    if formats == "device":
        DeviceCaches(ref)
    return R.Variant(formats, **FORMATS[formats])


def head_logits(ref, variant, x):
    """The head's logits of normed rows x [b, s, dim], the activation as the variant feeds it."""
    ref.set_param(ref.head, "weight", "head.weight", variant, torch.float32)
    return ref.head(R.srcb(x) if variant.act == "srcb" else x, full_logits=True)


def prompt_ids(tok, path, tokens):
    ids = [BOS] + tok.encode(open(path, encoding="utf-8").read())[: tokens - 1]
    if len(ids) != tokens:
        raise ValueError(f"{path} has {len(ids) - 1} tokens, fewer than --tokens - 1")
    return ids


@torch.inference_mode()
def backbone(ref, stream, start_pos, hidden, first=0, layer_done=None):
    """Transformer.forward's layer loop (model.py:1264-1271) from layer `first` on a stream whose ids are embedded.
    Returns main_hidden [b, s, 3 dim]: the means over the streams of the target layers' inputs, `hidden` holding
    those of the layers before `first`."""
    for i in range(first, len(ref.run_layers)):
        if i in ref.args.dspark_target_layer_ids:
            hidden.append(stream.h.mean(dim=2))
        ref.run_layer(stream, i, start_pos)
        if layer_done:
            layer_done(i)
    ref.finish([stream])
    return torch.cat(hidden, dim=-1)


# How a ring's rows are made from the backbone's means. kv_norm follows wkv, so
# main_norm's row scale cancels and its weight g folds into wkv's columns:
#   release     kv_norm(wkv(main_norm(main_proj(main_hidden)))), the format set's weights
#   folded      kv_norm((wkv g)(main_proj(main_hidden))), wkv g in BFP8 at one phase's 5 bits
#   one-matrix  kv_norm((wkv g main_proj)(main_hidden)), the product in BFP8 at one phase's 5 bits
# The last two take their activation as SrcB sees it.
RINGS = ("release", "folded", "one-matrix")
# How the park holds a ring form's product before kv_norm: BF16 rows, or BFP8 chunks of
# 16 columns, rounded from the BF16 product here (the device would pack them from FP32: a rounding fewer).
PARKS = ("bf16", "bfp8")


def park_rows(kv, park):
    """A ring form's product [.., head_dim] as the park of format `park` holds it."""
    if park == "bf16":
        return kv
    if park == "bfp8":
        return R.bfp_qdq(kv.float(), R.FORMAT_BITS["bfp8"], R.FORMAT_SIGNIFICANT["bfp8"])
    raise ValueError(f"park {park}: one of {PARKS}")


def ring_weights(ref, rings):
    """The stages' ring matrices of a form of RINGS, BF16 [stage][head_dim, K]; none for the release's."""
    if rings == "release":
        return []
    if rings not in RINGS:
        raise ValueError(f"rings {rings}: one of {RINGS}")
    args = ref.args
    g = ref.weights.dequant("mtp.0.main_norm.weight").double()
    proj = ref.weights.dequant("mtp.0.main_proj.weight").double()
    out = []
    for stage in range(args.n_mtp_layers):
        w = ref.weights.dequant(f"mtp.{stage}.attn.wkv.weight").double() * g
        w = w @ proj if rings == "one-matrix" else w
        out.append(R.bfp_qdq(w.float(), R.FORMAT_BITS["bfp8l"], R.FORMAT_SIGNIFICANT["bfp8l"]).bfloat16())
    return out


class Drafter:
    """The release's drafter on the reference's blocks: Transformer.forward_spec (model.py:1278-1285) with the
    stages mtp.0-2 as blocks n_layers on of Ref.build_block, and DSparkBlock.forward_head (1140-1159) in two
    parts, so a caller runs its Markov loop over tokens of its choice."""

    def __init__(self, ref, variant, rings="release", park="bf16"):
        args = ref.args
        self.ref, self.variant = ref, variant
        self.layers = range(args.n_layers, args.n_layers + args.n_mtp_layers)
        self.blocks = [ref.build_block(i, variant) for i in self.layers]
        for i, block in zip(self.layers, self.blocks):
            ref.load_block(block, i, variant)
            block.embed, block.head = ref.embed, ref.head
        self.last = self.blocks[-1]
        self.ring_form = rings
        self.ring_weights = ring_weights(ref, rings)
        if park != "bf16" and not self.ring_weights:
            raise ValueError(f"--park {park} needs a ring form with a park: --rings folded or one-matrix")
        self.park = park
        self.main_x, self.main_kv = None, None
        for stage, block in enumerate(self.blocks if self.ring_weights else []):
            block.attn.wkv.forward = self.ring_kv(stage, block.attn.wkv.forward)

    def ring_kv(self, stage, wkv):
        """A stage's wkv with its product on main_x replaced by the ring form's (RINGS); a block row's stands."""
        return lambda x: self.main_kv[stage] if x is self.main_x else wkv(x)

    @torch.inference_mode()
    def stages(self, tokens, main_hidden, start_pos, block_size):
        """forward_spec up to its head for anchors `tokens` [b] and main_hidden [b, s, 3 dim] of positions
        start_pos on: the block's streams, the last stage's pre and main_x. At start_pos 0 the stages only seed
        their rings."""
        ref = self.ref
        ref.set_param(ref.embed, "weight", "embed.weight", self.variant, torch.bfloat16)
        R.ACT[0] = self.variant.act
        for block in self.blocks:
            block.block_size = block_size
        h, main_x = self.blocks[0].forward_embed(main_hidden, tokens)
        if self.ring_weights:
            x = main_hidden if self.ring_form == "one-matrix" else self.blocks[0].main_proj(main_hidden)
            self.main_x = main_x
            kv = [torch.nn.functional.linear(R.srcb(x), w) for w in self.ring_weights]
            self.main_kv = [park_rows(k, self.park).to(main_x.dtype) for k in kv]
        pre = ref.M.make_identity_pre_mix(h, ref.args.hc_mult)
        for block in self.blocks:
            h, pre = block(h, start_pos, pre, main_x)
        return h, pre, main_x

    @torch.inference_mode()
    def rows(self, h, pre):
        """forward_head's first lines: the block's collapsed rows, their norm and the logits before the bias."""
        x = self.last.hc_pre(h, pre)
        xn = self.last.norm(x)
        return x, xn, head_logits(self.ref, self.variant, xn)

    @torch.inference_mode()
    def markov(self, logits, row, tokens):
        """One turn of forward_head's loop: row's logits with the bias of `tokens` (the tokens before its draft),
        and their Markov embedding."""
        bias, embed = self.last.markov_head(tokens)
        return logits[:, row] + bias, embed

    @torch.inference_mode()
    def greedy(self, x, logits, anchor):
        """forward_head's loop at temperature 0: the drafts [b, block], their biased logits, the Markov
        embeddings and the confidence scores."""
        drafts, biased, embeds, tokens = [], [], [], anchor
        for row in range(logits.size(1)):
            scores, embed = self.markov(logits, row, tokens)
            tokens = scores.argmax(dim=-1)
            drafts.append(tokens)
            biased.append(scores)
            embeds.append(embed)
        embeds = torch.stack(embeds, dim=1)
        return torch.stack(drafts, dim=1), torch.stack(biased, dim=1), embeds, self.last.confidence_head(x, embeds)

    def rings(self, rows):
        return [block.attn.window_kv_cache[:rows].clone() for block in self.blocks]

    def set_rings(self, rings):
        for block, ring in zip(self.blocks, rings):
            block.attn.window_kv_cache[: ring.size(0)] = ring


class DraftDump(Dump):
    """Dump over the drafter's stages. A stage's attention runs wkv and kv_norm twice a step (the main position's
    row for the ring, then the block's rows) and attends one tensor: the ring's rows, then the block's."""

    def sparse_attn(self, inner, q, kv, attn_sink, topk_idxs, softmax_scale):
        self.put("attn.kv", kv)
        self.put("attn.idxs", topk_idxs)
        return super().sparse_attn(inner, q, kv, attn_sink, topk_idxs, softmax_scale)

    def attach_attn(self, attn):
        calls = {}
        attn.register_forward_pre_hook(lambda mod, args: calls.clear())

        def by_call(module, names):
            def hook(mod, args, out):
                calls[names] = calls.get(names, 0) + 1
                self.put(names[calls[names] - 1], out)

            module.register_forward_hook(hook)

        self.record(attn.wq_a, "attn.q_a")
        self.record(attn.q_norm, "attn.qr")
        self.record(attn.wq_b, "attn.q_b")
        by_call(attn.wkv, ("attn.main_kv_raw", "attn.kv_raw"))
        by_call(attn.kv_norm, ("attn.main_kv_normed", "attn.kv_normed"))


class PassRecords:
    """Draft passes' records under dump's names, from a recorder over the drafter's stages."""

    def __init__(self, drafter, recorder):
        self.drafter, self.recorder, self.records = drafter, recorder, {}

    def stages(self, prefix):
        for name, tensor in self.recorder.records.items():
            self.records[prefix + name] = tensor
        for layer, block in zip(self.drafter.layers, self.drafter.blocks):
            self.records[f"{prefix}L{layer}.ring"] = block.attn.window_kv_cache[0].clone()
        self.recorder.records = {}

    def seed(self, anchor, main_hidden, block):
        _, _, main_x = self.drafter.stages(anchor, main_hidden, 0, block)
        self.records["prefill.main_hidden"], self.records["prefill.main_x"] = main_hidden[0], main_x[0]
        self.stages("seed.")

    def step(self, s, anchor, main_hidden, start_pos, block):
        drafter = self.drafter
        h, pre, main_x = drafter.stages(anchor, main_hidden, start_pos, block)
        x, xn, logits = drafter.rows(h, pre)
        drafts, biased, embeds, confidence = drafter.greedy(x, logits, anchor)
        if drafter.variant.act == "fp8":  # the release's own path: its loop must give the same
            released, _, released_confidence = drafter.last.forward_head(h, pre, anchor)
            if not torch.equal(released[:, 1:], drafts) or not torch.equal(released_confidence, confidence):
                raise ValueError(f"step {s}: the loop here and the release's forward_head differ")
        prefix = f"S{s}."
        self.stages(prefix)
        for name, tensor in (("position", torch.tensor([start_pos], dtype=torch.int32)),
                             ("anchor", anchor.int()), ("main_hidden", main_hidden[0]), ("main_x", main_x[0]),
                             ("head.x", x[0]), ("head.xn", xn[0]), ("head.logits", logits[0]),
                             ("markov.embed", embeds[0]), ("markov.logits", biased[0]),
                             ("drafts", drafts[0].int()), ("confidence", confidence[0])):
            self.records[prefix + name] = tensor
        log(f"step {s}: position {start_pos}, anchor {int(anchor)}, drafts {drafts[0].tolist()}, "
            f"confidence {[round(c, 3) for c in confidence[0].tolist()]}")


def stage_layers(ref):
    return range(ref.args.n_layers, ref.args.n_layers + ref.args.n_mtp_layers)


def dump(args):
    tok = Tokenizer(os.path.join(args.ckpt, "tokenizer.json"))
    ids = prompt_ids(tok, args.text, args.tokens)
    ref = reference(args, args.tokens, 1)
    variant = variant_of("shipped", ref)
    recorder = DraftDump(ref, stage_layers(ref))  # before the drafter's blocks are built: it hooks them
    passes = PassRecords(Drafter(ref, variant), recorder)
    stream = R.Stream(ref, variant)

    def step(tokens, start_pos):
        stream.ids = tokens
        ref.embed_streams([stream], start_pos)
        main_hidden = backbone(ref, stream, start_pos, [])
        return main_hidden, ref.logits(stream, stream.x[:, -1:])[:, 0].argmax(dim=-1)

    main_hidden, anchor = step(torch.tensor([ids]), 0)
    passes.seed(anchor, main_hidden, args.block)
    chosen = [int(anchor)]
    for s in range(args.steps):
        main_hidden, anchor = step(anchor[:, None], args.tokens + s)
        chosen.append(int(anchor))
        passes.step(s, anchor, main_hidden, args.tokens + s, args.block)
    records = passes.records
    records["tokens"] = torch.tensor(ids + chosen, dtype=torch.int32)
    metadata = {"checkpoint": os.path.basename(os.path.normpath(args.ckpt)), "variant": json.dumps(variant.spec()),
                "prompt_tokens": str(args.tokens), "steps": str(args.steps), "block": str(args.block),
                "target_layers": ",".join(map(str, ref.args.dspark_target_layer_ids)), "torch": torch.__version__}
    save(args.out, records, metadata)
    for name in sorted(records):
        print(f"{name} {records[name].dtype} {list(records[name].shape)}")
    print(f"{len(records)} records to {args.out}; text: {tok.decode(chosen)!r}")


class Distance:
    """Device-format records against a dump's, summed over its steps: a float record's relative RMS and largest
    difference, any other's equal values."""

    def __init__(self):
        self.err2 = self.ref2 = self.most = 0.0
        self.equal = self.values = 0

    def add(self, ours, theirs, keep=None):
        if ours.shape != theirs.shape:
            raise ValueError(f"shapes {list(ours.shape)} and {list(theirs.shape)}")
        if keep is not None:
            ours, theirs = ours[keep], theirs[keep]
        self.equal += int((ours == theirs).sum())
        self.values += ours.numel()
        if ours.is_floating_point() and ours.numel():
            d = ours.double() - theirs.double()
            self.err2 += float(d.square().sum())
            self.ref2 += float(theirs.double().square().sum())
            self.most = max(self.most, float(d.abs().max()))

    def text(self):
        if self.ref2:
            return f"{100 * (self.err2 / self.ref2) ** 0.5:.2f}% ({self.most:.3g})"
        return f"{self.equal} of {self.values}"


def drift(args):
    want = load_records(args.dump)
    n = want["prefill.main_hidden"].size(0)
    steps = sum(name.endswith(".position") for name in want)
    block = want["S0.drafts"].numel()
    ref = reference(args, n, 1)
    variant = variant_of("device", ref)
    recorder = DraftDump(ref, stage_layers(ref))  # before the drafter's blocks are built: it hooks them
    passes = PassRecords(Drafter(ref, variant, args.rings, args.park), recorder)
    passes.seed(want["tokens"][n : n + 1].long(), want["prefill.main_hidden"][None], block)
    for s in range(steps):
        passes.step(s, want[f"S{s}.anchor"].long(), want[f"S{s}.main_hidden"][None], int(want[f"S{s}.position"]),
                    block)
    if args.out:
        metadata = {"checkpoint": os.path.basename(os.path.normpath(args.ckpt)), "variant": json.dumps(variant.spec()),
                    "rings": args.rings, "park": args.park, "source": os.path.basename(args.dump),
                    "torch": torch.__version__}
        save(args.out, {**passes.records, "tokens": want["tokens"]}, metadata)
    stages, others = {}, {}
    for name, ours in passes.records.items():
        step, _, record = name.partition(".")
        layer, _, part = record.partition(".")
        staged = layer.startswith("L") and layer[1:].isdigit()
        of_step = step.startswith("S")  # a step's records are summed under one name
        keep = None
        if staged and part in ("ffn.expert_hidden", "ffn.expert_out", "ffn.route.weights"):  # the same expert's
            experts = f"{step}.{layer}.ffn.route.experts"
            keep = passes.records[experts] == want[experts]
        if staged:
            distance = stages.setdefault(part if of_step else f"{step}: {part}", {}).setdefault(layer, Distance())
        else:
            distance = others.setdefault(record if of_step else name, Distance())
        distance.add(ours, want[name], keep)
    layers = [f"L{layer}" for layer in stage_layers(ref)]
    print(f"{args.dump}: {steps} draft passes of a block of {block}, the drafter in the device's formats on the "
          f"dump's main_hidden and anchors, its rings' rows as {args.rings}. A float record: relative RMS distance "
          "(largest difference); another: equal values. Expert records and weights over the picks both made.\n")
    table(["Record", *layers], [[key, *[by[layer].text() if layer in by else "" for layer in layers]]
                               for key, by in stages.items()])
    table(["Record", "Distance"], [[key, distance.text()] for key, distance in others.items()])


# -- streams: the backbone over the texts and their continuations --


def noise(seed, row, position, vocab):
    """The exponential noise of the release's sample() (model.py:1288-1295) for a row's token at a position."""
    generator = torch.Generator().manual_seed(((seed * 1_000_003 + row) * 4_194_301 + position) % (1 << 63))
    return torch.empty(vocab, dtype=torch.float32).exponential_(1, generator=generator)


def probabilities(logits, temperature):
    return torch.softmax(logits / max(temperature, 1e-5), dim=-1, dtype=torch.float32)


def choose(logits, texts, position, temperature, seed):
    """The tokens at `position` of the 2 x texts rows: the first half's the argmax, the second half's sampled."""
    tokens = logits.argmax(dim=-1)
    for row in range(texts, 2 * texts):
        e = noise(seed, row, position, logits.size(-1))
        tokens[row] = (probabilities(logits[row], temperature) / e).argmax()
    return tokens


def prefill(ref, ids, directory, variant):
    """The texts `ids` [texts, n] through the backbone in a format set. Returns main_hidden and the final
    normed rows of every position; each layer's caches go to DIR/L<layer>.pt."""
    os.makedirs(directory, exist_ok=True)
    stream = R.Stream(ref, variant)
    stream.ids = ids
    ref.embed_streams([stream], 0)
    hidden, first, last = [], 0, ref.run_layers[-1]
    resume = os.path.join(directory, "h.pt")
    if os.path.exists(resume):
        saved = torch.load(resume)
        if not torch.equal(saved["ids"], ids):
            raise ValueError(f"{directory} holds another prompt's prefill")
        stream.h, stream.pre, hidden, first = saved["h"], saved["pre"], saved["hidden"], saved["layer"] + 1
        vars(stream.shared).update(saved["shared"])
        log(f"prefill resumes at layer {first}")
    if first > last:
        stream.blocks[last] = ref.build_block(last, stream.variant)
    t0 = [time.time()]

    def layer_done(i):
        caches = {name: buffer[: ids.size(0)].clone() for name, buffer in block_buffers(stream.blocks[i]).items()}
        write(os.path.join(directory, f"L{i}.pt"), caches)
        write(resume, {"ids": ids, "layer": i, "h": stream.h, "pre": stream.pre, "hidden": hidden,
                       "shared": vars(stream.shared)})
        if i != last:
            stream.blocks[i] = None  # its caches are in the file
        log(f"prefill layer {i}: {time.time() - t0[0]:.1f} s, rss anon/file {R.rss_gb()}")
        t0[0] = time.time()

    return backbone(ref, stream, 0, hidden, first, layer_done), stream.x


def generate(ref, ids, final, directory, variant, args):
    """K decode steps of every text twice (choose). `final` are the prompts' last final rows. DIR/gen.pt holds the
    tokens chosen [2 texts, K + 1], main_hidden and the final rows of their first K positions, and the caches."""
    texts, n = ids.shape
    rows = 2 * texts
    stream = R.Stream(ref, variant)
    path = os.path.join(directory, "gen.pt")
    if os.path.exists(path):
        state = torch.load(path)
    else:
        logits = ref.logits(stream, final[:, None].repeat(2, 1, 1))[:, 0]
        state = {"tokens": choose(logits, texts, n, args.temperature, args.seed)[:, None],
                 "hidden": torch.empty(rows, 0, final.size(-1) * len(ref.args.dspark_target_layer_ids),
                                       dtype=final.dtype),
                 "x": torch.empty(rows, 0, final.size(-1), dtype=final.dtype), "caches": None}
    done = state["hidden"].size(1)
    if done >= args.steps:
        return
    for i in ref.run_layers:
        block = stream.blocks[i] = ref.build_block(i, stream.variant)
        caches = state["caches"][i] if state["caches"] else torch.load(os.path.join(directory, "prefill", f"L{i}.pt"))
        for name, buffer in block_buffers(block).items():
            saved = caches[name]
            buffer[:rows] = saved.repeat(rows // saved.size(0), *[1] * (saved.dim() - 1))
    stream.hash(torch.cat([ids.repeat(2, 1), state["tokens"][:, :done]], dim=1), 0)  # the Engram history
    for step in range(done, args.steps):
        t0, position = time.time(), n + step
        stream.ids = state["tokens"][:, step : step + 1]
        ref.embed_streams([stream], position)
        hidden = backbone(ref, stream, position, [])
        logits = ref.logits(stream, stream.x)[:, 0]
        tokens = choose(logits, texts, position + 1, args.temperature, args.seed)
        state = {"tokens": torch.cat([state["tokens"], tokens[:, None]], dim=1),
                 "hidden": torch.cat([state["hidden"], hidden], dim=1),
                 "x": torch.cat([state["x"], stream.x], dim=1), "caches": None}
        log(f"decode step {step}: {time.time() - t0:.1f} s, rss anon/file {R.rss_gb()}")
        if (step + 1) % 16 == 0 or step + 1 == args.steps:
            state["caches"] = {i: {name: buffer[:rows].clone() for name, buffer in
                                   block_buffers(stream.blocks[i]).items()} for i in ref.run_layers}
            write(path, state)


def streams(args):
    tok = Tokenizer(os.path.join(args.ckpt, "tokenizer.json"))
    names = [text.split("=", 1)[0] for text in args.texts]
    ids = torch.tensor([prompt_ids(tok, text.split("=", 1)[1], args.tokens) for text in args.texts])
    if args.steps > SPARE - 8:
        raise ValueError(f"--steps is at most {SPARE - 8}")
    ref = reference(args, args.tokens, 2 * len(names))
    variant = variant_of(args.formats, ref)
    os.makedirs(args.dir, exist_ok=True)
    path = os.path.join(args.dir, "prefill.pt")
    if not os.path.exists(path):
        hidden, x = prefill(ref, ids, os.path.join(args.dir, "prefill"), variant)
        write(path, {"names": names, "ids": ids, "hidden": hidden, "x": x, "seed": args.seed,
                     "temperature": args.temperature, "formats": args.formats})
    main = torch.load(path)
    if main["names"] != names or not torch.equal(main["ids"], ids):
        raise ValueError(f"{path} holds other texts")
    made = (main["seed"], main["temperature"], main["formats"])
    if made != (args.seed, args.temperature, args.formats):
        raise ValueError(f"{path} was made with --seed, --temperature, --formats {made}")
    generate(ref, ids, main["x"][:, -1], args.dir, variant, args)
    gen = torch.load(os.path.join(args.dir, "gen.pt"))
    for row in range(2 * len(names)):
        kind = "greedy" if row < len(names) else "sampled"
        print(f"{names[row % len(names)]} {kind}: {tok.decode(gen['tokens'][row].tolist())!r}")


# -- accept: the drafter over the streams --


class Run:
    """A set of rows the drafter follows: their tokens [rows, length], the backbone's main_hidden and final normed
    row of a position, and which rows' tokens were sampled with known noise (the others' noise is drawn given
    the token: `posterior`)."""

    def __init__(self, name, tokens, hidden, final, first, sampled, main):
        self.name, self.tokens, self.hidden, self.final, self.first = name, tokens, hidden, final, first
        self.sampled, self.seed, self.temperature = sampled, main["seed"], main["temperature"]
        self.variant = R.Variant(main["formats"], **FORMATS[main["formats"]])  # the backbone's
        self.cache = {}

    def at(self, drafter, position):
        """The backbone's probabilities of the token at `position` [rows, vocab], and each row's noise there."""
        if position not in self.cache:
            if len(self.cache) >= 16:
                del self.cache[min(self.cache)]
            logits = head_logits(drafter.ref, self.variant, self.final(position - 1)[:, None])[:, 0]
            p = probabilities(logits, self.temperature)
            e = posterior(p, self.tokens[:, position], self.seed, position)
            for row in torch.nonzero(self.sampled)[:, 0].tolist():
                e[row] = noise(self.seed, row, position, p.size(-1))
            self.cache[position] = (p, e)
        return self.cache[position]


def posterior(p, tokens, seed, position):
    """Noise under which the release's sample() of the probabilities p [rows, vocab] gives `tokens`. With
    t = e / p the sample is the argmin of t: the chosen token's t is an Exp(1) and every other's that plus its
    own e (an exponential's memory)."""
    generator = torch.Generator().manual_seed((seed * 7_368_787 + position) % (1 << 63))
    least = torch.empty(p.size(0), 1, dtype=torch.float32).exponential_(1, generator=generator)
    e = p * least + torch.empty_like(p).exponential_(1, generator=generator)
    return e.scatter(1, tokens[:, None], p.gather(1, tokens[:, None]) * least)


@torch.inference_mode()
def score(drafter, run, start_pos, block):
    """One draft pass of every row of `run` at start_pos. Per row and block row j (the draft of position
    start_pos + 2 + j), int32 or F32 [rows, block]:
        target      the run's token there (-1 past its end)
        own, own_confidence   the drafter's own greedy chain and its confidence scores
        top         the argmax when the Markov input is the run's token before (the chain while every draft
                    before was accepted), and under it:
        coupled     the sample at the run's temperature with the noise the run's token was sampled with
        q_target    the drafter's probability of the target
        overlap     the sum over the vocabulary of min(backbone's probability, drafter's)
        confidence  the confidence score
    """
    tokens = run.tokens
    anchor = tokens[:, start_pos + 1]
    target = torch.full((tokens.size(0), block), -1, dtype=torch.int64)
    known = max(0, min(block, tokens.size(1) - (start_pos + 2)))
    target[:, :known] = tokens[:, start_pos + 2 : start_pos + 2 + known]
    h, pre, _ = drafter.stages(anchor, run.hidden(start_pos), start_pos, block)
    x, _, logits = drafter.rows(h, pre)
    own, _, _, own_confidence = drafter.greedy(x, logits, anchor)
    out = {"top": [], "coupled": [], "q_target": [], "overlap": []}
    embeds = []
    for j in range(block):
        before = anchor if j == 0 else target[:, j - 1].clamp_min(0)
        biased, embed = drafter.markov(logits, j, before)
        embeds.append(embed)
        out["top"].append(biased.argmax(dim=-1))
        if j >= known:
            out["coupled"].append(torch.full_like(anchor, -1))
            out["q_target"].append(torch.zeros(anchor.size(0)))
            out["overlap"].append(torch.zeros(anchor.size(0)))
            continue
        p, e = run.at(drafter, start_pos + 2 + j)
        q = probabilities(biased, run.temperature)
        out["coupled"].append((q / e).argmax(dim=-1))
        out["q_target"].append(q.gather(1, target[:, j : j + 1])[:, 0])
        out["overlap"].append(torch.minimum(p, q).sum(dim=-1))
    out = {name: torch.stack(rows, dim=1) for name, rows in out.items()}
    out.update(target=target, own=own, own_confidence=own_confidence,
               confidence=drafter.last.confidence_head(x, torch.stack(embeds, dim=1)))
    return {name: (t.int() if t.dtype == torch.int64 else t.float()) for name, t in out.items()}


class Picks:
    """The experts each stage's router picked in the last draft pass: [rows x block, 3] a stage."""

    def __init__(self, drafter):
        self.stages = [None] * len(drafter.blocks)
        for stage, block in enumerate(drafter.blocks):
            block.ffn.gate.register_forward_hook(lambda mod, args, out, stage=stage: self.put(stage, out[1]))

    def put(self, stage, experts):
        self.stages[stage] = experts.to(torch.int16).clone()


def follow(drafter, picks, run, last, directory, every):
    """Draft passes at every position from run.first to `last` (a position's main_x enters the rings only in its
    pass): the release's block at each, the other sizes at every `every`th. A file a CHUNK positions."""
    rows = run.tokens.size(0)
    done = sorted(glob.glob(os.path.join(directory, f"{run.name}-*.pt")))
    start_pos = run.first
    if done:
        saved = torch.load(done[-1])
        drafter.set_rings(saved["rings"])
        start_pos = saved["last"] + 1
        log(f"{run.name} resumes at position {start_pos}")
    release = drafter.ref.args.dspark_block_size
    while start_pos <= last:
        t0, first = time.time(), start_pos
        chunk = {block: {} for block in BLOCKS}
        positions = {block: [] for block in BLOCKS}
        chunk_picks = []
        for start_pos in range(first, min(first + CHUNK, last + 1)):
            for block in BLOCKS:
                if block != release and start_pos % every:
                    continue
                for name, tensor in score(drafter, run, start_pos, block).items():
                    chunk[block].setdefault(name, []).append(tensor)
                positions[block].append(start_pos)
                if block == release:
                    chunk_picks.append(torch.stack([s.view(rows, block, -1) for s in picks.stages]))
        results = {block: {name: torch.stack(tensors) for name, tensors in chunk[block].items()}
                   for block in BLOCKS if positions[block]}
        write(os.path.join(directory, f"{run.name}-{first:06d}.pt"),
              {"first": first, "last": start_pos, "positions": positions, "results": results,
               "picks": torch.stack(chunk_picks), "rings": drafter.rings(rows)})
        log(f"{run.name} positions {first} to {start_pos}: {time.time() - t0:.1f} s")
        start_pos += 1


def accept(args):
    source = args.streams or args.dir
    main = torch.load(os.path.join(source, "prefill.pt"))
    gen = torch.load(os.path.join(source, "gen.pt"))
    ids = main["ids"]
    texts, n = ids.shape
    steps = gen["hidden"].size(1)
    ref = reference(args, n, 2 * texts)
    drafter = Drafter(ref, variant_of(args.formats, ref), args.rings, args.park)
    picks = Picks(drafter)
    release = ref.args.dspark_block_size
    directory = os.path.join(args.dir, "accept")
    os.makedirs(directory, exist_ok=True)

    text = Run("text", ids, lambda p: main["hidden"][:, p : p + 1], lambda p: main["x"][:, p], 1,
               torch.zeros(texts, dtype=torch.bool), main)
    if not args.continuations:
        if not glob.glob(os.path.join(directory, "text-*.pt")):
            drafter.stages(ids[:, 1], main["hidden"][:, :1], 0, release)  # position 0 seeds
        follow(drafter, picks, text, n - 2, directory, args.every)

    def both(prompt, continued):
        return lambda p: prompt(p).repeat(2, *[1] * (prompt(p).dim() - 1)) if p < n else continued(p - n)

    continued = Run("gen", torch.cat([ids.repeat(2, 1), gen["tokens"]], dim=1),
                    both(text.hidden, lambda k: gen["hidden"][:, k : k + 1]), both(text.final, lambda k: gen["x"][:, k]),
                    n - 1, torch.arange(2 * texts) >= texts, main)
    if args.continuations and not glob.glob(os.path.join(directory, "gen-*.pt")):
        drafter.stages(ids[:, 1].repeat(2), main["hidden"][:, : n - 1].repeat(2, 1, 1), 0, release)
    elif not glob.glob(os.path.join(directory, "gen-*.pt")):
        rings = torch.load(sorted(glob.glob(os.path.join(directory, "text-*.pt")))[-1])["rings"]
        drafter.set_rings([ring.repeat(2, 1, 1) for ring in rings])
    follow(drafter, picks, continued, n + steps - 1, directory, 1)


# -- report --

EXPERTS = 128  # the release's dspark_n_routed_experts
DRAWS = 2048
USERS = (32, 64, 128, 192, 256)  # the configs' users; 5 block rows each a stage's pass
THRESHOLDS = (-1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0)  # confidence scores, not fitted to a run
TEAMS = 384
SLOTS = 32


def results(directory, run):
    """A run's files as one: {block: (positions [p], {name: [p, rows, block]})} and the picks [p, 3, rows, 5, 3]."""
    files = [torch.load(path) for path in sorted(glob.glob(os.path.join(directory, f"{run}-*.pt")))]
    if not files:
        raise ValueError(f"{directory}: no {run}-*.pt")
    out = {}
    for block in BLOCKS:
        parts = [f for f in files if block in f["results"]]
        positions = np.concatenate([np.array(f["positions"][block]) for f in parts])
        names = parts[0]["results"][block]
        out[block] = (positions, {name: torch.cat([f["results"][block][name] for f in parts]).numpy() for name in names})
    return out, torch.cat([f["picks"] for f in files]).numpy()


def accepted(hits):
    """Drafts accepted: the hits before the first miss. [..., block] of bool -> [...]."""
    return np.cumprod(hits, axis=-1).sum(axis=-1)


def tokens_a_verify(chances, rows):
    """Tokens a verify of `rows` rows (the anchor and rows - 1 drafts) per leading index: `chances` [..., block]
    are each draft's hit (bool) or its chance of one given the drafts before hit."""
    return 1 + np.cumprod(chances[..., : rows - 1].astype(np.float64), axis=-1).sum(axis=-1)


def spread(values):
    return f"{np.min(values):.2f} / {np.median(values):.2f} / {np.max(values):.2f}"


def table(header, lines):
    print("| " + " | ".join(header) + " |")
    print("|" + " --- |" * len(header))
    for line in lines:
        print("| " + " | ".join(str(cell) for cell in line) + " |")
    print()


def rule_lines(data, rows, select, rules):
    """A line a (block, rule): tokens a verify by verify rows, pooled over passes, then the least, median and
    most of the rows' own means with every draft of the block verified."""
    lines = []
    for block in BLOCKS:
        positions, r = data[block]
        keep = select(positions)
        for rule, chance in rules:
            c = chance(r)[keep][:, rows]
            cells = [f"{tokens_a_verify(c, v).mean():.2f}" if v - 1 <= block else "" for v in range(2, BLOCKS[-1] + 2)]
            lines.append([block, rule, int(keep.sum()) * c.shape[1], *cells,
                          spread(tokens_a_verify(c, block + 1).mean(axis=0))])
    return lines


def before_right(hits):
    """[passes, block] of bool: every draft before this one was a hit."""
    return np.concatenate([np.ones((len(hits), 1), bool), np.cumprod(hits, axis=1)[:, :-1].astype(bool)], axis=1)


def auc(scores, hits):
    order = np.argsort(scores, kind="stable")
    ranks = np.empty(len(scores))
    ranks[order] = np.arange(1, len(scores) + 1)
    right = hits.sum()
    return (ranks[hits].sum() - right * (right + 1) / 2) / max((len(hits) - right) * right, 1)


def looped(hits, drafts):
    """Tokens a verify when a step starts where the one before ended, over every first position: hits
    [positions, block] of one row."""
    n, tokens, verifies = accepted(hits[:, :drafts]), 0, 0
    for at in range(drafts + 1):
        while at < len(n):
            tokens += 1 + n[at]
            verifies += 1
            at += 1 + n[at]
    return tokens / verifies


def load(picks):
    """Each expert's share of the picks over the uniform share."""
    return np.bincount(picks.reshape(-1), minlength=EXPERTS) / picks.size * EXPERTS


def report(args):
    main = torch.load(os.path.join(args.dir, "prefill.pt"))
    names, (texts, n) = main["names"], main["ids"].shape
    directory = os.path.join(args.dir, "accept")
    gen, _ = results(directory, "gen")
    text, picks = results(directory, "text")
    release = 5
    steps = len(gen[release][0])
    greedy, sampled = np.arange(texts), np.arange(texts, 2 * texts)

    def hit(r):
        return r["top"] == r["target"]

    def coupled(r):
        return r["coupled"] == r["target"]

    def whole(positions):  # a continuation's passes whose every draft has a token to meet
        return positions + 1 + BLOCKS[-1] <= n + steps - 1

    def late(positions):  # a text's passes with full rings
        return (positions >= 128) & (positions + 1 + BLOCKS[-1] <= n - 1)

    own_noise = ("the drafter's own noise, drafts equal (expected)", lambda r: r["q_target"])
    overlap = ("accepted at min(1, p / q) (the overlap's product, approximate)", lambda r: r["overlap"])
    header = ["Block", "Rule", "Passes", *[f"{v} rows" for v in range(2, BLOCKS[-1] + 2)],
              "Rows' own, every draft: least / median / most"]
    print(f"Texts: {', '.join(names)}; {n} positions each, then {steps} draft passes along each one's greedy "
          f"continuation and along its continuation sampled at temperature {main['temperature']}.\n")
    print("Tokens a verify along the backbone's greedy continuations (exact: the output is the backbone's):\n")
    table(header, rule_lines(gen, greedy, whole, [("argmax, drafts equal", hit)]))
    print("Along its sampled continuations:\n")
    table(header, rule_lines(gen, sampled, whole,
                             [("the backbone's noise shared, drafts equal (exact)", coupled), own_noise, overlap]))
    print("Along the texts, a text taken as the backbone's sample (positions from 128):\n")
    table(header, rule_lines(text, greedy, late,
                             [("argmax against the text", hit),
                              ("noise drawn given the text's token, drafts equal", coupled), own_noise, overlap]))

    print("By draft, the release's block: the chance a draft is right when the drafts before were (in brackets: "
          "with the stream's token before it, the drafts before right or not):\n")
    lines = []
    for label, data, rows, chance, select in (("greedy continuations", gen, greedy, hit, whole),
                                               ("sampled, noise shared", gen, sampled, coupled, whole),
                                               ("texts, argmax", text, greedy, hit, late)):
        positions, r = data[release]
        c = chance(r)[select(positions)][:, rows].reshape(-1, release)
        first = before_right(c)
        lines.append([label, *[f"{c[first[:, j], j].mean():.3f} ({c[:, j].mean():.3f})" for j in range(release)]])
    table(["Stream", *[f"draft {j + 1}" for j in range(release)]], lines)

    positions, r = gen[release]
    keep = whole(positions)
    hits = hit(r)[keep]
    print("A step starting where the one before ended (greedy continuations, the release's block):\n")
    table(["Verify rows", "Tokens a verify over the texts: least / median / most", "Pooled over positions"],
          [[v, spread([looped(hits[:, row], v - 1) for row in greedy]),
            f"{tokens_a_verify(hits[:, greedy], v).mean():.2f}"] for v in range(2, release + 2)])

    print("The confidence score (greedy continuations, the release's block, the drafter's own chain):\n")
    own = (r["own"] == r["target"])[keep][:, greedy].reshape(-1, release)
    score = r["own_confidence"][keep][:, greedy].reshape(-1, release)
    first = before_right(own)
    table(["", *[f"draft {j + 1}" for j in range(release)]],
          [["AUC of right against wrong, the drafts before right",
            *[f"{auc(score[first[:, j], j], own[first[:, j], j]):.3f}" for j in range(release)]],
           ["median score, right / wrong",
            *[f"{np.median(score[first[:, j] & own[:, j], j]):.1f} / {np.median(score[first[:, j] & ~own[:, j], j]):.1f}"
              for j in range(release)]]])
    lines = []
    policies = [(f"the first {k}", np.full(len(own), k)) for k in range(3, release + 1)]
    policies += [(f"the drafts before the first score under {threshold}", accepted(score >= threshold))
                 for threshold in THRESHOLDS]
    for label, sent in policies:
        tokens = 1 + np.minimum(accepted(own), sent)
        lines.append([label, f"{1 + sent.mean():.2f}", f"{tokens.mean():.2f}",
                      f"{tokens.mean() / (1 + sent.mean()):.3f}", spread(tokens.reshape(-1, texts).mean(axis=0)),
                      spread((1 + sent).reshape(-1, texts).mean(axis=0))])
    table(["Drafts verified", "Verify rows, mean", "Tokens a verify", "Tokens a row",
           "Tokens a verify by text: least / median / most", "Verify rows by text"], lines)

    if picks.max() >= EXPERTS:
        raise ValueError(f"a pick of expert {picks.max()}: the drafter has {EXPERTS}")
    stages, top = picks.shape[1], picks.shape[-1]
    picks = picks[127:]  # full rings
    print(f"The stages' routers along the texts ({picks.shape[0]} positions x {texts} texts x {release} block rows; "
          f"{EXPERTS} experts, top {top}; a load is an expert's share of the rows over the uniform {top}/{EXPERTS}):\n")
    lines = []
    for stage in range(stages):
        p = picks[:, stage]
        loads = np.sort(load(p))[::-1]
        by_text = [load(p[:, t]).max() for t in range(texts)]
        halves = [np.corrcoef(load(p[: len(p) // 2, t]), load(p[len(p) // 2 :, t]))[0, 1] for t in range(texts)]
        pairs = [np.corrcoef(load(p[:, a]), load(p[:, b]))[0, 1] for a in range(texts) for b in range(a)]
        lines.append([stage, f"{loads[0]:.1f}", f"{loads[:8].mean():.1f}", int((loads == 0).sum()),
                      f"{load(p[:, :, 0]).max():.1f}", f"{load(p[:, :, 1:]).max():.1f}", spread(by_text),
                      f"{np.median(halves):.2f}", f"{np.median(pairs):.2f}"])
    table(["Stage", "Hottest expert", "Hottest 8, mean", "Never picked", "Hottest, the anchor's row",
           "Hottest, the noise rows", "Hottest by text: least / median / most",
           "A text's halves, correlation (median)", "Two texts, correlation (median)"], lines)
    rng = np.random.default_rng(1)
    lines = []
    for users in USERS:
        worst, teams = [], []
        for _ in range(DRAWS):
            drawn = picks[rng.integers(0, len(picks), users), :, rng.integers(0, texts, users)]
            counts = np.stack([np.bincount(drawn[:, stage].reshape(-1), minlength=EXPERTS) for stage in range(stages)])
            worst.append(counts.max(axis=1))
            teams.append(np.ceil(counts / SLOTS).sum(axis=1))
        worst, teams = np.array(worst), np.array(teams)
        lines.append([users, users * release, f"{users * release * top / EXPERTS:.0f}",
                      *[f"{np.median(worst[:, s]):.0f}, {np.quantile(worst[:, s], 0.99):.0f}, {worst[:, s].max()}"
                        for s in range(stages)],
                      f"{np.median(worst.max(axis=1)) / (users * release) * 100:.0f}%",
                      *[f"{parts * np.median(teams.max(axis=1)):.0f}, {parts * np.quantile(teams.max(axis=1), 0.99):.0f}"
                        for parts in (1, 2, 3)]])
    table(["Users", "Block rows", "Uniform rows an expert",
           *[f"Stage {s}: the worst expert's rows, median, p99, most" for s in range(stages)],
           "The worst expert's share of a pass's rows, median",
           *[f"Teams a pass (of {TEAMS}) at {SLOTS} slots, a team streaming {part} expert: median, p99"
             for part in ("a whole", "half an", "a third of an")]], lines)


def compare(args):
    header = ["Run", "Greedy: 4 rows", "5 rows", "6 rows", "Sampled, noise shared: 4 rows", "5 rows", "6 rows",
              "Standard error over the texts, 6 rows: greedy, sampled"]
    lines = []
    for entry in args.dirs:
        label, directory = entry.split("=", 1)
        gen, _ = results(os.path.join(directory, "accept"), "gen")
        positions, r = gen[5]
        texts = r["top"].shape[1] // 2  # a text's greedy row, then its sampled row
        keep = positions + 1 + BLOCKS[-1] <= positions.max() + 1  # every draft has a token to meet
        cells, errors = [], []
        for rows, chance in ((np.arange(texts), r["top"] == r["target"]),
                             (np.arange(texts, 2 * texts), r["coupled"] == r["target"])):
            c = chance[keep][:, rows]
            cells += [f"{tokens_a_verify(c, v).mean():.2f}" for v in (4, 5, 6)]
            own = tokens_a_verify(c, 6).mean(axis=0)
            errors.append(f"{own.std(ddof=1) / len(own) ** 0.5:.2f}")
        lines.append([f"{label} ({int(keep.sum())} positions x {texts} texts)", *cells, ", ".join(errors)])
    table(header, lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["dump", "streams", "accept", "report", "drift", "compare"])
    ap.add_argument("--ckpt", help="the release's directory")
    ap.add_argument("--dir", help="streams, accept, report: the run's directory")
    ap.add_argument("--text", help="dump: a UTF-8 file")
    ap.add_argument("--texts", nargs="+", help="streams: UTF-8 files, each NAME=FILE")
    ap.add_argument("--out", help="dump: the .safetensors to write; drift: one for its own records")
    ap.add_argument("--dump", help="drift: a dump of this tool's")
    ap.add_argument("--dirs", nargs="+", help="compare: runs' directories, each LABEL=DIR")
    ap.add_argument("--formats", choices=list(FORMATS), default="shipped",
                    help="streams: the backbone's formats; accept: the drafter's")
    ap.add_argument("--streams", help="accept: the run whose streams are followed (--dir's own without it)")
    ap.add_argument("--rings", choices=RINGS, default="release", help="accept, drift: how a ring's rows are made")
    ap.add_argument("--park", choices=PARKS, default="bf16", help="accept, drift: how the park holds a ring's rows")
    ap.add_argument("--continuations", action="store_true", help="accept: the continuations only")
    ap.add_argument("--tokens", type=int, help="dump, streams: the prompt's length, BOS included")
    ap.add_argument("--steps", type=int, help="dump, streams: decode steps after the prompt")
    ap.add_argument("--block", type=int, default=5, help="dump: the draft block's rows (the release's: 5)")
    ap.add_argument("--temperature", type=float, default=1.0, help="streams: the sampled rows' (the release's: 1)")
    ap.add_argument("--seed", type=int, default=33377335, help="streams: the sampled rows' noise")
    ap.add_argument("--every", type=int, default=4, help="accept: along the texts, blocks of 4 and 6 at every "
                    "EVERYth position")
    ap.add_argument("--layers", type=int, help="a smoke test: the backbone's first layers only, the drafter "
                    "reading the last of them")
    ap.add_argument("--token-map", default=R.TOKEN_MAP)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--cache-gb", type=float, default=64)
    args = ap.parse_args()
    required = {"dump": ("ckpt", "text", "out", "tokens", "steps"),
                "streams": ("ckpt", "dir", "tokens", "steps", "texts"), "accept": ("ckpt", "dir"),
                "report": ("dir",), "drift": ("ckpt", "dump"), "compare": ("dirs",)}[args.cmd]
    if any(getattr(args, name) is None for name in required):
        ap.error(f"{args.cmd} takes --{', --'.join(required)}")
    torch.set_num_threads(args.threads)
    {"dump": dump, "streams": streams, "accept": accept, "report": report, "drift": drift,
     "compare": compare}[args.cmd](args)


if __name__ == "__main__":
    main()

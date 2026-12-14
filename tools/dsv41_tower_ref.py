#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Reference rows of DeepSeek-V4.1-Flash's image tower and aligner, by the release's own code on the CPU.

The checkpoint's inference/vision.py and image_processor.py are imported as they are; the weights
(vision.*, aligner.*, image_start/end/newline) are read once from the shards and kept in
OUT/tower-weights.safetensors, in the dtypes the release ships. Each test image is made here (no
downloads) and goes through the release's load_image; the case `tiny` is a patch grid too small for
load_image's resize plan, cut by load_image's own last lines.

One .safetensors a case (tt-lab's reader opens it, src/common/safetensors.h):

    patches            [n, 588] BF16     load_image's patches, flattened as PatchEmbed does
    grid               [4] I32           n_vit_h, n_vit_w, n_llm_h, n_llm_w
    x0                 [n, 1024] BF16    the patch embed's output
    block.N.out        [n, 1024] BF16    block N's output (the blocks in --blocks, default all)
    block.N.<part>     norm1, qkv, attn (the core's output, wo's input), wo, norm2, w1, w2 (--parts blocks)
    tower              [n, 1024] BF16    the final norm's output
    aligner.w1         [tokens, 5120]    w1's output before the GELU
    rows               [tokens, 5120]    the aligner's rows, row-major: the span's IMAGE slots
    span               [span, 5120]      the whole span as merge_image_embeddings writes it
    types              [span] I32        the span's token types (image_processor's)

    python3 -I dsv41_tower_ref.py --ckpt RELEASE --out TOWER_DIR --pylib DIR_WITH_PILLOW

--png DIR writes the cases' images as DIR/CASE.png, the bytes load_image is given here, and runs nothing: a
request's image whose span the case's file holds.

    python3 -I dsv41_tower_ref.py --png DIR --cases photo,big --pylib DIR_WITH_PILLOW
"""
import argparse
import copy
import hashlib
import io
import json
import os
import struct
import sys
import types

import numpy as np
import torch

DTYPES = {torch.bfloat16: "BF16", torch.float32: "F32", torch.int32: "I32"}
PREFIXES = ("vision.", "aligner.", "image_start", "image_end", "image_newline")
# A row under this cosine to the other run's is far from it (tt_npf_tower.cpp's tower_far_cosine).
FAR_COSINE = 0.99


def save_safetensors(path, tensors):
    header, offset, blobs = {}, 0, []
    for name, t in tensors.items():
        t = t.detach().contiguous()
        blob = t.view(torch.uint8).numpy().tobytes() if t.numel() else b""
        header[name] = {"dtype": DTYPES[t.dtype], "shape": list(t.shape), "data_offsets": [offset, offset + len(blob)]}
        offset += len(blob)
        blobs.append(blob)
    text = json.dumps(header, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 8)
    with open(path + ".tmp", "wb") as f:
        f.write(struct.pack("<Q", len(text)))
        f.write(text)
        for blob in blobs:
            f.write(blob)
    os.replace(path + ".tmp", path)


def load_weights(ckpt, cache):
    """The tower's tensors as shipped: from `cache` when it is there, else from the shards, once."""
    from safetensors import safe_open

    if os.path.exists(cache):
        with safe_open(cache, framework="pt") as f:
            return {k: f.get_tensor(k) for k in f.keys()}
    index = json.load(open(os.path.join(ckpt, "model.safetensors.index.json")))["weight_map"]
    by_shard = {}
    for name, shard in index.items():
        if name.startswith(PREFIXES):
            by_shard.setdefault(shard, []).append(name)
    weights = {}
    for shard, names in sorted(by_shard.items()):
        with safe_open(os.path.join(ckpt, shard), framework="pt") as f:
            for name in names:
                weights[name] = f.get_tensor(name).clone()
    save_safetensors(cache, weights)
    return weights


def synthetic_image(width, height, seed):
    """Gradients, a texture and blocks of noise, RGB uint8."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:height, 0:width].astype(np.float32)
    r = 255 * x / max(width - 1, 1)
    g = 255 * y / max(height - 1, 1)
    b = 127.5 + 127.5 * np.sin(x / 9.0 + seed) * np.cos(y / 13.0)
    image = np.stack([r, g, b], axis=-1)
    blocks = rng.integers(0, 256, size=((height + 31) // 32, (width + 31) // 32, 3)).astype(np.float32)
    noise = np.kron(blocks, np.ones((32, 32, 1), dtype=np.float32))[:height, :width]
    fine = rng.integers(-24, 25, size=(height, width, 3)).astype(np.float32)
    mask = ((x // 96 + y // 96) % 3 == 0)[..., None]
    return np.clip(np.where(mask, noise, image) + fine, 0, 255).astype(np.uint8)


def text_image(width, height, seed):
    """Dark strokes in lines on a light page, as text looks, RGB uint8."""
    rng = np.random.default_rng(seed)
    image = np.full((height, width, 3), 244, dtype=np.uint8)
    for top in range(12, height - 20, 26):
        x = 16
        while x < width - 24:
            w, h, shade = int(rng.integers(3, 14)), int(rng.integers(8, 18)), int(rng.integers(10, 70))
            kind = int(rng.integers(0, 4))
            if kind == 0:
                image[top : top + h, x : x + 2] = shade
            elif kind == 1:
                image[top + h // 2 : top + h // 2 + 2, x : x + w] = shade
            elif kind == 2:
                image[top : top + h, x : x + 2] = shade
                image[top : top + 2, x : x + w] = shade
                image[top + h - 2 : top + h, x : x + w] = shade
            x += w + int(rng.integers(2, 5)) + (12 if kind == 3 else 0)
    return image


def shapes_image(width, height, seed):
    """Discs, boxes and lines over a soft gradient, RGB uint8."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:height, 0:width].astype(np.float32)
    image = np.stack([120 + 80 * x / width, 140 + 60 * y / height, 180 - 70 * x / width], axis=-1)
    for i in range(24):
        cx, cy = float(rng.integers(0, width)), float(rng.integers(0, height))
        r = float(rng.integers(10, min(width, height) // 5))
        if i % 3 == 0:
            mask = (x - cx) ** 2 + (y - cy) ** 2 < r * r
        elif i % 3 == 1:
            mask = (np.abs(x - cx) < r) & (np.abs(y - cy) < r / 2 + 4)
        else:
            mask = np.abs((x - cx) * np.sin(i) + (y - cy) * np.cos(i)) < 3
        image[mask] = rng.integers(0, 256, size=3).astype(np.float32)
    return np.clip(image, 0, 255).astype(np.uint8)


def photo_image(width, height, seed):
    """Smooth fields of several scales under a soft horizon and a little grain, as a photo's tones, RGB uint8."""
    rng = np.random.default_rng(seed)
    image = np.zeros((height, width, 3), dtype=np.float32)
    for scale in (256, 96, 32, 8):
        coarse = rng.random((height // scale + 3, width // scale + 3, 3)).astype(np.float32)
        yy, xx = np.arange(height) / scale, np.arange(width) / scale
        y0, x0 = yy.astype(int), xx.astype(int)
        fy, fx = (yy - y0)[:, None, None], (xx - x0)[None, :, None]
        image += scale**0.5 * (
            coarse[y0][:, x0] * (1 - fy) * (1 - fx)
            + coarse[y0 + 1][:, x0] * fy * (1 - fx)
            + coarse[y0][:, x0 + 1] * (1 - fy) * fx
            + coarse[y0 + 1][:, x0 + 1] * fy * fx
        )
    image *= 255 / image.max()
    horizon = 1 / (1 + np.exp(-(np.arange(height, dtype=np.float32) - 0.6 * height) / 6))
    image = image * (0.55 + 0.45 * horizon[:, None, None]) + rng.normal(0, 3, image.shape)
    return np.clip(image, 0, 255).astype(np.uint8)


def row_distance(got, want):
    """Rows' relative error and cosine to `want`'s: the mean error, the worst error, the worst cosine and the rows
    under FAR_COSINE."""
    got, want = got.double().flatten(1), want.double().flatten(1)
    error = (got - want).norm(dim=1) / want.norm(dim=1)
    cosine = (got * want).sum(1) / (got.norm(dim=1) * want.norm(dim=1))
    return error.mean().item(), error.max().item(), cosine.min().item(), int((cosine < FAR_COSINE).sum())


def direct_patches(image, p):
    """load_image's last lines on an image already a whole patch grid."""
    n_h, n_w = image.shape[0] // p, image.shape[1] // p
    x = torch.from_numpy(np.asarray(image, dtype=np.float32)).permute(2, 0, 1) / 255
    x = ((x - 0.5) / 0.5).to(torch.bfloat16)
    patches = x.reshape(3, n_h, p, n_w, p).permute(1, 3, 0, 2, 4).reshape(n_h * n_w, 3, p, p)
    return patches, n_h, n_w


# A case's image, but tiny's, which is cut as patches.
IMAGES = {
    "sq546": lambda: synthetic_image(546, 546, 2),
    "wide1024": lambda: synthetic_image(1024, 768, 3),
    "text": lambda: text_image(900, 640, 4),
    "shapes": lambda: shapes_image(640, 640, 5),
    "photo": lambda: photo_image(800, 600, 6),
    "big": lambda: synthetic_image(1344, 1344, 7),
}


def png_bytes(image):
    from PIL import Image

    buffer = io.BytesIO()
    Image.fromarray(image).save(buffer, format="PNG")
    return buffer.getvalue()


def write_pngs(directory, cases):
    os.makedirs(directory, exist_ok=True)
    for case in cases:
        data = png_bytes(IMAGES[case]())
        with open(os.path.join(directory, f"{case}.png"), "wb") as f:
            f.write(data)
        print(f"{case}.png {len(data)} bytes, sha256 {hashlib.sha256(data).hexdigest()}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt")
    ap.add_argument("--out")
    ap.add_argument("--png", help="write the cases' images to this directory and stop")
    ap.add_argument("--pylib", help="a directory with Pillow, when the interpreter has none")
    ap.add_argument("--cases", default="tiny,sq546,wide1024")
    ap.add_argument(
        "--float",
        action="store_true",
        help="also the same weights and patches in float32, its tensors rounded to BF16 as CASE-f32.safetensors",
    )
    ap.add_argument("--blocks", default="all", help="blocks whose outputs are kept: all, or a list")
    ap.add_argument("--parts", default="0,31", help="blocks whose parts are kept")
    ap.add_argument("--threads", type=int, default=16)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    if a.pylib:
        sys.path.insert(0, a.pylib)
    if a.png:
        write_pngs(a.png, a.cases.split(","))
        return
    if not a.ckpt or not a.out:
        ap.error("--ckpt and --out are required")
    sys.path.insert(0, os.path.join(a.ckpt, "inference"))
    import image_processor as I  # noqa: E402
    import vision as V  # noqa: E402

    config = json.load(open(os.path.join(a.ckpt, "inference", "config.json")))
    args = types.SimpleNamespace(**config)
    os.makedirs(a.out, exist_ok=True)
    weights = load_weights(a.ckpt, os.path.join(a.out, "tower-weights.safetensors"))
    for name in sorted(weights):
        if not name.startswith("vision.blocks.") or name.startswith("vision.blocks.0."):
            print(f"{name} {list(weights[name].shape)} {DTYPES.get(weights[name].dtype, weights[name].dtype)}")

    vit, aligner = V.ViT(args), V.Aligner(args)
    vit.load_state_dict({k[len("vision.") :]: v for k, v in weights.items() if k.startswith("vision.")}, assign=True)
    aligner.load_state_dict(
        {k[len("aligner.") :]: v for k, v in weights.items() if k.startswith("aligner.")}, assign=True
    )
    vit.eval()
    aligner.eval()
    p, ratio = args.vision_patch_size, args.vision_downsample_ratio

    cases = {"tiny": lambda: (*direct_patches(synthetic_image(8 * p, 7 * p, 1), p), 3, 3)}
    for name, make in IMAGES.items():
        cases[name] = lambda make=make: I.load_image({"data": png_bytes(make())}, args)
    models = {"": (vit, aligner)}
    if a.float:
        models["-f32"] = (copy.deepcopy(vit).float(), copy.deepcopy(aligner).float())
    keep_parts = {int(b) for b in a.parts.split(",") if b}
    keep_blocks = None if a.blocks == "all" else {int(b) for b in a.blocks.split(",") if b}
    for case in a.cases.split(","):
        patches, n_h, n_w, llm_h, llm_w = cases[case]()
        assert (llm_h, llm_w) == (-(-n_h // ratio), -(-n_w // ratio))
        runs = {}
        for suffix, (tower_model, aligner_model) in models.items():
            x = patches if not suffix else patches.float()
            out = {}
            hooks = []

            def keep(module, name):
                hooks.append(module.register_forward_hook(lambda mod, inputs, output: out.__setitem__(name, output)))

            keep(tower_model.patch_embed, "x0")
            keep(aligner_model.w1, "aligner.w1")
            for b, block in enumerate(tower_model.blocks):
                if keep_blocks is None or b in keep_blocks:
                    keep(block, f"block.{b}.out")
                if b in keep_parts:
                    keep(block.norm1, f"block.{b}.norm1")
                    keep(block.attn.wqkv, f"block.{b}.qkv")
                    hooks.append(
                        block.attn.wo.register_forward_hook(
                            lambda mod, inputs, output, b=b: out.update(
                                {f"block.{b}.attn": inputs[0], f"block.{b}.wo": output}
                            )
                        )
                    )
                    keep(block.norm2, f"block.{b}.norm2")
                    keep(block.mlp.w1, f"block.{b}.w1")
                    keep(block.mlp.w2, f"block.{b}.w2")
            with torch.inference_mode():
                tower = tower_model(x, n_h, n_w)
                rows = aligner_model(tower, n_h, n_w)
                # model.py's merge_image_embeddings on a span of its own.
                token_types = I.image_token_types(llm_h, llm_w)
                span = torch.zeros(token_types.numel(), args.dim, dtype=torch.bfloat16)
                span[token_types == I.IMAGE_START] = weights["image_start"].to(span.dtype)
                span[token_types == I.IMAGE_END] = weights["image_end"].to(span.dtype)
                span[token_types == I.IMAGE_NEW_LINE] = weights["image_newline"].to(span.dtype)
                span[token_types == I.IMAGE] = rows.to(span.dtype)
            for hook in hooks:
                hook.remove()
            out.update({"tower": tower, "rows": rows})
            runs[suffix] = {k: v.clone() for k, v in out.items()}
            saved = {k: v.to(torch.bfloat16) for k, v in runs[suffix].items()}
            saved.update(
                {
                    "patches": patches.flatten(1),
                    "grid": torch.tensor([n_h, n_w, llm_h, llm_w], dtype=torch.int32),
                    "span": span,
                    "types": token_types.to(torch.int32),
                }
            )
            save_safetensors(os.path.join(a.out, f"{case}{suffix}.safetensors"), saved)
            print(
                f"{case}{suffix}: {n_h} x {n_w} = {patches.size(0)} patches, {llm_h} x {llm_w} tokens, "
                f"span {span.size(0)}; rows {list(rows.shape)} {DTYPES[rows.dtype]}, "
                f"rms {rows.float().square().mean().sqrt().item():.4f}",
                flush=True,
            )
        if a.float:
            for name in [f"block.{b}.out" for b in range(len(vit.blocks))] + ["tower", "rows"]:
                if name in runs[""]:
                    mean, worst, cosine, far = row_distance(runs[""][name], runs["-f32"][name])
                    print(
                        f"{case} {name}, BF16 against float32: a row's relative error {mean:.4f} mean, "
                        f"{worst:.4f} worst, cosine {cosine:.6f} worst, {far} of {runs[''][name].size(0)} rows "
                        f"under {FAR_COSINE}",
                        flush=True,
                    )


if __name__ == "__main__":
    main()

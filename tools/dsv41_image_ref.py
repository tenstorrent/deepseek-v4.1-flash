#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Reference cases for the image decode, resize and patches (src/vision/dsv41_image.h), by the release's own code.

Every image is made here (no downloads): the tower reference's four kinds at many sizes, saved as JPEG by
Pillow (qualities, chroma at 4:4:4, 4:2:2 and 4:2:0, baseline and progressive, optimized tables, restart
intervals, grey) and as PNG by Pillow and by this file's own writer (every colour type and depth, both
interlaces, every filter). A case's line of OUT/cases.txt, for `tt-lab dsv41-image-check OUT`:

    FILE WIDTH HEIGHT PIXELS N_H N_W T_H T_W PATCHES

PIXELS is the SHA-256 of Image.open(FILE).convert("RGB")'s bytes, and PATCHES that of the release's load_image
patches' BF16 bytes; the four numbers are its patch grid and its token grid.

    python3 -I dsv41_image_ref.py --release RELEASE --out OUT --pylib DIR_WITH_NUMPY_PILLOW_AND_TORCH

--fixture FILE writes the host test's cases: the smallest images' lines with the
file's base64 in place of its name, and `plan WIDTH HEIGHT N_H N_W T_H T_W` lines, the release's plan of a size.
"""
import argparse
import base64
import hashlib
import io
import json
import os
import struct
import sys
import types
import zlib

# The interpreter may have no numpy of its own: the library directory is on the path before the first import of it.
if "--pylib" in sys.argv[:-1]:
    sys.path.insert(0, sys.argv[sys.argv.index("--pylib") + 1])

import numpy as np  # noqa: E402


PASSES = [(0, 0, 8, 8), (4, 0, 8, 8), (0, 4, 4, 8), (2, 0, 4, 4), (0, 2, 2, 4), (1, 0, 2, 2), (0, 1, 1, 2)]


def filtered(rows, pixel_bytes, rng):
    """Scanlines with a filter each, the five in turn from a random one."""
    out, before = bytearray(), None
    for y, row in enumerate(rows):
        kind = (y + int(rng.integers(0, 5))) % 5
        line = bytearray(len(row))
        for i, v in enumerate(row):
            left = row[i - pixel_bytes] if i >= pixel_bytes else 0
            up = before[i] if before is not None else 0
            corner = before[i - pixel_bytes] if before is not None and i >= pixel_bytes else 0
            p = left + up - corner
            pa, pb, pc = abs(p - left), abs(p - up), abs(p - corner)
            paeth = left if pa <= pb and pa <= pc else up if pb <= pc else corner
            line[i] = (v - (0, left, up, (left + up) // 2, paeth)[kind]) & 255
        out.append(kind)
        out += line
        before = row
    return bytes(out)


def packed_rows(samples, depth):
    """samples [h, w, channels] of `depth` bits as scanlines' bytes."""
    h, w, channels = samples.shape
    if depth == 16:
        return [samples[y].astype(">u2").tobytes() for y in range(h)]
    if depth == 8:
        return [samples[y].astype(np.uint8).tobytes() for y in range(h)]
    rows = []
    for y in range(h):
        bits = np.unpackbits(samples[y].astype(np.uint8).reshape(-1, 1), axis=1)[:, 8 - depth :].reshape(-1)
        rows.append(np.packbits(bits).tobytes())
    return rows


def write_png(samples, colour, depth, interlace, palette, rng):
    """A PNG of samples [h, w, channels] by this file's own writer."""
    h, w, channels = samples.shape

    def chunk(kind, body):
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))

    raw = b""
    pixel_bytes = max(1, channels * depth // 8)
    for x0, y0, dx, dy in PASSES if interlace else [(0, 0, 1, 1)]:
        part = samples[y0::dy, x0::dx]
        if part.shape[0] and part.shape[1]:
            raw += filtered(packed_rows(part, depth), pixel_bytes, rng)
    data = zlib.compress(raw, 6)
    cut = max(1, len(data) // 3)
    out = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, depth, colour, 0, 0, interlace))
    out += chunk(b"gAMA", struct.pack(">I", 45455))
    if palette is not None:
        out += chunk(b"PLTE", palette.astype(np.uint8).tobytes())
    out += chunk(b"IDAT", data[:cut]) + chunk(b"IDAT", data[cut:]) + chunk(b"IEND", b"")
    return out


def png_forms(rgb, rng, wanted):
    """The image in every PNG colour type and depth, each plain and interlaced: the forms `wanted` takes by name."""
    h, w, _ = rgb.shape
    grey = rgb[..., :1].astype(np.uint32)
    alpha = rng.integers(0, 256, size=(h, w, 1)).astype(np.uint32)
    wide = rgb.astype(np.uint32) * 257 ^ rng.integers(0, 256, size=rgb.shape).astype(np.uint32)
    forms = {
        "rgb8": (rgb, 2, 8, None),
        "rgba8": (np.concatenate([rgb, alpha], axis=2), 6, 8, None),
        "rgb16": (wide, 2, 16, None),
        "rgba16": (np.concatenate([wide, alpha * 257], axis=2), 6, 16, None),
        "grey8": (grey, 0, 8, None),
        "grey16": (grey * 3, 0, 16, None),
        "greya8": (np.concatenate([grey, alpha], axis=2), 4, 8, None),
        "greya16": (np.concatenate([grey * 257 + 3, alpha * 257], axis=2), 4, 16, None),
    }
    for depth in (1, 2, 4):
        forms[f"grey{depth}"] = (grey >> (8 - depth), 0, depth, None)
    for depth in (1, 2, 4, 8):
        palette = rng.integers(0, 256, size=(1 << depth, 3))
        forms[f"pal{depth}"] = (grey >> (8 - depth), 3, depth, palette)
    for name, (samples, colour, depth, palette) in forms.items():
        for interlace in (0, 1):
            if wanted(f"{name}-i{interlace}.png"):
                yield f"{name}-i{interlace}.png", write_png(samples, colour, depth, interlace, palette, rng)


def jpeg_forms(rgb, Image):
    """The image as Pillow's JPEGs: chroma sampling, quality, progressive, optimized, restarts, grey."""
    image = Image.fromarray(rgb)
    options = [
        dict(quality=75, subsampling=0),
        dict(quality=75, subsampling=1),
        dict(quality=75, subsampling=2),
        dict(quality=30, subsampling=2, optimize=True),
        dict(quality=95, subsampling=2),
        dict(quality=85, subsampling=2, progressive=True),
        dict(quality=60, subsampling=1, progressive=True, optimize=True),
        dict(quality=90, subsampling=0, progressive=True),
        dict(quality=80, subsampling=2, restart_marker_blocks=3),
        dict(quality=80, subsampling=1, restart_marker_rows=1, progressive=True),
    ]
    for i, option in enumerate(options):
        buffer = io.BytesIO()
        try:
            image.save(buffer, format="JPEG", **option)
        except OSError as e:
            # Pillow's encoder has no room for some forms of some sizes: not a case.
            print(f"not saved: {image.width} x {image.height} {option}: {e}", flush=True)
            continue
        yield f"o{i}.jpg", buffer.getvalue()
    for progressive in (False, True):
        buffer = io.BytesIO()
        image.convert("L").save(buffer, format="JPEG", quality=70, progressive=progressive)
        yield f"grey-p{int(progressive)}.jpg", buffer.getvalue()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", required=True, help="the release's directory (its inference/ is imported)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--pylib", help="a directory with numpy, Pillow and torch, when the interpreter has none")
    ap.add_argument("--fixture", help="write the host test's cases here")
    a = ap.parse_args()
    sys.path.insert(0, os.path.join(a.release, "inference"))
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import PIL  # noqa: E402
    import torch  # noqa: E402
    from PIL import Image  # noqa: E402

    import dsv41_tower_ref as T  # noqa: E402
    import image_processor as I  # noqa: E402

    args = types.SimpleNamespace(**json.load(open(os.path.join(a.release, "inference", "config.json"))))
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(41)
    makers = [T.synthetic_image, T.text_image, T.shapes_image, T.photo_image]
    # Small and odd sizes (an MCU's and a patch's edges, the upscale), common ones, thin ones (the plan's shrink
    # and its one-row and one-column ends) and one past the largest patch grid.
    small = [(1, 1), (2, 2), (3, 5), (8, 8), (9, 17), (16, 16), (17, 33), (31, 14), (64, 48), (100, 75), (227, 131)]
    sizes = [(320, 240), (546, 546), (640, 480), (800, 600), (1024, 768), (1344, 1344), (1920, 1080), (2000, 1500)]
    thin = [(1800, 40), (40, 1800), (4000, 30), (25, 3000), (6000, 4), (3, 5000)]
    lines = []

    def case(name, data):
        with open(os.path.join(a.out, name), "wb") as f:
            f.write(data)
        with Image.open(io.BytesIO(data)) as source:
            image = source.convert("RGB")
        pixels = np.asarray(image, dtype=np.uint8).tobytes()
        patches, n_h, n_w, t_h, t_w = I.load_image({"data": data}, args)
        laid = patches.flatten(1).contiguous().view(torch.uint8).numpy().tobytes()
        lines.append(
            f"{name} {image.width} {image.height} {hashlib.sha256(pixels).hexdigest()} {n_h} {n_w} {t_h} {t_w} {hashlib.sha256(laid).hexdigest()}"
        )

    for i, (w, h) in enumerate(small + sizes + thin):
        rgb = makers[i % len(makers)](w, h, 100 + i) if min(w, h) >= 64 else rng.integers(0, 256, (h, w, 3)).astype(np.uint8)
        whole = (w, h) in small or i % 4 == 0
        for name, data in jpeg_forms(rgb, Image):
            if whole or name in ("o2.jpg", "o5.jpg"):
                case(f"s{w}x{h}-{name}", data)
        few = ("rgb8-i0.png", "rgba8-i1.png", "pal8-i0.png") if w * h <= 1 << 17 else ()
        for name, data in png_forms(rgb, rng, lambda name: (w, h) in small[:8] or name in few):
            case(f"s{w}x{h}-{name}", data)
        buffer = io.BytesIO()
        Image.fromarray(rgb).save(buffer, format="PNG", optimize=bool(i % 2))
        case(f"s{w}x{h}-pillow.png", buffer.getvalue())
    with open(os.path.join(a.out, "cases.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"{len(lines)} cases under {a.out}, by Pillow {PIL.__version__} and torch {torch.__version__}")
    if a.fixture:
        write_fixture(a.fixture, a.out, lines, small + sizes + thin, lambda w, h: I.plan_image_grid(w, h, args))


def write_fixture(path, out, lines, sizes, plan):
    """The host test's cases: every form of two small sizes, the JPEGs of a third, and plans of many sizes."""
    rng = np.random.default_rng(43)
    with open(path, "w") as f:
        for line in lines:
            name, rest = line.split(" ", 1)
            if name.startswith(("s3x5-", "s9x17-")) or name.startswith("s17x33-") and name.endswith(".jpg"):
                with open(os.path.join(out, name), "rb") as image:
                    f.write(f"{name} {base64.b64encode(image.read()).decode()} {rest}\n")
        edges = [(w, h) for w in (1, 13, 14, 15, 543, 544, 545) for h in (1, 14, 544, 545, 20000)]
        some = [(int(w), int(h)) for w, h in np.exp(rng.uniform(0, np.log(12000), (400, 2)))]
        for w, h in sizes + edges + some:
            t_h, t_w, best_h, best_w = plan(w, h)
            f.write(f"plan {w} {h} {best_h // 14} {best_w // 14} {t_h} {t_w}\n")


if __name__ == "__main__":
    main()

# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Fetch the public 1214 safetensors into the current staging directory, without auth."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import re
import time
import urllib.request

MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1214"
REVISION = "8108c1f477ea07125394e8be834696f6f9b13cfe"


def manifest(data):
    if data["id"] != MODEL or data["sha"] != REVISION:
        raise ValueError("unexpected model or revision")
    parts = {}
    for entry in data["siblings"]:
        name = entry["rfilename"]
        if not name.endswith(".safetensors"):
            continue
        lfs = entry["lfs"]
        if (not re.fullmatch(r"model-\d{5}-of-00048\.safetensors", name) or name in parts or
                entry["size"] != lfs["size"] or not 0 < entry["size"] < 100*2**30 or
                not re.fullmatch("[0-9a-f]{64}", lfs["sha256"])):
            raise ValueError("invalid shard")
        parts[name] = entry["size"], lfs["sha256"]
    if set(parts) != {f"model-{i:05d}-of-00048.safetensors" for i in range(1, 49)}:
        raise ValueError("incomplete shard set")
    return parts


def matches(path, digest):
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(4 << 20):
            h.update(chunk)
    return h.hexdigest() == digest


def fetch(root, name, size, digest):
    dst = Path(name)
    tmp = dst.with_suffix(".part")
    if dst.is_symlink() or tmp.is_symlink():
        raise ValueError("unexpected symlink")
    if dst.exists():
        if dst.stat().st_size != size or not matches(dst, digest):
            raise ValueError("existing shard differs")
        return
    for attempt in range(10):
        try:
            with tmp.open("ab") as out:
                while out.tell() < size:
                    start = out.tell()
                    last = min(size, start + (256 << 20))-1
                    req = urllib.request.Request(root+name, headers={"Range": f"bytes={start}-{last}"})
                    with urllib.request.urlopen(req, timeout=90) as response:
                        if (response.status != 206 or
                                response.headers.get("Content-Range") != f"bytes {start}-{last}/{size}"):
                            raise ValueError("unexpected range")
                        while chunk := response.read(2 << 20):
                            out.write(chunk)
                        if out.tell() != last+1:
                            raise OSError("short transfer")
            if tmp.stat().st_size != size or not matches(tmp, digest):
                raise ValueError("checksum failure")
            tmp.replace(dst)
            print("verified", name, size, flush=True)
            return
        except (OSError, TimeoutError) as exc:
            print("retry", name, attempt, type(exc).__name__, getattr(exc, "code", 0), flush=True)
            time.sleep(min(45, 2**attempt))
    raise RuntimeError("retry budget exhausted")


def main():
    os.umask(0o077)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=6, choices=range(1, 13))
    args = ap.parse_args()
    data = json.loads(Path("public.json").read_text())
    parts = manifest(data)
    index = json.loads(Path("model.safetensors.index.json").read_text())
    if set(index["weight_map"].values()) != set(parts):
        raise ValueError("shards disagree with model index")
    root = f"https://huggingface.co/{MODEL}/resolve/{data['sha']}/"
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(lambda name: fetch(root, name, *parts[name]), sorted(parts)))
    print("complete", len(parts), flush=True)


if __name__ == "__main__":
    main()

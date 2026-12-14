# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Convert verified 1214 weights in an isolated scratch directory. CPU only."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

from fetch_checkpoint import manifest


def layer_shard(i):
    if not 0 <= i < 43:
        raise ValueError("invalid layer")
    # The two extra Engram shards are consumed by the dedicated bucket pass.
    return f"model-{i+3+(i>=40):05d}-of-00048.safetensors"


def jobs(tt, target):
    for i in range(43):
        yield f"layer-{i}", [tt, "requant", "--dsv41", layer_shard(i), "--shares", target, str(i)]
    for i in range(43):
        yield f"tables-{i}", [tt, "dsv41-load", "--tables", ".", target, str(i)]
        if i < 40:
            yield f"bias-{i}", [tt, "requant", "--dsv41", ".", "--image-bias", target, str(i)]
    for k in ("embedding", "compress", "engram-wkv", "head", "markov", "rings"):
        yield k, [tt, "dsv41-load", "--"+k, ".", target]
    yield "rope", [tt, "dsv41-load", "--rope", target]
    yield "map", [tt, "dsv41-load", "--engram-map", "dsv41_token_map.u32", target]
    for m in range(2):
        for k in range(24):
            yield f"bucket-{m}-{k}", [tt, "dsv41-load", "--engram-bucket",
                                       f"model-{47+m:05d}-of-00048.safetensors", target, str(m), str(k), "4"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tt", type=Path)
    parser.add_argument("--workers", type=int, default=6, choices=range(1, 13))
    args = parser.parse_args()
    os.umask(0o077)
    meta = json.loads(Path("public.json").read_text())
    parts = manifest(meta)
    if any(Path(k).stat().st_size != size for k, (size, _) in parts.items()):
        raise ValueError("incomplete checkpoint")
    if Path("dsv41_token_map.u32").read_bytes() != (Path(__file__).resolve().parents[1]/"tables/dsv41_token_map.u32").read_bytes():
        raise ValueError("Engram token map changed")
    dest = Path("bundle")
    target = dest/"shares"
    target.mkdir(parents=True, exist_ok=True)
    logs = Path("conversion")
    logs.mkdir(exist_ok=True)
    marker = logs/"revision"
    if marker.exists() and marker.read_text() != meta["sha"]:
        raise ValueError("use a fresh staging directory")
    marker.write_text(meta["sha"])

    def run(task):
        label, argv = task
        started = time.monotonic()
        with (logs/label).open("wb") as f:
            rc = subprocess.run(argv, stdout=f, stderr=f, check=False).returncode
        print(label, rc, round(time.monotonic()-started, 1), flush=True)
        if rc:
            raise RuntimeError(label+" conversion failed")

    tasks = list(jobs(args.tt.resolve(), target))
    with ThreadPoolExecutor(args.workers) as pool:
        for group in [tasks[:43], tasks[43:-48], tasks[-48:]]:
            list(pool.map(run, group))
    shutil.copyfile("tokenizer.json", dest/"tokenizer.json")
    print("complete", len(tasks), flush=True)


if __name__ == "__main__":
    main()

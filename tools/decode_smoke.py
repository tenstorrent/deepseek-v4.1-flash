# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Exercise an idle, freshly loaded decoder directly. No server, clients or replay data."""
import argparse
from pathlib import Path
import os
import subprocess
import time


def command(binary, placement, bundle):
    # The bench's --users counts rows per chip. Each of the 32 chips
    # runs two independent VR4 users. Keep 256 positions for the launch.
    return [str(binary), "dsv41-step-bench", "--device", "--chips", "32",
            "--shares", str(bundle/"shares"), "--shares-layer", "0",
            "--loaded-slots", str(placement/"galaxy_places.txt"), "--routes",
            "--expert-places", str(placement/"expert_places.bin"),
            "--users", "8", "--layers", "41", "--start", "--end", "--head", "--rings",
            "--steps", "62", "--steps-draft", "--draft-dump", str(bundle/"draft.safetensors"),
            "--users-context", str(1048576-256), "--steps-free", "--steps-end", os.devnull]


def main(args):
    os.umask(0o077)
    start = time.monotonic()
    with args.report.open("xb") as out:
        rc = subprocess.run(command(args.binary, args.placement, args.bundle), stdin=subprocess.DEVNULL,
                            stdout=out, stderr=subprocess.STDOUT, check=False).returncode
    marker = b"the free looped launch's 62 steps at 8 rows a chip"
    with args.report.open("rb") as stream:
        observed = any(marker in line for line in stream)
    print("exit", rc, "launch", int(observed), "seconds", round(time.monotonic()-start, 2), flush=True)
    return int(rc != 0 or not observed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("binary", "placement", "bundle", "report"):
        parser.add_argument("--"+name, type=Path, required=True)
    raise SystemExit(main(parser.parse_args()))

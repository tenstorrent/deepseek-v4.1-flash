# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Persistent local bridge from a pair supervisor to one guarded loopback front."""
import argparse
import fcntl
import os
from pathlib import Path
import sys
import time

from front_guard import status


def serve(marker, port, commands, out):
    armed = held = False
    try:
        for line in commands:
            action = line.strip()
            if action == "ready" and not armed:
                if marker.exists() or status(port, "/health") != 200:
                    raise RuntimeError("pair not admitted")
                armed = True
            elif action == "hold" and armed and not held:
                marker.touch(mode=0o600, exist_ok=False)
                deadline = time.monotonic()+1.5
                while status(port, "/health") == 200:
                    if time.monotonic() >= deadline:
                        raise TimeoutError("front did not withdraw")
                    time.sleep(.05)
                held = True
            elif action == "resume" and held:
                # This lets the guard run a fresh canary. The gate itself
                # cannot create the per-process admission marker.
                marker.unlink()
                held = False
            else:
                raise ValueError("unexpected gate command")
            print(action, file=out, flush=True)
    finally:
        if armed:
            marker.touch(mode=0o600)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--private", type=Path, required=True)
    parser.add_argument("--index", type=int, choices=(0, 1, 2), required=True)
    args = parser.parse_args()
    folder = args.private.resolve(strict=True)
    if folder.stat().st_mode & 0o077 or folder.stat().st_uid != os.getuid():
        parser.error("expected a private ingress directory owned by this user")
    with (folder/f"gate{args.index}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        serve(folder/f"hold{args.index}", 28609+args.index, sys.stdin, sys.stdout)

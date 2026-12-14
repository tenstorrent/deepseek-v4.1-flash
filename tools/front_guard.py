# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Own one loopback front. Bound replacements and gate router readiness on a direct answer."""
import argparse
import http.client
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import tempfile
from threading import Event
import time

from feature_checks import check


def record(name, **data):
    print(json.dumps(dict(phase=name, time=int(time.time()), **data), sort_keys=True), flush=True)


def status(port, path):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=.8)
    try:
        conn.request("GET", path)
        return conn.getresponse().status
    except (OSError, http.client.HTTPException):
        return None
    finally:
        conn.close()


def admit(port, marker, key, stop, quarantine=None):
    # Fail closed if the front lacks the gate or a canary fails.
    if stop.is_set() or status(port, "/health") != 503:
        return False
    headers = {"Content-Type": "application/json", "Authorization": "Bearer "+key.read_text().strip()}
    try:
        check(port, headers, "tool", "recover-"+str(time.time_ns()))
    except (OSError, ValueError, TypeError, KeyError, IndexError, http.client.HTTPException):
        return False
    if stop.is_set() or status(port, "/tt-liveness") != 200:
        return False
    if held(quarantine):
        return False
    marker.touch(mode=0o600, exist_ok=False)
    if status(port, "/health") != 200 or held(quarantine):
        marker.unlink(missing_ok=True)
        return False
    record("admitted")
    return True


def held(path):
    return path is not None and path.exists()


def monitor(proc, port, marker, key, stop, quarantine=None):
    deadline = time.monotonic()+60
    failures = 0
    admitted = False
    while not stop.is_set() and proc.poll() is None:
        if held(quarantine):
            return "quarantined"
        now = time.monotonic()
        live = status(port, "/tt-liveness") == 200
        if not admitted:
            if now >= deadline:
                return "startup-timeout"
            if live:
                if not admit(port, marker, key, stop, quarantine):
                    return "answer-failed"
                admitted = True
        elif live:
            failures = 0
        else:
            failures += 1
            if failures >= 2:
                return "unhealthy"
        if quarantine is None:
            stop.wait(max(0, now+1-time.monotonic()))
        else:
            while not stop.is_set() and time.monotonic() < now+1:
                if held(quarantine):
                    return "quarantined"
                stop.wait(.1)
    return "stop" if stop.is_set() else "exit"


def drain(proc, port, seconds):
    # Let the router observe withdrawal twice before looking for an empty worker.
    until = time.monotonic()+seconds
    for _ in range(2):
        if proc.poll() is not None:
            return
        time.sleep(1)
    while proc.poll() is None and time.monotonic() < until:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=1)
        try:
            conn.request("GET", "/metrics")
            reply = conn.getresponse()
            wanted = {b"vllm:num_requests_running", b"vllm:num_requests_waiting"}
            values = {p[0]: int(p[1]) for line in reply.read(65536).splitlines()
                      if len(p := line.split()) == 2 and p[0] in wanted}
            if reply.status == 200 and values.keys() == wanted and not any(values.values()):
                return
        except (ValueError, OSError, http.client.HTTPException):
            pass
        finally:
            conn.close()
        time.sleep(.5)


def run(args, stop):
    with tempfile.TemporaryDirectory(prefix="guard-", dir=args.work) as folder:
        quarantine = args.quarantine
        for attempt in range(3):
            # A device reload may take minutes. Do not spend the restart
            # budget or publish a fresh marker until the owner clears it.
            while held(quarantine) and not stop.is_set():
                stop.wait(.25)
            if stop.is_set():
                return
            marker = Path(folder).resolve()/str(attempt)
            with socket.socket() as probe:
                probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                probe.bind(("127.0.0.1", args.port))
            env = dict(os.environ, TT_LAB_FRONT_READY_FILE=str(marker))
            cmd = [args.binary, "dsv41-front", "--table", args.table]
            proc = subprocess.Popen(cmd, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                    stderr=subprocess.DEVNULL, start_new_session=True)
            try:
                why = monitor(proc, args.port, marker, args.key_file, stop, quarantine)
                record("withdraw", reason=why, attempt=attempt)
            finally:
                marker.unlink(missing_ok=True)
                try:
                    drain(proc, args.port, 90)
                finally:
                    if proc.poll() is None:
                        proc.terminate()
                        try:
                            proc.wait(timeout=10)
                        except subprocess.TimeoutExpired:
                            proc.kill()
                            proc.wait()
            if stop.is_set():
                return
            if attempt < 2:
                stop.wait(2**attempt)
    raise RuntimeError("front replacement budget exhausted")


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("binary", "table", "key-file", "work"):
        parser.add_argument("--"+name, type=lambda x: Path(x).resolve(strict=True), required=True)
    parser.add_argument("--quarantine", type=Path, help="private worker hold file, cleared after device reload")
    args = parser.parse_args()
    lines = [line.split() for line in args.table.read_text().splitlines() if line.strip()]
    addresses = [v.split("=", 1)[1] for row in lines if row[0] == "front"
                 for v in row if v.startswith("listen=")]
    if len(addresses) != 1 or not addresses[0].startswith("127.0.0.1:"):
        parser.error("need a test table with one loopback listener")
    args.port = int(addresses[0].split(":")[1])
    stop = Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stop.set())
    run(args, stop)

# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Coordinate one prefill/decode pair with site-owned local executables.

Run in a private directory with maker-watch and decode-watch streaming
the worker watcher's JSON, a persistent gate on the ingress and two recovery
programs, maker-reload and decode-reload. Each reload receives only the
faulting PID. It must check worker identity, replace the worker, validate
the load and wait for readiness. Never reset on missing telemetry alone.
"""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import queue
import subprocess
import threading
import time


ROLES = ("maker", "decode")
FAULTS = ("unfinished", "exited", "stopped")


def log(event, **fields):
    print(json.dumps(dict(event=event, utc_ms=time.time_ns()//1000000, **fields)), flush=True)


@contextmanager
def channel(path):
    proc = subprocess.Popen([str(path)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
    messages = queue.Queue()

    def reader():
        try:
            for line in proc.stdout:
                messages.put(line.strip())
        finally:
            messages.put(None)

    thread = threading.Thread(target=reader, daemon=True)
    thread.start()
    try:
        yield proc, messages
    finally:
        proc.stdin.close()
        try:
            proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            proc.terminate()
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        thread.join(timeout=2)
        proc.stdout.close()


def command(gate, action, timeout):
    proc, messages = gate
    proc.stdin.write(action+"\n")
    proc.stdin.flush()
    if messages.get(timeout=timeout) != action:
        raise RuntimeError("ingress failed to acknowledge "+action)


def read(messages, role, pid=None, timeout=4):
    raw = messages.get(timeout=timeout)
    if raw is None:
        raise RuntimeError("lost watcher")
    event = json.loads(raw)
    if (event["role"] != role or type(event["pid"]) is not int or event["pid"] < 2 or
            (pid is not None and event["pid"] != pid) or event["event"] not in ("watching", *FAULTS) or
            abs(time.time()*1000-event["utc_ms"]) > 3000):
        raise RuntimeError("untrusted or stale worker event")
    return event


def arm(feeds, timeout=45):
    # The two transports can start seconds apart. Keep consuming the
    # faster feed while the other starts. Never resume on an old sample.
    deadline = time.monotonic()+timeout
    latest = {}
    while time.monotonic() < deadline:
        for role, messages in feeds.items():
            while not messages.empty():
                event = read(messages, role, latest.get(role, {}).get("pid"))
                if event["event"] != "watching":
                    raise RuntimeError("unhealthy at startup")
                latest[role] = event
        if all(r in latest and abs(time.time()*1000-latest[r]["utc_ms"]) <= 3000 for r in ROLES):
            return {r: latest[r]["pid"] for r in ROLES}
        time.sleep(.05)
    raise RuntimeError("watchers failed to start together")


def supervise(work, gate, stop, budget=2):
    restarts = 0
    held = False
    previous = {}
    while not stop.is_set():
        with channel(work/"maker-watch") as (_, maker), channel(work/"decode-watch") as (_, decode):
            feeds = dict(maker=maker, decode=decode)
            try:
                pids = arm(feeds)
                if any(previous.get(r) == pids[r] for r in previous):
                    raise RuntimeError("worker did not change")
                if held:
                    # A positive release allows only a new canary, not unconditional admission.
                    command(gate, "resume", 5)
                    held = False
                log("armed", restarts=restarts)
                last = dict.fromkeys(ROLES, time.monotonic())
                while not stop.wait(.05):
                    if gate[0].poll() is not None:
                        raise RuntimeError("gate lost")
                    failed = {}
                    for r in ROLES:
                        while not feeds[r].empty():
                            e = read(feeds[r], r, pids[r])
                            last[r] = time.monotonic()
                            if e["event"] in FAULTS:
                                failed[r] = e
                                break
                        if time.monotonic()-last[r] > 4:
                            raise RuntimeError("silent watcher")
                    if failed:
                        command(gate, "hold", 2)
                        held = True
                        if len(failed) != 1 or restarts >= budget:
                            raise RuntimeError("recovery budget exceeded or multiple faults")
                        role, event = next(iter(failed.items()))
                        log("held", role=role, reason=event["event"],
                            signal_ms=round(time.time()*1000-event["utc_ms"]))
                        previous = {role:pids[role]}
                        break
                else:
                    return
            except Exception:
                if not held:
                    command(gate, "hold", 2)
                raise
        restarts += 1
        subprocess.run([str(work/(role+"-reload")), str(pids[role])], check=True, timeout=1800,
                       stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL)
        log("reloaded", role=role)


def main():
    import signal
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    work = parser.parse_args().work.resolve(strict=True)
    stop = threading.Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stop.set())
    with channel(work/"gate") as gate:
        command(gate, "ready", 45)
        supervise(work, gate, stop)


if __name__ == "__main__":
    main()

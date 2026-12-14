# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Watch a local serving worker without inspecting generated text or controlling the device.

Attach before admission. Decode emits a launch record via write(). For prefill
use line-buffered stdout so a post becomes visible even if the device stalls.
Only the operator may act on a fault. Missing telemetry is not proof
that a device needs a reset.
"""
import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import select
import time


MARKERS = {
    "decode": (re.compile(rb"its launch asks [0-9]+,"),
               re.compile(rb"users laid from a state in a launch of [0-9]+ users")),
    "maker": (re.compile(rb"npf post: chunk [0-9.]+ ms notify "),
              re.compile(rb"npf in place make: (?:session [0-9]+ keeps |[0-9]+ requests in one chunk)")),
}


@dataclass
class Progress:
    role: str
    begun: float | None = None
    stopped: float | None = None
    completed: int = 0
    longest: float = 0.0

    def line(self, now, data):
        start, end = MARKERS[self.role]
        if start.search(data):
            # A repeated post is not evidence of device progress.
            if self.begun is None:
                self.begun = now
        elif end.search(data):
            if self.begun is not None:
                self.longest = max(self.longest, now-self.begun)
            self.completed += 1
            self.begun = None

    def fault(self, now, state):
        if state in ("X", "Z"):
            return "exited"
        if state == "T":
            if self.stopped is None:
                self.stopped = now
            if now-self.stopped >= .5:
                return "stopped"
        else:
            self.stopped = None
        if self.begun is not None and now-self.begun >= 3.5:
            return "unfinished"
        return None


def watch(role, directory):
    pid = int((directory / (role+".pid")).read_text())
    path = Path((directory / (role+".path")).read_text().strip()).resolve(strict=True)
    if path.parent != directory or not path.name.startswith(role+".") or pid <= 1:
        raise ValueError("wrong worker directory")
    worker = Path("/proc")/str(pid)
    fd = os.pidfd_open(pid)
    poller = select.poll()
    poller.register(fd, select.POLLIN)
    progress = Progress(role)

    def emit(kind):
        print(json.dumps(dict(event=kind, role=role, pid=pid, completed=progress.completed,
                              longest_ms=round(1000*progress.longest), utc_ms=time.time_ns()//1000000)),
              flush=True)

    try:
        with path.open("rb") as stream:
            command = b"dsv41-serve" if role == "decode" else b"npf-inplace-serve"
            if (not (worker/"fd/1").samefile(path) or worker.stat().st_uid != os.getuid() or
                    (worker/"cmdline").read_bytes().split(b"\0", 2)[1:2] != [command]):
                raise ValueError("not the selected worker")
            # Include starts already in flight, with a fresh grace period.
            stream.seek(max(0, os.fstat(stream.fileno()).st_size - (1 << 20)))
            partial = b""
            next_sample = 0
            while True:
                if poller.poll(0):
                    emit("exited")
                    return 2
                now = time.monotonic()
                if not os.path.samestat(path.stat(), os.fstat(stream.fileno())) or path.stat().st_size < stream.tell():
                    raise ValueError("log changed")
                block = stream.read(2 << 20)
                if len(block) == 2 << 20:
                    raise ValueError("monitor behind")
                lines = (partial+block).split(b"\n")
                partial = lines.pop()
                if len(partial) > 1 << 20:
                    raise ValueError("oversized log record")
                for line in lines:
                    progress.line(now, line)
                try:
                    state = (worker/"stat").read_text().rsplit(")", 1)[1].split()[0]
                except FileNotFoundError:
                    emit("exited")
                    return 2
                fault = progress.fault(now, state)
                if fault:
                    emit(fault)
                    return 2
                if now >= next_sample:
                    emit("watching")
                    next_sample = now+1
                poller.poll(125)
    finally:
        os.close(fd)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=MARKERS)
    args = parser.parse_args()
    raise SystemExit(watch(args.role, Path.cwd()))

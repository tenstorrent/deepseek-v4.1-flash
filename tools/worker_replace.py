# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Fence a supervised worker on a dedicated Galaxy, then run local site hooks.

Only invoke after the ingress has acknowledged withdrawal. The reset and
start hooks live in the private worker directory and must return success
only on verified reset and replacement readiness, respectively.
"""
import argparse
import fcntl
import os
from pathlib import Path
import select
import signal
import socket
import subprocess


COMMANDS = {"maker": "npf-inplace-serve", "decode": "dsv41-serve"}


def identify(directory, binary, role, pid, proc=Path("/proc")):
    if pid < 2 or int((directory/(role+".pid")).read_text()) != pid:
        raise RuntimeError("wrong worker PID")
    log = Path((directory/(role+".path")).read_text().strip()).resolve(strict=True)
    if log.parent != directory or not log.name.startswith(role+"."):
        raise RuntimeError("wrong worker log")
    worker = proc/str(pid)
    if (worker.stat().st_uid != os.getuid() or not (worker/"exe").samefile(binary)
            or (worker/"cmdline").read_bytes().split(b"\0")[1:3] != [COMMANDS[role].encode(), b"--device"]
            or not (worker/"fd/1").samefile(log)):
        raise RuntimeError("refusing to replace unrelated process")


def fence(directory, binary, role, pid):
    if pid < 2 or int((directory/(role+".pid")).read_text()) != pid:
        raise RuntimeError("stale recovery request")
    try:
        fd = os.pidfd_open(pid)
    except ProcessLookupError:
        return  # The pinned worker already exited.
    try:
        identify(directory, binary, role, pid)
        poll = select.poll()
        poll.register(fd, select.POLLIN)
        signal.pidfd_send_signal(fd, signal.SIGTERM)
        if not poll.poll(2000):
            signal.pidfd_send_signal(fd, signal.SIGKILL)
            if not poll.poll(5000):
                raise RuntimeError("worker still owns the device")
    finally:
        os.close(fd)


def replace(directory, binary, host, role, pid):
    if socket.gethostname().split(".")[0] != host or not host:
        raise RuntimeError("host is outside this allocation")
    if directory.stat().st_uid != os.getuid() or directory.stat().st_mode & 0o077:
        raise RuntimeError("expected private worker directory")
    reset, start = (directory/(role+"-"+op) for op in ("reset", "start"))
    for path in (reset, start):
        if (path.is_symlink() or not path.is_file() or path.stat().st_uid != os.getuid()
                or path.stat().st_mode & 0o077 or not os.access(path, os.X_OK)):
            raise RuntimeError("missing or unsafe local hook")
    with (directory/"replace.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fence(directory, binary, role, pid)
        if int((directory/(role+".pid")).read_text()) != pid:
            raise RuntimeError("worker changed while fencing")
        for hook, timeout in ((reset, 240), (start, 1350)):
            subprocess.run([hook], cwd=directory, check=True, timeout=timeout, stdin=subprocess.DEVNULL)
        new_pid = int((directory/(role+".pid")).read_text())
        if pid == new_pid:
            raise RuntimeError("replacement did not start")
        identify(directory, binary, role, new_pid)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--private", type=Path, required=True)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--host", required=True)
    parser.add_argument("role", choices=COMMANDS)
    parser.add_argument("pid", type=int)
    args = parser.parse_args()
    replace(args.private.resolve(strict=True), args.binary.resolve(strict=True), args.host, args.role, args.pid)

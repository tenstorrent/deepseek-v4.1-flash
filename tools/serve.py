# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Launch one serving role in the documented loopback topology. No resets or credential generation."""
import argparse
import http.client
import os
from pathlib import Path
import resource
import struct
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT/"config"
TT = ROOT/"_out/tt-lab"
ROUTER = ROOT/"router/target/release/vllm-router"
TABLES = ROOT/"tables"
PLACES = TABLES/"galaxy_places.txt"
EXPERTS = TABLES/"expert_places.bin"
HANDOFF = CONFIG/"handoff.limits"
MODEL = "deepseek-v4.1-flash"


POLICIES = ("cache_aware", "rendezvous_hash", "sticky_least_loaded")


def router_command(binary, port, metrics, fronts, policy="cache_aware"):
    if policy not in POLICIES:
        raise ValueError("unknown routing policy")
    if len(fronts) not in (1, 2, 3) or len({port, metrics, *fronts}) != 2+len(fronts):
        raise ValueError("expected one to three distinct loopback front ports")
    if any(not (1024 <= p < 65536) for p in (port, metrics, *fronts)):
        raise ValueError("invalid port")
    workers = [f"http://127.0.0.1:{p}" for p in fronts]
    return [binary, "--host", "127.0.0.1", "--port", str(port), "--prometheus-port", str(metrics),
            "--worker-urls", *workers, "--max-concurrent-requests", "512", "--policy", policy,
            "--cache-threshold", "0.3", "--balance-abs-threshold", "64", "--balance-rel-threshold", "2",
            "--retry-max-retries", str(len(fronts)), "--retry-initial-backoff-ms", "1",
            "--retry-max-backoff-ms", "1", "--retry-jitter-factor", "0", "--cb-failure-threshold", "3",
            # This covers the entire SSE body, including healthy streaming.
            # Match the front's absolute reply bound. Its idle guard handles stalls.
            "--cb-timeout-duration-secs", "5", "--request-timeout-secs", "14400", "--log-level", "warn",
            "--health-check-endpoint", "/health", "--health-check-interval-secs", "1",
            "--health-failure-threshold", "2", "--api-key-validation-urls", *(u+"/v1/models" for u in workers)]


def local(port):
    return f"127.0.0.1:{port}"


def arrival(i):
    return local(28622+10*i)


def csv(values):
    return ",".join(map(str, values))


def settings(role):
    return dict(line.split("=", 1) for line in (CONFIG/(role+".env")).read_text().splitlines() if line)


def table(bundle, private, i):
    lines = [f"front listen={local(28609+i)} tokenizer={bundle}/tokenizer.json model={MODEL} "
             f"tokens={private}/hashes capability=16191 end_token=1"]
    lines.extend("limit "+line for line in (CONFIG/"front.limits").read_text().splitlines())
    lines += [
        f"decode d http={local(28659+10*i)} arrive={arrival(i)} secret={private}/arrive{i} "
        f"handoff_limits={HANDOFF} rooms={csv(range(101,197))}",
        f"tower at={local(28650+i)} images=4 source_bytes=33554432 wait_ms=60000",
        f"maker p{i} kind=prefill_galaxy ids=2:1048575 at_once=12 taken=1 images=1 run={TT} "
        f"arg=npf-ask arg=--to arg={local(28618+10*i)} arg=--wait-ms arg=90000 arg=--arrive arg={arrival(i)}",
    ]
    return "\n".join(lines)+"\n"


def load(bundle):
    for mode, verify in (("--reload", "256"), ("--resident", "mark")):
        subprocess.run([TT, "dsv41-load", "--device", mode, "--chips", "0:32", "--places", PLACES,
                        "--team", "10", "--users", "16", "--shares", bundle/"shares", "--threads", "32",
                        "--split", "chip", "--hash", "files", "--verify", verify, "--head-table", "0",
                        "--expert-places", EXPERTS, "--engram", "--drafter"], check=True)


def decoder(bundle, private, i):
    limits = [word for line in (CONFIG/"decode.limits").read_text().splitlines() for word in ("--limit", line)]
    return [TT, "dsv41-serve", "--device", "--listen", local(28619), "--tokenizer", bundle/"tokenizer.json",
            "--model", MODEL, "--tokens", private/"hashes", "--launch-ms", "12000", "--stop-ms", "30000",
            "--gather-ms", "0", "--reply-most", "393216", "--tail-most", "64", "--cut-least", "2",
            "--cut-for", "stop", "--images", "4", *limits, "--lay-parts", "--", "--chips", "32",
            "--shares", bundle/"shares", "--shares-layer", "0", "--loaded-slots", PLACES, "--routes",
            "--expert-places", EXPERTS, "--users", "8", "--layers", "41", "--start", "--end", "--head",
            "--steps", "62", "--steps-draft", "--draft-dump", bundle/"draft.safetensors", "--rings",
            "--launch-lays", "16", "--steps-end", os.devnull, "--steps-free", "--carry-reach", "393280",
            "--carry-context", "1048576", "--states", CONFIG/"decode_states.table", "--arrive-listen", local(28620),
            "--arrive-secret", private/f"arrive{i}", "--arrive-limits", HANDOFF, "--arrive-waiting",
            csv(range(165,197)), "--arrive-images"]


def maker(bundle, private, i, n):
    peers = [(i+off)%n for off in range(1,n)]
    kv = []
    if peers:
        kv = ["--kv-listen", local(28779), "--kv-bytes", str(32 << 30), "--kv-secret", private/"kv",
              "--kv-peers", csv([local(28779), *(local(28780+j) for j in peers)]),
              "--kv-put-peers", local(28780+peers[0])]
    return ["stdbuf", "-oL", TT, "npf-inplace-serve", "--device", "--listen", local(28618),
            "--to", csv(map(arrival, range(n))), "--secret", csv(private/f"arrive{j}" for j in range(n)),
            "--limits", csv([HANDOFF]*n), "--shares", bundle/"shares", "--heat", TABLES/"prefill_heat.bin",
            "--at-once", "14", "--chunk-ms", "20000", "--laid", "40", "--forks", "32", "--fork-rows", "256",
            "--fork-bytes", str(32 << 30), "--lock", private/"maker.lock", "--connections", "20", "--asks", "12",
            "--ids", "1048577", "--request-ms", "5000", "--sessions", "4096", "--session-bytes",
            str((128 if i == 0 else 160) << 30), "--backlog", "150000", "--cold-rows", "0", "--image-rows",
            "4096", "--pack-most", "8", *kv]


def worker_log(directory, role):
    """Keep the process identity and the exact output file together for the watcher."""
    path = directory/f"{role}.{time.time_ns()}.log"
    with path.open("xb") as stream:
        os.dup2(stream.fileno(), 1)
        os.dup2(stream.fileno(), 2)
    for suffix, value in (("path", path), ("pid", os.getpid())):
        target = directory/f"{role}.{suffix}"
        tmp = directory/f".{target.name}.{os.getpid()}"
        with tmp.open("x") as f:
            print(value, file=f)
        tmp.replace(target)


def prime(private, i):
    def health():
        conn = http.client.HTTPConnection("127.0.0.1", 28659+10*i, timeout=3)
        try:
            conn.request("GET", "/health")
            return conn.getresponse().status
        except OSError:
            return None
        finally:
            conn.close()

    sent = False
    for _ in range(300):
        status = health()
        if status == 200:
            return
        if status == 503 and not sent:
            subprocess.run([TT, "npf-ask", "--to", local(28618+10*i), "--arrive", arrival(i), "--wait-ms",
                            "20000", "101", arrival(i), private/f"arrive{i}", HANDOFF, "16"],
                           env=dict(os.environ, DSV41_TENANT=f"100000000000000{i}"),
                           input=struct.pack("<16i", *range(300,316)), timeout=35, check=True)
            sent = True
        time.sleep(2)
    raise TimeoutError("decoder readiness")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("role", choices=["load", "decode", "maker", "tower", "prime", "check", "front", "router"])
    ap.add_argument("--index", type=int, default=0)
    ap.add_argument("--pairs", type=int, choices=[1,2,3], default=3)
    ap.add_argument("--private", type=Path, required=True)
    ap.add_argument("--bundle", type=Path, required=True)
    ap.add_argument("--worker-log", action="store_true", help="capture worker progress under --private")
    args = ap.parse_args()
    i, n, role = args.index, args.pairs, args.role
    if args.worker_log and role not in ("maker", "decode"):
        ap.error("--worker-log requires a maker or decode worker")
    if not 0 <= i < n:
        ap.error("index must be a zero-based pair number")
    os.umask(0o077)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    private, bundle = args.private.resolve(strict=True), args.bundle.resolve(strict=True)
    if any(c.isspace() or c == "," for p in (private,bundle,ROOT) for c in str(p)):
        ap.error("use paths without whitespace or commas")
    if private.stat().st_mode & 0o077:
        ap.error("use a private directory with mode 0700")
    for name in list(os.environ):
        if name.startswith("TT_LAB_"):
            del os.environ[name]
    if role == "load":
        return load(bundle)
    if role == "prime":
        return prime(private,i)
    if role in ("maker","decode","front","check"):
        os.environ.update(settings("front" if role=="check" else role))
    if role == "maker":
        os.environ["MALLOC_ARENA_MAX"] = "8"
        cmd = maker(bundle,private,i,n)
    elif role == "decode":
        cmd = decoder(bundle,private,i)
    elif role == "tower":
        cmd = [TT, "dsv41-tower-serve", "--listen", local(28650), "--weights", bundle/"tower-weights.safetensors",
               "--threads", "4", "--cpus", "60,61,62,63", "--connections", "16", "--images", "4",
               "--source-bytes", "33554432", "--pixels", "16777216", "--spans", "64", "--idle-ms", "30000"]
    elif role in ("check","front"):
        config = private/f"front{i}.table"
        contents = table(bundle,private,i)
        if role == "check":
            config.write_text(contents)
            cmd = [TT,"dsv41-front","--table",config,"--check"]
        else:
            if config.read_text() != contents:
                ap.error("re-run check with these paths and index")
            cmd = [sys.executable, "-B", ROOT/"tools/front_guard.py", "--binary", TT, "--table", config,
                   "--work", private, "--key-file", private/"client", "--quarantine", private/f"hold{i}"]
    else:
        os.environ.update(VLLM_ROUTER_TENANT_ROUTING="1", VLLM_ROUTER_RETURN_429="1",
                          VLLM_ROUTER_TEXT_BLOCKS="1", VLLM_ROUTER_RANDOM_TIES="1",
                          VLLM_ROUTER_MEDIA_PLACEHOLDERS="1", VLLM_ROUTER_FETCH_IMAGES="0")
        cmd = router_command(ROUTER,28955,28956,[28609+j for j in range(n)],"rendezvous_hash")
    if args.worker_log:
        worker_log(private, role)
    os.execvp(str(cmd[0]), list(map(str,cmd)))


if __name__ == "__main__":
    main()

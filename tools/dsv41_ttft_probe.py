#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Measure first visible SSE content through a dedicated two-Galaxy front.

Run once per fresh maker. Repeat the same tenant and prompt for the second
wave. A repeat is not proof of a cache hit; correlate with the maker logs.
"""
import argparse
import concurrent.futures
import csv
from dataclasses import dataclass
import hashlib
import http.client
import json
import pathlib
import random
import sys
import threading
import time


@dataclass
class Stream:
    start: int
    status: int = 0
    headers_at: int = 0
    local_port: int = 0
    retry_after: str = ""
    refusal_code: str = ""
    prompt: int = 0
    output: int = 0
    first: int = 0
    last: int = 0
    end: int = 0
    digest: str = ""
    error: str = ""
    sent_at: int = 0
    cached_tokens: int | None = None


def request_body(tenant, prompt, temperature, max_tokens):
    return json.dumps({
        "model": "deepseek-v4.1-flash", "temperature": temperature, "seed": 7, "user": tenant,
        "messages": [{"role": "user", "content": prompt}], "thinking": {"type": "disabled"},
        "max_tokens": max_tokens, "stream": True, "stream_options": {"include_usage": True},
    }).encode("ascii")


def request(port, headers, barrier, tenant, prompt, delay_ms, temperature=0, max_tokens=16):
    return send_request(port, headers, request_body(tenant, prompt, temperature, max_tokens), barrier, delay_ms)


def send_request(port, headers, body, barrier=None, delay_ms=0, on_content=None):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    if barrier is not None:
        barrier.wait(timeout=5)
    if delay_ms:
        time.sleep(delay_ms / 1000)
    result = Stream(time.monotonic_ns())
    digest = hashlib.sha256()
    usage = None
    finished = done = False
    try:
        connection.request("POST", "/v1/chat/completions", body, headers)
        result.sent_at = time.monotonic_ns()
        result.local_port = connection.sock.getsockname()[1]
        response = connection.getresponse()
        result.headers_at = time.monotonic_ns()
        result.status = response.status
        if response.status != 200:
            result.retry_after = response.getheader("Retry-After", "")
            error_body = response.read(16385)
            if len(error_body) > 16384:
                raise ValueError("oversized error response")
            if error_body:
                problem = json.loads(error_body).get("error", {})
                if isinstance(problem, dict):
                    result.refusal_code = str(problem.get("code") or problem.get("type") or "")
            return result
        for raw in response:
            at = time.monotonic_ns()
            if not raw.startswith(b"data:"):
                continue
            data = raw[5:].strip()
            if data == b"[DONE]":
                done = True
                break
            event = json.loads(data)
            usage = event.get("usage") or usage
            for choice in event.get("choices", []):
                content = choice.get("delta", {}).get("content")
                if content:
                    result.first = result.first or at
                    result.last = at
                    digest.update(content.encode())
                    if on_content is not None:
                        on_content(content)
                if choice.get("finish_reason") in ("length", "stop"):
                    finished = True
        if not (done and finished and result.first and usage and usage["completion_tokens"] > 0):
            raise ValueError("incomplete stream, missing content or missing usage")
        result.prompt = usage["prompt_tokens"]
        result.output = usage["completion_tokens"]
        details = usage.get("prompt_tokens_details")
        if details is not None:
            if not isinstance(details, dict):
                raise ValueError("invalid prompt token details")
            cached = details.get("cached_tokens")
            if cached is not None and (type(cached) is not int or not 0 <= cached <= result.prompt):
                raise ValueError("invalid cached input count")
            result.cached_tokens = cached
        result.digest = digest.hexdigest()
    except (OSError, http.client.HTTPException, ValueError, KeyError) as exc:
        result.error = f"{type(exc).__name__}: {exc}"
    finally:
        result.end = time.monotonic_ns()
        connection.close()
    return result


def prompt(words, repeat):
    colors = ["red", "blue", "green", "black", "white", "orange", "pink", "yellow"]
    if repeat:
        return "Read this list:" + " red" * words + "\nWhat color was repeated? Answer in a sentence."
    items = random.Random(7).choices(colors, k=words)
    return "Read this list: " + " ".join(items) + "\nWhat color was last? Answer in a sentence."


TOPICS = (
    "Implement a Python LRU cache with TTL expiry, a fake clock and unit tests.",
    "Explain database B-tree page splits and crash recovery with worked examples.",
    "Design a bounded C++ queue with graceful close and test concurrent callers.",
    "Write a story about a small boat's first Pacific crossing and its crew.",
    "Implement a Python expression parser with precedence, parentheses and tests.",
    "Explain how to migrate a live database schema safely with a rollback plan.",
    "Compare blocking and asynchronous file IO with worked performance examples.",
    "Describe the prime number theorem, its intuition and the steps of a proof.",
)


def mixed_probe(port, headers):
    cases = range(len(TOPICS))
    writer = csv.writer(sys.stdout)
    writer.writerow(("wave", "user", "temperature", "status", "prompt", "output", "start_ns", "first_ns",
                     "last_content_ns", "end_ns", "content_sha256", "error"))
    failed = False
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(TOPICS)) as pool:
        for wave, users in [("solo", [i]) for i in cases] + [("mixed", cases), ("repeat", cases)]:
            barrier = threading.Barrier(len(users))
            pending = []
            for i in users:
                # Solo and mixed start with distinct scopes. The repeat reuses the mixed scope.
                tenant = f"probe-{'solo' if wave == 'solo' else 'mixed'}-{i}"
                temperature = 0.8 if i % 2 else 0
                pending.append(pool.submit(request, port, headers, barrier, tenant,
                                           TOPICS[i] + " Include three detailed examples.", 0, temperature, 347))
            for i, future in zip(users, pending):
                r = future.result()
                writer.writerow((wave, i, 0.8 if i % 2 else 0, r.status, r.prompt, r.output, r.start, r.first,
                                 r.last, r.end, r.digest, r.error))
                failed |= bool(r.error) or r.status != 200
            sys.stdout.flush()
    if failed:
        raise SystemExit("one or more mixed probe streams failed")


def packed_code_probe(port, headers, source_dir):
    names = ("decode/tt_dsv41.cpp", "prefill/tt_dsv41_prefill_layer.cpp", "npf/tt_npf_real.cpp",
             "serve/dsv41_serve.cpp")
    sources = [(source_dir / name).read_text() for name in names]
    tenant = f"packed-{time.monotonic_ns()}"
    writer = csv.writer(sys.stdout)
    writer.writerow(("wave", "user", "status", "prompt", "output", "first_ms", "digest", "error"))
    failed = False
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(names)) as pool:
        for wave, offset in enumerate((3000, 15000)):
            barrier = threading.Barrier(len(names))
            jobs = []
            for i, (name, source) in enumerate(zip(names, sources)):
                excerpt = source[offset:offset + 5900]
                if len(excerpt) != 5900:
                    raise ValueError(f"{name} is too short for the packed-code fixture")
                prompt = f"Review this C++ excerpt from {name}. Summarize its main operation.\n{excerpt}"
                jobs.append(pool.submit(request, port, headers, barrier, f"{tenant}-{wave}-{i}", prompt, 0))
            for i, job in enumerate(jobs):
                s = job.result()
                first = (s.first - s.start) / 1e6 if s.first else 0
                writer.writerow((wave, i, s.status, s.prompt, s.output, f"{first:.2f}", s.digest, s.error))
                failed |= s.status != 200 or bool(s.error)
            sys.stdout.flush()
    if failed:
        raise SystemExit("packed code stream failed")


def load_probe(port, headers, rated):
    """Two seconds per phase on one open-loop timeline, including recovery."""
    scope = f"load-{time.monotonic_ns()}"
    writer = csv.writer(sys.stdout)
    writer.writerow(("phase", "offer", "scheduled_ns", "start_ns", "headers_ns", "first_ns", "last_content_ns",
                     "end_ns", "status", "retry_after", "refusal_code", "prompt", "output", "error"))
    phases = (("rated", rated), ("2x", 2 * rated), ("5x", 5 * rated), ("recovery", rated))
    # Size for all offers so slow streams cannot serialize later arrivals in a client queue.
    with concurrent.futures.ThreadPoolExecutor(max_workers=2 * sum(rate for _, rate in phases)) as pool:
        start = time.monotonic_ns()
        pending = []
        for phase_index, (phase, rate) in enumerate(phases):
            for i in range(2 * rate):
                due = start + 2_000_000_000 * phase_index + i * 1_000_000_000 // rate
                time.sleep(max(0, due - time.monotonic_ns()) / 1e9)
                offer = len(pending)
                body = TOPICS[offer % len(TOPICS)] + " Include three detailed examples."
                future = pool.submit(request, port, headers, None, f"{scope}-{offer}", body, 0,
                                     0.8 if offer % 2 else 0, 347)
                pending.append((phase, offer, due, future))
        failed = False
        for phase, offer, due, future in pending:
            r = future.result()
            writer.writerow((phase, offer, due, r.start, r.headers_at, r.first, r.last, r.end, r.status,
                             r.retry_after, r.refusal_code, r.prompt, r.output, r.error))
            failed |= bool(r.error) or r.status not in (200, 429)
    if failed:
        raise SystemExit("unexpected status or incomplete stream in load probe")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--key-file", type=pathlib.Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--repeat-word", action="store_true", help="stress the selected-key capacity with identical words")
    mode.add_argument("--mixed", action="store_true", help="compare eight greedy/sampled streams alone and together")
    mode.add_argument("--code-dir", type=pathlib.Path,
                      help="send two four-user waves of code from this tree's src directory")
    mode.add_argument("--load-rps", type=int, help="offer two seconds each at this rate, 2x, 5x and back to base")
    args = parser.parse_args()
    if args.load_rps is not None and args.load_rps < 1:
        parser.error("--load-rps must be positive")
    headers = {"Authorization": "Bearer " + args.key_file.read_text().strip(), "Content-Type": "application/json"}
    if args.mixed:
        return mixed_probe(args.port, headers)
    if args.code_dir:
        return packed_code_probe(args.port, headers, args.code_dir)
    if args.load_rps:
        return load_probe(args.port, headers, args.load_rps)
    print("case,pass,user,offset_ms,status,prompt,output,first_ms,end_ms")
    cases = {"short": [(64, 0)], "burst": [(64, 0)] * 4, "medium": [(2000, 0)],
             "blocked": [(8000, 0), (64, 50)]}
    errors = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        for name, requests in cases.items():
            for wave in (1, 2):
                barrier = threading.Barrier(len(requests))
                futures = [pool.submit(request, args.port, headers, barrier, f"ttft-{name}-{i}",
                                       prompt(words, args.repeat_word), delay)
                           for i, (words, delay) in enumerate(requests)]
                results = [future.result() for future in futures]
                origin = min(r.start for r in results)
                for i, r in enumerate(results):
                    visible = "" if not r.first else f"{(r.first-r.start)/1e6:.2f}"
                    errors += bool(r.error) or r.status != 200
                    if r.error:
                        print(f"{name}/{wave}/{i}: {r.error}", file=sys.stderr)
                    print(f"{name},{wave},{i},{(r.start-origin)/1e6:.2f},{r.status},{r.prompt},{r.output},"
                          f"{visible},{(r.end-r.start)/1e6:.2f}",
                          flush=True)
    if errors:
        raise SystemExit(f"{errors} failed requests")


if __name__ == "__main__":
    main()

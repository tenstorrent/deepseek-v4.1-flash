#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The device's logits score: the logits file, its scorer and the table by cut and context bucket.

    dsv41_logits_score.py table MASK.npy CONT_DIR... [--device SCORE.json...]
    dsv41_logits_score.py score --ckpt DIR --against SOURCE_DIR --cont CONT_DIR --states STATE_DIR... --logits FILE
                                --out SCORE.json [--binary HEX]
    dsv41_logits_score.py write --ckpt DIR --cont CONT_DIR --states STATE_DIR... --users U --user-rows R --steps S
                                --stride D --out FILE
    dsv41_logits_score.py --self-test [DIR]

The logits file. A looped launch's rows, teacher-forced from a state a user: user u starts at position N + D u and
row j of its step t is at N + D u + R t + j. One file a launch, written by src/weights/dsv41_logits.h from the proxy chain's
logits under each step's bit-for-bit line (`write` here is the same form from the reference's rows, a test's).
Little endian:

    header, 256 B     "DSV41LGT"; u32: version 1, header bytes 256, vocabulary, users U, rows a user R, steps S,
                      N, the users' stride D, type 1 (IEEE FP32 logits, a row whole), rows S U R; 32 B each: the
                      states' hash, the SHA-256 of the writer's executable, chip 0's resident signature; u32 flags:
                      bit 0 Engram's adds on, bit 1 teacher forced (the rows' tokens are the text's); zeros.
                      Steps and rows are zero until the close.
    a step, S times   U R x (position u32, token u32) as the chain fed them, user by user, then U R x vocabulary
                      FP32
    digest, 32 B      SHA-256 of every byte before it, the header as closed

The states' hash: SHA-256 over the users in order of (position u32, then decode-R2r.safetensors's `tokens` and
`final.x` as the file holds their bytes). It names the state directories, whole or slimmed; their prefill rows are
held to decode-R2r by tt-lab dsv41-state.

A file is refused by name when it is truncated or not closed, its digest is not its bytes', a flag is unknown, a
row's position is not the formula's or a position is there twice; `score` also when it is not teacher forced, its
states' hash is not the given directories', a row lies outside the cut's rows or its token is not the text's.

`score` (the reference host: torch and the release) gives each of the file's rows, by position, its KL from the
release's own row of SOURCE_DIR's prefill (h.pt), its top token and the text's next token's NLL
(tools/dsv41_state.py row_scores' arithmetic), and beside them its KL from R2r's own row (CONT_DIR's cont-R2r final.x
through the head) and whether its top is that row's. `table` is the continuations' table by cut and by context
bucket from each CONT_DIR's cont.json, the gate's over the rows whose predicted token is the assistant's (MASK,
a bool a position of the text) and every row; score files add the device's columns, a gate block a
bucket and each file's rows farthest from R2r's.
"""
import argparse
import hashlib
import json
import os
import struct
import sys
import tempfile

import numpy as np

MAGIC, VERSION, FP32 = b"DSV41LGT", 1, 1
HEADER = struct.Struct("<8s10I32s32s32sI108s")
ENGRAM, TEACHER_FORCED = 1, 2
DEVICE_SET = "R2r"
FARTHEST = 5


class Refused(ValueError):
    """A logits file, its states or a score that is not what the score may take."""


# ---------------------------------------------------------------------------------------------
# The states' hash


def tensor_bytes(path, name, dtype):
    """A tensor of a .safetensors file as the file holds it: (shape, bytes)."""
    with open(path, "rb") as f:
        (size,) = struct.unpack("<Q", f.read(8))
        info = json.loads(f.read(size)).get(name)
        if info is None or info["dtype"] != dtype:
            raise Refused(f"{path} has no {dtype} tensor {name}")
        first, end = info["data_offsets"]
        f.seek(8 + size + first)
        return info["shape"], f.read(end - first)


def states_hash(users):
    """The hash of a launch's users' states, each (position, its tokens' bytes, its final x's bytes)."""
    sha = hashlib.sha256()
    for position, tokens, x in users:
        sha.update(struct.pack("<I", position) + tokens + x)
    return sha.digest()


def directories_hash(directories, first, stride):
    """states_hash of the state directories of users 0 on, which start at first + stride u."""
    users = []
    for u, directory in enumerate(directories):
        path = os.path.join(directory, f"decode-{DEVICE_SET}.safetensors")
        shape, tokens = tensor_bytes(path, "tokens", "I32")
        position = shape[0] - 1
        if position != first + stride * u:
            raise Refused(f"user {u}'s state {directory} is at position {position}, the launch's user {u} starts at "
                          f"{first + stride * u}")
        users.append((position, tokens, tensor_bytes(path, "final.x", "BF16")[1]))
    return states_hash(users)


def file_sha256(path):
    sha = hashlib.sha256()
    with open(path, "rb") as f:
        for part in iter(lambda: f.read(1 << 20), b""):
            sha.update(part)
    return sha.digest()


# ---------------------------------------------------------------------------------------------
# The logits file


def header_bytes(vocab, users, user_rows, steps, first, stride, flags, state, binary, load):
    return HEADER.pack(MAGIC, VERSION, HEADER.size, vocab, users, user_rows, steps, first, stride, FP32,
                       steps * users * user_rows, state, binary, load, flags, bytes(108))


def row_position(first, stride, user_rows, step, user, row):
    return first + stride * user + user_rows * step + row


class Writer:
    """A logits file by three calls, as src/weights/dsv41_logits.h writes it: the open, a step's rows, the close."""

    def __init__(self, path, vocab, users, user_rows, steps, first, stride, flags, state, binary, load):
        if flags & ~(ENGRAM | TEACHER_FORCED):
            raise Refused(f"flags {flags:#x}: bits 2 to 31 are zero")
        if not (vocab and users and user_rows and steps and stride):
            raise Refused("a logits file of no vocabulary, users, rows, steps or stride")
        self.shape = (vocab, users, user_rows, steps, first, stride)
        self.closed = header_bytes(vocab, users, user_rows, steps, first, stride, flags, state, binary, load)
        self.file, self.sha, self.steps = open(path, "wb"), hashlib.sha256(self.closed), 0
        self.file.write(header_bytes(vocab, users, user_rows, 0, first, stride, flags, state, binary, load))

    def put(self, data):
        self.sha.update(data)
        self.file.write(data)

    def append(self, positions, tokens, logits):
        """The next step's rows, user by user: each row's position, the token it was fed and its logits."""
        vocab, users, user_rows, steps, first, stride = self.shape
        if self.steps == steps:
            raise Refused(f"a step past the file's {steps}")
        if len(positions) != users * user_rows or len(tokens) != users * user_rows or \
                logits.shape != (users * user_rows, vocab) or logits.dtype != np.float32:
            raise Refused(f"a step is {users * user_rows} rows of {vocab} FP32 logits")
        for i, position in enumerate(positions):
            want = row_position(first, stride, user_rows, self.steps, i // user_rows, i % user_rows)
            if position != want:
                raise Refused(f"step {self.steps}, user {i // user_rows}, row {i % user_rows} is at position "
                              f"{position}, the file's form puts it at {want}")
        self.put(np.stack([positions, tokens], axis=1).astype("<u4").tobytes())
        self.put(logits.astype("<f4").tobytes())
        self.steps += 1

    def close(self):
        if self.steps != self.shape[3]:
            raise Refused(f"{self.steps} steps of {self.shape[3]} appended: the file stays not closed")
        self.file.write(self.sha.digest())
        self.file.seek(0)
        self.file.write(self.closed)
        self.file.close()


class Logits:
    """A closed logits file, checked: its header's fields, each row's position and token in the file's order, and a
    row's logits from the file (mapped)."""

    def __init__(self, path):
        size = os.path.getsize(path)
        if size < HEADER.size:
            raise Refused(f"{path} is truncated: {size} B, less than a header")
        with open(path, "rb") as f:
            (magic, version, header, self.vocab, self.users, self.user_rows, self.steps, self.first, self.stride,
             kind, self.rows, self.state, self.binary, self.load, self.flags, zeros) = HEADER.unpack(f.read(HEADER.size))
        if (magic, version, header, kind) != (MAGIC, VERSION, HEADER.size, FP32):
            raise Refused(f"{path} is not a version {VERSION} logits file of FP32 rows")
        if self.flags & ~(ENGRAM | TEACHER_FORCED) or any(zeros):
            raise Refused(f"{path}: flags {self.flags:#x} or the header's zeros hold a bit this version does not know")
        if not self.steps or not self.rows:
            raise Refused(f"{path} is truncated: its writer did not close it (no steps and rows in its header)")
        step_rows = self.users * self.user_rows
        want = HEADER.size + self.steps * step_rows * (8 + 4 * self.vocab) + 32
        if self.rows != self.steps * step_rows or size != want:
            raise Refused(f"{path} is truncated: {size} B, where its header's {self.steps} steps of {step_rows} rows "
                          f"take {want}")
        sha = hashlib.sha256()
        with open(path, "rb") as f:
            for left in range(size - 32, 0, -(1 << 24)):
                sha.update(f.read(min(left, 1 << 24)))
            if f.read(32) != sha.digest():
                raise Refused(f"{path}: its digest is not its bytes': changed after its writer closed it")
        self.path = path
        self.words = np.memmap(path, dtype="<u4", mode="r", offset=HEADER.size,
                               shape=(self.steps, step_rows * (2 + self.vocab)))
        table = np.array(self.words[:, : 2 * step_rows]).reshape(self.rows, 2)
        self.position, self.token = table[:, 0].astype(np.int64), table[:, 1].astype(np.int64)
        for r, position in enumerate(self.position):
            want = row_position(self.first, self.stride, self.user_rows, *self.place(r))
            if position != want:
                raise Refused(f"{path}: {self.name(r)} is at position {position}, the file's form puts it at {want}")
        if len(set(self.position.tolist())) != self.rows:
            raise Refused(f"{path}: a position is there twice ({self.user_rows} rows over {self.steps} steps pass the "
                          f"users' stride {self.stride})")

    def place(self, r):
        """Row r of the file as (step, user, row)."""
        step_rows = self.users * self.user_rows
        return r // step_rows, r % step_rows // self.user_rows, r % self.user_rows

    def name(self, r):
        return "step {}, user {}, row {}".format(*self.place(r))

    def logits(self, r):
        step_rows = self.users * self.user_rows
        at = 2 * step_rows + r % step_rows * self.vocab
        return self.words[r // step_rows, at : at + self.vocab].view("<f4")

    def described(self):
        return {"path": self.path, "users": self.users, "user_rows": self.user_rows, "steps": self.steps,
                "first": self.first, "stride": self.stride, "rows": self.rows, "engram": bool(self.flags & ENGRAM),
                "state": self.state.hex(), "binary": self.binary.hex(), "load": self.load.hex()}


def require_scored(file, directories, n, tokens, binary):
    """What `score` asks of a file past its form: teacher forced, the states the directories', every row inside the
    cut's rows (`tokens` from position n, the last the text's next) on the text's token."""
    if not file.flags & TEACHER_FORCED:
        raise Refused(f"{file.path} is not teacher forced (flags bit 1): its rows' tokens are not the text's")
    if binary is not None and binary != file.binary.hex():
        raise Refused(f"{file.path} was written by the executable {file.binary.hex()}, not {binary}")
    if len(directories) != file.users:
        raise Refused(f"{len(directories)} state directories for the file's {file.users} users")
    if directories_hash(directories, file.first, file.stride) != file.state:
        raise Refused(f"{file.path}: its states' hash {file.state.hex()} is not these state directories': a wrong "
                      "state")
    rows = len(tokens) - 1
    for r in range(file.rows):
        position = int(file.position[r])
        if not n <= position < n + rows:
            raise Refused(f"{file.path}: {file.name(r)} at position {position} is outside the cut's rows, {n} to "
                          f"{n + rows - 1}")
        if file.token[r] != tokens[position - n]:
            raise Refused(f"{file.path}: {file.name(r)} at position {position} was fed token {file.token[r]}, the "
                          f"text's is {tokens[position - n]}")


# ---------------------------------------------------------------------------------------------
# The score and the test's writer (the reference host)


def reference(ckpt, cont, rows_cache_gb=8):
    """The cut's continuation under CONT_DIR for the head: the reference, the cut's position, the text's tokens to
    the cut's end, and R2r's stream on its final x."""
    import torch
    from safetensors import safe_open

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import dsv41_ref as R
    import dsv41_state as S

    with safe_open(os.path.join(cont, f"cont-{DEVICE_SET}.safetensors"), framework="pt") as f:
        n, x, tokens = int(f.metadata()["position"]), f.get_tensor("final.x"), f.get_tensor("tokens").tolist()
    with safe_open(os.path.join(cont, f"decode-{DEVICE_SET}.safetensors"), framework="pt") as f:
        ids = f.get_tensor("tokens")[:n].tolist() + tokens
    ref = R.Ref(ckpt, max_seq_len=len(ids) + 128, max_batch=1, cache_gb=rows_cache_gb)
    stream = R.Stream(ref, S.set_variants([DEVICE_SET])[DEVICE_SET])
    stream.x = x[None]
    return torch, S, ref, n, ids, stream


# The rows a head call takes: tools/dsv41_state.py row_scores', so a row's logits are the bits cont.json was scored on.
HEAD_ROWS = 128


def score(args):
    file = Logits(args.logits)
    torch, S, ref, n, ids, stream = reference(args.ckpt, args.cont)
    rows = len(ids) - 1 - n
    require_scored(file, args.states, n, ids[n:], args.binary)
    release = S.release_rows(ref, args.against, ids[:-1], n)
    at = {int(position) - n: r for r, position in enumerate(file.position)}
    out = {key: [] for key in ("position", "step", "user", "row", "kl", "top", "nll", "r2r_kl", "r2r_top")}
    for r0 in range(0, rows, HEAD_ROWS):
        held = [k for k in range(r0, min(rows, r0 + HEAD_ROWS)) if k in at]
        if not held:
            continue
        p = S.log_probabilities(ref, release, r0, r0 + HEAD_ROWS)[[k - r0 for k in held]]
        own = S.log_probabilities(ref, stream, r0, r0 + HEAD_ROWS)[[k - r0 for k in held]]
        q = torch.log_softmax(torch.from_numpy(np.stack([file.logits(at[k]) for k in held])).double(), -1)
        text = torch.tensor([ids[n + k + 1] for k in held])[:, None]
        out["position"] += [n + k for k in held]
        for key, values in zip(("step", "user", "row"), zip(*(file.place(at[k]) for k in held))):
            out[key] += values
        out["kl"] += (p.exp() * (p - q)).sum(-1).tolist()
        out["top"] += q.argmax(-1).tolist()
        out["nll"] += (-q.gather(1, text))[:, 0].tolist()
        out["r2r_kl"] += (own.exp() * (own - q)).sum(-1).tolist()
        out["r2r_top"] += own.argmax(-1).tolist()
    out = {"cut": n, "file": file.described(), **out}
    with open(args.out, "w") as f:
        json.dump(out, f)
    print(f"{args.logits}: {file.rows} rows of the cut at {n} scored against {args.against}'s rows\n" + nearness(out))


def write(args):
    torch, S, ref, n, ids, stream = reference(args.ckpt, args.cont)
    rows, step_rows = len(ids) - 1 - n, args.users * args.user_rows
    logits = np.concatenate([ref.logits(stream, stream.x[:, r0 : r0 + HEAD_ROWS])[0].numpy()
                             for r0 in range(0, rows, HEAD_ROWS)])
    out = Writer(args.out, logits.shape[1], args.users, args.user_rows, args.steps, n, args.stride,
                 ENGRAM | TEACHER_FORCED, directories_hash(args.states, n, args.stride),
                 file_sha256(os.path.abspath(__file__)), bytes(32))
    for step in range(args.steps):
        positions = [row_position(n, args.stride, args.user_rows, step, i // args.user_rows, i % args.user_rows)
                     for i in range(step_rows)]
        if positions[-1] >= n + rows:
            raise Refused(f"step {step}'s rows reach position {positions[-1]}, past the cut's {n + rows - 1}")
        out.append(positions, [ids[p] for p in positions], logits[[p - n for p in positions]])
    out.close()
    print(f"{args.out}: {args.steps} steps of {step_rows} rows from {args.cont}'s {DEVICE_SET} rows")


# ---------------------------------------------------------------------------------------------
# The table

BUCKETS = [("under 16K", 0, 16000), ("16K to 64K", 16000, 64000), ("64K to 100K", 64000, 1 << 30)]
SETS = ("R2r", "R0", "device")
WANTED, SHORT = 2000, 1500
KL_BAR, TOP_BAR, NLL_BAR = 1.5, -1.0, 1.0
HEADER_TEXT = """A session continued past each cut, teacher-forced, measured on the CPU reference. The row at position p
predicts token p + 1. Every KL is KL(h.pt's row || the row) in nats: R0's rows are the long prefill's own (h.pt)
for every side.
F, the floor, is that KL for R0 continued past the cut as one chunk: the release against itself at another batch
shape (FP4 index scores move the top 512 across a rounding edge). Nothing finer than F is claimed. F is over the
rows of the cuts that ran R0 (its count is beside it).
R2r is the device's formats. Its added rows take Engram from the release's table rows as shipped (E4M3 by row
scale), wkv as BFP8 at 5 significant bits on the release's FP8 activation and the gate in FP32: not the load's
packed rows and BFP8 projection, a known difference between R2r and the device.
Rows counted for the gate: those whose predicted token is the assistant's by the assistant mask (mask[p + 1]); the
first assistant token after a tool result or a user turn is counted (it is sampled). The other rows are prefill.
The gate, a bucket, on those rows: mean KL(device) at most 1.5 x mean KL(R2r); top-1 with h.pt's within 1 point of
R2r's; the text's NLL within 1% of R0 continued's. That NLL is the chunk's, not h.pt's: it has the device's batch
shape, so the shape's part cancels; h.pt's is beside it and is the only one on a cut that did not run R0. The
excess ratio (KL(x) - F) / (KL(R2r) - F) is a diagnostic, not a gate.
A standard error (in brackets) takes rows as independent; they are one session's consecutive positions, so it is a
lower bound. A ratio's is by the delta method on paired rows. A bucket counts a position once."""


def se(v):
    return float(np.std(v, ddof=1) / np.sqrt(len(v))) if len(v) > 1 else float("nan")


def mean_se(v, scale=1.0, digits=6):
    return f"{scale * np.mean(v):.{digits}f} ({scale * se(v):.{digits}f})" if len(v) else "none"


def ratio(num, den, scale=1.0, digits=2):
    """mean(num) / mean(den) over paired rows."""
    if not len(num):
        return "none"
    r = num.mean() / den.mean()
    return f"{scale * r:.{digits}f} ({scale * se(num - r * den) / abs(den.mean()):.{digits}f})"


def spread(v):
    return [f"{np.median(v):.1e}", f"{np.percentile(v, 99):.5f}"] if len(v) else ["none", "none"]


def rows_with(c, *names):
    """The rows every one of the sets has, as a dict of the same arrays."""
    has = np.all([~np.isnan(c[name + ".kl"]) for name in names], axis=0)
    return {key: value[has] for key, value in c.items()}


TITLES = ["Cut or bucket", "rows", "KL, R2r", "median", "p99", "top-1, R2r %", "rows with R0 continued",
          "F: KL, R0 continued", "median", "p99", "top-1, R0 continued %", "KL(R2r) - F, paired", "KL(R2r) / F",
          "NLL, h.pt", "NLL, R0 continued", "NLL, R2r", "R2r's NLL over h.pt's %", "R2r's NLL over R0 continued's %"]
DEVICE_TITLES = ["rows with the device's", "KL, device", "KL(device) / KL(R2r), gate 1.5", "top-1, device %",
                 "top-1, device less R2r, points, gate -1", "device's NLL over R0 continued's %, gate 1",
                 "excess ratio, device"]


def device_cells(c):
    d, both = rows_with(c, "device"), rows_with(c, "device", "R0")
    return [str(len(d["device.kl"])), mean_se(d["device.kl"]), ratio(d["device.kl"], d["R2r.kl"]),
            mean_se(d["device.agree"], 100, 2), mean_se(d["device.agree"] - d["R2r.agree"], 100, 2),
            ratio(both["device.nll"] - both["R0.nll"], both["R0.nll"], 100),
            ratio(both["device.kl"] - both["R0.kl"], both["R2r.kl"] - both["R0.kl"])]


def line(name, c, device):
    if not len(c["position"]):
        return f"| {name} | 0 |"
    f = rows_with(c, "R0")
    nll = f"{f['R0.nll'].mean():.4f}" if len(f["position"]) else "none"
    cells = [name, str(len(c["position"])), mean_se(c["R2r.kl"]), *spread(c["R2r.kl"]),
             mean_se(c["R2r.agree"], 100, 2), str(len(f["position"])), mean_se(f["R0.kl"]), *spread(f["R0.kl"]),
             mean_se(f["R0.agree"], 100, 2), mean_se(f["R2r.kl"] - f["R0.kl"]), ratio(f["R2r.kl"], f["R0.kl"]),
             f"{c['release.nll'].mean():.4f}", nll, f"{c['R2r.nll'].mean():.4f}",
             ratio(c["R2r.nll"] - c["release.nll"], c["release.nll"], 100),
             ratio(f["R2r.nll"] - f["R0.nll"], f["R0.nll"], 100)]
    return "| " + " | ".join(cells + (device_cells(c) if device else [])) + " |"


def only(c, keep):
    return {key: value[keep] for key, value in c.items()}


def bucket(cuts, low, high):
    """The cuts in a bucket as one, a position once (the lowest cut that holds it)."""
    seen, parts = set(), []
    for c in cuts:
        if low <= c["position"][0] < high:
            parts.append(only(c, np.array([p not in seen for p in c["position"]], dtype=bool)))
            seen.update(c["position"].tolist())
    return {key: np.concatenate([part[key] for part in parts]) for key in parts[0]} if parts else None


def table(title, groups, subsets, device):
    titles = TITLES + (DEVICE_TITLES if device else [])
    print(f"\n{title}\n\n| " + " | ".join(titles) + " |\n|" + "---|" * len(titles))
    for name, c in groups:
        for label, keep in subsets:
            print(line(f"{name}{label}", only(c, keep(c)), device))


def device_rows(scores, n, rows):
    """A cut's device rows from its score files, by row of the cut (none: NaN)."""
    out = {key: np.full(rows, np.nan) for key in ("kl", "top", "nll")}
    for s in scores:
        at = np.array(s["position"]) - n
        if not np.isnan(out["kl"][at]).all():
            raise Refused(f"{s['file']['path']}: a position of the cut at {n} is in two score files")
        for key in out:
            out[key][at] = s[key]
    return out


def load(directory, mask, scores):
    c = json.load(open(os.path.join(directory, "cont.json")))
    n, sets = c["positions"], dict(c["scores"])
    release = sets["release"]
    rows = len(release["top"])
    if len(mask) < n + 1 + rows:
        raise ValueError(f"the mask has {len(mask)} positions, {directory} needs {n + 1 + rows}")
    sets["device"] = device_rows([s for s in scores if s["cut"] == n], n, rows)
    cut = {"position": n + np.arange(rows), "assistant": mask[n + 1 : n + 1 + rows],
           "release.nll": np.array(release["nll"])}
    for name in SETS:
        s = sets.get(name) or {"kl": [np.nan] * rows, "top": release["top"], "nll": [np.nan] * rows}
        if len(s["kl"]) != rows:
            raise ValueError(f"{directory}: {name} has {len(s['kl'])} rows, the cut {rows}")
        cut[name + ".kl"], cut[name + ".nll"] = np.array(s["kl"]), np.array(s["nll"])
        cut[name + ".agree"] = (np.array(s["top"]) == np.array(release["top"])).astype(float)
    return cut


def gate(c):
    """The gate's three lines over a bucket's assistant rows that hold the device's: each (the line, whether it
    passes), then whether all three do."""
    d = rows_with(only(c, c["assistant"]), "device")
    both, floor = rows_with(d, "R0"), rows_with(only(c, c["assistant"]), "R0")
    count = len(d["position"])
    if not count:
        return [], False
    kl = d["device.kl"].mean() <= KL_BAR * d["R2r.kl"].mean()
    top = 100 * (d["device.agree"].mean() - d["R2r.agree"].mean()) >= TOP_BAR
    judged = len(both["position"]) > 0
    nll = judged and 100 * (both["device.nll"].mean() / both["R0.nll"].mean() - 1) <= NLL_BAR
    lines = [
        (f"KL: device {mean_se(d['device.kl'])}, R2r {mean_se(d['R2r.kl'])}, device over R2r "
         f"{ratio(d['device.kl'], d['R2r.kl'])}, at most {KL_BAR}; F {mean_se(floor['R0.kl'])} over "
         f"{len(floor['position']):,} rows", kl),
        (f"top-1 with h.pt's: device {mean_se(d['device.agree'], 100, 2)}%, R2r {mean_se(d['R2r.agree'], 100, 2)}%, "
         f"device less R2r {mean_se(d['device.agree'] - d['R2r.agree'], 100, 2)} points, at least {TOP_BAR}", top),
        (f"NLL: device over R0 continued {ratio(both['device.nll'] - both['R0.nll'], both['R0.nll'], 100)}% over "
         f"{len(both['position']):,} rows, at most +{NLL_BAR} (one-sided); device over h.pt "
         f"{ratio(d['device.nll'] - d['release.nll'], d['release.nll'], 100)}% over {count:,} rows"
         + ("" if judged else "; not judged: no device row holds R0 continued"), nll)]
    return lines, kl and top and nll


def gate_block(name, c):
    lines, passes = gate(c)
    held, rows = len(rows_with(only(c, c["assistant"]), "device")["position"]), int(c["assistant"].sum())
    if not lines:
        print(f"\nThe gate, {name}: no device rows.")
        return
    short = f", short of the {WANTED:,} wanted" if held < WANTED else ""
    print(f"\nThe gate, {name}: {'PASS' if passes else 'FAIL'} over {held:,} of its {rows:,} assistant rows{short}")
    for text, ok in lines:
        print(f"  {'PASS' if ok else 'FAIL'}  {text}")
    d, floor = rows_with(only(c, c["assistant"]), "device", "R0"), "none"
    if len(d["position"]):
        floor = ratio(d["device.kl"] - d["R0.kl"], d["R2r.kl"] - d["R0.kl"])
    print(f"  diagnostic: excess ratio (KL(device) - F) / (KL(R2r) - F) {floor}")


def nearness(s):
    """A score file's rows beside R2r's own: the rows whose top token is not R2r's row's, and the rows farthest
    from it."""
    kl, apart = np.array(s["r2r_kl"]), int((np.array(s["top"]) != np.array(s["r2r_top"])).sum())
    far = "; ".join(f"{kl[i]:.6f} at {s['position'][i]:,} (step {s['step'][i]}, user {s['user'][i]}, row {s['row'][i]})"
                    for i in np.argsort(-kl, kind="stable")[:FARTHEST])
    f = s["file"]
    return (f"{f['path']}: the cut at {s['cut']:,}, {f['steps']} steps of {f['users']} users of {f['user_rows']} rows "
            f"from {f['first']:,}, Engram's adds {'on' if f['engram'] else 'off'}; executable {f['binary'][:16]}, "
            f"load {f['load'][:16]}, states {f['state'][:16]}\n"
            f"  rows whose top token is not R2r's own row's: {apart:,} of {len(kl):,}; KL(R2r's row || the row) mean "
            f"{kl.mean():.6f}; the {min(FARTHEST, len(kl))} farthest: {far}")


def tables(args):
    mask = np.load(args.mask).astype(bool)
    scores = [json.load(open(path)) for path in args.device]
    cuts = sorted((load(d, mask, scores) for d in args.cont), key=lambda c: c["position"][0])
    unplaced = {s["cut"] for s in scores} - {int(c["position"][0]) for c in cuts}
    if unplaced:
        raise Refused(f"score files of cuts not in the table: {sorted(unplaced)}")
    device = bool(scores)
    groups = [(f"{c['position'][0]:,}", c) for c in cuts]
    groups += [(label, b) for label, low, high in BUCKETS if (b := bucket(cuts, low, high)) is not None]
    print(HEADER_TEXT)
    table("Rows whose predicted token is the assistant's (the gate's)", groups, [("", lambda c: c["assistant"])],
          device)
    for name, c in groups[len(cuts) :]:
        count = int(c["assistant"].sum())
        if count < SHORT:
            print(f"\n{name}: {count:,} assistant rows of {len(c['assistant']):,} positions, short of the "
                  f"{WANTED:,} wanted; read its SE.")
    if device:
        for name, c in groups[len(cuts) :]:
            gate_block(name, c)
        print("\nThe device's files, each beside R2r's own rows (cont-R2r's final x through the head):")
        for s in scores:
            print(nearness(s))
    table("Every row, and the rows whose predicted token is not the assistant's as their own lines", groups,
          [("", lambda c: np.ones(len(c["position"]), dtype=bool)), (", other rows", lambda c: ~c["assistant"])],
          device)


# ---------------------------------------------------------------------------------------------
# The self test: no checkpoint. With a directory, the C++ writer's files in it (its logits file and its two states)
# are held to this file's writer and hash.

TEST_USERS = [(3, np.array([0, 17, 129279, 5], "<i4").tobytes(), np.array([0x3F80, 0xBF80, 0, 0x7F7F], "<u2").tobytes()),
              (19, (np.arange(20) * 3).astype("<i4").tobytes(), np.array([1, 2, 3], "<u2").tobytes())]
TEST_STATES_HASH = "0e9b3bc7cd26dcd90a3c21fdf0ed2ba0d62f7e0cb3f123872e58445fcc059039"
TEST_SHAPE = dict(vocab=1000, users=2, user_rows=4, steps=3, first=3, stride=16)


def test_row(r, vocab):
    """Row r of the test file's logits, the same integers as the C++ writer's."""
    v = np.arange(vocab, dtype=np.uint64)
    return ((((r * 2654435761 + v * 40503) & 0xFFFFFFFF) >> 8 & 0xFFFF).astype(np.float32) - 32768) / 256


def test_writer(path, steps, flags=ENGRAM | TEACHER_FORCED, exchanged=()):
    """The test's logits file by this file's writer with its first `steps` steps appended, not closed; rows
    `exchanged` (two rows of the file) hold each other's logits."""
    shape = TEST_SHAPE
    out = Writer(path, flags=flags, state=bytes.fromhex(TEST_STATES_HASH), binary=bytes(range(32)),
                 load=bytes(range(32, 64)), **shape)
    step_rows = shape["users"] * shape["user_rows"]
    other = dict(zip(exchanged, reversed(exchanged)))
    for step in range(steps):
        rows = range(step * step_rows, (step + 1) * step_rows)
        positions = [row_position(shape["first"], shape["stride"], shape["user_rows"], step, i // shape["user_rows"],
                                  i % shape["user_rows"]) for i in range(step_rows)]
        out.append(positions, [p * 7919 % shape["vocab"] for p in positions],
                   np.stack([test_row(other.get(r, r), shape["vocab"]) for r in rows]))
    return out


def test_file(path, **how):
    test_writer(path, TEST_SHAPE["steps"], **how).close()
    return path


def refused(what, call):
    try:
        call()
    except Refused as error:
        if what not in str(error):
            raise AssertionError(f"refused, but not by name ({what}): {error}")
        return
    raise AssertionError(f"not refused: {what}")


def test_states(directory, users):
    """A state directory a user under `directory`, each a decode-R2r.safetensors of the user's tensors."""
    out = []
    for u, (_, tokens, x) in enumerate(users):
        os.makedirs(os.path.join(directory, f"u{u}"), exist_ok=True)
        header = json.dumps({"final.x": {"dtype": "BF16", "shape": [1, len(x) // 2], "data_offsets": [0, len(x)]},
                             "tokens": {"dtype": "I32", "shape": [len(tokens) // 4],
                                        "data_offsets": [len(x), len(x) + len(tokens)]}}).encode()
        with open(os.path.join(directory, f"u{u}", f"decode-{DEVICE_SET}.safetensors"), "wb") as f:
            f.write(struct.pack("<Q", len(header)) + header + x + tokens)
        out.append(os.path.join(directory, f"u{u}"))
    return out


def test_table(directory):
    """Two cuts' cont.json under `directory` and a device score a cut: (the mask, the cont directories, a score a
    cut whose rows are R2r's)."""
    random = np.random.default_rng(33)
    mask = random.random(20000) < 0.8
    conts, scores = [], []
    for n, rows, sets in ((100, 48, ("R2r", "R0")), (17000, 32, ("R2r",))):
        release = {"top": random.integers(0, 9, rows).tolist(), "nll": random.random(rows).tolist()}
        made = {name: {"kl": (0.01 * random.random(rows)).tolist(), "nll": (np.array(release["nll"]) * 0.99).tolist(),
                       "top": [t if random.random() < 0.9 else 9 for t in release["top"]]} for name in sets}
        conts.append(os.path.join(directory, f"c-{n}"))
        os.makedirs(conts[-1], exist_ok=True)
        with open(os.path.join(conts[-1], "cont.json"), "w") as f:
            json.dump({"positions": n, "scores": {"release": release, **made}}, f)
        scores.append({"cut": n, "position": list(range(n, n + rows)), "step": [0] * rows, "user": [0] * rows,
                       "row": [0] * rows, **made["R2r"], "r2r_kl": [0.0] * rows, "r2r_top": made["R2r"]["top"],
                       "file": {"path": f"file-{n}", "users": 1, "user_rows": 1, "steps": rows, "first": n,
                                "stride": 1, "rows": rows, "engram": True, "state": "", "binary": "", "load": ""}})
    return mask, conts, scores


def self_test(directory):
    assert HEADER.size == 256
    assert states_hash(TEST_USERS).hex() == TEST_STATES_HASH, states_hash(TEST_USERS).hex()
    shape = TEST_SHAPE
    with tempfile.TemporaryDirectory() as tmp:
        states = test_states(tmp, TEST_USERS)
        assert directories_hash(states, shape["first"], shape["stride"]).hex() == TEST_STATES_HASH
        refused("starts at", lambda: directories_hash(states, shape["first"], shape["stride"] + 1))
        path = test_file(os.path.join(tmp, "logits"))
        file = Logits(path)
        assert (file.vocab, file.users, file.user_rows, file.steps, file.first, file.stride) == tuple(shape.values())
        assert file.flags == ENGRAM | TEACHER_FORCED and file.rows == 24 and file.place(13) == (1, 1, 1)
        assert file.position[13] == 3 + 16 + 4 + 1 and file.token[13] == file.position[13] * 7919 % 1000
        assert all(np.array_equal(file.logits(r), test_row(r, 1000)) for r in range(file.rows))
        tokens = [p * 7919 % 1000 for p in range(3, 3 + 16 + 12 + 1)]
        require_scored(file, states, 3, tokens, bytes(range(32)).hex())
        other_x = [TEST_USERS[0][:2] + (bytes(8),), TEST_USERS[1]]
        refused("a wrong state", lambda: require_scored(file, test_states(os.path.join(tmp, "other"), other_x), 3,
                                                        tokens, None))
        refused("state directories for", lambda: require_scored(file, states[:1], 3, tokens, None))
        refused("outside the cut's rows", lambda: require_scored(file, states, 3, tokens[:-4], None))
        refused("the text's is", lambda: require_scored(file, states, 3, tokens[:5] + [1001] + tokens[6:], None))
        refused("written by the executable", lambda: require_scored(file, states, 3, tokens, "00"))
        free = Logits(test_file(os.path.join(tmp, "free"), flags=ENGRAM))
        refused("not teacher forced", lambda: require_scored(free, states, 3, tokens, None))
        whole = open(path, "rb").read()

        def changed(data):
            with open(os.path.join(tmp, "changed"), "wb") as f:
                f.write(data)
            return lambda: Logits(os.path.join(tmp, "changed"))

        refused("truncated", changed(whole[:-1]))
        refused("truncated", changed(whole[:100]))
        refused("truncated", changed(whole + b"\0"))
        refused("its digest is not its bytes'", changed(whole[:5000] + bytes([whole[5000] ^ 1]) + whole[5001:]))
        refused("does not know", changed(whole[:144] + struct.pack("<I", 7) + whole[148:]))
        refused("does not know", changed(whole[:200] + b"\1" + whole[201:]))
        refused("not a version", changed(b"X" + whole[1:]))
        step = 8 * 8 + 8 * 4 * 1000
        moved = whole[:256] + whole[256 + step : 256 + 2 * step] + whole[256 : 256 + step] + whole[256 + 2 * step : -32]
        refused("the file's form puts it at", changed(moved + hashlib.sha256(moved).digest()))
        refused("bits 2 to 31", lambda: test_file(os.path.join(tmp, "flags"), flags=4))
        stopped = test_writer(os.path.join(tmp, "open"), 2)
        refused("stays not closed", stopped.close)
        stopped.file.close()
        refused("did not close", lambda: Logits(os.path.join(tmp, "open")))
        # Two rows' logits exchanged by a writer leave a file that reads: only the score can tell.
        exchanged = Logits(test_file(os.path.join(tmp, "exchanged"), exchanged=(5, 6)))
        assert np.array_equal(exchanged.logits(5), test_row(6, 1000))

        mask, conts, scores = test_table(tmp)
        cuts = [load(d, mask, scores) for d in conts]
        low = bucket(cuts, 0, 16000)
        assert device_cells(low)[1:3] == [mean_se(low["R2r.kl"]), "1.00 (0.00)"]
        assert gate(low)[1] and [ok for _, ok in gate(low)[0]] == [True, True, True]
        assert not gate(bucket(cuts, 16000, 64000))[1], "a bucket with no R0 continued is not judged"
        for key, change, at in (("kl", lambda v: 1.6 * v, 0), ("top", lambda v: v + 10, 1), ("nll", lambda v: 1.03 * v, 2)):
            worse = [dict(s, **{key: change(np.array(s[key])).tolist()}) for s in scores]
            lines, passes = gate(bucket([load(d, mask, worse) for d in conts], 0, 16000))
            assert not passes and [ok for _, ok in lines] == [i != at for i in range(3)], key
        refused("in two score files", lambda: load(conts[0], mask, scores + scores[:1]))
        partial = dict(scores[0], **{key: scores[0][key][:8] for key in ("position", "kl", "top", "nll")})
        assert device_cells(load(conts[0], mask, [partial]))[0] == "8"
        assert "not R2r's own row's: 0 of 48" in nearness(scores[0])

        if directory:
            made = os.path.join(directory, "logits")
            assert open(made, "rb").read() == whole, f"{made} is not this writer's file byte for byte"
            assert Logits(made).state.hex() == TEST_STATES_HASH
            theirs = [os.path.join(directory, f"u{u}") for u in range(len(TEST_USERS))]
            assert directories_hash(theirs, shape["first"], shape["stride"]).hex() == TEST_STATES_HASH
            refused("did not close", lambda: Logits(os.path.join(directory, "open")))
    print("dsv41 logits self test: the logits file's round trip, its refusals by name, the states' hash, the gate's "
          "lines" + (f"; {directory}'s files (the C++ writer's) are this writer's byte for byte" if directory else ""))


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--self-test":
        self_test(sys.argv[2] if len(sys.argv) > 2 else None)
        return
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = ap.add_subparsers(dest="command", required=True)
    t = commands.add_parser("table")
    t.add_argument("mask", help="the assistant mask of the text's positions (.npy)")
    t.add_argument("cont", nargs="+", help="a cut's continuation directory (its cont.json)")
    t.add_argument("--device", nargs="+", default=[], metavar="SCORE.json", help="score files of the cuts' device rows")
    for name, call in (("score", score), ("write", write)):
        s = commands.add_parser(name)
        s.set_defaults(call=call)
        s.add_argument("--ckpt", required=True, help="the release's directory")
        s.add_argument("--cont", required=True, help="the cut's continuation directory")
        s.add_argument("--states", required=True, nargs="+", help="the users' state directories, user 0 first")
        s.add_argument("--out", required=True)
    s.add_argument("--users", required=True, type=int)
    s.add_argument("--user-rows", required=True, type=int)
    s.add_argument("--steps", required=True, type=int)
    s.add_argument("--stride", required=True, type=int)
    s = commands.choices["score"]
    s.add_argument("--against", required=True, help="the prefill whose own rows (h.pt) the rows are scored against")
    s.add_argument("--logits", required=True, help="the logits file")
    s.add_argument("--binary", metavar="HEX", help="the SHA-256 the file's writer's executable must have")
    args = ap.parse_args()
    try:
        tables(args) if args.command == "table" else args.call(args)
    except Refused as error:
        sys.exit(f"refused: {error}")


if __name__ == "__main__":
    main()

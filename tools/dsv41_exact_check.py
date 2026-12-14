#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""dsv41_exact_check.py --base http://HOST:PORT --key-file FILE --model NAME [--runs N] [--max-tokens N]
       [--write FILE | --expect FILE]

Whether a served endpoint's reply is its prompt's alone: at temperature 0 with a fixed seed each of eight short
prompts is asked alone, beside three others and four at once, --runs times each, and every reply of a prompt is held
to be the same one. A line a prompt, PASS or FAIL, with the count of distinct replies and, where two part, the token
index they part at (by the endpoint's render route) and which askings gave which; a last line counts the prompts
that gave more than one reply; exit 1 where one failed. Replies are compared by hash and no reply text is printed.
Standard library only.

Its two modes, and what each can show:

--write FILE keeps each prompt's reply's hash and --expect FILE holds a build to them. This is a test of builds
whose drafts are the reference build's: a change of a launch's schedule, of placement, of the front, the pipeline
or the hand-off. Such a build gives the reference's hashes,
and one that does not has changed what a verify row
computes. It is no test of a build that changes the drafts or how many of them a verify commits (the draft block,
the drafter's rings, the accept's rows): a verify row's last bits go by which rows of its context were verified
with it and which before it, so another accept pattern takes a near tie the other way now and then, and such a
build's hashes are not the reference's with no row at fault. Its test is the device against its proxy at every
step on real states with drafts accepted. A hash that changed there is no fault, and one
that did not is no proof.

With neither flag the check is of seats and runs alone: one reply a prompt whoever its neighbours are and whichever
room it was given. The default --max-tokens keeps a reply under position 512, where a build gives one reply a
prompt. Past it a reply parts by room on the release's drafts themselves (a row's selected positions
reach its unit in the scan deal's order): a reference build gives 2 of the 8 prompts more than one reply at
--max-tokens 500 and 4 at 800, none parting before token 460. So a FAIL at a longer --max-tokens is a fault only
where the reference build passes the same asking.
"""
import argparse, concurrent.futures as cf, hashlib, http.client, json, sys, time, urllib.parse

parser = argparse.ArgumentParser(usage=__doc__)
parser.add_argument("--base", required=True)
parser.add_argument("--key-file", required=True)
parser.add_argument("--model", required=True)
parser.add_argument("--runs", type=int, default=2)
parser.add_argument("--max-tokens", type=int, default=400)
parser.add_argument("--write", default="")
parser.add_argument("--expect", default="")
args = parser.parse_args()
if args.write and args.expect:
    sys.exit("dsv41_exact_check: --write and --expect are one or the other")
url = urllib.parse.urlsplit(args.base)
key = open(args.key_file).read().strip()
HEAD = {"Authorization": "Bearer " + key, "Content-Type": "application/json"}

PROMPTS = {
    "reasoning": "A train leaves a station at 9:15 going 80 km/h; another leaves the same station at 10:00 going "
                 "110 km/h on the same track. When does the second catch the first? Reason step by step.",
    "code": "Write a Python function that merges overlapping intervals, with a short docstring and three tests.",
    "prose": "Describe a walk along a river in autumn in about three paragraphs.",
    "explain": "Explain the difference between a mutex and a semaphore to a new programmer, with one example of "
               "each.",
    "proof": "Prove that the sum of the first n odd numbers is n squared, then give two worked examples.",
    "sql": "Write a SQL query that finds the three customers with the highest total order value in each month of "
           "2023, and explain each clause.",
    "story": "Tell a short story about a lighthouse keeper who finds a message in a bottle.",
    "compare": "Compare TCP and UDP for a new network engineer: when to use each, with three concrete examples.",
}
NAMES = list(PROMPTS)
# The prompts asked beside each other: four a group, a room each at the 4-user shape.
GROUPS = [NAMES[at:at + 4] for at in range(0, len(NAMES), 4)]


def post(path, body):
    """(status, parsed JSON or {}). A 429 is asked again: a room was not free yet."""
    for _ in range(60):
        c = http.client.HTTPConnection(url.hostname, url.port, timeout=900)
        c.request("POST", path, json.dumps(body), HEAD)
        r = c.getresponse()
        raw = r.read()
        c.close()
        if r.status != 429:
            break
        time.sleep(0.5)
    try:
        return r.status, json.loads(raw)
    except ValueError:
        return r.status, {}


def ask(name):
    """A reply as (reasoning, content), or the status that came in its place."""
    status, reply = post("/v1/chat/completions",
                         {"model": args.model, "max_tokens": args.max_tokens, "temperature": 0, "seed": 7,
                          "messages": [{"role": "user", "content": PROMPTS[name]}]})
    if status != 200:
        return "status %s" % status
    message = reply["choices"][0]["message"]
    return (message.get("reasoning_content") or "", message.get("content") or "")


def together(names):
    with cf.ThreadPoolExecutor(len(names)) as pool:
        return list(pool.map(ask, names))


def ids(text):
    status, reply = post("/v1/completions/render", {"model": args.model, "prompt": text})
    if status != 200 or "token_ids" not in reply:
        sys.exit("dsv41_exact_check: the render route answered %s for a reply's token ids" % status)
    return reply["token_ids"]


def parting(a, b):
    """The index of the first token two replies do not share, counted from the reply's first."""
    x, y = [ids(p) if p else [] for p in a], [ids(p) if p else [] for p in b]
    x, y = x[0] + x[1], y[0] + y[1]
    return next((i for i in range(min(len(x), len(y))) if x[i] != y[i]), min(len(x), len(y)))


def digest(reply):
    return hashlib.sha256("\x00".join(reply).encode()).hexdigest()[:16]


# Each prompt's replies as (how it was asked, the reply).
replies = {name: [] for name in NAMES}
for _ in range(args.runs):
    for name in NAMES:
        replies[name].append(("alone", ask(name)))
    for group in GROUPS:
        for at in range(len(group)):
            order = group[at:] + group[:at]
            for name, reply in zip(order, together(order)):
                replies[name].append(("beside three others", reply))
    for name in NAMES:
        replies[name] += [("four at once", reply) for reply in together([name] * 4)]

expected = json.load(open(args.expect)) if args.expect else {}
if args.expect and sorted(expected) != sorted(NAMES):
    sys.exit(f"dsv41_exact_check: {args.expect} holds the hashes of {sorted(expected)}, not of these prompts")
failed, kept, parted = [], {}, 0
for name in NAMES:
    asked = replies[name]
    unanswered = [reply for _, reply in asked if isinstance(reply, str)]
    if unanswered:
        print(f"FAIL {name}: {len(unanswered)} of {len(asked)} askings not answered, the first {unanswered[0]}")
        failed.append(name)
        continue
    distinct = []
    for _, reply in asked:
        if reply not in distinct:
            distinct.append(reply)
    kept[name] = digest(distinct[0])
    detail = f"{len(distinct)} distinct in {len(asked)} replies, sha256 {kept[name]}"
    parted += len(distinct) > 1
    if len(distinct) > 1:
        which = "; ".join(
            f"{how}: " + " ".join(str(distinct.index(reply)) for h, reply in asked if h == how)
            for how in ("alone", "beside three others", "four at once"))
        detail += f"; the first two part at token {parting(distinct[0], distinct[1])}; which reply, {which}"
    elif args.expect and expected.get(name) != kept[name]:
        detail += f", not {args.expect}'s {expected.get(name)}"
    good = len(distinct) == 1 and (not args.expect or expected.get(name) == kept[name])
    print(f"{'PASS' if good else 'FAIL'} {name}: {detail}", flush=True)
    if not good:
        failed.append(name)
if args.write and not failed:
    json.dump(kept, open(args.write, "w"), indent=1)
print(f"{len(failed)} failed; {parted} of {len(NAMES)} prompts gave more than one reply")
sys.exit(1 if failed else 0)

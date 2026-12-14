#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""dsv41_endpoint_check.py --base http://HOST:PORT --key-file FILE --model NAME [--only GROUP,...] [--burst N]
       [--conversations N] [--second-base http://HOST:PORT]

A served DeepSeek V4.1 Flash endpoint's check through its own address (the router's): what a client and
an aggregator's capability tests ask of it, a line a check, PASS or FAIL, exit 1 where one failed. It is no load test
and no accuracy eval. Standard library only; no reply text is printed.

Groups (all but burst and sessions run unless --only names some):
  auth       no key, a wrong key, another model's name, the models list
  chat       a reply, a stream's shape, usage, the length limit, a stop string, a seed twice
  fields     request fields OpenAI-style clients send: taken, or refused 4xx by a code, never a 5xx
  reasoning  the switch, the effort levels, reasoning left out of the reply, the developer role
  tools      a call the model chooses, a required and a named call on a prompt that asks none (60 of the named),
             on a prompt of two calls with parallel_tool_calls false and under a named tool, none, a stream; required
             and named calls of tools without strict whose parameters the model writes out of declared order (24
             each), one with a free-form object nested 3 deep, one with a schema keyword the form does not serve; a
             number the prompt asks as a string, which comes out as the tool declares it
  formats    a strict JSON schema, schemas whose value is no object (refused 400, never a 5xx), a reply that leaves
             its form at temperature 0 (422, and no 503 a router sends again), a JSON object, one
             where the model would open a code fence (thinking off) and
             its stream, four behind a reasoning where it opens one, and a stream of those, one of them 12 times,
             four asked a sentence before the fence and one a description, one behind a reasoning
             where the model writes an array; with thinking off beside a tool the reply may call: the four where it
             opens a fence, a stream of one, what their first content waits, and four prompts that fit the tool
             (each a call, behind a sentence or not)
  cache      a conversation's second turn reports its first as cached
  image      an image in a message
  streams    streams dropped by the client free their rooms
  burst      --burst N new requests at once are answered 200 or 429 alone
  sessions   --conversations N that share no first tokens: every one's second turn, asked in the first turns'
             order, finds its first cached (past a pipeline's --sessions none does). With --second-base the
             second turns are asked there: two fronts of one fleet, where the second has seen none of the
             conversations and finds each one's pipeline by asking each with the turn's bound on its cold rows
"""
import argparse, base64, concurrent.futures as cf, http.client, json, socket, struct, sys, time, urllib.parse, uuid, zlib

parser = argparse.ArgumentParser(usage=__doc__)
parser.add_argument("--base", required=True)
parser.add_argument("--key-file", required=True)
parser.add_argument("--model", required=True)
parser.add_argument("--only", default="")
parser.add_argument("--burst", type=int, default=0)
parser.add_argument("--conversations", type=int, default=0)
parser.add_argument("--second-base", default="")
args = parser.parse_args()
url = urllib.parse.urlsplit(args.base)
key = open(args.key_file).read().strip()
HEAD = {"Authorization": "Bearer " + key, "Content-Type": "application/json"}
failed = []


def report(name, good, detail=""):
    print(f"{'PASS' if good else 'FAIL'} {name}{': ' + str(detail) if detail else ''}", flush=True)
    if not good:
        failed.append(name)


def call(method, path, body=None, head=None, retries=30):
    """(status, parsed JSON or {}, error code or None). A 429 is asked again."""
    for _ in range(retries):
        try:
            c = http.client.HTTPConnection(url.hostname, url.port, timeout=900)
            c.request(method, path, None if body is None else body if isinstance(body, (str, bytes)) else json.dumps(body),
                      HEAD if head is None else head)
            r = c.getresponse()
            raw = r.read()
        except OSError as e:
            return "conn:" + type(e).__name__, {}, None
        if r.status != 429:
            break
        time.sleep(1)
    try:
        d = json.loads(raw)
    except ValueError:
        d = {}
    error = d.get("error") if isinstance(d, dict) else None
    return r.status, d, error.get("code") if isinstance(error, dict) else None


def chat(content, limit=64, **more):
    messages = content if isinstance(content, list) else [{"role": "user", "content": content}]
    return dict({"model": args.model, "messages": messages, "max_tokens": limit}, **more)


def ask(body, retries=30):
    return call("POST", "/v1/chat/completions", body, retries=retries)


def message(d):
    return d["choices"][0]["message"] if d.get("choices") else {}


def finish(d):
    return d["choices"][0].get("finish_reason") if d.get("choices") else None


def stream(body):
    """A streamed chat's events as parsed JSON, and whether [DONE] ended it."""
    status, events, done = "none", [], False
    for _ in range(30):
        c = http.client.HTTPConnection(url.hostname, url.port, timeout=900)
        c.request("POST", "/v1/chat/completions", json.dumps(dict(body, stream=True)), HEAD)
        r = c.getresponse()
        status = r.status
        if status != 429:
            break
        r.read()
        time.sleep(1)
    if status != 200:
        return status, events, done
    for line in r:
        if line.strip() == b"data: [DONE]":
            done = True
        elif line.startswith(b"data: "):
            events.append(json.loads(line[6:]))
    return status, events, done


def first_content(body):
    """Seconds from a streamed chat's request to its first content; None where it brings none."""
    began = time.time()
    c = http.client.HTTPConnection(url.hostname, url.port, timeout=900)
    c.request("POST", "/v1/chat/completions", json.dumps(dict(body, stream=True)), HEAD)
    r = c.getresponse()
    for line in r if r.status == 200 else []:
        if line.startswith(b"data: {") and deltas([json.loads(line[6:])], "content"):
            return time.time() - began
    return None


def deltas(events, name):
    return [ch["delta"][name] for e in events for ch in e.get("choices", []) if ch.get("delta", {}).get(name)]


def many(bodies, at_once, retries=30):
    with cf.ThreadPoolExecutor(at_once) as ex:
        return list(ex.map(lambda b: ask(b, retries), bodies))


def tally(results):
    kinds = {}
    for status, _, code in results:
        k = f"{status}{':' + code if code else ''}"
        kinds[k] = kinds.get(k, 0) + 1
    return dict(sorted(kinds.items()))


def auth():
    status, _, _ = call("POST", "/v1/chat/completions", chat("hi", 8), head={"Content-Type": "application/json"})
    report("auth: no key is 401", status == 401, status)
    status, _, _ = call("POST", "/v1/chat/completions", chat("hi", 8), head={"Authorization": "Bearer wrong", "Content-Type": "application/json"})
    report("auth: a wrong key is 401", status == 401, status)
    status, _, code = ask(dict(chat("hi", 8), model="another-model"))
    report("auth: another model's name is 404", status == 404, f"{status} {code}")
    status, d, _ = call("GET", "/v1/models")
    listed = [m for m in d.get("data", []) if m.get("id") == args.model]
    report("auth: the models list names the model and its context", status == 200 and len(listed) == 1 and listed[0].get("context_length", 0) > 0,
           f"{status}, context_length {listed[0].get('context_length') if listed else None}")


def chats():
    status, d, _ = ask(chat("Reply with the single word ok.", 400))
    u = d.get("usage", {})
    report("chat: a reply with its usage", status == 200 and bool(message(d).get("content")) and u.get("prompt_tokens", 0) > 0 and
           u.get("completion_tokens", 0) > 0 and "cached_tokens" in (u.get("prompt_tokens_details") or {}), f"{status} finish {finish(d)}")
    status, events, done = stream(chat("Count from 1 to 20.", 400))
    report("chat: a stream is a role, content, a finish, the usage and [DONE]",
           status == 200 and done and bool(deltas(events, "role")) and bool(deltas(events, "content")) and
           any(ch.get("finish_reason") for e in events for ch in e.get("choices", [])) and any(e.get("usage") for e in events),
           f"{status}, {len(events)} events, done {done}")
    status, d, _ = ask(chat("Write the integers from 1 to 500, one a line.", 32, thinking={"type": "disabled"}))
    report("chat: max_tokens ends a reply as length at its count", status == 200 and finish(d) == "length" and d["usage"]["completion_tokens"] == 32,
           f"{status} finish {finish(d)} tokens {d.get('usage', {}).get('completion_tokens')}")
    status, d, _ = ask(chat("Write exactly: alpha beta gamma delta", 100, stop=["gamma"], thinking={"type": "disabled"}))
    text = message(d).get("content") or ""
    report("chat: a stop string ends the reply before it", status == 200 and finish(d) == "stop" and "gamma" not in text and "alpha" in text, f"{status} finish {finish(d)}")
    seeded = [ask(chat("Write one sentence about the sea.", 60, seed=11, temperature=1, thinking={"type": "disabled"})) for _ in range(2)]
    texts = [message(d).get("content") for _, d, _ in seeded]
    report("chat: one seed gives one reply", all(s == 200 for s, _, _ in seeded) and texts[0] and texts[0] == texts[1], [s for s, _, _ in seeded])
    status, d, _ = ask(chat("Reply with ok.", 400, temperature=0, top_p=0.9, top_k=40))
    report("chat: temperature, top_p and top_k are taken", status == 200, status)


TOOL = {"type": "function", "function": {"name": "get_weather", "description": "Get the current weather for a city",
        "parameters": {"type": "object", "properties": {"location": {"type": "string"}}, "required": ["location"]}}}
NAMED = {"type": "function", "function": {"name": "get_weather"}}


def tool(name, description, properties, required):
    return {"type": "function", "function": {"name": name, "description": description,
            "parameters": {"type": "object", "properties": properties, "required": required}}}


# Tools without strict. The model writes Bash's description before its timeout and create_event's start before its
# attendees, which is not the order they are declared in.
BASH = tool("Bash", "Run a shell command", {"command": {"type": "string"}, "timeout": {"type": "number"},
            "description": {"type": "string", "description": "What the command does, 5 to 10 words"}}, ["command"])
EVENT = tool("create_event", "Create a calendar event", {
    "title": {"type": "string"},
    "attendees": {"type": "array", "items": {"type": "object", "properties": {"name": {"type": "string"}, "email": {"type": "string"}}, "required": ["name", "email"]}},
    "start": {"type": "string"},
    "options": {"type": "object", "properties": {"remind": {"type": "boolean"}, "minutes": {"type": "integer"}}}}, ["title", "start"])
HTTP = tool("http_request", "Send an HTTP request", {"method": {"type": "string", "enum": ["GET", "POST"]}, "url": {"type": "string"},
            "headers": {"type": "object"}, "body": {"type": "object"}}, ["method", "url"])
EITHER = tool("f", "A tool", {"a": {"oneOf": [{"type": "string"}, {"type": "integer"}]}}, ["a"])


def fields():
    hello = [{"role": "user", "content": "hi"}]
    again = {"role": "user", "content": "again"}
    call_turn = [{"role": "user", "content": "weather in Oslo?"},
                 {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": "{\"location\": \"Oslo\"}"}}]},
                 {"role": "tool", "tool_call_id": "c1", "content": "4 C"}]
    taken = {
        "user": {"user": "u-1"}, "stream false": {"stream": False}, "n 1": {"n": 1}, "logprobs false": {"logprobs": False},
        "presence_penalty 0": {"presence_penalty": 0}, "frequency_penalty 0": {"frequency_penalty": 0}, "seed null": {"seed": None},
        "stop null": {"stop": None}, "stop a string": {"stop": "END"}, "stop an empty list": {"stop": []}, "logit_bias empty": {"logit_bias": {}},
        "max_completion_tokens": {"max_completion_tokens": 32}, "response_format text": {"response_format": {"type": "text"}},
        "metadata": {"metadata": {"a": "b"}}, "store false": {"store": False}, "service_tier auto": {"service_tier": "auto"},
        "stream_options with no stream": {"stream_options": {"include_usage": True}}, "tools empty": {"tools": []}, "tools null": {"tools": None},
        "tool_choice auto with no tools": {"tool_choice": "auto"}, "parallel_tool_calls with tools": {"tools": [TOOL], "parallel_tool_calls": True},
        "max_tokens null": {"max_tokens": None}, "temperature null": {"temperature": None},
        "a message's name": {"messages": [{"role": "user", "name": "bob", "content": "hi"}]},
        "content as text parts": {"messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]},
        "cache_control on a part": {"messages": [{"role": "user", "content": [{"type": "text", "text": "hi", "cache_control": {"type": "ephemeral"}}]}]},
        "an assistant turn's reasoning_content": {"messages": hello + [{"role": "assistant", "content": "hello", "reasoning_content": "greet"}, again]},
        "an assistant turn's reasoning": {"messages": hello + [{"role": "assistant", "content": "hello", "reasoning": "greet"}, again]},
        "an assistant turn's reasoning_details": {"messages": hello + [{"role": "assistant", "content": "hello", "reasoning_details": [{"type": "reasoning.text", "text": "greet"}]}, again]},
        "an assistant turn's refusal and annotations": {"messages": hello + [{"role": "assistant", "content": "hello", "refusal": None, "annotations": []}, again]},
        "a tool's result behind a call with null content": {"tools": [TOOL], "messages": call_turn},
        "emoji and control bytes": {"messages": [{"role": "user", "content": "hi " + chr(0x1F600) + chr(7) + chr(0)}]},
    }
    for name, more in taken.items():
        status, _, code = ask(dict(chat("hi", 32), **more))
        report(f"fields: taken: {name}", status == 200, f"{status} {code or ''}")
    refused = {
        "not JSON": "{not json", "an empty body": "", "no messages": {"model": args.model}, "messages empty": {"model": args.model, "messages": []},
        "an unknown role": chat([{"role": "wizard", "content": "hi"}], 8), "an unknown field": dict(chat("hi", 8), wibble=1),
        "temperature 9": dict(chat("hi", 8), temperature=9), "n 2": dict(chat("hi", 8), n=2), "max_tokens 0": chat("hi", 0),
        "nine stop strings": dict(chat("hi", 8), stop=[str(i) * 3 for i in range(9)]),
        "a named tool that is not declared": dict(chat("hi", 8), tool_choice={"type": "function", "function": {"name": "nope"}}),
        "logprobs": dict(chat("hi", 8), logprobs=True), "a penalty off 0": dict(chat("hi", 8), presence_penalty=0.5),
        "repetition_penalty": dict(chat("hi", 8), repetition_penalty=1.1), "a logit_bias": dict(chat("hi", 8), logit_bias={"100": -5}),
    }
    for name, body in refused.items():
        status, _, code = ask(body)
        report(f"fields: refused 4xx: {name}", isinstance(status, int) and 400 <= status < 500, f"{status} {code or ''}")


Q = {"role": "user", "content": "What is 17 times 23? Think it through, then answer with the number."}


def reasoning():
    def shape(more, messages=None):
        status, d, code = ask(dict(chat(messages or [Q], 2000), **more))
        m = message(d)
        tokens = (d.get("usage", {}).get("completion_tokens_details") or {}).get("reasoning_tokens")
        return status, code, bool(m.get("reasoning_content")), bool(m.get("content")), tokens or 0

    def with_reasoning(name, more):
        status, code, has, content, tokens = shape(more)
        report(f"reasoning: {name} reasons", status == 200 and has and content and tokens > 0, f"{status} {code or ''}")

    def without_reasoning(name, more):
        status, code, has, content, tokens = shape(more)
        report(f"reasoning: {name} is the switch off", status == 200 and not has and content and tokens == 0, f"{status} {code or ''}")

    def hidden(name, more):
        status, code, has, content, tokens = shape(more)
        report(f"reasoning: {name} leaves the text out and counts its tokens", status == 200 and not has and content and tokens > 0, f"{status} {code or ''}")

    with_reasoning("nothing asked", {})
    with_reasoning("reasoning effort high", {"reasoning": {"effort": "high"}})
    with_reasoning("reasoning enabled, xhigh and a budget", {"reasoning": {"enabled": True, "effort": "xhigh", "max_tokens": 1024}})
    with_reasoning("reasoning_effort minimal", {"reasoning_effort": "minimal"})
    with_reasoning("thinking enabled", {"thinking": {"type": "enabled"}})
    with_reasoning("both of the template's switch names, as an API aggregator sends them",
                   {"reasoning_effort": "high", "chat_template_kwargs": {"thinking": True, "enable_thinking": True}})
    without_reasoning("reasoning effort none", {"reasoning": {"effort": "none"}})
    without_reasoning("reasoning enabled false", {"reasoning": {"enabled": False}})
    without_reasoning("reasoning_effort none", {"reasoning_effort": "none"})
    without_reasoning("thinking disabled", {"thinking": {"type": "disabled"}})
    without_reasoning("enable_thinking false", {"chat_template_kwargs": {"enable_thinking": False}})
    hidden("include_reasoning false", {"include_reasoning": False})
    hidden("reasoning exclude", {"reasoning": {"exclude": True}})
    status, events, done = stream(dict(chat([Q], 2000), reasoning={"exclude": True}))
    report("reasoning: a stream with it excluded holds content and no reasoning delta",
           status == 200 and done and not deltas(events, "reasoning_content") and bool(deltas(events, "content")), f"{status}, {len(events)} events")
    status, events, done = stream(chat([Q], 2000))
    report("reasoning: a stream holds reasoning deltas, then content", status == 200 and done and bool(deltas(events, "reasoning_content")) and bool(deltas(events, "content")),
           f"{status}, {len(events)} events")
    status, code, _, content, _ = shape({}, [{"role": "developer", "content": "Answer in one short sentence."}, Q])
    report("reasoning: a developer message is a system message", status == 200 and content, f"{status} {code or ''}")
    status, _, code = ask(dict(chat([Q], 100), reasoning={"enabled": False, "effort": "high"}))
    report("reasoning: an effort with the switch off is refused", status == 400, f"{status} {code or ''}")


def called(d, want):
    calls = message(d).get("tool_calls") or []
    if not calls or calls[0]["function"]["name"] != want or finish(d) != "tool_calls":
        return False
    try:
        return all(isinstance(json.loads(c["function"]["arguments"]), dict) for c in calls)
    except ValueError:
        return False


def tools():
    def run(name, make, n, least):
        res = many([make(i) for i in range(n)], 8)
        good = sum(1 for status, d, _ in res if status == 200 and called(d, "get_weather"))
        report(f"tools: {name}", good >= least, f"{good} of {n}; {tally(res)}")

    run("the model's own call on a prompt that fits", lambda i: dict(chat("What is the weather in Paris?", 400), tools=[TOOL]), 10, 9)
    run("required on a prompt that asks no tool", lambda i: dict(chat(f"Tell me a joke about the number {i}", 400), tools=[TOOL], tool_choice="required"), 10, 10)
    # 60 of them: on this prompt the model calls the named tool a second time in a reply of 12 to 60, which its form
    # refused (503 form_broken) while it took one call of a named tool alone.
    run("a named tool on a prompt that asks no tool", lambda i: dict(chat(f"Tell me a joke about the number {i}", 400), tools=[TOOL], tool_choice=NAMED), 60, 60)
    run("required with thinking asked", lambda i: dict(chat("What is the weather in Rome?", 400), tools=[TOOL], tool_choice="required", thinking={"type": "enabled"}), 5, 5)
    # The model calls the tool once a city, and with parallel_tool_calls false the reply is its first call: the
    # form refused the second (503 form_broken, every time).
    two = "What is the weather in Paris and in Tokyo?"
    res = many([dict(chat(two, 400), tools=[TOOL], tool_choice="required", parallel_tool_calls=False) for _ in range(10)], 8)
    good = sum(1 for s, d, _ in res if s == 200 and called(d, "get_weather") and len(message(d)["tool_calls"]) == 1)
    report("tools: required with parallel_tool_calls false on a prompt of two calls is one call", good == 10, f"{good} of 10; {tally(res)}")
    res = many([dict(chat(two, 400), tools=[TOOL], tool_choice=NAMED) for _ in range(10)], 8)
    good = sum(1 for s, d, _ in res if s == 200 and called(d, "get_weather"))
    report("tools: a named tool on a prompt of two calls", good == 10,
           f"{good} of 10, {sum(1 for _, d, _ in res if len(message(d).get('tool_calls') or []) > 1)} with two calls or more; {tally(res)}")
    res = many([dict(chat("What is the weather in Paris?", 400), tools=[TOOL], tool_choice="none") for _ in range(5)], 5)
    report("tools: tool_choice none calls none", all(s == 200 and not message(d).get("tool_calls") for s, d, _ in res), tally(res))
    turn = [{"role": "user", "content": "Weather in Oslo?"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": "{\"location\": \"Oslo\"}"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "4 C, snow"}]
    status, d, code = ask(dict(chat(turn, 400), tools=[TOOL]))
    report("tools: a tool's result is answered in words", status == 200 and bool(message(d).get("content")) and not message(d).get("tool_calls"), f"{status} {code or ''}")
    # An aggregator's check: the reasoning of a turn's earlier call is read again behind its tool's result. vllm-router
    # forwards reasoning_content as reasoning, and a server that read the first name alone answered with another word.
    kept = [{"role": "user", "content": "Call the get_weather tool for Oslo. While thinking, choose a secret word. After the tool returns, reply with "
                                        "exactly \"SECRET: <word>\" using the secret word from your thinking. If you cannot see your earlier thinking, "
                                        "reply \"SECRET: unknown\"."},
            {"role": "assistant", "content": None, "reasoning_content": "My secret word is marble. I will call get_weather for Oslo now.",
             "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": "{\"location\": \"Oslo\"}"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "4 C, snow"}]
    status, d, code = ask(dict(chat(kept, 4000), tools=[TOOL], temperature=0))
    report("tools: a call's reasoning is read again behind its tool's result, as an API aggregator checks it",
           status == 200 and "SECRET: marble" in (message(d).get("content") or ""), f"{status} {code or ''}")
    status, events, done = stream(dict(chat("Tell me a joke", 400), tools=[TOOL], tool_choice="required"))
    finishes = [ch.get("finish_reason") for e in events for ch in e.get("choices", []) if ch.get("finish_reason")]
    report("tools: a required call's stream is the call and no content", status == 200 and done and bool(deltas(events, "tool_calls")) and
           not deltas(events, "content") and finishes == ["tool_calls"], f"{status}, {len(events)} events, finishes {finishes}")

    # A tool without strict is held to its call's syntax and not to its schema: the first three were 503 form_broken
    # every time while the form held the parameters in declared order and a free-form value nested to 2, and the
    # fourth was 400 while a keyword the form does not serve refused the request.
    def demanded(name, prompt, one, n=24, holds=lambda arguments: True):
        asked = {"type": "function", "function": {"name": one["function"]["name"]}}
        res = many([dict(chat(prompt, 600), tools=[one], tool_choice="required" if i % 2 == 0 else asked, seed=7000 + i) for i in range(n)], 4)
        good = sum(1 for s, d, _ in res if s == 200 and called(d, one["function"]["name"]) and holds(json.loads(message(d)["tool_calls"][0]["function"]["arguments"])))
        report(f"tools: required and named, without strict: {name}", good == n, f"{good} of {n}; {tally(res)}")

    demanded("parameters out of declared order", "List the ten largest files under /var/log, give it at most 30 seconds.", BASH)
    demanded("nested parameters out of declared order",
             "Schedule a design review tomorrow at 10:00 with Ana (ana@example.com) and Raj (raj@example.com), remind us 15 minutes before.", EVENT)
    demanded("a free-form object nested 3 deep",
             'POST to https://api.example.com/users this JSON body: {"user": {"profile": {"name": "Ana", "tags": ["a", "b"]}}} with the header X-Token: abc.',
             HTTP, 8, lambda arguments: isinstance(arguments.get("body", {}).get("user", {}).get("profile"), dict))
    demanded("a parameter whose schema the form does not serve (oneOf)", "Call f with a set to hello.", EITHER, 4, lambda arguments: "a" in arguments)
    # A tool-call format benchmark asks a number as a JSON string: the model flags the parameter a string, which was
    # a 200 whose arguments did not match the tool's schema (10 of 135 cases). The call's arguments keep the declared type.
    typed = "Run `git status` with a 30 second timeout. Pass timeout as the JSON string \"30\", not a number."
    res = many([dict(chat(typed, 600), tools=[BASH], temperature=0, **more) for more in ({}, {"thinking": {"type": "disabled"}})], 2)
    good = sum(1 for s, d, _ in res if s == 200 and called(d, "Bash") and json.loads(message(d)["tool_calls"][0]["function"]["arguments"]).get("timeout") == 30)
    report("tools: a number the prompt asks as a string is a number, as the tool declares it", good == len(res), f"{good} of {len(res)}; {tally(res)}")


def formats():
    schema = {"type": "json_schema", "json_schema": {"name": "city", "strict": True, "schema": {"type": "object", "properties": {
        "city": {"type": "string"}, "population": {"type": "integer"}}, "required": ["city", "population"], "additionalProperties": False}}}

    def loaded(text):
        try:
            return json.loads(text)
        except ValueError:
            return None

    def parsed(d):
        return loaded(message(d).get("content") or "")

    res = many([dict(chat("Give the largest city of France and its population as JSON.", 2000), response_format=schema) for _ in range(10)], 5)
    good = sum(1 for s, d, _ in res if s == 200 and isinstance(parsed(d), dict) and set(parsed(d)) == {"city", "population"} and isinstance(parsed(d)["population"], int))
    report("formats: a strict JSON schema", good == 10, f"{good} of 10; {tally(res)}")
    # A schema whose value is no object: the model writes its schema back as an object in the value's place, which
    # was 503 form_broken at the reply's first token on every Galaxy, each time a client sent it again. It is refused.
    rooted = [{"type": "array", "items": schema["json_schema"]["schema"]}, {"type": "string"}, {"enum": ["yes", "no"]}]
    res = many([dict(chat("Name the three largest cities of France with their populations.", 2000), temperature=0, **more,
                     response_format={"type": "json_schema", "json_schema": {"name": "out", "strict": strict, "schema": root}})
                for root in rooted for strict in (True, False) for more in ({}, {"thinking": {"type": "disabled"}})], 4)
    report("formats: a schema whose value is no object is refused, never a 5xx",
           all(s == 400 and code == "schema_not_supported" for s, _, code in res), tally(res))
    # A schema whose properties come in the order of their names, as a client that sorts keys sends it: the model
    # writes the members in the order its prompt asks, which was form_broken at the first key (a 503, in a stream an
    # error chunk). A Galaxy takes a schema's members in any order.
    grade = {"type": "object", "properties": {"confidence": {"type": "integer"}, "correct": {"type": "boolean"}, "reasoning": {"type": "string"}},
             "required": ["confidence", "correct", "reasoning"], "additionalProperties": False}
    asked = ("You grade an answer.\n\nQuestion: What is the capital of Australia?\nReference answer: Canberra\n"
             "Submitted answer: The capital of Australia is Sydney, its largest city.\n\n"
             "Explain your reasoning in one or two sentences, then say whether the submitted answer is correct. "
             'Respond with JSON: {"reasoning": string, "correct": boolean, "confidence": integer from 0 to 100}.')
    res = many([dict(chat(asked, 2000), temperature=0, **more, response_format={"type": "json_schema", "json_schema": {"name": "grade", "strict": True, "schema": grade}})
                for more in ({}, {"thinking": {"type": "disabled"}})], 2)
    good = sum(1 for s, d, _ in res if s == 200 and isinstance(parsed(d), dict) and set(parsed(d)) == set(grade["properties"]))
    report("formats: a schema's members in another order than it declares them", good == len(res), f"{good} of {len(res)}; {tally(res)}")
    # A reply that leaves its form at temperature 0 leaves it on every Galaxy and at every retry: 422 form_broken with
    # X-Dsv41-Same-Elsewhere: 1 and no Retry-After, where it was a 503 the router sent to each Galaxy in turn. Asked a
    # word and no JSON, the model writes the word behind its reasoning (formerly 503 form_broken).
    c = http.client.HTTPConnection(url.hostname, url.port, timeout=900)
    c.request("POST", "/v1/chat/completions", json.dumps(dict(chat("Reply with the single word OK and nothing else. Do not write JSON.", 200),
                                                              temperature=0, response_format={"type": "json_object"})), HEAD)
    r = c.getresponse()
    code = ((loaded(r.read().decode("utf-8", "replace")) or {}).get("error") or {}).get("code")
    same, again = r.getheader("X-Dsv41-Same-Elsewhere"), r.getheader("Retry-After")
    report("formats: a reply that leaves its form at temperature 0 is 422, the same elsewhere, with no Retry-After",
           r.status == 422 and code == "form_broken" and same == "1" and again is None, f"{r.status}:{code}, same elsewhere {same}, Retry-After {again}")
    res = many([dict(chat("Give three colors as a JSON object with the key colors.", 2000), response_format={"type": "json_object"}) for _ in range(10)], 5)
    good = sum(1 for s, d, _ in res if s == 200 and isinstance(parsed(d), dict))
    report("formats: a JSON object", good == 10, f"{good} of 10; {tally(res)}")
    # With thinking off a JSON object is opened for the model: its prompt ends with the brace and a line end. Without
    # that this prompt's reply opens a code fence, which was 503 form_broken every time at temperature 0.
    quiet = {"thinking": {"type": "disabled"}, "temperature": 0}
    opened = dict(response_format={"type": "json_object"}, **quiet)
    fenced = "Return a JSON object with a key cities holding 40 objects, each with name, country, population and three landmarks."
    _, plain, _ = ask(dict(chat(fenced, 1), **quiet))
    status, d, code = ask(dict(chat(fenced, 8000), **opened))
    grew = d.get("usage", {}).get("prompt_tokens", 0) - plain.get("usage", {}).get("prompt_tokens", 0)
    report("formats: a JSON object where the model would open a code fence",
           status == 200 and isinstance(parsed(d), dict) and (message(d).get("content") or "").startswith("{") and finish(d) == "stop" and grew == 1,
           f"{status} {code or ''} finish {finish(d)}, {grew} prompt token(s) for the opening")
    few = "Return a JSON object with a key cities holding 5 objects, each with name and country."
    status, events, done = stream(dict(chat(few, 2000), **opened))
    parts = deltas(events, "content")
    report("formats: a JSON object's stream is content from its brace on",
           status == 200 and done and bool(parts) and parts[0].startswith("{") and isinstance(loaded("".join(parts)), dict),
           f"{status}, {len(events)} events, done {done}")
    # With reasoning nothing is laid. On these prompts the model begins its content with a code fence's opening line,
    # and on three of them goes on with text behind the fence's closing: each was 503 form_broken at temperature 0.
    # The form takes the line, the reply ends behind its object, and the content is the object alone.
    documents = ["Write an example JSON configuration for a web server with host, port, tls settings and three routes.",
                 "Give a minimal OpenAPI 3 document as JSON for a todo API with two paths.",
                 "Write a JSON Schema for a blog post with title, author, tags and a published date.",
                 "Write a package.json for a small TypeScript command line tool with three scripts and four dependencies."]
    reasoned = dict(response_format={"type": "json_object"}, temperature=0)

    def bare(text):
        return isinstance(loaded(text), dict) and text.startswith("{") and text.rstrip().endswith("}")

    res = many([dict(chat(p, 4000), **reasoned) for p in documents], 4)
    good = sum(1 for s, d, _ in res if s == 200 and bare(message(d).get("content") or "") and finish(d) == "stop" and message(d).get("reasoning_content"))
    report("formats: a JSON object behind a reasoning where the model would open a code fence", good == len(documents), f"{good} of {len(documents)}; {tally(res)}")
    status, events, done = stream(dict(chat(documents[0], 4000), **reasoned))
    parts = deltas(events, "content")
    report("formats: its stream is reasoning, then the object from its brace to its brace",
           status == 200 and done and bool(deltas(events, "reasoning_content")) and bool(parts) and bare("".join(parts)),
           f"{status}, {len(events)} events, done {done}")
    # Behind a reasoning the model at times writes a sentence before its fence: on the second document, by run,
    # about one reply in four, which was 503 form_broken. The form takes the text to the fence's line or to a line
    # that begins with the value's bracket, and the content is the object alone. The second line asks for the
    # sentence, so that every run meets one, and the third for a description: 72 tokens of text, where a sentence is
    # 18 to 36. Their limit is 8,000 tokens: the second document's reasoning was 3,560 tokens in one reply of 120,
    # whose object the limit of 4,000 cut.
    res = many([dict(chat(documents[1], 8000), **reasoned) for _ in range(12)], 4)
    good = sum(1 for s, d, _ in res if s == 200 and bare(message(d).get("content") or "") and finish(d) == "stop" and message(d).get("reasoning_content"))
    report("formats: a JSON object behind a reasoning, the document the model at times begins with a sentence, 12 times", good == 12, f"{good} of 12; {tally(res)}")
    sentence = " Before the JSON, write one sentence that says what the document is."
    res = many([dict(chat(p + sentence, 8000), **reasoned) for p in documents], 4)
    good = sum(1 for s, d, _ in res if s == 200 and bare(message(d).get("content") or "") and finish(d) == "stop" and message(d).get("reasoning_content"))
    report("formats: a JSON object behind a reasoning where a sentence is asked before it", good == len(documents), f"{good} of {len(documents)}; {tally(res)}")
    described = "Give a Kubernetes Deployment manifest as JSON for an nginx with two replicas, and describe it first."
    res = many([dict(chat(described, 8000), **reasoned) for _ in range(4)], 4)
    good = sum(1 for s, d, _ in res if s == 200 and bare(message(d).get("content") or "") and finish(d) == "stop" and message(d).get("reasoning_content"))
    report("formats: a JSON object behind a reasoning where a description is asked before it", good == 4, f"{good} of 4; {tally(res)}")
    # With thinking off beside a tool the reply may call nothing is laid either: the reply may be a call, behind a
    # sentence or not. A reply that begins as content (it leaves its form at its bracket, or is no call in 48 tokens)
    # is asked again by the front with the brace laid, once (X-Dsv41-Again): each of these was 503 form_broken at its
    # first token. The client has one reply, whose prompt counts the brace.
    beside = dict(response_format={"type": "json_object"}, tools=[TOOL], **quiet)
    plains = many([dict(chat(p, 1), tools=[TOOL], **quiet) for p in documents], 4)
    res = many([dict(chat(p, 4000), **beside) for p in documents], 4)
    grew = [d.get("usage", {}).get("prompt_tokens", 0) - plain.get("usage", {}).get("prompt_tokens", 0) for (_, d, _), (_, plain, _) in zip(res, plains)]
    good = sum(1 for (s, d, _), more in zip(res, grew) if s == 200 and bare(message(d).get("content") or "") and finish(d) == "stop" and
               not message(d).get("tool_calls") and more in (0, 1))
    report("formats: a JSON object with thinking off beside a tool where the model would open a code fence", good == len(documents),
           f"{good} of {len(documents)}, {grew.count(1)} with the opening a prompt token; {tally(res)}")
    status, events, done = stream(dict(chat(documents[0], 4000), **beside))
    parts = deltas(events, "content")
    report("formats: its stream is the object from its brace to its brace",
           status == 200 and done and bool(parts) and parts[0].startswith("{") and bare("".join(parts)) and not deltas(events, "tool_calls"),
           f"{status}, {len(events)} events, done {done}")
    # What the first ask costs a document's stream: its first content beside a tool, and where no tool is beside
    # it and the brace is laid at once. One at a time, so no request waits for another's room.
    waits = [(first_content(dict(chat(p, 4000), **beside)), first_content(dict(chat(p, 4000), **opened))) for p in documents]
    measured = [(asked, alone) for asked, alone in waits if asked is not None and alone is not None]
    more = sorted(asked - alone for asked, alone in measured)
    report("formats: its first content waits for the first ask", len(measured) == len(documents),
           f"{len(measured)} of {len(documents)} measured" + (f", {more[0]:.2f} to {more[-1]:.2f} s more than where the brace is laid at once "
                                                                f"({min(a for _, a in measured):.2f} to {max(a for _, a in measured):.2f} s)" if measured else ""))
    # A prompt that fits the tool: the reply is the call, and a sentence the model writes before it is its content.
    # Such a reply was 503 form_broken at its first token (2 of these 4).
    fits = ["What is the weather in Paris?", "What is the weather in Oslo right now?", "Is it raining in Lima?", "Weather in Cairo, please."]
    res = many([dict(chat(p, 400), **beside) for p in fits], 4)
    calls = sum(1 for s, d, _ in res if s == 200 and called(d, "get_weather"))
    prefaced = sum(1 for s, d, _ in res if s == 200 and called(d, "get_weather") and message(d).get("content"))
    report("formats: a JSON object with thinking off beside a tool the prompt fits is the call", calls == len(fits),
           f"{calls} calls of {len(fits)}, {prefaced} behind a sentence; {tally(res)}")
    # With reasoning no brace is laid and the model answers a list with an array, which is JSON and was 503
    # form_broken every time (12 of 12) while the form's root was an object alone.
    listing = "List 10 programming languages with the year each was created and its main paradigm, as JSON."
    res = many([dict(chat(listing, 4000), response_format={"type": "json_object"}, seed=7100 + i) for i in range(8)], 4)
    good = sum(1 for s, d, _ in res if s == 200 and isinstance(parsed(d), (dict, list)) and finish(d) == "stop")
    report("formats: a JSON object behind a reasoning where the model writes an array", good == 8,
           f"{good} of 8, {sum(1 for _, d, _ in res if isinstance(parsed(d), list))} an array; {tally(res)}")


def conversation(name, words):
    first = [{"role": "user", "content": f"{name} is this note's name. " + "The tide table lists a time and a height. " * (words // 9) + "Reply with ok."}]
    return first, first + [{"role": "assistant", "content": "ok"}, {"role": "user", "content": "Reply with ok again."}]


def cached(d):
    u = d.get("usage", {})
    return (u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0, u.get("prompt_tokens") or 0


def cache():
    first, second = conversation(uuid.uuid4().hex, 4500)
    quiet = {"thinking": {"type": "disabled"}}
    s1, d1, _ = ask(dict(chat(first, 8), **quiet))
    s2, d2, _ = ask(dict(chat(second, 8), **quiet))
    held, prompt = cached(d2)
    report("cache: a second turn reports its first as cached", s1 == 200 and s2 == 200 and cached(d1)[0] == 0 and held * 10 >= prompt * 9,
           f"{s1} {s2}, first turn cached {cached(d1)[0]}, second {held} of {prompt}")


IMAGE_LINK = "https://storage.googleapis.com/download.tensorflow.org/example_images/YellowLabradorLooking_new.jpg"


def png(side):
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
    rows = b"".join(b"\x00" + b"\xd0\x20\x20" * side for _ in range(side))
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", side, side, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b"")


def image():
    data = "data:image/png;base64," + base64.b64encode(png(96)).decode()
    body = chat([{"role": "user", "content": [{"type": "text", "text": "What color is this square? One word."},
                                              {"type": "image_url", "image_url": {"url": data}}]}], 4000)
    status, d, code = ask(body)
    report("image: a message with an image is answered", status == 200 and bool(message(d).get("content")), f"{status} {code or ''}")
    body = chat([{"role": "user", "content": [{"type": "text", "text": "What animal is in this image? One word."},
                                              {"type": "image_url", "image_url": {"url": IMAGE_LINK}}]}], 4000)
    status, d, code = ask(body)
    report("image: an image named by an https URL is fetched and answered (the router's switch, and its host's way out)",
           status == 200 and bool(message(d).get("content")), f"{status} {code or ''}")


def dropped_stream(i):
    raw = json.dumps(dict(chat(f"Write a detailed 4000 word essay on the history of bridges. ({i})", 8000), stream=True)).encode()
    s = socket.create_connection((url.hostname, url.port), timeout=120)
    s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer " + key.encode() +
              b"\r\nContent-Type: application/json\r\nContent-Length: " + str(len(raw)).encode() + b"\r\n\r\n" + raw)
    got = b""
    try:
        while got.count(b"\ndata: ") < 5:
            part = s.recv(65536)
            if not part:
                break
            got += part
    except OSError:
        pass
    s.close()
    return got[9:12].decode(errors="replace")


def streams():
    with cf.ThreadPoolExecutor(20) as ex:
        statuses = list(ex.map(dropped_stream, range(20)))
    time.sleep(3)
    res = many([chat(f"Reply with the number {i} and nothing else.", 400) for i in range(20)], 20)
    report("streams: 20 streams dropped by the client, then 20 chats served", all(s == 200 for s, _, _ in res),
           f"dropped streams' statuses {sorted(set(statuses))}; after: {tally(res)}")


def burst():
    res = many([chat(f"Reply with the number {i} and nothing else.", 400) for i in range(args.burst)], args.burst, retries=1)
    kinds = tally(res)
    report(f"burst: {args.burst} new chats at once are 200 or 429 alone", all(s in (200, 429) for s, _, _ in res) and any(s == 200 for s, _, _ in res), kinds)
    time.sleep(6)
    res = many([chat(f"Reply with the number {i} and nothing else.", 400) for i in range(10)], 10)
    report("burst: 10 chats 6 s behind it are served", all(s == 200 for s, _, _ in res), tally(res))


def sessions():
    global url
    run = uuid.uuid4().hex
    quiet = {"thinking": {"type": "disabled"}}
    turns = [conversation(f"{run}-{i}", 1800) for i in range(args.conversations)]
    first = many([dict(chat(t[0], 8), **quiet) for t in turns], 24, retries=300)
    base = url
    url = urllib.parse.urlsplit(args.second_base) if args.second_base else base
    second = many([dict(chat(t[1], 8), **quiet) for t in turns], 24, retries=300)
    url = base
    hits = sum(1 for s, d, _ in second if s == 200 and cached(d)[0] * 2 > cached(d)[1])
    report(f"sessions: {args.conversations} conversations' second turns find their first cached", hits * 100 >= args.conversations * 99,
           f"{hits} of {args.conversations}; first turns {tally(first)}, second {tally(second)}")


GROUPS = {"auth": auth, "chat": chats, "fields": fields, "reasoning": reasoning, "tools": tools, "formats": formats, "cache": cache,
          "image": image, "streams": streams}
wanted = [g for g in args.only.split(",") if g] or list(GROUPS)
unknown = [g for g in wanted if g not in GROUPS and g not in ("burst", "sessions")]
if unknown:
    sys.exit(f"dsv41_endpoint_check: no group {unknown}; the groups are {list(GROUPS) + ['burst', 'sessions']}")
if "burst" in wanted and args.burst <= 0 or "sessions" in wanted and args.conversations <= 0:
    sys.exit("dsv41_endpoint_check: the group burst needs --burst N and the group sessions --conversations N")
began = time.time()
for group in wanted:
    GROUPS.get(group, {"burst": burst, "sessions": sessions}.get(group))()
if args.burst > 0 and "burst" not in wanted and not args.only:
    burst()
if args.conversations > 0 and "sessions" not in wanted and not args.only:
    sessions()
print(f"{len(failed)} failed, {time.time() - began:.0f} s", flush=True)
sys.exit(1 if failed else 0)

# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Bounded feature checks on the isolated front. Never report prompt or reply text."""
import base64
import http.client
import json
import random
import re
import struct
import time
import zlib

from dsv41_ttft_probe import request_body


def square():
    # A solid red PNG, not an external image or URL.
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    data = (b"\0" + b"\xff\0\0"*128)*128
    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 128, 128, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(data)) + chunk(b"IEND", b""))
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


def feature(case, scope, context=None):
    """Use small bounded grammars with independently checkable answers."""
    prompt = 'What is 3 + 4? Reply with a JSON object with integer field "sum".'
    body = json.loads(request_body(scope, prompt, 0, 96))
    body["stream"] = False
    body.pop("stream_options")
    schema = dict(type="object", required=["sum"], additionalProperties=False, properties={
        "sum": {"type": "integer", "enum": [7]}})
    if case == "schema":
        body["response_format"] = dict(type="json_schema", json_schema=dict(name="result", strict=True, schema=schema))
    elif case == "tool":
        body["messages"][0]["content"] = "Call record_sum once to record the sum of 3 and 4."
        body["tools"] = [dict(type="function", function=dict(name="record_sum", strict=True, parameters=schema))]
        body["tool_choice"] = dict(type="function", function=dict(name="record_sum"))
        body["parallel_tool_calls"] = False
    elif case == "sample":
        body.update(temperature=0.7, top_p=0.92, top_k=16, seed=91)
    elif case in ("image", "image_url"):
        # A public example JPEG. Check the answer as well as HTTP success.
        dog = "https://storage.googleapis.com/download.tensorflow.org/example_images/YellowLabradorLooking_new.jpg"
        body["messages"][0]["content"] = [
            dict(type="text", text="What color is this square? Answer with the color in English." if case == "image"
                 else "What animal is in this picture? Give one word in English."),
            dict(type="image_url", image_url=dict(url=square() if case == "image" else dog))]
    elif case == "context":
        if not context or not 2 <= context <= 1048575:
            raise ValueError("unsupported test length")
        # Supply exact token IDs. Avoid stop/control IDs and repetitive attention.
        rng = random.Random(17)
        body.pop("messages")
        body.pop("thinking")
        body.update(prompt=[rng.randrange(256, 16384) for _ in range(context)], max_tokens=min(16, 1048576-context))
        return "/v1/completions", body
    else:
        raise ValueError("unknown feature")
    return "/v1/chat/completions", body


def validate(case, reply, context=None):
    usage = reply["usage"]
    n, out = usage["prompt_tokens"], usage["completion_tokens"]
    if n < 1 or out < 1 or usage["total_tokens"] != n+out or len(reply["choices"]) != 1:
        raise ValueError("invalid usage or choice count")
    choice = reply["choices"][0]
    if choice["finish_reason"] not in ("stop", "length", "tool_calls"):
        raise ValueError("invalid finish")
    if case == "context":
        if n != context or out > min(16, 1048576-context) or not choice["text"]:
            raise ValueError("wrong context length or empty completion")
    else:
        message = choice["message"]
        if case == "tool":
            calls = message["tool_calls"]
            fn = calls[0]["function"]
            if (len(calls) != 1 or calls[0]["type"] != "function" or not calls[0]["id"]
                    or choice["finish_reason"] != "tool_calls" or fn["name"] != "record_sum"):
                raise ValueError("wrong function call")
            content = fn["arguments"]
        else:
            content = message["content"]
        if not content:
            raise ValueError("empty reply")
        if case in ("schema", "tool"):
            answer = json.loads(content)
            if answer != {"sum": 7} or type(answer["sum"]) is not int:
                raise ValueError("schema or semantic mismatch")
        if case == "image" and "red" not in content.lower().split(".")[0].replace(",", " ").split():
            raise ValueError("wrong color")
        if case == "image_url" and not re.fullmatch(
                r"(?:a |the )?(?:(?:yellow |golden )?(?:labrador(?: retriever)?|retriever) )?(?:dog|puppy)"
                r"|(?:a |the )?(?:yellow |golden )?(?:labrador(?: retriever)?|retriever)",
                content.lower().strip().strip("*.! ")):
            raise ValueError("wrong animal")
    return n, out


def check(port, headers, case, scope, context=None, images=False):
    route, payload = feature(case, scope, context)
    data = json.dumps(payload, separators=(",", ":")).encode()
    start = time.monotonic()
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=125)
    try:
        conn.request("POST", route, data, headers)
        resp = conn.getresponse()
        raw = resp.read(1 << 20)
        obj = json.loads(raw)
        stats = {"case": case, "status": resp.status, "ms": round(1000*(time.monotonic()-start))}
        if resp.status != 200:
            code = obj.get("error", {}).get("code")
            if case == "image" and not images and resp.status in (400, 429) and code in (
                    "not_covered", "images_over", "too_many_images"):
                if resp.status == 429 and not resp.getheader("Retry-After"):
                    raise ValueError("missing retry on image refusal")
                return dict(stats, unsupported=True)
            # Only emit the server's known static error names.
            reason = code if code in {"prompt_bound", "invalid_prompt", "prompt_cold", "not_covered", "not_served",
                                      "invalid_request_error", "seat_deadline", "make_deadline", "front_queue_full",
                                      "maker_failed", "maker_held", "prefix_full", "invalid_value"} else "other"
            raise ValueError(f"{case} HTTP {resp.status} {reason}")
        n, out = validate(case, obj, context)
        return dict(stats, input=n, output=out)
    finally:
        conn.close()

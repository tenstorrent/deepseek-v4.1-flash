#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""A loopback run of `tt-lab dsv41-serve --fake`.

Starts the server on 127.0.0.1 and a port the system picks, with an accepted-tokens file of its own tokens' SHA-256s,
and speaks to it over TCP with sockets alone: the bytes on the wire are this script's, no HTTP library reads them.

  check: every route, a reply with stream false and the same as a stream, a refusal of each status the server has,
         the cached count across two turns and across two tenants, a forced wedge with its reset, a stop by
         signal with a stream under way, and a second signal while the server stops.
  bench: requests a second by this script's clock and the server's own time from a request's head to its response's
         first byte, at each concurrency, on prompts of the token counts asked for; the bytes the server laid.

Usage: dsv41_serve_client.py BINARY TOKENIZER_JSON check --dir DIR
       dsv41_serve_client.py BINARY TOKENIZER_JSON bench --dir DIR [--streams 1,16,128] [--prompts 1000,95000]
                             [--seconds 5] [--processes 8]
BINARY is tt-lab. DIR exists:
the accepted-tokens files and the servers' logs are written in it and nowhere else. The tokens are made here, for the
run. Standard library only; nothing but 127.0.0.1 is spoken to.
"""
import argparse
import hashlib
import json
import os
import platform
import resource
import secrets
import signal
import socket
import subprocess
import sys
import threading
import time

MODEL = 'deepseek-ai/DeepSeek-V4.1-Flash'
WORDS = 'the quick brown fox jumps over the lazy dog and runs back home again'.split()
# What marks this script's prompts: no log line of the server may hold it.
MARKER = 'ZQXJ'
EVERY_STATUS = {400, 401, 404, 405, 408, 411, 413, 415, 417, 429, 431, 500, 501, 503, 505}


def limits(slots, queue, prompt_tokens, **changed):
    """A server's limits, every one of them, for prompts of `prompt_tokens` tokens of this script's text."""
    body = max(1 << 16, 1 << (8 * prompt_tokens).bit_length())
    table = {
        'connections': slots + queue + 16, 'queue': queue, 'workers': 8, 'accepted_tokens': 2,
        'head_bytes': 16384, 'body_bytes': body, 'arena_bytes': body + (1 << 20), 'messages': 4096, 'tools': 64,
        'calls': 64, 'json_depth': 64, 'prompt_bytes': body, 'prompt_tokens': prompt_tokens + 4096,
        'piece_bytes': 1 << 16, 'stop_bytes': 64, 'reply_bytes': 1 << 16, 'out_bytes': 1 << 16,
        'prefix_blocks': 2 * (slots + queue) * (prompt_tokens // 64 + 8), 'idle_ms': 60000, 'head_ms': 10000,
        'body_ms': 30000, 'queue_ms': 60000, 'write_ms': 10000, 'linger_ms': 1000, 'step_ms': 2000, 'ready_ms': 10,
        'accept_ms': 100, 'retry_after_s': 1,
        # A reply's form: a request in flight holds one, and as many again are kept; 4 MiB of tables each.
        'schema_bytes': 1 << 16, 'schema_depth': 16, 'schema_properties': 1024, 'enum_values': 256, 'any_depth': 2,
        'json_object_depth': 2,
        'grammar_states': 12288, 'grammar_masks': 1024, 'grammar_bytes': 24 << 20, 'grammars': 2 * (slots + queue),
        'grammar_pool_bytes': max(24 << 20, 2 * (slots + queue) << 22),
    }
    table.update(changed)
    return table


def tokens_file(args, name, lines):
    """An accepted-tokens file of these lines, in the directory given; its path."""
    path = os.path.join(args.dir, f'dsv41_serve_{name}.sha256')
    with open(path, 'w') as file:
        file.writelines(line + '\n' for line in lines)
    return path


def command_of(args, tokens_path, fake, limit_table, port=0):
    """The server's command line: every flag of it, none left to a default. `port` 0: a port of the system's."""
    command = [args.binary, 'dsv41-serve', '--fake', '--listen', f'127.0.0.1:{port}', '--tokenizer', args.tokenizer,
               '--model', MODEL, '--tokens', tokens_path]
    for flag, value in fake.items():
        command += [f'--fake-{flag}', str(value)]
    for limit, value in limit_table.items():
        command += ['--limit', f'{limit}={value}']
    return command


class Server:
    """The server as a child process: its port and its counts are read from its standard output."""

    def __init__(self, args, name, tokens, fake, limit_table, log=True, port=0):
        self.tokens_path = tokens_file(args, name, [hashlib.sha256(token.encode()).hexdigest() for token in tokens])
        self.log_path = os.path.join(args.dir, f'dsv41_serve_{name}.log') if log else os.devnull
        command = command_of(args, self.tokens_path, fake, limit_table, port)
        with open(self.log_path, 'wb') as log_file:
            self.process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=log_file, text=True)
        self.laid = self.process.stdout.readline().strip()
        listening = self.process.stdout.readline().split()
        if listening[:3] != ['dsv41-serve:', 'listening', 'on'] or not listening[3].startswith('127.0.0.1:'):
            self.process.wait()
            raise SystemExit(f'the server did not start: {self.laid} {listening} (its log: {self.log_path})')
        self.port = int(listening[3].rsplit(':', 1)[1])

    def stop(self, how=signal.SIGTERM):
        """Stops the server by one signal to the process started here; its exit status and its counts by name."""
        self.process.send_signal(how)
        return self.ended()

    def ended(self):
        """Waits for the server, which was told to stop: its exit status and its counts by name."""
        try:
            lines, _ = self.process.communicate(timeout=30)
        except subprocess.TimeoutExpired:
            self.process.kill()
            raise SystemExit('the server did not stop in 30 s of its signal')
        counts = {}
        for line in lines.splitlines():
            words = line.split()
            # A count's line: its name, of one word or of two (a form's count by its kind), then its number.
            if len(words) in (3, 4) and words[0] == 'dsv41-serve:' and words[-1].replace('.', '', 1).isdigit():
                counts[' '.join(words[1:-1])] = float(words[-1])
        return self.process.returncode, counts

    def log(self):
        with open(self.log_path, 'rb') as file:
            return file.read()


def request_bytes(method, target, token, body=None, headers=(), version='HTTP/1.1'):
    head = f'{method} {target} {version}\r\nHost: 127.0.0.1\r\n'
    head += f'Authorization: Bearer {token}\r\n' if token else ''
    if body is not None:
        head += f'Content-Type: application/json\r\nContent-Length: {len(body)}\r\n'
    head += ''.join(line + '\r\n' for line in headers)
    return head.encode() + b'\r\n' + (body or b'')


class Response:
    def __init__(self, status, headers, body, whole, rest):
        self.status, self.headers, self.body, self.whole, self.rest = status, headers, body, whole, rest

    def json(self):
        return json.loads(self.body)

    def error(self):
        """The code and the param of an error body; nothing for a body of another form."""
        try:
            error = json.loads(self.body)['error']
            return error['code'], error['param']
        except (ValueError, KeyError, TypeError):
            return None, None

    def events(self):
        """A stream's data lines."""
        return [event[6:] for event in self.body.decode().split('\n\n') if event.startswith('data: ')]


def read_response(sock, pending=b''):
    """One response off the socket, a chunked body's chunks joined. Not whole: the connection ended inside it."""
    def more(have):
        data = sock.recv(1 << 16)
        return (have + data, True) if data else (have, False)

    while b'\r\n\r\n' not in pending:
        pending, open_ = more(pending)
        if not open_:
            raise ConnectionError('the server closed before a response')
    head, rest = pending.split(b'\r\n\r\n', 1)
    lines = head.decode('latin-1').split('\r\n')
    status = int(lines[0].split(' ')[1])
    headers = dict((name.lower(), value) for name, _, value in (line.partition(': ') for line in lines[1:]))
    if status == 100:
        return read_response(sock, rest)
    open_ = True
    if 'transfer-encoding' not in headers:
        length = int(headers['content-length'])
        while len(rest) < length and open_:
            rest, open_ = more(rest)
        return Response(status, headers, rest[:length], len(rest) >= length, rest[length:])
    body = b''
    while True:
        while b'\r\n' not in rest and open_:
            rest, open_ = more(rest)
        size_line, _, after = rest.partition(b'\r\n')
        size = int(size_line, 16) if open_ else 0
        while len(after) < size + 2 and open_:
            after, open_ = more(after)
        if not open_:
            return Response(status, headers, body + after[:size], False, b'')
        body += after[:size]
        rest = after[size + 2:]
        if size == 0:
            return Response(status, headers, body, True, rest)


def connect(port):
    sock = socket.create_connection(('127.0.0.1', port), timeout=30)
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    return sock


def ask(port, request):
    with connect(port) as sock:
        sock.sendall(request)
        return read_response(sock)


def chat_body(messages, **fields):
    if isinstance(messages, str):
        messages = [{'role': 'user', 'content': messages}]
    return json.dumps({'model': MODEL, 'messages': messages, **fields}).encode()


def post(token, body, headers=()):
    return request_bytes('POST', '/v1/chat/completions', token, body, headers)


def joined(response, key):
    """A stream's deltas of one key, joined; and whether every chunk has one id and the stream's form."""
    events = response.events()
    chunks = [json.loads(event) for event in events if event != '[DONE]']
    choices = [chunk['choices'][0] for chunk in chunks if 'choices' in chunk]
    sound = len(set(chunk.get('id') for chunk in chunks)) == 1 and all(
        chunk.get('object') == 'chat.completion.chunk' for chunk in chunks)
    return ''.join(choice['delta'].get(key) or '' for choice in choices), sound, chunks


class Checks:
    def __init__(self):
        self.failed = []
        self.statuses = set()

    def expect(self, what, ok, shown=''):
        print(('ok    ' if ok else 'FAIL  ') + what + ('' if ok else f': {shown!r}'[:600]), flush=True)
        if not ok:
            self.failed.append(what)

    def refused(self, what, response, status, code, param=None, header=None):
        """A refusal by its status, its code, its param and a header it must carry."""
        got_code, got_param = response.error()
        ok = (response.status == status and got_code == code and got_param == param and
              response.headers.get('cache-control') == 'no-store' and (header is None or header in response.headers))
        self.statuses.add(response.status)
        self.expect(f'{status} {code}: {what}', ok, (response.status, response.headers, response.body[:300]))


def check_routes(checks, server, token, other, stranger):
    port = server.port
    response = ask(port, request_bytes('GET', '/health', None))
    checks.expect('GET /health, without a token', response.status == 200 and response.json() == {'status': 'ok'} and
                  response.headers.get('cache-control') == 'no-store', response.body)
    response = ask(port, request_bytes('GET', '/v1/models', token))
    checks.expect('GET /v1/models', response.status == 200 and response.json()['data'][0]['id'] == MODEL,
                  response.body)

    question = f'How far is the moon? {MARKER}'
    asked = dict(max_tokens=12, seed=7)
    response = ask(port, post(token, chat_body(question, **asked)))
    reply = response.json() if response.status == 200 else {}
    usage = reply.get('usage', {})
    message = reply.get('choices', [{}])[0].get('message', {})
    checks.expect('POST /v1/chat/completions, stream false',
                  response.status == 200 and reply['object'] == 'chat.completion' and
                  reply['id'].startswith('chatcmpl-') and reply['model'] == MODEL and
                  reply['choices'][0]['finish_reason'] == 'length' and usage['completion_tokens'] == 12 and
                  usage['completion_tokens_details']['reasoning_tokens'] == 5 and
                  usage['total_tokens'] == usage['prompt_tokens'] + 12 and
                  usage['prompt_tokens_details']['cached_tokens'] == 0 and
                  message['reasoning_content'] != '' and message['content'] != '',
                  response.body)
    response = ask(port, post(token, chat_body(question, stream=True, **asked)))
    events = response.events() if response.status == 200 else ['']
    reasoning, sound, chunks = joined(response, 'reasoning_content') if response.status == 200 else ('', False, [{}])
    content = joined(response, 'content')[0] if response.status == 200 else ''
    last = chunks[-1]
    checks.expect('the same request as a stream: the same reply, its prompt cached',
                  response.status == 200 and response.whole and sound and events[-1] == '[DONE]' and
                  response.headers.get('content-type') == 'text/event-stream' and
                  reasoning == message.get('reasoning_content') and content == message.get('content') and
                  last['choices'][0]['finish_reason'] == 'length' and
                  last['usage']['completion_tokens'] == 12 and
                  last['usage']['prompt_tokens_details']['cached_tokens'] == usage.get('prompt_tokens'),
                  response.body[-600:])

    # Two turns of a session of its own (a `user` splits a token's scope): the second turn's prompt begins with the
    # first's, token for token, and goes on with the first's reply, whose ids the server laid behind its prompt's. Its
    # cached count is the first's prompt and as many of the reply's ids as the turn's text encodes to again: the
    # line says how many, and none is no fault of the count.
    session = dict(max_tokens=8, thinking={'type': 'disabled'}, user='session-1')
    first = ask(port, post(token, chat_body(f'Name a river. {MARKER}', **session)))
    one = first.json() if first.status == 200 else {'usage': {}, 'choices': [{'message': {}}]}
    turns = [{'role': 'user', 'content': f'Name a river. {MARKER}'},
             {'role': 'assistant', 'content': one['choices'][0]['message'].get('content')},
             {'role': 'user', 'content': 'And a lake.'}]
    second = ask(port, post(token, chat_body(turns, **session)))
    two = second.json() if second.status == 200 else {'usage': {'prompt_tokens_details': {}}}
    replied = one['usage'].get('completion_tokens', 0)
    reached = (two['usage']['prompt_tokens_details'].get('cached_tokens') or 0) - one['usage'].get('prompt_tokens', 0)
    checks.expect(f'the cached count across two turns: the first\'s prompt and {reached} of its reply\'s {replied} ids',
                  first.status == 200 and second.status == 200 and
                  one['usage']['prompt_tokens_details']['cached_tokens'] == 0 and
                  'reasoning_content' not in one['choices'][0]['message'] and
                  0 <= reached <= replied and
                  two['usage']['prompt_tokens'] > one['usage']['prompt_tokens'],
                  (first.body, second.body))
    third = ask(port, post(other, chat_body(turns, **session)))
    again = ask(port, post(token, chat_body(turns, **session)))
    checks.expect('the same turn under another token reports 0 cached, and under the first again all of it',
                  third.status == 200 and again.status == 200 and
                  third.json()['usage']['prompt_tokens_details']['cached_tokens'] == 0 and
                  again.json()['usage']['prompt_tokens_details']['cached_tokens'] == two['usage']['prompt_tokens'],
                  (third.body, again.body))

    # The fake's word covers the sampling filters: a filtered reply is its request's, and a top_k of 1 and a top_p
    # of 0 are served as temperature 0.
    def content_of(**fields):
        asked = chat_body(f'Name a sea. {MARKER}', max_tokens=24, seed=11, thinking={'type': 'disabled'}, **fields)
        response = ask(port, post(token, asked))
        return response.json()['choices'][0]['message'].get('content') if response.status == 200 else response.status

    filters = dict(top_k=3, top_p=0.9, presence_penalty=1, frequency_penalty=0.5)
    sampled, greedy, filtered = content_of(), content_of(temperature=0), content_of(**filters)
    checks.expect('a request with top_k, top_p and penalties: a reply of its own, the same when sent again',
                  isinstance(filtered, str) and filtered == content_of(**filters) and
                  len({sampled, greedy, filtered}) == 3, (sampled, greedy, filtered))
    checks.expect('a top_k of 1 and a top_p of 0 reply as temperature 0',
                  isinstance(greedy, str) and content_of(top_k=1) == greedy and
                  content_of(top_p=0, top_k=40, temperature=1.5) == greedy and content_of(top_k=2) != greedy,
                  (greedy, content_of(top_k=1), content_of(top_p=0, top_k=40, temperature=1.5)))

    # A refusal of each status the server has, by name.
    plain = chat_body('hi', max_tokens=4)
    checks.refused('a field the map does not know', ask(port, post(token, chat_body('hi', zzz=1))), 400,
                   'unknown_field', 'zzz')
    checks.refused('a value no device serves', ask(port, post(token, chat_body('hi', n=2))), 400, 'not_served', 'n')
    checks.refused('a top_p over 1', ask(port, post(token, chat_body('hi', top_p=1.5))), 400, 'field_value', 'top_p')
    checks.refused('a body that is not JSON', ask(port, post(token, b'{"model": ')), 400, 'json')
    checks.refused('no bearer', ask(port, post(None, plain)), 401, 'no_bearer', header='www-authenticate')
    checks.refused('a bearer that is not accepted', ask(port, post(stranger, plain)), 401, 'bearer_not_accepted',
                   header='www-authenticate')
    checks.refused('no such route', ask(port, request_bytes('GET', '/v1/nothing', token)), 404, 'route_not_found')
    checks.refused('the completions route', ask(port, request_bytes('POST', '/v1/completions', token, b'{}')), 400,
                   'missing_field', 'model')
    other_model = json.dumps({'model': 'another', 'messages': [{'role': 'user', 'content': 'hi'}]}).encode()
    checks.refused('another model', ask(port, post(token, other_model)), 404, 'model_not_found', 'model')
    checks.refused('a GET of the chat route', ask(port, request_bytes('GET', '/v1/chat/completions', token)), 405,
                   'method_not_allowed', header='allow')
    started = time.monotonic()
    response = ask(port, b'GET /health HTTP/1.1\r\nHost: 127')
    checks.refused('half a head, never finished', response, 408, 'head_deadline')
    checks.expect('the head deadline is kept', 0.25 <= time.monotonic() - started < 5, time.monotonic() - started)
    unsized = b'POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n\r\n'
    checks.refused('a POST without Content-Length', ask(port, unsized), 411, 'no_length')
    huge = (f'POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer {token}\r\n'
            'Content-Type: application/json\r\nContent-Length: 99999999\r\n\r\n').encode()
    checks.refused('a body longer than the server takes', ask(port, huge), 413, 'body_too_long')
    typed = post(token, plain).replace(b'application/json', b'text/plain')
    checks.refused('a POST of another type', ask(port, typed), 415, 'not_json_type')
    checks.refused('an Expect the server does not know', ask(port, post(token, plain, ['Expect: 200-ok'])), 417,
                   'expectation')
    padded = request_bytes('GET', '/health', None, headers=['X-Pad: ' + 'p' * 20000])
    checks.refused('a head longer than the server takes', ask(port, padded), 431, 'head_too_long')
    checks.refused('a reply longer than its buffer, stream false',
                   ask(port, post(token, chat_body('hi', thinking={'type': 'disabled'}))), 500, 'reply_too_long')
    checks.refused('a method the server has not', ask(port, request_bytes('PUT', '/health', None)), 501, 'method')
    checks.refused('another HTTP version', ask(port, request_bytes('GET', '/health', None, version='HTTP/1.0')), 505,
                   'version')

    # As many requests in flight as the server holds, its 2 slots and its queue of 2: one more is told to come again.
    # The first is seen to stream before the others are sent, so it is the one read to its end.
    long_stream = post(token, chat_body(f'Tell a long story. {MARKER}', stream=True))
    held = [connect(port) for _ in range(4)]
    held[0].sendall(long_stream)
    first_chunk = read_response_head(held[0])
    for sock in held[1:]:
        sock.sendall(long_stream)
    time.sleep(0.1)
    response = ask(port, post(token, plain))
    checks.refused('a request past the slots and the queue', response, 429, 'queue_full', header='retry-after')
    for sock in held[1:]:
        sock.close()
    whole = read_response(held[0], first_chunk)
    held[0].close()
    content, sound, chunks = joined(whole, 'content')
    # 4 words of reasoning and its end, 2,000 words and the end token.
    checks.expect('a long stream beside the refusal runs to its end',
                  whole.status == 200 and whole.whole and sound and whole.events()[-1] == '[DONE]' and
                  len(content) > 2000 and chunks[-1]['choices'][0]['finish_reason'] == 'stop' and
                  chunks[-1]['usage']['completion_tokens'] == 2006, whole.body[-300:])


def read_response_head(sock):
    """Reads until a stream's first data line is there; the bytes read."""
    pending = b''
    while b'data: ' not in pending:
        data = sock.recv(1 << 16)
        if not data:
            raise ConnectionError('the server closed before a stream began')
        pending += data
    return pending


def check_stop(checks, server, token):
    """A stop by SIGTERM with a stream under way and a request placed: each is told once, and the server ends."""
    streaming, placed = connect(server.port), connect(server.port)
    streaming.sendall(post(token, chat_body(f'Tell a long story. {MARKER}', stream=True)))
    pending = read_response_head(streaming)
    placed.sendall(post(token, chat_body('hi', max_tokens=3000, thinking={'type': 'disabled'})))
    time.sleep(0.05)
    started = time.monotonic()
    server.process.send_signal(signal.SIGTERM)
    stream = read_response(streaming, pending)
    events = stream.events()
    last = json.loads(events[-1]) if events and events[-1] != '[DONE]' else {}
    checks.expect('a stream at the stop ends with the error chunk and the body\'s last chunk, and no [DONE]',
                  stream.status == 200 and stream.whole and last.get('error', {}).get('code') == 'stopping' and
                  streaming.recv(16) == b'', stream.body[-300:])
    checks.refused('a placed request at the stop', read_response(placed), 503, 'stopping', header='retry-after')
    checks.expect('its connection is closed', placed.recv(16) == b'')
    streaming.close()
    placed.close()
    status, counts = server.ended()
    checks.expect('the server ends with status 0 and its counts, soon',
                  status == 0 and counts.get('stopping') == 2 and counts.get('served', 0) >= 9 and
                  counts.get('first_bytes', 0) >= 8 and counts.get('first_byte_mean_us', 0) > 0 and
                  counts.get('first_byte_most_us', 0) >= counts.get('first_byte_mean_us', 0) and
                  time.monotonic() - started < 5, (status, counts))
    log = server.log()
    checks.expect('the log holds a line an event and no byte of a token or of a prompt',
                  log.count(b'\n') > 20 and MARKER.encode() not in log and token.encode() not in log and
                  all(line.startswith(b'dsv41-serve: ') for line in log.splitlines()), log[:300])


def check_second_signal(checks, args, fake, token):
    """A second signal while the server stops ends the process at once. The server is stopped by SIGSTOP while both
    signals are sent, so it meets them together when it goes on: no clock decides which state the second one finds."""
    server = Server(args, 'second', [token], fake, limits(2, 2, 4096))
    process = server.process
    streaming = connect(server.port)
    streaming.sendall(post(token, chat_body(f'Tell a long story. {MARKER}', stream=True)))
    read_response_head(streaming)
    process.send_signal(signal.SIGSTOP)
    _, state = os.waitpid(process.pid, os.WUNTRACED)
    started = time.monotonic()
    for sent in (signal.SIGTERM, signal.SIGINT, signal.SIGCONT):
        process.send_signal(sent)
    try:
        printed, _ = process.communicate(timeout=30)
    except subprocess.TimeoutExpired:
        process.kill()
        raise SystemExit('the server did not end in 30 s of its second signal')
    checks.expect('a second signal while the server stops ends it at once: status 1 and no counts',
                  os.WIFSTOPPED(state) and process.returncode == 1 and printed == '' and
                  time.monotonic() - started < 1, (state, process.returncode, printed[:200]))
    streaming.close()


def check_wedge(checks, args, token):
    """A forced wedge: step 5 never ends. The requests before it take steps 0 to 3 and a stream's first step is 4."""
    fake = {'slots': 2, 'context': 8192, 'ring': 64, 'step-tokens': 4, 'step-us': 0, 'reset-ms': 500,
            'reasoning': 4, 'content': '64:64', 'wedge-at': 5}
    server = Server(args, 'wedge', [token], fake, limits(2, 2, 4096, step_ms=300))
    port = server.port
    body = chat_body(f'Name a river. {MARKER}', max_tokens=8, thinking={'type': 'disabled'})
    cached = []
    for _ in range(2):
        response = ask(port, post(token, body))
        cached.append(response.json()['usage'] if response.status == 200 else {'prompt_tokens_details': {}})
    checks.expect('before the wedge a prompt is cached',
                  cached[0].get('prompt_tokens_details', {}).get('cached_tokens') == 0 and
                  cached[1]['prompt_tokens_details'].get('cached_tokens') == cached[0].get('prompt_tokens'), cached)
    stream = ask(port, post(token, chat_body('hi', stream=True, max_tokens=16, thinking={'type': 'disabled'})))
    events = stream.events()
    last = json.loads(events[-1]) if events and events[-1] != '[DONE]' else {}
    content = joined(stream, 'content')[0] if events and events[-1] != '[DONE]' else ''
    checks.expect('a stream at the wedge: a step\'s tokens, then the error chunk and no [DONE]',
                  stream.status == 200 and stream.whole and last.get('error', {}).get('code') == 'device_reset' and
                  content != '', stream.body[-300:])
    checks.refused('the health under the reset', ask(port, request_bytes('GET', '/health', None)), 503, 'not_ready',
                   header='retry-after')
    checks.refused('a request under the reset', ask(port, post(token, body)), 503, 'not_ready', header='retry-after')
    deadline = time.monotonic() + 10
    while ask(port, request_bytes('GET', '/health', None)).status != 200 and time.monotonic() < deadline:
        time.sleep(0.02)
    after = []
    for _ in range(2):
        response = ask(port, post(token, body))
        after.append(response.json()['usage'] if response.status == 200 else {'prompt_tokens_details': {}})
    checks.expect('after the reset the next turn reports 0 cached, and the one after it its prompt',
                  after[0].get('prompt_tokens_details', {}).get('cached_tokens') == 0 and
                  after[1]['prompt_tokens_details'].get('cached_tokens') == after[0].get('prompt_tokens'), after)
    status, counts = server.stop(signal.SIGINT)
    checks.expect('the wedge is counted once, and the server ends by SIGINT with status 0',
                  status == 0 and counts.get('device_reset') == 2 and counts.get('device_ready') == 1 and
                  counts.get('not_ready', 0) >= 2, (status, counts))


def check_start(checks, args, fake, token):
    """Command lines the server refuses at its start, each by the name of what is wrong and with status 2."""
    table = limits(2, 2, 4096)
    digest = hashlib.sha256(token.encode()).hexdigest()
    good = tokens_file(args, 'start', [digest])
    base = command_of(args, good, fake, table)

    def without(command, flag, values=1):
        at = command.index(flag)
        return command[:at] + command[at + 1 + values:]

    def refused(what, command, wanted, absent=None, files=None):
        def lower():
            resource.setrlimit(resource.RLIMIT_NOFILE, (files, resource.getrlimit(resource.RLIMIT_NOFILE)[1]))
        ran = subprocess.run(command, capture_output=True, text=True, timeout=60, preexec_fn=lower if files else None)
        said = ran.stdout + ran.stderr
        checks.expect(f'refused at the start: {what}',
                      ran.returncode == 2 and wanted in ran.stderr and 'listening' not in ran.stdout and
                      (absent is None or absent not in said), (ran.returncode, ran.stderr[:300]))

    def with_tokens(lines):
        return [tokens_file(args, 'refused', lines) if word == good else word for word in base]

    refused('no device', without(base, '--fake', 0), 'one device: --fake or --device, and not both')
    refused('two devices', base + ['--device'], 'one device: --fake or --device, and not both')
    refused("a time of the Galaxy device's with the fake", base + ['--launch-ms', '1000'],
            '--launch-ms stands with --device alone')
    galaxy = [word for word in without(base, '--fake', 0) if word != '--any-token'] + ['--device']
    refused("a rule of the fake with the Galaxy device", galaxy, 'stands with --fake alone')
    # The Galaxy device's gather: required, with no default, and 0 is a value, behind which the limits are asked.
    device = [args.binary, 'dsv41-serve', '--device', '--listen', '127.0.0.1:0', '--tokenizer', args.tokenizer,
              '--model', MODEL, '--tokens', good, '--launch-ms', '1000', '--stop-ms', '1000', '--reply-most', '13']
    refused("the Galaxy device's gather with the fake", base + ['--gather-ms', '0'],
            '--gather-ms stands with --device alone')
    refused('the Galaxy device without its gather', device, '--gather-ms is not given: nothing has a default')
    refused("the Galaxy device's gather of 0", device + ['--gather-ms', '0'], 'is not given: no limit has a default',
            absent='--gather-ms')
    # A lay is held inside its step: a gather at the limit step_ms is refused by name, and one under it passes on to
    # what --device lacks here.
    limited = device + [word for limit, value in table.items() for word in ('--limit', f'{limit}={value}')]
    step_ms = table['step_ms']
    refused("the Galaxy device's gather at step_ms", limited + ['--gather-ms', str(step_ms)],
            f'--gather-ms {step_ms} is not under the limit step_ms, {step_ms}')
    refused("the Galaxy device's gather under step_ms", limited + ['--gather-ms', str(step_ms - 1)], '--device',
            absent='is not under the limit step_ms')
    # --device --once, a launch with no server: its own flags, each once and none with a default. A whole line is
    # refused last, for what --device lacks here: a backend in the serving test's binary, a launch's line in tt-lab.
    once_flags = {'--tokenizer': args.tokenizer, '--launch-ms': '1000', '--stop-ms': '1000', '--reply-most': '13',
                  '--once-seed': '7',
                  '--once-temperature': '0', '--once-max-tokens': '4', '--once-replies': '2',
                  '--once-ids': os.devnull}
    once = [args.binary, 'dsv41-serve', '--device', '--once'] + [word for pair in once_flags.items() for word in pair]

    def once_with(flag, value):
        return [value if at and once[at - 1] == flag else word for at, word in enumerate(once)]

    refused('--once with no Galaxy behind --device', once, '--device')
    refused('--once without --device', without(once, '--device', 0), '--once stands with --device alone')
    for flag in once_flags:
        refused(f'--once without {flag}', without(once, flag), f'{flag} is not given: nothing has a default')
        refused(f'--once with {flag} twice', once + [flag, once_flags[flag]], f'{flag} is given twice')
    refused('--once twice', once + ['--once'], '--once is given twice')
    refused("a flag of the server's with --once", once + ['--listen', '127.0.0.1:0'],
            'an argument --once does not know: --listen')
    refused('a limit with --once', once + ['--limit', 'queue=2'], 'an argument --once does not know: --limit')
    refused("--once's temperature past 2", once_with('--once-temperature', '2.5'),
            '--once-temperature is not a number of 0 to 2')
    refused("--once's temperature under 0", once_with('--once-temperature', '-0.5'),
            '--once-temperature is not a number of 0 to 2')
    refused("--once's temperature that is no number", once_with('--once-temperature', 'warm'),
            '--once-temperature is not a number of 0 to 2')
    refused("--once's seed that is no number", once_with('--once-seed', '-1'), '--once-seed is not a number')
    refused("--once's limit past 32 bits", once_with('--once-max-tokens', '4294967296'),
            '--once-max-tokens is not a number')
    refused("--once's replies of none", once_with('--once-replies', '0'), '--once-replies is 0: a reply at least')
    refused("--once's replies past 64", once_with('--once-replies', '65'),
            '--once-replies is not a number of 0 to 64')
    refused('no address', without(base, '--listen'), '--listen is not given')
    refused('an address without a port', [word.replace('127.0.0.1:0', '127.0.0.1') for word in base], '--listen')
    refused('a rule of the fake left out', without(base, '--fake-ring'), '--fake-ring is not given')
    refused('a flag twice', base + ['--model', MODEL], '--model is given twice')
    refused('a flag the server does not know', base + ['--fake-script', 'x'], 'does not know')
    refused('both --tokens and --any-token', base + ['--any-token'], 'one of --tokens FILE and --any-token')
    queue = base.index('queue=2')
    refused('a limit left out', base[:queue - 1] + base[queue + 1:], 'the limit queue is not given')
    refused('a limit twice', base + ['--limit', 'queue=3'], 'the limit queue is given twice')
    refused('a limit that is no number', base[:queue] + ['queue=2x'] + base[queue + 1:], 'the limit queue is not')
    refused('a limit past its field', base[:queue - 1] + base[queue + 1:] + ['--limit', 'queue=' + '9' * 30],
            'the limit queue is not')
    refused('a limit of no name', base + ['--limit', 'nothing=1'], '--limit names no limit')
    refused('a limit the server cannot keep', [word.replace('head_bytes=16384', 'head_bytes=8') for word in base],
            'the limit http.head_bytes is not')
    refused('a wedge that is no step', base + ['--fake-wedge-at', 'soon'], '--fake-wedge-at is not a number')
    # The rules a replay harness sets, each refused by its name on a value it cannot keep.
    refused('an echo without its count', base + ['--fake-echo', '2'], '--fake-echo is not OFFSET:COUNT')
    refused('an echo of no ids', base + ['--fake-echo', '2:0'], '--fake-echo counts 0')
    refused('a tail at no pace', base + ['--fake-tail', '0: again'], '--fake-tail counts 0')
    refused('a tail of no text', base + ['--fake-tail', '2:'], '--fake-tail\'s TEXT is empty')
    refused('a user fault without its token', base + ['--fake-user-fault', '3'],
            '--fake-user-fault is not EVERY:INDEX')
    refused('a fault the fake has not', base + ['--fake-fault', 'crash'], '--fake-fault is not leak, drift or form')
    refused('a leak without an echo', base + ['--fake-fault', 'leak'], '--fake-fault leak without --fake-echo')
    refused('a token itself in the tokens\' file', with_tokens([digest, token]), 'line 2 of', absent=token)
    refused('a hash in upper case', with_tokens([digest.upper()]), 'line 1 of', absent=digest.upper())
    refused('an empty line', with_tokens([digest, '', digest]), 'line 2 of')
    refused('a hash and a word on one line', with_tokens([digest + ' ok']), 'line 1 of')
    refused('more hashes than accepted_tokens', with_tokens([digest] * 3), 'accepted_tokens')
    # The file is read one line past the limit and no further: the line after it is never met.
    refused('more hashes than accepted_tokens, and past them a line that is none',
            with_tokens([digest] * 3 + [token]), 'accepted_tokens', absent=token)
    refused('no hash at all', with_tokens([]), 'no accepted token')
    # connections is 20 here: the server needs 27 descriptors.
    refused('an open-file limit under the connections and the server\'s own', base, 'open-file limit', files=26)
    ran = subprocess.run([args.binary, 'dsv41-serve'], capture_output=True, text=True, timeout=60)
    checks.expect('alone, the usage: every limit by name, and the terminator',
                  ran.returncode == 2 and all(f'  {name} (' in ran.stderr for name in table) and
                  'a terminator stands in front of it for anything but loopback' in ran.stderr, ran.stderr[:200])


def check(args):
    token, other, stranger = (secrets.token_urlsafe(24) for _ in range(3))
    checks = Checks()
    # A step of 2 ms and replies of 2,000 words: a reply that is not limited lasts a second.
    fake = {'slots': 2, 'context': 8192, 'ring': 64, 'step-tokens': 4, 'step-us': 2000, 'reset-ms': 100,
            'reasoning': 4, 'content': '2000:2000'}
    check_start(checks, args, fake, token)
    server = Server(args, 'check', [token, other], fake, limits(2, 2, 4096, head_ms=300, reply_bytes=4096))
    try:
        check_routes(checks, server, token, other, stranger)
        check_stop(checks, server, token)
    finally:
        if server.process.poll() is None:
            server.stop()
    check_second_signal(checks, args, fake, token)
    check_wedge(checks, args, token)
    checks.expect('a refusal of each status the server has was seen', checks.statuses == EVERY_STATUS,
                  sorted(EVERY_STATUS - checks.statuses))
    print(f'{len(checks.failed)} checks failed' if checks.failed else 'every check passed')
    return 1 if checks.failed else 0


def made_text(words, stream):
    """`words` words, a token each: a stream's own first four, so that no other stream's prompt shares more."""
    own = [WORDS[stream // len(WORDS) ** place % len(WORDS)] for place in range(4)]
    return ' '.join(own + [WORDS[(i * 7 + stream) % len(WORDS)] for i in range(words - 4)])


def load(args):
    """One client process of a bench line: its share of the streams, a thread and a kept connection each."""
    counts = [0] * args.share
    errors = []
    barrier = threading.Barrier(args.share)
    ready = []

    def run(index):
        body = chat_body(made_text(args.words, args.first + index), max_tokens=16, stream=True)
        request = post(args.token, body)
        try:
            with connect(args.port) as sock:
                barrier.wait()
                ready.append(time.time())
                pending = b''
                while time.time() < args.until:
                    sock.sendall(request)
                    response = read_response(sock, pending)
                    pending = response.rest
                    if response.status != 200 or not response.body.endswith(b'data: [DONE]\n\n'):
                        raise RuntimeError(f'status {response.status}: {response.body[:200]!r}')
                    counts[index] += args.since <= time.time() < args.until
        except Exception as error:  # noqa: BLE001: a failed stream fails the line
            errors.append(repr(error))
            barrier.abort()

    threads = [threading.Thread(target=run, args=(index,)) for index in range(args.share)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    if not errors and max(ready) > args.since:
        errors.append('the streams were not connected when the line\'s clock started')
    times = os.times()
    print(json.dumps({'requests': sum(counts), 'errors': errors[:1], 'cpu': times.user + times.system}))
    return 0


def words_for(args, token):
    """For each prompt size the words whose prompt is that many tokens, asked of a small server of its own."""
    fake = {'slots': 1, 'context': 2 * max(args.prompts) + 4096, 'ring': 64, 'step-tokens': 16, 'step-us': 0,
            'reset-ms': 100, 'reasoning': 4, 'content': '64:64'}
    server = Server(args, 'words', [token], fake, limits(1, 1, max(args.prompts)), log=False)

    def tokens_of(words, stream):
        body = chat_body(made_text(words, stream), max_tokens=1)
        return ask(server.port, post(token, body)).json()['usage']['prompt_tokens']
    try:
        words = dict((size, size - (tokens_of(16, 0) - 16)) for size in args.prompts)
        for size, count in words.items():
            for stream in (0, 1, max(args.streams) - 1):
                if tokens_of(count, stream) != size:
                    raise SystemExit(f'a prompt of {count} words is not {size} tokens for stream {stream}')
    finally:
        server.stop()
    return words


def bench(args):
    token = secrets.token_urlsafe(24)
    print(f'measured, {platform.node()} ({platform.machine()}, {platform.system()}, {os.cpu_count()} cores), '
          f'{os.path.basename(args.binary)} on the fake device at a step of 0, TCP on 127.0.0.1, {args.seconds:g} s a '
          f'line; each stream a kept connection that sends its request again when its reply ends, stream true, a '
          f'reply of 16 tokens, a prompt of its own; the clients are {args.processes} processes at most')
    table = None
    words = words_for(args, token)
    for prompt_tokens in args.prompts:
        for streams in args.streams:
            fake = {'slots': streams, 'context': 2 * max(args.prompts) + 4096, 'ring': 64, 'step-tokens': 16,
                    'step-us': 0, 'reset-ms': 100, 'reasoning': 4, 'content': '64:64'}
            table = limits(max(args.streams), max(args.streams), max(args.prompts))
            server = Server(args, 'bench', [token], fake, table, log=False)
            processes = min(args.processes, streams)
            since = time.time() + 3
            children = []
            for process in range(processes):
                first = process * streams // processes
                share = (process + 1) * streams // processes - first
                command = [sys.executable, '-I', os.path.abspath(__file__), args.binary, args.tokenizer, 'load',
                           '--dir', args.dir, '--port', str(server.port), '--token', token, '--words',
                           str(words[prompt_tokens]), '--first', str(first), '--share', str(share), '--since',
                           repr(since), '--until', repr(since + args.seconds)]
                children.append(subprocess.Popen(command, stdout=subprocess.PIPE, text=True))
            results = [json.loads(child.communicate()[0] or '{"requests": 0, "errors": ["no output"], "cpu": 0}')
                       for child in children]
            status, counts = server.stop()
            errors = [error for result in results for error in result['errors']]
            if errors or status != 0:
                print(f'FAIL: {streams} streams at {prompt_tokens} tokens: {errors[:1]}, the server\'s status {status}')
                return 1
            requests = sum(result['requests'] for result in results)
            cpu = sum(result['cpu'] for result in results)
            # A line's clock starts 3 s after its clients: the requests that end before it are not counted.
            print(f'{prompt_tokens:7d} prompt tokens, {streams:4d} streams: {requests / args.seconds:9.1f} requests a '
                  f'second; head to first byte {counts.get("first_byte_mean_us", 0) / 1000:8.3f} ms mean, '
                  f'{counts.get("first_byte_most_us", 0) / 1000:8.3f} ms most, of {int(counts.get("first_bytes", 0))} '
                  f'replies; the clients took {cpu / (args.seconds + 3):.1f} cores; {server.laid}', flush=True)
    print('the limits of every line: ' + ', '.join(f'{name}={value}' for name, value in table.items()))
    return 0


def main():
    def numbers(text):
        return [int(n) for n in text.split(',')]

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('binary')
    parser.add_argument('tokenizer')
    parser.add_argument('mode', choices=['check', 'bench', 'load'])
    parser.add_argument('--dir', required=True)
    parser.add_argument('--streams', type=numbers, default=[1, 16, 128])
    parser.add_argument('--prompts', type=numbers, default=[1000, 95000])
    parser.add_argument('--seconds', type=float, default=5.0)
    parser.add_argument('--processes', type=int, default=8)
    for name, kind in (('port', int), ('token', str), ('words', int), ('first', int), ('share', int),
                       ('since', float), ('until', float)):
        parser.add_argument(f'--{name}', type=kind, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not os.path.isdir(args.dir):
        parser.error(f'--dir {args.dir} is not a directory')
    return {'check': check, 'bench': bench, 'load': load}[args.mode](args)


if __name__ == '__main__':
    sys.exit(main())

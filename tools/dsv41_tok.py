#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Byte-level BPE for DeepSeek-V4.1-Flash's tokenizer.json, Python stdlib only.

Follows the file: added tokens split first (leftmost-longest, raw text), then the three Split
pre-tokenizers (Isolated), ByteLevel without its regex, then BPE merges by rank. The Oniguruma
classes \\p{L} \\p{M} \\p{N} \\p{P} \\p{S} are built from unicodedata, \\s from Unicode White_Space.

    python3 tools/dsv41_tok.py TOKENIZER_JSON "text"     # prints ids
"""
import json
import re
import sys
import unicodedata

WHITE_SPACE = "\t\n\x0b\x0c\r \x85\xa0  -     　"


def _bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(0xA1, 0xAD)) + list(range(0xAE, 0x100))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


def _category_classes():
    """Bracket-expression bodies for the major Unicode categories L, M, N, P, S."""
    ranges = {k: [] for k in "LMNPS"}
    prev, start = None, 0
    for cp in range(0x110001):
        cat = unicodedata.category(chr(cp))[0] if cp < 0x110000 else None
        if cat != prev:
            if prev in ranges:
                ranges[prev].append((start, cp - 1))
            prev, start = cat, cp
    out = {}
    for k, rs in ranges.items():
        out[k] = "".join("\\U%08x-\\U%08x" % (a, b) if a != b else "\\U%08x" % a for a, b in rs)
    return out


def _translate(pattern, classes):
    """Oniguruma pattern to Python re: \\p{X} and \\s, \\S expanded, inside or outside brackets."""
    out, i, depth = [], 0, 0
    while i < len(pattern):
        c = pattern[i]
        if c == "\\" and pattern.startswith("\\p{", i):
            body = classes[pattern[i + 3]]
            out.append(body if depth else "[" + body + "]")
            i = pattern.index("}", i) + 1
            continue
        if c == "\\" and i + 1 < len(pattern) and pattern[i + 1] in "sS":
            neg = pattern[i + 1] == "S"
            if depth:
                assert not neg, "\\S inside brackets"
                out.append(WHITE_SPACE)
            else:
                out.append(("[^" if neg else "[") + WHITE_SPACE + "]")
            i += 2
            continue
        if c == "\\":
            out.append(pattern[i : i + 2])
            i += 2
            continue
        if c == "[":
            depth += 1
        elif c == "]" and depth:
            depth -= 1
        out.append(c)
        i += 1
    return re.compile("".join(out))


class Tokenizer:
    def __init__(self, path):
        t = json.load(open(path, encoding="utf-8"))
        m = t["model"]
        assert m["type"] == "BPE" and not m.get("byte_fallback") and not m.get("ignore_merges")
        self.vocab = m["vocab"]
        merges = [tuple(x.split(" ")) if isinstance(x, str) else tuple(x) for x in m["merges"]]
        self.ranks = {pair: i for i, pair in enumerate(merges)}
        self.added = {a["content"]: a["id"] for a in t["added_tokens"]}
        self.id_to_token = {v: k for k, v in self.vocab.items()}
        self.id_to_token.update({v: k for k, v in self.added.items()})
        alts = sorted(self.added, key=len, reverse=True)
        self.added_re = re.compile("|".join(re.escape(a) for a in alts))
        classes = _category_classes()
        pre = t["pre_tokenizer"]
        assert pre["type"] == "Sequence"
        self.splits = []
        for p in pre["pretokenizers"]:
            if p["type"] == "Split":
                assert p["behavior"] == "Isolated" and not p["invert"]
                self.splits.append(_translate(p["pattern"]["Regex"], classes))
            else:
                assert p["type"] == "ByteLevel" and not p["add_prefix_space"] and not p["use_regex"]
        self.byte_map = _bytes_to_unicode()
        self.unbyte = {c: b for b, c in self.byte_map.items()}
        self.cache = {}

    def _bpe(self, word):
        if word in self.cache:
            return self.cache[word]
        parts = list(word)
        while len(parts) > 1:
            best, at = None, -1
            for i in range(len(parts) - 1):
                r = self.ranks.get((parts[i], parts[i + 1]))
                if r is not None and (best is None or r < best):
                    best, at = r, i
            if best is None:
                break
            pair = (parts[at], parts[at + 1])
            merged, i = [], 0
            while i < len(parts):
                if i < len(parts) - 1 and (parts[i], parts[i + 1]) == pair:
                    merged.append(parts[i] + parts[i + 1])
                    i += 2
                else:
                    merged.append(parts[i])
                    i += 1
            parts = merged
        ids = [self.vocab[p] for p in parts]
        self.cache[word] = ids
        return ids

    def _pieces(self, text):
        pieces = [text]
        for rx in self.splits:
            out = []
            for piece in pieces:
                last = 0
                for mt in rx.finditer(piece):
                    if mt.start() > last:
                        out.append(piece[last : mt.start()])
                    out.append(mt.group())
                    last = mt.end()
                if last < len(piece):
                    out.append(piece[last:])
            pieces = out
        return pieces

    def encode(self, text):
        ids, last = [], 0
        spans = [(mt.start(), mt.end()) for mt in self.added_re.finditer(text)]
        for a, b in spans + [(len(text), len(text))]:
            for piece in self._pieces(text[last:a]) if a > last else []:
                ids += self._bpe("".join(self.byte_map[c] for c in piece.encode("utf-8")))
            if b > a:
                ids.append(self.added[text[a:b]])
            last = b
        return ids

    def decode(self, ids):
        out, buf = [], bytearray()
        for i in ids:
            tok = self.id_to_token[i]
            if tok in self.added:
                out.append(buf.decode("utf-8", "replace"))
                buf = bytearray()
                out.append(tok)
            else:
                buf += bytes(self.unbyte[c] for c in tok)
        out.append(buf.decode("utf-8", "replace"))
        return "".join(out)


if __name__ == "__main__":
    tok = Tokenizer(sys.argv[1])
    print(json.dumps(tok.encode(sys.argv[2])))

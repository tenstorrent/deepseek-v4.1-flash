#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Writes the release's RoPE frequencies and a few of its rows as C++ tables (Python of tools/dsv41_requirements.txt).

    dsv41_rope_rows.py CHECKPOINT_DIR frequencies > the table in src/decode/dsv41_rope.h
    dsv41_rope_rows.py CHECKPOINT_DIR rows > dsv41_rope_rows.h

Calls the release's own precompute_freqs_cis (inference/model.py) with inference/config.json's values, as Attention
does: theta 10000 without YaRN for a layer with no compressed attention, compress_rope_theta with YaRN for the others.
The frequencies are what that function hands torch.outer; a row is its cosine and sine of each pair at a position.
"""
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dsv41_ref  # noqa: E402

POSITIONS = (0, 1, 2, 127, 128, 4095, 65535, 65536, 95000, 1048575)


def tables(checkpoint):
    model = dsv41_ref.import_release(checkpoint)[0]
    config = json.load(open(os.path.join(checkpoint, "inference", "config.json")))
    kinds = {
        "plain": (0, config["rope_theta"]),
        "yarn": (config["original_seq_len"], config["compress_rope_theta"]),
    }
    frequencies, rows = {}, {}
    outer = torch.outer
    for kind, (original, theta) in kinds.items():
        seen = []
        torch.outer = lambda a, b: seen.append(b.clone()) or outer(a, b)
        try:
            cis = model.precompute_freqs_cis(config["rope_head_dim"], max(POSITIONS) + 1, original, theta,
                                             config["rope_factor"], config["beta_fast"], config["beta_slow"])
        finally:
            torch.outer = outer
        frequencies[kind] = seen[0]
        rows[kind] = torch.view_as_real(cis[list(POSITIONS)]).flatten(1)
    return frequencies, rows


def words(values):
    bits = [f"0x{int(b) & 0xffffffff:08x}" for b in values.float().contiguous().view(torch.int32).flatten()]
    return "\n".join("    " + ", ".join(bits[i : i + 8]) + "," for i in range(0, len(bits), 8))


def main():
    if len(sys.argv) != 3 or sys.argv[2] not in ("frequencies", "rows"):
        raise SystemExit(__doc__)
    frequencies, rows = tables(sys.argv[1])
    if sys.argv[2] == "frequencies":
        for kind in ("plain", "yarn"):
            print(f"    // {kind}\n{words(frequencies[kind])}")
        return
    print("// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.\n// SPDX-License-Identifier: Apache-2.0\n")
    print("// The release's RoPE rows (tools/dsv41_rope_rows.py, PyTorch " + torch.__version__ + "): F32 bits of each")
    print("// pair's cosine then sine, [kind (plain, yarn)][position][64].")
    print("#pragma once\n\n#include <cstdint>\n")
    print(f"constexpr uint32_t dsv41_rope_golden_positions[{len(POSITIONS)}] = {{" + ", ".join(map(str, POSITIONS)) + "};")
    print(f"constexpr uint32_t dsv41_rope_golden_rows[2][{len(POSITIONS)}][64] = {{")
    for kind in ("plain", "yarn"):
        print("    {")
        for row in rows[kind]:
            print("        {\n" + words(row).replace("    0x", "            0x") + "\n        },")
        print("    },")
    print("};")


if __name__ == "__main__":
    main()

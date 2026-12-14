#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Writes the DeepSeek-V4.1 Engram compressed token map (needs torch, numpy, sympy and transformers).

Usage: python3 tools/dsv41_token_map.py CHECKPOINT_DIR > dsv41_token_map.u32

CHECKPOINT_DIR is the public release (its tokenizer files, inference/config.json and inference/engram.py). The map is
the token_map of the release's NgramHashState, built from the tokenizer as model.py builds it
(build_compressed_token_map): one little-endian uint32 per token id, the token's compressed id, numbered by first
occurrence.
"""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from transformers import AutoTokenizer


def main():
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    checkpoint = Path(sys.argv[1])
    sys.path.insert(0, str(checkpoint / 'inference'))
    from engram import EngramLayout, NgramHashState

    config = json.loads((checkpoint / 'inference' / 'config.json').read_text())
    model_args = SimpleNamespace(**config, max_batch_size=1, max_seq_len=256)
    tokenizer = AutoTokenizer.from_pretrained(str(checkpoint))
    state = NgramHashState(model_args, EngramLayout.from_args(model_args), tokenizer)
    token_map = state.token_map.numpy()
    if token_map.shape != (config['vocab_size'],) or token_map.max() + 1 != config['engram_compressed_vocab_size']:
        raise SystemExit(f'a map of {token_map.shape} tokens and {token_map.max() + 1} compressed ids')
    sys.stdout.buffer.write(token_map.astype('<u4').tobytes())


if __name__ == '__main__':
    main()

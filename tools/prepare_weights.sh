#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
# From the directory holding the official checkpoint metadata and inference files.
set -euo pipefail
umask 077
root=$(cd "$(dirname "$0")/.." && pwd)
test -f public.json && test -f model.safetensors.index.json && test -f inference/config.json
test -x "$root/_out/tt-lab"
python3 -B "$root/tools/fetch_checkpoint.py" --workers "${FETCH_WORKERS:-6}"
python3 -B "$root/tools/dsv41_token_map.py" "$PWD" > dsv41_token_map.u32
cmp dsv41_token_map.u32 "$root/tables/dsv41_token_map.u32"
python3 -B "$root/tools/convert_checkpoint.py" "$root/_out/tt-lab" --workers "${WORKERS:-6}"
PYTHONPATH="$root/tools" python3 -B - <<'PY'
from dsv41_tower_ref import load_weights
weights = load_weights(".", "bundle/tower-weights.safetensors")
if len(weights) != 266:
    raise SystemExit("unexpected tower tensor count")
PY
python3 -B "$root/tools/dsv41_draft.py" dump --ckpt "$PWD" --text README.md --tokens 256 --steps 1 \
    --block 4 --threads 8 --cache-gb 16 --out bundle/draft.safetensors

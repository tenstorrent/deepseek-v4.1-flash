#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
cd "$(dirname "$0")"
: "${SFPI_PATH:=/opt/tenstorrent/sfpi}"
: "${CXX:=g++-12}"
: "${JOBS:=8}"
case "${1:-all}" in
    all|host|router) ;;
    *) echo "usage: ./build.sh [all|host|router]" >&2; exit 2 ;;
esac
if [[ ${1:-all} != router ]]; then
    python3 -B make.py -j "$JOBS" --env "SFPI_PATH=$SFPI_PATH" --env "CXX=$CXX" :build
fi
if [[ ${1:-all} == all || ${1:-all} == router ]]; then
    (cd router && cargo build --release --locked --bin vllm-router -j "$JOBS")
fi

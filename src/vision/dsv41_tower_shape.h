// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// The shape of DeepSeek V4.1 Flash's image tower and aligner (the release's inference/vision.py and config.json):
// what the host tower (dsv41_tower.h) and the one-chip build (npf_tower.h) share.
#pragma once

// The tower: a patch embed over a patch's 588 values, 32 blocks of width 1,024 (16 heads of 64, a SwiGLU MLP of
// 2,816), a final norm. The aligner: a patch grid's 3 by 3 neighbourhoods (9,216 values) to a row of the model.
#define TT_TOWER_PATCH_VALUES 588u
#define TT_TOWER_DIM 1024u
#define TT_TOWER_BLOCKS 32u
#define TT_TOWER_HEADS 16u
#define TT_TOWER_HEAD_DIM 64u
#define TT_TOWER_HIDDEN 2816u
#define TT_TOWER_RATIO 3u
#define TT_TOWER_ALIGN_IN (TT_TOWER_RATIO * TT_TOWER_RATIO * TT_TOWER_DIM)
#define TT_TOWER_ROW 5120u
// An image's patches at most (the release's resize plan) and its span's tokens.
#define TT_TOWER_MAX_PATCHES 9216u
#define TT_TOWER_MAX_TOKENS 1024u

// RMSNorm's epsilon and RoPE's base.
#define TT_TOWER_NORM_EPS 1.0e-6f
#define TT_TOWER_ROPE_THETA 10000.0f

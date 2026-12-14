// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// DeepSeek V4.1 Flash's image tower and aligner (the release's inference/vision.py) on the host CPU, for serving:
// an image's patches in, its aligner rows out, on a fixed set of threads with
// every buffer taken at startup. The arithmetic is FP32 over the release's BF16 weights, a stage's result rounded to
// BF16 where the release's dtype rounds it; it is held to the release's reference rows by their distance
// (tools/dsv41_tower_ref.py), not to the one-chip build's proxy (tt_npf_tower.cpp), whose arithmetic is the
// device's.

#pragma once

#include "vision/dsv41_tower_shape.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

// A linear layer as shipped: weight [out][in] BF16 row-major, bias [out] or none.
struct Dsv41TowerDense {
    size_t out = 0, in = 0;
    std::vector<uint16_t> weight, bias;
};

struct Dsv41TowerBlock {
    std::vector<uint16_t> norm1, norm2;
    Dsv41TowerDense wqkv, wo, w1, w2;
};

// The release's tensors of the tower, the aligner and the span's three learned rows. The tower runs the blocks it
// is given.
struct Dsv41TowerTensors {
    Dsv41TowerDense patch;
    std::vector<Dsv41TowerBlock> blocks;
    std::vector<uint16_t> norm;
    Dsv41TowerDense align1, align2;
    std::vector<uint16_t> image_start, image_end, image_newline;
};

// The tensors from the release's checkpoint: its directory of shards, or one file of vision.*, aligner.* and
// image_* (tools/dsv41_tower_ref.py's tower-weights.safetensors). Throws on a missing tensor, a dtype that is not
// BF16 or a shape that is not the tower's.
Dsv41TowerTensors dsv41_tower_tensors(const char *path);

// The token grid of a patch grid's side, and a span's tokens: a start, each grid row and its newline, an end.
constexpr uint32_t dsv41_tower_grid(uint32_t patches) {
    return (patches + TT_TOWER_RATIO - 1u) / TT_TOWER_RATIO;
}
constexpr size_t dsv41_tower_span_tokens(uint32_t t_h, uint32_t t_w) {
    return size_t(t_h) * (t_w + 1u) + 2u;
}

// An image's seconds by stage, its blocks' summed.
struct Dsv41TowerTimes {
    double embed = 0, norm = 0, qkv = 0, attention = 0, wo = 0, w1 = 0, swiglu = 0, w2 = 0, align = 0;
};

// What a run shows of itself: the stream after block `block`, [patches][TT_TOWER_DIM] BF16.
struct Dsv41TowerWatch {
    virtual void block(uint32_t block, const uint16_t *stream) = 0;
    virtual ~Dsv41TowerWatch() = default;
};

struct Dsv41TowerOptions {
    uint32_t threads;      // The worker threads, all the tower computes on.
    std::vector<int> cpus; // Thread t stays on cpus[t]; empty, the threads are not pinned.
    bool model;            // The kernels' one-lane model in place of AVX-512.
};

class Dsv41Tower {
  public:
    // Packs the tensors and takes every buffer of the largest image (TT_TOWER_MAX_PATCHES). Throws when the host
    // has no AVX-512 with BF16 and `model` is not set, and on tensors that are not the tower's shapes.
    Dsv41Tower(const Dsv41TowerTensors &tensors, const Dsv41TowerOptions &options);
    ~Dsv41Tower();

    // The aligner's rows of an image's patches ([n_h n_w][TT_TOWER_PATCH_VALUES] BF16, row-major over the grid):
    // [t_h t_w][TT_TOWER_ROW] BF16 row-major over the token grid, at `rows`. One image at a time. Allocates
    // nothing. Throws on a grid of no patch or of more than TT_TOWER_MAX_PATCHES.
    void run(const uint16_t *patches, uint32_t n_h, uint32_t n_w, uint16_t *rows, Dsv41TowerTimes &times,
             Dsv41TowerWatch *watch);

    // An image's whole span from its aligner rows, [dsv41_tower_span_tokens][TT_TOWER_ROW] BF16 at `span`: the
    // start's row, each grid row's with the newline's after it, the end's (the release's merge_image_embeddings).
    void span(const uint16_t *rows, uint32_t t_h, uint32_t t_w, uint16_t *span) const;

  private:
    struct State;
    std::unique_ptr<State> state_;
};

// The distance of rows to a reference's: a row's relative error (the difference's norm over the reference's) and
// cosine, their worst and mean over the rows, and the rows far from theirs (a cosine under dsv41_tower_far_cosine:
// the release's own BF16 and float32 runs differ by a few such rows).
inline constexpr double dsv41_tower_far_cosine = 0.99;
struct Dsv41TowerDistance {
    double worst_error = 0, mean_error = 0, worst_cosine = 1, mean_cosine = 0;
    size_t far = 0, rows = 0;
};
Dsv41TowerDistance dsv41_tower_distance(const uint16_t *got, const uint16_t *want, size_t rows, size_t cols);

// tt-lab dsv41-tower-bench: the tower over reference cases, timed and held to their rows.
int dsv41_tower_bench_main(int argc, char **argv);

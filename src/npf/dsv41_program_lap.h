// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <stdint.h>

// Only the host's first lap, the pacer's go and the worker's ready
// response carry this bit. Cache addressing and fabric marks use plain laps.
namespace dsv41_post {
constexpr uint32_t narrow = 1u << 31;

constexpr uint32_t lap(uint32_t posted) {
    return posted & ~narrow;
}

constexpr uint32_t ready(uint32_t posted) {
    return posted + 1u;
}

// The worker preloads the next lap using its last width. A width change
// must replace that entry even on contiguous posts. Ignore an old go from
// the prior lap, including when it used the other width.
constexpr bool seek(uint32_t loaded, uint32_t posted) {
    return loaded != posted && lap(posted) >= lap(loaded);
}

constexpr bool valid(uint32_t next, uint32_t posted, uint32_t count, uint32_t total, uint32_t stride,
                     uint32_t layers, bool dual) {
    const uint32_t first = lap(posted);
    return total < narrow && first >= next && first < total && count && count <= total - first &&
           stride && layers <= stride && count <= layers && first % stride <= layers - count &&
           (dual || posted == first);
}
} // namespace dsv41_post

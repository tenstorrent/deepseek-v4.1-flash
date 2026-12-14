// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <stdint.h>

namespace dsv41_scan {
constexpr uint32_t page_keys = 1024, top = 512, block_keys = 8, block_limit = 2048;
constexpr uint32_t rank = block_limit - 1;

// One split for all rows of a quad in the same segment. The right worker
// starts at a page boundary. A split of zero leaves the whole scan local.
constexpr uint32_t split(uint32_t most) {
    return most <= page_keys ? 0u : ((most + page_keys) / (2 * page_keys)) * page_keys;
}

constexpr bool masked(uint32_t seen) { return seen > block_keys * block_limit; }

// Candidate *block* IDs are in [0, newest). Both workers use the row's
// global visibility. Only the owner appends newest after the final cut.
constexpr uint32_t newest(uint32_t seen) { return (seen - 1u) / block_keys; }

// Both lists are in increasing ID order and every left ID precedes all
// right IDs. A discarded entry already lost to 'limit' entries in its
// own shard. Concatenate the scores into scratch, run the device k-th
// once and compact the IDs directly into the left array, which has
// capacity 'limit'. No scratch for a second full list of IDs is needed.
// kth returns the order key and *negative* count strictly above it.
struct Cut {
    uint32_t floor, minus_above;
};

template <class Kth, class Order>
inline uint32_t merge(const volatile uint32_t *scores, volatile uint32_t *left, uint32_t nl,
                      const volatile uint32_t *right, uint32_t nr, uint32_t limit, Kth kth, Order order) {
    const uint32_t count = nl + nr;
    if (count <= limit) {
        for (uint32_t i = 0; i < nr; ++i) left[nl + i] = right[i];
        return count;
    }
    const Cut cut = kth(scores, count, limit);
    uint32_t ties = limit + cut.minus_above, kept = 0;
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t key = order(scores[i]);
        if (key < cut.floor || (key == cut.floor && !ties)) continue;
        ties -= key == cut.floor;
        left[kept++] = i < nl ? left[i] : right[i - nl];
    }
    return kept;
}
} // namespace dsv41_scan


// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Host side of DSL launch arguments: what the generated <kernel>.hpp writers need.
#pragma once

#include <cstdint>
#include <stdexcept>
#include <vector>

// A launch argument naming device memory: pages `page_stride` bytes apart from `base`, interleaved over the NOC
// endpoints of `banks` (one bank: a contiguous region, such as a range of one DRAM channel).
struct DslBuffer {
    uint32_t base = 0;
    uint32_t page_stride = 0;
    std::vector<uint32_t> banks;
};

inline void dsl_put_words(std::vector<uint32_t> &out, const std::vector<uint32_t> &words) {
    out.push_back(uint32_t(words.size()));
    out.insert(out.end(), words.begin(), words.end());
}

inline void dsl_put_buffer(std::vector<uint32_t> &out, const DslBuffer &buffer) {
    if (buffer.banks.empty() || buffer.banks.size() > 0xFFFFFFu) {
        throw std::runtime_error("DSL buffer argument needs 1 to 2^24 - 1 banks");
    }
    out.push_back(buffer.base);
    out.push_back(buffer.page_stride);
    out.push_back(uint32_t(buffer.banks.size()));
    out.insert(out.end(), buffer.banks.begin(), buffer.banks.end());
}

// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <string_view>

// A ranking hint for the front only. Never use it for billing, cache reads,
// feature validation, or permission to exceed a hard admission limit.
namespace dsv41_admission {
inline bool enabled() {
    static const bool on = [] {
        const char *s = std::getenv("TT_LAB_FRONT_PRIORITIZE");
        return s && std::string_view(s) == "1";
    }();
    return on;
}

inline bool code_like(std::string_view text) {
    // Bounded scan of message or completion text, excluding tool definitions.
    text.remove_prefix(text.size() - std::min<size_t>(text.size(), 4096));
    for (auto marker : {"```", "diff --git ", "@@ -", "def ", "class ", "#include ", "function ", "=> {", "fn "})
        if (text.find(marker) != text.npos) return true;
    return false;
}

// Number of slots to leave when near a cap. Long warm continuations get
// first choice. A tiny shared header alone does not buy the last slot.
inline size_t reserve(size_t ids, size_t kept, bool image, bool formed, std::string_view text) {
    if (image) return 4;
    const bool warm = kept >= 256 && kept < ids && (kept >= ids / 2 || ids - kept <= 2048);
    // A short text prompt fits in a single 2K prefill. Give it access
    // with two free places even when it has no cached prefix. The last
    // place still favors long or code continuations with substantial reuse.
    if (ids && ids <= 2048 && !warm && !formed) return 1;
    const bool large = ids >= 16384;
    const bool code = code_like(text);
    const size_t cost = warm ? (large || code ? 0 : 1) : (large && code ? 1 : large || code ? 2 : 3);
    return std::min<size_t>(4, cost + (formed ? 1 : 0));
}

struct Gate {
    unsigned misses[5]{};

    // The current request already owns its record. Count remaining
    // headroom after it. Allow every eighth otherwise eligible offer
    // per tier through the soft reserve, never through the hard cap.
    bool shed(size_t remaining, size_t ids, size_t kept, bool image, bool formed, std::string_view text) {
        if (remaining >= 4) return false;
        const size_t tier = reserve(ids, kept, image, formed, text);
        if (remaining >= tier) return false;
        return ++misses[tier] % 8 != 0;
    }
};
} // namespace dsv41_admission

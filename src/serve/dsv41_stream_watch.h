// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <charconv>
#include <cstdint>
#include <cstdlib>
#include <string_view>

// The decode server writes a complete "data: " line per SSE chunk. Count
// nonempty records, never HTTP headers, chunk lengths or comment heartbeats.
// No prompt or response bytes survive a call. Absolute reply_ms still applies.
struct Dsv41StreamWatch {
    static uint64_t interval() {
        static const uint64_t ns = []() -> uint64_t {
            const char *s = std::getenv("TT_LAB_FRONT_STREAM_IDLE_MS");
            if (!s) return 0;
            auto end = s + std::string_view(s).size();
            uint32_t ms = 0;
            auto parsed = std::from_chars(s, end, ms);
            if (parsed.ec != std::errc{} || parsed.ptr != end || ms < 100 || ms > 600000) return 0;
            return uint64_t(ms) * 1000000;
        }();
        return ns;
    }

    void start(bool streaming, uint64_t now, uint64_t duration) {
        *this = {};
        if (streaming && duration) {
            period = duration;
            due = now + duration;
        }
    }

    void receive(std::string_view bytes, uint64_t now) {
        if (!period) return;
        constexpr std::string_view prefix = "data: ";
        for (char c : bytes) {
            if (c == '\n') {
                if (payload) due = now + period;
                matched = 0;
                payload = false;
            } else if (matched == prefix.size()) {
                if (c != '\r' && c != ' ' && c != '\t') payload = true;
            } else if (matched < prefix.size()) {
                matched = c == prefix[matched] ? matched + 1 : prefix.size() + 1;
            }
        }
    }

    uint64_t due = UINT64_MAX;
    uint64_t period = 0;
    size_t matched = 0;
    bool payload = false;
};

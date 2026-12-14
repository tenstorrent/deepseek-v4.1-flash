// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// tt-lab npf-replay IDS COPIES KEYS PLACES KEPT FORKS POOL ROWS MARGIN MOST LAG PAGE HOST GAP: an ids file's requests
// (tt-lab npf-ids), a request of each session in turn, as the passes npf_replay lays of them: PLACES streams at once
// with the filler's, each keeping its window at KEPT positions, with FORKS (0 or 1) a request starting from a copy of
// another stream's rows, the streams' pages (PAGE tokens) of a pool of POOL tokens, in passes of ROWS rows, a
// prompt's last MARGIN tokens left to decode, a stream MOST tokens at most, and a request with no place or pages
// free taking those of the streams unused longest, a place LAG passes after its last segment. KEYS is `session` (a
// session's requests go on from its own streams) or `one` (from any session's). The file's sessions are asked
// COPIES times over, each copy's under keys of its own: more sessions at once than the file has. With HOST tokens
// of room off the chips (0: none) the host keeps the streams the chips give up and writes them back. With a GAP (0:
// none) a session's next request is asked that many passes after its last one's rows, the sessions in turn, in
// place of the requests in turn. Host only: what a
// pipeline with those places would run of the file, as counts.

#include "npf/npf_replay.h"

#include <charconv>
#include <cstdio>
#include <cstring>
#include <exception>
#include <string>

namespace {

template<typename Number> bool parsed(const char *text, Number &value) {
    const auto [end, error] = std::from_chars(text, text + std::strlen(text), value);
    return error == std::errc() && *end == '\0';
}

} // namespace

int npf_replay_main(int argc, char **argv) {
    uint32_t copies = 0, places = 0, kept = 0, forks = 0, rows = 0, margin = 0, most = 0, lag = 0, page = 0;
    uint64_t pool = 0, host = 0;
    uint32_t gap = 0;
    const std::string scope = argc == 16 ? argv[4] : "";
    if (argc != 16 || !parsed(argv[12], lag) || !parsed(argv[13], page) || !parsed(argv[14], host) ||
        !parsed(argv[15], gap) || (gap != 0u && scope != "session") || !parsed(argv[3], copies) ||
        !parsed(argv[5], places) || !parsed(argv[6], kept) || !parsed(argv[7], forks) || !parsed(argv[8], pool) ||
        !parsed(argv[9], rows) || !parsed(argv[10], margin) || !parsed(argv[11], most) || copies == 0u || forks > 1u ||
        (scope != "session" && scope != "one")) {
        std::fprintf(stderr,
                     "usage: %s npf-replay IDS COPIES session|one PLACES KEPT FORKS POOL ROWS MARGIN MOST LAG PAGE "
                     "HOST GAP\n",
                     argv[0]);
        return 2;
    }
    try {
        constexpr uint32_t chunk = 32u, pass_segments = 252u;
        const NpfIdsFile file = npf_read_ids(argv[2]);
        NpfReplayRequest filler{};
        for (const NpfReplayRequest &r : file.requests) {
            filler = r.count <= most && r.count > filler.count ? r : filler;
        }
        // A copy's keys are past every key of the copies before. The requests are asked in turn by session
        // whatever key they go on by.
        uint32_t keys = 0;
        for (const NpfReplayRequest &r : file.requests) {
            keys = std::max(keys, r.key + 1u);
        }
        std::vector<NpfReplayRequest> asked;
        for (uint32_t copy = 0; copy < copies; ++copy) {
            for (const NpfReplayRequest &r : file.requests) {
                asked.push_back({r.key + copy * keys, r.ids, r.count});
            }
        }
        asked = npf_requests_in_turn(asked);
        for (NpfReplayRequest &r : asked) {
            r.key = scope == "one" ? r.key / keys : r.key;
        }
        const NpfReplayed out = npf_replay(
            asked,
            {places, kept, true, forks != 0u, lag, rows, pass_segments, chunk, margin, most, page, pool, host, gap, 0u},
            filler);
        const NpfReplayCounts &n = out.counts;
        const auto count = [](uint64_t value) { return (unsigned long long)value; };
        const uint64_t held = n.resumed_tokens + n.forked_tokens + n.restored_tokens;
        std::printf(
            "npf replay, %llu requests of %u copies in turn, %llu tokens, keys by %s, %u places, %u kept "
            "positions, forks %u, a pool of %llu tokens, a margin of %u: %.2f%% of all tokens held (%llu "
            "requests went on from a stream's kept position with %llu tokens, %llu from a copy with %llu); "
            "%llu started from position 0, %llu streams gave their places up; %llu under a chunk; not run: "
            "%llu past %u tokens (%llu tokens), %llu with no place (%llu tokens); %llu rows (%.2f%% of all "
            "tokens) in %zu passes of %u; the host's room %llu tokens: %llu streams spilled (%llu tokens), "
            "%llu requests from a spilled stream with %llu tokens, %llu spilled streams dropped for room; a gap "
            "of %u passes\n",
            count(n.requests), copies, count(n.tokens), scope.c_str(), places, kept, forks, count(pool), margin,
            100.0 * double(held) / double(n.tokens), count(n.resumed), count(n.resumed_tokens), count(n.forked),
            count(n.forked_tokens), count(n.started), count(n.replaced), count(n.short_requests),
            count(n.long_requests), most, count(n.long_tokens), count(n.unplaced_requests), count(n.unplaced_tokens),
            count(n.rows), 100.0 * double(n.rows) / double(n.tokens), out.passes.size(), rows, count(host),
            count(n.spilled), count(n.spilled_tokens), count(n.restored), count(n.restored_tokens), count(n.dropped),
            gap);
    } catch (const std::exception &e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}

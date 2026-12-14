// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Recorded requests as a pipeline's passes. Host only, no device.
//
// A stream is a prompt the chips hold in a place: its caches to its end, a whole number of chunks, and its window
// there. A request's end is its length less a margin, in whole chunks; the rest of a prompt is decode's tail. A
// request whose ids hold a stream of its key whole goes on in that stream's place. No stream is taken back to an
// earlier position: what it held past it is most often asked for again. With forks a stream also keeps its window
// at up to `kept` of its positions, a ring of the place's each: its requests' ends and the positions other prompts
// left it at. A request that holds no stream whole then starts a stream of its own from the furthest kept position
// of any stream that its ids share: the rows to there are a copy the chips make of the other stream's, in the pass
// of its first segment, and the window there is the other's ring. A request that shares none starts from position
// 0. A new stream keeps its window where its ids leave the stream they share most with, so the next prompt that
// leaves there copies and runs nothing twice. A pass's copies count among its segments, which a chip's table of
// them holds together. A stream takes a free place, or with `replace` that of the stream
// unused longest with no rows waiting, once that place's last segment is `lag` passes back (its passes have left
// the chips); its pages come of a pool that the streams unused longest give theirs back to; with neither the
// request is not run. A stream's pages are the pool's by number, in its tokens' order, and a pass brings the table
// of each place whose stream's pages changed before its rows: a page a stream gave back is another's only in later
// passes, so chips that run the passes in order never see it as two streams' at once. A place's table is
// another stream's only `lag` passes after the place's last segment and the last copy of its rows, and its `after`
// is the later of the two. A pass takes the waiting streams'
// rows in their order, a segment a place, a segment ending where a ring is kept, and what the last passes lack is the
// filler's: a stream of its own in the last place, which also has the two passes after the last request's whole and
// starts over where its tokens end.
//
// With `aged` rows a pass takes the waiting streams' rows short first instead: the stream with the fewest rows left
// to lay before the others, so a turn of a few rows does not wait behind a cold prompt's passes, while `aged` rows
// and a segment of every pass stay for the stream that has waited longest, which so goes on whatever comes.
//
// With `host` tokens of room off the chips, a stream that gives its place or pages up `lag` passes after its last
// segment is spilled: the host reads its caches and its kept windows before the pass that takes them, and keeps
// them by a number while they fit, those unused longest dropped first. A request that shares more with a spilled
// stream of its key than with any on the chips starts a stream from the furthest kept position they share, its
// caches to there and its window written back by the host before the pass of its first segment (a restore); one
// that ends at such a position has nothing to run.
//
// With a `gap` the requests are not asked in their order but as their sessions would send them: a key's next
// request once its last one's rows are laid and `gap` passes more have gone by (its reply and its user's pause),
// the keys in turn. A pass with no request ready is the filler's.
//
// NpfReplayStore is the store a server feeds, a request at a time and a pass at a time, told which passes have left
// the chips. npf_replay is that store fed a whole list: a request once nothing waits, a pass gone once it is the lag
// back.

#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <deque>
#include <fstream>
#include <map>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

// tt-lab npf-replay IDS COPIES KEYS PLACES KEPT FORKS POOL ROWS MARGIN MOST: a file's requests as passes, counted
// (npf_replay.cpp).
int npf_replay_main(int argc, char **argv);

constexpr uint32_t npf_replay_kept_most = 8u;
// The rings a place has for a stream of `kept` kept positions: one each, one more for a position kept past them
// while another stream's copy still takes it, the one its rows' last segment left and the one the next leaves.
constexpr uint32_t npf_replay_rings(uint32_t kept) {
    return kept + 3u;
}

struct NpfReplayLimits {
    uint32_t places;        // Streams at once, the filler's among them.
    uint32_t kept;          // The positions a stream keeps its window at, its end among them; 1 without forks.
    bool replace;           // Whether a request with no place free takes the place of the stream unused longest.
    bool forks;             // Whether a request starts from a copy of another stream's rows.
    uint32_t lag;           // The passes after a place's last segment before another stream takes the place.
    uint32_t pass_rows;     // A pass's rows, whole chunks.
    uint32_t pass_segments; // A pass's segments at most.
    uint32_t chunk;         // A stream's end is whole chunks of this many tokens.
    uint32_t margin;        // The tokens before a prompt's end that are left to decode's tail with its last chunk's.
    uint32_t most_tokens;   // A stream's tokens at most.
    uint32_t page;          // A stream's tokens are whole pages of this many of the pool's.
    uint64_t pool;          // The tokens of all the streams' pages at most, the filler's apart.
    uint64_t host;          // The tokens of the spilled streams' pages at most; 0: a stream given up is lost.
    uint32_t gap;           // The passes from a key's request's last rows to its next request; 0: in the given order.
    // A pass's rows kept for the stream that has waited longest, whole chunks, the others' rows then the fewest
    // left first; 0: the waiting streams' rows in their order.
    uint32_t aged;
};

// A request's end: the positions of its `count` ids that a stream holds, whole chunks, `margin` ids or more left to
// decode's tail with the step's token among them; 0: all of it is the tail's.
constexpr uint32_t npf_replay_request_end(uint32_t count, uint32_t margin, uint32_t chunk) {
    return count > margin ? (count - margin) / chunk * chunk : 0u;
}

struct NpfReplayRequest {
    uint32_t key;
    const int32_t *ids;
    uint32_t count;
};

// A pass's segment: the window it takes is a ring of the place `from` (its own, or the stream's it was copied of)
// and the one it leaves a ring of its own.
struct NpfReplaySegment {
    uint32_t place, rows, position;
    uint32_t from, ring, ring_out;
};
// Tokens a pass's segments read that the place does not hold: `count` of them from position `from`. With `again`
// the passes before read other tokens there, so they are written once those passes' are taken.
struct NpfReplayWrite {
    uint32_t place, from, count;
    const int32_t *ids;
    bool again;
};
// The caches of place `from`'s first `tokens` positions to place `to`, on every chip before the pass's rows.
struct NpfReplayCopy {
    uint32_t from, to, tokens;
};
// A place's page table, the chips' before the pass's rows: the pool's pages its stream holds, in its tokens' order.
// A table that grows keeps the pages it had, the first `kept` of them, which the chips hold already; a stream's
// first table keeps none. With `after` the place held another stream until the pass before pass `after`, its
// last segment's or the last copy's of its rows: every chip has to be past that pass before the table is written.
struct NpfReplayTable {
    uint32_t place;
    std::vector<uint32_t> pages;
    uint32_t after;
    uint32_t kept;
};
// A stream the host takes off the chips before the pass's tables, to keep as number `id`: place `place`'s caches
// in the pages it held, and its windows at its kept positions, each a ring of the place. Every chip has to be
// past the pass before pass `after`, the last with its rows.
struct NpfReplaySpill {
    uint32_t place, id, after;
    std::vector<uint32_t> pages;
    std::vector<std::pair<uint32_t, uint32_t>> kept; // A position and its ring.
};
// Spilled stream `id`'s caches of its first `tokens` positions and its window there, which the host writes to
// place `place`'s pages (the pass's table of it) and its ring `ring` before the pass's tables, once every chip is
// past the pass before pass `after`: the last with rows of a stream that held one of those pages.
struct NpfReplayRestore {
    uint32_t place, id, tokens, ring, after;
};
struct NpfReplayPass {
    std::vector<NpfReplaySegment> segments;
    std::vector<NpfReplayWrite> writes;
    std::vector<NpfReplayCopy> copies;
    std::vector<NpfReplayTable> tables;
    std::vector<NpfReplaySpill> spills = {};
    std::vector<NpfReplayRestore> restores = {};
    // The spilled streams the host gives up once the pass's restores are made.
    std::vector<uint32_t> drops = {};
};

// A position a stream keeps its window at.
struct NpfReplayEnd {
    uint32_t end;
    uint32_t ring; // Once the stream's rows reach it.
    uint32_t uses; // The requests that went on from it, and one if another prompt left the stream here.
    // The streams copied of it whose first segment is not laid, or laid in the pass being laid, and the readers that
    // hold it (NpfReplayStore::hold).
    uint32_t pins;
};
struct NpfReplayStream {
    uint32_t key;
    const int32_t *ids; // The last request's that went on from it: the stream's to its end.
    uint32_t next;      // Tokens laid in passes.
    uint32_t from;      // The place whose ring has its window at `next`: its own but before a copy's first segment.
    uint32_t ring;      // That ring.
    uint32_t copied;    // The tokens its first segment's pass copies of place `from`; 0: none.
    uint32_t forked;    // The tokens its rows began past, a copy of another stream's or the host's restore; 0: none.
    uint32_t restored;  // The tokens the host writes back with its first segment's pass; 0: none.
    uint32_t spilled;   // The spilled stream those are of.
    uint32_t used;      // The count of requests at its last one.
    uint32_t wrote;     // Its tokens are to be written from here with its next segment; UINT32_MAX: none.
    uint32_t ends;
    NpfReplayEnd end[npf_replay_kept_most + 1u]; // Rising; its rows go to the last.
    std::vector<uint64_t> chain;                 // The hashes of its tokens to each chunk's end, to its last end.
    std::vector<uint32_t> pages;                 // The pool's pages it holds, to its last end.
};

struct NpfReplayCounts {
    uint64_t requests, tokens;
    uint64_t resumed, resumed_tokens;    // Requests that went on from a stream's kept position, and the tokens to it.
    uint64_t forked, forked_tokens;      // Those that started from a copy of a stream's rows, and the tokens copied.
    uint64_t started, replaced;          // Requests that started from position 0; the streams that gave places up.
    uint64_t rows;                       // Tokens the requests' passes run, the filler's apart.
    uint64_t short_requests;             // Requests under a chunk and the margin: all decode's tail.
    uint64_t long_requests, long_tokens; // Past most_tokens: not run.
    uint64_t unplaced_requests, unplaced_tokens; // No place or pages to take: not run.
    uint64_t spilled, spilled_tokens;            // Streams the host took off the chips, and their tokens.
    uint64_t restored,
        restored_tokens; // Requests that started from a spilled stream's kept position, and the tokens to it.
    uint64_t dropped;    // Spilled streams the host gave up for room.
};

struct NpfReplayed {
    std::vector<NpfReplayPass> passes;
    std::vector<NpfReplayStream> streams; // By place, as the passes leave them. The last is the filler's.
    NpfReplayCounts counts;
};

// The requests of an ids file (tt-lab npf-ids; npf_ids.cpp's layout at ids_magic): `words` is the file,
// a request's ids lie in it.
struct NpfIdsFile {
    std::vector<int32_t> words;
    std::vector<NpfReplayRequest> requests;
};
inline NpfIdsFile npf_read_ids(const std::string &path) {
    constexpr std::string_view magic = "DSV41IDS";
    NpfIdsFile file;
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    const std::streamoff bytes = in.tellg();
    if (!in || bytes < 16 || bytes % 4) {
        throw std::runtime_error("npf replay: " + path + " is no ids file");
    }
    file.words.resize(size_t(bytes) / 4u);
    in.seekg(0);
    in.read((char *)file.words.data(), bytes);
    if (!in || std::memcmp(file.words.data(), magic.data(), magic.size()) != 0 || file.words[2] != 1) {
        throw std::runtime_error("npf replay: " + path + " is not of the magic DSV41IDS, version 1");
    }
    size_t at = 4;
    for (int32_t record = 0; record < file.words[3]; ++record) {
        const bool headed = at + 2u <= file.words.size();
        const uint32_t count = headed ? uint32_t(file.words[at + 1u]) : 0u;
        if (!headed || count == 0u || at + 2u + count > file.words.size()) {
            throw std::runtime_error("npf replay: " + path + "'s record " + std::to_string(record) + " passes its end");
        }
        file.requests.push_back({uint32_t(file.words[at]), file.words.data() + at + 2u, count});
        at += 2u + count;
    }
    return file;
}

// The file's requests in the order they are asked: a request of each key in turn, a key's in the file's order.
inline std::vector<NpfReplayRequest> npf_requests_in_turn(const std::vector<NpfReplayRequest> &requests) {
    std::map<uint32_t, std::vector<NpfReplayRequest>> by_key;
    for (const NpfReplayRequest &r : requests) {
        by_key[r.key].push_back(r);
    }
    std::vector<NpfReplayRequest> in_turn;
    for (size_t round = 0; in_turn.size() < requests.size(); ++round) {
        for (const auto &[key, own] : by_key) {
            if (round < own.size()) {
                in_turn.push_back(own[round]);
            }
        }
    }
    return in_turn;
}

// The hashes of a prompt's tokens to the end of each of its whole chunks.
inline void npf_replay_chain(std::vector<uint64_t> &chain, const int32_t *ids, uint32_t count, uint32_t chunk) {
    chain.resize(count / chunk);
    uint64_t hash = 0x9E3779B97F4A7C15ull;
    for (uint32_t at = 0; at < uint32_t(chain.size()) * chunk; ++at) {
        hash = (hash ^ uint32_t(ids[at])) * 0xFF51AFD7ED558CCDull;
        hash ^= hash >> 29;
        chain[at / chunk] = hash;
    }
}
// The chunks two prompts share from their first: a chain's hash is of all the tokens before it.
inline uint32_t npf_replay_shared(const std::vector<uint64_t> &a, const std::vector<uint64_t> &b) {
    uint32_t low = 0, high = uint32_t(std::min(a.size(), b.size()));
    while (low < high) {
        const uint32_t middle = (low + high + 1u) / 2u;
        if (a[middle - 1u] == b[middle - 1u]) {
            low = middle;
        } else {
            high = middle - 1u;
        }
    }
    return low;
}

// A stream's last end, where its rows go.
inline uint32_t npf_replay_end(const NpfReplayStream &s) {
    return s.ends ? s.end[s.ends - 1u].end : 0u;
}
// A ring of a stream's place that holds none of its windows: not its rows' last, nor a kept position's they have
// reached.
inline uint32_t npf_replay_free_ring(const NpfReplayStream &s, uint32_t place, uint32_t kept) {
    uint32_t held = s.next && s.from == place ? 1u << s.ring : 0u;
    for (uint32_t i = 0; i < s.ends; ++i) {
        held |= s.end[i].end <= s.next ? 1u << s.end[i].ring : 0u;
    }
    uint32_t ring = 0;
    while (ring < npf_replay_rings(kept) && (held >> ring & 1u)) {
        ++ring;
    }
    if (ring == npf_replay_rings(kept)) {
        throw std::logic_error("npf replay: a place's rings are all held");
    }
    return ring;
}
// Drops kept positions before a stream's last, those least gone on from first and of them the lowest, until it
// keeps `kept`; one another stream's copy still takes stays.
inline void npf_replay_keep(NpfReplayStream &s, uint32_t kept) {
    while (s.ends > kept) {
        uint32_t drop = s.ends;
        for (uint32_t i = 0; i + 1u < s.ends; ++i) {
            const bool less = drop == s.ends || s.end[i].uses < s.end[drop].uses;
            drop = s.end[i].pins == 0u && less ? i : drop;
        }
        if (drop == s.ends) {
            return;
        }
        std::copy(s.end + drop + 1u, s.end + s.ends, s.end + drop);
        --s.ends;
    }
}

// What a request did at a store, by NpfReplayCounts' kinds.
enum class NpfReplayAdmit : uint32_t {
    resumed,
    forked,
    started,
    restored,
    short_request,
    long_request,
    unplaced,
};
// A request as a store took it. Its rows are laid once the `next` of its place's stream has reached its end.
struct NpfReplayAdmitted {
    NpfReplayAdmit did;
    uint32_t place; // Its stream's; UINT32_MAX: it is not run, or is a spilled stream's as the host keeps it.
    uint32_t held;  // The tokens it went on from.
    uint32_t end;
};

// A pass as a store lays it: NpfReplayPass, its tables' and spills' pages and kept positions in the pass's own room,
// good until the store closes its next pass. A write's ids are the store's copy of its place's stream's, good until
// the pass has left the chips.
struct NpfReplayLaidTable {
    uint32_t place;
    std::span<const uint32_t> pages;
    uint32_t after;
    uint32_t kept;
};
struct NpfReplayLaidSpill {
    uint32_t place, id, after;
    std::span<const uint32_t> pages;
    std::span<const std::pair<uint32_t, uint32_t>> kept;
};
struct NpfReplayLaid {
    uint32_t number; // The store's passes count from 0.
    std::vector<NpfReplaySegment> segments;
    std::vector<NpfReplayWrite> writes;
    std::vector<NpfReplayCopy> copies;
    std::vector<NpfReplayLaidTable> tables;
    std::vector<NpfReplayLaidSpill> spills;
    std::vector<NpfReplayRestore> restores;
    std::vector<uint32_t> drops;
    std::vector<uint32_t> pages;                     // The tables' and the spills'.
    std::vector<std::pair<uint32_t, uint32_t>> kept; // The spills'.
};

// A stream the host keeps off the chips: its kept positions, rising, and its chain's hash at each.
// `pins` are the requests that start from it whose restores are not laid: it stays while it has any.
struct NpfReplaySpilled {
    uint32_t key, id, used, pins;
    uint32_t ends;
    uint32_t end[npf_replay_kept_most + 1u];
    uint64_t hash[npf_replay_kept_most + 1u];
};
// Whether a prompt's chain holds a spilled stream to its kept position `i`: a chain's hash is of all the tokens
// before it.
inline bool npf_replay_holds(const std::vector<uint64_t> &chain, const NpfReplaySpilled &kept, uint32_t i,
                             uint32_t chunk) {
    const uint32_t chunks = kept.end[i] / chunk;
    return chunks <= chain.size() && chain[chunks - 1u] == kept.hash[i];
}

// The store a request at a time and a pass at a time, as a server feeds it: admit takes a request, lay puts the
// next waiting stream's segment in the pass being laid, close ends that pass with the filler's rows, and leave says
// which passes have left the chips, in place of the limits' lag. It asks for nothing: the limits' gap is not its
// own. All its memory is taken when it is made and no call after allocates. The filler's place is the limits' last,
// and its tokens are the feeder's to write before the first pass. hold keeps a stream's kept position for a reader
// of its state there, and filler_over starts the filler's rows over.
struct NpfReplayStore {
    static constexpr uint32_t none = UINT32_MAX;
    const NpfReplayLimits limits;
    const uint32_t chunk = limits.chunk, filler_place = limits.places - 1u;
    NpfReplayCounts counts{};
    // By place, the filler's apart. `opened` is one past the last place a stream has taken.
    std::vector<NpfReplayStream> streams;
    uint32_t opened = 0;
    // The store's own copy of each place's stream's ids, which a request's caller need not keep: `places` times
    // `most_tokens` ids of 4 bytes, 402,653,184 bytes (384 MiB) at the bench's 1,024 places of 98,304 tokens.
    std::vector<int32_t> ids;
    // A place's last pass with a segment, its last pass with a segment or a copy of its rows, and the positions the
    // passes have laid there.
    std::vector<uint32_t> stamps, used, reach;
    // The pool's pages no stream holds, the lowest last. And by place: whether its table goes with its stream's
    // next segment, and whether the stream is not the one its last segment was of.
    std::vector<uint32_t> spare;
    std::vector<uint8_t> untabled, moved;
    std::vector<uint32_t> tabled;
    // The places with rows to lay, the first in first, and those the pass being laid leaves to the next.
    std::vector<uint32_t> waiting, later;
    // By place: the count of requests when its stream began to wait. And whether the pass being laid has given the
    // stream that has waited longest its segment.
    std::vector<uint32_t> since;
    bool aged_laid = false;
    // The kept positions a laid copy took, each its place and its position: no longer taken once the pass is laid.
    std::vector<std::pair<uint32_t, uint32_t>> taken;
    // The streams the host keeps off the chips, and the tokens of their pages.
    std::vector<NpfReplaySpilled> spilled;
    uint64_t host_held = 0;
    uint32_t spills = 0;
    // By page of the pool: the pass after the last with rows of a stream that held it.
    std::vector<uint32_t> quiet;
    // The chain of the request being admitted.
    std::vector<uint64_t> chain;
    // The pass being laid and the last one closed, and the rows the first still lacks.
    NpfReplayLaid pass{}, closed{};
    uint32_t rows_left = limits.pass_rows;
    // The passes that have left the chips: those before it.
    uint32_t left = 0;
    // The filler's stream, its prompt's whole chunks a stream holds, the positions its rows have reached and its
    // segments so far.
    NpfReplayStream filler{};
    uint32_t filler_room = 0, filler_reach = 0, filler_turns = 0;

    NpfReplayStore(const NpfReplayLimits &limits_in, const NpfReplayRequest &filler_in) : limits(limits_in) {
        if (limits.places < 2u || chunk == 0u || limits.pass_rows == 0u || limits.pass_rows % chunk ||
            limits.pass_segments < 2u || limits.most_tokens % chunk || limits.kept == 0u ||
            limits.kept > npf_replay_kept_most || limits.page == 0u || limits.page % chunk ||
            (!limits.forks && limits.kept != 1u) || limits.aged % chunk || limits.aged >= limits.pass_rows) {
            throw std::invalid_argument("npf replay: two places or more, passes, pages and streams of whole chunks, "
                                        "two segments or more a pass, 1 to " +
                                        std::to_string(npf_replay_kept_most) +
                                        " kept positions, 1 without forks, and aged rows of whole chunks under a pass");
        }
        filler_room = std::min(limits.most_tokens, filler_in.count) / chunk * chunk;
        if (filler_room < limits.pass_rows) {
            throw std::runtime_error("npf replay: the filler's prompt of " + std::to_string(filler_in.count) +
                                     " tokens, a stream's " + std::to_string(limits.most_tokens) +
                                     " at most, is under a pass");
        }
        const uint32_t most_pages = uint32_t(pages(limits.most_tokens) / limits.page);
        const uint32_t pool_pages = uint32_t(limits.pool / limits.page);
        // A pass spills a place once at most. The host keeps the streams its room holds, and past it those a
        // restore waits on: one a place, the one being admitted and the one being spilled.
        const size_t pass_spills = limits.host ? filler_place : 0u;
        const size_t most_spilled = limits.host ? size_t(limits.host / limits.page) + limits.places + 2u : 0u;
        streams.resize(filler_place);
        for (uint32_t place = 0; place < filler_place; ++place) {
            streams[place].chain.reserve(limits.most_tokens / chunk);
            streams[place].pages.reserve(most_pages);
            empty(place);
        }
        ids.resize(size_t(limits.places) * limits.most_tokens);
        stamps.assign(filler_place, none);
        used.assign(filler_place, none);
        reach.assign(filler_place, 0u);
        spare.resize(pool_pages);
        std::iota(spare.rbegin(), spare.rend(), 0u);
        untabled.assign(filler_place, false);
        moved.assign(filler_place, false);
        tabled.assign(filler_place, 0u);
        waiting.reserve(filler_place);
        later.reserve(filler_place);
        since.assign(filler_place, 0u);
        taken.reserve(limits.pass_segments);
        spilled.reserve(most_spilled);
        quiet.resize(pool_pages);
        chain.reserve(limits.most_tokens / chunk);
        for (NpfReplayLaid *laid : {&pass, &closed}) {
            laid->segments.reserve(limits.pass_segments);
            laid->writes.reserve(limits.pass_segments);
            laid->copies.reserve(limits.pass_segments);
            laid->tables.reserve(limits.pass_segments);
            laid->spills.reserve(pass_spills);
            laid->restores.reserve(limits.pass_segments);
            laid->drops.reserve(most_spilled + pass_spills);
            laid->pages.reserve((limits.pass_segments + pass_spills) * most_pages);
            laid->kept.reserve(pass_spills * (npf_replay_kept_most + 1u));
        }
        // Its pages are the ones after the pool's, its table the chips' from its first segment.
        filler = {filler_in.key, ids_of(filler_place), 0u, filler_place, 0u, 0u, 0u, 0u, 0u, 0u, none, 1u, {}, {}, {}};
        filler.pages.resize((filler_room + limits.page - 1u) / limits.page);
        std::iota(filler.pages.begin(), filler.pages.end(), pool_pages);
        std::copy(filler_in.ids, filler_in.ids + filler_room, ids_of(filler_place));
    }
    NpfReplayStore(const NpfReplayStore &) = delete;

    int32_t *ids_of(uint32_t place) {
        return ids.data() + size_t(place) * limits.most_tokens;
    }
    // A place with no stream. Its chain's and its pages' room stays the place's.
    void empty(uint32_t place) {
        NpfReplayStream &s = streams[place];
        s.chain.clear();
        s.pages.clear();
        s = {none, nullptr, 0u, place, 0u, 0u, 0u, 0u, 0u, 0u, none, 0u, {}, std::move(s.chain), std::move(s.pages)};
    }
    auto spilled_of(uint32_t id) {
        return std::ranges::find(spilled, id, &NpfReplaySpilled::id);
    }
    uint64_t pages(uint32_t tokens) const {
        return uint64_t((tokens + limits.page - 1u) / limits.page) * limits.page;
    }
    // A stream's pages in the room of the pass being laid.
    std::span<const uint32_t> own_pages(const std::vector<uint32_t> &of) {
        if (pass.pages.size() + of.size() > pass.pages.capacity()) {
            throw std::logic_error("npf replay: a pass's tables and spills pass its room for their pages");
        }
        pass.pages.insert(pass.pages.end(), of.begin(), of.end());
        return {pass.pages.end() - ptrdiff_t(of.size()), of.size()};
    }
    // Whether a stream has no rows waiting and no copy to make or to be taken of it.
    bool idle(const NpfReplayStream &s) const {
        bool pinned = s.copied != 0u;
        for (uint32_t i = 0; i < s.ends; ++i) {
            pinned = pinned || s.end[i].pins != 0u;
        }
        return s.next == npf_replay_end(s) && !pinned;
    }
    // Whether a place's last segment, and the last copy of its rows, are before the pass being laid and, with
    // `gone`, in a pass that has left the chips. Gone, another stream may take the place: a chip that has yet to
    // make the copy reads the place's table for it. Its pages are another's from the pass after.
    bool behind(uint32_t place, bool gone) const {
        return used[place] == none || used[place] < (gone ? left : pass.number);
    }
    // The stream unused longest that has rows and is idle, but those of `keep`; none: no such stream.
    uint32_t oldest(const uint32_t keep[2], bool takes_place) const {
        uint32_t place = none;
        for (uint32_t at = 0; at < streams.size(); ++at) {
            const NpfReplayStream &s = streams[at];
            const bool may = s.ends != 0u && idle(s) && at != keep[0] && at != keep[1] && behind(at, takes_place);
            place = may && (place == none || s.used < streams[place].used) ? at : place;
        }
        return place;
    }
    // The host takes place `place`'s stream off the chips: every chip is past its rows. A spilled stream it holds
    // whole goes, and then those unused longest while the host's room is passed.
    void spill(uint32_t place) {
        const NpfReplayStream &s = streams[place];
        if (pass.spills.size() == pass.spills.capacity()) {
            throw std::logic_error("npf replay: a pass spills more streams than the store has places");
        }
        std::erase_if(spilled, [&](const NpfReplaySpilled &old) {
            const bool within =
                old.key == s.key && old.pins == 0u && npf_replay_holds(s.chain, old, old.ends - 1u, chunk);
            host_held -= within ? pages(old.end[old.ends - 1u]) : 0u;
            if (within) {
                pass.drops.push_back(old.id);
            }
            return within;
        });
        NpfReplaySpilled kept{s.key, spills++, s.used, 1u, s.ends, {}, {}};
        const size_t first = pass.kept.size();
        for (uint32_t i = 0; i < s.ends; ++i) {
            pass.kept.push_back({s.end[i].end, s.end[i].ring});
            kept.end[i] = s.end[i].end;
            kept.hash[i] = s.chain[s.end[i].end / chunk - 1u];
        }
        host_held += pages(npf_replay_end(s));
        ++counts.spilled;
        counts.spilled_tokens += npf_replay_end(s);
        pass.spills.push_back(
            {place, kept.id, used[place] + 1u, own_pages(s.pages), {pass.kept.data() + first, s.ends}});
        spilled.push_back(kept);
        // Those unused longest go while the room is passed, but the new one and those a restore waits on.
        while (host_held > limits.host) {
            const auto unused = std::ranges::min_element(
                spilled, {}, [&](const NpfReplaySpilled &old) { return old.pins ? none : old.used; });
            if (unused->pins != 0u) {
                break;
            }
            host_held -= pages(unused->end[unused->ends - 1u]);
            pass.drops.push_back(unused->id);
            spilled.erase(unused);
            ++counts.dropped;
        }
        --spilled.back().pins;
    }
    void give_up(uint32_t place) {
        if (limits.host != 0u && behind(place, true)) {
            spill(place);
        }
        for (uint32_t page : streams[place].pages) {
            quiet[page] = used[place] == none ? 0u : used[place] + 1u;
        }
        spare.insert(spare.end(), streams[place].pages.rbegin(), streams[place].pages.rend());
        empty(place);
        moved[place] = true;
        ++counts.replaced;
    }
    // Room in the pool for `more` tokens of pages: the streams unused longest give theirs back, but `keep`'s.
    bool pooled(uint64_t more, const uint32_t keep[2]) {
        uint64_t held = more;
        for (const NpfReplayStream &s : streams) {
            held += pages(npf_replay_end(s));
        }
        while (held > limits.pool) {
            const uint32_t place = limits.replace ? oldest(keep, false) : none;
            if (place == none) {
                return false;
            }
            held -= pages(npf_replay_end(streams[place]));
            give_up(place);
        }
        return true;
    }
    // A place for a new stream: the first that holds none, else that of the stream unused longest.
    uint32_t place_for(const uint32_t keep[2]) {
        for (uint32_t at = 0; at < streams.size(); ++at) {
            if (streams[at].ends == 0u && streams[at].next == 0u && behind(at, true)) {
                opened = std::max(opened, at + 1u);
                return at;
            }
        }
        const uint32_t place = limits.replace ? oldest(keep, true) : none;
        if (place != none) {
            give_up(place);
        }
        return place;
    }
    // Where a request's ids meet the streams of its key: the stream of place `place` at its kept position `from`,
    // its `index` there and `whole` its last end; the most they share with any stream; and the spilled stream
    // `spilled_at` in the chips' streams' place where one shares further. none: no stream.
    struct Met {
        uint32_t place, from, index, most, spilled_at;
        bool whole;
    };
    // A request of end `end` as the streams are now. Its chain is left in `chain`.
    Met meet(const NpfReplayRequest &r, uint32_t end) {
        npf_replay_chain(chain, r.ids, end, chunk);
        // Of the streams of its key: the furthest kept position its ids share (`from` of the stream `place`, its
        // `index` there), a stream's last end before another's earlier position, and the most they share at all.
        // A copy is of rows the passes have laid.
        uint32_t place = none, from = 0u, index = 0u, most = 0u;
        bool whole = false;
        for (uint32_t at = 0; at < streams.size(); ++at) {
            const NpfReplayStream &s = streams[at];
            if (s.key != r.key || s.ends == 0u) {
                continue;
            }
            const uint32_t shared = npf_replay_shared(chain, s.chain) * chunk;
            most = std::max(most, shared);
            for (uint32_t i = 0; i < s.ends; ++i) {
                const NpfReplayEnd &e = s.end[i];
                const bool last = i + 1u == s.ends, longer = e.end > from || (e.end == from && last && !whole);
                const bool there = last || (limits.forks && e.end <= s.next);
                if (e.end <= shared && longer && there) {
                    place = at;
                    from = e.end;
                    index = i;
                    whole = last;
                }
            }
        }
        // Of the spilled streams of its key: the furthest kept position its ids share, past the chips' own.
        uint32_t spilled_at = none;
        for (uint32_t at = 0; at < spilled.size(); ++at) {
            const NpfReplaySpilled &kept = spilled[at];
            for (uint32_t i = 0; i < kept.ends; ++i) {
                const bool further = kept.key == r.key && kept.end[i] > from && npf_replay_holds(chain, kept, i, chunk);
                spilled_at = further ? at : spilled_at;
                from = further ? kept.end[i] : from;
            }
        }
        const bool restores = spilled_at != none;
        return {restores ? none : place, from, index, most, spilled_at, whole && !restores};
    }
    // The place of the stream a request would end on as the streams are now: the one it goes on in from its last
    // end, or whose kept position is its own end. none: it would start a stream in a place of its own, from
    // nothing, a copy or a restore, or run nothing. Changes no stream and no count (NpfLive's one unread request a
    // stream).
    uint32_t ends_on(const NpfReplayRequest &r) {
        const uint32_t end = npf_replay_request_end(r.count, limits.margin, chunk);
        if (end == 0u || end > limits.most_tokens) {
            return none;
        }
        const Met met = meet(r, end);
        return met.whole || met.from == end ? met.place : none;
    }
    // A request, among the passes whenever it comes: what it did, by the streams as they are now.
    NpfReplayAdmitted admit(const NpfReplayRequest &r) {
        const uint32_t end = npf_replay_request_end(r.count, limits.margin, chunk);
        ++counts.requests;
        counts.tokens += r.count;
        if (end == 0u) {
            ++counts.short_requests;
            return {NpfReplayAdmit::short_request, none, 0u, end};
        }
        if (end > limits.most_tokens) {
            ++counts.long_requests;
            counts.long_tokens += r.count;
            return {NpfReplayAdmit::long_request, none, 0u, end};
        }
        const Met met = meet(r, end);
        const uint32_t from = met.from, index = met.index, most = met.most, spilled_at = met.spilled_at;
        const bool whole = met.whole, restores = spilled_at != none;
        uint32_t place = met.place;
        const uint32_t restored_of = restores ? spilled[spilled_at].id : none;
        if (restores) {
            spilled[spilled_at].used = uint32_t(counts.requests);
        }
        // The host hands on a spilled stream's caches at a kept position as they are: nothing to lay.
        if (restores && from == end) {
            ++counts.restored;
            counts.restored_tokens += from;
            return {NpfReplayAdmit::restored, none, from, end};
        }
        // A request that ends at a kept position has its caches and its window there: nothing to lay.
        if (place != none && !whole && from == end) {
            ++counts.resumed;
            counts.resumed_tokens += from;
            ++streams[place].end[index].uses;
            streams[place].used = uint32_t(counts.requests);
            return {NpfReplayAdmit::resumed, place, from, end};
        }
        const bool forks = place != none && !whole, starts = place == none && !restores;
        const uint32_t parent = place;
        uint32_t keep[2] = {place, none};
        // The spilled stream it starts from stays until its restore is laid.
        if (restores) {
            ++spilled[spilled_at].pins;
        }
        const uint64_t more = whole ? pages(end) - pages(npf_replay_end(streams[place])) : pages(end);
        if (!whole) {
            place = place_for(keep);
        }
        keep[1] = place;
        const bool placed = place != none && pooled(more, keep);
        if (!placed && restores) {
            --spilled_of(restored_of)->pins;
        }
        if (!placed) {
            ++counts.unplaced_requests;
            counts.unplaced_tokens += r.count;
            return {NpfReplayAdmit::unplaced, none, 0u, end};
        }
        NpfReplayStream &s = streams[place];
        const bool was_idle = s.next == npf_replay_end(s);
        for (uint64_t held = s.pages.size() * uint64_t(limits.page); held < pages(end); held += limits.page) {
            s.pages.push_back(spare.back());
            spare.pop_back();
            untabled[place] = true;
        }
        counts.started += starts;
        counts.resumed += whole;
        counts.resumed_tokens += whole ? from : 0u;
        counts.forked += forks;
        counts.forked_tokens += forks ? from : 0u;
        // What the stream was still to lay is counted again with its new end.
        counts.rows -= npf_replay_end(s) - s.next;
        if (forks) {
            NpfReplayEnd &kept = streams[parent].end[index];
            ++kept.uses;
            ++kept.pins;
            streams[parent].used = uint32_t(counts.requests);
            s.next = from;
            s.from = parent;
            s.ring = kept.ring;
            s.copied = from;
            s.forked = from;
        }
        counts.restored += restores;
        counts.restored_tokens += restores ? from : 0u;
        if (restores) {
            s.next = from;
            s.from = place;
            s.ring = 0u;
            s.restored = from;
            s.forked = from;
            s.spilled = restored_of;
        }
        if (whole) {
            ++s.end[s.ends - 1u].uses;
        }
        // Where its ids leave the stream they share most with, a kept position of its own.
        if (!whole && limits.kept > 1u && most > from && most < end) {
            s.end[s.ends++] = {most, 0u, 1u, 0u};
        }
        if (end > from) {
            s.end[s.ends++] = {end, 0u, 0u, 0u};
            s.wrote = std::min(s.wrote, from - std::min(from, 3u));
        }
        npf_replay_keep(s, limits.kept);
        counts.rows += end - s.next;
        s.key = r.key;
        s.ids = ids_of(place);
        std::copy(r.ids, r.ids + end, ids_of(place));
        std::swap(s.chain, chain);
        s.used = uint32_t(counts.requests);
        if (was_idle && s.next < end) {
            waiting.push_back(place);
            since[place] = uint32_t(counts.requests);
        }
        const NpfReplayAdmit did = whole    ? NpfReplayAdmit::resumed
                                   : forks  ? NpfReplayAdmit::forked
                                   : starts ? NpfReplayAdmit::started
                                            : NpfReplayAdmit::restored;
        return {did, place, from, end};
    }
    // Whether the pass being laid has rows to lay and room for a segment, with forks its copy, and the filler's.
    bool room() const {
        const uint32_t more = limits.forks ? 3u : 2u;
        return rows_left != 0u && pass.segments.size() + pass.copies.size() + more <= limits.pass_segments;
    }
    // Whether a stream waits to be laid in the pass being laid: one it leaves to the next pass does not.
    bool waits() const {
        return !waiting.empty();
    }
    // The waiting stream the pass being laid takes next, where it waits, and the rows it may take of the pass.
    struct Turn {
        size_t at;
        uint32_t rows;
    };
    // Without aged rows the first in. With them the stream with the fewest rows left, of two with as many the one
    // that has waited longer, while the pass keeps the aged rows and a segment for the one that has waited longest;
    // that one's turn takes what the pass has left.
    Turn turn() {
        if (limits.aged == 0u) {
            return {0u, rows_left};
        }
        const auto rows = [&](uint32_t place) { return npf_replay_end(streams[place]) - streams[place].next; };
        size_t oldest = 0, least = 0;
        for (size_t at = 1; at < waiting.size(); ++at) {
            const uint32_t place = waiting[at], best = waiting[least];
            oldest = since[place] < since[waiting[oldest]] ? at : oldest;
            least = rows(place) < rows(best) || (rows(place) == rows(best) && since[place] < since[best]) ? at : least;
        }
        const size_t another = pass.segments.size() + pass.copies.size() + 2u * (limits.forks ? 3u : 2u) - 1u;
        const bool keeps = !aged_laid && least != oldest;
        if (keeps && rows_left > limits.aged && another <= limits.pass_segments) {
            return {least, rows_left - limits.aged};
        }
        aged_laid = true;
        return {keeps ? oldest : least, rows_left};
    }
    // The next waiting stream's segment in the pass being laid (turn), or none of a stream the pass leaves to the
    // next; false when the pass has no room or no stream waits.
    bool lay() {
        if (!room() || !waits()) {
            return false;
        }
        const Turn next = turn();
        const uint32_t place = waiting[next.at];
        waiting.erase(waiting.begin() + ptrdiff_t(next.at));
        NpfReplayStream &s = streams[place];
        // To the first kept position past its rows: its window there is a ring's. A copy's first segment
        // comes in a pass after the one that laid the rows it copies.
        uint32_t to = 0u;
        while (to < s.ends && s.end[to].end <= s.next) {
            ++to;
        }
        const bool held = stamps[place] == pass.number || (s.copied && stamps[s.from] == pass.number);
        const uint32_t rows = held || to == s.ends ? 0u : std::min(s.end[to].end - s.next, next.rows);
        if (rows != 0u) {
            const uint32_t ring_out = npf_replay_free_ring(s, place, limits.kept);
            pass.segments.push_back({place, rows, s.next, s.next ? s.from : place,
                                     s.next ? s.ring : (ring_out + 1u) % npf_replay_rings(limits.kept), ring_out});
            if (s.restored) {
                uint32_t after = 0u;
                for (uint64_t at = 0; at < pages(s.restored) / limits.page; ++at) {
                    after = std::max(after, quiet[s.pages[at]]);
                }
                pass.restores.push_back({place, s.spilled, s.restored, s.ring, after});
                --spilled_of(s.spilled)->pins;
                s.restored = 0u;
            }
            if (s.copied) {
                pass.copies.push_back({s.from, place, s.copied});
                taken.push_back({s.from, s.copied});
                used[s.from] = pass.number;
                s.copied = 0u;
            }
            if (untabled[place]) {
                const bool held_before = moved[place] && used[place] != none;
                pass.tables.push_back({place, own_pages(s.pages), held_before ? used[place] + 1u : 0u,
                                       moved[place] ? 0u : tabled[place]});
                tabled[place] = uint32_t(s.pages.size());
                untabled[place] = moved[place] = false;
            }
            if (s.wrote != none) {
                pass.writes.push_back(
                    {place, s.wrote, npf_replay_end(s) - s.wrote, s.ids + s.wrote, s.wrote < reach[place]});
                s.wrote = none;
            }
            stamps[place] = pass.number;
            used[place] = pass.number;
            s.next += rows;
            s.from = place;
            s.ring = ring_out;
            s.end[to].ring = s.next == s.end[to].end ? ring_out : s.end[to].ring;
            reach[place] = std::max(reach[place], s.next);
            rows_left -= rows;
        }
        if (s.next < npf_replay_end(s)) {
            later.push_back(place);
        }
        return true;
    }
    // Ends the pass being laid, whatever waits, and begins the next. The filler's rows are what it lacks: its rings
    // two in turn, and where its prompt or a stream's tokens end it starts over from position 0.
    const NpfReplayLaid &close() {
        waiting.insert(waiting.begin(), later.begin(), later.end());
        later.clear();
        for (const auto &[parent, position] : taken) {
            NpfReplayStream &s = streams[parent];
            for (uint32_t i = 0; i < s.ends; ++i) {
                s.end[i].pins -= s.end[i].end == position && s.end[i].pins ? 1u : 0u;
            }
            npf_replay_keep(s, limits.kept);
        }
        taken.clear();
        aged_laid = false;
        if (rows_left != 0u && filler_turns == 0u) {
            pass.tables.push_back({filler_place, own_pages(filler.pages), 0u, 0u});
        }
        if (rows_left != 0u) {
            filler.next = filler.next + rows_left > filler_room ? 0u : filler.next;
            pass.segments.push_back(
                {filler_place, rows_left, filler.next, filler_place, filler.ring, filler.ring ^ 1u});
            filler.next += rows_left;
            filler.ring ^= 1u;
            filler.end[0] = {filler.next, filler.ring, 0u, 0u};
            filler_reach = std::max(filler_reach, filler.next);
            ++filler_turns;
        }
        std::swap(pass, closed);
        pass.number = closed.number + 1u;
        pass.segments.clear();
        pass.writes.clear();
        pass.copies.clear();
        pass.tables.clear();
        pass.spills.clear();
        pass.restores.clear();
        pass.drops.clear();
        pass.pages.clear();
        pass.kept.clear();
        rows_left = limits.pass_rows;
        return closed;
    }
    // The next pass of all that waits and fits, or null when nothing waits.
    const NpfReplayLaid *next_pass() {
        if (!waits()) {
            return nullptr;
        }
        while (lay()) {
        }
        return &close();
    }
    // The filler's next segment starts over from position 0, wherever its rows have reached: what the passes after
    // lay of it is then known before they are laid.
    void filler_over() {
        filler.next = filler_room;
    }
    // Place `place`'s stream's kept position at `end` tokens: its window there is the ring's once its rows reach it.
    NpfReplayEnd &kept_at(uint32_t place, uint32_t end) {
        NpfReplayStream &s = streams.at(place);
        const auto kept = std::find_if(s.end, s.end + s.ends, [&](const NpfReplayEnd &e) { return e.end == end; });
        if (kept == s.end + s.ends) {
            throw std::invalid_argument("npf replay: place " + std::to_string(place) +
                                        "'s stream keeps no position at " + std::to_string(end));
        }
        return *kept;
    }
    // Holds a stream's kept position for a reader of its state there (NpfReplayEnd's pins): until it is released
    // the stream keeps its place, its pages and its window at the position, whatever requests come.
    void hold(uint32_t place, uint32_t end) {
        ++kept_at(place, end).pins;
    }
    void release(uint32_t place, uint32_t end) {
        NpfReplayEnd &kept = kept_at(place, end);
        if (kept.pins == 0u) {
            throw std::logic_error("npf replay: a release of a kept position that is not held");
        }
        --kept.pins;
        npf_replay_keep(streams[place], limits.kept);
    }
    // Every pass before pass `passes` has left the chips: a place whose last one is among them may be another
    // stream's.
    void leave(uint32_t passes) {
        if (passes < left || passes > pass.number) {
            throw std::invalid_argument("npf replay: " + std::to_string(passes) + " passes left the chips, of " +
                                        std::to_string(pass.number) + " laid and " + std::to_string(left) +
                                        " that had left");
        }
        left = passes;
    }
};

// A store's pass as npf_replay returns it, its writes' ids those of `ids` in their order.
inline NpfReplayPass npf_replay_pass(const NpfReplayLaid &laid, const std::vector<const int32_t *> &ids) {
    if (ids.size() != laid.writes.size()) {
        throw std::logic_error("npf replay: a pass's writes are not its ids'");
    }
    NpfReplayPass pass{laid.segments, laid.writes, laid.copies, {}, {}, laid.restores, laid.drops};
    for (size_t at = 0; at < ids.size(); ++at) {
        pass.writes[at].ids = ids[at];
    }
    for (const NpfReplayLaidTable &t : laid.tables) {
        pass.tables.push_back({t.place, {t.pages.begin(), t.pages.end()}, t.after, t.kept});
    }
    for (const NpfReplayLaidSpill &s : laid.spills) {
        pass.spills.push_back(
            {s.place, s.id, s.after, {s.pages.begin(), s.pages.end()}, {s.kept.begin(), s.kept.end()}});
    }
    return pass;
}

// A store and its passes as npf_replay returns them, whoever feeds it: a stream's ids and a write's are the
// request's own, which the caller keeps, in place of the store's copy.
struct NpfReplayFed {
    NpfReplayStore store;
    const NpfReplayRequest filler;
    NpfReplayed out{};
    // By place: the ids of the request its stream's are a copy of. And the ids of the writes of the pass being
    // laid, each the request's when its segment was laid.
    std::vector<const int32_t *> ids, wrote;

    NpfReplayFed(const NpfReplayLimits &limits, const NpfReplayRequest &filler_in)
        : store(limits, filler_in), filler(filler_in), ids(limits.places - 1u, nullptr) {}
    // A request that ends at a kept position of a longer stream leaves that stream its ids.
    NpfReplayAdmitted admit(const NpfReplayRequest &r) {
        const NpfReplayAdmitted did = store.admit(r);
        if (did.place != NpfReplayStore::none && npf_replay_end(store.streams[did.place]) == did.end) {
            ids[did.place] = r.ids;
        }
        return did;
    }
    bool lay() {
        const size_t writes = store.pass.writes.size();
        if (!store.lay()) {
            return false;
        }
        if (store.pass.writes.size() != writes) {
            const NpfReplayWrite &w = store.pass.writes.back();
            wrote.push_back(ids[w.place] + w.from);
        }
        return true;
    }
    void close() {
        out.passes.push_back(npf_replay_pass(store.close(), wrote));
        wrote.clear();
    }
    // The passes once nothing waits, and the streams as they leave them. The filler's rows: what the passes lack,
    // then two passes whole. Its place is the one after the streams'.
    NpfReplayed done() {
        close();
        close();
        const uint32_t places = store.opened;
        const auto renumber = [&](uint32_t &place) { place = place == store.filler_place ? places : place; };
        for (NpfReplayPass &pass : out.passes) {
            for (NpfReplaySegment &g : pass.segments) {
                renumber(g.place);
                renumber(g.from);
            }
            for (NpfReplayTable &t : pass.tables) {
                renumber(t.place);
            }
        }
        out.passes.front().writes.push_back({places, 0u, store.filler_reach, filler.ids, false});
        out.streams.assign(store.streams.begin(), store.streams.begin() + places);
        for (uint32_t place = 0; place < places; ++place) {
            out.streams[place].ids = out.streams[place].ids ? ids[place] : nullptr;
        }
        NpfReplayStream last = store.filler;
        last.ids = filler.ids;
        last.from = places;
        out.streams.push_back(last);
        out.counts = store.counts;
        return std::move(out);
    }
};

// `requests` in their order as passes under `limits`. `filler` is a prompt of the filler's tokens. A request is
// asked once nothing waits and the pass being laid has room, and a pass has left the chips once it is the lag back.
inline NpfReplayed npf_replay(const std::vector<NpfReplayRequest> &requests, const NpfReplayLimits &limits,
                              const NpfReplayRequest &filler) {
    constexpr uint32_t none = UINT32_MAX;
    NpfReplayFed fed(limits, filler);
    const NpfReplayStore &store = fed.store;
    // With a gap, by key: its requests yet to ask, and the pass its next may be asked in; none while its last
    // one's rows are not all laid.
    struct Asker {
        std::deque<const NpfReplayRequest *> asks;
        uint32_t ready = 0u;
    };
    std::vector<Asker> askers;
    for (const NpfReplayRequest &r : requests) {
        askers.resize(limits.gap ? std::max(askers.size(), size_t(r.key) + 1u) : 0u);
        if (limits.gap) {
            askers[r.key].asks.push_back(&r);
        }
    }
    const auto admit = [&](const NpfReplayRequest &r) {
        if (limits.gap) {
            askers[r.key].ready = store.pass.number + limits.gap;
        }
        const NpfReplayAdmitted did = fed.admit(r);
        if (limits.gap && did.place != none && store.streams[did.place].next < did.end) {
            askers[r.key].ready = none;
        }
    };
    // The next request to ask: the next in their order, or with a gap the next key's in turn that is ready; null
    // when none is.
    size_t asked = 0, turn = 0;
    const auto next_ask = [&]() -> const NpfReplayRequest * {
        if (limits.gap == 0u) {
            return asked < requests.size() ? &requests[asked++] : nullptr;
        }
        for (size_t tried = 0; tried < askers.size(); ++tried) {
            Asker &asker = askers[(turn + tried) % askers.size()];
            if (asker.asks.empty() || asker.ready == none || asker.ready > store.pass.number) {
                continue;
            }
            const NpfReplayRequest *r = asker.asks.front();
            asker.asks.pop_front();
            turn = (turn + tried + 1u) % askers.size();
            ++asked;
            return r;
        }
        return nullptr;
    };
    while (asked < requests.size() || store.waits()) {
        const uint32_t pass = store.pass.number;
        fed.store.leave(pass - std::min(pass, limits.lag));
        for (;;) {
            const NpfReplayRequest *ask = store.room() && !store.waits() ? next_ask() : nullptr;
            if (ask) {
                admit(*ask);
                continue;
            }
            const size_t segments = store.pass.segments.size();
            if (!fed.lay()) {
                break;
            }
            if (limits.gap == 0u || store.pass.segments.size() == segments) {
                continue;
            }
            const NpfReplayStream &s = store.streams[store.pass.segments.back().place];
            if (s.next == npf_replay_end(s)) {
                askers[s.key].ready = pass + limits.gap;
            }
        }
        fed.close();
    }
    return fed.done();
}

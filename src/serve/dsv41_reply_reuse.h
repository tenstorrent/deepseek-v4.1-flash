// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// The reply-reuse measurement: how much of a continuing turn's new rows is the reply
// the server made for the turn before, and how much of it token for token. It tells the upside of caching a reply:
// the decode state's own ids handed back (only an exact match is of use) against a prefill that makes the reply's
// rendered ids ahead of the next turn (every id of the earlier reply in the new rows is). It keeps hashes and counts,
// never an id or a text, and a bounded number of records in a table of 4-way sets laid at set(): a set's oldest
// record goes first. Nothing allocates after set().
#pragma once
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <vector>

// The template's tokens the measurement reads a prompt by.
struct Dsv41ReplyTokens {
    int32_t assistant;  // <｜Assistant｜>: opens a reply's turn, and the generation prompt.
    int32_t think_open; // <think>, behind the opener where the reply reasons.
    int32_t think_end;  // </think>
    int32_t end;        // The reply's end token.
};

// The upper bounds, in seconds, of the gaps between a reply's end and the arrival of the turn found to continue it,
// the minute line's buckets (the last open): what a reply cache must keep a reply for.
inline constexpr size_t dsv41_reply_gaps = 7;
inline constexpr double dsv41_reply_gap_s[dsv41_reply_gaps - 1] = {5, 15, 60, 300, 1800, 7200};

// The lengths of the leading ids an earlier reply's probes are hashed at: a match of the longest says that many ids.
inline constexpr size_t dsv41_reply_probes = 4;
inline constexpr size_t dsv41_reply_probe_ids[dsv41_reply_probes] = {16, 64, 256, 1024};

enum class Dsv41ReplyClass : uint8_t {
    first_turn,     // No reply's turn before the generation prompt: nothing earlier to reuse.
    no_record,      // An earlier reply stands in the prompt, and this server holds no record of the prompt before it.
    exact_full,     // The earlier reply's ids are the reply made, reasoning and all.
    exact_stripped, // They are the reply made past its reasoning (the template dropped it, or the client did).
    reply_prefix,   // A leading part (a probe's length) is the reply made; the rest differs.
    reply_diverged, // Not even the first probe is.
};
inline constexpr size_t dsv41_reply_classes = 6;
const char *dsv41_reply_class_name(Dsv41ReplyClass kind);

// A continuing prompt read against the records.
struct Dsv41ReplyLook {
    Dsv41ReplyClass kind = Dsv41ReplyClass::first_turn;
    size_t at = 0;        // Where the earlier prompt ends in this one: its reply's first id.
    size_t segment = 0;   // The earlier reply's ids as this prompt holds them, through its end token.
    size_t in_new = 0;    // Of them, those past what the prompt's maker held.
    size_t matched = 0;   // Of them, those equal to the reply made: all where exact, a probe's length where a prefix.
    bool reasoning = false; // The segment holds reasoning: </think> after at least one id.
    size_t new_rows = 0;  // The prompt's ids past what its maker held.
    bool calls = false;   // A record was found and its reply ended in a tool call.
    double gap_s = -1.0;  // A record was found: seconds from its reply's end to this look; -1 none.
};

class Dsv41ReplyReuse {
public:
    // Off (records 0) until set; set allocates the table, and nothing after it does.
    void set(const Dsv41ReplyTokens &tokens, size_t records, uint32_t sample);
    bool on() const { return records_ != 0; }
    // One request in `sample`, by the request's serial.
    bool sampled(uint64_t serial) const { return on() && serial % sample_ == 0; }
    // The key a prompt's reply is recorded under: a hash of its ids.
    static uint64_t prompt_hash(const int32_t *ids, size_t count);
    // Reads a prompt of `count` ids whose maker held `held`, against the records, and counts it.
    Dsv41ReplyLook look(const int32_t *ids, size_t count, size_t held);
    // Records the reply made behind a prompt of `prompt_ids` ids under `key`, at `now_ns` (a steady clock's), and
    // whether it ended in a tool call.
    void record(uint64_t key, size_t prompt_ids, const int32_t *reply, size_t reply_ids, bool calls = false,
                uint64_t now_ns = 0);
    // The minute's summary line into `text` (its size returned, cut to `capacity`), and its counts begun again.
    size_t minute(double seconds, char *text, size_t capacity);
    size_t records() const;
    size_t bytes() const;

private:
    static constexpr size_t ways = 4;
    struct Record {
        uint64_t key = 0, made = 0; // made: the record's serial, 0 for an empty way.
        uint64_t ended_ns = 0;      // When its reply ended (record's now_ns).
        uint32_t prompt = 0, full = 0, stripped = 0; // Ids: the prompt; the reply with its end; past its reasoning.
        bool calls = false, found = false; // Its reply ended in a tool call; a later look found it.
        uint64_t full_hash = 0, stripped_hash = 0;
        uint64_t full_probe[dsv41_reply_probes] = {}, stripped_probe[dsv41_reply_probes] = {};
    };
    struct Counts {
        size_t kind[dsv41_reply_classes] = {};
        size_t reasoning = 0, new_rows = 0, in_new = 0, matched_exact = 0, matched_prefix = 0;
        size_t gaps[dsv41_reply_gaps] = {}; // Found records by the gap to their next turn (dsv41_reply_gap_s).
        size_t found_calls = 0;             // Found records whose reply ended in a tool call.
        size_t recorded = 0, recorded_calls = 0;
        size_t evicted = 0, evicted_unfound = 0; // Records overwritten by another prompt's; of them never found.
        uint64_t look_ns = 0;
        size_t looks = 0;
    };
    const Record *find(uint64_t key, size_t at) const;

    Dsv41ReplyTokens tokens_{};
    size_t records_ = 0, sets_ = 0, held_ = 0;
    uint32_t sample_ = 1;
    uint64_t made_ = 0;
    mutable std::mutex mutex_;
    std::vector<Record> table_; // sets_ sets of `ways` records.
    Counts minute_{};
};

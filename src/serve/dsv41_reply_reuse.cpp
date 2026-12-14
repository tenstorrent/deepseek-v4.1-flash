// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#include "serve/dsv41_reply_reuse.h"

#include <algorithm>
#include <chrono>
#include <cstdio>

namespace {

constexpr uint64_t fnv_basis = 14695981039346656037ull;

// FNV-1a over an id's four bytes, least first, one id on from `hash`.
uint64_t hash_on(uint64_t hash, int32_t id) {
    for (unsigned byte = 0; byte < 4; ++byte) {
        hash = (hash ^ (uint32_t(id) >> 8 * byte & 0xFFu)) * 1099511628211ull;
    }
    return hash;
}

uint64_t hash_of(uint64_t hash, const int32_t *ids, size_t count) {
    for (size_t i = 0; i < count; ++i) {
        hash = hash_on(hash, ids[i]);
    }
    return hash;
}

// The hashes of a run's leading ids at each probe's length (0 where the run is shorter), and of the whole run.
uint64_t probes_of(const int32_t *ids, size_t count, uint64_t probes[dsv41_reply_probes]) {
    uint64_t hash = fnv_basis;
    size_t done = 0;
    for (size_t p = 0; p < dsv41_reply_probes; ++p) {
        const size_t length = dsv41_reply_probe_ids[p];
        if (length > count) {
            probes[p] = 0;
            continue;
        }
        hash = hash_of(hash, ids + done, length - done);
        done = length;
        probes[p] = hash;
    }
    return hash_of(hash, ids + done, count - done);
}

// The longest probe's length at which `ids` hash as `probes` say, or 0.
size_t probed(const int32_t *ids, size_t count, const uint64_t probes[dsv41_reply_probes]) {
    uint64_t hash = fnv_basis;
    size_t done = 0, matched = 0;
    for (size_t p = 0; p < dsv41_reply_probes; ++p) {
        const size_t length = dsv41_reply_probe_ids[p];
        if (length > count || probes[p] == 0) {
            break;
        }
        hash = hash_of(hash, ids + done, length - done);
        done = length;
        if (hash != probes[p]) {
            break;
        }
        matched = length;
    }
    return matched;
}

uint64_t now_ns() {
    return uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now().time_since_epoch())
                        .count());
}

} // namespace

const char *dsv41_reply_class_name(Dsv41ReplyClass kind) {
    switch (kind) {
        case Dsv41ReplyClass::first_turn:
            return "first_turn";
        case Dsv41ReplyClass::no_record:
            return "no_record";
        case Dsv41ReplyClass::exact_full:
            return "exact_full";
        case Dsv41ReplyClass::exact_stripped:
            return "exact_stripped";
        case Dsv41ReplyClass::reply_prefix:
            return "reply_prefix";
        case Dsv41ReplyClass::reply_diverged:
            return "reply_diverged";
    }
    return "?";
}

void Dsv41ReplyReuse::set(const Dsv41ReplyTokens &tokens, size_t records, uint32_t sample) {
    const std::lock_guard<std::mutex> lock(mutex_);
    tokens_ = tokens;
    sets_ = (records + ways - 1) / ways;
    records_ = sets_ * ways;
    sample_ = std::max<uint32_t>(sample, 1);
    held_ = 0;
    table_.assign(records_, Record{});
}

uint64_t Dsv41ReplyReuse::prompt_hash(const int32_t *ids, size_t count) {
    return hash_of(fnv_basis, ids, count);
}

const Dsv41ReplyReuse::Record *Dsv41ReplyReuse::find(uint64_t key, size_t at) const {
    const Record *set = table_.data() + key % sets_ * ways;
    for (size_t w = 0; w < ways; ++w) {
        if (set[w].made != 0 && set[w].key == key && set[w].prompt == at) {
            return &set[w];
        }
    }
    return nullptr;
}

Dsv41ReplyLook Dsv41ReplyReuse::look(const int32_t *ids, size_t count, size_t held) {
    const uint64_t began = now_ns();
    Dsv41ReplyLook got{};
    got.new_rows = count - std::min(count, held);
    // The generation prompt's opener, then the earlier reply's opener before it.
    size_t last = count, earlier = count;
    for (size_t i = count; i-- > 0;) {
        if (ids[i] != tokens_.assistant) {
            continue;
        }
        if (last == count) {
            last = i;
        } else {
            earlier = i;
            break;
        }
    }
    if (earlier == count) {
        const std::lock_guard<std::mutex> lock(mutex_);
        ++minute_.kind[size_t(got.kind)];
        minute_.new_rows += got.new_rows;
        minute_.look_ns += now_ns() - began;
        ++minute_.looks;
        return got;
    }
    // The earlier prompt ended with the opener and, where it had one, its <think> or </think>: the history may
    // hold either where the template or the client dropped the reasoning, so the record is looked for under both.
    const int32_t behind = earlier + 1 < count ? ids[earlier + 1] : -1;
    const bool marked = behind == tokens_.think_open || behind == tokens_.think_end;
    got.at = earlier + 1 + (marked ? 1 : 0);
    size_t end = got.at;
    while (end < last && ids[end] != tokens_.end) {
        ++end;
    }
    end = end < last ? end + 1 : last; // Through the end token where the turn has one.
    got.segment = end - got.at;
    const size_t from = std::max(got.at, std::min(count, held));
    got.in_new = end > from ? end - from : 0;
    for (size_t i = got.at + 1; i < end; ++i) {
        got.reasoning = got.reasoning || ids[i] == tokens_.think_end;
    }
    const uint64_t base = hash_of(fnv_basis, ids, earlier + 1);
    const uint64_t as_is = marked ? hash_on(base, behind) : base;
    const uint64_t swapped =
        marked ? hash_on(base, behind == tokens_.think_open ? tokens_.think_end : tokens_.think_open) : base;
    const int32_t *segment = ids + got.at;
    // Past the reasoning: an empty reasoning the client sent back renders as a lone </think> first.
    const size_t skip = got.segment != 0 && segment[0] == tokens_.think_end ? 1 : 0;
    const uint64_t segment_hash = hash_of(fnv_basis, segment, got.segment);
    const uint64_t stripped_hash = hash_of(fnv_basis, segment + skip, got.segment - skip);

    const std::lock_guard<std::mutex> lock(mutex_);
    const Record *found = find(as_is, got.at);
    found = found ? found : find(swapped, got.at);
    Record *record = const_cast<Record *>(found);
    if (record) {
        const uint64_t looked = now_ns();
        got.calls = record->calls;
        got.gap_s = looked > record->ended_ns ? double(looked - record->ended_ns) / 1e9 : 0.0;
        size_t bucket = 0;
        while (bucket + 1 < dsv41_reply_gaps && got.gap_s > dsv41_reply_gap_s[bucket]) {
            ++bucket;
        }
        ++minute_.gaps[bucket];
        minute_.found_calls += record->calls ? 1 : 0;
        record->found = true;
    }
    if (!record) {
        got.kind = Dsv41ReplyClass::no_record;
    } else if (got.segment == record->full && segment_hash == record->full_hash) {
        got.kind = Dsv41ReplyClass::exact_full;
        got.matched = got.segment;
    } else if (got.segment - skip == record->stripped && stripped_hash == record->stripped_hash) {
        got.kind = Dsv41ReplyClass::exact_stripped;
        got.matched = got.segment;
    } else {
        got.matched = std::max(probed(segment, got.segment, record->full_probe),
                               probed(segment + skip, got.segment - skip, record->stripped_probe));
        got.kind = got.matched ? Dsv41ReplyClass::reply_prefix : Dsv41ReplyClass::reply_diverged;
    }
    Counts &counts = minute_;
    ++counts.kind[size_t(got.kind)];
    counts.reasoning += got.reasoning;
    counts.new_rows += got.new_rows;
    counts.in_new += got.in_new;
    const bool exact = got.kind == Dsv41ReplyClass::exact_full || got.kind == Dsv41ReplyClass::exact_stripped;
    (exact ? counts.matched_exact : counts.matched_prefix) += std::min(got.matched, got.in_new);
    counts.look_ns += now_ns() - began;
    ++counts.looks;
    return got;
}

void Dsv41ReplyReuse::record(uint64_t key, size_t prompt_ids, const int32_t *reply, size_t reply_ids, bool calls,
                             uint64_t ended) {
    if (!on() || reply_ids == 0) {
        return;
    }
    Record made{};
    made.key = key;
    made.prompt = uint32_t(prompt_ids);
    made.calls = calls;
    made.ended_ns = ended != 0 ? ended : now_ns();
    // The reply as a later prompt holds it ends with the end token: one the device did not read is counted on.
    const bool ends = reply[reply_ids - 1] == tokens_.end;
    uint64_t probes[dsv41_reply_probes];
    made.full_hash = probes_of(reply, reply_ids, made.full_probe);
    made.full = uint32_t(reply_ids + (ends ? 0 : 1));
    made.full_hash = ends ? made.full_hash : hash_on(made.full_hash, tokens_.end);
    size_t past = 0;
    for (size_t i = 0; i < reply_ids; ++i) {
        if (reply[i] == tokens_.think_end) {
            past = i + 1;
            break;
        }
    }
    made.stripped_hash = probes_of(reply + past, reply_ids - past, probes);
    std::copy(probes, probes + dsv41_reply_probes, made.stripped_probe);
    made.stripped = uint32_t(reply_ids - past + (ends ? 0 : 1));
    made.stripped_hash = ends ? made.stripped_hash : hash_on(made.stripped_hash, tokens_.end);

    const std::lock_guard<std::mutex> lock(mutex_);
    Record *set = table_.data() + key % sets_ * ways;
    Record *into = set;
    for (size_t w = 0; w < ways; ++w) {
        if (set[w].made != 0 && set[w].key == key) { // The same prompt again: its record is the new one.
            into = &set[w];
            break;
        }
        into = set[w].made < into->made ? &set[w] : into; // Else an empty way, or the set's oldest.
    }
    held_ += into->made == 0 ? 1 : 0;
    if (into->made != 0 && into->key != key) {
        ++minute_.evicted;
        minute_.evicted_unfound += into->found ? 0 : 1;
    }
    ++minute_.recorded;
    minute_.recorded_calls += calls ? 1 : 0;
    made.made = ++made_;
    *into = made;
}

size_t Dsv41ReplyReuse::minute(double seconds, char *text, size_t capacity) {
    Counts counts;
    size_t held;
    {
        const std::lock_guard<std::mutex> lock(mutex_);
        counts = minute_;
        minute_ = {};
        held = held_;
    }
    size_t prompts = 0;
    for (size_t k : counts.kind) {
        prompts += k;
    }
    const double rows = double(std::max<size_t>(counts.new_rows, 1));
    // The found records' gaps, and the records made and overwritten: the minute line's tail.
    char tail[320];
    const int tailed = std::snprintf(
        tail, sizeof(tail),
        "; found by gap <=5s %zu, <=15s %zu, <=60s %zu, <=5m %zu, <=30m %zu, <=2h %zu, >2h %zu; found ending in a "
        "tool call %zu; recorded %zu (%zu ending in a tool call); overwritten %zu, never found %zu",
        counts.gaps[0], counts.gaps[1], counts.gaps[2], counts.gaps[3], counts.gaps[4], counts.gaps[5],
        counts.gaps[6], counts.found_calls, counts.recorded, counts.recorded_calls, counts.evicted,
        counts.evicted_unfound);
    const int size = std::snprintf(text, capacity,
                  "dsv41-serve: reply reuse over %.0f s: prompts %zu: first_turn %zu, no_record %zu, exact_full %zu, "
                  "exact_stripped %zu, reply_prefix %zu, reply_diverged %zu; with reasoning %zu; new rows %zu, an "
                  "earlier reply's ids among them %zu (%.1f%%), the reply made exactly %zu (%.1f%%), a prefix of it "
                  "%zu (%.1f%%); records %zu, %.1f MB; a look %.1f us mean%.*s\n",
                  seconds, prompts, counts.kind[0], counts.kind[1], counts.kind[2], counts.kind[3], counts.kind[4],
                  counts.kind[5], counts.reasoning, counts.new_rows, counts.in_new, 100.0 * double(counts.in_new) / rows,
                  counts.matched_exact, 100.0 * double(counts.matched_exact) / rows, counts.matched_prefix,
                  100.0 * double(counts.matched_prefix) / rows, held, double(bytes()) / 1e6,
                  counts.looks ? double(counts.look_ns) / 1e3 / double(counts.looks) : 0.0,
                  tailed > 0 ? std::min(tailed, int(sizeof(tail)) - 1) : 0, tail);
    return size < 0 ? 0 : std::min(size_t(size), capacity == 0 ? 0 : capacity - 1);
}

size_t Dsv41ReplyReuse::records() const {
    const std::lock_guard<std::mutex> lock(mutex_);
    return held_;
}

// The table, laid whole at set().
size_t Dsv41ReplyReuse::bytes() const {
    return records_ * sizeof(Record);
}

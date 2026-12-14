// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// The in-place prefill's state out: a finished request's parts as
// the homes hold them, as the state decode takes (Dsv41UserState, floored: the encoder's layers' rings and the
// sources' lists to its end), a held state as those parts again, and a state against a reference's part by part.
// Included by tt_backend.cpp after tt_dsv41_handoff.cpp.

namespace {

// The rows of a layer's carry place (npf_window_lists): the window's slots in whole units, the last of them the row
// before the request's end.
constexpr uint32_t npf_inplace_carried_rows = TT_NPF_CARRY_UNITS * TT_NPF_UNIT_ROWS;
static_assert(TT_DSV41_WINDOW <= npf_inplace_carried_rows && TT_DSV41_WINDOW_ENTRY_BYTES <= TT_NPF_ENTRY_BYTES);

// A request's parts at `end` positions as its homes hold them when its last chunk has ended. `carried`[layer]: the
// carry place of a layer whose ring the request leaves, the layers from 0 on, npf_inplace_carried_rows window entries
// in the entries store's records (TT_NPF_ENTRY_BYTES a row). `sources`: the layers whose lists are held, and of each
// its main KV entries (TT_DSV41_KV_ENTRY_BYTES each, npf_read_kv_entry's) and its index K chunks whole
// (TT_DSV41_INDEX_CHUNK_BYTES each, npf_read_index_chunk's). The lists are those of positions [from, end), what a
// make from `from` added: the first index K chunk is the one that holds `from`'s key, with the keys before it.
struct NpfInplaceParts {
    uint32_t end;
    std::vector<std::vector<uint8_t>> carried;
    std::vector<uint32_t> sources;
    std::vector<std::vector<uint8_t>> entries, chunks;
    // 0: a whole request's parts.
    uint32_t from = 0u;
    bool operator==(const NpfInplaceParts &) const = default;
};

// The positions an entry of the source layer `layer` makes holds: two of an encoder's source, one of the cache
// layer's.
static uint32_t npf_inplace_source_ratio(uint32_t layer) {
    if (npf_layer_is_source(layer)) {
        return 2u;
    }
    if (layer == npf_pipe_max_layers) {
        return 1u;
    }
    throw std::runtime_error("npf in place state: layer " + std::to_string(layer) + " makes no source");
}
// The bytes of the index K chunks that hold the keys of a source's entries [first, last), and of its first `entries`.
constexpr size_t npf_inplace_chunks_bytes(uint32_t first, uint32_t last) {
    constexpr uint32_t per = TT_DSV41_INDEX_CHUNK_KEYS;
    return size_t((last + per - 1u) / per - first / per) * TT_DSV41_INDEX_CHUNK_BYTES;
}
constexpr size_t npf_inplace_chunks_bytes(uint32_t entries) {
    return npf_inplace_chunks_bytes(0u, entries);
}
// The bytes of the main KV chunks that hold `entries` entries from a chunk's first, the last chunk whole.
constexpr size_t npf_inplace_kv_chunks_bytes(uint32_t entries) {
    constexpr uint32_t per = TT_DSV41_KV_CHUNK_ENTRIES;
    return size_t((entries + per - 1u) / per) * TT_DSV41_KV_CHUNK_BYTES;
}
// Throws unless [from, end) are positions a request in place's parts are cut at: `from` whole chunks of
// npf_copy_tokens positions, a main KV chunk's first entry at either ratio, and `end` past it, whole quads
// (npf_end_grain). An end inside a main KV chunk or an index K chunk leaves the chunk's later places to rows past
// the end, which a read cuts.
static void npf_inplace_range(uint32_t from, uint32_t end) {
    if (from % npf_copy_tokens == 0u && end % npf_end_grain == 0u && from < end) {
        return;
    }
    throw std::runtime_error("npf in place state: positions [" + std::to_string(from) + ", " + std::to_string(end) +
                             ") are not from whole chunks of " + std::to_string(npf_copy_tokens) +
                             " to a later end of whole quads");
}
// The first position a state's ring holds at `end` positions (npf_state_ring), and where a carry place of a request
// that ended there holds position `position`'s record.
constexpr uint32_t npf_inplace_ring_first(uint32_t end) {
    return end > TT_DSV41_WINDOW ? end - TT_DSV41_WINDOW : 0u;
}
constexpr size_t npf_inplace_carried_at(uint32_t end, uint32_t position) {
    return size_t(npf_inplace_carried_rows - (end - position)) * TT_NPF_ENTRY_BYTES;
}

// Throws unless `parts` are a request's at a state's end: a range of positions (npf_inplace_range), each layer's
// carried rows whole, and each source's lists from the parts' first position to the end.
static void npf_inplace_parts_hold(const NpfInplaceParts &parts) {
    const std::string at = " at " + std::to_string(parts.end) + " positions";
    npf_inplace_range(parts.from, parts.end);
    const bool carried = std::ranges::all_of(parts.carried, [](const std::vector<uint8_t> &rows) {
        return rows.size() == size_t(npf_inplace_carried_rows) * TT_NPF_ENTRY_BYTES;
    });
    if (!carried) {
        throw std::runtime_error("npf in place state: a layer's carried rows" + at + " are not " +
                                 std::to_string(npf_inplace_carried_rows) + " records");
    }
    if (parts.entries.size() != parts.sources.size() || parts.chunks.size() != parts.sources.size()) {
        throw std::runtime_error("npf in place state: " + std::to_string(parts.sources.size()) + " sources with " +
                                 std::to_string(parts.entries.size()) + " lists of entries and " +
                                 std::to_string(parts.chunks.size()) + " of index K chunks" + at);
    }
    for (size_t s = 0; s < parts.sources.size(); ++s) {
        const uint32_t ratio = npf_inplace_source_ratio(parts.sources[s]);
        const uint32_t first = parts.from / ratio, last = parts.end / ratio;
        if (parts.entries[s].size() == size_t(last - first) * TT_DSV41_KV_ENTRY_BYTES &&
            parts.chunks[s].size() == npf_inplace_chunks_bytes(first, last)) {
            continue;
        }
        throw std::runtime_error("npf in place state: layer " + std::to_string(parts.sources[s]) + "'s source of " +
                                 std::to_string(parts.entries[s].size()) + " B of entries and " +
                                 std::to_string(parts.chunks[s].size()) + " B of index K chunks is not its entries " +
                                 std::to_string(first) + " to " + std::to_string(last) + at);
    }
}

// A layer's ring as a state holds it at `end` positions into `ring` (TT_DSV41_WINDOW_BYTES, the slots of the positions
// it holds zero before): of `records`, those positions' in the entries store's form, a record after another, the last
// the row before the end.
static void npf_inplace_ring_put(uint8_t *ring, const uint8_t *records, uint32_t end) {
    const uint32_t first = npf_inplace_ring_first(end);
    for (uint32_t p = first; p < end; ++p) {
        npf_state_ring_put(ring, p % TT_DSV41_WINDOW_SLOTS, records + size_t(p - first) * TT_NPF_ENTRY_BYTES);
    }
}
// A layer's ring as a state holds it at `end` positions, of its carry place's rows, and those rows of the ring: the
// records of the positions the ring holds, the rest of the place zero.
static std::vector<uint8_t> npf_inplace_ring(const std::vector<uint8_t> &carried, uint32_t end) {
    std::vector<uint8_t> ring(TT_DSV41_WINDOW_BYTES);
    npf_inplace_ring_put(ring.data(), carried.data() + npf_inplace_carried_at(end, npf_inplace_ring_first(end)), end);
    return ring;
}
static std::vector<uint8_t> npf_inplace_carried(const std::vector<uint8_t> &ring, uint32_t end) {
    std::vector<uint8_t> carried(size_t(npf_inplace_carried_rows) * TT_NPF_ENTRY_BYTES);
    for (uint32_t p = npf_inplace_ring_first(end); p < end; ++p) {
        npf_state_ring_entry(ring.data(), p % TT_DSV41_WINDOW_SLOTS, carried.data() + npf_inplace_carried_at(end, p));
    }
    return carried;
}
// The index keys of a source's entries [first, last) as a state holds them, of the index K chunks from the one that
// holds `first`'s, and the chunks of a source's keys from its first: a chunk's places past the last key zero.
static std::vector<uint8_t> npf_inplace_keys(const std::vector<uint8_t> &chunks, uint32_t first, uint32_t last) {
    constexpr uint32_t per = TT_DSV41_INDEX_CHUNK_KEYS;
    std::vector<uint8_t> keys(size_t(last - first) * npf_state_key_bytes);
    for (uint32_t e = first; e < last; ++e) {
        npf_state_key(chunks.data() + size_t(e / per - first / per) * TT_DSV41_INDEX_CHUNK_BYTES, e % per,
                      &keys[size_t(e - first) * npf_state_key_bytes]);
    }
    return keys;
}
static std::vector<uint8_t> npf_inplace_chunks(const std::vector<uint8_t> &keys) {
    constexpr uint32_t per = TT_DSV41_INDEX_CHUNK_KEYS;
    const uint32_t entries = uint32_t(keys.size() / npf_state_key_bytes);
    std::vector<uint8_t> chunks(npf_inplace_chunks_bytes(entries));
    for (uint32_t e = 0; e < entries; ++e) {
        npf_state_key_put(chunks.data() + size_t(e / per) * TT_DSV41_INDEX_CHUNK_BYTES, e % per,
                          &keys[size_t(e) * npf_state_key_bytes]);
    }
    return chunks;
}

// Whether `state`'s source `s` holds the lists of `end` positions whole and no pending pair, as a request in place
// leaves it.
static bool npf_inplace_source_whole(const Dsv41UserState &state, size_t s, uint32_t end) {
    const bool empty = std::ranges::all_of(state.rings.at(s), [](float v) { return std::bit_cast<uint32_t>(v) == 0u; });
    return empty && dsv41_state_lists_fit(state.entries.at(s).size(), state.keys.at(s).size(), end,
                                          npf_inplace_source_ratio(state.sources.at(s)));
}
static bool npf_inplace_sources_whole(const Dsv41UserState &state, uint32_t end) {
    const size_t sources = state.sources.size();
    bool whole = state.entries.size() == sources && state.keys.size() == sources && state.rings.size() == sources;
    for (size_t s = 0; whole && s < sources; ++s) {
        whole = npf_inplace_source_whole(state, s, end);
    }
    return whole;
}
// The state decode takes at `added.end` positions, of the state `held` at `added.from` and the parts the request
// added since (npf_inplace_parts_read's of those positions): `ids` its positions' and the step's token, held's lists
// with the added entries and a key an entry behind them, and each layer's ring the added parts', the last
// TT_DSV41_WINDOW positions' entries in their slots. Throws unless `held` is a state in place of the same sources at
// `added.from` positions of `ids`.
static Dsv41UserState npf_inplace_state_joined(Dsv41UserState held, const NpfInplaceParts &added, const int32_t *ids) {
    npf_inplace_parts_hold(added);
    const bool lists = held.sources == added.sources && npf_inplace_sources_whole(held, added.from);
    const auto same = [](int32_t id, uint32_t token) { return uint32_t(id) == token; };
    if (held.tokens.size() != size_t(added.from) + 1u || !lists ||
        !std::equal(ids, ids + added.from, held.tokens.begin(), same)) {
        throw std::runtime_error("npf in place state: parts of positions " + std::to_string(added.from) + " to " +
                                 std::to_string(added.end) + " join a state in place of their sources at " +
                                 std::to_string(added.from) + " positions of the same ids, not one of " +
                                 std::to_string(held.tokens.size()) + " ids and " +
                                 std::to_string(held.sources.size()) + " sources");
    }
    held.tokens.assign(ids, ids + added.end + 1u);
    held.windows.clear();
    for (const std::vector<uint8_t> &carried : added.carried) {
        held.windows.push_back(npf_inplace_ring(carried, added.end));
    }
    for (size_t s = 0; s < added.sources.size(); ++s) {
        const uint32_t ratio = npf_inplace_source_ratio(added.sources[s]);
        const std::vector<uint8_t> keys = npf_inplace_keys(added.chunks[s], added.from / ratio, added.end / ratio);
        held.entries[s].insert(held.entries[s].end(), added.entries[s].begin(), added.entries[s].end());
        held.keys[s].insert(held.keys[s].end(), keys.begin(), keys.end());
    }
    return held;
}
// The state decode takes of a whole request's parts (npf_inplace_state_joined from no position): each source's
// compressor's state ring empty, since a request ends at an even position and leaves no pending pair.
static Dsv41UserState npf_inplace_state(const NpfInplaceParts &parts, const int32_t *ids) {
    constexpr size_t state_floats = TT_DSV41_COMPRESS_STATE_SLOTS * TT_DSV41_COMPRESS_STATE_BYTES / 4u;
    const size_t sources = parts.sources.size();
    if (parts.from != 0u) {
        throw std::runtime_error("npf in place state: parts from position " + std::to_string(parts.from) +
                                 " are not a whole request's, and join the state before them");
    }
    Dsv41UserState none{{uint32_t(ids[0])}, {}, parts.sources, {}, {}, {}, {}};
    none.entries.resize(sources);
    none.keys.resize(sources);
    none.rings.assign(sources, std::vector<float>(state_floats));
    return npf_inplace_state_joined(std::move(none), parts, ids);
}

// Assign whole source lists to independent workers. Size the outer vectors
// before dispatch and publish their pointers only after all workers join.
template<typename F>
static void npf_list_work(uint32_t positions, size_t count, const F &fn) {
    static const bool enabled = std::getenv("TT_LAB_NPF_PARALLEL_LISTS") != nullptr;
    if (enabled && positions >= 32768 && count > 1) {
        dsv41_pf_parallel(count, fn);
    } else {
        for (size_t i = 0; i < count; ++i) {
            fn(i);
        }
    }
}

// A held state as the parts a request's homes hold of it (npf_inplace_state's inverse), a carry place for each
// ring the state has. Throws unless it is one a request in place leaves: each ring holding its last positions'
// slots alone, the lists whole to its end and no pending pair.
static NpfInplaceParts npf_inplace_parts(const Dsv41UserState &state) {
    if (state.tokens.size() < 2u) {
        throw std::runtime_error("npf in place state: a state of " + std::to_string(state.tokens.size()) +
                                 " ids, no position and its step's token");
    }
    const uint32_t end = uint32_t(state.tokens.size() - 1u);
    npf_inplace_range(0u, end);
    const bool rings = std::ranges::all_of(
        state.windows, [](const std::vector<uint8_t> &ring) { return ring.size() == TT_DSV41_WINDOW_BYTES; });
    if (!rings) {
        throw std::runtime_error("npf in place state: a state with a window ring that is not " +
                                 std::to_string(TT_DSV41_WINDOW_BYTES) + " B");
    }
    NpfInplaceParts parts{end, {}, state.sources, {}, {}};
    parts.entries.resize(state.entries.size());
    parts.chunks.resize(state.sources.size());
    for (uint32_t layer = 0; layer < state.windows.size(); ++layer) {
        parts.carried.push_back(npf_inplace_carried(state.windows[layer], end));
        if (npf_inplace_ring(parts.carried[layer], end) != state.windows[layer]) {
            throw std::runtime_error("npf in place state: layer " + std::to_string(layer) +
                                     "'s ring holds bytes outside its last " + std::to_string(TT_DSV41_WINDOW) +
                                     " positions' slots");
        }
    }
    npf_list_work(end, state.sources.size(), [&](size_t s) {
        const uint32_t ratio = npf_inplace_source_ratio(state.sources[s]);
        if (!npf_inplace_source_whole(state, s, end)) {
            throw std::runtime_error("npf in place state: layer " + std::to_string(state.sources[s]) +
                                     "'s source holds a pending pair, or lists that are not its " +
                                     std::to_string(end / ratio) + " entries'");
        }
        parts.entries[s] = state.entries[s];
        parts.chunks[s] = npf_inplace_chunks(state.keys[s]);
    });
    npf_inplace_parts_hold(parts);
    return parts;
}

// What the engine keeps beside a state for a turn begun from it (Dsv41PfSession's engine): of each layer whose ring
// the request left, the entries of the rows such a turn reads before the state's ring's first, from the window's
// before its start (npf_start_floor) on, as the layer's carried rows hold them. None at an end on the start's grain,
// nor at one no turn starts from (npf_start_from). An entry is a ring's: what a record holds past it is no row's, and
// is whatever its place held before.
constexpr uint32_t npf_inplace_kept_rows(uint32_t end) {
    return npf_start_from(end) ? end - npf_start_floor(end) : 0u;
}
static std::vector<uint8_t> npf_inplace_kept(const NpfInplaceParts &parts, bool previous = false) {
    const uint32_t rows = previous ? npf_start_grain : npf_inplace_kept_rows(parts.end);
    const uint32_t first = parts.end - TT_DSV41_WINDOW - rows;
    std::vector<uint8_t> kept;
    for (const std::vector<uint8_t> &carried : parts.carried) {
        for (uint32_t row = 0; row < rows; ++row) {
            const auto entry = carried.begin() + ptrdiff_t(npf_inplace_carried_at(parts.end, first + row));
            kept.insert(kept.end(), entry, entry + TT_DSV41_WINDOW_ENTRY_BYTES);
        }
    }
    return kept;
}
// A whole request's `parts` as a read of positions [from, to) gives them: those positions' entries and the index K
// chunks that hold their keys, with the rings where `to` is the parts' end and none before it.
static NpfInplaceParts npf_inplace_parts_cut(const NpfInplaceParts &parts, uint32_t from, uint32_t to) {
    constexpr uint32_t per = TT_DSV41_INDEX_CHUNK_KEYS;
    NpfInplaceParts cut{to, {}, parts.sources, {}, {}, from};
    if (to == parts.end) {
        cut.carried = parts.carried;
    }
    for (size_t s = 0; s < parts.sources.size(); ++s) {
        const uint32_t ratio = npf_inplace_source_ratio(parts.sources[s]), first = from / ratio, last = to / ratio;
        const auto entries = parts.entries[s].begin(), chunks = parts.chunks[s].begin();
        cut.entries.emplace_back(entries + ptrdiff_t(size_t(first) * TT_DSV41_KV_ENTRY_BYTES),
                                 entries + ptrdiff_t(size_t(last) * TT_DSV41_KV_ENTRY_BYTES));
        cut.chunks.emplace_back(chunks + ptrdiff_t(size_t(first / per) * TT_DSV41_INDEX_CHUNK_BYTES),
                                chunks + ptrdiff_t(npf_inplace_chunks_bytes(last)));
    }
    return cut;
}
// A round trip through chronological rows preserves every live byte. Only
// padding must be zero. Within a chunk, consecutive slots are contiguous
// in each plane. Visit the inactive interval in at most two pieces.
template<class Visit>
static bool npf_inplace_padding(uint32_t end, Visit visit) {
    constexpr uint32_t slots = TT_DSV41_WINDOW_SLOTS;
    static_assert(TT_DSV41_WINDOW_BYTES == slots * TT_DSV41_WINDOW_ENTRY_BYTES && TT_MVMUL_TILE_DIM == 16u);
    uint32_t first = end % slots;
    uint32_t left = slots - std::min<uint32_t>(end, TT_DSV41_WINDOW);
    while (left) {
        const uint32_t n = std::min(left, slots - first);
        for (uint32_t c = 0; c < TT_DSV41_ATTN_CHUNKS; ++c) {
            if (!visit(dsv41_window_exp_at(c, first), n) ||
                !visit(dsv41_window_datums_at(c, first), 16u * n)) return false;
        }
        left -= n;
        first = 0;
    }
    return true;
}
static bool npf_inplace_canonical(const std::vector<uint8_t> &ring, uint32_t end) {
    static constexpr uint8_t zeros[TT_DSV41_WINDOW_SLOTS * 16u] = {};
    return ring.size() == TT_DSV41_WINDOW_BYTES && npf_inplace_padding(end, [&](size_t at, size_t size) {
        return std::memcmp(ring.data() + at, zeros, size) == 0;
    });
}

// A held state as a make behind it joins what it read from position `to` on (npf_inplace_state_joined): the state
// itself where it ends there, and where it ends past it, inside a main KV chunk, its ids and lists to `to` with no
// ring, since the join takes the rings of what was read. Throws on a `to` past the state's end.
static Dsv41UserState npf_inplace_state_cut(Dsv41UserState state, uint32_t to) {
    if (state.tokens.size() == size_t(to) + 1u) {
        return state;
    }
    if (state.tokens.size() <= to) {
        throw std::runtime_error("npf in place state: a state of " + std::to_string(state.tokens.size()) +
                                 " ids is not cut at " + std::to_string(to) + " positions, past its end");
    }
    const uint32_t end = uint32_t(state.tokens.size() - 1u);
    npf_inplace_range(0u, end);
    npf_inplace_range(0u, to);
    if (state.tokens.size() - 1u > UINT32_MAX || !npf_inplace_sources_whole(state, end)) {
        return npf_inplace_state(npf_inplace_parts_cut(npf_inplace_parts(state), 0u, to),
                                 (const int32_t *)state.tokens.data());
    }
    for (const auto &ring : state.windows) {
        if (!npf_inplace_canonical(ring, end)) {
            throw std::runtime_error("npf in place state: invalid source window before cut");
        }
    }
    // The join replaces all window rings. Retain canonical list storage across the cut and append.
    Dsv41UserState prefix{};
    prefix.tokens = std::move(state.tokens);
    prefix.tokens.resize(size_t(to) + 1u);
    prefix.sources = std::move(state.sources);
    prefix.entries = std::move(state.entries);
    prefix.keys = std::move(state.keys);
    prefix.rings = std::move(state.rings);
    constexpr size_t floats = TT_DSV41_COMPRESS_STATE_SLOTS * TT_DSV41_COMPRESS_STATE_BYTES / sizeof(float);
    for (size_t s = 0; s < prefix.sources.size(); ++s) {
        const size_t entries = to / npf_inplace_source_ratio(prefix.sources[s]);
        prefix.entries[s].resize(entries * TT_DSV41_KV_ENTRY_BYTES);
        prefix.keys[s].resize(entries * npf_state_key_bytes);
        prefix.rings[s].resize(floats, 0.0f);
    }
    return prefix;
}
// A held state's parts as a turn begun from it finds them laid (npf_inplace_parts_lay), parts that end at the
// turn's start: its lists to there, whole chunks of both at either ratio, since the turn makes the rows from its
// start again, and each layer's carried rows the first home's carry of the turn's first chunk, their last the row
// before the start, of the state's ring and the engine's rows `kept` beside it (npf_inplace_kept). Throws unless a
// turn starts from the state's end and `kept` is its layers' rows.
static void npf_inplace_restart_check(const Dsv41UserState &state, const std::vector<uint8_t> &kept,
                                       uint32_t start) {
    const uint32_t end = uint32_t(state.tokens.size() - 1u);
    const uint32_t rows = end - start;
    const size_t each = size_t(rows) * TT_DSV41_WINDOW_ENTRY_BYTES;
    const bool extended = !rows && end >= npf_start_least + npf_start_grain &&
                          kept.size() == size_t(npf_start_grain) * TT_DSV41_WINDOW_ENTRY_BYTES * state.windows.size();
    if (!npf_start_from(end) || (!extended && kept.size() != state.windows.size() * each)) {
        throw std::runtime_error("npf in place state: a turn begins from a state of " +
                                 std::to_string(npf_start_least) + " positions or more with its " +
                                 std::to_string(state.windows.size()) + " layers' " +
                                 std::to_string(state.windows.size() * each) + " B of rows before its rings: " +
                                 std::to_string(end) + " positions with " + std::to_string(kept.size()) + " B");
    }
}
static void npf_inplace_restart_rings(const Dsv41UserState &state, const std::vector<uint8_t> &kept,
                                      std::vector<std::vector<uint8_t>> &carried_rows, bool previous = false) {
    const uint32_t end = uint32_t(state.tokens.size() - 1u);
    const uint32_t start = npf_start_floor(end) - (previous ? npf_start_grain : 0u);
    const uint32_t rows = end - start;
    const size_t each = size_t(rows) * TT_DSV41_WINDOW_ENTRY_BYTES;
    npf_inplace_restart_check(state, kept, start);
    carried_rows.resize(state.windows.size());
    for (size_t layer = 0; layer < state.windows.size(); ++layer) {
        std::vector<uint8_t> &carried = carried_rows[layer];
        carried.assign(size_t(npf_inplace_carried_rows) * TT_NPF_ENTRY_BYTES, uint8_t(0));
        for (uint32_t row = 0; row < rows; ++row) {
            std::copy_n(kept.begin() + ptrdiff_t(layer * each + size_t(row) * TT_DSV41_WINDOW_ENTRY_BYTES),
                        TT_DSV41_WINDOW_ENTRY_BYTES,
                        carried.begin() + ptrdiff_t(npf_inplace_carried_at(start, start - TT_DSV41_WINDOW + row)));
        }
        for (uint32_t p = end - TT_DSV41_WINDOW; p < start; ++p) {
            npf_state_ring_entry(state.windows[layer].data(), p % TT_DSV41_WINDOW_SLOTS,
                                 carried.data() + npf_inplace_carried_at(start, p));
        }
    }
}
static NpfInplaceParts npf_inplace_start_parts(const Dsv41UserState &state, const std::vector<uint8_t> &kept, bool previous = false) {
    NpfInplaceParts parts = npf_inplace_parts(state);
    const uint32_t start = npf_start_floor(parts.end) - (previous ? npf_start_grain : 0u);
    // The lists cut at the start in place, as npf_inplace_parts_cut(parts, 0, start) gives them: each a prefix.
    for (size_t s = 0; s < parts.sources.size(); ++s) {
        const uint32_t last = start / npf_inplace_source_ratio(parts.sources[s]);
        parts.entries[s].resize(size_t(last) * TT_DSV41_KV_ENTRY_BYTES);
        parts.chunks[s].resize(npf_inplace_chunks_bytes(last));
    }
    parts.end = start;
    npf_inplace_restart_rings(state, kept, parts.carried, previous);
    return parts;
}

// A tail checkpoint already holds its keys and entries in handoff order. Copy each
// retained prefix once and rebuild just the windows that depend on the restart position.
static Dsv41UserState npf_inplace_checkpoint(const Dsv41UserState &state, const std::vector<uint8_t> &kept,
                                            bool previous, bool defer_lists = false) {
    if (state.tokens.size() < 2u || state.tokens.size() - 1u > UINT32_MAX) {
        throw std::runtime_error("npf checkpoint: invalid source position count");
    }
    const uint32_t end = uint32_t(state.tokens.size() - 1u);
    npf_inplace_range(0u, end);
    if (!npf_start_from(end) || (previous && npf_start_floor(end) < npf_start_least + npf_start_grain) ||
        !npf_inplace_sources_whole(state, end)) {
        throw std::runtime_error("npf checkpoint: incomplete source state or invalid restart");
    }
    const uint32_t start = npf_start_floor(end) - (previous ? npf_start_grain : 0u);
    for (const auto &ring : state.windows) {
        if (!npf_inplace_canonical(ring, end)) {
            throw std::runtime_error("npf checkpoint: invalid source window");
        }
    }

    Dsv41UserState checkpoint{};
    checkpoint.tokens.assign(state.tokens.begin(), state.tokens.begin() + size_t(start) + 1u);
    checkpoint.sources = state.sources;
    // Shared positions retain their absolute slot. Replace only the oldest
    // rows missing from the current window and clear the new padding.
    static_assert(npf_start_least >= TT_DSV41_WINDOW && 2u * npf_start_grain <= TT_DSV41_WINDOW);
    npf_inplace_restart_check(state, kept, start);
    const uint32_t rows = end - start;
    checkpoint.windows = state.windows;
    for (size_t layer = 0; layer < checkpoint.windows.size(); ++layer) {
        auto *ring = checkpoint.windows[layer].data();
        npf_inplace_padding(start, [&](size_t at, size_t size) {
            std::memset(ring + at, 0, size);
            return true;
        });
        for (uint32_t row = 0; row < rows; ++row) {
            const uint32_t slot = (start - TT_DSV41_WINDOW + row) % TT_DSV41_WINDOW_SLOTS;
            npf_state_ring_put(ring, slot, kept.data() + (layer * rows + row) * TT_DSV41_WINDOW_ENTRY_BYTES);
        }
    }
    constexpr size_t ring_floats = TT_DSV41_COMPRESS_STATE_SLOTS * TT_DSV41_COMPRESS_STATE_BYTES / sizeof(float);
    for (size_t s = 0; s < state.sources.size(); ++s) {
        const size_t count = start / npf_inplace_source_ratio(state.sources[s]);
        if (!defer_lists) {
            checkpoint.entries.emplace_back(state.entries[s].begin(),
                                             state.entries[s].begin() + count * TT_DSV41_KV_ENTRY_BYTES);
            checkpoint.keys.emplace_back(state.keys[s].begin(), state.keys[s].begin() + count * npf_state_key_bytes);
        }
        checkpoint.rings.emplace_back(ring_floats, 0.0f);
    }
    return checkpoint;
}

// How two lists of `count` records of `each` bytes differ: the records unlike, and the first of them with its first
// byte unlike.
struct NpfUnlike {
    size_t records = 0, first = 0, byte = 0;
};
static NpfUnlike npf_unlike_records(const uint8_t *got, const uint8_t *want, size_t count, size_t each) {
    NpfUnlike unlike;
    for (size_t r = count; r-- > 0u;) {
        const uint8_t *a = got + r * each;
        const size_t byte = size_t(std::mismatch(a, a + each, want + r * each).first - a);
        if (byte != each) {
            unlike = {unlike.records + 1u, r, byte};
        }
    }
    return unlike;
}
// A state's parts against a reference's, a line a part, and the compared parts that differ.
struct NpfStateAgainst {
    std::string lines;
    uint32_t differ = 0;
};
// A part's line: equal, or how many of its records (`noun`, `each` bytes) differ and where the first does, record
// r named by `where`.
static void npf_inplace_part_against(NpfStateAgainst &against, const std::string &part, const char *noun,
                                     std::span<const uint8_t> got, std::span<const uint8_t> want, size_t each,
                                     const std::function<std::string(size_t)> &where) {
    if (got.size() != want.size()) {
        against.lines += "  " + part + ": " + std::to_string(got.size()) + " B against the reference's " +
                         std::to_string(want.size()) + "\n";
        ++against.differ;
        return;
    }
    const std::string count = std::to_string(got.size() / each) + " " + noun;
    const NpfUnlike unlike = npf_unlike_records(got.data(), want.data(), got.size() / each, each);
    if (unlike.records == 0u) {
        against.lines += "  " + part + ": equal, " + count + "\n";
        return;
    }
    const size_t at = unlike.first * each + unlike.byte;
    char bytes[64];
    std::snprintf(bytes, sizeof(bytes), "0x%02x, the reference's 0x%02x", got[at], want[at]);
    against.lines += "  " + part + ": " + std::to_string(unlike.records) + " of " + count + " differ, the first " +
                     where(unlike.first) + " at its byte " + std::to_string(unlike.byte) + " (" + bytes + ")\n";
    ++against.differ;
}
// Layer `layer`'s ring against the reference's: its held positions' entries by position, then the ring's other
// bytes.
static void npf_inplace_ring_against(NpfStateAgainst &against, uint32_t layer, const std::vector<uint8_t> &got,
                                     const std::vector<uint8_t> &want, uint32_t end) {
    const std::string part = "layer " + std::to_string(layer) + "'s ring";
    const uint32_t first = npf_inplace_ring_first(end), before = against.differ;
    const std::vector<uint8_t> got_rows = npf_inplace_carried(got, end), want_rows = npf_inplace_carried(want, end);
    npf_inplace_part_against(against, part, "positions",
                             std::span(got_rows).subspan(npf_inplace_carried_at(end, first)),
                             std::span(want_rows).subspan(npf_inplace_carried_at(end, first)), TT_NPF_ENTRY_BYTES,
                             [&](size_t row) { return "position " + std::to_string(first + row); });
    if (against.differ == before && got != want) {
        against.lines += "  " + part + ": unlike outside its held positions' slots\n";
        ++against.differ;
    }
}
// The reference's source `s` against the state's of the same layer: its entries, then its keys; absent where the
// state holds no such source.
static void npf_inplace_source_against(NpfStateAgainst &against, const Dsv41UserState &reference, size_t s,
                                       const Dsv41UserState &state) {
    const uint32_t layer = reference.sources[s], ratio = npf_inplace_source_ratio(layer);
    const std::string part = "layer " + std::to_string(layer) + "'s source";
    const size_t held = size_t(std::ranges::find(state.sources, layer) - state.sources.begin());
    if (held == state.sources.size()) {
        against.lines += "  " + part + ": absent from the state, the reference's " +
                         std::to_string(reference.entries[s].size() / TT_DSV41_KV_ENTRY_BYTES) +
                         " entries and keys not compared\n";
        return;
    }
    const auto where = [&](size_t e) {
        return "entry " + std::to_string(e) + " (position " + std::to_string(e * ratio) + ")";
    };
    npf_inplace_part_against(against, part, "entries", state.entries[held], reference.entries[s],
                             TT_DSV41_KV_ENTRY_BYTES, where);
    npf_inplace_part_against(against, part, "keys", state.keys[held], reference.keys[s], npf_state_key_bytes, where);
    const auto bytes = [](const std::vector<float> &ring) {
        return std::span((const uint8_t *)ring.data(), ring.size() * sizeof(float));
    };
    npf_inplace_part_against(against, part, "slots of its compressor's state ring", bytes(state.rings[held]),
                             bytes(reference.rings[s]), TT_DSV41_COMPRESS_STATE_BYTES,
                             [](size_t slot) { return "slot " + std::to_string(slot); });
}
// A state of a request in place against a reference's of the same prompt (prefill v1's), part by part: each of the
// state's rings by position and each of the reference's sources' entries and keys by entry, equal or the first
// that differs. The reference may hold rings past the state's (a whole state against a floored one) and sources
// the state has not: neither is compared and both are said. Throws on other ids, on fewer rings in the reference
// and on a source the reference has not.
static NpfStateAgainst npf_inplace_state_against(const Dsv41UserState &reference, const Dsv41UserState &state) {
    const bool sources = std::ranges::all_of(state.sources, [&](uint32_t layer) {
        return std::ranges::find(reference.sources, layer) != reference.sources.end();
    });
    if (reference.tokens != state.tokens || reference.tokens.size() < 2u ||
        reference.windows.size() < state.windows.size() || !sources) {
        throw std::runtime_error("npf in place state: the state of " + std::to_string(state.tokens.size()) + " ids, " +
                                 std::to_string(state.windows.size()) + " rings and " +
                                 std::to_string(state.sources.size()) + " sources is not of the reference's prompt (" +
                                 std::to_string(reference.tokens.size()) + " ids, " +
                                 std::to_string(reference.windows.size()) + " rings, " +
                                 std::to_string(reference.sources.size()) + " sources)");
    }
    const uint32_t end = uint32_t(state.tokens.size() - 1u);
    NpfStateAgainst against;
    for (uint32_t layer = 0; layer < state.windows.size(); ++layer) {
        npf_inplace_ring_against(against, layer, state.windows[layer], reference.windows[layer], end);
    }
    if (reference.windows.size() > state.windows.size()) {
        against.lines += "  the reference's rings of layers " + std::to_string(state.windows.size()) + " to " +
                         std::to_string(reference.windows.size() - 1u) + ": not compared, the state holds none\n";
    }
    for (size_t s = 0; s < reference.sources.size(); ++s) {
        npf_inplace_source_against(against, reference, s, state);
    }
    return against;
}

// The hash both ends of a hand-off say of `state` (dsv41_handoff_state_hash of its image).
static std::string npf_inplace_state_sha(const Dsv41UserState &state) {
    const Dsv41StateImage image = dsv41_handoff_state_image(state);
    return Sha256::hex(
        dsv41_handoff_state_hash(image.record, image.bytes.data(), image.bytes.size(), image.ids.data()));
}
// The first rings of a state of `rings` rings that a hand-off's image holds, the ones its hash is said of: every
// layer's of the model, else the encoder's (a state with some of the upper layers' rings has no image).
constexpr size_t npf_inplace_hashed_rings(size_t rings) {
    return rings == dsv41_dram_layers ? rings : std::min(rings, size_t(npf_pipe_max_layers));
}
// The positions a state in place of `rings` window rings ends at whole multiples of for a hand-off to take it, by
// its form. A floored state, the rings of the layers before the cache layer's alone (dsv41_rings_floored_at), ends
// at whole window tiles: decode lays its later layers' floor there (dsv41_floor_aligned). A state with a ring of
// every layer of the model ends at whole quads, the engine's own grain. Throws on any other count of rings.
constexpr uint32_t npf_inplace_state_floor(size_t rings) {
    if (dsv41_rings_floored_at(rings, npf_pipe_max_layers)) {
        return TT_MVMUL_TILE_DIM;
    }
    if (rings == dsv41_dram_layers) {
        return npf_end_grain;
    }
    throw std::runtime_error("npf in place state: a state of " + std::to_string(rings) + " window rings, not the " +
                             std::to_string(npf_pipe_max_layers) + " before the cache layer's or the model's " +
                             std::to_string(dsv41_dram_layers));
}
static_assert(dsv41_floor_aligned(npf_inplace_state_floor(npf_pipe_max_layers)) &&
              npf_inplace_state_floor(npf_pipe_max_layers) % npf_end_grain == 0u &&
              npf_inplace_state_floor(dsv41_dram_layers) == npf_end_grain);
// Why no hand-off takes `state`, a state in place, where it ends; empty where one does.
static std::string npf_inplace_state_untaken(const Dsv41UserState &state) {
    const uint32_t end = uint32_t(state.tokens.size() - 1u), floor = npf_inplace_state_floor(state.windows.size());
    if (end % floor == 0u) {
        return "";
    }
    return "a state of " + std::to_string(state.windows.size()) + " rings is handed off at whole " +
           std::to_string(floor) + "s of positions, not at " + std::to_string(end);
}
// A line's words for `state`'s hash: the hand-off's (npf_inplace_state_sha), or why it has none.
static std::string npf_inplace_state_hashed(const Dsv41UserState &state) {
    const std::string untaken = npf_inplace_state_untaken(state);
    return untaken.empty() ? "sha256 " + npf_inplace_state_sha(state) : "no hand-off's sha256 (" + untaken + ")";
}
// Those words for `state` as written under `directory` (dsv41_write_state). Where it has no hand-off's hash they
// end with the SHA-256 of the file's own bytes, which no hand-off says: two runs' states are compared by it.
static std::string npf_inplace_state_written_hashed(const Dsv41UserState &state, const std::string &directory) {
    const std::string hashed = npf_inplace_state_hashed(state);
    if (npf_inplace_state_untaken(state).empty()) {
        return hashed;
    }
    const std::vector<uint8_t> bytes = dsv41_read_file(dsv41_state_packed(directory), "a state's own bytes");
    Sha256 sha;
    sha.add(bytes.data(), bytes.size());
    return hashed + ", its file's own sha256 " + Sha256::hex(sha.finish());
}
// tt-lab npf-inplace-bench --state-against REFERENCE STATE (host): the state under `directory`, a run's
// --state-out, against the reference's under `reference` (a kept state of the few-homes prefill), part by part. The
// state's hash is said beside the reference's, whole and cut to the state's rings: a state in place holds the rings
// of the layers it ran, and both are hashed at the rings of them an image holds (npf_inplace_hashed_rings). Whether
// no compared part differs and the state's hash is the cut reference's; a state no hand-off takes where it ends has
// no such hash, which is said in its place (npf_inplace_state_hashed), and is the reference's by its parts alone.
static bool npf_inplace_state_same(const std::string &reference, const std::string &directory) {
    const Dsv41UserState want = dsv41_read_state(reference), got = dsv41_read_state(directory);
    const NpfStateAgainst against = npf_inplace_state_against(want, got);
    const size_t hashed = npf_inplace_hashed_rings(got.windows.size());
    Dsv41UserState cut = want, held = got;
    cut.windows.resize(hashed);
    held.windows.resize(hashed);
    const std::string said = npf_inplace_state_hashed(held), of_cut = npf_inplace_state_hashed(cut);
    cut.windows.resize(std::min(cut.windows.size(), size_t(npf_pipe_max_layers)));
    std::printf("npf in place state under %s against the reference's under %s, %zu positions:\n%s", directory.c_str(),
                reference.c_str(), want.tokens.size() - 1u, against.lines.c_str());
    std::printf("npf in place state: %u compared parts differ; of its %zu rings the %zu a hand-off's image holds and "
                "its %zu sources are %s, the reference's cut to those rings %s, and the reference's %zu rings "
                "whole %s, cut to the encoder's %s\n",
                against.differ, got.windows.size(), hashed, got.sources.size(), said.c_str(), of_cut.c_str(),
                want.windows.size(), npf_inplace_state_hashed(want).c_str(), npf_inplace_state_hashed(cut).c_str());
    return against.differ == 0u && said == of_cut;
}

// A ring's place's records (npf_ring_place) as a carry place's rows: the last of both the row before the request's
// end, a carry place's rows before the records zero.
static std::vector<uint8_t> npf_inplace_carried_of(const std::vector<uint8_t> &records) {
    std::vector<uint8_t> carried(size_t(npf_inplace_carried_rows) * TT_NPF_ENTRY_BYTES);
    if (records.size() > carried.size() || records.size() % TT_NPF_ENTRY_BYTES) {
        throw std::runtime_error("npf in place state: a ring's place's " + std::to_string(records.size()) +
                                 " B are not records of a carry place's " + std::to_string(npf_inplace_carried_rows));
    }
    std::ranges::copy(records, carried.end() - ptrdiff_t(records.size()));
    return carried;
}

// A source's lists on the chips: the layer that makes it, its pages (every chip's alike) and the chips its entries
// are read from, entry e and its index K chunk from chips[(e - first) / each % chips.size()]. An encoder's source is
// whole on every home, so any of them, and all in turn spread its read; the cache layer's is on every home in the
// request's order, each its own rows' entries, the first home's from entry `first`: 0, or where a turn begun from a
// held state starts, the entries before it laid on every home alike.
struct NpfInplaceSource {
    uint32_t layer;
    NpfPromptCaches caches;
    std::vector<uint32_t> chips;
    uint32_t each, first;
};
static size_t npf_inplace_source_chip(const NpfInplaceSource &source, uint32_t e) {
    return source.chips[(e < source.first ? e : e - source.first) / source.each % source.chips.size()];
}
// Throws unless `chip` answers the host: a chip that reads all ones ends every read of the run (npf_reads_lost).
// The tile asked is a worker every harvesting keeps (chip_workers' probe).
static void npf_inplace_chip_answers(TtSimApi &api, size_t chip) {
    constexpr uint32_t probe = 1u | 2u << 6;
    if (!tile_answers(api, chip, probe)) {
        throw std::runtime_error("npf in place state: chip " + std::to_string(chip) +
                                 " no longer answers the host's reads");
    }
}
// A layer's ring of a request as the chips hold it: its places in their positions' order, a place's records behind
// the one before's, the last record the row before the request's end. One place (npf_ring_place), or two where the
// place at the end holds fewer rows than the window's (npf_inplace_ring_joined).
using NpfInplaceRing = std::vector<NpfRingPlace>;
static uint32_t npf_inplace_ring_rows(const NpfInplaceRing &ring) {
    return std::accumulate(ring.begin(), ring.end(), 0u,
                           [](uint32_t rows, const NpfRingPlace &place) { return rows + place.rows; });
}
// A ring's places in a line's words: each one's chip and rows, in their order.
static std::string npf_inplace_ring_said(const NpfInplaceRing &ring) {
    std::string said;
    for (const NpfRingPlace &place : ring) {
        said += (said.empty() ? "chip " : " then chip ") + std::to_string(place.chip) + ", " +
                std::to_string(place.rows) + " rows";
    }
    return said;
}
// Throws unless the chips of a request's parts' places answer, each asked once, and each source's chips hold whole
// index K chunks of it.
static void npf_inplace_places_hold(TtSimApi &api, const std::vector<NpfInplaceRing> &rings,
                                    const std::vector<NpfInplaceSource> &sources) {
    std::set<size_t> chips;
    for (const NpfInplaceRing &ring : rings) {
        std::ranges::transform(ring, std::inserter(chips, chips.end()), &NpfRingPlace::chip);
    }
    for (const NpfInplaceSource &source : sources) {
        chips.insert(source.chips.begin(), source.chips.end());
        if (source.chips.empty() || source.each == 0u || source.each % TT_DSV41_INDEX_CHUNK_KEYS) {
            throw std::runtime_error("npf in place state: layer " + std::to_string(source.layer) + "'s source on " +
                                     std::to_string(source.chips.size()) + " chips, " + std::to_string(source.each) +
                                     " entries each, not whole index K chunks");
        }
    }
    for (size_t chip : chips) {
        npf_inplace_chip_answers(api, chip);
    }
}

// Bytes of a chip's DRAM as the host moves them through a channel's own window (read_dram_bytes, write_dram_bytes):
// `bytes` at `addr`, whole 32 B loads, and the host's bytes of them, a read's or a write's.
template<typename Byte> struct NpfInplacePieceOf {
    size_t chip;
    uint32_t channel, addr, bytes;
    Byte *host;
};
using NpfInplacePiece = NpfInplacePieceOf<uint8_t>;
using NpfInplaceLaidPiece = NpfInplacePieceOf<const uint8_t>;
constexpr uint32_t npf_inplace_load_bytes = 32u;
static_assert(TT_NPF_ENTRY_BYTES % npf_inplace_load_bytes == 0u &&
              TT_DSV41_KV_CHUNK_BYTES % npf_inplace_load_bytes == 0u &&
              TT_DSV41_INDEX_CHUNK_BYTES % npf_inplace_load_bytes == 0u &&
              npf_copy_tokens / 2u % TT_DSV41_KV_CHUNK_ENTRIES == 0u);
// Where a carry place's rows hold a ring's place's `rows` records: its last rows (npf_inplace_carried_of).
static size_t npf_inplace_records_at(uint32_t rows) {
    if (rows > npf_inplace_carried_rows) {
        throw std::runtime_error("npf in place state: a ring's place's " + std::to_string(rows) +
                                 " records are more than a carry place's " + std::to_string(npf_inplace_carried_rows));
    }
    return size_t(npf_inplace_carried_rows - rows) * TT_NPF_ENTRY_BYTES;
}
// A ring's place's rows' records as pieces, a record each, the place's record r in DRAM channel r % 8
// (npf_read_records) and its first row the record the place names: `records` the host's, a row's after another's.
template<typename Byte>
static void npf_inplace_ring_pieces(std::vector<NpfInplacePieceOf<Byte>> &pieces, const NpfRingPlace &ring,
                                    Byte *records) {
    constexpr uint32_t channels = TT_BH_DRAM_CHANNELS, record = TT_NPF_ENTRY_BYTES;
    for (uint32_t j = 0; j < ring.rows; ++j) {
        const uint32_t r = ring.first + j;
        pieces.push_back(
            {ring.chip, r % channels, ring.addr + r / channels * record, record, records + size_t(j) * record});
    }
}
// A ring's records as pieces, its places' in turn: `carried` the host's rows of a carry place, whose last rows the
// ring's records are (npf_inplace_records_at).
template<typename Byte>
static void npf_inplace_ring_pieces(std::vector<NpfInplacePieceOf<Byte>> &pieces, const NpfInplaceRing &ring,
                                    Byte *carried) {
    Byte *records = carried + npf_inplace_records_at(npf_inplace_ring_rows(ring));
    for (const NpfRingPlace &place : ring) {
        npf_inplace_ring_pieces(pieces, place, records);
        records += size_t(place.rows) * TT_NPF_ENTRY_BYTES;
    }
}
// Throws unless the source's pages hold `entries` entries and their keys.
static void npf_inplace_source_fits(const NpfInplaceSource &source, uint32_t entries) {
    if (npf_caches_hold(source.caches, entries)) {
        return;
    }
    throw std::runtime_error("npf in place state: layer " + std::to_string(source.layer) + "'s source's " +
                             std::to_string(entries) + " entries pass its " + std::to_string(source.caches.kv.size()) +
                             " main KV pages or its " + std::to_string(source.caches.index.size()) + " index K pages");
}
// A source's lists of entries [first, last) as pieces, each on the chip the source names for it: the main KV chunks
// from the one `first` begins (dsv41_kv_chunk), `kv` the host's, a chunk after another and the last whole
// (npf_inplace_kv_chunks_bytes), and the index K chunks that hold the entries' keys (dsv41_index_page_chunk),
// `index` the host's. Throws on entries past the source's pages.
template<typename Byte>
static void npf_inplace_source_pieces(std::vector<NpfInplacePieceOf<Byte>> &pieces, const NpfInplaceSource &source,
                                      uint32_t first, uint32_t last, Byte *kv, Byte *index) {
    constexpr uint32_t per = TT_DSV41_INDEX_CHUNK_KEYS, kv_per = TT_DSV41_KV_CHUNK_ENTRIES;
    npf_inplace_source_fits(source, last);
    for (uint32_t e = first; e < last; e += kv_per) {
        const TtDsv41DramChunk at = dsv41_kv_chunk(source.caches.kv.at(e / TT_DSV41_KV_PAGE_ENTRIES), e);
        pieces.push_back({npf_inplace_source_chip(source, e), at.channel, at.addr, TT_DSV41_KV_CHUNK_BYTES,
                          kv + size_t((e - first) / kv_per) * TT_DSV41_KV_CHUNK_BYTES});
    }
    for (uint32_t n = first / per; n * per < last; ++n) {
        const TtDsv41DramChunk at = dsv41_index_page_chunk(source.caches.index.at(n * per / TT_NPF_INDEX_PAGE_KEYS), n);
        pieces.push_back({npf_inplace_source_chip(source, n * per), at.channel, at.addr, TT_DSV41_INDEX_CHUNK_BYTES,
                          index + size_t(n - first / per) * TT_DSV41_INDEX_CHUNK_BYTES});
    }
}
// Main KV chunks as the chips' pages hold them (a chunk's entries' exponents, then their datums), a chunk after
// another, as their first `count` entries, an entry after another: the last chunk's places past them are cut.
// Throws unless the chunks are those of that many entries.
static std::vector<uint8_t> npf_inplace_kv_entries(const std::vector<uint8_t> &chunks, uint32_t count) {
    constexpr uint32_t exps = TT_DSV41_ATTN_CHUNKS, datums = TT_DSV41_KV_ENTRY_BYTES - exps;
    constexpr uint32_t per = TT_DSV41_KV_CHUNK_ENTRIES;
    if (chunks.size() != npf_inplace_kv_chunks_bytes(count)) {
        throw std::runtime_error("npf in place state: " + std::to_string(chunks.size()) +
                                 " B of main KV chunks are not the chunks of " + std::to_string(count) + " entries");
    }
    std::vector<uint8_t> entries(size_t(count) * TT_DSV41_KV_ENTRY_BYTES);
    for (size_t e = 0; e < count; ++e) {
        const uint8_t *chunk = chunks.data() + e / per * TT_DSV41_KV_CHUNK_BYTES;
        uint8_t *entry = entries.data() + e * TT_DSV41_KV_ENTRY_BYTES;
        std::copy_n(chunk + e % per * exps, exps, entry);
        std::copy_n(chunk + per * exps + e % per * datums, datums, entry + exps);
    }
    return entries;
}
// Entries, whole main KV chunks of them, as those chunks (npf_inplace_kv_entries' inverse). Throws on a last chunk
// that is not whole: what a lay writes past a list's end is not decided.
static std::vector<uint8_t> npf_inplace_kv_chunks(const std::vector<uint8_t> &entries) {
    constexpr uint32_t exps = TT_DSV41_ATTN_CHUNKS, datums = TT_DSV41_KV_ENTRY_BYTES - exps;
    constexpr uint32_t per = TT_DSV41_KV_CHUNK_ENTRIES;
    if (entries.size() % TT_DSV41_KV_CHUNK_BYTES) {
        throw std::runtime_error("npf in place state: " + std::to_string(entries.size()) +
                                 " B of entries are not whole main KV chunks");
    }
    std::vector<uint8_t> chunks(entries.size());
    for (size_t e = 0; e < entries.size() / TT_DSV41_KV_ENTRY_BYTES; ++e) {
        uint8_t *chunk = chunks.data() + e / per * TT_DSV41_KV_CHUNK_BYTES;
        const uint8_t *entry = entries.data() + e * TT_DSV41_KV_ENTRY_BYTES;
        std::copy_n(entry, exps, chunk + e % per * exps);
        std::copy_n(entry + exps, datums, chunk + per * exps + e % per * datums);
    }
    return chunks;
}
// Whether the 32 B at `load` are all ones: what the host reads of a chip its PCIe no longer reaches
// (pcie_read_failed).
static bool npf_inplace_load_lost(const uint8_t *load) {
    return std::all_of(load, load + npf_inplace_load_bytes, [](uint8_t byte) { return byte == 0xFFu; });
}
// fn(piece) for each of `pieces`, side by side over the process's standing threads, until one returns false: no
// thread starts another piece after it. The first piece that did, or none.
template<typename Byte, typename F>
static std::optional<size_t> npf_inplace_pieces_until(const std::vector<NpfInplacePieceOf<Byte>> &pieces, const F &fn) {
    const bool loads = std::ranges::all_of(pieces, [](const NpfInplacePieceOf<Byte> &piece) {
        return piece.bytes != 0u && (piece.addr | piece.bytes) % npf_inplace_load_bytes == 0u;
    });
    if (!loads) {
        throw std::runtime_error("npf in place state: a piece of a chip's DRAM that is not whole 32 B loads");
    }
    std::atomic<size_t> stopped = pieces.size();
    dsv41_pf_parallel(pieces.size(), [&](size_t i) {
        if (stopped.load() != pieces.size() || fn(pieces[i])) {
            return;
        }
        size_t none = pieces.size();
        stopped.compare_exchange_strong(none, i);
    });
    return stopped == pieces.size() ? std::nullopt : std::optional<size_t>(stopped);
}
// The error of a piece whose last load came back all ones: every read has ended, as npf_reads_lost names.
template<typename Byte> static std::runtime_error npf_inplace_piece_lost(const NpfInplacePieceOf<Byte> &piece) {
    return std::runtime_error("npf in place state: all ones from DRAM channel " + std::to_string(piece.channel) +
                              " at " + std::to_string(piece.addr) + ", every read ended: chip " +
                              std::to_string(piece.chip) + " no longer answers the host's reads");
}
// Only complete cache lines of the write-combining BAR4 DRAM mapping.
// The reader still checks every piece's last 32 bytes for a lost chip.
__attribute__((target("avx512f"), noinline))
static void npf_stream_lines(uint8_t *dst, const volatile uint8_t *src, uint32_t bytes) {
    for (uint32_t i = 0; i < bytes; i += 64u) {
        const volatile auto *line = (const volatile __m512i *)(src + i);
        __m512i value;
        __asm__ volatile("vmovntdqa %1, %0" : "=v"(value) : "m"(*line) : "memory");
        _mm512_storeu_si512(dst + i, value);
    }
}

static bool npf_stream_reads(TtSimApi &api) {
    static const bool enabled = [] {
        const char *s = std::getenv("TT_LAB_NPF_STREAM_READ");
        return s && std::string_view(s) == "1" && __builtin_cpu_supports("avx512f");
    }();
    return enabled && api.pci_mem_rd_bytes == silicon_pci_mem_rd_bytes;
}

static void npf_read_record(TtSimApi &api, const NpfInplacePiece &piece, bool stream) {
    const uint32_t window = uint32_t(piece.chip * bh_dram_channels + piece.channel);
    if (!stream || ((piece.addr | piece.bytes) & 63u)) {
        read_dram_bytes(api, window, piece.addr, (std::byte *)piece.host, piece.bytes);
        return;
    }
    dram_chunks(window, piece.addr, piece.bytes, [&](uint64_t copied, uint32_t bytes) {
        const auto at = silicon_pci_mem_ptr(dram_addr(window, piece.addr + copied), bytes);
        if (at.wc && ((uintptr_t(at.ptr) | bytes) & 63u) == 0u) {
            npf_stream_lines(piece.host + copied, at.ptr, bytes);
        } else {
            copy_from_mmio_scalar(piece.host + copied, at.ptr, bytes);
        }
    });
}

// `pieces` off the chips, side by side: a reader waits for each 32 B load's answer, so readers add up.
// A piece whose last load is all ones ends every reader before its next piece.
static void npf_inplace_read_pieces(TtSimApi &api, const std::vector<NpfInplacePiece> &pieces) {
    const bool stream = npf_stream_reads(api);
    using ReadClock = std::chrono::steady_clock;
    const auto before = npf_read_timed() ? ReadClock::now() : ReadClock::time_point{};
    const std::optional<size_t> lost = npf_inplace_pieces_until(pieces, [&](const NpfInplacePiece &piece) {
        npf_read_record(api, piece, stream);
        return !npf_inplace_load_lost(piece.host + piece.bytes - npf_inplace_load_bytes);
    });
    if (lost) {
        throw npf_inplace_piece_lost(pieces[*lost]);
    }
    if (npf_read_timed()) {
        const double us = std::chrono::duration<double, std::micro>(ReadClock::now() - before).count();
        size_t bytes = 0, aligned = 0;
        for (const auto &p : pieces) {
            bytes += p.bytes;
            if (((p.addr | p.bytes) & 63u) == 0u) aligned += p.bytes;
        }
        const char *s = std::getenv("TT_LAB_NPF_PACER_WAIT");
        const uint32_t mode = 128u | (stream ? 2u : 0u) | (s && std::string_view(s) == "1" ? 0u : 4u);
        std::printf("read_io mode=%u pieces=%zu bytes=%zu aligned=%zu us=%.1f\n", mode, pieces.size(), bytes,
                    aligned, us);
    }
}
// `pieces` onto the chips, side by side. A DRAM write that a stopped chip does not take stops the host's core
// (npf_write_lines), so every DRAM channel written is asked first whether it answers, and a writer reads its piece's
// last load back before it writes another: one unlike ends every writer before its next piece.
static void npf_inplace_write_pieces(TtSimApi &api, const std::vector<NpfInplaceLaidPiece> &pieces) {
    constexpr uint32_t load = npf_inplace_load_bytes;
    std::set<std::pair<size_t, uint32_t>> channels;
    for (const NpfInplaceLaidPiece &piece : pieces) {
        channels.insert({piece.chip, piece.channel});
    }
    for (const auto &[chip, channel] : channels) {
        if (!tile_answers(api, chip, dram_coord(channel))) {
            throw std::runtime_error("npf in place state: nothing written, DRAM channel " + std::to_string(channel) +
                                     " of chip " + std::to_string(chip) + " no longer answers the host's reads");
        }
    }
    std::atomic<bool> lost = false;
    const std::optional<size_t> unlike = npf_inplace_pieces_until(pieces, [&](const NpfInplaceLaidPiece &piece) {
        const uint32_t window = uint32_t(piece.chip * bh_dram_channels + piece.channel);
        const uint32_t last = piece.bytes - load;
        std::array<uint8_t, load> back;
        write_dram_bytes(api, window, piece.addr, (const std::byte *)piece.host, piece.bytes);
        read_dram_bytes(api, window, piece.addr + last, (std::byte *)back.data(), load);
        if (std::equal(back.begin(), back.end(), piece.host + last)) {
            return true;
        }
        if (npf_inplace_load_lost(back.data())) {
            lost = true;
        }
        return false;
    });
    if (unlike && lost) {
        throw npf_inplace_piece_lost(pieces[*unlike]);
    }
    if (unlike) {
        const NpfInplaceLaidPiece &piece = pieces[*unlike];
        throw std::runtime_error("npf in place state: chip " + std::to_string(piece.chip) + "'s DRAM channel " +
                                 std::to_string(piece.channel) + " does not read back the last load of " +
                                 std::to_string(piece.bytes) + " B written at " + std::to_string(piece.addr) +
                                 ": reset the Galaxy");
    }
}
// The parts of positions [from, end) of a request that ended at `end` positions, off the chips: layer l's carried
// rows from `rings`[l], whole, and of each of `sources`' lists those positions' entries and the index K chunks that
// hold their keys, from its chips; every chip asked first whether it answers. A piece a main KV chunk, an index K
// chunk or a ring's record, all side by side (npf_inplace_read_pieces); the last main KV chunk is read whole and
// cut at the end's entry.
static NpfInplaceParts npf_inplace_parts_read(TtSimApi &api, const std::vector<NpfInplaceRing> &rings,
                                              const std::vector<NpfInplaceSource> &sources, uint32_t from,
                                              uint32_t end) {
    npf_inplace_range(from, end);
    npf_inplace_places_hold(api, rings, sources);
    NpfInplaceParts parts{end, {}, {}, {}, {}, from};
    std::vector<std::vector<uint8_t>> kv(sources.size());
    std::vector<NpfInplacePiece> pieces;
    for (const NpfInplaceRing &ring : rings) {
        parts.carried.emplace_back(size_t(npf_inplace_carried_rows) * TT_NPF_ENTRY_BYTES);
        npf_inplace_ring_pieces(pieces, ring, parts.carried.back().data());
    }
    for (size_t s = 0; s < sources.size(); ++s) {
        const uint32_t ratio = npf_inplace_source_ratio(sources[s].layer), first = from / ratio, last = end / ratio;
        parts.sources.push_back(sources[s].layer);
        kv[s].resize(npf_inplace_kv_chunks_bytes(last - first));
        parts.chunks.emplace_back(npf_inplace_chunks_bytes(first, last));
        npf_inplace_source_pieces(pieces, sources[s], first, last, kv[s].data(), parts.chunks[s].data());
    }
    npf_inplace_read_pieces(api, pieces);
    if (npf_read_timed()) std::printf("read_parts from=%u end=%u layers=%zu sweep_us=%.1f\n",
                                    from, end, rings.size(), npf_read_sweep_ms * 1000.);
    for (size_t s = 0; s < sources.size(); ++s) {
        const uint32_t ratio = npf_inplace_source_ratio(sources[s].layer);
        parts.entries.push_back(npf_inplace_kv_entries(kv[s], end / ratio - from / ratio));
    }
    return parts;
}
// A whole request's parts: those of every position to its end.
static NpfInplaceParts npf_inplace_parts_read(TtSimApi &api, const std::vector<NpfInplaceRing> &rings,
                                              const std::vector<NpfInplaceSource> &sources, uint32_t end) {
    return npf_inplace_parts_read(api, rings, sources, 0u, end);
}
// `pieces` with a piece of each chip in turn, a chip's in their order. Writers side by side then spread over the
// chips: a chip's pieces one after another all wait on its one link, 2.9 GB/s for a whole lay (measured).
static std::vector<NpfInplaceLaidPiece> npf_inplace_pieces_in_turn(const std::vector<NpfInplaceLaidPiece> &pieces) {
    // Group the kth write on each chip. Original input order breaks
    // ties, so a stable counting pass gives exactly the sorted schedule.
    if (pieces.empty()) return {};
    std::array<size_t, TT_EP32_CHIPS> counts{};
    std::map<size_t, size_t> extra;
    std::vector<size_t> ranks;
    ranks.reserve(pieces.size());
    size_t longest = 0;
    for (const auto &piece : pieces) {
        size_t &count = piece.chip < counts.size() ? counts[piece.chip] : extra[piece.chip];
        ranks.push_back(count++);
        longest = std::max(longest, count);
    }
    std::vector<size_t> cursor(longest);
    for (size_t rank : ranks) ++cursor[rank];
    size_t offset = 0;
    for (auto &count : cursor) {
        const size_t n = count;
        count = offset;
        offset += n;
    }
    std::vector<NpfInplaceLaidPiece> turned(pieces.size());
    for (size_t i = 0; i < pieces.size(); ++i)
        turned[cursor[ranks[i]]++] = pieces[i];
    return turned;
}
// `source` as its chip `chip` alone holds it, for a source every one of its chips holds whole.
static NpfInplaceSource npf_inplace_source_on(const NpfInplaceSource &source, uint32_t chip) {
    return {source.layer, source.caches, {chip}, source.each, source.first};
}
// Throws unless `parts` are a whole state's that a lay places at `rings` and `sources`: a ring a place, and the
// sources the places', each laid whole on every chip of its place. Its end is whole chunks of npf_copy_tokens
// positions: a lay writes whole main KV chunks.
static void npf_inplace_lay_holds(const std::vector<NpfInplaceRing> &rings,
                                  const std::vector<NpfInplaceSource> &sources, const NpfInplaceParts &parts) {
    npf_inplace_parts_hold(parts);
    if (parts.from == 0u && parts.end % npf_copy_tokens == 0u && rings.size() == parts.carried.size() &&
        std::ranges::equal(sources, parts.sources, {}, &NpfInplaceSource::layer)) {
        return;
    }
    throw std::runtime_error("npf in place state: places for " + std::to_string(rings.size()) + " rings and " +
                             std::to_string(sources.size()) + " sources are not those of the " +
                             std::to_string(parts.carried.size()) + " rings and " +
                             std::to_string(parts.sources.size()) + " sources of parts from position " +
                             std::to_string(parts.from) + " to " + std::to_string(parts.end) + ", whole chunks of " +
                             std::to_string(npf_copy_tokens));
}
// The lay's pull: a held state's lists staged once where every chip reads them,
// and each chip's pullers' lists of runs from there to its pages (TtNpfPullJob); the rings stay the host's writes.
// A buffer of the stage: its host mapping, the address a chip reads it at through its PCIe tile, and its bytes.
struct NpfPullBuffer {
    std::byte *host;
    uint64_t address;
    uint32_t bytes;
    // Where an IOMMU translates, the address each chip reads it at, chip by chip (the host's buffer pinned to each
    // chip's device); empty: every chip reads it at `address`.
    std::vector<uint64_t> of_chip;
};
// The stage's buffers, the KMD's DMA buffers of chip 0 (`kmd`, unmapped with the stage) or a test's own, and
// whether a state they or a puller's list do not hold has been said.
struct NpfPullStage {
    std::vector<NpfPullBuffer> buffers;
    bool kmd = false, told = false;
    // The host's region pinned to every chip where an IOMMU translates (npf_pull_stage_open), unmapped with the
    // stage; its pins end with the devices' fds.
    void *pinned = nullptr;
    size_t pinned_bytes = 0;
    NpfPullStage() = default;
    NpfPullStage(const NpfPullStage &) = delete;
    NpfPullStage &operator=(const NpfPullStage &) = delete;
    ~NpfPullStage() {
        for (const NpfPullBuffer &buffer : buffers) {
            if (kmd && pinned == nullptr) {
                munmap(buffer.host, buffer.bytes);
            }
        }
        if (pinned != nullptr) {
            munmap(pinned, pinned_bytes);
        }
    }
};
// An entry of a puller's list is this many bytes at the most: a run's longer ones are cut, so that a chip's runs
// spread evenly over its pullers.
constexpr uint32_t npf_pull_entry_most = 0x10000u;
// The host's bytes into the stage: `bytes` from `from` to buffer `buffer` at `at`.
struct NpfPullCopy {
    const uint8_t *from;
    uint32_t buffer, at, bytes;
};
// A run of the stage the pullers lay: `bytes` of buffer `buffer` from `at` to DRAM channel `channel` at `addr`.
struct NpfPullRun {
    uint32_t buffer, at, channel, addr, bytes;
};
// A lay's pull: its copies into the stage, its sources' runs (source s's from runs_of[s] to runs_of[s + 1]), and of
// each chip the images of its pullers' lists (a line its count's, then its entries).
struct NpfPullPlan {
    std::vector<NpfPullCopy> copies;
    std::vector<NpfPullRun> runs;
    std::vector<size_t> runs_of;
    std::map<size_t, std::array<std::vector<uint8_t>, npf_pull_tiles>> lists;
};
// The bytes a stage holds a state of up to `positions` positions in: each of `sources`' lists, its main KV chunks
// and its index K chunks, and a piece more a buffer, which holds pieces whole.
static size_t npf_pull_stage_bytes(const std::vector<NpfInplaceSource> &sources, uint32_t positions) {
    size_t bytes = 0;
    for (const NpfInplaceSource &source : sources) {
        const uint32_t entries = positions / npf_inplace_source_ratio(source.layer);
        bytes += npf_inplace_kv_chunks_bytes(entries) + npf_inplace_chunks_bytes(entries);
    }
    return bytes;
}
// Stages `pieces` of a source's lists into `plan` from buffer `buffer` at `at` on, by channel and address so that
// pieces adjacent in a channel's pages are adjacent in the stage, each piece whole in one buffer: its copies, and
// its runs, adjacent pieces of a channel joined. False when they pass the stage's buffers.
static bool npf_pull_stage_pieces(NpfPullPlan &plan, const NpfPullStage &stage, std::vector<NpfInplaceLaidPiece> pieces,
                                  uint32_t &buffer, uint32_t &at) {
    std::ranges::sort(pieces, {},
                      [](const NpfInplaceLaidPiece &piece) { return std::pair(piece.channel, piece.addr); });
    const size_t first = plan.runs.size();
    for (const NpfInplaceLaidPiece &piece : pieces) {
        while (buffer < stage.buffers.size() && at + uint64_t(piece.bytes) > stage.buffers[buffer].bytes) {
            ++buffer;
            at = 0u;
        }
        if (buffer == stage.buffers.size()) {
            return false;
        }
        NpfPullCopy *copy = plan.copies.empty() ? nullptr : &plan.copies.back();
        if (copy && copy->buffer == buffer && copy->at + copy->bytes == at && copy->from + copy->bytes == piece.host) {
            copy->bytes += piece.bytes;
        } else {
            plan.copies.push_back({piece.host, buffer, at, piece.bytes});
        }
        NpfPullRun *run = plan.runs.size() == first ? nullptr : &plan.runs.back();
        if (run && run->buffer == buffer && run->at + run->bytes == at && run->channel == piece.channel &&
            run->addr + run->bytes == piece.addr) {
            run->bytes += piece.bytes;
        } else {
            plan.runs.push_back({buffer, at, piece.channel, piece.addr, piece.bytes});
        }
        at += piece.bytes;
    }
    return true;
}
// A puller's list's image: its count's line, then its entries.
static std::vector<uint8_t> npf_pull_list_image(const std::vector<TtNpfPullEntry> &entries) {
    std::vector<uint8_t> image(64u + entries.size() * sizeof(TtNpfPullEntry));
    const uint32_t count = uint32_t(entries.size());
    std::memcpy(image.data(), &count, sizeof(count));
    std::memcpy(image.data() + 64u, entries.data(), entries.size() * sizeof(TtNpfPullEntry));
    return image;
}
// The pull of the sources' lists whose pieces on a chip of theirs are `pieces`[s], through the stage: the sources
// staged in turn, then for each chip its sources' runs cut into entries (npf_pull_entry_most bytes at the most, none
// across a 4 GB line of the address a chip reads) and dealt to its pullers, each entry to the one with the fewest
// bytes. None when the stage or a puller's list does not hold them.
static std::optional<NpfPullPlan> npf_pull_plan(const NpfPullStage &stage,
                                                const std::vector<NpfInplaceSource> &sources,
                                                const std::vector<std::vector<NpfInplaceLaidPiece>> &pieces) {
    NpfPullPlan plan;
    uint32_t buffer = 0, at = 0;
    for (const std::vector<NpfInplaceLaidPiece> &of : pieces) {
        plan.runs_of.push_back(plan.runs.size());
        if (!npf_pull_stage_pieces(plan, stage, of, buffer, at)) {
            return std::nullopt;
        }
    }
    plan.runs_of.push_back(plan.runs.size());
    // A chip's lists by the sources it holds, alike for every chip of the same sources where every chip reads the
    // stage at the same addresses; each chip's own where an IOMMU gives each its own.
    const bool own = std::ranges::any_of(stage.buffers, [](const NpfPullBuffer &b) { return !b.of_chip.empty(); });
    std::map<uint64_t, std::array<std::vector<uint8_t>, npf_pull_tiles>> of_sources;
    std::map<size_t, uint64_t> chips;
    for (size_t s = 0; s < sources.size(); ++s) {
        for (const uint32_t chip : sources[s].chips) {
            chips[chip] |= uint64_t(1) << s;
        }
    }
    for (const auto &[chip, held] : chips) {
        const auto found = own ? of_sources.end() : of_sources.find(held);
        if (found != of_sources.end()) {
            plan.lists[chip] = found->second;
            continue;
        }
        std::array<std::vector<TtNpfPullEntry>, npf_pull_tiles> lists;
        std::array<uint64_t, npf_pull_tiles> dealt{};
        for (size_t s = 0; s < sources.size(); ++s) {
            for (size_t r = plan.runs_of[s]; held >> s & 1u && r < plan.runs_of[s + 1u]; ++r) {
                const NpfPullRun &run = plan.runs[r];
                for (uint32_t done = 0; done < run.bytes;) {
                    const NpfPullBuffer &from = stage.buffers[run.buffer];
                    const uint64_t address = (from.of_chip.empty() ? from.address : from.of_chip.at(chip)) + run.at +
                                             done;
                    const uint64_t line = (address | 0xFFFFFFFFull) + 1u;
                    const uint32_t bytes = uint32_t(std::min<uint64_t>(
                        {uint64_t(run.bytes - done), uint64_t(npf_pull_entry_most), line - address}));
                    const size_t p = size_t(std::ranges::min_element(dealt) - dealt.begin());
                    lists[p].push_back({uint32_t(address), uint32_t(address >> 32), run.channel, run.addr + done,
                                        bytes, {}});
                    dealt[p] += bytes;
                    done += bytes;
                }
            }
        }
        std::array<std::vector<uint8_t>, npf_pull_tiles> images;
        for (uint32_t p = 0; p < npf_pull_tiles; ++p) {
            if (lists[p].size() > TT_NPF_PULL_LIST_ENTRIES) {
                return std::nullopt;
            }
            images[p] = npf_pull_list_image(lists[p]);
        }
        plan.lists[chip] = images;
        if (!own) {
            of_sources[held] = images;
        }
    }
    return plan;
}
// The plan's copies into the stage, side by side, ordered before the host's writes that follow.
static void npf_pull_stage_copy(const NpfPullStage &stage, const NpfPullPlan &plan) {
    dsv41_pf_parallel(plan.copies.size(), [&](size_t i) {
        const NpfPullCopy &copy = plan.copies[i];
        std::memcpy(stage.buffers[copy.buffer].host + copy.at, copy.from, copy.bytes);
    });
    std::atomic_thread_fence(std::memory_order_seq_cst);
}
// What a lay writes (npf_inplace_parts_lay): the host's pieces, whose bytes are the parts', the sources' main KV
// chunks `kv` and the pull's lists, and with a pull its plan; and the bytes that land, of them those the pullers lay.
struct NpfInplaceLayWrites {
    std::vector<std::vector<uint8_t>> kv;
    std::vector<NpfInplaceLaidPiece> pieces;
    std::optional<NpfPullPlan> pull;
    size_t laid = 0, pulled = 0;
};
// A held state's lay (npf_inplace_parts_lay): its `parts` and where they go, its `rings` and its `sources`. A packed
// chunk's turns are a lay each, onto their own homes (npf_inplace_packed_lay).
struct NpfInplaceLay {
    const std::vector<NpfInplaceRing> &rings;
    const std::vector<NpfInplaceSource> &sources;
    const NpfInplaceParts &parts;
    // entries are already transposed by NpfPackedLists in this lay only.
    bool device_order = false;
};

// Build the lists at the restart grain in device order, directly from
// canonical state. Every worker owns whole index and main KV chunks.
// Only the packed state writer consumes this representation.
struct NpfPackedLists {
    NpfInplaceParts parts{};
    // A short lane already runs on its own worker. Avoid dispatching the
    // standing pool twice per lane or re-entering it from a worker.
    void convert(const Dsv41UserState &state, const std::vector<uint8_t> &kept, bool own_worker = false) {
        const auto run = [own_worker](size_t jobs, const auto &fn) {
            if (own_worker) {
                for (size_t i = 0; i < jobs; ++i) fn(i);
            } else {
                dsv41_pf_parallel(jobs, fn);
            }
        };
        if (state.tokens.size() < 2u || state.tokens.size() - 1u > UINT32_MAX)
            throw std::runtime_error("npf packed lists: missing or oversized state");
        const uint32_t end = uint32_t(state.tokens.size() - 1u);
        npf_inplace_range(0u, end);
        if (!npf_inplace_sources_whole(state, end))
            throw std::runtime_error("npf packed lists: incomplete sources");
        const size_t count = state.sources.size();
        parts.end = npf_start_floor(end);
        parts.sources = state.sources;
        parts.entries.resize(count);
        parts.chunks.resize(count);
        constexpr uint32_t block = TT_DSV41_INDEX_CHUNK_KEYS;
        constexpr uint32_t per = TT_DSV41_KV_CHUNK_ENTRIES;
        static_assert(block % per == 0u);
        run(count + state.windows.size(), [&](size_t i) {
            if (i < count) {
                const uint32_t last = parts.end / npf_inplace_source_ratio(state.sources[i]);
                if (last % block) throw std::runtime_error("npf packed lists: fractional index chunk");
                parts.entries[i].resize(size_t(last) * TT_DSV41_KV_ENTRY_BYTES);
                parts.chunks[i].resize(npf_inplace_chunks_bytes(last));
            } else {
                const auto &ring = state.windows[i - count];
                if (!npf_inplace_canonical(ring, end))
                    throw std::runtime_error("npf packed lists: invalid window");
            }
        });
        constexpr size_t strips = 16;
        run(count * strips + 1u, [&](size_t i) {
            if (i == count * strips) {
                npf_inplace_restart_rings(state, kept, parts.carried);
                return;
            }
            const size_t s = i / strips, lane = i % strips;
            const size_t blocks = parts.end / npf_inplace_source_ratio(state.sources[s]) / block;
            const size_t first = blocks * lane / strips * block;
            const size_t limit = blocks * (lane + 1u) / strips * block;
            constexpr uint32_t exps = TT_DSV41_ATTN_CHUNKS, datums = TT_DSV41_KV_ENTRY_BYTES - exps;
            for (size_t e = first; e < limit; ++e) {
                auto *chunk = parts.entries[s].data() + e / per * TT_DSV41_KV_CHUNK_BYTES;
                const auto *entry = state.entries[s].data() + e * TT_DSV41_KV_ENTRY_BYTES;
                std::copy_n(entry, exps, chunk + e % per * exps);
                std::copy_n(entry + exps, datums, chunk + per * exps + e % per * datums);
                npf_state_key_put(parts.chunks[s].data() + e / block * TT_DSV41_INDEX_CHUNK_BYTES,
                                  uint32_t(e % block), state.keys[s].data() + e * npf_state_key_bytes);
            }
        });
        npf_inplace_parts_hold(parts);
    }
};

// Held states' `lays` as a lay writes them: of each, layer l's carried rows' records to its rings[l], and source s's
// lists whole to every chip of its sources[s]. With `stage` the lists are its pull's, the pullers' of the table's
// chunk `place`, where the stage and the pullers' lists hold them, every lay's sources staged in turn and a chip's
// pullers given its own lay's alone: the host writes the rings and those lists.
static NpfInplaceLayWrites npf_inplace_lay_writes(const std::vector<NpfInplaceLay> &lays, const NpfPullStage *stage,
                                                  uint32_t place) {
    NpfInplaceLayWrites writes;
    std::vector<NpfInplaceSource> sources;
    size_t records = 0;
    for (const NpfInplaceLay &lay : lays) {
        sources.insert(sources.end(), lay.sources.begin(), lay.sources.end());
        for (const auto &ring : lay.rings) records += npf_inplace_ring_rows(ring);
    }
    // Staged lists append one descriptor per chip and pull tile.
    writes.pieces.reserve(records + (stage ? TT_EP32_CHIPS * npf_pull_tiles : 0u));
    writes.kv.resize(sources.size());
    size_t offset = 0;
    std::vector<std::vector<NpfInplaceLaidPiece>> pulled;
    pulled.reserve(sources.size());
    for (const NpfInplaceLay &lay : lays) {
        for (size_t layer = 0; layer < lay.rings.size(); ++layer) {
            npf_inplace_ring_pieces(writes.pieces, lay.rings[layer], lay.parts.carried[layer].data());
        }
        if (!lay.device_order) {
            npf_list_work(lay.parts.end, lay.sources.size(), [&](size_t s) {
                writes.kv[offset + s] = npf_inplace_kv_chunks(lay.parts.entries[s]);
            });
        }
        for (size_t s = 0; s < lay.sources.size(); ++s) {
            const NpfInplaceSource &source = lay.sources[s];
            const uint32_t last = lay.parts.end / npf_inplace_source_ratio(source.layer);
            const auto &chunks = lay.device_order ? lay.parts.entries[s] : writes.kv[offset];
            ++offset;
            if (source.chips.empty()) {
                throw std::runtime_error("npf in place state: layer " + std::to_string(source.layer) +
                                         "'s source is on no chip");
            }
            npf_inplace_source_pieces(pulled.emplace_back(), npf_inplace_source_on(source, source.chips.front()), 0u,
                                      last, chunks.data(), lay.parts.chunks[s].data());
        }
    }
    const auto bytes_of = [](const std::vector<NpfInplaceLaidPiece> &pieces) {
        return std::accumulate(pieces.begin(), pieces.end(), size_t(0),
                               [](size_t bytes, const NpfInplaceLaidPiece &piece) { return bytes + piece.bytes; });
    };
    writes.laid = bytes_of(writes.pieces);
    for (size_t s = 0; s < sources.size(); ++s) {
        writes.pulled += bytes_of(pulled[s]) * sources[s].chips.size();
    }
    writes.laid += writes.pulled;
    writes.pull = stage ? npf_pull_plan(*stage, sources, pulled) : std::nullopt;
    if (writes.pull) {
        for (const auto &[chip, lists] : writes.pull->lists) {
            for (uint32_t p = 0; p < npf_pull_tiles; ++p) {
                writes.pieces.push_back({chip, p % TT_BH_DRAM_CHANNELS, npf_pull_list_addr(place, p),
                                         uint32_t(lists[p].size()), lists[p].data()});
            }
        }
        return writes;
    }
    writes.pulled = 0;
    for (size_t s = 0; s < sources.size(); ++s) {
        for (const uint32_t chip : sources[s].chips) {
            for (NpfInplaceLaidPiece piece : pulled[s]) {
                piece.chip = chip;
                writes.pieces.push_back(piece);
            }
        }
    }
    return writes;
}
// Held states' `lays` onto the chips (npf_inplace_parts_read's inverse), all side by side
// (npf_inplace_write_pieces), as npf_inplace_lay_writes writes them. With `pull` the sources' lists are left to the
// pullers of the table's chunk `place`, which lay them at that chunk's lap 0 (TtNpfPullJob); states their stage or a
// puller's list does not hold are written whole by the host, said once. Throws before any write unless each lay's
// parts are its places' (npf_inplace_lay_holds). The bytes laid, and of them those left to the pullers.
struct NpfInplaceLayBytes {
    size_t laid, pulled;
};
static NpfInplaceLayBytes npf_inplace_parts_lay(TtSimApi &api, const std::vector<NpfInplaceLay> &lays,
                                                NpfPullStage *pull, uint32_t place) {
    uint32_t positions = 0;
    for (const NpfInplaceLay &lay : lays) {
        npf_inplace_lay_holds(lay.rings, lay.sources, lay.parts);
        npf_inplace_places_hold(api, lay.rings, lay.sources);
        positions += lay.parts.end;
    }
    using LayClock = std::chrono::steady_clock;
    const auto began = LayClock::now();
    const NpfInplaceLayWrites writes = npf_inplace_lay_writes(lays, pull, place);
    const auto planned = LayClock::now();
    if (pull && !writes.pull && !pull->told) {
        pull->told = true;
        std::printf("npf in place lay: a state of %u positions is written whole by the host: its lists pass the "
                    "pull's stage of %zu buffers or a puller's list of %u entries; said once\n",
                    positions, pull->buffers.size(), TT_NPF_PULL_LIST_ENTRIES);
    }
    if (writes.pull) {
        npf_pull_stage_copy(*pull, *writes.pull);
    }
    const auto staged = LayClock::now();
    const auto pieces = npf_inplace_pieces_in_turn(writes.pieces);
    const auto ordered = LayClock::now();
    npf_inplace_write_pieces(api, pieces);
    if (std::getenv("TT_LAB_NPF_OVERLAP_PROFILE")) {
        const auto ended = LayClock::now();
        const auto ms = [](auto d) { return std::chrono::duration<double, std::milli>(d).count(); };
        std::printf("npf list write lanes=%zu pieces=%zu plan_ms=%.3f stage_ms=%.3f order_ms=%.3f write_ms=%.3f\n",
                    lays.size(), pieces.size(), ms(planned - began), ms(staged - planned), ms(ordered - staged),
                    ms(ended - ordered));
    }
    return {writes.laid, writes.pulled};
}
// The compressed lists already reside on these chips. Only the restart window changes address.
static size_t npf_inplace_window_pieces(const Dsv41UserState &state, const std::vector<uint8_t> &kept,
                                        const std::vector<NpfInplaceRing> &rings,
                                        std::vector<std::vector<uint8_t>> &rows,
                                        std::vector<NpfInplaceLaidPiece> &pieces) {
    const size_t begin = pieces.size();
    npf_inplace_restart_rings(state, kept, rows);
    if (rings.size() != rows.size()) throw std::runtime_error("resident window layer count mismatch");
    for (size_t layer = 0; layer < rings.size(); ++layer) {
        npf_inplace_ring_pieces(pieces, rings[layer], static_cast<const uint8_t *>(rows[layer].data()));
    }
    return std::accumulate(pieces.begin() + ptrdiff_t(begin), pieces.end(), size_t(0),
                           [](size_t bytes, const auto &piece) { return bytes + piece.bytes; });
}
static size_t npf_inplace_lay_windows(TtSimApi &api, const Dsv41UserState &state, const std::vector<uint8_t> &kept,
                                      const std::vector<NpfInplaceRing> &rings) {
    std::vector<std::vector<uint8_t>> rows;
    std::vector<NpfInplaceLaidPiece> pieces;
    const size_t bytes = npf_inplace_window_pieces(state, kept, rings, rows, pieces);
    npf_inplace_write_pieces(api, npf_inplace_pieces_in_turn(pieces));
    return bytes;
}
// One held state's lay.
static NpfInplaceLayWrites npf_inplace_lay_writes(const std::vector<NpfInplaceRing> &rings,
                                                  const std::vector<NpfInplaceSource> &sources,
                                                  const NpfInplaceParts &parts, const NpfPullStage *stage,
                                                  uint32_t place) {
    return npf_inplace_lay_writes({{rings, sources, parts}}, stage, place);
}
static NpfInplaceLayBytes npf_inplace_parts_lay(TtSimApi &api, const std::vector<NpfInplaceRing> &rings,
                                                const std::vector<NpfInplaceSource> &sources,
                                                const NpfInplaceParts &parts, NpfPullStage *pull = nullptr,
                                                uint32_t place = 0u) {
    return npf_inplace_parts_lay(api, {{rings, sources, parts}}, pull, place);
}
// Whether a lay's lists are pulled by the chips (TT_LAB_LAY_PULL=1), asked once at a server's or a bench's open.
static bool npf_lay_pull_asked() {
    const char *asked = std::getenv("TT_LAB_LAY_PULL");
    return asked != nullptr && std::string_view(asked) == "1";
}
// The pull's stage, opened once: the KMD's DMA buffers of chip 0 (4 MB at the most each, a kernel's contiguous pages,
// and TENSTORRENT_MAX_DMA_BUFS at the most), enough for `bytes` (npf_pull_stage_bytes) where the KMD gives them.
// Every chip reads them at their physical addresses through its PCIe tile's low window (require_direct_dma_range;
// host-read-bench --shared). A state past the buffers the KMD gave is written by the host.
// The IOMMU type of the device behind `fd` as sysfs names it ("identity" where its DMA addresses are the host's
// physical ones, "DMA-FQ" or "DMA" where the IOMMU translates them per device); "none" where it has no group.
static std::string npf_device_iommu_type(int fd) {
    tenstorrent_get_device_info info{};
    info.in.output_size_bytes = sizeof(info.out);
    if (ioctl(fd, TENSTORRENT_IOCTL_GET_DEVICE_INFO, &info) != 0) {
        throw std::runtime_error("npf pull: GET_DEVICE_INFO: " + std::string(std::strerror(errno)));
    }
    char path[96];
    std::snprintf(path, sizeof(path), "/sys/bus/pci/devices/%04x:%02x:%02x.%x/iommu_group/type",
                  unsigned(info.out.pci_domain), unsigned(info.out.bus_dev_fn >> 8),
                  unsigned((info.out.bus_dev_fn >> 3) & 31u), unsigned(info.out.bus_dev_fn & 7u));
    FILE *file = std::fopen(path, "r");
    if (file == nullptr) {
        return "none";
    }
    char type[32] = {};
    const bool read = std::fgets(type, sizeof(type), file) != nullptr;
    std::fclose(file);
    std::string named = read ? std::string(type) : std::string("unreadable");
    while (!named.empty() && (named.back() == '\n' || named.back() == ' ')) {
        named.pop_back();
    }
    return named;
}
static void npf_pull_stage_open(NpfPullStage &stage, size_t bytes) {
    const int fd = current_runtime->devices[0].fd;
    tenstorrent_get_device_info info{};
    info.in.output_size_bytes = sizeof(info.out);
    if (ioctl(fd, TENSTORRENT_IOCTL_GET_DEVICE_INFO, &info) != 0) {
        throw std::runtime_error("npf pull: GET_DEVICE_INFO: " + std::string(std::strerror(errno)));
    }
    uint32_t most =
        uint32_t(std::min<uint64_t>(4u << 20, 1ull << std::min<uint32_t>(info.out.max_dma_buf_size_log2, 31u)));
    if (most <= TT_DSV41_KV_CHUNK_BYTES) {
        throw std::runtime_error("npf pull: the KMD's DMA buffers of " + std::to_string(most) +
                                 " B hold no main KV chunk");
    }
    stage.kmd = true;
    // Every chip reads the stage at the physical addresses its buffers were given, which are the host's only where
    // every chip's IOMMU group passes DMA through ("identity", iommu=pt): where an IOMMU translates, an address is the
    // allocating chip's alone, and another chip's reads of it fault (IO page
    // faults, a chip that then answered the host no more). The pull is off there: every lay is the host's.
    std::string translating;
    for (size_t chip = 0; chip < current_runtime->chip_count && translating.empty(); ++chip) {
        const std::string type = npf_device_iommu_type(current_runtime->devices[chip].fd);
        if (type != "identity" && type != "none") {
            translating = "chip " + std::to_string(chip) + "'s IOMMU group is \"" + type + "\"";
        }
    }
    // Where an IOMMU translates, one region of the host's memory, pinned to every chip's device: each chip reads the
    // same bytes at the address its own IOMMU gives them (TENSTORRENT_IOCTL_PIN_PAGES, as pin_host_buffer).
    if (!translating.empty()) {
        const size_t region = (bytes + 0x1FFFFFull) / 0x200000u * 0x200000u;
        void *mapped = mmap(nullptr, region, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_POPULATE, -1, 0);
        if (mapped == MAP_FAILED || region > UINT32_MAX) {
            std::printf("npf in place: the lay pull is off (TT_LAB_LAY_PULL=1 asked): %s and no region of %zu B is "
                        "mapped to pin; every lay is written by the host\n",
                        translating.c_str(), region);
            return;
        }
        stage.pinned = mapped;
        stage.pinned_bytes = region;
        NpfPullBuffer buffer{(std::byte *)mapped, 0u, uint32_t(region), {}};
        try {
            for (size_t chip = 0; chip < current_runtime->chip_count; ++chip) {
                buffer.of_chip.push_back(pin_host_buffer(chip, mapped, region));
            }
        } catch (const std::exception &e) {
            std::printf("npf in place: the lay pull is off (TT_LAB_LAY_PULL=1 asked): %s and its pins failed: %s; "
                        "every lay is written by the host\n",
                        translating.c_str(), e.what());
            return;
        }
        const auto [lowest, highest] = std::ranges::minmax(buffer.of_chip);
        stage.buffers.push_back(std::move(buffer));
        std::printf("npf in place: a lay's lists are pulled by the chips (TT_LAB_LAY_PULL=1), %u tiles a chip in a "
                    "chunk's lap 0's embed turn, from one region of %.1f MB pinned to each of %zu chips (%s), each "
                    "reading it at its own address, %#llx to %#llx; the longest state's lists are %.1f MB\n",
                    npf_pull_tiles, double(region) / 1e6, current_runtime->chip_count, translating.c_str(),
                    (unsigned long long)lowest, (unsigned long long)highest, double(bytes) / 1e6);
        return;
    }
    size_t held = 0;
    std::string short_of;
    // A device's fd gives TENSTORRENT_MAX_DMA_BUFS at the most, and an older KMD fewer (KMD 2.10: 16, then
    // ENOSPC): the stage takes the next chip's buffers then, which every chip reads at their physical addresses as it
    // reads chip 0's.
    uint32_t chips_drawn = 0;
    for (size_t chip = 0; held < bytes && chip < current_runtime->chip_count; ++chip) {
        const int on = current_runtime->devices[chip].fd;
        ++chips_drawn;
        for (uint32_t i = 0; held < bytes && i < TENSTORRENT_MAX_DMA_BUFS; ++i) {
            tenstorrent_allocate_dma_buf buf{};
            buf.in.requested_size = most;
            buf.in.buf_index = uint8_t(i);
            buf.in.flags = TENSTORRENT_ALLOCATE_DMA_BUF_NOC_DMA;
            if (ioctl(on, TENSTORRENT_IOCTL_ALLOCATE_DMA_BUF, &buf) != 0) {
                // A host whose memory a server's open has filled may hold no free run of 4 MB (observed:
                // ENOMEM at the first): smaller buffers, down to a few chunks', before the stage is given up as short.
                if (errno == ENOMEM && most / 2u >= 8u * TT_DSV41_KV_CHUNK_BYTES) {
                    most /= 2u;
                    --i;
                    continue;
                }
                short_of = std::string("; the KMD gave no more: ") + std::strerror(errno);
                break;
            }
            void *mapped =
                mmap(nullptr, buf.out.size, PROT_READ | PROT_WRITE, MAP_SHARED, on, off_t(buf.out.mapping_offset));
            if (mapped == MAP_FAILED) {
                throw std::runtime_error("npf pull: cannot map chip " + std::to_string(chip) + "'s DMA buffer " +
                                         std::to_string(i) + ": " + std::strerror(errno));
            }
            stage.buffers.push_back({(std::byte *)mapped, buf.out.physical_address, buf.out.size, {}});
            require_direct_dma_range(buf.out.physical_address, buf.out.size);
            // A buffer holds pieces whole: a main KV chunk's at the most is left at its end.
            held += buf.out.size - TT_DSV41_KV_CHUNK_BYTES;
            short_of.clear();
        }
    }
    if (held < bytes && short_of.empty()) {
        short_of = "; the KMD's buffers of a device are no more";
    }
    uint64_t lowest = UINT64_MAX, highest = 0;
    for (const NpfPullBuffer &buffer : stage.buffers) {
        lowest = std::min(lowest, buffer.address);
        highest = std::max(highest, buffer.address + buffer.bytes);
    }
    std::printf("npf in place: a lay's lists are pulled by the chips (TT_LAB_LAY_PULL=1), %u tiles a chip in a "
                "chunk's lap 0's embed turn, from a stage of %zu DMA buffers of %u chips' (the last of %u B), %.1f MB, "
                "every chip reading them at their physical addresses %#llx to %#llx; the longest state's lists are "
                "%.1f MB%s\n",
                npf_pull_tiles, stage.buffers.size(), chips_drawn, most, double(held) / 1e6,
                (unsigned long long)(stage.buffers.empty() ? 0u : lowest), (unsigned long long)highest,
                double(bytes) / 1e6, held < bytes ? short_of.c_str() : "");
}
// The chips of `source` that do not hold its lists to `end` positions as `entries` and `chunks`, each read whole, a
// chip's read after another's; empty when every one does.
static std::string npf_inplace_source_unlike(TtSimApi &api, const NpfInplaceSource &source,
                                             const std::vector<uint8_t> &entries, const std::vector<uint8_t> &chunks,
                                             uint32_t end) {
    std::string unlike;
    for (const uint32_t chip : source.chips) {
        const NpfInplaceParts got = npf_inplace_parts_read(api, {}, {npf_inplace_source_on(source, chip)}, end);
        if (got.entries[0] != entries || got.chunks[0] != chunks) {
            unlike += " layer " + std::to_string(source.layer) + "'s lists on chip " + std::to_string(chip) + ";";
        }
    }
    return unlike;
}
// What of `parts` the chips do not hold as npf_inplace_parts_lay lays it, named; empty when the rings are in their
// places and every chip of every source holds its lists whole.
static std::string npf_inplace_laid_unlike(TtSimApi &api, const std::vector<NpfInplaceRing> &rings,
                                           const std::vector<NpfInplaceSource> &sources, const NpfInplaceParts &parts) {
    npf_inplace_lay_holds(rings, sources, parts);
    std::string unlike =
        npf_inplace_parts_read(api, rings, {}, parts.end).carried == parts.carried ? "" : " the rings;";
    for (size_t s = 0; s < sources.size(); ++s) {
        unlike += npf_inplace_source_unlike(api, sources[s], parts.entries[s], parts.chunks[s], parts.end);
    }
    return unlike;
}

// Whether the rings' places at the end of a request that ended at `end` positions, its chunks `chunk_rows` from
// position `start`, hold whole the rows a state and a turn begun from it take (npf_end_ring_read): an end inside a
// chunk past position 0 is those rows into it or more, since the place there holds its chunk's rows alone
// (npf_end_ring).
constexpr bool npf_inplace_end_ring_whole(uint32_t end, uint32_t chunk_rows, uint32_t start) {
    const uint32_t in_chunk = (end - start) % chunk_rows;
    return in_chunk == 0u || in_chunk == end || in_chunk >= npf_end_ring_read(end);
}
// The last `rows` records of the ring's place `of`.
static NpfRingPlace npf_inplace_place_last(const NpfRingPlace &of, uint32_t rows) {
    if (rows > of.rows) {
        throw std::runtime_error("npf in place state: a ring's " + std::to_string(rows) +
                                 " rows are not the last of its place's " + std::to_string(of.rows));
    }
    return {of.chip, of.addr, rows, of.first + of.rows - rows};
}
// The ring of `at`, its place at a request's end, with the last `rows` records of `before` ahead of its own (0:
// `at` alone): `before` the place of the ring the chunk before left at its end, whose last record is the row before
// at's first.
static NpfInplaceRing npf_inplace_ring_joined(const NpfRingPlace &before, uint32_t rows, const NpfRingPlace &at) {
    if (rows == 0u) {
        return {at};
    }
    return {npf_inplace_place_last(before, rows), at};
}
// The places of the rings of layers 0 to `rings` - 1 of a request over `home_chips`, homes of `rows` rows and
// chunks of `layers` laps, once it has ended at `end` positions, its last chunk run as chunk `place` of a programs'
// table of `period` chunks that the run goes round (npf_ring_place at that chunk's laps). The request's chunks on
// the chips are from position `start`: 0, or where its turn began from a held state (npf_start_floor). Where the
// place at the end does not hold the ring whole, its other rows are read ahead of it from the first home's carry of
// the chunk, where the chunk before in the run left its ring, or the host laid the held state's, and no lap of this
// chunk writes. An upper layer's lap of a chunk past the first on the chips goes round the homes, its last home's
// cast landing in that carry: the chunk before's last rows, which a short ring is joined from as an encoder's is, or
// a whole chunk's ring.
static std::vector<NpfInplaceRing> npf_inplace_ring_places(const std::vector<uint32_t> &home_chips, uint32_t rows,
                                                           uint32_t layers, uint32_t rings, uint32_t end,
                                                           uint32_t place, uint32_t period, uint32_t start) {
    const uint32_t chunk_rows = uint32_t(home_chips.size()) * rows;
    npf_inplace_range(0u, end);
    if (place >= period || start >= end || start % npf_start_grain) {
        throw std::runtime_error("npf in place state: a request's last chunk as chunk " + std::to_string(place) +
                                 " of a programs' table of " + std::to_string(period) + ", its chunks from position " +
                                 std::to_string(start) + " to its end at " + std::to_string(end));
    }
    const uint32_t in_chunk = (end - start) % chunk_rows;
    const uint32_t carried =
        npf_inplace_end_ring_whole(end, chunk_rows, start) ? 0u : npf_end_ring_read(end) - in_chunk;
    const bool round = end - start > chunk_rows && in_chunk == 0u;
    std::vector<NpfInplaceRing> places;
    for (uint32_t layer = 0; layer < rings; ++layer) {
        const uint32_t lap = place * layers + layer;
        const NpfRingPlace before = npf_carry_place(home_chips, rows, layers, lap, 0u);
        const NpfRingPlace at =
            round && layer >= npf_pipe_max_layers ? before : npf_ring_place(home_chips, rows, layers, lap, in_chunk);
        places.push_back(npf_inplace_ring_joined(before, carried, at));
    }
    return places;
}
// The places a turn begun from a held state reads its rings at, layers 0 to `rings` - 1: the first home's carry of
// chunk `place` of the programs' table, the chunk its first chunk runs in, each whole (npf_carry_place).
static std::vector<NpfInplaceRing> npf_inplace_start_places(const std::vector<uint32_t> &home_chips, uint32_t rows,
                                                            uint32_t layers, uint32_t rings, uint32_t place) {
    std::vector<NpfInplaceRing> places;
    for (uint32_t layer = 0; layer < rings; ++layer) {
        places.push_back({npf_carry_place(home_chips, rows, layers, place * layers + layer, 0u)});
    }
    return places;
}
// Those places of a request run from position 0 as a run's first chunks, a table of its own chunks.
static std::vector<NpfInplaceRing> npf_inplace_ring_places(const std::vector<uint32_t> &home_chips, uint32_t rows,
                                                           uint32_t layers, uint32_t rings, uint32_t end) {
    const uint32_t last = (end - 1u) / (uint32_t(home_chips.size()) * rows);
    return npf_inplace_ring_places(home_chips, rows, layers, rings, end, last, last + 1u, 0u);
}
// Those places of a packed request (NpfChunkPart), its homes `home_chips`, once its chunk has run as the table's chunk
// `place` (a run's one chunk: 0): from position 0, or a turn's `start`, to its end at `end`. A packed request's ring
// is the end's place wherever its end lies in its homes, at their end too (npf_ring_place's `to_end`): its last home
// casts no entries. Where that place does not hold the ring whole, its other rows are read ahead of it from the
// request's first home's carry of the chunk, which the host laid for the turn.
static std::vector<NpfInplaceRing> npf_inplace_packed_ring_places(const std::vector<uint32_t> &home_chips,
                                                                  uint32_t rows, uint32_t layers, uint32_t rings,
                                                                  uint32_t end, uint32_t start, uint32_t place = 0u) {
    const uint32_t chunk_rows = uint32_t(home_chips.size()) * rows, in_chunk = end - start;
    npf_inplace_range(0u, end);
    if (start >= end || in_chunk > chunk_rows || start % npf_start_grain) {
        throw std::runtime_error("npf in place state: a packed request's end at " + std::to_string(end) +
                                 " is not inside its " + std::to_string(chunk_rows) + " rows from position " +
                                 std::to_string(start) + ", a multiple of " + std::to_string(npf_start_grain));
    }
    const uint32_t read = npf_end_ring_read(end);
    const uint32_t carried = in_chunk == end || in_chunk >= read ? 0u : read - in_chunk;
    std::vector<NpfInplaceRing> places;
    for (uint32_t layer = 0; layer < rings; ++layer) {
        const uint32_t lap = place * layers + layer;
        const NpfRingPlace before = npf_carry_place(home_chips, rows, layers, lap, 0u);
        places.push_back(
            npf_inplace_ring_joined(before, carried, npf_ring_place(home_chips, rows, layers, lap, in_chunk, true)));
    }
    return places;
}

// The ends a make may keep inside its chunk, which is from position `start` with the request's end at `end`: end n
// is at start + (n + 1) * step, the first `most` of them that lie at or before the request's end. With `step` a
// home's rows and `most` the chunk's homes they are the first positions of the homes past the first and the chunk's
// own end, every end the chips hold: each layer's ring lies at that home's carry once the chunk's laps have ended
// (npf_carry_place), and one at the request's end is the state's own rings. A server keeps those of them its
// --fork-rows names (npf_inplace_fork_next).
constexpr uint32_t npf_inplace_ends_kept(uint32_t start, uint32_t end, uint32_t step, uint32_t most) {
    return std::min((end - start) / step, most);
}
// A kept end begins a turn with no row of the engine's beside it (npf_inplace_kept_rows): a home's rows are whole
// grains of a start, from a least start on.
static_assert(TT_NPF_ENGRAM_HOME_ROWS % npf_start_grain == 0u && TT_NPF_ENGRAM_HOME_ROWS >= npf_start_least &&
              npf_end_ring_read(TT_NPF_ENGRAM_HOME_ROWS) == TT_DSV41_WINDOW);
// The room a make's kept ends are read into, reserved once for `most` ends of `layers` rings: the homes whose first
// positions are read, a layer's ring the window's rows' records (those a turn begun there reads), end i's layer l's
// from (i * layers + l) * npf_inplace_end_records_bytes, and the reads' pieces. And the positions of the ends a
// make newly keeps, its caller's list (npf_inplace_ends_keep): one more than the read's, an end at the state's own
// end being kept with no read.
constexpr size_t npf_inplace_end_records_bytes = size_t(TT_DSV41_WINDOW) * TT_NPF_ENTRY_BYTES;
struct NpfInplaceEndsRoom {
    std::vector<uint32_t> kept, homes;
    std::vector<uint8_t> records;
    std::vector<NpfInplacePiece> pieces;
};
static NpfInplaceEndsRoom npf_inplace_ends_room(uint32_t most, uint32_t layers) {
    NpfInplaceEndsRoom room;
    room.kept.reserve(size_t(most) + 1u);
    room.homes.reserve(most);
    room.records.resize(size_t(most) * layers * npf_inplace_end_records_bytes);
    room.pieces.reserve(size_t(most) * layers * TT_DSV41_WINDOW);
    return room;
}
// The pieces of the rings of layers 0 to `layers` - 1 at the first positions of `room`'s homes, into its records,
// once a chunk has run as chunk `place` of the programs' table, `laps` laps a chunk, over `home_chips`, homes of
// `rows` rows: each the last rows of the home's carry of the layer (npf_carry_place), a record a piece. Nothing is
// allocated: the room is its open's. The pieces' bytes.
static size_t npf_inplace_ends_pieces(const std::vector<uint32_t> &home_chips, uint32_t rows, uint32_t laps,
                                      uint32_t layers, uint32_t place, NpfInplaceEndsRoom &room,
                                      uint32_t first = 0u, uint32_t limit = ~0u) {
    const size_t rings = room.homes.size() * layers, bytes = rings * npf_inplace_end_records_bytes;
    if (layers > laps || bytes > room.records.size() || rings * TT_DSV41_WINDOW > room.pieces.capacity()) {
        throw std::runtime_error("npf in place state: " + std::to_string(room.homes.size()) + " kept ends of " +
                                 std::to_string(layers) + " rings pass the room reserved for a make's");
    }
    room.pieces.clear();
    for (size_t ring = 0; ring < rings; ++ring) {
        // Keep the full end-major stride across both reads.
        if (ring % layers < first || ring % layers >= limit) continue;
        const uint32_t home = room.homes[ring / layers], lap = place * laps + uint32_t(ring % layers);
        npf_inplace_ring_pieces(
            room.pieces, npf_inplace_place_last(npf_carry_place(home_chips, rows, laps, lap, home), TT_DSV41_WINDOW),
            room.records.data() + ring * npf_inplace_end_records_bytes);
    }
    return bytes;
}
// Those rings off the chips into `room`'s records, the pieces side by side (npf_inplace_read_pieces). The bytes read.
static size_t npf_inplace_ends_read(TtSimApi &api, const std::vector<uint32_t> &home_chips, uint32_t rows,
                                    uint32_t laps, uint32_t layers, uint32_t place, NpfInplaceEndsRoom &room,
                                    uint32_t first = 0u, uint32_t limit = ~0u) {
    const size_t bytes = npf_inplace_ends_pieces(home_chips, rows, laps, layers, place, room, first, limit);
    if (!room.pieces.empty()) {
        npf_inplace_read_pieces(api, room.pieces);
        if (npf_read_timed()) std::printf("read_ends bytes=%zu\n", bytes);
    }
    return bytes;
}

// Kept ends' rings on the host: one pool of places for all sessions, each the `layers` rings of one end as a state
// holds them (TT_DSV41_WINDOW_BYTES a ring). A place names its end's position, 0 where it is spare, and the session
// that keeps it; session s lists its places, `held[s]` of `most` at the most, from `lists[s * most]`; `spare` lists
// the places no end holds. Reserved whole at its open: no take, give or put allocates. `told`: an end found no
// place since the pool last held a spare one (npf_inplace_ends_tells).
struct NpfInplaceEnds {
    uint32_t most = 0, layers = 0;
    std::vector<uint32_t> positions = {}, sessions = {}, lists = {}, held = {}, spare = {};
    std::vector<uint8_t> rings = {};
    bool told = false;
};
constexpr size_t npf_inplace_end_bytes(uint32_t layers) {
    return size_t(layers) * TT_DSV41_WINDOW_BYTES;
}
// A pool of `places` ends of `layers` rings for `sessions` sessions that keep `most` each at the most. Its spare
// places are given from place 0 on.
static NpfInplaceEnds npf_inplace_ends_open(uint32_t sessions, uint32_t most, uint32_t places, uint32_t layers) {
    NpfInplaceEnds ends{most, layers};
    ends.positions.resize(places);
    ends.sessions.resize(places);
    ends.lists.resize(size_t(sessions) * most);
    ends.held.resize(sessions);
    ends.spare.resize(places);
    std::iota(ends.spare.rbegin(), ends.spare.rend(), 0u);
    ends.rings.resize(size_t(places) * npf_inplace_end_bytes(layers));
    return ends;
}
// The places of `ends` that hold an end.
static size_t npf_inplace_ends_used(const NpfInplaceEnds &ends) {
    return ends.positions.size() - ends.spare.size();
}
// Session `session`'s place that holds the end at `position`; none with no such end.
static std::optional<size_t> npf_inplace_ends_find(const NpfInplaceEnds &ends, uint32_t session, uint32_t position) {
    const auto first = ends.lists.begin() + ptrdiff_t(size_t(session) * ends.most);
    const auto last = first + ends.held.at(session);
    const auto at = std::find_if(first, last, [&](uint32_t place) { return ends.positions[place] == position; });
    return at == last ? std::nullopt : std::optional(size_t(*at));
}
// That place. Throws with none.
static size_t npf_inplace_ends_place(const NpfInplaceEnds &ends, uint32_t session, uint32_t position) {
    const std::optional<size_t> place = npf_inplace_ends_find(ends, session, position);
    if (!place) {
        throw std::runtime_error("npf in place state: session " + std::to_string(session) + " holds no kept end at " +
                                 std::to_string(position) + " positions among its " +
                                 std::to_string(ends.held.at(session)) + " places");
    }
    return *place;
}
// Whether every listed place names its session and an end, every spare place none, and the two are all the places.
static bool npf_inplace_ends_sound(const NpfInplaceEnds &ends) {
    size_t listed = 0;
    bool sound = std::ranges::all_of(ends.spare, [&](uint32_t place) { return ends.positions.at(place) == 0u; });
    for (uint32_t session = 0; session < ends.held.size(); ++session) {
        const auto first = ends.lists.begin() + ptrdiff_t(size_t(session) * ends.most);
        sound = sound && ends.held[session] <= ends.most &&
                std::all_of(first, first + ends.held[session], [&](uint32_t place) {
                    return ends.positions.at(place) != 0u && ends.sessions[place] == session;
                });
        listed += ends.held[session];
    }
    return sound && listed + ends.spare.size() == ends.positions.size();
}
// Whether `lost` ends that found no place are told now: once a fill, and again only once the pool has held a spare
// place (npf_inplace_ends_refill).
static bool npf_inplace_ends_tells(NpfInplaceEnds &ends, uint32_t lost) {
    const bool tells = lost != 0u && !ends.told;
    ends.told = ends.told || lost != 0u;
    return tells;
}
// A pool seen with a spare place is full no longer: its next end without a place is told.
static void npf_inplace_ends_refill(NpfInplaceEnds &ends) {
    ends.told = ends.told && ends.spare.empty();
}
// Where `ends`' rings hold layer `layer`'s of the end in place `place` (npf_inplace_ends_place).
static size_t npf_inplace_ends_at(const NpfInplaceEnds &ends, size_t place, uint32_t layer) {
    return place * npf_inplace_end_bytes(ends.layers) + size_t(layer) * TT_DSV41_WINDOW_BYTES;
}
// Session `session` keeps the end at `position` in a spare place of the pool: its rings zero, for the caller to put,
// the place returned. Throws where the session's list is full or the pool holds no spare place: a caller keeps an
// end only where both have room.
static size_t npf_inplace_ends_take(NpfInplaceEnds &ends, uint32_t session, uint32_t position) {
    if (position == 0u) {
        throw std::runtime_error("npf in place state: a kept end is past position 0");
    }
    if (ends.held.at(session) == ends.most || ends.spare.empty()) {
        throw std::runtime_error("npf in place state: no place for session " + std::to_string(session) +
                                 "'s kept end at " + std::to_string(position) + " positions: its list holds " +
                                 std::to_string(ends.held.at(session)) + " of " + std::to_string(ends.most) +
                                 ", and the pool " + std::to_string(ends.spare.size()) + " spare of its " +
                                 std::to_string(ends.positions.size()) + " places");
    }
    const uint32_t place = ends.spare.back();
    ends.spare.pop_back();
    ends.lists[size_t(session) * ends.most + ends.held[session]++] = place;
    ends.positions[place] = position;
    ends.sessions[place] = session;
    std::fill_n(ends.rings.begin() + ptrdiff_t(npf_inplace_ends_at(ends, place, 0u)),
                npf_inplace_end_bytes(ends.layers), uint8_t(0));
    return place;
}
// Session `session`'s places are spare again but those of the ends at the positions `held` says.
template<typename Held> static void npf_inplace_ends_hold(NpfInplaceEnds &ends, uint32_t session, const Held &held) {
    const auto first = ends.lists.begin() + ptrdiff_t(size_t(session) * ends.most);
    const auto last = first + ends.held.at(session);
    const auto gone = std::partition(first, last, [&](uint32_t place) { return held(ends.positions[place]); });
    std::for_each(gone, last, [&](uint32_t place) {
        ends.positions[place] = 0u;
        ends.spare.push_back(place);
    });
    ends.held[session] = uint32_t(gone - first);
}
// Session `session` keeps the end at `position` with the rings read into `room`'s records as its read's end `read`
// (npf_inplace_ends_read).
static void npf_inplace_ends_put(NpfInplaceEnds &ends, uint32_t session, uint32_t position,
                                 const NpfInplaceEndsRoom &room, size_t read) {
    const size_t place = npf_inplace_ends_take(ends, session, position);
    for (uint32_t layer = 0; layer < ends.layers; ++layer) {
        npf_inplace_ring_put(ends.rings.data() + npf_inplace_ends_at(ends, place, layer),
                             room.records.data() + (read * ends.layers + layer) * npf_inplace_end_records_bytes,
                             position);
    }
}
// Session `session` keeps the end at `position` with the first of `windows`, a state's rings there.
static void npf_inplace_ends_put(NpfInplaceEnds &ends, uint32_t session, uint32_t position,
                                 const std::vector<std::vector<uint8_t>> &windows) {
    const bool rings = windows.size() >= ends.layers &&
                       std::all_of(windows.begin(), windows.begin() + ptrdiff_t(ends.layers),
                                   [](const auto &ring) { return ring.size() == TT_DSV41_WINDOW_BYTES; });
    if (!rings) {
        throw std::runtime_error("npf in place state: a kept end's rings are a state's first " +
                                 std::to_string(ends.layers) + ", not some of " + std::to_string(windows.size()));
    }
    const size_t place = npf_inplace_ends_take(ends, session, position);
    for (uint32_t layer = 0; layer < ends.layers; ++layer) {
        std::ranges::copy(windows[layer], ends.rings.begin() + ptrdiff_t(npf_inplace_ends_at(ends, place, layer)));
    }
}
// The rings of session `session`'s kept end at `position`, a state's windows.
static std::vector<std::vector<uint8_t>> npf_inplace_ends_windows(const NpfInplaceEnds &ends, uint32_t session,
                                                                  uint32_t position) {
    const size_t place = npf_inplace_ends_place(ends, session, position);
    std::vector<std::vector<uint8_t>> windows;
    for (uint32_t layer = 0; layer < ends.layers; ++layer) {
        const auto ring = ends.rings.begin() + ptrdiff_t(npf_inplace_ends_at(ends, place, layer));
        windows.emplace_back(ring, ring + TT_DSV41_WINDOW_BYTES);
    }
    return windows;
}
// Session `session` of `ends` keeps the ends at `room`'s kept positions, each one of a chunk's (npf_inplace_ends_kept)
// that ran as chunk `place` of the programs' table, `laps` laps a chunk, from position `start` and left `state`:
// the rings of the ends' layers off the chips (npf_inplace_ends_read), and those of an end at the state's own end
// the state's. The bytes read off the chips.
static size_t npf_inplace_ends_keep(TtSimApi &api, const std::vector<uint32_t> &home_chips, uint32_t rows,
                                    uint32_t laps, uint32_t place, uint32_t start, const Dsv41UserState &state,
                                    uint32_t session, NpfInplaceEnds &ends, NpfInplaceEndsRoom &room,
                                    uint32_t staged = 0u, const std::vector<uint32_t> &expected = {}) {
    const uint32_t end = uint32_t(state.tokens.size()) - 1u, homes = uint32_t(home_chips.size());
    const uint32_t count = npf_inplace_ends_kept(start, end, rows, homes);
    room.homes.clear();
    for (const uint32_t position : room.kept) {
        if (position <= start || position > start + count * rows || (position - start) % rows) {
            throw std::runtime_error("npf in place state: a kept end at " + std::to_string(position) +
                                     " positions is none of the " + std::to_string(count) +
                                     " of a chunk from position " + std::to_string(start) +
                                     " to its request's end at " + std::to_string(end));
        }
        if (position != end) {
            room.homes.push_back((position - start) / rows);
        }
    }
    // Only the exact ordered list of homes used by the early read can reuse its bytes.
    const uint32_t first = staged <= ends.layers && expected == room.homes ? staged : 0u;
    const size_t bytes = npf_inplace_ends_read(api, home_chips, rows, laps, ends.layers, place, room, first);
    for (size_t read = 0; read < room.homes.size(); ++read) {
        npf_inplace_ends_put(ends, session, start + room.homes[read] * rows, room, read);
    }
    if (std::ranges::find(room.kept, end) != room.kept.end()) {
        npf_inplace_ends_put(ends, session, end, state.windows);
    }
    return bytes;
}
// A state's kept ends as a run's --state-out leaves them beside it, one session's of `ends` in their positions'
// order: a word of their count, a word of an end's rings, the positions, then each end's rings.
static std::string npf_inplace_ends_path(const std::string &directory) {
    return directory + "/inplace_ends.bin";
}
static std::vector<uint8_t> npf_inplace_ends_bytes(const NpfInplaceEnds &ends) {
    if (ends.held.size() != 1u) {
        throw std::runtime_error("npf in place state: a state's kept ends are written of one session's places, not " +
                                 std::to_string(ends.held.size()) + " sessions'");
    }
    std::vector<uint32_t> held;
    std::ranges::copy_if(ends.positions, std::back_inserter(held), [](uint32_t position) { return position != 0u; });
    std::ranges::sort(held);
    std::vector<uint32_t> words{uint32_t(held.size()), ends.layers};
    words.insert(words.end(), held.begin(), held.end());
    std::vector<uint8_t> bytes((const uint8_t *)words.data(), (const uint8_t *)(words.data() + words.size()));
    for (const uint32_t position : held) {
        const size_t at = npf_inplace_ends_at(ends, npf_inplace_ends_place(ends, 0u, position), 0u);
        bytes.insert(bytes.end(), ends.rings.begin() + ptrdiff_t(at),
                     ends.rings.begin() + ptrdiff_t(at + npf_inplace_end_bytes(ends.layers)));
    }
    return bytes;
}
// The windows of the kept end at `position` among the file `path`'s `bytes` (npf_inplace_ends_bytes). Throws on
// bytes that are not their count's ends, and on no end there.
static std::vector<std::vector<uint8_t>> npf_inplace_ends_bytes_windows(const std::vector<uint8_t> &bytes,
                                                                        const std::string &path, uint32_t position) {
    uint32_t head[2] = {};
    std::memcpy(head, bytes.data(), std::min(bytes.size(), sizeof(head)));
    const size_t count = head[0], each = npf_inplace_end_bytes(head[1]), rings = sizeof(head) + count * 4u;
    if (bytes.size() < sizeof(head) || head[1] == 0u || bytes.size() != rings + count * each) {
        throw std::runtime_error("npf in place state: " + path + " is not its count's kept ends, " +
                                 std::to_string(bytes.size()) + " B");
    }
    std::vector<uint32_t> held(count);
    std::memcpy(held.data(), bytes.data() + sizeof(head), count * 4u);
    const size_t at = size_t(std::ranges::find(held, position) - held.begin());
    if (at == count || position == 0u) {
        throw std::runtime_error("npf in place state: " + path + " holds no kept end at " + std::to_string(position) +
                                 " positions among its " + std::to_string(count));
    }
    std::vector<std::vector<uint8_t>> windows;
    for (uint32_t layer = 0; layer < head[1]; ++layer) {
        const auto ring = bytes.begin() + ptrdiff_t(rings + at * each + size_t(layer) * TT_DSV41_WINDOW_BYTES);
        windows.emplace_back(ring, ring + TT_DSV41_WINDOW_BYTES);
    }
    return windows;
}
// Those windows of the kept ends under `directory`.
static std::vector<std::vector<uint8_t>> npf_inplace_ends_file_windows(const std::string &directory,
                                                                       uint32_t position) {
    const std::string path = npf_inplace_ends_path(directory);
    return npf_inplace_ends_bytes_windows(dsv41_read_file(path, "a state's kept ends"), path, position);
}

// The encoder's sources among a run's `layers` layers as the homes' chips hold their lists: source s in the bench's
// slot s of pages, whole on every home, so read from the homes in turn, an index K chunk's entries a home.
static std::vector<NpfInplaceSource> npf_inplace_source_places(const std::vector<uint32_t> &home_chips,
                                                               uint32_t layers) {
    std::vector<NpfInplaceSource> sources;
    for (uint32_t layer = 0; layer < layers; ++layer) {
        if (npf_layer_is_source(layer)) {
            const NpfPromptCaches caches =
                npf_inplace_slot_caches(uint32_t(sources.size()), npf_inplace_source_ratio(layer));
            sources.push_back({layer, caches, home_chips, TT_DSV41_INDEX_CHUNK_KEYS, 0u});
        }
    }
    return sources;
}
// The cache layer's lists as the homes' chips hold them, in the bench's slot `slot` of pages, the one after the
// encoder's sources': read from every home its own `rows` rows' entries, the ones it made, the request's chunks on
// the chips from position `start`.
static NpfInplaceSource npf_inplace_cache_place(const std::vector<uint32_t> &home_chips, uint32_t slot, uint32_t rows,
                                                uint32_t start) {
    return {npf_pipe_max_layers, npf_inplace_slot_caches(slot, npf_inplace_source_ratio(npf_pipe_max_layers)),
            home_chips, rows, start};
}
// A state's sources as the homes hold them: the encoder's among `layers` layers, then the cache layer's.
static std::vector<NpfInplaceSource> npf_inplace_state_sources(const std::vector<uint32_t> &home_chips,
                                                               uint32_t layers, uint32_t rows, uint32_t start) {
    std::vector<NpfInplaceSource> sources = npf_inplace_source_places(home_chips, layers);
    sources.push_back(npf_inplace_cache_place(home_chips, uint32_t(sources.size()), rows, start));
    return sources;
}
// The pages of a source's lists to `positions` positions, each a DRAM channel's address and bytes on every channel
// (dsv41_kv_chunk, dsv41_index_page_chunk), added to `spans`.
static void npf_inplace_source_spans(std::vector<std::pair<uint32_t, uint32_t>> &spans, const NpfInplaceSource &source,
                                     uint32_t positions) {
    const uint32_t entries = positions / npf_inplace_source_ratio(source.layer);
    npf_inplace_source_fits(source, entries);
    for (uint32_t page = 0; page * TT_DSV41_KV_PAGE_ENTRIES < entries; ++page) {
        spans.push_back({source.caches.kv[page] & ~0xFFFu, TT_DSV41_KV_STRIPE_BYTES});
    }
    for (uint32_t page = 0; page * TT_NPF_INDEX_PAGE_KEYS < entries; ++page) {
        spans.push_back({source.caches.index[page] & ~63u, TT_DSV41_INDEX_PAGE_BYTES});
    }
}
// Maps the BAR4 pieces that the pages of a state of up to `positions` positions lie in on each of `home_chips`,
// with no access to the device (map_dram_bytes): `sources`' lists' pages, and the entries store, where every
// ring's place is (npf_ring_place). For a server's open: a process's first read or lay of a state maps them on
// the way otherwise, one at a time under a lock.
static void npf_inplace_state_map(TtSimApi &api, const std::vector<uint32_t> &home_chips,
                                  const std::vector<NpfInplaceSource> &sources, uint32_t positions) {
    constexpr uint32_t channels = TT_BH_DRAM_CHANNELS;
    std::vector<std::pair<uint32_t, uint32_t>> spans{
        {npf_bench.entries.addr, npf_bench.entries.places * npf_bench.entries.span}};
    for (const NpfInplaceSource &source : sources) {
        npf_inplace_source_spans(spans, source, positions);
    }
    for (size_t at = 0; at < home_chips.size() * channels * spans.size(); ++at) {
        const auto &[addr, bytes] = spans[at % spans.size()];
        const size_t window = at / spans.size();
        map_dram_bytes(api, uint32_t(home_chips[window / channels] * channels + window % channels), addr, bytes);
    }
}
// The parts of a held state's that an engine of `layers` layers has a place for: every ring, the encoder's sources'
// lists and the cache layer's, which its entries' cast leaves on every home as a source's. Throws, by name, on a
// ring of a layer past the engine's and on a source past them.
static NpfInplaceParts npf_inplace_parts_placed(NpfInplaceParts parts, uint32_t layers) {
    if (parts.carried.size() > layers) {
        throw std::runtime_error("npf in place state: the state's rings of layers " + std::to_string(layers) + " to " +
                                 std::to_string(parts.carried.size() - 1u) + " have no place on an engine of " +
                                 std::to_string(layers) + " layers");
    }
    for (const uint32_t layer : parts.sources) {
        if (layer >= layers && layer != npf_pipe_max_layers) {
            throw std::runtime_error("npf in place state: the state's source of layer " + std::to_string(layer) +
                                     " has no place on an engine of " + std::to_string(layers) + " layers");
        }
    }
    return parts;
}
// A held state a turn begins from, as a run's --state-out leaves it under a directory: the state, and beside it the
// engine's rows (npf_inplace_kept), a file of them alone.
struct NpfInplaceHeld {
    Dsv41UserState state;
    std::vector<uint8_t> kept;
};
static std::string npf_inplace_kept_path(const std::string &directory) {
    return directory + "/inplace_kept.bin";
}
static NpfInplaceHeld npf_inplace_held_read(const std::string &directory) {
    return {dsv41_read_state(directory),
            dsv41_read_file(npf_inplace_kept_path(directory), "a state's rows kept for a turn begun from it")};
}
// The rings a state read off a run in place holds, layers 0 on: the encoder's and those of the upper laps the
// request's last chunk's posts name, each of which casts its ring out as an encoder's lap does.
static uint32_t npf_inplace_state_rings(const NpfInplaceRun &run) {
    return run.layers - run.upper_laps + run.upper_run;
}
// What a run lays of the held state `held`, read from under `directory`, for a turn begun from it
// (npf_inplace_start_parts): the parts the engine has a place for. Throws unless the run is a request's on the
// release's weights, every chip a home, and the state one a request in place leaves with a ring, at an end a turn
// starts from, its rings those the run leaves (npf_inplace_state_rings): the turn's first home takes its carry of
// each of its laps' layers from them.
static NpfInplaceParts npf_inplace_lay_request(const NpfInplaceRun &run, const NpfInplaceHeld &held,
                                               const std::string &directory) {
    if (run.shares.empty() || !run.request || run.layers - run.upper_laps != npf_pipe_max_layers ||
        run.homes != run.chips) {
        throw std::runtime_error("npf in place state: a state is laid for a request's run on the release's "
                                 "weights, every chip a home: --shares, --request 1, --layers " +
                                 std::to_string(npf_pipe_max_layers) + " and its upper laps'");
    }
    if (held.state.windows.empty()) {
        throw std::runtime_error("npf in place state: the state under " + directory + " holds no ring");
    }
    if (held.state.windows.size() != npf_inplace_state_rings(run)) {
        throw std::runtime_error("npf in place state: the state under " + directory + " holds " +
                                 std::to_string(held.state.windows.size()) + " rings, not the " +
                                 std::to_string(npf_inplace_state_rings(run)) +
                                 " of the run's laps' layers, whose carries a turn's first home takes");
    }
    return npf_inplace_parts_placed(npf_inplace_start_parts(held.state, held.kept), run.layers);
}
// Throws unless the ids file `path`'s request `request` (its first, or a packed turn's) goes on from the held state
// `state`: its first ids the state's positions', and more.
static void npf_inplace_held_continued(const Dsv41UserState &state, const std::string &path, uint32_t request = 0u) {
    const NpfIdsFile file = npf_read_ids(path);
    const size_t from = state.tokens.empty() ? 0u : state.tokens.size() - 1u;
    const auto same = [](uint32_t token, int32_t id) { return token == uint32_t(id); };
    if (file.requests.size() <= request || file.requests[request].count <= from ||
        !std::equal(state.tokens.begin(), state.tokens.begin() + ptrdiff_t(from), file.requests[request].ids, same)) {
        throw std::runtime_error("npf in place state: " + path + "'s request " + std::to_string(request) +
                                 " does not go on from the held state's " + std::to_string(from) + " positions' ids");
    }
}

// A run's request as its state holds it: the ids file, whose first request's ids are its positions' and the step's
// token, and its end.
struct NpfInplaceRequest {
    NpfIdsFile file;
    uint32_t end;
};
// Throws unless a state's rings are read of a request that ended at `end` positions of the run `run`: a state's
// end, in the run's last chunk (npf_inplace_ring_places).
static void npf_inplace_state_end(const NpfInplaceRun &run, uint32_t end) {
    const uint32_t chunk_rows = run.homes * run.rows, positions = run.start + chunk_rows * (run.passes / run.layers);
    npf_inplace_range(0u, end);
    if (end > positions || end + chunk_rows <= positions) {
        throw std::runtime_error("npf in place state: a request's end at " + std::to_string(end) +
                                 " positions is not in the run's last chunk of " + std::to_string(chunk_rows));
    }
}
// The request of a run whose state is read out (NpfInplaceRun's state_out). Throws unless the run is one request
// on its ids, its chunks from position 0 or from the start of a turn begun from a held state (NpfInplaceRun's
// start), through the encoder's layers as themselves, whole chunks of laps, with an id past its end, and its end
// (NpfInplaceRun's end) the last chunk's or inside it.
static NpfInplaceRequest npf_inplace_state_request(const NpfInplaceRun &run) {
    if (run.shares.empty() || run.ids.empty() || run.first != 0u || run.as_reuse || !run.request ||
        run.upper_laps >= run.layers || run.layers - run.upper_laps != npf_pipe_max_layers || run.rounds != 1u ||
        run.passes % run.layers || run.spread_request || run.homes != run.chips) {
        throw std::runtime_error("npf in place state: a state is read of one request from position 0 on its ids, "
                                 "every chip a home: --shares, --ids, --request 1, --first 0, --layers " +
                                 std::to_string(npf_pipe_max_layers) +
                                 " and its upper laps', whole chunks of laps, one round, as itself and no "
                                 "--spread-request");
    }
    const uint32_t positions = run.start + run.homes * run.rows * (run.passes / run.layers);
    NpfInplaceRequest request{npf_read_ids(run.ids), run.end ? run.end : positions};
    npf_inplace_state_end(run, request.end);
    if (request.file.requests.empty() || request.file.requests[0].count <= request.end) {
        throw std::runtime_error("npf in place state: " + run.ids + "'s first request holds no id past the run's " +
                                 std::to_string(request.end) + " positions, the step's token");
    }
    return request;
}
// The milliseconds since `since`.
static double npf_inplace_ms_since(std::chrono::steady_clock::time_point since) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - since).count();
}
// The state of a request that ended at `end` positions, read again off the chips as a server reads it, the lists
// of positions [0, from) and then what a make from `from` added, joined: throws unless it is `whole`, the state of
// one read. Printed with each range's time.
static void npf_inplace_state_ranges(TtSimApi &api, const std::vector<NpfInplaceRing> &rings,
                                     const std::vector<NpfInplaceSource> &sources, const int32_t *ids, uint32_t from,
                                     uint32_t end, const Dsv41UserState &whole) {
    const auto begin = std::chrono::steady_clock::now();
    Dsv41UserState held = npf_inplace_state(npf_inplace_parts_read(api, {}, sources, from), ids);
    const double before_ms = npf_inplace_ms_since(begin);
    const auto again = std::chrono::steady_clock::now();
    const NpfInplaceParts added = npf_inplace_parts_read(api, rings, sources, from, end);
    const double added_ms = npf_inplace_ms_since(again);
    if (!dsv41_same_state(npf_inplace_state_joined(std::move(held), added, ids), whole)) {
        throw std::runtime_error("npf in place state: the lists of positions 0 to " + std::to_string(from) +
                                 " joined with those of " + std::to_string(from) + " to " + std::to_string(end) +
                                 " and the rings are not the state of one read");
    }
    std::printf("npf in place state: read again as two ranges, the lists of positions 0 to %u in %.1f ms and those of "
                "%u to %u with the %zu rings in %.1f ms: joined, the state of the one read\n",
                from, before_ms, from, end, rings.size(), added_ms);
}
// After a run in place of `request` (npf_real_inplace_bench): its state read off the chips and written under
// run.state_out in a state's own bytes (dsv41_write_state), a state a hand-off's image takes. The rings are read
// from their places at the request's end (npf_inplace_ring_places), the encoder's sources' lists from the homes in
// turn, an index K chunk's entries a home, since every home holds them whole, and the cache layer's from every
// home, each its own rows' in the slot of pages after the sources'. With run.state_from the state is then read
// again as two ranges cut there (npf_inplace_state_ranges). The request's last chunk ran in the last chunk of a
// programs' table of `period` chunks: the request's own, or those a posted run goes round. Behind a turn begun from
// a held state (NpfInplaceRun's start) the lists before its start are the ones the host laid, on every home.
// The request's homes are `home_chips`, `run.homes` of them, its ids `ids` and its end at `end` positions: a packed
// request's are its own, and its rings its own places' (`packed`, npf_inplace_packed_ring_places;
// npf_inplace_packed_out).
static void npf_inplace_state_out(TtSimApi &api, const std::vector<uint32_t> &home_chips, const NpfInplaceRun &run,
                                  const int32_t *ids, uint32_t end, uint32_t period, bool packed = false) {
    if (home_chips.size() != run.homes) {
        throw std::runtime_error("npf in place state: a state out of " + std::to_string(home_chips.size()) +
                                 " chips is not its run's " + std::to_string(run.homes) + " homes'");
    }
    const std::vector<NpfInplaceRing> rings =
        packed ? npf_inplace_packed_ring_places(home_chips, run.rows, run.layers, npf_inplace_state_rings(run), end,
                                                run.start)
               : npf_inplace_ring_places(home_chips, run.rows, run.layers, npf_inplace_state_rings(run), end,
                                         period - 1u, period, run.start);
    const std::vector<NpfInplaceSource> sources =
        npf_inplace_state_sources(home_chips, run.layers, run.rows, run.start);
    // As a server at its open: the first read then waits for no piece's mapping.
    const auto open = std::chrono::steady_clock::now();
    npf_inplace_state_map(api, home_chips, sources, end);
    const double map_ms = npf_inplace_ms_since(open);
    const auto begin = std::chrono::steady_clock::now();
    const NpfInplaceParts parts = npf_inplace_parts_read(api, rings, sources, end);
    const double first_ms = npf_inplace_ms_since(begin);
    const auto again = std::chrono::steady_clock::now();
    if (npf_inplace_parts_read(api, rings, sources, end) != parts) {
        throw std::runtime_error("npf in place state: a second read of the chips' parts is not the first's bytes");
    }
    const double again_ms = npf_inplace_ms_since(again);
    const auto formed = std::chrono::steady_clock::now();
    const Dsv41UserState state = npf_inplace_state(parts, ids);
    const double state_ms = npf_inplace_ms_since(formed);
    const std::vector<uint8_t> kept = npf_inplace_kept(parts);
    dsv41_write_state(run.state_out, state);
    dsv41_write_file(npf_inplace_kept_path(run.state_out), kept, "a state's rows kept for a turn begun from it");
    Dsv41UserState cut = state;
    cut.windows.resize(npf_inplace_hashed_rings(state.windows.size()));
    const std::string hashed = npf_inplace_state_written_hashed(cut, run.state_out);
    std::printf("npf in place state: %u positions' state off the chips under %s, %s: the %zu layers' rings "
                "from %s each, layers 2, 8 and 14's sources' entries and index keys from the homes in "
                "turn and layer %u's from every home its own rows'; the windows' pieces of its pages mapped in %.1f "
                "ms, then read in %.1f ms and again, the same bytes, in %.1f ms; a state of them in %.1f ms; beside "
                "it, for a turn begun from it, %zu B: %u rows a layer before its rings'\n",
                end, run.state_out.c_str(), hashed.c_str(), rings.size(), npf_inplace_ring_said(rings[0]).c_str(),
                npf_pipe_max_layers, map_ms, first_ms, again_ms, state_ms, kept.size(), npf_inplace_kept_rows(end));
    if (cut.windows.size() != state.windows.size()) {
        std::printf("npf in place state: the hash is of the state cut to its first %zu rings, the state a run with no "
                    "upper lap leaves: a hand-off's image holds no state of %zu rings\n",
                    cut.windows.size(), state.windows.size());
    }
    if (run.state_from != 0u) {
        npf_inplace_state_ranges(api, rings, sources, ids, run.state_from, end, state);
    }
    // The ends inside the request's last chunk, every one a server's make may keep of it, beside the state.
    const uint32_t chunk_rows = run.homes * run.rows;
    const uint32_t start = run.start + (end - run.start - 1u) / chunk_rows * chunk_rows;
    const uint32_t count = npf_inplace_ends_kept(start, end, run.rows, run.homes);
    // An end holds the encoder's rings, whatever upper laps the run's chunks hold.
    const uint32_t encoder = run.layers - run.upper_laps;
    NpfInplaceEnds ends = npf_inplace_ends_open(1u, count, count, encoder);
    NpfInplaceEndsRoom room = npf_inplace_ends_room(run.homes, encoder);
    for (uint32_t n = 0; n < count; ++n) {
        room.kept.push_back(start + (n + 1u) * run.rows);
    }
    const auto ends_begin = std::chrono::steady_clock::now();
    const size_t ends_bytes =
        npf_inplace_ends_keep(api, home_chips, run.rows, run.layers, period - 1u, start, state, 0u, ends, room);
    const double ends_ms = npf_inplace_ms_since(ends_begin);
    dsv41_write_file(npf_inplace_ends_path(run.state_out), npf_inplace_ends_bytes(ends), "a state's kept ends");
    std::printf("npf in place state: %u kept ends inside the request's last chunk, its homes' first positions past "
                "%u, %u apart, at or before its end: the %u layers' rings of %zu of them off the chips, the window's "
                "%u rows each at the home's carry, %zu B read in %.1f ms; on the host %zu B an end, a state's rings; "
                "written beside the state\n",
                count, start, run.rows, encoder, room.homes.size(), TT_DSV41_WINDOW, ends_bytes, ends_ms,
                npf_inplace_end_bytes(encoder));
}
static void npf_inplace_state_out(TtSimApi &api, const EthGrid &grid, const NpfInplaceRun &run,
                                  const NpfInplaceRequest &request, uint32_t period) {
    npf_inplace_state_out(api, npf_inplace_home_chips(grid, run.chips, run.homes), run, request.file.requests[0].ids,
                          request.end, period);
}
// After a checked run in place with the cache layer (npf_real_inplace_bench): what its entries' casts left. Every
// home's pages of the cache layer's lists whole, of every position the run made (a padded end's too), against the
// lists as the homes that made them hold them, each its own rows'. Throws on a home unlike. Behind a turn begun from
// a held state (NpfInplaceRun's start) the positions before its start are the lists the host laid, alike.
// A packed request's homes are `home_chips`, its own (npf_inplace_packed_out).
static void npf_inplace_cache_cast_check(TtSimApi &api, const std::vector<uint32_t> &home_chips,
                                         const NpfInplaceRun &run) {
    const uint32_t positions = run.start + uint32_t(home_chips.size()) * run.rows * (run.passes / run.layers);
    const uint32_t slot = uint32_t(npf_inplace_source_places(home_chips, run.layers).size());
    const NpfInplaceSource made = npf_inplace_cache_place(home_chips, slot, run.rows, run.start);
    const auto begin = std::chrono::steady_clock::now();
    const NpfInplaceParts parts = npf_inplace_parts_read(api, {}, {made}, positions);
    const std::string unlike = npf_inplace_source_unlike(api, made, parts.entries[0], parts.chunks[0], positions);
    if (!unlike.empty()) {
        throw std::runtime_error("npf in place: the cache layer's entries' cast did not leave every home the lists "
                                 "as the homes that made them hold them:" +
                                 unlike);
    }
    std::printf("npf in place, the cache layer's entries' cast: each of the %zu homes' pages hold layer %u's %u "
                "entries and %zu index chunks' keys of the run's positions as the homes that made them hold them, "
                "each its own %u rows' a chunk; read in %.1f ms; bit-exact\n",
                home_chips.size(), npf_pipe_max_layers, positions, parts.chunks[0].size() / TT_DSV41_INDEX_CHUNK_BYTES,
                run.rows, npf_inplace_ms_since(begin));
}
static void npf_inplace_cache_cast_check(TtSimApi &api, const EthGrid &grid, const NpfInplaceRun &run) {
    npf_inplace_cache_cast_check(api, npf_inplace_home_chips(grid, run.chips, run.homes), run);
}
// A held state's `parts` (npf_inplace_lay_request), read from under `directory`, laid onto the chips where a turn
// begun from it in the table's chunk 0 finds them, the sources' lists to its start on every home and each layer's
// carried rows at the first home's carry (npf_inplace_start_places, npf_inplace_parts_lay). Whether the chips held
// those bytes before is said, and the lay is read back, the rings and every home's lists whole: throws on a part
// unlike. Behind a run (--state-lay) no run starts from it; before a run's start (--state-held) that run is the
// turn. With `pull` the lists are left to the turn's pullers (npf_inplace_pulled_check reads them back after it) and
// the rings alone are read back here.
static void npf_inplace_state_lay(TtSimApi &api, const EthGrid &grid, const NpfInplaceRun &run,
                                  const NpfInplaceParts &parts, const std::string &directory,
                                  NpfPullStage *pull = nullptr) {
    const std::vector<uint32_t> home_chips = npf_inplace_home_chips(grid, run.chips, run.homes);
    const std::vector<NpfInplaceRing> rings =
        npf_inplace_start_places(home_chips, run.rows, run.layers, uint32_t(parts.carried.size()), 0u);
    const std::vector<NpfInplaceSource> sources = npf_inplace_state_sources(home_chips, run.layers, run.rows, 0u);
    const bool held = npf_inplace_laid_unlike(api, rings, sources, parts).empty();
    const auto begin = std::chrono::steady_clock::now();
    const NpfInplaceLayBytes bytes = npf_inplace_parts_lay(api, rings, sources, parts, pull, 0u);
    const double lay_ms = npf_inplace_ms_since(begin);
    const auto back = std::chrono::steady_clock::now();
    const auto rings_unlike = [&] {
        return npf_inplace_parts_read(api, rings, {}, parts.end).carried == parts.carried ? "" : " the rings;";
    };
    const std::string unlike =
        bytes.pulled ? std::string(rings_unlike()) : npf_inplace_laid_unlike(api, rings, sources, parts);
    if (!unlike.empty()) {
        throw std::runtime_error("npf in place state: the chips do not hold the state as laid:" + unlike);
    }
    std::printf("npf in place state lay: the state under %s onto the chips in %.1f ms, %.1f MB, for a turn begun "
                "from it at position %u: its %zu rings at chip %zu's carry of the table's chunk 0, %u rows each to "
                "that position, and its %zu sources' lists to it on each of the %zu homes%s; before the lay "
                "the chips %s; read back in %.1f ms, %s the state's in every byte\n",
                directory.c_str(), lay_ms, double(bytes.laid) / 1e6, parts.end, rings.size(), rings.at(0).at(0).chip,
                rings.at(0).at(0).rows, sources.size(), home_chips.size(),
                bytes.pulled ? ", left to the turn's pullers in the stage" : "",
                held ? "held these bytes already, so the read back shows no write" : "held other bytes there",
                npf_inplace_ms_since(back), bytes.pulled ? "the rings" : "the rings and every home's lists");
}
// After a turn begun from a held state whose lists the chips' pullers laid (npf_inplace_state_lay with a pull):
// every home's lists of the state's sources to the turn's start, read whole, the state's in every byte. The turn
// writes its own entries from its start on alone. Throws on a home unlike.
// A packed turn's homes are `home_chips`, its own (npf_inplace_packed_out).
static void npf_inplace_pulled_check(TtSimApi &api, const std::vector<uint32_t> &home_chips, const NpfInplaceRun &run,
                                     const NpfInplaceParts &parts) {
    const std::vector<NpfInplaceSource> sources = npf_inplace_state_sources(home_chips, run.layers, run.rows, 0u);
    const auto begin = std::chrono::steady_clock::now();
    std::string unlike;
    for (size_t s = 0; s < sources.size(); ++s) {
        unlike += npf_inplace_source_unlike(api, sources[s], parts.entries[s], parts.chunks[s], parts.end);
    }
    if (!unlike.empty()) {
        throw std::runtime_error("npf in place state: the chips' pullers did not lay the held state's lists:" + unlike);
    }
    std::printf("npf in place state pull: after the turn every one of the %zu homes' lists of the %zu sources to "
                "position %u, as its pullers laid them, read back in %.1f ms, the state's in every byte\n",
                home_chips.size(), sources.size(), parts.end, npf_inplace_ms_since(begin));
}
static void npf_inplace_pulled_check(TtSimApi &api, const EthGrid &grid, const NpfInplaceRun &run,
                                     const NpfInplaceParts &parts) {
    npf_inplace_pulled_check(api, npf_inplace_home_chips(grid, run.chips, run.homes), run, parts);
}
// A packed run's turns' held states (NpfInplacePack's held), each request's `parts`[n] (npf_inplace_lay_request;
// none for a request from position 0), laid onto its own homes alone before the run's start, as a turn of its own
// finds its state on every home (npf_inplace_state_lay): its sources' lists to its start on each of its homes, and
// each layer's carried rows at its first home's carry of the table's chunk 0. The turns are laid together, by the
// host or with `pull` by the chips' pullers from one stage that holds them all, each chip's pullers given its own
// request's lists alone; a chip of a request from position 0 pulls nothing (npf_pull_load's count 0). Read back, the
// rings and with no pull every home's lists whole: throws on a part unlike.
// No cast of a packed chunk lands in a carry of the chunk after (NpfChunkPart: a request's last home casts no
// entries), and a home after another request's last takes its marks alone: of the chunk's own laps nothing but the
// host's lay lands in a turn's first home's carry, which the lay writes before the run's start words.
static void npf_inplace_packed_lay(TtSimApi &api, const EthGrid &grid, const NpfInplaceRun &run,
                                   const std::vector<std::optional<NpfInplaceParts>> &parts, NpfPullStage *pull) {
    const std::vector<uint32_t> home_chips = npf_inplace_home_chips(grid, run.chips, run.homes);
    const std::vector<NpfChunkPart> packed = npf_inplace_packed(run);
    std::vector<std::vector<NpfInplaceRing>> rings(packed.size());
    std::vector<std::vector<NpfInplaceSource>> sources(packed.size());
    std::vector<NpfInplaceLay> lays;
    std::string held, unlike;
    for (size_t n = 0; n < packed.size(); ++n) {
        if (!parts.at(n)) {
            continue;
        }
        const std::vector<uint32_t> chips = npf_inplace_part_chips(home_chips, packed[n]);
        rings[n] = npf_inplace_start_places(chips, run.rows, run.layers, uint32_t(parts[n]->carried.size()), 0u);
        sources[n] = npf_inplace_state_sources(chips, run.layers, run.rows, 0u);
        lays.push_back({rings[n], sources[n], *parts[n]});
        held += std::string(held.empty() ? " " : ", ") +
                (npf_inplace_laid_unlike(api, rings[n], sources[n], *parts[n]).empty() ? "its bytes already"
                                                                                       : "other bytes");
    }
    const auto begin = std::chrono::steady_clock::now();
    const NpfInplaceLayBytes bytes = npf_inplace_parts_lay(api, lays, pull, 0u);
    const double lay_ms = npf_inplace_ms_since(begin);
    const auto back = std::chrono::steady_clock::now();
    for (const NpfInplaceLay &lay : lays) {
        unlike += bytes.pulled ? (npf_inplace_parts_read(api, lay.rings, {}, lay.parts.end).carried == lay.parts.carried
                                      ? ""
                                      : " the rings;")
                               : npf_inplace_laid_unlike(api, lay.rings, lay.sources, lay.parts);
    }
    if (!unlike.empty()) {
        throw std::runtime_error("npf pack: the chips do not hold the turns' states as laid:" + unlike);
    }
    for (size_t n = 0; n < packed.size(); ++n) {
        if (parts[n]) {
            std::printf("npf pack lay: the chunk's request %zu, a turn from position %u, its state under %s laid onto "
                        "its %u homes from home %u alone: its %zu rings at chip %zu's carry of the table's chunk 0 and "
                        "its %zu sources' lists to its start on each of its homes\n",
                        n, parts[n]->end, run.pack[n].held.c_str(), packed[n].homes, packed[n].first_home,
                        rings[n].size(), rings[n].at(0).at(0).chip, sources[n].size());
        }
    }
    std::printf("npf pack lay: %zu turns' states laid in %.1f ms, %.1f MB%s; before the lay each turn's homes held, in "
                "turn,%s; read back in %.1f ms, %s each turn's in every byte\n",
                lays.size(), lay_ms, double(bytes.laid) / 1e6, bytes.pulled ? ", their lists left to the pullers" : "",
                held.c_str(), npf_inplace_ms_since(back),
                bytes.pulled ? "the rings" : "the rings and every home's lists");
}
// After a packed run (NpfInplaceRun's pack): each request's from its own homes alone, as a request of its own over
// them, from its start (0, or its turn's). With `pulled` the lists its turn's pullers laid, each of its homes' to
// its start (npf_inplace_pulled_check of `pulled`[n]); its cache layer's lists, every home's against those its
// request's homes made or the lay left; and with run.state_out its state written under its own directory beside the
// others', `p` and its place among them (npf_inplace_state_out of its own ring places): what --state-against holds
// to the same request run alone.
static void npf_inplace_packed_out(TtSimApi &api, const EthGrid &grid, const NpfInplaceRun &run,
                                   const std::vector<std::optional<NpfInplaceParts>> &pulled) {
    const std::vector<uint32_t> home_chips = npf_inplace_home_chips(grid, run.chips, run.homes);
    const NpfIdsFile file = npf_read_ids(run.ids);
    const std::vector<NpfChunkPart> parts = npf_inplace_packed(run);
    for (size_t n = 0; n < parts.size(); ++n) {
        NpfInplaceRun own = run;
        own.homes = parts[n].homes;
        own.end = run.pack[n].end;
        own.start = run.pack[n].start;
        own.state_out = run.state_out.empty() ? std::string() : run.state_out + "/p" + std::to_string(n);
        const std::vector<uint32_t> chips = npf_inplace_part_chips(home_chips, parts[n]);
        std::printf("npf pack: the chunk's request %zu, request %u of %s, on homes %u to %u (chips %u to %u in the "
                    "homes' order), from position %u to its end at %u\n",
                    n, run.pack[n].request, run.ids.c_str(), parts[n].first_home,
                    parts[n].first_home + parts[n].homes - 1u, chips.front(), chips.back(), own.start, own.end);
        if (n < pulled.size() && pulled[n]) {
            npf_inplace_pulled_check(api, chips, own, *pulled[n]);
        }
        if (npf_real_cached(run)) {
            npf_inplace_cache_cast_check(api, chips, own);
        }
        if (!own.state_out.empty()) {
            npf_inplace_state_out(api, chips, own, file.requests.at(run.pack[n].request).ids, own.end, 1u, true);
        }
    }
}

// tt-lab npf-inplace-bench --mix-check SHARES LAYER (host): layer `layer`'s FFN site's 25 sums of a row's streams
// and its mix, as the in-place engine's proxy makes them (a mix tile's dots, npf_dots_expected, with the sum of
// squares the site before left in the record) against the row function's on the same streams and share files in
// its three forms: a summer's dots, which decode runs; the FPU's dots on TT_DSV41_HC_DOT_PLANES planes with a
// summer's sum of squares; and those dots with the site's sum of squares, a dot member's. The streams are those the
// in-place attention site's proxy leaves of the bench's random rows. A count of the rows unlike in each, for
// finding where a state in place parts from the pipeline's: nothing is held to a bar.
static void npf_inplace_mix_check(const std::string &shares, uint32_t layer) {
    constexpr uint32_t rows = 64u, planes = TT_DSV41_HC_DOT_PLANES, dots = TT_DSV41_MHC_DOTS;
    const NpfFfnWeights w = npf_share_ffn_weights(shares, layer, false);
    const std::pair<const char *, Dsv41RowWeights> forms[] = {
        {"a summer's dots", dsv41_march_weights(shares, layer, 0u, 0u, Dsv41HcSquares::dots).w},
        {"the FPU's dots with a summer's squares",
         dsv41_march_weights(shares, layer, 0u, planes, Dsv41HcSquares::dots).w},
        {"the FPU's dots with the site's squares",
         dsv41_march_weights(shares, layer, 0u, planes, Dsv41HcSquares::site).w}};
    std::array<uint32_t, 3> unlike[std::size(forms)] = {};
    for (uint32_t r = 0; r < rows; ++r) {
        const std::vector<uint8_t> in = npf_bench_embed_row(r);
        std::vector<uint16_t> y(TT_DSV41_DIM);
        dsv41_row_values(in.data() + TT_NPF_STREAMS_BYTES, y.data());
        const NpfSiteRow made = npf_site_row_expected(w, 0u, in.data(), y.data());
        const std::array<float, dots> of_row = npf_dots_expected((const uint16_t *)made.streams.data(), w.held[1]);
        Dsv41HcPartials got;
        std::copy(of_row.begin(), of_row.end(), got.begin());
        std::memcpy(&got[TT_DSV41_HC_SQUARES], made.streams.data() + TT_NPF_STREAMS_VALUES_BYTES, 4u);
        const TtDsv41MhcMix got_mix = dsv41_sums_mix_expected(got, w.params[1]);
        const std::vector<float> h = npf_streams_values(made.streams.data());
        for (size_t f = 0; f < std::size(forms); ++f) {
            const Dsv41RowWeights &of = forms[f].second;
            const Dsv41HcPartials want = dsv41_row_sums(of, row_ffn, h.data());
            const TtDsv41MhcMix want_mix = dsv41_sums_mix_expected(want, of.params[row_ffn]);
            unlike[f][0] += std::memcmp(got.data(), want.data(), dots * sizeof(float)) != 0;
            unlike[f][1] += std::memcmp(&got[TT_DSV41_HC_SQUARES], &want[TT_DSV41_HC_SQUARES], sizeof(float)) != 0;
            unlike[f][2] += std::memcmp(&got_mix, &want_mix, sizeof(got_mix)) != 0;
        }
    }
    for (size_t f = 0; f < std::size(forms); ++f) {
        std::printf("npf in place mix check, layer %u's FFN site on %u rows' streams: against the row function with "
                    "%s, %u rows' dots, %u rows' sums of squares and %u rows' mixes are not the same bits\n",
                    layer, rows, forms[f].first, unlike[f][0], unlike[f][1], unlike[f][2]);
    }
}

// A made state of `end` positions and the first `rings` layers' rings: a made state's ids and lists
// (dsv41_handoff_made_state) with those rings, each cut to the slots a state holds; with the encoder's layers'
// rings a floored state.
static Dsv41UserState npf_inplace_made_state(uint32_t end, uint32_t seed, uint32_t rings) {
    Dsv41UserState made = dsv41_handoff_made_state(end, seed);
    made.windows.resize(rings);
    for (std::vector<uint8_t> &ring : made.windows) {
        const std::vector<uint8_t> mixed = ring;
        npf_state_ring(mixed.data(), end, ring.data());
    }
    return made;
}
// `parts` with every byte a state does not hold set: the carried rows before the ring's positions, each record's
// bytes past its window entry, and the places of each source's last index K chunk past its last key.
static void npf_inplace_parts_fill(NpfInplaceParts &parts, uint8_t fill) {
    constexpr uint32_t per = TT_DSV41_INDEX_CHUNK_KEYS;
    const std::vector<uint8_t> key(npf_state_key_bytes, fill);
    const size_t held = npf_inplace_carried_at(parts.end, npf_inplace_ring_first(parts.end));
    for (std::vector<uint8_t> &carried : parts.carried) {
        std::fill_n(carried.begin(), held, fill);
    }
    for (size_t at = 0; at < parts.carried.size() * npf_inplace_carried_rows; ++at) {
        uint8_t *record =
            parts.carried[at / npf_inplace_carried_rows].data() + at % npf_inplace_carried_rows * TT_NPF_ENTRY_BYTES;
        std::fill(record + TT_DSV41_WINDOW_ENTRY_BYTES, record + TT_NPF_ENTRY_BYTES, fill);
    }
    for (size_t s = 0; s < parts.sources.size(); ++s) {
        const uint32_t entries = parts.end / npf_inplace_source_ratio(parts.sources[s]);
        uint8_t *last = parts.chunks[s].data() + parts.chunks[s].size() - TT_DSV41_INDEX_CHUNK_BYTES;
        for (uint32_t n = entries % per; n != 0u && n < per; ++n) {
            npf_state_key_put(last, n, key.data());
        }
    }
}
// A made floored state of `end` positions through the parts a request's homes hold and back: the same state,
// whatever the parts hold that no state does, and one a hand-off's image takes. Against it as the reference, a part
// by part comparison names a changed ring's position, a changed entry and a changed key and no other part, says a
// source the state has not and the rings past the state's without counting them, and counts a ring unlike outside
// its held slots. States and parts no request in place leaves are refused by name.
static void npf_inplace_state_made_test(uint32_t end, uint32_t seed) {
    const Dsv41UserState made = npf_inplace_made_state(end, seed, npf_pipe_max_layers);
    const std::vector<int32_t> ids(made.tokens.begin(), made.tokens.end());
    const std::string of = " of a state of " + std::to_string(end) + " positions";
    const auto fail = [&](const std::string &what) {
        throw std::runtime_error("npf in place state test: " + what + of);
    };
    NpfInplaceParts parts = npf_inplace_parts(made);
    const Dsv41UserState plain = npf_inplace_state(parts, ids.data());
    npf_inplace_parts_fill(parts, uint8_t(0xA5));
    const Dsv41UserState back = npf_inplace_state(parts, ids.data());
    dsv41_handoff_state_holds(back);
    if (!dsv41_same_state(plain, made) || !dsv41_same_state(back, made) ||
        npf_inplace_state_against(made, back).differ != 0u) {
        fail("the parts do not give the state back, or give another with bytes set that no state holds,");
    }
    // The rings as the place of an end inside a chunk holds them, the rows it keeps at the most: the same state.
    NpfInplaceParts landed = parts;
    const size_t landed_bytes = size_t(std::min(end, npf_end_ring_most(end))) * TT_NPF_ENTRY_BYTES;
    for (std::vector<uint8_t> &carried : landed.carried) {
        carried = npf_inplace_carried_of({carried.end() - ptrdiff_t(landed_bytes), carried.end()});
    }
    if (!dsv41_same_state(npf_inplace_state(landed, ids.data()), made)) {
        fail("the rings as an end's place holds them do not give the state back,");
    }
    // The lists read as two ranges, cut at an index K chunk's start and inside one: the state before the cut joined
    // with what the positions past it added is the same state.
    for (const uint32_t from : {uint32_t(npf_copy_tokens), end - npf_copy_tokens}) {
        const Dsv41UserState held = npf_inplace_state(npf_inplace_parts_cut(parts, 0u, from), ids.data());
        const NpfInplaceParts added = npf_inplace_parts_cut(parts, from, end);
        if (!dsv41_same_state(npf_inplace_state_joined(held, added, ids.data()), made)) {
            fail("the lists to position " + std::to_string(from) + " joined with those past it do not give the state,");
        }
        npf_state_refused("in place, a range's parts as a whole request's" + of, "are not a whole request's",
                          [&] { (void)npf_inplace_state(added, ids.data()); });
        npf_state_refused("in place, a range's parts joined to a state of another end" + of,
                          "join a state in place of their sources",
                          [&] { (void)npf_inplace_state_joined(made, added, ids.data()); });
    }
    // One byte changed in a part: that part's line names where, and no other part differs.
    const uint32_t position = end - 5u, entry = end / 2u - 3u, held = end - npf_inplace_ring_first(end);
    const auto names = [&](const Dsv41UserState &reference, const Dsv41UserState &state, const std::string &line) {
        const NpfStateAgainst against = npf_inplace_state_against(reference, state);
        return against.differ == 1u && against.lines.find(line) != std::string::npos;
    };
    NpfInplaceParts ring = parts;
    ring.carried[7][npf_inplace_carried_at(end, position) + 40u] ^= 1u;
    Dsv41UserState entries = back, keys = back, fewer = back, whole = made, outside = made;
    entries.entries[1][size_t(entry) * TT_DSV41_KV_ENTRY_BYTES + 17u] ^= 1u;
    keys.keys[2][size_t(entry) * npf_state_key_bytes + 3u] ^= 1u;
    outside.windows[3][dsv41_window_exp_at(0u, (end + 3u) % TT_DSV41_WINDOW_SLOTS)] = 1u;
    const std::string of_entries = "layer 8's source: 1 of " + std::to_string(end / 2u) + " entries",
                      of_keys = "layer 14's source: 1 of " + std::to_string(end / 2u) + " keys",
                      first = " differ, the first entry " + std::to_string(entry) + " (position " +
                              std::to_string(2u * entry) + ") at its byte ";
    if (!names(made, npf_inplace_state(ring, ids.data()),
               "layer 7's ring: 1 of " + std::to_string(held) + " positions differ, the first position " +
                   std::to_string(position) + " at its byte 40 ") ||
        !names(made, entries, of_entries + first + "17 ") || !names(made, keys, of_keys + first + "3 ") ||
        !names(outside, back, "layer 3's ring: unlike outside its held positions' slots")) {
        fail("a changed ring's position, entry or key, or a byte outside a ring's held slots, is not the one part "
             "named as differing");
    }
    fewer.sources.pop_back();
    fewer.entries.pop_back();
    fewer.keys.pop_back();
    fewer.rings.pop_back();
    whole.windows.resize(dsv41_dram_layers, std::vector<uint8_t>(TT_DSV41_WINDOW_BYTES, uint8_t(1)));
    const NpfStateAgainst absent = npf_inplace_state_against(made, fewer),
                          floored = npf_inplace_state_against(whole, back);
    if (absent.differ != 0u || floored.differ != 0u ||
        absent.lines.find("layer 20's source: absent from the state") == std::string::npos ||
        floored.lines.find("rings of layers 20 to 39: not compared") == std::string::npos) {
        fail("a source the state has not, or the reference's rings past the state's, is not said or is counted");
    }
    // A state's rings are as many as it has: one of the model's layers' rings goes and comes back alike.
    Dsv41UserState model = made;
    for (uint32_t layer = npf_pipe_max_layers; layer < dsv41_dram_layers; ++layer) {
        model.windows.push_back(made.windows[layer % npf_pipe_max_layers]);
    }
    if (!dsv41_same_state(npf_inplace_state(npf_inplace_parts(model), ids.data()), model)) {
        fail("a ring of each of the model's layers does not come back through the parts");
    }
    // What a lay places: every ring and the encoder's sources' lists, the entries as the chunks a chip's pages hold;
    // rings and a source past the engine's layers are refused by name.
    const NpfInplaceParts placed = npf_inplace_parts_placed(parts, npf_pipe_max_layers);
    NpfInplaceParts few = parts;
    few.carried.resize(8u);
    if (placed.carried != parts.carried || placed.sources != std::vector<uint32_t>{2u, 8u, 14u, npf_pipe_max_layers} ||
        placed.entries[3] != parts.entries[3] || placed.chunks[1] != parts.chunks[1] ||
        npf_inplace_kv_entries(npf_inplace_kv_chunks(parts.entries[3]), end) != parts.entries[3]) {
        fail("the parts a lay places are not the rings and the four sources' lists, or entries do not come back "
             "through their main KV chunks,");
    }
    npf_state_refused("in place, a lay of the model's rings on the encoder's layers" + of, "rings of layers 20 to 39",
                      [&] { (void)npf_inplace_parts_placed(npf_inplace_parts(model), npf_pipe_max_layers); });
    npf_state_refused("in place, a lay of a source past the engine's layers" + of, "source of layer 8 has no place",
                      [&] { (void)npf_inplace_parts_placed(few, 8u); });
    NpfInplaceParts off = parts, short_ring = parts, short_list = parts;
    off.end = end - 2u;
    short_ring.carried[0].pop_back();
    short_list.entries[0].pop_back();
    Dsv41UserState pending = made;
    pending.rings[0][5] = 1.0f;
    npf_state_refused("in place, parts that end off a quad" + of, "to a later end of whole quads",
                      [&] { (void)npf_inplace_state(off, ids.data()); });
    npf_state_refused("in place, a carry place a byte short" + of, "a layer's carried rows",
                      [&] { (void)npf_inplace_state(short_ring, ids.data()); });
    npf_state_refused("in place, a source's entries a byte short" + of, "'s source of",
                      [&] { (void)npf_inplace_state(short_list, ids.data()); });
    npf_state_refused("in place, a ring with a byte outside its slots" + of, "holds bytes outside its last",
                      [&] { (void)npf_inplace_parts(outside); });
    npf_state_refused("in place, a state with a pending pair" + of, "holds a pending pair",
                      [&] { (void)npf_inplace_parts(pending); });
    npf_state_refused("in place, a ring's place's records past a carry place's" + of, "are not records of a carry",
                      [&] { (void)npf_inplace_carried_of(std::vector<uint8_t>(parts.carried[0].size() + 64u)); });
}
// Where the casts of a request's homes `home_chips`, of `rows` rows each, land the rows of the ring at an end
// `past` rows into a chunk (npf_end_ring, npf_end_ring_pieces): a row of the chunk, the chip it lands on, its DRAM
// channel and its record there.
struct NpfInplaceLanding {
    uint32_t row, chip, channel, record;
};
// A cast piece's entries as landings on `chip`, its home's first row `first` of the chunk.
static void npf_inplace_piece_landings(std::vector<NpfInplaceLanding> &landings, uint32_t first, uint32_t chip,
                                       const NpfEndRingPiece &piece) {
    for (uint32_t i = 0; i < piece.entries; ++i) {
        landings.push_back(
            {first + (piece.from + i) * TT_BH_DRAM_CHANNELS + piece.channel, chip, piece.channel, piece.to + i});
    }
}
// A packed request's (`to_end`) end may be its homes' end too (npf_end_ring).
static std::vector<NpfInplaceLanding> npf_inplace_end_landings(const std::vector<uint32_t> &home_chips, uint32_t rows,
                                                               uint32_t past, bool to_end = false) {
    std::vector<NpfInplaceLanding> landings;
    for (uint32_t home = 0; home < home_chips.size(); ++home) {
        NpfCross cross;
        cross.chip = home_chips[home];
        cross.request = uint32_t(home_chips.size());
        cross.place = home;
        cross.order = home_chips;
        const NpfEndRing part = npf_end_ring(cross, rows, past, to_end);
        for (const NpfEndRingPiece &piece : npf_end_ring_pieces(part, past)) {
            npf_inplace_piece_landings(landings, home * rows, part.to, piece);
        }
    }
    return landings;
}
// A made floored state that ends `past` positions into chunk `chunks` of a request (0: its first), through the
// records its homes hold once that chunk has run as chunk `place` of a programs' table of two: the chunk's rows of
// the ring at the end where their homes' casts land them on the home after the end's (npf_end_ring_pieces,
// npf_end_ring_addr), a row in one record, and for a chunk past the first the first home's carry of the chunk where
// its segments read it (npf_carry_unit), the 192 rows before the chunk. The rings' places
// (npf_inplace_ring_places) are the end's alone where it holds the rows a turn begun from the end reads
// (npf_end_ring_read) or the request's every row, else the carry's last rows and then the end's, those rows in all,
// and their pieces read those records alone and give the state back. The request's homes are `homes` chips from
// `chip` on: a Galaxy's, or a packed request's own (npf_inplace_pack_test). A packed request (`packed`) has its
// chunk from `start` in place of `chunks`' (0, or a turn's, the first home's carry the host's lay), in chunk `place`
// of the table, and its end may be its homes' end too, its ring at the end's place alike
// (npf_inplace_packed_ring_places). A chunk of `layers` laps leaves a ring of each: the encoder's, or with the upper
// laps the model's every layer's.
static void npf_inplace_end_test(uint32_t chunks, uint32_t past, uint32_t place, uint32_t homes = TT_EP32_CHIPS,
                                 uint32_t chip = 100u, bool packed = false, uint32_t start = 0u,
                                 uint32_t layers = npf_pipe_max_layers) {
    constexpr uint32_t rows = TT_NPF_ENGRAM_HOME_ROWS;
    constexpr uint32_t channels = TT_BH_DRAM_CHANNELS, record = TT_NPF_ENTRY_BYTES;
    constexpr uint32_t units = rows / TT_NPF_UNIT_ROWS, carried = npf_inplace_carried_rows;
    const uint32_t chunk = homes * rows, first = packed ? start : chunks * chunk;
    const uint32_t end = first + past, cast = std::min(past, npf_end_ring_most(past));
    const uint32_t read_rows = npf_end_ring_read(end);
    const bool joined = first != 0u && past < read_rows;
    const std::string of = " of a state that ends " + std::to_string(past) + " positions into chunk " +
                           std::to_string(chunks) + " of its request over " + std::to_string(homes) + " homes, chunk " +
                           std::to_string(place) + " of a table of two";
    std::vector<uint32_t> home_chips(homes);
    std::iota(home_chips.begin(), home_chips.end(), chip);
    const Dsv41UserState made = npf_inplace_made_state(end, 2026u + end, layers);
    const std::vector<int32_t> ids(made.tokens.begin(), made.tokens.end());
    const NpfInplaceParts parts = npf_inplace_parts(made);
    const std::vector<NpfInplaceRing> rings =
        packed ? npf_inplace_packed_ring_places(home_chips, rows, layers, layers, end, start, place)
               : npf_inplace_ring_places(home_chips, rows, layers, layers, end, place, 2u, 0u);
    const std::vector<NpfInplaceLanding> landings = npf_inplace_end_landings(home_chips, rows, past, packed);
    const std::vector<uint8_t> other(record, uint8_t(0xA5));
    // The rows read before the state's ring's, for a turn begun from the end or by a place of more rows than the
    // window's: other bytes here.
    const uint32_t first_read = end - (joined ? read_rows : cast);
    const size_t before_bytes = size_t(std::max(npf_inplace_ring_first(end), first_read) - first_read) * record;
    // A record of the homes by its chip, DRAM channel and address: position p's of a layer, or other bytes where
    // the state's ring holds none. Whether the record held none before.
    std::map<std::array<size_t, 3>, const uint8_t *> held;
    const auto hold = [&](uint32_t layer, size_t on, uint32_t channel, uint32_t addr, uint32_t p) {
        const uint8_t *bytes = p < npf_inplace_ring_first(end)
                                   ? other.data()
                                   : parts.carried[layer].data() + npf_inplace_carried_at(end, p);
        return held.insert({{on, channel, addr}, bytes}).second;
    };
    NpfInplaceParts read = parts;
    bool places = true;
    for (uint32_t layer = 0; layer < layers; ++layer) {
        const uint32_t lap = place * layers + layer;
        const uint32_t carry = npf_bench.entries.of(lap) +
                               npf_carry_unit(units, place, layer) * (TT_NPF_UNIT_ROWS / channels * record);
        const uint32_t landed = npf_end_ring_addr(lap, units, layers);
        const size_t after = home_chips[npf_end_ring_home(homes, rows, past)];
        for (uint32_t row = 0; first != 0u && row < carried; ++row) {
            hold(layer, chip, row % channels, carry + row / channels * record, end - past - carried + row);
        }
        for (const NpfInplaceLanding &landing : landings) {
            places = places && landing.chip == after &&
                     hold(layer, after, landing.channel, landed + landing.record * record, end - past + landing.row);
        }
        const NpfInplaceRing &ring = rings[layer];
        places = places && landings.size() == cast && ring.size() == (joined ? 2u : 1u) && ring.back().chip == after &&
                 ring.back().rows == cast && (!joined || (ring[0].chip == chip && ring[0].rows == read_rows - past));
        std::vector<uint8_t> &carried_read = read.carried[layer];
        carried_read.assign(carried_read.size(), uint8_t(0));
        std::vector<NpfInplacePiece> pieces;
        npf_inplace_ring_pieces(pieces, ring, carried_read.data());
        for (const NpfInplacePiece &piece : pieces) {
            const auto at = held.find({piece.chip, piece.channel, piece.addr});
            if (at == held.end() || piece.bytes != record) {
                throw std::runtime_error("npf in place state test: a ring's piece is no record its places hold" + of);
            }
            std::copy_n(at->second, record, piece.host);
        }
        const auto before = carried_read.begin() + ptrdiff_t(npf_inplace_carried_at(end, first_read));
        places = places && std::all_of(before, before + ptrdiff_t(before_bytes), [](uint8_t b) { return b == 0xA5u; });
        std::fill_n(before, before_bytes, uint8_t(0));
    }
    if (!places || read != parts || !dsv41_same_state(npf_inplace_state(read, ids.data()), made)) {
        throw std::runtime_error("npf in place state test: the ring's rows do not land a row a record on the home "
                                 "after the end's, the rings' places are not the end's with the first home's "
                                 "carry's last rows ahead where it is short, or their records do not give the "
                                 "state back," +
                                 of);
    }
}
// A packed chunk's requests over a Galaxy's homes (npf_inplace_packed): 8 homes from position 0 to their end, 7 of a
// turn from 1856 to 3500, 4 from position 0 to their end and 13 of a turn from 2944 to 6144, and the step before's 8,
// 8, 4 and 12 homes from position 0. Every home as its own request's (npf_part_cross) is the home of a request over
// that request's homes alone, and the window's cast of a lap (npf_window_to) brings its entries to the home after
// it there and its marks to the home after it in the run's order, as an unpacked run's; a request's last home casts
// no entries. The ring at a request's end, inside its last home or at its end, lands on the home after the end's
// among its own, the first, and its records there give its state back (npf_inplace_end_test over the request's
// homes): a turn's ring is whole there, its end in its last home of two or more past the rows a ring reads. With the
// upper laps, a chunk of the model's 40 layers, every layer's ring does alike, at its own lap's places. A home's rows
// that count in the encoder's last lap and in each upper lap with an expert stage (npf_part_reached) are those its
// request alone counts at the same place among its homes, none at another request's, and alone the request counts
// none past its homes: packing loses no row of a cone. A server's packed chunk alike: its last request's homes past
// its end the chunk's padding (4, 7 and 21 homes, the last's end 3,000 positions into them, its ring on its home
// after the end's), each request's rings at the places of the table's chunk the chunk ran in, the second's too. A
// request of one home, homes left over, an end short of its last home but the last request's, an end past its homes
// and five requests are each refused by name.
static void npf_inplace_pack_test() {
    constexpr uint32_t rows = TT_NPF_ENGRAM_HOME_ROWS, layers = npf_pipe_max_layers, chip = 100u;
    constexpr uint32_t homes = TT_EP32_CHIPS, units = rows / TT_NPF_UNIT_ROWS;
    NpfInplaceRun run;
    run.chips = homes;
    run.homes = homes;
    run.rows = rows;
    run.pack = {
        {8u, 0u, 2048u}, {7u, 3u, 3500u, "held", 0u, 1856u}, {4u, 1u, 1024u}, {13u, 2u, 6144u, "held", 0u, 2944u}};
    const std::vector<NpfChunkPart> turns = npf_inplace_packed(run);
    constexpr uint32_t firsts[] = {0u, 8u, 15u, 19u}, ends[] = {0u, 1644u, 0u, 3200u},
                       starts[] = {0u, 1856u, 0u, 2944u};
    bool packed = turns.size() == std::size(firsts);
    for (uint32_t n = 0; packed && n < turns.size(); ++n) {
        packed = turns[n].first_home == firsts[n] && turns[n].homes == run.pack[n].homes &&
                 turns[n].end_rows == ends[n] && turns[n].prompt == n && turns[n].position == starts[n];
    }
    NpfInplaceRun cold = run;
    cold.pack = {{8u, 0u, 2048u}, {8u, 3u, 1900u}, {4u, 1u, 1024u}, {12u, 2u, 3000u}};
    std::vector<uint32_t> home_chips(homes);
    std::iota(home_chips.begin(), home_chips.end(), chip);
    const std::vector<NpfChunkPart> colds = npf_inplace_packed(cold);
    // A server's packed chunk: its last request's homes past its end's the chunk's padding.
    const std::vector<NpfChunkPart> padded = {
        {0u, 4u, 0u, 0u, 0u}, {4u, 7u, 1u, 1856u, 1644u}, {11u, 21u, 2u, 0u, 3000u}};
    npf_chunk_parts_hold(padded, homes, rows);
    packed = packed && npf_chunk_part_end(padded[2], rows) == 3000u;
    for (const std::vector<NpfChunkPart> &parts : {turns, colds, padded}) {
        for (const uint32_t lap : {3u, layers + 7u}) {
            const NpfWindowWrap wrap = npf_window_wrap(lap, units, layers);
            for (uint32_t h = 0; h < homes; ++h) {
                NpfCross cross;
                cross.chip = home_chips[h];
                cross.request = homes;
                cross.place = h;
                cross.order = home_chips;
                cross.before = home_chips[(h + homes - 1u) % homes];
                cross.after = home_chips[(h + 1u) % homes];
                const NpfChunkPart &part = npf_chunk_part(parts, h);
                const std::vector<uint32_t> chips = npf_inplace_part_chips(home_chips, part);
                const NpfCross own = npf_part_cross(cross, part);
                const uint32_t place = h - part.first_home;
                const NpfWindowTo to = npf_window_to(cross, own, lap, units, layers, wrap, true);
                const NpfWindowTo alone = npf_window_to(cross, cross, lap, units, layers, wrap, false);
                packed = packed && own.order == chips && own.request == part.homes && own.place == place &&
                         own.before == chips[(place + part.homes - 1u) % part.homes] &&
                         own.after == chips[(place + 1u) % part.homes] && to.marks_to == cross.after &&
                         to.mark_lap == alone.mark_lap && alone.to == cross.after && alone.marks_to == cross.after &&
                         alone.entries && to.entries == (place + 1u != part.homes);
                if (place + 1u != part.homes) {
                    packed = packed && to.to == cross.after && to.to_lap == lap && to.to_unit == alone.to_unit;
                }
            }
        }
        for (const NpfChunkPart &part : parts) {
            const uint32_t end = part.end_rows ? part.end_rows : part.homes * rows;
            npf_inplace_end_test(0u, end, 0u, part.homes, chip + part.first_home, true, part.position);
            npf_inplace_end_test(0u, end, 1u, part.homes, chip + part.first_home, true, part.position);
            // The rows that count toward the request's state in the encoder's last lap and in each upper layer's
            // with an expert stage: at each of its homes those it counts alone at the same place among its homes,
            // none at another request's home, and alone none past its own homes.
            for (uint32_t layer = layers - 1u; layer + 1u < TT_DSV41_BACKBONE_LAYERS; ++layer) {
                const uint32_t reach = layer < layers ? UINT32_MAX : npf_counted_reach(layer);
                uint32_t own = 0, alone = 0;
                for (uint32_t h = 0; h < homes; ++h) {
                    const TtNpfCounted of = npf_part_reached(part, h, rows, reach);
                    const TtNpfCounted by = npf_home_reached(h, rows, end, reach);
                    const bool in = h - part.first_home < part.homes;
                    const TtNpfCounted at = in ? npf_home_reached(h - part.first_home, rows, end, reach) : of;
                    packed = packed && of.first == at.first && of.count == (in ? at.count : 0u) &&
                             (h < part.homes || by.count == 0u);
                    own += of.count;
                    alone += by.count;
                }
                packed = packed && own == alone && own == end - npf_reached_first(end, reach);
            }
        }
    }
    // With the upper laps: a chunk of the model's 40 layers' laps, on the map of a lay of them, whose entries store
    // holds every layer's carry and end ring (npf_end_ring_addr); the map in use is set back after.
    const NpfBenchMap whole = npf_bench;
    npf_bench = npf_bench_map(TT_DSV41_BACKBONE_LAYERS);
    for (const std::vector<NpfChunkPart> &parts : {turns, colds, padded}) {
        for (const NpfChunkPart &part : parts) {
            for (const uint32_t place : {0u, 1u}) {
                npf_inplace_end_test(0u, part.end_rows ? part.end_rows : part.homes * rows, place, part.homes,
                                     chip + part.first_home, true, part.position, TT_DSV41_BACKBONE_LAYERS);
            }
        }
    }
    npf_bench = whole;
    if (!packed) {
        throw std::runtime_error("npf in place state test: a packed chunk's requests are not their homes in turn "
                                 "from their starts, or a home's window's cast does not bring its entries to the home "
                                 "after it among its own request's, none from a request's last home, and its marks "
                                 "round the run's, or a home's rows that count in an encoder's or an upper lap are "
                                 "not those of its request alone at its place among its homes");
    }
    const auto refused = [&](const std::string &what, const std::vector<NpfInplacePack> &pack, const char *names) {
        NpfInplaceRun of = run;
        of.pack = pack;
        npf_state_refused("a packed chunk of " + what, names, [&] { (void)npf_inplace_packed(of); });
    };
    refused("a request of one home", {{1u, 0u, 256u}, {31u, 1u, 7936u}}, "two homes or more");
    refused("homes left over", {{16u, 0u, 4096u}, {8u, 1u, 2048u}}, "over the chunk's 32");
    refused("an end short of its last home", {{16u, 0u, 3840u}, {16u, 1u, 4096u}}, "its end inside its last home");
    NpfInplaceRun last = run;
    last.pack = {{16u, 0u, 4096u}, {16u, 1u, 3840u}};
    const std::vector<NpfChunkPart> short_last = npf_inplace_packed(last);
    if (short_last.size() != 2u || short_last[1].end_rows != 3840u) {
        throw std::runtime_error("npf in place state test: a packed chunk whose last request's end is short of its "
                                 "last home is refused, its homes past the end not the chunk's padding");
    }
    refused("an end past its homes", {{16u, 0u, 4100u}, {16u, 1u, 4096u}}, "is not inside its");
    refused("a turn's end past its homes", {{16u, 0u, 8200u, "held", 0u, 4096u}, {16u, 1u, 4096u}}, "rows from 4096");
    refused("five requests", {{8u, 0u, 2048u}, {8u, 1u, 2048u}, {8u, 2u, 2048u}, {4u, 3u, 1024u}, {4u, 4u, 1024u}},
            "4 at the most");
}
// A made state that ends at `end` positions, a quad off the window tiles, in both forms: with the model's rings it
// comes back through the parts and a hand-off's image takes it; with the encoder's rings alone it comes back too,
// and no hand-off takes it, which is said by its form's floor and is the image's own refusal. Its lists as the
// chips hold them: each source's entries are those of its main KV chunks cut at the end's entry, whatever the last
// chunk's later places hold, and a read's pieces lie within the whole chunks' bytes. Entries cut past their chunks,
// a last chunk not whole as a lay's and a lay at such an end are refused by name.
static void npf_inplace_grain_test(uint32_t end) {
    constexpr uint32_t layers = npf_pipe_max_layers, rows = TT_NPF_ENGRAM_HOME_ROWS;
    const std::string of = " of a state of " + std::to_string(end) + " positions";
    const auto fail = [&](const std::string &what) {
        throw std::runtime_error("npf in place state test: " + what + of);
    };
    const Dsv41UserState whole = npf_inplace_made_state(end, 2026u + end, dsv41_dram_layers),
                         floored = npf_inplace_made_state(end, 2026u + end, layers);
    const std::vector<int32_t> ids(whole.tokens.begin(), whole.tokens.end());
    const NpfInplaceParts parts = npf_inplace_parts(whole), fewer = npf_inplace_parts(floored);
    if (!dsv41_same_state(npf_inplace_state(parts, ids.data()), whole) ||
        !dsv41_same_state(npf_inplace_state(fewer, ids.data()), floored)) {
        fail("the parts do not give back the state of the model's rings, or of the encoder's,");
    }
    dsv41_handoff_state_holds(whole);
    if (!npf_inplace_state_untaken(whole).empty() ||
        npf_inplace_state_hashed(floored).find("no hand-off's sha256 (a state of 20 rings is handed off at whole "
                                               "16s") == std::string::npos) {
        fail("a state of the model's rings is not one a hand-off takes, or one of the encoder's rings is not said "
             "to have no hand-off's hash by its floor,");
    }
    npf_state_refused("in place, a floored state's image" + of, "a floor that is not a multiple of 16",
                      [&] { dsv41_handoff_state_holds(floored); });
    std::vector<uint32_t> home_chips(TT_EP32_CHIPS);
    std::iota(home_chips.begin(), home_chips.end(), 100u);
    std::vector<NpfInplaceSource> sources = npf_inplace_source_places(home_chips, layers);
    sources.push_back({layers, npf_bench_prompt_caches(uint32_t(sources.size())), home_chips, rows, 0u});
    for (size_t s = 0; s < sources.size(); ++s) {
        const uint32_t count = end / npf_inplace_source_ratio(sources[s].layer);
        std::vector<uint8_t> padded = parts.entries[s];
        padded.resize(npf_inplace_kv_chunks_bytes(count), uint8_t(0xA5));
        std::vector<uint8_t> kv = npf_inplace_kv_chunks(padded), index(npf_inplace_chunks_bytes(count));
        std::vector<NpfInplacePiece> pieces;
        npf_inplace_source_pieces(pieces, sources[s], 0u, count, kv.data(), index.data());
        const auto within = [&](const NpfInplacePiece &piece) {
            const std::vector<uint8_t> &of_list = piece.bytes == TT_DSV41_KV_CHUNK_BYTES ? kv : index;
            return piece.host >= of_list.data() && piece.host + piece.bytes <= of_list.data() + of_list.size();
        };
        if (npf_inplace_kv_entries(kv, count) != parts.entries[s] || !std::ranges::all_of(pieces, within) ||
            pieces.size() != kv.size() / TT_DSV41_KV_CHUNK_BYTES + index.size() / TT_DSV41_INDEX_CHUNK_BYTES) {
            fail("layer " + std::to_string(sources[s].layer) + "'s entries are not those of its main KV chunks cut "
                 "at the end's, or a read's pieces are not the whole chunks that hold its lists,");
        }
        npf_state_refused("in place, entries cut past their main KV chunks" + of, "are not the chunks of",
                          [&] { (void)npf_inplace_kv_entries(kv, count + TT_DSV41_KV_CHUNK_ENTRIES); });
    }
    npf_state_refused("in place, a lay's entries of a last main KV chunk not whole" + of,
                      "are not whole main KV chunks", [&] { (void)npf_inplace_kv_chunks(parts.entries.back()); });
    const std::vector<NpfInplaceRing> rings(layers);
    const uint32_t chunks_end = end / npf_copy_tokens * npf_copy_tokens;
    npf_inplace_lay_holds(
        rings, sources,
        npf_inplace_parts_placed(npf_inplace_parts(npf_inplace_made_state(chunks_end, 2026u + end, layers)), layers));
    npf_state_refused("in place, a lay at an end inside a main KV chunk" + of, "whole chunks of 32",
                      [&] { npf_inplace_lay_holds(rings, sources, npf_inplace_parts_placed(fewer, layers)); });
    npf_state_refused("in place, a state that ends off a quad" + of, "to a later end of whole quads",
                      [&] { (void)npf_inplace_parts(npf_inplace_made_state(end + 2u, 2026u + end, layers)); });
}
// A made floored state of `end` positions as a turn begun from it finds it laid. Of its parts as the chips hold
// them, other bytes wherever a state holds none, the engine's rows (npf_inplace_kept) are those from the window's
// before the turn's start to the ring's first; of the state and those rows, each layer's carried rows
// (npf_inplace_start_parts) end at the row before the start: the engine's entries, then the state's, each with
// nothing past it in its record, and zeros before the window's. The lists are the state's to the start, parts a lay
// takes at an end inside a main KV chunk too (npf_inplace_lay_holds). Rows of another count are refused by name.
// The state has `rings` rings: a run that leaves as many lays it (npf_inplace_lay_request), and one that leaves a
// ring more refuses it by name.
static void npf_inplace_start_test(uint32_t end, uint32_t rings) {
    constexpr uint32_t record = TT_NPF_ENTRY_BYTES, entry = TT_DSV41_WINDOW_ENTRY_BYTES;
    const Dsv41UserState made = npf_inplace_made_state(end, 2026u + end, rings);
    const NpfInplaceParts plain = npf_inplace_parts(made);
    NpfInplaceParts parts = plain;
    npf_inplace_parts_fill(parts, uint8_t(0xA5));
    const uint32_t start = npf_start_floor(end), rows = end - start;
    const std::vector<uint8_t> kept = npf_inplace_kept(parts);
    const NpfInplaceParts laid = npf_inplace_start_parts(made, kept), cut = npf_inplace_parts_cut(plain, 0u, start);
    const auto *ids = reinterpret_cast<const int32_t *>(made.tokens.data());
    if (!dsv41_same_state(npf_inplace_checkpoint(made, kept, false), npf_inplace_state(laid, ids))) {
        throw std::runtime_error("npf checkpoint: retained state differs from chunk reconstruction");
    }
    if (!rows && end >= npf_start_least + npf_start_grain) {
        const auto extended = npf_inplace_kept(parts, true);
        const auto earlier = npf_inplace_start_parts(made, extended, true);
        if (!dsv41_same_state(npf_inplace_checkpoint(made, extended, true), npf_inplace_state(earlier, ids))) {
            throw std::runtime_error("npf checkpoint: preceding grain differs from chunk reconstruction");
        }
    }
    bool held = kept.size() == parts.carried.size() * size_t(rows) * entry && laid.entries == cut.entries &&
                laid.chunks == cut.chunks && laid.end == start;
    for (size_t at = 0; at < laid.carried.size() * npf_inplace_carried_rows; ++at) {
        const uint32_t row = uint32_t(at % npf_inplace_carried_rows), back = npf_inplace_carried_rows - row;
        const uint8_t *got = laid.carried[at / npf_inplace_carried_rows].data() + size_t(row) * record;
        // The row is position start - back: the chips' record of it at the state's end, where the place keeps it.
        const bool before = back > TT_DSV41_WINDOW;
        const uint8_t *chips =
            before ? got
                   : parts.carried[at / npf_inplace_carried_rows].data() + npf_inplace_carried_at(end, start - back);
        const size_t same = before ? 0u : entry;
        held = held && std::equal(got, got + same, chips) &&
               std::all_of(got + same, got + record, [](uint8_t b) { return b == 0u; });
    }
    if (!held) {
        throw std::runtime_error("npf in place state test: a state of " + std::to_string(end) +
                                 " positions is not laid for a turn begun from it as its rings' places' rows from "
                                 "the window's before the turn's start, or its lists are not the state's to the "
                                 "start");
    }
    std::vector<uint32_t> home_chips(TT_EP32_CHIPS);
    std::iota(home_chips.begin(), home_chips.end(), 100u);
    npf_inplace_lay_holds(std::vector<NpfInplaceRing>(rings),
                          npf_inplace_state_sources(home_chips, rings, TT_NPF_ENGRAM_HOME_ROWS, 0u),
                          npf_inplace_parts_placed(laid, rings));
    std::vector<uint8_t> more = kept;
    more.push_back(uint8_t(0));
    npf_state_refused("in place, a turn begun from a state with rows that are not its end's", "a turn begins from",
                      [&] { (void)npf_inplace_start_parts(made, more); });
    NpfInplaceRun run;
    run.shares = "shares";
    run.request = true;
    run.chips = run.homes = TT_EP32_CHIPS;
    run.layers = rings;
    run.upper_laps = run.upper_run = rings - npf_pipe_max_layers;
    if (npf_inplace_lay_request(run, {made, kept}, "made") != npf_inplace_parts_placed(laid, rings)) {
        throw std::runtime_error("npf in place state test: a run of " + std::to_string(rings) +
                                 " laps' layers does not lay a state of as many rings as a turn begun from it "
                                 "finds it");
    }
    run.upper_run = run.upper_laps = rings - npf_pipe_max_layers + 1u;
    run.layers = rings + 1u;
    npf_state_refused("in place, a turn of a run that leaves a ring more than its state holds", "rings, not the",
                      [&] { (void)npf_inplace_lay_request(run, {made, kept}, "made"); });
}
// A make behind a held state of `from` positions and `rings` rings that ends inside a main KV chunk, its prompt's
// state ending at `end`: the held state cut at that chunk's first position (npf_inplace_state_cut) and joined with
// the parts a read from there gives is the prompt's whole state, a ratio-2 source's part chunk and the index K
// chunk's keys inside the cut among them. A cut at the state's own end is the state, and one past it is refused by
// name. The cut's time is printed: it copies the held lists.
static void npf_inplace_cut_test(uint32_t from, uint32_t end, uint32_t rings) {
    const Dsv41UserState made = npf_inplace_made_state(end, 2026u + end, rings);
    const std::vector<int32_t> ids(made.tokens.begin(), made.tokens.end());
    const NpfInplaceParts parts = npf_inplace_parts(made);
    const uint32_t cut = from - from % npf_copy_tokens;
    Dsv41UserState held = npf_inplace_state(npf_inplace_parts_cut(parts, 0u, from), ids.data());
    for (const std::vector<uint8_t> &carried : parts.carried) {
        held.windows.push_back(npf_inplace_ring(carried, from));
    }
    Dsv41UserState moved = held;
    const auto begin = std::chrono::steady_clock::now();
    Dsv41UserState before = npf_inplace_state_cut(std::move(moved), cut);
    const double cut_ms = npf_inplace_ms_since(begin);
    const auto reference_begin = std::chrono::steady_clock::now();
    const auto reference = npf_inplace_state(npf_inplace_parts_cut(npf_inplace_parts(held), 0u, cut),
                                            (const int32_t *)held.tokens.data());
    const double reference_ms = npf_inplace_ms_since(reference_begin);
    if (!dsv41_same_state(before, reference)) {
        throw std::runtime_error("direct cut disagrees with canonical state");
    }
    std::printf("direct cut parity: from %u to %u reference %.3f ms candidate %.3f ms\n", from, cut, reference_ms, cut_ms);

    const NpfInplaceParts added = npf_inplace_parts_cut(parts, cut, end);
    if (!dsv41_same_state(npf_inplace_state_joined(std::move(before), added, ids.data()), made) ||
        !dsv41_same_state(npf_inplace_state_cut(held, from), held)) {
        throw std::runtime_error("npf in place state test: a state of " + std::to_string(from) + " positions cut at " +
                                 std::to_string(cut) + " and joined with the parts from there to " +
                                 std::to_string(end) + " is not the whole state, or cut at its own end is not itself");
    }
    npf_state_refused("in place, a state cut past its end", "past its end",
                      [&] { (void)npf_inplace_state_cut(held, from + npf_copy_tokens); });
    std::printf("npf in place state test: a state of %u positions and %u rings cut at %u in %.2f ms and joined with "
                "the parts read from there to %u is the whole state\n",
                from, rings, cut, cut_ms, end);
}
// A made floored state that ends at the first position of home `home` of a chunk from position `start`, as an end
// kept inside a request whose chunk ran as chunk `place` of the programs' table. The pieces of its rings' read are
// the last window's rows' records of that home's carry of each layer (npf_carry_unit) and no other; those records,
// other bytes wherever a state holds none, put as the end's rings are the state's windows, as are a state's windows
// put as an end; both come back through the bytes a state's kept ends are written as, and a session's places are
// its own. An end that is not held, a place past a session's and bytes that are not their count's ends are refused
// by name.
static void npf_inplace_ends_test(uint32_t start, uint32_t home, uint32_t place) {
    constexpr uint32_t rows = TT_NPF_ENGRAM_HOME_ROWS, layers = npf_pipe_max_layers, chip = 100u;
    constexpr uint32_t channels = TT_BH_DRAM_CHANNELS, record = TT_NPF_ENTRY_BYTES, homes = TT_EP32_CHIPS;
    constexpr uint32_t units = rows / TT_NPF_UNIT_ROWS, carried = npf_inplace_carried_rows;
    const uint32_t end = start + home * rows;
    const std::string of = " of a kept end at " + std::to_string(end) + " positions";
    std::vector<uint32_t> home_chips(homes);
    std::iota(home_chips.begin(), home_chips.end(), chip);
    const Dsv41UserState made = npf_inplace_made_state(end, 2026u + end, layers);
    const Dsv41UserState other = npf_inplace_made_state(end + rows, 2027u + end, layers);
    NpfInplaceParts parts = npf_inplace_parts(made);
    npf_inplace_parts_fill(parts, uint8_t(0xA5));
    // The home's carry of each layer as the chips hold it: the place's record `row` is position end - carried + row's.
    std::map<std::array<size_t, 3>, const uint8_t *> held;
    for (uint32_t at = 0; at < layers * carried; ++at) {
        const uint32_t layer = at / carried, row = at % carried, lap = place * layers + layer;
        const uint32_t carry =
            npf_bench.entries.of(lap) + npf_carry_unit(units, place, layer) * (TT_NPF_UNIT_ROWS / channels * record);
        held[{chip + home, row % channels, carry + row / channels * record}] =
            parts.carried[layer].data() + size_t(row) * record;
    }
    NpfInplaceEndsRoom room = npf_inplace_ends_room(2u, layers);
    room.homes.push_back(home);
    const size_t bytes = npf_inplace_ends_pieces(home_chips, rows, layers, layers, place, room);
    bool pieces = bytes == layers * npf_inplace_end_records_bytes && room.pieces.size() == layers * TT_DSV41_WINDOW;
    for (size_t i = 0; pieces && i < room.pieces.size(); ++i) {
        const NpfInplacePiece &piece = room.pieces[i];
        const size_t layer = i / TT_DSV41_WINDOW, row = carried - TT_DSV41_WINDOW + i % TT_DSV41_WINDOW;
        const auto at = held.find({piece.chip, piece.channel, piece.addr});
        pieces = at != held.end() && piece.bytes == record && piece.host == room.records.data() + i * record &&
                 at->second == parts.carried[layer].data() + row * record;
        if (pieces) {
            std::copy_n(at->second, record, piece.host);
        }
    }
    NpfInplaceEnds ends = npf_inplace_ends_open(3u, 2u, 3u, layers), one = npf_inplace_ends_open(1u, 2u, 2u, layers);
    npf_inplace_ends_put(ends, 1u, end, room, 0u);
    npf_inplace_ends_put(ends, 1u, end + rows, other.windows);
    npf_inplace_ends_put(one, 0u, end + rows, other.windows);
    npf_inplace_ends_put(one, 0u, end, room, 0u);
    const std::vector<uint8_t> written = npf_inplace_ends_bytes(one);
    const NpfRingPlace first = npf_carry_place(home_chips, rows, layers, place * layers + 3u, 0u),
                       here = npf_carry_place(home_chips, rows, layers, place * layers + 3u, home);
    if (!pieces || npf_inplace_ends_windows(ends, 1u, end) != made.windows ||
        npf_inplace_ends_windows(ends, 1u, end + rows) != other.windows ||
        npf_inplace_ends_bytes_windows(written, "made", end) != made.windows ||
        npf_inplace_ends_bytes_windows(written, "made", end + rows) != other.windows ||
        npf_inplace_ends_find(ends, 0u, end) || npf_inplace_ends_find(ends, 2u, end + rows) || ends.held[1] != 2u ||
        ends.held[2] != 0u || npf_inplace_ends_used(ends) != 2u || !npf_inplace_ends_sound(ends) ||
        here.chip != chip + home || here.addr != first.addr || here.rows != carried || first.chip != chip) {
        throw std::runtime_error("npf in place state test: the rings' pieces are not the last window's rows' records "
                                 "of the home's carry of each layer, or those records and a state's windows do not "
                                 "come back as the end's rings from their session's places and from the ends' bytes," +
                                 of);
    }
    npf_inplace_ends_hold(ends, 1u, [&](uint32_t position) { return position == end; });
    if (!npf_inplace_ends_find(ends, 1u, end) || npf_inplace_ends_find(ends, 1u, end + rows) ||
        npf_inplace_ends_used(ends) != 1u || !npf_inplace_ends_sound(ends)) {
        throw std::runtime_error("npf in place state test: a session's places are not spare but the held end's" + of);
    }
    npf_state_refused("in place, a kept end no session holds" + of, "holds no kept end at",
                      [&] { (void)npf_inplace_ends_windows(ends, 2u, end); });
    npf_state_refused("in place, a kept end past a session's places" + of, "its list holds 2 of 2",
                      [&] { (void)npf_inplace_ends_take(one, 0u, end + 2u * rows); });
    // The pool is all the sessions': another session's two ends fill its three places, a third session then finds
    // none, and takes the place a session gives up, its rings zero. An end without a place is told once a fill.
    const size_t given = npf_inplace_ends_place(ends, 1u, end);
    npf_inplace_ends_put(ends, 2u, end, made.windows);
    npf_inplace_ends_put(ends, 2u, end + rows, other.windows);
    npf_state_refused("in place, a kept end past a full pool" + of, "the pool 0 spare of its 3 places",
                      [&] { (void)npf_inplace_ends_take(ends, 0u, end); });
    const bool full = npf_inplace_ends_used(ends) == 3u && npf_inplace_ends_sound(ends) &&
                      npf_inplace_ends_windows(ends, 2u, end + rows) == other.windows &&
                      npf_inplace_ends_windows(ends, 1u, end) == made.windows;
    const bool told =
        !npf_inplace_ends_tells(ends, 0u) && npf_inplace_ends_tells(ends, 2u) && !npf_inplace_ends_tells(ends, 1u);
    npf_inplace_ends_refill(ends);
    const bool still = !npf_inplace_ends_tells(ends, 1u);
    npf_inplace_ends_hold(ends, 1u, [](uint32_t) { return false; });
    npf_inplace_ends_refill(ends);
    const size_t taken = npf_inplace_ends_take(ends, 0u, end + rows);
    const auto ring = ends.rings.begin() + ptrdiff_t(npf_inplace_ends_at(ends, taken, 0u));
    if (!full || !told || !still || !npf_inplace_ends_tells(ends, 1u) || taken != given ||
        !std::all_of(ring, ring + ptrdiff_t(npf_inplace_end_bytes(layers)), [](uint8_t byte) { return byte == 0u; }) ||
        npf_inplace_ends_find(ends, 1u, end) || npf_inplace_ends_find(ends, 0u, end + rows) != taken ||
        npf_inplace_ends_used(ends) != 3u || !npf_inplace_ends_sound(ends)) {
        throw std::runtime_error("npf in place state test: a full pool does not hold its sessions' ends as put, a "
                                 "place a session gives up is not the next taken with its rings zero, or an end "
                                 "without a place is not told once a fill," +
                                 of);
    }
    const std::vector<std::vector<uint8_t>> few(made.windows.begin(), made.windows.begin() + 4);
    npf_state_refused("in place, a kept end of fewer rings than the engine's" + of, "a kept end's rings are",
                      [&] { npf_inplace_ends_put(ends, 2u, end, few); });
    npf_state_refused("in place, kept ends' bytes without the end" + of, "holds no kept end at",
                      [&] { (void)npf_inplace_ends_bytes_windows(written, "made", end + 2u * rows); });
    npf_state_refused("in place, kept ends' bytes a byte short" + of, "is not its count's kept ends",
                      [&] { (void)npf_inplace_ends_bytes_windows({written.begin(), written.end() - 1}, "made", end); });
    npf_state_refused("in place, a carry of a home past the request's" + of, "the home one of the request's",
                      [&] { (void)npf_carry_place(home_chips, rows, layers, place * layers, homes); });
    npf_state_refused("in place, more kept ends read than their room holds" + of, "pass the room reserved", [&] {
        room.homes.assign(3u, home);
        (void)npf_inplace_ends_pieces(home_chips, rows, layers, layers, place, room);
    });
}
static_assert(npf_inplace_ends_kept(0u, 8192u, 256u, 32u) == 32u && npf_inplace_ends_kept(0u, 2016u, 256u, 32u) == 7u &&
              npf_inplace_ends_kept(1984u, 8192u, 256u, 32u) == 24u &&
              npf_inplace_ends_kept(8192u, 8480u, 256u, 32u) == 1u &&
              npf_inplace_ends_kept(0u, 160u, 256u, 32u) == 0u && npf_inplace_ends_kept(0u, 16384u, 256u, 32u) == 32u);
// The pullers' writes as the lists among `writes`' pieces of the table's chunk `place` say (npf_pull's proxy): each
// entry's bytes of `stage` at its channel and address, with the host's other pieces. Throws on a list or an entry
// the job refuses or whose bytes no buffer of the stage holds.
static std::vector<NpfInplaceLaidPiece> npf_pull_proxy(const NpfInplaceLayWrites &writes, const NpfPullStage &stage,
                                                       uint32_t place) {
    constexpr uint32_t entry_bytes = uint32_t(sizeof(TtNpfPullEntry));
    std::vector<NpfInplaceLaidPiece> laid;
    for (const NpfInplaceLaidPiece &piece : writes.pieces) {
        uint32_t p = 0;
        while (p < npf_pull_tiles &&
               (piece.channel != p % TT_BH_DRAM_CHANNELS || piece.addr != npf_pull_list_addr(place, p))) {
            ++p;
        }
        if (p == npf_pull_tiles) {
            laid.push_back(piece);
            continue;
        }
        uint32_t count = 0;
        std::memcpy(&count, piece.host, sizeof(count));
        if (count > TT_NPF_PULL_LIST_ENTRIES || piece.bytes != 64u + count * entry_bytes) {
            throw std::runtime_error("npf pull test: chip " + std::to_string(piece.chip) + "'s puller " +
                                     std::to_string(p) + "'s list of " + std::to_string(count) +
                                     " entries is not its job's");
        }
        for (uint32_t i = 0; i < count; ++i) {
            TtNpfPullEntry e;
            std::memcpy(&e, piece.host + 64u + i * entry_bytes, entry_bytes);
            const uint64_t address = uint64_t(e.host_hi) << 32 | e.host_lo;
            // The address this chip reads a buffer at: its own where the buffer has one a chip.
            const auto at_chip = [&](const NpfPullBuffer &b) {
                return b.of_chip.empty() ? b.address : piece.chip < b.of_chip.size() ? b.of_chip[piece.chip] : ~0ull;
            };
            const auto buffer = std::ranges::find_if(stage.buffers, [&](const NpfPullBuffer &b) {
                return address >= at_chip(b) && address - at_chip(b) + e.bytes <= b.bytes;
            });
            if (e.channel >= TT_BH_DRAM_CHANNELS || e.bytes == 0u || (e.host_lo | e.dram_addr | e.bytes) % 64u ||
                uint64_t(e.host_lo) + e.bytes > (uint64_t(1) << 32) || buffer == stage.buffers.end()) {
                throw std::runtime_error("npf pull test: chip " + std::to_string(piece.chip) + "'s puller " +
                                         std::to_string(p) + "'s entry " + std::to_string(i) +
                                         " is not one its job takes from the stage");
            }
            laid.push_back({piece.chip, e.channel, e.dram_addr, e.bytes,
                            (const uint8_t *)buffer->host + (address - at_chip(*buffer))});
        }
    }
    return laid;
}
// What `pieces` leave in the chips' DRAM: of each chip its spans (channel, address, bytes) in order, adjacent ones
// joined, and their bytes in that order. Throws on two pieces over one place.
using NpfDramImage = std::map<size_t, std::pair<std::vector<std::array<uint32_t, 3>>, std::vector<uint8_t>>>;
static NpfDramImage npf_dram_image(std::vector<NpfInplaceLaidPiece> pieces) {
    std::ranges::sort(pieces, {}, [](const NpfInplaceLaidPiece &piece) {
        return std::tuple(piece.chip, piece.channel, piece.addr);
    });
    NpfDramImage image;
    for (const NpfInplaceLaidPiece &piece : pieces) {
        auto &[spans, bytes] = image[piece.chip];
        const bool after = !spans.empty() && spans.back()[0] == piece.channel;
        if (after && spans.back()[1] + spans.back()[2] > piece.addr) {
            throw std::runtime_error("npf pull test: two writes to chip " + std::to_string(piece.chip) +
                                     "'s DRAM channel " + std::to_string(piece.channel) + " at " +
                                     std::to_string(piece.addr));
        }
        if (after && spans.back()[1] + spans.back()[2] == piece.addr) {
            spans.back()[2] += piece.bytes;
        } else {
            spans.push_back({piece.channel, piece.addr, piece.bytes});
        }
        bytes.insert(bytes.end(), piece.host, piece.host + piece.bytes);
    }
    return image;
}
// A floored state of `end` positions laid for a turn begun from it in the table's chunk `place` by the pull
// (npf_inplace_lay_writes with a stage) against the host's lay: the host's pieces and the pullers' writes as their
// lists say (npf_pull_proxy) leave every one of the 32 homes' DRAM as the host's lay does, the rings the same writes
// and each home's lists whole. The stage's buffers, one across a 4 GB line of the address the chips read, are
// enough for the lists and no more; each chip's pullers' bytes are within an entry of each other. A stage a buffer
// short lays the state by the host's writes alone.
static void npf_inplace_pull_test(uint32_t end, uint32_t place) {
    constexpr uint32_t rows = TT_NPF_ENGRAM_HOME_ROWS, layers = npf_pipe_max_layers, buffer_bytes = 0x40000u;
    const Dsv41UserState made = npf_inplace_made_state(end, 2026u + end, layers);
    const NpfInplaceParts parts =
        npf_inplace_parts_placed(npf_inplace_start_parts(made, npf_inplace_kept(npf_inplace_parts(made))), layers);
    std::vector<uint32_t> home_chips(TT_EP32_CHIPS);
    std::iota(home_chips.begin(), home_chips.end(), 100u);
    const std::vector<NpfInplaceRing> rings = npf_inplace_start_places(home_chips, rows, layers, layers, place);
    const std::vector<NpfInplaceSource> sources = npf_inplace_state_sources(home_chips, layers, rows, 0u);
    npf_inplace_lay_holds(rings, sources, parts);
    const size_t staged = npf_pull_stage_bytes(sources, parts.end);
    constexpr uint32_t buffer_holds = buffer_bytes - TT_DSV41_KV_CHUNK_BYTES;
    const size_t count = (staged + buffer_holds - 1u) / buffer_holds;
    std::vector<std::vector<std::byte>> held(count, std::vector<std::byte>(buffer_bytes));
    NpfPullStage stage;
    for (size_t i = 0; i < count; ++i) {
        const uint64_t address = i == 1u ? 0xFFFF0000ull : 0x200000000ull + i * 0x100000ull;
        stage.buffers.push_back({held[i].data(), address, buffer_bytes, {}});
    }
    const auto begin = std::chrono::steady_clock::now();
    const NpfInplaceLayWrites host = npf_inplace_lay_writes(rings, sources, parts, nullptr, place);
    const NpfInplaceLayWrites pulled = npf_inplace_lay_writes(rings, sources, parts, &stage, place);
    const double plan_ms = npf_inplace_ms_since(begin);
    if (host.pull || !pulled.pull || host.laid != pulled.laid || host.pulled != 0u ||
        pulled.pulled != npf_pull_stage_bytes(sources, parts.end) * home_chips.size()) {
        throw std::runtime_error("npf in place pull test: a state of " + std::to_string(end) +
                                 " positions is not pulled whole through a stage its lists fit");
    }
    npf_pull_stage_copy(stage, *pulled.pull);
    const NpfDramImage want = npf_dram_image(host.pieces), got = npf_dram_image(npf_pull_proxy(pulled, stage, place));
    if (got != want) {
        throw std::runtime_error("npf in place pull test: the pullers' writes of a state of " + std::to_string(end) +
                                 " positions do not leave the homes' DRAM as the host's lay does");
    }
    const NpfPullPlan &plan = *pulled.pull;
    bool even = plan.lists.size() == home_chips.size() && plan.copies.back().buffer + 1u == count;
    size_t entries = 0;
    for (const auto &[chip, lists] : plan.lists) {
        uint64_t least = ~uint64_t(0), most = 0;
        for (const std::vector<uint8_t> &list : lists) {
            uint64_t bytes = 0;
            for (size_t at = 64u; at < list.size(); at += sizeof(TtNpfPullEntry)) {
                TtNpfPullEntry e;
                std::memcpy(&e, list.data() + at, sizeof(e));
                bytes += e.bytes;
                ++entries;
            }
            least = std::min(least, bytes);
            most = std::max(most, bytes);
        }
        even = even && most - least <= npf_pull_entry_most;
    }
    if (!even) {
        throw std::runtime_error("npf in place pull test: a state of " + std::to_string(end) +
                                 " positions is not staged to its stage's last buffer, or a chip's pullers' bytes are "
                                 "more than an entry apart");
    }
    NpfPullStage short_stage;
    short_stage.buffers.assign(stage.buffers.begin(), stage.buffers.end() - 1);
    const NpfInplaceLayWrites written = npf_inplace_lay_writes(rings, sources, parts, &short_stage, place);
    if (written.pull || written.pulled != 0u || npf_dram_image(written.pieces) != want) {
        throw std::runtime_error("npf in place pull test: a state of " + std::to_string(end) +
                                 " positions that passes its stage is not written whole by the host");
    }
    // Where an IOMMU translates: one region every chip reads at its own address, one chip's across a 4 GB line.
    const uint32_t region = uint32_t((staged + 0xFFFFFu) / 0x100000u * 0x100000u);
    std::vector<std::byte> one(region);
    NpfPullBuffer pinned{one.data(), 0u, region, std::vector<uint64_t>(home_chips.back() + 1u, ~0ull)};
    for (const uint32_t chip : home_chips) {
        pinned.of_chip[chip] =
            chip == home_chips[1] ? 0xFFFF0000ull : 0x300000000ull + (chip - home_chips[0]) * 0x40000000ull;
    }
    NpfPullStage own;
    own.buffers.push_back(std::move(pinned));
    const NpfInplaceLayWrites owned = npf_inplace_lay_writes(rings, sources, parts, &own, place);
    if (!owned.pull) {
        throw std::runtime_error("npf in place pull test: a state of " + std::to_string(end) +
                                 " positions is not pulled through one region read at each chip's own address");
    }
    npf_pull_stage_copy(own, *owned.pull);
    const std::vector<uint8_t> &first = owned.pull->lists.at(home_chips[0])[0],
                               &second = owned.pull->lists.at(home_chips[2])[0];
    if (npf_dram_image(npf_pull_proxy(owned, own, place)) != want || first == second) {
        throw std::runtime_error("npf in place pull test: the pullers' writes of a state of " + std::to_string(end) +
                                 " positions through one region read at each chip's own address do not leave the "
                                 "homes' DRAM as the host's lay does, or two chips' lists name the same addresses");
    }
    std::printf("npf in place pull test: a state of %u positions laid for a turn begun from it in the table's chunk "
                "%u: %zu B of lists staged in %zu buffers of %u B, %zu runs, %zu entries over the %zu homes' %u "
                "pullers each, planned with the host's lay in %.1f ms; the pullers' writes and the host's leave the "
                "homes' DRAM as the host's lay does, through one region read at each chip's own address too, and a "
                "stage a buffer short lays it by the host's writes\n",
                end, place, staged, count, buffer_bytes, plan.runs.size(), entries, home_chips.size(), npf_pull_tiles,
                plan_ms);
}
// tt-lab dsv41-state --test's part: made floored states that end inside the window, past the ring's wrap and at a
// chunk in place's end through the homes' parts and back (npf_inplace_state_made_test), and the rings' place
// (npf_ring_place) of a whole chunk on the first home, of an end inside it on the home after the end's with the
// window's slots' rows or the chunk's fewer, from the record its first row lands in, and refused for an end past
// the chunk. Then ends kept inside a chunk (npf_inplace_ends_test), states that end inside a first and a second
// chunk, at whole chunks of 32 and at quads off them,
// through the records their homes' casts land and their rings' places read (npf_inplace_end_test), a state at a
// quad in both forms with its lists' last chunks cut (npf_inplace_grain_test), the count of places of the ends
// beside those, and the refusals of a joined ring's bounds. Then held states that end 16 and 4 positions into a
// main KV chunk, cut where a make behind them reads from (npf_inplace_cut_test). And held states laid by the
// chips' pullers (npf_inplace_pull_test).
void npf_inplace_state_test() {
    npf_inplace_cut_test(131384u, 132544u, 40u);
    constexpr uint32_t ends[] = {96u, 160u, 8192u};
    for (const uint32_t end : ends) {
        npf_inplace_state_made_test(end, 2026u + end);
    }
    constexpr uint32_t rows = 256u, layers = npf_pipe_max_layers, lap = layers + 2u, chip = 100u;
    std::vector<uint32_t> home_chips(TT_EP32_CHIPS);
    std::iota(home_chips.begin(), home_chips.end(), chip);
    const auto place = [&](uint32_t end) { return npf_ring_place(home_chips, rows, layers, lap, end); };
    const NpfRingPlace whole = place(0u), early = place(96u), inside = place(1984u), late = place(8160u),
                       off = place(2016u);
    const NpfRingPlace quad = place(1988u), short_quad = place(100u);
    if (whole.chip != chip || whole.rows != npf_inplace_carried_rows || early.chip != chip + 1u || early.rows != 96u ||
        inside.chip != chip + 8u || inside.rows != TT_DSV41_WINDOW_SLOTS || late.chip != chip ||
        early.addr != inside.addr || late.addr != inside.addr || whole.addr == inside.addr ||
        off.chip != inside.chip || off.addr != inside.addr || off.rows != TT_DSV41_WINDOW + 32u) {
        throw std::runtime_error("npf in place state test: a ring's place is not the first home's carry for a whole "
                                 "chunk, or the home after the end's with the ring's rows for an end inside it, the "
                                 "window's slots' or the window's from the start of a turn begun there");
    }
    for (const uint32_t end : {288u, 304u, 2016u, 8192u}) {
        npf_inplace_start_test(end, npf_pipe_max_layers);
    }
    for (const uint32_t upper : {4u, uint32_t(dsv41_dram_layers) - npf_pipe_max_layers}) {
        npf_inplace_start_test(288u, npf_pipe_max_layers + upper);
        npf_inplace_start_test(2016u, npf_pipe_max_layers + upper);
    }
    if (whole.first != 0u || early.first != 0u || inside.first != 0u || off.first != 0u || quad.chip != chip + 8u ||
        quad.rows != TT_DSV41_WINDOW_SLOTS || quad.first != 4u || short_quad.rows != 100u || short_quad.first != 0u) {
        throw std::runtime_error("npf in place state test: a ring's place does not begin at its first record, or "
                                 "for an end 4 positions past a DRAM channel's first row at its fifth");
    }
    npf_inplace_pack_test();
    npf_inplace_ends_test(0u, 7u, 0u);
    npf_inplace_ends_test(1984u, 3u, 1u);
    npf_inplace_ends_test(8192u, 31u, 1u);
    npf_inplace_pull_test(2016u, 0u);
    npf_inplace_pull_test(4160u, 1u);
    npf_state_refused("in place, a turn begun from a state that ends before the first start", "a turn begins from",
                      [&] { (void)npf_inplace_start_parts(npf_inplace_made_state(160u, 2026u, layers), {}); });
    npf_state_refused("in place, a ring's place of an end past the chunk", "its end inside the chunk",
                      [&] { (void)place(TT_EP32_CHIPS * rows); });
    constexpr uint32_t chunk = TT_EP32_CHIPS * rows;
    // An end's ring's rows landed by its homes' casts: inside the first chunk short of the slots, across a home's
    // boundary and on the last home, and in a second chunk short of the window, each at a quad and at whole chunks.
    constexpr uint32_t pasts[][3] = {{1u, 32u, 0u},   {1u, 36u, 1u},   {1u, 64u, 1u},   {1u, 96u, 0u},  {1u, 100u, 0u},
                                     {1u, 2020u, 1u}, {0u, 100u, 0u},  {0u, 260u, 1u},  {0u, 288u, 0u}, {0u, 2012u, 0u},
                                     {0u, 2016u, 1u}, {0u, 2100u, 0u}, {0u, 8188u, 1u}};
    for (const auto &past : pasts) {
        npf_inplace_end_test(past[0], past[1], past[2]);
    }
    for (const uint32_t end : {100u, 2012u, chunk + 36u}) {
        npf_inplace_grain_test(end);
    }
    const auto places = [&](uint32_t end) {
        return npf_inplace_ring_places(home_chips, rows, layers, 1u, end).at(0).size();
    };
    NpfInplaceRun two;
    two.homes = TT_EP32_CHIPS;
    two.rows = rows;
    two.layers = layers;
    two.passes = 2u * layers;
    npf_inplace_state_end(two, chunk + 32u);
    npf_inplace_state_end(two, chunk + 36u);
    if (places(96u) != 1u || places(100u) != 1u || places(chunk) != 1u || places(chunk + 96u) != 2u ||
        places(chunk + TT_DSV41_WINDOW - 4u) != 2u || places(chunk + TT_DSV41_WINDOW) != 1u ||
        places(2u * chunk) != 1u) {
        throw std::runtime_error("npf in place state test: a ring is not one place at an end in the first chunk, at "
                                 "a chunk's end and the window's rows or more into a chunk, or not two at one fewer "
                                 "rows into a chunk past the first");
    }
    // A chunk of the encoder's laps and four upper ones, which the whole map's entries store has places for.
    constexpr uint32_t laps = layers + 4u;
    const auto upper_at = [&](uint32_t end) {
        return npf_inplace_ring_places(home_chips, rows, laps, laps, end, 1u, 2u, 0u).at(layers).at(0).addr;
    };
    if (upper_at(chunk) != npf_ring_place(home_chips, rows, laps, laps + layers, 0u).addr ||
        upper_at(2u * chunk) != npf_carry_place(home_chips, rows, laps, laps + layers, 0u).addr ||
        upper_at(chunk) == upper_at(2u * chunk)) {
        throw std::runtime_error("npf in place state test: the first upper layer's ring of a whole chunk is not in "
                                 "the first home's carry for the chunk after, or after a chunk past the first not "
                                 "in its carry of the chunk, where the last home's cast of a lap round the homes "
                                 "lands");
    }
    npf_state_refused("in place, a joined ring's rows of the chunk before past their place's", "are not the last of",
                      [&] { (void)npf_inplace_ring_joined(whole, whole.rows + 8u, early); });
    npf_state_refused("in place, a ring's places of a chunk past its table's", "of a programs' table of",
                      [&] { (void)npf_inplace_ring_places(home_chips, rows, layers, 1u, chunk + 32u, 2u, 2u, 0u); });
    npf_state_refused("in place, a state's end before its run's last chunk", "is not in the run's last chunk",
                      [&] { npf_inplace_state_end(two, chunk); });
    constexpr uint32_t cuts[][3] = {{304u, 2016u, layers},
                                    {292u, 2016u, dsv41_dram_layers},
                                    {8208u, 8480u, layers},
                                    {8196u, 8480u, dsv41_dram_layers},
                                    {24592u, 24880u, layers}};
    for (const auto &cut : cuts) {
        npf_inplace_cut_test(cut[0], cut[1], cut[2]);
    }
    std::printf("npf in place state test: made floored states of 96, 160 and 8192 positions as the parts a request's "
                "homes hold (each layer's carried rows, each source's entries and index K chunks) give the state "
                "back, with every byte no state holds set too, and a hand-off's image takes it; so does a state of "
                "the model's 40 rings; a changed ring position, entry and key are each the one part named, at their "
                "place; a source the state has not and the reference's rings past the state's are said and not "
                "counted; the lists as two ranges, cut at an index K chunk's start and inside one, join to the state; "
                "a lay places the rings and the encoder's sources' lists and refuses rings and a source past the "
                "engine's layers; "
                "the rings as the place of an end inside a chunk holds them give the state back, and a "
                "ring's place is the first home's carry for a whole chunk and the home after the end's for an end "
                "inside it; parts off a quad or short, a ring unlike outside its slots, a pending pair, a place's "
                "records past a carry place's and a ring's place of an end past the chunk are each refused by name; "
                "a state that ends 32, 36, 64, 96 and 100 positions into a second chunk comes back from its rings' "
                "two places, the first home's carry's last rows and then the end's place's, in either chunk of a "
                "table of two, and one that ends 100, 260, 288, 2012, 2016, 2100 and 8188 positions into a first "
                "chunk or 2020 into a second from the end's place alone, each row of the ring where its home's cast "
                "lands it, a row a record; a joined ring's rows past its place's, a chunk past its table's and an "
                "end before the run's last chunk are each refused by name; states of 100, 2012 and 8228 positions "
                "come back through the parts with the model's 40 rings, which a hand-off's image takes, and with "
                "the encoder's 20, which none takes off whole 16s and is said so by the form's floor; their entries "
                "are their main KV chunks' cut at the end's, a read's pieces the whole chunks, and entries past "
                "their chunks, a lay's last chunk not whole, a lay at such an end and an end off a quad are each "
                "refused by name; states of 288, 304, 2016 and 8192 positions are laid for a turn begun from them as "
                "the rows from the window's before its start, the engine's rows before the ring's among them, and "
                "the lists to the start, parts a lay takes; one that ends before the first start is refused; ends kept "
                "at a home's first position, 7, 3 and 31 homes into a chunk, are read as the last window's rows of "
                "that home's carry of each layer and come back as a state's rings from their session's places and "
                "from the bytes they are written as; chunks packed with requests of 8, 8, 4 and 12 homes from position "
                "0 and of 8, 7, 4 and 13 homes, two of them turns from 1856 and 2944, have each home's window's cast "
                "bring its entries to the home after it among its own request's, none from a last home, and its "
                "marks round the run's, and each request's ring, at an end inside its last home or at its end, lands "
                "on its first home and gives its state back, with the upper laps every layer's of 40; each home's rows "
                "that count in the encoder's last lap and in each upper lap are its request's alone at its place, "
                "none lost; "
                "packs of a home, of homes left over, of ends off their last homes and of five requests are each "
                "refused by name\n");
}

} // namespace

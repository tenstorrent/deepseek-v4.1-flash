// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// A user's state (Dsv41UserState) through the hand-off between two hosts (dsv41_handoff.h):
// the device's shape as the hand-off says it, a state as a record and one image of its parts in
// the frames' order, the image back as a state, rooms that take states off a receiver, and the two ends over the
// pump on a loopback socket. Nothing here is a serving process's: no table, no device and no thread of its own, so a
// bench that reads a state out of a Galaxy's DRAM links it as the server does. Host only. Included by tt_backend.cpp
// after tt_dsv41_state.cpp, with its own entry point (dsv41_state_send_main).
//
// An image holds what the reference's prefill leaves of a user (tools/dsv41_state.py): the prompt's ids, the last of
// them the step's first row's token and the caches those of the positions before it; no drafter ring, no view. A
// record that says otherwise is refused by name (dsv41_handoff_state_refusal). A delta's image holds the lists past
// the leading positions its receiver's room keeps (dsv41_handoff_delta_image), and the room splices it whole.
// The stream is plain TCP (dsv41_handoff.h), so both ends take 127.0.0.1 alone: between two hosts it rides a
// forwarded loopback port.

#include "serve/dsv41_handoff.h"
#include "common/sha256.h"

#include <arpa/inet.h>
#include <condition_variable>
#include <csignal>
#include <filesystem>
#include <mutex>
#include <poll.h>
#include <sys/socket.h>

namespace {

// A source's index keys are one list in a state and shards in a record: the list is cut in the record's shards as
// runs of whole keys and joined in their order, a stand-in for the device's own rule.
Dsv41HandoffShape dsv41_handoff_state_shape() {
    uint32_t sources = 0;
    for (uint32_t layer = 0; layer < dsv41_dram_layers; ++layer) {
        sources += dsv41_ships_compressor(layer) ? 1u : 0u;
    }
    if (sources == 0 || sources > dsv41_handoff_sources) {
        throw std::runtime_error("dsv41 handoff: " + std::to_string(sources) + " layers ship a compressor, and a " +
                                 "record holds 1 to " + std::to_string(dsv41_handoff_sources) + " sources");
    }
    // Every source but the last compresses by 2 and may hold a pending pair (dsv41_ratio_among).
    return {sources,
            uint32_t(dsv41_handoff_shards),
            dsv41_dram_layers,
            TT_DSV41_DRAFT_STAGES,
            sources - 1u,
            TT_DSV41_KV_PAGE_ENTRIES * TT_DSV41_KV_ENTRY_BYTES,
            TT_DSV41_INDEX_PAGE_BYTES,
            TT_DSV41_WINDOW_BYTES,
            TT_DSV41_COMPRESS_STATE_BYTES};
}

// Where a state's lists lie in its image, one after the other in the frames' order: a source's main KV, a (source,
// shard)'s index keys, the layers' window rings, the drafter's rings where the state brings them, the first sources'
// pending pairs, its tail rows.
struct Dsv41StateMap {
    uint64_t kv[dsv41_handoff_sources], index[dsv41_handoff_sources][dsv41_handoff_shards], rings, drafter, pairs,
        tail, bytes;
};
static_assert(dsv41_handoff_tail_row_bytes == TT_DSV41_DIM * 2u && dsv41_handoff_tail_rows == dsv41_dram_tail_rows,
              "a hand-off's tail rows are the model's rows, as many as decode stages a user");

Dsv41StateMap dsv41_handoff_state_map(const Dsv41HandoffRecord &record, const Dsv41HandoffShape &shape) {
    Dsv41StateMap map{};
    uint64_t at = 0;
    for (uint32_t source = 0; source < shape.sources; ++source) {
        map.kv[source] = at;
        at += record.kv_bytes[source];
    }
    for (uint32_t list = 0; list < shape.sources * shape.shards; ++list) {
        map.index[list / shape.shards][list % shape.shards] = at;
        at += record.index_bytes[list / shape.shards][list % shape.shards];
    }
    map.rings = at;
    map.drafter = map.rings + uint64_t(record.ring_layers) * shape.ring_bytes;
    map.pairs = map.drafter + uint64_t(record.drafter_rings) * shape.ring_bytes;
    map.tail = map.pairs + uint64_t(shape.pairs) * shape.pair_bytes;
    map.bytes = map.tail + uint64_t(record.tail_rows) * dsv41_handoff_tail_row_bytes;
    return map;
}

// Where a PART frame's bytes lie in its state's image.
uint64_t dsv41_handoff_part_at(const Dsv41StateMap &map, const Dsv41HandoffShape &shape, const Dsv41HandoffPart &part) {
    switch (part.kind) {
        case Dsv41HandoffPartKind::main_kv:
            return map.kv[part.source] + uint64_t(part.index) * shape.page_bytes + part.offset;
        case Dsv41HandoffPartKind::index_k:
            return map.index[part.source][part.shard] + uint64_t(part.index) * shape.index_page_bytes + part.offset;
        case Dsv41HandoffPartKind::window_ring:
            return map.rings + uint64_t(part.index) * shape.ring_bytes + part.offset;
        case Dsv41HandoffPartKind::drafter_ring:
            return map.drafter + uint64_t(part.index) * shape.ring_bytes + part.offset;
        case Dsv41HandoffPartKind::pending_pair:
            return map.pairs + uint64_t(part.index) * shape.pair_bytes + part.offset;
        case Dsv41HandoffPartKind::tail_rows:
            return map.tail + uint64_t(part.index) * dsv41_handoff_tail_row_bytes + part.offset;
        default:
            throw std::runtime_error("dsv41 handoff: a part of kind " + std::to_string(uint32_t(part.kind)) +
                                     " has no place in a state's image");
    }
}

static_assert(dsv41_handoff_kept_align == dsv41_kept_align, "a front's mark of a kept state ends where a delta's does");

// The entries of source `source` that a record's `cached` positions hold, which a delta does not send.
uint64_t dsv41_handoff_held_entries(const Dsv41HandoffRecord &record, const Dsv41HandoffShape &shape, uint32_t source) {
    return record.cached / dsv41_ratio_among(source, shape.sources);
}

// Why source `source`'s lists of a record are not those of a user with `before` positions behind its step's token,
// past the positions the record says are held; empty when they are.
std::string dsv41_handoff_source_refusal(const Dsv41HandoffRecord &record, const Dsv41HandoffShape &shape,
                                         uint32_t source, uint32_t before) {
    const uint32_t ratio = dsv41_ratio_among(source, shape.sources);
    const uint64_t entries = before / ratio - dsv41_handoff_held_entries(record, shape, source);
    uint64_t keys = 0;
    bool whole = true;
    for (uint32_t shard = 0; shard < shape.shards; ++shard) {
        keys += record.index_bytes[source][shard];
        whole = whole && record.index_bytes[source][shard] % dsv41_state_key_bytes == 0;
    }
    const bool pending = ratio == 2u && before % 2u == 1u;
    if (dsv41_state_lists_fit(record.kv_bytes[source], keys, before - record.cached, ratio) && whole &&
        record.pair_parity[source] == (pending ? 1u : 0u)) {
        return "";
    }
    return "source " + std::to_string(source) + " holds " + std::to_string(record.kv_bytes[source]) +
           " B of entries, " + std::to_string(keys) + " B of index keys and a pending parity of " +
           std::to_string(record.pair_parity[source]) + ", not those of " + std::to_string(entries) + " entries at " +
           std::to_string(before) + " positions with " + std::to_string(record.cached) + " held";
}

// The device's last source's layer, the first whose rows read that source's entries.
uint32_t dsv41_handoff_last_source() {
    uint32_t last = 0;
    for (uint32_t layer = 0; layer < dsv41_dram_layers; ++layer) {
        last = dsv41_ships_compressor(layer) ? layer : last;
    }
    return last;
}

// Why a record is not a state an image holds, by what it says; empty when it is one. A floored state
// (dsv41_rings_floored_at) is one where a lay places it: at a position that is a multiple of 16.
std::string dsv41_handoff_state_refusal(const Dsv41HandoffRecord &record, const Dsv41HandoffShape &shape) {
    if (record.positions < 2u || record.cached % dsv41_kept_align != 0u || record.cached >= record.positions) {
        return std::to_string(record.positions) + " ids of which " + std::to_string(record.cached) +
               " are held elsewhere: a state is a position at least and its step's token, and the positions held " +
               "are whole " + std::to_string(dsv41_kept_align) + "s before its token";
    }
    const bool floored = dsv41_rings_floored_at(record.ring_layers, dsv41_handoff_last_source());
    if (record.ring_lay != Dsv41HandoffRingLay::decode || !(floored || record.ring_layers == shape.layers) ||
        (record.drafter_rings != 0u && record.drafter_rings != shape.drafter_rings)) {
        return std::to_string(record.ring_layers) + " window rings in lay " +
               std::to_string(uint32_t(record.ring_lay)) + " and " + std::to_string(record.drafter_rings) +
               " drafter rings: a state holds a ring a layer, or the rings of the layers before the last source's, " +
               "in the decode lay and the drafter's rings or none";
    }
    if (floored && !dsv41_floor_aligned(record.positions - 1u)) {
        return std::to_string(record.ring_layers) + " window rings, the layers' before the last source's, at " +
               "position " + std::to_string(record.positions - 1u) + ": a floor that is not a multiple of " +
               std::to_string(TT_MVMUL_TILE_DIM) + " (a window tile masks one run)";
    }
    const uint64_t views = uint64_t(record.view_bytes[0]) + record.view_bytes[1] + record.view_bytes[2];
    if (dsv41_sampling_formed(record.sampling) || views != 0u) {
        return "a reply's form or " + std::to_string(views) + " B of views: a state brings neither";
    }
    if (record.tail_rows > dsv41_handoff_tail_rows) {
        return std::to_string(record.tail_rows) + " tail rows: a state brings " +
               std::to_string(dsv41_handoff_tail_rows) + " at most";
    }
    for (uint32_t source = 0; source < shape.sources; ++source) {
        const std::string refusal = dsv41_handoff_source_refusal(record, shape, source, record.positions - 1u);
        if (!refusal.empty()) {
            return refusal;
        }
    }
    return "";
}

// `list` made the `size` bytes at `bytes`, its first `stand` bytes standing as it holds them: the bytes past them
// are read behind them. Throws std::invalid_argument where it holds fewer. A list read whole is given room for as
// many bytes again, so the states that return onto it are read behind it with no copy of what stands.
void dsv41_handoff_list_onto(std::vector<uint8_t> &list, const uint8_t *bytes, uint64_t stand, uint64_t size) {
    if (stand > size || stand > list.size()) {
        throw std::invalid_argument("dsv41 handoff: a list of " + std::to_string(size) + " B read onto " +
                                    std::to_string(stand) + " B of a base that holds " + std::to_string(list.size()));
    }
    list.resize(stand);
    if (stand == 0u) {
        list.reserve(2u * size);
    }
    list.insert(list.end(), bytes + stand, bytes + size);
}

// The image `bytes` of `record`'s state and its ids as a user's state, read onto `base`: a state whose lists hold
// the image's first `kept` positions' entries and index keys alike, which stand as `base` holds them while the
// image's are read past them alone; its ids, rings and pairs are the image's. With no kept position `base` is an
// empty state and the image is read whole. Throws on a record that is none, and on a base that holds fewer.
// The layers that ship a compressor, a state's sources in their order.
static std::vector<uint32_t> dsv41_handoff_source_layers(const Dsv41HandoffShape &shape) {
    std::vector<uint32_t> sources;
    for (uint32_t layer = 0; layer < shape.layers; ++layer) {
        if (dsv41_ships_compressor(layer)) {
            sources.push_back(layer);
        }
    }
    return sources;
}

// A turn's state (Dsv41StateRooms::make): the `count` ids are its positions' tokens, the last its step's, and it
// brings no byte. Its rings and lists are its positions' in size and zero, and it is marked as standing on its
// home's chip (Dsv41UserState's stands): no lay writes them.
Dsv41UserState dsv41_handoff_made_state(const int32_t *ids, uint32_t count) {
    const Dsv41HandoffShape shape = dsv41_handoff_state_shape();
    Dsv41UserState state{{ids, ids + count}, {}, dsv41_handoff_source_layers(shape), {}, {}, {}, {}, true};
    state.windows.assign(shape.layers, std::vector<uint8_t>(shape.ring_bytes));
    for (uint32_t source = 0; source < shape.sources; ++source) {
        const size_t entries = (count - 1u) / dsv41_ratio_among(source, shape.sources);
        state.entries.emplace_back(entries * TT_DSV41_KV_ENTRY_BYTES);
        state.keys.emplace_back(entries * dsv41_state_key_bytes);
    }
    state.rings.assign(shape.sources,
                       std::vector<float>(TT_DSV41_COMPRESS_STATE_SLOTS * TT_DSV41_COMPRESS_STATE_BYTES / 4u));
    return state;
}

Dsv41UserState dsv41_handoff_image_state(const Dsv41HandoffRecord &record, const uint8_t *bytes, const int32_t *ids,
                                         uint32_t kept, Dsv41UserState base) {
    const Dsv41HandoffShape shape = dsv41_handoff_state_shape();
    const std::string refusal = dsv41_handoff_state_refusal(record, shape);
    if (!refusal.empty()) {
        throw std::runtime_error("dsv41 handoff: the record is no state's: " + refusal);
    }
    const Dsv41StateMap map = dsv41_handoff_state_map(record, shape);
    Dsv41UserState state{{ids, ids + record.positions},
                         {},
                         dsv41_handoff_source_layers(shape),
                         std::move(base.entries),
                         std::move(base.keys),
                         {},
                         {}};
    state.entries.resize(shape.sources);
    state.keys.resize(shape.sources);
    for (uint32_t layer = 0; layer < record.ring_layers; ++layer) {
        const uint8_t *ring = bytes + map.rings + uint64_t(layer) * shape.ring_bytes;
        state.windows.emplace_back(ring, ring + shape.ring_bytes);
    }
    for (uint32_t stage = 0; stage < record.drafter_rings; ++stage) {
        const uint8_t *ring = bytes + map.drafter + uint64_t(stage) * shape.ring_bytes;
        state.drafter.emplace_back(ring, ring + shape.ring_bytes);
    }
    state.tail_rows.resize(size_t(record.tail_rows) * TT_DSV41_DIM);
    std::memcpy(state.tail_rows.data(), bytes + map.tail, state.tail_rows.size() * 2u);
    const size_t pending = size_t(dsv41_state_slot(record.positions - 2u)) * shape.pair_bytes;
    for (uint32_t source = 0; source < shape.sources; ++source) {
        const uint64_t entries = record.kv_bytes[source] / TT_DSV41_KV_ENTRY_BYTES,
                       stand = kept / dsv41_ratio_among(source, shape.sources);
        dsv41_handoff_list_onto(state.entries[source], bytes + map.kv[source], stand * TT_DSV41_KV_ENTRY_BYTES,
                                record.kv_bytes[source]);
        dsv41_handoff_list_onto(state.keys[source], bytes + map.index[source][0], stand * dsv41_state_key_bytes,
                                entries * dsv41_state_key_bytes);
        state.rings.emplace_back(TT_DSV41_COMPRESS_STATE_SLOTS * TT_DSV41_COMPRESS_STATE_BYTES / 4u);
        if (record.pair_parity[source]) {
            std::memcpy((uint8_t *)state.rings.back().data() + pending,
                        bytes + map.pairs + uint64_t(source) * shape.pair_bytes, shape.pair_bytes);
        }
    }
    return state;
}
Dsv41UserState dsv41_handoff_image_state(const Dsv41HandoffRecord &record, const uint8_t *bytes, const int32_t *ids) {
    return dsv41_handoff_image_state(record, bytes, ids, 0u, {});
}

// A source's index keys by shard in a record: `keys` keys cut in the shape's shards as runs of whole keys.
void dsv41_handoff_cut_keys(Dsv41HandoffRecord &record, const Dsv41HandoffShape &shape, uint32_t source,
                            uint64_t keys) {
    for (uint64_t shard = 0; shard < shape.shards; ++shard) {
        record.index_bytes[source][shard] =
            (keys * (shard + 1u) / shape.shards - keys * shard / shape.shards) * dsv41_state_key_bytes;
    }
}

// The record of the whole state a delta's record makes with the positions its receiver holds: every list whole and
// nothing held.
Dsv41HandoffRecord dsv41_handoff_whole_record(const Dsv41HandoffRecord &record, const Dsv41HandoffShape &shape) {
    Dsv41HandoffRecord whole = record;
    whole.cached = 0u;
    std::fill(std::begin(whole.base_hash), std::end(whole.base_hash), uint8_t(0));
    for (uint32_t source = 0; source < shape.sources; ++source) {
        const uint64_t entries =
            dsv41_handoff_held_entries(record, shape, source) + record.kv_bytes[source] / TT_DSV41_KV_ENTRY_BYTES;
        whole.kv_bytes[source] = entries * TT_DSV41_KV_ENTRY_BYTES;
        dsv41_handoff_cut_keys(whole, shape, source, entries);
    }
    return whole;
}

template<typename T> bool dsv41_same_bytes(const std::vector<std::vector<T>> &a, const std::vector<std::vector<T>> &b) {
    const auto same = [](const std::vector<T> &x, const std::vector<T> &y) {
        return x.size() == y.size() && std::memcmp(x.data(), y.data(), x.size() * sizeof(T)) == 0;
    };
    return a.size() == b.size() && std::equal(a.begin(), a.end(), b.begin(), same);
}

// Whether two states hold the same bytes.
bool dsv41_same_state(const Dsv41UserState &a, const Dsv41UserState &b) {
    return a.tokens == b.tokens && a.sources == b.sources && dsv41_same_bytes(a.windows, b.windows) &&
           dsv41_same_bytes(a.entries, b.entries) && dsv41_same_bytes(a.keys, b.keys) &&
           dsv41_same_bytes(a.rings, b.rings) && dsv41_same_bytes(a.drafter, b.drafter) && a.tail_rows == b.tail_rows;
}

// A state as a sender offers it: its record (offer() lays the frames' count, the bytes and the ids' hash), the image
// of its parts and its ids.
struct Dsv41StateImage {
    Dsv41HandoffRecord record;
    std::vector<uint8_t> bytes;
    std::vector<int32_t> ids;
};

// Throws on a state that is not the shape's, and on one its own image does not give back byte for byte. With
// `cached` over 0 the image is a delta's (Dsv41HandoffRecord cached): the state's lists past those positions'
// entries, under `said`, the hash the receiver said of the state its room keeps. Its sender vouches that the kept
// state's lists are the state's first: no byte of them is read here.
Dsv41StateImage dsv41_handoff_state_image(const Dsv41UserState &state, uint32_t cached, const Sha256::Digest &said,
                                           std::vector<Dsv41HandoffSpan> *loan = nullptr) {
    const Dsv41HandoffShape shape = dsv41_handoff_state_shape();
    const auto sized = [&](const auto &lists, size_t count) { return lists.size() == count; };
    if (state.tokens.size() < 2u || !sized(state.sources, shape.sources) || !sized(state.entries, shape.sources) ||
        !sized(state.keys, shape.sources) || !sized(state.rings, shape.sources) || !dsv41_state_drafter_fits(state) ||
        state.tail_rows.size() % TT_DSV41_DIM != 0u) {
        throw std::runtime_error("dsv41 handoff: a state of " + std::to_string(state.tokens.size()) + " tokens, " +
                                 std::to_string(state.windows.size()) + " window rings, " +
                                 std::to_string(state.drafter.size()) + " drafter rings and " +
                                 std::to_string(state.sources.size()) + " sources is not the device's");
    }
    Dsv41StateImage image{};
    Dsv41HandoffRecord &record = image.record;
    const uint32_t before = uint32_t(state.tokens.size() - 1u);
    record.positions = before + 1u;
    record.ring_layers = uint32_t(state.windows.size());
    record.drafter_rings = uint32_t(state.drafter.size());
    record.ring_lay = Dsv41HandoffRingLay::decode;
    record.sampling.format = Dsv41Format::text;
    record.cached = cached;
    record.tail_rows = uint32_t(state.tail_rows.size() / TT_DSV41_DIM);
    if (cached != 0u) {
        std::copy(said.begin(), said.end(), record.base_hash);
    }
    // A source's lists past the entries the cached positions hold: where its entries and its keys begin.
    std::vector<std::array<size_t, 2>> past(shape.sources);
    for (uint32_t source = 0; source < shape.sources; ++source) {
        const uint64_t held = dsv41_handoff_held_entries(record, shape, source);
        past[source] = {size_t(held) * TT_DSV41_KV_ENTRY_BYTES, size_t(held) * dsv41_state_key_bytes};
        if (state.entries[source].size() < past[source][0] || state.keys[source].size() < past[source][1]) {
            throw std::runtime_error("dsv41 handoff: a delta onto " + std::to_string(cached) +
                                     " positions of a state whose source " + std::to_string(source) +
                                     " holds fewer entries than they do");
        }
        record.kv_bytes[source] = state.entries[source].size() - past[source][0];
        dsv41_handoff_cut_keys(record, shape, source,
                               (state.keys[source].size() - past[source][1]) / dsv41_state_key_bytes);
        record.pair_parity[source] = dsv41_ratio_among(source, shape.sources) == 2u && before % 2u == 1u;
    }
    const std::string refusal = dsv41_handoff_state_refusal(record, shape);
    if (!refusal.empty()) {
        throw std::runtime_error("dsv41 handoff: the state is not one an image holds: " + refusal);
    }
    const Dsv41StateMap map = dsv41_handoff_state_map(record, shape);
    image.ids.assign(state.tokens.begin(), state.tokens.end());
    // In-place text ends on a whole quad with no pending pair. Borrow its immutable lists and windows
    // until both the send and its digest finish. All other shapes retain the copying round trip.
    if (loan) loan->clear();
    if (loan && before % 4u == 0u && state.tail_rows.empty() && state.drafter.empty()) {
        static constexpr uint8_t zeros[TT_DSV41_COMPRESS_STATE_SLOTS * TT_DSV41_COMPRESS_STATE_BYTES]{};
        if (state.sources != dsv41_handoff_source_layers(shape) || state.windows.size() != record.ring_layers ||
            state.tokens.size() != record.positions || shape.pair_bytes > sizeof(zeros)) {
            throw std::runtime_error("dsv41 handoff: incompatible state for borrowed transfer");
        }
        uint64_t total = 0;
        const auto list = [&](const auto &bytes, size_t begin, uint64_t offset, uint64_t size, size_t unit) {
            if (offset != total || begin > bytes.size() || size > bytes.size() - begin || !unit) {
                throw std::runtime_error("dsv41 handoff: borrowed list does not fit the wire map");
            }
            for (size_t done = 0; done < size; done += unit) {
                loan->push_back({bytes.data() + begin + done, std::min(unit, size_t(size) - done)});
            }
            total += size;
        };
        for (uint32_t i = 0; i < shape.sources; ++i) {
            const auto &entries = state.entries[i];
            list(entries, past[i][0], map.kv[i], record.kv_bytes[i], shape.page_bytes);
            if (entries.size() - past[i][0] != record.kv_bytes[i]) {
                throw std::runtime_error("dsv41 handoff: extra KV bytes");
            }
        }
        for (uint32_t i = 0; i < shape.sources; ++i) {
            const auto &keys = state.keys[i];
            size_t at = past[i][1];
            for (uint32_t j = 0; j < shape.shards; ++j) {
                list(keys, at, map.index[i][j], record.index_bytes[i][j], shape.index_page_bytes);
                at += record.index_bytes[i][j];
            }
            if (at != keys.size()) throw std::runtime_error("dsv41 handoff: extra index bytes");
        }
        for (uint32_t i = 0; i < record.ring_layers; ++i) {
            list(state.windows[i], 0, map.rings + uint64_t(i) * shape.ring_bytes, state.windows[i].size(),
                 shape.ring_bytes);
            if (state.windows[i].size() != shape.ring_bytes) throw std::runtime_error("dsv41 handoff: ring size");
        }
        for (const auto &ring : state.rings) {
            if (ring.size() != sizeof(zeros) / sizeof(float) || std::memcmp(ring.data(), zeros, sizeof(zeros))) {
                throw std::runtime_error("dsv41 handoff: nonempty compressor at aligned end");
            }
        }
        if (total != map.pairs || total + uint64_t(shape.pairs) * shape.pair_bytes != map.bytes) {
            throw std::runtime_error("dsv41 handoff: borrowed image has incorrect extent");
        }
        loan->insert(loan->end(), shape.pairs, Dsv41HandoffSpan{zeros, shape.pair_bytes});
        return image;
    }
    image.bytes.resize(map.bytes);
    const size_t pending = size_t(dsv41_state_slot(before - 1u)) * shape.pair_bytes;
    for (uint32_t source = 0; source < shape.sources; ++source) {
        std::copy(state.entries[source].begin() + ptrdiff_t(past[source][0]), state.entries[source].end(),
                  image.bytes.begin() + map.kv[source]);
        std::copy(state.keys[source].begin() + ptrdiff_t(past[source][1]), state.keys[source].end(),
                  image.bytes.begin() + map.index[source][0]);
        if (record.pair_parity[source] && state.rings[source].size() * 4u >= pending + shape.pair_bytes) {
            std::memcpy(&image.bytes[map.pairs + uint64_t(source) * shape.pair_bytes],
                        (const uint8_t *)state.rings[source].data() + pending, shape.pair_bytes);
        }
    }
    for (uint32_t layer = 0; layer < record.ring_layers && state.windows[layer].size() == shape.ring_bytes; ++layer) {
        std::copy(state.windows[layer].begin(), state.windows[layer].end(),
                  image.bytes.begin() + map.rings + uint64_t(layer) * shape.ring_bytes);
    }
    for (size_t stage = 0; stage < state.drafter.size(); ++stage) {
        std::copy(state.drafter[stage].begin(), state.drafter[stage].end(),
                  image.bytes.begin() + map.drafter + uint64_t(stage) * shape.ring_bytes);
    }
    std::memcpy(&image.bytes[map.tail], state.tail_rows.data(), state.tail_rows.size() * 2u);
    const Dsv41UserState back = dsv41_handoff_image_state(record, image.bytes.data(), image.ids.data());
    const auto same_past = [](const std::vector<uint8_t> &sent, const std::vector<uint8_t> &whole, size_t from) {
        return sent.size() == whole.size() - from && std::memcmp(sent.data(), whole.data() + from, sent.size()) == 0;
    };
    bool same = back.tokens == state.tokens && back.sources == state.sources &&
                dsv41_same_bytes(back.windows, state.windows) && dsv41_same_bytes(back.rings, state.rings) &&
                dsv41_same_bytes(back.drafter, state.drafter) && back.tail_rows == state.tail_rows;
    for (uint32_t source = 0; source < shape.sources; ++source) {
        same = same && same_past(back.entries[source], state.entries[source], past[source][0]) &&
               same_past(back.keys[source], state.keys[source], past[source][1]);
    }
    if (!same) {
        throw std::runtime_error("dsv41 handoff: the state's image does not give the state back: a ring of another "
                                 "size, or a compressor's state ring that holds more than its pending pair");
    }
    return image;
}
Dsv41StateImage dsv41_handoff_state_image(const Dsv41UserState &state) {
    return dsv41_handoff_state_image(state, 0u, {});
}

// Whether `state` is one a hand-off's image holds and gives back.
bool dsv41_handoff_imaged(const Dsv41UserState &state) {
    try {
        (void)dsv41_handoff_state_image(state);
    } catch (const std::runtime_error &) {
        return false;
    }
    return true;
}

// Throws unless `state` is one a hand-off's image holds and gives back: what `tt-lab dsv41-state-send` requires of
// the state it reads (the pass bench holds a launch of the model's layers to it).
void dsv41_handoff_state_holds(const Dsv41UserState &state) {
    (void)dsv41_handoff_state_image(state);
}

// The image's units as offer() takes them: each list cut in its unit, the last one short.
std::vector<Dsv41HandoffSpan> dsv41_handoff_state_units(const Dsv41HandoffRecord &record,
                                                        const Dsv41HandoffShape &shape, const uint8_t *bytes) {
    const Dsv41StateMap map = dsv41_handoff_state_map(record, shape);
    std::vector<Dsv41HandoffSpan> units;
    const auto list = [&](uint64_t at, uint64_t size, uint64_t unit) {
        for (uint64_t done = 0; done < size; done += unit) {
            units.push_back({bytes + at + done, size_t(std::min(unit, size - done))});
        }
    };
    for (uint32_t source = 0; source < shape.sources; ++source) {
        list(map.kv[source], record.kv_bytes[source], shape.page_bytes);
    }
    for (uint32_t at = 0; at < shape.sources * shape.shards; ++at) {
        const uint32_t source = at / shape.shards, shard = at % shape.shards;
        list(map.index[source][shard], record.index_bytes[source][shard], shape.index_page_bytes);
    }
    list(map.rings, map.pairs - map.rings, shape.ring_bytes);
    list(map.pairs, map.tail - map.pairs, shape.pair_bytes);
    list(map.tail, map.bytes - map.tail, dsv41_handoff_tail_row_bytes);
    return units;
}

// A state's image `image` with `count` tail rows `rows` behind its lists, the last of them (Dsv41HandoffRecord
// tail_rows): what a prefill that hands decode a tail with image words sends, of a request's own rows, with no copy
// of its state. Throws std::invalid_argument on an image that brings rows already and on more than a state takes.
void dsv41_handoff_tail_image(Dsv41StateImage &image, const uint16_t *const *rows, size_t count) {
    if (image.record.tail_rows != 0u || count > dsv41_handoff_tail_rows) {
        throw std::invalid_argument("dsv41 handoff: " + std::to_string(count) + " tail rows onto an image of " +
                                    std::to_string(image.record.tail_rows) + ": a state brings " +
                                    std::to_string(dsv41_handoff_tail_rows) + " at most, laid once");
    }
    for (size_t k = 0; k < count; ++k) {
        const uint8_t *row = (const uint8_t *)rows[k];
        image.bytes.insert(image.bytes.end(), row, row + dsv41_handoff_tail_row_bytes);
    }
    image.record.tail_rows = uint32_t(count);
}

// What both ends say of a state as it is sent: SHA-256 of its image, then of its ids as 32-bit little-endian words.
// A delta's is of its base's hash, its own image and its ids, so neither end reads the whole state for it.
Sha256::Digest dsv41_handoff_state_hash(const Dsv41HandoffRecord &record, const uint8_t *bytes, uint64_t size,
                                        const int32_t *ids) {
    Sha256 sha;
    if (record.cached != 0u) {
        sha.add(record.base_hash, sizeof(record.base_hash));
    }
    sha.add(bytes, size);
    sha.add(ids, size_t(record.positions) * sizeof(int32_t));
    return sha.finish();
}

// A state's image as a delta onto `base`, the state its receiver's room keeps, whose first `cached` positions are
// the state's: the lists past those positions, the rings, pairs and tail rows whole, under the hash the receiver
// said of the base. Throws std::invalid_argument unless `cached` is whole dsv41_kept_align within the base's
// positions and both states hold those positions' ids, entries and index keys alike.
Dsv41StateImage dsv41_handoff_delta_image(const Dsv41StateImage &whole, const Dsv41StateImage &base, uint32_t cached) {
    const Dsv41HandoffShape shape = dsv41_handoff_state_shape();
    const Dsv41StateMap all = dsv41_handoff_state_map(whole.record, shape),
                        held = dsv41_handoff_state_map(base.record, shape);
    Dsv41StateImage image{whole.record, {}, whole.ids};
    Dsv41HandoffRecord &record = image.record;
    record.cached = cached;
    const std::string named = "dsv41 handoff: a delta of a state of " + std::to_string(record.positions) +
                              " ids onto " + std::to_string(cached) + " positions of one of " +
                              std::to_string(base.record.positions) + ": ";
    if (cached == 0u || cached % dsv41_kept_align != 0u || cached >= base.record.positions ||
        record.positions < base.record.positions ||
        !std::equal(base.ids.begin(), base.ids.begin() + cached, whole.ids.begin())) {
        throw std::invalid_argument(named + "the held positions are whole " + std::to_string(dsv41_kept_align) +
                                    "s of the base's, whose ids the state's begin with, and the state ends no earlier "
                                    "than its base");
    }
    const Sha256::Digest hash =
        dsv41_handoff_state_hash(base.record, base.bytes.data(), base.bytes.size(), base.ids.data());
    std::copy(hash.begin(), hash.end(), record.base_hash);
    for (uint32_t source = 0; source < shape.sources; ++source) {
        const uint64_t entries = dsv41_handoff_held_entries(record, shape, source);
        const uint64_t kv = entries * TT_DSV41_KV_ENTRY_BYTES, keys = entries * dsv41_state_key_bytes;
        if (std::memcmp(&whole.bytes[all.kv[source]], &base.bytes[held.kv[source]], kv) != 0 ||
            std::memcmp(&whole.bytes[all.index[source][0]], &base.bytes[held.index[source][0]], keys) != 0) {
            throw std::invalid_argument(named + "source " + std::to_string(source) + "'s first " +
                                        std::to_string(entries) + " entries or their index keys are not the base's");
        }
        const uint64_t sent = record.kv_bytes[source] / TT_DSV41_KV_ENTRY_BYTES - entries;
        record.kv_bytes[source] = sent * TT_DSV41_KV_ENTRY_BYTES;
        dsv41_handoff_cut_keys(record, shape, source, sent);
    }
    const std::string refusal = dsv41_handoff_state_refusal(record, shape);
    if (!refusal.empty()) {
        throw std::invalid_argument(named + refusal);
    }
    const auto put = [&](uint64_t at, uint64_t size) {
        image.bytes.insert(image.bytes.end(), whole.bytes.begin() + ptrdiff_t(at),
                           whole.bytes.begin() + ptrdiff_t(at + size));
    };
    for (uint32_t source = 0; source < shape.sources; ++source) {
        put(all.kv[source] + whole.record.kv_bytes[source] - record.kv_bytes[source], record.kv_bytes[source]);
    }
    for (uint32_t source = 0; source < shape.sources; ++source) {
        const uint64_t keys = dsv41_handoff_held_entries(record, shape, source) * dsv41_state_key_bytes;
        put(all.index[source][0] + keys,
            whole.record.kv_bytes[source] / TT_DSV41_KV_ENTRY_BYTES * dsv41_state_key_bytes - keys);
    }
    put(all.rings, all.bytes - all.rings);
    return image;
}

// Whether a state that brings `tail_rows` tail rows may end on an image's word, its step's token: the first of
// them is that word's row. The others are the rows of the image words of the tail its prompt forces.
constexpr bool dsv41_handoff_tail_word(uint32_t tail_rows) {
    return tail_rows != 0u;
}

// What the rooms' holder takes no state for, past the image's own rules: why seat `seat` does not take a state of
// `positions` ids as the seats stand, by name and with counts alone; empty where it does. Asked at a state's offer,
// before a byte of the state is taken, and where a state takes a seat, on a receiver's thread or a give-back's.
using Dsv41RoomRule = std::function<std::string(size_t seat, uint32_t positions)>;

// What the rooms' holder does with an offer under the nonce of a room whose state seat `seat` reads: true once it
// has given that state back (give_back(seat), inside the call), so the offer takes the room; false where the state
// stays and the offer is refused as held. Asked at the offer, on the receiver's thread.
using Dsv41RoomOffer = std::function<bool(size_t seat)>;

// Rooms a receiver lays states into: host memory taken once, a room a state. A state names its room by its
// hand-off's nonce: the room that expects the nonce takes the state and no other, and a nonce no room expects is
// refused. A state attached is read at a seat, of which the rooms' holder has `seats`, a free one whose rule takes
// it: the seat whose holder keeps what it laid of the room's session, else its room's own (room r's seat r), else
// the one a state left longest ago. With none it waits in its room, and a seat given back takes the oldest waiting
// state its rule takes, inside the call. So a room is a session's, not a seat's: the rooms past the seats hold the
// states of sessions that are not being read, and as many states as there are rooms arrive ahead of a free seat. A
// seat's state stays until the seat is given back, which leaves its room free for the next state offered under its
// nonce: until a front claims a room under a nonce of its own for each state, a sender that offers a served state
// again behind that is taken as the next. A state that left its seat is kept whole in its room: a delta offered
// under the nonce (a record with `cached` positions) goes onto it where it is the delta's base, spliced in the room
// to the whole state's image, and a whole state offered under the nonce wipes it first. An offer under the nonce of a
// room whose state is read at a seat asks the holder (Dsv41RoomOffer), which may give the seat back for it; one under
// the nonce of a room whose state waits takes that state's place. A room knows the seat whose holder keeps what it
// laid of the room's session (laid(), until gone() or a whole state under the nonce): a state that takes that seat
// again says the positions it holds alike with the state laid there, by deltas alone since (kept()), whatever
// other rooms' states were read at the seat between. What the holder still has of them is the holder's to say.
// The target's calls and settle() come from the
// receivers' threads, a connection each: which room and seat a state takes and a room's freedom are under the rooms'
// lock, and a state's bytes are laid, and a room is wiped, with none, by the one thread the room is then. held(), ids()
// and state() come from any thread, by seat, and they read a room only once a seat reads it; give_back() from a thread
// whose caller keeps every reader of that seat off it for the call. The holder's rule is asked under the lock and its
// offer with none: the offer calls give_back.
class Dsv41StateRooms final : public Dsv41HandoffTarget {
  public:
    // `expected`: a room's nonce each, the first `seats` the seats' own rooms'. `images`: whether a state's ids may
    // hold an image's word (attach). `log_fd`: a line a state attached or
    // refused, with counts, a nonce and a hash, no id and no byte of a state; -1: none.
    Dsv41StateRooms(const std::vector<uint64_t> &expected, size_t seats, const Dsv41HandoffLimits &limits,
                    Dsv41RoomRule rule, Dsv41RoomOffer offered, bool images, int log_fd)
        : shape_(dsv41_handoff_state_shape()), rule_(std::move(rule)), offered_(std::move(offered)), images_(images),
          log_fd_(log_fd), rooms_(expected.size()), seats_(seats) {
        if (seats == 0 || seats > expected.size() ||
            std::set<uint64_t>(expected.begin(), expected.end()).size() != expected.size()) {
            throw std::invalid_argument("dsv41 handoff: " + std::to_string(expected.size()) + " rooms for " +
                                        std::to_string(seats) +
                                        " seats: a seat at least, a room a seat at least, a nonce a room");
        }
        if (archive_limit_) archive_.reserve(archive_count);
        for (size_t room = 0; room < rooms_.size(); ++room) {
            rooms_[room].expects = expected[room];
            rooms_[room].bytes.resize(limits.state_bytes);
            rooms_[room].ids.reserve(limits.positions);
        }
    }
    // The rooms of a holder with a seat a room that gives no seat up at an offer.
    Dsv41StateRooms(const std::vector<uint64_t> &expected, const Dsv41HandoffLimits &limits, Dsv41RoomRule rule,
                    bool images, int log_fd)
        : Dsv41StateRooms(
              expected, expected.size(), limits, std::move(rule), [](size_t) { return false; }, images, log_fd) {}

    Dsv41HandoffError reserve(uint64_t nonce, const Dsv41HandoffRecord &record, uint32_t &handle) override {
        const std::string named = "a state offered under nonce " + std::to_string(nonce);
        const auto expecting =
            std::find_if(rooms_.begin(), rooms_.end(), [&](const Room &room) { return room.expects == nonce; });
        if (expecting == rooms_.end()) {
            say(named + " refused: no room expects it");
            return Dsv41HandoffError::no_room;
        }
        const auto began = std::chrono::steady_clock::now();
        const bool delta = record.cached != 0u;
        std::unique_lock<std::mutex> lock(mutex_);
        if (!vacated(lock, *expecting, !delta)) {
            return Dsv41HandoffError::nonce_held;
        }
        std::string refusal = dsv41_handoff_state_refusal(record, shape_);
        if (refusal.empty()) {
            refusal = seatless(size_t(expecting - rooms_.begin()), record.positions);
        }
        if (!refusal.empty()) {
            say(named + " refused: " + refusal);
            return Dsv41HandoffError::no_room;
        }
        Room *base = &*expecting;
        std::string unheld = delta ? unkept(*base, record) : "";
        // An authenticated, tenant-bound transfer may fork any complete host image at this receiver.
        if (!unheld.empty() && std::getenv("TT_LAB_ROOM_BASES") &&
            std::any_of(std::begin(record.key.bytes), std::end(record.key.bytes), [](auto b) { return b != 0; })) {
            for (Room &candidate : rooms_) {
                if (&candidate != &*expecting && (candidate.kept || candidate.attached) && !candidate.made &&
                    same_base(candidate, record)) {
                    base = &candidate;
                    unheld.clear();
                    break;
                }
            }
            if (!unheld.empty()) {
                for (const auto &saved : archive_) {
                    if (!same_base(*saved, record)) continue;
                    base = saved.get();
                    unheld.clear();
                    break;
                }
            }
        }
        if (!unheld.empty()) {
            say(named + " refused: a delta onto " + std::to_string(record.cached) + " positions, and " + unheld);
            return Dsv41HandoffError::prefix_not_held;
        }
        const Dsv41HandoffRecord whole = delta ? dsv41_handoff_whole_record(record, shape_) : record;
        const Dsv41StateMap map = dsv41_handoff_state_map(whole, shape_);
        if (map.bytes > expecting->bytes.size() || record.positions > expecting->ids.capacity()) {
            say(named + " refused: its " + std::to_string(record.positions) + " ids and " + std::to_string(map.bytes) +
                " B are over its room's");
            return Dsv41HandoffError::no_room;
        }
        const bool fork = base != &*expecting;
        const size_t old_bytes = expecting->kept ? expecting->map.bytes : 0u;
        if (fork) ++base->readers;
        expecting->taken = true;
        expecting->kept = false;
        expecting->floor = std::min(expecting->floor, delta ? record.cached : 0u);
        expecting->stood = delta && !fork ? expecting->stood : -1;
        if (fork) expecting->floor = 0u;
        lock.unlock();
        Room &room = *expecting;
        room.began = began;
        room.sha = Sha256();
        if (delta) {
            room.sha.add(record.base_hash, sizeof(record.base_hash));
        }
        const auto splicing = std::chrono::steady_clock::now();
        // No room lock is held over the copy. The source's seat may continue consuming it.
        struct Unpin {
            Dsv41StateRooms &owner;
            Room *room;
            ~Unpin() {
                if (room) {
                    const std::lock_guard guard(owner.mutex_);
                    --room->readers;
                    owner.wiped_.notify_all();
                }
            }
        } unpin{*this, fork ? base : nullptr};
        // A delta can displace a different tenant or a branch at the same nonce.
        if (old_bytes) remember(room);
        if (fork) {
            if (old_bytes > map.bytes) std::fill(room.bytes.begin() + map.bytes, room.bytes.begin() + old_bytes, 0);
            if (room.ids.size() > record.cached)
                std::fill(room.ids.begin() + record.cached, room.ids.end(), 0);
            room.ids.assign(base->ids.begin(), base->ids.begin() + record.cached);
        }
        room.lay = delta ? spliced(room, *base, record, map) : map;
        room.spliced_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - splicing).count();
        room.sent = dsv41_handoff_state_map(record, shape_).bytes;
        room.record = whole;
        room.map = map;
        room.made = false;
        handle = uint32_t(expecting - rooms_.begin());
        return Dsv41HandoffError::none;
    }

    void lay(uint32_t handle, const Dsv41HandoffPart &part, const unsigned char *bytes) override {
        Room &room = rooms_.at(handle);
        const uint64_t at = dsv41_handoff_part_at(room.lay, shape_, part);
        if (at + part.bytes > room.map.bytes) {
            throw std::runtime_error("dsv41 handoff: a part past its state's image");
        }
        std::memcpy(room.bytes.data() + at, bytes, part.bytes);
        room.sha.add(bytes, part.bytes);
    }

    // A state with an id that is none of the vocabulary's is not attached: a lay reads its user's last ids as tokens
    // (its row's embedding, its lookups' history). The receiver abandons the room and tells its sender an attach's
    // refusal. Rooms that take images take an image's word (dsv41_image_wire.h) at a position the state holds: the
    // state's lists hold its row and a lay reads its history as the pad token (dsv41_step_history). The step's
    // token, the state's last id, is a token, or an image's word where the state brings tail rows: the first of them
    // is its row (dsv41_handoff_tail_word). Rooms that take no images take no tail row.
    // A delta's first `cached` ids are held to those its room keeps: a room that kept other ids refuses the delta,
    // and the receiver abandons the room.
    Dsv41HandoffError attach(uint32_t handle, const Dsv41HandoffRecord &record, const int32_t *ids) override {
        Room &room = rooms_.at(handle);
        const std::string named = "a state offered under nonce " + std::to_string(room.expects);
        const int32_t *end = ids + record.positions;
        const int32_t *stray = std::find_if(ids, end, [&](const int32_t &id) {
            const bool held_word = images_ && dsv41_image_word_is(id) &&
                                   (&id + 1 != end || dsv41_handoff_tail_word(record.tail_rows));
            return uint32_t(id) >= TT_DSV41_VOCAB && !held_word;
        });
        if (stray != end) {
            say(named + " refused: its id " + std::to_string(stray - ids) + " of " + std::to_string(record.positions) +
                " is none of the vocabulary's " + std::to_string(TT_DSV41_VOCAB) +
                (images_ ? " and no image's word of a position it holds or a tail row is of" : ""));
            return Dsv41HandoffError::not_attached;
        }
        if (record.tail_rows != 0u && !images_) {
            say(named + " refused: it brings " + std::to_string(record.tail_rows) +
                " tail rows, and the rooms take no image");
            return Dsv41HandoffError::not_attached;
        }
        if (!std::equal(ids, ids + record.cached, room.ids.begin())) {
            say(named + " refused: its first " + std::to_string(record.cached) + " ids are not those its room keeps");
            return Dsv41HandoffError::prefix_not_held;
        }
        room.ids.assign(ids, end);
        room.sha.add(ids, size_t(record.positions) * sizeof(int32_t));
        room.hash = room.sha.finish();
        char times[96];
        std::snprintf(times, sizeof(times), ", %.2f ms from its offer, %.2f of them its room's splice",
                      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - room.began).count(),
                      room.spliced_ms);
        const std::lock_guard<std::mutex> lock(mutex_);
        room.attached = true;
        room.order = ++attached_;
        seat_waiting();
        say("a state attached in room " + std::to_string(handle) + " under nonce " + std::to_string(room.expects) +
            ": " + std::to_string(record.positions) + " ids and " + std::to_string(room.map.bytes) +
            " B of parts, sha256 " + Sha256::hex(room.hash) +
            (room.seat < 0 ? ", waiting for a seat with " + std::to_string(waiting() - 1u) + " more"
                           : ", read at seat " + std::to_string(room.seat)) +
            "; " + std::to_string(record.cached) + " of its ids kept with their lists and " +
            std::to_string(room.sent) + " B of its parts sent" + times);
        return Dsv41HandoffError::none;
    }

    // A state in flight leaves its room, a delta's with the state it was spliced onto: all of it is wiped.
    void abandon(uint32_t handle) override {
        Room &room = rooms_.at(handle);
        std::fill_n(room.bytes.begin(), room.map.bytes, uint8_t(0));
        std::fill(room.ids.begin(), room.ids.end(), 0);
        room.ids.clear();
        const std::lock_guard<std::mutex> lock(mutex_);
        room.taken = false;
        room.stood = -1;
    }

    // The sender's use of the nonce's room has ended: its state leaves its seat as for an offer under the nonce
    // (vacated), and the room is free once no seat reads it and none waits in it. A state it keeps stays.
    Dsv41HandoffError release(uint64_t nonce) override {
        const auto expecting =
            std::find_if(rooms_.begin(), rooms_.end(), [&](const Room &room) { return room.expects == nonce; });
        if (expecting == rooms_.end()) {
            return Dsv41HandoffError::no_room;
        }
        std::unique_lock<std::mutex> lock(mutex_);
        return vacated(lock, *expecting, false) ? Dsv41HandoffError::none : Dsv41HandoffError::nonce_held;
    }

    // A turn's state made under `nonce`, no sender's: the `count` ids are its positions' tokens, the last the
    // state's step's, and no byte arrives for it: its image is all zeros and its seat reads it as one that stands
    // on its chip (dsv41_handoff_made_state). Made where the
    // room is free or keeps a state, which is dropped as a whole state's offer drops it, and read at a seat before
    // the call returns. The room's holder is not asked to vacate (its caller holds the holder's lock): a room whose
    // state is at a seat, waits for one or is in flight refuses. Returns why not; empty once it is attached.
    std::string make(uint64_t nonce, const int32_t *ids, uint32_t count) {
        const auto expecting =
            std::find_if(rooms_.begin(), rooms_.end(), [&](const Room &room) { return room.expects == nonce; });
        if (expecting == rooms_.end()) {
            return "no room expects nonce " + std::to_string(nonce);
        }
        Dsv41HandoffRecord record{};
        record.positions = count;
        record.ring_layers = shape_.layers;
        record.ring_lay = Dsv41HandoffRingLay::decode;
        const Dsv41StateMap map = dsv41_handoff_state_map(record, shape_);
        Room &room = *expecting;
        std::unique_lock<std::mutex> lock(mutex_);
        wiped_.wait(lock, [&] { return room.readers == 0u; });
        const auto held = [&] { return room.attached || (room.taken && !room.kept); };
        if (held()) {
            return "its room's state is at a seat, waits for one or is in flight";
        }
        const bool tokens = std::all_of(ids, ids + count, [](int32_t id) { return uint32_t(id) < TT_DSV41_VOCAB; });
        if (count == 0u || !tokens || map.bytes > room.bytes.size() || count > room.ids.capacity()) {
            return "its " + std::to_string(count) + " ids, one of them no token of the vocabulary's, or a state's " +
                   std::to_string(map.bytes) + " B are none its room holds";
        }
        room.given = room.given || room.kept;
        room.kept = false;
        room.stood = -1;
        wipe(lock, room);
        if (held()) {
            return "its room took a state while it was wiped";
        }
        room.began = std::chrono::steady_clock::now();
        room.record = record;
        room.map = room.lay = map;
        room.sent = 0;
        room.spliced_ms = 0.0;
        room.floor = 0u;
        room.ids.assign(ids, ids + count);
        room.sha = Sha256();
        room.sha.add(room.ids.data(), count * sizeof(int32_t));
        room.hash = room.sha.finish();
        room.taken = room.attached = room.made = true;
        room.order = ++attached_;
        seat_waiting();
        if (room.seat < 0) {
            room.taken = room.attached = room.made = false;
            room.ids.clear();
            return "no seat is free for its state";
        }
        say("a turn's state made in room " + std::to_string(&room - rooms_.data()) + " under nonce " +
            std::to_string(nonce) + ": " + std::to_string(count) + " ids and no part, read at seat " +
            std::to_string(room.seat));
        return "";
    }

    // A seat's state leaves it: no reader sees it from here, its room keeps it for a delta under its nonce, and the
    // seat takes the oldest waiting state its rule takes before the call returns. A seat that reads none is left as
    // it is.
    void give_back(size_t seat) {
        const std::lock_guard<std::mutex> lock(mutex_);
        const int32_t room = seats_.at(seat).room;
        if (room < 0) {
            return;
        }
        seats_[seat].room = -1;
        seats_[seat].left_order = ++left_;
        leave(rooms_[size_t(room)]);
        say("room " + std::to_string(room) + " left by seat " + std::to_string(seat) + ": its state of " +
            std::to_string(rooms_[size_t(room)].record.positions) + " ids kept for a delta under nonce " +
            std::to_string(rooms_[size_t(room)].expects));
        seat_waiting();
    }

    // Each room a state left wiped and free for the next state under its nonce, with a line of the wipe's bytes and
    // time.
    void settle() {
        std::unique_lock<std::mutex> lock(mutex_);
        for (Room &room : rooms_) {
            wipe(lock, room);
        }
    }
    // Whether no wipe of the room is owed.
    bool settled(size_t room) const {
        const std::lock_guard<std::mutex> lock(mutex_);
        return !rooms_.at(room).given;
    }
    // Whether a state of these ids whole waits in a room for a seat: the room of `named`'s nonce where it names one.
    bool waits(const int32_t *ids, size_t count, const Dsv41Room &named, size_t max_tail = 0) const {
        const std::lock_guard<std::mutex> lock(mutex_);
        return std::any_of(rooms_.begin(), rooms_.end(), [&](const Room &room) {
            return room.attached && room.seat < 0 && (!named.named || room.expects == named.nonce) &&
                   !room.ids.empty() && room.ids.size() <= count && count - room.ids.size() <= max_tail &&
                   std::equal(room.ids.begin(), room.ids.end(), ids);
        });
    }

    size_t seats() const {
        return seats_.size();
    }
    bool held(size_t seat) const {
        return seats_.at(seat).room >= 0;
    }
    // Which of the seat's states it reads, counted from 1 in their order; 0 of a seat that reads none. A reader
    // tells the state it read before from the next one at the same seat without reading either.
    uint64_t arrival(size_t seat) const {
        return held(seat) ? seats_[seat].arrivals.load() : 0u;
    }
    // Of the state the seat reads, the positions whose lists the state its holder last laid of the room's session
    // at this seat holds alike: this one came onto that one by deltas alone. 0 where the holder laid none of the
    // session here, behind gone() or a whole state under the nonce, and of a seat that reads none.
    uint32_t kept(size_t seat) const {
        return held(seat) ? seats_[seat].kept.load() : 0u;
    }
    // The seat's holder has laid the state the seat reads: what it keeps of the room's session is this state's,
    // whole, at this seat. The holder's call, from its lay, which reads the seat.
    void laid(size_t seat) {
        const std::lock_guard<std::mutex> lock(mutex_);
        const int32_t room = seats_.at(seat).room;
        if (room < 0) {
            return;
        }
        rooms_[size_t(room)].stood = int32_t(seat);
        rooms_[size_t(room)].floor = rooms_[size_t(room)].record.positions;
    }
    // `seat`'s holder keeps nothing of the room's session any more: its pages went to another's.
    void gone(size_t room, size_t seat) {
        const std::lock_guard<std::mutex> lock(mutex_);
        Room &at = rooms_.at(room);
        at.stood = at.stood == int32_t(seat) ? -1 : at.stood;
    }
    // Whether `seat`'s holder keeps what it laid of the room's session, by the room's word (laid(), gone()): the
    // room holds that state or one that came onto it by deltas, which may return there. A delta in flight lets it
    // stand.
    bool keeps(size_t room, size_t seat) const {
        const std::lock_guard<std::mutex> lock(mutex_);
        return rooms_.at(room).stood == int32_t(seat);
    }
    // Whether `seat`'s holder keeps a session of any room (keeps): pages of the seat's chip are that session's.
    bool stood(size_t seat) const {
        const std::lock_guard<std::mutex> lock(mutex_);
        return std::any_of(rooms_.begin(), rooms_.end(), [&](const Room &room) { return room.stood == int32_t(seat); });
    }
    // The room whose state the seat reads, a session's; -1 of a seat that reads none.
    int32_t room(size_t seat) const {
        return seats_.at(seat).room;
    }
    // Whether the seat reads a state that arrived under `nonce`: its room's.
    bool under(size_t seat, uint64_t nonce) const {
        const int32_t room = seats_.at(seat).room;
        return room >= 0 && rooms_[size_t(room)].expects == nonce;
    }
    // A seat's state's tail rows (Dsv41HandoffRecord tail_rows); 0 of a seat that reads none.
    uint32_t tail_rows(size_t seat) const {
        const int32_t room = seats_.at(seat).room;
        return room < 0 ? 0u : rooms_[size_t(room)].record.tail_rows;
    }
    // A seat's state's ids; of a seat that reads none, no id.
    const std::vector<int32_t> &ids(size_t seat) const {
        static const std::vector<int32_t> none;
        const int32_t room = seats_.at(seat).room;
        return room < 0 ? none : rooms_[size_t(room)].ids;
    }
    // What its attach said of the seat's state (dsv41_handoff_state_hash).
    Sha256::Digest hash(size_t seat) const {
        return rooms_.at(size_t(seats_.at(seat).room.load())).hash;
    }
    // A seat's state; none of a seat that reads none. Read onto `base`, a state that holds its first `kept`
    // positions' lists alike (dsv41_handoff_image_state): the state the seat read before it, for kept() positions.
    std::optional<Dsv41UserState> state(size_t seat, uint32_t kept, Dsv41UserState base) const {
        const int32_t room = seats_.at(seat).room;
        if (room < 0) {
            return std::nullopt;
        }
        const Room &at = rooms_[size_t(room)];
        if (at.made) {
            return dsv41_handoff_made_state(at.ids.data(), at.record.positions);
        }
        return dsv41_handoff_image_state(at.record, at.bytes.data(), at.ids.data(), kept, std::move(base));
    }
    std::optional<Dsv41UserState> state(size_t seat) const {
        return state(seat, 0u, {});
    }

  private:
    // But for its bytes and ids, which are its connection's, its wipe's or its seat's readers', a room is read and
    // written under the lock.
    struct Room {
        std::vector<uint8_t> bytes;
        std::vector<int32_t> ids;
        // Of the whole state it holds or takes, and that state's image.
        Dsv41HandoffRecord record{};
        Dsv41StateMap map{};
        // A state in flight: where its lists' parts are laid, a delta's each behind what the room keeps of the list;
        // its parts' bytes as sent; the SHA-256 of what has arrived; its offer's time and its splice's.
        Dsv41StateMap lay{};
        uint64_t sent = 0;
        Sha256 sha;
        std::chrono::steady_clock::time_point began{};
        double spliced_ms = 0.0;
        // What its attach said of the state it holds: a delta's base by this.
        Sha256::Digest hash{};
        uint64_t expects = 0;
        // A connection's, then its state's, until it is wiped.
        bool taken = false;
        // Its state left its seat and stays whole, the base of a delta offered under the nonce.
        bool kept = false;
        // The seat whose holder keeps what it laid of the room's session (laid()), and the positions the state the
        // room holds or takes holds alike with the state laid there, every delta since counted; -1: none does, or
        // that state is gone.
        int32_t stood = -1;
        uint32_t floor = 0;
        // Its state is a turn's (make): no part arrived for it.
        bool made = false;
        // It holds a state whole, the `order`th attached, read at `seat` or (-1) waiting for one.
        bool attached = false;
        uint64_t order = 0;
        int32_t seat = -1;
        // Its state left it and it is not wiped yet; a thread is at the wipe.
        bool given = false;
        bool wiping = false;
        uint32_t readers = 0; // Other rooms copying this complete host image.
    };
    // Only the lists before map.rings and the IDs are available as a source.
    // Never use a snapshot for a seat, an in-place splice or a device shortcut.
    struct Snapshot final : Room {
        ~Snapshot() {
            if (!bytes.empty()) explicit_bzero(bytes.data(), bytes.size());
            if (!ids.empty()) explicit_bzero(ids.data(), ids.size() * sizeof(int32_t));
        }
    };
    static size_t archive_limit() {
        const char *s = std::getenv("TT_LAB_ROOM_ARCHIVE_MIB");
        if (!s || !std::getenv("TT_LAB_ROOM_BASES")) return 0;
        const char *end = s + std::strlen(s);
        size_t n = 0;
        const auto parsed = std::from_chars(s, end, n);
        if (parsed.ec != std::errc{} || parsed.ptr != end || n > 16384) return 0;
        return n << 20;
    }
    static size_t charge(const Room &room) {
        return sizeof(Snapshot) + room.map.rings + room.ids.size() * sizeof(int32_t);
    }
    // The caller owns an unpublished room, either wiping or splicing it.
    // Count pending copies and retired snapshots until their memory is freed.
    // The room mutex protects the index and reader pins, never a bulk copy or wipe.
    void remember(const Room &room) {
        if (!archive_limit_ || room.made || room.record.tail_rows || room.ids.size() <= dsv41_kept_align ||
            charge(room) > archive_limit_ || room.map.rings > room.bytes.size() ||
            std::none_of(std::begin(room.record.key.bytes), std::end(room.record.key.bytes),
                         [](auto b) { return b != 0; }) ||
            std::any_of(room.ids.begin(), room.ids.end(), dsv41_image_word_is)) return;
        const size_t needed = charge(room);
        std::unique_lock lock(mutex_);
        while (archive_live_ >= archive_count || archive_used_ > archive_limit_ - needed) {
            const auto at = std::find_if(archive_.begin(), archive_.end(),
                                         [](const auto &item) { return !item->readers; });
            if (at == archive_.end()) return;
            auto victim = std::move(*at);
            archive_.erase(at);
            const size_t cost = charge(*victim);
            lock.unlock();
            victim.reset();
            lock.lock();
            --archive_live_;
            archive_used_ -= cost;
        }
        ++archive_live_;
        archive_used_ += needed;
        lock.unlock();
        try {
            auto saved = std::make_unique<Snapshot>();
            saved->record = room.record;
            saved->map = room.map;
            saved->hash = room.hash;
            saved->bytes.assign(room.bytes.begin(), room.bytes.begin() + room.map.rings);
            saved->ids = room.ids;
            lock.lock();
            archive_.push_back(std::move(saved)); // Capacity reserved up front.
        } catch (const std::bad_alloc &) {
            if (!lock.owns_lock()) lock.lock();
            --archive_live_;
            archive_used_ -= needed;
        }
    }

    struct Seat {
        std::atomic<int32_t> room{-1};
        // The states read here so far.
        std::atomic<uint64_t> arrivals{0};
        // Of the state it reads, the positions kept of the one it read before (kept()).
        std::atomic<uint32_t> kept{0};
        // Its holder is asked an offer for its room: it takes no state. Under the lock.
        bool offered = false;
        // Which of the seats' leavings its last was, 0 of a seat no state has left. Under the lock.
        uint64_t left_order = 0;
    };

    // Whether the room holds no state once what may leave it has, for an offer under its nonce or its sender's
    // release. A state its seat's holder gives back for the asking leaves its room: the seat takes no other state
    // while the holder is asked, so what it gives back is this room's. A state that waits for a seat is its
    // sender's to offer again and leaves too. One in flight, or that its holder keeps, stays. A state the room keeps
    // past its seat is wiped with `drop`, a whole state's offer, and stays for a delta's or a release. With the lock
    // held, let go while the holder is asked and for the wipe.
    bool vacated(std::unique_lock<std::mutex> &lock, Room &room, bool drop) {
        wiped_.wait(lock, [&] { return room.readers == 0u; });
        const int32_t seat = room.seat;
        if (seat >= 0) {
            seats_[size_t(seat)].offered = true;
            lock.unlock();
            (void)offered_(size_t(seat));
            lock.lock();
            seats_[size_t(seat)].offered = false;
            seat_waiting();
            wiped_.wait(lock, [&] { return room.readers == 0u; });
        }
        if (room.attached && room.seat < 0) {
            leave(room);
        }
        if (drop && room.kept) {
            room.kept = false;
            room.given = true;
            room.stood = -1;
        }
        wipe(lock, room);
        return !room.taken || room.kept;
    }

    // The room's state leaves its seat, or its wait for one, and is kept. With the lock held.
    static void leave(Room &room) {
        room.attached = false;
        room.seat = -1;
        room.kept = true;
    }

    // Why the room does not hold the state a delta's record goes onto; empty where it does: a state kept whole
    // past its seat, under the record's key, with the hash its attach said, of the positions the record holds to
    // and ending no later than the delta's state. With the lock held.
    static bool same_base(const Room &room, const Dsv41HandoffRecord &record) {
        return std::equal(room.hash.begin(), room.hash.end(), record.base_hash) &&
               std::memcmp(room.record.key.bytes, record.key.bytes, sizeof(record.key.bytes)) == 0 &&
               record.cached < room.record.positions && room.record.positions <= record.positions;
    }
    std::string unkept(const Room &room, const Dsv41HandoffRecord &record) const {
        if (!room.kept) {
            return "its room keeps no state";
        }
        if (!std::equal(room.hash.begin(), room.hash.end(), record.base_hash) ||
            std::memcmp(room.record.key.bytes, record.key.bytes, sizeof(record.key.bytes)) != 0) {
            return "its room keeps the state of sha256 " + Sha256::hex(room.hash) +
                   ", not its base or under another key";
        }
        if (record.cached >= room.record.positions || record.positions < room.record.positions) {
            return "its room keeps a state of " + std::to_string(room.record.positions) +
                   " ids, fewer positions than it holds to or more ids than its " + std::to_string(record.positions);
        }
        return "";
    }

    // A delta's room made the whole state's image: of each list the bytes the room keeps moved to where `map`, the
    // whole state's, has the list, the last list first since each lies no earlier than before. Returns where the
    // delta's parts are laid, each list's behind what is kept of it. By the thread the room is, with no lock.
    Dsv41StateMap spliced(Room &room, const Room &base, const Dsv41HandoffRecord &delta, const Dsv41StateMap &map) const {
        const Dsv41StateMap sent = dsv41_handoff_state_map(delta, shape_);
        Dsv41StateMap lay = map;
        uint8_t *bytes = room.bytes.data();
        for (uint32_t source = shape_.sources; source-- > 0u;) {
            const uint64_t keys = dsv41_handoff_held_entries(delta, shape_, source) * dsv41_state_key_bytes;
            std::memmove(bytes + map.index[source][0], base.bytes.data() + base.map.index[source][0], keys);
            for (uint32_t shard = 0; shard < shape_.shards; ++shard) {
                lay.index[source][shard] =
                    map.index[source][0] + keys + sent.index[source][shard] - sent.index[source][0];
            }
        }
        for (uint32_t source = shape_.sources; source-- > 0u;) {
            const uint64_t entries = dsv41_handoff_held_entries(delta, shape_, source) * TT_DSV41_KV_ENTRY_BYTES;
            std::memmove(bytes + map.kv[source], base.bytes.data() + base.map.kv[source], entries);
            lay.kv[source] = map.kv[source] + entries;
        }
        return lay;
    }

    // The states that wait for a seat. With the lock held.
    size_t waiting() const {
        return size_t(std::count_if(rooms_.begin(), rooms_.end(),
                                    [](const Room &room) { return room.attached && room.seat < 0; }));
    }

    // Why no seat takes a state of `positions` ids as the seats stand, a seat that reads a state among them: the
    // rule's word of the room's own seat, or of the first where it has none. Empty where one does. With the lock
    // held.
    std::string seatless(size_t room, uint32_t positions) const {
        for (size_t seat = 0; seat < seats_.size(); ++seat) {
            if (rule_(seat, positions).empty()) {
                return "";
            }
        }
        return rule_(room < seats_.size() ? room : 0u, positions);
    }

    // The free seat that takes the room's waiting state, seats_.size() where none does: the seat whose holder keeps
    // what it laid of the room's session, else the room's own, else the one a state left longest ago. With the lock
    // held.
    size_t seat_for(const Room &room) const {
        const auto takes = [&](size_t seat) {
            return seat < seats_.size() && seats_[seat].room < 0 && !seats_[seat].offered &&
                   rule_(seat, room.record.positions).empty();
        };
        const size_t own = size_t(&room - rooms_.data());
        if (room.stood >= 0 && takes(size_t(room.stood))) {
            return size_t(room.stood);
        }
        if (takes(own)) {
            return own;
        }
        size_t oldest = seats_.size();
        for (size_t seat = 0; seat < seats_.size(); ++seat) {
            const bool older = oldest == seats_.size() || seats_[seat].left_order < seats_[oldest].left_order;
            oldest = takes(seat) && older ? seat : oldest;
        }
        return oldest;
    }

    // Each waiting state, the oldest first, to the free seat that takes it (seat_for); one no free seat takes waits
    // on. With the lock held.
    void seat_waiting() {
        for (uint64_t after = 0;;) {
            Room *oldest = nullptr;
            for (Room &room : rooms_) {
                const bool waits = room.attached && room.seat < 0 && room.order > after;
                oldest = waits && (!oldest || room.order < oldest->order) ? &room : oldest;
            }
            if (!oldest) {
                return;
            }
            after = oldest->order;
            const size_t seat = seat_for(*oldest);
            if (seat == seats_.size()) {
                continue;
            }
            seats_[seat].kept = oldest->stood == int32_t(seat) ? oldest->floor : 0u;
            oldest->seat = int32_t(seat);
            ++seats_[seat].arrivals;
            seats_[seat].room = int32_t(oldest - rooms_.data());
        }
    }

    // The room wiped where its state left it, by this thread with the lock let go for the wipe, and free for the
    // next state under its nonce; behind another thread's wipe of it, once that has ended. With the lock held.
    void wipe(std::unique_lock<std::mutex> &lock, Room &room) {
        wiped_.wait(lock, [&] { return !room.wiping; });
        if (!room.given) {
            return;
        }
        room.wiping = true;
        lock.unlock();
        remember(room);
        const auto began = std::chrono::steady_clock::now();
        std::fill_n(room.bytes.begin(), room.map.bytes, uint8_t(0));
        std::fill(room.ids.begin(), room.ids.end(), 0);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - began).count();
        char wiped[48];
        std::snprintf(wiped, sizeof(wiped), "%.2f", ms);
        say("room " + std::to_string(&room - rooms_.data()) + " given back: " + std::to_string(room.map.bytes) +
            " B and " + std::to_string(room.ids.size()) + " ids wiped in " + wiped +
            " ms, free for the next state under nonce " + std::to_string(room.expects));
        lock.lock();
        room.ids.clear();
        room.taken = false;
        room.given = false;
        room.wiping = false;
        wiped_.notify_all();
    }

    void say(const std::string &what) const {
        const std::string line = "dsv41-handoff: rooms: " + what + "\n";
        if (log_fd_ >= 0 && write(log_fd_, line.data(), line.size()) < 0) {
            return;
        }
    }

    const Dsv41HandoffShape shape_;
    const Dsv41RoomRule rule_;
    const Dsv41RoomOffer offered_;
    const bool images_;
    const int log_fd_;
    mutable std::mutex mutex_;
    std::condition_variable wiped_;
    static constexpr size_t archive_count = 4096;
    const size_t archive_limit_ = archive_limit();
    size_t archive_used_ = 0, archive_live_ = 0;
    std::vector<std::unique_ptr<Snapshot>> archive_;
    std::vector<Room> rooms_;
    std::vector<Seat> seats_;
    // The states attached so far, and the seats' leavings.
    uint64_t attached_ = 0, left_ = 0;
};

// The hand-off's limits from a file: a line a limit, NAME=VALUE, every one of them once and nothing else.
Dsv41HandoffLimits dsv41_handoff_limits_file(const std::string &path) {
    constexpr const char *names[] = {"states",   "positions",    "views_bytes", "state_bytes", "frame_bytes",
                                     "parts",    "credit_bytes", "connect_ms",  "hello_ms",    "grant_ms",
                                     "frame_ms", "ack_ms",       "idle_ms"};
    constexpr size_t first_ms = 7;
    std::ifstream file(path);
    if (!file) {
        throw std::invalid_argument("dsv41 handoff: the limits' file " + path + " cannot be read");
    }
    uint64_t values[std::size(names)] = {};
    bool given[std::size(names)] = {};
    std::string text;
    while (std::getline(file, text)) {
        const size_t cut = text.find('=');
        const std::string name = text.substr(0, cut), value = cut == std::string::npos ? "" : text.substr(cut + 1);
        const size_t at = size_t(std::find(std::begin(names), std::end(names), name) - std::begin(names));
        uint64_t number = 0;
        const auto parsed = std::from_chars(value.data(), value.data() + value.size(), number);
        const bool whole = !value.empty() && parsed.ec == std::errc() && parsed.ptr == value.data() + value.size();
        if (at == std::size(names) || given[at] || !whole || (at >= first_ms && number > UINT32_MAX)) {
            throw std::invalid_argument("dsv41 handoff: the limits' file " + path + ": the line `" + name +
                                        "` is no limit of the hand-off's as NAME=VALUE, or is its second");
        }
        values[at] = number;
        given[at] = true;
    }
    const bool *missing = std::find(std::begin(given), std::end(given), false);
    if (missing != std::end(given)) {
        throw std::invalid_argument("dsv41 handoff: the limits' file " + path + " does not set " +
                                    names[missing - std::begin(given)]);
    }
    return {size_t(values[0]),   size_t(values[1]),    size_t(values[2]),
            values[3],           size_t(values[4]),    size_t(values[5]),
            values[6],           uint32_t(values[7]),  uint32_t(values[8]),
            uint32_t(values[9]), uint32_t(values[10]), uint32_t(values[11]),
            uint32_t(values[12])};
}

// The shared secret's bytes, a file's whole.
std::vector<unsigned char> dsv41_handoff_secret_file(const std::string &path) {
    std::ifstream file(path, std::ios::binary);
    std::vector<unsigned char> secret((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    if (!file || secret.size() < 32u) {
        throw std::invalid_argument("dsv41 handoff: the secret's file " + path +
                                    " cannot be read or holds fewer than 32 bytes");
    }
    return secret;
}

// `address` as a socket's: 127.0.0.1:PORT and no other host, since nothing here encrypts a byte.
sockaddr_in dsv41_handoff_loopback(const std::string &address) {
    constexpr std::string_view host = "127.0.0.1:";
    const std::string port = address.substr(std::min(address.size(), host.size()));
    uint32_t number = 0;
    const auto parsed = std::from_chars(port.data(), port.data() + port.size(), number);
    if (address.compare(0, host.size(), host) != 0 || port.empty() || parsed.ec != std::errc() ||
        parsed.ptr != port.data() + port.size() || number > 65535u) {
        throw std::invalid_argument("dsv41 handoff: " + address + " is not 127.0.0.1:PORT: a state crosses on " +
                                    "loopback alone, between two hosts through a forwarded port");
    }
    sockaddr_in at{};
    at.sin_family = AF_INET;
    at.sin_port = htons(uint16_t(number));
    at.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    return at;
}

// The rules of either end for states of this device. `secret` outlives the end's constructor alone.
// The load's signature is a stand-in: the hash of a fixed tag, the same on both ends, until a state's sender is a
// Galaxy that holds a load to sign with.
Dsv41HandoffRules dsv41_handoff_state_rules(const Dsv41HandoffLimits &limits, const std::vector<unsigned char> &secret,
                                            int log_fd) {
    constexpr std::string_view tag = "dsv41 hand-off: a state for a decode load, no load's signature yet";
    Dsv41HandoffRules rules{limits, dsv41_handoff_state_shape(), {}, secret.data(), secret.size(), log_fd};
    Sha256 sha;
    sha.add(tag.data(), tag.size());
    const Sha256::Digest signature = sha.finish();
    std::copy(signature.begin(), signature.end(), rules.signature);
    return rules;
}

uint64_t dsv41_handoff_now_ns() {
    return uint64_t(
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
            .count());
}

// The connections that wait on a receiver's listener while it takes one: a sender opens a connection a state, so
// a few makers' at once.
constexpr int dsv41_handoff_backlog = 16;

// A socket that listens on `at`, and the port it got. Its accept does not wait: of the receivers that share it, the
// one that takes a connection leaves the others none.
int dsv41_handoff_listen(const sockaddr_in &at, uint16_t &port) {
    const int fd = socket(AF_INET, SOCK_STREAM | SOCK_NONBLOCK, 0), on = 1;
    sockaddr_in bound{};
    socklen_t size = sizeof(bound);
    if (fd < 0 || setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &on, sizeof(on)) != 0 ||
        bind(fd, (const sockaddr *)&at, sizeof(at)) != 0 || listen(fd, dsv41_handoff_backlog) != 0 ||
        getsockname(fd, (sockaddr *)&bound, &size) != 0) {
        const std::string why = std::strerror(errno);
        if (fd >= 0) {
            close(fd);
        }
        throw std::invalid_argument(
            "dsv41 handoff: no socket listens on 127.0.0.1:" + std::to_string(ntohs(at.sin_port)) + ": " + why);
    }
    port = ntohs(bound.sin_port);
    return fd;
}

// The listener's next connection through a receiver, from its accept to its close: `wait_ms` at most for a peer to
// connect, then the receiver opened and pumped until it closes or `quit` is set. One connection at a time a receiver;
// receivers that share a listener, a thread each, take a connection each.
void dsv41_handoff_receive(Dsv41HandoffReceiver &receiver, int listener, const std::atomic<bool> &quit, int wait_ms) {
    pollfd waiting = {listener, POLLIN, 0};
    if (poll(&waiting, 1, wait_ms) <= 0) {
        return;
    }
    const int fd = accept(listener, nullptr, nullptr);
    unsigned char challenge[32];
    if (fd < 0 || !dsv41_handoff_socket(fd) || !dsv41_handoff_challenge(challenge)) {
        if (fd >= 0) {
            close(fd);
        }
        return;
    }
    // The connection ends with this call, a target's throw included.
    struct Connection {
        Dsv41HandoffReceiver &end;
        int socket;
        ~Connection() {
            if (!end.closed()) {
                end.close(Dsv41HandoffError::peer_closed);
            }
            close(socket);
        }
    } connection{receiver, fd};
    receiver.open(dsv41_handoff_now_ns(), challenge);
    while (!quit && dsv41_handoff_pump(receiver, fd, wait_ms)) {
    }
}

// What a send came to: the receiver's word (none: attached) or the name the connection closed by, the frames and
// bytes of the state's parts with its ids, and the seconds from the connect to that word.
struct Dsv41StateSent {
    Dsv41HandoffError error;
    Dsv41HandoffSize size;
    double seconds;
};

// One state to the receiver that listens on `to`: a connection of its own, the state offered under `nonce`, which
// names it to the receiver (not 0), and the pump turned until its outcome. Throws where no connection is made.
Dsv41StateSent dsv41_handoff_send_state(const Dsv41StateImage &image, const Dsv41HandoffRules &rules,
                                        const sockaddr_in &to, uint64_t nonce,
                                        const std::vector<Dsv41HandoffSpan> &loan = {}) {
    Dsv41HandoffSender sender(rules);
    const auto packed = loan.empty() ? dsv41_handoff_state_units(image.record, rules.shape, image.bytes.data())
                                     : std::vector<Dsv41HandoffSpan>{};
    const auto &units = loan.empty() ? packed : loan;
    unsigned char challenge[32];
    const auto began = std::chrono::steady_clock::now();
    const int fd = dsv41_handoff_connect(to, rules.limits.connect_ms);
    if (fd < 0 || !dsv41_handoff_challenge(challenge)) {
        if (fd >= 0) {
            close(fd);
        }
        throw std::runtime_error("dsv41 handoff: no connection to 127.0.0.1:" + std::to_string(ntohs(to.sin_port)) +
                                 " within the limit connect_ms, or no bytes from the system's random source");
    }
    sender.open(dsv41_handoff_now_ns(), challenge);
    const Dsv41HandoffError offered =
        sender.offer(nonce, image.record, units.data(), units.size(), image.ids.data(), dsv41_handoff_now_ns());
    Dsv41HandoffOutcome outcome{0, offered};
    bool taken = offered != Dsv41HandoffError::none;
    while (!taken && dsv41_handoff_pump(sender, fd, 100)) {
        taken = sender.take(outcome);
    }
    taken = taken || sender.take(outcome);
    close(fd);
    if (!taken) {
        throw std::runtime_error("dsv41 handoff: the connection closed with no outcome of the state");
    }
    return {outcome.error, dsv41_handoff_size(image.record, rules.shape, uint32_t(rules.limits.frame_bytes)),
            std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count()};
}

// A made state of the device's shape at `before` positions: mixed bytes in every list, a pending pair where a
// ratio-2 source holds one.
Dsv41UserState dsv41_handoff_made_state(uint32_t before, uint32_t seed) {
    const Dsv41HandoffShape shape = dsv41_handoff_state_shape();
    std::mt19937 random(seed);
    const auto bytes = [&](size_t count) {
        std::vector<uint8_t> made(count);
        std::generate(made.begin(), made.end(), [&] { return uint8_t(random()); });
        return made;
    };
    Dsv41UserState state{std::vector<uint32_t>(before + 1u), {}, {}, {}, {}, {}, {}};
    std::generate(state.tokens.begin(), state.tokens.end(), [&] { return uint32_t(random() % 100000u); });
    for (uint32_t layer = 0; layer < shape.layers; ++layer) {
        state.windows.push_back(bytes(shape.ring_bytes));
        if (dsv41_ships_compressor(layer)) {
            state.sources.push_back(layer);
        }
    }
    for (uint32_t source = 0; source < shape.sources; ++source) {
        const uint32_t ratio = dsv41_ratio_among(source, shape.sources);
        state.entries.push_back(bytes(size_t(before / ratio) * TT_DSV41_KV_ENTRY_BYTES));
        state.keys.push_back(bytes(size_t(before / ratio) * dsv41_state_key_bytes));
        state.rings.emplace_back(TT_DSV41_COMPRESS_STATE_SLOTS * TT_DSV41_COMPRESS_STATE_BYTES / 4u);
        if (ratio == 2u && before % 2u == 1u) {
            const std::vector<uint8_t> pair = bytes(shape.pair_bytes);
            std::memcpy((uint8_t *)state.rings.back().data() + size_t(dsv41_state_slot(before - 1u)) * pair.size(),
                        pair.data(), pair.size());
        }
    }
    return state;
}

// The state dsv41-state-send sends: the one under the directory `source`, or for `@made:POSITIONS:SEED` a test's
// state of the device's shape at that many positions (dsv41_handoff_made_state: mixed bytes, ids under 100,000),
// what a transport and a receiver's rule are shown with at a length no prefill has made yet. It replies nothing a
// model would.
Dsv41UserState dsv41_send_state(const std::string &source) {
    constexpr std::string_view made = "@made:";
    if (source.compare(0, made.size(), made) != 0) {
        return dsv41_read_state(source);
    }
    const size_t colon = source.find(':', made.size());
    const std::string positions = source.substr(made.size(), colon - made.size());
    const std::string seed = colon == std::string::npos ? "" : source.substr(colon + 1u);
    const auto digits = [](const std::string &text) {
        return !text.empty() && text.size() <= 9u && text.find_first_not_of("0123456789") == std::string::npos;
    };
    if (!digits(positions) || !digits(seed) || std::stoul(positions) < 2u) {
        throw std::runtime_error("dsv41 state send: a made state is @made:POSITIONS:SEED, two decimal numbers of at "
                                 "most 9 digits, POSITIONS 2 or more: " +
                                 source);
    }
    return dsv41_handoff_made_state(uint32_t(std::stoul(positions)) - 1u, uint32_t(std::stoul(seed)));
}

// The directory a kept state lies in under `keep`: the SHA-256 of its ids as 32-bit little-endian words, in hex,
// which a maker's command computes of the ids it is fed.
std::string dsv41_handoff_kept(const std::string &keep, const Dsv41UserState &state) {
    Sha256 sha;
    sha.add(state.tokens.data(), state.tokens.size() * sizeof(state.tokens[0]));
    return keep + "/" + Sha256::hex(sha.finish());
}

// The far end of a hand-off with no device (tt-lab dsv41-state-arrive): rooms in host memory, a room a nonce of
// `expected`, behind `listener`, a connection at a time until `quit`. A state attached is its room's line on `log_fd`
// (Dsv41StateRooms: counts, the nonce and the receiver's own hash of what it holds), and its room is given back
// behind its connection, the state kept for a delta and the room free for the next state under its nonce. With `keep`,
// a test's alone, each attached state is first written under it (dsv41_handoff_kept, as dsv41_write_state); with none
// nothing of a state is written anywhere. `images`: the rooms take images (Dsv41StateRooms), a test's.
void dsv41_handoff_arrivals(const std::vector<uint64_t> &expected, const Dsv41HandoffLimits &limits,
                            const std::vector<unsigned char> &secret, int listener, const std::atomic<bool> &quit,
                            int log_fd, const std::string &keep, bool images) {
    Dsv41StateRooms rooms(expected, limits, [](size_t, uint32_t) { return std::string(); }, images, log_fd);
    Dsv41HandoffReceiver receiver(dsv41_handoff_state_rules(limits, secret, log_fd), rooms);
    while (!quit) {
        try {
            dsv41_handoff_receive(receiver, listener, quit, 100);
        } catch (const std::exception &error) {
            const std::string line = std::string("dsv41-handoff: a connection was closed: ") + error.what() + "\n";
            (void)!write(log_fd, line.data(), line.size());
        }
        for (size_t room = 0; room < rooms.seats(); ++room) {
            if (!keep.empty() && rooms.held(room)) {
                const Dsv41UserState state = *rooms.state(room);
                dsv41_write_state(dsv41_handoff_kept(keep, state), state);
            }
            rooms.give_back(room);
        }
        rooms.settle();
    }
}

// A pipe's text to its end, `most` bytes at most; its read end is closed.
std::string dsv41_handoff_pipe_text(int fd, size_t most) {
    std::string text(most, '\0');
    size_t held = 0;
    for (ssize_t got = 1; got > 0 && held < text.size(); held += size_t(std::max<ssize_t>(got, 0))) {
        got = read(fd, text.data() + held, text.size() - held);
    }
    close(fd);
    text.resize(held);
    return text;
}

// tt-lab dsv41-state --test's part of the hand-off: a made state at an odd and an even position as an image and
// back, byte for byte, the even one with the drafter's rings and some of them refused; each thing a record can say
// that an image does not hold, refused by name; a state whose
// compressor ring holds more than its pending pair refused as an image; a floored state of 20 rings at 3,072 as an
// image and back, refused a position on, with 21 rings and with 8; the limits' file, the secret's and the
// address, each refusal by name; and through the pump on 127.0.0.1 at a port the system picks, the sender on this
// thread and a receiver on two rooms on another: a state attached in the room that expects its nonce and not the
// first free one, its room's state and hash the sender's; a nonce no room expects refused no_room; a held room's
// nonce again nonce_held; the other room's state under its own nonce; a state of fewer rings, of the staging lay and
// of a short source each refused no_room by the mapping's text, the whole state then taken; a receiver of another
// secret taking none; and the far end with no device (dsv41_handoff_arrivals): two states in turn under the one
// nonce it holds, each line's hash the sender's, a nonce it does not hold refused no_room, and under another secret
// a state refused auth with no line; the floored state through a far end that keeps, read back the sender's, its
// rings at 3,071 refused no_room first.
void dsv41_handoff_state_test() {
    const auto fail = [](const std::string &what) { throw std::runtime_error("dsv41 handoff state test: " + what); };
    const Dsv41HandoffShape shape = dsv41_handoff_state_shape();
    // The even one brings the drafter's rings, the odd one none.
    const Dsv41UserState odd = dsv41_handoff_made_state(3071, 41u), plain = dsv41_handoff_made_state(3072, 42u);
    Dsv41UserState even = plain;
    std::mt19937 random(50u);
    for (uint32_t stage = 0; stage < shape.drafter_rings; ++stage) {
        even.drafter.emplace_back(shape.ring_bytes);
        std::generate(even.drafter.back().begin(), even.drafter.back().end(), [&] { return uint8_t(random()); });
    }
    const Dsv41StateImage image = dsv41_handoff_state_image(odd), flat = dsv41_handoff_state_image(even);
    if (!dsv41_same_state(dsv41_handoff_image_state(image.record, image.bytes.data(), image.ids.data()), odd) ||
        !dsv41_same_state(dsv41_handoff_image_state(flat.record, flat.bytes.data(), flat.ids.data()), even) ||
        dsv41_same_state(odd, even) || image.record.pair_parity[0] != 1 || flat.record.pair_parity[0] != 0 ||
        image.record.pair_parity[shape.sources - 1u] != 0) {
        fail("a made state's image does not give it back, or its pending parities are not its position's");
    }
    if (image.record.drafter_rings != 0u || flat.record.drafter_rings != shape.drafter_rings ||
        dsv41_same_state(plain, even) ||
        flat.bytes.size() !=
            dsv41_handoff_state_image(plain).bytes.size() + size_t(shape.drafter_rings) * shape.ring_bytes) {
        fail("a state's image does not say and hold the drafter's rings it brings, or says some of one that brings "
             "none");
    }
    Dsv41UserState short_drafter = even;
    short_drafter.drafter.pop_back();
    try {
        (void)dsv41_handoff_state_image(short_drafter);
        fail("a state with some of the drafter's rings is taken as an image");
    } catch (const std::runtime_error &refusal) {
        if (std::string(refusal.what()).find("is not the device's") == std::string::npos) {
            throw;
        }
    }
    const auto refused = [&](const char *names, const std::function<void(Dsv41HandoffRecord &)> &change) {
        Dsv41HandoffRecord record = image.record;
        change(record);
        return dsv41_handoff_state_refusal(record, shape).find(names) != std::string::npos;
    };
    if (!refused("held elsewhere", [](Dsv41HandoffRecord &r) { r.cached = 1; }) ||
        !refused("held elsewhere", [](Dsv41HandoffRecord &r) { r.positions = 1; }) ||
        !refused("decode lay", [](Dsv41HandoffRecord &r) { r.ring_lay = Dsv41HandoffRingLay::staging; }) ||
        !refused("8 window rings in lay 2", [](Dsv41HandoffRecord &r) { r.ring_layers = 8; }) ||
        !refused("drafter's rings or none",
                 [&](Dsv41HandoffRecord &r) { r.drafter_rings = shape.drafter_rings - 1u; }) ||
        !refused("brings neither", [](Dsv41HandoffRecord &r) { r.sampling.format = Dsv41Format::json_object; }) ||
        !refused("brings neither", [](Dsv41HandoffRecord &r) { r.view_bytes[2] = 1; }) ||
        !refused("source 1 holds", [](Dsv41HandoffRecord &r) { r.kv_bytes[1] += TT_DSV41_KV_ENTRY_BYTES; }) ||
        !refused("source 0 holds", [](Dsv41HandoffRecord &r) { r.index_bytes[0][3] -= dsv41_state_key_bytes; }) ||
        !refused("source 2 holds", [](Dsv41HandoffRecord &r) { r.pair_parity[2] = 0; }) ||
        !refused("source 0 holds", [](Dsv41HandoffRecord &r) {
            r.index_bytes[0][0] += 1;
            r.index_bytes[0][1] -= 1;
        })) {
        fail("a record that is no state's is not refused by name");
    }
    Dsv41UserState stray = odd;
    stray.rings[0][size_t((dsv41_state_slot(3070) + 1u) % TT_DSV41_COMPRESS_STATE_SLOTS) * shape.pair_bytes / 4u] =
        1.0f;
    try {
        (void)dsv41_handoff_state_image(stray);
        fail("a state whose compressor ring holds more than its pending pair is taken as an image");
    } catch (const std::runtime_error &refusal) {
        if (std::string(refusal.what()).find("does not give the state back") == std::string::npos) {
            throw;
        }
    }
    // A floored state, as a prefill pipeline leaves one: the rings of the layers before the last source's alone.
    const auto floored_of = [](uint32_t before, uint32_t rings) {
        Dsv41UserState state = dsv41_handoff_made_state(before, 51u);
        state.windows.resize(rings);
        return state;
    };
    const auto image_refused = [&](const char *names, uint32_t before, uint32_t rings) {
        try {
            (void)dsv41_handoff_state_image(floored_of(before, rings));
        } catch (const std::runtime_error &refusal) {
            return std::string(refusal.what()).find(names) != std::string::npos;
        }
        return false;
    };
    const Dsv41UserState floored = floored_of(3072, 20);
    const Dsv41StateImage floored_image = dsv41_handoff_state_image(floored);
    if (floored_image.record.ring_layers != 20u ||
        floored_image.bytes.size() + size_t(shape.layers - 20u) * shape.ring_bytes !=
            dsv41_handoff_state_image(plain).bytes.size() ||
        !dsv41_same_state(
            dsv41_handoff_image_state(floored_image.record, floored_image.bytes.data(), floored_image.ids.data()),
            floored)) {
        fail("a floored state's image does not say and hold its rings alone, or does not give it back");
    }
    Dsv41HandoffRecord floored_cached = floored_image.record;
    floored_cached.cached = 16;
    if (!image_refused("at position 3073: a floor that is not a multiple of 16", 3073, 20) ||
        !image_refused("21 window rings in lay 2", 3072, 21) || !image_refused("8 window rings in lay 2", 3072, 8) ||
        dsv41_handoff_state_refusal(floored_cached, shape).find("held elsewhere") == std::string::npos) {
        fail("a state of the rings before the last source's layer a position on, of a ring more or of 8 rings is "
             "taken as an image, or a floored record with ids held elsewhere is not refused by name");
    }

    const std::string directory = dsv41_test_directory(), path = directory + "/limits";
    const std::string limits_text = "states=2\npositions=4096\nviews_bytes=1\nstate_bytes=16777216\n"
                                    "frame_bytes=1179648\nparts=4096\ncredit_bytes=33554432\nconnect_ms=2000\n"
                                    "hello_ms=2000\ngrant_ms=2000\nframe_ms=2000\nack_ms=2000\nidle_ms=2000\n";
    const auto file_of = [&](const std::string &text) {
        dsv41_write_file(path, std::vector<uint8_t>(text.begin(), text.end()), "the test's file");
        return path;
    };
    const auto throws = [&](const char *names, const std::function<void()> &call) {
        try {
            call();
        } catch (const std::invalid_argument &refusal) {
            return std::string(refusal.what()).find(names) != std::string::npos;
        }
        return false;
    };
    const auto limits_refused = [&](const std::string &text, const char *names) {
        return throws(names, [&] { (void)dsv41_handoff_limits_file(file_of(text)); });
    };
    const Dsv41HandoffLimits limits = dsv41_handoff_limits_file(file_of(limits_text));
    if (limits.states != 2 || limits.state_bytes != 16777216 || limits.frame_bytes != 1179648 ||
        limits.credit_bytes != 33554432 || limits.idle_ms != 2000 ||
        !limits_refused(limits_text.substr(0, limits_text.rfind("idle_ms")), "does not set idle_ms") ||
        !limits_refused(limits_text + "states=3\n", "the line `states`") ||
        !limits_refused(limits_text + "lay_ms=3\n", "the line `lay_ms`") ||
        !limits_refused("states=two\n", "the line `states`") || !limits_refused("states\n", "the line `states`") ||
        !limits_refused("connect_ms=4294967296\n", "the line `connect_ms`") ||
        !throws("cannot be read", [&] { (void)dsv41_handoff_limits_file(directory + "/none"); }) ||
        !throws("fewer than 32 bytes", [&] { (void)dsv41_handoff_secret_file(file_of("0123456789")); }) ||
        !throws("fewer than 32 bytes", [&] { (void)dsv41_handoff_secret_file(directory + "/none"); })) {
        fail("the limits' file or the secret's is not read, or not refused by name");
    }
    for (const char *address : {"0.0.0.0:8041", "192.0.2.1:8041", "localhost:8041", "127.0.0.1",
                                "127.0.0.1:", "127.0.0.1:65536", "127.0.0.1:80a", ":8041"}) {
        if (!throws("is not 127.0.0.1:PORT", [&] { (void)dsv41_handoff_loopback(address); })) {
            fail(std::string(address) + " is taken as a loopback address");
        }
    }
    std::filesystem::remove_all(directory);

    const std::vector<unsigned char> secret(32, 0x5a), other(32, 0x5b);
    const Dsv41HandoffRules rules = dsv41_handoff_state_rules(limits, secret, -1);
    const auto sent_to = [&](const std::vector<unsigned char> &receiver_secret, Dsv41StateRooms &rooms,
                             const std::vector<std::pair<const Dsv41StateImage *, uint64_t>> &offers) {
        Dsv41HandoffReceiver receiver(dsv41_handoff_state_rules(limits, receiver_secret, -1), rooms);
        uint16_t port = 0;
        const int listener = dsv41_handoff_listen(dsv41_handoff_loopback("127.0.0.1:0"), port);
        std::atomic<bool> quit{false};
        std::thread turning([&] {
            while (!quit) {
                dsv41_handoff_receive(receiver, listener, quit, 20);
            }
        });
        std::vector<Dsv41HandoffError> errors;
        for (const auto &[offered, nonce] : offers) {
            errors.push_back(dsv41_handoff_send_state(
                                 *offered, rules, dsv41_handoff_loopback("127.0.0.1:" + std::to_string(port)), nonce)
                                 .error);
        }
        quit = true;
        turning.join();
        close(listener);
        return errors;
    };
    // Rooms with no rule of their holder's.
    const Dsv41RoomRule any = [](size_t, uint32_t) { return std::string(); };
    Dsv41StateRooms rooms({7, 9}, limits, any, false, -1);
    const std::vector<Dsv41HandoffError> first = sent_to(secret, rooms, {{&image, 9}, {&flat, 8}, {&flat, 9}});
    const std::optional<Dsv41UserState> held = rooms.state(1);
    if (first != std::vector<Dsv41HandoffError>{Dsv41HandoffError::none, Dsv41HandoffError::no_room,
                                                Dsv41HandoffError::nonce_held} ||
        rooms.held(0) || !held || !dsv41_same_state(*held, odd) || rooms.ids(1) != image.ids ||
        rooms.hash(1) !=
            dsv41_handoff_state_hash(image.record, image.bytes.data(), image.bytes.size(), image.ids.data())) {
        fail("a state sent on loopback is not attached byte for byte in the room that expects its nonce, a nonce no "
             "room expects is not refused no_room, or a held room's nonce is taken again");
    }
    const std::optional<Dsv41UserState> second =
        sent_to(secret, rooms, {{&flat, 7}})[0] == Dsv41HandoffError::none ? rooms.state(0) : std::nullopt;
    if (!second || !dsv41_same_state(*second, even) || !dsv41_same_state(*rooms.state(1), odd)) {
        fail("the other room does not take the state of its own nonce beside the first");
    }
    // A room's word for the sender whose use of it has ended: not free while its holder keeps its state, free once
    // the state is given back, and at once where the holder gives it back for the asking; a nonce no room expects
    // is told so.
    const bool stays = rooms.release(9) == Dsv41HandoffError::nonce_held && rooms.held(1) &&
                       rooms.release(8) == Dsv41HandoffError::no_room;
    rooms.give_back(1);
    const bool left = rooms.release(9) == Dsv41HandoffError::none && !rooms.held(1) && rooms.settled(1);
    Dsv41StateRooms *asked = nullptr;
    Dsv41StateRooms giving(
        {4}, 1, limits, any,
        [&](size_t seat) {
            asked->give_back(seat);
            return true;
        },
        false, -1);
    asked = &giving;
    const bool free_at_first = giving.release(4) == Dsv41HandoffError::none;
    const bool given = sent_to(secret, giving, {{&image, 4}})[0] == Dsv41HandoffError::none && giving.held(0) &&
                       giving.release(4) == Dsv41HandoffError::none && !giving.held(0) && giving.settled(0) &&
                       sent_to(secret, giving, {{&flat, 4}})[0] == Dsv41HandoffError::none;
    if (!stays || !left || !free_at_first || !given) {
        fail("a room's word is free while its holder keeps its state, or not free once the state is given back, "
             "for the asking where the holder gives it, or a nonce no room expects is not told no_room");
    }
    // A state with an id past the vocabulary is not attached: its sender is told an attach's refusal, and its room
    // stays free for the state with its ids whole.
    Dsv41UserState off = odd;
    off.tokens[5] = TT_DSV41_VOCAB;
    const Dsv41StateImage unworded = dsv41_handoff_state_image(off);
    Dsv41StateRooms worded({11}, limits, any, false, -1);
    const std::vector<Dsv41HandoffError> strayed = sent_to(secret, worded, {{&unworded, 11}, {&image, 11}});
    const std::optional<Dsv41UserState> worded_state = worded.state(0);
    if (strayed != std::vector<Dsv41HandoffError>{Dsv41HandoffError::not_attached, Dsv41HandoffError::none} ||
        !worded_state || !dsv41_same_state(*worded_state, odd) || worded.arrival(0) != 1u) {
        fail("a state with an id that is none of the vocabulary's is attached, or its room does not take the next "
             "state under its nonce");
    }
    // Rooms that take images attach a state with an image's word at a position it holds, and neither one whose
    // step's token is a word nor one with an id that is no token and no word; rooms that take none refuse the word.
    constexpr uint32_t word = 0x80000005u;
    static_assert(dsv41_image_word_is(int32_t(word)));
    Dsv41UserState pictured = odd, stepping = odd;
    pictured.tokens[5] = word;
    stepping.tokens.back() = word;
    const Dsv41StateImage pictured_image = dsv41_handoff_state_image(pictured),
                          stepping_image = dsv41_handoff_state_image(stepping);
    Dsv41StateRooms picturing({12}, limits, any, true, -1), unpicturing({13}, limits, any, false, -1);
    const std::vector<Dsv41HandoffError> pictures =
        sent_to(secret, picturing, {{&stepping_image, 12}, {&unworded, 12}, {&pictured_image, 12}});
    const std::optional<Dsv41UserState> pictured_state = picturing.state(0);
    if (pictures != std::vector<Dsv41HandoffError>{Dsv41HandoffError::not_attached, Dsv41HandoffError::not_attached,
                                                   Dsv41HandoffError::none} ||
        !pictured_state || !dsv41_same_state(*pictured_state, pictured) ||
        sent_to(secret, unpicturing, {{&pictured_image, 13}})[0] != Dsv41HandoffError::not_attached) {
        fail("rooms that take images do not attach a state with an image's word at a position it holds, or attach "
             "one whose step's token is a word or one with a stray id, or rooms that take none attach a word");
    }
    // A state that brings tail rows: its image holds them behind the pairs, a frame a row, and gives them back; rooms
    // that take images attach it with its step's token a word, the rows its state's, and rooms that take none refuse
    // it, a word or not; four rows are no state's.
    Dsv41UserState tailed = stepping;
    tailed.tail_rows.resize(2u * TT_DSV41_DIM);
    for (size_t i = 0; i < tailed.tail_rows.size(); ++i) {
        tailed.tail_rows[i] = uint16_t(0x3F80u + i % 977u);
    }
    Dsv41UserState tailed_text = odd;
    tailed_text.tail_rows = tailed.tail_rows;
    const Dsv41StateImage tailed_image = dsv41_handoff_state_image(tailed),
                          tailed_text_image = dsv41_handoff_state_image(tailed_text);
    const uint64_t untailed_bytes = dsv41_handoff_state_image(odd).bytes.size();
    const std::vector<Dsv41HandoffSpan> tailed_units =
        dsv41_handoff_state_units(tailed_image.record, shape, tailed_image.bytes.data());
    Dsv41UserState over_tailed = tailed;
    over_tailed.tail_rows.resize(4u * TT_DSV41_DIM);
    Dsv41StateRooms tailing({14}, limits, any, true, -1), untailing({15}, limits, any, false, -1);
    const std::vector<Dsv41HandoffError> tails = sent_to(secret, tailing, {{&tailed_image, 14}});
    const std::optional<Dsv41UserState> tailed_state = tailing.state(0);
    if (tailed_image.record.tail_rows != 2u || tailed_image.bytes.size() != untailed_bytes + 2u * 10240u ||
        tailed_units.size() < 2u || tailed_units.back().size != 10240u ||
        tails != std::vector<Dsv41HandoffError>{Dsv41HandoffError::none} || !tailed_state ||
        !dsv41_same_state(*tailed_state, tailed) ||
        sent_to(secret, untailing, {{&tailed_text_image, 15}})[0] != Dsv41HandoffError::not_attached ||
        dsv41_handoff_imaged(over_tailed)) {
        fail("a state's tail rows are not in its image behind its pairs, a unit a row, or rooms that take images do "
             "not attach it with its step's token a word, or rooms that take none attach it, or four are a state's");
    }
    // A delta: a later state of a kept state's session goes as its lists past the positions both hold alike, onto
    // the state its room keeps past its seat, and the room then holds the later state's whole image. Refused
    // prefix_not_held where the room keeps no state or another than the base, and held while the base is read at
    // its seat; the maker refuses a base whose kept lists are not the state's.
    constexpr uint32_t held_positions = 3008u;
    Dsv41UserState later = dsv41_handoff_made_state(3519, 61u);
    std::copy_n(odd.tokens.begin(), held_positions, later.tokens.begin());
    for (size_t source = 0; source < later.sources.size(); ++source) {
        const size_t entries = held_positions / dsv41_ratio_among(uint32_t(source), shape.sources);
        std::copy_n(odd.entries[source].begin(), entries * TT_DSV41_KV_ENTRY_BYTES, later.entries[source].begin());
        std::copy_n(odd.keys[source].begin(), entries * dsv41_state_key_bytes, later.keys[source].begin());
    }
    const Dsv41StateImage later_image = dsv41_handoff_state_image(later);
    const Dsv41StateImage delta = dsv41_handoff_delta_image(later_image, image, held_positions);
    // A delta sends a state's tail rows whole, as its rings, last in its image, and its hash covers them.
    Dsv41UserState later_tailed = later;
    later_tailed.tail_rows = tailed.tail_rows;
    const Dsv41StateImage tailed_delta =
        dsv41_handoff_delta_image(dsv41_handoff_state_image(later_tailed), image, held_positions);
    if (tailed_delta.record.tail_rows != 2u || tailed_delta.bytes.size() != delta.bytes.size() + 2u * 10240u ||
        std::memcmp(tailed_delta.bytes.data() + delta.bytes.size(), later_tailed.tail_rows.data(), 2u * 10240u) !=
            0 ||
        !std::equal(delta.bytes.begin(), delta.bytes.end(), tailed_delta.bytes.begin()) ||
        dsv41_handoff_state_hash(tailed_delta.record, tailed_delta.bytes.data(), tailed_delta.bytes.size(),
                                 tailed_delta.ids.data()) ==
            dsv41_handoff_state_hash(delta.record, delta.bytes.data(), delta.bytes.size(), delta.ids.data())) {
        fail("a delta does not send a state's tail rows whole and last, or its hash does not cover them");
    }
    if (std::getenv("TT_LAB_ROOM_BASES")) {
        Dsv41StateRooms forked({51, 52}, limits, any, false, -1);
        auto parent = image, child = delta;
        parent.record.key.bytes[0] = child.record.key.bytes[0] = 3;
        auto foreign_child = child;
        foreign_child.record.key.bytes[0] = 4;
        auto anonymous = child;
        anonymous.record.key = {};
        auto stale = child;
        stale.record.base_hash[0] ^= 1;
        const auto results = sent_to(secret, forked, {{&parent, 51}, {&foreign_child, 52}, {&anonymous, 52},
                                                      {&stale, 52}, {&child, 52}});
        const auto before = forked.state(0), after = forked.state(1);
        if (results != std::vector<Dsv41HandoffError>{Dsv41HandoffError::none, Dsv41HandoffError::prefix_not_held,
                Dsv41HandoffError::prefix_not_held, Dsv41HandoffError::prefix_not_held, Dsv41HandoffError::none} ||
            !before || !after || !dsv41_same_state(*before, odd) || !dsv41_same_state(*after, later) ||
            forked.kept(1) != 0u)
            fail("forking an active room changed a state or accepted a stale or foreign base");
        std::printf("cross-room fork: active parent and child match both full states; foreign, anonymous and stale refused\n");
        if (const char *setting = std::getenv("TT_LAB_ROOM_ARCHIVE_MIB");
            setting && std::string_view(setting) == "4") {
            using E = Dsv41HandoffError;
            Dsv41StateRooms history({53}, limits, any, false, -1);
            const auto send_one = [&](const Dsv41StateImage &state) {
                return sent_to(secret, history, {{&state, 53}})[0];
            };
            const auto put = [&](const Dsv41StateImage &state) {
                if (send_one(state) != E::none) fail("archive fixture could not place a full state");
                history.give_back(0);
            };
            put(parent);
            put(flat); // Unscoped replacement cannot be archived.
            auto mismatch = child;
            mismatch.ids.front() ^= 1;
            if (send_one(stale) != E::prefix_not_held || send_one(foreign_child) != E::prefix_not_held ||
                send_one(anonymous) != E::prefix_not_held || send_one(mismatch) != E::prefix_not_held ||
                send_one(child) != E::none || !history.state(0) ||
                !dsv41_same_state(*history.state(0), later) || history.kept(0) != 0u)
                fail("archived lists did not restore the exact state or accepted a wrong prefix");
            history.give_back(0);
            put(flat); // The child's lists force eviction at 4 MiB.
            if (send_one(child) != E::prefix_not_held || send_one(dsv41_handoff_state_image(later)) != E::none ||
                !history.state(0) || !dsv41_same_state(*history.state(0), later))
                fail("archive eviction or full retry failed");
            std::printf("archived lists: displaced parent, key, hash, IDs, eviction and full retry passed\n");
        }
    }
    Dsv41StateRooms keeping({21}, limits, any, false, -1);
    const std::vector<Dsv41HandoffError> baseless =
        sent_to(secret, keeping, {{&delta, 21}, {&image, 21}, {&delta, 21}});
    const bool read_whole = !keeping.keeps(0, 0) && keeping.kept(0) == 0u;
    keeping.laid(0);
    keeping.give_back(0);
    const bool stood = keeping.keeps(0, 0) && keeping.kept(0) == 0u;
    const std::vector<Dsv41HandoffError> onto = sent_to(secret, keeping, {{&delta, 21}});
    const bool returned = keeping.keeps(0, 0) && keeping.kept(0) == held_positions;
    const std::optional<Dsv41UserState> spliced = keeping.state(0);
    const std::vector<int32_t> later_ids = keeping.ids(0);
    const bool chained =
        keeping.held(0) && keeping.hash(0) == dsv41_handoff_state_hash(delta.record, delta.bytes.data(),
                                                                       delta.bytes.size(), delta.ids.data());
    keeping.give_back(0);
    const std::vector<Dsv41HandoffError> moved_on = sent_to(secret, keeping, {{&delta, 21}, {&flat, 21}});
    // What a seat's holder keeps of a session it laid there: the positions of the delta that returns, whatever
    // other room's state was read at the seat between; of a delta behind one no lay read, the kept_fewer of the two's;
    // behind a lay of that one, its own; and nothing behind gone(). The holder keeps nothing of a state no lay read.
    Dsv41StateRooms shared({21, 22}, 1u, limits, any, [](size_t) { return false; }, false, -1);
    (void)sent_to(secret, shared, {{&image, 21}});
    shared.laid(0);
    shared.give_back(0);
    (void)sent_to(secret, shared, {{&flat, 22}});
    const bool taken = shared.keeps(0, 0) && shared.room(0) == 1;
    shared.give_back(0);
    const bool unlaid = !shared.keeps(1, 0) && shared.keeps(0, 0);
    const std::vector<Dsv41HandoffError> behind = sent_to(secret, shared, {{&delta, 21}});
    const bool across = shared.room(0) == 0 && shared.kept(0) == held_positions;
    const auto further = [&] {
        const Dsv41StateImage next =
            dsv41_handoff_state_image(later, held_positions + dsv41_kept_align, shared.hash(0));
        shared.give_back(0);
        return next;
    };
    const Dsv41StateImage onto_unlaid = further();
    (void)sent_to(secret, shared, {{&onto_unlaid, 21}});
    const bool kept_fewer = shared.kept(0) == held_positions;
    shared.laid(0);
    const Dsv41StateImage onto_laid = further();
    (void)sent_to(secret, shared, {{&onto_laid, 21}});
    const bool its_own = shared.kept(0) == held_positions + dsv41_kept_align;
    const Dsv41StateImage onto_gone = further();
    shared.gone(0, 0);
    (void)sent_to(secret, shared, {{&onto_gone, 21}});
    if (!read_whole || !stood || !returned || keeping.kept(0) != 0u || !taken || !unlaid ||
        behind != std::vector<Dsv41HandoffError>{Dsv41HandoffError::none} || !across || !kept_fewer || !its_own ||
        shared.kept(0) != 0u || shared.keeps(0, 0) || !dsv41_same_state(*shared.state(0), later)) {
        fail("a seat does not keep the state its holder laid, or keeps one no lay read; a delta that returns to "
             "the seat does not keep its held positions behind another room's state, keeps more than a state no "
             "lay read held or kept_fewer than the one a lay read, or keeps positions behind a whole state or gone()");
    }
    // Three sessions' rooms on two seats. A room past the seats takes the seat a state left longest ago; its delta
    // returns to the seat that keeps its lay, behind another room's state read there, not to the one left longer
    // ago; behind gone() it is read whole at the seat left longest ago, with nothing kept.
    Dsv41StateRooms sessions({31, 32, 33}, 2u, limits, any, [](size_t) { return false; }, false, -1);
    (void)sent_to(secret, sessions, {{&image, 31}, {&flat, 32}});
    const bool own = sessions.under(0, 31) && sessions.under(1, 32);
    sessions.laid(0);
    sessions.laid(1);
    sessions.give_back(1);
    sessions.give_back(0);
    (void)sent_to(secret, sessions, {{&image, 33}});
    const bool oldest = sessions.under(1, 33) && sessions.keeps(0, 0) && sessions.keeps(1, 1);
    sessions.laid(1);
    sessions.give_back(1);
    (void)sent_to(secret, sessions, {{&flat, 32}});
    sessions.laid(1);
    sessions.give_back(1);
    (void)sent_to(secret, sessions, {{&delta, 33}});
    const bool stands = sessions.under(1, 33) && sessions.kept(1) == held_positions;
    const Dsv41StateImage again = dsv41_handoff_state_image(later, held_positions, sessions.hash(1));
    sessions.give_back(1);
    sessions.gone(2, 1);
    const std::vector<Dsv41HandoffError> back = sent_to(secret, sessions, {{&again, 33}});
    if (!own || !oldest || !stands || back != std::vector<Dsv41HandoffError>{Dsv41HandoffError::none} ||
        !sessions.under(0, 33) || sessions.kept(0) != 0u || !dsv41_same_state(*sessions.state(0), later)) {
        fail("a room past the seats does not take the seat left longest ago, a delta does not return to the seat "
             "that keeps its lay behind another room's state, or a state behind gone() keeps positions or is not "
             "whole");
    }
    if (baseless != std::vector<Dsv41HandoffError>{Dsv41HandoffError::prefix_not_held, Dsv41HandoffError::none,
                                                   Dsv41HandoffError::nonce_held} ||
        onto != std::vector<Dsv41HandoffError>{Dsv41HandoffError::none}) {
        fail("a delta is taken by a room that keeps no state or onto a base read at its seat, or is not taken onto "
             "the base its room keeps past its seat");
    }
    if (!spliced || !dsv41_same_state(*spliced, later) || later_ids != later_image.ids || !chained ||
        delta.bytes.size() >= later_image.bytes.size()) {
        fail("a delta is not spliced onto the state its room keeps to the later state byte for byte, under the "
             "hash of its base's, its parts and its ids");
    }
    if (moved_on != std::vector<Dsv41HandoffError>{Dsv41HandoffError::prefix_not_held, Dsv41HandoffError::none} ||
        !dsv41_same_state(*keeping.state(0), even)) {
        fail("a delta is taken onto another state than its base, or a whole state does not take the room behind "
             "it");
    }
    const auto read_onto = [&](Dsv41UserState base) {
        return dsv41_handoff_image_state(later_image.record, later_image.bytes.data(), later_image.ids.data(),
                                         held_positions, std::move(base));
    };
    if (!dsv41_same_state(read_onto(odd), later) || !throws("of a base that holds 0", [&] { (void)read_onto({}); })) {
        fail("a state read onto the lists its base holds of its kept positions is not the state, or a base that "
             "holds fewer is not refused by name");
    }
    // The relay's guard (dsv41_relay_fresh): a base that holds the kept positions' lists is read onto, one that
    // holds fewer (none here) is read whole instead.
    if (!dsv41_state_holds(odd, held_positions) || dsv41_state_holds({}, held_positions) ||
        !dsv41_state_holds({}, 0u)) {
        fail("the relay's guard does not tell a base that holds the kept positions' lists from one that holds fewer");
    }
    Dsv41UserState apart = later;
    apart.keys[0][5] ^= 1u;
    if (!throws("index keys are not the base's",
                [&] { (void)dsv41_handoff_delta_image(dsv41_handoff_state_image(apart), image, held_positions); }) ||
        !throws("whole 64s", [&] { (void)dsv41_handoff_delta_image(later_image, image, held_positions + 1u); }) ||
        !throws("whole 64s", [&] { (void)dsv41_handoff_delta_image(later_image, image, 3072u); })) {
        fail("a delta is made onto a base whose kept lists are not the state's, or of positions that are not whole "
             "64s of the base's");
    }
    // A made state by its word: its ids' count and its seed; a word that is none is refused by name.
    const auto no_word = [](const std::string &source) {
        try {
            (void)dsv41_send_state(source);
        } catch (const std::runtime_error &error) {
            return std::string(error.what()).find("@made:POSITIONS:SEED") != std::string::npos;
        }
        return false;
    };
    if (!dsv41_same_state(dsv41_send_state("@made:3072:41"), odd) || !no_word("@made:1:41") || !no_word("@made:3072") ||
        !no_word("@made:3072:x") || !no_word("@made::41")) {
        fail("a made state's word does not give the state of its ids' count and seed, or a word that is none is "
             "taken");
    }
    // A state in part, as a prefill of the first layers leaves one: the hand-off carries its record to the rooms, which
    // refuse it by what it lacks and stay free for the whole state of their nonce.
    const auto part_of = [&](const std::function<void(Dsv41HandoffRecord &)> &change) {
        Dsv41StateImage part{image.record, {}, image.ids};
        change(part.record);
        part.bytes.assign(dsv41_handoff_state_map(part.record, shape).bytes, uint8_t(0x5c));
        return part;
    };
    const Dsv41StateImage fewer = part_of([](Dsv41HandoffRecord &r) { r.ring_layers = 8; }),
                          staged = part_of([](Dsv41HandoffRecord &r) { r.ring_lay = Dsv41HandoffRingLay::staging; }),
                          shorter = part_of([](Dsv41HandoffRecord &r) {
                              r.kv_bytes[1] = 0;
                              std::fill(std::begin(r.index_bytes[1]), std::end(r.index_bytes[1]), uint64_t(0));
                          });
    int said[2];
    if (pipe(said) != 0) {
        fail("no pipe for the rooms' lines");
    }
    Dsv41StateRooms whole({5}, limits, any, false, said[1]);
    const std::vector<Dsv41HandoffError> parts =
        sent_to(secret, whole, {{&fewer, 5}, {&staged, 5}, {&shorter, 5}, {&image, 5}});
    close(said[1]);
    const std::string lines = dsv41_handoff_pipe_text(said[0], 4096u);
    const auto names = [&](const std::string &refusal) {
        return lines.find("a state offered under nonce 5 refused: " + refusal) != std::string::npos;
    };
    if (parts != std::vector<Dsv41HandoffError>{Dsv41HandoffError::no_room, Dsv41HandoffError::no_room,
                                                Dsv41HandoffError::no_room, Dsv41HandoffError::none} ||
        !names("8 window rings in lay 2") || !names(std::to_string(shape.layers) + " window rings in lay 1") ||
        !names("source 1 holds 0 B of entries, 0 B of index keys") || !whole.state(0) ||
        !dsv41_same_state(*whole.state(0), odd)) {
        fail("a state of fewer rings, of the staging lay or of a short source is not refused no_room by the mapping's "
             "text, or its room does not take the whole state after it");
    }
    // What a room's wipe costs at a 95,000-position state's parts: the time a give-back keeps off a serving loop.
    uint64_t wide = uint64_t(shape.layers) * shape.ring_bytes + uint64_t(shape.pairs) * shape.pair_bytes;
    for (uint32_t source = 0; source < shape.sources; ++source) {
        wide += uint64_t(95000u / dsv41_ratio_among(source, shape.sources)) *
                (TT_DSV41_KV_ENTRY_BYTES + dsv41_state_key_bytes);
    }
    std::vector<uint8_t> wiped(wide, uint8_t(0x5c));
    const auto wiping = std::chrono::steady_clock::now();
    std::fill_n(wiped.begin(), wiped.size(), uint8_t(0));
    const double wipe_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - wiping).count();
    if (std::count(wiped.begin(), wiped.end(), uint8_t(0)) != ptrdiff_t(wiped.size())) {
        fail("a wipe left a byte");
    }
    std::printf("dsv41 handoff state test: a room's wipe of %zu B, a 95,000-position state's parts, takes %.2f ms on "
                "one thread\n",
                wiped.size(), wipe_ms);
    Dsv41StateRooms empty({7}, limits, any, false, -1);
    if (sent_to(other, empty, {{&image, 7}})[0] == Dsv41HandoffError::none || empty.held(0) || !empty.ids(0).empty() ||
        empty.state(0)) {
        fail("a receiver of another secret took a state");
    }
    // A turn's state (make): read at a seat with its ids and no byte, a state that stands; refused while the room
    // holds it, for no room of the nonce and for an id that is no token; and a sender's state under the nonce
    // takes its place as any state's.
    Dsv41StateRooms turned({7, 8}, limits, any, false, -1);
    const int32_t turn_ids[5] = {11, 12, 13, 14, 15};
    const int32_t stray_ids[2] = {11, int32_t(TT_DSV41_VOCAB)};
    const bool unmade = !turned.make(9u, turn_ids, 5u).empty() && !turned.make(8u, stray_ids, 2u).empty() &&
                        !turned.make(8u, turn_ids, 0u).empty() && !turned.held(0);
    const bool turn_made = turned.make(8u, turn_ids, 5u).empty() && turned.under(1, 8u) && turned.arrival(1) == 1u &&
                           turned.ids(1) == std::vector<int32_t>(turn_ids, turn_ids + 5) && !turned.stood(1);
    const std::optional<Dsv41UserState> made_state = turned.state(1);
    const bool made_stands = made_state && made_state->stands &&
                             made_state->tokens == std::vector<uint32_t>{11u, 12u, 13u, 14u, 15u} &&
                             made_state->windows.size() == dsv41_handoff_state_shape().layers &&
                             made_state->entries.back().size() == 4u * TT_DSV41_KV_ENTRY_BYTES &&
                             std::all_of(made_state->entries.back().begin(), made_state->entries.back().end(),
                                         [](uint8_t byte) { return byte == 0u; });
    const bool made_held = !turned.make(8u, turn_ids, 5u).empty();
    turned.give_back(1);
    const bool sent_over = sent_to(secret, turned, {{&image, 8}})[0] == Dsv41HandoffError::none && turned.held(1) &&
                           turned.state(1) && !turned.state(1)->stands;
    if (!unmade || !turn_made || !made_stands || !made_held || !sent_over) {
        fail("a turn's state is made for no room, an id that is no token or no id, is not read at its seat as a "
             "state of its ids that stands with lists of its positions' size and no byte, is made over itself, or "
             "a sender's state does not take its place");
    }
    char kept_under[] = "/tmp/dsv41-handoff-keep-XXXXXX";
    if (!mkdtemp(kept_under)) {
        fail("no directory for the far end's kept states");
    }
    const auto arrived = [&](const std::vector<unsigned char> &far_secret,
                             const std::vector<std::pair<const Dsv41StateImage *, uint64_t>> &offers,
                             std::string &far_lines, const std::string &keep = "") {
        int far_said[2];
        if (pipe(far_said) != 0) {
            fail("no pipe for the far end's lines");
        }
        uint16_t port = 0;
        const int listener = dsv41_handoff_listen(dsv41_handoff_loopback("127.0.0.1:0"), port);
        std::atomic<bool> quit{false};
        std::thread far(
            [&] { dsv41_handoff_arrivals({7}, limits, far_secret, listener, quit, far_said[1], keep, false); });
        std::vector<Dsv41HandoffError> errors;
        for (const auto &[offered, nonce] : offers) {
            errors.push_back(dsv41_handoff_send_state(
                                 *offered, rules, dsv41_handoff_loopback("127.0.0.1:" + std::to_string(port)), nonce)
                                 .error);
        }
        quit = true;
        far.join();
        close(listener);
        close(far_said[1]);
        far_lines = dsv41_handoff_pipe_text(far_said[0], 8192u);
        return errors;
    };
    const auto attached_line = [&](const Dsv41StateImage &of) {
        return "under nonce 7: " + std::to_string(of.record.positions) + " ids and " + std::to_string(of.bytes.size()) +
               " B of parts, sha256 " +
               Sha256::hex(dsv41_handoff_state_hash(of.record, of.bytes.data(), of.bytes.size(), of.ids.data()));
    };
    std::string far_lines, other_lines;
    if (arrived(secret, {{&image, 7}, {&flat, 7}, {&flat, 8}}, far_lines) !=
            std::vector<Dsv41HandoffError>{Dsv41HandoffError::none, Dsv41HandoffError::none,
                                           Dsv41HandoffError::no_room} ||
        far_lines.find(attached_line(image)) == std::string::npos ||
        far_lines.find(attached_line(flat)) == std::string::npos ||
        far_lines.find("a state offered under nonce 8 refused: no room expects it") == std::string::npos) {
        fail("the far end with no device does not attach two states in turn under its nonce, each line's hash the "
             "sender's, or does not refuse a nonce it does not hold no_room");
    }
    if (arrived(other, {{&image, 7}}, other_lines) != std::vector<Dsv41HandoffError>{Dsv41HandoffError::auth} ||
        other_lines.find("attached") != std::string::npos) {
        fail("the far end with no device, under another secret, does not refuse a state auth");
    }
    // A far end that keeps: each attached state lies under its ids' hash and reads back the sender's; one that
    // does not keep left the directory empty.
    const bool unkept = std::filesystem::is_empty(kept_under);
    std::string kept_lines;
    const bool sent = arrived(secret, {{&image, 7}, {&flat, 7}}, kept_lines, kept_under) ==
                      std::vector<Dsv41HandoffError>{Dsv41HandoffError::none, Dsv41HandoffError::none};
    const bool kept = sent && dsv41_same_state(dsv41_read_state(dsv41_handoff_kept(kept_under, odd)), odd) &&
                      dsv41_same_state(dsv41_read_state(dsv41_handoff_kept(kept_under, even)), even);
    // A floored state through the far end: its rings at a position that is no floor refused by the mapping's text,
    // the state then attached and kept as the sender's.
    const Dsv41StateImage unfloored = part_of([](Dsv41HandoffRecord &r) { r.ring_layers = 20; });
    std::string floored_lines;
    const bool floored_sent = arrived(secret, {{&unfloored, 7}, {&floored_image, 7}}, floored_lines, kept_under) ==
                              std::vector<Dsv41HandoffError>{Dsv41HandoffError::no_room, Dsv41HandoffError::none};
    const bool floored_kept =
        floored_sent &&
        floored_lines.find("a state offered under nonce 7 refused: 20 window rings, the layers' before the last "
                           "source's, at position 3071: a floor that is not a multiple of 16") != std::string::npos &&
        floored_lines.find(attached_line(floored_image)) != std::string::npos &&
        dsv41_same_state(dsv41_read_state(dsv41_handoff_kept(kept_under, floored)), floored);
    std::filesystem::remove_all(kept_under);
    if (!unkept || !kept) {
        fail("a far end that keeps does not leave each attached state under its ids' hash, or one that does not "
             "keep wrote a file");
    }
    if (!floored_kept) {
        fail("a floored state's rings at a position that is no floor are not refused no_room by the mapping's text, "
             "or the floored state is not attached and kept as the sender's");
    }
    std::printf("dsv41 handoff state test: the shape %u sources, %u shards, %u layers, %u drafter rings, %u pairs, "
                "pages of %u and %u B, rings of %u B, pairs of %u B; a state of %u ids is %zu B of parts in %zu "
                "units, there and back and through the pump on loopback\n",
                shape.sources, shape.shards, shape.layers, shape.drafter_rings, shape.pairs, shape.page_bytes,
                shape.index_page_bytes, shape.ring_bytes, shape.pair_bytes, image.record.positions, image.bytes.size(),
                dsv41_handoff_state_units(image.record, shape, image.bytes.data()).size());
    std::printf("dsv41 handoff state test: a floored state of %u rings at %u is %zu B of parts in %zu units, there "
                "and back and through a far end that keeps; refused at 3071 and at 3073, with 21 rings and with 8\n",
                floored_image.record.ring_layers, floored_image.record.positions - 1u, floored_image.bytes.size(),
                dsv41_handoff_state_units(floored_image.record, shape, floored_image.bytes.data()).size());
}

// The image sent to the receiver that listens on `to` under `nonce` (dsv41_handoff_send_state), and the send's line
// on standard output: counts, the state's hash and times, no id. `packed_s`: the seconds its caller took to read
// or make the state and pack it. Returns the receiver's word.
Dsv41HandoffError dsv41_handoff_send_said(const Dsv41StateImage &image, const Dsv41HandoffRules &rules,
                                          const sockaddr_in &to, uint64_t nonce, double packed_s) {
    const Dsv41StateSent sent = dsv41_handoff_send_state(image, rules, to, nonce);
    if (image.record.cached != 0u) {
        std::printf("dsv41 state send: a delta onto %u positions its receiver keeps, of the state it said sha256 %s "
                    "of\n",
                    image.record.cached, Sha256::hex(std::to_array(image.record.base_hash)).c_str());
    }
    std::printf(
        "dsv41 state send: %u ids and %zu B of parts, sha256 %s: read and packed in %.3f s; %" PRIu64 " B in %" PRIu64
        " frames carried in %.3f s from the connect to the receiver's word, %.1f MB/s: "
        "%s\n",
        image.record.positions, image.bytes.size(),
        Sha256::hex(dsv41_handoff_state_hash(image.record, image.bytes.data(), image.bytes.size(), image.ids.data()))
            .c_str(),
        packed_s, sent.size.bytes, sent.size.parts, sent.seconds, double(sent.size.bytes) / 1e6 / sent.seconds,
        sent.error == Dsv41HandoffError::none ? "attached" : dsv41_handoff_error_name(sent.error));
    return sent.error;
}

// A command's flags from argument `first` on: each of `flags` once, with its value. False: another word, a flag
// twice or one with no value.
bool dsv41_handoff_flags(int argc, char **argv, int first,
                         const std::vector<std::pair<const char *, std::string *>> &flags) {
    bool known = (argc - first) % 2 == 0;
    for (int i = first; known && i < argc; i += 2) {
        const auto flag = std::find_if(flags.begin(), flags.end(), [&](const auto &each) {
            return std::string_view(argv[i]) == each.first && each.second->empty();
        });
        known = flag != flags.end();
        if (known) {
            *flag->second = argv[i + 1];
        }
    }
    return known;
}

// dsv41-state-send's --said as written into `hash`: a SHA-256 in hex, what a receiver said of a state.
void dsv41_said_of(const std::string &text, uint8_t *hash) {
    bool hex = text.size() == 64u;
    for (size_t i = 0; hex && i < 32u; ++i) {
        const char *digits = text.data() + 2u * i;
        const auto parsed = std::from_chars(digits, digits + 2, hash[i], 16);
        hex = parsed.ec == std::errc() && parsed.ptr == digits + 2;
    }
    if (!hex) {
        throw std::invalid_argument("dsv41 state send: --said `" + text + "` is no SHA-256 in hex, 64 digits");
    }
}

// dsv41-state-send's --cached as written: a count of positions, not 0.
uint32_t dsv41_cached_of(const std::string &text) {
    uint32_t cached = 0;
    const auto parsed = std::from_chars(text.data(), text.data() + text.size(), cached);
    if (parsed.ec != std::errc() || parsed.ptr != text.data() + text.size() || cached == 0u) {
        throw std::invalid_argument("dsv41 state send: --cached `" + text +
                                    "` is no count of held positions: a decimal number, not 0");
    }
    return cached;
}

// Set by the signal that ends dsv41-state-arrive.
std::atomic<bool> dsv41_state_arrive_quit{false};

} // namespace

// dsv41_handoff_state_rules under a limits' file and a secret's file, the secret's bytes in `secret`, with no log.
Dsv41HandoffRules dsv41_handoff_file_rules(const std::string &limits_file, const std::string &secret_file,
                                           std::vector<unsigned char> &secret) {
    secret = dsv41_handoff_secret_file(secret_file);
    return dsv41_handoff_state_rules(dsv41_handoff_limits_file(limits_file), secret, -1);
}

// tt-lab dsv41-state-send STATE_DIR --to 127.0.0.1:PORT --nonce N --secret FILE --limits FILE [--base BASE_DIR
// --cached C [--said HASH]]: the state under STATE_DIR (tools/dsv41_state.py's files) read as the lay reads it, or a
// test's made state (dsv41_send_state), sent to the receiver that listens there, under the nonce that names it to
// that receiver; with --base as a delta onto the state under BASE_DIR (dsv41_handoff_delta_image), which the
// receiver holds under the hash --said where that state itself went there as a delta. No device.
int dsv41_state_send_main(int argc, char **argv) {
    try {
        std::string to, nonce_text, secret_path, limits_path, base, cached_text, said;
        const bool known = (argc == 11 || argc == 15 || argc == 17) &&
                           dsv41_handoff_flags(argc, argv, 3,
                                               {{"--to", &to},
                                                {"--nonce", &nonce_text},
                                                {"--secret", &secret_path},
                                                {"--limits", &limits_path},
                                                {"--base", &base},
                                                {"--cached", &cached_text},
                                                {"--said", &said}}) &&
                           (argc >= 15) == !base.empty() && base.empty() == cached_text.empty() &&
                           (argc == 17) == !said.empty();
        if (!known) {
            std::fprintf(
                stderr,
                "usage: tt-lab dsv41-state-send STATE_DIR --to 127.0.0.1:PORT --nonce N --secret FILE --limits FILE\n"
                "       [--base BASE_DIR --cached C [--said HASH]]\n"
                "  The state under STATE_DIR (or, a test's, @made:POSITIONS:SEED: mixed bytes of that many ids) to\n"
                "  the receiver that listens there (tt-lab dsv41-serve --device, its\n"
                "  launch's line with --arrive-listen). N: the nonce the receiver expects the state under, its\n"
                "  table's `CHIP USER @handoff:N`, in decimal and not 0. FILE of --secret: 32 bytes or more, the\n"
                "  receiver's. FILE of --limits: the hand-off's 13 limits, NAME=VALUE a line, the receiver's\n"
                "  frame_bytes. With --base the state goes as a delta onto the state under BASE_DIR, which the\n"
                "  receiver keeps in the nonce's room from a send of it whole: the lists past the state's first C\n"
                "  positions, whole 64s that both states hold alike, with every ring. Where the receiver took the\n"
                "  base as a delta too, --said gives the SHA-256 that send's line printed of it, 64 hex digits.\n"
                "  Standard output: counts, a hash and times, no id.\n");
            return 2;
        }
        const auto began = std::chrono::steady_clock::now();
        const sockaddr_in at = dsv41_handoff_loopback(to);
        const uint64_t nonce = dsv41_nonce_of(nonce_text);
        const std::vector<unsigned char> secret = dsv41_handoff_secret_file(secret_path);
        const Dsv41HandoffRules rules =
            dsv41_handoff_state_rules(dsv41_handoff_limits_file(limits_path), secret, STDERR_FILENO);
        const Dsv41StateImage whole = dsv41_handoff_state_image(dsv41_send_state(argv[2]));
        Dsv41StateImage image =
            base.empty() ? whole
                         : dsv41_handoff_delta_image(whole, dsv41_handoff_state_image(dsv41_send_state(base)),
                                                     dsv41_cached_of(cached_text));
        if (!said.empty()) {
            dsv41_said_of(said, image.record.base_hash);
        }
        const double read_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count();
        return dsv41_handoff_send_said(image, rules, at, nonce, read_s) == Dsv41HandoffError::none ? 0 : 1;
    } catch (const std::exception &error) {
        std::fprintf(stderr, "error: %s\n", error.what());
        return 1;
    }
}

// tt-lab dsv41-state-arrive --listen 127.0.0.1:PORT --secret FILE --limits FILE --nonces N[,N...]: the far end of a
// hand-off with no device (dsv41_handoff_arrivals), until SIGTERM or SIGINT: what `tt-lab dsv41-state-send` and the
// prefill Galaxy's make command are shown against before a decode Galaxy takes their states. Host only.
int dsv41_state_arrive_main(int argc, char **argv) {
    try {
        // --images (last, a test's alone): the rooms take a state that holds an image's rows, a tail's among them.
        const bool images = argc > 2 && std::string(argv[argc - 1]) == "--images";
        argc -= images ? 1 : 0;
        std::string listen, secret_path, limits_path, nonces, keep;
        const bool known = (argc == 10 || argc == 12) &&
                           dsv41_handoff_flags(argc, argv, 2,
                                               {{"--listen", &listen},
                                                {"--secret", &secret_path},
                                                {"--limits", &limits_path},
                                                {"--nonces", &nonces},
                                                {"--keep", &keep}}) &&
                           (argc == 10) == keep.empty();
        if (!known) {
            std::fprintf(
                stderr,
                "usage: tt-lab dsv41-state-arrive --listen 127.0.0.1:PORT --secret FILE --limits FILE "
                "--nonces N[,N...] [--keep DIR] [--images]\n"
                "  A receiver of states with no device behind it: a room of host memory a nonce, a connection at a\n"
                "  time. Standard output: the port it listens on (PORT 0: one the system picks), then a line a\n"
                "  state attached or refused, with counts, its nonce and the receiver's SHA-256 of the state it\n"
                "  holds, no id; an attached state's room keeps it for a delta under its nonce and takes the next\n"
                "  state under it, a whole one behind a wipe.\n"
                "  FILE of --secret: 32 bytes or more, the sender's. FILE of --limits: the hand-off's 13 limits.\n"
                "  Nothing of a state is written to a file, but with --keep DIR, a test's alone and never a\n"
                "  serving host's (it writes a prompt's state to a disk): each attached state is then written\n"
                "  under DIR/HASH as state.bin, which `tt-lab dsv41-state-send DIR/HASH` sends again; HASH is the\n"
                "  SHA-256 of the state's ids as 32-bit little-endian words, in hex. With --images, last, its rooms\n"
                "  take a state that holds an image's rows, tail rows among them, as a decode server's under\n"
                "  --arrive-images. Ends at SIGTERM or SIGINT.\n");
            return 2;
        }
        std::vector<uint64_t> expected;
        std::stringstream list(nonces);
        for (std::string nonce; std::getline(list, nonce, ',');) {
            expected.push_back(dsv41_nonce_of(nonce));
        }
        const std::vector<unsigned char> secret = dsv41_handoff_secret_file(secret_path);
        const Dsv41HandoffLimits limits = dsv41_handoff_limits_file(limits_path);
        uint16_t port = 0;
        const int listener = dsv41_handoff_listen(dsv41_handoff_loopback(listen), port);
        for (int signal : {SIGTERM, SIGINT}) {
            std::signal(signal, [](int) { dsv41_state_arrive_quit = true; });
        }
        std::printf("dsv41 state arrive: listening on 127.0.0.1:%u, %zu rooms of %" PRIu64 " B\n", unsigned(port),
                    expected.size(), limits.state_bytes);
        std::fflush(stdout);
        dsv41_handoff_arrivals(expected, limits, secret, listener, dsv41_state_arrive_quit, STDOUT_FILENO, keep,
                               images);
        close(listener);
        return 0;
    } catch (const std::exception &error) {
        std::fprintf(stderr, "error: %s\n", error.what());
        return 1;
    }
}

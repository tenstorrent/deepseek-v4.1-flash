// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// DeepSeek V4.1 Flash prefill: a turn's rows by layer, the pass composer, and the check that
// a run of passes leaves the state token-by-token decode would. Host only.
#pragma once

#include "decode/dsv41.h"

#include <array>
#include <cstdint>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

// The release's layer schedule (config.json): the index layers scan and select, the first TT_DSV41_PF_SOURCES of them
// sources with their own entries; a layer before the first attends its window only, any other the selections of the
// last index layer at or before it. The last source is the decoder's first layer.
#define TT_DSV41_PF_LAYERS 40u
#define TT_DSV41_PF_SOURCES 4u
constexpr std::array<uint32_t, 8> dsv41_pf_index_layers = {2u, 8u, 14u, 20u, 24u, 28u, 32u, 36u};
constexpr uint32_t dsv41_pf_decoder = dsv41_pf_index_layers[TT_DSV41_PF_SOURCES - 1u];
// The layers whose outputs on a turn's last window the drafter may need (the hc means into layers 37-39; open until
// DSpark's forward is read): the schedule holds them to the hand-off.
constexpr std::array<uint32_t, 3> dsv41_pf_drafter_layers = {36u, 37u, 38u};

// How many index layers lie at or before layer l.
constexpr uint32_t dsv41_pf_indexed(uint32_t l) {
    uint32_t n = 0;
    for (uint32_t i : dsv41_pf_index_layers) {
        n += i <= l ? 1u : 0u;
    }
    return n;
}
constexpr bool dsv41_pf_window_layer(uint32_t l) {
    return dsv41_pf_indexed(l) == 0u;
}
// The index layer whose selections layer l attends, and the source whose entries they are.
constexpr uint32_t dsv41_pf_index_layer(uint32_t l) {
    return dsv41_pf_index_layers[dsv41_pf_indexed(l) - 1u];
}
constexpr uint32_t dsv41_pf_source(uint32_t l) {
    const uint32_t n = dsv41_pf_indexed(l);
    return (n < TT_DSV41_PF_SOURCES ? n : TT_DSV41_PF_SOURCES) - 1u;
}
constexpr bool dsv41_pf_source_layer(uint32_t l) {
    return !dsv41_pf_window_layer(l) && dsv41_pf_index_layer(l) == l && dsv41_pf_indexed(l) <= TT_DSV41_PF_SOURCES;
}

// A turn prefills positions [begin, end) of a stream whose state is exact at begin; decode takes position `end` as
// its first row. Layer l writes the window rows of [kv, end) and runs whole (attention and MoE) on [full, end).
// Below the decoder that is every row. A decoder layer's outputs reach later rows only through the next layer's
// window, so the last layer attends nothing here, the one below it is whole on the last TT_DSV41_WINDOW rows, and
// each layer further down on TT_DSV41_WINDOW - 1 rows more (its cone). A decoder layer's window rows start where
// the layer below must be exact: that layer's cone. The decoder's source writes its entries on every row.
struct Dsv41PfRows {
    uint32_t kv, full, end;
};
constexpr uint32_t dsv41_pf_cone(uint32_t l) {
    return TT_DSV41_WINDOW + (TT_DSV41_WINDOW - 1u) * (TT_DSV41_PF_LAYERS - 2u - l);
}
// Where the rows that need layer l's exact output begin, from the last encoder layer on.
constexpr uint32_t dsv41_pf_tail(uint32_t begin, uint32_t end, uint32_t l) {
    if (l + 1u == TT_DSV41_PF_LAYERS) {
        return end;
    }
    return end - begin > dsv41_pf_cone(l) ? end - dsv41_pf_cone(l) : begin;
}
constexpr Dsv41PfRows dsv41_pf_rows(uint32_t begin, uint32_t end, uint32_t l) {
    if (l < dsv41_pf_decoder) {
        return {begin, begin, end};
    }
    return {dsv41_pf_tail(begin, end, l - 1u), dsv41_pf_tail(begin, end, l), end};
}
static_assert(dsv41_pf_rows(0u, 100000u, dsv41_pf_decoder).full == 100000u - 2414u &&
              dsv41_pf_rows(0u, 100000u, dsv41_pf_decoder).kv == 100000u - 2541u &&
              dsv41_pf_rows(0u, 100000u, TT_DSV41_PF_LAYERS - 1u).kv == 100000u - TT_DSV41_WINDOW);

// What is exact of a stream while passes run: each layer's window rows [ring_lo, ring_hi), the outputs still held
// of its rows [out_lo, out_hi), and each source's entries of the positions below `entries`.
struct Dsv41PfExact {
    std::array<uint32_t, TT_DSV41_PF_LAYERS> ring_lo, ring_hi, out_lo, out_hi;
    std::array<uint32_t, TT_DSV41_PF_SOURCES> entries;
};

// A stream at `position`, from a snapshot of its rings there (or new, at 0).
inline Dsv41PfExact dsv41_pf_snapshot(uint32_t position) {
    Dsv41PfExact x;
    x.ring_lo.fill(position < TT_DSV41_WINDOW ? 0u : position - TT_DSV41_WINDOW);
    x.ring_hi.fill(position);
    x.out_lo.fill(position);
    x.out_hi.fill(position);
    x.entries.fill(position);
    return x;
}

[[noreturn]] inline void dsv41_pf_fail(uint32_t l, uint32_t begin, uint32_t end, const char *what) {
    throw std::runtime_error("dsv41 prefill: layer " + std::to_string(l) + " on rows [" + std::to_string(begin) + ", " +
                             std::to_string(end) + "): " + what);
}

inline bool dsv41_pf_held(const Dsv41PfExact &x, uint32_t l, uint32_t begin, uint32_t end) {
    return x.out_lo[l] <= begin && end <= x.out_hi[l];
}

inline void dsv41_pf_need_input(const Dsv41PfExact &x, uint32_t l, uint32_t begin, uint32_t end) {
    if (l && !dsv41_pf_held(x, l - 1u, begin, end)) {
        dsv41_pf_fail(l, begin, end, "an input that is not exact");
    }
}

// Layer l writes the window rows of [begin, end) from its input.
inline void dsv41_pf_write_window(Dsv41PfExact &x, uint32_t l, uint32_t begin, uint32_t end) {
    if (begin >= end) {
        return;
    }
    dsv41_pf_need_input(x, l, begin, end);
    if (begin < x.ring_hi[l]) {
        dsv41_pf_fail(l, begin, end, "window rows written twice");
    }
    if (begin > x.ring_hi[l]) {
        x.ring_lo[l] = begin;
    }
    x.ring_hi[l] = end;
}

// Source layer l writes the entries of [begin, end) from its input.
inline void dsv41_pf_write_entries(Dsv41PfExact &x, uint32_t l, uint32_t begin, uint32_t end) {
    dsv41_pf_need_input(x, l, begin, end);
    uint32_t &entries = x.entries[dsv41_pf_source(l)];
    if (!dsv41_pf_source_layer(l) || begin != entries) {
        dsv41_pf_fail(l, begin, end, "entries that do not follow a source's last");
    }
    entries = end;
}

// Layer l runs whole on [begin, end): its rows' windows, entries and selections must be exact, and it leaves their
// outputs.
inline void dsv41_pf_attend(Dsv41PfExact &x, uint32_t l, uint32_t begin, uint32_t end) {
    if (begin >= end) {
        return;
    }
    dsv41_pf_need_input(x, l, begin, end);
    const uint32_t window = begin < TT_DSV41_WINDOW ? 0u : begin + 1u - TT_DSV41_WINDOW;
    if (x.ring_hi[l] != end || x.ring_lo[l] > window) {
        dsv41_pf_fail(l, begin, end, "window rows missing");
    }
    if (!dsv41_pf_window_layer(l)) {
        const uint32_t index = dsv41_pf_index_layer(l);
        if (x.entries[dsv41_pf_source(l)] < end) {
            dsv41_pf_fail(l, begin, end, "entries missing");
        }
        if (index != l && !dsv41_pf_held(x, index, begin, end)) {
            dsv41_pf_fail(l, begin, end, "rows without their index layer's selections");
        }
        if (l > dsv41_pf_decoder && !dsv41_pf_held(x, dsv41_pf_decoder, begin, end)) {
            dsv41_pf_fail(l, begin, end, "rows without their candidates");
        }
    }
    if (begin != x.out_hi[l]) {
        x.out_lo[l] = begin;
    }
    x.out_hi[l] = end;
}

// The stream's rows [begin, end) leave an encoder pass: a ring keeps its last TT_DSV41_WINDOW rows, and of the
// outputs only the last encoder layer's from `parked` on stay (for the tail), after those parked before.
inline void dsv41_pf_leave_pass(Dsv41PfExact &x, uint32_t begin, uint32_t end, uint32_t parked) {
    for (uint32_t l = 0; l < dsv41_pf_decoder; ++l) {
        const bool last = l + 1u == dsv41_pf_decoder;
        x.out_lo[l] = !last ? end : parked == begin ? x.out_lo[l] : parked;
        const uint32_t oldest = x.ring_hi[l] < TT_DSV41_WINDOW ? 0u : x.ring_hi[l] - TT_DSV41_WINDOW;
        x.ring_lo[l] = x.ring_lo[l] > oldest ? x.ring_lo[l] : oldest;
    }
}

// A turn [begin, end) hands off: every ring whole at end, every source's entries to end, the drafter's layers'
// outputs of the turn's last window. The stream is then a snapshot at end.
inline void dsv41_pf_hand_off(Dsv41PfExact &x, uint32_t begin, uint32_t end) {
    const uint32_t window = end < TT_DSV41_WINDOW ? 0u : end - TT_DSV41_WINDOW;
    for (uint32_t l = 0; l < TT_DSV41_PF_LAYERS; ++l) {
        if (x.ring_hi[l] != end || x.ring_lo[l] > window) {
            dsv41_pf_fail(l, begin, end, "the hand-off's ring is not whole");
        }
    }
    for (uint32_t s = 0; s < TT_DSV41_PF_SOURCES; ++s) {
        if (x.entries[s] != end) {
            dsv41_pf_fail(dsv41_pf_index_layers[s], begin, end, "the hand-off's entries do not reach its end");
        }
    }
    for (uint32_t l : dsv41_pf_drafter_layers) {
        if (!dsv41_pf_held(x, l, begin > window ? begin : window, end)) {
            dsv41_pf_fail(l, begin, end, "the hand-off lacks the drafter's inputs");
        }
    }
    x = dsv41_pf_snapshot(end);
}

// A turn: positions [begin, end) of stream `stream`, whose caches live on chip `owner`. A stream's turns are
// submitted in order, each beginning where the last ended (its snapshot).
struct Dsv41PfTurn {
    uint32_t stream, owner, begin, end;
};
// A turn's rows [begin, end) in an encoder pass.
struct Dsv41PfPiece {
    uint32_t turn, begin, end;
};
// Which waiting turn an encoder pass takes first: the oldest, or the one with the fewest rows left.
enum Dsv41PfOrder : uint8_t {
    DSV41_PF_OLDEST,
    DSV41_PF_SHORTEST,
};
// A pass holds at most pass_rows rows, owner_rows of them on one chip, block_rows in one block and turn_rows of one
// turn, its turns taken in `order`.
struct Dsv41PfConfig {
    uint32_t pass_rows, owner_rows, block_rows, turn_rows;
    Dsv41PfOrder order;
};

enum Dsv41PfStage : uint8_t {
    DSV41_PF_ENCODING,
    DSV41_PF_ENCODED,
    DSV41_PF_HANDED_OFF,
};

struct Dsv41PfComposer {
    Dsv41PfConfig config;
    std::vector<Dsv41PfTurn> turns;
    // Each turn's next row to encode, its stage, and the turn of its stream before it (itself: none).
    std::vector<uint32_t> next, before;
    std::vector<Dsv41PfStage> stage;
    // Each stream's last turn, the turns still encoding in the passes' order (dsv41_pf_waiting) and the oldest turn
    // not handed off.
    std::vector<uint32_t> last;
    std::set<std::pair<uint32_t, uint32_t>> waiting;
    uint32_t unswept = 0;
};

inline uint32_t dsv41_pf_block(uint32_t owner) {
    return owner / TT_DSV41_BLOCK_CHIPS;
}

// A turn still encoding as the passes order them: by its rows left under DSV41_PF_SHORTEST, then by age.
inline std::pair<uint32_t, uint32_t> dsv41_pf_waiting(const Dsv41PfComposer &c, uint32_t turn) {
    return {c.config.order == DSV41_PF_SHORTEST ? c.turns[turn].end - c.next[turn] : 0u, turn};
}

inline uint32_t dsv41_pf_submit(Dsv41PfComposer &c, const Dsv41PfTurn &t) {
    if (!c.config.pass_rows || !c.config.owner_rows || !c.config.block_rows || !c.config.turn_rows) {
        throw std::runtime_error("dsv41 prefill: a pass bound of no rows");
    }
    if (t.begin >= t.end || t.owner >= TT_EP32_CHIPS) {
        throw std::runtime_error("dsv41 prefill: a turn of rows [" + std::to_string(t.begin) + ", " +
                                 std::to_string(t.end) + ") on chip " + std::to_string(t.owner));
    }
    const uint32_t turn = uint32_t(c.turns.size());
    if (t.stream >= c.last.size()) {
        c.last.resize(t.stream + 1u, UINT32_MAX);
    }
    const uint32_t before = c.last[t.stream];
    if (before != UINT32_MAX && (c.turns[before].end != t.begin || c.turns[before].owner != t.owner)) {
        throw std::runtime_error("dsv41 prefill: stream " + std::to_string(t.stream) + "'s turn begins at " +
                                 std::to_string(t.begin) + " on chip " + std::to_string(t.owner) +
                                 ", off its last turn's snapshot");
    }
    c.turns.push_back(t);
    c.next.push_back(t.begin);
    c.before.push_back(before == UINT32_MAX ? turn : before);
    c.stage.push_back(DSV41_PF_ENCODING);
    c.last[t.stream] = turn;
    c.waiting.insert(dsv41_pf_waiting(c, turn));
    return turn;
}

// The next encoder pass (the layers below the decoder, then its source's entries): the waiting turns' next rows in
// the config's order, a piece a turn, within the pass's bounds. A turn waits for its stream's turn before it to hand
// off.
inline std::vector<Dsv41PfPiece> dsv41_pf_encoder_pass(Dsv41PfComposer &c) {
    std::vector<Dsv41PfPiece> pieces;
    std::array<uint32_t, TT_EP32_CHIPS> owner_rows{};
    std::array<uint32_t, TT_EP32_CHIPS / TT_DSV41_BLOCK_CHIPS> block_rows{};
    uint32_t room = c.config.pass_rows, owners = TT_EP32_CHIPS;
    for (auto at = c.waiting.begin(); at != c.waiting.end() && room && owners; ++at) {
        const uint32_t turn = at->second;
        const Dsv41PfTurn &t = c.turns[turn];
        if (c.before[turn] != turn && c.stage[c.before[turn]] != DSV41_PF_HANDED_OFF) {
            continue;
        }
        uint32_t &on_owner = owner_rows[t.owner], &in_block = block_rows[dsv41_pf_block(t.owner)];
        uint32_t rows = t.end - c.next[turn];
        rows = rows < room ? rows : room;
        rows = rows < c.config.owner_rows - on_owner ? rows : c.config.owner_rows - on_owner;
        rows = rows < c.config.block_rows - in_block ? rows : c.config.block_rows - in_block;
        rows = rows < c.config.turn_rows ? rows : c.config.turn_rows;
        if (!rows) {
            continue;
        }
        pieces.push_back({turn, c.next[turn], c.next[turn] + rows});
        room -= rows;
        on_owner += rows;
        in_block += rows;
        owners -= on_owner == c.config.owner_rows ? 1u : 0u;
    }
    for (const Dsv41PfPiece &p : pieces) {
        c.waiting.erase(dsv41_pf_waiting(c, p.turn));
        c.next[p.turn] = p.end;
        if (p.end == c.turns[p.turn].end) {
            c.stage[p.turn] = DSV41_PF_ENCODED;
            continue;
        }
        c.waiting.insert(dsv41_pf_waiting(c, p.turn));
    }
    return pieces;
}

// Where a piece's parked rows begin: the last encoder layer's outputs the tail reads.
inline uint32_t dsv41_pf_parked(const Dsv41PfTurn &t, const Dsv41PfPiece &p) {
    const uint32_t tail = dsv41_pf_tail(t.begin, t.end, dsv41_pf_decoder - 1u);
    return tail > p.begin ? (tail < p.end ? tail : p.end) : p.begin;
}

// The next tail sweep (the decoder's layers in order, each over its rows of every turn in it): the encoded turns, in
// order, while the decoder's first layer is whole on at most `rows` rows of them (one turn at least). They hand off.
inline std::vector<uint32_t> dsv41_pf_tail_sweep(Dsv41PfComposer &c, uint32_t rows) {
    std::vector<uint32_t> swept;
    uint32_t held = 0;
    while (c.unswept < c.turns.size() && c.stage[c.unswept] == DSV41_PF_HANDED_OFF) {
        ++c.unswept;
    }
    for (uint32_t turn = c.unswept; turn < c.turns.size(); ++turn) {
        if (c.stage[turn] != DSV41_PF_ENCODED) {
            continue;
        }
        const Dsv41PfTurn &t = c.turns[turn];
        held += t.end - dsv41_pf_rows(t.begin, t.end, dsv41_pf_decoder).full;
        if (!swept.empty() && held > rows) {
            break;
        }
        swept.push_back(turn);
        c.stage[turn] = DSV41_PF_HANDED_OFF;
    }
    return swept;
}

// An encoder pass on its streams' states (`exact` by stream): throws unless it is exact.
inline void dsv41_pf_check_encoder(const Dsv41PfComposer &c, const std::vector<Dsv41PfPiece> &pieces,
                                   std::vector<Dsv41PfExact> &exact) {
    for (const Dsv41PfPiece &p : pieces) {
        const Dsv41PfTurn &t = c.turns[p.turn];
        Dsv41PfExact &x = exact[t.stream];
        for (uint32_t l = 0; l < dsv41_pf_decoder; ++l) {
            dsv41_pf_write_window(x, l, p.begin, p.end);
            if (dsv41_pf_source_layer(l)) {
                dsv41_pf_write_entries(x, l, p.begin, p.end);
            }
            dsv41_pf_attend(x, l, p.begin, p.end);
        }
        dsv41_pf_write_entries(x, dsv41_pf_decoder, p.begin, p.end);
        dsv41_pf_leave_pass(x, p.begin, p.end, dsv41_pf_parked(t, p));
    }
}

// A tail sweep and its turns' hand-offs, likewise. `rows_of` gives a turn's rows of a layer (dsv41_pf_rows).
template<typename Rows>
void dsv41_pf_check_tail(const Dsv41PfComposer &c, const std::vector<uint32_t> &swept, std::vector<Dsv41PfExact> &exact,
                         const Rows &rows_of) {
    for (uint32_t turn : swept) {
        const Dsv41PfTurn &t = c.turns[turn];
        Dsv41PfExact &x = exact[t.stream];
        for (uint32_t l = dsv41_pf_decoder; l < TT_DSV41_PF_LAYERS; ++l) {
            const Dsv41PfRows r = rows_of(t.begin, t.end, l);
            dsv41_pf_write_window(x, l, r.kv, r.end);
            dsv41_pf_attend(x, l, r.full, r.end);
        }
        dsv41_pf_hand_off(x, t.begin, t.end);
    }
}

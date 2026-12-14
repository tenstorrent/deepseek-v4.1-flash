// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// The in-place prefill as a maker: what a prefill server runs on a
// Galaxy's host where the few-homes prefill's server runs dsv41_prefill_serve_run. The Galaxy is opened once on its
// load and a prompt's ids make its state a call of the maker: the state a decode server takes, floored (the rings
// of the layers before the last source's, the sources' lists to its end), as the pipeline's maker leaves one
// (Dsv41PfMake).
// Included by tt_backend.cpp after tt_dsv41_prefill_make.cpp.

// A load's inputs: the release's weights' share files, the experts' heat table, and the chains a chip streams at
// once, which a serve line names: a load without it is refused. And the milliseconds a posted chunk's laps are
// waited for before the make fails, and the model's layers whose weights the chips hold, the encoder's or more
// (NpfInplaceRun's laid), each named alike, the ends a session keeps inside its prompts at the most (0: none), the
// positions between the ends a make's chunk leaves, whole homes' rows (npf_inplace_fork_rows_fit), and the places
// of the one pool all the sessions' kept ends lie in (--fork-bytes' whole ends). Then a
// test's two (NpfInplaceRun's post_laps and idle_laps): the laps of a post, 0 for a make's chunk in one, and the
// idle laps a chunk of the programs' table holds. Last, the image rows a prompt holds at the most (NpfInplaceRun's
// image_rows; 0: prompts of text alone).
struct NpfInplaceAsk {
    std::string shares, heat;
    uint32_t at_once = 0, chunk_ms = 0, laid = 0, forks = 0, fork_rows = 0, fork_places = 0, post_laps = 0,
             idle_laps = 0, image_rows = 0;
};

// The window rings a made state holds at the least, the layers' from 0 on: the encoder's, a floored state. A make
// whose posts named every upper lap leaves a ring of every layer of the model (npf_inplace_made_state_rings).
constexpr uint32_t npf_inplace_made_rings = npf_pipe_max_layers;
// A make's new positions are a chunk's at the most: every chip of the Galaxy a home of its rows.
constexpr uint32_t npf_inplace_make_most = TT_EP32_CHIPS * TT_NPF_ENGRAM_HOME_ROWS;
// A request's state is this many chunks at the most, the model's context of 1,048,576 positions. The run's RoPE
// tables are laid for their positions and a chunk more, a posted run's reach (NpfInplaceRun's request_chunks), in
// the map's place for a kind's table, and a slot of the request's lists holds that reach's entries.
constexpr uint32_t npf_inplace_make_chunks = npf_inplace_request_chunks;
static_assert(npf_inplace_make_most == npf_inplace_chunk_rows &&
              (npf_inplace_make_chunks + 1u) * npf_inplace_make_most <= npf_inplace_rope_positions &&
              (npf_inplace_make_chunks + 1u) * npf_inplace_make_most <= npf_inplace_slot_positions);
// The last position a make's chunk begins at: a chunk's rows from there end at the reach, the positions a kind's
// RoPE table and a slot of the lists hold. It is a request's most positions, so no chunk of a request begins past
// it, a turn's from its held state's end's floor (npf_start_floor) either.
constexpr uint32_t npf_inplace_make_last_start = npf_inplace_reach_positions - npf_inplace_make_most;
static_assert(npf_inplace_make_last_start + npf_inplace_make_most <= npf_inplace_rope_positions &&
              npf_inplace_make_last_start + npf_inplace_make_most <= npf_inplace_slot_positions &&
              npf_inplace_make_last_start == npf_inplace_make_chunks * npf_inplace_make_most);
// The ends a make's chunk leaves for its session to keep are a whole count of homes' rows apart, a chunk's at the
// most: a layer's ring stays on the chips at a home's first position alone.
constexpr bool npf_inplace_fork_rows_fit(uint32_t fork_rows) {
    return fork_rows != 0u && fork_rows % TT_NPF_ENGRAM_HOME_ROWS == 0u && fork_rows <= npf_inplace_make_most;
}
// The end a make keeps of its chunk next past position `after`: the chunk is from position `start` to the make's end
// `end`, `step` positions lie between ends (--fork-rows), and the first is asked with `after` the start; 0: none
// past it. The ends are the whole counts of the step from position 0 wherever the chunk's first row is a whole
// count of a home's rows, so a request's ends are the same positions whatever its chunks, as the pipeline's turns'
// ends are. The one exception is a turn's chunk whose first row is no such count: a layer's ring is on the chips at
// its homes' first positions alone, and its ends are counted from its own first row. A make's end that is its
// chunk's is kept whatever the step: its rings are the state's, with no read, and it is the end the loop holds a
// request of its tenant behind (dsv41_pf_serve_ahead).
constexpr uint32_t npf_inplace_fork_next(uint32_t start, uint32_t end, uint32_t step, uint32_t after) {
    const uint32_t zero = start % TT_NPF_ENGRAM_HOME_ROWS == 0u ? 0u : start;
    const uint32_t next = zero + ((after - zero) / step + 1u) * step;
    if (next <= end) {
        return next;
    }
    return after < end && end == start + npf_inplace_make_most ? end : 0u;
}
// The ends of a chunk a make reads off the chips at the most with `step` positions between them: those inside it.
constexpr uint32_t npf_inplace_fork_reads(uint32_t step) {
    return (npf_inplace_make_most + step - 1u) / step;
}
// The ends one make leaves its session at the most, `forks` kept a session: its chunk's read off the chips and the
// chunk's own end. The fewest places a server's pool of kept ends holds.
constexpr uint32_t npf_inplace_fork_leaves(uint32_t forks, uint32_t step) {
    return std::min(forks, npf_inplace_fork_reads(step) + 1u);
}
static_assert(npf_inplace_fork_leaves(32u, 768u) == 12u && npf_inplace_fork_leaves(3u, 768u) == 3u &&
              npf_inplace_fork_leaves(0u, 768u) == 0u);
static_assert(npf_inplace_fork_next(0u, 8192u, 768u, 0u) == 768u &&
              npf_inplace_fork_next(0u, 8192u, 768u, 7680u) == 8192u &&
              npf_inplace_fork_next(0u, 8192u, 768u, 8192u) == 0u &&
              npf_inplace_fork_next(0u, 2016u, 768u, 1536u) == 0u &&
              npf_inplace_fork_next(8192u, 16384u, 768u, 8192u) == 8448u &&
              npf_inplace_fork_next(320u, 2016u, 768u, 320u) == 1088u && npf_inplace_fork_reads(256u) == 32u &&
              npf_inplace_fork_reads(768u) == 11u && npf_inplace_fork_reads(8192u) == 1u);
// The server's one run goes round a programs' table of this many chunks, each a make as it is posted: an even
// count (a chunk's carry lies by its parity), and the fewest, so that the table's end is crossed every second make.
constexpr uint32_t npf_inplace_run_chunks = 2u;
// A chunk of that table holds this many upper laps after the encoder's, the model's layers 20 to 39's, where the
// chips hold the weights of `laid` layers, those layers' among them; none where they hold fewer.
constexpr uint32_t npf_inplace_upper_laps = TT_DSV41_BACKBONE_LAYERS - npf_pipe_max_layers;
constexpr uint32_t npf_inplace_laid_upper(uint32_t laid) {
    return laid >= npf_pipe_max_layers + npf_inplace_upper_laps ? npf_inplace_upper_laps : 0u;
}
// The upper laps a make's posts name, of the lay's `laps`: all of them where the make ends its request's prompt (no
// turn of it follows, `more`) from position 0, going on from the chunk before as the chips hold it, or behind a
// held state the host lays with a ring of every layer, an upper layer's carry the state's. None behind a laid state
// without those rings (`bare`).
constexpr uint32_t npf_inplace_make_upper(uint32_t laps, bool more, bool bare) {
    return more || bare ? 0u : laps;
}
static_assert(npf_inplace_make_upper(20u, false, false) == 20u && npf_inplace_make_upper(20u, true, false) == 0u &&
              npf_inplace_make_upper(20u, false, true) == 0u);
// The window rings the state of a make whose posts named `upper` upper laps holds: the encoder's, and with every
// upper lap of the model each layer's, the counts a hand-off's image holds (npf_inplace_hashed_rings).
constexpr uint32_t npf_inplace_made_state_rings(uint32_t upper) {
    return uint32_t(npf_inplace_hashed_rings(npf_inplace_made_rings + upper));
}
// The state a request is handed, of a lay whose chunks hold `upper` upper laps, ends at whole multiples of this
// many positions, by its rings (npf_inplace_state_floor): 16 with no upper lap, a floored state; 4 with the model's,
// a ring of every layer. A make with a turn of its prompt to come ends a chunk, whole multiples of either.
constexpr uint32_t npf_inplace_make_floor(uint32_t upper) {
    return npf_inplace_state_floor(npf_inplace_made_state_rings(upper));
}
static_assert(npf_inplace_make_floor(0u) == 16u && npf_inplace_make_floor(npf_inplace_upper_laps) == 4u &&
              npf_inplace_make_most % npf_inplace_make_floor(0u) == 0u);
// A kept end holds the encoder's rings alone, so a prompt is begun from one only where the upper laps behind it
// read no row before it. A state takes each upper layer's entries from the window's rows before its start floor on
// (npf_end_ring_read: its ring, and the rows a turn begun from it reads). The last layer's there are made of the
// layer before's rows, whose attention reads that layer's entries the window's less one further back, and so on
// down to the first upper layer's entries, made of the encoder's output: this many positions before the start
// floor, the host chain's first row that counts at the encoder's last layer (npf_host_counted_first).
constexpr uint32_t npf_inplace_fork_reach = TT_DSV41_WINDOW + (TT_DSV41_WINDOW - 1u) * (npf_inplace_upper_laps - 1u);
static_assert(npf_inplace_fork_reach == 2541u && npf_inplace_upper_laps == 20u);
// Whether a make to `end` positions behind a session's state of `from` is the start from the kept end the session
// was begun from, at `fork` positions (0: none): the end that far before the make's end's start floor.
constexpr bool npf_inplace_fork_starts(uint32_t fork, uint32_t from, uint32_t end) {
    return fork != 0u && fork == from && npf_start_floor(end) >= from + npf_inplace_fork_reach;
}
static_assert(npf_inplace_fork_starts(768u, 768u, 3328u) && !npf_inplace_fork_starts(768u, 768u, 3324u) &&
              npf_inplace_fork_starts(768u, 768u, 3388u) && !npf_inplace_fork_starts(0u, 0u, 8192u) &&
              !npf_inplace_fork_starts(768u, 2016u, 8192u));
// A start from a kept end runs a cold request's upper laps. Its chunk's first row is the kept end `fork`, a home's
// first and so a unit's, and the rows that count in an upper layer's lap are taken in the chunk's own rows
// (npf_home_reached): they are the cold request's positions where their first is past the chunk's first. A row that
// counts reads its layer's entries the window's rows less one before it at the most, and before `fork` those are
// the carries the start laid zero: none is read where each layer's first row that counts is that many rows into the
// chunk or more. Whether both hold of a make to `end`.
constexpr bool npf_inplace_fork_counts_own(uint32_t fork, uint32_t end) {
    for (uint32_t layer = npf_pipe_max_layers; layer + 1u < TT_DSV41_BACKBONE_LAYERS; ++layer) {
        const uint32_t reach = npf_counted_reach(layer), first = npf_reached_first(end - fork, reach);
        if (first + 1u < TT_DSV41_WINDOW || fork + first != npf_reached_first(end, reach)) {
            return false;
        }
    }
    return true;
}
// They hold wherever the start's rule does (npf_inplace_fork_starts). A kept end and a start floor are whole grains
// of a start, so the fewest rows between them are the reach's next whole grain, 2,560: the first upper layer's first
// row that counts is then 128 rows into the chunk, whatever the end past its start floor, and more rows between
// move it further in.
constexpr bool npf_inplace_fork_edge_counts_own(uint32_t fork) {
    const uint32_t floor = fork + (npf_inplace_fork_reach + npf_start_grain - 1u) / npf_start_grain * npf_start_grain;
    for (uint32_t end = floor; end < floor + npf_start_grain; ++end) {
        if (!npf_inplace_fork_starts(fork, fork, end) || !npf_inplace_fork_counts_own(fork, end)) {
            return false;
        }
    }
    return true;
}
static_assert(TT_NPF_ENGRAM_HOME_ROWS % TT_NPF_UNIT_ROWS == 0u && npf_start_grain % TT_NPF_UNIT_ROWS == 0u &&
              npf_inplace_fork_edge_counts_own(768u) && npf_inplace_fork_edge_counts_own(8192u) &&
              npf_inplace_fork_counts_own(3072u, 6396u) && !npf_inplace_fork_counts_own(768u, 768u + 2540u));
// The rounds of that table a run holds, 2,097,152 chunks: a tile and its pacer count the run's entries and turns in
// 32 bits (NpfPrograms' job refuses more), and a run that has posted them all ends the server by name. A run with
// no post waiting gives no turn, so only makes spend them.
constexpr uint32_t npf_inplace_run_rounds = 1u << 20u;

// A session's kept ends inside its prompts are its `forks`, their positions alone: the rings are in the maker's own
// place (NpfInplaceEnds), one pool for all sessions reserved at its open, a place an end by the session and the
// position.
//
// A session's own thinning chooses among three kept ends or more (dsv41_pf_fork_gives).
constexpr size_t npf_inplace_forks_thin = 3u;
// The end at `at` positions joins `session`'s kept ends, `most` at the most, as the last, with `spare` places of the
// pool not yet an end's. It takes one where the session and the pool have room. Where either is full one of the
// session's own gives way to it, as a turn's end joins the pipeline's (dsv41_pf_fork_gives): its place, or the one
// it was to take, is the new end's. A session too short to thin keeps no end past a full pool. Whether it is kept.
static bool npf_inplace_fork_joins(Dsv41PfSession &session, uint32_t most, uint32_t at, size_t &spare) {
    std::vector<Dsv41PfFork> &forks = session.forks;
    const bool room = forks.size() < most && spare != 0u;
    if (!room && forks.size() < npf_inplace_forks_thin) {
        return false;
    }
    if (!room) {
        forks.erase(forks.begin() + ptrdiff_t(dsv41_pf_fork_gives(forks, session.shared)));
    }
    spare -= room ? 1u : 0u;
    forks.push_back({at});
    return true;
}
// `session`'s kept ends' positions once the ends of a make's chunk from position `start` to `end` have joined them
// in their order (npf_inplace_fork_joins), `step` positions between them (npf_inplace_fork_next), with `spare`
// places of the pool no end holds. The chunk's ends that are not kept.
// The shared openings' ends the makes kept (and the steps' ends marked as one), the prompts begun from one, and the
// positions those were begun past the end before it they would have been begun from (Dsv41PfSession opening); of
// them those begun at an end below the opening's last home: since the process began, and since the last take (the
// server's line a minute).
struct NpfOpenings {
    uint64_t kept = 0, begun = 0, saved = 0, kept_since = 0, begun_since = 0, saved_since = 0;
    uint64_t marked = 0, below = 0, below_saved = 0, marked_since = 0, below_since = 0, below_saved_since = 0;
};
NpfOpenings &npf_openings() {
    static NpfOpenings openings;
    return openings;
}
// A shared opening of `opening` ids keeps ends at its last home's first position and at every `apart` positions
// before it, `ends` in all: a prompt with the same opening is begun from the last of them its fork's reach allows
// (npf_inplace_fork_reach). A prompt whose own ids past the opening are fewer than the reach cannot be begun from
// the opening's last home, but from one of these it is begun at most `apart` positions short of the end its reach
// allows; past the last of them, more than the reach before the opening's home, the steps' ends serve as before.
constexpr uint32_t npf_inplace_opening_apart = 2u * TT_NPF_ENGRAM_HOME_ROWS, npf_inplace_opening_ends = 6u;
// The ends of a chunk a make reads off the chips at the most: its step's ends plus up to npf_inplace_opening_ends
// shared-opening ends, bounded by the chunk's TT_EP32_CHIPS homes.
constexpr uint32_t npf_inplace_chunk_reads(uint32_t step) {
    return std::min(uint32_t(TT_EP32_CHIPS), npf_inplace_fork_reads(step) + npf_inplace_opening_ends);
}
static_assert(npf_inplace_chunk_reads(768u) == 17u && npf_inplace_chunk_reads(256u) == 32u);
static_assert(npf_inplace_opening_apart % TT_NPF_ENGRAM_HOME_ROWS == 0u &&
              (npf_inplace_opening_ends - 1u) * npf_inplace_opening_apart >= npf_inplace_fork_reach);
// The opening's `k`th end (0: at its last home's first position); 0: none, at or before position 0.
constexpr uint32_t npf_inplace_opening_end(uint32_t opening, uint32_t k) {
    const uint32_t home = opening - opening % TT_NPF_ENGRAM_HOME_ROWS, before = k * npf_inplace_opening_apart;
    return k < npf_inplace_opening_ends && home > before ? home - before : 0u;
}
// The last of the opening's ends at `reach` positions or fewer, where a prompt sharing the opening would be begun
// if it were kept; 0: none.
constexpr uint32_t npf_inplace_opening_reached(uint32_t opening, uint32_t reach) {
    for (uint32_t k = 0; k < npf_inplace_opening_ends; ++k) {
        const uint32_t at = npf_inplace_opening_end(opening, k);
        if (at != 0u && at <= reach) {
            return at;
        }
    }
    return 0u;
}
static_assert(npf_inplace_opening_end(3000u, 0u) == 2816u && npf_inplace_opening_end(3000u, 1u) == 2304u &&
              npf_inplace_opening_end(3000u, 5u) == 256u && npf_inplace_opening_end(3000u, 6u) == 0u &&
              npf_inplace_opening_end(2600u, 5u) == 0u && npf_inplace_opening_end(200u, 0u) == 0u &&
              npf_inplace_opening_reached(3000u, 3000u) == 2816u && npf_inplace_opening_reached(3000u, 2815u) == 2304u &&
              npf_inplace_opening_reached(3000u, 1000u) == 768u && npf_inplace_opening_reached(3000u, 255u) == 0u &&
              npf_inplace_opening_reached(9100u, 9100u + 300u - 64u - npf_inplace_fork_reach) == 6400u);
// The shared opening's ends a make's chunk from position `start` to `end` keeps of a session whose prompt shares
// `opening` ids with another's (npf_inplace_opening_end), counted from the chunk's first row as its ends are, in
// their order: those inside the chunk past its first row, and at its end where that is one of its steps' ends
// (marked, not kept twice). Their count.
static uint32_t npf_inplace_opening_at(uint32_t start, uint32_t end, uint32_t opening,
                                       uint32_t (&at)[npf_inplace_opening_ends]) {
    if (opening == 0u || start % TT_NPF_ENGRAM_HOME_ROWS != 0u) {
        return 0u;
    }
    uint32_t count = 0;
    for (uint32_t k = npf_inplace_opening_ends; k-- > 0u;) {
        const uint32_t position = npf_inplace_opening_end(opening, k);
        if (position > start && position <= end) {
            at[count++] = position;
        }
    }
    return count;
}
static uint32_t npf_inplace_forks_keep(Dsv41PfSession &session, uint32_t most, uint32_t start, uint32_t end,
                                       uint32_t step, size_t spare, bool account = true) {
    uint32_t lost = 0;
    uint32_t openings[npf_inplace_opening_ends] = {};
    const uint32_t opened = most != 0u ? npf_inplace_opening_at(start, end, session.opening, openings) : 0u;
    const uint32_t home = npf_inplace_opening_end(session.opening, 0u);
    if (session.opening != 0u && home <= end) {
        session.opening = 0u;
    }
    const auto mark = [&](Dsv41PfFork &fork, bool kept) {
        fork.opening = true;
        fork.below = fork.positions != home;
        if (!account) return;
        uint64_t &count = kept ? npf_openings().kept : npf_openings().marked;
        uint64_t &since = kept ? npf_openings().kept_since : npf_openings().marked_since;
        count += 1u;
        since += 1u;
    };
    const auto joins = [&](uint32_t at, bool shared) {
        const bool kept = npf_inplace_fork_joins(session, most, at, spare);
        lost += kept ? 0u : 1u;
        if (kept && shared) {
            mark(session.forks.back(), true);
        }
        return kept;
    };
    uint32_t next = 0;
    uint32_t at = most != 0u ? npf_inplace_fork_next(start, end, step, start) : 0u;
    for (; at != 0u; at = npf_inplace_fork_next(start, end, step, at)) {
        for (; next < opened && openings[next] < at; ++next) {
            joins(openings[next], true);
        }
        const bool same = next < opened && openings[next] == at;
        next += same ? 1u : 0u;
        if (joins(at, false) && same) {
            mark(session.forks.back(), false);
        }
    }
    for (; next < opened; ++next) {
        if (openings[next] < end) {
            joins(openings[next], true);
        }
    }
    return lost;
}
// Whether `session` keeps an end at `position`.
static bool npf_inplace_forks_hold(const Dsv41PfSession &session, uint32_t position) {
    return std::ranges::find(session.forks, position, &Dsv41PfFork::positions) != session.forks.end();
}
// Before a session's ends are kept: the places of the sessions of `held` that the server emptied since are spare
// again (a session that lists no end holds no place: dsv41_pf_session_empty leaves it so, whether the loop dropped
// it for the sessions' count or for --session-bytes), and the pool's next fill is told where it now has a spare
// place. The server's drop order is the pool's only one: the session used longest ago that no request holds gives
// way first. A pool full of idle sessions' ends keeps no end of a session with fewer than three of its own until
// such a session is dropped.
static void npf_inplace_ends_settle(NpfInplaceEnds &ends, const std::vector<Dsv41PfSession> &held) {
    for (uint32_t session = 0; session < held.size(); ++session) {
        if (held[session].forks.empty()) {
            npf_inplace_ends_hold(ends, session, [](uint32_t) { return false; });
        }
    }
    npf_inplace_ends_refill(ends);
}
// Behind a make of session `session`, `of`, whose chunk was from position `start`: the chunk's ends, `step`
// positions between them, join the session's (npf_inplace_forks_keep), the places of the ends that gave way are
// spare, and `room`'s kept positions are the chunk's ends the session keeps, which have no place yet
// (npf_inplace_ends_keep gives them theirs). Nothing is read and nothing allocated. The chunk's ends not kept for
// want of a place.
static uint32_t npf_inplace_session_kept(Dsv41PfSession &of, uint32_t session, uint32_t start, uint32_t step,
                                         NpfInplaceEnds &ends, NpfInplaceEndsRoom &room) {
    const uint32_t end = uint32_t(of.state->tokens.size()) - 1u;
    const uint32_t lost = npf_inplace_forks_keep(of, ends.most, start, end, step, ends.spare.size());
    npf_inplace_ends_hold(ends, session, [&](uint32_t position) { return npf_inplace_forks_hold(of, position); });
    room.kept.clear();
    for (const Dsv41PfFork &fork : of.forks) {
        if (!npf_inplace_ends_find(ends, session, fork.positions)) {
            room.kept.push_back(fork.positions);
        }
    }
    return lost;
}
// A complete recent state also retains the rows before its tail needed to restart at its last grain.
static uint32_t npf_inplace_tail_floor(const Dsv41PfSession &session) {
    static const bool enabled = std::getenv("TT_LAB_NPF_TAIL_FORK") != nullptr;
    if (!enabled || !session.state || session.state->tokens.empty() ||
        session.state->windows.size() != TT_DSV41_BACKBONE_LAYERS) return 0u;
    const uint32_t end = uint32_t(session.state->tokens.size() - 1u);
    const uint32_t extra = npf_inplace_kept_rows(end);
    if (!extra && end >= npf_start_least + npf_start_grain &&
        session.engine.size() == size_t(npf_start_grain) * TT_DSV41_BACKBONE_LAYERS * TT_DSV41_WINDOW_ENTRY_BYTES)
        return end - npf_start_grain;
    return extra && session.engine.size() == size_t(extra) * TT_DSV41_BACKBONE_LAYERS * TT_DSV41_WINDOW_ENTRY_BYTES
               ? npf_start_floor(end) : 0u;
}
// Session `to` of `held` begun from session `of`'s last kept end of `most` positions or fewer (Dsv41PfForker): its
// state `of`'s first ids and lists to that end with the end's rings, and that end its one kept end where the pool
// has a place for it once the session's own are spare (npf_inplace_ends_settle); with none it lists no end, its
// state the same. Those positions; 0 with none kept, and nothing changed.
static uint32_t npf_inplace_session_fork(std::vector<Dsv41PfSession> &held, NpfInplaceEnds &ends, uint32_t to,
                                         uint32_t of, uint32_t most) {
    const Dsv41PfSession &from = held.at(of);
    const Dsv41PfFork *fork = from.state ? dsv41_pf_fork_at(from.forks, most) : nullptr;
    if (fork == nullptr) {
        return 0u;
    }
    const Dsv41PfFork kept{fork->positions, npf_inplace_ends_windows(ends, of, fork->positions), from.state->rings,
                           fork->opening, fork->below};
    Dsv41UserState state = dsv41_pf_fork_state(*from.state, kept);
    Dsv41PfSession &begun = held.at(to);
    dsv41_pf_session_empty(begun);
    begun.state = std::move(state);
    begun.shared = most;
    npf_inplace_ends_settle(ends, held);
    if (!ends.spare.empty()) {
        begun.forks.push_back({kept.positions, {}, {}, kept.opening, kept.below});
        npf_inplace_ends_put(ends, to, kept.positions, kept.windows);
    }
    return kept.positions;
}
// A held state a turn begins from at its kept end at `end` positions (the bench's --held-end): the state under
// `directory` as it stood there, of its first ids and lists and the end's rings beside it (npf_inplace_ends_path),
// with no row of the engine's, which an end on a home's first position needs none of.
static NpfInplaceHeld npf_inplace_held_end(const std::string &directory, uint32_t end) {
    const Dsv41UserState state = dsv41_read_state(directory);
    if (state.tokens.size() <= size_t(end) + 1u) {
        throw std::runtime_error("npf in place state: a kept end at " + std::to_string(end) +
                                 " positions is inside the state under " + directory + ", of " +
                                 std::to_string(state.tokens.size()) + " ids");
    }
    return {dsv41_pf_fork_state(state, {end, npf_inplace_ends_file_windows(directory, end), state.rings}), {}};
}
// tt-lab dsv41-prefill-serve --test's part, on no device: three sessions of 4 ends at the most over a pool of 7
// places, each make a cold one of 2,016 positions that leaves 7 ends. The first session keeps 4. The second finds 3
// places spare and keeps 3: past the full pool each later end takes the place of one of the session's own by its
// thinning, the first and the last kept. The third keeps none, told once a fill; begun from the first's kept end it
// holds that state and lists no end, the first's ends as they were. Once the server empties the first session its
// 4 places are spare: the third's next make keeps 4, and the pool's next fill is told again. Nothing of the pool's
// room moves.
static void npf_inplace_pool_test() {
    constexpr uint32_t rows = TT_NPF_ENGRAM_HOME_ROWS, layers = npf_pipe_max_layers, most = 4u, places = 7u;
    const auto fail = [](const std::string &what) { throw std::runtime_error("npf in place pool test: " + what); };
    const auto rings = [](uint32_t position) {
        return npf_inplace_made_state(position, 31u + position, layers).windows;
    };
    std::vector<Dsv41PfSession> held(3u);
    for (Dsv41PfSession &session : held) {
        session.forks.reserve(most);
    }
    NpfInplaceEnds ends = npf_inplace_ends_open(3u, most, places, layers);
    NpfInplaceEndsRoom room = npf_inplace_ends_room(TT_EP32_CHIPS, layers);
    const uint8_t *reserved = ends.rings.data();
    const size_t spare_room = ends.spare.capacity();
    const Dsv41PfFork *listed = held[2].forks.data();
    const auto kept_of = [&](uint32_t session) {
        std::vector<uint32_t> kept;
        std::ranges::transform(held[session].forks, std::back_inserter(kept), &Dsv41PfFork::positions);
        return kept;
    };
    // What a cold make does behind its read: the dropped sessions' places are spare, the chunk's ends join, and
    // those the session keeps are given their rings. The ends not kept.
    const auto made = [&](uint32_t session) {
        dsv41_pf_session_empty(held[session]);
        held[session].state = npf_inplace_made_state(2016u, 7u + session, layers);
        npf_inplace_ends_settle(ends, held);
        const uint32_t lost = npf_inplace_session_kept(held[session], session, 0u, rows, ends, room);
        const std::vector<uint32_t> kept = room.kept;
        for (const uint32_t position : kept) {
            npf_inplace_ends_put(ends, session, position, rings(position));
        }
        return lost;
    };
    const auto placed = [&](uint32_t session, const std::vector<uint32_t> &kept) {
        const bool put = std::ranges::all_of(kept, [&](uint32_t position) {
            return npf_inplace_ends_windows(ends, session, position) == rings(position);
        });
        return put && kept_of(session) == kept && ends.held[session] == kept.size() && npf_inplace_ends_sound(ends);
    };
    const std::vector<uint32_t> four = {256u, 768u, 1536u, 1792u}, three = {256u, 1536u, 1792u};
    if (made(0u) != 0u || !placed(0u, four) || npf_inplace_ends_used(ends) != 4u) {
        fail("a cold make's 7 ends do not leave a session of 4, the pool's first, the ends at 256, 768, 1,536 and "
             "1,792 with none lost");
    }
    if (made(1u) != 0u || !placed(1u, three) || !placed(0u, four) || npf_inplace_ends_used(ends) != places) {
        fail("with 3 places spare a cold make's 7 ends do not leave its session the ends at 256, 1,536 and 1,792, "
             "each later end in the place of one of the session's own, the other session's as they were");
    }
    const uint32_t lost = made(2u);
    const bool told = npf_inplace_ends_tells(ends, lost), again = npf_inplace_ends_tells(ends, made(2u));
    if (lost != 7u || !told || again || !placed(2u, {}) || !placed(0u, four) || !placed(1u, three)) {
        fail("past a full pool a session that holds no end keeps one of its make's 7, or the ends without a place "
             "are not told once, or another session's ends moved");
    }
    if (npf_inplace_session_fork(held, ends, 2u, 0u, 800u) != 768u || held[2].state->tokens.size() != 769u ||
        held[2].state->windows != rings(768u) || !placed(2u, {}) || !placed(0u, four) ||
        npf_inplace_ends_tells(ends, 1u)) {
        fail("past a full pool a session begun from another's kept end at 768 does not hold that state and no end, "
             "or the other session's ends moved, or the fill is told twice");
    }
    dsv41_pf_session_empty(held[0]);
    if (made(2u) != 0u || !placed(2u, four) || !placed(0u, {}) || !placed(1u, three) ||
        npf_inplace_ends_used(ends) != places || !npf_inplace_ends_tells(ends, 1u)) {
        fail("the places of a session the server emptied are not spare at the next make, which then keeps 4 ends, "
             "or the pool's next fill is not told");
    }
    if (ends.rings.data() != reserved || ends.spare.capacity() != spare_room || held[2].forks.data() != listed) {
        fail("the pool's rings, its list of spare places or a session's list moved from the room reserved");
    }
    std::printf("npf in place pool test: over a pool of 7 places a session of 4 keeps 4 of a cold make's 7 ends; "
                "the next, 3 places spare, keeps the ends at 256, 1,536 and 1,792 by its own thinning; a third "
                "keeps none of 7, told once, and begun from a kept end at 768 holds that state and no end; once "
                "the first session is emptied its 4 places are spare and the third's make keeps 4, the next fill "
                "told again; nothing of the pool's room moved\n");
}
// tt-lab dsv41-prefill-serve --test's part, on no device: a shared opening's ends. A session that keeps the ends of
// an opening of 1,100 ids over a cold make of 2,016 positions keeps 1,024 and 512 beside the steps' 768 and 1,536,
// marked, 512 below the opening's last home; a session begun from 1,024 holds that end marked as it was, one begun
// from 768 an end unmarked. Thinning passes over a marked end where any other lies between, and takes the closest
// marked one where none does; a full session's later end takes the place of an unmarked one.
static void npf_inplace_openings_test() {
    constexpr uint32_t layers = npf_pipe_max_layers;
    const auto fail = [](const std::string &what) { throw std::runtime_error("npf in place openings test: " + what); };
    std::vector<Dsv41PfSession> held(2u);
    NpfInplaceEnds ends = npf_inplace_ends_open(2u, 32u, 64u, layers);
    NpfInplaceEndsRoom room = npf_inplace_ends_room(TT_EP32_CHIPS, layers);
    held[0].state = npf_inplace_made_state(2016u, 7u, layers);
    held[0].opening = 1100u;
    npf_inplace_ends_settle(ends, held);
    if (npf_inplace_session_kept(held[0], 0u, 0u, 768u, ends, room) != 0u) {
        fail("a session of 32 over a pool of 64 lost an end");
    }
    for (const uint32_t position : room.kept) {
        npf_inplace_ends_put(ends, 0u, position, npf_inplace_made_state(position, 31u + position, layers).windows);
    }
    std::vector<uint32_t> at, marked, below;
    for (const Dsv41PfFork &fork : held[0].forks) {
        at.push_back(fork.positions);
        if (fork.opening) {
            marked.push_back(fork.positions);
        }
        if (fork.below) {
            below.push_back(fork.positions);
        }
    }
    if (at != std::vector<uint32_t>{512u, 768u, 1024u, 1536u} || marked != std::vector<uint32_t>{512u, 1024u} ||
        below != std::vector<uint32_t>{512u} || held[0].opening != 0u) {
        fail("an opening of 1,100 ids over a cold make of 2,016 does not leave the ends 512, 768, 1,024 and 1,536, "
             "512 and 1,024 marked and 512 below its last home, or asks it again");
    }
    if (npf_inplace_session_fork(held, ends, 1u, 0u, 1100u) != 1024u || held[1].forks.size() != 1u ||
        !held[1].forks[0].opening || held[1].forks[0].below ||
        npf_inplace_session_fork(held, ends, 1u, 0u, 1000u) != 768u || held[1].forks.size() != 1u ||
        held[1].forks[0].opening) {
        fail("a session begun from the opening's end does not keep it marked, or one begun from a step's end keeps "
             "it marked");
    }
    const auto forks_of = [](std::vector<std::pair<uint32_t, bool>> list) {
        std::vector<Dsv41PfFork> forks;
        for (const auto &[position, opening] : list) {
            forks.push_back({position, {}, {}, opening});
        }
        return forks;
    };
    const uint64_t passed = dsv41_pf_forks_pinned().passed;
    const std::vector<Dsv41PfFork> spread = forks_of({{768u, false}, {1024u, true}, {1536u, false}, {2304u, false},
                                                      {3072u, false}});
    const std::vector<Dsv41PfFork> pinned = forks_of({{768u, false}, {1024u, true}, {1280u, true}, {3072u, false}});
    if (dsv41_pf_fork_gives(spread, 0u) != 2u || dsv41_pf_forks_pinned().passed != passed + 1u ||
        dsv41_pf_fork_gives(pinned, 0u) != 1u || dsv41_pf_forks_pinned().passed != passed + 1u) {
        fail("thinning takes a marked end where an unmarked one lies between, or not the closest marked one where "
             "none does, or miscounts its passes");
    }
    Dsv41PfSession full{};
    full.forks = forks_of({{256u, false}, {512u, true}, {768u, false}, {1024u, false}});
    size_t spare = 0;
    if (!npf_inplace_fork_joins(full, 4u, 1280u, spare) ||
        full.forks[1].positions != 512u || !full.forks[1].opening || full.forks[2].positions != 1024u ||
        full.forks[3].positions != 1280u) {
        fail("a full session's later end takes the place of its marked end");
    }
    // Regression: a full 8,192-row chunk with a shared opening keeps more than npf_inplace_fork_reads(768) = 11 ends;
    // npf_inplace_chunk_reads(768) must size NpfInplaceEndsRoom for all interior ends without throwing, and an
    // off-home-aligned chunk start must not emit misaligned opening ends.
    {
        std::vector<Dsv41PfSession> chunk_held(1u);
        NpfInplaceEnds chunk_ends = npf_inplace_ends_open(1u, 32u, 32u, layers);
        NpfInplaceEndsRoom chunk_room = npf_inplace_ends_room(npf_inplace_chunk_reads(768u), layers);
        chunk_held[0].state = npf_inplace_made_state(8192u, 11u, layers);
        chunk_held[0].opening = 3000u;
        if (npf_inplace_session_kept(chunk_held[0], 0u, 0u, 768u, chunk_ends, chunk_room) != 0u ||
            chunk_room.kept.size() != 15u) {
            fail("a full 8,192-row chunk with a 3,000-id opening did not keep 15 ends");
        }
        chunk_room.homes.clear();
        for (const uint32_t position : chunk_room.kept) {
            if (position != 8192u) {
                chunk_room.homes.push_back(position / TT_NPF_ENGRAM_HOME_ROWS);
            }
        }
        std::vector<uint32_t> home_chips(TT_EP32_CHIPS);
        for (uint32_t i = 0; i < TT_EP32_CHIPS; ++i) {
            home_chips[i] = i;
        }
        if (chunk_room.homes.size() != 14u ||
            npf_inplace_ends_pieces(home_chips, TT_NPF_ENGRAM_HOME_ROWS, layers, layers, 0u, chunk_room) == 0u) {
            fail("14 interior ends in an 8,192-row chunk did not fit npf_inplace_chunk_reads(768)");
        }
        uint32_t off_grid[npf_inplace_opening_ends] = {};
        if (npf_inplace_opening_at(320u, 8512u, 3000u, off_grid) != 0u) {
            fail("an off-home-aligned chunk emitted misaligned opening ends");
        }
    }
    std::printf("npf in place openings test: an opening of 1,100 ids over a cold make of 2,016 leaves the ends 512 "
                "(below its last home), 768, 1,024 and 1,536, 512 and 1,024 marked; a session begun from 1,024 keeps "
                "it marked, one begun from 768 unmarked; thinning passes over a marked end where an unmarked one lies "
                "between and takes the closest marked one where none does; a full session's later end takes an "
                "unmarked end's place\n");
}
// tt-lab dsv41-prefill-serve --test's part, on no device: a maker's sessions' kept ends over made states, the rings
// of an end those of a made state of its positions. A cold make's chunk's ends join a session of 4 as the
// pipeline's rule keeps them, each with no place until its rings are put; behind a turn's chunk the session still
// keeps 4, the first and the last among them, the places of those that gave way free and the list's room the one
// reserved. A session begun from another's kept end, and from its own, holds that state's first ids and lists with
// the end's rings and that one end, a state a turn is laid from with no row of the engine's; with no end at or
// before the positions asked nothing changes. A whole chunk's ends three homes' rows apart join alike with its own
// end, which a session is begun from as from any other. Then the ends a chunk leaves (npf_inplace_fork_next): the
// whole counts of the rows between ends from position 0 in a request's three chunks and in a turn's from a home's
// first position, from its own first row in a turn's from position 320, its own end where the make fills it; and
// a request of three chunks leaves a session of 32 a turn's end every 768 positions, as the pipeline's does.
static void npf_inplace_session_test() {
    constexpr uint32_t rows = TT_NPF_ENGRAM_HOME_ROWS, homes = TT_EP32_CHIPS, layers = npf_pipe_max_layers, most = 4u;
    const auto fail = [](const std::string &what) { throw std::runtime_error("npf in place session test: " + what); };
    const auto rings = [](uint32_t position) {
        return npf_inplace_made_state(position, 31u + position, layers).windows;
    };
    std::vector<Dsv41PfSession> held(3u);
    for (Dsv41PfSession &session : held) {
        session.forks.reserve(most);
    }
    NpfInplaceEnds ends = npf_inplace_ends_open(3u, most, 3u * most, layers);
    NpfInplaceEndsRoom room = npf_inplace_ends_room(homes, layers);
    Dsv41PfSession &of = held[1];
    const Dsv41PfFork *reserved = of.forks.data();
    const auto positions = [&] {
        std::vector<uint32_t> kept;
        std::ranges::transform(of.forks, std::back_inserter(kept), &Dsv41PfFork::positions);
        return kept;
    };
    // What a make does behind its read: the chunk's ends join, and those with no place are given their rings.
    const auto made = [&](uint32_t end, uint32_t start) {
        of.state = npf_inplace_made_state(end, 7u, layers);
        npf_inplace_session_kept(of, 1u, start, rows, ends, room);
        const std::vector<uint32_t> kept = room.kept;
        for (const uint32_t position : kept) {
            npf_inplace_ends_put(ends, 1u, position, rings(position));
        }
        return kept;
    };
    const std::vector<uint32_t> cold = {256u, 768u, 1536u, 1792u};
    if (made(2016u, 0u) != cold || positions() != cold) {
        fail("a cold make of 2,016 positions leaves a session of 4 other ends than 256, 768, 1,536 and 1,792");
    }
    const std::vector<uint32_t> turned = made(8192u, npf_start_floor(2016u)), now = positions();
    const bool placed = std::ranges::all_of(
        now, [&](uint32_t position) { return npf_inplace_ends_windows(ends, 1u, position) == rings(position); });
    if (now.size() != most || now.front() != 256u || now.back() != 8128u || !std::ranges::is_sorted(now) || !placed ||
        ends.held[1] != most || of.forks.data() != reserved || !std::ranges::includes(now, turned) ||
        std::ranges::find(turned, 8128u) == turned.end()) {
        fail("behind a turn's chunk from position 1,984 to 8,192 a session of 4 does not keep 4 ends in their order "
             "with the first and the chunk's last, each in a place with its rings, in the list's reserved room");
    }
    // A session begun from another's kept end, then from its own.
    const uint32_t at = now[1], last = now[2];
    const Dsv41UserState whole = *of.state;
    const auto begun = [&](uint32_t session, uint32_t position, uint32_t shared) {
        const Dsv41PfSession &to = held[session];
        const std::vector<uint32_t> ids(whole.tokens.begin(), whole.tokens.begin() + position + 1u);
        const NpfInplaceParts laid = npf_inplace_start_parts(*to.state, to.engine);
        return to.state->tokens == ids && to.state->windows == rings(position) && to.forks.size() == 1u &&
               to.forks[0].positions == position && to.shared == shared && to.engine.empty() &&
               to.state->entries[0].size() == size_t(position / 2u) * TT_DSV41_KV_ENTRY_BYTES &&
               to.state->entries.back().size() == size_t(position) * TT_DSV41_KV_ENTRY_BYTES &&
               std::equal(to.state->entries[0].begin(), to.state->entries[0].end(), whole.entries[0].begin()) &&
               laid.end == position && npf_inplace_ends_windows(ends, session, position) == rings(position);
    };
    if (npf_inplace_session_fork(held, ends, 2u, 1u, at + 100u) != at || !begun(2u, at, at + 100u) ||
        positions() != now || !npf_inplace_ends_find(ends, 1u, at)) {
        fail("a session begun from another's kept end does not hold that session's state as it stood there, the "
             "end's rings and that one end, or the other session's ends changed");
    }
    if (npf_inplace_session_fork(held, ends, 0u, 1u, 255u) != 0u || held[0].state || !held[0].forks.empty()) {
        fail("a session is begun from a kept end where none lies at or before the positions asked");
    }
    if (npf_inplace_session_fork(held, ends, 1u, 1u, last) != last || !begun(1u, last, last) ||
        npf_inplace_ends_find(ends, 1u, at) || of.forks.data() != reserved) {
        fail("a session begun from its own kept end does not hold its state as it stood there with that one end, "
             "its other ends' places free");
    }
    // A whole chunk's ends three homes' rows apart, 10 of them, and its own end.
    held[0].state = npf_inplace_made_state(8192u, 9u, layers);
    npf_inplace_session_kept(held[0], 0u, 0u, 3u * rows, ends, room);
    const std::vector<uint32_t> apart = room.kept;
    const bool counted = std::all_of(apart.begin(), apart.end() - 1, [&](uint32_t position) {
        return position % (3u * rows) == 0u && position < 8192u;
    });
    if (apart.size() != most || apart.front() != 3u * rows || apart.back() != 8192u || !counted) {
        fail("a whole chunk's ends three homes' rows apart do not leave a session of 4 the first, at 768, the "
             "chunk's own end, at 8,192, and two whole counts of 768 between");
    }
    // A session begun from that chunk's own end, as a request that stayed behind the make is.
    for (const uint32_t position : apart) {
        npf_inplace_ends_put(ends, 0u, position, position == 8192u ? held[0].state->windows : rings(position));
    }
    const Dsv41PfSession &behind = held[2];
    if (npf_inplace_session_fork(held, ends, 2u, 0u, 8192u + 255u) != 8192u || behind.state->tokens.size() != 8193u ||
        behind.state->windows != held[0].state->windows || behind.forks.size() != 1u ||
        behind.forks[0].positions != 8192u) {
        fail("a session begun from a whole chunk's own end, kept with 768 rows between ends, does not hold the "
             "state the make left with that one end");
    }
    // The ends a chunk leaves by its first row, its make's end and the rows between ends.
    const auto kept_of = [](const Dsv41PfSession &session) {
        std::vector<uint32_t> kept;
        std::ranges::transform(session.forks, std::back_inserter(kept), &Dsv41PfFork::positions);
        return kept;
    };
    const auto left = [&](uint32_t start, uint32_t end, uint32_t step) {
        Dsv41PfSession session;
        npf_inplace_forks_keep(session, 2u * homes, start, end, step, 2u * homes);
        return kept_of(session);
    };
    const auto counts = [](uint32_t first, uint32_t to, uint32_t step, std::initializer_list<uint32_t> more = {}) {
        std::vector<uint32_t> listed;
        for (uint32_t position = first; position <= to; position += step) {
            listed.push_back(position);
        }
        listed.insert(listed.end(), more);
        return listed;
    };
    if (left(0u, 8192u, 256u) != counts(256u, 8192u, 256u) ||
        left(8192u, 16384u, 256u) != counts(8448u, 16384u, 256u) ||
        left(16384u, 24576u, 256u) != counts(16640u, 24576u, 256u) ||
        left(0u, 8192u, 768u) != counts(768u, 7680u, 768u, {8192u}) ||
        left(8192u, 16384u, 768u) != counts(8448u, 16128u, 768u, {16384u}) ||
        left(16384u, 24576u, 768u) != counts(16896u, 24576u, 768u) ||
        left(0u, 2016u, 768u) != counts(768u, 1536u, 768u) || left(2304u, 8192u, 768u) != counts(3072u, 7680u, 768u)) {
        fail("a chunk from a whole count of a home's rows does not leave the whole counts of the rows between ends "
             "from position 0 inside it, with its own end where the make fills it, in a request's first, second "
             "and third chunk at 256 and 768 rows and in a turn's from 2,304");
    }
    if (left(320u, 2016u, 256u) != counts(576u, 1856u, 256u) || left(320u, 2016u, 768u) != counts(1088u, 1856u, 768u) ||
        left(320u, 8512u, 256u) != counts(576u, 8512u, 256u) ||
        left(320u, 8512u, 768u) != counts(1088u, 8000u, 768u, {8512u})) {
        fail("a turn's chunk from position 320, no whole count of a home's rows, does not leave its ends counted "
             "from its own first row, with its own end where the make fills it");
    }
    // A request of three chunks in a session of 32, 768 rows between ends: the pipeline's ends, a turn each 768.
    Dsv41PfSession three;
    for (uint32_t chunk = 0; chunk < 3u; ++chunk) {
        npf_inplace_forks_keep(three, 32u, chunk * 8192u, (chunk + 1u) * 8192u, 768u, 32u);
    }
    if (kept_of(three) != counts(768u, 24576u, 768u) || dsv41_pf_fork_at(three.forks, 20000u)->positions != 19968u) {
        fail("a request of three chunks does not leave a session of 32 the 32 whole counts of 768 positions, the "
             "chunks' own ends at 8,192 and 16,384 having given way, or a prompt that shares 20,000 ids is not "
             "begun from 19,968");
    }
    std::printf("npf in place session test: a cold make's chunk's 7 ends leave a session of 4 the ends at 256, 768, "
                "1,536 and 1,792, and a turn's chunk to 8,192 positions 4 with the first and the chunk's last, each "
                "in a place of its own with its rings and the others' places free, in the room reserved; a session "
                "begun from another's kept end and from its own holds the state as it stood there, the end's rings "
                "and that one end, laid for a turn with no row beside it; with no end at or before the positions "
                "asked nothing changes; a whole chunk's ends 768 positions apart leave a session of 4 those at 768 "
                "and its own at 8,192 and two between, and a session is begun from its own end; a chunk from a "
                "whole count of a home's rows leaves the whole counts of 256 and of 768 positions from position 0 "
                "inside it, one from position 320 those from its own first row, each its own end where the make "
                "fills it; a request of three chunks leaves a session of 32 the 32 ends 768 apart to 24,576\n");
    npf_inplace_pool_test();
    npf_inplace_openings_test();
}

// The Galaxy opened once on the in-place load `ask` names, and `serve` called with its maker of `sessions`
// sessions, its forker, and the sessions. A make's ids are its state's positions' and the step's
// token: the state ends at ids.size() - 1 positions, a multiple of npf_inplace_make_floor that the server gives (it
// floors a prompt, and decode forces the ids past the floor). `from` is the positions of the state that session's
// make before left, such a multiple too; 0 begins the session again, and the maker then resets what the engine
// keeps of a request (the spread's tables and copy slots) itself. A make of more rows than npf_inplace_make_most
// from where its chunk begins is refused. A prompt's image words take their rows of the make's image_rows
// (Dsv41PfMake), each a host row of the chunk it lies in. The lay has one run, its tiles loaded and
// started once at the open (NpfInplaceRun's posted), and a make is a chunk posted to it, not checked against
// proxies: its ids, segments and lists written on every chip side by side, the post, the wait for its laps and the
// state's read. A make behind the state the chips hold, at the end of the chunk that left it, is the request's next
// chunk on the carry the chips hold. Any other make behind a state is a turn begun from the host's copy of it: the
// state is laid (npf_inplace_start_parts) and the chunk begins at its end's last multiple of 64 positions
// (npf_start_floor), so the rows from there to the state's end are made again and the state keeps its own. A make
// with `from` its end makes nothing: the session's state as it stands.
// Behind a make its session keeps ends inside the chunk, `ask.fork_rows` positions between them
// (npf_inplace_fork_next) and `ask.forks` of them a session at the most (npf_inplace_session_kept): the rings at
// homes' first positions, read off the chips into room reserved at the open (npf_inplace_ends_keep). The forker
// begins a session from another's kept end (npf_inplace_session_fork), and the make behind it is a turn begun from
// that end, laid as any held state is.
static void npf_inplace_serve_run(const NpfInplaceAsk &ask, uint32_t sessions, const Dsv41PfServing &serve);

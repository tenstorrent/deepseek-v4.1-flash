// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Next prefill's plan of a pass's expert stage (npf.h): from the rows each expert has, its chains of units, the
// round and the tiles each chain runs in, and each tile's list of units. One source for the plan tile and for the host,
// which runs it to check a bench: freestanding, no allocation.
#pragma once

#include "npf/npf.h"

#define TT_NPF_PLAN_TILES 160u
static_assert(TT_NPF_PACER_TILES == TT_NPF_PLAN_TILES, "a pacer tile plans its program tiles' units");
#define TT_NPF_PLAN_COLUMNS 16u
#define TT_NPF_PLAN_COLUMN_TILES 16u
#define TT_NPF_PLAN_SUMS_TILES 4u
// The stages around the expert stage that a plan tile gives their gos, in the order a pass meets them: the mixes
// of the streams that come in, the site that makes the expert stage's x and new streams from them, the mixes of
// those streams, and the site that takes the rows' sums into them. A stage is up to TT_NPF_PLAN_STAGE_TILES tiles,
// each over its own rows, with one go_addr; a layout may have none of a stage. A stage's go names the last pass its
// tiles may take, which can be passes ahead of the one they are on. Then the attention's, whose y the first site
// takes: the q tiles, the core tiles, wo_a's and wo_b's (npf.h), each a pass at most past the stage that reads what
// it writes, so that their stores are two places each. A source layer's compress tile takes a pass after its q
// tiles and before its core tiles, which attend the entries it writes. The pass's rows come in through the tiles
// of TT_NPF_STAGE_IN where a layout has them (layer 0's rows in, TtNpfEmbedJob; a link's lander, TtNpfLinkJob), a
// pass before any stage that reads it, and leave through those of TT_NPF_STAGE_OUT (a link's sender) once its
// last site has made them; a layout with neither has its rows in DRAM and leaves them there. A source layer's
// scan tiles (TT_NPF_STAGE_SCAN, TtNpfScanJob) take a pass after its q tiles, whose scan operands they read, and
// its compress tile, whose index K they read, and before its core tiles, which attend what they select.
// A layout with wkv tiles (TT_NPF_STAGE_WKV) and site tiles again (TT_NPF_STAGE_ENGRAM) runs Engram's add for the
// layer after this one on the pass's rows as they leave (npf.h, TtNpfSiteJob's engram_addr): the wkv tiles take a
// pass once its rows are in, their x with them, the site tiles once the last site and the wkv tiles have answered
// it, and the rows that go on are theirs.
// A table chip's layout has lookup tiles (TT_NPF_STAGE_LOOKUP, TtNpfLookupJob) between its lander and its sender:
// they take a pass once its rows' records are in and leave them for the sender.
#define TT_NPF_STAGE_MIX_IN 0u
#define TT_NPF_STAGE_SITE_IN 1u
#define TT_NPF_STAGE_MIX_OUT 2u
#define TT_NPF_STAGE_SITE_OUT 3u
#define TT_NPF_STAGE_Q 4u
#define TT_NPF_STAGE_CORE 5u
#define TT_NPF_STAGE_OA 6u
#define TT_NPF_STAGE_OB 7u
#define TT_NPF_STAGE_COMPRESS 8u
#define TT_NPF_STAGE_IN 9u
#define TT_NPF_STAGE_OUT 10u
#define TT_NPF_STAGE_SCAN 11u
#define TT_NPF_STAGE_WKV 12u
#define TT_NPF_STAGE_ENGRAM 13u
#define TT_NPF_STAGE_LOOKUP 14u
// Rows by token (TtNpfEmbedJob), a stage of their own after the rows' landers: with a lander their tokens come in
// its records, and the pass's rows are in once both stages have answered it. A table chip's lookup tiles wait
// for its landers alone.
#define TT_NPF_STAGE_EMBED 15u
#define TT_NPF_PLAN_STAGES 16u
// The passes a stage of the attention may be given past those its reader has done: a layout's attention_places,
// these a pass's of the largest size.
#define TT_NPF_ATTENTION_PLACES 2u
// The places of a layer's inputs as its rows come in: a pass's are read until its first site is done. A layout's
// in_places; these are those of a pass of the largest size, and smaller passes have more.
#define TT_NPF_IN_PLACES 4u
// The places of what the first site and the expert stage make for the last site (the streams between them, the
// rows' x and their sums): a pass's are read until its last site is done. A layout's site_places, as in_places.
#define TT_NPF_SITE_PLACES 4u
#define TT_NPF_PLAN_STAGE_TILES 16u
// A stage's tiles are `lanes` lanes of as many tiles each, a lane after another: lane l's tiles do every lanes-th
// pass from pass l, so the lanes' passes run side by side (a stage whose time a pass does not shrink with its rows).
struct TtNpfStage {
    uint32_t tiles;
    uint32_t go_addr;
    uint32_t coord[TT_NPF_PLAN_STAGE_TILES];
    uint32_t lanes;
    uint32_t pad[13];
};
static_assert(sizeof(TtNpfStage) == 128u);
// The tiles' answers at the plan tile: the units tiles', the sums tiles', then the merge tile's; and from
// npf_plan_stage_answer on the stages' tiles'.
constexpr uint32_t npf_plan_stage_answer(uint32_t stage, uint32_t tile) {
    return TT_NPF_PLAN_TILES + TT_NPF_PLAN_SUMS_TILES + 1u + stage * TT_NPF_PLAN_STAGE_TILES + tile;
}
#define TT_NPF_PLAN_ANSWERS npf_plan_stage_answer(TT_NPF_PLAN_STAGES, 0u)
// Why a plan tile gave a pass up, in its cycles' words from TT_NPF_PLAN_GAVE_UP_WORD: the reason, the pass and what
// it was over. A route that names no expert (the expert); more chains than TT_NPF_PLAN_CHAINS or rounds than
// TT_NPF_PLAN_ROUNDS (the chains); a tile's units past its list (the tile); one expert's routes past the work area's
// room (its rows); a lap's units past those its hidden records hold (its units). A pacer's also for a post whose laps
// it does not take (TtNpfPacerJob's chunk_laps), at the lap after the last given (the post's first lap), and for a
// home's counted rows that are not its rows' or whose shared chains would not start on a unit's row (their first).
#define TT_NPF_PLAN_GAVE_UP_WORD 10u
// After them, what its passes packed to: the most rounds of a pass, the passes' rounds in all, the most chains.
#define TT_NPF_PLAN_PACKED_WORD 13u
#define TT_NPF_PLAN_GAVE_UP_ROUTE 1u
#define TT_NPF_PLAN_GAVE_UP_CHAINS 2u
#define TT_NPF_PLAN_GAVE_UP_ROUNDS 3u
#define TT_NPF_PLAN_GAVE_UP_LIST 4u
#define TT_NPF_PLAN_GAVE_UP_RUN 5u
#define TT_NPF_PLAN_GAVE_UP_PAIRS 6u
#define TT_NPF_PLAN_GAVE_UP_HIDDEN 7u
#define TT_NPF_PLAN_GAVE_UP_POST 8u
#define TT_NPF_PLAN_GAVE_UP_COUNTED 9u
// A pacer's seeks lie between its plans' parts' cycles and those words.
static_assert(1u + 4u <= TT_NPF_PACER_SEEKS_WORD && TT_NPF_PACER_SEEKS_WORD + 2u <= TT_NPF_PLAN_GAVE_UP_WORD);
#define TT_NPF_PLAN_CHAINS 2048u
// The rounds of a pass: the units a tile's list can take.
#define TT_NPF_PLAN_ROUNDS 128u
// The units of the longest chain: an expert of more rows is read again, a chain each.
#define TT_NPF_PLAN_CHAIN_UNITS 8u

// A chip's units tiles as the plan takes them: the tiles in the order of their columns, a column's from north to
// south, a unit feeding the tile before its own; each column's first tile, its tiles, and the DRAM column its tiles
// read experts from (`side`: the one west of them). list_addr, counts_addr and go_addr are every units tile's
// (TtNpfUnitsJob), a tile's list of `list_units` units and a second after it, a pass's by its parity; the
// `sums_tiles` sums tiles are at sums_coord, a tile's go at sums_go_addr; the sorted routes, the units' lists, go to
// lists_addr of the endpoint lists_coord, a pass's lists_span past it by its parity. The router tiles, a group
// each, are at router_coord and the merge tile at merge_coord, their gos at router_go_addr and merge_go_addr; the
// stages around the expert stage are `stage`, and in_places, site_places and attention_places the places of a
// pass's inputs, of what its first site and expert stage make, and of what a stage makes for the one after it
// (TT_NPF_IN_PLACES, TT_NPF_SITE_PLACES, TT_NPF_ATTENTION_PLACES). With shared_shares past 1 the shared expert's
// units are that many shares of their banks, a chain each on tiles of its own (units in parts, TtNpfPacerJob).
// With round_chains a chip streams the banks of that many chains at once at the most, the shared expert's among
// them, whatever a pass's routes (npf_plan_place); 0 for no such bound. odd_banks_noc1 is the in-place bench's
// reproducer (TT_NPF_UNIT_NOC1) and 0 everywhere else: a pipeline's plan tile fails a layout that has it.
// hidden_units is the units of a lap that units in parts have hidden records for (TtNpfPacerJob).
struct TtNpfLayout {
    uint32_t tiles;
    uint32_t columns;
    uint32_t chain_units;
    uint32_t list_addr;
    uint32_t counts_addr;
    uint32_t go_addr;
    uint32_t sums_tiles;
    uint32_t sums_go_addr;
    uint32_t lists_coord;
    uint32_t lists_addr;
    uint32_t lists_span;
    uint32_t list_units;
    uint32_t sums_coord[TT_NPF_PLAN_SUMS_TILES];
    uint32_t router_coord[TT_DSV41_BLOCK_CHIPS];
    uint32_t router_go_addr;
    uint32_t merge_coord;
    uint32_t merge_go_addr;
    uint32_t in_places;
    uint32_t site_places;
    uint32_t attention_places;
    uint32_t kept_places;
    uint32_t shared_shares;
    uint32_t round_chains;
    uint32_t odd_banks_noc1;
    uint32_t hidden_units;
    uint32_t pad[13];
    TtNpfStage stage[TT_NPF_PLAN_STAGES];
    uint32_t column_first[TT_NPF_PLAN_COLUMNS];
    uint32_t column_tiles[TT_NPF_PLAN_COLUMNS];
    uint32_t column_side[TT_NPF_PLAN_COLUMNS];
    uint32_t coord[TT_NPF_PLAN_TILES];
};
static_assert(sizeof(TtNpfLayout) % 64u == 0u);

// A chain: `units` units over `rows` of its expert's rows from `first`, the expert its place among the layer's
// (TtNpfExpert: the shared one's copies apart). It runs in round `round` on the `units` tiles from `tile` of the
// layout's order, which are one column's. Of its units' banks it is share `share` of `shares`.
struct NpfPlanChain {
    uint32_t first;
    uint32_t rows;
    uint16_t place;
    uint16_t units;
    uint16_t tile;
    uint16_t round;
    uint16_t share;
    uint16_t shares;
};

struct NpfPlan {
    uint32_t chains;
    uint32_t rounds;
    // Each place's first route among the pass's routes sorted by place, a place's run in whole 64 B lines; the
    // shared expert's copies share its run, the rows in order.
    uint32_t run[TT_NPF_EXPERT_PLACES + 1u];
    NpfPlanChain chain[TT_NPF_PLAN_CHAINS];
    // The chains in the order of their rounds, and each round's first among them.
    uint16_t order[TT_NPF_PLAN_CHAINS];
    uint16_t round_first[TT_NPF_PLAN_ROUNDS + 1u];
    // The tiles a round has left of each column.
    uint8_t room[TT_NPF_PLAN_ROUNDS][TT_NPF_PLAN_COLUMNS];
    uint16_t tile_units[TT_NPF_PLAN_TILES];
};

constexpr uint32_t npf_plan_line_routes = 64u / uint32_t(sizeof(TtNpfRoute));

// The chains from the routed experts' row counts and the shared expert's rows `shared`, and the places' runs: a
// pass's, or a stream's of passes of `pass_rows` rows, the shared expert's copy a row's place in its own pass says.
// The shared expert's rows are `shared.count` in the stream's order whose first is the row `shared.first` of its
// pass. False when the chains pass the plan's room.
static inline bool npf_plan_chains(NpfPlan &plan, const TtNpfLayout &layout, const uint32_t *counts,
                                   TtNpfCounted shared, uint32_t pass_rows) {
    const uint32_t chain_rows = layout.chain_units * TT_NPF_UNIT_ROWS;
    plan.chains = 0u;
    uint32_t run = 0u;
    // A chain's shares, each a chain: false past the plan's room.
    const auto add = [&](const NpfPlanChain &chain) {
        if (plan.chains + chain.shares > TT_NPF_PLAN_CHAINS) {
            return false;
        }
        for (uint32_t share = 0; share < chain.shares; ++share) {
            plan.chain[plan.chains] = chain;
            plan.chain[plan.chains++].share = uint16_t(share);
        }
        return true;
    };
    for (uint32_t e = 0; e <= TT_DSV41_EXPERTS; ++e) {
        // The shared expert's chains are within a pass, whose rows' copies its sums tiles know by the row.
        const bool routed = e < TT_DSV41_EXPERTS;
        const uint32_t all = routed ? counts[e] : shared.count, piece = routed ? all : pass_rows;
        const uint32_t from = routed ? 0u : shared.first;
        plan.run[e] = run;
        run += (all + npf_plan_line_routes - 1u) / npf_plan_line_routes * npf_plan_line_routes;
        const uint32_t shares = e < TT_DSV41_EXPERTS || layout.shared_shares == 0u ? 1u : layout.shared_shares;
        for (uint32_t first = 0, count = 0; first < all; first += count) {
            // A chain ends with its rows, its pass, or the rows of its pass that one reading of the expert takes.
            const uint32_t at = (from + first) % piece, rest = all - first;
            const uint32_t left = piece - at < rest ? piece - at : rest, room = chain_rows - at % chain_rows;
            count = left < room ? left : room;
            const uint32_t place = routed ? e : e + npf_shared_copy(at, chain_rows);
            if (!add({first, count, uint16_t(place), uint16_t((count + TT_NPF_UNIT_ROWS - 1u) / TT_NPF_UNIT_ROWS), 0u,
                      0u, 0u, uint16_t(shares)})) {
                return false;
            }
        }
    }
    plan.run[TT_DSV41_EXPERTS + 1u] = plan.run[TT_DSV41_EXPERTS];
    plan.run[TT_NPF_EXPERT_PLACES] = run;
    return true;
}

// Whether a plan of chains of `chain_units` units takes `shared` as the shared expert's rows of one pass of `rows`
// rows: they are the pass's, and with units in parts (`parts`) each of its units has a hidden record of its own,
// which they have when every chain starts on a unit's row from the first: the rows start on a unit's row of the
// pass, or lie in one chain's.
static inline bool npf_plan_takes_shared(uint32_t chain_units, TtNpfCounted shared, uint32_t rows, bool parts) {
    const uint32_t chain_rows = chain_units * TT_NPF_UNIT_ROWS, last = shared.first + shared.count - 1u;
    const bool by_units = shared.count == 0u || shared.first % TT_NPF_UNIT_ROWS == 0u ||
                          shared.first / chain_rows == last / chain_rows;
    return npf_counted_within(shared, rows) && (!parts || by_units);
}

// The DRAM column a place's expert is read from: the side of the chip whose tiles are nearest it.
static inline uint32_t npf_plan_side(const volatile TtNpfExpert *experts, uint32_t place) {
    return experts[place].channel / (TT_BH_DRAM_CHANNELS / 2u);
}

// A column of `side` with `length` tiles left in round `round`, the one with the most left when `most`, else the
// first; the layout's columns when none has.
static inline uint32_t npf_plan_column(const NpfPlan &plan, const TtNpfLayout &layout, uint32_t side, uint32_t round,
                                       uint32_t length, bool most) {
    uint32_t found = layout.columns;
    for (uint32_t c = 0; c < layout.columns; ++c) {
        const bool takes = layout.column_side[c] == side && plan.room[round][c] >= length;
        const bool better = found == layout.columns || (most && plan.room[round][c] > plan.room[round][found]);
        if (takes && better) {
            found = c;
        }
        if (takes && !most) {
            break;
        }
    }
    return found;
}

// Each chain's round and tiles. A round takes of each column as many chains, end to end, as the column has tiles.
// The pass has a bound of rounds: what its units need of all the tiles and an eighth more. Within it a chain goes
// whole to the first round with room for it in a column, of its expert's side before the other's, the longest
// chains first, so the short ones fill what the long ones leave: a round is a unit's time, more than the other
// side's DRAM column costs a chain. A chain that fits nowhere whole is
// cut: its first units to the round and column with the most tiles left, its side's first, and the rest is a
// shorter chain of its own (its expert is read again). So an expert of most of a pass's rows does not wait for the
// few columns as long as its chains, and one side's work does not wait while the other's tiles are free. A chain
// takes about a unit's time whatever its length, so a round's chains end together and a pass is its rounds. False
// when the chains or the rounds pass the plan's.
// With the layout's round_chains the first round takes that many chains at the most, the longest, and every other
// chain runs behind one of them: on the last of that chain's tiles, its first unit on the same tile as that
// chain's first, in the round after those already behind it, its side's before the other's. A tile runs a unit at
// a time and only a chain's first unit reads banks from DRAM, so no more chains than the first round's stream at
// once, and no chain is cut.
static inline bool npf_plan_place(NpfPlan &plan, const TtNpfLayout &layout, const volatile TtNpfExpert *experts) {
    constexpr uint16_t waiting = 0xFFFFu;
    uint32_t units = 0u;
    for (uint32_t c = 0; c < plan.chains; ++c) {
        units += plan.chain[c].units;
        plan.chain[c].round = waiting;
    }
    uint32_t bound = (units + layout.tiles - 1u) / layout.tiles;
    bound += bound / 8u + 1u;
    bound = bound < TT_NPF_PLAN_ROUNDS ? bound : TT_NPF_PLAN_ROUNDS;
    for (uint32_t r = 0; r < TT_NPF_PLAN_ROUNDS; ++r) {
        for (uint32_t c = 0; c < layout.columns; ++c) {
            plan.room[r][c] = uint8_t(layout.column_tiles[c]);
        }
    }
    // A chain's place: the first round within the bound with a column that takes `length` tiles, one of `side`
    // before one of the other.
    struct At {
        uint32_t round, column;
    };
    const auto whole = [&](uint32_t side, uint32_t length, uint32_t from) {
        for (uint32_t n = 2u * from; n < 2u * bound; ++n) {
            const uint32_t c = npf_plan_column(plan, layout, n % 2u ? 1u - side : side, n / 2u, length, false);
            if (c != layout.columns) {
                return At{n / 2u, c};
            }
        }
        return At{bound, layout.columns};
    };
    // The round and column of `side` with the most tiles left within the bound.
    const auto widest = [&](uint32_t side) {
        At at{bound, layout.columns};
        for (uint32_t r = 0; r < bound; ++r) {
            const uint32_t c = npf_plan_column(plan, layout, side, r, 1u, true);
            if (c != layout.columns && (at.round == bound || plan.room[r][c] > plan.room[at.round][at.column])) {
                at = {r, c};
            }
        }
        return at;
    };
    const auto take = [&](NpfPlanChain &chain, const At &at) {
        chain.tile =
            uint16_t(layout.column_first[at.column] + layout.column_tiles[at.column] - plan.room[at.round][at.column]);
        chain.round = uint16_t(at.round);
        plan.room[at.round][at.column] = uint8_t(plan.room[at.round][at.column] - chain.units);
    };
    // The first round's chains under round_chains, and the rounds each has with those behind it.
    uint16_t led[TT_NPF_PLAN_TILES];
    uint8_t behind[TT_NPF_PLAN_TILES];
    uint32_t firsts = 0u;
    if (layout.round_chains > TT_NPF_PLAN_TILES) {
        return false;
    }
    for (uint32_t length = TT_NPF_PLAN_CHAIN_UNITS; length; --length) {
        // The first round of each side that may still have room for a whole chain this long.
        uint32_t from[2] = {0u, 0u};
        for (uint32_t c = 0; c < plan.chains; ++c) {
            if (plan.chain[c].units != length || plan.chain[c].round != waiting) {
                continue;
            }
            const uint32_t side = npf_plan_side(experts, plan.chain[c].place);
            if (layout.round_chains) {
                uint32_t column = firsts < layout.round_chains ? npf_plan_column(plan, layout, side, 0u, length, false)
                                                               : layout.columns;
                if (column == layout.columns && firsts < layout.round_chains) {
                    column = npf_plan_column(plan, layout, 1u - side, 0u, length, false);
                }
                if (column != layout.columns) {
                    take(plan.chain[c], At{0u, column});
                    led[firsts] = uint16_t(c);
                    behind[firsts++] = 1u;
                    continue;
                }
                uint32_t found = firsts;
                for (uint32_t f = 0; f < firsts; ++f) {
                    const bool near = npf_plan_side(experts, plan.chain[led[f]].place) == side;
                    const bool nearer = found == firsts || behind[f] < behind[found] ||
                                        (behind[f] == behind[found] && near &&
                                         npf_plan_side(experts, plan.chain[led[found]].place) != side);
                    found = nearer ? f : found;
                }
                if (found == firsts || behind[found] == TT_NPF_PLAN_ROUNDS) {
                    return false;
                }
                const NpfPlanChain &ahead = plan.chain[led[found]];
                plan.chain[c].tile = uint16_t(ahead.tile + ahead.units - length);
                plan.chain[c].round = behind[found]++;
                continue;
            }
            At at = whole(side, length, from[side]);
            from[side] = at.round;
            if (at.round != bound) {
                take(plan.chain[c], at);
                continue;
            }
            // Nowhere whole: its first units where the most tiles are left, the rest a chain of its own. With no
            // tile left within the bound, the bound is a round more.
            at = widest(side);
            if (at.round == bound) {
                at = widest(1u - side);
            }
            if (at.round == bound && bound == TT_NPF_PLAN_ROUNDS) {
                return false;
            }
            if (at.round == bound) {
                ++bound;
                at = widest(side);
            }
            if (at.round == bound) {
                at = widest(1u - side);
            }
            NpfPlanChain &rest = plan.chain[c];
            const uint32_t room = plan.room[at.round][at.column];
            if (room >= length) {
                take(rest, at);
                continue;
            }
            if (plan.chains == TT_NPF_PLAN_CHAINS) {
                return false;
            }
            NpfPlanChain &first = plan.chain[plan.chains++];
            first = {rest.first, room * TT_NPF_UNIT_ROWS, rest.place, uint16_t(room), 0u, 0u, rest.share, rest.shares};
            take(first, at);
            rest.first += room * TT_NPF_UNIT_ROWS;
            rest.rows -= room * TT_NPF_UNIT_ROWS;
            rest.units = uint16_t(length - room);
        }
    }
    // The chains by round: each round's first, then each chain to its round's next.
    uint16_t next[TT_NPF_PLAN_ROUNDS];
    for (uint32_t r = 0; r <= TT_NPF_PLAN_ROUNDS; ++r) {
        plan.round_first[r] = 0u;
    }
    for (uint32_t c = 0; c < plan.chains; ++c) {
        ++plan.round_first[plan.chain[c].round + 1u];
    }
    plan.rounds = 0u;
    for (uint32_t r = 0; r < TT_NPF_PLAN_ROUNDS; ++r) {
        plan.rounds = plan.round_first[r + 1u] ? r + 1u : plan.rounds;
        plan.round_first[r + 1u] = uint16_t(plan.round_first[r + 1u] + plan.round_first[r]);
        next[r] = plan.round_first[r];
    }
    for (uint32_t c = 0; c < plan.chains; ++c) {
        plan.order[next[plan.chain[c].round]++] = uint16_t(c);
    }
    return true;
}

// Every unit of the plan to `emit(tile, index, unit, share, shares, place, first)`, a tile's in the order it runs
// them, with the share of its banks its chain is (NpfPlanChain), its expert's place and the first of its rows among
// that place's: the rounds in turn, a
// chain's first unit on its last tile, each unit feeding the tile before it. A chain's first unit reads its expert
// through `read` (TtNpfStores'), its channel's endpoints in turn; a unit's list is its 64 routes of the sorted
// routes at lists_addr of the endpoint lists_coord. Returns the units.
template<typename Emit>
static inline uint32_t npf_plan_units(NpfPlan &plan, const TtNpfLayout &layout, const volatile TtNpfExpert *experts,
                                      const volatile uint32_t (*read)[TT_BH_DRAM_ENDPOINTS], uint32_t lists_coord,
                                      uint32_t lists_addr, Emit &&emit) {
    const auto counts = [&](uint32_t index) { return layout.counts_addr + index * uint32_t(sizeof(TtNpfUnitCounts)); };
    uint32_t units = 0u;
    for (uint32_t t = 0; t < layout.tiles; ++t) {
        plan.tile_units[t] = 0u;
    }
    for (uint32_t j = 0; j < plan.chains; ++j) {
        const NpfPlanChain &chain = plan.chain[plan.order[j]];
        const volatile TtNpfExpert &expert = experts[chain.place];
        const uint32_t run = plan.run[chain.place] + chain.first;
        for (uint32_t i = 0; i < chain.units; ++i) {
            const uint32_t t = chain.tile + chain.units - 1u - i, last = i + 1u == chain.units;
            const uint32_t left = chain.rows - i * TT_NPF_UNIT_ROWS;
            const uint32_t count = left < TT_NPF_UNIT_ROWS ? left : TT_NPF_UNIT_ROWS;
            TtNpfUnit unit;
            unit.rows = (count + TT_MVMUL_TILE_DIM - 1u) / TT_MVMUL_TILE_DIM * TT_MVMUL_TILE_DIM;
            unit.count = count;
            unit.chain = (i ? TT_NPF_UNIT_FED : 0u) | (last ? 0u : TT_NPF_UNIT_FEEDS) |
                         (expert.addr & TT_NPF_EXPERT_WIDE ? TT_NPF_UNIT_WIDE : 0u) |
                         (expert.addr & TT_NPF_EXPERT_STRIPED ? TT_NPF_UNIT_STRIPED : 0u) |
                         (layout.odd_banks_noc1 ? TT_NPF_UNIT_NOC1 : 0u);
            unit.coord = read[expert.channel][(chain.tile + chain.round) % TT_BH_DRAM_ENDPOINTS];
            unit.expert_addr = expert.addr & ~63u;
            unit.from_coord = i ? layout.coord[t + 1u] : 0u;
            unit.from_counts = i ? counts(plan.tile_units[t + 1u] - 1u) : 0u;
            unit.to_coord = last ? 0u : layout.coord[t - 1u];
            unit.to_counts = last ? 0u : counts(plan.tile_units[t - 1u]);
            unit.rows_coord = lists_coord;
            unit.rows_addr = lists_addr + (run + i * TT_NPF_UNIT_ROWS) * uint32_t(sizeof(TtNpfRoute));
            unit.column = npf_record_column(expert.channel);
            unit.bank_first = 0u;
            unit.bank_count = 0u;
            unit.hidden_channel = 0u;
            unit.hidden_addr = 0u;
            emit(t, uint32_t(plan.tile_units[t]++), unit, chain.share, chain.shares, chain.place,
                 chain.first + i * TT_NPF_UNIT_ROWS);
            ++units;
        }
    }
    return units;
}

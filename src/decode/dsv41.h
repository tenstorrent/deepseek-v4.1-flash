// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// DeepSeek V4.1 Flash EP32 decode: the model's shapes and its jobs on the EP32 firmware
// (ep32.h), shared by the host and the image.
#pragma once

#include "fw/constants.h"
#include "decode/dsv41_engram.h"
#include "runtime/ep32.h"

#include <stdint.h>

// The low-latency track's code: the host's view and the dsv41_ll image's (rules.py,
// TT_FW_LOWLAT). Every other image is built without it and stays the bytes it was before the track came in: each
// `#if TT_DSV41_LOWLAT` is a place where it would not.
#if defined(__riscv) && !defined(TT_FW_LOWLAT)
#define TT_DSV41_LOWLAT 0
#else
#define TT_DSV41_LOWLAT 1
#endif

// The model's shapes (release config.json).
#define TT_DSV41_DIM 5120u
#define TT_DSV41_EXPERT_INTER 2304u
#define TT_DSV41_EXPERTS 384u
#define TT_DSV41_CHIP_EXPERTS 12u
#define TT_DSV41_TOP_K 6u
// The owners of a chip's users; an owner's global id is chip * TT_DSV41_CHIP_OWNERS + its index on the chip.
#define TT_DSV41_CHIP_OWNERS 2u
// A block: the 8 chips at two adjacent line positions, the chip at ring position x and line position y in block
// y / 2 at place (y % 2) * 4 + x. The block's rows are its chips' users in wave order, each chip's owners' in turn
// (dsv41_block_row). Place p's chip holds columns [p TT_DSV41_SLICE, (p + 1) TT_DSV41_SLICE) of every block row's
// residual in groups of TT_DSV41_GROUP_ROWS rows, group g the block's rows from g TT_DSV41_GROUP_ROWS, summed by
// members (its summers, of 1 to TT_DSV41_GROUP_ROWS rows each); its column owner o sends the block's rows [o R / 2, (o
// + 1) R / 2) (R its rows) on in the AG8.
#define TT_DSV41_BLOCK_CHIPS 8u
#define TT_DSV41_SLICE (TT_DSV41_DIM / TT_DSV41_BLOCK_CHIPS)
#define TT_DSV41_SLICE_BYTES (TT_DSV41_SLICE * 2u)
#define TT_DSV41_SLICE_EXPONENTS (TT_DSV41_SLICE / 16u)
#define TT_DSV41_GROUP_ROWS 4u
#define TT_DSV41_GROUP_VALUES (TT_DSV41_GROUP_ROWS * TT_DSV41_SLICE)
// A group's slices in BFP8 as the packer leaves them: an exponent a 16 values, then the values; row r's are its
// TT_DSV41_SLICE_EXPONENTS exponents and its TT_DSV41_SLICE values in them.
#define TT_DSV41_GROUP_SLICE_BYTES (TT_DSV41_GROUP_VALUES + TT_DSV41_GROUP_VALUES / 16u)
// A user's rows of a step: at most (what a user's areas and tables hold) and at least (a block's, a chip's or a run's
// users at most are its rows over these).
#define TT_DSV41_MAX_USER_ROWS 6u
#define TT_DSV41_MIN_USER_ROWS 4u
// The rows a user the layouts naming it are built on: the index q's pairs and weights, the compressor's slab, its keys
// and their Dst rows, an attention member's entries of its user. Until they go by the shape's, the only rows a user a
// launch states that run (dsv41_shape_runs).
#define TT_DSV41_STEP_USER_ROWS 4u
static_assert(TT_DSV41_MIN_USER_ROWS <= TT_DSV41_STEP_USER_ROWS && TT_DSV41_STEP_USER_ROWS <= TT_DSV41_MAX_USER_ROWS);
// A chip's summers: a block's rows in order over `summers` summers, the first rows % summers one row more than the
// others; summer s sums its rows of the chip's columns.
#define TT_DSV41_MAX_SUMMERS 128u
#define TT_DSV41_NO_SUMMER 0xFFFFFFFFu
// A block's rows, of `chip_users` users a chip.
constexpr uint32_t dsv41_block_rows(uint32_t chip_users) {
    return TT_DSV41_BLOCK_CHIPS * chip_users;
}
// A summer's rows at most, and its area of a rank's (whole 512-value chunks, as the sum takes them).
#define TT_DSV41_SUMMER_ROWS 3u
#define TT_DSV41_SUM_RANK_VALUES ((TT_DSV41_SUMMER_ROWS * TT_DSV41_SLICE + 511u) / 512u * 512u)
#if TT_DSV41_LOWLAT
// Whether `summers` summers sum a block of `rows` rows.
constexpr bool dsv41_summers_run(uint32_t summers, uint32_t rows) {
#else
// Whether `summers` summers sum a block of `chip_users` users a chip.
constexpr bool dsv41_summers_run(uint32_t summers, uint32_t chip_users) {
    const uint32_t rows = dsv41_block_rows(chip_users);
#endif
    return summers && summers <= TT_DSV41_MAX_SUMMERS && summers <= rows && rows <= summers * TT_DSV41_SUMMER_ROWS;
}
// Summer s's first block row and its rows, of a block's `rows` over `summers`.
constexpr uint32_t dsv41_summer_first(uint32_t s, uint32_t rows, uint32_t summers) {
    const uint32_t longer = rows % summers;
    return s * (rows / summers) + (s < longer ? s : longer);
}
constexpr uint32_t dsv41_summer_rows(uint32_t s, uint32_t rows, uint32_t summers) {
    return rows / summers + (s < rows % summers ? 1u : 0u);
}
// The summer of block row `row`.
constexpr uint32_t dsv41_row_summer(uint32_t row, uint32_t rows, uint32_t summers) {
    const uint32_t base = rows / summers, longer = rows % summers, split = longer * (base + 1u);
    return row < split ? row / (base + 1u) : longer + (row - split) / base;
}
// Whether each of a block's `summers` summers has its rows in one run of `run` block rows (a layer's pair of waves):
// a summer is done with a pair's wo_b words at once (TT_DSV41_ROUTER_PULLS_ADDR).
constexpr bool dsv41_summers_in_runs(uint32_t rows, uint32_t summers, uint32_t run) {
    for (uint32_t first = run; first < rows; first += run) {
        if (dsv41_summer_first(dsv41_row_summer(first, rows, summers), rows, summers) != first) {
            return false;
        }
    }
    return true;
}
// A token's row on the grid: the dim in BFP8 as unpacker 0 reads a tensor of it, an exponent a 16 values and then the
// values, a byte each.
#define TT_DSV41_ROW_BYTES (TT_DSV41_DIM + TT_DSV41_DIM / TT_MVMUL_TILE_DIM)
// A piece on the links: a row's bytes of payload, sums of squares, a header and the pump's tail (see TT_DSV41_PIECE_ROW
// below). A producer stages the header and tail (TT_DSV41_PIECE_STAGE_BYTES), an owner's pieces the sums of squares
// before them (TT_DSV41_OWNER_STAGE_BYTES); a stage goes to the end of its slot.
#define TT_DSV41_PIECE_SQUARES_BYTES 64u
#define TT_DSV41_PIECE_BYTES (TT_DSV41_ROW_BYTES + TT_DSV41_PIECE_SQUARES_BYTES + 32u)
#define TT_DSV41_PIECE_HEADER_AT (TT_DSV41_PIECE_BYTES - 32u)
#define TT_DSV41_PIECE_SLOT_BYTES (TT_DSV41_PIECE_BYTES + TT_XFER_TAIL_BYTES)
#define TT_DSV41_PIECE_STAGE_BYTES (32u + TT_XFER_TAIL_BYTES)
#define TT_DSV41_OWNER_STAGE_BYTES (TT_DSV41_PIECE_SQUARES_BYTES + TT_DSV41_PIECE_STAGE_BYTES)
// A landed row's slot in its team: the row, then its tail. A row is x
// times its norm's weight; `scale` is the norm's inverse RMS of x (1 for a launch's first rows), which the experts'
// SwiGLU applies to its gate and up. `weight` is the row's route's weight of this rank (TtDsv41Route), which rides
// with the row to its summers.
struct TtDsv41SlotTail {
    uint32_t nonce;
    float weight;
    uint16_t owner; // Global.
    uint8_t user;   // The owner's.
    uint8_t rank;
    float scale;
};
static_assert(sizeof(TtDsv41SlotTail) == 16u && __builtin_offsetof(TtDsv41SlotTail, nonce) == 0u &&
              __builtin_offsetof(TtDsv41SlotTail, weight) == 4u && __builtin_offsetof(TtDsv41SlotTail, owner) == 8u &&
              __builtin_offsetof(TtDsv41SlotTail, user) == 10u && __builtin_offsetof(TtDsv41SlotTail, rank) == 11u &&
              __builtin_offsetof(TtDsv41SlotTail, scale) == 12u);
#define TT_DSV41_SLOT_BYTES (TT_DSV41_ROW_BYTES + uint32_t(sizeof(TtDsv41SlotTail)))
// An owner's marker for a chip's teams: the layer's nonce and its rows for each team's expert.
struct TtDsv41Marker {
    uint32_t nonce;
    uint8_t rows[TT_DSV41_CHIP_EXPERTS];
};
static_assert(sizeof(TtDsv41Marker) == 16u);

// The deal of a layer's rows on a chip (the unit queue), one rule for the dealer and the
// host: a unit is at most `slots` rows of one expert, which one team streams that expert's strips for once. An
// expert's first `home` rows are its home unit, its own team's, landed in the team's slots by claim; its rows past
// them are parked and fill its spare units in order. The chip's spare units, the experts taking theirs lowest first,
// go to the teams with no home unit, lowest first, then to every team of the chip in turn, lowest first, round after
// round. A team's units of the layer are its turns: its home unit or its first spare unit, then one a round. A
// layer's units are a count, which nothing here bounds.
struct Dsv41ChipDeal {
    uint16_t spare[TT_DSV41_CHIP_EXPERTS]; // The spare units before expert t's.
    uint8_t idle[TT_DSV41_CHIP_EXPERTS];   // The teams with no home unit, lowest first.
    uint8_t expert[TT_DSV41_CHIP_EXPERTS]; // Turn 0: the chip's expert team t serves, its own when it has no unit.
    uint8_t rows[TT_DSV41_CHIP_EXPERTS];   // Turn 0: team t's rows.
    uint8_t idles;                         // The teams of `idle`.
    uint8_t busy;                          // Turn 0: the teams with rows.
    uint16_t spares;                       // The chip's spare units.
    uint16_t turns;                        // The most turns a team has, 1 with no unit.
};
// The deal of a chip's experts' rows of a layer (`rows`, TT_DSV41_CHIP_EXPERTS of them) at `slots` rows a unit (1 to
// 255) and `home` rows a home unit (0, every row parked, to `slots`), an expert parking at most `park` rows. False
// when an expert's rows are past its home unit and its park, for slots or home out of range, or for a team past 254
// turns.
constexpr bool dsv41_deal_chip(const uint16_t *rows, uint32_t slots, uint32_t home, uint32_t park,
                               Dsv41ChipDeal &deal) {
    constexpr uint32_t teams = TT_DSV41_CHIP_EXPERTS;
    if (slots == 0u || slots > 255u || home > slots) {
        return false;
    }
    deal.idles = 0u;
    deal.busy = 0u;
    for (uint32_t t = 0; t < teams; ++t) {
        if (rows[t] > home + park) {
            return false;
        }
        deal.expert[t] = uint8_t(t);
        deal.rows[t] = uint8_t(rows[t] < home ? rows[t] : home);
        if (deal.rows[t] == 0u) {
            deal.idle[deal.idles++] = uint8_t(t);
        }
    }
    uint32_t spare = 0u;
    for (uint32_t t = 0; t < teams; ++t) {
        deal.spare[t] = uint16_t(spare);
        for (uint32_t left = rows[t] > home ? rows[t] - home : 0u; left; ++spare) {
            const uint32_t unit = left < slots ? left : slots;
            left -= unit;
            if (spare < deal.idles) {
                deal.expert[deal.idle[spare]] = uint8_t(t);
                deal.rows[deal.idle[spare]] = uint8_t(unit);
            }
        }
    }
    // A team's places of a layer, a turn each and one more, in a line's byte (TtDsv41DealLine::skip).
    const uint32_t turns = spare <= deal.idles ? 1u : 2u + (spare - deal.idles - 1u) / teams;
    if (turns > 254u) {
        return false;
    }
    for (uint32_t t = 0; t < teams; ++t) {
        deal.busy = uint8_t(deal.busy + (deal.rows[t] ? 1u : 0u));
    }
    deal.spares = uint16_t(spare);
    deal.turns = uint16_t(turns);
    return true;
}
// A dealt row: its team on the chip, the team's turn and its slot there.
struct Dsv41Dealt {
    uint32_t team, turn, slot;
};
// Row n of the rows of the chip's expert t (a layer's, in claim order) in the chip's deal.
constexpr Dsv41Dealt dsv41_dealt(const Dsv41ChipDeal &deal, uint32_t slots, uint32_t home, uint32_t t, uint32_t n) {
    if (n < home) {
        return {t, 0u, n};
    }
    const uint32_t x = deal.spare[t] + (n - home) / slots, slot = (n - home) % slots;
    if (x < deal.idles) {
        return {deal.idle[x], 0u, slot};
    }
    return {(x - deal.idles) % TT_DSV41_CHIP_EXPERTS, 1u + (x - deal.idles) / TT_DSV41_CHIP_EXPERTS, slot};
}
// A team's unit of a turn: the chip's expert it serves, which of that expert's units it is (0: its home unit, whose
// rows land in its team's slots by claim; u: its rows from (u - 1) * slots on of its park) and its rows, none for no
// unit.
struct Dsv41Unit {
    uint32_t expert, unit, rows;
};
// Team t's unit of its turn `turn` in the chip's deal of its experts' rows `rows`, dsv41_dealt's inverse: its own
// expert's home unit in turn 0, else the chip's spare unit of its place (Dsv41ChipDeal), which is the unit of the
// last expert whose spare units begin at or before it. With no unit it serves its own expert, no row.
constexpr Dsv41Unit dsv41_deal_unit(const Dsv41ChipDeal &deal, const uint16_t *rows, uint32_t slots, uint32_t home,
                                    uint32_t t, uint32_t turn) {
    const uint32_t own = rows[t] < home ? rows[t] : home;
    if (turn == 0u && own) {
        return {t, 0u, own};
    }
    uint32_t x = turn ? deal.idles + (turn - 1u) * TT_DSV41_CHIP_EXPERTS + t : 0u;
    while (turn == 0u && deal.idle[x] != t) {
        ++x;
    }
    if (x >= deal.spares) {
        return {t, 0u, 0u};
    }
    uint32_t e = TT_DSV41_CHIP_EXPERTS - 1u;
    while (deal.spare[e] > x) {
        --e;
    }
    const uint32_t unit = x - deal.spare[e] + 1u, left = rows[e] - home - (unit - 1u) * slots;
    return {e, unit, left < slots ? left : slots};
}
// Whether the `rows` rows of an expert's unit `unit` lie in what its casters land: its home unit's in its team's
// slots, or from (unit - 1) * slots on of its park of `park` rows.
constexpr bool dsv41_unit_parks(uint32_t unit, uint32_t rows, uint32_t slots, uint32_t home, uint32_t park) {
    return rows <= slots && (unit ? (unit - 1u) * slots + rows <= park : rows <= home);
}
// The chip's units of the layer in that deal: turn 0's teams with rows and the spare units past them.
constexpr uint32_t dsv41_deal_units(const Dsv41ChipDeal &deal) {
    return deal.busy + (deal.spares > deal.idles ? deal.spares - deal.idles : 0u);
}
// Team t's units of the layer in that deal: its turn 0's with rows, then one a round while the spare units last.
constexpr uint32_t dsv41_team_units(const Dsv41ChipDeal &deal, uint32_t t) {
    constexpr uint32_t teams = TT_DSV41_CHIP_EXPERTS;
    const uint32_t round = deal.idles + t;
    return (deal.rows[t] ? 1u : 0u) + (deal.spares > round ? (deal.spares - round + teams - 1u) / teams : 0u);
}
// A team's line (the unit queue), which the chip's dealer casts: one a unit of the team, in the team's sequence, its
// line places since the launch (dsv41_line_addr). `seq` is the place's nonce, the launch's plus the sequence, which
// the team's members wait on. `expert` is the chip's expert whose strips the unit streams (its members' base,
// TtDsv41Bases), `unit` which of that expert's units it is (Dsv41Unit) and `rows` its rows, `layer` its pass, whose
// nonce the rows' tails keep. TT_DSV41_LINE_LAST: the team's last line of the layer, after which its sequence passes
// over `skip` places, so that every team's first line of the next layer is at one place and the 12 are one cast.
// TT_DSV41_LINE_CLEARS: the team's member 0 closes its slot count once the line's rows are in (the team's first line
// of the layer when its expert has no parked row; else the dealer closes it). TT_DSV41_LINE_NEXT: `next` is the expert
// of the team's next unit of the layer, for its ring's plan. `busy` and `units` are the chip's and the team's units of
// the layer, for the pace (255 for more). A line with no row: with LAST the team has no unit in the layer, which it
// still counts one; without, it is the plan of a first unit whose rows are parked, cast with the layer's first lines,
// and the unit's own line follows at the next place once its rows are all in the park. Every later unit's rows are
// parked too, and its line is cast once they are all in: its members then read them from there (dsv41_park_dram).
struct TtDsv41DealLine {
    uint32_t seq;
    uint16_t unit;
    uint8_t expert;
    uint8_t rows;
    uint8_t layer;
    uint8_t flags;
    uint8_t next;
    uint8_t skip;
    uint8_t busy;
    uint8_t units;
    uint8_t reserved[2];
};
static_assert(sizeof(TtDsv41DealLine) == 16u && TT_DSV41_CHIP_EXPERTS <= 256u, "an expert of a chip in a line's byte");
#define TT_DSV41_LINE_LAST 1u
#define TT_DSV41_LINE_CLEARS 2u
#define TT_DSV41_LINE_NEXT 4u
// The line places team t takes in a layer of that deal: one a unit, one more for the plan of a first unit whose rows
// are parked, and one with no unit.
constexpr uint32_t dsv41_team_places(const Dsv41ChipDeal &deal, const uint16_t *rows, uint32_t slots, uint32_t home,
                                     uint32_t t) {
    const uint32_t units = dsv41_team_units(deal, t);
    return units ? units + (dsv41_deal_unit(deal, rows, slots, home, t, 0u).unit ? 1u : 0u) : 1u;
}
// The places the chip's sequence moves on a layer of that deal: the most of a team.
constexpr uint32_t dsv41_deal_places(const Dsv41ChipDeal &deal, const uint16_t *rows, uint32_t slots, uint32_t home) {
    uint32_t places = 1u;
    for (uint32_t t = 0; t < TT_DSV41_CHIP_EXPERTS; ++t) {
        const uint32_t mine = dsv41_team_places(deal, rows, slots, home, t);
        places = mine > places ? mine : places;
    }
    return places;
}
// Team t's line of its place i in the layer `layer` of that deal, the layer taking `places` places from the one of
// nonce `seq` (dsv41_deal_places).
constexpr TtDsv41DealLine dsv41_deal_line(const Dsv41ChipDeal &deal, const uint16_t *rows, uint32_t slots,
                                          uint32_t home, uint32_t seq, uint32_t layer, uint32_t places, uint32_t t,
                                          uint32_t i) {
    const Dsv41Unit first = dsv41_deal_unit(deal, rows, slots, home, t, 0u);
    const uint32_t units = dsv41_team_units(deal, t), plans = first.rows && first.unit ? 1u : 0u;
    const uint32_t mine = units ? units + plans : 1u, chip = dsv41_deal_units(deal);
    const bool plan = i < plans, next = plan || i + 1u < mine, last = i + 1u == mine;
    const Dsv41Unit unit =
        plan ? Dsv41Unit{first.expert, 0u, 0u} : dsv41_deal_unit(deal, rows, slots, home, t, i - plans);
    const Dsv41Unit after = plan   ? first
                            : next ? dsv41_deal_unit(deal, rows, slots, home, t, i - plans + 1u)
                                   : Dsv41Unit{0u, 0u, 0u};
    const bool clears = i == 0u && rows[t] <= home;
    return {tt_nonce_add(seq, i),
            uint16_t(unit.unit),
            uint8_t(unit.expert),
            uint8_t(unit.rows),
            uint8_t(layer),
            uint8_t((last ? TT_DSV41_LINE_LAST : 0u) | (clears ? TT_DSV41_LINE_CLEARS : 0u) |
                    (next ? TT_DSV41_LINE_NEXT : 0u)),
            uint8_t(after.expert),
            uint8_t(last ? places - mine : 0u),
            uint8_t(chip < 255u ? chip : 255u),
            uint8_t(units < 255u ? units : 255u),
            {0u, 0u}};
}
// A member's stream bases (base a pass; TT_DSV41_MOE_BASES_ADDR, host-written): base b is where the strips a
// deal line's expert b names lie, on every DRAM channel alike: the expert's layers `stride` apart from `addr`, its
// strips dealt over the channels from channel `lane` (dsv41_strip_order, dsv41_lane_offset), the member's of its
// order's run r read through each channel's endpoint `endpoint[r]` (tt_bh_dram_coord). The firmware takes a pass's
// base from its line and nothing from its own team, so the host alone says which copy a team streams an expert from
// and through which endpoints.
struct TtDsv41Base {
    uint8_t lane;
    uint8_t endpoint[2];
    uint8_t reserved;
    uint32_t addr;
    uint32_t stride;
};
static_assert(sizeof(TtDsv41Base) == 12u);
// A member's strips of a kind in two runs (an expert's strips over a chip's DRAM channels, below): run r's are the
// kind's strips from the `first`-th on of the pair of channels `pair` and `pair` + 4, run 1's `second` of the
// member's, run 0's the rest.
struct TtDsv41Run {
    uint8_t pair;
    uint8_t first;
};
struct TtDsv41Order {
    TtDsv41Run run[2];
    uint8_t second;
};
// The member's table: its bases, its order of its gate/up strips and of its downs, and `ahead`, the base a pass is
// read ahead from before its line names one.
#define TT_DSV41_MOE_BASES 16u
struct TtDsv41Bases {
    uint32_t count;
    TtDsv41Base base[TT_DSV41_MOE_BASES];
    TtDsv41Order order[2];
    uint8_t ahead;
};
static_assert(TT_DSV41_CHIP_EXPERTS <= TT_DSV41_MOE_BASES && sizeof(TtDsv41Bases) == 208u);
// Whether `slots` slots of `pass_bytes` from `addr`, `stride` apart, lie inside a DRAM channel.
constexpr bool dsv41_base_fits(uint32_t addr, uint32_t stride, uint32_t slots, uint32_t pass_bytes) {
    return uint64_t(addr) + uint64_t(slots - 1u) * stride + pass_bytes <= TT_BH_DRAM_CHANNEL_BYTES;
}

// An expert's BFP4 strips of 16 output rows: gate and up over K = dim, one per chunk of 16 of the hidden layer, and
// down over K = the hidden layer, one per 16 of the dim.
#define TT_DSV41_GATE_UP_K_TILES (TT_DSV41_DIM / TT_MVMUL_TILE_DIM)
#define TT_DSV41_DOWN_K_TILES (TT_DSV41_EXPERT_INTER / TT_MVMUL_TILE_DIM)
#define TT_DSV41_HIDDEN_CHUNKS TT_DSV41_DOWN_K_TILES
#define TT_DSV41_DOWN_STRIPS TT_DSV41_GATE_UP_K_TILES
#define TT_DSV41_GATE_UP_STRIP_BYTES (TT_DSV41_GATE_UP_K_TILES * TT_MVMUL_BFP4_TILE_BYTES)
#define TT_DSV41_DOWN_STRIP_BYTES (TT_DSV41_DOWN_K_TILES * TT_MVMUL_BFP4_TILE_BYTES)
static_assert(TT_STRIP_SECTIONS_WHOLE(TT_DSV41_GATE_UP_K_TILES) && TT_STRIP_SECTIONS_WHOLE(TT_DSV41_DOWN_K_TILES),
              "the experts' strips split into equal sections of whole banks");
// An expert's strips over a chip's DRAM channels. Channels c and c + 4 are
// a pair: their endpoints share NoC rows. A kind's strips (gate/up: a unit's gate, then its up; down) are dealt over
// the four pairs, a quarter a pair, and a pair's in turn over its two channels: the pair's q-th is the kind's
// (8 (q / 2) + pair + 4 (q mod 2))-th. The g-th lies on channel (g + the base's lane) mod 8, dsv41_lane_offset past
// the expert's layer's start there: 8 strips a round at one offset on every channel, the gate/up rounds, then the
// downs'. A channel holds TT_DSV41_EXPERT_LANE_BYTES of an expert's layer. A member reads its strips of a kind from
// two runs (TtDsv41Order), two strips of each in turn while both have two, then run 0's rest, then run 1's:
// dsv41_strip_run and dsv41_strip_order of its strip i of `count`. A lane of 0 or 4 keeps a pair on its rows.
#define TT_DSV41_GATE_UP_STRIPS (2u * TT_DSV41_HIDDEN_CHUNKS)
static_assert(TT_DSV41_GATE_UP_STRIPS % TT_BH_DRAM_CHANNELS == 0u && TT_DSV41_DOWN_STRIPS % TT_BH_DRAM_CHANNELS == 0u,
              "a kind's strips are whole rounds of the channels");
#define TT_DSV41_EXPERT_LANE_BYTES                                                                                     \
    (TT_DSV41_GATE_UP_STRIPS / TT_BH_DRAM_CHANNELS * TT_DSV41_GATE_UP_STRIP_BYTES +                                    \
     TT_DSV41_DOWN_STRIPS / TT_BH_DRAM_CHANNELS * TT_DSV41_DOWN_STRIP_BYTES)
// The strips of each run the member takes two at a time in turn.
constexpr uint32_t dsv41_order_paired(TtDsv41Order order, uint32_t count) {
    return (order.second < count - order.second ? order.second : count - order.second) & ~1u;
}
constexpr uint32_t dsv41_strip_run(TtDsv41Order order, uint32_t count, uint32_t i) {
    const uint32_t paired = dsv41_order_paired(order, count);
    return i < 2u * paired ? (i >> 1) & 1u : i - paired < count - order.second ? 0u : 1u;
}
constexpr uint32_t dsv41_strip_order(TtDsv41Order order, uint32_t count, uint32_t i) {
    const uint32_t paired = dsv41_order_paired(order, count), run = dsv41_strip_run(order, count, i);
    const uint32_t at = i < 2u * paired ? (i >> 2) * 2u + (i & 1u) : run ? i - (count - order.second) : i - paired;
    const uint32_t q = order.run[run].first + at;
    return TT_BH_DRAM_CHANNELS * (q / 2u) + order.run[run].pair + TT_BH_DRAM_PAIRS * (q % 2u);
}
constexpr uint32_t dsv41_lane_offset(bool down, uint32_t g) {
    return down ? TT_DSV41_GATE_UP_STRIPS / TT_BH_DRAM_CHANNELS * TT_DSV41_GATE_UP_STRIP_BYTES +
                      g / TT_BH_DRAM_CHANNELS * TT_DSV41_DOWN_STRIP_BYTES
                : g / TT_BH_DRAM_CHANNELS * TT_DSV41_GATE_UP_STRIP_BYTES;
}
// Whether a member's `count` strips of a kind of `strips`, in its order, are strips of the kind.
constexpr bool dsv41_order_fits(TtDsv41Order order, uint32_t count, uint32_t strips) {
    const uint32_t pair = strips / TT_BH_DRAM_PAIRS;
    return order.second <= count && order.run[0].pair < TT_BH_DRAM_PAIRS && order.run[1].pair < TT_BH_DRAM_PAIRS &&
           order.run[0].first + (count - order.second) <= pair && order.run[1].first + order.second <= pair;
}
// A block of 16 tokens (TT_EP32_TOKEN_BLOCK) over the model's dim in BFP8 sections (TT_EP32_INPUT_BLOCKS_BFP8), and
// over the hidden layer in bf16.
static_assert(TT_DSV41_GATE_UP_K_TILES % TT_EP32_BFP8_SECTION_CHUNKS == 0u);
#define TT_DSV41_TOKEN_BLOCK_BYTES TT_EP32_BFP8_TOKEN_BLOCK_BYTES(TT_DSV41_GATE_UP_K_TILES)
#define TT_DSV41_HIDDEN_BLOCK_BYTES TT_EP32_TOKEN_BLOCK_BYTES(TT_DSV41_DOWN_K_TILES)
// A token's outputs of one down strip, 16 bf16.
#define TT_DSV41_DOWN_TOKEN_BYTES (TT_MVMUL_TILE_DIM * 2u)
// A block's outputs of one strip, [16 tokens][16] bf16.
#define TT_DSV41_TILE_BYTES (TT_EP32_TOKEN_BLOCK * TT_MVMUL_TILE_DIM * 2u)
// The SwiGLU's clamp (release config.json swiglu_limit), FP32 bits.
#define TT_DSV41_SWIGLU_LIMIT_BITS 0x41200000u

// A chip's pumps as its owners and gatherers produce into them (eth_abi.h, TtPumpConfig): pump p's ETH tile, its
// pieces' first tag, its TX ring and slots, and for each lane and dest chip the pump of its first hop. A producer
// claims pieces with a NoC atomic on the pump's TT_PUMP_CLAIM_ADDR, writes each once the pump's credit
// (TT_ETH_CREDIT_ADDR, {credit, xfer_nonce}, read over the NoC while its cached count shows the ring full) leaves room,
// and writes a pump's pieces in claim order, no pump waiting on another's.
struct TtDsv41Pump {
    uint32_t coord;
    uint32_t tag;
    uint32_t ring;
    uint32_t slots;
};
struct TtDsv41Pumps {
    uint32_t count;
    uint32_t xfer_nonce;
    TtDsv41Pump pump[TT_EP32_PUMP_NEXT];
    uint8_t next[2][TT_EP32_CHIPS];
    // The first hops on the block's cube (TT_EP32_PUMP_BLOCK) by lane, a nibble a block place (dsv41_block_next).
    uint32_t block_next[2];
};
static_assert(TT_DSV41_BLOCK_CHIPS * 4u == 32u && TT_EP32_PUMP_NEXT < 16u);

constexpr uint32_t dsv41_block_next(const TtDsv41Pumps &pumps, uint32_t lane, uint32_t place) {
    return pumps.block_next[lane] >> 4u * place & 15u;
}

// The lane the column pieces of team `team`'s gatherer of half `half` take down the line: one lane a gatherer, so it
// claims in no more pumps, and a chip's teams alternate, so a link's two lanes carry the same pieces whichever rings
// lie past it. By the half alone the busiest pumps carried two rings' pieces beside their lane's one (240 pieces a
// layer for 192).
constexpr uint32_t dsv41_column_lane(uint32_t half, uint32_t team) {
    return (half + team) % 2u;
}

#define TT_EP32_KIND_DSV41_MOE 26u
static_assert(TT_EP32_KIND_DSV41_MOE == TT_EP32_KIND_LAND + 1u);

// MoE job: one member of an expert's team, the team being `members` workers of broadcast rectangle `rect` (`tiles`
// Tensix tiles) that stream the expert's strips between them. The member streams `units` gate/up units, each the gate
// strip and then the up strip of hidden chunk first_chunk + u, then `downs` down strips, all BFP4, in that order, each
// from where its pass's base puts it (TtDsv41Bases). It runs `passes` passes (layers, with the same tokens in a
// bench), a pass read ahead from the table's `ahead` base before the pass's deal line names its base; for a base other
// than that one it lets its reads in flight land, drops the pass's strips and streams the pass from the line's base.
// weight_coord, weight_addr and pass_stride are the member's own range, which holds its jobs' sections and no strip:
// pass p's those of its layer slot (dsv41_pass_slot of the job's `slot`), pass_stride a slot from weight_addr on the
// endpoint weight_coord, through which it also reads the tables every channel holds.
// It streams the strips through a ring of two runs of L1, ring_bytes[i] at
// ring_addr[i] (run 1 above run 0), whole strips in turn, a strip past a run's end going to the next
// run's start, `flight` reads at once (1 to TT_DSV41_MOE_FLIGHT), reading ahead across passes while it waits, `boost`
// reads at once (flight to TT_DSV41_MOE_FLIGHT) while its pass's strips land behind its pace and none while ahead of it
// by a gate/up strip. The pace counts from the pass's rows: the pass's bytes left at the fair rate of a pass's bytes in
// pass_cycles, staggered by `stagger` (s = stagger / 256, in (1/2, 1]): a member not `late` at 1 / s of it, done at s
// of the fair time, a late one at 2 - 1 / s of it until then and twice it after. Pass
// p's flag is tt_nonce_add(nonce, p), and a flag is up once its nonce is that or later. Its tokens land as rows in a
// ring of TT_DSV41_MOE_SLOTS slots at rows_addr (TT_DSV41_SLOT_BYTES each, the row then its TtDsv41SlotTail): it waits
// for its team `team`'s line of its sequence's place (TtDsv41DealLine, dsv41_line_addr of lines_addr) and takes the
// unit's rows from it (more than the slots fails TT_EP32_ERROR_EXPERT_PAIRS), then for those rows' tails from slot 0
// on; token t is slot t. The member re-lays
// K chunks [share_first, share_first + share_chunks) of each (whole sections of TT_EP32_BFP8_SECTION_CHUNKS, at most
// TT_DSV41_MOE_SHARE_CHUNKS) into the blocks at tokens_addr (TT_EP32_INPUT_BLOCKS_BFP8), broadcasts them to the team,
// then its flag to token_flags_addr + member * TT_EP32_FLAG_STRIDE; its gate/up strips wait for every member's. Gate
// and up outputs of block b go to tiles b and TT_DSV41_MOE_MAX_BLOCKS + b of TT_DSV41_TILE_BYTES from gate_addr, and
// their SwiGLU (silu of the gate clamped at 10 above, times the up clamped to +-10) to chunk first_chunk + u of block b
// of the hidden layer at hidden_addr, in TT_EP32_INPUT_BLOCKS. One hidden layer serves every pass: a member re-lays
// pass p + 1's tokens only after its downs of pass p, and the team's gate/up strips wait for every member's tokens.
// Once its units are done, the member broadcasts its chunks of each block to the team, then its flag to flags_addr +
// member * TT_EP32_FLAG_STRIDE. Its down strips wait for every member's flag, then add nothing: their outputs are
// token-major, token t's of strip d at down_addr + (t * downs + d) *
// TT_DSV41_DOWN_TOKEN_BYTES, so a token's outputs of the member are one run of downs *
// TT_DSV41_DOWN_TOKEN_BYTES. A job of no units or downs, a stagger out of range, a ring's run 0 smaller than a strip, a
// ring as large as a pass's strips, its run 1 not above run 0 or a team past TT_DSV41_MOE_MEMBERS fails
// TT_EP32_ERROR_JOB. The job leaves, per pass, two wall clocks at TT_EP32_PROFILE_ADDR (TT_DSV41_MOE_PROFILE_PASSES):
// when its own chunks had landed on the team, and when every member's had. The member's down strips are first_down
// onward of the expert's. Its NCRISC gathers their outputs: once a pass's are out (TT_DSV41_MOE_DOWNS_DONE_ADDR,
// TtDsv41DownsDone), it writes each token's in half h of the dim (dsv41_half_strips) to
// gatherer gather_coord[h], at TT_DSV41_MOE_GATHER_ADDR + t * TT_DSV41_GATHER_TOKEN_BYTES on in the strips' place in
// the half, then the pass's nonce to its flag there, TT_DSV41_MOE_GATHER_FLAGS_ADDR + member * TT_EP32_FLAG_STRIDE,
// landing after them. A member whose gather_half is a half then waits there for the flags of gather_senders (bit m:
// member m), the members whose strips meet the half. The NCRISC then leaves the pass's nonce at TT_DSV41_MOE_SENT_ADDR,
// which the member's next down strips wait for; before that, a gatherer of a job with `forward` sends its half of each
// token on to the summers of the token's block row (dsv41_block_row of `users` users a chip; places[c]: chip c's
// block * TT_DSV41_BLOCK_CHIPS + place, block_chips the inverse): for each of the half's 4 places, the token's
// TT_DSV41_SLICE columns there to that place's chip, its summer here (TT_DSV41_MOE_SUMMERS_ADDR: a NoC coordinate a
// summer, 16 bits each) directly
// (dsv41_sum_slot, then its flag from the row's slot tail, the nonce and the rank's routing weight), any other's in a
// column piece of up to 4 tokens of one block through `pumps`, on the gatherer's lane (dsv41_column_lane).
// A member whose sum_index is a summer of this chip (not TT_DSV41_NO_SUMMER, of summer_count) sums its rows once its
// downs of a pass are out and their ranks are in (dsv41_sum_slot, each with its flag dsv41_sum_flag showing the pass):
// each row's ranks in order in FP32, each times its routing weight (its flag's second word, the row's route's of
// the rank: TtDsv41SlotTail), into y (TT_DSV41_MOE_SUM_Y_ADDR); then each row's two sites on its
// streams (TtDsv41MhcJob's arithmetic, a 128-column chunk at a time, with its mixes and the norm weights' slices): the
// FFN's expand by y and the attention's collapse, whose x times its norm weight stands in for the attention's output
// in the attention's expand, and the FFN's collapse, its x times its norm weight into y. It rounds that to BFP8 over
// rank 0 (FP32 to BF16 to BFP8, as the packer rounds: at least 2 rows' exponents, then their values) and writes its
// rows' into their group's slices at their column owner here (owner_coord, dsv41_owner_group), then the rows' flags
// there (dsv41_owner_column_flag, its second word the row's slice's sum of squares of the FFN's x: its chunks'
// totals, TT_DSV41_MOE_SUM_SQUARES_ADDR, summed in chunk order), then each row's slice of this chip's users into its
// user's row at its owner here, then its flag (dsv41_owner_row_flag).
// A member's shared jobs (several a member): shared_roles[e] (TT_DSV41_SHARED_NONE past the last)
// and shared_indices[e] in it, roles rising in chain order. Each reads its role's weight sections
// (dsv41_shared_role_sections of dsv41_shared_w_section_bytes, from the pass's start in the member's range, after the
// jobs' before it) into its scratch (TT_DSV41_MOE_SHARED_ADDR; it gathers no half): a gate/up or q_a/kv job all of them
// while the member waits for the pass's rows, a down job its first two then and the rest in the pass; a holder reads
// none. TtDsv41MoeJob::stream (the step bench's --stream): a pass whose line gives the team no row is
// dropped (its reads in flight land, its strips held are discarded and its others never read, the next pass's read
// ahead); a pass streamed from another base than the one read ahead is paced from its line until its rows are in; that
// pace takes the member to be the ring's bytes behind and holds through the pass (it is not counted again from the
// rows, which the park lands later than the other teams'), so the member reads at `boost` until it is where one that
// read ahead would be; a pass's fair rate is the launch's over the share of the chip's teams with rows in it (the
// line's `busy` of 12); and in a lay whose quiet word is set (TtDsv41KindStore: one pair runs) no team reads the next
// layer's strips ahead, with a row in this one or none (TT_DSV41_STREAM_HOLD): its few units run at their own work's
// rate from an empty ring, and a ring read ahead is of a team that most often has no row. A chip's own units a layer
// do not hold it: behind light layers it met a heavy one cold and ended it last, which cost a lay of 2 or 4 pairs more
// than the reads ahead did. A unit's own strips are read from its rows on. A strip read
// ahead goes a read of TT_DSV41_AHEAD_READ_BYTES at a time (TT_DSV41_STREAM_PIECES), where a unit's own strip goes
// whole, three reads at once: a DRAM endpoint serves its requests in turn, so a reader's share of it is its bytes in
// flight there. Behind 4 KB a member the units that still stream take the larger share of the chip's DRAM, and the
// chain's jobs (at two halves a q_a/kv job reads most of its weight sections inside the job, two reads at a time) read
// as if no ring were refilled; behind 16 KB a late chip's refill cost them 4 to 13 us a layer, and at 2 KB a ring is
// no longer full at its rows.
// A layer's units (TtDsv41DealLine): a team runs its units of the layer in turn, a line each until the one that is
// its last of the layer, each as a pass above with its own rows (a parked unit's read from its expert's park once its
// line is in and the unit before is sent), tokens, strips (from the base the line before's `next` names, read on from
// the unit before's) and downs. The team's own flags (tokens, hidden, the gatherers', the NCRISC's cue and its unit's
// sent word) count the team's units since the launch, a layer without rows one; its lines go by its sequence; the
// rows' tails, the column pieces and the windows-done and sent words keep the layer's nonce, and the layer's window,
// reductions and sums run once. The layer's units on the chip take `busy` / 12 of a pass, each of the team's its
// share of that.
#define TT_DSV41_STREAM_DROP 1u
#define TT_DSV41_STREAM_LINE_PACE 2u
#define TT_DSV41_STREAM_LINE_LEAD 4u
#define TT_DSV41_STREAM_BUSY_PACE 8u
#define TT_DSV41_STREAM_HOLD 16u
#define TT_DSV41_STREAM_PIECES 32u
#define TT_DSV41_STREAM_END 64u
#define TT_DSV41_AHEAD_READ_BYTES 4096u
static_assert(TT_DSV41_AHEAD_READ_BYTES % 64u == 0u && TT_DSV41_AHEAD_READ_BYTES <= TT_NOC_MAX_BULK_BYTES,
              "a DRAM read's length is a multiple of 64 B, one request's at most");
// Every switch: what a launch does unless the step bench's --stream takes some away.
#define TT_DSV41_STREAM_ALL (TT_DSV41_STREAM_END - 1u)
#define TT_DSV41_MEMBER_JOBS 8u
#define TT_DSV41_MOE_FLIGHT 4u
#define TT_DSV41_MOE_MEMBERS 16u
// A chip's attention members at most (dsv41_shared_role_jobs' TT_DSV41_SHARED_ATTEND at the most rows).
#define TT_DSV41_MAX_ATTENDS 32u
// A chip's users at most, its attention rows in users of TT_DSV41_MIN_USER_ROWS.
#define TT_DSV41_MAX_CHIP_USERS 8u
// A row's attention units: its attention member's (the window, its user's appended rows and its first
// selections) and TT_DSV41_ROW_UNITS - 1 more of dsv41_unit_selected_tiles selected tiles each, each on a member of its
// own. C1024's
// rows take two rounds (its first half's rows, then its second's) on the members past the attention members and those
// of the other round's rows.
#define TT_DSV41_ROW_UNITS 4u
#if TT_DSV41_LOWLAT
constexpr uint32_t dsv41_unit_rounds(uint32_t chip_rows) {
    return chip_rows > 16u ? 2u : 1u;
#else
constexpr uint32_t dsv41_unit_rounds(uint32_t block_rows) {
    return block_rows / TT_DSV41_BLOCK_CHIPS > 16u ? 2u : 1u;
#endif
}
#define TT_DSV41_AG8_HOPS 3u
// The AG8's first hops from a chip, by class: hops[c] of them, pump pump[c][k] with the chips dests[c][k].
struct TtDsv41Ag8Hops {
    uint32_t dests[TT_EP32_PUMP_CLASSES][TT_DSV41_AG8_HOPS];
    uint8_t pump[TT_EP32_PUMP_CLASSES][TT_DSV41_AG8_HOPS];
    uint8_t hops[TT_EP32_PUMP_CLASSES];
};
// A launch's ends (step_ends of TtDsv41MoeJob and TtDsv41OwnerJob). With TT_DSV41_STEP_START pass 0 is the step's
// start and has no FFN half: no row is dispatched, no expert runs and the hc_fn broadcast starts at the attention
// site's slots. Each summer pulls its rows' tokens from their column owners' user lines (TtDsv41UserLine), once each
// line's step word shows the launch's nonce, and those
// tokens' embedding columns of its place from the chip's DRAM (dsv41_dram_embedding_addr) into its 4 streams, then
// runs the FFN site on them with y zero under the mix of pre the one-hot of stream 0, post zero and comb the
// identity: the streams stand, x is stream 0, and x times the site's norm weight goes out as any pass's x_attn. The
// attention site, the window and the next rows follow as any pass's, so pass 1 has the shared expert's y, the rows'
// scales and a route. Pass 0 is then a window layer with no Engram module; another fails TT_EP32_ERROR_JOB.
#define TT_DSV41_STEP_START 1u
// With TT_DSV41_STEP_END the last pass is the step's end and launches no attention: each summer reads the final
// norm's slice of its place (dsv41_dram_final_norm) over its FFN site's norm row, so the site's collapse times that
// weight goes out along x_attn's path with each row's sum of squares in its flag, to the column owners and on to the
// block's router tiles' attention sections, where it stays. No attention site, window, row or route follows: the
// members skip the trailing window and its reductions, the owners hand and route nothing after it, the broadcaster
// casts no attention slots of it and the router tiles run one layer fewer. That pass is no index layer and has no
// Engram module; another fails TT_EP32_ERROR_JOB.
#define TT_DSV41_STEP_END 2u
// With TT_DSV41_STEP_HEAD a step's end goes on to the head: the end's x_attn pieces carry their rows' sums of
// squares to the router tiles (TT_DSV41_ROUTER_ATTN_SQUARES_ADDR), which relay that x out as spans once more
// (TtDsv41RouterTile), and after its passes every member takes that x a part at a time and the rows' table from the
// chip's attention holders (dsv41_head). Without TT_DSV41_STEP_END it fails TT_EP32_ERROR_JOB.
#define TT_DSV41_STEP_HEAD 4u
// With TT_DSV41_STEP_ENGRAM a start's launch runs Engram's lookups: each owner tile's TRISC1 hashes its rows'
// tokens and asks, the chip's server answers, and both modules' x sections land in every chip's DRAM
// (dsv41_engram_x_dram). Without TT_DSV41_STEP_START it fails TT_EP32_ERROR_JOB.
#define TT_DSV41_STEP_ENGRAM 8u
// The head's weights: its BFP8 set with TT_DSV41_STEP_HEAD_BFP8, its BF16 set without (dsv41_dram.h,
// dsv41_dram_head). Without TT_DSV41_STEP_HEAD it fails TT_EP32_ERROR_JOB.
#define TT_DSV41_STEP_HEAD_BFP8 16u
// With TT_DSV41_STEP_LOOP a launch is the steps of its tiles' loop lines (TtDsv41Loop), each a start, its passes, an
// end and a head: every member and owner runs its job once a step, the router tiles their layers as often, step s
// under the launch's nonce + s TT_DSV41_STEP_NONCES. The launch's counts run on over its steps, a step's thresholds
// past its steps before's; nothing is cleared between them. Without TT_DSV41_STEP_START and TT_DSV41_STEP_HEAD it
// fails TT_EP32_ERROR_JOB: a step's start waits for its users' lines' step words, which the step before's accept
// leaves (TtDsv41UserLine). A step's users' positions are the step before's too: each column owner, its accept done,
// writes its users' lines' positions to the schedule's words on its chip's DRAM channels before it counts the step
// done (TT_DSV41_OWNER_POSITIONS_ADDR), and a row's masks, RoPE rows and window slots follow from them on its member.
#define TT_DSV41_STEP_LOOP 64u
// With TT_DSV41_STEP_RINGS the launch makes the drafter's rings, the byte's last bit: each
// summer sends the mean of its rows' 4 streams after the FFN site of the TT_DSV41_DRAFT_STAGES passes before the end's
// (dsv41_means_stage; the inputs of the model's layers 37 to 39 in a step of 41 passes) to their column owners' means
// (dsv41_owner_means_group). Without TT_DSV41_STEP_END, or with fewer passes with an FFN before the end's, it fails
// TT_EP32_ERROR_JOB. The owners' TRISC1s gather the means, the wkv role makes the ring rows' kv of them, and once it
// is at the rows' home chips each owner writes its users' window entries into their ring windows (dsv41_draft_run).
#define TT_DSV41_STEP_RINGS 128u
// With TT_DSV41_STEP_DRAFT the launch is a draft step's passes: a start, a pass a stage of
// the drafter and an end on the stages' layer slots (dsv41_slot_cycle), each attention a window layer's over its
// stage's ring (dsv41_ring_window, as the verify's writer left it) in place of a layer's window. A user's rows are a
// block's: each sees the ring's positions before its user's position word, the same run for every row
// (dsv41_draft_window_run), and every row of its user in the append tile, its own and the later ones too; and no row
// writes its entry back, so the rings stand as they were. Its end's summers read the drafter's own norm's weight
// (dsv41_dram_draft_final_norm) where a step's end's read the final norm's. With TT_DSV41_STEP_HEAD its end goes on to
// the head as a step's does, with the Markov head's turns, one a draft a line takes
// (TT_DSV41_MARKOV_TURNS_RUN): turn 0 on each user's row 0 before the sampling pass (dsv41_markov_flag), then
// turn t on its row t once row t - 1's token is in its line (TT_DSV41_OWNER_HEAD_TURN), each to its rows' tokens
// at their column owners. No accept follows and a block's rows' tokens are no commit: the owner writes its users'
// drafts into their lines' tokens and then the next step's nonce into their step words (owner_draft_lines). Without a
// start and an end, or with any other end
// but the head and its format (dsv41_draft_alone), off the stages' slots or without a slot a pass it fails
// TT_EP32_ERROR_JOB.
#define TT_DSV41_STEP_DRAFT 32u
// The release's noise token: a draft step's block is its user's anchor's row, then this token's rows. Its start's
// summers take row 0's token from the user's line (token 0, the anchor its accept left) and this one for the rows
// past it, whatever the line holds there: the accept's copies of the anchor, or a draft step's drafts before.
#define TT_DSV41_DRAFT_NOISE_TOKEN 128799u
#define TT_DSV41_STEP_ENDS                                                                                             \
    (TT_DSV41_STEP_START | TT_DSV41_STEP_END | TT_DSV41_STEP_HEAD | TT_DSV41_STEP_ENGRAM | TT_DSV41_STEP_HEAD_BFP8 |   \
     TT_DSV41_STEP_LOOP | TT_DSV41_STEP_RINGS | TT_DSV41_STEP_DRAFT)
// Whether a launch's ends name a draft step with anything but its start, its end and the head, or a loop's steps of
// it: a looped launch's second step kind (TT_DSV41_STEP_KINDS), which dsv41_loop_alone holds to a start and a head.
constexpr bool dsv41_draft_alone(uint32_t step_ends) {
    constexpr uint32_t beside = TT_DSV41_STEP_HEAD | TT_DSV41_STEP_HEAD_BFP8 | TT_DSV41_STEP_LOOP;
    return (step_ends & TT_DSV41_STEP_DRAFT) &&
           (step_ends & ~beside) != (TT_DSV41_STEP_DRAFT | TT_DSV41_STEP_START | TT_DSV41_STEP_END);
}
// Whether a launch's ends name a head no end comes before, or a head's format and no head.
constexpr bool dsv41_head_alone(uint32_t step_ends) {
    return (step_ends & (TT_DSV41_STEP_END | TT_DSV41_STEP_HEAD)) == TT_DSV41_STEP_HEAD ||
           (step_ends & (TT_DSV41_STEP_HEAD | TT_DSV41_STEP_HEAD_BFP8)) == TT_DSV41_STEP_HEAD_BFP8;
}
// Whether a launch's ends name a loop of steps without a start or without a head. The prefill image's steps are a
// start and its passes, with no end or head: there a loop's ends are the start's, with the lookups or without, and no
// other.
constexpr bool dsv41_loop_alone(uint32_t step_ends) {
#if defined(TT_FW_PREFILL)
    return (step_ends & TT_DSV41_STEP_LOOP) &&
           (step_ends & ~TT_DSV41_STEP_ENGRAM) != (TT_DSV41_STEP_LOOP | TT_DSV41_STEP_START);
#else
    return (step_ends & TT_DSV41_STEP_LOOP) &&
           (step_ends & (TT_DSV41_STEP_START | TT_DSV41_STEP_HEAD)) != (TT_DSV41_STEP_START | TT_DSV41_STEP_HEAD);
#endif
}
// Whether a launch's ends name lookups no start comes before.
constexpr bool dsv41_engram_alone(uint32_t step_ends) {
    return (step_ends & (TT_DSV41_STEP_START | TT_DSV41_STEP_ENGRAM)) == TT_DSV41_STEP_ENGRAM;
}
// A launch's first pass with an FFN half.
constexpr uint32_t dsv41_first_ffn(uint32_t step_ends) {
    return step_ends & TT_DSV41_STEP_START ? 1u : 0u;
}
// The attention windows a launch of `passes` passes launches: one after each pass but a step's end.
constexpr uint32_t dsv41_windows(uint32_t passes, uint32_t step_ends) {
    return passes - (step_ends & TT_DSV41_STEP_END ? 1u : 0u);
}
// The drafter's stages (DSpark's mtp blocks): each has a ring, made from the mean a summer takes in its own pass.
#define TT_DSV41_DRAFT_STAGES 3u
// Whether a launch's ends name rings with no end, or with fewer passes with an FFN before the end's than stages.
constexpr bool dsv41_rings_alone(uint32_t passes, uint32_t step_ends) {
    return (step_ends & TT_DSV41_STEP_RINGS) &&
           (!(step_ends & TT_DSV41_STEP_END) || passes < dsv41_first_ffn(step_ends) + TT_DSV41_DRAFT_STAGES + 1u);
}
// The stage whose mean the summers take in pass `pass` of a launch of `passes` passes: the passes before the end's
// in turn. TT_DSV41_DRAFT_STAGES for a pass with none.
constexpr uint32_t dsv41_means_stage(uint32_t passes, uint32_t step_ends, uint32_t pass) {
    const uint32_t stage = pass + TT_DSV41_DRAFT_STAGES + 1u - passes;
    return (step_ends & TT_DSV41_STEP_RINGS) && pass + 1u < passes && pass + TT_DSV41_DRAFT_STAGES + 1u >= passes
               ? stage
               : TT_DSV41_DRAFT_STAGES;
}
static_assert(dsv41_means_stage(41u, TT_DSV41_STEP_END | TT_DSV41_STEP_RINGS, 36u) == TT_DSV41_DRAFT_STAGES &&
              dsv41_means_stage(41u, TT_DSV41_STEP_END | TT_DSV41_STEP_RINGS, 37u) == 0u &&
              dsv41_means_stage(41u, TT_DSV41_STEP_END | TT_DSV41_STEP_RINGS, 39u) == 2u &&
              dsv41_means_stage(41u, TT_DSV41_STEP_END | TT_DSV41_STEP_RINGS, 40u) == TT_DSV41_DRAFT_STAGES &&
              dsv41_means_stage(41u, TT_DSV41_STEP_END, 38u) == TT_DSV41_DRAFT_STAGES);
struct TtDsv41MoeJob {
    uint32_t nonce;
    uint32_t start;
    uint32_t kind;
    uint32_t passes;
    uint32_t weight_coord;
    uint32_t weight_addr;
    uint32_t pass_stride;
    uint32_t units;
    uint32_t first_chunk;
    uint32_t downs;
    uint32_t tokens_addr;
    uint32_t lines_addr;
    uint32_t gate_addr;
    uint32_t hidden_addr;
    uint32_t flags_addr;
    uint32_t member;
    uint32_t members;
    uint32_t rect;
    uint32_t tiles;
    uint32_t down_addr;
    uint32_t ring_addr[2];
    uint32_t ring_bytes[2];
    // The step's schedule: pass l (from 0) is an index layer with bit l % TT_DSV41_SCHEDULE_LAYERS of
    // index_layers (its index q and weights, scans, select and compressor); another reuses the last index layer's
    // positions, or before the first index layer attends its window only (dsv41_window_layer). The index layers up
    // to candidate_layer are sources, each with its own caches: a pass reads its rows' entries of the last
    // source at or before it (dsv41_layer_source) and its scanners' descriptors of its scan set (dsv41_layer_set).
    uint32_t index_layers[2];
    uint32_t rows_addr;
    uint32_t share_first;
    uint32_t share_chunks;
    uint32_t token_flags_addr;
    uint32_t first_down;
    uint32_t gather_coord[2];
#if TT_DSV41_LOWLAT
    uint8_t gather_half;
    // TT_DSV41_UNROUTED: no row of the launch goes to an expert (TT_DSV41_OWNER_PICKS_NONE): a summer's sum of a pass
    // is the shared expert's y alone, and it waits for no rank. With it, the fast track's levers
    // (TT_DSV41_UNROUTED_*), each a bit.
    uint8_t unrouted;
#else
    uint32_t gather_half;
#endif
    uint32_t gather_senders;
    uint8_t forward;
    // The pass after whose FFN expand Engram module m adds into the streams (the pass before the module's
    // layer), TT_DSV41_ENGRAM_NO_PASS for none.
    uint8_t engram_pass[TT_DSV41_ENGRAM_MODULES];
    // A user's rows, of the chip's `users` rows (dsv41_shape).
    uint8_t user_rows;
    uint32_t users;
    uint8_t flight;
    uint8_t boost;
    uint8_t late;
    uint8_t candidate_layer;
    uint32_t pass_cycles;
    uint32_t stagger;
    uint32_t chip;
    uint16_t owner_coord[TT_DSV41_CHIP_OWNERS];
    TtDsv41Pumps pumps;
    uint16_t team;
    // The chip's scanners, each counted at router tile 0 with the mergers once done with its area.
    uint16_t scanners;
    uint8_t places[TT_EP32_CHIPS];
    uint8_t block_chips[TT_EP32_CHIPS];
    uint32_t sum_index;
    uint32_t summer_count;
    uint32_t reduce_index;
    uint16_t router_coord[TT_DSV41_BLOCK_CHIPS];
    // The step's schedule on every DRAM channel (TT_DSV41_ROPE_TILE_BYTES): the RoPE table by position, the
    // block's users' positions past it, then the plain RoPE table's tiles (TtDsv41RopeTiles).
    uint32_t rope_addr;
    uint8_t shared_roles[TT_DSV41_MEMBER_JOBS];
    uint8_t shared_indices[TT_DSV41_MEMBER_JOBS];
    // Its wo_a and wo_b parts' next parts' NoC coordinates, none for a chain's last.
    uint16_t part_next[2];
    // A wo_b caster's place's parts past its team, which it feeds their x.
    uint16_t wo_b_fed[2];
    // An attention member's row's other units, which it sends its unit q or its round-1 flag.
    uint16_t attend_units[TT_DSV41_ROW_UNITS - 1u];
    // Check launches: a unit's areas from TT_DSV41_UNIT_KEYS_ADDR copied to its DRAM channel at this address
    // shifted up 16, its row unit's TT_DSV41_UNIT_DEBUG_BYTES on (the window area is cast over later in the layer); 0
    // for none.
    uint16_t unit_debug_page;
    // What a pass's deal line changes in the member's stream (TT_DSV41_STREAM_*; 0: nothing).
    uint8_t stream;
    uint8_t step_ends;
    // The layer slot of the launch's pass 0 (dsv41_pass_slot): on a load a step's start reads the map's last slot,
    // which holds layer 0's attention.
    uint8_t slot;
    // A bench's wave, rows a chip (dsv41_launch_shape): only the step bench's --wave-rows sets it; 0, every other
    // launch's, is the step's own wave (dsv41_step_wave_rows).
    uint8_t bench_wave_rows;
};
static_assert(sizeof(TtDsv41MoeJob) <= TT_EP32_JOB_BYTES &&
              __builtin_offsetof(TtDsv41MoeJob, bench_wave_rows) == __builtin_offsetof(TtDsv41MoeJob, slot) + 1u);
#define TT_DSV41_ENGRAM_NO_PASS 0xFFu
#define TT_DSV41_SCHEDULE_LAYERS 64u
// A schedule's scan sets at most: one a source, and the Reindex layers'.
#define TT_DSV41_SCAN_SETS 16u
constexpr bool dsv41_index_layer(uint32_t lo, uint32_t hi, uint32_t l) {
    return (l % TT_DSV41_SCHEDULE_LAYERS < 32u ? lo : hi) >> l % 32u & 1u;
}
// A schedule's index layers at or before pass l.
constexpr uint32_t dsv41_index_layers_to(uint32_t lo, uint32_t hi, uint32_t l) {
    uint32_t layers = 0;
    for (uint32_t i = 0; i <= l && i < TT_DSV41_SCHEDULE_LAYERS; ++i) {
        layers += (i < 32u ? lo : hi) >> i % 32u & 1u;
    }
    return layers;
}
// Pass l's source of a schedule whose index layers up to layer `candidate` are sources: the sources at or before it,
// less one (0 before the first).
constexpr uint32_t dsv41_layer_source(uint32_t lo, uint32_t hi, uint32_t candidate, uint32_t l) {
    const uint32_t sources = dsv41_index_layers_to(lo, hi, l < candidate ? l : candidate);
    return sources ? sources - 1u : 0u;
}
// Whether pass l's compressors run: an index layer up to the candidate. A later index layer (a Reindex layer) selects
// again in the candidate's caches, the step's new entries among them.
constexpr bool dsv41_layer_compresses(uint32_t lo, uint32_t hi, uint32_t candidate, uint32_t l) {
    return l <= candidate && dsv41_index_layer(lo, hi, l);
}
// An index layer l's scan set: its source's, or the Reindex layers', the set after the sources'.
constexpr uint32_t dsv41_layer_set(uint32_t lo, uint32_t hi, uint32_t candidate, uint32_t l) {
    return dsv41_layer_source(lo, hi, candidate, l) + (l > candidate ? 1u : 0u);
}
// Pass l's source's compression ratio: the candidate's source (the schedule's last) at 1, every other at 2.
constexpr uint32_t dsv41_layer_ratio(uint32_t lo, uint32_t hi, uint32_t candidate, uint32_t l) {
    return dsv41_layer_source(lo, hi, candidate, l) == dsv41_layer_source(lo, hi, candidate, candidate) ? 1u : 2u;
}
// Whether pass l comes before the schedule's first index layer: no row has selections yet.
constexpr bool dsv41_window_layer(uint32_t lo, uint32_t hi, uint32_t l) {
    return l < 32u ? (lo & ((2u << l) - 1u)) == 0u
                   : l < TT_DSV41_SCHEDULE_LAYERS && lo == 0u && (hi & ((2u << (l - 32u)) - 1u)) == 0u;
}
// A member's gather_half when it gathers neither half.
#define TT_DSV41_GATHER_NONE 2u
// A gatherer's half of a token's down outputs: half the dim, bf16.
#define TT_DSV41_GATHER_STRIPS (TT_DSV41_DOWN_STRIPS / 2u)
#define TT_DSV41_GATHER_TOKEN_BYTES (TT_DSV41_GATHER_STRIPS * TT_DSV41_DOWN_TOKEN_BYTES)

// The down strips [first, first + count) of an expert that fall in half h of the dim: [lo, hi), none when lo >= hi.
struct Dsv41HalfStrips {
    uint32_t lo, hi;
};
constexpr Dsv41HalfStrips dsv41_half_strips(uint32_t first, uint32_t count, uint32_t h) {
    const uint32_t begin = h * TT_DSV41_GATHER_STRIPS, end = begin + TT_DSV41_GATHER_STRIPS;
    return {first > begin ? first : begin, first + count < end ? first + count : end};
}
// The profile's two words a pass, of the last TT_DSV41_MOE_PROFILE_PASSES passes, pass p's at p % that.
#define TT_DSV41_MOE_PROFILE_PASSES 48u
static_assert(TT_EP32_PROFILE_ADDR + TT_DSV41_MOE_PROFILE_PASSES * 8u <= TT_EP32_LOADED_ADDR);

// A MoE member's L1: its ring's run 0 from the image's member end to the program, then token blocks, the hidden layer,
// gate/up and down outputs, the image's high part, its tables, the team's hidden and token flags, the chip's deal
// lines, the slot count and the landed rows. The image has two ends, a high part and two parts of its tail
// (rules.py): a member tile (dsv41_member_kind) holds it up to TT_DSV41_MEMBER_IMAGE_END and its high part
// (TT_DSV41_MEMBER_HIGH_ADDR), without the tail of the jobs the other tiles run, whose L1 starts at
// TT_DSV41_IMAGE_END, and without the owners' and the benches' parts (TT_DSV41_OWNER_PART_ADDR,
// TT_DSV41_BENCH_PART_ADDR).
//
// The prefill image is built once a unit's rows (rules.py): dsv41_prefill_image for 32, with this map, and
// dsv41_prefill_u64 for 64 (TT_FW_UNIT_ROWS), whose map keeps the program,
// the high part, the tables, the flags, the lines and the summers' block where they are and lays four spans between
// them: from its own member end the reducer's area, the positions and a gatherer's half rows (the dense jobs'
// scratch in them); four token blocks, the gate/up outputs and the piece tails; the rows by share (TT_DSV41_U64_SLOT_*)
// and the hidden layer; the down outputs and the ring's one run.
#define TT_DSV41_U64_ROWS 64u
#define TT_DSV41_U64_MEMBER_END 0x29800u
// A member's slot there holds its share of a parked row as three reads land it: the 64 B of the row's exponents that
// hold its 32, its 512 datums, the row's tail. A slot is 16 B past whole lines, the parked rows' phase in their park
// slots (dsv41_park_shift), so each read lands at its source's offset mod 64.
#define TT_DSV41_U64_SLOT_BYTES 656u
#define TT_DSV41_U64_SLOT_EXPONENTS 32u
#define TT_DSV41_U64_SLOT_TAIL 576u
// What that map keeps of this one by number: the gather's lines, the member's timeline, the window area's end.
#define TT_DSV41_U64_NC_JOB_ADDR 0x132410u
#define TT_DSV41_U64_TIMELINE_ADDR 0x1333E0u
#define TT_DSV41_U64_WINDOW_END 0xCF000u
#if !defined(TT_FW_UNIT_ROWS)
#define TT_DSV41_MOE_MAX_BLOCKS 2u
#define TT_DSV41_MEMBER_IMAGE_END 0x36940u
#elif TT_FW_UNIT_ROWS == 64
#define TT_DSV41_MOE_MAX_BLOCKS (TT_DSV41_U64_ROWS / TT_EP32_TOKEN_BLOCK)
#define TT_DSV41_MEMBER_IMAGE_END TT_DSV41_U64_MEMBER_END
#else
#error "a prefill image is built for units of 32 rows (no TT_FW_UNIT_ROWS) or of 64"
#endif
// A team of 10's most down strips a member (dsv41_team_shares).
#define TT_DSV41_MOE_MAX_DOWNS 36u
// A member re-lays at most a block's 16 tokens of this many K chunks at once: Dst's 512 FP32 rows.
#define TT_DSV41_MOE_SHARE_CHUNKS 32u
#define TT_DSV41_IMAGE_END 0x44000u
#define TT_DSV41_MOE_TOKENS_ADDR TT_EP32_INPUT_ADDR
#if !defined(TT_FW_UNIT_ROWS)
#define TT_DSV41_MOE_RING_ADDR TT_DSV41_POSITIONS_END
#define TT_DSV41_MOE_RING_END TT_EP32_PROGRAM_ADDR
#define TT_DSV41_MOE_HIDDEN_ADDR (TT_DSV41_MOE_TOKENS_ADDR + TT_DSV41_MOE_MAX_BLOCKS * TT_DSV41_TOKEN_BLOCK_BYTES)
#define TT_DSV41_MOE_GATE_ADDR (TT_DSV41_MOE_HIDDEN_ADDR + TT_DSV41_MOE_MAX_BLOCKS * TT_DSV41_HIDDEN_BLOCK_BYTES)
#define TT_DSV41_MOE_DOWN_ADDR (TT_DSV41_MOE_GATE_ADDR + 2u * TT_DSV41_MOE_MAX_BLOCKS * TT_DSV41_TILE_BYTES)
#else
// The 64-row unit's map: the ring is one run, run 0, past the down outputs to the end of L1.
#define TT_DSV41_MOE_RING_ADDR TT_DSV41_MOE_DOWN_END
#define TT_DSV41_MOE_RING_END TT_EP32_OUTPUT_END
#define TT_DSV41_MOE_GATE_ADDR (TT_DSV41_MOE_TOKENS_ADDR + TT_DSV41_MOE_MAX_BLOCKS * TT_DSV41_TOKEN_BLOCK_BYTES)
#define TT_DSV41_MOE_HIDDEN_ADDR ((TT_DSV41_MOE_ROWS_ADDR + TT_DSV41_MOE_SLOTS * TT_DSV41_MOE_SLOT_BYTES + 63u) & ~63u)
#define TT_DSV41_MOE_DOWN_ADDR TT_DSV41_MOE_HC_END
#endif
#define TT_DSV41_MOE_DOWN_END                                                                                          \
    (TT_DSV41_MOE_DOWN_ADDR + TT_DSV41_MOE_MAX_DOWNS * TT_DSV41_MOE_MAX_BLOCKS * TT_DSV41_TILE_BYTES)
// The image's high part (rules.py), which only a member is loaded with: its job's entry (dsv41_member_run) and code
// only that reaches, between the down outputs and the tables.
#define TT_DSV41_MEMBER_HIGH_ADDR 0xD8000u
#define TT_DSV41_MEMBER_HIGH_BYTES 0x6000u
// What every member holds through a launch (the jobs' stamps and role words, the q_b jobs' and the repackers'
// coordinates): apart from the scratch, which a gatherer's half rows of two token blocks fill to its end.
#define TT_DSV41_MOE_TABLES_ADDR (TT_DSV41_MEMBER_HIGH_ADDR + TT_DSV41_MEMBER_HIGH_BYTES)
#define TT_DSV41_MOE_TABLES_BYTES 4096u
#if !defined(TT_FW_UNIT_ROWS)
static_assert(TT_DSV41_MOE_DOWN_END == TT_DSV41_MEMBER_HIGH_ADDR &&
                  TT_DSV41_MEMBER_HIGH_ADDR + TT_DSV41_MEMBER_HIGH_BYTES == TT_DSV41_MOE_TABLES_ADDR,
              "a member's high part from its down outputs' end to its tables");
#endif
#define TT_DSV41_MOE_FLAGS_ADDR (TT_DSV41_MOE_TABLES_ADDR + TT_DSV41_MOE_TABLES_BYTES)
#define TT_DSV41_MOE_TOKEN_FLAGS_ADDR (TT_DSV41_MOE_FLAGS_ADDR + TT_DSV41_MOE_MEMBERS * TT_EP32_FLAG_STRIDE)
// Word 1 of a member's token flag line: the pass whose window it has done, broadcast to its team. The
// team's token blocks and hidden layer overlap the window area (a scanner's select among it), so a member broadcasts
// its share of a pass's tokens only once every member's shows the pass.
#define TT_DSV41_MOE_WINDOWS_DONE_ADDR (TT_DSV41_MOE_TOKEN_FLAGS_ADDR + 4u)
#define TT_DSV41_MOE_LINES_ADDR (TT_DSV41_MOE_TOKEN_FLAGS_ADDR + TT_DSV41_MOE_MEMBERS * TT_EP32_FLAG_STRIDE)
// The owners of a step, at their global ids.
#define TT_DSV41_MOE_MAX_OWNERS (TT_DSV41_CHIP_OWNERS * TT_EP32_CHIPS)
// The line sets a member holds: a team's lines of TT_DSV41_MOE_LINE_SETS places of its sequence in a row, so the
// dealer keeps at most TT_DSV41_MOE_LINES_AHEAD places of a team not yet taken (dsv41_taken_addr) before it casts
// another.
#define TT_DSV41_MOE_LINE_SETS 8u
#define TT_DSV41_MOE_LINES_AHEAD (TT_DSV41_MOE_LINE_SETS - 1u)
// Team `team`'s line of place `place` of its sequence (TtDsv41DealLine) in the lines from `lines`: a set of the
// chip's teams' a place, no layer's parity or pass in it, so a layer's first lines are one cast.
constexpr uint32_t dsv41_line_addr(uint32_t lines, uint32_t place, uint32_t team) {
    return lines + (place % TT_DSV41_MOE_LINE_SETS * TT_DSV41_CHIP_EXPERTS + team) * uint32_t(sizeof(TtDsv41DealLine));
}
// The lines' area, the 2 KB the owners' markers took before them: TT_DSV41_MOE_LINE_SETS sets of lines (1,536 B),
// then a member's taken line, the nonce of its sequence's next place (the launch's plus the places it has taken),
// which the chip's dealer reads from a team's member 0 before it casts the team a line past
// TT_DSV41_MOE_LINES_AHEAD; of the area's last 128 B a member's wkv line (TT_DSV41_MOE_WKV_LINE_ADDR) is the last
// 96, the rest free.
#define TT_DSV41_MOE_LINES_BYTES 2048u
#define TT_DSV41_MOE_LINES_USED                                                                                        \
    (TT_DSV41_MOE_LINE_SETS * TT_DSV41_CHIP_EXPERTS * uint32_t(sizeof(TtDsv41DealLine)) + 16u)
constexpr uint32_t dsv41_taken_addr(uint32_t lines) {
    return dsv41_line_addr(lines, TT_DSV41_MOE_LINE_SETS - 1u, TT_DSV41_CHIP_EXPERTS);
}
#define TT_DSV41_MOE_TAKEN_ADDR dsv41_taken_addr(TT_DSV41_MOE_LINES_ADDR)
static_assert(dsv41_taken_addr(0u) + 16u == TT_DSV41_MOE_LINES_USED && TT_DSV41_MOE_LINES_USED == 1552u &&
                  TT_DSV41_MOE_LINES_USED <= TT_DSV41_MOE_LINES_BYTES,
              "the lines area: the lines' sets, then the taken line");
// A team's slot counts, at its member 0, a line a layer parity (dsv41_slot_count_addr). A landing row claims its
// index of the layer from its layer's count, by an atomic add that returns the count before: its low
// TT_DSV41_COUNT_INDEX_BITS bits the index, from 0 a layer (below TT_DSV41_MOE_HOME_ROWS a slot of the home unit, past
// them a row of the expert's park, closed or not; one past the park is refused by its caster,
// TT_EP32_ERROR_EXPERT_PAIRS). Above them the count is closed. A team's slots hold a unit's rows until its gatherers
// have forwarded it, and an owner dispatches a user's next row as soon as that user's layer is done, while rows of
// the layer before may still be on their way to the team: a count a parity keeps the two layers' indexes apart, and
// a closed count keeps the later layer's rows out of the slots.
// - Layer L's count is stored closed at index 0, for layer L + 2, once every claim of L on the team is made: by
//   member 0 when its first line's rows are in (TT_DSV41_LINE_CLEARS), by the dealer when an expert's last parked
//   unit is whole, each once it has read the count open (both halves of L's own opening have landed: a store over an
//   add on its way would lose the add).
// - Each of the team's two gatherers takes TT_DSV41_COUNT_HALF off layer L + 1's count once it has forwarded the
//   team's last unit of L (every team runs a unit a layer, one without a row too): L + 1's claims are closed until
//   then.
// - A launch begins with its first FFN layer's count at 0 and the other closed: the host's at the load, member 0's
//   before a later step's start, at its end of the step before (dsv41_member_end).
// - A claim that returns closed with a home index puts its row in the home park (dsv41_home_park_dram) and then the
//   layer's nonce in the team's early word of that index (dsv41_early_addr, a broadcast); a member takes a home slot
//   of its layer by the slot's tail (a cast) or by its early word, whose row it then reads from the home park into
//   the slot. The early words are a set a layer parity, as the counts and the home park: a row of L + 2 may claim
//   before a member has taken its team's home rows of L + 1 (its user needs L + 1's units of its own experts alone,
//   and a member comes to its first line of L + 1 when its window's jobs let it), while one of L + 3 waits for
//   every unit of L + 1 as the counts' rule below has it. A member that finds a later layer's nonce in its layer's
//   word fails TT_EP32_ERROR_JOB.
// No claim of layer L + 2 comes before L's count is stored: a row of L + 2 needs its user through L + 1, whose units
// need L + 1's lines, which a dealer casts once every owner's counts of L + 1 are in, which need every user routed
// there, so every unit of L forwarded on every chip; and a team's home unit of L waits for member 0's tokens, sent
// after its store, its last parked unit for a line cast after the dealer's store is acknowledged.
#define TT_DSV41_MOE_SLOT_COUNT_ADDR (TT_DSV41_MOE_LINES_ADDR + TT_DSV41_MOE_LINES_BYTES)
#define TT_DSV41_COUNT_INDEX_BITS 16u
#define TT_DSV41_COUNT_HALF (1u << TT_DSV41_COUNT_INDEX_BITS)
#define TT_DSV41_COUNT_CLOSED (2u * TT_DSV41_COUNT_HALF)
constexpr bool dsv41_claim_closed(uint32_t claimed) {
    return claimed >= TT_DSV41_COUNT_HALF;
}
constexpr uint32_t dsv41_claim_index(uint32_t claimed) {
    return claimed & (TT_DSV41_COUNT_HALF - 1u);
}
// The team's early words, a home slot each in a set a layer parity, in the lines' area past the taken line: the even
// layers' set, the odd layers' slot count, the early-taken line, then the odd layers' set.
#define TT_DSV41_MOE_EARLY_ADDR (TT_DSV41_MOE_LINES_ADDR + 1600u)
#define TT_DSV41_MOE_SLOT_COUNT_ODD_ADDR (TT_DSV41_MOE_EARLY_ADDR + 128u)
constexpr uint32_t dsv41_slot_count_addr(uint32_t nonce) {
    return nonce & 1u ? TT_DSV41_MOE_SLOT_COUNT_ODD_ADDR : TT_DSV41_MOE_SLOT_COUNT_ADDR;
}
// A member's count of the home rows it took by their early words since its load, which the host reads (a bench's
// proof that rows were claimed on a closed team), the line after.
#define TT_DSV41_MOE_EARLY_TAKEN_ADDR (TT_DSV41_MOE_EARLY_ADDR + 144u)
#define TT_DSV41_MOE_EARLY_ODD_ADDR (TT_DSV41_MOE_EARLY_TAKEN_ADDR + 16u)
constexpr uint32_t dsv41_early_addr(uint32_t nonce, uint32_t slot) {
    return (nonce & 1u ? TT_DSV41_MOE_EARLY_ODD_ADDR : TT_DSV41_MOE_EARLY_ADDR) + slot * 4u;
}
#define TT_DSV41_MOE_ROWS_ADDR (TT_DSV41_MOE_SLOT_COUNT_ADDR + 16u)
#define TT_DSV41_MOE_SLOTS (TT_DSV41_MOE_MAX_BLOCKS * TT_EP32_TOKEN_BLOCK)
// The unit queue's shape, the image's: a unit's rows are a team's slots, and an expert's home unit, the rows its
// claims land in its own team's slots, is a whole unit here (an image whose rows all park sets none). A slot is the
// row and its tail; the 64-row unit's holds a member's share of the row (TT_DSV41_U64_SLOT_BYTES) and no home unit
// lands there.
#if !defined(TT_FW_UNIT_ROWS)
#define TT_DSV41_MOE_HOME_ROWS TT_DSV41_MOE_SLOTS
#define TT_DSV41_MOE_SLOT_BYTES TT_DSV41_SLOT_BYTES
#define TT_DSV41_MOE_SLOT_TAIL TT_DSV41_ROW_BYTES
#define TT_DSV41_MOE_SLOT_ROW 0u
#define TT_DSV41_MOE_SLOT_K_TILES (TT_DSV41_DIM / 256u)
#else
#define TT_DSV41_MOE_HOME_ROWS 32u
#define TT_DSV41_MOE_SLOT_BYTES TT_DSV41_U64_SLOT_BYTES
#define TT_DSV41_MOE_SLOT_TAIL TT_DSV41_U64_SLOT_TAIL
#define TT_DSV41_MOE_SLOT_ROW TT_DSV41_U64_SLOT_EXPONENTS
#define TT_DSV41_MOE_SLOT_K_TILES (TT_DSV41_MOE_SHARE_CHUNKS / 16u)
#endif
// Whether a member's slot holds its row whole: a home unit's rows are cast into such a slot, and the head's x lies
// over the slots.
constexpr bool dsv41_slot_whole = TT_DSV41_MOE_SLOT_BYTES == TT_DSV41_SLOT_BYTES;
// A slot's row is the BFP8 tensor unpacker 0 reads, TT_DSV41_MOE_SLOT_K_TILES tiles of 256 values from
// TT_DSV41_MOE_SLOT_ROW in the slot: the tile of them that holds K chunk c of a member's share from `share_first`.
constexpr uint32_t dsv41_slot_k_tile(uint32_t share_first, uint32_t c) {
    return (dsv41_slot_whole ? share_first + c : c) / 16u;
}
static_assert(TT_DSV41_MOE_HOME_ROWS <= TT_DSV41_MOE_SLOTS && TT_DSV41_MOE_SLOTS <= 255u,
              "a home unit in a team's slots, a unit's rows in a line's byte");
// Then a gatherer's half rows, and the gather's lines: the job's address for the NCRISC, the downs-done (with the
// pass's token blocks) and sent nonces, the nonce the member's flags send, a gatherer's flags, and per pass (as the
// MoE's profile) two wall clocks: when the member's down outputs were out, and on a gatherer when its half's had all
// landed. The half rows hold a verify step's head's rows' edits
// (TT_DSV41_HEAD_EDIT_LINE_ADDR to the hidden), the head's while it runs: a pass's gather is done by then.
#define TT_DSV41_MOE_GATHER_END                                                                                        \
    (TT_DSV41_MOE_GATHER_ADDR + TT_DSV41_MOE_MAX_BLOCKS * TT_EP32_TOKEN_BLOCK * TT_DSV41_GATHER_TOKEN_BYTES)
#if !defined(TT_FW_UNIT_ROWS)
#define TT_DSV41_MOE_GATHER_ADDR (TT_DSV41_MOE_ROWS_ADDR + TT_DSV41_MOE_SLOTS * TT_DSV41_MOE_SLOT_BYTES)
#define TT_DSV41_MOE_NC_JOB_ADDR TT_DSV41_MOE_GATHER_END
#else
#define TT_DSV41_MOE_GATHER_ADDR TT_DSV41_POSITIONS_END
#define TT_DSV41_MOE_NC_JOB_ADDR TT_DSV41_U64_NC_JOB_ADDR
#endif
// A shared expert member's scratch: the gather buffer, which a member that gathers no half leaves unused. A
// gate/up member reads the x sections of its half's place q from its holder (TT_DSV41_MOE_SHARED_HOLDERS_ADDR).
#define TT_DSV41_MOE_SHARED_ADDR ((TT_DSV41_MOE_GATHER_ADDR + 63u) & ~63u)
#define TT_DSV41_MOE_SHARED_END TT_DSV41_MOE_GATHER_END
#define TT_DSV41_MOE_DOWNS_DONE_ADDR (TT_DSV41_MOE_NC_JOB_ADDR + 16u)
// A member's downs-done line, its BRISC's cue to its NCRISC a unit of the team (a layer's first, with or without
// rows, then its later ones): the team's units since the launch as a nonce (tt_nonce_add of the job's),
// the unit's token blocks, whether it is its layer's last on the team, its layer's pass and its rows.
struct TtDsv41DownsDone {
    uint32_t unit;
    uint8_t blocks;
    uint8_t last;
    uint16_t pass;
    uint32_t rows;
    uint32_t reserved;
};
static_assert(sizeof(TtDsv41DownsDone) == 16u && __builtin_offsetof(TtDsv41DownsDone, rows) == 8u);
// The NCRISC's sent line: the layer's nonce once the team's last unit of it is sent, which the member's window jobs
// and reductions wait for, and in its second word the unit's (TtDsv41DownsDone), which its next unit waits for.
#define TT_DSV41_MOE_SENT_ADDR (TT_DSV41_MOE_DOWNS_DONE_ADDR + 16u)
#define TT_DSV41_MOE_UNIT_SENT_ADDR (TT_DSV41_MOE_SENT_ADDR + 4u)
// The previous count from the member's count of its downs done (TT_DSV41_ROUTER_READY_ADDR).
#define TT_DSV41_MOE_READY_RESULT_ADDR (TT_DSV41_MOE_SENT_ADDR + 16u)
#define TT_DSV41_MOE_GATHER_STAGE_ADDR (TT_DSV41_MOE_READY_RESULT_ADDR + 16u)
#define TT_DSV41_MOE_GATHER_FLAGS_ADDR (TT_DSV41_MOE_GATHER_STAGE_ADDR + 16u)
#define TT_DSV41_MOE_GATHER_PROFILE_ADDR (TT_DSV41_MOE_GATHER_FLAGS_ADDR + TT_DSV41_MOE_MEMBERS * TT_EP32_FLAG_STRIDE)
// Then a gatherer's producer lines: a pump's claim and credit lines, and each piece's header and tail (a column piece
// a block and place of the half for each 4 tokens of the block, at most TT_DSV41_MOE_PIECES).
#define TT_DSV41_MOE_PUMP_LINES_ADDR (TT_DSV41_MOE_GATHER_PROFILE_ADDR + TT_DSV41_MOE_PROFILE_PASSES * 8u)
#define TT_DSV41_MOE_PIECES (4u * (TT_DSV41_MOE_SLOTS / TT_DSV41_GROUP_ROWS + TT_EP32_CHIPS / TT_DSV41_BLOCK_CHIPS))
// Then the member's timeline, four words a pass (as the MoE's profile): when the pass's deal line was in, when its
// rows had all landed, the bytes of its ring's strips landed and not yet consumed then, and when its downs were done.
// The 64-row unit's piece tails lie past its gate/up outputs, and the timeline where it is here.
#if !defined(TT_FW_UNIT_ROWS)
#define TT_DSV41_MOE_PIECE_TAILS_ADDR (TT_DSV41_MOE_PUMP_LINES_ADDR + TT_EP32_PUMP_NEXT * 32u)
#define TT_DSV41_MOE_TIMELINE_ADDR (TT_DSV41_MOE_PIECE_TAILS_ADDR + TT_DSV41_MOE_PIECES * TT_DSV41_PIECE_STAGE_BYTES)
static_assert(TT_DSV41_MOE_NC_JOB_ADDR == TT_DSV41_U64_NC_JOB_ADDR &&
              TT_DSV41_MOE_TIMELINE_ADDR == TT_DSV41_U64_TIMELINE_ADDR);
#else
#define TT_DSV41_MOE_PIECE_TAILS_ADDR (TT_DSV41_MOE_GATE_ADDR + 2u * TT_DSV41_MOE_MAX_BLOCKS * TT_DSV41_TILE_BYTES)
#define TT_DSV41_MOE_TIMELINE_ADDR TT_DSV41_U64_TIMELINE_ADDR
#endif
// Then the chip's summers (a summer's NoC coordinate, 16 bits each), its down members ([half][job]), its
// holders ([attention, FFN][half][place], 16 bits each: x_attn's for the q_a/kv jobs and x_ffn's for the gate/up),
// its AG8 classes' first hops (TtDsv41Ag8Hops, a gate/up or q_a job's class its index % TT_EP32_PUMP_CLASSES),
// its halves' q_b rectangles, and a summer's: its rows' flags (a row and rank each, the second word the
// rank's routing weight), stages for its slices'
// exponents and its flags and its down members' done words, each row's mixes ([row][site]
// TtDsv41MhcMix), the norm weights' slices from a line of 64 B, where a pass's DRAM read lands them
// ([site][TT_DSV41_SLICE] FP32), the streams ([row][chunk][stream][128] BF16), y ([row][TT_DSV41_SLICE] FP32: the
// routed and shared sum, then a site's x times its norm weight) and ranks (each TT_DSV41_SUM_RANK_VALUES of
// [row][TT_DSV41_SLICE] BF16; the rows' BFP8 slices over their rank 0 once summed). The shared expert's y (the
// same shape, zero in a launch's first pass) lies just below rank 0, over y's upper half: the sum unpacks it with the
// ranks, as the one before them, and packs y's chunk c over its chunks up to c, unpacked by then. In phase B y holds
// the attention's wo_b chain 0 and TT_DSV41_MOE_SUM_WO_B_ADDR a row's chain 1 at a time (FP32), which the attention
// site sums.
// Sites: the FFN's (its expand, then the attention's collapse) and the attention's (its expand, then the FFN's
// collapse).
#define TT_DSV41_MOE_SUMMERS_ADDR ((TT_DSV41_MOE_TIMELINE_ADDR + TT_DSV41_MOE_PROFILE_PASSES * 16u + 63u) & ~63u)
// In the gap before them, past the window and the gather buffer, a repacker's counts of every layer so far:
// its q_b jobs staged, its o pieces in; then a unit member's: its rows' units m done (2 + m, per unit),
// then their mergers done pulling its partial (each its round-0 row's in the low half, its round-1 row's in
// the high).
#define TT_DSV41_MOE_COUNT_PULLED (2u + TT_DSV41_ROW_UNITS)
#define TT_DSV41_MOE_COUNTS (TT_DSV41_MOE_COUNT_PULLED + 1u)
constexpr uint32_t dsv41_count(uint32_t i) {
    return TT_DSV41_MOE_TIMELINE_ADDR + TT_DSV41_MOE_PROFILE_PASSES * 16u + i * 4u;
}
static_assert(dsv41_count(TT_DSV41_MOE_COUNTS) <= TT_DSV41_MOE_SUMMERS_ADDR);
// A half's down jobs (TT_DSV41_SHARED_DOWN_JOBS, 64 slice columns each).
#define TT_DSV41_SUM_DOWN_JOBS (TT_DSV41_SLICE / 64u)
#define TT_DSV41_MOE_SHARED_DOWNS_ADDR (TT_DSV41_MOE_SUMMERS_ADDR + TT_DSV41_MAX_SUMMERS * 2u)
// wo_b's parts are two chains, places 0 to 3 and 4 to 7 (each part's Dst from the one before), whose FP32 ends the
// summers add: a chain waits only on its own places' wo_a outputs. Their ends ([chain][job]; a part takes
// both halves).
#define TT_DSV41_WO_B_CHAINS 2u
#define TT_DSV41_MOE_WO_BS_ADDR (TT_DSV41_MOE_SHARED_DOWNS_ADDR + 2u * TT_DSV41_SUM_DOWN_JOBS * 2u)
#define TT_DSV41_MOE_SHARED_HOLDERS_ADDR (TT_DSV41_MOE_WO_BS_ADDR + TT_DSV41_WO_B_CHAINS * TT_DSV41_SUM_DOWN_JOBS * 2u)
#define TT_DSV41_MOE_AG8_HOPS_ADDR (TT_DSV41_MOE_SHARED_HOLDERS_ADDR + 2u * 2u * TT_DSV41_BLOCK_CHIPS * 2u)
#define TT_DSV41_MOE_Q_B_RECTS_ADDR (TT_DSV41_MOE_AG8_HOPS_ADDR + uint32_t(sizeof(TtDsv41Ag8Hops)))
#define TT_DSV41_MOE_SUM_FLAGS_ADDR ((TT_DSV41_MOE_Q_B_RECTS_ADDR + 2u * 8u + 63u) & ~63u)
static_assert(TT_DSV41_MOE_AG8_HOPS_ADDR % 4u == 0u && TT_DSV41_MOE_Q_B_RECTS_ADDR % 4u == 0u);
// Then the line a gatherer's add to its team's slot count (TT_DSV41_MOE_SLOT_COUNT_ADDR, at the half 0 gatherer,
// the team's member 0: TtDsv41MoeJob gather_coord) returns the count's value before to, which nothing reads.
#define TT_DSV41_MOE_OPEN_SINK_ADDR (TT_DSV41_MOE_Q_B_RECTS_ADDR + 2u * 8u)
static_assert(TT_DSV41_MOE_OPEN_SINK_ADDR % 16u == 0u &&
              TT_DSV41_MOE_OPEN_SINK_ADDR + 16u <= TT_DSV41_MOE_SUM_FLAGS_ADDR);
// A half's q_b rectangle (TT_DSV41_MOE_Q_B_RECTS_ADDR's [half]: its NoC 1 rect, then its tiles): the members
// of the teams of the half, every team at one half and the teams from half * 6 at two, all of them members.
constexpr uint32_t dsv41_team_half(uint32_t team, uint32_t halves) {
    return halves == 2u ? team / (TT_DSV41_CHIP_EXPERTS / 2u) : 0u;
}
constexpr uint32_t dsv41_sum_flag(uint32_t row, uint32_t rank) {
    return TT_DSV41_MOE_SUM_FLAGS_ADDR + (row * TT_DSV41_TOP_K + rank) * TT_EP32_FLAG_STRIDE;
}
#define TT_DSV41_MOE_SUM_STAGES_ADDR dsv41_sum_flag(TT_DSV41_SUMMER_ROWS, 0u)
// A summer's stage lines: a row's exponents for this chip's owners each, its flags, and its rows' exponents to their
// column owner, 3 lines for each run of them in one owner group (at most 2). Its down members' done words share the
// exponents' lines: it polls them before its sum, once the writes from those are sent.
#define TT_DSV41_SUM_FLAGS_STAGE (TT_DSV41_MOE_SUM_STAGES_ADDR + TT_DSV41_SUMMER_ROWS * 64u)
#define TT_DSV41_SUM_EXPONENTS_STAGE (TT_DSV41_SUM_FLAGS_STAGE + 64u)
#define TT_DSV41_SUM_RUNS 2u
#define TT_DSV41_SUM_DOWNS_STAGE TT_DSV41_SUM_EXPONENTS_STAGE
// A summer's profile of its last TT_DSV41_SUM_PROFILE_PASSES passes, 8 words each: wall clocks when its ranks were in,
// its sum done, its FFN site and x_attn out, its attention in, its attention site done and its writes
// issued.
#define TT_DSV41_SUM_PROFILE_PASSES 8u
#define TT_DSV41_MOE_SUM_PROFILE_ADDR (TT_DSV41_SUM_EXPONENTS_STAGE + TT_DSV41_SUM_RUNS * 3u * 64u)
static_assert(2u * TT_DSV41_SUM_DOWN_JOBS * 16u <= TT_DSV41_SUM_RUNS * 3u * 64u);
static_assert(TT_DSV41_SUMMER_ROWS * TT_DSV41_SLICE_EXPONENTS + 16u <= 3u * 64u && TT_DSV41_SUMMER_ROWS * 16u <= 64u);
#define TT_DSV41_SITES 2u
#define TT_DSV41_SITE_FFN 0u
#define TT_DSV41_SITE_ATTENTION 1u
#define TT_DSV41_MIX_BYTES 96u
// The summers' hc_fn work in turn: pass l's FFN site's, then its attention site's.
constexpr uint32_t dsv41_hc_sequence(uint32_t l, uint32_t site) {
    return TT_DSV41_SITES * l + site;
}
// The summers' exchange of the dots of site sequence q (dsv41_hc_sequence) in a launch whose Engram modules'
// adds follow the passes `engram_pass` (TtDsv41MoeJob's): they number their exchanges through the column owners'
// partials tables, a pass's FFN dots, then its Engram sums, then its attention dots. A launch with a start
// (`step_ends`, TT_DSV41_STEP_START) has no FFN dots of pass 0: its exchanges number from pass 0's attention dots.
template<typename Passes>
constexpr uint32_t dsv41_hc_exchange_of(const Passes &engram_pass, uint32_t q, uint32_t step_ends) {
    uint32_t exchange = q - dsv41_first_ffn(step_ends);
    for (const auto &pass : engram_pass) {
        exchange += pass != TT_DSV41_ENGRAM_NO_PASS && dsv41_hc_sequence(pass, TT_DSV41_SITE_FFN) < q;
    }
    return exchange;
}
#define TT_DSV41_SITE_CHUNKS (TT_DSV41_SLICE / 128u)
#define TT_DSV41_MOE_SUM_MIXES_ADDR (TT_DSV41_MOE_SUM_PROFILE_ADDR + TT_DSV41_SUM_PROFILE_PASSES * 32u)
constexpr uint32_t dsv41_sum_mix(uint32_t row, uint32_t site) {
    return TT_DSV41_MOE_SUM_MIXES_ADDR + (row * TT_DSV41_SITES + site) * TT_DSV41_MIX_BYTES;
}
#define TT_DSV41_MOE_SUM_NORMS_ADDR ((dsv41_sum_mix(TT_DSV41_SUMMER_ROWS, 0u) + 63u) & ~63u)
#define TT_DSV41_MOE_SUM_STREAMS_ADDR                                                                                  \
    ((TT_DSV41_MOE_SUM_NORMS_ADDR + TT_DSV41_SITES * TT_DSV41_SLICE * 4u + 63u) & ~63u)
// Row `row`'s chunk `chunk` of its 4 streams, 128 columns each.
constexpr uint32_t dsv41_sum_streams(uint32_t row, uint32_t chunk) {
    return TT_DSV41_MOE_SUM_STREAMS_ADDR + (row * TT_DSV41_SITE_CHUNKS + chunk) * 4u * 128u * 2u;
}
#define TT_DSV41_MOE_SUM_Y_ADDR dsv41_sum_streams(TT_DSV41_SUMMER_ROWS, 0u)
#define TT_DSV41_MOE_SUM_RANKS_ADDR (TT_DSV41_MOE_SUM_Y_ADDR + TT_DSV41_SUM_RANK_VALUES * 4u)
constexpr uint32_t dsv41_sum_slot(uint32_t row, uint32_t rank) {
    return TT_DSV41_MOE_SUM_RANKS_ADDR + rank * TT_DSV41_SUM_RANK_VALUES * 2u + row * TT_DSV41_SLICE_BYTES;
}
#define TT_DSV41_MOE_SUM_SHARED_ADDR (TT_DSV41_MOE_SUM_RANKS_ADDR - TT_DSV41_SUM_RANK_VALUES * 2u)
// Over rank 0 in phase B, which takes the rows' slices only after the site.
#define TT_DSV41_MOE_SUM_WO_B_ADDR TT_DSV41_MOE_SUM_RANKS_ADDR
static_assert(TT_DSV41_SLICE * 4u <= TT_DSV41_SUM_RANK_VALUES * 2u);
#define TT_DSV41_SUM_RANKS (TT_DSV41_TOP_K + 1u)
static_assert(TT_DSV41_MOE_SUM_SHARED_ADDR == TT_DSV41_MOE_SUM_Y_ADDR + TT_DSV41_SUM_RANK_VALUES * 2u);
#define TT_DSV41_MOE_END dsv41_sum_slot(0u, TT_DSV41_TOP_K)
static_assert(TT_DSV41_MOE_SUM_FLAGS_ADDR % 64u == 0u && TT_DSV41_MOE_SUM_STREAMS_ADDR % 64u == 0u &&
              TT_DSV41_MOE_SUM_RANKS_ADDR % 64u == 0u);
// Then a summer's hc_fn work (sizes below): the broadcast's two stages, a row's group of dots as
// packed, its rows' partials of the latest site ([row][TT_DSV41_HC_PARTIAL_WORDS] F32), that site's mix params
// (TtDsv41MhcParams, broadcast ahead of its slots) and its credits' returned values; then the ring's run 1, to the end
// of L1.
#define TT_DSV41_MOE_HC_STAGES_ADDR ((TT_DSV41_MOE_END + 63u) & ~63u)
#define TT_DSV41_MOE_HC_SCRATCH_ADDR (TT_DSV41_MOE_HC_STAGES_ADDR + 2u * TT_DSV41_HC_STAGE_BYTES)
#define TT_DSV41_MOE_HC_PARTIALS_ADDR (TT_DSV41_MOE_HC_SCRATCH_ADDR + TT_DSV41_HC_GROUP_BYTES)
#define TT_DSV41_MOE_HC_PARAMS_ADDR (TT_DSV41_MOE_HC_PARTIALS_ADDR + TT_DSV41_SUMMER_ROWS * TT_DSV41_HC_PARTIAL_BYTES)
#define TT_DSV41_MOE_HC_CREDIT_ADDR (TT_DSV41_MOE_HC_PARAMS_ADDR + TT_DSV41_HC_PARAMS_BYTES)
#define TT_DSV41_MOE_HC_END ((TT_DSV41_MOE_HC_CREDIT_ADDR + 16u + 63u) & ~63u)
#if !defined(TT_FW_UNIT_ROWS)
#define TT_DSV41_MOE_HIGH_RING_ADDR TT_DSV41_MOE_HC_END
#else
#define TT_DSV41_MOE_HIGH_RING_ADDR TT_DSV41_MOE_HIGH_RING_END
#endif
// The FFN collapse's chunk totals of x's squares as packed ([row][chunk] a Dst row each) share the scratch: BRISC packs
// and reads each within one call.
#define TT_DSV41_MOE_SUM_SQUARES_ADDR TT_DSV41_MOE_HC_SCRATCH_ADDR
#define TT_DSV41_MOE_HIGH_RING_END TT_EP32_OUTPUT_END

// The synthetic balanced routing: global user g's rank k goes to expert (65 (6 g + k) + 7 layer) % experts, of
// TT_DSV41_CHIP_EXPERTS a chip. 65 is prime to the experts of 1 or 32 chips, so every expert takes the same rows when
// the users number an even multiple of the chips, and a user's experts sit about 5 apart.
constexpr uint32_t dsv41_synthetic_expert(uint32_t g, uint32_t k, uint32_t layer, uint32_t experts) {
    return (65u * (TT_DSV41_TOP_K * g + k) + 7u * layer) % experts;
}

// A piece on the links: TT_DSV41_ROW_BYTES of payload, TT_DSV41_PIECE_SQUARES_BYTES (an AG8 piece's rows' sums of
// squares of x, F32 in row order), its 32-byte header (TT_DSV41_PIECE_HEADER_AT), then the pump's tail
// (TtRouteTail), whose kind word says what it is. A row's payload is the user's
// row, to the chips of its experts on this chip's side of the tree (TtDsv41PieceHeader), with the user's route
// (TtDsv41Route, for its weights) in the squares area, whose first words a lander stages each rank's tail over; a
// marker's, its owner's rows a
// global expert, a byte each, to every other chip (TtDsv41PieceHeader); a column piece's, up to 4 tokens'
// TT_DSV41_SLICE_BYTES of one rank of one block's rows at one place, row i's at i TT_DSV41_SLICE_BYTES
// (TtDsv41ColumnHeader, with each row's routing weight), to that place's chip, nothing on the wire in its squares
// area: its lander stages the rows' flag lines there, TT_EP32_FLAG_STRIDE each; an AG8 piece's, two groups' BFP8
// slices of a column owner
// (TT_DSV41_GROUP_SLICE_BYTES each; TtDsv41Ag8Header), to the other chips of its block on the AG8's route set
// (TT_EP32_PUMP_AG8); a hidden piece's, a gate/up job's hidden chunks (dsv41_job_hidden_bytes; TtDsv41Ag8Header, piece
// its job), to the other chips of its block on the AG8's route set; an x_attn piece's, as an AG8 piece's
// slices of the attention's input, without sums of squares, to the router tiles only; a q_a piece's, as a
// hidden piece's, a q_a job's chunks by twos (piece h * TT_DSV41_Q_A_PIECES + k: half h's chunks 2 k and 2 k + 1),
// as many twos as its header counts (dsv41_chunk_group); a wo_a piece's, as a q_a piece's, a wo_a job's
// (TT_DSV41_WO_A_PIECES twos a half); an index q
// piece's, an index q job's users' pieces (TtDsv41Ag8Header, piece h * TT_DSV41_INDEX_Q_JOBS + c: half h's job c),
// to router tile place's index q holder; an index weights piece's, a q_a job's users' index weights
// (TtDsv41Ag8Header, piece h: half h's), to router tile place's index weights holder; an index tau piece's,
// its place's block rows' tau lines (TtDsv41Ag8Header, piece 0), to router tile place's index tau holder; a
// positions
// piece's (TtDsv41PositionsHeader), its rows' emit runs (dsv41_emit_run_bytes each, in order), each to its row's
// home collect's result; an index histogram piece's (TtDsv41Ag8Header, piece h: rows TT_DSV41_SWAP_PIECE_ROWS h on),
// its place's block rows' swap histograms, to router tile place's index histogram holder; a compress piece's
// (TtDsv41Ag8Header, piece k: compressor job k's; owner: the first of the chip's users it holds), its
// place's columns of the chip's users of one half, each to its user's compressor scanner.
#define TT_DSV41_PIECE_ROW 1u
#define TT_DSV41_PIECE_MARKER 2u
#define TT_DSV41_PIECE_COLUMN 3u
#define TT_DSV41_PIECE_AG8 4u
#define TT_DSV41_PIECE_PARTIALS 5u
#define TT_DSV41_PIECE_CANDIDATES 6u
#define TT_DSV41_PIECE_HIDDEN 7u
#define TT_DSV41_PIECE_X_ATTN 8u
#define TT_DSV41_PIECE_Q_A 9u
#define TT_DSV41_PIECE_WO_A 10u
#define TT_DSV41_PIECE_Q 11u
#define TT_DSV41_PIECE_O 12u
#define TT_DSV41_PIECE_INDEX_Q 13u
#define TT_DSV41_PIECE_INDEX_W 14u
#define TT_DSV41_PIECE_INDEX_TAU 15u
#define TT_DSV41_PIECE_POSITIONS 16u
#define TT_DSV41_PIECE_INDEX_HIST 17u
#define TT_DSV41_PIECE_COMPRESS 18u
#define TT_DSV41_PIECE_KEYS 19u
// Engram's lookups: an owner's request, its rows' bucket rows of every lookup of both modules (to every chip,
// as a marker), and a piece of a lookup's x section for a group of a block's rows (from the bucket's chip to the
// block's chips on the grid's routes); TtDsv41EngramHeader.
#define TT_DSV41_PIECE_ENGRAM_REQUEST 20u
#define TT_DSV41_PIECE_ENGRAM_X 21u
// Kinds 22 and 23 are the prefill image's own (dsv41_prefill_map.h, TT_DSV41_PIECE_PF_TOP): a new kind here is 25 on.
// A chip's edge of a looped launch's step (the step edge, TT_DSV41_OWNER_EDGE_FLAGS_ADDR), from its owner 0 to the
// launch's other looping chips on the grid's routes: TtDsv41PieceHeader's nonce the next step's, its owner the sender.
// On decode's images its user is the step-edge latch's epoch, 0 from every chip but the launch's first.
#define TT_DSV41_PIECE_EDGE 24u
#define TT_DSV41_COLUMN_PIECE_ROWS 4u
static_assert(TT_DSV41_COLUMN_PIECE_ROWS * TT_DSV41_SLICE_BYTES <= TT_DSV41_ROW_BYTES &&
              2u * TT_DSV41_GROUP_SLICE_BYTES == TT_DSV41_ROW_BYTES);
static_assert(TT_DSV41_COLUMN_PIECE_ROWS * TT_EP32_FLAG_STRIDE <= TT_DSV41_PIECE_SQUARES_BYTES,
              "a column piece's rows' flag lines in its squares area");
#define TT_DSV41_COLUMN_ROW_BITS 12u
struct TtDsv41ColumnHeader {
    uint32_t nonce; // The layer's.
    uint32_t count;
    uint16_t rows[TT_DSV41_COLUMN_PIECE_ROWS]; // Block row | rank << TT_DSV41_COLUMN_ROW_BITS.
    // Each row's route's weight of its rank (TtDsv41SlotTail), FP32 bits.
    uint32_t weights[TT_DSV41_COLUMN_PIECE_ROWS];
};
static_assert(TT_DSV41_TOP_K <= 1u << (16u - TT_DSV41_COLUMN_ROW_BITS) &&
              __builtin_offsetof(TtDsv41ColumnHeader, rows) == 8u &&
              __builtin_offsetof(TtDsv41ColumnHeader, weights) == 16u);
// An AG8 piece of the column owner `owner` of the chip at `place`: its column rows TT_DSV41_AG8_ROWS piece on.
#define TT_DSV41_AG8_ROWS (2u * TT_DSV41_GROUP_ROWS)
struct TtDsv41Ag8Header {
    uint32_t nonce; // The layer of its rows.
    uint32_t place;
    uint32_t owner;
    uint32_t piece;
    uint32_t buffer; // A table piece's (partials or candidates): its layer's parity.
    // An x_attn piece's: 1 when its stage carries its rows' sums of squares (TT_DSV41_STEP_HEAD), as a slice piece's
    // always does.
    uint32_t squares;
    // A hidden, q_a or wo_a piece's: the pieces of TT_DSV41_SHARED_CHUNKS chunks it carries, from `piece` on
    // (dsv41_chunk_group), its chunks' exponents and then their datums.
    uint32_t count;
    uint32_t reserved;
};
// A positions piece: the collects of the chip at `place` of `rows` block rows `row`, all of one home chip,
// their emit runs in order, for the layer's scan set `set` (the home's lander's table of it).
#define TT_DSV41_POSITIONS_PIECE_ROWS 6u
struct TtDsv41PositionsHeader {
    uint32_t nonce; // The layer's.
    uint16_t place;
    uint16_t rows;
    uint16_t row[TT_DSV41_POSITIONS_PIECE_ROWS];
    uint16_t set;
    uint16_t reserved[5];
};
static_assert(sizeof(TtDsv41PositionsHeader) == 32u);
// A q piece: the heads of the chip at `place` of the owner's row `row` (of its users); an o piece, that
// row's o of the heads of the chip it goes to, `place` the owner's.
struct TtDsv41QHeader {
    uint32_t nonce; // The layer's.
    uint32_t place;
    uint32_t row;
    uint32_t reserved[5];
};
static_assert(sizeof(TtDsv41ColumnHeader) == 32u && sizeof(TtDsv41Ag8Header) == 32u && sizeof(TtDsv41QHeader) == 32u);
struct TtDsv41PieceHeader {
    uint32_t nonce;                   // The layer's.
    uint32_t owner;                   // Global.
    uint32_t user;                    // The owner's.
    uint32_t rank;                    // 0.
    uint16_t experts[TT_DSV41_TOP_K]; // A row's, global, in rank order.
    float scale;                      // A row's (TtDsv41SlotTail).
};
static_assert(sizeof(TtDsv41PieceHeader) == 32u && TT_DSV41_PIECE_SLOT_BYTES % 64u == 0u);
static_assert(TT_DSV41_GATHER_TOKEN_BYTES <= TT_DSV41_ROW_BYTES && TT_DSV41_PIECE_SLOT_BYTES <= TT_NOC_PACKET_BYTES);

#define TT_EP32_KIND_DSV41_OWNER 28u
static_assert(TT_EP32_KIND_DSV41_OWNER == TT_EP32_KIND_PUMP_HUB + 1u);

// Owner job: owner `owner` (global) of chip `chip`, at place `place` of its block, dispatches `users`
// users (chip_users a chip), global users first_user onward, their rows at dsv41_owner_row(u), and sends its column
// rows (dsv41_owner_column_rows) on in the AG8. For `layers` layers, layer l's nonce
// tt_nonce_add(nonce, l), each user's rank k goes to its expert (dsv41_synthetic_expert of `experts`, the host's
// pick when its table holds layers, or its route's, by the word at TT_DSV41_OWNER_PICKS_ADDR): one on
// this chip lands in team e's slots by the landing protocol, a slot claimed from the slot count at team_coord[e], the
// row and then its tail multicast to team_rect[e] (team_tiles[e] tiles) on one path; the user's others go as a row
// piece a first hop through `pumps` (lane (user + l) % 2), with the chips of its experts it reaches and the user's
// route as a second run. Before them, once
// its users' routes of the layer are in, the owner's counts (its rows a global expert) go as a marker piece to each of
// the other `chips` and its chip's teams' to the chip's dealer (dsv41_deal_count at owner_coord[TT_DSV41_DEALER]). The
// dealer, that owner's NCRISC, casts the layer's first lines of the chip's teams (TtDsv41DealLine) to every member here
// (members_rect, members_tiles tiles) once every owner's counts of the layer are in. Column rows: the summers write
// each row's BFP8 slice into its group's (dsv41_owner_group) and then its flag (dsv41_owner_column_flag, the layer
// after); once a piece's 8 rows show a layer the owner sends them as an AG8 piece down tree piece % 4: ag8_hops[class]
// first hops, pump ag8_pump[class][k] with the chips ag8_dests[class][k]. A user's row is the next layer's once its 8
// slices' flags (dsv41_owner_row_flag) show it. It leaves four wall clocks a layer at TT_DSV41_OWNER_PROFILE_ADDR (the
// last TT_DSV41_MOE_PROFILE_PASSES layers, 16 bytes each): its rows out, its groups all in, its users' next rows in,
// and its counts out. Its TRISC0 dispatches each user's row and sends the AG8 pieces. Users past TT_DSV41_OWNER_USERS,
// or an odd count a chip, fail TT_EP32_ERROR_JOB.
#define TT_DSV41_OWNER_USERS 16u
// The DRAM channels a chip's hc_fn slots spread over, so that no channel's members carry their reads.
#define TT_DSV41_HC_CHANNELS 8u

struct TtDsv41OwnerJob {
    uint32_t nonce;
    uint32_t start;
    uint32_t kind;
    uint32_t layers;
    uint32_t users;
    uint32_t first_user;
    uint32_t owner;
    uint32_t team_coord[TT_DSV41_CHIP_EXPERTS];
    uint32_t team_rect[TT_DSV41_CHIP_EXPERTS];
    uint32_t team_tiles[TT_DSV41_CHIP_EXPERTS];
    uint32_t chip;
    uint32_t chips;
    uint32_t experts;
    TtDsv41Pumps pumps;
    uint32_t members_rect;
    uint32_t members_tiles;
    // Its block place.
    uint32_t place;
    // The chip's rows and a user's (dsv41_shape), sharing a word likewise, with a bench's wave, rows a chip
    // (dsv41_launch_shape): only the step bench's --wave-rows sets it; 0, every other launch's, is the step's own wave
    // (dsv41_step_wave_rows).
    uint16_t chip_users;
    uint8_t user_rows;
    uint8_t bench_wave_rows;
    uint32_t owner_coord[TT_DSV41_CHIP_OWNERS];
    uint32_t ag8_dests[TT_EP32_PUMP_CLASSES][TT_DSV41_AG8_HOPS];
    uint8_t ag8_pump[TT_EP32_PUMP_CLASSES][TT_DSV41_AG8_HOPS];
    uint8_t ag8_hops[TT_EP32_PUMP_CLASSES];
    // On the chip's hc_fn broadcaster (its NCRISC): each layer the chip's TT_DSV41_HC_SLOTS slots of the FFN
    // site and then of the attention site from DRAM, a site's slot k k / TT_DSV41_HC_CHANNELS slots past
    // dsv41_dram_slot_hc_addr of the pass's layer slot on channel k % TT_DSV41_HC_CHANNELS's endpoint hc_coord, each to
    // every member on NoC 0 once hc_summers summers have credited each earlier use of its stage; ahead of a site's
    // first slot its mix params from the layer tables on hc_coord[0] (dsv41_dram_slot_params_addr).
    uint8_t hc_caster;
    // The launch's ends (TT_DSV41_STEP_START, TT_DSV41_STEP_END): with a start the owner hands no row before pass 0's
    // attention site's and dispatches and counts from pass 1; its broadcaster casts no FFN slots of pass 0, its dealer
    // no lines. With an end it waits for the last pass's x_attn only: no rows, routes or candidates after it, and its
    // broadcaster casts no attention slots of it. With TT_DSV41_STEP_ENGRAM its TRISC1 runs Engram's lookups from the
    // launch's start (dsv41_engram_step_main), and with TT_DSV41_STEP_RINGS the drafter's part after them
    // (dsv41_draft_run): rings without the lookups, whose launch leaves the blocks' chips, fail TT_EP32_ERROR_JOB.
    uint8_t step_ends;
    // The launch's exchanges through its partials table: a layer's FFN site's hc_fn dots, after a pass with
    // an Engram module the module's sums, then its attention site's dots; with TT_DSV41_STEP_HEAD one more after
    // them, the head's (dsv41_owner_head).
    uint16_t hc_exchanges;
    // The layer slot whose sets (the DRAM map's, dsv41_dram.h) pass p's sites read: dsv41_pass_slot of hc_slot under
    // hc_stride. Stride 0: one slot's sets serve every pass. An hc_slot past the map's fails TT_EP32_ERROR_JOB.
    uint16_t hc_slot;
    uint16_t hc_stride;
    uint32_t hc_summers;
    uint16_t hc_coord[TT_DSV41_HC_CHANNELS];
    // Its place's router tile: each AG8 piece also goes there, as piece owner % TT_DSV41_CHIP_OWNERS *
    // (column rows / TT_DSV41_AG8_ROWS) + piece of its layer (dsv41_router_forward).
    uint32_t router_coord;
};
static_assert(sizeof(TtDsv41OwnerJob) == TT_EP32_JOB_BYTES &&
                  __builtin_offsetof(TtDsv41OwnerJob, user_rows) ==
                      __builtin_offsetof(TtDsv41OwnerJob, chip_users) + 2u &&
                  __builtin_offsetof(TtDsv41OwnerJob, bench_wave_rows) ==
                      __builtin_offsetof(TtDsv41OwnerJob, user_rows) + 1u &&
                  __builtin_offsetof(TtDsv41OwnerJob, place) + 4u == __builtin_offsetof(TtDsv41OwnerJob, chip_users),
              "an owner's job is full");

// A column owner's rows, of `chip_users` users a chip: R / 2 of a block's R.
constexpr uint32_t dsv41_owner_column_rows(uint32_t chip_users) {
    return TT_DSV41_BLOCK_CHIPS * chip_users / TT_DSV41_CHIP_OWNERS;
}
#define TT_DSV41_COLUMN_ROWS dsv41_owner_column_rows(TT_DSV41_CHIP_OWNERS *TT_DSV41_OWNER_USERS)
#define TT_DSV41_COLUMN_GROUPS (TT_DSV41_COLUMN_ROWS / TT_DSV41_GROUP_ROWS)
static_assert(TT_DSV41_MAX_SUMMERS == TT_DSV41_CHIP_OWNERS * TT_DSV41_COLUMN_ROWS / 2u);
static_assert(TT_DSV41_CHIP_OWNERS * TT_DSV41_COLUMN_ROWS <= 1u << TT_DSV41_COLUMN_ROW_BITS,
              "a block row in a column piece's header (TtDsv41ColumnHeader)");

// An owner's L1. Below the program, from the dsv41 image's end: its users' rows, each then a tail as it goes to a team
// here; their flags, a source place each; its column groups' flags. From the input area: its column groups' BFP8
// slices (TT_DSV41_GROUP_SLICE_BYTES each, as the summers round them), the profile and lines (its claims' returned
// counts, its marker, each user's ready layer), then its producer's: a pump's claim and credit lines, a header and tail
// a user and pump, and an AG8 piece's a hop, and the marker piece's payload and a header and tail a pump.
#define TT_DSV41_OWNER_ROWS_ADDR TT_DSV41_IMAGE_END
constexpr uint32_t dsv41_owner_row(uint32_t u) {
    return TT_DSV41_OWNER_ROWS_ADDR + u * TT_DSV41_SLOT_BYTES;
}
#define TT_DSV41_OWNER_ROW_FLAGS_ADDR dsv41_owner_row(TT_DSV41_OWNER_USERS)
constexpr uint32_t dsv41_owner_row_flag(uint32_t u, uint32_t place) {
    return TT_DSV41_OWNER_ROW_FLAGS_ADDR + (u * TT_DSV41_BLOCK_CHIPS + place) * TT_EP32_FLAG_STRIDE;
}
#define TT_DSV41_OWNER_COLUMN_FLAGS_ADDR dsv41_owner_row_flag(TT_DSV41_OWNER_USERS, 0u)
constexpr uint32_t dsv41_owner_column_flag(uint32_t column_row) {
    return TT_DSV41_OWNER_COLUMN_FLAGS_ADDR + column_row * TT_EP32_FLAG_STRIDE;
}
// Then, on the chip's dealer (owner TT_DSV41_DEALER of the chip): every owner's rows of a layer for the chip's
// teams (TtDsv41Marker, a set a layer parity), the stage of a layer's first lines, its
// NCRISC's job pointer and done line, a line of zeros (a team's slot count cleared), each team's taken line as last
// read (TT_DSV41_MOE_TAKEN_ADDR of its member 0), the dealer's wait line (the place's nonce and, one up, the team it
// holds a line for until the team has taken earlier ones; no team otherwise), four words a layer (as the
// owner's profile): when the layer's counts were all in, its first lines cast and its parked units' lines all cast,
// and those units' rows; and the park's counts (dsv41_park_count): the rows of a parked unit the chip's DRAM holds
// (dsv41_park_dram), a word a unit, zeroed by the host at a launch's load and by the dealer once it casts the unit's
// line.
#define TT_DSV41_DEALER (TT_DSV41_CHIP_OWNERS - 1u)
#define TT_DSV41_OWNER_COUNTS_ADDR dsv41_owner_column_flag(TT_DSV41_COLUMN_ROWS)
constexpr uint32_t dsv41_deal_count(uint32_t nonce, uint32_t owner) {
    return TT_DSV41_OWNER_COUNTS_ADDR +
           ((nonce & 1u) * TT_DSV41_CHIP_OWNERS * TT_EP32_CHIPS + owner) * uint32_t(sizeof(TtDsv41Marker));
}
#define TT_DSV41_OWNER_DEAL_STAGE_ADDR dsv41_deal_count(1u, TT_DSV41_CHIP_OWNERS *TT_EP32_CHIPS)
#define TT_DSV41_OWNER_DEAL_JOB_ADDR                                                                                   \
    (TT_DSV41_OWNER_DEAL_STAGE_ADDR + TT_DSV41_CHIP_EXPERTS * uint32_t(sizeof(TtDsv41DealLine)))
#define TT_DSV41_OWNER_DEAL_DONE_ADDR (TT_DSV41_OWNER_DEAL_JOB_ADDR + 16u)
#define TT_DSV41_OWNER_DEAL_CLOSED_ADDR (TT_DSV41_OWNER_DEAL_DONE_ADDR + 16u)
#define TT_DSV41_OWNER_DEAL_TAKEN_ADDR (TT_DSV41_OWNER_DEAL_CLOSED_ADDR + 16u)
#define TT_DSV41_OWNER_DEAL_WAIT_ADDR (TT_DSV41_OWNER_DEAL_TAKEN_ADDR + TT_DSV41_CHIP_EXPERTS * 16u)
#define TT_DSV41_OWNER_DEAL_PROFILE_ADDR (TT_DSV41_OWNER_DEAL_WAIT_ADDR + 16u)
// The park's shape, the image's (the unit queue): a pass's rows at most, every owner's users on every chip, which no
// expert's rows of a layer pass, and the experts whose strips a chip holds, its own (an image with copies of other
// chips' experts holds more). A held expert's rows past its home unit are parked by their casters, in claim order,
// in units of a team's slots, and read from the park by the members of the units the deal gives them.
#define TT_DSV41_PASS_ROWS (TT_DSV41_MOE_MAX_OWNERS * TT_DSV41_OWNER_USERS)
#define TT_DSV41_HELD_EXPERTS TT_DSV41_CHIP_EXPERTS
#define TT_DSV41_PARK_ROWS (TT_DSV41_PASS_ROWS - TT_DSV41_MOE_HOME_ROWS)
// The 64-row unit's image keeps this map's count: an owner's map is one for the host, and that image's dealer is
// prefill's own (dsv41_prefill_map.h).
#if !defined(TT_FW_UNIT_ROWS)
#define TT_DSV41_PARK_UNITS ((TT_DSV41_PARK_ROWS + TT_DSV41_MOE_SLOTS - 1u) / TT_DSV41_MOE_SLOTS)
#else
#define TT_DSV41_PARK_UNITS ((TT_DSV41_PARK_ROWS + TT_DSV41_MOE_HOME_ROWS - 1u) / TT_DSV41_MOE_HOME_ROWS)
#endif
// A parked row in DRAM: the row and its tail (TT_DSV41_SLOT_BYTES) in whole 64 B lines.
#define TT_DSV41_PARK_SLOT_BYTES ((TT_DSV41_SLOT_BYTES + 63u) & ~63u)
#define TT_DSV41_OWNER_PARK_COUNTS_ADDR                                                                                \
    ((TT_DSV41_OWNER_DEAL_PROFILE_ADDR + TT_DSV41_MOE_PROFILE_PASSES * 16u + 63u) & ~63u)
// The count of held expert `expert`'s parked unit `unit` (its rows from unit * TT_DSV41_MOE_SLOTS on of its park) in
// the layer `nonce`, a set a layer parity: a caster adds one a row once the row's write is acknowledged, a caster on
// another tile by a NoC atomic, the dispatcher of the dealer's own tile (`local`) by a store to a word of its own,
// since a core's store and a NoC's add to one word would lose counts. A unit's rows are the two words' sum.
constexpr uint32_t dsv41_park_count(uint32_t nonce, bool local, uint32_t expert, uint32_t unit) {
    return TT_DSV41_OWNER_PARK_COUNTS_ADDR +
           ((((nonce & 1u) * 2u + (local ? 1u : 0u)) * TT_DSV41_HELD_EXPERTS + expert) * TT_DSV41_PARK_UNITS + unit) *
               4u;
}
#define TT_DSV41_OWNER_DEAL_END dsv41_park_count(1u, true, TT_DSV41_HELD_EXPERTS, 0u)
// Then, on every owner: the line those atomics return the count's value before to, which nothing reads, and the
// stage of its dispatcher's early words (dsv41_early_addr).
#define TT_DSV41_OWNER_PARK_SINK_ADDR ((TT_DSV41_OWNER_DEAL_END + 15u) & ~15u)
#define TT_DSV41_OWNER_EARLY_STAGE_ADDR (TT_DSV41_OWNER_PARK_SINK_ADDR + 16u)
// Then a bench's hold (--hold-row), zeros without one: the owner's dispatcher holds its first user's rows of the
// layer of `nonce` back until `cycles` of the wall clock after its counts of that layer went, so that other users'
// rows of the layer after claim on teams that still wait for a row of this one.
struct TtDsv41Hold {
    uint32_t nonce;
    uint32_t cycles;
    uint32_t zero[2];
};
#define TT_DSV41_OWNER_HOLD_ADDR (TT_DSV41_OWNER_EARLY_STAGE_ADDR + 16u)
// Then the line the dealer reads a team's slot count into before it stores it closed.
#define TT_DSV41_OWNER_DEAL_COUNT_ADDR (TT_DSV41_OWNER_HOLD_ADDR + 16u)
#define TT_DSV41_OWNER_LOW_END (TT_DSV41_OWNER_DEAL_COUNT_ADDR + 16u)
static_assert(TT_DSV41_SLOT_BYTES % 16u == 0u && TT_DSV41_OWNER_COUNTS_ADDR % 64u == 0u &&
              TT_DSV41_MOE_HOME_ROWS < TT_DSV41_PASS_ROWS && TT_DSV41_PASS_ROWS <= TT_DSV41_COUNT_HALF &&
              sizeof(TtDsv41Hold) == 16u && TT_DSV41_OWNER_LOW_END <= TT_EP32_PROGRAM_ADDR);
// The image's owners' part (rules.py), which only a tile with an owner's job is loaded with (dsv41_owner_kind): those
// jobs' entry (dsv41_owner_run) and all only it reaches, in the L1 below the program: above the benches' part, itself
// above an owner's low L1 (to its park sink, then the early stage, hold and dealer-count lines). In the image's file
// it follows the high part's whole L1 (brisc.ld).
#define TT_DSV41_OWNER_PART_ADDR 0x6C000u
#define TT_DSV41_OWNER_PART_BYTES 0x10000u
#define TT_DSV41_OWNER_PART_FILE (TT_DSV41_IMAGE_END + TT_DSV41_MEMBER_HIGH_BYTES)
// The image's benches' part, which only a tile with a bench's job is loaded with (dsv41_bench_kind): those jobs' entry
// (dsv41_bench_run) and all only it reaches. A bench's tile has no low map of its own (its job gives its L1, from the
// input area up), and the part lies below the owners' and above an owner's low L1, so a tile may hold both. In the
// image's file it follows the owners' part's whole L1.
#define TT_DSV41_BENCH_PART_ADDR 0x60000u
#define TT_DSV41_BENCH_PART_BYTES 0xC000u
#define TT_DSV41_BENCH_PART_FILE (TT_DSV41_OWNER_PART_FILE + TT_DSV41_OWNER_PART_BYTES)
// The prefill image's benches' part holds next prefill's jobs alone (dsv41_bench_run), whose tiles are never owners
// and have no low map: it starts below the benches' part's place, over an owner's low L1, and runs on over the
// owners' part's L1.
#define TT_DSV41_NPF_PART_ADDR 0x50000u
#define TT_DSV41_NPF_PART_BYTES (TT_DSV41_OWNER_PART_ADDR + TT_DSV41_OWNER_PART_BYTES - TT_DSV41_NPF_PART_ADDR)
static_assert(TT_DSV41_IMAGE_END <= TT_DSV41_NPF_PART_ADDR && TT_DSV41_NPF_PART_ADDR <= TT_DSV41_BENCH_PART_ADDR);
static_assert(TT_DSV41_OWNER_LOW_END <= TT_DSV41_BENCH_PART_ADDR &&
                  TT_DSV41_BENCH_PART_ADDR + TT_DSV41_BENCH_PART_BYTES <= TT_DSV41_OWNER_PART_ADDR &&
                  TT_DSV41_OWNER_PART_ADDR + TT_DSV41_OWNER_PART_BYTES <= TT_EP32_PROGRAM_ADDR,
              "the image's benches' and owners' parts between an owner's low L1 and the program");
// A decode image's dealer keeps the rows it dealt the chip's experts in each of a verify's layers (dealer_sum's), a
// line a layer at the layer's place among TT_DSV41_MOE_PROFILE_PASSES, past an owner's low L1 and under the benches'
// part: what the route counts read at a lay's end (tt-lab dsv41-step-bench --route-counts, dsv41_route_counts.h). A
// draft step's deal keeps none, so the verify's before it stand. The prefill images' owners' map lies there.
struct TtDsv41DealRows {
    uint16_t rows[TT_DSV41_CHIP_EXPERTS];
    uint32_t zero;
    uint32_t nonce; // The layer's, stored last.
};
#define TT_DSV41_OWNER_DEAL_ROWS_ADDR ((TT_DSV41_OWNER_LOW_END + 31u) & ~31u)
static_assert(sizeof(TtDsv41DealRows) == 32u &&
                  TT_DSV41_OWNER_DEAL_ROWS_ADDR + TT_DSV41_MOE_PROFILE_PASSES * sizeof(TtDsv41DealRows) <=
                      TT_DSV41_BENCH_PART_ADDR,
              "the dealer's kept rows between an owner's low L1 and the benches' part");
#define TT_DSV41_OWNER_GROUPS_ADDR TT_EP32_INPUT_ADDR
constexpr uint32_t dsv41_owner_group(uint32_t group) {
    return TT_DSV41_OWNER_GROUPS_ADDR + group * TT_DSV41_GROUP_SLICE_BYTES;
}
static_assert(TT_DSV41_GROUP_SLICE_BYTES % 16u == 0u);
#define TT_DSV41_OWNER_PROFILE_ADDR dsv41_owner_group(TT_DSV41_COLUMN_GROUPS)
#define TT_DSV41_OWNER_CLAIMS_ADDR (TT_DSV41_OWNER_PROFILE_ADDR + TT_DSV41_MOE_PROFILE_PASSES * 16u)
#define TT_DSV41_OWNER_MARKERS_ADDR (TT_DSV41_OWNER_CLAIMS_ADDR + TT_DSV41_OWNER_USERS * TT_DSV41_TOP_K * 16u)
#define TT_DSV41_OWNER_READY_ADDR (TT_DSV41_OWNER_MARKERS_ADDR + uint32_t(sizeof(TtDsv41Marker)))
#define TT_DSV41_OWNER_AG8_PIECES (TT_DSV41_COLUMN_ROWS / TT_DSV41_AG8_ROWS)
#define TT_DSV41_OWNER_PUMP_LINES_ADDR (TT_DSV41_OWNER_READY_ADDR + TT_DSV41_OWNER_USERS * 4u)
#define TT_DSV41_OWNER_PIECE_TAILS_ADDR (TT_DSV41_OWNER_PUMP_LINES_ADDR + TT_EP32_PUMP_NEXT * 32u)
#define TT_DSV41_OWNER_AG8_TAILS_ADDR                                                                                  \
    (TT_DSV41_OWNER_PIECE_TAILS_ADDR + TT_DSV41_OWNER_USERS * TT_EP32_PUMP_NEXT * TT_DSV41_PIECE_STAGE_BYTES)
#define TT_DSV41_OWNER_MARKER_ADDR                                                                                     \
    (TT_DSV41_OWNER_AG8_TAILS_ADDR + TT_DSV41_OWNER_AG8_PIECES * TT_DSV41_AG8_HOPS * TT_DSV41_OWNER_STAGE_BYTES)
#define TT_DSV41_OWNER_MARKER_TAILS_ADDR (TT_DSV41_OWNER_MARKER_ADDR + 512u)
static_assert(TT_DSV41_CHIP_EXPERTS * TT_EP32_CHIPS <= 512u, "a marker's rows a global expert, a byte each");
static_assert(TT_DSV41_OWNER_MARKER_TAILS_ADDR + TT_EP32_PUMP_NEXT * TT_DSV41_PIECE_STAGE_BYTES <= 0x180000u);
// Then, on the hc_fn broadcaster (TtDsv41OwnerJob hc_caster), its two stages (TT_DSV41_HC_STAGE_BYTES), the summers'
// credits (a word a stage; an unrouted launch's, of more stages, are past the picks table: dsv41_owner_hc_credits),
// its NCRISC's job pointer and its done line.
#define TT_DSV41_OWNER_HC_STAGES_ADDR                                                                                  \
    ((TT_DSV41_OWNER_MARKER_TAILS_ADDR + TT_EP32_PUMP_NEXT * TT_DSV41_PIECE_STAGE_BYTES + 63u) & ~63u)
#define TT_DSV41_OWNER_HC_CREDITS_ADDR (TT_DSV41_OWNER_HC_STAGES_ADDR + 2u * TT_DSV41_HC_STAGE_BYTES)
#define TT_DSV41_OWNER_HC_JOB_ADDR (TT_DSV41_OWNER_HC_CREDITS_ADDR + 16u)
#define TT_DSV41_OWNER_HC_DONE_ADDR (TT_DSV41_OWNER_HC_JOB_ADDR + 16u)

#define TT_EP32_KIND_DSV41_HUB 29u
static_assert(TT_EP32_KIND_DSV41_HUB == TT_EP32_KIND_DSV41_OWNER + 1u);

// Hub job: a pump hub (TtEp32PumpHubJob) landing into its own land ring (TT_DSV41_HUB_LAND_ADDR,
// TT_DSV41_HUB_LAND_SLOTS slots of TT_DSV41_PIECE_SLOT_BYTES, freed at
// TT_DSV41_HUB_LAND_LINE_ADDR), whose NCRISC lands each piece by its kind (TtDsv41LanderJob at
// TT_DSV41_HUB_LANDER_ADDR) on chip `chip`, at place `place` of its block, of `users` users a chip: a row in each of
// its experts' teams here (team_coord, team_rect, team_tiles), as an owner lands its own; a marker's rows for the
// chip's teams into the chip's dealer (dsv41_deal_count at owner_coord[TT_DSV41_DEALER]); a column piece's rows at
// their summers here
// (summers and summer_count, as TtDsv41MoeJob's), each then its flag; an AG8 piece's rows of this chip's users into
// their rows at their owners, each then its flag, and the piece to its place's router tile (router_coord, as piece
// owner * column pieces + piece of its layer: dsv41_router_forward). The lander runs until the hub's stop line shows
// `nonce` and no piece is waiting.
struct TtDsv41LanderJob {
    uint32_t nonce;
    uint32_t xfer_nonce;
    uint32_t chip;
    uint32_t land_tag;
    uint32_t stop_addr;
    uint32_t owner_coord[TT_DSV41_CHIP_OWNERS];
    uint32_t team_coord[TT_DSV41_CHIP_EXPERTS];
    uint32_t team_rect[TT_DSV41_CHIP_EXPERTS];
    uint32_t team_tiles[TT_DSV41_CHIP_EXPERTS];
    uint32_t members_rect;
    uint32_t members_tiles;
    uint32_t place;
    uint32_t users;
    // A user's rows, of the chip's `users` rows (dsv41_shape).
    uint32_t user_rows;
    uint32_t summer_count;
    uint16_t router_coord[TT_DSV41_BLOCK_CHIPS];
    uint16_t summers[TT_DSV41_MAX_SUMMERS];
    // A bench's wave, rows a chip (dsv41_launch_shape): only the step bench's --wave-rows sets it; 0, every other
    // launch's, is the step's own wave (dsv41_step_wave_rows).
    uint32_t bench_wave_rows;
#if TT_DSV41_LOWLAT
    // A farm chip's lander: a row piece lands with its tail at the row's chip summer, its tail
    // in the first chip summer's table too, and a farm piece at its row's ring summer (`summers`:
    // dsv41_farm_lander_sum).
    uint32_t farm;
    // Whether the launch attends by heads (TT_DSV41_UNROUTED_HEADS): the ring rows' pieces are then a home group's
    // of the block (dsv41_rings_home_rows).
    uint32_t heads;
#endif
};
// A dsv41 hub's L1 below the program: the lander's job and its done line, its stages (a claim line a rank, the line
// its adds to the park's counts return to, a flag, a slice's exponents for each row of an AG8 piece), its chip's
// attention members', repackers' and compressor scanners' coordinates (TtDsv41HubCoords), its home
// collects' (TtDsv41HubHomes, a table a scan set) and the land ring's freed line. The land ring lies in the
// input area, past its pump's local ring (tt_dsv41.cpp asserts it) and up to its router tile's weights, so the image
// may grow.
#define TT_DSV41_HUB_LAND_SLOTS 16u
#define TT_DSV41_HUB_LANDER_ADDR TT_DSV41_IMAGE_END
#define TT_DSV41_HUB_DONE_ADDR (TT_DSV41_HUB_LANDER_ADDR + 0x1F0u)
#define TT_DSV41_HUB_STAGE_ADDR (TT_DSV41_HUB_LANDER_ADDR + 0x200u)
#define TT_DSV41_HUB_COORDS_ADDR (TT_DSV41_HUB_STAGE_ADDR + 0x280u)
#define TT_DSV41_HUB_HOMES_ADDR (TT_DSV41_HUB_COORDS_ADDR + 128u)
#define TT_DSV41_HUB_LAND_LINE_ADDR (TT_DSV41_HUB_HOMES_ADDR + TT_DSV41_SCAN_SETS * 192u)
#define TT_DSV41_HUB_LANDER_END (TT_DSV41_HUB_LAND_LINE_ADDR + 64u)
#define TT_DSV41_HUB_LAND_ADDR (TT_DSV41_ROUTER_WEIGHTS_ADDR - TT_DSV41_HUB_LAND_SLOTS * TT_DSV41_PIECE_SLOT_BYTES)
static_assert(sizeof(TtDsv41LanderJob) <= 0x1F0u && (TT_DSV41_TOP_K + 2u) * 16u + TT_DSV41_AG8_ROWS * 64u <= 0x280u &&
              TT_DSV41_HUB_LANDER_END % 64u == 0u);

#define TT_EP32_KIND_DSV41_MHC 30u
static_assert(TT_EP32_KIND_DSV41_MHC == TT_EP32_KIND_DSV41_HUB + 1u);

// The mHC site on one row's 128 columns of a chip's stream slice, FP32 values (BF16 ones in the streams and y):
// a member's share, a team's 10 members holding 5 column chunks of the chip's 640 for each half of the team's rows.
#define TT_DSV41_MHC_COLS 128u
#define TT_DSV41_MHC_STREAMS 4u
struct TtDsv41MhcRow {
    float h[TT_DSV41_MHC_STREAMS][TT_DSV41_MHC_COLS]; // The site's input streams.
    float y[TT_DSV41_MHC_COLS];                       // The sublayer's output.
};
// A row's mix, FP32 bits: the next site's pre, this site's post, and comb[i][j], stream i's weight in output stream j.
struct TtDsv41MhcMix {
    uint32_t pre[TT_DSV41_MHC_STREAMS];
    uint32_t post[TT_DSV41_MHC_STREAMS];
    uint32_t comb[TT_DSV41_MHC_STREAMS][TT_DSV41_MHC_STREAMS];
};
static_assert(sizeof(TtDsv41MhcMix) == TT_DSV41_MIX_BYTES &&
              TT_DSV41_SITE_CHUNKS * TT_DSV41_MHC_COLS == TT_DSV41_SLICE);
// The mix of a step's start (TT_DSV41_STEP_START), F32 bits: pre the one-hot of stream 0, post zero, comb the identity.
constexpr TtDsv41MhcMix dsv41_start_mix() {
    TtDsv41MhcMix mix{};
    mix.pre[0] = 0x3F800000u;
    for (uint32_t j = 0; j < TT_DSV41_MHC_STREAMS; ++j) {
        mix.comb[j][j] = 0x3F800000u;
    }
    return mix;
}
// The output streams (rounded to BF16), x (the output streams collapsed by pre, rounded to BF16) times the norm
// weight, and the SFPU's lanes of the output streams' and x's squares: the even words of hsq and xsq hold the row's
// totals, the odd words the odd columns' partials.
struct TtDsv41MhcOut {
    float h[TT_DSV41_MHC_STREAMS][TT_DSV41_MHC_COLS];
    float xw[TT_DSV41_MHC_COLS];
    float hsq[64];
    float xsq[64];
};

// mHC site bench job (one core): `passes` times, for each of `rows` rows at input_addr (TtDsv41MhcRow) with its
// mix at mix_addr (TtDsv41MhcMix) and the norm weight's TT_DSV41_MHC_COLS columns (FP32) at weight_addr, the expand
// (sfpu_mhc_expand), the next site's collapse and the totals into output_addr (TtDsv41MhcOut). {cycles of the whole
// job, of its SFPU work alone} go to cycles_addr.
struct TtDsv41MhcJob {
    uint32_t nonce;
    uint32_t start;
    uint32_t kind;
    uint32_t rows;
    uint32_t passes;
    uint32_t input_addr;
    uint32_t mix_addr;
    uint32_t weight_addr;
    uint32_t output_addr;
    uint32_t cycles_addr;
};
static_assert(TT_EP32_JOB_HEADER_OK(TtDsv41MhcJob));

#define TT_EP32_KIND_DSV41_MHC_DOTS 31u
static_assert(TT_EP32_KIND_DSV41_MHC_DOTS == TT_EP32_KIND_DSV41_MHC + 1u);

// hc_fn's rows (TT_DSV41_MHC_DOTS) against a member's output streams, FP32: its 4 x TT_DSV41_MHC_COLS columns of each.
#define TT_DSV41_MHC_DOTS 24u
#define TT_DSV41_MHC_DOT_GROUP 12u
#define TT_DSV41_MHC_K (TT_DSV41_MHC_STREAMS * TT_DSV41_MHC_COLS)
// A row's dots as the SFPU leaves them: dot d's total in the even words of dots[d], the odd words undefined.
struct TtDsv41MhcDots {
    float dots[TT_DSV41_MHC_DOTS][64];
};

// mHC dots bench job (one core): `passes` times, for each of `rows` rows of output streams at streams_addr
// ([rows][TT_DSV41_MHC_K] FP32), its dots with each of hc_fn's rows at fn_addr ([TT_DSV41_MHC_DOTS][TT_DSV41_MHC_K]
// FP32) into output_addr (TtDsv41MhcDots), a group of TT_DSV41_MHC_DOT_GROUP rows of hc_fn in Dst at a time. {cycles
// of the whole job, of its SFPU work alone} go to cycles_addr.
struct TtDsv41MhcDotsJob {
    uint32_t nonce;
    uint32_t start;
    uint32_t kind;
    uint32_t rows;
    uint32_t passes;
    uint32_t streams_addr;
    uint32_t fn_addr;
    uint32_t output_addr;
    uint32_t cycles_addr;
};
static_assert(TT_EP32_JOB_HEADER_OK(TtDsv41MhcDotsJob));

#define TT_EP32_KIND_DSV41_MHC_MIX 32u
static_assert(TT_EP32_KIND_DSV41_MHC_MIX == TT_EP32_KIND_DSV41_MHC_DOTS + 1u);

// A site's mix parameters, FP32 bits: hc_scale (pre's, post's, comb's) and hc_base.
struct TtDsv41MhcParams {
    uint32_t scale[3];
    uint32_t base[TT_DSV41_MHC_DOTS];
};
// The mix's quantities with rows on the SFPU's lanes, each an FP32 64-value block, row r (of 32) at value
// 16 (r / 8) + 2 (r % 8): in, the 24 dot totals then the rows' inverse RMS; out, pre[4], post[4] and comb[i][j] at
// 8 + 4 i + j.
#define TT_DSV41_MHC_MIX_IN (TT_DSV41_MHC_DOTS + 1u)
#define TT_DSV41_MHC_SINKHORN_PASSES 20u
#define TT_DSV41_MHC_EPS_BITS 0x358637BDu // hc_eps (kernels.sfpu's mhc_eps).

// Quantity q's hc_scale: pre's, post's or comb's.
constexpr uint32_t dsv41_mhc_scale_of(uint32_t q) {
    return q < TT_DSV41_MHC_STREAMS ? 0u : q < 2u * TT_DSV41_MHC_STREAMS ? 1u : 2u;
}

// mHC mix bench job (one core): `passes` times, the mixes of 32 rows (TT_DSV41_MHC_MIX_IN blocks at input_addr)
// with the site's params (TtDsv41MhcParams at params_addr) into output_addr (TT_DSV41_MHC_DOTS blocks): the logits
// (dot times inverse RMS times scale plus base), pre = sigmoid + hc_eps, post = 2 sigmoid, comb's rows softmax plus
// hc_eps, then 20 column and 19 row normalizations, columns first. {cycles of the whole job, of its SFPU work alone}
// go to cycles_addr.
struct TtDsv41MhcMixJob {
    uint32_t nonce;
    uint32_t start;
    uint32_t kind;
    uint32_t passes;
    uint32_t input_addr;
    uint32_t params_addr;
    uint32_t output_addr;
    uint32_t cycles_addr;
};
static_assert(TT_EP32_JOB_HEADER_OK(TtDsv41MhcMixJob));

#define TT_EP32_KIND_DSV41_HC_DOTS 33u
static_assert(TT_EP32_KIND_DSV41_HC_DOTS == TT_EP32_KIND_DSV41_MHC_MIX + 1u);

// A chip's hc_fn dots on the FPU: rows of a site's input streams, [row][TT_DSV41_HC_K] BF16 (each row's 4
// streams of the chip's TT_DSV41_SLICE columns), against the chip's TT_DSV41_HC_K columns of hc_fn's
// TT_DSV41_MHC_DOTS rows. hc_fn is held as TT_DSV41_HC_PLANES BF16 planes of at most 7 significant bits each, which
// SrcB holds exactly and which sum to its F32 values exactly, so with the rows in SrcA over 2 fidelity phases every
// product is exact. A K block of 32 columns at a time: unpacker 0 tileizes 32 rows (TT_DSV41_HC_BANK_ROWS) of it
// transposed into SrcA (face f: column 2 r + h is row 8 f + r's half h), each plane's SrcB a block of
// [half][TT_DSV41_HC_GROUPS groups of 8 hc_fn rows][8][16] (the planes [K block][plane][block]). Face f's Dst rows
// from TT_DSV41_HC_FACE_ROWS f hold [half][group][8 hc_fn rows][16], the even columns valid in half 0's and the odd
// in half 1's; their sum is the row's dot.
#define TT_DSV41_HC_K (TT_DSV41_MHC_STREAMS * TT_DSV41_SLICE)
#define TT_DSV41_HC_K_BLOCKS (TT_DSV41_HC_K / 32u)
#define TT_DSV41_HC_PLANES 4u
#define TT_DSV41_HC_GROUPS (TT_DSV41_MHC_DOTS / 8u)
#define TT_DSV41_HC_BLOCK_DATUMS (2u * TT_DSV41_HC_GROUPS * 8u * 16u)
#define TT_DSV41_HC_BANK_ROWS 32u
#define TT_DSV41_HC_MAX_ROWS 64u
#define TT_DSV41_HC_FACE_ROWS (2u * TT_DSV41_HC_GROUPS * 8u)
static_assert(TT_DSV41_MHC_DOTS % 8u == 0u && TT_DSV41_HC_K % 32u == 0u);
// Whether word `i` of the dots' Dst rows is one the dots are read from: a half's columns.
constexpr bool dsv41_hc_dots_word_valid(uint32_t i) {
    return i % 2u == i / 16u % TT_DSV41_HC_FACE_ROWS / (TT_DSV41_HC_GROUPS * 8u);
}

// hc_fn dots bench job (one core): `passes` times, the dots of `rows` rows (a multiple of
// TT_DSV41_HC_BANK_ROWS, at most TT_DSV41_HC_MAX_ROWS) at rows_addr with the planes at planes_addr, their Dst rows
// (FP32, TT_DSV41_HC_FACE_ROWS a face of 8 rows) to output_addr. The cycles of the whole job go to cycles_addr.
struct TtDsv41HcDotsJob {
    uint32_t nonce;
    uint32_t start;
    uint32_t kind;
    uint32_t rows;
    uint32_t passes;
    uint32_t rows_addr;
    uint32_t planes_addr;
    uint32_t output_addr;
    uint32_t cycles_addr;
};
static_assert(TT_EP32_JOB_HEADER_OK(TtDsv41HcDotsJob));

#define TT_EP32_KIND_DSV41_CAST 34u
static_assert(TT_EP32_KIND_DSV41_CAST == TT_EP32_KIND_DSV41_HC_DOTS + 1u);

// Broadcast bench job: `passes` times, `bytes` from src_addr to dst_addr on every tile of `rect` (NoC `noc`,
// `tiles` of them) as the members' broadcasts go (dsv41_cast: requests of at most `packet` bytes, each acknowledged
// by every tile before the next). The cycles of the whole job go to cycles_addr.
struct TtDsv41CastJob {
    uint32_t nonce;
    uint32_t start;
    uint32_t kind;
    uint32_t noc;
    uint32_t rect;
    uint32_t tiles;
    uint32_t bytes;
    uint32_t packet;
    uint32_t passes;
    uint32_t src_addr;
    uint32_t dst_addr;
    uint32_t cycles_addr;
};
static_assert(TT_EP32_JOB_HEADER_OK(TtDsv41CastJob));

#define TT_EP32_KIND_DSV41_READ 35u
static_assert(TT_EP32_KIND_DSV41_READ == TT_EP32_KIND_DSV41_CAST + 1u);

// DRAM reader job for the broadcast bench: `bytes` from DRAM `addr` at `coord` into dst_addr, one read in flight as a
// member's strips go, again until the word at stop_addr holds the nonce. The reads done go to rounds_addr.
struct TtDsv41ReadJob {
    uint32_t nonce;
    uint32_t start;
    uint32_t kind;
    uint32_t coord;
    uint32_t addr;
    uint32_t bytes;
    uint32_t dst_addr;
    uint32_t stop_addr;
    uint32_t rounds_addr;
};
static_assert(TT_EP32_JOB_HEADER_OK(TtDsv41ReadJob));

#define TT_EP32_KIND_DSV41_HC_ROW_DOTS 36u
static_assert(TT_EP32_KIND_DSV41_HC_ROW_DOTS == TT_EP32_KIND_DSV41_READ + 1u);

// A summer's hc_fn dots on the SFPU (the dots on the members): each of its `rows` rows (1 to
// TT_DSV41_SUMMER_ROWS) of input streams, where the summer holds them (dsv41_sum_streams), against the chip's
// TT_DSV41_HC_K columns of hc_fn's TT_DSV41_MHC_DOTS rows. hc_fn is F32 in TT_DSV41_HC_SLOTS slots at slots_addr, slot
// g TT_DSV41_SITE_CHUNKS + c holding rows 6 g.. 6 g + 5 of chunk c ([6][TT_DSV41_MHC_K], a chunk's values in the
// streams' order). A slot's 6 dots of a chunk are totalled (each row's group packed at scratch_addr) and the chunks'
// totals added in order into each row's dots ([row][TT_DSV41_MHC_DOTS] F32) at output_addr; `passes` times, the cycles
// of the whole job to cycles_addr.
#define TT_DSV41_HC_SLOT_DOTS 6u
#define TT_DSV41_HC_SLOT_BYTES (TT_DSV41_HC_SLOT_DOTS * TT_DSV41_MHC_K * 4u)
#define TT_DSV41_HC_SLOTS (TT_DSV41_MHC_DOTS / TT_DSV41_HC_SLOT_DOTS * TT_DSV41_SITE_CHUNKS)
static_assert(TT_DSV41_HC_K == TT_DSV41_SITE_CHUNKS * TT_DSV41_MHC_K &&
              TT_DSV41_MHC_DOTS % TT_DSV41_HC_SLOT_DOTS == 0u);
// A slot as it is broadcast: its values, then a line whose first word is the slot's sequence nonce, in one
// request. A group of a row's dots as packed: 4 Dst rows of 64 bytes a dot, its total in the first word.
#define TT_DSV41_HC_STAGE_BYTES (TT_DSV41_HC_SLOT_BYTES + 64u)
#define TT_DSV41_HC_CAST_BYTES (TT_DSV41_HC_SLOT_BYTES + 16u)
#define TT_DSV41_HC_GROUP_BYTES ((TT_DSV41_HC_SLOT_DOTS + 1u) * 4u * 64u)
// A row's partials of a chip: its 24 dots, its streams' sum of squares, then pad; the last 16 bytes stage
// its flag to the column owner.
#define TT_DSV41_HC_PARTIAL_WORDS 32u
#define TT_DSV41_HC_PARTIAL_BYTES (TT_DSV41_HC_PARTIAL_WORDS * 4u)
#define TT_DSV41_HC_SQUARES TT_DSV41_MHC_DOTS
#define TT_DSV41_HC_PARTIAL_FLAG (TT_DSV41_HC_PARTIAL_BYTES - 16u)
#define TT_DSV41_HC_PARAMS_BYTES 128u
// A batch of rows on a tile that makes a site's partials for the rows' summers (the prefill image,
// dsv41_hc_dots_fw.cpp): each row's running sums in Dst, 4 Dst rows a group of TT_DSV41_HC_SLOT_DOTS dots and 4 for
// its sum of squares, the batch's packed once to a scratch.
#define TT_DSV41_HC_DOT_BATCH_ROWS 4u
#define TT_DSV41_HC_DOT_SUM_ROWS ((TT_DSV41_MHC_DOTS / TT_DSV41_HC_SLOT_DOTS + 1u) * 4u)
#define TT_DSV41_HC_DOT_SCRATCH_BYTES (TT_DSV41_HC_DOT_BATCH_ROWS * TT_DSV41_HC_DOT_SUM_ROWS * 64u)
// The column rows of a partials piece, 4 KB.
#define TT_DSV41_HC_PIECE_ROWS 32u
static_assert(TT_DSV41_HC_PIECE_ROWS * TT_DSV41_HC_PARTIAL_BYTES <= TT_DSV41_ROW_BYTES);
// The mixes' inputs and outputs on a summer, in its stages once its last slot of a layer is in: the
// TT_DSV41_MHC_MIX_IN blocks in, the TT_DSV41_MHC_DOTS out, then its rows' partials of the 8 places
// ([place][row]), then the flags of its pieces' places ([piece][place]).
#define TT_DSV41_HC_MIX_IN_ADDR TT_DSV41_MOE_HC_STAGES_ADDR
#define TT_DSV41_HC_MIX_OUT_ADDR (TT_DSV41_MOE_HC_STAGES_ADDR + TT_DSV41_HC_STAGE_BYTES)
#define TT_DSV41_HC_MIX_PARTIALS_ADDR (TT_DSV41_HC_MIX_OUT_ADDR + TT_DSV41_MHC_DOTS * 256u)
#define TT_DSV41_HC_MIX_FLAGS_ADDR                                                                                     \
    (TT_DSV41_HC_MIX_PARTIALS_ADDR + TT_DSV41_BLOCK_CHIPS * TT_DSV41_SUMMER_ROWS * TT_DSV41_HC_PARTIAL_BYTES)
static_assert(TT_DSV41_MHC_MIX_IN * 256u <= TT_DSV41_HC_SLOT_BYTES &&
              TT_DSV41_HC_MIX_FLAGS_ADDR + 2u * TT_DSV41_BLOCK_CHIPS * 16u <=
                  TT_DSV41_HC_MIX_OUT_ADDR + TT_DSV41_HC_SLOT_BYTES &&
              sizeof(TtDsv41MhcParams) <= TT_DSV41_HC_PARAMS_BYTES);
// Every norm's epsilon (the config's rms_norm_eps; hc_eps is TT_DSV41_MHC_EPS_BITS) and the values of a row's
// streams, the mHC inverse RMS's mean.
#define TT_DSV41_NORM_EPS 1.0e-20f
#define TT_DSV41_HC_VALUES (TT_DSV41_MHC_STREAMS * TT_DSV41_DIM)
static_assert(TT_DSV41_HC_CAST_BYTES <= TT_NOC_MAX_BULK_BYTES);
static_assert(TT_DSV41_MOE_HIGH_RING_ADDR <= TT_DSV41_MOE_HIGH_RING_END &&
              TT_DSV41_SUMMER_ROWS * TT_DSV41_SITE_CHUNKS * 64u <= TT_DSV41_HC_GROUP_BYTES);
// Run 1 keeps its 5 gate/up strips (with run 0's 6, the 11 a member holds ahead at the rows); the 64-row unit's one
// run 3.
#if !defined(TT_FW_UNIT_ROWS)
static_assert(TT_DSV41_MOE_HIGH_RING_END - TT_DSV41_MOE_HIGH_RING_ADDR >= 5u * TT_DSV41_GATE_UP_STRIP_BYTES);
#else
static_assert(TT_DSV41_MOE_RING_END - TT_DSV41_MOE_RING_ADDR >= 3u * TT_DSV41_GATE_UP_STRIP_BYTES);
#endif
#if TT_DSV41_LOWLAT
// A member's stage of slot `seq`: one of two, or under an unrouted launch (the fast track) one
// of the high ring's, where no strip is read: most of a site's slots are in before its dots begin, so the dots wait
// for no broadcast. The 64-row unit's map has no high ring and keeps the two.
#if defined(TT_FW_UNIT_ROWS)
#define TT_DSV41_HC_UNROUTED_STAGES 2u
#define TT_DSV41_HC_UNROUTED_STAGES_ADDR TT_DSV41_MOE_HC_STAGES_ADDR
#else
#define TT_DSV41_HC_UNROUTED_STAGES                                                                                    \
    ((TT_DSV41_MOE_HIGH_RING_END - TT_DSV41_MOE_HIGH_RING_ADDR) / TT_DSV41_HC_STAGE_BYTES & ~1u)
#define TT_DSV41_HC_UNROUTED_STAGES_ADDR TT_DSV41_MOE_HIGH_RING_ADDR
#endif
static_assert(TT_DSV41_HC_UNROUTED_STAGES >= 2u && TT_DSV41_HC_UNROUTED_STAGES <= TT_DSV41_HC_SLOTS);
constexpr uint32_t dsv41_hc_stages(bool unrouted) {
    return unrouted ? TT_DSV41_HC_UNROUTED_STAGES : 2u;
}
constexpr uint32_t dsv41_hc_member_stage(bool unrouted, uint32_t seq) {
    return unrouted ? TT_DSV41_HC_UNROUTED_STAGES_ADDR + seq % TT_DSV41_HC_UNROUTED_STAGES * TT_DSV41_HC_STAGE_BYTES
                    : TT_DSV41_MOE_HC_STAGES_ADDR + seq % 2u * TT_DSV41_HC_STAGE_BYTES;
}
#endif
// Then a column owner's hc_fn partials, in two buffers by the layer's parity (a layer's next but one
// cannot start before every summer has read this one's): each place's of its column rows ([buffer][place][column
// row]), its own place's flags ([buffer][column row], from the summers), each partials piece's flags
// ([buffer][piece][place], from the landers); then its pieces' AG8 tails.
constexpr uint32_t dsv41_hc_pieces(uint32_t column_rows) {
    return (column_rows + TT_DSV41_HC_PIECE_ROWS - 1u) / TT_DSV41_HC_PIECE_ROWS;
}
#define TT_DSV41_OWNER_HC_PIECES dsv41_hc_pieces(TT_DSV41_COLUMN_ROWS)
#define TT_DSV41_OWNER_HC_PARTIALS_ADDR ((TT_DSV41_OWNER_HC_DONE_ADDR + 16u + 63u) & ~63u)
constexpr uint32_t dsv41_owner_partials(uint32_t buffer, uint32_t place, uint32_t column_row) {
    return TT_DSV41_OWNER_HC_PARTIALS_ADDR +
           ((buffer * TT_DSV41_BLOCK_CHIPS + place) * TT_DSV41_COLUMN_ROWS + column_row) * TT_DSV41_HC_PARTIAL_BYTES;
}
#define TT_DSV41_OWNER_HC_ROW_FLAGS_ADDR dsv41_owner_partials(2u, 0u, 0u)
constexpr uint32_t dsv41_owner_partial_flag(uint32_t buffer, uint32_t column_row) {
    return TT_DSV41_OWNER_HC_ROW_FLAGS_ADDR + (buffer * TT_DSV41_COLUMN_ROWS + column_row) * 16u;
}
#define TT_DSV41_OWNER_HC_PIECE_FLAGS_ADDR dsv41_owner_partial_flag(2u, 0u)
constexpr uint32_t dsv41_owner_piece_flag(uint32_t buffer, uint32_t piece, uint32_t place) {
    return TT_DSV41_OWNER_HC_PIECE_FLAGS_ADDR +
           ((buffer * TT_DSV41_OWNER_HC_PIECES + piece) * TT_DSV41_BLOCK_CHIPS + place) * 16u;
}
#define TT_DSV41_OWNER_HC_TAILS_ADDR dsv41_owner_piece_flag(2u, 0u, 0u)

// A column owner's table: each place's row_bytes of each of its column rows by the layer's parity
// ([buffer][place][column row] from rows), sent to the block's other column owners of its index in pieces of
// piece_rows column rows, each landed piece's flag at piece_flags ([buffer][piece][place], `pieces` a buffer).
struct Dsv41Table {
    uint32_t rows, row_bytes, piece_rows, pieces, piece_flags;
};
constexpr uint32_t dsv41_table_row(const Dsv41Table &t, uint32_t buffer, uint32_t place, uint32_t column_row) {
    return t.rows + ((buffer * TT_DSV41_BLOCK_CHIPS + place) * TT_DSV41_COLUMN_ROWS + column_row) * t.row_bytes;
}
constexpr uint32_t dsv41_table_piece_flag(const Dsv41Table &t, uint32_t buffer, uint32_t piece, uint32_t place) {
    return t.piece_flags + ((buffer * t.pieces + piece) * TT_DSV41_BLOCK_CHIPS + place) * 16u;
}
constexpr uint32_t dsv41_table_pieces(const Dsv41Table &t, uint32_t column_rows) {
    return (column_rows + t.piece_rows - 1u) / t.piece_rows;
}
constexpr uint32_t dsv41_table_piece_rows(const Dsv41Table &t, uint32_t column_rows, uint32_t piece) {
    return column_rows - piece * t.piece_rows < t.piece_rows ? column_rows - piece * t.piece_rows : t.piece_rows;
}
constexpr Dsv41Table dsv41_hc_table{TT_DSV41_OWNER_HC_PARTIALS_ADDR, TT_DSV41_HC_PARTIAL_BYTES, TT_DSV41_HC_PIECE_ROWS,
                                    TT_DSV41_OWNER_HC_PIECES, TT_DSV41_OWNER_HC_PIECE_FLAGS_ADDR};
static_assert(dsv41_table_row(dsv41_hc_table, 1u, 7u, 3u) == dsv41_owner_partials(1u, 7u, 3u) &&
              dsv41_table_piece_flag(dsv41_hc_table, 1u, 1u, 7u) == dsv41_owner_piece_flag(1u, 1u, 7u));

// A summer's rows cross at most one (owner, piece) boundary: its flags' reads fit TT_DSV41_HC_MIX_FLAGS_ADDR's two.
static_assert(TT_DSV41_SUMMER_ROWS <= dsv41_owner_column_rows(2u) &&
              dsv41_owner_column_rows(2u) <= TT_DSV41_HC_PIECE_ROWS);
struct TtDsv41HcRowDotsJob {
    uint32_t nonce;
    uint32_t start;
    uint32_t kind;
    uint32_t rows;
    uint32_t passes;
    uint32_t slots_addr;
    uint32_t scratch_addr;
    uint32_t output_addr;
    uint32_t cycles_addr;
};
static_assert(TT_EP32_JOB_HEADER_OK(TtDsv41HcRowDotsJob));

// The router's partial logits on a hub: place q's TT_DSV41_SLICE columns of the gate rows a block chip
// scores (TT_DSV41_ROUTER_EXPERTS, TP8 over the block), BF16 tiles [K chunk][face][16 k][16 experts], against a
// batch of 1 to TT_DSV41_ROUTER_MAX_PIECES pieces' 8 rows of x (BFP8: exact in one phase). Dst row (piece faces +
// face) 8 + r holds row r of the piece against the face's 16 experts (FP32).
#define TT_DSV41_ROUTER_EXPERTS (TT_DSV41_EXPERTS / TT_DSV41_BLOCK_CHIPS)
#define TT_DSV41_ROUTER_FACES (TT_DSV41_ROUTER_EXPERTS / 16u)
#define TT_DSV41_ROUTER_CHUNKS (TT_DSV41_SLICE / 16u)
#define TT_DSV41_ROUTER_MAX_PIECES 4u
static_assert(TT_DSV41_ROUTER_EXPERTS % 16u == 0u && TT_DSV41_SLICE % 16u == 0u);
static_assert(TT_DSV41_ROUTER_FACES * TT_DSV41_ROUTER_MAX_PIECES * 8u <= 512u, "a job's rows in FP32 Dst");
// A batch's x: one BFP8 section of TT_DSV41_ROUTER_ROWS rows' slices, every row's exponents and then every
// row's values, row 8 p + r being row r of the batch's piece p (its group r / 4's row r % 4): a piece lands with its
// groups' exponents and values apart. The unpacker reads chunk c of row R as datum 16 (TT_DSV41_ROUTER_CHUNKS R + c),
// which indexes both.
#define TT_DSV41_ROUTER_ROWS (8u * TT_DSV41_ROUTER_MAX_PIECES)
#define TT_DSV41_ROUTER_X_EXPONENTS (TT_DSV41_ROUTER_ROWS * TT_DSV41_SLICE_EXPONENTS)
#define TT_DSV41_ROUTER_X_BYTES (TT_DSV41_ROUTER_X_EXPONENTS + TT_DSV41_ROUTER_ROWS * TT_DSV41_SLICE)
static_assert(TT_DSV41_SLICE_EXPONENTS == TT_DSV41_ROUTER_CHUNKS && TT_DSV41_ROUTER_X_EXPONENTS % 16u == 0u &&
                  TT_DSV41_ROUTER_ROWS <= 256u && TT_DSV41_ROUTER_CHUNKS <= 256u,
              "the unpacker's exponent section and 8-bit Z and Y counters");

#define TT_EP32_KIND_DSV41_ROUTER 37u
static_assert(TT_EP32_KIND_DSV41_ROUTER == TT_EP32_KIND_DSV41_HC_ROW_DOTS + 1u);

// Router logits bench job (one core): `passes` times, the partial logits of the first `pieces` pieces of the
// batch's x at x_addr against the gate tiles at weights_addr, to output_addr (TT_DSV41_ROUTER_PIECE_VALUES F32 a
// piece). The cycles of the whole job go to cycles_addr.
struct TtDsv41RouterJob {
    uint32_t nonce;
    uint32_t start;
    uint32_t kind;
    uint32_t pieces;
    uint32_t passes;
    uint32_t weights_addr;
    uint32_t x_addr;
    uint32_t output_addr;
    uint32_t cycles_addr;
};
static_assert(TT_EP32_JOB_HEADER_OK(TtDsv41RouterJob));

#define TT_EP32_KIND_DSV41_ROUTER_SCORE 38u
static_assert(TT_EP32_KIND_DSV41_ROUTER_SCORE == TT_EP32_KIND_DSV41_ROUTER + 1u);

// A piece's values in the router's Dst layout (TtDsv41RouterJob's, one piece): [face][row][16], expert 16 face +
// column. The router's scores (sfpu_router_score) take planes of them: the 8 places' partial logits, the
// rows' scales and the biases (F32, plane k at TT_DSV41_ROUTER_PIECE_VALUES k).
#define TT_DSV41_ROUTER_PIECE_VALUES (TT_DSV41_ROUTER_FACES * 8u * 16u)
#define TT_DSV41_ROUTER_SCORE_INPUTS (TT_DSV41_BLOCK_CHIPS + 2u)

// Router scores bench job (one core): `passes` times, the scores of the TT_DSV41_ROUTER_SCORE_INPUTS planes
// at input_addr, the scores' plane and then the biased scores' to output_addr. The cycles of the whole job and of its
// SFPU work go to cycles_addr.
struct TtDsv41RouterScoreJob {
    uint32_t nonce;
    uint32_t start;
    uint32_t kind;
    uint32_t passes;
    uint32_t input_addr;
    uint32_t output_addr;
    uint32_t cycles_addr;
};
static_assert(TT_EP32_JOB_HEADER_OK(TtDsv41RouterScoreJob));

#define TT_EP32_KIND_DSV41_ROUTER_TOP6 39u
static_assert(TT_EP32_KIND_DSV41_ROUTER_TOP6 == TT_EP32_KIND_DSV41_ROUTER_SCORE + 1u);

// Router top 6 bench job (one core): `passes` times, the top TT_DSV41_TOP_K of a piece's 8 rows' biased
// scores as the router's Dst leaves them, at input_addr [face][row][16] (expert 16 face + column), as keys
// (router_top6_key) to output_addr, rank k of rows 4 h to 4 h + 3 in its block 2 k + h ([4 rows][16], every even
// column the row's key). The cycles of the whole job and of its SFPU work go to cycles_addr.
struct TtDsv41RouterTop6Job {
    uint32_t nonce;
    uint32_t start;
    uint32_t kind;
    uint32_t passes;
    uint32_t input_addr;
    uint32_t output_addr;
    uint32_t cycles_addr;
};
static_assert(TT_EP32_JOB_HEADER_OK(TtDsv41RouterTop6Job));

#define TT_EP32_KIND_DSV41_ROUTER_REDUCE 40u
static_assert(TT_EP32_KIND_DSV41_ROUTER_REDUCE == TT_EP32_KIND_DSV41_ROUTER_TOP6 + 1u);

// The router's tiles in the step: each chip's 13th-column tiles besides its owners (its hubs, then spares),
// tile q routing place q. A tile's TtDsv41RouterTile (TT_DSV41_ROUTER_TILE_ADDR, after a hub's lander area): `layers`
// layers of `pieces` AG8 pieces from place q a layer, each forwarded by the landers (and for this chip's own place by
// its owners): its two groups' exponents and values into its section (TT_DSV41_ROUTER_MAX_PIECES pieces a section,
// TT_DSV41_ROUTER_X_BYTES), then by the layer's parity its rows' sums of squares and its flag (the piece's layer nonce,
// `nonce` plus the layer plus 1). TRISC2 takes each section's partial logits against the tile's weights (place q's
// columns of the chip's experts, TtDsv41RouterJob's layout) once its pieces are in, into the partials
// (TT_DSV41_ROUTER_PIECE_VALUES F32 a piece), stamping each layer (TT_DSV41_ROUTER_STAMPS_ADDR); then `done` shows
// `nonce`. The sections and partials are a layer's: the next layer's pieces come only after every route of this one,
// so after every reducer has pulled its partials. A hub runs it beside its pump; a spare by a
// job of kind TT_EP32_KIND_DSV41_ROUTER_TILE. More than TT_DSV41_ROUTER_LAYER_PIECES pieces fail TT_EP32_ERROR_JOB.
// With TT_DSV41_STEP_HEAD in `step_ends` (its only bit here; another fails TT_EP32_ERROR_JOB) the step's end's x_attn
// pieces follow the layers: TRISC2 relays them out as spans once more before `done`.
// The weights are a layer's, read from DRAM: router layer l routes pass l + 1's rows, so TRISC2 reads the weights of
// that pass's layer slot (dsv41_router_slot of `source`: the launch's slot, with TT_DSV41_ROUTER_SOURCE_STRIDE a slot a
// pass) from the tile's DRAM channel (TT_DSV41_ROUTER_CHANNEL_ADDR, tile q's: q; dsv41_dram_router_addr) once the
// layer before's partials are packed, and waits for them before the layer's first section. A slot past
// TT_DSV41_TABLE_LAYERS, more layers than its cycle's slots under a stride or a channel past the chip's fails
// TT_EP32_ERROR_JOB.
#define TT_EP32_KIND_DSV41_ROUTER_TILE 41u
static_assert(TT_EP32_KIND_DSV41_ROUTER_TILE == TT_EP32_KIND_DSV41_ROUTER_REDUCE + 1u);
#define TT_DSV41_ROUTER_LAYER_PIECES 32u
struct TtDsv41RouterTile {
    uint32_t nonce;
    uint32_t layers;
    uint16_t pieces;
    uint8_t step_ends;
    uint8_t source;
    uint32_t done;
};
static_assert(sizeof(TtDsv41RouterTile) == 16u && __builtin_offsetof(TtDsv41RouterTile, done) == 12u);
#define TT_DSV41_ROUTER_SOURCE_STRIDE 0x80u
struct TtDsv41RouterTileJob {
    uint32_t nonce;
    uint32_t start;
    uint32_t kind;
};
static_assert(TT_EP32_JOB_HEADER_OK(TtDsv41RouterTileJob));
#define TT_DSV41_ROUTER_TILE_ADDR TT_DSV41_HUB_LANDER_END
// Its pieces' flags in the output area's last KB, past its other holders, and below them its sums of squares and
// TRISC2's stamps (out of the image's way).
#define TT_DSV41_ROUTER_FLAGS_ADDR (TT_EP32_OUTPUT_END - 2u * TT_DSV41_ROUTER_LAYER_PIECES * 16u)
constexpr uint32_t dsv41_router_flag(uint32_t parity, uint32_t piece) {
    return TT_DSV41_ROUTER_FLAGS_ADDR + (parity * TT_DSV41_ROUTER_LAYER_PIECES + piece) * 16u;
}
#define TT_DSV41_ROUTER_SQUARES_ADDR                                                                                   \
    (TT_DSV41_ROUTER_FLAGS_ADDR - 2u * TT_DSV41_ROUTER_LAYER_PIECES * TT_DSV41_AG8_ROWS * 4u)
constexpr uint32_t dsv41_router_squares(uint32_t parity, uint32_t piece) {
    return TT_DSV41_ROUTER_SQUARES_ADDR + (parity * TT_DSV41_ROUTER_LAYER_PIECES + piece) * TT_DSV41_AG8_ROWS * 4u;
}
// TRISC2's two wall clocks a layer (as the MoE's profile): when the layer's last section's pieces were in, and when its
// partials were packed.
#define TT_DSV41_ROUTER_STAMPS_ADDR (TT_DSV41_ROUTER_SQUARES_ADDR - TT_DSV41_MOE_PROFILE_PASSES * 8u)
#define TT_DSV41_ROUTER_SECTIONS (TT_DSV41_ROUTER_LAYER_PIECES / TT_DSV41_ROUTER_MAX_PIECES)
constexpr uint32_t dsv41_router_section(uint32_t section) {
    return TT_DSV41_ROUTER_TILE_ADDR + 64u + section * TT_DSV41_ROUTER_X_BYTES;
}
static_assert(TT_DSV41_ROUTER_TILE_ADDR % 64u == 0u && TT_DSV41_ROUTER_X_BYTES % 64u == 0u &&
              TT_DSV41_ROUTER_LAYER_PIECES % TT_DSV41_ROUTER_MAX_PIECES == 0u &&
              dsv41_router_section(TT_DSV41_ROUTER_SECTIONS) <= TT_EP32_PROGRAM_ADDR &&
              TT_DSV41_ROUTER_STAMPS_ADDR % 64u == 0u);

// A row's candidate: one of the chip's TT_DSV41_ROUTER_EXPERTS as its top-6 key (the biased score's bits
// with the low 6 replaced by the expert: 63 - e from +0 up, e below) and its score. A row's candidates as the reducer
// packs them: its TT_DSV41_TOP_K ranks, then zeros to TT_DSV41_ROUTER_CANDIDATE_SLOTS (a Dst row).
struct TtDsv41Candidate {
    uint32_t key;
    float score;
};

// The expert of a router key.
constexpr uint32_t dsv41_router_key_expert(uint32_t key) {
    return key >> 31 ? key & 63u : 63u - (key & 63u);
}

// Whether router key a is above key b as SFPSWAP orders them: sign-magnitude, distinct keys.
constexpr bool dsv41_router_key_above(uint32_t a, uint32_t b) {
    if ((a ^ b) >> 31) {
        return b >> 31;
    }
    return a >> 31 ? (a & 0x7FFFFFFFu) < (b & 0x7FFFFFFFu) : a > b;
}
#define TT_DSV41_ROUTER_CANDIDATE_SLOTS 8u
#define TT_DSV41_ROUTER_CANDIDATE_BYTES (8u * TT_DSV41_ROUTER_CANDIDATE_SLOTS * uint32_t(sizeof(TtDsv41Candidate)))

// A column owner's routing candidates' table, after its hc_fn table: a row's TT_DSV41_ROUTER_CANDIDATE_SLOTS
// candidates as a reducer packs them, this place's from the chip's reducers, each with a flag a router piece's
// TT_DSV41_AG8_ROWS column rows ([buffer][piece], 16 B); then its pieces' AG8 tails.
#define TT_DSV41_CANDIDATE_ROW_BYTES (TT_DSV41_ROUTER_CANDIDATE_BYTES / TT_DSV41_AG8_ROWS)
#define TT_DSV41_CANDIDATE_PIECE_ROWS 64u
static_assert(TT_DSV41_CANDIDATE_PIECE_ROWS * TT_DSV41_CANDIDATE_ROW_BYTES <= TT_DSV41_ROW_BYTES &&
              TT_DSV41_CANDIDATE_PIECE_ROWS % TT_DSV41_AG8_ROWS == 0u &&
              TT_DSV41_COLUMN_ROWS % TT_DSV41_AG8_ROWS == 0u);
#define TT_DSV41_OWNER_CANDIDATE_PIECES                                                                                \
    ((TT_DSV41_COLUMN_ROWS + TT_DSV41_CANDIDATE_PIECE_ROWS - 1u) / TT_DSV41_CANDIDATE_PIECE_ROWS)
#define TT_DSV41_OWNER_CANDIDATES_ADDR                                                                                 \
    ((TT_DSV41_OWNER_HC_TAILS_ADDR + TT_DSV41_OWNER_HC_PIECES * TT_DSV41_AG8_HOPS * TT_DSV41_OWNER_STAGE_BYTES +       \
      63u) &                                                                                                           \
     ~63u)
#define TT_DSV41_OWNER_CANDIDATE_FLAGS_ADDR                                                                            \
    (TT_DSV41_OWNER_CANDIDATES_ADDR + 2u * TT_DSV41_BLOCK_CHIPS * TT_DSV41_COLUMN_ROWS * TT_DSV41_CANDIDATE_ROW_BYTES)
constexpr uint32_t dsv41_owner_candidate_flag(uint32_t buffer, uint32_t piece) {
    return TT_DSV41_OWNER_CANDIDATE_FLAGS_ADDR + (buffer * TT_DSV41_COLUMN_ROWS / TT_DSV41_AG8_ROWS + piece) * 16u;
}
constexpr Dsv41Table dsv41_candidate_table{TT_DSV41_OWNER_CANDIDATES_ADDR, TT_DSV41_CANDIDATE_ROW_BYTES,
                                           TT_DSV41_CANDIDATE_PIECE_ROWS, TT_DSV41_OWNER_CANDIDATE_PIECES,
                                           dsv41_owner_candidate_flag(2u, 0u)};
#define TT_DSV41_OWNER_CANDIDATE_TAILS_ADDR dsv41_table_piece_flag(dsv41_candidate_table, 2u, 0u, 0u)

// A dispatcher's routes: each of its users' top TT_DSV41_TOP_K global experts and their weights for the
// layer last routed. Its users' rows' candidates come to it by the layer's parity, each place's as the reducers here
// and the landers write them ([buffer][place][user], TT_DSV41_CANDIDATE_ROW_BYTES each), with a flag for each 8 users
// ([buffer][place][group]); each place's merge into a user's running top 6 (TtDsv41Ranked) as it comes, and the
// weights once all 8 are in. Three wall clocks a layer (as the MoE's profile): when its users' candidates were all in,
// their routes made, and (its TRISC0, as a column owner) its candidates pieces sent. A user's row
// is dispatched once its route shows the layer (to the route's experts under TT_DSV41_OWNER_PICKS_ROUTE, else the
// experts stay the bench's); the route of pass 0's rows of a launch without a start, which no layer made, is the
// host's, written with the rows. A route's weights are its
// scores normalized, times TT_DSV41_ROUTE_SCALE. A row of a drafter's stage is routed to its route's first
// dsv41_slot_top_k ranks, the weights over those: a rank past them has TT_DSV41_NO_SLOT for its expert and its slot
// and no weight.
struct TtDsv41Route {
    uint32_t expert[TT_DSV41_TOP_K];
    float weight[TT_DSV41_TOP_K];
    uint32_t nonce; // The layer of the rows it routes, stored last.
    // Where the launch's places hold each expert (dsv41_owner_placed): chip * TT_DSV41_CHIP_EXPERTS + team, what a
    // routes launch dispatches by. The experts above stay the release's.
    uint16_t slot[TT_DSV41_TOP_K];
};
static_assert(sizeof(TtDsv41Route) == 64u && __builtin_offsetof(TtDsv41Route, slot) == 52u);
// A candidate of a route being merged: `order` ranks it (its key's high 26 bits as an unsigned order, then the lower
// place, so the lower global expert), with its global expert and score.
struct TtDsv41Ranked {
    uint32_t order;
    uint32_t expert;
    float score;
};
#define TT_DSV41_ROUTE_SCALE 1.5f
#define TT_DSV41_ROUTE_GROUP_USERS 8u
// An owner's routing groups at most, a flag each: 16 users' two of 8, 6 and 12 users' three of 2 and 4, and under a
// bench's wave of 4 rows a chip 16 users' four of 4.
#define TT_DSV41_ROUTE_GROUPS 4u
static_assert(TT_DSV41_OWNER_USERS % TT_DSV41_ROUTE_GROUP_USERS == 0u &&
              TT_DSV41_OWNER_USERS / TT_DSV41_ROUTE_GROUP_USERS <= TT_DSV41_ROUTE_GROUPS);
// The users of an owner of `users`, in waves of `wave_rows` rows a chip, whose candidates come and are flagged
// together, group g its users from g times them: the largest power of two that divides its users and a wave's rows (a
// group is rows of one wave), TT_DSV41_ROUTE_GROUP_USERS at most.
constexpr uint32_t dsv41_route_group_users(uint32_t users, uint32_t wave_rows) {
    const uint32_t both = users | wave_rows, low = both & (0u - both);
    return low < TT_DSV41_ROUTE_GROUP_USERS ? low : TT_DSV41_ROUTE_GROUP_USERS;
}
static_assert(dsv41_route_group_users(2u, 4u) == 2u && dsv41_route_group_users(4u, 8u) == 4u &&
              dsv41_route_group_users(8u, 16u) == 8u && dsv41_route_group_users(16u, 16u) == 8u &&
              dsv41_route_group_users(6u, 12u) == 2u && dsv41_route_group_users(12u, 12u) == 4u &&
              dsv41_route_group_users(16u, 8u) == 8u && dsv41_route_group_users(16u, 4u) == 4u &&
              dsv41_route_group_users(8u, 4u) == 4u);
// Whether an owner routes `users` users in waves of `wave_rows` rows a chip: an even count whose routing groups are
// whole in a candidates piece's rows and have a flag each.
constexpr bool dsv41_owner_routes(uint32_t users, uint32_t wave_rows) {
    return users != 0u && users <= TT_DSV41_OWNER_USERS && users % 2u == 0u &&
           TT_DSV41_CANDIDATE_PIECE_ROWS % dsv41_route_group_users(users, wave_rows) == 0u &&
           users / dsv41_route_group_users(users, wave_rows) <= TT_DSV41_ROUTE_GROUPS;
}
#define TT_DSV41_OWNER_ROUTES_ADDR                                                                                     \
    ((TT_DSV41_OWNER_CANDIDATE_TAILS_ADDR +                                                                            \
      TT_DSV41_OWNER_CANDIDATE_PIECES * TT_DSV41_AG8_HOPS * TT_DSV41_OWNER_STAGE_BYTES + 63u) &                        \
     ~63u)
#define TT_DSV41_OWNER_ROUTE_RUNNING_ADDR                                                                              \
    (TT_DSV41_OWNER_ROUTES_ADDR + TT_DSV41_OWNER_USERS * uint32_t(sizeof(TtDsv41Route)))
#define TT_DSV41_OWNER_ROUTE_CANDIDATES_ADDR                                                                           \
    (TT_DSV41_OWNER_ROUTE_RUNNING_ADDR + TT_DSV41_OWNER_USERS * TT_DSV41_TOP_K * uint32_t(sizeof(TtDsv41Ranked)))
constexpr uint32_t dsv41_route_candidates(uint32_t buffer, uint32_t place, uint32_t user) {
    return TT_DSV41_OWNER_ROUTE_CANDIDATES_ADDR +
           ((buffer * TT_DSV41_BLOCK_CHIPS + place) * TT_DSV41_OWNER_USERS + user) * TT_DSV41_CANDIDATE_ROW_BYTES;
}
constexpr uint32_t dsv41_route_flag(uint32_t buffer, uint32_t place, uint32_t group) {
    return dsv41_route_candidates(2u, 0u, 0u) +
           ((buffer * TT_DSV41_BLOCK_CHIPS + place) * TT_DSV41_ROUTE_GROUPS + group) * 16u;
}
#define TT_DSV41_OWNER_ROUTE_STAMPS_ADDR dsv41_route_flag(2u, 0u, 0u)
static_assert(TT_DSV41_OWNER_ROUTE_CANDIDATES_ADDR % 16u == 0u &&
              TT_DSV41_OWNER_ROUTE_STAMPS_ADDR + TT_DSV41_MOE_PROFILE_PASSES * 16u <= 0x180000u);
// Then the column owner's x_attn: its column rows' BFP8 slices of the attention's input in groups (as
// dsv41_owner_group's), their flags (as dsv41_owner_column_flag's, the second word the row's slice's sum of squares
// of the attention's x) and its pieces' stages.
#define TT_DSV41_OWNER_ATTN_GROUPS_ADDR                                                                                \
    ((TT_DSV41_OWNER_ROUTE_STAMPS_ADDR + TT_DSV41_MOE_PROFILE_PASSES * 16u + 63u) & ~63u)
constexpr uint32_t dsv41_owner_attn_group(uint32_t group) {
    return TT_DSV41_OWNER_ATTN_GROUPS_ADDR + group * TT_DSV41_GROUP_SLICE_BYTES;
}
#define TT_DSV41_OWNER_ATTN_FLAGS_ADDR dsv41_owner_attn_group(TT_DSV41_COLUMN_GROUPS)
constexpr uint32_t dsv41_owner_attn_flag(uint32_t column_row) {
    return TT_DSV41_OWNER_ATTN_FLAGS_ADDR + column_row * TT_EP32_FLAG_STRIDE;
}
#define TT_DSV41_OWNER_ATTN_TAILS_ADDR ((dsv41_owner_attn_flag(TT_DSV41_COLUMN_ROWS) + 63u) & ~63u)
static_assert(TT_EP32_FLAG_STRIDE == 16u && TT_DSV41_OWNER_ATTN_TAILS_ADDR + TT_DSV41_OWNER_AG8_PIECES *
                                                                                 TT_DSV41_AG8_HOPS *
                                                                                 TT_DSV41_OWNER_STAGE_BYTES <=
                                                0x180000u);
// Then the count of the chip's members' windows freed (dsv41_shared_free), cumulative from launch: the
// column owner sends a pass's x_attn only once every member's window is free after the pass's downs, as the q pieces
// of the chip's rows land in its attention members' windows from any place whose q_b jobs have that x_attn.
#define TT_DSV41_OWNER_FREED_ADDR                                                                                      \
    (TT_DSV41_OWNER_ATTN_TAILS_ADDR + TT_DSV41_OWNER_AG8_PIECES * TT_DSV41_AG8_HOPS * TT_DSV41_OWNER_STAGE_BYTES)
static_assert(TT_DSV41_OWNER_FREED_ADDR + 16u <= 0x180000u);
// Then the block's rows the chip's summers are through, cumulative from launch (dsv41_sum_pulls_count; a layer of
// one pair counts none): in a layer of more pairs than one a pair's x_attn pieces take the router tiles' slots of the
// pair before (dsv41_attn_slot), so the column owner sends them only once the count shows the layer's rows through
// that pair (dsv41_pairs_rows). And the 16 B the owner writes such a piece's flag from (dsv41_attn_flag_nonce).
#define TT_DSV41_OWNER_ATTN_CREDIT_ADDR (TT_DSV41_OWNER_FREED_ADDR + 16u)
#define TT_DSV41_OWNER_ATTN_FLAG_ADDR (TT_DSV41_OWNER_ATTN_CREDIT_ADDR + 16u)
// Then the owner's picks, as the host writes them: a word, the layers its table holds (0: the synthetic balanced
// routes; at most TT_DSV41_OWNER_PICK_LAYERS), then its users' experts of layer l % that, global and below the job's
// `experts`, in rank order, 16 bits each. Or the word TT_DSV41_OWNER_PICKS_ROUTE and no table: each user's experts
// are its route's (TtDsv41Route), the serving path; the other two are the benches'. Only a launch with a start takes
// it (dsv41_owner_picks_run): without one pass 0's route is the host's, a bench's. Another word fails
// TT_EP32_ERROR_JOB, and so does a draft launch's 0: the synthetic rule names the backbone's slots, of which a stage
// holds a chip's first (dsv41_draft_expert_slot).
#define TT_DSV41_OWNER_PICK_LAYERS 40u
#define TT_DSV41_OWNER_PICKS_ROUTE 0xFFFFFFFFu
#if TT_DSV41_LOWLAT
// The fast track's word: no row goes to an expert. The owners route their rows and
// send their counts, all zero, and dispatch none; the summers add the shared expert's y alone (TtDsv41MoeJob
// unrouted), a draft launch's stages' rows too.
#define TT_DSV41_OWNER_PICKS_NONE 0xFFFFFFFEu
// The farm's bit of a table's or the synthetic picks' word: the owner's
// rows go to no team; each goes once to every farm chip (TT_DSV41_FARM_CHIPS_MASK) with its experts and weights, and
// no count is sent. As under TT_DSV41_OWNER_PICKS_NONE no line is dealt.
#define TT_DSV41_OWNER_PICKS_FARM 0x40000000u
// The pairs' bit of a farm's word (TT_DSV41_UNROUTED_PAIRS): the owner's users are pairs.
#define TT_DSV41_OWNER_PICKS_PAIRS 0x20000000u
// The routes' bit of a farm's word, with no table: each user's experts are its route's (TtDsv41Route's experts, the
// release's), as its weights are under any farm's word. Only a launch with a start takes it, as
// TT_DSV41_OWNER_PICKS_ROUTE.
#define TT_DSV41_OWNER_PICKS_FARM_ROUTES 0x10000000u
constexpr bool dsv41_owner_picks_farm(uint32_t picks) {
    return picks < TT_DSV41_OWNER_PICKS_NONE && (picks & TT_DSV41_OWNER_PICKS_FARM);
}
constexpr bool dsv41_owner_picks_pairs(uint32_t picks) {
    return dsv41_owner_picks_farm(picks) && (picks & TT_DSV41_OWNER_PICKS_PAIRS);
}
// The heads' bit of a farm's word (TT_DSV41_UNROUTED_HEADS): every chip of the owner's block holds every block user's
// ring windows, and writes them (dsv41_rings_heads_run).
#define TT_DSV41_OWNER_PICKS_HEADS 0x08000000u
constexpr bool dsv41_owner_picks_farm_routes(uint32_t picks) {
    return dsv41_owner_picks_farm(picks) && (picks & TT_DSV41_OWNER_PICKS_FARM_ROUTES);
}
constexpr bool dsv41_owner_picks_heads(uint32_t picks) {
    return dsv41_owner_picks_farm(picks) && (picks & TT_DSV41_OWNER_PICKS_HEADS);
}
constexpr uint32_t dsv41_owner_picks_layers(uint32_t picks) {
    constexpr uint32_t bits = TT_DSV41_OWNER_PICKS_FARM | TT_DSV41_OWNER_PICKS_PAIRS |
                              TT_DSV41_OWNER_PICKS_FARM_ROUTES | TT_DSV41_OWNER_PICKS_HEADS;
    return dsv41_owner_picks_farm(picks) ? picks & ~bits : picks;
}
// The farm's expert of a row's rank k under its route of `top_k` experts (`expert_of`, by rank): the route's, and for
// a rank past them, whose weight is zero, the next of the lowest experts the route does not name. A row's
// TT_DSV41_TOP_K experts are apart, as its tiles' units and its summers' terms take them.
template<typename ExpertOf> constexpr uint32_t dsv41_farm_route_expert(ExpertOf expert_of, uint32_t top_k, uint32_t k) {
    if (k < top_k) {
        return expert_of(k);
    }
    const auto named = [&](uint32_t e) {
        bool is = false;
        for (uint32_t rank = 0; rank < top_k; ++rank) {
            is = is || expert_of(rank) == e;
        }
        return is;
    };
    uint32_t e = 0;
    for (uint32_t left = k - top_k + 1u; left; ++e) {
        left -= named(e) ? 0u : 1u;
    }
    return e - 1u;
}
constexpr bool dsv41_farm_route_expert_fills() {
    constexpr uint32_t route[3] = {0u, 2u, 5u};
    const auto of = [&](uint32_t rank) { return route[rank]; };
    return dsv41_farm_route_expert(of, 3u, 2u) == 5u && dsv41_farm_route_expert(of, 3u, 3u) == 1u &&
           dsv41_farm_route_expert(of, 3u, 4u) == 3u && dsv41_farm_route_expert(of, 3u, 5u) == 4u;
}
static_assert(dsv41_farm_route_expert_fills());
// A member's job's unrouted bits (TtDsv41MoeJob). The levers go with the first alone: an unrouted launch's members
// read no strip, so the ring's run 0 is theirs to read a dense job's weight sections into, ahead of its inputs: the
// shared expert's gate/up and down jobs', a wo_a or wo_b part's. (The other jobs of two buffers, kv's and the
// compressor's, read so fail the first index layer's scans, for a reason not yet known: nothing waits on them.)
// And no line is dealt, so a team's lines' first words are free for flags: a wo_a cast team's x goes by section,
// its first TT_DSV41_PART_SECTIONS part members each reading and casting one, under a flag each
// (dsv41_part_section_flag), where one caster reads the four in turn.
#define TT_DSV41_UNROUTED 1u
#define TT_DSV41_UNROUTED_FFN_AHEAD 2u
#define TT_DSV41_UNROUTED_X_CASTERS 4u
#define TT_DSV41_UNROUTED_PARTS_AHEAD 8u
// The farm's bit: the block's summers take a pass's 6 ranks, the farm's rings' sums, as a routed launch's.
#define TT_DSV41_UNROUTED_FARM 16u
// The pairs' bit, with the farm's: a user of TT_DSV41_PAIR_ROWS rows is a pair of a
// chip's users in turn, a run (TtDsv41RowEntry run_rows): the even one of its block's users (slot A: the anchor and
// drafts 1 to 3) and the one after it (slot B: drafts 4 to 7, at the positions after A's). The accept runs once over
// the pair's rows, their tokens the two lines' (dsv41_pair_token), and B follows it: the same commit at its own
// position. A draft step runs a turn a draft, turn t on the pair's row t (dsv41_turn_row), and B's rows of the block
// start on the noise token as A's rows past its anchor do.
#define TT_DSV41_UNROUTED_PAIRS 32u
#define TT_DSV41_PAIR_ROWS 8u
// Attention by heads: every chip attends every block row over its own
// group's heads (dsv41_heads_shape), so a row's q and o stay on the chip that makes and takes them, and every chip
// holds every block user's windows and main KV: 8 copies.
#define TT_DSV41_UNROUTED_HEADS 64u
// The farm's deal by size, with the farm's bit (TtDsv41FarmTileJob by_size): no member reads it.
#define TT_DSV41_UNROUTED_DEAL_SIZE 128u
constexpr bool dsv41_unrouted_runs(uint32_t unrouted) {
    constexpr uint32_t levers = TT_DSV41_UNROUTED_FFN_AHEAD | TT_DSV41_UNROUTED_X_CASTERS |
                                TT_DSV41_UNROUTED_PARTS_AHEAD | TT_DSV41_UNROUTED_FARM | TT_DSV41_UNROUTED_PAIRS |
                                TT_DSV41_UNROUTED_HEADS | TT_DSV41_UNROUTED_DEAL_SIZE;
    constexpr uint32_t farms = TT_DSV41_UNROUTED_PAIRS | TT_DSV41_UNROUTED_DEAL_SIZE;
    return unrouted == 0u || ((unrouted & TT_DSV41_UNROUTED) && (unrouted & ~(TT_DSV41_UNROUTED | levers)) == 0u &&
                              (!(unrouted & farms) || (unrouted & TT_DSV41_UNROUTED_FARM)));
}
#endif
constexpr bool dsv41_owner_picks_run(uint32_t picks, uint32_t step_ends) {
#if TT_DSV41_LOWLAT
    if (picks == TT_DSV41_OWNER_PICKS_NONE) {
        return true;
    }
    if (dsv41_owner_picks_farm_routes(picks)) {
        return dsv41_owner_picks_layers(picks) == 0u && (step_ends & TT_DSV41_STEP_START) != 0u;
    }
    if (dsv41_owner_picks_layers(picks) == 0u && (step_ends & TT_DSV41_STEP_DRAFT)) {
#else
    if (picks == 0u && (step_ends & TT_DSV41_STEP_DRAFT)) {
#endif
        return false;
    }
    return picks == TT_DSV41_OWNER_PICKS_ROUTE ? (step_ends & TT_DSV41_STEP_START) != 0u
#if TT_DSV41_LOWLAT
                                               : dsv41_owner_picks_layers(picks) <= TT_DSV41_OWNER_PICK_LAYERS;
#else
                                               : picks <= TT_DSV41_OWNER_PICK_LAYERS;
#endif
}
#if TT_DSV41_LOWLAT
// The chips a launch's owners count and send their counts to: the Galaxy's, or under TT_DSV41_OWNER_PICKS_NONE one
// block's alone (its chips numbered by their places).
constexpr bool dsv41_owner_chips_run(uint32_t chips, uint32_t picks) {
    return chips == TT_EP32_CHIPS ||
           (chips == TT_DSV41_BLOCK_CHIPS && (picks == TT_DSV41_OWNER_PICKS_NONE || dsv41_owner_picks_farm(picks)));
}
#endif
#define TT_DSV41_OWNER_PICKS_ADDR ((TT_DSV41_OWNER_ATTN_FLAG_ADDR + 16u + 63u) & ~63u)
constexpr uint32_t dsv41_owner_pick(uint32_t layer, uint32_t user, uint32_t rank) {
    return TT_DSV41_OWNER_PICKS_ADDR + 16u + ((layer * TT_DSV41_OWNER_USERS + user) * TT_DSV41_TOP_K + rank) * 2u;
}
static_assert(dsv41_owner_pick(TT_DSV41_OWNER_PICK_LAYERS, 0u, 0u) <= 0x180000u);
#if TT_DSV41_LOWLAT
// The broadcaster's credits of an unrouted launch's summers, a word a stage of the members' (dsv41_hc_stages): past
// the picks table, so the two stages' words and the lines after them stay where a routed launch has them.
#define TT_DSV41_OWNER_HC_UNROUTED_CREDITS_ADDR ((dsv41_owner_pick(TT_DSV41_OWNER_PICK_LAYERS, 0u, 0u) + 63u) & ~63u)
constexpr uint32_t dsv41_owner_hc_credits(bool unrouted) {
    return unrouted ? TT_DSV41_OWNER_HC_UNROUTED_CREDITS_ADDR : TT_DSV41_OWNER_HC_CREDITS_ADDR;
}
static_assert(TT_DSV41_OWNER_HC_UNROUTED_CREDITS_ADDR + TT_DSV41_HC_UNROUTED_STAGES * 4u <= 0x120000u,
              "the Engram owner's lines follow (TT_DSV41_ENGRAM_OWNER_ADDR)");
#endif
// Under TT_DSV41_OWNER_PICKS_ROUTE the table's area holds the experts' places instead (a routes launch has no picks):
// which slot (chip * TT_DSV41_CHIP_EXPERTS + team) holds a release expert's strips, a layer slot at a time. The
// picks' second word is the entries a layer slot (0: every expert in its own slot; TT_DSV41_PLACED_ENTRIES at most),
// its last two the first 8 bytes of the places' id, for a hang's report; then each layer slot's entries in the order
// of their experts, the unused ones TT_DSV41_PLACED_NONE. An expert without an entry is in its own slot. The router,
// its keys and a route's experts stay in the release's indices, so a tie breaks the same under any places.
struct TtDsv41Placed {
    uint16_t expert;
    uint16_t slot;
};
#define TT_DSV41_PLACED_NONE 0xFFFFu
#define TT_DSV41_OWNER_PLACED_LAYERS 40u
#define TT_DSV41_PLACED_ENTRIES                                                                                        \
    (TT_DSV41_OWNER_PICK_LAYERS * TT_DSV41_OWNER_USERS * TT_DSV41_TOP_K * 2u /                                         \
     (TT_DSV41_OWNER_PLACED_LAYERS * uint32_t(sizeof(TtDsv41Placed))))
constexpr uint32_t dsv41_owner_placed(uint32_t slot, uint32_t entries) {
    return TT_DSV41_OWNER_PICKS_ADDR + 16u + slot * entries * uint32_t(sizeof(TtDsv41Placed));
}
static_assert(sizeof(TtDsv41Placed) == 4u && TT_DSV41_PLACED_ENTRIES == 48u &&
                  dsv41_owner_placed(TT_DSV41_OWNER_PLACED_LAYERS, TT_DSV41_PLACED_ENTRIES) <=
                      dsv41_owner_pick(TT_DSV41_OWNER_PICK_LAYERS, 0u, 0u) &&
                  TT_DSV41_EXPERTS < TT_DSV41_PLACED_NONE,
              "the places inside the picks' table");

// A router tile's section-done words, after its TtDsv41RouterTile: TRISC2 stores a section's layer nonce there once
// its partials are packed.
#define TT_DSV41_ROUTER_DONE_BYTES (TT_DSV41_ROUTER_SECTIONS * 4u)
constexpr uint32_t dsv41_router_done(uint32_t section) {
    return TT_DSV41_ROUTER_TILE_ADDR + 16u + section * 4u;
}
static_assert(TT_DSV41_ROUTER_DONE_BYTES == 32u &&
              dsv41_router_done(TT_DSV41_ROUTER_SECTIONS) <= TT_DSV41_ROUTER_TILE_ADDR + 64u);

// The router's reducers: 8 members a chip, the one of reduce_index k (not TT_DSV41_NO_REDUCER) reducing
// pieces k, k + 8, ... of each router layer (a layer's pieces: the job's users) in the window before the next rows,
// once the member's gather has sent the layer's downs: each router tile's (router_coord) done words, partials and
// squares pulled, the scales, then the scores, top 6 and candidates (TtDsv41RouterReduceJob's). Its L1 after the
// image: the biases' plane (TT_DSV41_ROUTER_PIECE_VALUES F32, [face][row][16]: its place's experts' of the layer
// tables' router_bias row of the pass a router layer routes, read at the layer's start, a face's 16 over its rows),
// the router tiles' done words as pulled,
// each piece's candidates by layer parity (each written on to its column owner's table), the stage of their
// flag, and two wall clocks a layer (as the MoE's profile): when its last piece's partials were in, and its
// candidates out. The pulled partials, the scales' plane and the squares ([place][8] F32)
// take the member's down outputs.
#define TT_DSV41_NO_REDUCER 0xFFFFFFFFu
#define TT_DSV41_REDUCER_PIECES (TT_DSV41_ROUTER_LAYER_PIECES / TT_DSV41_BLOCK_CHIPS)
#define TT_DSV41_MOE_REDUCE_ADDR TT_DSV41_MEMBER_IMAGE_END
#define TT_DSV41_REDUCE_BIAS_ADDR TT_DSV41_MOE_REDUCE_ADDR
#define TT_DSV41_REDUCE_DONE_ADDR (TT_DSV41_REDUCE_BIAS_ADDR + TT_DSV41_ROUTER_PIECE_VALUES * 4u)
constexpr uint32_t dsv41_reduce_candidates(uint32_t parity, uint32_t j) {
    return TT_DSV41_REDUCE_DONE_ADDR + TT_DSV41_BLOCK_CHIPS * TT_DSV41_ROUTER_DONE_BYTES +
           (parity * TT_DSV41_REDUCER_PIECES + j) * TT_DSV41_ROUTER_CANDIDATE_BYTES;
}
#define TT_DSV41_REDUCE_FLAG_ADDR dsv41_reduce_candidates(2u, 0u)
#define TT_DSV41_REDUCE_STAMPS_ADDR (TT_DSV41_REDUCE_FLAG_ADDR + 16u)
#define TT_DSV41_MOE_REDUCE_END ((TT_DSV41_REDUCE_STAMPS_ADDR + TT_DSV41_MOE_PROFILE_PASSES * 8u + 63u) & ~63u)
// A unit member's positions mailboxes, past the reducer's lines and before the ring's run 0: a round's
// (normal, late) slice of its row's top, then its flag {layer, count, 0, 0} in the mailbox's last line, which the row's
// home collect writes after the slice on one virtual channel.
#define TT_DSV41_POSITIONS_BYTES 768u
#define TT_DSV41_POSITIONS_ADDR TT_DSV41_MOE_REDUCE_END
#define TT_DSV41_POSITIONS_END (TT_DSV41_POSITIONS_ADDR + 2u * TT_DSV41_POSITIONS_BYTES)
// Run 0 is 6 gate/up strips exactly, from the positions (above the image's member end and the reducer's area) to the
// program: the member end moves a strip at a time.
#if !defined(TT_FW_UNIT_ROWS)
static_assert(TT_DSV41_MOE_REDUCE_ADDR == TT_DSV41_MEMBER_IMAGE_END &&
                  TT_DSV41_MEMBER_IMAGE_END <= TT_DSV41_IMAGE_END && TT_DSV41_MOE_RING_ADDR == TT_DSV41_POSITIONS_END &&
                  TT_DSV41_MOE_RING_ADDR + 6u * TT_DSV41_GATE_UP_STRIP_BYTES == TT_DSV41_MOE_RING_END &&
                  TT_DSV41_MOE_RING_END == TT_EP32_PROGRAM_ADDR,
              "a member's L1 from its image's end: the reducer's area, the positions, run 0's 6 strips, the program");
#else
static_assert(
    TT_DSV41_MOE_REDUCE_ADDR == TT_DSV41_MEMBER_IMAGE_END &&
        TT_DSV41_MOE_HIGH_RING_ADDR == TT_DSV41_MOE_HIGH_RING_END &&
        TT_DSV41_MOE_PIECE_TAILS_ADDR + TT_DSV41_MOE_PIECES * TT_DSV41_PIECE_STAGE_BYTES <= TT_DSV41_MEMBER_HIGH_ADDR &&
        TT_DSV41_MOE_PUMP_LINES_ADDR + TT_EP32_PUMP_NEXT * 32u <= TT_DSV41_MOE_TIMELINE_ADDR &&
        TT_DSV41_MOE_GATHER_END <= TT_EP32_PROGRAM_ADDR && TT_DSV41_MOE_GATHER_ADDR % 16u == 0u &&
        TT_DSV41_MOE_HIDDEN_ADDR + TT_DSV41_MOE_MAX_BLOCKS * TT_DSV41_HIDDEN_BLOCK_BYTES <= TT_DSV41_MOE_NC_JOB_ADDR &&
        TT_DSV41_U64_SLOT_TAIL + sizeof(TtDsv41SlotTail) <= TT_DSV41_U64_SLOT_BYTES &&
        TT_DSV41_U64_SLOT_BYTES % 64u == TT_DSV41_SLOT_BYTES % 64u && TT_DSV41_U64_SLOT_TAIL % 64u == 0u &&
        TT_DSV41_ROW_BYTES % 64u == 0u &&
        TT_DSV41_U64_SLOT_TAIL == 2u * TT_DSV41_U64_SLOT_EXPONENTS + TT_DSV41_MOE_SHARE_CHUNKS * TT_MVMUL_TILE_DIM,
    "the 64-row unit's map from its image's end: the reducer's area, the positions, a gatherer's half rows "
    "under the program; the piece tails under the high part, the gather's lines under the timeline, the "
    "hidden layer under the gather's lines, a slot's parts on a parked row's lines");
#endif
// A member's map as the host lays a job's words and reads a unit's areas, by its image's rows a unit: this map's
// (decode's and the 32-row unit's) or the 64-row unit's, whose numbers here are the ones its image's defines have.
struct Dsv41MemberLay {
    uint32_t unit_rows, member_end, slot_bytes, slot_tail, positions, gather, gate, hidden, down;
    uint32_t ring_addr[2], ring_bytes[2];
    constexpr bool operator==(const Dsv41MemberLay &) const = default;
};
constexpr Dsv41MemberLay dsv41_u64_lay() {
    constexpr uint32_t blocks = TT_DSV41_U64_ROWS / TT_EP32_TOKEN_BLOCK,
                       positions = TT_DSV41_U64_MEMBER_END + (TT_DSV41_POSITIONS_ADDR - TT_DSV41_MEMBER_IMAGE_END),
                       ring = TT_DSV41_MOE_HC_END + TT_DSV41_MOE_MAX_DOWNS * blocks * TT_DSV41_TILE_BYTES;
    return {TT_DSV41_U64_ROWS,
            TT_DSV41_U64_MEMBER_END,
            TT_DSV41_U64_SLOT_BYTES,
            TT_DSV41_U64_SLOT_TAIL,
            positions,
            positions + 2u * TT_DSV41_POSITIONS_BYTES,
            TT_DSV41_MOE_TOKENS_ADDR + blocks * TT_DSV41_TOKEN_BLOCK_BYTES,
            (TT_DSV41_MOE_ROWS_ADDR + TT_DSV41_U64_ROWS * TT_DSV41_U64_SLOT_BYTES + 63u) & ~63u,
            TT_DSV41_MOE_HC_END,
            {ring, TT_EP32_OUTPUT_END},
            {TT_EP32_OUTPUT_END - ring, 0u}};
}
// This build's map: a firmware image's own, the host's decode's.
constexpr Dsv41MemberLay dsv41_built_lay{
    TT_DSV41_MOE_SLOTS,
    TT_DSV41_MEMBER_IMAGE_END,
    TT_DSV41_MOE_SLOT_BYTES,
    TT_DSV41_MOE_SLOT_TAIL,
    TT_DSV41_POSITIONS_ADDR,
    TT_DSV41_MOE_GATHER_ADDR,
    TT_DSV41_MOE_GATE_ADDR,
    TT_DSV41_MOE_HIDDEN_ADDR,
    TT_DSV41_MOE_DOWN_ADDR,
    {TT_DSV41_MOE_RING_ADDR, TT_DSV41_MOE_HIGH_RING_ADDR},
    {TT_DSV41_MOE_RING_END - TT_DSV41_MOE_RING_ADDR, TT_DSV41_MOE_HIGH_RING_END - TT_DSV41_MOE_HIGH_RING_ADDR}};
#if defined(TT_FW_UNIT_ROWS)
static_assert(dsv41_built_lay == dsv41_u64_lay(), "the 64-row unit's image's map is the one the host lays its jobs by");
#endif
// Where a member of the map `lay` holds this build's map's address `addr`: the dense jobs' scratch lies from the first
// 64 B line of a gatherer's half rows in either, every address outside it is the same.
constexpr uint32_t dsv41_lay_addr(const Dsv41MemberLay &lay, uint32_t addr) {
    return addr >= TT_DSV41_MOE_SHARED_ADDR && addr < TT_DSV41_MOE_SHARED_END
               ? addr - TT_DSV41_MOE_SHARED_ADDR + ((lay.gather + 63u) & ~63u)
               : addr;
}
constexpr uint32_t dsv41_positions(bool late) {
    return TT_DSV41_POSITIONS_ADDR + (late ? TT_DSV41_POSITIONS_BYTES : 0u);
}
constexpr uint32_t dsv41_positions_flag(bool late) {
    return dsv41_positions(late) + TT_DSV41_POSITIONS_BYTES - 16u;
}
#if TT_DSV41_LOWLAT
// By heads a unit's slice takes the two rounds' mailboxes as one, its flag the area's last line.
constexpr uint32_t dsv41_positions_flag_of(bool heads, bool late) {
    return dsv41_positions_flag(heads || late);
}
#endif
#define TT_DSV41_REDUCE_PLANES_ADDR TT_DSV41_MOE_DOWN_ADDR
#define TT_DSV41_REDUCE_SQUARES_ADDR                                                                                   \
    (TT_DSV41_REDUCE_PLANES_ADDR + (TT_DSV41_BLOCK_CHIPS + 1u) * TT_DSV41_ROUTER_PIECE_VALUES * 4u)
static_assert(TT_DSV41_REDUCE_DONE_ADDR % 16u == 0u && TT_DSV41_REDUCE_PLANES_ADDR % 64u == 0u &&
              TT_DSV41_REDUCE_SQUARES_ADDR + TT_DSV41_BLOCK_CHIPS * TT_DSV41_AG8_ROWS * 4u <= TT_DSV41_MOE_DOWN_END);

// Router reducer bench job (one core): `passes` pieces, each one's candidates from its 8 places' partial
// logits: input_addr holds TT_DSV41_ROUTER_SCORE_INPUTS planes of TT_DSV41_ROUTER_PIECE_VALUES F32, the 8 places'
// partials, the scales' plane (the job writes column 0) and the biases'; squares_addr the rows' sums of squares
// ([place][8] F32). The rows' candidates go to candidates_addr ([row][TT_DSV41_ROUTER_CANDIDATE_SLOTS]
// TtDsv41Candidate). The cycles of the whole job go to cycles_addr.
struct TtDsv41RouterReduceJob {
    uint32_t nonce;
    uint32_t start;
    uint32_t kind;
    uint32_t passes;
    uint32_t input_addr;
    uint32_t squares_addr;
    uint32_t candidates_addr;
    uint32_t cycles_addr;
};
static_assert(TT_EP32_JOB_HEADER_OK(TtDsv41RouterReduceJob));

// The shared expert's matmuls: TT_DSV41_SHARED_TILES BFP8 tiles' 64 columns over blocks of 16 rows, K
// the gate/up's (the model's dim) or the down's (the hidden layer) in K chunks of 16: the gate/up's
// TT_DSV41_SHARED_HIDDEN hidden columns' gate and up, or 64 of the down's output columns. A K chunk's SrcA bank is its
// 4 tiles (the gate/up's: gate columns 0-15 and 16-31, then up's). The weights are a strip of those banks and x a
// stream of spans, a span a block's 16 rows of one K chunk ([16][16] BFP8, an exponent a row) K chunk major
// ([chunk][block]); both in sections of the K's dsv41_shared_section_chunks K chunks, the section's exponents first,
// then its datums. Dst holds the 4 tiles' columns of every row in FP32, TT_DSV41_SHARED_TILE_ROWS rows a tile.
#define TT_DSV41_SHARED_HIDDEN 32u
#define TT_DSV41_SHARED_TILES 4u
// A gate/up section is half a place's slice (its x relaid a place at a time), a down's a place's hidden chunks
// (held a place at a time); sections of 8 K chunks, which would divide both, cost 1.3% at 128 rows in their
// switches.
#define TT_DSV41_SHARED_GATE_UP_SECTION_CHUNKS (TT_DSV41_ROUTER_CHUNKS / 2u)
#define TT_DSV41_SHARED_DOWN_SECTION_CHUNKS (TT_DSV41_DOWN_K_TILES / TT_DSV41_BLOCK_CHIPS)
#define TT_DSV41_SHARED_SPAN_BYTES (TT_MVMUL_TILE_DIM * (TT_MVMUL_TILE_DIM + 1u))
#define TT_DSV41_SHARED_TILE_ROWS 128u
#define TT_DSV41_SHARED_CHUNKS (TT_DSV41_SHARED_HIDDEN / TT_MVMUL_TILE_DIM)
#define TT_DSV41_SHARED_MAX_BLOCKS (TT_DSV41_SHARED_TILE_ROWS / TT_MVMUL_TILE_DIM)
// The attention's dense column jobs take the same form: q_a and kv K the model's dim, q_b's K q_a's latent (a
// section a place's 160 columns), wo_a's a group's 8 heads (a section half a head), wo_b's the 8 groups' outputs (a
// section a quarter of a place's 1024). A section of 32 K chunks at 8 blocks would make 256 spans, past the
// unpacker's 8-bit Y dimension.
#define TT_DSV41_Q_LORA 1280u
#define TT_DSV41_HEAD_DIM 512u
#define TT_DSV41_GROUP_HEADS 8u
#define TT_DSV41_O_RANK 1024u
#define TT_DSV41_Q_B_K_TILES (TT_DSV41_Q_LORA / TT_MVMUL_TILE_DIM)
#define TT_DSV41_WO_A_K_TILES (TT_DSV41_GROUP_HEADS * TT_DSV41_HEAD_DIM / TT_MVMUL_TILE_DIM)
#define TT_DSV41_WO_B_K_TILES (TT_DSV41_BLOCK_CHIPS * TT_DSV41_O_RANK / TT_MVMUL_TILE_DIM)
#define TT_DSV41_Q_B_SECTION_CHUNKS (TT_DSV41_Q_B_K_TILES / TT_DSV41_BLOCK_CHIPS)
#define TT_DSV41_WO_A_SECTION_CHUNKS (TT_DSV41_HEAD_DIM / TT_MVMUL_TILE_DIM / 2u)
#define TT_DSV41_WO_B_SECTION_CHUNKS (TT_DSV41_O_RANK / TT_MVMUL_TILE_DIM / 4u)
// Engram's wkv takes it too: K a position's lookups' rows (dsv41_engram.h), a section a lookup's row.
#define TT_DSV41_ENGRAM_K_TILES (TT_DSV41_ENGRAM_K / TT_MVMUL_TILE_DIM)
static_assert(TT_DSV41_ENGRAM_ROW_CHUNKS * TT_MVMUL_TILE_DIM == TT_DSV41_ENGRAM_ROW_VALUES &&
              TT_DSV41_ENGRAM_K_TILES == TT_DSV41_ENGRAM_LOOKUPS * TT_DSV41_ENGRAM_ROW_CHUNKS);
// A place's q_a columns (a q_b section) and kv's.
#define TT_DSV41_Q_A_CHUNKS TT_DSV41_Q_B_SECTION_CHUNKS
#define TT_DSV41_KV_CHUNKS (TT_DSV41_HEAD_DIM / TT_DSV41_BLOCK_CHIPS / TT_MVMUL_TILE_DIM)
static_assert(TT_DSV41_GATE_UP_K_TILES % TT_DSV41_SHARED_GATE_UP_SECTION_CHUNKS == 0u &&
                  TT_DSV41_DOWN_K_TILES % TT_DSV41_SHARED_DOWN_SECTION_CHUNKS == 0u &&
                  TT_DSV41_Q_B_K_TILES % TT_DSV41_Q_B_SECTION_CHUNKS == 0u &&
                  TT_DSV41_WO_A_K_TILES % TT_DSV41_WO_A_SECTION_CHUNKS == 0u &&
                  TT_DSV41_WO_B_K_TILES % TT_DSV41_WO_B_SECTION_CHUNKS == 0u &&
                  TT_DSV41_SHARED_GATE_UP_SECTION_CHUNKS * TT_DSV41_SHARED_MAX_BLOCKS < 256u &&
                  TT_DSV41_SHARED_DOWN_SECTION_CHUNKS * TT_DSV41_SHARED_MAX_BLOCKS < 256u &&
                  TT_DSV41_WO_A_SECTION_CHUNKS * TT_DSV41_SHARED_MAX_BLOCKS < 256u &&
                  TT_DSV41_WO_B_SECTION_CHUNKS * TT_DSV41_SHARED_MAX_BLOCKS < 256u &&
                  TT_DSV41_ENGRAM_ROW_CHUNKS * TT_DSV41_SHARED_MAX_BLOCKS < 256u &&
                  TT_DSV41_SHARED_TILES * TT_DSV41_SHARED_TILE_ROWS <= 512u,
              "K in whole sections, the unpackers' 8-bit W and Y counters, and FP32 Dst");

// K chunks of a section of a column job's K (`k_chunks`); 0 for any other K.
constexpr uint32_t dsv41_shared_section_chunks(uint32_t k_chunks) {
    return k_chunks == TT_DSV41_GATE_UP_K_TILES  ? TT_DSV41_SHARED_GATE_UP_SECTION_CHUNKS
           : k_chunks == TT_DSV41_DOWN_K_TILES   ? TT_DSV41_SHARED_DOWN_SECTION_CHUNKS
           : k_chunks == TT_DSV41_Q_B_K_TILES    ? TT_DSV41_Q_B_SECTION_CHUNKS
           : k_chunks == TT_DSV41_WO_A_K_TILES   ? TT_DSV41_WO_A_SECTION_CHUNKS
           : k_chunks == TT_DSV41_WO_B_K_TILES   ? TT_DSV41_WO_B_SECTION_CHUNKS
           : k_chunks == TT_DSV41_ENGRAM_K_TILES ? TT_DSV41_ENGRAM_ROW_CHUNKS
                                                 : 0u;
}

// Bytes of a weight section of `section` K chunks, and of an x section of `blocks` blocks.
constexpr uint32_t dsv41_shared_w_section_bytes(uint32_t section) {
    return section * TT_DSV41_SHARED_TILES * (TT_MVMUL_BFP8_TILE_EXP_BYTES + TT_MVMUL_BFP8_TILE_DATUM_BYTES);
}
constexpr uint32_t dsv41_shared_x_section_bytes(uint32_t section, uint32_t blocks) {
    return section * blocks * TT_DSV41_SHARED_SPAN_BYTES;
}
// Where row `row`'s 16 values of the section's K chunk `chunk` lie in an x section of `blocks` blocks: their exponent,
// and (in a section of `section` K chunks) their datums.
constexpr uint32_t dsv41_shared_x_exponent(uint32_t blocks, uint32_t chunk, uint32_t row) {
    return (chunk * blocks + row / TT_MVMUL_TILE_DIM) * TT_MVMUL_TILE_DIM + row % TT_MVMUL_TILE_DIM;
}
constexpr uint32_t dsv41_shared_x_datums(uint32_t section, uint32_t blocks, uint32_t chunk, uint32_t row) {
    return (section * blocks + dsv41_shared_x_exponent(blocks, chunk, row)) * TT_MVMUL_TILE_DIM;
}

// A chip's parts in the shared expert of place p, each a member's job (TtDsv41MoeJob::shared_roles): a gate/up
// job a TT_DSV41_SHARED_HIDDEN of place p's hidden columns, a down job a TT_DSV41_SHARED_TILES tiles' columns of place
// p's slice, a holder a place q's spans (TT_DSV41_MOE_HOLDER_SPANS_ADDR, from router tile q's). With block rows past
// TT_DSV41_SHARED_TILE_ROWS each job is two, one a half of the rows (its index: half * jobs + job). The attention's
// take the same form: an attention holder a place q's x_attn spans, a q_a/kv job place p's q_a chunks from
// TT_DSV41_SHARED_TILES j on (j < TT_DSV41_QKV_Q_A_JOBS, the last fewer: its other tiles' columns made and dropped)
// or its kv's (job TT_DSV41_QKV_Q_A_JOBS) or the compressor's (the next TT_DSV41_COMPRESS_JOBS), a q_a caster
// place q's q_a section of its half to the half's q_b jobs, and a q_b job head (index % jobs) /
// TT_DSV41_Q_B_HEAD_JOBS's of chip p's group, its job j's 64 columns (the last its RoPE columns), a wo_a job
// group p's o (here q) into its job's 64 of the group's o_rank columns, and a wo_b job every group's wo_a
// output into its job's 64 of place p's slice. A wo_a or wo_b job is a chain of parts (dsv41_parts: index j
// parts + k, part k the job's K sections from TT_DSV41_PART_SECTIONS k on, every half from its weights): wo_a's two
// heads a part, wo_b's a place's wo_a output. The roles are in chain order, as a member's jobs run; only q_b
// repeats, at most TT_DSV41_MEMBER_Q_B times. Also a repacker a row group of the block (index place * groups +
// group, Dsv41Shape's place_groups) and an attention member a TT_DSV41_ATTEND_ROWS of the chip's own rows (index: the
// first's / TT_DSV41_ATTEND_ROWS). Also a row's other units, a round-0 row's before the attention members
// (index: the row * (TT_DSV41_ROW_UNITS - 1) + unit - 1) and a round-1 row's after (index: from the round's first row).
// Also a scanner (its index the chip's scanner ordinal), on a member with no repack, before the units, whose
// gathers its scores' area meets. Engram's wkv comes after wo_b, a part member's run of column jobs
// (dsv41_wkv_run_first) through its team's K part: its weights lie in a DRAM region of their own
// (dsv41_engram_wkv_dram), none in the layers'.
#define TT_DSV41_SHARED_NONE 0u
#define TT_DSV41_SHARED_ATTN_HOLDER 1u
#define TT_DSV41_SHARED_QKV 2u
#define TT_DSV41_SHARED_CAST 3u
#define TT_DSV41_SHARED_Q_B 4u
#define TT_DSV41_SHARED_REPACK 5u
#define TT_DSV41_SHARED_SCAN 6u
#define TT_DSV41_SHARED_UNIT 7u
#define TT_DSV41_SHARED_ATTEND 8u
#define TT_DSV41_SHARED_LATE_UNIT 9u
#define TT_DSV41_SHARED_WO_A 10u
#define TT_DSV41_SHARED_WO_B 11u
#define TT_DSV41_SHARED_WKV 12u
#define TT_DSV41_SHARED_HOLDER 13u
#define TT_DSV41_SHARED_GATE_UP 14u
#define TT_DSV41_SHARED_DOWN 15u
#define TT_DSV41_SHARED_ROLES 16u
// The chain's front roles: from x_attn's holders to the q pieces out, the repacker with its wave's o, and a scanner,
// whose area takes its team's wave's casts. Each goes by its slot's wave (dsv41_fronts_shape) and comes before every
// other role in a member's jobs, so a member's fronts are done before its first back role's job.
constexpr bool dsv41_front_role(uint32_t role) {
    return role >= TT_DSV41_SHARED_ATTN_HOLDER && role <= TT_DSV41_SHARED_SCAN;
}
static_assert(TT_DSV41_SHARED_ATTN_HOLDER == 1u && TT_DSV41_SHARED_QKV < TT_DSV41_SHARED_SCAN &&
              TT_DSV41_SHARED_CAST < TT_DSV41_SHARED_SCAN && TT_DSV41_SHARED_Q_B < TT_DSV41_SHARED_SCAN &&
              TT_DSV41_SHARED_REPACK < TT_DSV41_SHARED_SCAN && TT_DSV41_SHARED_SCAN < TT_DSV41_SHARED_UNIT &&
              TT_DSV41_SHARED_SCAN < TT_DSV41_SHARED_ATTEND && TT_DSV41_SHARED_SCAN < TT_DSV41_SHARED_WO_A);
// Under the pipelined front, whether a job of role `role` runs in pair `pair` of its layer: a front role's job takes
// its slot's wave once a layer, in the first round of its member's window, but a scanner's, which gives its area up
// a pair as the pair's part casters count it (TT_DSV41_ROUTER_MERGES_ADDR); every other role's takes the pairs in
// turn. A member whose jobs are all the first round's has no later round.
constexpr bool dsv41_fronts_pair_role(uint32_t role, uint32_t pair) {
    return pair == 0u || !dsv41_front_role(role) || role == TT_DSV41_SHARED_SCAN;
}
#define TT_DSV41_ATTEND_ROWS 1u
// A chip's scanners at most: one a member.
#define TT_DSV41_MAX_SCANNERS 160u
// The step takes an attention member's row as its index and its slot 0's areas.
static_assert(TT_DSV41_ATTEND_ROWS == 1u);
#define TT_DSV41_MEMBER_Q_B 2u
#define TT_DSV41_Q_B_HEAD_JOBS (TT_DSV41_HEAD_DIM / (TT_DSV41_SHARED_TILES * TT_MVMUL_TILE_DIM))
#define TT_DSV41_Q_B_JOBS (TT_DSV41_GROUP_HEADS * TT_DSV41_Q_B_HEAD_JOBS)
// The q_b role's jobs a half: q_b's, then the index q jobs (TT_DSV41_SHARED_OUT_INDEX), job c the
// chip's index heads' dim chunk c (the RoPE dims from TT_DSV41_INDEX_Q_JOBS / 2 on), each alone on a caster of the
// half's teams (no unit runs there).
#define TT_DSV41_INDEX_Q_JOBS 8u
#define TT_DSV41_Q_B_ROLE_JOBS (TT_DSV41_Q_B_JOBS + TT_DSV41_INDEX_Q_JOBS)
// Whether q_b role job j of a half rotates its columns: a head's last q_b job, an index job of the RoPE dims.
constexpr bool dsv41_q_b_ropes(uint32_t j) {
    return j < TT_DSV41_Q_B_JOBS ? j % TT_DSV41_Q_B_HEAD_JOBS + 1u == TT_DSV41_Q_B_HEAD_JOBS
                                 : j - TT_DSV41_Q_B_JOBS >= TT_DSV41_INDEX_Q_JOBS / 2u;
}
// Whether q_b role job j holds the RoPE table at the window's start (q_b's RoPE jobs; an index RoPE job's chunk lies
// past its caster's ring, TT_DSV41_CASTER_ROPE_ADDR).
constexpr bool dsv41_q_b_window_table(uint32_t j) {
    return j < TT_DSV41_Q_B_JOBS && dsv41_q_b_ropes(j);
}
// An index RoPE job j's chunk of the RoPE dims (its tile of the RoPE table).
constexpr uint32_t dsv41_index_q_rope_chunk(uint32_t j) {
    return j - TT_DSV41_Q_B_JOBS - TT_DSV41_INDEX_Q_JOBS / 2u;
}
#define TT_DSV41_WO_A_JOBS (TT_DSV41_O_RANK / (TT_DSV41_SHARED_TILES * TT_MVMUL_TILE_DIM))
#define TT_DSV41_WO_B_JOBS (TT_DSV41_SLICE / (TT_DSV41_SHARED_TILES * TT_MVMUL_TILE_DIM))
#define TT_DSV41_PART_SECTIONS 4u
#define TT_DSV41_WO_A_PARTS (TT_DSV41_WO_A_K_TILES / TT_DSV41_WO_A_SECTION_CHUNKS / TT_DSV41_PART_SECTIONS)
#define TT_DSV41_WO_B_PARTS (TT_DSV41_WO_B_K_TILES / TT_DSV41_WO_B_SECTION_CHUNKS / TT_DSV41_PART_SECTIONS)
// A part on a cast team (the block's first teams) gets its x as its team's caster, its member
// TT_DSV41_PART_CASTER, multicasts it; a team's TT_DSV41_PART_TEAM members that gather no half take parts. A wo_b part
// off them gets it from its place's caster.
#define TT_DSV41_PART_TEAM 8u
#define TT_DSV41_PART_CASTER 1u
// wo_b's groups past TT_DSV41_PART_TEAM sit off place k's cast team, and its caster feeds them their x too:
// their own pulls made three readers of router tile k's wo_a output.
#define TT_DSV41_WO_B_FED (TT_DSV41_WO_B_JOBS - TT_DSV41_PART_TEAM)
static_assert(sizeof(TtDsv41MoeJob::wo_b_fed) / sizeof(uint16_t) == TT_DSV41_WO_B_FED);
// The parts that count a half's x used at a caster's router tile.
constexpr uint32_t dsv41_part_readers(uint32_t role) {
    return TT_DSV41_PART_TEAM + (role == TT_DSV41_SHARED_WO_B) * TT_DSV41_WO_B_FED;
}
static_assert(TT_DSV41_WO_B_JOBS == TT_DSV41_SUM_DOWN_JOBS && TT_DSV41_WO_B_PARTS == TT_DSV41_BLOCK_CHIPS &&
              TT_DSV41_WO_A_PARTS * TT_DSV41_PART_SECTIONS * TT_DSV41_WO_A_SECTION_CHUNKS == TT_DSV41_WO_A_K_TILES &&
              TT_DSV41_WO_B_PARTS * TT_DSV41_PART_SECTIONS * TT_DSV41_WO_B_SECTION_CHUNKS == TT_DSV41_WO_B_K_TILES &&
              TT_DSV41_WO_A_SECTION_CHUNKS == TT_DSV41_WO_B_SECTION_CHUNKS &&
              TT_DSV41_WO_A_JOBS == 2u * TT_DSV41_PART_TEAM && TT_DSV41_WO_A_PARTS * 2u == TT_DSV41_BLOCK_CHIPS);
// A role's parts a job, 0 for a role not in parts.
constexpr uint32_t dsv41_parts(uint32_t role) {
    return role == TT_DSV41_SHARED_WO_A ? TT_DSV41_WO_A_PARTS : role == TT_DSV41_SHARED_WO_B ? TT_DSV41_WO_B_PARTS : 0u;
}
// A role's parts a chain.
constexpr uint32_t dsv41_chain_parts(uint32_t role) {
    return role == TT_DSV41_SHARED_WO_B ? TT_DSV41_WO_B_PARTS / TT_DSV41_WO_B_CHAINS : dsv41_parts(role);
}
static_assert(TT_DSV41_WO_B_PARTS % TT_DSV41_WO_B_CHAINS == 0u);
// The chain of a part job `index` of the role.
constexpr uint32_t dsv41_chain_of(uint32_t role, uint32_t index) {
    return index % dsv41_parts(role) / dsv41_chain_parts(role);
}
// Whether a part job `index` of the role ends its chain.
constexpr bool dsv41_chain_end(uint32_t role, uint32_t index) {
    return (index % dsv41_parts(role) + 1u) % dsv41_chain_parts(role) == 0u;
}
// Engram's wkv: a column job's K (a position's lookups' rows) in TT_DSV41_WKV_PARTS parts of
// TT_DSV41_PART_SECTIONS sections, a section a lookup's row, part q on teams 2 q and 2 q + 1, each a side's half of the
// place's TT_DSV41_WKV_JOBS column jobs. A team's TT_DSV41_PART_TEAM part members each take a run of its jobs in one
// job: index run * TT_DSV41_WKV_PARTS + q, run side * TT_DSV41_PART_TEAM + r the r-th member's. A chain's part q hands
// its words to the same run's part q + 1.
#define TT_DSV41_WKV_PARTS (TT_DSV41_ENGRAM_K_TILES / TT_DSV41_WO_B_SECTION_CHUNKS / TT_DSV41_PART_SECTIONS)
#define TT_DSV41_WKV_JOBS 50u
#define TT_DSV41_WKV_SIDES 2u
#define TT_DSV41_WKV_RUNS (TT_DSV41_WKV_SIDES * TT_DSV41_PART_TEAM)
// Whether K part q ends a run's chain: its columns go to the park, and its member's line's next is not Engram's.
constexpr bool dsv41_wkv_last(uint32_t q) {
    return q + 1u == TT_DSV41_WKV_PARTS;
}
// The first column job of run `run`, and its jobs.
constexpr uint32_t dsv41_wkv_run_first(uint32_t run) {
    constexpr uint32_t side_jobs = TT_DSV41_WKV_JOBS / TT_DSV41_WKV_SIDES;
    return run / TT_DSV41_PART_TEAM * side_jobs + run % TT_DSV41_PART_TEAM * side_jobs / TT_DSV41_PART_TEAM;
}
constexpr uint32_t dsv41_wkv_run_jobs(uint32_t run) {
    return (run % TT_DSV41_PART_TEAM + 1u == TT_DSV41_PART_TEAM
                ? (run / TT_DSV41_PART_TEAM + 1u) * (TT_DSV41_WKV_JOBS / TT_DSV41_WKV_SIDES)
                : dsv41_wkv_run_first(run + 1u)) -
           dsv41_wkv_run_first(run);
}
static_assert(TT_DSV41_WKV_PARTS * TT_DSV41_WKV_SIDES == TT_DSV41_CHIP_EXPERTS &&
              TT_DSV41_WKV_JOBS % TT_DSV41_WKV_SIDES == 0u &&
              dsv41_wkv_run_first(TT_DSV41_WKV_RUNS - 1u) + dsv41_wkv_run_jobs(TT_DSV41_WKV_RUNS - 1u) ==
                  TT_DSV41_WKV_JOBS &&
              dsv41_wkv_run_first(TT_DSV41_PART_TEAM) == TT_DSV41_WKV_JOBS / TT_DSV41_WKV_SIDES);
#define TT_DSV41_QKV_Q_A_JOBS ((TT_DSV41_Q_A_CHUNKS + TT_DSV41_SHARED_TILES - 1u) / TT_DSV41_SHARED_TILES)
// A half's compressor column jobs: its kv's, then its gate's, past the kv job.
#define TT_DSV41_COMPRESS_JOBS 2u
#define TT_DSV41_QKV_JOBS (TT_DSV41_QKV_Q_A_JOBS + 1u + TT_DSV41_COMPRESS_JOBS)
constexpr uint32_t dsv41_qkv_compress_job(uint32_t k) {
    return TT_DSV41_QKV_Q_A_JOBS + 1u + k;
}
#define TT_DSV41_SHARED_GATE_UP_JOBS (TT_DSV41_DOWN_K_TILES / TT_DSV41_BLOCK_CHIPS / TT_DSV41_SHARED_CHUNKS)
#define TT_DSV41_SHARED_DOWN_JOBS (TT_DSV41_SLICE / (TT_DSV41_SHARED_TILES * TT_MVMUL_TILE_DIM))
static_assert(TT_DSV41_SHARED_DOWN_JOBS == TT_DSV41_SUM_DOWN_JOBS &&
              TT_DSV41_SHARED_GATE_UP_JOBS * TT_DSV41_SHARED_CHUNKS * TT_DSV41_BLOCK_CHIPS == TT_DSV41_DOWN_K_TILES &&
              TT_DSV41_SHARED_DOWN_JOBS * TT_DSV41_SHARED_TILES * TT_MVMUL_TILE_DIM == TT_DSV41_SLICE &&
              TT_DSV41_KV_CHUNKS == TT_DSV41_SHARED_TILES && TT_DSV41_Q_A_CHUNKS % TT_DSV41_SHARED_CHUNKS == 0u &&
              TT_DSV41_SHARED_TILES % TT_DSV41_SHARED_CHUNKS == 0u);
// The halves of a block of `block_rows` rows (at most TT_DSV41_MAX_BLOCK_ROWS): one, or two of half its rows each. A
// half's rows, half h's first block row, and the half of block row `row`.
#define TT_DSV41_MAX_BLOCK_ROWS (2u * TT_DSV41_SHARED_TILE_ROWS)
constexpr uint32_t dsv41_shared_halves(uint32_t block_rows) {
    return block_rows > TT_DSV41_SHARED_TILE_ROWS ? 2u : 1u;
}
constexpr uint32_t dsv41_shared_half_rows(uint32_t block_rows) {
    return block_rows > TT_DSV41_SHARED_TILE_ROWS ? block_rows / 2u : block_rows;
}
constexpr uint32_t dsv41_half_first(uint32_t block_rows, uint32_t h) {
    return h * dsv41_shared_half_rows(block_rows);
}
constexpr uint32_t dsv41_row_half(uint32_t block_rows, uint32_t row) {
    return row < dsv41_shared_half_rows(block_rows) ? 0u : 1u;
}
// A step's shape, from its rows a chip (its two owners' in turn, owner_rows each), a user's rows and a wave's. The
// block's rows go in waves: a wave is wave_rows rows of every place's chip, a place's rows of a wave (a cell) that
// many consecutive block rows, a wave's cells in place order and the waves in turn, so chip row i is row i % wave_rows
// of wave i / wave_rows. A cell's rows go to repackers TT_DSV41_Q_GROUP_ROWS at a time (an unpacker reaches 64 KB of
// datums from its base): cell_groups groups, a place's place_groups its cells' in wave order, TT_DSV41_MAX_PLACE_GROUPS
// at most (a chip's table of repackers, TT_DSV41_MAX_REPACKS).
// A caller may take a cell's rows for one run of block rows, a user's rows for consecutive rows of one cell, and a
// half for whole cells; it may not take the wave for the chip's rows, a place's rows for one run, or a half for whole
// places. Every helper takes the shape first, then from the outside in (place or cell or half, then row or group).
#define TT_DSV41_Q_GROUP_ROWS 16u
#define TT_DSV41_MAX_PLACE_GROUPS 2u
// The dense chain (the router tiles' spans, the column jobs and their holders and casters, the repackers, the wo path
// and the summers' pulls) takes a layer's block rows a wave at a time, wave w in slot dsv41_wave_slot(w) of its
// buffers, flags and counts: a layer's halves are its waves, a slot each, side by side on their teams, and the wo
// path's parts take the waves in turn. A dense flag holds its wave's nonce (dsv41_wave_nonce).
// A layer of more waves than slots takes them a pair at a time (pairs in time): wave w is slot dsv41_wave_slot(w)
// of pair dsv41_wave_pair(w), and a pair is through the chain before the next one's x_attn is relayed out
// (dsv41_router_tile_main), so a slot is reused inside a layer as it is across layers.
#define TT_DSV41_WAVE_SLOTS 2u
// The slots a launch's chain takes its waves through at most (the slots cap): every slot laid, or where a prefill
// launch states it (TT_DSV41_BENCH_ONE_SLOT of its bench wave, which the prefill image alone reads) one, a chain's
// block rows then waves in time through slot 0's jobs, flags and areas. What
// TT_DSV41_WAVE_SLOTS lays keeps both slots' room in every launch.
#define TT_DSV41_PF_WAVE_SLOTS 1u
#define TT_DSV41_BENCH_ONE_SLOT 0x80u
// With the one-slot bit, the pipelined front: the chain's front roles
// (dsv41_front_role) keep every slot, a pair's front in the slot of its wave as in a launch of every slot, and only
// what follows a pair's o (the back roles, the summers, the shared expert) takes the pairs in turn through slot 0.
// A later pair's front then runs under an earlier pair's round trip to its home.
#define TT_DSV41_BENCH_FRONTS 0x40u
constexpr uint32_t dsv41_slots_cap(uint32_t bench_wave) {
    return bench_wave & TT_DSV41_BENCH_ONE_SLOT ? TT_DSV41_PF_WAVE_SLOTS : TT_DSV41_WAVE_SLOTS;
}
constexpr uint32_t dsv41_fronts_cap(uint32_t bench_wave) {
    return bench_wave & TT_DSV41_BENCH_FRONTS ? TT_DSV41_WAVE_SLOTS : dsv41_slots_cap(bench_wave);
}
#if TT_DSV41_LOWLAT
// With the homes bit, the places that home the block's rows are its first half's alone: the
// block's rows are those places' chips' rows, and the other places' chips hold their columns of them and no row.
#define TT_DSV41_BENCH_HALF_HOMES 0x20u
constexpr uint32_t dsv41_homes_of(uint32_t bench_wave) {
    return bench_wave & TT_DSV41_BENCH_HALF_HOMES ? TT_DSV41_BLOCK_CHIPS / 2u : TT_DSV41_BLOCK_CHIPS;
}
#endif
constexpr uint32_t dsv41_bench_wave_of(uint32_t bench_wave) {
#if TT_DSV41_LOWLAT
    return bench_wave & ~(TT_DSV41_BENCH_ONE_SLOT | TT_DSV41_BENCH_FRONTS | TT_DSV41_BENCH_HALF_HOMES);
#else
    return bench_wave & ~(TT_DSV41_BENCH_ONE_SLOT | TT_DSV41_BENCH_FRONTS);
#endif
}
// The chain's counts are the wave's: `waves` a layer in `slots` slots, `pairs` in turn, a place's repack groups
// (place_groups) a slot's. The shared expert takes a pair's rows in `spans` jobs' rows of span_rows (one, or two of
// half the pair's rows each: dsv41_shared_halves of a pair), a pair at a time behind the chain. The block's `halves`
// of half_rows are what a layer's pieces outside the chain go by (the index pieces, the compress slabs, the head).
// Slots, spans and halves are equal at every shape the step runs (dsv41_step_wave_rows); a bench's wave
// (dsv41_launch_shape) is where they differ.
// The block's rows are its `homes` first places' chips' (chip_rows each): every place's, or a launch's homes
// (dsv41_homes_of). Every place's chip holds its columns of them.
// A chip that attends rows (dsv41_attends) attends attend_rows of them: its attention members', a row each, and their
// units'. A home's chip attends its own rows, row i its chip row i; by heads (dsv41_heads_shape) every place's chip
// attends the block's, row i block row i (dsv41_attend_home).
struct Dsv41Shape {
#if TT_DSV41_LOWLAT
    uint32_t chip_rows, user_rows, wave_rows, homes;
#else
    uint32_t chip_rows, user_rows, wave_rows;
#endif
    uint32_t waves, owner_rows, cell_users, block_rows, halves, half_rows, cell_groups, place_groups;
    uint32_t slots, pairs, spans, span_rows;
#if TT_DSV41_LOWLAT
    uint32_t attend_rows;
#endif
};
// The slots a shape's waves go by: its own, which give the same slot, pair and wave as its cap at every shape that
// runs (its waves are its slots' pairs, dsv41_shape_runs). Decode's images, whose launches have one cap, take it as
// the constant: written as one, a macro, which keeps their bytes what they were with the constant in its place (as a
// function it moves one branch's operands in dsv41_shared_run).
#if defined(TT_FW_DSV41) && !defined(TT_FW_PREFILL)
#define dsv41_wave_slots(s) TT_DSV41_WAVE_SLOTS
#else
constexpr uint32_t dsv41_wave_slots(const Dsv41Shape &s) {
    return s.slots;
}
#endif
constexpr uint32_t dsv41_wave_slot(const Dsv41Shape &s, uint32_t wave) {
    return wave % dsv41_wave_slots(s);
}
constexpr uint32_t dsv41_wave_pair(const Dsv41Shape &s, uint32_t wave) {
    return wave / dsv41_wave_slots(s);
}
constexpr uint32_t dsv41_pair_wave(const Dsv41Shape &s, uint32_t pair, uint32_t slot) {
    return pair * dsv41_wave_slots(s) + slot;
}
#if TT_DSV41_LOWLAT
constexpr Dsv41Shape dsv41_shape_of(uint32_t chip_rows, uint32_t user_rows, uint32_t wave_rows, uint32_t homes) {
    const uint32_t waves = wave_rows ? chip_rows / wave_rows : 0u, block_rows = homes * chip_rows;
#else
constexpr Dsv41Shape dsv41_shape_of(uint32_t chip_rows, uint32_t user_rows, uint32_t wave_rows) {
    const uint32_t waves = wave_rows ? chip_rows / wave_rows : 0u, block_rows = dsv41_block_rows(chip_rows);
#endif
    const uint32_t cell_groups = (wave_rows + TT_DSV41_Q_GROUP_ROWS - 1u) / TT_DSV41_Q_GROUP_ROWS;
    const uint32_t slots = waves < TT_DSV41_WAVE_SLOTS ? waves : TT_DSV41_WAVE_SLOTS;
#if TT_DSV41_LOWLAT
    const uint32_t pair_rows = slots * homes * wave_rows;
#else
    const uint32_t pair_rows = slots * dsv41_block_rows(wave_rows);
#endif
    return {chip_rows,
            user_rows,
            wave_rows,
#if TT_DSV41_LOWLAT
            homes,
#endif
            waves,
            chip_rows / TT_DSV41_CHIP_OWNERS,
            user_rows ? wave_rows / user_rows : 0u,
            block_rows,
            dsv41_shared_halves(block_rows),
            dsv41_shared_half_rows(block_rows),
            cell_groups,
            slots * cell_groups,
            slots,
            slots ? waves / slots : 0u,
            dsv41_shared_halves(pair_rows),
#if TT_DSV41_LOWLAT
            dsv41_shared_half_rows(pair_rows),
            chip_rows};
#else
            dsv41_shared_half_rows(pair_rows)};
#endif
}
// The step's wave: a half's rows of a chip (the chip's rows up to TT_DSV41_WAVE_ROWS, half of them past that).
#define TT_DSV41_WAVE_ROWS 16u
static_assert(TT_DSV41_BLOCK_CHIPS * TT_DSV41_WAVE_ROWS == TT_DSV41_SHARED_TILE_ROWS && TT_DSV41_CHIP_OWNERS == 2u);
constexpr uint32_t dsv41_step_wave_rows(uint32_t chip_rows) {
    return chip_rows <= TT_DSV41_WAVE_ROWS ? chip_rows : chip_rows / 2u;
}
// The step's shape of `chip_rows` rows a chip, user_rows a user as the launch states them, every place a home.
constexpr Dsv41Shape dsv41_shape(uint32_t chip_rows, uint32_t user_rows) {
#if TT_DSV41_LOWLAT
    return dsv41_shape_of(chip_rows, user_rows, dsv41_step_wave_rows(chip_rows), TT_DSV41_BLOCK_CHIPS);
#else
    return dsv41_shape_of(chip_rows, user_rows, dsv41_step_wave_rows(chip_rows));
#endif
}
// A launch's wave, rows a chip: its bench's (bench_wave_rows, 0 for none) or the step's own.
constexpr uint32_t dsv41_launch_wave_rows(uint32_t chip_rows, uint32_t bench_wave_rows) {
    return bench_wave_rows ? bench_wave_rows : dsv41_step_wave_rows(chip_rows);
}
// At the step's own wave a layer is one pair and the chain's slots are the shared expert's halves, at any rows a chip:
// only a bench's wave has them apart.
constexpr bool dsv41_one_pair_of_halves(const Dsv41Shape &s) {
    return s.pairs == 1u && s.slots == s.halves && s.waves == s.halves && s.spans == s.halves &&
           s.span_rows == s.half_rows;
}
static_assert(dsv41_one_pair_of_halves(dsv41_shape(4u, 4u)) && dsv41_one_pair_of_halves(dsv41_shape(8u, 4u)) &&
              dsv41_one_pair_of_halves(dsv41_shape(16u, 4u)) && dsv41_one_pair_of_halves(dsv41_shape(32u, 4u)) &&
              dsv41_one_pair_of_halves(dsv41_shape(12u, 6u)) && dsv41_one_pair_of_halves(dsv41_shape(24u, 6u)));
// A launch's shape: the step's own, or with a bench's wave (bench_wave_rows of the launch's jobs and router tiles,
// which only the step bench's --wave-rows sets; 0 for none) that wave's. The word's homes bit gives its homes
// (dsv41_homes_of), its slot bits nothing here (dsv41_capped_shape).
constexpr Dsv41Shape dsv41_launch_shape(uint32_t chip_rows, uint32_t user_rows, uint32_t bench_wave_rows) {
#if TT_DSV41_LOWLAT
    return dsv41_shape_of(chip_rows, user_rows,
                          dsv41_launch_wave_rows(chip_rows, bench_wave_rows & ~TT_DSV41_BENCH_HALF_HOMES),
                          dsv41_homes_of(bench_wave_rows));
#else
    return dsv41_shape_of(chip_rows, user_rows, dsv41_launch_wave_rows(chip_rows, bench_wave_rows));
#endif
}
// A shape with its chain's slots at most the cap its launch lays (dsv41_slots_cap): the waves, rows and halves as they
// are, the slots and what goes by them (a place's repack groups, the pairs, the shared expert's spans) the cap's.
constexpr Dsv41Shape dsv41_capped_shape(Dsv41Shape s, uint32_t slots_cap) {
    s.slots = s.waves < slots_cap ? s.waves : slots_cap;
#if TT_DSV41_LOWLAT
    const uint32_t pair_rows = s.slots * s.homes * s.wave_rows;
#else
    const uint32_t pair_rows = s.slots * dsv41_block_rows(s.wave_rows);
#endif
    s.place_groups = s.slots * s.cell_groups;
    s.pairs = s.slots ? s.waves / s.slots : 0u;
    s.spans = dsv41_shared_halves(pair_rows);
    s.span_rows = dsv41_shared_half_rows(pair_rows);
    return s;
}
// The shape a launch's front roles go by, of the launch's shape of every slot `launch`: its capped shape, or with the
// pipelined front (TT_DSV41_BENCH_FRONTS) `launch` itself, where a wave is its slot's and a layer one pair. A wave's
// nonce is the same under either.
constexpr Dsv41Shape dsv41_fronts_shape(const Dsv41Shape &launch, uint32_t bench_wave) {
    return dsv41_capped_shape(launch, dsv41_fronts_cap(bench_wave));
}
// The step's shape at the most rows a block takes, its users of the fewest rows.
constexpr Dsv41Shape dsv41_max_shape() {
    return dsv41_shape(TT_DSV41_MAX_BLOCK_ROWS / TT_DSV41_BLOCK_CHIPS, TT_DSV41_MIN_USER_ROWS);
}
#if TT_DSV41_LOWLAT
// A column owner's rows of the block: a chip's two owners hold its columns of half the block's rows each.
constexpr uint32_t dsv41_column_rows(const Dsv41Shape &s) {
    return s.block_rows / TT_DSV41_CHIP_OWNERS;
}
#endif
// A wave's block rows (whole MVMUL blocks) and wave w's first.
constexpr uint32_t dsv41_wave_block_rows(const Dsv41Shape &s) {
#if TT_DSV41_LOWLAT
    return s.homes * s.wave_rows;
#else
    return TT_DSV41_BLOCK_CHIPS * s.wave_rows;
#endif
}
constexpr uint32_t dsv41_wave_first(const Dsv41Shape &s, uint32_t w) {
    return w * dsv41_wave_block_rows(s);
}
// A pair's block rows, the pair of block row `row`, the first block row of the shared expert's span `span` of pair
// `pair`, and that span's first wave: the wave whose nonce the span's flags hold (a span is a slot's wave, or a pair's
// waves together).
constexpr uint32_t dsv41_pair_block_rows(const Dsv41Shape &s) {
    return s.slots * dsv41_wave_block_rows(s);
}
constexpr uint32_t dsv41_row_pair(const Dsv41Shape &s, uint32_t row) {
    return row / dsv41_pair_block_rows(s);
}
constexpr uint32_t dsv41_span_first(const Dsv41Shape &s, uint32_t pair, uint32_t span) {
    return pair * dsv41_pair_block_rows(s) + span * s.span_rows;
}
constexpr uint32_t dsv41_span_wave(const Dsv41Shape &s, uint32_t pair, uint32_t span) {
    return dsv41_pair_wave(s, pair, span * (s.slots / s.spans));
}
// A pair's AG8 pieces, and the block rows of a launch's layers through pair `pair` of its `windows`-th (from 1): what a
// count that each row adds one to a layer has reached once that pair's are in (dsv41_slot_waves of its slots' waves).
constexpr uint32_t dsv41_pair_pieces(const Dsv41Shape &s) {
    return dsv41_pair_block_rows(s) / TT_DSV41_AG8_ROWS;
}
constexpr uint32_t dsv41_pairs_rows(const Dsv41Shape &s, uint32_t windows, uint32_t pair) {
    return (windows - 1u) * s.block_rows + (pair + 1u) * dsv41_pair_block_rows(s);
}
#if TT_DSV41_LOWLAT
// A shape with its attention by heads (TT_DSV41_UNROUTED_HEADS): every place's chip attends every block row.
constexpr Dsv41Shape dsv41_heads_shape(Dsv41Shape s) {
    s.attend_rows = s.block_rows;
    return s;
}
constexpr bool dsv41_shape_by_heads(const Dsv41Shape &s) {
    return s.attend_rows != s.chip_rows;
}
// No launch of the pairs image attends by heads (dsv41_moe_runs refuses a shape that does), so its tiles hold no
// code for it.
constexpr bool dsv41_by_heads(const Dsv41Shape &s) {
#if defined(TT_FW_PAIRS)
    return false;
#else
    return dsv41_shape_by_heads(s);
#endif
}
// By heads a row's selections go to TT_DSV41_HEADS_UNITS units in one round (a unit of a group's heads holds more
// keys), each on a member of its own: a chip's 32 rows' 64 units and 32 attention members. A row's members (its
// attention member and its units) and a chip's rows' unit rounds by shape.
#define TT_DSV41_HEADS_UNITS 2u
constexpr uint32_t dsv41_row_members(const Dsv41Shape &s) {
    return dsv41_by_heads(s) ? 1u + TT_DSV41_HEADS_UNITS : TT_DSV41_ROW_UNITS;
}
constexpr uint32_t dsv41_shape_unit_rounds(const Dsv41Shape &s) {
    return dsv41_by_heads(s) ? 1u : dsv41_unit_rounds(s.attend_rows);
}
// Whether a shape's attention by heads runs: the block's rows one wave, an attention member each on a chip.
constexpr bool dsv41_heads_run(const Dsv41Shape &s) {
    return s.waves == 1u && s.homes > 1u && s.block_rows <= TT_DSV41_MAX_ATTENDS * TT_DSV41_ATTEND_ROWS;
}
#endif
// Whether the step runs a shape: every job that takes one checks this, and the host refuses the others. A user's rows
// the layouts are built on (TT_DSV41_STEP_USER_ROWS), whole waves of whole users in the chip's rows, two owners that
// route theirs (dsv41_owner_routes) in groups that are runs of block rows (dsv41_push_candidates), halves of whole
// waves, the waves whole pairs of the chain's slots (TT_DSV41_WAVE_SLOTS), a half and a wave of whole MVMUL blocks and
// starting a router section, repack groups of whole users and whole words of row exponents (dsv41_part_o_exps_place)
// that the chip's table of repackers holds, and a unit round a wave or of whole pairs. And a power of two of rows a
// chip: 12 and 24, which the owners route, do not run (measured at 4 rows a user: 12 at five times a layer's time, 24
// fail the shared expert's check).
constexpr bool dsv41_shape_runs(const Dsv41Shape &s) {
    return s.user_rows == TT_DSV41_STEP_USER_ROWS && (s.chip_rows & (s.chip_rows - 1u)) == 0u && s.wave_rows != 0u &&
           s.block_rows <= TT_DSV41_MAX_BLOCK_ROWS && s.chip_rows % TT_DSV41_CHIP_OWNERS == 0u &&
           s.chip_rows % s.wave_rows == 0u && s.wave_rows % s.user_rows == 0u &&
           dsv41_owner_routes(s.owner_rows, s.wave_rows) &&
           s.wave_rows % dsv41_route_group_users(s.owner_rows, s.wave_rows) == 0u &&
           s.half_rows % TT_MVMUL_TILE_DIM == 0u && s.waves % s.halves == 0u &&
           (s.halves == 1u || s.half_rows % TT_DSV41_ROUTER_ROWS == 0u) && s.waves == s.slots * s.pairs &&
           s.slots % s.spans == 0u && s.span_rows % TT_MVMUL_TILE_DIM == 0u &&
           (s.waves == 1u || dsv41_wave_block_rows(s) % TT_DSV41_ROUTER_ROWS == 0u) && s.wave_rows % 4u == 0u &&
           (s.cell_groups == 1u || TT_DSV41_Q_GROUP_ROWS % s.user_rows == 0u) &&
           s.place_groups <= TT_DSV41_MAX_PLACE_GROUPS &&
#if TT_DSV41_LOWLAT
           (dsv41_by_heads(s) ? dsv41_heads_run(s)
                              : dsv41_unit_rounds(s.attend_rows) == 1u || dsv41_unit_rounds(s.attend_rows) == s.waves ||
                                    s.pairs % dsv41_unit_rounds(s.attend_rows) == 0u);
#else
           (dsv41_unit_rounds(s.block_rows) == 1u || dsv41_unit_rounds(s.block_rows) == s.waves ||
            s.pairs % dsv41_unit_rounds(s.block_rows) == 0u);
#endif
}
#if TT_DSV41_LOWLAT
// The rows the chip at `place` attends: a home's attend_rows, none on a chip that homes no row; by heads every
// place's.
constexpr uint32_t dsv41_attends(const Dsv41Shape &s, uint32_t place) {
    return dsv41_by_heads(s) || place < s.homes ? s.attend_rows : 0u;
}
// The block's cells, and its waves' cells in turn: cell c is place c % homes's of wave c / homes. A cell's first row
// among its chip's rows, its first block row, and block row `row`'s cell.
#else
// The block's cells, and its waves' cells in turn: cell c is place c % TT_DSV41_BLOCK_CHIPS's of wave c /
// TT_DSV41_BLOCK_CHIPS. A cell's first row among its chip's rows, its first block row, and block row `row`'s cell.
#endif
constexpr uint32_t dsv41_block_cells(const Dsv41Shape &s) {
#if TT_DSV41_LOWLAT
    return s.homes * s.waves;
#else
    return TT_DSV41_BLOCK_CHIPS * s.waves;
#endif
}
#if TT_DSV41_LOWLAT
constexpr uint32_t dsv41_cell_place(const Dsv41Shape &s, uint32_t cell) {
    return cell % s.homes;
#else
constexpr uint32_t dsv41_cell_place(uint32_t cell) {
    return cell % TT_DSV41_BLOCK_CHIPS;
#endif
}
#if TT_DSV41_LOWLAT
constexpr uint32_t dsv41_cell_wave(const Dsv41Shape &s, uint32_t cell) {
    return cell / s.homes;
#else
constexpr uint32_t dsv41_cell_wave(uint32_t cell) {
    return cell / TT_DSV41_BLOCK_CHIPS;
#endif
}
constexpr uint32_t dsv41_cell_chip_row(const Dsv41Shape &s, uint32_t cell) {
#if TT_DSV41_LOWLAT
    return dsv41_cell_wave(s, cell) * s.wave_rows;
#else
    return dsv41_cell_wave(cell) * s.wave_rows;
#endif
}
constexpr uint32_t dsv41_cell_first(const Dsv41Shape &s, uint32_t cell) {
    return cell * s.wave_rows;
}
constexpr uint32_t dsv41_row_cell(const Dsv41Shape &s, uint32_t row) {
    return row / s.wave_rows;
}
// A half's waves, a chip's users in them, its cells, and half h's first cell. The half's users go place by place in a
// compress piece's slabs, a chip's in its order: half h's first user of a chip, and the slab of user u of
// the half's cell c.
constexpr uint32_t dsv41_half_waves(const Dsv41Shape &s) {
    return s.waves >> (s.halves - 1u);
}
constexpr uint32_t dsv41_half_chip_users(const Dsv41Shape &s) {
    return dsv41_half_waves(s) * s.cell_users;
}
constexpr uint32_t dsv41_half_chip_user(const Dsv41Shape &s, uint32_t h) {
    return h * dsv41_half_chip_users(s);
}
constexpr uint32_t dsv41_half_slab(const Dsv41Shape &s, uint32_t c, uint32_t u) {
#if TT_DSV41_LOWLAT
    return (dsv41_cell_place(s, c) * dsv41_half_waves(s) + dsv41_cell_wave(s, c)) * s.cell_users + u;
#else
    return (dsv41_cell_place(c) * dsv41_half_waves(s) + dsv41_cell_wave(c)) * s.cell_users + u;
#endif
}
constexpr uint32_t dsv41_half_cells(const Dsv41Shape &s) {
#if TT_DSV41_LOWLAT
    return s.homes * dsv41_half_waves(s);
#else
    return TT_DSV41_BLOCK_CHIPS * dsv41_half_waves(s);
#endif
}
constexpr uint32_t dsv41_half_cell(const Dsv41Shape &s, uint32_t h) {
    return h * dsv41_half_cells(s);
}
// The block row of row `chip_row` of the chip at `place`, of row `row` of its owner `owner` (its index on the chip),
// and the block user (block row / user_rows) of its user `chip_user`.
constexpr uint32_t dsv41_chip_block_row(const Dsv41Shape &s, uint32_t place, uint32_t chip_row) {
    const uint32_t wave = chip_row / s.wave_rows;
#if TT_DSV41_LOWLAT
    return dsv41_cell_first(s, wave * s.homes + place) + chip_row - wave * s.wave_rows;
#else
    return dsv41_cell_first(s, wave * TT_DSV41_BLOCK_CHIPS + place) + chip_row - wave * s.wave_rows;
#endif
}
constexpr uint32_t dsv41_block_row(const Dsv41Shape &s, uint32_t place, uint32_t owner, uint32_t row) {
    return dsv41_chip_block_row(s, place, owner * s.owner_rows + row);
}
constexpr uint32_t dsv41_chip_block_user(const Dsv41Shape &s, uint32_t place, uint32_t chip_user) {
    return dsv41_chip_block_row(s, place, chip_user * s.user_rows) / s.user_rows;
}
// A row's user among its chip's or its block's, and the users of that many rows: where the step loop takes
// a user from a row, so that a shape whose users are not all of user_rows rows changes it here alone.
constexpr uint32_t dsv41_row_user(const Dsv41Shape &s, uint32_t row) {
    return row / s.user_rows;
}
constexpr uint32_t dsv41_rows_users(const Dsv41Shape &s, uint32_t rows) {
    return rows / s.user_rows;
}
// A block row's home (dsv41_chip_block_row's and dsv41_block_row's inverse): its place, its row among that chip's,
// and its owner there with its row among the owner's. The row is one of the block's (below block_rows).
struct Dsv41RowHome {
    uint32_t place, chip_row, owner, user;
};
constexpr Dsv41RowHome dsv41_chip_row_home(const Dsv41Shape &s, uint32_t place, uint32_t chip_row) {
    const uint32_t owner = chip_row < s.owner_rows ? 0u : 1u;
    return {place, chip_row, owner, chip_row - owner * s.owner_rows};
}
constexpr Dsv41RowHome dsv41_row_home(const Dsv41Shape &s, uint32_t row) {
    const uint32_t cell = dsv41_row_cell(s, row);
#if TT_DSV41_LOWLAT
    return dsv41_chip_row_home(s, dsv41_cell_place(s, cell),
#else
    return dsv41_chip_row_home(s, dsv41_cell_place(cell),
#endif
                               dsv41_cell_chip_row(s, cell) + row - dsv41_cell_first(s, cell));
}
#if TT_DSV41_LOWLAT
// Row `row` of the attention rows of the chip at `place`: its home, and the row there of a home's chip row
// (dsv41_attend_home's inverse).
constexpr Dsv41RowHome dsv41_attend_home(const Dsv41Shape &s, uint32_t place, uint32_t row) {
    return dsv41_by_heads(s) ? dsv41_row_home(s, row) : dsv41_chip_row_home(s, place, row);
}
constexpr uint32_t dsv41_attend_row(const Dsv41Shape &s, uint32_t home, uint32_t chip_row) {
    return dsv41_by_heads(s) ? dsv41_chip_block_row(s, home, chip_row) : chip_row;
}
#endif
// The rows of the chip at `place` among the `rows` block rows from `first` (TT_DSV41_BLOCK_CHIPS of them at most, so
// of one of its cells): their first block row, its row among the chip's, and their count. None for a place that is
// no home.
struct Dsv41PlaceRows {
    uint32_t first, chip_row, rows;
};
constexpr Dsv41PlaceRows dsv41_place_rows(const Dsv41Shape &s, uint32_t place, uint32_t first, uint32_t rows) {
#if TT_DSV41_LOWLAT
    if (place >= s.homes) {
        return {first, 0u, 0u};
    }
    const uint32_t from = dsv41_row_cell(s, first), cell = from + (place - from) % s.homes;
#else
    const uint32_t from = dsv41_row_cell(s, first), cell = from + (place - from) % TT_DSV41_BLOCK_CHIPS;
#endif
    const uint32_t begin = cell == from ? first : dsv41_cell_first(s, cell);
    const uint32_t cell_end = dsv41_cell_first(s, cell + 1u), end = first + rows < cell_end ? first + rows : cell_end;
    return {begin, dsv41_cell_chip_row(s, cell) + begin - dsv41_cell_first(s, cell), begin < end ? end - begin : 0u};
}
// A place's repack groups, g everywhere a place's group, a slot's cell_groups in slot order: a repacker takes its
// slot's wave of each pair in turn. A cell's k-th group's rows; group g's first row among its chip's rows in pair
// `pair` and its rows; chip row `chip_row`'s group and its row in it; cell `cell`'s k-th group; and group g of the
// chip at `place`'s repacker in a chip's table (place-major).
constexpr uint32_t dsv41_cell_group_rows(const Dsv41Shape &s, uint32_t k) {
    const uint32_t left = s.wave_rows - k * TT_DSV41_Q_GROUP_ROWS;
    return left < TT_DSV41_Q_GROUP_ROWS ? left : TT_DSV41_Q_GROUP_ROWS;
}
constexpr uint32_t dsv41_pair_group_first(const Dsv41Shape &s, uint32_t pair, uint32_t g) {
    return dsv41_pair_wave(s, pair, g / s.cell_groups) * s.wave_rows + g % s.cell_groups * TT_DSV41_Q_GROUP_ROWS;
}
// At one pair a layer (every shape the step runs).
constexpr uint32_t dsv41_repack_group_first(const Dsv41Shape &s, uint32_t g) {
    return dsv41_pair_group_first(s, 0u, g);
}
constexpr uint32_t dsv41_repack_group_rows(const Dsv41Shape &s, uint32_t g) {
    return dsv41_cell_group_rows(s, g % s.cell_groups);
}
struct Dsv41GroupRow {
    uint32_t group, row;
};
constexpr Dsv41GroupRow dsv41_row_repack_group(const Dsv41Shape &s, uint32_t chip_row) {
    const uint32_t wave = chip_row / s.wave_rows, at = chip_row - wave * s.wave_rows;
    return {dsv41_wave_slot(s, wave) * s.cell_groups + at / TT_DSV41_Q_GROUP_ROWS, at % TT_DSV41_Q_GROUP_ROWS};
}
// The slot of a place's group g's waves.
constexpr uint32_t dsv41_repack_group_slot(const Dsv41Shape &s, uint32_t g) {
    return g / s.cell_groups;
}
constexpr uint32_t dsv41_cell_repack_group(const Dsv41Shape &s, uint32_t cell, uint32_t k) {
#if TT_DSV41_LOWLAT
    return dsv41_wave_slot(s, dsv41_cell_wave(s, cell)) * s.cell_groups + k;
#else
    return dsv41_wave_slot(s, dsv41_cell_wave(cell)) * s.cell_groups + k;
#endif
}
constexpr uint32_t dsv41_repacker(const Dsv41Shape &s, uint32_t place, uint32_t g) {
    return place * s.place_groups + g;
}
// The waves of wave `wave`'s slot through it since the launch, of the launch's windows of `waves` waves (the shape's,
// as its caller reads them) through its `windows`-th (from 1): a count that each of a slot's waves adds K to has
// reached K times this once that wave's are in.
constexpr uint32_t dsv41_slot_waves(const Dsv41Shape &s, uint32_t waves, uint32_t windows, uint32_t wave) {
    const uint32_t a_layer = (waves + dsv41_wave_slots(s) - 1u - dsv41_wave_slot(s, wave)) / dsv41_wave_slots(s);
    return (windows - 1u) * a_layer + wave / dsv41_wave_slots(s) + 1u;
}
// A block row in a span of the block's rows, a half or a wave: the span, the row in it and the span's rows.
struct Dsv41SpanRow {
    uint32_t span, row, rows;
};
constexpr Dsv41SpanRow dsv41_row_in_half(uint32_t block_rows, uint32_t row) {
    const uint32_t h = dsv41_row_half(block_rows, row);
    return {h, row - dsv41_half_first(block_rows, h), dsv41_shared_half_rows(block_rows)};
}
constexpr Dsv41SpanRow dsv41_row_in_wave(const Dsv41Shape &s, uint32_t row) {
    const uint32_t rows = dsv41_wave_block_rows(s), w = row / rows;
    return {w, row - w * rows, rows};
}
// A block row in the shared expert's span of its pair (dsv41_row_pair): the span among the pair's.
constexpr Dsv41SpanRow dsv41_row_in_span(const Dsv41Shape &s, uint32_t row) {
    const uint32_t at = row % dsv41_pair_block_rows(s), span = at / s.span_rows;
    return {span, at - span * s.span_rows, s.span_rows};
}
// The repack groups of a run of cells, the cells' in turn, and group i of the cells from `first_cell`: its
// repacker, its rows, its first row among the run's and its cell among them. A wave's.
struct Dsv41CellsGroup {
    uint32_t at, rows, first, cell;
};
constexpr Dsv41CellsGroup dsv41_cells_group(const Dsv41Shape &s, uint32_t first_cell, uint32_t i) {
    const uint32_t at = i / s.cell_groups, k = i - at * s.cell_groups, cell = first_cell + at;
    const uint32_t g = dsv41_cell_repack_group(s, cell, k);
#if TT_DSV41_LOWLAT
    return {
        dsv41_repacker(s, dsv41_cell_place(s, cell), g), dsv41_cell_group_rows(s, k),
#else
    return {dsv41_repacker(s, dsv41_cell_place(cell), g), dsv41_cell_group_rows(s, k),
#endif
            at *s.wave_rows + k *TT_DSV41_Q_GROUP_ROWS, at
    };
}
constexpr uint32_t dsv41_wave_groups(const Dsv41Shape &s) {
#if TT_DSV41_LOWLAT
    return s.homes * s.cell_groups;
#else
    return TT_DSV41_BLOCK_CHIPS * s.cell_groups;
#endif
}
constexpr Dsv41CellsGroup dsv41_wave_group(const Dsv41Shape &s, uint32_t w, uint32_t i) {
#if TT_DSV41_LOWLAT
    return dsv41_cells_group(s, w * s.homes, i);
#else
    return dsv41_cells_group(s, w * TT_DSV41_BLOCK_CHIPS, i);
#endif
}
// wo_a's x by MVMUL block. Where a cell's rows of a wave are fewer than a
// repack group's, a wave's o pieces go to its repackers by 16 block rows of the wave and not by place: block b's to
// place b's repacker of the wave's slot, each row in the slot of its place among the block's rows. A group's o
// sections are then whole tiles of a caster's x section laid block by block (dsv41_part_x_exps, dsv41_part_x_datums):
// a run of exponents and a run of datums a group and section, where by place every span of a group is a run of its
// own. The prefill image's groups are whole blocks by place.
constexpr bool dsv41_shape_o_by_block(const Dsv41Shape &s) {
    return s.wave_rows < TT_DSV41_Q_GROUP_ROWS && dsv41_wave_block_rows(s) % TT_DSV41_Q_GROUP_ROWS == 0u;
}
// Under the pairs image every launch's shape is one (a pair is 8 rows a chip; dsv41_moe_runs refuses another), so
// its member's part, which has no room for both, holds no code by place.
constexpr bool dsv41_o_by_block(const Dsv41Shape &s) {
#if defined(TT_FW_PREFILL)
    return false;
#elif defined(TT_FW_PAIRS)
    return true;
#else
    return dsv41_shape_o_by_block(s);
#endif
}
// The repacker (in a chip's table) and the slot there of the o piece of row `chip_row` of the chip at `place`.
struct Dsv41OSlot {
    uint32_t repacker, slot;
};
constexpr Dsv41OSlot dsv41_o_slot(const Dsv41Shape &s, uint32_t place, uint32_t chip_row) {
    const Dsv41GroupRow at = dsv41_row_repack_group(s, chip_row);
    if (!dsv41_o_by_block(s)) {
        return {dsv41_repacker(s, place, at.group), at.row};
    }
    const uint32_t row = dsv41_row_in_wave(s, dsv41_chip_block_row(s, place, chip_row)).row;
    return {dsv41_repacker(s, row / TT_DSV41_Q_GROUP_ROWS, at.group), row % TT_DSV41_Q_GROUP_ROWS};
}
// The o rows of the repacker of job `index` (place-major, dsv41_repacker): by block a place past a wave's blocks
// has none.
constexpr uint32_t dsv41_repack_o_rows(const Dsv41Shape &s, uint32_t index) {
    if (!dsv41_o_by_block(s)) {
        return dsv41_repack_group_rows(s, index % s.place_groups);
    }
    return index / s.place_groups < dsv41_wave_block_rows(s) / TT_DSV41_Q_GROUP_ROWS ? TT_DSV41_Q_GROUP_ROWS : 0u;
}
// A wave's o groups and group i of wave w's (its repacker, its rows and its first row among the wave's): its repack
// groups, or by block its blocks.
constexpr uint32_t dsv41_wave_o_groups(const Dsv41Shape &s) {
    return dsv41_o_by_block(s) ? dsv41_wave_block_rows(s) / TT_DSV41_Q_GROUP_ROWS : dsv41_wave_groups(s);
}
constexpr Dsv41CellsGroup dsv41_wave_o_group(const Dsv41Shape &s, uint32_t w, uint32_t i) {
    if (!dsv41_o_by_block(s)) {
        return dsv41_wave_group(s, w, i);
    }
    return {dsv41_repacker(s, i, dsv41_wave_slot(s, w) * s.cell_groups), TT_DSV41_Q_GROUP_ROWS,
            i * TT_DSV41_Q_GROUP_ROWS, i};
}
// The home of the row whose o piece lies in slot `slot` of the repacker of job `index` (dsv41_o_slot's inverse), at
// one pair a layer.
constexpr Dsv41RowHome dsv41_o_slot_home(const Dsv41Shape &s, uint32_t index, uint32_t slot) {
    const uint32_t g = index % s.place_groups;
    if (!dsv41_o_by_block(s)) {
        return dsv41_chip_row_home(s, index / s.place_groups, dsv41_repack_group_first(s, g) + slot);
    }
    const uint32_t wave = dsv41_pair_wave(s, 0u, g / s.cell_groups);
    return dsv41_row_home(s, dsv41_wave_first(s, wave) + index / s.place_groups * TT_DSV41_Q_GROUP_ROWS + slot);
}
constexpr bool dsv41_o_slots_invert(const Dsv41Shape &s) {
    for (uint32_t index = 0; index < TT_DSV41_BLOCK_CHIPS * s.place_groups; ++index) {
        for (uint32_t slot = 0; slot < dsv41_repack_o_rows(s, index); ++slot) {
            const Dsv41RowHome home = dsv41_o_slot_home(s, index, slot);
            const Dsv41OSlot at = dsv41_o_slot(s, home.place, home.chip_row);
            if (at.repacker != index || at.slot != slot) {
                return false;
            }
        }
    }
    return true;
}
#if !defined(TT_FW_PREFILL) && !defined(TT_FW_PAIRS)
static_assert(dsv41_o_by_block(dsv41_shape(4u, 4u)) && dsv41_o_by_block(dsv41_shape(8u, 4u)) &&
              !dsv41_o_by_block(dsv41_shape(16u, 4u)) && !dsv41_o_by_block(dsv41_shape(32u, 4u)) &&
              dsv41_wave_o_groups(dsv41_shape(4u, 4u)) == 2u && dsv41_wave_o_groups(dsv41_shape(8u, 4u)) == 4u &&
              dsv41_o_slots_invert(dsv41_shape(4u, 4u)) && dsv41_o_slots_invert(dsv41_shape(8u, 4u)) &&
              dsv41_o_slots_invert(dsv41_shape(16u, 4u)) && dsv41_o_slots_invert(dsv41_shape(32u, 4u)));
#endif
// Jobs of a role at shape `s`: the shared expert's each span's (1 or 2; a job takes its span of each pair), the
// chain's each slot's (a job takes its slot's wave of each pair) but the parts' (every wave a job), the repackers' a
// row group of a home's and the attention members' TT_DSV41_ATTEND_ROWS rows of a chip's attend_rows; 0 for no role.
constexpr uint32_t dsv41_shared_role_jobs(uint32_t role, const Dsv41Shape &s) {
#if TT_DSV41_LOWLAT
    const uint32_t spans = s.spans, slots = s.slots, rows = s.attend_rows;
#else
    const uint32_t spans = s.spans, slots = s.slots, block_rows = s.block_rows;
#endif
    return role == TT_DSV41_SHARED_GATE_UP                                       ? spans * TT_DSV41_SHARED_GATE_UP_JOBS
           : role == TT_DSV41_SHARED_DOWN                                        ? spans * TT_DSV41_SHARED_DOWN_JOBS
           : role == TT_DSV41_SHARED_HOLDER                                      ? spans * TT_DSV41_BLOCK_CHIPS
           : role == TT_DSV41_SHARED_ATTN_HOLDER || role == TT_DSV41_SHARED_CAST ? slots * TT_DSV41_BLOCK_CHIPS
           : role == TT_DSV41_SHARED_QKV                                         ? slots * TT_DSV41_QKV_JOBS
           : role == TT_DSV41_SHARED_Q_B                                         ? slots * TT_DSV41_Q_B_ROLE_JOBS
           : role == TT_DSV41_SHARED_WO_A ? TT_DSV41_WO_A_JOBS * TT_DSV41_WO_A_PARTS
           : role == TT_DSV41_SHARED_WO_B ? TT_DSV41_WO_B_JOBS * TT_DSV41_WO_B_PARTS
           : role == TT_DSV41_SHARED_WKV  ? TT_DSV41_WKV_RUNS * TT_DSV41_WKV_PARTS
#if TT_DSV41_LOWLAT
           : role == TT_DSV41_SHARED_REPACK ? s.homes * s.place_groups
#else
           : role == TT_DSV41_SHARED_REPACK ? TT_DSV41_BLOCK_CHIPS * s.place_groups
#endif
           : role == TT_DSV41_SHARED_SCAN ? TT_DSV41_MAX_SCANNERS
#if TT_DSV41_LOWLAT
           : role == TT_DSV41_SHARED_ATTEND ? rows / TT_DSV41_ATTEND_ROWS
           : role == TT_DSV41_SHARED_UNIT   ? rows / dsv41_shape_unit_rounds(s) * (dsv41_row_members(s) - 1u)
           : role == TT_DSV41_SHARED_LATE_UNIT
               ? (dsv41_shape_unit_rounds(s) - 1u) * rows / 2u * (dsv41_row_members(s) - 1u)
               : 0u;
#else
           : role == TT_DSV41_SHARED_ATTEND ? block_rows / TT_DSV41_BLOCK_CHIPS / TT_DSV41_ATTEND_ROWS
           : role == TT_DSV41_SHARED_UNIT
               ? block_rows / TT_DSV41_BLOCK_CHIPS / dsv41_unit_rounds(block_rows) * (TT_DSV41_ROW_UNITS - 1u)
           : role == TT_DSV41_SHARED_LATE_UNIT ? (dsv41_unit_rounds(block_rows) - 1u) * block_rows /
                                                     TT_DSV41_BLOCK_CHIPS / 2u * (TT_DSV41_ROW_UNITS - 1u)
                                               : 0u;
#endif
}
// A role's weight sections a pass and their K: the gate/up's, q_a/kv's (both the model's dim), q_b's (q_a's latent),
// wo_a's (the group's heads), wo_b's (every group's o_rank) or the down's.
constexpr uint32_t dsv41_shared_role_k(uint32_t role) {
    return role == TT_DSV41_SHARED_GATE_UP || role == TT_DSV41_SHARED_QKV ? TT_DSV41_GATE_UP_K_TILES
           : role == TT_DSV41_SHARED_Q_B                                  ? TT_DSV41_Q_B_K_TILES
           : role == TT_DSV41_SHARED_WO_A                                 ? TT_DSV41_WO_A_K_TILES
           : role == TT_DSV41_SHARED_WO_B                                 ? TT_DSV41_WO_B_K_TILES
           : role == TT_DSV41_SHARED_DOWN                                 ? TT_DSV41_DOWN_K_TILES
                                                                          : 0u;
}
// The chunks q_a/kv job j keeps.
constexpr uint32_t dsv41_qkv_chunks(uint32_t j) {
    return j >= TT_DSV41_QKV_Q_A_JOBS ? TT_DSV41_KV_CHUNKS
           : TT_DSV41_Q_A_CHUNKS - j * TT_DSV41_SHARED_TILES < TT_DSV41_SHARED_TILES
               ? TT_DSV41_Q_A_CHUNKS - j * TT_DSV41_SHARED_TILES
               : TT_DSV41_SHARED_TILES;
}
constexpr uint32_t dsv41_shared_role_sections(uint32_t role) {
    const uint32_t k = dsv41_shared_role_k(role);
    return k ? k / dsv41_shared_section_chunks(k) : 0u;
}
// The weight sections a job of the role reads a layer (a part its own).
constexpr uint32_t dsv41_shared_job_sections(uint32_t role) {
    return dsv41_parts(role) ? TT_DSV41_PART_SECTIONS : dsv41_shared_role_sections(role);
}
// A chip's weight bytes of a role a layer, each half's jobs reading their own (a part its own for both).
constexpr uint32_t dsv41_shared_role_bytes(uint32_t role, const Dsv41Shape &s) {
    return dsv41_shared_role_jobs(role, s) * dsv41_shared_job_sections(role) *
           dsv41_shared_w_section_bytes(dsv41_shared_section_chunks(dsv41_shared_role_k(role)));
}

#define TT_EP32_KIND_DSV41_SHARED 42u
static_assert(TT_EP32_KIND_DSV41_SHARED == TT_EP32_KIND_DSV41_ROUTER_TILE + 1u);

// What a column job leaves at output_addr: the Dst words FP32 ([tile][rows][16]); the gate/up's SwiGLU as BFP8 hidden
// chunks; the 4 tiles' columns as BFP8 chunks; or those after RoPE (q_b's RoPE columns: each row's pairs of
// adjacent columns rotated by its cosines and sines at rope_addr, [tile][rows][16] FP32 with each pair's cosine then
// sine). A BFP8 chunk is [rows exponents, then rows x 16 datums], a chunk blocks spans. Or index q pieces
// (the 4 tiles a dim chunk of 4 heads, with RoPE for the RoPE chunks): each row of 16 on its BFP4 grid (as the
// compressor's), a user's rows BFP4 [row][tile] as one run of dsv41_index_piece_bytes (its exponents, then from
// dsv41_index_piece_datums_at its datums), user u's at u pieces. Or the Dst words as BF16 ([tile][rows][16]; wkv's
// keys and value). Or a q_a job's: the tiles' columns times q_norm's weights as BFP8 chunks, then each row's
// sum of squares of the words before the weights (FP32), through the scratch at q_a_addr (dsv41_bench_q_a), where the
// tiles' weights lie ([tile][16] FP32).
#define TT_DSV41_SHARED_OUT_WORDS 0u
#define TT_DSV41_SHARED_OUT_HIDDEN 1u
#define TT_DSV41_SHARED_OUT_COLUMNS 2u
#define TT_DSV41_SHARED_OUT_ROPE 3u
#define TT_DSV41_SHARED_OUT_INDEX 4u
#define TT_DSV41_SHARED_OUT_INDEX_ROPE 5u
#define TT_DSV41_SHARED_OUT_BF16 6u
#define TT_DSV41_SHARED_OUT_Q_A 7u
// An index q piece of a user of `user_rows` rows: an exponent a (row, tile) in the packer's whole 16 B lines (16 B at
// 4 rows, 24 of 32 B at 6), then 8 B of datums each.
constexpr uint32_t dsv41_index_piece_exps(uint32_t user_rows) {
    return user_rows * TT_DSV41_SHARED_TILES;
}
constexpr uint32_t dsv41_index_piece_datums_at(uint32_t user_rows) {
    return (dsv41_index_piece_exps(user_rows) + 15u) & ~15u;
}
constexpr uint32_t dsv41_index_piece_bytes(uint32_t user_rows) {
    return dsv41_index_piece_datums_at(user_rows) + dsv41_index_piece_exps(user_rows) * (TT_MVMUL_TILE_DIM / 2u);
}

// Column job bench (one core): `passes` times, the 4 tiles of `rows` rows (16 to
// TT_DSV41_SHARED_TILE_ROWS, whole blocks) over `k_chunks` K chunks (a K dsv41_shared_section_chunks takes) into Dst,
// then `output` (TT_DSV41_SHARED_OUT_*; the hidden only at the gate/up's K, its rows' scales FP32 at scales_addr).
// Weight section s is at weights_addr +
// (s % weight_slots) section bytes, x section s at x_addr + (s % x_slots), as a ring of either would place them. The
// K runs in `parts` equal parts of whole sections (past one: the Dst words or BF16 only), each from the last's Dst
// words through output_addr, as a chain's members hand them on. The cycles of the whole job go to
// cycles_addr. Index q pieces are of users of `user_rows` rows, whole users in the job's rows.
struct TtDsv41SharedJob {
    uint32_t nonce;
    uint32_t start;
    uint32_t kind;
    uint32_t rows;
    uint32_t k_chunks;
    uint32_t output;
    uint32_t passes;
    uint32_t weights_addr;
    uint32_t weight_slots;
    uint32_t x_addr;
    uint32_t x_slots;
    uint32_t output_addr;
    uint32_t rope_addr;
    uint32_t cycles_addr;
    uint32_t parts;
    uint32_t scales_addr;
    uint32_t q_a_addr;
    uint32_t user_rows;
};
static_assert(TT_EP32_JOB_HEADER_OK(TtDsv41SharedJob));

#define TT_EP32_KIND_DSV41_SPANS 43u
static_assert(TT_EP32_KIND_DSV41_SPANS == TT_EP32_KIND_DSV41_SHARED + 1u);

// x into spans bench job (one core): `passes` times, a place's slice of `rows` rows (a whole number of
// TT_DSV41_ROUTER_ROWS, at most TT_DSV41_SHARED_TILE_ROWS: a gate/up job's rows, so a C1024 block takes a job a half)
// in a router tile's sections at input_addr (TT_DSV41_ROUTER_X_BYTES each) relaid as the gate/up's x sections
// (dsv41_shared_x_section_bytes, a place's two) at output_addr. The cycles of the whole job go to cycles_addr. With
// `trisc` TRISC2 runs it after a router pass, as a router tile does.
struct TtDsv41SpansJob {
    uint32_t nonce;
    uint32_t start;
    uint32_t kind;
    uint32_t rows;
    uint32_t passes;
    uint32_t input_addr;
    uint32_t output_addr;
    uint32_t cycles_addr;
    uint32_t trisc;
};
static_assert(TT_EP32_JOB_HEADER_OK(TtDsv41SpansJob));
static_assert(TT_DSV41_ROUTER_CHUNKS == 2u * TT_DSV41_SHARED_GATE_UP_SECTION_CHUNKS &&
              TT_DSV41_ROUTER_ROWS % 16u == 0u);

// K chunks of a relayout's Dst batch of `rows` rows (16-bit Dst, 1024 rows): the most that fit and divide a section.
constexpr uint32_t dsv41_spans_batch_chunks(uint32_t rows) {
    uint32_t chunks = TT_DSV41_SHARED_GATE_UP_SECTION_CHUNKS;
    while (chunks * rows > 1024u || TT_DSV41_SHARED_GATE_UP_SECTION_CHUNKS % chunks) {
        --chunks;
    }
    return chunks;
}

// A router tile's part in the shared expert: once a layer's partials are packed, TRISC2 relays the layer's
// x out as the gate/up's spans (dsv41_spans), half h's (rows 128 h on) two sections from TT_DSV41_ROUTER_SPANS_ADDR +
// 2 h TT_DSV41_ROUTER_SPANS_BYTES, then stores the nonce of the last wave relayed (dsv41_wave_nonce) at
// TT_DSV41_ROUTER_SPANS_DONE_ADDR. In a hub's L1 past its pump's local ring.
#define TT_DSV41_ROUTER_SPANS_DONE_ADDR (TT_DSV41_ROUTER_TILE_ADDR + 48u)
// The DRAM channel the tile reads its weights from (TtDsv41RouterTile), a word after it.
#define TT_DSV41_ROUTER_CHANNEL_ADDR (TT_DSV41_ROUTER_SPANS_DONE_ADDR + 4u)
// A bench's wave, rows a chip (dsv41_launch_shape), a word after the channel's and host-written with it: only the step
// bench's --wave-rows sets it; 0, every other launch's, is the step's own wave (dsv41_step_wave_rows).
#define TT_DSV41_ROUTER_BENCH_WAVE_ADDR (TT_DSV41_ROUTER_CHANNEL_ADDR + 4u)
// A prefill launch's group (dsv41_prefill_map.h, dsv41_pf_group_pass), a word after the wave's and host-written with
// it, which the prefill image alone reads (a role with the tile check's line, the tile from here): 0, every other
// launch's, is a step as it is.
#define TT_DSV41_ROUTER_GROUP_ADDR (TT_DSV41_ROUTER_BENCH_WAVE_ADDR + 4u)
// What a role of the prefill image saw of a router tile's bench wave at its job's start (the tile check): the launch,
// the tile, its word beside the role's own, and the wall clock cycles of the role's reads through that tile's. A
// member reads router tile 0's (the line at TT_DSV41_MOE_READY_RESULT_ADDR), an owner its place's
// (TT_DSV41_OWNER_PARK_SINK_ADDR), a hub each of its chip's that the launch laid, against its lander's
// (TT_DSV41_HUB_STAGE_ADDR). A role whose words differ fails TT_EP32_ERROR_JOB with the line as its stop's record:
// one carrier laid another slots cap (dsv41_slots_cap) would run another shape's chain against the tile's.
struct TtDsv41PfWaveSeen {
    uint32_t nonce;
    uint32_t coord;
    uint16_t own, seen;
    uint32_t cycles;
};
static_assert(sizeof(TtDsv41PfWaveSeen) == 16u && TT_DSV41_ROUTER_SPANS_DONE_ADDR % 16u == 0u &&
              TT_DSV41_ROUTER_BENCH_WAVE_ADDR == TT_DSV41_ROUTER_SPANS_DONE_ADDR + 8u &&
              TT_DSV41_ROUTER_TILE_ADDR % 16u == 0u);
#define TT_DSV41_ROUTER_SPANS_ADDR 0x100000u
// The tile's weights (TtDsv41RouterJob's layout) just below the spans, past a hub's local ring.
#define TT_DSV41_ROUTER_WEIGHTS_BYTES (TT_DSV41_ROUTER_CHUNKS * TT_DSV41_ROUTER_FACES * 256u * 2u)
#define TT_DSV41_ROUTER_WEIGHTS_ADDR (TT_DSV41_ROUTER_SPANS_ADDR - TT_DSV41_ROUTER_WEIGHTS_BYTES)
// The partials after the tile's sections, below the program: a hub's land ring takes the input area below the weights.
#define TT_DSV41_ROUTER_PARTIALS_ADDR dsv41_router_section(TT_DSV41_ROUTER_SECTIONS)
constexpr uint32_t dsv41_router_partials(uint32_t piece) {
    return TT_DSV41_ROUTER_PARTIALS_ADDR + piece * TT_DSV41_ROUTER_PIECE_VALUES * 4u;
}
static_assert(TT_DSV41_ROUTER_PARTIALS_ADDR % 64u == 0u && TT_DSV41_HUB_LAND_ADDR % 64u == 0u);
// The router tile's low L1 is what binds TT_DSV41_IMAGE_END: 1,664 B are left under the program at 0x44000, and the
// tile is full above it (a 7,040 B hole before a hub's land ring apart), while an owner's low map has 128,752 B.
static_assert(dsv41_router_partials(TT_DSV41_ROUTER_LAYER_PIECES) <= TT_EP32_PROGRAM_ADDR,
              "the router tile's lander area, x sections and partials reach the program: TT_DSV41_IMAGE_END cannot "
              "rise further unless a region leaves this tile or tail code leaves its image");
#define TT_DSV41_ROUTER_SPANS_BYTES                                                                                    \
    dsv41_shared_x_section_bytes(TT_DSV41_SHARED_GATE_UP_SECTION_CHUNKS, TT_DSV41_SHARED_MAX_BLOCKS)
static_assert(dsv41_router_done(TT_DSV41_ROUTER_SECTIONS) <= TT_DSV41_ROUTER_SPANS_DONE_ADDR &&
              TT_DSV41_ROUTER_GROUP_ADDR == TT_DSV41_ROUTER_SPANS_DONE_ADDR + 12u &&
              TT_DSV41_ROUTER_GROUP_ADDR + 4u <= TT_DSV41_ROUTER_TILE_ADDR + 64u &&
              TT_DSV41_ROUTER_SPANS_ADDR + 4u * TT_DSV41_ROUTER_SPANS_BYTES <= TT_EP32_OUTPUT_END &&
              TT_DSV41_ROUTER_LAYER_PIECES * TT_DSV41_AG8_ROWS == 2u * TT_DSV41_SHARED_TILE_ROWS);

// Router tile q's hidden (on every chip of the block, place q's): half h's down section
// (TT_DSV41_SHARED_DOWN_SECTION_CHUNKS K chunks, a block of 16 rows a span) from TT_DSV41_ROUTER_HIDDEN_ADDR + h
// TT_DSV41_ROUTER_HIDDEN_BYTES, gate/up job g's chunks 2 g and 2 g + 1 of it, then job h * jobs + g's flag
// (TT_DSV41_ROUTER_HIDDEN_FLAGS_ADDR, 16 B each): its wave's nonce once its chunks are in.
#define TT_DSV41_ROUTER_HIDDEN_ADDR (TT_DSV41_ROUTER_SPANS_ADDR + 4u * TT_DSV41_ROUTER_SPANS_BYTES)
#define TT_DSV41_ROUTER_HIDDEN_BYTES                                                                                   \
    dsv41_shared_x_section_bytes(TT_DSV41_SHARED_DOWN_SECTION_CHUNKS, TT_DSV41_SHARED_MAX_BLOCKS)
#define TT_DSV41_ROUTER_HIDDEN_FLAGS_ADDR (TT_DSV41_ROUTER_HIDDEN_ADDR + 2u * TT_DSV41_ROUTER_HIDDEN_BYTES)
// The attention's input: its pieces' sections (as dsv41_router_section's) and flags; TRISC2 relays a layer's
// out as spans (TT_DSV41_ROUTER_SPANS_ADDR) before the layer's x_ffn pieces, then stores the layer at
// TT_DSV41_ROUTER_ATTN_DONE_ADDR (16 B after the sections, as the head's holders poll it) and the wave's nonce at
// TT_DSV41_ROUTER_ATTN_WAVE_ADDR (the attention holders'). They lie apart
// from x_ffn's: a block chip's x_ffn pieces may land here before this tile's x_attn is relayed out.
#define TT_DSV41_ROUTER_ATTN_FLAGS_ADDR                                                                                \
    ((TT_DSV41_ROUTER_HIDDEN_FLAGS_ADDR + dsv41_shared_role_jobs(TT_DSV41_SHARED_GATE_UP, dsv41_max_shape()) * 16u +   \
      63u) &                                                                                                           \
     ~63u)
constexpr uint32_t dsv41_router_attn_flag(uint32_t piece) {
    return TT_DSV41_ROUTER_ATTN_FLAGS_ADDR + piece * 16u;
}
#define TT_DSV41_ROUTER_ATTN_SECTIONS_ADDR dsv41_router_attn_flag(TT_DSV41_ROUTER_LAYER_PIECES)
constexpr uint32_t dsv41_router_attn_section(uint32_t section) {
    return TT_DSV41_ROUTER_ATTN_SECTIONS_ADDR + section * TT_DSV41_ROUTER_X_BYTES;
}
#define TT_DSV41_ROUTER_ATTN_DONE_ADDR dsv41_router_attn_section(TT_DSV41_ROUTER_SECTIONS)
// A step's end's x_attn pieces' rows' sums of squares (TT_DSV41_STEP_HEAD), as dsv41_router_squares' of one layer,
// below TRISC2's stamps: in before the piece's flag.
#define TT_DSV41_ROUTER_ATTN_SQUARES_ADDR                                                                              \
    (TT_DSV41_ROUTER_STAMPS_ADDR - TT_DSV41_ROUTER_LAYER_PIECES * TT_DSV41_AG8_ROWS * 4u)
constexpr uint32_t dsv41_router_attn_squares(uint32_t piece) {
    return TT_DSV41_ROUTER_ATTN_SQUARES_ADDR + piece * TT_DSV41_AG8_ROWS * 4u;
}
// Below them on router tile 0, the head's counts (TT_DSV41_STEP_HEAD, dsv41_head), each of the chip's members by an
// atomic increment, each reader pulling the word: the members in the head, their passes and windows done and their
// L1 the head's to cast into, then word 1 + p those done with part p of the end's x. The host clears them at a head's
// launch.
#define TT_DSV41_ROUTER_HEAD_IN_ADDR (TT_DSV41_ROUTER_ATTN_SQUARES_ADDR - (1u + TT_DSV41_BLOCK_CHIPS) * 16u)
constexpr uint32_t dsv41_router_head_part(uint32_t part) {
    return TT_DSV41_ROUTER_HEAD_IN_ADDR + (1u + part) * 16u;
}
static_assert(TT_DSV41_ROUTER_HIDDEN_FLAGS_ADDR +
                  dsv41_shared_role_jobs(TT_DSV41_SHARED_GATE_UP, dsv41_max_shape()) * 16u <=
              TT_EP32_OUTPUT_END);
// The attention holders' words (16 B a wave slot): the wave's nonce once its holder has x_attn's spans, which
// TRISC2 then relays x_ffn's over. Then router tile q's q_a (on every chip of the block, place q's): half h's (a q_b
// section of TT_DSV41_Q_A_CHUNKS K chunks) from TT_DSV41_ROUTER_Q_A_ADDR + h TT_DSV41_ROUTER_Q_A_BYTES, then each q_a
// piece's flag: its wave's nonce once its chunks are in. Then TRISC2's two wall clocks a layer of x_attn:
// when its pieces were in, and when it was relayed.
#define TT_DSV41_Q_A_PIECES (TT_DSV41_Q_A_CHUNKS / TT_DSV41_SHARED_CHUNKS)
#define TT_DSV41_ROUTER_ATTN_PULLED_ADDR (TT_DSV41_ROUTER_ATTN_DONE_ADDR + 16u)
#define TT_DSV41_ROUTER_Q_A_FLAGS_ADDR (TT_DSV41_ROUTER_ATTN_PULLED_ADDR + 2u * 16u)
#define TT_DSV41_ROUTER_Q_B_DONE_ADDR (TT_DSV41_ROUTER_Q_A_FLAGS_ADDR + 2u * TT_DSV41_Q_A_PIECES * 16u)
// On router tile 0, each half's count of its rectangle's members with their downs done, one a pass each.
#define TT_DSV41_ROUTER_READY_ADDR (TT_DSV41_ROUTER_Q_B_DONE_ADDR + 2u * 16u)
// The wo_b chains' count of themselves done, a wave's (on every router tile of the chip), and cast team t's
// parts' count of a wave's x used before the layer's last, wo_a's then wo_b's (on router tile t).
#define TT_DSV41_ROUTER_WO_B_DONE_ADDR (TT_DSV41_ROUTER_READY_ADDR + 2u * 16u)
#define TT_DSV41_ROUTER_PARTS_FREE_ADDR (TT_DSV41_ROUTER_WO_B_DONE_ADDR + TT_DSV41_WAVE_SLOTS * 16u)
// On router tile 0, the chip's mergers' count of themselves done and its scanners', a pass each:
// wo_a's casts land in their keys and scan areas.
#define TT_DSV41_ROUTER_MERGES_ADDR (TT_DSV41_ROUTER_PARTS_FREE_ADDR + 2u * 16u)
#define TT_DSV41_ROUTER_ATTN_STAMPS_ADDR (TT_DSV41_ROUTER_MERGES_ADDR + 16u)
constexpr uint32_t dsv41_router_parts_free(uint32_t role) {
    return TT_DSV41_ROUTER_PARTS_FREE_ADDR + (role == TT_DSV41_SHARED_WO_B) * 16u;
}
// After the layers' stamps, the pair of the head's relay of a step's end's x_attn (TT_DSV41_STEP_HEAD).
#define TT_DSV41_ROUTER_HEAD_STAMPS_ADDR (TT_DSV41_ROUTER_ATTN_STAMPS_ADDR + TT_DSV41_MOE_PROFILE_PASSES * 8u)
// The nonce of the last wave whose x_attn TRISC2 has relayed out as spans, which the attention holders poll (16 B):
// TT_DSV41_ROUTER_ATTN_DONE_ADDR is the layer's, the head's and the host's.
#define TT_DSV41_ROUTER_ATTN_WAVE_ADDR (TT_DSV41_ROUTER_HEAD_STAMPS_ADDR + 16u)
#define TT_DSV41_ROUTER_Q_A_ADDR ((TT_DSV41_ROUTER_ATTN_WAVE_ADDR + 16u + 63u) & ~63u)
#define TT_DSV41_ROUTER_Q_A_BYTES dsv41_shared_x_section_bytes(TT_DSV41_Q_A_CHUNKS, TT_DSV41_SHARED_MAX_BLOCKS)
// The wo_a outputs of place q, a section of the o_rank's chunks a wave from its wo_a jobs as their pieces
// land (TT_DSV41_WO_A_PIECES a wave, TT_DSV41_PIECE_WO_A), then each piece's flag. Wave 0's lies over the FFN's spans,
// wave 1's over x_attn's sections: from x_attn's pull (on every block chip before its q_a, so before any
// wo_a) to x_ffn's relay neither holds a layer's. The relay waits for this chip's wo_b jobs, and the next x_attn
// follows it (every block chip's shared down takes this chip's gate/up over x_ffn's spans).
#define TT_DSV41_WO_A_PIECES (TT_DSV41_O_RANK / TT_MVMUL_TILE_DIM / TT_DSV41_SHARED_CHUNKS)
#define TT_DSV41_ROUTER_WO_A_BYTES                                                                                     \
    dsv41_shared_x_section_bytes(TT_DSV41_O_RANK / TT_MVMUL_TILE_DIM, TT_DSV41_SHARED_MAX_BLOCKS)
// In a layer of more pairs than one a pair's x_attn pieces come to the sections only once the pair before is through
// (TT_DSV41_OWNER_ATTN_CREDIT_ADDR), after every block chip's wo_b jobs have read its wave 1's output there.
constexpr uint32_t dsv41_router_wo_a(uint32_t slot) {
    return slot == 0u ? TT_DSV41_ROUTER_SPANS_ADDR : TT_DSV41_ROUTER_ATTN_SECTIONS_ADDR;
}
#define TT_DSV41_ROUTER_WO_A_FLAGS_ADDR (TT_DSV41_ROUTER_Q_A_ADDR + 2u * TT_DSV41_ROUTER_Q_A_BYTES)
static_assert(TT_DSV41_ROUTER_ATTN_DONE_ADDR % 16u == 0u && TT_DSV41_ROUTER_ATTN_WAVE_ADDR % 16u == 0u &&
                  TT_DSV41_WAVE_SLOTS == 2u &&
                  TT_DSV41_ROUTER_WO_A_FLAGS_ADDR + TT_DSV41_WAVE_SLOTS * TT_DSV41_WO_A_PIECES * 16u <=
                      TT_EP32_OUTPUT_END &&
                  dsv41_router_wo_a(0u) + TT_DSV41_ROUTER_WO_A_BYTES <= TT_DSV41_ROUTER_HIDDEN_FLAGS_ADDR &&
                  dsv41_router_wo_a(1u) + TT_DSV41_ROUTER_WO_A_BYTES <= TT_DSV41_ROUTER_ATTN_DONE_ADDR,
              "a router tile's wo_a outputs: a slot over the FFN's spans and one over x_attn's sections");
// Chunk c's exponents and datums in a section of `section` K chunks of `rows` rows (dsv41_shared_x_section_bytes):
// every chunk's exponents, then their datums.
constexpr uint32_t dsv41_section_exps_at(uint32_t c, uint32_t rows) {
    return c * rows;
}
constexpr uint32_t dsv41_section_datums_at(uint32_t section, uint32_t c, uint32_t rows) {
    return (section + c * TT_MVMUL_TILE_DIM) * rows;
}
// A gate/up job's hidden chunks as it packs them (TT_DSV41_MOE_SHARED_HIDDEN_ADDR): each chunk's `rows` exponents then
// its datums. They are a hidden piece's payload (TT_DSV41_PIECE_HIDDEN), on AG8 class index % TT_EP32_PUMP_CLASSES,
// where the chunks' exponents lie first and their datums after (dsv41_put_piece).
constexpr uint32_t dsv41_job_hidden_bytes(uint32_t rows) {
    return TT_DSV41_SHARED_CHUNKS * rows * (TT_MVMUL_TILE_DIM + 1u);
}
static_assert(dsv41_job_hidden_bytes(TT_DSV41_SHARED_TILE_ROWS) <= TT_DSV41_ROW_BYTES);
// The pieces of TT_DSV41_SHARED_CHUNKS chunks of `rows` rows that one piece on the links carries of a job's `n` (a
// q_a or wo_a job's): all of them where a piece's payload holds them, else one. A lander's time goes by its pieces.
constexpr uint32_t dsv41_chunk_group(uint32_t n, uint32_t rows) {
    return n * dsv41_job_hidden_bytes(rows) <= TT_DSV41_ROW_BYTES ? n : 1u;
}

// A gate/up or q_a/kv job's scratch (TT_DSV41_MOE_SHARED_ADDR): two weight sections, two x sections, its output
// chunks (the leaf's: a chunk's exponents then its datums; a gate/up's hidden, a q_a/kv job's columns), and a stage
// for the holders' ready words, past a down job's y and stage, which share the hidden: a down member's q_a
// job polls while the summers may still pull its y. The second x section holds a verify step's head's rows' edits
// (TT_DSV41_HEAD_EDIT_LINE_ADDR to the hidden), the head's while it runs: a pass's jobs are done by then.
#define TT_DSV41_MOE_SHARED_X_ADDR                                                                                     \
    (TT_DSV41_MOE_SHARED_ADDR + 2u * dsv41_shared_w_section_bytes(TT_DSV41_SHARED_GATE_UP_SECTION_CHUNKS))
#define TT_DSV41_MOE_SHARED_HIDDEN_ADDR (TT_DSV41_MOE_SHARED_X_ADDR + 2u * TT_DSV41_ROUTER_SPANS_BYTES)
#define TT_DSV41_MOE_SHARED_STAGE_ADDR                                                                                 \
    (TT_DSV41_MOE_SHARED_HIDDEN_ADDR + TT_DSV41_SHARED_TILES * TT_DSV41_SHARED_TILE_ROWS * TT_MVMUL_TILE_DIM * 2u +    \
     TT_DSV41_BLOCK_CHIPS * TT_DSV41_SHARED_GATE_UP_JOBS * 16u)
// A q_a job's rows' sums of squares, past its packed chunks: each row's (FP32), then a stage the packer
// writes them to (a pass of Dst rows, each row's in its first column).
#define TT_DSV41_Q_A_SQUARES_ADDR                                                                                      \
    (TT_DSV41_MOE_SHARED_HIDDEN_ADDR + TT_DSV41_SHARED_TILES * TT_DSV41_SHARED_TILE_ROWS * (TT_MVMUL_TILE_DIM + 1u))
#define TT_DSV41_Q_A_SQUARES_STAGE_ADDR (TT_DSV41_Q_A_SQUARES_ADDR + TT_DSV41_SHARED_TILE_ROWS * 4u)
#define TT_DSV41_Q_A_SQUARES_PASS_ROWS 64u
// A gate/up job's rows' scales (TtDsv41SlotTail's, FP32 a row) and the stage its rows' sums of squares are pulled
// to from the chip's router tiles ([place][row] FP32), where a q_a job keeps its own.
#define TT_DSV41_GATE_UP_SCALES_ADDR TT_DSV41_Q_A_SQUARES_ADDR
#define TT_DSV41_GATE_UP_SQUARES_ADDR TT_DSV41_Q_A_SQUARES_STAGE_ADDR
static_assert(TT_DSV41_BLOCK_CHIPS * TT_DSV41_SHARED_TILE_ROWS <= TT_DSV41_Q_A_SQUARES_PASS_ROWS * TT_MVMUL_TILE_DIM &&
              TT_DSV41_SHARED_CHUNKS <= TT_DSV41_SHARED_TILES);
static_assert(TT_DSV41_Q_A_SQUARES_ADDR % 16u == 0u &&
              TT_DSV41_Q_A_SQUARES_STAGE_ADDR + TT_DSV41_Q_A_SQUARES_PASS_ROWS * TT_MVMUL_TILE_DIM * 4u <=
                  TT_DSV41_MOE_SHARED_HIDDEN_ADDR +
                      TT_DSV41_SHARED_TILES * TT_DSV41_SHARED_TILE_ROWS * TT_MVMUL_TILE_DIM * 2u);
// Where a q_a job's rows leave Dst (dsv41_fw.cpp, shared_q_a_out): q_norm's weights of its tiles ([tile][16] FP32, the
// release's q_norm on wq_a's output; TT_DSV41_Q_A_NORM_BYTES are unpacked, a job of fewer tiles leaving the rest as
// they were), tile 0's Dst words while the squares hold its rows (FP32, 64 B a row), the rows' sums of squares and
// their stage (TT_DSV41_Q_A_SQUARES_ADDR's forms), and the BFP8 chunks.
struct Dsv41QAOut {
    uint32_t norm, save, squares, stage, output;
};
#define TT_DSV41_Q_A_NORM_BYTES (TT_DSV41_SHARED_TILES * TT_MVMUL_TILE_DIM * 4u)
// The column job bench's (TT_DSV41_SHARED_OUT_Q_A) of `rows` rows: the scratch from the job's q_a_addr, the squares
// past the chunks at output_addr.
constexpr uint32_t dsv41_bench_q_a_bytes(uint32_t rows) {
    return TT_DSV41_Q_A_NORM_BYTES + rows * 64u + TT_DSV41_Q_A_SQUARES_PASS_ROWS * 64u;
}
constexpr Dsv41QAOut dsv41_bench_q_a(uint32_t q_a_addr, uint32_t output_addr, uint32_t rows) {
    const uint32_t save = q_a_addr + TT_DSV41_Q_A_NORM_BYTES;
    return {q_a_addr, save, output_addr + TT_DSV41_SHARED_TILES * rows * (TT_MVMUL_TILE_DIM + 1u), save + rows * 64u,
            output_addr};
}
static_assert(dsv41_shared_w_section_bytes(TT_DSV41_SHARED_GATE_UP_SECTION_CHUNKS) % 64u == 0u &&
              dsv41_shared_w_section_bytes(TT_DSV41_SHARED_DOWN_SECTION_CHUNKS) <=
                  dsv41_shared_w_section_bytes(TT_DSV41_SHARED_GATE_UP_SECTION_CHUNKS) &&
              TT_DSV41_ROUTER_SPANS_BYTES % 64u == 0u);

// The window area: the tokens, hidden and gate areas, which nothing uses from the member's downs to its next rows,
// and those come after the attention. The down outputs past it are the gatherers' until the gather is out, which a
// block's attention does not wait for when the rows are another block's. In it a q_a job's weight sections, a ring of
// TT_DSV41_Q_A_SLOTS, a q_b RoPE job's cosines and sines (q_a's jobs come first), the half's q_a as the
// casters multicast it (section q at dsv41_q_b_x(q), its flag in the flags below the q_b outputs), the go
// flag (a half's caster 0 multicasts it as soon as every member it reaches counts its downs done, and the q_b
// jobs then read their weights ahead) and a q_b job's q in its slot at the window area's end. The casters wait for
// every member they reach to count its downs done, each with its flags reset first (its pass wrote over them). Once
// every q_b job of the chip is done, a wo_a part, and once the chip's wo_a output is in, a wo_b part, holds
// its weight sections from the window's start, its x (as its team's caster multicasts it, or pulled), and a words slot
// a half: part k - 1's words in, its own out to part k + 1, or a chain's last part's output (wo_a's BFP8 columns;
// wo_b's chain's words, until the summers pull them). Its flags of the x and the words in, a
// role's and a half's each, lie after the go flag, then its stage for the router tiles' words (a wave's wo_a pieces'
// flags at most). The flags start on the highest line of 64 B that leaves the stage under the q_b outputs. A cast's
// flag, the go flag and a part's flags hold their wave's nonce (dsv41_wave_nonce).
#define TT_DSV41_ROPE_HALF_BYTES (TT_DSV41_SHARED_TILES * TT_DSV41_SHARED_TILE_ROWS * 64u)
#define TT_DSV41_Q_B_OUT_BYTES (TT_DSV41_SHARED_TILES * TT_DSV41_SHARED_TILE_ROWS * (TT_MVMUL_TILE_DIM + 1u))
#define TT_DSV41_Q_A_SLOTS 4u
// At one half the ring runs on over the q_b x to their flags, so that 13 of a q_a job's 16 sections are in
// before its x: a q_a job there is read-bound (C128's 2 blocks). Its casters then multicast only once their place's
// q_a is out.
#define TT_DSV41_Q_A_HALF_SLOTS 13u
constexpr uint32_t dsv41_q_a_slots(uint32_t halves) {
    return halves == 1u ? TT_DSV41_Q_A_HALF_SLOTS : TT_DSV41_Q_A_SLOTS;
}
#define TT_DSV41_MOE_WINDOW_ADDR TT_DSV41_MOE_TOKENS_ADDR
#if !defined(TT_FW_UNIT_ROWS)
#define TT_DSV41_MOE_WINDOW_END TT_DSV41_MOE_DOWN_ADDR
static_assert(TT_DSV41_MOE_WINDOW_END == TT_DSV41_U64_WINDOW_END);
#else
#define TT_DSV41_MOE_WINDOW_END TT_DSV41_U64_WINDOW_END
#endif
#define TT_DSV41_MOE_Q_B_X_ADDR                                                                                        \
    (TT_DSV41_MOE_WINDOW_ADDR +                                                                                        \
     TT_DSV41_Q_A_SLOTS * dsv41_shared_w_section_bytes(TT_DSV41_SHARED_GATE_UP_SECTION_CHUNKS))
constexpr uint32_t dsv41_q_b_x(uint32_t q) {
    return TT_DSV41_MOE_Q_B_X_ADDR + q * TT_DSV41_ROUTER_Q_A_BYTES;
}
constexpr uint32_t dsv41_q_b_out(uint32_t slot) {
    return TT_DSV41_MOE_WINDOW_END - (TT_DSV41_MEMBER_Q_B - slot) * TT_DSV41_Q_B_OUT_BYTES;
}
#define TT_DSV41_MOE_WINDOW_FLAGS (TT_DSV41_BLOCK_CHIPS + 1u + 8u)
#define TT_DSV41_MOE_Q_B_X_FLAGS_ADDR                                                                                  \
    ((dsv41_q_b_out(0u) - (TT_DSV41_MOE_WINDOW_FLAGS + TT_DSV41_WO_A_PIECES) * 16u) & ~63u)
#define TT_DSV41_MOE_Q_B_GO_ADDR (TT_DSV41_MOE_Q_B_X_FLAGS_ADDR + TT_DSV41_BLOCK_CHIPS * 16u)
constexpr uint32_t dsv41_part_flag(uint32_t role, bool words, uint32_t w) {
    return TT_DSV41_MOE_Q_B_GO_ADDR + 16u +
           (((role == TT_DSV41_SHARED_WO_B) * 2u + words) * TT_DSV41_WAVE_SLOTS + w) * 16u;
}
#if TT_DSV41_LOWLAT
// A part role's x section's flag of wave slot w under TT_DSV41_UNROUTED_X_CASTERS, in the team's lines: wo_a's, then
// wo_b's.
constexpr uint32_t dsv41_part_section_flag(uint32_t role, uint32_t w, uint32_t section) {
    return TT_DSV41_MOE_LINES_ADDR +
           (((role == TT_DSV41_SHARED_WO_B) * TT_DSV41_WAVE_SLOTS + w) * TT_DSV41_PART_SECTIONS + section) * 16u;
}
static_assert(dsv41_part_section_flag(TT_DSV41_SHARED_WO_B, TT_DSV41_WAVE_SLOTS, 0u) <=
              dsv41_line_addr(TT_DSV41_MOE_LINES_ADDR, TT_DSV41_MOE_LINE_SETS - 1u, 0u));
#endif
#define TT_DSV41_MOE_PART_STAGE_ADDR (TT_DSV41_MOE_Q_B_X_FLAGS_ADDR + TT_DSV41_MOE_WINDOW_FLAGS * 16u)
#define TT_DSV41_MOE_PART_W_ADDR TT_DSV41_MOE_WINDOW_ADDR
#define TT_DSV41_MOE_PART_X_ADDR                                                                                       \
    (TT_DSV41_MOE_PART_W_ADDR + TT_DSV41_PART_SECTIONS * dsv41_shared_w_section_bytes(TT_DSV41_WO_B_SECTION_CHUNKS))
constexpr uint32_t dsv41_part_x(uint32_t s) {
    return TT_DSV41_MOE_PART_X_ADDR +
           s * dsv41_shared_x_section_bytes(TT_DSV41_WO_B_SECTION_CHUNKS, TT_DSV41_SHARED_MAX_BLOCKS);
}
#define TT_DSV41_PART_WORDS_BYTES (TT_DSV41_SHARED_TILES * TT_DSV41_SHARED_TILE_ROWS * 64u)
constexpr uint32_t dsv41_part_words(uint32_t w) {
    return dsv41_part_x(TT_DSV41_PART_SECTIONS) + w * TT_DSV41_PART_WORDS_BYTES;
}
// A wo_a group's last part's BFP8 columns of wave w as it publishes them, past the words a wo_b part takes.
constexpr uint32_t dsv41_wo_a_out(uint32_t w) {
    return dsv41_part_words(TT_DSV41_WAVE_SLOTS) + w * TT_DSV41_Q_B_OUT_BYTES;
}
static_assert(dsv41_q_b_x(TT_DSV41_BLOCK_CHIPS) <= TT_DSV41_MOE_Q_B_X_FLAGS_ADDR &&
              TT_DSV41_MOE_WINDOW_ADDR +
                      TT_DSV41_Q_A_HALF_SLOTS * dsv41_shared_w_section_bytes(TT_DSV41_SHARED_GATE_UP_SECTION_CHUNKS) <=
                  TT_DSV41_MOE_Q_B_X_FLAGS_ADDR &&
              dsv41_wo_a_out(TT_DSV41_WAVE_SLOTS) <= TT_DSV41_MOE_Q_B_X_FLAGS_ADDR &&
              dsv41_part_flag(TT_DSV41_SHARED_WO_B, true, TT_DSV41_WAVE_SLOTS - 1u) + 16u ==
                  TT_DSV41_MOE_PART_STAGE_ADDR &&
              TT_DSV41_MOE_PART_STAGE_ADDR + TT_DSV41_WO_A_PIECES * 16u <= dsv41_q_b_out(0u) &&
              TT_DSV41_MOE_PART_X_ADDR % 64u == 0u && TT_DSV41_PART_WORDS_BYTES % 64u == 0u &&
              TT_DSV41_ROPE_HALF_BYTES <= TT_DSV41_MOE_Q_B_X_ADDR - TT_DSV41_MOE_WINDOW_ADDR &&
              TT_DSV41_MOE_Q_B_X_ADDR % 64u == 0u && TT_DSV41_ROUTER_Q_A_BYTES % 64u == 0u &&
              dsv41_q_b_out(0u) % 64u == 0u && TT_DSV41_Q_B_OUT_BYTES % 64u == 0u &&
              TT_DSV41_ROPE_HALF_BYTES <= 2u * TT_DSV41_ROUTER_SPANS_BYTES);

// A holder's scratch: its place's two span sections of its half (an attention holder's x_attn's).
#define TT_DSV41_MOE_HOLDER_SPANS_ADDR TT_DSV41_MOE_SHARED_ADDR
// A caster's section, past its attention holder's spans, which the q_a jobs may still read.
#define TT_DSV41_MOE_CAST_X_ADDR (TT_DSV41_MOE_HOLDER_SPANS_ADDR + 2u * TT_DSV41_ROUTER_SPANS_BYTES)
static_assert(TT_DSV41_MOE_CAST_X_ADDR + TT_DSV41_ROUTER_Q_A_BYTES <= TT_DSV41_MOE_SHARED_STAGE_ADDR);
// A member's q_b jobs' weight sections, read ahead as one stream from the go flag in a ring of
// TT_DSV41_Q_B_SLOTS in the scratch, below the hidden (a kv job's output stays there, and a down job's y, which share
// it, until the summers pull it). The last slot holds a verify step's head's rows' edits
// (TT_DSV41_HEAD_EDIT_LINE_ADDR to the hidden), the head's while it runs: a pass's stream is consumed by then.
#define TT_DSV41_Q_B_SLOTS 12u
// The RoPE job packs its FP32 words over slots 4 to 7 (TT_DSV41_MOE_SHARED_X_ADDR): the member's first job has
// consumed them and its second's stream lands in slots 8 to 11 and 0 to 3.
static_assert(TT_DSV41_MEMBER_Q_B == 2u &&
              TT_DSV41_MOE_SHARED_X_ADDR >=
                  TT_DSV41_MOE_SHARED_ADDR +
                      (TT_DSV41_MEMBER_Q_B * TT_DSV41_BLOCK_CHIPS - TT_DSV41_Q_B_SLOTS) *
                          dsv41_shared_w_section_bytes(dsv41_shared_section_chunks(TT_DSV41_Q_B_K_TILES)) &&
              TT_DSV41_MOE_SHARED_X_ADDR + TT_DSV41_SHARED_TILES * TT_DSV41_SHARED_TILE_ROWS * 64u <=
                  TT_DSV41_MOE_SHARED_ADDR +
                      TT_DSV41_BLOCK_CHIPS *
                          dsv41_shared_w_section_bytes(dsv41_shared_section_chunks(TT_DSV41_Q_B_K_TILES)));
static_assert(TT_DSV41_MOE_SHARED_ADDR +
                  TT_DSV41_Q_B_SLOTS *
                      dsv41_shared_w_section_bytes(dsv41_shared_section_chunks(TT_DSV41_Q_B_K_TILES)) <=
              TT_DSV41_MOE_SHARED_HIDDEN_ADDR);
static_assert(TT_DSV41_WO_A_SECTION_CHUNKS == TT_DSV41_SHARED_TILES * TT_DSV41_SHARED_TILES &&
              TT_DSV41_WO_B_SECTION_CHUNKS == TT_DSV41_WO_A_SECTION_CHUNKS);

// A down job's scratch: two weight sections and two hidden sections (a gate/up job's slots), its y (BF16
// [tile][row][16], a row's TT_DSV41_SHARED_TILES * 16 columns of its place's slice), and a stage for the router tiles'
// hidden flags (a job's half's on each).
#define TT_DSV41_MOE_DOWN_Y_ADDR TT_DSV41_MOE_SHARED_HIDDEN_ADDR
#define TT_DSV41_MOE_DOWN_STAGE_ADDR                                                                                   \
    (TT_DSV41_MOE_DOWN_Y_ADDR + TT_DSV41_SHARED_TILES * TT_DSV41_SHARED_TILE_ROWS * TT_MVMUL_TILE_DIM * 2u)
static_assert(TT_DSV41_MOE_DOWN_STAGE_ADDR + TT_DSV41_BLOCK_CHIPS * TT_DSV41_SHARED_GATE_UP_JOBS * 16u ==
                  TT_DSV41_MOE_SHARED_STAGE_ADDR &&
              TT_DSV41_SHARED_TILES * TT_DSV41_SHARED_TILE_ROWS * (TT_MVMUL_TILE_DIM + 1u) <=
                  TT_DSV41_MOE_DOWN_STAGE_ADDR - TT_DSV41_MOE_DOWN_Y_ADDR);
static_assert(dsv41_shared_x_section_bytes(TT_DSV41_SHARED_DOWN_SECTION_CHUNKS, TT_DSV41_SHARED_MAX_BLOCKS) <=
              TT_DSV41_ROUTER_SPANS_BYTES);
// In the member's tables (TT_DSV41_MOE_TABLES_ADDR): each job's two wall clocks a layer, as the
// MoE's profile of the pass that made the layer: when its inputs were in and when it was done; then a word for each
// role, which others poll (a holder's wave's nonce once its spans are in, a down job's once its y is in, a kv job's
// once its chunks are in; a gate/up or q_a job's flag's stage). wkv has none (its stage is its line's).
// On the prefill image a layer of pairs in time keeps its clocks by pair (pf_pair_stamps, dsv41_fw.cpp): the last
// pair's run of a job in the pass's row, an earlier pair's two quarters of the ring on, and a wo_a caster's back
// credit's two (first asked, in) a quarter on from its pair's. A later pass's rows take them from a quarter of the
// ring on, so a launch's last TT_DSV41_PF_PAIR_STAMP_ROWS passes hold theirs.
#define TT_DSV41_MOE_SHARED_STAMPS_ADDR TT_DSV41_MOE_TABLES_ADDR
#define TT_DSV41_PF_PAIR_STAMP_ROWS (TT_DSV41_MOE_PROFILE_PASSES / 4u)
static_assert(TT_DSV41_MOE_PROFILE_PASSES % 4u == 0u);
// The row of pass `pass`'s clocks of a job's run: in a pair before the layer's last with `early`, a back credit's
// with `credit`.
constexpr uint32_t dsv41_pf_pair_stamp_row(uint32_t pass, bool early, bool credit) {
    return (pass + (2u * early + credit) * TT_DSV41_PF_PAIR_STAMP_ROWS) % TT_DSV41_MOE_PROFILE_PASSES;
}
// Whether no row of a pass is a row of a pass less than TT_DSV41_PF_PAIR_STAMP_ROWS after it.
constexpr bool dsv41_pf_pair_stamps_hold() {
    for (uint32_t later = 1; later < TT_DSV41_PF_PAIR_STAMP_ROWS; ++later) {
        for (uint32_t rows = 0; rows < 16u; ++rows) {
            if (dsv41_pf_pair_stamp_row(0u, rows & 1u, rows & 2u) ==
                dsv41_pf_pair_stamp_row(later, rows & 4u, rows & 8u)) {
                return false;
            }
        }
    }
    return true;
}
static_assert(dsv41_pf_pair_stamps_hold());
#define TT_DSV41_MOE_SHARED_WORDS_ADDR                                                                                 \
    (TT_DSV41_MOE_SHARED_STAMPS_ADDR + TT_DSV41_MOE_PROFILE_PASSES * TT_DSV41_MEMBER_JOBS * 8u)
#define TT_DSV41_SHARED_WORDS (TT_DSV41_SHARED_ROLES - 1u)
constexpr uint32_t dsv41_shared_word(uint32_t role) {
    return TT_DSV41_MOE_SHARED_WORDS_ADDR + (role < TT_DSV41_SHARED_WKV ? role : role - 1u) * 16u;
}
// Past them, where each half's q_b jobs' q lie for the wo_a jobs: [half][job] its member's NoC coordinate,
// its q_b slot in bit 15.
#define TT_DSV41_MOE_Q_B_OUTS_ADDR (TT_DSV41_MOE_SHARED_WORDS_ADDR + TT_DSV41_SHARED_WORDS * 16u)
#define TT_DSV41_Q_B_OUT_SLOT 0x8000u
static_assert(TT_DSV41_MOE_SHARED_WORDS_ADDR % 16u == 0u &&
              TT_DSV41_MOE_SHARED_STAGE_ADDR + TT_DSV41_BLOCK_CHIPS * 16u <= TT_DSV41_MOE_SHARED_END &&
              TT_DSV41_MOE_HOLDER_SPANS_ADDR + 2u * TT_DSV41_ROUTER_SPANS_BYTES <= TT_DSV41_MOE_SHARED_END &&
              TT_DSV41_MOE_DOWN_STAGE_ADDR + TT_DSV41_BLOCK_CHIPS * TT_DSV41_SHARED_GATE_UP_JOBS * 16u <=
                  TT_DSV41_MOE_SHARED_END);

// The attention core: a row's 64 heads against its keys, the KV latent (K = V) TT_DSV41_HEAD_DIM wide. q is a
// BFP8 section of TT_DSV41_ATTN_CHUNKS spans of the 64 heads ([chunk][head] exponents, then [chunk][head][16] datums).
// Keys are sections of tiles of 16 positions, each section TT_DSV41_ATTN_BLOCKS BFP8 blocks of
// TT_DSV41_ATTN_BLOCK_CHUNKS chunks, chunk-major ([chunk][tile] exponents of each tile's 16 positions, then
// [chunk][tile][position][16] datums), so that the unpacker reads a chunk's 4 consecutive tiles at once (the scores,
// transposed: positions are the columns) and a tile's 4 consecutive chunks a face at a time (the values). An unpacker
// reaches 64 KB of datums from its base (measured: sections of 9 tiles in one block read wrong), so a section holds at
// most TT_DSV41_ATTN_SECTION_TILES tiles.
#define TT_DSV41_HEADS 64u
#define TT_DSV41_ATTN_CHUNKS (TT_DSV41_HEAD_DIM / TT_MVMUL_TILE_DIM)
#define TT_DSV41_ATTN_Q_BYTES (TT_DSV41_ATTN_CHUNKS * TT_DSV41_HEADS * (TT_MVMUL_TILE_DIM + 1u))
#define TT_DSV41_ATTN_TILE_BYTES (TT_DSV41_ATTN_CHUNKS * TT_MVMUL_TILE_DIM * (TT_MVMUL_TILE_DIM + 1u))
#define TT_DSV41_ATTN_BLOCK_CHUNKS 8u
#define TT_DSV41_ATTN_BLOCKS (TT_DSV41_ATTN_CHUNKS / TT_DSV41_ATTN_BLOCK_CHUNKS)
#define TT_DSV41_ATTN_SECTION_TILES 32u
static_assert(TT_DSV41_ATTN_BLOCK_CHUNKS * TT_DSV41_ATTN_SECTION_TILES * TT_MVMUL_TILE_DIM * TT_MVMUL_TILE_DIM <=
              65536u);
// A unit goes through Dst a slot at a time, slots alternating between its two halves of TT_DSV41_ATTN_HALF_ROWS FP32
// rows: a pass's scores (at most TT_DSV41_ATTN_PASS_TILES tiles of one section, [tile][head][16]) with the half's
// lane-wise running maxima of the heads in its rows from TT_DSV41_ATTN_MAX_ROW, a pass's P, the sums, or the values of
// TT_DSV41_ATTN_PV_CHUNKS chunks ([group of 8 heads][chunk][head][16]).
#define TT_DSV41_ATTN_HALF_ROWS 256u
#define TT_DSV41_ATTN_PASS_TILES 3u
#define TT_DSV41_ATTN_MAX_ROW (TT_DSV41_ATTN_PASS_TILES * TT_DSV41_HEADS)
#define TT_DSV41_ATTN_PV_CHUNKS 4u
#define TT_DSV41_ATTN_SECTIONS 7u
#define TT_DSV41_ATTN_HEAD_ROWS_BYTES (TT_DSV41_HEADS * TT_MVMUL_TILE_DIM * 4u)
#define TT_DSV41_ATTN_P_TILE_BYTES (TT_DSV41_HEADS * TT_MVMUL_TILE_DIM * 2u)
#define TT_DSV41_ATTN_O_BYTES (TT_DSV41_ATTN_CHUNKS * TT_DSV41_ATTN_P_TILE_BYTES)
#define TT_DSV41_ATTN_OUTPUT_BYTES (TT_DSV41_ATTN_O_BYTES + 2u * TT_DSV41_ATTN_HEAD_ROWS_BYTES)
#if TT_DSV41_LOWLAT
// The same of a unit over `heads` heads (TtDsv41AttnJob's heads): a tile's rows of FP32, its P, the partial's O.
constexpr uint32_t dsv41_attn_head_rows_bytes(uint32_t heads) {
    return heads * TT_MVMUL_TILE_DIM * 4u;
}
constexpr uint32_t dsv41_attn_p_tile_bytes(uint32_t heads) {
    return heads * TT_MVMUL_TILE_DIM * 2u;
}
constexpr uint32_t dsv41_attn_o_bytes(uint32_t heads) {
    return TT_DSV41_ATTN_CHUNKS * dsv41_attn_p_tile_bytes(heads);
}
static_assert(dsv41_attn_head_rows_bytes(TT_DSV41_HEADS) == TT_DSV41_ATTN_HEAD_ROWS_BYTES &&
              dsv41_attn_p_tile_bytes(TT_DSV41_HEADS) == TT_DSV41_ATTN_P_TILE_BYTES &&
              dsv41_attn_o_bytes(TT_DSV41_HEADS) == TT_DSV41_ATTN_O_BYTES);
#endif
#define TT_DSV41_ATTN_ONES_BYTES (TT_MVMUL_TILE_DIM * (TT_MVMUL_TILE_DIM + 1u))
static_assert(TT_DSV41_ATTN_MAX_ROW + TT_DSV41_HEADS <= TT_DSV41_ATTN_HALF_ROWS &&
                  TT_DSV41_ATTN_PV_CHUNKS * TT_DSV41_HEADS == TT_DSV41_ATTN_HALF_ROWS &&
                  TT_DSV41_ATTN_PV_CHUNKS == TT_DSV41_SHARED_TILES &&
                  TT_DSV41_ATTN_BLOCK_CHUNKS % TT_DSV41_ATTN_PV_CHUNKS == 0u,
              "a slot in a Dst half, a SrcA bank a span");

// A tile's masked run of keys, lo <= position < hi (none if lo == hi), as sfpu_dsv41_attn_runs takes it: the FP32
// bits of lo - 1/2 and hi - 1/2 for the even columns, and those one less for the odd.
struct TtDsv41AttnMask {
    uint32_t lo_even;
    uint32_t hi_even;
    uint32_t lo_odd;
    uint32_t hi_odd;
};
// A tile's mask of its keys [lo, hi) (none for lo == hi): the bounds' even and odd columns' indices, less a half.
constexpr TtDsv41AttnMask dsv41_attn_mask(uint32_t lo, uint32_t hi) {
    if (lo == hi) {
        return {0u, 0u, 0u, 0u};
    }
    return {__builtin_bit_cast(uint32_t, float(lo) - 0.5f), __builtin_bit_cast(uint32_t, float(hi) - 0.5f),
            __builtin_bit_cast(uint32_t, float(lo) - 1.5f), __builtin_bit_cast(uint32_t, float(hi) - 1.5f)};
}

// Attention core bench (one core): `passes` times, a unit's partial over all its sections' tiles, their masks
// at masks_addr (TtDsv41AttnMask, the unit's tiles in order). BRISC unpacks, TRISC1 multiplies and TRISC2 runs the
// SFPU and packs, a slot at a time: the scores pass by pass with the heads' maxima, the scores stashed at stash_addr
// ([tile][head][16] FP32) unless one pass holds the unit; P = exp(c (score - maximum)), k = c log2(e) as scale_bits,
// packed BF16 to p_addr; then the heads' sums of P against the BFP8 face of ones at ones_addr, and the values. The
// partial at output_addr: O as [values slot][group of 8 heads][TT_DSV41_ATTN_PV_CHUNKS chunks][head][16] BF16 (a
// merger's heads in one piece a slot), then the sums and the maxima each as [head][16] FP32. The cycles of the whole
// job go to cycles_addr, then TRISC2's of each phase (TT_DSV41_ATTN_PHASES words): the scores and maxima, P, the sums
// and values. `heads`: the q's heads, TT_DSV41_HEADS or one group's TT_DSV41_GROUP_HEADS (attention by heads: its q a
// q piece, the stash, P and the partial that many heads', the partial a merger's input as it lies).
#define TT_DSV41_ATTN_PHASE_SCORES 0u
#define TT_DSV41_ATTN_PHASE_EXPS 1u
#define TT_DSV41_ATTN_PHASE_VALUES 2u
#define TT_DSV41_ATTN_PHASES 3u
#define TT_EP32_KIND_DSV41_ATTN 44u
static_assert(TT_EP32_KIND_DSV41_ATTN == TT_EP32_KIND_DSV41_SPANS + 1u);
struct TtDsv41AttnJob {
    uint32_t nonce;
    uint32_t start;
    uint32_t kind;
    uint32_t passes;
    uint32_t q_addr;
    uint32_t p_addr;
    uint32_t output_addr;
    uint32_t cycles_addr;
    uint32_t sections;
    uint32_t section_addr[TT_DSV41_ATTN_SECTIONS];
    uint32_t section_tiles[TT_DSV41_ATTN_SECTIONS];
    uint32_t masks_addr;
    uint32_t scale_bits;
    uint32_t ones_addr;
    uint32_t stash_addr;
    // With `grouped` the partial lies a head group after another, as a merger takes one (its O's pieces in turn,
    // its sums, its maxima: TT_DSV41_MERGE_IN_BYTES), for the merges on the unit's own tile.
    uint32_t grouped;
#if TT_DSV41_LOWLAT
    uint32_t heads;
#endif
};
static_assert(TT_EP32_JOB_HEADER_OK(TtDsv41AttnJob));

// The attention merger: a row's head group from the units' partials. Partial u's O at o_addr[u]
// ([chunk][head][16] BF16, its pieces in turn), its heads' sums and then maxima at stats_addr[u] ([head][16] FP32
// each). The heads' sinks at sink_addr ([head][16] FP32, the sink's logit times log2(e)), the row's RoPE at
// rope_addr ([chunk 28 to 31][4 rows][16] FP32, each row the chunk's pairs' cosine then sine), a scratch of
// TT_DSV41_MERGE_WEIGHTS_BYTES a partial at weights_addr. o = sum_u a_u O_u with a_u = 2^(k m_u - M) / L (k the units'
// scale_bits, M the largest of k m_u and the sinks, L the sinks' and the partials' weighted sums), the inverse RoPE on
// its last 4 chunks, packed BFP8 to output_addr ([chunk][head] exponents, then [chunk][head][16] datums). TRISC2 makes
// a partial's weights SrcB rows, BFP8 at weights_addr: a_u as two planes of 7 significant bits (exact in SrcB, and in
// BFP8 as each row's one value, odd columns zero), [plane][head][16]; TRISC1 multiplies O's 8-row blocks (SrcA) by them
// element-wise (ELWMUL, SrcB's column 0 broadcast), two fidelity phases. `passes` times; the cycles of the whole job go
// to cycles_addr, then TRISC2's of each phase (TT_DSV41_MERGE_PHASES words): the next merge's weights, the SrcB rows,
// waiting for the folds, the RoPE. Pass p's O and stats are p in_stride bytes past the first's, its sinks p sink_stride
// and its output p output_stride (0 for the same merge each pass).
#define TT_DSV41_MERGE_PHASE_STATS 0u
#define TT_DSV41_MERGE_PHASE_WEIGHTS 1u
#define TT_DSV41_MERGE_PHASE_FOLD 2u
#define TT_DSV41_MERGE_PHASE_OUT 3u
#define TT_DSV41_MERGE_PHASES 4u
#define TT_DSV41_MERGE_PARTIALS 7u
#define TT_DSV41_MERGE_ROWS (TT_DSV41_ATTN_CHUNKS * TT_DSV41_GROUP_HEADS)
#define TT_DSV41_MERGE_O_BYTES (TT_DSV41_MERGE_ROWS * TT_MVMUL_TILE_DIM * 2u)
#define TT_DSV41_MERGE_STATS_BYTES (TT_DSV41_GROUP_HEADS * TT_MVMUL_TILE_DIM * 4u)
#define TT_DSV41_MERGE_ROPE_CHUNKS 4u
#define TT_DSV41_MERGE_ROPE_BYTES (TT_DSV41_MERGE_ROPE_CHUNKS * 4u * TT_MVMUL_TILE_DIM * 4u)
#define TT_DSV41_MERGE_WEIGHT_ROWS (2u * TT_DSV41_GROUP_HEADS)
#define TT_DSV41_MERGE_WEIGHTS_BYTES (TT_DSV41_MERGE_WEIGHT_ROWS * (TT_MVMUL_TILE_DIM + 1u))
#define TT_DSV41_MERGE_OUT_BYTES (TT_DSV41_MERGE_ROWS * (TT_MVMUL_TILE_DIM + 1u))
#define TT_EP32_KIND_DSV41_MERGE 45u
static_assert(TT_EP32_KIND_DSV41_MERGE == TT_EP32_KIND_DSV41_ATTN + 1u);
struct TtDsv41MergeJob {
    uint32_t nonce;
    uint32_t start;
    uint32_t kind;
    uint32_t passes;
    uint32_t partials;
    uint32_t scale_bits;
    uint32_t sink_addr;
    uint32_t rope_addr;
    uint32_t weights_addr;
    uint32_t output_addr;
    uint32_t cycles_addr;
    uint32_t in_stride;
    uint32_t sink_stride;
    uint32_t output_stride;
    uint32_t o_addr[TT_DSV41_MERGE_PARTIALS];
    uint32_t stats_addr[TT_DSV41_MERGE_PARTIALS];
};
static_assert(TT_EP32_JOB_HEADER_OK(TtDsv41MergeJob));

// Main KV conversion bench: `tiles` tiles of gathered entries (a key's TT_DSV41_KV_ENTRY_BYTES: its
// chunks' exponents, then its BFP4 datums, with no minus zero) in sections of TT_DSV41_KV_SECTION_TILES tiles (the
// last the rest), each staged at entries_addr in turn (its entries' exponents, then their datums), to the unit's
// sections at output_addr in turn (BFP8, exact), `passes` times. The cycles of the whole job go to cycles_addr. A
// section is whole passes of the unit, and a block of it two fills of 16-bit Dst.
#define TT_DSV41_KV_ENTRY_BYTES (TT_DSV41_ATTN_CHUNKS + TT_DSV41_HEAD_DIM / 2u)
#define TT_DSV41_KV_SECTION_TILES 6u
#define TT_DSV41_KV_WORDS 1u
#define TT_DSV41_SELECTED_TILES 32u // a row's 512 selected keys
static_assert(TT_DSV41_KV_SECTION_TILES % TT_DSV41_ATTN_PASS_TILES == 0u &&
                  TT_DSV41_KV_SECTION_TILES * TT_MVMUL_TILE_DIM * TT_DSV41_ATTN_BLOCK_CHUNKS <= 1024u &&
                  TT_DSV41_ATTN_SECTIONS ==
                      1u + (TT_DSV41_SELECTED_TILES + TT_DSV41_KV_SECTION_TILES - 1u) / TT_DSV41_KV_SECTION_TILES,
              "a unit's sections: a window's and a row's selected keys'");
#define TT_EP32_KIND_DSV41_KV 46u
static_assert(TT_EP32_KIND_DSV41_KV == TT_EP32_KIND_DSV41_MERGE + 1u);
struct TtDsv41KvJob {
    uint32_t nonce;
    uint32_t start;
    uint32_t kind;
    uint32_t passes;
    uint32_t tiles;
    uint32_t entries_addr;
    uint32_t output_addr;
    uint32_t cycles_addr;
};
static_assert(TT_EP32_JOB_HEADER_OK(TtDsv41KvJob));

// Main KV gather: a user's layer of main KV entries in chunks of TT_DSV41_KV_CHUNK_ENTRIES (32 positions at
// ratio 2), each its entries' exponents (32 B each) and then their datums (256 B each), so that every datum block is
// 64 B aligned (Blackhole's DRAM to L1 reads are congruent mod 64); pages of TT_DSV41_KV_PAGE_ENTRIES entries, a
// stripe of TT_DSV41_KV_STRIPE_ENTRIES on each of the 8 DRAM channels at one address (dsv41_kv_chunk), a page table of
// TT_DSV41_KV_PAGES words, page p's DRAM address (4 KB aligned) | its first stripe's channel. A
// member's `sections` gather sections (TtDsv41GatherSection at sections_addr), each `count` (even) entry indices at
// positions_addr of the user whose table is at table_addr, staged at staged_addr (64 B aligned) as TtDsv41KvJob takes
// a section of `keys`. A key takes the next slot below `count` of its exponents' parity mod 64, else of the other,
// whose exponents come through scratch_addr (64 B aligned, TT_DSV41_GATHER_SCRATCH_BYTES) and are copied once read. The
// member reads channel c through endpoint coord[c], exponents on NoC 0 and datums on NoC 1: small reads are bound by
// the endpoints' request rate, so members spread over a channel's endpoints and both NoCs. Once every section is in,
// the word for row group `group` at flags_addr (16 B a group) is set to `sections`. `passes` times; the cycles of the
// whole job to cycles_addr.
#define TT_DSV41_KV_CHUNK_ENTRIES 16u
#define TT_DSV41_KV_CHUNK_BYTES (TT_DSV41_KV_CHUNK_ENTRIES * TT_DSV41_KV_ENTRY_BYTES)
// A page 1.1 MB, so that a user's table covers the model's 1.05M context at ratio 1 (1.13M entries) and stays 1.1 KB;
// its stripes spread any user's gathers over the channels, and a chip's pool is one list of addresses.
#define TT_DSV41_KV_STRIPE_ENTRIES 512u
#define TT_DSV41_KV_STRIPE_BYTES (TT_DSV41_KV_STRIPE_ENTRIES * TT_DSV41_KV_ENTRY_BYTES)
#define TT_DSV41_KV_PAGE_ENTRIES (8u * TT_DSV41_KV_STRIPE_ENTRIES)
#define TT_DSV41_KV_PAGES 276u
#define TT_DSV41_GATHER_KEYS (TT_DSV41_KV_SECTION_TILES * TT_MVMUL_TILE_DIM)
#define TT_DSV41_GATHER_SCRATCH_BYTES (2u * TT_DSV41_GATHER_KEYS / 2u * 64u)
// The reads a NoC transaction ID's outstanding count holds (8 bits): more under one wait and the count reads idle.
#define TT_DSV41_GATHER_ID_READS 255u
static_assert(TT_DSV41_KV_STRIPE_BYTES % 4096u == 0u && TT_DSV41_KV_CHUNK_BYTES % 64u == 0u &&
                  TT_DSV41_KV_STRIPE_ENTRIES % TT_DSV41_KV_CHUNK_ENTRIES == 0u &&
                  2u * TT_DSV41_GATHER_KEYS <= TT_DSV41_GATHER_ID_READS,
              "chunks 64 B aligned in 4 KB aligned pages; a section's reads within a NoC transaction ID's count");
// A chunk's DRAM channel and address.
struct TtDsv41DramChunk {
    uint32_t channel;
    uint32_t addr;
};
// Main KV entry `entry`'s chunk in the page whose table word is `page`.
constexpr TtDsv41DramChunk dsv41_kv_chunk(uint32_t page, uint32_t entry) {
    return {(page + entry % TT_DSV41_KV_PAGE_ENTRIES / TT_DSV41_KV_STRIPE_ENTRIES) % 8u,
            (page & ~0xFFFu) +
                entry % TT_DSV41_KV_STRIPE_ENTRIES / TT_DSV41_KV_CHUNK_ENTRIES * TT_DSV41_KV_CHUNK_BYTES};
}
struct TtDsv41GatherSection {
    uint32_t positions_addr;
    uint32_t table_addr;
    uint32_t keys;
    uint32_t staged_addr;
    uint32_t count; // the keys gathered (even), into slots below it; the slots past it the caller's
};
#define TT_EP32_KIND_DSV41_GATHER 47u
static_assert(TT_EP32_KIND_DSV41_GATHER == TT_EP32_KIND_DSV41_KV + 1u);
struct TtDsv41GatherJob {
    uint32_t nonce;
    uint32_t start;
    uint32_t kind;
    uint32_t passes;
    uint32_t sections;
    uint32_t sections_addr;
    uint32_t group;
    uint32_t flags_addr;
    uint32_t scratch_addr;
    uint32_t cycles_addr;
    uint32_t coord[8];
};
static_assert(TT_EP32_JOB_HEADER_OK(TtDsv41GatherJob));

// The owner's q reorder: a row's 8 q pieces (TT_DSV41_BLOCK_CHIPS, piece p chip p's heads 8p..8p+7) as one
// BFP8 tensor at pieces_addr, [piece][chunk][8 heads] exponents (TT_DSV41_Q_PIECE_EXPS each), then [piece][chunk][8
// heads][16] datums, to the unit's q at q_addr (TT_DSV41_ATTN_Q_BYTES, [chunk][64 heads]). `passes` times; the cycles
// to cycles_addr.
#define TT_DSV41_Q_PIECE_HEADS (TT_DSV41_HEADS / TT_DSV41_BLOCK_CHIPS)
#define TT_DSV41_Q_PIECE_EXPS (TT_DSV41_ATTN_CHUNKS * TT_DSV41_Q_PIECE_HEADS)
#define TT_DSV41_Q_PIECE_BYTES (TT_DSV41_Q_PIECE_EXPS * (TT_MVMUL_TILE_DIM + 1u))
static_assert(TT_DSV41_BLOCK_CHIPS * TT_DSV41_Q_PIECE_BYTES == TT_DSV41_ATTN_Q_BYTES);
#define TT_EP32_KIND_DSV41_Q 48u
static_assert(TT_EP32_KIND_DSV41_Q == TT_EP32_KIND_DSV41_GATHER + 1u);
struct TtDsv41QJob {
    uint32_t nonce;
    uint32_t start;
    uint32_t kind;
    uint32_t passes;
    uint32_t pieces_addr;
    uint32_t q_addr;
    uint32_t cycles_addr;
};
static_assert(TT_EP32_JOB_HEADER_OK(TtDsv41QJob));

// A sender's q repack (on router tile d of chip p): `rows` rows of place d, staged at staging_addr by the
// chip's TT_DSV41_Q_JOBS q_b jobs in row groups of TT_DSV41_Q_GROUP_ROWS rows (an unpacker reaches 64 KB of datums
// from its base), group i at staging_addr + i * dsv41_q_group_bytes(TT_DSV41_Q_GROUP_ROWS), each one BFP8 tensor,
// [slot][row][4 chunks] exponents, then datums (dsv41_q_slot: the job of head h and group g, its chunks 4 g to 4 g + 3
// of the head), each row to its q piece at pieces_addr + row *
// TT_DSV41_Q_PIECE_BYTES (BFP8, [chunk][8 heads] exponents, then datums). `passes` times; the cycles to cycles_addr.
#define TT_DSV41_Q_JOBS (TT_DSV41_Q_B_HEAD_JOBS * TT_DSV41_Q_PIECE_HEADS)
#define TT_DSV41_Q_JOB_CHUNKS (TT_DSV41_ATTN_CHUNKS / TT_DSV41_Q_B_HEAD_JOBS)
// A job's staging slot, so that its 4 Dst rows (4 a slot) put heads h and h + 4 four rows apart and heads 8 rows
// apart within each half: the packer's 4 interfaces then read a chunk's 4 heads at once (rows 8 apart).
constexpr uint32_t dsv41_q_slot(uint32_t head, uint32_t group) {
    return 8u * group + 2u * (head % 4u) + head / 4u;
}
constexpr uint32_t dsv41_q_group_bytes(uint32_t rows) {
    return TT_DSV41_Q_JOBS * rows * TT_DSV41_Q_JOB_CHUNKS * (TT_MVMUL_TILE_DIM + 1u);
}
static_assert(TT_DSV41_Q_JOBS * TT_DSV41_Q_GROUP_ROWS * TT_DSV41_Q_JOB_CHUNKS * TT_MVMUL_TILE_DIM <= 65536u);
#define TT_EP32_KIND_DSV41_Q_REPACK 49u
static_assert(TT_EP32_KIND_DSV41_Q_REPACK == TT_EP32_KIND_DSV41_Q + 1u);
struct TtDsv41QRepackJob {
    uint32_t nonce;
    uint32_t start;
    uint32_t kind;
    uint32_t passes;
    uint32_t rows;
    uint32_t staging_addr;
    uint32_t pieces_addr;
    uint32_t cycles_addr;
};
static_assert(TT_EP32_JOB_HEADER_OK(TtDsv41QRepackJob));

// A q_b job's row pack: its Dst as the column job leaves it (chunk c's `rows` rows from row 128 c, here
// loaded from FP32 words [chunk][row][16] at words_addr), each place's `users` rows packed BFP8 row-major to
// output_addr + place * users * TT_DSV41_Q_JOB_CHUNKS * 17: [row][4 chunks] exponents, then datums, the q repack's
// staging rows. `passes` times; the pack's cycles to cycles_addr.
#define TT_EP32_KIND_DSV41_Q_PACK 50u
static_assert(TT_EP32_KIND_DSV41_Q_PACK == TT_EP32_KIND_DSV41_Q_REPACK + 1u);
struct TtDsv41QPackJob {
    uint32_t nonce;
    uint32_t start;
    uint32_t kind;
    uint32_t passes;
    uint32_t rows;
    uint32_t users;
    uint32_t words_addr;
    uint32_t output_addr;
    uint32_t cycles_addr;
};
static_assert(TT_EP32_JOB_HEADER_OK(TtDsv41QPackJob));

// Chip g's o section repack: a row group's TT_DSV41_Q_GROUP_ROWS o pieces (the mergers' BFP8 [chunk][8
// heads], 256 spans a row: wo_a's K order) as one BFP8 tensor at pieces_addr, [row][span] exponents, then datums, to
// wo_a's TT_DSV41_O_SECTIONS column-major sections at sections_addr + s * TT_DSV41_O_SECTION_BYTES, each [16 spans][16
// rows] exponents, then datums. `passes` times; the cycles to cycles_addr.
#define TT_DSV41_O_SECTION_SPANS 16u
#define TT_DSV41_O_SECTIONS (TT_DSV41_Q_PIECE_EXPS / TT_DSV41_O_SECTION_SPANS)
constexpr uint32_t dsv41_o_section_bytes(uint32_t rows) {
    return TT_DSV41_O_SECTION_SPANS * rows * (TT_MVMUL_TILE_DIM + 1u);
}
#define TT_DSV41_O_SECTION_BYTES dsv41_o_section_bytes(TT_DSV41_Q_GROUP_ROWS)
#define TT_EP32_KIND_DSV41_O_REPACK 51u
static_assert(TT_EP32_KIND_DSV41_O_REPACK == TT_EP32_KIND_DSV41_Q_PACK + 1u);
struct TtDsv41ORepackJob {
    uint32_t nonce;
    uint32_t start;
    uint32_t kind;
    uint32_t passes;
    uint32_t pieces_addr;
    uint32_t sections_addr;
    uint32_t cycles_addr;
};
static_assert(TT_EP32_JOB_HEADER_OK(TtDsv41ORepackJob));

// The indexer's scan: a user's index q against index K, one LoFi phase. q is `spans` BFP4 spans of
// TT_DSV41_SCAN_PAIRS (row, head) pairs (in the weights' order; the step's is dsv41_index_w_at's), each
// TT_DSV41_INDEX_CHUNKS chunks of 16 dims
// ([chunk][pair] exponents, then [chunk][pair][16] datums). Index K is chunks of TT_DSV41_INDEX_CHUNK_KEYS positions
// (the cache's shard chunk), each BFP4 [dim chunk][tile] exponents of the tile's 16 positions, then [dim chunk][tile]
// [position][16] datums, unpacked transposed (positions are SrcA's columns). A group is two consecutive chunks: a Dst
// slot a span of the pairs' dots ([chunk of the group][tile][pair][16] FP32), packed with ReLU as BF16 to d_addr
// ([group][span][chunk][tile][pair][16], the run's group g at g % d_groups). Then a slot of the group's scores: each
// span's D (SrcA, 4 chunks of 16 pairs a face of keys) against its rows' head weights (SrcB, [span][pair chunk][8
// rows][16] BF16, row r's weights in its own pairs and zero elsewhere), two fidelity phases, into [face][8 rows][16]
// FP32 to its scores ([face][row][16], each 8 rows' first kept: dsv41_scan_slot_row), then 8 rows each of each chunk
// row's largest and second largest indexed score from TT_DSV41_SCAN_TOP_ROW and TT_DSV41_SCAN_SECOND_ROW (the group's
// first chunk's in the even columns, its second's in the odd, 0 past the job's 2 spans rows; a score's 5 low bits
// replaced by its entry's index in the chunk row, 16 times its face in the chunk plus its column, ordered as
// sign-magnitude integers, a denormal stored as 0), then 8 rows of the largest indexed score of each four entry unit
// from TT_DSV41_SCAN_UNIT_ROW (unit j, columns 2j and 2j + 1 of both faces, at column 2j of the first chunk's, 2j + 1
// of the second's). With `blocks` (layer 20), then 8 rows of each eight-entry block's largest score from
// TT_DSV41_SCAN_BLOCK_ROW (chunk c's block b at column dsv41_scan_block_column(c, b), the other columns other windows
// of four column pairs, but chunk c's floor at dsv41_scan_floor_column(c); a denormal stored as 0). The
// work is `segments` segments (TtDsv41ScanSegment at segments_addr), each a user's q, weights and `groups` groups,
// scores at scores_addr (dsv41_scan_slot_bytes a group). With ring_groups 0 a segment's groups are in L1 at
// keys_addr; otherwise keys_addr lists the index K pages (dsv41_index_page_chunk) its groups from the user's group
// first_group lie on (a word a page, from that group's page; dsv41_scan_list_bytes), read into a ring of
// ring_groups groups at ring_addr through the channels' endpoints `coord`, ring_groups - 1 groups ahead. `passes` times
// over the segments; the cycles to cycles_addr.
//
// The select's chip threshold, with a staged_addr: TRISC2 counts the scores slots it has packed at slots_addr
// (a 16 B line), and on the last pass TRISC0 forwards each pair of groups' chunk keys (dsv41_chunk_key) a row at a
// time, {even group's first chunk's, second's, odd group's first, second}, then by the segment's `key_kind` the same
// of the chunks' second largest entries, or its entries' scores (TT_DSV41_SELECT_KEYS_*), 0 past the segment's last
// group, staged at staged_addr past the collects' lines (TT_DSV41_SELECT_LINES; [segment][pair][row],
// dsv41_select_slot_bytes), to the row's collector (TtDsv41SelectSend, [segment][row] at sends_addr: its coordinate and
// the segment's slots there, a slot a pair), once the collector's line at ready_addr holds the job's nonce (its member
// writes it as it starts the select, its slots free). A collector (TtDsv41ScanCollect, `collects` at collects_addr, at
// most TT_DSV41_SELECT_COLLECTS) takes a row's keys from each of its `sources` (TtDsv41SelectSource at sources_addr;
// TT_DSV41_SELECT_SOURCES a member at most) as they land (each source's slots up to the count in its count line at
// count_addr, once the line carries the job's nonce; the sender writes it after the slots, staged in the row's line at
// staged_addr), keeps the row's best TT_DSV41_SELECT_CHIP_MAXIMA keys in a min-heap, whose root is tau_s (fewer fail
// TT_EP32_ERROR_SELECT_SHORT). With a kth_addr (no block select; a collect's sources' slots contiguous, at
// most TT_DSV41_KTH_KEYS keys) TRISC0 only counts them in, setting a collect's bit in the ready mask (word 2) once its
// sources' keys are in; BRISC takes each ready collect's tau_s on the SFPU (dsv41_select_kths: the
// TT_DSV41_SELECT_CHIP_MAXIMA-th largest key to TT_DSV41_SELECT_KTH_BITS bits, and the largest for the bound) to
// {tau_s, bound, its keys, those above tau_s} at kth_addr + 16 + 16 c and the nonce to word 1, staging the SFPU's out
// (TT_DSV41_KTH_OUT bytes) at kth_addr + TT_DSV41_SELECT_KTH_OUT_AT. Without a lines_addr tau_s is the row's tau (FP32
// bits at tau_addr). With one, the collect is shard `shard` of the row's TT_DSV41_BLOCK_CHIPS, each shard's tau line at
// lines_addr (TtDsv41SelectPeer: its coordinate and address; a peer's exchange in the bench, the chip's tau sender's
// copy in the step): it writes {nonce, tau_s's key, its bound, 0} to out_addr on out_coord (its own line; once that
// member's ready line holds the nonce), reads each shard's line into slot `shard` of its exchange ([shard] 16 B from
// tau_addr) until it carries the nonce, and the least key is the row's tau (FP32 bits after the exchange), the largest
// bound the row's. With a lines_flag_addr (the tau sender's done line on lines_flag_coord), it reads the lines only
// once the sender has written that line to its lines-in line (TT_DSV41_SELECT_LINES_IN_AT from times_addr:
// polling the sender held its NoC), and then writes the nonce to its ack line there (lines_ack_addr). With a peers_addr
// (TtDsv41SelectPeer a shard, itself among them) the collect also runs the top's exchanges below. times_addr gets the
// wall clocks of the last pass's end, of the collects' taus, of the entry collect (the step's: BRISC's, once the select
// ends), then of its tau lines' writes (the step's then when BRISC saw them emitted and when its positions pieces had
// left, then when its homes' places' lines were in and their tops done, then when its scan began and when its
// users' q were placed, then when its last key was forwarded and its cycles forwarding and taking keys; its sixteenth
// word, with a kth_addr, its chunk collects' exact tau_s's cycles reading and on the SFPU, 16 bits each of 64 cycles a
// count). With `through`
// TT_DSV41_SELECT_THROUGH_COLLECT the select ends once its collects hold their survivors and its rows' collectors have
// written back that they read its stages (the step's so far: BRISC and TRISC2 filter, TRISC1 being
// the member's math server); with TT_DSV41_SELECT_THROUGH_TOP it runs on.
//
// Survivors: each collect writes {the row's tau key, nonce, 0, 0} to each source's tau slot (the source's
// tau_addr; taus_addr on the member, [segment][row] 16 B). Once a segment row's tau lands (its nonce), the
// member takes its chunks whose maximum's key is at least tau's (their staged keys) and, of those, the entries whose
// key is at least tau's, as survivors (TtDsv41Survivor; chunk i of the segment's entry e at first_position + i
// chunk_stride + e), in TT_DSV41_SELECT_PARTS parts of its pairs of groups (one a filter RISC; part p every
// TT_DSV41_SELECT_PARTS-th pair from pair p), each padded to an even count with {~0, 0} and appended at its part's
// end of the scanner's pool at survivors_addr (dsv41_select_pool_bytes: part 0 up from its first entry, part 1 down
// from its last; ends that would meet fail TT_EP32_ERROR_SELECT_CAPACITY before a write). Then the row's {nonce,
// parts 0 and 1's offsets, their counts, 0} (16 bits each, an offset in 16 B from survivors_addr) goes to its flag
// line in the collect's region (the
// send's flag_addr; the region holds TT_DSV41_SELECT_SHARD_SURVIVORS survivors, then a 16 B flag line a source, each
// matched by the nonce). Once every source's flag has landed, the collector reads their parts into the region in turn
// (no NoC atomics: a Blackhole atomic's response sometimes never reaches L1 under load), its count (padding included)
// and the wall clock then follow its tau at tau_addr (after the exchange with peers; with peers the wall clock when it
// has emitted after them), each source's flag line goes back to it (its pulled_addr) and the flags are zeroed. More
// than TT_DSV41_SELECT_SHARD_SURVIVORS a (row, shard) fail TT_EP32_ERROR_SELECT_CAPACITY.
//
// Home: block row r's home is the chip at place r / (its block's rows / TT_DSV41_BLOCK_CHIPS), whose collect of
// the row (home_addr set, its result at selector_addr) takes the row's top. Each place's collect of the row, once its
// survivors are in, swaps its histogram over the block (swap_addr), finds the row's edge bucket and its offsets in the
// places' order from the 8 lines, and emits its positions above the edge and its edge entries to the home's result
// (dsv41_select_home_result): the home's own collect directly, another chip's as an emit run its member's BRISC sends
// in positions pieces, which the home's lander writes from its homes table (TtDsv41HubHomes, each home row's result).
// The home collect, once every place's line holds the nonce, takes its edge's need of the edge entries (the larger key,
// then the lower position, first) after the places' positions, and its line {nonce, the edge key, its entries taken,
// 0}.
//
// The top, with peers: the row's TT_DSV41_SELECT_TOP largest keys over the shards (the lower position first
// among equal keys). The tau exchange carries each shard's bound (its heap's largest chunk key with the index bits set,
// at or above every survivor's key), so every shard takes the same tau and bound and buckets a survivor's key as (key -
// tau) >> shift into TT_DSV41_SELECT_BUCKETS. Each collect writes its histogram (a 16-bit count a bucket,
// TT_DSV41_SELECT_COUNTS_BYTES) and then {nonce, count, round} to slot `shard` of each peer's histograms of the round
// (after the exchange's tau line, TT_DSV41_SELECT_HISTOGRAM_BYTES a slot, two sets the rounds alternate between).
// From all of them each finds the edge, the bucket holding the TOP-th largest; while it holds more entries than the
// owner's room and its keys are not all one, the next round histograms the edge bucket alone, 8 bits finer. Then each
// writes its positions above the edge and its entries in the edge bucket to the row's
// owner (shard 0's collect, selector_addr: TT_DSV41_SELECT_RESULT_BYTES), after the shards before it, then {nonce,
// above, edge} to its line there; histograms and emitted entries are staged at scratch_addr
// (TT_DSV41_SELECT_SCRATCH_BYTES). The owner orders the edge's entries exactly (at most TT_DSV41_SELECT_EDGE, more
// fail TT_EP32_ERROR_SELECT_CAPACITY) and completes the result: TT_DSV41_SELECT_TOP positions in no order, then
// TT_DSV41_SELECT_EDGE (position, key) edge entries, a line a shard, then {nonce, the wall clock when done}.
//
// Layer 20's block select, with `block_select`: each segment row is a second item (items [segments * rows, 2
// segments * rows) of taus, sends and stages). A slot then gains 16 B (48 B with seconds): the pair of groups' floors
// after its chunk keys (dsv41_scan_floor_column: the least key of a chunk's blocks; 64 chunks a shard with a floor at
// least tau_s hold at least 256 such blocks), both to the entry collect, which takes the floors into its block twin's
// heap. A block item's survivors are its blocks (position the block's first entry's) with a key at least its tau, but
// for the row's newest block (the segment's `pinned` position; ~0 where it holds none), always a candidate. A block
// collect
// (`blocks`) on the member of its `twin` (the row's entry collect) takes its tau from the floors and its bound from the
// twin, has a region of TT_DSV41_SELECT_SHARD_BLOCKS, peers, and no slots of its own. Its emits carry no positions: the
// owner (shard 0's block collect, TT_DSV41_SELECT_BLOCK_RESULT_BYTES: TT_DSV41_SELECT_BLOCK_EDGE edge entries, the
// shards' lines, done) finds the (TT_DSV41_SELECT_BLOCKS - 1)-th of the other blocks by key, then lower position, and
// writes it, {nonce, key, position, 0}, to each shard's threshold line (after the histograms). A shard's candidates are
// its blocks ordered before or at the threshold, and the pinned block. TRISC0 runs the entry select's survive, collect,
// emit and finish before the block select's.
#define TT_DSV41_INDEX_HEADS 32u
#define TT_DSV41_INDEX_DIM 128u
#define TT_DSV41_INDEX_CHUNKS (TT_DSV41_INDEX_DIM / TT_MVMUL_TILE_DIM)
#define TT_DSV41_INDEX_CHUNK_KEYS 32u
#define TT_DSV41_INDEX_CHUNK_TILES (TT_DSV41_INDEX_CHUNK_KEYS / TT_MVMUL_TILE_DIM)
#define TT_DSV41_INDEX_CHUNK_BYTES (TT_DSV41_INDEX_CHUNKS * TT_DSV41_INDEX_CHUNK_TILES * TT_MVMUL_BFP4_TILE_BYTES)
#define TT_DSV41_SCAN_PAIRS (2u * TT_DSV41_INDEX_HEADS)
#define TT_DSV41_SCAN_SPANS 3u
#define TT_DSV41_SCAN_SPAN_BYTES (TT_DSV41_INDEX_CHUNKS * TT_DSV41_SCAN_PAIRS * (1u + TT_MVMUL_TILE_DIM / 2u))
#define TT_DSV41_SCAN_SLOT_ROWS (2u * TT_DSV41_INDEX_CHUNK_TILES * TT_DSV41_SCAN_PAIRS)
#define TT_DSV41_SCAN_D_SPAN_BYTES (TT_DSV41_SCAN_SLOT_ROWS * TT_MVMUL_TILE_DIM * 2u)
#define TT_DSV41_SCAN_FACES (2u * TT_DSV41_INDEX_CHUNK_TILES)
#define TT_DSV41_SCAN_PAIR_CHUNKS (TT_DSV41_SCAN_PAIRS / TT_MVMUL_TILE_DIM)
#define TT_DSV41_SCAN_W_SPAN_BYTES (TT_DSV41_SCAN_PAIR_CHUNKS * 8u * TT_MVMUL_TILE_DIM * 2u)
// A user's index q pairs run [chip][row][head] across its spans (dsv41_index_q_spans: 2 at 4 rows a user, 3
// at 6), chip p's heads 4p..4p+3. So chip p's index job c (TT_DSV41_SHARED_OUT_INDEX) makes dsv41_index_chip_pairs
// consecutive pairs of chunk c, the groups of its piece for the user: each pair's exponent at dsv41_scan_q_exp_at and
// its datums at dsv41_scan_q_datums_at. A chip's pairs lie in one span at 4 rows; at 6, chips 2 and 5 cross into the
// next (dsv41_index_q_run_pairs). The weights follow the pairs (dsv41_index_w_at): the scan's weights MVMULs add every
// span into the same rows.
#define TT_DSV41_INDEX_CHIP_HEADS (TT_DSV41_INDEX_HEADS / TT_DSV41_BLOCK_CHIPS)
constexpr uint32_t dsv41_index_chip_pairs(uint32_t user_rows) {
    return TT_DSV41_INDEX_CHIP_HEADS * user_rows;
}
constexpr uint32_t dsv41_index_q_spans(uint32_t user_rows) {
    return TT_DSV41_BLOCK_CHIPS * dsv41_index_chip_pairs(user_rows) / TT_DSV41_SCAN_PAIRS;
}
// Whether a user of `user_rows` rows has an index q the scan takes: whole spans, a piece's group a pair.
constexpr bool dsv41_index_q_ok(uint32_t user_rows) {
    return TT_DSV41_BLOCK_CHIPS * dsv41_index_chip_pairs(user_rows) % TT_DSV41_SCAN_PAIRS == 0u &&
           dsv41_index_q_spans(user_rows) <= TT_DSV41_SCAN_SPANS &&
           dsv41_index_piece_exps(user_rows) == dsv41_index_chip_pairs(user_rows);
}
static_assert(TT_DSV41_INDEX_CHIP_HEADS == TT_DSV41_SHARED_TILES && dsv41_index_q_ok(TT_DSV41_MIN_USER_ROWS) &&
              dsv41_index_q_ok(TT_DSV41_MAX_USER_ROWS));
// Pair `pair`'s exponent of dim chunk c in a user's q, and its datums.
constexpr uint32_t dsv41_scan_q_exp_at(uint32_t pair, uint32_t c) {
    return pair / TT_DSV41_SCAN_PAIRS * TT_DSV41_SCAN_SPAN_BYTES + c * TT_DSV41_SCAN_PAIRS + pair % TT_DSV41_SCAN_PAIRS;
}
constexpr uint32_t dsv41_scan_q_datums_at(uint32_t pair, uint32_t c) {
    return pair / TT_DSV41_SCAN_PAIRS * TT_DSV41_SCAN_SPAN_BYTES + TT_DSV41_INDEX_CHUNKS * TT_DSV41_SCAN_PAIRS +
           (c * TT_DSV41_SCAN_PAIRS + pair % TT_DSV41_SCAN_PAIRS) * (TT_MVMUL_TILE_DIM / 2u);
}
// Chip p's pairs of a user run to their span's end (run 0) and, where they pass it, on from the next span's start (run
// 1, else of no pairs): run k's pairs.
constexpr uint32_t dsv41_index_q_run_pairs(uint32_t user_rows, uint32_t p, uint32_t k) {
    const uint32_t pairs = dsv41_index_chip_pairs(user_rows),
                   room = TT_DSV41_SCAN_PAIRS - p * pairs % TT_DSV41_SCAN_PAIRS, first = pairs < room ? pairs : room;
    return k ? pairs - first : first;
}
// Row r's weight of a user's pair `pair` in the scan's weights ([span][pair chunk][8 rows][16] BF16), as an element
// index.
constexpr uint32_t dsv41_scan_w_at(uint32_t pair, uint32_t r) {
    return ((pair / TT_DSV41_SCAN_PAIRS * TT_DSV41_SCAN_PAIR_CHUNKS + pair % TT_DSV41_SCAN_PAIRS / TT_MVMUL_TILE_DIM) *
                8u +
            r) *
               TT_MVMUL_TILE_DIM +
           pair % TT_MVMUL_TILE_DIM;
}
// A user's pair of row r's index head h at `rows` rows a user ([chip][row][head]).
constexpr uint32_t dsv41_index_pair(uint32_t rows, uint32_t h, uint32_t r) {
    return (h / TT_DSV41_INDEX_CHIP_HEADS * rows + r) * TT_DSV41_INDEX_CHIP_HEADS + h % TT_DSV41_INDEX_CHIP_HEADS;
}
// Row r's weight of index head h in the scan's weights of a user of `rows` rows, as an element index.
constexpr uint32_t dsv41_index_w_at(uint32_t rows, uint32_t h, uint32_t r) {
    return dsv41_scan_w_at(dsv41_index_pair(rows, h, r), r);
}
// Router tile p's index q holder (on every block chip, place p's index q jobs'): half h's job c's users'
// pieces at dsv41_router_index_q(h, c) as they land, then flag h * TT_DSV41_INDEX_Q_JOBS + c (the layer). It lies over
// the FFN's spans, as half 0's wo_a: from x_attn's pull to x_ffn's relay they hold no layer's, and every chip's scans
// have their q before any attention, so before any wo_a. A job's holder is a half's most users at the fewest
// rows a user, which holds any half's users' pieces (dsv41_index_halves_fit).
#define TT_DSV41_INDEX_Q_HALF_BYTES                                                                                    \
    (TT_DSV41_SHARED_TILE_ROWS / TT_DSV41_MIN_USER_ROWS * dsv41_index_piece_bytes(TT_DSV41_MIN_USER_ROWS))
// A user's pieces, one an index q job.
constexpr uint32_t dsv41_index_q_user_bytes(uint32_t user_rows) {
    return TT_DSV41_INDEX_Q_JOBS * dsv41_index_piece_bytes(user_rows);
}
constexpr uint32_t dsv41_router_index_q(uint32_t h, uint32_t c) {
    return TT_DSV41_ROUTER_SPANS_ADDR + (h * TT_DSV41_INDEX_Q_JOBS + c) * TT_DSV41_INDEX_Q_HALF_BYTES;
}
#define TT_DSV41_ROUTER_INDEX_Q_FLAGS_ADDR (TT_DSV41_ROUTER_WO_A_FLAGS_ADDR + 2u * TT_DSV41_WO_A_PIECES * 16u)
static_assert(TT_DSV41_INDEX_Q_JOBS == TT_DSV41_INDEX_CHUNKS &&
              dsv41_router_index_q(2u, 0u) <= TT_DSV41_ROUTER_HIDDEN_ADDR &&
              TT_DSV41_ROUTER_INDEX_Q_FLAGS_ADDR + 2u * TT_DSV41_INDEX_Q_JOBS * 16u <= TT_EP32_OUTPUT_END &&
              TT_DSV41_INDEX_Q_HALF_BYTES <= TT_DSV41_ROW_BYTES &&
              TT_DSV41_INDEX_Q_HALF_BYTES <= TT_DSV41_Q_B_OUT_BYTES);
// weights_proj: q_a job TT_DSV41_INDEX_W_JOB's tile TT_DSV41_INDEX_W_TILE (one it makes and drops), its
// first TT_DSV41_INDEX_CHIP_HEADS columns the chip's index heads' (the tile's other columns' weights zero), with the
// index's 1 / 64 scale folded in. Its words FP32, a user's [row][head].
// TODO: weights_proj runs in q_a's BFP8 weights, not BF16 (BFP8 is likely fine).
// Check it against BF16 once real-weights KL and evals run.
#define TT_DSV41_INDEX_W_JOB (TT_DSV41_QKV_Q_A_JOBS - 1u)
#define TT_DSV41_INDEX_W_TILE dsv41_qkv_chunks(TT_DSV41_INDEX_W_JOB)
constexpr uint32_t dsv41_index_w_user_bytes(uint32_t user_rows) {
    return user_rows * TT_DSV41_INDEX_CHIP_HEADS * 4u;
}
#define TT_DSV41_INDEX_W_HALF_BYTES                                                                                    \
    (TT_DSV41_SHARED_TILE_ROWS / TT_DSV41_MIN_USER_ROWS * dsv41_index_w_user_bytes(TT_DSV41_MIN_USER_ROWS))
// Whether every half of whole users of `user_rows` rows (its rows whole MVMUL blocks) has its users' index q pieces
// and weights within a holder.
constexpr bool dsv41_index_halves_fit(uint32_t user_rows) {
    for (uint32_t rows = TT_MVMUL_TILE_DIM; rows <= TT_DSV41_SHARED_TILE_ROWS; rows += TT_MVMUL_TILE_DIM) {
        const uint32_t users = rows / user_rows;
        if (rows % user_rows == 0u && (users * dsv41_index_piece_bytes(user_rows) > TT_DSV41_INDEX_Q_HALF_BYTES ||
                                       users * dsv41_index_w_user_bytes(user_rows) > TT_DSV41_INDEX_W_HALF_BYTES)) {
            return false;
        }
    }
    return true;
}
static_assert(dsv41_index_halves_fit(TT_DSV41_MIN_USER_ROWS) && dsv41_index_halves_fit(TT_DSV41_MAX_USER_ROWS));
// A compressor slab: one place's compressor job's columns of a user, its rows' exponents in a line (row
// j's chunks' a word), its rows' sums of squares in the next (FP32 a row: of the place's slice of the x
// behind the columns, as the place's column owner's x_attn flags hold them; the scanner makes its rows' scales of
// the 8 places'), then each row's chunks' datums, as a row block takes them. Its lines and its size go by the
// launch's rows a user.
#define TT_DSV41_COMPRESS_ROW_DATUMS (TT_DSV41_KV_CHUNKS * TT_MVMUL_TILE_DIM)
constexpr uint32_t dsv41_compress_line_bytes(uint32_t user_rows) {
    return (user_rows * 4u + 15u) & ~15u;
}
constexpr uint32_t dsv41_compress_datums_at(uint32_t user_rows) {
    return 2u * dsv41_compress_line_bytes(user_rows);
}
constexpr uint32_t dsv41_compress_user_bytes(uint32_t user_rows) {
    return dsv41_compress_datums_at(user_rows) + user_rows * TT_DSV41_COMPRESS_ROW_DATUMS;
}
static_assert(dsv41_compress_user_bytes(TT_DSV41_MIN_USER_ROWS) % 16u == 0u &&
              dsv41_compress_user_bytes(TT_DSV41_MAX_USER_ROWS) % 16u == 0u &&
              TT_DSV41_MAX_CHIP_USERS * TT_DSV41_MIN_USER_ROWS == TT_DSV41_MAX_ATTENDS);
// Router tile p's index weights holder (on every block chip, place p's): flag h (the layer) for half h's
// users' weights at dsv41_router_index_w(h), as they land, past the index q flags.
#define TT_DSV41_ROUTER_INDEX_W_FLAGS_ADDR (TT_DSV41_ROUTER_INDEX_Q_FLAGS_ADDR + 2u * TT_DSV41_INDEX_Q_JOBS * 16u)
// On router tile 0, in the rest of that line, the chip's summers' count of the block rows of a wave whose wo_b words
// they are done with (pairs in time; 16 B a wave slot): a summer adds its rows of a wave once its attention site
// has taken them and, for a pair before the layer's last, once it has the pair's shared expert's y of them too
// (dsv41_sum_shared_early). Tile 0's TRISC2 waits for a pair's waves' rows (dsv41_slot_waves) before it relays the
// next pair's x_attn: a chip's q_a/kv jobs wait for every holder, tile 0's among them, and the block's q_b jobs for
// every chip's q_a, so no job of the block runs the next pair over words a summer still reads: a wo_b part over the
// wo_b words, a gate/up job over a router tile's hidden that a down job reads, a down job over its y.
#define TT_DSV41_ROUTER_PULLS_ADDR (TT_DSV41_ROUTER_INDEX_W_FLAGS_ADDR + 2u * 16u)
static_assert(TT_DSV41_ROUTER_PULLS_ADDR + TT_DSV41_WAVE_SLOTS * 16u <= TT_DSV41_ROUTER_INDEX_W_FLAGS_ADDR + 64u);
constexpr uint32_t dsv41_router_index_w(uint32_t h) {
    return TT_DSV41_ROUTER_INDEX_W_FLAGS_ADDR + 64u + h * TT_DSV41_INDEX_W_HALF_BYTES;
}
static_assert(TT_DSV41_INDEX_W_TILE < TT_DSV41_SHARED_TILES && dsv41_router_index_w(0u) % 64u == 0u &&
              dsv41_router_index_w(2u) <= TT_EP32_OUTPUT_END && TT_DSV41_INDEX_W_HALF_BYTES <= TT_DSV41_ROW_BYTES);
// Router tile p's index tau holder (on every block chip, place p's): each block row's tau line (the select's
// {layer, tau_s key, bound, 0}) as place p's TT_DSV41_PIECE_INDEX_TAU piece lands (on the other places), then its flag
// (the layer), past the index weights holder.
#define TT_DSV41_ROUTER_INDEX_TAU_ADDR dsv41_router_index_w(2u)
#define TT_DSV41_ROUTER_INDEX_TAU_FLAG_ADDR (TT_DSV41_ROUTER_INDEX_TAU_ADDR + TT_DSV41_MAX_BLOCK_ROWS * 16u)
static_assert(TT_DSV41_ROUTER_INDEX_TAU_FLAG_ADDR + 16u <= TT_EP32_OUTPUT_END &&
              TT_DSV41_MAX_BLOCK_ROWS * 16u <= TT_DSV41_ROW_BYTES);
// The swap: a collect's survivors counted over its row's [tau, ceiling] into TT_DSV41_SELECT_SWAP_BUCKETS
// 16-bit buckets (dsv41_select_swap_bucket) after its count's 16 B line; a place's lines, a block row each, go down
// the AG8 in
// pieces of TT_DSV41_SWAP_PIECE_ROWS rows to router tile place's index histogram holder on the other places, each
// piece then its flag (the layer).
#define TT_DSV41_SELECT_SWAP_BUCKETS 64u
#define TT_DSV41_SELECT_SWAP_BYTES (16u + 2u * TT_DSV41_SELECT_SWAP_BUCKETS)
#define TT_DSV41_SWAP_PIECE_ROWS (TT_DSV41_PIECE_HEADER_AT / TT_DSV41_SELECT_SWAP_BYTES)
#define TT_DSV41_SWAP_PIECE_BYTES (TT_DSV41_SWAP_PIECE_ROWS * TT_DSV41_SELECT_SWAP_BYTES)
// A row's ceiling is at least its TT_DSV41_SELECT_TOP-th largest key (the edge's); the shift leaves its bucket
// below the last, which holds the keys past it, so the edge's bucket holds none of them.
constexpr uint32_t dsv41_select_swap_shift(uint32_t tau, uint32_t ceiling) {
    constexpr uint32_t bits = uint32_t(__builtin_ctz(TT_DSV41_SELECT_SWAP_BUCKETS));
    static_assert(TT_DSV41_SELECT_SWAP_BUCKETS == 1u << bits);
    const uint32_t span = 32u - uint32_t(__builtin_clz((ceiling - tau) | 1u)), shift = span > bits ? span - bits : 0u;
    return (ceiling - tau) >> shift < TT_DSV41_SELECT_SWAP_BUCKETS - 1u ? shift : shift + 1u;
}
constexpr uint32_t dsv41_select_swap_bucket(uint32_t key, uint32_t tau, uint32_t ceiling, uint32_t shift) {
    return key > ceiling ? TT_DSV41_SELECT_SWAP_BUCKETS - 1u : (key - tau) >> shift;
}
// A swap bucket's keys, those of the row's survivors it holds: from dsv41_select_swap_lo on, dsv41_select_swap_span
// bits of them. The last bucket, which no key up to the ceiling reaches (dsv41_select_swap_shift), holds every key
// over the ceiling, however many and however large: the row's edge may be there.
constexpr uint32_t dsv41_select_swap_lo(uint32_t bucket, uint32_t tau, uint32_t ceiling, uint32_t shift) {
    return bucket + 1u < TT_DSV41_SELECT_SWAP_BUCKETS ? tau + (bucket << shift) : ceiling < tau ? tau : ceiling + 1u;
}
constexpr uint32_t dsv41_select_swap_span(uint32_t lo, uint32_t ceiling, uint32_t shift) {
    return lo > ceiling ? 32u - uint32_t(__builtin_clz(~lo | 1u)) : shift;
}
static_assert(dsv41_select_swap_bucket(0xC1000000u, 0x40000000u, 0xC0FFFFFFu, 26u) ==
                  TT_DSV41_SELECT_SWAP_BUCKETS - 1u &&
              dsv41_select_swap_lo(TT_DSV41_SELECT_SWAP_BUCKETS - 1u, 0x40000000u, 0xC0FFFFFFu, 26u) == 0xC1000000u &&
              dsv41_select_swap_span(0xC1000000u, 0xC0FFFFFFu, 26u) == 30u &&
              dsv41_select_swap_lo(3u, 0x40000000u, 0xC0FFFFFFu, 26u) == 0x4C000000u &&
              dsv41_select_swap_span(0x4C000000u, 0xC0FFFFFFu, 26u) == 26u &&
              dsv41_select_swap_span(0x40000000u, 0x3FFFFFFFu, 26u) == 32u);
constexpr uint32_t dsv41_swap_pieces(uint32_t block_rows) {
    return (block_rows + TT_DSV41_SWAP_PIECE_ROWS - 1u) / TT_DSV41_SWAP_PIECE_ROWS;
}
// A collect's swap area: its copies of the 8 places' lines (dsv41_select_swap_copy), then its flag line's stage. After
// a job's collects' areas, its collects' emit runs packed in collect order (at most a positions piece's payload).
#define TT_DSV41_SWAP_COPY_BYTES (TT_DSV41_BLOCK_CHIPS * TT_DSV41_SELECT_SWAP_BYTES + 16u)
#define TT_DSV41_SWAP_EMIT_BYTES TT_DSV41_PIECE_HEADER_AT
// In the rest of the tau flag's line, the FFN holders' words of a layer of more pairs than one (pairs in time;
// 16 B a span of the shared expert): the span's first wave's nonce once its holder has x_ffn's spans of the pair,
// which TRISC2 then relays the next pair's x_attn over. A layer of one pair writes none: its next relay follows the
// pass.
#define TT_DSV41_ROUTER_FFN_PULLED_ADDR (TT_DSV41_ROUTER_INDEX_TAU_FLAG_ADDR + 16u)
#define TT_DSV41_ROUTER_INDEX_HIST_ADDR ((TT_DSV41_ROUTER_INDEX_TAU_FLAG_ADDR + 16u + 63u) & ~63u)
static_assert(TT_DSV41_ROUTER_FFN_PULLED_ADDR % 16u == 0u &&
              TT_DSV41_ROUTER_FFN_PULLED_ADDR + 2u * 16u <= TT_DSV41_ROUTER_INDEX_HIST_ADDR);
#define TT_DSV41_ROUTER_INDEX_HIST_FLAGS_ADDR                                                                          \
    (TT_DSV41_ROUTER_INDEX_HIST_ADDR + dsv41_swap_pieces(TT_DSV41_MAX_BLOCK_ROWS) * TT_DSV41_SWAP_PIECE_BYTES)
static_assert(TT_DSV41_ROUTER_INDEX_HIST_FLAGS_ADDR + 16u * dsv41_swap_pieces(TT_DSV41_MAX_BLOCK_ROWS) <=
              TT_DSV41_ROUTER_HEAD_IN_ADDR);
// q_a job TT_DSV41_INDEX_W_JOB's weights tile's words (64 B a row FP32), packed over its x sections once its
// matmul is done (the down job's x comes in the next pass), each row's heads' then in place to [row][head].
#define TT_DSV41_Q_A_W_STAGE_ADDR TT_DSV41_MOE_SHARED_X_ADDR
// A q_a job's places in the step (Dsv41QAOut): its tiles' q_norm weights past the squares' stage (read before its
// matmul, while its x sections are in use), tile 0's words past the index weights' stage.
#define TT_DSV41_Q_A_NORM_ADDR                                                                                         \
    (TT_DSV41_Q_A_SQUARES_STAGE_ADDR + TT_DSV41_Q_A_SQUARES_PASS_ROWS * TT_MVMUL_TILE_DIM * 4u)
#define TT_DSV41_Q_A_SAVE_ADDR (TT_DSV41_Q_A_W_STAGE_ADDR + TT_DSV41_SHARED_TILE_ROWS * 64u)
constexpr Dsv41QAOut dsv41_step_q_a = {TT_DSV41_Q_A_NORM_ADDR, TT_DSV41_Q_A_SAVE_ADDR, TT_DSV41_Q_A_SQUARES_ADDR,
                                       TT_DSV41_Q_A_SQUARES_STAGE_ADDR, TT_DSV41_MOE_SHARED_HIDDEN_ADDR};
static_assert(TT_DSV41_Q_A_NORM_ADDR % 64u == 0u && TT_DSV41_Q_A_SAVE_ADDR % 64u == 0u &&
              TT_DSV41_Q_A_NORM_ADDR + TT_DSV41_Q_A_NORM_BYTES <=
                  TT_DSV41_MOE_SHARED_HIDDEN_ADDR +
                      TT_DSV41_SHARED_TILES * TT_DSV41_SHARED_TILE_ROWS * TT_MVMUL_TILE_DIM * 2u &&
              TT_DSV41_Q_A_SAVE_ADDR + TT_DSV41_SHARED_TILE_ROWS * 64u <=
                  TT_DSV41_MOE_SHARED_X_ADDR + 2u * TT_DSV41_ROUTER_SPANS_BYTES);
// q_norm's weights on every DRAM channel: FP32 a column of q_a's in the release's order, a layer after another, at
// their place among the layer tables (dsv41_dram.h). A q_a job reads its tiles' of its pass's layer.
#define TT_DSV41_Q_NORM_LAYER_BYTES (TT_DSV41_Q_LORA * 4u)
// The layer slots the map's tables and members' ranges hold (dsv41_dram.h): the backbone's layers', then the drafter's
// stages' (mtp.0 on). The slots are two cycles, the backbone's and the stages': a launch
// reading a slot a pass (a pass_stride) goes round its first slot's cycle and has no more passes than it, or its reads
// leave it.
#define TT_DSV41_BACKBONE_LAYERS 40u
#define TT_DSV41_TABLE_LAYERS (TT_DSV41_BACKBONE_LAYERS + TT_DSV41_DRAFT_STAGES)
static_assert(TT_DSV41_OWNER_PLACED_LAYERS == TT_DSV41_BACKBONE_LAYERS, "the owners' places a backbone layer's slot");
// Layer slot `slot`'s cycle: its first slot and its slots.
struct Dsv41SlotCycle {
    uint32_t first, slots;
};
constexpr Dsv41SlotCycle dsv41_slot_cycle(uint32_t slot) {
    return slot < TT_DSV41_BACKBONE_LAYERS ? Dsv41SlotCycle{0u, TT_DSV41_BACKBONE_LAYERS}
                                           : Dsv41SlotCycle{TT_DSV41_BACKBONE_LAYERS, TT_DSV41_DRAFT_STAGES};
}
// The slot `n` slots after `slot` round its cycle.
constexpr uint32_t dsv41_slot_after(uint32_t slot, uint32_t n) {
    const Dsv41SlotCycle cycle = dsv41_slot_cycle(slot);
    return cycle.first + (slot - cycle.first + n) % cycle.slots;
}
// A stage's MoE (release config.json, dspark_n_routed_experts and dspark_n_activated_experts):
// its own experts and the experts a row is routed to, the route's weights its scores over their sum times
// TT_DSV41_ROUTE_SCALE as the backbone's. A chip holds TT_DSV41_DRAFT_CHIP_EXPERTS of a stage's experts.
#define TT_DSV41_DRAFT_EXPERTS 128u
#define TT_DSV41_DRAFT_TOP_K 3u
#define TT_DSV41_DRAFT_CHIP_EXPERTS (TT_DSV41_DRAFT_EXPERTS / TT_EP32_CHIPS)
#define TT_DSV41_DRAFT_PLACE_EXPERTS (TT_DSV41_DRAFT_EXPERTS / TT_DSV41_BLOCK_CHIPS)
// The experts a row of a pass on layer slot `slot` is routed to, a route's first ranks.
constexpr uint32_t dsv41_slot_top_k(uint32_t slot) {
    return slot < TT_DSV41_BACKBONE_LAYERS ? TT_DSV41_TOP_K : TT_DSV41_DRAFT_TOP_K;
}
// The experts a block chip scores for a pass on layer slot `slot`: its router tile's first of
// TT_DSV41_ROUTER_EXPERTS. A stage's tile holds zeros past them and its bias row TT_DSV41_ROUTER_PAD_BIAS, so a
// place's candidates are all its own experts.
constexpr uint32_t dsv41_slot_place_experts(uint32_t slot) {
    return slot < TT_DSV41_BACKBONE_LAYERS ? TT_DSV41_ROUTER_EXPERTS : TT_DSV41_DRAFT_PLACE_EXPERTS;
}
#define TT_DSV41_ROUTER_PAD_BIAS -1e30f
// Where a stage's expert `expert` lies among the backbone's TT_DSV41_EXPERTS router slots: its block place's first.
constexpr uint32_t dsv41_stage_router_slot(uint32_t expert) {
    return expert / TT_DSV41_DRAFT_PLACE_EXPERTS * TT_DSV41_ROUTER_EXPERTS + expert % TT_DSV41_DRAFT_PLACE_EXPERTS;
}
// The slot (chip * TT_DSV41_CHIP_EXPERTS + team, as the owners dispatch by) that holds stage expert `expert`'s
// strips: its chip's first teams, a home team an expert. The chip's other teams have no home unit and serve the
// spare units of its experts' rows past theirs (dsv41_deal_chip).
constexpr uint32_t dsv41_draft_expert_slot(uint32_t expert) {
    return expert / TT_DSV41_DRAFT_CHIP_EXPERTS * TT_DSV41_CHIP_EXPERTS + expert % TT_DSV41_DRAFT_CHIP_EXPERTS;
}
// The chip's stage expert whose strips team `team` reads ahead in a draft launch (its base, TtDsv41Bases): its own,
// or for a team with no home unit one of them in turn.
constexpr uint32_t dsv41_draft_team_expert(uint32_t team) {
    return team % TT_DSV41_DRAFT_CHIP_EXPERTS;
}
// A route's rank past its pass's experts a row, in a slot's place: no chip's.
#define TT_DSV41_NO_SLOT 0xFFFFu
static_assert(TT_DSV41_DRAFT_TOP_K <= TT_DSV41_TOP_K && TT_DSV41_DRAFT_EXPERTS % TT_EP32_CHIPS == 0u &&
                  TT_DSV41_DRAFT_CHIP_EXPERTS <= TT_DSV41_CHIP_EXPERTS &&
                  TT_DSV41_DRAFT_PLACE_EXPERTS >= TT_DSV41_TOP_K &&
                  TT_DSV41_DRAFT_PLACE_EXPERTS <= TT_DSV41_ROUTER_EXPERTS &&
                  dsv41_draft_expert_slot(TT_DSV41_DRAFT_EXPERTS - 1u) < TT_DSV41_EXPERTS &&
                  TT_DSV41_NO_SLOT / TT_DSV41_CHIP_EXPERTS >= TT_EP32_CHIPS,
              "a stage's ranks and experts inside the backbone's, a place's own experts filling its candidates");
// The layer slot pass `pass` of a launch from slot `slot` reads everything it reads from: with a stride the slots in
// turn round the first's cycle, its last wrapping to its first (a step's start reads slot 39, its pass f slot
// (39 + f) % 40; a draft step's start slot 42, its pass f slot 40 + (2 + f) % 3); without one the launch's slot at
// every pass. What lies a stride a slot from a base (a pass's strips, a member's sections) is at base +
// dsv41_pass_slot(slot, pass, stride) * stride: with a stride the base is the map's first slot's, without one the
// launch's slot's.
constexpr uint32_t dsv41_pass_slot(uint32_t slot, uint32_t pass, uint32_t stride) {
    return stride ? dsv41_slot_after(slot, pass) : slot;
}
// A launch's passes' slots under a stride, both cycles: the backbone's 40 passes from slot 0 and its step from slot 39
// (a start, the layers' passes, the end), and a draft step from slot 42 (a start, two passes, the end).
constexpr bool dsv41_backbone_passes_cycle() {
    for (uint32_t pass = 0; pass < TT_DSV41_BACKBONE_LAYERS; ++pass) {
        if (dsv41_pass_slot(0u, pass, 1u) != pass || dsv41_pass_slot(39u, pass + 1u, 1u) != pass) {
            return false;
        }
    }
    return dsv41_pass_slot(0u, 40u, 1u) == 0u && dsv41_pass_slot(39u, 0u, 1u) == 39u;
}
static_assert(dsv41_backbone_passes_cycle() && TT_DSV41_DRAFT_STAGES == 3u && dsv41_pass_slot(42u, 0u, 1u) == 42u &&
                  dsv41_pass_slot(42u, 1u, 1u) == 40u && dsv41_pass_slot(42u, 2u, 1u) == 41u &&
                  dsv41_pass_slot(42u, 3u, 1u) == 42u && dsv41_pass_slot(40u, 3u, 1u) == 40u &&
                  dsv41_pass_slot(42u, 3u, 0u) == 42u && dsv41_pass_slot(7u, 3u, 0u) == 7u,
              "a backbone launch's passes stay in slots 0 to 39 and a draft launch's in 40 to 42");
// The layer slot whose router weights and biases router layer `layer` scores under, in a launch of TtDsv41RouterTile's
// `source`: that of pass `layer` + 1, whose rows it routes.
constexpr uint32_t dsv41_router_slot(uint32_t source, uint32_t layer) {
    return dsv41_pass_slot(source & ~TT_DSV41_ROUTER_SOURCE_STRIDE, layer + 1u, source & TT_DSV41_ROUTER_SOURCE_STRIDE);
}
static_assert(TT_DSV41_TABLE_LAYERS <= TT_DSV41_ROUTER_SOURCE_STRIDE &&
              dsv41_router_slot(39u | TT_DSV41_ROUTER_SOURCE_STRIDE, 0u) == 0u && dsv41_router_slot(5u, 3u) == 5u);
// A compressor column job's slabs over its x sections, free once its matmul is done, the chip's compressor
// scanners' coordinates (TtDsv41HubCoords' compress) past them. The stage is a half's most users at the
// fewest rows a user; a job checks its shape's slabs against it (dsv41_compress_stage_fits: each place's chip users
// of the half, a compress piece each).
#define TT_DSV41_COMPRESS_STAGE_ADDR TT_DSV41_MOE_SHARED_X_ADDR
#define TT_DSV41_COMPRESS_STAGE_COORDS_ADDR                                                                            \
    (TT_DSV41_COMPRESS_STAGE_ADDR +                                                                                    \
     TT_DSV41_SHARED_TILE_ROWS / TT_DSV41_MIN_USER_ROWS * dsv41_compress_user_bytes(TT_DSV41_MIN_USER_ROWS))
constexpr bool dsv41_compress_stage_fits(const Dsv41Shape &s) {
#if TT_DSV41_LOWLAT
    return s.homes * dsv41_half_chip_users(s) * dsv41_compress_user_bytes(s.user_rows) <=
#else
    return TT_DSV41_BLOCK_CHIPS * dsv41_half_chip_users(s) * dsv41_compress_user_bytes(s.user_rows) <=
#endif
           TT_DSV41_COMPRESS_STAGE_COORDS_ADDR - TT_DSV41_COMPRESS_STAGE_ADDR;
}
static_assert(TT_DSV41_COMPRESS_STAGE_COORDS_ADDR + TT_DSV41_MAX_CHIP_USERS * 2u <=
                  TT_DSV41_COMPRESS_STAGE_ADDR + 2u * TT_DSV41_ROUTER_SPANS_BYTES &&
              (TT_DSV41_COMPRESS_STAGE_COORDS_ADDR - TT_DSV41_COMPRESS_STAGE_ADDR) / TT_DSV41_BLOCK_CHIPS <=
                  TT_DSV41_PIECE_HEADER_AT &&
              dsv41_compress_stage_fits(dsv41_max_shape()));
static_assert(TT_DSV41_SHARED_TILE_ROWS * 64u <= 2u * TT_DSV41_ROUTER_SPANS_BYTES);
// A compressor column job's rows' x_attn flags (dsv41_owner_attn_flag's: the layer, then the row's sum of squares),
// pulled from its chip's column owners into the stage a q_a job packs its squares through.
#define TT_DSV41_COMPRESS_X_FLAGS_ADDR TT_DSV41_Q_A_SQUARES_STAGE_ADDR
static_assert(TT_DSV41_SHARED_TILE_ROWS * TT_EP32_FLAG_STRIDE <=
              TT_DSV41_Q_A_SQUARES_PASS_ROWS * TT_MVMUL_TILE_DIM * 4u);
#define TT_DSV41_SCAN_SCORES_ROWS (TT_DSV41_SCAN_FACES * 8u)
#define TT_DSV41_SCAN_TOP_ROW TT_DSV41_SCAN_SCORES_ROWS
#define TT_DSV41_SCAN_SECOND_ROW (TT_DSV41_SCAN_TOP_ROW + 8u)
#define TT_DSV41_SCAN_UNIT_ROW (TT_DSV41_SCAN_SECOND_ROW + 8u)
#define TT_DSV41_SCAN_BLOCK_ROW (TT_DSV41_SCAN_UNIT_ROW + 8u)
// The scores slot keeps each 8-row Dst block's first rows, a job's kept rows (dsv41_scan_kept_rows: its spans' rows,
// 4 through two spans at 4 user rows, 6 at three; the MVMUL's other rows are padding): Dst row R's 16 FP32
// at dsv41_scan_slot_row(kept, R).
constexpr uint32_t dsv41_scan_kept_rows(uint32_t spans) {
    return spans > 2u ? 2u * spans : 4u;
}
constexpr uint32_t dsv41_scan_block_bytes(uint32_t kept) {
    return kept * TT_MVMUL_TILE_DIM * 4u;
}
constexpr uint32_t dsv41_scan_slot_row(uint32_t kept, uint32_t row) {
    return row / 8u * dsv41_scan_block_bytes(kept) + row % 8u * TT_MVMUL_TILE_DIM * 4u;
}
constexpr uint32_t dsv41_scan_scores_bytes(uint32_t kept) {
    return (TT_DSV41_SCAN_BLOCK_ROW + 8u) / 8u * dsv41_scan_block_bytes(kept);
}
// A slot's faces (its first TT_DSV41_SCAN_FACES blocks) and its summary rows (the rest, from TT_DSV41_SCAN_TOP_ROW).
constexpr uint32_t dsv41_scan_faces_bytes(uint32_t kept) {
    return TT_DSV41_SCAN_FACES * dsv41_scan_block_bytes(kept);
}
static_assert(dsv41_scan_kept_rows(TT_DSV41_SCAN_SPANS) <= 8u &&
              dsv41_scan_slot_row(4u, TT_DSV41_SCAN_TOP_ROW) == dsv41_scan_faces_bytes(4u) &&
              dsv41_scan_slot_row(6u, TT_DSV41_SCAN_TOP_ROW) == dsv41_scan_faces_bytes(6u));
// A group's slot in L1: its block row, the last, only with block maxima.
constexpr uint32_t dsv41_scan_slot_bytes(uint32_t kept, bool blocks) {
    return dsv41_scan_scores_bytes(kept) - (blocks ? 0u : dsv41_scan_block_bytes(kept));
}
// A spilled group: its slot is packed in a spill stage, where TRISC0 takes its keys before its faces
// go to DRAM. L1 keeps its tops (what a filter needs of its summary rows: each row's two chunks' largest indexed score
// words, then their seconds, [row][chunk]) and with blocks its block maxima after them ([row][block of the group]:
// dsv41_scan_group_block_column's words of its block row).
#define TT_DSV41_SCAN_GROUP_BLOCKS (2u * TT_DSV41_INDEX_CHUNK_KEYS / 8u)
constexpr uint32_t dsv41_scan_tops_bytes(uint32_t kept) {
    return 2u * 2u * kept * 4u;
}
constexpr uint32_t dsv41_scan_spilled_bytes(uint32_t kept, bool blocks) {
    return dsv41_scan_tops_bytes(kept) + (blocks ? kept * TT_DSV41_SCAN_GROUP_BLOCKS * 4u : 0u);
}
// Spilled group g's tops in a segment whose first `held` groups' slots are whole from `scores`.
constexpr uint32_t dsv41_scan_tops_at(uint32_t kept, uint32_t scores, uint32_t held, uint32_t g, bool blocks) {
    return scores + held * dsv41_scan_slot_bytes(kept, blocks) + (g - held) * dsv41_scan_spilled_bytes(kept, blocks);
}
// Held group g's slot in such a segment.
constexpr uint32_t dsv41_scan_slot_at(uint32_t kept, uint32_t scores, uint32_t g, bool blocks) {
    return scores + g * dsv41_scan_slot_bytes(kept, blocks);
}
// A segment's groups' bytes in L1.
constexpr uint32_t dsv41_scan_segment_bytes(uint32_t kept, uint32_t groups, uint32_t held, bool blocks) {
    return held * dsv41_scan_slot_bytes(kept, blocks) + (groups - held) * dsv41_scan_spilled_bytes(kept, blocks);
}
// A user's scan keeps its rows: 4 at its 2 spans, 6 at 3.
static_assert(dsv41_scan_kept_rows(dsv41_index_q_spans(TT_DSV41_MIN_USER_ROWS)) == TT_DSV41_MIN_USER_ROWS &&
              dsv41_scan_kept_rows(dsv41_index_q_spans(TT_DSV41_MAX_USER_ROWS)) == TT_DSV41_MAX_USER_ROWS);
#define TT_DSV41_SCAN_GROUP_BYTES (2u * TT_DSV41_INDEX_CHUNK_BYTES)
#define TT_DSV41_SCAN_RING_GROUPS 8u
#define TT_DSV41_SELECT_CHIP_MAXIMA (TT_DSV41_SELECTED_TILES * TT_MVMUL_TILE_DIM / TT_DSV41_BLOCK_CHIPS)
#define TT_DSV41_SELECT_COLLECTS (2u * TT_DSV41_SCAN_SPANS)
static_assert(TT_DSV41_POSITIONS_PIECE_ROWS == TT_DSV41_SELECT_COLLECTS, "a scanner's collects of a home in a piece");
// The collects' lines, then a pad line of least FP32 keys (0xFFFFFFFF) for an entries slot's empty half.
#define TT_DSV41_SELECT_PAD_AT (16u * TT_DSV41_SELECT_COLLECTS)
#define TT_DSV41_SELECT_PAD_BYTES (TT_DSV41_SCAN_FACES * TT_MVMUL_TILE_DIM * 4u)
#define TT_DSV41_SELECT_LINES (TT_DSV41_SELECT_PAD_AT + TT_DSV41_SELECT_PAD_BYTES)
#define TT_DSV41_SELECT_SOURCES 32u
// Whether a user's shard of `groups` groups sends its chunks' second largest keys to its collects as well as their
// maxima (a segment's and a source's key_kind TT_DSV41_SELECT_KEYS_SECONDS): each a distinct entry, so a heap of
// TT_DSV41_SELECT_CHIP_MAXIMA of them still bounds that many entries. With few chunks the maxima alone leave tau_s at
// about the shard's worst chunk's (19% of a 64-chunk shard's entries survive, 4% with the seconds); with many the
// seconds tighten little and cost TRISC0.
constexpr bool dsv41_select_seconds(uint32_t groups) {
    return 2u * groups < 4u * TT_DSV41_SELECT_CHIP_MAXIMA;
}
// A shard's pairs of `groups` groups, the last maybe one group.
constexpr uint32_t dsv41_select_pairs(uint32_t groups) {
    return (groups + 1u) / 2u;
}
// A segment's and a source's keys (`key_kind`): a pair of groups' slot a row holds its chunks' maxima, then their
// second largest keys (SECONDS), then with the block select their floors, a 16 B line each (two keys of each group); or
// every entry's score (ENTRIES, without the block select: each group's 64 raw FP32 scores of the row, its
// faces' in order, sent from the scores; an even last group's odd half the pad line's), whose collect's tau_s is the
// exact 64th best on the SFPU in FP32 mode.
#define TT_DSV41_SELECT_KEYS_MAXIMA 0u
#define TT_DSV41_SELECT_KEYS_SECONDS 1u
#define TT_DSV41_SELECT_KEYS_ENTRIES 2u
// The keys TRISC0 stages a row of a group (its maxima, seconds and floors).
#define TT_DSV41_SELECT_SLOT_KEYS 6u
constexpr uint32_t dsv41_select_key_lines(uint32_t kind) {
    return kind == TT_DSV41_SELECT_KEYS_ENTRIES ? 2u * TT_DSV41_SELECT_PAD_BYTES / 16u
                                                : (kind == TT_DSV41_SELECT_KEYS_SECONDS ? 2u : 1u);
}
constexpr uint32_t dsv41_select_slot_bytes(uint32_t kind, bool blocks) {
    return 16u * dsv41_select_key_lines(kind) + (blocks ? 16u : 0u);
}
// A slot as its scanner's TRISC0 stages it: its slot, but for entries only the pair's chunk maxima line, which the
// filter skips chunks by (the entries go from the scores).
constexpr uint32_t dsv41_select_staged_bytes(uint32_t kind, bool blocks) {
    return kind == TT_DSV41_SELECT_KEYS_ENTRIES ? 16u : dsv41_select_slot_bytes(kind, blocks);
}
// A step user's keys of `groups` groups, its last maybe masked whole, so that its others give a
// shard's TT_DSV41_SELECT_CHIP_MAXIMA keys: every entry's up to 16 (at most 1,024 a shard's row), else the chunks'
// keys.
#define TT_DSV41_SELECT_CHUNK_GROUPS (TT_DSV41_SELECT_CHIP_MAXIMA / 4u)
constexpr uint32_t dsv41_select_step_keys(uint32_t groups) {
    if (groups <= TT_DSV41_SELECT_CHUNK_GROUPS) {
        return TT_DSV41_SELECT_KEYS_ENTRIES;
    }
    return dsv41_select_seconds(groups) ? TT_DSV41_SELECT_KEYS_SECONDS : TT_DSV41_SELECT_KEYS_MAXIMA;
}
#define TT_DSV41_SELECT_SHARD_SURVIVORS 512u
// A home collect's result: its TT_DSV41_SELECT_TOP positions (the places' above the edge at their offsets, then
// the edge's need), its line, its units' flags as staged, the places' edge entries ((position, key) at
// their offsets; room for every survivor of the row, its 8 regions' at most, so a clustered edge bucket always fits),
// then place q's line {nonce, above_at | above << 16, edge_at | ties << 16, row}.
#define TT_DSV41_SELECT_HOME_EDGE (TT_DSV41_BLOCK_CHIPS * TT_DSV41_SELECT_SHARD_SURVIVORS)
static_assert(TT_DSV41_SELECT_HOME_EDGE <= 0xFFFFu, "a place line's edge offset is 16 bits");
#define TT_DSV41_SELECT_HOME_EDGES_AT (TT_DSV41_SELECT_TOP * 4u + 16u + 16u * (TT_DSV41_ROW_UNITS - 1u))
#define TT_DSV41_SELECT_HOME_LINES_AT (TT_DSV41_SELECT_HOME_EDGES_AT + 8u * TT_DSV41_SELECT_HOME_EDGE)
#define TT_DSV41_SELECT_HOME_TOP_BYTES (TT_DSV41_SELECT_HOME_LINES_AT + 16u * TT_DSV41_BLOCK_CHIPS)
// A collect's emit run: its line (the place's line above), its `above` positions from byte 16 + 4 (above_at %
// 4), then its `ties` edge entries from the next 16 B line on + 8 (edge_at % 2), so that each block lands at the home's
// offsets as the NoC keeps them (mod 16).
constexpr uint32_t dsv41_emit_edges_at(uint32_t above_at, uint32_t above) {
    return 16u + (4u * (above_at % 4u + above) + 15u) / 16u * 16u;
}
constexpr uint32_t dsv41_emit_run_bytes(uint32_t above_at, uint32_t above, uint32_t edge_at, uint32_t ties) {
    return dsv41_emit_edges_at(above_at, above) + (8u * (edge_at % 2u + ties) + 15u) / 16u * 16u;
}
// A run's bytes at most for a collect that holds `keep` entries: each an edge entry, behind the offsets' pads.
constexpr uint32_t dsv41_emit_run_most(uint32_t keep) {
    return 8u * keep + 48u;
}
static_assert(dsv41_emit_run_bytes(3u, 0u, 1u, 512u) == dsv41_emit_run_most(512u) &&
              dsv41_emit_run_bytes(3u, 512u, 1u, 0u) <= dsv41_emit_run_most(512u));
#define TT_DSV41_SELECT_PARTS 2u
// The pairs of groups (groups 2 pair and 2 pair + 1) filter part `part` takes of a segment of `groups` groups, the
// first `held` whole: pairs first, first + step, ... below end. Part p takes pairs p, p + 2, ... of one that does not
// spill; of one that does, part 0 (BRISC's, which reads spilled faces back) the pairs with a spilled group, and part 1
// the held pairs.
struct Dsv41SelectPairs {
    uint32_t first;
    uint32_t step;
    uint32_t end;
};
constexpr Dsv41SelectPairs dsv41_select_part_pairs(uint32_t part, uint32_t held, uint32_t groups) {
    const uint32_t pairs = (groups + 1u) / 2u, whole = held / 2u;
    if (held == groups) {
        return {part, TT_DSV41_SELECT_PARTS, pairs};
    }
    return part == 0u ? Dsv41SelectPairs{whole, 1u, pairs} : Dsv41SelectPairs{0u, 1u, whole};
}
#define TT_DSV41_SELECT_TOP (TT_DSV41_SELECTED_TILES * TT_MVMUL_TILE_DIM)
#define TT_DSV41_SELECT_BUCKETS 256u
#define TT_DSV41_SELECT_THROUGH_COLLECT 1u
#define TT_DSV41_SELECT_THROUGH_TOP 2u
#define TT_DSV41_SELECT_COUNTS_BYTES (2u * TT_DSV41_SELECT_BUCKETS)
#define TT_DSV41_SELECT_HISTOGRAM_BYTES (TT_DSV41_SELECT_COUNTS_BYTES + 16u)
#define TT_DSV41_SELECT_EXCHANGE_BYTES                                                                                 \
    (16u * (TT_DSV41_BLOCK_CHIPS + 2u) + 2u * TT_DSV41_BLOCK_CHIPS * TT_DSV41_SELECT_HISTOGRAM_BYTES)
#define TT_DSV41_SELECT_EDGE 64u
#define TT_DSV41_SELECT_BLOCKS 2048u
#define TT_DSV41_SELECT_SHARD_BLOCKS 1536u
#define TT_DSV41_SELECT_BLOCK_EDGE 256u
#define TT_DSV41_SELECT_BLOCK_RESULT_BYTES (TT_DSV41_SELECT_BLOCK_EDGE * 8u + 16u * (TT_DSV41_BLOCK_CHIPS + 1u))
static_assert(TT_DSV41_SELECT_BLOCK_EDGE * 8u <= TT_DSV41_SELECT_TOP * 4u + TT_DSV41_SELECT_EDGE * 8u,
              "a block collect's edge entries fit the scratch's staging");
#define TT_DSV41_SELECT_RESULT_BYTES                                                                                   \
    (TT_DSV41_SELECT_TOP * 4u + TT_DSV41_SELECT_EDGE * 8u + 16u * (TT_DSV41_BLOCK_CHIPS + 1u))
#define TT_DSV41_SELECT_SCRATCH_BYTES                                                                                  \
    (TT_DSV41_SELECT_COLLECTS * TT_DSV41_SELECT_COUNTS_BYTES + TT_DSV41_SELECT_TOP * 4u + TT_DSV41_SELECT_EDGE * 8u +  \
     32u)
// A scanner's filter pool (a job's pool_survivors entries, even): its tops' line {part 0's top, part 1's}, the entries
// each part has reserved from its end, then the entries. Part 0 appends its segment rows' survivors up from the first
// entry and part 1 down from the last, a row's run contiguous; a part reserves TT_DSV41_SELECT_POOL_AHEAD entries past
// what it has staged before it filters a chunk row (at most TT_DSV41_SELECT_CHUNK_MOST survivors, its run's pad among
// them), and fails where its top would pass the other's (dsv41_select_reserve). So the room is hard at the parts' sum
// and free below it: a pool of dsv41_select_pool_room(n) entries holds any n survivors (padding included), however
// they fall over its segment rows and parts.
#define TT_DSV41_SELECT_CHUNK_MOST (TT_DSV41_INDEX_CHUNK_KEYS + 1u)
#define TT_DSV41_SELECT_POOL_AHEAD 48u
static_assert(TT_DSV41_SELECT_POOL_AHEAD >= TT_DSV41_SELECT_CHUNK_MOST && TT_DSV41_SELECT_POOL_AHEAD % 2u == 0u &&
              TT_DSV41_SCAN_GROUP_BLOCKS < TT_DSV41_SELECT_CHUNK_MOST);
constexpr uint32_t dsv41_select_pool_room(uint32_t survivors) {
    return survivors + TT_DSV41_SELECT_PARTS * TT_DSV41_SELECT_POOL_AHEAD;
}
// On decode's images a step scanner's pool holds whatever its rows stage (dsv41_fw.cpp, dsv41_select_turn). A
// part's run of a row is cut back to its best region_keep entries once it holds dsv41_select_cut_at of them: no other
// entry of it is among the best its collect keeps of the shard. And a part that finds no room turns its end: it waits
// until its finished rows' collectors have pulled them and starts at its end's first entry again, its row's run
// moved there, its turns counted in the tops' line's third and fourth words. A part's top leaves the other
// dsv41_select_part_room entries, so the other's row fits behind its own turn; a scanner's TRISC0 takes flags and
// collects in one loop, so no collector waits for its own filters; and a chip's scanners take their rows in one
// order (a plan's deal, block users rising), so the first row not yet pulled is one every source finishes. A user's
// new entries' segment, a job's last, is of that order on no scanner: its rows are filtered first, under a floor no
// turn gives back, and wait for nothing. A pool of fewer than two parts' rooms, each with the new entries' rows,
// does not turn and fails by name as before.
constexpr uint32_t dsv41_select_cut_at(uint32_t keep) {
    return keep + TT_DSV41_SELECT_POOL_AHEAD;
}
constexpr uint32_t dsv41_select_part_room(uint32_t keep) {
    return dsv41_select_cut_at(keep) + TT_DSV41_SELECT_CHUNK_MOST + TT_DSV41_SELECT_POOL_AHEAD;
}
// A prefill image's pool does not turn. On a launch's scanner a part's run of a row is cut where the part reserves
// (dsv41_fw.cpp, dsv41_select_room): it reserves past fewer than dsv41_select_cut_at entries, and past no more than
// its segment's `groups` groups hold, so the run and its reservation hold no more than this many, and a pool of this
// many a part a segment row holds whatever its rows stage.
constexpr uint32_t dsv41_select_run_room(uint32_t keep, uint32_t groups) {
    const uint32_t cut = dsv41_select_cut_at(keep), all = groups * 2u * TT_DSV41_INDEX_CHUNK_KEYS;
    return (all < cut ? all : cut) + TT_DSV41_SELECT_POOL_AHEAD;
}
#define TT_DSV41_SELECT_POOL_TURNS_AT 8u
#define TT_DSV41_SELECT_POOL_ENTRIES_AT 16u
constexpr uint32_t dsv41_select_pool_bytes(uint32_t room) {
    return TT_DSV41_SELECT_POOL_ENTRIES_AT + 8u * room;
}
// A segment row's most entries in its scanner's pool: its collect's region (padding included, or the region fails
// first), or its `groups` groups' every entry and a pad a part.
constexpr uint32_t dsv41_select_row_most(uint32_t groups) {
    const uint32_t all = groups * 2u * TT_DSV41_INDEX_CHUNK_KEYS + TT_DSV41_SELECT_PARTS;
    return all < TT_DSV41_SELECT_SHARD_SURVIVORS ? all : TT_DSV41_SELECT_SHARD_SURVIVORS;
}
// A segment row's lines (row_lines_addr, [kind][segment][row]): its parts' control lines {its run's first entry in
// the pool, count, nonce once filtered}, its flag line's stage, then its pulled line (its collector's copy of the flag
// line once it has read the row's parts).
#define TT_DSV41_SELECT_ROW_FLAG_AT (16u * TT_DSV41_SELECT_PARTS)
#define TT_DSV41_SELECT_ROW_PULLED_AT (TT_DSV41_SELECT_ROW_FLAG_AT + 16u)
#define TT_DSV41_SELECT_ROW_LINES_BYTES (TT_DSV41_SELECT_ROW_PULLED_AT + 16u)
// The room a tile's first TT_EP32_ERROR_SELECT_CAPACITY passed, in the 16 B after its result (no dsv41 job's atomic
// returns there): the scan job's nonce (the launch's plus its pass), what was needed and the room. A filter's need is
// the parts' reservations at the chunk that passed the pool, so a lower bound.
#define TT_DSV41_SELECT_OVER_ADDR TT_EP32_COUNT_RESULT_ADDR
enum TtDsv41SelectRoom : uint8_t {
    // A scanner's filter pool: `item` the segment row ([kind][segment][row]) whose part found the parts' tops
    // (`needed`) past the pool's entries.
    TT_DSV41_SELECT_ROOM_POOL = 1u,
    TT_DSV41_SELECT_ROOM_SHARD = 2u,     // A collect's region: `item` its block row, `part` its shard.
    TT_DSV41_SELECT_ROOM_BUCKET = 3u,    // A key past round 0's buckets: `item` the collect, the key against the bound.
    TT_DSV41_SELECT_ROOM_EDGE = 4u,      // An owner's edge entries: `item` the collect.
    TT_DSV41_SELECT_ROOM_THRESHOLD = 5u, // A block row's threshold needing none of its edge's `room` entries.
    TT_DSV41_SELECT_ROOM_EMIT = 6u,      // A scanner's emit runs' bytes: `item` the collect that passed them.
    TT_DSV41_SELECT_ROOM_READ = 7u, // An exact tau_s's read area, in cells: `item` its block row, `part` its shard.
};
// The count a tile's first TT_EP32_ERROR_SELECT_SHORT found short, in the same record (TtDsv41SelectOver): its
// room_kind, `item` the collect's block row, `part` its shard, `room` what was held against `needed`; a pair of
// counts is its first in the high 16 bits.
enum TtDsv41SelectShort : uint8_t {
    TT_DSV41_SELECT_SHORT_MAXIMA = 16u, // A shard's chunk maxima, fewer than a heap's: no tau_s.
    TT_DSV41_SELECT_SHORT_ROUND = 17u,  // The shards' round histograms' entries, fewer than the row's top.
    TT_DSV41_SELECT_SHORT_SWAP = 18u,   // The places' swap lines' entries, fewer than the row's top.
    TT_DSV41_SELECT_SHORT_REGION = 19u, // A region's entries above the edge and in it, not its swap line's.
    TT_DSV41_SELECT_SHORT_TIES = 20u,   // A home's edge entries in its finer histogram, fewer than its need.
    TT_DSV41_SELECT_SHORT_STASH = 21u,  // A home's edge entries above its last bucket and in it, not the histogram's.
    TT_DSV41_SELECT_SHORT_HOME = 22u,   // The places' lines' entries above the edge and in it, not the row's top.
    // A wait of the select that stood too long (decode's alone): the line waited for by item and part, what stood
    // there.
    TT_DSV41_SELECT_WAIT_READY = 32u,  // A scanner's ready line, read from its tile (item: its coordinates).
    TT_DSV41_SELECT_WAIT_KTH = 33u,    // BRISC's tau_s of the keys counted in.
    TT_DSV41_SELECT_WAIT_TURN = 34u,   // A filter part's pool turning: segment row `item`'s pulled line, part `part`.
    TT_DSV41_SELECT_WAIT_TAU = 35u,    // Segment row `item`'s tau line.
    TT_DSV41_SELECT_WAIT_FLAGS = 36u,  // The collects of mask `item` short of a source's flag, the rows unsent beside.
    TT_DSV41_SELECT_WAIT_SWAP = 37u,   // Place `part`'s swap piece `item`'s flag on the chip's router tile.
    TT_DSV41_SELECT_WAIT_HOME = 38u,   // Block row `item`'s home's positions line of place `part`.
    TT_DSV41_SELECT_WAIT_PULLED = 39u, // Segment row `item`'s pulled line, its collector's.
    TT_DSV41_SELECT_WAIT_ACKS = 40u,   // The select's writes' acknowledgements at its end.
};
struct TtDsv41SelectOver {
    uint8_t room_kind;
    uint8_t part;
    uint16_t item;
    uint32_t nonce;
    uint32_t needed;
    uint32_t room;
};
static_assert(sizeof(TtDsv41SelectOver) == TT_EP32_ENDS_ADDR - TT_DSV41_SELECT_OVER_ADDR);

// FP32 bits as an unsigned key in the numbers' order, never 0 for a number.
constexpr uint32_t dsv41_order_key(uint32_t bits) {
    return bits ^ (uint32_t(int32_t(bits) >> 31) | 0x80000000u);
}

constexpr uint32_t dsv41_order_bits(uint32_t key) {
    return key & 0x80000000u ? key & 0x7FFFFFFFu : ~key;
}

// The block row's column of chunk c's block b: chunk 0's blocks in lanes 3 and 7 of each tile's windows, chunk 1's
// rotated a lane on to lanes 4 and 0; a face's blocks in the even columns, the second face's in the odd.
constexpr uint32_t dsv41_scan_block_column(uint32_t c, uint32_t b) {
    return (c ? 8u - 8u * (b & 1u) : 6u + 8u * (b & 1u)) + (b >> 1);
}

// The block row's column of chunk c's floor, the least of its blocks (again 8 columns on).
constexpr uint32_t dsv41_scan_floor_column(uint32_t c) {
    return 2u + 2u * c;
}

// The block row's column of a group's block k (its first chunk's four, then its second's).
constexpr uint32_t dsv41_scan_group_block_column(uint32_t k) {
    return dsv41_scan_block_column(k / 4u, k % 4u);
}

// The block row's four columns holding neither: the second face's lanes 1, 2, 5 and 6.
constexpr uint32_t dsv41_scan_spare_column(uint32_t i) {
    return 2u * (1u + i + 2u * (i / 2u)) + 1u;
}

// A chunk row's key from its largest indexed score: the order key with the index's 5 bits cleared, never above the
// largest score's.
constexpr uint32_t dsv41_chunk_key(uint32_t top) {
    return dsv41_order_key(top) & ~31u;
}
static_assert(TT_DSV41_INDEX_CHUNK_BYTES == 2304u && TT_DSV41_SCAN_SLOT_ROWS == TT_DSV41_ATTN_HALF_ROWS &&
              TT_DSV41_SCAN_SPAN_BYTES % 64u == 0u);
#define TT_EP32_KIND_DSV41_SCAN 52u
static_assert(TT_EP32_KIND_DSV41_SCAN == TT_EP32_KIND_DSV41_O_REPACK + 1u);
struct TtDsv41ScanSegment {
    uint32_t q_addr;
    uint32_t w_addr;
    uint32_t keys_addr;
    uint16_t groups;
    uint16_t key_kind;
    uint32_t scores_addr;
    uint32_t first_position;
    uint32_t chunk_stride;
    uint32_t pinned;
    // Its first `held` groups' slots whole at scores_addr; the rest spilled (dsv41_scan_tops_at), their faces at
    // spill_addr on the job's spill_coord, dsv41_scan_faces_bytes a group.
    uint32_t held;
    uint32_t spill_addr;
    // With a mask_addr (its TtDsv41ScanMask), its last groups masked (dsv41_scan_mask_group) before TRISC0
    // forwards it.
    uint32_t mask_addr;
    // Its first group among its user's shard's; TT_DSV41_SCAN_NEW_GROUP for a ring job's last segment, its user's new
    // entries: one group in L1 at keys_addr (the compress job's new keys its first chunk's first entries,
    // the first at position first_position), scanned once the run and the job are done, its mask the member's (row r
    // sees entry e when (e + 1) ratio <= its position + 1). Segments are packed, and what follows them must stay 16 B
    // aligned.
    uint32_t first_group;
};
#define TT_DSV41_SCAN_NEW_GROUP 0xFFFFFFFFu
// Index K pages (a user's shard, paged as the main KV is): a page TT_DSV41_INDEX_PAGE_GROUPS groups (two chunks each),
// its chunk k on channel (the page word's + k) % 8, TT_DSV41_INDEX_PAGE_BYTES a channel at the word's address (64 B
// aligned).
#define TT_DSV41_INDEX_PAGE_GROUPS 16u
#define TT_DSV41_INDEX_PAGE_BYTES (2u * TT_DSV41_INDEX_PAGE_GROUPS / 8u * TT_DSV41_INDEX_CHUNK_BYTES)
static_assert(2u * TT_DSV41_INDEX_PAGE_GROUPS % 8u == 0u && TT_DSV41_INDEX_PAGE_BYTES % 64u == 0u);
constexpr TtDsv41DramChunk dsv41_index_page_chunk(uint32_t page, uint32_t k) {
    return {(page + k) % 8u, (page & ~63u) + k % (2u * TT_DSV41_INDEX_PAGE_GROUPS) / 8u * TT_DSV41_INDEX_CHUNK_BYTES};
}
// The pages `groups` groups from a user's group `first` lie on, and their list's bytes in a descriptor.
constexpr uint32_t dsv41_scan_list_pages(uint32_t first, uint32_t groups) {
    return (first % TT_DSV41_INDEX_PAGE_GROUPS + groups + TT_DSV41_INDEX_PAGE_GROUPS - 1u) / TT_DSV41_INDEX_PAGE_GROUPS;
}
constexpr uint32_t dsv41_scan_list_bytes(uint32_t first, uint32_t groups) {
    return (dsv41_scan_list_pages(first, groups) * 4u + 15u) & ~15u;
}
// A segment's last `groups` groups' visible entries: row r's from position lo below hi[r].
struct TtDsv41ScanMask {
    uint32_t lo;
    uint32_t hi[TT_DSV41_MAX_USER_ROWS];
    uint32_t groups;
};
static_assert(sizeof(TtDsv41ScanSegment) % 16u == 0u && sizeof(TtDsv41ScanMask) % 16u == 0u);
// A masked entry's score: the least finite FP32.
#define TT_DSV41_SCAN_MASKED 0xFF7FFFFFu

// What an index layer takes from a user's position, each one rule for the host's writer and
// for the member that derives it from its chip's positions words in a looped launch (TT_DSV41_STEP_LOOP), a user alone
// on its stream.
// An index group's entries: two chunks a chip of the block.
#define TT_DSV41_GROUP_ENTRIES (TT_DSV41_BLOCK_CHIPS * 2u * TT_DSV41_INDEX_CHUNK_KEYS)
// The entries `rows` rows from `position` complete at `ratio` (1 or 2): the first and how many, a compress job's new
// index keys.
struct Dsv41NewKeys {
    uint32_t entry, keys;
};
constexpr Dsv41NewKeys dsv41_rows_new_keys(uint32_t position, uint32_t rows, uint32_t ratio) {
    return {position / ratio, (position + rows) / ratio - position / ratio};
}
// The index K chunks those keys touch (one or two), and whether their chunk i lies in the shard of `place`.
constexpr uint32_t dsv41_new_key_chunks(const Dsv41NewKeys &n) {
    return (n.entry % TT_DSV41_INDEX_CHUNK_KEYS + n.keys - 1u) / TT_DSV41_INDEX_CHUNK_KEYS + 1u;
}
constexpr bool dsv41_new_chunk_here(const Dsv41NewKeys &n, uint32_t i, uint32_t place) {
    return n.keys != 0u && i < dsv41_new_key_chunks(n) &&
           (n.entry / TT_DSV41_INDEX_CHUNK_KEYS + i) % TT_DSV41_BLOCK_CHIPS == place;
}
// A user's entries a scan set holds at a step from `position`: a source's own set (`appends`) those before the step,
// the Reindex set the step's new ones too.
constexpr uint32_t dsv41_set_entries(uint32_t position, uint32_t rows, uint32_t ratio, bool appends) {
    return (position + (appends ? 0u : rows)) / ratio;
}
// A segment's mask over its `groups` groups from its user's group `first_group`: row r of a user at `position` sees
// the set's `entries` entries below hi[r], every one in a source's own set (the step's new ones are its made
// segment's), those its position completes in the Reindex set. `groups` 0: no group of the segment is masked.
constexpr TtDsv41ScanMask dsv41_scan_mask(uint32_t position, uint32_t ratio, uint32_t entries, bool appends,
                                          uint32_t first_group, uint32_t groups) {
    TtDsv41ScanMask m{};
    for (uint32_t r = 0; r < TT_DSV41_MAX_USER_ROWS; ++r) {
        const uint32_t seen = (position + r + 1u) / ratio;
        m.hi[r] = appends || seen > entries ? entries : seen;
    }
    const uint32_t whole = m.hi[0] / TT_DSV41_GROUP_ENTRIES, first = first_group > whole ? first_group : whole;
    m.groups = first_group + groups > first ? first_group + groups - first : 0u;
    return m;
}
// A scanner's segment's page list's bytes in its descriptor (none for its new entries' segment), its masks' slots
// following its segments' lists, a slot a segment.
constexpr uint32_t dsv41_segment_list_bytes(uint32_t first_group, uint32_t groups) {
    return first_group == TT_DSV41_SCAN_NEW_GROUP ? 0u : dsv41_scan_list_bytes(first_group, groups);
}
// A compress job's new keys' chunk i: its shard's place, its chunk there and that chunk's index page, the same page
// of the user on each of the block's chips.
struct Dsv41NewChunk {
    uint32_t place, chunk, page;
};
constexpr Dsv41NewChunk dsv41_new_chunk(uint32_t entry, uint32_t i) {
    const uint32_t g = entry / TT_DSV41_INDEX_CHUNK_KEYS + i, chunk = g / TT_DSV41_BLOCK_CHIPS;
    return {g % TT_DSV41_BLOCK_CHIPS, chunk, chunk / (2u * TT_DSV41_INDEX_PAGE_GROUPS)};
}
// The YaRN table's position of the entry a row at position p completes at `ratio`: its group's first token's.
constexpr uint32_t dsv41_entry_rope_position(uint32_t p, uint32_t ratio) {
    return p + 1u - ratio;
}
static_assert(dsv41_rows_new_keys(7u, 4u, 2u).entry == 3u && dsv41_rows_new_keys(7u, 4u, 2u).keys == 2u &&
              dsv41_rows_new_keys(8u, 4u, 2u).entry == 4u && dsv41_rows_new_keys(8u, 6u, 2u).keys == 3u &&
              dsv41_rows_new_keys(9u, 4u, 1u).entry == 9u && dsv41_rows_new_keys(9u, 4u, 1u).keys == 4u &&
              dsv41_scan_mask(1030u, 2u, 515u, true, 0u, 2u).groups == 1u &&
              dsv41_scan_mask(1024u, 2u, 512u, true, 0u, 2u).groups == 1u &&
              dsv41_scan_mask(1024u, 2u, 512u, true, 0u, 1u).groups == 0u);

// A group's slot with its masked entries (TtDsv41ScanMask `m`, of `rows` rows) at TT_DSV41_SCAN_MASKED and its rows'
// chunk tops, seconds and unit maxima again (as TRISC2's SFPU makes them): `row(k)` slot row k's 16 words, chunk c's
// entry i at face 2 c + i / 16, lane i % 16, position `position` + c `stride` + i. A chunk a row sees whole is left
// alone, and so is a summary whose entry stays visible. With `blocks` a masked chunk's blocks holding a masked entry
// and its floor again too, the block row's spare columns 0 (windows over entries no row may see).
template<class Row>
constexpr void dsv41_scan_mask_group(Row row, const TtDsv41ScanMask &m, uint32_t rows, uint32_t position,
                                     uint32_t stride, bool blocks) {
    constexpr uint32_t n = TT_DSV41_INDEX_CHUNK_KEYS;
    const auto stored = [](uint32_t x) { return x & 0x7F800000u ? x : 0u; };
    const auto larger = [](uint32_t a, uint32_t b) { return dsv41_order_key(b) > dsv41_order_key(a) ? b : a; };
    const auto lesser = [](uint32_t a, uint32_t b) { return dsv41_order_key(b) < dsv41_order_key(a) ? b : a; };
    const auto clamp = [](uint32_t p, uint32_t base) { return p <= base ? 0u : p - base < n ? p - base : n; };
    for (uint32_t c = 0; c < 2u; ++c) {
        const uint32_t base = position + c * stride, lo = clamp(m.lo, base);
        for (uint32_t r = 0; r < rows; ++r) {
            const uint32_t end = clamp(m.hi[r], base), hi = end < lo ? lo : end;
            if (lo == 0u && hi == n) {
                continue;
            }
            auto *face0 = row(2u * c * 8u + r);
            auto *face1 = row((2u * c + 1u) * 8u + r);
            const auto word = [&](uint32_t i) { return (i < 16u ? face0 : face1) + i % 16u; };
            const auto indexed = [&](uint32_t i) { return (*word(i) & ~31u) | i; };
            const auto visible = [&](uint32_t x) { return x != 0u && (x & 31u) >= lo && (x & 31u) < hi; };
            for (uint32_t i = 0; i < lo; ++i) {
                *word(i) = TT_DSV41_SCAN_MASKED;
            }
            for (uint32_t i = hi; i < n; ++i) {
                *word(i) = TT_DSV41_SCAN_MASKED;
            }
            auto *top = row(TT_DSV41_SCAN_TOP_ROW + r);
            auto *second = row(TT_DSV41_SCAN_SECOND_ROW + r);
            auto *unit = row(TT_DSV41_SCAN_UNIT_ROW + r);
            if (!visible(top[c]) || !visible(second[c])) {
                // The two largest of the visible entries and the two first masked ones (a masked entry's order is its
                // index's).
                uint32_t best = 0, next = 0, best_key = 0, next_key = 0;
                const auto take = [&](uint32_t i) {
                    const uint32_t x = indexed(i), key = dsv41_order_key(x);
                    if (key > best_key) {
                        next = best;
                        next_key = best_key;
                        best = x;
                        best_key = key;
                    } else if (key > next_key) {
                        next = x;
                        next_key = key;
                    }
                };
                const uint32_t m0 = lo ? 0u : hi, m1 = lo > 1u ? 1u : lo ? hi : hi + 1u;
                take(m0);
                if (m1 < n) {
                    take(m1);
                }
                for (uint32_t i = lo; i < hi; ++i) {
                    take(i);
                }
                for (uint32_t j = c; j < 16u; j += 2u) {
                    top[j] = stored(best);
                    second[j] = stored(next);
                }
            }
            for (uint32_t j = 0; j < 16u; j += 2u) {
                if (lo == hi) {
                    unit[j + c] = (TT_DSV41_SCAN_MASKED & ~31u) | j;
                } else if (!visible(unit[j + c])) {
                    unit[j + c] =
                        stored(larger(larger(indexed(j), indexed(j + 1u)), larger(indexed(16u + j), indexed(17u + j))));
                }
            }
            if (!blocks) {
                continue;
            }
            auto *block = row(TT_DSV41_SCAN_BLOCK_ROW + r);
            uint32_t floor = 0x7F7FFFFFu;
            for (uint32_t b = 0; b < n / 8u; ++b) {
                auto *at = block + dsv41_scan_block_column(c, b);
                if (lo > 8u * b || hi < 8u * b + 8u) {
                    uint32_t best = TT_DSV41_SCAN_MASKED;
                    for (uint32_t i = 8u * b; i < 8u * b + 8u; ++i) {
                        best = larger(best, *word(i));
                    }
                    *at = stored(best);
                }
                floor = lesser(floor, *at);
            }
            block[dsv41_scan_floor_column(c)] = floor;
            block[dsv41_scan_floor_column(c) + 8u] = floor;
            for (uint32_t i = 0; i < 4u; ++i) {
                block[dsv41_scan_spare_column(i)] = 0u;
            }
        }
    }
}
struct TtDsv41SelectSend {
    uint32_t collector;
    uint32_t slots_addr;
    uint32_t count_addr;
    uint32_t flag_addr;
};
struct TtDsv41SelectSource {
    uint32_t slots_addr;
    uint32_t count_addr;
    uint16_t groups;
    uint16_t key_kind;
    uint32_t source;
    uint32_t tau_addr;
    uint32_t pools_addr;  // its survivors_addr
    uint32_t pulled_addr; // its segment row's pulled line
    // For a chunk collect's exact tau_s (with a kth_addr, dsv41_select_exact): the segment's scores on `source`, its
    // first `held` groups' slots there and the rest's faces at spill_addr on DRAM channel spill_channel (written once
    // the source's spill line, spill_line_addr there, shows the job's nonce), and the collect's row of the segment's.
    // Prefill's leaf sets these and a kth_addr for its chunk collects, every group held. A collect of 64 chunks costs
    // about 8 us of reads and 3.8 us on the SFPU.
    uint32_t scores_addr;
    uint32_t spill_addr;
    uint32_t spill_line_addr;
    uint16_t held;
    uint8_t spill_channel;
    uint8_t row;
};
struct TtDsv41Survivor {
    uint32_t position;
    uint32_t key;
};
struct TtDsv41SelectPeer {
    uint32_t collector;
    uint32_t exchange_addr;
};
#define TT_DSV41_SELECT_LINES_IN_AT 64u
struct TtDsv41ScanCollect {
    uint32_t sources_addr;
    uint32_t sources;
    uint32_t tau_addr;
    uint32_t peers_addr;
    uint32_t shard;
    uint32_t survivors_addr;
    uint32_t selector;
    uint32_t selector_addr;
    uint32_t blocks;
    uint32_t twin;
    uint32_t lines_addr;
    uint32_t out_coord;
    uint32_t out_addr;
    uint16_t row;
    uint16_t home;
    uint32_t home_addr;
    // A home collect's row's units' tiles, which take its top's slices (dsv41_select_home_units); all 0 where the top
    // stays in its result for the scanner's own job to take (prefill's, whose row's units are on another chip).
    uint16_t units[TT_DSV41_ROW_UNITS - 1u];
    uint16_t late;
};
struct TtDsv41ScanJob {
    uint32_t nonce;
    uint32_t start;
    uint32_t kind;
    uint32_t passes;
    uint32_t spans;
    uint32_t segments_addr;
    uint32_t segments;
    uint32_t d_addr;
    uint32_t d_groups;
    uint32_t ring_addr;
    uint32_t ring_groups;
    uint32_t cycles_addr;
    uint32_t coord[8];
    uint32_t staged_addr;
    uint32_t taus_addr;
    uint32_t survivors_addr;
    uint32_t sends_addr;
    uint32_t slots_addr;
    uint32_t collects_addr;
    uint32_t collects;
    uint32_t times_addr;
    uint32_t scratch_addr;
    uint16_t blocks;
    // With `blocks`: 1 for the block select's items, 0 for the block rows alone (the step's candidate source).
    uint16_t block_select;
    uint32_t ready_addr;
    uint16_t through;
    // What a scanner stages of its emit runs at a time, a multiple of 16: TT_DSV41_SWAP_EMIT_BYTES, or fewer under
    // the step bench's control (--emit-room), a run of its region_keep at least (dsv41_emit_run_most). Runs past it
    // leave in turns.
    uint16_t emit_bytes;
    uint32_t lines_flag_coord;
    uint32_t lines_flag_addr;
    uint32_t lines_ack_addr;
    uint16_t pool_survivors;
    // What a collect of entries holds of a row's shard, even: TT_DSV41_SELECT_SHARD_SURVIVORS, or fewer under the step
    // bench's control (--collect-room). A collect whose sources staged more keeps the best of them.
    uint16_t region_keep;
    uint32_t kth_addr;
    // The swap (0 without): the place's lines and their flags (16 B a block row) on the chip's tau sender at
    // swap_coord, a collect's copies of the 8 places' lines at swap_lines_addr (dsv41_select_swap_copy), and the
    // chip's router tiles by place (BRISC's, from its MoE job).
    uint32_t swap_coord;
    uint32_t swap_addr;
    uint32_t swap_flags_addr;
    uint32_t swap_lines_addr;
    uint32_t router_coord[TT_DSV41_BLOCK_CHIPS];
    // The spill (segments' held < groups; 0 stages without): the faces' DRAM endpoint, TRISC2's ring of `spill_stages`
    // staged slots (dsv41_scan_slot_bytes each) at spill_stage_addr, and TRISC0's line at spill_line_addr: the
    // stages it has freed, then the nonce once its spill writes are acknowledged, before BRISC's filter part reads them
    // back.
    uint32_t spill_coord;
    uint32_t spill_stage_addr;
    uint32_t spill_stages;
    uint32_t spill_line_addr;
    uint32_t row_lines_addr;
};
static_assert(TT_EP32_JOB_HEADER_OK(TtDsv41ScanJob) && sizeof(TtDsv41ScanSegment) == 48u &&
              sizeof(TtDsv41ScanCollect) == 68u && sizeof(TtDsv41SelectSend) == 16u &&
              sizeof(TtDsv41SelectSource) == 44u && sizeof(TtDsv41Survivor) == 8u);
// The SFPU tau_s's area (kth_addr): flags, {tau_s, bound, keys, above} a collect, the SFPU's out. tau_s is a lower
// bound, so its order key's top 16 bits suffice (about 1% more survivors at most).
#define TT_DSV41_SELECT_KTH_BITS 16u
// The SFPU's tau_s of the key it is a lower bound of: its top TT_DSV41_SELECT_KTH_BITS bits.
constexpr uint32_t dsv41_select_tau_key(uint32_t key) {
    return key & ~((1u << (32u - TT_DSV41_SELECT_KTH_BITS)) - 1u);
}
// A row's ceiling: its shards' largest tau_s (each the exact 64th best to TT_DSV41_SELECT_KTH_BITS bits,
// so at most TT_DSV41_SELECT_CHIP_MAXIMA - 1 of a shard's entries pass it with its truncated bits set, fewer than
// the top in all), at most its bound. Every kind's since a chunk collect's tau_s is exact too: under the row's
// bound a real context's swap buckets ran from tau to its largest key and the edge bucket held most of the row.
constexpr uint32_t dsv41_select_entries_ceiling(uint32_t most, uint32_t bound) {
    static_assert(TT_DSV41_BLOCK_CHIPS * (TT_DSV41_SELECT_CHIP_MAXIMA - 1u) < TT_DSV41_SELECT_TOP);
    const uint32_t ceiling = most | ~dsv41_select_tau_key(~0u);
    return ceiling < bound ? ceiling : bound;
}
// TRISC0's ready mask (word 2 of the flags line): a collect's bit once its sources' keys are in.
#define TT_DSV41_SELECT_KTH_READY_AT 8u
#define TT_DSV41_SELECT_KTH_OUT_AT (16u + 16u * TT_DSV41_SELECT_COLLECTS)
#define TT_DSV41_SELECT_KTH_BYTES (TT_DSV41_SELECT_KTH_OUT_AT + TT_DSV41_KTH_OUT)

// The compressor on the owner: a user's `rows` rows from position `position`, row j's kv at kv_addr +
// j * TT_DSV41_COMPRESS_ROW_BYTES (one BFP8 block of its chunks, a window entry's layout) and, at ratio 2, its gate
// scores past it (the same). At ratio 2 a row's kv and gate are first multiplied by its scale (FP32 at scales_addr +
// 4 j: the norm's inverse RMS of the x behind its columns, which are of x times the norm's weight); then a row at an
// even position p leaves them as FP32 state (kv's 512,
// then the gate's), staged at states_addr + j / 2 * TT_DSV41_COMPRESS_STATE_BYTES, in slot (p / 2) %
// TT_DSV41_COMPRESS_STATE_SLOTS of the layer's state ring at state_dram on DRAM endpoint state_coord; a row at an odd
// position completes the pair with the state of the row before it (for the first row its slot, read to state_addr;
// else its even row's) as an entry: kv0 + (kv1 - kv0) sigmoid(gate1 - gate0) a dim, rounded to BF16. At ratio 1 a
// row's kv is its entry. Entry k (in row order; entry index e_k = p / ratio, consecutive) is RMS-normalized with the
// weights at norm_addr (FP32, compressor.norm's) and rounded to BF16, its latent to latent_addr; its RoPE chunks
// rotated by the cosines and sines at rope_addr + k * TT_DSV41_COMPRESS_ROPE_BYTES (FP32 rows as
// TT_DSV41_KV_ROPE_ADDR's), each chunk rounded to the BFP4 grid of its largest magnitude's exponent (ties to even, the
// largest at most 7), packed BFP4 to entries_addr + k * TT_DSV41_COMPRESS_ENTRY_BYTES (its 32 exponents then its
// datums) and written into the layer's main KV (TtDsv41KvJob's paged chunks: the page table at table_addr, channel c
// through endpoint kv_coord[c]). The latents are a token block at latent_addr (ep32.h's TT_EP32_INPUT_BLOCKS, chunk c
// of entry k at c * 512 + k * 32), against wk (BF16 strips of 16 index dims at wk_dram on endpoint wk_coord, K = 512,
// two fidelity phases, streamed through 3 strips at stage_addr), each index key packed BF16, RMS-normalized with
// k_norm's weights at knorm_addr (FP32) and rounded to BF16, its last 64 dims rotated by its entry's RoPE, on its BFP4
// grid: the keys packed BFP4 as one block at index_addr (key k's chunks at rows 8k on, its exponents then datums), and
// each read-modify-written into its index K chunk (TtDsv41ScanJob's layout, position e_k % 32): the first key's chunk
// at index_dram[0] on endpoint index_coord[0], the next chunk's at index_dram[1], through chunk_addr (2 chunks), those
// of index_mask (bit c: the c-th chunk; the step's owner writes its own shard's). wk's
// products and the norms' sums of squares pass through scratch_addr (dsv41_compress_scratch_bytes). The writes are
// acknowledged before the job ends. `passes` times; the cycles of the whole job to cycles_addr.
#define TT_DSV41_COMPRESS_ROW_BYTES (2u * TT_DSV41_WINDOW_ENTRY_BYTES)
#define TT_DSV41_COMPRESS_STATE_BYTES (2u * TT_DSV41_HEAD_DIM * 4u)
// The ring's slots: one a state for a run's even rows and the row before an odd first position
// (TT_DSV41_MAX_RUN_ROWS / 2 + 1 at most), so a run's users' jobs leave and take their states in any order.
#define TT_DSV41_COMPRESS_STATE_SLOTS 16u
constexpr uint32_t dsv41_state_slot(uint32_t p) {
    return p / 2u % TT_DSV41_COMPRESS_STATE_SLOTS;
}
#define TT_DSV41_COMPRESS_LATENT_BYTES (TT_DSV41_HEAD_DIM / TT_MVMUL_TILE_DIM * TT_EP32_TOKEN_BLOCK * 32u)
#define TT_DSV41_COMPRESS_WK_STRIP_BYTES (TT_DSV41_HEAD_DIM / TT_MVMUL_TILE_DIM * TT_MVMUL_BF16_A_TILE_BYTES)
#define TT_DSV41_COMPRESS_ROPE_BYTES (TT_DSV41_MERGE_ROPE_CHUNKS * TT_MVMUL_TILE_DIM * 4u)
#define TT_DSV41_COMPRESS_ENTRY_BYTES 320u
// A job's new index keys as it packs them at index_addr: [key][dim chunk] exponents, then [key][dim chunk] datums of
// TT_DSV41_INDEX_KEY_DATUMS, a key a row of the job's `rows` (the launch's rows a user). Its scratch: a key's BF16
// dims a row, then a quad of FP32 rows a key for its sum of squares.
#define TT_DSV41_INDEX_KEY_DATUMS (TT_MVMUL_TILE_DIM / 2u)
constexpr uint32_t dsv41_compress_keys_bytes(uint32_t rows) {
    return rows * TT_DSV41_INDEX_CHUNKS * (1u + TT_DSV41_INDEX_KEY_DATUMS);
}
constexpr uint32_t dsv41_compress_scratch_bytes(uint32_t rows) {
    return rows * (TT_DSV41_INDEX_DIM * 2u + 4u * TT_MVMUL_TILE_DIM * 4u);
}
static_assert(TT_DSV41_COMPRESS_ENTRY_BYTES >= TT_DSV41_KV_ENTRY_BYTES && TT_DSV41_COMPRESS_ENTRY_BYTES % 64u == 0u);
#define TT_EP32_KIND_DSV41_COMPRESS 53u
static_assert(TT_EP32_KIND_DSV41_COMPRESS == TT_EP32_KIND_DSV41_SCAN + 1u);
struct TtDsv41CompressJob {
    uint32_t nonce;
    uint32_t start;
    uint32_t kind;
    uint32_t passes;
    uint32_t ratio;
    uint32_t rows;
    uint32_t position;
    uint32_t kv_addr;
    uint32_t state_coord;
    uint32_t state_dram;
    uint32_t state_addr;
    uint32_t states_addr;
    uint32_t norm_addr;
    uint32_t rope_addr;
    uint32_t latent_addr;
    uint32_t entries_addr;
    uint32_t table_addr;
    uint32_t kv_coord[8];
    uint32_t wk_coord;
    uint32_t wk_dram;
    uint32_t stage_addr;
    uint32_t knorm_addr;
    uint32_t index_addr;
    uint32_t index_coord[2];
    uint32_t index_dram[2];
    uint32_t index_mask;
    uint32_t chunk_addr;
    uint32_t scratch_addr;
    uint32_t cycles_addr;
    uint32_t scales_addr;
    // Its user's index page words from page index_page on: in a looped launch the member
    // takes its chunks' addresses from them at each step's position (dsv41_new_chunk); a word 0 is a page not granted.
    uint32_t index_pages[2];
    uint32_t index_page;
};
static_assert(TT_EP32_JOB_HEADER_OK(TtDsv41CompressJob));
// Prefill's leaf fills this job too (dsv41_pf_compress_areas), its page words zero.
static_assert(sizeof(TtDsv41CompressJob) == 168u && __builtin_offsetof(TtDsv41CompressJob, scales_addr) == 152u &&
              __builtin_offsetof(TtDsv41CompressJob, index_pages) == 156u &&
              __builtin_offsetof(TtDsv41CompressJob, index_page) == 164u);

// The SFPU k-th leaf: TRISC1's SFPU takes the k-th largest of `count` keys at keys_addr
// (`order`: order keys, else FP32 bits; the unpack reads them in whole 64-key blocks, the SFPU ignores those past
// `count`) by a count bisection over the order key's top `bits` bits, `passes` times. Out at out_addr
// (TT_DSV41_KTH_OUT bytes): the key as an order key (its top `bits` bits, the rest 0: at most the k-th largest) at word
// 0, minus the keys above it at word 1, the largest key's FP32 bits at word 64; the last pass's cycles {unpack and
// SFPU, pack} to cycles_addr.
#define TT_EP32_KIND_DSV41_KTH 54u
static_assert(TT_EP32_KIND_DSV41_KTH == TT_EP32_KIND_DSV41_COMPRESS + 1u);
// A 1.05M-context user's shard's chunk keys a row at ratio 1 (1,026 pairs of groups, 4 keys each), in whole groups.
#define TT_DSV41_KTH_KEYS 4352u
#define TT_DSV41_KTH_GROUP 256u
#define TT_DSV41_KTH_OUT 512u
static_assert(dsv41_select_pairs(TT_DSV41_SELECT_CHUNK_GROUPS) *
                  dsv41_select_slot_bytes(TT_DSV41_SELECT_KEYS_ENTRIES, false) / 4u <=
              TT_DSV41_KTH_KEYS);
struct TtDsv41KthJob {
    uint32_t nonce;
    uint32_t start;
    uint32_t kind;
    uint32_t passes;
    uint32_t keys_addr;
    uint32_t count;
    uint32_t k;
    uint32_t bits;
    uint32_t order;
    uint32_t out_addr;
    uint32_t cycles_addr;
};
static_assert(TT_EP32_JOB_HEADER_OK(TtDsv41KthJob));
// A chunk collect's exact tau_s (with a kth_addr). A shard's chunk keys
// bound its entries only where a chunk's scores are unlike: a real context's lie together, and a tau_s of chunk keys
// lets half a row's entries pass. So the chunk keys' tau_s (the SFPU's, as above) only names the chunks that hold the
// shard's TT_DSV41_SELECT_CHIP_MAXIMA best entries: each of them is at or above it, so in a chunk whose largest is.
// It is taken to every bit of a chunk key (TT_DSV41_SELECT_CHUNK_BITS), so those chunks are at most
// TT_DSV41_SELECT_CHIP_MAXIMA but for equal keys: at TT_DSV41_SELECT_KTH_BITS bits the chunks sharing its prefix came
// too (70 cells of a stand-in's 186 chunks). BRISC reads those chunks' rows of scores (dsv41_select_chunk_gives) into
// the scanner's read area, a cell a chunk row, and the SFPU takes the TT_DSV41_SELECT_CHIP_MAXIMA-th largest of the
// cells' keys as the entries kind's (FP32 bits, TT_DSV41_SELECT_KTH_BITS bits): the collect's tau_s, its bound still
// the chunk keys'. The area is free until the exchange: a home's result where the scanner holds one, else its swap
// copies and emit runs, which the plan keeps at TT_DSV41_SELECT_READ_PLAN_CELLS cells or more. More cells than the
// area or the SFPU holds fail TT_EP32_ERROR_SELECT_CAPACITY (TT_DSV41_SELECT_ROOM_READ).
#define TT_DSV41_SELECT_CHUNK_BITS 27u
static_assert(dsv41_chunk_key(0x7FFFFFFFu) << TT_DSV41_SELECT_CHUNK_BITS == 0u, "a chunk key's bits");
#define TT_DSV41_SELECT_READ_CELL_BYTES (TT_DSV41_INDEX_CHUNK_KEYS * 4u)
#define TT_DSV41_SELECT_READ_CELLS (TT_DSV41_KTH_KEYS / TT_DSV41_INDEX_CHUNK_KEYS)
#define TT_DSV41_SELECT_READ_PLAN_CELLS 72u
// A cell's faces land from DRAM as from L1, at TT_DSV41_SELECT_READ_ALIGN bytes: the cells start at the area's first
// such address (the area itself lies at any 16 B).
#define TT_DSV41_SELECT_READ_ALIGN 64u
#define TT_DSV41_SELECT_READ_SLACK (TT_DSV41_SELECT_READ_ALIGN - 16u)
constexpr uint32_t dsv41_select_read_addr(uint32_t area) {
    return (area + TT_DSV41_SELECT_READ_ALIGN - 1u) & ~(TT_DSV41_SELECT_READ_ALIGN - 1u);
}
// A chunk row's part in its collect's exact tau_s, by its largest entry's key and its second's (~0 when the source
// sends none) against the chunk keys' tau_s: none of its entries can be among the best, its largest alone can (the key
// serves, its index bits below the tau_s's), its faces' row is read, or its largest is the tau_s itself. Such a row
// holds no entry above the tau_s, so it gives the tau_s's key and no row: once, twice where its second is the tau_s
// too (dsv41_select_chunk_ties), and a collect takes TT_DSV41_SELECT_CHIP_MAXIMA such keys at most, which fill the
// best's last places whatever the rest hold. The rows read are then of chunks above the tau_s, fewer than
// TT_DSV41_SELECT_CHIP_MAXIMA, so a collect's cells are TT_DSV41_SELECT_READ_MOST_CELLS at most whatever its keys: a
// real context's repeated text ties a shard's chunks by the hundred.
#define TT_DSV41_SELECT_GIVES_NONE 0u
#define TT_DSV41_SELECT_GIVES_KEY 1u
#define TT_DSV41_SELECT_GIVES_ROW 2u
#define TT_DSV41_SELECT_GIVES_TIE 3u
// Without `ties` such a row is read as one above the tau_s: the tau_s is the same, the cells are not bounded. Every
// image takes them. A prefill image's member has no room to count a collect's tied chunks: behind its lone keys it
// gives the tau_s's key for each of TT_DSV41_SELECT_CHIP_MAXIMA its rows and lone keys are short of (each holds an
// entry above the tau_s or is one), and the cell's rest of it. The tau_s is the same and the cells no more: the chunk
// keys' tau_s is their TT_DSV41_SELECT_CHIP_MAXIMA-th best, so as many entries or more lie at or above it; every
// entry above it is in a chunk above it and is given as before; and the exact tau_s is the
// TT_DSV41_SELECT_CHIP_MAXIMA-th best of the keys given to TT_DSV41_SELECT_KTH_BITS bits, a value: where fewer
// entries than that lie above the chunk keys' tau_s it is that key, of which the cells then hold enough.
constexpr uint32_t dsv41_select_chunk_gives(uint32_t key, uint32_t second, uint32_t tau, bool ties) {
    if (key < tau) {
        return TT_DSV41_SELECT_GIVES_NONE;
    }
    if (ties && key == tau) {
        return TT_DSV41_SELECT_GIVES_TIE;
    }
    return second < tau ? TT_DSV41_SELECT_GIVES_KEY : TT_DSV41_SELECT_GIVES_ROW;
}
constexpr uint32_t dsv41_select_chunk_ties(uint32_t gives, uint32_t second, uint32_t tau) {
    return gives == TT_DSV41_SELECT_GIVES_TIE ? 1u + (second == tau ? 1u : 0u) : 0u;
}
// The most cells: the chunks above the tau_s a row each, the tie keys' cells.
#define TT_DSV41_SELECT_READ_MOST_CELLS                                                                                \
    (TT_DSV41_SELECT_CHIP_MAXIMA - 1u + TT_DSV41_SELECT_CHIP_MAXIMA / TT_DSV41_INDEX_CHUNK_KEYS)
// A scanner's swap copies and emit runs with `collects` collects, a read area's bytes where it holds no home's result.
constexpr uint32_t dsv41_select_swap_area_bytes(uint32_t collects, bool home) {
    const uint32_t bytes = collects * TT_DSV41_SWAP_COPY_BYTES + TT_DSV41_SWAP_EMIT_BYTES,
                   read =
                       TT_DSV41_SELECT_READ_PLAN_CELLS * TT_DSV41_SELECT_READ_CELL_BYTES + TT_DSV41_SELECT_READ_SLACK;
    return home || bytes > read ? bytes : read;
}
// The cells of such a scanner's read area wherever it lies: whole blocks of the SFPU's unpack (two cells), at most its
// keys.
constexpr uint32_t dsv41_select_read_cells(uint32_t collects, bool home) {
    const uint32_t bytes = home ? TT_DSV41_SELECT_HOME_TOP_BYTES : dsv41_select_swap_area_bytes(collects, false),
                   cells = (bytes - TT_DSV41_SELECT_READ_SLACK) / (2u * TT_DSV41_SELECT_READ_CELL_BYTES) * 2u;
    return cells < TT_DSV41_SELECT_READ_CELLS ? cells : TT_DSV41_SELECT_READ_CELLS;
}
static_assert(TT_DSV41_KTH_KEYS % (2u * TT_DSV41_INDEX_CHUNK_KEYS) == 0u &&
              dsv41_select_read_cells(1u, true) == TT_DSV41_SELECT_READ_CELLS &&
              dsv41_select_read_cells(1u, false) == TT_DSV41_SELECT_READ_PLAN_CELLS &&
              TT_DSV41_SELECT_READ_PLAN_CELLS >= TT_DSV41_SELECT_READ_MOST_CELLS &&
              TT_DSV41_SELECT_CHIP_MAXIMA % TT_DSV41_INDEX_CHUNK_KEYS == 0u);

// A repacker's areas, in its window, which nothing else on it uses from its half's casts to its next rows
// (dsv41_shared_roles: a member with no other job, of its group's half): the group's staging as its q_b jobs row pack
// it, and then the o sections it repacks for wo_a's casters, the q pieces it sends to the owners in a
// ring, and the o pieces as the owners send them back, past the wo_a part x of its team's caster (and over the q_b
// x, in by its half's q_b jobs), then its chip's attention members' coordinates as it reads them from a hub's lander
// job. An attention member's rows' q pieces (as the owner's reorder
// takes them) lie under the part x, below the q_b x of the other half's casts; their counts at dsv41_count. A
// q_b job's rows (every place's of its half) lie past the shared stage, and past the q_b outputs' table the
// repackers' coordinates ([place * groups + group]).
#define TT_DSV41_REPACK_STAGING_ADDR TT_DSV41_MOE_WINDOW_ADDR
#define TT_DSV41_REPACK_O_ADDR dsv41_part_x(TT_DSV41_PART_SECTIONS)
#define TT_DSV41_REPACK_PIECE_SLOTS 4u
// A q piece on the links: the q, then its row's kv of the place (the kv job's 4 BFP8 chunks of its 64
// columns, an exponent each, then their datums) and its q_a's sum of squares there (FP32;
// TT_DSV41_KV_SLOT_BYTES of it land).
#define TT_DSV41_KV_ROW_BYTES (TT_DSV41_KV_CHUNKS * (TT_MVMUL_TILE_DIM + 1u))
#define TT_DSV41_KV_SLOT_BYTES ((TT_DSV41_KV_ROW_BYTES + 4u + 15u) & ~15u)
#define TT_DSV41_Q_KV_PIECE_BYTES ((TT_DSV41_Q_PIECE_BYTES + TT_DSV41_KV_SLOT_BYTES + 63u) & ~63u)
#define TT_DSV41_REPACK_PIECES_ADDR (TT_DSV41_REPACK_O_ADDR + TT_DSV41_Q_GROUP_ROWS * TT_DSV41_Q_PIECE_BYTES)
#define TT_DSV41_REPACK_ATTENDS_ADDR                                                                                   \
    (TT_DSV41_REPACK_PIECES_ADDR + TT_DSV41_REPACK_PIECE_SLOTS * TT_DSV41_Q_KV_PIECE_BYTES)
constexpr uint32_t dsv41_attend_q(uint32_t row) {
    return TT_DSV41_MOE_WINDOW_ADDR + row * TT_DSV41_ATTN_Q_BYTES;
}
// An attention member's row's q as its units take it (the owner's reorder of its pieces), at the same
// place on its other units, its flag (the layer, written after it on one virtual channel) past the repackers' flags (no
// unit is a repacker or a caster).
#define TT_DSV41_UNIT_Q_ADDR dsv41_attend_q(TT_DSV41_ATTEND_ROWS)
// A caster's index q job reads its weight sections in a ring of TT_DSV41_CASTER_Q_B_SLOTS in its window
// past an attention member's q (which other chips' q pieces may land in at any time) and packs its RoPE words over them
// once they are consumed; a RoPE job's chunk of its rows' cosines and sines ([row][16]) and its users' positions lie
// after, before the q_b x. Its scratch holds its attention holder's spans, which the kv job may still read.
#define TT_DSV41_CASTER_Q_B_ADDR TT_DSV41_UNIT_Q_ADDR
#define TT_DSV41_CASTER_Q_B_SLOTS 4u
#define TT_DSV41_CASTER_ROPE_ADDR                                                                                      \
    (TT_DSV41_CASTER_Q_B_ADDR +                                                                                        \
     TT_DSV41_CASTER_Q_B_SLOTS * dsv41_shared_w_section_bytes(dsv41_shared_section_chunks(TT_DSV41_Q_B_K_TILES)))
static_assert(TT_DSV41_ROPE_HALF_BYTES <= TT_DSV41_CASTER_ROPE_ADDR - TT_DSV41_CASTER_Q_B_ADDR &&
              TT_DSV41_CASTER_ROPE_ADDR + TT_DSV41_SHARED_TILE_ROWS * 64u +
                      TT_DSV41_SHARED_TILE_ROWS / TT_DSV41_MIN_USER_ROWS * 4u <=
                  TT_DSV41_MOE_Q_B_X_ADDR);
#define TT_DSV41_MOE_Q_B_ROWS_ADDR ((TT_DSV41_MOE_SHARED_STAGE_ADDR + TT_DSV41_BLOCK_CHIPS * 16u + 63u) & ~63u)
#define TT_DSV41_MAX_REPACKS (TT_DSV41_BLOCK_CHIPS * TT_DSV41_MAX_PLACE_GROUPS)
static_assert(dsv41_max_shape().place_groups == TT_DSV41_MAX_PLACE_GROUPS);
#define TT_DSV41_MOE_REPACKERS_ADDR (TT_DSV41_MOE_Q_B_OUTS_ADDR + 2u * TT_DSV41_Q_B_JOBS * 2u)
// Past the repackers, the member's stream bases (TtDsv41Bases).
#define TT_DSV41_MOE_BASES_ADDR (TT_DSV41_MOE_REPACKERS_ADDR + TT_DSV41_MAX_REPACKS * 2u)
// A repacker's o pieces of its group's rows as one BFP8 tensor of TT_DSV41_Q_GROUP_ROWS rows (the o repack's):
// row `slot`'s exponents and datums, and the piece's flag (its row's wave's nonce, dsv41_o_flag_nonce, written
// after it on one virtual channel, past its attention members' coordinates). The repack's sections' flag (its group's
// wave's nonce once its sections are in its staging) follows the pieces' flags.
constexpr uint32_t dsv41_repack_o_exps(uint32_t slot) {
    return TT_DSV41_REPACK_O_ADDR + slot * TT_DSV41_Q_PIECE_EXPS;
}
constexpr uint32_t dsv41_repack_o_datums(uint32_t slot) {
    return dsv41_repack_o_exps(TT_DSV41_Q_GROUP_ROWS) + slot * TT_DSV41_Q_PIECE_EXPS * TT_MVMUL_TILE_DIM;
}
constexpr uint32_t dsv41_repack_o_flag(uint32_t slot) {
    return TT_DSV41_REPACK_ATTENDS_ADDR + TT_DSV41_MAX_ATTENDS * 2u + slot * 16u;
}
#define TT_DSV41_REPACK_SECTIONS_FLAG_ADDR dsv41_repack_o_flag(TT_DSV41_Q_GROUP_ROWS)
// The pipelined front's extents (TT_DSV41_BENCH_FRONTS): what a pair's front leaves in slot 1's places while the
// pair before's back runs through slot 0's, against what that back writes and reads.
// - A repacker of slot 1 holds its wave's q staging, then its o sections, in the window up to the part x, and its o
//   pieces past the part x: a back's part x casts into its team (wo_a's and wo_b's) land between and leave both.
// - A router tile's writes of a front (x_attn's sections and spans, q_a) are a layer's and in at its start. A pair's
//   wo_a output (dsv41_router_wo_a(0)) stays inside the spans, clear of x_attn's sections and of q_a, but lies over
//   slot 1's spans, and in a member of slot 1's rectangle the q_b x lies over the part x. One wait orders both, as at
//   every slot: a wo_a part reads its weights only once every front slot's q_b jobs are done (dsv41_q_b_done), which
//   every place's q_a, and so every block chip's attention holders' pulls of both slots, come before; the caster's
//   part x and every wo_a output follow it.
// - A repacker of slot 1 holds its o sections, in the window, until its pair's wo_a casters have read them, the pair
//   before's rows long routed. No unit row of the layer reaches a member's window before that, by data and not by
//   timing: the chip's dealer releases a layer's lines only once every owner's marker of the layer is in
//   (pf_deal_layer), an owner sends its marker only with every one of its users' routes of the layer (pf_dispatch),
//   and the chip's second owner's users are the second half of its rows (dsv41_chip_row_home), the layer's last
//   pair's among them, whose routes follow their own x_ffn and so their pair's wo_a. Rows granted before the markers
//   go to the park in DRAM.
static_assert(TT_DSV41_REPACK_STAGING_ADDR + dsv41_q_group_bytes(TT_DSV41_Q_GROUP_ROWS) <= TT_DSV41_MOE_PART_X_ADDR &&
              TT_DSV41_REPACK_STAGING_ADDR + TT_DSV41_O_SECTIONS * TT_DSV41_O_SECTION_BYTES <=
                  TT_DSV41_MOE_PART_X_ADDR &&
              dsv41_part_x(TT_DSV41_PART_SECTIONS) <= TT_DSV41_REPACK_O_ADDR &&
              dsv41_router_wo_a(0u) == TT_DSV41_ROUTER_SPANS_ADDR &&
              TT_DSV41_ROUTER_WO_A_BYTES > 2u * TT_DSV41_ROUTER_SPANS_BYTES &&
              TT_DSV41_ROUTER_WO_A_BYTES <= 4u * TT_DSV41_ROUTER_SPANS_BYTES &&
              TT_DSV41_ROUTER_SPANS_ADDR + 4u * TT_DSV41_ROUTER_SPANS_BYTES <= TT_DSV41_ROUTER_ATTN_FLAGS_ADDR &&
              TT_DSV41_ROUTER_ATTN_DONE_ADDR <= TT_DSV41_ROUTER_Q_A_ADDR &&
              TT_DSV41_MOE_PART_X_ADDR < dsv41_q_b_x(TT_DSV41_BLOCK_CHIPS) &&
              TT_DSV41_MOE_Q_B_X_ADDR < dsv41_part_x(TT_DSV41_PART_SECTIONS));
#define TT_DSV41_UNIT_Q_FLAG_ADDR (TT_DSV41_REPACK_SECTIONS_FLAG_ADDR + 16u)
// An attention member's flag of piece p of its row slot, past its unit q's flag (the unit's areas
// take the window below): the layer once the piece is in, written after it on one virtual channel. The window's other
// uses leave any value there, so a layer's flag reads equal to it, not after.
constexpr uint32_t dsv41_attend_flag(uint32_t row, uint32_t p) {
    return TT_DSV41_UNIT_Q_FLAG_ADDR + 16u + (row * TT_DSV41_BLOCK_CHIPS + p) * 16u;
}
// A round-1 unit's flag: the layer and its row's attention member's coordinates once that member's unit q
// is made; the unit pulls it to its q pieces' area (its own pieces taken, if any).
#define TT_DSV41_LATE_Q_FLAG_ADDR dsv41_attend_flag(TT_DSV41_ATTEND_ROWS, 0u)
// The window unit: a user's window a layer in DRAM, a ring of TT_DSV41_WINDOW_TILES tiles of 16 positions
// (slot = position mod TT_DSV41_WINDOW_SLOTS) as one section of the unit's keys; a row at position p sees positions
// (p - TT_DSV41_WINDOW, p], at most one masked run a tile. A chip's rows' entries (TtDsv41RowEntry, the step's schedule
// as data) on every DRAM channel at TT_DSV41_ROWS_DRAM_ADDR: its user's window on window_coord at window_addr, its
// `layers` layers TT_DSV41_WINDOW_BYTES apart (pass l's the l % layers-th), and its tiles' masks. The attention member
// reads its row's entry and then its window into its unit's areas, past the q pieces' and the unit q's (their part x is
// cast only once every half's o is in).
// The entry also holds the row's main KV: its user's page table (TtDsv41GatherJob's), its `selected` (even)
// selections' entry indices, the gather's endpoint for each DRAM channel, and the masks of its row's unit tiles: the
// window's, the append tile's, then the selections' (the tail of the last past `selected`). A unit of up to
// TT_DSV41_UNIT_TILES tiles
// gathers its selections into contiguous slots, its last tile's tail slots zero.
// Its mergers take the row's RoPE from it (TtDsv41MergeJob's rope) and their heads' sinks from sinks_addr
// on their DRAM channel ([head][16] FP32, TT_DSV41_SINKS_LAYER_BYTES a layer, pass l's its layer slot's,
// dsv41_pass_slot). Its attention member appends the row's kv to the window (row run_row of its run_rows, at
// consecutive positions; a run's users' rows in turn count as one user's, TT_DSV41_MAX_RUN_ROWS at most: run_row is
// then the row's place in its run and run_rows the run's rows, and the run's last row writes its window back) with
// kv_norm's weights from kv_norm_addr on its channel (FP32 a dim, TT_DSV41_KV_NORM_LAYER_BYTES a layer, as the sinks):
// the unit sees the window as it was in DRAM (its run's rows' slots masked) and then the append tile, its run's rows
// up to it at positions 0 on and the rest zero and masked.
#define TT_DSV41_WINDOW 128u
#define TT_DSV41_WINDOW_TILES 9u
#define TT_DSV41_WINDOW_SLOTS (TT_DSV41_WINDOW_TILES * 16u)
// Window tile t's masked run for a row at position p of a user holding positions [0, end): a slot is
// masked unless it holds one of (p - TT_DSV41_WINDOW, p], the held ones a run of slots from the oldest; {lo, hi},
// {0, 0} for none, {1, 0} if the tile would mask more than one run.
struct Dsv41Run {
    uint32_t lo, hi;
};
constexpr Dsv41Run dsv41_window_run(uint32_t p, uint32_t end, uint32_t t) {
    const uint32_t oldest = p + 1u > TT_DSV41_WINDOW ? p + 1u - TT_DSV41_WINDOW : 0u,
                   held = end > TT_DSV41_WINDOW_SLOTS ? end - TT_DSV41_WINDOW_SLOTS : 0u;
    const uint32_t first = oldest > held ? oldest : held, last = p + 1u < end ? p + 1u : end;
    const uint32_t n = last > first ? last - first : 0u, a = first % TT_DSV41_WINDOW_SLOTS;
    uint32_t lo = 16u, hi = 0u, masked = 0u;
    for (uint32_t i = 0; i < 16u; ++i) {
        const uint32_t slot = 16u * t + i, d = slot >= a ? slot - a : slot + TT_DSV41_WINDOW_SLOTS - a;
        if (d >= n) {
            lo = lo < i ? lo : i;
            hi = i + 1u;
            ++masked;
        }
    }
    if (!masked) {
        return {0u, 0u};
    }
    return masked == hi - lo ? Dsv41Run{lo, hi} : Dsv41Run{1u, 0u};
}
// That run where the window holds no position below `floor`: its user was laid at `floor` with no ring of this
// layer, which holds the positions its steps wrote since. A slot is masked unless it holds one of (p -
// TT_DSV41_WINDOW, p] at or past the floor; a floor of 0 is dsv41_window_run. The shown slots start at the floor's
// while it binds, so a floor that is a multiple of 16 keeps every tile's masked slots one run, and any other masks
// two runs of its tile until its user's positions pass that tile.
constexpr Dsv41Run dsv41_window_run_from(uint32_t p, uint32_t end, uint32_t floor, uint32_t t) {
    const uint32_t oldest = p + 1u > TT_DSV41_WINDOW ? p + 1u - TT_DSV41_WINDOW : 0u,
                   held = end > TT_DSV41_WINDOW_SLOTS ? end - TT_DSV41_WINDOW_SLOTS : 0u;
    const uint32_t seen = oldest > held ? oldest : held, first = seen > floor ? seen : floor,
                   last = p + 1u < end ? p + 1u : end;
    const uint32_t n = last > first ? last - first : 0u, a = first % TT_DSV41_WINDOW_SLOTS;
    uint32_t lo = 16u, hi = 0u, masked = 0u;
    for (uint32_t i = 0; i < 16u; ++i) {
        const uint32_t slot = 16u * t + i, d = slot >= a ? slot - a : slot + TT_DSV41_WINDOW_SLOTS - a;
        if (d >= n) {
            lo = lo < i ? lo : i;
            hi = i + 1u;
            ++masked;
        }
    }
    if (!masked) {
        return {0u, 0u};
    }
    return masked == hi - lo ? Dsv41Run{lo, hi} : Dsv41Run{1u, 0u};
}
// A user laid at 160 with no ring of the layer: its row there sees no slot, and at 164 the four its steps wrote.
static_assert(dsv41_window_run_from(160u, 160u, 160u, 1u).lo == 0u &&
                  dsv41_window_run_from(160u, 160u, 160u, 1u).hi == 16u &&
                  dsv41_window_run_from(164u, 164u, 160u, 1u).lo == 4u &&
                  dsv41_window_run_from(164u, 164u, 160u, 1u).hi == 16u &&
                  dsv41_window_run_from(164u, 164u, 160u, 0u).hi == 16u &&
                  dsv41_window_run_from(164u, 164u, 0u, 0u).lo == dsv41_window_run(164u, 164u, 0u).lo &&
                  dsv41_window_run_from(164u, 164u, 0u, 0u).hi == dsv41_window_run(164u, 164u, 0u).hi &&
                  dsv41_window_run_from(164u, 164u, 161u, 1u).lo > dsv41_window_run_from(164u, 164u, 161u, 1u).hi,
              "a floor masks the slots below it; one of no whole tile masks two runs of its tile");
// Selected tile t's masked run for a row of `selected` selections: the tail past them.
constexpr Dsv41Run dsv41_selected_run(uint32_t selected, uint32_t t) {
    const uint32_t first = t * TT_MVMUL_TILE_DIM, past = selected > first ? selected - first : 0u;
    return past < TT_MVMUL_TILE_DIM ? Dsv41Run{past, TT_MVMUL_TILE_DIM} : Dsv41Run{0u, 0u};
}
// An unscanned row's selections at `position` of a source of ratio `ratio`: every entry its position completes, in
// order from the first, so a count is all of them.
constexpr uint32_t dsv41_unscanned_selected(uint32_t position, uint32_t ratio) {
    return (position + 1u) / ratio;
}
// Those a member's row takes of them (dsv41_row_in): held at the selected tiles' room, a group's entries. A row past
// them is not the model's, which selects among more than it can hold: it is right only where it commits nothing, and
// the host holds that rule, bounding an unscanned user's commits at its group's edge.
constexpr uint32_t dsv41_unscanned_held(uint32_t position, uint32_t ratio) {
    constexpr uint32_t room = TT_DSV41_SELECTED_TILES * TT_MVMUL_TILE_DIM;
    const uint32_t selected = dsv41_unscanned_selected(position, ratio);
    return selected < room ? selected : room;
}
// The step's schedule as data, on every DRAM channel from TtDsv41MoeJob's rope_addr: the RoPE table by
// position ([tile][position][16] FP32, each pair's cosine then sine, so that a tile's rows of a user lie together),
// then a block's users' positions (each its first row's at the step, a word a user in block row order,
// TT_DSV41_USERS_BYTES at most), then where the plain table's tiles lie (TtDsv41RopeTiles at TT_DSV41_ROPE_PLAIN_AT).
// The table by position is the release's of its layers with compressed attention (theta 160000 with YaRN); a window
// layer (dsv41_window_layer: no compressed attention, the release's layers 0 and 1) rotates by the plain table (theta
// 10000), one copy a chip, a tile a channel.
// The model's 1,048,576 positions and a user's rows past them: 268 MB a channel (to do: fewer channels, or two
// tables joined by angle addition).
#define TT_DSV41_ROPE_POSITIONS ((1u << 20) + 64u)
#define TT_DSV41_ROPE_TILE_BYTES (TT_DSV41_ROPE_POSITIONS * 64u)
#define TT_DSV41_ROPE_USERS_AT (TT_DSV41_SHARED_TILES * TT_DSV41_ROPE_TILE_BYTES)
#define TT_DSV41_USERS_BYTES (TT_DSV41_MAX_BLOCK_ROWS / TT_DSV41_MIN_USER_ROWS * 4u)
// A member's stage of a block's users' positions, in whole 64 B lines, and the plain tiles' line past them.
#define TT_DSV41_USERS_STAGE_BYTES ((TT_DSV41_USERS_BYTES + 63u) / 64u * 64u)
#define TT_DSV41_ROPE_PLAIN_AT (TT_DSV41_ROPE_USERS_AT + TT_DSV41_USERS_STAGE_BYTES)
// A RoPE table's tiles: tile t's rows from addr[t] (64 B a position) on the DRAM channel at NoC coordinate coord[t].
struct TtDsv41RopeTiles {
    uint32_t coord[TT_DSV41_SHARED_TILES];
    uint32_t addr[TT_DSV41_SHARED_TILES];
    uint32_t reserved[16u - 2u * TT_DSV41_SHARED_TILES];
};
static_assert(sizeof(TtDsv41RopeTiles) == 64u);
#define TT_DSV41_SCHEDULE_BYTES (TT_DSV41_ROPE_PLAIN_AT + sizeof(TtDsv41RopeTiles))
#define TT_DSV41_WINDOW_BYTES (TT_DSV41_WINDOW_TILES * TT_DSV41_ATTN_TILE_BYTES)
#define TT_DSV41_APPEND_TILES 1u
// A run's rows at most: a stream's consecutive rows on its owner chip,
// a user's or several users' in turn, each seeing the ones before it in its append tile.
#define TT_DSV41_MAX_RUN_ROWS (TT_DSV41_APPEND_TILES * TT_MVMUL_TILE_DIM)
// Its users at most, of TT_DSV41_MIN_USER_ROWS rows.
#define TT_DSV41_MAX_RUN_USERS (TT_DSV41_MAX_RUN_ROWS / TT_DSV41_MIN_USER_ROWS)
static_assert(TT_DSV41_COMPRESS_STATE_SLOTS > TT_DSV41_MAX_RUN_ROWS / 2u);
// Whether a step of shape `s` runs a run of `rows` rows from chip row `first` (the host and a unit member both ask):
// whole users from a user's first row, TT_DSV41_MAX_RUN_USERS at most, in one wave. A row's window entry and its flag
// have one slot on its user's last row's member, so every row of a run must take a layer's before any row of it
// writes the next layer's. Any rows of a chip do today (the chip's merges are counted a pass, every row's before a
// wo_a part runs: dsv41_shared_run); the run stays in one wave for the count by wave,
// under which rows of two waves need not.
constexpr bool dsv41_run_fits(const Dsv41Shape &s, uint32_t first, uint32_t rows) {
    return s.user_rows != 0u && s.user_rows <= TT_DSV41_MAX_USER_ROWS && s.wave_rows != 0u && rows != 0u &&
           rows <= TT_DSV41_MAX_RUN_ROWS && rows % s.user_rows == 0u && first % s.user_rows == 0u &&
           rows / s.user_rows <= TT_DSV41_MAX_RUN_USERS && first + rows <= s.chip_rows &&
           first / s.wave_rows == (first + rows - 1u) / s.wave_rows;
}
#define TT_DSV41_ROW_TILES (TT_DSV41_WINDOW_TILES + TT_DSV41_APPEND_TILES + TT_DSV41_SELECTED_TILES)
#define TT_DSV41_UNIT_TILES 11u
// Unit 0 starts past its row's append, so the other units take every selection.
#define TT_DSV41_UNIT0_SELECTED_TILES 0u
#define TT_DSV41_ROWS_DRAM_ADDR 0x17000000u
#define TT_DSV41_ROW_ENTRY_BYTES 4928u
#define TT_DSV41_SINKS_LAYER_BYTES (TT_DSV41_HEADS * TT_MVMUL_TILE_DIM * 4u)
#define TT_DSV41_KV_NORM_LAYER_BYTES (TT_DSV41_HEAD_DIM * 4u)
// A q_b RoPE job's block users' positions past its rows' table, then a window pass's plain tiles' line.
static_assert(TT_DSV41_ROPE_HALF_BYTES + TT_DSV41_USERS_STAGE_BYTES + sizeof(TtDsv41RopeTiles) <=
                  TT_DSV41_MOE_Q_B_X_ADDR - TT_DSV41_MOE_WINDOW_ADDR &&
              TT_DSV41_ROPE_HALF_BYTES + TT_DSV41_USERS_STAGE_BYTES + sizeof(TtDsv41RopeTiles) <=
                  2u * TT_DSV41_ROUTER_SPANS_BYTES &&
              TT_DSV41_SHARED_TILE_ROWS % (4u * TT_DSV41_MIN_USER_ROWS) == 0u);
struct TtDsv41RowEntry {
    float rope[TT_DSV41_MERGE_ROPE_BYTES / 4u];
    uint32_t sinks_addr;
    uint32_t kv_norm_addr;
    // Its row in its run and the run's rows: its user's rows, or its run's users' in turn.
    uint32_t run_row;
    uint32_t run_rows;
    uint32_t window_coord;
    uint32_t window_addr;
    uint32_t layers;
    uint32_t position;
    uint32_t selected;
    uint32_t scanned;
    uint32_t kv_coord[8];
    TtDsv41AttnMask masks[TT_DSV41_ROW_TILES];
    uint32_t table[TT_DSV41_KV_PAGES];
    uint32_t positions[TT_DSV41_SELECTED_TILES * TT_MVMUL_TILE_DIM];
    // The first position its user's windows of this source's passes hold (dsv41_window_run_from), a multiple of 16:
    // 0 unless the user was laid there with no ring of those passes' layers.
    uint32_t floor;
    // A turn's row: TT_DSV41_TURN_ROW and the entries pieces of its block's earlier
    // places its window waits for (dsv41_turn_flag), its run's last row sending its run's, in the looped launch's
    // step the word names alone (dsv41_turn_word). 0: no turn's.
    uint32_t turn;
};
#define TT_DSV41_TURN_ROW 0x80000000u
// A turn's word, a row entry's or a compress job's: its halves (a job's none) and, past them, the looped launch's
// step whose verify is the turn's pass. Every other step of the launch runs the row or the job as no turn's, its
// chip's stream on from where the pass left it; a launch with no loop has the one pass.
#define TT_DSV41_TURN_STEP_SHIFT 8u
constexpr uint32_t dsv41_turn_word(uint32_t step, uint32_t halves) {
    return TT_DSV41_TURN_ROW | step << TT_DSV41_TURN_STEP_SHIFT | halves;
}
constexpr uint32_t dsv41_turn_step(uint32_t word) {
    return (word & ~TT_DSV41_TURN_ROW) >> TT_DSV41_TURN_STEP_SHIFT;
}
static_assert(dsv41_turn_step(dsv41_turn_word(5u, 14u)) == 5u &&
              (dsv41_turn_word(5u, 14u) & ((1u << TT_DSV41_TURN_STEP_SHIFT) - 1u)) == 14u);
// The entry's 64 B line that holds its run and its user's windows, which the ring rows' writer reads alone.
#define TT_DSV41_ROW_ENTRY_WINDOWS_AT uint32_t(__builtin_offsetof(TtDsv41RowEntry, sinks_addr))
static_assert(TT_DSV41_ROW_ENTRY_WINDOWS_AT % 64u == 0u &&
                  __builtin_offsetof(TtDsv41RowEntry, layers) + 4u <= TT_DSV41_ROW_ENTRY_WINDOWS_AT + 64u,
              "an entry's run and windows in one line");
// A user's windows in DRAM, TT_DSV41_WINDOW_BYTES apart from its rows' entries' window_addr: its `layers` layers'
// (pass l's the l % layers-th), then the drafter's stages' rings, stage s's at
// dsv41_ring_window.
constexpr uint32_t dsv41_user_windows(uint32_t layers) {
    return layers + TT_DSV41_DRAFT_STAGES;
}
constexpr uint32_t dsv41_ring_window(uint32_t window_addr, uint32_t layers, uint32_t stage) {
    return window_addr + (layers + stage) * TT_DSV41_WINDOW_BYTES;
}
static_assert(dsv41_ring_window(0u, 40u, 0u) == 40u * TT_DSV41_WINDOW_BYTES &&
                  dsv41_ring_window(0u, 40u, TT_DSV41_DRAFT_STAGES) == dsv41_user_windows(40u) * TT_DSV41_WINDOW_BYTES,
              "a user's rings after its layers' windows, the next user's after them");
// The drafter's stage whose attention a draft step's pass on layer slot `slot` runs, and so whose ring its rows
// attend: the slot's attention's layer's (dsv41_dram_slot_attention).
constexpr uint32_t dsv41_draft_stage(uint32_t slot) {
    return dsv41_slot_after(slot, 1u) - TT_DSV41_BACKBONE_LAYERS;
}
// Ring tile t's masked run for a draft step's row of a user whose position word is `start` (the block's first row's):
// the ring holds the positions before it, and every row of the block sees the last TT_DSV41_WINDOW of them whatever
// its own position (dsv41_window_run of the position before the block). A rejected verify row's entry, at `start` or
// past it, is masked with the rest.
constexpr Dsv41Run dsv41_draft_window_run(uint32_t start, uint32_t t) {
    return dsv41_window_run(start ? start - 1u : 0u, start, t);
}
static_assert(dsv41_draft_stage(42u) == 0u && dsv41_draft_stage(40u) == 1u && dsv41_draft_stage(41u) == 2u &&
                  dsv41_draft_window_run(0u, 0u).lo == 0u && dsv41_draft_window_run(0u, 0u).hi == 16u &&
                  dsv41_draft_window_run(200u, (200u - 128u) % 144u / 16u).lo == 0u &&
                  dsv41_draft_window_run(200u, (200u - 128u) % 144u / 16u).hi == (200u - 128u) % 16u &&
                  dsv41_draft_window_run(200u, 200u % 144u / 16u).lo == 200u % 16u,
              "a draft step's rows see positions start - 128 to start - 1, and nothing of a user with no position");
// Unit u's selected tiles at most (unit 0's TT_DSV41_UNIT0_SELECTED_TILES, the rest split evenly, the first of them one
// more each for the remainder), its first selection of its row and how many of a row's `selected` it takes.
constexpr uint32_t dsv41_unit_rest_tiles = TT_DSV41_SELECTED_TILES - TT_DSV41_UNIT0_SELECTED_TILES;
constexpr uint32_t dsv41_unit_selected_tiles(uint32_t u) {
    constexpr uint32_t units = TT_DSV41_ROW_UNITS - 1u;
    return u ? dsv41_unit_rest_tiles / units + (u - 1u < dsv41_unit_rest_tiles % units ? 1u : 0u)
             : TT_DSV41_UNIT0_SELECTED_TILES;
}
constexpr uint32_t dsv41_unit_first(uint32_t u) {
    constexpr uint32_t units = TT_DSV41_ROW_UNITS - 1u, extra = dsv41_unit_rest_tiles % units;
    return u ? (TT_DSV41_UNIT0_SELECTED_TILES + (u - 1u) * (dsv41_unit_rest_tiles / units) +
                (u - 1u < extra ? u - 1u : extra)) *
                   TT_MVMUL_TILE_DIM
             : 0u;
}
constexpr uint32_t dsv41_unit_keys(uint32_t selected, uint32_t u) {
    const uint32_t first = dsv41_unit_first(u), most = dsv41_unit_selected_tiles(u) * TT_MVMUL_TILE_DIM;
    return selected <= first ? 0u : selected - first < most ? selected - first : most;
}
#if TT_DSV41_LOWLAT
// The same by a step's shape: by heads (`heads`) units 1 to TT_DSV41_HEADS_UNITS take the row's selections evenly.
#define TT_DSV41_HEADS_UNIT_TILES (TT_DSV41_SELECTED_TILES / TT_DSV41_HEADS_UNITS)
constexpr uint32_t dsv41_unit_selected_tiles(uint32_t u, bool heads) {
    return !heads                                 ? dsv41_unit_selected_tiles(u)
           : u >= 1u && u <= TT_DSV41_HEADS_UNITS ? TT_DSV41_HEADS_UNIT_TILES
                                                  : 0u;
}
constexpr uint32_t dsv41_unit_first(uint32_t u, bool heads) {
    const uint32_t before = u > TT_DSV41_HEADS_UNITS ? TT_DSV41_HEADS_UNITS : u ? u - 1u : 0u;
    return heads ? before * TT_DSV41_HEADS_UNIT_TILES * TT_MVMUL_TILE_DIM : dsv41_unit_first(u);
}
constexpr uint32_t dsv41_unit_keys(uint32_t selected, uint32_t u, bool heads) {
    const uint32_t first = dsv41_unit_first(u, heads), most = dsv41_unit_selected_tiles(u, heads) * TT_MVMUL_TILE_DIM;
    return selected <= first ? 0u : selected - first < most ? selected - first : most;
}
static_assert(TT_DSV41_SELECTED_TILES % TT_DSV41_HEADS_UNITS == 0u && TT_DSV41_HEADS_UNITS < TT_DSV41_ROW_UNITS &&
              dsv41_unit_first(TT_DSV41_ROW_UNITS, true) == TT_DSV41_SELECTED_TILES * TT_MVMUL_TILE_DIM &&
              dsv41_unit_keys(TT_DSV41_SELECT_TOP, TT_DSV41_HEADS_UNITS, true) ==
                  TT_DSV41_HEADS_UNIT_TILES * TT_MVMUL_TILE_DIM &&
              dsv41_unit_keys(TT_DSV41_SELECT_TOP, TT_DSV41_HEADS_UNITS + 1u, true) == 0u &&
              dsv41_unit_keys(100u, 2u, false) == dsv41_unit_keys(100u, 2u) &&
              TT_DSV41_HEADS_UNIT_TILES * TT_MVMUL_TILE_DIM * 4u + 16u <= 2u * TT_DSV41_POSITIONS_BYTES);
#endif
static_assert(dsv41_unit_first(TT_DSV41_ROW_UNITS) == TT_DSV41_SELECTED_TILES * TT_MVMUL_TILE_DIM &&
              dsv41_unit_first(2u) == dsv41_unit_first(1u) + dsv41_unit_selected_tiles(1u) * TT_MVMUL_TILE_DIM &&
              dsv41_unit_selected_tiles(1u) <= TT_DSV41_UNIT_TILES &&
              TT_DSV41_WINDOW_TILES + TT_DSV41_APPEND_TILES + TT_DSV41_UNIT0_SELECTED_TILES <= TT_DSV41_UNIT_TILES);
#define TT_DSV41_UNIT_DEBUG_BYTES 0x40000u
#if TT_DSV41_LOWLAT
// A scanned row's unit's positions of a pass in its debug slot (TT_DSV41_UNIT_POSITIONS_DEBUG): a slot's bytes.
constexpr uint32_t dsv41_positions_debug_bytes(bool heads) {
    return heads ? TT_DSV41_HEADS_UNIT_TILES * TT_MVMUL_TILE_DIM * 4u : TT_DSV41_POSITIONS_BYTES;
}
#endif
// The units' k = c log2(e) (TtDsv41AttnJob scale_bits) at the model's softmax scale c = 512^-1/2.
#define TT_DSV41_ATTN_SCALE_BITS 0x3D8293EEu
#define TT_DSV41_UNIT_KEYS_ADDR TT_DSV41_MOE_PART_X_ADDR
// The append tile, the keys' last tile.
#define TT_DSV41_UNIT_APPEND_ADDR                                                                                      \
    (TT_DSV41_UNIT_KEYS_ADDR + (TT_DSV41_UNIT_TILES - TT_DSV41_APPEND_TILES) * TT_DSV41_ATTN_TILE_BYTES)
#define TT_DSV41_UNIT_ROW_ADDR (TT_DSV41_UNIT_KEYS_ADDR + TT_DSV41_UNIT_TILES * TT_DSV41_ATTN_TILE_BYTES)
// The window unit's (TtDsv41AttnJob) face of ones, P, output and job with its cycles, below a wo_a caster's
// scratch (attention members may be casters). The stash lies under the output's O: P's reads of it come
// before any O pack. The gather stages under the output too, its scratch under P. The cycles: the unit's
// (TtDsv41AttnJob), then the gather's and the conversion's. Past the cycles, up to the wo_a outputs, a run's earlier
// users' entries as a later row's attention member pulls them (TT_DSV41_RUN_ENTRIES_ADDR): past the q_b x,
// in a part's second words slot.
#define TT_DSV41_UNIT_ONES_ADDR (TT_DSV41_UNIT_ROW_ADDR + TT_DSV41_ROW_ENTRY_BYTES)
#define TT_DSV41_UNIT_P_ADDR ((TT_DSV41_UNIT_ONES_ADDR + TT_DSV41_ATTN_ONES_BYTES + 63u) & ~63u)
#define TT_DSV41_UNIT_OUT_ADDR (TT_DSV41_UNIT_P_ADDR + TT_DSV41_UNIT_TILES * TT_DSV41_ATTN_P_TILE_BYTES)
#define TT_DSV41_UNIT_STASH_ADDR TT_DSV41_UNIT_OUT_ADDR
#define TT_DSV41_UNIT_STAGED_ADDR TT_DSV41_UNIT_OUT_ADDR
#define TT_DSV41_UNIT_SCRATCH_ADDR TT_DSV41_UNIT_P_ADDR
#define TT_DSV41_UNIT_JOB_ADDR (TT_DSV41_UNIT_OUT_ADDR + TT_DSV41_ATTN_OUTPUT_BYTES)
#define TT_DSV41_UNIT_CYCLES_ADDR (TT_DSV41_UNIT_JOB_ADDR + 256u)
#define TT_DSV41_UNIT_GATHER_CYCLES_ADDR (TT_DSV41_UNIT_CYCLES_ADDR + 4u * (1u + TT_DSV41_ATTN_PHASES))
// A unit member's merges: unit u's head groups 2u and 2u + 1 of its row, from the row's partials pulled
// into its keys once every unit of the row is done: merge j's partial m's O ([chunk][head][16] BF16), then its sums
// and maxima. Past them the merges' sinks, the weights' scratch, the outputs, then the merges' cycles
// (TtDsv41MergeJob's, 32 B) and the pull's. Check launches copy the outputs and cycles to the unit's debug slot at
// TT_DSV41_UNIT_MERGE_DEBUG.
#define TT_DSV41_UNIT_MERGES 2u
#define TT_DSV41_MERGE_IN_BYTES (TT_DSV41_MERGE_O_BYTES + 2u * TT_DSV41_MERGE_STATS_BYTES)
constexpr uint32_t dsv41_unit_merge_in(uint32_t j, uint32_t m) {
    return TT_DSV41_UNIT_KEYS_ADDR + (j * TT_DSV41_ROW_UNITS + m) * TT_DSV41_MERGE_IN_BYTES;
}
#define TT_DSV41_UNIT_MERGE_SINKS_ADDR dsv41_unit_merge_in(TT_DSV41_UNIT_MERGES, 0u)
#define TT_DSV41_UNIT_MERGE_WEIGHTS_ADDR                                                                               \
    (TT_DSV41_UNIT_MERGE_SINKS_ADDR + TT_DSV41_UNIT_MERGES * TT_DSV41_MERGE_STATS_BYTES)
#define TT_DSV41_UNIT_MERGE_OUT_ADDR                                                                                   \
    ((TT_DSV41_UNIT_MERGE_WEIGHTS_ADDR + TT_DSV41_ROW_UNITS * TT_DSV41_MERGE_WEIGHTS_BYTES + 63u) & ~63u)
#define TT_DSV41_UNIT_MERGE_CYCLES_ADDR (TT_DSV41_UNIT_MERGE_OUT_ADDR + TT_DSV41_UNIT_MERGES * TT_DSV41_MERGE_OUT_BYTES)
#define TT_DSV41_UNIT_PULL_CYCLES_ADDR (TT_DSV41_UNIT_MERGE_CYCLES_ADDR + 32u)
// The wall clock when the member's unit was done, then the cycles from it to the row's other units done; the units
// whose partials are pulled (bit m).
#define TT_DSV41_UNIT_WAIT_CYCLES_ADDR (TT_DSV41_UNIT_PULL_CYCLES_ADDR + 4u)
#define TT_DSV41_UNIT_PULLED_ADDR (TT_DSV41_UNIT_PULL_CYCLES_ADDR + 8u)
#define TT_DSV41_UNIT_MERGE_DEBUG 0x31000u
// A scanned row's unit's positions of pass p, as its mailbox held them, in its debug slot from
// TT_DSV41_UNIT_POSITIONS_DEBUG + (the index layers at or before p, dsv41_index_layers_to, less one)
// TT_DSV41_POSITIONS_BYTES: a pass that reuses an index layer's positions copies them over that layer's. A check
// launch has TT_DSV41_UNIT_POSITIONS_SLOTS index layers at most, the release's count.
#define TT_DSV41_UNIT_POSITIONS_DEBUG 0x3C000u
#define TT_DSV41_UNIT_POSITIONS_SLOTS 8u
static_assert(dsv41_unit_selected_tiles(1u) * TT_MVMUL_TILE_DIM * 4u + 16u <= TT_DSV41_POSITIONS_BYTES &&
              TT_DSV41_UNIT_POSITIONS_DEBUG + TT_DSV41_UNIT_POSITIONS_SLOTS * TT_DSV41_POSITIONS_BYTES <=
#if TT_DSV41_LOWLAT
                  TT_DSV41_UNIT_DEBUG_BYTES &&
              TT_DSV41_UNIT_POSITIONS_DEBUG + TT_DSV41_UNIT_POSITIONS_SLOTS * dsv41_positions_debug_bytes(true) <=
#endif
                  TT_DSV41_UNIT_DEBUG_BYTES);
#if TT_DSV41_LOWLAT
// A unit's areas as a member's job goes by them (TT_DSV41_UNIT_*_ADDR's, by their start and their keys' tiles): the
// step's in the window (dsv41_unit_lay_window), under the q_b x cast, so a row's reads wait for the cast. By heads
// (dsv41_unit_lay_heads) in the ring's run 0, which an unrouted launch's dense jobs take only in their own turn, after
// the member's row job (dsv41_job_reads): a row's reads start at the pass's gather sent (dsv41_rows_ahead). The merges'
// areas lie in the keys, the same bytes from their start in both.
struct Dsv41UnitLay {
    uint32_t keys, append, row, ones, p, out, job, cycles, gather_cycles;
};
constexpr Dsv41UnitLay dsv41_unit_lay(uint32_t keys, uint32_t tiles) {
    const uint32_t row = keys + tiles * TT_DSV41_ATTN_TILE_BYTES, ones = row + TT_DSV41_ROW_ENTRY_BYTES,
                   p = (ones + TT_DSV41_ATTN_ONES_BYTES + 63u) & ~63u, out = p + tiles * TT_DSV41_ATTN_P_TILE_BYTES,
                   job = out + TT_DSV41_ATTN_OUTPUT_BYTES;
    return {keys,       row - TT_DSV41_APPEND_TILES * TT_DSV41_ATTN_TILE_BYTES, row, ones, p, out, job,
            job + 256u, job + 256u + 4u * (1u + TT_DSV41_ATTN_PHASES)};
}
constexpr uint32_t dsv41_unit_lay_end(const Dsv41UnitLay &lay) {
    return lay.cycles + 16u * (1u + TT_DSV41_ATTN_PHASES);
}
constexpr Dsv41UnitLay dsv41_unit_lay_window = dsv41_unit_lay(TT_DSV41_UNIT_KEYS_ADDR, TT_DSV41_UNIT_TILES);
constexpr Dsv41UnitLay dsv41_unit_lay_heads = dsv41_unit_lay(TT_DSV41_MOE_RING_ADDR, TT_DSV41_HEADS_UNIT_TILES);
// The gather stages a unit's selections under its output, a section's scratch under P.
constexpr uint32_t dsv41_unit_gather_sections(uint32_t tiles) {
    return (tiles + TT_DSV41_KV_SECTION_TILES - 1u) / TT_DSV41_KV_SECTION_TILES;
}
#define TT_DSV41_UNIT_GATHER_SECTIONS dsv41_unit_gather_sections(TT_DSV41_HEADS_UNIT_TILES)
// By heads a unit's sections' reads go under one transaction ID and are more than its count holds (16 tiles, 256
// keys): dsv41_unit_selected waits for those issued before a section that would pass the count, so a section alone
// must be within it.
static_assert(TT_DSV41_GATHER_KEYS <= TT_DSV41_GATHER_ID_READS,
              "a section's reads within a NoC transaction ID's count");
#if !defined(TT_FW_UNIT_ROWS)
static_assert(dsv41_unit_lay_window.append == TT_DSV41_UNIT_APPEND_ADDR &&
                  dsv41_unit_lay_window.row == TT_DSV41_UNIT_ROW_ADDR &&
                  dsv41_unit_lay_window.ones == TT_DSV41_UNIT_ONES_ADDR &&
                  dsv41_unit_lay_window.p == TT_DSV41_UNIT_P_ADDR &&
                  dsv41_unit_lay_window.out == TT_DSV41_UNIT_OUT_ADDR &&
                  dsv41_unit_lay_window.job == TT_DSV41_UNIT_JOB_ADDR &&
                  dsv41_unit_lay_window.cycles == TT_DSV41_UNIT_CYCLES_ADDR &&
                  dsv41_unit_lay_window.gather_cycles == TT_DSV41_UNIT_GATHER_CYCLES_ADDR,
              "the window's lay is the unit's areas as defined");
static_assert(dsv41_unit_lay_heads.keys % 64u == 0u && dsv41_unit_lay_heads.out % 64u == 0u &&
                  dsv41_unit_lay_end(dsv41_unit_lay_heads) <= TT_DSV41_MOE_RING_END &&
                  TT_DSV41_UNIT_PULL_CYCLES_ADDR + 16u - TT_DSV41_UNIT_KEYS_ADDR <=
                      dsv41_unit_lay_heads.append - dsv41_unit_lay_heads.keys &&
                  TT_DSV41_WINDOW_TILES + TT_DSV41_APPEND_TILES <= TT_DSV41_HEADS_UNIT_TILES &&
                  TT_DSV41_HEADS_UNIT_TILES * TT_MVMUL_TILE_DIM * TT_DSV41_KV_ENTRY_BYTES <=
                      TT_DSV41_ATTN_OUTPUT_BYTES &&
                  dsv41_unit_gather_sections(TT_DSV41_UNIT_TILES) <= TT_DSV41_UNIT_GATHER_SECTIONS &&
                  TT_DSV41_UNIT_GATHER_SECTIONS * TT_DSV41_GATHER_SCRATCH_BYTES / 2u <=
                      TT_DSV41_UNIT_TILES * TT_DSV41_ATTN_P_TILE_BYTES &&
                  1u + TT_DSV41_UNIT_GATHER_SECTIONS <= TT_DSV41_ATTN_SECTIONS,
              "by heads a unit's areas, its gather's staging and its merges in the ring's run 0");
#endif
#endif
static_assert(TT_DSV41_UNIT_PULL_CYCLES_ADDR + 16u <= TT_DSV41_UNIT_APPEND_ADDR &&
                  TT_DSV41_MERGE_IN_BYTES % 64u == 0u && TT_DSV41_MERGE_OUT_BYTES % 64u == 0u &&
                  4u * (1u + TT_DSV41_MERGE_PHASES) <= 32u && sizeof(TtDsv41MergeJob) <= 256u &&
                  TT_DSV41_UNIT_CYCLES_ADDR + 16u * (1u + TT_DSV41_ATTN_PHASES) - TT_DSV41_UNIT_KEYS_ADDR <=
                      TT_DSV41_UNIT_MERGE_DEBUG &&
                  TT_DSV41_UNIT_MERGE_DEBUG + TT_DSV41_UNIT_PULL_CYCLES_ADDR + 16u - TT_DSV41_UNIT_MERGE_OUT_ADDR <=
                      TT_DSV41_UNIT_POSITIONS_DEBUG,
              "a unit member's merges below its row's entry, their copies in its debug slot");
// A scanner's layer of the step: in DRAM at TT_DSV41_SCANS_DRAM_ADDR + (the layer's scan set * the chip's
// scanners + its index) * TT_DSV41_STEP_SCAN_BYTES (TT_DSV41_SCAN_SETS sets at most), read whole to
// TT_DSV41_SCAN_AREA_ADDR (its addresses there). It pulls its block users' index q and weights once every router tile's
// index q and weights holders show the layer: user i (block user user[i]) at q_addr + i * dsv41_scan_user_bytes (of
// the launch's rows a user), its q's spans (its pieces' groups placed at dsv41_scan_q_exp_at, dsv41_scan_q_datums_at),
// then its weights BF16 (dsv41_index_w_at, the rest zero), through stage_addr (dsv41_scan_stage_bytes: each router
// tile's pieces of the user, then each one's weights), or copies them from the user's home scanner (home[i]'s
// coordinate, the user its slot home_slot[i] there,
// this scanner its copier copier[i]; home[i] 0 for a user it pulls, copier[i] then its copiers' count). Then its scan
// job runs with its select through the collect (the job's nonce the layer, which the scanner writes at step
// 0; its ready line dsv41_scan_ready; BRISC, TRISC2 and TRISC0 filter parts 0 to 2); with send_addr (the chip's tau
// sender, a scanner: [place][block row] tau lines, then its done line, a scratch line a place and an ack line for each
// of the chip's `acks` collecting scanners), once its scan is done and every block row's line of its own place (the
// chip's collects write them) carries the layer, it sends them down the AG8 (TT_DSV41_PIECE_INDEX_TAU), reads each
// other place's from its router tile's index tau holder once its flag shows the layer, writes the layer to its done
// line, and leaves once every ack line shows the layer (the collectors have read their lines). Only the sender polls
// the router tiles (some are hubs, whose NoC 1 reads the pumps). With debug_dram, its scores and its select's lines
// (debug_bytes from scores_addr) go to that address on its channel. The area lies past the unit q (which other members
// write at any time) and below the repackers' areas, so a scanner is no repacker; once the layer's q_b x casts are in
// (dsv41_q_b_x_in: a member's window takes them), nothing but the scan uses it before the select, after which the
// units' gathers and the parts' x take it (their casts once every scanner of the chip has counted itself done at
// TT_DSV41_ROUTER_MERGES_ADDR).
#define TT_DSV41_SCANS_DRAM_ADDR 0x38800000u
#define TT_DSV41_STEP_SCAN_BYTES 8192u
#define TT_DSV41_STEP_SCAN_USERS 8u
constexpr uint32_t dsv41_scan_user_bytes(uint32_t user_rows) {
    return dsv41_index_q_spans(user_rows) * (TT_DSV41_SCAN_SPAN_BYTES + TT_DSV41_SCAN_W_SPAN_BYTES);
}
constexpr uint32_t dsv41_scan_stage_bytes(uint32_t user_rows) {
    return TT_DSV41_BLOCK_CHIPS * (dsv41_index_q_user_bytes(user_rows) + dsv41_index_w_user_bytes(user_rows));
}
#define TT_DSV41_SCAN_AREA_ADDR TT_DSV41_UNIT_KEYS_ADDR
#define TT_DSV41_SCAN_AREA_END TT_DSV41_REPACK_ATTENDS_ADDR
// A scanner reads its descriptor before the layer's q_b x lands (dsv41_q_b_x_in).
static_assert(TT_DSV41_SCAN_AREA_ADDR + TT_DSV41_STEP_SCAN_BYTES <= TT_DSV41_MOE_Q_B_X_ADDR);
// A scanner's compress job: its block a step (dsv41_compress_extras_bytes on the scanner's channel, 0
// for none), its weights (compressor.norm then k_norm, TT_DSV41_COMPRESS_WEIGHTS_BYTES a layer, pass l's its layer
// slot's, dsv41_pass_slot), wk's bytes a layer past the job's wk_dram, and its user (the chip's, its slabs' index).
struct TtDsv41CompressStep {
    uint32_t extras;
    uint32_t weights;
#if TT_DSV41_LOWLAT
    // 1: a key writer with no job (extras 0), on a chip that homes no row: its shard's writer of the homes' users of
    // its number.
    uint32_t writer;
#else
    uint32_t reserved0;
#endif
    uint32_t wk_bytes;
    uint32_t user;
    // As a key writer: bit TT_DSV41_KEYS_PIECES q + i of the two words, the KEYS piece i of place q it
    // takes a layer.
    uint32_t keys[2];
    // Its run's users before it (the chip users before `user`, 0 for a user alone): its new entries'
    // segment holds their new keys before its own, and its KEYS pieces go to the first one's key writer.
    uint32_t earlier;
    // The entries its user's dealt index groups hold: a looped launch's step whose rows
    // would complete an entry past them fails (TT_DSV41_LOOP_DEALT).
    uint32_t dealt;
    // A turn's job: its new entries go to its block's other chips' copies of its
    // stream's main KV (TT_DSV41_PIECE_MADE), in the step its word names (dsv41_turn_word). 0: no turn's.
    uint32_t turn;
    uint32_t reserved;
};
struct TtDsv41StepScan {
    uint32_t users;
    uint32_t q_addr;
    uint32_t stage_addr;
    uint32_t debug_dram;
    uint32_t scores_addr;
    uint32_t debug_bytes;
    uint32_t send_addr;
    uint32_t acks;
    uint32_t collectors_addr; // the tau sender's: its acks' collectors (TtDsv41SelectPeer: coordinate, lines-in line)
    // Its compress job, which the scanner keeps a copy of past its area.
    TtDsv41CompressStep compress;
    uint32_t unscanned[2];
    uint16_t user[TT_DSV41_STEP_SCAN_USERS];
    uint16_t home[TT_DSV41_STEP_SCAN_USERS];
    uint8_t home_slot[TT_DSV41_STEP_SCAN_USERS];
    uint8_t copier[TT_DSV41_STEP_SCAN_USERS];
    TtDsv41ScanJob job;
};
// A scanner's compress job in the member's scratch, idle all layer on an x.9 member (no gather, holder,
// q_a, cast or q_b job): its block a step read to TT_DSV41_COMPRESS_JOB_ADDR (the job, its entries' RoPE rows at
// rope_addr, its user's page table at table_addr), its rows' 16 slabs pushed to it (place p's compressor job k's at
// dsv41_compress_slab_addr, the layer to dsv41_compress_slab_flag after it; the kv jobs' sums of squares
// its rows' scales at the job's scales_addr), then its other areas as the host lays them out from
// dsv41_compress_slabs_end, up to TT_DSV41_COMPRESS_AREA_END. The block (a RoPE row an entry), the slabs and what
// follows them to that end go by the launch's rows a user. Its cycles_addr gets the job's clocks at its begin,
// reads, rows and end, then its new entries' scan's begin (its run's end) and end, then its clock once its
// last row's state is left and its first row's pair's is in.
#define TT_DSV41_COMPRESS_JOB_ADDR TT_DSV41_MOE_SHARED_ADDR
#define TT_DSV41_COMPRESS_JOB_BYTES 256u
// The job's line once it has run, its block's last: the layer, its new keys' count and where they are
// packed (its index_addr), for its run's later users' scanners. Its main KV writes are acknowledged by then. Its last
// word is the layer earlier, once its last row's state is in its stream's ring, acknowledged: its run's
// next user's first row pools with it from an odd position.
#define TT_DSV41_COMPRESS_RAN_ADDR (TT_DSV41_COMPRESS_JOB_ADDR + TT_DSV41_COMPRESS_JOB_BYTES - 16u)
#define TT_DSV41_COMPRESS_STATE_AT 12u
// A key writer's line, the block's line before that one (a hang's report): the pieces of the layer it expects
// (TtDsv41CompressStep's keys, in a looped launch its own from its chip's positions words), then those it has written.
#define TT_DSV41_KEYS_LINE_ADDR (TT_DSV41_COMPRESS_RAN_ADDR - 16u)
// The line before it, what a looped launch's writer derived those pieces from: the layer's ratio (0 where it derived
// none: the pieces are its descriptor's), the steps its tile had run, and its own user's position word.
#define TT_DSV41_KEYS_DERIVED_ADDR (TT_DSV41_KEYS_LINE_ADDR - 16u)
// What a looped launch's member found (TT_EP32_ERROR_LOOP), the tile's first, in the 16 B
// after its result (TT_DSV41_SELECT_OVER_ADDR's, another error's): a value it derived from its chip's positions words
// against the host's of the launch's first step, or against what arrived. `user` the block user, `place` a place or
// a segment, `want` and `want_keys` the member's own.
#define TT_DSV41_LOOP_OVER_ADDR TT_EP32_COUNT_RESULT_ADDR
enum TtDsv41LoopWhat : uint8_t {
    TT_DSV41_LOOP_MASK = 1u,     // A scanner's segment `place`'s mask: its first row's end, its masked groups.
    TT_DSV41_LOOP_POSITION = 2u, // A compress job's position.
    TT_DSV41_LOOP_ROPE = 3u,     // A compress job's new entries' RoPE rows: `place` the entry, the first word apart.
    TT_DSV41_LOOP_CHUNK = 4u,    // A compress job's index chunk `place`'s address, and its mask.
    TT_DSV41_LOOP_PAGE = 5u,     // A compress job's chunk `place` on an index page (`want`) its block does not grant.
    TT_DSV41_LOOP_FIRST = 6u,    // Its new entries' segment's first entry.
    TT_DSV41_LOOP_KEYS = 7u,     // A key writer's expected pieces: the two words' xor in `want` and `got`.
    TT_DSV41_LOOP_PIECE = 8u,    // A KEYS piece of place `place` as it arrived: its first entry and its keys.
    TT_DSV41_LOOP_DEALT = 9u,    // A user past its dealt groups: the entries its rows reach against those dealt.
    TT_DSV41_LOOP_SPAN = 10u,    // A segment `place` with more than two masked groups.
};
struct TtDsv41LoopOver {
    uint8_t what;
    uint8_t place;
    uint16_t user;
    uint32_t want;
    uint32_t got;
    uint16_t want_keys;
    uint16_t got_keys;
};
static_assert(sizeof(TtDsv41LoopOver) == TT_EP32_ENDS_ADDR - TT_DSV41_LOOP_OVER_ADDR);
#define TT_DSV41_COMPRESS_TABLE_BYTES ((TT_DSV41_KV_PAGES * 4u + 63u) & ~63u)
constexpr uint32_t dsv41_compress_extras_bytes(uint32_t user_rows) {
    return TT_DSV41_COMPRESS_JOB_BYTES + user_rows * TT_DSV41_COMPRESS_ROPE_BYTES + TT_DSV41_COMPRESS_TABLE_BYTES;
}
constexpr uint32_t dsv41_compress_slabs_addr(uint32_t user_rows) {
    return TT_DSV41_COMPRESS_JOB_ADDR + dsv41_compress_extras_bytes(user_rows);
}
#define TT_DSV41_COMPRESS_SLABS (TT_DSV41_BLOCK_CHIPS * TT_DSV41_COMPRESS_JOBS)
constexpr uint32_t dsv41_compress_slab_addr(uint32_t user_rows, uint32_t p, uint32_t k) {
    return dsv41_compress_slabs_addr(user_rows) +
           (TT_DSV41_COMPRESS_JOBS * p + k) * dsv41_compress_user_bytes(user_rows);
}
constexpr uint32_t dsv41_compress_slab_flag(uint32_t user_rows, uint32_t p, uint32_t k) {
    return dsv41_compress_slab_addr(user_rows, TT_DSV41_BLOCK_CHIPS, 0u) + (TT_DSV41_COMPRESS_JOBS * p + k) * 16u;
}
// A user's new index keys as its compress job packs them at index_addr: [key][dim] exponents, then
// [key][dim] datums of TT_DSV41_INDEX_KEY_DATUMS (dsv41_compress_keys_bytes of the launch's rows a user). A KEYS piece:
// its TtDsv41KeysLine, then the keys. A place's piece i
// + 2 v is chunk i of the two its user's keys touch, v the user's place in its run (0 for a user alone):
// a run's pieces of a chunk all go to its first user's key writer, which takes them one at a time. A run's keys of
// its own chip's shard go there too, as pieces written straight to the writer.
struct TtDsv41KeysLine {
    uint32_t coord; // The chunk's DRAM endpoint.
    uint32_t dram;
    uint32_t entry; // The first key's.
    uint32_t keys;
};
constexpr uint32_t dsv41_keys_piece_bytes(uint32_t user_rows) {
    return uint32_t(sizeof(TtDsv41KeysLine)) + dsv41_compress_keys_bytes(user_rows);
}
// A key writer's KEYS pieces past its slabs' flags: place q's piece i's at dsv41_keys_slot(user_rows, q,
// i), the layer at dsv41_keys_flag(user_rows, q, i), and the chunk it read-modify-writes at dsv41_keys_chunk. A place
// has two pieces a user of the longest run of the launch's rows a user (dsv41_keys_pieces, TT_DSV41_KEYS_PIECES at
// most).
#define TT_DSV41_KEYS_PIECES (2u * TT_DSV41_MAX_RUN_USERS)
constexpr uint32_t dsv41_keys_pieces(uint32_t user_rows) {
    return 2u * (TT_DSV41_MAX_RUN_ROWS / user_rows);
}
constexpr uint32_t dsv41_keys_slot(uint32_t user_rows, uint32_t q, uint32_t i) {
    return dsv41_compress_slab_flag(user_rows, TT_DSV41_BLOCK_CHIPS, 0u) +
           (dsv41_keys_pieces(user_rows) * q + i) * dsv41_keys_piece_bytes(user_rows);
}
constexpr uint32_t dsv41_keys_flag(uint32_t user_rows, uint32_t q, uint32_t i) {
    return dsv41_keys_slot(user_rows, TT_DSV41_BLOCK_CHIPS, 0u) + (dsv41_keys_pieces(user_rows) * q + i) * 16u;
}
constexpr uint32_t dsv41_keys_chunk(uint32_t user_rows) {
    return (dsv41_keys_flag(user_rows, TT_DSV41_BLOCK_CHIPS, 0u) + 63u) & ~63u;
}
constexpr uint32_t dsv41_compress_slabs_end(uint32_t user_rows) {
    return dsv41_keys_chunk(user_rows) + TT_DSV41_INDEX_CHUNK_BYTES;
}
static_assert(dsv41_keys_piece_bytes(TT_DSV41_MIN_USER_ROWS) % 16u == 0u &&
                  dsv41_keys_piece_bytes(TT_DSV41_MAX_USER_ROWS) % 16u == 0u &&
                  dsv41_keys_piece_bytes(TT_DSV41_MAX_USER_ROWS) <= TT_DSV41_PIECE_BYTES &&
                  TT_DSV41_INDEX_CHUNK_BYTES % 64u == 0u &&
                  TT_DSV41_BLOCK_CHIPS * TT_DSV41_KEYS_PIECES <= 8u * sizeof(TtDsv41CompressStep::keys) &&
                  dsv41_keys_pieces(TT_DSV41_MIN_USER_ROWS) == TT_DSV41_KEYS_PIECES &&
                  TT_DSV41_MAX_RUN_ROWS <= TT_DSV41_INDEX_CHUNK_KEYS,
              "a key writer's pieces a bit each; a run's new keys in its new entries' segment's first chunk");
#define TT_DSV41_COMPRESS_AREA_END TT_DSV41_MOE_SHARED_HIDDEN_ADDR
#define TT_DSV41_COMPRESS_WEIGHTS_BYTES ((TT_DSV41_HEAD_DIM + TT_DSV41_INDEX_DIM) * 4u)
static_assert(sizeof(TtDsv41CompressJob) <= TT_DSV41_COMPRESS_JOB_BYTES - 48u &&
              TT_DSV41_COMPRESS_JOB_ADDR % 64u == 0u && dsv41_compress_slabs_addr(TT_DSV41_MIN_USER_ROWS) % 64u == 0u &&
              dsv41_compress_slabs_addr(TT_DSV41_MAX_USER_ROWS) % 64u == 0u &&
              dsv41_compress_slabs_end(TT_DSV41_MAX_USER_ROWS) <= TT_DSV41_COMPRESS_AREA_END);

// A user's home scanner pulls and places its q and weights once a chip: user i's line of the layer + 1 at
// dsv41_scan_placed(i) once placed; each of its other scanners (copier c) copies them from there and writes the same
// to dsv41_scan_ack(i, c). The home leaves its scan only once every copier's is in. The lines (then the select's ready
// line) lie at the descriptor's end, which its read zeroes each layer. A user's scanners: 17 of its groups and its
// compressor's.
#define TT_DSV41_SCAN_COPIERS 17u
#define TT_DSV41_SCAN_LINKS_AT                                                                                         \
    (TT_DSV41_STEP_SCAN_BYTES - (TT_DSV41_STEP_SCAN_USERS * (1u + TT_DSV41_SCAN_COPIERS) + 1u) * 16u)
constexpr uint32_t dsv41_scan_placed(uint32_t i) {
    return TT_DSV41_SCAN_AREA_ADDR + TT_DSV41_SCAN_LINKS_AT + i * 16u;
}
constexpr uint32_t dsv41_scan_ack(uint32_t i, uint32_t c) {
    return dsv41_scan_placed(TT_DSV41_STEP_SCAN_USERS) + (i * TT_DSV41_SCAN_COPIERS + c) * 16u;
}
constexpr uint32_t dsv41_scan_ready() {
    return dsv41_scan_ack(TT_DSV41_STEP_SCAN_USERS, 0u);
}
static_assert(sizeof(TtDsv41StepScan) % 16u == 0u && TT_DSV41_MAX_BLOCK_ROWS <= 64u * TT_DSV41_MIN_USER_ROWS &&
              dsv41_scan_user_bytes(TT_DSV41_MIN_USER_ROWS) % 64u == 0u &&
              dsv41_scan_user_bytes(TT_DSV41_MAX_USER_ROWS) % 64u == 0u && TT_DSV41_SCAN_AREA_ADDR % 64u == 0u &&
              TT_DSV41_SCAN_AREA_ADDR + TT_DSV41_STEP_SCAN_BYTES <= TT_DSV41_SCAN_AREA_END);
static_assert(TT_DSV41_WINDOW_SLOTS >= TT_DSV41_WINDOW + 16u && sizeof(TtDsv41RowEntry) <= TT_DSV41_ROW_ENTRY_BYTES &&
              TT_DSV41_ROW_ENTRY_BYTES % 64u == 0u && TT_DSV41_WINDOW_BYTES % 64u == 0u &&
              TT_DSV41_UNIT_Q_ADDR + TT_DSV41_ATTN_Q_BYTES <= TT_DSV41_UNIT_KEYS_ADDR &&
              TT_DSV41_UNIT_TILES * TT_DSV41_ATTN_HEAD_ROWS_BYTES <= TT_DSV41_ATTN_O_BYTES &&
              TT_DSV41_UNIT_TILES * TT_MVMUL_TILE_DIM * TT_DSV41_KV_ENTRY_BYTES <= TT_DSV41_ATTN_OUTPUT_BYTES &&
              TT_DSV41_GATHER_SCRATCH_BYTES <= TT_DSV41_UNIT_TILES * TT_DSV41_ATTN_P_TILE_BYTES &&
              TT_DSV41_UNIT_TILES <= 2u * TT_DSV41_KV_SECTION_TILES && TT_DSV41_UNIT_SCRATCH_ADDR % 64u == 0u &&
              TT_DSV41_UNIT_STAGED_ADDR % 64u == 0u && sizeof(TtDsv41AttnJob) <= 256u && sizeof(TtDsv41KvJob) <= 256u &&
              TT_DSV41_UNIT_CYCLES_ADDR + 16u * (1u + TT_DSV41_ATTN_PHASES) <= dsv41_wo_a_out(TT_DSV41_WAVE_SLOTS) &&
              TT_DSV41_UNIT_CYCLES_ADDR + 16u * (1u + TT_DSV41_ATTN_PHASES) - TT_DSV41_UNIT_KEYS_ADDR <=
                  TT_DSV41_UNIT_DEBUG_BYTES);
// The coordinates a hub holds (TT_DSV41_HUB_COORDS_ADDR) of its chip's attention members and repackers, by index, and
// its users' compressor scanners, by chip user; and each Engram module's lookup whose bucket the chip holds
// (dsv41_engram_place_lookup).
struct TtDsv41HubCoords {
    uint16_t attend[TT_DSV41_MAX_ATTENDS];
    uint16_t repack[TT_DSV41_MAX_REPACKS];
    uint16_t compress[TT_DSV41_MAX_CHIP_USERS];
    uint16_t engram_lookup[TT_DSV41_ENGRAM_MODULES];
};
static_assert(sizeof(TtDsv41HubCoords) <= TT_DSV41_HUB_HOMES_ADDR - TT_DSV41_HUB_COORDS_ADDR);
// The block rows a hub's chip is home to (its place's TT_DSV41_MAX_HOME_ROWS at most, in order): each one's
// home collect's coordinate and home_addr under a scan set's deal.
#define TT_DSV41_MAX_HOME_ROWS (TT_DSV41_MAX_BLOCK_ROWS / TT_DSV41_BLOCK_CHIPS)
struct TtDsv41HubHomes {
    uint32_t addr[TT_DSV41_MAX_HOME_ROWS];
    uint16_t coord[TT_DSV41_MAX_HOME_ROWS];
};
static_assert(sizeof(TtDsv41HubHomes) == 192u);
static_assert(sizeof(TtDsv41HubCoords) <= 128u && __builtin_offsetof(TtDsv41HubCoords, compress) % 16u == 0u &&
              dsv41_repack_o_datums(TT_DSV41_Q_GROUP_ROWS) <= TT_DSV41_REPACK_PIECES_ADDR &&
              dsv41_repack_o_flag(0u) % 16u == 0u && TT_DSV41_UNIT_Q_FLAG_ADDR + 16u <= TT_DSV41_MOE_Q_B_X_FLAGS_ADDR);
static_assert(TT_DSV41_ATTEND_ROWS <= 4u &&
              TT_DSV41_MOE_Q_B_ROWS_ADDR + TT_DSV41_Q_B_OUT_BYTES <= TT_DSV41_MOE_SHARED_END &&
              TT_DSV41_MOE_REPACKERS_ADDR % 16u == 0u && TT_DSV41_MOE_BASES_ADDR % 4u == 0u &&
              TT_DSV41_MOE_BASES_ADDR + sizeof(TtDsv41Bases) <= TT_DSV41_MOE_FLAGS_ADDR);
// Past the flags: an attention member's rows' kv, piece p's at dsv41_attend_kv(slot, p); a repacker's kv
// in, chunk c's at dsv41_repack_kv(c) (the exponents, then the datums, of its group's rows' span of its half's kv job's
// chunks, dsv41_kv_span), its flag (its wave's nonce, after it on one virtual channel) past them.
#define TT_DSV41_ROW_KV_ADDR ((TT_DSV41_LATE_Q_FLAG_ADDR + 16u + 63u) & ~63u)
constexpr uint32_t dsv41_attend_kv(uint32_t slot, uint32_t p) {
    return TT_DSV41_ROW_KV_ADDR + (slot * TT_DSV41_BLOCK_CHIPS + p) * TT_DSV41_KV_SLOT_BYTES;
}
#define TT_DSV41_REPACK_KV_ROWS (2u * TT_DSV41_Q_GROUP_ROWS)
constexpr uint32_t dsv41_repack_kv(uint32_t c) {
    return TT_DSV41_ROW_KV_ADDR + c * TT_DSV41_REPACK_KV_ROWS * (TT_MVMUL_TILE_DIM + 1u);
}
#define TT_DSV41_REPACK_KV_FLAG_ADDR dsv41_repack_kv(TT_DSV41_KV_CHUNKS)
// A repacker's q_a sums of squares in, past its kv's flag: q_a job j's (FP32, its group's rows) at
// dsv41_repack_squares(j), their flags (its wave's nonce, after each on one virtual channel) past them.
constexpr uint32_t dsv41_repack_squares(uint32_t j) {
    return TT_DSV41_REPACK_KV_FLAG_ADDR + 16u + j * TT_DSV41_Q_GROUP_ROWS * 4u;
}
constexpr uint32_t dsv41_repack_squares_flag(uint32_t j) {
    return dsv41_repack_squares(TT_DSV41_QKV_Q_A_JOBS) + j * 16u;
}
// An attention member's append, past its rows' kv: its user's rows' window entries (each chunk's
// exponent, then its datums), row j's at dsv41_user_entry(j), their flags (the layer, after it on one virtual channel)
// past the entries of the most rows a user has, so that nothing here moves with a launch's rows, then (from a line of
// 64 B, as its DRAM read lands) the window's kv_norm weights, the row's kv as one BFP8 block of its chunks, its RoPE
// chunks' cosines and sines (a row each, FP32), the kv's sum of squares (a packed quad of FP32 rows) and, for a user's
// last row, the window's exponent lines that its user's slots touch (each run's, a line a chunk). The chip's attention
// members' coordinates, as a repacker reads them, at TT_DSV41_REPACK_ATTENDS_ADDR.
#define TT_DSV41_WINDOW_ENTRY_BYTES (TT_DSV41_ATTN_CHUNKS * (TT_MVMUL_TILE_DIM + 1u))
// The significant bits of a window entry's datums that the unit's one multiplier phase reads: the entry's pack rounds
// each datum to them, in BFP8's 7 magnitude bits.
#define TT_DSV41_WINDOW_ENTRY_BITS 5u
constexpr uint32_t dsv41_user_entry(uint32_t j) {
    return dsv41_attend_kv(TT_DSV41_ATTEND_ROWS, 0u) + j * TT_DSV41_WINDOW_ENTRY_BYTES;
}
constexpr uint32_t dsv41_user_entry_flag(uint32_t j) {
    return dsv41_user_entry(TT_DSV41_MAX_USER_ROWS) + j * 16u;
}
#define TT_DSV41_KV_NORM_ADDR ((dsv41_user_entry_flag(TT_DSV41_MAX_USER_ROWS) + 63u) & ~63u)
#define TT_DSV41_KV_BLOCK_ADDR (TT_DSV41_KV_NORM_ADDR + TT_DSV41_KV_NORM_LAYER_BYTES)
#define TT_DSV41_KV_ROPE_ADDR (TT_DSV41_KV_BLOCK_ADDR + TT_DSV41_WINDOW_ENTRY_BYTES)
#define TT_DSV41_KV_TOTAL_ADDR (TT_DSV41_KV_ROPE_ADDR + TT_DSV41_MERGE_ROPE_CHUNKS * TT_MVMUL_TILE_DIM * 4u)
#define TT_DSV41_KV_LINES_ADDR (TT_DSV41_KV_TOTAL_ADDR + 4u * TT_MVMUL_TILE_DIM * 4u)
#define TT_DSV41_KV_LINE_RUNS 2u
// The user's last row's write-back, staged in step 0 past the lines, as the wo_a casts take the row's entry
// once its merges are done: its window's channel and DRAM address of the pass, then each run's first row, slot and
// rows (none for another row), and the rows of them before its user's own (`earlier`,
// a run's earlier users').
struct TtDsv41WriteBack {
    uint32_t coord, dram, runs, earlier;
    uint32_t first[TT_DSV41_KV_LINE_RUNS], slot[TT_DSV41_KV_LINE_RUNS], rows[TT_DSV41_KV_LINE_RUNS];
};
#define TT_DSV41_KV_WRITE_BACK_ADDR (TT_DSV41_KV_LINES_ADDR + TT_DSV41_KV_LINE_RUNS * TT_DSV41_ATTN_CHUNKS * 16u)
// A run's row past its first user's: its member holds only its own user's entries, so it pulls each
// earlier user's (that user's entries, then their flags, as the user's last row's member holds them; user v's at
// dsv41_run_entries(v)) past the unit's cycles, an area its step has to itself from its row's entry in until its
// merges are counted done (a wo_a part's words take it then). The area is a part's words slot of wave 1
// (dsv41_part_words(1)), owned by phase and not by address: the pulls from the row's entry in until its append tile
// is built, before its unit; then nobody until the chip's merges of the pass are counted; then the words part k - 1
// pushes for wave 1, until this tile's part has taken them, which is before its row of the next pass comes in.
// That rests on the merges' count being a pass a chip and on a tile ending a pass's jobs before the next pass's: a
// count by wave or a second area here must give the run's entries a place of their own first.
// Run row j's entry at a member whose user's rows follow `earlier` rows of its
// run. An earlier user's pull of user_rows rows (its entries, then their flags) is whole 64 B, the next user's
// after it.
constexpr uint32_t dsv41_user_entries_bytes(uint32_t user_rows) {
    return (user_rows * (TT_DSV41_WINDOW_ENTRY_BYTES + 16u) + 63u) & ~63u;
}
#define TT_DSV41_RUN_ENTRIES_ADDR (TT_DSV41_UNIT_CYCLES_ADDR + 16u * (1u + TT_DSV41_ATTN_PHASES))
constexpr uint32_t dsv41_run_entries(uint32_t user_rows, uint32_t user) {
    return TT_DSV41_RUN_ENTRIES_ADDR + user * dsv41_user_entries_bytes(user_rows);
}
// The users before a run's last at most (dsv41_run_fits), and the area's end: theirs at the fewest rows a user.
#define TT_DSV41_RUN_EARLIER_USERS (TT_DSV41_MAX_RUN_USERS - 1u)
#define TT_DSV41_RUN_ENTRIES_END dsv41_run_entries(TT_DSV41_MIN_USER_ROWS, TT_DSV41_RUN_EARLIER_USERS)
#if TT_DSV41_LOWLAT
// A member's entry of row j of its row's draft block (a pair's, dsv41_draft_block_rows), its user's first: past the
// rows a user's entries hold, a row's lies in the write-back's lines' area, which a draft step's row leaves (its
// block's rows are written to no ring), from a whole 64 B as its source's is. Its flag is dsv41_user_entry_flag's.
#define TT_DSV41_BLOCK_ENTRIES_ADDR ((TT_DSV41_KV_LINES_ADDR + 63u) & ~63u)
constexpr uint32_t dsv41_block_entry(uint32_t j) {
    return j < TT_DSV41_MAX_USER_ROWS
               ? dsv41_user_entry(j)
               : TT_DSV41_BLOCK_ENTRIES_ADDR + (j - TT_DSV41_MAX_USER_ROWS) * TT_DSV41_WINDOW_ENTRY_BYTES;
}
static_assert(dsv41_block_entry(TT_DSV41_PAIR_ROWS - 1u) <= TT_DSV41_KV_WRITE_BACK_ADDR &&
                  dsv41_user_entry_flag(TT_DSV41_PAIR_ROWS - 1u) <= TT_DSV41_KV_NORM_ADDR &&
                  TT_DSV41_BLOCK_ENTRIES_ADDR % 64u == dsv41_user_entry(0u) % 64u,
              "a pair's draft block's rows' entries and flags at a member, the last ones in the lines' area and "
              "under the kv_norm weights");
#endif
constexpr uint32_t dsv41_run_entry(uint32_t user_rows, uint32_t earlier, uint32_t j) {
    return j < earlier ? dsv41_run_entries(user_rows, j / user_rows) + j % user_rows * TT_DSV41_WINDOW_ENTRY_BYTES
#if TT_DSV41_LOWLAT
                       : dsv41_block_entry(j - earlier);
#else
                       : dsv41_user_entry(j - earlier);
#endif
}
// Whether a run's earlier users' pulls at user_rows rows a user end inside the area, each one's flags congruent with
// their source mod 64.
constexpr bool dsv41_run_entries_fit(uint32_t user_rows) {
    return dsv41_run_entries(user_rows, TT_DSV41_MAX_RUN_ROWS / user_rows - 1u) <= TT_DSV41_RUN_ENTRIES_END &&
           user_rows * TT_DSV41_WINDOW_ENTRY_BYTES % 64u == 0u;
}
// A pull lands congruent with its source mod 64, as a DRAM read does (a tile's read of another tile's L1 is not
// known to need it: a build error until someone finds out), the source's result (dsv41_run_entries_in) too.
static_assert(TT_DSV41_MAX_RUN_ROWS <= (TT_DSV41_KV_LINE_RUNS - 1u) * 16u &&
                  dsv41_run_entries_fit(TT_DSV41_MIN_USER_ROWS) && dsv41_run_entries_fit(TT_DSV41_MAX_USER_ROWS) &&
                  TT_DSV41_RUN_ENTRIES_ADDR % 64u == dsv41_user_entry(0u) % 64u &&
                  TT_DSV41_RUN_ENTRIES_ADDR % 64u == TT_EP32_RESULT_ADDR % 64u &&
                  dsv41_user_entry_flag(0u) == dsv41_user_entry(TT_DSV41_MAX_USER_ROWS) &&
                  TT_DSV41_RUN_ENTRIES_ADDR >= TT_DSV41_UNIT_CYCLES_ADDR + 16u * (1u + TT_DSV41_ATTN_PHASES) &&
                  TT_DSV41_RUN_ENTRIES_ADDR >= dsv41_q_b_x(TT_DSV41_BLOCK_CHIPS) &&
                  TT_DSV41_RUN_ENTRIES_ADDR >= dsv41_part_words(TT_DSV41_WAVE_SLOTS - 1u) &&
                  TT_DSV41_RUN_ENTRIES_END <= dsv41_part_words(TT_DSV41_WAVE_SLOTS) &&
                  TT_DSV41_RUN_ENTRIES_END <= dsv41_wo_a_out(0u) && TT_DSV41_RUN_ENTRIES_END <= TT_DSV41_SCAN_AREA_END,
              "a run's earlier users' entries past the unit's cycles and the q_b x, in a part's second words slot "
              "below the wo_a outputs; its slots in two tiles");
// The window slot of row j of the run of the row at position p, itself the run's row `user_row`.
constexpr uint32_t dsv41_user_slot(uint32_t p, uint32_t user_row, uint32_t j) {
    return (p - user_row + j) % TT_DSV41_WINDOW_SLOTS;
}
// The rows of the write-back's run from row j of a run of `rows` rows, its first at position p: those whose slots
// follow row j's in its window tile (the ring wraps at a tile's end).
constexpr uint32_t dsv41_write_run_rows(uint32_t p, uint32_t rows, uint32_t j) {
    const uint32_t left = 16u - dsv41_user_slot(p, 0u, j) % 16u;
    return rows - j < left ? rows - j : left;
}
static_assert(TT_DSV41_WINDOW_SLOTS % 16u == 0u);
// Chunk c of slot s in a section of `tiles` tiles (its blocks' [chunk][tile][position] exponents, then their
// datums): its exponent's offset, and its 16 datums'. The window's, and the append tile's (its user's row j at slot j).
constexpr uint32_t dsv41_keys_exp_at(uint32_t tiles, uint32_t c, uint32_t s) {
    const uint32_t block = tiles * TT_DSV41_ATTN_TILE_BYTES / TT_DSV41_ATTN_BLOCKS;
    return c / TT_DSV41_ATTN_BLOCK_CHUNKS * block + (c % TT_DSV41_ATTN_BLOCK_CHUNKS * tiles + s / 16u) * 16u + s % 16u;
}
constexpr uint32_t dsv41_keys_datums_at(uint32_t tiles, uint32_t c, uint32_t s) {
    const uint32_t block = tiles * TT_DSV41_ATTN_TILE_BYTES / TT_DSV41_ATTN_BLOCKS;
    return c / TT_DSV41_ATTN_BLOCK_CHUNKS * block + TT_DSV41_ATTN_BLOCK_CHUNKS * tiles * 16u +
           ((c % TT_DSV41_ATTN_BLOCK_CHUNKS * tiles + s / 16u) * 16u + s % 16u) * 16u;
}
constexpr uint32_t dsv41_window_exp_at(uint32_t c, uint32_t s) {
    return dsv41_keys_exp_at(TT_DSV41_WINDOW_TILES, c, s);
}
constexpr uint32_t dsv41_window_datums_at(uint32_t c, uint32_t s) {
    return dsv41_keys_datums_at(TT_DSV41_WINDOW_TILES, c, s);
}
// A row group's span in its half's kv job's chunks: from its first row (`first` in the half) down to a
// multiple of 16 to its last up to one, at most the half's `rows`, so that every NoC write of it is 16-byte aligned.
struct Dsv41KvSpan {
    uint32_t first, rows;
};
constexpr Dsv41KvSpan dsv41_kv_span(uint32_t first, uint32_t n, uint32_t rows) {
    const uint32_t lo = first & ~15u, hi = (first + n + 15u) & ~15u;
    return {lo, (hi < rows ? hi : rows) - lo};
}
static_assert(TT_DSV41_MAX_ATTENDS == TT_DSV41_MAX_BLOCK_ROWS / TT_DSV41_BLOCK_CHIPS / TT_DSV41_ATTEND_ROWS &&
              TT_DSV41_LATE_Q_FLAG_ADDR + 16u <= TT_DSV41_ROW_KV_ADDR &&
              dsv41_attend_kv(TT_DSV41_ATTEND_ROWS, 0u) <= TT_DSV41_REPACK_KV_FLAG_ADDR &&
              dsv41_repack_squares_flag(TT_DSV41_QKV_Q_A_JOBS) <= TT_DSV41_MOE_Q_B_X_FLAGS_ADDR &&
              dsv41_repack_squares(1u) % 16u == 0u &&
              TT_DSV41_KV_WRITE_BACK_ADDR + sizeof(TtDsv41WriteBack) <= TT_DSV41_MOE_Q_B_X_FLAGS_ADDR &&
              TT_DSV41_MAX_USER_ROWS <= 16u && dsv41_user_entry(0u) % 16u == 0u &&
              TT_DSV41_WINDOW_ENTRY_BYTES % 16u == 0u && TT_DSV41_Q_KV_PIECE_BYTES <= TT_DSV41_PIECE_HEADER_AT &&
              TT_DSV41_SHARED_TILE_ROWS % 16u == 0u && TT_DSV41_Q_GROUP_ROWS <= 16u);
static_assert(TT_DSV41_REPACK_STAGING_ADDR + dsv41_q_group_bytes(TT_DSV41_Q_GROUP_ROWS) <= TT_DSV41_MOE_PART_X_ADDR &&
              TT_DSV41_O_SECTIONS * TT_DSV41_O_SECTION_BYTES <= dsv41_q_group_bytes(TT_DSV41_Q_GROUP_ROWS) &&
              TT_DSV41_REPACK_ATTENDS_ADDR + TT_DSV41_MAX_ATTENDS * 2u <= TT_DSV41_MOE_Q_B_X_FLAGS_ADDR &&
              TT_DSV41_UNIT_Q_ADDR + TT_DSV41_ATTN_Q_BYTES <= TT_DSV41_MOE_PART_X_ADDR &&
              TT_DSV41_REPACK_O_ADDR % 64u == 0u && TT_DSV41_Q_PIECE_BYTES % 64u == 0u &&
              TT_DSV41_Q_KV_PIECE_BYTES % 64u == 0u && TT_DSV41_ATTN_Q_BYTES % 64u == 0u);

// A wo_a caster's exponents of a part x section's o as it reads them from its half's repackers, slot
// section % 2: each group's [span][row] at 16 times its first row of the half, past the wo_a outputs (casters are no
// repackers).
constexpr uint32_t dsv41_part_o_exps(uint32_t slot) {
    return dsv41_wo_a_out(TT_DSV41_WAVE_SLOTS) + slot * TT_DSV41_O_SECTION_SPANS * TT_DSV41_SHARED_TILE_ROWS;
}
static_assert(dsv41_part_o_exps(2u) <= TT_DSV41_MOE_Q_B_X_FLAGS_ADDR && dsv41_part_o_exps(0u) % 16u == 0u);

// Engram (dsv41_engram.h holds its shapes, hash, table row and gate arithmetic).
static_assert(TT_DSV41_ENGRAM_DIM == TT_DSV41_DIM);

#define TT_EP32_KIND_DSV41_ENGRAM_HASH 55u
static_assert(TT_EP32_KIND_DSV41_ENGRAM_HASH == TT_EP32_KIND_DSV41_KTH + 1u);

// Engram's row ids bench (one core's BRISC): `passes` times, each of `rows` positions' bucket rows of a module
// (dsv41_engram_rows) from its compressed ids at ids_addr ([row][TT_DSV41_ENGRAM_NGRAM], the newest first) and the
// module's TtDsv41EngramHash at hash_addr, to rows_addr ([row][TT_DSV41_ENGRAM_LOOKUPS]). The cycles of the whole job
// go to cycles_addr.
struct TtDsv41EngramHashJob {
    uint32_t nonce;
    uint32_t start;
    uint32_t kind;
    uint32_t rows;
    uint32_t passes;
    uint32_t hash_addr;
    uint32_t ids_addr;
    uint32_t rows_addr;
    uint32_t cycles_addr;
};
static_assert(TT_EP32_JOB_HEADER_OK(TtDsv41EngramHashJob));

#define TT_EP32_KIND_DSV41_ENGRAM_GATE 56u
static_assert(TT_EP32_KIND_DSV41_ENGRAM_GATE == TT_EP32_KIND_DSV41_ENGRAM_HASH + 1u);

// A row's Engram sums on a place's chip: stream j's h w key, h h and key key over the chip's slice at words
// TT_DSV41_ENGRAM_SUMS j on (F32), the first words of an hc partials record (TT_DSV41_HC_PARTIAL_BYTES), as which the
// places exchange them.
#define TT_DSV41_ENGRAM_SUMS 3u
#define TT_DSV41_ENGRAM_SUM_WORDS (TT_DSV41_MHC_STREAMS * TT_DSV41_ENGRAM_SUMS)
// The packer's scratch for a row's sums: 4 Dst rows a sum.
#define TT_DSV41_ENGRAM_SCRATCH_BYTES (TT_DSV41_ENGRAM_SUM_WORDS * 256u)
static_assert(TT_DSV41_ENGRAM_SUM_WORDS * 4u <= TT_DSV41_HC_PARTIAL_FLAG);

// The gate on a summer, a pass with a module. A row's keys and value as it reads them from the park
// (TT_DSV41_ENGRAM_KV_BYTES: its keys as its streams lie, then its value, BF16), over ranks 1 on, free from the sum
// to the next pass's ranks. The module's gate weights ([chunk][stream][128] F32), the rows' sums as staged for their
// column owners ([row] TT_DSV41_HC_PARTIAL_BYTES) and the sums' scratch lie in the hc_fn broadcast's stages, the
// summer's own from the pass's FFN mix until it credits the pass's last two slots: in the stages' slots as the mix's
// areas are, clear of their lines (a line's word shows the next slot in) and of the pulled partials
// (TT_DSV41_HC_MIX_PARTIALS_ADDR), which the gates' exchange takes.
#define TT_DSV41_ENGRAM_KV_BYTES ((TT_DSV41_HC_K + TT_DSV41_SLICE) * 2u)
#define TT_DSV41_ENGRAM_KV_ADDR dsv41_sum_slot(0u, 1u)
#define TT_DSV41_ENGRAM_W_ADDR TT_DSV41_MOE_HC_STAGES_ADDR
#define TT_DSV41_ENGRAM_SUMS_ADDR (TT_DSV41_ENGRAM_W_ADDR + TT_DSV41_HC_K * 4u)
#define TT_DSV41_ENGRAM_SCRATCH_ADDR TT_DSV41_HC_MIX_OUT_ADDR
static_assert(TT_DSV41_ENGRAM_KV_ADDR + TT_DSV41_SUMMER_ROWS * TT_DSV41_ENGRAM_KV_BYTES <= TT_DSV41_MOE_END &&
              TT_DSV41_ENGRAM_SUMS_ADDR + TT_DSV41_SUMMER_ROWS * TT_DSV41_HC_PARTIAL_BYTES <=
                  TT_DSV41_MOE_HC_STAGES_ADDR + TT_DSV41_HC_SLOT_BYTES &&
              TT_DSV41_ENGRAM_SCRATCH_ADDR + TT_DSV41_ENGRAM_SCRATCH_BYTES <= TT_DSV41_HC_MIX_PARTIALS_ADDR &&
              TT_DSV41_ENGRAM_KV_ADDR % 64u == 0u && TT_DSV41_ENGRAM_SCRATCH_ADDR % 64u == 0u);

// Engram's gate bench (one summer): `passes` times, on `rows` rows (at most TT_DSV41_SUMMER_ROWS) of streams
// where a summer holds them (dsv41_sum_streams). Each row's sums of its streams against its keys at keys_addr
// ([row][chunk][stream][128] BF16, as the streams) and the gate weights at weights_addr ([chunk][stream][128] F32), a
// chunk at a time on the SFPU, packed through scratch_addr (TT_DSV41_ENGRAM_SCRATCH_BYTES) to place `place`'s rows of
// the table at table_addr ([place][TT_DSV41_SUMMER_ROWS] TT_DSV41_HC_PARTIAL_BYTES, as a summer pulls the places'
// records; the other places' there); then the row's gates (dsv41_engram_gate of the places' sums added in place
// order) to gates_addr ([row][stream] F32). The add is the site's (dsv41_sum_engram). The cycles of the sums and of
// the gates go to cycles_addr.
struct TtDsv41EngramGateJob {
    uint32_t nonce;
    uint32_t start;
    uint32_t kind;
    uint32_t rows;
    uint32_t passes;
    uint32_t place;
    uint32_t keys_addr;
    uint32_t weights_addr;
    uint32_t table_addr;
    uint32_t scratch_addr;
    uint32_t gates_addr;
    uint32_t cycles_addr;
};
static_assert(TT_EP32_JOB_HEADER_OK(TtDsv41EngramGateJob));

// The tables: a bucket whole on one chip, 6 a block: module m's lookup k's on the chip at place
// dsv41_engram_bucket_place(m, k) (block * TT_DSV41_BLOCK_CHIPS + place), a block's places 0 to 3 holding a bucket of
// each module, 4 and 5 one of module 0, 6 and 7 one of module 1.
#define TT_DSV41_ENGRAM_BLOCK_BUCKETS 6u
static_assert(TT_EP32_CHIPS / TT_DSV41_BLOCK_CHIPS * TT_DSV41_ENGRAM_BLOCK_BUCKETS == TT_DSV41_ENGRAM_LOOKUPS &&
              TT_DSV41_ENGRAM_MODULES == 2u);
constexpr uint32_t dsv41_engram_bucket_place(uint32_t module, uint32_t lookup) {
    const uint32_t p = lookup % TT_DSV41_ENGRAM_BLOCK_BUCKETS;
    return lookup / TT_DSV41_ENGRAM_BLOCK_BUCKETS * TT_DSV41_BLOCK_CHIPS + (p < 4u ? p : p + 2u * module);
}
// The lookup whose bucket of `module` the chip at `place` holds; TT_DSV41_ENGRAM_LOOKUPS if none.
constexpr uint32_t dsv41_engram_place_lookup(uint32_t module, uint32_t place) {
    const uint32_t p = place % TT_DSV41_BLOCK_CHIPS;
    if (p >= 4u && (p - 4u) / 2u != module) {
        return TT_DSV41_ENGRAM_LOOKUPS;
    }
    return place / TT_DSV41_BLOCK_CHIPS * TT_DSV41_ENGRAM_BLOCK_BUCKETS + (p < 4u ? p : p - 2u * module);
}
static_assert(dsv41_engram_place_lookup(1u, dsv41_engram_bucket_place(1u, 23u)) == 23u &&
              dsv41_engram_place_lookup(0u, dsv41_engram_bucket_place(0u, 10u)) == 10u &&
              dsv41_engram_place_lookup(0u, 6u) == TT_DSV41_ENGRAM_LOOKUPS &&
              dsv41_engram_place_lookup(1u, 13u) == TT_DSV41_ENGRAM_LOOKUPS);
// In its chip's DRAM a bucket's row g is on channel g % TT_BH_DRAM_CHANNELS at dsv41_engram_row_dram (rows back
// to back: every fourth starts a 64 B line), module m's bucket TT_DSV41_ENGRAM_BUCKET_DRAM_BYTES a channel past
// module m - 1's, above the scanners' spill. The host's signature of a filled bucket is the last 64 B of its channel
// 0's range.
#define TT_DSV41_ENGRAM_TABLE_DRAM_ADDR 0x56000000u
#define TT_DSV41_ENGRAM_BUCKET_DRAM_BYTES 0x21000000u
#define TT_DSV41_ENGRAM_BUCKET_MAX_ROWS                                                                                \
    ((TT_DSV41_ENGRAM_BUCKET_DRAM_BYTES - 128u) / TT_DSV41_ENGRAM_ROW_BYTES * TT_BH_DRAM_CHANNELS)
constexpr uint32_t dsv41_engram_row_dram(uint32_t module, uint32_t row) {
    return TT_DSV41_ENGRAM_TABLE_DRAM_ADDR + module * TT_DSV41_ENGRAM_BUCKET_DRAM_BYTES +
           row / TT_BH_DRAM_CHANNELS * TT_DSV41_ENGRAM_ROW_BYTES;
}
#define TT_DSV41_ENGRAM_SIGNATURE_DRAM_ADDR(module)                                                                    \
    (TT_DSV41_ENGRAM_TABLE_DRAM_ADDR + ((module) + 1u) * TT_DSV41_ENGRAM_BUCKET_DRAM_BYTES - 64u)
static_assert(TT_DSV41_ENGRAM_BUCKET_START + 100000u <= TT_DSV41_ENGRAM_BUCKET_MAX_ROWS &&
              4u * TT_DSV41_ENGRAM_ROW_BYTES % 64u == 0u && TT_DSV41_ENGRAM_TABLE_DRAM_ADDR % 64u == 0u &&
              TT_DSV41_ENGRAM_BUCKET_DRAM_BYTES % 64u == 0u);

#define TT_EP32_KIND_DSV41_ENGRAM_FILL 57u
static_assert(TT_EP32_KIND_DSV41_ENGRAM_FILL == TT_EP32_KIND_DSV41_ENGRAM_GATE + 1u);

// Engram's table fill (a worker's BRISC): rows first, first + TT_BH_DRAM_CHANNELS, ... (`count` of them, a
// run of one channel's; `first`'s a 64 B line's) of bucket `bucket` of the synthetic tables
// (dsv41_engram_synthetic_word) written to their place in `module`'s range of the channel at `coord`,
// TT_DSV41_ENGRAM_FILL_ROWS at a time from stage_addr (the run's last write rounded up to 64 B). The cycles go to
// cycles_addr.
#define TT_DSV41_ENGRAM_FILL_ROWS 60u
static_assert(TT_DSV41_ENGRAM_FILL_ROWS * TT_DSV41_ENGRAM_ROW_BYTES <= TT_NOC_MAX_BULK_BYTES &&
              TT_DSV41_ENGRAM_FILL_ROWS % 4u == 0u);
struct TtDsv41EngramFillJob {
    uint32_t nonce;
    uint32_t start;
    uint32_t kind;
    uint32_t bucket;
    uint32_t module;
    uint32_t first;
    uint32_t count;
    uint32_t coord;
    uint32_t stage_addr;
    uint32_t cycles_addr;
};
static_assert(TT_EP32_JOB_HEADER_OK(TtDsv41EngramFillJob));

// The lookups. A block's rows go to the tables a group at a time, a group's rows of a lookup one x section:
// a half of the block's rows in their order (dsv41_block_row).
#define TT_DSV41_ENGRAM_MAX_GROUPS 2u
constexpr uint32_t dsv41_engram_groups(const Dsv41Shape &s) {
    return s.halves;
}
constexpr uint32_t dsv41_engram_group_rows(const Dsv41Shape &s, uint32_t) {
    return s.half_rows;
}
// The block row of group `group`'s row `row`.
constexpr uint32_t dsv41_engram_block_row(const Dsv41Shape &s, uint32_t group, uint32_t row) {
    return dsv41_half_first(s.block_rows, group) + row;
}
// An Engram piece's header: the step's nonce and the sender (a global owner, chip * TT_DSV41_CHIP_OWNERS + owner); an
// x piece's module, lookup, group, its place in the section and its bytes. A piece of the drafter's means (module
// TT_DSV41_MEANS_MODULE) is under its stage's layer and states its byte offset in the section too. A piece of the
// ring rows' kv (module TT_DSV41_RING_ROWS_MODULE) names its sender's place and its stage in lookup and piece.
struct TtDsv41EngramHeader {
    uint32_t nonce;
    uint32_t asker;
    uint32_t module;
    uint32_t lookup;
    uint32_t group;
    uint32_t piece;
    uint32_t bytes;
    uint32_t offset;
};
static_assert(sizeof(TtDsv41EngramHeader) == 32u);
// A request: a line a lookup of each module, its owner's row u's bucket row at word u.
#define TT_DSV41_ENGRAM_LINE_BYTES (TT_DSV41_OWNER_USERS * 4u)
#define TT_DSV41_ENGRAM_REQUEST_BYTES (TT_DSV41_ENGRAM_MODULES * TT_DSV41_ENGRAM_LOOKUPS * TT_DSV41_ENGRAM_LINE_BYTES)
constexpr uint32_t dsv41_engram_request_line(uint32_t module, uint32_t lookup) {
    return (module * TT_DSV41_ENGRAM_LOOKUPS + lookup) * TT_DSV41_ENGRAM_LINE_BYTES;
}
// An x section in pieces of TT_DSV41_ENGRAM_X_PIECE_BYTES, and where a chip's DRAM takes it: channel lookup %
// TT_BH_DRAM_CHANNELS at dsv41_engram_x_dram, past the tables.
#define TT_DSV41_ENGRAM_X_PIECE_BYTES TT_DSV41_ROW_BYTES
#define TT_DSV41_ENGRAM_X_SECTION_BYTES                                                                                \
    dsv41_shared_x_section_bytes(TT_DSV41_ENGRAM_ROW_CHUNKS, TT_DSV41_SHARED_MAX_BLOCKS)
constexpr uint32_t dsv41_engram_x_pieces(uint32_t rows) {
    return (dsv41_shared_x_section_bytes(TT_DSV41_ENGRAM_ROW_CHUNKS, rows / TT_MVMUL_TILE_DIM) +
            TT_DSV41_ENGRAM_X_PIECE_BYTES - 1u) /
           TT_DSV41_ENGRAM_X_PIECE_BYTES;
}
constexpr uint32_t dsv41_engram_x_piece_bytes(uint32_t rows, uint32_t piece) {
    const uint32_t rest = dsv41_shared_x_section_bytes(TT_DSV41_ENGRAM_ROW_CHUNKS, rows / TT_MVMUL_TILE_DIM) -
                          piece * TT_DSV41_ENGRAM_X_PIECE_BYTES;
    return rest < TT_DSV41_ENGRAM_X_PIECE_BYTES ? rest : TT_DSV41_ENGRAM_X_PIECE_BYTES;
}
#define TT_DSV41_ENGRAM_MAX_X_PIECES dsv41_engram_x_pieces(TT_DSV41_SHARED_TILE_ROWS)
#define TT_DSV41_ENGRAM_X_DRAM_ADDR                                                                                    \
    (TT_DSV41_ENGRAM_TABLE_DRAM_ADDR + TT_DSV41_ENGRAM_MODULES * TT_DSV41_ENGRAM_BUCKET_DRAM_BYTES)
constexpr uint32_t dsv41_engram_x_dram(uint32_t module, uint32_t group, uint32_t lookup) {
    return TT_DSV41_ENGRAM_X_DRAM_ADDR +
           ((module * TT_DSV41_ENGRAM_MAX_GROUPS + group) * (TT_DSV41_ENGRAM_LOOKUPS / TT_BH_DRAM_CHANNELS) +
            lookup / TT_BH_DRAM_CHANNELS) *
               TT_DSV41_ENGRAM_X_SECTION_BYTES;
}
static_assert(TT_DSV41_ENGRAM_LINE_BYTES == 64u && TT_DSV41_ENGRAM_REQUEST_BYTES <= TT_DSV41_ROW_BYTES &&
              TT_DSV41_ENGRAM_X_PIECE_BYTES % 64u == 0u && TT_DSV41_ENGRAM_X_SECTION_BYTES % 64u == 0u &&
              TT_DSV41_ENGRAM_LOOKUPS % TT_BH_DRAM_CHANNELS == 0u &&
              dsv41_engram_groups(dsv41_max_shape()) == TT_DSV41_ENGRAM_MAX_GROUPS);
// The tables and the x area in a channel's 4 GB.
static_assert(TT_DSV41_ENGRAM_TABLE_DRAM_ADDR % 64u == 0u && TT_DSV41_ENGRAM_BUCKET_DRAM_BYTES % 64u == 0u &&
              TT_DSV41_ENGRAM_TABLE_DRAM_ADDR + TT_DSV41_ENGRAM_MODULES * uint64_t(TT_DSV41_ENGRAM_BUCKET_DRAM_BYTES) +
                      TT_DSV41_ENGRAM_MODULES * TT_DSV41_ENGRAM_MAX_GROUPS *
                          (TT_DSV41_ENGRAM_LOOKUPS / TT_BH_DRAM_CHANNELS) * uint64_t(TT_DSV41_ENGRAM_X_SECTION_BYTES) <=
                  TT_BH_DRAM_CHANNEL_BYTES);
// The park: a module's keys and value of a group's rows (dsv41_engram_block_row) as wkv's column jobs leave them
// on a chip. The job of the place's columns 64 d on of output o (a stream's key, then the value) has slot
// dsv41_engram_park_slot(o, d), the order a summer reads a row in: the keys as its streams lie ([chunk][stream][128]),
// then the value. A slot is [row][64] BF16 on DRAM channel slot % TT_BH_DRAM_CHANNELS.
#define TT_DSV41_ENGRAM_OUTPUTS (TT_DSV41_MHC_STREAMS + 1u)
#define TT_DSV41_ENGRAM_PARK_JOBS (TT_DSV41_ENGRAM_OUTPUTS * TT_DSV41_SLICE / 64u)
#define TT_DSV41_ENGRAM_PARK_ROW_BYTES 128u
#define TT_DSV41_ENGRAM_PARK_JOB_BYTES (TT_DSV41_SHARED_TILE_ROWS * TT_DSV41_ENGRAM_PARK_ROW_BYTES)
#define TT_DSV41_ENGRAM_PARK_CHANNEL_JOBS ((TT_DSV41_ENGRAM_PARK_JOBS + TT_BH_DRAM_CHANNELS - 1u) / TT_BH_DRAM_CHANNELS)
#define TT_DSV41_ENGRAM_PARK_DRAM_ADDR                                                                                 \
    (TT_DSV41_ENGRAM_X_DRAM_ADDR + TT_DSV41_ENGRAM_MODULES * TT_DSV41_ENGRAM_MAX_GROUPS *                              \
                                       (TT_DSV41_ENGRAM_LOOKUPS / TT_BH_DRAM_CHANNELS) *                               \
                                       TT_DSV41_ENGRAM_X_SECTION_BYTES)
#define TT_DSV41_ENGRAM_PARK_DRAM_BYTES                                                                                \
    (TT_DSV41_ENGRAM_MODULES * TT_DSV41_ENGRAM_MAX_GROUPS * TT_DSV41_ENGRAM_PARK_CHANNEL_JOBS *                        \
     TT_DSV41_ENGRAM_PARK_JOB_BYTES)
constexpr uint32_t dsv41_engram_park_slot(uint32_t output, uint32_t d) {
    return output < TT_DSV41_MHC_STREAMS ? (d / 2u * TT_DSV41_MHC_STREAMS + output) * 2u + d % 2u
                                         : TT_DSV41_HC_K / 64u + d;
}
constexpr uint32_t dsv41_engram_park(uint32_t module, uint32_t group, uint32_t slot) {
    return TT_DSV41_ENGRAM_PARK_DRAM_ADDR +
           ((module * TT_DSV41_ENGRAM_MAX_GROUPS + group) * TT_DSV41_ENGRAM_PARK_CHANNEL_JOBS +
            slot / TT_BH_DRAM_CHANNELS) *
               TT_DSV41_ENGRAM_PARK_JOB_BYTES;
}
static_assert(TT_DSV41_ENGRAM_PARK_JOB_BYTES <= TT_NOC_MAX_BULK_BYTES && TT_DSV41_ENGRAM_PARK_DRAM_ADDR % 64u == 0u &&
              2u * TT_DSV41_ENGRAM_PARK_ROW_BYTES == TT_DSV41_MHC_COLS * 2u &&
              TT_DSV41_ENGRAM_PARK_JOBS * TT_DSV41_ENGRAM_PARK_ROW_BYTES == TT_DSV41_ENGRAM_KV_BYTES);

// Reserved after Engram's park: the expert stage's first park, 352 rows an expert on four channel ranges, which
// the park by the pass replaced (TT_DSV41_PARK_DRAM_ADDR). Its bytes stay so that nothing after it moves; the home
// park lies in them (dsv41_home_park_dram).
#define TT_DSV41_PARK_RESERVED_DRAM_ADDR                                                                               \
    ((TT_DSV41_ENGRAM_PARK_DRAM_ADDR + TT_DSV41_ENGRAM_PARK_DRAM_BYTES + 63u) & ~63u)
#define TT_DSV41_PARK_RESERVED_DRAM_BYTES 0x764000u
// wkv's sections after it: each module's TT_DSV41_ENGRAM_WKV_PARTS parts, a column job's
// TT_DSV41_ENGRAM_WKV_PART_CHUNKS K chunks of its 64 columns in BFP8, part i on channel i % TT_BH_DRAM_CHANNELS.
#define TT_DSV41_ENGRAM_WKV_PART_CHUNKS 64u
#define TT_DSV41_ENGRAM_WKV_PARTS                                                                                      \
    (TT_DSV41_ENGRAM_PARK_JOBS * TT_DSV41_ENGRAM_K_TILES / TT_DSV41_ENGRAM_WKV_PART_CHUNKS)
#define TT_DSV41_ENGRAM_WKV_PART_BYTES (TT_DSV41_ENGRAM_WKV_PART_CHUNKS * (64u + 64u * TT_MVMUL_TILE_DIM))
#define TT_DSV41_ENGRAM_WKV_DRAM_ADDR                                                                                  \
    ((TT_DSV41_PARK_RESERVED_DRAM_ADDR + TT_DSV41_PARK_RESERVED_DRAM_BYTES + 63u) & ~63u)
#define TT_DSV41_ENGRAM_WKV_DRAM_BYTES                                                                                 \
    (TT_DSV41_ENGRAM_MODULES * ((TT_DSV41_ENGRAM_WKV_PARTS + TT_BH_DRAM_CHANNELS - 1u) / TT_BH_DRAM_CHANNELS) *        \
     TT_DSV41_ENGRAM_WKV_PART_BYTES)
// The token map after them, on channel 0: a token's compressed id, 32 bits, and after the map a line for its
// writer's signature.
#define TT_DSV41_ENGRAM_MAP_DRAM_ADDR (TT_DSV41_ENGRAM_WKV_DRAM_ADDR + TT_DSV41_ENGRAM_WKV_DRAM_BYTES)
#define TT_DSV41_ENGRAM_MAP_DRAM_BYTES (TT_DSV41_VOCAB * 4u + 64u)
constexpr uint32_t dsv41_engram_map_dram(uint32_t token) {
    return TT_DSV41_ENGRAM_MAP_DRAM_ADDR + token * 4u;
}
static_assert(TT_DSV41_ENGRAM_WKV_PARTS == 300u && TT_DSV41_ENGRAM_WKV_PART_BYTES == 69632u &&
              TT_DSV41_ENGRAM_MAP_DRAM_ADDR % 64u == 0u && TT_DSV41_VOCAB * 4u % 64u == 0u);
// Part `part` (column job * TT_DSV41_WKV_PARTS + K part) of `module`'s wkv, on channel part % TT_BH_DRAM_CHANNELS. The
// part past a module's last is no part: the last module's holds the writer's signature.
constexpr uint32_t dsv41_engram_wkv_dram(uint32_t module, uint32_t part) {
    return TT_DSV41_ENGRAM_WKV_DRAM_ADDR +
           (module * ((TT_DSV41_ENGRAM_WKV_PARTS + TT_BH_DRAM_CHANNELS - 1u) / TT_BH_DRAM_CHANNELS) +
            part / TT_BH_DRAM_CHANNELS) *
               TT_DSV41_ENGRAM_WKV_PART_BYTES;
}
static_assert(TT_DSV41_WKV_JOBS == TT_DSV41_ENGRAM_PARK_JOBS &&
              TT_DSV41_WKV_JOBS * TT_DSV41_WKV_PARTS == TT_DSV41_ENGRAM_WKV_PARTS &&
              TT_DSV41_ENGRAM_WKV_PART_BYTES ==
                  TT_DSV41_PART_SECTIONS * dsv41_shared_w_section_bytes(TT_DSV41_WO_B_SECTION_CHUNKS) &&
              TT_DSV41_ENGRAM_WKV_PARTS % TT_BH_DRAM_CHANNELS != 0u &&
              dsv41_engram_wkv_dram(TT_DSV41_ENGRAM_MODULES - 1u, TT_DSV41_ENGRAM_WKV_PARTS) +
                      TT_DSV41_ENGRAM_WKV_PART_BYTES <=
                  TT_DSV41_ENGRAM_MAP_DRAM_ADDR);

// The chip's park (the unit queue) in DRAM, past the token map on every channel: a row an expert's claim past
// its home unit brought back, with its tail after it (TT_DSV41_PARK_SLOT_BYTES: a read of it lands the tail last,
// which shows the reader its row is in), row `row` past the home unit of held expert `expert` in the layer `nonce` (a
// set a layer parity), sized by the pass's rows and the experts a chip holds. An expert's rows go round the channels,
// row r on channel (expert + r) % TT_BH_DRAM_CHANNELS: every member of the unit a row is dealt to reads it from here
// into its own slot (TT_DSV41_SLOT_BYTES), a unit's 32 rows by 10 members 1.75 MB, which on one channel beside the
// strips cost its layer 34 to 111 us (measured, the six texts' picks at C128 and C256).
#define TT_DSV41_PARK_DRAM_ADDR ((TT_DSV41_ENGRAM_MAP_DRAM_ADDR + TT_DSV41_ENGRAM_MAP_DRAM_BYTES + 63u) & ~63u)
// An expert's parked rows a channel.
#define TT_DSV41_PARK_CHANNEL_ROWS ((TT_DSV41_PARK_ROWS + TT_BH_DRAM_CHANNELS - 1u) / TT_BH_DRAM_CHANNELS)
#define TT_DSV41_PARK_DRAM_BYTES (2u * TT_DSV41_HELD_EXPERTS * TT_DSV41_PARK_CHANNEL_ROWS * TT_DSV41_PARK_SLOT_BYTES)
constexpr uint32_t dsv41_park_dram(uint32_t nonce, uint32_t expert, uint32_t row) {
    return TT_DSV41_PARK_DRAM_ADDR +
           (((nonce & 1u) * TT_DSV41_HELD_EXPERTS + expert) * TT_DSV41_PARK_CHANNEL_ROWS + row / TT_BH_DRAM_CHANNELS) *
               TT_DSV41_PARK_SLOT_BYTES;
}
constexpr uint32_t dsv41_park_coord(uint32_t expert, uint32_t row) {
    return tt_bh_dram_coord((expert + row) % TT_BH_DRAM_CHANNELS, row / TT_BH_DRAM_CHANNELS % TT_BH_DRAM_ENDPOINTS);
}
static_assert(TT_DSV41_PARK_DRAM_ADDR % 64u == 0u && TT_DSV41_PARK_SLOT_BYTES % 64u == 0u &&
                  dsv41_park_dram(1u, TT_DSV41_HELD_EXPERTS - 1u, TT_DSV41_PARK_ROWS - 1u) + TT_DSV41_PARK_SLOT_BYTES <=
                      TT_DSV41_PARK_DRAM_ADDR + TT_DSV41_PARK_DRAM_BYTES,
              "the park's rows round the channels within its region");
// Where a parked row lies in its park slot: dsv41_park_shift past its start, so that a member's read of the row into
// its slot (parked row r is slot r % TT_DSV41_MOE_SLOTS of its unit's team) has source and destination agree mod 64.
// A read from DRAM into L1 whose two differ mod 64 lands garbled (measured: of a unit's slots only those on a 64 B
// line took their rows). The caster writes the whole park slot from that far before its row.
constexpr uint32_t dsv41_park_shift(uint32_t row) {
    return (TT_DSV41_MOE_ROWS_ADDR + row % TT_DSV41_MOE_SLOTS * TT_DSV41_MOE_SLOT_BYTES) % 64u;
}
constexpr uint32_t dsv41_park_row_dram(uint32_t nonce, uint32_t expert, uint32_t row) {
    return dsv41_park_dram(nonce, expert, row) + dsv41_park_shift(row);
}
static_assert(TT_DSV41_PARK_SLOT_BYTES <= TT_NOC_PACKET_BYTES && TT_DSV41_MOE_ROWS_ADDR % 16u == 0u &&
                  TT_DSV41_SLOT_BYTES + 48u <= TT_DSV41_PARK_SLOT_BYTES,
              "a parked row at any shift of 16 B lines within its park slot");
// The home park: where a row that claims a home slot of a closed team waits (TT_DSV41_MOE_SLOT_COUNT_ADDR), by the
// layer's parity, the chip's held expert and its home index, as the park's rows go: on channel and endpoint
// dsv41_park_coord(expert, index), the row at dsv41_park_shift(index) in its slot.
#define TT_DSV41_HOME_PARK_CHANNEL_ROWS (TT_DSV41_MOE_HOME_ROWS / TT_BH_DRAM_CHANNELS)
constexpr uint32_t dsv41_home_park_dram(uint32_t nonce, uint32_t expert, uint32_t index) {
    return TT_DSV41_PARK_RESERVED_DRAM_ADDR +
           (((nonce & 1u) * TT_DSV41_HELD_EXPERTS + expert) * TT_DSV41_HOME_PARK_CHANNEL_ROWS +
            index / TT_BH_DRAM_CHANNELS) *
               TT_DSV41_PARK_SLOT_BYTES;
}
constexpr uint32_t dsv41_home_park_row_dram(uint32_t nonce, uint32_t expert, uint32_t index) {
    return dsv41_home_park_dram(nonce, expert, index) + dsv41_park_shift(index);
}
static_assert(TT_DSV41_MOE_HOME_ROWS % TT_BH_DRAM_CHANNELS == 0u && TT_DSV41_PARK_RESERVED_DRAM_ADDR % 64u == 0u &&
                  uint64_t(dsv41_home_park_dram(1u, TT_DSV41_HELD_EXPERTS - 1u, TT_DSV41_MOE_HOME_ROWS - 1u)) +
                          TT_DSV41_PARK_SLOT_BYTES <=
                      uint64_t(TT_DSV41_PARK_RESERVED_DRAM_ADDR) + TT_DSV41_PARK_RESERVED_DRAM_BYTES,
              "the home park's rows round the channels within the reserved park's bytes");

// The pass in whose window `module`'s wkv runs in a launch whose adds follow the passes `engram_pass`
// (TtDsv41MoeJob's): the add's own, or the module's after the first with an FFN if that is earlier;
// TT_DSV41_ENGRAM_NO_PASS for a module with no add or a launch without the lookups, whose park is the host's.
template<typename Passes>
constexpr uint32_t dsv41_wkv_pass(const Passes &engram_pass, uint32_t module, uint32_t step_ends) {
    const uint32_t add = engram_pass[module], early = dsv41_first_ffn(step_ends) + module;
    if (!(step_ends & TT_DSV41_STEP_ENGRAM) || add == TT_DSV41_ENGRAM_NO_PASS) {
        return TT_DSV41_ENGRAM_NO_PASS;
    }
    return add < early ? add : early;
}

// wkv on a member, in the wo_b parts' areas once the chip's wo_b is done: a job's weight sections through
// TT_DSV41_WKV_W_SLOTS slots at the parts' weights, then the slot of the words from the K part before (which the
// summers may still pull from wo_b's), and its group's x where its team's caster multicasts it (dsv41_part_x).
#define TT_DSV41_WKV_W_SLOTS 2u
#define TT_DSV41_MOE_WKV_WORDS_ADDR                                                                                    \
    (TT_DSV41_MOE_PART_W_ADDR + TT_DSV41_WKV_W_SLOTS * dsv41_shared_w_section_bytes(TT_DSV41_WO_B_SECTION_CHUNKS))
// A member's wkv line (TT_DSV41_MOE_WKV_LINE_ADDR), counts over a launch that the host zeroes at its load: the x casts
// in from its team's caster; the words written into its slot by its feeder; the words it has taken and sent on (its
// slot free again, which its feeder reads before the next), with the words it has sent, the casts it has run through
// and where it stands (module << 24 | group << 16 | job << 8 | step, TT_DSV41_WKV_AT_REST once its window's run is
// done, for a hang's report; past its window's run, while it waits on a count of the launch, the count it waits for:
// its team's casts, TT_DSV41_WKV_AT_CASTS, or as a summer a group's park, dsv41_wkv_at_park); on a caster, the groups
// its team's other members have counted done and the casts it has made; the host's coordinates of the same run's next K
// part's member and of its team's caster, and the member's endpoint of each DRAM channel (dsv41_wkv_endpoint: the one
// its strips come through, the fewest rows up its column); and the stage of the counts it writes to others. It ends
// the lines' area, past the deal and unit lines, and is no line of the window's flags: the counts outlive a pass, and
// a team's second hidden block (a pass of more than TT_EP32_TOKEN_BLOCK rows) covers the window's flags.
// `next` has a second use: on the member of a run's last K part, whose words Engram parks (dsv41_wkv_last) and so
// never sends, it is the drafter's ring chain's wrap, the other side's member of the same run's first K part
// (dsv41_rings_team). The host refuses a plan that gives a member two wkv jobs, whose nexts would share the word, and
// its test holds Engram's chain to end where dsv41_wkv_last says (dsv41_step_rings_test).
#define TT_DSV41_WKV_AT_REST 0xFFFFFFFFu
#define TT_DSV41_WKV_AT_KIND 0xFF000000u
#define TT_DSV41_WKV_AT_CASTS 0xFE000000u
#define TT_DSV41_WKV_AT_PARK 0xFD000000u
// A summer's wait for `module`'s group's park done count to reach `count` (its low 16 bits).
constexpr uint32_t dsv41_wkv_at_park(uint32_t module, uint32_t group, uint32_t count) {
    return TT_DSV41_WKV_AT_PARK | module << 20 | group << 16 | (count & 0xFFFFu);
}
static_assert(TT_DSV41_ENGRAM_MODULES < 16u && TT_DSV41_ENGRAM_MAX_GROUPS <= 16u &&
              (TT_DSV41_ENGRAM_MODULES + 1u) << 24 < TT_DSV41_WKV_AT_PARK);
struct TtDsv41WkvLine {
    uint32_t cast, cast_pad[3];
    uint32_t words, words_pad[3];
    uint32_t taken, sent, casts, at;
    uint32_t used, made, used_pad[2];
    uint16_t next, caster, endpoints, coord_pad16;
    uint32_t coord_pad[2];
    uint32_t stage, stage_pad[3];
};
// Channel `channel`'s endpoint in a line's `endpoints`, 2 bits a channel.
constexpr uint32_t dsv41_wkv_endpoint(uint32_t endpoints, uint32_t channel) {
    return endpoints >> (2u * channel) & 3u;
}
#define TT_DSV41_MOE_WKV_LINE_ADDR (TT_DSV41_MOE_SLOT_COUNT_ADDR - uint32_t(sizeof(TtDsv41WkvLine)))
static_assert(TT_DSV41_MOE_LINES_ADDR + TT_DSV41_MOE_LINES_USED <= TT_DSV41_MOE_EARLY_ADDR &&
                  dsv41_early_addr(0u, TT_DSV41_MOE_HOME_ROWS) == TT_DSV41_MOE_SLOT_COUNT_ODD_ADDR &&
                  TT_DSV41_MOE_SLOT_COUNT_ODD_ADDR % 16u == 0u &&
                  TT_DSV41_MOE_SLOT_COUNT_ODD_ADDR + 16u == TT_DSV41_MOE_EARLY_TAKEN_ADDR &&
                  dsv41_early_addr(1u, TT_DSV41_MOE_HOME_ROWS) <= TT_DSV41_MOE_WKV_LINE_ADDR,
              "the early words and the lines among them between the taken line and the wkv line");
static_assert(TT_DSV41_MOE_WKV_LINE_ADDR % 16u == 0u &&
                  TT_DSV41_MOE_LINES_ADDR + TT_DSV41_MOE_LINES_USED <= TT_DSV41_MOE_WKV_LINE_ADDR &&
                  TT_DSV41_MOE_WINDOW_END <= TT_DSV41_MOE_WKV_LINE_ADDR &&
                  (TT_DSV41_MOE_HIDDEN_ADDR + TT_DSV41_MOE_MAX_BLOCKS * TT_DSV41_HIDDEN_BLOCK_BYTES <=
                       TT_DSV41_MOE_WKV_LINE_ADDR ||
                   TT_DSV41_MOE_HIDDEN_ADDR >= TT_DSV41_MOE_ROWS_ADDR) &&
                  TT_DSV41_MOE_TABLES_ADDR + TT_DSV41_MOE_TABLES_BYTES <= TT_DSV41_MOE_WKV_LINE_ADDR,
              "a member's wkv line past the unit lines, outside the window, a pass's tokens and hidden and the tables");
static_assert(2u * TT_BH_DRAM_CHANNELS <= 16u && TT_BH_DRAM_ENDPOINTS <= 4u &&
              TT_DSV41_MOE_WKV_WORDS_ADDR + TT_DSV41_PART_WORDS_BYTES <= TT_DSV41_MOE_PART_X_ADDR &&
              TT_DSV41_MOE_WKV_WORDS_ADDR % 64u == 0u &&
              TT_DSV41_SHARED_TILE_ROWS * TT_DSV41_ENGRAM_PARK_ROW_BYTES <= TT_DSV41_PART_WORDS_BYTES &&
              TT_DSV41_ENGRAM_ROW_CHUNKS == TT_DSV41_WO_B_SECTION_CHUNKS &&
              TT_DSV41_ENGRAM_X_SECTION_BYTES ==
                  dsv41_shared_x_section_bytes(TT_DSV41_WO_B_SECTION_CHUNKS, TT_DSV41_SHARED_MAX_BLOCKS));

// A launch's steps run under consecutive nonces (step s under the launch's + s + 1). How many steps nonce `a` is past
// `b`; 0 if it is not, or is no nonce of b's launch.
#define TT_DSV41_ENGRAM_MAX_STEPS 16u
constexpr uint32_t dsv41_engram_steps_past(uint32_t a, uint32_t b) {
    const uint32_t ahead = (a - b) & TT_NONCE_COUNT_MASK;
    return ((a ^ b) & ~TT_NONCE_COUNT_MASK) == 0u && ahead <= TT_DSV41_ENGRAM_MAX_STEPS ? ahead : 0u;
}

// A step's stamps on an owner tile (wall clock ticks from the step's start): its rows hashed and its request sent; on
// the server, per module, its last piece put, and over its `sections` sections the ticks it waited for their askers'
// lines, read their rows, laid them out and put their pieces; on the landed flags' owner, per module, the chip's last
// x piece in DRAM.
// And, for a hang's report, how far its asker is in the step (TT_DSV41_ENGRAM_AT_*) and its server (module << 16 |
// section << 8 | TT_DSV41_ENGRAM_AT_*).
#define TT_DSV41_ENGRAM_AT_HASHED 1u
#define TT_DSV41_ENGRAM_AT_SENT 2u
#define TT_DSV41_ENGRAM_AT_LANDED 3u
#define TT_DSV41_ENGRAM_AT_ROWS 1u
#define TT_DSV41_ENGRAM_AT_READ 2u
#define TT_DSV41_ENGRAM_AT_LAID 3u
#define TT_DSV41_ENGRAM_AT_PUT 4u
struct TtDsv41EngramStamps {
    uint32_t hashed;
    uint32_t sent;
    uint32_t served[TT_DSV41_ENGRAM_MODULES];
    uint32_t landed[TT_DSV41_ENGRAM_MODULES];
    uint32_t sections;
    uint32_t waited;
    uint32_t read;
    uint32_t laid;
    uint32_t put;
    uint32_t asker_at;
    uint32_t server_at;
    uint32_t reserved[3];
};
static_assert(sizeof(TtDsv41EngramStamps) == 64u);

// An owner tile's L1 for the lookups, above the owner's own. On both: the modules' hashes (TtDsv41EngramHash), its
// steps' stamps, the go line ({the step's start, its nonce}; the host's, in the step the owner's), the request with its
// producer lines, its pieces' tails and its flag's stage. On owner TT_DSV41_ENGRAM_SERVER (the server; in the step the
// dealer and the owner's park work on its NoC 0): the requests' lines of the chip's buckets ([module][asker]) and their
// flags, its producer lines, its pieces' tails and its own chip's flags' stage, its rows' read slots (a row at its DRAM
// address's offset in a 64 B line) and its section. On owner TT_DSV41_ENGRAM_LANDED: an x piece's flag once the chip's
// DRAM holds it ([module][group][lookup][piece]).
#define TT_DSV41_ENGRAM_SERVER 1u
#define TT_DSV41_ENGRAM_LANDED 0u
#define TT_DSV41_ENGRAM_ASKERS (TT_EP32_CHIPS * TT_DSV41_CHIP_OWNERS)
#define TT_DSV41_ENGRAM_ROW_SLOT_BYTES ((48u + TT_DSV41_ENGRAM_ROW_BYTES + 63u) & ~63u)
#define TT_DSV41_ENGRAM_OWNER_ADDR 0x120000u
#define TT_DSV41_ENGRAM_HASH_ADDR TT_DSV41_ENGRAM_OWNER_ADDR
#define TT_DSV41_ENGRAM_STAMPS_ADDR (TT_DSV41_ENGRAM_HASH_ADDR + 1024u)
#define TT_DSV41_ENGRAM_GO_ADDR                                                                                        \
    (TT_DSV41_ENGRAM_STAMPS_ADDR + TT_DSV41_ENGRAM_MAX_STEPS * uint32_t(sizeof(TtDsv41EngramStamps)))
#define TT_DSV41_ENGRAM_ASK_LINES_ADDR (TT_DSV41_ENGRAM_GO_ADDR + 64u)
#define TT_DSV41_ENGRAM_ASK_TAILS_ADDR (TT_DSV41_ENGRAM_ASK_LINES_ADDR + TT_EP32_PUMP_NEXT * 32u)
#define TT_DSV41_ENGRAM_ASK_FLAG_ADDR (TT_DSV41_ENGRAM_ASK_TAILS_ADDR + TT_EP32_PUMP_NEXT * TT_DSV41_PIECE_STAGE_BYTES)
#define TT_DSV41_ENGRAM_REQUEST_ADDR (TT_DSV41_ENGRAM_ASK_FLAG_ADDR + 64u)
#define TT_DSV41_ENGRAM_REQUESTS_ADDR (TT_DSV41_ENGRAM_REQUEST_ADDR + TT_DSV41_ENGRAM_REQUEST_BYTES)
constexpr uint32_t dsv41_engram_request(uint32_t module, uint32_t asker) {
    return TT_DSV41_ENGRAM_REQUESTS_ADDR + (module * TT_DSV41_ENGRAM_ASKERS + asker) * TT_DSV41_ENGRAM_LINE_BYTES;
}
constexpr uint32_t dsv41_engram_request_flag(uint32_t module, uint32_t asker) {
    return dsv41_engram_request(TT_DSV41_ENGRAM_MODULES, 0u) +
           (module * TT_DSV41_ENGRAM_ASKERS + asker) * TT_EP32_FLAG_STRIDE;
}
#define TT_DSV41_ENGRAM_SERVE_LINES_ADDR dsv41_engram_request_flag(TT_DSV41_ENGRAM_MODULES, 0u)
#define TT_DSV41_ENGRAM_SERVE_TAILS_ADDR (TT_DSV41_ENGRAM_SERVE_LINES_ADDR + TT_EP32_PUMP_NEXT * 32u)
#define TT_DSV41_ENGRAM_SERVE_FLAGS_ADDR                                                                               \
    (TT_DSV41_ENGRAM_SERVE_TAILS_ADDR + TT_DSV41_ENGRAM_MAX_X_PIECES * TT_EP32_PUMP_NEXT * TT_DSV41_PIECE_STAGE_BYTES)
#define TT_DSV41_ENGRAM_ROW_SLOTS_ADDR                                                                                 \
    ((TT_DSV41_ENGRAM_SERVE_FLAGS_ADDR + TT_DSV41_ENGRAM_MAX_X_PIECES * TT_EP32_FLAG_STRIDE + 63u) & ~63u)
#define TT_DSV41_ENGRAM_SECTION_ADDR                                                                                   \
    (TT_DSV41_ENGRAM_ROW_SLOTS_ADDR + TT_DSV41_SHARED_TILE_ROWS * TT_DSV41_ENGRAM_ROW_SLOT_BYTES)
#define TT_DSV41_ENGRAM_X_FLAGS_ADDR (TT_DSV41_ENGRAM_SECTION_ADDR + TT_DSV41_ENGRAM_X_SECTION_BYTES)
constexpr uint32_t dsv41_engram_x_flag(uint32_t module, uint32_t group, uint32_t lookup, uint32_t piece) {
    return TT_DSV41_ENGRAM_X_FLAGS_ADDR +
           (((module * TT_DSV41_ENGRAM_MAX_GROUPS + group) * TT_DSV41_ENGRAM_LOOKUPS + lookup) *
                TT_DSV41_ENGRAM_MAX_X_PIECES +
            piece) *
               TT_EP32_FLAG_STRIDE;
}
// A table row's 16 B pitch puts it at most 48 B into a 64 B line, which its slot's read covers.
static_assert(TT_DSV41_ENGRAM_OWNER_ADDR >= TT_DSV41_OWNER_FREED_ADDR + 16u &&
              TT_DSV41_ENGRAM_OWNER_ADDR >= dsv41_owner_pick(TT_DSV41_OWNER_PICK_LAYERS, 0u, 0u) &&
              TT_DSV41_ENGRAM_MODULES * sizeof(TtDsv41EngramHash) <= 1024u &&
              dsv41_engram_x_flag(TT_DSV41_ENGRAM_MODULES, 0u, 0u, 0u) <= TT_EP32_OUTPUT_END &&
              TT_DSV41_ENGRAM_ROW_BYTES % 64u == 16u && TT_DSV41_ENGRAM_REQUEST_ADDR % 64u == 0u &&
              TT_DSV41_ENGRAM_REQUESTS_ADDR % 64u == 0u && TT_DSV41_ENGRAM_ROW_SLOTS_ADDR % 64u == 0u &&
              TT_DSV41_ENGRAM_SECTION_ADDR % 64u == 0u && TT_DSV41_ENGRAM_X_FLAGS_ADDR % TT_EP32_FLAG_STRIDE == 0u);

// The lookups in the step (TT_DSV41_STEP_ENGRAM), after them on both owner tiles. Host-written: the blocks' chips
// (TtDsv41EngramOwnerJob's block_chips, which the owner's job has no room for). The asker's: the lines of its rows'
// users (TtDsv41UserLine) that the chip's other column owner holds, its own read in place, each once its step word
// shows the launch's nonce; and the lines of the token map (dsv41_engram_map_dram) of those users' rows' tokens and
// last committed tokens, a user's TT_DSV41_ENGRAM_HISTORY_IDS (the line's history).
#define TT_DSV41_ENGRAM_HISTORY_IDS (TT_DSV41_ENGRAM_NGRAM - 1u)
#define TT_DSV41_ENGRAM_USER_LINES (TT_DSV41_OWNER_USERS / TT_DSV41_MIN_USER_ROWS)
#define TT_DSV41_ENGRAM_MAP_LINES (TT_DSV41_OWNER_USERS + TT_DSV41_ENGRAM_USER_LINES * TT_DSV41_ENGRAM_HISTORY_IDS)
#define TT_DSV41_ENGRAM_BLOCK_CHIPS_ADDR dsv41_engram_x_flag(TT_DSV41_ENGRAM_MODULES, 0u, 0u, 0u)
#define TT_DSV41_ENGRAM_USER_LINES_ADDR (TT_DSV41_ENGRAM_BLOCK_CHIPS_ADDR + 64u)
#define TT_DSV41_ENGRAM_MAP_LINES_ADDR (TT_DSV41_ENGRAM_USER_LINES_ADDR + TT_DSV41_ENGRAM_USER_LINES * 64u)
#define TT_DSV41_ENGRAM_STEP_END (TT_DSV41_ENGRAM_MAP_LINES_ADDR + TT_DSV41_ENGRAM_MAP_LINES * 64u)
// The park's done counts after them on owner TT_DSV41_ENGRAM_LANDED: the column jobs of a module's group whose
// park slots the chip's DRAM holds, counted by each wkv chain's last part and zeroed by the host at a launch's load.
#define TT_DSV41_ENGRAM_PARK_DONE_ADDR TT_DSV41_ENGRAM_STEP_END
constexpr uint32_t dsv41_engram_park_done(uint32_t module, uint32_t group) {
    return TT_DSV41_ENGRAM_PARK_DONE_ADDR + (module * TT_DSV41_ENGRAM_MAX_GROUPS + group) * TT_EP32_FLAG_STRIDE;
}
static_assert(TT_EP32_CHIPS <= 64u && TT_DSV41_ENGRAM_BLOCK_CHIPS_ADDR % 64u == 0u &&
              TT_DSV41_ENGRAM_PARK_DONE_ADDR % TT_EP32_FLAG_STRIDE == 0u &&
              dsv41_engram_park_done(TT_DSV41_ENGRAM_MODULES, 0u) <= TT_DSV41_ENGRAM_BLOCK_CHIPS_ADDR + 0xF00u);

// The synthetic tokens, a stand-in for token lines: the compressed id of an owner's row at a position, under a launch's
// `seed`.
constexpr uint32_t dsv41_engram_synthetic_id(uint32_t seed, uint32_t asker, uint32_t user, uint32_t position) {
    uint32_t x = seed ^ (asker * 0x9E3779B1u) ^ (user * 0x85EBCA77u) ^ (position * 0xC2B2AE3Du);
    x ^= x >> 15;
    x *= 0x2C1B3C6Du;
    x ^= x >> 12;
    return x % TT_DSV41_ENGRAM_COMPRESSED_VOCAB;
}

#define TT_EP32_KIND_DSV41_ENGRAM_OWNER 58u
static_assert(TT_EP32_KIND_DSV41_ENGRAM_OWNER == TT_EP32_KIND_DSV41_ENGRAM_FILL + 1u);

// An owner tile's part of the lookups without the step: `steps` steps, step s under nonce + s + 1 once the
// host's go line shows that nonce and its start has come (the host sends a step's once the step before is in every
// chip's DRAM, as tokens will). Each step its TRISC1 hashes its `users` / TT_DSV41_CHIP_OWNERS rows' ids
// (dsv41_engram_synthetic_id under seed `nonce`: positions s + 3 down to s) and sends its request to every chip (its
// own's server directly). On the server it then answers each module's bucket here: for each block and group, once
// the group's askers' lines are in, the rows from DRAM laid out as the x section and sent in pieces to the block's
// chips (block_chips; its own chip's DRAM written directly); a request row past the bucket fails the job
// (TT_EP32_ERROR_PIECE), and so does a later step's line where this step's is due (TT_EP32_ERROR_ENGRAM_STEP). On the
// landed flags' owner it then waits for every x piece of the chip's. `asker` is the tile's global owner and `place`
// the chip's block * TT_DSV41_BLOCK_CHIPS + place. In the step (TT_DSV41_STEP_ENGRAM) the owner's job launches the
// same core for one step, its go the launch's start and its ids its rows' tokens' (dsv41_engram_step_main).
struct TtDsv41EngramOwnerJob {
    uint32_t nonce;
    uint32_t start;
    uint32_t kind;
    uint32_t steps;
    uint32_t users;
    // A user's rows, of the chip's `users` rows (dsv41_shape).
    uint32_t user_rows;
    uint32_t asker;
    uint32_t chip;
    uint32_t chips;
    uint32_t place;
    uint32_t owner_coord[TT_DSV41_CHIP_OWNERS];
    TtDsv41Pumps pumps;
    uint8_t block_chips[TT_EP32_CHIPS];
#if TT_DSV41_LOWLAT
    // The launch's bench wave word (its owner's job's, dsv41_launch_shape).
    uint32_t bench_wave_rows;
    // The chips of the blocks that ask, the first places' of `chips`: all of them, or under the farm block 0's, whose
    // rows the other chips' servers answer from their buckets too. Of them a chip that homes no row
    // (dsv41_homes_of) serves and takes its x sections and asks nothing. A chip past them runs the server alone, on
    // its owner tile TT_DSV41_ENGRAM_SERVER: a step a verify of its launch, step v under nonce + v
    // TT_DSV41_STEP_KINDS TT_DSV41_STEP_NONCES + 1, taken from its request lines (no go line).
    uint32_t ask_chips;
#endif
};
static_assert(TT_EP32_JOB_HEADER_OK(TtDsv41EngramOwnerJob) && sizeof(TtDsv41EngramOwnerJob) <= TT_EP32_JOB_BYTES);
#if TT_DSV41_LOWLAT
// A server alone's job of the verify at hand (TtDsv41EngramOwnerJob ask_chips), where an asker keeps its token map's
// lines: such a tile asks nothing.
#define TT_DSV41_ENGRAM_SERVER_JOB_ADDR TT_DSV41_ENGRAM_MAP_LINES_ADDR
static_assert(sizeof(TtDsv41EngramOwnerJob) <= TT_DSV41_ENGRAM_MAP_LINES * 64u);
#endif

#define TT_EP32_KIND_DSV41_LOGITS 59u
static_assert(TT_EP32_KIND_DSV41_LOGITS == TT_EP32_KIND_DSV41_ENGRAM_OWNER + 1u);

// The head's matmul on a member: its tiles of 16 vocabulary rows against the block's rows, K in
// TT_DSV41_LOGITS_PARTS parts, a place's slice each. A part's x is that place's two gate/up x sections of each half of
// the rows (dsv41_shared_x_section_bytes, the halves in turn). The member's tiles go in equal SrcA banks
// (dsv41_logits_bank_tiles) and its weights lie part major: section (part, bank) holds the bank's tiles of the part's
// K chunks, [chunk][tile], a tile [vocabulary row][k] in BF16 (TT_EP32_WEIGHTS_BF16) or BFP8 (TT_EP32_WEIGHTS_BFP8: a
// vocabulary row's 16 k share an exponent; the section's exponents first, then its datums). A part's products are
// summed in Dst from zero over its K chunks, each over two fidelity phases, and the parts' sums added in L1 in part
// order (FP32, the packer's): a row's logits [tile][row][16].
#define TT_DSV41_LOGITS_PARTS TT_DSV41_BLOCK_CHIPS
#define TT_DSV41_LOGITS_PART_CHUNKS TT_DSV41_ROUTER_CHUNKS
#define TT_DSV41_LOGITS_BANK_TILES 4u
// A load is a bank's tiles on the rows of one SrcB bank, in a half of Dst.
#define TT_DSV41_LOGITS_LOAD_BLOCKS 4u
#define TT_DSV41_LOGITS_HALF_ROWS 256u
static_assert(TT_DSV41_LOGITS_BANK_TILES * TT_DSV41_LOGITS_LOAD_BLOCKS * TT_MVMUL_TILE_DIM ==
                  TT_DSV41_LOGITS_HALF_ROWS &&
              TT_DSV41_LOGITS_PART_CHUNKS == 2u * TT_DSV41_SHARED_GATE_UP_SECTION_CHUNKS);
constexpr uint32_t dsv41_logits_banks(uint32_t tiles) {
    return (tiles + TT_DSV41_LOGITS_BANK_TILES - 1u) / TT_DSV41_LOGITS_BANK_TILES;
}
// A bank's tiles: 3 or 4 (six blocks of Dst between an MVMUL and the next on its rows); 0 for tiles that do not
// divide so.
constexpr uint32_t dsv41_logits_bank_tiles(uint32_t tiles) {
    const uint32_t banks = dsv41_logits_banks(tiles);
    return banks && tiles % banks == 0u && tiles / banks >= 3u ? tiles / banks : 0u;
}
constexpr uint32_t dsv41_logits_tile_bytes(uint32_t format) {
    return format == TT_EP32_WEIGHTS_BF16   ? TT_MVMUL_BF16_A_TILE_BYTES
           : format == TT_EP32_WEIGHTS_BFP8 ? TT_MVMUL_BFP8_TILE_EXP_BYTES + TT_MVMUL_BFP8_TILE_DATUM_BYTES
                                            : 0u;
}
constexpr uint32_t dsv41_logits_w_section_bytes(uint32_t format, uint32_t bank_tiles) {
    return TT_DSV41_LOGITS_PART_CHUNKS * bank_tiles * dsv41_logits_tile_bytes(format);
}
constexpr uint32_t dsv41_logits_x_section_bytes(uint32_t rows) {
    return dsv41_shared_x_section_bytes(TT_DSV41_SHARED_GATE_UP_SECTION_CHUNKS,
                                        dsv41_shared_half_rows(rows) / TT_MVMUL_TILE_DIM);
}
constexpr uint32_t dsv41_logits_x_part_bytes(uint32_t rows) {
    return dsv41_shared_halves(rows) * 2u * dsv41_logits_x_section_bytes(rows);
}

// The rows of the first load of a block of `rows` rows.
constexpr uint32_t dsv41_logits_load_rows(uint32_t rows) {
    const uint32_t half = dsv41_shared_half_rows(rows), load = TT_DSV41_LOGITS_LOAD_BLOCKS * TT_MVMUL_TILE_DIM;
    return half < load ? half : load;
}

// Head matmul bench (one core): `passes` times, the `tiles` tiles on `rows` rows (whole blocks, at most
// TT_DSV41_MAX_BLOCK_ROWS) with `format` weights. Weight section (part, bank) is at weights_addr + ((part * banks +
// bank) % weight_slots) section bytes and part p's x at x_addr + (p % x_slots) part bytes, as a ring of either would
// place them. The logits go to output_addr. At cycles_addr: the cycles of the passes with their launch, then those of
// adding one load to L1 with nothing else running, onto a scratch of a Dst half's rows TT_DSV41_LOGITS_SCRATCH_AT
// further on.
#define TT_DSV41_LOGITS_SCRATCH_AT 64u
#define TT_DSV41_LOGITS_SCRATCH_BYTES (TT_DSV41_LOGITS_HALF_ROWS * 64u)
struct TtDsv41LogitsJob {
    uint32_t nonce;
    uint32_t start;
    uint32_t kind;
    uint32_t rows;
    uint32_t tiles;
    uint32_t format;
    uint32_t passes;
    uint32_t weights_addr;
    uint32_t weight_slots;
    uint32_t x_addr;
    uint32_t x_slots;
    uint32_t output_addr;
    uint32_t cycles_addr;
};
static_assert(TT_EP32_JOB_HEADER_OK(TtDsv41LogitsJob));

#define TT_EP32_KIND_DSV41_SAMPLE 60u
static_assert(TT_EP32_KIND_DSV41_SAMPLE == TT_EP32_KIND_DSV41_LOGITS + 1u);

// The head's sampling noise: one definition for the firmware's SFPU kernel, its proxy and the drafter.
// A row's key is a function of its user's seed and of the position of the token being sampled; a token's 23 noise
// bits are a function of the key and the token, and its uniform is (2 bits + 1) / 2^24, so neither 0 nor 1.
struct TtDsv41NoiseKey {
    uint32_t k0, k1; // 23 bits each; k1 is odd with bit 22 set (a multiplier)
};
constexpr TtDsv41NoiseKey dsv41_noise_key(uint64_t seed, uint32_t position) {
    uint64_t z = seed + 0x9E3779B97F4A7C15ull * (uint64_t(position) + 1u);
    z = (z ^ z >> 30) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ z >> 27) * 0x94D049BB133111EBull;
    z ^= z >> 31;
    return {uint32_t(z) & 0x7FFFFFu, (uint32_t(z >> 23) & 0x7FFFFFu) | 0x400001u};
}
// The multipliers are 16 bits (one SFPLOADI each) and every product is of 23-bit operands (SFPMUL24's).
#define TT_DSV41_NOISE_C1 0xB76Bu
#define TT_DSV41_NOISE_C2 0xCB5Du
#define TT_DSV41_NOISE_SHIFT 13u
constexpr uint32_t dsv41_noise_bits(TtDsv41NoiseKey key, uint32_t token) {
    uint32_t b = (key.k0 + token) * TT_DSV41_NOISE_C1 & 0x7FFFFFu;
    b ^= b >> TT_DSV41_NOISE_SHIFT;
    const uint64_t product = uint64_t(b) * key.k1;
    b = (uint32_t(product >> 23) ^ uint32_t(product)) & 0x7FFFFFu;
    b = b * TT_DSV41_NOISE_C2 & 0x7FFFFFu;
    return b ^ b >> TT_DSV41_NOISE_SHIFT;
}
static_assert(dsv41_noise_key(0u, 0u).k0 == 0x1DCDAFu && dsv41_noise_key(0u, 0u).k1 == 0x5072F7u &&
              dsv41_noise_bits(dsv41_noise_key(0u, 0u), 0u) == 0x6C1F29u);
// Q(t) = -log2(1 - t) / t on (0, 1/2] as q0 + t (q1 + t (q2 + t q3)), within 3.2e-4 of it (FP32 bits): both logs of
// the noise are x Q(x) of a mantissa's distance x below 1.
#define TT_DSV41_NOISE_Q0 0x3FB89B76u
#define TT_DSV41_NOISE_Q1 0x3F3F9C8Cu
#define TT_DSV41_NOISE_Q2 0x3E72C6E0u
#define TT_DSV41_NOISE_Q3 0x3F7D2B60u

// FP32 bits in the SFPU's total order (SFPGT's: sign and magnitude, -0 below +0).
constexpr int32_t dsv41_sample_order(uint32_t bits) {
    return int32_t(bits ^ (uint32_t(int32_t(bits) >> 30) >> 1));
}
// A row's best of a set of tokens: the greatest value, the lowest token among equals.
struct TtDsv41Sample {
    uint32_t value; // FP32 bits
    uint32_t token;
};
constexpr bool dsv41_sample_better(TtDsv41Sample a, TtDsv41Sample b) {
    return dsv41_sample_order(a.value) > dsv41_sample_order(b.value) || (a.value == b.value && a.token < b.token);
}
// The best of no token: every token's is better.
constexpr TtDsv41Sample dsv41_sample_none{0xFFFFFFFFu, 0xFFFFFFFFu};
static_assert(dsv41_sample_better({0xFFFFFFFFu, TT_DSV41_VOCAB - 1u}, dsv41_sample_none) &&
              !dsv41_sample_better(dsv41_sample_none, {0xFF800000u, TT_DSV41_VOCAB - 1u}));

// The head's sampling epilogue on a member: Gumbel-max over the member's `tiles` tiles of logits
// ([tile][row][16] FP32 at logits_addr, tile t's tokens first_token + 16 t on) for each of `rows` rows. A token's
// value is its logit - tau G, G = 126 + log2(-log2(uniform)) by the polynomial above in the SFPU's arithmetic and
// tau the row's ln 2 max(T, 1e-5) / (its logits' scale), or 0 for a greedy row (the value is then the logit).
// The rows' table at table_addr is a TtDsv41HeadRow a row (its scale is not read). The kernel reads a window of
// TT_DSV41_SAMPLE_WINDOW_ROWS rows of it as two blocks of a 64-byte row each: {tau, (0x3F800000 | k0) + 2 c} for lane
// c of 8, then {0x3F800000 | k1} in the lanes' first words (the keys as FP32 an unpack keeps). BRISC lays a window so
// just ahead of its read back, at windows_addr: two windows' room, one a Dst half in flight.
// Each row's best goes to lanes_addr (a 64-byte row: {value, the best's word}, the same in its 8 lanes) and its
// TtDsv41Sample to output_addr. With `probe` only the windows' laying and read back from L1 into Dst run. At
// cycles_addr: the cycles of the `passes` passes with their launch, then those of laying one window alone.
#define TT_DSV41_SAMPLE_WINDOW_ROWS 16u
#define TT_DSV41_SAMPLE_TABLE_ROWS (2u * TT_DSV41_SAMPLE_WINDOW_ROWS)
#define TT_DSV41_SAMPLE_WINDOWS_BYTES (2u * TT_DSV41_SAMPLE_TABLE_ROWS * 64u)
#define TT_DSV41_SAMPLE_MAX_TILES                                                                                      \
    ((TT_DSV41_LOGITS_HALF_ROWS - TT_DSV41_SAMPLE_TABLE_ROWS) / TT_DSV41_SAMPLE_WINDOW_ROWS)
// A row of the rows' table: its logits' norm scale and its sampling state (tau and the noise key).
struct TtDsv41HeadRow {
    uint32_t scale; // FP32 bits.
    uint32_t tau;   // FP32 bits.
    uint32_t k0, k1;
};
struct TtDsv41SampleJob {
    uint32_t nonce;
    uint32_t start;
    uint32_t kind;
    uint32_t rows;
    uint32_t tiles;
    uint32_t passes;
    uint32_t probe;
    uint32_t first_token;
    uint32_t logits_addr;
    uint32_t table_addr;
    uint32_t windows_addr;
    uint32_t lanes_addr;
    uint32_t output_addr;
    uint32_t cycles_addr;
    uint32_t round_addr;
};
static_assert(TT_EP32_JOB_HEADER_OK(TtDsv41SampleJob));
// The sampling filters' test pass on a member: one more
// read back of its logits, against a candidate's logit a row. A row's round is a TtDsv41FilterRow: the candidate's
// logit, the row's greatest logit and its rtau, the reciprocal of its tau (FP32 bits). A token's weight against the
// greatest logit is dsv41_filter_weight's sequence (src/serve/dsv41_sample.h), an SFPMAD an operation: the halvings
// y = (greatest - logit) rtau, their whole part off y's mantissa, 2^-f of the rest by the polynomial of
// TT_DSV41_FILTER_Q0 (1 + f (q0 + f (q1 + f (q2 + f q3))), FP32 bits), and that value's mantissa shifted down. The
// pass leaves a TtDsv41FilterPart a row: of the member's tokens whose logit is above the candidate's, their count,
// their weights' sum and the best noised value with its token and its logit (no token's, dsv41_sample_none, where
// none is above), and the weights' sum of all of its tokens. The sums are integers: a lane's in an LReg, a row's 8
// lanes' under 2^31 for a member's 12 tiles at most, then FP32 digits of 16 bits through the packer.
// The kernel reads a window as TT_DSV41_FILTER_LAID_BLOCKS blocks of a 64-byte row each: the sampling's two
// (TtDsv41SampleJob) with the candidate's logit in the second's odd columns, then {the greatest logit, rtau}. What
// it leaves goes over them and a fourth block: {the best above, its word}, {the count}, the mass's two digits, the
// whole's two digits, the same in a row's 8 lanes. BRISC lays a window at windows_addr (two windows' room) and takes
// the rows from lanes_addr, a ring of three windows' blocks.
// TtDsv41SampleJob with a round_addr, its rows' TtDsv41FilterRow, runs this pass: a TtDsv41FilterPart a row at
// output_addr.
#define TT_DSV41_FILTER_Q0 0xBF316DA1u
#define TT_DSV41_FILTER_Q1 0x3E754BD1u
#define TT_DSV41_FILTER_Q2 0xBD5AA045u
#define TT_DSV41_FILTER_Q3 0x3BE269FFu
#define TT_DSV41_FILTER_LAID_BLOCKS 3u
#define TT_DSV41_FILTER_TABLE_ROWS (4u * TT_DSV41_SAMPLE_WINDOW_ROWS)
#define TT_DSV41_FILTER_WINDOWS_BYTES (2u * TT_DSV41_FILTER_LAID_BLOCKS * TT_DSV41_SAMPLE_WINDOW_ROWS * 64u)
#define TT_DSV41_FILTER_LANE_WINDOWS 3u
#define TT_DSV41_FILTER_LANES_BYTES (TT_DSV41_FILTER_LANE_WINDOWS * TT_DSV41_FILTER_TABLE_ROWS * 64u)
#define TT_DSV41_FILTER_MAX_TILES                                                                                      \
    ((TT_DSV41_LOGITS_HALF_ROWS - TT_DSV41_FILTER_TABLE_ROWS) / TT_DSV41_SAMPLE_WINDOW_ROWS)
// A row with `greedy` set is read without its noise (a tau of 0): its best above is its greatest logit above.
struct TtDsv41FilterRow {
    uint32_t candidate; // FP32 bits.
    uint32_t top;       // FP32 bits.
    uint32_t rtau;      // FP32 bits.
    uint32_t greedy;
};
struct TtDsv41FilterPart {
    uint64_t mass, whole;
    uint32_t above;
    TtDsv41Sample next;
    uint32_t next_logit; // FP32 bits.
};
// The part of no token.
constexpr TtDsv41FilterPart dsv41_filter_part_none{0u, 0u, 0u, dsv41_sample_none, 0u};
static_assert(sizeof(TtDsv41FilterRow) == 16u && sizeof(TtDsv41FilterPart) == 32u &&
              TT_DSV41_FILTER_MAX_TILES * TT_MVMUL_TILE_DIM * (uint64_t(1) << 23) < uint64_t(1) << 31);
// Two sets' parts as one: the sums are integers, so any order of a tree's merges gives one part.
constexpr void dsv41_filter_part_add(TtDsv41FilterPart &sum, const TtDsv41FilterPart &part) {
    sum.above += part.above;
    sum.mass += part.mass;
    sum.whole += part.whole;
    if (dsv41_sample_better(part.next, sum.next)) {
        sum.next = part.next;
        sum.next_logit = part.next_logit;
    }
}
// A request line's cut words (TtDsv41UserRequest cut[0], cut[1]): top_k, 0 for no count test, and what top_p cuts
// off 2^23, 0 for no mass test. Whether a row of `tokens` tokens runs the count test under a top_k, and whether a
// candidate stands on its test round's part: nothing above it, or fewer than top_k above (the count test on) and
// their mass under the row's share of the whole (the mass test on).
constexpr bool dsv41_cut_counts(uint32_t top_k, uint32_t tokens) {
    return top_k != 0u && top_k < tokens;
}
constexpr bool dsv41_cut_tests(uint32_t top_k, uint32_t cut, uint32_t tokens) {
    return dsv41_cut_counts(top_k, tokens) || cut != 0u;
}
constexpr bool dsv41_part_stands(const TtDsv41FilterPart &part, uint32_t top_k, uint32_t cut, uint32_t tokens) {
    const bool few = !dsv41_cut_counts(top_k, tokens) || part.above < top_k;
    const bool light = cut == 0u || part.mass << 23 < uint64_t((1u << 23) - cut) * part.whole;
    return part.above == 0u || (few && light);
}
// A verify step's test rounds (the kind store's sampling_mode TT_DSV41_SAMPLING_FILTERS; dsv41_head_round_flag):
// TT_DSV41_FILTER_ROUNDS rounds after the head's own, round r under the head's layer nonce + 1 + r and an exchange
// of its own. Round 0 reads every row greedy against a candidate below every logit (TT_DSV41_FILTER_BELOW) and a top
// over every logit (TT_DSV41_FILTER_OVER) with an rtau of 0: its best above is the row's top and its token. Round 1
// reads a tested row with its noise against the same candidate: the row's first candidate and its logit. Rounds 2
// to 4 test the candidate the round before left (its best above and that token's logit). A tested row's token is
// the first candidate that stands (dsv41_part_stands), or its top's where the third fails.
#define TT_DSV41_SAMPLING_PLAIN 0u
#define TT_DSV41_SAMPLING_FILTERS 1u
#define TT_DSV41_SAMPLING_EDITS 2u
#define TT_DSV41_FILTER_ROUNDS 5u
#define TT_DSV41_FILTER_TESTS 3u
#define TT_DSV41_FILTER_BELOW 0xFF7FFFFFu
#define TT_DSV41_FILTER_OVER 0x7F7FFFFFu
// The row of round `round` for a row whose rounds before left `top` (round 0's best above's logit) and `before`
// (the round before's): an untested row's is round 0's in every round.
constexpr TtDsv41FilterRow dsv41_filter_round_row(uint32_t round, bool tested, uint32_t top, uint32_t before) {
    if (round == 0u || !tested) {
        return {TT_DSV41_FILTER_BELOW, TT_DSV41_FILTER_OVER, 0u, 1u};
    }
    return {round == 1u ? TT_DSV41_FILTER_BELOW : before, top, 0u, 0u};
}
static_assert(TT_DSV41_FILTER_ROUNDS == 2u + TT_DSV41_FILTER_TESTS);
// A row's edits (the kind store's sampling_mode's bit TT_DSV41_SAMPLING_EDITS, the
// test rounds' TT_DSV41_SAMPLING_FILTERS the other): at
// most TT_DSV41_ROW_EDITS tokens, each read by the row's sampling at a set value in its logit's place, which a member
// stores over the logit in L1 ahead of the row's window's read back. A ban's value is below every logit and a force's
// above every value the sampling makes: a value is its logit less tau G, and tau G would have to reach 2^76, half a
// unit of 2^100's last place, to move either, where tau is ln 2 T over the row's scale and G is under 2^8. A row's
// TtDsv41EditRow: an entry's value and token, an entry without one holding dsv41_sample_none's token.
#define TT_DSV41_ROW_EDITS 2u
#define TT_DSV41_EDIT_BAN 0xF1800000u
#define TT_DSV41_EDIT_FORCE 0x71800000u
struct TtDsv41EditRow {
    TtDsv41Sample edit[TT_DSV41_ROW_EDITS];
};
static_assert(sizeof(TtDsv41EditRow) == 16u);
constexpr bool dsv41_edit_value(uint32_t value) {
    return value == TT_DSV41_EDIT_BAN || value == TT_DSV41_EDIT_FORCE;
}
// A near tie's entry, a third kind: its value is added to the logit of the token
// the row's stream drafted for the position the row samples, where a ban's or a force's replaces a logit, so the row
// takes its draft where the draft's logit is within the entry's gap of its best. Its token word's top bit marks it.
// A request line's entry holds the gap in the model's logits (FP32 bits, over 0 to TT_DSV41_NEAR_MOST's 8) and under
// the bit the first position of its user's line it stands at: a draft step's rows see the TT_DSV41_WINDOW positions
// before their anchor, and the host lays a position from which those are the stream's own on this device, so a
// stream's near ties are its own text's alone. A row's entry (TtDsv41EditRow) holds the gap over the row's scale
// (the last part's holder's product, as a row's tau) and under the bit the drafted token; a row with no draft, a
// stream's last, or of a line before the entry's position holds no token's.
#define TT_DSV41_EDIT_NEAR 0x80000000u
#define TT_DSV41_NEAR_MOST 0x41000000u
constexpr bool dsv41_near_gap(uint32_t value) {
    return value != 0u && value <= TT_DSV41_NEAR_MOST;
}
constexpr bool dsv41_near_entry(uint32_t token) {
    return (token & TT_DSV41_EDIT_NEAR) != 0u && (token & ~TT_DSV41_EDIT_NEAR) < TT_DSV41_VOCAB;
}
// The row's entry of a request line's near entry `entry` for a row of a line at `position` whose stream drafted
// `draft` for the position it samples (dsv41_sample_none's token for none), its value the gap yet.
constexpr TtDsv41Sample dsv41_near_row(TtDsv41Sample entry, uint32_t position, uint32_t draft) {
    const bool stands = draft < TT_DSV41_VOCAB && int32_t(position - (entry.token & ~TT_DSV41_EDIT_NEAR)) >= 0;
    return stands ? TtDsv41Sample{entry.value, draft | TT_DSV41_EDIT_NEAR} : dsv41_sample_none;
}
static_assert(dsv41_near_gap(0x3E800000u) && !dsv41_near_gap(0u) && !dsv41_near_gap(0xBE800000u) &&
                  !dsv41_near_gap(0x7FC00000u) && !dsv41_near_entry(dsv41_sample_none.token) &&
                  dsv41_near_entry(TT_DSV41_EDIT_NEAR | 7u) && !dsv41_near_entry(7u) &&
                  dsv41_near_row({0x3E800000u, TT_DSV41_EDIT_NEAR | 200u}, 200u, 7u).token ==
                      (TT_DSV41_EDIT_NEAR | 7u) &&
                  dsv41_near_row({0x3E800000u, TT_DSV41_EDIT_NEAR | 200u}, 199u, 7u).token == dsv41_sample_none.token &&
                  dsv41_near_row({0x3E800000u, TT_DSV41_EDIT_NEAR | 200u}, 300u, dsv41_sample_none.token).token ==
                      dsv41_sample_none.token,
              "a near tie's entry: a gap over 0, a row's from its line's first position on where its stream drafted");
// Whether an image runs a step of sampling mode `mode`, bits: the test rounds and the rows' edits are a verify
// step's, either or both. The rounds read a member's logits from L1 again, where a row's edits' values lie by then:
// a banned token is above no candidate and weighs nothing, a forced one is its row's top and first candidate.
constexpr bool dsv41_sampling_served(uint32_t mode, bool draft) {
    return mode == TT_DSV41_SAMPLING_PLAIN ||
           (!draft && (mode & ~(TT_DSV41_SAMPLING_FILTERS | TT_DSV41_SAMPLING_EDITS)) == 0u);
}
static_assert(dsv41_sampling_served(TT_DSV41_SAMPLING_EDITS, false) &&
              !dsv41_sampling_served(TT_DSV41_SAMPLING_EDITS, true) &&
              dsv41_sampling_served(TT_DSV41_SAMPLING_FILTERS | TT_DSV41_SAMPLING_EDITS, false) &&
              !dsv41_sampling_served(4u, false));

// The head's window in a step (TT_DSV41_STEP_HEAD; dsv41_head), on every member once its passes are
// done. The end's x reaches it a part (a place's slice, TT_DSV41_LOGITS_PARTS of them) at a time from the chip's
// attention holders: holder (h, q) pulls its half's two sections of place q from its router tile's spans and casts
// them to every member of the chip, into x slot q % TT_DSV41_HEAD_X_SLOTS (TtDsv41LogitsJob's layout of a part), then
// its flag (dsv41_head_flag, the end's layer). A member done with part p counts it at router tile 0
// (dsv41_router_head_part), and part p + TT_DSV41_HEAD_X_SLOTS is cast once every member has; the first parts once
// every member is in the head (TT_DSV41_ROUTER_HEAD_IN_ADDR), so no cast meets a member's last window. Slot 0 is the
// landed rows' area and slot 1 the end of the window area, past a member's logits: all idle once the end's x exists.
// A member with a share of the head (TtDsv41HeadMember, at TT_DSV41_HEAD_MEMBER_ADDR) streams its weight sections
// through its ring after its passes' strips, read ahead as a next pass's would be, and makes its tiles' logits of
// the block's rows as TtDsv41LogitsJob does (TRISC1's math server, TRISC2 for the packs), a part's loads once the
// part's x is in: [tile][row][16] FP32 from TT_DSV41_MOE_WINDOW_ADDR, which stay until the next launch. It is done
// with a part once its unpacks have read the part's x.
#define TT_DSV41_HEAD_X_SLOTS 2u
#define TT_DSV41_HEAD_MAX_TILES 9u
constexpr uint32_t dsv41_head_x(uint32_t slot) {
    return slot ? TT_DSV41_MOE_WINDOW_END - dsv41_logits_x_part_bytes(TT_DSV41_MAX_BLOCK_ROWS) : TT_DSV41_MOE_ROWS_ADDR;
}
// Ahead of the last part, its holder (h, TT_DSV41_LOGITS_PARTS - 1) casts its half's rows of the row table
// (TT_DSV41_HEAD_TABLE_ADDR, by block row), once all 8 router tiles have relayed: a row's norm scale, which it makes
// from the tiles' sums of squares (dsv41_places_scale), and the row's sampling state (TtDsv41SampleJob's tau and noise
// key), which it makes in its line (TT_DSV41_HEAD_LINE_ADDR, its half's rows) from its half's users' states
// (TtDsv41HeadUser), pulled from their column owners' sampling lines into its stage (TT_DSV41_HEAD_USERS_ADDR) once
// its spans are in. So the last part's flag says the table is in. The squares' stage, the line and the table lie in
// the shared area past a holder's spans, its q_a caster's buffer in a window.
// A user's sampling state, its line's: its temperature T, its seed, and its position, its first row's
// (its anchor's). Its row j samples the token of position + 1 + j, and that is the position of the row's noise key
// (dsv41_noise_key), so a drafter's turn at a position draws the noise its verify row will. The row's tau is 0 for a
// greedy user (T 0) and else TT_DSV41_SAMPLE_LN2 max(T, TT_DSV41_SAMPLE_MIN_TEMPERATURE) / (the row's norm scale),
// the quotient by the firmware's approximate reciprocal (rv32f_recip_approx).
struct TtDsv41HeadUser {
    uint32_t temperature; // FP32 bits.
    uint32_t position;
    uint64_t seed;
};
#define TT_DSV41_SAMPLE_LN2 0.693147182f
#define TT_DSV41_SAMPLE_MIN_TEMPERATURE 1.0e-5f
// A user's line (the step loop): all of its state that moves with a step, on the column owner of its rows at every
// chip of its block, user u's rows that owner's column rows from u user_rows. `step` is the nonce of the launch (in a
// looped launch, of the step) the line is whole for: its readers (a start's summers, Engram's askers) take the line
// only under their own nonce, and its writer on the device (dsv41_owner_lines_next) stores the next step's last
// (dsv41_next_step): behind a looped launch's step's edge (the step edge, TT_DSV41_OWNER_EDGE_FLAGS_ADDR), and where
// no edge follows a step in its accept or, a draft step's, after its owner's last turn (owner_draft_lines). A draft
// step with the head always runs
// its turns, so it always moves the step word on; one without the head runs no owner's head and leaves it. `position`
// is its first row's, its anchor's; `token` its rows' tokens, the anchor and the drafts: the accept leaves the next
// anchor in every row, and a draft step's owner writes row j's draft into token j + 1 of the rows a user has; a row
// past the first whose token the user's request forces (TtDsv41UserRequest's `forced`) holds that token, which the
// accept lays from the user's ring and a draft step's owner lets stand;
// `history` the tokens of the positions before the anchor's, the nearest first, for Engram's lookbacks; `n` its last
// commit's accept length. `read` is the host's: the first position of the user's ring (dsv41_owner_ring) it has not
// read, which counts on the user's home chip alone.
#define TT_DSV41_LINE_HISTORY 3u
struct TtDsv41UserLine {
    uint32_t step;
    uint32_t n;
    uint32_t position;
    uint32_t temperature; // FP32 bits.
    uint64_t seed;
    uint32_t token[TT_DSV41_MAX_USER_ROWS];
    uint32_t history[TT_DSV41_LINE_HISTORY];
    uint32_t read;
};
// A looped launch's step s runs under the launch's nonce + s TT_DSV41_STEP_NONCES: past every count a step adds to its
// nonce (passes, units, hc_fn slots, exchanges), and even, as the layers' parities are the nonces'.
#define TT_DSV41_STEP_NONCES (1u << 13)
// The nonce of the step after the one of nonce `step`: what a user's line's step word holds once the line is whole
// for it.
constexpr uint32_t dsv41_next_step(uint32_t step) {
    return tt_nonce_add(step, TT_DSV41_STEP_NONCES);
}
// A looped launch's line on each of its tiles (TT_DSV41_STEP_LOOP), in the spare words of the running job's nonce
// line, which every role's L1 has: the launch's steps, the steps the host has released (the bench's pause: a looping
// tile begins step s once `go` is past s, at the start the host posts before it; TT_DSV41_LOOP_FREE from the load:
// no host between two steps, each begins behind its edge, the step edge) and the steps the tile's job has run, which
// a host waits for and the tile's other cores take their counts' thresholds from.
struct TtDsv41Loop {
    uint32_t steps;
    uint32_t go;
    uint32_t done;
};
#define TT_DSV41_LOOP_FREE 0xFFFFFFFFu
// A free launch held at a step (decode's images): a go with its top bit is free up to the step of its other bits,
// TT_DSV41_LOOP_FREE every step. A tile waits at that step's top as at the bench's pause, its step before ended and
// nothing of the step read, until the host writes a later go; the host writes one while every tile is short of it.
#define TT_DSV41_LOOP_FREE_BIT 0x80000000u
// A go that ends the launch where its tiles wait: each leaves its loop behind the steps it has run, its job ended as
// behind its last step.
#define TT_DSV41_LOOP_END TT_DSV41_LOOP_FREE_BIT
constexpr uint32_t dsv41_loop_free_to(uint32_t steps) {
    return TT_DSV41_LOOP_FREE_BIT | steps;
}
constexpr bool dsv41_loop_free(uint32_t go) {
    return (go & TT_DSV41_LOOP_FREE_BIT) != 0u;
}
constexpr uint32_t dsv41_loop_released(uint32_t go) {
    return go & ~TT_DSV41_LOOP_FREE_BIT;
}
#define TT_DSV41_LOOP_ADDR (TT_EP32_NONCE_ADDR + 4u)
static_assert(TT_DSV41_LOOP_ADDR + sizeof(TtDsv41Loop) == TT_EP32_PROFILE_ADDR);
// Whether the host posts no start for a tile's step behind `done` steps of its loop line's `go`: a free launch's
// step past its first, which begins behind its edge. Such a step's start is the tile's own clock as it begins.
constexpr bool dsv41_step_unposted(uint32_t go, uint32_t done) {
    return dsv41_loop_free(go) && done != 0u;
}
// A looped launch's steps are of two kinds in turn, step 0 of kind 0 (a verify; kind 1 is the draft's place, a draft
// step's job under TT_DSV41_STEP_DRAFT with the loop's bit, or a second verify's): the line has no word for it.
#define TT_DSV41_STEP_KINDS 2u
constexpr uint32_t dsv41_kind_of_step(uint32_t step) {
    return step % TT_DSV41_STEP_KINDS;
}
// What a count that runs on over a looped launch's steps holds before step `step`, a step of kind k adding
// `count[k]`: the launch's counts are never cleared, so each threshold of a step is past this.
constexpr uint32_t dsv41_kinds_before(uint32_t step, uint32_t count0, uint32_t count1) {
    return (step + 1u) / 2u * count0 + step / 2u * count1;
}
static_assert(TT_DSV41_STEP_KINDS == 2u && dsv41_kinds_before(0u, 7u, 3u) == 0u &&
              dsv41_kinds_before(1u, 7u, 3u) == 7u && dsv41_kinds_before(2u, 7u, 3u) == 10u &&
              dsv41_kinds_before(3u, 7u, 3u) == 17u && dsv41_kinds_before(4u, 7u, 3u) == 20u &&
              dsv41_kinds_before(5u, 7u, 3u) == 27u && dsv41_kinds_before(5u, 4u, 4u) == 20u);
// A step kind's store on a looped launch's member, owner and router tile, which the host writes before the launch
// and nothing writes after: the kind's job as its launch alone would post it, the tile's tables that differ by kind
// (a member's TtDsv41Bases, a router tile's TtDsv41RouterKind) and the words kept for a step edge's latch of
// host-written user words and the kind's sampling mode (TT_DSV41_SAMPLING_*). At a step's top a member's or an owner's
// BRISC copies its kind's job and tables over the tile's own, nonce and start apart (dsv41_steps), so every reader of
// the job reads the step's kind's; a count's threshold takes each kind's count from its stored job
// (dsv41_kinds_before). The two stores lie in the program's slots past the first, which a step's tile, a program of
// one job, leaves unread (ep32.h: slot 1's zero kind ends the program). A prefill launch's chains' tiles take the
// launch's one kind in both stores; its home chip's roles take none.
// `control`, in kind 0's store: the step bench's control on the tile (TtDsv41StepControl), zero on every launch
// without one.
// `idle`, in kind 0's store: nonzero where the tile's chip is idle in the lay, which the pairs image alone reads
// (TT_FW_PAIRS, dsv41_idle): the chip's home rows take no expert. Its owners count and dispatch none of their rows
// and its summers' sums are the shared expert's y alone, as every chip's are under TT_DSV41_OWNER_PICKS_NONE; its
// teams serve the other chips' rows as before. The host writes it with the stores and again where a held launch
// begins its next lay (dsv41_launch_resume), every tile at its step's top.
// `quiet`, in kind 0's store: nonzero where the lay runs so few pairs that no ring should be read ahead (the host's
// --quiet-pairs, dsv41_lay_quiet). The host writes it with the stores and, where the next lay's differs, to every
// member and owner with the launch held; a member reads it under the launch's loop bit.
struct TtDsv41KindStore {
    uint32_t job[TT_EP32_JOB_BYTES / 4u];
    uint32_t tables[64];
    uint32_t edge_latch[15];
    uint32_t sampling_mode;
    uint32_t control;
    uint32_t idle;
    uint32_t quiet;
    uint32_t free[45];
};
// A forced fault of the step edge on one tile of a looped launch, the step bench's --control. Only the control
// image reads the word (TT_FW_STEP_CONTROL, dsv41_ctl; dsv41_step_control): a served image holds no switch that
// skips a wait or leaves a store out, and its host refuses to lay a word on it.
enum TtDsv41StepControl : uint32_t {
    TT_DSV41_CONTROL_NONE = 0u,
    TT_DSV41_CONTROL_STALE_START = 1u, // An owner stores its step words without waiting for the edge's flags.
    TT_DSV41_CONTROL_LATE_CHECK = 2u,  // An owner idles TT_DSV41_CONTROL_LATE_CYCLES before its end's check.
    TT_DSV41_CONTROL_MARK_EARLY = 3u,  // An owner marks before its TRISC1's join; its ring writer idles
                                       // TT_DSV41_CONTROL_WRITER_CYCLES once its rows are at home.
    TT_DSV41_CONTROL_MARK_FIRST = 4u,  // A member marks, idles TT_DSV41_CONTROL_MEMBER_CYCLES, then puts its state
                                       // back.
    TT_DSV41_CONTROL_NO_HOOK = 5u,     // A member marks and puts nothing back.
};
// The controls' idles in wall clock cycles: about 6 ms, 3 ms and 2 ms at a Galaxy's clock. The writer's is past the
// time it is done before its BRISC's join without one (about 1 ms at 32 rows a chip, measured), so that the join
// waits for it.
#define TT_DSV41_CONTROL_LATE_CYCLES 8100000u
#define TT_DSV41_CONTROL_WRITER_CYCLES 4050000u
#define TT_DSV41_CONTROL_MEMBER_CYCLES 2700000u
struct TtDsv41RouterKind {
    uint32_t layers;
    uint32_t source;
};
#define TT_DSV41_KIND_STORE_ADDR (TT_EP32_PROGRAM_ADDR + TT_EP32_JOB_BYTES)
constexpr uint32_t dsv41_kind_store(uint32_t kind) {
    return TT_DSV41_KIND_STORE_ADDR + kind * uint32_t(sizeof(TtDsv41KindStore));
}
constexpr uint32_t dsv41_kind_tables(uint32_t kind) {
    return dsv41_kind_store(kind) + uint32_t(__builtin_offsetof(TtDsv41KindStore, tables));
}
static_assert(sizeof(TtDsv41KindStore) == 0x400u && sizeof(TtDsv41Bases) <= sizeof(TtDsv41KindStore::tables) &&
                  sizeof(TtDsv41RouterKind) <= sizeof(TtDsv41KindStore::tables) &&
                  dsv41_kind_store(TT_DSV41_STEP_KINDS) <=
                      TT_EP32_PROGRAM_ADDR + TT_EP32_PROGRAM_JOBS * TT_EP32_JOB_BYTES,
              "the kinds' stores in the program's slots 2 on");
#if !defined(TT_FW_UNIT_ROWS)
static_assert(TT_DSV41_MOE_RING_END <= TT_DSV41_KIND_STORE_ADDR, "a member's low L1 ends under the kinds' stores");
#else
static_assert(TT_DSV41_MOE_GATHER_END <= TT_DSV41_KIND_STORE_ADDR, "a member's low L1 ends under the kinds' stores");
#endif
static_assert(TT_DSV41_OWNER_LOW_END <= TT_DSV41_KIND_STORE_ADDR &&
                  TT_DSV41_OWNER_PART_ADDR + TT_DSV41_OWNER_PART_BYTES <= TT_DSV41_KIND_STORE_ADDR,
              "an owner's low L1 and its part end under the kinds' stores");
static_assert(dsv41_router_section(TT_DSV41_ROUTER_SECTIONS) <= TT_DSV41_KIND_STORE_ADDR &&
                  dsv41_router_partials(TT_DSV41_ROUTER_LAYER_PIECES) <= TT_DSV41_KIND_STORE_ADDR,
              "a router tile's low L1, a hub's too, ends under the kinds' stores");
static_assert(dsv41_kind_store(TT_DSV41_STEP_KINDS) <= TT_EP32_JOB_ADDR && TT_EP32_JOB_ADDR < TT_EP32_INPUT_ADDR,
              "every role's L1 from the input area up lies over the kinds' stores");
// What a tile's BRISC found at a step's copy (TT_EP32_ERROR_STEP_CORE), in the 16 B after its result
// (TT_DSV41_LOOP_OVER_ADDR's, another error's): the soft reset word as it read it, a core of the tile not held
// (dsv41_step_core_bits: NCRISC's, then TRISC0's to TRISC2's), and the step.
constexpr uint32_t dsv41_step_core_bits[] = {1u << 18, 1u << 12, 1u << 13, 1u << 14};
struct TtDsv41StepCores {
    uint32_t held;
    uint32_t step;
    uint32_t zero[2];
};
static_assert(sizeof(TtDsv41StepCores) == TT_EP32_ENDS_ADDR - TT_DSV41_LOOP_OVER_ADDR);
// The nonce of launch `launch`'s step that nonce `a` lies in.
constexpr uint32_t dsv41_step_base(uint32_t a, uint32_t launch) {
    return tt_nonce_add(launch, ((a - launch) & TT_NONCE_COUNT_MASK) / TT_DSV41_STEP_NONCES * TT_DSV41_STEP_NONCES);
}
// A dense flag's nonce (TT_DSV41_WAVE_SLOTS): that of wave `wave` of the layer whose nonce is `layer`, in launch
// `launch` (or the layer's step of it). A step's wave nonces lie in layer order and a layer's in wave order inside the
// step's TT_DSV41_STEP_NONCES, so a slot's flag of a later wave or layer is after an earlier one's (tt_nonce_before,
// between waves of one launch alone) and a looped launch's range (dsv41_loop_nonce) holds them as it holds its
// layers'. A step's layers' nonces are its own + 1 to + TT_DSV41_STEP_WAVE_LAYERS - 1 (its passes', then the head's
// relay's: dsv41_wave_layers_fit), below every wave nonce of its layers, and the next step's begin past both: a word
// holding one kind is compared with that kind alone, and one holding the other by mistake, or left by the head's relay
// (dsv41_shared_hold with the relay's layer nonce, after the step's last window, in the attention holders' word and
// the router tiles' pulled words), equals no wave nonce and is before every wave nonce of its step and the later ones.
// A piece that names a row keeps its layer's nonce in its header: the row names its wave.
#define TT_DSV41_LAYER_WAVES 128u
#define TT_DSV41_STEP_WAVE_LAYERS (TT_DSV41_STEP_NONCES / TT_DSV41_LAYER_WAVES)
constexpr uint32_t dsv41_wave_nonce(uint32_t launch, uint32_t layer, uint32_t wave) {
    const uint32_t step = dsv41_step_base(layer, launch);
    return tt_nonce_add(step, ((layer - step) & TT_NONCE_COUNT_MASK) * TT_DSV41_LAYER_WAVES + wave);
}
// What a repacker's o flag of its chip's row `chip_row` holds once the row's o piece of the layer of nonce `layer` is
// in (lander_o, dsv41_merges_out): the nonce of the row's wave.
constexpr uint32_t dsv41_o_flag_nonce(const Dsv41Shape &s, uint32_t launch, uint32_t layer, uint32_t chip_row) {
    return dsv41_wave_nonce(launch, layer, chip_row / s.wave_rows);
}
// An x_attn piece at a router tile (piece p of a layer its column rows from TT_DSV41_AG8_ROWS p, a column
// owner's after the other's): its slot of the tile's sections and flags, and what its flag holds once it is in. In a
// layer of one pair the piece and the layer's nonce. In a layer of more a pair's pieces take the slots in turn,
// each pair once the pair before is through (TT_DSV41_OWNER_ATTN_CREDIT_ADDR), under its first wave's nonce: a slot's
// flag is waited for equal to it, and what the pair before or a layer before left there is another wave's nonce.
constexpr uint32_t dsv41_attn_slot(const Dsv41Shape &s, uint32_t piece) {
    return piece % dsv41_pair_pieces(s);
}
constexpr uint32_t dsv41_attn_flag_nonce(const Dsv41Shape &s, uint32_t launch, uint32_t layer, uint32_t piece) {
    return s.pairs == 1u ? layer
                         : dsv41_wave_nonce(launch, layer, dsv41_pair_wave(s, piece / dsv41_pair_pieces(s), 0u));
}
// A wave nonce's layer (its nonce) and wave.
struct Dsv41LayerWave {
    uint32_t layer, wave;
};
constexpr Dsv41LayerWave dsv41_wave_of(uint32_t launch, uint32_t nonce) {
    const uint32_t step = dsv41_step_base(nonce, launch), at = (nonce - step) & TT_NONCE_COUNT_MASK;
    return {tt_nonce_add(step, at / TT_DSV41_LAYER_WAVES), at % TT_DSV41_LAYER_WAVES};
}
// Whether a step of `passes` passes keeps its layers' nonces, the head's relay's (its + passes + 1) the last, under
// TT_DSV41_STEP_WAVE_LAYERS: a launch of more fails TT_EP32_ERROR_JOB on its members and router tiles.
constexpr bool dsv41_wave_layers_fit(uint32_t passes) {
    return passes + 1u < TT_DSV41_STEP_WAVE_LAYERS;
}
static_assert(TT_DSV41_STEP_WAVE_LAYERS * TT_DSV41_LAYER_WAVES == TT_DSV41_STEP_NONCES &&
                  TT_DSV41_STEP_WAVE_LAYERS <= TT_DSV41_LAYER_WAVES &&
                  dsv41_wave_layers_fit(TT_DSV41_TABLE_LAYERS + 1u) && TT_DSV41_WAVE_SLOTS <= TT_DSV41_LAYER_WAVES &&
                  TT_DSV41_MAX_BLOCK_ROWS / TT_DSV41_ROUTER_ROWS <= TT_DSV41_LAYER_WAVES,
              "a step's layers' waves fit its nonces above its layers' own, a pass a table layer and its start's, "
              "a layer's waves each a router section at least");
// Whether a draft step of `passes` passes with the head keeps its turns' nonces among its layers': turn t past the
// head's own runs under the head's layer nonce + t (dsv41_markov_flag), a turn a block row of a user.
constexpr bool dsv41_draft_turns_fit(uint32_t passes) {
#if TT_DSV41_LOWLAT
    return dsv41_wave_layers_fit(passes + TT_DSV41_PAIR_ROWS - 1u);
#else
    return dsv41_wave_layers_fit(passes + TT_DSV41_STEP_USER_ROWS);
#endif
}
static_assert(dsv41_wave_nonce(0x5A000000u, 0x5A000001u, 0u) == 0x5A000000u + TT_DSV41_LAYER_WAVES &&
              dsv41_wave_nonce(0x5A000000u, 0x5A000000u + TT_DSV41_STEP_NONCES + 3u, 1u) ==
                  0x5A000000u + TT_DSV41_STEP_NONCES + 3u * TT_DSV41_LAYER_WAVES + 1u &&
              dsv41_wave_of(0x5A000000u, 0x5A000000u + TT_DSV41_STEP_NONCES + 3u * TT_DSV41_LAYER_WAVES + 1u).layer ==
                  0x5A000000u + TT_DSV41_STEP_NONCES + 3u &&
              dsv41_wave_of(0x5A000000u, 0x5A000000u + TT_DSV41_STEP_NONCES + 3u * TT_DSV41_LAYER_WAVES + 1u).wave ==
                  1u);
// A column owner's user lines. Above Engram's region on the owners, past the room kept for Engram's lines in
// the step.
#define TT_DSV41_OWNER_USER_LINES_ADDR 0x13B000u
constexpr uint32_t dsv41_owner_user_line(uint32_t user) {
    return TT_DSV41_OWNER_USER_LINES_ADDR + user * uint32_t(sizeof(TtDsv41UserLine));
}
#define TT_DSV41_OWNER_USER_LINES_END dsv41_owner_user_line(TT_DSV41_COLUMN_ROWS / TT_DSV41_MIN_USER_ROWS)
static_assert(dsv41_engram_x_flag(TT_DSV41_ENGRAM_MODULES, 0u, 0u, 0u) + 0xF00u <= TT_DSV41_OWNER_USER_LINES_ADDR &&
              sizeof(TtDsv41HeadUser) == 16u && sizeof(TtDsv41UserLine) == 64u &&
              __builtin_offsetof(TtDsv41UserLine, step) == 0u && TT_DSV41_LINE_HISTORY == TT_DSV41_ENGRAM_HISTORY_IDS &&
              TT_DSV41_OWNER_USER_LINES_ADDR % 64u == 0u && TT_DSV41_OWNER_USER_LINES_END <= TT_EP32_OUTPUT_END);
// Engram's region stays within an owner's output area, as the user lines do.
static_assert(TT_DSV41_ENGRAM_STEP_END <= TT_EP32_OUTPUT_END);
#define TT_DSV41_HEAD_SQUARES_ADDR TT_DSV41_MOE_CAST_X_ADDR
#define TT_DSV41_HEAD_LINE_ADDR (TT_DSV41_HEAD_SQUARES_ADDR + TT_DSV41_BLOCK_CHIPS * TT_DSV41_SHARED_TILE_ROWS * 4u)
#define TT_DSV41_HEAD_TABLE_ADDR                                                                                       \
    (TT_DSV41_HEAD_LINE_ADDR + TT_DSV41_SHARED_TILE_ROWS * uint32_t(sizeof(TtDsv41HeadRow)))
#define TT_DSV41_HEAD_TABLE_END (TT_DSV41_HEAD_TABLE_ADDR + TT_DSV41_MAX_BLOCK_ROWS * uint32_t(sizeof(TtDsv41HeadRow)))
// Past the table, a member's sampling pass over its logits once they are whole (TtDsv41SampleJob's
// with the table's tau and keys, the scale not applied): its two laid windows, its lanes, and what it leaves for the
// merges: its share's best of each block row (TtDsv41Sample, the token the vocabulary's, so a column owner's rows are
// one run of the line and a token names its place and member), then the end's layer in a flag once the line is whole.
// A member with no share leaves a line of no token (dsv41_sample_none).
#define TT_DSV41_HEAD_WINDOWS_ADDR TT_DSV41_HEAD_TABLE_END
#define TT_DSV41_HEAD_LANES_ADDR (TT_DSV41_HEAD_WINDOWS_ADDR + TT_DSV41_SAMPLE_WINDOWS_BYTES)
#define TT_DSV41_HEAD_BESTS_ADDR (TT_DSV41_HEAD_LANES_ADDR + TT_DSV41_MAX_BLOCK_ROWS * 64u)
#define TT_DSV41_HEAD_BESTS_FLAG_ADDR                                                                                  \
    (TT_DSV41_HEAD_BESTS_ADDR + TT_DSV41_MAX_BLOCK_ROWS * uint32_t(sizeof(TtDsv41Sample)))
#define TT_DSV41_HEAD_BESTS_END (TT_DSV41_HEAD_BESTS_FLAG_ADDR + 64u)
// The team's merge of its members' lines. A member whose line is whole casts {the end's layer, its NoC
// 0 coordinate} to its team, into its member's line of the team's flags. The team's last member, its own line whole,
// pulls each other member's line once that member's flag is in (TT_DSV41_HEAD_TEAM_LINES_ADDR, a line a member: over
// its own sampling pass's windows and lanes, which are done with by then) and leaves the team's best of each block row
// (dsv41_sample_better: ties to the lowest token) in the team's line, then the layer in the line's flag.
#define TT_DSV41_HEAD_TEAM_LINES_ADDR TT_DSV41_HEAD_WINDOWS_ADDR
#define TT_DSV41_HEAD_TEAM_FLAGS_ADDR TT_DSV41_HEAD_BESTS_END
#define TT_DSV41_HEAD_TEAM_BESTS_ADDR (TT_DSV41_HEAD_TEAM_FLAGS_ADDR + TT_DSV41_MOE_MEMBERS * TT_EP32_FLAG_STRIDE)
#define TT_DSV41_HEAD_TEAM_FLAG_ADDR                                                                                   \
    (TT_DSV41_HEAD_TEAM_BESTS_ADDR + TT_DSV41_MAX_BLOCK_ROWS * uint32_t(sizeof(TtDsv41Sample)))
#define TT_DSV41_HEAD_TEAM_END (TT_DSV41_HEAD_TEAM_FLAG_ADDR + 64u)
// Past them, the last part's holder's stage of its half's users' lines (TtDsv41UserLine), for their sampling
// states.
#define TT_DSV41_HEAD_USERS_ADDR TT_DSV41_HEAD_TEAM_END
#define TT_DSV41_HEAD_USERS_END                                                                                        \
    (TT_DSV41_HEAD_USERS_ADDR + TT_DSV41_SHARED_TILE_ROWS / TT_DSV41_MIN_USER_ROWS * uint32_t(sizeof(TtDsv41UserLine)))
// Whether the lines of a team of `members` members, of `block_rows` rows each, fit the last member's pull.
constexpr bool dsv41_head_team_fits(uint32_t members, uint32_t block_rows) {
    return members != 0u && members <= TT_DSV41_MOE_MEMBERS &&
           (members - 1u) * block_rows * uint32_t(sizeof(TtDsv41Sample)) <=
               TT_DSV41_HEAD_BESTS_ADDR - TT_DSV41_HEAD_TEAM_LINES_ADDR;
}
// A draft step's head (TT_DSV41_STEP_DRAFT with TT_DSV41_STEP_HEAD) runs the Markov head's turn 0 before its sampling
// pass: each user's row 0 keeps its logits plus markov.head times x, x the markov.embed
// row of the user's anchor (its line's token 0) times the row's inverse scale: each value an RV32F product with the
// firmware's approximate reciprocal of the scale, then BFP8 a 16 as the packer takes FP32 from Dst. x is a ninth part
// of the end's x, of TT_DSV41_MARKOV_CHUNKS K chunks, laid as a part's: two sections a half
// (dsv41_markov_x_section_bytes) that hold every row of the half, zero in the rows the turn does not own, so a member
// runs it on all of its rows and adds the part's sums of a zero x to the others'. The half's attention holders make
// the sections between them, each its share of the K chunks (TT_DSV41_MARKOV_HOLDER_CHUNKS from
// dsv41_markov_holder_chunk) once its own parts' packs are out, in its spans' area: its users' slices of their embed
// rows from the chip's DRAM (dsv41_dram_markov_embed_addr) at dsv41_markov_embed_stage, a user's rows of a K chunk as
// one block of FP32 rows in TT_DSV41_MARKOV_STAGE_BYTES past them, unpacked to Dst in a section's order and packed.
// The last part's holder's chunks are the half's first, packed where they lie in its two sections there; another's
// are a piece (dsv41_markov_piece: its chunks' exponents, then their datums), which it writes into those sections at
// the last part's holder and then the turn's nonce into its flag there (dsv41_markov_helper_flag). The last part's
// holder, every share in and every member's count of part TT_DSV41_LOGITS_PARTS - TT_DSV41_HEAD_X_SLOTS seen, casts
// the sections into x slot 0 and then the end's layer into the half's flag (dsv41_markov_flag, in the bests' flag's
// line). A member with a share, its parts' packs out and every half's flag in, runs the part on its Markov sections
// (dsv41_dram_markov_head_section: a strip a bank, after its head's in its ring), BF16 whatever the head's format,
// the sums added to its logits in L1. A draft step's users are TT_DSV41_MARKOV_USER_ROWS rows, an FP32 block's Dst
// rows; any other fails TT_EP32_ERROR_JOB.
// The later turns, a turn a block row of a user, the first TT_DSV41_MARKOV_TURNS_RUN of them run: the drafts a
// verify of TT_DSV41_MARKOV_VERIFY_ROWS rows a user reads, one a row past its anchor. A block row past them has no
// turn (a verify of the block's rows: the last row), its draft one no line takes: the row keeps the head's logits and
// the other turns' zero sums. Turn t is the same part on each
// user's row t, x the embed row of the user's line's token t, row t - 1's draft, and runs under the head's layer nonce
// + t and an exchange of its own (TtDsv41OwnerJob hc_exchanges counts the turns' after the head's). A column owner,
// turn t - 1's rows' bests whole, writes row t - 1's token into each of its users' lines' token t and then turn t's
// nonce into its turn word (TT_DSV41_OWNER_HEAD_TURN). A holder, once both of its chip's column owners' turn words
// show it, pulls its half's users' lines again, reads their embed rows' slices and makes its share with the turn's
// row; the last part's casts the sections into x slot 0 and then the turn's nonce into the half's flag. A member,
// every half's flag at the turn's nonce, runs the part again (its Markov sections stay in its ring's last strips),
// samples every row again and sends its line under the turn's nonce, as the head's. So a row's logits take every
// turn's part, a zero x's sums in the turns it does not own, and its token is taken after its own. A launch whose
// passes leave the turns no layer nonce (dsv41_draft_turns_fit) fails TT_EP32_ERROR_JOB.
#define TT_DSV41_MARKOV_CHUNKS 16u
#define TT_DSV41_MARKOV_SECTION_CHUNKS (TT_DSV41_MARKOV_CHUNKS / 2u)
#define TT_DSV41_MARKOV_USER_ROWS 4u
#define TT_DSV41_MARKOV_TURNS TT_DSV41_MARKOV_USER_ROWS
#define TT_DSV41_MARKOV_VERIFY_ROWS TT_DSV41_STEP_USER_ROWS
#define TT_DSV41_MARKOV_TURNS_RUN (TT_DSV41_MARKOV_VERIFY_ROWS - 1u)
#define TT_DSV41_MARKOV_EMBED_ROW_BYTES (TT_DSV41_MARKOV_CHUNKS * TT_MVMUL_TILE_DIM * 2u)
#define TT_DSV41_MARKOV_HOLDER_CHUNKS (TT_DSV41_MARKOV_CHUNKS / TT_DSV41_LOGITS_PARTS)
#define TT_DSV41_MARKOV_EMBED_SLICE_BYTES (TT_DSV41_MARKOV_HOLDER_CHUNKS * TT_MVMUL_TILE_DIM * 2u)
#define TT_DSV41_MARKOV_STAGE_BYTES (TT_DSV41_MARKOV_HOLDER_CHUNKS * TT_DSV41_MARKOV_USER_ROWS * 64u)
// The first K chunk of the share of a half's holder of part `part`: the last part's holder's are the half's first.
constexpr uint32_t dsv41_markov_holder_chunk(uint32_t part) {
    return (part + 1u) % TT_DSV41_LOGITS_PARTS * TT_DSV41_MARKOV_HOLDER_CHUNKS;
}
constexpr uint32_t dsv41_markov_x_section_bytes(uint32_t rows) {
    return dsv41_shared_x_section_bytes(TT_DSV41_MARKOV_SECTION_CHUNKS,
                                        dsv41_shared_half_rows(rows) / TT_MVMUL_TILE_DIM);
}
constexpr uint32_t dsv41_markov_embed_stage(uint32_t rows) {
    return TT_DSV41_MOE_HOLDER_SPANS_ADDR + 2u * dsv41_markov_x_section_bytes(rows);
}
constexpr uint32_t dsv41_markov_stage(uint32_t rows) {
    return dsv41_markov_embed_stage(rows) +
           dsv41_shared_half_rows(rows) / TT_DSV41_MARKOV_USER_ROWS * TT_DSV41_MARKOV_EMBED_SLICE_BYTES;
}
constexpr uint32_t dsv41_markov_piece(uint32_t rows) {
    return dsv41_markov_stage(rows) + TT_DSV41_MARKOV_STAGE_BYTES;
}
constexpr uint32_t dsv41_markov_piece_bytes(uint32_t rows) {
    return dsv41_shared_x_section_bytes(TT_DSV41_MARKOV_HOLDER_CHUNKS,
                                        dsv41_shared_half_rows(rows) / TT_MVMUL_TILE_DIM);
}
constexpr uint32_t dsv41_markov_flag(uint32_t half) {
    return TT_DSV41_HEAD_BESTS_FLAG_ADDR + (1u + half) * 16u;
}
// The flag of the half's holder of part `part` at the half's last part's holder, past its stage of its users' lines:
// the nonce of the turn whose share that holder has written into its sections, which its part's cast has left by
// then: a holder makes its first share once its own member has read the last part's x. The last part's holder zeroes
// the flags ahead of that cast (markov_helpers_clear), so the zero comes before any holder's first write of the step
// by the last part's flag, which follows its x, and a flag an earlier step or launch left shows no turn of this one.
constexpr uint32_t dsv41_markov_helper_flag(uint32_t part) {
    return TT_DSV41_HEAD_USERS_END + part * 16u;
}
#if TT_DSV41_LOWLAT
// Under the pairs (TT_DSV41_UNROUTED_PAIRS; `pairs` everywhere below) a stream is a pair's two users: the turns a
// draft step runs, the rows an accept runs over, whether block user `user` is a pair's slot B, block row `row`'s row
// among its stream's, and the row of block user `user` that turn `turn` is on (TT_DSV41_NO_TURN_ROW: none, the user's
// rows take a zero x in it). A line's token of a turn's row is the token the turn's x is made of. A pair's row's
// token is its own user's line's (the verify's start reads it there); slot A's line holds the pair's first
// TT_DSV41_MAX_USER_ROWS rows' too, the ones past its own rows as slot B's line has them.
#define TT_DSV41_NO_TURN_ROW 0xFFFFFFFFu
constexpr uint32_t dsv41_turns_run(bool pairs) {
    return pairs ? TT_DSV41_PAIR_ROWS - 1u : TT_DSV41_MARKOV_TURNS_RUN;
}
constexpr uint32_t dsv41_stream_accept_rows(bool pairs, uint32_t user_rows) {
    return pairs ? TT_DSV41_PAIR_ROWS : user_rows;
}
// A draft step's block: the rows of a stream that see each other in its append tile, a pair's anchor and the 6 rows
// after it (slot A's rows and slot B's first three: the reference's block at 7 rows for its 5), else a user's rows.
constexpr uint32_t dsv41_draft_block_rows(bool pairs, uint32_t user_rows) {
    return pairs ? TT_DSV41_PAIR_ROWS - 1u : user_rows;
}
constexpr bool dsv41_pair_follows(bool pairs, uint32_t user) {
    return pairs && user % 2u != 0u;
}
constexpr uint32_t dsv41_stream_row(bool pairs, uint32_t user_rows, uint32_t row) {
    return row % (pairs ? 2u * user_rows : user_rows);
}
constexpr uint32_t dsv41_turn_row(bool pairs, uint32_t user_rows, uint32_t user, uint32_t turn) {
    const uint32_t first = dsv41_pair_follows(pairs, user) ? user_rows : 0u;
    return turn >= first && turn - first < user_rows && turn < dsv41_turns_run(pairs) ? turn - first
                                                                                      : TT_DSV41_NO_TURN_ROW;
}
// A pair's row `row`'s token of its two users' lines `lines`, slot A's first.
template<typename Line> constexpr uint32_t dsv41_pair_token(const Line *lines, uint32_t user_rows, uint32_t row) {
    return lines[row / user_rows].token[row % user_rows];
}
static_assert(dsv41_turn_row(false, 4u, 3u, 2u) == 2u && dsv41_turn_row(false, 4u, 3u, 3u) == TT_DSV41_NO_TURN_ROW &&
                  dsv41_turn_row(true, 4u, 2u, 3u) == 3u && dsv41_turn_row(true, 4u, 2u, 4u) == TT_DSV41_NO_TURN_ROW &&
                  dsv41_turn_row(true, 4u, 3u, 4u) == 0u && dsv41_turn_row(true, 4u, 3u, 0u) == TT_DSV41_NO_TURN_ROW &&
                  dsv41_turn_row(true, 4u, 3u, 6u) == 2u && dsv41_turn_row(true, 4u, 3u, 7u) == TT_DSV41_NO_TURN_ROW &&
                  TT_DSV41_PAIR_ROWS <= 2u * TT_DSV41_STEP_USER_ROWS,
              "a pair's turns: slot A's rows in turn, then slot B's first three");
static_assert(TT_DSV41_LINE_HISTORY < TT_DSV41_STEP_USER_ROWS,
              "a pair's second user's history is its first user's rows' tokens past the anchor");
#endif
static_assert(TT_DSV41_MARKOV_USER_ROWS == TT_DSV41_STEP_USER_ROWS && TT_DSV41_MARKOV_TURNS_RUN != 0u &&
                  TT_DSV41_MARKOV_TURNS_RUN <= TT_DSV41_MARKOV_TURNS &&
                  TT_DSV41_MARKOV_TURNS_RUN < TT_DSV41_MAX_USER_ROWS &&
                  TT_DSV41_MARKOV_CHUNKS % TT_DSV41_LOGITS_PARTS == 0u &&
                  TT_DSV41_MARKOV_SECTION_CHUNKS % TT_DSV41_MARKOV_HOLDER_CHUNKS == 0u &&
                  TT_DSV41_MARKOV_EMBED_SLICE_BYTES % 64u == 0u &&
                  dsv41_markov_embed_stage(TT_DSV41_MAX_BLOCK_ROWS) % 64u == 0u &&
                  dsv41_markov_stage(TT_DSV41_MAX_BLOCK_ROWS) % 64u == 0u &&
                  dsv41_markov_piece(TT_DSV41_MAX_BLOCK_ROWS) + dsv41_markov_piece_bytes(TT_DSV41_MAX_BLOCK_ROWS) <=
                      TT_DSV41_MOE_HOLDER_SPANS_ADDR + 2u * TT_DSV41_ROUTER_SPANS_BYTES &&
                  dsv41_markov_flag(2u) <= TT_DSV41_HEAD_BESTS_END &&
                  dsv41_markov_helper_flag(TT_DSV41_LOGITS_PARTS - 1u) <= TT_DSV41_MOE_SHARED_HIDDEN_ADDR &&
                  dsv41_markov_x_section_bytes(TT_DSV41_MAX_BLOCK_ROWS) <=
                      dsv41_logits_x_section_bytes(TT_DSV41_MAX_BLOCK_ROWS),
              "a Markov turn's x in a half's room of x slot 0, a holder's stages and piece in its spans, the halves' "
              "flags in the bests' flag's line and the holders' past the last part's holder's users");
// The rows' edits in a verify step's head of sampling mode TT_DSV41_SAMPLING_EDITS (TtDsv41EditRow), under the hidden
// to its start: the last part's holder's line of its half's rows' (its half's users' request lines' edits, pulled
// from their column owners into its stage of its users' lines once its rows' keys are made, each user's on each of
// its rows), which it casts to every member's table by block row behind the row table, so the last part's flag says
// both are in. The range is the head's while it runs. A pass's four users of it are done by then: the dense column
// jobs' second x section (TT_DSV41_MOE_SHARED_X_ADDR), the q_b ring's last slot (TT_DSV41_Q_B_SLOTS), a gatherer's half
// rows (TT_DSV41_MOE_GATHER_ADDR) and a dot member's plane slots (TT_DSV41_HC_DOT_SLOTS_ADDR).
#define TT_DSV41_HEAD_EDITS_END TT_DSV41_MOE_SHARED_HIDDEN_ADDR
#define TT_DSV41_HEAD_EDITS_ADDR (TT_DSV41_HEAD_EDITS_END - TT_DSV41_MAX_BLOCK_ROWS * uint32_t(sizeof(TtDsv41EditRow)))
#define TT_DSV41_HEAD_EDIT_LINE_ADDR                                                                                   \
    (TT_DSV41_HEAD_EDITS_ADDR - TT_DSV41_SHARED_TILE_ROWS * uint32_t(sizeof(TtDsv41EditRow)))
// The 64-row unit's map has no head.
#if !defined(TT_FW_UNIT_ROWS)
static_assert(TT_DSV41_HEAD_EDIT_LINE_ADDR == 0x128A40u && TT_DSV41_HEAD_EDITS_ADDR == 0x129240u &&
                  TT_DSV41_HEAD_EDITS_END == 0x12A240u && TT_DSV41_HEAD_EDIT_LINE_ADDR % 64u == 0u &&
                  dsv41_markov_helper_flag(TT_DSV41_LOGITS_PARTS - 1u) <= TT_DSV41_HEAD_EDIT_LINE_ADDR,
              "the rows' edits' line and table past the last part's holder's helpers' flags, to the hidden's start");
#endif
// The column owners' merge and the exchange. A team's last member writes each of the chip's column
// owners its column rows of the team's line and then the layer in the team's flag there, in order. The owner, once its
// 12 teams' flags are in, takes each column row's best of them: its place's record, the first words of the row's
// record of its place in its partials table (dsv41_owner_partials), in the buffer of the launch's last exchange
// (TtDsv41OwnerJob hc_exchanges counts the head's after the summers'), with the row's flag after it. Its TRISC0 sends
// them as that exchange's partials pieces, and once the other 7 places' pieces are in the owner takes each column
// row's best of the 8 records: the row's token, the same at that owner of every chip of the block. Above the sampling
// line: the teams' lines, their flags, the rows' bests, and the owner's state: the layer once the rows' bests are
// whole and its users' accepts made, its step (TT_DSV41_OWNER_HEAD_*), the exchange's flag value and buffer, then wall
// clocks: its teams' lines in, its records out, the places' records in, its rows' bests whole. A user's first row's
// record also carries its line's `read` as that place's column owner holds it (TT_DSV41_HEAD_RECORD_READ), so every
// owner of the block has the word of the user's home chip. And after it the digest of its request line and its line's
// temperature and seed as that place's owner holds them (TT_DSV41_HEAD_RECORD_REQUEST, dsv41_request_digest), so every
// owner has the 8 places' digests of a user: one that differs from its own fails the owner's job before any of its
// users' commits (TT_EP32_ERROR_REQUEST), on all 8 chips, since they hold the same records.
#define TT_DSV41_HEAD_RECORD_READ 8u
#define TT_DSV41_HEAD_RECORD_REQUEST 12u
#define TT_DSV41_OWNER_HEAD_TEAMS_ADDR TT_DSV41_OWNER_USER_LINES_END
constexpr uint32_t dsv41_owner_head_team(uint32_t team, uint32_t column_row) {
    return TT_DSV41_OWNER_HEAD_TEAMS_ADDR +
           (team * TT_DSV41_COLUMN_ROWS + column_row) * uint32_t(sizeof(TtDsv41Sample));
}
#define TT_DSV41_OWNER_HEAD_FLAGS_ADDR dsv41_owner_head_team(TT_DSV41_CHIP_EXPERTS, 0u)
constexpr uint32_t dsv41_owner_head_flag(uint32_t team) {
    return TT_DSV41_OWNER_HEAD_FLAGS_ADDR + team * TT_EP32_FLAG_STRIDE;
}
#define TT_DSV41_OWNER_HEAD_BESTS_ADDR ((dsv41_owner_head_flag(TT_DSV41_CHIP_EXPERTS) + 63u) & ~63u)
#define TT_DSV41_OWNER_HEAD_STATE_ADDR                                                                                 \
    (TT_DSV41_OWNER_HEAD_BESTS_ADDR + TT_DSV41_COLUMN_ROWS * uint32_t(sizeof(TtDsv41Sample)))
#define TT_DSV41_OWNER_HEAD_END (TT_DSV41_OWNER_HEAD_STATE_ADDR + 64u)
#define TT_DSV41_OWNER_HEAD_TEAMS 1u  // Its teams' lines awaited.
#define TT_DSV41_OWNER_HEAD_PLACES 2u // Its records out; the other places' pieces awaited.
#define TT_DSV41_OWNER_HEAD_ACCEPT 3u // Its rows' bests whole; its users' accepts, on its own L1 alone.
#define TT_DSV41_OWNER_HEAD_DONE 4u
#define TT_DSV41_OWNER_HEAD_ROUND 5u // A test round: the chip's parts of it, then the other places', awaited.
#define TT_DSV41_OWNER_HEAD_STAMPS 4u
// A draft step's head's (dsv41_markov_flag), in the state's words past its five wall clocks: when the rows'
// bests of each turn past turn 0 were whole; the owner's turn word, the nonce of the last turn its users' lines
// hold the token of (the head's layer nonce + the turn), which the chip's last part's holders poll; then two more
// clocks, when its users' lines took their last draft (the last turn's rows' tokens, which no turn word follows)
// and when their step words took the next step's nonce: nothing reads a line during a draft launch, so the clocks
// are what shows the step words were stored last.
#define TT_DSV41_OWNER_HEAD_TURN_STAMPS (TT_DSV41_OWNER_HEAD_STAMPS + 5u)
#define TT_DSV41_OWNER_HEAD_TURN 12u
#define TT_DSV41_OWNER_HEAD_TURN_ADDR (TT_DSV41_OWNER_HEAD_STATE_ADDR + TT_DSV41_OWNER_HEAD_TURN * 4u)
#define TT_DSV41_OWNER_HEAD_TOKENS_STAMP 13u
#define TT_DSV41_OWNER_HEAD_NEXT_STAMP 14u
// Whether a launch's ends name a draft step with the head, whose owners run the turns; and whether an owner's job of
// `user_rows` rows a user, `layers` passes and `hc_exchanges` exchanges may: a turn a draft its lines take, each of a
// block row, with a layer nonce and, after the head's, an exchange of its own. One that may not fails
// TT_EP32_ERROR_JOB.
constexpr bool dsv41_draft_turns(uint32_t step_ends) {
    return (step_ends & (TT_DSV41_STEP_DRAFT | TT_DSV41_STEP_HEAD)) == (TT_DSV41_STEP_DRAFT | TT_DSV41_STEP_HEAD);
}
#if TT_DSV41_LOWLAT
constexpr bool dsv41_owner_turns_run(bool pairs, uint32_t user_rows, uint32_t layers, uint32_t hc_exchanges) {
    return user_rows == TT_DSV41_MARKOV_TURNS && hc_exchanges >= dsv41_turns_run(pairs) &&
#else
constexpr bool dsv41_owner_turns_run(uint32_t user_rows, uint32_t layers, uint32_t hc_exchanges) {
    return user_rows == TT_DSV41_MARKOV_TURNS && hc_exchanges >= TT_DSV41_MARKOV_TURNS_RUN &&
#endif
           dsv41_draft_turns_fit(layers);
}
#if TT_DSV41_LOWLAT
// A turn's clocks' place among a draft step's stamps: a member's turns past its rows' (TT_DSV41_MARKOV_TURNS, a
// pair's last) share the last turn's, an owner's past TT_DSV41_MARKOV_TURNS - 1 likewise.
constexpr uint32_t dsv41_turn_stamp(uint32_t turn) {
    return turn < TT_DSV41_MARKOV_TURNS ? turn : TT_DSV41_MARKOV_TURNS - 1u;
}
#endif
static_assert(TT_DSV41_OWNER_HEAD_TURN_STAMPS + TT_DSV41_MARKOV_TURNS - 1u <= TT_DSV41_OWNER_HEAD_TURN &&
                  TT_DSV41_OWNER_HEAD_TURN_ADDR % 16u == 0u &&
                  TT_DSV41_OWNER_HEAD_TURN < TT_DSV41_OWNER_HEAD_TOKENS_STAMP &&
                  TT_DSV41_OWNER_HEAD_TOKENS_STAMP < TT_DSV41_OWNER_HEAD_NEXT_STAMP &&
                  (TT_DSV41_OWNER_HEAD_NEXT_STAMP + 1u) * 4u <=
                      TT_DSV41_OWNER_HEAD_END - TT_DSV41_OWNER_HEAD_STATE_ADDR &&
                  TT_DSV41_OWNER_HEAD_END - TT_DSV41_OWNER_HEAD_STATE_ADDR == 64u,
              "a draft step's turns' clocks, the turn word and the lines' two clocks in the owner's head state's 16 "
              "words as they are");
static_assert(TT_DSV41_ENGRAM_STEP_END <= TT_DSV41_OWNER_USER_LINES_ADDR &&
                  TT_DSV41_OWNER_HEAD_TEAMS_ADDR % 64u == 0u && TT_DSV41_OWNER_HEAD_STATE_ADDR % 64u == 0u &&
                  TT_DSV41_OWNER_HEAD_END <= TT_EP32_OUTPUT_END && TT_DSV41_HEAD_RECORD_READ == sizeof(TtDsv41Sample) &&
                  TT_DSV41_HEAD_RECORD_REQUEST == TT_DSV41_HEAD_RECORD_READ + 4u &&
                  TT_DSV41_HEAD_RECORD_REQUEST + 4u <= TT_DSV41_HC_PARTIAL_FLAG,
              "the head's lines on an owner above Engram's region and the user lines, within its output area");
// The accept, on every column owner once its rows' bests are whole, before the
// layer goes into its state; a fifth wall clock follows the state's four. A user's user_rows verify rows are
// consecutive column rows of one owner, user u's from u user_rows: row 0 ran on its anchor and rows 1 on on its drafts,
// its line's tokens (TtDsv41UserLine), and row j's best is the token that follows row j's. Draft j is
// accepted when it equals row j - 1's token; n is the longest run of accepted drafts from draft 1. The user's commit
// is the n + 1 tokens of rows 0 to n: the accepted drafts' and the token after them, its next anchor. They go into
// the user's ring at their positions (row j's at position + 1 + j), and the line moves on in place: the anchor into
// its rows' tokens, the tokens of rows n, n - 1 and n - 2 ahead of its history, its position n + 1 on, n. Its record:
// n, those tokens (the slots past them no token, dsv41_sample_none's) and then the end's layer, once the record and
// the line are whole; the lines' step words, the next step's nonce, are stored between. The block's 8 chips hold
// the same record for a user, each from its own lines. An anchor past the vocabulary fails TT_EP32_ERROR_JOB.
// A user's ring: its committed tokens by position modulo TT_DSV41_RING_TOKENS, which the host reads at its own pace
// from the user's home chip, leaving the first position it has not read in that chip's line (`read`). The device never
// writes over a token not read: a user whose ring has no room for a step's rows past the read position (as its home
// chip's record of the head's exchange gives it, so the block's chips decide alike) commits nothing that step, its
// record's n TT_DSV41_COMMIT_STALLED, and of its line only the step word moves: its rows run again at their positions.
// A user's turn ends on the device (its request line, TtDsv41UserRequest): the run of accepted drafts ends at the
// first of its rows whose token is one of the user's stop tokens or the token of its limit position
// (dsv41_request_finish). That row's token is committed and is the anchor the line keeps, and the reason is latched in
// the request's state after the line has moved and before the record's n, which is then dsv41_commit_finished of the
// reason and the tokens the step committed. From the next verify on the user takes the stalled user's form, by its
// state and ahead of its ring's room: no token, no ring slot, its line standing but for the step word, its record's n
// the reason with no token. Its rows still run and a draft step still drafts them.
// Forced rows (a prompt's tail through the step): a request line's `forced` is the position of the last token its
// user takes as given, and the host lays those tokens in the user's ring at their positions, on the block's 8 chips,
// before the launch. A row whose best is of a forced position commits the ring's token of that position in its
// best's place (dsv41_accept_token) and ends no turn; its draft is accepted as any is, the line's tokens being the
// ring's: the accept lays the forced tokens of the positions past the next anchor's in the line's rows past the
// first, and a draft step's owner writes no draft over one (dsv41_draft_taken). The first row whose best is of a
// position past `forced` gives the user's first sampled token. While the token after its anchor's is forced a user
// commits only with ring room for the next step's rows too (dsv41_accept_rows), whose tokens its line takes from the
// ring.
#define TT_DSV41_COMMIT_TOKENS 8u
#define TT_DSV41_COMMIT_STALLED 0xFFFFFFFFu
#define TT_DSV41_COMMIT_FINISHED 0xFFFFFE00u
#define TT_DSV41_FINISH_STOP 1u  // A stop token committed.
#define TT_DSV41_FINISH_LIMIT 2u // The token of the limit position committed.
#define TT_DSV41_FINISH_REASONS 32u
// A finished user's record's n: its reason and the tokens the step committed, its accept length + 1 in the step that
// cut and none after it.
constexpr uint32_t dsv41_commit_finished(uint32_t reason, uint32_t count) {
    return TT_DSV41_COMMIT_FINISHED | reason << 4 | count;
}
// A record's n's finish reason, 0 for a user that runs on, and the tokens its step committed.
constexpr uint32_t dsv41_commit_reason(uint32_t n) {
    return n >= TT_DSV41_COMMIT_FINISHED && n != TT_DSV41_COMMIT_STALLED ? (n & 0x1FFu) >> 4 : 0u;
}
constexpr uint32_t dsv41_commit_count(uint32_t n) {
    return n == TT_DSV41_COMMIT_STALLED ? 0u : n >= TT_DSV41_COMMIT_FINISHED ? n & 15u : n + 1u;
}
static_assert(TT_DSV41_COMMIT_TOKENS < 16u && TT_DSV41_MAX_USER_ROWS < TT_DSV41_COMMIT_FINISHED &&
                  dsv41_commit_finished(TT_DSV41_FINISH_REASONS - 1u, TT_DSV41_COMMIT_TOKENS) <
                      TT_DSV41_COMMIT_STALLED &&
                  dsv41_commit_reason(dsv41_commit_finished(TT_DSV41_FINISH_LIMIT, 3u)) == TT_DSV41_FINISH_LIMIT &&
                  dsv41_commit_count(dsv41_commit_finished(TT_DSV41_FINISH_LIMIT, 3u)) == 3u &&
                  dsv41_commit_reason(TT_DSV41_COMMIT_STALLED) == 0u &&
                  dsv41_commit_count(TT_DSV41_COMMIT_STALLED) == 0u && dsv41_commit_reason(5u) == 0u &&
                  dsv41_commit_count(5u) == 6u &&
                  dsv41_commit_count(dsv41_commit_finished(TT_DSV41_FINISH_STOP, TT_DSV41_COMMIT_TOKENS)) ==
                      TT_DSV41_COMMIT_TOKENS &&
                  dsv41_commit_reason(dsv41_commit_finished(TT_DSV41_FINISH_STOP, TT_DSV41_COMMIT_TOKENS)) ==
                      TT_DSV41_FINISH_STOP,
              "a finish's n holds any reason with a record's tokens under the stalled n, an accept length under a "
              "finish's");
#define TT_DSV41_RING_TOKENS 256u
constexpr bool dsv41_ring_room(uint32_t position, uint32_t user_rows, uint32_t read) {
    return position + 1u + user_rows - read <= TT_DSV41_RING_TOKENS;
}
struct TtDsv41Commit {
    uint32_t layer;
    uint32_t n;
    uint32_t token[TT_DSV41_COMMIT_TOKENS];
};
// A user's request line, its second line on the column owner of its rows at every chip of its block
// (TT_DSV41_OWNER_REQUESTS_ADDR): what the host asks of the user's turn, laid alike on the 8 chips before a launch.
// `state` is the device's: 0 while the user runs, else the finish reason its accept latched (TT_DSV41_FINISH_*); the
// host arms a user with 0. `limit` is the position of the last token the user may commit, its line's position once
// that token is committed: always laid, there is no value for none. `stop` its stop tokens, a slot without one
// holding dsv41_sample_none's token. `forced` is the position of the last token the user takes as given (the accept,
// forced rows), 0 for none: a running user's limit is past it. `edits` its rows' edits' count and `edit` those
// entries (TtDsv41EditRow's, the
// same for each of its rows at every step its line stands), the entries past the count zero. The words from `cut` to
// `edits` but `forced` are kept for the features their names say and are zero:
// an accept fails TT_EP32_ERROR_JOB on a line it cannot serve (dsv41_request_served). Nothing writes a line inside
// a launch but the accept its state: a host write there waits for a step edge's latch.
#define TT_DSV41_REQUEST_STOPS 4u
struct TtDsv41UserRequest {
    uint32_t state;
    uint32_t limit;
    uint32_t stop[TT_DSV41_REQUEST_STOPS];
    uint32_t cut[2];
    uint32_t forced;
    uint32_t penalty[2];
    uint32_t edits;
    TtDsv41Sample edit[TT_DSV41_ROW_EDITS];
};
#define TT_DSV41_REQUEST_WORDS (uint32_t(sizeof(TtDsv41UserRequest)) / 4u)
#define TT_DSV41_REQUEST_SERVED_WORDS (uint32_t(__builtin_offsetof(TtDsv41UserRequest, cut)) / 4u)
#define TT_DSV41_REQUEST_EDITS_WORD (uint32_t(__builtin_offsetof(TtDsv41UserRequest, edits)) / 4u)
#define TT_DSV41_REQUEST_FORCED_WORD (uint32_t(__builtin_offsetof(TtDsv41UserRequest, forced)) / 4u)
#define TT_DSV41_REQUEST_ACCEPT_WORD (uint32_t(__builtin_offsetof(TtDsv41UserRequest, penalty)) / 4u)
#define TT_DSV41_ACCEPT_SCALE 1000u
static_assert(sizeof(TtDsv41UserRequest) == 64u && __builtin_offsetof(TtDsv41UserRequest, edits) == 44u &&
                  sizeof(TtDsv41UserRequest) == sizeof(TtDsv41UserLine),
              "a request line's edits in its last five words; a holder's stage of its half's users' lines holds "
              "their request lines");
// Synthetic acceptance length (penalty[0]): 0 (off) or [1000, rows * 1000] in thousandths of tokens committed per
// verify cycle (1 + accepted drafts).
constexpr bool dsv41_accept_milli_valid(uint32_t milli, uint32_t rows) {
    return milli == 0u || (milli >= TT_DSV41_ACCEPT_SCALE && milli <= rows * TT_DSV41_ACCEPT_SCALE);
}
// Target accepted drafts in [0, rows - 1] for a verify step at `position` with `accept_milli` in [1000, rows * 1000].
// Stateless Beatty lattice T(k) = floor(k * p / 1000), periodic modulo p so 32-bit arithmetic suffices for any
// uint32_t position on RV32 freestanding firmware: every step on the lattice commits floor(AL) or ceil(AL) tokens
// and achieves exact mean acceptance length accept_milli / 1000.0 with zero mutable state across all owners.
constexpr uint32_t dsv41_forced_accept_drafts(uint32_t position, uint32_t accept_milli, uint32_t rows) {
    constexpr uint32_t q = TT_DSV41_ACCEPT_SCALE;
    const uint32_t p = accept_milli > rows * q ? rows * q : (accept_milli < q ? q : accept_milli);
    const uint32_t r = position % p;
    const uint32_t k0 = (r * q + q - 1u) / p;
    const uint32_t next = ((k0 + 1u) * p) / q;
    const uint32_t delta = next - r;
    return delta <= 1u ? 0u : (delta - 1u >= rows ? rows - 1u : delta - 1u);
}
static_assert(dsv41_accept_milli_valid(0u, 4u) && !dsv41_accept_milli_valid(999u, 4u) &&
                  dsv41_accept_milli_valid(1000u, 4u) && dsv41_accept_milli_valid(4000u, 4u) &&
                  !dsv41_accept_milli_valid(4001u, 4u) && dsv41_forced_accept_drafts(0u, 1000u, 4u) == 0u &&
                  dsv41_forced_accept_drafts(0u, 4000u, 4u) == 3u && dsv41_forced_accept_drafts(0u, 2500u, 4u) == 1u &&
                  dsv41_forced_accept_drafts(2u, 2500u, 4u) == 2u && dsv41_forced_accept_drafts(5u, 2500u, 4u) == 1u &&
                  dsv41_forced_accept_drafts(7u, 2500u, 4u) == 2u &&
                  dsv41_forced_accept_drafts(2498u, 2500u, 4u) == 1u &&
                  dsv41_forced_accept_drafts(2499u, 2500u, 4u) == 0u,
              "forced acceptance length lattice commits exact floor/ceil draft counts");
// Whether a step of sampling mode `sampling` serves a request line's edits: none without the mode's bit
// TT_DSV41_SAMPLING_EDITS, else at most TT_DSV41_ROW_EDITS, each a ban or a force of a token of the vocabulary, no
// token twice, or the last of them a near tie's entry of a gap (dsv41_near_gap), and every entry past the count zero.
inline bool dsv41_request_edits_served(const volatile TtDsv41UserRequest &request, uint32_t sampling) {
    static_assert(TT_DSV41_ROW_EDITS == 2u);
    const uint32_t count = request.edits;
    if (count > (sampling & TT_DSV41_SAMPLING_EDITS ? TT_DSV41_ROW_EDITS : 0u)) {
        return false;
    }
    bool served = count < TT_DSV41_ROW_EDITS || request.edit[0].token != request.edit[1].token;
    for (uint32_t i = 0; i < TT_DSV41_ROW_EDITS; ++i) {
        const uint32_t value = request.edit[i].value, token = request.edit[i].token;
        const bool near = i + 1u == count && (token & TT_DSV41_EDIT_NEAR) != 0u;
        const bool entry = near ? dsv41_near_gap(value) : dsv41_edit_value(value) && token < TT_DSV41_VOCAB;
        served = served && (i < count ? entry : (value | token) == 0u);
    }
    return served;
}
// Whether a request whose `forced` is `forced` forces the token of `position`, a row's token's: a position past a
// context's first, so none under a `forced` of 0.
constexpr bool dsv41_forced_at(uint32_t forced, uint32_t position) {
    return position <= forced;
}
// The token an accept takes for a row whose best is `best`, the token of `position`: the ring's where the user's
// request forces that position's, else the best. `ring` is the user's, by position modulo TT_DSV41_RING_TOKENS.
inline uint32_t dsv41_accept_token(const volatile uint32_t *ring, uint32_t forced, uint32_t position, uint32_t best) {
    return dsv41_forced_at(forced, position) ? ring[position % TT_DSV41_RING_TOKENS] : best;
}
// The rows past a user's position its accept has ring room for (dsv41_ring_room) where it commits: its step's, and
// the next step's too while the token after its anchor's is forced.
constexpr uint32_t dsv41_accept_rows(uint32_t user_rows, uint32_t forced, uint32_t position) {
    return dsv41_forced_at(forced, position + 1u) ? 2u * user_rows : user_rows;
}
// Whether a draft step's turn `turn`'s draft goes into token `turn` of a line at `position`: not over a forced token.
constexpr bool dsv41_draft_taken(uint32_t forced, uint32_t position, uint32_t turn) {
    return !dsv41_forced_at(forced, position + turn);
}
// The most tokens a request forces past the first position of a launch whose host neither reads the user's ring nor
// lays it again (its line's `read` stands a position past that first one): the user has room at every position
// short of the last forced one.
constexpr uint32_t dsv41_forced_most(uint32_t user_rows) {
    return TT_DSV41_RING_TOKENS + 1u - 2u * user_rows;
}
static_assert(dsv41_accept_rows(4u, 0u, 7u) == 4u && dsv41_accept_rows(4u, 8u, 7u) == 8u &&
                  dsv41_accept_rows(4u, 8u, 8u) == 4u && dsv41_draft_taken(0u, 7u, 1u) &&
                  !dsv41_draft_taken(9u, 7u, 2u) && dsv41_draft_taken(9u, 7u, 3u) &&
                  dsv41_ring_room(6u + dsv41_forced_most(4u),
                                  dsv41_accept_rows(4u, 7u + dsv41_forced_most(4u), 6u + dsv41_forced_most(4u)), 8u) &&
                  !dsv41_ring_room(7u + dsv41_forced_most(4u),
                                   dsv41_accept_rows(4u, 8u + dsv41_forced_most(4u), 7u + dsv41_forced_most(4u)), 8u),
              "a forced user's room is two steps' rows to its last forced token, a draft goes over no forced token, "
              "and a launch from position 7 forces the most its ring's room lets a user reach");
// Whether an accept serves the request of a user at `position` in a step of sampling mode `sampling`
// (TT_DSV41_SAMPLING_*): a state it knows, a running user's limit past its position and past its `forced`, every
// kept word zero. In a step
// whose head runs the test rounds (TT_DSV41_SAMPLING_FILTERS) its two cut words are served too, and in one whose rows
// take their edits (TT_DSV41_SAMPLING_EDITS) its edits (dsv41_request_edits_served).
#define TT_DSV41_REQUEST_CUT_WORDS 2u
static_assert(TT_DSV41_REQUEST_FORCED_WORD == TT_DSV41_REQUEST_SERVED_WORDS + TT_DSV41_REQUEST_CUT_WORDS,
              "a request line's forced word follows its two cut words");
inline bool dsv41_request_served(const volatile TtDsv41UserRequest &request, uint32_t position, uint32_t sampling) {
    const volatile uint32_t *words = (const volatile uint32_t *)&request;
    uint32_t kept = 0;
    for (uint32_t i =
             TT_DSV41_REQUEST_SERVED_WORDS + (sampling & TT_DSV41_SAMPLING_FILTERS ? TT_DSV41_REQUEST_CUT_WORDS : 0u);
         i < TT_DSV41_REQUEST_EDITS_WORD; ++i) {
        kept |= (i == TT_DSV41_REQUEST_FORCED_WORD || i == TT_DSV41_REQUEST_ACCEPT_WORD) ? 0u : words[i];
    }
    const uint32_t state = request.state, limit = request.limit, forced = request.forced;
    const bool runs = int32_t(limit - position) > 0 && (forced == 0u || int32_t(limit - forced) > 0);
    return kept == 0u && dsv41_accept_milli_valid(request.penalty[0], TT_DSV41_COMMIT_TOKENS) &&
           dsv41_request_edits_served(request, sampling) && state < TT_DSV41_FINISH_REASONS && (state != 0u || runs);
}
// The finish reason of a running user's accepted row whose token is `token`, the token of `position`; 0 where the
// user runs on. A row that is both a stop token and the limit's is a stop. A token the request forces ends no turn.
inline uint32_t dsv41_request_finish(const volatile TtDsv41UserRequest &request, uint32_t token, uint32_t position) {
    if (dsv41_forced_at(request.forced, position)) {
        return 0u;
    }
    for (uint32_t s = 0; s < TT_DSV41_REQUEST_STOPS; ++s) {
        if (request.stop[s] == token) {
            return TT_DSV41_FINISH_STOP;
        }
    }
    return position == request.limit ? TT_DSV41_FINISH_LIMIT : 0u;
}
// A request line's digest, FNV-1a's step a word over its 16 words and then its user's line's sampling words
// (TtDsv41UserLine's temperature, its seed's low word, its high word), which a request sets with it: what an owner
// puts in its place's record of the user's first row in the head's exchange (TT_DSV41_HEAD_RECORD_REQUEST), so every
// owner of the block sees that the 8 chips hold one line and one sampling before any of them commits on it. Two that
// differ in one word never share a digest; two that differ in more share one once in 2^32: a check of the host's
// writes, not a proof.
#define TT_DSV41_REQUEST_DIGEST_WORDS (TT_DSV41_REQUEST_WORDS + 3u)
inline uint32_t dsv41_request_digest_word(uint32_t digest, uint32_t word) {
    return (digest ^ word) * 0x01000193u;
}
inline uint32_t dsv41_request_digest(const volatile TtDsv41UserRequest &request, uint32_t temperature, uint64_t seed) {
    const volatile uint32_t *words = (const volatile uint32_t *)&request;
    uint32_t digest = 0x811C9DC5u;
    for (uint32_t i = 0; i < TT_DSV41_REQUEST_WORDS; ++i) {
        digest = dsv41_request_digest_word(digest, words[i]);
    }
    digest = dsv41_request_digest_word(digest, temperature);
    digest = dsv41_request_digest_word(digest, uint32_t(seed));
    return dsv41_request_digest_word(digest, uint32_t(seed >> 32));
}
// What a column owner found (TT_EP32_ERROR_REQUEST), in the 16 B after its result (TT_DSV41_LOOP_OVER_ADDR's, another
// error's): its user (of its own) whose digest (its request line's and its line's temperature and seed's) at place
// `place` of the block is not its own place's.
struct TtDsv41RequestOver {
    uint32_t user;
    uint32_t place;
    uint32_t own;
    uint32_t other;
};
static_assert(sizeof(TtDsv41RequestOver) == TT_EP32_ENDS_ADDR - TT_DSV41_LOOP_OVER_ADDR);
// The commit line lies past an owner's test rounds' region (TT_DSV41_OWNER_FILTER_END, asserted there), the last of
// the areas under the drafter's limit: a record of TT_DSV41_COMMIT_TOKENS tokens a user does not fit where the
// line was, between the head's lines and the rings.
#define TT_DSV41_OWNER_COMMIT_ADDR 0x176080u
constexpr uint32_t dsv41_owner_commit(uint32_t user) {
    return TT_DSV41_OWNER_COMMIT_ADDR + user * uint32_t(sizeof(TtDsv41Commit));
}
#define TT_DSV41_OWNER_COMMIT_END dsv41_owner_commit(TT_DSV41_COLUMN_ROWS / TT_DSV41_MIN_USER_ROWS)
// The users' rings stand where they were, behind the head's lines and 32 B a user that hold nothing now.
#define TT_DSV41_OWNER_RINGS_ADDR (TT_DSV41_OWNER_HEAD_END + TT_DSV41_COLUMN_ROWS / TT_DSV41_MIN_USER_ROWS * 32u)
constexpr uint32_t dsv41_owner_ring(uint32_t user, uint32_t position) {
    return TT_DSV41_OWNER_RINGS_ADDR + (user * TT_DSV41_RING_TOKENS + position % TT_DSV41_RING_TOKENS) * 4u;
}
#define TT_DSV41_OWNER_RINGS_END dsv41_owner_ring(TT_DSV41_COLUMN_ROWS / TT_DSV41_MIN_USER_ROWS, 0u)
static_assert(sizeof(TtDsv41Commit) == 40u && TT_DSV41_MAX_USER_ROWS <= TT_DSV41_COMMIT_TOKENS &&
                  TT_DSV41_COLUMN_ROWS % TT_DSV41_MIN_USER_ROWS == 0u && TT_DSV41_OWNER_COMMIT_ADDR % 64u == 0u &&
                  TT_DSV41_OWNER_COMMIT_ADDR >= TT_DSV41_OWNER_HEAD_END &&
                  TT_DSV41_OWNER_COMMIT_ADDR >= dsv41_engram_park_done(TT_DSV41_ENGRAM_MODULES, 0u) &&
                  TT_DSV41_OWNER_HEAD_STAMPS + 5u <= 16u && TT_DSV41_OWNER_RINGS_ADDR == 0x13F100u &&
                  TT_DSV41_MAX_USER_ROWS < TT_DSV41_RING_TOKENS && TT_DSV41_OWNER_RINGS_END <= TT_EP32_OUTPUT_END,
              "the commit line and the rings on an owner above the head's lines and Engram's region, within its "
              "output area");
// The drafter's means on a column owner (TT_DSV41_STEP_RINGS), after the rings: its column
// rows' means of a stage as the summers send them, BFP8 slices in groups (dsv41_owner_group's layout) and then their
// flags (as dsv41_owner_attn_flag's: the layer after the stage's pass, then whatever x_attn's flag held). One area for
// the three stages, a stage's over the one before's. The drafter's owner L1 stays below TT_DSV41_OWNER_DRAFT_END, which
// leaves the output area's end to others.
#define TT_DSV41_OWNER_MEANS_GROUPS_ADDR TT_DSV41_OWNER_RINGS_END
constexpr uint32_t dsv41_owner_means_group(uint32_t group) {
    return TT_DSV41_OWNER_MEANS_GROUPS_ADDR + group * TT_DSV41_GROUP_SLICE_BYTES;
}
#define TT_DSV41_OWNER_MEANS_FLAGS_ADDR dsv41_owner_means_group(TT_DSV41_COLUMN_GROUPS)
constexpr uint32_t dsv41_owner_means_flag(uint32_t column_row) {
    return TT_DSV41_OWNER_MEANS_FLAGS_ADDR + column_row * TT_EP32_FLAG_STRIDE;
}
#define TT_DSV41_OWNER_MEANS_END dsv41_owner_means_flag(TT_DSV41_COLUMN_ROWS)
#define TT_DSV41_OWNER_DRAFT_END 0x176980u
static_assert(TT_DSV41_OWNER_MEANS_GROUPS_ADDR % 64u == 0u && TT_DSV41_OWNER_MEANS_GROUPS_ADDR == 0x147100u &&
                  TT_DSV41_OWNER_MEANS_END == 0x15CD00u && TT_DSV41_OWNER_MEANS_END <= TT_DSV41_OWNER_DRAFT_END &&
                  TT_DSV41_OWNER_DRAFT_END <= TT_EP32_OUTPUT_END,
              "the drafter's means on an owner after the rings, below the drafter's limit in its output area");

// The means' gather: a stage's means of a group's rows (Engram's groups, dsv41_engram_block_row) go to every chip
// of the block as x sections of the ring matrix's K, Engram's form: K part q is TT_DSV41_PART_SECTIONS sections of
// TT_DSV41_ENGRAM_ROW_CHUNKS chunks. Column c of place p's slice of stage s is K index dsv41_means_k (it binds the
// weights stream's ring matrix): a part holds TT_DSV41_MEANS_PART_COLUMNS columns of each place, a section two places'
// halves, place p's chunks from dsv41_means_chunk(p) on.
#define TT_DSV41_MEANS_PART_COLUMNS                                                                                    \
    (TT_DSV41_PART_SECTIONS * TT_DSV41_ENGRAM_ROW_CHUNKS * TT_MVMUL_TILE_DIM / TT_DSV41_BLOCK_CHIPS)
#define TT_DSV41_MEANS_PLACE_CHUNKS (TT_DSV41_MEANS_PART_COLUMNS / TT_MVMUL_TILE_DIM)
#define TT_DSV41_MEANS_STAGE_PARTS (TT_DSV41_SLICE / TT_DSV41_MEANS_PART_COLUMNS)
#define TT_DSV41_MEANS_SECTIONS (TT_DSV41_DRAFT_STAGES * TT_DSV41_MEANS_STAGE_PARTS * TT_DSV41_PART_SECTIONS)
constexpr uint32_t dsv41_means_k(uint32_t stage, uint32_t place, uint32_t column) {
    return (stage * TT_DSV41_MEANS_STAGE_PARTS + column / TT_DSV41_MEANS_PART_COLUMNS) * TT_DSV41_BLOCK_CHIPS *
               TT_DSV41_MEANS_PART_COLUMNS +
           place * TT_DSV41_MEANS_PART_COLUMNS + column % TT_DSV41_MEANS_PART_COLUMNS;
}
// The section of place `place`'s columns of its part `part` of stage `stage`, and the place's first chunk there.
constexpr uint32_t dsv41_means_section(uint32_t stage, uint32_t part, uint32_t place) {
    return dsv41_means_k(stage, place, part * TT_DSV41_MEANS_PART_COLUMNS) /
           (TT_DSV41_ENGRAM_ROW_CHUNKS * TT_MVMUL_TILE_DIM);
}
constexpr uint32_t dsv41_means_chunk(uint32_t place) {
    return dsv41_means_k(0u, place, 0u) / TT_MVMUL_TILE_DIM % TT_DSV41_ENGRAM_ROW_CHUNKS;
}
// Which half of its section a place's chunks are.
constexpr uint32_t dsv41_means_half(uint32_t place) {
    return dsv41_means_chunk(place) / TT_DSV41_MEANS_PLACE_CHUNKS;
}
// A place's half of a section of `rows` rows goes as pieces (TT_DSV41_PIECE_ENGRAM_X of module TT_DSV41_MEANS_MODULE,
// TtDsv41EngramHeader: lookup the section, piece half * TT_DSV41_MEANS_MAX_PIECES + i, offset its place in the
// section): piece 0 the half's exponents, the others its datums TT_DSV41_MEANS_PIECE_BYTES at a time. Piece i's bytes,
// where it lies in the half as its server lays it (the exponents, then the datums), and in the section.
#define TT_DSV41_MEANS_MODULE TT_DSV41_ENGRAM_MODULES
#define TT_DSV41_MEANS_PIECE_BYTES 4096u
constexpr uint32_t dsv41_means_half_exponents(uint32_t rows) {
    return TT_DSV41_MEANS_PLACE_CHUNKS * rows;
}
constexpr uint32_t dsv41_means_half_bytes(uint32_t rows) {
    return dsv41_means_half_exponents(rows) * (1u + TT_MVMUL_TILE_DIM);
}
constexpr uint32_t dsv41_means_pieces(uint32_t rows) {
    return 1u + (dsv41_means_half_exponents(rows) * TT_MVMUL_TILE_DIM + TT_DSV41_MEANS_PIECE_BYTES - 1u) /
                    TT_DSV41_MEANS_PIECE_BYTES;
}
#define TT_DSV41_MEANS_MAX_PIECES dsv41_means_pieces(TT_DSV41_SHARED_TILE_ROWS)
constexpr uint32_t dsv41_means_piece_at(uint32_t rows, uint32_t i) {
    return i == 0u ? 0u : dsv41_means_half_exponents(rows) + (i - 1u) * TT_DSV41_MEANS_PIECE_BYTES;
}
constexpr uint32_t dsv41_means_piece_bytes(uint32_t rows, uint32_t i) {
    const uint32_t rest = dsv41_means_half_bytes(rows) - dsv41_means_piece_at(rows, i);
    return i == 0u                             ? dsv41_means_half_exponents(rows)
           : rest < TT_DSV41_MEANS_PIECE_BYTES ? rest
                                               : TT_DSV41_MEANS_PIECE_BYTES;
}
constexpr uint32_t dsv41_means_piece_offset(uint32_t rows, uint32_t half, uint32_t i) {
    const uint32_t exponents = dsv41_means_half_exponents(rows);
    return i == 0u ? half * exponents
                   : 2u * exponents + half * exponents * TT_MVMUL_TILE_DIM + (i - 1u) * TT_DSV41_MEANS_PIECE_BYTES;
}
// Where a chip's DRAM takes the sections: after the expert stage's park, group `group`'s section on channel section %
// TT_BH_DRAM_CHANNELS.
#define TT_DSV41_MEANS_X_CHANNEL_SECTIONS ((TT_DSV41_MEANS_SECTIONS + TT_BH_DRAM_CHANNELS - 1u) / TT_BH_DRAM_CHANNELS)
#define TT_DSV41_MEANS_X_DRAM_ADDR ((TT_DSV41_PARK_DRAM_ADDR + TT_DSV41_PARK_DRAM_BYTES + 63u) & ~63u)
#define TT_DSV41_MEANS_X_DRAM_BYTES                                                                                    \
    (TT_DSV41_ENGRAM_MAX_GROUPS * TT_DSV41_MEANS_X_CHANNEL_SECTIONS * TT_DSV41_ENGRAM_X_SECTION_BYTES)
constexpr uint32_t dsv41_means_x_dram(uint32_t group, uint32_t section) {
    return TT_DSV41_MEANS_X_DRAM_ADDR + (group * TT_DSV41_MEANS_X_CHANNEL_SECTIONS + section / TT_BH_DRAM_CHANNELS) *
                                            TT_DSV41_ENGRAM_X_SECTION_BYTES;
}
static_assert(TT_DSV41_MEANS_PART_COLUMNS == 128u && TT_DSV41_MEANS_SECTIONS == 60u &&
                  dsv41_means_k(1u, 2u, 300u) == 5120u + 2u * 1024u + 2u * 128u + 44u &&
                  dsv41_means_k(TT_DSV41_DRAFT_STAGES - 1u, TT_DSV41_BLOCK_CHIPS - 1u, TT_DSV41_SLICE - 1u) + 1u ==
                      TT_DSV41_DRAFT_STAGES * TT_DSV41_DIM &&
                  dsv41_means_section(2u, 4u, 7u) + 1u == TT_DSV41_MEANS_SECTIONS && dsv41_means_chunk(5u) == 8u,
              "the means' K order: a stage after another, a part a 128-column chunk of all 8 places");
static_assert(TT_DSV41_MEANS_MAX_PIECES == 5u && TT_DSV41_MEANS_PIECE_BYTES <= TT_DSV41_ENGRAM_X_PIECE_BYTES &&
                  TT_DSV41_MEANS_PIECE_BYTES % 64u == 0u &&
                  dsv41_means_half_exponents(TT_DSV41_SHARED_TILE_ROWS) ==
                      dsv41_shared_x_exponent(TT_DSV41_SHARED_MAX_BLOCKS, TT_DSV41_MEANS_PLACE_CHUNKS, 0u) &&
                  dsv41_means_piece_offset(TT_DSV41_SHARED_TILE_ROWS, 0u, 1u) ==
                      dsv41_shared_x_datums(TT_DSV41_ENGRAM_ROW_CHUNKS, TT_DSV41_SHARED_MAX_BLOCKS, 0u, 0u) &&
                  dsv41_means_piece_offset(TT_DSV41_SHARED_TILE_ROWS, 1u, 1u) ==
                      dsv41_shared_x_datums(TT_DSV41_ENGRAM_ROW_CHUNKS, TT_DSV41_SHARED_MAX_BLOCKS,
                                            TT_DSV41_MEANS_PLACE_CHUNKS, 0u) &&
                  dsv41_means_piece_offset(TT_DSV41_SHARED_TILE_ROWS, 1u, TT_DSV41_MEANS_MAX_PIECES - 1u) +
                          dsv41_means_piece_bytes(TT_DSV41_SHARED_TILE_ROWS, TT_DSV41_MEANS_MAX_PIECES - 1u) ==
                      TT_DSV41_ENGRAM_X_SECTION_BYTES &&
                  TT_DSV41_MEANS_X_DRAM_ADDR % 64u == 0u,
              "a place's half of a means' section in pieces, its exponents and its datums where an x section has them");
// Who serves (one rule, dsv41_draft_fw.cpp): a group's rows are served by one owner, which lays its place's half of
// each section and puts it to the block's other chips and its own DRAM. At two halves a block (C1024) a group is an
// owner's column rows and each owner serves its own. At one half (C128, C512) the group is both owners' rows: the
// other owner forwards its groups and flags into the upper half of the landed flags' owner's means, which is free at
// those shapes, and that owner serves the group.
constexpr bool dsv41_means_serves(const Dsv41Shape &s, uint32_t owner) {
    return s.halves == TT_DSV41_CHIP_OWNERS || owner == TT_DSV41_ENGRAM_LANDED;
}
constexpr uint32_t dsv41_means_group(const Dsv41Shape &s, uint32_t owner) {
    return s.halves == TT_DSV41_CHIP_OWNERS ? owner : 0u;
}
// Whether the gather runs a shape: a served group whole MVMUL blocks of rows that is one owner's column rows or both's.
constexpr bool dsv41_means_shape_runs(const Dsv41Shape &s) {
#if TT_DSV41_LOWLAT
    const uint32_t column_rows = dsv41_column_rows(s);
#else
    const uint32_t column_rows = dsv41_owner_column_rows(s.chip_rows);
#endif
    return dsv41_shape_runs(s) && s.half_rows % TT_MVMUL_TILE_DIM == 0u && s.half_rows <= TT_DSV41_COLUMN_ROWS &&
           s.halves * s.half_rows == TT_DSV41_CHIP_OWNERS * column_rows;
}
// The pass whose summers take stage `stage`'s means in a launch of `passes` passes (dsv41_means_stage's inverse).
constexpr uint32_t dsv41_means_pass(uint32_t passes, uint32_t stage) {
    return passes - 1u - TT_DSV41_DRAFT_STAGES + stage;
}
// An owner's stamps of a stage's gather: wall clocks when its rows' flags were all in (a server's: its group's), when
// a forwarder's rows were acknowledged at its server, when a server's last piece was sent and its own chip's DRAM
// written, and on the landed flags' owner when the chip's DRAM held the stage; a server's ticks laying and putting;
// and how far it is (TT_DSV41_MEANS_AT_*, a server's part << 8 below it), for a hang's report.
#define TT_DSV41_MEANS_AT_WAIT 1u
#define TT_DSV41_MEANS_AT_FORWARD 2u
#define TT_DSV41_MEANS_AT_LAY 3u
#define TT_DSV41_MEANS_AT_PUT 4u
#define TT_DSV41_MEANS_AT_SENT 5u
#define TT_DSV41_MEANS_AT_LANDED 6u
struct TtDsv41MeansStamps {
    uint32_t in;
    uint32_t forwarded;
    uint32_t sent;
    uint32_t landed;
    uint32_t laid;
    uint32_t put;
    uint32_t at;
    uint32_t reserved;
};
// An owner's L1 for the gather, after its means: its producer lines, its pieces' tails ([piece][pump]), the stage of
// its own chip's flags, its stamps a stage and its lay (a place's half of a section, dsv41_means_piece_at). Then on
// owner TT_DSV41_ENGRAM_LANDED a piece's flag once the chip's DRAM holds it ([group][section][piece]).
#define TT_DSV41_OWNER_MEANS_LINES_ADDR TT_DSV41_OWNER_MEANS_END
#define TT_DSV41_OWNER_MEANS_TAILS_ADDR (TT_DSV41_OWNER_MEANS_LINES_ADDR + TT_EP32_PUMP_NEXT * 32u)
#define TT_DSV41_OWNER_MEANS_FLAG_STAGE_ADDR                                                                           \
    (TT_DSV41_OWNER_MEANS_TAILS_ADDR + TT_DSV41_MEANS_MAX_PIECES * TT_EP32_PUMP_NEXT * TT_DSV41_PIECE_STAGE_BYTES)
#define TT_DSV41_OWNER_MEANS_STAMPS_ADDR (TT_DSV41_OWNER_MEANS_FLAG_STAGE_ADDR + 128u)
#define TT_DSV41_OWNER_MEANS_LAY_ADDR                                                                                  \
    ((TT_DSV41_OWNER_MEANS_STAMPS_ADDR + TT_DSV41_DRAFT_STAGES * uint32_t(sizeof(TtDsv41MeansStamps)) + 63u) & ~63u)
#define TT_DSV41_OWNER_MEANS_X_FLAGS_ADDR                                                                              \
    (TT_DSV41_OWNER_MEANS_LAY_ADDR + dsv41_means_half_bytes(TT_DSV41_SHARED_TILE_ROWS))
constexpr uint32_t dsv41_owner_means_x_flag(uint32_t group, uint32_t section, uint32_t piece) {
    return TT_DSV41_OWNER_MEANS_X_FLAGS_ADDR +
           ((group * TT_DSV41_MEANS_SECTIONS + section) * 2u * TT_DSV41_MEANS_MAX_PIECES + piece) * TT_EP32_FLAG_STRIDE;
}
#define TT_DSV41_OWNER_MEANS_SERVE_END dsv41_owner_means_x_flag(TT_DSV41_ENGRAM_MAX_GROUPS, 0u, 0u)
static_assert(sizeof(TtDsv41MeansStamps) == 32u && TT_DSV41_MEANS_MAX_PIECES * TT_EP32_FLAG_STRIDE <= 128u &&
                  TT_DSV41_OWNER_MEANS_TAILS_ADDR == 0x15CE00u && TT_DSV41_OWNER_MEANS_FLAG_STAGE_ADDR == 0x15D800u &&
                  TT_DSV41_OWNER_MEANS_LAY_ADDR == 0x15D900u && TT_DSV41_OWNER_MEANS_X_FLAGS_ADDR == 0x161D00u &&
                  TT_DSV41_OWNER_MEANS_SERVE_END == 0x166800u &&
                  TT_DSV41_OWNER_MEANS_SERVE_END <= TT_DSV41_OWNER_DRAFT_END &&
                  dsv41_means_shape_runs(dsv41_max_shape()) && dsv41_means_serves(dsv41_max_shape(), 1u) &&
                  dsv41_max_shape().half_rows == TT_DSV41_COLUMN_ROWS && dsv41_means_shape_runs(dsv41_shape(4u, 4u)) &&
                  !dsv41_means_serves(dsv41_shape(4u, 4u), 1u) && dsv41_means_shape_runs(dsv41_shape(16u, 4u)) &&
                  !dsv41_means_serves(dsv41_shape(16u, 4u), 1u) &&
                  dsv41_shape(16u, 4u).half_rows == TT_DSV41_COLUMN_ROWS,
              "an owner's gather below the drafter's limit; an owner serves its own half at C1024, owner 0 both "
              "owners' rows at C128 and C512, within its means' area");

// A looped launch's positions out on a column owner (owner_positions_out): the schedule's
// DRAM address (TtDsv41MoeJob's rope_addr), the host's word, with the ticks at which the last step's write began and
// was acknowledged after it, and a line on the stage of the block's users' positions, the owner's users at their place
// in the block's array, so the stage and the schedule's words agree mod 64. Between the gather's area and the
// drafter's lines (TT_DSV41_OWNER_DRAFT_LINES_ADDR, at TT_DSV41_OWNER_LOOP_END). A launch with the rings holds the
// host's word too: the ring rows' writer reads the schedule's plain tiles' line by it.
#define TT_DSV41_OWNER_LOOP_ADDR 0x166800u
#define TT_DSV41_OWNER_SCHEDULE_ADDR TT_DSV41_OWNER_LOOP_ADDR
#define TT_DSV41_OWNER_POSITIONS_ADDR (TT_DSV41_OWNER_SCHEDULE_ADDR + 64u)
#define TT_DSV41_OWNER_LOOP_END (TT_DSV41_OWNER_POSITIONS_ADDR + TT_DSV41_USERS_STAGE_BYTES)
static_assert(TT_DSV41_OWNER_MEANS_SERVE_END <= TT_DSV41_OWNER_LOOP_ADDR && TT_DSV41_OWNER_LOOP_ADDR % 64u == 0u &&
                  TT_DSV41_ROPE_USERS_AT % 64u == 0u && TT_DSV41_OWNER_LOOP_END == 0x166940u &&
                  TT_DSV41_OWNER_LOOP_END <= TT_DSV41_OWNER_DRAFT_END,
              "a looped launch's positions on an owner above the gather's area, up to the drafter's lines");

// The ring rows' kv: the stages' ring matrices on the wkv role, as its module TT_DSV41_MEANS_MODULE after
// Engram's. A stage's 64 kv columns of the place are a column job over the means' K (dsv41_means_k), K part k the
// sections TT_DSV41_PART_SECTIONS k on of dsv41_means_x_dram. The TT_DSV41_RINGS_PARTS parts lie on Engram's teams by a
// second round on the first of side 0: part k on team dsv41_rings_team(k). A team's first TT_DSV41_DRAFT_STAGES part
// members (its side's runs 0 on) take a stage's job each through the team's parts in turn, a part's groups one after
// another; its other part members take none. Part k hands its words to the same job's part k + 1: inside a side to
// Engram's next, and from a side's last team to the other side's first by the wrap in the line's next
// (TtDsv41WkvLine).
#define TT_DSV41_WKV_MODULES (TT_DSV41_ENGRAM_MODULES + 1u)
#define TT_DSV41_RINGS_PARTS (TT_DSV41_MEANS_SECTIONS / TT_DSV41_PART_SECTIONS)
constexpr uint32_t dsv41_rings_round(uint32_t k) {
    return k / TT_DSV41_CHIP_EXPERTS;
}
constexpr uint32_t dsv41_rings_team(uint32_t k) {
    return k % TT_DSV41_CHIP_EXPERTS % TT_DSV41_WKV_PARTS * TT_DSV41_WKV_SIDES +
           k % TT_DSV41_CHIP_EXPERTS / TT_DSV41_WKV_PARTS;
}
// The K part of team `team` in its round `round`, and the team's rounds.
constexpr uint32_t dsv41_rings_part(uint32_t team, uint32_t round) {
    return round * TT_DSV41_CHIP_EXPERTS + team % TT_DSV41_WKV_SIDES * TT_DSV41_WKV_PARTS + team / TT_DSV41_WKV_SIDES;
}
constexpr uint32_t dsv41_rings_rounds(uint32_t team) {
    return dsv41_rings_part(team, 1u) < TT_DSV41_RINGS_PARTS && dsv41_rings_team(dsv41_rings_part(team, 1u)) == team
               ? 2u
               : 1u;
}
// The pass in whose window the module runs: the one after the last stage's means, the end's. No Engram module's
// (dsv41_wkv_pass): a launch with rings has a stage's pass a stage before it (dsv41_rings_alone), and module m's
// window is at most m passes past the first with an FFN.
constexpr uint32_t dsv41_rings_pass(uint32_t passes) {
    return dsv41_means_pass(passes, TT_DSV41_DRAFT_STAGES - 1u) + 1u;
}
static_assert(TT_DSV41_ENGRAM_MODULES <= TT_DSV41_DRAFT_STAGES,
              "the rings' window after every Engram module's: one wkv module a window");
static_assert(TT_DSV41_RINGS_PARTS == 15u && TT_DSV41_RINGS_PARTS * TT_DSV41_PART_SECTIONS == TT_DSV41_MEANS_SECTIONS &&
                  TT_DSV41_CHIP_EXPERTS < TT_DSV41_RINGS_PARTS && TT_DSV41_RINGS_PARTS <= 2u * TT_DSV41_CHIP_EXPERTS &&
                  dsv41_rings_team(5u) == 10u && dsv41_rings_team(6u) == 1u && dsv41_rings_team(11u) == 11u &&
                  dsv41_rings_team(12u) == 0u && dsv41_rings_team(TT_DSV41_RINGS_PARTS - 1u) == 4u &&
                  dsv41_rings_part(10u, 0u) == 5u && dsv41_rings_part(1u, 0u) == 6u &&
                  dsv41_rings_part(4u, 1u) == 14u && dsv41_rings_rounds(0u) == 2u && dsv41_rings_rounds(4u) == 2u &&
                  dsv41_rings_rounds(6u) == 1u && dsv41_rings_rounds(1u) == 1u &&
                  TT_DSV41_DRAFT_STAGES <= TT_DSV41_PART_TEAM && dsv41_rings_pass(41u) == 40u,
              "the rings' 15 K parts on the 12 teams: side 0's six, side 1's six, then side 0's first three again");
// Its weights in a chip's DRAM after the means' x sections: part j * TT_DSV41_RINGS_PARTS + k, stage j's job's K part k
// (a part as one of Engram's wkv, TT_DSV41_ENGRAM_WKV_PART_BYTES), on channel part % TT_BH_DRAM_CHANNELS. The part past
// the last is no part: it holds the writer's signature.
#define TT_DSV41_RINGS_W_PARTS (TT_DSV41_DRAFT_STAGES * TT_DSV41_RINGS_PARTS)
#define TT_DSV41_RINGS_W_DRAM_ADDR ((TT_DSV41_MEANS_X_DRAM_ADDR + TT_DSV41_MEANS_X_DRAM_BYTES + 63u) & ~63u)
#define TT_DSV41_RINGS_W_DRAM_BYTES                                                                                    \
    ((TT_DSV41_RINGS_W_PARTS + TT_BH_DRAM_CHANNELS - 1u) / TT_BH_DRAM_CHANNELS * TT_DSV41_ENGRAM_WKV_PART_BYTES)
constexpr uint32_t dsv41_rings_w_dram(uint32_t part) {
    return TT_DSV41_RINGS_W_DRAM_ADDR + part / TT_BH_DRAM_CHANNELS * TT_DSV41_ENGRAM_WKV_PART_BYTES;
}
// Its park after them: a stage's kv columns of a group's rows as the chain's last part leaves them, [row][64] BF16 at
// Engram's row pitch, stage s on channel s.
#define TT_DSV41_RINGS_PARK_DRAM_ADDR (TT_DSV41_RINGS_W_DRAM_ADDR + TT_DSV41_RINGS_W_DRAM_BYTES)
#define TT_DSV41_RINGS_PARK_DRAM_BYTES (TT_DSV41_ENGRAM_MAX_GROUPS * TT_DSV41_ENGRAM_PARK_JOB_BYTES)
constexpr uint32_t dsv41_rings_park(uint32_t group) {
    return TT_DSV41_RINGS_PARK_DRAM_ADDR + group * TT_DSV41_ENGRAM_PARK_JOB_BYTES;
}
static_assert(
    TT_DSV41_RINGS_W_PARTS % TT_BH_DRAM_CHANNELS != 0u && TT_DSV41_DRAFT_STAGES <= TT_BH_DRAM_CHANNELS &&
        TT_DSV41_RINGS_W_DRAM_ADDR % 64u == 0u && TT_DSV41_RINGS_PARK_DRAM_ADDR % 64u == 0u &&
        dsv41_rings_w_dram(TT_DSV41_RINGS_W_PARTS) + TT_DSV41_ENGRAM_WKV_PART_BYTES <= TT_DSV41_RINGS_PARK_DRAM_ADDR &&
        TT_DSV41_SHARED_TILES * TT_MVMUL_TILE_DIM * 2u == TT_DSV41_ENGRAM_PARK_ROW_BYTES,
    "the ring matrices' parts round the channels with a part left for the signature, a stage's park a channel");
// The drafter's lines on owner TT_DSV41_ENGRAM_LANDED, a 64 B line each. They follow the step loop's area
// (TT_DSV41_OWNER_LOOP_END), which follows the gather's (TT_DSV41_OWNER_MEANS_SERVE_END). The landed line: the nonce
// of the last stage whose x sections the chip's DRAM holds whole, stored by the owner once it has seen every piece's
// flag; the stages land in order, and a wkv caster reads the line for the last's. Then the parked counts, a group's
// stages' kv in the park, each counted by its chain's last part and zeroed by the host at a launch's load: other
// tiles' atomics, off the line the owner's core stores to.
#define TT_DSV41_OWNER_DRAFT_LINES_ADDR TT_DSV41_OWNER_LOOP_END
#define TT_DSV41_OWNER_MEANS_LANDED_ADDR TT_DSV41_OWNER_DRAFT_LINES_ADDR
constexpr uint32_t dsv41_owner_rings_parked(uint32_t group) {
    return TT_DSV41_OWNER_MEANS_LANDED_ADDR + 64u + group * TT_EP32_FLAG_STRIDE;
}
#define TT_DSV41_OWNER_DRAFT_LINES_END (dsv41_owner_rings_parked(0u) + 64u)
static_assert(TT_DSV41_OWNER_LOOP_END <= TT_DSV41_OWNER_DRAFT_LINES_ADDR &&
                  TT_DSV41_OWNER_DRAFT_LINES_ADDR % 64u == 0u &&
                  dsv41_owner_rings_parked(TT_DSV41_ENGRAM_MAX_GROUPS) <= TT_DSV41_OWNER_DRAFT_LINES_END &&
                  TT_DSV41_OWNER_DRAFT_LINES_END <= TT_DSV41_OWNER_DRAFT_END,
              "the drafter's landed line and parked counts past the gather's area, below the drafter's limit");
// The ring rows' kv at home: once a group's stages are parked, the landed flags' owner sends each chip of its
// block that chip's rows of its place's park, a group and stage a piece (TT_DSV41_PIECE_ENGRAM_X of module
// TT_DSV41_RING_ROWS_MODULE, in the x pieces' numbers after the means'; TtDsv41EngramHeader: lookup the sender's place
// in its block, piece the stage, offset 0, under the layer after the launch's last pass). A group is a wave
// (dsv41_rings_home_shape_runs), so a chip's rows of a group are its cell's, consecutive in the park. A home chip
// holds them in its DRAM after the park, a launch's scratch: place p's on channel p, a (group, stage) a slot of a
// cell's rows at most, [row][64] BF16.
#define TT_DSV41_RING_ROWS_MODULE (TT_DSV41_MEANS_MODULE + 1u)
#define TT_DSV41_RINGS_HOME_SLOT_BYTES (TT_DSV41_WAVE_ROWS * TT_DSV41_ENGRAM_PARK_ROW_BYTES)
#define TT_DSV41_RINGS_HOME_DRAM_ADDR (TT_DSV41_RINGS_PARK_DRAM_ADDR + TT_DSV41_RINGS_PARK_DRAM_BYTES)
#define TT_DSV41_RINGS_HOME_DRAM_BYTES                                                                                 \
    (TT_DSV41_ENGRAM_MAX_GROUPS * TT_DSV41_DRAFT_STAGES * TT_DSV41_RINGS_HOME_SLOT_BYTES)
constexpr uint32_t dsv41_rings_home_dram(uint32_t group, uint32_t stage) {
    return TT_DSV41_RINGS_HOME_DRAM_ADDR + (group * TT_DSV41_DRAFT_STAGES + stage) * TT_DSV41_RINGS_HOME_SLOT_BYTES;
}
constexpr bool dsv41_rings_home_shape_runs(const Dsv41Shape &s) {
    return dsv41_means_shape_runs(s) && s.waves == s.halves && s.wave_rows <= TT_DSV41_WAVE_ROWS;
}
constexpr uint32_t dsv41_rings_home_bytes(const Dsv41Shape &s) {
    return s.wave_rows * TT_DSV41_ENGRAM_PARK_ROW_BYTES;
}
#if TT_DSV41_LOWLAT
// The ring rows at home by heads (`heads`; TT_DSV41_OWNER_PICKS_HEADS): every chip of the block holds every block
// user's ring windows, so a sender sends each chip of its block its place's park whole and each chip's writers write
// every block user's rows. A chip's home slots then hold the block's rows, home group g those of column owner g
// (dsv41_column_rows), which that owner's writer writes; a piece is a home group's rows of a stage. Without the heads
// a home group is a group of the lookups and holds the chip's cell's rows.
constexpr uint32_t dsv41_rings_home_groups(const Dsv41Shape &s, bool heads) {
    return heads ? TT_DSV41_CHIP_OWNERS : dsv41_engram_groups(s);
}
constexpr uint32_t dsv41_rings_home_rows(const Dsv41Shape &s, bool heads) {
    return heads ? dsv41_column_rows(s) : s.wave_rows;
}
// Whether the rings by heads run a shape: the block's rows one group of the lookups, whose park a sender splits by
// column owner, an owner's rows a home slot's at most and whole pairs, the block's users a writer's positions'.
constexpr bool dsv41_rings_heads_run(const Dsv41Shape &s) {
    const uint32_t rows = dsv41_column_rows(s);
    return dsv41_rings_home_shape_runs(s) && dsv41_engram_groups(s) == 1u && rows <= TT_DSV41_WAVE_ROWS &&
           rows % (2u * s.user_rows) == 0u && s.block_rows <= TT_DSV41_MAX_CHIP_USERS * s.user_rows;
}
#endif
// The sender's stamps: wall clocks when its first group's stages were parked and when its last piece was sent and its
// own chip's rows acknowledged, its ticks reading the park and putting, and how far it is (TT_DSV41_RING_ROWS_AT_*,
// group << 16 | stage << 8 below it), for a hang's report. Then, on either owner, the wall clock when its BRISC came
// to wait for its TRISC1 at the step's end and the ticks it waited: what the lookups' core's work after the owner's own
// costs the step.
#define TT_DSV41_RING_ROWS_AT_PARKED 1u
#define TT_DSV41_RING_ROWS_AT_READ 2u
#define TT_DSV41_RING_ROWS_AT_PUT 3u
#define TT_DSV41_RING_ROWS_AT_SENT 4u
struct TtDsv41RingRowsStamps {
    uint32_t parked;
    uint32_t sent;
    uint32_t read;
    uint32_t put;
    uint32_t at;
    uint32_t join;
    uint32_t joined;
    uint32_t reserved;
};
// Its L1 on an owner after the drafter's lines: on the landed flags' owner a piece's flag once the chip's DRAM holds
// it ([group][stage][place]) and its pieces' tails ([place][pump]); the stamps on either owner. Its park rows lie in
// the gather's lay, which the gather has left by then.
#define TT_DSV41_OWNER_RING_ROWS_FLAGS_ADDR TT_DSV41_OWNER_DRAFT_LINES_END
constexpr uint32_t dsv41_owner_ring_rows_flag(uint32_t group, uint32_t stage, uint32_t place) {
    return TT_DSV41_OWNER_RING_ROWS_FLAGS_ADDR +
           ((group * TT_DSV41_DRAFT_STAGES + stage) * TT_DSV41_BLOCK_CHIPS + place) * TT_EP32_FLAG_STRIDE;
}
#define TT_DSV41_OWNER_RING_ROWS_TAILS_ADDR dsv41_owner_ring_rows_flag(TT_DSV41_ENGRAM_MAX_GROUPS, 0u, 0u)
#define TT_DSV41_OWNER_RING_ROWS_STAMPS_ADDR                                                                           \
    (TT_DSV41_OWNER_RING_ROWS_TAILS_ADDR + TT_DSV41_BLOCK_CHIPS * TT_EP32_PUMP_NEXT * TT_DSV41_PIECE_STAGE_BYTES)
#define TT_DSV41_OWNER_RING_ROWS_END (TT_DSV41_OWNER_RING_ROWS_STAMPS_ADDR + uint32_t(sizeof(TtDsv41RingRowsStamps)))
static_assert(sizeof(TtDsv41RingRowsStamps) == 32u && TT_DSV41_BLOCK_CHIPS == TT_BH_DRAM_CHANNELS &&
                  TT_DSV41_RINGS_HOME_DRAM_ADDR % 64u == 0u && TT_DSV41_RINGS_HOME_SLOT_BYTES % 64u == 0u &&
                  TT_DSV41_RINGS_HOME_SLOT_BYTES <= TT_DSV41_ENGRAM_X_PIECE_BYTES &&
                  TT_DSV41_ENGRAM_PARK_JOB_BYTES <= dsv41_means_half_bytes(TT_DSV41_SHARED_TILE_ROWS) &&
                  TT_DSV41_ENGRAM_PARK_JOB_BYTES <= TT_NOC_MAX_BULK_BYTES &&
                  dsv41_rings_home_shape_runs(dsv41_max_shape()) && dsv41_rings_home_shape_runs(dsv41_shape(4u, 4u)) &&
                  dsv41_rings_home_shape_runs(dsv41_shape(16u, 4u)) &&
                  dsv41_rings_home_bytes(dsv41_max_shape()) == TT_DSV41_RINGS_HOME_SLOT_BYTES &&
                  TT_DSV41_OWNER_RING_ROWS_FLAGS_ADDR % 64u == 0u && TT_DSV41_OWNER_RING_ROWS_TAILS_ADDR % 64u == 0u &&
                  TT_DSV41_OWNER_RING_ROWS_STAMPS_ADDR % 32u == 0u &&
                  TT_DSV41_OWNER_RING_ROWS_END <= TT_DSV41_OWNER_DRAFT_END,
              "a home chip's rows a piece and a slot, a group's park stage in the gather's lay and in one read, the "
              "sender's flags, tails and stamps below the drafter's limit");
// The ring rows' writer, on an owner's TRISC1, which has the tile's Tensix to
// itself (no other core of an owner issues a Tensix instruction after boot): a user's rows' kv of a stage from the
// chip's home slots (dsv41_rings_home_dram: a row's 64 columns a place, a channel each, BF16) made the window entries
// a main row's are (dsv41_fw.cpp's kv_entry_make: kv_norm by the stage's row of the stages' table,
// dsv41_dram_draft_kv_norm_addr; plain RoPE at the row's position; TT_DSV41_WINDOW_ENTRY_BITS significant bits) and
// written to the user's ring window of the stage (dsv41_ring_window), row j's at slot (position + j) %
// TT_DSV41_WINDOW_SLOTS: their datums, and their exponents in the window's blocks' exponent regions, each read and
// written back whole, so that every other slot keeps its bytes.
// A window's block: TT_DSV41_ATTN_BLOCK_CHUNKS chunks' exponents ([chunk][tile][16]), then their datums.
#define TT_DSV41_WINDOW_BLOCK_BYTES (TT_DSV41_WINDOW_BYTES / TT_DSV41_ATTN_BLOCKS)
#define TT_DSV41_WINDOW_BLOCK_EXPS (TT_DSV41_ATTN_BLOCK_CHUNKS * TT_DSV41_WINDOW_TILES * 16u)
// A user of the writer: its group and its first row in the group's home slots (its chip row in the wave), that row's
// position, and its windows as its rows' entries have them (TtDsv41RowEntry). Its rows are consecutive in the slot
// and in position.
struct TtDsv41RingUser {
    uint32_t group;
    uint32_t row;
    uint32_t position;
    uint32_t window_coord;
    uint32_t window_addr;
    uint32_t layers;
};
// An owner's users at most: its rows at the fewest rows a user.
#define TT_DSV41_RING_WRITE_USERS (TT_DSV41_OWNER_USERS / TT_DSV41_MIN_USER_ROWS)
// The writer's stamps on its owner: the wall clock at its begin and at its end, its ticks reading (the stages'
// norms, a user's RoPE rows, a stage's rows and exponent regions, until they are in), making the entries (the
// Tensix), laying them (their exponents into the regions, their datums by chunk) and writing (to the last
// acknowledgement), and how far it is (TT_DSV41_RING_WRITE_AT_*, user << 16 | stage << 8 below it), for a hang's
// report. In the step, before its begin: the ticks from its owner's TRISC1 coming to it until its users' rows were
// at home (TT_DSV41_RING_WRITE_AT_HOME), its lines' reads among them.
#define TT_DSV41_RING_WRITE_AT_READ 1u
#define TT_DSV41_RING_WRITE_AT_MAKE 2u
#define TT_DSV41_RING_WRITE_AT_WRITE 3u
#define TT_DSV41_RING_WRITE_AT_DONE 4u
#define TT_DSV41_RING_WRITE_AT_HOME 5u
struct TtDsv41RingWriteStamps {
    uint32_t begun;
    uint32_t done;
    uint32_t read;
    uint32_t made;
    uint32_t laid;
    uint32_t written;
    uint32_t at;
    uint32_t waited;
};
// Its L1 on an owner after the sender's, from a line of 64 B and each DRAM read's destination on one: the stages'
// kv_norm rows, a user's rows' RoPE chunks' rows ([row][chunk][16] FP32), a stage's rows' kv ([row][place][64] BF16:
// a row a block of TT_DSV41_ATTN_CHUNKS rows of 16, as kv_entry_make unpacks it), the window's exponent regions
// ([block]), the sum of squares' packed quad, the rows' entries, their datums by chunk ([chunk][row][16]: a run's
// rows of a chunk one write) and the stamps.
#define TT_DSV41_OWNER_RING_WRITE_ADDR ((TT_DSV41_OWNER_RING_ROWS_END + 63u) & ~63u)
#define TT_DSV41_RING_WRITE_ROPE_BYTES (TT_DSV41_MERGE_ROPE_CHUNKS * TT_MVMUL_TILE_DIM * 4u)
#define TT_DSV41_RING_WRITE_KV_BYTES (TT_DSV41_BLOCK_CHIPS * TT_DSV41_ENGRAM_PARK_ROW_BYTES)
constexpr uint32_t dsv41_owner_ring_write_norm(uint32_t stage) {
    return TT_DSV41_OWNER_RING_WRITE_ADDR + stage * TT_DSV41_KV_NORM_LAYER_BYTES;
}
constexpr uint32_t dsv41_owner_ring_write_rope(uint32_t row) {
    return dsv41_owner_ring_write_norm(TT_DSV41_DRAFT_STAGES) + row * TT_DSV41_RING_WRITE_ROPE_BYTES;
}
constexpr uint32_t dsv41_owner_ring_write_kv(uint32_t row) {
    return dsv41_owner_ring_write_rope(TT_DSV41_STEP_USER_ROWS) + row * TT_DSV41_RING_WRITE_KV_BYTES;
}
constexpr uint32_t dsv41_owner_ring_write_exps(uint32_t block) {
    return dsv41_owner_ring_write_kv(TT_DSV41_STEP_USER_ROWS) + block * TT_DSV41_WINDOW_BLOCK_EXPS;
}
#define TT_DSV41_OWNER_RING_WRITE_TOTAL_ADDR dsv41_owner_ring_write_exps(TT_DSV41_ATTN_BLOCKS)
constexpr uint32_t dsv41_owner_ring_write_entry(uint32_t row) {
    return TT_DSV41_OWNER_RING_WRITE_TOTAL_ADDR + 4u * TT_MVMUL_TILE_DIM * 4u + row * TT_DSV41_WINDOW_ENTRY_BYTES;
}
constexpr uint32_t dsv41_owner_ring_write_datums(uint32_t chunk, uint32_t row) {
    return dsv41_owner_ring_write_entry(TT_DSV41_STEP_USER_ROWS) + (chunk * TT_DSV41_STEP_USER_ROWS + row) * 16u;
}
#define TT_DSV41_OWNER_RING_WRITE_STAMPS_ADDR dsv41_owner_ring_write_datums(TT_DSV41_ATTN_CHUNKS, 0u)
#define TT_DSV41_OWNER_RING_WRITE_END (TT_DSV41_OWNER_RING_WRITE_STAMPS_ADDR + uint32_t(sizeof(TtDsv41RingWriteStamps)))
static_assert(sizeof(TtDsv41RingWriteStamps) == 32u && TT_DSV41_WINDOW_BLOCK_BYTES % 64u == 0u &&
                  TT_DSV41_WINDOW_BLOCK_EXPS % 64u == 0u &&
                  dsv41_window_exp_at(TT_DSV41_ATTN_BLOCK_CHUNKS, 0u) == TT_DSV41_WINDOW_BLOCK_BYTES &&
                  dsv41_window_exp_at(TT_DSV41_ATTN_BLOCK_CHUNKS - 1u, TT_DSV41_WINDOW_SLOTS - 1u) + 1u ==
                      TT_DSV41_WINDOW_BLOCK_EXPS &&
                  dsv41_window_datums_at(0u, 0u) == TT_DSV41_WINDOW_BLOCK_EXPS &&
                  TT_DSV41_RING_WRITE_KV_BYTES == TT_DSV41_HEAD_DIM * 2u &&
                  TT_DSV41_ENGRAM_PARK_ROW_BYTES % 64u == 0u && TT_DSV41_KV_NORM_LAYER_BYTES % 64u == 0u &&
                  TT_DSV41_RING_WRITE_ROPE_BYTES == TT_DSV41_SHARED_TILES * 64u &&
                  TT_DSV41_MERGE_ROPE_CHUNKS == TT_DSV41_SHARED_TILES && dsv41_owner_ring_write_exps(0u) % 64u == 0u &&
                  dsv41_owner_ring_write_entry(0u) % 16u == 0u && TT_DSV41_WINDOW_ENTRY_BYTES % 16u == 0u &&
                  TT_DSV41_OWNER_RING_WRITE_STAMPS_ADDR % 32u == 0u && TT_DSV41_OWNER_RING_WRITE_END == 0x16CCA0u &&
                  TT_DSV41_OWNER_RING_WRITE_END <= TT_DSV41_OWNER_DRAFT_END,
              "a window's blocks and their exponent regions whole lines; a row's kv its 8 places' columns, its RoPE "
              "rows a line a table tile; the writer's areas on lines below the drafter's limit");
// The writer in the step (TT_DSV41_STEP_RINGS; dsv41_draft_run), on each owner's TRISC1 after its gather and, on the
// landed flags' owner, the sender: the owner's users (the chip's users whose first row is one of the owner's rows),
// each at the position its line held when the step's lookups read it, its windows from its first row's entry
// (TT_DSV41_ROW_ENTRY_WINDOWS_AT) and the plain table's tiles from the schedule's line (the host's word at
// TT_DSV41_OWNER_SCHEDULE_ADDR), once every piece of the users' groups is at home: the flags
// (dsv41_owner_ring_rows_flag) at the layer after the launch's last pass, read in place on the landed flags' owner and
// pulled from it by NoC reads on the other. A flag past that layer, before the rows are read or once they are, is a
// later step's rows over them: the launch fails (TT_EP32_ERROR_DRAFT_HOME).
// The step's map from an owner's rows to the writer's users, which the pad form's map of block rows replaces: the
// first of owner `owner`'s users (a user's number on its chip, its rows the chip's from that many user_rows) and
// their count.
struct Dsv41OwnerUsers {
    uint32_t first, count;
};
constexpr Dsv41OwnerUsers dsv41_ring_write_users(const Dsv41Shape &s, uint32_t owner) {
    const uint32_t first = (owner * s.owner_rows + s.user_rows - 1u) / s.user_rows;
    return {first, ((owner + 1u) * s.owner_rows + s.user_rows - 1u) / s.user_rows - first};
}
static_assert(dsv41_ring_write_users(dsv41_shape(4u, 4u), 0u).count == 1u &&
                  dsv41_ring_write_users(dsv41_shape(4u, 4u), 1u).count == 0u &&
                  dsv41_ring_write_users(dsv41_shape(16u, 4u), 1u).first == 2u &&
                  dsv41_ring_write_users(dsv41_shape(16u, 4u), 1u).count == 2u &&
                  dsv41_ring_write_users(dsv41_max_shape(), 1u).first == TT_DSV41_RING_WRITE_USERS &&
                  dsv41_ring_write_users(dsv41_max_shape(), 1u).count == TT_DSV41_RING_WRITE_USERS,
              "a chip's one user is its first owner's, an owner's most fill the writer's list");
#if TT_DSV41_LOWLAT
// The writer's users of owner `owner` under the pairs (`pairs`; TT_DSV41_UNROUTED_PAIRS): the pairs whose first user
// is the owner's, both users of each. A pair's users share a ring, which one writer writes a user at a time, and the
// owner of a pair's second user alone writes none of it. Without the pairs the owner's own.
constexpr Dsv41OwnerUsers dsv41_ring_write_stream_users(bool pairs, const Dsv41Shape &s, uint32_t owner) {
    const Dsv41OwnerUsers own = dsv41_ring_write_users(s, owner);
    const uint32_t first = (own.first + 1u) & ~1u, end = (own.first + own.count + 1u) & ~1u;
    return pairs ? Dsv41OwnerUsers{first, end - first} : own;
}
// By heads the writer's users of owner `owner`, on every chip of the block: its column rows' users, by their number in
// the block, whole pairs under the pairs (dsv41_rings_heads_run).
constexpr Dsv41OwnerUsers dsv41_ring_write_heads_users(const Dsv41Shape &s, uint32_t owner) {
    const uint32_t users = dsv41_column_rows(s) / s.user_rows;
    return {owner * users, users};
}
static_assert(dsv41_rings_heads_run(dsv41_launch_shape(8u, 4u, TT_DSV41_BENCH_HALF_HOMES)) &&
                  dsv41_ring_write_heads_users(dsv41_launch_shape(8u, 4u, TT_DSV41_BENCH_HALF_HOMES), 1u).first == 4u &&
                  dsv41_ring_write_heads_users(dsv41_launch_shape(8u, 4u, TT_DSV41_BENCH_HALF_HOMES), 1u).count ==
                      TT_DSV41_RING_WRITE_USERS &&
                  TT_DSV41_CHIP_OWNERS <= TT_DSV41_ENGRAM_MAX_GROUPS,
              "by heads 4 homes' 8 users are 4 an owner's writer, a home group a column owner's rows");
static_assert(dsv41_ring_write_stream_users(true, dsv41_shape(8u, 4u), 0u).first == 0u &&
                  dsv41_ring_write_stream_users(true, dsv41_shape(8u, 4u), 0u).count == 2u &&
                  dsv41_ring_write_stream_users(true, dsv41_shape(8u, 4u), 1u).count == 0u &&
                  dsv41_ring_write_stream_users(true, dsv41_shape(16u, 4u), 1u).first == 2u &&
                  dsv41_ring_write_stream_users(true, dsv41_shape(16u, 4u), 1u).count == 2u &&
                  dsv41_ring_write_stream_users(false, dsv41_shape(8u, 4u), 1u).count == 1u,
              "a chip's one pair is its first owner's writer's, both users; a pair an owner where each holds one");
#endif
// Its L1 in the step after the leaf's areas, each a DRAM read's or a pull's destination: the users' entries' lines,
// the plain tiles' line and a group's pulled flags.
#define TT_DSV41_OWNER_RING_STEP_ADDR ((TT_DSV41_OWNER_RING_WRITE_END + 63u) & ~63u)
constexpr uint32_t dsv41_owner_ring_step_entry(uint32_t user) {
    return TT_DSV41_OWNER_RING_STEP_ADDR + user * 64u;
}
#define TT_DSV41_OWNER_RING_STEP_PLAIN_ADDR dsv41_owner_ring_step_entry(TT_DSV41_RING_WRITE_USERS)
#define TT_DSV41_OWNER_RING_STEP_FLAGS_ADDR (TT_DSV41_OWNER_RING_STEP_PLAIN_ADDR + 64u)
#define TT_DSV41_RING_HOME_FLAGS (TT_DSV41_DRAFT_STAGES * TT_DSV41_BLOCK_CHIPS)
#define TT_DSV41_OWNER_RING_STEP_END                                                                                   \
    (TT_DSV41_OWNER_RING_STEP_FLAGS_ADDR + TT_DSV41_RING_HOME_FLAGS * TT_EP32_FLAG_STRIDE)
static_assert(TT_DSV41_STEP_USER_ROWS == TT_DSV41_MIN_USER_ROWS && TT_DSV41_ROW_ENTRY_BYTES % 64u == 0u &&
                  TT_DSV41_ROWS_DRAM_ADDR % 64u == 0u && TT_DSV41_ROPE_PLAIN_AT % 64u == 0u &&
                  dsv41_owner_ring_rows_flag(0u, TT_DSV41_DRAFT_STAGES, 0u) ==
                      dsv41_owner_ring_rows_flag(0u, 0u, 0u) + TT_DSV41_RING_HOME_FLAGS * TT_EP32_FLAG_STRIDE &&
                  TT_DSV41_OWNER_RING_STEP_FLAGS_ADDR % 64u == 0u && TT_DSV41_OWNER_RING_STEP_END == 0x16CF80u &&
                  TT_DSV41_OWNER_RING_STEP_END <= TT_DSV41_OWNER_DRAFT_END,
              "an owner's users of the step's rows fill the writer's list; its lines 64 B reads from DRAM; a group's "
              "home flags one run, pulled whole; the step's areas below the drafter's limit");
// A column owner's users' request lines (TtDsv41UserRequest), user u's at u as its line is among the user lines:
// past the ring writer's step areas, below the drafter's limit.
#define TT_DSV41_OWNER_REQUESTS_ADDR TT_DSV41_OWNER_RING_STEP_END
constexpr uint32_t dsv41_owner_request(uint32_t user) {
    return TT_DSV41_OWNER_REQUESTS_ADDR + user * uint32_t(sizeof(TtDsv41UserRequest));
}
#define TT_DSV41_OWNER_REQUESTS_END dsv41_owner_request(TT_DSV41_COLUMN_ROWS / TT_DSV41_MIN_USER_ROWS)
static_assert(TT_DSV41_OWNER_REQUESTS_ADDR >= TT_DSV41_OWNER_RING_STEP_END &&
                  TT_DSV41_OWNER_REQUESTS_ADDR % 64u == 0u && TT_DSV41_OWNER_REQUESTS_END == 0x16D780u &&
                  TT_DSV41_OWNER_REQUESTS_END <= TT_DSV41_OWNER_DRAFT_END,
              "an owner's users' request lines past the ring writer's step areas, below the drafter's limit");
// The step edge: what orders a looped launch's step after the one before on the
// device, in front of the users' lines' step words, which a step's start waits on. A looping worker (a member or an
// owner, each a tile that runs the launch's steps: dsv41_steps) at its step's end stores the next step's nonce in its
// slot of its chip's line on owner 0. Owner 0, its line whole (the host-laid target's slots at that nonce), sets its
// own chip's flag at the chip's two owners and sends one EDGE piece (TT_DSV41_PIECE_EDGE) to the mask's other chips,
// where a hub's lander sets the sender's flag at its chip's two owners. An owner whose flags of the mask's chips all
// hold that nonce stores its lines' step words (dsv41_owner_lines_next, their only writer): no step starts anywhere
// before every looping worker of the launch has ended the step before. The edge is the same under the bench's pause
// (TtDsv41Loop's go), which stands behind it at each looping tile's next step's top.
//
// On an owner past its users' request lines, the same on every image: a flag a chip, the edge's line, and on owner 0
// a slot a worker (TtDsv41EdgeMark each). The 0x240 B after them are the prefill image's owner's (its hook's read
// stages, named in its own map). Of other tiles' defines whose areas hold these addresses none is a column owner's: a
// router tile's (TT_DSV41_ROUTER_Q_A_ADDR, 0x168840 to 0x173240), a member's high ring (TT_DSV41_MOE_HIGH_RING_ADDR to
// TT_EP32_OUTPUT_END) and a prefill unit member's cache (TT_DSV41_PF_CACHE_ADDR on): a launch's mask holds no chip
// whose owners' tiles run another job, which its host checks before it writes anything (lay_dsv41_edge).
struct TtDsv41EdgeMark {
    uint32_t nonce; // The next step's.
    uint32_t clock; // The writer's wall clock: a worker's at its step's end, a lander's at the EDGE's landing.
    uint32_t armed; // In a chip's flag on decode's images: the latch's epoch its owner 0 sent (the step-edge latch).
    uint32_t zero;
};
// The edge's line. Its first 16 B are the host's, laid once at a launch's begin and never while the launch runs:
// the launch's nonce, the launch's looping chips by bit and the chip's looping workers, the slots owner 0 waits for.
// After them the owner's own: the next step's nonce once an owner 0's line was whole for it, the wall clocks of its
// last edge (the EDGE's send on owner 0, its last flag, its step words' store), the edges it has closed with their
// two spans' cycles in sum and at most (the send to the last flag on owner 0; the last flag to the store, the owner's
// hook's time, dsv41_owner_lines_next), and what TT_EP32_ERROR_EDGE found: the flag's address, its nonce and the
// next step's.
struct TtDsv41EdgeLine {
    uint32_t nonce;
    uint32_t mask;
    uint32_t target;
    uint32_t zero;
    uint32_t whole;
    uint32_t sent;
    uint32_t flagged;
    uint32_t stored;
    uint32_t edges;
    uint32_t flag_cycles;
    uint32_t store_cycles;
    uint32_t flag_most;
    uint32_t store_most;
    uint32_t found_addr;
    uint32_t found_nonce;
    uint32_t found_next;
};
#define TT_DSV41_OWNER_EDGE_FLAGS_ADDR TT_DSV41_OWNER_REQUESTS_END
constexpr uint32_t dsv41_owner_edge_flag(uint32_t chip) {
    return TT_DSV41_OWNER_EDGE_FLAGS_ADDR + chip * TT_EP32_FLAG_STRIDE;
}
#define TT_DSV41_OWNER_EDGE_LINE_ADDR dsv41_owner_edge_flag(TT_EP32_CHIPS)
#define TT_DSV41_OWNER_EDGE_WORKERS_ADDR (TT_DSV41_OWNER_EDGE_LINE_ADDR + uint32_t(sizeof(TtDsv41EdgeLine)))
// A looping worker's slot of its chip's line: a member's by its team and its place in it, the owners' after them. A
// launch's host holds its looping workers' slots distinct before it writes anything.
#define TT_DSV41_EDGE_SLOTS (TT_DSV41_CHIP_EXPERTS * TT_DSV41_MOE_MEMBERS + TT_DSV41_CHIP_OWNERS)
inline uint32_t dsv41_edge_slot(const volatile TtDsv41MoeJob &job) {
    return job.team * TT_DSV41_MOE_MEMBERS + job.member;
}
inline uint32_t dsv41_edge_slot(const volatile TtDsv41OwnerJob &job) {
    return TT_DSV41_CHIP_EXPERTS * TT_DSV41_MOE_MEMBERS + job.owner % TT_DSV41_CHIP_OWNERS;
}
constexpr uint32_t dsv41_owner_edge_worker(uint32_t slot) {
    return TT_DSV41_OWNER_EDGE_WORKERS_ADDR + slot * TT_EP32_FLAG_STRIDE;
}
#define TT_DSV41_OWNER_EDGE_END ((dsv41_owner_edge_worker(TT_DSV41_EDGE_SLOTS) + 63u) & ~63u)
// A worker's stage of its slot's 16 B on its own tile: the line a gpt-oss layer's worker reads another's loaded words
// through (TtEp32Pull), in every role's result page whatever the image's map. A step's tile's program is one job
// with no pull and no landed wait, which its loader holds (load_ep32_program_on), so nothing else writes it there.
#define TT_DSV41_EDGE_STAGE_ADDR TT_EP32_PULL_SCRATCH_ADDR
static_assert(sizeof(TtDsv41EdgeMark) == TT_EP32_FLAG_STRIDE && sizeof(TtDsv41EdgeLine) == 64u &&
                  TT_DSV41_OWNER_EDGE_FLAGS_ADDR == 0x16D780u && TT_DSV41_OWNER_EDGE_FLAGS_ADDR % 64u == 0u &&
                  TT_DSV41_OWNER_EDGE_FLAGS_ADDR >= TT_DSV41_OWNER_REQUESTS_END &&
                  TT_DSV41_OWNER_EDGE_LINE_ADDR == 0x16D980u && TT_DSV41_OWNER_EDGE_WORKERS_ADDR == 0x16D9C0u &&
                  dsv41_owner_edge_worker(TT_DSV41_EDGE_SLOTS) == 0x16E5E0u && TT_DSV41_OWNER_EDGE_END == 0x16E600u &&
                  TT_DSV41_OWNER_EDGE_END + 64u <= TT_DSV41_OWNER_DRAFT_END && TT_EP32_CHIPS <= 32u &&
                  TT_DSV41_EDGE_STAGE_ADDR % TT_EP32_FLAG_STRIDE == 0u &&
                  TT_DSV41_EDGE_STAGE_ADDR >= TT_EP32_LOADED_ADDR + (1u + TT_EP32_PROGRAM_JOBS) * 4u &&
                  TT_DSV41_EDGE_STAGE_ADDR + sizeof(TtDsv41EdgeMark) <= TT_EP32_MARK_ADDR,
              "the edge's flags, line and workers' slots on an owner past its request lines, with the 64 B after "
              "them below the drafter's limit; a worker's stage whole in its result page under the mark");
// The step-edge latch (decode's images): what a host asks of a slot while a looped launch runs is taken by the
// device at an edge, alike on the user's block's 8 chips. The host stages a record on each of the 8 column owners
// that hold the user's lines, reads them back, and only then writes one arm word, an epoch, on the launch's first
// chip's owner 0 (kind 0's store's edge_latch[0], TT_DSV41_LATCH_ARM_ADDR). That owner reads the word once an edge and
// sends it in its EDGE piece's header (the `user` word), so every owner holds one value in that chip's flag
// (TtDsv41EdgeMark's armed) before its hook: no two owners can take a record at different edges. An owner's hook
// (dsv41_owner_lines_next), before its lines' step words, takes each record whose epoch is past the one it last took
// and not past the armed one. The first form is a continuation: a user whose turn has ended (its request's state a
// finish reason, the stalled user's form in the accept) gets the record's request line, its state 0, and its line the
// record's temperature and seed; its position, tokens and caches stand. A record the owner cannot take is left
// unapplied and says why in its status: a request the accept would refuse (dsv41_request_served: a running user's
// limit not past its position, a kept word set, a state that is not 0) or a user whose turn has not ended. Nothing
// armed: an owner reads a record's epoch and taken words, writes nothing, and the launch is the one without a latch.
// The device never waits on the host.
// The second form is a seat (TT_DSV41_LATCH_SEAT): a user whose turn has ended gets the record's line, its position,
// its anchor in every row's token and its history, and its turn stays ended. Its members take the position two steps
// on (owner_positions_out), and from then its rows write its caches at that position's slots alone, the ones its first
// verify as a running user writes again: so a host may write another state's caches into the seat beside the launch
// and then stage a continuation. A seat's record of a position the plain table's rows do not hold is unserved.
// A record: the host's words (the epoch written last), then the owner's (the epoch it last took or refused, what it
// did, and the nonce of the step the edge released).
#define TT_DSV41_LATCH_PENDING 0u
#define TT_DSV41_LATCH_APPLIED 1u
// The accept would refuse the record's request line at the user's position, or an owner takes no such form or seat.
#define TT_DSV41_LATCH_UNSERVED 2u
#define TT_DSV41_LATCH_RUNNING 3u // The user's turn has not ended.
#define TT_DSV41_LATCH_CONTINUATION 0u
#define TT_DSV41_LATCH_SEAT 1u
struct TtDsv41LatchRecord {
    uint32_t epoch;
    uint32_t temperature; // FP32 bits.
    uint64_t seed;
    TtDsv41UserRequest request;
    uint32_t form; // TT_DSV41_LATCH_CONTINUATION or TT_DSV41_LATCH_SEAT, whose three words follow.
    uint32_t position;
    uint32_t anchor;
    uint32_t history[TT_DSV41_LINE_HISTORY];
    uint32_t taken;
    uint32_t status;
    uint32_t step;
    uint32_t free[3];
};
// A column owner's users' records, user u's at u as its request line is among the request lines: past the prefill
// image's owner's hook stages (dsv41_prefill_map.h, TT_DSV41_PF_TOKENS_STAGE_END, held where the host lays the
// records), below the drafter's limit.
#define TT_DSV41_OWNER_LATCH_ADDR (TT_DSV41_OWNER_EDGE_END + 0x240u)
constexpr uint32_t dsv41_owner_latch(uint32_t user) {
    return TT_DSV41_OWNER_LATCH_ADDR + user * uint32_t(sizeof(TtDsv41LatchRecord));
}
#define TT_DSV41_OWNER_LATCH_END dsv41_owner_latch(TT_DSV41_COLUMN_ROWS / TT_DSV41_MIN_USER_ROWS)
// The launch's first chip, whose owner 0 samples the arm word, and that word's address on it.
constexpr uint32_t dsv41_latch_chip(uint32_t mask) {
    return uint32_t(__builtin_ctz(mask));
}
#define TT_DSV41_LATCH_ARM_ADDR (TT_DSV41_KIND_STORE_ADDR + uint32_t(__builtin_offsetof(TtDsv41KindStore, edge_latch)))
static_assert(sizeof(TtDsv41LatchRecord) == 128u && __builtin_offsetof(TtDsv41LatchRecord, request) == 16u &&
                  __builtin_offsetof(TtDsv41LatchRecord, taken) == 104u && TT_DSV41_OWNER_LATCH_ADDR == 0x16E840u &&
                  TT_DSV41_OWNER_LATCH_ADDR % 64u == 0u && TT_DSV41_OWNER_LATCH_END == 0x16F840u &&
                  TT_DSV41_OWNER_LATCH_END <= TT_DSV41_OWNER_DRAFT_END &&
                  TT_DSV41_OWNER_LATCH_END - TT_DSV41_OWNER_LATCH_ADDR ==
                      TT_DSV41_OWNER_REQUESTS_END - TT_DSV41_OWNER_REQUESTS_ADDR + TT_DSV41_OWNER_USER_LINES_END -
                          TT_DSV41_OWNER_USER_LINES_ADDR,
              "an owner's users' latch records, 128 B a user of its users at most, past the edge's region and the "
              "prefill owner's stages, below the drafter's limit");
// A column owner's test rounds (TT_DSV41_FILTER_ROUNDS), past the latch records and below the drafter's limit, a
// region no other step or image names. Its line: the round word, the nonce of the last round whose rows its rows'
// line holds, which the chip's last part's holders poll, and 16 B on the chip's flag, that nonce once the chip's
// parts of the round are in. Then its column rows' rounds (TtDsv41FilterRow, the rtau its holder's), the chip's
// part of each column row as the chip's summing member writes it, and each round's part of each column row summed
// over the block's 8 places, kept to the step's end: the rounds after read them, and they are the owner's state.
#define TT_DSV41_OWNER_FILTER_ROUND_ADDR TT_DSV41_OWNER_LATCH_END
#define TT_DSV41_OWNER_FILTER_FLAG_ADDR (TT_DSV41_OWNER_FILTER_ROUND_ADDR + 16u)
#define TT_DSV41_OWNER_FILTER_ROWS_ADDR (TT_DSV41_OWNER_FILTER_ROUND_ADDR + 64u)
#define TT_DSV41_OWNER_FILTER_CHIP_ADDR                                                                                \
    (TT_DSV41_OWNER_FILTER_ROWS_ADDR + TT_DSV41_COLUMN_ROWS * uint32_t(sizeof(TtDsv41FilterRow)))
constexpr uint32_t dsv41_owner_filter_part(uint32_t round, uint32_t column_row) {
    return TT_DSV41_OWNER_FILTER_CHIP_ADDR +
           ((1u + round) * TT_DSV41_COLUMN_ROWS + column_row) * uint32_t(sizeof(TtDsv41FilterPart));
}
#define TT_DSV41_OWNER_FILTER_END dsv41_owner_filter_part(TT_DSV41_FILTER_ROUNDS, 0u)
// A place's part of a row in its record of a test round's exchange, past the record's words of the head's own.
#define TT_DSV41_HEAD_RECORD_PART 16u
static_assert(TT_DSV41_OWNER_FILTER_ROUND_ADDR >= TT_DSV41_OWNER_LATCH_END &&
                  TT_DSV41_OWNER_FILTER_ROUND_ADDR % 64u == 0u && TT_DSV41_OWNER_FILTER_END == 0x176080u &&
                  TT_DSV41_OWNER_FILTER_END <= TT_DSV41_OWNER_COMMIT_ADDR &&
                  TT_DSV41_OWNER_COMMIT_END <= TT_DSV41_OWNER_DRAFT_END &&
                  TT_DSV41_HEAD_RECORD_PART == TT_DSV41_HEAD_RECORD_REQUEST + 4u &&
                  TT_DSV41_HEAD_RECORD_PART + sizeof(TtDsv41FilterPart) <= TT_DSV41_HC_PARTIAL_FLAG,
              "an owner's test rounds' region between its latch records and the drafter's limit, a place's part in "
              "its record under the record's flag");
// Whether a verify step of `passes` passes keeps its test rounds' nonces among its layers' (dsv41_draft_turns_fit's
// rule for a draft step's turns), and whether an owner's job of `layers` passes and `hc_exchanges` exchanges may
// run them: a round an exchange after the head's. One that may not fails TT_EP32_ERROR_JOB.
constexpr bool dsv41_filter_rounds_fit(uint32_t passes) {
    return dsv41_wave_layers_fit(passes + TT_DSV41_FILTER_ROUNDS);
}
constexpr bool dsv41_owner_rounds_run(uint32_t step_ends, uint32_t layers, uint32_t hc_exchanges) {
    return (step_ends & (TT_DSV41_STEP_DRAFT | TT_DSV41_STEP_HEAD)) == TT_DSV41_STEP_HEAD &&
           hc_exchanges > TT_DSV41_FILTER_ROUNDS && dsv41_filter_rounds_fit(layers);
}
#define TT_EP32_KIND_DSV41_RING_WRITE 69u
// The writer as a leaf, an owner tile's job: its `users` users' rows (user_rows a user: TT_DSV41_STEP_USER_ROWS) of
// every stage, from the home slots, the stages' kv_norm rows, the plain RoPE table's rows (`plain`, as the step's
// schedule names its tiles) and the windows the host left in the chip's DRAM. Its stamps at
// TT_DSV41_OWNER_RING_WRITE_STAMPS_ADDR.
struct TtDsv41RingWriteJob {
    uint32_t nonce;
    uint32_t start;
    uint32_t kind;
    uint32_t users;
    uint32_t user_rows;
    uint32_t reserved[3];
    TtDsv41RopeTiles plain;
    TtDsv41RingUser user[TT_DSV41_RING_WRITE_USERS];
};
static_assert(TT_EP32_JOB_HEADER_OK(TtDsv41RingWriteJob) && sizeof(TtDsv41RingWriteJob) <= TT_EP32_JOB_BYTES);
// A member's head state, in its tables past its bases, which nothing else writes in a launch (the host clears it at a
// head's launch): the parts it has counted (each turn's Markov part of a draft step one more, once it has read its x),
// its holder's step (TT_DSV41_HEAD_HOLDER_*) and 1 once it is in the head; then the parts' flags, one a half's holder.
#define TT_DSV41_HEAD_STATE_ADDR ((TT_DSV41_MOE_BASES_ADDR + uint32_t(sizeof(TtDsv41Bases)) + 31u) & ~31u)
#define TT_DSV41_HEAD_FLAGS_ADDR (TT_DSV41_HEAD_STATE_ADDR + 32u)
constexpr uint32_t dsv41_head_flag(uint32_t part, uint32_t half) {
    return TT_DSV41_HEAD_FLAGS_ADDR + (part * 2u + half) * 16u;
}
#define TT_DSV41_HEAD_HOLDER_NONE 0u
#define TT_DSV41_HEAD_HOLDER_RELAY 1u // Its router tile's relay of the end's x awaited.
#define TT_DSV41_HEAD_HOLDER_COUNT 2u // Its spans pulled; the count of the part its slot holds, or of the members in.
#define TT_DSV41_HEAD_HOLDER_TABLE 3u // The last part's: every router tile's relay awaited, for the row table.
#define TT_DSV41_HEAD_HOLDER_CAST 4u
#define TT_DSV41_HEAD_HOLDER_DONE 5u
// In a draft step's head: its part cast; its own parts' packs and its users' embed rows awaited, then its share of
// its half's Markov x made; the last part's also awaits the count of the part x slot 0 held and the other
// holders' shares, and casts the x.
#define TT_DSV41_HEAD_HOLDER_MARKOV 6u
// Between a draft step's turns: its chip's column owners' turn words awaited, then its half's users' lines
// pulled, their embed rows read and its share of the turn's x made; the last part's as in turn 0.
#define TT_DSV41_HEAD_HOLDER_TURN 7u
// The last part's holder's in a verify step's test rounds (dsv41_head_round_flag): a round's rows awaited at the
// chip's column owners, then cast.
#define TT_DSV41_HEAD_HOLDER_ROUND 8u
// The member's share of the head, after its state's three words: the host writes it at a head's launch.
#define TT_DSV41_HEAD_MEMBER_ADDR (TT_DSV41_HEAD_STATE_ADDR + 12u)
// A member's stamps of the head, in its shared stamps' row of the end's pass (which has no window): when it began,
// when it counted each part, its holder's relay seen, spans pulled, cast begun and cast done, its end, and the last
// part's holder's row table begun. In the row after (a head's launch has fewer passes than
// TT_DSV41_MOE_PROFILE_PASSES): when it saw each part's x in, the cycles it waited for x and for weight sections,
// when its first and its last section had landed, and the sections that had landed when it began. Its end is its
// logits'; its rows' bests' flag follows in the first row. A team's last member's: when its team's flags were all in
// and their lines asked for, when the lines were in, and when the team's line was whole.
#define TT_DSV41_HEAD_STAMP_PARTS 1u
#define TT_DSV41_HEAD_STAMP_HOLDER 9u
#define TT_DSV41_HEAD_STAMP_END 13u
#define TT_DSV41_HEAD_STAMP_TABLE 14u
#define TT_DSV41_HEAD_STAMP_BESTS 15u
#define TT_DSV41_HEAD_STAMP_X 16u
#define TT_DSV41_HEAD_STAMP_X_WAIT 24u
#define TT_DSV41_HEAD_STAMP_W_WAIT 25u
#define TT_DSV41_HEAD_STAMP_W_FIRST 26u
#define TT_DSV41_HEAD_STAMP_W_LAST 27u
#define TT_DSV41_HEAD_STAMP_AHEAD 28u
#define TT_DSV41_HEAD_STAMP_TEAM 29u
// A draft step's head's, in the three rows after, TT_DSV41_HEAD_STAMP_TURN words a turn: when the member had every
// half's Markov flag of the turn and when the part's packs were out, then, of a turn past turn 0 (turn 0's are the
// head's), when its rows' bests were made and when its merges were done (its line's flags cast; a team's last
// member's: the team's line sent); a holder's: when it asked for its users' embed rows, when it began its share of
// the x (turn 0: the rows in and its own parts' packs out), when its share was packed and when it was sent, the last
// part's its casts done; then a team's last member's three clocks of a turn past turn 0, and a holder's, when it
// began to send its share, the last part's its casts: every other holder's share in and, turn 0's, x slot 0's part
// counted.
#define TT_DSV41_HEAD_STAMP_MARKOV 32u
#define TT_DSV41_HEAD_STAMP_MARKOV_HOLDER 36u
#define TT_DSV41_HEAD_STAMP_TURN 12u
#define TT_DSV41_HEAD_STAMP_TURN_TEAM 8u
#define TT_DSV41_HEAD_STAMP_TURN_SHARES 11u
#define TT_DSV41_HEAD_STAMPS (TT_DSV41_HEAD_STAMP_MARKOV + TT_DSV41_MARKOV_TURNS * TT_DSV41_HEAD_STAMP_TURN)
// The profile's rows a head's stamps take past the end's pass's: one, and a draft step's turns' three more.
constexpr uint32_t dsv41_head_stamp_rows(bool draft) {
    return draft ? TT_DSV41_HEAD_STAMPS / (2u * TT_DSV41_MEMBER_JOBS) - 1u : 1u;
}
static_assert(TT_DSV41_HEAD_STAMPS % (2u * TT_DSV41_MEMBER_JOBS) == 0u &&
              TT_DSV41_HEAD_STAMP_MARKOV_HOLDER + 4u == TT_DSV41_HEAD_STAMP_MARKOV + TT_DSV41_HEAD_STAMP_TURN_TEAM &&
              TT_DSV41_HEAD_STAMP_TURN_TEAM + 3u <= TT_DSV41_HEAD_STAMP_TURN_SHARES &&
              TT_DSV41_HEAD_STAMP_TURN_SHARES < TT_DSV41_HEAD_STAMP_TURN);
static_assert(TT_DSV41_HEAD_STAMP_TEAM + 2u < 4u * TT_DSV41_MEMBER_JOBS &&
                  dsv41_head_team_fits(10u, TT_DSV41_MAX_BLOCK_ROWS) && TT_DSV41_HEAD_TEAM_BESTS_ADDR % 64u == 0u &&
                  TT_DSV41_HEAD_USERS_ADDR % 64u == 0u && TT_DSV41_HEAD_USERS_END <= TT_DSV41_MOE_SHARED_HIDDEN_ADDR,
              "the team's flags and line and a holder's users inside a member's L1 that is idle at the head");
static_assert(dsv41_logits_x_part_bytes(TT_DSV41_MAX_BLOCK_ROWS) <= TT_DSV41_MOE_SLOTS * TT_DSV41_SLOT_BYTES &&
                  TT_DSV41_MOE_WINDOW_ADDR + TT_DSV41_HEAD_MAX_TILES * TT_DSV41_MAX_BLOCK_ROWS * 64u <=
                      dsv41_head_x(1u) &&
                  dsv41_head_x(0u) % 16u == 0u && dsv41_head_x(1u) % 64u == 0u &&
                  TT_DSV41_HEAD_SQUARES_ADDR % 64u == 0u &&
                  TT_DSV41_HEAD_TABLE_END <= TT_DSV41_MOE_SHARED_HIDDEN_ADDR &&
                  dsv41_head_flag(TT_DSV41_LOGITS_PARTS, 0u) <= TT_DSV41_MOE_FLAGS_ADDR &&
                  TT_DSV41_HEAD_STAMP_AHEAD < 4u * TT_DSV41_MEMBER_JOBS && sizeof(TtDsv41HeadRow) == 16u &&
                  TT_DSV41_HEAD_LINE_ADDR % 64u == 0u && TT_DSV41_HEAD_STAMP_BESTS < 2u * TT_DSV41_MEMBER_JOBS &&
                  TT_DSV41_HEAD_X_SLOTS <= TT_DSV41_LOGITS_PARTS,
              "the head's x slots, table and state inside a member's L1 that is idle at the head");
// The sampling pass at the largest block of either rows a user: whole windows of any block's rows, a member's tiles
// beside a window's table in a Dst half, and its areas under the hidden, which a kv job's chunks stay in.
static_assert(TT_DSV41_BLOCK_CHIPS * TT_DSV41_MIN_USER_ROWS % TT_DSV41_SAMPLE_WINDOW_ROWS == 0u &&
                  TT_DSV41_BLOCK_CHIPS * TT_DSV41_MAX_USER_ROWS % TT_DSV41_SAMPLE_WINDOW_ROWS == 0u &&
                  TT_DSV41_MAX_BLOCK_ROWS % TT_DSV41_SAMPLE_WINDOW_ROWS == 0u &&
                  TT_DSV41_HEAD_MAX_TILES <= TT_DSV41_SAMPLE_MAX_TILES && TT_DSV41_HEAD_WINDOWS_ADDR % 64u == 0u &&
                  TT_DSV41_HEAD_BESTS_FLAG_ADDR % 64u == 0u && sizeof(TtDsv41Sample) == 8u &&
                  TT_DSV41_HEAD_BESTS_END <= TT_DSV41_MOE_SHARED_HIDDEN_ADDR,
              "the head's sampling windows, lanes and bests inside a member's L1 that is idle at the head");
// The 64-row unit's map has no head: its areas lie under a gatherer's half rows there (dsv41_moe refuses one).
#if !defined(TT_FW_UNIT_ROWS)
static_assert(TT_DSV41_MOE_WKV_LINE_ADDR + sizeof(TtDsv41WkvLine) <= TT_DSV41_HEAD_SQUARES_ADDR,
              "a member's wkv line, which a launch's head must leave, below the head's areas");
#endif
// A verify step's test rounds on a member (TT_DSV41_FILTER_ROUNDS), at the end of x slot 1, which is idle once the
// member's logits are whole: the last part's x is read and no cast of the step follows it (a part of fewer than
// the most rows ends under the region). A member zeroes the flags before
// its rows' bests' line is whole, so none shows a round by what the passes left there. The flags, 16 B each
// ({the round's nonce, the writer's NoC 0 coordinate}): a half's holder's once the half's rows' rounds are in the
// table; a team's member's once its line of the round's parts is whole (cast to its team); a team's once its last
// member's line holds the team's sums (cast to every member). Then the rows' rounds (TtDsv41FilterRow by block
// row, the holders' casts) and the member's line of its rows' parts (TtDsv41FilterPart). A team's last member adds
// its team's lines into its own, pulled in groups through the sampling pass's windows and lanes
// (TT_DSV41_HEAD_TEAM_LINES_ADDR, done with by then); the chip's last team's then adds the other teams' and writes
// each column owner its column rows (TT_DSV41_OWNER_FILTER_CHIP_ADDR) and then the nonce in its flag there.
#define TT_DSV41_HEAD_ROUND_FLAGS_BYTES 512u
#define TT_DSV41_HEAD_ROUND_FLAGS_ADDR                                                                                 \
    (TT_DSV41_MOE_WINDOW_END - TT_DSV41_HEAD_ROUND_FLAGS_BYTES -                                                       \
     TT_DSV41_MAX_BLOCK_ROWS * uint32_t(sizeof(TtDsv41FilterRow) + sizeof(TtDsv41FilterPart)))
constexpr uint32_t dsv41_head_round_flag(uint32_t half) {
    return TT_DSV41_HEAD_ROUND_FLAGS_ADDR + half * TT_EP32_FLAG_STRIDE;
}
constexpr uint32_t dsv41_head_round_member_flag(uint32_t member) {
    return dsv41_head_round_flag(2u) + member * TT_EP32_FLAG_STRIDE;
}
constexpr uint32_t dsv41_head_round_team_flag(uint32_t team) {
    return dsv41_head_round_member_flag(TT_DSV41_MOE_MEMBERS) + team * TT_EP32_FLAG_STRIDE;
}
#define TT_DSV41_HEAD_ROUNDS_ADDR (TT_DSV41_HEAD_ROUND_FLAGS_ADDR + TT_DSV41_HEAD_ROUND_FLAGS_BYTES)
#define TT_DSV41_HEAD_PARTS_ADDR                                                                                       \
    (TT_DSV41_HEAD_ROUNDS_ADDR + TT_DSV41_MAX_BLOCK_ROWS * uint32_t(sizeof(TtDsv41FilterRow)))
#define TT_DSV41_HEAD_PARTS_END                                                                                        \
    (TT_DSV41_HEAD_PARTS_ADDR + TT_DSV41_MAX_BLOCK_ROWS * uint32_t(sizeof(TtDsv41FilterPart)))
// The lines a member's pull of its team's, or of the chip's teams', takes at a time.
constexpr uint32_t dsv41_head_parts_group(uint32_t block_rows) {
    return (TT_DSV41_HEAD_BESTS_ADDR - TT_DSV41_HEAD_TEAM_LINES_ADDR) /
           (block_rows * uint32_t(sizeof(TtDsv41FilterPart)));
}
static_assert(dsv41_head_round_team_flag(TT_DSV41_CHIP_EXPERTS) <= TT_DSV41_HEAD_ROUNDS_ADDR &&
                  TT_DSV41_HEAD_ROUND_FLAGS_ADDR >=
                      TT_DSV41_MOE_WINDOW_ADDR + TT_DSV41_HEAD_MAX_TILES * TT_DSV41_MAX_BLOCK_ROWS * 64u &&
                  TT_DSV41_HEAD_ROUND_FLAGS_ADDR % 64u == 0u && TT_DSV41_HEAD_PARTS_END == TT_DSV41_MOE_WINDOW_END &&
                  TT_DSV41_HEAD_ROUND_FLAGS_ADDR >= dsv41_head_x(1u) &&
                  TT_DSV41_HEAD_MAX_TILES <= TT_DSV41_FILTER_MAX_TILES &&
                  TT_DSV41_FILTER_WINDOWS_BYTES + TT_DSV41_FILTER_LANES_BYTES <=
                      TT_DSV41_HEAD_BESTS_ADDR - TT_DSV41_HEAD_TEAM_LINES_ADDR &&
                  dsv41_head_parts_group(TT_DSV41_MAX_BLOCK_ROWS) != 0u &&
                  TT_DSV41_SHARED_TILE_ROWS * sizeof(TtDsv41FilterRow) <=
                      TT_DSV41_HEAD_USERS_END - TT_DSV41_HEAD_USERS_ADDR,
              "a member's test rounds' flags, rows and parts in x slot 1 past its logits, a test pass's windows and "
              "lanes and a pull's group in the sampling pass's, a holder's half's rounds in its users' stage");

#define TT_EP32_KIND_DSV41_SCAN_PULL 61u
static_assert(TT_EP32_KIND_DSV41_SCAN_PULL == TT_EP32_KIND_DSV41_SAMPLE + 1u);
// A scanner's pull bench (one core): half `half`'s first `users` users of user_rows rows (the image's)
// pulled as a step's scanner pulls its users, from the tiles router_coord (each a place's index q and weights holders,
// dsv41_router_index_q and dsv41_router_index_w, as the host wrote them) through the stage at stage_addr
// (dsv41_scan_stage_bytes) to q_addr + u dsv41_scan_user_bytes. The cycles of the whole job go to cycles_addr.
struct TtDsv41ScanPullJob {
    uint32_t nonce;
    uint32_t start;
    uint32_t kind;
    uint32_t user_rows;
    uint32_t half;
    uint32_t users;
    uint32_t q_addr;
    uint32_t stage_addr;
    uint32_t cycles_addr;
    uint32_t router_coord[TT_DSV41_BLOCK_CHIPS];
};
static_assert(TT_EP32_JOB_HEADER_OK(TtDsv41ScanPullJob));

#define TT_EP32_KIND_DSV41_HEAD_FILL 62u
static_assert(TT_EP32_KIND_DSV41_HEAD_FILL == TT_EP32_KIND_DSV41_SCAN_PULL + 1u);

// A member's share of the head and where it lies in its chip's DRAM (dsv41_dram.h, dsv41_dram_head):
// `tiles` tiles of 16 vocabulary rows from the chip's tile `first`, their weight sections (TtDsv41LogitsJob's, part
// major: section part * banks + bank) dealt over `lanes` lanes. Section s is the s / lanes-th of lane s % lanes, a
// lane's sections back to back from its unit (a tile's part) of its DRAM channel, read through the endpoint of that
// channel the lane names. The host lays a chip's members out and writes each its record: which channels and endpoints
// a member reads through decides the NoC links its stream shares with the others'. No tiles: the member has no share.
struct TtDsv41HeadMember {
    uint8_t tiles;
    uint8_t lanes;
    uint16_t first;
    uint16_t lane[TT_BH_DRAM_CHANNELS]; // dsv41_head_lane
};
constexpr uint16_t dsv41_head_lane(uint32_t unit, uint32_t channel, uint32_t endpoint) {
    return uint16_t(unit | channel << 10 | endpoint << 13);
}
constexpr bool dsv41_head_member_ok(const TtDsv41HeadMember &m) {
    return dsv41_logits_bank_tiles(m.tiles) != 0u && m.tiles <= TT_DSV41_HEAD_MAX_TILES && m.lanes != 0u &&
           m.lanes <= TT_BH_DRAM_CHANNELS && TT_DSV41_LOGITS_PARTS * dsv41_logits_banks(m.tiles) % m.lanes == 0u;
}
static_assert(sizeof(TtDsv41HeadMember) == 20u && TT_BH_DRAM_CHANNELS == 8u && TT_BH_DRAM_ENDPOINTS <= 4u &&
              TT_DSV41_HEAD_MEMBER_ADDR + sizeof(TtDsv41HeadMember) <= TT_DSV41_HEAD_FLAGS_ADDR);

// The synthetic head, the benches' weights: word `word` (little-endian) of the weight section (TtDsv41LogitsJob's
// layout) of part `part` of the bank of `bank_tiles` tiles from the vocabulary's tile `tile`. A weight is a function
// of its vocabulary row and its K, so a section is made without the others. BF16: magnitudes from 2^-7 to 2^-3. BFP8,
// its own values: exponents from 118 to 125, datums any but -0 (as a packer leaves none).
// Some tiles are copies of another (dsv41_head_synthetic_tile), so that greedy rows tie and each merge of the rows'
// bests meets equal values at two tokens. With u a tile's index in its place's share: every fourth tile from 1 of the
// block's last 4 places is the tile 4 places back; every fourth from 2 of a share's second half the tile
// TT_DSV41_HEAD_COPY_TEAMS back, in another team of its chip; and of every fourth from 3 each second run of 4 the tile
// TT_DSV41_HEAD_COPY_MEMBERS back, at another member, of its team unless a team's edge lies between. A copied tile is
// no copy, and a bank's tiles copy from different distances, so no weight section equals another.
#define TT_DSV41_HEAD_PLACE_TILES (TT_DSV41_VOCAB / TT_DSV41_BLOCK_CHIPS / TT_MVMUL_TILE_DIM)
#define TT_DSV41_HEAD_COPY_TEAMS 504u
#define TT_DSV41_HEAD_COPY_MEMBERS 16u
constexpr uint32_t dsv41_head_synthetic_tile(uint32_t tile) {
    const uint32_t place = tile / TT_DSV41_HEAD_PLACE_TILES, u = tile % TT_DSV41_HEAD_PLACE_TILES;
    if (u % 4u == 1u && place >= TT_DSV41_BLOCK_CHIPS / 2u) {
        return tile - TT_DSV41_BLOCK_CHIPS / 2u * TT_DSV41_HEAD_PLACE_TILES;
    }
    if (u % 4u == 2u && u >= TT_DSV41_HEAD_COPY_TEAMS) {
        return tile - TT_DSV41_HEAD_COPY_TEAMS;
    }
    if (u % 4u == 3u && u / 4u % 8u >= 4u) {
        return tile - TT_DSV41_HEAD_COPY_MEMBERS;
    }
    return tile;
}
static_assert(TT_DSV41_HEAD_COPY_TEAMS % 4u == 0u && TT_DSV41_HEAD_PLACE_TILES <= 2u * TT_DSV41_HEAD_COPY_TEAMS + 2u &&
              TT_DSV41_HEAD_COPY_MEMBERS == 16u && TT_DSV41_HEAD_COPY_MEMBERS > TT_DSV41_HEAD_MAX_TILES &&
              dsv41_head_synthetic_tile(5u * TT_DSV41_HEAD_PLACE_TILES + 9u) == TT_DSV41_HEAD_PLACE_TILES + 9u &&
              dsv41_head_synthetic_tile(TT_DSV41_HEAD_PLACE_TILES + 9u) == TT_DSV41_HEAD_PLACE_TILES + 9u &&
              dsv41_head_synthetic_tile(1006u) == 502u && dsv41_head_synthetic_tile(502u) == 502u &&
              dsv41_head_synthetic_tile(19u) == 3u && dsv41_head_synthetic_tile(3u) == 3u &&
              dsv41_head_synthetic_tile(35u) == 35u);
constexpr uint32_t dsv41_head_mix(uint32_t row, uint32_t k, uint32_t salt) {
    uint32_t x = (row * 0x9E3779B1u) ^ (k * 0x85EBCA77u) ^ (salt * 0xC2B2AE3Du);
    x ^= x >> 15;
    x *= 0x2C1B3C6Du;
    x ^= x >> 12;
    x *= 0x297A2D39u;
    return x ^ x >> 15;
}
constexpr uint32_t dsv41_head_synthetic_word(uint32_t format, uint32_t bank_tiles, uint32_t tile, uint32_t part,
                                             uint32_t word) {
    const uint32_t chunk = part * TT_DSV41_LOGITS_PART_CHUNKS;
    if (format == TT_EP32_WEIGHTS_BF16) {
        // [chunk][tile][row][k], a word two k.
        const uint32_t row = dsv41_head_synthetic_tile(tile + word / 128u % bank_tiles) * TT_MVMUL_TILE_DIM +
                             word / 8u % TT_MVMUL_TILE_DIM;
        const uint32_t k = (chunk + word / (128u * bank_tiles)) * 8u + word % 8u;
        return (dsv41_head_mix(row, k, 0u) & 0x81FF81FFu) + 0x3C003C00u;
    }
    // The section's exponents, [chunk][tile][row], a word four rows; then its datums, [chunk][tile][row][k], a word
    // four k.
    const uint32_t exponent_words = TT_DSV41_LOGITS_PART_CHUNKS * bank_tiles * 4u;
    if (word < exponent_words) {
        const uint32_t rows = dsv41_head_synthetic_tile(tile + word / 4u % bank_tiles) * 4u + word % 4u;
        return (dsv41_head_mix(rows, chunk + word / (4u * bank_tiles), 1u) & 0x07070707u) + 0x76767676u;
    }
    const uint32_t w = word - exponent_words;
    const uint32_t row =
        dsv41_head_synthetic_tile(tile + w / 64u % bank_tiles) * TT_MVMUL_TILE_DIM + w / 4u % TT_MVMUL_TILE_DIM;
    const uint32_t x = dsv41_head_mix(row, (chunk + w / (64u * bank_tiles)) * 4u + w % 4u, 2u);
    // Bit 7 of each byte that is 0x80.
    const uint32_t y = x ^ 0x80808080u;
    const uint32_t minus_zero = ~(((y & 0x7F7F7F7Fu) + 0x7F7F7F7Fu) | y | 0x7F7F7F7Fu);
    return x & ~minus_zero;
}

// The head's fill (a worker's BRISC): each weight section of the share `member` of a chip whose tiles
// begin at the vocabulary's tile `tile`, of the synthetic head in `format`, made at stage_addr (a section's bytes) and
// written to its place in the chip's DRAM (dsv41_dram_head_section). The cycles go to cycles_addr.
struct TtDsv41HeadFillJob {
    uint32_t nonce;
    uint32_t start;
    uint32_t kind;
    uint32_t format;
    uint32_t tile;
    TtDsv41HeadMember member;
    uint32_t stage_addr;
    uint32_t cycles_addr;
};
static_assert(TT_EP32_JOB_HEADER_OK(TtDsv41HeadFillJob));

// Kinds 63 to 69 are other jobs' and prefill's, 70 the tile self-test's.
#define TT_EP32_KIND_DSV41_SFPU_GAP 71u

#define TT_DSV41_SFPU_GAP_BODIES 120u
#define TT_DSV41_SFPU_GAP_INIT 8u
#define TT_DSV41_SFPU_GAP_SETUP 6u
#define TT_DSV41_SFPU_GAP_BODY 12u
// The inputs' Dst rows (TT_DSV41_SFPU_GAP_INPUT_BLOCKS blocks of 64 FP32), then the rows the load's ingredients use.
#define TT_DSV41_SFPU_GAP_INPUT_ROW (TT_DSV41_SFPU_GAP_BODIES * 4u)
#define TT_DSV41_SFPU_GAP_INPUT_BLOCKS 2u
#define TT_DSV41_SFPU_GAP_LOAD_ROW (TT_DSV41_SFPU_GAP_INPUT_ROW + TT_DSV41_SFPU_GAP_INPUT_BLOCKS * 4u)
#define TT_DSV41_SFPU_GAP_LOAD_LREG 7u
#define TT_DSV41_SFPU_GAP_STAGE_BYTES (TT_DSV41_SFPU_GAP_BODIES * 4u * 64u)
#define TT_DSV41_SFPU_GAP_SCRATCH_BYTES 8192u
// How a body's instructions reach thread 1: consecutive stores to the instruction port, the replay buffer, or
// .ttinsn in the TRISC's code as a kernel's (fused once cached, or not).
#define TT_DSV41_SFPU_GAP_STORES 0u
#define TT_DSV41_SFPU_GAP_REPLAY 1u
#define TT_DSV41_SFPU_GAP_TTINSN 2u
#define TT_DSV41_SFPU_GAP_TTINSN_UNFUSED 3u
// What BRISC keeps going beside the bodies, a bit each: SFPU instructions on thread 0, on thread 2, SFPU loads and
// stores of Dst on thread 0, the unpacker to Dst, the packer from Dst, NoC reads landing in L1, configuration writes
// on thread 0.
#define TT_DSV41_SFPU_GAP_LOAD_SFPU 1u
#define TT_DSV41_SFPU_GAP_LOAD_SFPU_T2 2u
#define TT_DSV41_SFPU_GAP_LOAD_DST 4u
#define TT_DSV41_SFPU_GAP_LOAD_UNPACK 8u
#define TT_DSV41_SFPU_GAP_LOAD_PACK 16u
#define TT_DSV41_SFPU_GAP_LOAD_NOC 32u
#define TT_DSV41_SFPU_GAP_LOAD_CFG 64u
#define TT_DSV41_SFPU_GAP_LOADS 7u

// SFPU gap bench job, one tile: on Tensix thread 1, `passes` times
// `init` (the inputs' loads from Dst, FP32 at input_addr) and TT_DSV41_SFPU_GAP_BODIES bodies, body b with Dst offset
// 4 b: `setup` then `test`, which stores to Dst address 0, and `setup` then `ref`, which stores to address 2 (the same
// 4 rows' odd columns). The words are Tensix instructions as the host assembled them, issued as `issue` says, the
// body's without a cycle between where the mode can; BRISC meanwhile runs `load`'s ingredients, which use LReg
// TT_DSV41_SFPU_GAP_LOAD_LREG, Dst rows from TT_DSV41_SFPU_GAP_LOAD_ROW and TT_DSV41_SFPU_GAP_SCRATCH_BYTES past the
// stage. Each pass's rows are packed to stage_addr and compared there, lane by lane; the counts go to result_addr
// (TtDsv41SfpuGapResult). code_addr: 2 (TT_DSV41_SFPU_GAP_SETUP + TT_DSV41_SFPU_GAP_BODY + 1) words for the .ttinsn
// modes' code.
struct TtDsv41SfpuGapJob {
    uint32_t nonce;
    uint32_t start;
    uint32_t kind;
    uint32_t passes;
    uint32_t issue;
    uint32_t load;
    uint32_t input_addr;
    uint32_t code_addr;
    uint32_t stage_addr;
    uint32_t result_addr;
    uint32_t init[TT_DSV41_SFPU_GAP_INIT];
    uint32_t setup[TT_DSV41_SFPU_GAP_SETUP];
    uint32_t test[TT_DSV41_SFPU_GAP_BODY];
    uint32_t ref[TT_DSV41_SFPU_GAP_BODY];
};
static_assert(TT_EP32_JOB_HEADER_OK(TtDsv41SfpuGapJob));
static_assert(TT_DSV41_SFPU_GAP_LOAD_ROW + 16u <= 512u, "the bench's rows are Dst's 512 of 32 bits");
static_assert(TT_DSV41_SFPU_GAP_SETUP + 2u * TT_DSV41_SFPU_GAP_BODY <= 32u, "the replay buffer's 32 instructions");

// Bodies whose test store differs from its reference's, the lanes that differ, and the first such lane: its body
// (over the job's passes), lane and the two values.
struct TtDsv41SfpuGapResult {
    uint32_t bodies;
    uint32_t lanes;
    uint32_t first_body;
    uint32_t first_lane;
    uint32_t got;
    uint32_t want;
};

#define TT_EP32_KIND_DSV41_TILE_TEST 70u

#define TT_DSV41_TILE_TEST_CORES 3u
#define TT_DSV41_TILE_TEST_MAX_OUTPUTS 28u
// A chunk of the body: a replay buffer of instructions.
#define TT_DSV41_TILE_TEST_CHUNK 32u
#define TT_DSV41_TILE_TEST_MAX_CHUNKS 8u
// A set's Dst rows: its outputs' stores, then its inputs (2 blocks of 64 FP32). Set s has the rows from
// (s % TT_DSV41_TILE_TEST_WINDOWS) TT_DSV41_TILE_TEST_SET_ROWS on, so 8 sets go over all of Dst.
#define TT_DSV41_TILE_TEST_INPUT_BYTES 512u
#define TT_DSV41_TILE_TEST_INPUT_ROW (TT_DSV41_TILE_TEST_MAX_OUTPUTS * 2u)
#define TT_DSV41_TILE_TEST_SET_ROWS (TT_DSV41_TILE_TEST_INPUT_ROW + 8u)
#define TT_DSV41_TILE_TEST_WINDOWS (512u / TT_DSV41_TILE_TEST_SET_ROWS)
// The Dst pass: a half of Dst's 512 FP32 rows, and the rows one replay of a copy chunk moves.
#define TT_DSV41_TILE_TEST_HALF_ROWS 256u
#define TT_DSV41_TILE_TEST_COPY_ROWS 32u
#define TT_DSV41_TILE_TEST_HALF_BYTES (TT_DSV41_TILE_TEST_HALF_ROWS * 64u)
#define TT_DSV41_TILE_TEST_STEPS 6u

// Tile self-test job: a known-answer SFPU body on one tile, `passes` times
// on each of BRISC, TRISC1 and TRISC2 (Tensix threads 0, 1 and 2) for each of `sets` sets of inputs (FP32 at
// input_addr, TT_DSV41_TILE_TEST_INPUT_BYTES a set, unpacked to the set's Dst rows from TT_DSV41_TILE_TEST_INPUT_ROW
// on). The body is `chunks` chunks of TT_DSV41_TILE_TEST_CHUNK Tensix instructions at body_addr as the host assembled
// them, each recorded and then replayed under the set's Dst offset, so a chunk's instructions follow each other
// without a cycle between as a kernel's do; it stores its output o's 32 lanes to Dst address 2 o.
// Each set's stores are packed to stage_addr and each output's 32 words summed against the host's sum at
// expected_addr ([set][output] words).
// Then Dst as the SFPU loads it, on each core for each of `patterns` patterns (the core's own,
// TT_DSV41_TILE_TEST_HALF_BYTES at pattern_addr: FP32 words of random bits with a normal value's exponent, from
// `seed`), TT_DSV41_TILE_TEST_STEPS steps: for each half of Dst the pattern, its complement and the pattern again,
// each unpacked to the half's rows, every row loaded by the SFPU and stored to the other half and from there back
// (copy_addr: a chunk a direction, TT_DSV41_TILE_TEST_COPY_ROWS rows from the Dst offset on, replayed along the
// half), each copy packed and compared with the pattern.
// stage_addr takes TT_DSV41_TILE_TEST_HALF_BYTES; a core's counts go to its TtDsv41TileTestResult at result_addr.
// With `float_sets` (the prefill image; `dsv41-tile-test --device --float`) the job is the float case alone, for the
// hc mixes' sums at the column owners: that many sets of the 8 places' partials of two rows (64 words a place, made at
// pattern_addr from `seed`: values of 8 binades, and every eighth set from zero up through the denormals). On each
// core: the set's 64 sums in place order and each one's dsv41_inverse_rms of the absolute values' sum by the core's
// own float instructions, hashed; then the places unpacked and summed by the SFPU on the core's thread
// (hc_place_sums_math), each word against BRISC's scalar sum. A core's TtDsv41TileTestFloat goes to result_addr.
// With float_sets TT_DSV41_TILE_TEST_DOTS (the prefill image; `dsv41-tile-test --device --dots`) the job is the dots
// case alone, for a site's hc_fn dots on a tile that is not the rows' summer (dsv41_hc_dots_fw.cpp), BRISC and TRISC1
// as that tile runs them. The operands are made from `seed` in this order: the site's slots at input_addr
// (TT_DSV41_HC_SLOTS slots of F32 terms), `sets` rows' streams at body_addr ([row][TT_DSV41_HC_K],
// dsv41_tile_test_dots_bf16), TT_DSV41_HC_BANK_ROWS rows at expected_addr (the same) and the plane blocks at copy_addr
// ([K block][plane][TT_DSV41_HC_BLOCK_DATUMS], dsv41_tile_test_dots_plane). Then, `passes` times each, the bank's dots
// on the FPU (TtDsv41HcDotsJob's, their Dst rows packed to stage_addr) and the `sets` rows' partials on the SFPU
// (pattern_addr takes the batch's scratch and then its partials), each timed and hashed into the TtDsv41TileTestDots at
// result_addr.
#define TT_DSV41_TILE_TEST_DOTS 0x80000000u
struct TtDsv41TileTestJob {
    uint32_t nonce;
    uint32_t start;
    uint32_t kind;
    uint32_t passes;
    uint32_t sets;
    uint32_t outputs;
    uint32_t chunks;
    uint32_t patterns;
    uint32_t seed;
    uint32_t input_addr;
    uint32_t body_addr;
    uint32_t expected_addr;
    uint32_t copy_addr;
    uint32_t pattern_addr;
    uint32_t stage_addr;
    uint32_t result_addr;
    uint32_t float_sets;
};
static_assert(TT_EP32_JOB_HEADER_OK(TtDsv41TileTestJob));

// The outputs whose sum differs from the host's over a core's passes and sets, and the first: its pass, set, output
// and the 32 lanes as stored. Then the Dst words that differ from their pattern as the SFPU loads them, and the
// first: its step, whether the SFPU had stored it (the unpacker otherwise), the row and column loaded and the two
// values. Then, BRISC's alone, the NoC trials whose write waited in its initiator, and those of them whose
// transaction's count of writes not yet out showed nothing while it waited (tile_test_noc).
struct TtDsv41TileTestResult {
    uint32_t outputs;
    uint32_t pass;
    uint32_t set;
    uint32_t output;
    uint32_t lanes[32];
    uint32_t dst_words;
    uint32_t dst_step;
    uint32_t dst_stored;
    uint32_t dst_row;
    uint32_t dst_column;
    uint32_t dst_got;
    uint32_t dst_want;
    uint32_t noc_pending;
    uint32_t noc_uncounted;
};

// A set of the float case with values from zero up through the denormals, and the Dst row pair it is summed at.
#define TT_DSV41_TILE_TEST_FLOAT_WORDS 64u
constexpr bool dsv41_tile_test_float_tiny(uint32_t set) {
    return set % 8u == 7u;
}
constexpr uint32_t dsv41_tile_test_float_pair(uint32_t set) {
    return set / 8u % 16u;
}
// The next term of the float case's sets from the generator's state `x`.
constexpr uint32_t dsv41_tile_test_float_term(uint32_t &x, bool tiny) {
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    if (!tiny) {
        return (x & 0x807FFFFFu) | (120u + (x >> 23 & 7u)) << 23;
    }
    return (x & (x >> 26 & 1u ? 0x807FFFFFu : 0x80000000u)) | (x >> 23 & 3u) << 23;
}
constexpr uint32_t dsv41_tile_test_float_hash(uint32_t hash, uint32_t bits) {
    return (hash ^ bits) * 0x01000193u;
}

// A core's float case, by kind of set ([0] the 8 binades, [1] from zero up): the hashes of its scalar sums and of
// their inverse RMSs over the sets in order (dsv41_tile_test_float_hash from 0), the SFPU's sums that differ from
// BRISC's scalar ones, and the first such: its set, its word and the two values.
struct TtDsv41TileTestFloat {
    uint32_t sums[2];
    uint32_t scales[2];
    uint32_t differ[2];
    uint32_t set;
    uint32_t word;
    uint32_t got;
    uint32_t want;
};

// The dots case's operands from the generator's state `x`: a BF16 value of a row's streams, and one of plane `plane`
// of a K block, 7 significant bits 7 `plane` binades down as a plane of hc_fn lies.
constexpr uint16_t dsv41_tile_test_dots_bf16(uint32_t &x) {
    return uint16_t(dsv41_tile_test_float_term(x, false) >> 16);
}
constexpr uint16_t dsv41_tile_test_dots_plane(uint32_t &x, uint32_t plane) {
    return uint16_t(((dsv41_tile_test_float_term(x, false) & 0xFFFE0000u) - (7u * plane << 23)) >> 16);
}

// A tile's dots case: the hash (dsv41_tile_test_float_hash from 0) of the FPU's valid Dst words in order
// (dsv41_hc_dots_word_valid) and the cycles of the passes of the bank's dots with their pack; the hash of the rows'
// partials ([row][TT_DSV41_MHC_MIX_IN]) and the cycles of the passes of the batch.
struct TtDsv41TileTestDots {
    uint32_t fpu;
    uint32_t fpu_cycles;
    uint32_t sums;
    uint32_t sums_cycles;
};

// A site's hc_fn dots on dot members, the prefill image's at 32-row units
// (dsv41_hc_dots_fw.cpp). A chain chip's dot members hold no job of the chain, no rows to sum and no unit (the host's
// dsv41_plan_dots) and make each site's partials in the summers' place. A summer writes its rows' streams to their
// records, acknowledged, stores its done word and flags each row to the dot member of the row's partials piece; the dot
// member holds a piece's flags to the site's nonce, reads the rows' streams from their records and the site's hc_fn
// from the chip's DRAM, and sends the piece's partials and then their flags to the rows' column owner as a summer
// does (dsv41_hc_send). The hc_fn broadcaster is not launched then (TtDsv41OwnerJob hc_caster 0), and no summer takes
// a slot or gives a credit. Without dot members a launch is the broadcast's.
#define TT_EP32_KIND_DSV41_HC_DOT 73u
#define TT_DSV41_HC_DOT_MEMBERS 3u
// The kernel of a dot member, chosen here: the FPU's dots (TtDsv41HcDotsJob's) on hc_fn's leading
// TT_DSV41_HC_DOT_PLANES planes, a row's sum of squares its summer's site's totals, which come with the row's flag
// (TtDsv41HcDotFlag); the host's dsv41_hc_fpu_row_dots_expected at that many planes and that order of the squares,
// bit for bit.
// TODO: this is not the summers' arithmetic. A dot is two planes' products summed by the FPU, about 1e-4 of
// its terms from the F32 dot a summer's SFPU makes, and a row's sum of squares is the site's lanes' in another order
// of adds than a summer's dots' was. It is carried provisionally: no form was worse than built on the
// real-weight rows compared so far, and the evals decide. The same-bits kernel
// stays in the tree (hc_dot_batch, dsv41_hc_dots_fw.cpp). A chip with dot members holds the site's plane blocks
// ([K block][plane][TT_DSV41_HC_BLOCK_DATUMS] BF16, the host's dsv41_hc_dot_planes) in its DRAM in the F32 slots'
// place, the same bytes, and nothing on the device tells the two contents apart: the launch's form is the load's.
#define TT_DSV41_HC_DOT_PLANES 2u
static_assert(TT_DSV41_HC_DOT_PLANES <= TT_DSV41_HC_PLANES &&
                  TT_DSV41_HC_K_BLOCKS * TT_DSV41_HC_DOT_PLANES * TT_DSV41_HC_BLOCK_DATUMS * 2u ==
                      TT_DSV41_HC_SLOTS * TT_DSV41_HC_SLOT_BYTES &&
                  TT_DSV41_HC_SLOT_BYTES % (TT_DSV41_HC_DOT_PLANES * TT_DSV41_HC_BLOCK_DATUMS * 2u) == 0u &&
                  TT_DSV41_HC_PIECE_ROWS == TT_DSV41_HC_BANK_ROWS,
              "a site's plane blocks in its F32 slots' bytes, a slot whole K blocks; a partials piece the FPU's bank");
// The partials piece of block row `row` (a column owner's TT_DSV41_HC_PIECE_ROWS column rows), numbered through the
// chip's owners; piece p is dot member p % (the chip's dot members)'s.
constexpr uint32_t dsv41_hc_dot_piece(uint32_t row, uint32_t column_rows) {
    return row / column_rows * dsv41_hc_pieces(column_rows) + row % column_rows / TT_DSV41_HC_PIECE_ROWS;
}
// A row's flag at its dot member, from its summer once the row's streams are in its record of the site: the site's
// nonce (dsv41_sum_record_nonce), the row's home word (dsv41_sum_record_home: where its column owner sends its mix
// word), its block row, zero, which the dot member requires, and the sum of squares of the row's streams in the record
// (F32 bits), which is the partials' TT_DSV41_HC_SQUARES word: the site that made the streams totals each chunk's
// squares (TtDsv41MhcOut hsq) and the summer adds the row's chunks' in order (summer_site). A dot member requires a
// sum: its sign clear and its exponent not all ones (dsv41_hc_dot_squares).
struct TtDsv41HcDotFlag {
    uint32_t nonce;
    uint32_t home;
    uint16_t row;
    uint16_t zero16;
    uint32_t squares;
};
static_assert(sizeof(TtDsv41HcDotFlag) == TT_EP32_FLAG_STRIDE);
// The squares word of a row's flag in its summer's stage while no site of the summer has made the row's sum: a NaN's
// bits, at the summer's launch's start and again once a flag is sent, so that a write-back with no site of its summer
// before it stops the dot member (TT_EP32_ERROR_HC_DOT).
#define TT_DSV41_HC_DOT_NO_SQUARES 0x7FC00000u
constexpr bool dsv41_hc_dot_squares(uint32_t bits) {
    return bits >> 23 < 0xFFu;
}
static_assert(!dsv41_hc_dot_squares(TT_DSV41_HC_DOT_NO_SQUARES) && dsv41_hc_dot_squares(0u) &&
              !dsv41_hc_dot_squares(0x80000000u) && !dsv41_hc_dot_squares(0x7F800000u));
// A summer's line of its chip's dot members, host-laid at every load of the prefill image: how many (0: the launch
// is the broadcast's) and their NoC 0 coordinates. `bend_row` is a bench's control: the block row, plus one, whose
// summer flags it under the nonce of the site two on. It lies in the site params' place past the summer's rows' mix
// words (TT_DSV41_SUM_RECORD_MIXED_ADDR, dsv41_sum_record.h), which nothing casts to a member of the prefill image;
// then the stage of its rows' flags, under the credit's returned value.
struct TtDsv41HcDotsLine {
    uint8_t count;
    uint8_t zero8;
    uint16_t coord[TT_DSV41_HC_DOT_MEMBERS];
    uint16_t bend_row;
    uint16_t zero16[3];
};
#define TT_DSV41_HC_DOTS_LINE_ADDR (TT_DSV41_MOE_HC_PARAMS_ADDR + TT_DSV41_SUMMER_ROWS * TT_EP32_FLAG_STRIDE)
#define TT_DSV41_HC_DOT_FLAG_STAGE_ADDR (TT_DSV41_HC_DOTS_LINE_ADDR + uint32_t(sizeof(TtDsv41HcDotsLine)))
static_assert(sizeof(TtDsv41HcDotsLine) == 16u && TT_DSV41_HC_DOT_FLAG_STAGE_ADDR % 16u == 0u &&
                  TT_DSV41_HC_DOT_FLAG_STAGE_ADDR + TT_DSV41_SUMMER_ROWS * sizeof(TtDsv41HcDotFlag) <=
                      TT_DSV41_MOE_HC_CREDIT_ADDR,
              "a summer's dot members' line and its rows' flags' stage between its mix words and its credit's "
              "returned value");
// A summer's rows are its own from a site to the site's write-back, TT_DSV41_SUMMER_ROWS at most (dsv41_summers_run,
// which its job is held to), and a site pass is one of them (its TT_DSV41_SITE_CHUNKS chunks): the stage above holds
// each row's squares word from its site on, and one row's chunks' totals of its streams' squares, as packed (a Dst
// row a chunk), lie in the hc_fn scratch past x's, read by BRISC within the pass.
#define TT_DSV41_MOE_SUM_STREAM_SQUARES_ADDR                                                                           \
    (TT_DSV41_MOE_SUM_SQUARES_ADDR + TT_DSV41_SUMMER_ROWS * TT_DSV41_SITE_CHUNKS * 64u)
static_assert(TT_DSV41_MOE_SUM_STREAM_SQUARES_ADDR + TT_DSV41_SITE_CHUNKS * 64u <=
                      TT_DSV41_MOE_HC_SCRATCH_ADDR + TT_DSV41_HC_GROUP_BYTES &&
                  dsv41_summer_rows(0u, (TT_DSV41_MAX_SUMMERS * TT_DSV41_SUMMER_ROWS), TT_DSV41_MAX_SUMMERS) ==
                      TT_DSV41_SUMMER_ROWS,
              "a row's chunks' totals of its streams' squares in the hc_fn scratch past every row's of x's; a "
              "summer's rows a flag each in its stage");
// None of this is a summer's x_attn flag, whose second word carries x's sum of squares to its column owner
// (dsv41_sum_flags, from x's totals; a compressor's column job reads it there, dsv41_compress_slab): that flag is
// staged at TT_DSV41_SUM_FLAGS_STAGE, apart from the dot members' flags and their squares words.
static_assert(TT_DSV41_SUM_FLAGS_STAGE + TT_DSV41_SUMMER_ROWS * TT_EP32_FLAG_STRIDE <= TT_DSV41_HC_DOT_FLAG_STAGE_ADDR,
              "a summer's x_attn flags' stage clear of its dot members' flags' stage");
// A dot member's L1. In the ring's place, from the image's end: a piece's rows' streams as their records hold them
// (64 B lines, as a read from DRAM lands), the piece's partials ([row][TT_DSV41_HC_PARTIAL_WORDS]) and their flags as
// they go to the column owner, a piece's scratch (the bank's dots' Dst rows as packed, TT_DSV41_HC_FACE_ROWS a face of
// 8 rows), the rows' flags from their summers ([block row]), its line and where its frees' counts return. Past the
// landed rows, where a member gathers: the site's plane blocks in the F32 slots' bytes (64 B lines;
// TT_DSV41_HC_DOT_SLOTS_ADDR). It is still a tile of its team's and its half's rectangles, and what is cast to them
// lands on it: the extents below. Its plane slots hold a verify step's head's rows' edits
// (TT_DSV41_HEAD_EDIT_LINE_ADDR to the hidden), the head's while it runs: a pass's dots are done by then.
#define TT_DSV41_HC_DOT_STREAMS_ADDR TT_DSV41_IMAGE_END
#define TT_DSV41_HC_DOT_PARTIALS_ADDR (TT_DSV41_HC_DOT_STREAMS_ADDR + TT_DSV41_HC_PIECE_ROWS * TT_DSV41_HC_K * 2u)
#define TT_DSV41_HC_DOT_PIECE_FLAGS_ADDR                                                                               \
    (TT_DSV41_HC_DOT_PARTIALS_ADDR + TT_DSV41_HC_PIECE_ROWS * TT_DSV41_HC_PARTIAL_BYTES)
#define TT_DSV41_HC_DOT_SCRATCH_ADDR (TT_DSV41_HC_DOT_PIECE_FLAGS_ADDR + TT_DSV41_HC_PIECE_ROWS * 16u)
#define TT_DSV41_HC_DOT_FPU_ROWS (TT_DSV41_HC_BANK_ROWS / 8u * TT_DSV41_HC_FACE_ROWS)
#define TT_DSV41_HC_DOT_FPU_SCRATCH_BYTES (TT_DSV41_HC_DOT_FPU_ROWS * 64u)
#define TT_DSV41_HC_DOT_FLAGS_ADDR (TT_DSV41_HC_DOT_SCRATCH_ADDR + TT_DSV41_HC_DOT_FPU_SCRATCH_BYTES)
#define TT_DSV41_HC_DOT_LINE_ADDR                                                                                      \
    (TT_DSV41_HC_DOT_FLAGS_ADDR + TT_DSV41_MAX_BLOCK_ROWS * uint32_t(sizeof(TtDsv41HcDotFlag)))
#define TT_DSV41_HC_DOT_SLOTS_ADDR ((TT_DSV41_MOE_GATHER_ADDR + 63u) & ~63u)
#define TT_DSV41_HC_DOT_SLOTS_END (TT_DSV41_HC_DOT_SLOTS_ADDR + TT_DSV41_HC_SLOTS * TT_DSV41_HC_SLOT_BYTES)
// Its line: the sites and pieces it has done since the step began, the site and piece it is on (site << 8 | piece),
// the block row whose flag it waits for or stopped on with the nonce it holds the flag to and the flag's own (error
// TT_EP32_ERROR_HC_DOT: a flag that is neither the site's nor an earlier one's, or whose row or zero word is not its
// own, or whose squares word is no sum), when it began and ended (wall clock), the frees it has given since the step
// began (hc_dot_free), the window whose q_b x casts its last free waited for and the windows it has seen in (it waits
// for `window`'s while that is past `windows`), and the cycles in sum by TtDsv41HcDotStamp.
enum TtDsv41HcDotStamp : uint32_t {
    TT_DSV41_HC_DOT_FLAGGED, // A piece's wait for its rows' flags.
    TT_DSV41_HC_DOT_READ,    // The wait for its rows' streams, and at a site's first piece the planes, once flagged.
    TT_DSV41_HC_DOT_DOTS,    // The bank's unpacks, TRISC1's MVMULs issued under them.
    TT_DSV41_HC_DOT_PACKED,  // The dots' Dst rows packed, which waits the FPU out.
    TT_DSV41_HC_DOT_ADDED,   // Each dot's two chains added, and each row's sum of squares taken from its flag.
    TT_DSV41_HC_DOT_SENT,    // Its partials and flags out, acknowledged.
    TT_DSV41_HC_DOT_STAMPS
};
struct TtDsv41HcDotLine {
    uint32_t sites;
    uint32_t pieces;
    uint32_t at;
    uint32_t row;
    uint32_t want;
    uint32_t seen;
    uint32_t began;
    uint32_t ended;
    uint32_t frees;
    uint32_t window;
    uint32_t windows;
    uint32_t cycles[TT_DSV41_HC_DOT_STAMPS];
    uint32_t zero[3];
};
#define TT_DSV41_HC_DOT_FREE_SINK_ADDR (TT_DSV41_HC_DOT_LINE_ADDR + uint32_t(sizeof(TtDsv41HcDotLine)))
#define TT_DSV41_HC_DOT_LOW_END (TT_DSV41_HC_DOT_FREE_SINK_ADDR + 16u)
static_assert(sizeof(TtDsv41HcDotLine) == 80u && TT_DSV41_HC_DOT_STREAMS_ADDR % 64u == 0u &&
                  TT_DSV41_HC_DOT_SLOTS_ADDR % 64u == 0u && TT_DSV41_HC_K * 2u % 64u == 0u &&
                  TT_DSV41_HC_SLOT_BYTES % 64u == 0u && TT_DSV41_HC_DOT_PARTIALS_ADDR % 16u == 0u &&
                  TT_DSV41_HC_DOT_PIECE_FLAGS_ADDR % 16u == 0u && TT_DSV41_HC_DOT_FLAGS_ADDR % 16u == 0u &&
                  TT_DSV41_HC_PIECE_ROWS % TT_DSV41_HC_DOT_BATCH_ROWS == 0u,
              "a dot member's streams and planes from 64 B lines, as a read from DRAM lands; what it writes to another "
              "tile's L1 and what a summer writes to it from 16 B; a piece whole batches");
#if !defined(TT_FW_UNIT_ROWS)
// Whether [from, to) of a member's L1 holds none of a dot member's own regions (its low one and its slots).
constexpr bool dsv41_hc_dot_clear(uint32_t from, uint32_t to) {
    return from < to && (to <= TT_DSV41_HC_DOT_STREAMS_ADDR || TT_DSV41_HC_DOT_LOW_END <= from) &&
           (to <= TT_DSV41_HC_DOT_SLOTS_ADDR || TT_DSV41_HC_DOT_SLOTS_END <= from);
}
// Whether [from, to) lies in [in, in_end).
constexpr bool dsv41_extent_in(uint32_t from, uint32_t to, uint32_t in, uint32_t in_end) {
    return in <= from && from < to && to <= in_end;
}
// What lands on a dot member whatever it runs, by extent, each clear of its regions. Its own tile's: the image it is
// loaded with, and its program, its launch's lines, its job and its result (TT_EP32_PROGRAM_ADDR to the input area).
// Its half's and its team's casts into the window: q_b x and their flags with GO and the parts' flags, part x (wkv's
// x too), and a team's token and hidden shares. Its team's flag lines; the dealer's lines of its team with the early
// words and the wkv line's cast word; the landers' rows.
static_assert(dsv41_hc_dot_clear(0u, TT_DSV41_IMAGE_END) &&
                  dsv41_hc_dot_clear(TT_EP32_PROGRAM_ADDR, TT_EP32_INPUT_ADDR),
              "a dot member's regions clear of its image and of its program, lines, job and result");
static_assert(dsv41_hc_dot_clear(TT_DSV41_MOE_WINDOW_ADDR, TT_DSV41_MOE_WINDOW_END) &&
                  dsv41_extent_in(dsv41_q_b_x(0u), dsv41_q_b_x(TT_DSV41_BLOCK_CHIPS), TT_DSV41_MOE_WINDOW_ADDR,
                                  TT_DSV41_MOE_WINDOW_END) &&
                  dsv41_extent_in(TT_DSV41_MOE_Q_B_X_FLAGS_ADDR, dsv41_q_b_out(0u), TT_DSV41_MOE_WINDOW_ADDR,
                                  TT_DSV41_MOE_WINDOW_END) &&
                  dsv41_part_flag(TT_DSV41_SHARED_WO_B, true, TT_DSV41_WAVE_SLOTS) <= dsv41_q_b_out(0u) &&
                  dsv41_extent_in(dsv41_part_x(0u), dsv41_part_x(TT_DSV41_PART_SECTIONS), TT_DSV41_MOE_WINDOW_ADDR,
                                  TT_DSV41_MOE_WINDOW_END) &&
                  dsv41_extent_in(TT_DSV41_MOE_TOKENS_ADDR, TT_DSV41_MOE_GATE_ADDR, TT_DSV41_MOE_WINDOW_ADDR,
                                  TT_DSV41_MOE_WINDOW_END),
              "a dot member's regions clear of the window, which holds every cast to its half's and its team's "
              "rectangles there: q_b x, the window's flags, part x, the token and hidden shares");
static_assert(dsv41_hc_dot_clear(TT_DSV41_MOE_FLAGS_ADDR, TT_DSV41_MOE_LINES_ADDR) &&
                  TT_DSV41_MOE_FLAGS_ADDR + 2u * TT_DSV41_MOE_MEMBERS * TT_EP32_FLAG_STRIDE ==
                      TT_DSV41_MOE_LINES_ADDR &&
                  dsv41_hc_dot_clear(TT_DSV41_MOE_LINES_ADDR, TT_DSV41_MOE_ROWS_ADDR) &&
                  dsv41_extent_in(TT_DSV41_MOE_EARLY_ADDR, dsv41_early_addr(1u, TT_DSV41_MOE_HOME_ROWS),
                                  TT_DSV41_MOE_LINES_ADDR, TT_DSV41_MOE_SLOT_COUNT_ADDR) &&
                  dsv41_extent_in(TT_DSV41_MOE_WKV_LINE_ADDR, TT_DSV41_MOE_SLOT_COUNT_ADDR, TT_DSV41_MOE_LINES_ADDR,
                                  TT_DSV41_MOE_SLOT_COUNT_ADDR) &&
                  dsv41_hc_dot_clear(TT_DSV41_MOE_ROWS_ADDR, TT_DSV41_MOE_GATHER_ADDR) &&
                  TT_DSV41_MOE_ROWS_ADDR + TT_DSV41_MOE_SLOTS * TT_DSV41_MOE_SLOT_BYTES == TT_DSV41_MOE_GATHER_ADDR,
              "a dot member's regions clear of its team's flag lines, of the lines' area (the dealer's lines, the "
              "early words, the wkv line, the slot counts) and of the landed rows");
// Its planes, in the slots' place and bytes, are not clear of two extents, and the load holds each by proof, not by
// place (no free run of a member's L1 holds them at two planes either). The gather buffer, the
// gather's lines and the summers' area, which a team's members and the gatherers write on a gatherer and a summer
// alone: a dot member is neither (dsv41_require_dot_members). And the hc stages, where the hc_fn broadcaster casts a
// slot to every member: a launch with dot members launches no broadcaster (dsv41_require_hc_form).
static_assert(TT_DSV41_HC_DOT_SLOTS_ADDR >= TT_DSV41_MOE_GATHER_ADDR &&
                  TT_DSV41_HC_DOT_SLOTS_END <= TT_DSV41_MOE_HC_END && TT_DSV41_MOE_HC_END <= TT_DSV41_MOE_HIGH_RING_END,
              "a dot member's planes from the gather buffer to under the hc stages' end, inside L1");
#endif
// A dot member's job (TT_EP32_KIND_DSV41_HC_DOT), dot member `dot` of its chip's `dots`: the pieces p with p % dots
// == dot, of each site the launch's summers flag (the sites of `passes` passes under `step_ends`, numbered and
// exchanged as theirs: dsv41_hc_sequence, dsv41_hc_exchange_of under engram_pass), for `users` users a chip at the
// chip's place `place` of its block. A site's planes are its pass's layer slot's (dsv41_pass_slot of hc_slot under
// hc_stride), read with the rows' records through dram_coord, its endpoint of each DRAM channel. Its partials go to
// owner_coord, the chip's column owners. It runs as a member's does in a looped launch (dsv41_steps), a step under
// the step's nonce. At each step's start it casts its three flag lines of its team's units to the team (`rect`,
// `tiles`: dsv41_hc_dot_team_flag). It is a tile of its half's q_b rectangle and of the members' and counts itself
// free once a pass as a member does (hc_dot_free): at router tile 0 (`router_coord`) in its half's word (`half`:
// dsv41_team_half of its team) and at the owners. `member` and `team` lie where TtDsv41MoeJob has them: the step
// edge's slot of a member's end word on owner 0 is team * 16 + member, and a dot member's end stores nothing there.
// `bend` is a bench's control (TtDsv41HcDotBend).
enum TtDsv41HcDotBend : uint8_t {
    TT_DSV41_HC_DOT_PLAIN,
    TT_DSV41_HC_DOT_NO_WAIT,      // It reads its first site's piece 0's rows before their flags.
    TT_DSV41_HC_DOT_EXCHANGE,     // Its first site's piece 0's flags to the owner are of the exchange two on.
    TT_DSV41_HC_DOT_BUFFER,       // Its first site's piece 0's partials go to the owner's other buffer.
    TT_DSV41_HC_DOT_NO_TEAM_CAST, // It casts no flag line to its team.
    TT_DSV41_HC_DOT_NO_FREE,      // It never counts itself free.
};
struct TtDsv41HcDotJob {
    uint32_t nonce;
    uint32_t start;
    uint32_t kind;
    uint32_t passes;
    uint32_t users;
    uint16_t dram_coord[TT_BH_DRAM_CHANNELS];
    uint16_t owner_coord[TT_DSV41_CHIP_OWNERS];
    uint32_t rect;
    uint32_t tiles;
    uint16_t hc_slot;
    uint16_t hc_stride;
    uint8_t place;
    uint8_t dot;
    uint8_t dots;
    uint8_t step_ends;
    uint8_t engram_pass[TT_DSV41_ENGRAM_MODULES];
    uint8_t bend;
    uint8_t zero8;
    uint32_t member;
    uint16_t router_coord;
    uint8_t half;
    uint8_t zero8_free;
    uint32_t zero[77];
    uint16_t team;
    uint16_t zero16;
};
static_assert(TT_EP32_JOB_HEADER_OK(TtDsv41HcDotJob) && sizeof(TtDsv41HcDotJob) <= TT_EP32_JOB_BYTES &&
                  TT_BH_DRAM_CHANNELS == TT_DSV41_HC_CHANNELS && TT_DSV41_ENGRAM_MODULES == 2u &&
                  __builtin_offsetof(TtDsv41HcDotJob, member) == __builtin_offsetof(TtDsv41MoeJob, member) &&
                  __builtin_offsetof(TtDsv41HcDotJob, team) == __builtin_offsetof(TtDsv41MoeJob, team),
              "a dot member's job with a job's first words, its member and team where a member's job has them");
// The nonce of a dot member's flag lines to its team, cast once at the start of a step of nonce `nonce` and `passes`
// passes: that of the step's last unit of a team without units, which counts one unit a pass (TtDsv41DealLine). Its
// teammates' waits of the team's windows done (a pass's nonce), token flags and hidden flags (a unit's) are
// not-before waits and none is past it.
constexpr uint32_t dsv41_hc_dot_team_flag(uint32_t nonce, uint32_t passes) {
    return tt_nonce_add(nonce, passes - 1u);
}
// A dot member's frees of a step of `passes` passes (hc_dot_free): pass 0's at the step's start, pass n's (n from 1)
// at the top of site dsv41_hc_dot_free_site(n), pass n's FFN site, once window n's q_b x casts of its half are in its
// own window: their flags at dsv41_hc_dot_free_wave, the nonce the half's casters give window n's first pair's
// (dsv41_shared_cast under dsv41_slot_wave of the half, the window's layer the step's nonce + n; a first pair's wave
// of a slot is the slot, dsv41_pair_wave, in a launch of every slot).
constexpr uint32_t dsv41_hc_dot_free_site(uint32_t n) {
    return dsv41_hc_sequence(n, TT_DSV41_SITE_FFN);
}
constexpr uint32_t dsv41_hc_dot_free_wave(uint32_t nonce, uint32_t n, uint32_t half) {
    return dsv41_wave_nonce(nonce, tt_nonce_add(nonce, n), half);
}
// Its frees in a step of `passes` passes under `step_ends`, whose sites are the summers': a member's count, one a
// pass, where every free's site is one of the step's.
constexpr uint32_t dsv41_hc_dot_frees(uint32_t passes, uint32_t step_ends) {
    const uint32_t first = dsv41_first_ffn(step_ends), sites = passes + dsv41_windows(passes, step_ends);
    uint32_t frees = 1u;
    for (uint32_t n = 1; n < passes; ++n) {
        const uint32_t site = dsv41_hc_dot_free_site(n);
        frees += site >= first && site < sites ? 1u : 0u;
    }
    return frees;
}
// Whether each of those frees waits for its window: the step's layers' waves fit its nonces (dsv41_wave_layers_fit)
// and every wave nonce of window n - 1's layer, which the member's window flags may still hold (its reset at the free
// before is that layer's first), is before the wave its free of pass n holds them to. A step where one is not would
// free ahead of the window it waits on.
constexpr bool dsv41_hc_dot_frees_wait(uint32_t nonce, uint32_t passes, uint32_t half) {
    bool waits = dsv41_wave_layers_fit(passes);
    for (uint32_t n = 1; n < passes; ++n) {
        waits =
            waits && tt_nonce_before(dsv41_wave_nonce(nonce, tt_nonce_add(nonce, n - 1u), TT_DSV41_LAYER_WAVES - 1u),
                                     dsv41_hc_dot_free_wave(nonce, n, half));
    }
    return waits;
}

#if TT_DSV41_LOWLAT
// The fast track's leaves, kinds from 101 (next prefill holds 74 to 100, npf.h). A small batch's
// experts go as slices: a slice is TT_DSV41_XSLICE_HIDDEN of an expert's hidden units, their gate and up rows and their
// down columns, so a tile that holds one makes a partial of the expert's output with no other tile's hidden.
#define TT_DSV41_XSLICE_K_TILES 4u
#define TT_DSV41_XSLICE_HIDDEN (TT_DSV41_XSLICE_K_TILES * TT_MVMUL_TILE_DIM)
#define TT_DSV41_XSLICE_TOKENS 8u
// The slice's down, the model's dim outputs by K = the slice's hidden: a section (TT_STRIP_SECTIONS) is a Dst pass
// of TT_DSV41_XSLICE_PASS_TILES output tiles, 8 FP32 rows each, and a SrcA bank is one K chunk of 4 neighbouring
// output tiles, so a bank's MVMULs each write another tile's rows and no rows meet twice within 8 MVMULs
// (dsv41_xslice_down_tile): one chain, no fold.
#define TT_DSV41_XSLICE_PASS_TILES 64u
#define TT_DSV41_XSLICE_DOWN_TILES (TT_DSV41_GATE_UP_K_TILES * TT_DSV41_XSLICE_K_TILES)
#define TT_DSV41_XSLICE_DOWN_BYTES (TT_DSV41_XSLICE_DOWN_TILES * TT_MVMUL_BFP4_TILE_BYTES)
static_assert(TT_DSV41_XSLICE_PASS_TILES * TT_DSV41_XSLICE_K_TILES == TT_STRIP_SECTION_TILES &&
                  TT_DSV41_GATE_UP_K_TILES % TT_DSV41_XSLICE_PASS_TILES == 0u &&
                  TT_DSV41_EXPERT_INTER % TT_DSV41_XSLICE_HIDDEN == 0u,
              "a slice's down in whole sections of a Dst pass each, an expert in whole slices");
// The weight tile of output tile `t`'s K chunk `c` in the slice's down: a pass's output tiles go in groups of 4,
// two groups' banks in turn, a K chunk a bank.
constexpr uint32_t dsv41_xslice_down_tile(uint32_t t, uint32_t c) {
    const uint32_t group = t % TT_DSV41_XSLICE_PASS_TILES / 4u;
    const uint32_t bank = group / 2u * 8u + c * 2u + group % 2u;
    return t / TT_DSV41_XSLICE_PASS_TILES * TT_STRIP_SECTION_TILES + bank * 4u + t % 4u;
}
// The slice's down alone on one tile (TT_EP32_KIND_DSV41_XSLICE_DOWN), `passes` times: the weights at weights_addr
// (TT_DSV41_XSLICE_DOWN_BYTES in L1), the hidden of `tokens` tokens (1 to TT_DSV41_XSLICE_TOKENS) at hidden_addr as a
// token block of K = the slice's hidden (TT_EP32_INPUT_BLOCKS), the partial to output_addr as [output tile][token][16]
// FP32, a pass's cycles to cycles_addr.
#define TT_EP32_KIND_DSV41_XSLICE_DOWN 101u
struct TtDsv41XsliceDownJob {
    uint32_t nonce;
    uint32_t start;
    uint32_t kind;
    uint32_t passes;
    uint32_t tokens;
    uint32_t weights_addr;
    uint32_t hidden_addr;
    uint32_t output_addr;
    uint32_t cycles_addr;
};
static_assert(TT_EP32_JOB_HEADER_OK(TtDsv41XsliceDownJob));

// A slice's strips in the order a tile takes them: its hidden's K chunks' gate and up strips in turn (gate u, up u),
// then its down's sections. Strip k's bytes and its place in the slice.
#define TT_DSV41_XSLICE_DOWN_SECTIONS (TT_DSV41_XSLICE_DOWN_TILES / TT_STRIP_SECTION_TILES)
#define TT_DSV41_XSLICE_DOWN_SECTION_BYTES (TT_STRIP_SECTION_TILES * TT_MVMUL_BFP4_TILE_BYTES)
#define TT_DSV41_XSLICE_STRIPS (2u * TT_DSV41_XSLICE_K_TILES + TT_DSV41_XSLICE_DOWN_SECTIONS)
#define TT_DSV41_XSLICE_BYTES (2u * TT_DSV41_XSLICE_K_TILES * TT_DSV41_GATE_UP_STRIP_BYTES + TT_DSV41_XSLICE_DOWN_BYTES)
constexpr uint32_t dsv41_xslice_strip_bytes(uint32_t k) {
    return k < 2u * TT_DSV41_XSLICE_K_TILES ? TT_DSV41_GATE_UP_STRIP_BYTES : TT_DSV41_XSLICE_DOWN_SECTION_BYTES;
}
constexpr uint32_t dsv41_xslice_strip_at(uint32_t k) {
    constexpr uint32_t gate_up = 2u * TT_DSV41_XSLICE_K_TILES;
    return k < gate_up ? k * TT_DSV41_GATE_UP_STRIP_BYTES
                       : gate_up * TT_DSV41_GATE_UP_STRIP_BYTES + (k - gate_up) * TT_DSV41_XSLICE_DOWN_SECTION_BYTES;
}
// In DRAM a slice's strips go round the channels, strip k on channel (channel + k) mod 8, so any deal of slices to
// tiles loads the channels alike: a slice's slot on every channel, strip k at k / 8 gate and up strips into it.
#define TT_DSV41_XSLICE_SLOT_BYTES                                                                                     \
    ((TT_DSV41_XSLICE_STRIPS + TT_BH_DRAM_CHANNELS - 1u) / TT_BH_DRAM_CHANNELS * TT_DSV41_GATE_UP_STRIP_BYTES)
constexpr uint32_t dsv41_xslice_strip_slot_at(uint32_t k) {
    return k / TT_BH_DRAM_CHANNELS * TT_DSV41_GATE_UP_STRIP_BYTES;
}
static_assert(TT_DSV41_GATE_UP_STRIP_BYTES % 64u == 0u && TT_DSV41_XSLICE_DOWN_SECTION_BYTES % 64u == 0u &&
                  TT_DSV41_XSLICE_DOWN_SECTION_BYTES <= TT_DSV41_GATE_UP_STRIP_BYTES,
              "a slice's strips land from DRAM at 64 B, each within a gate strip's bytes of its slot");
// A slice's pass on one tile (TT_EP32_KIND_DSV41_XSLICE), `passes` times: its strips from the slot at dram_addr,
// channel `channel` on, each channel through its endpoint (2 bits a channel of `endpoints`), `flight` at once, into
// slice_addr (TT_DSV41_XSLICE_BYTES; with a flight of 0 they are there already), each used as it lands: gate and up
// against the token block at tokens_addr (TT_DSV41_TOKEN_BLOCK_BYTES, the first `tokens` tokens the slice's rows, 1
// to TT_DSV41_XSLICE_TOKENS), their SwiGLU under the tokens' scales (16 F32 at scales_addr) to the hidden block at
// hidden_addr, through the two tiles at gate_addr, then the down (TtDsv41XsliceDownJob's) to output_addr. The last
// pass's cycles to cycles_addr: the pass, and of it the waits for strips.
#define TT_EP32_KIND_DSV41_XSLICE 102u
struct TtDsv41XsliceJob {
    uint32_t nonce;
    uint32_t start;
    uint32_t kind;
    uint32_t passes;
    uint32_t tokens;
    uint32_t flight;
    uint32_t channel;
    uint32_t endpoints;
    uint32_t dram_addr;
    uint32_t slice_addr;
    uint32_t tokens_addr;
    uint32_t scales_addr;
    uint32_t gate_addr;
    uint32_t hidden_addr;
    uint32_t output_addr;
    uint32_t cycles_addr;
};
static_assert(TT_EP32_JOB_HEADER_OK(TtDsv41XsliceJob));
#define TT_DSV41_XSLICE_MAX_FLIGHT 8u

// The chip's xslice engine. A layer's rows lie in every xslice
// tile, a slot a row: the row (TT_DSV41_ROW_BYTES) and its tail, the layer's nonce once the row is in, the row's
// scale (TtDsv41SlotTail's) and its route, 6 experts and their weights in rank order.
#define TT_DSV41_XSLICE_ROWS 32u
// The farm's rows of a block of one wave: its first TT_DSV41_XSLICE_ROWS block rows. A row past them is dead: no
// owner sends it, no ring's sum comes back for it, and its FFN is the shared expert's y alone.
constexpr bool dsv41_farm_takes(uint32_t block_row) {
    return block_row < TT_DSV41_XSLICE_ROWS;
}
constexpr uint32_t dsv41_farm_rows(uint32_t block_rows) {
    return block_rows < TT_DSV41_XSLICE_ROWS ? block_rows : TT_DSV41_XSLICE_ROWS;
}
struct TtDsv41XsliceTail {
    float scale;
    uint16_t experts[TT_DSV41_TOP_K];
    float weights[TT_DSV41_TOP_K];
    uint32_t reserved[5];
    // Last: a slot written in one piece (the farm's cast) shows it once the row and the tail before it are in.
    uint32_t nonce;
};
static_assert(sizeof(TtDsv41XsliceTail) == 64u && __builtin_offsetof(TtDsv41XsliceTail, nonce) == 60u);
#define TT_DSV41_XSLICE_ROW_SLOT_BYTES (TT_DSV41_ROW_BYTES + uint32_t(sizeof(TtDsv41XsliceTail)))
// A token's partial of one xslice, and a row's sum of its 6: the model's dim FP32.
#define TT_DSV41_XSLICE_PARTIAL_BYTES (TT_DSV41_DIM * 4u)
// An xslice tile's layer (TT_EP32_KIND_DSV41_XSLICE_TILE): once the `rows` rows' tails at rows_addr show the nonce
// it takes, of the experts they name in id order, each whose index is `tile` modulo `tiles` (every tile finds the
// same list, so none is told): the expert's rows re-laid into the token block at tokens_addr, its slice read from
// expert e's slot (dram_addr + e * TT_DSV41_XSLICE_SLOT_BYTES, channel e mod 8 on; TtDsv41XsliceJob's reads and
// pass), each token's partial a run of its own at output_addr, written to its row's summer (row r's coordinate the
// word r at summers_addr) at sum_slots_addr + s * TT_DSV41_XSLICE_PARTIAL_BYTES there, s = (r mod summer_rows) * 6 +
// the rank, then the nonce to the flag at sum_flags_addr + s * 16. An expert of more than TT_DSV41_XSLICE_TOKENS
// rows fails TT_EP32_ERROR_EXPERT_PAIRS. Wall clocks to stamps_addr: the start, the rows in, the layer's end, and
// the tile's slices.
#define TT_EP32_KIND_DSV41_XSLICE_TILE 103u
struct TtDsv41XsliceTileJob {
    uint32_t nonce;
    uint32_t start;
    uint32_t kind;
    uint32_t rows;
    uint32_t tiles;
    uint32_t tile;
    uint32_t flight;
    uint32_t endpoints;
    uint32_t dram_addr;
    uint32_t rows_addr;
    uint32_t slice_addr;
    uint32_t tokens_addr;
    uint32_t gate_addr;
    uint32_t hidden_addr;
    uint32_t output_addr;
    uint32_t summers_addr;
    uint32_t summer_rows;
    uint32_t sum_slots_addr;
    uint32_t sum_flags_addr;
    uint32_t stamps_addr;
};
static_assert(TT_EP32_JOB_HEADER_OK(TtDsv41XsliceTileJob));
// A summer's layer (TT_EP32_KIND_DSV41_XSLICE_SUM): each of its `rows` rows, once its 6 ranks' flags at flags_addr
// show the nonce, as its partials at slots_addr ([row][rank]) times the row's weights (6 F32 a row at weights_addr)
// added in rank order in FP32, to out_addr. Wall clocks to stamps_addr: the start, the last row's flags in, the end.
#define TT_EP32_KIND_DSV41_XSLICE_SUM 104u
struct TtDsv41XsliceSumJob {
    uint32_t nonce;
    uint32_t start;
    uint32_t kind;
    uint32_t rows;
    uint32_t slots_addr;
    uint32_t flags_addr;
    uint32_t weights_addr;
    uint32_t out_addr;
    uint32_t stamps_addr;
};
static_assert(TT_EP32_JOB_HEADER_OK(TtDsv41XsliceSumJob));

// The farm: a block alone runs the dense chain (an unrouted launch, its
// members' job TT_DSV41_UNROUTED_FARM) and its rows' routed experts run as xslices on the Galaxy's other chips,
// numbered by their places: chip c of TT_DSV41_BLOCK_CHIPS on is at position c % 4 of ring (c - TT_DSV41_BLOCK_CHIPS)
// / 4. An owner sends each row once to every farm chip (a row piece; its picks word under TT_DSV41_OWNER_PICKS_FARM),
// whose landers cast it with its tail (TtDsv41XsliceTail) to the chip's farm tiles at the block row's slot from
// TT_DSV41_FARM_ROWS_ADDR. A chip's xslice tiles (TT_EP32_KIND_DSV41_FARM_TILE) deal themselves the layer's touched
// experts' slices on the chip (dsv41_farm_slices) and write each row's partial of a slice to the row's summer of the
// chip (TT_EP32_KIND_DSV41_FARM_SUM, TT_DSV41_FARM_SUM_ROWS block rows each), which weights and adds the row's terms,
// FP32, and sends the sum in TT_DSV41_FARM_PARTS pieces (TT_DSV41_PIECE_FARM) to the row's ring summer
// (TT_EP32_KIND_DSV41_FARM_RING, TT_DSV41_FARM_RING_ROWS rows each, ring summer g on the ring's chip g % 4), which
// adds the ring's 4 chips', rounds the sum to BF16 and sends its 8 slices as column pieces to the block's chips, the
// piece's rank the ring and its weight 1: the block's landers and summers take them as a routed launch's 6 ranks.
#define TT_DSV41_FARM_RING_CHIPS 4u
#define TT_DSV41_FARM_RING_ROWS 2u
static_assert(TT_DSV41_FARM_RING_ROWS <= TT_DSV41_COLUMN_PIECE_ROWS, "a ring summer's rows are a column piece's");
#define TT_DSV41_FARM_RINGS ((TT_EP32_CHIPS - TT_DSV41_BLOCK_CHIPS) / TT_DSV41_FARM_RING_CHIPS)
static_assert(TT_DSV41_FARM_RINGS == TT_DSV41_TOP_K, "a ring's sum is a rank of the block's summers");
#define TT_DSV41_FARM_CHIPS_MASK (~((1u << TT_DSV41_BLOCK_CHIPS) - 1u))
constexpr uint32_t dsv41_farm_ring(uint32_t chip) {
    return (chip - TT_DSV41_BLOCK_CHIPS) / TT_DSV41_FARM_RING_CHIPS;
}
constexpr uint32_t dsv41_farm_chip(uint32_t ring, uint32_t position) {
    return TT_DSV41_BLOCK_CHIPS + ring * TT_DSV41_FARM_RING_CHIPS + position;
}
// The farm's places: an expert's TT_DSV41_XSLICES xslices over the farm's chips, slice q of expert e on farm chip
// (q + 9 e) mod TT_DSV41_FARM_CHIPS (a chip's index among the farm's: its chip less TT_DSV41_BLOCK_CHIPS), so a chip
// holds one or two of an expert's, its j-th dsv41_farm_slice, and half the experts' two whatever the chip. In a
// farm chip's DRAM expert e's j-th slice of a layer slot is slot dsv41_farm_slot (TT_DSV41_XSLICE_SLOT_BYTES a slot
// from the layer slot's base, dsv41_farm_layer_dram, on every channel, its strips from channel (e + j) mod 8 on).
#define TT_DSV41_FARM_CHIPS (TT_EP32_CHIPS - TT_DSV41_BLOCK_CHIPS)
#define TT_DSV41_XSLICES (TT_DSV41_EXPERT_INTER / TT_DSV41_XSLICE_HIDDEN)
static_assert(TT_DSV41_XSLICES > TT_DSV41_FARM_CHIPS && TT_DSV41_XSLICES <= 2u * TT_DSV41_FARM_CHIPS);
constexpr uint32_t dsv41_farm_slice(uint32_t farm_chip, uint32_t e, uint32_t j) {
    return (farm_chip + (TT_DSV41_FARM_CHIPS - 9u) * e) % TT_DSV41_FARM_CHIPS + j * TT_DSV41_FARM_CHIPS;
}
constexpr uint32_t dsv41_farm_slices(uint32_t farm_chip, uint32_t e) {
    return dsv41_farm_slice(farm_chip, e, 1u) < TT_DSV41_XSLICES ? 2u : 1u;
}
constexpr uint32_t dsv41_farm_slot(uint32_t e, uint32_t j) {
    return 2u * e + j;
}
// A layer slot's slices in a farm chip's DRAM, the map's layer slots (the backbone's, then the drafter's stages')
// TT_DSV41_FARM_LAYER_BYTES apart on every channel: the first below the span where a chip holds Engram's tables,
// one at that span's end (Engram's x sections' on a chip that asks a lookup) and the rest from the layer weights'
// base, so a farm chip can hold its buckets where a block chip does and its mark where a load's is, under the
// weights' base (dsv41_dram_signature).
#define TT_DSV41_FARM_LAYER_BYTES (dsv41_farm_slot(TT_DSV41_EXPERTS, 0u) * TT_DSV41_XSLICE_SLOT_BYTES)
#define TT_DSV41_FARM_LOW_LAYERS (TT_DSV41_ENGRAM_TABLE_DRAM_ADDR / TT_DSV41_FARM_LAYER_BYTES)
#define TT_DSV41_FARM_HIGH_DRAM_ADDR 0xA0000000u
constexpr uint32_t dsv41_farm_layer_dram(uint32_t slot) {
    return slot < TT_DSV41_FARM_LOW_LAYERS ? slot * TT_DSV41_FARM_LAYER_BYTES
           : slot == TT_DSV41_FARM_LOW_LAYERS
               ? TT_DSV41_ENGRAM_X_DRAM_ADDR
               : TT_DSV41_FARM_HIGH_DRAM_ADDR + (slot - TT_DSV41_FARM_LOW_LAYERS - 1u) * TT_DSV41_FARM_LAYER_BYTES;
}
// The farm's mark's line, a load's (dsv41_dram_signature): no slot's slices lie over it.
#define TT_DSV41_FARM_MARK_DRAM_ADDR (TT_DSV41_FARM_HIGH_DRAM_ADDR - 64u)
static_assert(TT_DSV41_FARM_LAYER_BYTES % 64u == 0u && TT_DSV41_FARM_LOW_LAYERS + 1u < TT_DSV41_TABLE_LAYERS &&
                  dsv41_farm_layer_dram(TT_DSV41_FARM_LOW_LAYERS - 1u) + TT_DSV41_FARM_LAYER_BYTES <=
                      TT_DSV41_ENGRAM_TABLE_DRAM_ADDR &&
                  dsv41_farm_layer_dram(TT_DSV41_FARM_LOW_LAYERS) + TT_DSV41_FARM_LAYER_BYTES <=
                      TT_DSV41_FARM_MARK_DRAM_ADDR &&
                  uint64_t(dsv41_farm_layer_dram(TT_DSV41_TABLE_LAYERS - 1u)) + TT_DSV41_FARM_LAYER_BYTES <=
                      TT_BH_DRAM_CHANNEL_BYTES,
              "every layer slot's slices in a channel, clear of Engram's tables and of the mark");
// A farm tile's L1 from the input area: an xslice tile's slice, token block, gate tiles, hidden block and partials,
// then every farm tile's rows (the cast's) and its stamps, TT_DSV41_FARM_STAMP_WORDS words a layer of the last
// TT_DSV41_FARM_STAMPS.
#define TT_DSV41_FARM_SLICE_ADDR TT_EP32_INPUT_ADDR
#define TT_DSV41_FARM_TOKENS_ADDR (TT_DSV41_FARM_SLICE_ADDR + TT_DSV41_XSLICE_BYTES)
#define TT_DSV41_FARM_GATE_ADDR (TT_DSV41_FARM_TOKENS_ADDR + TT_DSV41_TOKEN_BLOCK_BYTES)
#define TT_DSV41_FARM_HIDDEN_ADDR (TT_DSV41_FARM_GATE_ADDR + 2u * TT_DSV41_TILE_BYTES)
#define TT_DSV41_FARM_OUTPUT_ADDR (TT_DSV41_FARM_HIDDEN_ADDR + TT_EP32_TOKEN_BLOCK_BYTES(TT_DSV41_XSLICE_K_TILES))
#define TT_DSV41_FARM_ROWS_ADDR (TT_DSV41_FARM_OUTPUT_ADDR + TT_DSV41_XSLICE_TOKENS * TT_DSV41_XSLICE_PARTIAL_BYTES)
#define TT_DSV41_FARM_STAMPS 16u
#define TT_DSV41_FARM_STAMP_WORDS 8u
#define TT_DSV41_FARM_STAMPS_ADDR (TT_DSV41_FARM_ROWS_ADDR + TT_DSV41_XSLICE_ROWS * TT_DSV41_XSLICE_ROW_SLOT_BYTES)
// A summer's progress line, for a launch that does not end: its layer, its stage in it (0 waiting, 1 sending), 1 on
// a ring summer, and the flags a ring summer has seen.
#define TT_DSV41_FARM_PROGRESS_ADDR (TT_DSV41_FARM_STAMPS_ADDR + TT_DSV41_FARM_STAMPS * TT_DSV41_FARM_STAMP_WORDS * 4u)
constexpr uint32_t dsv41_farm_row(uint32_t row) {
    return TT_DSV41_FARM_ROWS_ADDR + row * TT_DSV41_XSLICE_ROW_SLOT_BYTES;
}
constexpr uint32_t dsv41_farm_tail(uint32_t row) {
    return dsv41_farm_row(row) + TT_DSV41_ROW_BYTES;
}
// The layer's tails in row order on every farm tile. A lander writes a row's whole slot to the row's chip summer
// alone and its tail to the chip's first summer's table, which casts the table to the chip's farm tiles once it is
// whole; an xslice tile reads the rows of its slices from their chip summers.
// A row and its tail come apart, by the row piece's rank (TtDsv41PieceHeader): an owner sends a row as it has it,
// ahead of its route (TT_DSV41_FARM_PIECE_ROW: the slot's tail takes the layer's nonce alone, the row's mark), and
// its users' tails as one piece once every route of the layer is in (TT_DSV41_FARM_PIECE_TAILS: `user` tails in user
// order, a TtDsv41XsliceTail each, to the table alone). A tile and a summer take a row's route and scale from the
// table.
#define TT_DSV41_FARM_PIECE_ROW 1u
#define TT_DSV41_FARM_PIECE_TAILS 2u
#define TT_DSV41_FARM_TABLE_ADDR ((TT_DSV41_FARM_PROGRESS_ADDR + 16u + 63u) & ~63u)
#define TT_DSV41_FARM_TABLE_BYTES (TT_DSV41_XSLICE_ROWS * 64u)
constexpr uint32_t dsv41_farm_table(uint32_t row) {
    return TT_DSV41_FARM_TABLE_ADDR + row * 64u;
}
// The farm's deal, an xslice tile's: a unit is a token group (TtDsv41FarmTileJob unit_tokens of an expert's rows of
// the layer, in row order) of one of the chip's slices of the expert, and the units go to the tiles by group, then
// expert, then slice. The guess, the host's at the load: the units each expert is expected to have in a layer, 4 bits
// an expert, a layer slot (layer % TT_DSV41_FARM_GUESS_LAYERS). A layer's first `tiles` guessed units are read
// ahead, each by the tile of its index, into L1 before the layer's rows (their keys at TT_DSV41_FARM_HELD_ADDR);
// TT_DSV41_FARM_COUNTS_ADDR holds the layer's rows an expert, a byte each.
#define TT_DSV41_FARM_GUESS_LAYERS 64u
#define TT_DSV41_FARM_SET_WORDS ((TT_DSV41_EXPERTS + 31u) / 32u)
#define TT_DSV41_FARM_GUESS_WORDS (TT_DSV41_EXPERTS / 8u)
#define TT_DSV41_FARM_GUESS_UNITS 15u
#define TT_DSV41_FARM_MAX_TILES 128u
#define TT_DSV41_FARM_GUESS_ADDR (TT_DSV41_FARM_TABLE_ADDR + TT_DSV41_FARM_TABLE_BYTES)
#define TT_DSV41_FARM_GUESS_BYTES (TT_DSV41_FARM_GUESS_LAYERS * TT_DSV41_FARM_GUESS_WORDS * 4u)
#define TT_DSV41_FARM_COUNTS_ADDR (TT_DSV41_FARM_GUESS_ADDR + TT_DSV41_FARM_GUESS_BYTES)
#define TT_DSV41_FARM_HELD_ADDR (TT_DSV41_FARM_COUNTS_ADDR + TT_DSV41_EXPERTS)
constexpr uint32_t dsv41_farm_guess(uint32_t layer) {
    return TT_DSV41_FARM_GUESS_ADDR + layer % TT_DSV41_FARM_GUESS_LAYERS * TT_DSV41_FARM_GUESS_WORDS * 4u;
}
static_assert(TT_DSV41_FARM_ROWS_ADDR % 64u == 0u && TT_DSV41_XSLICE_ROW_SLOT_BYTES % 64u == 0u &&
                  TT_DSV41_FARM_HELD_ADDR + 2u * TT_DSV41_FARM_MAX_TILES <= TT_EP32_OUTPUT_END &&
                  TT_DSV41_FARM_TABLE_BYTES <= TT_NOC_PACKET_BYTES && TT_DSV41_EXPERTS % 32u == 0u,
              "a farm tile's rows, stamps, tails, guess and deal in its L1");
// A row's partial of a chip as it goes to its ring summer: FP32, in TT_DSV41_FARM_PARTS parts a piece each. A ring's
// sum of a row as it goes to the block: BF16.
#define TT_DSV41_FARM_PARTS 4u
#define TT_DSV41_FARM_PART_BYTES (TT_DSV41_XSLICE_PARTIAL_BYTES / TT_DSV41_FARM_PARTS)
#define TT_DSV41_FARM_ROW_BYTES (TT_DSV41_DIM * 2u)
static_assert(TT_DSV41_FARM_PART_BYTES <= TT_DSV41_ROW_BYTES && TT_DSV41_FARM_PART_BYTES % 64u == 0u);
#define TT_DSV41_PIECE_FARM 25u
// A kv piece (attention by heads; TtDsv41Ag8Header, piece the sender's repacker's index): its row group's rows' kv
// of the sender's place and q_a sums of squares there, TT_DSV41_KV_SLOT_BYTES a row as a q piece carries them, to the
// other chips of its block on the AG8's route set, each row's to its attention member there.
#define TT_DSV41_PIECE_KV 26u
// A top piece (attention by heads): a home collect's top of its row (TT_DSV41_SELECT_TOP positions) and its line (the
// layer its first word), its piece the block row, down the AG8 to the block's other chips: landed at the row's
// attention member there (dsv41_attend_top, past the row's q piece, a line a unit staged after it), which hands its
// units their slices as the home's collect does its own chip's.
#define TT_DSV41_PIECE_TOP 27u
#define TT_DSV41_TOP_PIECE_BYTES (4u * TT_DSV41_SELECT_TOP + 16u)
constexpr uint32_t dsv41_attend_top = dsv41_attend_q(0u) + TT_DSV41_Q_PIECE_BYTES;
static_assert(dsv41_attend_top % 16u == 0u &&
              dsv41_attend_top + TT_DSV41_TOP_PIECE_BYTES + 16u * TT_DSV41_ROW_UNITS <= TT_DSV41_UNIT_Q_ADDR &&
              TT_DSV41_TOP_PIECE_BYTES <= TT_DSV41_PIECE_HEADER_AT);
// A made piece (attention by heads): a compress job's new main KV entries of its user as it packed them (a slot of
// TT_DSV41_COMPRESS_ENTRY_BYTES a row of the user, its TtDsv41MadeLine in the last slot's slack), its piece the user
// among its home chip's, down the AG8 to the block's other chips. A user's main KV lies at one page table on every
// chip of its block (a row's entry is its home's on each), so the hub's lander there writes the entries to its chip's
// copy and then, the writes acknowledged, the layer to line `user` (dsv41_attend_made) of the attention members of
// that home's rows from the user on: a member hands its units their top's slices once its run's users' lines through
// its own show the layer.
#define TT_DSV41_PIECE_MADE 28u
struct TtDsv41MadeLine {
    uint32_t entry; // the first new entry
    uint32_t keys;
    uint32_t page[2]; // the page table's words of the first and the last new entry
};
constexpr uint32_t dsv41_made_piece_bytes(uint32_t user_rows) {
    return user_rows * TT_DSV41_COMPRESS_ENTRY_BYTES;
}
constexpr uint32_t dsv41_attend_made(uint32_t user) {
    return dsv41_attend_top + TT_DSV41_TOP_PIECE_BYTES + 16u * (TT_DSV41_ROW_UNITS + user);
}
static_assert(dsv41_attend_made(TT_DSV41_MAX_CHIP_USERS) <= TT_DSV41_UNIT_Q_ADDR &&
                  sizeof(TtDsv41MadeLine) <= TT_DSV41_COMPRESS_ENTRY_BYTES - TT_DSV41_KV_ENTRY_BYTES &&
                  dsv41_made_piece_bytes(TT_DSV41_MAX_USER_ROWS) <= TT_DSV41_PIECE_HEADER_AT &&
                  TT_DSV41_MAX_USER_ROWS <= TT_DSV41_KV_PAGE_ENTRIES,
              "a member's made lines under its units' q; the line in an entry slot's slack; a user's new entries on "
              "two pages at most");
// An entries piece (a turn over a block's chips): a half of its run's last row's append
// tile (a block's chunks' exponent lines, then their datums, block by block), the run's rows its rows 0 on, down the
// AG8 to the block's other chips, its piece dsv41_turn_piece: the half, the window slot of the run's first row and
// its layer's ring among its user's. A chip at a later place lands the rows in its own copy of that ring (its first
// user's) and then writes the layer to the half's flag at its attention members (dsv41_turn_flag, in a run's
// pulled entries' area past a pair's one earlier user), each of which reads its window once every half its entry
// waits for is in. A chip at an earlier place drops the piece: its rows still see the slots' held positions.
#define TT_DSV41_PIECE_ENTRIES 29u
#define TT_DSV41_TURN_HALVES 2u
#define TT_DSV41_TURN_HALF_BYTES (TT_DSV41_ATTN_TILE_BYTES / TT_DSV41_TURN_HALVES)
#define TT_DSV41_TURN_ROWS 8u
constexpr uint32_t dsv41_turn_piece(uint32_t ring, uint32_t slot) {
    return (ring * TT_DSV41_WINDOW_SLOTS + slot) * TT_DSV41_TURN_HALVES;
}
constexpr uint32_t dsv41_turn_flag(uint32_t place, uint32_t half) {
    return dsv41_run_entries(TT_DSV41_STEP_USER_ROWS, 1u) + (place * TT_DSV41_TURN_HALVES + half) * 16u;
}
static_assert(TT_DSV41_TURN_HALF_BYTES <= TT_DSV41_PIECE_HEADER_AT && TT_DSV41_TURN_HALF_BYTES % 64u == 0u &&
                  TT_DSV41_ATTN_BLOCKS % TT_DSV41_TURN_HALVES == 0u &&
                  TT_DSV41_TURN_ROWS == 2u * TT_DSV41_STEP_USER_ROWS &&
                  TT_DSV41_WINDOW_SLOTS % TT_DSV41_TURN_ROWS == 0u &&
                  dsv41_turn_flag(TT_DSV41_BLOCK_CHIPS, 0u) <= TT_DSV41_RUN_ENTRIES_END &&
                  TT_DSV41_TURN_HALVES * TT_DSV41_AG8_HOPS <= TT_DSV41_SHARED_TILES * TT_DSV41_AG8_HOPS,
              "a half of a tile in a piece; a run's rows half a window tile; the flags in the pulled entries' area");
// A turn's made pieces (TT_DSV41_PIECE_MADE off attention by heads): a turn's compress job's new entries land in the
// copy of its stream's main KV on every other chip of its block, at one page table on them all. At a later place the
// layer is then written to the word of the sender's place and chip user among the made flags at the chip's first
// user's compressor scanner (dsv41_turn_made_flags: its key writer's flags of its last place's last pieces, which no
// run of TT_DSV41_TURN_USERS users sends). A row's units poll them with their run's compress jobs' lines: its gather
// in a layer whose compressors run waits for its earlier places' (dsv41_turn_made_in).
#define TT_DSV41_TURN_USERS (TT_DSV41_TURN_ROWS / TT_DSV41_STEP_USER_ROWS)
#define TT_DSV41_TURN_MADE_BYTES 64u
constexpr uint32_t dsv41_turn_made_flags(uint32_t user_rows) {
    return dsv41_keys_flag(user_rows, TT_DSV41_BLOCK_CHIPS - 1u, TT_DSV41_KEYS_PIECES - TT_DSV41_TURN_MADE_BYTES / 16u);
}
constexpr uint32_t dsv41_turn_made_word(uint32_t place, uint32_t user) {
    return (place * TT_DSV41_TURN_USERS + user) * 4u;
}
static_assert(dsv41_turn_made_word(TT_DSV41_BLOCK_CHIPS, 0u) <= TT_DSV41_TURN_MADE_BYTES &&
                  2u * TT_DSV41_TURN_USERS + TT_DSV41_TURN_MADE_BYTES / 16u <= TT_DSV41_KEYS_PIECES &&
                  dsv41_keys_pieces(TT_DSV41_STEP_USER_ROWS) == TT_DSV41_KEYS_PIECES,
              "a turn's made flags a word a place's user, in key writer's flags its runs' pieces leave free");
// A farm piece's header: the layer's nonce, the block row, the part, and the sending chip's position in its ring.
struct TtDsv41FarmHeader {
    uint32_t nonce;
    uint32_t row;
    uint32_t part;
    uint32_t term;
    uint32_t reserved[4];
};
static_assert(sizeof(TtDsv41FarmHeader) == 32u);
// A summer's stages (a header and tail a piece of a layer), its producer's lines (a pump's claim and credit lines) and
// the line its local flags are written from, under the cast's rows.
#define TT_DSV41_FARM_PIECES 8u
#define TT_DSV41_FARM_STAGES_ADDR (TT_DSV41_FARM_ROWS_ADDR - 0x1000u)
#define TT_DSV41_FARM_LINES_ADDR (TT_DSV41_FARM_STAGES_ADDR + TT_DSV41_FARM_PIECES * TT_DSV41_PIECE_STAGE_BYTES)
#define TT_DSV41_FARM_FLAG_STAGE_ADDR (TT_DSV41_FARM_LINES_ADDR + TT_EP32_PUMP_NEXT * 32u)
static_assert(TT_DSV41_FARM_FLAG_STAGE_ADDR + 16u <= TT_DSV41_FARM_ROWS_ADDR);
// A chip summer's L1: its rows' terms' partials (TT_DSV41_XSLICE_PARTIAL_BYTES, FP32; term 2 k + j is rank k's
// j-th slice of the chip, dsv41_farm_slices) and their flags, its rows' sums (FP32), and zeros for a chunk of a
// term the chip has no slice of (TT_DSV41_FARM_ZERO_BYTES).
#define TT_DSV41_FARM_SUM_ROWS 2u
#define TT_DSV41_FARM_SUM_TERMS (2u * TT_DSV41_TOP_K)
#define TT_DSV41_FARM_ZERO_BYTES 4096u
#define TT_DSV41_FARM_SUM_SLOTS_ADDR TT_EP32_INPUT_ADDR
// A farm chip's lander's `summers` (TtDsv41LanderJob): its ring summers by ring summer, then its chip summers.
constexpr uint32_t dsv41_farm_lander_sum(uint32_t s) {
    return TT_DSV41_XSLICE_ROWS / TT_DSV41_FARM_RING_ROWS + s;
}
constexpr uint32_t dsv41_farm_sum_term(uint32_t row, uint32_t rank, uint32_t j) {
    return row * TT_DSV41_FARM_SUM_TERMS + 2u * rank + j;
}
constexpr uint32_t dsv41_farm_sum_slot(uint32_t term) {
    return TT_DSV41_FARM_SUM_SLOTS_ADDR + term * TT_DSV41_XSLICE_PARTIAL_BYTES;
}
#define TT_DSV41_FARM_SUM_FLAGS_ADDR dsv41_farm_sum_slot(TT_DSV41_FARM_SUM_ROWS *TT_DSV41_FARM_SUM_TERMS)
constexpr uint32_t dsv41_farm_sum_flag(uint32_t term) {
    return TT_DSV41_FARM_SUM_FLAGS_ADDR + term * 16u;
}
#define TT_DSV41_FARM_SUM_OUT_ADDR (dsv41_farm_sum_flag(TT_DSV41_FARM_SUM_ROWS * TT_DSV41_FARM_SUM_TERMS) + 128u)
#define TT_DSV41_FARM_SUM_ZERO_ADDR                                                                                    \
    (TT_DSV41_FARM_SUM_OUT_ADDR + TT_DSV41_FARM_SUM_ROWS * TT_DSV41_XSLICE_PARTIAL_BYTES)
static_assert(TT_DSV41_FARM_SUM_OUT_ADDR % 64u == 0u &&
              TT_DSV41_FARM_SUM_ZERO_ADDR + TT_DSV41_FARM_ZERO_BYTES <= TT_DSV41_FARM_STAGES_ADDR);
// A ring summer's L1: its rows' 4 chips' partials in parts and their flags, its rows' sums (BF16), and zeros.
#define TT_DSV41_FARM_RING_SLOTS_ADDR TT_EP32_INPUT_ADDR
constexpr uint32_t dsv41_farm_ring_part(uint32_t row, uint32_t term, uint32_t part) {
    return (row * TT_DSV41_FARM_RING_CHIPS + term) * TT_DSV41_FARM_PARTS + part;
}
constexpr uint32_t dsv41_farm_ring_slot(uint32_t row, uint32_t term, uint32_t part) {
    return TT_DSV41_FARM_RING_SLOTS_ADDR + dsv41_farm_ring_part(row, term, part) * TT_DSV41_FARM_PART_BYTES;
}
#define TT_DSV41_FARM_RING_FLAGS_ADDR dsv41_farm_ring_slot(TT_DSV41_FARM_RING_ROWS, 0u, 0u)
constexpr uint32_t dsv41_farm_ring_flag(uint32_t row, uint32_t term, uint32_t part) {
    return TT_DSV41_FARM_RING_FLAGS_ADDR + dsv41_farm_ring_part(row, term, part) * 16u;
}
#define TT_DSV41_FARM_RING_OUT_ADDR dsv41_farm_ring_flag(TT_DSV41_FARM_RING_ROWS, 0u, 0u)
#define TT_DSV41_FARM_RING_ZERO_ADDR (TT_DSV41_FARM_RING_OUT_ADDR + TT_DSV41_FARM_RING_ROWS * TT_DSV41_FARM_ROW_BYTES)
static_assert(TT_DSV41_FARM_RING_OUT_ADDR % 64u == 0u &&
              TT_DSV41_FARM_RING_ZERO_ADDR + TT_DSV41_FARM_ZERO_BYTES <= TT_DSV41_FARM_STAGES_ADDR);
// A farm job's steps (its `steps`, `first`, `layers` and `odd_layers`): one launch's layers [first, layers) under
// nonce + layer, or a looped launch's steps in turn (TT_DSV41_STEP_LOOP), step s's layers under the launch's nonce +
// s TT_DSV41_STEP_NONCES + layer, an odd step's [first, odd_layers) (a looped launch's kinds, dsv41_kind_of_step). The
// farm's tiles take a step from its rows' nonces: no edge, no go.
template<typename Job> constexpr uint32_t dsv41_farm_step_layers(const Job &job, uint32_t step) {
    return dsv41_kind_of_step(step) ? job.odd_layers : job.layers;
}
template<typename Job> constexpr bool dsv41_farm_steps_run(const Job &job) {
    return job.steps != 0u && job.first < job.layers && (job.steps == 1u || job.first < job.odd_layers);
}
// An xslice tile's job in the farm: its steps' layers (dsv41_farm_step_layers). Each layer, once the
// block's `rows` rows' tails show the nonce, it takes of the chip's slices of the experts they name (in expert order,
// an expert's one or two) each whose index is `tile` modulo `tiles`: the expert's rows re-laid TT_DSV41_XSLICE_TOKENS
// at a time, its slice read from its slot of the pass's layer slot (dsv41_farm_layer_dram of dsv41_pass_slot from
// `slot`, its step's kind's launch's, a slot a pass; TtDsv41XsliceJob's reads and pass), each
// token's partial written to its row's summer (`summers`, by chip summer) at its term, then its flag. Wall clocks a
// A unit the tile read ahead (TT_DSV41_FARM_GUESS_ADDR) and the rows touch is its own, from L1; the touched units no
// tile read ahead go in the deal's order to the tiles whose guess missed, in tile order, then to the others.
// With by_size (TT_DSV41_UNROUTED_DEAL_SIZE; units of TT_DSV41_XSLICE_TOKENS) they go by their tokens, the most
// first, and the others take them by their own unit's tokens, the fewest first: a tile's second unit is one of the
// layer's smallest behind one of its smallest. TT_DSV41_FARM_COUNTS_ADDR then holds an expert's units with its last
// unit's tokens from bit 4.
// Once its layer is done and ahead_wait cycles after the layer's rows, the tile reads the next layer's guessed unit.
// With `keep` the guess is the tile's own: a pass's units an expert as the tile counted them are the guess of the
// same pass of the next step of its kind (dsv41_farm_kept_guess), where the host's table is a pass's whatever its
// step.
// Wall clocks a layer to TT_DSV41_FARM_STAMPS_ADDR: the rows in, its units done, its work (dsv41_farm_work: its
// units, their tokens, whether its guess hit) and its cycles waiting for strips, reading and laying rows, passing
// (the waits in them), sending partials, and from the rows in to its first unit.
#define TT_EP32_KIND_DSV41_FARM_TILE 107u
constexpr uint32_t dsv41_farm_work(uint32_t units, uint32_t tokens, bool hit) {
    return units | tokens << 16 | uint32_t(hit) << 31;
}
struct TtDsv41FarmTileJob {
    uint32_t nonce;
    uint32_t start;
    uint32_t kind;
    uint32_t first;
    uint32_t layers;
    uint32_t rows;
    uint32_t tiles;
    uint32_t tile;
    uint32_t farm_chip;
    uint32_t flight;
    uint32_t endpoints;
    uint32_t slot[TT_DSV41_STEP_KINDS];
    uint32_t ahead_wait;
    uint32_t unit_tokens;
    uint32_t steps;
    uint32_t odd_layers;
    uint32_t by_size;
    uint32_t keep;
    uint16_t summers[TT_DSV41_XSLICE_ROWS / TT_DSV41_FARM_SUM_ROWS];
};
static_assert(TT_EP32_JOB_HEADER_OK(TtDsv41FarmTileJob) && sizeof(TtDsv41FarmTileJob) <= TT_EP32_JOB_BYTES);
// The guess's slot of a kept guess's pass: an odd step's passes past the even steps' `layers`.
constexpr uint32_t dsv41_farm_kept_guess(uint32_t layers, bool odd, uint32_t layer) {
    return odd ? layers + layer : layer;
}
// Whether a kept guess's passes have a slot each: a looped launch's two kinds' apart.
template<typename Job> constexpr bool dsv41_farm_keeps(const Job &job) {
    return job.layers + (job.steps == 1u ? 0u : job.odd_layers) <= TT_DSV41_FARM_GUESS_LAYERS;
}
// A chip summer's job: its steps' layers (dsv41_farm_step_layers), its `rows` block rows from first_row.
// Each layer, once a row's tail and its terms' flags show the nonce, the row's sum of the chip: its ranks' first
// slices' partials times the route's weights added in rank order, then the second slices' the same way (zeros for a
// rank without) and the two sums added. Its parts go to the row's ring summer: on chip ring_chip, pieces through
// `pumps`; on this chip (ring_chip == chip), written to it at ring_coord. `term` is the chip's position in its ring.
// The chip's first summer (table_tiles not 0) first casts the layer's table of table_rows tails to the chip's farm
// tiles (table_rect) once every tail in it shows the nonce.
// Wall clocks a layer to TT_DSV41_FARM_STAMPS_ADDR: the rows in, the sums made, the parts sent.
#define TT_EP32_KIND_DSV41_FARM_SUM 105u
struct TtDsv41FarmSumJob {
    uint32_t nonce;
    uint32_t start;
    uint32_t kind;
    uint32_t first;
    uint32_t layers;
    uint32_t first_row;
    uint32_t rows;
    uint32_t chip;
    uint32_t term;
    uint32_t ring_chip;
    uint32_t ring_coord;
    uint32_t table_rect;
    uint32_t table_tiles;
    uint32_t table_rows;
    uint32_t steps;
    uint32_t odd_layers;
    TtDsv41Pumps pumps;
};
static_assert(TT_EP32_JOB_HEADER_OK(TtDsv41FarmSumJob) && sizeof(TtDsv41FarmSumJob) <= TT_EP32_JOB_BYTES);
// A ring summer's job: each layer, once a row's 4 chips' parts' flags show the nonce, the row's sum of the ring (the
// chips' in position order, FP32, rounded to BF16), and its rows' sums' slices as column pieces of rank `rank` and
// weight 1 to the block's chips (block_chips, by place) through `pumps`. Wall clocks a layer to
// TT_DSV41_FARM_STAMPS_ADDR: the parts in, the sums made, the pieces sent.
#define TT_EP32_KIND_DSV41_FARM_RING 106u
struct TtDsv41FarmRingJob {
    uint32_t nonce;
    uint32_t start;
    uint32_t kind;
    uint32_t first;
    uint32_t layers;
    uint32_t first_row;
    uint32_t rows;
    uint32_t rank;
    uint32_t steps;
    uint32_t odd_layers;
    uint8_t block_chips[TT_DSV41_BLOCK_CHIPS];
    TtDsv41Pumps pumps;
};
static_assert(TT_EP32_JOB_HEADER_OK(TtDsv41FarmRingJob) && sizeof(TtDsv41FarmRingJob) <= TT_EP32_JOB_BYTES);
constexpr bool dsv41_xslice_kind(uint32_t kind) {
    return kind >= TT_EP32_KIND_DSV41_XSLICE_DOWN && kind <= TT_EP32_KIND_DSV41_FARM_TILE;
}

#endif
// Whether `kind` is one of DeepSeek V4.1's jobs, which run on the dsv41 firmware image.
constexpr bool dsv41_job_kind(uint32_t kind) {
    return kind == TT_EP32_KIND_DSV41_MOE ||
           (kind >= TT_EP32_KIND_DSV41_OWNER && kind <= TT_EP32_KIND_DSV41_HEAD_FILL) ||
           kind == TT_EP32_KIND_DSV41_RING_WRITE || kind == TT_EP32_KIND_DSV41_SFPU_GAP ||
#if TT_DSV41_LOWLAT
           kind == TT_EP32_KIND_DSV41_TILE_TEST || dsv41_xslice_kind(kind);
#else
           kind == TT_EP32_KIND_DSV41_TILE_TEST;
#endif
}
// Whether a member tile runs `kind`: its code is the image up to TT_DSV41_MEMBER_IMAGE_END, all a tile whose program
// holds only such jobs is loaded with.
constexpr bool dsv41_member_kind(uint32_t kind) {
    return kind == TT_EP32_KIND_DSV41_MOE;
}
// Whether an owner tile runs `kind`: its code is the image's owners' part, which a tile whose program holds such a
// job is loaded with at TT_DSV41_OWNER_PART_ADDR, beside the image up to TT_DSV41_IMAGE_END.
constexpr bool dsv41_owner_kind(uint32_t kind) {
    return kind == TT_EP32_KIND_DSV41_OWNER || kind == TT_EP32_KIND_DSV41_ENGRAM_OWNER ||
           kind == TT_EP32_KIND_DSV41_RING_WRITE;
}
// Whether only a bench launches `kind` (the leaf and study benches, the head's fill, the tile test): its code is the
// image's benches' part, which a tile whose program holds such a job is loaded with at TT_DSV41_BENCH_PART_ADDR,
// beside the image up to TT_DSV41_IMAGE_END.
constexpr bool dsv41_bench_kind(uint32_t kind) {
    return (kind >= TT_EP32_KIND_DSV41_MHC && kind <= TT_EP32_KIND_DSV41_ROUTER_REDUCE) ||
           (kind >= TT_EP32_KIND_DSV41_SHARED && kind <= TT_EP32_KIND_DSV41_SCAN) ||
           (kind >= TT_EP32_KIND_DSV41_KTH && kind <= TT_EP32_KIND_DSV41_ENGRAM_GATE) ||
           (kind >= TT_EP32_KIND_DSV41_LOGITS && kind <= TT_EP32_KIND_DSV41_HEAD_FILL) ||
#if TT_DSV41_LOWLAT
           kind == TT_EP32_KIND_DSV41_SFPU_GAP || kind == TT_EP32_KIND_DSV41_TILE_TEST || dsv41_xslice_kind(kind);
#else
           kind == TT_EP32_KIND_DSV41_SFPU_GAP || kind == TT_EP32_KIND_DSV41_TILE_TEST;
#endif
}
// A kind is one entry's: one numbered inside a range above would go to the benches' entry on a tile loaded without
// that part.
static_assert(!dsv41_bench_kind(TT_EP32_KIND_PUMP_HUB) && !dsv41_bench_kind(TT_EP32_KIND_DSV41_HUB) &&
                  !dsv41_bench_kind(TT_EP32_KIND_DSV41_ROUTER_TILE) && !dsv41_bench_kind(TT_EP32_KIND_DSV41_COMPRESS) &&
                  !dsv41_bench_kind(TT_EP32_KIND_DSV41_ENGRAM_FILL),
              "a tail kind (dsv41_tail_run's) is numbered inside dsv41_bench_kind's ranges");
static_assert(!dsv41_bench_kind(TT_EP32_KIND_DSV41_OWNER) && !dsv41_bench_kind(TT_EP32_KIND_DSV41_ENGRAM_OWNER) &&
                  !dsv41_bench_kind(TT_EP32_KIND_DSV41_RING_WRITE),
              "an owner kind (dsv41_owner_kind) is numbered inside dsv41_bench_kind's ranges");
static_assert(!dsv41_bench_kind(TT_EP32_KIND_DSV41_MOE),
              "the member's kind (dsv41_member_kind) is numbered inside dsv41_bench_kind's ranges");
// Whether `kind`'s tile holds data in its low L1 where a part of the image would lie (a hub's and a router tile's
// map from TT_DSV41_HUB_LANDER_ADDR to the program): its program holds no job of a part's kind.
constexpr bool dsv41_low_map_kind(uint32_t kind) {
    return kind == TT_EP32_KIND_DSV41_HUB || kind == TT_EP32_KIND_DSV41_ROUTER_TILE;
}

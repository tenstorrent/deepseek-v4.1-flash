// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// A served launch's route counts (tt-lab dsv41-step-bench --route-counts), host only:
// sums over a window of verifies of the rows every chip's dealer dealt its experts in each of a verify's passes
// (TtDsv41DealRows). A verify's rows are every seat's of the launch together, and a window's line holds sums and
// counts of verifies alone: nothing by request, user, seat, position or token.

#pragma once

#include "decode/dsv41.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

constexpr uint32_t dsv41_route_chips = TT_DSV41_EXPERTS / TT_DSV41_CHIP_EXPERTS;
constexpr uint32_t dsv41_route_pairs = TT_DSV41_CHIP_EXPERTS * (TT_DSV41_CHIP_EXPERTS - 1u) / 2u;
// The place of a chip's teams a < b among its pairs, in the order (0, 1), (0, 2) to (10, 11).
constexpr uint32_t dsv41_route_pair(uint32_t a, uint32_t b) {
    return a * (2u * TT_DSV41_CHIP_EXPERTS - a - 1u) / 2u + b - a - 1u;
}
static_assert(dsv41_route_pair(0u, 1u) == 0u &&
              dsv41_route_pair(TT_DSV41_CHIP_EXPERTS - 2u, TT_DSV41_CHIP_EXPERTS - 1u) + 1u == dsv41_route_pairs);

// A window of verifies of `passes` passes each. `rows` [pass][slot]: the rows a slot's expert took, summed. The rest
// count verifies: `touched` [pass][n] those with n experts with a row, `busy` [pass][chip][n] those with n of the
// chip's teams with a row and `busiest` [pass][n] with n on the pass's fullest chip, `together` [pass][chip][pair]
// those with a row on both teams of a pair (dsv41_route_pair). A team with a row is its expert's home unit: the units
// an expert's rows past one unit's take on other teams are not counted.
struct Dsv41RouteCounts {
    uint32_t passes = 0, verifies = 0;
    // The host's time reading the verifies from the chips, summed.
    double seconds = 0.0;
    std::vector<uint64_t> rows;
    std::vector<uint32_t> touched, busy, busiest, together;
};

inline Dsv41RouteCounts dsv41_route_counts(uint32_t passes) {
    constexpr size_t experts = TT_DSV41_EXPERTS, teams = TT_DSV41_CHIP_EXPERTS, chips = dsv41_route_chips;
    Dsv41RouteCounts counts;
    counts.passes = passes;
    counts.rows.resize(passes * experts);
    counts.touched.resize(passes * (experts + 1u));
    counts.busy.resize(passes * chips * (teams + 1u));
    counts.busiest.resize(passes * (teams + 1u));
    counts.together.resize(passes * chips * dsv41_route_pairs);
    return counts;
}

// Adds a verify's pass `pass` on chip `chip`, whose teams' experts took `rows`; returns the chip's teams with a row.
inline uint32_t dsv41_route_counts_add_chip(Dsv41RouteCounts &counts, uint32_t pass, uint32_t chip,
                                            const uint16_t *rows) {
    constexpr uint32_t teams = TT_DSV41_CHIP_EXPERTS;
    const size_t at = size_t(pass) * dsv41_route_chips + chip;
    uint32_t busy = 0;
    for (uint32_t a = 0; a < teams; ++a) {
        counts.rows[at * teams + a] += rows[a];
        busy += rows[a] ? 1u : 0u;
        for (uint32_t b = a + 1u; rows[a] && b < teams; ++b) {
            counts.together[at * dsv41_route_pairs + dsv41_route_pair(a, b)] += rows[b] ? 1u : 0u;
        }
    }
    ++counts.busy[at * (teams + 1u) + busy];
    return busy;
}

// Adds a verify: `rows` [pass][slot], the rows each slot's expert took in each of its passes.
inline void dsv41_route_counts_add(Dsv41RouteCounts &counts, const uint16_t *rows) {
    constexpr size_t experts = TT_DSV41_EXPERTS, teams = TT_DSV41_CHIP_EXPERTS;
    for (uint32_t pass = 0; pass < counts.passes; ++pass) {
        uint32_t touched = 0, busiest = 0;
        for (uint32_t chip = 0; chip < dsv41_route_chips; ++chip) {
            const uint32_t busy = dsv41_route_counts_add_chip(counts, pass, chip, rows + pass * experts + chip * teams);
            touched += busy;
            busiest = std::max(busiest, busy);
        }
        ++counts.touched[pass * (experts + 1u) + touched];
        ++counts.busiest[pass * (teams + 1u) + busiest];
    }
    ++counts.verifies;
}

// `count` values from `values` on, `between` between two.
template<typename Value> std::string dsv41_route_values(const Value *values, size_t count, char between) {
    std::string text;
    for (size_t i = 0; i < count; ++i) {
        text += (i ? std::string(1u, between) : "") + std::to_string(values[i]);
    }
    return text;
}

// The values of `count` from `values` on that are not 0, each as its place and value.
inline std::string dsv41_route_places(const uint32_t *values, size_t count) {
    std::string text;
    for (size_t i = 0; i < count; ++i) {
        text += values[i] ? " " + std::to_string(i) + ":" + std::to_string(values[i]) : "";
    }
    return text;
}

// `chips` chips' `count` values each from `values` on, a chip's with commas, a bar between two chips.
inline std::string dsv41_route_by_chip(const uint32_t *values, size_t count) {
    std::string text;
    for (size_t chip = 0; chip < dsv41_route_chips; ++chip) {
        text += (chip ? " | " : "") + dsv41_route_values(values + chip * count, count, ',');
    }
    return text;
}

// The window's line of pass `pass`, the one kind of line the counts write.
inline std::string dsv41_route_counts_line(const Dsv41RouteCounts &counts, uint32_t pass) {
    constexpr size_t experts = TT_DSV41_EXPERTS, teams = TT_DSV41_CHIP_EXPERTS, chips = dsv41_route_chips;
    char read[32];
    std::snprintf(read, sizeof(read), "%.3f", 1e3 * counts.seconds / double(counts.verifies));
    return "dsv41 route counts: " + std::to_string(counts.verifies) + " verifies (read in " + read +
           " ms each), pass " + std::to_string(pass) + ": rows by slot " +
           dsv41_route_values(counts.rows.data() + pass * experts, experts, ' ') + "; verifies by experts with a row" +
           dsv41_route_places(counts.touched.data() + pass * (experts + 1u), experts + 1u) +
           "; by teams with a row on the fullest chip" +
           dsv41_route_places(counts.busiest.data() + pass * (teams + 1u), teams + 1u) +
           "; by teams with a row on each chip, 0 to " + std::to_string(teams) + ": " +
           dsv41_route_by_chip(counts.busy.data() + pass * chips * (teams + 1u), teams + 1u) +
           "; with a row on both teams of a pair on each chip, pairs (0,1) (0,2) to (" + std::to_string(teams - 2u) +
           "," + std::to_string(teams - 1u) +
           "): " + dsv41_route_by_chip(counts.together.data() + pass * chips * dsv41_route_pairs, dsv41_route_pairs);
}

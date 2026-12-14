// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Next prefill's placement of a layer's routed experts over the chips of a run in place (npf.h's
// TtNpfExpertChips), host only: the release's order, a layer's heat's, and a request's own copies as a plan from
// its laps' census names them, each copy with its share of its expert's rows.
#pragma once

#include "npf/npf_plan.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <functional>
#include <numeric>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// Where a layer's routed experts lie over the chips of a run in place: each chip's, in its slots' order
// (npf_inplace_routed_slots at the most), an expert on several chips a copy on each (TtNpfExpertChips); and each
// expert's DRAM column on every chip that holds it (`side`: the half of the channels it is read from, its
// records to the other, npf_record_column), which a row's home knows its record by.
struct NpfPlacement {
    std::vector<std::vector<uint16_t>> held;
    std::vector<uint8_t> side;
    // A copy's share of its expert's rows (TtNpfExpertChips' upto), as `held`; none: every copy's is 1.
    std::vector<std::vector<uint8_t>> share = {};
};

// The release's order: a chip its TT_DSV41_CHIP_EXPERTS, no copies, an expert's side its channel's of the
// benches' (npf_bench_experts).
inline NpfPlacement npf_placement_in_order(uint32_t chips) {
    constexpr uint32_t channels = TT_BH_DRAM_CHANNELS;
    NpfPlacement placement{std::vector<std::vector<uint16_t>>(chips), std::vector<uint8_t>(TT_DSV41_EXPERTS)};
    for (uint32_t e = 0; e < TT_DSV41_EXPERTS; ++e) {
        placement.side[e] = uint8_t(e % channels / (channels / 2u));
    }
    for (uint32_t e = 0; e < chips * TT_DSV41_CHIP_EXPERTS && e < TT_DSV41_EXPERTS; ++e) {
        placement.held[e / TT_DSV41_CHIP_EXPERTS].push_back(uint16_t(e));
    }
    return placement;
}

// A chip's experts' first channels in its slots' order: the channels of an expert's side in turn.
inline std::vector<uint8_t> npf_placement_channels(const NpfPlacement &placement, uint32_t chip) {
    constexpr uint32_t half = TT_BH_DRAM_CHANNELS / 2u;
    uint32_t sided[2] = {};
    std::vector<uint8_t> channels;
    for (uint16_t e : placement.held.at(chip)) {
        const uint32_t side = placement.side.at(e);
        channels.push_back(uint8_t(side * half + sided[side]++ % half));
    }
    return channels;
}

// The units of an expert's copy that `pairs` pairs a lap are expected of: one however few.
inline uint32_t npf_copy_units(double pairs) {
    return uint32_t(std::max(std::ceil(pairs / TT_NPF_UNIT_ROWS), 1.0));
}

// What a placement asks of a chip a lap by its layer's heat (`heat`, its routes by expert over served traffic; a
// lap `pairs` pairs, an expert's over its copies alike): its routed units, the chains that run them (each a read
// of its expert's banks, TT_NPF_PLAN_CHAIN_UNITS units at the most) and the most chains that start on one DRAM
// channel.
struct NpfChipLoad {
    uint32_t units = 0, chains = 0, readers = 0;
};
inline std::vector<NpfChipLoad> npf_placement_load(const NpfPlacement &placement, const std::vector<uint32_t> &heat,
                                                   uint32_t pairs) {
    const uint64_t total = std::accumulate(heat.begin(), heat.end(), uint64_t(0));
    if (heat.size() != TT_DSV41_EXPERTS || total == 0u) {
        throw std::runtime_error("npf placement: a layer's heat is its " + std::to_string(TT_DSV41_EXPERTS) +
                                 " experts' routes");
    }
    std::vector<uint32_t> copies(TT_DSV41_EXPERTS);
    for (const std::vector<uint16_t> &held : placement.held) {
        for (uint16_t e : held) {
            ++copies.at(e);
        }
    }
    std::vector<NpfChipLoad> loads(placement.held.size());
    for (uint32_t c = 0; c < loads.size(); ++c) {
        const std::vector<uint8_t> channels = npf_placement_channels(placement, c);
        uint32_t on[TT_BH_DRAM_CHANNELS] = {};
        for (size_t i = 0; i < channels.size(); ++i) {
            const uint16_t e = placement.held[c][i];
            const uint32_t units = npf_copy_units(double(heat[e]) / double(total) * pairs / copies[e]);
            const uint32_t chains = (units + TT_NPF_PLAN_CHAIN_UNITS - 1u) / TT_NPF_PLAN_CHAIN_UNITS;
            loads[c].units += units;
            loads[c].chains += chains;
            on[channels[i]] += chains;
        }
        loads[c].readers = *std::ranges::max_element(on);
    }
    return loads;
}

// The chains of each tray's chips together (a tray npf_tray_chips chips in the chips' order): the experts whose
// banks its chips stream at once when a chip's chains are one round's.
constexpr uint32_t npf_tray_chips = 8u;
inline std::vector<uint32_t> npf_tray_chains(const std::vector<NpfChipLoad> &loads) {
    std::vector<uint32_t> trays((loads.size() + npf_tray_chips - 1u) / npf_tray_chips);
    for (size_t c = 0; c < loads.size(); ++c) {
        trays[c / npf_tray_chips] += loads[c].chains;
    }
    return trays;
}

// The most a placement by heat may ask of a chip a lap by its heat (npf_placement_load): its routed units and
// its chains from one channel (two of the experts spread over it and a hot copy's further chains; the release's
// order asks 4 to 13). Its chains at once are the plan's to hold, whatever the routes (TtNpfLayout's
// round_chains): chips of 16 held experts each with no such bound left the Galaxy in two runs of two.
constexpr uint32_t npf_placement_max_units = 36u, npf_placement_max_readers = 4u;
struct NpfPlacementBound {
    uint32_t units, readers;
};
constexpr NpfPlacementBound npf_placement_bound = {npf_placement_max_units, npf_placement_max_readers};
// An upper layer's, which lies with no copy slot: the most the release's heat asks of layers 20 to 39. It bounds
// lap time only.
constexpr NpfPlacementBound npf_placement_upper_bound = {101u, 13u};

// A placement's sides, the experts in `order`: each the side its chips hold the fewer experts of.
inline void npf_placement_sides(NpfPlacement &placement, const std::vector<uint32_t> &order) {
    const uint32_t chips = uint32_t(placement.held.size());
    const auto holds = [&](uint32_t c, uint32_t e) {
        return std::ranges::find(placement.held[c], e) != placement.held[c].end();
    };
    std::vector<std::array<uint32_t, 2>> sided(chips);
    for (uint32_t e : order) {
        uint32_t most[2] = {}, all[2] = {};
        for (uint32_t c = 0; c < chips; ++c) {
            for (uint32_t side = 0; side < 2u && holds(c, e); ++side) {
                most[side] = std::max(most[side], sided[c][side]);
                all[side] += sided[c][side];
            }
        }
        placement.side[e] = std::pair{most[1], all[1]} < std::pair{most[0], all[0]} ? 1u : 0u;
        for (uint32_t c = 0; c < chips; ++c) {
            sided[c][placement.side[e]] += holds(c, e) ? 1u : 0u;
        }
    }
}

// By a layer's heat for laps of `pairs` pairs: the slots past the experts' count go to copies, each to the expert
// with the most pairs a copy while a copy more leaves each over a unit's rows; then the copies, the fullest first,
// each to the chip with the fewest units that has a slot and no copy of the expert. A lap waits for its fullest
// chip, and one chip an expert leaves the hottest expert's units on one chip. Then the sides, the experts of the
// most copies first, each the side its chips hold the fewer experts of: a chip's experts are read through both
// DRAM columns' endpoints alike, a channel's the same few as in the release's order. A chip holds `copy_slots`
// copies past its TT_DSV41_CHIP_EXPERTS: every expert it holds is a stream of banks in its expert stage.
inline NpfPlacement npf_placement_by_heat(const std::vector<uint32_t> &heat, uint32_t chips, uint32_t pairs,
                                          uint32_t copy_slots) {
    constexpr uint32_t experts = TT_DSV41_EXPERTS, unit = TT_NPF_UNIT_ROWS;
    const uint32_t slots = TT_DSV41_CHIP_EXPERTS + copy_slots;
    const uint64_t total = std::accumulate(heat.begin(), heat.end(), uint64_t(0));
    if (heat.size() != experts || total == 0u || chips > TT_EP32_CHIPS || chips * slots < experts ||
        copy_slots > TT_NPF_EXPERT_COPY_SLOTS) {
        throw std::runtime_error("npf placement: a layer's heat is its " + std::to_string(experts) +
                                 " experts' routes, and the chips' slots hold them all");
    }
    std::vector<double> asked(experts);
    std::vector<uint32_t> copies(experts, 1u);
    for (uint32_t e = 0; e < experts; ++e) {
        asked[e] = double(heat[e]) / double(total) * pairs;
    }
    const auto share = [&](uint32_t e) { return asked[e] / copies[e]; };
    for (uint32_t spare = chips * slots - experts; spare; --spare) {
        uint32_t hot = 0;
        for (uint32_t e = 1; e < experts; ++e) {
            hot = share(e) > share(hot) ? e : hot;
        }
        if (share(hot) <= 2.0 * unit || copies[hot] == chips) {
            break;
        }
        ++copies[hot];
    }
    std::vector<uint32_t> order;
    for (uint32_t e = 0; e < experts; ++e) {
        order.insert(order.end(), copies[e], e);
    }
    std::ranges::stable_sort(order, std::greater{}, share);
    NpfPlacement placement{std::vector<std::vector<uint16_t>>(chips), std::vector<uint8_t>(experts)};
    std::vector<uint32_t> units(chips);
    const auto holds = [&](uint32_t c, uint32_t e) {
        return std::ranges::find(placement.held[c], e) != placement.held[c].end();
    };
    for (uint32_t e : order) {
        uint32_t to = chips;
        for (uint32_t c = 0; c < chips; ++c) {
            const bool takes = placement.held[c].size() < slots && !holds(c, e);
            to = takes && (to == chips || units[c] < units[to]) ? c : to;
        }
        if (to == chips) {
            throw std::runtime_error("npf placement: no chip has a slot for a copy of expert " + std::to_string(e));
        }
        placement.held[to].push_back(uint16_t(e));
        units[to] += npf_copy_units(share(e));
    }
    order.erase(std::ranges::unique(order).begin(), order.end());
    std::ranges::stable_sort(order, std::greater{}, [&](uint32_t e) { return copies[e]; });
    npf_placement_sides(placement, order);
    return placement;
}

// A placement whose copies are the heat's own is refused when the heat asks more than its layer's bound `bound` of
// a chip.
inline void npf_placement_within(const std::vector<NpfChipLoad> &loads, const NpfPlacementBound &bound) {
    for (size_t c = 0; c < loads.size(); ++c) {
        if (loads[c].units > bound.units || loads[c].readers > bound.readers) {
            throw std::runtime_error("npf placement: chip " + std::to_string(c) + " would run " +
                                     std::to_string(loads[c].units) + " routed units a lap, " +
                                     std::to_string(loads[c].readers) + " chains from one channel: past the " +
                                     std::to_string(bound.units) + " and " + std::to_string(bound.readers) +
                                     " a placement may ask");
        }
    }
}

// A copy of an expert on a chip and its share of the expert's rows (NpfPlacement's share), as a plan from a
// request's own counts names it.
struct NpfCopy {
    uint32_t chip, expert, share;
};
// A placement with `copies`: a copy on a chip that does not hold its expert takes the chip's next slot of `slots`,
// and every named copy its share, the others 1. The sides are laid again, the experts of the most copies first.
inline NpfPlacement npf_placement_with_copies(NpfPlacement placement, std::span<const NpfCopy> copies, uint32_t slots) {
    const uint32_t chips = uint32_t(placement.held.size());
    for (size_t c = placement.share.size(); c < chips; ++c) {
        placement.share.emplace_back(placement.held[c].size(), uint8_t(1u));
    }
    std::vector<uint32_t> count(TT_DSV41_EXPERTS, 1u), order(TT_DSV41_EXPERTS);
    for (const NpfCopy &copy : copies) {
        if (copy.chip >= chips || copy.expert >= TT_DSV41_EXPERTS || copy.share > UINT8_MAX) {
            throw std::runtime_error("npf placement: a copy of expert " + std::to_string(copy.expert) + " on chip " +
                                     std::to_string(copy.chip) + " with share " + std::to_string(copy.share) +
                                     " names no chip, no expert or a share past 255");
        }
        std::vector<uint16_t> &held = placement.held[copy.chip];
        const size_t at = size_t(std::ranges::find(held, copy.expert) - held.begin());
        if (at == held.size() && held.size() == slots) {
            throw std::runtime_error("npf placement: chip " + std::to_string(copy.chip) + " has no slot for a copy " +
                                     "of expert " + std::to_string(copy.expert));
        }
        if (at == held.size()) {
            held.push_back(uint16_t(copy.expert));
            placement.share[copy.chip].push_back(0u);
            ++count[copy.expert];
        }
        placement.share[copy.chip][at] = uint8_t(copy.share);
    }
    std::iota(order.begin(), order.end(), 0u);
    std::ranges::stable_sort(order, std::greater{}, [&](uint32_t e) { return count[e]; });
    npf_placement_sides(placement, order);
    return placement;
}

// A placement as chip `chip`'s cast plans take it.
inline TtNpfExpertChips npf_expert_chips(const NpfPlacement &placement, uint32_t chip) {
    TtNpfExpertChips table{};
    std::vector<std::vector<uint8_t>> of(TT_DSV41_EXPERTS);
    std::vector<std::vector<uint32_t>> upto(TT_DSV41_EXPERTS);
    for (size_t c = 0; c < placement.held.size(); ++c) {
        for (size_t i = 0; i < placement.held[c].size(); ++i) {
            const uint16_t e = placement.held[c][i];
            const uint32_t share = placement.share.empty() ? 1u : placement.share.at(c).at(i);
            of.at(e).push_back(uint8_t(c));
            upto[e].push_back((upto[e].empty() ? 0u : upto[e].back()) + share);
        }
    }
    uint32_t next = 0;
    for (uint32_t e = 0; e < TT_DSV41_EXPERTS; ++e) {
        if (next + of[e].size() > TT_NPF_EXPERT_COPIES) {
            throw std::runtime_error("npf placement: more copies than the chips' slots");
        }
        if (!upto[e].empty() && (upto[e].back() == 0u || upto[e].back() > UINT8_MAX)) {
            throw std::runtime_error("npf placement: expert " + std::to_string(e) + "'s copies' shares sum to " +
                                     std::to_string(upto[e].back()) + ", not 1 to 255");
        }
        table.first[e] = uint16_t(next);
        table.count[e] = uint16_t(of[e].size());
        std::ranges::copy(of[e], table.chip + next);
        std::ranges::transform(upto[e], table.upto + next, [](uint32_t to) { return uint8_t(to); });
        next += uint32_t(of[e].size());
    }
    for (uint16_t e : placement.held.at(chip)) {
        table.held[e / 32u] |= 1u << e % 32u;
    }
    return table;
}

// A run's copies by layer from the lines of `in` (the file `name`), a line a copy: the model's layer, the chip,
// the expert and the copy's share of the expert's rows (NpfCopy), as a plan from a request's own counts leaves
// them.
inline std::vector<std::vector<NpfCopy>> npf_parse_copies(std::istream &in, const std::string &name, uint32_t first,
                                                          uint32_t layers) {
    std::vector<std::vector<NpfCopy>> copies(layers);
    std::string line, more;
    while (std::getline(in, line)) {
        std::istringstream words(line);
        uint32_t layer = 0;
        NpfCopy copy{};
        if (!(words >> layer >> copy.chip >> copy.expert >> copy.share) || words >> more) {
            throw std::runtime_error("npf real in place: the copies' file " + name +
                                     " is not lines of a layer, a chip, an expert and a share");
        }
        if (layer < first || layer - first >= layers) {
            throw std::runtime_error("npf real in place: the copies' file names layer " + std::to_string(layer) +
                                     ", not one of the run's");
        }
        copies[layer - first].push_back(copy);
    }
    return copies;
}
inline std::vector<std::vector<NpfCopy>> npf_read_copies(const std::string &path, uint32_t first, uint32_t layers) {
    std::ifstream in(path);
    if (!in) {
        throw std::runtime_error("npf real in place: cannot read the copies' file " + path);
    }
    return npf_parse_copies(in, path, first, layers);
}

// A lap's rows by expert from the chips' census of it (TtNpfPacerJob's census_addr), TT_NPF_CENSUS_WORDS words a
// chip.
inline std::vector<uint32_t> npf_census_rows(std::span<const uint32_t> census) {
    if (census.size() % TT_NPF_CENSUS_WORDS) {
        throw std::runtime_error("npf census: " + std::to_string(census.size()) + " words are not whole chips'");
    }
    std::vector<uint32_t> rows(TT_DSV41_EXPERTS);
    for (uint32_t word : census) {
        if (word >> 16u >= TT_DSV41_EXPERTS) {
            throw std::runtime_error("npf census: a word names expert " + std::to_string(word >> 16u));
        }
        rows[word >> 16u] += word & 0xFFFFu;
    }
    return rows;
}

// The units of an expert's copy that takes `share` of the shares' `sum` of its `rows` rows.
constexpr uint32_t npf_share_units(uint32_t rows, uint32_t share, uint32_t sum) {
    return uint32_t((uint64_t(rows) * share + uint64_t(sum) * TT_NPF_UNIT_ROWS - 1u) /
                    (uint64_t(sum) * TT_NPF_UNIT_ROWS));
}

// Each chip's routed units of a lap whose rows by expert are `rows`, an expert's over its copies by their shares.
inline std::vector<uint32_t> npf_placement_units(const NpfPlacement &placement, std::span<const uint32_t> rows) {
    std::vector<uint32_t> sum(TT_DSV41_EXPERTS);
    const auto share = [&](size_t c, size_t i) { return placement.share.empty() ? 1u : placement.share.at(c).at(i); };
    for (size_t c = 0; c < placement.held.size(); ++c) {
        for (size_t i = 0; i < placement.held[c].size(); ++i) {
            sum.at(placement.held[c][i]) += share(c, i);
        }
    }
    std::vector<uint32_t> units(placement.held.size());
    for (size_t c = 0; c < placement.held.size(); ++c) {
        for (size_t i = 0; i < placement.held[c].size(); ++i) {
            const uint16_t e = placement.held[c][i];
            units[c] += sum[e] ? npf_share_units(rows[e], share(c, i), sum[e]) : 0u;
        }
    }
    return units;
}

// The experts' chips by a chip's held experts, `rows` a lap's rows by expert.
inline std::vector<std::vector<uint32_t>> npf_held_where(const std::vector<std::vector<uint16_t>> &held,
                                                         std::span<const uint32_t> rows) {
    if (rows.size() != TT_DSV41_EXPERTS) {
        throw std::runtime_error("npf plan of copies: a lap's rows are its " + std::to_string(TT_DSV41_EXPERTS) +
                                 " experts'");
    }
    std::vector<std::vector<uint32_t>> where(TT_DSV41_EXPERTS);
    for (uint32_t c = 0; c < held.size(); ++c) {
        for (uint16_t e : held[c]) {
            where.at(e).push_back(c);
        }
    }
    return where;
}

// The shares of the copies of `held` (a chip's experts in its slots' order) for a lap's rows by expert: a copy's
// the units it takes when the experts of several copies, the fullest first, lay their rows unit by unit on the
// least loaded of their chips over the others' units. Every copy of an expert on several chips, a chip's in its
// slots' order; an expert of several chips with no rows keeps a share of 1 a copy.
inline std::vector<NpfCopy> npf_copy_shares(const std::vector<std::vector<uint16_t>> &held,
                                            std::span<const uint32_t> rows) {
    constexpr uint32_t experts = TT_DSV41_EXPERTS;
    const uint32_t chips = uint32_t(held.size());
    const std::vector<std::vector<uint32_t>> where = npf_held_where(held, rows);
    const auto units = [&](uint32_t e) { return npf_share_units(rows[e], 1u, 1u); };
    std::vector<uint32_t> order(experts), got(size_t(experts) * chips), load(chips);
    std::iota(order.begin(), order.end(), 0u);
    std::ranges::stable_sort(order, std::greater{}, [&](uint32_t e) { return rows[e]; });
    for (uint32_t e = 0; e < experts; ++e) {
        if (where[e].size() == 1u) {
            load[where[e][0]] += units(e);
        }
    }
    for (uint32_t e : order) {
        for (uint32_t left = where[e].size() > 1u ? units(e) : 0u; left; --left) {
            const uint32_t to =
                *std::ranges::min_element(where[e], {}, [&](uint32_t c) { return std::pair{load[c], c}; });
            ++load[to];
            ++got[size_t(e) * chips + to];
        }
    }
    std::vector<NpfCopy> copies;
    for (uint32_t c = 0; c < chips; ++c) {
        for (uint16_t e : held[c]) {
            if (where[e].size() > 1u) {
                copies.push_back({c, e, rows[e] ? got[size_t(e) * chips + c] : 1u});
            }
        }
    }
    return copies;
}

// The copies of a placement: its experts' chips past one each.
inline uint32_t npf_placement_copies(const NpfPlacement &placement) {
    std::vector<uint8_t> seen(TT_DSV41_EXPERTS);
    uint32_t copies = 0;
    for (const std::vector<uint16_t> &held : placement.held) {
        for (uint16_t e : held) {
            copies += seen.at(e);
            seen[e] = 1u;
        }
    }
    return copies;
}

// A request's plan of a layer's copies from a lap's rows by expert (`rows`, npf_census_rows): each chip's free
// slot of `slots`, `most` new ones at the most and the placement's copies with them no more than `in_all`, to the
// expert with the most rows a copy while those pass two units', on the chip with the fewest units that has a slot
// and no copy of it, an expert's rows taken as even over its copies; then every copy's share (npf_copy_shares).
// The hottest experts' copies are named first.
inline std::vector<NpfCopy> npf_plan_copies(const NpfPlacement &placement, std::span<const uint32_t> rows,
                                            uint32_t slots, uint32_t most, uint32_t in_all) {
    constexpr uint32_t experts = TT_DSV41_EXPERTS, unit = TT_NPF_UNIT_ROWS;
    const uint32_t chips = uint32_t(placement.held.size());
    std::vector<std::vector<uint16_t>> held = placement.held;
    std::vector<std::vector<uint32_t>> where = npf_held_where(held, rows);
    size_t spare = 0;
    for (uint32_t c = 0; c < chips; ++c) {
        if (held[c].size() > slots) {
            throw std::runtime_error("npf plan of copies: chip " + std::to_string(c) + " holds more than its slots");
        }
        spare += slots - held[c].size();
    }
    const uint32_t named = npf_placement_copies(placement);
    spare = std::min({spare, size_t(most), size_t(in_all - std::min(in_all, named))});
    const auto count = [&](uint32_t e) { return uint32_t(where[e].size()); };
    const auto even = [&](uint32_t e) { return npf_share_units(rows[e], 1u, count(e)); };
    std::vector<uint32_t> load(chips);
    const auto lay = [&](uint32_t e, uint32_t sign) {
        for (uint32_t c : where[e]) {
            load[c] += sign * even(e);
        }
    };
    for (uint32_t e = 0; e < experts; ++e) {
        lay(e, 1u);
    }
    for (; spare; --spare) {
        uint32_t hot = experts;
        for (uint32_t e = 0; e < experts; ++e) {
            const bool hotter =
                count(e) && (hot == experts || uint64_t(rows[e]) * count(hot) > uint64_t(rows[hot]) * count(e));
            hot = hotter ? e : hot;
        }
        if (hot == experts || rows[hot] <= 2u * unit * count(hot)) {
            break;
        }
        uint32_t to = chips;
        for (uint32_t c = 0; c < chips; ++c) {
            const bool takes = held[c].size() < slots && std::ranges::find(held[c], hot) == held[c].end();
            to = takes && (to == chips || load[c] < load[to]) ? c : to;
        }
        if (to == chips) {
            break;
        }
        lay(hot, uint32_t(-1));
        held[to].push_back(uint16_t(hot));
        where[hot].push_back(to);
        lay(hot, 1u);
    }
    return npf_copy_shares(held, rows);
}

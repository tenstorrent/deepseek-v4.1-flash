// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// The routed transfer (eth_abi.h, TtRouteConfig): each end's streams, pushes, rings and routes over the grid, written
// once at load, and its bench: every chip's users' rows a wave, each to the chip of one of its top 4 experts, from
// source jobs into the first ends of their routes, landed in rings that drain jobs empty to DRAM.

constexpr uint32_t route_own = 0xFFu; // A TX stream the chip's producers feed.
constexpr uint32_t route_row_bytes = TT_GPT_OSS_DIM * sizeof(uint16_t);
// A ring slot: a row and its tail, padded to 64 bytes for the drains' DRAM writes (TtRouteConfig slot_bytes).
constexpr uint32_t route_slot_bytes_of(uint32_t row_bytes) {
    return (row_bytes + TT_XFER_TAIL_BYTES + 63u) / 64u * 64u;
}
constexpr uint32_t route_slot_bytes = route_slot_bytes_of(route_row_bytes);
constexpr uint32_t route_max_slots = 16u;
constexpr uint32_t route_land_slots = 8u;
// A source or drain worker's L1: the end's line to it, a stage, then its rows or its land ring.
constexpr uint32_t route_line_addr = TT_EP32_INPUT_ADDR;
constexpr uint32_t route_stage_addr = route_line_addr + 16u;
constexpr uint32_t route_rows_addr = route_line_addr + 64u;
// The drained rows on each chip, by their meta, in DRAM channel 0.
constexpr uint32_t route_out_addr = 0x10000000u;
static_assert(route_stage_addr + TT_XFER_TAIL_BYTES <= route_rows_addr && route_rows_addr % 64u == 0u);

struct RouteEndPlan {
    EthEnd end, peer;
    std::vector<uint32_t> feeders; // Per TX stream: route_own or the channel of the end pushing into it.
    std::vector<uint32_t> pushes;  // The channels of the ends whose TX streams this one feeds.
    bool lands = false;
    // The rings' first slot, each ring's slots (of its link both ways) and the stage (TtRouteConfig stage).
    uint32_t base = 0, slots = 0, stage = 0;
};

struct RoutePlan {
    uint32_t track = 0; // Its transfers' routed track (eth_abi.h).
    uint32_t row_bytes = 0, slot_bytes = 0;
    A2aRoutes routes;
    std::vector<RouteEndPlan> ends;
    std::map<std::pair<size_t, uint32_t>, size_t> at; // (chip, channel) to its end.
    XferPlan xfer;                                    // The ends alone, in order, for a routed XferRun.
};

const RouteEndPlan &route_end_at(const RoutePlan &plan, size_t chip, uint32_t channel) {
    return plan.ends.at(plan.at.at({chip, channel}));
}

// The end of `chip` on `channel`, added if new.
RouteEndPlan &route_end(RoutePlan &plan, const EthPorts &ports, size_t chip, uint32_t channel) {
    const auto [it, added] = plan.at.try_emplace({chip, channel}, plan.ends.size());
    if (added) {
        const EthPort &port = ports[chip][channel];
        plan.ends.push_back({{chip, channel}, {port.peer, port.remote_channel}, {}, {}, false, 0u, 0u, 0u});
    }
    return plan.ends[it->second];
}

void route_add(std::vector<uint32_t> &list, uint32_t value) {
    if (!ep32_holds(list, value)) {
        list.push_back(value);
    }
}

// The ends and channels a row from `source` to `dest` on `lane` crosses, as (chip, channel) out of each.
std::vector<std::pair<size_t, uint32_t>> route_path(const RoutePlan &plan, const EthPorts &ports, size_t source,
                                                    size_t dest, uint32_t lane) {
    std::vector<std::pair<size_t, uint32_t>> hops;
    for (size_t chip = source; chip != dest;) {
        const uint32_t channel = plan.routes.route[chip][dest][lane];
        if (channel == TT_A2A_LOCAL || hops.size() > ports.size()) {
            throw std::runtime_error("route: no path from chip " + std::to_string(source) + " to " +
                                     std::to_string(dest));
        }
        hops.push_back({chip, channel});
        chip = ports[chip][channel].peer;
    }
    return hops;
}

// An end's L1 for a routed transfer's rings and stage: from `low` to `high`.
struct RouteRoom {
    uint32_t low, high;
};

// Every slot of every end, for a launch whose routed transfers take one track and no static one runs.
RouteRoom route_every_slot(const EthEnd &) {
    return {TT_ETH_TX_ADDR, TT_XFER_SLOTS_END};
}

// Every path's streams on routed track `track`, of rows of `row_bytes`: an end's TX streams are fed by the chip's
// producers (its paths' first hops) and by the ends that push the paths they take on into it, the chip's own first;
// every end of the mesh runs. Each end's rings and stage take its `room`, apart from the launch's other tracks.
RoutePlan plan_route(const EthPorts &ports, const EthGrid &grid, uint32_t track, uint32_t row_bytes,
                     const std::function<RouteRoom(const EthEnd &)> &room) {
    if (track == 0 || track >= TT_XFER_TRACKS) {
        throw std::runtime_error("route: track " + std::to_string(track) + " is no routed track");
    }
    RoutePlan plan;
    plan.track = track;
    plan.row_bytes = row_bytes;
    plan.slot_bytes = route_slot_bytes_of(row_bytes);
    plan.routes = a2a_routes(ports, grid, false);
    const size_t chips = ports.size();
    for (size_t source = 0; source < chips; ++source) {
        for (size_t dest = 0; dest < chips; ++dest) {
            for (uint32_t lane = 0; lane < EthGrid::lanes && dest != source; ++lane) {
                uint32_t arrived = route_own;
                for (const auto &[chip, channel] : route_path(plan, ports, source, dest, lane)) {
                    route_add(route_end(plan, ports, chip, channel).feeders, arrived);
                    if (arrived != route_own) {
                        route_add(route_end(plan, ports, chip, arrived).pushes, channel);
                    }
                    arrived = ports[chip][channel].remote_channel;
                }
                route_end(plan, ports, dest, arrived).lands = true;
            }
        }
    }
    for (const EthEnd &end : mesh_ends(ports)) {
        route_end(plan, ports, end.chip, end.channel);
    }
    plan.xfer.end_at.assign(chips * eth_channels, TT_XFER_NONE);
    for (const RouteEndPlan &e : plan.ends) {
        plan.xfer.end_at[e.end.chip * eth_channels + e.end.channel] = uint32_t(plan.xfer.ends.size());
        plan.xfer.ends.emplace_back().end = e.end;
    }
    for (RouteEndPlan &e : plan.ends) {
        std::sort(e.feeders.begin(), e.feeders.end(),
                  [](uint32_t a, uint32_t b) { return (a == route_own) != (b == route_own) ? a == route_own : a < b; });
        std::sort(e.pushes.begin(), e.pushes.end());
        if (e.feeders.size() > TT_ROUTE_STREAMS || e.pushes.size() > TT_ROUTE_PUSHES) {
            throw std::runtime_error("route: " + eth_end_name(e.end) + " has " + std::to_string(e.feeders.size()) +
                                     " feeders and " + std::to_string(e.pushes.size()) + " pushes, past " +
                                     std::to_string(TT_ROUTE_STREAMS) + " and " + std::to_string(TT_ROUTE_PUSHES));
        }
    }
    // A link's ends each hold both ends' TX streams' rings, so the link's rings take the size the smaller room holds.
    for (RouteEndPlan &e : plan.ends) {
        const RouteRoom r = room(e.end);
        if (r.low < TT_ETH_TX_ADDR || r.low % 64u || r.high > TT_XFER_SLOTS_END_OF(1u) ||
            r.low + TT_ROUTE_STAGE_BYTES > r.high) {
            throw std::runtime_error("route: " + eth_end_name(e.end) + "'s rings from " + std::to_string(r.low) +
                                     " to " + std::to_string(r.high) + " leave no room");
        }
        e.base = r.low;
        e.stage = r.high - TT_ROUTE_STAGE_BYTES;
        const size_t rings = e.feeders.size() + route_end_at(plan, e.peer.chip, e.peer.channel).feeders.size();
        e.slots =
            std::min(route_max_slots, uint32_t((e.stage - e.base) / (std::max<size_t>(rings, 1u) * plan.slot_bytes)));
    }
    for (RouteEndPlan &e : plan.ends) {
        const RouteEndPlan &peer = route_end_at(plan, e.peer.chip, e.peer.channel);
        e.slots = std::min(e.slots, peer.slots);
        if (e.slots < 2u) {
            const size_t rings = e.feeders.size() + peer.feeders.size();
            throw std::runtime_error("route: " + eth_end_name(e.end) + "'s link leaves its " + std::to_string(rings) +
                                     " rings under 2 slots each, " + std::to_string(e.stage - e.base) +
                                     " bytes on this end");
        }
    }
    return plan;
}

// An end's TX ring s and RX ring s, the TX rings first (TtRouteConfig).
uint32_t route_tx_ring(const RoutePlan &plan, const RouteEndPlan &e, uint32_t s) {
    return e.base + s * e.slots * plan.slot_bytes;
}

uint32_t route_rx_ring(const RoutePlan &plan, const RouteEndPlan &e, uint32_t s) {
    return route_tx_ring(plan, e, uint32_t(e.feeders.size()) + s);
}

// What an end's own stream and landing ring use on the chip's workers: the own stream's freed line, for an end with
// the chip's producers among its feeders, and the landing ring with the line it takes its credit at, for an end that
// lands.
struct RouteEndUse {
    uint32_t freed_coord = 0, freed_addr = 0;
    uint32_t land_coord = 0, land_addr = 0, land_slots = 0, land_sets = 0;
};
using RouteUses = std::map<std::pair<size_t, uint32_t>, RouteEndUse>; // By (chip, channel).

TtRouteConfig route_config(const RoutePlan &plan, const RouteEndPlan &e, const RouteEndUse &use, uint32_t waves) {
    TtRouteConfig c{};
    const size_t chip = e.end.chip;
    const RouteEndPlan &peer = route_end_at(plan, e.peer.chip, e.peer.channel);
    c.chip = uint32_t(chip);
    c.waves = waves;
    c.slots = e.slots;
    c.row_bytes = plan.row_bytes;
    c.slot_bytes = plan.slot_bytes;
    c.tx_streams = uint32_t(e.feeders.size());
    c.rx_streams = uint32_t(peer.feeders.size());
    c.pushes = uint32_t(e.pushes.size());
    c.stage = e.stage;
    for (uint32_t s = 0; s < c.tx_streams; ++s) {
        const uint32_t feeder = e.feeders[s];
        c.tx[s].ring = route_tx_ring(plan, e, s);
        c.tx[s].peer_ring = route_rx_ring(plan, peer, s);
        c.tx[s].freed_coord = feeder == route_own ? use.freed_coord : eth_coord(feeder);
        c.tx[s].freed_addr = feeder == route_own ? use.freed_addr : TT_ROUTE_FREED_ADDR(plan.track, e.end.channel);
    }
    for (uint32_t s = 0; s < c.rx_streams; ++s) {
        c.rx_ring[s] = route_rx_ring(plan, e, s);
    }
    for (uint32_t p = 0; p < c.pushes; ++p) {
        const RouteEndPlan &target = route_end_at(plan, chip, e.pushes[p]);
        const auto at = std::find(target.feeders.begin(), target.feeders.end(), e.end.channel);
        c.push[p].coord = eth_coord(e.pushes[p]);
        c.push[p].ring = route_tx_ring(plan, target, uint32_t(at - target.feeders.begin()));
        c.push[p].freed_line = TT_ROUTE_FREED_ADDR(plan.track, e.pushes[p]);
        c.push[p].slots = target.slots;
    }
    for (size_t dest = 0; dest < plan.routes.route.size(); ++dest) {
        for (uint32_t lane = 0; lane < EthGrid::lanes; ++lane) {
            const uint32_t out = plan.routes.route[chip][dest][lane];
            const auto p = std::find(e.pushes.begin(), e.pushes.end(), out);
            c.route[dest][lane] = dest == chip          ? TT_ROUTE_LAND
                                  : p == e.pushes.end() ? TT_ROUTE_NONE
                                                        : uint8_t(p - e.pushes.begin());
            if (dest != chip && p != e.pushes.end()) {
                c.subtree[p - e.pushes.begin()][lane] |= 1u << dest;
            }
        }
    }
    if (e.lands) {
        if (!use.land_slots && !use.land_sets) {
            throw std::runtime_error("route: " + eth_end_name(e.end) + " lands with neither a ring nor places");
        }
        c.land_coord = use.land_coord;
        c.land_addr = use.land_addr;
        c.land_slots = use.land_slots;
        c.land_sets = use.land_sets;
    }
    return c;
}

// Each end's config of a routed transfer of `waves` waves, by its index in plan.ends (XferRun routed).
std::vector<TtRouteConfig> route_configs(const RoutePlan &plan, const RouteUses &uses, uint32_t waves) {
    std::vector<TtRouteConfig> configs;
    for (const RouteEndPlan &e : plan.ends) {
        const auto use = uses.find({e.end.chip, e.end.channel});
        configs.push_back(route_config(plan, e, use == uses.end() ? RouteEndUse{} : use->second, waves));
    }
    return configs;
}

// A routed transfer of a launch's ends: what the ends use on the chips' workers, its waves and its nonce.
struct RouteRunUse {
    const RouteUses *uses;
    uint32_t waves, nonce;
};

// Every end of `plan` loaded with the routed transfers `runs`, run r the rth, and released; no start is posted yet.
std::vector<EthEnd> load_route_ends(TtSimApi &api, const RoutePlan &plan, const std::vector<RouteRunUse> &runs) {
    std::vector<std::vector<TtRouteConfig>> configs;
    for (const RouteRunUse &r : runs) {
        configs.push_back(route_configs(plan, *r.uses, r.waves));
    }
    std::vector<XferRun> xfers;
    for (size_t r = 0; r < runs.size(); ++r) {
        xfers.push_back(
            {&plan.xfer, XferWord{}, runs[r].nonce, false, true, xfer_one_wave, 1u, 0u, &configs[r], plan.track});
    }
    load_xfers(api, xfers, TtXferLoop{1u, 0u, uint32_t(runs.size()), 0u, 1u, 0u, 0u, 0u, 0u});
    const std::vector<EthEnd> ends = xfer_launch_ends(xfers);
    release_eth_ends(api, ends);
    return ends;
}

// Each end's start at `at` on its own clock, written to `addr` in its L1; returns those starts by eth_end_index.
std::vector<uint32_t> start_eth_ends(TtSimApi &api, const std::vector<EthEnd> &ends, size_t chips, double mhz,
                                     std::chrono::steady_clock::time_point at, uint32_t addr) {
    const std::vector<uint32_t> starts = eth_end_clocks(api, ends, chips, mhz, at);
    for (const EthEnd &end : ends) {
        write_u32(api, open_eth_l1(api, end, addr), starts[eth_end_index(end)]);
    }
    return starts;
}

std::vector<uint32_t> start_route_ends(TtSimApi &api, const std::vector<EthEnd> &ends, size_t chips, double mhz,
                                       std::chrono::steady_clock::time_point at) {
    return start_eth_ends(api, ends, chips, mhz, at, TT_XFER_CONFIG_ADDR(0u) + offsetof(TtXferConfig, start));
}

// The slowest end's time in routed transfer `run`, `nonce`, from the ends' starts, adding the ends that did not finish
// or stopped on an error to `stuck`.
double finish_route_ends(TtSimApi &api, const std::vector<EthEnd> &ends, const std::vector<uint32_t> &starts,
                         uint32_t run, uint32_t nonce, double mhz, std::chrono::steady_clock::time_point deadline,
                         std::string &stuck) {
    double us = 0;
    for (const EthEnd &end : ends) {
        TtEthBenchResult result{};
        if (!poll_result(api, end.chip, eth_coord(end.channel), TT_XFER_RESULT_ADDR(run), nonce, result, deadline)) {
            char text[96];
            std::snprintf(text, sizeof(text), ": each TX stream's pieces sent %08x, each RX stream's taken %08x",
                          result.sent, result.received);
            stuck += "\n  " + eth_end_name(end) + text;
            continue;
        }
        if (result.error != TT_ROUTE_ERROR_NONE) {
            stuck += "\n  " + eth_end_name(end) + ": error " + std::to_string(result.error);
        }
        us = std::max(us, double(int32_t(result.end - starts[eth_end_index(end)])) / mhz);
    }
    return us;
}

// One row of the bench: user `user`'s rank `rank` of chip `source` in wave `wave`, to `dest` on `lane`, the
// `index`th that lands on dest (its meta). A tree row goes to the chips of `dests` (`dest` the first), all through
// one first hop, its meta the source's row; the row's copies through other first hops are rows of their own.
struct RouteRow {
    uint32_t wave, source, user, rank, dest, lane, index, dests;
};

// How a user's rows go to the chips of its experts: a row an expert, a row a chip, or one tree row a first hop.
enum class RouteCast {
    expert,
    chip,
    tree
};

// The bench's rows: each chip's `users` a wave, each to the chips of its top_k distinct experts of chip_experts a chip,
// of row_bytes.
struct RouteShape {
    uint32_t row_bytes, users, top_k, chip_experts;
    RouteCast cast;
};
constexpr RouteShape route_gpt_oss{route_row_bytes, TT_EP32_CHIP_USERS, TT_EP32_TOP_K, TT_EP32_CHIP_EXPERTS,
                                   RouteCast::expert};
constexpr uint32_t route_max_users = 256u, route_max_top_k = 16u;

// Word i of a row's payload, new each run (`nonce`), so that no earlier run's rows pass the check.
uint32_t route_word(const RouteRow &r, uint32_t nonce, uint32_t i) {
    const uint32_t key = ((r.wave * TT_EP32_CHIPS + r.source) * route_max_users + r.user) * route_max_top_k + r.rank;
    return (key + 1u) * 2654435761u ^ nonce ^ i;
}

// A tree row's copies, one a first hop from its source, each with the dests routed through it.
void route_tree_rows(const A2aRoutes &routes, const RouteRow &row, const std::vector<uint32_t> &dests,
                     std::vector<RouteRow> &rows) {
    std::map<uint32_t, RouteRow> by_hop;
    for (const uint32_t dest : dests) {
        const auto [it, added] = by_hop.try_emplace(routes.route[row.source][dest][row.lane], row);
        if (added) {
            it->second.dest = dest;
        }
        it->second.dests |= 1u << dest;
    }
    for (const auto &[hop, r] : by_hop) {
        rows.push_back(r);
    }
}

// Each chip's users' rows a wave, or with `hot` every user's first choice on chip `hot`; rows to their own chip stay
// off the links. The lanes alternate.
std::vector<RouteRow> route_rows(const A2aRoutes &routes, size_t chips, const RouteShape &shape, uint32_t waves,
                                 uint32_t hot, uint32_t seed) {
    Ep32Random random{seed};
    std::vector<RouteRow> rows;
    std::vector<uint32_t> landed(chips);
    const uint32_t experts = uint32_t(chips) * shape.chip_experts;
    for (uint32_t w = 0; w < waves; ++w) {
        for (uint32_t source = 0; source < chips; ++source) {
            for (uint32_t u = 0; u < shape.users; ++u) {
                std::vector<uint32_t> top;
                if (hot != TT_XFER_NONE) {
                    top.push_back(hot * shape.chip_experts + u % shape.chip_experts);
                }
                while (top.size() < shape.top_k) {
                    route_add(top, uint32_t(random() % experts));
                }
                std::vector<uint32_t> dests;
                for (const uint32_t expert : top) {
                    const uint32_t dest = expert / shape.chip_experts;
                    if (shape.cast == RouteCast::expert) {
                        dests.push_back(dest);
                    } else if (dest != source) {
                        route_add(dests, dest);
                    }
                }
                if (shape.cast == RouteCast::tree) {
                    const uint32_t id = (w * uint32_t(chips) + source) * shape.users + u;
                    route_tree_rows(routes, {w, source, u, 0u, 0u, (u + w) % EthGrid::lanes, id, 0u}, dests, rows);
                    continue;
                }
                for (uint32_t k = 0; k < dests.size(); ++k) {
                    if (dests[k] != source) {
                        rows.push_back(
                            {w, source, u, k, dests[k], (u + k + w) % EthGrid::lanes, landed[dests[k]]++, 0u});
                    }
                }
            }
        }
    }
    return rows;
}

struct RouteRun {
    double eth_us = 0, drain_us = 0, floor_us = 0, cut_us = 0;
    size_t rows = 0, checked = 0;
};

// The chips a row lands on.
std::vector<uint32_t> route_row_dests(const RouteRow &r) {
    if (!r.dests) {
        return {r.dest};
    }
    std::vector<uint32_t> dests;
    for (uint32_t d = 0; d < TT_A2A_MAX_CHIPS; ++d) {
        if (r.dests >> d & 1u) {
            dests.push_back(d);
        }
    }
    return dests;
}

// The links a row crosses, as (chip, channel) out of each, once each.
std::set<std::pair<size_t, uint32_t>> route_row_hops(const RoutePlan &plan, const EthPorts &ports, const RouteRow &r) {
    std::set<std::pair<size_t, uint32_t>> hops;
    for (const uint32_t dest : route_row_dests(r)) {
        for (const auto &hop : route_path(plan, ports, r.source, dest, r.lane)) {
            hops.insert(hop);
        }
    }
    return hops;
}

// The floor of the line's cuts: the bytes a way across its busiest cut, over the cut's links.
double route_cut_floor(const EthPorts &ports, const EthGrid &grid,
                       const std::map<std::pair<size_t, uint32_t>, uint64_t> &link_bytes) {
    std::array<std::array<uint64_t, 2>, EthGrid::line> across{};
    for (const auto &[hop, bytes] : link_bytes) {
        const uint32_t from = grid.at[hop.first][1], to = grid.at[ports[hop.first][hop.second].peer][1];
        if (from != to) {
            across[std::max(from, to)][to > from] += bytes;
        }
    }
    uint64_t busiest = 0;
    for (const auto &ways : across) {
        busiest = std::max({busiest, ways[0], ways[1]});
    }
    return double(busiest) / (double(EthGrid::ring * EthGrid::lanes) * eth_link_bytes_per_us);
}

// The routed bench over `waves` waves (hot: TT_XFER_NONE, or every user's first choice on that chip).
RouteRun run_ep32_route(TtSimApi &api, const EthPorts &ports, const EthGrid &grid, double mhz, const RouteShape &shape,
                        uint32_t waves, uint32_t hot) {
    const size_t chips = ports.size();
    if (waves == 0u || waves > TT_EP32_ATTN_WAVES || (hot != TT_XFER_NONE && hot >= chips)) {
        throw std::runtime_error("route bench: 1 to " + std::to_string(TT_EP32_ATTN_WAVES) + " waves, a hot chip of " +
                                 std::to_string(chips));
    }
    if (shape.users == 0u || shape.users > route_max_users || shape.top_k == 0u || shape.top_k > route_max_top_k ||
        shape.row_bytes % 64u) {
        throw std::runtime_error("route bench: 1 to " + std::to_string(route_max_users) + " users, top 1 to " +
                                 std::to_string(route_max_top_k) + ", rows of whole 64 B");
    }
    const RoutePlan plan = plan_route(ports, grid, 1u, shape.row_bytes, route_every_slot);
    if (shape.cast == RouteCast::tree && hot != TT_XFER_NONE) {
        throw std::runtime_error("route bench: tree rows take no hot chip");
    }
    const std::vector<RouteRow> rows = route_rows(plan.routes, chips, shape, waves, hot, 0x5EEDu);
    const uint32_t nonce = ep32_nonce();
    // Each chip's source and drain workers by channel, and each own stream's rows by wave.
    std::vector<std::map<uint32_t, uint32_t>> sources(chips), drains(chips);
    RouteUses uses;
    std::map<std::pair<size_t, uint32_t>, std::vector<std::vector<RouteRow>>> own;
    std::map<std::pair<size_t, uint32_t>, uint64_t> link_bytes;
    for (const RouteRow &r : rows) {
        auto &waved = own[route_path(plan, ports, r.source, r.dest, r.lane).front()];
        waved.resize(waves);
        waved[r.wave].push_back(r);
        for (const auto &hop : route_row_hops(plan, ports, r)) {
            link_bytes[hop] += shape.row_bytes + TT_XFER_TAIL_BYTES;
        }
    }
    for (size_t chip = 0; chip < chips; ++chip) {
        const std::vector<TensixWorker> tiles = chip_workers(api, chip);
        size_t next = 0;
        for (const RouteEndPlan &e : plan.ends) {
            if (e.end.chip != chip) {
                continue;
            }
            RouteEndUse &use = uses[{chip, e.end.channel}];
            if (!e.feeders.empty() && e.feeders.front() == route_own) {
                sources[chip][e.end.channel] = use.freed_coord = tiles.at(next++).coord;
                use.freed_addr = route_line_addr;
            }
            if (e.lands) {
                drains[chip][e.end.channel] = use.land_coord = tiles.at(next++).coord;
                use.land_addr = route_rows_addr;
                use.land_slots = route_land_slots;
            }
        }
    }
    // Every own stream ends each wave with its marker, rows or none.
    for (size_t chip = 0; chip < chips; ++chip) {
        for (const auto &[channel, coord] : sources[chip]) {
            own[{chip, channel}].resize(waves);
        }
    }
    std::vector<Ep32Programs> programs(chips);
    for (const auto &[at, waved] : own) {
        const auto [chip, channel] = at;
        const uint32_t coord = sources[chip].at(channel);
        TtEp32RouteSourceJob job{};
        job.nonce = nonce;
        job.kind = TT_EP32_KIND_ROUTE_SOURCE;
        job.ring_coord = eth_coord(channel);
        const RouteEndPlan &e = route_end_at(plan, chip, channel);
        job.ring_addr = route_tx_ring(plan, e, 0u);
        job.slots = e.slots;
        job.row_bytes = plan.row_bytes;
        job.slot_bytes = plan.slot_bytes;
        job.xfer_nonce = nonce;
        job.freed_addr = route_line_addr;
        job.rows_addr = route_rows_addr;
        job.stage_addr = route_stage_addr;
        job.waves = waves;
        std::vector<uint32_t> image;
        for (uint32_t w = 0; w < waves; ++w) {
            job.wave_rows[w] = uint32_t(waved[w].size());
            for (const RouteRow &r : waved[w]) {
                for (uint32_t i = 0; i < plan.row_bytes / 4u; ++i) {
                    image.push_back(route_word(r, nonce, i));
                }
                const uint32_t route = (r.dests ? TT_ROUTE_TREE : r.dest) | r.lane << 8;
                const TtRouteTail tail{0u, route, r.index, 0u, 0u, 0u, r.dests, 0u};
                const uint32_t *t = (const uint32_t *)&tail;
                image.insert(image.end(), t, t + TT_XFER_TAIL_BYTES / 4u);
                image.resize(image.size() + (plan.slot_bytes - plan.row_bytes - TT_XFER_TAIL_BYTES) / 4u);
            }
        }
        if (route_rows_addr + image.size() * 4u > TT_EP32_INPUT_END) {
            throw std::runtime_error("route bench: chip " + std::to_string(chip) + " channel " +
                                     std::to_string(channel) + "'s rows pass its source's L1");
        }
        write_tile_bytes(api, chip, coord, route_rows_addr, image.data(), image.size() * 4u);
        add_ep32_job(programs[chip], coord, job);
    }
    for (size_t chip = 0; chip < chips; ++chip) {
        for (const auto &[channel, coord] : drains[chip]) {
            TtEp32RouteDrainJob job{};
            job.nonce = nonce;
            job.kind = TT_EP32_KIND_ROUTE_DRAIN;
            job.ring_addr = route_rows_addr;
            job.slots = route_land_slots;
            job.row_bytes = plan.row_bytes;
            job.slot_bytes = plan.slot_bytes;
            job.xfer_nonce = nonce;
            job.credit_coord = eth_coord(channel);
            job.credit_addr = TT_ROUTE_LAND_CREDIT_ADDR(plan.track);
            job.out_coord = dram_coord(0u);
            job.out_addr = route_out_addr;
            job.stage_addr = route_stage_addr;
            job.waves = waves;
            add_ep32_job(programs[chip], coord, job);
        }
        for (const auto &[coord, jobs] : programs[chip]) {
            const std::array<uint32_t, 4> clear{};
            write_tile_bytes(api, chip, coord, route_line_addr, clear.data(), sizeof(clear));
        }
        load_ep32_programs(api, chip, programs[chip]);
    }
    const std::vector<EthEnd> ends = load_route_ends(api, plan, {{&uses, waves, nonce}});
    const auto at = std::chrono::steady_clock::now() + std::chrono::milliseconds(100);
    const std::vector<uint32_t> end_starts = start_route_ends(api, ends, chips, mhz, at);
    const std::vector<uint32_t> starts = start_ep32_chips(api, programs, mhz, at);
    check_ep32_lead(at, "route bench");
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    RouteRun run;
    std::string stuck;
    for (size_t chip = 0; chip < chips; ++chip) {
        const Ep32Run r = finish_ep32_chip(api, chip, programs[chip], deadline, stuck);
        run.drain_us = std::max(run.drain_us, double(int32_t(r.end - starts[chip])) / mhz);
    }
    run.eth_us = finish_route_ends(api, ends, end_starts, 0u, nonce, mhz, deadline, stuck);
    hold_eth_ends(api, ends);
    if (!stuck.empty()) {
        throw std::runtime_error("route bench: did not finish:" + stuck);
    }
    std::vector<uint32_t> got(plan.row_bytes / 4u);
    for (const RouteRow &r : rows) {
        for (const uint32_t dest : route_row_dests(r)) {
            read_tile_bytes(api, dest, dram_coord(0u), route_out_addr + uint64_t(r.index) * plan.row_bytes, got.data(),
                            plan.row_bytes);
            for (uint32_t i = 0; i < got.size(); ++i) {
                if (got[i] != route_word(r, nonce, i)) {
                    throw std::runtime_error("route bench: wave " + std::to_string(r.wave) + " chip " +
                                             std::to_string(r.source) + " user " + std::to_string(r.user) + " rank " +
                                             std::to_string(r.rank) + "'s row on chip " + std::to_string(dest) +
                                             " differs at word " + std::to_string(i));
                }
            }
            run.checked += got.size();
        }
    }
    uint64_t busiest = 0;
    for (const auto &[link, bytes] : link_bytes) {
        busiest = std::max(busiest, bytes);
    }
    run.floor_us = double(busiest) / eth_link_bytes_per_us;
    run.cut_us = route_cut_floor(ports, grid, link_bytes);
    run.rows = rows.size();
    return run;
}

// The routed dispatch's L1. The land worker: every landing end's ring and the chip's own landing ring from the
// dispatch's landing, the place maps' stage, the land job's credit stage and the route job's row table and flag. The
// route worker: each ring's pieces, the lines its rings' consumers post to, the producers' and the routes' counts, the
// spread's line for the combine's own places, the stage, each wave's routes and the overflow rows.
constexpr uint32_t routed_own_slots = TT_EP32_CHIP_USERS * TT_EP32_TOP_K;
constexpr uint32_t routed_line_stage = TT_EP32_IMAGE_END;
constexpr uint32_t routed_rows_ready = routed_line_stage + TT_EP32_ROUTE_RINGS * 16u;
constexpr uint32_t routed_state = TT_EP32_IMAGE_END;
constexpr uint32_t routed_lines = routed_state + 64u;
constexpr uint32_t routed_rows_count = routed_lines + TT_EP32_ROUTE_RINGS * 16u;
constexpr uint32_t routed_routes_count = routed_rows_count + TT_EP32_FLAG_STRIDE;
constexpr uint32_t routed_land_line = routed_routes_count + TT_EP32_FLAG_STRIDE; // The combine's own places.
constexpr uint32_t routed_stage = routed_land_line + 16u;
constexpr uint32_t routed_routes = (routed_stage + TT_EP32_ROUTE_STAGE_BYTES + 63u) & ~63u;
constexpr uint32_t routed_overflow = (routed_routes + TT_EP32_ATTN_WAVES * sizeof(TtEp32Route) + 63u) & ~63u;
// Past one wave the other waves' attention side broadcasts into every worker's input region (tt_ep32_l1.cpp), so the
// land worker's rings go below the programs, past what either worker keeps at the image's end.
constexpr uint32_t routed_wave_land = routed_overflow + routed_own_slots * route_slot_bytes;
static_assert(TT_EP32_ROUTE_RINGS * 4u <= 64u && routed_rows_ready + TT_EP32_FLAG_STRIDE <= TT_EP32_INPUT_ADDR &&
              routed_wave_land <= TT_EP32_PROGRAM_ADDR);
// The wave layer's combine route job's overflow rows, TT_EP32_ROUTE_OVERFLOW, and its maps by wave (TtEp32RouteJob
// index_addr), on the combine's planner, which holds none of the land job's rings or the attention's stages there.
constexpr uint32_t combine_wave_overflow = routed_overflow;
constexpr uint32_t combine_wave_index = combine_wave_overflow + TT_EP32_ROUTE_OVERFLOW * route_slot_bytes;
constexpr uint32_t combine_wave_index_end =
    combine_wave_index + (TT_EP32_ATTN_WAVES + 1u) * 4u + TT_EP32_CHIP_EXPERTS * TT_EP32_EXPERT_ROWS * 2u;
static_assert(TT_EP32_CHIP_EXPERTS * TT_EP32_EXPERT_ROWS <= 0x10000u && combine_wave_index_end <= TT_EP32_PROGRAM_ADDR);

// One chip's routed dispatch: its route job's rings (its ends' own streams, then its own landing ring) and the land
// job's (its landing ends' rings, then its own).
struct RoutedChip {
    uint32_t route = 0, land = 0;
    TtEp32RouteJob job{};
    TtEp32LandJob land_job{};
};

// Chip `chip`'s route job on `route`, transfer `nonce`: its rings its ends' own streams, their freed lines in `uses`,
// and its first hops to every other chip; the caller sets the chip's own.
TtEp32RouteJob plan_route_job(const RoutePlan &plan, size_t chip, uint32_t route, uint32_t nonce, RouteUses &uses) {
    TtEp32RouteJob r{};
    r.nonce = nonce;
    r.kind = TT_EP32_KIND_ROUTE;
    r.chip = uint32_t(chip);
    r.xfer_nonce = nonce;
    r.row_bytes = route_row_bytes;
    r.slot_bytes = route_slot_bytes;
    r.state_addr = routed_state;
    r.stage_addr = routed_stage;
    r.overflow_addr = routed_overflow;
    r.overflow_rows = routed_own_slots;
    r.rows_addr = TT_EP32_ROWS_ADDR;
    r.rows_count_addr = routed_rows_count;
    std::map<uint32_t, uint32_t> ring_of; // An own stream's end channel to its ring.
    for (const RouteEndPlan &e : plan.ends) {
        if (e.end.chip != chip || e.feeders.empty() || e.feeders.front() != route_own) {
            continue;
        }
        RouteEndUse &use = uses[{chip, e.end.channel}];
        ring_of[e.end.channel] = r.rings;
        use.freed_coord = route;
        use.freed_addr = routed_lines + r.rings * 16u;
        r.ring[r.rings++] = {eth_coord(e.end.channel), route_tx_ring(plan, e, 0u), e.slots, 0u, use.freed_addr};
    }
    for (size_t dest = 0; dest < TT_EP32_CHIPS; ++dest) {
        for (uint32_t lane = 0; lane < EthGrid::lanes; ++lane) {
            const auto it =
                dest < plan.routes.route.size() ? ring_of.find(plan.routes.route[chip][dest][lane]) : ring_of.end();
            r.first_hop[dest][lane] = uint8_t(it == ring_of.end() ? TT_ROUTE_NONE : it->second);
        }
    }
    return r;
}

// Chip `chip`'s route and land jobs on `route` and `land`, its landing rings from land_addr to land_end there, each
// end's up to route_land_slots slots, and what its ends use there (`uses`).
RoutedChip plan_routed_chip(const RoutePlan &plan, size_t chip, uint32_t route, uint32_t land, uint32_t nonce,
                            uint32_t waves, uint32_t land_addr, uint32_t land_end, RouteUses &uses) {
    RoutedChip c;
    c.route = route;
    c.land = land;
    c.job = plan_route_job(plan, chip, route, nonce, uses);
    TtEp32RouteJob &r = c.job;
    TtEp32LandJob &l = c.land_job;
    r.routes_addr = routed_routes;
    r.rows_ready_addr = routed_rows_ready;
    l.nonce = nonce;
    l.kind = TT_EP32_KIND_LAND;
    l.xfer_nonce = nonce;
    l.row_bytes = route_row_bytes;
    l.slot_bytes = route_slot_bytes;
    l.waves = waves;
    l.line_stage = routed_line_stage;
    const size_t landing = size_t(std::count_if(plan.ends.begin(), plan.ends.end(),
                                                [&](const RouteEndPlan &e) { return e.end.chip == chip && e.lands; }));
    const uint32_t own_bytes = routed_own_slots * route_slot_bytes;
    const uint32_t slots =
        land_end > land_addr + own_bytes
            ? std::min(route_land_slots, uint32_t((land_end - land_addr - own_bytes) /
                                                  (std::max<size_t>(landing, 1u) * route_slot_bytes)))
            : 0u;
    if (slots < 2u) {
        throw std::runtime_error("routed dispatch: chip " + std::to_string(chip) + "'s " + std::to_string(landing) +
                                 " landing rings leave under 2 slots each in the land worker's L1");
    }
    uint32_t at = land_addr;
    for (const RouteEndPlan &e : plan.ends) {
        if (e.end.chip != chip || !e.lands) {
            continue;
        }
        RouteEndUse &use = uses[{chip, e.end.channel}];
        use.land_coord = land;
        use.land_addr = at;
        use.land_slots = slots;
        l.ring[l.rings++] = {land, at, slots, eth_coord(e.end.channel), TT_ROUTE_LAND_CREDIT_ADDR(plan.track)};
        at += slots * route_slot_bytes;
    }
    const uint32_t own = r.rings, own_line = routed_lines + own * 16u;
    r.ring[r.rings++] = {land, at, routed_own_slots, 0u, own_line};
    l.ring[l.rings++] = {land, at, routed_own_slots, route, own_line};
    at += routed_own_slots * route_slot_bytes;
    if (r.rings > TT_EP32_ROUTE_RINGS || l.rings > TT_EP32_ROUTE_RINGS) {
        throw std::runtime_error("routed dispatch: chip " + std::to_string(chip) + "'s " + std::to_string(l.rings) +
                                 " landing rings pass TT_EP32_ROUTE_RINGS");
    }
    for (uint32_t lane = 0; lane < EthGrid::lanes; ++lane) {
        r.first_hop[chip][lane] = uint8_t(own);
    }
    return c;
}

// The land job's places on chip `chip`'s MoE `m`: its experts' hubs, past their tokens their spills, the maps to
// map_coord (TtEp32LandJob).
void land_onto_moe(TtEp32LandJob &l, size_t chip, const MoeChip &m, uint32_t map_coord) {
    l.first_expert = uint32_t(chip) * TT_EP32_CHIP_EXPERTS;
    std::copy(m.hubs.begin(), m.hubs.end(), l.hub);
    l.stage_addr = m.token_stage;
    l.hub_tokens = m.blocks * TT_EP32_TOKEN_BLOCK;
    l.units_addr = dispatch_slot_addr;
    l.done_addr = dispatch_done_addr;
    for (uint32_t e = 0; e < TT_EP32_CHIP_EXPERTS; ++e) {
        l.spill_coord[e] = m.spill_coord[e];
        l.spill_addr[e] = moe_spill_at(e);
    }
    l.map_coord = map_coord;
    l.map_addr = dispatch_map_addr;
    l.map_count_addr = dispatch_map_count_addr;
    l.map_stage = dispatch_map_stage;
}

// The routed dispatch and the MoE on all 32 chips, one launch: each chip's route job puts its users' rows on the
// routed transfer's rings a wave at a time, and its land job places the landed rows on the experts' hubs, which pack
// and broadcast them (TtEp32RouteJob, TtEp32LandJob, TtEp32HubJob tokens_from). The host stands in for the producers
// (the route job's table goes to the land worker) and writes every wave's routes up front, so the times are the
// host's.
DispatchRun run_ep32_routed_dispatch(TtSimApi &api, const EthPorts &ports, const EthGrid &grid, double mhz,
                                     const Ep32MoeShape &shape, uint32_t hot, uint32_t waves) {
    const size_t chips = ports.size();
    if (waves == 0 || waves > TT_EP32_ATTN_WAVES) {
        throw std::runtime_error("routed dispatch: 1 to " + std::to_string(TT_EP32_ATTN_WAVES) + " waves");
    }
    std::vector<DispatchUsers> d;
    for (uint32_t w = 0; w < waves; ++w) {
        d.push_back(dispatch_users(chips, shape.blocks, dispatch_seed + w));
        if (hot != TT_EP32_NO_EXPERT) {
            force_hot_expert(d.back(), hot);
        }
    }
    const RoutePlan plan = plan_route(ports, grid, 1u, route_row_bytes, route_every_slot);
    const uint32_t nonce = ep32_nonce();
    std::vector<MoeChip> moe;
    std::vector<RoutedChip> routed;
    std::vector<Ep32Programs> programs(chips);
    std::vector<MoeWeights> weights;
    RouteUses uses;
    for (size_t chip = 0; chip < chips; ++chip) {
        const std::vector<TensixWorker> workers = chip_workers(api, chip);
        moe.push_back(plan_moe_chip(workers, {}, {}, shape.groups, shape.blocks));
        MoeChip &m = moe.back();
        m.token_stage = dispatch_token_stage_addr;
        std::vector<uint32_t> taken = m.reader_coords;
        taken.insert(taken.end(), m.hubs.begin(), m.hubs.end());
        const std::vector<uint32_t> free = ep32_free_workers(chip, workers, taken, 2u, "the routed dispatch's workers");
        routed.push_back(plan_routed_chip(plan, chip, free[0], free[1], nonce, waves, dispatch_land_addr,
                                          dispatch_land_addr + dispatch_land_bytes, uses));
        RoutedChip &c = routed.back();
        std::tie(c.job.rows_rect, c.job.rows_tiles) = ep32_worker_rect({TensixWorker{c.land, 0u, 0u}});
        c.job.producers = 1u;
        land_onto_moe(c.land_job, chip, m, m.hubs[0]);
        const std::vector<uint8_t> zeros(routed_routes - routed_state);
        write_tile_bytes(api, chip, c.route, routed_state, zeros.data(), zeros.size());
        write_u32(api, open_tile_l1(api, chip, c.land, routed_rows_ready), 0u);
        for (uint32_t w = 0; w < waves; ++w) {
            write_tile_bytes(api, chip, c.route, routed_routes + w * uint32_t(sizeof(TtEp32Route)), &d[w].route[chip],
                             sizeof(TtEp32Route));
        }
        add_ep32_job(programs[chip], c.route, c.job);
        loop_ep32_job(
            programs[chip], c.route, waves,
            {ep32_wave_patch(offsetof(TtEp32RouteJob, wave), TT_EP32_PATCH_STEP, 1u),
             ep32_wave_patch(offsetof(TtEp32RouteJob, routes_addr), TT_EP32_PATCH_STEP, uint32_t(sizeof(TtEp32Route)))},
            false);
        add_ep32_job(programs[chip], c.land, c.land_job);
        load_dispatch_hubs(api, chip, m, c.land_job.map_coord, nonce, programs[chip]);
        weights.push_back(moe_weights(c.land_job.hub_tokens, 2029u + uint32_t(chip)));
        write_moe_strips(api, chip, m, weights.back(), 0u);
        load_moe_chip(api, chip, m, weights.back(), nonce, MoeRows{0u, 0u}, 0u, programs[chip]);
        load_ep32_programs(api, chip, programs[chip]);
    }
    const std::vector<EthEnd> ends = load_route_ends(api, plan, {{&uses, waves, nonce}});
    const auto at = std::chrono::steady_clock::now() + std::chrono::milliseconds(100);
    const std::vector<uint32_t> end_starts = start_route_ends(api, ends, chips, mhz, at);
    const std::vector<uint32_t> starts = start_ep32_chips(api, programs, mhz, at);
    check_ep32_lead(at, "routed dispatch");
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    for (uint32_t w = 0; w < waves; ++w) {
        for (size_t chip = 0; chip < chips; ++chip) {
            const RoutedChip &c = routed[chip];
            const uint64_t ready = open_tile_l1(api, chip, c.land, routed_rows_ready);
            while (read_u32(api, ready) != tt_nonce_add(nonce, w)) {
                if (std::chrono::steady_clock::now() > deadline) {
                    throw std::runtime_error("routed dispatch: chip " + std::to_string(chip) +
                                             " placed no rows for wave " + std::to_string(w));
                }
            }
            std::array<TtEp32Row, TT_EP32_CHIP_USERS * TT_EP32_TOP_K> table;
            read_tile_bytes(api, chip, c.land, TT_EP32_ROWS_ADDR, table.data(), sizeof(table));
            for (uint32_t i = 0; i < table.size(); ++i) {
                const std::vector<uint16_t> &row = d[w].rows[chip * TT_EP32_CHIP_USERS + i / TT_EP32_TOP_K];
                write_tile_bytes(api, chip, table[i].coord, table[i].addr, row.data(), route_row_bytes);
            }
            write_u32(api, open_tile_l1(api, chip, c.route, routed_rows_count), 1u);
        }
    }
    DispatchRun run;
    std::string stuck;
    for (size_t chip = 0; chip < chips; ++chip) {
        const Ep32Run span = finish_ep32_chip(api, chip, programs[chip], deadline, stuck);
        if (!stuck.empty()) {
            continue;
        }
        const uint32_t land_end =
            compose_last_end(api, chip, {routed[chip].land}, programs[chip], TT_EP32_KIND_LAND, starts[chip]);
        run.pick_us = std::max(run.pick_us, double(land_end - starts[chip]) / mhz);
        run.us = std::max(run.us, double(span.end - starts[chip]) / mhz);
    }
    run.ag_us = finish_route_ends(api, ends, end_starts, 0u, nonce, mhz, deadline, stuck);
    hold_eth_ends(api, ends);
    if (!stuck.empty()) {
        throw std::runtime_error("routed dispatch: did not finish:" + stuck);
    }
    for (size_t chip = 0; chip < chips; ++chip) {
        run.checked += check_sized_dispatch_chip(api, chip, moe[chip], moe[chip].hubs[0], d, weights[chip], nonce,
                                                 chip == 0 || chip == chips - 1u, true);
    }
    return run;
}

// The routed combine's places on the spread worker (CombinePlaces): a row's tail on a 32-byte boundary.
static_assert(route_row_bytes == combine_row_bytes && combine_land_addr % 32u == 0u);

// Chip `chip`'s experts' tokens as the routed dispatch's land job places them, one per (owner, user, rank) of `d`
// routed to the expert, in owner, user and rank order: their maps, [expert][TT_EP32_EXPERT_ROWS], flagged `nonce`.
std::vector<TtEp32MapEntry> routed_maps(const DispatchUsers &d, size_t chip, uint32_t nonce) {
    std::vector<TtEp32MapEntry> maps(TT_EP32_CHIP_EXPERTS * TT_EP32_EXPERT_ROWS);
    std::array<uint32_t, TT_EP32_CHIP_EXPERTS> tokens{};
    for (size_t o = 0; o < d.route.size(); ++o) {
        for (uint32_t u = 0; u < TT_EP32_CHIP_USERS; ++u) {
            for (uint32_t k = 0; k < TT_EP32_TOP_K; ++k) {
                const uint32_t expert = d.route[o].expert[u][k];
                if (expert / TT_EP32_CHIP_EXPERTS != chip) {
                    continue;
                }
                const uint32_t e = expert % TT_EP32_CHIP_EXPERTS;
                if (tokens[e] == TT_EP32_EXPERT_ROWS) {
                    throw std::runtime_error("routed combine: expert " + std::to_string(expert) + " past " +
                                             std::to_string(TT_EP32_EXPERT_ROWS) + " tokens");
                }
                maps[e * TT_EP32_EXPERT_ROWS + tokens[e]++] = {nonce, uint32_t(o), u, k};
            }
        }
    }
    return maps;
}

// Chip `chip`'s combine route job on its planner (TtEp32RouteJob maps_addr), its state cleared: the maps of `nonce` at
// maps_addr, their count at count_addr, over routed transfer `xfer_nonce`; its ends land on the spread worker by place,
// at `places` (`uses`).
TtEp32RouteJob plan_combine_route(TtSimApi &api, const RoutePlan &plan, size_t chip, const MoeCombineChip &cc,
                                  uint32_t nonce, uint32_t xfer_nonce, uint32_t maps_addr, uint32_t count_addr,
                                  const CombinePlaces &places, RouteUses &uses) {
    const std::vector<uint8_t> zeros(routed_routes - routed_state);
    write_tile_bytes(api, chip, cc.planner, routed_state, zeros.data(), zeros.size());
    TtEp32RouteJob job = plan_route_job(plan, chip, cc.planner, xfer_nonce, uses);
    job.nonce = nonce;
    job.maps_addr = maps_addr;
    job.routes_count_addr = count_addr;
    job.routes_count = 1u;
    job.first_expert = uint32_t(chip) * TT_EP32_CHIP_EXPERTS;
    job.land_coord = cc.spread;
    job.land_addr = places.addr;
    job.land_sets = places.sets;
    job.land_line_addr = routed_land_line;
    job.rows_rect = cc.moe.rect;
    job.rows_tiles = cc.moe.tiles;
    job.rows_ready_addr = TT_EP32_ROWS_READY_ADDR;
    job.producers = uint32_t(cc.moe.reader_coords.size());
    for (uint32_t lane = 0; lane < EthGrid::lanes; ++lane) {
        job.first_hop[chip][lane] = TT_ROUTE_LAND;
    }
    for (const RouteEndPlan &e : plan.ends) {
        if (e.end.chip == chip && e.lands) {
            RouteEndUse &use = uses[{chip, e.end.channel}];
            use.land_coord = cc.spread;
            use.land_addr = places.addr;
            use.land_sets = places.sets;
        }
    }
    return job;
}

// Chip `chip`'s spread job on the routed combine `xfer_nonce`'s rows, `sets` waves of places (TtEp32SpreadJob
// routed): it frees them to the chip's landing ends and to the combine's route job on the planner.
TtEp32SpreadJob routed_spread_job(const RoutePlan &plan, size_t chip, const MoeCombineChip &cc, size_t chips,
                                  uint32_t nonce, uint32_t xfer_nonce, const CombinePlaces &places) {
    TtEp32SpreadJob spread = combine_spread_job(chip, cc, chips, nonce);
    spread.routed = 1u;
    spread.xfer_nonce = xfer_nonce;
    spread.land_addr = places.addr;
    spread.land_sets = places.sets;
    for (const RouteEndPlan &e : plan.ends) {
        if (e.end.chip == chip && e.lands) {
            spread.line_coord[spread.lines] = eth_coord(e.end.channel);
            spread.line_addr[spread.lines++] = TT_ROUTE_LAND_CREDIT_ADDR(plan.track);
        }
    }
    spread.line_coord[spread.lines] = cc.planner;
    spread.line_addr[spread.lines++] = routed_land_line;
    return spread;
}

// The MoE and the routed combine on all 32 chips, one launch: each chip's experts' tokens as the routed dispatch's land
// job leaves them, its route job sending each token's output back to its owner's spread worker (TtEp32RouteJob
// maps_addr, TtEp32SpreadJob routed), each owner's top 4 there as its choosers would leave it.
MoeCombineRun run_ep32_routed_combine(TtSimApi &api, const EthPorts &ports, const EthGrid &grid, double mhz,
                                      const Ep32MoeShape &shape) {
    const size_t chips = ports.size();
    if (chips > TT_EP32_CHIPS || chips < moe_combine_checked_owners) {
        throw std::runtime_error("routed combine: " + std::to_string(moe_combine_checked_owners) + " to 32 chips");
    }
    const DispatchUsers d = dispatch_users(chips, shape.blocks, dispatch_seed);
    const RoutePlan plan = plan_route(ports, grid, 1u, route_row_bytes, route_every_slot);
    const uint32_t nonce = ep32_nonce();
    std::vector<MoeCombineChip> c;
    std::vector<MoeWeights> weights;
    std::vector<OwnerData> owners;
    std::vector<Ep32Programs> programs(chips);
    RouteUses uses;
    for (size_t chip = 0; chip < chips; ++chip) {
        c.push_back(plan_moe_combine_chip(chip, chip_workers(api, chip), shape, {}, {}));
        const MoeCombineChip &cc = c.back();
        const std::vector<TtEp32MapEntry> maps = routed_maps(d, chip, nonce);
        MoeTokens tokens;
        std::array<uint32_t, TT_EP32_CHIP_EXPERTS> pairs;
        for (uint32_t e = 0; e < TT_EP32_CHIP_EXPERTS; ++e) {
            for (uint32_t t = 0; t < TT_EP32_EXPERT_ROWS && maps[e * TT_EP32_EXPERT_ROWS + t].nonce == nonce; ++t) {
                tokens[e].push_back({maps[e * TT_EP32_EXPERT_ROWS + t].source, maps[e * TT_EP32_EXPERT_ROWS + t].user});
            }
            pairs[e] = uint32_t(tokens[e].size() + 1u) / 2u;
        }
        weights.push_back(moe_token_weights(d, chip, shape.blocks, tokens));
        write_moe_strips(api, chip, cc.moe, weights.back(), 0u);
        load_moe_chip(api, chip, cc.moe, weights.back(), nonce, MoeRows{cc.planner, routed_rows_count}, 0u,
                      programs[chip]);
        write_moe_inputs(api, chip, cc.moe, weights.back(), pairs, nonce);
        write_tile_bytes(api, chip, cc.planner, combine_maps_addr, maps.data(), maps.size() * sizeof(TtEp32MapEntry));
        write_u32(api, open_tile_l1(api, chip, cc.planner, combine_maps_count_addr), 1u);
        add_ep32_job(programs[chip], cc.planner,
                     plan_combine_route(api, plan, chip, cc, nonce, nonce, combine_maps_addr, combine_maps_count_addr,
                                        combine_layer_places, uses));
        owners.push_back(owner_data(3001u + uint32_t(chip)));
        load_combine_owner(api, chip, cc, d, owners.back(), nonce, false, {},
                           routed_spread_job(plan, chip, cc, chips, nonce, nonce, combine_layer_places),
                           programs[chip]);
        load_ep32_programs(api, chip, programs[chip]);
    }
    const std::vector<EthEnd> ends = load_route_ends(api, plan, {{&uses, 1u, nonce}});
    const auto at = std::chrono::steady_clock::now() + std::chrono::milliseconds(100);
    const std::vector<uint32_t> end_starts = start_route_ends(api, ends, chips, mhz, at);
    const std::vector<uint32_t> starts = start_ep32_chips(api, programs, mhz, at);
    check_ep32_lead(at, "routed combine");
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    MoeCombineRun run;
    std::string stuck;
    finish_moe_combine(api, c, programs, programs, starts, mhz, deadline, run, stuck);
    run.eth_us = finish_route_ends(api, ends, end_starts, 0u, nonce, mhz, deadline, stuck);
    hold_eth_ends(api, ends);
    if (!stuck.empty()) {
        throw std::runtime_error("routed combine: did not finish:" + stuck);
    }
    run.checked = check_moe_combine(api, c, d, weights, owners, moe_combine_spread_owners(chips));
    return run;
}

// Chip `chip`'s norm workers' sends for the routed dispatch: each chooser its user's experts to the route job's routes
// on `route` and its top 4 to the spread worker; every shard its users' rows once the route job's table, flagged
// `nonce`, is out (TtEp32NormJob rows_addr).
OwnerSendLists routed_layer_sends(uint32_t route, uint32_t spread, uint32_t nonce) {
    OwnerSendLists sends;
    for (uint32_t u = 0; u < owner_users; ++u) {
        OwnerSends &chooser = sends[u / 2u][u % 2u];
        constexpr uint32_t row = sizeof(TtEp32Route::expert[0]);
        chooser.sends.push_back({owner_top4_addr, route, routed_routes + u * row, row});
        chooser.counts.push_back({route, routed_routes_count});
        spread_top4(chooser, spread, u);
    }
    for (auto &pair : sends) {
        for (OwnerSends &shard : pair) {
            shard.rows_count = {route, routed_rows_count};
            shard.rows_nonce = nonce;
        }
    }
    return sends;
}

// The map worker holds the maps, the combine route job's L1 and a gate's stage.
static_assert(dispatch_map_count_addr + TT_EP32_FLAG_STRIDE <= layer_gate_stage_addr &&
              routed_routes + TT_EP32_ATTN_WAVES * sizeof(TtEp32Route) <= dispatch_map_addr);

// The dispatch's route job on `route` with the owner's norm shards as its producers: the choosers' routes counted in
// there (`sends`), its table to every MoE side worker (TtEp32NormJob rows_addr).
void route_from_norms(TtEp32RouteJob &job, const MoeCombineChip &cc, uint32_t route, const OwnerSendLists &sends) {
    job.routes_count_addr = routed_routes_count;
    job.routes_count = owner_count_hits(sends, route, routed_routes_count);
    job.rows_addr = ep32_counter(ep32_counter_dispatch_rows);
    job.rows_ready_addr = ep32_counter(ep32_counter_dispatch_ready);
    job.rows_rect = cc.moe.rect;
    job.rows_tiles = cc.moe.tiles;
    job.producers = owner_pairs * TT_EP32_NORM_SHARDS;
}

// The gate job on `coord` that posts routed transfer `run`'s start on every end of chip `chip` once each has left
// transfer wait_run's result `wait_nonce` (TtEp32GateJob).
TtEp32GateJob route_gate_job(TtSimApi &api, const RoutePlan &plan, size_t chip, uint32_t coord, uint32_t run,
                             uint32_t wait_run, uint32_t wait_nonce, uint32_t nonce) {
    TtEp32GateJob job{};
    job.nonce = nonce;
    job.kind = TT_EP32_KIND_GATE;
    job.run = run;
    job.wait_run = wait_run;
    job.wait_nonce = wait_nonce;
    job.stage_addr = layer_gate_stage_addr;
    job.go_addr = ep32_counter(ep32_counter_go);
    for (const RouteEndPlan &e : plan.ends) {
        if (e.end.chip != chip) {
            continue;
        }
        if (job.ends == TT_EP32_SIZE_ENDS) {
            throw std::runtime_error("route gate: chip " + std::to_string(chip) + " has more than " +
                                     std::to_string(TT_EP32_SIZE_ENDS) + " ETH ends");
        }
        job.clock_offset[job.ends] = wall_clock_offset(api, chip, coord, eth_coord(e.end.channel));
        job.end_coord[job.ends++] = eth_coord(e.end.channel);
    }
    job.posts = job.ends;
    return job;
}

// The owner phase, the routed dispatch, the MoE and the routed combine on every chip, routed transfers 0 and 1 of one
// launch: each owner's choosers give its route job their users' experts and its norm workers send the rows by the
// route job's table; the land job puts each landed row on its expert's hub; once every end of the chip has left the
// dispatch, a gate job posts the combine's start ahead of the combine's route job on the map worker, and the combine's
// norm takes the owner phase's residual. With `repeats` above 1 the strips stay in DRAM and each launch draws new
// users; the slowest launch is returned.
MoeCombineRun run_ep32_routed_layer(TtSimApi &api, const EthPorts &ports, const EthGrid &grid, double mhz,
                                    const Ep32MoeShape &shape, uint32_t repeats) {
    const size_t chips = ports.size();
    if (chips * TT_EP32_CHIP_EXPERTS != TT_EP32_EXPERTS) {
        throw std::runtime_error("routed MoE layer bench: the routers choose among " + std::to_string(TT_EP32_EXPERTS) +
                                 " experts, so " + std::to_string(TT_EP32_EXPERTS / TT_EP32_CHIP_EXPERTS) + " chips");
    }
    const RoutePlan plan = plan_route(ports, grid, 1u, route_row_bytes, route_every_slot);
    std::vector<MoeCombineChip> c;
    std::vector<std::array<uint32_t, 2>> roles; // Each chip's dispatch route and land workers.
    std::vector<MoeWeights> weights;
    for (size_t chip = 0; chip < chips; ++chip) {
        const std::vector<TensixWorker> workers = chip_workers(api, chip);
        c.push_back(plan_moe_combine_chip(chip, workers, shape, {}, {}));
        c.back().moe.token_stage = dispatch_token_stage_addr;
        const std::vector<uint32_t> free =
            ep32_free_workers(chip, workers, c.back().taken, 2u, "the routed dispatch's workers");
        roles.push_back({free[0], free[1]});
        weights.push_back(moe_weights(TT_EP32_TOKEN_BLOCK, 2029u + uint32_t(chip)));
        write_moe_strips(api, chip, c.back().moe, weights.back(), 0u);
    }
    const auto launch = [&](uint32_t seed, const std::vector<size_t> &checked_owners) {
        MoeLayerUsers l = moe_layer_users(chips, shape.blocks, seed);
        // The combine's tags differ from the dispatch's in the top bit. The owner phase's own nonce, as its norm
        // workers' next job, the combine's norm, exchanges its sums in place.
        const uint32_t nonce = ep32_nonce(), combine_nonce = nonce ^ 0x80000000u, owner_nonce = nonce ^ 0x40000000u;
        std::vector<Ep32Programs> programs(chips);
        RouteUses dispatch_uses, combine_uses;
        for (size_t chip = 0; chip < chips; ++chip) {
            const MoeCombineChip &cc = c[chip];
            const auto [route, land] = roles[chip];
            const OwnerSendLists sends = routed_layer_sends(route, cc.spread, nonce);
            RoutedChip r = plan_routed_chip(plan, chip, route, land, nonce, 1u, dispatch_land_addr,
                                            dispatch_land_addr + dispatch_land_bytes, dispatch_uses);
            route_from_norms(r.job, cc, route, sends);
            land_onto_moe(r.land_job, chip, cc.moe, cc.planner);
            const std::vector<uint8_t> zeros(routed_routes - routed_state);
            write_tile_bytes(api, chip, route, routed_state, zeros.data(), zeros.size());
            add_ep32_job(programs[chip], route, r.job);
            add_ep32_job(programs[chip], land, r.land_job);
            load_dispatch_hubs(api, chip, cc.moe, cc.planner, nonce, programs[chip]);
            load_moe_chip(api, chip, cc.moe, weights[chip], nonce, MoeRows{cc.planner, routed_rows_count}, 0u,
                          programs[chip]);
            load_owner_chip(api, cc.owner, std::span(&l.owners[chip], 1u), owner_nonce, 0u, {}, sends, programs[chip]);
            add_ep32_job(programs[chip], cc.planner, route_gate_job(api, plan, chip, cc.planner, 1u, 0u, nonce, nonce));
            add_ep32_job(programs[chip], cc.planner,
                         plan_combine_route(api, plan, chip, cc, nonce, combine_nonce, dispatch_map_addr,
                                            dispatch_map_count_addr, combine_layer_places, combine_uses));
            load_combine_owner(api, chip, cc, l.d, l.owners[chip], nonce, true, {},
                               routed_spread_job(plan, chip, cc, chips, nonce, combine_nonce, combine_layer_places),
                               programs[chip]);
            load_ep32_programs(api, chip, programs[chip]);
        }
        const std::vector<EthEnd> ends =
            load_route_ends(api, plan, {{&dispatch_uses, 1u, nonce}, {&combine_uses, 1u, combine_nonce}});
        const auto at = std::chrono::steady_clock::now() + std::chrono::milliseconds(100);
        const std::vector<uint32_t> end_starts = start_route_ends(api, ends, chips, mhz, at);
        const std::vector<uint32_t> starts = start_ep32_chips(api, programs, mhz, at);
        check_ep32_lead(at, "routed MoE layer");
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        MoeCombineRun run;
        std::string stuck;
        finish_moe_combine(api, c, programs, programs, starts, mhz, deadline, run, stuck);
        run.ag_us = finish_route_ends(api, ends, end_starts, 0u, nonce, mhz, deadline, stuck);
        run.eth_us = finish_route_ends(api, ends, end_starts, 1u, combine_nonce, mhz, deadline, stuck);
        hold_eth_ends(api, ends);
        if (!stuck.empty()) {
            throw std::runtime_error("routed MoE layer: did not finish:" + stuck);
        }
        for (size_t chip = 0; chip < chips; ++chip) {
            const uint32_t end =
                compose_last_end(api, chip, {roles[chip][1]}, programs[chip], TT_EP32_KIND_LAND, starts[chip]);
            run.pick_us = std::max(run.pick_us, double(end - starts[chip]) / mhz);
        }
        // The combine adds onto the owner phase's residual with the choosers' weights.
        for (size_t chip = 0; chip < chips; ++chip) {
            for (uint32_t u = 0; u < owner_users; ++u) {
                l.owners[chip].residual[u] = l.want[chip][u].residual;
                l.owners[chip].output_weights[u] = l.want[chip][u].weights;
            }
        }
        run.checked = check_moe_combine(api, c, l.d, weights, l.owners, checked_owners);
        return run;
    };
    return moe_layer_launches(chips, repeats, launch);
}

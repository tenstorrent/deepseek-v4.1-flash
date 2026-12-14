// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// The pump (eth_abi.h, TtPumpConfig) and its bench: every chip sends rows to the chips some line or ring distance
// away, on both lanes; or, as the dispatch, each of its users' rows to the chips of the user's experts, a row a first
// hop that branches where its chips' routes part; or, as the combine, each expert's BF16 row for a user back to the
// user's chip, as two pieces; or, as an AG8, each of its rows to the other 7 chips of its block down one of 4 trees in
// turn (pump_ag8_routes). Each end's hub job sends its own rows and relays the pieces that land on its end, by the
// grid's routes (a2a_routes) or the AG8's, into the next pumps, and writes the rows that end their path there into a
// sink worker's L1, where rows land in real use.

constexpr uint8_t erisc_pump_program[] = {
#include "erisc_pump.inc"
};
static_assert(TT_ETH_FW_ADDR + sizeof(erisc_pump_program) <= TT_ETH_FW_END, "the ERISC image overlaps base firmware");
static_assert(TT_PUMP_CLAIM_ADDR + 16u <= TT_ETH_STAGE_ADDR &&
              TT_PUMP_STAGE_ADDR(TT_PUMP_PRODUCERS) <= TT_ETH_CONFIG_ADDR &&
              TT_ETH_CONFIG_ADDR + sizeof(TtPumpConfig) <= TT_ETH_FW_ADDR &&
              TT_ETH_RESULT_ADDR + sizeof(TtPumpResult) <= TT_PUMP_STOP_ADDR &&
              TT_PUMP_STOP_ADDR + 16u <= TT_ETH_LINES_ADDR + TT_ETH_LINES_BYTES);

// A hub worker's L1: its pump's landed line, then each next pump's freed line, its stop and result lines; the taken
// stage, then each next pump's claim; the branch area; the local ring, then its own rows.
constexpr uint32_t pump_line_addr = TT_EP32_INPUT_ADDR;
constexpr uint32_t pump_freed_addr(uint32_t p) {
    return pump_line_addr + 16u * (1u + p);
}
constexpr uint32_t pump_stop_addr = pump_freed_addr(TT_EP32_PUMP_NEXT);
constexpr uint32_t pump_result_addr = pump_stop_addr + 16u;
constexpr uint32_t pump_land_line_addr = pump_result_addr + 16u;
constexpr uint32_t pump_stage_addr = pump_line_addr + 256u;
constexpr uint32_t pump_branch_addr = pump_line_addr + 1024u;
constexpr uint32_t pump_local_addr = pump_branch_addr + TT_EP32_PUMP_BRANCH_BYTES;
static_assert(pump_land_line_addr + 16u <= pump_stage_addr &&
              pump_stage_addr + TT_EP32_PUMP_STAGE_BYTES <= pump_branch_addr && pump_local_addr % 64u == 0u);

// The physical tile of the ETH tile on `channel`, from its NoC 0 node id.
TensixWorker eth_tile(TtSimApi &api, size_t chip, uint32_t channel) {
    const uint32_t id = read_u32(api, open_tile_reg(api, chip, eth_coord(channel), noc0_reg_base + 0x44u));
    return {eth_coord(channel), id & 63u, (id >> 6) & 63u};
}

// The free worker nearest the ETH row in the first column from `column` rightwards, taken. An end's ETH tile is then
// reached from its workers on NoC 1 (up, then left) and reaches them on NoC 0 (right, then down) without either
// wrapping around the grid (tt-isa-documentation NoC/RoutingPaths.md).
TensixWorker take_worker_near(const std::vector<TensixWorker> &tiles, std::vector<bool> &taken, uint32_t column) {
    size_t best = tiles.size();
    for (size_t i = 0; i < tiles.size(); ++i) {
        const auto far = [&](size_t k) {
            return std::make_pair((tiles[k].x + bh_noc_columns - column) % bh_noc_columns, tiles[k].y);
        };
        if (!taken[i] && (best == tiles.size() || far(i) < far(best))) {
            best = i;
        }
    }
    if (best == tiles.size()) {
        throw std::runtime_error("pump bench: no free worker");
    }
    taken[best] = true;
    return tiles[best];
}

// The NoC with the shorter route from `from` to `to`: NoC 0 goes right then down, NoC 1 up then left.
uint32_t nearer_noc(TensixWorker from, TensixWorker to) {
    const uint32_t right = (to.x + bh_noc_columns - from.x) % bh_noc_columns;
    const uint32_t down = (to.y + bh_noc_rows - from.y) % bh_noc_rows;
    const uint32_t left = (from.x + bh_noc_columns - to.x) % bh_noc_columns;
    const uint32_t up = (from.y + bh_noc_rows - to.y) % bh_noc_rows;
    return left + up <= right + down ? 1u : 0u;
}

// A bench row: from chip `source` of route set `set` and class `cls` (its lane, or its tree on an AG8) to the chips of
// `dests`, all through one first hop; its payload by `id`, which the copies of a row through other first hops share.
struct PumpRow {
    size_t source;
    uint32_t set, cls, dests, id;
};

uint32_t pump_word(uint32_t id, uint32_t w, uint32_t nonce) {
    return (id + 1u) * 0x9E3779B1u ^ w * 0x85EBCA6Bu ^ nonce;
}

// The lane of the link on `channel` of `chip`.
uint32_t eth_lane(const EthPorts &ports, size_t chip, uint32_t channel) {
    return eth_lane_channels(ports, chip, ports[chip][channel].peer)[1] == channel ? 1u : 0u;
}

// The index of the end across the link from `end`.
static size_t eth_peer_index(const EthPorts &ports, const EthEnd &end) {
    const EthPort &port = ports[end.chip][end.channel];
    return eth_end_index({port.peer, port.remote_channel});
}

struct PumpShape {
    uint32_t rows, slots, row_bytes;
    uint32_t line, ring; // The line and ring distances rows go, 0 for none.
    uint32_t users;
    PumpCast cast;
    uint32_t ag8; // An AG8's rows a chip alongside the cast's (route set TT_EP32_PUMP_AG8), 0 for none.
    // The AG8's rows released in groups of group_users rows, gap_ns apart from the start; 0 for all at the start.
    uint32_t group_users, gap_ns;
};

// Chip t's hops from chip s along the line and around the ring, the shorter way.
std::array<uint32_t, 2> pump_hops(const EthGrid &grid, size_t s, size_t t) {
    const auto [sx, sy] = grid.at[s];
    const auto [tx, ty] = grid.at[t];
    const uint32_t up = (tx + EthGrid::ring - sx) % EthGrid::ring;
    return {uint32_t(std::abs(int(ty) - int(sy))), std::min(up, EthGrid::ring - up)};
}

// `rows` rows a (chip, lane) to each chip `line` apart on the line and to each `ring` around the ring.
std::vector<PumpRow> pump_line_rows(const EthGrid &grid, size_t chips, const PumpShape &shape) {
    std::vector<PumpRow> rows;
    for (size_t s = 0; s < chips; ++s) {
        for (size_t t = 0; t < chips; ++t) {
            const auto [line, ring] = pump_hops(grid, s, t);
            if (!(ring == 0u && line && line == shape.line) && !(line == 0u && ring && ring == shape.ring)) {
                continue;
            }
            for (uint32_t lane = 0; lane < EthGrid::lanes; ++lane) {
                for (uint32_t i = 0; i < shape.rows; ++i) {
                    rows.push_back({s, TT_EP32_PUMP_GRID, lane, 1u << t, uint32_t(rows.size())});
                }
            }
        }
    }
    return rows;
}

// Where hubs send pieces on: per chip, per way in (a channel, or eth_channels + class for a source's own rows of that
// class) and dest, the next channel, TT_A2A_LOCAL to land, or pump_unrouted.
constexpr uint8_t pump_unrouted = 0xFEu;
struct PumpRoutes {
    std::vector<std::array<std::array<uint8_t, TT_A2A_MAX_CHIPS>, eth_channels + TT_EP32_PUMP_CLASSES>> next;
};
// A hub's routes by route set (TT_EP32_PUMP_SETS).
using PumpRouteSets = std::array<PumpRoutes, TT_EP32_PUMP_SETS>;

uint32_t pump_next_hop(const PumpRoutes &routes, size_t chip, size_t dest, uint32_t cls, uint32_t arrived) {
    return routes.next[chip][arrived == TT_A2A_LOCAL ? eth_channels + cls : arrived][dest];
}

PumpRoutes pump_unrouted_routes(size_t chips) {
    PumpRoutes routes{
        std::vector<std::array<std::array<uint8_t, TT_A2A_MAX_CHIPS>, eth_channels + TT_EP32_PUMP_CLASSES>>(chips)};
    for (auto &chip : routes.next) {
        for (auto &way : chip) {
            way.fill(pump_unrouted);
        }
    }
    return routes;
}

// The grid's routes as the firmware's out_channel takes them (a2a_out_channel), a relay on its end's lane, own rows of
// class l on lane l.
PumpRoutes pump_grid_routes(const EthPorts &ports, const A2aRoutes &a2a) {
    PumpRoutes routes = pump_unrouted_routes(ports.size());
    for (size_t chip = 0; chip < ports.size(); ++chip) {
        for (size_t dest = 0; dest < ports.size(); ++dest) {
            for (uint32_t c = 0; c < eth_channels; ++c) {
                if (ports[chip][c].peer != SIZE_MAX) {
                    routes.next[chip][c][dest] = uint8_t(a2a_out_channel(a2a, chip, dest, eth_lane(ports, chip, c), c));
                }
            }
            for (uint32_t lane = 0; lane < EthGrid::lanes; ++lane) {
                routes.next[chip][eth_channels + lane][dest] =
                    uint8_t(a2a_out_channel(a2a, chip, dest, lane, TT_A2A_LOCAL));
            }
        }
    }
    return routes;
}

// Fails unless no relay can wait on a link that waits on it, over the paths of all of `sets` (their pieces share the
// links' rings): a path in on one link and out on another makes the first wait on the second. A path is each source's
// own way of a class its set routes to a dest, then hop by hop until it lands.
void pump_check_acyclic(const EthPorts &ports, std::span<const PumpRoutes> sets) {
    const size_t chips = ports.size(), links = chips * eth_channels;
    std::vector<std::set<size_t>> waits(links);
    for (const PumpRoutes &routes : sets) {
        for (size_t source = 0; source < chips; ++source) {
            for (uint32_t cls = 0; cls < TT_EP32_PUMP_CLASSES; ++cls) {
                for (size_t dest = 0; dest < chips; ++dest) {
                    size_t chip = source, in = links;
                    uint32_t next = routes.next[source][eth_channels + cls][dest];
                    for (uint32_t hops = 0; next != TT_A2A_LOCAL && next != pump_unrouted; ++hops) {
                        const size_t out = eth_end_index({chip, next});
                        if (hops > EthGrid::line + EthGrid::ring) {
                            throw std::runtime_error("pump routes: a path does not end");
                        }
                        if (in != links) {
                            waits[in].insert(out);
                        }
                        const EthPort &port = ports[chip][next];
                        in = out;
                        chip = port.peer;
                        next = routes.next[chip][port.remote_channel][dest];
                    }
                }
            }
        }
    }
    std::vector<uint8_t> state(links); // 0 unseen, 1 on the path, 2 done.
    const std::function<void(size_t)> visit = [&](size_t link) {
        state[link] = 1u;
        for (const size_t next : waits[link]) {
            if (state[next] == 1u) {
                throw std::runtime_error("pump routes: relays can wait in a cycle");
            }
            if (state[next] == 0u) {
                visit(next);
            }
        }
        state[link] = 2u;
    };
    for (size_t link = 0; link < links; ++link) {
        if (state[link] == 0u) {
            visit(link);
        }
    }
}

// A block's chips as a 3-cube: a chip's vertex is its ring position's Gray code (a ring step flips bit 0 or bit 1) and
// its line position's low bit as bit 2.
uint32_t ag8_vertex(const EthGrid &grid, size_t chip) {
    const auto [x, y] = grid.at[chip];
    return (x ^ x >> 1) | (y & 1u) << 2;
}

// The chip at `vertex` in the block of chip `in`, the blocks the rings at line positions base + 2 b and base + 2 b + 1;
// SIZE_MAX for a chip in no whole block (a line's end under base 1).
size_t ag8_chip(const EthGrid &grid, size_t in, uint32_t vertex, uint32_t base) {
    const uint32_t gray = vertex & 3u, y = grid.at[in][1];
    if (y < base || base + ((y - base) | 1u) >= EthGrid::line) {
        return SIZE_MAX;
    }
    const uint32_t first = base + ((y - base) & ~1u);
    return grid.chip[gray ^ gray >> 1][first + ((vertex >> 2 ^ first) & 1u)];
}

// A path in a block from chip `source` to chip `dest` for a row of class `cls`: each hop's chip and lane.
using BlockPath = std::function<std::vector<std::pair<size_t, uint32_t>>(size_t source, uint32_t cls, size_t dest)>;

// Each block's routes (the blocks from line position `base`, ag8_chip) along `path` for rows of `classes` classes, as
// hubs route them; other chips unrouted. Fails unless every (chip, way in, dest) has one next hop and no relay can
// wait on itself.
PumpRoutes pump_block_routes(const EthPorts &ports, const EthGrid &grid, uint32_t base, uint32_t classes,
                             const BlockPath &path) {
    PumpRoutes routes = pump_unrouted_routes(ports.size());
    const auto set = [&](size_t chip, uint32_t way, size_t dest, uint32_t next) {
        uint8_t &at = routes.next[chip][way][dest];
        if (at != pump_unrouted && at != next) {
            throw std::runtime_error("pump block routes: chip " + std::to_string(chip) + " sends chip " +
                                     std::to_string(dest) + "'s pieces two ways");
        }
        at = uint8_t(next);
    };
    for (size_t s = 0; s < ports.size(); ++s) {
        if (ag8_chip(grid, s, 0u, base) == SIZE_MAX) {
            continue;
        }
        for (uint32_t cls = 0; cls < classes; ++cls) {
            for (uint32_t r = 1; r < 8u; ++r) {
                const size_t dest = ag8_chip(grid, s, r ^ ag8_vertex(grid, s), base);
                size_t chip = s;
                uint32_t way = eth_channels + cls;
                for (const auto &[next, hop_lane] : path(s, cls, dest)) {
                    const uint32_t channel = eth_lane_channels(ports, chip, next)[hop_lane];
                    set(chip, way, dest, channel);
                    way = ports[chip][channel].remote_channel;
                    chip = next;
                }
                set(chip, way, dest, TT_A2A_LOCAL);
            }
        }
    }
    pump_check_acyclic(ports, std::span(&routes, 1));
    return routes;
}

// Each block's AG8 as trees that wait on links in the grid's order (a2a_routes: the line, then a ring step on lane 0,
// then one on lane 1, which ends there), so the grid's pieces and the AG8's can share the links' rings. A class-c row
// takes its line hop on lane c / 2, then each line position's ring gets it from the row's ring position x: one way
// (up for c % 2 == 0 on the source's, for c / 2 == 0 on the other) a step on lane 0 and a second on lane 1, the other
// way one step on the lane that balances them (lane 1 after an up step on the source's, lane c / 2 on the other). Over
// the 4 classes every ring link of a block carries 1.5 rows for a row a chip and every line link 0.5; every path is
// shortest.
PumpRoutes pump_ag8_routes(const EthPorts &ports, const EthGrid &grid, uint32_t base) {
    return pump_block_routes(ports, grid, base, TT_EP32_PUMP_CLASSES, [&](size_t source, uint32_t cls, size_t dest) {
        const auto [x, y] = grid.at[source];
        const auto [dx, dy] = grid.at[dest];
        const uint32_t line_lane = cls / 2u;
        std::vector<std::pair<size_t, uint32_t>> path;
        if (dy != y) {
            path.push_back({grid.chip[x][dy], line_lane});
        }
        const bool up = dy == y ? cls % 2u == 0u : line_lane == 0u;
        const uint32_t single_lane = dy == y ? (up ? 1u : 0u) : line_lane;
        const uint32_t step = up ? 1u : EthGrid::ring - 1u, back = EthGrid::ring - step;
        const uint32_t far = (dx + EthGrid::ring - x) % EthGrid::ring;
        if (far == 2u || far == step) {
            path.push_back({grid.chip[(x + step) % EthGrid::ring][dy], 0u});
        }
        if (far == 2u) {
            path.push_back({grid.chip[(x + 2u * step) % EthGrid::ring][dy], 1u});
        }
        if (far == back) {
            path.push_back({grid.chip[(x + back) % EthGrid::ring][dy], single_lane});
        }
        return path;
    });
}

// Each block's all-to-all, waiting on links in the grid's order as the AG8 does: a class-c row takes its line hop on
// lane c, then a ring step on lane c, or for the far ring position a step on lane 0 and then one on lane 1, up for
// class 0 and down for class 1. For a row a pair every link of a block carries 2 rows on each lane, as on the block's
// cube, and every path is shortest.
PumpRoutes pump_block_a2a_routes(const EthPorts &ports, const EthGrid &grid, uint32_t base) {
    return pump_block_routes(ports, grid, base, EthGrid::lanes, [&](size_t source, uint32_t cls, size_t dest) {
        const auto [x, y] = grid.at[source];
        const auto [dx, dy] = grid.at[dest];
        std::vector<std::pair<size_t, uint32_t>> path;
        if (dy != y) {
            path.push_back({grid.chip[x][dy], cls});
        }
        const uint32_t far = (dx + EthGrid::ring - x) % EthGrid::ring;
        if (far == 1u || far == EthGrid::ring - 1u) {
            path.push_back({grid.chip[dx][dy], cls});
        }
        if (far == 2u) {
            const uint32_t step = cls ? EthGrid::ring - 1u : 1u;
            path.push_back({grid.chip[(x + step) % EthGrid::ring][dy], 0u});
            path.push_back({grid.chip[dx][dy], 1u});
        }
        return path;
    });
}

// Row `id` from `source` of route set `set` (routes `routes`) and class `cls` to the chips of `dests`, a row a first
// hop.
void pump_tree_rows(const PumpRoutes &routes, size_t chips, size_t source, uint32_t set, uint32_t cls, uint32_t dests,
                    uint32_t id, std::vector<PumpRow> &rows) {
    std::map<uint32_t, uint32_t> by_hop;
    for (uint32_t d = 0; d < chips; ++d) {
        if (dests >> d & 1u) {
            by_hop[pump_next_hop(routes, source, d, cls, TT_A2A_LOCAL)] |= 1u << d;
        }
    }
    for (const auto &[hop, part] : by_hop) {
        rows.push_back({source, set, cls, part, id});
    }
}

// Orders the rows so a source sends the rows that go farthest first: they have the most hops to wait behind other rows
// on.
void pump_far_first(const EthGrid &grid, size_t chips, std::vector<PumpRow> &rows) {
    const auto far = [&](const PumpRow &r) {
        uint32_t most = 0;
        for (uint32_t d = 0; d < chips; ++d) {
            if (r.dests >> d & 1u) {
                const auto [line, ring] = pump_hops(grid, r.source, d);
                most = std::max(most, line + ring);
            }
        }
        return most;
    };
    std::stable_sort(rows.begin(), rows.end(), [&](const PumpRow &a, const PumpRow &b) { return far(a) > far(b); });
}

// Each chip's `users` users' rows to the chips of their top 6 of 12 experts a chip (route_rows), as tree rows.
std::vector<PumpRow> pump_dispatch_rows(const A2aRoutes &a2a, const PumpRoutes &routes, const EthGrid &grid,
                                        size_t chips, const PumpShape &shape) {
    const RouteShape tree{shape.row_bytes, shape.users, TT_DSV41_TOP_K, TT_DSV41_CHIP_EXPERTS, RouteCast::tree};
    std::map<uint32_t, PumpRow> users;
    for (const RouteRow &r : route_rows(a2a, chips, tree, 1u, TT_XFER_NONE, 0x5EEDu)) {
        users.try_emplace(r.index, PumpRow{r.source, TT_EP32_PUMP_GRID, r.lane, 0u, r.index}).first->second.dests |=
            r.dests;
    }
    std::vector<PumpRow> rows;
    for (const auto &[id, user] : users) {
        pump_tree_rows(routes, chips, user.source, TT_EP32_PUMP_GRID, user.cls, user.dests, id, rows);
    }
    pump_far_first(grid, chips, rows);
    return rows;
}

// The chips of chip s's block but s.
uint32_t block_peers(const EthGrid &grid, size_t chips, size_t s) {
    uint32_t peers = 0;
    for (size_t t = 0; t < chips; ++t) {
        peers |= uint32_t(t != s && grid.at[t][1] / 2u == grid.at[s][1] / 2u) << t;
    }
    return peers;
}

// Each chip's `count` rows to the 7 other chips of its block (the 4 x 2 chips at line positions 2b and 2b + 1), down
// the AG8's trees in turn, as tree rows; chip s's row u's payload id first_id + s count + u.
std::vector<PumpRow> pump_ag8_rows(const PumpRoutes &routes, const EthGrid &grid, size_t chips, uint32_t count,
                                   uint32_t first_id) {
    std::vector<PumpRow> rows;
    for (size_t s = 0; s < chips; ++s) {
        for (uint32_t u = 0; u < count; ++u) {
            pump_tree_rows(routes, chips, s, TT_EP32_PUMP_AG8, u % TT_EP32_PUMP_CLASSES, block_peers(grid, chips, s),
                           first_id + uint32_t(s * count + u), rows);
        }
    }
    pump_far_first(grid, chips, rows);
    return rows;
}

// Each chip's `users` rows to each other chip of its block, on alternate lanes, as the gathers to owners and the
// scatters from them go, on route set `set`.
std::vector<PumpRow> pump_block_a2a_rows(const EthGrid &grid, size_t chips, const PumpShape &shape, uint32_t set) {
    std::vector<PumpRow> rows;
    for (size_t s = 0; s < chips; ++s) {
        for (uint32_t bits = block_peers(grid, chips, s); bits; bits &= bits - 1u) {
            for (uint32_t u = 0; u < shape.users; ++u) {
                rows.push_back({s, set, u % EthGrid::lanes, bits & -bits, uint32_t(rows.size())});
            }
        }
    }
    pump_far_first(grid, chips, rows);
    return rows;
}

// Each chip's `users` users' expert rows back from the chips of their top 6 of 12 experts a chip (route_rows), each in
// two pieces of row_bytes, half a BF16 row.
std::vector<PumpRow> pump_combine_rows(const A2aRoutes &routes, size_t chips, const PumpShape &shape) {
    const RouteShape expert{shape.row_bytes, shape.users, TT_DSV41_TOP_K, TT_DSV41_CHIP_EXPERTS, RouteCast::expert};
    std::vector<PumpRow> rows;
    for (const RouteRow &r : route_rows(routes, chips, expert, 1u, TT_XFER_NONE, 0x5EEDu)) {
        for (uint32_t half = 0; half < 2u; ++half) {
            rows.push_back({r.dest, TT_EP32_PUMP_GRID, r.lane, 1u << r.source, uint32_t(rows.size())});
        }
    }
    return rows;
}

// Where the rows go, by eth_end_index: each end's pieces out, the rows that start out of it and the rows landing on it
// (indices into the rows), and the channels of the pumps its hub relays to.
struct PumpLoad {
    std::vector<uint32_t> out;
    std::vector<std::vector<uint32_t>> own, lands;
    std::vector<std::set<uint32_t>> next;
};

// Walks row i's copy for `dests` from `chip`, where it arrived on `arrived` (TT_A2A_LOCAL at its source, a row of
// class `cls`), by each dest's next hop in `routes` (its set's): the hub of the end it arrived on lands it or sends it
// on; at its source it starts out of its first hop's end.
void pump_walk(const EthPorts &ports, const PumpRoutes &routes, PumpLoad &load, uint32_t i, size_t chip,
               uint32_t arrived, uint32_t cls, uint32_t dests, uint32_t hops) {
    std::map<uint32_t, uint32_t> by_next;
    for (uint32_t d = 0; d < ports.size(); ++d) {
        if (dests >> d & 1u) {
            by_next[pump_next_hop(routes, chip, d, cls, arrived)] |= 1u << d;
        }
    }
    if (hops > EthGrid::line + EthGrid::ring || by_next.count(pump_unrouted) ||
        (arrived == TT_A2A_LOCAL && (by_next.size() != 1u || by_next.count(TT_A2A_LOCAL)))) {
        throw std::runtime_error("pump bench: row " + std::to_string(i) + " is not a row a first hop, or does not end");
    }
    for (const auto &[channel, part] : by_next) {
        if (channel == TT_A2A_LOCAL) {
            load.lands[eth_end_index({chip, arrived})].push_back(i);
            continue;
        }
        const size_t end = eth_end_index({chip, channel});
        if (arrived == TT_A2A_LOCAL) {
            load.own[end].push_back(i);
        } else {
            load.next[eth_end_index({chip, arrived})].insert(channel);
        }
        ++load.out[end];
        const EthPort &port = ports[chip][channel];
        pump_walk(ports, routes, load, i, port.peer, port.remote_channel, cls, part, hops + 1u);
    }
}

// A pump's producers: each feeder's coord and its freed line there.
using PumpProducers = std::vector<std::pair<uint32_t, uint32_t>>;

// A hub job for `end` on `worker` as far as its relaying goes: its pump's RX ring and lines here, and the pumps of
// `channels` (tx: tags, rings, the nearer NoC, a freed line each here) with each set's reach, and the next pumps of own
// rows of set `own_set`. Each pump's producers (by eth_end_index) gain the hub. `eths` holds each end's ETH tile.
TtEp32PumpHubJob pump_hub_base(const EthPorts &ports, const PumpRouteSets &routes,
                               const std::vector<TensixWorker> &eths, const TensixWorker &worker, const EthEnd &end,
                               const std::set<uint32_t> &channels, uint32_t own_set, uint32_t nonce, uint32_t row_bytes,
                               uint32_t slots, std::vector<PumpProducers> &producers) {
    if (channels.size() > TT_EP32_PUMP_NEXT) {
        throw std::runtime_error("pump hub: " + eth_end_name(end) + " feeds " + std::to_string(channels.size()) +
                                 " pumps");
    }
    const size_t chips = ports.size();
    TtEp32PumpHubJob h{};
    h.nonce = nonce;
    h.kind = TT_EP32_KIND_PUMP_HUB;
    h.xfer_nonce = nonce;
    h.rx_tag = tt_pump_tag(nonce, uint32_t(eth_peer_index(ports, end)));
    // The landings' tags are of the end's own direction, never of its peer's: a landing is retagged in the hub's
    // local ring, whose slots are waited on by the peer's tags (rx_tag), and a count that wraps
    // (tt_pump_piece_tag) would bring a landing's tag back as the tag of the piece the slot waits for.
    h.land_tag = tt_pump_tag(nonce, uint32_t(eth_end_index(end)));
    h.row_bytes = row_bytes;
    h.slot_bytes = route_slot_bytes_of(row_bytes);
    h.ring_coord = eth_coord(end.channel);
    h.ring_addr = TT_ETH_RX_ADDR;
    h.slots = slots;
    h.line_addr = pump_line_addr;
    h.local_addr = pump_local_addr;
    h.stop_addr = pump_stop_addr;
    h.result_addr = pump_result_addr;
    h.stage_addr = pump_stage_addr;
    h.branch_addr = pump_branch_addr;
    h.land_dests = 1u << end.chip;
    h.pumps = uint32_t(channels.size());
    std::map<uint32_t, uint8_t> pump_of; // Channel to its index in tx.
    for (const uint32_t channel : channels) {
        const uint8_t p = uint8_t(pump_of.size());
        const size_t to = eth_end_index({end.chip, channel});
        pump_of[channel] = p;
        h.tx[p] = {
            eth_coord(channel), tt_pump_tag(nonce, uint32_t(to)), TT_ETH_TX_ADDR, slots, nearer_noc(worker, eths[to]),
            pump_freed_addr(p)};
        producers[to].push_back({worker.coord, pump_freed_addr(p)});
    }
    // A dest whose next channel the hub does not feed gets an index past tx: no row takes it.
    const auto pump_or_land = [&](uint32_t channel) {
        if (channel == TT_A2A_LOCAL) {
            return uint8_t(TT_EP32_PUMP_LAND);
        }
        const auto it = pump_of.find(channel);
        return it == pump_of.end() ? uint8_t(TT_EP32_PUMP_NEXT) : it->second;
    };
    h.own_set = own_set;
    for (size_t t = 0; t < chips; ++t) {
        for (uint32_t set = 0; set < TT_EP32_PUMP_SETS; ++set) {
            const uint32_t channel = pump_next_hop(routes[set], end.chip, t, 0u, end.channel);
            if (pump_of.count(channel)) {
                h.reach[set][pump_of[channel]] |= 1u << t;
            }
        }
        for (uint32_t k = 0; k < TT_EP32_PUMP_CLASSES; ++k) {
            h.own_next[k][t / 8u] |= (pump_or_land(pump_next_hop(routes[own_set], end.chip, t, k, TT_A2A_LOCAL)) & 15u)
                                     << 4u * (t % 8u);
        }
    }
    return h;
}

// The pump config of `end`: its TX and RX rings of `slots` slots, its producers' freed lines and its hub's landed line.
TtPumpConfig pump_config(const EthPorts &ports, const EthEnd &end, uint32_t nonce, uint32_t slots, uint32_t row_bytes,
                         const PumpProducers &producers, uint32_t hub_coord) {
    if (producers.size() > TT_PUMP_PRODUCERS) {
        throw std::runtime_error("pump: " + eth_end_name(end) + " has " + std::to_string(producers.size()) +
                                 " producers");
    }
    TtPumpConfig c{};
    c.nonce = nonce;
    c.tx_tag = tt_pump_tag(nonce, uint32_t(eth_end_index(end)));
    c.rx_tag = tt_pump_tag(nonce, uint32_t(eth_peer_index(ports, end)));
    c.tx_ring = TT_ETH_TX_ADDR;
    c.tx_slots = slots;
    c.peer_rx_ring = TT_ETH_RX_ADDR;
    c.rx_ring = TT_ETH_RX_ADDR;
    c.rx_slots = slots;
    c.slot_bytes = route_slot_bytes_of(row_bytes);
    c.piece_bytes = row_bytes + TT_XFER_TAIL_BYTES;
    c.producers = uint32_t(producers.size());
    for (size_t p = 0; p < producers.size(); ++p) {
        c.producer_coord[p] = producers[p].first;
        c.producer_addr[p] = producers[p].second;
    }
    c.hub_coord = hub_coord;
    c.hub_addr = pump_line_addr;
    return c;
}

struct PumpRun {
    std::vector<double> stream_us; // Per end with pieces in, from the first in to the last.
    std::vector<uint32_t> stream_pieces;
    std::vector<double> first_us; // Per end with pieces in, from the start until its first is in.
    double landed_us = 0;         // The start until the last hub has written its rows out.
    double floor_us = 0;          // The busiest link's pieces at the link's rate.
    double cut_us = 0;            // The busiest line cut's pieces at its links' rate (route_cut_floor).
    // The busiest end's pieces in, from the start until its first and its last are in.
    uint32_t busiest_pieces = 0;
    double busiest_first_us = 0, busiest_last_us = 0;
    size_t rows = 0, checked = 0;
    // Each group (all rows unpaced): from its release until its last row landed; each landing by its hops from the
    // source. A landing is timed on its chip's clock from that chip's start, so these carry the chips' start sync.
    std::vector<double> group_us;
    std::array<std::vector<double>, EthGrid::line + EthGrid::ring> hop_us;
    // Each route set's last landing, on its chip's clock from the chip's start.
    std::array<double, TT_EP32_PUMP_SETS> set_landed_us{};
};

// Checks the rows the hub of `end` landed in its sink: the rows `lands` names (indices into `rows`) in any order, each
// payload word of each, found by their tails' meta; each row's landing time (its tail's) goes to `landed`. A landed
// tail is the last hop's (its tags the pump's, its dests cut), not the row's.
void pump_check_lands(TtSimApi &api, const EthEnd &end, const TensixWorker &sink, const std::vector<PumpRow> &rows,
                      const std::vector<uint32_t> &lands, uint32_t row_bytes, uint32_t nonce, size_t &checked,
                      std::vector<std::pair<uint32_t, uint32_t>> &landed) {
    const uint32_t slot_bytes = route_slot_bytes_of(row_bytes);
    std::vector<uint32_t> got(lands.size() * slot_bytes / 4u), seen;
    if (!got.empty()) {
        read_tile_bytes(api, end.chip, sink.coord, TT_EP32_INPUT_ADDR, got.data(), got.size() * 4u);
    }
    for (size_t k = 0; k < lands.size(); ++k) {
        const uint32_t *slot = got.data() + k * slot_bytes / 4u;
        const TtRouteTail &tail = *(const TtRouteTail *)(slot + row_bytes / 4u);
        const uint32_t i = tail.meta;
        uint32_t w = 0;
        for (; i < rows.size() && w < row_bytes / 4u && slot[w] == pump_word(rows[i].id, w, nonce); ++w) {
        }
        if (w < row_bytes / 4u) {
            throw std::runtime_error("pump bench: " + eth_end_name(end) + "'s landing " + std::to_string(k) + " (row " +
                                     std::to_string(i) + ") differs at word " + std::to_string(w));
        }
        seen.push_back(i);
        landed.push_back({i, tail.time});
        checked += w;
    }
    std::vector<uint32_t> want = lands;
    std::sort(want.begin(), want.end());
    std::sort(seen.begin(), seen.end());
    if (seen != want) {
        throw std::runtime_error("pump bench: " + eth_end_name(end) + " landed rows other than its own");
    }
}

PumpRun run_pump(TtSimApi &api, const EthPorts &ports, const EthGrid &grid, double mhz, const PumpShape &shape) {
    const uint32_t row_bytes = shape.row_bytes, slots = shape.slots;
    const uint32_t slot_bytes = route_slot_bytes_of(row_bytes), piece_bytes = row_bytes + TT_XFER_TAIL_BYTES;
    if (row_bytes == 0u || row_bytes % 64u || slot_bytes > TT_NOC_PACKET_BYTES || shape.rows == 0u ||
        shape.rows > 0x7FFFu || slots == 0u || TT_ETH_TX_ADDR + slots * slot_bytes > TT_ETH_RX_ADDR ||
        TT_ETH_RX_ADDR + slots * slot_bytes > TT_ETH_LINES_ADDR || shape.line >= EthGrid::line ||
        shape.ring > EthGrid::ring / 2u ||
        (shape.cast == PumpCast::line || shape.cast == PumpCast::none) != (shape.users == 0u) ||
        (shape.cast == PumpCast::line && shape.line == 0u && shape.ring == 0u) || shape.users > route_max_users ||
        (shape.cast == PumpCast::none && shape.ag8 == 0u) || shape.ag8 > route_max_users ||
        (shape.group_users != 0u) != (shape.gap_ns != 0u) || (shape.group_users && shape.ag8 == 0u) ||
        (shape.group_users && double((shape.ag8 - 1u) / shape.group_users) * shape.gap_ns > 1e9)) {
        throw std::runtime_error(
            "pump bench: rows of whole 64 B in a NoC packet, 1 to 32767 rows, slots of " + std::to_string(slot_bytes) +
            " B within an ETH tile's rings, a line distance below " + std::to_string(EthGrid::line) +
            " or a ring distance to " + std::to_string(EthGrid::ring / 2u) + ", or 1 to " +
            std::to_string(route_max_users) +
            " users or AG8 rows a chip, and a group and a gap together, on an AG8 only, the last release within 1 s");
    }
    const size_t chips = ports.size();
    const std::vector<EthEnd> ends = mesh_ends(ports);
    const A2aRoutes a2a = a2a_routes(ports, grid, false);
    const PumpRouteSets routes{
        pump_grid_routes(ports, a2a), shape.ag8 ? pump_ag8_routes(ports, grid, 0u) : pump_unrouted_routes(chips),
        shape.cast == PumpCast::block_a2a ? pump_block_a2a_routes(ports, grid, 0u) : pump_unrouted_routes(chips),
        pump_unrouted_routes(chips)};
    pump_check_acyclic(ports, routes);
    const uint32_t nonce = ep32_nonce();
    std::vector<PumpRow> rows;
    switch (shape.cast) {
        case PumpCast::none:
            break;
        case PumpCast::line:
            rows = pump_line_rows(grid, chips, shape);
            break;
        case PumpCast::dispatch:
            rows = pump_dispatch_rows(a2a, routes[TT_EP32_PUMP_GRID], grid, chips, shape);
            break;
        case PumpCast::combine:
            rows = pump_combine_rows(a2a, chips, shape);
            break;
        case PumpCast::block_a2a:
            rows = pump_block_a2a_rows(grid, chips, shape, TT_EP32_PUMP_BLOCK);
            break;
        case PumpCast::block_grid:
            rows = pump_block_a2a_rows(grid, chips, shape, TT_EP32_PUMP_GRID);
            break;
    }
    uint32_t ag8_first = 0;
    for (const PumpRow &r : rows) {
        ag8_first = std::max(ag8_first, r.id + 1u);
    }
    const std::vector<PumpRow> ag8_rows = pump_ag8_rows(routes[TT_EP32_PUMP_AG8], grid, chips, shape.ag8, ag8_first);
    rows.insert(rows.end(), ag8_rows.begin(), ag8_rows.end());
    // An AG8 row's group by its row (ids ag8_first + source * ag8 + row), released group * gap_ns after the start; a
    // hub sends its rows in order, so they go by group, farthest first within one.
    const auto group_of = [&](const PumpRow &r) {
        return r.set == TT_EP32_PUMP_AG8 && shape.group_users ? (r.id - ag8_first) % shape.ag8 / shape.group_users : 0u;
    };
    const auto release_ticks = [&](const PumpRow &r) {
        return uint32_t(double(group_of(r)) * shape.gap_ns * mhz / 1e3);
    };
    std::stable_sort(rows.begin(), rows.end(),
                     [&](const PumpRow &a, const PumpRow &b) { return group_of(a) < group_of(b); });
    PumpLoad load{std::vector<uint32_t>(chips * eth_channels), std::vector<std::vector<uint32_t>>(chips * eth_channels),
                  std::vector<std::vector<uint32_t>>(chips * eth_channels),
                  std::vector<std::set<uint32_t>>(chips * eth_channels)};
    for (uint32_t i = 0; i < rows.size(); ++i) {
        pump_walk(ports, routes[rows[i].set], load, i, rows[i].source, TT_A2A_LOCAL, rows[i].cls, rows[i].dests, 0u);
    }
    const std::vector<uint32_t> &out = load.out;
    // Workers: each end's hub and sink, by eth_end_index, and the sources of the rows that start out of it, as many as
    // their rows take, each a hub job with no pieces in.
    std::vector<std::vector<TensixWorker>> tiles(chips);
    std::vector<std::vector<bool>> taken(chips);
    for (size_t chip = 0; chip < chips; ++chip) {
        tiles[chip] = chip_workers(api, chip);
        taken[chip].resize(tiles[chip].size());
    }
    const uint32_t source_rows = (TT_EP32_INPUT_END - pump_local_addr) / slot_bytes;
    std::vector<TensixWorker> hubs(chips * eth_channels), sinks(chips * eth_channels), eths(chips * eth_channels);
    // A source: its worker and its rows (indices into the rows), all of one route set.
    struct PumpSource {
        TensixWorker worker;
        uint32_t set;
        std::vector<uint32_t> own;
    };
    std::vector<std::vector<PumpSource>> sources(chips * eth_channels);
    for (const EthEnd &end : ends) {
        const size_t e = eth_end_index(end);
        eths[e] = eth_tile(api, end.chip, end.channel);
        hubs[e] = take_worker_near(tiles[end.chip], taken[end.chip], eths[e].x);
        sinks[e] = take_worker_near(tiles[end.chip], taken[end.chip], eths[e].x);
        for (uint32_t set = 0; set < TT_EP32_PUMP_SETS; ++set) {
            std::vector<uint32_t> own;
            std::copy_if(load.own[e].begin(), load.own[e].end(), std::back_inserter(own),
                         [&](uint32_t i) { return rows[i].set == set; });
            for (size_t k = 0; k < own.size(); k += source_rows) {
                const auto first = own.begin() + std::ptrdiff_t(k);
                const auto last = own.begin() + std::ptrdiff_t(std::min<size_t>(own.size(), k + source_rows));
                sources[e].push_back({take_worker_near(tiles[end.chip], taken[end.chip], eths[e].x), set,
                                      std::vector<uint32_t>(first, last)});
            }
        }
    }
    // Each pump's producers: the hubs that feed it, each with its freed line there.
    std::vector<PumpProducers> producers(chips * eth_channels);
    std::vector<Ep32Programs> programs(chips);
    // A hub job on `worker` for `end`: its `pieces` in, the rows `own` (indices into the rows, of route set `own_set`)
    // out and the pumps of `channels`.
    const auto add_hub = [&](const TensixWorker &worker, const EthEnd &end, uint32_t pieces, uint32_t own_set,
                             const std::vector<uint32_t> &own, const std::set<uint32_t> &channels) {
        const size_t e = eth_end_index(end);
        // The sink takes every landing, so its ring never wraps (the bench posts no frees); one slot for none.
        const size_t lands = std::max<size_t>(pieces ? load.lands[e].size() : 0u, 1u);
        const uint32_t rows_addr = pieces ? pump_local_addr + 2u * slots * slot_bytes : pump_local_addr;
        if (channels.size() > TT_EP32_PUMP_NEXT || rows_addr + uint32_t(own.size()) * slot_bytes > TT_EP32_INPUT_END ||
            lands * slot_bytes > TT_EP32_INPUT_END - TT_EP32_INPUT_ADDR) {
            throw std::runtime_error("pump bench: a hub of " + eth_end_name(end) + " feeds " +
                                     std::to_string(channels.size()) + " pumps, sends " + std::to_string(own.size()) +
                                     " rows and lands " + std::to_string(lands) + ", past its L1 or its sink's");
        }
        TtEp32PumpHubJob h =
            pump_hub_base(ports, routes, eths, worker, end, channels, own_set, nonce, row_bytes, slots, producers);
        h.rows_addr = rows_addr;
        h.rows = uint32_t(own.size());
        h.land_coord = sinks[e].coord;
        h.land_addr = TT_EP32_INPUT_ADDR;
        h.land_slots = uint32_t(lands);
        h.land_line_addr = pump_land_line_addr;
        std::vector<uint32_t> image;
        for (const uint32_t i : own) {
            const PumpRow &r = rows[i];
            for (uint32_t w = 0; w < row_bytes / 4u; ++w) {
                image.push_back(pump_word(r.id, w, nonce));
            }
            const TtRouteTail tail{0u,      tt_pump_route(uint32_t(__builtin_ctz(r.dests)), r.cls, r.set),
                                   i,       0u,
                                   0u,      0u,
                                   r.dests, release_ticks(r)};
            const uint32_t *t = (const uint32_t *)&tail;
            image.insert(image.end(), t, t + TT_XFER_TAIL_BYTES / 4u);
            image.resize(image.size() + (slot_bytes - piece_bytes) / 4u);
        }
        if (!image.empty()) {
            write_tile_bytes(api, end.chip, worker.coord, rows_addr, image.data(), image.size() * 4u);
        }
        // Lines and claim sets start clear (pump_claim_bases waits out PUMP_UNCLAIMED).
        const std::array<uint32_t, (pump_branch_addr - pump_line_addr) / 4u> clear{};
        write_tile_bytes(api, end.chip, worker.coord, pump_line_addr, clear.data(), sizeof(clear));
        add_ep32_job(programs[end.chip], worker.coord, h);
    };
    for (const EthEnd &end : ends) {
        const size_t e = eth_end_index(end);
        add_hub(hubs[e], end, out[eth_peer_index(ports, end)], TT_EP32_PUMP_GRID, {}, load.next[e]);
        for (const PumpSource &source : sources[e]) {
            add_hub(source.worker, end, 0u, source.set, source.own, {end.channel});
        }
    }
    std::vector<TtPumpConfig> configs;
    for (const EthEnd &end : ends) {
        const size_t e = eth_end_index(end);
        if (out[e] >= TT_PUMP_TAG_PIECES) {
            throw std::runtime_error("pump bench: " + eth_end_name(end) + " sends " + std::to_string(out[e]) +
                                     " pieces, past its tags");
        }
        configs.push_back(pump_config(ports, end, nonce, slots, row_bytes, producers[e], hubs[e].coord));
    }
    for (size_t chip = 0; chip < chips; ++chip) {
        load_ep32_programs(api, chip, programs[chip]);
    }
    for (size_t i = 0; i < ends.size(); ++i) {
        load_erisc1(api, ends[i], erisc_pump_program, uint32_t(sizeof(erisc_pump_program)), &configs[i],
                    sizeof(configs[i]));
    }
    release_eth_ends(api, ends);
    const auto at = std::chrono::steady_clock::now() + std::chrono::milliseconds(100);
    start_eth_ends(api, ends, chips, mhz, at, TT_ETH_CONFIG_ADDR + offsetof(TtPumpConfig, start));
    const std::vector<uint32_t> starts = start_ep32_chips(api, programs, mhz, at);
    check_ep32_lead(at, "pump bench");
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    std::string stuck;
    PumpRun run;
    // Each hub's pieces done, until every end's are; then the stops, as no producer claims any more.
    for (const EthEnd &end : ends) {
        const size_t e = eth_end_index(end);
        const uint32_t want = out[eth_peer_index(ports, end)];
        std::array<uint32_t, 4> result{};
        while (want && (result[2] != nonce || result[0] != want)) {
            read_tile_bytes(api, end.chip, hubs[e].coord, pump_result_addr, result.data(), sizeof(result));
            if (result[2] == nonce && result[0] == want) {
                run.landed_us = std::max(run.landed_us, double(int32_t(result[1] - starts[end.chip])) / mhz);
            } else if (std::chrono::steady_clock::now() > deadline) {
                stuck += "\n  " + eth_end_name(end) + "'s hub: " + std::to_string(result[2] == nonce ? result[0] : 0u) +
                         " of " + std::to_string(want) + " pieces done";
                break;
            }
        }
    }
    const std::array<uint32_t, 4> stop{nonce, 0u, 0u, 0u};
    for (const EthEnd &end : ends) {
        const size_t e = eth_end_index(end);
        write_tile_bytes(api, end.chip, eth_coord(end.channel), TT_PUMP_STOP_ADDR, stop.data(), sizeof(stop));
        write_tile_bytes(api, end.chip, hubs[e].coord, pump_stop_addr, stop.data(), sizeof(stop));
        for (const PumpSource &source : sources[e]) {
            write_tile_bytes(api, end.chip, source.worker.coord, pump_stop_addr, stop.data(), sizeof(stop));
        }
    }
    for (size_t chip = 0; chip < chips; ++chip) {
        (void)finish_ep32_chip(api, chip, programs[chip], deadline, stuck);
    }
    for (const EthEnd &end : ends) {
        TtPumpResult r{};
        if (!poll_result(api, end.chip, eth_coord(end.channel), TT_ETH_RESULT_ADDR, nonce, r, deadline)) {
            stuck += "\n  " + eth_end_name(end) + ": sent " + std::to_string(r.sent) + ", credit " +
                     std::to_string(r.credit) + ", landed " + std::to_string(r.landed) + ", credited " +
                     std::to_string(r.credited);
            continue;
        }
        const uint32_t in = out[eth_peer_index(ports, end)];
        if (in > 1u) {
            run.stream_us.push_back(double(r.last - r.first) / mhz);
            run.stream_pieces.push_back(in - 1u);
        }
        if (in > 0u) {
            run.first_us.push_back(double(int32_t(r.first - r.start)) / mhz);
        }
        if (in > run.busiest_pieces) {
            run.busiest_pieces = in;
            run.busiest_first_us = double(int32_t(r.first - r.start)) / mhz;
            run.busiest_last_us = double(int32_t(r.last - r.start)) / mhz;
        }
    }
    hold_eth_ends(api, ends);
    if (!stuck.empty()) {
        throw std::runtime_error("pump bench: did not finish:" + stuck);
    }
    for (const EthEnd &end : ends) {
        std::vector<std::pair<uint32_t, uint32_t>> landed;
        pump_check_lands(api, end, sinks[eth_end_index(end)], rows, load.lands[eth_end_index(end)], row_bytes, nonce,
                         run.checked, landed);
        for (const auto &[i, tick] : landed) {
            double &set_us = run.set_landed_us[rows[i].set];
            set_us = std::max(set_us, double(int32_t(tick - starts[end.chip])) / mhz);
            const uint32_t g = group_of(rows[i]);
            const double us = double(int32_t(tick - starts[end.chip] - release_ticks(rows[i]))) / mhz;
            const auto [line, ring] = pump_hops(grid, rows[i].source, end.chip);
            run.group_us.resize(std::max<size_t>(run.group_us.size(), g + 1u));
            run.group_us[g] = std::max(run.group_us[g], us);
            run.hop_us[line + ring].push_back(us);
        }
    }
    std::map<std::pair<size_t, uint32_t>, uint64_t> link_bytes;
    for (const EthEnd &end : ends) {
        link_bytes[{end.chip, end.channel}] = uint64_t(out[eth_end_index(end)]) * piece_bytes;
    }
    run.floor_us = double(*std::max_element(out.begin(), out.end())) * piece_bytes / eth_link_bytes_per_us;
    run.cut_us = route_cut_floor(ports, grid, link_bytes);
    run.rows = rows.size();
    return run;
}

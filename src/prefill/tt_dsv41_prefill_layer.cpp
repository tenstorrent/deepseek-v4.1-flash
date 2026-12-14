// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// The benches that join a prefill run's rows to decode's chains.

// The o sender alone (TtDsv41PfRunJob o_out): a window layer's run of `rows` rows of one stream from `position` on
// chip `home`'s members, the rows' leaf in the cache's form with no selection (every row's attention its window's),
// each row riding a chain in one of the three blocks that are not the home's: block row b of the chain is run row
// chain * 256 + b, at decode's home place and chip row of the step's shape at 32 rows a chip. Each member sends its
// two merges of a row as decode's o pieces to the chain's chips, where the landers of the step's hubs (the prefill
// image on every chip, nothing else loaded there) write them to the repackers' slots. The launch waits for every
// piece's flag and names the first it lacks; each row's eight pieces are then compared where they landed with the
// proxy's merges, with the run's entries in the faces and the ring written back.
//
// A leaf boundary: the host lays each row's q in the home chip's DRAM (TtDsv41PfRunJob q_dram), its tasks (kv, scale,
// RoPE rows, position, home), the ring below the run, and the members' tables.
//
// `control` 1 leaves one member's two pieces of the middle row unsent (its task names no home): the launch must stop
// on them by name. Control 2 swaps two rows' homes in their tasks: every piece lands, and the compare must name those
// two rows alone.
struct Dsv41PfOBench {
    size_t home;
    uint32_t rows, position, control;
};

// A run's o piece as its launch expects it: head group `group` of row `row`, in slot `slot` of the repacker at `tile`
// on chip `chip`.
struct Dsv41PfOPiece {
    uint32_t row, group;
    size_t chip;
    uint32_t tile, slot;
};

// The chain home of run row `row`, the chains in the blocks `chains` in turn (TtDsv41PfTask home).
static TtDsv41PfHome dsv41_pf_chain_home(const std::vector<uint32_t> &chains, uint32_t row) {
    const Dsv41Shape shape = dsv41_shape(dsv41_pf_tops_users);
    const Dsv41RowHome home = dsv41_row_home(shape, row % shape.block_rows);
    return {chains[row / shape.block_rows], home.place, home.chip_row};
}

// Whether a launch's end still holds wave `wave`'s rows where a chain's slots leave them (x_attn and q_a at the router
// tiles, kv, q, wo_a and wo_b at their jobs, the o pieces in the repackers): the layer's last pair's alone, a later
// pair's lying over an earlier's in its slot. What a record, an owner, a summer or the home chip keeps by row holds
// every pair's. `shape` is the stage's role's (dsv41_role_shape): under the pipelined front a front role's stage
// (x_attn, q_a, kv, q, the o pieces) holds every wave, each in its own slot, and wo_a and wo_b the last pair's.
static bool dsv41_pf_wave_held(const Dsv41Shape &shape, uint32_t wave) {
    return dsv41_wave_pair(shape, wave) + 1u == shape.pairs;
}
// Block row `row` among its wave's slot's jobs' outputs.
static Dsv41SpanRow dsv41_pf_slot_row(const Dsv41Shape &shape, uint32_t row) {
    const Dsv41SpanRow in_wave = dsv41_row_in_wave(shape, row);
    return {dsv41_wave_slot(shape, in_wave.span), in_wave.row, in_wave.rows};
}

// The o pieces of a run whose rows' homes are `homes`, those a launch's end holds (dsv41_pf_wave_held): a row's head
// group g on the chip at place g of its chain's block, in its home place's repacker of its row group there
// (lander_o), by the repackers' shape.
static std::vector<Dsv41PfOPiece> dsv41_pf_o_pieces(const Dsv41Step &step, const std::vector<TtDsv41PfHome> &homes) {
    const Dsv41Shape shape = dsv41_role_shape(TT_DSV41_SHARED_REPACK, dsv41_pf_tops_users);
    std::map<size_t, TtDsv41HubCoords> coords;
    // A chip's hub coordinates, made once: its shared roles are the cost, and a row names 8 chips of a few.
    const auto hub_coords = [&](size_t chip) -> const TtDsv41HubCoords & {
        const auto found = coords.find(chip);
        if (found != coords.end()) {
            return found->second;
        }
        const Dsv41MoePlan &plan = step.chips[chip].plan;
        return coords
            .emplace(chip, dsv41_hub_coords(plan, dsv41_shared_roles(plan, dsv41_pf_tops_users), dsv41_pf_tops_users))
            .first->second;
    };
    std::vector<Dsv41PfOPiece> pieces;
    for (uint32_t row = 0; row < homes.size(); ++row) {
        if (!dsv41_pf_wave_held(shape, homes[row].row / shape.wave_rows)) {
            continue;
        }
        const Dsv41GroupRow at = dsv41_row_repack_group(shape, homes[row].row);
        for (uint32_t g = 0; g < TT_DSV41_BLOCK_CHIPS; ++g) {
            const size_t chip = step.block_chips[homes[row].block * TT_DSV41_BLOCK_CHIPS + g];
            pieces.push_back(
                {row, g, chip, hub_coords(chip).repack[dsv41_repacker(shape, homes[row].place, at.group)], at.row});
        }
    }
    return pieces;
}

// The repackers that hold `pieces`: each chip's tiles.
static std::map<size_t, std::set<uint32_t>> dsv41_pf_o_tiles(const std::vector<Dsv41PfOPiece> &pieces) {
    std::map<size_t, std::set<uint32_t>> tiles;
    for (const Dsv41PfOPiece &p : pieces) {
        tiles[p.chip].insert(p.tile);
    }
    return tiles;
}

// The `bytes` bytes at `addr` of each repacker that holds one of `pieces`, by its chip and tile. The chips side by
// side, a chip's tiles in turn: the host reads a chip's tiles through one window (read_tile_bytes).
static std::map<std::pair<size_t, uint32_t>, std::vector<uint8_t>>
dsv41_pf_o_read(TtSimApi &api, const std::vector<Dsv41PfOPiece> &pieces, uint32_t addr, size_t bytes) {
    const std::map<size_t, std::set<uint32_t>> tiles = dsv41_pf_o_tiles(pieces);
    const std::vector<std::pair<size_t, std::set<uint32_t>>> chips(tiles.begin(), tiles.end());
    std::map<std::pair<size_t, uint32_t>, std::vector<uint8_t>> by_tile;
    for (const Dsv41PfOPiece &p : pieces) {
        by_tile.try_emplace({p.chip, p.tile}, bytes);
    }
    host_parallel(chips.size(), [&](size_t i) {
        for (uint32_t tile : chips[i].second) {
            read_tile_bytes(api, chips[i].first, tile, addr, by_tile.at({chips[i].first, tile}).data(), bytes);
        }
    });
    return by_tile;
}

// The pieces (their indices) whose flag in their repacker's slot is not the one launch `nonce`'s layer `layer` leaves
// there (dsv41_o_flag_nonce).
static std::vector<size_t> dsv41_pf_o_unflagged(TtSimApi &api, const std::vector<Dsv41PfOPiece> &pieces, uint32_t nonce,
                                                uint32_t layer) {
    const Dsv41Shape shape = dsv41_shape(dsv41_pf_tops_users);
    const auto flags = dsv41_pf_o_read(api, pieces, dsv41_repack_o_flag(0u), TT_DSV41_Q_GROUP_ROWS * 16u);
    std::vector<size_t> unflagged;
    for (size_t i = 0; i < pieces.size(); ++i) {
        uint32_t flag = 0;
        std::memcpy(&flag, &flags.at({pieces[i].chip, pieces[i].tile})[pieces[i].slot * 16u], sizeof(flag));
        const uint32_t chip_row = dsv41_row_home(shape, pieces[i].row % shape.block_rows).chip_row;
        if (flag != dsv41_o_flag_nonce(shape, nonce, layer, chip_row)) {
            unflagged.push_back(i);
        }
    }
    return unflagged;
}

// Waits `seconds` for the pieces' flags (dsv41_pf_o_unflagged); returns those still unflagged then.
static std::vector<size_t> dsv41_pf_o_wait(TtSimApi &api, const std::vector<Dsv41PfOPiece> &pieces, uint32_t nonce,
                                           uint32_t layer, double seconds) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::duration<double>(seconds);
    std::vector<size_t> unflagged = dsv41_pf_o_unflagged(api, pieces, nonce, layer);
    while (!unflagged.empty() && std::chrono::steady_clock::now() < deadline) {
        unflagged = dsv41_pf_o_unflagged(api, pieces, nonce, layer);
    }
    return unflagged;
}

// The unflagged pieces as a report's words: their count, the first by name, and the errors of its chip's hubs (a
// lander that refused a piece).
static std::string dsv41_pf_o_lacking(TtSimApi &api, const Dsv41Step &step, const std::vector<Dsv41PfOPiece> &pieces,
                                      const std::vector<size_t> &unflagged) {
    const Dsv41PfOPiece &first = pieces[unflagged.front()];
    std::string lacking = std::to_string(pieces.size() - unflagged.size()) + " of the run's " +
                          std::to_string(pieces.size()) + " o pieces are flagged; the first that is not is row " +
                          std::to_string(first.row) + "'s head group " + std::to_string(first.group) + ", slot " +
                          std::to_string(first.slot) + " of the repacker " + worker_name(first.chip, first.tile);
    for (uint32_t hub : dsv41_pf_chip_hubs(step, first.chip)) {
        TtEp32Result result{};
        read_tile_bytes(api, first.chip, hub, TT_EP32_RESULT_ADDR, &result, sizeof(result));
        if (result.error != TT_EP32_ERROR_NONE) {
            lacking +=
                "; " + worker_name(first.chip, hub) + " (a hub) failed with error " + std::to_string(result.error);
        }
    }
    return lacking;
}

// The rows whose pieces, where they landed, are not the proxy's merges `expected` (a row's head groups in turn, each
// its exponents and then its datums, as its repacker's slot holds them apart).
static std::vector<uint32_t> dsv41_pf_o_differ(TtSimApi &api, const std::vector<Dsv41PfOPiece> &pieces,
                                               const std::vector<std::vector<uint8_t>> &expected) {
    constexpr uint32_t exps = TT_DSV41_Q_PIECE_EXPS, datums = TT_DSV41_MERGE_OUT_BYTES - exps;
    const auto landed = dsv41_pf_o_read(api, pieces, dsv41_repack_o_exps(0u),
                                        dsv41_repack_o_datums(TT_DSV41_Q_GROUP_ROWS) - dsv41_repack_o_exps(0u));
    std::set<uint32_t> differ;
    for (const Dsv41PfOPiece &p : pieces) {
        const uint8_t *got = landed.at({p.chip, p.tile}).data();
        const uint8_t *want = expected[p.row].data() + p.group * TT_DSV41_MERGE_OUT_BYTES;
        if (std::memcmp(got + p.slot * exps, want, exps) != 0 ||
            std::memcmp(got + dsv41_repack_o_datums(p.slot) - dsv41_repack_o_exps(0u), want + exps, datums) != 0) {
            differ.insert(p.row);
        }
    }
    return {differ.begin(), differ.end()};
}

// The chains of a run whose home chip is in block `at`, in run order: the step's blocks that are not the home's, the
// nearest along the grid's line of blocks first (dsv41_grid_place) and, of two as near, the one with fewer blocks
// beyond it. On every link into the home chip a nearer chain's pieces come before a farther one's, and a chain with
// none beyond it shares its links with no other; the dealer deals in run order, so the run's first rows are those
// whole first.
static std::vector<uint32_t> dsv41_pf_block_chains(uint32_t at) {
    constexpr uint32_t blocks = TT_EP32_CHIPS / TT_DSV41_BLOCK_CHIPS;
    const auto order = [&](uint32_t b) { return b < at ? std::pair(at - b, b) : std::pair(b - at, blocks - 1u - b); };
    std::vector<uint32_t> chains;
    for (uint32_t b = 0; b < blocks; ++b) {
        if (b != at) {
            chains.push_back(b);
        }
    }
    std::sort(chains.begin(), chains.end(), [&](uint32_t a, uint32_t b) { return order(a) < order(b); });
    return chains;
}

// Those of a run whose home chip is `home`.
static std::vector<uint32_t> dsv41_pf_chains(const Dsv41Step &step, size_t home) {
    return dsv41_pf_block_chains(step.places[home] / TT_DSV41_BLOCK_CHIPS);
}

// A home chip of a launch and its run, the launch's words: the chip, the position its stream's run starts at, the
// blocks of the chains whose rows it takes, in its run order, and the run's rows: its chain k's block row b is its run
// row k block_rows + b.
struct Dsv41PfLaunchHome {
    size_t chip;
    uint32_t position;
    std::vector<uint32_t> chains;
    uint32_t rows;
};

// The homes of a launch on the chips `chips` of one block, each a stream's run from its position of `positions` (one
// a home, or one for every home's stream): chain i of the launch's chains (dsv41_pf_chains, every home's the same)
// goes to home i mod the homes, a home's chains in the launch's order.
static std::vector<Dsv41PfLaunchHome> dsv41_pf_launch_homes(const Dsv41Step &step, const std::vector<size_t> &chips,
                                                            const std::vector<uint32_t> &positions) {
    const uint32_t block_rows = dsv41_shape(dsv41_pf_tops_users).block_rows;
    if (positions.size() != 1u && positions.size() != chips.size()) {
        throw std::runtime_error("prefill launch: " + std::to_string(positions.size()) + " positions for " +
                                 std::to_string(chips.size()) + " home chips: one, or one a home");
    }
    std::vector<Dsv41PfLaunchHome> homes;
    for (size_t chip : chips) {
        const uint32_t position = positions[positions.size() == 1u ? 0u : homes.size()];
        const bool known = chip < step.chips.size();
        const bool twice = std::any_of(homes.begin(), homes.end(), [&](const auto &h) { return h.chip == chip; });
        if (!known || twice ||
            step.places[chip] / TT_DSV41_BLOCK_CHIPS != step.places[chips[0]] / TT_DSV41_BLOCK_CHIPS) {
            throw std::runtime_error("prefill launch: home chip " + std::to_string(chip) +
                                     " is no chip of the step, is named twice or is not of home chip " +
                                     std::to_string(chips[0]) + "'s block");
        }
        homes.push_back({chip, position, {}, 0u});
    }
    const std::vector<uint32_t> chains = homes.empty() ? std::vector<uint32_t>{} : dsv41_pf_chains(step, chips[0]);
    if (homes.empty() || homes.size() > chains.size()) {
        throw std::runtime_error("prefill launch: " + std::to_string(homes.size()) + " home chips for " +
                                 std::to_string(chains.size()) + " chains: a chain or more a home");
    }
    for (size_t i = 0; i < chains.size(); ++i) {
        Dsv41PfLaunchHome &home = homes[i % homes.size()];
        home.chains.push_back(chains[i]);
        home.rows += block_rows;
    }
    return homes;
}

// Where a launch's chain in block `block` sends its rows: its home of `homes` and the run row of its block row 0
// there (TtDsv41PfChainLine).
struct Dsv41PfChainTo {
    size_t home;
    uint32_t first_row;
};
static Dsv41PfChainTo dsv41_pf_chain_to(const std::vector<Dsv41PfLaunchHome> &homes, uint32_t block) {
    const uint32_t block_rows = dsv41_shape(dsv41_pf_tops_users).block_rows;
    for (size_t h = 0; h < homes.size(); ++h) {
        const auto at = std::find(homes[h].chains.begin(), homes[h].chains.end(), block);
        if (at != homes[h].chains.end()) {
            return {h, uint32_t(at - homes[h].chains.begin()) * block_rows};
        }
    }
    throw std::runtime_error("prefill launch: no home takes the chain in block " + std::to_string(block));
}

// A list's count and its first few, as a report's words.
static std::string dsv41_pf_listed(const std::vector<uint32_t> &v) {
    std::string s;
    for (size_t i = 0; i < std::min<size_t>(v.size(), 8u); ++i) {
        s += (i ? ", " : "") + std::to_string(v[i]);
    }
    return v.empty() ? std::string("none") : std::to_string(v.size()) + " (" + s + (v.size() > 8u ? ", ..." : "") + ")";
}

// A short list in full, as a report's words.
static std::string dsv41_pf_joined(const std::vector<uint32_t> &v) {
    std::string s;
    for (uint32_t x : v) {
        s += (s.empty() ? "" : ", ") + std::to_string(x);
    }
    return s;
}

// The chain lines of a launch's chains in the blocks `chains`, as its homes take them.
static std::vector<Dsv41PfChainTo> dsv41_pf_chain_lines(const std::vector<Dsv41PfLaunchHome> &homes,
                                                        const std::vector<uint32_t> &chains) {
    std::vector<Dsv41PfChainTo> lines;
    for (uint32_t block : chains) {
        lines.push_back(dsv41_pf_chain_to(homes, block));
    }
    return lines;
}

// Refuses chain lines that do not lay each home's run whole: the first rows of the lines that name a home are its
// run's rows a chain apart from 0, each once. Two chains at one first row would land their pieces in the same slots.
static void dsv41_pf_require_chain_lines(const std::vector<Dsv41PfLaunchHome> &homes,
                                         const std::vector<Dsv41PfChainTo> &lines) {
    const uint32_t block_rows = dsv41_shape(dsv41_pf_tops_users).block_rows;
    for (size_t h = 0; h < homes.size(); ++h) {
        std::vector<uint32_t> first_rows, whole;
        for (const Dsv41PfChainTo &line : lines) {
            if (line.home == h) {
                first_rows.push_back(line.first_row);
            }
        }
        for (uint32_t row = 0; row < homes[h].rows; row += block_rows) {
            whole.push_back(row);
        }
        std::sort(first_rows.begin(), first_rows.end());
        if (first_rows != whole) {
            throw std::runtime_error("prefill launch: home chip " + std::to_string(homes[h].chip) +
                                     "'s chains' lines' first rows are " + dsv41_pf_listed(first_rows) +
                                     ", which do not lay its run of " + std::to_string(homes[h].rows) +
                                     " rows whole, a chain each " + std::to_string(block_rows) + " rows from 0");
        }
    }
}

// A launch's table a chain (`by_chain`, by the launch's chains in the blocks `chains`) as home `home`'s chains take
// it, in its run order.
template<class T>
static std::vector<T> dsv41_pf_home_chains_of(const std::vector<T> &by_chain, const std::vector<uint32_t> &chains,
                                              const Dsv41PfLaunchHome &home) {
    std::vector<T> of;
    for (uint32_t block : home.chains) {
        of.push_back(by_chain[size_t(std::find(chains.begin(), chains.end(), block) - chains.begin())]);
    }
    return of;
}

// A launch's rows' picks by its chains ([chain][block row][rank], the chains of `lines`) from its homes' runs' (`of`,
// [home][run row][rank]).
static std::vector<uint16_t> dsv41_pf_launch_picked(const std::vector<Dsv41PfChainTo> &lines,
                                                    const std::vector<const std::vector<uint16_t> *> &of) {
    const size_t chain_picks = size_t(dsv41_shape(dsv41_pf_tops_users).block_rows) * TT_DSV41_TOP_K;
    std::vector<uint16_t> picked;
    for (const Dsv41PfChainTo &line : lines) {
        const auto first = of[line.home]->begin() + ptrdiff_t(line.first_row * TT_DSV41_TOP_K);
        picked.insert(picked.end(), first, first + ptrdiff_t(chain_picks));
    }
    return picked;
}

// The road a home's o takes to its chains (pf_o_out: a merge's piece on its lane of the grid's routes, a hub's relay
// on the lane it came by, pump_next_hop): the ends of its first hops and the ends it leaves the home's block by. Both
// of a home's lanes go by one neighbour, the line first: a home's pieces to a chain go out by two pumps, and two homes
// in one line of the grid leave their block for it by the same two.
struct Dsv41PfORoad {
    std::set<size_t> first, leaves;
};
static Dsv41PfORoad dsv41_pf_o_road(const Dsv41Step &step, const EthPorts &ports, const Dsv41PfLaunchHome &home) {
    const auto block_of = [&](size_t chip) { return step.places[chip] / TT_DSV41_BLOCK_CHIPS; };
    Dsv41PfORoad road;
    for (size_t i = 0; i < home.chains.size() * TT_DSV41_BLOCK_CHIPS * EthGrid::lanes; ++i) {
        const size_t dest =
            step.block_chips[home.chains[i / EthGrid::lanes / TT_DSV41_BLOCK_CHIPS] * TT_DSV41_BLOCK_CHIPS +
                             i / EthGrid::lanes % TT_DSV41_BLOCK_CHIPS];
        uint32_t arrived = TT_A2A_LOCAL;
        for (size_t at = home.chip; block_of(at) == block_of(home.chip);) {
            const uint32_t channel =
                pump_next_hop(step.pump_routes[TT_EP32_PUMP_GRID], at, dest, uint32_t(i % EthGrid::lanes), arrived);
            if (channel >= eth_channels || ports[at][channel].peer == SIZE_MAX) {
                throw std::runtime_error("prefill launch: home chip " + std::to_string(home.chip) +
                                         "'s o has no route to chip " + std::to_string(dest) + " past chip " +
                                         std::to_string(at));
            }
            const EthPort &port = ports[at][channel];
            if (at == home.chip) {
                road.first.insert(eth_end_index({at, channel}));
            }
            if (block_of(port.peer) != block_of(home.chip)) {
                road.leaves.insert(eth_end_index({at, channel}));
            }
            arrived = port.remote_channel;
            at = port.peer;
        }
    }
    return road;
}

// A list of ends by their place in the step's (eth_end_index), as a report's words.
static std::string dsv41_pf_ends_named(const std::set<size_t> &ends) {
    std::string s;
    for (size_t end : ends) {
        s += (s.empty() ? "" : ", ") + eth_end_name({end / eth_channels, uint32_t(end % eth_channels)});
    }
    return s;
}

// The homes' o roads as a report's words: each home's first hops and the links it leaves its block by, and the homes
// that leave it by a link of an earlier home's (their o shares that link's pump).
static std::string dsv41_pf_o_roads_line(const Dsv41Step &step, const EthPorts &ports,
                                         const std::vector<Dsv41PfLaunchHome> &homes) {
    std::vector<Dsv41PfORoad> roads;
    std::string line;
    for (const Dsv41PfLaunchHome &home : homes) {
        roads.push_back(dsv41_pf_o_road(step, ports, home));
        line += (line.empty() ? "home chip " : "; home chip ") + std::to_string(home.chip) + " (place " +
                std::to_string(step.places[home.chip] % TT_DSV41_BLOCK_CHIPS) + " of its block) goes out by " +
                dsv41_pf_ends_named(roads.back().first) + " and leaves the block by " +
                dsv41_pf_ends_named(roads.back().leaves);
        for (size_t h = 0; h + 1u < roads.size(); ++h) {
            std::set<size_t> shared;
            std::set_intersection(roads[h].leaves.begin(), roads[h].leaves.end(), roads.back().leaves.begin(),
                                  roads.back().leaves.end(), std::inserter(shared, shared.begin()));
            line += shared.empty() ? ""
                                   : ", " + std::to_string(shared.size()) + " of them home chip " +
                                         std::to_string(homes[h].chip) + "'s";
        }
    }
    return line;
}

// A home chip's o's first hops by its destinations' columns, a channel a lane and destination (TT_A2A_LOCAL at the
// home). By the grid's routes every o piece to another block leaves the home by its one line link: a row's 8 pieces
// on two pumps, which held the deal at their rate (measured: a member's credit reads found no room 17.5 times
// a row). Here a piece for a chip whose column stands on a ring neighbour of the home leaves by the ring hop to that
// neighbour, whose relay sends it along its own column by the grid's table (a relay's row goes by the channel a
// piece came in on); the home's own column's and the far column's keep the line link, a lane a destination in turn
// within its block: 2 pieces a row a pump on 4 pumps. A chip of the home's own ring keeps the grid's hops.
using Dsv41PfOHops = std::array<std::array<uint32_t, TT_EP32_CHIPS>, EthGrid::lanes>;
static Dsv41PfOHops dsv41_pf_o_hops(const A2aRoutes &routes, const EthPorts &ports,
                                    const std::array<uint8_t, TT_EP32_CHIPS> &places, size_t home) {
    const auto ring = [&](size_t chip, uint32_t channel) { return (routes.ring_channels[chip] >> channel & 1u) != 0u; };
    const auto grid = [&](size_t dest, uint32_t lane) {
        return a2a_out_channel(routes, home, dest, lane, TT_A2A_LOCAL);
    };
    // The chip of `dest`'s column in the home's ring: where dest's way to the home turns onto the ring.
    const auto foot = [&](size_t dest) {
        uint32_t arrived = TT_A2A_LOCAL;
        size_t at = dest;
        for (uint32_t hops = 0; hops < EthGrid::line; ++hops) {
            const uint32_t channel = a2a_out_channel(routes, at, home, 0u, arrived);
            if (at == home || ring(at, channel)) {
                return at;
            }
            arrived = ports[at][channel].remote_channel;
            at = ports[at][channel].peer;
        }
        throw std::runtime_error("prefill pass: chip " + std::to_string(dest) + "'s way to home chip " +
                                 std::to_string(home) + " does not reach the home's ring along its line");
    };
    Dsv41PfOHops hops{};
    std::array<uint32_t, TT_EP32_CHIPS / TT_DSV41_BLOCK_CHIPS> line_dests{};
    for (size_t dest = 0; dest < ports.size(); ++dest) {
        const std::array<uint32_t, EthGrid::lanes> lanes{grid(dest, 0u), grid(dest, 1u)};
        hops[0][dest] = lanes[0];
        hops[1][dest] = lanes[1];
        if (dest == home || ring(home, lanes[0])) {
            continue;
        }
        const size_t at = foot(dest);
        const uint32_t to_foot = grid(at, 0u);
        const bool neighbour = at != home && ports[home][to_foot].peer == at;
        const uint32_t hop =
            neighbour ? to_foot : lanes[line_dests[places[dest] / TT_DSV41_BLOCK_CHIPS]++ % EthGrid::lanes];
        hops[0][dest] = hop;
        hops[1][dest] = hop;
    }
    return hops;
}

// Throws unless no relay can wait in a cycle (pump_check_acyclic) over every path of `sets`, the route sets a
// launch's every piece rides, with home chip `home`'s o pieces' among them: the grid's set with the home's own rows
// by `hops`, a relay's rows the grid's.
static void dsv41_pf_require_o_hops(const EthPorts &ports, std::span<const PumpRoutes> sets, size_t home,
                                    const Dsv41PfOHops &hops) {
    std::vector<PumpRoutes> with(sets.begin(), sets.end());
    PumpRoutes o = sets[TT_EP32_PUMP_GRID];
    for (uint32_t lane = 0; lane < EthGrid::lanes; ++lane) {
        for (size_t dest = 0; dest < ports.size(); ++dest) {
            o.next[home][eth_channels + lane][dest] = uint8_t(hops[lane][dest]);
        }
    }
    with.push_back(o);
    try {
        pump_check_acyclic(ports, with);
    } catch (const std::runtime_error &cycle) {
        throw std::runtime_error("prefill pass: home chip " + std::to_string(home) +
                                 "'s o pieces' first hops by their destinations' columns: " + cycle.what());
    }
}

// Chip `home`'s pumps as its members' senders take them (TtDsv41PfSender): dsv41_pumps with a destination's first
// hops by `hops`, each a pump the chip's routes already take.
static TtDsv41Pumps dsv41_pf_o_pumps(const Dsv41Step &step, size_t home, uint32_t nonce, const Dsv41PfOHops &hops) {
    TtDsv41Pumps pumps = dsv41_pumps(step, home, nonce);
    const TtDsv41Pump *const begin = pumps.pump, *const end = begin + pumps.count;
    for (uint32_t lane = 0; lane < EthGrid::lanes; ++lane) {
        for (size_t dest = 0; dest < step.chips.size(); ++dest) {
            if (dest == home) {
                continue;
            }
            const uint32_t coord = eth_coord(hops[lane][dest]);
            const TtDsv41Pump *pump = std::find_if(begin, end, [&](const TtDsv41Pump &p) { return p.coord == coord; });
            if (pump == end) {
                throw std::runtime_error("prefill pass: home chip " + std::to_string(home) +
                                         " has no pump on channel " + std::to_string(hops[lane][dest]) + ", chip " +
                                         std::to_string(dest) + "'s o's first hop");
            }
            pumps.next[lane][dest] = uint8_t(pump - begin);
        }
    }
    return pumps;
}

// The host test of a home's o's first hops (dsv41-load --test), on a Galaxy's grid as the host labels one (rings of 4
// along lines of 8, two links a pair): every home's hops pass the check among the step's route sets, and a row's 8
// pieces to another block's chips leave by 4 channels, 2 each. One made cycle is refused by name: a grid set bent at
// two rows, so that a piece goes up the column of chip 0's ring neighbour, across to chip 0's column, down to chip 0
// and out by its ring hop, waits on nothing in a cycle by itself and does with chip 0's o on that ring hop.
void dsv41_pf_o_hops_test() {
    constexpr uint32_t chips = TT_EP32_CHIPS, ring = EthGrid::ring, blocks = chips / TT_DSV41_BLOCK_CHIPS;
    const auto require = [](bool held, const char *what) {
        if (!held) {
            throw std::runtime_error(std::string("prefill o hops: ") + what);
        }
    };
    EthPorts ports(chips);
    EthGrid grid;
    grid.at.resize(chips);
    const auto link = [&](size_t a, uint32_t channel_a, size_t b, uint32_t channel_b) {
        ports[a][channel_a].peer = b;
        ports[a][channel_a].remote_channel = channel_b;
        ports[b][channel_b].peer = a;
        ports[b][channel_b].remote_channel = channel_a;
    };
    // A chip's channels: 0 and 1 on along its ring, 2 and 3 back, 4 and 5 up its line, 6 and 7 down.
    for (uint32_t chip = 0; chip < chips; ++chip) {
        const uint32_t x = chip % ring, y = chip / ring;
        grid.at[chip] = {x, y};
        grid.chip[x][y] = chip;
        for (uint32_t lane = 0; lane < EthGrid::lanes; ++lane) {
            link(chip, lane, (x + 1u) % ring + y * ring, 2u + lane);
            if (y + 1u < EthGrid::line) {
                link(chip, 4u + lane, chip + ring, 6u + lane);
            }
        }
    }
    const A2aRoutes routes = a2a_routes(ports, grid, false);
    const PumpRouteSets sets = {pump_grid_routes(ports, routes), pump_ag8_routes(ports, grid, 0u),
                                pump_block_a2a_routes(ports, grid, 0u), pump_unrouted_routes(chips)};
    std::array<uint8_t, TT_EP32_CHIPS> places{};
    for (uint32_t chip = 0; chip < chips; ++chip) {
        places[chip] = uint8_t(dsv41_grid_place(grid, chip));
    }
    for (uint32_t home = 0; home < chips; ++home) {
        const Dsv41PfOHops hops = dsv41_pf_o_hops(routes, ports, places, home);
        dsv41_pf_require_o_hops(ports, sets, home, hops);
        for (uint32_t block = 0; block < blocks; ++block) {
            std::map<uint32_t, uint32_t> pieces;
            for (uint32_t chip = 0; chip < chips; ++chip) {
                pieces[hops[0][chip]] += places[chip] / TT_DSV41_BLOCK_CHIPS == block ? 1u : 0u;
                require(hops[0][chip] == hops[1][chip] || routes.ring_channels[home] >> hops[0][chip] & 1u ||
                            chip == home,
                        "a destination past the home's ring has one first hop");
            }
            const bool even = std::all_of(pieces.begin(), pieces.end(), [](const auto &channel) {
                return channel.second == 0u || channel.second == 2u;
            });
            require(block == places[home] / TT_DSV41_BLOCK_CHIPS || even,
                    "a row's 8 pieces to another block leave the home 2 a channel");
        }
    }
    PumpRouteSets bent = sets;
    bent[TT_EP32_PUMP_GRID].next[1][eth_channels][2] = 4u;
    bent[TT_EP32_PUMP_GRID].next[1u + ring][6][2] = 2u;
    pump_check_acyclic(ports, bent);
    try {
        dsv41_pf_require_o_hops(ports, bent, 0u, dsv41_pf_o_hops(routes, ports, places, 0u));
    } catch (const std::runtime_error &refusal) {
        require(std::string(refusal.what())
                        .find("home chip 0's o pieces' first hops by their destinations' columns: "
                              "pump routes: relays can wait in a cycle") != std::string::npos,
                "the made cycle is refused by name");
        return;
    }
    require(false, "the made cycle is refused");
}

// A home chip's pieces by link direction in a launch, as a report's words: each direction's sent by its pump and
// taken by its hub's lander.
static std::string dsv41_pf_home_links_line(const Dsv41Step &step, size_t home, const Dsv41LinkPieces &links) {
    std::string line;
    for (size_t i = 0; i < step.ends.size(); ++i) {
        if (step.ends[i].chip == home && (links.sent[i] != 0u || links.landed[i] != 0u)) {
            line += (line.empty() ? "channel " : ", channel ") + std::to_string(step.ends[i].channel) + " " +
                    std::to_string(links.sent[i]) + " / " + std::to_string(links.landed[i]);
        }
    }
    return line;
}

// The busiest three link directions out of the chips of `home`'s block in a launch, as a report's words.
static std::string dsv41_pf_block_links_line(const Dsv41Step &step, size_t home, const Dsv41LinkPieces &links) {
    std::vector<std::pair<uint32_t, size_t>> sent;
    for (size_t i = 0; i < step.ends.size(); ++i) {
        if (step.places[step.ends[i].chip] / TT_DSV41_BLOCK_CHIPS == step.places[home] / TT_DSV41_BLOCK_CHIPS) {
            sent.push_back({links.sent[i], i});
        }
    }
    std::sort(sent.begin(), sent.end(), std::greater<>());
    std::string line;
    for (size_t i = 0; i < std::min<size_t>(sent.size(), 3u); ++i) {
        line += (i ? ", " : "") + eth_end_name(step.ends[sent[i].second]) + " " + std::to_string(sent[i].first);
    }
    return line;
}

// The face slot of these benches' one layer.
constexpr uint32_t dsv41_pf_layer_face_slot = 0u;

// The home chip's members and dealer held, but one that waits in a standing launch (Ep32TilesWait); returns the
// members' workers, in the plan's order.
static std::vector<TensixWorker> dsv41_pf_hold_home_tiles(TtSimApi &api, const Dsv41Step &step, size_t home) {
    const std::vector<TensixWorker> workers = chip_workers(api, home);
    const uint32_t dealer = step.chips[home].owners[TT_DSV41_DEALER];
    std::vector<TensixWorker> at;
    for (const Dsv41Member &m : step.chips[home].plan.members) {
        hold_ep32_loaded(api, home, m.coord);
        at.push_back(
            *std::find_if(workers.begin(), workers.end(), [&](const TensixWorker &w) { return w.coord == m.coord; }));
    }
    hold_ep32_loaded(api, home, dealer);
    return at;
}

// The home chip's members and dealer held and its resident mark cleared, for a bench that lays its own tables over
// a load's; returns the members' workers, in the plan's order.
static std::vector<TensixWorker> dsv41_pf_hold_home(TtSimApi &api, const Dsv41Step &step, size_t home) {
    const std::vector<TensixWorker> at = dsv41_pf_hold_home_tiles(api, step, home);
    dsv41_clear_resident(api, home);
    return at;
}

// A run's layer on the home chip: its strip (the stream's ring below the run and kv_norm's weights) and its merges'
// sinks.
struct Dsv41PfHomeLayer {
    const Dsv41PfStrip &strip;
    const std::vector<uint32_t> &sinks;
};

// The home chip's tables of a launch's runs of `rows` rows, each a window layer of `layers`: the faces' tiles as each
// member reads them (each on the NoC of the shorter way back to it), the dealer's quads, and each layer's merges'
// sinks and kv_norm's weights. One run's are landed in the members' L1, each member's two merges' sinks and a window
// member's kv_norm at decode's address; several runs' lie in the chip's layer tables in DRAM on every channel, a row
// a run from the tables' first (dsv41_sinks_dram_addr, dsv41_kv_norm_dram_addr), where a load's layers' rows lie:
// a bench input until a load. A launch of `steps` steps runs each layer once a step: one layer of several steps is
// several runs, and lies in the tables too. On a load no layer is given and none is written: the members read the
// load's rows (TtDsv41PfRunJob sinks_addr). `pages`: where the members read their entries from DRAM, each source's
// first main KV page at its word of the gathers' table (dsv41_pf_source_pages); empty, the cache's tiles. Returns
// the faces' tiles.
static std::vector<uint32_t> dsv41_pf_lay_home(TtSimApi &api, const Dsv41Step &step, size_t home,
                                               const std::vector<TensixWorker> &at,
                                               const std::vector<Dsv41PfHomeLayer> &layers, uint32_t rows,
                                               uint32_t steps, const std::vector<uint32_t> &pages) {
    constexpr uint32_t units = TT_DSV41_ROW_UNITS;
    const std::vector<Dsv41Member> &members = step.chips[home].plan.members;
    std::vector<uint32_t> face_tiles;
    for (const Dsv41Member &m : members) {
        face_tiles.push_back(m.coord);
    }
    for (size_t m = 0; m < members.size(); ++m) {
        const uint32_t coord = members[m].coord, unit = uint32_t(m % units);
        std::vector<uint32_t> faces = face_tiles;
        for (size_t i = 0; i < faces.size(); ++i) {
            faces[i] |= dsv41_pf_back_on_noc1(at[m], at[i], i % 2u) ? TT_DSV41_PF_NOC1 : 0u;
        }
        write_tile_bytes(api, home, coord, TT_DSV41_PF_FACE_TILES_ADDR, faces.data(), faces.size() * 4u);
        // The gathers' table, the cache's tiles, which a run past the window layers reads its selections through:
        // each on a NoC as the leaf deals them with no team streaming.
        std::vector<uint32_t> gathers = face_tiles;
        const std::vector<bool> on_noc1 = dsv41_pf_gathers_on_noc1(at, m, dsv41_pf_noc1_eighths(0u));
        for (size_t i = 0; i < gathers.size(); ++i) {
            gathers[i] |= on_noc1[i] ? TT_DSV41_PF_NOC1 : 0u;
        }
        const std::vector<uint32_t> &table = pages.empty() ? gathers : pages;
        write_tile_bytes(api, home, coord, TT_DSV41_PF_TABLE_ADDR, table.data(), table.size() * 4u);
        if (layers.size() != 1u) {
            continue;
        }
        write_tile_bytes(api, home, coord, TT_DSV41_PF_SINKS_ADDR,
                         layers[0].sinks.data() + TT_DSV41_UNIT_MERGES * unit * TT_DSV41_MERGE_STATS_BYTES / 4u,
                         TT_DSV41_UNIT_MERGES * TT_DSV41_MERGE_STATS_BYTES);
        if (unit == 0u) {
            write_tile_bytes(api, home, coord, TT_DSV41_KV_NORM_ADDR, layers[0].strip.kv_norm.data(),
                             TT_DSV41_KV_NORM_LAYER_BYTES);
        }
    }
    if (layers.size() > dsv41_dram_slots) {
        throw std::runtime_error("prefill home: " + std::to_string(layers.size()) + " runs pass the layer tables' " +
                                 std::to_string(dsv41_dram_slots) + " rows");
    }
    for (uint32_t i = 0; layers.size() * steps > 1u && i < layers.size() * bh_dram_channels; ++i) {
        const uint32_t run = i / bh_dram_channels, endpoint = dram_endpoint(i % bh_dram_channels, 0u).coord;
        if (layers[run].sinks.size() * 4u != TT_DSV41_SINKS_LAYER_BYTES) {
            throw std::runtime_error("prefill home: a layer's sinks are not a row of the layer tables");
        }
        write_tile_bytes(api, home, endpoint, dsv41_sinks_dram_addr + run * TT_DSV41_SINKS_LAYER_BYTES,
                         layers[run].sinks.data(), TT_DSV41_SINKS_LAYER_BYTES);
        write_tile_bytes(api, home, endpoint, dsv41_kv_norm_dram_addr + run * TT_DSV41_KV_NORM_LAYER_BYTES,
                         layers[run].strip.kv_norm.data(), TT_DSV41_KV_NORM_LAYER_BYTES);
    }
    const std::vector<TtDsv41PfDealQuad> deal_quads = dsv41_pf_deal_quads(members, rows, 0u);
    write_tile_bytes(api, home, step.chips[home].owners[TT_DSV41_DEALER], TT_DSV41_PF_DEAL_QUADS_ADDR,
                     deal_quads.data(), deal_quads.size() * sizeof(TtDsv41PfDealQuad));
    return face_tiles;
}

// A launch's runs on the home chip: `runs` runs of `rows` rows from `position`, a layer each, their q in DRAM from
// `q_dram` (each row's own, or with `q_pieces` its landed pieces' slot: the dealer then deals a row by its run slot's
// gate of `gates`), their o sent under `layer` and the layers after it, a run each. `flag_launch`: a control's, the
// window members' entries flagged under the launch's nonce in every run (TtDsv41PfRunJob). `sinks_addr` and
// `kv_norm_addr`: the first run's rows of the chip's layer tables, or both zero for one run whose layer the host
// landed. `rope_tiles`: nonzero, the members read their rows' RoPE rows by position from the chip's plain table and
// make their positions (TtDsv41PfRunJob); zero, the tasks hold both as the host laid them. The launch is `steps`
// steps of those runs (dsv41_pf_lay_steps). `hold_cycles`: a control's, the chip's first quad dealt a hold at its
// first deal and its members off the rows that long (TtDsv41PfDealQuad, TtDsv41PfRunJob hold_cycles). `window_runs`:
// a step's runs before the schedule's first index layer (TtDsv41PfRunJob): at a later run a row's task's selections
// count and its RoPE rows are the YaRN table's. `source_runs`: the step's runs whose entries its chains make
// (TtDsv41PfDealJob). `last_rows`: the launch's last step's rows (dsv41_pf_step_rows), `rows` for a whole step; a
// run with none is refused. `held_whole`: a control's, the held quad's members' jobs laid a whole step.
// `selects_all`: a row past the window runs selects its run's source's entries by the member's own select-all rule
// (TtDsv41PfRunJob); false with no source. `index_layers` and `candidate_layer`: the launch's schedule, by which a
// member takes a run's source (zero: one cache for every run).
struct Dsv41PfHomeRun {
    uint32_t rows, position, q_dram, q_pieces, layer;
    uint32_t runs = 1u;
    std::array<TtDsv41PfDealGate, TT_DSV41_PF_RUNS> gates{};
    uint32_t flag_launch = 0u;
    uint32_t sinks_addr = 0u, kv_norm_addr = 0u;
    uint32_t rope_tiles = 0u;
    uint32_t steps = 1u;
    uint32_t hold_cycles = 0u;
    uint32_t window_runs = 0u;
    std::array<uint32_t, 2> source_runs{};
    uint32_t last_rows = 0u;
    bool held_whole = false;
    bool selects_all = false;
    uint64_t index_layers = 0u;
    uint32_t candidate_layer = 0u;
    // Its sources' caches' stride and its first selecting layer (TtDsv41PfRunJob cache_stride, select_layer).
    uint32_t cache_stride = 0u, select_layer = 0u;
    // False: the members read their selections' entries from DRAM (TtDsv41PfRunJob cache 0).
    bool cache = true;
    // The rings below the run lie in DRAM as the launch before wrote them back: none is laid.
    bool rings_left = false;
    // The launch's scan's tops as its dealer gates rows by them (TtDsv41PfDealJob top_pieces); zero, no scan.
    uint32_t top_pieces = 0u, top_rounds = 0u, top_sets = 0u;
    // Its o's first hops (dsv41_pf_o_hops); the grid's where they are not given.
    std::optional<Dsv41PfOHops> o_hops = std::nullopt;
    // The step's cohorts (TtDsv41PfRunJob group): `runs` and `window_runs` are then counted in runs, a layer's of
    // each cohort in turn, and a ring is a layer's.
    uint32_t group = 1u;
};
// A home chip's hubs' table of a launch's source lies under the land ring, past the pump's local ring.
static_assert(pump_local_addr + 2u * dsv41_pump_slots * TT_DSV41_PIECE_SLOT_BYTES <= TT_DSV41_PF_HUB_ENTRIES_ADDR);

// Where a home chip's plain RoPE table's tiles lie, as its members' jobs take it (TtDsv41PfRunJob rope_tiles): the
// channels the chip's plan gives them, a load's (dsv41_model_table_pieces).
static uint32_t dsv41_pf_home_rope_tiles(const Dsv41Step &step, size_t chip, uint32_t users) {
    const std::array<uint32_t, dsv41_dram_plain_rope_tiles> plain =
        dsv41_plain_rope_channels(step.chips[chip].plan, users);
    uint32_t channels[TT_DSV41_SHARED_TILES];
    std::copy(plain.begin(), plain.end(), channels);
    return dsv41_pf_rope_tiles(channels);
}

// The plain RoPE table's rows of `rows` positions from `position` on a home chip that holds no load, where a load
// lays them (a bench input: its producer a load's tables).
static void dsv41_pf_lay_plain_rope(TtSimApi &api, const Dsv41Step &step, size_t chip, uint32_t users,
                                    uint32_t position, uint32_t rows) {
    const std::array<uint32_t, dsv41_dram_plain_rope_tiles> plain =
        dsv41_plain_rope_channels(step.chips[chip].plan, users);
    std::vector<float> table(size_t(dsv41_dram_plain_rope_tiles) * rows * 16u);
    for (uint32_t r = 0; r < rows; ++r) {
        dsv41_rope_table_row(table.data(), rows, r, dsv41_rope_plain, position + r);
    }
    for (uint32_t tile = 0; tile < dsv41_dram_plain_rope_tiles; ++tile) {
        write_tile_bytes(api, chip, dram_endpoint(plain[tile], 0u).coord,
                         uint32_t(dsv41_dram_plain_rope().addr) + position * 64u, &table[size_t(tile) * rows * 16u],
                         rows * 64u);
    }
}

// The run slots a launch of `runs` runs takes on its home chip, its step a group of `group` cohorts.
static uint32_t dsv41_pf_run_slots(uint32_t runs, uint32_t group) {
    return std::min(runs, dsv41_pf_group_slots(group));
}

// The dealer's gates of such a launch's runs whose first's pieces land under `layer`: a slot's first run's layer, in
// its own lines.
static std::array<TtDsv41PfDealGate, TT_DSV41_PF_RUNS> dsv41_pf_gates(uint32_t layer, uint32_t runs, uint32_t group) {
    std::array<TtDsv41PfDealGate, TT_DSV41_PF_RUNS> gates{};
    for (uint32_t slot = 0; slot < dsv41_pf_run_slots(runs, group); ++slot) {
        gates[slot] = {tt_nonce_add(layer, slot), slot};
    }
    return gates;
}

// A run's ring of the bench's stream in DRAM (TtDsv41PfRunJob ring_addr, runs): its pieces a staging a run past the
// first's (dsv41_pf_ring_pieces).
template<class F> static void dsv41_pf_run_ring_pieces(uint32_t run, F f) {
    dsv41_pf_ring_pieces(
        [&](uint32_t coord, uint32_t addr, size_t from) { f(coord, addr + run * TT_DSV41_PF_STAGED_BYTES, from); });
}

// Loads the home chip's part of launch `nonce`: each run's ring below the run (`rings`; a layer's below its first
// cohort's run in a group) into DRAM, the dealer's job and each member's with its sender's descriptor, its pumps the
// launch's of nonce `pumps` (a standing launch's make's nonce is its own). Returns their coordinates, the members'
// first.
static std::vector<uint32_t> dsv41_pf_load_home(TtSimApi &api, const Dsv41Step &step, size_t home,
                                                const std::vector<TensixWorker> &at,
                                                const std::vector<std::vector<uint8_t>> &rings, uint32_t nonce,
                                                uint32_t pumps, const Dsv41PfHomeRun &run) {
    constexpr uint32_t units = TT_DSV41_ROW_UNITS;
    const std::vector<Dsv41Member> &members = step.chips[home].plan.members;
    const uint32_t dealer = step.chips[home].owners[TT_DSV41_DEALER];
    if (!dsv41_pf_group_ok(run.group) || rings.size() * run.group != run.runs ||
        uint64_t(dsv41_pf_ring_dram) + rings.size() * TT_DSV41_PF_STAGED_BYTES >
            dsv41_dram_region(dsv41_dram_region_windows).end) {
        throw std::runtime_error("prefill home: " + std::to_string(run.runs) + " runs in cohorts of " +
                                 std::to_string(run.group) + " with " + std::to_string(rings.size()) +
                                 " rings: a ring a run's layer, in the windows' region");
    }
    if (!dsv41_pf_last_rows_ok(run.rows, run.last_rows)) {
        throw std::runtime_error("prefill home: a last step of " + std::to_string(run.last_rows) + " rows of runs of " +
                                 std::to_string(run.rows) + ": 1 to the run's rows");
    }
    dsv41_pf_require_dealer_tile({run.gates[0].layer != 0u, dsv41_pf_jobs(run.position, run.rows), false});
    const uint32_t quads = uint32_t(members.size()) / units;
    if (run.runs * run.steps > 1u && !dsv41_pf_order_holds(run.rows, quads)) {
        throw std::runtime_error("prefill home: runs of " + std::to_string(run.rows) + " rows on " +
                                 std::to_string(quads) + " quads: a launch of several runs takes " +
                                 std::to_string(TT_DSV41_PF_ORDER_QUAD_ROWS) +
                                 " rows a quad a run at least, the bound a member's order of rows rests on (a row "
                                 "under two runs past its place); fewer rows a run are a part step's "
                                 "(last_rows)");
    }
    for (uint32_t k = 0; !run.rings_left && k < rings.size(); ++k) {
        dsv41_pf_run_ring_pieces(k, [&](uint32_t coord, uint32_t addr, size_t from) {
            write_tile_bytes(api, home, coord, addr, rings[k].data() + from, TT_DSV41_PF_RING_PIECE_BYTES);
        });
    }
    const std::array<uint8_t, TT_DSV41_PF_MAX_QUADS * 16u> no_asks{};
    write_tile_bytes(api, home, dealer, TT_DSV41_PF_DEAL_ASKS_ADDR, no_asks.data(), no_asks.size());
    TtDsv41PfDealJob deal{nonce,
                          0u,
                          TT_EP32_KIND_DSV41_PF_DEAL,
                          run.rows,
                          quads,
                          run.position,
                          0u,
                          0u,
                          run.runs,
                          {},
                          {run.source_runs[0], run.source_runs[1]},
                          run.last_rows,
                          dsv41_pf_group_slots(run.group),
                          run.top_pieces,
                          run.top_rounds,
                          run.top_sets,
                          {uint32_t(run.index_layers), uint32_t(run.index_layers >> 32)},
                          run.candidate_layer,
                          run.select_layer};
    std::copy(run.gates.begin(), run.gates.end(), deal.q_gate);
    load_ep32_job(api, home, dealer, deal);
    dsv41_pf_lay_steps(api, home, dealer, run.steps);
    if (run.hold_cycles) {
        TtDsv41PfDealQuad held = dsv41_pf_deal_quads(members, run.rows, 0u)[0];
        held.holds = 1u;
        held.hold_at[0] = 0u;
        write_tile_bytes(api, home, dealer, TT_DSV41_PF_DEAL_QUADS_ADDR, &held, sizeof(held));
    }
    TtDsv41PfSender sender{};
    std::copy(step.block_chips.begin(), step.block_chips.end(), sender.block_chips);
    sender.pumps = run.o_hops ? dsv41_pf_o_pumps(step, home, pumps, *run.o_hops) : dsv41_pumps(step, home, pumps);
    std::vector<uint32_t> coords;
    for (size_t m = 0; m < members.size(); ++m) {
        const uint32_t coord = members[m].coord, endpoint = uint32_t(m % TT_BH_DRAM_ENDPOINTS);
        const std::array<uint8_t, TT_DSV41_PF_JOB_ADDR - TT_DSV41_PF_DONE_ADDR> no_lines{};
        write_tile_bytes(api, home, coord, TT_DSV41_PF_DONE_ADDR, no_lines.data(), no_lines.size());
        write_tile_bytes(api, home, coord, TT_DSV41_PF_SENDER_ADDR, &sender, sizeof(sender));
        TtDsv41PfRunJob job{};
        job.nonce = nonce;
        job.kind = TT_EP32_KIND_DSV41_PF_RUN;
        job.unit = uint32_t(m % units);
        job.quad = uint32_t(m / units);
        job.dealer = dealer;
        for (uint32_t u = 0; u < units; ++u) {
            job.members[u] = members[m / units * units + u].coord;
        }
        for (uint32_t c = 0; c < bh_dram_channels; ++c) {
            job.kv_coord[c] = dram_endpoint(c, endpoint).coord;
        }
        job.datums_noc = 0u;
        job.cache = run.cache ? 1u : 0u;
        job.pull_nocs = dsv41_pf_pull_nocs(3u, at[m], &at[m / units * units]);
        job.rows = run.rows;
        job.last_rows = run.last_rows;
        job.position = run.position;
        job.ring_channel = dsv41_pf_ring_first;
        job.ring_addr = dsv41_pf_ring_dram;
        job.face_slot = dsv41_pf_layer_face_slot;
        job.q_dram = run.q_dram;
        job.o_out = 1u;
        job.o_layer = run.layer;
        job.q_pieces = run.q_pieces;
        job.runs = run.runs;
        job.sinks_addr = run.sinks_addr;
        job.kv_norm_addr = run.kv_norm_addr;
        job.flag_launch = run.flag_launch;
        job.rope_tiles = run.rope_tiles;
        job.window_runs = run.window_runs;
        job.group = run.group;
        job.slots = dsv41_pf_group_slots(run.group);
        job.selects_all = run.selects_all ? 1u : 0u;
        job.index_layers[0] = uint32_t(run.index_layers);
        job.index_layers[1] = uint32_t(run.index_layers >> 32);
        job.candidate_layer = run.candidate_layer;
        job.cache_stride = run.cache_stride;
        job.select_layer = run.select_layer;
        job.rope_yarn = dsv41_rope_dram_addr;
        job.hold_cycles = job.quad == 0u ? run.hold_cycles : 0u;
        job.last_rows = job.quad == 0u && run.held_whole ? run.rows : job.last_rows;
        load_ep32_job(api, home, coord, job);
        dsv41_pf_lay_steps(api, home, coord, run.steps);
        coords.push_back(coord);
    }
    coords.push_back(dealer);
    return coords;
}

// Waits for the home chip's members and dealer of launch `nonce`. A launch that does not
// finish prints where its quads stand. One whose first member is not done past a launch's usual time is looked at
// (`late`, which throws where it knows why) each quarter second to the limit: no launch of a prompt in the traffic's
// lengths runs that long, so theirs are waited for as before.
static void dsv41_pf_finish_home(TtSimApi &api, const Dsv41Step &step, size_t home, uint32_t nonce,
                                 const std::string &name, const std::function<void()> &late) {
    const std::vector<Dsv41Member> &members = step.chips[home].plan.members;
    const uint32_t dealer = step.chips[home].owners[TT_DSV41_DEALER];
    const auto begin = std::chrono::steady_clock::now(), deadline = begin + std::chrono::seconds(5);
    TtEp32Result first{};
    for (auto look = begin + std::chrono::milliseconds(500);
         look < deadline && !poll_result(api, home, members[0].coord, TT_EP32_RESULT_ADDR, nonce, first, look);
         look = std::chrono::steady_clock::now() + std::chrono::milliseconds(250)) {
        late();
    }
    try {
        for (size_t m = 0; m < members.size(); ++m) {
            (void)finish_ep32_job(api, home, members[m].coord, nonce, deadline, name);
        }
        (void)finish_ep32_job(api, home, dealer, nonce, deadline, name + "'s dealer");
    } catch (const std::exception &) {
        std::printf("%s: a launch did not finish; the quads not at their end:\n%s", name.c_str(),
                    dsv41_pf_hang_report(api, home, members, dealer, {}).c_str());
        throw;
    }
}

// The home chip's members' stats of a launch that finished (dsv41_pf_finish_home), a bench's report's: a host read
// is 32 B a round trip, the members' some milliseconds, and a maker's launch, which reports none, reads none.
static std::vector<std::array<uint32_t, TT_DSV41_PF_STATS>> dsv41_pf_home_stats(TtSimApi &api, const Dsv41Step &step,
                                                                                size_t home) {
    const std::vector<Dsv41Member> &members = step.chips[home].plan.members;
    std::vector<std::array<uint32_t, TT_DSV41_PF_STATS>> stats(members.size());
    for (size_t m = 0; m < members.size(); ++m) {
        read_tile_bytes(api, home, members[m].coord, TT_DSV41_PF_STATS_ADDR, stats[m].data(), sizeof(stats[m]));
    }
    return stats;
}

void dsv41_prefill_o_bench(TtSimApi &api, const Dsv41Step &step, const EthPorts &ports, const Dsv41PfOBench &bench) {
    constexpr uint32_t units = TT_DSV41_ROW_UNITS, timed = 3u, face = TT_DSV41_PF_FACE_ENTRIES;
    const uint32_t rows = bench.rows, position = bench.position;
    const size_t home = bench.home;
    const Dsv41Shape shape = dsv41_shape(dsv41_pf_tops_users);
    if (step.chips.size() != TT_EP32_CHIPS || home >= TT_EP32_CHIPS) {
        throw std::runtime_error("prefill o: the run's home is a chip of the step's " + std::to_string(TT_EP32_CHIPS));
    }
    const std::vector<uint32_t> chains = dsv41_pf_chains(step, home);
    const std::vector<Dsv41Member> &members = step.chips[home].plan.members;
    const uint32_t quads = uint32_t(members.size()) / units;
    // The rows' q in DRAM: past the run's tasks.
    const uint32_t q_dram = dsv41_pf_task_dram(rows + TT_BH_DRAM_CHANNELS - 1u, 0u);
    if (rows < 3u || rows > chains.size() * shape.block_rows || members.size() % units ||
        quads > TT_DSV41_PF_MAX_QUADS ||
        uint64_t(dsv41_pf_q_dram(q_dram, rows - 1u)) + TT_DSV41_ATTN_Q_BYTES >
            dsv41_dram_region(dsv41_dram_region_rows).end) {
        throw std::runtime_error("prefill o: a run is 3 to " + std::to_string(chains.size() * shape.block_rows) +
                                 " rows (the chains' of three blocks) on at most " +
                                 std::to_string(TT_DSV41_PF_MAX_QUADS) + " quads, its q in the rows' region");
    }
    if (position > TT_DSV41_ROPE_POSITIONS - rows ||
        (position + rows - 1u) / face - position / face >= TT_DSV41_PF_CACHE_TILES || bench.control > 2u) {
        throw std::runtime_error("prefill o: a run of " + std::to_string(rows) + " rows from position " +
                                 std::to_string(position) +
                                 " passes the model's positions or a face a tile, or its control is not 1 or 2");
    }
    const double mhz = step.chips[home].mhz;
    const std::vector<TensixWorker> at = dsv41_pf_hold_home(api, step, home);

    const Dsv41PfStrip strip = dsv41_pf_strip(position, rows);
    const std::vector<uint8_t> ring = dsv41_pf_ring_below(strip, position),
                               ring_after = dsv41_pf_ring_bytes(strip, position + rows - 1u);
    const std::vector<uint32_t> sinks = dsv41_sinks(2u);
    std::mt19937 random(9101u);
    std::vector<std::vector<uint8_t>> qs;
    for (uint32_t r = 0; r < rows; ++r) {
        qs.push_back(dsv41_random_attn_q(random));
    }
    // The controls' rows: control 1's member is unit 1 of the middle row; control 2's two rows ride different chains
    // where the run has them.
    const uint32_t unsent_row = rows / 2u, unsent_unit = 1u;
    const std::array<uint32_t, 2> swapped = {rows / 3u, 2u * rows / 3u};
    std::vector<TtDsv41PfHome> homes(rows);
    std::vector<std::vector<uint8_t>> expected(rows);
    host_parallel(rows, [&](size_t i) {
        const uint32_t r = uint32_t(i);
        const Dsv41PfRow row{position + r, 0u, dsv41_pf_row_scale(r), {}, dsv41_rope_yarn};
        expected[r] = dsv41_pf_row_merged(
            row, dsv41_pf_row_partials(row, {dsv41_attn_q_rows(qs[r])}, strip, true, Dsv41PfMade{}), sinks);
        homes[r] = dsv41_pf_chain_home(chains, r);
        const uint32_t to = bench.control != 2u ? r : r == swapped[0] ? swapped[1] : r == swapped[1] ? swapped[0] : r;
        std::array<TtDsv41PfTask, units> tasks;
        for (uint32_t u = 0; u < units; ++u) {
            tasks[u] = dsv41_pf_task_of(r, row, u, strip);
            tasks[u].home = bench.control == 1u && r == unsent_row && u == unsent_unit
                                ? TT_DSV41_PF_NO_HOME
                                : dsv41_pf_home_word(dsv41_pf_chain_home(chains, to));
        }
        const uint32_t coord = dram_endpoint(dsv41_pf_task_channel(r), 0u).coord;
        write_tile_bytes(api, home, coord, dsv41_pf_task_dram(r, 0u), tasks.data(), sizeof(tasks));
        write_tile_bytes(api, home, coord, dsv41_pf_q_dram(q_dram, r), qs[r].data(), qs[r].size());
    });
    const std::vector<Dsv41PfOPiece> pieces = dsv41_pf_o_pieces(step, homes);
    for (const auto &[chip, tiles] : dsv41_pf_o_tiles(pieces)) {
        for (uint32_t tile : tiles) {
            hold_ep32_worker(api, chip, tile);
        }
    }
    const std::vector<uint32_t> face_tiles = dsv41_pf_lay_home(api, step, home, at, {{strip, sinks}}, rows, 1u, {});

    // One launch: the step's links under its nonce, every chip's hubs on the prefill image, the home chip's dealer and
    // members with their sender's descriptor; once they are done it waits for the pieces' flags and stops the links.
    struct Launch {
        uint32_t nonce, layer;
        std::vector<std::array<uint32_t, TT_DSV41_PF_STATS>> stats;
        Dsv41LinkPieces links;
    };
    const auto launch = [&] {
        const uint32_t nonce = ep32_nonce();
        Launch launched{nonce, tt_nonce_add(nonce, 1u), {}, {}};
        const Dsv41Links links = plan_dsv41_links(step, ports, nonce);
        std::vector<std::vector<uint32_t>> hubs(step.chips.size());
        host_parallel(hubs.size(), [&](size_t c) {
            hubs[c] = load_dsv41_hubs(api, step, links, c, dsv41_pf_tops_users, dsv41_prefill_image());
        });
        Dsv41PfHomeRun run{rows, position, q_dram, 0u, launched.layer};
        run.last_rows = rows;
        const std::vector<uint32_t> coords = dsv41_pf_load_home(api, step, home, at, {ring}, nonce, nonce, run);
        // A chip starts by its first worker's clock: the home chip its jobs and then its hubs, any other its hubs.
        std::vector<std::vector<uint32_t>> first = hubs, rest(hubs.size());
        first[home] = coords;
        rest[home] = hubs[home];
        (void)start_dsv41_launch(api, step, links, first, rest, "prefill o");
        dsv41_pf_finish_home(api, step, home, nonce, "prefill o", [] {});
        launched.stats = dsv41_pf_home_stats(api, step, home);
        const std::vector<size_t> unflagged = dsv41_pf_o_wait(api, pieces, launched.nonce, launched.layer, 2.0);
        // Control 1's two pieces, and no other, stay unflagged.
        std::vector<size_t> unsent;
        for (size_t i = 0; bench.control == 1u && i < pieces.size(); ++i) {
            if (pieces[i].row == unsent_row && pieces[i].group / TT_DSV41_UNIT_MERGES == unsent_unit) {
                unsent.push_back(i);
            }
        }
        if (!unflagged.empty()) {
            const bool as_must = bench.control == 1u && unflagged == unsent;
            throw std::runtime_error("prefill o: " + std::string(as_must ? "control 1: " : "") +
                                     dsv41_pf_o_lacking(api, step, pieces, unflagged) +
                                     (as_must ? ", with its member's other piece and no other, as it must" : ""));
        }
        if (bench.control == 1u) {
            throw std::runtime_error("prefill o: control 1's unsent pieces were flagged");
        }
        launched.links = stop_dsv41_links(api, step, hubs, nonce,
                                          std::chrono::steady_clock::now() + std::chrono::seconds(2), "prefill o");
        return launched;
    };
    std::vector<double> row_us;
    for (uint32_t run = 0; run < (bench.control ? 1u : timed); ++run) {
        const Launch launched = launch();
        const std::vector<uint32_t> differ = dsv41_pf_o_differ(api, pieces, expected),
                                    entries = dsv41_pf_faces_differ(api, home, face_tiles, dsv41_pf_layer_face_slot,
                                                                    strip, position, rows, launched.nonce);
        std::vector<uint8_t> rung(ring_after.size());
        dsv41_pf_ring_pieces([&](uint32_t coord, uint32_t addr, size_t from) {
            read_tile_bytes(api, home, coord, addr, rung.data() + from, TT_DSV41_PF_RING_PIECE_BYTES);
        });
        const std::string described =
            "rows whose o pieces differ from the proxy's where they landed: " + dsv41_pf_listed(differ) +
            "; positions whose made entries do: " + dsv41_pf_listed(entries) + "; the ring written back " +
            (rung != ring_after ? "differs" : "is the proxy's");
        const bool alone =
            differ == std::vector<uint32_t>(swapped.begin(), swapped.end()) && entries.empty() && rung == ring_after;
        if (bench.control == 2u && !alone) {
            throw std::runtime_error("prefill o: control 2 must change rows " + std::to_string(swapped[0]) + " and " +
                                     std::to_string(swapped[1]) + " alone: " + described);
        }
        if (bench.control == 2u) {
            std::printf("prefill o, %u rows from position %u, control 2 (rows %u and %u's homes swapped): %s, as it "
                        "must\n",
                        rows, position, swapped[0], swapped[1], described.c_str());
            return;
        }
        if (!differ.empty() || !entries.empty() || rung != ring_after) {
            throw std::runtime_error("prefill o: launch " + std::to_string(run) + ": " + described);
        }
        uint32_t done = 0, rows_end = 0;
        std::vector<double> o_us;
        for (size_t m = 0; m < members.size(); ++m) {
            const uint32_t ran = launched.stats[m][TT_DSV41_PF_STAT_ROWS];
            done += m % units ? 0u : ran;
            rows_end = std::max(rows_end, launched.stats[m][TT_DSV41_PF_STAT_ROWS_END]);
            if (ran != 0u) {
                o_us.push_back(launched.stats[m][TT_DSV41_PF_STAT_O_OUT] / mhz / double(ran));
            }
        }
        if (done != rows) {
            throw std::runtime_error("prefill o: launch " + std::to_string(run) + ", the quads ran " +
                                     std::to_string(done) + " rows");
        }
        row_us.push_back(rows_end / mhz / rows);
        std::printf("  launch %u: every row's %u o pieces match the proxy in the chains' repackers (%zu pieces), with "
                    "the made entries in the faces and the ring written back; the rows %.1f us, %.3f us a row; a "
                    "member's two pieces out %.2f us a row (the median member, the most %.2f); pieces by link "
                    "direction: %s\n",
                    run, TT_DSV41_BLOCK_CHIPS, pieces.size(), rows_end / mhz, row_us.back(), dsv41_pf_median(o_us),
                    *std::max_element(o_us.begin(), o_us.end()), dsv41_link_pieces_line(step, launched.links).c_str());
    }
    std::sort(row_us.begin(), row_us.end());
    std::printf("prefill o, chip %zu (block %u), %u rows of one stream from position %u on %zu members (%u quads), a "
                "window layer's rows (no selection, q a row from DRAM), their o to the chains of blocks %u, %u and %u "
                "through the step's pumps and hubs: %.3f us a row (median of %u launches; %.3f to %.3f), the rows' "
                "time with their o sent, not the pieces' landing; Tensix clock %.0f MHz\n",
                home, step.places[home] / TT_DSV41_BLOCK_CHIPS, rows, position, members.size(), quads, chains[0],
                chains[1], chains[2], row_us[row_us.size() / 2u], timed, row_us.front(), row_us.back(), mhz);
}

// The joined start pass: one launch of decode's start pass on the chains of the
// three blocks that are not the home's (768 rows, decode's shape at 32 rows a chip, decode's members, owners, router
// tiles and hubs on the prefill image) with the run's home chip in the fourth block running the run job. The chains'
// summers gather their rows' embedding columns and send x_attn; q_a/kv and q_b run as decode's; the chains'
// repackers send each row's q pieces to the home chip (TtDsv41PfChainLine), whose landers write them to the rows'
// slots in its DRAM and flag them on the dealer; the dealer deals a row once its eight flags are in; the home chip's
// members take q, kv and scale from the slot and send the row's o back to the chain's repackers, where wo_a, wo_b
// and the attention site follow as decode's. The host lays tables and weights before the launch and reads after it.
//
// Every stage is compared with the proxy for every row where the launch leaves it: x_attn, q_a, kv and
// q on the chains' chips, the rows' slots in the home chip's DRAM, o in the chains' repackers, wo_a, wo_b and the
// attention site on the chains' chips, the made entries and the ring; and each launch prints its stages' stamps, the
// chains' and the home chip's, as us after the launch's go.
//
// A leaf boundary: the host lays the rows' embedding rows in the chains' chips' DRAM, as decode's start has them (the
// device producer: a load's embedding table, by the prompt's tokens). The layer's tables, the rows' positions and
// RoPE rows, the ring below the run and the members' tables are host-laid, as decode's are.
//
// Run row r rides chain r / 256 as block row r mod 256 at position `position` + r: a chain's schedule holds its
// block's users' positions in block row order (dsv41_pf_chain_positions), which the q_b jobs' RoPE and the proxy
// both take.
//
// `control` 1 gives one repacker's group a run row past the run's: the home chip's landers refuse its sixteen pieces
// and the launch must stop on the dealer's name for the first row and place lacking. Control 2 swaps the run rows of
// two groups of one chain chip: every piece lands, and the compare must name those rows' slots and entries, and
// their o, with what follows it on the chain, with that of the rows whose window holds them. Control 3 lays one wo_a
// member's sections of the last chain as another place's: the compare must name wo_a and what follows it for that
// chain's rows, and nothing before. Control 4 has the home chip's landers flag a piece when they take it and write it
// dsv41_pf_flag_first_us later (TtDsv41PfHomeLine flag_first): the compare must name rows' o, read from slots their
// pieces had not reached, and no slot, since every write lands in the end.
//
// `hot` rows of the run pick one expert in a two-pass launch's FFN half (dsv41_pf_hot_slots); 0 for the routers' own
// routes.

// What a prefill load gives a launch on it, once every chip's mark is the load's plan's
// (tt_dsv41_prefill_load.cpp, dsv41_pf_launch_load), and the prompt the launch runs.
struct Dsv41PfOnLoad {
    // The chain chips in run order and the Engram buckets each one's load holds (bit m: module m's).
    std::vector<size_t> chain_chips;
    std::vector<uint32_t> buckets;
    // By layer slot: the release expert each chain chip's lane holds ([chain chip][lane]) and the slot a chain's row
    // takes each expert at ([chain][release expert]).
    std::vector<std::vector<std::vector<uint16_t>>> held, placed;
    // The prompt's token ids: run row r's is the token at position r, a row's past the prompt's end its last. Those
    // rows are none (a part step, dsv41_pf_last_rows): no row of the prompt reads them.
    std::vector<uint32_t> tokens;
    // A prompt with images (--image-spans): the spans' bytes and, by position, the row of an id that is an image
    // word; none, a prompt of text.
    std::vector<uint16_t> spans = {};
    std::vector<const uint16_t *> image_rows = {};
    // The load's shares: a launch with an image's row reads the routers' biases of such rows there
    // (dsv41_share_router_bias_vl), a maker's too, whose sources read no file.
    std::string shares = {};
};
// --image-spans: the file of a load's prompt's images' spans; empty, a prompt of text.
static std::string dsv41_pf_image_spans;
// Whether a launch of this process laid the routers' biases of an image's rows on its chains' chips
// (dsv41_dram_router_bias_vl).
static bool dsv41_pf_bias_vl_laid = false;
// Throws unless `bytes` from `addr` of a chip's DRAM lie in what a launch writes on a chip of its role under a
// prefill load (tt_dsv41_prefill_load.cpp, dsv41_pf_launch_ranges).
void dsv41_pf_require_launch_write(size_t chip, bool home, uint64_t addr, uint64_t bytes);
// A layer slot's router bias of an image's rows under the shares; none where they hold none (tt_dsv41_load.cpp).
std::vector<float> dsv41_share_router_bias_vl(const std::string &shares, uint32_t layer);
// A device-made state kept in its own bytes, and held to the reference's part by part (tt_dsv41_state.cpp).
void dsv41_write_state(const std::string &directory, const Dsv41UserState &state);
void dsv41_state_against(const Dsv41UserState &reference, const Dsv41UserState &device);
// Throws unless a hand-off's image holds the state and gives it back (tt_dsv41_handoff.cpp).
void dsv41_handoff_state_holds(const Dsv41UserState &state);
// The hook-up's prefill half, of a launch of the model's layers on a load from position 0 or from a laid
// state's. --state-ref:
// the reference tool's state directory of the launch's prompt, which the state the launch leaves is held to.
// --state-out: the directory that state is written to in its own bytes, as dsv41_read_state and so
// `tt-lab dsv41-state-send` take it. --streams-out: the file the proxy's last pass is written to before the launch,
// what the layer's FFN half takes of its rows that are rows, every step's of a walk (dsv41_pf_write_streams): the
// device's arithmetic's end, for the reference's last FFN half, norm and head. --state-in: the directory of the state
// the launch begins from in place of position 0 (Dsv41PfPassBench state). Set by dsv41_prefill_pass_states before
// the bench runs.
static std::string dsv41_pf_state_reference, dsv41_pf_state_out, dsv41_pf_streams_out, dsv41_pf_state_in;
// --state-in's state, read before the device is opened; none without it.
static std::optional<Dsv41UserState> dsv41_pf_state_laid() {
    if (dsv41_pf_state_in.empty()) {
        return std::nullopt;
    }
    return dsv41_read_state(dsv41_pf_state_in);
}

// A maker's launch of a prompt on a load (tt-lab dsv41-prefill-make, tt_dsv41_prefill_make.cpp): the model's layers
// from position 0 in one launch, or a step from a laid state's position (the bench's `state`, its --entries dram
// --scan device form), with no proxy run and nothing compared. `at` is told each stage as it is reached,
// once: `sourced`, its sources are made; `device`, the Galaxy is open; `opened`, it holds the load's marks; `laid`,
// the launch is laid and its start not yet written (a throw there ends the make with nothing started); `ended`, the
// launch has ended right and its links are stopped (a throw there leaves the state unread); `read`, `state` holds
// what the launch left on its home chip (dsv41_pf_state_read).
enum class Dsv41PfMakeStage {
    none,
    sourced,
    device,
    opened,
    laid,
    ended,
    read
};
// A launch on the host's clock, seconds, each part from the one before: the hubs', the chains' chips' and the home
// chips' loads, the start, the timed start's lead, the home chips seen done after the go, the chains' results, the
// links stopped, the stamps and records read.
struct Dsv41PfHostTimes {
    double hubs, chains, homes, start, lead, seen, results, stopped, reads;
};

struct Dsv41PfMake {
    std::function<void(Dsv41PfMakeStage)> at;
    Dsv41UserState state = {};
    // A server's make: the state it left, its session's own and not a copy, which stands as it is until that
    // session's next make.
    const Dsv41UserState *made = nullptr;
    // A server's make: whether turns of its request's prompt follow this one.
    bool more = false;
    // The state the launch begins from, the bench's (Dsv41PfPassBench state), as the maker's own: the read of the
    // state the launch leaves takes its sources' lists out of it (dsv41_pf_state_read). None: a launch from
    // position 0.
    Dsv41UserState *from = nullptr;
    // The prompt's image rows by position, the bench's (Dsv41PfPassBench image_rows); none: a prompt of text.
    const std::vector<const uint16_t *> *image_rows = nullptr;
    Dsv41PfHostTimes host = {};
    // The bench's host work before the launch, seconds, by named part in its order.
    std::vector<std::pair<const char *, double>> laps = {};
    // Full admitted positions, including turns after this one. Used to select a stable device layout.
    size_t request_positions = 0;
};

// A home chip's rows' tasks as the host lays them (dsv41_pf_row_tasks): the run slots, and each row's home's word.
struct Dsv41PfTasksLaid {
    size_t chip = 0;
    uint32_t slots = 0;
    std::vector<uint32_t> homes = {};
    bool operator==(const Dsv41PfTasksLaid &) const = default;
};

// A standing launch (the park; dsv41_prefill_map.h, TT_DSV41_PF_WAIT_GO): a
// server's launch on the 32-row image that stays up between its makes, each make its next steps. `bound`: the
// launch's steps on its chains, at which it ends; the make that would pass them begins another. The rest is the
// launch's while it stands (`up`): its nonce, the steps and the makes it has taken, its chains' workers, its hubs and
// the home block's servers, [chip], and the tiles that wait in it for a make, each with the go it last took.
// `planned`: the laid step with the chains' chips' plans as the server's first make planned them, every make's (a
// server's makes are one bench's, of one shape).
struct Dsv41PfStanding {
    uint32_t bound;
    bool up = false;
    uint32_t nonce = 0u, steps = 0u, makes = 0u;
    std::vector<std::vector<uint32_t>> workers = {}, hubs = {}, servers = {};
    Ep32Waiting waiting = {};
    std::optional<Dsv41Step> planned = std::nullopt;
    // The home's rows' tasks as a make of the launch laid them last; none before its first. No launch writes its
    // tasks' range (a member fills its own copy of a task), so a make of the same tasks writes none
    // (dsv41_pf_lay_tasks) and the launch's end reads them back (dsv41_pf_require_tasks_stand). A make of other
    // rows lays its own: its rows' slots lie where another's tasks did.
    Dsv41PfTasksLaid tasks = {};
};

struct Dsv41PfPassBench {
    // The launch's home chips and their streams' positions, one or one a home (dsv41_pf_launch_homes).
    std::vector<size_t> homes;
    std::vector<uint32_t> positions;
    uint32_t control, passes, hot;
    // The unit teams a chain chip (dsv41_pf_unit_teams); every team where it is not given.
    std::optional<uint32_t> unit_teams;
    // The rows a unit of the expert stage, which pick the launch's prefill image (dsv41_prefill_launch_units); the
    // 32-row unit's where they are not given.
    std::optional<uint32_t> unit_rows;
    // --heat: the aggregate table whose rows by layer and expert place a chain chip's copies past the home block's
    // (dsv41_pf_fit_layer), every chain chip then one with no bucket; without it a chain chip is laid as one that
    // holds a bucket, with the home block's copies alone.
    std::string heat;
    // --loaded: the launch runs on the prefill load the Galaxy holds and writes no weight; without it the bench lays
    // its synthetic ones.
    std::optional<Dsv41PfOnLoad> load = std::nullopt;
    // --steps: the launch walks that many steps of its rows with no host between two (a looped launch on the chains,
    // Dsv41PfLaunchSteps); 1, the launch of one step and no loop.
    uint32_t steps = 1u;
    // --dot-members: the members each chain chip holds out of its plan as dot members (dsv41_plan_dots).
    uint32_t dot_members = 0;
    // --fronts 2, of a launch of one slot: the pipelined front (dsv41_bench_fronts), a chain's front roles in every
    // slot.
    bool fronts = false;
    // --last-rows, on the synthetic sources: the launch's last step's rows (a part step, dsv41_pf_last_rows); a
    // step's where it is not given. On a load they are the prompt's.
    std::optional<uint32_t> last_rows = std::nullopt;
    // --group: the steps of a walk's rows that a step of the launch takes layer by layer (Dsv41PfLaunchSteps); 1, a
    // step as it is.
    uint32_t group = 1u;
    // --q-pace: the pace of the chains' q sends' hold, ns a row (TtDsv41PfChainLine q_pace); no hold where it is not
    // given (dsv41_pf_require_q_pace).
    std::optional<uint32_t> q_pace_ns = std::nullopt;
    // --under 1, of a group of two: the units under W + N (TT_DSV41_PF_GROUP_UNDER). A chain chip's unit teams are
    // then dsv41_pf_under_teams and its repackers lie on the others.
    bool under = false;
    // --pairs 1, of a group of two or four without --under: a deal a pair (TT_DSV41_PF_GROUP_PAIRS), a held expert's
    // units filled across two cohorts' rows of a layer, a group of four's half's. A group of four is always dealt so.
    bool pairs = false;
    // A maker's launch on a load (Dsv41PfMake): its lists are the positions' and the rule's (dsv41_pf_pass_listed),
    // and the state it leaves is the maker's.
    Dsv41PfMake *make = nullptr;
    // --state-in: the launch begins at the position a laid state ends at (dsv41_pf_require_state), the state's rings
    // and entries below it and its rows' selections past the select-all rule the host's (dsv41_pf_state_lay,
    // dsv41_pf_lay_selections): bench inputs.
    std::optional<Dsv41UserState> state = std::nullopt;
    // --launches: the line's launches with no control, each one compared (a line of many is a soak of the launch
    // with its stop report); a control's launches are its own.
    uint32_t launches = 3u;
    // --stand 1: a launch behind the line's first takes each tile to hold the image the launch before it loaded
    // (Ep32ImagesStand), as a served decode launch's begin does; every launch loads its images whole without it.
    // A maker's launch is its line's only one: the server sets this for a make behind one that ended right.
    bool stand = false;
    // --entries dram: the launch's members read their selections' entries from the stream's main KV pages in DRAM,
    // each source's by the page of its lay, and no cache tile holds an entry: a launch from a laid state, whose
    // rows each select TT_DSV41_PF_ROW_KEYS entries of every source. The cache tiles' L1 without it.
    bool entries_dram = false;
    // --scan device, of a launch from a laid state: its rows' selections are the launch's own scans'
    // (dsv41_pf_plan_scans), a scanning chip a source, each over the state's index keys host-laid on it and the
    // launch's own. Without it every set's are host-laid (dsv41_pf_lay_selections).
    bool scan_device = false;
    // A maker's turn behind a launch of this form from the state before it, in one open of the Galaxy: `state` is
    // the host's copy of what that launch left on the chips, and nothing of it is laid: the sources' entries in the
    // home's main KV pages, each layer's ring as written back, and each scanning chip's index K as its holder left
    // it.
    bool state_left = false;
    // A server's: every chip's home collects, which no prompt changes, made by its first make and taken by those
    // after it; a line makes its own.
    std::vector<std::vector<TtDsv41HubHomes>> *collects = nullptr;
    // --pause-ms, of a walk on the 32-row image: its chains wait at the top of each step past the first (a free
    // launch's hold), where the host finds every chain worker, idles that long, lays the step's tokens in the chains'
    // tables (the launch's lay holds its first step's alone) and writes the go to the next hold. No host between two
    // steps without it.
    std::optional<uint32_t> pause_ms = std::nullopt;
    // A server's standing launch: the make is its next steps, or its first where none stands (Dsv41PfStanding).
    Dsv41PfStanding *standing = nullptr;
    // A load's prompt with images: by position, the row ([TT_DSV41_DIM] BF16) of an id that is an image word
    // (dsv41_image_wire.h) and null of any other. None: the prompt's ids are the vocabulary's.
    const std::vector<const uint16_t *> *image_rows = nullptr;
};

// --picks: the picks file whose step 0 routes a launch's FFN layers on the synthetic
// weights (dsv41_pf_file_picks); empty for none. A bench input: its device producer is the routers' routes on
// weights that route so. Set by dsv41_prefill_pass_picks before the bench runs.
static std::string dsv41_pf_picks_path;
// Whether a launch's FFN half goes by host-laid picks: --hot's rule or --picks' file.
static bool dsv41_pf_host_picks(const Dsv41PfPassBench &bench) {
    return bench.hot != 0u || !dsv41_pf_picks_path.empty();
}

// The cast's wait's control: 68 withholds one chain chip's one caster's first cast request of a launch
// by a host-laid word (TtDsv41PfCastWaits), its half's go's packet in the line's first launch and a strip's read in
// its second, so the caster's wait runs out and the request goes as a resend. Each launch must match and its chains
// count that one resend.
constexpr bool dsv41_pf_cast_control(uint32_t control) {
    return control == 68u;
}

// Throws unless a launch's pace of its q sends' hold, `ns` a row, is one the bench lays: named on every line of a
// load (0: no hold), at most TT_DSV41_PF_Q_PACE_MAX_NS, and none with a control (not run) but the cast's wait's,
// whose launches are a load's own.
static void dsv41_pf_require_q_pace(std::optional<uint32_t> ns, bool load, uint32_t control) {
    if (load && !ns) {
        throw std::runtime_error("prefill pass: a launch on a load names the pace of its chains' q sends' hold "
                                 "(--q-pace NS, ns a row; 0: no hold)");
    }
    if (ns.value_or(0u) > TT_DSV41_PF_Q_PACE_MAX_NS) {
        throw std::runtime_error("prefill pass: a pace of " + std::to_string(*ns) +
                                 " ns a row for the q sends' hold, "
                                 "over " +
                                 std::to_string(TT_DSV41_PF_Q_PACE_MAX_NS) +
                                 ": a pace slower than the home chip's dealer (0.94 to 0.99 us a row measured) "
                                 "leaves it short of rows");
    }
    if (ns.value_or(0u) != 0u && control != 0u && !dsv41_pf_cast_control(control)) {
        throw std::runtime_error("prefill pass: a pace of the q sends' hold with control " + std::to_string(control) +
                                 ": no control but 68 has run with a hold");
    }
}

// A pace of `ns` a row in cycles a row of a chip whose clock runs at `mhz` (TtDsv41PfChainLine q_pace): a hold's
// cycles are counted at 2 cycles a ns at most (dsv41_pf_q_hold's bound).
static uint32_t dsv41_pf_q_pace_cycles(uint32_t ns, double mhz) {
    const uint32_t cycles = uint32_t(std::lround(double(ns) * mhz / 1000.0));
    if (cycles > 2u * ns || (ns != 0u && cycles == 0u)) {
        throw std::runtime_error("prefill pass: a pace of " + std::to_string(ns) + " ns a row is " +
                                 std::to_string(cycles) + " cycles a row at " + std::to_string(mhz) +
                                 " MHz: not a clock the q sends' hold counts by");
    }
    return cycles;
}

// Control 4's lead of a flag over its piece's writes. Measured, 10 launches each: with no lead but the order
// (the flag at the take, the writes next) no launch names a row, a member's read of a slot coming over the writes'
// way behind its last flag; 1 us names one or two rows in 6 launches of 10, 3 us most rows in every launch.
constexpr double dsv41_pf_flag_first_us = 3.0;

// The launches of `passes` passes under the step bench's settings, set before the device is opened: each launch's
// pass 0 the step's start, without the Engram lookups (as a start on a load's slots) unless the launch makes its
// adds' park itself (dsv41_pf_lookups), every pass's attention a window
// layer (the schedule's first index layer is past the launch; on a load the model's schedule takes its place,
// dsv41_prefill_loaded_sources), on the synthetic sources and their tables. The sites' sets are a set a layer slot,
// as a load holds them (the synthetic set at each, dsv41_write_sites): an owner then dispatches a pass by its own
// layer slot's places (TtDsv41OwnerJob hc_stride).
static void dsv41_prefill_pass_settings(uint32_t passes) {
    dsv41_bench_step_ends = TT_DSV41_STEP_START | (dsv41_pf_lookups ? TT_DSV41_STEP_ENGRAM : 0u);
    dsv41_bench_layers = std::max(dsv41_bench_layers, passes);
    dsv41_bench_schedule(passes, 1u, 1u);
}
// The launches' sources as the bench's proxies read them: the first layer's slot, the sites a set a layer slot, the
// tables' and the compressors' rows.
static void dsv41_prefill_pass_reads(const Dsv41Sources &sources) {
    dsv41_bench_slot = sources.slot;
    dsv41_bench_slot_sites = true;
    dsv41_step_tables = sources.tables;
    dsv41_step_compress = sources.compress;
}
// The model's schedule over the synthetic sources (the pass bench's --model-schedule 1): index layers 2, 8, 14 and 20
// its sources, the last the candidate.
static void dsv41_prefill_model_schedule() {
    constexpr uint32_t first = 2u, every = 6u, sources = 4u;
    dsv41_bench_schedule(first, every, sources);
}
// A group's step is its `group` cohorts' passes in turn on the chains, `passes` layers each: the bench's layers are the
// step's passes, and the schedule's words go by layer (dsv41_pass_layer), so its first index layer is past the
// cohorts' layers.
Dsv41Sources dsv41_prefill_pass_sources(uint32_t passes, uint32_t group, bool model_schedule) {
    dsv41_prefill_pass_settings(passes * group);
    dsv41_bench_schedule(passes, 1u, 1u);
    if (model_schedule) {
        dsv41_prefill_model_schedule();
    }
    Dsv41Sources sources = dsv41_synthetic_sources();
    sources.sites = std::vector<Dsv41SiteSets>(dsv41_bench_layers, dsv41_synthetic_sites());
    dsv41_prefill_pass_reads(sources);
    return sources;
}
// A step's runs under the launch's schedule, of `passes` layers a cohort of its `group` (a step's run r is its
// chains' pass r, layer r / group: dsv41_pf_group_layer): those before the first index layer (TtDsv41PfRunJob
// window_runs), and those whose compressors run (TtDsv41PfDealJob source_runs, a step's first 64 runs).
static uint32_t dsv41_pf_window_runs(uint32_t passes, uint32_t group) {
    uint32_t layers = 0;
    while (layers < passes && dsv41_bench_window(layers)) {
        ++layers;
    }
    return layers * group;
}
static std::array<uint32_t, 2> dsv41_pf_source_runs(uint32_t passes, uint32_t group) {
    static_assert(TT_DSV41_PF_PLACED_SLOTS <= TT_DSV41_SCHEDULE_LAYERS, "a launch's passes are layers of a schedule");
    std::array<uint32_t, 2> runs{};
    for (uint32_t r = 0; r < passes * group; ++r) {
        if (!dsv41_bench_compresses(dsv41_pf_group_layer(group, r))) {
            continue;
        }
        if (r >= 64u) {
            throw std::runtime_error("prefill pass: run " + std::to_string(r) + " of a step of " +
                                     std::to_string(passes * group) +
                                     " runs is a source layer's: the dealer's source runs are a step's first 64");
        }
        runs[r / 32u] |= 1u << r % 32u;
    }
    return runs;
}

// A source run of a launch on its home chip: a step's run whose entries its chains make, its source of
// the schedule and that source's ratio, and where the chip's landers write what the jobs make
// (TtDsv41PfHubSource): the stream's state ring in DRAM (decode's first stream's place of the source's rings), the
// cache's first entry's place of the members' lay (dsv41_pf_source_cache), the stream's first main KV page (the main
// KV pool's page of the source's number; an entry's page is dsv41_pf_entry_page of it) and the
// source's keys' range (dsv41_pf_keys_dram), the ring and the keys on channel dsv41_pf_source_channel.
struct Dsv41PfSourceLay {
    uint32_t run, source, ratio;
    uint32_t ring_dram, cache_first, page, keys_dram;
    // False: the members read the source's entries from its main KV pages and no cache tile holds one (--entries
    // dram), and cache_first is no place of it.
    bool cached = true;
};
constexpr uint32_t dsv41_pf_source_channel = 0u;
// A home chip's sources' keys' ranges in DRAM, a source's after another's: past decode's compress jobs' blocks in
// the compressors' region.
constexpr uint32_t dsv41_pf_keys_dram_addr =
    dsv41_compress_extras_dram_addr +
    TT_DSV41_SCAN_SETS * TT_DSV41_MAX_CHIP_USERS * dsv41_compress_extras_bytes(TT_DSV41_MAX_USER_ROWS);
constexpr uint32_t dsv41_pf_keys_dram(uint32_t source) {
    return dsv41_pf_keys_dram_addr + source * TT_DSV41_PF_KEYS_RANGE_BYTES;
}
// A source's state ring and main KV page on a home chip.
constexpr uint32_t dsv41_pf_source_ring_dram(uint32_t source) {
    return dsv41_compress_rings_dram_addr + source * TT_DSV41_MAX_CHIP_USERS * dsv41_compress_ring_bytes;
}
constexpr uint32_t dsv41_pf_source_page(uint32_t source) {
    return dsv41_kv_dram_addr + source * TT_DSV41_KV_STRIPE_BYTES;
}
static_assert(TT_DSV41_PF_ROW_KEYS <= TT_DSV41_KV_PAGE_ENTRIES && TT_DSV41_PF_SOURCE_LAYS <= TT_DSV41_SCAN_SETS &&
                  TT_DSV41_PF_SOURCE_LAYS <= dsv41_kv_pool_pages && dsv41_pf_keys_dram_addr % 64u == 0u &&
                  TT_DSV41_PF_KEYS_BYTES % 16u == 0u &&
                  dsv41_pf_keys_dram(TT_DSV41_PF_SOURCE_LAYS) <=
                      dsv41_dram_region(dsv41_dram_region_compress_rings).end,
              "a home chip's sources' lays: a page and a ring each where decode has them, the keys' ranges inside the "
              "compressors' region, a job's keys at any 16 B of DRAM");
// The stride of a launch's sources' caches on its home chip (TtDsv41PfRunJob cache_stride) for a stream that ends at
// `positions` positions: the whole caches' starts that hold a ratio-2 source's entries, one of a launch under the
// select-all rule. Throws where the lay's rest does not hold the last source's, at ratio 1.
static uint32_t dsv41_pf_cache_stride(uint32_t positions) {
    constexpr uint32_t start = TT_DSV41_PF_START_ENTRIES, before = TT_DSV41_PF_SOURCE_LAYS - 1u;
    const uint32_t stride = std::max(1u, (positions / 2u + start - 1u) / start) * start;
    if (uint64_t(before) * stride + positions > TT_DSV41_PF_CACHE_ENTRIES) {
        throw std::runtime_error(
            "prefill pass: a stream of " + std::to_string(positions) + " positions: its sources' entries pass the " +
            std::to_string(TT_DSV41_PF_CACHE_ENTRIES) + " a home chip's cache tiles hold (" + std::to_string(before) +
            " sources of " + std::to_string(stride) + " and the last's " + std::to_string(positions) + ")");
    }
    return stride;
}
// The lay of a launch's run `run`, whose compressors run under the bench's schedule, its sources' caches `stride`
// apart.
static Dsv41PfSourceLay dsv41_pf_run_source_lay(uint32_t run, uint32_t stride) {
    const uint32_t source = dsv41_bench_source(run);
    if (source >= TT_DSV41_PF_SOURCE_LAYS) {
        throw std::runtime_error("prefill pass: pass " + std::to_string(run) + " is the schedule's source " +
                                 std::to_string(source) + ", and a home chip holds the lays of " +
                                 std::to_string(TT_DSV41_PF_SOURCE_LAYS) + " sources");
    }
    return {run,
            source,
            dsv41_source_ratio(source),
            dsv41_pf_source_ring_dram(source),
            dsv41_pf_source_cache(0u, stride, source),
            dsv41_pf_source_page(source),
            dsv41_pf_keys_dram(source)};
}
// Whether a launch of `passes` passes under the bench's schedule has a source run: a run past the window layers.
static bool dsv41_pf_sourced(uint32_t passes) {
    return dsv41_pf_window_runs(passes, 1u) != passes;
}
// The first source run of a launch of `passes` passes under the bench's schedule, its first run past the window
// layers; none where every pass is a window layer.
static std::optional<Dsv41PfSourceLay> dsv41_pf_source_lay(uint32_t passes, uint32_t stride) {
    if (!dsv41_pf_sourced(passes)) {
        return std::nullopt;
    }
    return dsv41_pf_run_source_lay(dsv41_pf_window_runs(passes, 1u), stride);
}
// Every source run of that launch, in order: its runs whose compressors run.
// The words of a home chip's members' gathers' table where they read `lays`' entries from DRAM: each source's first
// main KV page at its source's word (the firmware's pf_run_page). Empty where the lays are the cache's.
static std::vector<uint32_t> dsv41_pf_source_pages(const std::vector<Dsv41PfSourceLay> &lays) {
    std::vector<uint32_t> pages;
    for (const Dsv41PfSourceLay &lay : lays) {
        if (lay.cached) {
            continue;
        }
        pages.resize(TT_DSV41_PF_SOURCE_LAYS);
        pages[lay.source] = lay.page;
    }
    return pages;
}
static std::vector<Dsv41PfSourceLay> dsv41_pf_source_lays(uint32_t passes, uint32_t stride, bool cached) {
    std::vector<Dsv41PfSourceLay> lays;
    for (uint32_t run = 0; run < passes; ++run) {
        if (dsv41_bench_compresses(run)) {
            lays.push_back(dsv41_pf_run_source_lay(run, stride));
            lays.back().cached = cached;
        }
    }
    return lays;
}

// The source layer's controls, each a launch with a source run bent by host-laid words alone, on one
// chain chip's one chip user: 61 leaves that user's compress step out of its scanner's descriptor, so its job's
// entries are never made; 63 lays, at the job's first entry in its block, the RoPE row of a position
// dsv41_pf_bent_rope_positions on.
// The part step's own controls: 64, 65 and 66, each of a one-step launch whose step is part.
constexpr bool dsv41_pf_part_control(uint32_t control) {
    return control >= 64u && control <= 66u;
}
constexpr bool dsv41_pf_source_control(uint32_t control) {
    return control == 61u || control == 63u;
}
constexpr uint32_t dsv41_pf_bent_rope_positions = 4096u;
struct Dsv41PfCompressBend {
    uint32_t control = 0u;
    size_t chip = 0u;
    uint32_t user = 0u;
};

// A home chip's hubs' table of launch `nonce` from `position` (TtDsv41PfHubEntries): the launch's schedule words and
// the chip's cache tiles, its members in the plan's order, and the lay of each of the launch's source runs, `lays`. A
// launch with no source run names no source's lay, and a lander refuses every entries piece.
static TtDsv41PfHubEntries dsv41_pf_hub_entries(const Dsv41Step &step, size_t home, uint32_t nonce, uint32_t position,
                                                const std::vector<Dsv41PfSourceLay> &lays) {
    const std::vector<Dsv41Member> &members = step.chips[home].plan.members;
    if (members.size() != TT_DSV41_PF_CACHE_TILES) {
        throw std::runtime_error("prefill home: chip " + std::to_string(home) + "'s " + std::to_string(members.size()) +
                                 " members are not the cache's " + std::to_string(TT_DSV41_PF_CACHE_TILES) + " tiles");
    }
    TtDsv41PfHubEntries table{};
    table.nonce = nonce;
    table.position = position;
    table.index_layers[0] = uint32_t(dsv41_index_layers);
    table.index_layers[1] = uint32_t(dsv41_index_layers >> 32);
    table.candidate_layer = uint8_t(dsv41_candidate_layer);
    std::transform(members.begin(), members.end(), table.tiles, [](const Dsv41Member &m) { return m.coord; });
    table.ring_channel = uint8_t(dsv41_pf_source_channel);
    for (const Dsv41PfSourceLay &lay : lays) {
        table.source[lay.source] = {lay.cache_first, lay.ring_dram, lay.keys_dram, lay.page};
        table.sources = std::max(table.sources, uint8_t(lay.source + 1u));
        table.uncached = lay.cached ? 0u : 1u;
    }
    return table;
}

// A chain chip's scanners' descriptors and compress jobs' blocks of a launch's source run, where
// decode's step lays them (dsv41_step_compress_setup): every scanner's descriptor of the source's scan set idle, and
// chip user u's compressor scanner's (dsv41_compress_scanner) with its job: its block at the user's place of the
// compressors' region on the scanner's channel, the pass's weights and wk from the chip's rows, its rows' position
// `positions`' (the chain's block's users', dsv41_pf_chain_positions) and its entries' RoPE rows, with no page table
// and no index chunk: its entries, keys and state leave for the home chip (pf_entries_out). Its dealt count, the
// bound a looped launch's step holds the entries its rows complete to (TT_DSV41_LOOP_DEALT), is the stream's
// positions' (dsv41_pf_scan_index_positions): a chain holds no index group of its stream, and a standing launch's
// makes run from any position of one. Its state ring is the chip's own, the user's place of decode's.
// `load`: the chip holds its part of a prefill load, and each write, the host's and the job's, lies in a launch's
// ranges. `bend`: a source layer's control's on its chip's user (dsv41_pf_source_control), or none.
static void dsv41_pf_lay_compress(TtSimApi &api, const Dsv41Step &step, size_t chip, uint32_t users,
                                  const Dsv41PfSourceLay &lay, const std::vector<uint32_t> &positions, bool load,
                                  const Dsv41PfCompressBend &bend) {
    const Dsv41MoePlan &plan = step.chips[chip].plan;
    const Dsv41Shape shape = dsv41_shape(users);
    const std::vector<Dsv41SharedRole> roles = dsv41_shared_roles(plan, users);
    const std::vector<uint32_t> scanners = dsv41_scanners(roles);
    const uint32_t place = step.places[chip] % TT_DSV41_BLOCK_CHIPS, rows = shape.user_rows,
                   extras_bytes = dsv41_compress_extras_bytes(rows);
    const auto write = [&](uint32_t coord, uint32_t addr, const std::vector<uint8_t> &bytes) {
        if (load) {
            dsv41_pf_require_launch_write(chip, false, addr, bytes.size());
        }
        write_tile_bytes(api, chip, coord, addr, bytes.data(), bytes.size());
    };
    std::vector<std::vector<uint8_t>> descriptors(scanners.size(), std::vector<uint8_t>(TT_DSV41_STEP_SCAN_BYTES));
    for (uint32_t u = 0; u * rows < users; ++u) {
        const uint32_t k = dsv41_compress_scanner(plan, roles, scanners, u),
                       coord = plan.members[scanners[k]].reader.endpoint.coord,
                       at = lay.source * TT_DSV41_MAX_CHIP_USERS + u;
        const bool bent = bend.control != 0u && chip == bend.chip && u == bend.user;
        TtDsv41CompressJob job = dsv41_step_compress_areas(rows);
        const uint32_t rope_at = job.rope_addr - TT_DSV41_COMPRESS_JOB_ADDR;
        job.kind = TT_EP32_KIND_DSV41_COMPRESS;
        job.passes = 1u;
        job.ratio = lay.ratio;
        job.position = positions.at(dsv41_chip_block_row(shape, place, u * rows) / rows);
        job.state_coord = coord;
        job.state_dram = dsv41_compress_rings_dram_addr + at * dsv41_compress_ring_bytes;
        job.table_addr = 0u;
        for (uint32_t ch = 0; ch < bh_dram_channels; ++ch) {
            job.kv_coord[ch] = dram_endpoint(ch, 0u).coord;
        }
        job.wk_coord = coord;
        job.wk_dram = uint32_t(dsv41_dram_compress_wk_addr(0u));
        const TtDsv41CompressStep compress{dsv41_compress_extras_dram_addr + at * extras_bytes,
                                           uint32_t(dsv41_dram_compress_norms_addr(0u)),
                                           0u,
                                           dsv41_compress_wk_bytes,
                                           u,
                                           {0u, 0u},
                                           0u,
                                           dsv41_pf_scan_index_positions,
                                           0u,
                                           0u};
        if (!bent || bend.control != 61u) {
            std::memcpy(&descriptors[k][offsetof(TtDsv41StepScan, compress)], &compress, sizeof(compress));
        }
        std::vector<uint8_t> extras(extras_bytes);
        std::memcpy(extras.data(), &job, sizeof(job));
        std::vector<float> rope = dsv41_compress_rope(rows, job.ratio, job.position);
        // The job's first entry rotates at the job's first position (dsv41_entry_rope_position).
        if (bent && bend.control == 63u) {
            ::dsv41_rope_row(dsv41_rope_yarn, job.position + dsv41_pf_bent_rope_positions, rope.data());
        }
        std::memcpy(&extras[rope_at], rope.data(), rope.size() * 4u);
        write(coord, compress.extras, extras);
        if (load) {
            dsv41_pf_require_launch_write(chip, false, job.state_dram, dsv41_compress_ring_bytes);
        }
    }
    for (uint32_t k = 0; k < scanners.size(); ++k) {
        write(plan.members[scanners[k]].reader.endpoint.coord,
              TT_DSV41_SCANS_DRAM_ADDR + (lay.source * uint32_t(scanners.size()) + k) * TT_DSV41_STEP_SCAN_BYTES,
              descriptors[k]);
    }
}

// The YaRN RoPE table's rows of `rows` positions from `position` on a home chip that holds no load, on every channel,
// where a load lays the table whole (a bench input: its producer a load's tables): a run past the window layers
// reads a row's lines there (TtDsv41PfRunJob rope_yarn).
static void dsv41_pf_lay_yarn_rope(TtSimApi &api, size_t chip, uint32_t position, uint32_t rows) {
    std::vector<float> table(size_t(TT_DSV41_SHARED_TILES) * rows * 16u);
    for (uint32_t r = 0; r < rows; ++r) {
        dsv41_rope_table_row(table.data(), rows, r, dsv41_rope_yarn, position + r);
    }
    for (uint32_t i = 0; i < TT_DSV41_SHARED_TILES * bh_dram_channels; ++i) {
        const uint32_t tile = i / bh_dram_channels;
        write_tile_bytes(api, chip, dram_endpoint(i % bh_dram_channels, 0u).coord,
                         dsv41_rope_dram_addr + tile * TT_DSV41_ROPE_TILE_BYTES + position * 64u,
                         &table[size_t(tile) * rows * 16u], rows * 64u);
    }
}

// The stream's state ring on a home chip before a launch's source run: zero, the host's lay (a launch from the
// stream's first position; a job of whole pairs reads no state of it).
static std::vector<float> dsv41_pf_ring_before() {
    return std::vector<float>(TT_DSV41_COMPRESS_STATE_SLOTS * TT_DSV41_COMPRESS_STATE_BYTES / 4u);
}

// What a launch's source run finds on its home chip: the stream's state ring before the run, zero where
// the run's entries go in the cache tiles and in the main KV (an entry read before it is made is then not the
// proxy's; the launch's are the stream's from `first` on), no key in the source's keys' range, and on the dealer no
// key and no job's flag.
static void dsv41_pf_lay_unmade(TtSimApi &api, const Dsv41Step &step, size_t home, const Dsv41PfSourceLay &lay,
                                const Dsv41PfMade &made, uint32_t first, uint32_t rows) {
    const std::vector<Dsv41Member> &members = step.chips[home].plan.members;
    const uint32_t dealer = step.chips[home].owners[TT_DSV41_DEALER], jobs = rows / TT_DSV41_PF_JOB_ROWS;
    const std::vector<float> ring = dsv41_pf_ring_before();
    const uint32_t channel = dram_endpoint(dsv41_pf_source_channel, 0u).coord;
    write_tile_bytes(api, home, channel, lay.ring_dram, ring.data(), ring.size() * 4u);
    const std::vector<uint8_t> none(TT_DSV41_PF_KEYS_RANGE_BYTES);
    write_tile_bytes(api, home, channel, lay.keys_dram, none.data(), none.size());
    for (uint32_t e = first; lay.cached && e < made.end(); ++e) {
        const uint32_t place = dsv41_pf_cache_place(lay.cache_first, e),
                       tile = members[dsv41_pf_cache_tile(place)].coord;
        const TtDsv41PfCached cached = dsv41_pf_cached(place);
        write_tile_bytes(api, home, tile, cached.exps, none.data(), TT_DSV41_ATTN_CHUNKS);
        write_tile_bytes(api, home, tile, cached.datums, none.data(), TT_DSV41_PF_ENTRY_DATUM_BYTES);
    }
    for (uint32_t e = first; e < made.end(); ++e) {
        dsv41_write_kv_entry(api, home, dsv41_pf_entry_page(lay.page, e), e, {});
    }
    write_tile_bytes(api, home, dealer, TT_DSV41_PF_KEYS_ADDR, none.data(), jobs * TT_DSV41_PF_KEYS_BYTES);
    write_tile_bytes(api, home, dealer, TT_DSV41_PF_DEAL_JOBS_ADDR, none.data(), jobs * sizeof(TtDsv41PfJobFlag));
}

// The jobs of `jobs` whose packed keys `got` (TT_DSV41_PF_KEYS_BYTES a job) are not the proxy's of the run's made
// `made`: a job's new entries' exponents and datums.
static std::vector<uint32_t> dsv41_pf_keys_differ(const std::vector<uint8_t> &got, const Dsv41PfMade &made) {
    constexpr uint32_t index = TT_DSV41_INDEX_CHUNKS, key_datums = index * TT_DSV41_INDEX_KEY_DATUMS,
                       keys_datums = TT_DSV41_PF_JOB_ROWS * index;
    const uint32_t jobs = uint32_t(made.keys.size());
    std::vector<uint32_t> differ;
    for (uint32_t j = 0; j < jobs; ++j) {
        const uint32_t count =
            (j + 1u < jobs ? made.job_first[j + 1u] : uint32_t(made.entries.size())) - made.job_first[j];
        const uint8_t *keys = &got[j * TT_DSV41_PF_KEYS_BYTES], *want = made.keys[j].data();
        if (std::memcmp(keys, want, count * index) != 0 ||
            std::memcmp(keys + keys_datums, want + keys_datums, count * key_datums) != 0) {
            differ.push_back(j);
        }
    }
    return differ;
}

// What a launch's source run left on its home chip that is not the proxy's: of the run's entries (in order) those in
// the cache tiles and those in the stream's main KV, the jobs whose keys on the dealer's tile are not theirs (with
// `dealer`: the launch's last source run's, which no later one wrote over), the stream's state ring, and the jobs
// whose keys in the source's keys' range are not theirs (the launch's jobs from the run's first; the launch begins at
// `position`).
struct Dsv41PfMadeDiffers {
    std::vector<uint32_t> cache = {}, kv = {}, keys = {};
    bool ring = false;
    std::vector<uint32_t> stored = {};
    bool operator==(const Dsv41PfMadeDiffers &) const = default;
};
static Dsv41PfMadeDiffers dsv41_pf_made_differs(TtSimApi &api, const Dsv41Step &step, size_t home,
                                                const Dsv41PfSourceLay &lay, const Dsv41PfMade &made, bool dealer,
                                                uint32_t position) {
    constexpr uint32_t exps = TT_DSV41_ATTN_CHUNKS, datums = TT_DSV41_PF_ENTRY_DATUM_BYTES;
    const std::vector<Dsv41Member> &members = step.chips[home].plan.members;
    const uint32_t jobs = uint32_t(made.keys.size()), channel = dram_endpoint(dsv41_pf_source_channel, 0u).coord;
    Dsv41PfMadeDiffers d;
    for (uint32_t i = 0; lay.cached && i < made.entries.size(); ++i) {
        const uint32_t place = dsv41_pf_cache_place(lay.cache_first, made.first + i),
                       tile = members[dsv41_pf_cache_tile(place)].coord;
        const TtDsv41PfCached cached = dsv41_pf_cached(place);
        std::vector<uint8_t> got(made.entries[i].size());
        read_tile_bytes(api, home, tile, cached.exps, got.data(), exps);
        read_tile_bytes(api, home, tile, cached.datums, got.data() + exps, datums);
        if (got != made.entries[i]) {
            d.cache.push_back(i);
        }
    }
    for (uint32_t i = 0; i < made.entries.size(); ++i) {
        const uint32_t e = made.first + i;
        if (dsv41_pf_kv_entry(api, home, dsv41_pf_entry_page(lay.page, e), e) != made.entries[i]) {
            d.kv.push_back(i);
        }
    }
    std::vector<uint8_t> keys(jobs * TT_DSV41_PF_KEYS_BYTES);
    if (dealer) {
        read_tile_bytes(api, home, step.chips[home].owners[TT_DSV41_DEALER], TT_DSV41_PF_KEYS_ADDR, keys.data(),
                        keys.size());
        d.keys = dsv41_pf_keys_differ(keys, made);
    }
    // The run's first job's place among the launch's: its first new entry's.
    const uint32_t first_job =
        jobs ? ((made.first + made.job_first[0]) * lay.ratio - position) / TT_DSV41_PF_JOB_ROWS : 0u;
    if (first_job + jobs > TT_DSV41_PF_KEYS_JOBS) {
        throw std::runtime_error("prefill pass: a source run's jobs " + std::to_string(first_job) + " to " +
                                 std::to_string(first_job + jobs) + " of the launch lie past its keys' range of " +
                                 std::to_string(TT_DSV41_PF_KEYS_JOBS) + " jobs");
    }
    read_tile_bytes(api, home, channel, lay.keys_dram + first_job * TT_DSV41_PF_KEYS_BYTES, keys.data(), keys.size());
    d.stored = dsv41_pf_keys_differ(keys, made);
    std::vector<uint8_t> ring(made.ring_after.size());
    read_tile_bytes(api, home, channel, lay.ring_dram, ring.data(), ring.size());
    d.ring = ring != made.ring_after;
    return d;
}

// A window ring in the staging lay (dsv41_pf_ring_entry: a home chip's, as its window member's staging and the
// chip's DRAM hold it) as a user's state holds a ring (Dsv41UserState; dsv41_state_window): decode's lay, a unit's
// section, of a user of `positions` positions its last TT_DSV41_WINDOW's entries, each in its position's slot. The
// staging's older slots (it keeps TT_DSV41_WINDOW_SLOTS positions) are left out.
static std::vector<uint8_t> dsv41_pf_ring_decode_lay(const std::vector<uint8_t> &staged, uint32_t positions) {
    if (staged.size() != TT_DSV41_PF_STAGED_BYTES) {
        throw std::runtime_error("prefill state: a ring of " + std::to_string(staged.size()) +
                                 " B is not a staging's " + std::to_string(TT_DSV41_PF_STAGED_BYTES));
    }
    std::vector<uint8_t> window(TT_DSV41_WINDOW_BYTES);
    for (uint32_t p = positions > TT_DSV41_WINDOW ? positions - TT_DSV41_WINDOW : 0u; p < positions; ++p) {
        const TtDsv41PfStaged from = dsv41_pf_ring_entry(p);
        const uint32_t slot = p % TT_DSV41_WINDOW_SLOTS;
        for (uint32_t c = 0; c < TT_DSV41_ATTN_CHUNKS; ++c) {
            window[dsv41_window_exp_at(c, slot)] = staged[from.exps + c];
            std::copy_n(&staged[from.datums + c * 16u], 16u, &window[dsv41_window_datums_at(c, slot)]);
        }
    }
    return window;
}

// A compressor's state ring as a user's state holds one (Dsv41UserState): `ring`'s pending pair's state alone, in
// its position's slot, where a user of `positions` positions at `ratio` holds one; zero else. A home chip's ring
// holds the run's other landed states beside it, which nothing reads.
constexpr bool dsv41_pf_ring_pends(uint32_t positions, uint32_t ratio) {
    return ratio == 2u && positions % 2u == 1u;
}
static std::vector<float> dsv41_pf_ring_pending(const std::vector<float> &ring, uint32_t positions, uint32_t ratio) {
    constexpr size_t state = TT_DSV41_COMPRESS_STATE_BYTES / 4u;
    std::vector<float> pending(TT_DSV41_COMPRESS_STATE_SLOTS * state);
    if (dsv41_pf_ring_pends(positions, ratio)) {
        const ptrdiff_t at = ptrdiff_t(dsv41_state_slot(positions - 1u) * state);
        std::copy_n(ring.begin() + at, state, pending.begin() + at);
    }
    return pending;
}

// A job's entry `k`'s index key of its packed keys `block` (TT_DSV41_PF_KEYS_BYTES: the job's entries' exponents,
// then their datums), as a user's state holds a key (dsv41_state_key_bytes: its chunks' exponents, then their datums).
static std::vector<uint8_t> dsv41_pf_state_key(const uint8_t *block, uint32_t k) {
    constexpr uint32_t index = TT_DSV41_INDEX_CHUNKS, key_datums = index * TT_DSV41_INDEX_KEY_DATUMS;
    static_assert(index + key_datums == dsv41_state_key_bytes);
    std::vector<uint8_t> key(block + k * index, block + (k + 1u) * index);
    const uint8_t *datums = block + TT_DSV41_PF_JOB_ROWS * index + k * key_datums;
    key.insert(key.end(), datums, datums + key_datums);
    return key;
}

// `bytes` at `addr` of chip `chip`'s DRAM endpoint at `coord`, through its channel's own window (read_dram_bytes),
// which threads read at once: read_tile_bytes takes them through the chip's one scratch window, a round trip a 32
// bytes.
static void dsv41_pf_read_dram(TtSimApi &api, size_t chip, uint32_t coord, uint64_t addr, void *data, size_t bytes) {
    const std::optional<uint32_t> channel = dram_channel_at(coord);
    if (!channel) {
        throw std::runtime_error(worker_name(chip, coord) + ": not a DRAM endpoint, whose channel's bytes are read");
    }
    read_dram_bytes(api, uint32_t(chip * bh_dram_channels + *channel), addr, (std::byte *)data, bytes);
}

// dsv41_pf_read_dram's bytes in pieces, each on a standing thread: a host read is 32 B a round trip, 30 MB/s a
// thread, so a read of tens of KB on one thread is a turn's wait.
constexpr size_t dsv41_pf_read_piece_bytes = 4096u;
static void dsv41_pf_read_dram_wide(TtSimApi &api, size_t chip, uint32_t coord, uint64_t addr, void *data,
                                    size_t bytes) {
    constexpr size_t piece = dsv41_pf_read_piece_bytes;
    dsv41_pf_parallel((bytes + piece - 1u) / piece, [&](size_t i) {
        const size_t at = i * piece;
        dsv41_pf_read_dram(api, chip, coord, addr + at, (uint8_t *)data + at, std::min(piece, bytes - at));
    });
}

// Run slot row `row`'s tasks of the home's `of` (a slot's row r the row slot rows + r): the members make a row's
// position, read its RoPE rows (rope_tiles) and fill its kv and scale: a task holds its row and its home alone.
static std::array<TtDsv41PfTask, TT_DSV41_ROW_UNITS> dsv41_pf_row_tasks(const Dsv41PfTasksLaid &of, uint32_t row) {
    std::array<TtDsv41PfTask, TT_DSV41_ROW_UNITS> tasks{};
    for (TtDsv41PfTask &task : tasks) {
        task.row = row;
        task.home = of.homes[row % of.homes.size()];
    }
    return tasks;
}

// Lays the home's tasks `of`, its slots' rows' side by side, unless the standing launch `standing` holds them from an
// earlier make of it (none: a launch that does not stand, which lays its own). None is held while they are written.
static void dsv41_pf_lay_tasks(TtSimApi &api, Dsv41PfStanding *standing, const Dsv41PfTasksLaid &of) {
    Dsv41PfTasksLaid none;
    Dsv41PfTasksLaid &held = standing != nullptr ? standing->tasks : none;
    if (held == of) {
        return;
    }
    held = {};
    dsv41_pf_parallel(of.slots * of.homes.size(), [&](size_t i) {
        const std::array<TtDsv41PfTask, TT_DSV41_ROW_UNITS> tasks = dsv41_pf_row_tasks(of, uint32_t(i));
        write_tile_bytes(api, of.chip, dram_endpoint(dsv41_pf_task_channel(uint32_t(i)), 0u).coord,
                         dsv41_pf_task_dram(uint32_t(i), 0u), tasks.data(), sizeof(tasks));
    });
    held = of;
}

// Throws unless the home's DRAM holds the tasks `of` byte for byte as the host laid them (none: nothing is read): a
// launch that wrote a task would leave the next make of the same rows, which lays none, another's.
static void dsv41_pf_require_tasks_stand(TtSimApi &api, const Dsv41PfTasksLaid &of) {
    const size_t rows = of.slots * of.homes.size();
    std::vector<uint8_t> differs(rows);
    dsv41_pf_parallel(rows, [&](size_t i) {
        const std::array<TtDsv41PfTask, TT_DSV41_ROW_UNITS> tasks = dsv41_pf_row_tasks(of, uint32_t(i));
        std::array<TtDsv41PfTask, TT_DSV41_ROW_UNITS> held;
        dsv41_pf_read_dram(api, of.chip, dram_endpoint(dsv41_pf_task_channel(uint32_t(i)), 0u).coord,
                           dsv41_pf_task_dram(uint32_t(i), 0u), held.data(), sizeof(held));
        differs[i] = std::memcmp(held.data(), tasks.data(), sizeof(tasks)) != 0;
    });
    const size_t changed = size_t(std::count(differs.begin(), differs.end(), uint8_t(1)));
    if (changed != 0u) {
        throw std::runtime_error(
            "prefill pass: a standing launch's home chip " + std::to_string(of.chip) + " holds " +
            std::to_string(changed) + " of its " + std::to_string(rows) +
            " rows' tasks not as the host laid them, the first row " +
            std::to_string(std::find(differs.begin(), differs.end(), uint8_t(1)) - differs.begin()) +
            ": a launch wrote the tasks' range, which a make of the same rows does not lay again");
    }
    if (rows != 0u) {
        std::printf("prefill pass: a standing launch's home chip %zu holds its %zu rows' tasks as the host laid them, "
                    "read back at the launch's end\n",
                    of.chip, rows);
    }
}

// The stream's entries from `first` up to `count` of the source whose first page is `page` (a page table's word) as
// its main KV holds them in DRAM, an entry after another: the chunks from `first`'s, each a read of its own (a
// turn's entries lie in a stripe or two, which one thread a stripe read for most of the read's time).
static std::vector<uint8_t> dsv41_pf_kv_entries(TtSimApi &api, size_t chip, uint32_t page, uint32_t first,
                                                uint32_t count) {
    constexpr uint32_t exps = TT_DSV41_ATTN_CHUNKS, datums = TT_DSV41_PF_ENTRY_DATUM_BYTES,
                       chunk_entries = TT_DSV41_KV_CHUNK_ENTRIES;
    static_assert(exps + datums == TT_DSV41_KV_ENTRY_BYTES);
    if (first > count) {
        throw std::runtime_error("prefill state: a source's entries read from " + std::to_string(first) +
                                 ", past its " + std::to_string(count));
    }
    const uint32_t from = first / chunk_entries;
    std::vector<uint8_t> entries(size_t(count - first) * TT_DSV41_KV_ENTRY_BYTES);
    dsv41_pf_parallel((count + chunk_entries - 1u) / chunk_entries - from, [&](size_t i) {
        const uint32_t base = (from + uint32_t(i)) * chunk_entries;
        std::array<uint8_t, TT_DSV41_KV_CHUNK_BYTES> chunk;
        const TtDsv41DramChunk at = dsv41_kv_chunk(dsv41_pf_entry_page(page, base), base);
        dsv41_pf_read_dram(api, chip, dram_endpoint(at.channel, 0u).coord, at.addr, chunk.data(), chunk.size());
        for (uint32_t e = std::max(base, first); e < std::min(base + chunk_entries, count); ++e) {
            uint8_t *entry = entries.data() + size_t(e - first) * TT_DSV41_KV_ENTRY_BYTES;
            std::copy_n(chunk.data() + e % chunk_entries * exps, exps, entry);
            std::copy_n(chunk.data() + chunk_entries * exps + e % chunk_entries * datums, datums, entry + exps);
        }
    });
    return entries;
}

// A user's state (Dsv41UserState: what dsv41_handoff_state_image takes) as a launch of `layers` layers leaves it on
// its home chip `home`, read out of the chip's DRAM: `ids`, the prompt's ids the stream holds, `positions` of them,
// and then the step's token where the prompt holds one more; each layer's window ring, turned from the staging lay
// to decode's (dsv41_pf_ring_decode_lay); and of each of the launch's sources `lays` (the model's layer of its run)
// the main KV entries those positions complete at its ratio, their index keys from the source's keys' range (a job's
// packed keys there, the launch's jobs', re-laid a key an entry: dsv41_pf_state_key) and its pending pair
// (dsv41_pf_ring_pending). `laid`: the state the launch began from, or none of a launch from the stream's first
// position: the keys of its entries are its own, which lie on no device (dsv41_pf_state_lay). `taken`, in place of
// `laid`: that state as a maker's own, the host's copy of the session's. Its entries are taken as its keys are, and
// only those the launch made are read; both lists are moved out of it, and what the turn made is added in their
// place.
static Dsv41UserState dsv41_pf_state_read(TtSimApi &api, size_t home, uint32_t layers,
                                          const std::vector<Dsv41PfSourceLay> &lays, const std::vector<uint32_t> &ids,
                                          uint32_t positions, const Dsv41UserState *laid, Dsv41UserState *taken) {
    if (laid != nullptr && taken != nullptr) {
        throw std::runtime_error("prefill state: the state a launch began from is read over or taken, not both");
    }
    const bool delta = taken != nullptr;
    laid = delta ? taken : laid;
    Dsv41UserState state{ids, {}, {}, {}, {}, {}, {}};
    state.windows.resize(layers);
    // Every layer's ring's pieces side by side, a piece a thread: a layer's eight on one thread bound the read.
    struct Piece {
        uint32_t layer, coord, addr;
        size_t from;
    };
    std::vector<Piece> pieces;
    for (uint32_t k = 0; k < layers; ++k) {
        dsv41_pf_run_ring_pieces(
            k, [&](uint32_t coord, uint32_t addr, size_t from) { pieces.push_back({k, coord, addr, from}); });
    }
    std::vector<std::vector<uint8_t>> staged(layers, std::vector<uint8_t>(TT_DSV41_PF_STAGED_BYTES));
    dsv41_pf_parallel(pieces.size(), [&](size_t i) {
        const Piece &piece = pieces[i];
        dsv41_pf_read_dram(api, home, piece.coord, piece.addr, staged[piece.layer].data() + piece.from,
                           TT_DSV41_PF_RING_PIECE_BYTES);
    });
    dsv41_pf_parallel(layers, [&](size_t k) { state.windows[k] = dsv41_pf_ring_decode_lay(staged[k], positions); });
    const uint32_t channel = dram_endpoint(dsv41_pf_source_channel, 0u).coord;
    state.sources.resize(lays.size());
    state.entries.resize(lays.size());
    state.keys.resize(lays.size());
    state.rings.resize(lays.size());
    // A source's reads are its own: the sources' side by side, each the bytes the launch made alone.
    dsv41_pf_parallel(lays.size(), [&](size_t s) {
        const Dsv41PfSourceLay &lay = lays[s];
        const uint32_t made = positions / lay.ratio, job_entries = TT_DSV41_PF_JOB_ROWS / lay.ratio,
                       below = laid ? uint32_t(laid->keys.at(s).size() / dsv41_state_key_bytes) : 0u,
                       held = delta ? uint32_t(laid->entries.at(s).size() / TT_DSV41_KV_ENTRY_BYTES) : 0u,
                       jobs = (made - below + job_entries - 1u) / job_entries;
        if (made < below || jobs > TT_DSV41_PF_KEYS_JOBS) {
            throw std::runtime_error("prefill state: a source's " + std::to_string(made) + " entries past its " +
                                     std::to_string(below) + " laid ones are not those of a launch's " +
                                     std::to_string(TT_DSV41_PF_KEYS_JOBS) + " jobs' keys at most");
        }
        std::vector<uint8_t> stored(jobs * TT_DSV41_PF_KEYS_BYTES);
        dsv41_pf_read_dram_wide(api, home, channel, lay.keys_dram, stored.data(), stored.size());
        std::vector<uint8_t> entries = delta ? std::move(taken->entries.at(s)) : std::vector<uint8_t>{}, keys;
        const std::vector<uint8_t> read = dsv41_pf_kv_entries(api, home, lay.page, held, made);
        entries.insert(entries.end(), read.begin(), read.end());
        if (delta) {
            keys = std::move(taken->keys[s]);
        }
        if (laid && !delta) {
            keys = laid->keys[s];
        }
        for (uint32_t e = below; e < made; ++e) {
            const std::vector<uint8_t> key = dsv41_pf_state_key(
                &stored.at((e - below) / job_entries * TT_DSV41_PF_KEYS_BYTES), (e - below) % job_entries);
            keys.insert(keys.end(), key.begin(), key.end());
        }
        // A state keeps a ring's pending pair alone: a ring that holds none is not read.
        std::vector<float> ring = dsv41_pf_ring_before();
        if (dsv41_pf_ring_pends(positions, lay.ratio)) {
            dsv41_pf_read_dram(api, home, channel, lay.ring_dram, ring.data(), ring.size() * 4u);
        }
        state.sources[s] = lay.run;
        state.entries[s] = std::move(entries);
        state.keys[s] = std::move(keys);
        state.rings[s] = dsv41_pf_ring_pending(ring, positions, lay.ratio);
    });
    return state;
}

// That state as the proxy has it: the launch's layers' rings after its last row (`rings`, the staging lay) and each
// source run's made entries, their keys and its ring (`mades`, a lay's each: the stream's from its first entry).
static Dsv41UserState dsv41_pf_state_expected(const std::vector<std::vector<uint8_t>> &rings,
                                              const std::vector<Dsv41PfSourceLay> &lays,
                                              const std::vector<const Dsv41PfMade *> &mades,
                                              const std::vector<uint32_t> &ids, uint32_t positions) {
    Dsv41UserState state{ids, {}, {}, {}, {}, {}, {}};
    for (const std::vector<uint8_t> &staged : rings) {
        state.windows.push_back(dsv41_pf_ring_decode_lay(staged, positions));
    }
    for (size_t s = 0; s < lays.size(); ++s) {
        const Dsv41PfSourceLay &lay = lays[s];
        const Dsv41PfMade &made = *mades.at(s);
        if (made.first != 0u || made.entries.size() != positions / lay.ratio ||
            made.stream_keys.size() != made.entries.size() * dsv41_state_key_bytes) {
            throw std::runtime_error(
                "prefill state: the proxy's source run at pass " + std::to_string(lay.run) + " made entries " +
                std::to_string(made.first) + " to " + std::to_string(made.end()) + " with " +
                std::to_string(made.stream_keys.size() / dsv41_state_key_bytes) + " keys, not those " +
                std::to_string(positions) + " positions complete at ratio " + std::to_string(lay.ratio));
        }
        std::vector<uint8_t> entries;
        for (const std::vector<uint8_t> &entry : made.entries) {
            entries.insert(entries.end(), entry.begin(), entry.end());
        }
        std::vector<float> ring = dsv41_pf_ring_before();
        std::memcpy(ring.data(), made.ring_after.data(), made.ring_after.size());
        state.sources.push_back(lay.run);
        state.entries.push_back(std::move(entries));
        state.keys.push_back(made.stream_keys);
        state.rings.push_back(dsv41_pf_ring_pending(ring, positions, lay.ratio));
    }
    return state;
}

// The parts of the state `got` that are not `want`'s, by name; none where every part is.
static std::string dsv41_pf_state_differs(const Dsv41UserState &got, const Dsv41UserState &want) {
    const auto bits = [](const std::vector<float> &ring) {
        return std::vector<uint8_t>((const uint8_t *)ring.data(), (const uint8_t *)(ring.data() + ring.size()));
    };
    if (got.windows.size() != want.windows.size() || got.sources != want.sources ||
        got.entries.size() != want.entries.size() || got.keys.size() != want.keys.size() ||
        got.rings.size() != want.rings.size()) {
        return " its layers' or its sources' counts";
    }
    std::string named = got.tokens != want.tokens ? " the ids" : "";
    for (size_t k = 0; k < want.windows.size(); ++k) {
        named += got.windows[k] != want.windows[k] ? " layer " + std::to_string(k) + "'s window ring" : "";
    }
    for (size_t i = 0; i < want.sources.size(); ++i) {
        const std::string source = " layer " + std::to_string(want.sources[i]) + "'s source's ";
        named += got.entries[i] != want.entries[i] ? source + "main KV entries" : "";
        named += got.keys[i] != want.keys[i] ? source + "index keys" : "";
        named += bits(got.rings[i]) != bits(want.rings[i]) ? source + "pending pair" : "";
    }
    return named;
}

// A user's state's window ring (decode's lay; dsv41_pf_ring_decode_lay's inverse) as the strip below a launch from
// the state's `positions` positions (dsv41_pf_pass_strip `earlier`): the staging's TT_DSV41_WINDOW_SLOTS positions
// before the launch, each of the ring's last TT_DSV41_WINDOW a window entry's bytes (its chunks' exponents, then
// their datums). The older ones, which a state does not keep, are zero: no row from `positions` on sees them.
static Dsv41PfStrip dsv41_pf_state_strip(const std::vector<uint8_t> &window, uint32_t positions) {
    constexpr uint32_t chunks = TT_DSV41_ATTN_CHUNKS;
    const uint32_t first = positions > TT_DSV41_WINDOW_SLOTS ? positions - TT_DSV41_WINDOW_SLOTS : 0u,
                   held = positions > TT_DSV41_WINDOW ? positions - TT_DSV41_WINDOW : 0u;
    if (window.size() != TT_DSV41_WINDOW_BYTES) {
        throw std::runtime_error("prefill state: a window ring of " + std::to_string(window.size()) + " B, not " +
                                 std::to_string(TT_DSV41_WINDOW_BYTES));
    }
    const std::vector<uint8_t> none(TT_DSV41_WINDOW_ENTRY_BYTES);
    Dsv41PfStrip strip{first, {}, std::vector<std::vector<uint8_t>>(positions - first, none), {}};
    strip.entries = strip.kv;
    for (uint32_t p = held; p < positions; ++p) {
        std::vector<uint8_t> &entry = strip.entries[p - first];
        const uint32_t slot = p % TT_DSV41_WINDOW_SLOTS;
        for (uint32_t c = 0; c < chunks; ++c) {
            entry[c] = window[dsv41_window_exp_at(c, slot)];
            std::copy_n(&window[dsv41_window_datums_at(c, slot)], 16u, &entry[chunks + c * 16u]);
        }
    }
    return strip;
}

// A user's state's source `source` as the proxy's made entries of the stream below a launch (dsv41_pf_pass_made
// `below`): the stream's entries from its first at `ratio`, their index keys and its state ring. `listed`: the
// entries by their count alone, a maker's lists (dsv41_pf_pass_listed): none held, the stream's next entry the
// first past them, and no key (a launch's scan takes the state's own: dsv41_pf_plan_scans).
static Dsv41PfMade dsv41_pf_state_made(const Dsv41UserState &state, size_t source, uint32_t ratio, bool listed) {
    constexpr size_t entry = TT_DSV41_KV_ENTRY_BYTES;
    const std::vector<uint8_t> &entries = state.entries.at(source);
    const std::vector<float> &ring = state.rings.at(source);
    Dsv41PfMade made;
    made.ratio = ratio;
    made.ring_after.assign((const uint8_t *)ring.data(), (const uint8_t *)(ring.data() + ring.size()));
    if (listed) {
        made.first = uint32_t(entries.size() / entry);
        return made;
    }
    for (size_t at = 0; at < entries.size(); at += entry) {
        made.entries.emplace_back(entries.begin() + ptrdiff_t(at), entries.begin() + ptrdiff_t(at + entry));
    }
    made.stream_keys = state.keys.at(source);
    return made;
}

// Throws unless `state` is one a launch of `passes` passes with the source runs `lays` begins from (--state-in): a
// user's every layer's ring and every source's lists (dsv41_state_lists_fit) at an even position (a ratio-2
// source's pending pair is not laid) with no drafter ring (none is laid or made), its ids the first of the prompt
// `tokens`, which holds a row past them and its step's token.
static void dsv41_pf_require_state(const Dsv41UserState &state, const std::vector<Dsv41PfSourceLay> &lays,
                                   uint32_t passes, const std::vector<uint32_t> &tokens) {
    constexpr size_t ring = TT_DSV41_COMPRESS_STATE_SLOTS * TT_DSV41_COMPRESS_STATE_BYTES / 4u;
    const size_t ids = state.tokens.size();
    const uint32_t positions = uint32_t(ids) - 1u;
    bool whole = ids >= 2u && positions % 2u == 0u && state.windows.size() == passes &&
                 state.sources.size() == lays.size() && state.entries.size() == lays.size() &&
                 state.keys.size() == lays.size() && state.rings.size() == lays.size() && state.drafter.empty();
    for (size_t s = 0; whole && s < lays.size(); ++s) {
        whole = state.sources[s] == lays[s].run && state.rings[s].size() == ring &&
                dsv41_state_lists_fit(state.entries[s].size(), state.keys[s].size(), positions, lays[s].ratio);
    }
    if (!whole) {
        throw std::runtime_error("prefill pass: --state-in's state of " + std::to_string(ids) + " ids, " +
                                 std::to_string(state.windows.size()) + " window rings and " +
                                 std::to_string(state.sources.size()) +
                                 " sources is not one the launch begins from: a user's at an even position with "
                                 "the launch's " +
                                 std::to_string(passes) + " layers' rings, its " + std::to_string(lays.size()) +
                                 " sources' entries and index keys and no drafter ring");
    }
    if (tokens.size() < ids + 1u || !std::equal(state.tokens.begin(), state.tokens.end(), tokens.begin())) {
        throw std::runtime_error("prefill pass: --state-in's state's " + std::to_string(ids) +
                                 " ids are not the first of the prompt's " + std::to_string(tokens.size()) +
                                 ", or the prompt holds no row past them and its step's token");
    }
}

// A laid state's sources on home chip `home` before a launch from its position (--state-in; bench inputs, their
// producer a home chip's pool of streams): each source's entries in the L1 of the chip's cache tiles, at its lay's
// places (dsv41_pf_cache_bytes), and in its main KV pages (dsv41_write_kv_stripes), each a launch's write on a load:
// the launch's landers write the entries after them. Its rings are the launch's rings below the run
// (dsv41_pf_load_home), and its index keys lie on no device: no launch from a laid state scans them.
static void dsv41_pf_state_lay(TtSimApi &api, const Dsv41Step &step, size_t home,
                               const std::vector<Dsv41PfSourceLay> &lays, const Dsv41UserState &state) {
    constexpr size_t entry = TT_DSV41_KV_ENTRY_BYTES;
    const std::vector<Dsv41Member> &members = step.chips[home].plan.members;
    std::vector<uint32_t> tiles;
    for (const Dsv41Member &m : members) {
        tiles.push_back(m.coord);
    }
    std::vector<std::vector<uint8_t>> bytes_of(tiles.size());
    for (size_t s = 0; s < lays.size(); ++s) {
        const Dsv41PfSourceLay &lay = lays[s];
        const std::vector<uint8_t> &entries = state.entries.at(s);
        const uint32_t count = uint32_t(entries.size() / entry);
        const auto entry_of = [&](uint32_t e) {
            std::array<uint8_t, entry> bytes;
            std::copy_n(entries.begin() + ptrdiff_t(e * entry), entry, bytes.begin());
            return bytes;
        };
        if (lay.cached) {
            dsv41_pf_cache_bytes(bytes_of, lay.cache_first, count, entry_of);
        }
        for (uint32_t e = 0; e < count; e += TT_DSV41_KV_PAGE_ENTRIES) {
            dsv41_pf_require_launch_write(home, true, dsv41_kv_chunk(dsv41_pf_entry_page(lay.page, e), 0u).addr,
                                          TT_DSV41_KV_STRIPE_BYTES);
        }
        (void)dsv41_write_kv_stripes(
            api, home, count,
            [&](uint32_t page) { return dsv41_pf_entry_page(lay.page, page * TT_DSV41_KV_PAGE_ENTRIES); }, entry_of);
    }
    if (std::any_of(lays.begin(), lays.end(), [](const Dsv41PfSourceLay &lay) { return lay.cached; })) {
        dsv41_pf_write_cache_bytes(api, home, tiles, bytes_of);
    }
}

// The reference state's window ring of a user (tt_dsv41_state.cpp, later in the backend's unity).
std::vector<uint8_t> dsv41_state_window(const std::vector<float> &rows, uint32_t positions);

// The state reader's two re-lays (dsv41-load --test). A staging ring of made rows, each position's entry packed as a
// window's entries are (dsv41_window_group) at its staging slot, the last TT_DSV41_WINDOW_SLOTS positions held,
// turned to decode's lay is the reference state's ring of the same rows (dsv41_state_window), for a user short of a
// window, of one exactly, between a window and the staging's slots and well past them; and that ring as the strip
// below a launch (dsv41_pf_state_strip), staged, turns back to it. And of a compressor's ring a
// state keeps the pending pair's state alone, at an odd position of a ratio-2 source.
void dsv41_pf_state_test() {
    constexpr uint32_t dim = TT_DSV41_HEAD_DIM, chunks = TT_DSV41_ATTN_CHUNKS, window = TT_DSV41_WINDOW,
                       slots = TT_DSV41_WINDOW_SLOTS;
    constexpr size_t state = TT_DSV41_COMPRESS_STATE_BYTES / 4u;
    std::mt19937 random(2055u);
    std::uniform_real_distribution<float> value(-4.0f, 4.0f);
    for (const uint32_t positions : {1u, 100u, window, window + 7u, slots + 5u, 1023u}) {
        std::vector<float> rows(size_t(window) * dim);
        std::vector<uint8_t> staged(TT_DSV41_PF_STAGED_BYTES);
        for (uint32_t p = positions > slots ? positions - slots : 0u; p < positions; ++p) {
            std::vector<float> row(dim);
            std::generate(row.begin(), row.end(), [&] { return value(random); });
            if (p + window >= positions) {
                std::copy(row.begin(), row.end(), rows.begin() + ptrdiff_t(p % window) * dim);
            }
            const TtDsv41PfStaged to = dsv41_pf_ring_entry(p);
            for (uint32_t c = 0; c < chunks; ++c) {
                dsv41_window_group(&row[c * 16u], &staged[to.exps + c], &staged[to.datums + c * 16u]);
            }
        }
        const std::vector<uint8_t> ring = dsv41_state_window(rows, positions);
        if (dsv41_pf_ring_decode_lay(staged, positions) != ring) {
            throw std::runtime_error("prefill state test: a staging ring at " + std::to_string(positions) +
                                     " positions turned to decode's lay is not the reference state's ring");
        }
        const std::vector<uint8_t> below = dsv41_pf_ring_bytes(dsv41_pf_state_strip(ring, positions), positions - 1u);
        if (dsv41_pf_ring_decode_lay(below, positions) != ring) {
            throw std::runtime_error("prefill state test: the reference state's ring at " + std::to_string(positions) +
                                     " positions as the strip below a launch, staged and turned back to decode's "
                                     "lay, is not that ring");
        }
    }
    std::vector<float> ring(TT_DSV41_COMPRESS_STATE_SLOTS * state);
    std::generate(ring.begin(), ring.end(), [&] { return value(random); });
    const std::vector<float> none(ring.size());
    std::vector<float> pair = none;
    std::copy_n(ring.begin() + ptrdiff_t(dsv41_state_slot(830u) * state), state,
                pair.begin() + ptrdiff_t(dsv41_state_slot(830u) * state));
    if (dsv41_pf_ring_pending(ring, 831u, 2u) != pair || dsv41_pf_ring_pending(ring, 832u, 2u) != none ||
        dsv41_pf_ring_pending(ring, 831u, 1u) != none) {
        throw std::runtime_error("prefill state test: a ring's pending pair is not its odd position's slot alone at "
                                 "ratio 2, and none at an even position or at ratio 1");
    }
    std::printf("prefill state test: a home chip's staging ring turned to decode's lay is the reference state's "
                "window ring at 1, 100, %u, %u, %u and 1023 positions, that ring as the strip below a launch stages "
                "back to it, and a compressor's ring keeps its pending pair alone\n",
                window, window + 7u, slots + 5u);
}

// The pipelined front's control (the pass bench's 45): of a launch of one slot whose fronts take every slot.
constexpr bool dsv41_pf_fronts_control(uint32_t control) {
    return control == 45u;
}

// Throws unless the pass bench's --fronts is one it runs: none, or 2 (every slot, TT_DSV41_WAVE_SLOTS) on a launch of
// one slot (--slots 1) of one step with no dot member, with no control or one of the front's own; and a front's
// control with it. The plan refuses the rest (an index layer, dsv41_require_fronts_layers).
static void dsv41_pf_require_fronts(std::optional<uint32_t> fronts, std::optional<uint32_t> slots, uint32_t control,
                                    uint32_t steps, uint32_t dot_members) {
    const std::string asked = "prefill pass: --fronts " + std::to_string(fronts.value_or(0u));
    if (!fronts && dsv41_pf_fronts_control(control)) {
        throw std::runtime_error("prefill pass: control " + std::to_string(control) +
                                 " is the pipelined front's, of a launch with --slots 1 --fronts 2");
    }
    if (!fronts) {
        return;
    }
    if (*fronts != TT_DSV41_WAVE_SLOTS) {
        throw std::runtime_error(asked + ": a chain's fronts take every slot (--fronts " +
                                 std::to_string(TT_DSV41_WAVE_SLOTS) + ") or, without the flag, the launch's own");
    }
    if (!slots) {
        throw std::runtime_error(asked + " without --slots 1: the pipelined front is of a launch whose chain takes "
                                         "its waves through one slot, its backs in turn");
    }
    if (steps > 1u) {
        throw std::runtime_error(asked + " with --steps " + std::to_string(steps) +
                                 ": the pipelined front is of a launch of one step, nobody has read it over a step's "
                                 "edge");
    }
    if (dot_members) {
        throw std::runtime_error(asked + " with --dot-members " + std::to_string(dot_members) +
                                 ": a dot member's frees go by its half's slot as the first pair's wave, which nobody "
                                 "has read against a front's");
    }
    if (control && !dsv41_pf_fronts_control(control)) {
        throw std::runtime_error(asked + " with control " + std::to_string(control) +
                                 ": the pipelined front's control is 45");
    }
}

// dsv41_pf_require_fronts' refusals, each by its name, and what it takes (the host test's, dsv41_pf_compare_test).
static void dsv41_pf_fronts_test() {
    using Ask = std::optional<uint32_t>;
    const auto refused = [](const std::string &named, Ask fronts, Ask slots, uint32_t control, uint32_t steps,
                            uint32_t dots) {
        try {
            dsv41_pf_require_fronts(fronts, slots, control, steps, dots);
        } catch (const std::runtime_error &refusal) {
            if (std::string(refusal.what()).find(named) != std::string::npos) {
                return;
            }
        }
        throw std::runtime_error("prefill pass test: --fronts was not refused by name (" + named + ")");
    };
    refused("fronts take every slot", 1u, 1u, 0u, 1u, 0u);
    refused("without --slots 1", 2u, std::nullopt, 0u, 1u, 0u);
    refused("with --steps 2", 2u, 1u, 0u, 2u, 0u);
    refused("with --dot-members 1", 2u, 1u, 0u, 1u, 1u);
    refused("with control 5", 2u, 1u, 5u, 1u, 0u);
    refused("with control 46", 2u, 1u, 46u, 1u, 0u);
    refused("control 45 is the pipelined front's", std::nullopt, 1u, 45u, 1u, 0u);
    dsv41_pf_require_fronts(std::nullopt, std::nullopt, 0u, 3u, 1u);
    dsv41_pf_require_fronts(2u, 1u, 0u, 1u, 0u);
    dsv41_pf_require_fronts(2u, 1u, 45u, 1u, 0u);
}

// The pass bench's --slots, before the device is opened: 1 lays the launch's plans for one slot of a chain's waves
// (dsv41_bench_one_slot, TT_DSV41_BENCH_ONE_SLOT in every role's bench wave), the block's rows then waves in time;
// without it every slot, no byte of the launch another. No control is of a launch of one slot but the pipelined
// front's. Its --fronts 2 (dsv41_pf_require_fronts) lays such a launch's front roles in every slot
// (dsv41_bench_fronts, TT_DSV41_BENCH_FRONTS beside the one-slot bit).
static void dsv41_prefill_pass_slots(std::optional<uint32_t> slots, std::optional<uint32_t> fronts, uint32_t control,
                                     uint32_t steps, uint32_t dot_members) {
    if (slots && (*slots != TT_DSV41_PF_WAVE_SLOTS || (control && !dsv41_pf_fronts_control(control)))) {
        throw std::runtime_error("prefill pass: --slots " + std::to_string(*slots) + " with control " +
                                 std::to_string(control) + ": a chain's waves are laid through " +
                                 std::to_string(TT_DSV41_PF_WAVE_SLOTS) +
                                 " slot with no control but the pipelined front's (45, with --fronts 2), or "
                                 "through " +
                                 std::to_string(TT_DSV41_WAVE_SLOTS) + " without the flag");
    }
    dsv41_pf_require_fronts(fronts, slots, control, steps, dot_members);
    dsv41_bench_one_slot = slots.has_value();
    dsv41_bench_fronts = fronts.has_value();
}

// The position of chain `chain`'s block row `row` of a run from `position`, a user's first row's the schedule's word.
constexpr uint32_t dsv41_pf_chain_row_position(const Dsv41Shape &shape, uint32_t position, uint32_t chain,
                                               uint32_t row) {
    return position + chain * shape.block_rows + row;
}

// A chain's block's users' first rows' positions in block row order (dsv41_write_schedule_at's): run row
// chain * block_rows + block row of a run from `position` is at position + run row, a user's rows consecutive block
// rows.
static std::vector<uint32_t> dsv41_pf_chain_positions(uint32_t position, uint32_t chain) {
    const Dsv41Shape shape = dsv41_shape(dsv41_pf_tops_users);
    std::vector<uint32_t> positions;
    for (uint32_t row = 0; row < shape.block_rows; row += shape.user_rows) {
        positions.push_back(dsv41_pf_chain_row_position(shape, position, chain, row));
    }
    return positions;
}

// Run row `row`'s position by its chain's schedule: its user's first row's and its place in the user, with no list
// made (a maker's lists ask it of every row of every pass).
static uint32_t dsv41_pf_chain_position(uint32_t position, uint32_t row) {
    const Dsv41Shape shape = dsv41_shape(dsv41_pf_tops_users);
    const uint32_t at = row % shape.block_rows, in_user = at % shape.user_rows;
    return dsv41_pf_chain_row_position(shape, position, row / shape.block_rows, at - in_user) + in_user;
}

// The chip of the step that homes run row `row` on its chain, and the row's global row there.
static size_t dsv41_pf_chain_chip(const Dsv41Step &step, const std::vector<uint32_t> &chains, uint32_t row) {
    const TtDsv41PfHome home = dsv41_pf_chain_home(chains, row);
    return step.block_chips[home.block * TT_DSV41_BLOCK_CHIPS + home.place];
}
static uint32_t dsv41_pf_chain_user(const Dsv41Step &step, const std::vector<uint32_t> &chains, uint32_t row) {
    return uint32_t(dsv41_pf_chain_chip(step, chains, row)) * dsv41_pf_tops_users +
           dsv41_pf_chain_home(chains, row).row;
}
// The global rows of a run's `rows` rows, by run row.
static std::vector<uint32_t> dsv41_pf_chain_users(const Dsv41Step &step, const std::vector<uint32_t> &chains,
                                                  uint32_t rows) {
    std::vector<uint32_t> global(rows);
    for (uint32_t r = 0; r < rows; ++r) {
        global[r] = dsv41_pf_chain_user(step, chains, r);
    }
    return global;
}
// The last compress job of a run of `rows` rows whose rows chain chip `chip` homes: the source layer's controls' job,
// which every job before it in the run's order is made ahead of.
static uint32_t dsv41_pf_chip_last_job(const Dsv41Step &step, const std::vector<uint32_t> &chains, size_t chip,
                                       uint32_t rows) {
    for (uint32_t end = rows; end >= TT_DSV41_PF_JOB_ROWS; end -= TT_DSV41_PF_JOB_ROWS) {
        if (dsv41_pf_chain_chip(step, chains, end - TT_DSV41_PF_JOB_ROWS) == chip) {
            return end / TT_DSV41_PF_JOB_ROWS - 1u;
        }
    }
    throw std::runtime_error("prefill pass: chip " + std::to_string(chip) + " homes no compress job of the run's " +
                             std::to_string(rows) + " rows");
}

// A pass of the launch as the proxies make it, by run row: with an FFN half (a pass past the start) its ranks'
// outputs, the streams its FFN site begins with and that site's mix; the row's x_attn as a BFP8 row, its stages on
// its chain (q_a, kv and q of every place, dsv41_qkv_expected's and dsv41_q_b_expected's, and each place's q_a jobs'
// sum of squares as its repacker adds them), its score scale, and its o as the home chip's merges leave it; the
// stream's strip of the pass's layer, the run's entries made of the rows' kv under the layer's kv_norm; then wo_a and
// wo_b's chains' words of that o (dsv41_wo_a_expected's, dsv41_wo_b_expected's), and the attention site on their y:
// the streams its dots take (`summed`), its mix, the streams it leaves, the next row and its places' sums of squares.
// `x_squares`: each row's places' sums of squares of the x behind its x_attn, a compress job's rows' scales' source.
// `made`: at a pass whose compressors run, the run's entries as its chains' jobs make them (dsv41_pf_pass_made).
struct Dsv41PfPassExpected {
    std::vector<uint8_t> x_attn;
    std::vector<uint16_t> q_a, kv, q;
    std::vector<float> q_squares;
    std::vector<uint32_t> scales;
    Dsv41PfStrip strip;
    std::vector<std::vector<uint8_t>> o;
    std::vector<uint16_t> wo_a;
    std::vector<uint32_t> wo_b;
    std::vector<float> summed, streams;
    std::vector<TtDsv41MhcMix> mix;
    std::vector<uint8_t> next;
    std::vector<float> squares;
    std::vector<uint16_t> ranks = {};
    // The FFN half's routes: [run row][rank] the release expert and the slot whose strips serve it.
    std::vector<uint16_t> routed = {}, picked = {};
    std::vector<float> ffn_in = {};
    std::vector<TtDsv41MhcMix> ffn_mix = {};
    std::vector<float> x_squares = {};
    Dsv41PfMade made = {};
    // The rows the proxy attended with entries beside their windows at the pass, and their selections in all.
    uint32_t selecting = 0, selections = 0;
    // Each row's selections at the pass, and which rows' are the proxy's of a scan and select
    // (dsv41_pf_stand_in_selects): a row past the select-all rule.
    std::vector<std::vector<uint32_t>> selected = {};
    std::vector<uint8_t> stand_in = {};
    // At an index layer with such a row: every row's index q groups (dsv41_index_q_expected) and weights
    // ([row][TT_DSV41_INDEX_HEADS]), the launch's scan's operands (dsv41_pf_quad_user).
    std::vector<uint8_t> index_q = {};
    std::vector<uint32_t> index_w = {};
};

// The proxy's passes of the stream's step before a launch from the laid state `state`, as a walk's step before
// leaves them to the next (dsv41_pf_pass_expected `earlier`): each layer's strip below the launch
// (dsv41_pf_state_strip) and, at a layer that makes entries, its source's (dsv41_pf_state_made, `listed` its).
// `left`: the state lies on the chips as the launch before left it, its rings among it: no strip is made, for no
// ring below the launch is laid.
static std::vector<Dsv41PfPassExpected>
dsv41_pf_state_passes(const Dsv41UserState &state, const std::vector<Dsv41PfSourceLay> &lays, bool listed, bool left) {
    const uint32_t positions = uint32_t(state.tokens.size()) - 1u;
    std::vector<Dsv41PfPassExpected> passes(state.windows.size());
    for (size_t pass = 0; !left && pass < passes.size(); ++pass) {
        passes[pass].strip = dsv41_pf_state_strip(state.windows[pass], positions);
    }
    for (size_t s = 0; s < lays.size(); ++s) {
        passes.at(lays[s].run).made = dsv41_pf_state_made(state, s, lays[s].ratio, listed);
    }
    return passes;
}

// A launch's passes after its source run `source`, each with the rows the proxy attended with entries and their
// selections: a pass whose rows attended their windows alone reads as 0 rows here, whatever matches.
static std::string dsv41_pf_reuse_line(const std::vector<Dsv41PfPassExpected> &expected, uint32_t source,
                                       uint32_t rows) {
    std::string line;
    for (uint32_t pass = source + 1u; pass < expected.size(); ++pass) {
        const std::vector<uint8_t> &stand_in = expected[pass].stand_in;
        const size_t laid = size_t(std::count(stand_in.begin(), stand_in.end(), uint8_t(1)));
        line += (line.empty() ? "pass " : "; pass ") + std::to_string(pass) + ": " +
                std::to_string(expected[pass].selecting) + " of " + std::to_string(rows) + " rows select " +
                std::to_string(expected[pass].selections) + " entries" +
                (laid ? ", " + std::to_string(laid) + " rows' selections the launch's scan's" : "");
    }
    return line;
}

// A step's proxy's passes by hash, each pass's next rows and o pieces: two launches that match their proxies ran the
// same rows where the hashes are one.
static std::string dsv41_pf_proxy_hash(const std::vector<Dsv41PfPassExpected> &passes) {
    Sha256 sha;
    for (const Dsv41PfPassExpected &pass : passes) {
        sha.add(pass.next.data(), pass.next.size());
        for (const std::vector<uint8_t> &o : pass.o) {
            sha.add(o.data(), o.size());
        }
    }
    return Sha256::hex(sha.finish());
}

// The strip of the launch's pass `pass` over a run of `rows` rows from `position`: the leaf's stream's, its entries
// below the run turned by the pass, so that no two layers' rings below the run are alike. With `earlier`, the pass's
// strip of the stream's step before (a prompt walked in steps), the entries below the run are that step's own.
static Dsv41PfStrip dsv41_pf_pass_strip(uint32_t position, uint32_t rows, uint32_t pass, const Dsv41PfStrip *earlier) {
    Dsv41PfStrip strip = dsv41_pf_strip(position, rows);
    const ptrdiff_t below = ptrdiff_t(position - strip.first);
    if (earlier == nullptr) {
        if (below > 1) {
            std::rotate(strip.entries.begin(), strip.entries.begin() + ptrdiff_t(pass) % below,
                        strip.entries.begin() + below);
        }
        return strip;
    }
    if (strip.first < earlier->first || position != earlier->first + earlier->entries.size()) {
        throw std::runtime_error("prefill pass: the step before's strip ends at position " +
                                 std::to_string(earlier->first + earlier->entries.size()) + " and begins at " +
                                 std::to_string(earlier->first) + ": not the entries below a run from " +
                                 std::to_string(position));
    }
    const ptrdiff_t from = ptrdiff_t(strip.first - earlier->first);
    std::copy_n(earlier->kv.begin() + from, below, strip.kv.begin());
    std::copy_n(earlier->entries.begin() + from, below, strip.entries.begin());
    return strip;
}

// The start (dsv41_step_expected's pass 0) of the rows x ([global row][TT_DSV41_DIM]) on `chains`: the streams the
// row's embedding (to `e.summed`) and the FFN site with y zero under the start's mix, its x times the site's norm to
// `xw` ([run row][TT_DSV41_DIM]).
static void dsv41_pf_start_expected(const Dsv41Sources &sources, const Dsv41Step &step,
                                    const std::vector<uint32_t> &chains, const std::vector<uint16_t> &x,
                                    Dsv41PfPassExpected &e, std::vector<float> &xw) {
    constexpr uint32_t streams = TT_DSV41_MHC_STREAMS * TT_DSV41_DIM, site_chunks = TT_DSV41_DIM / TT_DSV41_MHC_COLS;
    const std::vector<float> &norm = sources.tables.at(0u).norms[TT_DSV41_SITE_FFN];
    host_parallel(e.mix.size(), [&](size_t i) {
        const size_t g = dsv41_pf_chain_user(step, chains, uint32_t(i));
        float *h = &e.summed[i * streams];
        std::vector<float> xsq(site_chunks);
        for (uint32_t v = 0; v < streams; ++v) {
            h[v] = bf16_to_fp32(x[g * TT_DSV41_DIM + v % TT_DSV41_DIM]);
        }
        const std::vector<float> y(TT_DSV41_DIM);
        dsv41_site_expected(norm.data(), dsv41_start_mix(), h, y.data(), &xw[i * TT_DSV41_DIM], xsq.data());
        dsv41_place_squares_expected(xsq.data(), &e.x_squares[i * TT_DSV41_BLOCK_CHIPS]);
    });
}

// Pass `pass`'s FFN half of the rows the pass `before` leaves, as dsv41_step_expected's chain makes a layer's: each
// row's route under the pass's router (its weights and experts, each expert served from its own strips in its slot of
// `placed`, [chain][release expert], dsv41_pf_slot; without it the experts are the bench's picks, dsv41_bench_pick),
// its ranks' outputs under the row's scale (to `e.ranks`), the shared expert's y, and the FFN site on their sum under
// its mix of the streams (`e.ffn_in`, `e.ffn_mix`): the streams it leaves to `e.summed`, its x times the site's norm to
// `xw`. A run row from `are` on is none (dsv41_pf_row_none): routed to no expert, each of its ranks a weight and an
// output of zeros, its y the shared expert's alone (pf_route_none, sum_record_weights_in).
static void dsv41_pf_ffn_expected(const Dsv41Sources &sources, const Dsv41Step &step,
                                  const std::vector<uint32_t> &chains, uint32_t pass, uint32_t are,
                                  const Dsv41PfPassExpected &before, const std::vector<std::vector<uint16_t>> *placed,
                                  Dsv41PfPassExpected &e, std::vector<float> &xw) {
    constexpr uint32_t streams = TT_DSV41_MHC_STREAMS * TT_DSV41_DIM, site_chunks = TT_DSV41_DIM / TT_DSV41_MHC_COLS,
                       places = TT_DSV41_BLOCK_CHIPS, top = TT_DSV41_TOP_K;
    const size_t rows = e.mix.size();
    const std::vector<float> &norm = sources.tables.at(pass).norms[TT_DSV41_SITE_FFN];
    const Dsv41SiteSets &sites = dsv41_pass_sites(sources, pass);
    const Dsv41RouterSet router = sources.router(pass);
    const uint32_t slot = dsv41_places_slot(sources, pass), top_k = dsv41_slot_top_k(slot),
                   experts = uint32_t(step.chips.size()) * TT_DSV41_CHIP_EXPERTS,
                   block_rows = dsv41_shape(dsv41_pf_tops_users).block_rows;
    std::vector<uint16_t> values(rows * TT_DSV41_DIM), shared(rows * TT_DSV41_DIM);
    std::vector<float> scales(rows);
    std::vector<TtDsv41Route> routes(rows);
    host_parallel(rows, [&](size_t i) {
        dsv41_row_values(&before.next[i * TT_DSV41_ROW_BYTES], &values[i * TT_DSV41_DIM]);
        scales[i] = dsv41_norm_scale_expected(&before.squares[i * places]);
        routes[i] = i < are ? dsv41_row_route_expected(router, &values[i * TT_DSV41_DIM], &before.squares[i * places],
                                                       slot, dsv41_pf_step_image(i) && dsv41_pf_image_control != 1u)
                            : TtDsv41Route{};
    });
    dsv41_shared_expected(sources.sections(pass), rows, values.data(), scales.data(), shared.data());
    e.ranks.assign(rows * top * TT_DSV41_DIM, 0u);
    e.routed.assign(rows * top, uint16_t(TT_DSV41_NO_SLOT));
    e.picked.assign(rows * top, uint16_t(TT_DSV41_NO_SLOT));
    e.ffn_in = before.streams;
    e.summed = before.streams;
    e.ffn_mix.resize(rows);
    host_parallel(rows, [&](size_t i) {
        const uint32_t g = dsv41_pf_chain_user(step, chains, uint32_t(i));
        uint16_t *ranks = &e.ranks[i * top * TT_DSV41_DIM];
        float *h = &e.summed[i * streams];
        std::vector<uint16_t> hidden(TT_DSV41_EXPERT_INTER);
        std::vector<float> y(TT_DSV41_DIM), xsq(site_chunks);
        for (uint32_t k = 0; i < are && k < top_k; ++k) {
            e.routed[i * top + k] = uint16_t(routes[i].expert[k]);
            const uint32_t pick = placed ? routes[i].expert[k] : dsv41_bench_pick(g, k, pass, experts);
            e.picked[i * top + k] = uint16_t(placed ? (*placed)[i / block_rows][pick] : dsv41_pf_home_slot(pick));
            dsv41_token_expected(sources.strips(pass, pick), &values[i * TT_DSV41_DIM], scales[i], hidden.data(),
                                 ranks + k * TT_DSV41_DIM);
        }
        dsv41_ranks_expected(ranks, routes[i].weight, &shared[i * TT_DSV41_DIM], y.data(), top_k);
        e.ffn_mix[i] = dsv41_ffn_mix_expected(h, sites.hc_slots[TT_DSV41_SITE_FFN], sites.params[TT_DSV41_SITE_FFN]);
        dsv41_site_expected(norm.data(), e.ffn_mix[i], h, y.data(), &xw[i * TT_DSV41_DIM], xsq.data());
        dsv41_pf_engram_expected(sources, pass, g, dsv41_pf_step_image(i), norm.data(), e.ffn_mix[i], h,
                                 &xw[i * TT_DSV41_DIM], xsq.data());
        dsv41_place_squares_expected(xsq.data(), &e.x_squares[i * places]);
    });
}

// What the chains' compress jobs make of a run of `rows` rows from `position` at pass `pass`, whose compressors run
// (a source layer in a launch): job j is run rows TT_DSV41_PF_JOB_ROWS j on, one chip user's
// (dsv41_pf_chain_positions), its rows' kv and gate blocks from their compressor columns `compress`
// (dsv41_qkv_expected's, by run row), their scales from their places' sums of squares `x_squares`, under the pass's
// compressor's weights, as decode's proxy makes a user's (dsv41_compress_expected). A job's pairs are its own, so
// each is made on its chain chip's ring alone; the stream's ring on the home chip after the run is `ring` with the
// states its lander writes, the run's last of each slot (dsv41_pf_state_lands). `are`: the run's rows that are rows,
// its first (a part step's): the jobs are those that hold one, and the job the prompt ends in gives the stream the
// entries its rows that are rows complete and the state of the last even one of them (TtDsv41PfEntriesHeader); its
// keys stay the kernel's of its whole block.
static Dsv41PfMade dsv41_pf_pass_made(uint32_t position, uint32_t rows, uint32_t are, uint32_t pass,
                                      const std::vector<uint16_t> &compress, const std::vector<float> &x_squares,
                                      const Dsv41PfMade *below) {
    constexpr uint32_t job_rows = TT_DSV41_PF_JOB_ROWS, row_bytes = TT_DSV41_COMPRESS_ROW_BYTES,
                       index = TT_DSV41_INDEX_CHUNKS, state = TT_DSV41_COMPRESS_STATE_BYTES,
                       places = TT_DSV41_BLOCK_CHIPS,
                       row_values = places * TT_DSV41_COMPRESS_JOBS * TT_DSV41_KV_CHUNKS * 16u;
    const uint32_t ratio = dsv41_source_ratio(dsv41_bench_source(pass)), jobs = (are + job_rows - 1u) / job_rows;
    if (position % 2u || rows % job_rows) {
        throw std::runtime_error("prefill pass: a source layer's run of " + std::to_string(rows) + " rows from " +
                                 std::to_string(position) + " is not whole compress jobs of " +
                                 std::to_string(job_rows) +
                                 " rows from an even position: a job from another row is the part step's");
    }
    const uint32_t entry = dsv41_rows_new_keys(position, rows, ratio).entry;
    if (below && below->end() != entry) {
        throw std::runtime_error("prefill pass: the step before's source run leaves the stream " +
                                 std::to_string(below->end()) + " entries, and the run from position " +
                                 std::to_string(position) + " makes entry " + std::to_string(entry) +
                                 " first: a step before a source run is whole");
    }
    std::vector<float> ring = dsv41_pf_ring_before();
    if (below) {
        std::memcpy(ring.data(), below->ring_after.data(), below->ring_after.size());
    }
    const Dsv41CompressWeights &w = dsv41_bench_compress_weights(pass);
    std::vector<Dsv41CompressExpected> made_by(jobs);
    host_parallel(jobs, [&](size_t j) {
        std::vector<uint8_t> kv(job_rows * row_bytes);
        std::array<float, job_rows> scales;
        for (uint32_t r = 0; r < job_rows; ++r) {
            const size_t row = j * job_rows + r;
            dsv41_compress_row_blocks(&compress[row * row_values], &kv[r * row_bytes]);
            scales[r] = dsv41_norm_scale_expected(&x_squares[row * places]);
        }
        made_by[j] = dsv41_compress_expected(kv.data(), scales.data(), job_rows, ratio,
                                             position + uint32_t(j) * job_rows, ring, w.norm, w.knorm, w.wk);
    });
    Dsv41PfMade made{ratio, below ? below->first : entry, {}, {}, {}, {}, ring, w.norm, w.knorm, {}, w.wk};
    if (below) {
        made.entries = below->entries;
        made.stream_keys = below->stream_keys;
    }
    made.ring_after.resize(ring.size() * 4u);
    std::memcpy(made.ring_after.data(), ring.data(), made.ring_after.size());
    for (uint32_t j = 0; j < jobs; ++j) {
        const Dsv41CompressExpected &x = made_by[j];
        if (x.entries.size() != job_rows / ratio) {
            throw std::runtime_error("prefill pass: the proxy's compress job " + std::to_string(j) + " makes " +
                                     std::to_string(x.entries.size()) + " entries, not its rows over its ratio");
        }
        std::vector<uint8_t> keys(TT_DSV41_PF_KEYS_BYTES);
        for (size_t k = 0; k < x.keys.size(); ++k) {
            std::copy_n(x.keys[k].begin(), index, keys.begin() + k * index);
            std::copy(x.keys[k].begin() + index, x.keys[k].end(),
                      keys.begin() + job_rows * index + k * index * TT_DSV41_INDEX_KEY_DATUMS);
        }
        const uint32_t job_are = dsv41_pf_job_are(j * job_rows, are);
        made.job_first.push_back(uint32_t(made.entries.size()));
        for (uint32_t k = 0; k < job_are / ratio; ++k) {
            const std::vector<uint8_t> key = dsv41_pf_state_key(keys.data(), k);
            made.entries.push_back(x.entries[k].entry);
            made.stream_keys.insert(made.stream_keys.end(), key.begin(), key.end());
        }
        made.keys.push_back(std::move(keys));
        const uint32_t at = dsv41_state_slot(position + j * job_rows + dsv41_pf_job_state_row(job_are)) * state;
        if (ratio == 2u && dsv41_pf_state_lands(j * job_rows, are)) {
            std::copy_n(x.ring.begin() + at, state, made.ring_after.begin() + at);
        }
    }
    return made;
}

// --streams-out's rows, a launch's steps' in order: of each step's last pass, what the layer's FFN half takes of its
// rows that are rows: their streams after the attention site (F32) and the site's pre mix (F32), which collapses them
// for the FFN.
struct Dsv41PfStreamsOut {
    std::vector<float> streams = {};
    std::vector<uint32_t> pre = {};
};

// A step's last pass's first `rows` rows joined to `out`, where a launch writes them.
static void dsv41_pf_streams_add(Dsv41PfStreamsOut &out, const Dsv41PfPassExpected &last, uint32_t rows) {
    if (dsv41_pf_streams_out.empty()) {
        return;
    }
    out.streams.insert(out.streams.end(), last.streams.begin(),
                       last.streams.begin() + ptrdiff_t(size_t(rows) * TT_DSV41_MHC_STREAMS * TT_DSV41_DIM));
    for (uint32_t i = 0; i < rows; ++i) {
        out.pre.insert(out.pre.end(), std::begin(last.mix[i].pre), std::end(last.mix[i].pre));
    }
}

// --streams-out: `out` as the file `path`: a header (the magic, the rows, a row's streams and a stream's values),
// each row's streams, then each row's pre mix.
static void dsv41_pf_write_streams(const std::string &path, const Dsv41PfStreamsOut &out) {
    const uint32_t rows = uint32_t(out.pre.size() / TT_DSV41_MHC_STREAMS);
    const uint32_t header[4] = {0x78667064u, rows, TT_DSV41_MHC_STREAMS, TT_DSV41_DIM};
    const size_t streams = out.streams.size() * sizeof(float), pre = out.pre.size() * sizeof(uint32_t);
    std::vector<uint8_t> bytes(sizeof(header) + streams + pre);
    std::memcpy(bytes.data(), header, sizeof(header));
    std::memcpy(&bytes[sizeof(header)], out.streams.data(), streams);
    std::memcpy(&bytes[sizeof(header) + streams], out.pre.data(), pre);
    dsv41_write_file(path, bytes, "--streams-out");
    std::printf("prefill pass: the proxy's streams after the last pass's attention site and its pre mix, the %u rows "
                "of the launch's every step, are written to %s\n",
                rows, path.c_str());
}

// The proxy's selection of a row past the select-all rule: the top TT_DSV41_PF_ROW_KEYS of the `entries` entries it
// sees by decode's scan and select proxies on its index q groups and weights and the stream's made keys
// (tt_dsv41_prefill_select.cpp), in ascending order. The launch's scan writes the device's own in the home chip's
// selections' range, compared with these (dsv41_pf_selections_differ).
// The scan's keys and its index q and weights are the launch's own: the proxy's are what the launch
// must leave on the scanning chip (dsv41_pf_scan_keys_differ, dsv41_pf_scan_q_differ).
std::vector<uint32_t> dsv41_pf_stand_in_selects(std::span<const uint8_t> index_q, const uint32_t *index_w,
                                                uint32_t entries, const uint8_t *keys);

// The first layer of the launch whose rows past the select-all rule take the selections' range's (TtDsv41PfRunJob
// select_layer): the schedule's candidate, where the launch's scan selects; of a launch from a laid state, whose
// selections the host lays, the schedule's first index layer.
static uint32_t dsv41_pf_select_layer(const Dsv41PfPassBench &bench) {
    return bench.state ? dsv41_pf_window_runs(TT_DSV41_SCHEDULE_LAYERS, 1u) : dsv41_candidate_layer;
}

// Whether the launch's own scans select for its rows past the select-all rule: any launch's but one from a laid
// state without --scan device.
static bool dsv41_pf_scans(const Dsv41PfPassBench &bench) {
    return !bench.state || bench.scan_device;
}

// Whether a launch's rows that see `seen` entries of a source at `ratio`, past the select-all rule, take the launch's
// scan's selections (the proxy's: dsv41_pf_stand_in_selects): the schedule's last source's, in a launch whose steps
// and selecting layers the selections' range holds, where every candidate block is kept (the scan chooses none). A
// launch from a laid state takes the proxy's at every source, host-laid: one step's, a selecting set a slot of the
// range.
static bool dsv41_pf_stand_in(const Dsv41PfPassBench &bench, uint32_t ratio, uint32_t seen) {
    constexpr uint32_t block_entries = 2u * TT_DSV41_INDEX_CHUNK_KEYS / TT_DSV41_SCAN_GROUP_BLOCKS;
    const uint32_t last = bench.passes - 1u,
                   sets = dsv41_bench_index_layers_to(last) -
                          dsv41_bench_index_layers_to(std::min(dsv41_pf_select_layer(bench), last)) + 1u;
    // A laid state's at any count of blocks: every block kept, as decode's step keeps them.
    if (bench.state) {
        return bench.steps == 1u && dsv41_pf_selection_held(1u, 0u, sets - 1u);
    }
    if (seen > TT_DSV41_SELECT_BLOCKS * block_entries) {
        return false;
    }
    return ratio == 1u && bench.steps <= TT_DSV41_PF_SELECTION_STEPS && sets <= TT_DSV41_PF_SELECTION_SETS;
}

// A row past the select-all rule, as its refusal's words.
static std::string dsv41_pf_past_select_all(uint32_t position, uint32_t seen, uint32_t pass) {
    return "prefill pass: the row at position " + std::to_string(position) + " sees " + std::to_string(seen) +
           " entries at pass " + std::to_string(pass) + ", a row past the select-all rule (" +
           std::to_string(TT_DSV41_PF_ROW_KEYS) +
           " entries from the stream's first): it selects by a scan, which a launch's home chip does not run";
}

// The entries a row at `position` selects at a pass past the schedule's window layers, of a stream whose entries are
// `made`'s from its first: every entry it sees, in order, with no scan (dsv41_pf_selects_all). Throws for a row
// past that rule, and for a stream with entries below the run: a launch has no producer of either.
static std::vector<uint32_t> dsv41_pf_selects(const Dsv41PfMade &made, uint32_t position, uint32_t pass) {
    const uint32_t seen = made.seen(position);
    if (made.first != 0u || !dsv41_pf_selects_all(seen)) {
        throw std::runtime_error(dsv41_pf_past_select_all(position, seen, pass));
    }
    std::vector<uint32_t> selected(seen);
    std::iota(selected.begin(), selected.end(), 0u);
    return selected;
}

// Throws unless a launch whose passes hold an index layer of its schedule is one a home chip runs: one
// home's steps from the stream's first position, its sources `lays` (the first the schedule's first index layer) and
// its other passes after the first layers that take the last source's entries, a step's rows whole compress jobs,
// the launch's rows (`launch_rows`: its steps' that are rows) all selecting
// every entry they see of every source, with no control but the source layer's own and none of the options a source
// layer has not run with (Engram's add with it on a load alone). An index layer past the schedule's last source
// selects again in that source's entries: under the select-all rule every one its row sees, as the layers between
// take them, and no chain scans for it. A later position needs selections or entries that no launch
// makes on a home chip; a later step's rows read each source's entries of the steps before, which a walk's every
// source run leaves in its own lay.
static void dsv41_pf_require_source(const Dsv41PfPassBench &bench, const Dsv41PfSourceLay &first,
                                    const std::vector<Dsv41PfSourceLay> &lays, uint32_t position, uint32_t rows,
                                    uint32_t launch_rows) {
    const bool plain = bench.homes.size() == 1u && (position == 0u || bench.state) &&
                       (bench.control == 0u || dsv41_pf_source_control(bench.control) || bench.control == 69u ||
                        bench.control == 70u) &&
                       !dsv41_pf_host_picks(bench) && !bench.unit_teams && !bench.unit_rows && !bench.dot_members &&
                       !bench.fronts && !dsv41_bench_one_slot && (dsv41_pf_engram_text().empty() || bench.load);
    if (!dsv41_bench_compresses(first.run) || !plain || rows % TT_DSV41_PF_JOB_ROWS) {
        throw std::runtime_error(
            "prefill pass: pass " + std::to_string(first.run) +
            " is the schedule's first index layer: a launch with a source layer is one home chip's steps from "
            "position 0 or a laid state's (--state-in) whose first index layer is a source, of whole compress jobs' "
            "rows a step, with no control "
            "but 61, 63 and 69, no --hot, --picks, --unit-teams, --unit-rows, --dot-members, --slots or --fronts, and "
            "--engram on "
            "a "
            "load alone (a later "
            "position needs the home chip's cache below the launch, which no launch fills)");
    }
    for (const Dsv41PfSourceLay &lay : lays) {
        const uint32_t seen = (position + launch_rows) / lay.ratio;
        if (!dsv41_pf_selects_all(seen) && !dsv41_pf_stand_in(bench, lay.ratio, seen)) {
            throw std::runtime_error(
                dsv41_pf_past_select_all(position + launch_rows - 1u, seen, lay.run) + "; a launch that reaches pass " +
                std::to_string(lay.run) + ", a source at ratio " + std::to_string(lay.ratio) + ", runs " +
                std::to_string(TT_DSV41_PF_ROW_KEYS * lay.ratio) +
                " rows at most from position 0, on a load a prompt of " +
                std::to_string(TT_DSV41_PF_ROW_KEYS * lay.ratio + 1u) + " ids at most (its ids but the last)");
        }
    }
}

// The proxies' pass `pass` of the launch on `chains`, a run from `position`: its FFN site (the start's of the rows x,
// [global row][TT_DSV41_DIM], or the FFN half of the rows the pass `before` leaves), the dense stages of its x_attn
// with the next layer's sections at the rows' positions' RoPE of the pass's table (dsv41_bench_rope: plain at a
// window layer), the home chip's rows on what they make under the merges' `sinks`, and the attention site on their
// y. `earlier` is the pass of the stream's step before, whose strip's entries lie below the run
// (dsv41_pf_pass_strip) and whose made entries and state ring the run's follow (dsv41_pf_pass_made); without it the
// bench's stream's. At a pass whose compressors run the run's entries are made
// of the rows' compressor columns (dsv41_pf_pass_made) and each row selects every one it sees (dsv41_pf_selects); at
// a pass past the window layers that makes none the rows select those same entries, which `before` holds. `are`: the
// run's rows that are rows, its first (a part step's, dsv41_pf_step_rows): a run row past them is none, which keeps
// its token and its place in every stage of the chains, takes no rank (dsv41_pf_ffn_expected) and has an o of zeros,
// its repacker's (pf_o_none); the home chip makes nothing of it. `cached`: a row's selections are staged as the
// cache's gather stages them, in their own order; from DRAM (--entries dram) in decode's gather's slots.
static Dsv41PfPassExpected dsv41_pf_pass_expected(const Dsv41Sources &sources, const Dsv41Step &step,
                                                  const std::vector<uint32_t> &chains, const std::vector<uint16_t> &x,
                                                  uint32_t position, uint32_t are, const std::vector<uint32_t> &sinks,
                                                  uint32_t pass, const Dsv41PfPassExpected *before,
                                                  const std::vector<std::vector<uint16_t>> *placed,
                                                  const Dsv41PfPassExpected *earlier, bool cached) {
    constexpr uint32_t places = TT_DSV41_BLOCK_CHIPS, streams = TT_DSV41_MHC_STREAMS * TT_DSV41_DIM,
                       q_values = TT_DSV41_SHARED_TILES * 16u, columns = TT_DSV41_Q_B_JOBS * q_values,
                       jobs = TT_DSV41_QKV_Q_A_JOBS, exps = TT_DSV41_Q_PIECE_EXPS,
                       site_chunks = TT_DSV41_DIM / TT_DSV41_MHC_COLS;
    static_assert(TT_DSV41_WO_A_K_TILES * 16u == columns, "a place's o piece is wo_a's K of the place");
    const uint32_t rows = uint32_t(chains.size()) * dsv41_shape(dsv41_pf_tops_users).block_rows;
    const std::array<std::vector<float>, TT_DSV41_SITES> &norms = sources.tables.at(pass).norms;
    const Dsv41SiteSets &sites = dsv41_pass_sites(sources, pass);
    const Dsv41Sections sections = sources.sections(pass + 1u);
    Dsv41PfPassExpected e{std::vector<uint8_t>(size_t(rows) * TT_DSV41_ROW_BYTES),
                          std::vector<uint16_t>(size_t(rows) * places * TT_DSV41_Q_A_CHUNKS * 16u),
                          std::vector<uint16_t>(size_t(rows) * TT_DSV41_HEAD_DIM),
                          std::vector<uint16_t>(size_t(rows) * places * columns),
                          std::vector<float>(size_t(rows) * places),
                          std::vector<uint32_t>(rows),
                          dsv41_pf_pass_strip(position, rows, pass, earlier ? &earlier->strip : nullptr),
                          std::vector<std::vector<uint8_t>>(rows),
                          std::vector<uint16_t>(size_t(rows) * places * TT_DSV41_WO_A_JOBS * q_values),
                          std::vector<uint32_t>(size_t(rows) * TT_DSV41_WO_B_CHAINS * TT_DSV41_DIM),
                          std::vector<float>(size_t(rows) * streams),
                          std::vector<float>(size_t(rows) * streams),
                          std::vector<TtDsv41MhcMix>(rows),
                          std::vector<uint8_t>(size_t(rows) * TT_DSV41_ROW_BYTES),
                          std::vector<float>(size_t(rows) * places)};
    e.x_squares.resize(size_t(rows) * places);
    const Dsv41Rope rope_kind = dsv41_bench_rope(pass);
    // A row past the window layers attends the entries it selects too.
    const bool selects = !dsv41_bench_window(pass);
    std::vector<float> xw(size_t(rows) * TT_DSV41_DIM);
    if (before) {
        dsv41_pf_ffn_expected(sources, step, chains, pass, are, *before, placed, e, xw);
    } else {
        dsv41_pf_start_expected(sources, step, chains, x, e, xw);
    }
    std::vector<uint16_t> values(size_t(rows) * TT_DSV41_DIM);
    std::vector<float> rope(size_t(rows) * q_values);
    host_parallel(rows, [&](size_t i) {
        e.mix[i] = dsv41_ffn_mix_expected(&e.summed[i * streams], sites.hc_slots[TT_DSV41_SITE_ATTENTION],
                                          sites.params[TT_DSV41_SITE_ATTENTION]);
        dsv41_pack_row(&xw[i * TT_DSV41_DIM], &e.x_attn[i * TT_DSV41_ROW_BYTES]);
        dsv41_row_values(&e.x_attn[i * TT_DSV41_ROW_BYTES], &values[i * TT_DSV41_DIM]);
        dsv41_rope_table_row(&rope[i * q_values], 1u, 0u, rope_kind, dsv41_pf_chain_position(position, uint32_t(i)));
    });
    std::vector<float> squares(size_t(rows) * places * jobs);
    std::vector<uint32_t> index_w(size_t(rows) * places * TT_DSV41_INDEX_CHIP_HEADS);
    std::vector<uint16_t> compress(size_t(rows) * places * TT_DSV41_COMPRESS_JOBS * TT_DSV41_KV_CHUNKS * 16u);
    dsv41_qkv_expected(sections, dsv41_bench_row_tables(pass).q_norm.data(), rows, values.data(), e.q_a.data(),
                       e.kv.data(), squares.data(), index_w.data(), compress.data());
    dsv41_q_b_expected(sections, rows, e.q_a.data(), rope.data(), e.q.data());
    // A layer that makes no entries reuses the launch's source's, as the pass before holds them.
    const bool makes = selects && dsv41_bench_compresses(pass);
    if (selects && !makes && (!before || before->made.entries.empty())) {
        throw std::runtime_error("prefill pass: pass " + std::to_string(pass) +
                                 " is past the schedule's window layers and makes no entries, and no pass of the "
                                 "launch before it made any: its rows would select a source's entries of an "
                                 "earlier layer, which a launch's home chip does not hold for them");
    }
    std::vector<std::vector<uint32_t>> &selected = e.selected;
    selected.resize(rows);
    e.stand_in.resize(rows);
    if (makes) {
        e.made =
            dsv41_pf_pass_made(position, rows, are, pass, compress, e.x_squares, earlier ? &earlier->made : nullptr);
    }
    if (selects && !makes) {
        e.made = before->made;
    }
    // A row past the select-all rule (the schedule's last source's, or any source's of a launch from a laid state:
    // dsv41_pf_require_source refuses another): the scan's selections at an index layer
    // (every candidate block kept: dsv41_pf_stand_in), the last index layer's at a layer that reuses them.
    const auto past_rule = [&](uint32_t i) {
        return e.made.ratio != 0u && e.made.first == 0u &&
               !dsv41_pf_selects_all(e.made.seen(dsv41_pf_chain_position(position, i)));
    };
    for (uint32_t i = 0; selects && i < are; ++i) {
        e.stand_in[i] = past_rule(i) ? 1u : 0u;
        if (!e.stand_in[i]) {
            selected[i] = dsv41_pf_selects(e.made, dsv41_pf_chain_position(position, i), pass);
        }
    }
    const bool scored = dsv41_bench_indexed(pass) && std::count(e.stand_in.begin(), e.stand_in.end(), uint8_t(1));
    const std::vector<uint8_t> index_q =
        scored ? dsv41_index_q_expected(sections, rows, e.q_a.data(), rope.data()) : std::vector<uint8_t>{};
    static_assert(TT_DSV41_INDEX_HEADS == places * TT_DSV41_INDEX_CHIP_HEADS);
    host_parallel(selects ? are : 0u, [&](size_t i) {
        if (!e.stand_in[i]) {
            return;
        }
        if (!scored) {
            selected[i] = before->selected.at(i);
            return;
        }
        const size_t row_q = index_q.size() / rows;
        selected[i] = dsv41_pf_stand_in_selects({&index_q[i * row_q], row_q}, &index_w[i * TT_DSV41_INDEX_HEADS],
                                                e.made.seen(dsv41_pf_chain_position(position, uint32_t(i))),
                                                e.made.stream_keys.data());
    });
    for (uint32_t i = 0; selects && i < are; ++i) {
        e.selecting += selected[i].empty() ? 0u : 1u;
        e.selections += uint32_t(selected[i].size());
    }
    if (scored) {
        e.index_q = index_q;
        e.index_w = index_w;
    }
    // The run's own entries: each row's kv as its pieces carry it, under the layer's kv_norm and its RoPE table.
    e.strip.kv_norm = dsv41_bench_row_tables(pass).kv_norm;
    host_parallel(rows, [&](size_t i) {
        const uint32_t p = dsv41_pf_chain_position(position, uint32_t(i));
        const uint16_t *kv = &e.kv[i * TT_DSV41_HEAD_DIM];
        std::vector<uint8_t> &block = e.strip.kv[p - e.strip.first];
        for (uint32_t c = 0; c < TT_DSV41_ATTN_CHUNKS; ++c) {
            dsv41_bfp8_pack16(&kv[c * 16u], &block[c], &block[TT_DSV41_ATTN_CHUNKS + c * 16u]);
        }
        e.strip.entries[p - e.strip.first] = dsv41_window_entry_expected(
            kv, e.strip.kv_norm.data(), dsv41_merge_rope_rows(dsv41_merge_rope(rope_kind, p)).data());
        e.scales[i] = dsv41_row_scale_expected(&squares[i * places * jobs]);
        for (uint32_t place = 0; place < places; ++place) {
            const float *s = &squares[(i * places + place) * jobs];
            e.q_squares[i * places + place] = std::accumulate(s + 1, s + jobs, s[0], rv32f_add_value);
        }
    });
    // Each place's o piece as wo_a's K of the place: its datums' values under their exponents.
    std::vector<uint16_t> o_values(size_t(rows) * places * columns);
    const auto merged = [&](size_t i) {
        const Dsv41PfRow row{dsv41_pf_chain_position(position, uint32_t(i)), 0u, e.scales[i], selected[i], rope_kind};
        return dsv41_pf_row_merged(
            row,
            dsv41_pf_row_partials(row, {dsv41_unit_q_expected(&e.q[i * places * columns])}, e.strip, cached, e.made),
            sinks);
    };
    host_parallel(rows, [&](size_t i) {
        e.o[i] = i < are ? merged(i) : std::vector<uint8_t>(places * TT_DSV41_MERGE_OUT_BYTES);
        for (uint32_t at = 0; at < places * exps; ++at) {
            const uint8_t *piece = e.o[i].data() + at / exps * TT_DSV41_MERGE_OUT_BYTES;
            for (uint32_t v = 0; v < 16u; ++v) {
                o_values[(i * places * exps + at) * 16u + v] =
                    dsv41_bfp8_value(piece[at % exps], piece[exps + at % exps * 16u + v]);
            }
        }
    });
    std::vector<float> y(size_t(rows) * TT_DSV41_DIM);
    dsv41_wo_a_expected(sections, rows, o_values.data(), e.wo_a.data());
    dsv41_wo_b_expected(sections, rows, e.wo_a.data(), e.wo_b.data(), y.data());
    host_parallel(rows, [&](size_t i) {
        std::vector<float> xw_next(TT_DSV41_DIM), xsq(site_chunks);
        std::copy_n(&e.summed[i * streams], streams, &e.streams[i * streams]);
        dsv41_site_expected(norms[TT_DSV41_SITE_ATTENTION].data(), e.mix[i], &e.streams[i * streams],
                            &y[i * TT_DSV41_DIM], xw_next.data(), xsq.data());
        dsv41_pack_row(xw_next.data(), &e.next[i * TT_DSV41_ROW_BYTES]);
        dsv41_place_squares_expected(xsq.data(), &e.squares[i * places]);
    });
    return e;
}

// A maker's pass `pass` of a step's `rows` rows from `position` (Dsv41PfMake), in the proxy's pass's place: what a
// launch's lay takes of dsv41_pf_pass_expected that the positions and the schedule's rule alone give, and no value of
// the model. A source layer's entries by their count (the stream's from its first, those the step's `are` rows that
// are rows complete at its ratio; a layer past it reuses them, `before`'s), and the rows past the
// select-all rule at a ratio-1 source, whose selections are the launch's scan's. With `earlier`, a laid state's pass
// below the launch (dsv41_pf_state_passes): the ring below the run is the state's, a source's entries are those
// past the state's (Dsv41PfMade first), and the rows past the rule at either ratio take their scans' selections
// (dsv41_pf_stand_in).
static Dsv41PfPassExpected dsv41_pf_pass_listed(uint32_t position, uint32_t rows, uint32_t are, uint32_t pass,
                                                const Dsv41PfPassExpected *before, const Dsv41PfPassExpected *earlier) {
    Dsv41PfPassExpected e;
    e.selected.resize(rows);
    e.stand_in.resize(rows);
    if (earlier) {
        e.strip = earlier->strip;
    }
    if (dsv41_bench_window(pass)) {
        return e;
    }
    const bool makes = dsv41_bench_compresses(pass);
    if (!makes && (before == nullptr || before->made.ratio == 0u)) {
        throw std::runtime_error("prefill make: pass " + std::to_string(pass) +
                                 " is past the schedule's window layers and makes no entries, and no pass of the "
                                 "launch before it made any");
    }
    if (!makes) {
        e.made.ratio = before->made.ratio;
        e.made.first = before->made.first;
        e.made.entries.resize(before->made.entries.size());
    }
    if (makes) {
        e.made.ratio = dsv41_source_ratio(dsv41_bench_source(pass));
        e.made.first = earlier ? earlier->made.end() : 0u;
        e.made.entries.resize((position + are) / e.made.ratio - e.made.first);
    }
    for (uint32_t i = 0; i < are; ++i) {
        const uint32_t at = dsv41_pf_chain_position(position, i), seen = e.made.seen(at);
        e.stand_in[i] = (e.made.ratio == 1u || earlier) && !dsv41_pf_selects_all(seen) ? 1u : 0u;
        if (!e.stand_in[i] && !dsv41_pf_selects_all(seen)) {
            throw std::runtime_error(dsv41_pf_past_select_all(at, seen, pass));
        }
    }
    return e;
}

// A chain chip's repacker of the rows whose home is place `place`'s group `group`: its tile, and the group's rows'
// first block row.
struct Dsv41PfRepacker {
    size_t chip;
    uint32_t coord, first, rows;
};
static Dsv41PfRepacker dsv41_pf_repacker(const Dsv41Step &step, size_t chip, uint32_t place, uint32_t group) {
    const Dsv41Shape shape = dsv41_shape(dsv41_pf_tops_users);
    const Dsv41MoePlan &plan = step.chips[chip].plan;
    for (const Dsv41SharedRole &r : dsv41_shared_roles(plan, dsv41_pf_tops_users)) {
        if (r.role == TT_DSV41_SHARED_REPACK && r.index == place * shape.place_groups + group) {
            return {chip, plan.members[r.at].coord,
                    dsv41_chip_block_row(shape, place, dsv41_repack_group_first(shape, group)),
                    dsv41_repack_group_rows(shape, group)};
        }
    }
    throw std::runtime_error("prefill pass: chip " + std::to_string(chip) + " has no repacker of place " +
                             std::to_string(place) + "'s group " + std::to_string(group));
}

// The chains' repackers that wait for a layer's o, read once a launch has stopped. A repacker has sent a layer's q
// pieces once its q, its kv, its sums of squares and its team's pass before are in (the waits of its q repack,
// dsv41_shared_run), and then waits until every o flag of its group's rows holds the layer's wave (dsv41_o_in). The
// flags lie in its lent window, in the member's second hidden block: a pass of its team whose unit holds more than a
// token block's rows writes over them, so a flag that came before such a pass reads as the pass left it.
struct Dsv41PfOWait {
    size_t chip;
    uint32_t team, member, layer;
    // Of its group's rows' o flags: those that hold the layer's wave, those that hold an earlier layer's of the
    // launch (the layer's o has not come), those that read 0, and the others' words.
    uint32_t in, earlier, zero;
    std::vector<uint32_t> others;
};
static std::vector<Dsv41PfOWait> dsv41_pf_o_waits(TtSimApi &api, const Dsv41Step &step,
                                                  const std::vector<size_t> &chips, uint32_t nonce,
                                                  uint32_t first_layer, uint32_t passes) {
    constexpr uint32_t users = dsv41_pf_tops_users;
    const Dsv41Shape shape = dsv41_shape(users);
    std::vector<Dsv41PfOWait> waits;
    for (size_t chip : chips) {
        const Dsv41MoePlan &plan = step.chips[chip].plan;
        for (const Dsv41SharedRole &r : dsv41_shared_roles(plan, users)) {
            if (r.role != TT_DSV41_SHARED_REPACK) {
                continue;
            }
            const uint32_t coord = plan.members[r.at].coord, group = r.index % shape.place_groups;
            const uint32_t n = dsv41_repack_group_rows(shape, group), slot = dsv41_repack_group_slot(shape, group);
            uint32_t kv = 0, sent = 0, count = 0;
            read_tile_bytes(api, chip, coord, TT_DSV41_REPACK_KV_FLAG_ADDR, &kv, 4u);
            // The wave its window is on is its kv flag's: its slot's of a pair of the layer.
            const uint32_t layer = (dsv41_wave_of(nonce, kv).layer - nonce) & TT_NONCE_COUNT_MASK,
                           w = dsv41_wave_of(nonce, kv).wave;
            const uint32_t wave = dsv41_wave_nonce(nonce, tt_nonce_add(nonce, layer), w);
            if (layer < first_layer || layer >= first_layer + passes || dsv41_wave_slot(shape, w) != slot ||
                kv != wave) {
                continue;
            }
            const uint32_t ordinal = layer - first_layer + 1u;
            read_tile_bytes(api, chip, coord, TT_DSV41_MOE_SENT_ADDR, &sent, 4u);
            read_tile_bytes(api, chip, coord, dsv41_count(0u), &count, 4u);
            bool q_sent = !tt_nonce_before(sent, tt_nonce_add(nonce, ordinal - 1u)) &&
                          count >= TT_DSV41_Q_JOBS * dsv41_slot_waves(shape, shape.waves, ordinal, w);
            for (uint32_t j = 0; j < TT_DSV41_QKV_Q_A_JOBS; ++j) {
                uint32_t squares = 0;
                read_tile_bytes(api, chip, coord, dsv41_repack_squares_flag(j), &squares, 4u);
                q_sent = q_sent && squares == wave;
            }
            // The group's rows' o flags, then its sections' flag: the wave once its o is repacked.
            std::vector<uint32_t> flags(size_t(n + 1u) * 4u);
            read_tile_bytes(api, chip, coord, dsv41_repack_o_flag(0u), flags.data(), flags.size() * 4u);
            if (!q_sent || flags[4u * n] == wave) {
                continue;
            }
            Dsv41PfOWait wait{chip, r.at / plan.team, r.at % plan.team, layer, 0u, 0u, 0u, {}};
            for (uint32_t row = 0; row < n; ++row) {
                const uint32_t flag = flags[4u * row];
                const Dsv41LayerWave held = dsv41_wave_of(nonce, flag);
                const uint32_t of = (held.layer - nonce) & TT_NONCE_COUNT_MASK;
                const bool earlier = of >= first_layer && of < layer && dsv41_wave_slot(shape, held.wave) == slot &&
                                     flag == dsv41_wave_nonce(nonce, tt_nonce_add(nonce, of), held.wave);
                wait.in += flag == wave;
                wait.earlier += earlier;
                wait.zero += flag == 0u;
                if (flag != wave && flag != 0u && !earlier) {
                    wait.others.push_back(flag);
                }
            }
            waits.push_back(std::move(wait));
        }
    }
    return waits;
}

// dsv41_pf_o_waits as a stopped launch's report, a line a chip and layer; none when no repacker waits.
static std::string dsv41_pf_o_waits_report(const std::vector<Dsv41PfOWait> &waits) {
    std::string report =
        waits.empty()
            ? ""
            : "\n  repackers that have sent a layer's q and wait for its o (their o flags lie in the member's "
              "second hidden block, which a pass of its team writes when its unit holds over " +
                  std::to_string(TT_EP32_TOKEN_BLOCK) + " rows):";
    for (size_t i = 0; i < waits.size();) {
        size_t end = i;
        uint32_t in = 0, earlier = 0, zero = 0;
        std::string members, others;
        size_t other = 0;
        for (; end < waits.size() && waits[end].chip == waits[i].chip && waits[end].layer == waits[i].layer; ++end) {
            const Dsv41PfOWait &w = waits[end];
            members += (end > i ? " " : "") + std::to_string(w.team) + "." + std::to_string(w.member);
            in += w.in;
            earlier += w.earlier;
            zero += w.zero;
            for (uint32_t word : w.others) {
                char text[16];
                std::snprintf(text, sizeof(text), "%s0x%08x", other ? " " : "", word);
                others += other < 4u ? text : "";
                ++other;
            }
        }
        report += "\n  chip " + std::to_string(waits[i].chip) + ", layer " + std::to_string(waits[i].layer) + ": " +
                  std::to_string(end - i) + " repackers (team.member " + members + "); of their rows' o flags " +
                  std::to_string(in) + " hold the layer's wave, " + std::to_string(earlier) + " an earlier layer's, " +
                  std::to_string(zero) + " read 0 and " + std::to_string(other) + " another word" +
                  (other ? " (" + others + (other > 4u ? " ..." : "") + ")" : "");
        i = end;
    }
    return report;
}

// A stopped launch's repackers that have not sent layer `layer`'s q, a line a chain chip of `chips` that has one,
// by the words a q repack waits on (dsv41_shared_run): those whose kv flag holds the layer's wave, each by its
// team's layer sent, its count of q jobs done and its q_a jobs' sums of squares that hold the wave, against what
// the repack needs; and those whose kv flag holds another word, by the layer and wave it names.
static std::string dsv41_pf_q_waits_report(TtSimApi &api, const Dsv41Step &step, const std::vector<size_t> &chips,
                                           uint32_t nonce, uint32_t first_layer, uint32_t layer) {
    constexpr uint32_t users = dsv41_pf_tops_users;
    const Dsv41Shape shape = dsv41_role_shape(TT_DSV41_SHARED_REPACK, users);
    const uint32_t ordinal = layer - first_layer + 1u;
    std::string report;
    for (size_t chip : chips) {
        const Dsv41MoePlan &plan = step.chips[chip].plan;
        std::string waits;
        for (const Dsv41SharedRole &r : dsv41_shared_roles(plan, users)) {
            if (r.role != TT_DSV41_SHARED_REPACK) {
                continue;
            }
            const uint32_t coord = plan.members[r.at].coord,
                           slot = dsv41_repack_group_slot(shape, r.index % shape.place_groups);
            uint32_t kv = 0, sent = 0, count = 0, squares_in = 0;
            read_tile_bytes(api, chip, coord, TT_DSV41_REPACK_KV_FLAG_ADDR, &kv, 4u);
            read_tile_bytes(api, chip, coord, TT_DSV41_MOE_SENT_ADDR, &sent, 4u);
            read_tile_bytes(api, chip, coord, dsv41_count(0u), &count, 4u);
            const Dsv41LayerWave held = dsv41_wave_of(nonce, kv);
            const uint32_t held_layer = (held.layer - nonce) & TT_NONCE_COUNT_MASK,
                           need = TT_DSV41_Q_JOBS * dsv41_slot_waves(shape, shape.waves, ordinal, held.wave);
            const bool at_layer = held_layer == layer && dsv41_wave_slot(shape, held.wave) == slot &&
                                  kv == dsv41_wave_nonce(nonce, tt_nonce_add(nonce, layer), held.wave);
            for (uint32_t j = 0; j < TT_DSV41_QKV_Q_A_JOBS; ++j) {
                uint32_t squares = 0;
                read_tile_bytes(api, chip, coord, dsv41_repack_squares_flag(j), &squares, 4u);
                squares_in += squares == kv;
            }
            const bool sent_in = !tt_nonce_before(sent, tt_nonce_add(nonce, ordinal - 1u));
            if (at_layer && sent_in && count >= need && squares_in == TT_DSV41_QKV_Q_A_JOBS) {
                continue;
            }
            const std::string name = std::to_string(r.at / plan.team) + "." + std::to_string(r.at % plan.team),
                              team_sent = std::to_string((sent - nonce) & TT_NONCE_COUNT_MASK);
            waits += at_layer ? " " + name + " (layer sent " + team_sent + " of " + std::to_string(ordinal - 1u) +
                                    ", q jobs " + std::to_string(count) + " of " + std::to_string(need) + ", squares " +
                                    std::to_string(squares_in) + " of " + std::to_string(TT_DSV41_QKV_Q_A_JOBS) + ")"
                              : " " + name + " (kv flag at layer " + std::to_string(held_layer) + " wave " +
                                    std::to_string(held.wave) + ", layer sent " + team_sent + ")";
        }
        if (!waits.empty()) {
            report += "\n  chip " + std::to_string(chip) + "'s repackers (team.member) that have not sent layer " +
                      std::to_string(layer) + "'s q:" + waits;
        }
    }
    return report;
}

// A stopped launch's later fronts under the pipelined front by the words a later slot's casts wait on, in the
// caster's order (dsv41_shared_run), a line the chain chips of `chips` that read the same; nothing of a launch
// without it. Of layer `layer`'s last front slot: the chip's place's router tile's counts of each slot's q_b jobs
// done against the front credit's count, router tile 0's counts of each half's tiles free against the half's
// rectangle's, the slot's q_a pieces' flags at the chip's router tiles, the slot's casters by the wave they last cast
// (their role's word) and by the word they last polled (their stage's first), and the slot's first q_b job's member's
// go word and q_b x flags, each word against the slot's wave of the layer.
static std::string dsv41_pf_fronts_report(TtSimApi &api, const Dsv41Step &step, const std::vector<size_t> &chips,
                                          uint32_t nonce, uint32_t first_layer, uint32_t layer) {
    constexpr uint32_t users = dsv41_pf_tops_users, places = TT_DSV41_BLOCK_CHIPS;
    const Dsv41Shape front = dsv41_role_shape(TT_DSV41_SHARED_CAST, users);
    if (front.slots == dsv41_shape(users).slots) {
        return {};
    }
    const uint32_t slot = front.slots - 1u, ordinal = layer - first_layer + 1u;
    const uint32_t wave = dsv41_wave_nonce(nonce, tt_nonce_add(nonce, layer), dsv41_pair_wave(front, 0u, slot));
    const uint32_t credit =
        TT_DSV41_Q_B_ROLE_JOBS * dsv41_slot_waves(front, front.waves, ordinal, dsv41_pair_wave(front, 0u, slot - 1u));
    const auto hex = [](uint32_t v) {
        char text[16];
        std::snprintf(text, sizeof(text), "%08x", v);
        return std::string(text);
    };
    const auto word = [&](uint32_t v) { return v == wave ? std::string("the wave") : hex(v); };
    const auto by_word = [&](const std::vector<uint32_t> &words) {
        std::map<uint32_t, uint32_t> counts;
        for (uint32_t w : words) {
            ++counts[w];
        }
        std::string s;
        for (const auto &[w, n] : counts) {
            s += (s.empty() ? "" : ", ") + word(w) + " x " + std::to_string(n);
        }
        return s;
    };
    std::map<std::string, std::vector<uint32_t>> lines;
    for (size_t chip : chips) {
        const Dsv41StepChip &c = step.chips[chip];
        const uint32_t own = c.routers[step.places[chip] % places];
        uint32_t done[8] = {}, ready[8] = {};
        read_tile_bytes(api, chip, own, TT_DSV41_ROUTER_Q_B_DONE_ADDR, done, sizeof(done));
        read_tile_bytes(api, chip, c.routers[0], TT_DSV41_ROUTER_READY_ADDR, ready, sizeof(ready));
        std::vector<uint32_t> q_a, cast, polled, x;
        for (uint32_t q = 0; q < places; ++q) {
            uint32_t flags[4u * TT_DSV41_Q_A_PIECES];
            read_tile_bytes(api, chip, c.routers[q], TT_DSV41_ROUTER_Q_A_FLAGS_ADDR + slot * TT_DSV41_Q_A_PIECES * 16u,
                            flags, sizeof(flags));
            for (uint32_t k = 0; k < TT_DSV41_Q_A_PIECES; ++k) {
                q_a.push_back(flags[4u * k]);
            }
        }
        std::string q_b = "none";
        for (const Dsv41SharedRole &r : dsv41_shared_roles(c.plan, users)) {
            const uint32_t coord = c.plan.members[r.at].coord;
            if (r.role == TT_DSV41_SHARED_CAST && r.index / places == slot) {
                uint32_t last = 0, stage = 0;
                read_tile_bytes(api, chip, coord, dsv41_shared_word(TT_DSV41_SHARED_CAST), &last, 4u);
                read_tile_bytes(api, chip, coord, TT_DSV41_MOE_SHARED_STAGE_ADDR, &stage, 4u);
                cast.push_back(last);
                polled.push_back(stage);
            }
            if (r.role == TT_DSV41_SHARED_Q_B && r.index == slot * TT_DSV41_Q_B_ROLE_JOBS) {
                uint32_t flags[4u * (places + 1u)];
                read_tile_bytes(api, chip, coord, TT_DSV41_MOE_Q_B_X_FLAGS_ADDR, flags, sizeof(flags));
                for (uint32_t q = 0; q < places; ++q) {
                    x.push_back(flags[4u * q]);
                }
                q_b = "member " + std::to_string(r.at / c.plan.team) + "." + std::to_string(r.at % c.plan.team) +
                      " go " + word(flags[4u * places]) + ", q_b x flags " + by_word(x);
            }
        }
        lines[" q_b jobs done " + std::to_string(done[0]) + ", " + std::to_string(done[4]) + " (slot " +
              std::to_string(slot) + "'s casts wait slot " + std::to_string(slot - 1u) + "'s " +
              std::to_string(credit) + "); tiles free by half " + std::to_string(ready[0]) + " of " +
              std::to_string(c.plan.halves[0].second) + ", " + std::to_string(ready[4]) + " of " +
              std::to_string(c.plan.halves[1].second) + " a window, window " + std::to_string(ordinal) +
              "; q_a flags " + by_word(q_a) + "; its casters' last wave cast " + by_word(cast) + ", last word polled " +
              by_word(polled) + "; its first q_b job's " + q_b]
            .push_back(uint32_t(chip));
    }
    std::string report = "\n  the pipelined front's slot " + std::to_string(slot) + " of layer " +
                         std::to_string(layer) + " by its casts' waits in order (the wave is " + hex(wave) + "):";
    for (const auto &[line, of] : lines) {
        report += "\n  chips " + dsv41_pf_listed(of) + ":" + line;
    }
    return report;
}

// What the launch's dealer waits for: of the launch's rows over its steps and runs (`rows`) those whose q pieces it
// has seen flagged, in order (its count, `row`), the step, the run of the step, the slot and the layer of the first
// row past them by its gate (`run`'s gates), and that row's places whose piece's flag line does not hold the layer;
// and the home chip's hubs that failed (a lander that refused a piece).
struct Dsv41PfQLacking {
    uint32_t row, rows, step, run, slot, layer;
    std::vector<uint32_t> places;
    std::string hubs;
};
// The rows of a home's launch below launch row `row` that are rows (dsv41_pf_row_none): the steps before the last's
// whole, the last step's runs' first last_rows each, as the dealer's gate and its deals walk them (a run's last row
// that is one, then the next run's first).
static uint32_t dsv41_pf_rows_below(const Dsv41PfHomeRun &run, uint32_t row) {
    const uint32_t whole = dsv41_pf_launch_row(run.rows, (run.steps - 1u) * run.runs, 0u);
    if (row <= whole) {
        return row;
    }
    const uint32_t in = row - whole;
    return whole + in / run.rows * run.last_rows + std::min(in % run.rows, run.last_rows);
}
// Launch row `row` by a home's run as its dealer's gate walks the rows (pf_deal_q_rows): the launch's runs in turn,
// a step's runs under the step's nonces.
static Dsv41PfQLacking dsv41_pf_q_row_at(const Dsv41PfHomeRun &run, uint32_t row) {
    const uint32_t launch_run = dsv41_pf_row_run(run.rows, row),
                   slot = dsv41_pf_run_slot(dsv41_pf_group_slots(run.group), launch_run);
    const TtDsv41PfStepRun at = dsv41_pf_step_run(run.runs, launch_run);
    return {row,     dsv41_pf_launch_row(run.rows, run.runs * run.steps, 0u),
            at.step, at.run,
            slot,    tt_nonce_add(run.gates[slot].layer, dsv41_pf_run_count(run.runs, launch_run) - slot),
            {},      {}};
}
// A stopped launch's home's words of it: a walk's step named, the run and the layer the step's; the rows counted are
// those that are rows (dsv41_pf_rows_below), a part step's said.
static std::string dsv41_pf_q_lacking_words(const Dsv41PfQLacking &lacking, const Dsv41PfHomeRun &run) {
    const bool walked = run.steps > 1u, part = run.last_rows != run.rows;
    const std::string seen =
        "the dealer has seen the q pieces of " + std::to_string(dsv41_pf_rows_below(run, lacking.row)) +
        " of the launch's " + std::to_string(dsv41_pf_rows_below(run, lacking.rows)) + " rows" +
        (walked ? " (" + std::to_string(run.steps) + " steps of " + std::to_string(run.runs * run.rows) + ")" : "") +
        (part ? " (a part step: its last step's runs hold " + std::to_string(run.last_rows) + " rows each)" : "") +
        " flagged in order and waits for ";
    if (lacking.row >= lacking.rows) {
        return seen + "none";
    }
    char waits[160];
    std::snprintf(waits, sizeof(waits), "run %u's row %u's (the %s's layer %u, its gate's layer nonce 0x%08x)",
                  lacking.run, lacking.row % run.rows, walked ? "step" : "launch", lacking.run + 1u, lacking.layer);
    return seen + (walked ? "step " + std::to_string(lacking.step) + "'s " : "") + waits + " of places " +
           dsv41_pf_listed(lacking.places);
}
static Dsv41PfQLacking dsv41_pf_q_lacking(TtSimApi &api, const Dsv41Step &step, size_t home,
                                          const Dsv41PfHomeRun &run) {
    const uint32_t dealer = step.chips[home].owners[TT_DSV41_DEALER];
    uint32_t seen = 0;
    read_tile_bytes(api, home, dealer, TT_DSV41_PF_DEAL_STATS_ADDR + 4u * TT_DSV41_PF_DEAL_STAT_Q_ROWS, &seen,
                    sizeof(seen));
    Dsv41PfQLacking lacking = dsv41_pf_q_row_at(run, seen);
    const bool waits = lacking.row < lacking.rows;
    std::array<std::array<uint32_t, 4>, TT_DSV41_BLOCK_CHIPS> flags{};
    if (waits) {
        read_tile_bytes(api, home, dealer,
                        dsv41_pf_deal_q_flag(
                            dsv41_pf_launch_row(run.rows, run.gates[lacking.slot].lines, lacking.row % run.rows), 0u),
                        flags.data(), sizeof(flags));
    }
    for (uint32_t p = 0; waits && p < TT_DSV41_BLOCK_CHIPS; ++p) {
        if (flags[p][0] != lacking.layer) {
            lacking.places.push_back(p);
        }
    }
    for (uint32_t hub : dsv41_pf_chip_hubs(step, home)) {
        TtEp32Result result{};
        read_tile_bytes(api, home, hub, TT_EP32_RESULT_ADDR, &result, sizeof(result));
        if (result.error != TT_EP32_ERROR_NONE) {
            lacking.hubs +=
                "; " + worker_name(home, hub) + " (a hub) failed with error " + std::to_string(result.error);
        }
    }
    return lacking;
}

// What a stopped launch's dealer waits for of a source run's entries, as its report's words: the launch
// rows its jobs' flags cover in order (the dealer's TT_DSV41_PF_DEAL_STAT_MADE_ROWS) and, of the first job lacking,
// its flag line on the dealer and its chain chip's scanner with what that holds: its job's line once it ran
// (TT_DSV41_COMPRESS_RAN_ADDR) and its 16 slabs' flags, the first that does not hold the layer named. With the
// words: whether a job lacks, its step's run and its job of that run, and whether its scanner ran it.
struct Dsv41PfMadeLacking {
    std::string words = {};
    bool lacks = false;
    uint32_t run = 0u, job = 0u;
    bool ran = false;
};
static Dsv41PfMadeLacking dsv41_pf_made_lacking(TtSimApi &api, const Dsv41Step &step, const Dsv41PfLaunchHome &of,
                                                const Dsv41PfHomeRun &run) {
    constexpr uint32_t users = dsv41_pf_tops_users;
    const uint32_t dealer = step.chips[of.chip].owners[TT_DSV41_DEALER];
    uint32_t made = 0;
    read_tile_bytes(api, of.chip, dealer, TT_DSV41_PF_DEAL_STATS_ADDR + 4u * TT_DSV41_PF_DEAL_STAT_MADE_ROWS, &made,
                    sizeof(made));
    const Dsv41PfQLacking at = dsv41_pf_q_row_at(run, made);
    if (at.row >= at.rows) {
        return {"; every job's entries of its source run are flagged"};
    }
    const uint32_t row = at.row % run.rows, job = row / TT_DSV41_PF_JOB_ROWS, rows = dsv41_shape(users).user_rows;
    const size_t chip = dsv41_pf_chain_chip(step, of.chains, row);
    const Dsv41MoePlan &plan = step.chips[chip].plan;
    const std::vector<Dsv41SharedRole> roles = dsv41_shared_roles(plan, users);
    const std::vector<uint32_t> scanners = dsv41_scanners(roles);
    const uint32_t user = dsv41_pf_chain_home(of.chains, row).row / rows,
                   scanner = plan.members[scanners[dsv41_compress_scanner(plan, roles, scanners, user)]].coord;
    TtDsv41PfJobFlag flag{};
    std::array<uint32_t, 4> ran{};
    std::array<std::array<uint32_t, 4>, TT_DSV41_COMPRESS_SLABS> slabs{};
    read_tile_bytes(api, of.chip, dealer, dsv41_pf_deal_job(job), &flag, sizeof(flag));
    read_tile_bytes(api, chip, scanner, TT_DSV41_COMPRESS_RAN_ADDR, ran.data(), sizeof(ran));
    read_tile_bytes(api, chip, scanner, dsv41_compress_slab_flag(rows, 0u, 0u), slabs.data(), sizeof(slabs));
    const auto lacks = [&](const std::array<uint32_t, 4> &slab) { return slab[0] != at.layer; };
    const size_t in = TT_DSV41_COMPRESS_SLABS - size_t(std::count_if(slabs.begin(), slabs.end(), lacks)),
                 first = size_t(std::find_if(slabs.begin(), slabs.end(), lacks) - slabs.begin());
    char words[256];
    std::snprintf(words, sizeof(words),
                  "; of the source run's entries its jobs' flags cover %u of the launch's rows in order and it waits "
                  "for job %u's (run rows %u to %u, layer nonce 0x%08x; its flag line holds 0x%08x): ",
                  at.row, job, job * TT_DSV41_PF_JOB_ROWS, job * TT_DSV41_PF_JOB_ROWS + TT_DSV41_PF_JOB_ROWS - 1u,
                  at.layer, flag.layer);
    const std::string held =
        ran[0] == at.layer
            ? "has run the job, " + std::to_string(ran[1]) + " entries, and its piece has not landed"
            : "has not run it (its job's line holds layer nonce " + std::to_string(ran[0]) +
                  "): " + std::to_string(in) + " of its " + std::to_string(TT_DSV41_COMPRESS_SLABS) + " slabs are in" +
                  (in == TT_DSV41_COMPRESS_SLABS
                       ? std::string()
                       : ", the first lacking place " + std::to_string(first / TT_DSV41_COMPRESS_JOBS) +
                             "'s column job " + std::to_string(first % TT_DSV41_COMPRESS_JOBS) + "'s");
    return {words + worker_name(chip, scanner) + " (chain chip " + std::to_string(chip) + "'s compressor scanner of " +
                "chip user " + std::to_string(user) + ") " + held,
            true, at.run, job, ran[0] == at.layer};
}

// Whether one of decode's checks, which throw on the first difference, finds one. A compare that cannot be made
// (std::logic_error, dsv41_pf_job_bytes) is no difference and passes through.
template<typename Check> static bool dsv41_pf_differs(const Check &check) {
    try {
        check();
    } catch (const std::runtime_error &) {
        return true;
    }
    return false;
}

// A slot's job's bytes as read for the compare of block row `row` (`at` in its slot's rows; `what` names the job):
// refused by name where the plan holds no such job, a half asked of a launch whose shape has fewer slots. The
// refusal is a std::logic_error, not a runtime_error: a stage's check counts a runtime_error as a row that differs
// (dsv41_pf_differs), and a compare asked of a shape it does not know must stop the bench instead.
static const std::vector<uint8_t> &dsv41_pf_job_bytes(const std::vector<uint8_t> &bytes, const std::string &what,
                                                      const Dsv41SpanRow &at, const Dsv41Shape &shape, uint32_t row) {
    if (bytes.empty()) {
        throw std::logic_error("prefill pass: the compare asks " + what + " of half " + std::to_string(at.span) +
                               " for block row " + std::to_string(row) + " (row " + std::to_string(at.row) + " of " +
                               std::to_string(at.rows) + " there), and the plan holds no such job: the launch has " +
                               std::to_string(shape.slots) + " slots in " + std::to_string(shape.pairs) + " pairs");
    }
    return bytes;
}

// The launch's last pass's stages compared where the chains' chips hold them after the launch, in the pass's order;
// the first two a pass past the start's alone (its FFN half: the experts' outputs in their rows' records, every rank,
// and the FFN site's partials and mix; the site's x is the pass's x_attn).
enum Dsv41PfChainStage : size_t {
    dsv41_pf_stage_ranks,
    dsv41_pf_stage_ffn,
    dsv41_pf_stage_x_attn,
    dsv41_pf_stage_q_a,
    dsv41_pf_stage_kv,
    dsv41_pf_stage_q,
    dsv41_pf_stage_wo_a,
    dsv41_pf_stage_wo_b,
    dsv41_pf_stage_streams,
    dsv41_pf_stage_mix,
    dsv41_pf_stage_squares,
    dsv41_pf_stage_next,
    dsv41_pf_chain_stages
};
constexpr std::array<const char *, dsv41_pf_chain_stages> dsv41_pf_chain_stage_names = {
    "the experts' outputs in their rows' records",
    "the FFN site's partials and mix",
    "x_attn (the FFN site's x) at the router tiles",
    "q_a at the router tiles",
    "kv at its jobs",
    "q at the q_b jobs",
    "wo_a at its jobs",
    "wo_b's chains' words",
    "the attention site's streams at the summers",
    "the attention site's partials and mix",
    "the places' sums of squares at the owners",
    "the next row at its owner"};
using Dsv41PfChainRows = std::array<std::vector<uint32_t>, dsv41_pf_chain_stages>;

// The run rows that differ from the proxy's pass `pass` (the launch's last, `e`) at each stage on the chains' chips,
// by the step bench's checks. Every chip of a chain holds every row of its block: the row's x_attn and q_a slices of
// every place (a router tile a place), its own place's kv, q, wo_a and wo_b of the row, and at its summers and owners
// its place's columns of the pass's sites and, past the start, of its ranks' outputs; a row's next row lies at its
// home's owner. The chips side by side, each read by one thread. A run row from `are` on is none
// (dsv41_pf_row_none): compared at every stage but its ranks' outputs, which no expert made. In a group of `group`
// cohorts the pass is the chains' (its layer dsv41_pf_group_layer), its rows' records its cohort's.
static Dsv41PfChainRows dsv41_pf_chains_differ(TtSimApi &api, const Dsv41Step &step, const Dsv41Sources &sources,
                                               const std::vector<uint32_t> &chains, const Dsv41PfPassExpected &e,
                                               uint32_t pass, uint32_t group, uint32_t are) {
    constexpr uint32_t users = dsv41_pf_tops_users, places = TT_DSV41_BLOCK_CHIPS,
                       q_values = TT_DSV41_SHARED_TILES * 16u, q_a_values = TT_DSV41_Q_A_CHUNKS * 16u,
                       kv_values = TT_DSV41_KV_CHUNKS * 16u, stream_values = TT_DSV41_MHC_STREAMS * TT_DSV41_DIM;
    // The chain's front stages (x_attn, q_a, kv, q) lie by its front roles' shape, wo_a and wo_b by the launch's own.
    const Dsv41Shape shape = dsv41_shape(users), front = dsv41_role_shape(TT_DSV41_SHARED_ATTN_HOLDER, users);
    const auto &site_slots = dsv41_pass_sites(sources, dsv41_pf_group_layer(group, pass)).hc_slots;
    const std::vector<std::vector<float>> &hc_slots = site_slots[TT_DSV41_SITE_ATTENTION];
    const uint32_t column_rows = dsv41_owner_column_rows(users);
    // A start has no FFN half: no rank and no FFN site of its own to compare.
    const uint32_t ranks = e.ranks.empty() ? 0u : TT_DSV41_TOP_K;
    const uint32_t ffn_partials = dsv41_bench_exchange(pass, TT_DSV41_SITE_FFN) % 2u,
                   attention_partials = dsv41_bench_exchange(pass, TT_DSV41_SITE_ATTENTION) % 2u;
    // After the pass's Engram add the owners' table holds the attention site's dots, the launch's exchange two on.
    const bool adds = dsv41_bench_engram(pass) != TT_DSV41_ENGRAM_MODULES;
    std::vector<std::array<std::set<uint32_t>, dsv41_pf_chain_stages>> differ(chains.size() * places);
    host_parallel(differ.size(), [&](size_t of_chip) {
        const uint32_t chain = uint32_t(of_chip / places), p = uint32_t(of_chip % places);
        const size_t chip = step.block_chips[chains[chain] * places + p];
        const Dsv41StepChip &c = step.chips[chip];
        const Dsv41Summers summers = dsv41_summers(c.plan, users);
        Dsv41StageReads reads{api, step, users, dsv41_prefill_image().lay};
        std::array<std::vector<uint8_t>, places> q_a;
        for (uint32_t q = 0; q < places; ++q) {
            q_a[q].resize(2u * TT_DSV41_ROUTER_Q_A_BYTES);
            read_tile_bytes(api, chip, c.routers[q], TT_DSV41_ROUTER_Q_A_ADDR, q_a[q].data(), q_a[q].size());
        }
        for (uint32_t row = 0; row < shape.block_rows; ++row) {
            const uint32_t i = chain * shape.block_rows + row, g = dsv41_pf_chain_user(step, chains, i);
            const size_t at = size_t(i) * places + p;
            // The row among its wave's slot's jobs' outputs, which hold it if its pair is the layer's last: a back
            // stage's, and a front stage's by the fronts' shape.
            const Dsv41SpanRow in_slot = dsv41_pf_slot_row(shape, row), in_front = dsv41_pf_slot_row(front, row);
            const bool held = dsv41_pf_wave_held(shape, dsv41_row_in_wave(shape, row).span),
                       front_held = dsv41_pf_wave_held(front, dsv41_row_in_wave(front, row).span);
            const Dsv41RowHome home = dsv41_row_home(shape, row);
            const uint32_t s = dsv41_row_summer(row, summers.block_rows, summers.count), summer = summers.coords[s],
                           gr = row - dsv41_summer_first(s, summers.block_rows, summers.count);
            const auto stage = [&](Dsv41PfChainStage of, const auto &check) {
                if (dsv41_pf_differs(check)) {
                    differ[of_chip][of].insert(i);
                }
            };
            for (uint32_t k = 0; i < are && k < ranks; ++k) {
                stage(dsv41_pf_stage_ranks, [&] {
                    check_dsv41_record_rank_row(api, chip, row, pass, group, p, k,
                                                &e.ranks[size_t(i) * TT_DSV41_TOP_K * TT_DSV41_DIM], g);
                });
            }
            if (ranks) {
                stage(dsv41_pf_stage_ffn, [&] {
                    check_dsv41_site_row(api, chip, TT_DSV41_SITE_FFN, p, site_slots[TT_DSV41_SITE_FFN][p],
                                         &e.ffn_in[size_t(i) * stream_values], e.ffn_mix[i], adds,
                                         c.owners[row / column_rows],
                                         dsv41_owner_partials(ffn_partials, p, row % column_rows), summer, gr, g);
                });
            }
            for (uint32_t q = 0; front_held && q < places; ++q) {
                stage(dsv41_pf_stage_x_attn, [&] {
                    (void)check_dsv41_attn_slot_row(api, chip, c.routers[q], front, row,
                                                    &e.x_attn[size_t(i) * TT_DSV41_ROW_BYTES], g, q);
                });
                stage(dsv41_pf_stage_q_a, [&] {
                    check_dsv41_chunks_at(dsv41_router_q_a, q_a[q], in_front,
                                          &e.q_a[(size_t(i) * places + q) * q_a_values], g);
                });
            }
            const auto job_bytes = [&](const std::vector<uint8_t> &bytes,
                                       const std::string &what) -> const std::vector<uint8_t> & {
                return dsv41_pf_job_bytes(bytes, what, in_slot, shape, row);
            };
            const auto front_bytes = [&](const std::vector<uint8_t> &bytes,
                                         const std::string &what) -> const std::vector<uint8_t> & {
                return dsv41_pf_job_bytes(bytes, what, in_front, front, row);
            };
            if (front_held) {
                stage(dsv41_pf_stage_kv, [&] {
                    check_dsv41_job_row(front_bytes(dsv41_stage_kv(reads, chip, in_front.span), "kv"),
                                        TT_DSV41_KV_CHUNKS, in_front, &e.kv[at * kv_values], "kv", g);
                });
            }
            for (uint32_t j = 0; front_held && j < TT_DSV41_Q_B_JOBS; ++j) {
                const std::string what = "q_b job " + std::to_string(j);
                stage(dsv41_pf_stage_q, [&] {
                    check_dsv41_job_row(
                        front_bytes(dsv41_stage_q_b(reads, chip, in_front.span * TT_DSV41_Q_B_ROLE_JOBS + j), what),
                        TT_DSV41_SHARED_TILES, in_front, &e.q[(at * TT_DSV41_Q_B_JOBS + j) * q_values], what, g);
                });
            }
            for (uint32_t j = 0; held && j < TT_DSV41_WO_A_JOBS; ++j) {
                const std::string what = "wo_a job " + std::to_string(j);
                stage(dsv41_pf_stage_wo_a, [&] {
                    check_dsv41_job_row(
                        job_bytes(dsv41_stage_wo_a(reads, chip, in_slot.span * TT_DSV41_WO_A_JOBS + j), what),
                        TT_DSV41_SHARED_TILES, in_slot, &e.wo_a[(at * TT_DSV41_WO_A_JOBS + j) * q_values], what, g);
                });
            }
            for (uint32_t w = 0; held && w < TT_DSV41_WO_B_CHAINS; ++w) {
                stage(dsv41_pf_stage_wo_b, [&] {
                    check_dsv41_shared_y(
                        dsv41_stage_wo_b(reads, chip, in_slot.span, w), in_slot,
                        &e.wo_b[(size_t(i) * TT_DSV41_WO_B_CHAINS + w) * TT_DSV41_DIM + p * TT_DSV41_SLICE],
                        "attention's wo_b chain " + std::to_string(w), g);
                });
            }
            stage(dsv41_pf_stage_streams, [&] {
                check_dsv41_record_streams_row(api, chip, summer, row, pass, group, p,
                                               &e.streams[size_t(i) * stream_values], g);
            });
            // The attention site's partials where their maker left them: a summer's own, or with dot members, which
            // keep none, the column owner's buffer of the site's exchange, the launch's last.
            const bool dots = !c.plan.dots.empty();
            stage(dsv41_pf_stage_mix, [&] {
                check_dsv41_site_row(api, chip, TT_DSV41_SITE_ATTENTION, p, hc_slots[p],
                                     &e.summed[size_t(i) * stream_values], e.mix[i], false,
                                     dots ? c.owners[row / column_rows] : summer,
                                     dots ? dsv41_owner_partials(attention_partials, p, row % column_rows)
                                          : TT_DSV41_MOE_HC_PARTIALS_ADDR + gr * TT_DSV41_HC_PARTIAL_BYTES,
                                     summer, gr, g);
            });
            stage(dsv41_pf_stage_squares, [&] {
                uint32_t flag[2];
                read_tile_bytes(api, chip, c.owners[row / column_rows], dsv41_owner_column_flag(row % column_rows),
                                flag, sizeof(flag));
                check_dsv41_word("place's sum of squares", g, p, flag[1], std::bit_cast<uint32_t>(e.squares[at]));
            });
            if (home.place != p) {
                continue;
            }
            std::array<uint8_t, TT_DSV41_ROW_BYTES> next;
            read_tile_bytes(api, chip, c.owners[home.owner], dsv41_owner_row(home.user), next.data(), next.size());
            if (std::memcmp(next.data(), &e.next[size_t(i) * TT_DSV41_ROW_BYTES], next.size()) != 0) {
                differ[of_chip][dsv41_pf_stage_next].insert(i);
            }
        }
    });
    Dsv41PfChainRows rows;
    for (size_t of = 0; of < dsv41_pf_chain_stages; ++of) {
        std::set<uint32_t> all;
        for (const auto &chip : differ) {
            all.insert(chip[of].begin(), chip[of].end());
        }
        rows[of].assign(all.begin(), all.end());
    }
    return rows;
}

// The chain's slot of a front role's job under its role's shape `of`.
static uint32_t dsv41_pf_front_slot(const Dsv41Shape &of, uint32_t role, uint32_t index) {
    if (role == TT_DSV41_SHARED_ATTN_HOLDER || role == TT_DSV41_SHARED_CAST) {
        return index / TT_DSV41_BLOCK_CHIPS;
    }
    if (role == TT_DSV41_SHARED_QKV) {
        return index / TT_DSV41_QKV_JOBS;
    }
    if (role == TT_DSV41_SHARED_Q_B) {
        return index / TT_DSV41_Q_B_ROLE_JOBS;
    }
    if (role == TT_DSV41_SHARED_REPACK) {
        return dsv41_repack_group_slot(of, index % of.place_groups);
    }
    throw std::runtime_error("prefill pass: role " + std::to_string(role) + " has no slot of the chain's front");
}

// The layer's pair, under the launch's shape `shape`, of run `run` of a job of `role` and `index`, which runs once a
// pair of its role's shape: a back role's runs are the launch's pairs in turn, a front role's its slot's wave of each
// pair of its own shape (under the pipelined front its one run, of its slot's wave's pair).
static uint32_t dsv41_pf_run_pair(const Dsv41Shape &shape, uint32_t role, uint32_t index, uint32_t run) {
    if (!dsv41_front_role(role)) {
        return run;
    }
    const Dsv41Shape of = dsv41_role_shape(role, dsv41_pf_tops_users);
    return dsv41_wave_pair(shape, dsv41_pair_wave(of, run, dsv41_pf_front_slot(of, role, index)));
}

// Throws unless a job of `role` and `index` runs once for each of `pairs`, in their order (dsv41_pf_run_pair).
static void dsv41_pf_require_run_pairs(uint32_t role, uint32_t index, const std::vector<uint32_t> &pairs) {
    const Dsv41Shape shape = dsv41_shape(dsv41_pf_tops_users), of = dsv41_role_shape(role, dsv41_pf_tops_users);
    bool same = of.pairs == pairs.size();
    for (uint32_t run = 0; same && run < of.pairs; ++run) {
        same = dsv41_pf_run_pair(shape, role, index, run) == pairs[run];
    }
    if (!same) {
        throw std::runtime_error("prefill pass test: role " + std::to_string(role) + "'s job " + std::to_string(index) +
                                 " does not run once for each of " + std::to_string(pairs.size()) +
                                 " pairs as its clocks are read");
    }
}

// The compare's rows by pair, on the host (tt-lab dsv41-load --test). At a launch of every slot each block row is
// held and lies in its slot's rows as in its half's: the compare as it was. At a launch of one slot (two pairs in
// time) the first pair's rows are not held and the last pair's lie in slot 0; its plan of the nominal chip holds no
// kv or q_b job of half 1, and a job's bytes asked there are refused by name with the half, the row and the slots.
// A job's clocks are read by pair (dsv41_pf_run_pair): one run a job at every slot, a run a pair at one slot, and
// under the pipelined front a front role's one run of its slot's pair beside a back role's run a pair.
void dsv41_pf_compare_test() {
    constexpr uint32_t users = dsv41_pf_tops_users;
    Dsv41LaunchShape launch = dsv41_launch_shape();
    launch.kind.step_ends = TT_DSV41_STEP_START;
    launch.user_rows = TT_DSV41_STEP_USER_ROWS;
    launch.wave_rows = 0u;
    for (uint32_t slots = TT_DSV41_WAVE_SLOTS; slots >= TT_DSV41_PF_WAVE_SLOTS; --slots) {
        launch.one_slot = slots == TT_DSV41_PF_WAVE_SLOTS;
        const Dsv41LaunchScope scope(launch);
        const Dsv41Shape shape = dsv41_shape(users);
        uint32_t held = 0;
        for (uint32_t row = 0; row < shape.block_rows; ++row) {
            const Dsv41SpanRow in_half = dsv41_row_in_half(shape.block_rows, row),
                               in_slot = dsv41_pf_slot_row(shape, row);
            const bool last = dsv41_pf_wave_held(shape, dsv41_row_in_wave(shape, row).span);
            held += last;
            if (in_slot.span != (launch.one_slot ? 0u : in_half.span) || in_slot.row != in_half.row ||
                in_slot.rows != in_half.rows || last != (!launch.one_slot || in_half.span + 1u == shape.pairs)) {
                throw std::runtime_error("prefill pass test: block row " + std::to_string(row) + " of a launch of " +
                                         std::to_string(slots) + " slots is not compared in its slot's rows by pair");
            }
        }
        if (shape.slots != slots || held != dsv41_pair_block_rows(shape)) {
            throw std::runtime_error("prefill pass test: a launch of " + std::to_string(slots) + " slots holds " +
                                     std::to_string(held) + " of a chain's rows at its end");
        }
        const std::vector<uint32_t> runs = launch.one_slot ? std::vector<uint32_t>{0u, 1u} : std::vector<uint32_t>{0u};
        dsv41_pf_require_run_pairs(TT_DSV41_SHARED_QKV, (slots - 1u) * TT_DSV41_QKV_JOBS, runs);
        dsv41_pf_require_run_pairs(TT_DSV41_SHARED_WO_A, 0u, runs);
        if (!launch.one_slot) {
            continue;
        }
        const Dsv41MoePlan plan = plan_dsv41_moe(dsv41_nominal_workers(), 10);
        for (const Dsv41SharedRole &r : dsv41_shared_roles(plan, users)) {
            if ((r.role == TT_DSV41_SHARED_QKV && r.index >= TT_DSV41_QKV_JOBS) ||
                (r.role == TT_DSV41_SHARED_Q_B && r.index >= TT_DSV41_Q_B_ROLE_JOBS)) {
                throw std::runtime_error("prefill pass test: a launch of one slot lays a kv or q_b job of half 1");
            }
        }
        const uint32_t row = shape.block_rows - 1u;
        const Dsv41SpanRow in_half = dsv41_row_in_half(shape.block_rows, row);
        std::string refusal;
        try {
            (void)dsv41_pf_job_bytes({}, "kv", in_half, shape, row);
        } catch (const std::logic_error &e) {
            refusal = e.what();
        }
        for (const std::string &part : {"kv of half " + std::to_string(in_half.span),
                                        "block row " + std::to_string(row), std::to_string(slots) + " slots"}) {
            if (refusal.find(part) == std::string::npos) {
                throw std::runtime_error("prefill pass test: a job asked by half of a launch of one slot is not " +
                                         ("refused by name (" + part + "): ") + refusal);
            }
        }
    }
    // Under the pipelined front a front stage holds every row in its half's slot, as a launch of every slot, and a
    // back stage the last pair's in slot 0, as a launch of one.
    launch.one_slot = true;
    launch.fronts = true;
    const Dsv41LaunchScope scope(launch);
    const Dsv41Shape back = dsv41_shape(users), front = dsv41_role_shape(TT_DSV41_SHARED_ATTN_HOLDER, users);
    for (uint32_t row = 0; row < back.block_rows; ++row) {
        const Dsv41SpanRow in_half = dsv41_row_in_half(back.block_rows, row), in_front = dsv41_pf_slot_row(front, row),
                           in_back = dsv41_pf_slot_row(back, row);
        const bool last = dsv41_pf_wave_held(back, dsv41_row_in_wave(back, row).span);
        if (!dsv41_pf_wave_held(front, dsv41_row_in_wave(front, row).span) || in_front.span != in_half.span ||
            in_front.row != in_half.row || in_back.span != 0u || in_back.row != in_half.row ||
            last != (in_half.span + 1u == back.pairs)) {
            throw std::runtime_error("prefill pass test: block row " + std::to_string(row) +
                                     " under the pipelined front is not compared in its front slot's rows and its "
                                     "back pair's");
        }
    }
    dsv41_pf_require_run_pairs(TT_DSV41_SHARED_CAST, TT_DSV41_BLOCK_CHIPS, {1u});
    dsv41_pf_require_run_pairs(TT_DSV41_SHARED_REPACK, front.place_groups - 1u, {1u});
    dsv41_pf_require_run_pairs(TT_DSV41_SHARED_REPACK, front.place_groups, {0u});
    dsv41_pf_require_run_pairs(TT_DSV41_SHARED_WO_B, 0u, {0u, 1u});
    dsv41_pf_fronts_test();
    std::printf("prefill pass test: the compare takes a chain's rows by pair at every slot and at one, under the "
                "pipelined front its front stages by every slot and its back stages by pair, and refuses by name a "
                "job asked by half of a launch of one slot; a job's clocks are read a run a pair, a front role's one "
                "run under the pipelined front by its slot's pair; --fronts is refused by name with a value but 2, "
                "without --slots 1, with --steps past 1, with a dot member, with another control, and a front's "
                "control without it\n");
}

// Run row `row`'s slot in the home chip's DRAM as the proxy's pieces fill it: each place's q piece, its exponents
// and its datums where the slot holds them (a piece [chunk][head], dsv41_q_piece's), and its kv slot (the place's kv
// chunks' exponents, their datums, and its q_a jobs' sum of squares).
static std::vector<uint8_t> dsv41_pf_slot_expected(const Dsv41PfPassExpected &e, uint32_t row) {
    constexpr uint32_t places = TT_DSV41_BLOCK_CHIPS, heads = TT_DSV41_Q_PIECE_HEADS, chunks = TT_DSV41_ATTN_CHUNKS,
                       columns = TT_DSV41_Q_B_JOBS * TT_DSV41_SHARED_TILES * 16u, kv_values = TT_DSV41_KV_CHUNKS * 16u;
    std::vector<uint8_t> slot(TT_DSV41_PF_Q_SLOT_BYTES);
    for (uint32_t at = 0; at < places * TT_DSV41_Q_PIECE_EXPS; ++at) {
        const uint32_t p = at / TT_DSV41_Q_PIECE_EXPS, in = at % TT_DSV41_Q_PIECE_EXPS, c = in / heads,
                       head = in % heads;
        dsv41_bfp8_pack16(&e.q[(size_t(row) * places + p) * columns + (head * chunks + c) * 16u],
                          &slot[dsv41_pf_q_slot_exps(p) + in], &slot[dsv41_pf_q_slot_datums(p) + in * 16u]);
    }
    for (uint32_t at = 0; at < places * TT_DSV41_KV_CHUNKS; ++at) {
        const uint32_t p = at / TT_DSV41_KV_CHUNKS, c = at % TT_DSV41_KV_CHUNKS;
        uint8_t *kv = &slot[dsv41_pf_q_slot_kv(p)];
        dsv41_bfp8_pack16(&e.kv[(size_t(row) * places + p) * kv_values + c * 16u], &kv[c],
                          &kv[TT_DSV41_KV_CHUNKS + c * 16u]);
        std::memcpy(&kv[TT_DSV41_KV_ROW_BYTES], &e.q_squares[size_t(row) * places + p], 4u);
    }
    return slot;
}

// The rows of the run that last took run slot `slot`, of its first `are` (its rows that are rows: no piece of
// another lands), whose slot in the home chip's DRAM, as the landers wrote it from the rows' q pieces, differs from
// dsv41_pf_slot_expected: its q whole, and each kv slot to its sum of squares (the slot's pad is the piece's).
static std::vector<uint32_t> dsv41_pf_slots_differ(TtSimApi &api, size_t home, uint32_t q_dram,
                                                   const Dsv41PfPassExpected &e, uint32_t slot, uint32_t are) {
    std::vector<uint32_t> differ;
    std::vector<uint8_t> got(TT_DSV41_PF_Q_SLOT_BYTES);
    for (uint32_t row = 0; row < are; ++row) {
        const std::vector<uint8_t> want = dsv41_pf_slot_expected(e, row);
        const uint32_t at = dsv41_pf_launch_row(uint32_t(e.o.size()), slot, row);
        read_tile_bytes(api, home, dram_endpoint(dsv41_pf_task_channel(at), 0u).coord, dsv41_pf_q_slot_dram(q_dram, at),
                        got.data(), got.size());
        bool same = std::equal(want.begin(), want.begin() + TT_DSV41_ATTN_Q_BYTES, got.begin());
        for (uint32_t p = 0; p < TT_DSV41_BLOCK_CHIPS; ++p) {
            same = same && std::memcmp(&got[dsv41_pf_q_slot_kv(p)], &want[dsv41_pf_q_slot_kv(p)],
                                       TT_DSV41_KV_ROW_BYTES + 4u) == 0;
        }
        if (!same) {
            differ.push_back(row);
        }
    }
    return differ;
}

// The launch's `rows` rows' slots in the home chip's DRAM overwritten before a launch, so that a slot read before its
// pieces' writes, or never written, cannot hold the launch before's bytes, which are the proxy's too.
static void dsv41_pf_spoil_slots(TtSimApi &api, size_t home, uint32_t q_dram, uint32_t rows) {
    const uint32_t channel_rows = (rows + TT_BH_DRAM_CHANNELS - 1u) / TT_BH_DRAM_CHANNELS;
    const std::vector<uint8_t> spoiled(size_t(channel_rows) * TT_DSV41_PF_Q_SLOT_BYTES, uint8_t(0x5A));
    for (uint32_t channel = 0; channel < TT_BH_DRAM_CHANNELS; ++channel) {
        write_tile_bytes(api, home, dram_endpoint(channel, 0u).coord, dsv41_pf_q_slot_dram(q_dram, 0u), spoiled.data(),
                         spoiled.size());
    }
}

// A member of chip `chip` that holds a wo_a job and none of the sectioned stages before it, q_a/kv and q_b (control 3
// lays its layer's sections as another place's).
static uint32_t dsv41_pf_wo_a_member(const Dsv41Step &step, size_t chip) {
    std::map<uint32_t, std::set<uint32_t>> jobs;
    for (const Dsv41SharedRole &r : dsv41_shared_roles(step.chips[chip].plan, dsv41_pf_tops_users)) {
        jobs[r.at].insert(r.role);
    }
    for (const auto &[member, roles] : jobs) {
        if (roles.count(TT_DSV41_SHARED_WO_A) && !roles.count(TT_DSV41_SHARED_QKV) &&
            !roles.count(TT_DSV41_SHARED_Q_B)) {
            return member;
        }
    }
    throw std::runtime_error("prefill pass: chip " + std::to_string(chip) +
                             " has no member with a wo_a job and no q_a/kv or q_b job");
}

// The wall clock of `chip` at its launch's go: the start of the job on its tile `coord` (start_ep32_jobs).
static uint32_t dsv41_pf_go(TtSimApi &api, size_t chip, uint32_t coord) {
    uint32_t go = 0;
    read_tile_bytes(api, chip, coord, TT_EP32_JOB_ADDR + offsetof(TtEp32ExpertJob, start), &go, sizeof(go));
    return go;
}

// The dense stages a chain's chips stamp in a pass, in the pass's order: the summers' x_attn out, the router tiles'
// relay of it, the holders' pull, the jobs' q_a/kv, cast and q_b done, the repackers' q pieces sent and their o
// pieces repacked, wo_a's inputs in and wo_a and wo_b done, the summers' attention in and their site done.
enum Dsv41PfStamp : size_t {
    dsv41_pf_stamp_x_attn,
    dsv41_pf_stamp_relayed,
    dsv41_pf_stamp_pulled,
    dsv41_pf_stamp_q_a_kv,
    dsv41_pf_stamp_cast,
    dsv41_pf_stamp_q_b,
    dsv41_pf_stamp_q_sent,
    dsv41_pf_stamp_repacked,
    dsv41_pf_stamp_wo_a_in,
    dsv41_pf_stamp_wo_a,
    dsv41_pf_stamp_wo_b,
    dsv41_pf_stamp_attention,
    dsv41_pf_stamp_site,
    dsv41_pf_stamps
};
constexpr std::array<const char *, dsv41_pf_stamps> dsv41_pf_stamp_names = {
    "x_attn out", "relayed", "pulled", "q_a/kv done", "cast",         "q_b done", "q pieces sent",
    "o repacked", "wo_a in", "wo_a",   "wo_b",        "attention in", "site done"};
// A role's job's two stamps (its inputs in, it done) as stages of the pass, and its time among the jobs' medians;
// dsv41_pf_stamps or dsv41_pf_job_kinds where it has none.
enum Dsv41PfJobKind : size_t {
    dsv41_pf_job_qkv,
    dsv41_pf_job_q_b,
    dsv41_pf_job_wo_a,
    dsv41_pf_job_wo_b,
    dsv41_pf_job_kinds
};
struct Dsv41PfRoleStamps {
    uint32_t role;
    size_t in, done, kind;
};
constexpr std::array<Dsv41PfRoleStamps, 7> dsv41_pf_role_stamps = {{
    {TT_DSV41_SHARED_ATTN_HOLDER, dsv41_pf_stamps, dsv41_pf_stamp_pulled, dsv41_pf_job_kinds},
    {TT_DSV41_SHARED_QKV, dsv41_pf_stamps, dsv41_pf_stamp_q_a_kv, dsv41_pf_job_qkv},
    {TT_DSV41_SHARED_CAST, dsv41_pf_stamps, dsv41_pf_stamp_cast, dsv41_pf_job_kinds},
    {TT_DSV41_SHARED_Q_B, dsv41_pf_stamps, dsv41_pf_stamp_q_b, dsv41_pf_job_q_b},
    {TT_DSV41_SHARED_REPACK, dsv41_pf_stamp_q_sent, dsv41_pf_stamp_repacked, dsv41_pf_job_kinds},
    {TT_DSV41_SHARED_WO_A, dsv41_pf_stamp_wo_a_in, dsv41_pf_stamp_wo_a, dsv41_pf_job_wo_a},
    {TT_DSV41_SHARED_WO_B, dsv41_pf_stamps, dsv41_pf_stamp_wo_b, dsv41_pf_job_wo_b},
}};

// The first pass of a launch of `passes` whose stamps the chains' summers still hold at its end: a summer's profile
// words are of pass mod TT_DSV41_SUM_PROFILE_PASSES, so a later pass writes over an earlier one's.
static uint32_t dsv41_pf_first_stamped(uint32_t passes) {
    return passes - std::min(passes, TT_DSV41_SUM_PROFILE_PASSES);
}
// A run whose slot at the home chip still holds it is one the summers hold with the layer before it.
static_assert(TT_DSV41_SUM_PROFILE_PASSES > TT_DSV41_PF_RUNS);
// And one whose members still hold their jobs' clocks by pair (TT_DSV41_PF_PAIR_STAMP_ROWS).
static_assert(TT_DSV41_SUM_PROFILE_PASSES <= TT_DSV41_PF_PAIR_STAMP_ROWS);

// A pair's part of a chain's stamps (Dsv41PfChainTimes): its rows' summers' and its waves' jobs' stages and the
// jobs' times; and of a pair past the first under the pipelined front its wo_a casters' back credit
// (pf_back_credited's two clocks): each caster's us from its first ask to the credit in, and a chip each its last
// caster's credit in after the pair before's site was done on the chip (that pair's shared expert, as the credit
// sees it) and after the pair's own last o was repacked there, which a caster's cast waits for as well. The credit
// binds a chip where the last is positive.
struct Dsv41PfPairTimes {
    std::array<double, dsv41_pf_stamps> latest;
    std::array<std::vector<double>, dsv41_pf_job_kinds> jobs;
    std::vector<double> credit_waits, credit_after_site, credit_after_o;
};

// A chain's stamps of a launch's pass `pass` and the window after it, us after the launch's go by each chip's own
// clock: each stage's latest chip, the jobs' times by kind, when each repacker's q pieces were sent ([the chip's
// place][the repack group of the block by its first row]), and the same by pair of the layer (a member keeps a run's
// clocks by pair, dsv41_pf_pair_stamp_row; the tiles' relay is the layer's). The pass is one the summers still hold
// (dsv41_pf_first_stamped).
struct Dsv41PfChainTimes {
    std::array<double, dsv41_pf_stamps> latest;
    std::array<std::vector<double>, dsv41_pf_job_kinds> jobs;
    std::vector<double> sent;
    std::vector<Dsv41PfPairTimes> pairs;
    // Each chip's last q_b job done, by place: the nearest stamp to its repackers' send gate.
    std::vector<double> gates;
};
// `from`'s stages and jobs joined to `to`'s: a stage's later stamp, the jobs' times together.
template<typename To, typename From> static void dsv41_pf_join_times(To &to, const From &from) {
    for (size_t stage = 0; stage < dsv41_pf_stamps; ++stage) {
        to.latest[stage] = std::max(to.latest[stage], from.latest[stage]);
    }
    for (size_t kind = 0; kind < dsv41_pf_job_kinds; ++kind) {
        to.jobs[kind].insert(to.jobs[kind].end(), from.jobs[kind].begin(), from.jobs[kind].end());
    }
}
// Whether a chain's member's job of `role` and `index` leaves the stamps of a pass of layer `layer` unwritten under
// the prefill image: one decode's image leaves so, or an index q job, which the prefill image runs at no layer
// (dsv41_job_skipped).
static bool dsv41_pf_job_unstamped(uint32_t role, uint32_t index, uint32_t layer) {
    const bool index_q = role == TT_DSV41_SHARED_Q_B && index % TT_DSV41_Q_B_ROLE_JOBS >= TT_DSV41_Q_B_JOBS;
    return index_q || dsv41_bench_job_unstamped(role, index, layer);
}
// `pass`: the chains' pass, of a launch's group `group`.
static Dsv41PfChainTimes dsv41_pf_chain_times(TtSimApi &api, const Dsv41Step &step, uint32_t block, uint32_t pass,
                                              uint32_t group) {
    constexpr uint32_t users = dsv41_pf_tops_users, places = TT_DSV41_BLOCK_CHIPS;
    const Dsv41Shape shape = dsv41_shape(users);
    const uint32_t groups = shape.block_rows / TT_DSV41_Q_GROUP_ROWS;
    Dsv41PfChainTimes none{{}, {}, std::vector<double>(groups), {}, {}};
    none.latest.fill(-1e30);
    none.pairs.assign(shape.pairs, {none.latest, {}, {}, {}, {}});
    std::vector<Dsv41PfChainTimes> chips(places, none);
    host_parallel(places, [&](size_t p) {
        const size_t chip = step.block_chips[block * places + p];
        const Dsv41StepChip &c = step.chips[chip];
        const uint32_t go = dsv41_pf_go(api, chip, c.owners[0]);
        Dsv41PfChainTimes &t = chips[p];
        const auto us = [&](uint32_t stamp) { return double(int32_t(stamp - go)) / c.mhz; };
        const auto later = [&](uint32_t pair, size_t stage, uint32_t stamp) {
            if (stage != dsv41_pf_stamps) {
                t.pairs[pair].latest[stage] = std::max(t.pairs[pair].latest[stage], us(stamp));
            }
        };
        for (uint32_t router : c.routers) {
            uint32_t w[2];
            read_tile_bytes(api, chip, router, TT_DSV41_ROUTER_ATTN_STAMPS_ADDR + 8u * pass, w, sizeof(w));
            t.latest[dsv41_pf_stamp_relayed] = std::max(t.latest[dsv41_pf_stamp_relayed], us(w[1]));
        }
        const Dsv41Summers summers = dsv41_summers(c.plan, users);
        for (uint32_t i = 0; i < summers.count; ++i) {
            const uint32_t pair = dsv41_row_pair(shape, dsv41_summer_first(i, summers.block_rows, summers.count));
            uint32_t w[8];
            read_tile_bytes(api, chip, summers.coords[i],
                            TT_DSV41_MOE_SUM_PROFILE_ADDR + 32u * (pass % TT_DSV41_SUM_PROFILE_PASSES), w, sizeof(w));
            later(pair, dsv41_pf_stamp_x_attn, w[2]);
            later(pair, dsv41_pf_stamp_attention, w[3]);
            later(pair, dsv41_pf_stamp_site, w[4]);
        }
        // A pair's back credit in on the chip: its last wo_a caster's.
        std::vector<double> credited(shape.pairs, -1e30);
        for (const Dsv41SharedRole &r : dsv41_shared_roles(c.plan, users)) {
            const auto stamped = std::find_if(dsv41_pf_role_stamps.begin(), dsv41_pf_role_stamps.end(),
                                              [&](const Dsv41PfRoleStamps &s) { return s.role == r.role; });
            if (stamped == dsv41_pf_role_stamps.end() ||
                dsv41_pf_job_unstamped(r.role, r.index, dsv41_pf_group_layer(group, pass))) {
                continue;
            }
            const Dsv41Shape of = dsv41_role_shape(r.role, users);
            const bool caster = dsv41_bench_fronts && r.role == TT_DSV41_SHARED_WO_A && r.at / c.plan.team < places &&
                                c.plan.members[r.at].member == TT_DSV41_PART_CASTER;
            for (uint32_t run = 0; run < of.pairs; ++run) {
                const uint32_t pair = dsv41_pf_run_pair(shape, r.role, r.index, run);
                const auto clocks = [&](bool credit) {
                    const uint32_t row = dsv41_pf_pair_stamp_row(pass, run + 1u < of.pairs, credit);
                    std::array<uint32_t, 2> w;
                    read_tile_bytes(api, chip, c.plan.members[r.at].coord,
                                    TT_DSV41_MOE_SHARED_STAMPS_ADDR + 8u * (TT_DSV41_MEMBER_JOBS * row + r.slot),
                                    w.data(), sizeof(w));
                    return w;
                };
                const std::array<uint32_t, 2> w = clocks(false);
                later(pair, stamped->in, w[0]);
                later(pair, stamped->done, w[1]);
                if (stamped->kind != dsv41_pf_job_kinds) {
                    t.pairs[pair].jobs[stamped->kind].push_back(double(w[1] - w[0]) / c.mhz);
                }
                if (r.role == TT_DSV41_SHARED_REPACK) {
                    const uint32_t first = dsv41_chip_block_row(
                        of, r.index / of.place_groups, dsv41_pair_group_first(of, run, r.index % of.place_groups));
                    t.sent.at(first / TT_DSV41_Q_GROUP_ROWS) = us(w[0]);
                }
                if (caster && pair != 0u) {
                    const std::array<uint32_t, 2> credit = clocks(true);
                    t.pairs[pair].credit_waits.push_back(double(credit[1] - credit[0]) / c.mhz);
                    credited[pair] = std::max(credited[pair], us(credit[1]));
                }
            }
        }
        for (uint32_t pair = 0; pair < shape.pairs; ++pair) {
            dsv41_pf_join_times(t, t.pairs[pair]);
            if (!t.pairs[pair].credit_waits.empty()) {
                t.pairs[pair].credit_after_site.push_back(credited[pair] -
                                                          t.pairs[pair - 1u].latest[dsv41_pf_stamp_site]);
                t.pairs[pair].credit_after_o.push_back(credited[pair] - t.pairs[pair].latest[dsv41_pf_stamp_repacked]);
            }
        }
    });
    Dsv41PfChainTimes chain = none;
    chain.sent.clear();
    for (const Dsv41PfChainTimes &t : chips) {
        dsv41_pf_join_times(chain, t);
        chain.sent.insert(chain.sent.end(), t.sent.begin(), t.sent.end());
        chain.gates.push_back(t.latest[dsv41_pf_stamp_q_b]);
        for (uint32_t pair = 0; pair < shape.pairs; ++pair) {
            Dsv41PfPairTimes &to = chain.pairs[pair];
            const Dsv41PfPairTimes &from = t.pairs[pair];
            dsv41_pf_join_times(to, from);
            to.credit_waits.insert(to.credit_waits.end(), from.credit_waits.begin(), from.credit_waits.end());
            to.credit_after_site.insert(to.credit_after_site.end(), from.credit_after_site.begin(),
                                        from.credit_after_site.end());
            to.credit_after_o.insert(to.credit_after_o.end(), from.credit_after_o.begin(), from.credit_after_o.end());
        }
    }
    return chain;
}

// How long after its chip's go a clock of a stopped launch's lacking run can lie (dsv41_pf_q_jobs_report): the runs
// that hold their own clocks are a launch's first TT_DSV41_PF_PAIR_STAMP_ROWS, each a few ms.
constexpr double dsv41_pf_stop_clock_us = 100000.0;

// A stopped caster's two waits (dsv41_fw.cpp's cast arm: it stamps "in", reads its q_a strip from its router tile and
// multicasts it to its half's q_b rectangle a packet at a time), each a wait on responses its NoC 0 NIU counts
// (NoC/Counters.md), read off the tile `coord` of chip `chip`: the outstanding count of the strip read's transaction
// (the firmware's DSV41_SHARED_X_ID; the wait ends at 0) and of the broadcasts' (broadcast_id: a packet counts it up
// once and each tile's acknowledgement down once, the wait ends at `tiles` of them, the rectangle's of the caster's
// half `half`); then its read and write request buffers: whether each still holds a command not taken, and the
// write buffer's last command's source in L1, which is the caster's last packet's place where it stands in the
// strip's cast (its bytes from TT_DSV41_MOE_CAST_X_ADDR) and its flag's word after it. A count that stands names the
// wait.
static std::string dsv41_pf_cast_waits(TtSimApi &api, size_t chip, uint32_t coord, uint32_t half) {
    constexpr uint32_t noc0 = 0xFFB20000u, counters = 0x200u, outstanding_id0 = 16u, buffer = 0x800u, taken = 0x40u,
                       read_id = 7u, cast_id = TT_EP32_MOE_STAGES, read_buf = 0u, write_buf = 1u;
    const auto reg = [&](uint32_t offset) { return read_u32(api, open_tile_reg(api, chip, coord, noc0 + offset)); };
    const auto outstanding = [&](uint32_t id) { return reg(counters + (outstanding_id0 + id) * 4u) & 0xFFu; };
    std::array<uint32_t, 2> rect{};
    read_tile_bytes(api, chip, coord, TT_DSV41_MOE_Q_B_RECTS_ADDR + 8u * half, rect.data(), sizeof(rect));
    const uint32_t reads = outstanding(read_id), casts = outstanding(cast_id), source = reg(write_buf * buffer);
    char words[320];
    std::snprintf(words, sizeof(words),
                  ": on its NoC 0 the strip read's transaction %u holds %u outstanding, the broadcasts' transaction "
                  "%u holds %u (a packet of %u tiles' acknowledgements: %u counted if it stood at 0 before the "
                  "packet); its read request is %s, its write request %s, the last write's source 0x%x (the strip "
                  "from 0x%x)",
                  read_id, reads, cast_id, casts, rect[1], (1u - casts) & 0xFFu,
                  reg(read_buf * buffer + taken) ? "not taken" : "taken",
                  reg(write_buf * buffer + taken) ? "not taken" : "taken", source, TT_DSV41_MOE_CAST_X_ADDR);
    return words;
}

// The chains' casters' resends of a launch (TtDsv41PfCastWaits, dsv41_fw.cpp's cast arm: a strip's read or a
// broadcast packet whose responses its wait did not see, sent again), over the chain chips `chips` at `users` users a
// chip: every caster's member that counted one, by its place in its chip's plan, its strips' reads and its packets
// apart.
struct Dsv41PfCastResends {
    size_t chip;
    uint32_t at, reads, packets;
    bool operator==(const Dsv41PfCastResends &) const = default;
};
static std::vector<Dsv41PfCastResends> dsv41_pf_cast_resends(TtSimApi &api, const Dsv41Step &step,
                                                             const std::vector<size_t> &chips, uint32_t users) {
    std::vector<Dsv41PfCastResends> all;
    for (size_t chip : chips) {
        const Dsv41StepChip &c = step.chips[chip];
        for (const Dsv41SharedRole &r : dsv41_shared_roles(c.plan, users)) {
            if (r.role != TT_DSV41_SHARED_CAST) {
                continue;
            }
            TtDsv41PfCastWaits waits{};
            read_tile_bytes(api, chip, c.plan.members[r.at].coord, TT_DSV41_PF_CAST_WAITS_ADDR, &waits, sizeof(waits));
            if (waits.reads != 0u || waits.packets != 0u) {
                all.push_back({chip, r.at, waits.reads, waits.packets});
            }
        }
    }
    return all;
}

// The resends by chip and caster (team.member), or none said.
static std::string dsv41_pf_cast_resends_words(const Dsv41Step &step, const std::vector<Dsv41PfCastResends> &all) {
    std::string words;
    for (const Dsv41PfCastResends &r : all) {
        const uint32_t team = step.chips[r.chip].plan.team;
        words += std::string(words.empty() ? "" : ", ") + "chip " + std::to_string(r.chip) + " caster " +
                 std::to_string(r.at / team) + "." + std::to_string(r.at % team) + ": " + std::to_string(r.reads) +
                 " reads, " + std::to_string(r.packets) + " packets";
    }
    return "the chains' casters' resends (a strip's read or a broadcast packet whose responses its wait did not see, "
           "sent again; by chip and team.member): " +
           (words.empty() ? "none" : words);
}

// A stopped launch's halves' casts' turns (dsv41_pf_cast_turn), as the chain chips `chips`' router tiles 0 hold them:
// each chip's half whose line is short of a wave's casts, with the casts of its wave that are out; none said.
static std::string dsv41_pf_cast_turns_words(TtSimApi &api, const Dsv41Step &step, const std::vector<size_t> &chips) {
    std::string words;
    for (size_t at = 0; at < chips.size() * TT_DSV41_WAVE_SLOTS; ++at) {
        const size_t chip = chips[at / TT_DSV41_WAVE_SLOTS];
        const uint32_t half = uint32_t(at % TT_DSV41_WAVE_SLOTS);
        uint32_t word = 0;
        read_tile_bytes(api, chip, step.chips[chip].routers[0], dsv41_pf_cast_turn(half), &word, sizeof(word));
        const uint32_t casts = word / (TT_NONCE_COUNT_MASK + 1u);
        if (casts != TT_DSV41_BLOCK_CHIPS) {
            words += " chip " + std::to_string(chip) + " half " + std::to_string(half) + ": " + std::to_string(casts);
        }
    }
    return "; the halves' casts' turns short of a wave's " + std::to_string(TT_DSV41_BLOCK_CHIPS) +
           " casts out (by chain chip and half, the casts out):" + (words.empty() ? " none" : words);
}

// A stopped launch's cast and q_b jobs of the run its dealer lacks (`lacking`) that have not ended, by the two clocks
// a job stamps on its member's tile (its inputs in, it done: dsv41_pf_chain_times reads the same), over the chain
// chips `chips` (one at least): a line a chip that has such a job, or none said. A job's clocks lie in the row of its
// step's run (dsv41_pf_pair_stamp_row), which a later step's same run and a run TT_DSV41_PF_PAIR_STAMP_ROWS on write
// again: past a launch's first step, or its first TT_DSV41_PF_PAIR_STAMP_ROWS runs, a job that never ran would read
// as done by an earlier run's clock of the launch, so there it reads nothing and says so. A clock counts where it is
// within dsv41_pf_stop_clock_us after the chip's go of this launch; a wall clock wraps in seconds, so a clock an
// earlier launch left in the row counts by chance once in the wrap over that time, which the words say. Each job
// not done by its member (team.member), its index in its role and what it lacks: "in, not done" began and did not
// end, "not in" never had its inputs; and of every caster that began and did not end, the waits it stands in
// (dsv41_pf_cast_waits). `launch`: the stopped launch's place among its line's.
static std::string dsv41_pf_q_jobs_report(TtSimApi &api, const Dsv41Step &step, const std::vector<size_t> &chips,
                                          const Dsv41PfQLacking &lacking, uint32_t launch) {
    constexpr uint32_t users = dsv41_pf_tops_users, listed = 32u;
    const uint32_t pass = lacking.run;
    if (lacking.step != 0u || pass >= TT_DSV41_PF_PAIR_STAMP_ROWS) {
        return "\n  the chains' cast and q_b jobs' clocks of step " + std::to_string(lacking.step) + "'s run " +
               std::to_string(pass) + " are not read: a member holds a job's clocks by its step's run, the first " +
               std::to_string(TT_DSV41_PF_PAIR_STAMP_ROWS) +
               " of a step apart (TT_DSV41_PF_PAIR_STAMP_ROWS), so this run's cannot be told from an earlier "
               "run's of the launch";
    }
    std::string report;
    // The fastest chip's clock: the shortest wrap.
    double mhz = 0.0;
    for (size_t chip : chips) {
        const Dsv41StepChip &c = step.chips[chip];
        const uint32_t go = dsv41_pf_go(api, chip, c.owners[0]);
        mhz = std::max(mhz, double(c.mhz));
        const auto after_go = [&](uint32_t clock) {
            const double us = double(clock - go) / c.mhz;
            return us > 0.0 && us <= dsv41_pf_stop_clock_us;
        };
        // Cast, then q_b: the jobs stamped done, and all of them.
        std::array<std::array<uint32_t, 2>, 2> jobs{};
        std::string waits, casts;
        uint32_t named = 0;
        for (const Dsv41SharedRole &r : dsv41_shared_roles(c.plan, users)) {
            const bool cast = r.role == TT_DSV41_SHARED_CAST;
            if ((!cast && r.role != TT_DSV41_SHARED_Q_B) || dsv41_pf_job_unstamped(r.role, r.index, pass)) {
                continue;
            }
            const uint32_t pairs = dsv41_role_shape(r.role, users).pairs;
            for (uint32_t run = 0; run < pairs; ++run) {
                std::array<uint32_t, 2> w;
                read_tile_bytes(
                    api, chip, c.plan.members[r.at].coord,
                    TT_DSV41_MOE_SHARED_STAMPS_ADDR +
                        8u * (TT_DSV41_MEMBER_JOBS * dsv41_pf_pair_stamp_row(pass, run + 1u < pairs, false) + r.slot),
                    w.data(), sizeof(w));
                const bool in = after_go(w[0]), done = after_go(w[1]);
                const std::string job = std::string(cast ? "cast " : "q_b ") + std::to_string(r.at / c.plan.team) +
                                        "." + std::to_string(r.at % c.plan.team) + ":" + std::to_string(r.index);
                jobs[cast ? 0u : 1u][0] += done;
                jobs[cast ? 0u : 1u][1] += 1u;
                if (cast && in && !done) {
                    casts += "\n      " + job +
                             dsv41_pf_cast_waits(api, chip, c.plan.members[r.at].coord, r.index / TT_DSV41_BLOCK_CHIPS);
                }
                if (done || named++ >= listed) {
                    continue;
                }
                waits += " " + job + (in ? " (in, not done)" : " (not in)");
            }
        }
        if (named != 0u) {
            report += "\n    chip " + std::to_string(chip) + ": " + std::to_string(jobs[0][0]) + " of " +
                      std::to_string(jobs[0][1]) + " cast jobs and " + std::to_string(jobs[1][0]) + " of " +
                      std::to_string(jobs[1][1]) + " q_b jobs done; not done (team.member:index, the first " +
                      std::to_string(listed) + " of " + std::to_string(named) + "):" + waits +
                      (casts.empty() ? "" : "\n     its casters that began and did not end, each one's two waits:") +
                      casts;
        }
    }
    return "\n  the stopped launch is launch " + std::to_string(launch) +
           " of its line (from 0)\n  the chains' cast and q_b jobs of run " + std::to_string(pass) +
           " not stamped done within " + std::to_string(uint32_t(dsv41_pf_stop_clock_us / 1000.0)) +
           " ms after their chip's go (a job's two clocks on its member's tile; a clock an earlier launch left "
           "there reads as this launch's by the wall clock's wrap once in " +
           std::to_string(uint32_t(4294967296.0 / (mhz * dsv41_pf_stop_clock_us))) +
           "): " + (report.empty() ? "none on any chain chip" : report);
}

// A home chip's readers that stopped on a row out of their order (TtDsv41PfOrder; the dealer's on its tile, a
// member's on its own), the dealer's first and the members' in the plan's order: each one's tile and record.
struct Dsv41PfOrderStop {
    uint32_t coord;
    TtDsv41PfOrder order;
};
static std::vector<Dsv41PfOrderStop> dsv41_pf_order_stops(TtSimApi &api, const Dsv41Step &step, size_t home) {
    std::vector<Dsv41PfOrderStop> stops;
    const auto read = [&](uint32_t coord, uint32_t addr) {
        Dsv41PfOrderStop stop{coord, {}};
        read_tile_bytes(api, home, coord, addr, &stop.order, sizeof(stop.order));
        if (stop.order.row != 0u) {
            stops.push_back(stop);
        }
    };
    read(step.chips[home].owners[TT_DSV41_DEALER], TT_DSV41_PF_DEAL_ORDER_ADDR);
    for (const Dsv41Member &m : step.chips[home].plan.members) {
        read(m.coord, TT_DSV41_PF_ORDER_ADDR);
    }
    return stops;
}

// A stopped reader of home chip `home` in words: the tile, the reader, the row and the place it held.
static std::string dsv41_pf_order_report(size_t home, const Dsv41PfOrderStop &stop) {
    static constexpr std::array<const char *, 5> readers{"its gate's walk", "its deals", "its TRISC0", "its BRISC",
                                                         "its BRISC's cues (the row its run's first)"};
    const TtDsv41PfOrder &order = stop.order;
    return worker_name(home, stop.coord) + " stopped on a row out of its order: " +
           (order.reader < readers.size() ? readers[order.reader] : "a reader it does not name") + " took launch row " +
           std::to_string(order.row - 1u) + " at the place of run " + std::to_string(order.at.run) + " (step " +
           std::to_string(order.at.step) + ", run " + std::to_string(order.at.of_step) + " of the step, first row " +
           std::to_string(order.at.first) + ")";
}

static std::string npf_wedge_dump(TtSimApi &api, size_t chip);

// A stopped launch's chip the host has lost on NoC 0: the first of the launch's tiles (`tiles`, by chip) that no
// longer answers its reads there, with the chip's NoCs read over NoC 1 where it answers on that (npf_wedge_dump);
// none when every tile answers. A stop report reads thousands of words, each at such a chip another PCIe error, so
// the report of a launch that lost a chip is this alone.
static std::string dsv41_pf_lost_chip(TtSimApi &api, const Dsv41Step &step,
                                      const std::vector<std::vector<uint32_t>> &tiles) {
    for (size_t chip = 0; chip < step.chips.size(); ++chip) {
        for (uint32_t coord : dsv41_chip_tiles(step, tiles, chip)) {
            if (tile_answers(api, chip, coord)) {
                continue;
            }
            const ScratchOnNoc1 noc1;
            const std::string named = worker_name(chip, coord) + " (" + dsv41_role(step, chip, coord) + ")";
            return tile_answers(api, chip, coord)
                       ? named + " answers the host on NoC 1 alone" + npf_wedge_dump(api, chip)
                       : named + " answers the host on neither NoC";
        }
    }
    return "";
}

// A stopped launch's chips' NoCs as the stop left them, a line a chip (npf_wedge_dump, its lines to stderr): its DRAM
// endpoints with requests unanswered and its workers with requests out.
static std::string dsv41_pf_nocs_report(TtSimApi &api, size_t chips) {
    std::string report = "\n  the chips' NoCs as the stop left them:";
    for (size_t chip = 0; chip < chips; ++chip) {
        report += "\n    chip " + std::to_string(chip) + npf_wedge_dump(api, chip);
    }
    return report;
}

// The home chip's side of the q pieces of the run of `rows` rows that last took run slot `run`, of its first `are`
// (its rows that are rows): each piece's flag line as its lander and the dealer stamped it ([row][place],
// TtDsv41PfQFlag) and the chip's wall clock at the launch's go.
struct Dsv41PfHomeTimes {
    std::vector<TtDsv41PfQFlag> flags;
    uint32_t go;
};
static Dsv41PfHomeTimes dsv41_pf_home_times(TtSimApi &api, const Dsv41Step &step, size_t home, uint32_t rows,
                                            uint32_t are, uint32_t run) {
    const uint32_t dealer = step.chips[home].owners[TT_DSV41_DEALER];
    Dsv41PfHomeTimes t{std::vector<TtDsv41PfQFlag>(size_t(are) * TT_DSV41_BLOCK_CHIPS), dsv41_pf_go(api, home, dealer)};
    read_tile_bytes(api, home, dealer, dsv41_pf_deal_q_flag(dsv41_pf_launch_row(rows, run, 0u), 0u), t.flags.data(),
                    t.flags.size() * sizeof(TtDsv41PfQFlag));
    return t;
}

// The latest of the chains' latest stamps of `stage`.
static double dsv41_pf_latest(const std::vector<Dsv41PfChainTimes> &chains, Dsv41PfStamp stage) {
    double latest = -1e30;
    for (const Dsv41PfChainTimes &c : chains) {
        latest = std::max(latest, c.latest[stage]);
    }
    return latest;
}

// A list's median, least and most, as a report's words.
static std::string dsv41_pf_spread(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    char text[64];
    std::snprintf(text, sizeof(text), "%.0f (%.0f to %.0f)", v[v.size() / 2u], v.front(), v.back());
    return text;
}

// Pair `pair`'s back credit over `chains` in run order (Dsv41PfPairTimes), a line; nothing of a pair without one.
// The credit binds a chip where it is in after the pair's last o was repacked there.
static void dsv41_pf_credit_line(const std::vector<Dsv41PfChainTimes> &chains, size_t pair) {
    if (chains.front().pairs[pair].credit_waits.empty()) {
        return;
    }
    std::printf("    pair %zu's back credit (a wo_a caster's wait for the pair before through its shared expert), "
                "chains in run order: a caster's first ask to the credit in, us, median (least to most)",
                pair);
    for (size_t c = 0; c < chains.size(); ++c) {
        std::printf("%s%s", c ? " / " : " ", dsv41_pf_spread(chains[c].pairs[pair].credit_waits).c_str());
    }
    std::printf("; a chip's credit in after the pair before's site was done there");
    for (size_t c = 0; c < chains.size(); ++c) {
        std::printf("%s%s", c ? " / " : " ", dsv41_pf_spread(chains[c].pairs[pair].credit_after_site).c_str());
    }
    std::printf("; a chip's credit in after its pair's last o was repacked there (before it where negative)");
    for (size_t c = 0; c < chains.size(); ++c) {
        std::printf("%s%s", c ? " / " : " ", dsv41_pf_spread(chains[c].pairs[pair].credit_after_o).c_str());
    }
    std::printf("; it binds (in after the o)");
    for (size_t c = 0; c < chains.size(); ++c) {
        const std::vector<double> &after = chains[c].pairs[pair].credit_after_o;
        std::vector<double> bound;
        std::copy_if(after.begin(), after.end(), std::back_inserter(bound), [](double us) { return us > 0.0; });
        std::printf("%s on %zu of %zu chips%s", c ? " /" : "", bound.size(), after.size(),
                    bound.empty() ? "" : (" by " + dsv41_pf_spread(bound) + " us").c_str());
    }
    std::printf("\n");
}

// The chains' stages by pair of the layer, a line a pair, in a launch of pairs in time (nothing at one pair a
// layer): the stages a pair's own summers and jobs stamp, its back (its last o repacked to its site done) and its
// jobs' times, then its back credit's line.
static void dsv41_pf_pair_lines(const std::vector<Dsv41PfChainTimes> &chains) {
    const size_t pairs = chains.front().pairs.size();
    for (size_t pair = 0; pairs > 1u && pair < pairs; ++pair) {
        std::printf("    pair %zu's stages, us after the launch's go (each chain's latest chip; chains in run order):",
                    pair);
        for (size_t stage = 0; stage < dsv41_pf_stamps; ++stage) {
            if (stage == dsv41_pf_stamp_relayed) {
                continue;
            }
            std::printf("%s %s", stage ? "," : "", dsv41_pf_stamp_names[stage]);
            for (size_t c = 0; c < chains.size(); ++c) {
                std::printf("%s%.0f", c ? " / " : " ", chains[c].pairs[pair].latest[stage]);
            }
        }
        std::printf(", its back (its last o repacked to its site done)");
        std::array<std::vector<double>, dsv41_pf_job_kinds> jobs;
        for (size_t c = 0; c < chains.size(); ++c) {
            const Dsv41PfPairTimes &of = chains[c].pairs[pair];
            std::printf("%s%.0f", c ? " / " : " ", of.latest[dsv41_pf_stamp_site] - of.latest[dsv41_pf_stamp_repacked]);
            for (size_t kind = 0; kind < dsv41_pf_job_kinds; ++kind) {
                jobs[kind].insert(jobs[kind].end(), of.jobs[kind].begin(), of.jobs[kind].end());
            }
        }
        std::printf("; a job's us, median (least to most): q_a/kv %s, q_b %s, wo_a %s, wo_b %s\n",
                    dsv41_pf_spread(jobs[dsv41_pf_job_qkv]).c_str(), dsv41_pf_spread(jobs[dsv41_pf_job_q_b]).c_str(),
                    dsv41_pf_spread(jobs[dsv41_pf_job_wo_a]).c_str(), dsv41_pf_spread(jobs[dsv41_pf_job_wo_b]).c_str());
        dsv41_pf_credit_line(chains, pair);
    }
}

// A launch's times as the report's lines: the chains' stages, the home chip's pieces and rows by chain, its landers
// (a lander takes a piece off its ring and writes it to DRAM, and takes the next once the writes have left the ring,
// the piece's flag following their acknowledgements: the time between two takes is a piece's whole cost while pieces
// wait in the ring), the chip's own rate, the layer's cycle after the layer `before` (none: the launch's first, from
// the go), and with `groups` each repack group's way from its chain to its deal. The run's rows are those the home
// chip holds stamps of, its rows that are rows (Dsv41PfHomeTimes): a chain or a repack group with none has no line.
// Returns the cycle's E and C.
struct Dsv41PfCycle {
    double e, c;
};
static Dsv41PfCycle dsv41_pf_pass_times(const Dsv41Step &step, size_t home,
                                        const std::vector<Dsv41PfChainTimes> &chains, const Dsv41PfHomeTimes &h,
                                        const std::vector<Dsv41PfChainTimes> *before, bool groups) {
    constexpr uint32_t places = TT_DSV41_BLOCK_CHIPS, group_rows = TT_DSV41_Q_GROUP_ROWS;
    const uint32_t block_rows = dsv41_shape(dsv41_pf_tops_users).block_rows, block_groups = block_rows / group_rows;
    const double mhz = step.chips[home].mhz;
    const auto us = [&](uint32_t stamp) { return double(int32_t(stamp - h.go)) / mhz; };
    std::printf("    the chains' stages, us after the launch's go (each chain's latest chip; chains in run order):");
    for (size_t stage = 0; stage < dsv41_pf_stamps; ++stage) {
        std::printf("%s %s", stage ? "," : "", dsv41_pf_stamp_names[stage]);
        for (size_t c = 0; c < chains.size(); ++c) {
            std::printf("%s%.0f", c ? " / " : " ", chains[c].latest[stage]);
        }
    }
    std::array<std::vector<double>, dsv41_pf_job_kinds> jobs;
    for (const Dsv41PfChainTimes &c : chains) {
        for (size_t kind = 0; kind < dsv41_pf_job_kinds; ++kind) {
            jobs[kind].insert(jobs[kind].end(), c.jobs[kind].begin(), c.jobs[kind].end());
        }
    }
    std::printf("; a job's us, median (least to most): q_a/kv %s, q_b %s, wo_a %s, wo_b %s\n",
                dsv41_pf_spread(jobs[dsv41_pf_job_qkv]).c_str(), dsv41_pf_spread(jobs[dsv41_pf_job_q_b]).c_str(),
                dsv41_pf_spread(jobs[dsv41_pf_job_wo_a]).c_str(), dsv41_pf_spread(jobs[dsv41_pf_job_wo_b]).c_str());
    dsv41_pf_pair_lines(chains);
    // The chips' send gates: the q sends' hold counts from each repacker tile's own (TtDsv41PfChainLine q_pace).
    const auto least_to_most = [](const std::vector<double> &v) {
        char text[48];
        std::snprintf(text, sizeof(text), "%.0f to %.0f", *std::min_element(v.begin(), v.end()),
                      *std::max_element(v.begin(), v.end()));
        return std::string(text);
    };
    std::printf("    the chains' chips by chip, us after the go, least to most over a chain's chips (chains in run "
                "order): a chip's last q_b job done");
    for (size_t c = 0; c < chains.size(); ++c) {
        std::printf("%s%s", c ? " / " : " ", least_to_most(chains[c].gates).c_str());
    }
    std::printf(", its first repack group's q pieces sent");
    for (size_t c = 0; c < chains.size(); ++c) {
        std::vector<double> first;
        for (size_t at = 0; at < chains[c].sent.size(); at += block_groups) {
            first.push_back(chains[c].sent[at]);
        }
        std::printf("%s%s", c ? " / " : " ", least_to_most(first).c_str());
    }
    std::printf("\n");
    // A row: its last piece taken, the row seen whole in run order, and dealt.
    struct Row {
        double taken, whole, dealt;
    };
    std::vector<Row> rows(h.flags.size() / places);
    std::vector<double> order_waits, ask_waits;
    // A lander by its hub: when it took each piece, and its pieces by chain.
    struct Lander {
        std::vector<double> taken;
        std::vector<size_t> pieces;
    };
    std::map<uint32_t, Lander> landers;
    for (size_t r = 0; r < rows.size(); ++r) {
        const TtDsv41PfQFlag *f = &h.flags[r * places];
        rows[r] = {-1e30, us(f[TT_DSV41_PF_Q_FLAG_WHOLE].dealer), us(f[TT_DSV41_PF_Q_FLAG_DEALT].dealer)};
        for (uint32_t p = 0; p < places; ++p) {
            rows[r].taken = std::max(rows[r].taken, us(f[p].taken));
            Lander &lander = landers[f[p].hub];
            lander.taken.push_back(us(f[p].taken));
            lander.pieces.resize(chains.size());
            ++lander.pieces[r / block_rows];
        }
        order_waits.push_back(rows[r].whole - rows[r].taken);
        ask_waits.push_back(rows[r].dealt - rows[r].whole);
    }
    const auto later = [](const Row &a, const Row &b) { return a.taken < b.taken; };
    std::printf("    the home chip's rows by chain, us after the go:");
    // The run's rows of a span of `count` run rows from `first`: its end among them.
    const auto rows_end = [&](size_t first, size_t count) { return std::min(first + count, rows.size()); };
    for (size_t c = 0; c * block_rows < rows.size(); ++c) {
        const size_t chain_end = rows_end(c * block_rows, block_rows);
        std::vector<double> taken, way;
        for (size_t at = c * block_rows * places; at < chain_end * places; ++at) {
            taken.push_back(us(h.flags[at].taken));
        }
        // A repacker's group's last piece taken at the home chip, after the repacker had sent the group's.
        for (uint32_t at = 0; at < places * block_groups; ++at) {
            const uint32_t p = at / block_groups, group = uint32_t(c) * block_rows + at % block_groups * group_rows;
            if (group >= rows.size()) {
                continue;
            }
            double last = -1e30;
            for (size_t r = group; r < rows_end(group, group_rows); ++r) {
                last = std::max(last, us(h.flags[r * places + p].taken));
            }
            way.push_back(last - chains[c].sent[at]);
        }
        const auto first_row = rows.begin() + ptrdiff_t(c * block_rows), end_row = rows.begin() + ptrdiff_t(chain_end);
        std::printf("%s chain %zu's pieces taken off the landers' rings from %.0f to %.0f, a repacker's group's last "
                    "piece taken %s us after the repacker had sent the group, its rows' last pieces taken from %.0f "
                    "to %.0f, its rows whole in run order from %.0f to %.0f and dealt from %.0f to %.0f",
                    c ? ";" : "", c, *std::min_element(taken.begin(), taken.end()),
                    *std::max_element(taken.begin(), taken.end()), dsv41_pf_spread(way).c_str(),
                    std::min_element(first_row, end_row, later)->taken,
                    std::max_element(first_row, end_row, later)->taken, first_row->whole, (end_row - 1)->whole,
                    first_row->dealt, (end_row - 1)->dealt);
    }
    std::printf("; a row was whole in run order %s us after its last piece was taken, and dealt to a quad's ask %s "
                "us after that\n",
                dsv41_pf_spread(order_waits).c_str(), dsv41_pf_spread(ask_waits).c_str());
    // The chip's own rate under the pass: its deals once the first chain's rows are whole, while pieces still land
    // and after the last, beside the landers' pieces as rows.
    const double first_whole = rows[rows_end(0u, block_rows) - 1u].whole;
    double first_taken = 1e30, last_taken = -1e30;
    for (const TtDsv41PfQFlag &f : h.flags) {
        first_taken = std::min(first_taken, us(f.taken));
        last_taken = std::max(last_taken, us(f.taken));
    }
    std::vector<double> landing, landed;
    for (const Row &row : rows) {
        if (row.dealt >= first_whole) {
            (row.dealt <= last_taken ? landing : landed).push_back(row.dealt);
        }
    }
    const auto a_row = [](const std::vector<double> &dealt) {
        return dealt.size() < 2u ? 0.0 : (dealt.back() - dealt.front()) / double(dealt.size() - 1u);
    };
    std::printf("    the home chip's rate: its landers took the run's %zu pieces from %.0f to %.0f us, %.3f us a row; "
                "from its first chain's rows whole (%.0f us) to the last piece taken it dealt %zu rows at %.3f us a "
                "row, after it %zu at %.3f\n",
                h.flags.size(), first_taken, last_taken, (last_taken - first_taken) / double(rows.size()), first_whole,
                landing.size(), a_row(landing), landed.size(), a_row(landed));
    const double began = before ? dsv41_pf_latest(*before, dsv41_pf_stamp_site) : 0.0,
                 x_attn = before ? dsv41_pf_latest(chains, dsv41_pf_stamp_x_attn) : 0.0,
                 repacked = dsv41_pf_latest(chains, dsv41_pf_stamp_repacked),
                 site = dsv41_pf_latest(chains, dsv41_pf_stamp_site), dealt = rows.back().dealt;
    std::printf("    the layer's cycle, us: E (the layer before's last site to this one's last x_attn out) %.0f, F (on "
                "to the first piece at the home chip; from the go in the launch's first layer) %.0f, W (to its first "
                "chain whole in run order) %.0f, N (to its last deal) %.0f, %.3f a row, the last deal to the last o "
                "repacked %.0f, T (to the last chain's site done) %.0f; C (the last site after the layer before's) "
                "%.0f\n",
                x_attn - began, first_taken - x_attn, first_whole - first_taken, dealt - first_whole,
                (dealt - first_whole) / double(rows.size()), repacked - dealt, site - repacked, site - began);
    std::printf("    the home chip's landers:");
    for (auto &[hub, lander] : landers) {
        std::vector<double> &taken = lander.taken, gaps;
        std::sort(taken.begin(), taken.end());
        for (size_t i = 1; i < taken.size(); ++i) {
            gaps.push_back(taken[i] - taken[i - 1u]);
        }
        std::sort(gaps.begin(), gaps.end());
        std::printf(" %s took %zu pieces (by chain", worker_name(home, hub).c_str(), taken.size());
        for (size_t pieces : lander.pieces) {
            std::printf(" %zu", pieces);
        }
        // A lander that took one piece has no gap.
        gaps.resize(std::max<size_t>(gaps.size(), 1u));
        std::printf(") from %.0f to %.0f us, the next %.3f us after one (median; a tenth over %.3f);", taken.front(),
                    taken.back(), gaps[gaps.size() / 2u], gaps[gaps.size() * 9u / 10u]);
    }
    std::printf(" %zu of the chip's %zu hubs\n", landers.size(), dsv41_pf_chip_hubs(step, home).size());
    for (size_t c = 0; groups && c * block_rows < rows.size(); ++c) {
        std::printf("    chain %zu's repack groups in run order, us after the go, sent (its 8 repackers' latest) > its "
                    "last piece taken > whole in run order > its first row dealt:",
                    c);
        for (uint32_t g = 0; c * block_rows + g * group_rows < rows.size() && g < block_groups; ++g) {
            double sent = -1e30;
            for (uint32_t p = 0; p < places; ++p) {
                sent = std::max(sent, chains[c].sent[p * block_groups + g]);
            }
            const size_t group = c * block_rows + g * group_rows;
            const auto first_row = rows.begin() + ptrdiff_t(group),
                       end_row = rows.begin() + ptrdiff_t(rows_end(group, group_rows));
            std::printf(" %.0f>%.0f>%.0f>%.0f", sent, std::max_element(first_row, end_row, later)->taken,
                        (end_row - 1)->whole, first_row->dealt);
        }
        std::printf("\n");
    }
    return {x_attn - began, site - began};
}

// A layer's E and C by the stamps of `chains`: after the layer `before`'s last site (none: the launch's first, from
// the go), its last x_attn out and its last site.
static Dsv41PfCycle dsv41_pf_cycle(const std::vector<Dsv41PfChainTimes> &chains,
                                   const std::vector<Dsv41PfChainTimes> *before) {
    const double began = before ? dsv41_pf_latest(*before, dsv41_pf_stamp_site) : 0.0,
                 x_attn = before ? dsv41_pf_latest(chains, dsv41_pf_stamp_x_attn) : 0.0,
                 site = dsv41_pf_latest(chains, dsv41_pf_stamp_site);
    return {x_attn - began, site - began};
}

// The cycle of a layer whose flag lines at the home chip a later run of its slot wrote over: its E and C by the
// chains' stamps alone, a line, and its stages by chain, a line.
static Dsv41PfCycle dsv41_pf_chain_cycle(const std::vector<Dsv41PfChainTimes> &chains,
                                         const std::vector<Dsv41PfChainTimes> *before) {
    const Dsv41PfCycle cycle = dsv41_pf_cycle(chains, before);
    std::printf(
        "    the layer's cycle, us, by the chains' stamps (its pieces' stamps at the home chip are written over "
        "by the run that took its slot again): E %.0f, C %.0f; the chains' stages, us after the layer before's last "
        "site (the latest chain's):",
        cycle.e, cycle.c);
    const double began = before ? dsv41_pf_latest(*before, dsv41_pf_stamp_site) : 0.0;
    for (size_t stage = 0; stage < dsv41_pf_stamps; ++stage) {
        std::printf("%s %s %.0f", stage ? "," : "", dsv41_pf_stamp_names[stage],
                    dsv41_pf_latest(chains, Dsv41PfStamp(stage)) - began);
    }
    std::printf("\n    its stages by chain, each chain's latest chip, chains in run order:");
    for (size_t stage = 0; stage < dsv41_pf_stamps; ++stage) {
        std::printf("%s %s", stage ? "," : "", dsv41_pf_stamp_names[stage]);
        for (size_t c = 0; c < chains.size(); ++c) {
            std::printf("%s%.0f", c ? " / " : " ", chains[c].latest[stage] - began);
        }
    }
    std::printf("\n");
    return cycle;
}

// The FFN half of a launch's layer by the stages a chain's chip stamps for it, in the half's order: the pass
// before's attention site done at its summers and their x_ffn slices' writes issued; at its owners the column groups
// in and the users' next rows handed; its router tiles' last pieces in and their partials packed; its reducers' last
// piece in and their candidates made; at its owners the candidates sent, the last place's in and the routes made, the
// counts (the markers) out and the rows out; at its dealer the markers all in with the deal made, the first line cast
// and the last; its members' last downs done and its gatherers' last unit gathered; at its summers the ranks in, the
// sum, and x_attn out.
enum Dsv41PfFfnStage : size_t {
    dsv41_pf_ffn_site,
    dsv41_pf_ffn_x_out,
    dsv41_pf_ffn_groups_in,
    dsv41_pf_ffn_handed,
    dsv41_pf_ffn_router_in,
    dsv41_pf_ffn_router,
    dsv41_pf_ffn_reduce_in,
    dsv41_pf_ffn_reduced,
    dsv41_pf_ffn_candidates,
    dsv41_pf_ffn_route_in,
    dsv41_pf_ffn_routed,
    dsv41_pf_ffn_counts,
    dsv41_pf_ffn_rows_out,
    dsv41_pf_ffn_markers,
    dsv41_pf_ffn_first_line,
    dsv41_pf_ffn_last_line,
    dsv41_pf_ffn_downs,
    dsv41_pf_ffn_gathered,
    dsv41_pf_ffn_ranks_in,
    dsv41_pf_ffn_summed,
    dsv41_pf_ffn_x_attn,
    dsv41_pf_ffn_stages
};
constexpr std::array<const char *, dsv41_pf_ffn_stages> dsv41_pf_ffn_stage_names = {
    "site done",  "x_ffn out",      "groups in",     "rows handed", "router in",  "partials", "reducers in",
    "reduced",    "candidates out", "candidates in", "routed",      "counts out", "rows out", "markers in",
    "first line", "last line",      "downs done",    "gathered",    "ranks in",   "summed",   "x_attn out"};

// Each chain chip's latest stamp of each stage of the FFN half of layer `layer` (pass `layer`'s, after pass
// `layer` - 1's attention), us after the launch's go by the chip's own clock, [chain chip][stage]. The stamps of
// what routes a layer are kept by the pass before it; a summer's hold TT_DSV41_SUM_PROFILE_PASSES passes.
using Dsv41PfFfnTimes = std::vector<std::array<double, dsv41_pf_ffn_stages>>;
static Dsv41PfFfnTimes dsv41_pf_ffn_times(TtSimApi &api, const Dsv41Step &step, const std::vector<size_t> &chain_chips,
                                          uint32_t layer) {
    constexpr uint32_t users = dsv41_pf_tops_users, kept = TT_DSV41_MOE_PROFILE_PASSES;
    const uint32_t before = (layer - 1u) % kept, at = layer % kept;
    std::array<double, dsv41_pf_ffn_stages> none;
    none.fill(-1e30);
    Dsv41PfFfnTimes times(chain_chips.size(), none);
    host_parallel(chain_chips.size(), [&](size_t i) {
        const size_t chip = chain_chips[i];
        const Dsv41StepChip &c = step.chips[chip];
        const uint32_t go = dsv41_pf_go(api, chip, c.owners[0]);
        const auto later = [&](size_t stage, uint32_t stamp) {
            times[i][stage] = std::max(times[i][stage], double(int32_t(stamp - go)) / c.mhz);
        };
        const auto words = [&](uint32_t coord, uint32_t addr, uint32_t slot, uint32_t count) {
            std::array<uint32_t, 4> w{};
            read_tile_bytes(api, chip, coord, addr + slot * count * 4u, w.data(), count * 4u);
            return w;
        };
        const Dsv41Summers summers = dsv41_summers(c.plan, users);
        for (uint32_t s = 0; s < summers.count; ++s) {
            uint32_t w[8];
            const uint32_t profile = TT_DSV41_MOE_SUM_PROFILE_ADDR;
            read_tile_bytes(api, chip, summers.coords[s], profile + 32u * ((layer - 1u) % TT_DSV41_SUM_PROFILE_PASSES),
                            w, sizeof(w));
            later(dsv41_pf_ffn_site, w[4]);
            later(dsv41_pf_ffn_x_out, w[5]);
            read_tile_bytes(api, chip, summers.coords[s], profile + 32u * (layer % TT_DSV41_SUM_PROFILE_PASSES), w,
                            sizeof(w));
            later(dsv41_pf_ffn_ranks_in, w[0]);
            later(dsv41_pf_ffn_summed, w[1]);
            later(dsv41_pf_ffn_x_attn, w[2]);
        }
        for (uint32_t owner : c.owners) {
            const std::array<uint32_t, 4> summed = words(owner, TT_DSV41_OWNER_PROFILE_ADDR, before, 4u),
                                          route = words(owner, TT_DSV41_OWNER_ROUTE_STAMPS_ADDR, before, 4u),
                                          sent = words(owner, TT_DSV41_OWNER_PROFILE_ADDR, at, 4u);
            later(dsv41_pf_ffn_groups_in, summed[1]);
            later(dsv41_pf_ffn_handed, summed[2]);
            later(dsv41_pf_ffn_route_in, route[0]);
            later(dsv41_pf_ffn_routed, route[1]);
            later(dsv41_pf_ffn_candidates, route[2]);
            later(dsv41_pf_ffn_counts, sent[3]);
            later(dsv41_pf_ffn_rows_out, sent[0]);
        }
        for (uint32_t router : c.routers) {
            const std::array<uint32_t, 4> w = words(router, TT_DSV41_ROUTER_STAMPS_ADDR, before, 2u);
            later(dsv41_pf_ffn_router_in, w[0]);
            later(dsv41_pf_ffn_router, w[1]);
        }
        for (uint32_t k = 0; k < TT_DSV41_BLOCK_CHIPS; ++k) {
            const std::array<uint32_t, 4> w =
                words(dsv41_reducer(c.plan, k).coord, TT_DSV41_REDUCE_STAMPS_ADDR, before, 2u);
            later(dsv41_pf_ffn_reduce_in, w[0]);
            later(dsv41_pf_ffn_reduced, w[1]);
        }
        const std::array<uint32_t, 4> deal = words(c.owners[TT_DSV41_DEALER], TT_DSV41_OWNER_DEAL_PROFILE_ADDR, at, 4u);
        later(dsv41_pf_ffn_markers, deal[0]);
        later(dsv41_pf_ffn_first_line, deal[1]);
        later(dsv41_pf_ffn_last_line, deal[2]);
        for (const Dsv41Member &m : c.plan.members) {
            // A dot member runs no unit and stamps none.
            if (dsv41_plan_dot(c.plan, uint32_t(&m - c.plan.members.data()))) {
                continue;
            }
            later(dsv41_pf_ffn_downs, words(m.coord, TT_DSV41_MOE_TIMELINE_ADDR, at, 4u)[3]);
            if (m.coord == dsv41_gatherer(c.plan, m.expert, 0u).coord ||
                m.coord == dsv41_gatherer(c.plan, m.expert, 1u).coord) {
                later(dsv41_pf_ffn_gathered, words(m.coord, TT_DSV41_MOE_GATHER_PROFILE_ADDR, at, 2u)[1]);
            }
        }
    });
    return times;
}

// Layer `layer`'s FFN half by its stages, three lines: each stage's latest chain chip after the layer before's last
// site (a stage's time on from the stage before's is the launch's, as the cycle's parts are: they sum to E); the
// stages of the chip whose x_attn is out last, by its own stamps; and each stage's earliest chip's latest, which
// with the first says how far apart the chips are in it.
static void dsv41_pf_ffn_stages_line(const Dsv41PfFfnTimes &times, const std::vector<size_t> &chain_chips,
                                     uint32_t layer) {
    std::array<double, dsv41_pf_ffn_stages> latest, earliest;
    std::array<size_t, dsv41_pf_ffn_stages> by{};
    latest.fill(-1e30);
    earliest.fill(1e30);
    for (size_t i = 0; i < times.size(); ++i) {
        for (size_t stage = 0; stage < dsv41_pf_ffn_stages; ++stage) {
            by[stage] = times[i][stage] > latest[stage] ? i : by[stage];
            latest[stage] = std::max(latest[stage], times[i][stage]);
            earliest[stage] = std::min(earliest[stage], times[i][stage]);
        }
    }
    const double began = latest[dsv41_pf_ffn_site];
    const size_t ends = by[dsv41_pf_ffn_x_attn];
    std::string all, own, first;
    for (size_t stage = 0; stage < dsv41_pf_ffn_stages; ++stage) {
        char text[96];
        std::snprintf(text, sizeof(text), "%s %s %.0f (chip %zu)", stage ? "," : "", dsv41_pf_ffn_stage_names[stage],
                      latest[stage] - began, chain_chips[by[stage]]);
        all += text;
        std::snprintf(text, sizeof(text), "%s %.0f", stage ? "," : "", times[ends][stage] - began);
        own += text;
        std::snprintf(text, sizeof(text), "%s %.0f", stage ? "," : "", earliest[stage] - began);
        first += text;
    }
    std::printf(
        "   layer %u's FFN half by stage, us after the layer before's last site, each stage's latest chain chip "
        "(E is the last):%s\n"
        "   layer %u's FFN half on chip %zu, whose x_attn is out last, its own stamps in the same order:%s\n"
        "   layer %u's FFN half, each stage's earliest chain chip's:%s\n",
        layer, all.c_str(), layer, chain_chips[ends], own.c_str(), layer, first.c_str());
}

// The chip of slot `slot` of the chains' chips' expert slots in run order (TT_DSV41_CHIP_EXPERTS a chip).
static size_t dsv41_pf_slot_chip(const Dsv41Step &step, const std::vector<uint32_t> &chains, uint32_t slot) {
    const uint32_t at = slot / TT_DSV41_CHIP_EXPERTS;
    return step.block_chips[chains[at / TT_DSV41_BLOCK_CHIPS] * TT_DSV41_BLOCK_CHIPS + at % TT_DSV41_BLOCK_CHIPS];
}

// The global expert of slot `slot` of the chains' chips' expert slots in run order.
static uint16_t dsv41_pf_slot_expert(const Dsv41Step &step, const std::vector<uint32_t> &chains, uint32_t slot) {
    return uint16_t(dsv41_pf_slot_chip(step, chains, slot) * TT_DSV41_CHIP_EXPERTS + slot % TT_DSV41_CHIP_EXPERTS);
}

// The step bench's hot rule (dsv41_hot_picks) over a run of `chains` chains of `block_rows` rows and their chips'
// `slots` slots in run order, [run row][rank]: one slot at `hot` rows, spread over the chains in turn and each
// chain's rows in bit-reversed order, a row's other picks over the other chips' slots in turn.
static std::vector<uint32_t> dsv41_pf_hot_slots(uint32_t chains, uint32_t block_rows, uint32_t slots, uint32_t hot) {
    constexpr uint32_t teams = TT_DSV41_CHIP_EXPERTS, top = TT_DSV41_TOP_K, hot_chip = 5u, hot_team = 3u;
    const uint32_t rows = chains * block_rows, others = slots - teams;
    if (!std::has_single_bit(block_rows) || hot > rows || slots <= hot_chip * teams + teams) {
        throw std::runtime_error("prefill pass: " + std::to_string(hot) + " hot rows of " + std::to_string(rows) +
                                 " in chains of " + std::to_string(block_rows) +
                                 ": a chain's rows are a power of two and the run holds the hot expert's");
    }
    const uint32_t bits = uint32_t(std::countr_zero(block_rows));
    std::vector<uint32_t> picked(size_t(rows) * top);
    uint32_t at = 0;
    for (uint32_t i = 0; i < rows; ++i) {
        uint32_t row = 0;
        for (uint32_t b = 0; b < bits; ++b) {
            row |= (i / chains >> b & 1u) << (bits - 1u - b);
        }
        uint32_t *slot = &picked[(size_t(i % chains) * block_rows + row) * top];
        const uint32_t own = i < hot ? 1u : 0u;
        for (uint32_t k = 0; k < own; ++k) {
            slot[k] = hot_chip * teams + hot_team;
        }
        for (uint32_t k = own; k < top; ++k, ++at) {
            const uint32_t other = at % others;
            slot[k] = other < hot_chip * teams ? other : other + teams;
        }
    }
    return picked;
}

// The launch's rows a unit of the expert stage, its image's (dsv41_prefill_launch_units).
static uint32_t dsv41_pf_unit_rows() {
    return dsv41_prefill_image().lay.unit_rows;
}

// The picks of a launch's FFN half as dealt (the bench's Dsv41Picks, dsv41_deal_picks): run row r's rank k on the
// global expert slot `slots`[r][k], TT_DSV41_NO_SLOT for none.
static Dsv41Picks dsv41_pf_dealt(const Dsv41Step &step, const std::vector<uint32_t> &chains,
                                 const std::vector<uint16_t> &slots) {
    constexpr uint32_t users = dsv41_pf_tops_users, top = TT_DSV41_TOP_K;
    Dsv41Picks picks;
    picks.layers = 1u;
    picks.rows = uint32_t(step.chips.size()) * users;
    picks.slots = dsv41_pf_unit_rows();
    picks.expert.assign(size_t(picks.rows) * top, uint16_t(TT_DSV41_NO_SLOT));
    for (size_t i = 0; i < slots.size(); ++i) {
        picks.expert[size_t(dsv41_pf_chain_user(step, chains, uint32_t(i / top))) * top + i % top] = slots[i];
    }
    dsv41_deal_picks(picks);
    return picks;
}

// --hot's picks (decode's owners' table at TT_DSV41_OWNER_PICKS_ADDR, by the bench's dsv41_picks): the hot rule
// (dsv41_pf_hot_slots) over the slots of the chains' chips. Host-laid, that flag's bench input: its device producer
// is the routers' routes on weights that route so (real weights, or a synthetic router's bias).
static Dsv41Picks dsv41_pf_hot_picks(const Dsv41Step &step, const std::vector<uint32_t> &chains, uint32_t hot) {
    const uint32_t block_rows = dsv41_shape(dsv41_pf_tops_users).block_rows;
    std::vector<uint16_t> slots;
    for (uint32_t slot :
         dsv41_pf_hot_slots(uint32_t(chains.size()), block_rows,
                            uint32_t(chains.size()) * TT_DSV41_BLOCK_CHIPS * TT_DSV41_CHIP_EXPERTS, hot)) {
        slots.push_back(dsv41_pf_slot_expert(step, chains, slot));
    }
    return dsv41_pf_dealt(step, chains, slots);
}

// A copy as a prefill load lays it (tt_dsv41_prefill_load.cpp): release expert `expert`'s strips of layer slot `slot`
// in the lanes of a chip's held expert `held`, the slot's lane at `dram` of every channel.
struct Dsv41PfCopy {
    uint32_t slot, held, dram, expert;
};
void dsv41_pf_lay_copies(TtSimApi &api, size_t chip, uint32_t place, uint32_t users, const Dsv41MoePlan &plan,
                         const std::vector<Dsv41PfCopy> &copies,
                         const std::function<Dsv41ExpertStrips(const Dsv41PfCopy &)> &strips);
uint32_t dsv41_pf_copy_halves(const std::vector<Dsv41PfCopy> &copies);
void dsv41_pf_require_synthetic_halves(TtSimApi &api, size_t chip, uint32_t halves);

// Copy `copy` of chip `chip`, whose load holds the Engram buckets `buckets` (bit m: module m's), of `expert`'s strips
// of layer slot `slot`. A chip holds the copies its buckets leave halves for (dsv41_pf_chip_copies): one past them is
// refused by name, before anything is written.
static Dsv41PfCopy dsv41_pf_copy(size_t chip, uint32_t buckets, uint32_t slot, uint32_t copy, uint32_t expert) {
    if (copy >= dsv41_pf_chip_copies(buckets)) {
        throw std::runtime_error(
            "prefill load: chip " + std::to_string(chip) + " holds " + std::to_string(std::popcount(buckets)) +
            " Engram buckets and so " + std::to_string(TT_DSV41_CHIP_EXPERTS + dsv41_pf_chip_copies(buckets)) +
            " held experts: it has no lanes for held expert " + std::to_string(TT_DSV41_CHIP_EXPERTS + copy) +
            " (release expert " + std::to_string(expert) + " of layer slot " + std::to_string(slot) + ")");
    }
    return {slot, TT_DSV41_CHIP_EXPERTS + copy,
            dsv41_pf_copy_dram(dsv41_pf_copy_half(buckets, copy), copy % TT_DSV41_PF_HALF_COPIES, slot), expert};
}

// The rows of each expert by layer of an aggregate table ("DSV41HT1", u32
// layers and experts, then u32 [layer][expert] rows), [layer][expert]: the heat a launch's copies past the home
// block's are placed by. The table is counts alone, what served traffic may leave a box as: a picks file is refused
// by name.
static std::vector<std::vector<uint32_t>> dsv41_pf_read_heat(const std::string &path) {
    std::ifstream in(path, std::ios::binary);
    char magic[8] = {};
    uint32_t h[2] = {}; // layers, experts.
    in.read(magic, sizeof(magic));
    if (in && std::memcmp(magic, "DSV41PK1", 8u) == 0) {
        throw std::runtime_error("prefill pass: " + path +
                                 " is a picks file: --heat takes the table of its rows by layer and expert");
    }
    if (!in.read((char *)h, sizeof(h)) || std::memcmp(magic, "DSV41HT1", 8u) || h[0] == 0u ||
        h[1] != TT_DSV41_EXPERTS) {
        throw std::runtime_error("prefill pass: " + path + " is not a table of layers' rows by " +
                                 std::to_string(TT_DSV41_EXPERTS) + " experts");
    }
    std::vector<std::vector<uint32_t>> heat(h[0], std::vector<uint32_t>(TT_DSV41_EXPERTS));
    for (std::vector<uint32_t> &layer : heat) {
        in.read((char *)layer.data(), std::streamsize(layer.size() * sizeof(uint32_t)));
    }
    if (!in || in.peek() != std::char_traits<char>::eof()) {
        throw std::runtime_error("prefill pass: " + path + " does not hold its " + std::to_string(h[0]) +
                                 " layers' rows and no more");
    }
    return heat;
}

// The chips of the block of `home` by place: those of a launch that run no team, the home chip among them.
static std::vector<uint32_t> dsv41_pf_block_chips(const Dsv41Step &step, size_t home) {
    const uint32_t block = step.places[home] / TT_DSV41_BLOCK_CHIPS;
    std::vector<uint32_t> chips;
    for (uint32_t p = 0; p < TT_DSV41_BLOCK_CHIPS; ++p) {
        chips.push_back(step.block_chips[block * TT_DSV41_BLOCK_CHIPS + p]);
    }
    return chips;
}

// The release expert a chain's chip holds as its copy `copy` of the first TT_DSV41_PF_BUCKET_COPIES
// copies, the chip the chains' `at`-th in run order: the experts homed on the chips
// that run no team (`homes`), in order.
static uint16_t dsv41_pf_copy_expert(const std::vector<uint32_t> &homes, uint32_t at, uint32_t copy) {
    constexpr uint32_t teams = TT_DSV41_CHIP_EXPERTS;
    const uint32_t i = at * TT_DSV41_PF_BUCKET_COPIES + copy;
    return uint16_t(homes[i / teams] * teams + i % teams);
}

// A launch's placement of the chains' chips' held experts, by FFN layer.
// Host-laid: its device producer is the control plane's role that places experts.
struct Dsv41PfPlacement {
    // [bench layer][chain chip in run order][copy]: the release expert whose strips the copy holds.
    std::vector<std::vector<std::vector<uint16_t>>> copies;
    // [bench layer][chain][release expert]: the slot (dsv41_pf_slot) a row of the chain takes the expert at.
    std::vector<std::vector<std::vector<uint16_t>>> placed;
};

// The static table's fit (dsv41_pf_fit_layer). A holder's units of an expert's `rows` expected rows of a layer: the
// rows in units of the built launch's 32 (a 64-row launch runs under the same table) and the half unit an expert's
// last unit on a holder is short of full, whole from a row on and in proportion under one.
static double dsv41_pf_fit_units(double rows) {
    return rows / double(dsv41_built_lay.unit_rows) + 0.5 * std::min(rows, 1.0);
}
// What a chip's `units` cost a layer: their fourth power, as the units tool's fits. A layer ends with its busiest
// chip, and the chips' summed fourth powers are the largest's stand-in that one pair's move can lower.
static double dsv41_pf_fit_cost(double units) {
    const double square = units * units;
    return square * square;
}
// The (chain, expert) pairs a layer's fit tries, the largest. On recorded picks' tables no pair past a layer's
// 57th moved (22 sessions' halves each way, a load's lanes and the bench's): three times that.
constexpr uint32_t dsv41_pf_fit_pairs = 160u;

// One layer's fit of the copies past the homes' experts, from the layer's rows by expert alone (`heat`, an
// aggregate: the table is also the path to re-balance from served traffic). An expert's expected rows of a chain's
// block rows are its share of the layer's rows, and a chip's units dsv41_pf_fit_units of each expert it holds, the
// chip an expert is homed on (`placed` as it comes: every chain's place of it) with every chain's rows. The
// dsv41_pf_fit_pairs largest (chain, expert) pairs, the largest first (of two alike the lower expert, then the
// earlier chain), each go from that chip to the chain chip, of those with a lane left (`lanes`, [chain chip]: the
// copies its load holds) or a copy of the expert already, where the chips' summed dsv41_pf_fit_cost falls most (the
// first in run order of two alike), and stay where none lowers it. `placed` ([chain][release expert]) is a table a
// chain, so a pair may go to a chip outside its chain's block; `copies` ([chain chip][copy]) names an expert once a
// chip, whichever chains take it there, so one copy may serve several chains.
static void dsv41_pf_fit_layer(const std::vector<uint32_t> &heat, const std::vector<size_t> &chain_chips,
                               const std::vector<uint32_t> &lanes, std::vector<std::vector<uint16_t>> &copies,
                               std::vector<std::vector<uint16_t>> &placed) {
    constexpr uint32_t teams = TT_DSV41_CHIP_EXPERTS;
    const uint32_t chains = uint32_t(placed.size());
    const double chain_picks = double(dsv41_shape(dsv41_pf_tops_users).block_rows * TT_DSV41_TOP_K);
    const uint64_t all = std::accumulate(heat.begin(), heat.end(), uint64_t(0));
    if (all == 0u) {
        throw std::runtime_error("prefill pass: the heat's table holds no rows of a layer the launch's owners route");
    }
    const auto rows = [&](uint32_t e) { return double(heat[e]) * chain_picks / double(all); };
    const auto at_of = [&](uint16_t slot) {
        return uint32_t(std::find(chain_chips.begin(), chain_chips.end(), slot / TT_DSV41_PF_HELD) -
                        chain_chips.begin());
    };
    const auto copy_of = [&](uint32_t at, uint32_t e) {
        return uint32_t(std::find(copies[at].begin(), copies[at].end(), e) - copies[at].begin());
    };
    std::vector<double> units(chain_chips.size());
    for (uint32_t e = 0; e < heat.size(); ++e) {
        units.at(at_of(placed[0][e])) += dsv41_pf_fit_units(double(chains) * rows(e));
    }
    // Pair p is expert p / chains on chain p % chains.
    std::vector<uint32_t> pairs(chains * heat.size());
    std::iota(pairs.begin(), pairs.end(), 0u);
    std::stable_sort(pairs.begin(), pairs.end(),
                     [&](uint32_t a, uint32_t b) { return heat[a / chains] > heat[b / chains]; });
    pairs.resize(std::min<size_t>(pairs.size(), dsv41_pf_fit_pairs));
    for (uint32_t pair : pairs) {
        const uint32_t e = pair / chains, chain = pair % chains, from = at_of(placed[chain][e]);
        const double off = rows(e) / double(dsv41_built_lay.unit_rows), on = dsv41_pf_fit_units(rows(e));
        const double freed = dsv41_pf_fit_cost(units[from]) - dsv41_pf_fit_cost(units[from] - off);
        // What the move to chain chip `at` lowers the sum by; nothing where the chip cannot take the pair.
        const auto gain = [&](uint32_t at) {
            const bool holds = copy_of(at, e) < copies[at].size();
            if (at == from || (!holds && copies[at].size() >= lanes[at])) {
                return 0.0;
            }
            return freed - (dsv41_pf_fit_cost(units[at] + (holds ? off : on)) - dsv41_pf_fit_cost(units[at]));
        };
        uint32_t to = from;
        for (uint32_t at = 0; at < chain_chips.size(); ++at) {
            to = gain(at) > gain(to) ? at : to;
        }
        if (to == from) {
            continue;
        }
        const uint32_t copy = copy_of(to, e);
        units[from] -= off;
        units[to] += copy < copies[to].size() ? off : on;
        if (copy == copies[to].size()) {
            copies[to].push_back(uint16_t(e));
        }
        placed[chain][e] = uint16_t(dsv41_pf_slot(uint32_t(chain_chips[to]), teams + copy));
    }
}

// The placement rule for the layers 1 to `layers` - 1, a table a layer and chain, of the chips that run teams
// (`chain_chips`, a chain's one after another in run order) beside those that run none (`homes`). A chain chip's
// first TT_DSV41_PF_BUCKET_COPIES copies are the homes' experts (dsv41_pf_copy_expert), the same in every layer, and
// every chain takes them there. Its copies past those, where it holds more (`copies`, [chain chip]: its load's
// word), are the static table's, fitted layer by layer from the layer's rows by expert (`heat`, [layer][expert];
// dsv41_pf_fit_layer), and a chip holds as many as the fit gives it. Every other expert is taken where it is homed.
static Dsv41PfPlacement dsv41_pf_placement(const std::vector<size_t> &chain_chips, const std::vector<uint32_t> &homes,
                                           const std::vector<uint32_t> &copies, uint32_t layers,
                                           const std::vector<std::vector<uint32_t>> &heat) {
    constexpr uint32_t teams = TT_DSV41_CHIP_EXPERTS, places = TT_DSV41_BLOCK_CHIPS, first = TT_DSV41_PF_BUCKET_COPIES;
    const uint32_t chains = uint32_t(chain_chips.size()) / places;
    const auto copies_of = [&](uint32_t at) { return copies[at]; };
    if (homes.size() * teams > chain_chips.size() * first) {
        throw std::runtime_error("prefill pass: the " + std::to_string(homes.size() * teams) + " experts of the " +
                                 std::to_string(homes.size()) + " chips that run no team outnumber the " +
                                 std::to_string(chain_chips.size() * first) + " lanes the " +
                                 std::to_string(chain_chips.size()) + " chain chips hold for them");
    }
    bool holds = chain_chips.size() * first == homes.size() * teams;
    uint32_t most = first;
    for (uint32_t at = 0; at < chain_chips.size(); ++at) {
        holds = holds && copies_of(at) >= first;
        most = std::max(most, copies_of(at));
    }
    if (!holds) {
        throw std::runtime_error("prefill pass: " + std::to_string(chain_chips.size()) + " chain chips of " +
                                 std::to_string(first) + " copies each do not hold the home block's experts");
    }
    if (most > first && heat.size() < layers) {
        throw std::runtime_error("prefill pass: the chains' chips hold copies past the home block's and the heat's "
                                 "table holds the rows of " +
                                 std::to_string(heat.size()) + " layers, fewer than the " + std::to_string(layers) +
                                 " the launch's owners route");
    }
    std::vector<uint16_t> homed(TT_DSV41_EXPERTS);
    std::vector<std::vector<uint16_t>> shared(chain_chips.size());
    for (uint32_t e = 0; e < homed.size(); ++e) {
        homed[e] = uint16_t(dsv41_pf_home_slot(e));
    }
    for (uint32_t i = 0; i < chain_chips.size() * first; ++i) {
        const uint16_t e = dsv41_pf_copy_expert(homes, i / first, i % first);
        shared[i / first].push_back(e);
        homed[e] = uint16_t(dsv41_pf_slot(uint32_t(chain_chips[i / first]), teams + i % first));
    }
    Dsv41PfPlacement placement{std::vector<std::vector<std::vector<uint16_t>>>(layers),
                               std::vector<std::vector<std::vector<uint16_t>>>(layers)};
    for (uint32_t layer = 1; layer < layers; ++layer) {
        placement.copies[layer] = shared;
        placement.placed[layer].assign(chains, homed);
        if (most > first) {
            dsv41_pf_fit_layer(heat[layer], chain_chips, copies, placement.copies[layer], placement.placed[layer]);
        }
    }
    return placement;
}

// --heat's rows by the bench's FFN layer: FFN layer l's are the table's layer l - 1's, as --picks routes the layer
// and a load's plan lays it, and the start's none.
static std::vector<std::vector<uint32_t>> dsv41_pf_bench_heat(const std::string &path) {
    std::vector<std::vector<uint32_t>> heat = dsv41_pf_read_heat(path);
    heat.insert(heat.begin(), std::vector<uint32_t>{});
    return heat;
}

// A picks file's step 0, [layer][row][rank] release experts: its first `layers` layers'
// first `rows` rows.
static std::vector<uint16_t> dsv41_pf_read_picks(const std::string &path, uint32_t layers, uint32_t rows) {
    constexpr uint32_t top = TT_DSV41_TOP_K;
    std::ifstream in(path, std::ios::binary);
    char magic[8];
    uint32_t h[8]; // steps, layers, rows, user_rows, move, experts, top, seed.
    if (!in.read(magic, sizeof(magic)) || !in.read((char *)h, sizeof(h)) || std::memcmp(magic, "DSV41PK1", 8u) ||
        h[0] == 0u || h[1] < layers || h[2] < rows || h[5] != TT_DSV41_EXPERTS || h[6] != top) {
        throw std::runtime_error("prefill pass: " + path + " is not a picks file of a step of " +
                                 std::to_string(layers) + " layers or more and " + std::to_string(rows) +
                                 " rows or more, " + std::to_string(top) + " of " + std::to_string(TT_DSV41_EXPERTS) +
                                 " experts a row");
    }
    std::vector<uint16_t> layer(size_t(h[2]) * top), picks;
    for (uint32_t l = 0; l < layers; ++l) {
        in.read((char *)layer.data(), std::streamsize(layer.size() * 2u));
        picks.insert(picks.end(), layer.begin(), layer.begin() + size_t(rows) * top);
    }
    if (!in || std::any_of(picks.begin(), picks.end(), [](uint16_t e) { return e >= TT_DSV41_EXPERTS; })) {
        throw std::runtime_error("prefill pass: " + path + " is short, or names an expert past " +
                                 std::to_string(TT_DSV41_EXPERTS));
    }
    return picks;
}

// --picks' picks (the owners' table, as --hot's): a picks file's step 0, run row r the file's row r and the
// launch's FFN layer l the file's layer l - 1, each pick taken at the chip where the launch's placement takes it for
// the row's chain (Dsv41PfPlacement placed). An owner's pick names a chip's own team and no held copy (the picks'
// word and the prefill places are one address's alternatives), so a held copy's rows are FOLDED onto a team of its
// chip: the chip's copies by their rows of the layer, the most first, each on the team of the fewest rows that no
// copy has, and a row that picks that team already on the next it does not pick. A chip's units are then the
// placement's but for the part units a fold merges, and no lane is read. Prints the host's count a layer: a
// team's rows in units of the launch's unit rows.
static Dsv41Picks dsv41_pf_file_picks(const Dsv41Step &step, const std::vector<uint32_t> &chains,
                                      const Dsv41PfPlacement &placement, const std::string &path, uint32_t passes) {
    constexpr uint32_t users = dsv41_pf_tops_users, top = TT_DSV41_TOP_K, teams = TT_DSV41_CHIP_EXPERTS,
                       held = TT_DSV41_PF_HELD;
    const uint32_t block_rows = dsv41_shape(users).block_rows, rows = uint32_t(chains.size()) * block_rows;
    const uint32_t chips = uint32_t(step.chips.size());
    const std::vector<uint16_t> file = dsv41_pf_read_picks(path, passes, rows);
    Dsv41Picks picks;
    picks.layers = passes + 1u;
    picks.rows = chips * users;
    picks.slots = dsv41_pf_unit_rows();
    const size_t layer_picks = size_t(picks.rows) * top;
    picks.expert.assign(picks.layers * layer_picks, uint16_t(TT_DSV41_NO_SLOT));
    for (uint32_t layer = 1; layer < picks.layers; ++layer) {
        const uint16_t *of = &file[size_t(layer - 1u) * rows * top];
        const auto slot_of = [&](uint32_t i) { return placement.placed[layer][i / top / block_rows][of[i]]; };
        // [chip][held expert]: its rows of the layer, and the team that takes them.
        std::vector<uint32_t> count(size_t(chips) * held), team(size_t(chips) * held);
        for (uint32_t i = 0; i < rows * top; ++i) {
            ++count[slot_of(i)];
        }
        for (uint32_t chip = 0; chip < chips; ++chip) {
            const uint32_t *c = &count[size_t(chip) * held];
            std::vector<uint32_t> copies(held - teams), least(teams);
            std::iota(copies.begin(), copies.end(), teams);
            std::iota(least.begin(), least.end(), 0u);
            std::stable_sort(copies.begin(), copies.end(), [&](uint32_t a, uint32_t b) { return c[a] > c[b]; });
            std::stable_sort(least.begin(), least.end(), [&](uint32_t a, uint32_t b) { return c[a] < c[b]; });
            std::iota(&team[size_t(chip) * held], &team[size_t(chip) * held] + teams, 0u);
            for (uint32_t i = 0; i < copies.size(); ++i) {
                team[size_t(chip) * held + copies[i]] = least[i % teams];
            }
        }
        for (uint32_t r = 0; r < rows; ++r) {
            uint16_t *row = &picks.expert[layer * layer_picks + size_t(dsv41_pf_chain_user(step, chains, r)) * top];
            // The row's own picks first, then its copies', each past the teams the row picks already.
            for (uint32_t copy = 0; copy < 2u; ++copy) {
                for (uint32_t k = 0; k < top; ++k) {
                    const uint32_t slot = slot_of(r * top + k), chip = slot / held;
                    if ((slot % held >= teams) != (copy == 1u)) {
                        continue;
                    }
                    uint32_t t = team[slot];
                    while (std::find(row, row + top, uint16_t(chip * teams + t)) != row + top) {
                        t = (t + 1u) % teams;
                    }
                    row[k] = uint16_t(chip * teams + t);
                }
            }
        }
    }
    // The table's layer 0 is no FFN layer of the launch: layer 1's, so that every word of the table is a pick.
    std::copy_n(picks.expert.begin() + layer_picks, layer_picks, picks.expert.begin());
    dsv41_deal_picks(picks);
    for (uint32_t layer = 1; layer < picks.layers; ++layer) {
        const uint16_t *picked = &picks.picked[size_t(layer) * TT_DSV41_EXPERTS];
        uint32_t all = 0, busiest = 0;
        for (uint32_t chip = 0; chip < chips; ++chip) {
            uint32_t units = 0;
            for (uint32_t t = 0; t < teams; ++t) {
                units += (picked[chip * teams + t] + picks.slots - 1u) / picks.slots;
            }
            all += units;
            busiest = std::max(busiest, units);
        }
        std::printf("prefill pass: --picks %s, step 0, held copies folded onto teams: layer %u (the file's %u) by "
                    "the host's count %u units on the chains' chips (the busiest chip %u, the mean %.2f), its "
                    "hottest team %u rows\n",
                    path.c_str(), layer, layer - 1u, all, busiest,
                    double(all) / double(chains.size() * TT_DSV41_BLOCK_CHIPS),
                    uint32_t(*std::max_element(picked, picked + TT_DSV41_EXPERTS)));
    }
    return picks;
}

// The copies of chain chip `chip`, the chains' `at`-th, whose load holds the buckets `buckets`, for a launch of
// `passes` passes under `placement`: each FFN layer's at its layer slot (dsv41_places_slot), as a load lays them.
static std::vector<Dsv41PfCopy> dsv41_pf_launch_copies(const Dsv41Sources &sources, const Dsv41PfPlacement &placement,
                                                       size_t chip, uint32_t at, uint32_t buckets, uint32_t passes) {
    std::vector<Dsv41PfCopy> copies;
    for (uint32_t layer = 1; layer < passes; ++layer) {
        const std::vector<uint16_t> &experts = placement.copies[layer][at];
        for (uint32_t copy = 0; copy < experts.size(); ++copy) {
            copies.push_back(dsv41_pf_copy(chip, buckets, dsv41_places_slot(sources, layer), copy, experts[copy]));
        }
    }
    return copies;
}

// Every team of a chip a unit team (TtDsv41PfCasters unit_teams): the launch's table until the chain's dense roles are
// confined to teams of their own.
constexpr uint32_t dsv41_pf_all_teams = (1u << TT_DSV41_CHIP_EXPERTS) - 1u;
// A chip's unit teams where it has `count` of them: its last teams, the chain's dense roles being laid for its first
// (the chain ends' lay).
constexpr uint32_t dsv41_pf_unit_teams(uint32_t count) {
    return dsv41_pf_all_teams & ~((1u << (TT_DSV41_CHIP_EXPERTS - count)) - 1u);
}
static_assert(dsv41_pf_unit_teams(TT_DSV41_CHIP_EXPERTS) == dsv41_pf_all_teams && dsv41_pf_unit_teams(6u) == 0xFC0u &&
              dsv41_pf_unit_teams(1u) == 0x800u);
// The q_b jobs' round's moves of such a chip's plan (Dsv41MoePlan::q_b_moves): team 8's and team 9's last member of
// the round, which holds no job of its own, gives its place to team 10's and team 11's last member.
static std::vector<std::pair<uint32_t, uint32_t>> dsv41_pf_under_moves(const Dsv41MoePlan &plan) {
    const uint32_t moved = plan.team - 2u, last = plan.team - 1u;
    return {{8u * plan.team + moved, 10u * plan.team + last}, {9u * plan.team + moved, 11u * plan.team + last}};
}
// The team a launch with dot members gives up, which then runs no unit (dsv41_plan_dots draws them from it): one
// whose members hold no part of wo_a, wo_b or wkv, so that its member 8 is free. No count of dsv41_pf_unit_teams
// names every team but it.
constexpr uint32_t dsv41_pf_dot_team = 10u;
constexpr uint32_t dsv41_pf_dot_unit_teams = dsv41_pf_all_teams & ~(1u << dsv41_pf_dot_team);

// A bench's bend of one chain chip's stage (the pass bench's controls 11 to 17, 19 and 21 to 23): caster `caster`'s
// control (TtDsv41PfCastControl) with the layers its bent request's deal is named ahead, the dealer's set's park
// rows, the casters its table leaves out, its last ones, the places past a set's deal before the dealer waits for,
// its unit teams, and its own bend (TtDsv41PfDealBend) of the held expert or team `deal_at`. And the pass bench's
// controls 25 and 26: the held expert `base_of`, whose base on every member is laid as held expert `base_from`'s
// (TT_DSV41_PF_HELD for none). And control 59: the caster `open` whose request line is laid open before the begin, its
// deal's nonce no layer of the launch's first step (TT_DSV41_PF_CASTERS for none).
struct Dsv41PfStageBend {
    uint32_t caster = TT_DSV41_PF_CASTERS, control = TT_DSV41_PF_CAST_PLAIN, park_rows = TT_DSV41_PF_PARK_ROWS,
             left_out = 0, ahead = 0, wait_past = 0, unit_teams = dsv41_pf_all_teams, deal = TT_DSV41_PF_DEAL_PLAIN,
             deal_at = 0, base_of = TT_DSV41_PF_HELD, base_from = TT_DSV41_PF_HELD, open = TT_DSV41_PF_CASTERS;
};

// A chain chip's casters' tiles in the order of their lines: its owners, then its hubs `landers`.
static std::vector<uint32_t> dsv41_pf_casters(const Dsv41Step &step, size_t chip,
                                              const std::vector<uint32_t> &landers) {
    std::vector<uint32_t> casters(step.chips[chip].owners.begin(), step.chips[chip].owners.end());
    casters.insert(casters.end(), landers.begin(), landers.end());
    if (casters.size() > TT_DSV41_PF_CASTERS) {
        throw std::runtime_error("prefill pass: chip " + std::to_string(chip) + " has " +
                                 std::to_string(landers.size()) + " hubs, more than a dealer's lines");
    }
    return casters;
}

// The lanes of a chain chip whose load holds the buckets `buckets`, each at its layer slot 0: a prefill load's
// (`load`, dsv41_pf_load_lane_dram) or the copies the bench lays (dsv41_pf_copy_dram).
static std::vector<uint32_t> dsv41_pf_lane_bases(uint32_t buckets, bool load) {
    std::vector<uint32_t> lanes;
    for (uint32_t lane = 0; lane < (load ? dsv41_pf_load_lanes(buckets) : dsv41_pf_chip_copies(buckets)); ++lane) {
        lanes.push_back(
            load ? dsv41_pf_load_lane_dram(buckets, lane, 0u)
                 : dsv41_pf_copy_dram(dsv41_pf_copy_half(buckets, lane), lane % TT_DSV41_PF_HALF_COPIES, 0u));
    }
    return lanes;
}

// The rows of a step of a prompt a launch on a load takes: its one home's run's rows, every chain's block rows
// (dsv41_pf_launch_homes).
static size_t dsv41_pf_prompt_tokens() {
    return size_t(TT_EP32_CHIPS / TT_DSV41_BLOCK_CHIPS - 1u) * dsv41_shape(dsv41_pf_tops_users).block_rows;
}

// Throws unless `bench` is a launch the pass bench runs on a load: one home chip's stream, a step of a prompt (its
// first, from position 0, of a prompt of any length; or a later one, from a multiple of the step's rows and with no
// control; or one from a laid state's position, with no control: dsv41_pf_require_state) or a walk of several steps
// with no control, every step before the last whole in the prompt and the last
// holding a row of it (a part step where the prompt ends in it; a prompt's rows are its ids but the last, which is
// its state's step's token: dsv41_pf_last_rows), of one
// to 40 passes, the model's layers (the third, the ninth, the fifteenth and the twenty-first its source layers, the
// passes after each the layers that take its entries, a launch dsv41_pf_require_source holds to its own rules;
// Engram's second module adds after the fourteenth), by the routers' own routes with every
// team a unit team,
// and of the controls a load's: 29, 32 and 33 of one pass, 30 of two, 68, 69 and 70 of a launch's (69's and 70's
// launches stop: the reset after one takes the load, which its caller lays again).
static void dsv41_pf_require_on_load(const Dsv41PfPassBench &bench) {
    constexpr uint32_t most = 40u;
    const bool launch_control = dsv41_pf_cast_control(bench.control) || bench.control == 69u || bench.control == 70u;
    const uint32_t control = bench.control, passes = control == 0u || launch_control ? bench.passes
                                                     : control == 30u                ? 2u
                                                                                     : 1u;
    const bool known =
        control == 0u || control == 29u || control == 30u || control == 32u || control == 33u || launch_control;
    const size_t tokens = bench.load->tokens.size(), rows = dsv41_pf_prompt_tokens();
    const size_t position = bench.positions.size() == 1u ? bench.positions[0] : 1u;
    const bool walked = position != 0u || bench.steps > 1u;
    const bool stepped = bench.state ? bench.steps == 1u : position % rows == 0u;
    const bool whole = stepped && position + (bench.steps - 1u) * rows + 1u < tokens && control == 0u;
    if (bench.homes.size() != 1u || (walked && !whole) || bench.passes == 0u || bench.passes > most ||
        bench.passes != passes || !known || dsv41_pf_host_picks(bench) || bench.unit_teams || !bench.heat.empty() ||
        tokens < 2u) {
        throw std::runtime_error("prefill pass: a launch on a load runs one home chip's stream, a step of a prompt of "
                                 "two ids or more, its ids but the last (" +
                                 std::to_string(rows) +
                                 " rows from position 0, or with no control a step or a walk of steps from a "
                                 "multiple of them, every step before the last whole in the prompt and the last "
                                 "holding a row of it, or one step from a laid state's position, --state-in) in 1 to " +
                                 std::to_string(most) +
                                 " passes by the routers' own routes under the load's places, its control 29, 32 or "
                                 "33 of one pass, 30 of two, 68 or 69 of them");
    }
    const bool states = !dsv41_pf_state_reference.empty() || !dsv41_pf_state_out.empty() ||
                        !dsv41_pf_streams_out.empty() || bench.make != nullptr;
    if (states && (bench.passes != dsv41_dram_layers || (position != 0u && !bench.state) || control != 0u)) {
        throw std::runtime_error("prefill pass: --state-ref, --state-out, --streams-out and a maker's launch are of a "
                                 "whole state, a "
                                 "launch of the model's " +
                                 std::to_string(dsv41_dram_layers) +
                                 " layers from position 0 or a laid state's with no control: a state of fewer rings "
                                 "or sources is none decode seats");
    }
}

// A launch's last step's rows (a part step, dsv41_pf_row_none) of a home whose last step begins at `position`, `rows`
// a step: on the synthetic sources the option's, a step's where it is not given; on a load the prompt's ids from that
// position on but its last, a step's at most: the prompt's last id is no row of a launch, its state holds it as the
// step's token (what decode's first step takes).
static uint32_t dsv41_pf_last_rows(const Dsv41PfPassBench &bench, uint32_t position, uint32_t rows) {
    if (!bench.load) {
        return bench.last_rows.value_or(rows);
    }
    const size_t tokens = bench.load->tokens.size();
    return tokens > position + 1u ? uint32_t(std::min<size_t>(rows, tokens - position - 1u)) : 0u;
}

// Throws unless a launch whose last step holds `last_rows` of a step's `rows` rows is one the bench runs:
// a whole step, or a part step of one home chip with no control but its own (64 to 66, each of one step whose
// last holds two rows or more: 64 takes a row off one chain chip's number) and the hold's, 40, none with a source
// layer (`source`: the launch has one), and none of the options a part step has not run with (Engram's add with it
// on a load alone).
static void dsv41_pf_require_part(const Dsv41PfPassBench &bench, uint32_t rows, uint32_t last_rows, bool source) {
    if (!dsv41_pf_last_rows_ok(rows, last_rows)) {
        throw std::runtime_error("prefill pass: a last step of " + std::to_string(last_rows) + " rows of a step's " +
                                 std::to_string(rows) +
                                 ": 1 to the step's rows (--last-rows; on a load the prompt's ids from the last "
                                 "step's first position on)");
    }
    const bool controlled = dsv41_pf_part_control(bench.control);
    if (controlled && (last_rows == rows || last_rows < 2u || bench.steps != 1u)) {
        throw std::runtime_error("prefill pass: control " + std::to_string(bench.control) +
                                 " is of a one-step launch whose step is part, of two rows or more (--last-rows)");
    }
    if (last_rows == rows) {
        return;
    }
    const bool plain =
        bench.homes.size() == 1u && (bench.control == 0u || (!source && (controlled || bench.control == 40u))) &&
        !dsv41_pf_host_picks(bench) && !bench.unit_teams && !bench.unit_rows && bench.heat.empty() &&
        !bench.dot_members && !bench.fronts && !dsv41_bench_one_slot && (dsv41_pf_engram_text().empty() || bench.load);
    if (!plain) {
        throw std::runtime_error(
            "prefill pass: a last step of " + std::to_string(last_rows) + " of its " + std::to_string(rows) +
            " rows is a part step: one home chip's launch, with no control but 40 and 64 to 66 of window layers "
            "alone, no --hot, --unit-teams, --unit-rows, --heat, --dot-members, --slots or --fronts, and --engram on "
            "a load alone");
    }
}

// A launch's prompt's image rows by position: a maker's, or a load's own (--image-spans); null, a prompt of text.
static const std::vector<const uint16_t *> *dsv41_pf_images(const Dsv41PfPassBench &bench) {
    const bool own = bench.load && !bench.load->image_rows.empty();
    return bench.image_rows ? bench.image_rows : own ? &bench.load->image_rows : nullptr;
}

// Position `p`'s row of a launch's prompt where its id is an image word; null: its token's embedding row.
static const uint16_t *dsv41_pf_image_row(const Dsv41PfPassBench &bench, size_t p) {
    const std::vector<const uint16_t *> *rows = dsv41_pf_images(bench);
    return rows ? rows->at(p) : nullptr;
}

// Throws unless a load's prompt's ids are the vocabulary's, but those with an image's row: image words, each with
// its row.
static void dsv41_pf_require_ids(const Dsv41PfPassBench &bench) {
    const std::vector<uint32_t> &prompt = bench.load->tokens;
    // A prompt with no image rows is its reader's to hold to the vocabulary (dsv41_pf_ids_known).
    if (!dsv41_pf_images(bench)) {
        return;
    }
    if (dsv41_pf_images(bench)->size() < prompt.size()) {
        throw std::runtime_error("prefill pass: the prompt's image rows are fewer than its ids");
    }
    for (size_t p = 0; p < prompt.size(); ++p) {
        const bool word = dsv41_image_word_is(int32_t(prompt[p]));
        if (word != (dsv41_pf_image_row(bench, p) != nullptr) || (!word && prompt[p] >= dsv41_dram_vocab)) {
            throw std::runtime_error("prefill pass: the prompt's id at position " + std::to_string(p) +
                                     " is none of the vocabulary's and no image word with its row");
        }
    }
}

// A launch's prompt as its chips take it: an image word at the launch's first position `position` or past it is a
// staged id, the vocabulary's count and the word's number among the launch's, whose row the launch lays behind the
// embedding table (dsv41_dram_staged). `rows`: those rows, in that order.
static std::vector<uint32_t> dsv41_pf_staged_tokens(const Dsv41PfPassBench &bench, uint32_t position,
                                                    std::vector<const uint16_t *> &rows) {
    std::vector<uint32_t> tokens = bench.load->tokens;
    for (size_t p = position; p < tokens.size(); ++p) {
        const uint16_t *row = dsv41_pf_image_row(bench, p);
        if (row == nullptr) {
            continue;
        }
        tokens[p] = dsv41_dram_vocab + uint32_t(rows.size());
        rows.push_back(row);
    }
    if (rows.size() > dsv41_dram_staged_rows) {
        throw std::runtime_error("prefill pass: a launch of " + std::to_string(rows.size()) +
                                 " image rows, more than the " + std::to_string(dsv41_dram_staged_rows) +
                                 " staged rows a chip holds");
    }
    return tokens;
}

// The tokens of a launch's `rows` run rows on `chains` by global row, as the rows' users' lines hold them
// (dsv41_bench_tokens): run row r's is the prompt's token at position `first` + r, a row's past the prompt's end its
// last, as is every global row's that is no run row.
static std::vector<uint32_t> dsv41_pf_row_tokens(const Dsv41Step &step, const std::vector<uint32_t> &chains,
                                                 const std::vector<uint32_t> &prompt, uint32_t first, uint32_t rows) {
    std::vector<uint32_t> tokens(step.chips.size() * dsv41_pf_tops_users, prompt.back());
    for (uint32_t r = 0; r < rows; ++r) {
        tokens[dsv41_pf_chain_user(step, chains, r)] = prompt[std::min<size_t>(first + r, prompt.size() - 1u)];
    }
    return tokens;
}

// A launch's placement on a load, by FFN layer from 1 to `layers` - 1: the load's plan's held experts and places of
// each layer's slot (dsv41_places_slot).
static Dsv41PfPlacement dsv41_pf_load_placement(const Dsv41Sources &sources, const Dsv41PfOnLoad &load,
                                                uint32_t layers) {
    Dsv41PfPlacement placement{std::vector<std::vector<std::vector<uint16_t>>>(layers),
                               std::vector<std::vector<std::vector<uint16_t>>>(layers)};
    for (uint32_t layer = 1; layer < layers; ++layer) {
        const uint32_t slot = dsv41_places_slot(sources, layer);
        placement.copies[layer] = load.held.at(slot);
        placement.placed[layer] = load.placed.at(slot);
    }
    return placement;
}

// A chain chip's stage's tables of the launch `nonce` (dsv41_prefill_map.h), host-laid after its loads; their device
// producer is the control plane's role that places experts. On every member the bases of the chip's held experts
// past its teams' own, each at its lane's layer slot 0 (`lanes`, dsv41_pf_lane_bases), a layer slot's strips where a
// load lays them (dsv41_pf_copy, or a prefill load's lanes): the first in decode's
// table past the teams' own, the rest in the held bases' (TtDsv41PfHeldBases); on each caster's tile its line and
// cleared state; on the dealer's tile its table, the casters' lines at the launch's nonce and its cleared state; on
// every member its record's head cleared (TtDsv41PfTakenHead). A looped launch's member (`looped`) copies its bases'
// table from its step's kind's store at every step's top (dsv41_steps, TtDsv41KindStore tables), its first among
// them: the held experts' bases and their count are laid in both stores' tables too.
static void dsv41_pf_lay_stage(TtSimApi &api, const Dsv41Step &step, size_t chip, const std::vector<uint32_t> &landers,
                               uint32_t nonce, const std::vector<uint32_t> &lanes, const Dsv41PfStageBend &bend,
                               bool looped) {
    constexpr uint32_t teams = TT_DSV41_CHIP_EXPERTS, in_table = TT_DSV41_MOE_BASES - teams;
    const uint32_t copies = uint32_t(lanes.size()), held = teams + copies, tabled = std::min(held, TT_DSV41_MOE_BASES);
    const Dsv41StepChip &c = step.chips[chip];
    for (const Dsv41Member &m : c.plan.members) {
        const Dsv41MemberRows &rows = dsv41_rows_of(c.plan.team, m.member);
        // Held expert h's base: its copy's layer slot 0, a slot a lane on.
        const auto base_of = [&](uint32_t h) {
            const uint32_t from = h == bend.base_of ? bend.base_from : h, copy = from - teams;
            return TtDsv41Base{uint8_t(dsv41_expert_lane(from)),
                               {rows.place[0].endpoint, rows.place[1].endpoint},
                               0u,
                               lanes[copy],
                               TT_DSV41_EXPERT_LANE_BYTES};
        };
        std::array<TtDsv41Base, in_table> first{};
        TtDsv41PfHeldBases past{};
        for (uint32_t h = teams; h < held; ++h) {
            (h < TT_DSV41_MOE_BASES ? first[h - teams] : past.base[h - TT_DSV41_MOE_BASES]) = base_of(h);
        }
        past.count = held - tabled;
        std::vector<uint32_t> tables = {TT_DSV41_MOE_BASES_ADDR};
        for (uint32_t k = 0; looped && k < TT_DSV41_STEP_KINDS; ++k) {
            tables.push_back(dsv41_kind_tables(k));
        }
        for (uint32_t bases : tables) {
            write_tile_bytes(api, chip, m.coord, bases + offsetof(TtDsv41Bases, count), &tabled, sizeof(tabled));
            write_tile_bytes(api, chip, m.coord, bases + offsetof(TtDsv41Bases, base) + teams * sizeof(TtDsv41Base),
                             first.data(), sizeof(first));
        }
        write_tile_bytes(api, chip, m.coord, TT_DSV41_PF_HELD_BASES_ADDR, &past, sizeof(past));
        const TtDsv41PfTakenHead none{};
        write_tile_bytes(api, chip, m.coord, TT_DSV41_PF_TAKEN_ADDR, &none, sizeof(none));
    }
    const std::vector<uint32_t> casters = dsv41_pf_casters(step, chip, landers);
    const uint32_t dealer = c.owners[TT_DSV41_DEALER];
    TtDsv41PfCasters table{nonce,
                           uint8_t(held),
                           uint8_t(casters.size() - bend.left_out),
                           uint16_t(bend.park_rows),
                           {},
                           bend.wait_past,
                           uint16_t(bend.unit_teams),
                           uint8_t(bend.deal),
                           uint8_t(bend.deal_at),
                           {}};
    for (uint32_t i = 0; i < casters.size(); ++i) {
        const TtDsv41PfCasterLine line{
            nonce, uint8_t(i), uint8_t(i == bend.caster ? bend.control : uint32_t(TT_DSV41_PF_CAST_PLAIN)),
            0u,    bend.ahead, 0u};
        const TtDsv41PfCastStats idle{};
        write_tile_bytes(api, chip, casters[i], TT_DSV41_PF_CASTER_ADDR, &line, sizeof(line));
        write_tile_bytes(api, chip, casters[i], TT_DSV41_PF_CAST_STATS_ADDR, &idle, sizeof(idle));
        table.coord[i] = uint16_t(casters[i]);
    }
    std::array<TtDsv41PfAsk, TT_DSV41_PF_CASTERS> asks{};
    for (TtDsv41PfAsk &ask : asks) {
        ask.request.seq = nonce;
        ask.done = nonce;
    }
    if (bend.open < TT_DSV41_PF_CASTERS) {
        asks[bend.open].request.seq = tt_nonce_add(nonce, 1u);
        asks[bend.open].request.nonce = dsv41_next_step(nonce);
    }
    const TtDsv41PfDealer cleared{};
    write_tile_bytes(api, chip, dealer, TT_DSV41_PF_CASTERS_ADDR, &table, sizeof(table));
    write_tile_bytes(api, chip, dealer, dsv41_pf_ask(0u), asks.data(), sizeof(asks));
    write_tile_bytes(api, chip, dealer, TT_DSV41_PF_DEALER_ADDR, &cleared, sizeof(cleared));
}

// A member's record as a launch left it (TtDsv41PfTaken): its tile, the lines it has taken since the launch and the
// last of them its ring holds, the oldest first; and its stamps of those lines' turns (TtDsv41PfUnitStamp), the last
// of them their ring holds, the oldest first: `stamps`' last is `lines`' last.
struct Dsv41PfTakenRead {
    uint32_t coord, count;
    std::vector<TtDsv41PfTaken> lines;
    std::vector<TtDsv41PfUnitStamp> stamps;
};
static Dsv41PfTakenRead dsv41_pf_read_taken(TtSimApi &api, size_t chip, uint32_t coord) {
    TtDsv41PfTakenHead head{};
    read_tile_bytes(api, chip, coord, TT_DSV41_PF_TAKEN_ADDR, &head, sizeof(head));
    const uint32_t held = std::min(head.count, TT_DSV41_PF_TAKEN_LINES),
                   stamped = std::min(head.count, TT_DSV41_PF_STAMP_LINES);
    std::vector<TtDsv41PfTaken> ring(TT_DSV41_PF_TAKEN_LINES);
    std::vector<TtDsv41PfUnitStamp> stamps(TT_DSV41_PF_STAMP_LINES);
    if (held != 0u) {
        read_tile_bytes(api, chip, coord, dsv41_pf_taken(0u), ring.data(), held * sizeof(TtDsv41PfTaken));
        read_tile_bytes(api, chip, coord, dsv41_pf_stamp(0u), stamps.data(), stamped * sizeof(TtDsv41PfUnitStamp));
    }
    Dsv41PfTakenRead read{coord, head.count, {}, {}};
    for (uint32_t i = head.count - held; i != head.count; ++i) {
        read.lines.push_back(ring[i % TT_DSV41_PF_TAKEN_LINES]);
    }
    for (uint32_t i = head.count - stamped; i != head.count; ++i) {
        read.stamps.push_back(stamps[i % TT_DSV41_PF_STAMP_LINES]);
    }
    return read;
}

// A chain chip's stage as a launch left it: its dealer's state, its stamps by layer to the launch's last (the owners'
// markers all in, the deal's first line cast, its last, the rows parked) and each caster's lines there (its request
// and done lines, its last grant's stage), on each caster's tile its staged request, its grant line (its rows taken
// off it), its state and its last requests' stamps, and every member's record of the lines it took, the plan's order
// (a team's `members` in a row, its member 0 first).
struct Dsv41PfStageRead {
    size_t chip;
    TtDsv41PfDealer dealer;
    std::vector<std::array<uint32_t, 4>> dealt;
    std::vector<uint32_t> casters;
    std::vector<TtDsv41PfAsk> asks, staged;
    std::vector<TtDsv41PfGrant> grants, grant_lines;
    std::vector<TtDsv41PfCastStats> stats;
    std::vector<std::array<std::array<uint32_t, 2>, TT_DSV41_PF_CAST_SAMPLES>> samples;
    uint32_t members;
    std::vector<Dsv41PfTakenRead> taken;
};
static Dsv41PfStageRead dsv41_pf_read_stage(TtSimApi &api, const Dsv41Step &step, size_t chip,
                                            const std::vector<uint32_t> &landers, uint32_t last_layer) {
    const Dsv41MoePlan &plan = step.chips[chip].plan;
    const uint32_t dealer = step.chips[chip].owners[TT_DSV41_DEALER];
    Dsv41PfStageRead read{chip, {}, {}, dsv41_pf_casters(step, chip, landers), {}, {}, {}, {}, {}, {}, plan.team, {}};
    if (last_layer >= TT_DSV41_MOE_PROFILE_PASSES) {
        throw std::runtime_error("prefill pass: a dealer's stamps hold " + std::to_string(TT_DSV41_MOE_PROFILE_PASSES) +
                                 " layers");
    }
    read.dealt.resize(last_layer + 1u);
    read_tile_bytes(api, chip, dealer, TT_DSV41_OWNER_DEAL_PROFILE_ADDR, read.dealt.data(),
                    read.dealt.size() * sizeof(read.dealt[0]));
    const size_t count = read.casters.size();
    read.asks.resize(count);
    read.staged.resize(count);
    read.grants.resize(count);
    read.grant_lines.resize(count);
    read.stats.resize(count);
    read.samples.resize(count);
    read_tile_bytes(api, chip, dealer, TT_DSV41_PF_DEALER_ADDR, &read.dealer, sizeof(read.dealer));
    read_tile_bytes(api, chip, dealer, dsv41_pf_ask(0u), read.asks.data(), count * sizeof(TtDsv41PfAsk));
    read_tile_bytes(api, chip, dealer, dsv41_pf_grant_stage(0u), read.grants.data(), count * sizeof(TtDsv41PfGrant));
    for (size_t i = 0; i < count; ++i) {
        const uint32_t coord = read.casters[i];
        read_tile_bytes(api, chip, coord, TT_DSV41_PF_ASK_STAGE_ADDR, &read.staged[i], sizeof(TtDsv41PfAsk));
        read_tile_bytes(api, chip, coord, TT_DSV41_PF_GRANT_ADDR, &read.grant_lines[i], sizeof(TtDsv41PfGrant));
        read_tile_bytes(api, chip, coord, TT_DSV41_PF_CAST_STATS_ADDR, &read.stats[i], sizeof(TtDsv41PfCastStats));
        read_tile_bytes(api, chip, coord, TT_DSV41_PF_CAST_SAMPLES_ADDR, read.samples[i].data(),
                        sizeof(read.samples[i]));
    }
    for (const Dsv41Member &m : plan.members) {
        read.taken.push_back(dsv41_pf_read_taken(api, chip, m.coord));
    }
    return read;
}

// Team t's member 0's record, the one the host checks a launch's units by: the tile whose taken word the dealer reads.
static const Dsv41PfTakenRead &dsv41_pf_team_taken(const Dsv41PfStageRead &read, uint32_t t) {
    return read.taken.at(size_t(t) * read.members);
}

// A line of a record by name.
static std::string dsv41_pf_taken_name(const TtDsv41PfTaken &line) {
    return line.rows == 0u
               ? "the END line of layer " + std::to_string(line.layer)
               : "unit " + std::to_string(line.unit) + " of held expert " + std::to_string(line.expert) + " of layer " +
                     std::to_string(line.layer) + " (" + std::to_string(line.rows) + " rows)";
}

// A tile's NoC 0 by its registers (tt-isa-documentation): each initiator's command pending, the transactions with
// requests outstanding (and their writes not yet out), and the NIU's marked writes started and sent against the
// acknowledgements in.
static std::string dsv41_pf_noc0_state(TtSimApi &api, size_t chip, uint32_t coord) {
    constexpr uint32_t initiators = 4u, initiator_bytes = 0x800u, command = 0x40u, counters = 0x200u, ids = 16u,
                       outstanding = 16u, outgoing = 32u, acks_in = 1u, marked_sent = 10u, marked_started = 12u;
    const auto reg = [&](uint32_t offset) {
        return read_u32(api, open_tile_reg(api, chip, coord, noc0_reg_base + offset));
    };
    const auto counter = [&](uint32_t i) { return reg(counters + 4u * i); };
    std::string state = "NoC 0's commands pending by initiator";
    for (uint32_t i = 0; i < initiators; ++i) {
        state += " " + std::to_string(reg(i * initiator_bytes + command));
    }
    state += ", requests outstanding (writes not yet out) by transaction";
    for (uint32_t id = 0; id < ids; ++id) {
        const uint32_t out = counter(outstanding + id) & 0xFFu, going = counter(outgoing + id) & 0xFFu;
        if (out | going) {
            state += " " + std::to_string(id) + ": " + std::to_string(out) + " (" + std::to_string(going) + ")";
        }
    }
    return state + ", marked writes started " + std::to_string(counter(marked_started)) + ", sent " +
           std::to_string(counter(marked_sent)) + ", acknowledged " + std::to_string(counter(acks_in));
}

// A stopped launch's members whose NCRISC is behind, a chain chip of `chips` that has one a line and at most
// `shown` of them a line each, those that owe a unit first: a member whose unit's sent word is behind its
// downs-done line (its NCRISC owes the unit its BRISC cued) or whose layer's sent word is behind the chip's
// furthest. The chip's line: its members by their downs-done unit, unit sent and layer sent, counts past the
// launch's `nonce`. A member's: its downs-done line (TtDsv41DownsDone), the unit its NCRISC took up, its two sent
// words, a gatherer's team's gather flags and its writers' words (TtDsv41SumRecordPush), its NoC 0
// (dsv41_pf_noc0_state), and its record's last line with its stamp (TtDsv41PfUnitStamp).
static std::string dsv41_pf_unsent_report(TtSimApi &api, const Dsv41Step &step, const std::vector<size_t> &chips,
                                          uint32_t nonce) {
    constexpr uint32_t shown = 8u;
    struct Cue {
        TtDsv41DownsDone done;
        uint32_t sent, unit_sent;
    };
    static_assert(sizeof(Cue) == 24u && TT_DSV41_MOE_SENT_ADDR == TT_DSV41_MOE_DOWNS_DONE_ADDR + 16u &&
                  TT_DSV41_MOE_UNIT_SENT_ADDR == TT_DSV41_MOE_SENT_ADDR + 4u);
    const auto past = [&](uint32_t v) { return std::to_string((v - nonce) & TT_NONCE_COUNT_MASK); };
    std::string report;
    for (size_t chip : chips) {
        const Dsv41MoePlan &plan = step.chips[chip].plan;
        const double mhz = step.chips[chip].mhz;
        std::vector<Cue> cues(size_t(TT_DSV41_CHIP_EXPERTS) * plan.team);
        for (size_t m = 0; m < cues.size(); ++m) {
            read_tile_bytes(api, chip, plan.members[m].coord, TT_DSV41_MOE_DOWNS_DONE_ADDR, &cues[m], sizeof(Cue));
        }
        // A dot member cues no unit: its team's member 0's cue stands for it.
        for (uint32_t dot : plan.dots) {
            cues[dot] = cues[dot - dot % plan.team];
        }
        const uint32_t furthest = std::max_element(cues.begin(), cues.end(), [](const Cue &a, const Cue &b) {
                                      return tt_nonce_before(a.sent, b.sent);
                                  })->sent;
        const auto owes = [](const Cue &c) { return tt_nonce_before(c.unit_sent, c.done.unit); };
        std::map<std::array<uint32_t, 3>, uint32_t> by_state;
        std::vector<size_t> behind;
        for (size_t m = 0; m < cues.size(); ++m) {
            ++by_state[{cues[m].done.unit, cues[m].unit_sent, cues[m].sent}];
            if (owes(cues[m]) || tt_nonce_before(cues[m].sent, furthest)) {
                behind.push_back(m);
            }
        }
        if (behind.empty()) {
            continue;
        }
        std::stable_partition(behind.begin(), behind.end(), [&](size_t m) { return owes(cues[m]); });
        report += "\n  chip " + std::to_string(chip) + "'s members' NCRISCs: " + std::to_string(behind.size()) +
                  " of " + std::to_string(cues.size()) + " behind; members by downs done unit/unit sent/layer sent:";
        for (const auto &[state, count] : by_state) {
            report += " " + past(state[0]) + "/" + past(state[1]) + "/" + past(state[2]) + " x" + std::to_string(count);
        }
        for (size_t i = 0; i < behind.size() && i < shown; ++i) {
            const Dsv41Member &member = plan.members[behind[i]];
            const Cue &cue = cues[behind[i]];
            const uint32_t team = uint32_t(behind[i] / plan.team);
            uint32_t took = 0;
            read_tile_bytes(api, chip, member.coord, TT_DSV41_MOE_GATHER_STAGE_ADDR, &took, 4u);
            report += "\n    " + worker_name(chip, member.coord) + " (team " + std::to_string(team) + " member " +
                      std::to_string(behind[i] % plan.team) + "): downs done unit " + past(cue.done.unit) +
                      " of pass " + std::to_string(cue.done.pass) + (cue.done.last ? ", its layer's last, " : ", ") +
                      std::to_string(cue.done.rows) + " rows; its NCRISC took up unit " + past(took) + ", sent unit " +
                      past(cue.unit_sent) + ", its layer's sent word " + past(cue.sent);
            if (member.coord == dsv41_gatherer(plan, team, 0u).coord ||
                member.coord == dsv41_gatherer(plan, team, 1u).coord) {
                std::vector<uint32_t> flags(size_t(plan.team) * TT_EP32_FLAG_STRIDE / 4u);
                TtDsv41SumRecordPush push{};
                read_tile_bytes(api, chip, member.coord, TT_DSV41_MOE_GATHER_FLAGS_ADDR, flags.data(),
                                flags.size() * 4u);
                read_tile_bytes(api, chip, member.coord, TT_DSV41_SUM_RECORD_PUSH_ADDR, &push, sizeof(push));
                report += "; a gatherer, its team's gather flags at units";
                for (uint32_t s = 0; s < plan.team; ++s) {
                    report += " " + past(flags[s * TT_EP32_FLAG_STRIDE / 4u]);
                }
                char text[160];
                std::snprintf(text, sizeof(text),
                              ", its pushes' longest wait for their acknowledgements %.1f us, its checks of the "
                              "initiator 0x%x cycles (NCRISC), 0x%x (BRISC)",
                              push.waited / mhz, push.guard[0], push.guard[1]);
                report += text;
            }
            report += "; " + dsv41_pf_noc0_state(api, chip, member.coord);
            const Dsv41PfTakenRead taken = dsv41_pf_read_taken(api, chip, member.coord);
            if (taken.lines.empty()) {
                continue;
            }
            const TtDsv41PfUnitStamp &stamp = taken.stamps.back();
            const auto us = [&](uint32_t ticks) { return ticks * double(TT_DSV41_PF_TAKEN_TICK) / mhz; };
            char text[256];
            std::snprintf(text, sizeof(text),
                          ", us: waits for the unit before sent %.0f, flags %.0f, gate/up strips %.0f, down strips "
                          "%.0f; from the line taken, tokens in %.0f, hidden shared %.0f, hidden in %.0f, downs done "
                          "%.0f",
                          us(stamp.sent), us(stamp.flags), us(stamp.gate_up), us(stamp.down), us(stamp.tokens),
                          us(stamp.shared), us(stamp.hidden), us(stamp.done));
            report += "; its record's last line of " + std::to_string(taken.count) + ", " +
                      dsv41_pf_taken_name(taken.lines.back()) + text;
        }
        if (behind.size() > shown) {
            report += "\n    and " + std::to_string(behind.size() - shown) + " more";
        }
    }
    return report.empty() ? "\n  no chain chip's member's NCRISC is behind its BRISC's cue or its chip's furthest layer"
                          : report;
}

// The units a chain chip's teams took of held experts past decode's bases, which the held bases' table serves
// (TtDsv41PfHeldBases), by the teams' member 0s' records: those a team's first line of its layer, where the ring
// starts over on the table's base (pf_wait_rows), and those after, planned ahead from it by the line before's NEXT
// (pf_plan_next). Of held expert `held` alone, or of all with TT_DSV41_PF_HELD.
struct Dsv41PfHeldUnits {
    uint32_t first, next;
};
static Dsv41PfHeldUnits dsv41_pf_held_units(const Dsv41PfStageRead &read, uint32_t held) {
    Dsv41PfHeldUnits units{};
    for (uint32_t t = 0; t < TT_DSV41_CHIP_EXPERTS; ++t) {
        const std::vector<TtDsv41PfTaken> &lines = dsv41_pf_team_taken(read, t).lines;
        for (size_t i = 0; i < lines.size(); ++i) {
            const bool counted = lines[i].rows != 0u && lines[i].expert >= TT_DSV41_MOE_BASES &&
                                 (held == TT_DSV41_PF_HELD || lines[i].expert == held);
            const bool first = i == 0u || lines[i - 1u].layer != lines[i].layer;
            units.first += counted && first ? 1u : 0u;
            units.next += counted && !first ? 1u : 0u;
        }
    }
    return units;
}

// A finished launch's units on a chain chip against the park's rows, by the teams' member 0s' records: every unit of
// every held expert of each FFN layer (`rows`[layer][held], the proxy's rows of the expert on the chip; layers from
// `first`, the step's first pass with units, a line's layer its pass) taken once, by one team, with the rows the
// park holds of it; a team's lines in the layers' order, a layer's as
// the deal's lines are (each unit line naming the next one's expert, the last with LAST; a team with no unit the END
// line alone); a team outside `unit_teams` with END lines alone. The first difference by name, none when there is
// none. A record that has wrapped holds no whole launch and is refused.
static std::string dsv41_pf_taken_differs(const Dsv41PfStageRead &read,
                                          const std::vector<std::array<uint16_t, TT_DSV41_PF_HELD>> &rows,
                                          uint32_t first, uint32_t unit_teams) {
    constexpr uint32_t teams = TT_DSV41_CHIP_EXPERTS, none = teams, any = 256u;
    const uint32_t slots = dsv41_pf_unit_rows();
    const std::string chip = "chip " + std::to_string(read.chip) + ": ";
    // [layer][held][unit - 1]: the team that took it.
    std::vector<std::array<std::vector<uint32_t>, TT_DSV41_PF_HELD>> by(rows.size());
    for (size_t layer = first; layer < rows.size(); ++layer) {
        for (uint32_t h = 0; h < TT_DSV41_PF_HELD; ++h) {
            by[layer][h].assign(dsv41_pf_expert_units(rows[layer][h], slots), none);
        }
    }
    for (uint32_t t = 0; t < teams; ++t) {
        const Dsv41PfTakenRead &taken = dsv41_pf_team_taken(read, t);
        const std::string team =
            chip + "team " + std::to_string(t) + " (its member 0 " + worker_name(read.chip, taken.coord) + ") ";
        if (taken.count != taken.lines.size()) {
            throw std::runtime_error("prefill pass: " + team + "took " + std::to_string(taken.count) +
                                     " lines and its record holds the last " + std::to_string(taken.lines.size()) +
                                     ": the check of a launch's units reads whole records");
        }
        size_t layer = first;
        // The expert the line before named for this one; `any` for a layer's first line.
        uint32_t named = any;
        for (const TtDsv41PfTaken &line : taken.lines) {
            const bool last = line.flags & TT_DSV41_LINE_LAST, next = line.flags & TT_DSV41_LINE_NEXT;
            const std::string took = team + "took " + dsv41_pf_taken_name(line);
            if (line.layer != layer || layer >= rows.size()) {
                return took + " where its lines of layer " + std::to_string(layer) + " lie";
            }
            if (last == next || (line.rows == 0u && named != any) || (named != any && named != line.expert)) {
                return took + ", which is not the line its lines of the layer call for there (flags " +
                       std::to_string(line.flags) + ", the line before " +
                       (named == any ? "none of the layer" : "naming held expert " + std::to_string(named)) + ")";
            }
            layer += last ? 1u : 0u;
            named = last ? any : line.next;
            if (line.rows == 0u) {
                continue;
            }
            const uint32_t h = line.expert, park = h < TT_DSV41_PF_HELD ? rows[line.layer][h] : 0u,
                           from = (line.unit - 1u) * slots;
            if (!(unit_teams >> t & 1u)) {
                return took + " and is no unit team";
            }
            if (line.unit == 0u || from >= park || line.rows != std::min(slots, park - from)) {
                return took + "; the park holds " + std::to_string(park) + " rows of that expert in that layer";
            }
            uint32_t &by_team = by[line.layer][h][line.unit - 1u];
            if (by_team != none) {
                return took + ", which team " + std::to_string(by_team) + " took too";
            }
            by_team = t;
        }
        if (layer != rows.size()) {
            return team + "took no last line of layer " + std::to_string(layer);
        }
    }
    for (size_t layer = first; layer < rows.size(); ++layer) {
        for (uint32_t h = 0; h < TT_DSV41_PF_HELD; ++h) {
            const auto lacks = std::find(by[layer][h].begin(), by[layer][h].end(), none);
            if (lacks != by[layer][h].end()) {
                return chip + "no team took unit " + std::to_string(lacks - by[layer][h].begin() + 1) +
                       " of held expert " + std::to_string(h) + " of layer " + std::to_string(layer) + ", of whose " +
                       std::to_string(rows[layer][h]) + " rows the park holds " + std::to_string(by[layer][h].size()) +
                       " units";
            }
        }
    }
    return std::string();
}

// The name of a chain chip's caster by its line: an owner's dispatcher or a hub's lander.
static std::string dsv41_pf_caster_name(const Dsv41PfStageRead &read, size_t i) {
    return (i < TT_DSV41_CHIP_OWNERS ? "owner " + std::to_string(i) + "'s dispatcher"
                                     : "hub " + std::to_string(i - TT_DSV41_CHIP_OWNERS) + "'s lander") +
           " (" + worker_name(read.chip, read.casters[i]) + ", caster " + std::to_string(i) + ")";
}

// A stopped launch's stage on a chain's chip, every wait by its word; none when the chip's dealer has dealt `deals`
// deals and no caster or team waits. The dealer's stop by name; each caster that waits for its grant (its request's
// sequence against its grant line's and the dealer's view of its request line), that has rows granted and no done
// line (its rows lie from its grant's first park row, and a unit with a row from there on cannot go), or that a
// control holds; of the deal the dealer serves, each held expert whose granted rows are not its markers'; and by its
// member 0's record each team that waits for a unit's rows from the park, or that holds every line cast it and no
// last line of a layer the dealer has dealt. `group`, `pairs`: the launch's group and whether it is dealt by pair,
// which the dealer's set goes by (dsv41_pf_group_set).
static std::string dsv41_pf_stage_waits(const Dsv41PfStageRead &read, uint32_t nonce, uint32_t deals, uint32_t group,
                                        bool pairs) {
    static const char *const stops[] = {
        "",
        "its table is not the launch's or not one it runs",
        "a request line's sequence is not its last one's next",
        "a request line's sequence moved twice without a done line",
        "a request on a line its table gives no caster, or from another tile than the caster's",
        "a request for a deal that is neither the one it serves nor one of the next two",
        "rows of an expert the chip does not hold",
        "rows wanted past the set's park of the expert",
        "the casters' requests pass the owners' markers' rows of an expert",
        "a deal of more units than its table of their teams holds",
        "at a step's start a caster's done word is no count of the launch's, or its request is open and none the "
        "step serves",
        "a team's taken word reads below its last or past the layer's lines",
    };
    static_assert(std::size(stops) == TT_DSV41_PF_STOP_TAKEN + 1u, "a name for each of the dealer's stops");
    const TtDsv41PfDealer &d = read.dealer;
    // A line's sequence as a request's number in the launch; a word of another launch said so.
    const auto sequence = [&](uint32_t seq) {
        return (seq ^ nonce) & ~TT_NONCE_COUNT_MASK ? std::string("no sequence of the launch")
                                                    : "sequence " + std::to_string((seq - nonce) & TT_NONCE_COUNT_MASK);
    };
    std::string waits;
    if (d.stop != TT_DSV41_PF_STOP_NONE) {
        waits += " its dealer stopped: " + std::string(d.stop < std::size(stops) ? stops[d.stop] : "an unknown stop") +
                 (d.stop_caster < read.casters.size() ? ", at " + dsv41_pf_caster_name(read, d.stop_caster) : "") +
                 ", held expert " + std::to_string(d.stop_held) + ";";
    }
    for (size_t i = 0; i < read.casters.size(); ++i) {
        const TtDsv41PfRequest &staged = read.staged[i].request, &seen = read.asks[i].request;
        const uint32_t state = read.stats[i].state, request = (staged.seq - nonce) & TT_NONCE_COUNT_MASK;
        std::string wanted, marks;
        for (uint32_t h = 0; h < TT_DSV41_PF_HELD; ++h) {
            if (staged.rows[h] == 0u) {
                continue;
            }
            wanted +=
                (wanted.empty() ? " " : ", ") + std::to_string(staged.rows[h]) + " of held expert " + std::to_string(h);
            marks += " its rows of held expert " + std::to_string(h) + " lie from park row " +
                     std::to_string(read.grants[i].first[h]) + " (" + std::to_string(d.granted[h]) +
                     " granted; a unit with a row from there on cannot go);";
        }
        const bool granted = read.grants[i].seq == staged.seq, done = read.asks[i].done == staged.seq;
        if (state == TT_DSV41_PF_CAST_IDLE || (state == TT_DSV41_PF_CAST_PARKING && done)) {
            continue;
        }
        waits +=
            " " + dsv41_pf_caster_name(read, i) + "'s request " + std::to_string(request) + " (rows" + wanted + "): ";
        if (state == TT_DSV41_PF_CAST_ASKED) {
            const uint32_t asked = (staged.nonce - nonce) & TT_NONCE_COUNT_MASK,
                           served = (d.nonce - nonce) & TT_NONCE_COUNT_MASK;
            waits += "it waits for its grant (its grant line holds " + sequence(read.grant_lines[i].seq) +
                     "); the dealer's request line holds " + sequence(seen.seq) +
                     (asked == served ? std::string()
                                      : ", a request for the deal of layer " + std::to_string(asked) +
                                            ", left ungranted until the dealer serves that deal") +
                     ";";
        } else if (!granted) {
            waits +=
                "staged and never written (a control's): the dealer's request line holds " + sequence(seen.seq) + ";";
        } else {
            waits += std::string(state == TT_DSV41_PF_CAST_WITHHELD
                                     ? "its rows are parked and its done line never written (a control's):"
                                     : "granted, it waits for a park write's acknowledgement:") +
                     marks;
        }
    }
    std::string lacking;
    for (uint32_t h = 0; h < TT_DSV41_PF_HELD; ++h) {
        if (d.marked ? d.granted[h] != d.marker_rows[h] : d.granted[h] != 0u) {
            lacking += (lacking.empty() ? "" : ", ") + std::to_string(h) + ": " + std::to_string(d.granted[h]) +
                       (d.marked ? " of " + std::to_string(d.marker_rows[h]) : "");
        }
    }
    if (d.wait_team != 0u && d.stop == TT_DSV41_PF_STOP_NONE) {
        const uint32_t deal = (d.nonce - nonce) & TT_NONCE_COUNT_MASK,
                       set = group > 1u ? dsv41_pf_group_set(pairs ? 1u : 0u, deal) : dsv41_pf_set(0u, d.nonce);
        waits += " its dealer grants no request of the deal of layer " + std::to_string(deal) + " (set " +
                 std::to_string(set) + ") and waits for team " + std::to_string(d.wait_team - 1u) +
                 "'s taken line to reach place " + std::to_string(d.wait_place) +
                 ": that team's lines of the set's deal before ended at place " +
                 std::to_string(d.set_end[set][d.wait_team - 1u]) +
                 ", and its units' rows are in the park until it takes them;";
    }
    for (uint32_t t = 0; t < TT_DSV41_CHIP_EXPERTS; ++t) {
        const Dsv41PfTakenRead &taken = dsv41_pf_team_taken(read, t);
        const std::string team =
            " team " + std::to_string(t) + " (its member 0 " + worker_name(read.chip, taken.coord) + ")";
        const auto ends = uint32_t(std::count_if(taken.lines.begin(), taken.lines.end(),
                                                 [](const TtDsv41PfTaken &l) { return l.flags & TT_DSV41_LINE_LAST; }));
        if (!taken.lines.empty() && (taken.lines.back().marks & TT_DSV41_PF_TAKEN_READING)) {
            const TtDsv41PfTaken &line = taken.lines.back();
            const bool served = line.layer == ((d.nonce - nonce) & TT_NONCE_COUNT_MASK) && d.marked &&
                                line.expert < TT_DSV41_PF_HELD && line.unit != 0u;
            const uint32_t park = served ? d.marker_rows[line.expert] : 0u,
                           from = served ? (line.unit - 1u) * dsv41_pf_unit_rows() : 0u;
            waits +=
                team + " took " + dsv41_pf_taken_name(line) + " at its place " + std::to_string(taken.count - 1u) +
                " and waits for those rows from the park" +
                (served ? ": the owners' markers give that expert " + std::to_string(park) + " rows in that layer, " +
                              std::to_string(from < park ? std::min(dsv41_pf_unit_rows(), park - from) : 0u) +
                              " of them that unit's"
                        : "") +
                ";";
        }
        if (taken.count == taken.lines.size() && taken.count == d.cast[t] && ends < d.deals) {
            waits += team + " holds the " + std::to_string(d.cast[t]) +
                     " lines its dealer cast it, the last lines of " + std::to_string(ends) +
                     " layers among them, and the dealer has dealt " + std::to_string(d.deals) +
                     ": its last line of layer " + std::to_string(ends + 1u) +
                     " was never cast, and it waits for its line at place " + std::to_string(taken.count) + ";";
        }
    }
    if (d.deals < deals && d.stop == TT_DSV41_PF_STOP_NONE && d.wait_team == 0u) {
        waits += " its dealer serves the deal of layer " + std::to_string((d.nonce - nonce) & TT_NONCE_COUNT_MASK) +
                 (d.marked ? ", its owners' markers all in; rows granted of the markers' by held expert, where they "
                             "differ: "
                           : ", an owner's marker not in; rows granted so far by held expert: ") +
                 (lacking.empty() ? "none" : lacking) + ";";
    }
    // Each wait ends in a semicolon: the line's last is dropped.
    return waits.empty()
               ? waits
               : "\n  chip " + std::to_string(read.chip) + "'s expert stage:" + waits.substr(0, waits.size() - 1u);
}

// A finished launch's expert stage's stamps over the chains' chips, a line: by kind of caster a request's time from
// its write to its grant seen and the part of it the caster only waited (each caster's last TT_DSV41_PF_CAST_SAMPLES
// requests), the most a caster waited for grants in the launch, the dealers' scans without and with a line cast, and
// the last layer's deal about its markers.
static void dsv41_pf_stage_times(const Dsv41Step &step, const std::vector<Dsv41PfStageRead> &stage) {
    std::array<std::vector<double>, 2> seen_us, waited_us;
    std::vector<double> first_us, last_us;
    std::array<double, 2> blocked_us{};
    std::array<uint32_t, 2> requests{};
    // Scans without a line cast, then with one: their count, the cycles of them all in us, the longest.
    struct Scans {
        uint64_t count = 0;
        double us = 0.0, most = 0.0;
    };
    std::array<Scans, 2> scans;
    double deal_most = 0.0;
    uint32_t grants = 0, lines = 0, claims = 0;
    for (const Dsv41PfStageRead &read : stage) {
        const double mhz = step.chips[read.chip].mhz;
        const std::array<uint32_t, 4> &dealt = read.dealt.back();
        first_us.push_back(double(int32_t(dealt[1] - dealt[0])) / mhz);
        last_us.push_back(double(int32_t(dealt[2] - dealt[0])) / mhz);
        deal_most = std::max(deal_most, read.dealer.deal_most / mhz);
        const std::array<const TtDsv41PfScans *, 2> of = {&read.dealer.scans, &read.dealer.deal_scans};
        for (size_t kind = 0; kind < of.size(); ++kind) {
            scans[kind].count += of[kind]->count;
            scans[kind].us += of[kind]->cycles / mhz;
            scans[kind].most = std::max(scans[kind].most, of[kind]->most / mhz);
        }
        grants = std::max(grants, read.dealer.grants);
        lines = std::max(lines, read.dealer.lines);
        for (size_t i = 0; i < read.casters.size(); ++i) {
            const size_t kind = i < TT_DSV41_CHIP_OWNERS ? 0u : 1u;
            requests[kind] += read.stats[i].requests;
            claims += read.stats[i].claims;
            blocked_us[kind] = std::max(blocked_us[kind], read.stats[i].waited / mhz);
            for (uint32_t s = 0; s < std::min(read.stats[i].requests, TT_DSV41_PF_CAST_SAMPLES); ++s) {
                seen_us[kind].push_back(read.samples[i][s][0] / mhz);
                waited_us[kind].push_back(read.samples[i][s][1] / mhz);
            }
        }
    }
    if (seen_us[0].empty() || seen_us[1].empty() || scans[0].count == 0u || scans[1].count == 0u) {
        throw std::runtime_error("prefill pass: a finished launch's expert stage holds no dispatcher's or no lander's "
                                 "request, or no dealer's scan without or with a line cast");
    }
    const auto most = [](const std::vector<double> &us) { return *std::max_element(us.begin(), us.end()); };
    std::printf("   the expert stage by expert: a request's grant seen after its write, an owner's dispatcher's median "
                "%.1f us (most %.1f; of that only waited median %.1f, most %.1f; %u requests), a hub's lander's "
                "median %.1f us (most %.1f; %u requests, a lander's last %u sampled); the most a caster waited for "
                "its grants in the launch %.0f us (a dispatcher) and %.0f us (a lander); a dealer's scan of its "
                "casters' lines that cast no line mean %.2f us (most %.1f), one that cast lines (the teams' taken "
                "words read, the marks, the casts) mean %.2f us (most %.1f; %llu scans), its grants at most %u and "
                "its lines %u; the last layer's first line cast %.0f us after its owners' markers were all in (the "
                "median chip; least %.0f, the deal made in between) and its last line %.0f us after "
                "them (most %.0f); the close, whole to its last line cast, at most %.1f us; the dispatchers' claims "
                "of their pumps' pieces, an atomic with a return each: %u in the launch\n",
                dsv41_pf_median(seen_us[0]), most(seen_us[0]), dsv41_pf_median(waited_us[0]), most(waited_us[0]),
                requests[0], dsv41_pf_median(seen_us[1]), most(seen_us[1]), requests[1], TT_DSV41_PF_CAST_SAMPLES,
                blocked_us[0], blocked_us[1], scans[0].us / double(scans[0].count), scans[0].most,
                scans[1].us / double(scans[1].count), scans[1].most, (unsigned long long)scans[1].count, grants, lines,
                dsv41_pf_median(first_us), *std::min_element(first_us.begin(), first_us.end()),
                dsv41_pf_median(last_us), most(last_us), deal_most, claims);
    std::vector<double> made_us, summed_us;
    for (const Dsv41PfStageRead &read : stage) {
        if (read.dealer.deals != 0u) {
            const double deals_cycles = step.chips[read.chip].mhz * double(read.dealer.deals);
            made_us.push_back(read.dealer.deal_cycles / deals_cycles);
            summed_us.push_back(read.dealer.sum_cycles / deals_cycles);
        }
    }
    if (!made_us.empty()) {
        std::printf("   a dealer's markers seen all in to its deal made (the markers summed, the teams' taken words "
                    "read, the deal), us a deal: %.1f (the median chip; most %.1f), of it the markers' sum %.1f (most "
                    "%.1f)\n",
                    dsv41_pf_median(made_us), most(made_us), dsv41_pf_median(summed_us), most(summed_us));
    }
}

// A member's stamps of a pass that its record's lines are read against, decode's own, of its timeline: the ring's
// bytes read ahead when the layer's first line was in and its last turn's downs done.
struct Dsv41PfMemberPass {
    uint32_t ahead, downs_done;
};
// [chain chip][member][pass] for the launch's passes.
using Dsv41PfMemberPasses = std::vector<std::vector<std::vector<Dsv41PfMemberPass>>>;
static Dsv41PfMemberPasses dsv41_pf_member_passes(TtSimApi &api, const Dsv41Step &step,
                                                  const std::vector<size_t> &chain_chips, uint32_t passes) {
    Dsv41PfMemberPasses stamps(chain_chips.size());
    host_parallel(chain_chips.size(), [&](size_t i) {
        const size_t chip = chain_chips[i];
        const Dsv41MoePlan &plan = step.chips[chip].plan;
        for (const Dsv41Member &m : plan.members) {
            // A dot member's stay zero: it runs no unit.
            std::vector<std::array<uint32_t, 4>> timeline(passes);
            if (!dsv41_plan_dot(plan, uint32_t(&m - plan.members.data()))) {
                read_tile_bytes(api, chip, m.coord, TT_DSV41_MOE_TIMELINE_ADDR, timeline.data(),
                                passes * sizeof(timeline[0]));
            }
            stamps[i].emplace_back();
            for (uint32_t pass = 0; pass < passes; ++pass) {
                stamps[i].back().push_back({timeline[pass][2], timeline[pass][3]});
            }
        }
    });
    return stamps;
}

// A finished launch's FFN layer `layer` by the members' records and stamps over the chains' chips, two lines: the
// units and who took them, the rings that started over on a layer's first line, the park's read back and the END
// lines' units; and the deal's times on a chip beside its teams'.
static void dsv41_pf_layer_units(const Dsv41Step &step, const std::vector<Dsv41PfStageRead> &stage,
                                 const Dsv41PfMemberPasses &stamps, uint32_t layer) {
    const auto median = [](const std::vector<double> &v) { return v.empty() ? 0.0 : dsv41_pf_median(v); };
    const auto least = [](const std::vector<double> &v) {
        return v.empty() ? 0.0 : *std::min_element(v.begin(), v.end());
    };
    const auto most = [](const std::vector<double> &v) {
        return v.empty() ? 0.0 : *std::max_element(v.begin(), v.end());
    };
    uint32_t units = 0, busiest = 0, team_most = 0, first_lines = 0, restarts = 0, stayed = 0, idle = 0, waited = 0,
             later = 0;
    std::vector<double> restart_us, read_us, end_us, ahead_kb, grant_us, first_us, close_us, took_us, done_us;
    // [units a team ran in the layer]: each such team's us a unit, its first unit line taken to its member 0's last
    // turn's downs done over its units.
    std::map<uint32_t, std::vector<double>> run_us;
    std::vector<uint32_t> units_of;
    for (size_t i = 0; i < stage.size(); ++i) {
        const Dsv41PfStageRead &read = stage[i];
        const double mhz = step.chips[read.chip].mhz;
        const std::array<uint32_t, 4> &dealt = read.dealt.at(layer);
        const auto after = [&](uint32_t stamp, uint32_t from) { return double(int32_t(stamp - from)) / mhz; };
        uint32_t chip_units = 0;
        double last_done = -1e30;
        for (size_t m = 0; m < read.taken.size(); ++m) {
            const bool team_record = m % read.members == 0u;
            const Dsv41PfMemberPass &pass = stamps[i][m].at(layer);
            uint32_t mine = 0, team_units = 0, began = 0;
            for (const TtDsv41PfTaken &line : read.taken[m].lines) {
                if (line.layer != layer) {
                    continue;
                }
                const bool first = mine == 0u, unit = line.rows != 0u;
                ++mine;
                began = unit && team_units == 0u ? line.taken : began;
                team_units += unit ? 1u : 0u;
                if (line.flags & TT_DSV41_LINE_LAST) {
                    last_done = std::max(last_done, after(pass.downs_done, dealt[0]));
                }
                if (unit) {
                    read_us.push_back(line.read * TT_DSV41_PF_TAKEN_TICK / mhz);
                } else {
                    end_us.push_back(after(pass.downs_done, line.taken));
                }
                if (line.marks & TT_DSV41_PF_TAKEN_RESTART) {
                    restart_us.push_back(line.restart * TT_DSV41_PF_TAKEN_TICK / mhz);
                }
                if (first) {
                    ahead_kb.push_back(pass.ahead / 1024.0);
                }
                if (!team_record) {
                    continue;
                }
                chip_units += unit ? 1u : 0u;
                idle += unit ? 0u : 1u;
                first_lines += unit && first ? 1u : 0u;
                restarts += line.marks & TT_DSV41_PF_TAKEN_RESTART ? 1u : 0u;
                later += unit && !first ? 1u : 0u;
                waited += unit && !first && !(line.marks & TT_DSV41_PF_TAKEN_QUEUED) ? 1u : 0u;
                if (unit && first) {
                    took_us.push_back(after(line.taken, dealt[0]));
                }
            }
            team_most = std::max(team_most, team_record ? mine : 0u);
            if (team_record && team_units != 0u) {
                run_us[team_units].push_back(after(pass.downs_done, began) / double(team_units));
            }
        }
        units_of.push_back(chip_units);
        units += chip_units;
        busiest = std::max(busiest, chip_units);
        stayed += read.dealer.stayed[layer % TT_DSV41_PF_DEAL_LAYERS];
        grant_us.push_back(after(read.dealer.first_grant[layer % TT_DSV41_PF_DEAL_LAYERS], dealt[0]));
        first_us.push_back(after(dealt[1], dealt[0]));
        close_us.push_back(after(dealt[2], dealt[0]));
        done_us.push_back(last_done);
    }
    std::printf("   layer %u's units by the teams' records: %u units on the chains' chips (the busiest chip %u, the "
                "mean %.2f), a team at most %u, %u teams with the END line alone; a ring started over on %u of the "
                "%u teams' first unit lines, the layer's unit read ahead another expert's, %.0f us a restart (the "
                "median member; most %.0f), and held %.0f KB read ahead at a member's first line (median; most "
                "%.0f); of %u later unit lines %u were not in when the team came for them; a unit's rows read back "
                "from the park in %.0f us, the reads to the last tail (the median member and unit; most %.0f); an "
                "END line's unit %.1f us from its take to its turn's end (median; most %.1f)\n",
                layer, units, busiest, double(units) / double(stage.size()), team_most, idle, restarts, first_lines,
                median(restart_us), most(restart_us), median(ahead_kb), most(ahead_kb), later, waited, median(read_us),
                most(read_us), median(end_us), most(end_us));
    std::printf("   layer %u's deal on a chip, us after its owners' markers were all in and the deal made (the median "
                "chip; least to most): its first grant %.0f (%.0f to %.0f), its first line cast %.0f (%.0f to "
                "%.0f), its last %.0f (%.0f to %.0f), a team's first unit line taken %.0f (%.0f to %.0f), its "
                "members' last turn's downs done %.0f (%.0f to %.0f); scans in which a line whose rows lay below "
                "their mark stayed for want of room on its team: %u\n",
                layer, median(grant_us), least(grant_us), most(grant_us), median(first_us), least(first_us),
                most(first_us), median(close_us), least(close_us), most(close_us), median(took_us), least(took_us),
                most(took_us), median(done_us), least(done_us), most(done_us), stayed);
    std::string runs;
    for (const auto &[ran, us] : run_us) {
        char text[96];
        std::snprintf(text, sizeof(text), "%s %u units %.0f (%.0f to %.0f; %zu teams)", runs.empty() ? "" : ",", ran,
                      median(us), least(us), most(us), us.size());
        runs += text;
    }
    double busiest_done = -1e30, mean_done = 0.0;
    for (size_t i = 0; i < stage.size(); ++i) {
        busiest_done = units_of[i] == busiest ? std::max(busiest_done, done_us[i]) : busiest_done;
        mean_done += done_us[i] / double(stage.size());
    }
    std::printf("   layer %u's teams' runs of units back to back, us a unit from a team's first unit line taken to its "
                "member 0's last turn's downs done, by the units it ran (the median team; least to most):%s; the "
                "busiest chip's members' last downs done %.0f us after its markers (its latest of %u units), the "
                "chips' mean %.0f\n",
                layer, runs.c_str(), busiest_done, busiest, mean_done);
}

// A unit's turn on a member by its parts, us (TtDsv41PfUnitStamp with its record's line): its waits, and what they
// leave of the turn as the member's own work: to the team's token flags in (the rows re-laid and the tokens shared; a
// layer's first turn's window and its work for the layer's routes), on to its hidden layer shared (the gate/up
// strips run) and from the team's hidden flags to its downs done (the down strips run). `line_ticks` is the line's
// take after the turn before's end.
constexpr size_t dsv41_pf_turn_parts = 13u;
constexpr std::array<const char *, dsv41_pf_turn_parts> dsv41_pf_turn_part_names = {
    "the wait for its line",
    "the ring's starting over",
    "the wait for the unit before sent",
    "the park's read",
    "its own work to its tokens shared",
    "the waits for the team's token flags",
    "the waits for gate/up strips not landed",
    "its own work on to its hidden layer shared",
    "the wait for the team's hidden flags",
    "the waits for down strips not landed",
    "its own work to its downs done",
    "the turn",
    "the waits' share of it, %"};
static std::array<double, dsv41_pf_turn_parts>
dsv41_pf_turn_us(const TtDsv41PfTaken &line, const TtDsv41PfUnitStamp &stamp, double line_ticks, double mhz) {
    const auto us = [&](double ticks) { return ticks * TT_DSV41_PF_TAKEN_TICK / mhz; };
    const double hidden = us(stamp.hidden) - us(stamp.shared), tokens = std::max(us(stamp.flags) - hidden, 0.0),
                 before = us(line.restart) + us(stamp.sent) + us(line.read), turn = us(line_ticks) + us(stamp.done),
                 own = us(stamp.tokens) - before - tokens + us(stamp.shared) - us(stamp.tokens) - us(stamp.gate_up) +
                       us(stamp.done) - us(stamp.hidden) - us(stamp.down);
    return {us(line_ticks),
            us(line.restart),
            us(stamp.sent),
            us(line.read),
            us(stamp.tokens) - before - tokens,
            tokens,
            us(stamp.gate_up),
            us(stamp.shared) - us(stamp.tokens) - us(stamp.gate_up),
            hidden,
            us(stamp.down),
            us(stamp.done) - us(stamp.hidden) - us(stamp.down),
            turn,
            100.0 * (turn - own) / turn};
}

// Team `t`'s turns of layer `layer` on a chain chip by its member 0's record and stamps: its units of the layer, and
// its last turn's end, us after the chip's markers (0 with no unit).
struct Dsv41PfTeamTurns {
    uint32_t count = 0;
    double end_us = 0.0;
};
static Dsv41PfTeamTurns dsv41_pf_team_turns(const Dsv41PfStageRead &read, uint32_t t, uint32_t layer, double mhz) {
    const Dsv41PfTakenRead &taken = dsv41_pf_team_taken(read, t);
    const size_t unstamped = taken.lines.size() - taken.stamps.size();
    Dsv41PfTeamTurns turns;
    for (size_t l = unstamped; l < taken.lines.size(); ++l) {
        const TtDsv41PfTaken &line = taken.lines[l];
        if (line.layer != layer || line.rows == 0u) {
            continue;
        }
        ++turns.count;
        turns.end_us = double(int32_t(line.taken - read.dealt.at(layer)[0])) / mhz +
                       taken.stamps[l - unstamped].done * TT_DSV41_PF_TAKEN_TICK / mhz;
    }
    return turns;
}

// The units' ends of a launch's passes `pass` and the one after (a record's line's layer; under W + N the pass
// after's units run between `pass`'s q_b jobs and its wo_a) by chain in run order, a line: each chain's latest team's
// last turn's end and its chip, us after `began` on the chip's own clock from its go, the origin of the pass's
// stages by chain. `stage` holds the chains' chips, a chain's one after another.
static void dsv41_pf_units_ends_line(TtSimApi &api, const Dsv41Step &step, const std::vector<Dsv41PfStageRead> &stage,
                                     uint32_t pass, double began) {
    std::printf("    its units' ends by chain, each chain's latest team's last turn's end by its member 0's stamps "
                "(its chip), us after the same site, chains in run order:");
    for (uint32_t of = pass; of < pass + 2u; ++of) {
        std::printf("%s pass %u's", of == pass ? "" : ",", of);
        for (size_t first = 0; first < stage.size(); first += TT_DSV41_BLOCK_CHIPS) {
            double end = -1e30;
            size_t on = 0;
            for (size_t i = first; i < first + TT_DSV41_BLOCK_CHIPS; ++i) {
                const Dsv41PfStageRead &read = stage.at(i);
                const Dsv41StepChip &c = step.chips[read.chip];
                for (uint32_t t = 0; of < read.dealt.size() && t < TT_DSV41_CHIP_EXPERTS; ++t) {
                    const Dsv41PfTeamTurns team = dsv41_pf_team_turns(read, t, of, c.mhz);
                    const double at =
                        double(int32_t(read.dealt[of][0] - dsv41_pf_go(api, read.chip, c.owners[0]))) / c.mhz +
                        team.end_us - began;
                    on = team.count != 0u && at > end ? read.chip : on;
                    end = team.count != 0u ? std::max(end, at) : end;
                }
            }
            std::printf("%s", first ? " / " : " ");
            if (end == -1e30) {
                std::printf("none");
                continue;
            }
            std::printf("%.0f (%zu)", end, on);
        }
    }
    std::printf("\n");
}

// A finished launch's FFN layer `layer`'s units' turns by their parts (dsv41_pf_turn_us), over every member of the
// chains' chips and over the busiest chip's alone, a line each for a team's first unit of the layer (its turn from
// the line taken: the wait before it is the layer's) and for its later ones, back to back (from the turn before's
// end): each part's median, 90th percentile and most. Then every team's units and its last turn's end.
static void dsv41_pf_layer_turns(const Dsv41Step &step, const std::vector<Dsv41PfStageRead> &stage, uint32_t layer) {
    using Turns = std::array<std::vector<double>, dsv41_pf_turn_parts>;
    // [the busiest chip alone][a later unit]
    std::array<std::array<Turns, 2>, 2> turns;
    uint32_t busiest = 0;
    std::vector<uint32_t> units_of;
    for (const Dsv41PfStageRead &read : stage) {
        uint32_t chip_units = 0;
        for (uint32_t t = 0; t < TT_DSV41_CHIP_EXPERTS; ++t) {
            for (const TtDsv41PfTaken &line : dsv41_pf_team_taken(read, t).lines) {
                chip_units += line.layer == layer && line.rows != 0u ? 1u : 0u;
            }
        }
        units_of.push_back(chip_units);
        busiest = std::max(busiest, chip_units);
    }
    for (size_t i = 0; i < stage.size(); ++i) {
        const double mhz = step.chips[stage[i].chip].mhz;
        for (const Dsv41PfTakenRead &taken : stage[i].taken) {
            const size_t unstamped = taken.lines.size() - taken.stamps.size();
            bool later = false;
            for (size_t l = 0; l < taken.lines.size(); ++l) {
                const TtDsv41PfTaken &line = taken.lines[l];
                if (line.layer != layer || line.rows == 0u || l < unstamped + (later ? 1u : 0u)) {
                    continue;
                }
                // A later unit's line is taken after the turn before's end, the record's line before.
                const double waited =
                    later ? double(int32_t(line.taken - taken.lines[l - 1u].taken)) / TT_DSV41_PF_TAKEN_TICK -
                                taken.stamps[l - 1u - unstamped].done
                          : 0.0;
                const std::array<double, dsv41_pf_turn_parts> us =
                    dsv41_pf_turn_us(line, taken.stamps[l - unstamped], waited, mhz);
                for (size_t scope = 0; scope < (units_of[i] == busiest ? 2u : 1u); ++scope) {
                    for (size_t part = 0; part < dsv41_pf_turn_parts; ++part) {
                        turns[scope][later ? 1u : 0u][part].push_back(us[part]);
                    }
                }
                later = true;
            }
        }
    }
    for (size_t scope = 0; scope < 2u; ++scope) {
        for (size_t later = 0; later < 2u; ++later) {
            Turns &of = turns[scope][later];
            std::string parts;
            for (size_t part = later ? 0u : 1u; !of[0].empty() && part < dsv41_pf_turn_parts; ++part) {
                std::sort(of[part].begin(), of[part].end());
                char text[160];
                std::snprintf(text, sizeof(text), "%s %s %.1f (%.1f, %.1f)", parts.empty() ? "" : ";",
                              dsv41_pf_turn_part_names[part], of[part][of[part].size() / 2u],
                              of[part][of[part].size() * 9u / 10u], of[part].back());
                parts += text;
            }
            std::printf("   layer %u's units' turns on a member by their stamps, %s, a team's %s (%zu turns), us, each "
                        "part's median (90th percentile, most):%s\n",
                        layer,
                        scope ? ("the busiest chip's alone (" + std::to_string(busiest) + " units)").c_str()
                              : "every member of the chains' chips",
                        later ? "later units of the layer, back to back from the turn before's end"
                              : "first unit of the layer from its line taken",
                        of[0].size(), parts.c_str());
        }
    }
    // A busiest chip's layer by its teams' member 0s: each team's first unit line taken after the chip's markers,
    // its turns from there, a later one from the turn before's end, and its last turn's end.
    for (size_t i = 0; i < stage.size(); ++i) {
        const double mhz = step.chips[stage[i].chip].mhz;
        const auto us = [&](double ticks) { return ticks * TT_DSV41_PF_TAKEN_TICK / mhz; };
        std::string teams;
        for (uint32_t t = 0; units_of[i] == busiest && t < TT_DSV41_CHIP_EXPERTS; ++t) {
            const Dsv41PfTakenRead &taken = dsv41_pf_team_taken(stage[i], t);
            const size_t unstamped = taken.lines.size() - taken.stamps.size();
            double took = 0.0, end = 0.0;
            std::string ran;
            for (size_t l = unstamped; l < taken.lines.size(); ++l) {
                const TtDsv41PfTaken &line = taken.lines[l];
                if (line.layer != layer || line.rows == 0u) {
                    continue;
                }
                const double done = us(taken.stamps[l - unstamped].done);
                const double at = double(int32_t(line.taken - stage[i].dealt.at(layer)[0])) / mhz;
                took = ran.empty() ? at : took;
                char text[32];
                std::snprintf(text, sizeof(text), "%s%.0f", ran.empty() ? "" : ", ",
                              at + done - (ran.empty() ? at : end));
                ran += text;
                end = at + done;
            }
            if (!ran.empty()) {
                char text[64];
                std::snprintf(text, sizeof(text), " %.0f us after the markers and ran turns of ", took);
                teams += std::string(teams.empty() ? "" : ";") + " team " + std::to_string(t) +
                         " took its first unit line" + text + ran + " us to " + std::to_string(int(end + 0.5));
            }
        }
        if (!teams.empty()) {
            std::printf("   layer %u on chip %zu of chain %zu in run order, a busiest chip (%u units), by its teams' "
                        "member 0s' stamps:%s\n",
                        layer, stage[i].chip, i / TT_DSV41_BLOCK_CHIPS, busiest, teams.c_str());
        }
    }
    // Every team's turns of the layer over the chains' chips: whether one half's unit teams run more than the other's.
    std::string by_team;
    for (uint32_t t = 0; t < TT_DSV41_CHIP_EXPERTS; ++t) {
        std::vector<double> ran, ended;
        for (const Dsv41PfStageRead &read : stage) {
            const Dsv41PfTeamTurns team = dsv41_pf_team_turns(read, t, layer, step.chips[read.chip].mhz);
            ran.push_back(double(team.count));
            if (team.count != 0u) {
                ended.push_back(team.end_us);
            }
        }
        if (ended.empty()) {
            continue;
        }
        char text[96];
        std::snprintf(text, sizeof(text), "%s team %u %.0f (%.0f) to %.0f (%.0f)", by_team.empty() ? "" : ";", t,
                      dsv41_pf_median(ran), *std::max_element(ran.begin(), ran.end()), dsv41_pf_median(ended),
                      *std::max_element(ended.begin(), ended.end()));
        by_team += text;
    }
    std::printf("   layer %u's teams' turns over the chains' chips, by their member 0s' stamps: a team's units (the "
                "median chip; most) to its last turn's end, us after its chip's markers (median; most):%s\n",
                layer, by_team.c_str());
}

// The owners' table of a launch (TT_DSV41_PF_OWNERS_ADDR): a bit a global owner, the owners of `chips`.
static std::array<uint32_t, 4> dsv41_pf_owners(const std::vector<size_t> &chips) {
    std::array<uint32_t, 4> owners{};
    for (size_t chip : chips) {
        for (uint32_t o = 0; o < TT_DSV41_CHIP_OWNERS; ++o) {
            const uint32_t owner = uint32_t(chip) * TT_DSV41_CHIP_OWNERS + o;
            owners[owner / 32u] |= 1u << owner % 32u;
        }
    }
    return owners;
}

// A places' table as an owner holds it (TtDsv41PfPlaces): each expert's slot in its bits of its word.
static std::vector<uint32_t> dsv41_pf_placed_words(const std::vector<uint16_t> &table) {
    std::vector<uint32_t> words(TT_DSV41_PF_PLACED_BYTES / 4u);
    for (uint32_t e = 0; e < table.size(); ++e) {
        if (table[e] >> TT_DSV41_PF_PLACE_BITS) {
            throw std::runtime_error("prefill pass: expert " + std::to_string(e) + "'s slot " +
                                     std::to_string(table[e]) + " is past a places' table's " +
                                     std::to_string(TT_DSV41_PF_PLACE_BITS) + " bits");
        }
        words[e / TT_DSV41_PF_WORD_PLACES] |= uint32_t(table[e])
                                              << e % TT_DSV41_PF_WORD_PLACES * TT_DSV41_PF_PLACE_BITS;
    }
    return words;
}

// An owner's tables of the launch, laid after its load: the owners' table and, with `places`, the route word and the
// places in total form (TtDsv41PfPlaces), a table a layer slot from `first` on, its chain's own of that layer.
static void dsv41_pf_lay_owner(TtSimApi &api, size_t chip, uint32_t coord, const std::array<uint32_t, 4> &owners,
                               const std::vector<std::vector<uint16_t>> &places, uint32_t first) {
    write_tile_bytes(api, chip, coord, TT_DSV41_PF_OWNERS_ADDR, owners.data(), sizeof(owners));
    if (places.empty()) {
        return;
    }
    Sha256 sha;
    for (const std::vector<uint16_t> &table : places) {
        if (places.size() > TT_DSV41_PF_PLACED_SLOTS || table.size() != TT_DSV41_EXPERTS) {
            throw std::runtime_error("prefill pass: the launch's FFN layers take " + std::to_string(places.size()) +
                                     " layer slots from " + std::to_string(first) +
                                     " and an owner's L1 holds the places of " +
                                     std::to_string(TT_DSV41_PF_PLACED_SLOTS));
        }
        sha.add(table.data(), table.size() * 2u);
    }
    TtDsv41PfPlaces header{TT_DSV41_OWNER_PICKS_ROUTE, uint16_t(first), uint16_t(places.size()), {}};
    std::memcpy(header.id, sha.finish().data(), sizeof(header.id));
    write_tile_bytes(api, chip, coord, TT_DSV41_OWNER_PICKS_ADDR, &header, sizeof(header));
    for (uint32_t table = 0; table < places.size(); ++table) {
        const std::vector<uint32_t> words = dsv41_pf_placed_words(places[table]);
        write_tile_bytes(api, chip, coord, dsv41_pf_placed(table, 0u), words.data(), words.size() * 4u);
    }
}

// A pass's rows of each held expert on each chip, by the rows' slots `picked`, [run row][rank]: what a chip's park
// holds of the layer.
static std::map<size_t, std::array<uint16_t, TT_DSV41_PF_HELD>>
dsv41_pf_park_rows(const std::vector<uint16_t> &picked) {
    std::map<size_t, std::array<uint16_t, TT_DSV41_PF_HELD>> rows;
    for (uint16_t slot : picked) {
        if (slot != TT_DSV41_NO_SLOT) {
            ++rows[slot / TT_DSV41_PF_HELD][slot % TT_DSV41_PF_HELD];
        }
    }
    return rows;
}

// A chip's rows of each held expert in a layer's parks (dsv41_pf_park_rows): a chip the map does not hold has no row
// of that layer.
static std::array<uint16_t, TT_DSV41_PF_HELD>
dsv41_pf_chip_park(const std::map<size_t, std::array<uint16_t, TT_DSV41_PF_HELD>> &parks, size_t chip) {
    const auto held = parks.find(chip);
    return held == parks.end() ? std::array<uint16_t, TT_DSV41_PF_HELD>{} : held->second;
}

// The units of a pass on the chains' chips (dsv41_pf_units of dsv41_pf_park_rows): the busiest chip's, the mean
// chip's, and each chip's in the chips' order, as a line's words.
struct Dsv41PfUnits {
    uint32_t most;
    double mean;
    std::string chips;
};
static Dsv41PfUnits dsv41_pf_chain_units(const std::vector<uint16_t> &picked, const std::vector<size_t> &chain_chips) {
    std::map<size_t, std::array<uint16_t, TT_DSV41_PF_HELD>> rows = dsv41_pf_park_rows(picked);
    Dsv41PfUnits units{0u, 0.0, {}};
    for (size_t chip : chain_chips) {
        const uint32_t chip_units = dsv41_pf_units(rows[chip].data(), dsv41_pf_unit_rows());
        units.most = std::max(units.most, chip_units);
        units.mean += double(chip_units) / double(chain_chips.size());
        units.chips += (units.chips.empty() ? "" : " ") + std::to_string(chip_units);
    }
    return units;
}

// A pass's fullest expert, how skewed its routes are: of the release experts the chains' chips hold (chain chip i's
// teams' own and its copies `copies[i]`, by lane), the one with the most of the pass's rows over the chips that hold
// it, and the most rows of one held expert on one chip, the fullest park.
struct Dsv41PfFullest {
    uint32_t expert, rows, park_rows;
};
static Dsv41PfFullest dsv41_pf_fullest(const std::vector<uint16_t> &picked, const std::vector<size_t> &chain_chips,
                                       const std::vector<std::vector<uint16_t>> &copies) {
    std::map<size_t, std::array<uint16_t, TT_DSV41_PF_HELD>> parks = dsv41_pf_park_rows(picked);
    std::vector<uint32_t> rows(TT_EP32_CHIPS * TT_DSV41_CHIP_EXPERTS);
    Dsv41PfFullest fullest{0u, 0u, 0u};
    for (size_t i = 0; i < chain_chips.size(); ++i) {
        for (uint32_t h = 0; h < TT_DSV41_CHIP_EXPERTS + copies[i].size(); ++h) {
            const uint32_t expert = h < TT_DSV41_CHIP_EXPERTS ? uint32_t(chain_chips[i]) * TT_DSV41_CHIP_EXPERTS + h
                                                              : copies[i][h - TT_DSV41_CHIP_EXPERTS];
            rows[expert] += parks[chain_chips[i]][h];
            fullest.park_rows = std::max<uint32_t>(fullest.park_rows, parks[chain_chips[i]][h]);
        }
    }
    fullest.expert = uint32_t(std::max_element(rows.begin(), rows.end()) - rows.begin());
    fullest.rows = rows[fullest.expert];
    return fullest;
}

// The share of a pass's picks (`picked`, [run row][rank]) served on a chip of the row's own chain's block.
static double dsv41_pf_own_chain_share(const std::vector<uint16_t> &picked, const std::vector<size_t> &chain_chips,
                                       uint32_t block_rows) {
    uint32_t picks = 0, own = 0;
    for (size_t i = 0; i < picked.size(); ++i) {
        if (picked[i] == TT_DSV41_NO_SLOT) {
            continue;
        }
        const size_t chain = i / TT_DSV41_TOP_K / block_rows;
        const auto first = chain_chips.begin() + ptrdiff_t(chain * TT_DSV41_BLOCK_CHIPS);
        ++picks;
        own += std::find(first, first + TT_DSV41_BLOCK_CHIPS, size_t(picked[i] / TT_DSV41_PF_HELD)) !=
                       first + TT_DSV41_BLOCK_CHIPS
                   ? 1u
                   : 0u;
    }
    return picks ? double(own) / double(picks) : 0.0;
}

// A walk as the pass bench launches it: `steps` steps of `passes` runs each on a
// home chip in one launch, a looped launch on the chains past one step. The bench compares its last step: that step's
// pass k is the launch's run `run(k)`, and a home chip's run slots hold the launch's last `slots()` runs.
// A group (dsv41_prefill_map.h, dsv41_pf_group_pass): a step takes `group` steps of the walk's rows layer by layer,
// `passes` layers each, so the launch runs the rows of a walk of `walked()` steps and the compared ones are its last
// step's last cohort's.
struct Dsv41PfLaunchSteps {
    uint32_t steps, passes, group;
    bool looped() const {
        return steps > 1u;
    }
    uint32_t walked() const {
        return steps * group;
    }
    uint32_t runs() const {
        return walked() * passes;
    }
    // The launch's run of its last step's cohort `cohort`'s pass k.
    uint32_t cohort_run(uint32_t cohort, uint32_t k) const {
        return (steps - 1u) * group * passes + dsv41_pf_group_pass(group, k, cohort);
    }
    uint32_t run(uint32_t k) const {
        return cohort_run(group - 1u, k);
    }
    uint32_t slots() const {
        return dsv41_pf_run_slots(runs(), group);
    }
    bool kept(uint32_t k) const {
        return run(k) + slots() >= runs();
    }
    // The chains' step's passes and a home chip's step's runs: a group's cohorts' passes in turn.
    uint32_t step_passes() const {
        return group * passes;
    }
    // The chains' pass of the compared cohort's pass k: the launch's run of it within its step.
    uint32_t chain_pass(uint32_t k) const {
        return dsv41_pf_group_pass(group, k, group - 1u);
    }
    // Whether a home chip's other slot holds, at the launch's end, the last pass of the walk's step before the last:
    // a group's cohort before the last's, or a walk's step before's of one pass a step.
    bool before_kept() const {
        return group > 1u || (looped() && slots() > passes);
    }
    // The position of the last step's first row in a stream whose launch begins at `position`, `rows` a step.
    uint32_t last(uint32_t position, uint32_t rows) const {
        return position + (walked() - 1u) * rows;
    }
};

// The group's control: the proxy's last cohort's last layer takes the hand-off of the cohort before's layer before
// (dsv41_prefill_pass_bench, step_expected), which the launch must not.
constexpr uint32_t dsv41_pf_cohort_control = 67u;

// Throws unless the launch's group is one a launch holds, by name: a power of two steps a step to
// TT_DSV41_PF_GROUP_MAX, and past one the plain synthetic launch of one step, where a group is built (`source`: the
// launch holds a source layer), with no control but the group's own. A group past two is dealt by pair
// (dsv41_pf_group_pairs). Its homes are a launch's (dsv41_pf_launch_homes): each runs its own stream's cohorts in
// its own run slots.
static void dsv41_pf_require_group(const Dsv41PfLaunchSteps &walk, const Dsv41PfPassBench &bench, bool one_slot,
                                   bool engram, bool source) {
    if (!dsv41_pf_group_ok(walk.group)) {
        throw std::runtime_error("prefill pass: a group of " + std::to_string(walk.group) +
                                 " steps a step: a group is a power of two to " +
                                 std::to_string(TT_DSV41_PF_GROUP_MAX) +
                                 " (a home chip's run slots hold that many cohorts and the expert stage's sets "
                                 "their halves)");
    }
    if (dsv41_pf_group_pairs(walk.group) && !bench.pairs) {
        throw std::runtime_error("prefill pass: a group of " + std::to_string(walk.group) +
                                 " steps a step is dealt by pair (--pairs 1): the expert stage's sets hold its "
                                 "halves, not its cohorts");
    }
    const bool uncontrolled = bench.control == 0u || bench.control == dsv41_pf_cohort_control;
    const bool plain = !walk.looped() && uncontrolled && !dsv41_pf_host_picks(bench) && !one_slot && !engram &&
                       bench.dot_members == 0u && !bench.fronts && !bench.last_rows && !bench.load && !source;
    if (bench.under && bench.pairs && dsv41_pf_group_pairs(walk.group)) {
        throw std::runtime_error("prefill pass: --under with --pairs at a group of " + std::to_string(walk.group) +
                                 ": the order of a sitting is not built (a half's merged units under the other "
                                 "half's sitting, a repacker's second place and a down member's second y place)");
    }
    if (bench.under && (walk.group != 2u || bench.control || bench.unit_teams || bench.unit_rows)) {
        throw std::runtime_error(
            "prefill pass: --under (the units under W + N) is of a group of two on the 32-row image, with no "
            "control, --unit-teams or --unit-rows: its unit teams are its own, and the 64-row image does not hold it "
            "(its member end)");
    }
    if (bench.pairs && (walk.group < 2u || bench.under || bench.control || bench.unit_teams || bench.unit_rows)) {
        throw std::runtime_error(
            "prefill pass: --pairs (a deal a pair) is of a group of two or four on the 32-row image, without --under "
            "(a cohort's routes are not in before the units there), a control, --unit-teams or --unit-rows");
    }
    if (walk.group > 1u && !plain) {
        throw std::runtime_error(
            "prefill pass: a group of " + std::to_string(walk.group) +
            " steps takes one step and window layers, with no control but " + std::to_string(dsv41_pf_cohort_control) +
            ", no --hot, --slots 1, --fronts, Engram add, --dot-members, --last-rows or load: none is built over "
            "a group");
    }
}

// Throws unless a check launch of `passes` passes of the chains, `group` of them a layer, has a debug slot for each
// index layer's units' positions under the schedule `index_layers`: its members' own refusal at their start
// (dsv41_positions_slots_run), by name.
static void dsv41_pf_require_positions_slots(uint64_t index_layers, uint32_t passes, uint32_t group) {
    if (!dsv41_pf_positions_slots_fit(uint32_t(index_layers), uint32_t(index_layers >> 32), passes,
                                      dsv41_pf_group_shift(group))) {
        throw std::runtime_error(
            "prefill pass: a launch of " + std::to_string(passes) + " passes of the chains, " + std::to_string(group) +
            " a layer: its members copy an index layer's units' positions to a debug slot a layer, " +
            std::to_string(TT_DSV41_UNIT_POSITIONS_SLOTS) + " at most through its last layer, under a schedule of " +
            std::to_string(TT_DSV41_SCHEDULE_LAYERS) + " passes");
    }
}

// Throws where a chip's plan of a launch whose units run under W + N (`under`) lays a repacker on a unit team
// (`unit_teams`, bit t: team t): its window holds its group's o through its team's units.
static void dsv41_pf_require_under(const Dsv41MoePlan &plan, uint32_t users, uint32_t unit_teams, bool under) {
    for (const Dsv41SharedRole &r : dsv41_shared_roles(plan, users)) {
        if (under && r.role == TT_DSV41_SHARED_REPACK && (unit_teams >> r.at / plan.team & 1u)) {
            throw std::runtime_error("prefill pass: the units under W + N: repack job " + std::to_string(r.index) +
                                     " lies on member " + std::to_string(r.at % plan.team) + " of unit team " +
                                     std::to_string(r.at / plan.team) +
                                     ", whose window a unit's tokens take while the job's o lands");
        }
    }
}

// Throws unless the walk is one a launch holds: 1 to the steps a chain chip's token table holds
// (dsv41_pf_tokens_steps), its runs' rows of `rows` a run numbered over the launch in a home chip's 16 bits
// (TT_DSV41_PF_MAX_ROWS), and its steps' rows from `position` all positions of the RoPE tables.
static void dsv41_pf_require_walk(const Dsv41PfLaunchSteps &walk, uint32_t position, uint32_t rows) {
    const uint32_t held = dsv41_pf_tokens_steps(dsv41_shape(dsv41_pf_tops_users).block_rows);
    if (walk.steps == 0u || walk.steps > held) {
        throw std::runtime_error("prefill pass: a launch of " + std::to_string(walk.steps) +
                                 " steps: a chain chip's token table holds 1 to " + std::to_string(held) +
                                 " steps' tokens");
    }
    const uint64_t launch_rows = uint64_t(walk.runs()) * rows;
    if (launch_rows > TT_DSV41_PF_MAX_ROWS) {
        throw std::runtime_error("prefill pass: " + std::to_string(walk.steps) + " steps of " +
                                 std::to_string(walk.passes) + " passes of " + std::to_string(rows) + " rows are " +
                                 std::to_string(launch_rows) +
                                 " launch rows: a home chip numbers a launch's rows over its steps and runs in 16 "
                                 "bits, " +
                                 std::to_string(TT_DSV41_PF_MAX_ROWS) + " at most");
    }
    if (uint64_t(position) + uint64_t(walk.walked()) * rows > TT_DSV41_ROPE_POSITIONS) {
        throw std::runtime_error("prefill pass: " + std::to_string(walk.walked()) + " steps of " +
                                 std::to_string(rows) + " rows from position " + std::to_string(position) +
                                 " pass the RoPE tables' " + std::to_string(TT_DSV41_ROPE_POSITIONS) + " positions");
    }
}

// A chain's block's users' first rows' positions at a walk's step `at` (dsv41_pf_chain_positions at the home's
// position that step): the chain's block row 0 is run row `first_row` of its home's stream, which begins the walk at
// `position` and moves `rows` rows a step. What the owners' hook lays in the chain's users' lines from its token
// table's header, and the rows of the RoPE tables a synthetic walk's chain chips hold for the step.
static std::vector<uint32_t> dsv41_pf_step_positions(uint32_t position, uint32_t rows, uint32_t first_row,
                                                     uint32_t at) {
    const uint32_t block_rows = dsv41_shape(dsv41_pf_tops_users).block_rows;
    return dsv41_pf_chain_positions(position + at * rows, first_row / block_rows);
}

// Throws unless a looped launch's ends are those the prefill image's steps take: a start's under the loop's bit,
// alone or with Engram's lookups (dsv41_pf_starts, the image's dsv41_loop_alone).
static void dsv41_pf_require_loop_ends(uint32_t ends) {
    if ((ends & TT_DSV41_STEP_LOOP) && dsv41_pf_starts(ends)) {
        return;
    }
    char text[224];
    std::snprintf(text, sizeof(text),
                  "prefill pass: a looped launch's steps are a start and its passes alone (ends 0x%02x) or with "
                  "Engram's lookups (0x%02x), and this launch's ends are 0x%02x",
                  unsigned(TT_DSV41_STEP_LOOP | TT_DSV41_STEP_START),
                  unsigned(TT_DSV41_STEP_LOOP | TT_DSV41_STEP_START | TT_DSV41_STEP_ENGRAM), unsigned(ends));
    throw std::runtime_error(text);
}

// Throws unless a launch past one step is the bench's plain one: no control but the walk's (41 to 43) and the
// dealer's start's (58 and 59), no --hot, every slot of a chain's waves and no Engram add on a host-laid park
// (`host_park`: a park is one step's rows'; the launch's own lookups make each step's). None of those is built over
// steps.
static void dsv41_pf_require_walk_plain(const Dsv41PfLaunchSteps &walk, uint32_t control, uint32_t hot, bool one_slot,
                                        bool host_park) {
    const bool stepped = control == 0u || (control >= 41u && control <= 43u) || control == 58u || control == 59u;
    if (walk.looped() && (!stepped || hot || one_slot || host_park)) {
        throw std::runtime_error(
            "prefill pass: a launch of " + std::to_string(walk.steps) +
            " steps takes no control but 41 to 43, 58 and 59, no --hot, no --slots 1 and no Engram add on a "
            "host-laid park (--engram 1): none is built over steps");
    }
}

// Throws unless every router tile of a looped launch's chain chip `chip` has each span's FFN holder among its
// members' jobs `roles` (holder job span x TT_DSV41_BLOCK_CHIPS + q is of router tile q). The step edge's order rests
// on it on this image: a step has no head, and what puts a router tile's last layer of a step before the edge is a
// member's end, which waits for the tile's last spans in the window after the step's last pass (dsv41_moe, the
// holder's wait on TT_DSV41_ROUTER_SPANS_DONE_ADDR), and the edge counts every member's end.
static void dsv41_pf_require_holders(size_t chip, const std::vector<Dsv41SharedRole> &roles, const Dsv41Shape &shape) {
    std::vector<bool> held(dsv41_shared_role_jobs(TT_DSV41_SHARED_HOLDER, shape));
    for (const Dsv41SharedRole &role : roles) {
        if (role.role == TT_DSV41_SHARED_HOLDER && role.index < held.size()) {
            held[role.index] = true;
        }
    }
    const size_t lacks = size_t(std::find(held.begin(), held.end(), false) - held.begin());
    if (held.empty() || lacks != held.size()) {
        throw std::runtime_error("prefill pass: chip " + std::to_string(chip) + "'s plan gives no member span " +
                                 std::to_string(lacks / TT_DSV41_BLOCK_CHIPS) + "'s FFN holder of router tile " +
                                 std::to_string(lacks % TT_DSV41_BLOCK_CHIPS) +
                                 ": a looped launch's step edge rests on a member's end behind every router tile's "
                                 "last spans");
    }
}

// A walk's step edge (dsv41.h, the step edge) on the chains' chips `chain_chips` of `chips`, in place of decode's every
// chip: the chips by bit (a home chip and an idle chip neither mark nor are waited for), each chip's looping workers,
// its plan's members and its owners, by their slots of its line (`tiles_of` a chip: dsv41_edge_tiles, which holds
// them distinct), and their count a chip, its line's target. Throws for chain chips of unlike counts: the walk's
// report names one target.
struct Dsv41PfEdge {
    uint32_t mask, target;
    std::vector<std::vector<uint32_t>> tiles;
    bool loops(size_t chip, uint32_t slot) const {
        return tiles[chip][slot] != dsv41_no_tile;
    }
};
static Dsv41PfEdge dsv41_pf_edge(size_t chips, const std::vector<size_t> &chain_chips,
                                 const std::function<std::vector<uint32_t>(size_t)> &tiles_of) {
    Dsv41PfEdge edge{0u, 0u, std::vector<std::vector<uint32_t>>(chips)};
    for (size_t chip : chain_chips) {
        edge.mask |= 1u << chip;
        edge.tiles[chip] = tiles_of(chip);
        const uint32_t workers = uint32_t(edge.tiles[chip].size() -
                                          std::count(edge.tiles[chip].begin(), edge.tiles[chip].end(), dsv41_no_tile));
        if (chip != chain_chips[0] && workers != edge.target) {
            throw std::runtime_error("prefill pass: chain chip " + std::to_string(chip) + " has " +
                                     std::to_string(workers) + " looping workers and chain chip " +
                                     std::to_string(chain_chips[0]) + " " + std::to_string(edge.target) +
                                     ": a walk's step edge is laid with one target a chip");
        }
        edge.target = workers;
    }
    return edge;
}

// The synthetic bench's tokens of a walk's step `at` by global row, of `rows` global rows: the bench's own of the
// rows numbered on from the step before's (dsv41_bench_token with no tokens set), so that no two rows of a launch's
// steps name one embedding row. Step 0's are the bench's as every launch has them.
static std::vector<uint32_t> dsv41_pf_synthetic_tokens(size_t rows, uint32_t at) {
    if (!dsv41_bench_tokens.empty() || (uint64_t(at) + 1u) * rows > dsv41_dram_vocab) {
        throw std::runtime_error("prefill pass: step " + std::to_string(at) + " of a synthetic walk of " +
                                 std::to_string(rows) +
                                 " rows a step: its rows take the bench's own tokens, distinct over the steps, " +
                                 std::to_string(dsv41_dram_vocab / rows) + " steps at most");
    }
    std::vector<uint32_t> tokens(rows);
    for (size_t g = 0; g < rows; ++g) {
        tokens[g] = dsv41_bench_token(uint32_t(at * rows + g));
    }
    return tokens;
}

// A chain's tokens of a walk's step in block row order, of the step's tokens by global row: the chain's block row b
// is run row `first_row` + b of its home's chains `chains`.
static std::vector<uint32_t> dsv41_pf_chain_tokens(const Dsv41Step &step, const std::vector<uint32_t> &chains,
                                                   uint32_t first_row, const std::vector<uint32_t> &tokens) {
    std::vector<uint32_t> of(dsv41_shape(dsv41_pf_tops_users).block_rows);
    for (uint32_t b = 0; b < of.size(); ++b) {
        of[b] = tokens.at(dsv41_pf_chain_user(step, chains, first_row + b));
    }
    return of;
}

// A chain's chips' token table of a walk as its words (TtDsv41PfTokenHeader, then dsv41_pf_tokens_dram's lay): the
// header of the launch `nonce`, whose steps are `step_rows` rows of the chain's home's stream, the chain's block row
// 0 at `position` in the first; then each step's lead line and its tokens in block row order (`steps`[step][block
// row]). A lead line ends with the history of the step's block row 0 in `prompt`, the nearest last
// (dsv41_pf_history), and is zeros without one: a synthetic walk's and a group's lines' history has no reader.
static std::vector<uint32_t> dsv41_pf_token_table(uint32_t nonce, uint32_t step_rows, uint32_t position,
                                                  const std::vector<std::vector<uint32_t>> &steps,
                                                  const std::vector<uint32_t> *prompt) {
    const uint32_t block_rows = dsv41_shape(dsv41_pf_tops_users).block_rows;
    const TtDsv41PfTokenHeader header{nonce, uint32_t(steps.size()), step_rows, position, {}};
    std::vector<uint32_t> table(sizeof(header) / 4u);
    std::memcpy(table.data(), &header, sizeof(header));
    for (uint32_t s = 0; s < steps.size(); ++s) {
        if (steps[s].size() != block_rows) {
            throw std::runtime_error("prefill pass: a step's tokens of a chain are " + std::to_string(steps[s].size()) +
                                     ", not its block's " + std::to_string(block_rows) + " rows'");
        }
        table.resize(table.size() + TT_DSV41_PF_TOKENS_LEAD_BYTES / 4u);
        if (prompt) {
            const std::array<uint32_t, TT_DSV41_LINE_HISTORY> history =
                dsv41_pf_history(*prompt, position + s * step_rows);
            std::copy(history.begin(), history.end(), table.rbegin());
        }
        table.insert(table.end(), steps[s].begin(), steps[s].end());
    }
    return table;
}

// Lays a chain chip's token table (dsv41_pf_token_table) on its channel, one of a launch's writes there
// (dsv41_pf_require_launch_write: a table past its range is refused by it).
static void dsv41_pf_lay_tokens(TtSimApi &api, size_t chip, const std::vector<uint32_t> &table) {
    const uint64_t bytes = uint64_t(table.size()) * 4u;
    dsv41_pf_require_launch_write(chip, false, TT_DSV41_PF_TOKENS_DRAM_ADDR, bytes);
    write_tile_bytes(api, chip, dram_endpoint(TT_DSV41_PF_TOKENS_CHANNEL, 0u).coord, TT_DSV41_PF_TOKENS_DRAM_ADDR,
                     table.data(), bytes);
}

// The words of a chain chip's token table through its first `steps` steps.
static size_t dsv41_pf_tokens_words(uint32_t steps) {
    const uint32_t block_rows = dsv41_shape(dsv41_pf_tops_users).block_rows;
    return (sizeof(TtDsv41PfTokenHeader) + size_t(steps) * dsv41_pf_tokens_step_bytes(block_rows)) / 4u;
}

// Lays step `step`'s lead line and tokens of a chain chip's token table `table` alone, where the table's lay has
// them: a held step's, at its hold.
static void dsv41_pf_lay_step_tokens(TtSimApi &api, size_t chip, const std::vector<uint32_t> &table, uint32_t step) {
    const size_t first = dsv41_pf_tokens_words(step), words = dsv41_pf_tokens_words(step + 1u) - first;
    if (first + words > table.size()) {
        throw std::runtime_error("prefill pass: chip " + std::to_string(chip) + "'s token table holds no step " +
                                 std::to_string(step));
    }
    const uint64_t addr = TT_DSV41_PF_TOKENS_DRAM_ADDR + first * 4u;
    dsv41_pf_require_launch_write(chip, false, addr, words * 4u);
    write_tile_bytes(api, chip, dram_endpoint(TT_DSV41_PF_TOKENS_CHANNEL, 0u).coord, addr, table.data() + first,
                     words * 4u);
}

// A held launch's go (TtDsv41Loop go) to its `tiles`, a chip's in turn, written while each waits at its hold.
static void dsv41_pf_go_out(TtSimApi &api, const std::vector<std::vector<uint32_t>> &tiles, uint32_t go) {
    dsv41_pf_parallel(tiles.size(), [&](size_t chip) {
        for (uint32_t coord : tiles[chip]) {
            write_tile_bytes(api, chip, coord, TT_DSV41_LOOP_ADDR + offsetof(TtDsv41Loop, go), &go, 4u);
        }
    });
}

// The most steps a standing launch of `passes` passes a step holds: a looped launch's nonces' (dsv41_loop_nonce), and
// those whose windows a chain member's rows' counts hold, halves of a word (dsv41_moe refuses a step past them).
static uint32_t dsv41_pf_standing_bound(uint32_t passes) {
    constexpr uint32_t nonces = (TT_NONCE_COUNT_MASK + 1u) / 2u / (2u * TT_DSV41_STEP_NONCES) - 1u;
    return std::min(nonces, 0xFFFFu / ((TT_DSV41_ROW_UNITS - 1u) * passes));
}

// Whether every chain chip's owners count `done` steps by `deadline` (decode's dsv41_launch_held): an owner's count
// follows its edge, which follows every worker's mark of the step, so no chain worker is inside a step then.
static bool dsv41_pf_chains_held(TtSimApi &api, const Dsv41Step &step, const std::vector<size_t> &chain_chips,
                                 uint32_t done, std::chrono::steady_clock::time_point deadline) {
    for (size_t chip : chain_chips) {
        for (uint32_t coord : step.chips[chip].owners) {
            const uint64_t at = open_tile_l1(api, chip, coord, TT_DSV41_LOOP_ADDR + offsetof(TtDsv41Loop, done));
            while (read_u32(api, at) < done) {
                if (std::chrono::steady_clock::now() > deadline) {
                    return false;
                }
            }
        }
    }
    return true;
}

// Starts tiles loaded into a launch that stands, `tiles`[chip], each chip's by its first one's clock as it reads. No
// lead holds them together: a tile of the launch's waits for its make's go behind its start (pf_wait_jobs), and a
// start a lead ahead held a make's first scan for its key block's new scanners.
static void dsv41_pf_start_late(TtSimApi &api, const Dsv41Step &step, const std::vector<std::vector<uint32_t>> &tiles) {
    const auto at = std::chrono::steady_clock::now();
    for (size_t chip = 0; chip < tiles.size(); ++chip) {
        if (!tiles[chip].empty()) {
            start_ep32_jobs(api, chip, tiles[chip],
                            wall_clock_at(api, chip, tiles[chip].front(), step.chips[chip].mhz, at));
        }
    }
}

// Ends a launch that stands at its hold, as decode's dsv41_launch_end_held: its chains' workers leave their loops by
// the go's end word and their results are taken as a launch's end takes them; the home block's servers and the tiles
// that wait for a make, none with a piece or a request in flight at a hold, are held where they stand; its links are
// stopped and its hubs held (dsv41_stop_links_held).
static void dsv41_pf_standing_end(TtSimApi &api, const Dsv41Step &step, Dsv41PfStanding &standing) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    dsv41_pf_go_out(api, standing.workers, TT_DSV41_LOOP_END);
    for (size_t chip = 0; chip < standing.workers.size(); ++chip) {
        for (uint32_t coord : standing.workers[chip]) {
            (void)finish_ep32_job(api, chip, coord, standing.nonce, deadline, "prefill pass, a standing launch's end");
        }
        for (uint32_t coord : standing.servers[chip]) {
            hold_ep32_worker(api, chip, coord);
        }
    }
    for (const auto &[tile, go] : standing.waiting) {
        hold_ep32_worker(api, tile.first, tile.second);
    }
    dsv41_stop_links_held(api, step, standing.hubs, standing.nonce, deadline);
    dsv41_pf_require_tasks_stand(api, standing.tasks);
    standing = Dsv41PfStanding{standing.bound};
}

// Lays a launch's first step's positions on a chain chip, the schedule's words (dsv41_write_schedule_words), one of a
// launch's writes there: every launch's begin is handed them, since a walk's owners' hook (dsv41_owner_lines_next)
// leaves its last step's there.
static void dsv41_pf_lay_positions(TtSimApi &api, const Dsv41Step &step, size_t chip, uint32_t users,
                                   const std::vector<uint32_t> &positions) {
    dsv41_pf_require_launch_write(chip, false, dsv41_rope_dram_addr + TT_DSV41_ROPE_USERS_AT,
                                  TT_DSV41_SCHEDULE_BYTES - TT_DSV41_ROPE_USERS_AT);
    dsv41_write_schedule_words(api, step, chip, users, positions);
}

// Where a record's last step's lines begin, of a walk whose every step is `layers` layers' lines to a team (a
// layer's end its LAST line): past the LAST line before the record's last `layers` of them, or at the record's first
// line where none is before them.
static size_t dsv41_pf_last_step_first(const std::vector<TtDsv41PfTaken> &lines, uint32_t layers) {
    uint32_t ends = 0;
    for (size_t i = lines.size(); i-- > 0u;) {
        ends += lines[i].flags & TT_DSV41_LINE_LAST ? 1u : 0u;
        if (ends > layers) {
            return i + 1u;
        }
    }
    return 0u;
}

// A walk's chain chip's stage as its last step left it: every member's record cut to that step's lines
// (dsv41_pf_last_step_first) and their stamps. A record's count becomes those lines' where the record holds the
// step whole (the end of the step before, or every line of the launch); a record whose ring has lost lines of the
// step keeps its count, and the check of the units refuses it by name.
static Dsv41PfStageRead dsv41_pf_last_step(Dsv41PfStageRead read, uint32_t layers) {
    for (Dsv41PfTakenRead &taken : read.taken) {
        const size_t first = dsv41_pf_last_step_first(taken.lines, layers);
        const bool whole = first != 0u || taken.count == taken.lines.size();
        taken.lines.erase(taken.lines.begin(), taken.lines.begin() + ptrdiff_t(first));
        const size_t stamped = std::min(taken.stamps.size(), taken.lines.size());
        taken.stamps.erase(taken.stamps.begin(), taken.stamps.end() - ptrdiff_t(stamped));
        taken.count = whole ? uint32_t(taken.lines.size()) : taken.count;
    }
    return read;
}

// A walk's chain chip's stage as the step before its last left it: every member's record less its last step's lines
// (dsv41_pf_last_step_first), its count and its stamps with them.
static Dsv41PfStageRead dsv41_pf_before_last_step(Dsv41PfStageRead read, uint32_t layers) {
    for (Dsv41PfTakenRead &taken : read.taken) {
        const size_t gone = taken.lines.size() - dsv41_pf_last_step_first(taken.lines, layers);
        taken.lines.resize(taken.lines.size() - gone);
        taken.stamps.resize(taken.stamps.size() - std::min(taken.stamps.size(), gone));
        taken.count -= uint32_t(gone);
    }
    return read;
}

// A walk's chain chips' stages by step, [step][chip], of the stages as the launch left them: a step's records hold
// that step's lines alone (dsv41_pf_last_step of the stage less the steps after it), so the check of the units reads
// each step against its own proxy's parks.
static std::vector<std::vector<Dsv41PfStageRead>> dsv41_pf_stages_by_step(std::vector<Dsv41PfStageRead> stages,
                                                                          uint32_t layers, uint32_t steps) {
    std::vector<std::vector<Dsv41PfStageRead>> by(steps);
    for (uint32_t s = steps; s-- > 0u;) {
        for (Dsv41PfStageRead &read : stages) {
            by[s].push_back(dsv41_pf_last_step(read, layers));
            read = dsv41_pf_before_last_step(std::move(read), layers);
        }
    }
    return by;
}

// The teams' record (a team's member 0's) of `stages` with the most lines by `lines_of`, with its chip and team.
struct Dsv41PfBusiest {
    size_t lines = 0, chip = 0;
    uint32_t team = 0;
};
static Dsv41PfBusiest dsv41_pf_busiest(const std::vector<Dsv41PfStageRead> &stages,
                                       const std::function<size_t(const Dsv41PfTakenRead &)> &lines_of) {
    Dsv41PfBusiest busiest;
    for (const Dsv41PfStageRead &read : stages) {
        for (uint32_t t = 0; t < TT_DSV41_CHIP_EXPERTS; ++t) {
            const size_t lines = lines_of(dsv41_pf_team_taken(read, t));
            busiest = lines > busiest.lines ? Dsv41PfBusiest{lines, read.chip, t} : busiest;
        }
    }
    return busiest;
}

// The most lines one layer's deal left in a team's record.
static size_t dsv41_pf_deal_lines(const Dsv41PfTakenRead &taken) {
    size_t most = 0, run = 0;
    for (size_t i = 0; i < taken.lines.size(); ++i) {
        run = i != 0u && taken.lines[i - 1u].layer == taken.lines[i].layer ? run + 1u : 1u;
        most = std::max(most, run);
    }
    return most;
}

// Whether every team's record of a walk's step's stages (one step's of dsv41_pf_stages_by_step) holds the step's
// lines whole: dsv41_pf_last_step keeps the count of a record whose ring has lost lines of the step.
static bool dsv41_pf_step_whole(const std::vector<Dsv41PfStageRead> &stages) {
    const auto lost = [](const Dsv41PfTakenRead &taken) { return size_t(taken.count != taken.lines.size()); };
    return dsv41_pf_busiest(stages, lost).lines == 0u;
}

// The first step of a walk that the check of the units covers, of its stages by step: every team's record holds that
// step's lines and every later step's whole. A record's ring holds its team's last TT_DSV41_PF_TAKEN_LINES lines, so
// the steps it has lost are the walk's first. The last step is always covered: a record that has lost lines of it is
// the check's refusal by name (dsv41_pf_taken_differs).
static uint32_t dsv41_pf_first_covered(const std::vector<std::vector<Dsv41PfStageRead>> &by_step) {
    uint32_t first = uint32_t(by_step.size()) - 1u;
    while (first != 0u && dsv41_pf_step_whole(by_step[first - 1u])) {
        first -= 1u;
    }
    return first;
}

// The lines a walk's steps left in the chains' chips' teams' records (each team's member 0's, `stages` as the launch
// left them), by step: step s of a record is its lines to its `layers` x (s + 1)th LAST line. None where a record's
// ring has lost a line or holds other than `steps` steps.
static std::vector<uint32_t> dsv41_pf_step_lines(const std::vector<Dsv41PfStageRead> &stages, uint32_t layers,
                                                 uint32_t steps) {
    std::vector<uint32_t> lines(steps);
    for (const Dsv41PfStageRead &read : stages) {
        for (uint32_t t = 0; t < TT_DSV41_CHIP_EXPERTS; ++t) {
            const Dsv41PfTakenRead &taken = dsv41_pf_team_taken(read, t);
            uint32_t ends = 0;
            for (size_t i = 0; i < taken.lines.size() && ends < layers * steps; ++i) {
                lines[ends / layers] += 1u;
                ends += taken.lines[i].flags & TT_DSV41_LINE_LAST ? 1u : 0u;
            }
            if (taken.count != taken.lines.size() || ends != layers * steps) {
                return {};
            }
        }
    }
    return lines;
}

// The first team of a finished walk's chain chip whose taken word (TtDsv41PfTakenLine at its member 0) is not what
// its last step leaves, by name; none when every team's is: the nonce `step` of that step's first place (the dealer's
// write at the step's start; the host's lay, the launch's, where a step deals nothing) and as many places on as the
// team's record holds lines of the step (`last`, dsv41_pf_last_step's) and the chip's dealer cast it.
static std::string dsv41_pf_taken_words_differ(TtSimApi &api, const Dsv41PfStageRead &last, uint32_t step) {
    for (uint32_t t = 0; t < TT_DSV41_CHIP_EXPERTS; ++t) {
        const Dsv41PfTakenRead &taken = dsv41_pf_team_taken(last, t);
        TtDsv41PfTakenLine line{};
        read_tile_bytes(api, last.chip, taken.coord, TT_DSV41_MOE_TAKEN_ADDR, &line, sizeof(line));
        const uint32_t lines = uint32_t(taken.lines.size());
        if (line.nonce == tt_nonce_add(step, lines) && last.dealer.cast[t] == lines) {
            continue;
        }
        char text[256];
        std::snprintf(text, sizeof(text),
                      "chip %zu: team %u's taken word (its member 0 %s) is 0x%08x: its last step's first place is "
                      "0x%08x, its record holds %u lines of that step and the chip's dealer cast it %u",
                      last.chip, t, worker_name(last.chip, taken.coord).c_str(), line.nonce, step, lines,
                      last.dealer.cast[t]);
        return text;
    }
    return std::string();
}

// Throws unless every tile of `workers` ([chip][tile]) of a finished walk has ended its `steps` steps by its own
// count (TtDsv41Loop done: a chain chip's member's and owner's dsv41_steps', a home chip's member's and dealer's);
// the first that has not, by name. Returns the tiles.
static size_t dsv41_pf_require_stepped(TtSimApi &api, const std::vector<std::vector<uint32_t>> &workers,
                                       uint32_t steps) {
    size_t tiles = 0;
    for (size_t chip = 0; chip < workers.size(); ++chip) {
        for (uint32_t coord : workers[chip]) {
            TtDsv41Loop loop{};
            read_tile_bytes(api, chip, coord, TT_DSV41_LOOP_ADDR, &loop, sizeof(loop));
            if (loop.done != steps) {
                throw std::runtime_error("prefill pass: the launch finished and " + worker_name(chip, coord) +
                                         " has ended " + std::to_string(loop.done) + " of its " +
                                         std::to_string(steps) + " steps");
            }
            tiles += 1u;
        }
    }
    return tiles;
}

// A finished walk's step edges as the chains' chips' owners stamped them (TtDsv41EdgeLine), each on its own tile's
// clock, as the walk's line's words; `stages` are the chips' stages as the launch left them. An owner 0's edge from
// its EDGE piece's send to the last flag it waits for, and an owner's hook from that flag to its lines' step words
// stored: each the median of the owners' means over the walk's edges and the most of any edge with its chip, the first
// with the least of the means beside it. The last edge's hook by parts (owner_positions_out's stamps): the token
// table's two reads with the lines' lay, the positions' writes, the step words' store. And a row piece ahead of its
// chip's dealer, which its request's line orders: the requests of a step the dealers found open at their start of it
// and kept, over the launch, with their chips (TtDsv41PfDealer kept, dsv41_pf_open_of_step); and how far a dealer's
// start was ahead of its step's first request, by chain chip from its start of the last step (`begun`) to its first
// grant of that step's first deal, which follows the request by a scan of the casters' lines at most, the least with
// its chip, and the dealers' scans' cycles over the launch. The dealer keeps a deal's first grant by layer mod
// TT_DSV41_PF_DEAL_LAYERS: a step of more deals has no such time held. Throws for an owner whose edges are not the
// walk's.
static std::string dsv41_pf_walk_edges(TtSimApi &api, const Dsv41Step &step,
                                       const std::vector<Dsv41PfStageRead> &stages, const Dsv41PfLaunchSteps &walk) {
    struct Most {
        double us = 0.0;
        size_t chip = 0;
    };
    const auto take_most = [](Most &most, double us, size_t chip) { most = us > most.us ? Most{us, chip} : most; };
    const auto median = [](std::vector<double> v) {
        std::sort(v.begin(), v.end());
        return v[v.size() / 2u];
    };
    const uint32_t first_deal = dsv41_first_ffn(TT_DSV41_STEP_START);
    const bool dealt = walk.passes > first_deal && walk.passes - first_deal <= TT_DSV41_PF_DEAL_LAYERS;
    std::vector<double> flag, store, reads, positions, words, margins, scans;
    Most flag_most, flag_least, store_most, margin_least, scan_most;
    size_t ungranted = 0;
    uint32_t kept = 0;
    std::string kept_chips;
    for (size_t i = 0; i < stages.size() * TT_DSV41_CHIP_OWNERS; ++i) {
        const Dsv41PfStageRead &stage = stages[i / TT_DSV41_CHIP_OWNERS];
        const size_t chip = stage.chip;
        const uint32_t o = uint32_t(i % TT_DSV41_CHIP_OWNERS), coord = step.chips[chip].owners[o];
        const double mhz = step.chips[chip].mhz;
        TtDsv41EdgeLine line{};
        uint32_t out[2];
        read_tile_bytes(api, chip, coord, TT_DSV41_OWNER_EDGE_LINE_ADDR, &line, sizeof(line));
        read_tile_bytes(api, chip, coord, TT_DSV41_OWNER_SCHEDULE_ADDR + 4u, out, sizeof(out));
        if (line.edges + 1u != walk.steps) {
            throw std::runtime_error("prefill pass: the launch finished and " + worker_name(chip, coord) + " closed " +
                                     std::to_string(line.edges) + " edges of a walk of " + std::to_string(walk.steps) +
                                     " steps");
        }
        store.push_back(double(line.store_cycles) / line.edges / mhz);
        take_most(store_most, double(line.store_most) / mhz, chip);
        reads.push_back(double(out[0] - line.flagged) / mhz);
        positions.push_back(double(out[1] - out[0]) / mhz);
        words.push_back(double(line.stored - out[1]) / mhz);
        if (o == 0u) {
            const double mean = double(line.flag_cycles) / line.edges / mhz;
            flag_least = flag.empty() || mean < flag_least.us ? Most{mean, chip} : flag_least;
            flag.push_back(mean);
            take_most(flag_most, double(line.flag_most) / mhz, chip);
        }
        if (o != TT_DSV41_DEALER) {
            continue;
        }
        kept += stage.dealer.kept;
        kept_chips += stage.dealer.kept ? " " + std::to_string(chip) : "";
        if (!dealt) {
            continue;
        }
        const uint32_t granted = stage.dealer.first_grant[first_deal % TT_DSV41_PF_DEAL_LAYERS];
        if (granted == 0u) {
            ungranted += 1u;
            continue;
        }
        const double margin = double(int32_t(granted - stage.dealer.begun)) / mhz;
        margin_least = margins.empty() || margin < margin_least.us ? Most{margin, chip} : margin_least;
        margins.push_back(margin);
        const TtDsv41PfScans &idle = stage.dealer.scans, &cast = stage.dealer.deal_scans;
        scans.push_back(double(idle.cycles + cast.cycles) / double(std::max(idle.count + cast.count, 1u)) / mhz);
        take_most(scan_most, double(std::max(idle.most, cast.most)) / mhz, chip);
    }
    char margin_text[1024] = "";
    if (!margins.empty()) {
        std::snprintf(margin_text, sizeof(margin_text),
                      "; from a dealer's start of the last step, its casters' lines read, to its first grant of that "
                      "step's first deal %.1f us at least (chip %zu), %.1f median over %zu chain chips%s, a scan of "
                      "the casters' lines %.1f us (median of the chips' means over the launch; the longest %.1f, chip "
                      "%zu)",
                      margin_least.us, margin_least.chip, median(margins), margins.size(),
                      ungranted ? (", " + std::to_string(ungranted) + " more with no grant in that deal").c_str() : "",
                      median(scans), scan_most.us, scan_most.chip);
    }
    char kept_text[512];
    std::snprintf(kept_text, sizeof(kept_text),
                  "; a row piece ahead of its chip's dealer is ordered by its request's line: the dealers found %u "
                  "requests of the step open at a step's start over the launch and kept them%s%s",
                  kept, kept ? ", on chips" : "", kept_chips.c_str());
    char text[2560];
    std::snprintf(
        text, sizeof(text),
        "   the walk's %u edges (measured on the device, each owner's clock): on owner 0 from its EDGE piece's send to "
        "the last flag %.1f us (median of %zu chips' means, the least %.1f, chip %zu; the most of any edge %.1f, chip "
        "%zu); an owner's hook, from its last flag to its lines' step words stored, %.1f us (median of %zu owners' "
        "means; the most of any edge %.1f, chip %zu), at the last edge the token table's two reads and the lines' "
        "lay %.1f us, the positions' writes %.1f, the step words %.1f (medians)%s%s\n",
        walk.steps - 1u, median(flag), flag.size(), flag_least.us, flag_least.chip, flag_most.us, flag_most.chip,
        median(store), store.size(), store_most.us, store_most.chip, median(reads), median(positions), median(words),
        kept_text, margin_text);
    return text;
}

// A walk on the host (tt-lab dsv41-load --test). Its arithmetic against the device's: the last step's pass k is the
// run the home chip's place arithmetic gives that step and run (dsv41_pf_step_run, dsv41_pf_run_count), and the runs
// kept are the launch's last two. A chain's token table as the owner's hook reads it: the header's words, an owner's
// half of a step at dsv41_pf_tokens_dram, a line's row's token and position, a step's index by its nonce; 4,336
// steps' table one of a launch's writes and 4,337's refused. A synthetic walk's tokens distinct over its steps. A
// record's last step's lines, a wrapped record's count kept, the lines by step, the stages by step and the first
// step the check of the units covers. The dealer's rule for a request open at its start of a step. And each refusal
// by name: no step,
// steps past the table, launch rows past a home chip's 16 bits, a loop's ends that are not a start's alone, a walk
// with a control, --hot, one slot or Engram's add, a chain chip whose plan leaves a router tile without a span's FFN
// holder, chain chips of unlike looping workers, a walk on a load not whole in its prompt. A walk's edge: its chain
// chips' mask, target and looping slots.
void dsv41_pf_walk_test() {
    constexpr uint32_t users = dsv41_pf_tops_users, nonce = 0x0C000010u, position = 95000u;
    const Dsv41Shape shape = dsv41_shape(users);
    const uint32_t block_rows = shape.block_rows, rows = uint32_t(dsv41_pf_prompt_tokens());
    const auto require = [](bool held, const char *what) {
        if (!held) {
            throw std::runtime_error(std::string("prefill walk: ") + what);
        }
    };
    const auto refuses = [&](const std::function<void()> &f, const char *by) {
        try {
            f();
        } catch (const std::runtime_error &refusal) {
            require(std::string(refusal.what()).find(by) != std::string::npos, by);
            return;
        }
        require(false, by);
    };
    for (const Dsv41PfLaunchSteps walk :
         {Dsv41PfLaunchSteps{1u, 1u, 1u}, Dsv41PfLaunchSteps{1u, 2u, 1u}, Dsv41PfLaunchSteps{1u, 21u, 1u},
          Dsv41PfLaunchSteps{2u, 1u, 1u}, Dsv41PfLaunchSteps{2u, 2u, 1u}, Dsv41PfLaunchSteps{6u, 2u, 1u},
          Dsv41PfLaunchSteps{8u, 2u, 1u}}) {
        uint32_t kept = 0;
        for (uint32_t k = 0; k < walk.passes; ++k) {
            const TtDsv41PfStepRun at = dsv41_pf_step_run(walk.passes, walk.run(k));
            require(at.step == walk.steps - 1u && at.run == k &&
                        dsv41_pf_run_count(walk.passes, walk.run(k)) == (walk.steps - 1u) * TT_DSV41_STEP_NONCES + k &&
                        walk.kept(k) == (walk.run(k) + TT_DSV41_PF_WALK_SLOTS >= walk.runs()),
                    "the last step's pass is the device's run of that step, kept where it is one of the last two");
            kept += walk.kept(k) ? 1u : 0u;
        }
        require(walk.looped() == (walk.steps > 1u) && walk.slots() == std::min(walk.runs(), TT_DSV41_PF_WALK_SLOTS) &&
                    kept == std::min(walk.passes, TT_DSV41_PF_WALK_SLOTS) &&
                    walk.last(position, rows) == position + (walk.steps - 1u) * rows,
                "a walk's runs, slots and last step's position");
    }
    // A group of two against the walk of two steps whose rows it runs: cohort c's layer k is the walk's step c's
    // pass k, at the walk's positions, in a run slot the cohort keeps, and the compared rows are the walk's last
    // step's.
    for (const uint32_t passes : {1u, 2u, 21u}) {
        const Dsv41PfLaunchSteps group{1u, passes, 2u}, steps{2u, passes, 1u};
        require(!group.looped() && group.walked() == steps.walked() && group.runs() == steps.runs() &&
                    group.last(position, rows) == steps.last(position, rows),
                "a group of two runs the rows of a walk of two steps");
        for (uint32_t i = 0; i < group.runs(); ++i) {
            const uint32_t cohort = i % 2u, k = i / 2u, run = group.cohort_run(cohort, k);
            const TtDsv41PfStepRun at = dsv41_pf_step_run(group.runs(), run),
                                   of = dsv41_pf_step_run(steps.passes, cohort * passes + k);
            const TtDsv41PfRunAt place{run, at.step, at.run, run * rows};
            require(at.step == 0u && dsv41_pf_group_layer(2u, at.run) == k && of.run == k &&
                        dsv41_pf_group_cohort(2u, at.run) == of.step &&
                        dsv41_pf_at_group_position(place, 2u, position, rows, run * rows + 5u) ==
                            position + of.step * rows + 5u &&
                        dsv41_pf_run_slot(dsv41_pf_group_slots(2u), run) == cohort &&
                        (cohort == 0u || group.run(k) == run),
                    "a group's run is its cohort's layer at the walk's step's positions, a slot a cohort");
        }
    }
    const Dsv41PfPassBench grouped{{0u}, {position},   0u, 2u, 0u,    std::nullopt, std::nullopt,
                                   "",   std::nullopt, 1u, 0u, false, std::nullopt, 2u};
    dsv41_pf_require_group({1u, 2u, 2u}, grouped, false, false, false);
    dsv41_pf_require_group({6u, 2u, 1u}, grouped, true, true, false);
    refuses([&] { dsv41_pf_require_group({1u, 2u, 3u}, grouped, false, false, false); }, "a group is a power of two");
    refuses([&] { dsv41_pf_require_group({1u, 2u, 0u}, grouped, false, false, false); }, "a group is a power of two");
    refuses([&] { dsv41_pf_require_group({1u, 2u, 8u}, grouped, false, false, false); }, "a group is a power of two");
    refuses([&] { dsv41_pf_require_group({1u, 2u, 4u}, grouped, false, false, false); }, "is dealt by pair");
    refuses([&] { dsv41_pf_require_group({2u, 2u, 2u}, grouped, false, false, false); }, "none is built over a group");
    refuses([&] { dsv41_pf_require_group({1u, 2u, 2u}, grouped, true, false, false); }, "none is built over a group");
    refuses([&] { dsv41_pf_require_group({1u, 2u, 2u}, grouped, false, true, false); }, "none is built over a group");
    refuses([&] { dsv41_pf_require_group({1u, 2u, 2u}, grouped, false, false, true); }, "none is built over a group");
    Dsv41PfPassBench crossed = grouped;
    crossed.control = dsv41_pf_cohort_control;
    dsv41_pf_require_group({1u, 2u, 2u}, crossed, false, false, false);
    Dsv41PfPassBench under = grouped;
    under.under = true;
    dsv41_pf_require_group({1u, 2u, 2u}, under, false, false, false);
    refuses([&] { dsv41_pf_require_group({1u, 2u, 1u}, under, false, false, false); }, "--under");
    under.unit_rows = 64u;
    refuses([&] { dsv41_pf_require_group({1u, 2u, 2u}, under, false, false, false); }, "--under");
    Dsv41PfPassBench paired = grouped;
    paired.pairs = true;
    dsv41_pf_require_group({1u, 2u, 2u}, paired, false, false, false);
    dsv41_pf_require_group({1u, 2u, 4u}, paired, false, false, false);
    refuses([&] { dsv41_pf_require_group({1u, 2u, 1u}, paired, false, false, false); }, "--pairs");
    paired.under = true;
    refuses([&] { dsv41_pf_require_group({1u, 2u, 4u}, paired, false, false, false); },
            "the order of a sitting is not built");
    refuses([&] { dsv41_pf_require_group({1u, 2u, 2u}, paired, false, false, false); }, "--pairs");
    paired.pairs = false;
    refuses([&] { dsv41_pf_require_group({1u, 2u, 4u}, paired, false, false, false); }, "is dealt by pair");
    // A group's schedule's first index layer is past its cohorts' layers: counted by layer, not once a pass.
    dsv41_pf_require_positions_slots(~uint64_t(0) << 4, 16u, 4u);
    dsv41_pf_require_positions_slots(~uint64_t(0) << 8, 32u, 4u);
    dsv41_pf_require_positions_slots(~uint64_t(0) << 8, 16u, 1u);
    refuses([&] { dsv41_pf_require_positions_slots(~uint64_t(0) << 4, 16u, 1u); }, "a debug slot a layer");
    refuses([&] { dsv41_pf_require_positions_slots(~uint64_t(0) << 4, 32u, 2u); }, "a debug slot a layer");
    refuses([&] { dsv41_pf_require_positions_slots(0u, TT_DSV41_SCHEDULE_LAYERS + 4u, 4u); }, "a debug slot a layer");
    Dsv41PfPassBench paced = grouped;
    paced.q_pace_ns = 700u;
    dsv41_pf_require_group({1u, 2u, 2u}, paced, false, false, false);
    paced.under = true;
    dsv41_pf_require_group({1u, 2u, 2u}, paced, false, false, false);
    Dsv41PfPassBench homed = under;
    homed.unit_rows = std::nullopt;
    homed.homes = {0u, 5u, 13u};
    dsv41_pf_require_group({1u, 2u, 2u}, homed, false, false, false);
    for (uint32_t at = 0; at < 5u; ++at) {
        Dsv41PfPassBench bent = grouped;
        bent.control = at == 0u ? 5u : 0u;
        bent.hot = at == 1u ? 640u : 0u;
        bent.dot_members = at == 2u ? 1u : 0u;
        bent.fronts = at == 3u;
        bent.last_rows = at == 4u ? std::optional<uint32_t>(64u) : std::nullopt;
        refuses([&] { dsv41_pf_require_group({1u, 2u, 2u}, bent, false, false, false); }, "none is built over a group");
    }

    // A chain's table of three steps, block row b of step s the token 1000 s + b, the chain the launch's second.
    constexpr uint32_t steps = 3u;
    std::vector<std::vector<uint32_t>> tokens(steps, std::vector<uint32_t>(block_rows));
    for (uint32_t i = 0; i < steps * block_rows; ++i) {
        tokens[i / block_rows][i % block_rows] = 1000u * (i / block_rows) + i % block_rows;
    }
    std::vector<uint32_t> prompt(position + block_rows + steps * rows);
    std::iota(prompt.begin(), prompt.end(), 7u);
    const std::vector<uint32_t> table = dsv41_pf_token_table(nonce, rows, position + block_rows, tokens, &prompt);
    TtDsv41PfTokenHeader header{};
    std::memcpy(&header, table.data(), sizeof(header));
    require(table.size() * 4u == sizeof(header) + steps * dsv41_pf_tokens_step_bytes(block_rows) &&
                header.nonce == nonce && header.steps == steps && header.step_rows == rows &&
                header.position == position + block_rows &&
                std::all_of(std::begin(header.zero), std::end(header.zero), [](uint32_t w) { return w == 0u; }),
            "a token table's header and length");
    const uint32_t owner_rows = dsv41_owner_column_rows(users);
    for (uint32_t i = 0; i < steps * block_rows; ++i) {
        const uint32_t s = i / block_rows, b = i % block_rows, o = b / owner_rows, r = b % owner_rows;
        const uint32_t at = (dsv41_pf_tokens_dram(block_rows, s, o) - TT_DSV41_PF_TOKENS_DRAM_ADDR) / 4u + r;
        const uint32_t index = dsv41_pf_step_index(header.nonce, tt_nonce_add(nonce, s * TT_DSV41_STEP_NONCES), steps);
        // The owner's hook's position of the row's line: the header's, the step's index times its rows, the owner's
        // first row and the line's first on.
        const uint32_t line = header.position + index * header.step_rows + o * owner_rows + r - r % shape.user_rows;
        require(table.at(at) == 1000u * s + b && index == s &&
                    line == position + s * rows + block_rows + b - b % shape.user_rows,
                "a line's row's token at its owner's half of its step, its position the walk's");
    }
    // The words before a step's first half are its block row 0's history, the nearest last; without a prompt zeros.
    const std::vector<uint32_t> bare = dsv41_pf_token_table(nonce, rows, position + block_rows, tokens, nullptr);
    for (uint32_t i = 0; i < steps * TT_DSV41_LINE_HISTORY; ++i) {
        const uint32_t s = i / TT_DSV41_LINE_HISTORY, k = i % TT_DSV41_LINE_HISTORY;
        const uint32_t at = (dsv41_pf_tokens_dram(block_rows, s, 0u) - TT_DSV41_PF_TOKENS_DRAM_ADDR) / 4u - 1u - k;
        require(table.at(at) == 7u + position + block_rows + s * rows - 1u - k && bare.at(at) == 0u,
                "a step's lead line's last words are the tokens before its block row 0");
    }
    refuses(
        [&] { (void)dsv41_pf_token_table(nonce, rows, position, {std::vector<uint32_t>(block_rows - 1u)}, nullptr); },
        "not its block's");
    const uint64_t step_bytes = dsv41_pf_tokens_step_bytes(block_rows), held = dsv41_pf_tokens_steps(block_rows);
    dsv41_pf_require_launch_write(0u, false, TT_DSV41_PF_TOKENS_DRAM_ADDR, sizeof(header) + held * step_bytes);
    refuses(
        [&] {
            dsv41_pf_require_launch_write(0u, false, TT_DSV41_PF_TOKENS_DRAM_ADDR,
                                          sizeof(header) + (held + 1u) * step_bytes);
        },
        "lies outside what a launch writes there");

    // A synthetic walk's tokens: a launch's own at step 0, none twice over eight steps, refused past the vocabulary.
    constexpr size_t global_rows = size_t(TT_EP32_CHIPS) * users;
    std::set<uint32_t> seen;
    for (uint32_t s = 0; s < 8u; ++s) {
        const std::vector<uint32_t> of = dsv41_pf_synthetic_tokens(global_rows, s);
        require(of.size() == global_rows && (s != 0u || of[5] == dsv41_bench_token(5u)), "a step's tokens by row");
        seen.insert(of.begin(), of.end());
    }
    require(seen.size() == 8u * global_rows, "a synthetic walk's tokens distinct over its steps");
    refuses([&] { (void)dsv41_pf_synthetic_tokens(global_rows, uint32_t(dsv41_dram_vocab / global_rows)); },
            "distinct over the steps");

    // Records of a walk of three steps of two layers: team 0 a unit and its END a layer, the other teams the END
    // alone; a record whose ring lost lines of its last step keeps its count.
    constexpr uint32_t layers = 2u;
    const auto record = [&](uint32_t units) {
        Dsv41PfTakenRead taken{0u, 0u, {}, {}};
        for (uint32_t i = 0; i < steps * layers; ++i) {
            for (uint32_t u = 0; u < units; ++u) {
                taken.lines.push_back(
                    {uint16_t(u + 1u), 0u, 8u, uint8_t(i % layers + 1u), TT_DSV41_LINE_NEXT, 0u, 0u, 0u, 0u, 0u});
            }
            taken.lines.push_back({0u, 0u, 0u, uint8_t(i % layers + 1u), TT_DSV41_LINE_LAST, 0u, 0u, 0u, 0u, 0u});
            taken.stamps.resize(taken.lines.size());
        }
        taken.count = uint32_t(taken.lines.size());
        return taken;
    };
    Dsv41PfStageRead read{0u, {}, {}, {}, {}, {}, {}, {}, {}, {}, 1u, {}};
    for (uint32_t t = 0; t < TT_DSV41_CHIP_EXPERTS; ++t) {
        read.taken.push_back(record(t == 0u ? 1u : 0u));
    }
    const Dsv41PfStageRead last = dsv41_pf_last_step(read, layers);
    const std::vector<uint32_t> by_step = dsv41_pf_step_lines({read}, layers, steps);
    require(dsv41_pf_last_step_first(read.taken[0].lines, layers) == (steps - 1u) * 2u * layers &&
                last.taken[0].lines.size() == 2u * layers && last.taken[0].count == 2u * layers &&
                last.taken[0].stamps.size() == 2u * layers && last.taken[1].lines.size() == layers &&
                last.taken[0].lines[0].layer == 1u && last.taken[0].lines.back().layer == layers &&
                by_step == std::vector<uint32_t>(steps, 2u * layers + (TT_DSV41_CHIP_EXPERTS - 1u) * layers) &&
                dsv41_pf_step_lines({read}, layers, steps + 1u).empty(),
            "a record's last step's lines and its lines by step");
    Dsv41PfStageRead wrapped = read;
    wrapped.taken[0].lines.erase(wrapped.taken[0].lines.begin(), wrapped.taken[0].lines.end() - 3);
    const Dsv41PfStageRead cut = dsv41_pf_last_step(wrapped, layers);
    require(cut.taken[0].lines.size() == 3u && cut.taken[0].count == read.taken[0].count &&
                dsv41_pf_step_lines({wrapped}, layers, steps).empty(),
            "a record that lost lines of its last step keeps its count");
    // The stages by step: each step's records hold its own lines and the check of the units covers every step; a
    // record whose ring has lost the walk's first line leaves it the steps after the first, and one that has lost
    // lines of the last step the last alone, which it refuses.
    const std::vector<std::vector<Dsv41PfStageRead>> by = dsv41_pf_stages_by_step({read}, layers, steps);
    bool own = by.size() == steps && dsv41_pf_first_covered(by) == 0u;
    for (uint32_t s = 0; own && s < steps; ++s) {
        const Dsv41PfTakenRead &team = by[s][0].taken[0];
        own = team.lines.size() == 2u * layers && team.count == 2u * layers && team.stamps.size() == 2u * layers &&
              team.lines[0].layer == 1u && team.lines.back().layer == layers &&
              by[s][0].taken[1].lines.size() == layers && dsv41_pf_step_whole(by[s]);
    }
    const Dsv41PfBusiest busiest =
        dsv41_pf_busiest(by[1], [](const Dsv41PfTakenRead &taken) { return taken.lines.size(); });
    require(own && busiest.lines == 2u * layers && busiest.chip == 0u && busiest.team == 0u,
            "a walk's stages by step, each step's lines its own, and a step's busiest team");
    Dsv41PfStageRead lost = read;
    lost.taken[0].lines.erase(lost.taken[0].lines.begin());
    const std::vector<std::vector<Dsv41PfStageRead>> after = dsv41_pf_stages_by_step({lost}, layers, steps);
    require(dsv41_pf_first_covered(after) == 1u && !dsv41_pf_step_whole(after[0]) &&
                after[1][0].taken[0].count == 2u * layers && after[2][0].taken[0].lines.size() == 2u * layers &&
                dsv41_pf_first_covered(dsv41_pf_stages_by_step({wrapped}, layers, steps)) == steps - 1u,
            "the check of the units covers the steps a record's ring holds whole, the last always");

    // A request open at a dealer's start of a step (dsv41_pf_open_of_step, the dealer's own rule; its start has no
    // other host model): kept when its sequence is its done word's next and its deal a layer the step deals, the
    // first FFN layer to the last; one of the step before, of the next step, of another launch, of the start's layer
    // or of a sequence two on is the dealer's stop.
    constexpr uint32_t done = nonce + 7u, next = done + 1u, at = nonce + TT_DSV41_STEP_NONCES, deals = 21u;
    const uint32_t ffn = dsv41_first_ffn(TT_DSV41_STEP_START);
    require(ffn >= 1u && dsv41_pf_open_of_step(next, done, at + ffn, at, ffn, deals) &&
                dsv41_pf_open_of_step(next, done, at + deals - 1u, at, ffn, deals) &&
                !dsv41_pf_open_of_step(next, done, at + deals, at, ffn, deals) &&
                !dsv41_pf_open_of_step(next, done, at + ffn - 1u, at, ffn, deals) &&
                !dsv41_pf_open_of_step(next, done, nonce + ffn, at, ffn, deals) &&
                !dsv41_pf_open_of_step(next, done, dsv41_next_step(at) + ffn, at, ffn, deals) &&
                !dsv41_pf_open_of_step(next, done, (at + ffn) ^ 0x10000000u, at, ffn, deals) &&
                !dsv41_pf_open_of_step(next + 1u, done, at + ffn, at, ffn, deals) &&
                !dsv41_pf_open_of_step(done, done, at + ffn, at, ffn, deals),
            "a request open at a dealer's start of a step is kept when it is that step's and its done word's next");

    // A stopped walk's home names the row its dealer waits for by its step: the second step's second run's sixth
    // row's gate is its slot's layer of that step, and a dealer that has seen every row waits for none.
    Dsv41PfHomeRun gated{};
    gated.rows = rows;
    gated.last_rows = rows;
    gated.runs = 2u;
    gated.steps = 2u;
    gated.gates = dsv41_pf_gates(nonce + 1u, gated.runs, gated.group);
    const Dsv41PfQLacking sixth = dsv41_pf_q_row_at(gated, 3u * rows + 5u);
    const std::string sixth_words = dsv41_pf_q_lacking_words(sixth, gated);
    gated.steps = 1u;
    const std::string one_step = dsv41_pf_q_lacking_words(dsv41_pf_q_row_at(gated, rows), gated),
                      whole = dsv41_pf_q_lacking_words(dsv41_pf_q_row_at(gated, 2u * rows), gated);
    // A part step: the gate goes from a run's last row that is one to the next run's first, and counts those rows.
    gated.last_rows = 64u;
    const std::string part = dsv41_pf_q_lacking_words(dsv41_pf_q_row_at(gated, rows), gated),
                      part_whole = dsv41_pf_q_lacking_words(dsv41_pf_q_row_at(gated, 2u * rows), gated);
    const auto says = [](const std::string &words, const std::string &what) {
        return words.find(what) != std::string::npos;
    };
    require(sixth.rows == 4u * rows && sixth.step == 1u && sixth.run == 1u && sixth.slot == 1u &&
                sixth.layer == dsv41_next_step(nonce) + 2u &&
                says(sixth_words, " of the launch's " + std::to_string(4u * rows) + " rows (2 steps of " +
                                      std::to_string(2u * rows) + ") flagged in order") &&
                says(sixth_words, "waits for step 1's run 1's row 5's (the step's layer 2, its gate's") &&
                says(one_step, " of the launch's " + std::to_string(2u * rows) + " rows flagged in order and waits " +
                                   "for run 1's row 0's (the launch's layer 2, its gate's") &&
                says(whole, "rows flagged in order and waits for none") &&
                says(part, "the q pieces of 64 of the launch's 128 rows (a part step: its last step's runs hold 64 "
                           "rows each) flagged in order and waits for run 1's row 0's") &&
                says(part_whole, "the q pieces of 128 of the launch's 128 rows") &&
                says(part_whole, "waits for none") && dsv41_pf_rows_below(gated, 63u) == 63u &&
                dsv41_pf_rows_below(gated, 64u) == 64u && dsv41_pf_rows_below(gated, rows + 5u) == 69u,
            "a stopped launch's home names the row its dealer waits for, a walk's by its step, a part step's rows "
            "counted");

    // A dealer's tile: a q gate's flag lines above a gated run's keys, and no holder's tail or leaf's keys under
    // them.
    dsv41_pf_require_dealer_tile({true, dsv41_pf_jobs(position + 1u, TT_DSV41_PF_Q_ROWS), false});
    dsv41_pf_require_dealer_tile({false, TT_DSV41_PF_MAX_JOBS, true});
    refuses([&] { dsv41_pf_require_dealer_tile({true, 0u, true}); }, "(a holder asked)");
    refuses([&] { dsv41_pf_require_dealer_tile({true, TT_DSV41_PF_MAX_JOBS, false}); }, " jobs asked)");

    // The refusals.
    dsv41_pf_require_walk({1u, 2u, 1u}, position, rows);
    dsv41_pf_require_walk({uint32_t(held), 1u, 1u}, position, 8u);
    dsv41_pf_require_walk({40u, 2u, 1u}, position, rows);
    dsv41_pf_require_walk({8u, 2u, 1u}, TT_DSV41_ROPE_POSITIONS - 8u * rows, rows);
    refuses([&] { dsv41_pf_require_walk({0u, 2u, 1u}, position, rows); }, "a launch of 0 steps");
    refuses([&] { dsv41_pf_require_walk({uint32_t(held) + 1u, 1u, 1u}, position, 8u); },
            "token table holds 1 to 4336 steps");
    refuses([&] { dsv41_pf_require_walk({41u, 2u, 1u}, position, rows); }, "62976 launch rows");
    refuses([&] { dsv41_pf_require_walk({8u, 2u, 1u}, TT_DSV41_ROPE_POSITIONS - 8u * rows + 1u, rows); },
            "pass the RoPE tables'");
    // A two-home walk's chains' positions by step: a home's stream from its own position, a chain's block row b at
    // the position the hook lays its line by (the table's header's, the step's index times its rows, the row on).
    for (const auto &[from, first_row] :
         {std::pair{position, 0u}, std::pair{position, 2u * block_rows}, std::pair{position + 4096u, block_rows}}) {
        for (uint32_t s = 0; s < steps; ++s) {
            const std::vector<uint32_t> laid = dsv41_pf_step_positions(from, rows, first_row, s);
            bool hooks = laid.size() == block_rows / shape.user_rows;
            for (uint32_t u = 0; hooks && u < laid.size(); ++u) {
                hooks = laid[u] == from + first_row + s * rows + u * shape.user_rows;
            }
            require(hooks, "a chain's positions at a walk's step are its hook's lines'");
        }
    }
    dsv41_pf_require_loop_ends(TT_DSV41_STEP_LOOP | TT_DSV41_STEP_START);
    refuses([] { dsv41_pf_require_loop_ends(TT_DSV41_STEP_START); }, "a start and its passes alone");
    refuses([] { dsv41_pf_require_loop_ends(TT_DSV41_STEP_LOOP); }, "a start and its passes alone");
    dsv41_pf_require_loop_ends(TT_DSV41_STEP_LOOP | TT_DSV41_STEP_START | TT_DSV41_STEP_ENGRAM);
    refuses([] { dsv41_pf_require_loop_ends(TT_DSV41_STEP_START | TT_DSV41_STEP_ENGRAM); },
            "a start and its passes alone");
    refuses([] { dsv41_pf_require_loop_ends(TT_DSV41_STEP_LOOP | TT_DSV41_STEP_START | TT_DSV41_STEP_HEAD); },
            "a start and its passes alone");
    dsv41_pf_require_walk_plain({1u, 2u, 1u}, 5u, 640u, true, true);
    dsv41_pf_require_walk_plain({2u, 2u, 1u}, 0u, 0u, false, false);
    dsv41_pf_require_walk_plain({2u, 2u, 1u}, 41u, 0u, false, false);
    dsv41_pf_require_walk_plain({2u, 2u, 1u}, 43u, 0u, false, false);
    dsv41_pf_require_walk_plain({2u, 2u, 1u}, 58u, 0u, false, false);
    dsv41_pf_require_walk_plain({2u, 2u, 1u}, 59u, 0u, false, false);
    refuses([] { dsv41_pf_require_walk_plain({2u, 2u, 1u}, 5u, 0u, false, false); }, "takes no control");
    refuses([] { dsv41_pf_require_walk_plain({2u, 2u, 1u}, 0u, 640u, false, false); }, "takes no control");
    refuses([] { dsv41_pf_require_walk_plain({2u, 2u, 1u}, 0u, 0u, true, false); }, "takes no control");
    refuses([] { dsv41_pf_require_walk_plain({2u, 2u, 1u}, 0u, 0u, false, true); }, "takes no control");
    std::vector<Dsv41SharedRole> holders;
    for (uint32_t i = 0; i < dsv41_shared_role_jobs(TT_DSV41_SHARED_HOLDER, shape); ++i) {
        holders.push_back({i % 7u, 0u, TT_DSV41_SHARED_HOLDER, i});
        holders.push_back({i % 5u, 1u, TT_DSV41_SHARED_ATTN_HOLDER, i});
    }
    dsv41_pf_require_holders(3u, holders, shape);
    holders.erase(holders.begin() + 2 * (TT_DSV41_BLOCK_CHIPS + 2));
    refuses([&] { dsv41_pf_require_holders(3u, holders, shape); }, "span 1's FFN holder of router tile 2");
    refuses([&] { dsv41_pf_require_holders(3u, {}, shape); }, "span 0's FFN holder of router tile 0");
    // A walk's edge: chain chips 8 and 31 of 32, three workers each; a chip of two refused.
    const auto edge_tiles = [](size_t chip) { return std::vector<uint32_t>{7u, dsv41_no_tile, 9u, uint32_t(chip)}; };
    const Dsv41PfEdge edge = dsv41_pf_edge(TT_EP32_CHIPS, {8u, 31u}, edge_tiles);
    require(edge.mask == (1u << 8 | 1u << 31) && edge.target == 3u && edge.loops(8u, 0u) && !edge.loops(31u, 1u) &&
                edge.tiles[0].empty(),
            "a walk's edge's chips, target and looping slots");
    refuses(
        [&] {
            (void)dsv41_pf_edge(TT_EP32_CHIPS, {8u, 9u}, [&](size_t chip) {
                return chip == 9u ? std::vector<uint32_t>{7u, dsv41_no_tile} : edge_tiles(chip);
            });
        },
        "one target a chip");
    const auto on_load = [&](uint32_t from, uint32_t walked, size_t ids) {
        Dsv41PfPassBench bench{{0u}, {from}, 0u, 2u, 0u, std::nullopt, std::nullopt, "", Dsv41PfOnLoad{}, walked};
        bench.load->tokens.assign(ids, 7u);
        dsv41_pf_require_on_load(bench);
    };
    on_load(0u, 1u, 511u);
    on_load(0u, 2u, 2u * rows);
    on_load(rows, 5u, 6u * rows);
    on_load(0u, 2u, rows + 2u);
    refuses([&] { on_load(0u, 2u, rows + 1u); }, "the last holding a row of it");
    refuses([&] { on_load(rows, 6u, 6u * rows); }, "the last holding a row of it");
    refuses([&] { on_load(1u, 2u, 6u * rows); }, "the last holding a row of it");
    refuses([&] { on_load(0u, 1u, 1u); }, "a prompt of two ids or more");
    std::printf("prefill walk: the last step's runs are the device's and the last two kept; a chain's token table "
                "reads back by owner, line and row with its positions, %llu steps' one of a launch's writes and one "
                "more refused; a synthetic walk's tokens are distinct over its steps; a record gives its last step's "
                "lines; a walk's edge is its chain chips' with one target; and a walk of no step, past the table, past "
                "a home chip's launch rows, of other ends, with a control, of unlike chain chips or past its prompt is "
                "refused by name\n",
                static_cast<unsigned long long>(held));
}

// The synthetic pass bench's own of a launch's home (Dsv41PfLaunchHome): its members held, its rows' o pieces where
// they land on its chains, the proxies' passes of its stream's compared step (a walk's last) with each one's ring
// below the launch's first run and after its last, and of a walk the step before the last's passes, its faces'
// tiles, its rows' slots in its DRAM and its rows' us a row by launch.
// A row's selection past the select-all rule as the proxy makes it and the launch's scan writes it in the home chip's
// selections' range: its step of the launch, the selecting set of its index layer (dsv41_pf_selection_set) and its
// row of the step.
struct Dsv41PfRowSelection {
    uint32_t step, set, row;
    std::vector<uint32_t> positions;
};
struct Dsv41PfBenchHome {
    std::vector<TensixWorker> at;
    std::vector<Dsv41PfOPiece> pieces;
    std::vector<Dsv41PfPassExpected> expected, before = {};
    // A walk's steps before its last, [step][pass]: the pass's rows' picks (Dsv41PfPassExpected picked).
    std::vector<std::vector<std::vector<uint16_t>>> walked_picks = {};
    std::vector<std::vector<uint8_t>> rings, rings_after;
    std::vector<uint32_t> face_tiles;
    uint32_t q_dram;
    std::vector<double> row_us;
    // Its stream's last step's rows (dsv41_pf_last_rows): the compared step's rows that are rows.
    uint32_t last_rows = 0u;
    // The proxy's selections of its launch's rows past the select-all rule (dsv41_pf_stand_in_selects), which the
    // launch's scan writes, and the scan's operands, [selecting set][quad of the stream] (dsv41_pf_scan_users_add).
    std::vector<Dsv41PfRowSelection> selections = {};
    std::vector<std::vector<Dsv41ScanUser>> scan_users = {};
    // Its launch's steps' rows for --streams-out (dsv41_pf_streams_add).
    Dsv41PfStreamsOut streams_out = {};
};

// A step's rows' selections by its proxy's passes `expected`: each index layer's rows' past the select-all rule, the
// launch's first selecting layer `first` (dsv41_pf_select_layer).
static void dsv41_pf_row_selections(std::vector<Dsv41PfRowSelection> &rows, uint32_t step,
                                    const std::vector<Dsv41PfPassExpected> &expected, uint32_t first) {
    for (uint32_t pass = 0; pass < expected.size(); ++pass) {
        const std::vector<uint8_t> &stand_in = expected[pass].stand_in;
        for (uint32_t r = 0; dsv41_bench_indexed(pass) && r < stand_in.size(); ++r) {
            if (stand_in[r]) {
                rows.push_back({step,
                                dsv41_pf_selection_set(uint32_t(dsv41_index_layers), uint32_t(dsv41_index_layers >> 32),
                                                       first, pass),
                                r, expected[pass].selected[r]});
            }
        }
    }
}

// The scan's operands of the quad of a step's rows from `first` at an index layer, as a scanner takes them
// (dsv41_scan_user_placed, as the row march places one row's) and the launch's chains' index pieces leave them in the
// quad's slot: each row's index q groups and weights of the proxy's pass `e`, a row past the step's zero.
static Dsv41ScanUser dsv41_pf_quad_user(const Dsv41PfPassExpected &e, uint32_t first) {
    constexpr uint32_t tiles = TT_DSV41_SHARED_TILES, place_q = TT_DSV41_INDEX_Q_JOBS * tiles * 9u;
    static const uint8_t none[TT_MVMUL_TILE_DIM / 2u] = {};
    const size_t row_q = e.index_q.size() / e.stand_in.size();
    const auto scans = [&](uint32_t r) { return !e.index_q.empty() && first + r < e.stand_in.size(); };
    return dsv41_scan_user_placed(
        TT_DSV41_PF_JOB_ROWS,
        [&](uint32_t p, uint32_t c, uint32_t r, uint32_t t) {
            if (!scans(r)) {
                return std::pair<uint8_t, const uint8_t *>{uint8_t(0), none};
            }
            const uint8_t *group = e.index_q.data() + (first + r) * row_q + p * place_q + (c * tiles + t) * 9u;
            return std::pair<uint8_t, const uint8_t *>{group[0], group + 1u};
        },
        [&](uint32_t h, uint32_t r) {
            return scans(r) ? std::bit_cast<float>(e.index_w[size_t(first + r) * TT_DSV41_INDEX_HEADS + h]) : 0.0f;
        });
}

// A launch's scans' operands, [selecting set][quad of the launch], with a step's from position `from` of a launch
// from `launch` whose first selecting layer is `select_layer`: of each index layer of the proxy's passes `expected`
// that reads a selecting set, the quads of the step's first `are` rows (those that are rows), a step's rows in the
// stream's order. `listed`: a maker's passes, which hold no proxy's operand: its quads by their count alone, each
// with no byte.
static void dsv41_pf_scan_users_add(std::vector<std::vector<Dsv41ScanUser>> &users, uint32_t select_layer,
                                    uint32_t launch, uint32_t from, uint32_t are,
                                    const std::vector<Dsv41PfPassExpected> &expected, bool listed) {
    constexpr uint32_t kept = TT_DSV41_PF_JOB_ROWS;
    for (uint32_t pass = 0; pass < expected.size(); ++pass) {
        const uint32_t set = dsv41_pf_selection_set(uint32_t(dsv41_index_layers), uint32_t(dsv41_index_layers >> 32),
                                                    select_layer, pass);
        if (!dsv41_bench_indexed(pass) || set >= TT_DSV41_PF_SELECTION_SLOTS) {
            continue;
        }
        users.resize(std::max<size_t>(users.size(), set + 1u));
        if (from % kept || from < launch || users[set].size() != (from - launch) / kept ||
            dsv41_pf_chain_position(from, are - 1u) != from + are - 1u) {
            throw std::runtime_error("prefill pass: a launch's scan takes whole quads of a stream's steps in order "
                                     "from the launch's first position, a step's rows in the stream's order");
        }
        for (uint32_t first = 0; first < are; first += kept) {
            users[set].push_back(listed ? Dsv41ScanUser{} : dsv41_pf_quad_user(expected[pass], first));
        }
    }
}

// Throws unless the rows' selections `rows` are ones home chip `chip`'s selections' range holds for a launch of
// `steps` steps (dsv41_pf_selection_held, dsv41_pf_selection_dram: the words the launch's scan writes there),
// past the launch's tasks and the
// slots that end at `slots_end`, each a launch's write. `entries`: the positions a selection holds, the proxy's
// TT_DSV41_PF_ROW_KEYS, or none of a maker's launch, which has no proxy's.
static void dsv41_pf_require_selections(size_t chip, const std::vector<Dsv41PfRowSelection> &rows, uint64_t slots_end,
                                        uint32_t entries, uint32_t steps) {
    if (rows.empty()) {
        return;
    }
    if (slots_end > TT_DSV41_PF_SELECTIONS_DRAM_ADDR ||
        TT_DSV41_PF_SELECTIONS_DRAM_END > dsv41_dram_region(dsv41_dram_region_rows).end) {
        throw std::runtime_error("prefill pass: the launch's rows' slots end at " + std::to_string(slots_end) +
                                 " of the home chip's DRAM, in the selections' range");
    }
    for (const Dsv41PfRowSelection &s : rows) {
        if (!dsv41_pf_selection_held(steps, s.step, s.set) || s.positions.size() != entries) {
            throw std::runtime_error("prefill pass: a row's selection of step " + std::to_string(s.step) +
                                     ", selecting set " + std::to_string(s.set) + " and " +
                                     std::to_string(s.positions.size()) +
                                     " entries is none the selections' range holds");
        }
        dsv41_pf_require_launch_write(chip, true, dsv41_pf_selection_dram(s.step, s.set, s.row), TT_DSV41_PF_TOP_BYTES);
    }
}

// The rows' selections `rows` host-laid in home chip `home`'s selections' range, where its members read them
// (dsv41_pf_selection_dram), of a launch from a laid state (--state-in) without --scan device: a bench input, the
// proxy's own select (dsv41_pf_stand_in_selects), the form the launch's own scans are held against.
static void dsv41_pf_lay_selections(TtSimApi &api, size_t home, const std::vector<Dsv41PfRowSelection> &rows) {
    for (const Dsv41PfRowSelection &s : rows) {
        write_tile_bytes(api, home, dram_endpoint(dsv41_pf_task_channel(s.row), 0u).coord,
                         dsv41_pf_selection_dram(s.step, s.set, s.row), s.positions.data(), TT_DSV41_PF_TOP_BYTES);
    }
}

// The rows' selections of `rows` that the scan `plan` makes: those of its selecting sets, a set numbered among the
// plan's.
static std::vector<Dsv41PfRowSelection> dsv41_pf_scanned(const Dsv41PfScanPlan &plan,
                                                         const std::vector<Dsv41PfRowSelection> &rows) {
    std::vector<Dsv41PfRowSelection> scanned;
    for (const Dsv41PfRowSelection &s : rows) {
        if (s.set >= plan.set_first && s.set - plan.set_first < plan.sets) {
            scanned.push_back({s.step, s.set - plan.set_first, s.row, s.positions});
        }
    }
    return scanned;
}

// A launch's scans' words of its dealer's gate (TtDsv41PfDealJob top_sets, top_pieces, top_rounds): its selecting
// sets from its first selecting layer through its last scan's, the most top pieces a set of any scanning chip (every
// chip's set_pieces: a set's flag lines go by them) and a step's rounds a set, every chip's alike.
struct Dsv41PfScanSets {
    uint32_t sets, pieces, rounds;
};
static Dsv41PfScanSets dsv41_pf_scan_sets(const std::vector<Dsv41PfScanPlan> &plans) {
    Dsv41PfScanSets of{0u, 0u, 0u};
    for (const Dsv41PfScanPlan &plan : plans) {
        if (of.rounds != 0u && of.rounds != plan.step_rounds) {
            throw std::runtime_error("prefill pass: the launch's scanning chips' steps are " +
                                     std::to_string(of.rounds) + " and " + std::to_string(plan.step_rounds) +
                                     " rounds a set: the dealer counts a set's rounds' nonces by one count");
        }
        of = {std::max(of.sets, plan.set_first + plan.sets), std::max(of.pieces, uint32_t(plan.pieces.size())),
              plan.step_rounds};
    }
    return of;
}

// The scan of `plans` that makes the launch's selecting set `set`; none where no chip scans for it.
static const Dsv41PfScanPlan *dsv41_pf_scan_of(const std::vector<Dsv41PfScanPlan> &plans, uint32_t set) {
    for (const Dsv41PfScanPlan &plan : plans) {
        if (set >= plan.set_first && set - plan.set_first < plan.sets) {
            return &plan;
        }
    }
    return nullptr;
}

// A chain line's `scan` word of a launch whose scans are `plans` (dsv41_pf_line_scan): each plan's chip at its
// source's byte, TT_EP32_CHIPS at a source no chip scans. The 64-row image's word is one chip's, and its launch has
// no scan.
static uint32_t dsv41_pf_scan_word(const std::vector<Dsv41PfScanPlan> &plans) {
    if (dsv41_prefill_image().lay != dsv41_built_lay) {
        return TT_EP32_CHIPS;
    }
    uint32_t word = 0;
    for (uint32_t source = 0; source < TT_DSV41_PF_SOURCE_LAYS; ++source) {
        const auto plan = std::find_if(plans.begin(), plans.end(),
                                       [&](const Dsv41PfScanPlan &p) { return dsv41_bench_source(p.layer) == source; });
        word |= (plan == plans.end() ? TT_EP32_CHIPS : uint32_t(plan->chip)) << 8u * source;
    }
    return word;
}

// The cut of a launch's scanning chips' shards for a launch from `position` (dsv41_pfs_key_blocks): one for every
// chip, the ratio-1 stream's, the longest, since the dealer counts a set's rounds on every chip by one count. Throws
// past the scanners' reach, before anything is laid.
static uint32_t dsv41_pf_scan_key_blocks(uint32_t position) {
    const uint32_t groups = dsv41_pfs_stream_groups(position), key_blocks = dsv41_pfs_key_blocks(groups);
    if (key_blocks == 0u) {
        throw std::runtime_error("prefill pass: a launch from position " + std::to_string(position) + ": a stream of " +
                                 std::to_string(groups) + " whole groups a shard is past its " +
                                 std::to_string(TT_DSV41_PFS_SHARD_SCANNERS) + " scanners' key blocks of " +
                                 std::to_string(TT_DSV41_PFS_MAX_READS) + " reads");
    }
    return key_blocks;
}

// The launch's scans of home chip `home`'s stream `b`, a scanning chip a source `lays` whose
// rows pass the select-all rule: the leaf's scanners and holder planned on a chip of the home's block (the candidate
// layer's source's at the place after the home's, an earlier source's at the places after that one), for the
// launch's `rows` rows from `position` in steps of `step_rows`, the tops to the home, the keys the launch's own (its
// chains' source layer's jobs', which the chip's landers hand its holder; the proxy's last step's stream's are what
// the launch must leave in the chip's index K, those below `position` the laid state `state`'s, or with none the
// proxy's walk's, host-laid there), and each
// selecting set's quads' index q and weights the launch's own too (its chains' index pieces, which the chip's
// landers write into the quads' slots; the proxy's are what the launch must leave there). The sets count from the
// launch's first selecting layer `select_layer`. `unsent`: the dealer's gate's control, the candidate's source's
// chip's. `left`: the keys below `position` lie on the chips as the launch before left them (Dsv41PfScanGiven left).
static std::vector<Dsv41PfScanPlan>
dsv41_pf_plan_scans(TtSimApi &api, const Dsv41Step &step, const EthPorts &ports, size_t home, const Dsv41PfBenchHome &b,
                    const std::vector<Dsv41PfSourceLay> &lays, const Dsv41UserState *state, uint32_t position,
                    uint32_t rows, uint32_t step_rows, uint32_t select_layer, bool unsent, bool left) {
    const uint32_t place = step.places[home] % TT_DSV41_BLOCK_CHIPS, passes = uint32_t(b.expected.size()),
                   key_blocks = dsv41_pf_scan_key_blocks(position);
    const Dsv41PfTops tops{step, ports, place};
    // A source's scanning chip.
    const auto chip_of = [&](const Dsv41PfSourceLay &lay) {
        const uint32_t at = lay.ratio == 1u ? 1u : 2u + lay.source;
        return size_t(step.block_chips[step.places[home] - place + (place + at) % TT_DSV41_BLOCK_CHIPS]);
    };
    std::set<size_t> scanning;
    for (const Dsv41PfSourceLay &lay : lays) {
        if (!scanning.insert(chip_of(lay)).second) {
            throw std::runtime_error("prefill pass: two of the launch's sources scan on chip " +
                                     std::to_string(chip_of(lay)) + ": a scanning chip is one source's");
        }
    }
    // A source whose rows take a selection: its first selecting set, its sets' operands and, for a maker's, the
    // launch's own keys' zero.
    struct Fed {
        const Dsv41PfSourceLay &lay;
        uint32_t set_first;
        std::vector<std::vector<Dsv41ScanUser>> users;
        std::vector<uint8_t> unmade;
    };
    std::vector<Fed> fed;
    for (const Dsv41PfSourceLay &lay : lays) {
        // The source's layer's proxy's pass holds its index q, and a maker's stands in its place.
        const Dsv41PfPassExpected &keyed = b.expected.at(lay.run);
        if (std::count(keyed.stand_in.begin(), keyed.stand_in.end(), uint8_t(1)) == 0) {
            continue;
        }
        const uint32_t set_first = dsv41_pf_selection_set(uint32_t(dsv41_index_layers),
                                                          uint32_t(dsv41_index_layers >> 32), select_layer, lay.run);
        uint32_t sets = 0;
        for (uint32_t pass = lay.run; pass < passes; ++pass) {
            sets += dsv41_bench_indexed(pass) && dsv41_bench_source(pass) == lay.source ? 1u : 0u;
        }
        if (set_first + sets > b.scan_users.size()) {
            throw std::runtime_error("prefill pass: the launch's scan of the source at pass " +
                                     std::to_string(lay.run) + " has no operands of its " + std::to_string(sets) +
                                     " selecting sets from set " + std::to_string(set_first));
        }
        // The launch's own keys are the proxy's, a maker's zero in their place (dsv41_pf_pass_listed holds none).
        const size_t below = size_t(position) / lay.ratio * dsv41_state_key_bytes,
                     own = size_t(position + rows) / lay.ratio * dsv41_state_key_bytes - below;
        fed.push_back({lay,
                       set_first,
                       {b.scan_users.begin() + set_first, b.scan_users.begin() + set_first + sets},
                       std::vector<uint8_t>(keyed.made.stream_keys.empty() ? own : 0u)});
    }
    // A fed source's scan on its chip at `held` quads a q block a round, planned and its jobs laid in `plan`
    // (dsv41_prefill_scan_bench).
    const auto scan = [&](const Fed &f, uint32_t held, Dsv41PfScanPlan &plan) {
        // The stream's keys: a laid state's below the launch, else the proxy's walk's.
        const std::span<const uint8_t> walked(b.expected.at(f.lay.run).made.stream_keys);
        const size_t below = size_t(position) / f.lay.ratio * dsv41_state_key_bytes;
        const Dsv41PfScanGiven given{f.users,
                                     state ? std::span<const uint8_t>(state->keys.at(size_t(&f.lay - lays.data())))
                                           : walked.first(walked.empty() ? 0u : below),
                                     walked.empty() ? std::span<const uint8_t>(f.unmade) : walked.subspan(below),
                                     step_rows,
                                     unsent && f.lay.ratio == 1u,
                                     left,
                                     plan};
        (void)dsv41_prefill_scan_bench(api, chip_of(f.lay),
                                       Dsv41PfScanLeaf{rows, position, f.lay.ratio,
                                                       TT_DSV41_PFS_SHARD_SCANNERS / key_blocks * held, 0u, 1u, 0u, 0u,
                                                       0.0, nullptr, 0u, &tops, &given, key_blocks});
    };
    // A round's quads a q block, one count for every scanning chip (the dealer counts a set's rounds on every chip
    // by one count): the most every stream's collects hold (dsv41_pfs_round_segments) and every chip's scanners' L1
    // does, which a scan's own plan tells (Dsv41PfScanRoom). At these contexts a scan's time is its rounds' own, not
    // their keys'. The longest stream's is planned first: it is the one that does not fit.
    uint32_t segments = TT_DSV41_PFS_SEGMENTS;
    std::vector<size_t> order(fed.size());
    std::iota(order.begin(), order.end(), size_t(0));
    std::stable_sort(order.begin(), order.end(),
                     [&](size_t x, size_t y) { return fed[x].lay.ratio < fed[y].lay.ratio; });
    for (const Fed &f : fed) {
        segments =
            std::min(segments, dsv41_pfs_round_segments(dsv41_pfs_stream_groups(position / f.lay.ratio), key_blocks));
    }
    // The first position a round of s + 2 quads a q block was found not to fit from, [s]: a later launch from there on
    // begins under it. It saves the plan of a round that does not fit, and decides nothing.
    static std::array<uint32_t, TT_DSV41_PFS_SEGMENTS - 1u> past = [] {
        std::array<uint32_t, TT_DSV41_PFS_SEGMENTS - 1u> none;
        none.fill(UINT32_MAX);
        return none;
    }();
    while (segments > 1u && position >= past[segments - 2u]) {
        --segments;
    }
    std::vector<Dsv41PfScanPlan> laid(fed.size());
    const auto planned = [&](uint32_t held) {
        try {
            // A source's plan is its own chip's alone, its tiles' tables among it: the sources' are made side by
            // side, and of those that do not fit the first in the order is the one told.
            dsv41_on_standing(order.size(), [&](size_t at) {
                laid[order[at]] = {};
                scan(fed[order[at]], held, laid[order[at]]);
            });
        } catch (const Dsv41PfScanRoom &) {
            if (held == 1u) {
                throw;
            }
            return false;
        }
        return true;
    };
    while (!planned(segments)) {
        past[segments - 2u] = std::min(past[segments - 2u], position);
        --segments;
    }
    std::vector<Dsv41PfScanPlan> plans;
    size_t scanned = 0;
    for (const Fed &f : fed) {
        const Dsv41PfSourceLay &lay = f.lay;
        const std::vector<std::vector<Dsv41ScanUser>> &users = f.users;
        const uint32_t set_first = f.set_first, sets = uint32_t(users.size());
        const size_t chip = chip_of(lay);
        Dsv41PfScanPlan &plan = laid[size_t(&f - fed.data())];
        plan.layer = lay.run;
        plan.set_first = set_first;
        if (plan.slots.size() != users.size() * users.front().size()) {
            throw std::runtime_error("prefill pass: the launch's scan's plan holds " +
                                     std::to_string(plan.slots.size()) + " quads' slots, not its " +
                                     std::to_string(users.size()) + " sets' " + std::to_string(users.front().size()) +
                                     " quads'");
        }
        const size_t mine = dsv41_pf_scanned(plan, b.selections).size();
        scanned += mine;
        std::printf("prefill pass: %zu rows' sets past the select-all rule take their %u selections from the launch's "
                    "own scan and select on chip %zu, of the source at pass %u (ratio %u; selecting sets %u to %u "
                    "of the launch's), whose tops its landers write in home chip %zu's selections' range; of the "
                    "stream's %zu index keys the %u below the launch are a laid state's, host-laid in chip %zu's "
                    "index K, and the others the launch's own, each job's from its chain's piece to the chip's "
                    "holder, and a round waits for those its rows see; the scanners' index q and weights (%zu quads "
                    "a set) are the launch's own too, each chain's index pieces written by chip %zu's landers into "
                    "the quads' slots, and a round waits for its quads' halves' pieces: the host lays none of the "
                    "scan's operands but a laid state's keys\n",
                    mine, TT_DSV41_PF_ROW_KEYS, chip, lay.run, lay.ratio, set_first, set_first + sets - 1u, home,
                    size_t(position + rows) / lay.ratio, position / lay.ratio, chip, users.front().size(), chip);
        plans.push_back(std::move(plan));
    }
    if (plans.empty() || scanned != b.selections.size()) {
        throw std::runtime_error("prefill pass: the launch's scans make " + std::to_string(scanned) + " of its " +
                                 std::to_string(b.selections.size()) +
                                 " rows' sets' selections past the select-all rule");
    }
    return plans;
}

// Before a launch with scans: home chip `home`'s dealer's top flag lines (the sets' by parity, dsv41_pf_top_lines),
// zero.
static void dsv41_pf_clear_tops(TtSimApi &api, const Dsv41Step &step, size_t home, const Dsv41PfScanSets &of) {
    const std::vector<uint8_t> lines(std::min<size_t>(of.sets, 2u) * of.pieces * 16u, 0u);
    write_tile_bytes(api, home, step.chips[home].owners[TT_DSV41_DEALER], TT_DSV41_PF_DEAL_TOPS_ADDR, lines.data(),
                     lines.size());
}

// And home chip `home`'s selections' range's slots of the rows the scans select for, zero: what the launch's compare
// finds there the launch wrote. DRAM alone, through no tile's window.
static void dsv41_pf_clear_selections(TtSimApi &api, size_t home, const std::vector<Dsv41PfRowSelection> &rows) {
    const std::vector<uint8_t> slot(TT_DSV41_PF_TOP_BYTES, 0u);
    for (const Dsv41PfRowSelection &s : rows) {
        write_tile_bytes(api, home, dram_endpoint(dsv41_pf_task_channel(s.row), 0u).coord,
                         dsv41_pf_selection_dram(s.step, s.set, s.row), slot.data(), slot.size());
    }
}

// A launch's scans' zeros of DRAM begun `beside` the caller's work, a chip's link each: home chip `home`'s rows'
// slots of the selections' range (dsv41_pf_clear_selections) and each scanning chip's quads' slots
// (dsv41_pf_scan_slots_unmade), 42 MB a 768-row turn that the host only waits for. No tile reads them and no other
// write of the host's goes there before the launch's go; they are joined (dsv41_pf_joined) before the scans' tiles
// are loaded.
static void dsv41_pf_scans_unmade_beside(std::deque<Dsv41Beside> &beside, TtSimApi &api, size_t home,
                                         const std::vector<Dsv41PfRowSelection> &rows,
                                         const std::vector<Dsv41PfScanPlan> &scans) {
    beside.emplace_back([&api, home, &rows] { dsv41_pf_clear_selections(api, home, rows); });
    for (const Dsv41PfScanPlan &scan : scans) {
        beside.emplace_back([&api, at = &scan] { dsv41_pf_scan_slots_unmade(api, *at); });
    }
}

// A launch's scanning chip's hubs' table of launch `nonce` from `position` (TtDsv41PfHubEntries scan): the launch's
// schedule words, a step's rows and its first run's layer, the layer `layer` of the source whose stream the chip
// scans, and no source's lay: its landers take that layer's jobs' keys for the chip's holder.
static TtDsv41PfHubEntries dsv41_pf_scan_hub_entries(uint32_t nonce, uint32_t position, uint32_t step_rows,
                                                     uint32_t first_layer, uint32_t layer) {
    TtDsv41PfHubEntries table{};
    table.nonce = nonce;
    table.position = position;
    table.index_layers[0] = uint32_t(dsv41_index_layers);
    table.index_layers[1] = uint32_t(dsv41_index_layers >> 32);
    table.candidate_layer = uint8_t(dsv41_candidate_layer);
    table.scan = 1u + layer;
    table.step_rows = step_rows;
    table.first = first_layer;
    return table;
}

// The chunks of the stream's tail in the scanning chip's index K that are not the proxy's keys placed, as a
// report's words; empty when every one is, byte for byte (the holder's write of the launch's keys).
static std::string dsv41_pf_scan_keys_differ(TtSimApi &api, const Dsv41PfScanPlan &plan) {
    size_t differ = 0, first = 0;
    for (size_t i = 0; i < plan.chunks.size(); ++i) {
        const Dsv41PfScanChunk &chunk = plan.chunks[i];
        std::vector<uint8_t> got(chunk.after.size());
        read_tile_bytes(api, plan.chip, dram_endpoint(chunk.channel, 0u).coord, chunk.addr, got.data(), got.size());
        if (got == chunk.after) {
            continue;
        }
        first = differ++ ? first : i;
    }
    if (differ == 0u) {
        return {};
    }
    return std::to_string(differ) + " of the " + std::to_string(plan.chunks.size()) +
           " chunks of the stream's keys in chip " + std::to_string(plan.chip) +
           "'s index K are not the proxy's keys placed; the first is chunk " + std::to_string(first) +
           " of the holder's";
}

// The index piece that writes byte `at` of a quad's slot (TtDsv41PfIndexHeader), as a report's words: its place and
// its index q job's exponents or datums, or its weights.
static std::string dsv41_pf_slot_piece(size_t at) {
    constexpr size_t span = TT_DSV41_SCAN_SPAN_BYTES, exps = TT_DSV41_INDEX_CHUNKS * TT_DSV41_SCAN_PAIRS,
                     pairs = TT_DSV41_INDEX_CHIP_HEADS * TT_DSV41_PF_JOB_ROWS, datum = TT_MVMUL_TILE_DIM / 2u,
                     spans = dsv41_index_q_spans(TT_DSV41_PF_JOB_ROWS), places = TT_DSV41_BLOCK_CHIPS / spans;
    if (at >= spans * span) {
        return "place " + std::to_string((at - spans * span) / (TT_DSV41_SCAN_W_SPAN_BYTES / places)) + "'s weights";
    }
    const size_t in = at % span, pair = in < exps ? in : (in - exps) / datum;
    return "place " + std::to_string(at / span * places + pair % TT_DSV41_SCAN_PAIRS / pairs) + "'s index q job " +
           std::to_string(pair / TT_DSV41_SCAN_PAIRS) + "'s " + (in < exps ? "exponents" : "datums");
}

// Of the plan's `count` slots from slot `from` (the selecting sets' quads' q on the scanning chip, a set after
// another), the whole quads' that are not the proxy's operands, as a report's words; empty when every one is, byte
// for byte (the landers' writes of the chains' index pieces). The quad a prompt ends in holds rows that are none, of
// which the proxy has no q: its slot is not compared. `compared`: the slots read and compared, as counted.
static std::string dsv41_pf_scan_q_differ(TtSimApi &api, const Dsv41PfScanPlan &plan, size_t from, size_t count,
                                          size_t &compared) {
    const size_t quads = plan.slots.size() / plan.sets, whole = plan.hold.rows / TT_DSV41_PF_JOB_ROWS;
    size_t differ = 0, first = 0, at = 0, last = 0, bytes = 0;
    compared = 0u;
    std::vector<uint8_t> got(TT_DSV41_PFS_Q_BYTES);
    for (size_t i = from; i < from + count; ++i) {
        const Dsv41PfScanChunk &slot = plan.slots[i];
        if (i % quads >= whole) {
            continue;
        }
        ++compared;
        read_tile_bytes(api, plan.chip, dram_endpoint(slot.channel, 0u).coord, slot.addr, got.data(), got.size());
        if (got == slot.after) {
            continue;
        }
        if (differ++ != 0u) {
            continue;
        }
        first = i;
        at = size_t(std::mismatch(got.begin(), got.end(), slot.after.begin()).first - got.begin());
        for (size_t b = at; b < got.size(); ++b) {
            last = got[b] != slot.after[b] ? b : last;
            bytes += got[b] != slot.after[b] ? 1u : 0u;
        }
    }
    if (differ == 0u) {
        return {};
    }
    return std::to_string(differ) + " of the " + std::to_string(compared) +
           " quads' slots of the sets' index q and weights in chip " + std::to_string(plan.chip) +
           "'s DRAM are not the proxy's operands; the first is selecting set " + std::to_string(first / quads) +
           "'s quad " + std::to_string(first % quads) + ", " + std::to_string(bytes) + " bytes from byte " +
           std::to_string(at) + " (" + dsv41_pf_slot_piece(at) + ") to byte " + std::to_string(last) + " (" +
           dsv41_pf_slot_piece(last) + ")";
}

// Each of the scan `plan`'s selecting sets' layer's count among a step's nonces (TtDsv41PfScanJob set_layer) in a
// launch of `passes` passes whose first run's layer is `first_layer` and whose first selecting layer is
// `select_layer`.
static std::array<uint32_t, TT_DSV41_PF_SELECTION_SETS>
dsv41_pf_scan_set_layers(const Dsv41PfScanPlan &plan, uint32_t select_layer, uint32_t first_layer, uint32_t passes) {
    std::array<uint32_t, TT_DSV41_PF_SELECTION_SETS> layers{};
    for (uint32_t pass = 0; pass < passes; ++pass) {
        const uint32_t set = dsv41_pf_selection_set(uint32_t(dsv41_index_layers), uint32_t(dsv41_index_layers >> 32),
                                                    select_layer, pass);
        if (dsv41_bench_indexed(pass) && set >= plan.set_first && set - plan.set_first < plan.sets) {
            layers[set - plan.set_first] = first_layer + pass;
        }
    }
    return layers;
}

// What a launch's scan's index pieces lack on its holder's tile for the turn of `layer` (a step's selecting set's
// layer under the launch's nonce) over the step's `halves` halves: the lines that do not hold the layer
// (dsv41_pf_index_flag), the first of them (its line among the step's), and a stopped launch's report's words.
struct Dsv41PfIndexLacking {
    std::string words;
    size_t lacking, first;
};
static Dsv41PfIndexLacking dsv41_pf_scan_index_lacking(TtSimApi &api, const Dsv41PfScanPlan &plan, uint32_t layer,
                                                       uint32_t halves) {
    constexpr uint32_t half_lines = TT_DSV41_PF_INDEX_HALF_BYTES / 16u;
    std::vector<std::array<uint32_t, 4>> lines(size_t(halves) * half_lines);
    read_tile_bytes(api, plan.chip, plan.holder, TT_DSV41_PFH_INDEX_FLAGS_ADDR, lines.data(),
                    lines.size() * sizeof(lines[0]));
    size_t lacking = 0, first = lines.size();
    for (size_t i = 0; i < lines.size(); ++i) {
        if (lines[i][0] != layer) {
            first = lacking++ ? first : i;
        }
    }
    if (lacking == 0u) {
        return {"; every index piece of the turn is flagged on the scan's holder", 0u, first};
    }
    const size_t piece = first % TT_DSV41_PF_INDEX_PIECES,
                 place = first / TT_DSV41_PF_INDEX_PIECES % TT_DSV41_BLOCK_CHIPS, half = first / half_lines;
    return {"; the scanners' q gate: of the turn's " + std::to_string(lines.size()) + " index pieces (a half of " +
                std::to_string(TT_DSV41_SHARED_TILE_ROWS) + " rows, a place, an index q job or the weights) " +
                std::to_string(lines.size() - lacking) +
                " are flagged on the scan's holder, and the first that is not is step rows " +
                std::to_string(half * TT_DSV41_SHARED_TILE_ROWS) + " on's place " + std::to_string(place) + "'s " +
                (piece < TT_DSV41_INDEX_Q_JOBS ? "index q job " + std::to_string(piece) : std::string("weights")) +
                ": a scanner's round with a quad of that half waits at its gate for it",
            lacking, first};
}

// The scan's holder's count as a stopped launch's report's words: the jobs whose keys it has placed under the launch
// `nonce`, of the stream's.
static std::string dsv41_pf_scan_held(TtSimApi &api, const Dsv41PfScanPlan &plan, uint32_t nonce) {
    std::array<uint32_t, 2> placed{};
    read_tile_bytes(api, plan.chip, plan.holder, TT_DSV41_PFH_PLACED_ADDR, placed.data(), sizeof(placed));
    return "; the scan's holder " + worker_name(plan.chip, plan.holder) + " has placed the keys of " +
           (placed[0] == nonce ? std::to_string(placed[1]) : std::string("none")) + " of the stream's " +
           std::to_string(dsv41_pf_jobs(plan.hold.position, plan.hold.rows)) + " jobs";
}

// The rows' selections in home chip `home`'s selections' range that are not the proxy's, as a report's words; empty
// when every one is, word for word (the scan's tops land in ascending order, the proxy's order).
static std::string dsv41_pf_selections_differ(TtSimApi &api, size_t home,
                                              const std::vector<Dsv41PfRowSelection> &rows) {
    size_t differ = 0;
    const Dsv41PfRowSelection *first = nullptr;
    for (const Dsv41PfRowSelection &s : rows) {
        std::vector<uint32_t> got(TT_DSV41_PF_ROW_KEYS);
        read_tile_bytes(api, home, dram_endpoint(dsv41_pf_task_channel(s.row), 0u).coord,
                        dsv41_pf_selection_dram(s.step, s.set, s.row), got.data(), TT_DSV41_PF_TOP_BYTES);
        if (got == s.positions) {
            continue;
        }
        first = differ++ ? first : &s;
    }
    if (!first) {
        return {};
    }
    return std::to_string(differ) + " of " + std::to_string(rows.size()) + " rows' sets' selections in home chip " +
           std::to_string(home) + "'s selections' range are not the proxy's; the first is step " +
           std::to_string(first->step) + "'s row " + std::to_string(first->row) + " at selecting set " +
           std::to_string(first->set);
}

// What a launch's scans' tops lack on home chip `home`'s dealer under the launch `nonce`: of the rows' selections
// `rows`, in the dealer's order, those whose top piece's flag line is its own (pf_lander_top's, under the nonce of
// the piece's round in its step's and set's turn) and the first that is not, as a report's words (empty: none
// lacks). A set's lines are its parity's (dsv41_pf_top_lines): a set two or more before its step's last set with a
// line of its own was dealt whole, its lines that later set's now. `one_scanner`: every piece not flagged is one
// scanner's (the gate's control's). `index`: the index pieces the first lacking row's turn lacks on its scan's
// holder (dsv41_pf_scan_index_lacking, by the set's layer: dsv41_pf_scan_set_layers of `select_layer`, `first_layer`
// and `passes`). `slots_differ`: a quad's slot of that turn is not the proxy's operands (dsv41_pf_scan_q_differ).
struct Dsv41PfTopsLacking {
    std::string words;
    bool one_scanner;
    Dsv41PfIndexLacking index;
    bool slots_differ;
};
static Dsv41PfTopsLacking dsv41_pf_scan_tops_lacking(TtSimApi &api, const Dsv41Step &step, size_t home,
                                                     const std::vector<Dsv41PfScanPlan> &plans,
                                                     const std::vector<Dsv41PfRowSelection> &rows, uint32_t nonce,
                                                     uint32_t select_layer, uint32_t first_layer, uint32_t passes) {
    const Dsv41PfScanSets of = dsv41_pf_scan_sets(plans);
    std::vector<std::array<uint32_t, 4>> lines(std::min<size_t>(of.sets, 2u) * of.pieces);
    read_tile_bytes(api, home, step.chips[home].owners[TT_DSV41_DEALER], TT_DSV41_PF_DEAL_TOPS_ADDR, lines.data(),
                    lines.size() * sizeof(lines[0]));
    // A selecting set's top piece: its set among the launch's and its piece among its scan's of a set.
    struct Piece {
        uint32_t set, p;
        const Dsv41PfScanPlan *plan;
        uint32_t step() const {
            return plan->pieces[p].round / plan->step_rounds;
        }
    };
    std::vector<Piece> all;
    for (uint32_t set = 0; set < of.sets; ++set) {
        const Dsv41PfScanPlan *plan = dsv41_pf_scan_of(plans, set);
        for (uint32_t p = 0; plan != nullptr && p < plan->pieces.size(); ++p) {
            all.push_back({set, p, plan});
        }
    }
    // Whether a piece's line holds its own flag.
    const auto flagged_own = [&](const Piece &at) {
        const Dsv41PfTopPiece &piece = at.plan->pieces[at.p];
        const uint32_t s = at.step(), first = s * at.plan->step_rows,
                       line = dsv41_pf_top_lines(at.set, of.pieces) + at.p,
                       turn = (s * of.sets + at.set) * of.rounds + piece.round % of.rounds;
        const std::vector<uint32_t> &rows_of = piece.rows;
        const std::array<uint32_t, 4> own = {tt_nonce_add(nonce, turn), line,
                                             (rows_of[0] - first) | (rows_of.size() > 1u ? rows_of[1] - first : 0u)
                                                                        << 16,
                                             uint32_t(rows_of.size()) | piece.place << 16};
        return lines[line] == own;
    };
    // By step, one past its last set with a line of its own.
    std::map<uint32_t, uint32_t> ends;
    for (const Piece &at : all) {
        if (flagged_own(at)) {
            ends[at.step()] = std::max(ends[at.step()], at.set + 1u);
        }
    }
    // A (step, set, row)'s piece where its line is not flagged.
    std::map<std::array<uint32_t, 3>, Piece> unflagged;
    std::set<std::string> scanners;
    for (const Piece &at : all) {
        if (at.set + 2u < ends[at.step()] || flagged_own(at)) {
            continue;
        }
        scanners.insert(at.plan->pieces[at.p].scanner);
        for (uint32_t row : at.plan->pieces[at.p].rows) {
            unflagged.insert_or_assign({at.step(), at.set, row - at.step() * at.plan->step_rows}, at);
        }
    }
    size_t flagged = 0;
    const Dsv41PfRowSelection *lacks = nullptr;
    for (const Dsv41PfRowSelection &r : rows) {
        const bool lacking = unflagged.contains({r.step, r.set, r.row});
        flagged += lacking ? 0u : 1u;
        lacks = lacking && !lacks ? &r : lacks;
    }
    if (!lacks) {
        return {{}, false, {}, false};
    }
    const Piece &at = unflagged.at({lacks->step, lacks->set, lacks->row});
    const Dsv41PfScanPlan &plan = *at.plan;
    const Dsv41PfTopPiece &piece = plan.pieces[at.p];
    const uint32_t step_rows = std::min(plan.step_rows, plan.hold.rows - lacks->step * plan.step_rows),
                   set = lacks->set - plan.set_first;
    const Dsv41PfIndexLacking index = dsv41_pf_scan_index_lacking(
        api, plan,
        tt_nonce_add(nonce, lacks->step * TT_DSV41_STEP_NONCES +
                                dsv41_pf_scan_set_layers(plan, select_layer, first_layer, passes)[set]),
        (step_rows + TT_DSV41_SHARED_TILE_ROWS - 1u) / TT_DSV41_SHARED_TILE_ROWS);
    // The turn's quads' slots as the stopped launch left them: right at rest, a scanner that failed read one early.
    size_t compared = 0;
    const std::string slots = dsv41_pf_scan_q_differ(
        api, plan, set * (plan.slots.size() / plan.sets) + lacks->step * plan.step_rows / TT_DSV41_PF_JOB_ROWS,
        step_rows / TT_DSV41_PF_JOB_ROWS, compared);
    return {"; the launch's scans' tops, under whose flags the dealer deals a row past the select-all rule: " +
                std::to_string(flagged) + " of " + std::to_string(rows.size()) +
                " rows' sets are flagged, and the first that is not, in the dealer's order, is step " +
                std::to_string(lacks->step) + "'s row " + std::to_string(lacks->row) + " at selecting set " +
                std::to_string(lacks->set) + " (" + piece.scanner + "'s piece of round " +
                std::to_string(piece.round % plan.step_rounds) + ", " + std::to_string(scanners.size()) +
                " scanners' pieces not flagged)" + dsv41_pf_scan_held(api, plan, nonce) + index.words +
                "; of that turn's quads' slots " +
                (slots.empty() ? "each of the " + std::to_string(compared) + " compared holds the proxy's operands now"
                               : slots),
            scanners.size() == 1u, index, !slots.empty()};
}

// A launch's scan as a report's line: its scanners' cycles (TT_DSV41_PFS_STAT_*), the longest job and the longest
// at its rounds' gates, the holder's last job placed (`hold`, TT_DSV41_PFH_STAT_*), and the tops' sort a row (the
// owners' sorts over the rows' sets sorted).
static std::string dsv41_pf_scan_line(uint32_t run, const Dsv41PfScanPlan &plan,
                                      const std::vector<std::array<uint32_t, TT_DSV41_PFS_STATS>> &stats,
                                      const std::array<uint32_t, TT_DSV41_PFH_STATS> &hold, size_t sorted,
                                      size_t compared, double mhz) {
    uint64_t all = 0, gate = 0, sort = 0;
    for (const std::array<uint32_t, TT_DSV41_PFS_STATS> &s : stats) {
        all = std::max<uint64_t>(all, s[TT_DSV41_PFS_STAT_ALL]);
        gate = std::max<uint64_t>(gate, s[TT_DSV41_PFS_STAT_GATE]);
        sort += s[TT_DSV41_PFS_STAT_SORT];
    }
    char line[1024];
    std::snprintf(
        line, sizeof(line),
        "  launch %u's scan: every one of %zu rows' sets' selections in the home chip's selections' range "
        "is the proxy's, in order, and the %zu chunks of the stream's keys in chip %zu's index K are the "
        "proxy's keys placed and the %zu whole quads' slots of its %u sets' index q and weights, read and compared "
        "as counted, the proxy's operands, byte for byte (the chains' pieces); its %zu scanners ran %u steps' %u "
        "rounds a selecting set (%u "
        "sets), the longest job %.1f us, at its rounds' gates %.1f us at most; the holder placed its last "
        "job's keys %.1f us from its start; the tops' sort %.2f us a row (%llu cycles over %zu rows' sets, "
        "on the owners)",
        run, sorted, plan.chunks.size(), plan.chip, compared, plan.sets, stats.size(),
        plan.tiles.front().job.rounds / plan.step_rounds, plan.step_rounds, plan.sets, double(all) / mhz,
        double(gate) / mhz, double(hold[TT_DSV41_PFH_STAT_LAST]) / mhz, double(sort) / mhz / double(sorted),
        (unsigned long long)sort, sorted);
    return line;
}

// Where the slots of home `home`'s run slots' rows lie in its DRAM, past their tasks, in a launch of `passes` passes
// whose step is a group of `group` cohorts (their end: dsv41_pf_q_slots_end of the launch's run slots' rows);
// a home whose quads, rows or positions such a launch cannot run is refused.
static uint32_t dsv41_pf_home_q_dram(const Dsv41Step &step, const Dsv41PfLaunchHome &home, uint32_t passes,
                                     uint32_t group) {
    constexpr uint32_t units = TT_DSV41_ROW_UNITS, face = TT_DSV41_PF_FACE_ENTRIES;
    const size_t members = step.chips[home.chip].plan.members.size();
    const uint32_t rows = home.rows, position = home.position, slot_rows = dsv41_pf_run_slots(passes, group) * rows,
                   q_dram = dsv41_pf_task_dram(slot_rows + TT_BH_DRAM_CHANNELS - 1u, 0u);
    if (members % units || members / units > TT_DSV41_PF_MAX_QUADS || rows > TT_DSV41_PF_Q_ROWS ||
        passes * rows > TT_DSV41_PF_MAX_ROWS ||
        dsv41_pf_q_slots_end(q_dram, slot_rows) > dsv41_dram_region(dsv41_dram_region_rows).end) {
        throw std::runtime_error("prefill pass: " + std::to_string(passes) + " runs of " + std::to_string(rows) +
                                 " rows on at most " + std::to_string(TT_DSV41_PF_MAX_QUADS) +
                                 " quads, their slots in the rows' region");
    }
    if (position > TT_DSV41_ROPE_POSITIONS - rows ||
        (position + rows - 1u) / face - position / face >= TT_DSV41_PF_CACHE_TILES) {
        throw std::runtime_error("prefill pass: a run of " + std::to_string(rows) + " rows from position " +
                                 std::to_string(position) + " passes the model's positions or a face a tile");
    }
    return q_dram;
}

// A member's jobs' roles (TT_DSV41_SHARED_*) by name.
constexpr std::array<const char *, TT_DSV41_SHARED_ROLES> dsv41_pf_role_names{
    "none",   "attention holder", "q_a/kv",    "cast",      "q_b", "repack", "scan",    "unit",
    "attend", "late unit",        "wo_a part", "wo_b part", "wkv", "holder", "gate/up", "down"};

// A chain chip's members by role and team as the step's plan lays them for `users` users a chip (dsv41_summers,
// dsv41_reducer, dsv41_shared_roles): a role's jobs, the members that hold one and those of each team; then the
// members with no job in the window. What the dense teams of a launch must hold is read from it.
static std::string dsv41_pf_roles_lines(const Dsv41MoePlan &plan, uint32_t users) {
    constexpr uint32_t teams = TT_DSV41_CHIP_EXPERTS;
    const auto line = [&](const std::string &name, uint32_t jobs, const std::set<uint32_t> &on) {
        std::array<uint32_t, teams> by{};
        for (uint32_t at : on) {
            ++by[at / plan.team];
        }
        std::string text =
            "   " + name + ": " + std::to_string(jobs) + " jobs on " + std::to_string(on.size()) + " members, by team";
        for (uint32_t count : by) {
            text += " " + std::to_string(count);
        }
        return text + "\n";
    };
    const Dsv41Summers summers = dsv41_summers(plan, users);
    std::set<uint32_t> all, summing, reducing;
    for (uint32_t at = 0; at < plan.members.size(); ++at) {
        all.insert(at);
    }
    for (uint32_t i = 0; i < summers.count; ++i) {
        summing.insert(uint32_t(&dsv41_summer_member(plan, i) - plan.members.data()));
    }
    for (uint32_t k = 0; k < TT_DSV41_BLOCK_CHIPS; ++k) {
        reducing.insert(uint32_t(&dsv41_reducer(plan, k) - plan.members.data()));
    }
    std::string text = line("members", 0u, all) + line("summer", summers.block_rows, summing) +
                       line("reducer", TT_DSV41_BLOCK_CHIPS, reducing);
    const std::vector<Dsv41SharedRole> roles = dsv41_shared_roles(plan, users);
    std::set<uint32_t> held;
    for (uint32_t role = 1; role < TT_DSV41_SHARED_ROLES; ++role) {
        std::set<uint32_t> on;
        uint32_t jobs = 0;
        for (const Dsv41SharedRole &r : roles) {
            if (r.role == role) {
                on.insert(r.at);
                ++jobs;
            }
        }
        held.insert(on.begin(), on.end());
        text += line(dsv41_pf_role_names[role], jobs, on);
    }
    std::set<uint32_t> none;
    std::set_difference(all.begin(), all.end(), held.begin(), held.end(), std::inserter(none, none.end()));
    return text + line("no job in the window", 0u, none);
}

// Whether a chain chip's first `dense` teams hold the chain's window jobs, reducers and summers under the plan's
// rules as they stand (dsv41_summers, dsv41_reducer, dsv41_shared_roles, dsv41_part_member, dsv41_attend_roles), with
// `halves` of the launch's two halves in the members' windows at once (1: a wave at a time, the
// chain ends' lay): a clause a rule, its need of its room, "fails" where the need is over. The teams past `dense`
// would run units alone.
static std::string dsv41_pf_dense_fit(const Dsv41MoePlan &plan, uint32_t users, uint32_t dense, uint32_t halves) {
    constexpr std::array<uint32_t, 4> own{TT_DSV41_SHARED_HOLDER, TT_DSV41_SHARED_GATE_UP, TT_DSV41_SHARED_DOWN,
                                          TT_DSV41_SHARED_ATTN_HOLDER};
    constexpr std::array<uint32_t, 6> others{TT_DSV41_SHARED_QKV,    TT_DSV41_SHARED_CAST, TT_DSV41_SHARED_Q_B,
                                             TT_DSV41_SHARED_REPACK, TT_DSV41_SHARED_WO_A, TT_DSV41_SHARED_WO_B};
    // From the launch of every slot, whatever this launch's own cap (dsv41_bench_one_slot).
    Dsv41Shape shape = ::dsv41_launch_shape(users, dsv41_user_rows, dsv41_bench_wave_rows);
    if (shape.slots != 2u || shape.spans != 2u || halves == 0u || halves > 2u || dense == 0u ||
        dense > TT_DSV41_CHIP_EXPERTS || plan.team < 4u) {
        throw std::runtime_error("prefill pass: the dense teams' fit is of a launch of two halves, " +
                                 std::to_string(dense) + " dense teams and " + std::to_string(halves) + " halves");
    }
    if (halves == 1u) {
        shape.slots = 1u;
        shape.spans = 1u;
        shape.place_groups = shape.cell_groups;
    }
    const auto jobs = [&](uint32_t role) { return dsv41_shared_role_jobs(role, shape); };
    // A team's members that take a job of their own: not its gatherers, not its last (dsv41_shared_roles).
    const uint32_t spread = dense * (plan.team - 3u);
    uint32_t owned = 0, all = 0;
    for (uint32_t role : own) {
        owned += jobs(role);
    }
    for (uint32_t role : others) {
        all += jobs(role);
    }
    const uint32_t holders = jobs(TT_DSV41_SHARED_ATTN_HOLDER), q_b = shape.slots * TT_DSV41_Q_B_JOBS;
    const uint32_t q_b_members = spread > holders + shape.slots ? spread - holders - shape.slots : 0u;
    std::string text = "   " + std::to_string(dense) + " dense teams, " +
                       (halves == 1u ? "one half at a time:" : "both halves at once:");
    const auto rule = [&](const char *name, uint32_t need, uint32_t room) {
        text += " " + std::string(name) + " " + std::to_string(need) + " of " + std::to_string(room) +
                (need > room ? " (fails);" : ";");
    };
    rule("summers' rows", shape.block_rows * halves / 2u, dense * plan.team * TT_DSV41_SUMMER_ROWS);
    rule("reducers", TT_DSV41_BLOCK_CHIPS, dense);
    rule("jobs with a member of their own", owned, spread);
    rule("q_b jobs", q_b, q_b_members * TT_DSV41_MEMBER_Q_B);
    rule("wo_a parts' teams", 2u * TT_DSV41_WO_A_PARTS, dense);
    rule("wo_b parts' teams", TT_DSV41_BLOCK_CHIPS + TT_DSV41_WO_B_PARTS / 2u, dense);
    rule("repacks", jobs(TT_DSV41_SHARED_REPACK),
         2u * dense + (dense > TT_DSV41_BLOCK_CHIPS ? dense - TT_DSV41_BLOCK_CHIPS : 0u));
    rule("window jobs", owned + all, dense * plan.team * TT_DSV41_MEMBER_JOBS);
    return text + "\n";
}

// The pipelined front's control 45's word, laid before the go where the load left zeros, a count ahead of what its
// writers will make it and no switch in the firmware: on every chain chip, its place's router tile's count of slot
// 0's q_b jobs done (TT_DSV41_ROUTER_Q_B_DONE_ADDR) a layer's jobs ahead. Every later slot's casters' front credit,
// and the wo_a parts' wait on that slot, is in a layer early.
// The back credit (pf_back_credited) has no control: its two words laid ahead on a chain chip, the summers' count
// (TT_DSV41_ROUTER_PULLS_ADDR) and the FFN holders' word (TT_DSV41_ROUTER_FFN_PULLED_ADDR), one alone or both, left
// every launch matching (measured, 2 passes: 1 of 1, 1 of 1 and 3 of 3). A later pair's wo_a output follows
// its own o from the home, a pair's period after the pair before's, long after that pair's holders have read, so the
// wait passes at once at today's timing and a word laid ahead takes away nothing the launch leans on. A holder
// held before its pull would show it bind: a switch, for a bench-only control image.
static void dsv41_pf_lay_credit(TtSimApi &api, const Dsv41Step &step, const std::vector<size_t> &chain_chips) {
    const uint32_t jobs = TT_DSV41_Q_B_ROLE_JOBS;
    for (size_t chip : chain_chips) {
        write_tile_bytes(api, chip, step.chips[chip].routers[step.places[chip] % TT_DSV41_BLOCK_CHIPS],
                         TT_DSV41_ROUTER_Q_B_DONE_ADDR, &jobs, sizeof(jobs));
    }
}

// Control 44's bends, each on a chain chip of its own (the launch's chain chips 1 to 4): one carrier's bench wave
// laid with the one-slot bit turned (TT_DSV41_BENCH_ONE_SLOT), which the roles' tile check (TtDsv41PfWaveSeen) must
// stop on. A router tile's word: tile 0's (every member's read and every hub's), the chip's place's (its owners' and
// hubs') and one that is neither (its hubs' alone); then the first hub's lander's own, against tile 0's.
struct Dsv41PfWaveBend {
    size_t chip;
    uint32_t router;
    bool lander;
};
using Dsv41PfWaveBends = std::array<Dsv41PfWaveBend, 4>;
static Dsv41PfWaveBends dsv41_pf_wave_bends(const Dsv41Step &step, const std::vector<size_t> &chain_chips) {
    if (chain_chips.size() <= std::tuple_size<Dsv41PfWaveBends>::value) {
        throw std::runtime_error(
            "prefill pass: control 44 bends a word on each of the launch's chain chips 1 to 4, of " +
            std::to_string(chain_chips.size()));
    }
    const auto place = [&](size_t i) { return step.places[chain_chips[i]] % TT_DSV41_BLOCK_CHIPS; };
    const uint32_t last = TT_DSV41_BLOCK_CHIPS - 1u, neither = place(3u) == last ? last - 1u : last;
    return {{{chain_chips[1], 0u, false},
             {chain_chips[2], place(2u), false},
             {chain_chips[3], neither, false},
             {chain_chips[4], 0u, true}}};
}

static void dsv41_pf_bend_waves(TtSimApi &api, const Dsv41Step &step, const Dsv41PfWaveBends &bends,
                                const std::vector<std::vector<uint32_t>> &landers) {
    const uint32_t wrong = dsv41_bench_wave() ^ TT_DSV41_BENCH_ONE_SLOT;
    for (const Dsv41PfWaveBend &b : bends) {
        const uint32_t coord = b.lander ? landers[b.chip].at(0u) : step.chips[b.chip].routers[b.router];
        const uint32_t addr = b.lander ? TT_DSV41_HUB_LANDER_ADDR + offsetof(TtDsv41LanderJob, bench_wave_rows)
                                       : TT_DSV41_ROUTER_BENCH_WAVE_ADDR;
        write_tile_bytes(api, b.chip, coord, addr, &wrong, sizeof(wrong));
    }
}

// What control 44's launch must show once it has stopped, as the report's words; none when it does not. On every
// chain chip the tiles that failed TT_EP32_ERROR_JOB are those whose check reads the bent word and no other, each
// with its record of the tile and the two words (TtDsv41PfWaveSeen). A role's reads' time is its first such tile's.
static std::string dsv41_pf_waves_stopped(TtSimApi &api, const Dsv41Step &step, const std::vector<size_t> &chain_chips,
                                          const Dsv41PfWaveBends &bends,
                                          const std::vector<std::vector<uint32_t>> &landers, uint32_t nonce) {
    const uint32_t wave = dsv41_bench_wave(), wrong = wave ^ TT_DSV41_BENCH_ONE_SLOT;
    std::string text;
    for (size_t chip : chain_chips) {
        const Dsv41StepChip &c = step.chips[chip];
        const auto bend =
            std::find_if(bends.begin(), bends.end(), [&](const Dsv41PfWaveBend &b) { return b.chip == chip; });
        const bool bent = bend != bends.end(), lander = bent && bend->lander;
        const uint32_t place = step.places[chip] % TT_DSV41_BLOCK_CHIPS;
        // A role's tiles here that must stop, of how many, and its first one's reads' cycles.
        struct Stops {
            uint32_t tiles = 0, cycles = 0;
        };
        const auto stops = [&](const std::vector<uint32_t> &coords, uint32_t line, auto must) -> std::optional<Stops> {
            Stops s;
            for (uint32_t coord : coords) {
                TtEp32Result result{};
                const bool stopped = poll_result(api, chip, coord, TT_EP32_RESULT_ADDR, nonce, result,
                                                 std::chrono::steady_clock::now()) &&
                                     result.error == TT_EP32_ERROR_JOB;
                if (stopped != must(coord)) {
                    return std::nullopt;
                }
                if (!stopped) {
                    continue;
                }
                TtDsv41PfWaveSeen seen{};
                read_tile_bytes(api, chip, coord, line, &seen, sizeof(seen));
                if (seen.nonce != nonce || seen.coord != c.routers[bend->router] ||
                    seen.own != (lander ? wrong : wave) || seen.seen != (lander ? wave : wrong)) {
                    return std::nullopt;
                }
                s.cycles = s.tiles++ ? s.cycles : seen.cycles;
            }
            return s;
        };
        std::vector<uint32_t> member_coords;
        for (const Dsv41Member &m : c.plan.members) {
            member_coords.push_back(m.coord);
        }
        const std::optional<Stops> members = stops(member_coords, TT_DSV41_MOE_READY_RESULT_ADDR,
                                                   [&](uint32_t) { return bent && !lander && bend->router == 0u; });
        const std::optional<Stops> owners =
            stops(std::vector<uint32_t>(c.owners.begin(), c.owners.end()), TT_DSV41_OWNER_PARK_SINK_ADDR,
                  [&](uint32_t) { return bent && !lander && bend->router == place; });
        const std::optional<Stops> hubs = stops(landers[chip], TT_DSV41_HUB_STAGE_ADDR, [&](uint32_t coord) {
            return bent && (!lander || coord == landers[chip].at(0u));
        });
        if (!members || !owners || !hubs) {
            return {};
        }
        if (!bent) {
            continue;
        }
        // A role's tiles that failed, with its first one's reads' time where any did.
        const auto of = [&](const Stops &s, size_t all, const char *role) {
            char part[96];
            const int n = std::snprintf(part, sizeof(part), "%u of its %zu %s", s.tiles, all, role);
            if (s.tiles) {
                std::snprintf(part + n, sizeof(part) - size_t(n), " (its reads %.1f us)", s.cycles / c.mhz);
            }
            return std::string(part);
        };
        char line[160];
        std::snprintf(line, sizeof(line),
                      "%schip %zu, %s laid 0x%02x for the launch's 0x%02x: ", text.empty() ? "" : "; ", chip,
                      lander ? (worker_name(chip, landers[chip].at(0u)) + "'s lander's bench wave").c_str()
                             : ("router tile " + std::to_string(bend->router) + "'s bench wave").c_str(),
                      wrong, wave);
        text += line + of(*members, member_coords.size(), "members") + ", " + of(*owners, c.owners.size(), "owners") +
                " and " + of(*hubs, landers[chip].size(), "hubs") + " failed their jobs on router tile " +
                std::to_string(bend->router) + "'s word, each with its record";
    }
    return text;
}

// A launch of `passes` passes of one stream's rows, a start and no end, joined in one launch: the
// rows ride three blocks' chains (decode's members, owners and router tiles on the prefill image), whose q and kv of
// each layer go to the home chip in the fourth block; its members run each layer's rows as a run and send their o
// back. With two passes the chains run layer 1's FFN half between (the owners' dispatch by the bench's picks, the
// experts, the shared expert, the FFN site) and layer 2's q waits for layer 1's o by decode's own flags.
//
// The FFN half's rows go by the routers' own routes under the launch's places (dsv41_pf_placement),
// with --hot by that flag's host-laid picks.
//
// Controls 1 to 4 are a one-pass launch's. A two-pass launch's: 5 moves one expert's place a slot
// on one owner (the compare must name that owner's rows whose routes hold the expert, their experts' outputs and what
// follows the FFN site, and nothing before);
// 6 gives the dealer a layer no piece is of for run 1 (the launch must stop on the dealer's name for the row and
// layer it waits for); 7 deals run 1 by run 0's gate (layer 2's o reaches the first chain's repackers before their
// teams' passes of layer 1, which write over its flags: the launch must stop on repackers that have sent layer 2's q
// and wait for its o, dsv41_pf_o_waits); 8 places one expert on the home chip's block on one owner (that owner
// must refuse its job); 9 names an owner that runs no job in one chip's owners' table (that chip's dealer must wait
// for its counts); 10 leaves an owner that dispatches rows out of every owners' table (the launch must stop, the
// owner's counts in on every dealer and summed by none).
//
// The expert stage's, two passes each, on one chain chip, each a stop its report must name: 11 a hub's
// lander never writes its first request (its dealer's deal lacks those rows); 12 an owner's dispatcher parks its
// first request's rows and never writes its done line (the dealer holds the grant open, and no unit with a row from
// the grant's first on may go; the dispatcher stops there, its marker unsent unless its routes were all in, and its
// dealer waits for the one or the other); 13 an owner's marker counts one row over (its dealer's markers pass the rows
// granted by one, none open); 14 the dealer's set's park holds 4 rows an expert (it stops on rows wanted past the
// park); 15 a lander's first request names a layer the launch has none of (the dealer stops on the deal); 16 the
// dealer's table leaves its last caster out (it stops on that caster's request).
//
// The stage's units as they fill, two passes each, on one chain chip: 21 its dealer casts one held
// expert's last unit of the deal a row longer than the park holds (the launch must stop, that unit's team waiting
// for its rows from the park by its record); 22 its dealer never casts one team's last line of the deal (the launch
// must stop, that team named with the place it waits at); 23 its table gives one team no unit (the launch must
// match, that team's lines the END line alone); 24 the bench writes over one line of one team's record once the
// launch has matched (the check of the units must name that line).
//
// A launch of more passes than its slots (TT_DSV41_PF_WALK_SLOTS) takes the home chip's run slots again, run k slot
// k mod them, and an expert stage's set again two layers on. Its compares: every layer's ring written
// back, the slots and made entries of the runs whose slots still hold them (the last of them), and the last pass on
// the chains;
// a layer before is compared on the chains by the launch that ends with it. The reuse's controls, four passes each:
// 17 a hub's lander's first request names its set's next deal, two layers on (its dealer must leave it ungranted:
// the launch stops, the dealer serving the deal whose row it lacks); 18 the host lays run 2's layer in the flag line
// of run 0's row 0, place 0 before the go (the home chip's dealer must stop on that line by name); 19 one chain
// chip's dealer waits for a place past its set's deal before that no team shows (the launch stops at layer 3's deal,
// the wait named); 20 the home chip's window members flag their entries under the launch's nonce in every run (run
// 2's rows take run 0's entries as made: the compare must name every made entry of the last two runs by its flag,
// and rows' o).
//
// The copies' controls, two passes each with --heat, on one chain chip's copy past decode's bases: 25
// and 26 lay that held expert's base in its members' held bases' tables as another copy's (the compare must name the
// rows whose routes hold it, and no row of the chip's other such copies), 25 under a placement that makes the chip's
// copies' units its teams' first lines (the ring's starting over reads the table), 26 under the launch's own (the
// line before's NEXT does); 27 lays that copy's strips from the layer before (the compare must name its rows); 28
// gives the chip a load that holds an Engram bucket under the placement of a chip with none (the lay must be refused
// by name before anything is written).
//
// Control 44, of any passes: the roles' tile check (TtDsv41PfWaveSeen). On four chain chips one carrier's bench wave
// is laid with the one-slot bit turned (dsv41_pf_wave_bends): the launch must stop with those chips' tiles whose check
// reads the bent word failed on their jobs, each with its record of the tile and the two words, and no other tile of a
// chain chip so.
//
// Control 45, of a launch with --slots 1 --fronts 2 and any passes: the pipelined front's front credit's word laid
// ahead before the go (dsv41_pf_lay_credit), a host-laid count and no switch in the firmware: the count a later
// slot's casters wait on, on every chain chip. On today's two q_b rectangles the credit only orders the fronts, so
// the launch must match.
//
// On a prefill load (`bench.load`) the launch is the model's first layers on a
// prompt's ids and writes no weight: a row's x is its token's row of the load's embedding, the chains' members read
// their teams' own experts where decode's load has them and the held ones in the load's lanes, the owners route by
// the load's plan's places, and the home chip's members read each run's sinks and kv_norm from the load's rows of the
// layer tables. Engram's adds are off on the device and in the proxy without --engram 1. With it (no control)
// the chains' rows take the adds as the synthetic launch's do, under the load's gate weights and
// from the park the launch makes by its own lookups and wkv; the proxy's is the prompt's rows' keys and values, made
// of their ids through the load's files' token map, tables and projection (dsv41_pf_prompt_park). Its controls: 29
// puts the id after its token's in one row's user's line (one pass: the compare must
// name that row from x_attn on, and the rows whose windows hold it from their o on); 30 lays one lane's base on the
// controls' chip's members as another lane's (two passes: the rows whose routes hold it, as control 26); 32 and 33
// name the row of the layer after in the home chip's members' word of the sinks or of kv_norm (one pass: every row
// from its o on, and for kv_norm every made entry and the ring). Control 31 is the load's plan's, refused before
// the bench (tt_dsv41_prefill_load.cpp).
//
// A source layer: where the launch's schedule holds an index layer in its passes (the model's on a
// load, at its third pass; --model-schedule 1 on the synthetic sources), that pass is a source's:
// the chains' compress scanners make its entries of the rows' compressor columns on host-laid descriptors and blocks
// (dsv41_pf_lay_compress) and send each job's entries, keys and state to the home chip in an entries piece, whose
// hubs land them by a host-laid table (dsv41_pf_hub_entries) and flag the job on the dealer; the dealer deals a row
// once its job is flagged, and the row attends its window and every entry it sees (its members' own selections by
// the select-all rule, TtDsv41PfRunJob selects_all; the proxy's: dsv41_pf_selects). Compared beside the stages:
// every entry of the stream in the cache tiles and in the stream's main KV, each job's keys, the stream's state
// ring (dsv41_pf_made_differs). The passes after it, up to the
// schedule's next index layer, are layers that reuse its entries: their rows attend their windows and the same
// entries, which lie in the home chip's cache tiles since the source run, by the same selections; the chains make
// nothing for them. One home's steps from position 0, a walk's each with its source run, whose entries follow the
// steps before's in the cache (dsv41_pf_require_source). A later index layer that is a source too is the
// schedule's next source's run, its entries in a cache, a main KV page, a state ring and a keys' range of its own on
// the home chip (dsv41_pf_source_lays), and the passes after it reuse its entries; one step. Its controls, each of a
// launch that ends with the source
// layer on the
// synthetic sources, bend the
// controls' chip's last job of the run by host-laid words (dsv41_pf_source_control): 61 lays its compressor
// scanner's descriptor with no job, and the launch must stop at the home chip's dealer's gate, its report naming that
// job as the first lacking and its scanner as not having run it; 63 bends its first entry's RoPE row in its block,
// and the compare must name that entry in the cache tiles and in the main KV, its job's keys, and from its o on
// every row that selects it.
//
// A part step (`bench.last_rows`, or on a load a prompt that ends inside the launch's last step): the
// launch's last step holds that many rows, a number host-laid once a launch on the chains' members and owners and
// on the home chip (dsv41_pf_last_rows), and a run row of that step past them is none (dsv41_pf_row_none): the
// proxies give it no rank and an o of zeros, and the compares hold the home chip's slots, entries and rings to the
// rows that are rows; at a source layer the jobs are those that hold a row (dsv41_pf_pass_made). One home
// (dsv41_pf_require_part). Its controls, each of one step of window layers on the
// synthetic sources, by host-laid words: 64 lays one chain chip's lines (the controls' place's chip of the chain that
// holds the step's last row) a row short, so that chip sends no q piece of that row; 65 lays the home chip's number
// a row long. Each launch must stop at the home chip's dealer's gate, its report naming the row it lacks: 64's the
// step's last row at that chip's place, 65's the first row that is none at every place. A quad takes no row of some
// of a part step's runs and its members' places step over them (dsv41_pf_part_place). Control 40 on a part step
// shows it: the held quad comes back runs later and the held launch must match as the unheld one. Control 66 is
// that hold with the held quad's members' run jobs laid a whole step, in the held launch: its four members' TRISC0
// must stop on one row two runs on, as control 40's at a whole step.
//
// A walk (`bench.steps` past 1): the launch runs that many steps of its rows from its position with no
// host between two, a looped launch on the chains (their owners lay a step's tokens from the chip's token table, the
// step edge before them) and steps x passes runs on a home chip's one job. Everything it reads is laid before its
// begin: every chain chip's token table, the loop's lines and kind stores and, on synthetic weights, every step's
// rows' embedding rows (a random x and distinct tokens a step) and a home chip's plain RoPE rows of every step's
// positions. The proxy walks the steps, a layer's ring carried, and the bench compares the last: every stage and row
// on the chains, every layer's ring written back, the last runs' slots and entries, the units of that step by the
// teams' records, each tile's count of steps and the teams' taken words.
void dsv41_prefill_pass_bench(TtSimApi &api, const Dsv41Step &laid, const EthPorts &ports, const Dsv41Sources &sources,
                              const Dsv41PfPassBench &bench) {
    constexpr uint32_t units = TT_DSV41_ROW_UNITS, users = dsv41_pf_tops_users, places = TT_DSV41_BLOCK_CHIPS;
    const uint32_t timed = bench.launches;
    auto lap_from = std::chrono::steady_clock::now();
    const auto make_lap = [&](const char *part) {
        const auto now = std::chrono::steady_clock::now();
        if (bench.make != nullptr) {
            bench.make->laps.push_back({part, seconds_since(lap_from, now)});
        }
        lap_from = now;
    };
    // The launch's step: the one laid, its chains' chips' plans with the launch's dot members (below).
    Dsv41Step step = laid;
    // The controls' home, a one-home launch's.
    const size_t chips = step.chips.size(), home = bench.homes.empty() ? chips : bench.homes[0];
    const uint32_t passes = bench.passes, steps = bench.steps;
    const Dsv41Shape shape = dsv41_shape(users);
    dsv41_require_bench_layers(users);
    dsv41_step_shape_runs(users);
    constexpr uint32_t max_passes = TT_DSV41_PF_PLACED_SLOTS, reuse_passes = 2u * TT_DSV41_PF_WALK_SLOTS,
                       stray_layers = 16u, no_place = 1024u;
    // The homes' controls, a pass each: 34 and 36 of two homes, 35 of two or more.
    const bool homes_control = bench.control >= 34u && bench.control <= 36u;
    // Control 40 holds the home's first quad off the rows until a row two runs on is its next (hold_of): its TRISC0
    // must stop on that row. Its runs are the reuse controls': the two whose stamps a launch keeps are then the first
    // run two on and the last. In a part step the held launch must match instead; control 66 is the hold of a part
    // step whose held quad's jobs are laid a whole step, and stops as control 40's at a whole step (hold_stops).
    const bool hold_control = bench.control == 40u || bench.control == 66u;
    // Control 44 turns the one-slot bit of one carrier's bench wave on each of four chain chips
    // (dsv41_pf_wave_bends): the tiles whose check reads it must fail their jobs, and no other.
    const bool wave_control = bench.control == 44u;
    // Control 45 lays the pipelined front's front credit's word ahead before the go (dsv41_pf_lay_credit).
    const bool fronts_control = dsv41_pf_fronts_control(bench.control);
    static_assert(reuse_passes - TT_DSV41_PF_WALK_SLOTS == 2u);
    // The dot members' controls, two passes each of one home.
    const bool dots_control = (bench.control >= 50u && bench.control <= 57u) || bench.control == 60u;
    // The dealer's start's controls, two passes each of one home: 58 holds a chain chip's dealer's start
    // of a walk's steps past the first until a request is open, 59 lays a request open before a launch's first step.
    const bool step_control = bench.control == 58u || bench.control == 59u;
    // The walk's controls, two passes each of one home and a walk's (their step is one past the first):
    // 41 leaves the teams' taken lines of the controls' chip as the step before left them (TT_DSV41_PF_DEAL_NO_TAKEN,
    // a switch in a served image, owed to the control image), 42 and 43 bend that chip's token table's header, by
    // host-laid words alone: another launch's nonce, and a step short of the walk's.
    const bool header_control = bench.control == 42u || bench.control == 43u;
    const bool walk_control = bench.control == 41u || header_control;
    // The source layer's controls, each of a launch that ends with a source layer.
    const bool source_control = dsv41_pf_source_control(bench.control);
    // The launch's scan's controls, whose launches stop at the home chip's dealer's gate: 69
    // leaves one owner's last top piece of every round unsent; 70 withholds one chain member's index q pieces, by its
    // line alone (no scanning chip named there), and the scanners whose quads its half holds wait at their q gate.
    const bool tops_control = bench.control == 69u || bench.control == 70u;
    // The part step's number's controls, whose launches stop at the home chip's dealer's gate.
    const bool part_control = bench.control == 64u || bench.control == 65u;
    // The group's control, of a group of two passes or more: the proxy's last cohort's last layer is made on the
    // hand-off of the cohort before's layer before (step_expected), so the launch must differ from it at every row of
    // that layer and at nothing before it. A launch that took a hand-off from the wrong cohort would match.
    const bool cohort_control = bench.control == dsv41_pf_cohort_control;
    // The cast's wait's control, of any passes, on a load too: its launches match.
    const bool cast_control = dsv41_pf_cast_control(bench.control);
    const uint32_t control_passes = bench.control == 0u    ? passes
                                    : bench.control <= 4u  ? 1u
                                    : bench.control <= 16u ? 2u
                                    : bench.control <= 20u ? reuse_passes
                                    : bench.control <= 28u ? 2u
                                    : dots_control         ? 2u
                                    : step_control         ? 2u
                                    : walk_control         ? 2u
                                    : homes_control        ? 1u
                                    : hold_control         ? reuse_passes
                                                           : passes;
    const bool copy_control = bench.control >= 25u && bench.control <= 28u;
    const size_t control_homes = bench.control == 0u || bench.control == 35u ? bench.homes.size()
                                 : homes_control                             ? 2u
                                                                             : 1u;
    if (bench.homes.size() != control_homes || (bench.control == 35u && bench.homes.size() < 2u)) {
        throw std::runtime_error("prefill pass: " + std::to_string(bench.homes.size()) + " home chips with control " +
                                 std::to_string(bench.control) +
                                 ": controls 1 to 28, 40, 44, 45, 50 to 59, 61 and 63 to 70 are of one home chip, 34 "
                                 "and 36 "
                                 "of two, "
                                 "35 of two or more");
    }
    if (bench.load) {
        dsv41_pf_require_on_load(bench);
        dsv41_pf_require_ids(bench);
    }
    if (bench.make != nullptr && !bench.load) {
        throw std::runtime_error("prefill make: a maker's launch runs on a load");
    }
    if (timed == 0u) {
        throw std::runtime_error("prefill pass: a line's launches are 1 or more");
    }
    if (chips != TT_EP32_CHIPS || home >= chips || (bench.control > 28u && bench.control < 34u && !bench.load) ||
        (bench.control > 36u && !hold_control && !wave_control && !fronts_control && !dots_control && !step_control &&
         !walk_control && !source_control && !part_control && !cohort_control && !cast_control && !tops_control) ||
        (cohort_control && (bench.group < 2u || passes < 2u)) ||
        ((bench.control == 58u || walk_control) && bench.steps < 2u) ||
        ((hold_control || wave_control || fronts_control || part_control) && bench.load) || passes == 0u ||
        passes > max_passes || passes > dsv41_bench_layers || passes != control_passes ||
        (dsv41_pf_host_picks(bench) && (passes < 2u || bench.control)) || (bench.hot && !dsv41_pf_picks_path.empty()) ||
        (copy_control && bench.heat.empty())) {
        throw std::runtime_error(
            "prefill pass: the run's home is a chip of the step's " + std::to_string(TT_EP32_CHIPS) +
            ", its passes 1 to " + std::to_string(max_passes) +
            ", its control 1 to 4 and 34 to 36 of one pass, 5 to 16, 21 to 28 and 50 to 59 of two "
            "(58 of a walk, --steps 2 or more), 41 to 43 of two and a walk, 61 and 63 of a "
            "launch that ends with a source layer, 64 and 65 of a part step, 67 of a group of two passes or more, 68 "
            "of any, 69 of a launch whose rows pass the select-all rule, or 17 to 20, 40 and 66 of " +
            std::to_string(reuse_passes) +
            ", its hot rows or its picks file (one of the two) of two passes or more and no control, its controls 25 "
            "to 28 with "
            "--heat, its controls 40, 44, 45 and 64 to 66 on no load (their launches stop or may, and "
            "the reset after takes the load)");
    }
    if (bench.unit_teams && (*bench.unit_teams == 0u || *bench.unit_teams > TT_DSV41_CHIP_EXPERTS || bench.control)) {
        throw std::runtime_error("prefill pass: a chain chip's unit teams are 1 to " +
                                 std::to_string(TT_DSV41_CHIP_EXPERTS) + " of them, with no control");
    }
    if (bench.unit_rows && bench.control) {
        throw std::runtime_error("prefill pass: the units' rows are given with no control");
    }
    const uint32_t dots = bench.dot_members;
    if (dots && (bench.unit_teams || bench.unit_rows || bench.load || !bench.heat.empty() || bench.steps > 1u ||
                 (bench.control && !dots_control))) {
        throw std::runtime_error("prefill pass: dot members are laid on the synthetic launch of 32-row units, with "
                                 "no --unit-teams (the option gives up team " +
                                 std::to_string(dsv41_pf_dot_team) +
                                 " itself), --unit-rows, --heat or load, of one step (a dot member's job has no "
                                 "step edge), and with no control but 50 to 57 and 60");
    }
    if (dots_control && dots != 1u) {
        throw std::runtime_error("prefill pass: control " + std::to_string(bench.control) +
                                 " is of a launch with --dot-members 1");
    }
    dsv41_prefill_launch_units(bench.unit_rows ? *bench.unit_rows : dsv41_built_lay.unit_rows);
    // Every chain chip's stage's table but the controls' chip's bend.
    Dsv41PfStageBend plain;
    plain.unit_teams = dots               ? dsv41_pf_dot_unit_teams
                       : bench.under      ? dsv41_pf_under_teams
                       : bench.unit_teams ? dsv41_pf_unit_teams(*bench.unit_teams)
                                          : dsv41_pf_all_teams;
    const std::vector<uint32_t> chains = dsv41_pf_chains(step, home);
    const bool planned = bench.standing != nullptr && bench.standing->planned.has_value();
    if (planned) {
        step = *bench.standing->planned;
    }
    for (size_t i = 0; !planned && i < chains.size() * places; ++i) {
        Dsv41MoePlan &plan = step.chips[step.block_chips[chains[i / places] * TT_DSV41_BLOCK_CHIPS + i % places]].plan;
        plan = dsv41_plan_dots(plan, users, dsv41_pf_all_teams, plain.unit_teams, dots);
        plan.repack_teams = bench.under ? dsv41_pf_all_teams & ~plain.unit_teams : 0u;
        plan.q_b_moves = bench.under ? dsv41_pf_under_moves(plan) : std::vector<std::pair<uint32_t, uint32_t>>{};
        dsv41_pf_require_under(plan, users, plain.unit_teams, bench.under);
    }
    if (bench.standing != nullptr && !planned) {
        bench.standing->planned = step;
    }
    if (bench.under) {
        std::printf(
            "prefill pass: the units under W + N: a chain chip's unit teams are 4, 5, 6, 7, 10 and 11 and its "
            "repackers lie on the other teams (teams 8 and 9's members 8 among them, their q_b jobs on teams "
            "10 and 11's last members); a team takes its lines of a pass once its chip's q_b jobs of the pass "
            "before are done, and a member's back jobs, phase B and reductions of that pass follow its units\n");
    }
    // With dot members the sites' dots are the FPU's (TT_DSV41_HC_DOT_PLANES): the model's plane blocks of every
    // place's slots, which the proxies take and the chains' chips are laid from. Control 54 leaves the proxies on a
    // summer's arithmetic, which no dot member runs; control 60 bends one lane of each row's sum of squares in them.
    dsv41_bench_hc_planes.clear();
    // A maker's launch runs no proxy: no row's x is read and no park made on the host.
    const bool proxied = bench.make == nullptr;
    for (size_t at = 0; dots && proxied && at < sources.sites.size() * TT_DSV41_SITES * places; ++at) {
        const std::vector<float> &slots =
            sources.sites[at / (TT_DSV41_SITES * places)].hc_slots[at / places % TT_DSV41_SITES][at % places];
        dsv41_bench_hc_planes.emplace(slots.data(), dsv41_hc_slot_plane_blocks(slots, TT_DSV41_HC_DOT_PLANES));
    }
    dsv41_bench_hc_fpu_model = dots && bench.control != 54u;
    dsv41_bench_hc_squares_bent = dots && bench.control == 60u;
    const std::vector<Dsv41PfLaunchHome> launch_homes = dsv41_pf_launch_homes(step, bench.homes, bench.positions);
    const size_t homes = launch_homes.size();
    // The launch's walk, and each home's compared step, its last.
    const Dsv41PfLaunchSteps walk{steps, passes, bench.group};
    // The launch's slots on a home chip: a run's slot is its number mod them.
    const uint32_t launch_slots = dsv41_pf_group_slots(walk.group);
    dsv41_pf_require_group(walk, bench, dsv41_bench_one_slot, !dsv41_pf_engram_text().empty(),
                           dsv41_pf_sourced(passes));
    dsv41_pf_require_positions_slots(dsv41_index_layers, walk.step_passes(), walk.group);
    dsv41_pf_require_walk_plain(walk, bench.control, dsv41_pf_host_picks(bench), dsv41_bench_one_slot,
                                !dsv41_pf_engram_text().empty() && !dsv41_pf_lookups);
    // The steps of the walk whose rows the launch runs: the proxy's and the laid inputs' (a group's cohorts each one).
    const uint32_t walk_steps = walk.walked();
    // The chains' step's passes, a home chip's step's runs: the sources' layers and schedule are laid for them
    // (run_dsv41_prefill_pass_bench), a member taking a pass's index layer by the pass.
    const uint32_t step_passes = walk.step_passes();
    std::vector<Dsv41PfLaunchHome> last_homes = launch_homes;
    for (Dsv41PfLaunchHome &of : last_homes) {
        dsv41_pf_require_walk(walk, of.position, of.rows);
        of.position = walk.last(of.position, of.rows);
    }
    if (homes > 1u) {
        std::printf("prefill pass, %zu home chips, their o's roads by the grid's routes: %s\n", homes,
                    dsv41_pf_o_roads_line(step, ports, launch_homes).c_str());
    }
    // Each chain's line. Control 36 lays the first home's second chain's at its first's first row: the lines must be
    // refused before anything is written.
    std::vector<Dsv41PfChainTo> chain_lines = dsv41_pf_chain_lines(launch_homes, chains);
    const size_t bent_chain = homes;
    if (bench.control == 36u) {
        chain_lines[bent_chain].first_row = chain_lines[0].first_row;
    }
    try {
        dsv41_pf_require_chain_lines(launch_homes, chain_lines);
    } catch (const std::runtime_error &refusal) {
        const std::string must = "home chip " + std::to_string(home) + "'s chains' lines' first rows are 2 (0, 0)";
        if (bench.control != 36u || std::string(refusal.what()).find(must) == std::string::npos) {
            throw;
        }
        std::printf("prefill pass, control 36 (the line of the chain in block %u laid at the first row of the chain in "
                    "block %u, both home chip %zu's): the lines are refused before anything is written: %s, as it "
                    "must\n",
                    chains[bent_chain], chains[0], home, refusal.what());
        return;
    }
    if (bench.control == 36u) {
        throw std::runtime_error("prefill pass: control 36's chain lines were not refused");
    }
    const uint32_t slots = walk.slots();
    // Whether the compared step's run k's slot still holds it at the launch's end: no later run took it again.
    const auto kept = [&](uint32_t k) { return walk.kept(k); };
    // A layer's lines are of the runs the chains' summers' stamps still hold; its E and C are after the layer
    // before's last site, so the first of those runs has them only as the launch's first, from the go: a walk's last
    // step's first run has none, its pass wrote over the step before's last site's stamps.
    uint32_t first_stamped = 0u;
    while (first_stamped < passes && walk.chain_pass(first_stamped) < dsv41_pf_first_stamped(step_passes)) {
        ++first_stamped;
    }
    // In a group the site before a layer's E is the pass before's in time, another cohort's (cohort_before): a
    // cohort's start has none.
    const auto cycled = [&](uint32_t k) {
        return walk.group > 1u ? k != 0u && walk.chain_pass(k) > dsv41_pf_first_stamped(step_passes)
                               : k > first_stamped || (first_stamped == 0u && !walk.looped());
    };
    // The synthetic bench's own of each home (Dsv41PfBenchHome), by the home's place in the launch's.
    std::vector<Dsv41PfBenchHome> bench_homes(homes);
    for (size_t h = 0; h < homes; ++h) {
        bench_homes[h].q_dram = dsv41_pf_home_q_dram(step, last_homes[h], walk.runs(), walk.group);
        bench_homes[h].last_rows = dsv41_pf_last_rows(bench, last_homes[h].position, launch_homes[h].rows);
    }
    // The controls' home's words.
    const uint32_t position = launch_homes[0].position, rows = launch_homes[0].rows;
    // The launch's sources' caches' stride on a home chip: that of the stream its steps end, a cache's start where it
    // makes no entry.
    if (bench.entries_dram && !bench.state) {
        throw std::runtime_error("prefill pass: --entries dram is a launch's from a laid state (--state-in): the "
                                 "DRAM form reads whole rows of selections");
    }
    if (bench.state_left && (bench.make == nullptr || !bench.state || !bench.entries_dram || !bench.scan_device)) {
        throw std::runtime_error("prefill pass: a turn from a state left on the chips is a maker's, behind a launch "
                                 "from a state with its entries in DRAM and its own scans");
    }
    if (bench.scan_device && (!bench.state || position % TT_DSV41_PF_JOB_ROWS)) {
        throw std::runtime_error("prefill pass: --scan device is a launch's from a laid state (--state-in) that ends "
                                 "at a multiple of " +
                                 std::to_string(TT_DSV41_PF_JOB_ROWS) +
                                 " positions (the scan's quads are the stream's), not one from position " +
                                 std::to_string(position));
    }
    if (bench.scan_device && position < TT_DSV41_PF_Q_ROWS) {
        throw std::runtime_error("prefill pass: --scan device is a launch's from a laid state of " +
                                 std::to_string(TT_DSV41_PF_Q_ROWS) +
                                 " positions or more, a cold launch's most: a launch from a state under them does "
                                 "not end (its prompt is one launch's from position 0), and this one is from "
                                 "position " +
                                 std::to_string(position));
    }
    const uint32_t cache_stride = dsv41_pf_sourced(passes) && !bench.entries_dram
                                      ? dsv41_pf_cache_stride(position + walk_steps * rows)
                                      : TT_DSV41_PF_START_ENTRIES;
    // The launch's source run: none where every pass is a window layer.
    const std::optional<Dsv41PfSourceLay> source = dsv41_pf_source_lay(passes, cache_stride);
    // Every source run of the launch, the first that one.
    const std::vector<Dsv41PfSourceLay> lays = dsv41_pf_source_lays(passes, cache_stride, !bench.entries_dram);
    if (bench.state) {
        dsv41_pf_require_state(*bench.state, lays, passes, bench.load->tokens);
    }
    const auto lay_of = [&](uint32_t run) {
        return std::find_if(lays.begin(), lays.end(), [&](const Dsv41PfSourceLay &lay) { return lay.run == run; });
    };
    if (source) {
        dsv41_pf_require_source(bench, *source, lays, position, rows,
                                (walk_steps - 1u) * rows + bench_homes[0].last_rows);
    }
    for (size_t h = 0; h < homes; ++h) {
        dsv41_pf_require_part(bench, launch_homes[h].rows, bench_homes[h].last_rows, source.has_value());
    }
    // The controls' home's last step's rows.
    const uint32_t last_rows = bench_homes[0].last_rows;
    if (bench.q_pace_ns.value_or(0u)) {
        std::printf("prefill pass: the chains' q sends are held by their rows' place in the layer's deal order at %u "
                    "ns a row, each repacker tile from its own stamp of the layer\n",
                    *bench.q_pace_ns);
    }
    // Whether the hold's held launch must stop: control 40's at a whole step, and control 66's.
    const bool hold_stops = bench.control == 66u || (bench.control == 40u && last_rows == rows);
    if (source_control && (!source || bench.load || source->run + 1u != passes)) {
        throw std::runtime_error("prefill pass: control " + std::to_string(bench.control) +
                                 " is of a launch that ends with a source layer on the synthetic sources (--position "
                                 "0 --passes 3 --model-schedule 1)");
    }
    std::vector<size_t> chain_chips;
    for (uint32_t block : chains) {
        for (uint32_t p = 0; p < places; ++p) {
            chain_chips.push_back(step.block_chips[block * TT_DSV41_BLOCK_CHIPS + p]);
        }
    }
    const Dsv41PfWaveBends wave_bends = wave_control ? dsv41_pf_wave_bends(step, chain_chips) : Dsv41PfWaveBends{};
    // The plan's text is said once a server: a make behind its first is of the plan the first said.
    if (!planned) {
        std::printf(
            "prefill pass, chain chip %zu's members by role and team as the plan lays them, %u users a chip:\n%s",
            chain_chips[0], users, dsv41_pf_roles_lines(step.chips[chain_chips[0]].plan, users).c_str());
        std::printf(
            "prefill pass, the chain's window jobs, reducers and summers on dense teams of their own, by the plan's "
            "rules as they stand (need of room):\n");
        for (const auto &[dense, halves] :
             {std::pair{6u, 2u}, std::pair{8u, 2u}, std::pair{6u, 1u}, std::pair{8u, 1u}}) {
            std::printf("%s", dsv41_pf_dense_fit(step.chips[chain_chips[0]].plan, users, dense, halves).c_str());
        }
    }
    const double mhz = step.chips[home].mhz;
    // A launch of one pass streams no expert; of two, at 130% of the DRAM floor (decode's launches ask 95%) and
    // with no late half: every team at the fair rate. A team's units come back to back here, a unit's own
    // work is most of its fair time, and a late team's last strips, fed at twice the fair rate, end past it.
    // Measured, the whole step at two passes, 9 launches a pace: 2.365
    // us a home row at 95, 2.323 at 130, 2.319 at 200, q_a/kv's job 33 to 34 us at each; on the real-weight load,
    // 6 launches a side: 2.503 at 95, 2.475 at 130, the second layer's E 1,297 to 1,235 us, q_a/kv's job 41.5
    // and 42.0 us. A walk's is a loop of its steps.
    constexpr uint32_t no_stagger = 256u, stream_pace = 130u;
    Dsv41MoeLaunch chain_launch{step_passes, 1u,   3u,    passes > 1u ? dsv41_pass_cycles(stream_pace, mhz) : 0u,
                                no_stagger,  true, false, Dsv41Landing::owners};
    // A server's standing launch: the make is its first where none stands or the one that stands has too few steps
    // left, which ends here, before anything of the make is written.
    Dsv41PfStanding *const standing = bench.standing;
    if (standing != nullptr && (bench.make == nullptr || homes != 1u || bench.control || bench.pause_ms ||
                                walk.group != 1u || dsv41_prefill_image().lay != dsv41_built_lay ||
                                steps > standing->bound || standing->bound > dsv41_pf_standing_bound(step_passes))) {
        throw std::runtime_error("prefill pass: a standing launch takes a maker's makes on one home chip of the "
                                 "32-row image, each of its bound's steps at most, a bound of " +
                                 std::to_string(dsv41_pf_standing_bound(step_passes)) + " steps at most");
    }
    if (standing != nullptr && standing->up && standing->steps + steps > standing->bound) {
        dsv41_pf_standing_end(api, step, *standing);
    }
    // The make is behind its standing launch's first: its chains wait at its first step and its home tiles for it.
    const bool joins = standing != nullptr && standing->up;
    const Ep32TilesWait waiting(standing != nullptr ? &standing->waiting : nullptr);
    // The chains loop over a walk's steps, or to a standing launch's bound, held behind each make's last step.
    const bool chain_loops = walk.looped() || standing != nullptr;
    chain_launch.loop_steps = standing != nullptr ? standing->bound : walk.looped() ? steps : 0u;
    chain_launch.loop_free = chain_loops;
    chain_launch.loop_hold = standing != nullptr ? steps : bench.pause_ms ? 1u : 0u;
    if (bench.pause_ms && (!walk.looped() || bench.control || dsv41_prefill_image().lay != dsv41_built_lay)) {
        throw std::runtime_error("prefill pass: --pause-ms holds a walk's steps past the first (--steps 2 or more) "
                                 "on the 32-row image, whose looping tiles hold, with no control");
    }
    if (chain_loops) {
        dsv41_pf_require_loop_ends(dsv41_launch_ends(chain_launch));
        (void)dsv41_loop_nonce(chain_launch.loop_steps);
    }
    // A make behind its standing launch's first loads no chain chip: the first proved the chips' plans.
    for (size_t i = 0; chain_loops && !joins && i < chain_chips.size(); ++i) {
        dsv41_pf_require_holders(chain_chips[i], dsv41_shared_roles(step.chips[chain_chips[i]].plan, users), shape);
    }
    // A walk's step edge: the chains' chips', each chip's members and owners its looping workers.
    const Dsv41PfEdge edge =
        chain_loops ? dsv41_pf_edge(chips, chain_chips, [&](size_t chip) { return dsv41_edge_tiles(step, chip); })
                    : Dsv41PfEdge{0u, 0u, {}};
    // A stopped walk's edges (dsv41_edge_report), a launch of one step's none.
    const auto edge_waits = [&] {
        return chain_loops ? dsv41_edge_report(api, step, edge.mask, edge.target,
                                               [&](size_t chip, uint32_t slot) { return edge.loops(chip, slot); })
                           : std::string();
    };
    std::mt19937 random(2028u + users);
    Ep32Normal normal(random, 1.0f / 16.0f);
    // A make behind its standing launch's first loads no chain chip and reads no x.
    std::vector<uint16_t> x(joins ? 0u : chips * users * TT_DSV41_DIM);
    dsv41_random_rows(normal, x);
    // A synthetic walk's later steps' rows: a random x of its own a step.
    std::vector<std::vector<uint16_t>> later_x;
    for (uint32_t s = 1; !bench.load && s < walk_steps; ++s) {
        later_x.emplace_back(x.size());
        dsv41_random_rows(normal, later_x.back());
    }
    // On a load the rows' x are their tokens' embedding rows as the load holds them, read by the chains' summers from
    // the tokens in the rows' users' lines.
    // The rows' x of the prompt's step from position `first`: a row's token's embedding row, or its image's row.
    const auto step_x = [&](uint32_t first) {
        const std::vector<uint32_t> &prompt = bench.load->tokens;
        std::vector<uint16_t> of = x;
        host_parallel(rows, [&](size_t r) {
            const size_t g = dsv41_pf_chain_user(step, chains, uint32_t(r)),
                         p = std::min<size_t>(first + r, prompt.size() - 1u);
            const uint16_t *image = dsv41_pf_image_row(bench, p);
            const std::vector<uint16_t> row =
                image ? std::vector<uint16_t>(image, image + TT_DSV41_DIM) : sources.embedding(prompt[p]);
            std::copy(row.begin(), row.end(), of.begin() + ptrdiff_t(g * TT_DSV41_DIM));
        });
        return of;
    };
    // The prompt as the chips take it: with images, the launch's image words as staged ids, and their rows.
    std::vector<const uint16_t *> staged_rows;
    const std::vector<uint32_t> staged_tokens = bench.load && dsv41_pf_images(bench)
                                                    ? dsv41_pf_staged_tokens(bench, position, staged_rows)
                                                    : std::vector<uint32_t>{};
    const std::vector<uint32_t> *chip_tokens = !bench.load              ? nullptr
                                               : dsv41_pf_images(bench) ? &staged_tokens
                                                                        : &bench.load->tokens;
    make_lap("plans");
    if (bench.load) {
        dsv41_bench_tokens = dsv41_pf_row_tokens(step, chains, *chip_tokens, position, rows);
    }
    if (bench.load && proxied) {
        x = step_x(position);
    }
    // A launch on a load that adds: the proxy's rows' keys and values are the host's, of the prompt's ids, a step's
    // at a time: the launch's first here, the others as the proxy reaches them (step_expected), the steps before a
    // launch from a later position among them.
    const bool adds = bench.load && !dsv41_pf_engram_text().empty();
    const auto step_park = [&](uint32_t first) {
        return dsv41_pf_prompt_park(sources, bench.load->tokens, first, dsv41_pf_chain_users(step, chains, rows),
                                    chips * users);
    };
    dsv41_pf_park = adds && proxied ? step_park(position) : Dsv41PfPark{};
    // A walk's step s: its rows' x, and its tokens by global row and by chain in block row order (the token tables').
    const auto walk_x = [&](uint32_t s) {
        return s == 0u ? x : bench.load ? step_x(position + s * rows) : later_x[s - 1u];
    };
    // A group's cohorts' too: a cohort past the first takes its tokens from the table (pf_start_tokens).
    std::vector<std::vector<uint32_t>> step_tokens;
    const bool tabled = walk_steps > 1u || bench.standing != nullptr;
    std::vector<std::vector<std::vector<uint32_t>>> chain_tokens(tabled ? chain_lines.size() : 0u);
    for (uint32_t s = 0; tabled && s < walk_steps; ++s) {
        step_tokens.push_back(bench.load ? dsv41_pf_row_tokens(step, chains, *chip_tokens, position + s * rows, rows)
                                         : dsv41_pf_synthetic_tokens(x.size() / TT_DSV41_DIM, s));
        for (size_t c = 0; c < chain_lines.size(); ++c) {
            chain_tokens[c].push_back(dsv41_pf_chain_tokens(step, launch_homes[chain_lines[c].home].chains,
                                                            chain_lines[c].first_row, step_tokens[s]));
        }
    }
    // A two-pass launch's FFN half: the routers' own routes under the launch's places, or --hot's or --picks'
    // picks.
    const bool routes = passes > 1u && !dsv41_pf_host_picks(bench);
    if (routes && sources.embedding && !bench.load) {
        throw std::runtime_error("prefill pass: the launch's places hold experts as copies on the chains' chips, laid "
                                 "from synthetic weights alone: a real-weight prefill load is not built");
    }
    // The controls' owner: that of a row of the first chain's last router section, whose x_attn no wo_a lands over
    // (check_dsv41_attn_row), and its chip, the controls' chip.
    const uint32_t pick_row = shape.block_rows - 27u;
    const Dsv41RowHome pick_home = dsv41_row_home(shape, pick_row);
    const size_t pick_chip = step.block_chips[chains[0] * TT_DSV41_BLOCK_CHIPS + pick_home.place];
    // The source layer's controls' job, the controls' chip's last of the run, and its bend on that chip's lay.
    const uint32_t bent_job =
        source_control ? dsv41_pf_chip_last_job(step, launch_homes[0].chains, pick_chip, rows) : 0u;
    const uint32_t bent_user =
        dsv41_pf_chain_home(launch_homes[0].chains, bent_job * TT_DSV41_PF_JOB_ROWS).row / shape.user_rows;
    const Dsv41PfCompressBend compress_bend =
        source_control ? Dsv41PfCompressBend{bench.control, pick_chip, bent_user} : Dsv41PfCompressBend{};
    const size_t next_chip =
        step.block_chips[chains[0] * TT_DSV41_BLOCK_CHIPS + (pick_home.place + 1u) % TT_DSV41_BLOCK_CHIPS];
    // The load's proof of a chain chip's dot members (dsv41_require_dot_members), every chip's before anything is
    // written: against the summers the load lays, a plan's, and the unit teams the chip's stage is given.
    const auto dots_proved = [&](size_t chip, const Dsv41MoePlan &summed, uint32_t unit_teams) {
        Dsv41Forward forward;
        forward.users = users;
        forward.summers = dsv41_summers(summed, users);
        dsv41_require_dot_members(chip, step.chips[chip].plan, forward, unit_teams);
    };
    // Control 55: the controls' chip's proof given the summers of the plan without dot members, where its dot member
    // sums rows, and then every team a unit team; each must be refused by name.
    const auto dots_refused = [&](const Dsv41MoePlan &summed, uint32_t unit_teams, const std::string &must) {
        try {
            dots_proved(pick_chip, summed, unit_teams);
        } catch (const std::runtime_error &refusal) {
            if (std::string(refusal.what()).find(must) == std::string::npos) {
                throw;
            }
            return std::string(refusal.what());
        }
        throw std::runtime_error("prefill pass: control 55's load was not refused (\"" + must + "\")");
    };
    if (bench.control == 55u) {
        const std::string as_summer = dots_refused(laid.chips[pick_chip].plan, plain.unit_teams, "is summer");
        const std::string as_unit = dots_refused(step.chips[pick_chip].plan, dsv41_pf_all_teams, "runs units");
        std::printf("prefill pass, control 55 (a dot job on a tile that sums rows, then on one whose team runs "
                    "units): the load is refused before anything is written: %s; and: %s, as it must\n",
                    as_summer.c_str(), as_unit.c_str());
        return;
    }
    for (size_t i = 0; !joins && i < chains.size() * places; ++i) {
        const size_t chip = step.block_chips[chains[i / places] * TT_DSV41_BLOCK_CHIPS + i % places];
        dots_proved(chip, step.chips[chip].plan, plain.unit_teams);
    }
    // The dot members' controls' bends, on the controls' chip's dot member and its first piece (block rows 0 to 31
    // of the first chain): 50's row is one of them.
    constexpr uint32_t bent_dot_row = 5u;
    Dsv41HcDotBend dot_bend;
    dot_bend.row = bench.control == 50u ? bent_dot_row + 1u : 0u;
    dot_bend.job = bench.control == 51u   ? TT_DSV41_HC_DOT_NO_WAIT
                   : bench.control == 52u ? TT_DSV41_HC_DOT_EXCHANGE
                   : bench.control == 53u ? TT_DSV41_HC_DOT_BUFFER
                   : bench.control == 56u ? TT_DSV41_HC_DOT_NO_TEAM_CAST
                   : bench.control == 57u ? TT_DSV41_HC_DOT_NO_FREE
                                          : TT_DSV41_HC_DOT_PLAIN;
    // The first site the launch's summers flag, and the rows whose partials controls 51 and 53 bend there.
    const uint32_t first_site = dsv41_first_ffn(dsv41_bench_step_ends);
    std::vector<uint32_t> dot_piece_rows(TT_DSV41_HC_PIECE_ROWS);
    std::iota(dot_piece_rows.begin(), dot_piece_rows.end(), 0u);
    // The buckets a chain chip's load holds, the bench's word: with --heat none, without it module 0's. Control 28's
    // placement is that of chips with none where the controls' chip's load holds one.
    // On a load each chip's are its load's, and the placement the load's plan's.
    if (bench.load && bench.load->chain_chips != chain_chips) {
        throw std::runtime_error("prefill pass: home chip " + std::to_string(home) +
                                 " is no home of the load, or its chains' chips are not the load's chain chips in "
                                 "run order");
    }
    const std::vector<uint32_t> buckets =
        bench.load ? bench.load->buckets : std::vector<uint32_t>(chain_chips.size(), bench.heat.empty() ? 1u : 0u);
    std::vector<uint32_t> loaded = buckets;
    loaded[pick_home.place] = bench.control == 28u ? 1u : loaded[pick_home.place];
    // The owners route the rows the last pass leaves too, by the table of the layer after it.
    Dsv41PfPlacement placement =
        bench.load ? dsv41_pf_load_placement(sources, *bench.load, passes + 1u)
                   : dsv41_pf_placement(
                         chain_chips, dsv41_pf_block_chips(step, home),
                         std::vector<uint32_t>(chain_chips.size(), dsv41_pf_chip_copies(buckets.front())), passes + 1u,
                         bench.heat.empty() ? std::vector<std::vector<uint32_t>>{} : dsv41_pf_bench_heat(bench.heat));
    // Control 29's row's line holds the id after its token's: the proxy's row is the prompt's.
    if (bench.control == 29u) {
        uint32_t &token = dsv41_bench_tokens[dsv41_pf_chain_user(step, chains, pick_row)];
        token = (token + 1u) % dsv41_dram_vocab;
    }
    // Control 25's placement: the rows of the controls' chip's own experts go to the next chip's teams' lanes, which
    // hold the same synthetic strips, so that chip's first units, its teams' first lines, are its copies'.
    for (uint32_t i = 0; bench.control == 25u && i < chains.size() * TT_DSV41_CHIP_EXPERTS; ++i) {
        const uint32_t t = i % TT_DSV41_CHIP_EXPERTS, e = uint32_t(pick_chip) * TT_DSV41_CHIP_EXPERTS + t;
        uint16_t &slot = placement.placed[1u][i / TT_DSV41_CHIP_EXPERTS][e];
        slot = slot == dsv41_pf_home_slot(e) ? uint16_t(dsv41_pf_slot(uint32_t(next_chip), t)) : slot;
    }
    const uint32_t ffn_first = dsv41_places_slot(sources, 1u);
    for (uint32_t layer = 1; layer <= passes; ++layer) {
        if (dsv41_pass_slot(dsv41_bench_slot, layer, 1u) != ffn_first + layer - 1u) {
            throw std::runtime_error("prefill pass: the launch's FFN layers' slots are not consecutive from " +
                                     std::to_string(ffn_first));
        }
    }
    // The copies the bench lays; none on a load, which holds its lanes.
    std::vector<std::vector<Dsv41PfCopy>> copies;
    try {
        for (uint32_t at = 0; !bench.load && at < chain_chips.size(); ++at) {
            copies.push_back(dsv41_pf_launch_copies(sources, placement, chain_chips[at], at, loaded[at], passes));
        }
    } catch (const std::runtime_error &refusal) {
        const std::string must = "chip " + std::to_string(pick_chip) + " holds 1 Engram buckets and so " +
                                 std::to_string(TT_DSV41_MOE_BASES) +
                                 " held experts: it has no lanes for held expert " + std::to_string(TT_DSV41_MOE_BASES);
        if (bench.control != 28u || std::string(refusal.what()).find(must) == std::string::npos) {
            throw;
        }
        std::printf("prefill pass, control 28 (chip %zu's load holds an Engram bucket and the launch's placement gives "
                    "it the copies of a chip with none): its lay is refused before anything is written: %s, as it "
                    "must\n",
                    pick_chip, refusal.what());
        return;
    }
    if (bench.control == 28u) {
        throw std::runtime_error("prefill pass: control 28's lay was not refused");
    }
    const std::array<uint32_t, 4> owners = dsv41_pf_owners(chain_chips);
    dsv41_picks = bench.hot ? dsv41_pf_hot_picks(step, chains, bench.hot)
                  : !dsv41_pf_picks_path.empty()
                      ? dsv41_pf_file_picks(step, chains, placement, dsv41_pf_picks_path, passes)
                      : Dsv41Picks{};
    // A pass's layer on a home chip: its merges' sinks, the proxies' pass of the home's stream on its own chains and
    // its ring below and after the run.
    std::vector<std::vector<uint32_t>> sinks;
    for (uint32_t pass = 0; pass < passes; ++pass) {
        sinks.push_back(!proxied     ? std::vector<uint32_t>{}
                        : bench.load ? sources.tables.at(pass).sinks
                                     : dsv41_sinks(2u + pass));
    }
    // The proxies' passes of home `of`'s stream's step of the rows `rows_x` from position `from`, its first `are`
    // the rows that are rows, each layer's entries below the run those of `earlier`, the step before's passes;
    // without it the bench's stream's. `crossed` (the group's control): the last pass's FFN half takes what the step
    // before's pass before leaves, another cohort's hand-off. On a load that adds the park is the step's.
    const auto step_expected = [&](const Dsv41PfLaunchHome &of, const std::vector<uint16_t> &rows_x, uint32_t from,
                                   uint32_t are, const std::vector<Dsv41PfPassExpected> *earlier, bool crossed) {
        if (adds && dsv41_pf_park.first != from) {
            dsv41_pf_park = step_park(from);
        }
        dsv41_pf_step_images.assign(dsv41_pf_images(bench) ? are : 0u, 0u);
        for (size_t r = 0; r < dsv41_pf_step_images.size(); ++r) {
            dsv41_pf_step_images[r] = dsv41_pf_image_row(bench, from + r) != nullptr;
        }
        std::vector<Dsv41PfPassExpected> made;
        made.reserve(passes);
        for (uint32_t pass = 0; pass < passes; ++pass) {
            // The start pass has no FFN layer before it, so no placement.
            const std::vector<std::vector<uint16_t>> placed =
                routes && pass ? dsv41_pf_home_chains_of(placement.placed[pass], chains, of)
                               : std::vector<std::vector<uint16_t>>{};
            const Dsv41PfPassExpected *before = pass == 0u                       ? nullptr
                                                : crossed && pass + 1u == passes ? &(*earlier)[pass - 1u]
                                                                                 : &made[pass - 1u];
            made.push_back(dsv41_pf_pass_expected(sources, step, of.chains, rows_x, from, are, sinks[pass], pass,
                                                  before, routes ? &placed : nullptr,
                                                  earlier ? &(*earlier)[pass] : nullptr, !bench.entries_dram));
        }
        return made;
    };
    // A maker's passes of a step of `step_rows` rows from position `from` in their place: the lists alone
    // (dsv41_pf_pass_listed), over `earlier`, a laid state's passes below the launch.
    const auto step_listed = [&](uint32_t step_rows, uint32_t from, uint32_t are,
                                 const std::vector<Dsv41PfPassExpected> *earlier) {
        std::vector<Dsv41PfPassExpected> listed;
        listed.reserve(passes);
        for (uint32_t pass = 0; pass < passes; ++pass) {
            listed.push_back(dsv41_pf_pass_listed(from, step_rows, are, pass, pass ? &listed[pass - 1u] : nullptr,
                                                  earlier ? &(*earlier)[pass] : nullptr));
        }
        return listed;
    };
    for (size_t h = 0; h < homes; ++h) {
        const Dsv41PfLaunchHome &of = launch_homes[h];
        Dsv41PfBenchHome &b = bench_homes[h];
        // On a load a run past position 0 is a step of a prompt's walk: the proxy walks the steps before it, each
        // layer's ring carried, and the launch's rings below the run are the proxy's. From a laid state the steps
        // before are the state's.
        std::vector<Dsv41PfPassExpected> walked;
        for (uint32_t from = 0; bench.load && !bench.state && from < of.position; from += of.rows) {
            walked = step_expected(of, step_x(from), from, of.rows, from ? &walked : nullptr, false);
        }
        if (bench.state) {
            walked = dsv41_pf_state_passes(*bench.state, lays, !proxied, bench.state_left);
        }
        // The launch's step s's rows that are rows: a step's, and its last step's own.
        const auto are = [&](uint32_t s) { return dsv41_pf_step_rows(s, walk_steps, of.rows, b.last_rows); };
        const std::vector<Dsv41PfPassExpected> *below = walked.empty() ? nullptr : &walked;
        b.expected = proxied ? step_expected(of, x, of.position, are(0u), below, false)
                             : step_listed(of.rows, of.position, are(0u), below);
        dsv41_pf_streams_add(b.streams_out, b.expected.back(), are(0u));
        dsv41_pf_row_selections(b.selections, 0u, b.expected, dsv41_pf_select_layer(bench));
        if (dsv41_pf_scans(bench)) {
            dsv41_pf_scan_users_add(b.scan_users, dsv41_pf_select_layer(bench), of.position, of.position, are(0u),
                                    b.expected, !proxied);
        }
        // A state left on the chips holds its rings below the run (Dsv41PfHomeRun rings_left): none is made.
        for (uint32_t pass = 0; pass < passes; ++pass) {
            b.rings.push_back(bench.state_left ? std::vector<uint8_t>{}
                                               : dsv41_pf_ring_below(b.expected[pass].strip, of.position));
        }
        // A walk's steps past its first, each layer's ring carried from the step before: the last is the one compared,
        // and the one before it is kept for the run of it a home chip's other slot may still hold. Every step's
        // routes are kept, for the check of the units by step.
        for (uint32_t s = 1; s < walk_steps; ++s) {
            b.walked_picks.emplace_back();
            for (const Dsv41PfPassExpected &pass : b.expected) {
                b.walked_picks.back().push_back(pass.picked);
            }
            std::vector<Dsv41PfPassExpected> next =
                proxied ? step_expected(of, walk_x(s), of.position + s * of.rows, are(s), &b.expected,
                                        cohort_control && s + 1u == walk_steps)
                        : step_listed(of.rows, of.position + s * of.rows, are(s), nullptr);
            dsv41_pf_streams_add(b.streams_out, next.back(), are(s));
            dsv41_pf_row_selections(b.selections, s, next, dsv41_pf_select_layer(bench));
            dsv41_pf_scan_users_add(b.scan_users, dsv41_pf_select_layer(bench), of.position, of.position + s * of.rows,
                                    are(s), next, !proxied);
            b.before = std::move(b.expected);
            b.expected = std::move(next);
        }
        for (uint32_t pass = 0; proxied && pass < passes; ++pass) {
            b.rings_after.push_back(
                dsv41_pf_ring_bytes(b.expected[pass].strip, last_homes[h].position + b.last_rows - 1u));
        }
    }
    const std::vector<Dsv41PfPassExpected> &expected = bench_homes[0].expected;
    // The launch's scans, of a home whose rows pass the select-all rule (dsv41_pf_plan_scans).
    std::vector<Dsv41PfScanPlan> scans;
    const Dsv41PfPassExpected &last = expected.back();
    if (!dsv41_pf_streams_out.empty()) {
        dsv41_pf_write_streams(dsv41_pf_streams_out, bench_homes[0].streams_out);
    }
    // Each FFN layer's rows' picks by the launch's chains, and its rows of each held expert on a chip, the proxy's
    // (dsv41_pf_park_rows): what its park holds.
    std::vector<std::vector<uint16_t>> launch_picks(passes);
    std::vector<std::map<size_t, std::array<uint16_t, TT_DSV41_PF_HELD>>> park_rows(1u);
    const auto picked_by_chains =
        [&](const std::function<const std::vector<uint16_t> &(const Dsv41PfBenchHome &)> &of) {
            std::vector<const std::vector<uint16_t> *> homes_picks;
            for (const Dsv41PfBenchHome &b : bench_homes) {
                homes_picks.push_back(&of(b));
            }
            return dsv41_pf_launch_picked(chain_lines, homes_picks);
        };
    make_lap("rows");
    for (uint32_t k = 1; proxied && k < passes; ++k) {
        launch_picks[k] = picked_by_chains(
            [&](const Dsv41PfBenchHome &b) -> const std::vector<uint16_t> & { return b.expected[k].picked; });
        park_rows.push_back(dsv41_pf_park_rows(launch_picks[k]));
    }
    // A walk's parks by step, [step][layer][chip]: each step's proxy's routes, the last step's `park_rows`.
    std::vector<decltype(park_rows)> step_parks;
    for (uint32_t s = 0; proxied && s + 1u < walk_steps; ++s) {
        step_parks.emplace_back(1u);
        for (uint32_t k = 1; k < passes; ++k) {
            step_parks.back().push_back(dsv41_pf_park_rows(picked_by_chains(
                [&](const Dsv41PfBenchHome &b) -> const std::vector<uint16_t> & { return b.walked_picks[s][k]; })));
        }
    }
    step_parks.push_back(park_rows);
    // The copies' controls' held expert of the controls' chip: of those past decode's bases the one with the most
    // rows of layer 1. Controls 25 and 26 lay its base as another copy's, whose expert's synthetic strips are not its
    // own's; control 27 lays its strips from the layer before.
    uint32_t bent_held = TT_DSV41_PF_HELD, bent_from = TT_DSV41_PF_HELD;
    if (copy_control) {
        const std::array<uint16_t, TT_DSV41_PF_HELD> &of = park_rows[1u][pick_chip];
        const std::vector<uint16_t> &experts = placement.copies[1u][pick_home.place];
        bent_held = uint32_t(std::max_element(of.begin() + TT_DSV41_MOE_BASES, of.end()) - of.begin());
        for (uint32_t h = TT_DSV41_CHIP_EXPERTS + uint32_t(experts.size());
             of[bent_held] != 0u && h-- > TT_DSV41_CHIP_EXPERTS;) {
            const bool apart = experts[h - TT_DSV41_CHIP_EXPERTS] % TT_DSV41_CHIP_EXPERTS !=
                               experts[bent_held - TT_DSV41_CHIP_EXPERTS] % TT_DSV41_CHIP_EXPERTS;
            bent_from = apart ? h : bent_from;
        }
        if (of[bent_held] == 0u || bent_from == TT_DSV41_PF_HELD) {
            throw std::runtime_error("prefill pass: control " + std::to_string(bench.control) +
                                     " needs a copy of chip " + std::to_string(pick_chip) +
                                     " past decode's bases with rows of layer 1, and another copy there whose "
                                     "synthetic strips are not its own's");
        }
    }
    // Control 30's, on a load: of the controls' chip's lanes the one with the most rows of layer 1, its base laid as
    // another lane's, which holds another expert's strips.
    const bool lane_control = bench.control == 30u;
    if (lane_control) {
        const std::array<uint16_t, TT_DSV41_PF_HELD> &of = park_rows[1u][pick_chip];
        const auto first = of.begin() + TT_DSV41_CHIP_EXPERTS;
        const auto most = std::max_element(first, first + ptrdiff_t(placement.copies[1u][pick_home.place].size()));
        bent_held = uint32_t(most - of.begin());
        bent_from = TT_DSV41_CHIP_EXPERTS + (most == first ? 1u : 0u);
        if (*most == 0u) {
            throw std::runtime_error("prefill pass: control 30 needs a lane of chip " + std::to_string(pick_chip) +
                                     " with rows of layer 1");
        }
    }

    // The routers' biases of an image's rows, pass 1's to the launch's last's, where a launch with one lays them.
    std::vector<std::vector<float>> bias_vl;
    for (uint32_t pass = 1; !staged_rows.empty() && !dsv41_pf_bias_vl_laid && pass <= passes; ++pass) {
        bias_vl.push_back(dsv41_share_router_bias_vl(bench.load->shares, dsv41_places_slot(sources, pass)));
        // The router behind the launch's last pass routes no row of it.
        const bool none = bias_vl.back().empty() && pass == passes;
        if (!none && bias_vl.back().size() * 4u != dsv41_dram_table_bytes[dsv41_dram_router_bias]) {
            throw std::runtime_error(
                "prefill pass: the shares hold no bias of an image's rows for the router of pass " +
                std::to_string(pass) + " (router_bias_vl.f32)");
        }
    }
    // The chains' chips. On a load nothing of the weights is written: each chain's schedule's words alone, the load
    // holding both RoPE tables whole.
    dsv41_pf_parallel(bench.load ? chain_chips.size() : 0u, [&](size_t i) {
        const size_t chip = chain_chips[i];
        const Dsv41PfChainTo &to = chain_lines[i / places];
        dsv41_pf_require_launch_write(chip, false, dsv41_rope_dram_addr + TT_DSV41_ROPE_USERS_AT,
                                      TT_DSV41_SCHEDULE_BYTES - TT_DSV41_ROPE_USERS_AT);
        dsv41_write_schedule_words(
            api, step, chip, users,
            dsv41_pf_chain_positions(launch_homes[to.home].position, to.first_row / shape.block_rows));
        // The routers' biases of an image's rows, every FFN layer's on every channel, once a process: nothing else
        // writes them, and a launch of text reads none.
        for (uint32_t at = 0; at < bias_vl.size() * bh_dram_channels; ++at) {
            const uint32_t pass = at / uint32_t(bh_dram_channels) + 1u, channel = at % uint32_t(bh_dram_channels);
            const std::vector<float> &bias = bias_vl[pass - 1u];
            const uint64_t bytes = bias.size() * 4u,
                           addr = dsv41_dram_router_bias_vl().addr +
                                  dsv41_places_slot(sources, pass) * dsv41_dram_table_bytes[dsv41_dram_router_bias];
            dsv41_pf_require_launch_write(chip, false, addr, bytes);
            write_tile_bytes(api, chip, dram_endpoint(channel, 0u).coord, uint32_t(addr), bias.data(), bytes);
        }
        // The launch's image rows, staged: the chip's place's columns of each, where a summer reads a staged id's.
        for (uint32_t k = 0; k < staged_rows.size(); ++k) {
            const uint32_t place = step.places[chip] % TT_DSV41_BLOCK_CHIPS;
            dsv41_pf_require_launch_write(chip, false,
                                          dsv41_dram_embedding_addr(dsv41_dram_vocab + k) + place * TT_DSV41_SLICE * 2u,
                                          TT_DSV41_SLICE * 2u);
            dsv41_write_embedding_row(api, chip, place, dsv41_dram_vocab + k, staged_rows[k]);
        }
    });
    dsv41_pf_bias_vl_laid = dsv41_pf_bias_vl_laid || !staged_rows.empty();
    // Without one: the layers' sections and tables as the step bench lays them, a sites' set a layer slot, the
    // chip's copies as a load lays them, each chain's schedule and its rows' embedding rows.
    std::vector<Dsv41RouterSet> routers;
    for (uint32_t layer = 0; !bench.load && layer <= dsv41_bench_layers; ++layer) {
        routers.push_back(sources.router(layer));
    }
    host_parallel(bench.load ? 0u : chain_chips.size(), [&](size_t i) {
        const size_t chip = chain_chips[i];
        const uint32_t place = step.places[chip] % TT_DSV41_BLOCK_CHIPS;
        const Dsv41MoePlan &plan = step.chips[chip].plan;
        dsv41_pf_require_synthetic_halves(api, chip, dsv41_pf_copy_halves(copies[i]));
        dsv41_write_step_layers(api, chip, plan, dsv41_shared_roles(plan, users), place, sources);
        dsv41_pf_lay_copies(api, chip, place, users, plan, copies[i], [&](const Dsv41PfCopy &copy) {
            const uint32_t layer = copy.slot - ffn_first + 1u;
            const bool before = bench.control == 27u && chip == pick_chip && copy.held == bent_held;
            return sources.strips(before ? layer - 1u : layer, copy.expert);
        });
        dsv41_write_step_tables(api, chip, place, sources, routers);
        for (uint32_t layer = 1; layer < sources.sites.size(); ++layer) {
            dsv41_write_sites(api, chip, place, sources.sites[layer], dsv41_pass_slot(dsv41_bench_slot, layer, 1u));
        }
        // A chip with dot members holds each set's plane blocks in its F32 slots' place.
        for (uint32_t layer = 0; !plan.dots.empty() && layer < sources.sites.size(); ++layer) {
            dsv41_write_site_planes(api, chip, place, sources.sites[layer],
                                    dsv41_pass_slot(dsv41_bench_slot, layer, 1u));
        }
        const Dsv41PfChainTo &to = chain_lines[i / places];
        dsv41_write_schedule_at(
            api, step, chip, users,
            dsv41_pf_chain_positions(launch_homes[to.home].position, to.first_row / shape.block_rows));
        dsv41_write_embedding_rows(api, chip, step.block_chips, step.places, users, x);
    });
    // A synthetic walk's later steps' rows' embedding rows, a step's tokens the rows' for its lay, and the RoPE
    // tables' rows of the step's positions, which the q_b jobs rotate by: all a launch reads is on the device before
    // its begin.
    for (uint32_t s = 1; !bench.load && s < walk_steps; ++s) {
        dsv41_bench_tokens = step_tokens[s];
        host_parallel(chain_chips.size(), [&](size_t i) {
            const Dsv41PfChainTo &to = chain_lines[i / places];
            const Dsv41PfLaunchHome &of = launch_homes[to.home];
            dsv41_write_embedding_rows(api, chain_chips[i], step.block_chips, step.places, users, later_x[s - 1u]);
            dsv41_write_schedule_rows(api, step, chain_chips[i], users,
                                      dsv41_pf_step_positions(of.position, of.rows, to.first_row, s));
        });
        dsv41_bench_tokens.clear();
    }
    // A load's park lies in what a launch writes on a chain chip.
    for (size_t i = 0; adds && i < chain_chips.size(); ++i) {
        const Dsv41DramRange park = dsv41_dram_engram_park();
        dsv41_pf_require_launch_write(chain_chips[i], false, park.addr, park.end - park.addr);
    }
    // And with the lookups their x sections.
    for (size_t i = 0; dsv41_pf_lookups && i < chain_chips.size(); ++i) {
        const Dsv41DramRange sections = dsv41_dram_region(dsv41_dram_region_engram_x);
        dsv41_pf_require_launch_write(chain_chips[i], false, sections.addr, sections.end - sections.addr);
    }
    make_lap("chains' tables");
    // A maker's state is the model's: its launch adds, by its own lookups, and the host has no park to hold them to.
    if (!proxied && !dsv41_pf_lookups) {
        throw std::runtime_error("prefill make: a maker's launch runs Engram's lookups and adds itself");
    }
    if (proxied) {
        dsv41_pf_engram_lay(api, step, chain_chips, users, sources);
    }

    make_lap("engram");
    // Control 3's member, one of the last chain's whose jobs are all wo_a's: its sections laid as the next place's.
    const size_t wo_a_chip = step.block_chips[chains[2] * TT_DSV41_BLOCK_CHIPS + 4u];
    if (bench.control == 3u) {
        const Dsv41MoePlan &plan = step.chips[wo_a_chip].plan;
        const std::vector<Dsv41SharedRole> roles = dsv41_shared_roles(plan, users);
        const uint32_t member = dsv41_pf_wo_a_member(step, wo_a_chip);
        dsv41_write_member_layer(api, wo_a_chip, plan.members[member],
                                 dsv41_chip_ranges(wo_a_chip, plan, roles)[member], dsv41_bench_slot,
                                 dsv41_member_shared(sources.sections(1u), roles, member, 5u));
    }

    // The home chip: its run slots' rows' tasks (a slot's row r the row slot rows + r, read by every run that takes
    // the slot: a window layer's task names no layer; its kv and scale are the device's to fill), tables and dealer.
    // Control 35's rows, one of each of the first two homes: each one's tasks name the other's place on its chain.
    constexpr std::array<uint32_t, 2> exchanged = {37u, 141u};
    std::vector<std::vector<TtDsv41PfHome>> row_homes(homes);
    for (size_t h = 0; h < homes; ++h) {
        for (uint32_t r = 0; r < launch_homes[h].rows; ++r) {
            row_homes[h].push_back(dsv41_pf_chain_home(launch_homes[h].chains, r));
        }
    }
    std::vector<std::vector<TtDsv41PfHome>> task_homes = row_homes;
    if (bench.control == 35u) {
        std::swap(task_homes[0][exchanged[0]], task_homes[1][exchanged[1]]);
    }
    // The launch's scans' zeros of DRAM, written beside the lay's and the launch's other work
    // (dsv41_pf_scans_unmade_beside).
    std::deque<Dsv41Beside> beside;
    for (size_t h = 0; h < homes; ++h) {
        const Dsv41PfLaunchHome &of = launch_homes[h];
        Dsv41PfBenchHome &b = bench_homes[h];
        // On a load the chip's mark stands, and what the launch writes there lies in a launch's ranges: the tasks and
        // the rows' slots after them (the device's too), and a ring a run.
        if (bench.load) {
            const uint64_t tasks = dsv41_pf_task_dram(0u, 0u);
            dsv41_pf_require_launch_write(of.chip, true, tasks,
                                          dsv41_pf_q_slots_end(b.q_dram, slots * of.rows) - tasks);
            dsv41_pf_require_launch_write(of.chip, true, dsv41_pf_ring_dram,
                                          uint64_t(passes) * TT_DSV41_PF_STAGED_BYTES);
        }
        // A source run's landers write the stream's main KV pages, its state ring and its keys' range.
        for (size_t s = 0; bench.load && s < lays.size(); ++s) {
            const uint32_t made = (of.position + walk_steps * of.rows) / lays[s].ratio;
            for (uint32_t e = of.position / lays[s].ratio; e < made; e += TT_DSV41_KV_PAGE_ENTRIES) {
                dsv41_pf_require_launch_write(of.chip, true,
                                              dsv41_kv_chunk(dsv41_pf_entry_page(lays[s].page, e), 0u).addr,
                                              TT_DSV41_KV_STRIPE_BYTES);
            }
            dsv41_pf_require_launch_write(of.chip, true,
                                          dsv41_kv_chunk(dsv41_pf_entry_page(lays[s].page, made - 1u), 0u).addr,
                                          TT_DSV41_KV_STRIPE_BYTES);
            dsv41_pf_require_launch_write(of.chip, true, lays[s].ring_dram, dsv41_compress_ring_bytes);
            dsv41_pf_require_launch_write(of.chip, true, lays[s].keys_dram, TT_DSV41_PF_KEYS_RANGE_BYTES);
        }
        b.at = bench.load ? dsv41_pf_hold_home_tiles(api, step, of.chip) : dsv41_pf_hold_home(api, step, of.chip);
        make_lap("home held");
        if (!bench.load) {
            dsv41_pf_lay_plain_rope(api, step, of.chip, users, of.position, walk_steps * of.rows);
        }
        if (!bench.load && source) {
            dsv41_pf_lay_yarn_rope(api, of.chip, of.position, walk_steps * of.rows);
        }
        // A row's selections at a run past the window runs are its members' own (TtDsv41PfRunJob selects_all): its
        // tasks hold none. A standing launch's that an earlier make of it laid stand, and none is written.
        Dsv41PfTasksLaid row_tasks{of.chip, slots, {}};
        for (const TtDsv41PfHome &to : task_homes[h]) {
            row_tasks.homes.push_back(dsv41_pf_home_word(to));
        }
        dsv41_pf_lay_tasks(api, standing, row_tasks);
        make_lap("tasks");
        dsv41_pf_require_selections(of.chip, b.selections,
                                    uint64_t(dsv41_pf_q_slot_dram(b.q_dram, slots * of.rows - 1u)) +
                                        TT_DSV41_PF_Q_SLOT_BYTES,
                                    proxied ? TT_DSV41_PF_ROW_KEYS : 0u, steps);
        if (!b.selections.empty() && (homes != 1u || walk.group > 1u)) {
            throw std::runtime_error("prefill pass: rows past the select-all rule take the launch's scan's "
                                     "selections: one home chip's (which chip scans for which home of several is "
                                     "open), of a step that is no group");
        }
        if (!b.selections.empty() && dsv41_prefill_image().lay != dsv41_built_lay) {
            throw std::runtime_error("prefill pass: rows past the select-all rule take the launch's scan's "
                                     "selections, whose index q and weights the launch's chains make: the 64-row "
                                     "image's member end does not hold their arm (TT_FW_PF_INDEX), and a launch with "
                                     "a scan is the 32-row image's");
        }
        if (!b.selections.empty() && dsv41_pf_scans(bench)) {
            scans = dsv41_pf_plan_scans(api, step, ports, of.chip, b, lays, bench.state ? &*bench.state : nullptr,
                                        of.position, (walk_steps - 1u) * of.rows + b.last_rows, of.rows,
                                        dsv41_pf_select_layer(bench), bench.control == 69u, bench.state_left);
            dsv41_pf_scans_unmade_beside(beside, api, of.chip, b.selections, scans);
        }
        make_lap("scan plan");
        // A maker's launch compares no o piece.
        b.pieces = proxied ? dsv41_pf_o_pieces(step, row_homes[h]) : std::vector<Dsv41PfOPiece>{};
        std::vector<Dsv41PfHomeLayer> home_layers;
        for (uint32_t pass = 0; !bench.load && pass < passes; ++pass) {
            home_layers.push_back({b.expected[pass].strip, sinks[pass]});
        }
        b.face_tiles =
            dsv41_pf_lay_home(api, step, of.chip, b.at, home_layers, of.rows, steps, dsv41_pf_source_pages(lays));
        make_lap("home laid");
        if (bench.state_left) {
            std::printf("prefill pass: the launch begins from the state the launch before left on the chips, at "
                        "position %u: none of it is laid\n",
                        of.position);
        }
        if (bench.state && !bench.state_left) {
            dsv41_pf_state_lay(api, step, of.chip, lays, *bench.state);
            if (scans.empty()) {
                dsv41_pf_lay_selections(api, of.chip, b.selections);
            }
            std::printf("prefill pass: the launch begins from the laid state of --state-in at position %u, bench "
                        "inputs laid once before the line's launches: its %zu layers' rings below the run (each "
                        "launch's lay), its %zu sources' entries in home chip %zu's cache tiles (the sources' caches "
                        "%u entries apart) and main KV pages, and %s\n",
                        of.position, bench.state->windows.size(), lays.size(), of.chip, cache_stride,
                        scans.empty() ? "its rows' sets' selections past the select-all rule, the proxy's own select "
                                        "over the state's index keys and the launch's (the launch's own scans' with "
                                        "--scan device); the state's index keys lie on no device"
                                      : "none of its rows' selections: the launch's own scans make them (--scan "
                                        "device), over the state's index keys host-laid on the scanning chips");
        }
    }

    // The controls' repackers and the run rows they move: control 1's group to rows past the run, control 2's two
    // groups of one chip of the first chain to each other's rows. Each is found for its control alone: a repacker's
    // lookup walks its chip's shared roles.
    const Dsv41PfRepacker withheld =
        bench.control == 1u ? dsv41_pf_repacker(step, step.block_chips[chains[1] * TT_DSV41_BLOCK_CHIPS + 3u], 2u, 1u)
                            : Dsv41PfRepacker{};
    const size_t swap_chip = step.block_chips[chains[0] * TT_DSV41_BLOCK_CHIPS + 5u];
    const std::array<Dsv41PfRepacker, 2> swapped =
        bench.control == 2u ? std::array<Dsv41PfRepacker, 2>{dsv41_pf_repacker(step, swap_chip, 1u, 0u),
                                                             dsv41_pf_repacker(step, swap_chip, 6u, 1u)}
                            : std::array<Dsv41PfRepacker, 2>{};
    std::map<std::pair<size_t, uint32_t>, uint32_t> moved;
    if (bench.control == 1u) {
        moved[{withheld.chip, withheld.coord}] = TT_DSV41_PF_Q_ROWS;
    }
    if (bench.control == 2u) {
        moved[{swap_chip, swapped[0].coord}] = swapped[1].first - swapped[0].first;
        moved[{swap_chip, swapped[1].coord}] = swapped[0].first - swapped[1].first;
    }
    make_lap("repackers");
    // Controls 5 and 8 move the place of the expert of the controls' row's route's rank 1 on the controls' owner
    // alone; control 5 names the owner's rows whose routes hold the expert. Control 9's owner runs no job, control
    // 10's dispatches rows.
    constexpr uint32_t pick_rank = 1u;
    const bool routed = routes && proxied;
    const uint16_t pick_expert = routed ? last.routed[size_t(pick_row) * TT_DSV41_TOP_K + pick_rank] : uint16_t(0);
    const uint32_t idle_owner = uint32_t(home) * TT_DSV41_CHIP_OWNERS,
                   absent_owner = uint32_t(pick_chip) * TT_DSV41_CHIP_OWNERS + 1u;
    std::vector<uint32_t> wrong_rows, absent_rows;
    for (uint32_t r = 0; routed && r < shape.block_rows; ++r) {
        const Dsv41RowHome h = dsv41_row_home(shape, r);
        const uint16_t *of = &last.routed[size_t(r) * TT_DSV41_TOP_K];
        const uint16_t *lies = std::find(of, of + TT_DSV41_TOP_K, pick_expert);
        const bool held = h.place == pick_home.place && h.owner == pick_home.owner && lies != of + TT_DSV41_TOP_K;
        if (bench.control == 5u && held) {
            wrong_rows.push_back(r);
        }
        if (h.place == pick_home.place && h.owner == absent_owner % TT_DSV41_CHIP_OWNERS) {
            absent_rows.push_back(r);
        }
    }
    // The copies' controls name the run rows whose routes hold the bent copy's slot, as control 5 its owner's.
    const uint16_t bent_slot = uint16_t(dsv41_pf_slot(uint32_t(pick_chip), bent_held));
    const bool bent_control = copy_control || lane_control;
    const uint32_t bent_expert =
        bent_control ? placement.copies[1u][pick_home.place][bent_held - TT_DSV41_CHIP_EXPERTS] : 0u;
    // Control 29 names its row, whose token the line holds another's.
    if (bench.control == 29u) {
        wrong_rows.push_back(pick_row);
    }
    for (uint32_t r = 0; bent_control && r < rows; ++r) {
        const uint16_t *of = &last.picked[size_t(r) * TT_DSV41_TOP_K];
        const uint16_t *lies = std::find(of, of + TT_DSV41_TOP_K, bent_slot);
        if (lies != of + TT_DSV41_TOP_K) {
            wrong_rows.push_back(r);
        }
    }
    // The rows a control's wrong rows shadow: those whose windows hold one of them.
    const auto shadowed_by = [&](const auto &wrong) {
        std::vector<uint32_t> shadowed;
        for (uint32_t r = 0; r < rows; ++r) {
            bool held = false;
            for (uint32_t back = 0; back < TT_DSV41_WINDOW && back <= r; ++back) {
                held = held || wrong(r - back);
            }
            if (held) {
                shadowed.push_back(r);
            }
        }
        return shadowed;
    };
    const auto is_swapped = [&](uint32_t row) {
        const auto in = [&](const Dsv41PfRepacker &g) { return row >= g.first && row < g.first + g.rows; };
        return bench.control == 2u && (in(swapped[0]) || in(swapped[1]));
    };
    std::vector<uint32_t> swapped_rows;
    for (uint32_t r = 0; r < rows; ++r) {
        if (is_swapped(r)) {
            swapped_rows.push_back(r);
        }
    }

    // Control 64's chip, whose lines hold a row fewer: the controls' place's of the chain of the step's last row.
    const size_t short_chip =
        step.block_chips[chains[(last_rows - 1u) / shape.block_rows] * TT_DSV41_BLOCK_CHIPS + pick_home.place];
    const uint32_t flag_first = bench.control == 4u ? uint32_t(dsv41_pf_flag_first_us * mhz) : 0u;
    // What a control that stops the launch on the chains must show there once it has stopped, as the report's words;
    // none when it does not.
    const auto stopped_as_must = [&](uint32_t nonce) -> std::string {
        const uint32_t layer = tt_nonce_add(nonce, 1u);
        // An owner's rows in its marker of pass 1 on a chip's dealer; UINT32_MAX when it is not in.
        const auto counted = [&](size_t chip, uint32_t owner) {
            TtDsv41PfMarker marker{};
            read_tile_bytes(api, chip, step.chips[chip].owners[TT_DSV41_DEALER],
                            dsv41_pf_marker(dsv41_pf_set(0u, layer), owner), &marker, sizeof(marker));
            return marker.nonce == layer ? std::accumulate(std::begin(marker.rows), std::end(marker.rows), 0u)
                                         : UINT32_MAX;
        };
        const auto dealer = [&](size_t chip) {
            TtDsv41PfDealer d{};
            read_tile_bytes(api, chip, step.chips[chip].owners[TT_DSV41_DEALER], TT_DSV41_PF_DEALER_ADDR, &d,
                            sizeof(d));
            return d;
        };
        if (bench.control == 8u) {
            const uint32_t coord = step.chips[pick_chip].owners[pick_home.owner];
            TtEp32Result result{};
            const bool refused = poll_result(api, pick_chip, coord, TT_EP32_RESULT_ADDR, nonce, result,
                                             std::chrono::steady_clock::now()) &&
                                 result.error == TT_EP32_ERROR_JOB;
            return refused ? worker_name(pick_chip, coord) + " (owner " + std::to_string(pick_home.owner) +
                                 ") refused its job (error " + std::to_string(TT_EP32_ERROR_JOB) +
                                 ") over release expert " + std::to_string(pick_expert) +
                                 "'s place on the home chip's block, which the owners' table does not name"
                           : "";
        }
        if (bench.control == 9u) {
            const TtDsv41PfDealer d = dealer(pick_chip);
            bool waits = d.stop == TT_DSV41_PF_STOP_NONE && d.nonce == layer && !d.marked &&
                         counted(pick_chip, idle_owner) == UINT32_MAX;
            for (size_t chip : chain_chips) {
                for (uint32_t o = 0; o < TT_DSV41_CHIP_OWNERS; ++o) {
                    waits = waits && counted(pick_chip, uint32_t(chip) * TT_DSV41_CHIP_OWNERS + o) != UINT32_MAX;
                }
            }
            return waits ? "chip " + std::to_string(pick_chip) + "'s dealer holds pass 1's markers of the " +
                               std::to_string(chain_chips.size() * TT_DSV41_CHIP_OWNERS) +
                               " owners that dispatch rows and waits for owner " + std::to_string(idle_owner) +
                               "'s (chip " + std::to_string(home) + "'s, which runs no job), which its table names"
                         : "";
        }
        if (bench.control == 10u) {
            // A dealer stops once the owner's rows pass its owners' markers. The owner's marker is in where its
            // casters were served to the end: not behind a stopped dealer, its own chip's or a lander's.
            const bool behind = dealer(pick_chip).stop == TT_DSV41_PF_STOP_OVER;
            uint32_t stopped = 0;
            bool must = true;
            for (size_t chip : chain_chips) {
                uint32_t pairs = 0;
                for (uint32_t r : absent_rows) {
                    const uint16_t *of = &last.picked[size_t(r) * TT_DSV41_TOP_K];
                    pairs += uint32_t(std::count_if(of, of + TT_DSV41_TOP_K,
                                                    [&](uint16_t slot) { return slot / TT_DSV41_PF_HELD == chip; }));
                }
                const uint32_t in = counted(chip, absent_owner), stop = dealer(chip).stop;
                const bool over = stop == TT_DSV41_PF_STOP_OVER;
                stopped += over;
                must = must && (over ? pairs != 0u : stop == TT_DSV41_PF_STOP_NONE) &&
                       (in == UINT32_MAX ? over || behind : in == pairs && over == (pairs != 0u));
            }
            return must && stopped != 0u
                       ? "owner " + std::to_string(absent_owner) + " (chip " + std::to_string(pick_chip) +
                             "'s) dispatched run rows " + dsv41_pf_listed(absent_rows) +
                             " and no dealer's table names it: the " + std::to_string(stopped) +
                             " chain chips' dealers its rows reached stopped over an expert's rows past their "
                             "owners' markers, and no other dealer stopped"
                       : "";
        }
        return std::string();
    };
    // A stopped launch's repackers that wait for o, as its report's lines. A launch with a start: its first window
    // is its layer 1's.
    constexpr uint32_t first_layer = 1u;
    const auto o_waits = [&](uint32_t nonce) {
        return dsv41_pf_o_waits_report(dsv41_pf_o_waits(api, step, chain_chips, nonce, first_layer, step_passes));
    };
    // The expert stage's controls' bend of the controls' chip: 11, 15 and 17 its first hub's lander, 12 and 13 the
    // controls' owner's dispatcher, 19 its dealer.
    Dsv41PfStageBend bend = plain;
    if (bench.control == 11u || bench.control == 15u || bench.control == 17u) {
        bend.caster = TT_DSV41_CHIP_OWNERS;
        bend.control = bench.control == 11u ? TT_DSV41_PF_CAST_NO_REQUEST : TT_DSV41_PF_CAST_DEAL;
        bend.ahead = bench.control == 17u ? TT_DSV41_PF_SET_LAYERS : stray_layers;
    }
    bend.wait_past = bench.control == 19u ? no_place : 0u;
    if (bench.control == 12u || bench.control == 13u) {
        bend.caster = pick_home.owner;
        bend.control = bench.control == 12u ? TT_DSV41_PF_CAST_NO_DONE : TT_DSV41_PF_CAST_MARKER;
    }
    bend.park_rows = bench.control == 14u ? 4u : bend.park_rows;
    bend.left_out = bench.control == 16u ? 1u : 0u;
    if (bench.control == 25u || bench.control == 26u || lane_control) {
        bend.base_of = bent_held;
        bend.base_from = bent_from;
    }
    // The units' controls' bends of that chip: 21 a held expert whose last unit of layer 1 is a part one, 22 and 23
    // a team.
    constexpr uint32_t bent_team = 5u;
    if (bench.control == 21u) {
        const std::array<uint16_t, TT_DSV41_PF_HELD> &of = park_rows[1u][pick_chip];
        const auto part =
            std::find_if(of.begin(), of.end(), [slots = dsv41_pf_unit_rows()](uint16_t r) { return r % slots != 0u; });
        if (part == of.end()) {
            throw std::runtime_error("prefill pass: control 21 needs a held expert of chip " +
                                     std::to_string(pick_chip) + " whose rows of layer 1 end in a part unit");
        }
        bend.deal = TT_DSV41_PF_DEAL_ROW_OVER;
        bend.deal_at = uint32_t(part - of.begin());
    }
    if (bench.control == 22u) {
        bend.deal = TT_DSV41_PF_DEAL_NO_LAST;
        bend.deal_at = bent_team;
    }
    if (bench.control == 23u) {
        bend.unit_teams = plain.unit_teams & ~(1u << bent_team);
    }
    // The dealer's start's controls' bends of that chip: 58 its dealer's hold at every step past the first, which a
    // step whose first deal parks no row on the chip would never end; 59 its first hub's lander's request line open
    // before the begin.
    for (uint32_t s = 1; bench.control == 58u && s < steps; ++s) {
        if (step_parks[s][1u].count(pick_chip) == 0u) {
            throw std::runtime_error("prefill pass: control 58 needs rows of chip " + std::to_string(pick_chip) +
                                     "'s held experts in step " + std::to_string(s) +
                                     "'s first deal: its dealer's held start would see no request");
        }
    }
    bend.deal = bench.control == 58u ? uint32_t(TT_DSV41_PF_DEAL_LATE) : bend.deal;
    bend.deal = bench.control == 41u ? uint32_t(TT_DSV41_PF_DEAL_NO_TAKEN) : bend.deal;
    bend.open = bench.control == 59u ? TT_DSV41_CHIP_OWNERS : bend.open;
    // Each chip's hubs, its landers: a launch's.
    std::vector<std::vector<uint32_t>> landers(chips);
    // A stopped launch's expert stage, a line a chain chip with a wait (dsv41_pf_stage_waits).
    const auto stage_waits = [&](uint32_t nonce) {
        std::string waits;
        for (size_t chip : chain_chips) {
            waits += dsv41_pf_stage_waits(dsv41_pf_read_stage(api, step, chip, landers[chip], step_passes - 1u), nonce,
                                          step_passes - walk.group, walk.group, bench.pairs);
        }
        return waits;
    };
    // What a stage's control must show on the controls' chip once its launch has stopped, as its stage's waits;
    // none when it does not.
    // The dot members' controls that stop a launch (50, 52, 56, 57): what the controls' chip shows of the stop where
    // it is the control's own; none otherwise.
    const auto dots_as_must = [&](uint32_t nonce) -> std::string {
        const Dsv41StepChip &c = step.chips[pick_chip];
        const Dsv41Member &dot = c.plan.members[c.plan.dots.at(0)];
        char text[480];
        if (bench.control == 57u) {
            // The start is every tile's first free: with the dot member's left out each count stands one short of
            // its first pass's, and no x_attn piece leaves an owner.
            const uint32_t half = dsv41_team_half(dot.expert, dsv41_shape(users).slots);
            const Dsv41FreeCounts counts = dsv41_free_counts(api, step, pick_chip, users, half);
            TtDsv41HcDotLine line{};
            read_tile_bytes(api, pick_chip, dot.coord, TT_DSV41_HC_DOT_LINE_ADDR, &line, sizeof(line));
            if (counts.freed[0] + 1u != counts.members || counts.freed[1] + 1u != counts.members ||
                counts.ready + 1u != counts.tiles || line.frees != 0u || line.ended != 0u) {
                return {};
            }
            std::snprintf(text, sizeof(text),
                          "chip %zu's owners count %u and %u of the %u members free and its router tile 0 %u of half "
                          "%u's %u tiles: every tile but the dot member (team %u's member %u), which has given no "
                          "free, so no x_attn piece leaves an owner and no q_b x cast of the half goes",
                          pick_chip, counts.freed[0], counts.freed[1], counts.members, counts.ready, half, counts.tiles,
                          dot.expert, dot.member);
            return text;
        }
        if (bench.control == 50u) {
            TtEp32Result result{};
            TtDsv41HcDotLine line{};
            read_tile_bytes(api, pick_chip, dot.coord, TT_EP32_RESULT_ADDR, &result, sizeof(result));
            read_tile_bytes(api, pick_chip, dot.coord, TT_DSV41_HC_DOT_LINE_ADDR, &line, sizeof(line));
            const bool as_must = result.error == TT_EP32_ERROR_HC_DOT && line.row == bent_dot_row &&
                                 line.want == dsv41_sum_record_nonce(nonce, first_site) &&
                                 line.seen == dsv41_sum_record_nonce(nonce, first_site + TT_DSV41_SITES);
            return as_must ? dsv41_failure(api, step, users, pick_chip, dot.coord, result, nonce) : std::string();
        }
        if (bench.control == 52u) {
            // The first site's dots are the launch's first exchange, in the owners' buffer 0.
            const uint32_t held = tt_nonce_add(nonce, 3u);
            std::array<uint32_t, TT_DSV41_HC_PIECE_ROWS * TT_EP32_FLAG_STRIDE / 4u> flags{};
            read_tile_bytes(api, pick_chip, c.owners[0], dsv41_owner_partial_flag(0u, 0u), flags.data(), sizeof(flags));
            for (uint32_t row = 0; row < TT_DSV41_HC_PIECE_ROWS; ++row) {
                if (flags[row * TT_EP32_FLAG_STRIDE / 4u] != held) {
                    return {};
                }
            }
            std::snprintf(text, sizeof(text),
                          "chip %zu's owner 0 holds its column rows 0 to %u's partials' flags of the exchange two on "
                          "(0x%08x), which its mixer takes for no piece of the first",
                          pick_chip, TT_DSV41_HC_PIECE_ROWS - 1u, held);
            return text;
        }
        if (bench.control != 56u) {
            return {};
        }
        // A member's windows-done word lies in its token flag's line.
        const uint32_t want = tt_nonce_add(nonce, 1u),
                       word = (TT_DSV41_MOE_WINDOWS_DONE_ADDR % TT_EP32_FLAG_STRIDE) / 4u;
        std::vector<uint32_t> flags(size_t(c.plan.team) * TT_EP32_FLAG_STRIDE / 4u);
        const Dsv41Member &first = c.plan.members[dot.expert * c.plan.team];
        read_tile_bytes(api, pick_chip, first.coord, TT_DSV41_MOE_TOKEN_FLAGS_ADDR, flags.data(), flags.size() * 4u);
        for (uint32_t m = 0; m < c.plan.team; ++m) {
            const uint32_t seen = flags[m * TT_EP32_FLAG_STRIDE / 4u + word];
            if (m == dot.member ? !tt_nonce_before(seen, want) : seen != want) {
                return {};
            }
        }
        std::snprintf(text, sizeof(text),
                      "chip %zu's team %u's member 0 holds every teammate's windows-done flag of layer 1's first unit "
                      "(0x%08x) but member %u's, the dot member's (0x%08x), which it waits for",
                      pick_chip, dot.expert, want, dot.member, flags[dot.member * TT_EP32_FLAG_STRIDE / 4u + word]);
        return text;
    };
    // Controls 42 and 43: the header the controls' chip's owners' hooks read at the walk's first edge, each in its
    // stage, as the stopped launch's words where it is the bent one on both; none otherwise.
    const auto header_as_must = [&](uint32_t nonce) -> std::string {
        const uint32_t bent_nonce = bench.control == 42u ? tt_nonce_add(nonce, 1u) : nonce,
                       bent_steps = bench.control == 43u ? steps - 1u : steps;
        for (uint32_t coord : step.chips[pick_chip].owners) {
            TtDsv41PfTokenHeader header{};
            read_tile_bytes(api, pick_chip, coord, TT_DSV41_PF_TOKENS_HEADER_STAGE_ADDR, &header, sizeof(header));
            if (header.nonce != bent_nonce || header.steps != bent_steps) {
                return {};
            }
        }
        char text[320];
        std::snprintf(text, sizeof(text),
                      "chip %zu's owners' hooks read their token table's header at the walk's first edge as the "
                      "launch 0x%08x's (this launch is 0x%08x) of %u steps (the walk's %u) and failed on it: no step "
                      "word of step 1 on that chip",
                      pick_chip, bent_nonce, nonce, bent_steps, steps);
        return text;
    };
    const auto stage_as_must = [&](uint32_t nonce) -> std::string {
        const Dsv41PfStageRead read = dsv41_pf_read_stage(api, step, pick_chip, landers[pick_chip], passes - 1u);
        const TtDsv41PfDealer &d = read.dealer;
        const uint32_t i = bend.caster < read.casters.size() ? bend.caster : 0u;
        const uint32_t staged = read.staged[i].request.seq, state = read.stats[i].state;
        const bool waits = d.stop == TT_DSV41_PF_STOP_NONE && d.deals == 0u;
        const uint32_t reused = dsv41_pf_set(0u, d.nonce);
        // 17: the lander's request of its set's next deal is on the dealer's line, ungranted, the dealer at layer 1's
        // deal; 19: the dealer has dealt two deals and waits at the third for the place no team shows.
        const bool left = waits && d.wait_team == 0u && state == TT_DSV41_PF_CAST_ASKED &&
                          read.asks[i].request.seq == staged && read.grants[i].seq != staged &&
                          read.asks[i].request.nonce == tt_nonce_add(d.nonce, TT_DSV41_PF_SET_LAYERS),
                   held = d.stop == TT_DSV41_PF_STOP_NONE && d.deals == TT_DSV41_PF_SET_LAYERS && d.wait_team != 0u &&
                          d.set_end[reused][d.wait_team - 1u] != 0u &&
                          d.wait_place == d.set_end[reused][d.wait_team - 1u] + no_place;
        bool over = waits && d.marked && d.marker_rows[0] == d.granted[0] + 1u;
        for (uint32_t h = 1; h < TT_DSV41_PF_HELD; ++h) {
            over = over && d.marker_rows[h] == d.granted[h];
        }
        for (const TtDsv41PfCastStats &stats : read.stats) {
            over = over && stats.state == TT_DSV41_PF_CAST_IDLE;
        }
        // 21: the dealer has dealt its deal and one team's member 0 waits for the rows of the bent expert's last unit,
        // a row more than the markers give it there; 22: it has dealt its deal and the bent team alone holds no last
        // line of it, every line cast it taken.
        const uint32_t over_rows = d.marker_rows[bend.deal_at % TT_DSV41_PF_HELD];
        uint32_t reading = 0, unended = 0;
        bool over_read = false, unended_bent = false;
        for (uint32_t t = 0; t < TT_DSV41_CHIP_EXPERTS; ++t) {
            const Dsv41PfTakenRead &taken = dsv41_pf_team_taken(read, t);
            const bool reads = !taken.lines.empty() && (taken.lines.back().marks & TT_DSV41_PF_TAKEN_READING);
            const bool ended = std::any_of(taken.lines.begin(), taken.lines.end(),
                                           [](const TtDsv41PfTaken &l) { return l.flags & TT_DSV41_LINE_LAST; });
            reading += reads ? 1u : 0u;
            unended += ended ? 0u : 1u;
            over_read =
                over_read || (reads && taken.lines.back().expert == bend.deal_at &&
                              taken.lines.back().unit == dsv41_pf_expert_units(over_rows, dsv41_pf_unit_rows()) &&
                              taken.lines.back().rows == over_rows % dsv41_pf_unit_rows() + 1u);
            unended_bent = unended_bent || (!ended && t == bend.deal_at && taken.count == d.cast[t]);
        }
        const bool dealt = d.stop == TT_DSV41_PF_STOP_NONE && d.deals == 1u;
        const bool as_must =
            bench.control == 11u ? waits && state == TT_DSV41_PF_CAST_WITHHELD && read.asks[i].request.seq != staged
            : bench.control == 12u
                ? waits && state == TT_DSV41_PF_CAST_WITHHELD && read.asks[i].request.seq == staged &&
                      read.grants[i].seq == staged && read.asks[i].done != staged
            : bench.control == 13u ? over
            : bench.control == 14u ? d.stop == TT_DSV41_PF_STOP_PARK
            : bench.control == 15u ? d.stop == TT_DSV41_PF_STOP_DEAL && d.stop_caster == i
            : bench.control == 16u ? d.stop == TT_DSV41_PF_STOP_CASTER && d.stop_caster + 1u == read.casters.size()
            : bench.control == 17u ? left
            : bench.control == 19u ? held
            : bench.control == 59u ? d.stop == TT_DSV41_PF_STOP_OPEN && d.stop_caster == bend.open && d.deals == 0u
            : bench.control == 41u ? d.stop == TT_DSV41_PF_STOP_TAKEN && d.deals == passes - 1u
            : bench.control == 21u ? dealt && reading == 1u && over_read
                                   : bench.control == 22u && dealt && unended == 1u && unended_bent;
        return as_must ? dsv41_pf_stage_waits(read, nonce, passes - 1u, 1u, false) : std::string();
    };
    // A home's part of a launch: its runs, its members' stats, its dealer's, and by run its stamps of its pieces.
    struct HomeLaunched {
        Dsv41PfHomeRun run;
        std::vector<std::array<uint32_t, TT_DSV41_PF_STATS>> stats;
        std::array<uint32_t, TT_DSV41_PF_DEAL_STATS> deal;
        std::vector<Dsv41PfHomeTimes> home_times;
    };
    // A launch as the host's clock has it, seconds: its loads (every chip's hubs, the chains' chips, the home chips),
    // its start (the pumps loaded and the starts written), the timed start's lead left at the start's return (the
    // device's go after it), the home chips seen done after that go, the chains' results, the links stopped, and the
    // bench's reads of the stamps and records.
    struct Launch {
        uint32_t nonce;
        Dsv41PfHostTimes host;
        std::vector<HomeLaunched> homes;
        Dsv41LinkPieces links;
        // By run: the chains' stamps of its pass and the window after it, by the launch's chains.
        std::vector<std::vector<Dsv41PfChainTimes>> chain_times;
        // The chains' chips' expert stages as the launch left them, and their members' stamps by pass.
        std::vector<Dsv41PfStageRead> stage;
        // A walk's: the tiles whose count of steps is the walk's, and the lines its steps left in the teams' records
        // (dsv41_pf_step_lines); `stage` is then its last step's (dsv41_pf_last_step).
        size_t stepped = 0;
        std::vector<uint32_t> step_lines = {};
        // A walk's: the stages by step (dsv41_pf_stages_by_step), the first step the check of the units covers
        // (dsv41_pf_first_covered), and the teams' record that took the most lines over the launch.
        std::vector<std::vector<Dsv41PfStageRead>> by_step = {};
        uint32_t covered = 0;
        Dsv41PfBusiest most_taken = {};
        Dsv41PfMemberPasses member_passes;
        // By layer past the first, of the layers whose stamps the summers still hold: its FFN half's stages.
        std::map<uint32_t, Dsv41PfFfnTimes> ffn_times;
        // A group's, by run with a cycle: the chains' stamps of the pass before the run's in time, another cohort's.
        std::vector<std::vector<Dsv41PfChainTimes>> cohort_before = {};
        std::vector<Dsv41PfCastResends> cast_resends = {};
        // By scan of the launch: its scanners' cycles (TT_DSV41_PFS_STAT_*) and its holder's (TT_DSV41_PFH_STAT_*).
        std::vector<std::vector<std::array<uint32_t, TT_DSV41_PFS_STATS>>> scan = {};
        std::vector<std::array<uint32_t, TT_DSV41_PFH_STATS>> hold = {};
    };
    // Control 34's home, the second: the first home's second chain's line names it.
    constexpr size_t stray_home = 1u;
    // The first run's row of a layer table of the home chip, a member's job's word (TtDsv41PfRunJob sinks_addr). On a
    // load: the row that holds the launch's first layer's attention, the bench's slot's, read at one run too; under
    // `bent`, the control that bends the table's word, the row after it, the next layer's. Without a load: the
    // table's first row, where the bench lays the rows of a launch of several runs over its steps (a walk of one
    // pass a step too: a member's job of several runs takes no other), and none for one run.
    const auto table_row = [&](uint32_t table, uint32_t bent) {
        const uint32_t row = bench.control == bent ? (sources.slot + 1u) % dsv41_dram_layers : sources.slot;
        return bench.load         ? uint32_t(dsv41_dram_table_addr(table, row))
               : walk.runs() > 1u ? uint32_t(dsv41_dram_table_addr(table, 0u))
                                  : 0u;
    };
    // Every chip's home collects, made once a line: host compute that no launch changes, which the line requires of
    // a recompute after its first launch.
    const auto chips_collects = [&] {
        std::vector<std::vector<TtDsv41HubHomes>> all(chips);
        host_parallel(chips, [&](size_t chip) { all[chip] = dsv41_hubs_homes(step, chip, users); });
        return all;
    };
    make_lap("routes");
    const bool collected = bench.collects != nullptr && !bench.collects->empty();
    const std::vector<std::vector<TtDsv41HubHomes>> collects = collected ? *bench.collects : chips_collects();
    if (bench.collects != nullptr && !collected) {
        *bench.collects = collects;
    }
    make_lap("collects");
    const auto require_collects = [&] {
        const std::vector<std::vector<TtDsv41HubHomes>> again = chips_collects();
        for (size_t chip = 0; chip < chips; ++chip) {
            if (!dsv41_homes_equal(collects[chip], again[chip])) {
                throw std::runtime_error("prefill pass: chip " + std::to_string(chip) +
                                         "'s home collects made after the first launch are not those made before " +
                                         "it: the line makes them once");
            }
        }
    };
    // One home's o leaves by its destinations' columns, shown free of a wait cycle among every route set's paths
    // before anything is written; several homes' stand on one another's ring and keep the grid's hops.
    std::optional<Dsv41PfOHops> o_hops;
    if (homes == 1u) {
        o_hops = dsv41_pf_o_hops(step.routes, ports, step.places, home);
        dsv41_pf_require_o_hops(ports, step.pump_routes, home, *o_hops);
        std::set<uint32_t> channels;
        for (size_t chip : chain_chips) {
            channels.insert((*o_hops)[0][chip]);
        }
        std::string named;
        for (uint32_t channel : channels) {
            named += (named.empty() ? "" : ", ") + std::to_string(channel);
        }
        std::printf("prefill pass: home chip %zu's o pieces leave by their destinations' columns, on channels %s\n",
                    home, named.c_str());
    }
    // Control 40's hold of its second launch, from its first's stamps (hold_of); zero, a launch holds no quad.
    uint32_t hold_cycles = 0u;
    // The place among the line's launches of the one that runs, for a stopped launch's report.
    uint32_t line_launch = 0u;
    // Control 68's caster of the line's launch `of`, its place in the controls' chip's plan: the cast role of index
    // 0 in the first launch, whose first cast request is its half's go's packet, and of index 1 in the second,
    // whose first is its strip's read.
    const auto withheld_caster = [&](uint32_t of) {
        for (const Dsv41SharedRole &r : dsv41_shared_roles(step.chips[pick_chip].plan, users)) {
            if (r.role == TT_DSV41_SHARED_CAST && r.index == of % 2u) {
                return r.at;
            }
        }
        throw std::runtime_error("prefill pass: control 68: chip " + std::to_string(pick_chip) +
                                 " holds no caster of index " + std::to_string(of % 2u));
    };
    // Control 70's member: on the chip at the controls' place of the chain that holds the first row past the
    // select-all rule, the member of its first index q job.
    const size_t index_chip =
        bench.control == 70u && !scans.empty()
            ? step.block_chips[launch_homes[0].chains[bench_homes[0].selections.front().row / shape.block_rows] *
                                   TT_DSV41_BLOCK_CHIPS +
                               pick_home.place]
            : chips;
    const auto index_role = [&]() -> Dsv41SharedRole {
        for (const Dsv41SharedRole &r : dsv41_shared_roles(step.chips[index_chip].plan, users)) {
            if (r.role == TT_DSV41_SHARED_Q_B && r.index % TT_DSV41_Q_B_ROLE_JOBS >= TT_DSV41_Q_B_JOBS) {
                return r;
            }
        }
        throw std::runtime_error("prefill pass: control 70: chip " + std::to_string(index_chip) +
                                 " holds no index q job");
    };
    const Dsv41SharedRole withheld_index = index_chip < chips ? index_role() : Dsv41SharedRole{};
    // Its piece's flag line among the step's on the scan's holder (dsv41_pf_index_flag).
    const size_t withheld_line = index_chip < chips
                                     ? ((bench_homes[0].selections.front().row / shape.block_rows * shape.halves +
                                         withheld_index.index / TT_DSV41_Q_B_ROLE_JOBS) *
                                            TT_DSV41_BLOCK_CHIPS +
                                        pick_home.place) *
                                               TT_DSV41_PF_INDEX_PIECES +
                                           withheld_index.index % TT_DSV41_Q_B_ROLE_JOBS - TT_DSV41_Q_B_JOBS
                                     : 0u;
    const Dsv41PfScanSets scan_sets = dsv41_pf_scan_sets(scans);
    const uint32_t scan_word = dsv41_pf_scan_word(scans);
    const auto launch = [&] {
        // A make behind a standing launch's first runs under the nonce of its first step of the launch, whose own
        // nonce its pumps and its servers keep.
        const uint32_t nonce = joins         ? tt_nonce_add(standing->nonce, standing->steps * TT_DSV41_STEP_NONCES)
                               : chain_loops ? dsv41_loop_nonce(chain_launch.loop_steps)
                                             : ep32_nonce(),
                       launch_nonce = joins ? standing->nonce : nonce, layer = tt_nonce_add(nonce, first_layer);
        const Ep32ImagesStand stand(bench.stand && (line_launch != 0u || bench.make != nullptr));
        Launch launched{nonce, {}, {}, {}, {}, {}, 0u, {}, {}, 0u, {}, {}, {}, {}, {}, {}};
        Dsv41PfHostTimes &host = launched.host;
        // A line's later launch's scans' zeros, which no lay began.
        if (beside.empty() && !scans.empty()) {
            dsv41_pf_scans_unmade_beside(beside, api, home, bench_homes[0].selections, scans);
        }
        auto lapped = std::chrono::steady_clock::now();
        const auto lap = [&] {
            const auto from = lapped;
            lapped = std::chrono::steady_clock::now();
            return seconds_since(from, lapped);
        };
        for (size_t h = 0; h < homes; ++h) {
            launched.homes.push_back(
                {{launch_homes[h].rows, launch_homes[h].position, bench_homes[h].q_dram, 1u, layer, step_passes,
                  dsv41_pf_gates(layer, walk.runs(), walk.group), bench.control == 20u ? 1u : 0u,
                  table_row(dsv41_dram_sinks, 32u), table_row(dsv41_dram_kv_norm, 33u),
                  dsv41_pf_home_rope_tiles(step, launch_homes[h].chip, users), steps},
                 {},
                 {},
                 {}});
        }
        launched.homes[0].run.hold_cycles = hold_cycles;
        launched.homes[0].run.held_whole = bench.control == 66u && hold_cycles != 0u;
        for (size_t h = 0; h < homes; ++h) {
            HomeLaunched &of_home = launched.homes[h];
            // Control 65: the home chip's number a row long.
            of_home.run.last_rows = bench_homes[h].last_rows + (bench.control == 65u ? 1u : 0u);
            of_home.run.window_runs = dsv41_pf_window_runs(passes, walk.group);
            of_home.run.group = walk.group;
            of_home.run.source_runs = dsv41_pf_source_runs(passes, walk.group);
            of_home.run.selects_all = source.has_value();
            of_home.run.index_layers = dsv41_index_layers;
            of_home.run.candidate_layer = dsv41_candidate_layer;
            of_home.run.cache_stride = cache_stride;
            of_home.run.cache = !bench.entries_dram;
            of_home.run.rings_left = bench.state_left;
            of_home.run.select_layer = dsv41_pf_select_layer(bench);
            of_home.run.top_pieces = scan_sets.pieces;
            of_home.run.top_rounds = scan_sets.rounds;
            of_home.run.top_sets = scan_sets.sets;
            of_home.run.o_hops = o_hops;
        }
        if (bench.control == 6u) {
            launched.homes[0].run.gates[1].layer = tt_nonce_add(layer, TT_DSV41_PF_WALK_SLOTS + 3u);
        }
        if (bench.control == 7u) {
            launched.homes[0].run.gates[1] = launched.homes[0].run.gates[0];
        }
        const Dsv41Links links = plan_dsv41_links(step, ports, launch_nonce);
        const std::vector<std::vector<uint16_t>> sizes(TT_DSV41_CHIP_EXPERTS,
                                                       std::vector<uint16_t>(size_t(users / 2u) * TT_DSV41_DIM));
        std::vector<std::vector<uint32_t>> workers(chips), hubs(chips);
        // A paused walk's chains' token tables, a chip's each.
        std::vector<std::vector<uint32_t>> held_tokens(chips);
        // A chain chip's line to its home `to` with the word past it, the launch's steps, a standing launch's make's
        // (TT_DSV41_PF_LINE_STEPS_ADDR): the chain's block row 0 the home's run row `first_row`, its last step
        // `ending` rows, its scanning chips `scan`.
        struct ChainLine {
            TtDsv41PfChainLine line;
            uint32_t steps;
        };
        static_assert(offsetof(ChainLine, steps) == TT_DSV41_PF_LINE_STEPS_ADDR - TT_DSV41_PF_LINE_ADDR);
        const auto chain_line = [&](size_t chip, const Dsv41PfChainTo &to, uint32_t first_row, uint32_t ending,
                                    uint32_t scan) {
            return ChainLine{{nonce, uint32_t(launch_homes[to.home].chip), first_row, uint16_t(dsv41_pf_unit_rows()),
                              uint16_t(launch_homes[to.home].rows), ending,
                              dsv41_pf_q_pace_cycles(bench.q_pace_ns.value_or(0u), step.chips[chip].mhz), scan},
                             steps};
        };
        // The image words of the reducer of index `k` of chain `chain`'s chips (TT_DSV41_PF_IMAGES_ADDR): its pieces'
        // rows whose token is a staged id, each of the launch's steps'; zeros in a launch with no image's row.
        using ImageWords = std::array<uint32_t, TT_DSV41_PF_IMAGES_WORDS>;
        const auto image_words = [&](size_t chain, uint32_t k) {
            ImageWords words{};
            for (uint32_t s = 0; !staged_rows.empty() && s < walk_steps; ++s) {
                const std::vector<uint32_t> tokens = dsv41_pf_chain_tokens(
                    step, launch_homes[chain_lines[chain].home].chains, chain_lines[chain].first_row,
                    dsv41_pf_row_tokens(step, chains, *chip_tokens, position + s * rows, rows));
                for (uint32_t q = 0; q < users; ++q) {
                    const uint32_t row = (k + q / TT_DSV41_AG8_ROWS * TT_DSV41_BLOCK_CHIPS) * TT_DSV41_AG8_ROWS +
                                         q % TT_DSV41_AG8_ROWS,
                                   bit = s * users + q;
                    if (tokens.at(row) < dsv41_dram_vocab) {
                        continue;
                    }
                    if (bit >= words.size() * 32u) {
                        throw std::runtime_error("prefill pass: an image's row in step " + std::to_string(s) +
                                                 " of a launch, past the steps a reducer's image words hold");
                    }
                    words[bit / 32u] |= 1u << bit % 32u;
                }
            }
            return words;
        };
        // The index of the reducer at `coord` of a chip's plan; TT_DSV41_BLOCK_CHIPS, no reducer.
        const auto reducer_at = [&](const Dsv41MoePlan &plan, uint32_t coord) {
            uint32_t k = 0;
            while (k < TT_DSV41_BLOCK_CHIPS && dsv41_reducer(plan, k).coord != coord) {
                ++k;
            }
            return k;
        };
        // Chain chip `i`'s token table of the launch's steps, a standing launch's make's.
        const auto chain_table = [&](size_t i) {
            const Dsv41PfChainTo &from = chain_lines[i / places];
            const Dsv41PfLaunchHome &of = launch_homes[from.home];
            return dsv41_pf_token_table(nonce, of.rows, of.position + from.first_row, chain_tokens[i / places],
                                        bench.load ? &bench.load->tokens : nullptr);
        };
        // A make behind a standing launch's first lays its own of a chain chip alone, while the chip's workers wait
        // at the make's first step: the chain's line on each and the make's token table.
        if (joins) {
            workers = standing->workers;
            hubs = standing->hubs;
        }
        dsv41_pf_parallel(joins ? chain_chips.size() : 0u, [&](size_t i) {
            const size_t chip = chain_chips[i];
            const Dsv41PfChainTo &to = chain_lines[i / places];
            // A reducer's image words lie behind the line.
            struct ReducerLine {
                ChainLine line;
                ImageWords images;
            };
            static_assert(offsetof(ReducerLine, images) == TT_DSV41_PF_IMAGES_ADDR - TT_DSV41_PF_LINE_ADDR);
            ReducerLine line{chain_line(chip, to, to.first_row, bench_homes[to.home].last_rows, scan_word), {}};
            for (uint32_t coord : workers[chip]) {
                const uint32_t k = reducer_at(step.chips[chip].plan, coord);
                line.images = k < TT_DSV41_BLOCK_CHIPS ? image_words(i / places, k) : ImageWords{};
                write_tile_bytes(api, chip, coord, TT_DSV41_PF_LINE_ADDR, &line,
                                 k < TT_DSV41_BLOCK_CHIPS ? sizeof(line) : sizeof(line.line));
            }
            dsv41_pf_lay_tokens(api, chip, chain_table(i));
        });
        host_parallel(joins ? 0u : chips, [&](size_t chip) {
            hubs[chip] = load_dsv41_hubs(api, step, links, chip, collects[chip], users, dsv41_prefill_image());
        });
        host.hubs = lap();
        make_lap("hubs' loads");
        // A chain's chip: decode's members, owners and router tiles of the launch's passes, as run_dsv41_step loads
        // them, on the prefill image, each member with its chain's line.
        host_parallel(joins ? 0u : chain_chips.size(), [&](size_t i) {
            const size_t chip = chain_chips[i];
            const Dsv41StepChip &c = step.chips[chip];
            const uint32_t place = step.places[chip] % TT_DSV41_BLOCK_CHIPS;
            landers[chip] = hubs[chip];
            const TtDsv41Pumps pumps = dsv41_pumps(step, chip, nonce);
            const Dsv41Forward forward{uint32_t(chips),
                                       users,
                                       c.owners,
                                       pumps,
                                       step.places,
                                       step.block_chips,
                                       dsv41_summers(c.plan, users),
                                       c.routers,
                                       dsv41_ag8_hops(step, chip, pumps)};
            load_dsv41_moe(api, chip, c.plan, sizes, chain_launch, nonce, forward, dsv41_prefill_image());
            load_dsv41_summers(api, chip, forward, x);
            // The summers' line of the chip's dot members is the 32-row image's.
            if (dsv41_prefill_image().lay == dsv41_built_lay) {
                load_dsv41_hc_dots(api, chip, c.plan, chain_launch, nonce, forward,
                                   chip == pick_chip ? dot_bend : Dsv41HcDotBend{});
            }
            // Control 51: the bent piece's rows' records of the first site hold other streams before the go.
            for (uint32_t row = 0; bench.control == 51u && chip == pick_chip && row < TT_DSV41_HC_PIECE_ROWS; ++row) {
                const std::vector<uint16_t> other(TT_DSV41_SUM_RECORD_STREAMS_BYTES / sizeof(uint16_t), 0x3F80u);
                write_tile_bytes(api, chip, dram_endpoint(dsv41_sum_record_channel(row), 0u).coord,
                                 dsv41_sum_record_dram(dsv41_sum_record_bank(first_site), row) +
                                     TT_DSV41_SUM_RECORD_STREAMS,
                                 other.data(), TT_DSV41_SUM_RECORD_STREAMS_BYTES);
            }
            Dsv41PfChainTo chain_to = chain_lines[i / places];
            if (bench.control == 34u && i / places == bent_chain) {
                chain_to.home = stray_home;
            }
            // The chain's line, on its members and its owners (a control's member's run rows moved; control 64's
            // chip's last step a row short), and past a member's its cast words: no resend yet, and control 68's
            // caster's first cast request withheld.
            const uint32_t line_last =
                bench_homes[chain_to.home].last_rows - (bench.control == 64u && chip == short_chip ? 1u : 0u);
            const uint32_t caster =
                cast_control && chip == pick_chip ? c.plan.members[withheld_caster(line_launch)].coord : UINT32_MAX;
            const uint32_t unscanned =
                bench.control == 70u && chip == index_chip ? c.plan.members[withheld_index.at].coord : UINT32_MAX;
            struct MemberLines {
                ChainLine line;
                ImageWords images;
                TtDsv41PfCastWaits waits;
            };
            static_assert(offsetof(MemberLines, images) == TT_DSV41_PF_IMAGES_ADDR - TT_DSV41_PF_LINE_ADDR &&
                          offsetof(MemberLines, waits) == TT_DSV41_PF_CAST_WAITS_ADDR - TT_DSV41_PF_LINE_ADDR);
            const auto lay_line = [&](uint32_t coord, bool member) {
                const auto to = moved.find({chip, coord});
                const uint32_t k = member ? reducer_at(c.plan, coord) : TT_DSV41_BLOCK_CHIPS;
                const MemberLines lines{chain_line(chip, chain_to,
                                                   chain_to.first_row + (to == moved.end() ? 0u : to->second),
                                                   line_last, coord != unscanned ? scan_word : dsv41_pf_scan_word({})),
                                        k < TT_DSV41_BLOCK_CHIPS ? image_words(i / places, k) : ImageWords{},
                                        {0u, 0u, coord == caster ? nonce : 0u}};
                write_tile_bytes(api, chip, coord, TT_DSV41_PF_LINE_ADDR, &lines,
                                 member ? sizeof(lines) : sizeof(lines.line));
            };
            for (const Dsv41Member &m : c.plan.members) {
                lay_line(m.coord, true);
                workers[chip].push_back(m.coord);
            }
            for (uint32_t o = 0; o < TT_DSV41_CHIP_OWNERS; ++o) {
                load_dsv41_owner(api, chip, c.plan, c.owners[o], uint32_t(chip) * TT_DSV41_CHIP_OWNERS + o, x, {},
                                 chain_launch, nonce, forward, forward.ag8, c.routers[place], dsv41_prefill_image());
                lay_line(c.owners[o], false);
                workers[chip].push_back(c.owners[o]);
                if (o + 1u == TT_DSV41_CHIP_OWNERS && dsv41_prefill_image().lay == dsv41_built_lay) {
                    dsv41_require_hc_form(api, chip, c.plan, c.owners);
                }
                // The owner's tables, its chain's places of each FFN layer and of the layer after the last pass, whose
                // routes it makes too; a control's wrong.
                std::array<uint32_t, 4> table = owners;
                std::vector<std::vector<uint16_t>> own;
                for (uint32_t ffn = 1; routes && ffn <= passes; ++ffn) {
                    own.push_back(placement.placed[ffn][i / places]);
                }
                const bool picked = chip == pick_chip && o == pick_home.owner;
                if (bench.control == 5u && picked) {
                    own[passes - 2u][pick_expert] ^= 1u;
                }
                if (bench.control == 8u && picked) {
                    own[passes - 2u][pick_expert] = uint16_t(dsv41_pf_slot(uint32_t(home), 0u));
                }
                if (bench.control == 9u && chip == pick_chip) {
                    table[idle_owner / 32u] |= 1u << idle_owner % 32u;
                }
                if (bench.control == 10u) {
                    table[absent_owner / 32u] &= ~(1u << absent_owner % 32u);
                }
                dsv41_pf_lay_owner(api, chip, c.owners[o], table, own, ffn_first);
                dsv41_sum_mixer_plan_lay(api, chip, c.owners[o], nonce, dsv41_engram_passes);
            }
            dsv41_pf_lay_stage(api, step, chip, landers[chip], nonce, dsv41_pf_lane_bases(buckets[i], bool(bench.load)),
                               chip == pick_chip ? bend : plain, chain_loops);
            for (uint32_t q = 0; q < TT_DSV41_BLOCK_CHIPS; ++q) {
                if (q >= c.hubs) {
                    hold_ep32_worker(api, chip, c.routers[q]);
                    const TtDsv41RouterTileJob job{nonce, 0u, TT_EP32_KIND_DSV41_ROUTER_TILE};
                    load_dsv41_step_job(api, chip, c.routers[q], job, dsv41_prefill_image());
                    hubs[chip].push_back(c.routers[q]);
                }
                load_dsv41_router_tile(
                    api, chip, c.routers[q], q, uint8_t(dsv41_bench_slot | TT_DSV41_ROUTER_SOURCE_STRIDE), nonce,
                    dsv41_windows(chain_launch.passes, dsv41_launch_ends(chain_launch)), users, false, chain_loops);
                // The launch's group, the word every role of the chip takes it from (TT_DSV41_ROUTER_GROUP_ADDR).
                const uint32_t group_word = walk.group | (bench.under ? TT_DSV41_PF_GROUP_UNDER : 0u) |
                                            (bench.pairs ? TT_DSV41_PF_GROUP_PAIRS : 0u);
                write_tile_bytes(api, chip, c.routers[q], TT_DSV41_ROUTER_GROUP_ADDR, &group_word, sizeof(group_word));
                if (chain_loops) {
                    write_dsv41_kind_stores(api, chip, c.routers[q], chain_launch, chip, dsv41_router_kind);
                }
            }
            const Dsv41PfChainTo &from = chain_lines[i / places];
            const Dsv41PfLaunchHome &of = launch_homes[from.home];
            dsv41_pf_lay_positions(api, step, chip, users,
                                   dsv41_pf_chain_positions(of.position, from.first_row / shape.block_rows));
            if (dsv41_pf_lookups) {
                dsv41_pf_lay_lookups(api, step, chip, users, step.places[home] / TT_DSV41_BLOCK_CHIPS,
                                     bench.load->tokens, of.position + from.first_row);
            }
            for (const Dsv41PfSourceLay &lay : lays) {
                dsv41_pf_lay_compress(api, step, chip, users, lay,
                                      dsv41_pf_chain_positions(of.position, from.first_row / shape.block_rows),
                                      bool(bench.load), compress_bend);
            }
            // A group's chain's tokens, a cohort a step of the table: a cohort past the first starts from them.
            if (walk.group > 1u) {
                dsv41_pf_lay_tokens(api, chip,
                                    dsv41_pf_token_table(nonce, of.rows, of.position + from.first_row,
                                                         chain_tokens[i / places], nullptr));
            }
            // A walk's chain's tokens, the chain's block row 0 at its home's position and its first run row on, and
            // the chip's owners' line of the step edge, their jobs loaded.
            if (chain_loops) {
                std::vector<uint32_t> table = chain_table(i);
                if (chip == pick_chip && bench.control == 42u) {
                    table[offsetof(TtDsv41PfTokenHeader, nonce) / 4u] = tt_nonce_add(nonce, 1u);
                }
                if (chip == pick_chip && bench.control == 43u) {
                    table[offsetof(TtDsv41PfTokenHeader, steps) / 4u] = steps - 1u;
                }
                // A paused walk's later steps' tokens are laid at their holds.
                if (bench.pause_ms) {
                    held_tokens[chip] = table;
                    table.resize(dsv41_pf_tokens_words(1u));
                }
                dsv41_pf_lay_tokens(api, chip, table);
                lay_dsv41_edge(api, step, chip, nonce, edge.mask, edge.target);
            }
            // A walk's loop line is a free launch's: no host between two steps, each begins behind its edge.
            const TtDsv41Loop loop{chain_launch.loop_steps, dsv41_launch_go(chain_launch), 0u};
            for (const std::vector<uint32_t> *tiles : {&workers[chip], &hubs[chip]}) {
                for (uint32_t coord : *tiles) {
                    write_tile_bytes(api, chip, coord, TT_DSV41_LOOP_ADDR, &loop, sizeof(loop));
                }
            }
        });
        if (wave_control) {
            dsv41_pf_bend_waves(api, step, wave_bends, landers);
        }
        if (fronts_control) {
            dsv41_pf_lay_credit(api, step, chain_chips);
        }
        host.chains = lap();
        make_lap("chains' loads");
        for (size_t h = 0; h < homes; ++h) {
            const Dsv41PfLaunchHome &of = launch_homes[h];
            const Dsv41PfBenchHome &b = bench_homes[h];
            const TtDsv41PfHomeLine home_line{nonce,
                                              uint16_t(of.rows),
                                              uint8_t(step_passes),
                                              uint8_t(first_layer),
                                              b.q_dram,
                                              flag_first,
                                              launched.homes[h].run.last_rows,
                                              launch_slots};
            const TtDsv41PfHubEntries hub_entries = dsv41_pf_hub_entries(step, of.chip, nonce, of.position, lays);
            for (const Dsv41PfSourceLay &lay : lays) {
                dsv41_pf_lay_unmade(api, step, of.chip, lay, b.expected[lay.run].made, of.position / lay.ratio,
                                    of.rows);
            }
            for (uint32_t hub : dsv41_pf_chip_hubs(step, of.chip)) {
                write_tile_bytes(api, of.chip, hub, TT_DSV41_PF_LINE_ADDR, &home_line, sizeof(home_line));
                write_tile_bytes(api, of.chip, hub, TT_DSV41_PF_HUB_ENTRIES_ADDR, &hub_entries, sizeof(hub_entries));
                dsv41_pf_lay_steps(api, of.chip, hub, launched.homes[h].run.steps);
            }
            workers[of.chip] =
                dsv41_pf_load_home(api, step, of.chip, b.at, b.rings, nonce, launch_nonce, launched.homes[h].run);
        }
        make_lap("home's load");
        // With the lookups the home block's servers: a home chip's is its dealer's to start, the block's other chips'
        // are tiles of the launch.
        const std::vector<std::vector<uint32_t>> servers =
            dsv41_pf_lookups
                ? dsv41_pf_load_servers(api, step, bench.homes, users, nonce, steps,
                                        {launch_nonce, chain_loops ? chain_launch.loop_steps : steps, joins})
                : std::vector<std::vector<uint32_t>>(chips);
        for (size_t chip = 0; chip < chips; ++chip) {
            workers[chip].insert(workers[chip].end(), servers[chip].begin(), servers[chip].end());
        }
        make_lap("servers' loads");
        // The launch's scans: the home's top flag lines and its rows' slots of the selections' range zero, each
        // scanning chip's hubs' table, and its holder and scanners, tiles of the launch as the servers are. The
        // zeros begun beside the lay are whole here.
        std::vector<std::vector<uint32_t>> scanners(chips);
        if (!scans.empty()) {
            dsv41_pf_clear_tops(api, step, home, scan_sets);
        }
        dsv41_pf_joined(beside);
        // A scanning chip is one scan's (dsv41_pf_plan_scans): the scans are loaded side by side.
        dsv41_pf_parallel(scans.size(), [&](size_t i) {
            const Dsv41PfScanPlan &scan = scans[i];
            const TtDsv41PfHubEntries keys_to = dsv41_pf_scan_hub_entries(
                nonce, launch_homes[0].position, launch_homes[0].rows, first_layer, scan.layer);
            for (uint32_t hub : dsv41_pf_chip_hubs(step, scan.chip)) {
                write_tile_bytes(api, scan.chip, hub, TT_DSV41_PF_HUB_ENTRIES_ADDR, &keys_to, sizeof(keys_to));
            }
            scanners[scan.chip] = dsv41_pf_load_scan(
                api, step, scan, nonce, launch_nonce,
                dsv41_pf_scan_set_layers(scan, dsv41_pf_select_layer(bench), first_layer, passes), scan_sets.pieces);
            workers[scan.chip].insert(workers[scan.chip].end(), scanners[scan.chip].begin(), scanners[scan.chip].end());
        });
        if (bench.control == 18u) {
            const TtDsv41PfQFlag early{tt_nonce_add(layer, TT_DSV41_PF_WALK_SLOTS), 0u, 0u, 0u};
            write_tile_bytes(api, home, step.chips[home].owners[TT_DSV41_DEALER], dsv41_pf_deal_q_flag(0u, 0u), &early,
                             sizeof(early));
        }
        // A chip starts by its first worker's clock: its jobs and then its hubs, a chip with no job its hubs.
        std::vector<std::vector<uint32_t>> first = workers, rest = hubs;
        for (size_t chip = 0; chip < chips; ++chip) {
            if (workers[chip].empty()) {
                first[chip] = hubs[chip];
                rest[chip].clear();
            }
        }
        host.homes = lap();
        make_lap("scans' loads");
        if (bench.make != nullptr) {
            bench.make->at(Dsv41PfMakeStage::laid);
        }
        // A standing launch's tiles that wait for a make, this make's: the home chip's members and dealer and its
        // scans' holders and scanners; `late`, those of them loaded into the launch behind its start.
        std::vector<std::vector<uint32_t>> made(chips), late(chips);
        for (size_t chip = 0; standing != nullptr && chip < chips; ++chip) {
            made[chip] = scanners[chip];
            if (chip == home) {
                made[chip] = workers[chip];
            }
            for (uint32_t coord : made[chip]) {
                if (joins && !ep32_tile_waits(chip, coord)) {
                    late[chip].push_back(coord);
                }
            }
        }
        const auto go = joins ? std::chrono::steady_clock::time_point{}
                              : start_dsv41_launch(api, step, links, first, rest, "prefill pass");
        if (joins) {
            dsv41_pf_start_late(api, step, late);
        }
        // The make's go: to its tiles that wait, each unlike the go the tile last took, and behind the launch's first
        // make to the chains, free through the make's last step.
        for (size_t chip = 0; standing != nullptr && chip < chips; ++chip) {
            for (uint32_t coord : made[chip]) {
                standing->waiting[{chip, coord}] = TT_DSV41_PF_WAIT_GO + 1u + standing->makes;
            }
        }
        if (standing != nullptr) {
            dsv41_pf_go_out(api, made, TT_DSV41_PF_WAIT_GO + 1u + standing->makes);
        }
        if (joins) {
            const uint32_t to = standing->steps + steps;
            dsv41_pf_go_out(api, standing->workers, to < standing->bound ? dsv41_loop_free_to(to) : TT_DSV41_LOOP_FREE);
        }
        host.start = lap();
        host.lead = joins ? 0.0 : seconds_since(lapped, go);
        // The launch's tiles that hold a result: the chains' workers, the home chips' members and dealers and the
        // home block's servers.
        const std::vector<std::vector<uint32_t>> launch_tiles = workers;
        for (const Dsv41PfLaunchHome &of : launch_homes) {
            workers[of.chip].clear();
        }
        for (size_t chip = 0; chip < chips; ++chip) {
            workers[chip].resize(workers[chip].size() - servers[chip].size() - scanners[chip].size());
        }
        if (standing != nullptr && !joins) {
            standing->up = true;
            standing->nonce = nonce;
            standing->workers = workers;
            standing->hubs = hubs;
            standing->servers = servers;
        }
        // A home chip's tile by its part in the launch, where the step's plan names it an expert's member or an
        // owner; empty for a tile of the chains.
        const auto home_part = [&](size_t chip, uint32_t coord) -> std::string {
            const std::vector<uint32_t> &tiles = launch_tiles[chip];
            const size_t m = size_t(std::find(tiles.begin(), tiles.end(), coord) - tiles.begin());
            if (!workers[chip].empty() || m >= tiles.size()) {
                return "";
            }
            return "home chip " + std::to_string(chip) + "'s " +
                   (m + 1u == tiles.size()
                        ? "dealer"
                        : "member, quad " + std::to_string(m / units) + " unit " + std::to_string(m % units)) +
                   "; in the step's plan ";
        };
        // A stopped launch's report's lead: of the launch's tiles with an error of their own, the home chips' with
        // the chains', the first by its clock (dsv41_read_failed_tiles), the launch's failure, which most of the
        // others follow from.
        const auto failed_lead = [&](const std::vector<Dsv41FailedTile> &failed) -> std::string {
            if (failed.empty()) {
                return "no tile of the launch holds an error of its own; ";
            }
            char us[32];
            std::snprintf(us, sizeof(us), "%.1f", failed[0].us);
            const std::string room = failed[0].error == TT_EP32_ERROR_SELECT_CAPACITY
                                         ? dsv41_pf_tile_room(api, failed[0].chip, failed[0].coord, {}) + "; "
                                         : std::string();
            return "the first tile to fail by its clock is " + worker_name(failed[0].chip, failed[0].coord) + " (" +
                   home_part(failed[0].chip, failed[0].coord) + dsv41_role(step, failed[0].chip, failed[0].coord) +
                   "), error " + std::to_string(failed[0].error) + " " + us + " us from its start, of " +
                   std::to_string(failed.size()) + " tiles with an error of their own; " + room;
        };
        // A stopped launch's NoCs, read ahead of the rest of its report: the launch's failure alone where the host
        // has lost a chip (dsv41_pf_lost_chip), else every chip's (dsv41_pf_nocs_report; a control's stop reads none).
        const auto stopped_nocs = [&] {
            const std::string lost = dsv41_pf_lost_chip(api, step, launch_tiles);
            if (!lost.empty()) {
                throw std::runtime_error("prefill pass: launch " + std::to_string(line_launch) +
                                         " stopped and the host has lost a chip: " + lost);
            }
            return bench.control ? std::string() : dsv41_pf_nocs_report(api, chips);
        };
        // A paused walk: at each hold, once every chain worker has ended the step before and the host has idled the
        // pause, the step's tokens and the go to the next hold.
        for (uint32_t done = 1; bench.pause_ms && done < steps; ++done) {
            if (!dsv41_wait_step(api, workers, done, 5.0)) {
                throw std::runtime_error("prefill pass: launch " + std::to_string(line_launch) +
                                         ": the paused walk's chains did not come to their hold at step " +
                                         std::to_string(done) + edge_waits());
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(*bench.pause_ms));
            for (size_t chip : chain_chips) {
                dsv41_pf_lay_step_tokens(api, chip, held_tokens[chip], done);
            }
            dsv41_pf_go_out(api, workers, done + 1u < steps ? dsv41_loop_free_to(done + 1u) : TT_DSV41_LOOP_FREE);
        }
        // A home whose rows did not finish: what its dealer waits for, as the launch's failure.
        const auto home_stopped = [&](size_t h) {
            const Dsv41PfLaunchHome &of = launch_homes[h];
            const std::string nocs = stopped_nocs();
            const std::vector<Dsv41FailedTile> failed = dsv41_read_failed_tiles(api, step, launch_tiles, hubs);
            // Control 59's stop is its chip's dealer's, the first tile to fail.
            const bool dealer_first = !failed.empty() && failed[0].chip == pick_chip &&
                                      failed[0].coord == step.chips[pick_chip].owners[TT_DSV41_DEALER];
            // Controls 42 and 43's is one of its chip's owners', at its hook.
            const auto &pick_owners = step.chips[pick_chip].owners;
            const bool owner_first =
                !failed.empty() && failed[0].chip == pick_chip && failed[0].error == TT_EP32_ERROR_JOB &&
                std::find(pick_owners.begin(), pick_owners.end(), failed[0].coord) != pick_owners.end();
            const Dsv41PfQLacking lacking = dsv41_pf_q_lacking(api, step, of.chip, launched.homes[h].run);
            // Of several homes the one that stopped, and the hubs of the others that failed.
            std::string named, others;
            for (size_t o = 0; homes > 1u && o < homes; ++o) {
                const std::string refused =
                    dsv41_pf_q_lacking(api, step, launch_homes[o].chip, launched.homes[o].run).hubs;
                named = o == h ? "home chip " + std::to_string(of.chip) + ": " : named;
                others +=
                    o == h || refused.empty() ? "" : "; of home chip " + std::to_string(launch_homes[o].chip) + refused;
            }
            // Control 40's held launch must stop on its quad's row out of its order: any other stop is said to be one.
            const bool held = hold_stops && hold_cycles != 0u;
            const std::string elsewhere =
                held ? "the held launch must stop on its first quad's row out of its order and stopped elsewhere: "
                     : "";
            // The dealer's stop on a line that holds its slot's next run's layer (TT_DSV41_PF_DEAL_STAT_AHEAD).
            std::array<uint32_t, TT_DSV41_PF_DEAL_STATS> deal{};
            read_tile_bytes(api, of.chip, step.chips[of.chip].owners[TT_DSV41_DEALER], TT_DSV41_PF_DEAL_STATS_ADDR,
                            deal.data(), sizeof(deal));
            if (deal[TT_DSV41_PF_DEAL_STAT_AHEAD] != 0u) {
                const uint32_t row = deal[TT_DSV41_PF_DEAL_STAT_AHEAD] - 1u,
                               place = deal[TT_DSV41_PF_DEAL_STAT_AHEAD_PLACE];
                throw std::runtime_error(
                    "prefill pass: " + (bench.control ? "control " + std::to_string(bench.control) + ": " : "") +
                    named + elsewhere + "the home chip's dealer stopped: the flag line of run " +
                    std::to_string(row / of.rows) + "'s row " + std::to_string(row % of.rows) + ", place " +
                    std::to_string(place) + " holds the layer of run " + std::to_string(row / of.rows + launch_slots) +
                    ", which takes its slot again, before the row was dealt" +
                    (bench.control == 18u && row == 0u && place == 0u ? ", as it must" : ""));
            }
            const std::vector<Dsv41PfOrderStop> order = dsv41_pf_order_stops(api, step, of.chip);
            // Control 40: the held quad's four members and no other tile, each its TRISC0 at the launch's first
            // place, on one row two runs on or more.
            const auto held_as_must = [&] {
                const std::vector<Dsv41Member> &members = step.chips[of.chip].plan.members;
                const auto stopped = [&](size_t u) {
                    const TtDsv41PfOrder &o = order[u].order;
                    return order[u].coord == members[u].coord && o.reader == TT_DSV41_PF_READER_GATHER &&
                           o.row == order[0].order.row && o.row > 2u * of.rows && o.at.run == 0u && o.at.step == 0u &&
                           o.at.of_step == 0u && o.at.first == 0u;
                };
                bool as_must = held && order.size() == units;
                for (size_t u = 0; as_must && u < units; ++u) {
                    as_must = stopped(u);
                }
                return as_must;
            };
            if (!order.empty()) {
                throw std::runtime_error(
                    "prefill pass: " + (bench.control ? "control " + std::to_string(bench.control) + ": " : "") +
                    named + "the home chip's " + dsv41_pf_order_report(of.chip, order[0]) +
                    (held_as_must() ? ", and its quad's three other members' alike on that row, as it must"
                     : held         ? "; " + std::to_string(order.size()) + " tiles left such a stop: not the held " +
                                  "quad's four members' TRISC0 alone on one row two runs on, as it must be"
                            : ""));
            }
            const Dsv41PfMadeLacking unmade =
                source ? dsv41_pf_made_lacking(api, step, of, launched.homes[h].run) : Dsv41PfMadeLacking{};
            // Control 69: the dealer's gate lacks the tops of one scanner's unsent pieces, and no other. Control 70:
            // the scanners' q gate lacks the withheld member's index q piece, and no other, and the turn's slots'
            // compare names a slot without it.
            const Dsv41PfTopsLacking tops =
                scans.empty() ? Dsv41PfTopsLacking{}
                              : dsv41_pf_scan_tops_lacking(api, step, of.chip, scans, bench_homes[h].selections, nonce,
                                                           dsv41_pf_select_layer(bench), first_layer, passes);
            // Control 34: the first home lacks its second chain's rows from the first on, every place's, and the
            // stray home's hubs refused them. Control 61: the dealer's gate waits for the controls' job of the source
            // run, every job before it flagged, and its scanner has not run it. Control 64: the gate lacks the
            // step's last row at the short chip's place alone. Control 65: the first row that is none, every place's.
            const bool as_must =
                (bench.control == 1u && lacking.row == withheld.first + shape.block_rows &&
                 lacking.places == std::vector<uint32_t>{3u}) ||
                (bench.control == 64u && lacking.row == last_rows - 1u &&
                 lacking.places == std::vector<uint32_t>{pick_home.place}) ||
                (bench.control == 65u && lacking.row == last_rows && lacking.places.size() == places) ||
                (bench.control == 61u && unmade.lacks && unmade.run == source->run && unmade.job == bent_job &&
                 !unmade.ran) ||
                (bench.control == 69u && tops.one_scanner) ||
                (bench.control == 70u && tops.index.lacking == 1u && tops.index.first == withheld_line &&
                 tops.slots_differ) ||
                (bench.control == 6u && lacking.row == of.rows && lacking.places.size() == places) ||
                (bench.control == 34u && h == 0u && lacking.row == chain_lines[bent_chain].first_row &&
                 lacking.places.size() == places && !others.empty());
            const std::string chains_must =
                wave_control   ? dsv41_pf_waves_stopped(api, step, chain_chips, wave_bends, landers, nonce)
                : dots_control ? dots_as_must(nonce)
                : bench.control == 59u || bench.control == 41u ? (dealer_first ? stage_as_must(nonce) : std::string())
                : header_control                               ? (owner_first ? header_as_must(nonce) : std::string())
                : bench.control >= 34u                         ? std::string()
                : bench.control >= 11u                         ? stage_as_must(nonce)
                                                               : stopped_as_must(nonce);
            throw std::runtime_error(
                "prefill pass: " + (bench.control ? "control " + std::to_string(bench.control) + ": " : "") + named +
                failed_lead(failed) + elsewhere + dsv41_pf_q_lacking_words(lacking, launched.homes[h].run) +
                unmade.words + tops.words + lacking.hubs + others +
                (as_must ? ", as it must"
                 : !chains_must.empty()
                     ? "; on the chains " + chains_must + ", as it must"
                     : "; on the chains " + dsv41_first_failure(api, step, users, workers, nonce) + o_waits(nonce) +
                           dsv41_pf_q_waits_report(api, step, chain_chips, nonce, first_layer,
                                                   first_layer + lacking.run) +
                           dsv41_pf_q_jobs_report(api, step, chain_chips, lacking, line_launch) + "\n  " +
                           dsv41_pf_cast_resends_words(step, dsv41_pf_cast_resends(api, step, chain_chips, users)) +
                           dsv41_pf_cast_turns_words(api, step, chain_chips) +
                           dsv41_pf_fronts_report(api, step, chain_chips, nonce, first_layer,
                                                  first_layer + lacking.run) +
                           stage_waits(nonce) + dsv41_pf_unsent_report(api, step, chain_chips, nonce) +
                           dsv41_sum_records_report(api, step, chain_chips, users, nonce) + edge_waits() +
                           dsv41_failed_tiles(step, failed) + nocs +
                           dsv41_hang_report(api, step, ports, workers, users, nonce, dsv41_prefill_image())));
        };
        // A maker's launch stopped by a select's room is the prompt's: told by that name, for its server to refuse.
        const auto room_passed = [&] {
            const std::vector<Dsv41FailedTile> failed = bench.make != nullptr
                                                            ? dsv41_read_failed_tiles(api, step, launch_tiles, hubs)
                                                            : std::vector<Dsv41FailedTile>();
            if (!failed.empty() && failed[0].error == TT_EP32_ERROR_SELECT_CAPACITY) {
                throw Dsv41PfCapacity("prefill pass: " + dsv41_pf_tile_room(api, failed[0].chip, failed[0].coord, {}));
            }
        };
        for (size_t h = 0; h < homes; ++h) {
            try {
                dsv41_pf_finish_home(api, step, launch_homes[h].chip, nonce, "prefill pass", room_passed);
            } catch (const Dsv41PfCapacity &) {
                throw;
            } catch (const std::exception &) {
                // A maker's stopped launch is told by its home's own word: the bench's report reads the proxy's.
                if (bench.make != nullptr) {
                    throw;
                }
                home_stopped(h);
            }
            if (bench.make == nullptr) {
                launched.homes[h].stats = dsv41_pf_home_stats(api, step, launch_homes[h].chip);
            }
        }
        host.seen = lap() - host.lead;
        if (bench.control == 1u || bench.control == 6u || bench.control == 34u || (hold_stops && hold_cycles != 0u) ||
            wave_control || bench.control == 50u || bench.control == 52u || bench.control == 56u ||
            bench.control == 57u || bench.control == 59u || bench.control == 61u || bench.control == 69u ||
            bench.control == 70u || walk_control || part_control ||
            (bench.control >= 8u && bench.control != 20u && bench.control < 23u)) {
            throw std::runtime_error("prefill pass: control " + std::to_string(bench.control) +
                                     "'s launch finished: it must stop");
        }
        // Control 7's early o: its launch must stop on repackers that wait for run 1's layer's o, and on no other.
        const auto early_o_as_must = [&] {
            const std::vector<Dsv41PfOWait> waits =
                dsv41_pf_o_waits(api, step, chain_chips, nonce, first_layer, passes);
            const bool as_must = !waits.empty() && std::all_of(waits.begin(), waits.end(), [&](const Dsv41PfOWait &w) {
                return w.layer == first_layer + 1u;
            });
            return as_must ? dsv41_pf_o_waits_report(waits) + "\n  as it must" : std::string();
        };
        for (size_t h = 0; h < homes; ++h) {
            const size_t chip = launch_homes[h].chip;
            read_tile_bytes(api, chip, step.chips[chip].owners[TT_DSV41_DEALER], TT_DSV41_PF_DEAL_STATS_ADDR,
                            launched.homes[h].deal.data(), sizeof(launched.homes[h].deal));
        }
        // A standing launch's make ends with its chains at their hold behind its last step and its scans' tiles'
        // results; the launch stays up.
        if (standing != nullptr) {
            const uint32_t held = standing->steps + steps;
            const auto by = std::chrono::steady_clock::now() + std::chrono::seconds(3);
            if (!dsv41_pf_chains_held(api, step, chain_chips, held, by)) {
                throw std::runtime_error("prefill pass: the standing launch's chains did not come to their hold at "
                                         "step " +
                                         std::to_string(held) + edge_waits());
            }
            // A scanning chip's tiles' results are read through its own window: the chips' side by side.
            dsv41_pf_parallel(chips, [&](size_t chip) {
                for (uint32_t coord : scanners[chip]) {
                    (void)finish_ep32_job(api, chip, coord, nonce, by, "prefill pass, the scan's holder or scanner");
                }
            });
            host.results = lap();
            standing->steps = held;
            ++standing->makes;
            return launched;
        }
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
        for (size_t chip : chain_chips) {
            for (uint32_t coord : workers[chip]) {
                TtEp32Result result{};
                if (poll_result(api, chip, coord, TT_EP32_RESULT_ADDR, nonce, result, deadline) &&
                    result.error == TT_EP32_ERROR_NONE) {
                    hold_ep32_worker(api, chip, coord);
                    continue;
                }
                const std::string nocs = stopped_nocs();
                const std::string own = dsv41_failure(api, step, users, chip, coord, result, nonce);
                const bool root = !own.empty() && result.error != TT_EP32_ERROR_PEER;
                const std::string failed = root ? own : dsv41_first_failure(api, step, users, workers, nonce);
                const std::string must = bench.control == 7u ? early_o_as_must() : std::string();
                throw std::runtime_error(
                    "prefill pass: " + (bench.control ? "control " + std::to_string(bench.control) + ": " : "") +
                    failed_lead(dsv41_read_failed_tiles(api, step, launch_tiles, hubs)) +
                    "the home chip's rows are done and their o sent; on the chains " + failed +
                    (failed.empty() ? "" : "; ") + worker_name(chip, coord) +
                    (own.empty() ? " did not finish" : " failed") +
                    (must.empty()
                         ? o_waits(nonce) + "\n  " +
                               dsv41_pf_cast_resends_words(step, dsv41_pf_cast_resends(api, step, chain_chips, users)) +
                               dsv41_pf_cast_turns_words(api, step, chain_chips) + stage_waits(nonce) +
                               dsv41_pf_unsent_report(api, step, chain_chips, nonce) +
                               dsv41_sum_records_report(api, step, chain_chips, users, nonce) + edge_waits() + nocs +
                               dsv41_hang_report(api, step, ports, workers, users, nonce, dsv41_prefill_image())
                         : must));
            }
        }
        if (bench.control == 7u) {
            throw std::runtime_error("prefill pass: control 7's launch finished: it must stop");
        }
        for (size_t chip = 0; chip < chips; ++chip) {
            for (uint32_t coord : servers[chip]) {
                (void)finish_ep32_job(api, chip, coord, nonce, deadline, "prefill pass, Engram's server");
                hold_ep32_worker(api, chip, coord);
            }
            for (uint32_t coord : scanners[chip]) {
                (void)finish_ep32_job(api, chip, coord, nonce, deadline, "prefill pass, the scan's holder or scanner");
            }
        }
        for (const Dsv41PfScanPlan &scan : scans) {
            launched.scan.emplace_back();
            for (const Dsv41PfScanTile &tile : scan.tiles) {
                launched.scan.back().emplace_back();
                read_tile_bytes(api, scan.chip, tile.coord, TT_DSV41_PFS_STATS_ADDR, launched.scan.back().back().data(),
                                sizeof(launched.scan.back().back()));
            }
            launched.hold.emplace_back();
            read_tile_bytes(api, scan.chip, scan.holder, TT_DSV41_PFH_STATS_ADDR, launched.hold.back().data(),
                            sizeof(launched.hold.back()));
        }
        host.results = lap();
        launched.links = stop_dsv41_links(api, step, hubs, nonce,
                                          std::chrono::steady_clock::now() + std::chrono::seconds(2), "prefill pass");
        host.stopped = lap();
        // A walk: every chain worker and every home chip's member and dealer has ended every step.
        for (size_t h = 0; walk.looped() && h < homes; ++h) {
            const Dsv41StepChip &c = step.chips[launch_homes[h].chip];
            for (const Dsv41Member &m : c.plan.members) {
                workers[launch_homes[h].chip].push_back(m.coord);
            }
            workers[launch_homes[h].chip].push_back(c.owners[TT_DSV41_DEALER]);
        }
        if (walk.looped()) {
            launched.stepped = dsv41_pf_require_stepped(api, workers, steps);
        }
        // A maker's launch takes none of the bench's reads.
        if (bench.make != nullptr) {
            host.reads = lap();
            return launched;
        }
        for (uint32_t run = 0; run < passes; ++run) {
            launched.chain_times.emplace_back();
            launched.cohort_before.emplace_back();
            for (uint32_t block : chains) {
                if (run >= first_stamped) {
                    launched.chain_times.back().push_back(
                        dsv41_pf_chain_times(api, step, block, walk.chain_pass(run), walk.group));
                }
                if (walk.group > 1u && cycled(run)) {
                    launched.cohort_before.back().push_back(
                        dsv41_pf_chain_times(api, step, block, walk.chain_pass(run) - 1u, walk.group));
                }
            }
            for (size_t h = 0; h < homes; ++h) {
                const Dsv41PfLaunchHome &of = launch_homes[h];
                launched.homes[h].home_times.push_back(
                    kept(run) ? dsv41_pf_home_times(api, step, of.chip, of.rows, bench_homes[h].last_rows,
                                                    dsv41_pf_run_slot(launch_slots, walk.run(run)))
                              : Dsv41PfHomeTimes{});
            }
        }
        for (size_t chip : chain_chips) {
            launched.stage.push_back(dsv41_pf_read_stage(api, step, chip, landers[chip], step_passes - 1u));
        }
        // A walk's stage is read as its last step left it.
        if (walk.looped()) {
            launched.step_lines = dsv41_pf_step_lines(launched.stage, passes - 1u, steps);
            launched.most_taken =
                dsv41_pf_busiest(launched.stage, [](const Dsv41PfTakenRead &taken) { return size_t(taken.count); });
            launched.by_step = dsv41_pf_stages_by_step(std::move(launched.stage), passes - 1u, steps);
            launched.covered = dsv41_pf_first_covered(launched.by_step);
            launched.stage = launched.by_step.back();
        }
        launched.member_passes = dsv41_pf_member_passes(api, step, chain_chips, passes);
        launched.cast_resends = dsv41_pf_cast_resends(api, step, chain_chips, users);
        // A group's FFN half's stages are not read: its routes' stamps are of the pass that made them, a group before.
        for (uint32_t k = 1; k < passes; ++k) {
            if (cycled(k) && walk.group == 1u) {
                launched.ffn_times[k] = dsv41_pf_ffn_times(api, step, chain_chips, k);
            }
        }
        host.reads = lap();
        return launched;
    };
    // The first chain chip whose teams' records differ from the parks' rows of a step of the launch, the one whose
    // first cohort is the walk's step `first`: its pass p's parks are its cohort's walk step's proxy's of its layer
    // (step_parks; dsv41_pf_taken_differs), by name.
    const auto units_differ = [&](const std::vector<Dsv41PfStageRead> &stage, uint32_t first) {
        std::string differs;
        for (size_t i = 0; differs.empty() && i < stage.size(); ++i) {
            std::vector<std::array<uint16_t, TT_DSV41_PF_HELD>> of(step_passes);
            // A deal a pair: the pair's first pass's deal is of both passes' rows, its second's of none.
            const uint32_t deal = bench.pairs ? 1u : 0u;
            for (uint32_t p = walk.group; p < step_passes; ++p) {
                const auto &parks = step_parks[first + dsv41_pf_group_cohort(walk.group, p)];
                const std::array<uint16_t, TT_DSV41_PF_HELD> parked =
                    dsv41_pf_chip_park(parks[dsv41_pf_group_layer(walk.group, p)], stage[i].chip);
                std::array<uint16_t, TT_DSV41_PF_HELD> &dealt = of[dsv41_pf_deal_first(deal, p)];
                for (uint32_t h = 0; h < TT_DSV41_PF_HELD; ++h) {
                    dealt[h] = uint16_t(dealt[h] + parked[h]);
                }
            }
            differs = dsv41_pf_taken_differs(stage[i], of, walk.group,
                                             (stage[i].chip == pick_chip ? bend : plain).unit_teams);
        }
        return differs;
    };
    // The walk's step of the launch's last step's first cohort.
    const uint32_t last_first = walk_steps - walk.group;
    // Control 24: one line of a team's record on the controls' chip written over a row off, the first line of the
    // first team whose first line is a unit's; what the check of the units then names, which must be that line.
    const auto spoiled_named = [&](const std::vector<Dsv41PfStageRead> &stage) {
        const Dsv41PfStageRead &read =
            *std::find_if(stage.begin(), stage.end(), [&](const Dsv41PfStageRead &s) { return s.chip == pick_chip; });
        uint32_t t = 0;
        while (t < TT_DSV41_CHIP_EXPERTS &&
               (dsv41_pf_team_taken(read, t).lines.empty() || dsv41_pf_team_taken(read, t).lines[0].rows == 0u)) {
            ++t;
        }
        if (t == TT_DSV41_CHIP_EXPERTS) {
            throw std::runtime_error("prefill pass: control 24 needs a team of chip " + std::to_string(pick_chip) +
                                     " whose first line is a unit's");
        }
        const Dsv41PfTakenRead &taken = dsv41_pf_team_taken(read, t);
        TtDsv41PfTaken line = taken.lines[0];
        line.rows = uint8_t(line.rows == 1u ? 2u : line.rows - 1u);
        write_tile_bytes(api, pick_chip, taken.coord, dsv41_pf_taken(0u), &line, sizeof(line));
        const std::string named =
            units_differ({dsv41_pf_read_stage(api, step, pick_chip, landers[pick_chip], passes - 1u)}, last_first);
        const std::string must = "chip " + std::to_string(pick_chip) + ": team " + std::to_string(t) +
                                 " (its member 0 " + worker_name(pick_chip, taken.coord) + ") took " +
                                 dsv41_pf_taken_name(line) + "; the park holds";
        if (named.compare(0, must.size(), must) != 0) {
            throw std::runtime_error("prefill pass: control 24 must name \"" + must +
                                     "\"; the check of the units names: " + (named.empty() ? "nothing" : named));
        }
        return named;
    };

    // What a launch's compares name: the run rows that differ from the proxy, by where: each run's ring on the home
    // chip and, where its slot still holds it (`kept`), its slots and made entries, and the last pass's o and stages
    // on the chains (a chain's chips hold the launch's last pass). A control names its own.
    struct NamedRun {
        std::vector<uint32_t> slots, entries;
        bool ring;
        // A source run's: what its chains' jobs made, where the home chip's landers left it.
        Dsv41PfMadeDiffers made = {};
        bool operator==(const NamedRun &) const = default;
    };
    struct Named {
        std::vector<NamedRun> runs;
        std::vector<uint32_t> o;
        Dsv41PfChainRows chain;
        bool operator==(const Named &) const = default;
    };
    // Of a launch in pairs, which rows each stage is compared for (dsv41_pf_wave_held); nothing of a launch of one.
    const uint32_t held_first = shape.block_rows - dsv41_pair_block_rows(shape);
    const std::string by_pair =
        shape.pairs == 1u ? std::string()
        : bench.fronts
            ? " (the pipelined front: a chain's front slots hold every wave's x_attn, q_a, kv, q and o pieces, "
              "compared for every row; its one back slot holds its last pair's wo_a and wo_b, compared for block "
              "rows " +
                  std::to_string(held_first) + " on of a chain's " + std::to_string(shape.block_rows) +
                  "; an earlier pair's wo_a and wo_b are not compared, their effect is, by row, in the streams, the "
                  "squares and the next rows)"
            : " (a chain's slots hold its last pair's rows alone: x_attn, q_a, kv, q, the o pieces, wo_a and wo_b "
              "are compared for block rows " +
                  std::to_string(held_first) + " on of a chain's " + std::to_string(shape.block_rows) +
                  ", and what a record, an owner, a summer or the home chip keeps by row for every row, " +
                  std::to_string(held_first) + " of earlier pairs and " + std::to_string(dsv41_pair_block_rows(shape)) +
                  " of the last a chain; an earlier pair's x_attn, q_a, kv and q are not compared on the chain, "
                  "their effect is, by row, in the home chip's slots; its o pieces, wo_a and wo_b are not compared, "
                  "their effect is, by row, in the streams, the squares and the next rows)";
    const auto describe = [&](const Named &n) {
        std::string s;
        for (uint32_t run = 0; run < n.runs.size(); ++run) {
            s += "layer " + std::to_string(run + 1u) +
                 (kept(run) ? ": rows whose slots in the home chip's DRAM differ from the proxy's pieces: " +
                                  dsv41_pf_listed(n.runs[run].slots) +
                                  "; whose made entries do: " + dsv41_pf_listed(n.runs[run].entries) + ";"
                            : ": its slots and made entries written over by layer " +
                                  std::to_string(run + 1u + launch_slots) + "'s;") +
                 " the ring written back " + (n.runs[run].ring ? "differs" : "is the proxy's") + "; ";
            const Dsv41PfMadeDiffers &made = n.runs[run].made;
            s += lay_of(run) != lays.end()
                     ? "its chains' jobs' entries that differ in the cache tiles: " + dsv41_pf_listed(made.cache) +
                           ", in the main KV: " + dsv41_pf_listed(made.kv) +
                           "; jobs whose keys on the dealer do: " + dsv41_pf_listed(made.keys) +
                           ", in the source's keys' range: " + dsv41_pf_listed(made.stored) +
                           "; the stream's state ring " + (made.ring ? "differs" : "is the proxy's") + "; "
                     : "";
        }
        s += "layer " + std::to_string(n.runs.size()) +
             " on the chains: rows whose o pieces differ where they landed: " + dsv41_pf_listed(n.o);
        for (size_t stage = 0; stage < dsv41_pf_chain_stages; ++stage) {
            s += std::string("; ") + dsv41_pf_chain_stage_names[stage] + ": " + dsv41_pf_listed(n.chain[stage]);
        }
        return s + by_pair;
    };
    // What follows a row's o on its chain: the attention site's partials and mix are of the streams before it.
    constexpr std::array<Dsv41PfChainStage, 5> past_o = {
        dsv41_pf_stage_wo_a, dsv41_pf_stage_wo_b, dsv41_pf_stage_streams, dsv41_pf_stage_squares, dsv41_pf_stage_next};
    // What a row's FFN half's output reaches before its o: its own stages of the next layer.
    constexpr std::array<Dsv41PfChainStage, 6> past_ffn = {dsv41_pf_stage_ranks, dsv41_pf_stage_x_attn,
                                                           dsv41_pf_stage_q_a,   dsv41_pf_stage_kv,
                                                           dsv41_pf_stage_q,     dsv41_pf_stage_mix};
    std::vector<uint32_t> wo_a_rows(bench.control == 3u ? shape.block_rows : 0u);
    std::iota(wo_a_rows.begin(), wo_a_rows.end(), 2u * shape.block_rows);
    // Controls 32 and 33 give every row of the run another layer's sinks or kv_norm.
    const bool table_control = bench.control == 32u || bench.control == 33u;
    std::vector<uint32_t> table_rows(table_control ? rows : 0u);
    std::iota(table_rows.begin(), table_rows.end(), 0u);
    // Control 63's bent entry of the source run's made entries, its job's first, and the rows that select it: every
    // row that sees it.
    const uint32_t bent_entry =
        bench.control == 63u ? bench_homes[0].expected[source->run].made.job_first[bent_job] : 0u;
    std::vector<uint32_t> selecting;
    for (uint32_t r = 0; bench.control == 63u && r < rows; ++r) {
        const Dsv41PfMade &made = bench_homes[0].expected[source->run].made;
        if (made.seen(dsv41_pf_chain_position(position, r)) > made.first + bent_entry) {
            selecting.push_back(r);
        }
    }
    const std::vector<uint32_t> o_rows =
        bench.control == 2u    ? shadowed_by(is_swapped)
        : bench.control == 3u  ? wo_a_rows
        : bench.control == 63u ? selecting
        : table_control        ? table_rows
        : bench.control == 5u || bench.control == 29u || bent_control
            ? shadowed_by([&](uint32_t row) { return std::binary_search(wrong_rows.begin(), wrong_rows.end(), row); })
            : std::vector<uint32_t>{};
    Named must{std::vector<NamedRun>(passes), {}, {}};
    must.runs[0] = {swapped_rows, swapped_rows, false};
    must.runs.back().slots.insert(must.runs.back().slots.end(), wrong_rows.begin(), wrong_rows.end());
    must.runs.back().entries = must.runs.back().slots;
    // The ring written back is the run's last TT_DSV41_WINDOW_SLOTS rows' made entries: it differs with one of them.
    must.runs.back().ring = std::any_of(must.runs.back().entries.begin(), must.runs.back().entries.end(),
                                        [&](uint32_t row) { return row + TT_DSV41_WINDOW_SLOTS >= rows; });
    // Control 33's entries are all made under the other kv_norm, and the ring written back holds the last of them.
    if (bench.control == 33u) {
        must.runs[0] = {{}, table_rows, true};
    }
    // Control 63's entry is not the proxy's where the landers left it, nor its job's keys (a key rotates as its entry).
    if (bench.control == 63u) {
        must.runs[source->run].made = {{bent_entry}, {bent_entry}, {bent_job}, false, {bent_job}};
    }
    must.o = bench.control == 3u ? std::vector<uint32_t>{} : o_rows;
    for (Dsv41PfChainStage stage : past_o) {
        must.chain[stage] = o_rows;
    }
    for (Dsv41PfChainStage stage : past_ffn) {
        must.chain[stage] = wrong_rows;
    }
    // A start has no FFN half: no rank's output to name.
    if (passes == 1u) {
        must.chain[dsv41_pf_stage_ranks].clear();
    }
    // By home: the controls' home's, and of every other home nothing. Control 35 names each exchanged row's o and
    // what follows it on its chain, the other's there; the homes' own rows, slots and entries are the proxies'.
    std::vector<Named> musts(homes, Named{std::vector<NamedRun>(passes), {}, {}});
    musts[0] = must;
    for (size_t h = 0; bench.control == 35u && h < exchanged.size(); ++h) {
        musts[h].o = {exchanged[h]};
        for (Dsv41PfChainStage stage : past_o) {
            musts[h].chain[stage] = {exchanged[h]};
        }
    }
    // A copies' control's rows lie anywhere in the run: what follows a row's o is then read as named when its rows are
    // the bent ones and rows whose windows hold them, and x_attn when its rows are bent ones (a wo_a lands over the
    // others').
    const auto read_rows_as = [&](Named got, const std::vector<uint32_t> &wrong, const std::vector<uint32_t> &shadow) {
        const auto within = [](const std::vector<uint32_t> &named, const std::vector<uint32_t> &of) {
            return std::includes(of.begin(), of.end(), named.begin(), named.end());
        };
        const auto shadowed = [&](std::vector<uint32_t> &named) {
            named = within(named, shadow) && within(wrong, named) ? shadow : named;
        };
        shadowed(got.o);
        for (Dsv41PfChainStage stage : past_o) {
            shadowed(got.chain[stage]);
        }
        std::vector<uint32_t> &x_attn = got.chain[dsv41_pf_stage_x_attn];
        x_attn = within(x_attn, wrong) ? wrong : x_attn;
        return got;
    };
    const auto read_as = [&](const Named &got) { return bent_control ? read_rows_as(got, wrong_rows, o_rows) : got; };
    // Controls 51 and 53 bend the controls' chip's place's partials of run rows 0 to 31 at the launch's first site,
    // the first pass's attention site, whose mix makes those rows' streams: the rows differ from the last pass's FFN
    // site on (the experts' outputs, its partials and mix, the stages and q pieces after it), and what follows a
    // row's o for every row whose window holds one of them. They must name that and no more, read as a copies'
    // control's rows.
    const std::vector<uint32_t> dots_shadow = shadowed_by([&](uint32_t row) { return row < TT_DSV41_HC_PIECE_ROWS; });
    Named dots_must{std::vector<NamedRun>(passes), dots_shadow, {}};
    dots_must.runs.back() = {dot_piece_rows, dot_piece_rows, false};
    for (Dsv41PfChainStage stage : past_o) {
        dots_must.chain[stage] = dots_shadow;
    }
    for (Dsv41PfChainStage stage : past_ffn) {
        dots_must.chain[stage] = dot_piece_rows;
    }
    dots_must.chain[dsv41_pf_stage_ffn] = dot_piece_rows;
    const std::string control =
        bench.control == 51u ? "chip " + std::to_string(pick_chip) +
                                   "'s dot member reads its first piece's rows of the first site before their flags"
        : bench.control == 53u ? "chip " + std::to_string(pick_chip) +
                                     "'s dot member sends its first piece's partials of the first site to the "
                                     "owner's other buffer"
        : bench.control == 54u ? "the proxies' sites' dots on a summer's arithmetic, which no dot member runs"
        : bench.control == 60u ? "the proxies' rows' sums of squares with one lane of each row's first chunk bent, "
                                 "its first value left out"
        : bench.control == 2u  ? "two groups' run rows swapped on chip " + std::to_string(swap_chip)
        : bench.control == 3u  ? "a wo_a member of chip " + std::to_string(wo_a_chip) + " on another place's sections"
        : bench.control == 4u  ? "the landers' flags ahead of their pieces' writes"
        : bench.control == 5u  ? "release expert " + std::to_string(pick_expert) + "'s place moved a slot on chip " +
                                    std::to_string(pick_chip) + "'s owner " + std::to_string(pick_home.owner)
        : bench.control == 20u ? "the window members' entries flagged under the launch's nonce in every run"
        : hold_control
            ? std::string("the home chip's first quad held off the rows until its next is a row two runs on") +
                  (bench.control == 66u ? ", its members' run jobs laid a whole step in a part step"
                   : last_rows != rows  ? ", in a part step: its members' places step over the runs it took no row of"
                                        : "")
        : bench.control == 45u ? "every chain chip's count of slot 0's q_b jobs done laid a layer's ahead"
        : cast_control         ? "one caster of chip " + std::to_string(pick_chip) +
                             "'s first cast request withheld, its half's go's packet in the first launch and "
                             "a strip's read in the second"
        : bench.control == 23u ? "team " + std::to_string(bent_team) + " of chip " + std::to_string(pick_chip) +
                                     " no unit team: by its record its lines are the END line alone"
        : bench.control == 24u ? "a line of a team's record on chip " + std::to_string(pick_chip) +
                                     " written over once the launch had matched"
        : bench.control == 35u
            ? "run row " + std::to_string(exchanged[0]) + " of home chip " + std::to_string(home) + " and run row " +
                  std::to_string(exchanged[1]) + " of home chip " + std::to_string(launch_homes[stray_home].chip) +
                  " exchange their tasks' places on their chains"
        : bench.control == 27u ? "chip " + std::to_string(pick_chip) + "'s held expert " + std::to_string(bent_held) +
                                     ", its copy of release expert " + std::to_string(bent_expert) +
                                     ", laid from the strips of the layer before"
        : copy_control
            ? "chip " + std::to_string(pick_chip) + "'s held expert " + std::to_string(bent_held) +
                  ", its copy of release expert " + std::to_string(bent_expert) + ", with the base of held expert " +
                  std::to_string(bent_from) + " in its members' held bases' tables"
        : bench.control == 29u ? "run row " + std::to_string(pick_row) + "'s token off by an id in its user's line"
        : bench.control == 41u ? "chip " + std::to_string(pick_chip) +
                                     "'s dealer leaves its teams' taken lines at a step past the first "
                                     "(TT_DSV41_PF_DEAL_NO_TAKEN, a switch in a served image, owed to the control "
                                     "image)"
        : header_control ? "chip " + std::to_string(pick_chip) + "'s token table's header laid " +
                               (bench.control == 42u ? "with another launch's nonce" : "a step short")
        : bench.control == 58u ? "chip " + std::to_string(pick_chip) +
                                     "'s dealer held at its start of every step past the first until a caster's "
                                     "request is open (TT_DSV41_PF_DEAL_LATE, a switch in a served image, owed to "
                                     "the control image)"
        : bench.control == 59u ? "chip " + std::to_string(pick_chip) +
                                     "'s first hub's lander's request line laid open before the begin, its deal no "
                                     "layer of the step"
        : bench.control == 63u ? "the source run's job " + std::to_string(bent_job) + "'s first entry, chip " +
                                     std::to_string(pick_chip) + "'s chip user " + std::to_string(bent_user) +
                                     "'s, laid in its job's block with the RoPE row of a position " +
                                     std::to_string(dsv41_pf_bent_rope_positions) + " on"
        : cohort_control ? "the proxy's last cohort's last layer made on the hand-off of the cohort before's layer "
                           "before (its next rows, their streams and squares), which a launch that reads a "
                           "cohort's hand-off from another cohort would match"
        : lane_control   ? "chip " + std::to_string(pick_chip) + "'s held expert " + std::to_string(bent_held) +
                             ", its lane of release expert " + std::to_string(bent_expert) +
                             ", with the base of held expert " + std::to_string(bent_from) + " on its members"
        : table_control
            ? std::string("the home chip's members' word of ") + (bench.control == 32u ? "the sinks" : "kv_norm") +
                  " naming the row of the layer after the launch's first"
            : "";
    // Control 58: the requests the controls' chip's dealer found open at its starts of a step and kept, as the
    // control's words; none kept is the control's failure.
    const auto kept_open = [&](const std::vector<Dsv41PfStageRead> &stage) {
        const Dsv41PfStageRead &read =
            *std::find_if(stage.begin(), stage.end(), [&](const Dsv41PfStageRead &s) { return s.chip == pick_chip; });
        if (read.dealer.kept == 0u) {
            throw std::runtime_error("prefill pass: control 58: the launch matches and chip " +
                                     std::to_string(pick_chip) +
                                     "'s dealer kept no open request: its held start must find one");
        }
        return "; its dealer found " + std::to_string(read.dealer.kept) + " requests open over the walk's " +
               std::to_string(steps - 1u) + " such starts and kept them, and the walk ended";
    };
    // What the controls' chip's teams' records must show of the bent copy's units, and do: control 25's a team's
    // first line, control 26's every one planned by a NEXT.
    const auto bent_units = [&](const std::vector<Dsv41PfStageRead> &stage) {
        const Dsv41PfStageRead &read =
            *std::find_if(stage.begin(), stage.end(), [&](const Dsv41PfStageRead &s) { return s.chip == pick_chip; });
        const Dsv41PfHeldUnits bent = dsv41_pf_held_units(read, bent_held),
                               all = dsv41_pf_held_units(read, TT_DSV41_PF_HELD);
        if (bench.control == 25u ? bent.first == 0u : bent.first != 0u || bent.next == 0u) {
            throw std::runtime_error(
                "prefill pass: control " + std::to_string(bench.control) + " needs held expert " +
                std::to_string(bent_held) + "'s units on chip " + std::to_string(pick_chip) +
                (bench.control == 25u ? " a team's first line" : " every one planned by the line before's NEXT") +
                ": " + std::to_string(bent.first) + " were a first line, " + std::to_string(bent.next) +
                " planned by a NEXT");
        }
        return "; by the teams' records " + std::to_string(bent.first) + " of its units were a team's first line " +
               "(the ring started over on the table's base) and " + std::to_string(bent.next) +
               " planned by the line before's NEXT, and the chip's other units of held experts past decode's bases (" +
               std::to_string(all.first - bent.first) + " a first line, " + std::to_string(all.next - bent.next) +
               " planned by a NEXT) are of rows that match";
    };

    // How the FFN half's rows go, said in every report of a two-pass launch.
    const std::string ffn_by =
        bench.load
            ? "by the routers' own routes under the load's plan's places, a table a layer slot and chain (the " +
                  std::to_string(TT_DSV41_BLOCK_CHIPS * TT_DSV41_CHIP_EXPERTS) +
                  " experts homed on the home block in the chain chips' first " +
                  std::to_string(TT_DSV41_PF_RUN_LANES) +
                  " lanes and each slot's static table's in the lanes a chip's buckets leave it, each on the release's "
                  "strips as the load laid them, none written)"
        : routes ? "by the routers' own routes under the launch's places, a table a layer and chain (the " +
                       std::to_string(TT_DSV41_BLOCK_CHIPS * TT_DSV41_CHIP_EXPERTS) +
                       " experts homed on the home chip's block held as copies on the chains' chips, " +
                       std::to_string(TT_DSV41_PF_BUCKET_COPIES) + " a chip" +
                       (bench.heat.empty()
                            ? ", each chip laid as one that holds an Engram bucket: " +
                                  std::to_string(TT_DSV41_CHIP_EXPERTS + TT_DSV41_PF_BUCKET_COPIES) + " held experts"
                            : ", and of each layer the static table's copies, fitted from the rows of " + bench.heat +
                                  ", at most " + std::to_string(TT_DSV41_PF_COPIES - TT_DSV41_PF_BUCKET_COPIES) +
                                  " a chip, each chip laid as one with no bucket: up to " +
                                  std::to_string(TT_DSV41_PF_HELD) + " held experts") +
                       ", each on its own strips as a load lays them)"
        : bench.hot ? "by --hot's host-laid picks of " + std::to_string(bench.hot) +
                          " hot rows (that flag's bench input; its device producer: the routes of weights that "
                          "route so)"
                    : "by --picks' host-laid picks of " + dsv41_pf_picks_path +
                          " under the launch's places, held copies folded onto teams (that flag's bench "
                          "input; its device producer: the routes of weights that route so)";
    // What launch `nonce` left of home `h`'s rows, against its proxies.
    const auto named_of = [&](size_t h, uint32_t nonce) {
        const Dsv41PfLaunchHome &of = last_homes[h];
        const Dsv41PfBenchHome &b = bench_homes[h];
        Named got{{},
                  dsv41_pf_o_differ(api, b.pieces, b.expected.back().o),
                  dsv41_pf_chains_differ(api, step, sources, of.chains, b.expected.back(), step_passes - 1u, walk.group,
                                         b.last_rows)};
        for (uint32_t k = 0; k < passes; ++k) {
            const uint32_t slot = dsv41_pf_run_slot(launch_slots, walk.run(k));
            NamedRun named{{}, {}, false};
            if (kept(k)) {
                named.slots = dsv41_pf_slots_differ(api, of.chip, b.q_dram, b.expected[k], slot, b.last_rows);
                for (uint32_t p : dsv41_pf_faces_differ(api, of.chip, b.face_tiles, dsv41_pf_layer_face_slot + slot,
                                                        b.expected[k].strip, of.position, b.last_rows,
                                                        dsv41_pf_run_nonce(nonce, walk.run(k)))) {
                    named.entries.push_back(p - of.position);
                }
            }
            std::vector<uint8_t> rung(b.rings_after[k].size());
            dsv41_pf_run_ring_pieces(k, [&](uint32_t coord, uint32_t addr, size_t from) {
                read_tile_bytes(api, of.chip, coord, addr, rung.data() + from, TT_DSV41_PF_RING_PIECE_BYTES);
            });
            named.ring = rung != b.rings_after[k];
            if (lay_of(k) != lays.end()) {
                named.made = dsv41_pf_made_differs(api, step, of.chip, *lay_of(k), b.expected[k].made,
                                                   k == lays.back().run, launch_homes[h].position);
            }
            got.runs.push_back(std::move(named));
        }
        return got;
    };
    // Control 40's hold from its unheld launch's stamps, on the home chip's dealer's clock from the go: to midway
    // between the deal of the first row two runs on and the launch's last deal, so that the held quad's next deal is
    // a row between them.
    const auto hold_of = [&](const Launch &unheld) {
        const std::vector<Dsv41PfHomeTimes> &times = unheld.homes[0].home_times;
        const auto dealt = [&](uint32_t run, uint32_t row) {
            return times[run].flags[size_t(row) * places + TT_DSV41_PF_Q_FLAG_DEALT].dealer - times[run].go;
        };
        const uint32_t two_on = dealt(TT_DSV41_PF_WALK_SLOTS, 0u), ended = dealt(passes - 1u, last_rows - 1u);
        if (two_on >= ended) {
            throw std::runtime_error("prefill pass: control " + std::to_string(bench.control) +
                                     ": the unheld launch's dealer stamped run " +
                                     std::to_string(TT_DSV41_PF_WALK_SLOTS) + "'s first deal " +
                                     std::to_string(two_on) + " cycles after the go and its last " +
                                     std::to_string(ended) + ": no time between them to end a hold in");
        }
        const uint32_t hold = two_on + (ended - two_on) / 2u;
        std::printf("prefill pass, control %u: the unheld launch matches the proxy; on the home chip's dealer's clock "
                    "run %u's first row was dealt %.0f us after the go and the launch's last row %.0f us after it: "
                    "the first quad is held %.0f us from its first deal\n",
                    bench.control, TT_DSV41_PF_WALK_SLOTS, two_on / mhz, ended / mhz, hold / mhz);
        return hold;
    };
    // A walk of one pass a step leaves the step before the last's run in a home chip's other slot, and a group its
    // cohort before the last's last run (Dsv41PfLaunchSteps before_kept): the rows of home `h` whose slots and made
    // entries there differ from that step's proxy's last pass.
    const auto before_named = [&](size_t h, uint32_t nonce) {
        const Dsv41PfLaunchHome &of = last_homes[h];
        const Dsv41PfBenchHome &b = bench_homes[h];
        const Dsv41PfPassExpected &before = b.before.back();
        const uint32_t run = walk.runs() - TT_DSV41_PF_WALK_SLOTS, slot = dsv41_pf_run_slot(launch_slots, run),
                       from = of.position - of.rows;
        NamedRun named{dsv41_pf_slots_differ(api, of.chip, b.q_dram, before, slot, of.rows), {}, false};
        for (uint32_t p : dsv41_pf_faces_differ(api, of.chip, b.face_tiles, dsv41_pf_layer_face_slot + slot,
                                                before.strip, from, of.rows, dsv41_pf_run_nonce(nonce, run))) {
            named.entries.push_back(p - from);
        }
        return named;
    };
    // What a finished walk left beside its last step's stages, as its line's words; one that is not the walk's is
    // the launch's failure by name: each home chip's dealer's runs dealt whole, each chain chip's dealer's deals over
    // the launch, and each team's taken word, its last step's (dsv41_pf_taken_words_differ).
    const auto walk_left = [&](const Launch &launched) {
        const uint32_t deals = steps * (passes - 1u),
                       last_step = tt_nonce_add(launched.nonce, (steps - 1u) * TT_DSV41_STEP_NONCES);
        // A step of one pass deals nothing and its dealer writes no taken line: the word is the host's lay.
        const uint32_t taken_from = passes > 1u ? last_step : launched.nonce;
        for (size_t h = 0; h < homes; ++h) {
            const uint32_t dealt = launched.homes[h].deal[TT_DSV41_PF_DEAL_STAT_RUNS];
            if (dealt != walk.runs()) {
                throw std::runtime_error("prefill pass: the launch finished and home chip " +
                                         std::to_string(launch_homes[h].chip) + "'s dealer dealt " +
                                         std::to_string(dealt) + " of the walk's " + std::to_string(walk.runs()) +
                                         " runs whole");
            }
        }
        for (const Dsv41PfStageRead &read : launched.stage) {
            const std::string differs = dsv41_pf_taken_words_differ(api, read, taken_from);
            if (read.dealer.deals != deals || !differs.empty()) {
                throw std::runtime_error("prefill pass: the launch finished and chip " + std::to_string(read.chip) +
                                         "'s dealer made " + std::to_string(read.dealer.deals) +
                                         " deals of the walk's " + std::to_string(deals) +
                                         (differs.empty() ? "" : "; " + differs));
            }
        }
        // The steps the check of the units covers, and the busiest team's lines of one of them.
        Dsv41PfBusiest step_most;
        uint32_t most_step = launched.covered;
        for (uint32_t s = launched.covered; s < steps; ++s) {
            const Dsv41PfBusiest of =
                dsv41_pf_busiest(launched.by_step[s], [](const Dsv41PfTakenRead &taken) { return taken.lines.size(); });
            most_step = of.lines > step_most.lines ? s : most_step;
            step_most = of.lines > step_most.lines ? of : step_most;
        }
        char covered[256];
        std::snprintf(covered, sizeof(covered),
                      launched.covered == 0u
                          ? "every step, steps %u to %u"
                          : "steps %u to %u alone, the records' rings having lost lines of the steps before them",
                      launched.covered, steps - 1u);
        char text[2560];
        std::snprintf(text, sizeof(text),
                      "   the walk: %u steps of %u rows, the compared step its last (step %u, from position %u; the "
                      "steps before it are compared by shorter launches); %zu tiles ended every step by their own "
                      "count (the chains' chips' members and owners, the home chips' members and dealers); a home "
                      "chip's dealer dealt %u runs whole, a chain chip's dealer made %u deals over the launch; the "
                      "%zu teams' taken words are each its last step's first place (%s) and as many places on as its "
                      "record holds lines of that step and its dealer cast it; the teams' records' lines by step: %s; "
                      "the check of the units reads each step's lines of the teams' records against that step's "
                      "proxy's parks, the earliest first: %s; the busiest team's lines of a step %zu (chip %zu's "
                      "team %u, step %u) and of the launch %zu (chip %zu's team %u), of the %u a record's ring holds\n",
                      steps, rows, steps - 1u, last_homes[0].position, launched.stepped, walk.runs(), deals,
                      launched.stage.size() * TT_DSV41_CHIP_EXPERTS,
                      passes > 1u ? "the step's nonce, its dealer's write at the step's start"
                                  : "the launch's nonce, the host's lay: a step of one pass deals nothing",
                      launched.step_lines.empty() ? "not whole in the records' rings"
                                                  : dsv41_pf_joined(launched.step_lines).c_str(),
                      covered, step_most.lines, step_most.chip, step_most.team, most_step, launched.most_taken.lines,
                      launched.most_taken.chip, launched.most_taken.team, TT_DSV41_PF_TAKEN_LINES);
        return std::string(text);
    };
    // What a finished group left beside its last cohort's stages, as its line's words; one that is not the group's is
    // the launch's failure by name: each home chip's dealer's runs dealt whole and each chain chip's dealer's deals,
    // one a pass past the cohorts' starts.
    const auto group_left = [&](const Launch &launched) {
        const uint32_t deals = step_passes - walk.group, dealt = walk.runs();
        for (size_t h = 0; h < homes; ++h) {
            const uint32_t whole = launched.homes[h].deal[TT_DSV41_PF_DEAL_STAT_RUNS];
            if (whole != dealt) {
                throw std::runtime_error("prefill pass: the launch finished and home chip " +
                                         std::to_string(launch_homes[h].chip) + "'s dealer dealt " +
                                         std::to_string(whole) + " of the group's " + std::to_string(dealt) +
                                         " runs whole");
            }
        }
        for (const Dsv41PfStageRead &read : launched.stage) {
            if (read.dealer.deals != deals) {
                throw std::runtime_error("prefill pass: the launch finished and chip " + std::to_string(read.chip) +
                                         "'s dealer made " + std::to_string(read.dealer.deals) +
                                         " deals of the group's " + std::to_string(deals));
            }
        }
        const Dsv41PfBusiest most = dsv41_pf_busiest(launched.stage, dsv41_pf_deal_lines);
        char text[1536];
        std::snprintf(text, sizeof(text),
                      "   the group: %u cohorts of %u rows in one step, the walk's steps from position %u; the "
                      "chains' %u passes and the home chip's %u runs are each a layer's of each cohort in turn (pass "
                      "p is layer p / %u of cohort p mod %u); the compared cohort is the last (from position %u), "
                      "and of the cohort before it its last layer's slots and made entries in the home chip's other "
                      "slot and its units, by the teams' records against its own proxy's parks; the home chip's "
                      "dealer dealt %u runs whole and a chain chip's dealer made %u deals; a team's most lines of a "
                      "deal %zu (chip %zu's team %u), of the %u places its dealer keeps ahead; a layer's E and C are a "
                      "pass's, after the pass before's last site in time (the cohort before's), and a start has none; "
                      "a summer's counts of its read-ins and write-backs are not held and no layer's units', turns' "
                      "or FFN stages' lines are read: not built over a group\n",
                      walk.group, rows, position, step_passes, walk.runs(), walk.group, walk.group,
                      last_homes[0].position, dealt, deals, most.lines, most.chip, most.team, TT_DSV41_MOE_LINES_AHEAD);
        return std::string(text);
    };
    // A walk's lay, said with the line's own words: what a launch lays for its steps and when.
    const auto walk_laid = [&] {
        const size_t step_rows = chains.size() * shape.block_rows;
        char text[2048], rows_laid[640] = "";
        if (!bench.load) {
            std::snprintf(rows_laid, sizeof(rows_laid),
                          "; on synthetic weights its steps' rows' embedding rows, %zu of them (%u steps of the "
                          "chains' %zu rows, a row its token's, the tokens distinct over the steps, a random x a "
                          "step), and on every chain chip both RoPE tables' rows of its chain's %u rows' positions "
                          "at each step, all laid once before the first launch's begin: no launch lays one",
                          steps * step_rows, steps, step_rows, shape.block_rows);
        }
        std::snprintf(text, sizeof(text),
                      "prefill pass: the launch is a walk of %u steps of those rows from that position, a looped "
                      "launch on the chains and %u runs on a home chip's one job, its us a row over the walk's rows; "
                      "laid before each launch's begin: every chain chip's first step's positions (the schedule's "
                      "words, as every launch's, which the owners' hook writes at each edge), its token table (a "
                      "header and %u B a step at 0x%08x of DRAM channel %u) and the loop's lines and kind stores (the "
                      "loop line's go is a free launch's, no host between two steps)%s; nothing is written between a "
                      "launch's begin and its last done\n",
                      steps, walk.runs(), dsv41_pf_tokens_step_bytes(shape.block_rows), TT_DSV41_PF_TOKENS_DRAM_ADDR,
                      TT_DSV41_PF_TOKENS_CHANNEL, rows_laid);
        return std::string(text);
    };
    // By layer, each launch's E and C.
    std::vector<std::vector<double>> e_us(passes), c_us(passes);
    // A control's launch is one; the hold's in a part step two, the unheld and the held, each compared.
    // Control 68's are two, a caster each.
    const uint32_t launches = bench.control == 0u ? timed : (hold_control && !hold_stops) || cast_control ? 2u : 1u;
    // The state a prompt's launch from its first position leaves on its home chip, read out as a user's: the
    // positions it holds, their ids and the step's token.
    const uint32_t state_positions = last_homes[0].position + last_rows;
    const auto state_left = [&] {
        const std::vector<uint32_t> &prompt = bench.load->tokens;
        const size_t ids = std::min<size_t>(prompt.size(), state_positions + 1u);
        Dsv41UserState *const taken = bench.make != nullptr ? bench.make->from : nullptr;
        if (taken != nullptr && (!bench.state || taken != &*bench.state)) {
            throw std::runtime_error("prefill pass: a maker's own state is the one its launch begins from");
        }
        return dsv41_pf_state_read(api, home, passes, lays, {prompt.begin(), prompt.begin() + ptrdiff_t(ids)},
                                   state_positions, bench.state && taken == nullptr ? &*bench.state : nullptr, taken);
    };
    if (bench.make != nullptr) {
        // A standing launch's makes are a server's, compared with no proxy: the spoil guards a compare.
        if (standing == nullptr) {
            dsv41_pf_spoil_slots(api, home, bench_homes[0].q_dram, slots * rows);
        }
        make_lap("spoil");
        bench.make->host = launch().host;
        bench.make->at(Dsv41PfMakeStage::ended);
        bench.make->state = state_left();
        bench.make->at(Dsv41PfMakeStage::read);
        return;
    }
    std::string cast_shown;
    for (uint32_t run = 0; run < launches; ++run) {
        for (size_t h = 0; h < homes; ++h) {
            dsv41_pf_spoil_slots(api, launch_homes[h].chip, bench_homes[h].q_dram, slots * launch_homes[h].rows);
        }
        line_launch = run;
        const Launch launched = launch();
        for (size_t i = 0; i < scans.size(); ++i) {
            const Dsv41PfScanPlan &scan = scans[i];
            size_t compared = 0;
            const std::string q_differ = dsv41_pf_scan_q_differ(api, scan, 0u, scan.slots.size(), compared);
            if (compared == 0u) {
                throw std::runtime_error("prefill pass: launch " + std::to_string(run) +
                                         ": the launch's scan: no quad's slot of its sets' q was compared");
            }
            for (const std::string &differ : {dsv41_pf_scan_keys_differ(api, scan), q_differ,
                                              dsv41_pf_selections_differ(api, home, bench_homes[0].selections)}) {
                if (!differ.empty()) {
                    throw std::runtime_error("prefill pass: launch " + std::to_string(run) +
                                             ": the launch's scan: " + differ);
                }
            }
            std::printf("%s\n", dsv41_pf_scan_line(run, scan, launched.scan[i], launched.hold[i],
                                                   dsv41_pf_scanned(scan, bench_homes[0].selections).size(), compared,
                                                   step.chips[scan.chip].mhz)
                                    .c_str());
        }
        if (run == 0u) {
            require_collects();
        }
        const auto comparing = std::chrono::steady_clock::now();
        // The dot members' controls whose compare is their own (below).
        const bool dots_bent = bench.control == 51u || bench.control == 53u;
        const bool dots_model = bench.control == 54u || bench.control == 60u;
        const bool dots_compare = dots_bent || dots_model;
        // Whether the launch's units are checked against the proxy's parks, a walk's every step by the one rule.
        // Control 5's owner parks its expert's rows on another slot than the proxy's; control 20's rows of the last
        // layers are not the proxy's, so neither are their routes.
        // The group's control's last layer's routes are another cohort's rows': its units are not the proxy's parks'.
        const bool units_checked = bench.control != 5u && bench.control != 20u && !dots_compare && !cohort_control;
        // A walk's steps before its last by their units, the earliest the records hold first: a wrong earlier step
        // is named in its own step, before the last step's stages, which carry it on.
        for (uint32_t s = launched.covered; units_checked && s + 1u < steps; ++s) {
            const std::string taken = units_differ(launched.by_step[s], s);
            if (!taken.empty()) {
                throw std::runtime_error("prefill pass: launch " + std::to_string(run) + ": step " + std::to_string(s) +
                                         " of the walk's " + std::to_string(steps) +
                                         ": the teams' records of the units they took in that step do not match its "
                                         "proxy's parks' rows: " +
                                         taken);
            }
        }
        // The homes past the first, which no control but 35 bends; then the controls' home.
        std::string others;
        for (size_t h = 1; h < homes; ++h) {
            const Named named = named_of(h, launched.nonce);
            const std::string of = "home chip " + std::to_string(launch_homes[h].chip) + ": ";
            if (named != musts[h]) {
                throw std::runtime_error("prefill pass: " +
                                         (bench.control ? "control " + std::to_string(bench.control) + " (" + control +
                                                              ") must name of " + of + describe(musts[h]) +
                                                              ", alone; the launch names "
                                                        : "launch " + std::to_string(run) + ": " + of) +
                                         describe(named));
            }
            others += "; " + of + describe(named);
        }
        const Named got = named_of(0u, launched.nonce);
        for (size_t h = 0; walk.before_kept() && h < homes; ++h) {
            const NamedRun before = before_named(h, launched.nonce);
            if (!before.slots.empty() || !before.entries.empty()) {
                throw std::runtime_error("prefill pass: launch " + std::to_string(run) + ": home chip " +
                                         std::to_string(launch_homes[h].chip) +
                                         ": the step before the last's run, which the chip's other slot holds: rows "
                                         "whose slots differ from that step's proxy's pieces: " +
                                         dsv41_pf_listed(before.slots) +
                                         "; whose made entries do: " + dsv41_pf_listed(before.entries));
            }
        }
        // Control 54: the two arithmetics part at the first pass's attention site's dots, so layer 1's q pieces,
        // entries and ring are the proxy's on either and the last run's q pieces are not. Which rows of it, stage by
        // stage, the proxies chained on each arithmetic would say: not built. Control 60 parts there too:
        // a row's sum of squares is its mix's.
        if (dots_bent && read_rows_as(got, dot_piece_rows, dots_shadow) != dots_must) {
            throw std::runtime_error("prefill pass: control " + std::to_string(bench.control) + " (" + control +
                                     ") must name " + describe(dots_must) + ", alone; the launch names " +
                                     describe(got));
        }
        if (dots_model && (got.runs.back().slots.empty() || got.runs[0] != NamedRun{{}, {}, false})) {
            throw std::runtime_error("prefill pass: control " + std::to_string(bench.control) + " (" + control +
                                     ") must name rows' q pieces of the last run and nothing of layer 1; the launch "
                                     "names " +
                                     describe(got));
        }
        // The group's control: every row's q pieces of the last cohort's last layer differ from the crossed proxy's,
        // and each layer before it is the proxy's.
        const bool before_clean = std::all_of(got.runs.begin(), got.runs.end() - 1,
                                              [](const NamedRun &r) { return r == NamedRun{{}, {}, false}; });
        if (cohort_control && (got.runs.back().slots.size() != rows || !before_clean)) {
            throw std::runtime_error("prefill pass: control " + std::to_string(bench.control) + " (" + control +
                                     ") must name every row's q pieces of the last layer and nothing of a layer "
                                     "before it; the launch names " +
                                     describe(got));
        }
        const bool reads_spoiled = bench.control == 4u || bench.control == 20u || dots_compare || cohort_control;
        if (bench.control == 4u && (!got.runs[0].slots.empty() || got.o.empty())) {
            throw std::runtime_error("prefill pass: control 4 (" + control +
                                     ") must name rows' o and no slot; the launch names " + describe(got));
        }
        // Control 20: a kept run's entries all carry the launch's nonce, and run 2's rows took run 0's as made.
        bool stale_flags = !got.o.empty();
        for (uint32_t k = 0; k < passes; ++k) {
            stale_flags = stale_flags && (!kept(k) || got.runs[k].entries.size() == rows);
        }
        if (bench.control == 20u && !stale_flags) {
            throw std::runtime_error("prefill pass: control 20 (" + control +
                                     ") must name every made entry of the last layers by its flag, and rows' o; the "
                                     "launch names " +
                                     describe(got));
        }
        if (!reads_spoiled && read_as(got) != musts[0]) {
            throw std::runtime_error("prefill pass: " +
                                     (bench.control
                                          ? "control " + std::to_string(bench.control) + " (" + control +
                                                ") must name " + describe(musts[0]) + ", alone; the launch names "
                                          : "launch " + std::to_string(run) + ": ") +
                                     describe(got));
        }
        const std::string taken = units_checked ? units_differ(launched.stage, last_first) : std::string();
        if (!taken.empty()) {
            throw std::runtime_error("prefill pass: " +
                                     (bench.control ? "control " + std::to_string(bench.control) + ": "
                                                    : "launch " + std::to_string(run) + ": ") +
                                     "every stage matches the proxy and the teams' records of the units they took do "
                                     "not match the parks' rows: " +
                                     taken);
        }
        if (hold_stops) {
            hold_cycles = hold_of(launched);
            dsv41_pf_spoil_slots(api, home, bench_homes[0].q_dram, slots * rows);
            (void)launch();
            throw std::runtime_error("prefill pass: control " + std::to_string(bench.control) +
                                     "'s held launch returned: it must stop");
        }
        if (hold_control && hold_cycles == 0u) {
            hold_cycles = hold_of(launched);
            continue;
        }
        // Control 68: the launch matched, and its chains count the withheld caster's one resend and no other.
        if (cast_control) {
            const std::vector<Dsv41PfCastResends> must_resend{
                {pick_chip, withheld_caster(run), run % 2u, 1u - run % 2u}};
            const std::string words =
                "launch " + std::to_string(run) + ": " + dsv41_pf_cast_resends_words(step, launched.cast_resends);
            if (launched.cast_resends != must_resend) {
                throw std::runtime_error("prefill pass: control 68 (" + control + "): every stage matches and " +
                                         words + ", not the withheld caster's one, " +
                                         dsv41_pf_cast_resends_words(step, must_resend));
            }
            cast_shown += "; " + words;
        }
        if (cast_control && run + 1u < launches) {
            continue;
        }
        // A part step's held launch shows its members' places only if the held quad took a row after its hold.
        const uint32_t held_rows = hold_control ? launched.homes[0].stats[0][TT_DSV41_PF_STAT_ROWS] : 0u;
        if (hold_control && held_rows == 0u) {
            throw std::runtime_error("prefill pass: control " + std::to_string(bench.control) +
                                     ": the held quad took no row after its hold: its members' places are not shown");
        }
        if (bench.control) {
            const std::string shown =
                hold_control ? control + "; the held quad took " + std::to_string(held_rows) + " rows after its hold"
                : bench.control == 24u ? control + "; the check of the units names " + spoiled_named(launched.stage)
                : bench.control == 25u || bench.control == 26u ? control + bent_units(launched.stage)
                : bench.control == 58u                         ? control + kept_open(launched.stage)
                : cast_control                                 ? control + cast_shown
                                                               : control;
            std::printf("prefill pass, %u passes of %u rows from position %u%s%s, control %u (%s): %s, as it must\n",
                        passes, rows, position, passes > 1u ? ", the FFN half " : "", passes > 1u ? ffn_by.c_str() : "",
                        bench.control, shown.c_str(), (describe(got) + others).c_str());
            dsv41_bench_tokens.clear();
            return;
        }
        const double compare_s = seconds_since(comparing, std::chrono::steady_clock::now());
        if (dots) {
            std::printf(
                "prefill pass, launch %u's dot members, %u a chain chip, on the FPU's dots at %u planes "
                "(a cache under it not shown; team %u of 12 runs no unit, so the launch's E and C "
                "are of 11 unit teams and of one dot member a chip, a proof's and beside no rate), by their lines:%s\n",
                run, dots, TT_DSV41_HC_DOT_PLANES, dsv41_pf_dot_team,
                dsv41_hc_dots_report(api, step, chain_chips, users).c_str());
        }
        size_t o_pieces = 0;
        for (const Dsv41PfBenchHome &b : bench_homes) {
            o_pieces += b.pieces.size();
        }
        for (const Dsv41PfSourceLay &lay : lays) {
            const Dsv41PfMade &made = bench_homes[0].expected[lay.run].made;
            // The stream's entries below the launch are a laid state's, compared where they lie too.
            const size_t below = launch_homes[0].position / lay.ratio;
            std::printf("  launch %u's source layer (pass %u, the schedule's source %u at ratio %u): its chains' %zu "
                        "compress jobs' %zu entries in the home chip's cache tiles and in the stream's main KV%s, each "
                        "job's keys in the source's keys' range%s and the stream's state ring with the %u states its "
                        "landers write are the proxy's; a row attends its window and %s, %u at most\n",
                        run, lay.run, lay.source, lay.ratio, made.keys.size(), made.entries.size() - below,
                        below ? (", the " + std::to_string(below) + " of the laid state below them").c_str() : "",
                        lay.run == lays.back().run ? " and on the dealer's tile" : "",
                        lay.ratio == 2u ? std::min(uint32_t(made.keys.size()),
                                                   2u * TT_DSV41_COMPRESS_STATE_SLOTS / TT_DSV41_PF_JOB_ROWS)
                                        : 0u,
                        bench.state ? "its selection of the entries it sees" : "every entry it sees",
                        made.seen(last_homes[0].position + last_rows - 1u));
        }
        if (source && source->run + 1u < passes) {
            std::printf("  launch %u's layers after its first source layer, by the proxy's attention of each "
                        "(a pass's rows are held to it by the next pass's ring, made of what its o entered, and the "
                        "last pass's by every row's o pieces): %s\n",
                        run, dsv41_pf_reuse_line(bench_homes[0].expected, source->run, rows).c_str());
        }
        // The runs a home chip's slots hold at the launch's end: its last layers', or of a group each cohort's last
        // layer's, the cohort before the last's against its own proxy (before_named).
        const std::string kept_of =
            walk.group > 1u ? "of each cohort's last layer" : "of the last " + std::to_string(slots);
        std::printf("  launch %u: every stage matches the proxy for every row%s: each layer's ring written back (%u "
                    "layers) and, %s, their slots in the home chip's DRAM as the q pieces landed and "
                    "their made entries in the faces; and of the last pass, on the chains' chips,%s x_attn, q_a, kv "
                    "and q, every %srow's %u o "
                    "pieces in the repackers (%zu pieces), wo_a, wo_b and the attention site (its streams, partials "
                    "and mix, the places' sums of squares, the next rows) (the compares %.1f s);",
                    run, by_pair.c_str(), passes, kept_of.c_str(),
                    (passes > 1u ? " the experts' outputs in their rows' records (the FFN half " + ffn_by +
                                       ") and the FFN site's partials and mix,"
                                 : std::string())
                        .c_str(),
                    shape.pairs == 1u || bench.fronts ? "" : "such ", TT_DSV41_BLOCK_CHIPS, o_pieces, compare_s);
        // A home's members' reads of a run's layer's tables, every home's; the longest home's rows from its members'
        // start.
        std::vector<double> tables_us;
        double rows_done_us = 0.0;
        for (size_t h = 0; h < homes; ++h) {
            const Dsv41PfLaunchHome &of = launch_homes[h];
            const HomeLaunched &at = launched.homes[h];
            const double home_mhz = step.chips[of.chip].mhz;
            // The launch's rows that are rows, over its runs.
            const uint32_t home_rows = dsv41_pf_rows_below(at.run, dsv41_pf_launch_row(of.rows, walk.runs(), 0u));
            uint32_t done = 0, rows_end = 0;
            std::vector<double> o_us, q_us;
            // A member's cycles a row by stat, us: a quad's window member's, then its other members'.
            std::array<std::array<std::vector<double>, TT_DSV41_PF_STATS>, 2> parts;
            for (size_t m = 0; m < at.stats.size(); ++m) {
                const uint32_t ran = at.stats[m][TT_DSV41_PF_STAT_ROWS];
                for (uint32_t i = 0; ran != 0u && i < TT_DSV41_PF_STATS; ++i) {
                    parts[m % units ? 1u : 0u][i].push_back(at.stats[m][i] / home_mhz / double(ran));
                }
                done += m % units ? 0u : ran;
                rows_end = std::max(rows_end, at.stats[m][TT_DSV41_PF_STAT_ROWS_END]);
                tables_us.push_back(at.stats[m][TT_DSV41_PF_STAT_TABLES] / home_mhz / double(walk.runs()));
                if (ran != 0u) {
                    o_us.push_back(at.stats[m][TT_DSV41_PF_STAT_O_OUT] / home_mhz / double(ran));
                }
                if (ran != 0u && m % units == 0u) {
                    q_us.push_back(at.stats[m][TT_DSV41_PF_STAT_Q_IN] / home_mhz / double(ran));
                }
            }
            if (done != home_rows) {
                throw std::runtime_error("prefill pass: launch " + std::to_string(run) + ", the quads ran " +
                                         std::to_string(done) + " rows");
            }
            bench_homes[h].row_us.push_back(rows_end / home_mhz / home_rows);
            rows_done_us = std::max(rows_done_us, rows_end / home_mhz);
            const double first_us = at.deal[TT_DSV41_PF_DEAL_STAT_FIRST] / home_mhz;
            if (homes > 1u) {
                std::printf(" home chip %zu, a run %u rows:", of.chip, of.rows);
            }
            std::printf(" the home chip's "
                        "rows from its members' start %.1f us, %.3f us a row of its %u; the dealer dealt row 0 %.1f us "
                        "into its job (the chains' x, q_a/kv and q_b, and the row's pieces landed), the rows after it "
                        "%.3f us a row, its quads' asks waiting %.1f us of them for a row's pieces; a window member's "
                        "q, kv and scale from a row's slot %.2f us a row (the median member, the most %.2f); a "
                        "member's two o pieces out %.2f us a row (the most %.2f);",
                        rows_end / home_mhz, bench_homes[h].row_us.back(), home_rows, first_us,
                        (rows_end / home_mhz - first_us) / home_rows, at.deal[TT_DSV41_PF_DEAL_STAT_GATED] / home_mhz,
                        dsv41_pf_median(q_us), *std::max_element(q_us.begin(), q_us.end()), dsv41_pf_median(o_us),
                        *std::max_element(o_us.begin(), o_us.end()));
            const auto part = [&](size_t other, uint32_t stat) { return dsv41_pf_median(parts[other][stat]); };
            std::printf(
                " a row on a quad's window member by part, us (the median member): its deal and task %.2f (its "
                "task's reads %.2f, another member's %.2f), its gathers' flags and issue %.2f, to landed %.2f, BRISC's "
                "wait for them %.2f, its entry "
                "made and sent %.2f, the conversion %.2f, the unit %.2f, its wait for the row's other units "
                "%.2f, the pulls %.2f, the merges %.2f, its o out %.2f, its gate's wait %.2f, from a deal "
                "awaited to its o out %.2f; another member's: its wait for its deal %.2f, the conversion "
                "%.2f, the unit %.2f, its wait for the row %.2f, the pulls %.2f, the merges %.2f, its o out "
                "%.2f, in all %.2f;",
                part(0u, TT_DSV41_PF_STAT_DEAL_WAIT), part(0u, TT_DSV41_PF_STAT_TASK_READ),
                part(1u, TT_DSV41_PF_STAT_TASK_READ), part(0u, TT_DSV41_PF_STAT_GATHER_ISSUE),
                part(0u, TT_DSV41_PF_STAT_GATHER_LAND), part(0u, TT_DSV41_PF_STAT_GATHER_WAIT),
                part(0u, TT_DSV41_PF_STAT_ENTRY), part(0u, TT_DSV41_PF_STAT_CONVERT), part(0u, TT_DSV41_PF_STAT_UNIT),
                part(0u, TT_DSV41_PF_STAT_ROW_WAIT), part(0u, TT_DSV41_PF_STAT_PULL), part(0u, TT_DSV41_PF_STAT_MERGE),
                part(0u, TT_DSV41_PF_STAT_O_OUT), part(0u, TT_DSV41_PF_STAT_GATE_WAIT),
                part(0u, TT_DSV41_PF_STAT_ROWS_TIME), part(1u, TT_DSV41_PF_STAT_GATHER_WAIT),
                part(1u, TT_DSV41_PF_STAT_CONVERT), part(1u, TT_DSV41_PF_STAT_UNIT),
                part(1u, TT_DSV41_PF_STAT_ROW_WAIT), part(1u, TT_DSV41_PF_STAT_PULL), part(1u, TT_DSV41_PF_STAT_MERGE),
                part(1u, TT_DSV41_PF_STAT_O_OUT), part(1u, TT_DSV41_PF_STAT_ROWS_TIME));
        }
        std::printf(" pieces by link direction: %s; the home chip's, sent / landed: %s",
                    dsv41_link_pieces_line(step, launched.links).c_str(),
                    dsv41_pf_home_links_line(step, home, launched.links).c_str());
        if (homes > 1u) {
            std::printf("; the home block's busiest: %s",
                        dsv41_pf_block_links_line(step, home, launched.links).c_str());
        }
        std::printf("\n");
        const Dsv41PfHostTimes &host = launched.host;
        std::printf(
            "   the launch on the host's clock, ms: its loads %.1f (the %zu chips' hubs %.1f, the chains' chips "
            "%.1f, the home chips %.1f), its start %.1f (the pumps loaded, the starts written), the device's "
            "go %.1f after it (the timed start's lead), the home chips seen done %.1f after the go (their "
            "rows %.3f from their members' start by their own clocks), the chains' results %.1f, the links stopped "
            "%.1f, "
            "the stamps and records read %.1f, the compares %.1f\n",
            1e3 * (host.hubs + host.chains + host.homes), chips, 1e3 * host.hubs, 1e3 * host.chains, 1e3 * host.homes,
            1e3 * host.start, 1e3 * host.lead, 1e3 * host.seen, rows_done_us / 1e3, 1e3 * host.results,
            1e3 * host.stopped, 1e3 * host.reads, 1e3 * compare_s);
        std::printf("   %s\n", dsv41_pf_cast_resends_words(step, launched.cast_resends).c_str());
        if (walk.looped()) {
            std::printf("%s", walk_left(launched).c_str());
            std::printf("%s", dsv41_pf_walk_edges(api, step, launched.stage, walk).c_str());
        }
        if (walk.group > 1u) {
            std::printf("%s", group_left(launched).c_str());
        }
        if (first_stamped != 0u) {
            std::printf("   runs 0 to %u (layers 1 to %u): no lines, the chains' summers' stamps are those of a "
                        "launch's last %u passes\n",
                        first_stamped - 1u, first_stamped, TT_DSV41_SUM_PROFILE_PASSES);
        }
        for (uint32_t k = first_stamped; k < passes; ++k) {
            std::printf("   run %u (layer %u):\n", k, k + 1u);
            if (!cycled(k)) {
                std::printf("    the layer's cycle: no E or C, which are after the layer before's last site, %s\n",
                            walk.group > 1u && k == 0u ? "and a group's cohort's start has no FFN half"
                                                       : "whose stamps a later pass wrote over");
                continue;
            }
            // A group's cycle is a pass's, after the pass before's last site in time: the cohort before's.
            const std::vector<Dsv41PfChainTimes> &all = launched.chain_times[k];
            const std::vector<Dsv41PfChainTimes> *before = walk.group > 1u ? &launched.cohort_before[k]
                                                           : k             ? &launched.chain_times[k - 1u]
                                                                           : nullptr;
            // A home's lines are of its own chains after the launch's last site of the layer before; the launch's
            // cycle is every chain's, ended by the home whose chains' site is last.
            size_t ends = 0;
            double site = -1e30;
            for (size_t h = 0; kept(k) && h < homes; ++h) {
                const Dsv41PfLaunchHome &of = launch_homes[h];
                const std::vector<Dsv41PfChainTimes> own = dsv41_pf_home_chains_of(all, chains, of);
                if (homes > 1u) {
                    std::printf("    home chip %zu, a run %u rows, its chains in run order those of blocks %s:\n",
                                of.chip, of.rows, dsv41_pf_joined(of.chains).c_str());
                }
                (void)dsv41_pf_pass_times(step, of.chip, own, launched.homes[h].home_times[k], before, run == 0u);
                ends = dsv41_pf_latest(own, dsv41_pf_stamp_site) > site ? h : ends;
                site = std::max(site, dsv41_pf_latest(own, dsv41_pf_stamp_site));
            }
            const Dsv41PfCycle cycle = kept(k) ? dsv41_pf_cycle(all, before) : dsv41_pf_chain_cycle(all, before);
            if (before && !walk.looped()) {
                dsv41_pf_units_ends_line(api, step, launched.stage, walk.chain_pass(k),
                                         dsv41_pf_latest(*before, dsv41_pf_stamp_site));
            }
            if (kept(k) && homes > 1u) {
                std::printf("    the launch's layer's cycle, us, every chain's: E %.0f, C %.0f, ended by home chip "
                            "%zu's chains\n",
                            cycle.e, cycle.c, launch_homes[ends].chip);
            }
            e_us[k].push_back(cycle.e);
            c_us[k].push_back(cycle.c);
        }
        if (passes > 1u) {
            std::printf("   a home chip's member's reads of a run's layer's sinks and, a window member's, kv_norm from "
                        "the chip's layer tables: %.2f us a run (the median member, the most %.2f)\n",
                        dsv41_pf_median(tables_us), *std::max_element(tables_us.begin(), tables_us.end()));
        }
        if (passes > 1u && walk.group == 1u) {
            dsv41_pf_stage_times(step, launched.stage);
            dsv41_sum_records_times(api, step, chain_chips, users);
        }
        if (walk.group > 1u) {
            dsv41_sum_records_group_times(api, step, chain_chips, users);
        }
        // A group's turns are a pass's, a record's line's layer its pass: the compared cohort's FFN layers'.
        if (walk.group > 1u) {
            std::printf("   the group's units' turns, a line's layer the pass of the compared cohort's run 1 on%s:\n",
                        bench.pairs ? " or, a deal a pair, its pair's first pass, whose deal is of both cohorts' rows"
                                    : "");
        }
        for (uint32_t k = 1; walk.group > 1u && k < passes; ++k) {
            dsv41_pf_layer_turns(step, launched.stage,
                                 dsv41_pf_deal_first(bench.pairs ? 1u : 0u, k * walk.group + walk.group - 1u));
        }
        for (uint32_t k = 1; walk.group == 1u && k < passes; ++k) {
            dsv41_pf_layer_units(step, launched.stage, launched.member_passes, k);
            dsv41_pf_layer_turns(step, launched.stage, k);
            if (launched.ffn_times.count(k)) {
                dsv41_pf_ffn_stages_line(launched.ffn_times.at(k), chain_chips, k);
            }
        }
        Dsv41PfHeldUnits held_units{};
        for (const Dsv41PfStageRead &read : launched.stage) {
            const Dsv41PfHeldUnits of = dsv41_pf_held_units(read, TT_DSV41_PF_HELD);
            held_units = {held_units.first + of.first, held_units.next + of.next};
        }
        if (passes > 1u) {
            std::printf("   the chains' chips' units of held experts past decode's bases (the held bases' tables'), by "
                        "the teams' records: %u planned by the line before's NEXT, %u a team's first line\n",
                        held_units.next, held_units.first);
        }
    }
    for (Dsv41PfBenchHome &b : bench_homes) {
        std::sort(b.row_us.begin(), b.row_us.end());
    }
    std::string ffn;
    for (uint32_t k = 1; k < passes; ++k) {
        const Dsv41PfUnits layer_units = dsv41_pf_chain_units(launch_picks[k], chain_chips);
        const Dsv41PfFullest fullest = dsv41_pf_fullest(launch_picks[k], chain_chips, placement.copies[k]);
        char text[768], cycle[96];
        if (cycled(k)) {
            std::snprintf(cycle, sizeof(cycle), "E %.0f us, C %.0f us of layer %u", dsv41_pf_median(e_us[k]),
                          dsv41_pf_median(c_us[k]), k + 1u);
        } else {
            std::snprintf(cycle, sizeof(cycle), "no E or C of layer %u (the stamps hold the last %u passes)", k + 1u,
                          TT_DSV41_SUM_PROFILE_PASSES);
        }
        std::snprintf(text, sizeof(text),
                      "%s layer %u's (the busiest chain chip %u units of %u rows, the mean chip %.2f units, the chips' "
                      "in run order %s, %.1f%% of "
                      "the rows' picks on a chip of their own chain; the fullest expert, release expert %u, %u rows "
                      "of the launch's %zu, the fullest park %u rows of one held expert; %s)",
                      k > 1u ? "," : "", k, layer_units.most, dsv41_pf_unit_rows(), layer_units.mean,
                      layer_units.chips.c_str(),
                      100.0 * dsv41_pf_own_chain_share(launch_picks[k], chain_chips, shape.block_rows), fullest.expert,
                      fullest.rows, chains.size() * shape.block_rows, fullest.park_rows, cycle);
        ffn += text;
    }
    if (passes > 1u) {
        ffn = ", each layer's FFN half before the next's attention, " + ffn_by + ":" + ffn;
    }
    const auto members_of = [&](size_t chip) { return step.chips[chip].plan.members.size(); };
    if (homes == 1u) {
        const std::vector<double> &row_us = bench_homes[0].row_us;
        std::printf(
            "prefill pass, home chip %zu (block %u), %u passes (a start%s) of %u rows of one stream on the chains "
            "of blocks %u, %u and %u (run row r on chain r / %u as block row r mod %u, at position %u + r by its "
            "chain's schedule), x the rows' embedding rows, each layer's q and kv to the home chip's %zu members "
            "(%u quads) and o back in one launch: the home chip's rows %.3f us a row from its members' start to "
            "the last row's o sent (median of %u launches; %.3f to %.3f), the chains' stages before each run in "
            "it; Tensix clock %.0f MHz\n",
            home, step.places[home] / TT_DSV41_BLOCK_CHIPS, passes, ffn.c_str(), rows, chains[0], chains[1], chains[2],
            shape.block_rows, shape.block_rows, position, members_of(home), uint32_t(members_of(home)) / units,
            row_us[row_us.size() / 2u], timed, row_us.front(), row_us.back(), mhz);
        if (walk.looped()) {
            std::printf("%s", walk_laid().c_str());
        }
        if (walk_steps > 1u) {
            std::printf("prefill pass: the proxy's rows of the walk's last two steps, SHA-256 of each pass's next "
                        "rows and o pieces (a group's launch and the walk of its rows match one proxy where these "
                        "are one): the last step's %s, the step before's %s\n",
                        dsv41_pf_proxy_hash(bench_homes[0].expected).c_str(),
                        dsv41_pf_proxy_hash(bench_homes[0].before).c_str());
        }
        if (last_rows != rows) {
            std::printf("prefill pass: a part step: the launch's last step holds "
                        "%u of its %u rows, a number host-laid once a launch (its device producer: the request's "
                        "length, the control plane's); run rows %u to %u are no rows: each keeps its token and its "
                        "place in its chain's stages, takes no rank and no o, and the home chip makes nothing of it; "
                        "the us a row above are over the launch's %u rows that are\n",
                        last_rows, rows, last_rows, rows - 1u, passes * ((steps - 1u) * rows + last_rows));
        }
        if (bench.load) {
            const size_t tokens = bench.load->tokens.size();
            const std::string dead = tokens <= rows ? ", run rows " + std::to_string(last_rows) + " to " +
                                                          std::to_string(rows - 1u) +
                                                          " the prompt's last id (no rows: the part step's)"
                                                    : std::string();
            std::printf(
                "prefill pass: on the prefill load the Galaxy holds, the model's layers from layer 0 (the "
                "launch's layer k the model's layer k - 1): the rows' tokens the prompt's %zu ids, a row's x its "
                "token's row of the load's embedding read by its summer%s; the home chip's sinks and kv_norm read "
                "from the load's rows of the layer tables, and no weight or table of the load written\n",
                tokens, dead.c_str());
            if (tokens > rows) {
                std::printf("prefill pass: a step of the prompt's walk: the run's rows are its ids %u to %u%s\n",
                            position, position + steps * rows - 1u,
                            position ? ", each layer's ring below the run laid by the host from the proxy's walk of "
                                       "the steps before (a bench input; its device producer the looped launch's "
                                       "carried ring)"
                                     : "");
            }
            // The prompt's rows' deal alone: a row past the prompt's end takes no rank.
            for (uint32_t k = 1; tokens <= rows && k < passes; ++k) {
                const std::vector<uint16_t> &picked = bench_homes[0].expected[k].picked;
                const std::vector<uint16_t> prompt(picked.begin(),
                                                   picked.begin() + ptrdiff_t(last_rows * TT_DSV41_TOP_K));
                const Dsv41PfUnits dealt = dsv41_pf_chain_units(prompt, chain_chips);
                const Dsv41PfFullest fullest = dsv41_pf_fullest(prompt, chain_chips, placement.copies[k]);
                std::printf("prefill pass: layer %u's FFN half of the prompt's rows alone, by the proxy's routes: the "
                            "busiest chain chip %u units, the mean chip %.2f units, the chips' in run order %s; the "
                            "fullest expert, release expert %u, %u rows, the fullest park %u rows of one held expert\n",
                            k, dealt.most, dealt.mean, dealt.chips.c_str(), fullest.expert, fullest.rows,
                            fullest.park_rows);
            }
            dsv41_bench_tokens.clear();
        }
        // A prompt's launch from its first position or from a laid state: the state it leaves, as a hand-off's
        // image takes one.
        if (bench.load && (position == 0u || bench.state) && bench.control == 0u) {
            const uint32_t held = state_positions;
            const Dsv41PfBenchHome &b = bench_homes[0];
            std::vector<const Dsv41PfMade *> mades;
            for (const Dsv41PfSourceLay &lay : lays) {
                mades.push_back(&b.expected[lay.run].made);
            }
            const std::chrono::steady_clock::time_point reading = std::chrono::steady_clock::now();
            const Dsv41UserState left = state_left();
            std::printf("prefill pass: the state of %u positions read off home chip %zu in %.1f ms\n", held, home,
                        1e3 * seconds_since(reading, std::chrono::steady_clock::now()));
            const Dsv41UserState want = dsv41_pf_state_expected(b.rings_after, lays, mades, left.tokens, held);
            const std::string differs = dsv41_pf_state_differs(left, want);
            if (!differs.empty()) {
                throw std::runtime_error("prefill pass: the state the launch left on home chip " +
                                         std::to_string(home) +
                                         ", read as a user's state, is not the proxy's:" + differs);
            }
            std::string made = lays.empty() ? "no source" : "";
            for (size_t s = 0; s < lays.size(); ++s) {
                made += std::string(s ? "; " : "") + "layer " + std::to_string(lays[s].run) + "'s source's " +
                        std::to_string(want.entries[s].size() / TT_DSV41_KV_ENTRY_BYTES) +
                        " main KV entries, their index keys and " +
                        (held % lays[s].ratio
                             ? "its pending pair's state (slot " + std::to_string(dsv41_state_slot(held - 1u)) + ")"
                             : "no pending pair");
            }
            const bool whole = passes == dsv41_dram_layers;
            if (whole) {
                dsv41_handoff_state_holds(left);
            }
            const char *kind = "Not yet a state an image holds where the model's layers past the launch's are not run";
            if (whole) {
                kind = dsv41_pf_engram_text().empty()
                           ? "A state whole in shape, which a hand-off's image holds and gives back byte for byte "
                             "(dsv41_handoff_state_image), and NOT the model's: the launch ran without Engram's adds"
                           : "A whole state, the model's layers': a hand-off's image holds it and gives it back byte "
                             "for byte (dsv41_handoff_state_image)";
            }
            // The state's format has no word for who selected: its report says it.
            const char *selected =
                b.selections.empty()            ? ""
                : bench.state && !scans.empty() ? ". The launch began from a laid state: its rows past the select-all "
                                                  "rule attended the entries the launch's own scans and selects "
                                                  "chose, a scanning chip a source, over the state's keys (host-laid "
                                                  "on the scanning chips) and the launch's: the host laid no "
                                                  "selection"
                : bench.state                   ? ". The launch began from a laid state: its rows past the select-all "
                                                  "rule attended the entries the HOST's select chose (the proxy's own, "
                                                  "laid before the launch), and the keys of the entries below the "
                                                  "launch are the laid state's, read from no device"
                              : ". Its rows past the select-all rule attended the entries the launch's "
                                "own scan and select chose, over the keys and with the index q and "
                                "weights the launch made: the host laid none of the scan's operands";
            std::printf("prefill pass: the state the launch left on home chip %zu, read out of its DRAM as a user's "
                        "state (dsv41_pf_state_read: what a hand-off's image takes), is the proxy's byte for byte: %u "
                        "positions' ids and the step's token, %u layers' window rings turned to decode's lay, %s. "
                        "%s%s\n",
                        home, held, passes, made.c_str(), kind, selected);
            if (!dsv41_pf_state_reference.empty()) {
                dsv41_state_against(dsv41_read_state(dsv41_pf_state_reference), left);
            }
            if (!dsv41_pf_state_out.empty()) {
                dsv41_write_state(dsv41_pf_state_out, left);
                std::printf("prefill pass: that state is written in its own bytes under %s (state.bin: what "
                            "dsv41_read_state takes before the reference's files, so `tt-lab dsv41-state-send` "
                            "sends it)\n",
                            dsv41_pf_state_out.c_str());
            }
        }
        return;
    }
    std::printf("prefill pass, %zu home chips of block %u, a stream each, %u passes (a start%s) of the %zu rows of the "
                "chains of blocks %s (chain i of them to home i mod %zu, a home's run row r on its chain r / %u as "
                "block row r mod %u, at its position + r by the chain's schedule), x the rows' embedding rows, each "
                "layer's q and kv to the rows' home chip and o back in one launch:",
                homes, step.places[home] / TT_DSV41_BLOCK_CHIPS, passes, ffn.c_str(), chains.size() * shape.block_rows,
                dsv41_pf_joined(chains).c_str(), homes, shape.block_rows, shape.block_rows);
    for (size_t h = 0; h < homes; ++h) {
        const Dsv41PfLaunchHome &of = launch_homes[h];
        const std::vector<double> &row_us = bench_homes[h].row_us;
        std::printf("%s home chip %zu, a run %u rows of the chains of blocks %s from position %u on its %zu members: "
                    "its rows %.3f us a row from its members' start to the last row's o sent (median of %u launches; "
                    "%.3f to %.3f)",
                    h ? ";" : "", of.chip, of.rows, dsv41_pf_joined(of.chains).c_str(), of.position,
                    members_of(of.chip), row_us[row_us.size() / 2u], timed, row_us.front(), row_us.back());
    }
    std::printf("; the chains' stages before each run in it; Tensix clock %.0f MHz\n", mhz);
    if (walk.looped()) {
        std::printf("%s", walk_laid().c_str());
    }
}

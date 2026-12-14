// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// In-place prefill's rows between chips: cast tiles (TtNpfCastJob) send pieces
// from their chip's DRAM into the grid's pumps, whose hubs relay them by the grid's routes and land them by place
// (TtEp32PumpHubJob) in the DRAM of the chips they go to. The fabric, a bench of a layer's expert exchange at
// prefill's sizes over it, and the layer in place on a run of chips whose rows' experts are on all of them.

constexpr uint32_t npf_cast_payload = TT_NPF_ROW_BYTES;
constexpr uint32_t npf_fabric_slots = 32u;
// A hub's places (TtEp32PumpPlaces) in its L1, past its pump's local ring.
constexpr uint32_t npf_fabric_places_addr =
    pump_local_addr + 2u * npf_fabric_slots * route_slot_bytes_of(npf_cast_payload);
static_assert(npf_cast_slot_bytes(npf_cast_payload) == route_slot_bytes_of(npf_cast_payload) &&
              TT_ETH_TX_ADDR + npf_fabric_slots * route_slot_bytes_of(npf_cast_payload) <= TT_ETH_RX_ADDR &&
              TT_ETH_RX_ADDR + npf_fabric_slots * route_slot_bytes_of(npf_cast_payload) <= TT_ETH_LINES_ADDR &&
              npf_fabric_places_addr + sizeof(TtEp32PumpPlaces) <= TT_EP32_INPUT_END &&
              npf_pacer_marks == TT_EP32_CHIPS * EthGrid::lanes);

// Where the fabric's counts start: 0 in service; 2^32 - n under TT_LAB_FABRIC_COUNT_START=n, a test's, so that the
// busiest pumps' counts reach their wrap in seconds rather than hours. n is a multiple
// of twice the fabric's slots, so that a count's slot in every ring is the slot the count from 0 would have.
static uint32_t npf_fabric_count_base() {
    const char *asked = std::getenv("TT_LAB_FABRIC_COUNT_START");
    if (asked == nullptr || *asked == 0) {
        return 0u;
    }
    const unsigned long n = std::strtoul(asked, nullptr, 10);
    if (n == 0u || n % (2u * npf_fabric_slots) || n >= (1ul << 31)) {
        throw std::runtime_error("npf fabric: TT_LAB_FABRIC_COUNT_START=" + std::string(asked) +
                                 " is not a multiple of " + std::to_string(2u * npf_fabric_slots) + " under 2^31");
    }
    return uint32_t(0u - uint32_t(n));
}

// The grid's fabric for a run's casts: the pump on every end and a hub tile an end, which relays by the grid's
// routes to every pump they take a piece on from its end, and lands by place. Ends by eth_end_index.
struct NpfFabric {
    PumpRouteSets routes;
    uint32_t nonce;
    std::vector<EthEnd> ends;
    // A chip's ends, its pumps in their order (TtDsv41Pumps).
    std::vector<std::vector<EthEnd>> chip_ends;
    std::vector<TensixWorker> eths, hubs;
    std::vector<TtEp32PumpHubJob> jobs;
    std::vector<PumpProducers> producers;
};

// Lays the fabric: each end's hub the tile of `tiles` of its chip nearest its ETH tile and not `taken`.
static NpfFabric npf_fabric(TtSimApi &api, const EthPorts &ports, const EthGrid &grid,
                            std::vector<std::vector<TensixWorker>> &tiles, std::vector<std::vector<bool>> &taken) {
    const size_t chips = ports.size(), all = chips * eth_channels;
    if (chips != TT_EP32_CHIPS) {
        throw std::runtime_error("npf fabric: a Galaxy's 32 chips");
    }
    const A2aRoutes a2a = a2a_routes(ports, grid, false);
    NpfFabric fabric{PumpRouteSets{pump_grid_routes(ports, a2a), pump_unrouted_routes(chips),
                                   pump_unrouted_routes(chips), pump_unrouted_routes(chips)},
                     ep32_nonce(),
                     mesh_ends(ports),
                     std::vector<std::vector<EthEnd>>(chips),
                     std::vector<TensixWorker>(all),
                     std::vector<TensixWorker>(all),
                     std::vector<TtEp32PumpHubJob>(all),
                     std::vector<PumpProducers>(all)};
    pump_check_acyclic(ports, fabric.routes);
    for (const EthEnd &end : fabric.ends) {
        const size_t e = eth_end_index(end);
        fabric.eths[e] = eth_tile(api, end.chip, end.channel);
        fabric.hubs[e] = take_worker_near(tiles[end.chip], taken[end.chip], fabric.eths[e].x);
        fabric.chip_ends[end.chip].push_back(end);
    }
    for (const EthEnd &end : fabric.ends) {
        const size_t e = eth_end_index(end);
        std::set<uint32_t> channels;
        for (size_t dest = 0; dest < chips; ++dest) {
            const uint32_t next = pump_next_hop(fabric.routes[TT_EP32_PUMP_GRID], end.chip, dest, 0u, end.channel);
            if (next != TT_A2A_LOCAL && next != pump_unrouted) {
                channels.insert(next);
            }
        }
        fabric.jobs[e] =
            pump_hub_base(ports, fabric.routes, fabric.eths, fabric.hubs[e], end, channels, TT_EP32_PUMP_GRID,
                          fabric.nonce, npf_cast_payload, npf_fabric_slots, fabric.producers);
        fabric.jobs[e].land_slots = 0u;
        fabric.jobs[e].land_addr = npf_fabric_places_addr;
        fabric.jobs[e].count_base = npf_fabric_count_base();
    }
    return fabric;
}

// A chip's pumps as its producers take them (TtDsv41Pumps): pump q its q-th end's, and each lane's first hop to
// each other chip.
static TtDsv41Pumps npf_fabric_pumps(const NpfFabric &fabric, size_t chip) {
    const std::vector<EthEnd> &ends = fabric.chip_ends[chip];
    TtDsv41Pumps pumps{};
    pumps.count = uint32_t(ends.size());
    pumps.xfer_nonce = fabric.nonce;
    for (uint32_t q = 0; q < pumps.count; ++q) {
        pumps.pump[q] = {eth_coord(ends[q].channel), tt_pump_tag(fabric.nonce, uint32_t(eth_end_index(ends[q]))),
                         TT_ETH_TX_ADDR, npf_fabric_slots};
    }
    for (uint32_t lane = 0; lane < EthGrid::lanes; ++lane) {
        for (size_t dest = 0; dest < fabric.chip_ends.size(); ++dest) {
            if (dest == chip) {
                continue;
            }
            const uint32_t next = pump_next_hop(fabric.routes[TT_EP32_PUMP_GRID], chip, dest, lane, TT_A2A_LOCAL);
            const auto first = std::ranges::find(ends, next, &EthEnd::channel);
            if (first == ends.end()) {
                throw std::runtime_error("npf fabric: chip " + std::to_string(chip) + " has no first hop to chip " +
                                         std::to_string(dest));
            }
            pumps.next[lane][dest] = uint8_t(first - ends.begin());
        }
    }
    return pumps;
}

// Loads a chip's hubs, their marks' place the tile at `mark`, and starts them: they relay and land until the fabric
// stops.
static void npf_fabric_hubs(TtSimApi &api, const NpfFabric &fabric, size_t chip, uint32_t mark, double mhz) {
    TtEp32PumpPlaces places{};
    for (uint32_t channel = 0; channel < bh_dram_channels; ++channel) {
        places.coord[channel] = dram_endpoint(channel, npf_write_endpoint).coord;
    }
    places.coord[TT_EP32_PUMP_PLACE_TILES] = mark;
    std::vector<uint32_t> coords;
    for (const EthEnd &end : fabric.chip_ends[chip]) {
        const uint32_t hub = fabric.hubs[eth_end_index(end)].coord;
        // Lines and claim sets start clear (pump_claim_bases waits out PUMP_UNCLAIMED).
        const std::array<uint32_t, (pump_branch_addr - pump_line_addr) / 4u> clear{};
        hold_ep32_worker(api, chip, hub);
        write_tile_bytes(api, chip, hub, pump_line_addr, clear.data(), sizeof(clear));
        write_tile_bytes(api, chip, hub, npf_fabric_places_addr, &places, sizeof(places));
        load_ep32_job(api, chip, hub, fabric.jobs[eth_end_index(end)]);
        coords.push_back(hub);
    }
    start_ep32_jobs(
        api, chip, coords,
        wall_clock_at(api, chip, coords.front(), mhz, std::chrono::steady_clock::now() + std::chrono::milliseconds(5)));
}

// Whether a pump's result reads all ones, as a tile that no longer answers the host's reads does: every word, not
// only its counts, which run free and stand at 0xFFFFFFFF for a while before each wrap. A running pump's start, end
// and nonce are 0 until it ends.
static bool npf_pump_reads_all_ones(const TtPumpResult &pump) {
    return pump.nonce == ~0u && pump.start == ~0u && pump.end == ~0u && pump.sent == ~0u && pump.credit == ~0u;
}

// Loads the pumps and starts them at `at`. Under a count base (npf_fabric_count_base) each pump's claim word starts
// there, and its credit line as its peer's credit there, which its producers read before any credit has come.
static void npf_fabric_pumps_start(TtSimApi &api, const EthPorts &ports, const NpfFabric &fabric, double mhz,
                                   std::chrono::steady_clock::time_point at) {
    const uint32_t base = npf_fabric_count_base();
    for (const EthEnd &end : fabric.ends) {
        const size_t e = eth_end_index(end);
        TtPumpConfig config = pump_config(ports, end, fabric.nonce, npf_fabric_slots, npf_cast_payload,
                                          fabric.producers[e], fabric.hubs[e].coord);
        config.count_base = base;
        load_erisc1(api, end, erisc_pump_program, uint32_t(sizeof(erisc_pump_program)), &config, sizeof(config));
        if (base != 0u) {
            const std::array<uint32_t, 4> claim{base, 0u, 0u, 0u}, credit{base, fabric.nonce, 0u, 0u};
            write_tile_bytes(api, end.chip, eth_coord(end.channel), TT_PUMP_CLAIM_ADDR, claim.data(), sizeof(claim));
            write_tile_bytes(api, end.chip, eth_coord(end.channel), TT_ETH_CREDIT_ADDR, credit.data(), sizeof(credit));
        }
    }
    if (base != 0u) {
        std::printf("npf fabric: every pump's counts start at %u (TT_LAB_FABRIC_COUNT_START), %u before their wrap\n",
                    base, 0u - base);
    }
    release_eth_ends(api, fabric.ends);
    (void)start_eth_ends(api, fabric.ends, ports.size(), mhz, at, TT_ETH_CONFIG_ADDR + offsetof(TtPumpConfig, start));
}

// What npf_fabric_stop leaves: every pump ended with each piece a cast tile claimed sent, credited and taken, and
// every hub with each landing's write acknowledged. A check that reads what the casts land takes one, so none runs
// while a piece may yet land.
struct NpfFabricStopped {};
// Stops the fabric once no producer claims any more: every pump and hub ends with its pieces through.
static NpfFabricStopped npf_fabric_stop(TtSimApi &api, const NpfFabric &fabric) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    const std::array<uint32_t, 4> stop{fabric.nonce, 0u, 0u, 0u};
    for (const EthEnd &end : fabric.ends) {
        const uint32_t hub = fabric.hubs[eth_end_index(end)].coord;
        write_tile_bytes(api, end.chip, eth_coord(end.channel), TT_PUMP_STOP_ADDR, stop.data(), sizeof(stop));
        write_tile_bytes(api, end.chip, hub, pump_stop_addr, stop.data(), sizeof(stop));
    }
    std::string stuck;
    for (const EthEnd &end : fabric.ends) {
        TtPumpResult r{};
        (void)finish_ep32_job(api, end.chip, fabric.hubs[eth_end_index(end)].coord, fabric.nonce, deadline,
                              "npf fabric");
        if (!poll_result(api, end.chip, eth_coord(end.channel), TT_ETH_RESULT_ADDR, fabric.nonce, r, deadline)) {
            stuck += "\n  " + eth_end_name(end) + ": sent " + std::to_string(r.sent) + ", credit " +
                     std::to_string(r.credit) + ", landed " + std::to_string(r.landed) + ", credited " +
                     std::to_string(r.credited);
        }
    }
    hold_eth_ends(api, fabric.ends);
    if (!stuck.empty()) {
        throw std::runtime_error("npf fabric: did not stop:" + stuck);
    }
    return {};
}

// Every pump's counts in a run that stopped, read twice 50 ms apart and written to nothing (a hang report's): each end
// whose claimed, sent, credit, landed or credited are not through or moved between the reads, and each link whose
// pieces one end sent are not the pieces its peer's end landed. A pump that reads all ones is named and skipped.
static std::string npf_fabric_counts(TtSimApi &api, const EthPorts &ports, const NpfFabric &fabric) {
    using Counts = std::array<uint32_t, 5>; // claimed, sent, credit, landed, credited
    const size_t chips = fabric.chip_ends.size();
    std::vector<std::vector<uint8_t>> lost(chips);
    const auto read = [&] {
        std::vector<std::vector<Counts>> counts(chips);
        for (auto &chip : lost) {
            chip.clear();
        }
        host_parallel(chips, [&](size_t chip) {
            for (const EthEnd &end : fabric.chip_ends[chip]) {
                TtPumpResult pump{};
                uint32_t claimed = ~0u;
                read_tile_bytes(api, chip, eth_coord(end.channel), TT_ETH_RESULT_ADDR, &pump, sizeof(pump));
                if (!npf_pump_reads_all_ones(pump)) {
                    read_tile_bytes(api, chip, eth_coord(end.channel), TT_PUMP_CLAIM_ADDR, &claimed, sizeof(claimed));
                }
                counts[chip].push_back({claimed, pump.sent, pump.credit, pump.landed, pump.credited});
                lost[chip].push_back(npf_pump_reads_all_ones(pump));
            }
        });
        return counts;
    };
    const auto first = read();
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    const auto second = read();
    const auto named = [](const Counts &c) {
        return "claimed " + std::to_string(c[0]) + ", sent " + std::to_string(c[1]) + ", credit " +
               std::to_string(c[2]) + ", landed " + std::to_string(c[3]) + ", credited " + std::to_string(c[4]);
    };
    std::string text = "\nnpf fabric counts at the stop:";
    size_t ends = 0, lost_ends = 0, open = 0, moving = 0, unmatched = 0;
    for (size_t chip = 0; chip < chips; ++chip) {
        for (size_t at = 0; at < fabric.chip_ends[chip].size(); ++at) {
            const EthEnd end = fabric.chip_ends[chip][at];
            const Counts &c = second[chip][at];
            ++ends;
            if (lost[chip][at]) {
                ++lost_ends;
                text += "\n  " + eth_end_name(end) + ": its pump reads all ones";
                continue;
            }
            const bool through = c[1] == c[0] && c[2] == c[1] && c[4] == c[3];
            const bool moved = c != first[chip][at];
            open += !through;
            moving += moved;
            if (!through || moved) {
                text += "\n  " + eth_end_name(end) + ": " + named(c) + (moved ? " (moving)" : "");
            }
            const size_t peer = ports[chip][end.channel].peer;
            const uint32_t channel = ports[chip][end.channel].remote_channel;
            const auto &peer_ends = fabric.chip_ends[peer];
            const auto found =
                std::ranges::find_if(peer_ends, [&](const EthEnd &e) { return e.channel == channel; });
            if (found == peer_ends.end()) {
                continue;
            }
            const Counts &p = second[peer][size_t(found - peer_ends.begin())];
            if (p[3] != c[1] && !lost[peer][size_t(found - peer_ends.begin())]) {
                ++unmatched;
                text += "\n  " + eth_end_name(end) + " sent " + std::to_string(c[1]) + ", its peer " +
                        eth_end_name(*found) + " landed " + std::to_string(p[3]);
            }
        }
    }
    text += "\n  " + std::to_string(ends) + " ends: " + std::to_string(open) + " not through, " +
            std::to_string(moving) + " moving, " + std::to_string(unmatched) + " links whose sent is not their peer's" +
            " landed, " + std::to_string(lost_ends) + " reading all ones";
    return text;
}

// The running fabric with no piece in it, for a host that knows no cast tile sends (the pacers hold their laps):
// by every pump's own counts, each piece claimed on it sent and taken by its peer's hub and each piece in from its
// peer taken by its own hub, and the counts of every pump the same a round of the host's reads later. A hub lands
// or claims on a piece it took within microseconds, so nothing was in a hub between two rounds alike.
static void npf_fabric_quiet(TtSimApi &api, const NpfFabric &fabric) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    const size_t chips = fabric.chip_ends.size();
    // A pump's claimed, sent, credit, landed and credited (TtPumpResult), by chip and end.
    using Counts = std::vector<std::vector<std::array<uint32_t, 5>>>;
    const auto read = [&] {
        Counts counts(chips);
        std::vector<uint8_t> lost(chips);
        host_parallel(chips, [&](size_t chip) {
            for (const EthEnd &end : fabric.chip_ends[chip]) {
                TtPumpResult pump{};
                uint32_t claimed = 0;
                read_tile_bytes(api, chip, eth_coord(end.channel), TT_ETH_RESULT_ADDR, &pump, sizeof(pump));
                if (npf_pump_reads_all_ones(pump)) {
                    lost[chip] = 1u;
                    return;
                }
                read_tile_bytes(api, chip, eth_coord(end.channel), TT_PUMP_CLAIM_ADDR, &claimed, sizeof(claimed));
                counts[chip].push_back({claimed, pump.sent, pump.credit, pump.landed, pump.credited});
            }
        });
        const size_t chip = size_t(std::ranges::find(lost, 1u) - lost.begin());
        if (chip < chips) {
            throw std::runtime_error("npf fabric: chip " + std::to_string(chip) +
                                     "'s pump no longer answers the host's reads");
        }
        return counts;
    };
    const auto through = [](const std::array<uint32_t, 5> &pump) {
        return pump[1] == pump[0] && pump[2] == pump[1] && pump[4] == pump[3];
    };
    Counts before = read();
    for (;;) {
        const Counts now = read();
        const bool quiet =
            std::ranges::all_of(now, [&](const auto &chip) { return std::ranges::all_of(chip, through); });
        if (quiet && now == before) {
            return;
        }
        if (std::chrono::steady_clock::now() > deadline) {
            throw std::runtime_error("npf fabric: pieces are still in it with no cast tile sending");
        }
        before = now;
    }
}

// A line on the pump whose sent count stands furthest into its 2^32, the counts running free for the fabric's whole
// life: a wrap coming shows here. From a count base (npf_fabric_count_base) on.
static void npf_fabric_say_busiest(TtSimApi &api, const NpfFabric &fabric) {
    const uint32_t base = npf_fabric_count_base();
    const size_t chips = fabric.chip_ends.size();
    std::vector<std::pair<uint32_t, size_t>> most(chips, {0u, 0u});
    host_parallel(chips, [&](size_t chip) {
        for (size_t at = 0; at < fabric.chip_ends[chip].size(); ++at) {
            TtPumpResult pump{};
            read_tile_bytes(api, chip, eth_coord(fabric.chip_ends[chip][at].channel), TT_ETH_RESULT_ADDR, &pump,
                            sizeof(pump));
            most[chip] = std::max(most[chip], std::pair{uint32_t(pump.sent - base), at});
        }
    });
    const size_t chip = size_t(std::ranges::max_element(most) - most.begin());
    const EthEnd end = fabric.chip_ends[chip][most[chip].second];
    std::printf("npf fabric: the busiest pump, %s, has sent %u pieces from its counts' start, %.1f%% of 2^32: its "
                "count is %u\n",
                eth_end_name(end).c_str(), most[chip].first, 100.0 * most[chip].first / 4294967296.0,
                base + most[chip].first);
}

// Every tile of a stopped run whose result holds an error, each chip's program tiles and hubs: a cast tile that lost a
// claim's count (TT_EP32_ERROR_ATOMIC_LOST) shows here, where the pacers' errors do not name it.
static std::string npf_failed_tiles(TtSimApi &api, const std::vector<NpfCrossLap> &laps, const NpfFabric &fabric) {
    std::string text;
    size_t failed = 0;
    const auto read = [&](size_t chip, uint32_t coord, const char *what) {
        TtEp32Result result{};
        read_tile_bytes(api, chip, coord, TT_EP32_RESULT_ADDR, &result, sizeof(result));
        if (result.error != TT_EP32_ERROR_NONE && ++failed <= 16u) {
            text += "\n  " + std::string(what) + " " + ep32_failure(chip, coord, result);
        }
    };
    for (size_t chip = 0; chip < laps.size(); ++chip) {
        for (uint32_t coord : laps[chip].coords) {
            read(chip, coord, "tile");
        }
        for (const EthEnd &end : fabric.chip_ends[chip]) {
            read(chip, fabric.hubs[eth_end_index(end)].coord, "hub");
        }
    }
    return text + "\n  " + std::to_string(failed) + " tiles with an error in their result";
}

// A cast tile's operands in L1 as the casts' bench loads it (npf_cast_tile_place), then the chips' marks, a line a
// (chip, lane), on the chip's tile that takes them.
static uint32_t npf_cast_bench_marks() {
    const NpfCastTilePlace at = npf_cast_tile_place(npf_cast_work_bytes(npf_cast_payload) + npf_pacer_marks * 64u);
    return at.work + ((npf_cast_work_bytes(npf_cast_payload) + 63u) & ~63u);
}

// A piece of a cast: `bytes` at `addr` of channel `channel` of chip `source`'s DRAM, on lane `cls`, to the chips
// of `dests`, each of which lands it at `to_addr` of its channel `to_channel`.
struct NpfCastPiece {
    size_t source;
    uint32_t cls, dests, channel, addr, bytes, to_channel, to_addr;
};

struct NpfCastRun {
    double landed_us = 0; // The start until the last hub has written its pieces out.
    double sent_us = 0;   // The slowest cast tile's job.
    double floor_us = 0;  // The busiest link's pieces at the link's rate.
    double cut_us = 0;    // The busiest line cut's pieces at its links' rate (route_cut_floor).
    size_t pieces = 0;    // On the links' first hops.
    // A cast tile's cycles a piece, the mean over the tiles: waiting for reads, credit and its frames, and claiming.
    std::array<double, 4> waits{};
};

// Casts `pieces` over the grid, `senders` cast tiles a chip sharing its pumps, and after each chip's pieces of a
// lane a mark to every other chip, which lands in the line of that (chip, lane) on the chip's first cast tile once
// the pieces before it are in DRAM. Fails unless every mark is in when the hubs are done.
static NpfCastRun npf_cast_run(TtSimApi &api, const EthPorts &ports, const EthGrid &grid, double mhz,
                               const std::vector<NpfCastPiece> &pieces, uint32_t senders) {
    constexpr uint32_t payload = npf_cast_payload, lanes = EthGrid::lanes, mark_coord = TT_EP32_PUMP_PLACE_TILES;
    const size_t chips = ports.size();
    const NpfCastTilePlace at = npf_cast_tile_place(npf_cast_work_bytes(payload) + npf_pacer_marks * 64u);
    const uint32_t marks_addr = npf_cast_bench_marks();
    if (senders == 0u || senders > bh_dram_channels) {
        throw std::runtime_error("npf cast: a cast tile a chip or more, a DRAM channel each");
    }
    std::vector<std::vector<TensixWorker>> tiles(chips);
    std::vector<std::vector<bool>> taken(chips);
    for (size_t chip = 0; chip < chips; ++chip) {
        tiles[chip] = npf_bench_workers(api, chip);
        taken[chip].resize(tiles[chip].size());
    }
    const NpfFabric fabric = npf_fabric(api, ports, grid, tiles, taken);
    const PumpRoutes &routes = fabric.routes[TT_EP32_PUMP_GRID];
    const uint32_t nonce = fabric.nonce;
    // The pieces and then the marks as tree rows, a row a first hop: a row's id is its piece's index, a mark's past
    // them its (chip, lane).
    std::vector<PumpRow> rows;
    for (uint32_t i = 0; i < pieces.size(); ++i) {
        const NpfCastPiece &p = pieces[i];
        if (p.dests == 0u || (p.dests >> p.source & 1u) || p.cls >= lanes || p.bytes == 0u || p.bytes > payload ||
            (p.bytes | p.addr | p.to_addr) % 64u || p.channel >= bh_dram_channels || p.to_channel >= bh_dram_channels) {
            throw std::runtime_error("npf cast: piece " + std::to_string(i) + " is not one a cast tile sends");
        }
        pump_tree_rows(routes, chips, p.source, TT_EP32_PUMP_GRID, p.cls, p.dests, i, rows);
    }
    const uint32_t mark_first = uint32_t(pieces.size()), all = uint32_t((uint64_t(1) << chips) - 1u);
    for (size_t chip = 0; chip < chips; ++chip) {
        for (uint32_t lane = 0; lane < lanes; ++lane) {
            pump_tree_rows(routes, chips, chip, TT_EP32_PUMP_GRID, lane, all & ~(1u << chip),
                           mark_first + uint32_t(chip) * lanes + lane, rows);
        }
    }
    PumpLoad load{std::vector<uint32_t>(chips * eth_channels), std::vector<std::vector<uint32_t>>(chips * eth_channels),
                  std::vector<std::vector<uint32_t>>(chips * eth_channels),
                  std::vector<std::set<uint32_t>>(chips * eth_channels)};
    for (uint32_t i = 0; i < rows.size(); ++i) {
        pump_walk(ports, routes, load, i, rows[i].source, TT_A2A_LOCAL, rows[i].cls, rows[i].dests, 0u);
    }
    for (const EthEnd &end : fabric.ends) {
        if (load.out[eth_end_index(end)] >= TT_PUMP_TAG_PIECES) {
            throw std::runtime_error("npf cast: " + eth_end_name(end) + " sends " +
                                     std::to_string(load.out[eth_end_index(end)]) + " pieces, past its tags");
        }
    }
    // Each chip's cast tiles, near the ETH row, their lists in DRAM: a pump's pieces in the rows' order, the marks
    // last.
    std::vector<std::vector<uint32_t>> coords(chips), nonces(chips);
    NpfCastRun run;
    for (size_t chip = 0; chip < chips; ++chip) {
        const std::vector<EthEnd> &ends = fabric.chip_ends[chip];
        const TtDsv41Pumps pumps = npf_fabric_pumps(fabric, chip);
        std::vector<std::vector<TtNpfCastEntry>> lists(senders);
        for (uint32_t q = 0; q < pumps.count; ++q) {
            for (const uint32_t i : load.own[eth_end_index(ends[q])]) {
                const PumpRow &r = rows[i];
                const uint32_t route = tt_pump_route(uint32_t(__builtin_ctz(r.dests)), r.cls, TT_EP32_PUMP_GRID);
                std::vector<TtNpfCastEntry> &list = lists[q % senders];
                if (r.id >= mark_first) {
                    const uint32_t line = marks_addr + (r.id - mark_first) * 64u;
                    list.push_back({TT_NPF_CAST_WORD, nonce, 1u, q, route, tt_pump_place_meta(mark_coord, line),
                                    tt_pump_place_kind(64u), r.dests});
                    continue;
                }
                const NpfCastPiece &p = pieces[r.id];
                list.push_back({npf_cast_from(p.channel, uint32_t(list.size()) % 2u), p.addr, p.bytes / 64u, q, route,
                                tt_pump_place_meta(p.to_channel, p.to_addr), tt_pump_place_kind(p.bytes), r.dests});
            }
        }
        for (uint32_t t = 0; t < senders; ++t) {
            const TensixWorker tile =
                take_worker_near(tiles[chip], taken[chip], fabric.eths[eth_end_index(ends[t % ends.size()])].x);
            if (lists[t].size() > TT_NPF_CAST_ENTRIES) {
                throw std::runtime_error("npf cast: a cast tile of chip " + std::to_string(chip) + " has " +
                                         std::to_string(lists[t].size()) + " pieces, past its list");
            }
            std::vector<uint32_t> image(16u);
            image[0] = uint32_t(lists[t].size());
            const uint32_t *words = (const uint32_t *)lists[t].data();
            image.insert(image.end(), words, words + lists[t].size() * sizeof(TtNpfCastEntry) / 4u);
            image.resize((image.size() + 15u) / 16u * 16u);
            write_tile_bytes(api, chip, dram_endpoint(t, 1u).coord, npf_cast_list_addr(false), image.data(),
                             image.size() * 4u);
            const std::vector<uint32_t> marks(npf_pacer_marks * 16u);
            NpfCross cross;
            cross.pumps = pumps;
            hold_ep32_worker(api, chip, tile.coord);
            write_tile_bytes(api, chip, tile.coord, marks_addr, marks.data(), marks.size() * 4u);
            const TtNpfCastJob job = npf_cast_load(api, chip, tile, cross, npf_bench_stores(tile, TT_NPF_UNIT_ROWS),
                                                   npf_cast_list_addr(false), t);
            load_ep32_job(api, chip, tile.coord, job);
            coords[chip].push_back(tile.coord);
            nonces[chip].push_back(job.nonce);
            run.pieces += lists[t].size();
        }
    }
    for (size_t chip = 0; chip < chips; ++chip) {
        npf_fabric_hubs(api, fabric, chip, coords[chip].front(), mhz);
    }
    const auto begin = std::chrono::steady_clock::now() + std::chrono::milliseconds(200);
    npf_fabric_pumps_start(api, ports, fabric, mhz, begin);
    std::vector<uint32_t> starts(chips);
    for (size_t chip = 0; chip < chips; ++chip) {
        starts[chip] = wall_clock_at(api, chip, coords[chip].front(), mhz, begin);
        start_ep32_jobs(api, chip, coords[chip], starts[chip]);
    }
    check_ep32_lead(begin, "npf cast");
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(20);
    // The cast tiles, then each hub's pieces done.
    uint32_t cast_tiles = 0;
    for (size_t chip = 0; chip < chips; ++chip) {
        for (uint32_t t = 0; t < senders; ++t) {
            (void)finish_ep32_job(api, chip, coords[chip][t], nonces[chip][t], deadline, "npf cast");
            std::array<uint32_t, 6> cycles;
            read_tile_bytes(api, chip, coords[chip][t], at.cycles, cycles.data(), sizeof(cycles));
            run.sent_us = std::max(run.sent_us, double(cycles[0]) / mhz);
            for (uint32_t w = 0; w < 4u && cycles[5] != 0u; ++w) {
                run.waits[w] += double(cycles[1u + w]) / cycles[5];
            }
            cast_tiles += cycles[5] != 0u;
        }
    }
    for (double &wait : run.waits) {
        wait /= std::max(cast_tiles, 1u);
    }
    std::string stuck;
    for (const EthEnd &end : fabric.ends) {
        const size_t e = eth_end_index(end);
        const uint32_t want = load.out[eth_peer_index(ports, end)];
        std::array<uint32_t, 4> result{};
        while (want && (result[2] != nonce || result[0] != want)) {
            read_tile_bytes(api, end.chip, fabric.hubs[e].coord, pump_result_addr, result.data(), sizeof(result));
            if (result[2] == nonce && result[0] == want) {
                run.landed_us = std::max(run.landed_us, double(int32_t(result[1] - starts[end.chip])) / mhz);
            } else if (std::chrono::steady_clock::now() > deadline) {
                stuck += "\n  " + eth_end_name(end) + "'s hub: " + std::to_string(result[2] == nonce ? result[0] : 0u) +
                         " of " + std::to_string(want) + " pieces done";
                break;
            }
        }
    }
    npf_fabric_stop(api, fabric);
    if (!stuck.empty()) {
        throw std::runtime_error("npf cast: did not finish:" + stuck);
    }
    for (size_t chip = 0; chip < chips; ++chip) {
        std::vector<uint32_t> marks(npf_pacer_marks * 16u);
        read_tile_bytes(api, chip, coords[chip].front(), marks_addr, marks.data(), marks.size() * 4u);
        for (uint32_t m = 0; m < npf_pacer_marks; ++m) {
            if ((marks[m * 16u] == nonce) == (m / lanes == chip)) {
                throw std::runtime_error("npf cast: chip " + std::to_string(chip) + " is without chip " +
                                         std::to_string(m / lanes) + "'s mark of lane " + std::to_string(m % lanes) +
                                         ", or has its own");
            }
        }
    }
    std::map<std::pair<size_t, uint32_t>, uint64_t> link_bytes;
    for (const EthEnd &end : fabric.ends) {
        link_bytes[{end.chip, end.channel}] = uint64_t(load.out[eth_end_index(end)]) * (payload + TT_XFER_TAIL_BYTES);
    }
    run.floor_us = double(*std::max_element(load.out.begin(), load.out.end())) * (payload + TT_XFER_TAIL_BYTES) /
                   eth_link_bytes_per_us;
    run.cut_us = route_cut_floor(ports, grid, link_bytes);
    return run;
}

// A layer's expert exchange at `rows` rows a chip, routes at random over the 384 experts, 12 a chip in order:
// the dispatch casts each row's x from its chip's store to the chips of its experts, where it lands at the row's
// place of the chunk in their x stores; the combine casts each (row, expert)'s record, two pieces from a pool on
// the expert's chip, to the row's chip, where it lands at the record's place. Sampled landings against what was
// sent, and each cast's time against the links'.
void npf_cast_bench(TtSimApi &api, const EthPorts &ports, const EthGrid &grid, double mhz, uint32_t rows,
                    uint32_t senders) {
    constexpr uint32_t channels = bh_dram_channels, half = TT_NPF_ROW_OUT_BYTES / 2u, pool = 64u, sampled = 64u;
    static_assert(half % 64u == 0u && half <= npf_cast_payload);
    const size_t chips = ports.size();
    const uint32_t chunk = uint32_t(chips) * rows;
    if (rows == 0u || rows % channels || uint64_t(chunk) / channels * TT_NPF_ROW_BYTES > npf_bench.x.span ||
        uint64_t(chunk) * TT_NPF_SUM_PARTS / 4u * TT_NPF_ROW_OUT_BYTES > npf_bench.records.span) {
        throw std::runtime_error("npf cast: whole eights of rows a chip, a chunk within the bench's stores");
    }
    std::mt19937 random(ep32_nonce());
    const auto bytes = [&](size_t n) {
        std::vector<uint8_t> v(n);
        std::generate(v.begin(), v.end(), [&] { return uint8_t(random()); });
        return v;
    };
    // Each chip's rows' x at their places of the chunk, and its pool of record halves.
    std::vector<std::vector<uint8_t>> x(chips), pools(chips);
    const auto x_addr = [&](uint32_t g) { return npf_bench.x.addr + g / channels * TT_NPF_ROW_BYTES; };
    for (size_t chip = 0; chip < chips; ++chip) {
        x[chip] = bytes(size_t(rows) * TT_NPF_ROW_BYTES);
        pools[chip] = bytes(size_t(pool) * half);
        npf_write_records(api, chip, x_addr(uint32_t(chip) * rows), x[chip], TT_NPF_ROW_BYTES);
        npf_write_records(api, chip, npf_bench.sums.addr, pools[chip], half);
    }
    std::vector<std::array<uint32_t, TT_DSV41_TOP_K>> experts(chunk);
    std::vector<NpfCastPiece> dispatch, combine;
    for (uint32_t g = 0; g < chunk; ++g) {
        const size_t owner = g / rows;
        uint32_t dests = 0;
        for (uint32_t k = 0; k < TT_DSV41_TOP_K; ++k) {
            do {
                experts[g][k] = uint32_t(random()) % (uint32_t(chips) * TT_DSV41_CHIP_EXPERTS);
            } while (std::find(experts[g].begin(), experts[g].begin() + k, experts[g][k]) != experts[g].begin() + k);
            const size_t home = experts[g][k] / TT_DSV41_CHIP_EXPERTS;
            dests |= home == owner ? 0u : 1u << home;
            const uint32_t record = npf_record_index(g, k);
            for (uint32_t h = 0; h < 2u && home != owner; ++h) {
                const uint32_t p = (record * 2u + h) % pool;
                combine.push_back({home, (g + k) % EthGrid::lanes, 1u << owner, p % channels,
                                   npf_bench.sums.addr + p / channels * half, half, record % 4u,
                                   npf_bench.records.addr + record / 4u * TT_NPF_ROW_OUT_BYTES + h * half});
            }
        }
        if (dests) {
            dispatch.push_back(
                {owner, g % EthGrid::lanes, dests, g % channels, x_addr(g), TT_NPF_ROW_BYTES, g % channels, x_addr(g)});
        }
    }
    const auto report = [&](const char *name, const NpfCastRun &run, size_t count, uint32_t piece_bytes) {
        std::printf("npf cast, %s at %u rows a chip on 32 chips, %u cast tiles a chip: %zu pieces of %u B (%zu on "
                    "their first hops), all landed by %.2f us, the slowest cast tile done at %.2f us; floors %.2f us "
                    "(busiest link) and %.2f us (busiest cut); a cast tile's cycles a piece waiting for reads %.0f, "
                    "credit %.0f and its frames %.0f, claiming %.0f; the sampled landings bit-exact\n",
                    name, rows, senders, count, piece_bytes, run.pieces, run.landed_us, run.sent_us, run.floor_us,
                    run.cut_us, run.waits[0], run.waits[1], run.waits[2], run.waits[3]);
    };
    const NpfCastRun out = npf_cast_run(api, ports, grid, mhz, dispatch, senders);
    for (size_t chip = 0; chip < chips; ++chip) {
        uint32_t checked = 0;
        for (uint32_t tries = 0; tries < 64u * sampled && checked < sampled; ++tries) {
            const uint32_t g = uint32_t(random()) % chunk;
            const size_t owner = g / rows;
            const bool lands = std::any_of(experts[g].begin(), experts[g].end(),
                                           [&](uint32_t e) { return e / TT_DSV41_CHIP_EXPERTS == chip; });
            if (owner == chip || !lands) {
                continue;
            }
            std::vector<uint8_t> got(TT_NPF_ROW_BYTES);
            read_tile_bytes(api, chip, dram_endpoint(g % channels, 1u).coord, x_addr(g), got.data(), got.size());
            if (std::memcmp(got.data(), x[owner].data() + size_t(g % rows) * TT_NPF_ROW_BYTES, got.size()) != 0) {
                throw std::runtime_error("npf cast: row " + std::to_string(g) + "'s x on chip " + std::to_string(chip) +
                                         " differs from its chip's");
            }
            ++checked;
        }
    }
    report("the dispatch", out, dispatch.size(), TT_NPF_ROW_BYTES);
    const NpfCastRun back = npf_cast_run(api, ports, grid, mhz, combine, senders);
    for (size_t chip = 0; chip < chips; ++chip) {
        for (uint32_t s = 0; s < sampled; ++s) {
            const uint32_t g = uint32_t(chip) * rows + uint32_t(random()) % rows,
                           k = uint32_t(random()) % TT_DSV41_TOP_K;
            const size_t home = experts[g][k] / TT_DSV41_CHIP_EXPERTS;
            if (home == chip) {
                continue;
            }
            const uint32_t record = npf_record_index(g, k);
            std::vector<uint8_t> got(TT_NPF_ROW_OUT_BYTES);
            read_tile_bytes(api, chip, dram_endpoint(record % 4u, 1u).coord,
                            npf_bench.records.addr + record / 4u * TT_NPF_ROW_OUT_BYTES, got.data(), got.size());
            for (uint32_t h = 0; h < 2u; ++h) {
                const uint32_t p = (record * 2u + h) % pool;
                if (std::memcmp(got.data() + h * half, pools[home].data() + size_t(p) * half, half) != 0) {
                    throw std::runtime_error("npf cast: row " + std::to_string(g) + "'s record of rank " +
                                             std::to_string(k) + " on chip " + std::to_string(chip) +
                                             " differs from chip " + std::to_string(home) + "'s");
                }
            }
        }
    }
    report("the combine", back, combine.size(), half);
}

// An expert chip of a run in place across chips (`cross`'s chip past its homes): no rows of its own, its tiles the
// units of the pairs the homes ask of it, as a home's are, and the combine's casts back to them. A lap is the
// units' turn with the combine's plan under it, their down parts' with units in parts, and the combine. Loads the
// chip, takes its place among the run's starts (`ends`), and leaves its last lap's turns in the chip's lap.
static void npf_expert_chip(TtSimApi &api, size_t chip, const NpfCross &cross, uint32_t rows, uint32_t passes,
                            uint32_t unit_parts, const NpfLayerEnds &ends) {
    std::vector<TensixWorker> pool = npf_laid_workers(api, chip, ends.laid);
    std::erase_if(pool, [&](const TensixWorker &w) { return std::ranges::count(cross.held, w.coord) != 0; });
    const std::vector<TensixWorker> workers = npf_units_first(pool, 1u);
    const uint32_t tiles = uint32_t(workers.size()) - 1u, unit_span = std::max(unit_parts, 1u);
    const TensixWorker &planner = workers[tiles];
    const NpfUnitOrder order = npf_unit_order(workers, tiles, unit_span, 1u);
    std::vector<TensixWorker> unit_workers;
    for (uint32_t s = 0; s < order.slots; ++s) {
        unit_workers.push_back(workers[order.order[s * unit_span]]);
    }
    const uint32_t chain_units = npf_bench_chain_units(unit_workers, order.slots, 8u),
                   shared_rows = chain_units * TT_NPF_UNIT_ROWS;
    // The experts are the homes': the layer bench's first draw.
    std::mt19937 random(8181u);
    const NpfFfnWeights w = npf_random_ffn_weights(random);
    const NpfPlacement in_order = npf_placement_in_order(cross.chips);
    npf_lay_layer_weights(api, chip, cross.chip, 0u, w, in_order, nullptr, {});
    const std::vector<TtNpfExpert> places = npf_inplace_experts_of(w, cross.chip, 0u, in_order);
    TtNpfLayout layout = npf_bench_layout(unit_workers, order.slots, chain_units, 0u, false);
    npf_layout_parts(layout, unit_parts);
    if (cross.casts > tiles || cross.casts > TT_BH_DRAM_CHANNELS) {
        throw std::runtime_error("npf expert chip: a cast tile a DRAM channel at most");
    }
    for (const TensixWorker &worker : workers) {
        hold_ep32_worker(api, chip, worker.coord);
    }
    std::vector<uint32_t> rank(tiles);
    for (uint32_t i = 0; i < tiles; ++i) {
        rank[order.order[i]] = i;
    }
    const uint32_t unit_tiles = layout.tiles * unit_span, turns = unit_parts ? 3u : 2u;
    const uint32_t units_word = offsetof(TtNpfUnitsJob, units) / 4u;
    NpfPrograms programs(npf_bench.programs.addr, tiles);
    for (uint32_t n = 0; n < passes * tiles; ++n) {
        const uint32_t t = n % tiles, lap = n / tiles;
        const TensixWorker &worker = workers[t];
        const TtNpfStores lap_stores = npf_bench_stores(worker, shared_rows, lap);
        npf_stores_first = lap;
        // The tile's entry of turn `turn`: `load`'s job if it is `mine`.
        const auto entry = [&](uint32_t turn, bool mine, auto &&load, uint32_t go_word = 0u) {
            if (!mine) {
                programs.idle(t, turn);
                return;
            }
            programs.add(t, turn, go_word, load);
        };
        const bool units = rank[t] < unit_tiles;
        // The combine's plan under the units, on the first tile after theirs.
        if (rank[t] == unit_tiles) {
            programs.add(t, 1u, 0u, [&] {
                return npf_cast_plan_load(api, chip, worker, cross, lap_stores, places, in_order, true, lap, rows, 0u);
            });
        } else {
            entry(1u, units, [&] { return npf_units_entry(api, chip, worker, shared_rows, false); }, units_word);
        }
        if (unit_parts) {
            entry(2u, units, [&] { return npf_units_entry(api, chip, worker, shared_rows, true); }, units_word);
        }
        entry(turns, t < cross.casts,
              [&] { return npf_cast_load(api, chip, worker, cross, lap_stores, npf_cast_list_addr(true), t); });
    }
    npf_stores_first = 0u;
    programs.write(api, chip);
    std::vector<uint32_t> coords, nonces, paced;
    for (uint32_t t = 0; t < tiles; ++t) {
        coords.push_back(workers[t].coord);
        nonces.push_back(npf_program_load(api, chip, workers[t], programs, t, passes, turns, planner));
        paced.push_back(workers[order.order[t]].coord);
    }
    NpfPacerExperts experts{1u,          0u,          npf_bench_store_table(planner, shared_rows),
                            places,      layout,      cross.chip,
                            cross.chips, cross.homes, {},
                            unit_parts};
    experts.gates[npf_gate_dispatch] = {1u, cross.homes, true};
    experts.gates[npf_gate_pairs] = {1u, cross.homes};
    const TtNpfPacerJob pacer = npf_pacer_load(api, chip, planner, paced, turns, passes, &experts);
    load_ep32_job(api, chip, planner.coord, pacer);
    coords.push_back(planner.coord);
    nonces.push_back(pacer.nonce);
    cross.hubs(planner.coord);
    cross.lap->coords = coords;
    const double idle_mhz = tile_clock_mhz(api, chip, coords.front());
    double mhz = 0;
    std::chrono::steady_clock::time_point began;
    npf_layer_starts(ends, [&] {
        began = npf_start_tiles(api, chip, coords, idle_mhz);
        mhz = tile_clock_mhz(api, chip, coords.front());
    });
    (void)npf_wait_programs(api, chip, coords, nonces, began, std::chrono::seconds(20));
    std::vector<NpfTurnTime> times(turns);
    read_tile_bytes(api, chip, planner.coord, npf_pacer_place().times, times.data(),
                    times.size() * sizeof(NpfTurnTime));
    std::vector<const char *> names = {"units"};
    if (unit_parts) {
        names = {"units' up parts", "units' down parts"};
    }
    names.push_back("combine");
    *cross.lap = {mhz, names, times, coords};
}

// A lap's turns over `laps`' chips as their pacers timed them: each on the chip it took longest, and the longest
// wait at its gate.
static std::string npf_cross_turns(std::span<const NpfCrossLap> laps) {
    std::string turns;
    for (size_t t = 0; t < laps.front().times.size(); ++t) {
        double longest = 0, gated = 0;
        for (const NpfCrossLap &lap : laps) {
            longest = std::max(longest, double(lap.times[t].answered - lap.times[t].given) / lap.mhz);
            gated = std::max(gated, double(lap.times[t].gated) / lap.mhz);
        }
        char text[96];
        std::snprintf(text, sizeof(text), "%s %s %.0f us (gate %.0f)", t ? "," : "", laps.front().names[t], longest,
                      gated);
        turns += text;
    }
    return turns;
}

// The last lap's turn `name` on the home longest at it, by its longest tile's own counts: the tile's time, then
// each of `parts`, a word of its job's cycles after the first (NpfTurnTime's parts) under its label. Nothing for a
// run with no such turn. A part that is a `count` is its word as it is, not cycles.
struct NpfTurnPart {
    uint32_t word;
    const char *label;
    bool count = false;
};
static void npf_print_turn(std::span<const NpfCrossLap> homes, std::string_view name,
                           std::initializer_list<NpfTurnPart> parts) {
    const std::vector<const char *> &names = homes.front().names;
    const auto found = std::ranges::find(names, name, [](const char *of) { return std::string_view(of); });
    if (found == names.end()) {
        return;
    }
    const size_t turn = size_t(found - names.begin());
    const NpfCrossLap &home = *std::ranges::max_element(homes, {}, [&](const NpfCrossLap &lap) {
        return double(lap.times[turn].answered - lap.times[turn].given) / lap.mhz;
    });
    const NpfTurnTime &time = home.times[turn];
    std::string counts;
    for (const NpfTurnPart &part : parts) {
        char text[96];
        std::snprintf(text, sizeof(text), ", %s %.0f", part.label,
                      double(time.parts[part.word]) / (part.count ? 1.0 : home.mhz));
        counts += text;
    }
    std::printf("npf in place, the last lap's %s on the home longest at it: %.0f us its longest tile, of them%s\n",
                std::string(name).c_str(), double(time.longest) / home.mhz, counts.c_str() + 1);
}

// Every lap of a run as its homes' pacers kept it (NpfCrossLap's kept), a line a lap: what `named` says of it, then
// its time by part, each the mean of the homes' own, so that the parts add up to the lap and the laps to the run,
// with the lap of the home longest at it beside the mean: a
// home's lap is from its last answer of the lap before to its last of this one, its dense turns those before its
// units' with the waits at their gates apart, its expert stage from its dispatch's answer to its sums' go, and the
// rest its sums and after. Beside the expert stage, the units' and combine's turns of the home where they were
// longest. Then the units a home's plan gave and its chains and rounds, and each turn's time and the wait before
// its go, each on the home where it was longest. A run past the pacers' kept laps has its last ones.
static void npf_print_laps(std::span<const NpfCrossLap> homes, const std::function<std::string(uint32_t)> &named) {
    const std::vector<const char *> &names = homes.front().names;
    if (homes.front().kept.empty()) {
        return;
    }
    const auto turn_of = [&](std::string_view head) {
        return size_t(
            std::ranges::find_if(names, [&](const char *name) { return std::string_view(name).starts_with(head); }) -
            names.begin());
    };
    const size_t turns = names.size(), laps = homes.front().kept.size() / (4u * turns);
    const size_t units_turn = turn_of("units"), sums_turn = turn_of("sums");
    if (units_turn >= sums_turn || sums_turn >= turns) {
        throw std::runtime_error("npf in place: a lap's turns have no units' turn before a sums' turn");
    }
    for (size_t lap = 0; lap < laps; ++lap) {
        const size_t first = 4u * lap * turns;
        // A turn's time and the wait before it on a home, cycles.
        const auto time = [&](const NpfCrossLap &home, size_t turn) {
            return home.kept[first + 4u * turn + 1u] - home.kept[first + 4u * turn];
        };
        const auto wait = [&](const NpfCrossLap &home, size_t turn) {
            const size_t at = first + 4u * turn;
            return home.kept[at] - (at ? home.kept[at - 3u] : home.kept[at]);
        };
        double dense = 0, gates = 0, experts = 0, rest = 0, slowest = 0, longest_lap = 0;
        uint32_t fewest = ~0u, most = 0, sum = 0, chains = 0, rounds = 0;
        std::vector<double> times(turns), waits(turns);
        for (const NpfCrossLap &home : homes) {
            uint32_t units = 0, stage = 0;
            double own = 0;
            for (size_t turn = 0; turn < turns; ++turn) {
                const double us = double(time(home, turn)) / home.mhz, waited = double(wait(home, turn)) / home.mhz;
                own += us + waited;
                times[turn] = std::max(times[turn], us);
                waits[turn] = std::max(waits[turn], waited);
                (turn < units_turn ? dense : turn < sums_turn ? experts : rest) += us;
                (turn < units_turn ? gates : turn <= sums_turn ? experts : rest) += waited;
                stage += turn >= units_turn && turn < sums_turn ? time(home, turn) : 0u;
                // A home's units and its plan's chains and rounds: its expert stage's turn's.
                const uint32_t plan = home.kept[first + 4u * turn + 3u];
                units = plan ? home.kept[first + 4u * turn + 2u] : units;
                chains = std::max(chains, plan & 0xFFFFu);
                rounds = std::max(rounds, plan >> 16u);
            }
            slowest = std::max(slowest, double(stage) / home.mhz);
            longest_lap = std::max(longest_lap, own);
            fewest = std::min(fewest, units);
            most = std::max(most, units);
            sum += units;
        }
        std::string longest, waited;
        for (size_t turn = 0; turn < turns; ++turn) {
            char text[32];
            std::snprintf(text, sizeof(text), " %.0f", times[turn]);
            longest += text;
            std::snprintf(text, sizeof(text), " %.0f", waits[turn]);
            waited += text;
        }
        const double count = double(homes.size());
        std::printf("npf lap %zu (%s): %.0f us a home, %.0f on the slowest, its dense turns %.0f, their gates' waits "
                    "%.0f, its expert stage %.0f (the units and combine of the home longest at them %.0f), its sums "
                    "and after %.0f; a home's units %u to %u, %.1f the mean, its chains %u and rounds %u at the most; "
                    "its turns' us%s; the waits before them%s\n",
                    homes.front().first_kept + lap, named(uint32_t(homes.front().first_kept + lap)).c_str(),
                    (dense + gates + experts + rest) / count, longest_lap, dense / count, gates / count,
                    experts / count, slowest,
                    rest / count, fewest, most, double(sum) / count, chains, rounds, longest.c_str(), waited.c_str());
    }
}

// The run's last laps' census as the homes' pacers kept it (NpfCrossLap's census), a line a lap: each home's
// experts with rows in the lap's plan, expert:rows.
static void npf_print_census(std::span<const NpfCrossLap> homes) {
    const size_t laps = homes.front().census.size() / TT_NPF_CENSUS_WORDS;
    for (size_t lap = 0; lap < laps; ++lap) {
        std::string line;
        for (size_t home = 0; home < homes.size(); ++home) {
            line += "; home " + std::to_string(home) + ":";
            const uint32_t *words = homes[home].census.data() + lap * TT_NPF_CENSUS_WORDS;
            for (uint32_t i = 0; i < TT_NPF_CENSUS_WORDS && words[i]; ++i) {
                line += " " + std::to_string(words[i] >> 16u) + ":" + std::to_string(words[i] & 0xFFFFu);
            }
        }
        std::printf("npf census lap %zu, a home's experts with rows in its plan and their rows%s\n",
                    homes.front().first_kept + lap, line.c_str());
    }
}

// Every kept lap's pairs as the chips' plans counted them are the pairs of the lap's rows that count,
// `pairs_of(lap)` in number, whatever table each home's dispatch took: a count, which does not tell a pair lost from
// one doubled. `chips` are all of the run's.
// A lap that `rings` says leaves its ring alone has no plan and no pair.
static void npf_check_census(std::span<const NpfCrossLap> chips, const std::function<uint32_t(uint32_t)> &pairs_of,
                             const std::function<bool(uint32_t)> &rings) {
    const size_t laps = chips.front().census.size() / TT_NPF_CENSUS_WORDS;
    uint32_t fewest = ~0u, most = 0;
    for (size_t lap = 0; lap < laps; ++lap) {
        std::vector<uint32_t> census;
        for (const NpfCrossLap &chip : chips) {
            census.insert(census.end(), chip.census.begin() + ptrdiff_t(lap * TT_NPF_CENSUS_WORDS),
                          chip.census.begin() + ptrdiff_t((lap + 1u) * TT_NPF_CENSUS_WORDS));
        }
        const std::vector<uint32_t> rows = npf_census_rows(census);
        const uint32_t counted = std::accumulate(rows.begin(), rows.end(), 0u);
        const uint32_t given = chips.front().first_kept + uint32_t(lap);
        const bool ring = rings(given);
        const uint32_t pairs = ring ? 0u : pairs_of(given);
        if (counted != pairs) {
            throw std::runtime_error("npf census: lap " + std::to_string(chips.front().first_kept + lap) +
                                     "'s chips planned " + std::to_string(counted) + " pairs, not the lap's " +
                                     std::to_string(pairs));
        }
        if (ring) {
            continue;
        }
        fewest = std::min(fewest, pairs);
        most = std::max(most, pairs);
    }
    std::printf("npf census, the last %zu laps: the chips' plans count every pair of each lap's rows that count, %u "
                "to %u pairs a lap, no more and no fewer, and none of a lap that leaves its ring alone\n",
                laps, fewest, most);
}

// Lap `lap`'s lists of pairs, the run's last, as every chip's pairs store holds them, against the homes' routes of
// that lap in their DRAM: each list the lap's by its mark, and every (home, row, rank) on one chip's list and no
// other's, with its expert and weight. What the census's count does not tell: a pair lost from one doubled, or a
// list's part not landed. `cut` is the pairs of a list's first part. The lists are what casts landed, so it runs
// after the fabric's stop. `counted` are each home's rows that count in the lap, by its place: a list's line
// names them, and a row outside them is on no list.
static void npf_pairs_check(TtSimApi &api, NpfFabricStopped, std::span<const uint32_t> home_chips, uint32_t chips,
                            uint32_t rows, uint32_t lap, uint32_t cut, std::span<const TtNpfCounted> counted) {
    constexpr uint32_t channels = TT_BH_DRAM_CHANNELS, rank = TT_NPF_ROUTE_RANK, ranks = TT_DSV41_TOP_K;
    const uint32_t slot = npf_pairs_slot_bytes(rows), homes = uint32_t(home_chips.size());
    std::vector<std::vector<TtNpfRoutes>> routes(homes);
    host_parallel(homes, [&](size_t h) { routes[h] = npf_read_routes(api, home_chips[h], rows, lap); });
    // By chip: the lists that hold each (home, row, rank), the longest list, the lists cut, and what is unlike.
    std::vector<std::vector<uint8_t>> seen(chips, std::vector<uint8_t>(size_t(homes) * rows * ranks));
    std::vector<uint32_t> longest(chips), cut_lists(chips);
    std::vector<std::string> unlike(chips);
    host_parallel(chips, [&](size_t d) {
        const auto odd = [&](uint32_t s, const std::string &what) {
            unlike[d] += "\n  chip " + std::to_string(d) + "'s list of home " + std::to_string(s) + ": " + what;
        };
        for (uint32_t h = 0; h < homes; ++h) {
            const uint32_t s = home_chips[h], coord = dram_endpoint(s % channels, 1u).coord;
            const uint32_t at = npf_bench.pairs.addr + s / channels * slot;
            std::vector<uint32_t> list(16u);
            read_tile_bytes(api, d, coord, at, list.data(), 64u);
            const uint32_t held = list[0];
            if (held > npf_pairs_most(rows) || list[1] != npf_cast_mark(lap)) {
                odd(s, std::to_string(held) + " pairs with the mark " + std::to_string(list[1]));
                continue;
            }
            if (std::memcmp(&list[TT_NPF_PAIRS_COUNTED_WORD], &counted[h], sizeof(TtNpfCounted)) != 0) {
                odd(s, "its line names " + std::to_string(list[TT_NPF_PAIRS_COUNTED_WORD + 1u]) + " rows from " +
                           std::to_string(list[TT_NPF_PAIRS_COUNTED_WORD]) + ", not the home's that count");
                continue;
            }
            list.resize(npf_pairs_bytes(held) / 4u);
            read_tile_bytes(api, d, coord, at, list.data(), list.size() * 4u);
            longest[d] = std::max(longest[d], held);
            cut_lists[d] += held > cut;
            for (uint32_t i = 0; i < held && unlike[d].size() < 1024u; ++i) {
                TtNpfPair pair;
                std::memcpy(&pair, &list[npf_pair_word(i)], sizeof(pair));
                const uint32_t k = pair.row >> rank;
                const uint32_t row =
                    (pair.row & ((1u << rank) - 1u)) - (s == d ? 0u : npf_cast_landed_row(rows, s, 0u));
                if (row >= rows || k >= ranks) {
                    odd(s, "pair " + std::to_string(i) + " names no row and rank of the home's");
                    continue;
                }
                const TtNpfRoutes &want = routes[h][row];
                if (pair.expert != want.expert[k] || std::memcmp(&pair.weight, &want.weight[k], 4u) != 0) {
                    odd(s, "pair " + std::to_string(i) + ", row " + std::to_string(row) + " rank " + std::to_string(k) +
                               ", is not its route's expert and weight");
                }
                ++seen[d][(size_t(h) * rows + row) * ranks + k];
            }
        }
    });
    std::string text;
    uint32_t most = 0, lists_cut = 0;
    for (uint32_t d = 0; d < chips; ++d) {
        text += unlike[d];
        most = std::max(most, longest[d]);
        lists_cut += cut_lists[d];
    }
    uint32_t stray = 0, pairs = 0;
    for (size_t n = 0; n < size_t(homes) * rows * ranks; ++n) {
        uint32_t held = 0;
        for (uint32_t d = 0; d < chips; ++d) {
            held += seen[d][n];
        }
        const uint32_t asked = npf_counted_holds(counted[n / ranks / rows], uint32_t(n / ranks % rows)) ? 1u : 0u;
        stray += held != asked;
        pairs += asked;
    }
    if (stray || !text.empty()) {
        throw std::runtime_error("npf pairs: lap " + std::to_string(lap) + "'s lists are not its routes': " +
                                 std::to_string(stray) + " (home, row, rank) of a row that counts not on one list, or "
                                 "of another row on one" + text);
    }
    std::printf("npf pairs read back, lap %u: the %u lists of %u homes on %u chips hold every (home, row, rank) of a "
                "row that counts once and no other, %u pairs of %u, each with its route's expert and weight; the "
                "longest list %u pairs, %u lists past a first part of %u pairs\n",
                lap, homes * chips, homes, chips, pairs, homes * rows * ranks, most, lists_cut, cut);
}

// The experts' copies cast on the device under the laps (TtNpfCastJob's paced lists at npf_copy_list_addr), the
// host's side. A copy is its expert's parts of the 8 channels, each a run from the holder's slot to the same
// channel of the slot the chips of `dests` take it in: a copy has its holder's first channel.
struct NpfCopyCast {
    uint32_t layer, expert, holder, from_slot, to_slot, dests;
    // The request of the run that named it, and the chips of `dests` whose copies its host saw whole by their
    // words when that request ended (npf_spread_host): the run's last request's are read by their words.
    uint32_t request = 0, landed = 0;
};
// What a copy leaves in its layer's landed line of a chip's pacer (NpfPacerPlace's landed): its expert, from 1.
constexpr uint32_t npf_copy_word(uint32_t expert) {
    return expert + 1u;
}
// A routed expert's part of a channel in lines, every channel's alike.
static uint32_t npf_copy_part_lines() {
    uint32_t bytes[TT_BH_DRAM_CHANNELS] = {};
    for (uint32_t b = 0; b < npf_unit_banks(false); ++b) {
        bytes[b % TT_BH_DRAM_CHANNELS] = npf_bank_stripe_offset(b, false) + npf_bank_bytes(b, false);
    }
    if (std::ranges::count(bytes, bytes[0]) != TT_BH_DRAM_CHANNELS || bytes[0] % 64u) {
        throw std::runtime_error("npf copies: a routed expert's parts of the channels are not alike, whole lines");
    }
    return bytes[0] / 64u;
}
static uint32_t npf_copy_slot_addr(uint32_t layer, uint32_t slot) {
    return npf_bench.layer_experts.of(layer) + slot * npf_bench_striped_span;
}

// Layer `layer`'s copies `copies` as casts, one an expert: from the first chip that holds it in `base`, the
// placement the run was laid with, to the next slot of the named chips that do not hold it in `placement`, which
// has the copies named before. A chip takes one copy a layer at a time, within its `slots`.
static std::vector<NpfCopyCast> npf_copy_casts(uint32_t layer, const NpfPlacement &base, const NpfPlacement &placement,
                                               std::span<const NpfCopy> copies, uint32_t slots) {
    const uint32_t chips = uint32_t(placement.held.size());
    const auto slot_of = [&](uint32_t chip, uint32_t expert) {
        const std::vector<uint16_t> &held = base.held[chip];
        return uint32_t(std::ranges::find(held, expert) - held.begin());
    };
    const auto holds = [&](uint32_t chip, uint32_t expert) {
        return std::ranges::find(placement.held[chip], expert) != placement.held[chip].end();
    };
    std::vector<NpfCopyCast> casts;
    uint32_t taking = 0;
    for (const NpfCopy &copy : copies) {
        if (copy.chip >= chips || copy.expert >= TT_DSV41_EXPERTS) {
            throw std::runtime_error("npf copies: a copy of expert " + std::to_string(copy.expert) + " on chip " +
                                     std::to_string(copy.chip) + " names no chip or no expert");
        }
        if (holds(copy.chip, copy.expert)) {
            continue;
        }
        const uint32_t to_slot = uint32_t(placement.held[copy.chip].size());
        if (to_slot >= slots || (taking >> copy.chip & 1u)) {
            throw std::runtime_error("npf copies: chip " + std::to_string(copy.chip) + " has no slot for a copy of " +
                                     "expert " + std::to_string(copy.expert) + " of layer " + std::to_string(layer) +
                                     ", or takes a second one");
        }
        taking |= 1u << copy.chip;
        auto cast = std::ranges::find(casts, copy.expert, &NpfCopyCast::expert);
        if (cast == casts.end()) {
            uint32_t holder = 0;
            while (holder < chips && slot_of(holder, copy.expert) == base.held[holder].size()) {
                ++holder;
            }
            if (holder == chips) {
                throw std::runtime_error("npf copies: no chip holds expert " + std::to_string(copy.expert));
            }
            casts.push_back({layer, copy.expert, holder, slot_of(holder, copy.expert), to_slot, 0u});
            cast = casts.end() - 1;
        }
        if (cast->to_slot != to_slot) {
            throw std::runtime_error("npf copies: the chips that take expert " + std::to_string(copy.expert) +
                                     " take it in slots that are not one");
        }
        cast->dests |= 1u << copy.chip;
    }
    return casts;
}

// Adds `cast` to its holder's copy tiles' lists, to the shortest: for each first hop of the lane that has the
// fewer of them to the cast's chips, the 8 channels' runs to that hop's chips at once, then the copy's word to
// their pacers' landed line of the layer, which a hub lands once the runs before it are in DRAM.
static void npf_copy_entries(std::vector<std::vector<TtNpfCastEntry>> &lists, const NpfCross &holder,
                             const NpfCopyCast &cast) {
    constexpr uint32_t channels = TT_BH_DRAM_CHANNELS, piece_lines = TT_NPF_ROW_BYTES / 64u;
    const uint32_t lines = npf_copy_part_lines();
    const auto hops = [&](uint32_t lane) {
        std::vector<uint32_t> parts;
        for (uint32_t dests = cast.dests; dests;) {
            const uint32_t q = holder.pumps.next[lane][std::countr_zero(dests)];
            uint32_t part = 0;
            for (uint32_t bits = dests; bits; bits &= bits - 1u) {
                part |= holder.pumps.next[lane][std::countr_zero(bits)] == q ? bits & (0u - bits) : 0u;
            }
            parts.push_back(part);
            dests &= ~part;
        }
        return parts;
    };
    const uint32_t lane = hops(1u).size() < hops(0u).size() ? 1u : 0u;
    for (uint32_t part : hops(lane)) {
        const uint32_t first = uint32_t(std::countr_zero(part)), q = holder.pumps.next[lane][first];
        const uint32_t route = tt_pump_route(first, lane, TT_EP32_PUMP_GRID);
        std::vector<TtNpfCastEntry> &list = *std::ranges::min_element(lists, {}, &std::vector<TtNpfCastEntry>::size);
        for (uint32_t c = 0; c < channels; ++c) {
            list.push_back({npf_cast_from(c, c % 2u), npf_copy_slot_addr(cast.layer, cast.from_slot), lines, q, route,
                            tt_pump_place_meta(c, npf_copy_slot_addr(cast.layer, cast.to_slot)),
                            tt_pump_place_kind(std::min(lines, piece_lines) * 64u), part});
        }
        list.push_back({TT_NPF_CAST_WORD, npf_copy_word(cast.expert), 1u, q, route,
                        tt_pump_place_meta(TT_EP32_PUMP_PLACE_TILES, npf_pacer_place().landed + cast.layer * 64u),
                        tt_pump_place_kind(64u), part});
    }
}

// Copy tile k's list of `chip` in DRAM: cleared, its count and its place; and `list`'s entries from `from` on
// with the count after them, which a job that runs meanwhile takes whole or not at all.
static void npf_copy_list_clear(TtSimApi &api, size_t chip, uint32_t k) {
    const std::vector<uint8_t> zeros(128u);
    write_tile_bytes(api, chip, dram_endpoint(k, 1u).coord, npf_copy_list_addr(), zeros.data(), zeros.size());
}
static void npf_copy_list_write(TtSimApi &api, size_t chip, uint32_t k, const std::vector<TtNpfCastEntry> &list,
                                uint32_t from) {
    if (list.size() > TT_NPF_CAST_LIST_ENTRIES || from > list.size()) {
        throw std::runtime_error("npf copies: a copy tile's list of " + std::to_string(list.size()) +
                                 " entries passes a list's");
    }
    // Whole lines: an entry is half of one.
    std::vector<TtNpfCastEntry> lines(list.begin() + (from & ~1u), list.end());
    lines.resize((lines.size() + 1u) & ~size_t(1u));
    const uint32_t coord = dram_endpoint(k, 1u).coord, count = uint32_t(list.size());
    write_tile_bytes(api, chip, coord, npf_copy_list_addr() + 128u + (from & ~1u) * uint32_t(sizeof(TtNpfCastEntry)),
                     lines.data(), lines.size() * sizeof(TtNpfCastEntry));
    write_tile_bytes(api, chip, coord, npf_copy_list_addr(), &count, sizeof(count));
}

// The bytes copy tile k of `chip` has sent of `list` and its place's account (TtNpfCastPlace).
struct NpfCopySent {
    uint64_t bytes = 0;
    TtNpfCastPlace place{};
    bool whole = false;
};
static NpfCopySent npf_copy_sent(TtSimApi &api, size_t chip, uint32_t k, const std::vector<TtNpfCastEntry> &list) {
    NpfCopySent sent;
    read_tile_bytes(api, chip, dram_endpoint(k, 1u).coord, npf_copy_list_addr() + 64u, &sent.place, sizeof(sent.place));
    if (sent.place.entry > list.size()) {
        throw std::runtime_error("npf copies: chip " + std::to_string(chip) + "'s copy tile " + std::to_string(k) +
                                 " is at entry " + std::to_string(sent.place.entry) + ", past its list");
    }
    for (uint32_t e = 0; e < sent.place.entry; ++e) {
        sent.bytes += uint64_t(list[e].lines) * 64u;
    }
    sent.bytes += uint64_t(sent.place.lines) * 64u;
    sent.whole = sent.place.entry == list.size();
    return sent;
}

// The laps ahead of a layer's lap at which the spread's host turns the layer's table set and posts a chunk. The
// host's part of a lap has been 7.6 ms at the most against laps of 5.3 and up, and in a chunk that plans its
// mean is a lap's: three laps leave it two whole laps behind before a turn is late.
constexpr uint32_t npf_spread_ahead = 3u;
// The spread's host, from the chips' start to the last chunk's post and after: it posts the chunks one at a time
// (TT_NPF_POST_*), each before the pacers reach it. Once a lap's expert stage is planned on every chip it reads
// the lap's census and, while a later chunk is to come, plans the layer's copies from it (npf_plan_copies on the
// placement with the copies named before, `most` new ones a layer): each new copy's place goes into its chip's
// pacer's experts and its cast onto its holder's copy tiles' lists (`lists`, `casts`), the hottest experts'
// first. A layer's table is made of the copies whose words are in the landed lines, into the one of its two sets
// that the post line does not name, and the layer turned to it on every chip: a table never names a copy that is
// not whole, and no chunk and no lap waits for one. Chips that read the line a turn apart take one set or the
// other, both right. With `adverse` (a seed) the host also turns layers at drawn laps after drawn waits, between
// their tables of the landed copies and tables that name none: the bench's test that a row's result does not
// depend on which set a chip read, the draws in the report.
// A layer is named `in_all` copies over the request at the most: past them its plans only lay the shares again.
// The run's chunks are requests of `request_chunks` one after another. A request leaves the next nothing: before
// the next one's first chunk is posted its copies are out of every table and every list, and their slots free
// to be named again (`reset` below).
// Returns what each later chunk found when it reached a layer, a line a chunk, and the host's time a lap.
static std::string npf_spread_host(TtSimApi &api, const NpfFabric &fabric, std::span<const NpfCross> cross,
                                   std::span<const NpfCrossLap> laps, std::span<const NpfChunkLayer> weights,
                                   uint32_t passes, uint32_t request_chunks, uint32_t slots, uint32_t most,
                                   uint32_t in_all, uint32_t adverse,
                                   std::vector<std::vector<std::vector<TtNpfCastEntry>>> &lists,
                                   std::vector<NpfCopyCast> &casts) {
    constexpr NpfPacerPlace at = npf_pacer_place();
    const size_t chips = cross.size();
    const uint32_t layers = uint32_t(weights.size()), request_laps = request_chunks * layers;
    const auto pacer = [&](size_t chip) { return laps[chip].coords.back(); };
    // A layer: its placement with every copy named, its newest lap's rows by expert, the copies named that are
    // not seen landed and those that are, the set the post line names, the copies in that set's table, and
    // whether the rows are newer than that table.
    enum class Step : uint32_t {
        landed,
        held,
        tabled,
        turned
    };
    struct Layer {
        NpfPlacement placement;
        std::vector<uint32_t> rows;
        std::vector<NpfCopy> waited, landed;
        uint32_t set = 0, tabled = 0;
        bool stale = false;
        Step step = Step::turned;
    };
    // The chips' landed lines' words as last read, a word a chip and layer.
    std::vector<uint32_t> words(chips * layers);
    std::vector<Layer> state(layers);
    for (uint32_t l = 0; l < layers; ++l) {
        state[l].placement = weights[l].placement;
    }
    std::vector<std::vector<uint32_t>> written(chips, std::vector<uint32_t>(lists.front().size()));
    uint64_t sets = 0;
    uint32_t posted = 1;
    const auto post = [&] {
        const uint32_t line[4] = {1u, posted, uint32_t(sets), uint32_t(sets >> 32u)};
        static_assert(TT_NPF_POST_COUNT_WORD == 1u && TT_NPF_POST_SETS_WORD == 2u && TT_NPF_POST_SETS == 64u);
        host_parallel(chips,
                      [&](size_t chip) { write_tile_bytes(api, chip, pacer(chip), at.start, line, sizeof(line)); });
    };
    // Every chip's pacer has planned lap `lap`'s expert stage: a tile of its has answered that turn.
    const auto plan_turn = [&](size_t chip, uint32_t lap) { return lap * laps[chip].turns + laps[chip].experts_turn; };
    const auto planned = [&](uint32_t lap) {
        const auto limit = std::chrono::steady_clock::now() + std::chrono::seconds(30);
        for (size_t chip = 0; chip < chips; ++chip) {
            const uint32_t turn = plan_turn(chip, lap);
            uint32_t answered = 0;
            read_tile_bytes(api, chip, pacer(chip), at.done, &answered, sizeof(answered));
            while (answered < turn) {
                if (std::chrono::steady_clock::now() > limit) {
                    throw std::runtime_error("npf spread: chip " + std::to_string(chip) + "'s pacer is at turn " +
                                             std::to_string(answered) + ", not at lap " + std::to_string(lap) + "'s " +
                                             "expert stage");
                }
                std::this_thread::sleep_for(std::chrono::microseconds(100));
                read_tile_bytes(api, chip, pacer(chip), at.done, &answered, sizeof(answered));
            }
            if (answered == ~0u) {
                throw std::runtime_error("npf spread: chip " + std::to_string(chip) +
                                         "'s pacer no longer answers the host's reads");
            }
        }
    };
    // Every chip's lap `lap` is over: each of its pacer's tiles has answered the lap's last turn, a copy tile
    // with its place stored. The pacer then holds the next chunk's first turn for its post.
    const auto ended = [&](uint32_t lap) {
        const auto limit = std::chrono::steady_clock::now() + std::chrono::seconds(30);
        enum : uint8_t {
            behind,
            over,
            lost
        };
        std::vector<uint8_t> chip_is(chips, behind);
        while (std::ranges::count(chip_is, over) != ptrdiff_t(chips)) {
            host_parallel(chips, [&](size_t chip) {
                const uint32_t turn = (lap + 1u) * laps[chip].turns;
                chip_is[chip] = over;
                for (uint32_t t = 0; chip_is[chip] == over && t + 1u < laps[chip].coords.size(); ++t) {
                    uint32_t answered = 0;
                    read_tile_bytes(api, chip, pacer(chip), at.done + t * uint32_t(sizeof(TtNpfGo)), &answered,
                                    sizeof(answered));
                    chip_is[chip] = answered == ~0u ? lost : answered < turn ? behind : over;
                }
            });
            const size_t gone = size_t(std::ranges::find(chip_is, lost) - chip_is.begin());
            if (gone < chips) {
                throw std::runtime_error("npf spread: chip " + std::to_string(gone) +
                                         "'s pacer no longer answers the host's reads");
            }
            if (std::chrono::steady_clock::now() > limit) {
                throw std::runtime_error("npf spread: a chip's tiles have not answered lap " + std::to_string(lap) +
                                         "'s last turn");
            }
        }
    };
    // Layer l's copies from its lap's census: named, cast and tabled.
    const auto plan = [&](uint32_t lap) {
        const uint32_t l = lap % layers;
        Layer &of = state[l];
        std::vector<uint32_t> census(chips * TT_NPF_CENSUS_WORDS);
        host_parallel(chips, [&](size_t chip) {
            read_tile_bytes(api, chip, pacer(chip), at.census + lap % npf_pacer_kept_laps * TT_NPF_CENSUS_WORDS * 4u,
                            census.data() + chip * TT_NPF_CENSUS_WORDS, TT_NPF_CENSUS_WORDS * 4u);
        });
        of.rows = npf_census_rows(census);
        of.stale = true;
        const std::vector<NpfCopy> copies = npf_plan_copies(of.placement, of.rows, slots, most, in_all);
        std::vector<NpfCopyCast> fresh = npf_copy_casts(l, weights[l].placement, of.placement, copies, slots);
        // The hottest experts' copies first on the lists.
        std::ranges::stable_sort(fresh, std::greater{}, [&](const NpfCopyCast &cast) { return of.rows[cast.expert]; });
        std::vector<uint8_t> holder(chips);
        for (NpfCopyCast &cast : fresh) {
            cast.request = lap / request_laps;
            npf_copy_entries(lists[cast.holder], cross[cast.holder], cast);
            holder[cast.holder] = 1u;
            casts.push_back(cast);
            for (uint32_t dests = cast.dests; dests; dests &= dests - 1u) {
                of.waited.push_back({uint32_t(std::countr_zero(dests)), cast.expert, 0u});
            }
        }
        of.placement = npf_placement_with_copies(of.placement, copies, slots);
        host_parallel(chips, [&](size_t chip) {
            // A copy this chip takes: its place for the pacer's plans.
            for (const NpfCopyCast &cast : fresh) {
                if (!(cast.dests >> chip & 1u)) {
                    continue;
                }
                const TtNpfExpert place{npf_placement_channels(weights[l].placement, cast.holder)[cast.from_slot],
                                        npf_copy_slot_addr(l, cast.to_slot) | TT_NPF_EXPERT_STRIPED};
                write_tile_bytes(api, chip, pacer(chip),
                                 at.experts + (l * TT_NPF_EXPERT_PLACES + cast.expert) * uint32_t(sizeof(place)),
                                 &place, sizeof(place));
            }
            for (uint32_t k = 0; holder[chip] && k < lists[chip].size(); ++k) {
                npf_copy_list_write(api, chip, k, lists[chip][k], written[chip][k]);
                written[chip][k] = uint32_t(lists[chip][k].size());
            }
        });
    };
    // The copies whose words are in the chips' landed lines, from waited to landed.
    const auto land = [&] {
        host_parallel(chips, [&](size_t chip) {
            std::vector<uint32_t> lines(layers * 16u);
            read_tile_bytes(api, chip, pacer(chip), at.landed, lines.data(), lines.size() * 4u);
            for (uint32_t l = 0; l < layers; ++l) {
                words[chip * layers + l] = lines[l * 16u];
            }
        });
        for (uint32_t l = 0; l < layers; ++l) {
            Layer &of = state[l];
            const auto here = [&](const NpfCopy &copy) {
                return words[copy.chip * layers + l] == npf_copy_word(copy.expert);
            };
            std::ranges::copy_if(of.waited, std::back_inserter(of.landed), here);
            std::erase_if(of.waited, here);
        }
    };
    // Layer l's table of its landed copies, their shares by its newest rows, into the set the post line does not
    // name, and the layer turned to it. A chip's held experts go into the set in use too, before any line turns:
    // the chip's combine knows a new copy whichever set its line names when the first pairs for it come.
    // The order of a turn's writes is a rule, a step out of its turn refused: the table's copies seen landed by
    // their words; then every chip's held experts into both sets; then the table; then the layer's bit.
    const auto step = [&](Layer &of, Step to) {
        if (uint32_t(to) != (uint32_t(of.step) + 1u) % 4u) {
            throw std::runtime_error("npf spread: a table set's turn is out of its order at step " +
                                     std::to_string(uint32_t(to)));
        }
        of.step = to;
    };
    const auto retable = [&](uint32_t l, bool bare) {
        Layer &of = state[l];
        std::vector<std::vector<uint16_t>> held = weights[l].placement.held;
        for (const NpfCopy &copy : of.landed) {
            if (words[copy.chip * layers + l] != npf_copy_word(copy.expert)) {
                throw std::runtime_error("npf spread: a copy of layer " + std::to_string(l) +
                                         " is tabled without its landed word");
            }
            held[copy.chip].push_back(uint16_t(copy.expert));
        }
        step(of, Step::landed);
        // Every landed copy is held in both sets whatever the table names: `bare` names none.
        const NpfPlacement with =
            npf_placement_with_copies(weights[l].placement, npf_copy_shares(held, of.rows), slots);
        const NpfPlacement &named = bare ? weights[l].placement : with;
        const uint32_t tables = dram_endpoint(npf_table_set_channel, 1u).coord;
        const auto table_of = [&](size_t chip) {
            TtNpfExpertChips table = npf_expert_chips(named, uint32_t(chip));
            const TtNpfExpertChips all = npf_expert_chips(with, uint32_t(chip));
            std::ranges::copy(all.held, table.held);
            return table;
        };
        host_parallel(chips, [&](size_t chip) {
            const TtNpfExpertChips table = table_of(chip);
            for (uint32_t set = 0; set < 2u; ++set) {
                write_tile_bytes(api, chip, tables, npf_table_set_addr(l, set) + offsetof(TtNpfExpertChips, held),
                                 table.held, sizeof(table.held));
            }
        });
        step(of, Step::held);
        host_parallel(chips, [&](size_t chip) {
            const TtNpfExpertChips table = table_of(chip);
            write_tile_bytes(api, chip, tables, npf_table_set_addr(l, of.set ^ 1u), &table, sizeof(table));
        });
        step(of, Step::tabled);
        of.set ^= 1u;
        of.tabled = bare ? 0u : uint32_t(of.landed.size());
        of.stale = false;
        sets ^= uint64_t(1) << l;
        post();
        step(of, Step::turned);
    };
    // A request's end, before the post of lap `lap`, the next request's first: nothing of its copies is left to
    // the next. Its last lap is over on every chip, so no copy tile sends and no plan reads a table, and the
    // fabric is quiet, so no piece of a cast is yet to land. Then the copy tiles' lists are empty, both table sets
    // of every layer the lay's, the landed lines clear and a copy's chip without a place for its expert: a slot
    // keeps its bytes under no table until a cast of a later request lands on it. The copies the host saw whole
    // stay with their casts, for the run's check of the slots.
    const auto reset = [&](uint32_t lap) {
        const uint32_t request = lap / request_laps - 1u, tables = dram_endpoint(npf_table_set_channel, 1u).coord;
        ended(lap - 1u);
        npf_fabric_quiet(api, fabric);
        land();
        const size_t first = size_t(std::ranges::find(casts, request, &NpfCopyCast::request) - casts.begin());
        for (NpfCopyCast &cast : std::span(casts).subspan(first)) {
            for (const NpfCopy &copy : state[cast.layer].landed) {
                cast.landed |= copy.expert == cast.expert ? cast.dests & 1u << copy.chip : 0u;
            }
        }
        const std::vector<uint8_t> clear(layers * 64u);
        host_parallel(chips, [&](size_t chip) {
            for (uint32_t k = 0; k < lists[chip].size(); ++k) {
                npf_copy_list_clear(api, chip, k);
                lists[chip][k].clear();
                written[chip][k] = 0u;
            }
            for (uint32_t l = 0; l < layers; ++l) {
                const TtNpfExpertChips table = npf_expert_chips(weights[l].placement, uint32_t(chip));
                for (uint32_t set = 0; set < 2u; ++set) {
                    write_tile_bytes(api, chip, tables, npf_table_set_addr(l, set), &table, sizeof(table));
                }
            }
            write_tile_bytes(api, chip, pacer(chip), at.landed, clear.data(), clear.size());
            for (const NpfCopyCast &cast : std::span(casts).subspan(first)) {
                if (!(cast.dests >> chip & 1u)) {
                    continue;
                }
                const NpfChunkLayer &of = weights[cast.layer];
                const TtNpfExpert place =
                    npf_inplace_experts_of(of.ffn, uint32_t(chip), cast.layer, of.placement)[cast.expert];
                write_tile_bytes(api, chip, pacer(chip),
                                 at.experts +
                                     (cast.layer * TT_NPF_EXPERT_PLACES + cast.expert) * uint32_t(sizeof(place)),
                                 &place, sizeof(place));
            }
        });
        std::ranges::fill(words, 0u);
        for (uint32_t l = 0; l < layers; ++l) {
            Layer &of = state[l];
            of.placement = weights[l].placement;
            of.rows.clear();
            of.waited.clear();
            of.landed.clear();
            of.tabled = 0u;
            of.stale = false;
        }
        ++posted;
        post();
    };
    post();
    std::string report, by_layer, draws;
    std::mt19937 random(adverse);
    // The host's time by part, in ms: the landings' reads, the turns, the plans; and a request's end's.
    double host_ms = 0, most_ms = 0, part_ms[3] = {}, reset_ms = 0;
    const auto timed = [&](double &ms, const auto &part) {
        const auto began = std::chrono::steady_clock::now();
        part();
        ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - began).count();
    };
    uint32_t in_table = 0, were_named = 0, late = 0;
    for (uint32_t lap = 0; lap + 1u < passes; ++lap) {
        if (lap && lap % request_laps == 0u) {
            timed(reset_ms, [&] { reset(lap); });
        }
        planned(lap);
        const auto from = std::chrono::steady_clock::now();
        const uint32_t own = lap % layers, next = (lap + 1u) % layers;
        const uint32_t target = lap + npf_spread_ahead, turned = target % layers;
        // The lap's request: its first lap and the lap after its last. A lap of a later chunk of it is `later`.
        const uint32_t begins = lap - lap % request_laps, ends = begins + request_laps;
        const auto later = [&](uint32_t of) { return of >= begins + layers && of < ends; };
        timed(part_ms[0], land);
        // First what a lap ahead takes: the layer of the lap npf_spread_ahead laps on is turned, when that lap is
        // a later chunk's, the layer has landed copies and its table lacks some of them or is older than its
        // rows. A turn that its lap's plan did not wait for is late: that lap ran on the table before.
        const Layer &ahead = state[turned];
        const bool turns =
            later(target) && !ahead.landed.empty() && (ahead.stale || ahead.landed.size() > ahead.tabled);
        uint32_t answered = 0;
        if (turns) {
            timed(part_ms[1], [&] { retable(turned, false); });
            read_tile_bytes(api, 0u, pacer(0u), at.done, &answered, sizeof(answered));
        }
        const bool missed = turns && answered >= plan_turn(0u, target);
        late += missed;
        // The request's next chunk is posted ahead; another request's first waits for this one's end (reset).
        const bool posts = own == layers - 1u - npf_spread_ahead && later(target + 1u);
        posted += posts;
        if (posts) {
            post();
        }
        // Then this lap's rows and the copies they ask for, which no lap waits for.
        if (later(lap + layers)) {
            timed(part_ms[2], [&] { plan(lap); });
        }
        // The adverse draws: a layer that has landed copies (the lap's own, the next lap's or any) turned after a
        // wait within a lap's time, to its table of them or to one that names none, whichever it is not on.
        std::vector<uint32_t> turnable;
        for (uint32_t l = 0; l < layers; ++l) {
            turnable.insert(turnable.end(), state[l].landed.empty() ? 0u : 1u, l);
        }
        if (adverse && !turnable.empty() && random() % 2u) {
            const uint32_t pick = uint32_t(random() % 3u), any = turnable[random() % turnable.size()];
            const uint32_t wished = pick == 0u ? own : pick == 1u ? next : any;
            const uint32_t l = state[wished].landed.empty() ? any : wished, wait_us = uint32_t(random() % 6000u);
            const bool bare = state[l].tabled != 0u;
            std::this_thread::sleep_for(std::chrono::microseconds(wait_us));
            retable(l, bare);
            draws += " " + std::to_string(lap) + ":" + std::to_string(l) + ":" + std::to_string(wait_us) +
                     (bare ? ":none" : ":landed");
        }
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - from).count();
        host_ms += ms;
        most_ms = std::max(most_ms, ms);
        // What the lap the turn was for finds of its layer: the copies in its table, of those named.
        if (!later(target)) {
            continue;
        }
        const Layer &of = state[turned];
        in_table += of.tabled;
        were_named += uint32_t(of.landed.size() + of.waited.size());
        by_layer += " " + std::to_string(of.tabled) + "/" + std::to_string(of.landed.size() + of.waited.size()) +
                    (missed ? "!" : "");
        if (turned + 1u < layers) {
            continue;
        }
        report += "npf spread, chunk " + std::to_string((target - begins) / layers + 1u) + " of request " +
                  std::to_string(begins / request_laps + 1u) + ", " + std::to_string(npf_spread_ahead) +
                  " laps before each of its layers' laps: " + std::to_string(in_table) +
                  " copies landed and in the tables it took, of " + std::to_string(were_named) + " named, " +
                  std::to_string(late) + " of the layers' turns late (!); by layer:" + by_layer + "\n";
        in_table = were_named = late = 0;
        by_layer.clear();
    }
    char text[400];
    const double per = 1.0 / std::max(passes - 1u, 1u);
    std::snprintf(text, sizeof(text),
                  "npf spread, the host's part of a lap: %.2f ms the mean, %.2f the most; of the mean the landings' "
                  "reads %.2f, the turns %.2f, the plans %.2f; %zu casts named in all; %u requests of %u chunks, the "
                  "host's part of the ends between them %.1f ms in all\n",
                  host_ms * per, most_ms, part_ms[0] * per, part_ms[1] * per, part_ms[2] * per, casts.size(),
                  passes / request_laps, request_chunks, reset_ms);
    if (adverse) {
        report += "npf spread, adverse turns drawn from seed " + std::to_string(adverse) +
                  ", each the lap the host was at, the layer, its wait in us and the table it turned to:" + draws +
                  "\n";
    }
    return report + text;
}

// A routed expert's slot as its channels' parts (npf_expert_parts).
using NpfSlotParts = std::array<std::vector<uint8_t>, TT_BH_DRAM_CHANNELS>;
static NpfSlotParts npf_slot_read(TtSimApi &api, size_t chip, uint32_t layer, uint32_t slot) {
    NpfSlotParts parts;
    for (uint32_t c = 0; c < TT_BH_DRAM_CHANNELS; ++c) {
        parts[c].resize(size_t(npf_copy_part_lines()) * 64u);
        read_tile_bytes(api, chip, dram_endpoint(c, 1u).coord, npf_copy_slot_addr(layer, slot), parts[c].data(),
                        parts[c].size());
    }
    return parts;
}
// A cast's expert as its holder's slot was laid, which is what its copies hold.
static NpfSlotParts npf_cast_parts(const NpfChunkSource &source, std::span<const NpfChunkLayer> weights,
                                   const NpfCopyCast &cast) {
    const uint32_t channel = npf_placement_channels(weights[cast.layer].placement, cast.holder)[cast.from_slot];
    return npf_expert_parts(channel, false, source.image(cast.layer, cast.expert));
}
static bool npf_slot_line_is(const std::vector<uint8_t> &part, uint32_t line, const uint8_t *bytes) {
    return std::equal(bytes, bytes + 64u, part.begin() + size_t(line) * 64u);
}

// How `chip`'s slot `slot` of layer `layer` as read (`read`) differs from what it should hold (`expect`): the lines
// that differ, their runs and how many of those are whole pieces of a cast (TT_NPF_ROW_BYTES from a piece's start in
// a channel's part), the first one, what a second read of its channel gives, and whose bytes the lines are: zeros,
// the copy slots' fill, or the same lines of an expert that a cast of the run took from this chip or brought to it,
// in any channel of that expert's slot.
static std::string npf_slot_unlike(TtSimApi &api, const NpfChunkSource &source, std::span<const NpfChunkLayer> weights,
                                   std::span<const NpfCopyCast> casts, size_t chip, uint32_t layer, uint32_t slot,
                                   const NpfSlotParts &read, const NpfSlotParts &expect) {
    constexpr uint32_t channels = TT_BH_DRAM_CHANNELS, piece = TT_NPF_ROW_BYTES / 64u;
    const uint32_t lines = npf_copy_part_lines();
    const std::vector<uint8_t> zeros(64u), fill(64u, uint8_t(0xA5u));
    // The differing lines, a (channel, line) each, those that are neither zeros nor the fill last.
    std::vector<std::array<uint32_t, 2>> plain, named;
    uint32_t runs = 0, whole = 0, of_zeros = 0, of_fill = 0;
    for (uint32_t c = 0; c < channels; ++c) {
        for (uint32_t n = 0, from = lines; n <= lines; ++n) {
            const bool differs = n < lines && !npf_slot_line_is(expect[c], n, read[c].data() + size_t(n) * 64u);
            if (differs && from == lines) {
                from = n;
            }
            if (!differs && from != lines) {
                ++runs;
                whole += from % piece == 0u && (n % piece == 0u || n == lines);
                from = lines;
            }
            if (!differs) {
                continue;
            }
            const bool zero = npf_slot_line_is(read[c], n, zeros.data()),
                       filled = npf_slot_line_is(read[c], n, fill.data());
            of_zeros += zero;
            of_fill += filled;
            (zero || filled ? plain : named).push_back({c, n});
        }
    }
    if (plain.empty() && named.empty()) {
        throw std::runtime_error("npf slots: a slot said to differ does not");
    }
    const std::array<uint32_t, 2> at =
        std::min(plain.empty() ? named.front() : plain.front(), named.empty() ? plain.front() : named.front());
    std::vector<uint8_t> again(read[at[0]].size());
    read_tile_bytes(api, chip, dram_endpoint(at[0], 1u).coord, npf_copy_slot_addr(layer, slot), again.data(),
                    again.size());
    const uint8_t *got = read[at[0]].data() + size_t(at[1]) * 64u, *want = expect[at[0]].data() + size_t(at[1]) * 64u;
    char text[400];
    std::snprintf(text, sizeof(text),
                  "\n  layer %u chip %zu slot %u: %zu lines differ in %u runs, %u of them whole pieces; the first in "
                  "channel %u at line %u (%02x%02x%02x%02x for %02x%02x%02x%02x); a second read gives %s; %u of the "
                  "lines are zeros and %u the fill's",
                  layer, chip, slot, plain.size() + named.size(), runs, whole, at[0], at[1], got[0], got[1], got[2],
                  got[3], want[0], want[1], want[2], want[3],
                  again == read[at[0]]     ? "the same"
                  : again == expect[at[0]] ? "what it should hold"
                                           : "a third thing",
                  of_zeros, of_fill);
    std::string whose = text;
    // The casts of this chip, an expert of a layer once: the named lines that are that expert's in a channel.
    std::vector<std::array<uint32_t, 2>> seen;
    for (const NpfCopyCast &cast : casts) {
        const std::array<uint32_t, 2> expert{cast.layer, cast.expert};
        if ((cast.holder != chip && !(cast.dests >> chip & 1u)) || std::ranges::find(seen, expert) != seen.end()) {
            continue;
        }
        seen.push_back(expert);
        const NpfSlotParts parts = npf_cast_parts(source, weights, cast);
        uint32_t most = 0, shift = 0;
        for (uint32_t k = 0; k < channels; ++k) {
            const uint32_t same = uint32_t(std::ranges::count_if(named, [&](const std::array<uint32_t, 2> &line) {
                return npf_slot_line_is(parts[(line[0] + k) % channels], line[1],
                                        read[line[0]].data() + size_t(line[1]) * 64u);
            }));
            shift = same > most ? k : shift;
            most = std::max(most, same);
        }
        if (most == 0u) {
            continue;
        }
        std::snprintf(text, sizeof(text),
                      "; %u are layer %u's expert %u's (cast from chip %u to chips %08x), %u channels on", most,
                      cast.layer, cast.expert, cast.holder, cast.dests, shift);
        whose += text;
    }
    return whose;
}

// After a run that cast copies, the fabric stopped: every expert slot of every chip read back, of the layers that
// had casts, the chips' `slots` slots a layer. A slot of the lay holds its expert's image. A copy slot holds a
// landed copy's expert as its holder has it; the fill where no cast named it; and under a cast whose word has not
// come, lines of that expert's or of the fill. Returns the slots that hold anything else, each told
// (npf_slot_unlike), after a line of the counts and the read's time.
// After a run that cast none (`cast_run` false: its copies a file's, laid by the host with the lay) every layer's
// slots of the lay are read, the file's copies among them, and no slot past them: the run put nothing there.
static std::string npf_slots_check(TtSimApi &api, NpfFabricStopped, const NpfChunkSource &source,
                                   std::span<const NpfChunkLayer> weights, std::span<const NpfCrossLap> laps,
                                   std::span<const NpfCopyCast> casts, uint32_t slots, bool cast_run) {
    const size_t chips = laps.size();
    const uint32_t lines = npf_copy_part_lines();
    const std::vector<uint8_t> fill(64u, uint8_t(0xA5u));
    const auto began = std::chrono::steady_clock::now();
    // By chip: slots of the lay, landed copies, slots no cast named and slots under a cast not landed, each kind
    // read and as it should be.
    enum Kind : uint32_t {
        laid,
        landed,
        bare,
        partly,
        kinds
    };
    std::vector<std::array<std::array<uint32_t, 2>, kinds>> counts(chips);
    std::vector<std::string> unlike(chips);
    uint32_t layers = 0;
    for (uint32_t l = 0; l < weights.size(); ++l) {
        if (cast_run && std::ranges::find(casts, l, &NpfCopyCast::layer) == casts.end()) {
            continue;
        }
        ++layers;
        const NpfPlacement &base = weights[l].placement;
        host_parallel(chips, [&](size_t chip) {
            uint32_t word = 0;
            read_tile_bytes(api, chip, laps[chip].coords.back(), npf_pacer_place().landed + l * 64u, &word,
                            sizeof(word));
            const std::vector<uint8_t> channels = npf_placement_channels(base, uint32_t(chip));
            const uint32_t read_slots = cast_run ? slots : uint32_t(base.held[chip].size());
            for (uint32_t slot = 0; slot < read_slots; ++slot) {
                const NpfSlotParts read = npf_slot_read(api, chip, l, slot);
                const auto told = [&](Kind kind, const NpfSlotParts &expect, bool is) {
                    counts[chip][kind][0] += 1u;
                    counts[chip][kind][1] += is;
                    unlike[chip] += is ? "" : npf_slot_unlike(api, source, weights, casts, chip, l, slot, read, expect);
                };
                if (slot < base.held[chip].size()) {
                    const NpfSlotParts image =
                        npf_expert_parts(channels[slot], false, source.image(l, base.held[chip][slot]));
                    told(laid, image, read == image);
                    continue;
                }
                // The casts that named the slot, a request's one at the most, the last request's last.
                std::vector<const NpfCopyCast *> named;
                for (const NpfCopyCast &cast : casts) {
                    if (cast.layer != l || cast.to_slot != slot || !(cast.dests >> chip & 1u)) {
                        continue;
                    }
                    if (!named.empty() && named.back()->request == cast.request) {
                        throw std::runtime_error("npf slots: two casts of a request name chip " + std::to_string(chip) +
                                                 "'s slot " + std::to_string(slot) + " of layer " + std::to_string(l));
                    }
                    named.push_back(&cast);
                }
                if (named.empty()) {
                    NpfSlotParts filled;
                    filled.fill(std::vector<uint8_t>(size_t(lines) * 64u, uint8_t(0xA5u)));
                    told(bare, filled, read == filled);
                    continue;
                }
                // The last cast's copy is whole by its word, an earlier request's by what its host saw at its end.
                const auto whole = [&](const NpfCopyCast *cast) {
                    return word == npf_copy_word(cast->expert) || (cast->landed >> chip & 1u);
                };
                std::vector<NpfSlotParts> images;
                for (size_t i = named.size(); i-- > 0u;) {
                    images.push_back(npf_cast_parts(source, weights, *named[i]));
                    if (whole(named[i])) {
                        break;
                    }
                }
                if (whole(named.back())) {
                    told(landed, images[0], read == images[0]);
                    continue;
                }
                // Under a cast not landed: lines of its expert's, or of what the slot held before it, the casts
                // before back to a whole copy, or the fill where none was whole.
                const bool filled = images.size() == named.size() && !whole(named.front());
                const auto known = [&](uint32_t c, uint32_t n) {
                    const uint8_t *line = read[c].data() + size_t(n) * 64u;
                    return (filled && std::equal(line, line + 64u, fill.begin())) ||
                           std::ranges::any_of(
                               images, [&](const NpfSlotParts &image) { return npf_slot_line_is(image[c], n, line); });
                };
                bool either = true;
                for (uint32_t c = 0; either && c < TT_BH_DRAM_CHANNELS; ++c) {
                    for (uint32_t n = 0; either && n < lines; ++n) {
                        either = known(c, n);
                    }
                }
                told(partly, images[0], either);
            }
        });
    }
    std::array<std::array<uint32_t, 2>, kinds> all{};
    std::string names;
    for (size_t chip = 0; chip < chips; ++chip) {
        for (uint32_t k = 0; k < kinds; ++k) {
            all[k][0] += counts[chip][k][0];
            all[k][1] += counts[chip][k][1];
        }
        names += unlike[chip];
    }
    std::printf("npf slots read back, every chip's %u of the %u layers %s: %u of the lay's %u their "
                "experts' images, %u of %u landed copies their experts as their holders have them, %u of %u slots "
                "no cast named the fill, %u of %u under a cast not landed lines of its expert's or of the fill; "
                "%.1f GB read in %.1f s%s\n",
                slots, layers, cast_run ? "that had casts" : "of a run with no cast, its lay's slots alone",
                all[laid][1], all[laid][0], all[landed][1], all[landed][0], all[bare][1], all[bare][0], all[partly][1],
                all[partly][0],
                double(all[laid][0] + all[landed][0] + all[bare][0] + all[partly][0]) * lines * 64.0 *
                    TT_BH_DRAM_CHANNELS * 1e-9,
                std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count(), names.c_str());
    return names;
}

// After a run that cast copies (`casts`, from the copy tiles' `lists` by chip): what the holders' copy tiles sent,
// by their places' accounts, a line; every holder's slot read back against its expert's image, every copy against
// its holder's slot, and its word in its chip's landed line. A copy whose word is there and that is not its
// holder's slot fails the run, and with `every` one whose word is not.
static void npf_copy_check(TtSimApi &api, NpfFabricStopped, const NpfChunkSource &source,
                           std::span<const NpfChunkLayer> weights, std::span<const NpfCrossLap> laps,
                           std::span<const NpfCopyCast> casts,
                           const std::vector<std::vector<std::vector<TtNpfCastEntry>>> &lists, uint32_t budget,
                           bool every) {
    const size_t chips = lists.size();
    std::vector<std::vector<NpfCopySent>> sent(chips);
    host_parallel(chips, [&](size_t chip) {
        for (uint32_t k = 0; k < lists[chip].size(); ++k) {
            sent[chip].push_back(npf_copy_sent(api, chip, k, lists[chip][k]));
        }
    });
    // A chip's copies: landed by their words, and of those the ones equal to their holders' slots. The casts a
    // layer's run of them at a time: the holders' slots as they are after the run, each chip its own, its
    // expert's image still, then the chips' copies.
    std::vector<std::array<uint32_t, 3>> copies(chips);
    std::vector<uint8_t> kept(casts.size());
    std::vector<std::string> unlike(casts.size());
    for (size_t first = 0, end = 0; first < casts.size(); first = end) {
        while (end < casts.size() && casts[end].layer == casts[first].layer) {
            ++end;
        }
        std::vector<NpfSlotParts> held(end - first);
        host_parallel(chips, [&](size_t chip) {
            for (size_t i = first; i < end; ++i) {
                const NpfCopyCast &cast = casts[i];
                if (cast.holder != chip) {
                    continue;
                }
                held[i - first] = npf_slot_read(api, chip, cast.layer, cast.from_slot);
                const NpfSlotParts image = npf_cast_parts(source, weights, cast);
                kept[i] = held[i - first] == image;
                unlike[i] = kept[i] ? ""
                                    : npf_slot_unlike(api, source, weights, casts, chip, cast.layer, cast.from_slot,
                                                      held[i - first], image);
            }
        });
        host_parallel(chips, [&](size_t chip) {
            for (size_t i = first; i < end; ++i) {
                const NpfCopyCast &cast = casts[i];
                if (!(cast.dests >> chip & 1u)) {
                    continue;
                }
                uint32_t word = 0;
                read_tile_bytes(api, chip, laps[chip].coords.back(), npf_pacer_place().landed + cast.layer * 64u, &word,
                                sizeof(word));
                const bool landed = word == npf_copy_word(cast.expert);
                copies[chip][0] += 1u;
                copies[chip][1] += landed;
                copies[chip][2] += landed && npf_slot_read(api, chip, cast.layer, cast.to_slot) == held[i - first];
            }
        });
    }
    uint32_t all = 0, landed = 0, equal = 0, first_lap = UINT32_MAX, last_lap = 0, holders = 0, short_lists = 0;
    uint64_t bytes = 0;
    std::string by_holder;
    for (size_t chip = 0; chip < chips; ++chip) {
        all += copies[chip][0];
        landed += copies[chip][1];
        equal += copies[chip][2];
        uint64_t chip_bytes = 0, cycles = 0;
        uint32_t from = UINT32_MAX, to = 0, gos = 0;
        for (const NpfCopySent &tile : sent[chip]) {
            chip_bytes += tile.bytes;
            cycles += tile.place.cycles;
            gos = std::max(gos, tile.place.gos);
            from = tile.place.gos ? std::min(from, tile.place.first_lap - 1u) : from;
            to = std::max(to, tile.place.last_lap);
            short_lists += !tile.whole;
        }
        if (chip_bytes == 0u) {
            continue;
        }
        ++holders;
        bytes += chip_bytes;
        first_lap = std::min(first_lap, from);
        last_lap = std::max(last_lap, to);
        char text[160];
        std::snprintf(text, sizeof(text), " %zu: %.1f MB in laps %u to %u, %.1f MB a lap, %.2f GB/s a tile;", chip,
                      double(chip_bytes) * 1e-6, from, to - 1u, double(chip_bytes) * 1e-6 / gos,
                      double(chip_bytes) / (double(cycles) / laps[chip].mhz) * 1e-3);
        by_holder += text;
    }
    const uint32_t still = uint32_t(std::ranges::count(kept, 1u));
    std::printf("npf copies cast under the laps, a copy tile %u pieces a lap at the most: %u copies, %u landed by "
                "their words and %u equal to their holders' slots as read back, %u of the %zu slots cast from their "
                "experts' images still; %u holders sent %.1f MB in laps %u to %u, %u of the copy tiles' lists not "
                "sent whole; by holder, its bytes, the laps its tiles sent in, its bytes a lap and a tile's rate "
                "while it sends:%s\n",
                budget, all, landed, equal, still, casts.size(), holders, double(bytes) * 1e-6,
                holders ? first_lap : 0u, holders ? last_lap - 1u : 0u, short_lists, by_holder.c_str());
    if ((every && landed != all) || equal != landed || still != casts.size()) {
        throw std::runtime_error("npf copies: " + std::to_string(all - landed) + " copies have not landed, " +
                                 std::to_string(landed - equal) + " that have are not their holders' slots and " +
                                 std::to_string(casts.size() - still) + " holders' slots are not their images:" +
                                 std::accumulate(unlike.begin(), unlike.end(), std::string()));
    }
}

// The chips of a run in place's `homes` homes on the grid's first `count` chips, spread along the grid's line: a
// request's order over them.
static std::vector<uint32_t> npf_inplace_home_chips(const EthGrid &grid, uint32_t count, uint32_t homes) {
    std::vector<uint32_t> along(count), home_chips;
    std::iota(along.begin(), along.end(), 0u);
    std::ranges::sort(along, {}, [&](uint32_t chip) { return std::pair{grid.at[chip][1], grid.at[chip][0]}; });
    for (uint32_t h = 0; h < homes; ++h) {
        home_chips.push_back(along[size_t(h) * count / homes]);
    }
    return home_chips;
}

// A packed run's requests (NpfInplaceRun's pack) as its chunk's (NpfChunkPart): each over its homes after the
// request before's, the prompt of its place among them, from its start (0, or a turn's), its end's rows into its
// homes (0: at their end). Throws unless they pack the run's homes (npf_chunk_parts_hold).
static std::vector<NpfChunkPart> npf_inplace_packed(const NpfInplaceRun &run) {
    std::vector<NpfChunkPart> parts;
    uint32_t first = 0;
    for (const NpfInplacePack &pack : run.pack) {
        const uint32_t rows = pack.homes * run.rows;
        if (pack.end <= pack.start || pack.end - pack.start > rows) {
            throw std::runtime_error("npf pack: a packed request's end at " + std::to_string(pack.end) +
                                     " positions is not inside its " + std::to_string(rows) + " rows from " +
                                     std::to_string(pack.start));
        }
        const uint32_t end_rows = pack.end - pack.start;
        parts.push_back({first, pack.homes, uint32_t(parts.size()), pack.start, end_rows == rows ? 0u : end_rows});
        first += pack.homes;
    }
    npf_chunk_parts_hold(parts, run.homes ? run.homes : run.chips, run.rows);
    return parts;
}
// The chips of a packed request's homes, `part`'s of the run's `home_chips` in their order.
static std::vector<uint32_t> npf_inplace_part_chips(const std::vector<uint32_t> &home_chips, const NpfChunkPart &part) {
    return {home_chips.begin() + part.first_home, home_chips.begin() + part.first_home + part.homes};
}

// The kept x and streams of the chunk `chunk` of the programs' table (NpfBenchMap's x_kept) as the request's homes
// `home_chips` hold them, `rows` rows each: a hash of each home's rows' x with their scales and one of their
// streams' records, and of each kind the hash of the homes' hashes in the request's order.
struct NpfKeptHashes {
    std::string x, streams;
};
static NpfKeptHashes npf_kept_hashes(TtSimApi &api, const std::vector<uint32_t> &home_chips, uint32_t rows,
                                     uint32_t chunk) {
    std::vector<Sha256::Digest> x(home_chips.size()), streams(home_chips.size());
    host_parallel(home_chips.size(), [&](size_t h) {
        const std::vector<uint8_t> of_x =
            npf_read_records(api, home_chips[h], npf_bench.x_kept.of(chunk), rows, TT_NPF_ROW_BYTES);
        Sha256 hash_x, hash_streams;
        for (uint32_t row = 0; row < rows; ++row) {
            hash_x.add(of_x.data() + size_t(row) * TT_NPF_ROW_BYTES, TT_NPF_ROW_X_BYTES + 4u);
        }
        x[h] = hash_x.finish();
        const std::vector<uint8_t> of_streams =
            npf_read_records(api, home_chips[h], npf_bench.streams_kept.of(chunk), rows, TT_NPF_STREAMS_BYTES);
        hash_streams.add(of_streams.data(), of_streams.size());
        streams[h] = hash_streams.finish();
    });
    const auto over = [](const std::vector<Sha256::Digest> &homes) {
        Sha256 hash;
        for (const Sha256::Digest &home : homes) {
            hash.add(home.data(), home.size());
        }
        return Sha256::hex(hash.finish());
    };
    return {over(x), over(streams)};
}

// A reuse layer in place on the grid's first `count` chips at once (npf_layer_bench, NpfCross): `homes` of them
// `rows` rows of its own each, every chip TT_DSV41_CHIP_EXPERTS of the routed experts, the rows' routes over all
// the chips' experts. A lap's units wait for every home's dispatch and a home's sums for every chip's combine;
// each home checks its probed rows against the proxy as one chip's layer does. The other chips of the run only
// run units (npf_expert_chip), in `expert_parts` parts, and the grid's other chips only relay. The homes are
// spread along the grid's line, so that the expert chips' records do not all cross one cut.
// With `request` the homes' rows are one request's, a lap a chunk of it over the homes in their order along the
// line: a home's rows go on from the home before's, whose last entries the window's cast brings it
// (npf_window_lists), and the first home's of a lap from the last's of the lap before.
// With `layers` a chunk of the request is that many laps, its layers in turn on the same rows: a layer takes the
// rows as the layer before left them, a home's window is the home before's entries of the same layer, and the
// first home's those the last home left it of that layer of the chunk before (npf_carry_unit). The last lap's
// probed rows are checked against proxies of the rows the chips hold of the layer before.
// The bench is a lay (npf_inplace_lay), a run on it (npf_inplace_run) and the laid stores' read-back; a server's
// makes are runs on one lay.

// Throws unless `run` is a run in place the Galaxy's `chips` chips take, `source` its chunk's layers' or none.
static void npf_inplace_require(size_t chips, const NpfInplaceRun &run, const NpfChunkSource *source) {
    const uint32_t count = run.chips, homes = run.homes ? run.homes : run.chips, passes = run.passes;
    const uint32_t casts = run.casts, layers = run.layers;
    const bool request = run.request;
    if (count < 2u || count > chips || casts == 0u || homes == 0u || homes > count || (request && homes < 2u) ||
        (layers && (!request || passes % layers || homes != count)) || (source && !layers)) {
        throw std::runtime_error("npf in place: 2 to 32 chips, a home or more of them (two for a request over "
                                 "them), a cast tile a chip or more, and a chunk's layers a request's over every "
                                 "chip, the laps whole chunks");
    }
    if (run.check_slots && !run.cast_copies && !run.spread && run.copies.empty()) {
        throw std::runtime_error("npf in place: the slots are read back after a run that casts copies or lays a "
                                 "copies' file's");
    }
    if ((run.cast_copies || run.spread) && (!source || homes != count || (run.cast_copies && run.spread) ||
                                            (run.spread && (!run.spread_copies || !run.spread_later)))) {
        throw std::runtime_error("npf in place: copies are cast of a source's experts, every chip a home, a file's "
                                 "or the spread's, the spread's so many a layer at a budget for the first chunk "
                                 "and one for the later ones");
    }
    if (run.spread && run.spread_in_all < run.spread_copies) {
        throw std::runtime_error("npf in place: the spread's copies of a layer in all are " +
                                 std::to_string(run.spread_in_all) + ", fewer than the " +
                                 std::to_string(run.spread_copies) + " a plan may name");
    }
    if (run.spread && (!run.spread_request || passes / layers % run.spread_request)) {
        throw std::runtime_error("npf in place: the spread's run of " + std::to_string(passes / layers) +
                                 " chunks is not whole requests of " + std::to_string(run.spread_request));
    }
    if (run.spread && layers <= npf_spread_ahead) {
        throw std::runtime_error("npf in place: the spread turns a layer " + std::to_string(npf_spread_ahead) +
                                 " laps ahead, a chunk is more layers than that");
    }
    if (run.check_laid && !layers) {
        throw std::runtime_error("npf in place: --check-laid reads back a chunk's layers' weights (--layers)");
    }
    if (run.laid < layers || (!layers && run.laid)) {
        throw std::runtime_error("npf in place: a chunk of " + std::to_string(layers) +
                                 " layers names the layers whose weights the chips hold (--laid), as many or more, " +
                                 "and it names " + std::to_string(run.laid));
    }
    if (run.laid != layers && (!source || !run.copies.empty() || run.cast_copies || run.spread)) {
        throw std::runtime_error("npf in place: the layers laid past a chunk's are a source's, with no copies' "
                                 "file, cast or spread");
    }
}

// What a lay in place leaves the runs on it: the chunk's layers' weights as laid, the cache layer's, and the dense
// banks' parts.
struct NpfInplaceLaid {
    std::vector<NpfChunkLayer> weights;
    std::optional<NpfCacheLayer> cache;
    NpfDenseLay dense_lay;
    // The layers laid past the chunk's (NpfInplaceRun's laid), in the places after its layers': no lap runs them
    // and nothing reads their kind.
    std::vector<NpfChunkLayer> upper = {};
    // The weights in the map's place `l` of a layer's.
    const NpfChunkLayer &layer(uint32_t l) const {
        return l < weights.size() ? weights[l] : upper.at(l - weights.size());
    }
};

// The files the process has open, by the system's list of them (Linux), or 0 where the list does not open.
static uint32_t npf_open_files() {
    DIR *list = opendir("/proc/self/fd");
    if (!list) {
        return 0u;
    }
    uint32_t count = 0;
    while (const dirent *entry = readdir(list)) {
        count += entry->d_name[0] != '.';
    }
    closedir(list);
    // The list's own is one of them.
    return count - 1u;
}

// The layers whose share files are read side by side: a layer's read has a file open a core at the most, and the
// layers at once keep them within half of what the process's open files' limit leaves.
static uint32_t npf_lay_readers() {
    rlimit limit{};
    if (getrlimit(RLIMIT_NOFILE, &limit) != 0) {
        throw std::runtime_error("npf in place: the process's open files' limit could not be read");
    }
    const uint64_t open = npf_open_files(), cores = std::max(1u, std::thread::hardware_concurrency());
    const uint64_t readers = limit.rlim_cur > open ? (limit.rlim_cur - open) / (2u * cores) : 0u;
    if (!readers) {
        throw std::runtime_error("npf in place: an open files' limit of " + std::to_string(limit.rlim_cur) + " with " +
                                 std::to_string(open) + " open leaves no layer's read a file a core on " +
                                 std::to_string(cores) + " cores");
    }
    return uint32_t(std::min<uint64_t>(readers, UINT32_MAX));
}

// The lay of `run` on the Galaxy's `chips` chips: the map, and a chunk's layers' weights into every chip's DRAM at
// once, the source's, or the bench's random ones a layer with the routes kept to the run's chips' experts; then
// the source's layers past the chunk's that the run names laid.
static NpfInplaceLaid npf_inplace_lay(TtSimApi &api, size_t chips, const NpfInplaceRun &run,
                                      const NpfChunkSource *source) {
    const uint32_t count = run.chips, q = run.q, layers = run.layers;
    npf_inplace_require(chips, run, source);
    npf_bench_inplace(std::max(run.laid, 1u), run.rows);
    NpfInplaceLaid lay{std::vector<NpfChunkLayer>(layers), std::nullopt, {}};
    std::vector<NpfChunkLayer> &weights = lay.weights;
    std::optional<NpfCacheLayer> &cache = lay.cache;
    NpfDenseLay &dense_lay = lay.dense_lay;
    lay.upper.resize(run.laid - layers);
    const auto loading = std::chrono::steady_clock::now();
    const auto made = [&](size_t l) {
        if (l >= layers) {
            lay.upper[l - layers] = source->layer(uint32_t(l), false);
            return;
        }
        if (source) {
            // Every expert's image of the layer a checked run's proxies take, its last lap's: none of a layer whose
            // experts have no place, which leaves its ring alone.
            const bool last = l + 1u + run.upper_laps == layers + run.upper_run;
            weights[l] = source->layer(uint32_t(l), last && l < npf_inplace_expert_layers);
            return;
        }
        std::mt19937 random(uint32_t(8181u + 97u * l));
        weights[l].ffn = npf_random_ffn_weights(random);
        weights[l].attn = npf_random_attn_weights(random, false);
        weights[l].placement = npf_placement_in_order(count);
        for (size_t e = size_t(count) * TT_DSV41_CHIP_EXPERTS; e < weights[l].ffn.router.bias.size(); ++e) {
            weights[l].ffn.router.bias[e] -= 64.0f;
            weights[l].ffn.router.bias_vl.at(e) -= 64.0f;
        }
    };
    // The layers' files are read side by side: the files the process has open as each layer's are read, the most.
    std::atomic<uint32_t> most_open{0u};
    const uint32_t readers = source ? npf_lay_readers() : std::max(1u, std::thread::hardware_concurrency());
    host_threads(readers, run.laid, [&](size_t l) {
        made(l);
        const uint32_t open = npf_open_files();
        uint32_t seen = most_open.load();
        while (open > seen && !most_open.compare_exchange_weak(seen, open)) {
        }
    });
    cache = source && source->cache ? std::optional<NpfCacheLayer>(source->cache()) : std::nullopt;
    const auto laying = std::chrono::steady_clock::now();
    dense_lay = layers && q ? npf_dense_lay(std::min(q, uint32_t(TT_DSV41_BLOCK_CHIPS)), q) : NpfDenseLay{};
    for (uint32_t l = 0; l < layers; ++l) {
        const bool scans = weights[l].kind == NpfLayerKind::source || weights[l].kind == NpfLayerKind::scan;
        if (scans && weights[l].attn.q.size() != npf_q_unit_bytes(true)) {
            throw std::runtime_error("npf in place: layer " + std::to_string(l) +
                                     " is a source or scan layer and its q unit's banks are not a source's");
        }
    }
    const bool by_token = std::ranges::any_of(weights, &NpfChunkLayer::tokens);
    const std::vector<const char *> kept =
        by_token ? std::vector<const char *>{"embed", "engram_tables"} : std::vector<const char *>{};
    host_parallel(layers ? count : 0u, [&](size_t chip) {
        // The tables' marks first: their places are weights' in this map (npf_laid_workers), and none in a whole
        // tokens' table or in Engram's tables, which the run holds from before.
        npf_tables_mark(api, chip, kept);
        for (uint32_t l = 0; l < run.laid; ++l) {
            const NpfChunkLayer &of = lay.layer(l);
            npf_lay_layer_weights(api, chip, uint32_t(chip), l, of.ffn, of.placement, &of.attn, dense_lay,
                                  [&](uint32_t expert) { return source->image(l, expert); });
        }
        for (uint32_t l = 0, slot = 0; l < layers; ++l) {
            if (!weights[l].engram.wkv.empty()) {
                npf_lay_engram_wkv(api, chip, slot++, weights[l].engram);
            }
        }
        if (cache) {
            npf_lay_cache(api, chip, *cache);
        }
    });
    if (layers) {
        npf_bench_laid = true;
        const auto laid = std::chrono::steady_clock::now();
        std::printf("npf in place, %u layers' weights: made or read in %.1f s, %u layers at once, with %u files open "
                    "at the most as a layer's were read (0: the process's files could not be listed), laid on %u "
                    "chips in %.1f s; a chip's map ends at %.2f GB of a channel's %.2f, %.1f GB a chip spare\n",
                    run.laid, std::chrono::duration<double>(laying - loading).count(), readers, most_open.load(), count,
                    std::chrono::duration<double>(laid - laying).count(), double(npf_bench.end) * 1e-9,
                    double(0xFF000000u) * 1e-9, double(0xFF000000u - npf_bench.end) * TT_BH_DRAM_CHANNELS * 1e-9);
        npf_bench_map_print(npf_bench);
        uint32_t dense_end = 0;
        for (const std::vector<NpfDensePart> &stage : dense_lay.stage) {
            for (const NpfDensePart &part : stage) {
                dense_end = std::max(dense_end, part.at + part.bytes);
            }
        }
        std::printf("npf in place, a layer's dense banks end at %.1f MB of a channel's place of %.1f\n",
                    double(dense_end) * 1e-6, double(npf_bench.dense.span) * 1e-6);
    }
    return lay;
}

// A run in place among the runs on one lay. Not `checked`, it ends once its tiles have, the fabric stopped: no
// chip's rows are held to their proxies and nothing is reported. `launched` is called behind the start words and
// `ended` once the host has seen every chip's tiles end.
// A posted run (NpfInplaceRun's posted) is its host's from the start words on: `posts` is called behind them with
// the run's poster, and the run's tiles are waited for when it returns.
// The poster: `post` writes on every chip what the request's chunk whose first row is at `position` owns of its laps
// `first` to `first + count - 1`, its positions with the request's end `end_rows` rows into it (0: none there) and
// the upper laps the chunk's posts name in all (`upper`, NpfChunkPost's), `laid` for the first chunk of a turn begun
// from a held state the host laid (NpfChunkPost's), and for a packed chunk its requests (`parts`, NpfChunkPost's;
// none: one request's), posts those laps, and returns the chunk of
// the programs' table whose laps run it; `wait` returns once every chip's tiles have answered the last turn of the
// laps last posted, and throws when one has not within the run's chunk_ms. `begins` returns the chunk of the table
// that the next chunk posted from its lap 0 will run in, once nothing of the chunk before is still to land on the
// first home's carry there (NpfInplacePosts' begins).
struct NpfInplaceMake;
struct NpfInplacePoster {
    std::function<uint32_t(uint32_t position, uint32_t end_rows, uint32_t first, uint32_t count, uint32_t upper,
                           bool laid, const std::vector<NpfChunkPart> &parts, uint32_t source_page, bool narrow)>
        post;
    std::function<void(uint32_t, const NpfInplaceMake *)> wait;
    std::function<uint32_t()> begins;
    std::function<void(const std::vector<NpfChunkPart> &)> profile;
};
// `before`, where set, is called with the chunk of the programs' table that the run's or the request's first chunk
// runs in, once the chips are loaded and before that chunk's laps are given: what the host lays for a turn begun
// from a held state.
struct NpfInplaceMake {
    bool checked;
    std::function<void()> launched, ended;
    std::function<void(const NpfInplacePoster &)> posts = {};
    std::function<void(uint32_t place)> before = {};
    uint32_t source_page = 0u;
    bool narrow = false;
    uint32_t early_layers = 0u;
    std::function<void(uint32_t)> early = {};
    std::function<void()> prepare = {};
    uint32_t checkpoint_layers = 0u;
    std::function<void(uint32_t)> checkpoints = {};
};

// A chunk's `layers` laps as its posts name them, `each` laps a post (0: all in one) and the last what is left:
// `post` called with a post's first lap and its count, in turn.
template<typename Post> static void npf_chunk_posts(uint32_t layers, uint32_t each, Post &&post) {
    const uint32_t step = each ? each : layers;
    for (uint32_t first = 0; first < layers; first += step) {
        post(first, std::min(step, layers - first));
    }
}

// The serial maker owns these clocks for one launch, including every packed lane.
static thread_local double npf_read_sweep_ms = 0.0;
static bool npf_read_timed() {
    static const bool enabled = [] {
        const char *s = std::getenv("TT_LAB_NPF_READ_PROFILE");
        return s && std::string_view(s) == "1";
    }();
    return enabled;
}

// A posted run's posts over its chips' laps as loaded (NpfCrossLap's coords, turns and chunk): the run's chunk n
// goes in chunk n % `places` of the programs' table, `chunks` of them in all. A chunk of the table holds
// `chunk_laps` laps, and a post names some of its first `layers`: from lap 0 it begins the run's next chunk, from a
// later lap it goes on in the chunk last begun, past the laps posted of it. Its first `encoder` laps are the
// encoder's: the last home's casts of a chunk leave the next chunk's encoder's last lap's mark in the first home's
// window gate, whatever upper laps past them the chunk's posts named.
struct NpfInplacePosts {
    TtSimApi &api;
    std::span<const NpfCrossLap> laps;
    uint32_t places, chunks, chunk_laps, layers, encoder;
    std::chrono::milliseconds limit;
    // The chips of the request's first and last homes.
    uint32_t first_home, last_home, earlier_home;
    // The run's chunks begun, the lap past those posted of the last begun, the posts and their laps in all, and
    // whether the last post's laps were waited for.
    uint32_t begun = 0, next = 0, posts = 0, posted_laps = 0;
    bool waited = true;

    uint32_t pacer(size_t chip) const {
        return laps[chip].coords.back();
    }
    // The chunk of the programs' table that the run's next chunk runs in, for what its host lays there before the
    // post: the first home's carry of a turn begun from a held state. It returns once the first home's window gate
    // holds the last home's marks for that chunk's encoder's last lap (the run's preset for its first chunk, the
    // casts of the chunk before for any other), which land behind the rows those casts carry: nothing is then still
    // to land on the carry, an upper layer's too, since a chunk with upper laps leaves that mark with its last cast.
    // In a table with upper laps the lay is also layer 20's lists on every home, which that chunk's first upper lap
    // scans: it returns once every home's entries gate holds the marks of the chunk before's last entries' cast, the
    // cache layer's (the run's preset for its first chunk), behind which nothing is still to land on those lists.
    // Throws when the marks are not there within the posts' wait.
    uint32_t begins() const {
        constexpr uint32_t lanes = EthGrid::lanes;
        const uint32_t mark = npf_cast_mark(begun * chunk_laps + encoder - 1u);
        const uint32_t cast = npf_cast_mark(begun * chunk_laps + laps[first_home].first_source - 1u);
        const auto deadline = std::chrono::steady_clock::now() + limit;
        if (!waited || begun == chunks) {
            throw std::runtime_error("npf in place: the run's next chunk begins behind the wait for the post before, "
                                     "within the run's " +
                                     std::to_string(chunks) + " chunks");
        }
        for (;;) {
            uint32_t least = least_mark(first_home, npf_gate_window, last_home * lanes, lanes);
            if (earlier_home != last_home) {
                least = std::min(least, least_mark(first_home, npf_gate_window, earlier_home * lanes, lanes));
            }
            uint32_t entries = ~0u;
            for (size_t chip = 0; encoder < layers && chip < laps.size(); ++chip) {
                entries = std::min(entries, least_mark(chip, npf_gate_entries, 0u, npf_pacer_marks));
            }
            if (least >= mark && entries >= cast) {
                return begun % places;
            }
            if (std::chrono::steady_clock::now() > deadline) {
                throw std::runtime_error(
                    "npf in place: the first home's window gate holds mark " + std::to_string(least) + " of chip " +
                    std::to_string(last_home) + " and not " + std::to_string(mark) +
                    ", its next chunk's encoder's last lap's, or the homes' entries gates " + std::to_string(entries) +
                    " and not " + std::to_string(cast) + ", the chunk before's cache layer's cast's, " +
                    std::to_string(limit.count()) + " ms after the wait for the chunk before");
            }
            std::this_thread::sleep_for(std::chrono::microseconds(100));
        }
    }
    // The least mark in lines `first` to `first + count - 1` of chip `chip`'s gate `gate`. A line no chip marks holds
    // all ones: a pacer whose every line here does no longer answers the host's reads.
    uint32_t least_mark(size_t chip, uint32_t gate, uint32_t first, uint32_t count) const {
        uint32_t words[npf_pacer_marks * 16u];
        if (first + count > npf_pacer_marks) {
            throw std::runtime_error("npf in place: lines " + std::to_string(first) + " to " +
                                     std::to_string(first + count) + " are not a gate's " +
                                     std::to_string(npf_pacer_marks) + " marks");
        }
        read_tile_bytes(api, chip, pacer(chip), npf_pacer_marks_at(npf_pacer_place().marks, gate) + first * 64u, words,
                        count * 64u);
        uint32_t least = ~0u;
        for (uint32_t line = 0; line < count; ++line) {
            least = std::min(least, words[line * 16u]);
        }
        if (least == ~0u) {
            throw std::runtime_error("npf in place: chip " + std::to_string(chip) +
                                     "'s pacer no longer answers the host's reads");
        }
        return least;
    }
    // With `own` the chunk's own of the post's laps is written first (NpfCrossLap's chunk); without, it is there.
    // A packed chunk's post names its requests (`parts`, NpfChunkPost's).
    using Clock = std::chrono::steady_clock;
    Clock::time_point submit_start{};
    double post_ms = 0.0, sweep_ms = 0.0;
    uint32_t measured_posts = 0;
    bool timed = false;
    const char *route_directory = std::getenv("TT_LAB_NPF_ROUTE_CAPTURE_DIR");
    uint32_t first_captured_lap = 0u;
    uint32_t profile_position = 0u, profile_size = 0u;
    const char *wide_pack_dir = std::getenv("TT_LAB_NPF_WIDE_PACK_DIR");
    const char *narrow_dir = std::getenv("TT_LAB_NPF_NARROW_DIR");
    const char *solo_path = std::getenv("TT_LAB_NPF_NARROW_PROFILE");
    static double elapsed_ms(Clock::time_point start) {
        return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    }

    // One job per chip. Join all jobs, even on failure, before the next phase can publish a post.
    template<typename F> void post_chips(const F &fn) const {
        static const bool standing = [] {
            const char *s = std::getenv("TT_LAB_NPF_STANDING_POST");
            return s && std::string_view(s) == "1";
        }();
        if (standing) dsv41_on_standing(laps.size(), fn);
        else host_parallel(laps.size(), fn);
    }
    uint32_t post(uint32_t position, uint32_t end_rows, uint32_t first, uint32_t count, uint32_t upper, bool laid,
                  bool own, const std::vector<NpfChunkPart> &parts = {}, uint32_t source_page = 0u,
                  bool narrow = false) {
        const bool begins = first == 0u;
        if (begins) {
            first_captured_lap = posted_laps;
            profile_position = position;
            profile_size = narrow ? (end_rows ? end_rows : 4096u) : 0u;
            timed = (narrow && narrow_dir && *narrow_dir) ||
                    (!narrow && !parts.empty() && wide_pack_dir && *wide_pack_dir) ||
                    (parts.empty() ? (solo_path && profile_size) : !!std::getenv("TT_LAB_NPF_PACK_PROFILE"));
            post_ms = sweep_ms = 0.0;
            npf_read_sweep_ms = 0.0;
            measured_posts = 0;
        }
        if (timed) {
            ++measured_posts;
            submit_start = Clock::now();
        }
        if (!waited || count == 0u || first + count > encoder + upper || encoder + upper > layers ||
            (!begins && (begun == 0u || first < next))) {
            throw std::runtime_error("npf in place: a post of " + std::to_string(count) + " laps from lap " +
                                     std::to_string(first) + " is not some of a chunk's " + std::to_string(layers) +
                                     " layers' laps, the encoder's " + std::to_string(encoder) + " and the " +
                                     std::to_string(upper) +
                                     " upper ones its posts name, behind the wait for the post before, from lap 0 "
                                     "for the run's next chunk or past the " +
                                     std::to_string(next) + " laps posted of the chunk last begun");
        }
        if (begins && begun == chunks) {
            throw std::runtime_error("npf in place: the run's " + std::to_string(chunks) +
                                     " chunks are posted, and a chunk more is a run opened again");
        }
        begun += begins ? 1u : 0u;
        const NpfChunkPost of{(begun - 1u) % places, position, end_rows, first, count, upper, laid, parts, source_page};
        static const bool trace_post = std::getenv("TT_LAB_NPF_POST_TRACE") != nullptr;
        const auto start_post = trace_post ? Clock::now() : Clock::time_point{};
        if (own) {
            post_chips([&](size_t chip) {
                const auto &lap = laps[chip];
                if (narrow) lap.short_chunk(of);
                else lap.chunk(of);
            });
        }
        const auto published = trace_post ? Clock::now() : Clock::time_point{};
        ++posts;
        posted_laps += count;
        next = first + count;
        waited = false;
        // The laps as the pacers count them, there before the count of posts says so.
        const uint32_t tag = narrow ? dsv41_post::narrow : 0u;
        static const uint32_t pace = [] {
            const char *s = std::getenv("TT_LAB_NPF_PACE");
            if (!s) return 0u;
            if (*s < '0' || *s > '3' || s[1]) throw std::invalid_argument("npf pace needs 0, 1, 2 or 3");
            return uint32_t(*s - '0');
        }();
        const uint32_t named[3] = {((begun - 1u) * chunk_laps + first) | tag, count, pace};
        const uint32_t line[2] = {1u, posts};
        static_assert(TT_NPF_POST_PACE_WORD == TT_NPF_POST_LAPS_WORD + 1u);
        static_assert(TT_NPF_POST_COUNT_WORD == 1u && TT_NPF_POST_LAPS_WORD == TT_NPF_POST_FIRST_WORD + 1u);
        post_chips([&](size_t chip) {
            const uint32_t start = npf_pacer_place().start;
            write_tile_bytes(api, chip, pacer(chip), start + 4u * TT_NPF_POST_FIRST_WORD, named, sizeof(named));
            write_tile_bytes(api, chip, pacer(chip), start, line, sizeof(line));
        });
        if (timed) post_ms += elapsed_ms(submit_start);
        if (trace_post) {
            const auto notified = Clock::now();
            using Ms = std::chrono::duration<double, std::milli>;
            std::printf("npf post: chunk %.3f ms notify %.3f ms\n",
                        Ms(published - start_post).count(), Ms(notified - published).count());
        }
        return of.place;
    }
    // The least turn chip `chip`'s tiles have answered, once it is `turn`; throws past `deadline`, and for a pacer
    // that reads all ones, which ends every read of the run (npf_reads_lost).
    void wait_chip(size_t chip, uint32_t turn, std::chrono::steady_clock::time_point deadline) const {
        // Each chip's pacer already checked all of its tiles. A previous
        // lap cannot satisfy this wait even after a seek in the table.
        static_assert(TT_NPF_PACER_COMPLETED_WORD < TT_NPF_PLAN_GAVE_UP_WORD);
        constexpr uint32_t word = npf_pacer_place().cycles + 4u * TT_NPF_PACER_COMPLETED_WORD;
        static_assert(word >= npf_pacer_place().done && word + 4u <= npf_pacer_place().stores);
        const char *option = std::getenv("TT_LAB_NPF_PACER_WAIT");
        const bool compact = option && std::string_view(option) == "1";
        const auto completed = [&] {
            if (!compact) return npf_programs_answered(api, chip, laps[chip].coords);
            uint32_t value;
            read_tile_bytes(api, chip, pacer(chip), word, &value, sizeof(value));
            if (value != ~0u && value > posted_laps * laps[chip].turns) {
                throw std::runtime_error("npf in place: pacer answered an unposted turn");
            }
            return value;
        };
        uint32_t answered = completed();
        while (answered < turn) {
            if (std::chrono::steady_clock::now() > deadline) {
                throw std::runtime_error("npf in place: chip " + std::to_string(chip) + "'s tiles have answered turn " +
                                         std::to_string(answered) + " and not post " + std::to_string(posts - 1u) +
                                         "'s last, " + std::to_string(turn) + ", " + std::to_string(limit.count()) +
                                         " ms after its post");
            }
            std::this_thread::sleep_for(std::chrono::microseconds(100));
            answered = completed();
        }
        if (answered == ~0u) {
            throw std::runtime_error("npf in place: chip " + std::to_string(chip) +
                                     "'s pacer no longer answers the host's reads");
        }
    }
    // Export an observation after a single request or packed chunk becomes ready. The directory can be
    // created when a replay starts. Empty/idle ring layers have no census, and a discontinuous post is skipped.
    void capture_routes() const {
        if (!route_directory || !*route_directory || posted_laps - first_captured_lap != next ||
            !next || next > npf_pacer_kept_laps) return;
        struct stat directory{};
        if (::stat(route_directory, &directory) != 0) {
            if (errno == ENOENT) return;
            throw std::runtime_error("npf census: could not inspect capture directory");
        }
        if (!S_ISDIR(directory.st_mode)) throw std::runtime_error("npf census: capture path is not a directory");
        const uint32_t experts = std::min(next, npf_inplace_expert_layers);
        const std::string dir(route_directory);
        // mkstemp gives each observation its own name through process restarts and bench table rollovers.
        std::string pending = dir + "/capture-XXXXXX";
        const int fd = ::mkstemp(pending.data());
        if (fd < 0) throw std::runtime_error("npf census: could not create observation");
        FILE *file = ::fdopen(fd, "w");
        if (!file) {
            ::close(fd);
            ::unlink(pending.c_str());
            throw std::runtime_error("npf census: could not open observation");
        }
        try {
            std::fprintf(file, "chip,layer,expert,rows\n");
            std::vector<uint32_t> words(npf_pacer_kept_laps * TT_NPF_CENSUS_WORDS);
            for (size_t chip = 0; chip < laps.size(); ++chip) {
                read_tile_bytes(api, chip, pacer(chip), npf_pacer_place().census, words.data(), words.size() * 4u);
                for (uint32_t layer = 0; layer < experts; ++layer) {
                    const uint32_t slot = (first_captured_lap + layer) % npf_pacer_kept_laps;
                    for (uint32_t word : std::span(words).subspan(slot * TT_NPF_CENSUS_WORDS, TT_NPF_CENSUS_WORDS)) {
                        if (word) std::fprintf(file, "%zu,%u,%u,%u\n", chip, layer, word >> 16u, word & 65535u);
                    }
                }
            }
            if (std::ferror(file)) throw std::runtime_error("npf census: could not write observation");
            const int error = std::fclose(file);
            file = nullptr;
            if (error || ::rename(pending.c_str(), (pending + ".routes").c_str()) != 0)
                throw std::runtime_error("npf census: could not publish observation");
        } catch (...) {
            if (file) std::fclose(file);
            ::unlink(pending.c_str());
            throw;
        }
    }
    // Read existing counters only after the device-ready timestamp of the matched packed launch.
    void profile(const std::vector<NpfChunkPart> &parts, uint32_t rows, double mhz) const {
        capture_routes();
        const char *path = std::getenv("TT_LAB_NPF_PACK_PROFILE");
        std::string sample;
        // In the dual program rows still names the wide table. A full narrow
        // lane has end_rows == 0, so recover its length from 128 rows per home.
        // A zero profile_size denotes the wide program. Keep wide solo posts out.
        const char *dir = profile_size ? narrow_dir : (parts.empty() ? nullptr : wide_pack_dir);
        if (dir && *dir && layers == 40u &&
            posted_laps - first_captured_lap == layers && measured_posts == 1u) {
            struct stat directory{};
            if (::stat(dir, &directory) != 0) {
                if (errno == ENOENT) return;
                throw std::runtime_error("npf profile: cannot inspect narrow directory");
            }
            if (!S_ISDIR(directory.st_mode)) throw std::runtime_error("npf profile: expected a directory");
            sample = std::string(dir) + "/" + std::to_string(first_captured_lap);
            const auto lane = [&](uint32_t position, uint32_t count) {
                sample += "." + std::to_string(position) + "-" + std::to_string(count);
            };
            if (parts.empty()) lane(profile_position, profile_size);
            for (const auto &part : parts)
                lane(part.position, npf_chunk_part_end(part, profile_size ? 128u : rows) - part.position);
            sample += ".csv";
            path = sample.c_str();
        } else if (parts.empty() && solo_path && profile_size && profile_position &&
            layers == 40u && posted_laps - first_captured_lap == layers) {
            sample = std::string(solo_path) + "." + std::to_string(profile_position) + "." +
                     std::to_string(profile_size) + ".csv";
            path = sample.c_str();
        } else if (!path || parts.size() != 4u || layers != 40u || posted_laps < layers ||
            !std::ranges::all_of(parts, [&](const auto &part) {
                return part.position == 94976u && npf_chunk_part_end(part, rows) - part.position == 2048u;
            })) return;
        FILE *file = std::fopen(path, "wx");
        if (file == nullptr) {
            if (errno == EEXIST) return;
            throw std::runtime_error("npf pack profile: cannot open output");
        }
        try {
            std::printf("npf pack profile: %u posts, posting %.3f ms, completion sweep after chip 0 %.3f ms\n",
                        measured_posts, post_ms, sweep_ms);
            std::fprintf(file, "chip,layer,turn,began,ended,units,chains,rounds,mhz\n");
            for (size_t chip = 0; chip < laps.size(); ++chip) {
                const uint32_t turns = laps[chip].turns;
                std::vector<uint32_t> stamps(npf_pacer_kept_laps * turns * 4u);
                read_tile_bytes(api, chip, pacer(chip), npf_pacer_place().laps, stamps.data(),
                                stamps.size() * sizeof(uint32_t));
                for (uint32_t l = 0; l < layers; ++l) {
                    const uint32_t slot = (posted_laps - layers + l) % npf_pacer_kept_laps;
                    for (uint32_t t = 0; t < turns; ++t) {
                        const uint32_t *stamp = stamps.data() + (slot * turns + t) * 4u;
                        std::fprintf(file, "%zu,%u,%u,%u,%u,%u,%u,%u,%.4f\n", chip, l, t, stamp[0], stamp[1],
                                     stamp[2], stamp[3] & 65535u, stamp[3] >> 16u, mhz);
                    }
                }
            }
        } catch (...) {
            std::fclose(file);
            throw;
        }
        if (std::fclose(file) != 0) throw std::runtime_error("npf pack profile: could not finish output");
    }
    void wait(uint32_t place = 0u, const NpfInplaceMake *packed = nullptr) {
        const uint32_t early_layers = packed ? packed->early_layers : 0u;
        const auto deadline = std::chrono::steady_clock::now() + limit;
        if (packed && packed->prepare) packed->prepare();
        // Only one complete post. Require the written layer count on every
        // chip before reading any of the immutable layer outputs. The final
        // sweep still checks all chips against the original deadline.
        std::chrono::steady_clock::time_point before{}, after{};
        const char *compact = std::getenv("TT_LAB_NPF_PACER_WAIT");
        if (packed && packed->early && early_layers && early_layers < next && next == posted_laps - first_captured_lap &&
            compact && std::string_view(compact) == "1") {
            // A checkpoint contains only the encoder's rings. Wait for
            // that prefix on every chip before copying any lane.
            if (packed && packed->checkpoints && packed->checkpoint_layers &&
                packed->checkpoint_layers < early_layers) {
                const uint32_t through = first_captured_lap + packed->checkpoint_layers;
                for (size_t chip = 0; chip < laps.size(); ++chip) {
                    wait_chip(chip, through * laps[chip].turns, deadline);
                }
                const auto start = Clock::now();
                packed->checkpoints(place);
                if (std::getenv("TT_LAB_NPF_OVERLAP_PROFILE")) {
                    std::printf("overlap checkpoints layers=%u start_ms=%.2f read_ms=%.2f\n",
                                packed->checkpoint_layers,
                                std::chrono::duration<double, std::milli>(start - (deadline - limit)).count(),
                                std::chrono::duration<double, std::milli>(Clock::now() - start).count());
                }
            }
            const uint32_t ready = first_captured_lap + early_layers;
            for (size_t chip = 0; chip < laps.size(); ++chip) {
                wait_chip(chip, ready * laps[chip].turns, deadline);
            }
            before = std::chrono::steady_clock::now();
            packed->early(place);
            after = std::chrono::steady_clock::now();
        }
        for (size_t chip = 0; chip < laps.size(); ++chip) {
            wait_chip(chip, posted_laps * laps[chip].turns, deadline);
            if ((timed || npf_read_timed()) && chip == 0u) submit_start = Clock::now();
        }
        if (timed) sweep_ms += elapsed_ms(submit_start);
        if (npf_read_timed()) npf_read_sweep_ms += elapsed_ms(submit_start);
        waited = true;
        if (after != std::chrono::steady_clock::time_point{} && std::getenv("TT_LAB_NPF_OVERLAP_PROFILE")) {
            const auto us = [](auto span) { return std::chrono::duration<double, std::micro>(span).count(); };
            std::printf("overlap layers=%u start_us=%.1f read_us=%.1f left_us=%.1f\n", early_layers,
                        us(before - (deadline - limit)), us(after - before), us(std::chrono::steady_clock::now() - after));
        }
    }
    // The run's posts in a line, behind their waits: with the pacers' seeks as each counts them
    // (TT_NPF_PACER_SEEKS_WORD), their cycles at `mhz`, and what the chips' programs take of their place.
    void say(double mhz) const {
        uint32_t seeks = 0, longest = 0;
        for (size_t chip = 0; chip < laps.size(); ++chip) {
            uint32_t words[2];
            read_tile_bytes(api, chip, pacer(chip), npf_pacer_place().cycles + 4u * TT_NPF_PACER_SEEKS_WORD, words,
                            sizeof(words));
            seeks = std::max(seeks, words[0]);
            longest = std::max(longest, words[1]);
        }
        std::printf("npf in place, the run's posts: %u of %u laps in all, %u chunks begun in a programs' table of %u "
                    "chunks of %u laps, of which a post names some of the first %u; a pacer's seeks %u at the most, "
                    "the longest %.0f us; a chip's programs %.1f MB of a channel at the most, of their place's %.1f\n",
                    posts, posted_laps, begun, places, chunk_laps, layers, seeks, double(longest) / mhz,
                    double(std::ranges::max_element(laps, {}, &NpfCrossLap::programs)->programs) * 1e-6,
                    double(npf_bench.programs.span) * 1e-6);
    }
    // The run's end where no post is waited for: every pacer's stop word (TT_NPF_POST_STOP_WORD).
    void stop() const {
        const uint32_t one = 1u;
        for (size_t chip = 0; chip < laps.size(); ++chip) {
            write_tile_bytes(api, chip, pacer(chip), npf_pacer_place().start + 4u * TT_NPF_POST_STOP_WORD, &one,
                             sizeof(one));
        }
    }
};

// The pairs lists the pacers read again for a mark that came before them (npf_fw.cpp's expert turn), across runs:
// since the process began and since the last take (the server's line a minute), with the longest wait in cycles.
struct NpfLateLists {
    uint64_t total = 0, since = 0;
    uint32_t longest = 0;
    void add(uint32_t lists, uint32_t waited) {
        total += lists;
        since += lists;
        longest = std::max(longest, waited);
    }
};
NpfLateLists &npf_late_lists() {
    static NpfLateLists late;
    return late;
}

// The run `run` on the lay `lay` of its chunk's layers (npf_inplace_lay), from its fabric's start to its stop,
// and checked, its report: a lay's runs differ in their laps, their request's end and its ids, which `source`
// gives. `laid_report` takes each chip's read-back of what its own bench laid, for a run that reads the stores back.
static void npf_inplace_run(TtSimApi &api, const EthPorts &ports, const EthGrid &grid, double mhz,
                            const NpfInplaceRun &run, const NpfChunkSource *source, const NpfInplaceLaid &lay,
                            const NpfInplaceMake &make, NpfLaidReport &laid_report) {
    const uint32_t count = run.chips, homes = run.homes ? run.homes : run.chips, rows = run.rows, passes = run.passes;
    const uint32_t sites = run.sites, mixers = run.mixers, q = run.q, core = run.core, casts = run.casts;
    const uint32_t unit_parts = run.unit_parts, expert_parts = run.expert_parts, layers = run.layers;
    const bool request = run.request;
    const size_t chips = ports.size();
    npf_inplace_require(chips, run, source);
    if (!make.checked && (run.spread || run.cast_copies || run.check_slots || run.check_laid || homes != count)) {
        throw std::runtime_error("npf in place: a run not checked is one of every chip a home with no copies cast "
                                 "and nothing read back");
    }
    if (run.posted != bool(make.posts) || (!run.posted && (run.request_chunks || run.check_posted)) ||
        (run.posted && (make.checked != run.check_posted || !layers || (run.end && !make.checked) || !run.chunk_ms ||
                        !run.request_chunks))) {
        throw std::runtime_error("npf in place: a posted run is its host's posts', checked only as the bench's "
                                 "(check_posted), a chunk's laps its layers, each chunk's end its post's, its "
                                 "requests' most chunks and its laps' wait named (request_chunks, chunk_ms)");
    }
    // A packed chunk is the run's one chunk on the release's weights, every chip a home, from position 0 through the
    // encoder's laps, not posted and not checked (NpfLayerEnds' packed). With upper laps it is every request's last,
    // its laps the bench's named posts' (upper_run of them past the encoder's), which the benches wrote at load.
    const std::vector<NpfChunkPart> packed = run.pack.empty() ? std::vector<NpfChunkPart>() : npf_inplace_packed(run);
    const bool laid_part = std::ranges::any_of(run.pack, [](const NpfInplacePack &pack) { return pack.start != 0u; });
    if (!packed.empty() && (!request || !source || passes != layers || run.posted || run.start || run.end ||
                            run.post_laps || run.count_from || run.rounds != 1u || homes != count || make.checked ||
                            bool(make.before) != laid_part)) {
        throw std::runtime_error("npf in place: a packed chunk is a request run's one chunk on the release's weights, "
                                 "every chip a home, not posted, of no start, end or posts of its own but its upper "
                                 "laps', once round and not checked, its turns' held states laid before its start");
    }
    const bool named = run.post_laps != 0u || run.upper_laps != 0u, by_posts = run.posted || named;
    if (run.post_laps > layers || (run.idle_laps && !run.posted) ||
        (named && (!run.chunk_ms || run.spread || homes != count || (!run.posted && run.rounds != 1u)))) {
        throw std::runtime_error("npf in place: posts of some of a chunk's laps (post_laps, upper_laps) are of its "
                                 "layers or fewer, their wait named (chunk_ms), in a run of every chip a home "
                                 "without the spread, a posted one or the bench's once round; a table chunk's idle "
                                 "laps (idle_laps) are a posted run's");
    }
    if (run.upper_laps >= std::max(layers, 1u) || run.upper_run > run.upper_laps || (run.upper_laps && run.idle_laps)) {
        throw std::runtime_error("npf in place: a chunk's upper laps (upper_laps) are the last of its layers', fewer "
                                 "than them, with no idle lap, and a request's last chunk runs " +
                                 std::to_string(run.upper_laps) + " of them at the most (upper_run)");
    }
    // A chunk's laps that every chunk's posts name, and the last lap the run's posts name.
    const uint32_t encoder = layers - run.upper_laps, last_lap = passes - 1u - (run.upper_laps - run.upper_run);
    // A layer whose experts have no place leaves its ring alone: its lap is its q unit's turns and the window's
    // cast, with no expert stage.
    const auto ring_layer = [](uint32_t layer) { return layer >= npf_inplace_expert_layers; };
    const bool ring_last = layers && ring_layer(last_lap % layers);
    const std::vector<NpfChunkLayer> &weights = lay.weights;
    const std::optional<NpfCacheLayer> &cache = lay.cache;
    const auto laid_at = std::chrono::steady_clock::now();
    const std::vector<uint32_t> home_chips = npf_inplace_home_chips(grid, count, homes);
    uint32_t home_mask = 0;
    for (const uint32_t chip : home_chips) {
        home_mask |= 1u << chip;
    }
    // A home's pairs for a chip are a list of every pair of its rows at the most, in its place of a pairs store and
    // read back as a combine's casts; its first part is a piece's pairs, or the run's fewer.
    const uint32_t pairs_cut = run.pairs_cut ? run.pairs_cut : TT_NPF_PAIRS_MAX;
    if (rows > npf_cast_plan_rows ||
        TT_EP32_CHIPS / TT_BH_DRAM_CHANNELS * npf_pairs_slot_bytes(rows) > npf_bench.pairs.span ||
        npf_combine_list_entries(rows) > TT_NPF_CAST_LIST_ENTRIES || pairs_cut > TT_NPF_PAIRS_MAX ||
        pairs_cut > npf_pairs_most(rows)) {
        throw std::runtime_error("npf in place: a home's " + std::to_string(rows) +
                                 " rows' pairs pass a list's place or a combine's list, or --pairs-cut " +
                                 std::to_string(pairs_cut) + " a piece's " + std::to_string(TT_NPF_PAIRS_MAX) +
                                 " pairs or the rows'");
    }
    const bool dual = run.posted && npf_dual_program();
    if (dual && (count != TT_EP32_CHIPS || homes != count || !request || run.check_posted || !layers ||
                 passes != 2u * layers || rows != 256u || mixers != 2u || run.spread || run.cast_copies ||
                 run.upper_laps + npf_pipe_max_layers != layers || npf_short_program()))
        throw std::runtime_error("npf dual: requires the two-slot wide serving layout");
    npf_home_rows = rows;
    npf_pairs_cut = pairs_cut;
    std::vector<std::vector<TensixWorker>> tiles(chips);
    std::vector<std::vector<bool>> taken(chips);
    for (size_t chip = 0; chip < chips; ++chip) {
        tiles[chip] = chip_workers(api, chip);
        taken[chip].resize(tiles[chip].size());
    }
    const NpfFabric fabric = npf_fabric(api, ports, grid, tiles, taken);
    npf_fabric_pumps_start(api, ports, fabric, mhz, std::chrono::steady_clock::now() + std::chrono::milliseconds(100));
    for (size_t chip = count; chip < chips; ++chip) {
        npf_fabric_hubs(api, fabric, chip, 0u, mhz);
    }
    std::vector<NpfCross> cross(count);
    std::vector<NpfCrossLap> laps(count);
    for (uint32_t i = 0; i < count; ++i) {
        cross[i].lap = &laps[i];
        cross[i].chip = i;
        cross[i].chips = count;
        cross[i].homes = home_mask;
        cross[i].casts = casts;
        cross[i].pumps = npf_fabric_pumps(fabric, i);
        for (const EthEnd &end : fabric.chip_ends[i]) {
            cross[i].held.push_back(fabric.hubs[eth_end_index(end)].coord);
        }
        cross[i].hubs = [&api, &fabric, i, mhz](uint32_t pacer) { npf_fabric_hubs(api, fabric, i, pacer, mhz); };
    }
    // A request's home's laps: its rows of each chunk, a named ring so that a lap starts where no pass of the
    // home's ended.
    std::vector<NpfSchedule> schedules(count);
    for (uint32_t h = 0; request && h < homes; ++h) {
        NpfCross &home = cross[home_chips[h]];
        home.request = homes;
        home.place = h;
        home.before = home_chips[(h + homes - 1u) % homes];
        home.after = home_chips[(h + 1u) % homes];
        home.order = home_chips;
        for (uint32_t lap = 0; lap < passes; ++lap) {
            const uint32_t chunk = layers ? lap / layers : lap;
            schedules[home_chips[h]].push_back({{0u, rows, (chunk * homes + h) * rows, 0u, 1u}});
        }
    }
    // The copies the device casts under the laps (NpfChunkLayer's cast): every copy tile's list cleared, the slots
    // that take a copy filled, so that what they hold after the run is the cast's, and the lists there whole
    // before the start.
    // With `spread` the lists start empty and each layer's two table sets its placement's (npf_spread_host).
    const uint32_t copy_tiles = mixers + 1u, copy_slots = TT_DSV41_CHIP_EXPERTS + run.copy_slots;
    const uint32_t copy_budget = run.cast_copies ? run.cast_copies : run.spread;
    std::vector<NpfCopyCast> copy_casts;
    std::vector<std::vector<std::vector<TtNpfCastEntry>>> copy_lists(
        count, std::vector<std::vector<TtNpfCastEntry>>(copy_tiles));
    std::string spread_report;
    if (copy_budget) {
        for (uint32_t l = 0; l < layers; ++l) {
            for (const NpfCopyCast &cast :
                 npf_copy_casts(l, weights[l].placement, weights[l].placement, weights[l].cast, copy_slots)) {
                npf_copy_entries(copy_lists[cast.holder], cross[cast.holder], cast);
                copy_casts.push_back(cast);
            }
        }
        const std::vector<uint8_t> fill(size_t(npf_copy_part_lines()) * 64u, uint8_t(0xA5u));
        host_parallel(count, [&](size_t chip) {
            for (uint32_t l = 0; l < layers; ++l) {
                for (uint32_t n = uint32_t(weights[l].placement.held[chip].size()) * TT_BH_DRAM_CHANNELS;
                     n < copy_slots * TT_BH_DRAM_CHANNELS; ++n) {
                    write_tile_bytes(api, chip, dram_endpoint(n % TT_BH_DRAM_CHANNELS, 1u).coord,
                                     npf_copy_slot_addr(l, n / TT_BH_DRAM_CHANNELS), fill.data(), fill.size());
                }
                const TtNpfExpertChips table = npf_expert_chips(weights[l].placement, uint32_t(chip));
                for (uint32_t set = 0; run.spread && set < 2u; ++set) {
                    write_tile_bytes(api, chip, dram_endpoint(npf_table_set_channel, 1u).coord,
                                     npf_table_set_addr(l, set), &table, sizeof(table));
                }
            }
            for (uint32_t k = 0; k < copy_tiles; ++k) {
                npf_copy_list_clear(api, chip, k);
                npf_copy_list_write(api, chip, k, copy_lists[chip][k], 0u);
            }
        });
    }
    std::vector<std::function<void()>> starts;
    std::vector<double> lap_us;
    std::chrono::steady_clock::time_point started;
    // The posts of a run whose pacers wait for them, behind the start words: a posted run's are its makes', and
    // the bench's own are every chunk of its run, which its benches have written whole, `post_laps` laps a post.
    const auto run_posts = [&] {
        NpfInplacePosts posts{api,
                              laps,
                              passes / layers,
                              passes / layers * run.rounds,
                              layers + run.idle_laps,
                              layers,
                              encoder,
                              std::chrono::milliseconds(run.chunk_ms),
                              home_chips.front(),
                              home_chips.back(),
                              (dual || rows == 128u) ? home_chips.at(homes - 2u) : home_chips.back()};
        // A served run's posts say the busiest pump's count once a minute, as they come.
        auto said = std::chrono::steady_clock::now();
        if (run.posted) {
            make.posts({[&](uint32_t position, uint32_t end_rows, uint32_t first, uint32_t many, uint32_t upper,
                            bool laid, const std::vector<NpfChunkPart> &parts, uint32_t source_page, bool narrow) {
                            if (std::chrono::steady_clock::now() - said >= std::chrono::minutes(1)) {
                                said = std::chrono::steady_clock::now();
                                npf_fabric_say_busiest(api, fabric);
                            }
                            return posts.post(position, end_rows, first, many, upper, laid, true, parts, source_page, narrow);
                        },
                        [&](uint32_t place, const NpfInplaceMake *whole) {
                            posts.wait(place, whole);
                        }, [&] { return posts.begins(); },
                        [&](const auto &parts) { posts.profile(parts, rows, mhz); }});
        }
        for (uint32_t chunk = 0; !run.posted && chunk < passes / layers; ++chunk) {
            const uint32_t upper = chunk + 1u == passes / layers ? run.upper_run : 0u;
            npf_chunk_posts(encoder + upper, run.post_laps, [&](uint32_t first, uint32_t many) {
                posts.post(run.start + chunk * homes * rows, 0u, first, many, upper, false, false);
                posts.wait();
            });
        }
        posts.say(mhz);
        // A pacer left waiting for a post is given its stop: a posted run's, and one with laps no post named, a
        // chunk before the last's upper laps among them.
        const uint32_t named_laps =
            layers ? npf_run_laps(passes / layers, layers, run.upper_laps, run.upper_run) : passes;
        if (run.posted || named_laps != passes) {
            posts.stop();
        }
    };
    const std::function<void(uint32_t)> layer = [&](uint32_t i) {
        // When the host begins chip i's writes and loads, on its wall clock: what the chips' telemetry beside the
        // run is set against.
        std::printf("npf in place, chip %u's writes and loads begin at %.3f s of the epoch\n", i,
                    std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count());
        NpfLayerEnds ends;
        ends.inplace = true;
        ends.unit_parts = unit_parts;
        ends.round_chains = run.at_once;
        ends.copy_budget = copy_budget;
        ends.copy_budget_later = run.cast_copies ? run.cast_copies : run.spread_later;
        ends.copy_request_laps = run.spread ? run.spread_request * layers : passes;
        ends.table_sets = run.spread != 0u;
        ends.odd_banks_noc1 = run.odd_noc1;
        ends.rounds = run.rounds;
        ends.chunks_posted = run.posted;
        ends.pull = run.pull;
        ends.chunk_laps = by_posts ? layers + run.idle_laps : 0u;
        ends.upper_laps = run.upper_laps;
        ends.upper_run = run.upper_run;
        ends.request_chunks = run.request_chunks;
        ends.layers = layers;
        if (layers) {
            ends.layer_weights = [&weights](uint32_t l) -> const NpfChunkLayer & { return weights.at(l); };
            ends.laid = true;
        }
        ends.cache = cache ? &*cache : nullptr;
        ends.end = run.end;
        ends.start = run.start;
        ends.count_from = run.count_from;
        ends.packed = packed;
        ends.tables = source ? source->tables : nullptr;
        if (source) {
            ends.engram_ids = source->ids;
        }
        ends.laid_report = run.check_laid ? &laid_report : nullptr;
        ends.checked = make.checked;
        ends.cross = &cross[i];
        ends.starts = &starts;
        ends.schedule = cross[i].request ? &schedules[i] : nullptr;
        if (i + 1u < count) {
            ends.after = [&layer, i] { layer(i + 1u); };
        }
        // Every chip started: the pacers' start words, so that the chips' laps begin together; with the spread
        // the host's part of the run, which starts them.
        if (i + 1u == count && run.spread) {
            ends.started = [&] {
                spread_report =
                    npf_spread_host(api, fabric, cross, laps, weights, passes, run.spread_request, copy_slots,
                                    run.spread_copies, run.spread_in_all, run.spread_adverse, copy_lists, copy_casts);
            };
        }
        if (i + 1u == count && !run.spread) {
            ends.started = [&] {
                const uint32_t one = 1u;
                if (make.before && !run.posted) {
                    make.before(0u);
                }
                for (uint32_t c = 0; c < count; ++c) {
                    write_tile_bytes(api, c, laps[c].coords.back(), npf_pacer_place().start, &one, sizeof(one));
                }
                started = std::chrono::steady_clock::now();
                make.launched();
                if (by_posts) {
                    run_posts();
                }
            };
        }
        if (!(home_mask >> i & 1u)) {
            npf_expert_chip(api, i, cross[i], rows, passes, expert_parts, ends);
            return;
        }
        ends.dual = dual;
        const auto wide = [&] {
            npf_home_rows = rows;
            npf_pairs_cut = pairs_cut;
            return npf_layer_bench(api, i, rows, passes, sites, mixers, {q, core, 2u, 2u}, 2u, true,
                                   request ? 1u : 2u, false, 0u, ends);
        };
        if (!dual) {
            lap_us.push_back(wide());
            return;
        }
        NpfLayerEnds half = ends;
        half.load_wide = wide;
        half.request_chunks *= 2u;
        NpfSchedule local;
        for (uint32_t lap = 0; lap < passes; ++lap)
            local.push_back({{0u, 128u, (lap / layers * homes + cross[i].place) * 128u, 0u, 1u}});
        half.schedule = &local;
        npf_home_rows = 128u;
        npf_pairs_cut = std::min(uint32_t(TT_NPF_PAIRS_MAX), npf_pairs_most(128u));
        lap_us.push_back(npf_layer_bench(api, i, 128u, passes, sites, 1u, {q, core, 2u, 2u}, 2u, true,
                                         1u, false, 0u, half));
    };
    // A run that stopped is reported with every chip's turns as its pacer holds them, the tiles of the chip
    // furthest behind, and the ends whose pieces are not through. A chip whose pacer no longer answers ends every
    // read of the run: no chip is read after it and the fabric is left as it is, for the reset that follows any
    // run that stops.
    const auto loads = std::chrono::steady_clock::now();
    try {
        layer(0u);
    } catch (const std::runtime_error &e) {
        // Not a run that was never laid whole, nor one a chip of which reads all ones.
        const bool laid = std::ranges::none_of(laps, [](const NpfCrossLap &lap) { return lap.coords.empty(); });
        if (npf_reads_lost(e) || !laid) {
            throw;
        }
        std::string text = e.what();
        for (uint32_t i = 0; i < count; ++i) {
            if (!tile_answers(api, i, laps[i].coords.back())) {
                throw std::runtime_error(text + "\n  chip " + std::to_string(i) +
                                         "'s pacer no longer answers the host's reads");
            }
            text += "\n  chip " + std::to_string(i) + ": " + npf_programs_state(api, i, laps[i].coords, true);
        }
        std::vector<uint32_t> answered(count);
        for (uint32_t i = 0; i < count; ++i) {
            answered[i] = npf_programs_answered(api, i, laps[i].coords);
        }
        const uint32_t behind = uint32_t(std::ranges::min_element(answered) - answered.begin());
        text += "\n  chip " + std::to_string(behind) +
                ", the furthest behind: " + npf_programs_state(api, behind, laps[behind].coords);
        text += npf_failed_tiles(api, laps, fabric);
        try {
            text += npf_fabric_counts(api, ports, fabric);
        } catch (const std::runtime_error &unread) {
            text += std::string("\nnpf fabric counts not read: ") + unread.what();
        }
        try {
            npf_fabric_stop(api, fabric);
        } catch (const std::runtime_error &stopped) {
            text += std::string("\n") + stopped.what();
        }
        throw std::runtime_error(text);
    }
    const auto checked = std::chrono::steady_clock::now();
    make.ended();
    // The pairs lists each pacer read again for a mark that came before them (npf_fw.cpp's expert turn), by chip:
    // told only when there are some, and counted for the server's line a minute (npf_late_lists).
    std::string late;
    for (uint32_t i = 0; i < count && !laps[i].coords.empty(); ++i) {
        std::array<uint32_t, 16> cycles;
        read_tile_bytes(api, i, laps[i].coords.back(), npf_pacer_place().cycles, cycles.data(), sizeof(cycles));
        if (cycles[7] != 0u) {
            late += " chip " + std::to_string(i) + " " + std::to_string(cycles[7]) + " (the longest wait " +
                    std::to_string(cycles[8]) + " cycles)";
            npf_late_lists().add(cycles[7], cycles[8]);
        }
    }
    if (!late.empty()) {
        std::printf("npf in place: pairs lists read again for a mark that came first:%s\n", late.c_str());
    }
    const NpfFabricStopped stopped = npf_fabric_stop(api, fabric);
    // The host's seconds by stage. The chip waited on first is the last loaded: its seconds are the laps' and its
    // tiles' ends as the host saw them, and every other chip's wait falls behind that chip's checks.
    if (!run.spread) {
        const auto seconds = [](auto from, auto to) { return std::chrono::duration<double>(to - from).count(); };
        std::printf("npf in place, the host's seconds: the fabric and its pumps %.2f, every chip's writes, tile loads "
                    "and starts %.2f to the start words, the first chip waited on seen ended %.2f after them, every "
                    "chip seen ended%s %.2f after them, the fabric's stop %.2f\n",
                    seconds(laid_at, loads), seconds(loads, started),
                    seconds(started, std::ranges::min_element(laps, {}, &NpfCrossLap::ended)->ended),
                    make.checked ? " and checked" : "", seconds(started, checked),
                    seconds(checked, std::chrono::steady_clock::now()));
    }
    if (!make.checked) {
        return;
    }
    std::vector<NpfCrossLap> of_homes, of_experts;
    for (uint32_t i = 0; i < count; ++i) {
        (home_mask >> i & 1u ? of_homes : of_experts).push_back(laps[i]);
    }
    const std::string experts = of_experts.empty() ? std::string()
                                                   : "; the " + std::to_string(of_experts.size()) +
                                                         " expert chips' turns:" + npf_cross_turns(of_experts);
    // A chunk's layers in turn: the run's laps together from the first home's start word to its pacer's last
    // answer, and a chunk's share of them.
    char chunks[320] = "";
    if (layers && run.rounds == 1u) {
        const double run_us = std::ranges::max_element(of_homes, {}, &NpfCrossLap::run_us)->run_us;
        std::snprintf(chunks, sizeof(chunks),
                      "; a chunk %u layers in turn, each its own weights, a chip's chains at once %u at the most "
                      "(0: not held), the run's %u chunks %.0f us from the first home's start, %.0f us a chunk and "
                      "%.0f us a layer",
                      layers, run.at_once, passes / layers, run_us, run_us * layers / passes, run_us / passes);
    }
    // A run that goes round is past a pacer's count of cycles: the host's seconds, with the chips' starts in them.
    if (run.rounds != 1u) {
        const double seconds = std::ranges::max_element(of_homes, {}, &NpfCrossLap::seconds)->seconds;
        std::snprintf(chunks, sizeof(chunks),
                      "; a chunk %u layers in turn, each its own weights, the run %u rounds of %u chunks, %u laps: "
                      "the host saw %.2f s from the first chip's start to the last result",
                      layers, run.rounds, passes / layers, passes * run.rounds, seconds);
    }
    // The last lap's units a home: the fewest, the mean and the most, with the home that had them.
    const auto [fewest, most] = std::ranges::minmax_element(of_homes, {}, &NpfCrossLap::units);
    uint32_t units = 0;
    for (const NpfCrossLap &lap : of_homes) {
        units += lap.units;
    }
    // What the pacers' plans really ran, a chip: the most chains of a lap's first round, those it streamed at once.
    std::string at_once;
    for (const NpfCrossLap &lap : of_homes) {
        at_once += " " + std::to_string(lap.most_at_once);
    }
    const auto by = [&](uint32_t NpfCrossLap::*of) { return (*std::ranges::max_element(of_homes, {}, of)).*of; };
    char skew[320];
    std::snprintf(skew, sizeof(skew),
                  "; the last lap's units a home %u to %u (home %zu in the chips' order, %u chains), "
                  "%.1f the mean; by the pacers' plans over the laps, a lap's most rounds %u and chains %u on a "
                  "home, and a home's most chains at once, in the chips' order:",
                  fewest->units, most->units, size_t(most - of_homes.begin()), most->chains,
                  double(units) / double(of_homes.size()), by(&NpfCrossLap::most_rounds),
                  by(&NpfCrossLap::most_chains));
    at_once = skew + at_once;
    std::printf("npf in place, a reuse layer on %u chips at once, %u of them homes of %u rows%s, %u laps, %u cast "
                "tiles a chip: the last lap %.0f us on the slowest home, %.0f on the fastest, %.0f rows/s%s%s; its "
                "turns, each on its slowest home, with the longest wait at its gate before it:%s%s; every home's "
                "probed rows' %s bit-exact\n",
                count, homes, rows,
                !request ? ""
                : layers ? " (one request's, a home's window from the home before's cast)"
                         : " (one request's, a lap a chunk of it, a home's window from the home before's cast)",
                passes, casts, *std::ranges::max_element(lap_us), *std::ranges::min_element(lap_us),
                double(homes) * rows / *std::ranges::max_element(lap_us) * 1e6, chunks, at_once.c_str(),
                npf_cross_turns(of_homes).c_str(), experts.c_str(),
                ring_last ? "q, scales and window entries, all a lap that leaves its ring alone makes,"
                          : "mixes, streams, x, routes, sums, q, scales, window entries, o and y");
    // The last lap's turns with counts of their own, each tile's as its kernel leaves them (its cycles' words).
    npf_print_turn(of_homes, "q's front",
                   {{0u, "its waits for banks"}, {1u, "its gathers"}, {2u, "its jobs"}, {6u, "its waits for writes"}});
    npf_print_turn(of_homes, "q_b",
                   {{0u, "its waits for banks"},
                    {1u, "its gathers"},
                    {3u, "its entries"},
                    {4u, "its matmuls"},
                    {5u, "its outputs"},
                    {6u, "its waits for writes"}});
    npf_print_turn(of_homes, "a source's scan",
                   {{1u, "its reads of tables and operands"},
                    {2u, "its windows' scans"},
                    {3u, "its floors"},
                    {4u, "its filters"},
                    {5u, "its cuts"},
                    {6u, "its writes"}});
    npf_print_turn(of_homes, "core and first mixes",
                   {{0u, "its waits for reads"},
                    {6u, "its rows' selections"},
                    {5u, "their gathers"},
                    {1u, "its units"},
                    {2u, "its merges"},
                    {3u, "its waits for writes"}});
    // A cast tile's (TtNpfCastJob's cycles): the rest of its time is its own, a piece after another.
    for (const char *casts_turn : {"dispatch", "combine"}) {
        npf_print_turn(of_homes, casts_turn,
                       {{0u, "its waits for reads"},
                        {1u, "for credit"},
                        {2u, "for its frames to leave"},
                        {3u, "its claims"},
                        {4u, "and its pieces", true}});
    }
    // Engram's lookups of the run's last module's lap, each chip's staged blocks and its own home's blocks of the
    // module checked against the proxy's; where that lap is the run's last, its halves tiles' counts.
    uint32_t staged_blocks = 0, staged_rows = 0, held_rows = 0;
    for (const NpfCrossLap &home : of_homes) {
        staged_blocks += home.engram_blocks;
        staged_rows += home.engram_rows;
        held_rows += home.engram_held;
    }
    if (staged_blocks) {
        std::printf("npf in place, Engram's lookups of lap %u: the chips' %u staged blocks, one a half and another "
                    "home, each piece's marks and the %u marked rows the tables' rows of their positions' ids; "
                    "every home's %u blocks of the module as its halves tiles and the other chips' casts left them "
                    "alike, their %u marked rows each row in one of its lookup's two blocks; bit-exact\n",
                    of_homes.front().engram_lap, staged_blocks, staged_rows, 2u * TT_DSV41_ENGRAM_LOOKUPS, held_rows);
    }
    if (staged_blocks && of_homes.front().engram_lap == last_lap) {
        npf_print_turn(
            of_homes, "window's cast",
            {{0u, "its waits for reads"}, {1u, "its hashes"}, {2u, "its lay-out"}, {3u, "its waits for writes"}});
        // The blocks' cast: the lap is no source's, so its tiles' counts in the turn are that cast's.
        for (const char *name : {"a source's entries' cast", "Engram's blocks' cast"}) {
            npf_print_turn(
                of_homes, name,
                {{0u, "its waits for reads"}, {1u, "for credit"}, {2u, "for its frames to leave"}, {3u, "its claims"}});
        }
        // The wkv unit, whose gathers are its rows' x from their home's blocks.
        npf_print_turn(of_homes, "Engram's wkv",
                       {{0u, "its waits for banks"},
                        {1u, "its gathers"},
                        {2u, "its matmuls"},
                        {3u, "its outputs"},
                        {4u, "its waits for writes"}});
    }
    // The cache layer's entries of a last lap that is a chunk's last layer's, each home's own rows' against the
    // compressor's proxy, and its compress tile's counts (TtNpfCompressJob's cycles).
    uint32_t cache_rows = 0;
    for (const NpfCrossLap &home : of_homes) {
        cache_rows += home.cache_rows;
    }
    if (cache_rows) {
        std::printf("npf in place, the cache layer's entries of lap %u: the homes' %u checked rows' entries and "
                    "their index chunks' keys, each in its home's own pages, the compressor's proxy's at ratio 1 of "
                    "the rows as the chip holds them of the layer before; bit-exact\n",
                    last_lap - last_lap % layers + encoder - 1u, cache_rows);
        npf_print_turn(of_homes, "cache layer's compress",
                       {{1u, "its loads"},
                        {2u, "its rows"},
                        {3u, "wk"},
                        {4u, "its keys"},
                        {5u, "its acks"},
                        {6u, "its index chunks"}});
        npf_print_turn(of_homes, "cache layer's entries' cast",
                       {{0u, "its waits for reads"},
                        {1u, "for credit"},
                        {2u, "for its frames to leave"},
                        {3u, "its claims"},
                        {4u, "and its pieces", true}});
    }
    // The rows a chunk's last layer left, kept a place a chunk by the programs' table's chunk parity: the last
    // chunk's are the rows the lines above hold to the proxies, and the chunk before's stand, its homes' checked
    // rows' x the ones its cache layer's entries are the compressor's proxy's of. Each chunk's by hash, to hold
    // against a run that ended with it.
    uint32_t kept_rows = 0;
    for (const NpfCrossLap &home : of_homes) {
        kept_rows += home.kept_rows;
    }
    if (cache_rows) {
        const uint32_t run_chunks = passes / layers;
        std::string kept;
        for (uint32_t chunk = run_chunks < 2u ? 0u : run_chunks - 2u; chunk < run_chunks; ++chunk) {
            const NpfKeptHashes hashes = npf_kept_hashes(api, home_chips, rows, chunk);
            kept += " chunk " + std::to_string(chunk) + "'s at place " + std::to_string(chunk % 2u) + ", x sha256 " +
                    hashes.x + " and streams sha256 " + hashes.streams + ";";
        }
        const std::string before = kept_rows == 0u ? std::string()
                                                   : ", the chunk before's " + std::to_string(kept_rows) +
                                                         " checked rows' x the rows its cache layer's entries and "
                                                         "index chunks' keys are the compressor's proxy's of";
        std::printf("npf in place, layer %u's x and streams kept a place a chunk by the table's chunk parity, every "
                    "home's %u rows of each in the request's order:%s the last chunk's the rows the lines above hold "
                    "to the proxies%s; bit-exact\n",
                    run.first + encoder - 1u, rows, kept.c_str(), before.c_str());
    }
    // A request's end inside the last chunk: the last lap's layer's ring at it, the homes' rows of it as the home
    // after the end's holds them.
    uint32_t end_ring_rows = 0;
    for (const NpfCrossLap &home : of_homes) {
        end_ring_rows += home.end_ring_rows;
    }
    if (end_ring_rows) {
        std::printf("npf in place, the request's end at position %u: lap %u's layer's ring at it, %u rows' entries "
                    "on the home after the end's as their homes hold them of the lap; alike\n",
                    run.end, last_lap, end_ring_rows);
    }
    // The last lap's layer's ring at every home's first position past the request's first home's.
    const auto carried = std::ranges::count_if(of_homes, [](const NpfCrossLap &home) { return home.carry_rows != 0u; });
    if (carried) {
        std::printf("npf in place, the rings at the homes' first positions: lap %u's layer's at %zu homes' carries, "
                    "%u rows' entries each as the home before holds them of the lap; alike\n",
                    passes - 1u, size_t(carried),
                    std::ranges::max_element(of_homes, {}, &NpfCrossLap::carry_rows)->carry_rows);
    }
    // The last lap's selections as the core tiles take them, a tile's rows together.
    const NpfCrossLap &picked = *std::ranges::max_element(of_homes, {}, &NpfCrossLap::picks);
    if (picked.picks) {
        uint32_t picks = 0, unique = 0, touched = 0;
        for (const NpfCrossLap &home : of_homes) {
            picks += home.picks;
            unique += home.unique;
            touched += home.chunks;
        }
        std::printf("npf in place, the last lap's selections by core tile (%u tiles a home), the picks of a tile's "
                    "rows, the unique entries among them and the chunks of %u entries they touch: every home's %u, "
                    "%u and %u; the home of the most picks %u, %u and %u\n",
                    core, TT_DSV41_KV_CHUNK_ENTRIES, picks, unique, touched, picked.picks, picked.unique,
                    picked.chunks);
    }
    std::printf("npf in place, a chip's programs %.1f MB of a channel at the most, of their place's %.1f\n",
                double(std::ranges::max_element(laps, {}, &NpfCrossLap::programs)->programs) * 1e-6,
                double(npf_bench.programs.span) * 1e-6);
    // The pacers keep the laps their posts named, in turn: the layer of the chunk that the n-th of them ran, of
    // the chunks of every round.
    const auto run_lap = [&](uint32_t kept) {
        return layers ? npf_run_lap(kept, passes / layers * run.rounds, layers, run.upper_laps) : kept;
    };
    const auto lap_layer = [&](uint32_t lap) { return layers ? run_lap(lap) % layers : 0u; };
    npf_print_laps(of_homes, [&](uint32_t lap) {
        const uint32_t l = lap_layer(lap);
        std::string name = "layer " + std::to_string(run.first + l);
        if (!layers) {
            return name;
        }
        const NpfChunkLayer &of = weights[l];
        name += of.kind == NpfLayerKind::source   ? ", source"
                : of.kind == NpfLayerKind::window ? ", window"
                : of.kind == NpfLayerKind::scan   ? ", scan"
                                                  : ", reuse";
        name += of.tokens ? ", rows in" : "";
        name += of.engram.wkv.empty() ? "" : ", Engram's add after";
        name += ring_layer(l) ? ", its ring alone" : "";
        return name;
    });
    npf_print_census(of_homes);
    // The rows that count in the run's lap `lap` at the home on chip `chip`: every row, but in the laps of the chunk
    // the run's request ends in, the last (NpfCrossLap's counted, by the chunk's layer).
    const auto counted = [&](uint32_t lap, uint32_t chip) {
        const bool last = run.posted ? lap + layers >= passes * run.rounds : lap % passes + layers >= passes;
        return last ? laps[chip].counted[lap % layers] : TtNpfCounted{0u, rows};
    };
    if (of_experts.empty()) {
        npf_check_census(
            of_homes,
            [&](uint32_t kept) {
                // The census's laps are those the posts named, in turn.
                const uint32_t lap = run_lap(kept);
                uint32_t pairs = 0;
                for (const uint32_t chip : home_chips) {
                    pairs += counted(lap, chip).count * TT_DSV41_TOP_K;
                }
                return pairs;
            },
            [&](uint32_t lap) { return ring_layer(lap_layer(lap)); });
    }
    // The read-back knows the last lap of a run of one round: its pairs, or with a last lap that leaves its ring
    // alone those of the lap before it.
    if (run.rounds == 1u) {
        const uint32_t pairs_lap = last_lap - (ring_last ? 1u : 0u);
        std::vector<TtNpfCounted> last_counted;
        for (const uint32_t chip : home_chips) {
            last_counted.push_back(counted(pairs_lap, chip));
        }
        npf_pairs_check(api, stopped, home_chips, count, rows, pairs_lap, pairs_cut, last_counted);
    }
    if (run.spread) {
        std::printf("%s", spread_report.c_str());
    }
    const std::string unlike = run.check_slots ? npf_slots_check(api, stopped, *source, weights, laps, copy_casts,
                                                                 copy_slots, copy_budget != 0u)
                                               : "";
    if (copy_budget) {
        // The lists are the run's last request's, and so are the casts they are checked by.
        const uint32_t last = run.spread ? passes / layers / run.spread_request - 1u : 0u;
        const auto first = std::ranges::find(copy_casts, last, &NpfCopyCast::request);
        npf_copy_check(api, stopped, *source, weights, laps, std::span(first, copy_casts.end()), copy_lists,
                       copy_budget, run.cast_copies != 0u);
    }
    if (!unlike.empty()) {
        throw std::runtime_error("npf slots: slots do not hold what they should:" + unlike);
    }
}

// Every chip's laid layers' planes, dense banks and Engram's wkv banks of the lay `laid` back against the weights
// they were laid from, with what each chip's bench read back of its own (its RoPE tables and wk's strips) in
// `laid_report`; and where the run asks for them (check_experts) every expert's slot, `source`'s images those the
// lay holds none of.
static void npf_inplace_laid_check(TtSimApi &api, const NpfInplaceRun &run, const NpfChunkSource *source,
                                   const NpfInplaceLaid &laid, NpfLaidReport &laid_report) {
    const auto reading = std::chrono::steady_clock::now();
    host_parallel(run.chips, [&](size_t chip) {
        const NpfLaidVisit check = npf_laid_check(api, chip, laid_report);
        for (uint32_t l = 0, slot = 0; l < run.laid; ++l) {
            const NpfChunkLayer &of = laid.layer(l);
            npf_layer_laid(l, of.ffn, &of.attn, laid.dense_lay, check);
            if (!of.engram.wkv.empty()) {
                npf_engram_wkv_laid(slot++, of.engram, check);
            }
        }
        for (uint32_t l = 0; run.check_experts && l < std::min(run.laid, npf_inplace_expert_layers); ++l) {
            const NpfChunkLayer &of = laid.layer(l);
            npf_layer_experts_laid(uint32_t(chip), l, of.ffn, of.placement,
                                   [&](uint32_t expert) { return source->image(l, expert); }, check);
        }
        if (laid.cache) {
            npf_cache_laid(*laid.cache, check);
        }
    });
    npf_laid_report("the laid stores", run.chips, laid_report,
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - reading).count());
}

void npf_inplace_bench(TtSimApi &api, const EthPorts &ports, const EthGrid &grid, double mhz, const NpfInplaceRun &run,
                       const NpfChunkSource *source = nullptr) {
    const NpfInplaceLaid laid = npf_inplace_lay(api, ports.size(), run, source);
    NpfLaidReport laid_report;
    npf_inplace_run(api, ports, grid, mhz, run, source, laid, {true, [] {}, [] {}}, laid_report);
    if (run.check_laid) {
        npf_inplace_laid_check(api, run, source, laid, laid_report);
    }
}

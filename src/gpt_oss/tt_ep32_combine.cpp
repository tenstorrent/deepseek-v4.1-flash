// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// The combine: every expert output goes back to its user's owner chip and onto its residual. Its
// transport is a sized all-to-all over the grid, a chip's rows to each other chip, how many known only on the device.
// The host plans the routes once; each chip's planner (TtEp32SizeJob) counts the pieces from every owner's top 4, packs
// its ETH ends' slots, writes their lists and the table of where each of its experts' tokens goes, and starts the ends.
// The transport bench stands in for the producers: the host writes each token's row where the table says, then the
// producers' count; once every chip's lists are built, all chips post them at one wall-clock time, and every owner's
// landed rows are checked. The MoE combine bench runs it whole in one launch: the MoE readers write their down outputs
// where the table says, the spread worker hands each norm shard its ranges (TtEp32SpreadJob), and the norm workers add
// the weighted outputs to the residuals and take the norm, checked against the proxy. Included by tt_backend.cpp after
// tt_ep32_dispatch.cpp.

constexpr uint32_t combine_row_bytes = TT_GPT_OSS_DIM * sizeof(uint16_t);
// The all-to-all's plan: its routes only, as the size job sizes its pieces on the device.
constexpr uint32_t combine_plan_bytes = 32u;
// On their own workers, past every MoE broadcast (moe_hidden_addr): the planner's routes, maps, producers' count,
// shape, count table and stage; the landing worker's rows, then its users' top 4 and the spread's stage.
constexpr uint32_t combine_base = moe_hidden_addr + TT_EP32_CHIP_EXPERTS * moe_expert_bytes;
constexpr uint32_t combine_routes_addr = combine_base;
constexpr uint32_t combine_maps_addr = combine_routes_addr + TT_EP32_CHIPS * sizeof(TtEp32Route);
constexpr uint32_t combine_rows_count_addr =
    combine_maps_addr + TT_EP32_CHIP_EXPERTS * TT_EP32_EXPERT_ROWS * sizeof(TtEp32MapEntry);
constexpr uint32_t combine_maps_count_addr = combine_rows_count_addr + TT_EP32_FLAG_STRIDE;
constexpr uint32_t combine_shape_addr = combine_maps_count_addr + TT_EP32_FLAG_STRIDE;
constexpr uint32_t combine_shape_bytes = 0x4000u;
// A piece's rows past its first round (TtEp32SizeJob stage_dram), on DRAM channel 0, which the expert spill leaves
// free.
constexpr uint32_t combine_stage_channel = 0u, combine_stage_dram = moe_spill_dram;
static_assert(combine_stage_channel % 2u == 0u &&
              combine_stage_dram + uint64_t(TT_EP32_CHIP_EXPERTS) * TT_EP32_EXPERT_ROWS * TT_GPT_OSS_DIM * 2u <=
                  moe_rounds_dram);
constexpr uint32_t combine_counts_addr = combine_shape_addr + combine_shape_bytes;
constexpr uint32_t combine_stage_addr = combine_counts_addr + TT_EP32_CHIPS * 4u;
// TtEp32SizeJob's stage: TX slots and coords, an end's lists each, an end's config each and a tail per destination.
constexpr uint32_t combine_stage_bytes = 2u * TT_EP32_SIZE_MAX_TX * 4u + TT_EP32_SIZE_ENDS * TT_XFER_LIST_BYTES +
                                         TT_EP32_SIZE_ENDS * sizeof(TtXferConfig) + TT_EP32_CHIPS * TT_XFER_TAIL_BYTES;
constexpr uint32_t combine_built_addr = combine_stage_addr + combine_stage_bytes;
constexpr uint32_t combine_go_addr = combine_built_addr + TT_EP32_FLAG_STRIDE;
constexpr uint32_t combine_land_addr = combine_base;
// The routed combine's places on the spread worker: `sets` waves of them from addr (TtEp32SpreadJob routed). A launch
// of one layer lands them where the sized combine does; the wave layer below the programs, on a spread worker that
// holds none of the attention side's jobs, apart from every MoE broadcast, so that the ETH ends land a wave while the
// norms still read three before it.
struct CombinePlaces {
    uint32_t addr, sets;
};
constexpr CombinePlaces combine_layer_places{combine_land_addr, 1u};
// The landing: the sized combine's rows packed by source, or a layer's routed places.
constexpr uint32_t combine_land_bytes =
    std::max(TT_EP32_CHIP_USERS * TT_EP32_TOP_K * combine_row_bytes + TT_EP32_CHIPS * TT_XFER_TAIL_BYTES,
             combine_layer_places.sets *TT_EP32_CHIP_USERS *TT_EP32_TOP_K *(combine_row_bytes + TT_XFER_TAIL_BYTES));
constexpr CombinePlaces combine_wave_places{TT_EP32_IMAGE_END, 4u};
constexpr uint32_t combine_wave_places_end = combine_wave_places.addr + combine_wave_places.sets * TT_EP32_CHIP_USERS *
                                                                            TT_EP32_TOP_K *
                                                                            (combine_row_bytes + TT_XFER_TAIL_BYTES);
static_assert(combine_wave_places.addr % 32u == 0u && combine_wave_places_end <= TT_EP32_PROGRAM_ADDR);
constexpr uint32_t combine_top4_addr = combine_land_addr + combine_land_bytes;
constexpr uint32_t combine_top4_count_addr = combine_top4_addr + owner_users * uint32_t(sizeof(TtEp32Top4));
// Past one wave, wave w's top 4 and count are w * combine_top4_wave on.
constexpr uint32_t combine_top4_wave = combine_top4_count_addr + TT_EP32_FLAG_STRIDE - combine_top4_addr;
constexpr uint32_t combine_spread_stage_addr = combine_top4_addr + TT_EP32_ATTN_WAVES * combine_top4_wave;
// The pairs' records and a line (TtEp32SpreadJob).
constexpr uint32_t combine_spread_stage_bytes = owner_pairs * TT_EP32_COMBINE_RANGES + 16u;
static_assert(combine_stage_addr % 16u == 0u);
static_assert(combine_go_addr + TT_EP32_FLAG_STRIDE <= TT_EP32_OUTPUT_ADDR);
static_assert(combine_spread_stage_addr % 16u == 0u &&
              combine_spread_stage_addr + combine_spread_stage_bytes <= TT_EP32_OUTPUT_END);
static_assert(owner_vectors_addr >= moe_hidden_addr + TT_EP32_CHIP_EXPERTS * moe_expert_bytes);
static_assert(eth_channels <= TT_EP32_SIZE_ENDS);
// The sized dispatch's rows land in the input region of a worker that holds no MoE input (TtEp32SizeJob dispatch).
constexpr uint32_t dispatch_land_addr = TT_EP32_INPUT_ADDR;
constexpr uint32_t dispatch_land_bytes = TT_EP32_INPUT_END - TT_EP32_INPUT_ADDR;

// A size job's L1 on its planner: every owner's routes, the producers' and the routes' or maps' counts, the shape, the
// count table, the stage and the built and go words; and its landing.
struct SizeL1 {
    uint32_t routes, rows_count, maps_count, shape, counts, stage, built, go, land, land_bytes;
};
constexpr SizeL1 combine_l1{combine_routes_addr, combine_rows_count_addr, combine_maps_count_addr, combine_shape_addr,
                            combine_counts_addr, combine_stage_addr,      combine_built_addr,      combine_go_addr,
                            combine_land_addr,   combine_land_bytes};
// The dispatch's planner is its landing worker, whose place job (TtEp32PlaceJob) reads the routes and counts: its
// L1 from the image's end, below what the attention side keeps there, and the place job's map stage in the output
// region. Every owner's routes take a message of the routes' all-gather (TtEp32SizeJob routes_message), its last 32
// bytes the pad that shows it landed, in one of two blocks: a wave's while the next wave's land (TtEp32SizeJob waves).
constexpr uint32_t dispatch_route_message = sizeof(TtEp32Route) + 32u;
constexpr uint32_t dispatch_routes_block = TT_EP32_CHIPS * dispatch_route_message;
constexpr uint32_t dispatch_planner_routes = TT_EP32_IMAGE_END;
constexpr uint32_t dispatch_planner_counters = dispatch_planner_routes + 2u * dispatch_routes_block;
constexpr uint32_t dispatch_planner_shape = dispatch_planner_counters + 2u * TT_EP32_FLAG_STRIDE;
constexpr uint32_t dispatch_planner_counts = dispatch_planner_shape + combine_shape_bytes;
constexpr uint32_t dispatch_planner_stage = dispatch_planner_counts + TT_EP32_CHIPS * 4u;
constexpr uint32_t dispatch_planner_built = dispatch_planner_stage + combine_stage_bytes;
constexpr uint32_t dispatch_planner_end = dispatch_planner_built + 2u * TT_EP32_FLAG_STRIDE;
constexpr uint32_t dispatch_map_stage = TT_EP32_OUTPUT_ADDR;
constexpr uint32_t dispatch_map_stage_end =
    dispatch_map_stage + TT_EP32_CHIP_EXPERTS * (TT_EP32_EXPERT_ROWS * sizeof(TtEp32MapEntry) + TT_EP32_FLAG_STRIDE);
static_assert(dispatch_planner_stage % 16u == 0u && dispatch_planner_end <= TT_EP32_INPUT_ADDR &&
              dispatch_map_stage_end <= TT_EP32_OUTPUT_END);
// Past one wave the map worker, the combine's planner, keeps every wave's routes for the combine's waves
// (TtEp32PlaceJob map_routes_wave), below the MoE's flags and maps there.
constexpr uint32_t dispatch_wave_routes_addr = TT_EP32_OUTPUT_ADDR;
static_assert(dispatch_wave_routes_addr + TT_EP32_ATTN_WAVES * TT_EP32_CHIPS * sizeof(TtEp32Route) <=
              moe_input_ready_addr);
constexpr SizeL1 dispatch_l1{dispatch_planner_routes,
                             dispatch_planner_counters,
                             dispatch_planner_counters + TT_EP32_FLAG_STRIDE,
                             dispatch_planner_shape,
                             dispatch_planner_counts,
                             dispatch_planner_stage,
                             dispatch_planner_built,
                             dispatch_planner_built + TT_EP32_FLAG_STRIDE,
                             dispatch_land_addr,
                             dispatch_land_bytes};
// Past one wave the other waves' attention side broadcasts into every worker's input region (tt_ep32_l1.cpp), so a
// wave's rows land below the programs, past the planner's own L1: 61 rows a wave.
constexpr uint32_t dispatch_wave_land_addr = (dispatch_planner_end + 63u) & ~63u;
constexpr SizeL1 dispatch_wave_l1{dispatch_l1.routes,      dispatch_l1.rows_count,
                                  dispatch_l1.maps_count,  dispatch_l1.shape,
                                  dispatch_l1.counts,      dispatch_l1.stage,
                                  dispatch_l1.built,       dispatch_l1.go,
                                  dispatch_wave_land_addr, TT_EP32_PROGRAM_ADDR - dispatch_wave_land_addr};
static_assert(dispatch_wave_l1.land_bytes >= 32u * (combine_row_bytes + TT_XFER_TAIL_BYTES));

const SizeL1 &dispatch_size_l1(uint32_t waves) {
    return waves > 1u ? dispatch_wave_l1 : dispatch_l1;
}

// Rows per (source, dest) pair: owner dest's (user, rank)s whose expert is on chip source, or with `dispatch` owner
// source's whose expert is on chip dest.
std::vector<uint32_t> ep32_size_counts(const DispatchUsers &d, bool dispatch) {
    const size_t chips = d.route.size();
    std::vector<uint32_t> counts(chips * chips);
    for (size_t o = 0; o < chips; ++o) {
        for (const auto &user : d.route[o].expert) {
            for (uint32_t e : user) {
                const size_t c = e / TT_EP32_CHIP_EXPERTS;
                ++counts[dispatch ? o * chips + c : c * chips + o];
            }
        }
    }
    return counts;
}

// Where a planner finds every owner's routes and its experts' maps, and the count of their producers to wait for
// (TtEp32SizeJob).
struct CombineMaps {
    uint32_t routes_addr, maps_addr, count_addr, pickers;
};

// Every owner's routes on `planner` at l1's, the host standing in for their arrival, with their count.
CombineMaps write_size_routes(TtSimApi &api, size_t chip, uint32_t planner, const DispatchUsers &d, const SizeL1 &l1) {
    write_tile_bytes(api, chip, planner, l1.routes, d.route.data(), d.route.size() * sizeof(TtEp32Route));
    write_u32(api, open_tile_l1(api, chip, planner, l1.maps_count), 1u);
    return {l1.routes, 0u, l1.maps_count, 1u};
}

// Every owner's routes and this chip's experts' pairs in their slots on `planner`, as the pick jobs leave them, with
// their count.
CombineMaps write_combine_maps(TtSimApi &api, size_t chip, uint32_t planner, const DispatchUsers &d, uint32_t nonce) {
    write_size_routes(api, chip, planner, d, combine_l1);
    std::vector<TtEp32MapEntry> maps(TT_EP32_CHIP_EXPERTS * TT_EP32_EXPERT_ROWS);
    for (uint32_t e = 0; e < TT_EP32_CHIP_EXPERTS; ++e) {
        const auto pairs = dispatch_pairs(d, uint32_t(chip) * TT_EP32_CHIP_EXPERTS + e);
        for (size_t t = 0; t < 2u * pairs.size(); ++t) {
            TtEp32MapEntry &map = maps[e * TT_EP32_EXPERT_ROWS + t];
            map.nonce = nonce;
            map.source = uint32_t(pairs[t / 2u].first);
            map.user = 2u * pairs[t / 2u].second + uint32_t(t % 2u);
        }
    }
    write_tile_bytes(api, chip, planner, combine_maps_addr, maps.data(), maps.size() * sizeof(TtEp32MapEntry));
    return {combine_routes_addr, combine_maps_addr, combine_maps_count_addr, 1u};
}

// Chip `chip`'s planner job on `planner` for transfer `run` of its ends, after transfer wait_run (its nonce
// `wait_nonce`, TT_XFER_NONE for none) in the slots from slot_base, its rows landing on `landing`, the combine's or
// with `dispatch` the dispatch's, in `l1`: the plan's shape, its flags cleared and the landing armed. The caller sets
// the producers and where the table goes.
TtEp32SizeJob load_combine_planner(TtSimApi &api, size_t chip, uint32_t planner, uint32_t landing, const XferPlan &plan,
                                   size_t chips, const CombineMaps &maps, uint32_t nonce, uint32_t run,
                                   uint32_t wait_run, uint32_t wait_nonce, uint32_t slot_base, const SizeL1 &l1,
                                   bool dispatch) {
    hold_ep32_worker(api, chip, planner);
    hold_ep32_worker(api, chip, landing);
    const std::vector<uint32_t> armed(l1.land_bytes / 4u, TT_EP32_LANDING_SENTINEL);
    write_tile_bytes(api, chip, landing, l1.land, armed.data(), l1.land_bytes);
    std::array<uint32_t, eth_channels> clock_offset{};
    for (const XferEndPlan &end : plan.ends) {
        if (end.end.chip == chip) {
            clock_offset[end.end.channel] = wall_clock_offset(api, chip, planner, eth_coord(end.end.channel));
        }
    }
    const std::vector<uint32_t> shape = xfer_size_shape(plan, chip, chips, clock_offset);
    if (shape.size() * 4u > combine_shape_bytes) {
        throw std::runtime_error("combine: chip " + std::to_string(chip) + "'s shape takes " +
                                 std::to_string(shape.size() * 4u) + " bytes");
    }
    write_tile_bytes(api, chip, planner, l1.shape, shape.data(), shape.size() * 4u);
    for (uint32_t addr : {l1.built, l1.go, l1.rows_count}) {
        write_u32(api, open_tile_l1(api, chip, planner, addr), 0u);
    }
    TtEp32SizeJob job{};
    job.nonce = nonce;
    job.kind = TT_EP32_KIND_SIZE;
    job.shape_addr = l1.shape;
    job.counts_addr = l1.counts;
    job.chips = uint32_t(chips);
    job.chip = uint32_t(chip);
    job.row_bytes = combine_row_bytes;
    job.land_coord = landing;
    job.land_addr = l1.land;
    job.land_bytes = l1.land_bytes;
    job.dispatch = dispatch;
    job.stage_addr = l1.stage;
    job.built_addr = l1.built;
    job.go_addr = l1.go;
    job.routes_addr = maps.routes_addr;
    job.maps_addr = maps.maps_addr;
    job.maps_count_addr = maps.count_addr;
    job.pickers = maps.pickers;
    job.first_expert = uint32_t(chip) * TT_EP32_CHIP_EXPERTS;
    job.rows_addr = TT_EP32_ROWS_ADDR;
    job.rows_ready_addr = TT_EP32_ROWS_READY_ADDR;
    job.rows_count_addr = l1.rows_count;
    job.wave_wait_run = TT_XFER_NONE;
    job.run = run;
    job.list_nonce = nonce;
    job.wait_run = wait_run;
    job.wait_nonce = wait_nonce;
    job.slot_base = slot_base;
    job.slot_end = TT_XFER_SLOTS_END;
    job.stage_coord = dram_endpoint(combine_stage_channel, 0u).coord;
    job.stage_dram = combine_stage_dram;
    return job;
}

// The busiest ETH end's received payload at the link rate.
double combine_floor_us(const XferPlan &plan, const std::vector<uint32_t> &counts, size_t chips) {
    std::vector<uint64_t> received(plan.ends.size());
    for (const XferStream &stream : plan.streams) {
        for (const XferEntry &e : stream.entries) {
            const XferPiece &piece = plan.pieces[e.piece];
            received[stream.sender] += uint64_t(counts[piece.source * chips + piece.dest]) * combine_row_bytes;
        }
    }
    return double(*std::max_element(received.begin(), received.end())) / eth_link_bytes_per_us;
}

// Every ETH end's result, then each end held; the slowest end's, from each chip's `from`.
double finish_combine_ends(TtSimApi &api, const XferPlan &plan, uint32_t nonce, const std::vector<uint32_t> &from,
                           double mhz, std::chrono::steady_clock::time_point deadline) {
    std::string stuck;
    const double us = xfer_run_us(api, plan, 0u, nonce, from, mhz, deadline, stuck);
    hold_eth_ends(api, xfer_plan_ends(plan));
    if (!stuck.empty()) {
        throw std::runtime_error("combine: did not finish:" + stuck);
    }
    return us;
}

// Salted with the run's nonce, so no earlier run's rows pass for this one's.
uint32_t combine_word(uint32_t nonce, size_t source, size_t dest, uint32_t row, uint32_t w) {
    return nonce ^ uint32_t(source) * 0x9E3779B1u ^ uint32_t(dest) * 0x85EBCA77u ^ row * 0xC2B2AE3Du ^ w * 0x27D4EB2Fu;
}

// Owner `o`'s (user u, rank k) row, as the chip holding its expert sends it.
std::vector<uint32_t> combine_row(uint32_t nonce, size_t source, size_t o, uint32_t u, uint32_t k) {
    std::vector<uint32_t> words(combine_row_bytes / 4u);
    for (uint32_t w = 0; w < words.size(); ++w) {
        words[w] = combine_word(nonce, source, o, TT_EP32_TOP_K * u + k, w);
    }
    return words;
}

// The host standing in for chip `chip`'s producers: each of its experts' tokens' rows where the table on `planner`
// says, as the expert's chip sends it.
void write_combine_size_rows(TtSimApi &api, size_t chip, uint32_t planner, const DispatchUsers &d, uint32_t nonce) {
    std::vector<TtEp32Row> rows(TT_EP32_CHIP_EXPERTS * TT_EP32_EXPERT_ROWS);
    read_tile_bytes(api, chip, planner, TT_EP32_ROWS_ADDR, rows.data(), rows.size() * sizeof(TtEp32Row));
    for (uint32_t e = 0; e < TT_EP32_CHIP_EXPERTS; ++e) {
        const uint32_t expert = uint32_t(chip) * TT_EP32_CHIP_EXPERTS + e;
        const auto pairs = dispatch_pairs(d, expert);
        for (uint32_t t = 0; t < TT_EP32_EXPERT_ROWS; ++t) {
            const TtEp32Row &r = rows[e * TT_EP32_EXPERT_ROWS + t];
            if (r.coord == TT_XFER_NONE) {
                continue;
            }
            if (t / 2u >= pairs.size()) {
                throw std::runtime_error("combine: chip " + std::to_string(chip) + " routes an empty slot");
            }
            const auto [o, pair] = pairs[t / 2u];
            const uint32_t u = 2u * pair + t % 2u;
            const auto &top4 = d.route[o].expert[u];
            const uint32_t k = uint32_t(std::find(std::begin(top4), std::end(top4), expert) - std::begin(top4));
            const std::vector<uint32_t> words = combine_row(nonce, chip, o, u, k);
            write_tile_bytes(api, chip, r.coord, r.addr, words.data(), words.size() * 4u);
        }
    }
}

// The host standing in for chip `chip`'s dispatch producers: each of its users' (user, rank) rows, row(u, k), where the
// table on `planner` says.
template<typename F> void write_dispatch_size_rows(TtSimApi &api, size_t chip, uint32_t planner, F row) {
    std::vector<TtEp32Row> rows(TT_EP32_CHIP_USERS * TT_EP32_TOP_K);
    read_tile_bytes(api, chip, planner, TT_EP32_ROWS_ADDR, rows.data(), rows.size() * sizeof(TtEp32Row));
    for (uint32_t i = 0; i < rows.size(); ++i) {
        const auto words = row(i / TT_EP32_TOP_K, i % TT_EP32_TOP_K);
        write_tile_bytes(api, chip, rows[i].coord, rows[i].addr, words.data(), combine_row_bytes);
    }
}

struct CombineRun {
    double build_us = 0;        // The slowest planner's lists, from its start.
    double us = 0, post_us = 0; // The slowest chip's last ETH end and planner end, from the go.
    double floor_us = 0;        // The busiest end's received payload at the link rate.
    uint64_t rows = 0;
    size_t checked = 0;
};

// The combine's transport alone, or with `dispatch` the dispatch's.
CombineRun run_ep32_combine(TtSimApi &api, const EthPorts &ports, const EthGrid &grid, double mhz, bool dispatch) {
    const size_t chips = ports.size();
    if (chips > TT_EP32_CHIPS) {
        throw std::runtime_error("combine bench: at most " + std::to_string(TT_EP32_CHIPS) + " chips");
    }
    // Each owner's 4 users' top 4: a row between the owner and each expert's chip, a chip's own landed there.
    const DispatchUsers d = dispatch_users(chips, 1u, dispatch_seed);
    const std::vector<uint32_t> counts = ep32_size_counts(d, dispatch);
    const SizeL1 &l1 = dispatch ? dispatch_l1 : combine_l1;
    CombineRun run;
    for (size_t source = 0; source < chips; ++source) {
        for (size_t dest = 0; dest < chips; ++dest) {
            run.rows += source != dest ? counts[source * chips + dest] : 0u;
        }
    }
    const XferPlan plan = plan_xfer_a2a(ports, grid, false, combine_plan_bytes, combine_plan_bytes);
    run.floor_us = combine_floor_us(plan, counts, chips);
    const uint32_t nonce = ep32_nonce();
    std::vector<std::array<uint32_t, 2>> roles(chips); // Planner, landing worker.
    std::vector<Ep32Programs> programs(chips);
    for (size_t chip = 0; chip < chips; ++chip) {
        const std::vector<TensixWorker> workers = chip_workers(api, chip);
        roles[chip] = {workers[0].coord, workers[1].coord};
        const CombineMaps maps = dispatch ? write_size_routes(api, chip, roles[chip][0], d, l1)
                                          : write_combine_maps(api, chip, roles[chip][0], d, nonce);
        TtEp32SizeJob job = load_combine_planner(api, chip, roles[chip][0], roles[chip][1], plan, chips, maps, nonce,
                                                 0u, TT_XFER_NONE, 0u, TT_ETH_TX_ADDR, l1, dispatch);
        job.producers = 1u;
        add_ep32_job(programs[chip], roles[chip][0], job);
        load_ep32_programs(api, chip, programs[chip]);
    }
    load_xfer(api, plan, XferWord{}, nonce);
    release_eth_ends(api, xfer_plan_ends(plan));
    const auto at = std::chrono::steady_clock::now() + std::chrono::milliseconds(100);
    const std::vector<uint32_t> starts = start_ep32_chips(api, programs, mhz, at);
    check_ep32_lead(at, "combine");
    // Every chip's lists built, the host writes each token's row where its table says, and the ends start together.
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    for (size_t chip = 0; chip < chips; ++chip) {
        const uint64_t built_at = open_tile_l1(api, chip, roles[chip][0], l1.built);
        const uint64_t error_at =
            open_tile_l1(api, chip, roles[chip][0], TT_EP32_RESULT_ADDR + offsetof(TtEp32Result, error));
        uint32_t built = 0;
        while (!(built = read_u32(api, built_at))) {
            if (read_u32(api, error_at) != TT_EP32_ERROR_NONE) {
                TtEp32Result result{};
                result.error = read_u32(api, error_at);
                check_ep32_result(chip, roles[chip][0], result);
            }
            if (std::chrono::steady_clock::now() > deadline) {
                throw std::runtime_error("combine: chip " + std::to_string(chip) + " built no lists");
            }
        }
        run.build_us = std::max(run.build_us, double(built - starts[chip]) / mhz);
        if (dispatch) {
            write_dispatch_size_rows(api, chip, roles[chip][0], [&](uint32_t u, uint32_t k) {
                return combine_row(nonce, chip, d.route[chip].expert[u][k] / TT_EP32_CHIP_EXPERTS, u, k);
            });
        } else {
            write_combine_size_rows(api, chip, roles[chip][0], d, nonce);
        }
        write_u32(api, open_tile_l1(api, chip, roles[chip][0], l1.rows_count), 1u);
    }
    const auto go_at = std::chrono::steady_clock::now() + std::chrono::milliseconds(100);
    std::vector<uint32_t> go(chips);
    for (size_t chip = 0; chip < chips; ++chip) {
        go[chip] = wall_clock_at(api, chip, roles[chip][0], mhz, go_at);
        write_u32(api, open_tile_l1(api, chip, roles[chip][0], l1.go), go[chip]);
    }
    if (std::chrono::steady_clock::now() > go_at) {
        throw std::runtime_error("combine: the gos took longer to post than their lead");
    }
    for (size_t chip = 0; chip < chips; ++chip) {
        const TtEp32Result result = finish_ep32_job(api, chip, roles[chip][0], nonce, deadline, "combine bench");
        run.post_us = std::max(run.post_us, double(result.end - go[chip]) / mhz);
    }
    run.us = finish_combine_ends(api, plan, nonce, eth_end_clocks(api, xfer_plan_ends(plan), chips, mhz, go_at), mhz,
                                 deadline);
    for (size_t dest = 0; dest < chips; ++dest) {
        uint32_t at_byte = 0;
        for (size_t source = 0; source < chips; ++source) {
            const size_t owner = dispatch ? source : dest, experts = dispatch ? dest : source;
            const auto expert = [&](uint32_t user, uint32_t rank) { return d.route[owner].expert[user][rank]; };
            for (uint32_t i = 0; i < TT_EP32_CHIP_USERS * TT_EP32_TOP_K; ++i) {
                const uint32_t u = i / TT_EP32_TOP_K, k = i % TT_EP32_TOP_K;
                if (expert(u, k) / TT_EP32_CHIP_EXPERTS != experts) {
                    continue;
                }
                const uint32_t place = tt_ep32_route_row(expert, uint32_t(experts), u, k);
                std::vector<uint32_t> words(combine_row_bytes / 4u);
                read_tile_bytes(api, dest, roles[dest][1], l1.land + at_byte + place * combine_row_bytes, words.data(),
                                words.size() * 4u);
                const std::vector<uint32_t> want = combine_row(nonce, source, dest, u, k);
                for (uint32_t w = 0; w < words.size(); ++w) {
                    if (words[w] != want[w]) {
                        throw std::runtime_error("combine: chip " + std::to_string(dest) + "'s row of owner " +
                                                 std::to_string(owner) + "'s user " + std::to_string(u) + " rank " +
                                                 std::to_string(k) + " from chip " + std::to_string(source) +
                                                 " has word " + std::to_string(words[w]) + " at " + std::to_string(w) +
                                                 ", expected " + std::to_string(want[w]));
                    }
                }
                run.checked += words.size();
            }
            at_byte += counts[source * chips + dest] * combine_row_bytes + TT_XFER_TAIL_BYTES;
        }
    }
    return run;
}

// Every user's first choice expert `hot`, its other choices kept apart from it.
void force_hot_expert(DispatchUsers &d, uint32_t hot) {
    if (hot >= d.route.size() * TT_EP32_CHIP_EXPERTS) {
        throw std::runtime_error("expert " + std::to_string(hot) + " is past the chips' experts");
    }
    for (TtEp32Route &r : d.route) {
        for (auto &top4 : r.expert) {
            uint32_t *at = std::find(std::begin(top4), std::end(top4), hot);
            *(at == std::end(top4) ? std::begin(top4) : at) = top4[0];
            top4[0] = hot;
        }
    }
}

// An expert's tokens in slot order (TtEp32PlaceJob) over the waves: every (owner, user) routed to it, in (wave, owner,
// user) order, a user wave * TT_EP32_CHIP_USERS on.
std::vector<std::pair<size_t, uint32_t>> sized_dispatch_tokens(const std::vector<DispatchUsers> &waves,
                                                               uint32_t expert) {
    std::vector<std::pair<size_t, uint32_t>> tokens;
    for (uint32_t w = 0; w < waves.size(); ++w) {
        for (size_t o = 0; o < waves[w].route.size(); ++o) {
            for (uint32_t u = 0; u < TT_EP32_CHIP_USERS; ++u) {
                const auto &top4 = waves[w].route[o].expert[u];
                if (std::count(std::begin(top4), std::end(top4), expert)) {
                    tokens.push_back({o, w * TT_EP32_CHIP_USERS + u});
                }
            }
        }
    }
    return tokens;
}

// The routes' all-gather over the grid, every owner's message landing on each chip's dispatch planner.
XferPlan plan_dispatch_routes(const EthPorts &ports, const EthGrid &grid, const std::vector<uint32_t> &planners) {
    return plan_xfer_ag_grid(ports, grid, dispatch_route_message, dispatch_route_message, [&](size_t chip, size_t o) {
        return std::pair<uint32_t, uint32_t>{planners[chip],
                                             dispatch_planner_routes + uint32_t(o) * dispatch_route_message};
    });
}

// Chip `chip`'s sized dispatch's size job on `planner`, the dispatch's landing, for transfer `run` (the routes'
// all-gather wait_run, its nonce `wait_nonce`): every owner's routes from the all-gather, this chip's counted in
// by `route_producers`, and its users' rows from the norm shards, which take the table on every worker of the chip.
// Over `waves` waves the job is a round a wave of a transfer joined to the routes' (TtXferLoop joined), each wave's
// after the routes' round, wait_nonce on a wave.
void load_sized_dispatch_planner(TtSimApi &api, size_t chip, const MoeChip &moe, uint32_t planner, const XferPlan &plan,
                                 uint32_t route_producers, uint32_t nonce, uint32_t list_nonce, uint32_t run,
                                 uint32_t wait_run, uint32_t wait_nonce, uint32_t waves, Ep32Programs &programs) {
    const size_t chips = plan.end_at.size() / eth_channels;
    const CombineMaps routes{dispatch_l1.routes, 0u, dispatch_l1.maps_count, route_producers};
    write_u32(api, open_tile_l1(api, chip, planner, dispatch_l1.maps_count), 0u);
    for (size_t o = 0; o < chips; ++o) {
        arm_landing(api, chip, planner, dispatch_planner_routes + uint32_t(o + 1u) * dispatch_route_message);
    }
    TtEp32SizeJob size = load_combine_planner(api, chip, planner, planner, plan, chips, routes, nonce, run, wait_run,
                                              wait_nonce, TT_ETH_TX_ADDR, dispatch_size_l1(waves), true);
    size.routes_message = dispatch_route_message;
    size.producers = owner_pairs * TT_EP32_NORM_SHARDS;
    size.rows_addr = ep32_counter(ep32_counter_dispatch_rows);
    size.rows_ready_addr = ep32_counter(ep32_counter_dispatch_ready);
    size.rows_rect = moe.rect;
    size.rows_tiles = moe.tiles;
    size.list_nonce = list_nonce;
    size.go_addr = 0u;
    size.waves = waves;
    add_ep32_job(programs, planner, size);
    loop_ep32_job(programs, planner, waves,
                  {ep32_wave_patch(offsetof(TtEp32SizeJob, wave), TT_EP32_PATCH_STEP, 1u),
                   ep32_wave_patch(offsetof(TtEp32SizeJob, wait_nonce), TT_EP32_PATCH_NONCE, 1u)},
                  ep32_follows_wave_range(programs, planner));
}

// Each of chip `chip`'s hubs' job for its expert's tokens (TtEp32HubJob tokens_from), the tokens the place or land
// job puts on it, with the hubs' counters, map_coord's count and the readers' input flags cleared.
void load_dispatch_hubs(TtSimApi &api, size_t chip, const MoeChip &moe, uint32_t map_coord, uint32_t nonce,
                        Ep32Programs &programs) {
    const uint32_t hub_tokens = moe.blocks * TT_EP32_TOKEN_BLOCK;
    write_u32(api, open_tile_l1(api, chip, map_coord, dispatch_map_count_addr), 0u);
    static_assert(dispatch_token_stage_addr + TT_EP32_EXPERT_BLOCKS * TT_EP32_EXPERT_BLOCK_BYTES + 384u <=
                  TT_EP32_PROGRAM_ADDR);
    const std::vector<uint8_t> zeros(dispatch_counters_end - dispatch_slot_addr);
    for (uint32_t e = 0; e < TT_EP32_CHIP_EXPERTS; ++e) {
        hold_ep32_worker(api, chip, moe.hubs[e]);
        write_tile_bytes(api, chip, moe.hubs[e], dispatch_slot_addr, zeros.data(), zeros.size());
        TtEp32HubJob job{};
        job.nonce = nonce;
        job.kind = TT_EP32_KIND_HUB;
        job.count = 1u;
        job.count_addr = dispatch_done_addr + e * TT_EP32_FLAG_STRIDE;
        job.data_addr = moe_input_addr + moe_slot_offset(moe, e);
        job.dst_addr = job.data_addr;
        job.bytes = TT_EP32_PAIR_BYTES;
        job.units_addr = dispatch_slot_addr + e * TT_EP32_FLAG_STRIDE;
        job.max_units = hub_tokens / 2u;
        job.per_unit = 2u;
        job.tokens_from = moe.token_stage;
        job.spill = 1u;
        job.parts = 1u;
        job.ready_flags = 1u;
        job.reserve = 1u;
        job.both_nocs = 1u;
        job.ready_addr = moe_input_ready_addr + moe.slot[e] * TT_EP32_FLAG_STRIDE;
        job.rect = moe.band_rect[e];
        job.tiles = moe.band_tiles[e];
        add_ep32_job(programs, moe.hubs[e], job);
    }
    const std::vector<uint32_t> no_flags(moe_ready_bytes / sizeof(uint32_t), 0u);
    for (uint32_t coord : moe.reader_coords) {
        write_tile_bytes(api, chip, coord, moe_input_ready_addr, no_flags.data(), moe_ready_bytes);
    }
}

// Chip `chip`'s sized dispatch after its size job on `planner` (TtEp32SizeJob dispatch): the planner's place job, its
// rows' routes route_bytes apart, its maps and the routes to map_coord, and the hubs (load_dispatch_hubs). Over
// `waves` waves the place job runs once per wave after the size job, an odd wave's routes routes_wave on
// (TtEp32PlaceJob waves), counting one at `free` once done with a wave's routes (none for a zero coord); map_coord
// keeps every wave's routes, routes_wave apart.
void load_dispatch_place(TtSimApi &api, size_t chip, const MoeChip &moe, uint32_t planner, size_t chips,
                         uint32_t route_bytes, uint32_t map_coord, uint32_t nonce, uint32_t waves, uint32_t routes_wave,
                         const TtEp32Count &free, Ep32Programs &programs) {
    const uint32_t hub_tokens = moe.blocks * TT_EP32_TOKEN_BLOCK;
    TtEp32PlaceJob place{};
    place.nonce = nonce;
    place.kind = TT_EP32_KIND_PLACE;
    place.chips = uint32_t(chips);
    place.chip = uint32_t(chip);
    place.routes_addr = dispatch_l1.routes;
    place.route_bytes = route_bytes;
    place.counts_addr = dispatch_l1.counts;
    place.land_addr = dispatch_size_l1(waves).land;
    place.first_expert = uint32_t(chip) * TT_EP32_CHIP_EXPERTS;
    std::copy(moe.hubs.begin(), moe.hubs.end(), place.hub);
    place.stage_addr = moe.token_stage;
    place.hub_tokens = hub_tokens;
    place.units_addr = dispatch_slot_addr;
    place.done_addr = dispatch_done_addr;
    for (uint32_t e = 0; e < TT_EP32_CHIP_EXPERTS; ++e) {
        place.spill_coord[e] = moe.spill_coord[e];
        place.spill_addr[e] = moe_spill_at(e);
    }
    place.map_coord = map_coord;
    place.map_addr = dispatch_map_addr;
    place.map_routes_addr = waves > 1u ? dispatch_wave_routes_addr : dispatch_routes_addr;
    place.map_routes_wave = waves > 1u ? uint32_t(chips * sizeof(TtEp32Route)) : 0u;
    place.map_count_addr = dispatch_map_count_addr;
    place.map_stage = dispatch_map_stage;
    place.waves = waves;
    place.free_coord = free.coord;
    place.free_addr = free.addr;
    add_ep32_job(programs, planner, place);
    loop_ep32_job(programs, planner, waves,
                  {ep32_wave_patch(offsetof(TtEp32PlaceJob, wave), TT_EP32_PATCH_STEP, 1u),
                   ep32_wave_patch(offsetof(TtEp32PlaceJob, routes_addr), TT_EP32_PATCH_PARITY, routes_wave)},
                  true);
    load_dispatch_hubs(api, chip, moe, map_coord, nonce, programs);
}

// User u's chooser's top 4 to the spread worker, a wave's combine_top4_wave on.
void spread_top4(OwnerSends &chooser, uint32_t spread, uint32_t u) {
    chooser.top4 = {spread, combine_top4_addr + u * uint32_t(sizeof(TtEp32Top4))};
    chooser.top4_count_addr = combine_top4_count_addr;
    chooser.top4_wave = combine_top4_wave;
}

// Chip `chip`'s norm workers' sends for the sized dispatch: each chooser its user's experts into the own pieces of the
// routes' all-gather and the planner's routes, and its top 4 to the spread worker; every shard its users' rows once
// the planner's table is out (TtEp32NormJob rows_addr, the caller setting rows_nonce). Sets the own pieces'
// producers; returns how many count the routes in on the planner.
OwnerSendLists sized_layer_sends(XferPlan &routes, size_t chip, uint32_t planner, uint32_t spread,
                                 uint32_t &route_producers) {
    const DispatchOwn own =
        dispatch_own(routes, chip, planner, dispatch_planner_routes + uint32_t(chip) * dispatch_route_message,
                     dispatch_l1.maps_count);
    OwnerSendLists sends;
    for (uint32_t u = 0; u < owner_users; ++u) {
        OwnerSends &chooser = sends[u / 2u][u % 2u];
        constexpr uint32_t row = sizeof(TtEp32Route::expert[0]);
        dispatch_produce(own, u * row, row, owner_top4_addr, chooser);
        spread_top4(chooser, spread, u);
    }
    for (auto &pair : sends) {
        for (OwnerSends &shard : pair) {
            shard.rows_count = {planner, dispatch_l1.rows_count};
        }
    }
    dispatch_count_producers(routes, own, sends);
    route_producers = owner_count_hits(sends, planner, dispatch_l1.maps_count);
    return sends;
}

// Chip `chip`'s experts' maps on map_coord against the routing and their tokens on their first readers, a spilled
// expert's last round's; the MoE outputs against the proxy with `full` if none spilled. With `any_order` an expert's
// tokens may take its slots in any order (TtEp32LandJob), each slot holding its map's token.
size_t check_sized_dispatch_chip(TtSimApi &api, size_t chip, const MoeChip &moe, uint32_t map_coord,
                                 const std::vector<DispatchUsers> &d, const MoeWeights &w, uint32_t nonce, bool full,
                                 bool any_order) {
    size_t checked = 0;
    MoeWeights slots = w;
    std::array<uint32_t, TT_EP32_CHIP_EXPERTS> tokens{};
    constexpr uint32_t chunk = TT_MVMUL_TILE_DIM;
    const uint32_t held = moe.blocks * TT_EP32_TOKEN_BLOCK;
    bool spilled = false;
    for (uint32_t e = 0; e < TT_EP32_CHIP_EXPERTS; ++e) {
        auto want = sized_dispatch_tokens(d, uint32_t(chip) * TT_EP32_CHIP_EXPERTS + e);
        const uint32_t reader = moe_group_reader(moe, e), n = uint32_t(want.size());
        uint32_t flag[3];
        read_tile_bytes(api, chip, reader, moe_input_ready_addr + moe.slot[e] * TT_EP32_FLAG_STRIDE, flag,
                        sizeof(flag));
        const uint32_t first = n ? (n - 1u) / held * held : 0u;
        if (flag[0] != tt_nonce_add(nonce, first / held) || flag[2] != (n + 1u) / 2u) {
            throw std::runtime_error("sized dispatch: chip " + std::to_string(chip) + " expert " + std::to_string(e) +
                                     " took " + std::to_string(flag[2]) + " pairs, the routing has " +
                                     std::to_string(n) + " tokens");
        }
        std::vector<TtEp32MapEntry> maps(n);
        read_tile_bytes(api, chip, map_coord, dispatch_map_addr + e * TT_EP32_EXPERT_ROWS * sizeof(TtEp32MapEntry),
                        maps.data(), n * sizeof(TtEp32MapEntry));
        if (any_order) {
            std::vector<std::pair<size_t, uint32_t>> got;
            for (const TtEp32MapEntry &m : maps) {
                got.push_back({m.source, m.user});
            }
            auto sorted = got;
            std::sort(sorted.begin(), sorted.end());
            std::sort(want.begin(), want.end());
            if (sorted != want) {
                throw std::runtime_error("sized dispatch: chip " + std::to_string(chip) + " expert " +
                                         std::to_string(e) + "'s maps hold other tokens than the routing's");
            }
            want = got;
        }
        spilled |= first > 0u;
        std::vector<uint16_t> input(size_t((n - first + 1u) / 2u) * TT_EP32_PAIR_BYTES / 2u);
        read_tile_bytes(api, chip, reader, moe_input_addr + moe_slot_offset(moe, e), input.data(), input.size() * 2u);
        slots.rows[e].assign(size_t(held) * TT_GPT_OSS_DIM, 0u);
        for (uint32_t t = 0; t < n; ++t) {
            const auto [o, u] = want[t];
            if (maps[t].nonce != nonce || maps[t].source != o || maps[t].user != u) {
                throw std::runtime_error("sized dispatch: chip " + std::to_string(chip) + " expert " +
                                         std::to_string(e) + " slot " + std::to_string(t) + " maps another token");
            }
            if (t < first) {
                continue;
            }
            const std::vector<uint16_t> &row =
                d[u / TT_EP32_CHIP_USERS].rows[o * TT_EP32_CHIP_USERS + u % TT_EP32_CHIP_USERS];
            const uint32_t s = t - first;
            std::copy(row.begin(), row.end(), slots.rows[e].begin() + size_t(s) * TT_GPT_OSS_DIM);
            for (uint32_t k = 0; k < TT_EP32_K_TILES; ++k) {
                const size_t at = ((size_t(s / 2u) * TT_EP32_K_TILES + k) * 2u + s % 2u) * chunk;
                if (!std::equal(row.begin() + k * chunk, row.begin() + (k + 1u) * chunk, input.begin() + at)) {
                    throw std::runtime_error("sized dispatch: chip " + std::to_string(chip) + " expert " +
                                             std::to_string(e) + " slot " + std::to_string(t) +
                                             " holds another token than owner " + std::to_string(o) + "'s user " +
                                             std::to_string(u));
                }
            }
            checked += TT_GPT_OSS_DIM;
        }
        tokens[e] = n;
    }
    if (full && !spilled) {
        check_moe(api, chip, moe.reader_coords, moe.shares, moe_hidden_at(moe), moe.blocks,
                  moe_expected(slots, moe.blocks * TT_EP32_TOKEN_BLOCK), tokens, checked);
    }
    return checked;
}

// The sized dispatch and the MoE on all 32 chips, one launch: each chip's planner sizes and starts its transport, then
// places the landed rows on the experts' hubs, which pack and broadcast them (TtEp32PlaceJob, TtEp32HubJob
// tokens_from), once per wave of `waves` (TtEp32SizeJob waves). The host stands in for the routes' all-gather and, once
// a chip's lists are built, for its producers; the chips go together on the first wave. Times are from the go.
DispatchRun run_ep32_sized_dispatch(TtSimApi &api, const EthPorts &ports, const EthGrid &grid, double mhz,
                                    const Ep32MoeShape &shape, uint32_t hot, uint32_t waves) {
    const size_t chips = ports.size();
    if (waves == 0 || waves > TT_EP32_ATTN_WAVES) {
        throw std::runtime_error("sized dispatch: 1 to " + std::to_string(TT_EP32_ATTN_WAVES) + " waves");
    }
    std::vector<DispatchUsers> d;
    for (uint32_t w = 0; w < waves; ++w) {
        d.push_back(dispatch_users(chips, shape.blocks, dispatch_seed + w));
        if (hot != TT_EP32_NO_EXPERT) {
            force_hot_expert(d.back(), hot);
        }
    }
    const XferPlan plan = plan_xfer_a2a(ports, grid, false, combine_plan_bytes, combine_plan_bytes);
    const uint32_t nonce = ep32_nonce(), routes_block = uint32_t(chips) * sizeof(TtEp32Route);
    std::vector<MoeChip> moe;
    std::vector<uint32_t> planners;
    std::vector<Ep32Programs> programs(chips);
    std::vector<MoeWeights> weights;
    // Wave w's routes into block w % 2, which wave w - 2's place job is done with once wave w - 1's lists are built.
    const auto write_routes = [&](size_t chip, uint32_t w) {
        write_tile_bytes(api, chip, planners[chip], dispatch_l1.routes + w % 2u * routes_block, d[w].route.data(),
                         routes_block);
    };
    for (size_t chip = 0; chip < chips; ++chip) {
        const std::vector<TensixWorker> workers = chip_workers(api, chip);
        moe.push_back(plan_moe_chip(workers, {}, {}, shape.groups, shape.blocks));
        moe.back().token_stage = dispatch_token_stage_addr;
        std::vector<uint32_t> taken = moe.back().reader_coords;
        taken.insert(taken.end(), moe.back().hubs.begin(), moe.back().hubs.end());
        planners.push_back(ep32_free_workers(chip, workers, taken, 1u, "the dispatch's planner")[0]);
        const CombineMaps routes{dispatch_l1.routes, 0u, dispatch_l1.maps_count, 1u};
        TtEp32SizeJob size = load_combine_planner(api, chip, planners[chip], planners[chip], plan, chips, routes, nonce,
                                                  0u, TT_XFER_NONE, 0u, TT_ETH_TX_ADDR, dispatch_size_l1(waves), true);
        size.producers = 1u;
        size.waves = waves;
        size.wave_wait_run = 0u;
        size.wave_wait_nonce = nonce;
        for (uint32_t w = 0; w < std::min(waves, 2u); ++w) {
            write_routes(chip, w);
        }
        write_u32(api, open_tile_l1(api, chip, planners[chip], dispatch_l1.maps_count), 1u);
        add_ep32_job(programs[chip], planners[chip], size);
        loop_ep32_job(programs[chip], planners[chip], waves,
                      {ep32_wave_patch(offsetof(TtEp32SizeJob, wave), TT_EP32_PATCH_STEP, 1u),
                       ep32_wave_patch(offsetof(TtEp32SizeJob, routes_addr), TT_EP32_PATCH_PARITY, routes_block),
                       ep32_wave_patch(offsetof(TtEp32SizeJob, go_addr), TT_EP32_PATCH_SET, 0u)},
                      false);
        load_dispatch_place(api, chip, moe[chip], planners[chip], chips, sizeof(TtEp32Route), moe[chip].hubs[0], nonce,
                            waves, routes_block, {}, programs[chip]);
        weights.push_back(moe_weights(shape.blocks * TT_EP32_TOKEN_BLOCK, 2029u + uint32_t(chip)));
        write_moe_strips(api, chip, moe[chip], weights.back(), 0u);
        load_moe_chip(api, chip, moe[chip], weights.back(), nonce, MoeRows{0u, 0u}, 0u, programs[chip]);
        load_ep32_programs(api, chip, programs[chip]);
    }
    load_xfer(api, plan, XferWord{}, nonce);
    release_eth_ends(api, xfer_plan_ends(plan));
    const auto at = std::chrono::steady_clock::now() + std::chrono::milliseconds(100);
    const std::vector<uint32_t> starts = start_ep32_chips(api, programs, mhz, at);
    check_ep32_lead(at, "sized dispatch");
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    std::vector<uint32_t> go(chips);
    std::chrono::steady_clock::time_point go_at;
    for (uint32_t w = 0; w < waves; ++w) {
        for (size_t chip = 0; chip < chips; ++chip) {
            const uint64_t built_at = open_tile_l1(api, chip, planners[chip], dispatch_l1.built);
            while (!read_u32(api, built_at)) {
                if (std::chrono::steady_clock::now() > deadline) {
                    throw std::runtime_error("sized dispatch: chip " + std::to_string(chip) +
                                             " built no lists for wave " + std::to_string(w));
                }
            }
            write_dispatch_size_rows(api, chip, planners[chip], [&](uint32_t u, uint32_t) {
                const std::vector<uint16_t> &row = d[w].rows[chip * TT_EP32_CHIP_USERS + u];
                std::vector<uint32_t> words(combine_row_bytes / 4u);
                std::memcpy(words.data(), row.data(), combine_row_bytes);
                return words;
            });
            write_u32(api, open_tile_l1(api, chip, planners[chip], dispatch_l1.built), 0u);
            write_u32(api, open_tile_l1(api, chip, planners[chip], dispatch_l1.rows_count), 1u);
            if (w + 1u >= 2u && w + 1u < waves) {
                write_routes(chip, w + 1u);
            }
            if (w + 1u < waves) {
                write_u32(api, open_tile_l1(api, chip, planners[chip], dispatch_l1.maps_count), 1u);
            }
        }
        if (w) {
            continue;
        }
        go_at = std::chrono::steady_clock::now() + std::chrono::milliseconds(100);
        for (size_t chip = 0; chip < chips; ++chip) {
            go[chip] = wall_clock_at(api, chip, planners[chip], mhz, go_at);
            write_u32(api, open_tile_l1(api, chip, planners[chip], dispatch_l1.go), go[chip]);
        }
        if (std::chrono::steady_clock::now() > go_at) {
            throw std::runtime_error("sized dispatch: the gos took longer to post than their lead");
        }
    }
    DispatchRun run;
    std::string stuck;
    run.ag_us = xfer_run_us(api, plan, 0u, nonce, eth_end_clocks(api, xfer_plan_ends(plan), chips, mhz, go_at), mhz,
                            deadline, stuck);
    hold_eth_ends(api, xfer_plan_ends(plan));
    for (size_t chip = 0; chip < chips; ++chip) {
        const Ep32Run span = finish_ep32_chip(api, chip, programs[chip], deadline, stuck);
        if (!stuck.empty()) {
            continue;
        }
        const uint32_t place_end =
            compose_last_end(api, chip, {planners[chip]}, programs[chip], TT_EP32_KIND_PLACE, starts[chip]);
        run.pick_us = std::max(run.pick_us, double(place_end - go[chip]) / mhz);
        run.us = std::max(run.us, double(span.end - go[chip]) / mhz);
    }
    if (!stuck.empty()) {
        throw std::runtime_error("sized dispatch: did not finish:" + stuck);
    }
    for (size_t chip = 0; chip < chips; ++chip) {
        run.checked += check_sized_dispatch_chip(api, chip, moe[chip], moe[chip].hubs[0], d, weights[chip], nonce,
                                                 chip == 0 || chip == chips - 1u, false);
    }
    return run;
}

// One chip's roles in the MoE combine: its owner workers, the planner and the spread worker (which its users' rows land
// on), and the MoE on the rest.
struct MoeCombineChip {
    OwnerChip owner;
    uint32_t planner = 0, spread = 0;
    MoeChip moe;
    std::vector<uint32_t> taken; // Every worker above.
};

// The planner, the spread worker and the MoE hubs are none of no_hub, and the planner and the spread worker none of
// no_planner either.
MoeCombineChip plan_moe_combine_chip(size_t chip, const std::vector<TensixWorker> &workers, const Ep32MoeShape &shape,
                                     const std::vector<uint32_t> &no_hub, const std::vector<uint32_t> &no_planner) {
    MoeCombineChip c;
    c.owner = plan_owner_chip(chip, workers);
    std::vector<uint32_t> reserved = c.owner.router_coords;
    const std::vector<uint32_t> norms = owner_norm_workers(c.owner);
    reserved.insert(reserved.end(), norms.begin(), norms.end());
    const auto pick = [&](const std::vector<uint32_t> &off, const std::string &what) {
        std::vector<uint32_t> taken = reserved;
        taken.insert(taken.end(), no_hub.begin(), no_hub.end());
        taken.insert(taken.end(), off.begin(), off.end());
        const uint32_t coord = ep32_free_workers(chip, workers, taken, 1u, what)[0];
        reserved.push_back(coord);
        return coord;
    };
    c.planner = pick(no_planner, "the MoE combine's planner");
    c.spread = pick(no_planner, "the MoE combine's spread worker");
    c.moe = plan_moe_chip(workers, reserved, no_hub, shape.groups, shape.blocks);
    c.taken = reserved;
    c.taken.insert(c.taken.end(), c.moe.reader_coords.begin(), c.moe.reader_coords.end());
    c.taken.insert(c.taken.end(), c.moe.hubs.begin(), c.moe.hubs.end());
    return c;
}

// Each expert's tokens in their map's slot order, an (owner, user) each.
using MoeTokens = std::array<std::vector<std::pair<size_t, uint32_t>>, TT_EP32_CHIP_EXPERTS>;

// Chip `chip`'s MoE weights, each expert's `blocks` blocks holding its tokens' rows.
MoeWeights moe_token_weights(const DispatchUsers &d, size_t chip, uint32_t blocks, const MoeTokens &tokens) {
    const uint32_t slots = blocks * TT_EP32_TOKEN_BLOCK;
    MoeWeights w = moe_weights(slots, 2029u + uint32_t(chip));
    for (uint32_t e = 0; e < TT_EP32_CHIP_EXPERTS; ++e) {
        if (tokens[e].size() > slots) {
            throw std::runtime_error("MoE: chip " + std::to_string(chip) + "'s expert " + std::to_string(e) + " has " +
                                     std::to_string(tokens[e].size()) + " tokens, past " + std::to_string(slots));
        }
        w.rows[e].assign(size_t(slots) * TT_GPT_OSS_DIM, 0u);
        for (size_t t = 0; t < tokens[e].size(); ++t) {
            const std::vector<uint16_t> &row = d.rows[tokens[e][t].first * TT_EP32_CHIP_USERS + tokens[e][t].second];
            std::copy(row.begin(), row.end(), w.rows[e].begin() + t * TT_GPT_OSS_DIM);
        }
        w.input[e] = ep32_pair_input(w.rows[e], slots, TT_EP32_K_TILES);
    }
    return w;
}

// Chip `chip`'s MoE weights, each expert's `blocks` blocks holding its routed pairs in their map's slot order.
MoeWeights moe_combine_weights(const DispatchUsers &d, size_t chip, uint32_t blocks) {
    MoeTokens tokens;
    for (uint32_t e = 0; e < TT_EP32_CHIP_EXPERTS; ++e) {
        for (const auto &[owner, pair] : dispatch_pairs(d, uint32_t(chip) * TT_EP32_CHIP_EXPERTS + e)) {
            tokens[e].push_back({owner, 2u * pair});
            tokens[e].push_back({owner, 2u * pair + 1u});
        }
    }
    return moe_token_weights(d, chip, blocks, tokens);
}

struct MoeCombineRun {
    double us = 0, moe_us = 0, eth_us = 0, spread_us = 0; // The slowest chip's, from the start.
    double ag_us = 0, pick_us = 0;                        // With the dispatch.
    size_t checked = 0;
};

// The owners whose norms are checked against the proxy, whose MoE takes about a second per user: spread over the
// chips.
constexpr size_t moe_combine_checked_owners = 4;

std::vector<size_t> moe_combine_spread_owners(size_t chips) {
    std::vector<size_t> owners;
    for (size_t i = 0; i < moe_combine_checked_owners; ++i) {
        owners.push_back(i * (chips - 1u) / (moe_combine_checked_owners - 1u));
    }
    return owners;
}

// Chip `chip`'s spread job, the owner's choosers' top 4 at combine_top4_addr.
TtEp32SpreadJob combine_spread_job(size_t chip, const MoeCombineChip &cc, size_t chips, uint32_t nonce) {
    TtEp32SpreadJob spread{};
    spread.nonce = nonce;
    spread.kind = TT_EP32_KIND_SPREAD;
    spread.chips = uint32_t(chips);
    spread.chip = uint32_t(chip);
    spread.row_bytes = combine_row_bytes;
    spread.top4_addr = combine_top4_addr;
    spread.land_addr = combine_land_addr;
    spread.stage_addr = combine_spread_stage_addr;
    spread.shard_tiles = TT_EP32_NORM_SHARDS;
    spread.moe_addr = owner_moe_addr;
    spread.top4_count_addr = combine_top4_count_addr;
    spread.choosers = owner_users;
    for (uint32_t p = 0; p < owner_pairs; ++p) {
        spread.shard_rect[p] = owner_norm_rect(cc.owner, p);
    }
    return spread;
}

// Chip `chip`'s owner side of the combine into `programs`: the owner's users' top 4 on the spread worker as its
// choosers would leave them, unless `choosers` run, the spread job `spread`; and each norm shard's combine job, its
// record poisoned, sending sends[p][s] after it.
void load_combine_owner(TtSimApi &api, size_t chip, const MoeCombineChip &cc, const DispatchUsers &d,
                        const OwnerData &od, uint32_t nonce, bool choosers, const OwnerSendLists &sends,
                        const TtEp32SpreadJob &spread, Ep32Programs &programs) {
    std::vector<TtEp32Top4> top4;
    for (uint32_t u = 0; u < owner_users && !choosers; ++u) {
        TtEp32Top4 &t = top4.emplace_back();
        std::copy(std::begin(d.route[chip].expert[u]), std::end(d.route[chip].expert[u]), t.expert);
        std::copy(od.output_weights[u].begin(), od.output_weights[u].end(), t.weight);
    }
    write_tile_bytes(api, chip, cc.spread, combine_top4_addr, top4.data(), top4.size() * sizeof(TtEp32Top4));
    write_u32(api, open_tile_l1(api, chip, cc.spread, combine_top4_count_addr), choosers ? 0u : owner_users);
    const std::vector<uint8_t> poison(owner_moe_bytes, 0xFFu);
    for (uint32_t p = 0; p < owner_pairs; ++p) {
        for (uint32_t s = 0; s < TT_EP32_NORM_SHARDS; ++s) {
            const uint32_t coord = cc.owner.norm_coords[p][s];
            TtEp32NormJob norm = load_owner_norm(api, chip, cc.owner.norm_coords[p], s, od, p, nonce,
                                                 NormInput::combine, owner_pair_addr, programs);
            load_send_lists(api, chip, coord, sends[p][s].sends, sends[p][s].counts, owner_ag8_send_addr,
                            owner_max_sends, owner_max_counts, norm);
            norm.go_addr = sends[p][s].go_addr;
            write_tile_bytes(api, chip, coord, owner_moe_addr, poison.data(), poison.size());
            add_ep32_job(programs, cc.owner.norm_coords[p][s], norm);
        }
    }
    add_ep32_job(programs, cc.spread, spread);
}

// Chip `chip`'s combine after its MoE into `programs`: the planner's job, its maps found as `maps` says, for transfer
// `run` of the ends, the one before's nonce `wait_nonce`, and the owner side (load_combine_owner).
void load_combine_chip(TtSimApi &api, size_t chip, const MoeCombineChip &cc, const XferPlan &plan,
                       const DispatchUsers &d, const CombineMaps &maps, const OwnerData &od, uint32_t nonce,
                       uint32_t run, uint32_t wait_run, uint32_t wait_nonce, bool choosers, const OwnerSendLists &sends,
                       Ep32Programs &programs) {
    const size_t chips = d.route.size();
    TtEp32SizeJob size = load_combine_planner(api, chip, cc.planner, cc.spread, plan, chips, maps, nonce, run, wait_run,
                                              wait_nonce, TT_ETH_TX_ADDR, combine_l1, false);
    size.rows_rect = cc.moe.rect;
    size.rows_tiles = cc.moe.tiles;
    size.producers = uint32_t(cc.moe.reader_coords.size());
    add_ep32_job(programs, cc.planner, size);
    load_combine_owner(api, chip, cc, d, od, nonce, choosers, sends, combine_spread_job(chip, cc, chips, nonce),
                       programs);
}

// Every chip's programs started at host time `at`, its planner's go with them; returns each chip's start.
std::vector<uint32_t> start_moe_combine(TtSimApi &api, const std::vector<MoeCombineChip> &c,
                                        const std::vector<Ep32Programs> &programs, double mhz,
                                        std::chrono::steady_clock::time_point at) {
    std::vector<uint32_t> starts(c.size());
    for (size_t chip = 0; chip < c.size(); ++chip) {
        starts[chip] = wall_clock_at(api, chip, c[chip].planner, mhz, at);
        write_u32(api, open_tile_l1(api, chip, c[chip].planner, combine_go_addr), starts[chip]);
        start_ep32_chip(api, chip, programs[chip], mhz, at);
    }
    return starts;
}

// Every worker's result, held; the slowest chip's MoE, spread and last end into `run`, the workers that never finished
// into `stuck`. The ends are those of `timed`, the launch's last programs.
void finish_moe_combine(TtSimApi &api, const std::vector<MoeCombineChip> &c, const std::vector<Ep32Programs> &programs,
                        const std::vector<Ep32Programs> &timed, const std::vector<uint32_t> &starts, double mhz,
                        std::chrono::steady_clock::time_point deadline, MoeCombineRun &run, std::string &stuck) {
    for (size_t chip = 0; chip < c.size(); ++chip) {
        const Ep32Run span = finish_ep32_chip(api, chip, programs[chip], deadline, stuck);
        if (!stuck.empty()) {
            continue;
        }
        const auto end_us = [&](const std::vector<uint32_t> &coords, uint32_t kind) {
            return double(compose_last_end(api, chip, coords, timed[chip], kind, starts[chip]) - starts[chip]) / mhz;
        };
        run.moe_us = std::max(run.moe_us, end_us(c[chip].moe.reader_coords, TT_EP32_KIND_MOE));
        run.spread_us = std::max(run.spread_us, end_us({c[chip].spread}, TT_EP32_KIND_SPREAD));
        run.us = std::max(run.us, double(span.end - starts[chip]) / mhz);
    }
}

// The proxy's MoE, reduce, residual add and norm of owner `o`'s users, their expert outputs into `od`.
std::array<OwnerUser, owner_users> moe_combine_expected(const DispatchUsers &d, const std::vector<MoeWeights> &weights,
                                                        size_t o, OwnerData &od) {
    std::array<OwnerUser, owner_users> want;
    for (uint32_t u = 0; u < owner_users; ++u) {
        std::vector<uint16_t> hidden(TT_GPT_OSS_DIM);
        for (uint32_t k = 0; k < TT_EP32_TOP_K; ++k) {
            const uint32_t expert = d.route[o].expert[u][k];
            moe_token_expected(weights[expert / TT_EP32_CHIP_EXPERTS], expert % TT_EP32_CHIP_EXPERTS,
                               d.rows[o * TT_EP32_CHIP_USERS + u].data(), hidden.data(),
                               od.outputs[u].data() + k * TT_GPT_OSS_DIM);
        }
        want[u] = owner_combine_expected(od, u, TT_EP32_NORM_SHARDS);
    }
    return want;
}

// moe_combine_expected of each owner in `owners`, the owners in parallel, [chip].
std::vector<std::array<OwnerUser, owner_users>> moe_combine_owners(const DispatchUsers &d,
                                                                   const std::vector<MoeWeights> &weights,
                                                                   const std::vector<size_t> &owners,
                                                                   std::vector<OwnerData> &od) {
    std::vector<std::array<OwnerUser, owner_users>> want(od.size());
    host_parallel(owners.size(),
                  [&](size_t i) { want[owners[i]] = moe_combine_expected(d, weights, owners[i], od[owners[i]]); });
    return want;
}

// The residuals and norms of the owners in `checked_owners` against the proxy's MoE, reduce, residual add and norm;
// returns how many values.
size_t check_moe_combine(TtSimApi &api, const std::vector<MoeCombineChip> &c, const DispatchUsers &d,
                         const std::vector<MoeWeights> &weights, std::vector<OwnerData> &owners,
                         const std::vector<size_t> &checked_owners) {
    size_t checked = 0;
    const std::vector<std::array<OwnerUser, owner_users>> want = moe_combine_owners(d, weights, checked_owners, owners);
    for (size_t o : checked_owners) {
        for (uint32_t p = 0; p < owner_pairs; ++p) {
            check_owner_norm(api, o, c[o].owner.norm_coords[p], want[o], p, TT_EP32_NORM_RESIDUAL, true,
                             owner_pair_addr, "MoE combine");
            checked += 2u * 2u * TT_GPT_OSS_DIM;
        }
    }
    return checked;
}

// The MoE and the whole combine on every chip, one launch: each chip's expert blocks and maps as the dispatch leaves
// them, each owner's top 4 on its spread worker as its choosers would leave it.
MoeCombineRun run_ep32_moe_combine(TtSimApi &api, const EthPorts &ports, const EthGrid &grid, double mhz,
                                   const Ep32MoeShape &shape) {
    const size_t chips = ports.size();
    if (chips > TT_EP32_CHIPS || chips < moe_combine_checked_owners) {
        throw std::runtime_error("MoE combine bench: " + std::to_string(moe_combine_checked_owners) + " to 32 chips");
    }
    const DispatchUsers d = dispatch_users(chips, shape.blocks, dispatch_seed);
    const XferPlan plan = plan_xfer_a2a(ports, grid, false, combine_plan_bytes, combine_plan_bytes);
    const uint32_t nonce = ep32_nonce();
    std::vector<MoeCombineChip> c;
    std::vector<MoeWeights> weights;
    std::vector<OwnerData> owners;
    std::vector<Ep32Programs> programs(chips);
    for (size_t chip = 0; chip < chips; ++chip) {
        c.push_back(plan_moe_combine_chip(chip, chip_workers(api, chip), shape, {}, {}));
        const MoeCombineChip &cc = c.back();
        weights.push_back(moe_combine_weights(d, chip, shape.blocks));
        write_moe_strips(api, chip, cc.moe, weights.back(), 0u);
        load_moe_chip(api, chip, cc.moe, weights.back(), nonce, MoeRows{cc.planner, combine_rows_count_addr}, 0u,
                      programs[chip]);
        std::array<uint32_t, TT_EP32_CHIP_EXPERTS> pairs;
        for (uint32_t e = 0; e < TT_EP32_CHIP_EXPERTS; ++e) {
            pairs[e] = uint32_t(dispatch_pairs(d, uint32_t(chip) * TT_EP32_CHIP_EXPERTS + e).size());
        }
        write_moe_inputs(api, chip, cc.moe, weights.back(), pairs, nonce);
        owners.push_back(owner_data(3001u + uint32_t(chip)));
        const CombineMaps maps = write_combine_maps(api, chip, cc.planner, d, nonce);
        load_combine_chip(api, chip, cc, plan, d, maps, owners.back(), nonce, 0u, TT_XFER_NONE, 0u, false, {},
                          programs[chip]);
        load_ep32_programs(api, chip, programs[chip]);
    }
    load_xfer(api, plan, XferWord{}, nonce);
    release_eth_ends(api, xfer_plan_ends(plan));
    const auto at = std::chrono::steady_clock::now() + std::chrono::milliseconds(100);
    const std::vector<uint32_t> starts = start_moe_combine(api, c, programs, mhz, at);
    check_ep32_lead(at, "MoE combine");
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    MoeCombineRun run;
    std::string stuck;
    finish_moe_combine(api, c, programs, programs, starts, mhz, deadline, run, stuck);
    run.eth_us =
        finish_combine_ends(api, plan, nonce, eth_end_clocks(api, xfer_plan_ends(plan), chips, mhz, at), mhz, deadline);
    if (!stuck.empty()) {
        throw std::runtime_error("MoE combine: did not finish:" + stuck);
    }
    run.checked = check_moe_combine(api, c, d, weights, owners, moe_combine_spread_owners(chips));
    return run;
}

// Every owner chip's data, the proxy's owner phase on it, and its outputs as the dispatch's users.
struct MoeLayerUsers {
    std::vector<OwnerData> owners;
    std::vector<std::array<OwnerUser, owner_users>> want;
    DispatchUsers d;
};

// The proxy's owner phase on `owners` and its outputs as the dispatch's users.
MoeLayerUsers moe_layer_users_all(std::vector<OwnerData> owners) {
    MoeLayerUsers l;
    l.owners = std::move(owners);
    l.d.route.assign(l.owners.size(), TtEp32Route{});
    for (size_t chip = 0; chip < l.owners.size(); ++chip) {
        l.want.emplace_back();
        for (uint32_t u = 0; u < owner_users; ++u) {
            OwnerUser &e = l.want.back()[u];
            e = owner_expected(l.owners[chip], u, TT_EP32_NORM_SHARDS);
            std::vector<uint16_t> row;
            for (float x : e.normed) {
                row.push_back(fp32_to_bf16(x));
            }
            l.d.rows.push_back(std::move(row));
            std::copy(e.top4.begin(), e.top4.end(), l.d.route[chip].expert[u]);
        }
    }
    return l;
}

// The experts that the users of `chips` route more pairs to than `blocks` blocks hold.
size_t expert_spills(const DispatchUsers &d, const std::vector<size_t> &chips, uint32_t blocks) {
    size_t spills = 0;
    for (uint32_t e = 0; e < TT_EP32_EXPERTS; ++e) {
        const std::vector<std::pair<size_t, uint32_t>> pairs = dispatch_pairs(d, e);
        const size_t routed = size_t(
            std::count_if(pairs.begin(), pairs.end(), [&](const auto &p) { return ep32_holds(chips, p.first); }));
        spills += routed > blocks * TT_EP32_TOKEN_BLOCK / 2u;
    }
    return spills;
}

// moe_layer_users_all, unless the routing gives an expert more pairs than its `blocks` blocks hold.
std::optional<MoeLayerUsers> moe_layer_users_of(std::vector<OwnerData> owners, uint32_t blocks) {
    MoeLayerUsers l = moe_layer_users_all(std::move(owners));
    std::vector<size_t> chips(l.owners.size());
    std::iota(chips.begin(), chips.end(), size_t(0));
    if (expert_spills(l.d, chips, blocks)) {
        return std::nullopt;
    }
    return l;
}

// moe_layer_users_of on owner data drawn from `seed`, 32 seeds on per draw, up to 100 draws.
MoeLayerUsers moe_layer_users(size_t chips, uint32_t blocks, uint32_t seed) {
    for (uint32_t attempt = 0; attempt < 100u; ++attempt) {
        std::vector<OwnerData> owners;
        for (size_t chip = 0; chip < chips; ++chip) {
            owners.push_back(owner_data(seed + attempt * 32u + uint32_t(chip)));
        }
        if (std::optional<MoeLayerUsers> l = moe_layer_users_of(std::move(owners), blocks)) {
            return *l;
        }
    }
    throw std::runtime_error("MoE layer bench: no owner data in 100 draws routes every expert at most " +
                             std::to_string(blocks * TT_EP32_TOKEN_BLOCK / 2u) + " pairs");
}

// Chip `chip`'s norm workers' sends: each pair's shard 0 its normed pair and each chooser its user's experts into the
// dispatch's own slots and picker, the choosers also their top 4 to the spread worker. Sets the own pieces' producers;
// returns the picker's.
OwnerSendLists moe_layer_sends(XferPlan &dispatch, size_t chip, const std::array<uint32_t, dispatch_pickers> &pickers,
                               uint32_t spread, uint32_t &own_producers) {
    const DispatchOwn own = dispatch_own(
        dispatch, chip, pickers[chip % dispatch_pickers],
        dispatch_message_addr + uint32_t(chip / dispatch_pickers) * TT_EP32_DISPATCH_BYTES, dispatch_own_count_addr);
    OwnerSendLists sends;
    for (uint32_t p = 0; p < owner_pairs; ++p) {
        dispatch_produce(own, p * TT_EP32_PAIR_BYTES, TT_EP32_PAIR_BYTES, owner_pair_addr, sends[p][0]);
    }
    for (uint32_t u = 0; u < owner_users; ++u) {
        OwnerSends &chooser = sends[u / 2u][u % 2u];
        constexpr uint32_t row = sizeof(TtEp32Route::expert[0]);
        dispatch_produce(own, TT_EP32_ROUTE_OFFSET + u * row, row, owner_top4_addr, chooser);
        spread_top4(chooser, spread, u);
    }
    dispatch_count_producers(dispatch, own, sends);
    own_producers = owner_count_hits(sends, own.picker, dispatch_own_count_addr);
    return sends;
}

// The MoE layer's profile of one phase to stdout (run_ep32_layer's `trace`), the transfers' traced in their runs.
void print_moe_layer_trace(TtSimApi &api, uint32_t trace, const XferPlan &dispatch, const XferPlan &combine,
                           const DispatchUsers &d, const std::vector<MoeCombineChip> &c,
                           const std::vector<Ep32Programs> &programs, const std::vector<uint32_t> &starts,
                           const std::vector<uint32_t> &end_starts, double mhz) {
    // A sized all-to-all's pieces with rows (TtEp32SizeJob).
    const auto sized = [&](const XferPlan &plan, bool to_experts, const char *what) {
        const std::vector<uint32_t> counts = ep32_size_counts(d, to_experts);
        const size_t chips = c.size();
        std::printf("%s (sized all-to-all), from the common start:\n", what);
        print_xfer_profile(plan, read_xfer_profile(api, plan, end_starts, mhz, [&](const XferPiece &piece) {
                               return counts[piece.source * chips + piece.dest] > 0u;
                           }));
    };
    if (trace == 0u) {
        sized(dispatch, true, "dispatch");
    }
    if (trace == 1u) {
        sized(combine, false, "combine");
    }
    if (trace == 2u) {
        std::vector<std::vector<uint32_t>> readers;
        for (const MoeCombineChip &cc : c) {
            readers.push_back(cc.moe.reader_coords);
        }
        print_moe_profile(api, readers, programs, starts, mhz);
    }
}

// `repeats` launches of `launch(seed, checked_owners)`: one checking the spread owners, or past one, each with new
// users and routing (moe_layer_users draws up to 100 seeds 32 apart) checking one owner in turn; the slowest is kept.
template<typename F> MoeCombineRun moe_layer_launches(size_t chips, uint32_t repeats, F launch) {
    if (repeats == 0) {
        throw std::runtime_error("MoE layer bench: at least one launch");
    }
    if (repeats == 1u) {
        return launch(5003u, moe_combine_spread_owners(chips));
    }
    MoeCombineRun slowest;
    for (uint32_t r = 0; r < repeats; ++r) {
        const MoeCombineRun run = launch(5003u + r * 3200u, {size_t(r) % chips});
        const size_t checked = slowest.checked + run.checked;
        if (run.us > slowest.us) {
            slowest = run;
        }
        slowest.checked = checked;
    }
    return slowest;
}

// The owner phase, the sized dispatch, the MoE and the combine on every chip, one launch: each owner's norm workers
// send its users' rows by the dispatch planner's row table and its choosers the routes and the top 4; the place job
// puts each token on its expert's hub, and the combine's norm takes the owner phase's residual. The O partials are the
// host's. `trace` profiles one phase to stdout: 0 the dispatch's transfer, 1 the combine's, 2 the MoE readers,
// TT_XFER_NONE none. With `repeats` above 1 the strips stay in DRAM and each launch draws new users; the slowest launch
// is returned.
MoeCombineRun run_ep32_layer(TtSimApi &api, const EthPorts &ports, const EthGrid &grid, double mhz,
                             const Ep32MoeShape &shape, uint32_t trace, uint32_t repeats) {
    const size_t chips = ports.size();
    if (chips * TT_EP32_CHIP_EXPERTS != TT_EP32_EXPERTS) {
        throw std::runtime_error("MoE layer bench: the routers choose among " + std::to_string(TT_EP32_EXPERTS) +
                                 " experts, so " + std::to_string(TT_EP32_EXPERTS / TT_EP32_CHIP_EXPERTS) + " chips");
    }
    std::vector<MoeCombineChip> c;
    std::vector<uint32_t> planners;
    for (size_t chip = 0; chip < chips; ++chip) {
        const std::vector<TensixWorker> workers = chip_workers(api, chip);
        c.push_back(plan_moe_combine_chip(chip, workers, shape, {}, {}));
        c.back().moe.token_stage = dispatch_token_stage_addr;
        planners.push_back(ep32_free_workers(chip, workers, c.back().taken, 1u, "the dispatch's planner")[0]);
    }
    XferPlan routes = plan_dispatch_routes(ports, grid, planners);
    const XferPlan dispatch = plan_xfer_a2a(ports, grid, false, combine_plan_bytes, combine_plan_bytes);
    const XferPlan combine = plan_xfer_a2a(ports, grid, false, combine_plan_bytes, combine_plan_bytes);
    std::vector<OwnerSendLists> sends(chips);
    std::vector<uint32_t> route_producers(chips);
    std::vector<MoeWeights> weights;
    for (size_t chip = 0; chip < chips; ++chip) {
        sends[chip] = sized_layer_sends(routes, chip, planners[chip], c[chip].spread, route_producers[chip]);
        weights.push_back(moe_weights(TT_EP32_TOKEN_BLOCK, 2029u + uint32_t(chip)));
        write_moe_strips(api, chip, c[chip].moe, weights.back(), 0u);
    }
    // One launch on the strips in place, its users drawn from `seed`, checking the owners in `checked_owners`.
    const auto launch = [&](uint32_t seed, const std::vector<size_t> &checked_owners) {
        MoeLayerUsers l = moe_layer_users(chips, shape.blocks, seed);
        // The combine's tags are the jobs' nonce plus a piece (TtEp32SizeJob), so the dispatch's differ in the top bit
        // and the routes' in bit 29, and none passes for another in a slot both use. The owner phase's own nonce, as
        // its norm workers' next job, the combine's norm, exchanges its sums in place.
        const uint32_t nonce = ep32_nonce(), dispatch_nonce = nonce ^ 0x80000000u, owner_nonce = nonce ^ 0x40000000u;
        const uint32_t routes_nonce = nonce ^ 0x20000000u;
        const CombineMaps maps{dispatch_routes_addr, dispatch_map_addr, dispatch_map_count_addr, 1u};
        std::vector<Ep32Programs> programs(chips);
        for (size_t chip = 0; chip < chips; ++chip) {
            const MoeCombineChip &cc = c[chip];
            load_sized_dispatch_planner(api, chip, cc.moe, planners[chip], dispatch, route_producers[chip],
                                        dispatch_nonce, dispatch_nonce, 1u, 0u, routes_nonce, 1u, programs[chip]);
            load_dispatch_place(api, chip, cc.moe, planners[chip], chips, dispatch_route_message, cc.planner, nonce, 1u,
                                0u, {}, programs[chip]);
            load_moe_chip(api, chip, cc.moe, weights[chip], nonce, MoeRows{cc.planner, combine_rows_count_addr}, 0u,
                          programs[chip]);
            for (auto &pair : sends[chip]) {
                for (OwnerSends &shard : pair) {
                    shard.rows_nonce = dispatch_nonce;
                }
            }
            load_owner_chip(api, cc.owner, std::span(&l.owners[chip], 1u), owner_nonce, 0u, {}, sends[chip],
                            programs[chip]);
            load_combine_chip(api, chip, cc, combine, l.d, maps, l.owners[chip], nonce, 2u, 1u, dispatch_nonce, true,
                              {}, programs[chip]);
            load_ep32_programs(api, chip, programs[chip]);
        }
        // The owner phase writes the routes' own pieces.
        const XferWord zero = [](const XferPiece &, uint32_t) { return 0u; };
        const std::vector<XferRun> runs{{&routes, zero, routes_nonce},
                                        {&dispatch, XferWord{}, dispatch_nonce, trace == 0u},
                                        {&combine, XferWord{}, nonce, trace == 1u}};
        load_xfers(api, runs, TtXferLoop{1u, 0u, uint32_t(runs.size()), 0u, 1u, 0u, 0u, 0u, 0u});
        const std::vector<EthEnd> ends = xfer_launch_ends(runs);
        release_eth_ends(api, ends);
        const auto at = std::chrono::steady_clock::now() + std::chrono::milliseconds(100);
        const std::vector<uint32_t> starts = start_moe_combine(api, c, programs, mhz, at);
        const std::vector<uint32_t> end_starts = post_xfer_starts(api, runs, c.size(), mhz, at);
        check_ep32_lead(at, "MoE layer");
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        MoeCombineRun run;
        std::string stuck;
        finish_moe_combine(api, c, programs, programs, starts, mhz, deadline, run, stuck);
        run.ag_us = xfer_run_us(api, dispatch, 1u, dispatch_nonce, end_starts, mhz, deadline, stuck);
        run.eth_us = xfer_run_us(api, combine, 2u, nonce, end_starts, mhz, deadline, stuck);
        hold_eth_ends(api, ends);
        if (!stuck.empty()) {
            throw std::runtime_error("MoE layer: did not finish:" + stuck);
        }
        for (size_t chip = 0; chip < chips; ++chip) {
            run.pick_us = std::max(run.pick_us, double(compose_last_end(api, chip, {planners[chip]}, programs[chip],
                                                                        TT_EP32_KIND_PLACE, starts[chip]) -
                                                       starts[chip]) /
                                                    mhz);
        }
        print_moe_layer_trace(api, trace, dispatch, combine, l.d, c, programs, starts, end_starts, mhz);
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

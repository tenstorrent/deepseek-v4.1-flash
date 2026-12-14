// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Dispatch and the MoE on all 32 chips in one launch: every owner chip's message, its 4 users'
// normed pairs and their top 4 (TT_EP32_DISPATCH_BYTES), goes to every chip over the transfer engine's AG32, landing
// on 8 pick workers; each picks the pairs routed to its chip's experts into their blocks on the experts' hubs
// (TtEp32PickJob), each hub broadcasts its block once all 8 have picked, and the MoE runs as alone. The host
// writes each owner's message in its ETH tiles, standing in for the owner phase. Included by tt_backend.cpp after
// tt_ep32_compose.cpp.

constexpr uint32_t dispatch_pickers = 8u;
constexpr uint32_t dispatch_piece_bytes = TT_EP32_DISPATCH_BYTES / TT_EP32_DISPATCH_PIECES;
// A hub's slot counters, the tokens' map and the pickers' arrival counters, after the MoE's flags, and on the map
// worker the routes and the pickers' count.
constexpr uint32_t dispatch_slot_addr = moe_input_ready_addr + moe_ready_bytes;
constexpr uint32_t dispatch_map_addr = dispatch_slot_addr + TT_EP32_CHIP_EXPERTS * TT_EP32_FLAG_STRIDE;
constexpr uint32_t dispatch_done_addr =
    dispatch_map_addr + TT_EP32_CHIP_EXPERTS * TT_EP32_EXPERT_ROWS * sizeof(TtEp32MapEntry);
constexpr uint32_t dispatch_routes_addr = dispatch_done_addr + TT_EP32_CHIP_EXPERTS * TT_EP32_FLAG_STRIDE;
constexpr uint32_t dispatch_map_count_addr = dispatch_routes_addr + TT_EP32_CHIPS * sizeof(TtEp32Route);
constexpr uint32_t dispatch_own_count_addr = dispatch_map_count_addr + TT_EP32_FLAG_STRIDE;
constexpr uint32_t dispatch_counters_end = dispatch_own_count_addr + TT_EP32_FLAG_STRIDE;
// A picker's messages, in the L1 that MoE readers keep their strips in, which pickers do not, and its stage after the
// counters.
constexpr uint32_t dispatch_message_addr = TT_EP32_IMAGE_END;
constexpr uint32_t dispatch_messages = TT_EP32_PICK_MESSAGES;
static_assert(dispatch_pickers * dispatch_messages == TT_EP32_CHIPS);
constexpr uint32_t dispatch_message_end = dispatch_message_addr + dispatch_messages * TT_EP32_DISPATCH_BYTES;
constexpr uint32_t dispatch_stage_addr = dispatch_counters_end;
constexpr uint32_t dispatch_stage_end =
    dispatch_stage_addr +
    (TT_EP32_CHIP_EXPERTS + 2u * dispatch_messages * TT_EP32_PAIRS * TT_EP32_CHIP_EXPERTS) * TT_EP32_FLAG_STRIDE;
static_assert(dispatch_slot_addr < dispatch_counters_end && dispatch_stage_end <= TT_EP32_OUTPUT_END);
static_assert(dispatch_message_end <= TT_EP32_ROWS_ADDR);

// The step's users: each owner chip's 4 users' normed x and their top 4, no expert taking more pairs than its blocks
// hold.
struct DispatchUsers {
    std::vector<std::vector<uint16_t>> rows; // Per user, 2880 bf16.
    std::vector<TtEp32Route> route;          // Per owner chip.
};

// The owner pairs routed to `expert`, in (source, pair) order.
std::vector<std::pair<size_t, uint32_t>> dispatch_pairs(const DispatchUsers &d, uint32_t expert) {
    std::vector<std::pair<size_t, uint32_t>> pairs;
    for (size_t source = 0; source < d.route.size(); ++source) {
        for (uint32_t pair = 0; pair < TT_EP32_PAIRS; ++pair) {
            bool routed = false;
            for (uint32_t u = 2u * pair; u < 2u * pair + 2u; ++u) {
                routed |=
                    std::count(std::begin(d.route[source].expert[u]), std::end(d.route[source].expert[u]), expert) > 0;
            }
            if (routed) {
                pairs.push_back({source, pair});
            }
        }
    }
    return pairs;
}

// The benches' users, drawn from this seed (a wave w of them from dispatch_seed + w).
constexpr uint32_t dispatch_seed = 4099u;

DispatchUsers dispatch_users(size_t chips, uint32_t blocks, uint32_t seed) {
    const uint32_t capacity = blocks * TT_EP32_TOKEN_BLOCK / 2u;
    std::mt19937 random(seed);
    Ep32Normal normal(random, 1.0f);
    DispatchUsers d;
    d.rows.resize(chips * TT_EP32_CHIP_USERS);
    for (std::vector<uint16_t> &row : d.rows) {
        row.resize(TT_GPT_OSS_DIM);
        for (uint16_t &x : row) {
            x = fp32_to_bf16(normal());
        }
    }
    const uint32_t experts = uint32_t(chips) * TT_EP32_CHIP_EXPERTS;
    for (int attempt = 0; attempt < 100; ++attempt) {
        d.route.assign(chips, TtEp32Route{});
        for (TtEp32Route &r : d.route) {
            for (auto &user : r.expert) {
                std::vector<uint32_t> all(experts);
                std::iota(all.begin(), all.end(), 0u);
                std::shuffle(all.begin(), all.end(), random);
                std::copy_n(all.begin(), TT_EP32_TOP_K, std::begin(user));
            }
        }
        bool fits = true;
        for (uint32_t e = 0; e < experts && fits; ++e) {
            fits = dispatch_pairs(d, e).size() <= capacity;
        }
        if (fits) {
            return d;
        }
    }
    throw std::runtime_error("dispatch bench: no routing in 100 draws leaves every expert at most " +
                             std::to_string(capacity) + " pairs");
}

// Owner chip `source`'s message, as words.
std::vector<uint32_t> dispatch_message(const DispatchUsers &d, size_t source) {
    std::vector<uint16_t> rows;
    for (uint32_t u = 0; u < TT_EP32_CHIP_USERS; ++u) {
        const std::vector<uint16_t> &row = d.rows[source * TT_EP32_CHIP_USERS + u];
        rows.insert(rows.end(), row.begin(), row.end());
    }
    const std::vector<uint16_t> pairs = ep32_pair_input(rows, TT_EP32_CHIP_USERS, TT_EP32_K_TILES);
    std::vector<uint32_t> words(TT_EP32_DISPATCH_BYTES / 4u);
    std::memcpy(words.data(), pairs.data(), TT_EP32_ROUTE_OFFSET);
    std::memcpy(words.data() + TT_EP32_ROUTE_OFFSET / 4u, &d.route[source], sizeof(TtEp32Route));
    return words;
}

struct DispatchChip {
    std::vector<TensixWorker> workers;
    MoeChip moe;
    std::array<uint32_t, dispatch_pickers> pickers{};
};

// The first dispatch_pickers workers not `taken`.
std::array<uint32_t, dispatch_pickers> dispatch_picker_coords(size_t chip, const std::vector<TensixWorker> &workers,
                                                              const std::vector<uint32_t> &taken) {
    const std::vector<uint32_t> free =
        ep32_free_workers(chip, workers, taken, dispatch_pickers, "the dispatch's pickers");
    std::array<uint32_t, dispatch_pickers> pickers{};
    std::copy(free.begin(), free.end(), pickers.begin());
    return pickers;
}

DispatchChip plan_dispatch_chip(TtSimApi &api, size_t chip, const Ep32MoeShape &shape) {
    DispatchChip c;
    c.workers = chip_workers(api, chip);
    c.moe = plan_moe_chip(c.workers, {}, {}, shape.groups, shape.blocks);
    std::vector<uint32_t> taken = c.moe.reader_coords;
    taken.insert(taken.end(), c.moe.hubs.begin(), c.moe.hubs.end());
    c.pickers = dispatch_picker_coords(chip, c.workers, taken);
    return c;
}

// AG32 of every owner's message, landing on chip c's pickers[c], source s's on picker s % dispatch_pickers.
XferPlan plan_dispatch(const EthPorts &ports, const EthGrid &grid,
                       const std::vector<std::array<uint32_t, dispatch_pickers>> &pickers) {
    const size_t chips = ports.size();
    if (chips > dispatch_pickers * dispatch_messages) {
        throw std::runtime_error("dispatch: " + std::to_string(chips) + " chips' messages do not fit " +
                                 std::to_string(dispatch_pickers) + " pickers");
    }
    const auto landing = [&](size_t chip, size_t source) {
        return std::pair<uint32_t, uint32_t>{pickers[chip][source % dispatch_pickers],
                                             dispatch_message_addr +
                                                 uint32_t(source / dispatch_pickers) * TT_EP32_DISPATCH_BYTES};
    };
    return plan_xfer_ag_grid(ports, grid, TT_EP32_DISPATCH_BYTES, dispatch_piece_bytes, landing);
}

// Chip `chip`'s dispatch into `programs`: each hub's job for its expert's block, the readers' input flags down, and
// each picker's job for its messages, the others armed and the owner's own in place as the owner phase leaves it, or
// with own_producers, its producers' to write and count; the maps, routes and the pickers' count go to map_coord.
void load_dispatch_chip(TtSimApi &api, size_t chip, const MoeChip &moe,
                        const std::array<uint32_t, dispatch_pickers> &pickers, uint32_t map_coord,
                        const std::vector<std::vector<uint32_t>> &messages, uint32_t own_producers, uint32_t nonce,
                        Ep32Programs &programs) {
    const size_t chips = messages.size();
    const std::vector<uint8_t> zeros(dispatch_counters_end - dispatch_slot_addr);
    for (uint32_t e = 0; e < TT_EP32_CHIP_EXPERTS; ++e) {
        hold_ep32_worker(api, chip, moe.hubs[e]);
        write_tile_bytes(api, chip, moe.hubs[e], dispatch_slot_addr, zeros.data(), zeros.size());
        TtEp32HubJob job{};
        job.nonce = nonce;
        job.kind = TT_EP32_KIND_HUB;
        job.count = dispatch_pickers;
        job.count_addr = dispatch_done_addr + e * TT_EP32_FLAG_STRIDE;
        job.data_addr = moe_input_addr + moe_slot_offset(moe, e);
        job.dst_addr = job.data_addr;
        job.bytes = TT_EP32_PAIR_BYTES;
        job.units_addr = dispatch_slot_addr + e * TT_EP32_FLAG_STRIDE;
        job.max_units = moe.blocks * TT_EP32_TOKEN_BLOCK / 2u;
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
    write_u32(api, open_tile_l1(api, chip, map_coord, dispatch_map_count_addr), 0u);
    const std::vector<uint32_t> no_flags(moe_ready_bytes / sizeof(uint32_t), 0u);
    for (uint32_t coord : moe.reader_coords) {
        write_tile_bytes(api, chip, coord, moe_input_ready_addr, no_flags.data(), moe_ready_bytes);
    }
    for (uint32_t p = 0; p < dispatch_pickers; ++p) {
        const uint32_t coord = pickers[p];
        hold_ep32_worker(api, chip, coord);
        TtEp32PickJob job{};
        job.nonce = nonce;
        job.kind = TT_EP32_KIND_PICK;
        job.message_addr = dispatch_message_addr;
        job.message_bytes = TT_EP32_DISPATCH_BYTES;
        job.own_message = TT_XFER_NONE;
        for (size_t source = p; source < chips; source += dispatch_pickers) {
            const uint32_t m = job.messages++;
            job.source[m] = uint32_t(source);
            const uint32_t at = dispatch_message_addr + m * TT_EP32_DISPATCH_BYTES;
            if (source == chip && own_producers) {
                job.own_message = m;
                job.own_count_addr = dispatch_own_count_addr;
                job.own_count = own_producers;
                write_u32(api, open_tile_l1(api, chip, coord, dispatch_own_count_addr), 0u);
                continue;
            }
            if (source == chip) {
                write_tile_bytes(api, chip, coord, at, messages[source].data(), TT_EP32_DISPATCH_BYTES);
                continue;
            }
            for (uint32_t piece = 1; piece <= TT_EP32_DISPATCH_PIECES; ++piece) {
                arm_landing(api, chip, coord, at + piece * dispatch_piece_bytes);
            }
        }
        job.first_expert = uint32_t(chip) * TT_EP32_CHIP_EXPERTS;
        std::copy(moe.hubs.begin(), moe.hubs.end(), job.hub);
        job.slot_addr = dispatch_slot_addr;
        job.map_coord = map_coord;
        job.map_addr = dispatch_map_addr;
        job.routes_addr = dispatch_routes_addr;
        job.map_count_addr = dispatch_map_count_addr;
        job.done_addr = dispatch_done_addr;
        job.expert_pairs = moe.blocks * TT_EP32_TOKEN_BLOCK / 2u;
        for (uint32_t e = 0; e < TT_EP32_CHIP_EXPERTS; ++e) {
            job.block_addr[e] = moe_input_addr + moe_slot_offset(moe, e);
            job.spill_coord[e] = moe.spill_coord[e];
            job.spill_addr[e] = moe_spill_at(e);
        }
        job.stage_addr = dispatch_stage_addr;
        add_ep32_job(programs, coord, job);
    }
}

// Where an owner's message goes from its producers: its own pieces' slots in its ETH tiles, and its own landing at
// message_addr on `picker`, whose arrivals count at count_addr there.
struct DispatchOwn {
    std::vector<XferOwnSlot> slots;
    uint32_t picker, message_addr, count_addr;
};

DispatchOwn dispatch_own(const XferPlan &plan, size_t chip, uint32_t picker, uint32_t message_addr,
                         uint32_t count_addr) {
    return {xfer_own_slots(plan, chip), picker, message_addr, count_addr};
}

// A producer's writes of message bytes [offset, offset + bytes), from `src` in its L1, to every own slot holding them
// and to the picker, and its counts on each, once.
void dispatch_produce(const DispatchOwn &own, uint32_t offset, uint32_t bytes, uint32_t src, OwnerSends &out) {
    const auto count = [&](TtEp32Count c) {
        const bool found = std::any_of(out.counts.begin(), out.counts.end(),
                                       [&](const TtEp32Count &x) { return x.coord == c.coord && x.addr == c.addr; });
        if (!found) {
            out.counts.push_back(c);
        }
    };
    for (const XferOwnSlot &slot : own.slots) {
        const uint32_t first = std::max(offset, slot.offset), end = std::min(offset + bytes, slot.offset + slot.bytes);
        if (first >= end) {
            continue;
        }
        out.sends.push_back({src + (first - offset), slot.coord, slot.addr + (first - slot.offset), end - first});
        count({slot.coord, slot.addr + slot.bytes});
    }
    out.sends.push_back({src, own.picker, own.message_addr + offset, bytes});
    count({own.picker, own.count_addr});
}

// The counts in `sends` that land at `addr` on `coord`.
uint32_t owner_count_hits(const OwnerSendLists &sends, uint32_t coord, uint32_t addr) {
    uint32_t hits = 0;
    for (const auto &pair : sends) {
        for (const OwnerSends &worker : pair) {
            hits += uint32_t(std::count_if(worker.counts.begin(), worker.counts.end(),
                                           [&](const TtEp32Count &c) { return c.coord == coord && c.addr == addr; }));
        }
    }
    return hits;
}

// Each own piece's producers: the norm workers whose counts land on its first tail line.
void dispatch_count_producers(XferPlan &plan, const DispatchOwn &own, const OwnerSendLists &sends) {
    for (const XferOwnSlot &slot : own.slots) {
        const uint32_t producers = owner_count_hits(sends, slot.coord, slot.addr + slot.bytes);
        if (!producers) {
            throw std::runtime_error("dispatch: no producer writes piece " + std::to_string(slot.piece));
        }
        plan.pieces[slot.piece].producers = producers;
    }
}

struct DispatchRun {
    double us = 0, ag_us = 0, pick_us = 0; // The slowest chip's, from the start.
    size_t checked = 0;
};

// Every chip's experts' blocks on its first reader, and the maps, every owner's routes and the pickers' count on its
// first hub, against the routing; the MoE outputs against the proxy on `full` chips.
size_t check_dispatch_chip(TtSimApi &api, size_t chip, const DispatchChip &c, const DispatchUsers &d,
                           const MoeWeights &w, uint32_t nonce, bool full) {
    size_t checked = 0;
    const uint32_t map = c.moe.hubs[0];
    std::vector<TtEp32Route> routes(d.route.size());
    read_tile_bytes(api, chip, map, dispatch_routes_addr, routes.data(), routes.size() * sizeof(TtEp32Route));
    if (std::memcmp(routes.data(), d.route.data(), routes.size() * sizeof(TtEp32Route)) ||
        read_u32(api, open_tile_l1(api, chip, map, dispatch_map_count_addr)) != dispatch_pickers) {
        throw std::runtime_error("dispatch: chip " + std::to_string(chip) +
                                 " has other routes or counts than the "
                                 "pickers'");
    }
    checked += routes.size() * sizeof(TtEp32Route) / 4u;
    MoeWeights slots = w;
    std::array<uint32_t, TT_EP32_CHIP_EXPERTS> tokens{};
    for (uint32_t e = 0; e < TT_EP32_CHIP_EXPERTS; ++e) {
        const uint32_t expert = uint32_t(chip) * TT_EP32_CHIP_EXPERTS + e;
        std::vector<std::pair<size_t, uint32_t>> want = dispatch_pairs(d, expert);
        const uint32_t count =
            read_u32(api, open_tile_l1(api, chip, moe_group_reader(c.moe, e),
                                       moe_input_ready_addr + c.moe.slot[e] * TT_EP32_FLAG_STRIDE + 4u));
        if (count != want.size()) {
            throw std::runtime_error("dispatch: chip " + std::to_string(chip) + " expert " + std::to_string(e) +
                                     " took " + std::to_string(count) + " pairs, the routing has " +
                                     std::to_string(want.size()));
        }
        std::vector<std::pair<size_t, uint32_t>> got;
        slots.rows[e].assign(size_t(c.moe.blocks) * TT_EP32_TOKEN_BLOCK * TT_GPT_OSS_DIM, 0u);
        std::vector<uint16_t> block(TT_EP32_PAIR_BYTES / sizeof(uint16_t));
        for (uint32_t slot = 0; slot < count; ++slot) {
            TtEp32MapEntry entry[2];
            read_tile_bytes(api, chip, map,
                            dispatch_map_addr +
                                (e * TT_EP32_EXPERT_ROWS + 2u * slot) * uint32_t(sizeof(TtEp32MapEntry)),
                            entry, sizeof(entry));
            const uint32_t pair = entry[0].user / 2u;
            for (uint32_t h = 0; h < 2u; ++h) {
                if (entry[h].nonce != nonce || entry[h].source != entry[0].source ||
                    entry[0].source >= d.route.size() || entry[h].user != 2u * pair + h || pair >= TT_EP32_PAIRS) {
                    throw std::runtime_error("dispatch: chip " + std::to_string(chip) + " expert " + std::to_string(e) +
                                             " slot " + std::to_string(slot) + " has no map entries for a pair");
                }
            }
            got.push_back({entry[0].source, pair});
            std::vector<uint16_t> rows;
            for (uint32_t i = 0; i < 2u; ++i) {
                const std::vector<uint16_t> &row = d.rows[entry[0].source * TT_EP32_CHIP_USERS + 2u * pair + i];
                rows.insert(rows.end(), row.begin(), row.end());
                std::copy(row.begin(), row.end(), slots.rows[e].begin() + size_t(2u * slot + i) * TT_GPT_OSS_DIM);
            }
            const std::vector<uint16_t> packed = ep32_pair_input(rows, 2u, TT_MVMUL_K_TILES);
            read_tile_bytes(api, chip, moe_group_reader(c.moe, e),
                            moe_input_addr + moe_slot_offset(c.moe, e) + slot * TT_EP32_PAIR_BYTES, block.data(),
                            TT_EP32_PAIR_BYTES);
            if (!std::equal(block.begin(), block.end(), packed.begin())) {
                throw std::runtime_error("dispatch: chip " + std::to_string(chip) + " expert " + std::to_string(e) +
                                         " slot " + std::to_string(slot) + " holds another pair than chip " +
                                         std::to_string(entry[0].source) + "'s pair " + std::to_string(pair));
            }
            checked += block.size();
        }
        std::sort(got.begin(), got.end());
        if (got != want) {
            throw std::runtime_error("dispatch: chip " + std::to_string(chip) + " expert " + std::to_string(e) +
                                     " picked other pairs than the routing's");
        }
        tokens[e] = 2u * count;
    }
    if (full) {
        check_moe(api, chip, c.moe.reader_coords, c.moe.shares, moe_hidden_at(c.moe), c.moe.blocks,
                  moe_expected(slots, c.moe.blocks * TT_EP32_TOKEN_BLOCK), tokens, checked);
    }
    return checked;
}

DispatchRun run_ep32_dispatch(TtSimApi &api, const EthPorts &ports, const EthGrid &grid, double mhz,
                              const Ep32MoeShape &shape) {
    const size_t chips = ports.size();
    const DispatchUsers d = dispatch_users(chips, shape.blocks, dispatch_seed);
    std::vector<DispatchChip> c;
    std::vector<std::array<uint32_t, dispatch_pickers>> pickers;
    for (size_t chip = 0; chip < chips; ++chip) {
        c.push_back(plan_dispatch_chip(api, chip, shape));
        pickers.push_back(c.back().pickers);
    }
    const XferPlan plan = plan_dispatch(ports, grid, pickers);
    std::vector<std::vector<uint32_t>> messages;
    for (size_t source = 0; source < chips; ++source) {
        messages.push_back(dispatch_message(d, source));
    }

    const uint32_t nonce = ep32_nonce();
    std::vector<Ep32Programs> programs(chips);
    std::vector<MoeWeights> weights;
    for (size_t chip = 0; chip < chips; ++chip) {
        const DispatchChip &dc = c[chip];
        weights.push_back(moe_weights(shape.blocks * TT_EP32_TOKEN_BLOCK, 2029u + uint32_t(chip)));
        load_dispatch_chip(api, chip, dc.moe, dc.pickers, dc.moe.hubs[0], messages, 0u, nonce, programs[chip]);
        write_moe_strips(api, chip, dc.moe, weights.back(), 0u);
        load_moe_chip(api, chip, dc.moe, weights.back(), nonce, MoeRows{0u, 0u}, 0u, programs[chip]);
        load_ep32_programs(api, chip, programs[chip]);
    }
    load_xfer(
        api, plan, [&](const XferPiece &piece, uint32_t offset) { return messages[piece.source][offset / 4u]; }, nonce);
    release_eth_ends(api, xfer_plan_ends(plan));

    const auto at = std::chrono::steady_clock::now() + std::chrono::milliseconds(100);
    const std::vector<uint32_t> starts = start_ep32_chips(api, programs, mhz, at);
    const std::vector<uint32_t> end_starts = post_xfer_start(api, plan, 0u, chips, mhz, at);
    check_ep32_lead(at, "dispatch");

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    std::string stuck;
    DispatchRun run;
    run.ag_us = xfer_run_us(api, plan, 0u, nonce, end_starts, mhz, deadline, stuck);
    hold_eth_ends(api, xfer_plan_ends(plan));
    for (size_t chip = 0; chip < chips; ++chip) {
        const Ep32Run span = finish_ep32_chip(api, chip, programs[chip], deadline, stuck);
        if (!stuck.empty()) {
            continue;
        }
        const std::vector<uint32_t> chip_pickers(c[chip].pickers.begin(), c[chip].pickers.end());
        const uint32_t pick_end =
            compose_last_end(api, chip, chip_pickers, programs[chip], TT_EP32_KIND_PICK, starts[chip]);
        run.pick_us = std::max(run.pick_us, double(pick_end - starts[chip]) / mhz);
        run.us = std::max(run.us, double(span.end - starts[chip]) / mhz);
    }
    if (!stuck.empty()) {
        throw std::runtime_error("dispatch: did not finish:" + stuck);
    }
    for (size_t chip = 0; chip < chips; ++chip) {
        run.checked +=
            check_dispatch_chip(api, chip, c[chip], d, weights[chip], nonce, chip == 0 || chip == chips - 1u);
    }
    return run;
}

// Where a hub stages its expert's single tokens (TtEp32HubJob tokens_from), in the L1 that MoE readers keep their
// strips in, which hubs do not.
constexpr uint32_t dispatch_token_stage_addr = TT_EP32_IMAGE_END;

// The hub's single-token pack alone, one chip: 31 random tokens staged on a hub go into the halves of an expert's 2
// blocks of pairs, which it broadcasts to one worker, where every token's half is checked.
Ep32Run run_ep32_token_pack(TtSimApi &api, size_t chip, const std::vector<TensixWorker> &workers, double mhz) {
    constexpr uint32_t tokens = 31u, pairs = 2u * TT_EP32_TOKEN_BLOCK / 2u;
    std::mt19937 random(5003);
    Ep32Normal normal(random, 1.0f);
    std::vector<uint16_t> rows(size_t(tokens) * TT_GPT_OSS_DIM);
    for (uint16_t &x : rows) {
        x = fp32_to_bf16(normal());
    }
    const uint32_t hub = workers[0].coord, reader = workers[1].coord, nonce = ep32_nonce();
    hold_ep32_worker(api, chip, hub);
    hold_ep32_worker(api, chip, reader);
    const std::vector<uint16_t> poison(size_t(pairs) * TT_EP32_PAIR_BYTES / 2u, 0xFFFFu);
    for (uint32_t coord : {hub, reader}) {
        write_tile_bytes(api, chip, coord, moe_input_addr, poison.data(), poison.size() * 2u);
    }
    write_tile_bytes(api, chip, hub, dispatch_token_stage_addr, rows.data(), rows.size() * 2u);
    write_u32(api, open_tile_l1(api, chip, hub, dispatch_done_addr), 1u);
    write_u32(api, open_tile_l1(api, chip, hub, dispatch_slot_addr), tokens);
    const auto [rect, tiles] = ep32_worker_rect({workers[1]});
    TtEp32HubJob job{};
    job.nonce = nonce;
    job.kind = TT_EP32_KIND_HUB;
    job.count = 1u;
    job.count_addr = dispatch_done_addr;
    job.data_addr = moe_input_addr;
    job.dst_addr = moe_input_addr;
    job.bytes = TT_EP32_PAIR_BYTES;
    job.units_addr = dispatch_slot_addr;
    job.max_units = pairs;
    job.per_unit = 2u;
    job.parts = 1u;
    job.ready_flags = 1u;
    job.ready_addr = moe_input_ready_addr;
    job.rect = rect;
    job.tiles = tiles;
    job.tokens_from = dispatch_token_stage_addr;
    Ep32Programs programs;
    add_ep32_job(programs, hub, job);
    Ep32Run run = run_ep32_chip(api, chip, programs, mhz, "token pack bench");
    uint32_t flag[3];
    read_tile_bytes(api, chip, reader, moe_input_ready_addr, flag, sizeof(flag));
    if (flag[0] != nonce || flag[1] != (tokens + 1u) / 2u || flag[2] != (tokens + 1u) / 2u) {
        throw std::runtime_error("token pack: the reader's flag is {" + std::to_string(flag[0]) + ", " +
                                 std::to_string(flag[1]) + ", " + std::to_string(flag[2]) + "}");
    }
    std::vector<uint16_t> got(poison.size());
    read_tile_bytes(api, chip, reader, moe_input_addr, got.data(), got.size() * 2u);
    const std::vector<uint16_t> want = ep32_pair_input(rows, tokens, TT_EP32_K_TILES);
    constexpr uint32_t chunk = TT_MVMUL_TILE_DIM;
    for (uint32_t t = 0; t < tokens; ++t) {
        for (uint32_t k = 0; k < TT_EP32_K_TILES; ++k) {
            const size_t at = ((size_t(t / 2u) * TT_EP32_K_TILES + k) * 2u + t % 2u) * chunk;
            for (uint32_t i = 0; i < chunk; ++i) {
                if (got[at + i] != want[at + i]) {
                    throw std::runtime_error("token pack: token " + std::to_string(t) + " chunk " + std::to_string(k) +
                                             " value " + std::to_string(i) + " is " + std::to_string(got[at + i]) +
                                             ", expected " + std::to_string(want[at + i]));
                }
            }
            run.checked += chunk;
        }
    }
    return run;
}

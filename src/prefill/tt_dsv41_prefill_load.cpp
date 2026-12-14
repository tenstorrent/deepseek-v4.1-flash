// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// A prefill load's own lay over the weight load's: a chain chip's copies, the
// strips of the held experts past its teams' own (dsv41_prefill_map.h, dsv41_pf_copy_dram), written as the load
// writes a slot's strips: extents of the experts' share files held in memory, each strip at its place, with nothing
// built between (dsv41_expert_extents), apart, written and read back. Included in tt_backend.cpp after
// tt_dsv41_load.cpp, whose extents and writer it calls. The synthetic pass bench lays its copies through this path
// (dsv41_pf_lay_copies). After it the real-weight prefill load (its plan, its lanes, its mark) and what a
// launch on it takes from the plan once the chips' marks are the plan's.

namespace {

// The extents of a chain chip's `copies` under its placement `p`: each copy's expert's strips of its layer slot at
// the copy's lane, in the channels and at the offsets the chip's plan gives the copy's held expert, from the file
// `experts` holds them in (the release's: dsv41_experts_path of the slot and the expert's home chip).
std::vector<Dsv41Extent> dsv41_pf_copy_extents(const Dsv41Placement &p, const std::vector<Dsv41PfCopy> &copies,
                                               const std::function<const Dsv41Held &(const Dsv41PfCopy &)> &experts) {
    std::vector<Dsv41Extent> extents;
    for (const Dsv41PfCopy &copy : copies) {
        const std::vector<Dsv41Extent> more =
            dsv41_expert_extents(p, copy.slot, copy.held, copy.dram, experts(copy), copy.expert);
        extents.insert(extents.end(), more.begin(), more.end());
    }
    return extents;
}

// Release expert `expert`'s strips of layer slot `slot` as its home chip's experts' file holds them, in memory.
Dsv41Held dsv41_pf_memory_expert(uint32_t slot, uint32_t expert, const Dsv41ExpertStrips &strips) {
    std::map<std::string, std::vector<std::vector<uint8_t>>> records;
    for (const Dsv41Matrix m : {dsv41_gate, dsv41_up, dsv41_down}) {
        std::vector<std::vector<uint8_t>> &parts = records[dsv41_strips_record(slot, expert, row_matrices[m])];
        for (uint32_t s = 0; s < (m == dsv41_down ? TT_DSV41_DOWN_STRIPS : TT_DSV41_HIDDEN_CHUNKS); ++s) {
            parts.emplace_back(strips(m, s), strips(m, s) + dsv41_strip_bytes(m));
        }
    }
    return dsv41_memory_held(records);
}

// Throws unless the copies' extents lie in halves of the chip's `halves` (bit h: half h).
void dsv41_pf_require_halves(size_t chip, const std::vector<Dsv41Extent> &extents, uint32_t halves) {
    for (const Dsv41Extent &e : extents) {
        bool inside = false;
        for (uint32_t half = 0; half < dsv41_dram_pf_copy_halves; ++half) {
            const Dsv41DramRange range = dsv41_dram_pf_copy_half(half);
            inside = inside || ((halves >> half & 1u) && range.addr <= e.addr && e.addr + e.bytes <= range.end);
        }
        if (!inside) {
            throw std::runtime_error("prefill load: chip " + std::to_string(chip) + "'s copies' extent at " +
                                     std::to_string(e.addr) + " of channel " + std::to_string(e.channel) +
                                     " lies outside the halves the chip's copies may take");
        }
    }
}

// The halves `copies` of a chip lie in (bit h).
uint32_t dsv41_pf_copy_halves(const std::vector<Dsv41PfCopy> &copies) {
    uint32_t halves = 0u;
    for (const Dsv41PfCopy &copy : copies) {
        for (uint32_t half = 0; half < dsv41_dram_pf_copy_halves; ++half) {
            const Dsv41DramRange range = dsv41_dram_pf_copy_half(half);
            halves |= uint32_t(range.addr <= copy.dram && copy.dram < range.end) << half;
        }
    }
    return halves;
}

// Throws when chip `chip` holds a load with the release's bucket in one of `halves`: a bench's synthetic copies
// would lie over it under a mark that still says the release's.
void dsv41_pf_require_synthetic_halves(TtSimApi &api, size_t chip, uint32_t halves) {
    for (uint32_t half = 0; half < dsv41_dram_pf_copy_halves; ++half) {
        if (halves >> half & 1u) {
            dsv41_require_synthetic(api, chip, 0u, TT_DSV41_ENGRAM_SIGNATURE_DRAM_ADDR(half),
                                    dsv41_engram_signature({half, 0u, 0u}), "Engram tables");
        }
    }
}

// A chain chip's `copies` on the device, each from its expert's strips (`strips`, a copy's) held as its share file
// holds them: the halves they lie in lose their buckets' signature lines first, so a bench's Engram tables are filled
// again by their own check.
void dsv41_pf_lay_copies(TtSimApi &api, size_t chip, uint32_t place, uint32_t users, const Dsv41MoePlan &plan,
                         const std::vector<Dsv41PfCopy> &copies,
                         const std::function<Dsv41ExpertStrips(const Dsv41PfCopy &)> &strips) {
    const Dsv41Placement p = dsv41_placement(uint32_t(chip), place, users, plan);
    const Dsv41Dram dram = dsv41_device_dram(api, chip);
    const uint32_t halves = dsv41_pf_copy_halves(copies);
    const std::array<uint32_t, 16> none{};
    for (uint32_t half = 0; half < dsv41_dram_pf_copy_halves; ++half) {
        if (halves >> half & 1u) {
            dram.write(0u, TT_DSV41_ENGRAM_SIGNATURE_DRAM_ADDR(half), (const uint8_t *)none.data(), sizeof(none));
        }
    }
    // A copy at a time: a copy's strips are 19.9 MB in memory.
    for (const Dsv41PfCopy &copy : copies) {
        const Dsv41Held file = dsv41_pf_memory_expert(copy.slot, copy.expert, strips(copy));
        const std::vector<Dsv41Extent> extents =
            dsv41_pf_copy_extents(p, {copy}, [&](const Dsv41PfCopy &) -> const Dsv41Held & { return file; });
        dsv41_require_apart(extents);
        dsv41_pf_require_halves(chip, extents, halves);
        dsv41_write_extents(dram, extents);
        dsv41_require_extents(dram, extents);
    }
}

// Whether `dram` holds expert `e` of `strips` where `copy` of a chip placed by `p` lies: every strip read at its
// place in the copy's lane (dsv41_strip_place), a reader apart from the load's extents.
bool dsv41_pf_copy_holds(const Dsv41Dram &dram, const Dsv41Placement &p, const Dsv41PfCopy &copy,
                         const Dsv41Strips &strips, uint32_t e) {
    for (const Dsv41Matrix m : {dsv41_gate, dsv41_up, dsv41_down}) {
        for (uint32_t s = 0; s < strips[e][m].size(); ++s) {
            const Dsv41StripPlace place = dsv41_strip_place(p.shares, copy.held, m, s);
            std::vector<uint8_t> strip(dsv41_strip_bytes(m));
            dram.read(place.channel, copy.dram + place.offset, strip.data(), strip.size());
            if (strip != strips[e][m][s]) {
                return false;
            }
        }
    }
    return true;
}

// A chip's copies laid by their extents read back as each copy's expert's strips at the copy's lane and nowhere
// else: two copies of two layer slots in memory, one in each half, a held expert of each lane, an extent outside
// the chip's halves refused, and a copy past those a chip's bucket leaves it refused by name.
void dsv41_pf_load_test_copies() {
    constexpr uint32_t chip = 9, slot = 3;
    const Dsv41Placement p =
        dsv41_placement(chip, chip % TT_DSV41_BLOCK_CHIPS, TT_DSV41_SHARED_TILE_ROWS / TT_DSV41_BLOCK_CHIPS,
                        plan_dsv41_moe(dsv41_nominal_workers(), 10));
    const Dsv41Strips layer = dsv41_strips(dsv41_synthetic_strips(slot)),
                      next = dsv41_strips(dsv41_synthetic_strips(slot + 1u));
    const std::vector<Dsv41PfCopy> copies = {
        {slot, TT_DSV41_CHIP_EXPERTS + 2u, dsv41_pf_copy_dram(0u, 2u, slot), 40u},
        {slot + 1u, TT_DSV41_CHIP_EXPERTS + 7u, dsv41_pf_copy_dram(1u, 2u, slot + 1u), 381u}};
    const std::vector<Dsv41Held> files = {dsv41_pf_memory_expert(slot, 40u, dsv41_chip_expert(layer, 4u)),
                                          dsv41_pf_memory_expert(slot + 1u, 381u, dsv41_chip_expert(next, 9u))};
    const std::vector<Dsv41Extent> extents = dsv41_pf_copy_extents(
        p, copies, [&](const Dsv41PfCopy &copy) -> const Dsv41Held & { return files[copy.slot - slot]; });
    dsv41_require_apart(extents);
    dsv41_pf_require_halves(chip, extents, dsv41_pf_copy_halves(copies));
    Dsv41Memory memory;
    const Dsv41Dram dram = dsv41_memory_dram(memory);
    dsv41_write_extents(dram, extents);
    uint64_t bytes = 0;
    for (const Dsv41Extent &e : extents) {
        bytes += e.bytes;
    }
    const auto holds = [&](const Dsv41PfCopy &copy, const Dsv41Strips &strips, uint32_t e) {
        return dsv41_pf_copy_holds(dram, p, copy, strips, e);
    };
    uint32_t refused = 0;
    try {
        dsv41_pf_require_halves(chip, extents, 1u);
    } catch (const std::runtime_error &) {
        ++refused;
    }
    try {
        (void)dsv41_pf_copy(chip, 2u, slot, TT_DSV41_PF_BUCKET_COPIES, 40u);
    } catch (const std::runtime_error &) {
        ++refused;
    }
    const Dsv41PfCopy fourth = dsv41_pf_copy(chip, 2u, slot, TT_DSV41_PF_BUCKET_COPIES - 1u, 40u);
    if (bytes != copies.size() * TT_BH_DRAM_CHANNELS * uint64_t(TT_DSV41_EXPERT_LANE_BYTES) ||
        dsv41_pf_copy_halves(copies) != 3u || !holds(copies[0], layer, 4u) || !holds(copies[1], next, 9u) ||
        refused != 2u || dsv41_pf_copy_halves({fourth}) != 1u || fourth.held + 1u != TT_DSV41_MOE_BASES) {
        throw std::runtime_error("prefill load: a chip's copies' extents do not hold their experts' strips at their "
                                 "lanes, every byte of a lane once, inside the chip's halves, a bucket's chip's copies "
                                 "the other half's first alone");
    }
    std::printf("prefill load: a chain chip's copies laid by the load's extents hold their experts' strips at their "
                "lanes in both halves; an extent outside the chip's halves and a bucket's chip's fifth copy are "
                "refused\n");
}

// The real-weight prefill load. Its plan is the list of the chips that hold no
// expert, the homes: a home chip holds every chip's table pieces (dsv41_chip_pieces: the embedding, both RoPE tables,
// the compressors' wk and norms, its place's layer tables) and Engram's (its place's buckets among them) and no layer
// weights, every other chip is a chain chip and holds decode's load of it less the head and the drafter, and in its
// lanes (dsv41_pf_load_lane_dram) the homes' experts and its chain's hot ones. Which home chip a stream runs on is a
// launch's word, not the load's.

// The Engram buckets the chip at grid place `place` holds by decode's rule (bit m: module m's).
uint32_t dsv41_pf_place_buckets(uint32_t place) {
    uint32_t buckets = 0u;
    for (uint32_t m = 0; m < TT_DSV41_ENGRAM_MODULES; ++m) {
        buckets |= uint32_t(dsv41_engram_place_lookup(m, place) < TT_DSV41_ENGRAM_LOOKUPS) << m;
    }
    return buckets;
}

// Lane `lane` of chain chip `chip`, whose load holds the buckets `buckets`, as the copy of `expert`'s strips of
// layer slot `slot`. A lane past the chip's is refused by name, and so is a chip that holds no bucket: its lanes
// pass a member's held bases and no load lays them.
Dsv41PfCopy dsv41_pf_load_copy(size_t chip, uint32_t buckets, uint32_t slot, uint32_t lane, uint32_t expert) {
    const std::string name = "prefill load: chip " + std::to_string(chip) + " holds " +
                             std::to_string(std::popcount(buckets)) + " Engram buckets";
    if (buckets == 0u) {
        throw std::runtime_error(name + ": the lanes of a chain chip with no bucket are not laid");
    }
    if (lane >= dsv41_pf_load_lanes(buckets)) {
        throw std::runtime_error(name + " and so " + std::to_string(dsv41_pf_load_lanes(buckets)) +
                                 " lanes past its teams' own: it has no lane for held expert " +
                                 std::to_string(TT_DSV41_CHIP_EXPERTS + lane) + " (release expert " +
                                 std::to_string(expert) + " of layer slot " + std::to_string(slot) + ")");
    }
    return {slot, TT_DSV41_CHIP_EXPERTS + lane, dsv41_pf_load_lane_dram(buckets, lane, slot), expert};
}

// A prefill load's plan: the homes by place on the grid; the chain chips, a block's one after another by place, the
// blocks in run order from the homes' block (dsv41_pf_block_chains); each chain chip's buckets; and the held table,
// [layer slot][chain chip][lane], the release expert whose strips of the slot the lane holds. With a heat's
// rows (`heat`, its table's digest in the plan) a chain chip holds the static table's copies in the lanes its buckets
// leave it, as many a slot as the fit gives it (dsv41_pf_fit_layer), without one its run lanes alone. And the places a
// launch's owners route a slot's experts by, [layer slot][chain][release expert]: the slot (dsv41_pf_slot) a row of the
// chain takes the expert at.
struct Dsv41PfLoadPlan {
    std::vector<uint32_t> homes;
    std::vector<size_t> chain_chips;
    std::vector<uint32_t> buckets;
    std::vector<std::vector<std::vector<uint16_t>>> held;
    std::vector<std::vector<std::vector<uint16_t>>> placed;
    Sha256::Digest heat;
};
static_assert(TT_DSV41_PF_RUN_LANES == TT_DSV41_PF_BUCKET_COPIES, "the homes' experts in a chain chip's run lanes");

// The plan of the homes `homes` on a Galaxy whose chip c is at grid place `places`[c]: the held table is the
// placement rule's (dsv41_pf_placement), whose layer k routes layer slot k - 1's experts, by `heat`'s rows of the
// model's layers ([layer][expert]; empty for none). The launch that runs has one home block: any other list is
// refused by name.
Dsv41PfLoadPlan dsv41_pf_load_plan(const std::vector<uint32_t> &places, std::vector<uint32_t> homes,
                                   const std::vector<std::vector<uint32_t>> &heat, const Sha256::Digest &heat_digest) {
    constexpr uint32_t block = TT_DSV41_BLOCK_CHIPS;
    std::vector<uint32_t> at(places.size(), UINT32_MAX);
    for (uint32_t chip = 0; chip < places.size(); ++chip) {
        at[std::min<size_t>(places[chip], at.size() - 1u)] = chip;
    }
    const std::set<uint32_t> listed(homes.begin(), homes.end());
    if (homes.empty() || listed.size() != homes.size() || *listed.rbegin() >= places.size() ||
        std::count(at.begin(), at.end(), UINT32_MAX) != 0) {
        throw std::runtime_error("prefill load: the homes are distinct chips of the Galaxy's " +
                                 std::to_string(places.size()) + ", each chip at a place of its own");
    }
    std::sort(homes.begin(), homes.end(), [&](uint32_t a, uint32_t b) { return places[a] < places[b]; });
    Dsv41PfLoadPlan plan{homes, {}, {}, {}, {}, heat_digest};
    const uint32_t home_block = places[homes.front()] / block;
    std::vector<uint32_t> blocks = dsv41_pf_block_chains(home_block);
    blocks.push_back(home_block);
    std::vector<uint32_t> lanes;
    for (size_t i = 0; i < blocks.size() * block; ++i) {
        const uint32_t place = blocks[i / block] * block + uint32_t(i % block);
        if (listed.contains(at[place])) {
            continue;
        }
        plan.chain_chips.push_back(at[place]);
        plan.buckets.push_back(dsv41_pf_place_buckets(place));
        lanes.push_back(heat.empty() ? TT_DSV41_PF_RUN_LANES : dsv41_pf_load_lanes(plan.buckets.back()));
    }
    if (!heat.empty() && heat.size() < dsv41_dram_layers) {
        throw std::runtime_error("prefill load: the heat's table holds the rows of " + std::to_string(heat.size()) +
                                 " layers, fewer than the model's " + std::to_string(dsv41_dram_layers));
    }
    std::vector<std::vector<uint32_t>> by_layer(heat.empty() ? 0u : 1u);
    by_layer.insert(by_layer.end(), heat.begin(), heat.begin() + (heat.empty() ? 0u : dsv41_dram_layers));
    const Dsv41PfPlacement placement =
        dsv41_pf_placement(plan.chain_chips, plan.homes, lanes, dsv41_dram_layers + 1u, by_layer);
    const bool one_block =
        std::all_of(homes.begin(), homes.end(), [&](uint32_t home) { return places[home] / block == home_block; });
    if (homes.size() != block || !one_block) {
        throw std::runtime_error("prefill load: the homes are " + std::to_string(homes.size()) +
                                 " chips and not one block's " + std::to_string(block) +
                                 ": the launch that runs has one home block, and the chains of another list are "
                                 "not laid");
    }
    plan.held.assign(placement.copies.begin() + 1, placement.copies.end());
    plan.placed.assign(placement.placed.begin() + 1, placement.placed.end());
    return plan;
}

// Chain chip `chip`'s copies under the plan, every layer slot's lanes in turn; none on a home chip.
std::vector<Dsv41PfCopy> dsv41_pf_load_copies(const Dsv41PfLoadPlan &plan, uint32_t chip) {
    const size_t at =
        size_t(std::find(plan.chain_chips.begin(), plan.chain_chips.end(), chip) - plan.chain_chips.begin());
    std::vector<Dsv41PfCopy> copies;
    for (uint32_t slot = 0; at < plan.chain_chips.size() && slot < plan.held.size(); ++slot) {
        const std::vector<uint16_t> &experts = plan.held[slot][at];
        for (uint32_t lane = 0; lane < experts.size(); ++lane) {
            copies.push_back(dsv41_pf_load_copy(chip, plan.buckets[at], slot, lane, experts[lane]));
        }
    }
    return copies;
}

// Throws unless the extents of `copy`, a chip's that holds `buckets`, lie in its lane's run: the lane's layer slots
// of every channel.
void dsv41_pf_require_lane(size_t chip, uint32_t buckets, const Dsv41PfCopy &copy,
                           const std::vector<Dsv41Extent> &extents) {
    const uint64_t run = dsv41_pf_load_lane_dram(buckets, copy.held - TT_DSV41_CHIP_EXPERTS, 0u);
    for (const Dsv41Extent &e : extents) {
        if (e.addr < run || e.addr + e.bytes > run + TT_DSV41_PF_LANE_BYTES) {
            throw std::runtime_error("prefill load: chip " + std::to_string(chip) + "'s held expert " +
                                     std::to_string(copy.held) + "'s extent at " + std::to_string(e.addr) +
                                     " of channel " + std::to_string(e.channel) + " lies outside its lane's run");
        }
    }
}

// The word in a mark's reserved bytes that says a prefill load wrote it.
constexpr char dsv41_pf_mark_word[sizeof(Dsv41ResidentMark::reserved)] = "prefill";

// Whether `mark` is a prefill load's, whatever it holds.
bool dsv41_pf_is_mark(const Dsv41ResidentMark &mark) {
    return dsv41_is_mark(mark) && std::memcmp(mark.reserved, dsv41_pf_mark_word, sizeof(mark.reserved)) == 0;
}

// The mark of a chip that holds its part of a prefill load: decode's mark of a whole load (its tag and home, so
// whatever guards decode's load guards this one) with the prefill word, under a signature of the plan's words (the
// homes, the chip's role, its copies by slot, held expert, address and release expert, the heat's digest) and then
// the chip's resident signature over the files it reads (`resident`).
Dsv41ResidentMark dsv41_pf_load_mark(const Dsv41PfLoadPlan &plan, bool home, const std::vector<Dsv41PfCopy> &copies,
                                     const Sha256::Digest &resident) {
    const char tag[] = "dsv41 prefill load 1: the chips that hold no expert; a chain chip's lanes past its teams' "
                       "own, a copy a layer slot; the heat's picks file; the chip's resident signature";
    Sha256 sha;
    sha.add(tag, sizeof(tag));
    const uint64_t words[] = {plan.homes.size(), home, copies.size()};
    sha.add(words, sizeof(words));
    sha.add(plan.homes.data(), plan.homes.size() * sizeof(uint32_t));
    sha.add(copies.data(), copies.size() * sizeof(Dsv41PfCopy));
    sha.add(plan.heat.data(), plan.heat.size());
    sha.add(resident.data(), resident.size());
    Dsv41ResidentMark mark = dsv41_mark(0u, dsv41_dram_layers, sha.finish());
    std::memcpy(mark.reserved, dsv41_pf_mark_word, sizeof(mark.reserved));
    return mark;
}
static_assert(sizeof(Dsv41PfCopy) == 4u * sizeof(uint32_t));

// Throws unless `held`, the mark in chip `chip`'s DRAM, is `load`, the chip's under the launch's prefill load: says
// whether the chip holds no load, decode's, or a prefill load of another plan or other files.
void dsv41_pf_require_loaded(size_t chip, const Dsv41ResidentMark &held, const Dsv41ResidentMark &load) {
    if (held == load) {
        return;
    }
    const char *holds = !dsv41_is_mark(held)     ? "no load's mark"
                        : dsv41_pf_is_mark(held) ? "the mark of a prefill load of other homes, heat or files"
                                                 : "the mark of decode's load";
    throw std::runtime_error("prefill load: chip " + std::to_string(chip) + "'s DRAM holds " + holds +
                             ", not its mark under this prefill load (dsv41-prefill-load --device --reload)");
}

void dsv41_pf_refuse_head_fill(TtSimApi &api, size_t chip) {
    if (!dsv41_pf_is_mark(dsv41_read_mark(dsv41_device_dram(api, chip)))) {
        return;
    }
    throw std::runtime_error("dsv41 head: chip " + std::to_string(chip) +
                             "'s DRAM holds a prefill load, whose first lane lies in the head's room, and the "
                             "synthetic head's fill would write over it under a mark that still says loaded: "
                             "refused, nothing written (a synthetic head runs once the load's mark is gone)");
}

// What a launch writes in the DRAM of a chip that holds its part of a prefill load, the host before the go and the
// device after it, by the chip's role and on any channel: on a home chip the rows' region (a run's tasks and its
// rows' slots), the windows' region (a ring a run) and, of a launch with source layers, each source's main KV pages
// (the main KV pool's first, TT_DSV41_PF_SOURCE_PAGES a source: dsv41_pf_entry_page), its state ring (the first
// stream's of the source's rings) and its keys' range (past decode's compress jobs' blocks); on a chain chip the
// schedule's words, the expert stage's park, the summers' rows' records, a looped launch's token table, of a launch
// with a source layer the scanners' descriptors and the compress jobs' rings and blocks, decode's regions of both, and
// of a launch with Engram's add its park, decode's too (dsv41_dram_engram_park: the host's rows' keys and values, or
// with the lookups the launch's wkv's, whose x sections then lie in decode's region of them). A load's extents lie
// apart from them (dsv41_pf_require_launch_apart) and a launch's writes inside them (dsv41_pf_require_launch_write): a
// range more is a line here.
struct Dsv41PfLaunchRange {
    const char *name;
    Dsv41DramRange range;
};
std::vector<Dsv41PfLaunchRange> dsv41_pf_launch_ranges(bool home) {
    if (home) {
        constexpr uint32_t sources = TT_DSV41_PF_SOURCE_LAYS;
        constexpr std::array<const char *, sources> rings = {
            "the first source's state ring", "the second source's state ring", "the third source's state ring",
            "the fourth source's state ring"};
        std::vector<Dsv41PfLaunchRange> ranges = {
            {"the rows' region", dsv41_dram_region(dsv41_dram_region_rows)},
            {"the windows' region", dsv41_dram_region(dsv41_dram_region_windows)},
            {"the sources' main KV pages",
             {dsv41_pf_source_page(0u), dsv41_pf_source_page(sources * TT_DSV41_PF_SOURCE_PAGES)}},
            {"the sources' keys' ranges", {dsv41_pf_keys_dram(0u), dsv41_pf_keys_dram(sources)}}};
        for (uint32_t s = 0; s < sources; ++s) {
            const uint64_t ring = dsv41_pf_source_ring_dram(s);
            ranges.push_back({rings[s], {ring, ring + dsv41_compress_ring_bytes}});
        }
        return ranges;
    }
    const uint64_t schedule = dsv41_rope_dram_addr, records = TT_DSV41_SUM_RECORDS_DRAM_ADDR,
                   scans = TT_DSV41_SCANS_DRAM_ADDR;
    return {{"the schedule's words", {schedule + TT_DSV41_ROPE_USERS_AT, schedule + TT_DSV41_SCHEDULE_BYTES}},
            {"the expert stage's park", {TT_DSV41_PF_PARK_DRAM_ADDR, TT_DSV41_PF_PARK_DRAM_END}},
            {"the summers' rows' records", {records, records + TT_DSV41_SUM_RECORDS_DRAM_BYTES}},
            {"the launch's token table", {TT_DSV41_PF_TOKENS_DRAM_ADDR, TT_DSV41_PF_TOKENS_DRAM_END}},
            {"the staged rows of a prompt's images", dsv41_dram_staged()},
            {"the routers' biases of an image's rows", dsv41_dram_router_bias_vl()},
            {"the scanners' descriptors",
             {scans, scans + uint64_t(TT_DSV41_SCAN_SETS) * TT_DSV41_MAX_SCANNERS * TT_DSV41_STEP_SCAN_BYTES}},
            {"the compress jobs' rings and blocks", dsv41_dram_region(dsv41_dram_region_compress_rings)},
            {"Engram's x sections", dsv41_dram_region(dsv41_dram_region_engram_x)},
            {"Engram's park", dsv41_dram_engram_park()}};
}

// Throws when index K's `bytes` from `addr` of chain chip `chip`'s DRAM lie under the launch's token table, the first
// bytes of the index K pool's region: a prefill launch's K pool begins at the table's end.
void dsv41_pf_require_index_apart(size_t chip, uint64_t addr, uint64_t bytes) {
    if (addr < TT_DSV41_PF_TOKENS_DRAM_END && addr + bytes > TT_DSV41_PF_TOKENS_DRAM_ADDR) {
        throw std::runtime_error("prefill load: index K of " + std::to_string(bytes) + " B at " + std::to_string(addr) +
                                 " of chain chip " + std::to_string(chip) +
                                 "'s DRAM lies under the launch's token table: a prefill launch's index K pool "
                                 "begins at the table's end, " +
                                 std::to_string(TT_DSV41_PF_TOKENS_DRAM_END));
    }
}

// Throws when an extent of chip `chip`'s load meets what a launch writes there.
void dsv41_pf_require_launch_apart(size_t chip, bool home, const std::vector<Dsv41Extent> &extents) {
    for (const Dsv41PfLaunchRange &r : dsv41_pf_launch_ranges(home)) {
        const auto meets = [&](const Dsv41Extent &e) {
            return e.addr < r.range.end && e.addr + e.bytes > r.range.addr;
        };
        const auto met = std::find_if(extents.begin(), extents.end(), meets);
        if (met != extents.end()) {
            throw std::runtime_error("prefill load: chip " + std::to_string(chip) + "'s extent of " +
                                     std::to_string(met->bytes) + " B at " + std::to_string(met->addr) +
                                     " of channel " + std::to_string(met->channel) + " meets " + r.name +
                                     ", which a launch writes");
        }
    }
}

// Throws unless `bytes` from `addr` of chip `chip`'s DRAM lie in one range of what a launch writes there.
void dsv41_pf_require_launch_write(size_t chip, bool home, uint64_t addr, uint64_t bytes) {
    const std::vector<Dsv41PfLaunchRange> ranges = dsv41_pf_launch_ranges(home);
    const auto holds = [&](const Dsv41PfLaunchRange &r) { return r.range.addr <= addr && addr + bytes <= r.range.end; };
    if (std::none_of(ranges.begin(), ranges.end(), holds)) {
        throw std::runtime_error("prefill load: a launch's write of " + std::to_string(bytes) + " B at " +
                                 std::to_string(addr) + " of " + (home ? "home" : "chain") + " chip " +
                                 std::to_string(chip) + "'s DRAM lies outside what a launch writes there");
    }
}

// The load's bytes nearest each of a launch's ranges on a chip, over its channels: where its last extent below the
// range ends (0 for none) and where its first above begins (the channel's end for none).
struct Dsv41PfLaunchGap {
    uint64_t below, above;
};
std::vector<Dsv41PfLaunchGap> dsv41_pf_launch_gaps(bool home, const std::vector<Dsv41Extent> &extents) {
    std::vector<Dsv41PfLaunchGap> gaps;
    for (const Dsv41PfLaunchRange &r : dsv41_pf_launch_ranges(home)) {
        Dsv41PfLaunchGap gap{0u, TT_BH_DRAM_CHANNEL_BYTES};
        for (const Dsv41Extent &e : extents) {
            gap.below = e.addr + e.bytes <= r.range.addr ? std::max(gap.below, e.addr + e.bytes) : gap.below;
            gap.above = e.addr >= r.range.end ? std::min(gap.above, e.addr) : gap.above;
        }
        gaps.push_back(gap);
    }
    return gaps;
}

// A chip's part of a prefill load: where its plan puts it and its place on the grid; whether it is a home chip; its
// table pieces, Engram's among them; the signatures the load leaves (Engram's tables', and in each half its copies
// lie in a line in the release's form, so a bench's synthetic buckets or copies are refused there:
// dsv41_pf_require_synthetic_halves); its copies; its mark.
struct Dsv41PfChipLoad {
    Dsv41Placement p;
    uint32_t buckets;
    bool home;
    std::vector<Dsv41Piece> pieces;
    std::vector<Dsv41Signature> signatures;
    std::vector<Dsv41PfCopy> copies;
    Dsv41ResidentMark mark;
};

// The digests of the share files chip `chip` at grid place `place` reads: its place's tables and Engram's, and on a
// chain chip its 40 layers' two files and every chip's experts' file of every layer, a lane's expert being any
// chip's.
std::vector<Sha256::Digest> dsv41_pf_load_digests(const std::string &shares, uint32_t chip, uint32_t place, bool home) {
    std::vector<Sha256::Digest> digests = dsv41_table_digests(shares, place % TT_DSV41_BLOCK_CHIPS);
    const auto append = [&](const std::vector<Sha256::Digest> &more) {
        digests.insert(digests.end(), more.begin(), more.end());
    };
    append(dsv41_engram_digests(shares, place));
    if (home) {
        return digests;
    }
    append(dsv41_chip_digests(shares, chip, place % TT_DSV41_BLOCK_CHIPS, 0u, dsv41_dram_layers));
    for (uint32_t layer = 0; layer < dsv41_dram_layers; ++layer) {
        append(dsv41_experts_digests(shares, layer));
    }
    return digests;
}

Dsv41PfChipLoad dsv41_pf_chip_load(const std::string &shares, const Dsv41PfLoadPlan &plan, uint32_t chip,
                                   uint32_t place, uint32_t users, const Dsv41MoePlan &moe) {
    const Dsv41Placement p = dsv41_placement(chip, place % TT_DSV41_BLOCK_CHIPS, users, moe);
    const bool home = std::find(plan.homes.begin(), plan.homes.end(), chip) != plan.homes.end();
    Dsv41PfChipLoad load{p,
                         dsv41_pf_place_buckets(place),
                         home,
                         dsv41_chip_pieces(shares, p),
                         dsv41_engram_signatures(shares, place),
                         dsv41_pf_load_copies(plan, chip),
                         {}};
    const std::vector<Dsv41Piece> engram = dsv41_engram_pieces(shares, place);
    load.pieces.insert(load.pieces.end(), engram.begin(), engram.end());
    load.mark = dsv41_pf_load_mark(
        plan, home, load.copies,
        dsv41_resident_signature(chip, p.place, users, moe, 0u, dsv41_pf_load_digests(shares, chip, place, home)));
    const uint32_t halves = dsv41_pf_copy_halves(load.copies);
    for (uint32_t half = 0; half < dsv41_dram_pf_copy_halves; ++half) {
        if (halves >> half & 1u) {
            load.signatures.push_back(
                {dsv41_release_signature(dsv41_engram_signature({half, 0u, 0u}), load.mark.signature), 0u,
                 TT_DSV41_ENGRAM_SIGNATURE_DRAM_ADDR(half)});
        }
    }
    return load;
}

// Every share file the chips' loads read, by path, as its set's manifest has it.
std::map<std::string, Dsv41ShareFile> dsv41_pf_load_files(const std::string &shares,
                                                          const std::vector<Dsv41PfChipLoad> &loads) {
    std::map<std::string, Dsv41ShareFile> files;
    for (uint32_t layer = 0; layer < dsv41_dram_layers; ++layer) {
        const std::vector<Dsv41ShareFile> manifest = dsv41_read_manifest(shares, layer);
        std::set<std::string> paths;
        for (const Dsv41PfChipLoad &load : loads) {
            if (load.home) {
                continue;
            }
            paths.insert(dsv41_experts_path(shares, layer, load.p.chip));
            paths.insert(dsv41_sections_path(shares, layer, load.p.place));
            for (const Dsv41PfCopy &copy : load.copies) {
                if (copy.slot == layer) {
                    paths.insert(dsv41_experts_path(shares, layer, copy.expert / TT_DSV41_CHIP_EXPERTS));
                }
            }
        }
        for (const std::string &path : paths) {
            files[path] = dsv41_manifest_file(manifest, path);
        }
    }
    for (const Dsv41PfChipLoad &load : loads) {
        for (const Dsv41Piece &piece : load.pieces) {
            const std::string path = piece.directory + "/" + piece.file;
            if (!files.contains(path)) {
                files[path] = dsv41_manifest_file(dsv41_read_set(piece.directory, piece.files), piece.file);
            }
        }
    }
    return files;
}

// Everything a chip's load writes, from its files held by path: its table pieces; on a chain chip its 40 layers by
// its plan, every expert in its own slot, and each copy's strips at its lane; its signatures.
std::vector<Dsv41Extent> dsv41_pf_chip_extents(const std::string &shares, const Dsv41PfChipLoad &load,
                                               const std::map<std::string, Dsv41Held> &held) {
    std::vector<Dsv41Extent> extents = dsv41_piece_extents(held, load.pieces);
    const auto append = [&](const std::vector<Dsv41Extent> &more) {
        extents.insert(extents.end(), more.begin(), more.end());
    };
    const Dsv41Places own;
    for (uint32_t layer = 0; !load.home && layer < dsv41_dram_layers; ++layer) {
        append(dsv41_slots_extents(load.p, layer, {own, nullptr}, [&](uint32_t chip) -> const Dsv41Held & {
            return held.at(dsv41_experts_path(shares, layer, chip));
        }));
        append(dsv41_sections_extents(
            load.p, layer, held.at(dsv41_sections_path(shares, dsv41_dram_slot_attention(layer), load.p.place))));
    }
    for (const Dsv41PfCopy &copy : load.copies) {
        const std::vector<Dsv41Extent> lane =
            dsv41_pf_copy_extents(load.p, {copy}, [&](const Dsv41PfCopy &) -> const Dsv41Held & {
                return held.at(dsv41_experts_path(shares, copy.slot, copy.expert / TT_DSV41_CHIP_EXPERTS));
            });
        dsv41_pf_require_lane(load.p.chip, load.buckets, copy, lane);
        append(lane);
    }
    for (const Dsv41Signature &signature : load.signatures) {
        extents.push_back(
            {(const uint8_t *)signature.words.data(), sizeof(signature.words), signature.channel, signature.addr});
    }
    dsv41_require_apart(extents);
    dsv41_pf_require_launch_apart(load.p.chip, load.home, extents);
    return extents;
}

// A heat's table's digest.
Sha256::Digest dsv41_pf_heat_digest(const std::string &path) {
    std::ifstream in(path, std::ios::binary);
    const std::vector<char> bytes{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
    Sha256 sha;
    sha.add(bytes.data(), bytes.size());
    return sha.finish();
}

// The plan a load's words ask for on chips at grid places `places`: its homes and its heat, an aggregate
// table (empty for none).
Dsv41PfLoadPlan dsv41_pf_asked_plan(const std::vector<uint32_t> &places, const std::vector<uint32_t> &homes,
                                    const std::string &heat) {
    const bool hot = !heat.empty();
    return dsv41_pf_load_plan(places, homes, hot ? dsv41_pf_read_heat(heat) : std::vector<std::vector<uint32_t>>{},
                              hot ? dsv41_pf_heat_digest(heat) : Sha256::Digest{});
}

// The chips' loads against what a launch writes, a line a kind of chip (the homes, then the chain chips by the
// experts they hold): each of the kind's ranges with the load's nearest bytes below and above it over the kind's
// chips (`gaps`, [chip]: dsv41_pf_launch_gaps). A check that lays no extent out prints none.
void dsv41_pf_print_launch_gaps(const std::vector<Dsv41PfChipLoad> &loads,
                                const std::vector<std::vector<Dsv41PfLaunchGap>> &gaps) {
    std::map<size_t, std::vector<size_t>> kinds;
    for (size_t c = 0; c < loads.size(); ++c) {
        const size_t held = loads[c].home ? 0u : TT_DSV41_CHIP_EXPERTS + loads[c].copies.size() / dsv41_dram_layers;
        if (!gaps[c].empty()) {
            kinds[held].push_back(c);
        }
    }
    for (const auto &[held, chips] : kinds) {
        const std::vector<Dsv41PfLaunchRange> ranges = dsv41_pf_launch_ranges(held == 0u);
        std::string text;
        for (size_t r = 0; r < ranges.size(); ++r) {
            Dsv41PfLaunchGap gap{0u, TT_BH_DRAM_CHANNEL_BYTES};
            for (size_t c : chips) {
                gap = {std::max(gap.below, gaps[c][r].below), std::min(gap.above, gaps[c][r].above)};
            }
            char range[240];
            std::snprintf(range, sizeof(range),
                          "%s %s 0x%llx to 0x%llx (the load's nearest bytes end at 0x%llx below it and begin at "
                          "0x%llx above)",
                          r ? ";" : "", ranges[r].name, (unsigned long long)ranges[r].range.addr,
                          (unsigned long long)ranges[r].range.end, (unsigned long long)gap.below,
                          (unsigned long long)gap.above);
            text += range;
        }
        const std::string kind = held ? "chain chips that hold " + std::to_string(held) + " experts" : "home chips";
        std::printf("prefill load: what a launch writes on the %zu %s lies apart from every extent of their loads:%s\n",
                    chips.size(), kind.c_str(), text.c_str());
    }
}

// The map's regions by name, in dsv41_dram.h's order.
constexpr const char *dsv41_pf_region_names[dsv41_dram_regions] = {
    "the embedding's region",
    "the hc_fn slots' region",
    "the rows' region",
    "the windows' region",
    "the layer tables' region",
    "the router tiles' weights",
    "the units' debug copies",
    "the scanners' debug copies",
    "the compressors' wk and norms",
    "the main KV pool",
    "the index K pool",
    "the scanners' descriptors' region",
    "the YaRN RoPE table and the schedule",
    "the compressors' state rings",
    "the scanners' spill areas",
    "Engram's tables' span",
    "Engram's x sections",
    "the free region",
    "the layer weights' region",
};

// A run of a chip's load: the bytes [addr, end) its extents fill on each of `channels` (bit c: channel c).
struct Dsv41PfHeldRun {
    uint64_t addr, end;
    uint32_t channels;
};

// A chip's load as runs in address order: its extents joined where they abut on a channel, the channels that hold
// the same bytes in one run.
std::vector<Dsv41PfHeldRun> dsv41_pf_held_runs(std::vector<Dsv41Extent> extents) {
    std::sort(extents.begin(), extents.end(), [](const Dsv41Extent &a, const Dsv41Extent &b) {
        return std::pair(a.channel, a.addr) < std::pair(b.channel, b.addr);
    });
    std::map<std::pair<uint64_t, uint64_t>, uint32_t> joined;
    for (size_t i = 0; i < extents.size();) {
        const Dsv41Extent &first = extents[i];
        uint64_t end = first.addr + first.bytes;
        for (++i; i < extents.size() && extents[i].channel == first.channel && extents[i].addr == end; ++i) {
            end += extents[i].bytes;
        }
        joined[{first.addr, end}] |= 1u << first.channel;
    }
    std::vector<Dsv41PfHeldRun> runs;
    for (const auto &[span, channels] : joined) {
        runs.push_back({span.first, span.second, channels});
    }
    return runs;
}

// The parts of `runs` inside `range`.
std::vector<Dsv41PfHeldRun> dsv41_pf_runs_in(const std::vector<Dsv41PfHeldRun> &runs, Dsv41DramRange range) {
    std::vector<Dsv41PfHeldRun> in;
    for (const Dsv41PfHeldRun &run : runs) {
        const Dsv41PfHeldRun part{std::max(run.addr, range.addr), std::min(run.end, range.end), run.channels};
        if (part.addr < part.end) {
            in.push_back(part);
        }
    }
    return in;
}

// The runs' bytes over their channels.
uint64_t dsv41_pf_runs_bytes(const std::vector<Dsv41PfHeldRun> &runs) {
    return std::accumulate(runs.begin(), runs.end(), uint64_t(0), [](uint64_t bytes, const Dsv41PfHeldRun &run) {
        return bytes + (run.end - run.addr) * uint64_t(std::popcount(run.channels));
    });
}

// Where a region's runs lie: each with its channels, or past dsv41_pf_runs_shown of them their count and span.
constexpr size_t dsv41_pf_runs_shown = 6;
std::string dsv41_pf_runs_text(const std::vector<Dsv41PfHeldRun> &runs) {
    char line[160];
    if (runs.size() > dsv41_pf_runs_shown) {
        const auto ends_first = [](const Dsv41PfHeldRun &a, const Dsv41PfHeldRun &b) { return a.end < b.end; };
        std::snprintf(line, sizeof(line), " %zu runs between 0x%llx and 0x%llx", runs.size(),
                      (unsigned long long)runs.front().addr,
                      (unsigned long long)std::max_element(runs.begin(), runs.end(), ends_first)->end);
        return line;
    }
    std::string text;
    for (const Dsv41PfHeldRun &run : runs) {
        std::string channels;
        for (uint32_t c = 0; c < dsv41_dram_channels; ++c) {
            channels += (run.channels >> c & 1u) ? std::to_string(c) : "";
        }
        std::snprintf(line, sizeof(line), " 0x%llx to 0x%llx on %s%s;", (unsigned long long)run.addr,
                      (unsigned long long)run.end,
                      channels.size() == dsv41_dram_channels ? "every channel" : "channels ",
                      channels.size() == dsv41_dram_channels ? "" : channels.c_str());
        text += line;
    }
    return text;
}

// A chip's whole load by the map's regions, a line each: the region, the MB its extents hold there over the chip's
// channels and the MB they leave, where its runs lie, and what a launch writes there (dsv41_pf_launch_ranges); then
// the chip's sum.
std::string dsv41_pf_held_text(bool home, const std::vector<Dsv41Extent> &extents) {
    constexpr double mb = 1e6;
    const std::vector<Dsv41PfHeldRun> runs = dsv41_pf_held_runs(extents);
    std::string text;
    char line[200];
    for (uint32_t r = 0; r < dsv41_dram_regions; ++r) {
        const Dsv41DramRange region = dsv41_dram_region(r);
        const std::vector<Dsv41PfHeldRun> in = dsv41_pf_runs_in(runs, region);
        const uint64_t held = dsv41_pf_runs_bytes(in);
        std::snprintf(line, sizeof(line), "  %-36s 0x%08llx to 0x%08llx: %8.1f MB held, %8.1f free;",
                      dsv41_pf_region_names[r], (unsigned long long)region.addr, (unsigned long long)region.end,
                      double(held) / mb, double((region.end - region.addr) * dsv41_dram_channels - held) / mb);
        text += line + dsv41_pf_runs_text(in);
        for (const Dsv41PfLaunchRange &launch : dsv41_pf_launch_ranges(home)) {
            if (region.addr <= launch.range.addr && launch.range.addr < region.end) {
                std::snprintf(line, sizeof(line), " a launch writes %s, 0x%llx to 0x%llx;", launch.name,
                              (unsigned long long)launch.range.addr, (unsigned long long)launch.range.end);
                text += line;
            }
        }
        text += "\n";
    }
    const uint64_t held = dsv41_pf_runs_bytes(runs), all = uint64_t(TT_BH_DRAM_CHANNEL_BYTES) * dsv41_dram_channels;
    std::snprintf(line, sizeof(line), "  the chip's %u channels: %.1f MB held, %.1f free of %.1f\n",
                  dsv41_dram_channels, double(held) / mb, double(all - held) / mb, double(all) / mb);
    return text + line;
}

// The chips' whole loads by region (`held`, [chip]: dsv41_pf_held_text), one chip's a kind: the homes' and then the
// chain chips' by the Engram buckets they hold (bit m: module m's), which set a chip's lanes and what its halves
// hold; a kind's chips differ by a bucket's rows and their members' sections alone. A check that lays no extent out
// prints none.
void dsv41_pf_print_held(const std::vector<Dsv41PfChipLoad> &loads, const std::vector<std::string> &held) {
    std::map<std::pair<bool, uint32_t>, std::vector<size_t>> kinds;
    for (size_t c = 0; c < loads.size(); ++c) {
        if (!held[c].empty()) {
            kinds[{!loads[c].home, loads[c].buckets}].push_back(c);
        }
    }
    for (const auto &[kind, chips] : kinds) {
        std::string list;
        for (size_t chip : chips) {
            list += " " + std::to_string(loads[chip].p.chip);
        }
        const char *role = kind.first ? "chain" : "home";
        std::printf("prefill load: the whole load of %s chip %u by the map's regions, MB over the chip's channels (the "
                    "first of the %s chips that hold Engram's buckets 0x%x, chips%s):\n%s",
                    role, loads[chips.front()].p.chip, role, kind.second, list.c_str(), held[chips.front()].c_str());
    }
}

struct Dsv41PfLoadAsk {
    Dsv41LoadPhases phases;
    std::string places;
    std::vector<uint32_t> homes;
    std::string heat; // An aggregate table; empty for none.
    uint32_t team;
    uint32_t users;
    std::string shares;
};

// The Galaxy's chips loaded as a prefill Galaxy's or checked (dsv41_run_load): every chip by the plan of the ask's
// homes, its place the saved table's.
void dsv41_pf_reload(TtFirmwareRuntime &runtime, const Dsv41PfLoadAsk &ask) {
    if (runtime.chip_count != TT_EP32_CHIPS || ask.phases.threads == 0u) {
        throw std::runtime_error("prefill load: " + std::to_string(runtime.chip_count) + " chips open on " +
                                 std::to_string(ask.phases.threads) + " threads: the load is a Galaxy's " +
                                 std::to_string(TT_EP32_CHIPS) + " chips'");
    }
    const std::vector<Dsv41ChipPlace> saved = dsv41_saved_places(runtime, ask.places);
    std::vector<uint32_t> places;
    for (const Dsv41ChipPlace &chip : saved) {
        places.push_back(chip.place);
    }
    const bool heat = !ask.heat.empty();
    const Dsv41PfLoadPlan plan = dsv41_pf_asked_plan(places, ask.homes, ask.heat);
    std::vector<Dsv41PfChipLoad> loads;
    for (uint32_t chip = 0; chip < runtime.chip_count; ++chip) {
        loads.push_back(dsv41_pf_chip_load(ask.shares, plan, chip, places[chip], ask.users,
                                           plan_dsv41_moe(chip_workers(runtime.api, chip), ask.team)));
    }
    Dsv41LoadPlan run;
    std::array<uint32_t, TT_DSV41_PF_HELD + 1u> held{};
    size_t lanes = 0;
    for (const Dsv41PfChipLoad &load : loads) {
        run.chips.push_back({load.p.chip, load.p.ranges, load.mark, dsv41_channel_dram(runtime.api, load.p.chip)});
        // A chip's held experts differ by layer slot under a heat's table: its slots' mean, rounded down.
        held[load.home ? 0u : TT_DSV41_CHIP_EXPERTS + load.copies.size() / dsv41_dram_layers] += 1u;
        lanes += load.copies.size();
    }
    std::string counts;
    for (uint32_t h = TT_DSV41_CHIP_EXPERTS; h <= TT_DSV41_PF_HELD; ++h) {
        counts +=
            held[h] ? " " + std::to_string(held[h]) + " hold " + std::to_string(h) + " experts a layer slot;" : "";
    }
    std::string homes;
    for (uint32_t home : plan.homes) {
        homes += " " + std::to_string(home);
    }
    std::printf(
        "prefill load: the homes, chips%s, hold their places' tables and Engram's; of the %zu chain chips%s "
        "%zu lanes over the layer slots past the teams' own, the homes' experts in the first %u of a chip and %s\n",
        homes.c_str(), plan.chain_chips.size(), counts.c_str(), lanes, TT_DSV41_PF_RUN_LANES,
        heat ? ("the static table's by " + ask.heat + " in the rest").c_str() : "the rest not laid (--heat none)");
    run.files = [&] { return dsv41_pf_load_files(ask.shares, loads); };
    run.how = [&](const std::string &path) { return dsv41_load_hold(ask.shares, path, false); };
    std::vector<std::vector<Dsv41PfLaunchGap>> gaps(loads.size());
    std::vector<std::string> held_text(loads.size());
    run.extents = [&](size_t at, const std::map<std::string, Dsv41Held> &files) {
        std::vector<Dsv41Extent> extents = dsv41_pf_chip_extents(ask.shares, loads[at], files);
        gaps[at] = dsv41_pf_launch_gaps(loads[at].home, extents);
        held_text[at] = dsv41_pf_held_text(loads[at].home, extents);
        return extents;
    };
    dsv41_run_load(ask.phases, run);
    dsv41_pf_print_launch_gaps(loads, gaps);
    dsv41_pf_print_held(loads, held_text);
}

// The plan of the prefill load a launch runs on, made again from the step's places and the load's words (the table
// saved at `places`, its homes, its heat, the share files under `shares`), once every chip of the step holds its part
// of it at `users` users a chip: the open chips the table's devices, each at the table's place by the grid, its
// DRAM's mark its own under the plan (dsv41_pf_require_loaded). Nothing is written.
Dsv41PfLoadPlan dsv41_pf_require_step_loaded(TtSimApi &api, const Dsv41Step &step, uint32_t users,
                                             const std::string &places, const std::vector<uint32_t> &homes,
                                             const std::string &heat, const std::string &shares) {
    const std::vector<Dsv41ChipPlace> saved = dsv41_saved_places(*current_runtime, places);
    std::vector<uint32_t> at;
    for (size_t chip = 0; chip < step.chips.size(); ++chip) {
        if (saved.at(chip).place != step.places[chip]) {
            throw std::runtime_error(
                "prefill load: chip " + std::to_string(chip) + " is at place " + std::to_string(step.places[chip]) +
                " by the grid, the load's places table has it at " + std::to_string(saved[chip].place));
        }
        at.push_back(saved[chip].place);
    }
    const Dsv41PfLoadPlan plan = dsv41_pf_asked_plan(at, homes, heat);
    host_parallel(step.chips.size(), [&](size_t chip) {
        const Dsv41PfChipLoad load =
            dsv41_pf_chip_load(shares, plan, uint32_t(chip), at[chip], users, step.chips[chip].plan);
        dsv41_pf_require_loaded(chip, dsv41_read_mark(dsv41_device_dram(api, chip)), load.mark);
    });
    std::printf("prefill load: %zu chips hold their marks under the load of %zu homes at the saved places; nothing "
                "is written\n",
                step.chips.size(), plan.homes.size());
    return plan;
}

// A launch on a prefill load as it is asked for: the load's words (the table saved at `places`, the homes, the heat's
// table or none, the share files under `shares`) and the prompt, a file of its token ids as u32 little-endian.
struct Dsv41PfLaunchAsk {
    std::string places;
    std::vector<uint32_t> homes;
    std::string heat;
    std::string shares;
    std::string tokens;
};

// Whether each of a prompt's token ids is one of the vocabulary.
bool dsv41_pf_ids_known(const std::vector<uint32_t> &ids) {
    return std::all_of(ids.begin(), ids.end(), [](uint32_t id) { return id < dsv41_dram_vocab; });
}

// A prompt's token ids from the file at `path`: whole u32 words, each an id of the vocabulary.
std::vector<uint32_t> dsv41_pf_read_tokens(const std::string &path) {
    std::ifstream in(path, std::ios::binary);
    const std::vector<char> bytes{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
    std::vector<uint32_t> tokens(bytes.size() / 4u);
    std::memcpy(tokens.data(), bytes.data(), tokens.size() * 4u);
    if (!in || bytes.empty() || bytes.size() % 4u || !dsv41_pf_ids_known(tokens)) {
        throw std::runtime_error("prefill pass: " + path + " is not a prompt's token ids, u32 words each under " +
                                 std::to_string(dsv41_dram_vocab));
    }
    return tokens;
}

// The pass bench's sources on a prefill load (dsv41_loaded_sources under the bench's settings): launches of `passes`
// passes from the model's first layer, pass 0 its attention on the slot that holds it and pass k's FFN half on slot
// k - 1, the proxies' weights, tables and embedding the share files' the load laid, under the model's schedule
// (dsv41_slot_schedule): the chains' jobs, the home chip's and its hubs' table take its words. `engram`: a launch
// with Engram's add, whose proxies take the release's gate weights and lookups' operands from the same files.
Dsv41Sources dsv41_prefill_loaded_sources(const Dsv41PfLaunchAsk &ask, uint32_t passes, bool engram) {
    dsv41_prefill_pass_settings(passes);
    Dsv41Sources sources = dsv41_loaded_sources(ask.shares, 0u, ask.places, TT_EP32_CHIPS, false);
    if (engram) {
        dsv41_share_engram_sources(ask.shares, sources);
    }
    dsv41_slot_schedule(sources);
    dsv41_prefill_pass_reads(sources);
    return sources;
}

// A maker's sources on a prefill load, a launch of `passes` passes that runs no proxy: what such a launch takes of
// dsv41_prefill_loaded_sources', the slot that holds the model's first layer's attention, a sites' set a layer slot
// and the model's schedule, by the layers' numbers alone. No file under the shares is read: a proxy's strips,
// sections, tables and rows stay unset.
Dsv41Sources dsv41_prefill_make_sources(uint32_t passes) {
    dsv41_prefill_pass_settings(passes);
    Dsv41Sources sources;
    sources.slot = dsv41_dram_attention_slot(0u);
    const auto layer_slot = [slot = sources.slot](uint32_t layer) { return dsv41_pass_slot(slot, layer, 1u); };
    sources.indexes = [layer_slot](uint32_t layer) { return dsv41_ships_indexer(layer_slot(layer)); };
    sources.compresses = [layer_slot](uint32_t layer) { return dsv41_ships_compressor(layer_slot(layer)); };
    sources.sites.resize(dsv41_bench_layers);
    dsv41_slot_schedule(sources);
    dsv41_prefill_pass_reads(sources);
    return sources;
}

// What the load gives a launch of the step (Dsv41PfOnLoad), once every chip holds its part of the asked load
// (dsv41_pf_require_step_loaded), with the prompt's ids `tokens`: a maker's, which no file holds.
Dsv41PfOnLoad dsv41_pf_launch_load_of(TtSimApi &api, const Dsv41Step &step, uint32_t users, const Dsv41PfLaunchAsk &ask,
                                      const std::vector<uint32_t> &tokens) {
    const Dsv41PfLoadPlan plan =
        dsv41_pf_require_step_loaded(api, step, users, ask.places, ask.homes, ask.heat, ask.shares);
    return {plan.chain_chips, plan.buckets, plan.held, plan.placed, tokens, {}, {}, ask.shares};
}

// A file's bytes.
static std::vector<char> dsv41_pf_file_bytes(const std::string &path) {
    std::ifstream in(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

// A prompt's images from the file of their spans at `path` (the bytes that follow a prompt's ids on its wire: a
// Dsv41ImageSpan and its rows an image): the spans' bytes and, by position of the prompt's `count` ids `ids`, the
// row of an id that is an image word, null of any other. Throws unless the words among the ids are the spans' own.
struct Dsv41PfImages {
    std::vector<uint16_t> spans;
    std::vector<const uint16_t *> rows;
};
Dsv41PfImages dsv41_pf_read_images(const std::string &path, const int32_t *ids, size_t count) {
    const std::vector<char> spans = dsv41_pf_file_bytes(path);
    // The rows' own, aligned: a span's header is 64 B and a row whole BF16.
    Dsv41PfImages read{std::vector<uint16_t>((spans.size() + 1u) / 2u), std::vector<const uint16_t *>(count)};
    std::memcpy(read.spans.data(), spans.data(), spans.size());
    uint32_t images = 0;
    for (size_t at = 0; at + sizeof(Dsv41ImageSpan) <= spans.size(); ++images) {
        Dsv41ImageSpan span;
        std::memcpy(&span, spans.data() + at, sizeof(span));
        at += sizeof(span) + size_t(span.rows) * dsv41_image_row_bytes;
    }
    if (images == 0u || !dsv41_image_word_rows(ids, count, (const unsigned char *)read.spans.data(), spans.size(),
                                               images, read.rows.data())) {
        throw std::runtime_error(path + " is not the images' spans of a prompt of " + std::to_string(count) +
                                 " ids, each span's words whole, once and in the spans' order");
    }
    return read;
}

// A load's prompt from the file at `path` (dsv41_pf_read_tokens), or with --image-spans (dsv41_pf_image_spans) a
// prompt with images: the file's u32 words, an image word where a span of the spans' file holds its row (the bytes
// that follow a prompt's ids on its wire: a Dsv41ImageSpan and its rows an image), and the rows by position.
void dsv41_pf_read_prompt(const std::string &path, Dsv41PfOnLoad &load) {
    if (dsv41_pf_image_spans.empty()) {
        load.tokens = dsv41_pf_read_tokens(path);
        return;
    }
    const std::vector<char> ids = dsv41_pf_file_bytes(path);
    if (ids.empty() || ids.size() % 4u) {
        throw std::runtime_error("prefill pass: " + path + " is not a prompt's ids, u32 words");
    }
    load.tokens.resize(ids.size() / 4u);
    std::memcpy(load.tokens.data(), ids.data(), load.tokens.size() * 4u);
    Dsv41PfImages images =
        dsv41_pf_read_images(dsv41_pf_image_spans, (const int32_t *)load.tokens.data(), load.tokens.size());
    load.spans = std::move(images.spans);
    load.image_rows = std::move(images.rows);
}

// The same with the prompt's ids those of the asked file.
Dsv41PfOnLoad dsv41_pf_launch_load(TtSimApi &api, const Dsv41Step &step, uint32_t users, const Dsv41PfLaunchAsk &ask) {
    Dsv41PfOnLoad load = dsv41_pf_launch_load_of(api, step, users, ask, {});
    dsv41_pf_read_prompt(ask.tokens, load);
    return load;
}

// Control 31: the launch asked for under no heat on a Galaxy that holds a load with one. Its plan's marks are not the
// chips', so it must be refused by the mark's name before anything is written.
void dsv41_pf_launch_other_heat(TtSimApi &api, const Dsv41Step &step, uint32_t users, Dsv41PfLaunchAsk ask) {
    const std::string must = "the mark of a prefill load of other homes, heat or files";
    if (ask.heat.empty()) {
        throw std::runtime_error("prefill pass: control 31 asks under --heat none for a launch on a load laid with a "
                                 "heat: give the load's --heat");
    }
    ask.heat.clear();
    try {
        (void)dsv41_pf_launch_load(api, step, users, ask);
    } catch (const std::runtime_error &refusal) {
        if (std::string(refusal.what()).find(must) == std::string::npos) {
            throw;
        }
        std::printf("prefill pass, control 31 (the launch asked for under --heat none on a load laid with a heat): "
                    "refused before anything is written: %s, as it must\n",
                    refusal.what());
        return;
    }
    throw std::runtime_error("prefill pass: control 31's launch was not refused");
}

// The static table's fit on a layer by hand:
// chip c at place c, the homes block 0's chips, the chains blocks 1, 2 and 3's. Experts 96 and 97, chip 8's own,
// share the layer's rows: 768 rows a chain each, 24 units, 24.5 on a new copy, so chip 8 has 145 units and every
// other chip none. On a load's lanes (5 past the homes' on a block's places 4 to 7) each pair leaves for the first
// chip in run order with a lane that holds nothing yet (its 24.5 ^ 4 is less than a holder's 48.5 ^ 4 - 24.5 ^ 4),
// the last from chip 8's 25 units (25 ^ 4 - 1 is more than 24.5 ^ 4): chips 12 to 15, then 20 and 21 of the next
// block, whichever chain's the pair. With chip 12 alone holding lanes past the homes', two, expert 96's three chains
// share one copy there (chip 8's 121 ^ 4 - 97 ^ 4 and 97 ^ 4 - 73 ^ 4 are more than chip 12's 48.5 ^ 4 - 24.5 ^ 4
// and 72.5 ^ 4 - 48.5 ^ 4) and expert 97 stays with a lane free (chip 12's 97 ^ 4 - 72.5 ^ 4 is more than chip 8's
// 73 ^ 4 - 49 ^ 4).
void dsv41_pf_load_test_fit() {
    constexpr uint32_t teams = TT_DSV41_CHIP_EXPERTS, block = TT_DSV41_BLOCK_CHIPS, run = TT_DSV41_PF_RUN_LANES;
    std::vector<size_t> chain_chips(TT_EP32_CHIPS - block);
    std::iota(chain_chips.begin(), chain_chips.end(), size_t(block));
    std::vector<uint32_t> homes(block), none(chain_chips.size(), run), lanes, one = none;
    std::iota(homes.begin(), homes.end(), 0u);
    for (size_t chip : chain_chips) {
        lanes.push_back(dsv41_pf_load_lanes(chip % block < 4u ? 3u : 1u));
    }
    one[12u - block] = run + 2u;
    std::vector<std::vector<uint32_t>> heat(2u, std::vector<uint32_t>(TT_DSV41_EXPERTS));
    heat[1][96] = heat[1][97] = 1u;
    const Dsv41PfPlacement homed = dsv41_pf_placement(chain_chips, homes, none, 2u, {}),
                           spread = dsv41_pf_placement(chain_chips, homes, lanes, 2u, heat),
                           shared = dsv41_pf_placement(chain_chips, homes, one, 2u, heat);
    // An expert's places by chain as the chips whose first lane past the homes' holds it, and the pairs moved.
    const auto takes = [&](const Dsv41PfPlacement &p, uint32_t e, std::array<uint32_t, 3> chips) {
        bool there = p.placed[1].size() == chips.size();
        for (uint32_t chain = 0; there && chain < chips.size(); ++chain) {
            there = p.placed[1][chain][e] == dsv41_pf_slot(chips[chain], teams + run) &&
                    p.copies[1][chips[chain] - block].at(run) == e;
        }
        return there;
    };
    const auto moved = [&](const Dsv41PfPlacement &p) {
        uint32_t pairs = 0;
        for (uint32_t i = 0; i < p.placed[1].size() * TT_DSV41_EXPERTS; ++i) {
            const uint32_t chain = i / TT_DSV41_EXPERTS, e = i % TT_DSV41_EXPERTS;
            pairs += p.placed[1][chain][e] != homed.placed[1][chain][e] ? 1u : 0u;
        }
        return pairs;
    };
    if (!takes(spread, 96u, {12u, 13u, 14u}) || !takes(spread, 97u, {15u, 20u, 21u}) || moved(spread) != 6u ||
        !takes(shared, 96u, {12u, 12u, 12u}) || moved(shared) != 3u ||
        shared.copies[1][12u - block].size() != run + 1u) {
        throw std::runtime_error("prefill load: the static table's fit of a layer by hand fails: two experts' pairs "
                                 "each to the first chip with a lane that holds nothing, or three chains' pairs on "
                                 "one copy and a pair left where no sum falls");
    }
}

// The prefill load's plan on the host, chip c at grid place (5 c + 3) mod 32, the homes block 1's chips, a heat that
// differs by layer: the roles and the chains' order; every chain chip's lanes at the map's addresses, written out
// here, at most 4 or 9 by its buckets; every release expert held in every layer slot, none twice on a chip; the
// static table's copies past the homes', the counts the units tool's heat_copies gives on the same heat (616 pairs
// moved over the slots onto 296 copies, 403 outside their chain's block); a
// chain's place of every expert a slot that holds its strips; no lane in what a launch writes; two copies in run
// lanes laid by the load's extents and read back strip by strip; the mark a prefill load's, unlike decode's and
// another homes list's, each refused by name where the other is asked for; and the refusals: an extent outside its
// lane's run, a lane past a chip's, a chip with no bucket, homes whose experts outnumber the lanes, homes that are
// not one block, an extent in a chain chip's park or a home chip's rows' region, a launch's write in a lane.
void dsv41_pf_load_test_plan() {
    constexpr uint32_t teams = TT_DSV41_CHIP_EXPERTS, block = TT_DSV41_BLOCK_CHIPS, chips = TT_EP32_CHIPS,
                       slots = dsv41_dram_layers;
    constexpr uint64_t lane_bytes = 2488320u, runs[4] = {0x0A000000u, 0x10306000u, 0x39C00000u, 0x99E5C440u},
                       halves[2] = {0x56000000u, 0x77000000u};
    std::vector<uint32_t> places(chips), at(chips);
    for (uint32_t chip = 0; chip < chips; ++chip) {
        places[chip] = (5u * chip + 3u) % chips;
        at[places[chip]] = chip;
    }
    const auto block_chips = [&](uint32_t b) {
        return std::vector<uint32_t>(at.begin() + b * block, at.begin() + (b + 1u) * block);
    };
    std::vector<std::vector<uint32_t>> heat(slots, std::vector<uint32_t>(TT_DSV41_EXPERTS));
    for (uint32_t i = 0; i < slots * TT_DSV41_EXPERTS; ++i) {
        const uint32_t layer = i / TT_DSV41_EXPERTS, expert = i % TT_DSV41_EXPERTS;
        const uint64_t hot = (expert * 37u + layer * 101u) % 389u;
        heat[layer][expert] = uint32_t(hot * hot * hot * hot * hot * hot / 100000000u);
    }
    const Dsv41PfLoadPlan plan = dsv41_pf_load_plan(places, block_chips(1u), heat, {});
    bool laid = plan.homes == block_chips(1u) && plan.chain_chips.size() == chips - block && plan.held.size() == slots;
    const uint32_t order[3] = {0u, 2u, 3u};
    uint32_t held = 0;
    for (uint32_t i = 0; laid && i < plan.chain_chips.size(); ++i) {
        const uint32_t chip = uint32_t(plan.chain_chips[i]), place = order[i / block] * block + i % block,
                       lanes = i % block < 4u ? 4u : 9u;
        const std::vector<Dsv41PfCopy> copies = dsv41_pf_load_copies(plan, chip);
        laid = laid && chip == at[place];
        // A slot's held experts on the chip, its teams' own and its lanes', none twice.
        size_t in_lanes = 0;
        for (uint32_t slot = 0; laid && slot < slots; ++slot) {
            const std::vector<uint16_t> &of = plan.held[slot][i];
            std::set<uint32_t> experts(of.begin(), of.end());
            for (uint32_t e = 0; e < teams; ++e) {
                experts.insert(chip * teams + e);
            }
            laid = of.size() >= 4u && of.size() <= lanes && experts.size() == teams + of.size();
            in_lanes += of.size();
        }
        laid = laid && copies.size() == in_lanes;
        for (uint32_t c = 0; laid && c < copies.size(); ++c) {
            const uint32_t slot = copies[c].slot, lane = copies[c].held - teams;
            // A one-bucket chip's free half: module 1's on places 4 and 5, module 0's on 6 and 7.
            const uint64_t half =
                halves[i % block < 6u ? 1u : 0u] + uint64_t(lane - 4u) * dsv41_dram_slots * lane_bytes;
            laid = slot < slots && lane < plan.held[slot][i].size() && copies[c].expert == plan.held[slot][i][lane] &&
                   copies[c].dram == (lane < 4u ? runs[lane] : half) + slot * lane_bytes &&
                   (lane >= 4u || places[copies[c].expert / teams] / block == 1u);
        }
        held += teams * slots + uint32_t(in_lanes);
    }
    // Every expert of a home chip is in a run lane of one chain chip in every slot.
    for (uint32_t i = 0; laid && i < slots * block * teams; ++i) {
        const uint32_t slot = i / (block * teams), home = block_chips(1u)[i % (block * teams) / teams];
        uint32_t holders = 0;
        for (size_t c = 0; c < plan.chain_chips.size(); ++c) {
            const std::vector<uint16_t> &lanes = plan.held[slot][c];
            holders +=
                uint32_t(std::count(lanes.begin(), lanes.begin() + TT_DSV41_PF_RUN_LANES, home * teams + i % teams));
        }
        laid = laid && holders == 1u && held == 384u * slots + 296u;
    }
    // A chain's place of an expert in a slot is a slot of a chain chip that holds the expert's strips there: its own
    // team's, or a lane the held table gives the expert.
    constexpr uint32_t chains = chips / block - 1u;
    laid = laid && plan.placed.size() == slots;
    // The pairs the static table moved, a place in a lane past the homes', and those outside their chain's block.
    uint32_t moved = 0, outside = 0;
    for (uint32_t i = 0; laid && i < slots * chains * TT_DSV41_EXPERTS; ++i) {
        const uint32_t slot = i / (chains * TT_DSV41_EXPERTS), expert = i % TT_DSV41_EXPERTS,
                       chain = i / TT_DSV41_EXPERTS % chains, placed = plan.placed[slot][chain][expert],
                       chip = placed / TT_DSV41_PF_HELD, lane = placed % TT_DSV41_PF_HELD;
        const size_t c =
            size_t(std::find(plan.chain_chips.begin(), plan.chain_chips.end(), chip) - plan.chain_chips.begin());
        laid = c < plan.chain_chips.size() &&
               (lane < teams ? chip * teams + lane == expert
                             : lane - teams < plan.held[slot][c].size() && plan.held[slot][c][lane - teams] == expert);
        moved += lane >= teams + TT_DSV41_PF_RUN_LANES ? 1u : 0u;
        outside += lane >= teams + TT_DSV41_PF_RUN_LANES && c / block != chain ? 1u : 0u;
    }
    laid = laid && moved == 616u && outside == 403u;
    dsv41_pf_load_test_fit();
    // No lane of a chain chip meets what a launch writes there.
    for (size_t chain : plan.chain_chips) {
        for (const Dsv41PfCopy &copy : dsv41_pf_load_copies(plan, uint32_t(chain))) {
            dsv41_pf_require_launch_apart(chain, false, {{nullptr, lane_bytes, 0u, copy.dram}});
        }
    }

    // Two copies in run lanes, the second in its lane's last slot, the lane below the resident mark.
    constexpr uint32_t chip = 9, slot = slots - 1u;
    const Dsv41Placement p = dsv41_placement(chip, chip % block, TT_DSV41_SHARED_TILE_ROWS / block,
                                             plan_dsv41_moe(dsv41_nominal_workers(), 10));
    const Dsv41Strips strips = dsv41_strips(dsv41_synthetic_strips(slot));
    const std::vector<Dsv41PfCopy> copies = {dsv41_pf_load_copy(chip, 3u, slot, 1u, 40u),
                                             dsv41_pf_load_copy(chip, 3u, slot, 3u, 381u)};
    const std::vector<Dsv41Held> files = {dsv41_pf_memory_expert(slot, 40u, dsv41_chip_expert(strips, 4u)),
                                          dsv41_pf_memory_expert(slot, 381u, dsv41_chip_expert(strips, 9u))};
    Dsv41Memory memory;
    const Dsv41Dram dram = dsv41_memory_dram(memory);
    for (size_t c = 0; c < copies.size(); ++c) {
        const std::vector<Dsv41Extent> extents =
            dsv41_pf_copy_extents(p, {copies[c]}, [&](const Dsv41PfCopy &) -> const Dsv41Held & { return files[c]; });
        dsv41_pf_require_lane(chip, 3u, copies[c], extents);
        dsv41_write_extents(dram, extents);
    }
    const bool read = dsv41_pf_copy_holds(dram, p, copies[0], strips, 4u) &&
                      dsv41_pf_copy_holds(dram, p, copies[1], strips, 9u) &&
                      copies[1].dram + lane_bytes + 64u <= dsv41_dram_signature().addr;

    const Sha256::Digest resident{1u, 2u, 3u};
    const uint32_t chain = at[0];
    const Dsv41PfLoadPlan other = dsv41_pf_load_plan(places, block_chips(2u), heat, {});
    const Dsv41ResidentMark mark = dsv41_pf_load_mark(plan, false, dsv41_pf_load_copies(plan, chain), resident),
                            others = dsv41_pf_load_mark(other, false, dsv41_pf_load_copies(other, chain), resident),
                            decodes = dsv41_mark(0u, dsv41_dram_layers, resident);
    const auto refuses = [](const std::function<void()> &run, const char *by) {
        try {
            run();
        } catch (const std::runtime_error &refusal) {
            return std::string(refusal.what()).find(by) != std::string::npos;
        }
        return false;
    };
    dsv41_pf_require_loaded(chain, mark, mark);
    const bool marked =
        dsv41_pf_is_mark(mark) && dsv41_is_mark(mark) && !dsv41_pf_is_mark(decodes) && mark != others &&
        mark.signature != others.signature && mark.signature != decodes.signature &&
        refuses([&] { dsv41_pf_require_loaded(chain, decodes, mark); }, "the mark of decode's load") &&
        refuses([&] { dsv41_pf_require_loaded(chain, others, mark); }, "a prefill load of other homes") &&
        refuses([&] { dsv41_pf_require_loaded(chain, {}, mark); }, "no load's mark");
    Dsv41PfCopy past = copies[1];
    past.dram += uint32_t(lane_bytes);
    std::vector<uint32_t> nine = block_chips(1u), split = block_chips(1u);
    nine.push_back(at[0]);
    split.back() = at[0];
    const auto lay_past = [&] {
        dsv41_pf_require_lane(
            chip, 3u, past,
            dsv41_pf_copy_extents(p, {past}, [&](const Dsv41PfCopy &) -> const Dsv41Held & { return files[1]; }));
    };
    const bool refused =
        refuses(lay_past, "lies outside its lane's run") &&
        refuses([&] { (void)dsv41_pf_load_copy(chip, 3u, slot, 4u, 40u); }, "it has no lane for held expert 16") &&
        refuses([&] { (void)dsv41_pf_load_copy(chip, 1u, slot, 9u, 40u); }, "it has no lane for held expert 21") &&
        refuses([&] { (void)dsv41_pf_load_copy(chip, 0u, slot, 0u, 40u); }, "with no bucket are not laid") &&
        refuses([&] { (void)dsv41_pf_load_plan(places, nine, heat, {}); }, "outnumber the 92 lanes") &&
        refuses([&] { (void)dsv41_pf_load_plan(places, split, heat, {}); }, "not one block's") &&
        refuses(
            [&] { dsv41_pf_require_launch_apart(chip, false, {{nullptr, 64u, 0u, TT_DSV41_PF_PARK_DRAM_END - 64u}}); },
            "meets the expert stage's park") &&
        refuses([&] { dsv41_pf_require_launch_apart(chip, true, {{nullptr, 64u, 0u, TT_DSV41_ROWS_DRAM_ADDR}}); },
                "meets the rows' region") &&
        refuses([&] { dsv41_pf_require_launch_write(chip, false, copies[0].dram, 64u); },
                "lies outside what a launch writes there") &&
        refuses(
            [&] {
                dsv41_pf_require_launch_apart(chip, false, {{nullptr, 64u, 0u, TT_DSV41_PF_TOKENS_DRAM_END - 64u}});
            },
            "meets the launch's token table") &&
        refuses([&] { dsv41_pf_require_index_apart(chip, TT_DSV41_PF_TOKENS_DRAM_END - 64u, 128u); },
                "lies under the launch's token table");
    dsv41_pf_require_index_apart(chip, TT_DSV41_PF_TOKENS_DRAM_END, 64u);
    dsv41_pf_require_launch_write(chip, false, TT_DSV41_PF_TOKENS_DRAM_ADDR, sizeof(TtDsv41PfTokenHeader));
    dsv41_pf_require_launch_write(chip, false, TT_DSV41_PF_PARK_DRAM_ADDR, TT_DSV41_PARK_SLOT_BYTES);
    dsv41_pf_require_launch_write(chip, false, dsv41_engram_park(TT_DSV41_ENGRAM_MODULES - 1u, 0u, 0u),
                                  TT_DSV41_ENGRAM_PARK_JOB_BYTES);
    dsv41_pf_require_launch_write(chip, true, TT_DSV41_ROWS_DRAM_ADDR, TT_DSV41_PF_TASK_BYTES);
    // A chip's load by runs: two extents that abut on channel 0 are one run, which channel 1 holds too.
    const std::vector<Dsv41PfHeldRun> joined = dsv41_pf_held_runs(
        {{nullptr, 64u, 0u, 64u}, {nullptr, 64u, 0u, 0u}, {nullptr, 128u, 1u, 0u}, {nullptr, 64u, 1u, 256u}});
    const bool summed = joined.size() == 2u && joined[0].end == 128u && joined[0].channels == 3u &&
                        joined[1].addr == 256u && joined[1].channels == 2u && dsv41_pf_runs_bytes(joined) == 320u &&
                        dsv41_pf_runs_bytes(dsv41_pf_runs_in(joined, {64u, 288u})) == 160u;
    if (!laid || !read || !marked || !refused || !summed) {
        throw std::runtime_error(std::string("prefill load: the plan's host test fails:") + (laid ? "" : " the lay") +
                                 (read ? "" : " the read-back") + (marked ? "" : " the marks") +
                                 (refused ? "" : " the refusals") + (summed ? "" : " a chip's load by runs"));
    }
    std::printf("prefill load: the plan of one home block lays 24 chain chips' lanes at the map's addresses, 16 held "
                "on a two-bucket chip and up to 21 on a one-bucket chip, the homes' experts each in one run lane, "
                "the static table's 616 pairs on 296 copies as the units tool fits them and a layer's by hand, a "
                "chain's place of an expert a slot that holds its strips; two run lanes' copies read back "
                "by strip; a prefill mark is not decode's or another homes list's; no lane meets what a launch "
                "writes; eleven refusals by name\n");
}

} // namespace

// tt-lab dsv41-prefill-load --device (--reload | --resident) --places FILE --homes CHIP,... --heat (none | TABLE)
// --team MEMBERS --users USERS_A_CHIP --shares DIR --threads THREADS --split (chip | STRIPES_A_CHANNEL)
// --hash (files | none) --verify (mark | full | SAMPLES): a prefill Galaxy's real-weight load written (--reload) or
// checked (--resident), nothing launched.
int dsv41_prefill_load_main(int argc, char **argv) {
    try {
        const std::string action = argc > 3 ? argv[3] : "";
        if (argc > 2 && std::string(argv[2]) == "--device" && (action == "--reload" || action == "--resident") &&
            dsv41_load_flags(argc, argv, 4,
                             {"--places", "--homes", "--heat", "--team", "--users", "--shares", "--threads", "--split",
                              "--hash", "--verify"})) {
            std::vector<uint32_t> homes;
            std::stringstream list(argv[7]);
            for (std::string chip; std::getline(list, chip, ',');) {
                homes.push_back(dsv41_load_number(chip.c_str()));
            }
            const Dsv41PfLoadAsk ask = {{action == "--reload", dsv41_load_number(argv[17]),
                                         std::string(argv[19]) == "chip" ? 0u : dsv41_load_stripes(argv[19]),
                                         dsv41_load_choice("--hash", argv[21], "files", "none"), argv[23]},
                                        argv[5],
                                        homes,
                                        std::string(argv[9]) == "none" ? "" : argv[9],
                                        dsv41_load_number(argv[11]),
                                        dsv41_load_number(argv[13]),
                                        argv[15]};
            dsv41_on_galaxy([&](TtFirmwareRuntime &runtime) { dsv41_pf_reload(runtime, ask); });
            return 0;
        }
        std::fprintf(stderr, "usage: tt-lab dsv41-prefill-load --device (--reload | --resident) --places FILE "
                             "--homes CHIP,... --heat (none | TABLE) --team MEMBERS --users USERS_A_CHIP "
                             "--shares DIR --threads THREADS --split (chip | STRIPES_A_CHANNEL) "
                             "--hash (files | none) --verify (mark | full | SAMPLES)\n");
        return 2;
    } catch (const std::exception &error) {
        std::fprintf(stderr, "error: %s\n", error.what());
        return 1;
    }
}

// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// The first launch of an index layer's scan and select on a block's chips:
// a run's rows against their stream's index K on the block's 7 scanning chips, their tops in the tasks of its
// home chip H (the chip at place `home`), every row's selection compared with the proxy's. Included in tt_backend.cpp
// after the scan leaf, whose proxies and top pieces it shares.
//
// The lay. Index K's chunk c lies on the (c mod 7)-th scanning chip, in place order; a chip's whole groups before the
// run lie in 8 key blocks, resident in its scanners' L1, and its tail (the stream's last partial groups and the run's
// own keys) after them. The block's 8 shards are the 6 single chips' and the two of the doubled chip D (the chip at
// place `doubled`): its first 4 key blocks under its own place, its last 4 and its tail under H's free place. A round
// is 4 quads a q block: a q block is a chip's 8 scanners, one a key block, the last also the tail's. A round's quads
// take the block users of the 6 single chips in place order (D homes no row), 8 a chip, so a q
// block's rows have one home chip; a row's collect of a shard lies on one of the shard's collecting scanners (a
// single chip's first 6, 3 collects each at most; D's first 4 and the next 3), and its home collect keeps the row's
// top, which the scanner sends to H as a top piece. A shard's sender is its last key block's scanner of q block 0.
//
// Host-laid before the launch, each a leaf-boundary input: index K in each scanning chip's DRAM, the quads' q and
// weights there, and each chip's tail's chunks as the run leaves them on an idle tile (a round's gate is 0). Between
// the launch's start and its end the device runs alone: the host reads the tasks and the scanners' lines after it.
//
// Control 1: the first scanner that owns two rows' tops has their places swapped, so each row's tasks take the
// other's top and the compare must name those rows alone. Control 2: one collect's tau line goes to a line no sender
// reads, and the launch must stop on its shard's sender, by name.
struct Dsv41PfScan8 {
    uint32_t rows, position, ratio, home, doubled, control;
};

// Refuses a prefill scanner on the tile `coord` of `chip` when the launch's prefill image is the 64-row unit's and
// the tile gathers a half of its team's down outputs: in that map a scanner's low tables and low run lie in a
// gatherer's half rows (dsv41_prefill_map.h).
static void dsv41_pf8_refuse_gatherer(size_t chip, const Dsv41MoePlan &plan, uint32_t coord) {
    const Dsv41MemberLay lay = dsv41_prefill_image().lay;
    if (lay == dsv41_built_lay) {
        return;
    }
    for (const Dsv41Member &m : plan.members) {
        const bool gathers = dsv41_gatherer(plan, m.expert, 0u).member == m.member ||
                             dsv41_gatherer(plan, m.expert, 1u).member == m.member;
        if (m.coord == coord && gathers) {
            throw std::runtime_error("prefill scan8: " + worker_name(chip, coord) +
                                     " scans and gathers a half of its team's down outputs, and in the map of units "
                                     "of " +
                                     std::to_string(lay.unit_rows) + " rows a scanner's tables lie in those rows");
        }
    }
}

// A scanner's L1 in the regions decode's member map lends the scan (dsv41_prefill_map.h): each area whole in the
// first region with room for it, from a 64 B line.
struct Dsv41Pf8Rooms {
    std::array<uint32_t, TT_DSV41_PFS_REGIONS> use{};
    uint32_t take(uint32_t bytes, const char *what) {
        const uint32_t lines = dsv41_pfs_lines(bytes, 64u);
        for (uint32_t region = 0; region < TT_DSV41_PFS_REGIONS; ++region) {
            const uint32_t at = dsv41_pfs_region_addr[region] + use[region];
            if (at + lines <= dsv41_pfs_region_end[region]) {
                use[region] += lines;
                return at;
            }
        }
        throw std::runtime_error("prefill scan8: a scanner's " + std::string(what) + " (" + std::to_string(bytes) +
                                 " B) fit none of its lent regions, which hold " + std::to_string(use[0]) + ", " +
                                 std::to_string(use[1]) + " and " + std::to_string(use[2]) + " B");
    }
};

// A shard of a scanning chip: its place among the block's, its key blocks, those whose scanners collect, and whether
// the chip's tail is its.
struct Dsv41Pf8Shard {
    uint32_t place;
    std::vector<uint32_t> blocks, collectors;
    bool tail;
};

// A round's tables' shape on a scanner: its quads and its tail segments' groups.
using Dsv41Pf8Shape = std::array<uint32_t, 2>;

// The tables `of` a shape, which the lay made for every shape a scanner's rounds have.
template<typename Tables> static auto dsv41_pf8_shaped(const Tables &of, const Dsv41Pf8Shape &shape) {
    const auto at = of.find(shape);
    if (at == of.end()) {
        throw std::runtime_error("prefill scan8: no tables laid for a round of " + std::to_string(shape[0]) +
                                 " quads and " + std::to_string(shape[1]) + " tail groups");
    }
    return at->second;
}

struct Dsv41Pf8Scanner {
    uint32_t coord, shard, q_block, block, first, groups, tail, scores, tail_keys, tail_scores;
    // Its place among its shard's collecting scanners (its ack line's), with collects.
    uint32_t collector;
    TtDsv41StepScan d;
    std::vector<TtDsv41PfFill> reads;
    std::vector<std::array<uint32_t, 2>> collects; // segment, row
    std::vector<uint32_t> owns;
    std::vector<std::pair<uint32_t, uint32_t>> zeros;
    std::map<Dsv41Pf8Shape, std::array<uint32_t, 2>> tables; // sends, collects
    // A sender's place's tau lines and its swap's flags.
    uint32_t send, swap_flags;
    Dsv41Pf8Rooms rooms;
};

// A (shard, q block, segment, row)'s collect: its scanner, its sources' slots there (one run) and their count lines,
// its job entry, and its sources' table for each shape.
struct Dsv41Pf8Collect {
    size_t member;
    std::vector<uint32_t> slots;
    uint32_t counts;
    TtDsv41ScanCollect at;
    std::map<Dsv41Pf8Shape, uint32_t> sources;
};

// A scanning chip of the launch: its chip, its shards, its scanners by member and its collects.
struct Dsv41Pf8Chip {
    size_t chip;
    uint32_t holder;
    std::vector<Dsv41Pf8Shard> shards;
    std::vector<Dsv41Pf8Scanner> scanners;
    std::vector<Dsv41Pf8Collect> collects;
};

void dsv41_prefill_scan8_bench(TtSimApi &api, const Dsv41Step &step, const EthPorts &ports, const Dsv41PfScan8 &run) {
    constexpr uint32_t places = TT_DSV41_BLOCK_CHIPS, chips = TT_DSV41_PFS_CELL_CHIPS,
                       key_blocks = TT_DSV41_PFS_KEY_BLOCKS, segments = TT_DSV41_PFS_SEGMENTS,
                       kept = TT_DSV41_PF_JOB_ROWS, spans = dsv41_index_q_spans(kept),
                       slot_bytes = dsv41_scan_slot_bytes(kept, false), chunk_keys = TT_DSV41_INDEX_CHUNK_KEYS,
                       group_keys = 2u * chunk_keys, chunk_bytes = TT_DSV41_INDEX_CHUNK_BYTES,
                       units = TT_DSV41_ROW_UNITS, stride = chips * chunk_keys, users = dsv41_pf_tops_users,
                       block_rows = dsv41_block_rows(users), timed = 3u;
    constexpr uint64_t base = dsv41_dram_leaf_scratch;
    constexpr Dsv41Shape shape = ::dsv41_shape(users, kept);
    if (step.chips.size() != TT_EP32_CHIPS || run.home >= places || run.doubled >= places || run.home == run.doubled ||
        run.rows == 0u || run.rows > TT_DSV41_PF_MAX_ROWS || (run.ratio != 1u && run.ratio != 2u) || run.control > 2u) {
        throw std::runtime_error("prefill scan8: the step's " + std::to_string(TT_EP32_CHIPS) +
                                 " chips, a home place and another, doubled, of the first block's " +
                                 std::to_string(places) + ", rows 1 to " + std::to_string(TT_DSV41_PF_MAX_ROWS) +
                                 ", ratio 1 or 2, a control 1 or 2");
    }
    const auto chip_at = [&](uint32_t place) { return size_t(step.block_chips[place]); };
    const size_t home = chip_at(run.home);
    // The scanning places in order, and those whose chips home rows.
    std::vector<uint32_t> scan_places, home_places;
    for (uint32_t p = 0; p < places; ++p) {
        if (p != run.home) {
            scan_places.push_back(p);
        }
        if (p != run.home && p != run.doubled) {
            home_places.push_back(p);
        }
    }
    const uint32_t chip_users = shape.chip_rows / kept, round_quads = uint32_t(home_places.size()) * chip_users,
                   q_blocks = round_quads / segments;
    // The stream's entries before the run and after it, a chip's whole groups before the run, and the entries a row
    // at position p sees: those its position completes, its own included.
    const uint32_t before = run.position / run.ratio, after = (run.position + run.rows) / run.ratio,
                   groups = before / (chips * group_keys), quads = dsv41_pf_jobs(run.position, run.rows),
                   rounds = (quads + round_quads - 1u) / round_quads;
    const auto seen = [&](uint32_t p) { return std::min(after, (p + 1u) / run.ratio); };
    const auto quad_position = [&](uint32_t u) { return (run.position / kept + u) * kept; };
    if (dsv41_pf_selects_all(seen(run.position)) || groups < TT_DSV41_SELECT_CHUNK_GROUPS) {
        throw std::runtime_error("prefill scan8: a stream of " + std::to_string(before) +
                                 " entries before the run: a row that selects all it sees, or a chip of under " +
                                 std::to_string(TT_DSV41_SELECT_CHUNK_GROUPS) +
                                 " whole groups (its rows' keys their entries'), is the scan leaf's");
    }
    const auto block_groups = [&](uint32_t block) {
        return (block + 1u) * groups / key_blocks - block * groups / key_blocks;
    };
    // A chip's tail's groups with an entry below `edge`: its groups past the whole ones.
    const auto tail_groups = [&](uint32_t chip, uint32_t edge) {
        const uint32_t chunks = (edge + chunk_keys - 1u) / chunk_keys,
                       mine = chunks > chip ? (chunks - chip - 1u) / chips + 1u : 0u, to = (mine + 1u) / 2u;
        return to > groups ? to - groups : 0u;
    };
    uint32_t tail_most = 0;
    for (uint32_t i = 0; i < chips; ++i) {
        tail_most = std::max(tail_most, tail_groups(i, after));
    }
    const uint32_t tail_chunks = 2u * tail_most,
                   stripes = (2u * groups + uint32_t(bh_dram_channels) - 1u) / uint32_t(bh_dram_channels);
    if (rounds > TT_DSV41_PFS_MAX_ROUNDS || tail_chunks > TT_DSV41_PFH_MAX_CHUNKS) {
        throw std::runtime_error("prefill scan8: " + std::to_string(rounds) + " rounds, past a scanner's " +
                                 std::to_string(TT_DSV41_PFS_MAX_ROUNDS) + ", or a tail of " +
                                 std::to_string(tail_most) + " groups a chip, past an idle tile's");
    }
    const uint32_t key_kind = dsv41_select_seconds(groups) ? TT_DSV41_SELECT_KEYS_SECONDS : TT_DSV41_SELECT_KEYS_MAXIMA,
                   key_slot = dsv41_select_slot_bytes(key_kind, false);
    // The quads' q in DRAM past the run's tasks and blocks, as the leaf lays them.
    const uint32_t q_dram = dsv41_pf_block_dram(dsv41_pf_task_dram(run.rows + TT_BH_DRAM_CHANNELS - 1u, 0u),
                                                quads + TT_BH_DRAM_CHANNELS - 1u);
    if (uint64_t(dsv41_pfs_q_dram(q_dram, quads + TT_BH_DRAM_CHANNELS - 1u)) >
        dsv41_dram_region(dsv41_dram_region_rows).end) {
        throw std::runtime_error("prefill scan8: the quads' q pass the rows' region");
    }
    // A round's quads, in order: its k-th is q block k / 4's segment k % 4, and block user `block_user(k)`.
    const auto round_count = [&](uint32_t round) { return std::min(round_quads, quads - round * round_quads); };
    const auto q_quads = [&](uint32_t q, uint32_t round) {
        const uint32_t n = round_count(round);
        return n > q * segments ? std::min(segments, n - q * segments) : 0u;
    };
    const auto run_quad = [&](uint32_t q, uint32_t t, uint32_t round) {
        return round * round_quads + q * segments + t;
    };
    const auto home_place = [&](uint32_t q) { return home_places[q * segments / chip_users]; };
    const auto block_row = [&](uint32_t q, uint32_t t, uint32_t r) {
        const uint32_t k = q * segments + t;
        return dsv41_chip_block_user(shape, home_place(q), k % chip_users) * kept + r;
    };
    // The run's row of quad u's row r (none: the quad's rows before or past the run).
    const auto run_row = [&](uint32_t u, uint32_t r) -> std::optional<uint32_t> {
        const uint32_t p = quad_position(u) + r;
        return p < run.position || p >= run.position + run.rows ? std::nullopt
                                                                : std::optional<uint32_t>(p - run.position);
    };
    // The groups of a chip's tail segments in a round of a q block: through the round's last row's edge, one at least
    // where the chip has a tail.
    const auto round_tail = [&](uint32_t chip, uint32_t q, uint32_t round) {
        const uint32_t n = q_quads(q, round);
        return n == 0u || tail_groups(chip, after) == 0u
                   ? 0u
                   : std::max(1u, tail_groups(chip, seen(quad_position(run_quad(q, n - 1u, round)) + kept - 1u)));
    };
    const auto shape_of = [&](uint32_t chip, uint32_t q, uint32_t round) {
        return Dsv41Pf8Shape{q_quads(q, round), round_tail(chip, q, round)};
    };
    // A quad's tail segment's mask on a chip whose segment is `tail` groups: its rows' edges, and the groups from the
    // first that a row does not see whole.
    const auto mask_of = [&](uint32_t chip, uint32_t u, uint32_t tail) {
        TtDsv41ScanMask mask{};
        for (uint32_t r = 0; r < TT_DSV41_MAX_USER_ROWS; ++r) {
            mask.hi[r] = seen(quad_position(u) + std::min(r, kept - 1u));
        }
        uint32_t whole = 0;
        while (whole < tail && ((2u * (groups + whole) + 1u) * chips + chip + 1u) * chunk_keys <= mask.hi[0]) {
            ++whole;
        }
        mask.groups = std::max(1u, tail - whole);
        if (mask.groups > 2u) {
            throw std::runtime_error("prefill scan8: a round's rows leave " + std::to_string(mask.groups) +
                                     " groups of a chip's tail partly hidden from quad " + std::to_string(u) +
                                     ", past the kernel's mask");
        }
        return mask;
    };

    // The stream and the run: each chip's chunks in order as index K holds them after the run (its whole groups',
    // then its tail's), the quads' q, and the run's own keys placed in the tail.
    std::mt19937 random(9408u);
    std::vector<std::vector<uint8_t>> keys(chips);
    for (uint32_t i = 0; i < chips; ++i) {
        for (uint32_t k = 0; k < 2u * groups; ++k) {
            dsv41_random_bfp4(random, keys[i], chunk_bytes, TT_DSV41_INDEX_CHUNKS * 2u * 16u);
        }
    }
    std::vector<Dsv41ScanUser> q_users;
    for (uint32_t u = 0; u < quads; ++u) {
        q_users.push_back(dsv41_random_scan_user(random, spans));
    }
    const Dsv41PfMade made = dsv41_pf_made(run.position, run.rows, run.ratio, nullptr);
    if (made.first != before || made.end() != after) {
        throw std::runtime_error("prefill scan8: the run's entries are not those from the stream's last");
    }
    std::vector<std::vector<std::vector<uint8_t>>> tail(chips);
    for (uint32_t i = 0; i < chips; ++i) {
        for (uint32_t c = 0; c < tail_chunks; ++c) {
            std::vector<uint8_t> chunk;
            if (((2u * groups + c) * chips + i) * chunk_keys < before) {
                dsv41_random_bfp4(random, chunk, chunk_bytes, TT_DSV41_INDEX_CHUNKS * 2u * 16u);
            }
            chunk.resize(chunk_bytes, 0u);
            tail[i].push_back(chunk);
        }
    }
    for (uint32_t j = 0; j < made.entries.size(); ++j) {
        const uint32_t e = made.first + j, chunk = e / chunk_keys;
        dsv41_index_key_into(tail[chunk % chips].at(chunk / chips - 2u * groups), e % chunk_keys,
                             dsv41_pf_made_key(made, j));
    }
    for (uint32_t i = 0; i < chips; ++i) {
        for (const std::vector<uint8_t> &chunk : tail[i]) {
            keys[i].insert(keys[i].end(), chunk.begin(), chunk.end());
        }
    }

    // The scanning chips: their shards, scanners and collects, each scanner's areas in its lent regions.
    std::vector<Dsv41Pf8Chip> scan(chips);
    const auto member_of = [&](uint32_t q, uint32_t block) { return size_t(q * key_blocks + block); };
    const auto collect_at = [&](Dsv41Pf8Chip &c, uint32_t shard, uint32_t q, uint32_t t,
                                uint32_t r) -> Dsv41Pf8Collect & {
        return c.collects[((shard * q_blocks + q) * segments + t) * kept + r];
    };
    // A shard's sender: its last key block's scanner of q block 0, which has a quad in every round.
    const auto sender_of = [&](const Dsv41Pf8Shard &shard) { return member_of(0u, shard.blocks.back()); };
    for (uint32_t i = 0; i < chips; ++i) {
        Dsv41Pf8Chip &c = scan[i];
        c.chip = chip_at(scan_places[i]);
        const Dsv41StepChip &of = step.chips[c.chip];
        if (of.plan.members.size() < q_blocks * key_blocks) {
            throw std::runtime_error("prefill scan8: chip " + std::to_string(c.chip) + " has " +
                                     std::to_string(of.plan.members.size()) + " members for " +
                                     std::to_string(q_blocks * key_blocks) + " scanners");
        }
        c.holder = of.owners[0];
        const bool tailed = tail_groups(i, after) != 0u;
        if (scan_places[i] == run.doubled) {
            c.shards = {{run.doubled, {0u, 1u, 2u, 3u}, {0u, 1u, 2u, 3u}, false},
                        {run.home, {4u, 5u, 6u, 7u}, {4u, 5u, 6u}, tailed}};
        } else {
            c.shards = {{scan_places[i], {0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u}, {0u, 1u, 2u, 3u, 4u, 5u}, tailed}};
        }
        c.scanners.resize(q_blocks * key_blocks);
        c.collects.resize(c.shards.size() * q_blocks * segments * kept);
        for (size_t m = 0; m < c.scanners.size(); ++m) {
            Dsv41Pf8Scanner &s = c.scanners[m];
            s.coord = of.plan.members[m].coord;
            s.q_block = uint32_t(m) / key_blocks;
            s.block = uint32_t(m) % key_blocks;
            s.shard = s.block < c.shards[0].blocks.size() ? 0u : 1u;
            s.first = s.block * groups / key_blocks;
            s.groups = block_groups(s.block);
            s.tail = s.block + 1u == key_blocks ? tail_groups(i, after) : 0u;
            const Dsv41Pf8Shard &shard = c.shards[s.shard];
            const uint32_t sources = uint32_t(shard.blocks.size()) + (shard.tail ? 1u : 0u),
                           parts = 1u + (s.tail ? 1u : 0u), rows = segments * kept, items = rows * parts,
                           pairs = segments * (dsv41_select_pairs(s.groups) + dsv41_select_pairs(s.tail));
            std::set<Dsv41Pf8Shape> shapes;
            for (uint32_t r = 0; r < rounds; ++r) {
                if (q_quads(s.q_block, r) != 0u) {
                    shapes.insert(shape_of(i, s.q_block, r));
                }
            }
            const auto zeroed = [&](uint32_t bytes, const char *what) {
                const uint32_t at = s.rooms.take(bytes, what);
                s.zeros.push_back({at, bytes});
                return at;
            };
            TtDsv41ScanJob &k = s.d.job;
            k.kind = TT_EP32_KIND_DSV41_SCAN;
            k.passes = 1u;
            k.spans = spans;
            for (uint32_t ch = 0; ch < bh_dram_channels; ++ch) {
                k.coord[ch] = dram_endpoint(ch, uint32_t(m % TT_BH_DRAM_ENDPOINTS)).coord;
            }
            for (uint32_t p = 0; p < places; ++p) {
                k.router_coord[p] = of.routers[p];
            }
            const uint32_t keys_at = s.rooms.take(s.groups * TT_DSV41_SCAN_GROUP_BYTES, "key block");
            if (keys_at != TT_DSV41_PFS_KEYS_ADDR) {
                throw std::runtime_error("prefill scan8: a scanner's key block is not its first area");
            }
            for (uint32_t ck = 0; ck < 2u * s.groups; ++ck) {
                const std::array<uint32_t, 2> from = dsv41_index_stripe_at(base, stripes, 0u, 2u * s.first + ck);
                s.reads.push_back({k.coord[from[0]], from[1], chunk_bytes, keys_at + ck * chunk_bytes});
            }
            if (s.reads.size() > TT_DSV41_PFS_MAX_READS) {
                throw std::runtime_error("prefill scan8: a key block of " + std::to_string(s.reads.size()) + " reads");
            }
            s.scores = s.rooms.take(segments * s.groups * slot_bytes, "key block's slots");
            s.tail_keys = s.tail ? s.rooms.take(s.tail * TT_DSV41_SCAN_GROUP_BYTES, "tail's keys") : 0u;
            s.tail_scores = s.tail ? s.rooms.take(segments * s.tail * slot_bytes, "tail's slots") : 0u;
            k.staged_addr = s.rooms.take(
                TT_DSV41_SELECT_LINES + pairs * kept * dsv41_select_staged_bytes(key_kind, false), "staged keys");
            k.taus_addr = zeroed(16u * items, "tau lines");
            k.pool_survivors = dsv41_pool_word(dsv41_select_pool_room(TT_DSV41_SELECT_SHARD_SURVIVORS * rows));
            k.region_keep = TT_DSV41_SELECT_SHARD_SURVIVORS;
            const uint32_t pool = dsv41_select_pool_bytes(k.pool_survivors);
            k.survivors_addr = s.rooms.take(pool + items * TT_DSV41_SELECT_ROW_LINES_BYTES, "pool and row lines");
            k.row_lines_addr = k.survivors_addr + pool;
            s.zeros.push_back({k.row_lines_addr, items * TT_DSV41_SELECT_ROW_LINES_BYTES});
            k.scratch_addr = s.rooms.take(TT_DSV41_SELECT_SCRATCH_BYTES, "select scratch");
            k.slots_addr = s.rooms.take(dsv41_select_slots_times_bytes, "slots and times");
            k.times_addr = k.slots_addr + 16u;
            k.ready_addr = TT_DSV41_PFS_READY_ADDR;
            k.through = TT_DSV41_SELECT_THROUGH_COLLECT;
            k.emit_bytes = TT_DSV41_SWAP_EMIT_BYTES;
            k.d_groups = 2u;
            k.d_addr = s.rooms.take(k.d_groups * spans * TT_DSV41_SCAN_D_SPAN_BYTES + 16u, "dots");
            k.cycles_addr = k.d_addr + k.d_groups * spans * TT_DSV41_SCAN_D_SPAN_BYTES;
            for (uint32_t ti = 0; ti < segments * kept; ++ti) {
                if (std::find(shard.collectors.begin(), shard.collectors.end(), s.block) != shard.collectors.end() &&
                    shard.collectors[ti % shard.collectors.size()] == s.block) {
                    s.collects.push_back({ti / kept, ti % kept});
                }
            }
            if (s.collects.size() > TT_DSV41_SELECT_COLLECTS || s.collects.size() * sources > TT_DSV41_SELECT_SOURCES) {
                throw std::runtime_error("prefill scan8: a scanner's collects or their sources pass the select's");
            }
            for (const Dsv41Pf8Shape &sh : shapes) {
                const uint32_t sends =
                    s.rooms.take(sh[0] * parts * kept * uint32_t(sizeof(TtDsv41SelectSend)), "sends");
                s.tables[sh] = {sends, s.collects.empty()
                                           ? 0u
                                           : s.rooms.take(uint32_t(s.collects.size() * sizeof(TtDsv41ScanCollect)),
                                                          "collects' table")};
            }
            s.owns.assign(TT_DSV41_SELECT_COLLECTS, TT_DSV41_PFS_NOT_OWNED);
            const bool homes = !s.collects.empty() && home_place(s.q_block) == shard.place;
            for (size_t ci = 0; ci < s.collects.size(); ++ci) {
                const uint32_t t = s.collects[ci][0], r = s.collects[ci][1];
                Dsv41Pf8Collect &plan = collect_at(c, s.shard, s.q_block, t, r);
                plan.member = m;
                plan.at = {};
                plan.at.row = uint16_t(block_row(s.q_block, t, r));
                plan.at.sources = sources;
                plan.at.shard = shard.place;
                plan.at.home = uint16_t(home_place(s.q_block));
                for (const Dsv41Pf8Shape &sh : shapes) {
                    plan.sources[sh] =
                        s.rooms.take(sources * uint32_t(sizeof(TtDsv41SelectSource)), "collect's sources");
                }
                uint32_t slots = 0;
                for (uint32_t b = 0; b < sources; ++b) {
                    plan.slots.push_back(slots);
                    slots += key_slot *
                             dsv41_select_pairs(b < shard.blocks.size() ? block_groups(shard.blocks[b]) : tail_most);
                }
                const uint32_t slots_at = zeroed(slots + 16u * sources, "collect's keys");
                for (uint32_t &slot : plan.slots) {
                    slot += slots_at;
                }
                plan.counts = slots_at + slots;
                plan.at.tau_addr = zeroed(16u * (places + 1u), "collect's tau lines");
                plan.at.lines_addr = s.rooms.take(places * uint32_t(sizeof(TtDsv41SelectPeer)), "collect's lines");
                plan.at.survivors_addr =
                    s.rooms.take(8u * TT_DSV41_SELECT_SHARD_SURVIVORS + 16u * sources, "collect's region");
                s.zeros.push_back({dsv41_select_flag(plan.at, 0u), 16u * sources});
                if (homes) {
                    plan.at.home_addr = plan.at.selector_addr =
                        s.rooms.take(TT_DSV41_SELECT_HOME_TOP_BYTES, "home collect's result");
                    s.zeros.push_back({plan.at.home_addr + TT_DSV41_SELECT_HOME_LINES_AT, 16u * places});
                    s.owns[ci] = dsv41_pfs_own(t, r);
                }
            }
            if (!s.collects.empty()) {
                k.kth_addr = zeroed(TT_DSV41_SELECT_KTH_BYTES, "k-th area");
                k.swap_lines_addr = s.rooms.take(dsv41_select_swap_area_bytes(uint32_t(s.collects.size()), homes),
                                                 "swap copies and emit runs");
            }
        }
        // Each shard's collecting scanners in q block and collector order (a round's are a prefix), and its sender's
        // areas: the tau lines by place and block row, its done line, a scratch line a place and an ack line a
        // collector; its collectors' table; the swap lines in whole pieces, their flags and the stamps' line.
        for (uint32_t sh = 0; sh < c.shards.size(); ++sh) {
            const Dsv41Pf8Shard &shard = c.shards[sh];
            const uint32_t collectors = q_blocks * uint32_t(shard.collectors.size());
            Dsv41Pf8Scanner &sender = c.scanners[sender_of(shard)];
            sender.send = sender.rooms.take(16u * (places * block_rows + 1u + places + collectors), "sender's lines");
            sender.zeros.push_back({sender.send, 16u * (places * block_rows + 1u + places + collectors)});
            sender.d.send_addr = sender.send;
            sender.d.collectors_addr =
                sender.rooms.take(collectors * uint32_t(sizeof(TtDsv41SelectPeer)), "sender's collectors");
            const uint32_t swap =
                sender.rooms.take(dsv41_swap_pieces(block_rows) * TT_DSV41_SWAP_PIECE_BYTES, "sender's swap lines");
            sender.swap_flags = sender.rooms.take(16u * block_rows + 16u, "sender's swap flags");
            sender.zeros.push_back({sender.swap_flags, 16u * block_rows + 16u});
            const uint32_t done = sender.send + 16u * places * block_rows;
            for (uint32_t q = 0; q < q_blocks; ++q) {
                for (uint32_t b : shard.blocks) {
                    Dsv41Pf8Scanner &s = c.scanners[member_of(q, b)];
                    const auto at = std::find(shard.collectors.begin(), shard.collectors.end(), b);
                    s.collector = q * uint32_t(shard.collectors.size()) + uint32_t(at - shard.collectors.begin());
                    s.d.job.swap_coord = sender.coord;
                    s.d.job.swap_addr = swap;
                    s.d.job.swap_flags_addr = sender.swap_flags;
                    if (at == shard.collectors.end()) {
                        continue;
                    }
                    s.d.job.lines_flag_coord = sender.coord;
                    s.d.job.lines_flag_addr = done;
                    s.d.job.lines_ack_addr = done + 16u * (1u + places + s.collector);
                }
            }
        }
    }

    // A scanner's round: its quads' segments of its key block, then of the tail, the tails' masks, its collects
    // (those of its quads) and the tables of its shape; a sender's also its shard's collectors with a collect in the
    // round and the block users no chip scans.
    const auto round_of = [&](uint32_t i, size_t m, uint32_t r) {
        const Dsv41Pf8Chip &c = scan[i];
        const Dsv41Pf8Scanner &s = c.scanners[m];
        const Dsv41Pf8Shard &shard = c.shards[s.shard];
        const uint32_t n = q_quads(s.q_block, r), tail_r = s.tail ? round_tail(i, s.q_block, r) : 0u;
        TtDsv41PfScanRound round{};
        round.quads = n;
        if (n == 0u) {
            return round;
        }
        round.bases = uint16_t(n);
        round.tails = uint16_t(tail_r ? n : 0u);
        const std::array<uint32_t, 2> tables = dsv41_pf8_shaped(s.tables, shape_of(i, s.q_block, r));
        round.sends_addr = tables[0];
        round.collects_addr = tables[1];
        round.collects =
            uint16_t(std::count_if(s.collects.begin(), s.collects.end(), [&](const auto &tr) { return tr[0] < n; }));
        if (m == sender_of(shard)) {
            for (uint32_t q = 0; q < q_blocks; ++q) {
                for (uint32_t b : shard.collectors) {
                    const Dsv41Pf8Scanner &of = c.scanners[member_of(q, b)];
                    round.acks += std::any_of(of.collects.begin(), of.collects.end(),
                                              [&](const auto &tr) { return tr[0] < q_quads(q, r); });
                }
            }
            round.unscanned[0] = round.unscanned[1] = ~0u;
            for (uint32_t k = 0; k < round_count(r); ++k) {
                const uint32_t user = block_row(k / segments, k % segments, 0u) / kept;
                round.unscanned[user / 32u] &= ~(1u << user % 32u);
            }
        }
        const uint32_t at = TT_DSV41_PFS_ROUNDS_ADDR + r * uint32_t(sizeof(TtDsv41PfScanRound));
        for (uint32_t t = 0; t < n; ++t) {
            const uint32_t u = run_quad(s.q_block, t, r);
            round.quad[t] = uint16_t(u);
            TtDsv41ScanSegment seg{};
            seg.q_addr = dsv41_pfs_q(t);
            seg.w_addr = seg.q_addr + spans * TT_DSV41_SCAN_SPAN_BYTES;
            seg.keys_addr = TT_DSV41_PFS_KEYS_ADDR;
            seg.groups = uint16_t(s.groups);
            seg.key_kind = uint16_t(key_kind);
            seg.scores_addr = s.scores + t * s.groups * slot_bytes;
            seg.first_position = (chips * 2u * s.first + i) * chunk_keys;
            seg.chunk_stride = stride;
            seg.pinned = ~0u;
            seg.held = s.groups;
            seg.first_group = s.first;
            round.segment[t] = seg;
            if (tail_r == 0u) {
                continue;
            }
            TtDsv41ScanSegment &last = round.segment[n + t] = seg;
            last.keys_addr = s.tail_keys;
            last.groups = uint16_t(tail_r);
            last.scores_addr = s.tail_scores + t * s.tail * slot_bytes;
            last.first_position = (chips * 2u * groups + i) * chunk_keys;
            last.held = tail_r;
            last.first_group = groups;
            last.mask_addr = at + uint32_t(offsetof(TtDsv41PfScanRound, mask)) + t * uint32_t(sizeof(TtDsv41ScanMask));
            round.mask[t] = mask_of(i, u, tail_r);
        }
        return round;
    };
    const auto last_round = [&](const Dsv41Pf8Scanner &s) {
        uint32_t r = rounds;
        while (r != 0u && q_quads(s.q_block, r - 1u) == 0u) {
            --r;
        }
        return r;
    };
    // The run's top pieces in the order of their flag lines: a scanner's round's from the round's `tops` on, its owned
    // rows TT_DSV41_PF_TOP_ROWS a piece in its collects' order (pf_scan_tops). Control 1 is of the first scanner that
    // owns two results: `swapped` the rows it has take each other's top.
    std::vector<Dsv41PfTopPiece> top_pieces;
    std::vector<std::array<uint32_t, 2>> swapped;
    bool controlled = false;
    std::string unsent;
    const auto owned_rows = [&](const TtDsv41PfScanRound &round, const std::vector<uint32_t> &owns) {
        std::vector<uint32_t> rows;
        for (uint32_t ci = 0; ci < round.collects; ++ci) {
            const std::optional<uint32_t> row = owns[ci] == TT_DSV41_PFS_NOT_OWNED
                                                    ? std::nullopt
                                                    : run_row(round.quad[owns[ci] >> 8], owns[ci] & 0xFFu);
            if (row) {
                rows.push_back(*row);
            }
        }
        return rows;
    };
    for (uint32_t i = 0; i < chips; ++i) {
        Dsv41Pf8Chip &c = scan[i];
        for (size_t m = 0; m < c.scanners.size(); ++m) {
            hold_ep32_worker(api, c.chip, c.scanners[m].coord);
        }
        hold_ep32_worker(api, c.chip, c.holder);
        dsv41_clear_resident(api, c.chip);
        for (size_t m = 0; m < c.scanners.size(); ++m) {
            Dsv41Pf8Scanner &s = c.scanners[m];
            const Dsv41Pf8Shard &shard = c.shards[s.shard];
            const Dsv41Pf8Scanner &sender = c.scanners[sender_of(shard)];
            const uint32_t parts = 1u + (s.tail ? 1u : 0u), base_sources = uint32_t(shard.blocks.size());
            // Control 2: this collect's tau line to a line of its own scanner, which no sender reads.
            const bool lost = run.control == 2u && unsent.empty() && !s.collects.empty();
            for (const std::array<uint32_t, 2> &tr : s.collects) {
                Dsv41Pf8Collect &plan = collect_at(c, s.shard, s.q_block, tr[0], tr[1]);
                std::vector<TtDsv41SelectPeer> lines;
                for (uint32_t p = 0; p < places; ++p) {
                    lines.push_back({sender.coord, sender.send + 16u * (p * block_rows + plan.at.row)});
                }
                plan.at.out_coord = sender.coord;
                plan.at.out_addr = lines[shard.place].exchange_addr;
                if (lost && unsent.empty()) {
                    plan.at.out_coord = s.coord;
                    plan.at.out_addr = s.rooms.take(16u, "control's line");
                    unsent = "chip " + std::to_string(c.chip) + " place " + std::to_string(shard.place) +
                             "'s sender lacks block row " + std::to_string(plan.at.row) + "'s tau line";
                }
                write_tile_bytes(api, c.chip, s.coord, plan.at.lines_addr, lines.data(),
                                 lines.size() * sizeof(lines[0]));
            }
            for (const auto &[sh, tables] : s.tables) {
                const uint32_t n = sh[0];
                std::vector<TtDsv41SelectSend> sends;
                for (uint32_t item = 0; item < n * parts * kept; ++item) {
                    const Dsv41Pf8Collect &to = collect_at(c, s.shard, s.q_block, item / kept % n, item % kept);
                    const uint32_t b = item < n * kept
                                           ? uint32_t(std::find(shard.blocks.begin(), shard.blocks.end(), s.block) -
                                                      shard.blocks.begin())
                                           : base_sources;
                    sends.push_back(
                        {c.scanners[to.member].coord, to.slots[b], to.counts + 16u * b, dsv41_select_flag(to.at, b)});
                }
                std::vector<TtDsv41ScanCollect> mine;
                for (const std::array<uint32_t, 2> &tr : s.collects) {
                    if (tr[0] >= n) {
                        continue;
                    }
                    const Dsv41Pf8Collect &plan = collect_at(c, s.shard, s.q_block, tr[0], tr[1]);
                    std::vector<TtDsv41SelectSource> from;
                    for (uint32_t b = 0; b < plan.at.sources; ++b) {
                        const bool tailed = b == base_sources;
                        const Dsv41Pf8Scanner &of =
                            c.scanners[member_of(s.q_block, tailed ? key_blocks - 1u : shard.blocks[b])];
                        const TtDsv41ScanJob &job = of.d.job;
                        const uint32_t item = ((tailed ? n : 0u) + tr[0]) * kept + tr[1];
                        const uint32_t held = tailed ? sh[1] : of.groups,
                                       scores = tailed ? of.tail_scores + tr[0] * of.tail * slot_bytes
                                                       : of.scores + tr[0] * of.groups * slot_bytes;
                        from.push_back({plan.slots[b], plan.counts + 16u * b, uint16_t(held), uint16_t(key_kind),
                                        of.coord, job.taus_addr + 16u * item, job.survivors_addr,
                                        job.row_lines_addr + item * TT_DSV41_SELECT_ROW_LINES_BYTES +
                                            TT_DSV41_SELECT_ROW_PULLED_AT,
                                        scores, 0u, 0u, uint16_t(held), 0u, uint8_t(tr[1])});
                    }
                    const uint32_t sources_at = dsv41_pf8_shaped(plan.sources, sh);
                    write_tile_bytes(api, c.chip, s.coord, sources_at, from.data(), from.size() * sizeof(from[0]));
                    mine.push_back(plan.at);
                    mine.back().sources_addr = sources_at;
                }
                write_tile_bytes(api, c.chip, s.coord, tables[0], sends.data(),
                                 sends.size() * sizeof(TtDsv41SelectSend));
                write_tile_bytes(api, c.chip, s.coord, tables[1], mine.data(),
                                 mine.size() * sizeof(TtDsv41ScanCollect));
            }
            if (s.d.collectors_addr) {
                std::vector<TtDsv41SelectPeer> collectors;
                for (uint32_t q = 0; q < q_blocks; ++q) {
                    for (uint32_t b : shard.collectors) {
                        const Dsv41Pf8Scanner &of = c.scanners[member_of(q, b)];
                        collectors.push_back({of.coord, of.d.job.times_addr + TT_DSV41_SELECT_LINES_IN_AT});
                    }
                }
                write_tile_bytes(api, c.chip, s.coord, s.d.collectors_addr, collectors.data(),
                                 collectors.size() * sizeof(collectors[0]));
            }
            // `given`: the table the scanner is given; the launch's pieces are counted by it.
            std::vector<uint32_t> given = s.owns;
            const bool control =
                run.control == 1u && !controlled &&
                std::count_if(given.begin(), given.end(), [](uint32_t o) { return o != TT_DSV41_PFS_NOT_OWNED; }) > 1;
            if (control) {
                std::swap(given[0], given[1]);
                controlled = true;
            }
            std::vector<TtDsv41PfScanRound> table(rounds);
            for (uint32_t r = 0; r < rounds; ++r) {
                table[r] = round_of(i, m, r);
                const std::vector<uint32_t> rows = owned_rows(table[r], given), plain = owned_rows(table[r], s.owns);
                table[r].tops = uint16_t(top_pieces.size());
                for (size_t at = 0; at < rows.size(); at += TT_DSV41_PF_TOP_ROWS) {
                    top_pieces.push_back(
                        {worker_name(c.chip, s.coord),
                         r,
                         {rows.begin() + at, rows.begin() + std::min<size_t>(at + TT_DSV41_PF_TOP_ROWS, rows.size())},
                         shard.place});
                }
                for (size_t at = 0; at < rows.size() && at < plain.size(); ++at) {
                    if (rows[at] != plain[at]) {
                        swapped.push_back({rows[at], plain[at]});
                    }
                }
            }
            dsv41_pf8_refuse_gatherer(c.chip, step.chips[c.chip].plan, s.coord);
            write_tile_bytes(api, c.chip, s.coord, TT_DSV41_PFS_ROUNDS_ADDR, table.data(),
                             table.size() * sizeof(table[0]));
            write_tile_bytes(api, c.chip, s.coord, TT_DSV41_PFS_OWNS_ADDR, given.data(), given.size() * 4u);
            write_tile_bytes(api, c.chip, s.coord, TT_DSV41_PFS_READS_ADDR, s.reads.data(),
                             s.reads.size() * sizeof(TtDsv41PfFill));
            write_tile_bytes(api, c.chip, s.coord, TT_DSV41_PFS_STEP_ADDR, &s.d, sizeof(s.d));
        }
    }
    if (top_pieces.size() + TT_DSV41_PFS_TOP_PIECES > TT_DSV41_PF_TOP_PIECES) {
        throw std::runtime_error("prefill scan8: the run's " + std::to_string(top_pieces.size()) +
                                 " top pieces pass the dealer's " + std::to_string(TT_DSV41_PF_TOP_PIECES) +
                                 " flag lines, less a scanner's round's");
    }
    if ((run.control == 1u && swapped.empty()) || (run.control == 2u && unsent.empty())) {
        throw std::runtime_error("prefill scan8: control " + std::to_string(run.control) +
                                 " found no scanner that owns two rows' tops, or none with a collect");
    }
    // The inputs: index K's whole groups and the quads' q in each scanning chip's DRAM, and its tail's chunks as the
    // run leaves them on its idle tile.
    host_parallel(chips, [&](size_t i) {
        const Dsv41Pf8Chip &c = scan[i];
        for (uint32_t k = 0; k < 2u * groups; ++k) {
            const std::array<uint32_t, 2> at = dsv41_index_stripe_at(base, stripes, 0u, k);
            write_tile_bytes(api, c.chip, dram_endpoint(at[0], 0u).coord, at[1], keys[i].data() + k * chunk_bytes,
                             chunk_bytes);
        }
        for (uint32_t u = 0; u < quads; ++u) {
            std::vector<uint8_t> block = q_users[u].q;
            const uint8_t *w = (const uint8_t *)q_users[u].w.data();
            block.insert(block.end(), w, w + q_users[u].w.size() * 2u);
            if (block.size() != TT_DSV41_PFS_Q_BYTES) {
                throw std::runtime_error("prefill scan8: a quad's q and weights are not the kernel's bytes");
            }
            write_tile_bytes(api, c.chip, dram_endpoint(u % uint32_t(bh_dram_channels), 0u).coord,
                             dsv41_pfs_q_dram(q_dram, u), block.data(), block.size());
        }
        for (uint32_t ck = 0; ck < tail[i].size(); ++ck) {
            write_tile_bytes(api, c.chip, c.holder, TT_DSV41_PFH_TAIL_ADDR + ck * chunk_bytes, tail[i][ck].data(),
                             chunk_bytes);
        }
    });
    // The block's chips hold their router tiles' lines; H its dealer's flags and the tasks.
    for (uint32_t p = 0; p < places; ++p) {
        const Dsv41StepChip &of = step.chips[chip_at(p)];
        for (uint32_t q = of.hubs; q < places; ++q) {
            hold_ep32_worker(api, chip_at(p), of.routers[q]);
        }
    }
    const uint32_t dealer = step.chips[home].owners[TT_DSV41_DEALER];
    hold_ep32_worker(api, home, dealer);
    dsv41_clear_resident(api, home);

    // The proxy's selections: each row's TT_DSV41_SELECT_TOP positions, sorted, by decode's rule over the proxy's
    // score of every key the row sees: the whole groups', and the tail's below its edge.
    std::vector<std::vector<uint32_t>> selected(run.rows);
    const auto proxy_begin = std::chrono::steady_clock::now();
    host_parallel(quads, [&](size_t u) {
        std::array<std::vector<Dsv41SelectEntry>, kept> entries;
        for (uint32_t i = 0; i < chips; ++i) {
            for (uint32_t g = 0; g < groups + tail_groups(i, after); ++g) {
                const std::vector<uint32_t> slot =
                    dsv41_scan_group_expected(q_users[u], spans, keys[i].data() + g * TT_DSV41_SCAN_GROUP_BYTES, false);
                for (uint32_t f = 0; f < TT_DSV41_SCAN_FACES; ++f) {
                    const uint32_t position = (chips * (2u * g + f / TT_DSV41_INDEX_CHUNK_TILES) + i) * chunk_keys +
                                              f % TT_DSV41_INDEX_CHUNK_TILES * TT_MVMUL_TILE_DIM;
                    for (uint32_t r = 0; r < kept; ++r) {
                        const uint32_t *row = slot.data() + dsv41_scan_slot_row(kept, f * 8u + r) / 4u,
                                       edge = seen(quad_position(uint32_t(u)) + r);
                        for (uint32_t e = 0; e < TT_MVMUL_TILE_DIM && position + e < edge; ++e) {
                            entries[r].push_back({position + e, dsv41_order_key(row[e])});
                        }
                    }
                }
            }
        }
        for (uint32_t r = 0; r < kept; ++r) {
            if (const std::optional<uint32_t> row = run_row(uint32_t(u), r)) {
                selected[*row] = dsv41_select_top(entries[r]);
                std::sort(selected[*row].begin(), selected[*row].end());
            }
        }
    });
    const double proxy_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - proxy_begin).count();

    // What the launch `nonce` waits for where a scanner has not finished, a line a shard: its scanners left and the
    // round they are in, then its sender's lines by what the round's senders wait on in turn: its place's tau lines
    // (with the first block row that lacks one), the other places' flags on the chip's router tiles, its collectors'
    // acks, and its swap's flags.
    const auto waits = [&](uint32_t nonce) {
        std::string report;
        for (uint32_t i = 0; i < chips; ++i) {
            const Dsv41Pf8Chip &c = scan[i];
            for (uint32_t sh = 0; sh < c.shards.size(); ++sh) {
                const Dsv41Pf8Shard &shard = c.shards[sh];
                uint32_t left = 0;
                std::string failed;
                for (uint32_t q = 0; q < q_blocks; ++q) {
                    for (uint32_t b : shard.blocks) {
                        const Dsv41Pf8Scanner &s = c.scanners[member_of(q, b)];
                        TtEp32Result result{};
                        read_tile_bytes(api, c.chip, s.coord, TT_EP32_RESULT_ADDR, &result, sizeof(result));
                        left += result.nonce != nonce;
                        if (result.nonce == nonce && result.error != TT_EP32_ERROR_NONE && failed.empty()) {
                            failed = "; " + worker_name(c.chip, s.coord) + " failed with error " +
                                     std::to_string(result.error);
                        }
                    }
                }
                if (left == 0u && failed.empty()) {
                    continue;
                }
                const Dsv41Pf8Scanner &sender = c.scanners[sender_of(shard)];
                uint32_t at = 0;
                read_tile_bytes(api, c.chip, sender.coord, TT_DSV41_PFS_STEP_ADDR + offsetof(TtDsv41StepScan, job), &at,
                                4u);
                const uint32_t round = (at - nonce) & TT_NONCE_COUNT_MASK;
                std::vector<std::array<uint32_t, 4>> lines(block_rows), flags(block_rows + 1u);
                read_tile_bytes(api, c.chip, sender.coord, sender.send + 16u * shard.place * block_rows, lines.data(),
                                lines.size() * 16u);
                read_tile_bytes(api, c.chip, sender.coord, sender.swap_flags, flags.data(), flags.size() * 16u);
                const auto lacking = [&](const std::vector<std::array<uint32_t, 4>> &of) {
                    uint32_t in = 0, first = block_rows;
                    for (uint32_t r = 0; r < block_rows; ++r) {
                        in += of[r][0] == at;
                        first = of[r][0] != at && first == block_rows ? r : first;
                    }
                    return std::to_string(in) + " of " + std::to_string(block_rows) +
                           (first == block_rows ? "" : " (block row " + std::to_string(first) + " the first without)");
                };
                std::string from;
                for (uint32_t p = 0; p < places; ++p) {
                    uint32_t flag = 0;
                    read_tile_bytes(api, c.chip, step.chips[c.chip].routers[p], TT_DSV41_ROUTER_INDEX_TAU_FLAG_ADDR,
                                    &flag, 4u);
                    from += p != shard.place && flag == at ? " " + std::to_string(p) : "";
                }
                const uint32_t collectors = q_blocks * uint32_t(shard.collectors.size());
                std::vector<std::array<uint32_t, 4>> acks(1u + places + collectors);
                read_tile_bytes(api, c.chip, sender.coord, sender.send + 16u * places * block_rows, acks.data(),
                                acks.size() * 16u);
                uint32_t acked = 0;
                for (uint32_t a = 0; a < collectors; ++a) {
                    acked += acks[1u + places + a][0] == at;
                }
                report += "\n  chip " + std::to_string(c.chip) + " place " + std::to_string(shard.place) + ": " +
                          std::to_string(left) + " scanners unfinished" + failed + "; its sender " +
                          worker_name(c.chip, sender.coord) + " in round " + std::to_string(round) + ": its place's " +
                          lacking(lines) + " tau lines in; the tau pieces landed from places" +
                          (from.empty() ? " (none)" : from) + "; its done line " +
                          (acks[0][0] == at ? "written" : "not written") + ", " + std::to_string(acked) + " of " +
                          std::to_string(collectors) + " collectors' acks; its swap's " + lacking(flags) + " flags in";
            }
        }
        for (uint32_t p = 0; p < places; ++p) {
            for (uint32_t hub : dsv41_pf_chip_hubs(step, chip_at(p))) {
                TtEp32Result result{};
                read_tile_bytes(api, chip_at(p), hub, TT_EP32_RESULT_ADDR, &result, sizeof(result));
                if (result.error != TT_EP32_ERROR_NONE) {
                    report += "\n  " + worker_name(chip_at(p), hub) + " (a hub) failed with error " +
                              std::to_string(result.error);
                }
            }
        }
        return report;
    };
    // A scanner's last round's clocks: the kernel's times (TtDsv41ScanJob times_addr), and a sender's done line (its
    // place's tau lines in, sent, the last place's landed) and its swap's stamps (its lines in, sent).
    struct Clocks {
        std::array<uint32_t, 16> times;
        std::array<uint32_t, 4> done;
        std::array<uint32_t, 2> swap;
    };
    struct Launch {
        // [chip][member]
        std::vector<std::vector<std::array<uint32_t, TT_DSV41_PFS_STATS>>> stats;
        std::vector<std::vector<Clocks>> clocks;
        Dsv41LinkPieces links;
    };
    // One launch: the step's links under its nonce, every chip's hubs on the prefill image with the home chips'
    // landers' tables of this lay's home collects, the routers' flags, the dealer's flag lines and the select's lines
    // zero, each scanner's sender's descriptor and first hops, and its job. Once every scanner is done the launch
    // waits for the top pieces' flags and stops the links.
    const auto launch = [&] {
        const uint32_t nonce = ep32_nonce();
        const Dsv41Links links = plan_dsv41_links(step, ports, nonce);
        std::vector<std::vector<uint32_t>> hubs(step.chips.size());
        host_parallel(hubs.size(), [&](size_t chip) {
            hubs[chip] = load_dsv41_hubs(api, step, links, chip, users, dsv41_prefill_image());
        });
        const std::vector<uint8_t> unflagged(top_pieces.size() * 16u, 0u);
        write_tile_bytes(api, home, dealer, TT_DSV41_PF_DEAL_TOPS_ADDR, unflagged.data(), unflagged.size());
        const std::vector<uint8_t> no_flags(16u * dsv41_swap_pieces(TT_DSV41_MAX_BLOCK_ROWS), 0u);
        for (uint32_t p = 0; p < places; ++p) {
            for (uint32_t router : step.chips[chip_at(p)].routers) {
                write_tile_bytes(api, chip_at(p), router, TT_DSV41_ROUTER_INDEX_TAU_FLAG_ADDR, no_flags.data(), 16u);
                write_tile_bytes(api, chip_at(p), router, TT_DSV41_ROUTER_INDEX_HIST_FLAGS_ADDR, no_flags.data(),
                                 no_flags.size());
            }
        }
        std::vector<std::vector<uint32_t>> first = hubs, rest(hubs.size());
        host_parallel(chips, [&](size_t i) {
            const Dsv41Pf8Chip &c = scan[i];
            const Dsv41StepChip &of = step.chips[c.chip];
            TtDsv41HubHomes homes{};
            TtDsv41MoeJob sender{};
            sender.chip = uint32_t(c.chip);
            sender.users = users;
            sender.user_rows = uint8_t(kept);
            std::copy(step.places.begin(), step.places.end(), sender.places);
            std::copy(step.block_chips.begin(), step.block_chips.end(), sender.block_chips);
            std::copy(of.routers.begin(), of.routers.end(), sender.router_coord);
            sender.pumps = dsv41_pumps(step, c.chip, nonce);
            const TtDsv41Ag8Hops ag8 = dsv41_ag8_hops(step, c.chip, sender.pumps);
            std::vector<uint32_t> coords;
            for (size_t m = 0; m < c.scanners.size(); ++m) {
                const Dsv41Pf8Scanner &s = c.scanners[m];
                const Dsv41Pf8Shard &shard = c.shards[s.shard];
                for (const auto &[at, bytes] : s.zeros) {
                    const std::vector<uint8_t> zeros(bytes, 0u);
                    write_tile_bytes(api, c.chip, s.coord, at, zeros.data(), zeros.size());
                }
                for (const std::array<uint32_t, 2> &tr : s.collects) {
                    const TtDsv41ScanCollect &at = collect_at(scan[i], s.shard, s.q_block, tr[0], tr[1]).at;
                    if (at.home_addr) {
                        const uint32_t row = dsv41_row_home(shape, at.row).chip_row;
                        homes.addr[row] = at.home_addr;
                        homes.coord[row] = uint16_t(s.coord);
                    }
                }
                sender.places[c.chip] = uint8_t(step.places[c.chip] / places * places + shard.place);
                write_tile_bytes(api, c.chip, s.coord, TT_DSV41_PFS_SENDER_ADDR, &sender, sizeof(sender));
                write_tile_bytes(api, c.chip, s.coord, TT_DSV41_MOE_AG8_HOPS_ADDR, &ag8, sizeof(ag8));
                const bool twin = c.shards.size() > 1u && m == sender_of(shard);
                load_ep32_job(api, c.chip, s.coord,
                              TtDsv41PfScanJob{nonce,
                                               0u,
                                               TT_EP32_KIND_DSV41_PF_SCAN,
                                               rounds,
                                               2u * s.groups,
                                               q_dram,
                                               run.position,
                                               run.rows,
                                               c.holder,
                                               TT_DSV41_PFH_TAIL_ADDR,
                                               0u,
                                               run.home,
                                               TT_DSV41_PFS_STEP | (twin ? TT_DSV41_PFS_STEP_TWIN : 0u),
                                               0u,
                                               0u,
                                               0u,
                                               0u,
                                               0u,
                                               {},
                                               0u});
                coords.push_back(s.coord);
            }
            for (uint32_t hub : hubs[c.chip]) {
                write_tile_bytes(api, c.chip, hub, TT_DSV41_HUB_HOMES_ADDR, &homes, sizeof(homes));
            }
            // A chip starts by its first worker's clock: a scanning chip its scanners and then its hubs.
            first[c.chip] = coords;
            rest[c.chip] = hubs[c.chip];
        });
        (void)start_dsv41_launch(api, step, links, first, rest, "prefill scan8");
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        Launch launched;
        for (uint32_t i = 0; i < chips; ++i) {
            const Dsv41Pf8Chip &c = scan[i];
            std::vector<uint32_t> coords;
            launched.stats.emplace_back(c.scanners.size());
            launched.clocks.emplace_back(c.scanners.size());
            for (size_t m = 0; m < c.scanners.size(); ++m) {
                const uint32_t coord = c.scanners[m].coord;
                coords.push_back(coord);
                TtEp32Result result{};
                const bool done = poll_result(api, c.chip, coord, TT_EP32_RESULT_ADDR, nonce, result, deadline);
                if (!done || result.error != TT_EP32_ERROR_NONE) {
                    const std::string room = dsv41_pf_room_passed(api, c.chip, coords, nonce);
                    throw std::runtime_error(
                        "prefill scan8: " + std::string(run.control == 2u ? "control 2 (" + unsent + "): " : "") +
                        worker_name(c.chip, coord) +
                        (done ? " failed with error " + std::to_string(result.error) : " did not finish") +
                        (room.empty() ? "" : "; " + room) + "; the launch waits for:" + waits(nonce));
                }
                hold_ep32_worker(api, c.chip, coord);
                read_tile_bytes(api, c.chip, coord, TT_DSV41_PFS_STATS_ADDR, launched.stats[i][m].data(),
                                sizeof(launched.stats[i][m]));
                const Dsv41Pf8Scanner &s = c.scanners[m];
                Clocks &clocks = launched.clocks[i][m];
                read_tile_bytes(api, c.chip, coord, s.d.job.times_addr, clocks.times.data(), sizeof(clocks.times));
                if (s.d.send_addr) {
                    read_tile_bytes(api, c.chip, coord, s.send + 16u * places * block_rows, clocks.done.data(),
                                    sizeof(clocks.done));
                    read_tile_bytes(api, c.chip, coord, s.swap_flags + 16u * block_rows, clocks.swap.data(),
                                    sizeof(clocks.swap));
                }
            }
        }
        const std::string lacking = dsv41_pf_tops_wait(api, step, home, top_pieces, nonce, 2.0);
        if (!lacking.empty()) {
            throw std::runtime_error("prefill scan8: " + lacking);
        }
        launched.links = stop_dsv41_links(api, step, hubs, nonce,
                                          std::chrono::steady_clock::now() + std::chrono::seconds(2), "prefill scan8");
        return launched;
    };
    // The rows whose selections in their tasks in H's DRAM are not the proxy's, as sets.
    const auto zero_tasks = [&] {
        const std::vector<uint8_t> zeros(TT_DSV41_PF_UNIT_KEYS * 4u, 0u);
        for (uint32_t row = 0; row < run.rows; ++row) {
            for (uint32_t u = 1u; u < units; ++u) {
                write_tile_bytes(api, home, dram_endpoint(dsv41_pf_task_channel(row), 0u).coord,
                                 dsv41_pf_task_dram(row, u) + offsetof(TtDsv41PfTask, positions), zeros.data(),
                                 zeros.size());
            }
        }
    };
    const auto row_positions = [&](uint32_t row) {
        std::vector<uint32_t> got(TT_DSV41_SELECT_TOP);
        for (uint32_t u = 1u; u < units; ++u) {
            read_tile_bytes(api, home, dram_endpoint(dsv41_pf_task_channel(row), 0u).coord,
                            dsv41_pf_task_dram(row, u) + offsetof(TtDsv41PfTask, positions),
                            got.data() + dsv41_unit_first(u), dsv41_unit_keys(TT_DSV41_PF_ROW_KEYS, u) * 4u);
        }
        std::sort(got.begin(), got.end());
        return got;
    };
    const auto rows_differ = [&] {
        std::vector<uint32_t> differ;
        for (uint32_t row = 0; row < run.rows; ++row) {
            if (row_positions(row) != selected[row]) {
                differ.push_back(row);
            }
        }
        return differ;
    };
    zero_tasks();
    (void)launch();
    const std::vector<uint32_t> differ = rows_differ();
    if (run.control == 1u) {
        std::vector<uint32_t> swaps;
        bool others = true;
        for (const std::array<uint32_t, 2> &rows : swapped) {
            others = others && row_positions(rows[0]) == selected[rows[1]];
            swaps.push_back(rows[0]);
        }
        std::sort(swaps.begin(), swaps.end());
        if (others && differ == swaps) {
            throw std::runtime_error("prefill scan8: control 1: " + std::to_string(swaps.size()) + " rows (rows " +
                                     std::to_string(swapped[0][0]) + " and " + std::to_string(swapped[0][1]) +
                                     " first) hold each other's selections in H's tasks and no other row's differs "
                                     "from the proxy's, as it must");
        }
    }
    if (!differ.empty()) {
        throw std::runtime_error("prefill scan8: " + std::to_string(differ.size()) + " of " + std::to_string(run.rows) +
                                 " rows' selections differ from the proxy's, the first row " +
                                 std::to_string(differ.front()));
    }
    if (run.control != 0u) {
        throw std::runtime_error("prefill scan8: control " + std::to_string(run.control) + " passed the compare");
    }
    // What the scanners' last round's select used of its rooms: the fullest filter part's pool, the fullest collect's
    // region (a row's survivors of a shard), the most bytes of a scanner's emit runs and a home row's most edge
    // entries; and the most each kind of scanner takes of its lent regions.
    uint32_t pool_most = 0, region_most = 0, emit_most = 0, edge_most = 0;
    std::array<std::array<uint32_t, TT_DSV41_PFS_REGIONS>, 4> used{};
    const char *kinds[4] = {"a cell", "a tail scanner", "a collecting scanner", "a home's"};
    for (uint32_t i = 0; i < chips; ++i) {
        Dsv41Pf8Chip &c = scan[i];
        for (size_t m = 0; m < c.scanners.size(); ++m) {
            const Dsv41Pf8Scanner &s = c.scanners[m];
            const bool homes =
                std::any_of(s.owns.begin(), s.owns.end(), [](uint32_t o) { return o != TT_DSV41_PFS_NOT_OWNED; });
            const uint32_t kind = homes ? 3u : !s.collects.empty() ? 2u : s.tail ? 1u : 0u;
            for (uint32_t region = 0; region < TT_DSV41_PFS_REGIONS; ++region) {
                used[kind][region] = std::max(used[kind][region], s.rooms.use[region]);
            }
            if (last_round(s) == 0u) {
                continue;
            }
            const TtDsv41PfScanRound round = round_of(i, m, last_round(s) - 1u);
            const uint32_t items = round.quads * (1u + (round.tails ? 1u : 0u)) * kept;
            std::vector<uint32_t> lines(items * TT_DSV41_SELECT_ROW_LINES_BYTES / 4u);
            read_tile_bytes(api, c.chip, s.coord, s.d.job.row_lines_addr, lines.data(), lines.size() * 4u);
            // Part 0's run ends at its first entry and count, part 1's begins at its first.
            static_assert(TT_DSV41_SELECT_PARTS == 2u);
            for (uint32_t item = 0; item < items; ++item) {
                const uint32_t *row = lines.data() + item * TT_DSV41_SELECT_ROW_LINES_BYTES / 4u;
                pool_most = std::max(pool_most, row[0] + row[1] + s.d.job.pool_survivors - row[4]);
            }
            uint32_t emitted = 0;
            for (uint32_t ci = 0; ci < round.collects; ++ci) {
                const TtDsv41ScanCollect &at =
                    collect_at(c, s.shard, s.q_block, s.collects[ci][0], s.collects[ci][1]).at;
                uint32_t line[4];
                read_tile_bytes(api, c.chip, s.coord, at.tau_addr + 16u * places, line, sizeof(line));
                region_most = std::max(region_most, line[1]);
                std::array<std::array<uint32_t, 4>, places> home_lines{};
                if (at.home_addr) {
                    read_tile_bytes(api, c.chip, s.coord, at.home_addr + TT_DSV41_SELECT_HOME_LINES_AT,
                                    home_lines.data(), sizeof(home_lines));
                    uint32_t ties = 0;
                    for (const std::array<uint32_t, 4> &of : home_lines) {
                        ties += of[2] >> 16;
                    }
                    edge_most = std::max(edge_most, ties);
                    continue;
                }
                read_tile_bytes(api, c.chip, s.coord,
                                s.d.job.swap_lines_addr + round.collects * TT_DSV41_SWAP_COPY_BYTES + emitted, line,
                                sizeof(line));
                emitted += dsv41_emit_run_bytes(line[1] & 0xFFFFu, line[1] >> 16, line[2] & 0xFFFFu, line[2] >> 16);
            }
            emit_most = std::max(emit_most, emitted);
        }
    }
    std::string rooms;
    for (uint32_t kind = 0; kind < 4u; ++kind) {
        rooms += std::string(kind ? "; " : "") + kinds[kind];
        for (uint32_t region = 0; region < TT_DSV41_PFS_REGIONS; ++region) {
            rooms += " " + std::to_string(used[kind][region]) + " of " +
                     std::to_string(dsv41_pfs_region_end[region] - dsv41_pfs_region_addr[region]);
        }
    }
    std::printf("prefill scan8: bytes of the window area, the low run and the high run of the member's ring taken by "
                "%s\n"
                "prefill scan8: the scanners' last round's select: a filter pool holds at most %u survivors of "
                "its %u, a collect's region %u of %u (a row's of a shard), a scanner's emit runs %u B of %u, a home "
                "row's edge %u entries of %u\n"
                "prefill scan8: %u rows' selections in chip %zu's tasks (place %u) equal decode's rule on the proxy's "
                "scores of every key a row sees (%u before the run to %u after it, the proxy %.1f s)\n",
                rooms.c_str(), pool_most, scan[0].scanners[0].d.job.pool_survivors, region_most,
                TT_DSV41_SELECT_SHARD_SURVIVORS, emit_most, TT_DSV41_SWAP_EMIT_BYTES, edge_most,
                TT_DSV41_SELECT_HOME_EDGE, run.rows, home, run.home, before, after, proxy_s);
    std::vector<double> run_us;
    std::string clocked;
    for (uint32_t n = 0; n < timed; ++n) {
        zero_tasks();
        const Launch launched = launch();
        if (!rows_differ().empty()) {
            throw std::runtime_error("prefill scan8: timed launch " + std::to_string(n) +
                                     ": a row's selection differs from the proxy's");
        }
        // Over the scanners, a round of each its share of its rounds with a quad.
        const auto column = [&](uint32_t stat, bool a_round) {
            std::vector<double> v;
            for (uint32_t i = 0; i < chips; ++i) {
                for (size_t m = 0; m < scan[i].scanners.size(); ++m) {
                    const uint32_t share = a_round ? last_round(scan[i].scanners[m]) : 1u;
                    if (share != 0u) {
                        v.push_back(launched.stats[i][m][stat] / step.chips[scan[i].chip].mhz / share);
                    }
                }
            }
            std::sort(v.begin(), v.end());
            return v;
        };
        const std::vector<double> all = column(TT_DSV41_PFS_STAT_ALL, false),
                                  in = column(TT_DSV41_PFS_STAT_KEYS, false), q = column(TT_DSV41_PFS_STAT_Q, true),
                                  job = column(TT_DSV41_PFS_STAT_SCAN, true),
                                  dots = column(TT_DSV41_PFS_STAT_DOTS, true),
                                  out = column(TT_DSV41_PFS_STAT_OUT, true);
        run_us.push_back(all.back());
        // The last launch's scanners' last round, a span of two clocks over the scanners that `has`.
        const auto span = [&](const char *name, auto has, auto from, auto to) {
            std::vector<double> v;
            for (uint32_t i = 0; i < chips; ++i) {
                for (size_t m = 0; m < scan[i].scanners.size(); ++m) {
                    const Dsv41Pf8Scanner &s = scan[i].scanners[m];
                    const Clocks &at = launched.clocks[i][m];
                    if (last_round(s) != 0u && has(s)) {
                        v.push_back(double(uint32_t(to(at) - from(at))) / step.chips[scan[i].chip].mhz);
                    }
                }
            }
            std::sort(v.begin(), v.end());
            char line[200];
            std::snprintf(line, sizeof(line), "      %s %.1f (%.1f) over %zu\n", name,
                          v.empty() ? 0.0 : v[v.size() / 2u], v.empty() ? 0.0 : v.back(), v.size());
            return std::string(line);
        };
        const auto every = [](const Dsv41Pf8Scanner &) { return true; };
        const auto has_collects = [](const Dsv41Pf8Scanner &s) { return !s.collects.empty(); };
        const auto has_home = [](const Dsv41Pf8Scanner &s) {
            return std::any_of(s.owns.begin(), s.owns.end(), [](uint32_t o) { return o != TT_DSV41_PFS_NOT_OWNED; });
        };
        const auto is_sender = [](const Dsv41Pf8Scanner &s) { return s.d.send_addr != 0u; };
        const auto clock_of = [](uint32_t word) { return [word](const Clocks &at) { return at.times[word]; }; };
        const auto done_of = [](uint32_t word) { return [word](const Clocks &at) { return at.done[word]; }; };
        const auto swap_of = [](uint32_t word) { return [word](const Clocks &at) { return at.swap[word]; }; };
        clocked =
            span("every scanner: its begin to its scan's end (its collects' keys forwarded meanwhile)", every,
                 clock_of(8u), clock_of(0u)) +
            span("  its scan's end to BRISC's and TRISC2's filter parts done", every, clock_of(0u), clock_of(9u)) +
            span("  its begin to TRISC0's emit runs made", every, clock_of(8u), clock_of(4u)) +
            span("  its positions pieces sent", every, clock_of(4u), clock_of(5u)) +
            span("  its positions sent to its select's end", every, clock_of(5u), clock_of(2u)) +
            span("  its begin to its select's end", every, clock_of(8u), clock_of(2u)) +
            span("a collecting scanner: its scan's end to its tau lines out (the exact tau_s)", has_collects,
                 clock_of(0u), clock_of(3u)) +
            span("  its tau lines out to the block's 8 places' lines read (the wait)", has_collects, clock_of(3u),
                 clock_of(1u)) +
            span("  the taus told, its filter part, its collects' survivors and swap lines out", has_collects,
                 clock_of(1u), clock_of(13u)) +
            span("  its swap lines out to the 7 other places' read and its emit runs made", has_collects, clock_of(13u),
                 clock_of(14u)) +
            span("a home's scanner: its emit to every place's emit run landed (the wait)", has_home, clock_of(14u),
                 clock_of(6u)) +
            span("  its rows' edges finished", has_home, clock_of(6u), clock_of(7u)) +
            span("a sender: its scan's end to its place's tau lines in", is_sender, clock_of(0u), done_of(1u)) +
            span("  its tau piece sent", is_sender, done_of(1u), done_of(2u)) +
            span("  the other places' tau pieces landed and read (the wait)", is_sender, done_of(2u), done_of(3u)) +
            span("  the taus read to its place's swap lines in", is_sender, done_of(3u), swap_of(0u)) +
            span("  its swap pieces sent", is_sender, swap_of(0u), swap_of(1u));
        std::printf("    launch %u: slowest scanner %.1f us, median %.1f; keys in %.1f (slowest %.1f); a round: q in "
                    "%.2f (slowest %.2f), the kernel's job with the senders %.1f (slowest %.1f), of it the scan %.1f "
                    "(slowest %.1f), tops out %.2f (slowest %.2f); %s\n",
                    n, all.back(), all[all.size() / 2u], in[in.size() / 2u], in.back(), q[q.size() / 2u], q.back(),
                    job[job.size() / 2u], job.back(), dots[dots.size() / 2u], dots.back(), out[out.size() / 2u],
                    out.back(), dsv41_link_pieces_line(step, launched.links).c_str());
    }
    std::printf("prefill scan8: a scanner's last round by its clocks, us, median (slowest) over the scanners named%s:\n"
                "%s",
                quads % round_quads ? "; the run's last round is not a full one" : "", clocked.c_str());
    std::sort(run_us.begin(), run_us.end());
    std::printf("prefill scan8, %u rows from %u, ratio %u, on the block's %u scanning chips (home place %u, doubled "
                "place %u): %u groups of %u keys a chip and a tail of %u entries, %u quads in %u rounds of %u, %u "
                "scanners a chip (%u key blocks), keys resident, %zu top pieces: %.1f us a run (median of %u; %.1f to "
                "%.1f)\n",
                run.rows, run.position, run.ratio, chips, run.home, run.doubled, groups, group_keys,
                after - chips * groups * group_keys, quads, rounds, round_quads, q_blocks * key_blocks, key_blocks,
                top_pieces.size(), run_us[run_us.size() / 2u], timed, run_us.front(), run_us.back());
}

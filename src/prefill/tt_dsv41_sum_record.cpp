// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// The host's side of a chain's summers' rows' records on the prefill image (dsv41_sum_record.h): a launch's last
// streams compared where the summers left them and its last ranks where their writers did, in the chips' DRAM; the
// summers a read-in stopped, the gatherers a check of their shared initiator did and the column owners' mixers that
// stopped, for a stopped launch's report; and a finished launch's stamps of the visits, of the ranks' writers and of
// the mixers. Included by tt_backend.cpp before the prefill pass bench, which calls them.

static TtDsv41SumRecordLine dsv41_sum_record_line(TtSimApi &api, size_t chip, uint32_t summer) {
    TtDsv41SumRecordLine line{};
    read_tile_bytes(api, chip, summer, TT_DSV41_SUM_RECORD_LINE_ADDR, &line, sizeof(line));
    return line;
}

// A row's streams of place p's columns after a launch's last pass `pass`, where its summer `summer` on that place's
// chip `chip` left them: block row `row`'s record for the FFN site of the pass it feeds (the next, or in a group of
// `group` cohorts its cohort's next, dsv41_sum_record_group_dram), against the proxy's `streams`
// ([stream][TT_DSV41_DIM]; user g, for the error). The record's tail here is the summer's own, the launch's last
// site's: it must hold the summer's done word and the summer's read-ins and write-backs be the launch's (the launch's
// nonce is not known here, so the tail is not held to it). A group's summer's counts are not held: its sites' read-ins
// and write-backs with the streams' round trips are not counted here yet.
static void check_dsv41_record_streams_row(TtSimApi &api, size_t chip, uint32_t summer, uint32_t row, uint32_t pass,
                                           uint32_t group, uint32_t p, const float *streams, uint32_t g) {
    const uint32_t q = dsv41_hc_sequence(pass + group, TT_DSV41_SITE_FFN),
                   coord = dram_endpoint(dsv41_sum_record_channel(row), 0u).coord,
                   dram = dsv41_sum_record_group_dram(group, q, row);
    const TtDsv41SumRecordLine line = dsv41_sum_record_line(api, chip, summer);
    TtDsv41SumRecordTail tail{};
    read_tile_bytes(api, chip, coord, dram + TT_DSV41_SUM_RECORD_TAIL, &tail, sizeof(tail));
    check_dsv41_word("record's tail's nonce against its summer's done word, place", g, p, tail.nonce, line.done);
    if (group == 1u) {
        check_dsv41_word("summer's read-ins, place", g, p, line.ins, q - 1u);
        check_dsv41_word("summer's write-backs, place", g, p, line.outs, q);
    }
    std::array<uint16_t, TT_DSV41_SUM_RECORD_STREAMS_BYTES / 2u> got;
    read_tile_bytes(api, chip, coord, dram + TT_DSV41_SUM_RECORD_STREAMS, got.data(), sizeof(got));
    for (uint32_t i = 0; i < got.size(); ++i) {
        const uint32_t c = i / (TT_DSV41_MHC_STREAMS * TT_DSV41_MHC_COLS),
                       j = i / TT_DSV41_MHC_COLS % TT_DSV41_MHC_STREAMS,
                       column = p * TT_DSV41_SLICE + c * TT_DSV41_MHC_COLS + i % TT_DSV41_MHC_COLS;
        check_dsv41_word("stream value", g, j * TT_DSV41_DIM + column, uint32_t(got[i]) << 16,
                         std::bit_cast<uint32_t>(streams[j * TT_DSV41_DIM + column]));
    }
}

// Block row `row`'s rank k's output of place p's columns in a launch's last pass `pass`, where its writer left it on
// that place's chip `chip`: the row's record of that pass's FFN site (in a group of `group` cohorts its cohort's,
// dsv41_sum_record_group_dram), against the proxy's `ranks` ([rank][TT_DSV41_DIM] BF16; user g, for the error).
static void check_dsv41_record_rank_row(TtSimApi &api, size_t chip, uint32_t row, uint32_t pass, uint32_t group,
                                        uint32_t p, uint32_t k, const uint16_t *ranks, uint32_t g) {
    const uint32_t q = dsv41_hc_sequence(pass, TT_DSV41_SITE_FFN),
                   coord = dram_endpoint(dsv41_sum_record_channel(row), 0u).coord,
                   dram = dsv41_sum_record_group_dram(group, q, row);
    std::array<uint16_t, TT_DSV41_SLICE> got;
    read_tile_bytes(api, chip, coord, dram + dsv41_sum_record_slice(k), got.data(), TT_DSV41_SLICE_BYTES);
    for (uint32_t v = 0; v < TT_DSV41_SLICE; ++v) {
        const uint32_t column = k * TT_DSV41_DIM + p * TT_DSV41_SLICE + v;
        check_dsv41_word("rank output in its row's record", g, column, got[v], ranks[column]);
    }
}

// What a rank's flag line's nonce names in a launch of nonce `nonce`: the pass whose FFN site sums the rank.
static std::string dsv41_sum_record_rank_names(uint32_t nonce, uint32_t word) {
    const uint32_t pass = (word - nonce) & TT_NONCE_COUNT_MASK;
    char text[96];
    if ((word & ~TT_NONCE_COUNT_MASK) != (nonce & ~TT_NONCE_COUNT_MASK) || pass >= dsv41_bench_layers) {
        std::snprintf(text, sizeof(text), "0x%08x (no pass of the launch)", word);
        return text;
    }
    std::snprintf(text, sizeof(text), "0x%08x (pass %u, bank %u)", word, pass,
                  dsv41_sum_record_bank(dsv41_hc_sequence(pass, TT_DSV41_SITE_FFN)));
    return text;
}

// What a record's nonce names in a launch of nonce `nonce`: the site that reads the record.
static std::string dsv41_sum_record_names(uint32_t nonce, uint32_t word) {
    const uint32_t q = (word - nonce) & TT_NONCE_COUNT_MASK;
    char text[96];
    if ((word & ~TT_NONCE_COUNT_MASK) != (nonce & ~TT_NONCE_COUNT_MASK) || q >= TT_DSV41_SITES * dsv41_bench_layers) {
        std::snprintf(text, sizeof(text), "0x%08x (no site of the launch)", word);
        return text;
    }
    std::snprintf(text, sizeof(text), "0x%08x (pass %u's %s site, bank %u)", word, q / TT_DSV41_SITES,
                  q % TT_DSV41_SITES == TT_DSV41_SITE_FFN ? "FFN" : "attention", dsv41_sum_record_bank(q));
    return text;
}

// What a stopped summer's line shows of its read-in of the block rows from `row` in the launch of nonce `nonce`: its
// done word or a row's mix word before the read, a tail it read, or a rank's flag line (TtDsv41SumRecordLine rank),
// of another nonce than it wanted.
static std::string dsv41_sum_record_stopped(const TtDsv41SumRecordLine &line, uint32_t row, uint32_t nonce) {
    if (line.rank == TT_DSV41_SUM_RECORD_AT_WORDS) {
        return "before the read wanted its done word and its rows' mix words, their column owners', at " +
               dsv41_sum_record_names(nonce, line.want) + " and held " + dsv41_sum_record_names(nonce, line.seen) +
               ", its done word " + dsv41_sum_record_names(nonce, line.done);
    }
    if (line.rank != 0u) {
        const uint32_t at = line.rank - 1u;
        return "wanted block row " + std::to_string(row + at / TT_DSV41_TOP_K) + "'s rank " +
               std::to_string(at % TT_DSV41_TOP_K) + "'s flag line under " +
               dsv41_sum_record_rank_names(nonce, line.want) + " and read " +
               dsv41_sum_record_rank_names(nonce, line.seen);
    }
    return "wanted its records' tails under " + dsv41_sum_record_names(nonce, line.want) + " and read " +
           dsv41_sum_record_names(nonce, line.seen) + ", its done word " + dsv41_sum_record_names(nonce, line.done);
}

// Chip `chip`'s gatherers that a check of NoC 0's initiator 3 stopped (TT_EP32_ERROR_JOB,
// sum_record_initiator_free), for a launch's report: each by its worker and the core whose check it was.
static std::string dsv41_sum_record_refused(TtSimApi &api, const Dsv41Step &step, size_t chip) {
    const Dsv41MoePlan &plan = step.chips[chip].plan;
    std::string report;
    for (uint32_t i = 0; i < TT_DSV41_CHIP_EXPERTS * 2u; ++i) {
        const uint32_t coord = dsv41_gatherer(plan, i / 2u, i % 2u).coord;
        TtDsv41SumRecordPush push{};
        read_tile_bytes(api, chip, coord, TT_DSV41_SUM_RECORD_PUSH_ADDR, &push, sizeof(push));
        for (uint32_t core = 0; core < 2u; ++core) {
            if (push.guard[core] & TT_DSV41_SUM_RECORD_REFUSED) {
                report += "\n  " + worker_name(chip, coord) + ", a gatherer: its " + (core ? "BRISC" : "NCRISC") +
                          " found NoC 0's initiator 3 not free before its turn's first command there, the other "
                          "core's requests pending (error " +
                          std::to_string(TT_EP32_ERROR_JOB) + ")";
            }
        }
    }
    return report;
}

// A column owner's mixer's plan of the launch of nonce `nonce` (TtDsv41SumMixerPlan), laid before the go: the
// passes after whose FFN expand an Engram module adds, as the summers' jobs hold them.
static void dsv41_sum_mixer_plan_lay(TtSimApi &api, size_t chip, uint32_t coord, uint32_t nonce,
                                     const uint32_t (&engram_passes)[TT_DSV41_ENGRAM_MODULES]) {
    TtDsv41SumMixerPlan plan{};
    plan.nonce = nonce;
    for (uint32_t m = 0; m < TT_DSV41_ENGRAM_MODULES; ++m) {
        plan.engram_pass[m] = uint8_t(engram_passes[m]);
    }
    write_tile_bytes(api, chip, coord, TT_DSV41_SUM_MIXER_PLAN_ADDR, &plan, sizeof(plan));
}

// Chip `chip`'s column owners whose mixer stopped (TT_EP32_ERROR_JOB, sum_mixer_stop), for a launch's report: each by
// its worker and what its line says it found.
static std::string dsv41_sum_mixers_stopped(TtSimApi &api, const Dsv41Step &step, size_t chip) {
    std::string report;
    for (uint32_t coord : step.chips[chip].owners) {
        TtDsv41SumMixerLine line{};
        read_tile_bytes(api, chip, coord, TT_DSV41_SUM_MIXER_LINE_ADDR, &line, sizeof(line));
        if (line.refused == TT_DSV41_SUM_MIXER_BUSY) {
            report += "\n  " + worker_name(chip, coord) +
                      ", a column owner: its mixer found NoC 0's initiator 3 not free at its start (error " +
                      std::to_string(TT_EP32_ERROR_JOB) + ")";
        }
        if (line.refused == TT_DSV41_SUM_MIXER_NO_PLAN) {
            char word[16];
            std::snprintf(word, sizeof(word), "0x%08x", line.plan);
            report += "\n  " + worker_name(chip, coord) + ", a column owner: its mixer's plan is under the nonce " +
                      word + ", not the launch's (error " + std::to_string(TT_EP32_ERROR_JOB) + ")";
        }
        if (line.home != 0u) {
            char word[16];
            std::snprintf(word, sizeof(word), "0x%08x", line.home & 0x7FFFFFFFu);
            report += "\n  " + worker_name(chip, coord) + ", a column owner: its mixer read the home word " + word +
                      " at a row's partials' flag, which names no row of a summer (error " +
                      std::to_string(TT_EP32_ERROR_JOB) + "), after " + std::to_string(line.pieces) + " pieces";
        }
    }
    return report;
}

// The summers of the chips `chips` (each of `users` users) that a read-in stopped (TT_EP32_ERROR_PIECE,
// sum_record_stop) in the launch of nonce `nonce`, for its report: how many, and the first of each chip by its
// line, the record it wanted, what its done word or its rows' mix words, its rows' tails, or a rank's flag line,
// showed. Then the chips' gatherers that a check of their shared initiator stopped (dsv41_sum_record_refused) and
// their column owners' mixers that stopped (dsv41_sum_mixers_stopped).
static std::string dsv41_sum_records_report(TtSimApi &api, const Dsv41Step &step, const std::vector<size_t> &chips,
                                            uint32_t users, uint32_t nonce) {
    std::string report;
    for (size_t chip : chips) {
        const Dsv41Summers summers = dsv41_summers(step.chips[chip].plan, users);
        uint32_t stopped = 0;
        std::string first;
        for (uint32_t s = 0; s < summers.count; ++s) {
            TtEp32Result result{};
            read_tile_bytes(api, chip, summers.coords[s], TT_EP32_RESULT_ADDR, &result, sizeof(result));
            if (result.error != TT_EP32_ERROR_PIECE) {
                continue;
            }
            const TtDsv41SumRecordLine line = dsv41_sum_record_line(api, chip, summers.coords[s]);
            const uint32_t row = dsv41_summer_first(s, summers.block_rows, summers.count);
            if (stopped++ == 0u) {
                first = "summer " + std::to_string(s) + " (" + worker_name(chip, summers.coords[s]) +
                        "), at its read-in of block rows " + std::to_string(row) + " to " +
                        std::to_string(row + dsv41_summer_rows(s, summers.block_rows, summers.count) - 1u) + ", " +
                        dsv41_sum_record_stopped(line, row, nonce) + ", after " + std::to_string(line.ins) +
                        " read-ins and " + std::to_string(line.outs) + " write-backs";
            }
        }
        if (stopped != 0u) {
            report += "\n  chip " + std::to_string(chip) + ": " + std::to_string(stopped) + " of " +
                      std::to_string(summers.count) + " summers stopped at a read-in of their rows' records (error " +
                      std::to_string(TT_EP32_ERROR_PIECE) + "); the first: " + first;
        }
        report += dsv41_sum_record_refused(api, step, chip);
        report += dsv41_sum_mixers_stopped(api, step, chip);
    }
    return report;
}

// A finished launch's column owners' mixers over the chips `chips`, a line: a piece's parts in us, an owner's mean
// (the median owner; the most), its longest piece, and the share of its launch its pieces took.
static void dsv41_sum_mixers_times(TtSimApi &api, const Dsv41Step &step, const std::vector<size_t> &chips) {
    std::array<std::vector<double>, TT_DSV41_SUM_MIXER_STAMPS> us;
    std::vector<double> piece_us, longest_us, share;
    uint32_t pieces = 0;
    for (size_t chip : chips) {
        const double mhz = step.chips[chip].mhz;
        for (uint32_t coord : step.chips[chip].owners) {
            TtDsv41SumMixerLine line{};
            read_tile_bytes(api, chip, coord, TT_DSV41_SUM_MIXER_LINE_ADDR, &line, sizeof(line));
            if (line.pieces == 0u || line.ended == line.began) {
                throw std::runtime_error("prefill pass: " + worker_name(chip, coord) +
                                         ", a column owner: its mixer counts " + std::to_string(line.pieces) +
                                         " pieces mixed");
            }
            uint32_t cycles = 0;
            for (size_t k = 0; k < us.size(); ++k) {
                // A site's params are read once an exchange, not a piece: with the pieces' here, a piece's share.
                us[k].push_back(line.cycles[k] / mhz / double(line.pieces));
                cycles += line.cycles[k];
            }
            piece_us.push_back(cycles / mhz / double(line.pieces));
            longest_us.push_back(line.longest / mhz);
            share.push_back(100.0 * double(cycles) / double(line.ended - line.began));
            pieces += line.pieces;
        }
    }
    for (std::vector<double> *of : {&piece_us, &longest_us, &share}) {
        std::sort(of->begin(), of->end());
    }
    for (std::vector<double> &of : us) {
        std::sort(of.begin(), of.end());
    }
    const auto median = [](const std::vector<double> &sorted) { return sorted[sorted.size() / 2u]; };
    const auto at = [&](TtDsv41SumMixerStamp k) { return median(us[k]); };
    const auto most = [&](TtDsv41SumMixerStamp k) { return us[k].back(); };
    std::printf(
        "   the column owners' mixers (TRISC2; a piece is %u rows' mixes of a site), %u pieces on %zu owners, us a "
        "piece, an owner's mean over the launch (the median owner; the most): %.1f (%.1f) in all, its longest piece "
        "%.1f (%.1f): the site's params' read %.1f (%.1f), the 8 places unpacked, summed on lanes and packed %.1f "
        "(%.1f), the sums laid for the kernel and the inverse RMSs %.1f (%.1f), the kernel with its unpack and pack "
        "%.1f (%.1f), the tails staged and issued %.1f (%.1f), their acknowledgement %.1f (%.1f), the mix words %.1f "
        "(%.1f); the pieces took %.1f%% of the owner's launch (%.1f%%)\n",
        TT_DSV41_HC_PIECE_ROWS, pieces, piece_us.size(), median(piece_us), piece_us.back(), median(longest_us),
        longest_us.back(), at(TT_DSV41_SUM_MIXER_PARAMS), most(TT_DSV41_SUM_MIXER_PARAMS), at(TT_DSV41_SUM_MIXER_SUMS),
        most(TT_DSV41_SUM_MIXER_SUMS), at(TT_DSV41_SUM_MIXER_LANES), most(TT_DSV41_SUM_MIXER_LANES),
        at(TT_DSV41_SUM_MIXER_KERNEL), most(TT_DSV41_SUM_MIXER_KERNEL), at(TT_DSV41_SUM_MIXER_TAILS),
        most(TT_DSV41_SUM_MIXER_TAILS), at(TT_DSV41_SUM_MIXER_ACKED), most(TT_DSV41_SUM_MIXER_ACKED),
        at(TT_DSV41_SUM_MIXER_WORDS), most(TT_DSV41_SUM_MIXER_WORDS), median(share), share.back());
}

// A finished launch's ranks' writers over the chips `chips`, a line: how long a writer's done words waited for their
// slices' and flag lines' acknowledgements, over the gatherers that wrote own-chip ranks (a unit's, the longest) and
// the hubs whose landers wrote column pieces (a piece's, from its last write's issue to its done words: the mean
// and the longest), and those gatherers' two cores' checks of NoC 0's initiator 3, their cycles over the launch.
static void dsv41_sum_record_writers_times(TtSimApi &api, const Dsv41Step &step, const std::vector<size_t> &chips) {
    std::vector<double> pushed_us, landed_us, landed_mean_us;
    std::array<std::vector<double>, 2> guard;
    uint32_t pieces = 0, gatherers = 0;
    for (size_t chip : chips) {
        const double mhz = step.chips[chip].mhz;
        for (uint32_t i = 0; i < TT_DSV41_CHIP_EXPERTS * 2u; ++i) {
            TtDsv41SumRecordPush push{};
            read_tile_bytes(api, chip, dsv41_gatherer(step.chips[chip].plan, i / 2u, i % 2u).coord,
                            TT_DSV41_SUM_RECORD_PUSH_ADDR, &push, sizeof(push));
            ++gatherers;
            if (push.waited == 0u) {
                continue;
            }
            pushed_us.push_back(push.waited / mhz);
            guard[0].push_back(push.guard[0]);
            guard[1].push_back(push.guard[1]);
        }
        for (const EthEnd &end : step.ends) {
            TtDsv41SumRecordLand land{};
            if (end.chip != chip) {
                continue;
            }
            read_tile_bytes(api, chip, step.hubs[eth_end_index(end)].coord, TT_DSV41_SUM_RECORD_LAND_ADDR, &land,
                            sizeof(land));
            if (land.pieces == 0u) {
                continue;
            }
            landed_us.push_back(land.waited / mhz);
            landed_mean_us.push_back(land.waited_sum / mhz / double(land.pieces));
            pieces += land.pieces;
        }
    }
    if (pushed_us.empty() || landed_us.empty()) {
        std::printf(
            "   the ranks' writers to the records: %zu of %u gatherers wrote own-chip ranks and %zu hubs' landers "
            "column pieces\n",
            pushed_us.size(), gatherers, landed_us.size());
        return;
    }
    for (std::vector<double> *of : {&pushed_us, &landed_us, &landed_mean_us, &guard[0], &guard[1]}) {
        std::sort(of->begin(), of->end());
    }
    const auto median = [](const std::vector<double> &sorted) { return sorted[sorted.size() / 2u]; };
    std::printf(
        "   the ranks' writers to the records, how long a writer's done words waited for their slices' and flag "
        "lines' acknowledgements: a gatherer's unit's own-chip ranks at the longest %.1f us (the median of the "
        "%zu of %u gatherers that wrote; the most %.1f); a hub's lander's column piece's, from its last "
        "write's issue to its done words, %.1f us a piece (the median of %zu hubs' means; the most %.1f) and "
        "at the longest %.1f (the most %.1f), %u pieces; those gatherers' checks of NoC 0's initiator 3 over "
        "the launch, the NCRISC's %.0f cycles (the most %.0f), the BRISC's %.0f (the most %.0f)\n",
        median(pushed_us), pushed_us.size(), gatherers, pushed_us.back(), median(landed_mean_us), landed_us.size(),
        landed_mean_us.back(), median(landed_us), landed_us.back(), pieces, median(guard[0]), guard[0].back(),
        median(guard[1]), guard[1].back());
}

// A finished launch's summers' visits over the chips `chips` (each of `users` users), a line: a summer's mean
// cycles a read-in by site, a streams' write-back, the launch's last site's tails' and the zeroing of the L1 copies a
// write-back, in us, the median summer and the most. Then the ranks' writers' line
// (dsv41_sum_record_writers_times) and the mixers' (dsv41_sum_mixers_times).
static void dsv41_sum_records_times(TtSimApi &api, const Dsv41Step &step, const std::vector<size_t> &chips,
                                    uint32_t users) {
    std::array<std::vector<double>, TT_DSV41_SUM_RECORD_STAMPS> us;
    for (size_t chip : chips) {
        const Dsv41Summers summers = dsv41_summers(step.chips[chip].plan, users);
        for (uint32_t s = 0; s < summers.count; ++s) {
            const TtDsv41SumRecordLine line = dsv41_sum_record_line(api, chip, summers.coords[s]);
            // A launch of P passes: P attention read-ins and P - 1 FFN ones, a write-back for each and the last's.
            const uint32_t attention = (line.ins + 1u) / TT_DSV41_SITES, ffn = line.ins - attention;
            if (line.ins == 0u || line.outs != line.ins + 1u) {
                throw std::runtime_error("prefill pass: " + worker_name(chip, summers.coords[s]) + " (summer " +
                                         std::to_string(s) + ") counts " + std::to_string(line.ins) +
                                         " read-ins of its rows' records and " + std::to_string(line.outs) +
                                         " write-backs");
            }
            const std::array<uint32_t, TT_DSV41_SUM_RECORD_STAMPS> counts = {ffn, attention, line.outs, 1u, line.outs};
            for (size_t k = 0; k < us.size(); ++k) {
                if (counts[k] != 0u) {
                    us[k].push_back(line.cycles[k] / step.chips[chip].mhz / double(counts[k]));
                }
            }
        }
    }
    for (std::vector<double> &of : us) {
        if (of.empty()) {
            throw std::runtime_error("prefill pass: no summer of the launch read in at each site and wrote back");
        }
        std::sort(of.begin(), of.end());
    }
    const auto median = [](const std::vector<double> &sorted) { return sorted[sorted.size() / 2u]; };
    const auto most = [](const std::vector<double> &sorted) { return sorted.back(); };
    std::printf(
        "   the summers' rows' records in DRAM (%u B a row and site: streams %u, a tail %zu; at the FFN site %u "
        "more, %u ranks' slices and their flag lines), a visit's parts in us, a summer's mean over the launch (the "
        "median summer; the most): the FFN site's read-in %.1f (%.1f), the attention site's %.1f (%.1f), the "
        "streams' write-back to its acknowledgement %.1f (%.1f), the launch's last site's tails' %.1f (%.1f; a "
        "site's mix tail is its column owner's), and the zeroing of the L1 copies (a write-back's, and a sum's "
        "ranks' first lines) a write-back %.1f (%.1f), which is the compare's, not a visit's; with dot members a "
        "write-back's holds its rows' flags to them, sent and acknowledged, before it, which are a visit's\n",
        TT_DSV41_SUM_RECORD_STREAMS_BYTES + uint32_t(sizeof(TtDsv41SumRecordTail)), TT_DSV41_SUM_RECORD_STREAMS_BYTES,
        sizeof(TtDsv41SumRecordTail), TT_DSV41_TOP_K * TT_DSV41_SLICE_BYTES + uint32_t(sizeof(TtDsv41SumRecordFlags)),
        TT_DSV41_TOP_K, median(us[TT_DSV41_SUM_RECORD_FFN_IN]), most(us[TT_DSV41_SUM_RECORD_FFN_IN]),
        median(us[TT_DSV41_SUM_RECORD_ATTENTION_IN]), most(us[TT_DSV41_SUM_RECORD_ATTENTION_IN]),
        median(us[TT_DSV41_SUM_RECORD_STREAMS_OUT]), most(us[TT_DSV41_SUM_RECORD_STREAMS_OUT]),
        median(us[TT_DSV41_SUM_RECORD_TAIL_OUT]), most(us[TT_DSV41_SUM_RECORD_TAIL_OUT]),
        median(us[TT_DSV41_SUM_RECORD_ZEROED]), most(us[TT_DSV41_SUM_RECORD_ZEROED]));
    dsv41_sum_record_writers_times(api, step, chips);
    dsv41_sum_mixers_times(api, step, chips);
}

// A finished group's summers' visits over the chips `chips` (each of `users` users), a line. A group's attention
// site's streams go out to the records of the FFN site its pass feeds and come back there, in counts no host rule
// holds yet, so the line is of a summer's whole launch and not of a visit: its read-ins, its write-backs and its
// cycles by part, in us, the median summer and the most.
static void dsv41_sum_records_group_times(TtSimApi &api, const Dsv41Step &step, const std::vector<size_t> &chips,
                                          uint32_t users) {
    std::array<std::vector<double>, TT_DSV41_SUM_RECORD_STAMPS> us;
    std::vector<double> ins, outs;
    for (size_t chip : chips) {
        const Dsv41Summers summers = dsv41_summers(step.chips[chip].plan, users);
        for (uint32_t s = 0; s < summers.count; ++s) {
            const TtDsv41SumRecordLine line = dsv41_sum_record_line(api, chip, summers.coords[s]);
            ins.push_back(line.ins);
            outs.push_back(line.outs);
            for (size_t k = 0; k < us.size(); ++k) {
                us[k].push_back(line.cycles[k] / step.chips[chip].mhz);
            }
        }
    }
    if (ins.empty()) {
        throw std::runtime_error("prefill pass: the group's chains' chips hold no summer");
    }
    for (std::vector<double> *of : {&ins, &outs, &us[0], &us[1], &us[2], &us[3], &us[4]}) {
        std::sort(of->begin(), of->end());
    }
    static_assert(TT_DSV41_SUM_RECORD_STAMPS == 5u, "the line names each part");
    const auto median = [](const std::vector<double> &sorted) { return sorted[sorted.size() / 2u]; };
    const auto most = [](const std::vector<double> &sorted) { return sorted.back(); };
    std::printf(
        "   the summers' rows' records in DRAM in a group, a summer's whole launch (the median summer; the most): "
        "%.0f read-ins (%.0f) and %.0f write-backs (%.0f); us in all: the FFN sites' read-ins %.1f (%.1f), the "
        "attention sites' %.1f (%.1f), the streams' write-backs to their acknowledgements %.1f (%.1f), the tails' "
        "%.1f (%.1f), and the zeroing of the L1 copies %.1f (%.1f), which is the compare's\n",
        median(ins), most(ins), median(outs), most(outs), median(us[TT_DSV41_SUM_RECORD_FFN_IN]),
        most(us[TT_DSV41_SUM_RECORD_FFN_IN]), median(us[TT_DSV41_SUM_RECORD_ATTENTION_IN]),
        most(us[TT_DSV41_SUM_RECORD_ATTENTION_IN]), median(us[TT_DSV41_SUM_RECORD_STREAMS_OUT]),
        most(us[TT_DSV41_SUM_RECORD_STREAMS_OUT]), median(us[TT_DSV41_SUM_RECORD_TAIL_OUT]),
        most(us[TT_DSV41_SUM_RECORD_TAIL_OUT]), median(us[TT_DSV41_SUM_RECORD_ZEROED]),
        most(us[TT_DSV41_SUM_RECORD_ZEROED]));
}

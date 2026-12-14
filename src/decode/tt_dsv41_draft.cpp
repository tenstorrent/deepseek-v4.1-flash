// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// DeepSeek V4.1 Flash's drafter on device: host side. Included by tt_backend.cpp after
// tt_dsv41.cpp, whose runtime and proxies it builds on, and tt_dsv41_engram.cpp, whose wkv role the ring rows' kv is a
// module of.

// The drafter's means of a row as its summers send them: each column's 4 streams (`h`, [stream][TT_DSV41_DIM])
// as the SFPU takes them (sfpu_dsv41_mean_body: added in stream order, times 0.25, rounded to BF16), then packed as a
// BFP8 row (dsv41_pack_row), whose place's exponents and datums are that place's summer's slices.
void dsv41_means_expected(const float *h, uint8_t *row) {
    std::array<float, TT_DSV41_DIM> means;
    for (uint32_t column = 0; column < TT_DSV41_DIM; ++column) {
        float sum = h[column];
        for (uint32_t j = 1; j < TT_DSV41_MHC_STREAMS; ++j) {
            sum = sfpu_add_value(sum, h[j * TT_DSV41_DIM + column]);
        }
        means[column] = bf16_to_fp32(sfpu_round_bf16_proxy(std::bit_cast<uint32_t>(sfpu_mul_value(sum, 0.25f))));
    }
    dsv41_pack_row(means.data(), row);
}

// Where a checked row's mean lies at a place: the chip and its column owner's tile there, the row's slice's exponents
// and datums in the owner's means (dsv41_owner_means_group) and its flag, and x_attn's flag of the same row.
struct Dsv41MeansEntry {
    size_t row, chip;
    uint32_t place, coord, exponents, datums, flag, attn_flag;
};

// The owners' means entries that hold the rows the step's proxy checks (dsv41_checked_rows of every `stride`-th chip),
// `row` a checked row's index. A chip's entries in turn: a host thread a chip.
template<typename At> void dsv41_step_means_entries(const Dsv41Step &step, uint32_t users, size_t stride, At at) {
    const Dsv41Shape shape = dsv41_shape(users);
    const uint32_t column_rows = dsv41_column_rows(dsv41_shape(users));
    host_parallel(step.chips.size(), [&](size_t chip) {
        const uint32_t block = step.places[chip] / TT_DSV41_BLOCK_CHIPS,
                       place = step.places[chip] % TT_DSV41_BLOCK_CHIPS;
        for (uint32_t row = 0; row < shape.block_rows; ++row) {
            const Dsv41RowHome home = dsv41_row_home(shape, row);
            const size_t home_chip = step.block_chips[block * TT_DSV41_BLOCK_CHIPS + home.place];
            if (home_chip % stride) {
                continue;
            }
            const uint32_t column_row = row % column_rows, at_row = column_row % TT_DSV41_GROUP_ROWS;
            const uint32_t group = dsv41_owner_means_group(column_row / TT_DSV41_GROUP_ROWS);
            at(Dsv41MeansEntry{home_chip / stride * users + home.chip_row, chip, place,
                               step.chips[chip].owners[row / column_rows], group + at_row * TT_DSV41_SLICE_EXPONENTS,
                               group + TT_DSV41_GROUP_VALUES / 16u + at_row * TT_DSV41_SLICE,
                               dsv41_owner_means_flag(column_row), dsv41_owner_attn_flag(column_row)});
        }
    });
}

// The means' x sections of a chip's DRAM at `users` rows a chip, each to `at`: its group, its index, its DRAM
// endpoint and address there, and its bytes.
template<typename At> void dsv41_means_sections(uint32_t users, At at) {
    const Dsv41Shape shape = dsv41_shape(users);
    for (uint32_t i = 0; i < dsv41_engram_groups(shape) * TT_DSV41_MEANS_SECTIONS; ++i) {
        const uint32_t group = i / TT_DSV41_MEANS_SECTIONS, section = i % TT_DSV41_MEANS_SECTIONS;
        at(group, section, dram_endpoint(section % TT_BH_DRAM_CHANNELS, 0u).coord, dsv41_means_x_dram(group, section),
           dsv41_shared_x_section_bytes(TT_DSV41_ENGRAM_ROW_CHUNKS,
                                        dsv41_engram_group_rows(shape, group) / TT_MVMUL_TILE_DIM));
    }
}

// The park entries of the ring rows' kv that hold the rows the step's proxy checks: at(row, place, stage, chip,
// coord, addr) for checked row `row`'s 64 kv columns of `stage` at `place`, TT_DSV41_ENGRAM_PARK_ROW_BYTES at `addr`
// on DRAM `coord` of `chip`. A chip's entries in turn: a host thread a chip.
template<typename At> void dsv41_step_rings_park_entries(const Dsv41Step &step, uint32_t users, size_t stride, At at) {
    const Dsv41Shape shape = dsv41_shape(users);
    const uint32_t groups = dsv41_engram_groups(shape), rows = dsv41_engram_group_rows(shape, 0u);
    host_parallel(step.chips.size(), [&](size_t chip) {
        const uint32_t block = step.places[chip] / TT_DSV41_BLOCK_CHIPS,
                       place = step.places[chip] % TT_DSV41_BLOCK_CHIPS;
        for (uint32_t n = 0; n < groups * rows * TT_DSV41_DRAFT_STAGES; ++n) {
            const uint32_t stage = n % TT_DSV41_DRAFT_STAGES, r = n / TT_DSV41_DRAFT_STAGES % rows,
                           group = n / TT_DSV41_DRAFT_STAGES / rows;
            const Dsv41RowHome home = dsv41_row_home(shape, dsv41_engram_block_row(shape, group, r));
            const size_t home_chip = step.block_chips[block * TT_DSV41_BLOCK_CHIPS + home.place];
            if (home_chip % stride) {
                continue;
            }
            at(home_chip / stride * users + home.chip_row, place, stage, chip, dram_endpoint(stage, 0u).coord,
               dsv41_rings_park(group) + r * TT_DSV41_ENGRAM_PARK_ROW_BYTES);
        }
    });
}

// The chips of a launch's `chips` that hold ring rows at home and write ring windows: those that home rows, each its
// own users'; by heads every chip, each every block user's (dsv41_rings_heads_run).
static size_t dsv41_ring_chips(size_t chips) {
    return dsv41_bench_heads() ? chips : dsv41_home_chips(chips);
}

// The entries of the ring rows' kv at home for the rows the step's proxy checks: at(row, place, stage, chip,
// coord, addr) for checked row `row`'s 64 kv columns of `stage` from `place` of its block, as a chip `chip` that
// holds them does (dsv41_ring_chips: the row among the rows it attends, dsv41_rings_home_rows a home group),
// TT_DSV41_ENGRAM_PARK_ROW_BYTES at `addr` on DRAM `coord`. A chip's entries in turn: a host thread a chip.
template<typename At> void dsv41_step_rings_home_entries(const Dsv41Step &step, uint32_t users, size_t stride, At at) {
    const Dsv41Shape shape = dsv41_shape(users);
    const uint32_t home_rows = dsv41_rings_home_rows(shape, dsv41_bench_heads());
    host_parallel(dsv41_ring_chips(step.chips.size()), [&](size_t chip) {
        for (uint32_t n = 0; n < shape.attend_rows * TT_DSV41_BLOCK_CHIPS * TT_DSV41_DRAFT_STAGES; ++n) {
            const uint32_t stage = n % TT_DSV41_DRAFT_STAGES, place = n / TT_DSV41_DRAFT_STAGES % TT_DSV41_BLOCK_CHIPS,
                           row = n / TT_DSV41_DRAFT_STAGES / TT_DSV41_BLOCK_CHIPS;
            const Dsv41Attended home = dsv41_attended_row(chip, users, row);
            if (home.chip % stride) {
                continue;
            }
            at(home.chip / stride * users + home.row, place, stage, chip, dram_endpoint(place, 0u).coord,
               dsv41_rings_home_dram(row / home_rows, stage) + row % home_rows * TT_DSV41_ENGRAM_PARK_ROW_BYTES);
        }
    });
}

// Zeroes over the checked rows' entries of the owners' means and their flags, over every chip's x sections of them
// and over the checked rows' entries of the ring rows' park and of their home chips' copies, so that the compare
// after a launch takes none of an earlier launch's bytes.
void dsv41_clear_step_means(TtSimApi &api, const Dsv41Step &step, uint32_t users, size_t stride) {
    const std::array<uint8_t, TT_DSV41_SLICE> zeros{};
    dsv41_step_means_entries(step, users, stride, [&](const Dsv41MeansEntry &e) {
        write_tile_bytes(api, e.chip, e.coord, e.exponents, zeros.data(), TT_DSV41_SLICE_EXPONENTS);
        write_tile_bytes(api, e.chip, e.coord, e.datums, zeros.data(), TT_DSV41_SLICE);
        write_tile_bytes(api, e.chip, e.coord, e.flag, zeros.data(), TT_EP32_FLAG_STRIDE);
    });
    const std::vector<uint8_t> section(TT_DSV41_ENGRAM_X_SECTION_BYTES);
    host_parallel(step.chips.size(), [&](size_t chip) {
        dsv41_means_sections(users, [&](uint32_t, uint32_t, uint32_t coord, uint32_t addr, uint32_t bytes) {
            write_tile_bytes(api, chip, coord, addr, section.data(), bytes);
        });
    });
    const std::array<uint8_t, TT_DSV41_ENGRAM_PARK_ROW_BYTES> row{};
    const auto clear = [&](size_t, uint32_t, uint32_t, size_t chip, uint32_t coord, uint32_t addr) {
        write_tile_bytes(api, chip, coord, addr, row.data(), row.size());
    };
    dsv41_step_rings_park_entries(step, users, stride, clear);
    dsv41_step_rings_home_entries(step, users, stride, clear);
}

// A chip's owners' means' flags, which their gather waits on by order (means_await), and stamps of the gather, of
// the ring rows' sender and of their writer zeroed before a launch (TtDsv41MeansStamps, TtDsv41RingRowsStamps,
// TtDsv41RingWriteStamps), and on the landed flags' owner the drafter's lines: the landed line and the ring rows'
// parked counts, then the flags of their home pieces, which the writers wait on by order.
void load_dsv41_step_means(TtSimApi &api, const Dsv41Step &step, size_t chip) {
    const std::array<TtDsv41MeansStamps, TT_DSV41_DRAFT_STAGES> stamps{};
    const TtDsv41RingRowsStamps sender{};
    const TtDsv41RingWriteStamps writer{};
    const std::vector<uint8_t> flags(TT_DSV41_OWNER_MEANS_END - TT_DSV41_OWNER_MEANS_FLAGS_ADDR);
    for (const uint32_t coord : step.chips[chip].owners) {
        write_tile_bytes(api, chip, coord, TT_DSV41_OWNER_MEANS_FLAGS_ADDR, flags.data(), flags.size());
        write_tile_bytes(api, chip, coord, TT_DSV41_OWNER_MEANS_STAMPS_ADDR, stamps.data(), sizeof(stamps));
        write_tile_bytes(api, chip, coord, TT_DSV41_OWNER_RING_ROWS_STAMPS_ADDR, &sender, sizeof(sender));
        write_tile_bytes(api, chip, coord, TT_DSV41_OWNER_RING_WRITE_STAMPS_ADDR, &writer, sizeof(writer));
    }
    static_assert(TT_DSV41_OWNER_RING_ROWS_FLAGS_ADDR == TT_DSV41_OWNER_DRAFT_LINES_END);
    const std::array<uint8_t, TT_DSV41_OWNER_RING_ROWS_TAILS_ADDR - TT_DSV41_OWNER_DRAFT_LINES_ADDR> lines{};
    write_tile_bytes(api, chip, step.chips[chip].owners[TT_DSV41_ENGRAM_LANDED], TT_DSV41_OWNER_DRAFT_LINES_ADDR,
                     lines.data(), lines.size());
}

// An owner's stamps of the gather.
std::array<TtDsv41MeansStamps, TT_DSV41_DRAFT_STAGES> dsv41_means_stamps(TtSimApi &api, size_t chip, uint32_t coord) {
    std::array<TtDsv41MeansStamps, TT_DSV41_DRAFT_STAGES> stamps;
    read_tile_bytes(api, chip, coord, TT_DSV41_OWNER_MEANS_STAMPS_ADDR, stamps.data(), sizeof(stamps));
    return stamps;
}

// An owner's stamps of the ring rows' sender and of its BRISC's wait for its TRISC1.
TtDsv41RingRowsStamps dsv41_ring_rows_stamps(TtSimApi &api, size_t chip, uint32_t coord) {
    TtDsv41RingRowsStamps stamps;
    read_tile_bytes(api, chip, coord, TT_DSV41_OWNER_RING_ROWS_STAMPS_ADDR, &stamps, sizeof(stamps));
    return stamps;
}

// An owner's stamps of the ring rows' writer.
TtDsv41RingWriteStamps dsv41_ring_write_stamps(TtSimApi &api, size_t chip, uint32_t coord) {
    TtDsv41RingWriteStamps stamps;
    read_tile_bytes(api, chip, coord, TT_DSV41_OWNER_RING_WRITE_STAMPS_ADDR, &stamps, sizeof(stamps));
    return stamps;
}

// How far each owner is in each stage's gather (TT_DSV41_MEANS_AT_*, a server's part above it), the landed flags'
// owner in the ring rows' sender (TT_DSV41_RING_ROWS_AT_*) and each owner in their writer (TT_DSV41_RING_WRITE_AT_*),
// for a hang's report.
std::string dsv41_means_marks(TtSimApi &api, const Dsv41Step &step) {
    std::string marks;
    for (size_t i = 0; i < step.chips.size() * TT_DSV41_CHIP_OWNERS; ++i) {
        const size_t chip = i / TT_DSV41_CHIP_OWNERS;
        const uint32_t coord = step.chips[chip].owners[i % TT_DSV41_CHIP_OWNERS];
        marks += "\n  " + worker_name(chip, coord) + ": the means' gather at";
        for (const TtDsv41MeansStamps &stamps : dsv41_means_stamps(api, chip, coord)) {
            marks += " " + std::to_string(stamps.at & 0xFFu) + " (part " + std::to_string(stamps.at >> 8) + ")";
        }
        if (i % TT_DSV41_CHIP_OWNERS == TT_DSV41_ENGRAM_LANDED) {
            const uint32_t at = dsv41_ring_rows_stamps(api, chip, coord).at;
            marks += "; the ring rows' sender at " + std::to_string(at & 0xFFu) + " (group " +
                     std::to_string(at >> 16) + ", stage " + std::to_string(at >> 8 & 0xFFu) + ")";
        }
        const uint32_t at = dsv41_ring_write_stamps(api, chip, coord).at;
        marks += "; the ring rows' writer at " + std::to_string(at & 0xFFu) + " (user " + std::to_string(at >> 16) +
                 ", stage " + std::to_string(at >> 8 & 0xFFu) + ")";
    }
    return marks;
}

// Every summer's time from its x_attn out to its means out (its profile's words 2 and 6) over the passes that take
// them in a launch of `passes` passes, sorted.
std::vector<double> dsv41_means_times(TtSimApi &api, const Dsv41Step &step, uint32_t users, uint32_t passes) {
    static_assert(TT_DSV41_SUM_PROFILE_PASSES > TT_DSV41_DRAFT_STAGES);
    std::vector<double> times;
    for (size_t chip = 0; chip < step.chips.size(); ++chip) {
        const Dsv41Summers summers = dsv41_summers(step.chips[chip].plan, users);
        for (uint32_t i = 0; i < summers.count; ++i) {
            std::vector<uint32_t> p(8u * TT_DSV41_SUM_PROFILE_PASSES);
            read_tile_bytes(api, chip, summers.coords[i], TT_DSV41_MOE_SUM_PROFILE_ADDR, p.data(), p.size() * 4u);
            for (uint32_t pass = passes - 1u - TT_DSV41_DRAFT_STAGES; pass + 1u < passes; ++pass) {
                const uint32_t at = 8u * (pass % TT_DSV41_SUM_PROFILE_PASSES);
                times.push_back(double(p[at + 6u] - p[at + 2u]) / step.chips[chip].mhz);
            }
        }
    }
    std::sort(times.begin(), times.end());
    return times;
}

// The ring rows' kv: the stages' ring matrices on the wkv role, its module TT_DSV41_MEANS_MODULE. What the bench
// leaves after a chip's synthetic matrices, in the part past the last.
std::array<uint32_t, 16> dsv41_rings_signature(uint32_t place) {
    return {0x52494E47u, 1u, place, TT_DSV41_RINGS_W_PARTS, TT_DSV41_ENGRAM_WKV_PART_BYTES};
}

// The drafter's stages' synthetic kv_norm weights (dsv41_dram_draft_kv_norm_addr), stage `stage`'s: drawn as a
// layer's (dsv41_kv_norm), past the backbone's layers'.
std::vector<float> dsv41_draft_kv_norm(uint32_t stage) {
    return dsv41_kv_norm(dsv41_dram_layers + stage);
}

// The stages' ring matrices as the wkv role's jobs take them ([stage TT_DSV41_BLOCK_CHIPS + place]), and each stage's
// kv_norm weight: what a verify's ring rows go through after their means.
struct Dsv41DraftRingWeights {
    std::vector<Dsv41SrcA> srca;
    std::vector<std::vector<float>> kv_norm;
};
// Those a step bench's launches with the rings run on (--rings): the synthetic draws its setup writes
// (dsv41_step_rings_setup) or a load's (dsv41_step_rings_load_setup). The proxies of the park and of the writers'
// entries go by them.
static std::optional<Dsv41DraftRingWeights> dsv41_bench_ring_weights;
static const Dsv41DraftRingWeights &dsv41_ring_weights() {
    if (!dsv41_bench_ring_weights) {
        throw std::runtime_error("dsv41 step: the ring rows' proxy is asked for before the bench's rings' setup");
    }
    return *dsv41_bench_ring_weights;
}

// The synthetic ring matrices and kv_norm rows (dsv41_wkv_weights of the means' module, dsv41_draft_kv_norm).
static Dsv41DraftRingWeights dsv41_synthetic_ring_weights() {
    constexpr uint32_t stages = TT_DSV41_DRAFT_STAGES, places = TT_DSV41_BLOCK_CHIPS;
    Dsv41DraftRingWeights w{std::vector<Dsv41SrcA>(stages * places), {}};
    host_parallel(w.srca.size(), [&](size_t at) {
        const std::vector<uint8_t> sections =
            dsv41_wkv_weights(TT_DSV41_MEANS_MODULE, uint32_t(at % places), uint32_t(at / places));
        w.srca[at] = dsv41_shared_srca(sections.data(), TT_DSV41_MEANS_SECTIONS, TT_DSV41_ENGRAM_ROW_CHUNKS);
    });
    for (uint32_t stage = 0; stage < stages; ++stage) {
        w.kv_norm.push_back(dsv41_draft_kv_norm(stage));
    }
    return w;
}

// A user's ring window of stage `stage` as a rings bench's load leaves it: random BFP8 keys, as a layer's window.
std::vector<uint8_t> dsv41_ring_window_bytes(size_t chip, uint32_t user, uint32_t stage) {
    static_assert(TT_DSV41_DRAFT_STAGES <= 4u);
    std::mt19937 random(uint32_t(0x52570000u + (chip * TT_DSV41_MAX_CHIP_USERS + user) * 4u + stage));
    return dsv41_random_attn_bytes(random, TT_DSV41_WINDOW_TILES);
}

// A rings bench's load of chip `chip`, of `users` rows a chip: the ring windows (dsv41_ring_window_bytes) of each
// user `fresh` names (dsv41_fresh_at), after its layers' (dsv41_ring_window); a run's users', which share a window,
// its first's. A user it does not name keeps the device's own. By heads also every other chip's user's whose rows
// the chip attends (dsv41_attended_row), as its home chip holds them.
void dsv41_write_ring_windows(TtSimApi &api, size_t chip, uint32_t users, const std::vector<bool> &fresh) {
    for (const auto &[home, user] : dsv41_ring_users(chip, users)) {
        if (!fresh[dsv41_fresh_at(home, user)]) {
            continue;
        }
        const TtDsv41RowEntry e = dsv41_row_entry(home, user * dsv41_user_rows, 0u);
        for (uint32_t stage = 0; stage < TT_DSV41_DRAFT_STAGES; ++stage) {
            const std::vector<uint8_t> window = dsv41_ring_window_bytes(home, dsv41_window_user(home, user), stage);
            write_tile_bytes(api, chip, e.window_coord, dsv41_ring_window(e.window_addr, e.layers, stage),
                             window.data(), window.size());
        }
    }
}

// Before a step bench's launches with the rings: the synthetic ring matrices (dsv41_wkv_weights) in every chip's DRAM
// (dsv41_rings_w_dram), and the stages' synthetic kv_norm rows (dsv41_draft_kv_norm) in their table on every channel.
// Refused, before any write, on a chip that holds a load with the release's ring matrices
// (dsv41_require_synthetic_rings).
void dsv41_step_rings_setup(TtSimApi &api, const Dsv41Step &step) {
    const auto begin = std::chrono::steady_clock::now();
    host_parallel(step.chips.size(), [&](size_t chip) { dsv41_require_synthetic_rings(api, chip, "a rings bench"); });
    host_parallel(step.chips.size(), [&](size_t chip) {
        for (uint32_t n = 0; n < TT_DSV41_DRAFT_STAGES * bh_dram_channels; ++n) {
            const uint32_t stage = n / bh_dram_channels;
            const std::vector<float> norm = dsv41_draft_kv_norm(stage);
            write_tile_bytes(api, chip, dram_endpoint(n % bh_dram_channels, 0u).coord,
                             uint32_t(dsv41_dram_draft_kv_norm_addr(stage)), norm.data(), TT_DSV41_KV_NORM_LAYER_BYTES);
        }
    });
    const size_t written =
        dsv41_wkv_sections(api, step,
                           {TT_DSV41_MEANS_MODULE, TT_DSV41_MEANS_MODULE, TT_DSV41_DRAFT_STAGES, TT_DSV41_RINGS_PARTS,
                            [](uint32_t, uint32_t part) { return dsv41_rings_w_dram(part); }, dsv41_rings_signature});
    if (written) {
        std::printf("dsv41 step: the synthetic ring matrices written to %zu chips' DRAM (%.1f s)\n", written,
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count());
    }
    dsv41_bench_ring_weights = dsv41_synthetic_ring_weights();
}

// A row's x of the ring matrices' K (BF16, dsv41_means_k's order) from its stages' means as the x sections hold them
// (`means`, [stage][row] BFP8 rows of `rows` rows).
std::vector<uint16_t> dsv41_rings_x(const std::vector<uint8_t> &means, size_t rows, size_t row) {
    std::vector<uint16_t> x(TT_DSV41_DRAFT_STAGES * TT_DSV41_DIM);
    for (uint32_t n = 0; n < x.size(); ++n) {
        const uint32_t stage = n / TT_DSV41_DIM, column = n % TT_DSV41_DIM;
        const uint8_t *m = &means[(stage * rows + row) * TT_DSV41_ROW_BYTES];
        x[dsv41_means_k(stage, column / TT_DSV41_SLICE, column % TT_DSV41_SLICE)] =
            dsv41_bfp8_value(m[column / 16u], m[TT_DSV41_DIM / 16u + column]);
    }
    return x;
}

// The ring rows' kv of the proxy's `rows` rows as a launch's wkv parks them, [stage][row][place][64] BF16: each row's
// x (dsv41_rings_x) through every place's stages' ring matrices (the bench's, dsv41_ring_weights) by the column
// kernel's proxy.
std::vector<uint16_t> dsv41_rings_park_expected(const std::vector<uint8_t> &means, size_t rows) {
    constexpr uint32_t columns = TT_DSV41_ENGRAM_PARK_ROW_BYTES / 2u, stages = TT_DSV41_DRAFT_STAGES;
    constexpr uint32_t k_chunks = stages * TT_DSV41_DIM / TT_MVMUL_TILE_DIM;
    const Dsv41DraftRingWeights &w = dsv41_ring_weights();
    std::vector<std::vector<uint16_t>> x(rows);
    host_parallel(rows, [&](size_t row) { x[row] = dsv41_rings_x(means, rows, row); });
    std::vector<uint16_t> park(stages * rows * TT_DSV41_BLOCK_CHIPS * columns);
    host_parallel(TT_DSV41_BLOCK_CHIPS * stages, [&](size_t n) {
        const uint32_t place = uint32_t(n / stages), stage = uint32_t(n % stages);
        const Dsv41SrcA &srca = w.srca[stage * TT_DSV41_BLOCK_CHIPS + place];
        for (size_t row = 0; row < rows; ++row) {
            dsv41_wkv_job_expected(srca, k_chunks, x[row].data(),
                                   &park[((stage * rows + row) * TT_DSV41_BLOCK_CHIPS + place) * columns]);
        }
    });
    return park;
}

// The checked rows' park entries of the ring rows' kv as a launch's wkv left them, against the proxy (`park`,
// dsv41_rings_park_expected of the proxy's means, made in `proxy` seconds), and every chip's parked counts at its
// landed flags' owner, a group's stages a verify with the rings, `before` of them before this one in its launch.
// Returns the values compared.
size_t check_dsv41_step_rings_park(TtSimApi &api, const Dsv41Step &step, uint32_t users, size_t stride,
                                   const std::vector<uint16_t> &park, double proxy, uint32_t before) {
    constexpr uint32_t columns = TT_DSV41_ENGRAM_PARK_ROW_BYTES / 2u;
    const auto begin = std::chrono::steady_clock::now();
    const std::vector<uint32_t> rows = dsv41_checked_rows(step.chips.size(), users, stride);
    for (size_t i = 0; i < step.chips.size() * dsv41_engram_groups(dsv41_shape(users)); ++i) {
        const size_t chip = i / dsv41_engram_groups(dsv41_shape(users));
        const uint32_t group = uint32_t(i % dsv41_engram_groups(dsv41_shape(users)));
        uint32_t parked;
        read_tile_bytes(api, chip, step.chips[chip].owners[TT_DSV41_ENGRAM_LANDED], dsv41_owner_rings_parked(group),
                        &parked, sizeof(parked));
        if (parked != (before + 1u) * TT_DSV41_DRAFT_STAGES) {
            throw std::runtime_error("dsv41 step: the ring rows' kv, chip " + std::to_string(chip) + " counts " +
                                     std::to_string(parked) + " stages of group " + std::to_string(group) +
                                     " parked, not " + std::to_string((before + 1u) * TT_DSV41_DRAFT_STAGES));
        }
    }
    std::atomic<size_t> checked = 0;
    dsv41_step_rings_park_entries(
        step, users, stride,
        [&](size_t row, uint32_t place, uint32_t stage, size_t chip, uint32_t coord, uint32_t addr) {
            std::array<uint16_t, columns> got;
            read_tile_bytes(api, chip, coord, addr, got.data(), sizeof(got));
            const uint16_t *want = &park[((stage * rows.size() + row) * TT_DSV41_BLOCK_CHIPS + place) * columns];
            const auto [g, w] = std::mismatch(got.begin(), got.end(), want);
            if (g != got.end()) {
                throw std::runtime_error("dsv41 step: the ring rows' kv, chip " + std::to_string(chip) +
                                         "'s columns of stage " + std::to_string(stage) + " for user " +
                                         std::to_string(rows[row]) + " differ from the proxy at column " +
                                         std::to_string(g - got.begin()) + ": " + std::to_string(*g) +
                                         ", the proxy has " + std::to_string(*w));
            }
            checked += columns;
        });
    std::printf("dsv41 step: the ring rows' kv as the launch's wkv parked it matches the proxy for %zu rows on their "
                "blocks' chips (%zu values of %u stages, each chip's groups counted parked; the proxy %.1f s, %.1f s "
                "in all)\n",
                rows.size(), checked.load(), TT_DSV41_DRAFT_STAGES, proxy,
                proxy + std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count());
    return checked;
}

// The checked rows' kv of the rings as their home chips hold it after a launch's sender, against the proxy
// (`park`, as check_dsv41_step_rings_park's): a row's 64 columns of each stage from each place of its block, in its
// home chip's DRAM. Before them every chip's pieces' flags at its landed flags' owner, each one layer past its landed
// line's (the layer after the launch's last pass). Returns the values compared; prints the sender's times, and what
// an owner's TRISC1 costs the step's end: how long before its BRISC came to wait for it the sender's last piece was
// sent and the gather's last stage landed (on the other owner its last stage served or forwarded), and that wait.
size_t check_dsv41_step_ring_rows(TtSimApi &api, const Dsv41Step &step, uint32_t users, size_t stride,
                                  const std::vector<uint16_t> &park) {
    constexpr uint32_t columns = TT_DSV41_ENGRAM_PARK_ROW_BYTES / 2u;
    const std::vector<uint32_t> rows = dsv41_checked_rows(step.chips.size(), users, stride);
    const uint32_t groups = dsv41_rings_home_groups(dsv41_shape(users), dsv41_bench_heads());
    const size_t ring_chips = dsv41_ring_chips(step.chips.size());
    const bool serves = dsv41_means_serves(dsv41_shape(users), TT_DSV41_ENGRAM_LANDED ^ 1u);
    std::vector<double> send_us, read_us, put_us, sender_ahead_us, landed_ahead_us, gather_ahead_us, join_us;
    for (size_t chip = 0; chip < step.chips.size(); ++chip) {
        const uint32_t owner = step.chips[chip].owners[TT_DSV41_ENGRAM_LANDED];
        uint32_t landed;
        read_tile_bytes(api, chip, owner, TT_DSV41_OWNER_MEANS_LANDED_ADDR, &landed, sizeof(landed));
        std::vector<uint32_t> flags(groups * TT_DSV41_DRAFT_STAGES * TT_DSV41_BLOCK_CHIPS * TT_EP32_FLAG_STRIDE / 4u);
        read_tile_bytes(api, chip, owner, TT_DSV41_OWNER_RING_ROWS_FLAGS_ADDR, flags.data(), flags.size() * 4u);
        // A chip that holds no ring is sent none.
        for (uint32_t n = 0; chip < ring_chips && n < groups * TT_DSV41_DRAFT_STAGES * TT_DSV41_BLOCK_CHIPS; ++n) {
            const uint32_t flag = flags[n * TT_EP32_FLAG_STRIDE / 4u];
            if (flag != tt_nonce_add(landed, 1u)) {
                throw std::runtime_error(
                    "dsv41 step: the ring rows at home, chip " + std::to_string(chip) + "'s piece of group " +
                    std::to_string(n / TT_DSV41_BLOCK_CHIPS / TT_DSV41_DRAFT_STAGES) + " stage " +
                    std::to_string(n / TT_DSV41_BLOCK_CHIPS % TT_DSV41_DRAFT_STAGES) + " from place " +
                    std::to_string(n % TT_DSV41_BLOCK_CHIPS) + " is under the flag " + std::to_string(flag) +
                    ", not the layer after its landed line's " + std::to_string(landed));
            }
        }
        const double mhz = step.chips[chip].mhz;
        const TtDsv41RingRowsStamps sender = dsv41_ring_rows_stamps(api, chip, owner);
        send_us.push_back(double(sender.sent - sender.parked) / mhz);
        read_us.push_back(double(sender.read) / mhz);
        put_us.push_back(double(sender.put) / mhz);
        sender_ahead_us.push_back(double(int32_t(sender.join - sender.sent)) / mhz);
        landed_ahead_us.push_back(
            double(int32_t(sender.join - dsv41_means_stamps(api, chip, owner)[TT_DSV41_DRAFT_STAGES - 1u].landed)) /
            mhz);
        join_us.push_back(double(sender.joined) / mhz);
        const uint32_t other = step.chips[chip].owners[TT_DSV41_ENGRAM_LANDED ^ 1u];
        const TtDsv41RingRowsStamps wait = dsv41_ring_rows_stamps(api, chip, other);
        const TtDsv41MeansStamps gather = dsv41_means_stamps(api, chip, other)[TT_DSV41_DRAFT_STAGES - 1u];
        gather_ahead_us.push_back(double(int32_t(wait.join - (serves ? gather.sent : gather.forwarded))) / mhz);
        join_us.push_back(double(wait.joined) / mhz);
    }
    std::atomic<size_t> checked = 0;
    dsv41_step_rings_home_entries(
        step, users, stride,
        [&](size_t row, uint32_t place, uint32_t stage, size_t chip, uint32_t coord, uint32_t addr) {
            std::array<uint16_t, columns> got;
            read_tile_bytes(api, chip, coord, addr, got.data(), sizeof(got));
            const uint16_t *want = &park[((stage * rows.size() + row) * TT_DSV41_BLOCK_CHIPS + place) * columns];
            const auto [g, w] = std::mismatch(got.begin(), got.end(), want);
            if (g != got.end()) {
                throw std::runtime_error("dsv41 step: the ring rows at home, chip " + std::to_string(chip) +
                                         "'s copy of stage " + std::to_string(stage) + " from place " +
                                         std::to_string(place) + " for user " + std::to_string(rows[row]) +
                                         " differs from the proxy at column " + std::to_string(g - got.begin()) + ": " +
                                         std::to_string(*g) + ", the proxy has " + std::to_string(*w));
            }
            checked += columns;
        });
    for (std::vector<double> *v :
         {&send_us, &read_us, &put_us, &sender_ahead_us, &landed_ahead_us, &gather_ahead_us, &join_us}) {
        std::sort(v->begin(), v->end());
    }
    const auto median = [](const std::vector<double> &v) { return dsv41_median(v, "the ring rows' sender's times"); };
    std::printf("dsv41 step: the ring rows' kv at their home chips matches the proxy for %zu rows (%zu values of %u "
                "stages from their blocks' 8 places, each chip's pieces flagged); a chip's sender, median (longest) "
                "us: its first group parked to its last piece sent %.1f (%.1f), reading %.1f (%.1f), putting %.1f "
                "(%.1f); an owner's BRISC came to wait for its TRISC1 at the step's end %.1f us after the sender's "
                "last piece (least %.1f) and %.1f after its gather's last stage landed (least %.1f), the other "
                "owner's %.1f after its gather's last (least %.1f), and waited %.2f (%.2f)\n",
                rows.size(), checked.load(), TT_DSV41_DRAFT_STAGES, median(send_us), send_us.back(), median(read_us),
                read_us.back(), median(put_us), put_us.back(), median(sender_ahead_us), sender_ahead_us.front(),
                median(landed_ahead_us), landed_ahead_us.front(), median(gather_ahead_us), gather_ahead_us.front(),
                median(join_us), join_us.back());
    return checked;
}

// The ring rows' kv by the role's stamps of a launch of `passes` passes, as dsv41_park_report reads Engram's. A run (a
// stage's job on a team's member, through the team's K parts): its time, and its end against its member's rows of
// the pass (a run that ends after them holds the member's experts). A stage's chain on a chip: its first part begun
// after the chip's wo_b (its caster's x cast by then), a part of the first round begun after the part before (its
// words in), and its last part done, from the first's start and from the chip's wo_b.
void dsv41_rings_park_report(TtSimApi &api, const Dsv41Step &step, uint32_t users, uint32_t passes) {
    constexpr uint32_t stages = TT_DSV41_DRAFT_STAGES, parts = TT_DSV41_RINGS_PARTS;
    const uint32_t pass = dsv41_rings_pass(passes), p = (pass - 1u) % TT_DSV41_MOE_PROFILE_PASSES;
    const std::vector<std::vector<Dsv41MemberStamps>> stamps = dsv41_member_stamps(api, step);
    std::vector<double> run_us, lead_us, first_us, step_us, chain_us, whole_us;
    for (size_t chip = 0; chip < step.chips.size(); ++chip) {
        const double mhz = step.chips[chip].mhz;
        const auto us = [&](uint32_t later, uint32_t earlier) { return double(int32_t(later - earlier)) / mhz; };
        const Dsv41MoePlan &plan = step.chips[chip].plan;
        const std::vector<Dsv41SharedRole> roles = dsv41_shared_roles(plan, users);
        const std::vector<Dsv41JobStamps> wo_bs = dsv41_job_stamps(stamps[chip], roles, TT_DSV41_SHARED_WO_B, p);
        const uint32_t wo_b =
            std::max_element(wo_bs.begin(), wo_bs.end(), [](const Dsv41JobStamps &a, const Dsv41JobStamps &b) {
                return dsv41_stamp_after(b.done, a.done);
            })->done;
        // A stage's part's start, where its member's run begins with it, and its end, where the run ends with it.
        std::array<std::array<uint32_t, parts>, stages> begun{}, done{};
        for (const Dsv41SharedRole &r : roles) {
            const uint32_t stage = r.index / TT_DSV41_WKV_PARTS % TT_DSV41_PART_TEAM;
            if (r.role != TT_DSV41_SHARED_WKV || stage >= stages) {
                continue;
            }
            const uint32_t team = plan.members[r.at].expert;
            const uint32_t *run = stamps[chip][r.at].shared.data() + 2u * (p * TT_DSV41_MEMBER_JOBS + r.slot);
            const uint32_t rows = stamps[chip][r.at].timeline[4u * (pass % TT_DSV41_MOE_PROFILE_PASSES) + 1u];
            begun[stage][dsv41_rings_part(team, 0u)] = run[0];
            done[stage][dsv41_rings_part(team, dsv41_rings_rounds(team) - 1u)] = run[1];
            run_us.push_back(us(run[1], run[0]));
            lead_us.push_back(us(rows, run[1]));
        }
        for (uint32_t n = 0; n < stages * TT_DSV41_CHIP_EXPERTS; ++n) {
            const uint32_t stage = n / TT_DSV41_CHIP_EXPERTS, k = n % TT_DSV41_CHIP_EXPERTS;
            (k ? step_us : first_us).push_back(us(begun[stage][k], k ? begun[stage][k - 1u] : wo_b));
        }
        for (uint32_t stage = 0; stage < stages; ++stage) {
            chain_us.push_back(us(done[stage][parts - 1u], begun[stage][0]));
            whole_us.push_back(us(done[stage][parts - 1u], wo_b));
        }
    }
    for (std::vector<double> *v : {&run_us, &lead_us, &first_us, &step_us, &chain_us, &whole_us}) {
        std::sort(v->begin(), v->end());
    }
    const auto at = [](const std::vector<double> &v, size_t tenths) {
        return v[std::min(v.size() - 1u, v.size() * tenths / 10u)];
    };
    const size_t late = size_t(std::lower_bound(lead_us.begin(), lead_us.end(), 0.0) - lead_us.begin());
    std::printf("dsv41 step: the ring rows' kv by wkv in pass %u's window, %zu runs on %zu chips: a run %.1f us "
                "(median; longest %.1f), done %.1f us before its member's rows of the pass are in (a tenth under "
                "%.1f, least %.1f; %zu runs after them); a stage's chain of %u K parts: the first begun %.1f us "
                "after its chip's wo_b (latest %.1f), a part of the first %u begun %.1f us after the part before "
                "(longest %.1f), the last done %.1f us after the first began (longest %.1f), %.1f after the wo_b "
                "(latest %.1f)\n",
                pass, run_us.size(), step.chips.size(), at(run_us, 5u), run_us.back(), at(lead_us, 5u), at(lead_us, 1u),
                lead_us.front(), late, parts, at(first_us, 5u), first_us.back(), TT_DSV41_CHIP_EXPERTS, at(step_us, 5u),
                step_us.back(), at(chain_us, 5u), chain_us.back(), at(whole_us, 5u), whole_us.back());
}

// The ring rows' kv on the host (tt-lab dsv41-step-bench --test). The role's plan at 4, 16 and 32 rows a chip: a
// member takes one wkv job, so its line's one next is that job's; Engram's chain of a run follows the nexts from its
// first K part to its last, where dsv41_wkv_last ends it and it reads none; a stage's ring chain follows them through
// the TT_DSV41_RINGS_PARTS parts, part k on team dsv41_rings_team(k)'s member of the stage's run, in the round the
// firmware gives that team's part (dsv41_rings_part). Then the proxy over the parts: a row's Dst words handed on as
// FP32 from each K part to the next are the whole K's.
void dsv41_step_rings_test(const Dsv41Step &step) {
    constexpr uint32_t parts = TT_DSV41_WKV_PARTS, part_chunks = TT_DSV41_ENGRAM_WKV_PART_CHUNKS;
    const Dsv41MoePlan &plan = step.chips[0].plan;
    const uint32_t ends = dsv41_bench_step_ends;
    dsv41_bench_step_ends = TT_DSV41_STEP_START | TT_DSV41_STEP_ENGRAM;
    for (const uint32_t users : {4u, 16u, 32u}) {
        const auto refuse = [&](const std::string &what) {
            throw std::runtime_error("dsv41 step test: the wkv plan at " + std::to_string(users) +
                                     " rows a chip: " + what);
        };
        std::map<uint32_t, uint32_t> job;
        for (const Dsv41SharedRole &r : dsv41_shared_roles(plan, users)) {
            if (r.role == TT_DSV41_SHARED_WKV && !job.emplace(r.at, r.index).second) {
                refuse("member " + std::to_string(r.at) + " takes two wkv jobs");
            }
        }
        for (uint32_t n = 0; n < TT_DSV41_WKV_RUNS * parts; ++n) {
            const uint32_t at = dsv41_wkv_member(plan, n / parts, n % parts);
            if (job.at(at) != n || dsv41_wkv_last(n % parts) != (n % parts + 1u == parts) ||
                (!dsv41_wkv_last(n % parts) && job.at(dsv41_wkv_next(plan, n)) != n + 1u)) {
                refuse("Engram's chain of run " + std::to_string(n / parts) + " leaves its K parts at part " +
                       std::to_string(n % parts));
            }
        }
        for (uint32_t n = 0, at = 0; n < TT_DSV41_DRAFT_STAGES * TT_DSV41_RINGS_PARTS; ++n) {
            const uint32_t stage = n / TT_DSV41_RINGS_PARTS, k = n % TT_DSV41_RINGS_PARTS;
            at = k ? dsv41_wkv_next(plan, job.at(at)) : dsv41_wkv_member(plan, stage, 0u);
            const uint32_t team = plan.members[at].expert, run = job.at(at) / parts;
            if (team != dsv41_rings_team(k) || at / plan.team != team || run % TT_DSV41_PART_TEAM != stage ||
                dsv41_rings_round(k) >= dsv41_rings_rounds(team) || dsv41_rings_part(team, dsv41_rings_round(k)) != k) {
                refuse("stage " + std::to_string(stage) + "'s ring chain leaves its K parts at part " +
                       std::to_string(k));
            }
        }
    }
    dsv41_bench_step_ends = ends;
    std::mt19937 random(4411u);
    Ep32Normal normal(random, 1.0f / 16.0f);
    std::vector<uint16_t> x(TT_DSV41_DRAFT_STAGES * TT_DSV41_DIM);
    dsv41_random_rows(normal, x);
    const std::vector<uint8_t> w = dsv41_wkv_weights(TT_DSV41_MEANS_MODULE, 0u, 0u);
    const Dsv41SrcA srca = dsv41_shared_srca(w.data(), TT_DSV41_MEANS_SECTIONS, TT_DSV41_ENGRAM_ROW_CHUNKS);
    const auto whole =
        dsv41_shared_words_expected(srca, uint32_t(x.size() / 16u), x.data(), [](uint32_t c) { return c; });
    for (uint32_t t = 0; t < TT_DSV41_SHARED_TILES; ++t) {
        uint32_t dst[16] = {}, b[16];
        for (uint32_t c = 0; c < x.size() / 16u; ++c) {
            const bool handed = c && c % part_chunks == 0u;
            for (uint32_t j = 0; j < 16u; ++j) {
                dst[j] = handed ? dst_encode_fp32_proxy(dst_decode_fp32_proxy(dst[j])) : dst[j];
                b[j] = src_from_bf16_proxy(x[16u * c + j]);
            }
            tt_mvmul_row((const uint32_t (*)[16])srca[c * TT_DSV41_SHARED_TILES + t].data(), b, 0u, dst);
        }
        for (uint32_t j = 0; j < 16u; ++j) {
            if (dst_decode_fp32_proxy(dst[j]) != whole[t * 16u + j]) {
                throw std::runtime_error("dsv41 step test: a ring column's words through its " +
                                         std::to_string(TT_DSV41_RINGS_PARTS) + " K parts are not the whole K's");
            }
        }
    }
    std::printf("dsv41 step rings: the wkv plan holds Engram's chains and the stages' ring chains of %u K parts at 4, "
                "16 and 32 rows a chip; a column's words through the parts are the whole K's\n",
                TT_DSV41_RINGS_PARTS);
}

// The checked rows' entries of the owners' means as the summers of a launch of `passes` passes left them, against the
// proxy's rows (`means`, dsv41_step_expected's): the last stage's, which lies over the earlier ones' in an owner's one
// area, each under a flag one layer before its row's x_attn's of the end's pass. Then every stage's in the chips' x
// sections (check_dsv41_step_means_x), the ring rows' kv made of them (check_dsv41_step_rings_park) and that kv at
// the rows' home chips (check_dsv41_step_ring_rows), then the writers' windows (check_dsv41_step_rings), the verify
// as `verify` says. Returns the bytes and values compared; prints the summers', the gather's and the wkv runs' times.
size_t check_dsv41_step_means(TtSimApi &api, const Dsv41Step &step, uint32_t users, uint32_t passes, size_t stride,
                              const std::vector<uint8_t> &means, const Dsv41RingsVerify &verify) {
    constexpr uint32_t exponents = TT_DSV41_SLICE_EXPONENTS, bytes = exponents + TT_DSV41_SLICE,
                       stage = TT_DSV41_DRAFT_STAGES - 1u;
    const std::vector<uint32_t> rows = dsv41_checked_rows(step.chips.size(), users, stride);
    if (means.size() != TT_DSV41_DRAFT_STAGES * rows.size() * TT_DSV41_ROW_BYTES) {
        throw std::runtime_error("dsv41 step: the proxy holds " + std::to_string(means.size()) +
                                 " bytes of the drafter's means, the checked rows take " +
                                 std::to_string(TT_DSV41_DRAFT_STAGES * rows.size() * TT_DSV41_ROW_BYTES));
    }
    std::atomic<size_t> checked = 0;
    dsv41_step_means_entries(step, users, stride, [&](const Dsv41MeansEntry &e) {
        const std::string where = "dsv41 step: the owners' means, chip " + std::to_string(e.chip) +
                                  "'s slice of stage " + std::to_string(stage) + " for user " +
                                  std::to_string(rows[e.row]);
        uint32_t flag[2], attn_flag[2];
        read_tile_bytes(api, e.chip, e.coord, e.flag, flag, sizeof(flag));
        read_tile_bytes(api, e.chip, e.coord, e.attn_flag, attn_flag, sizeof(attn_flag));
        if (tt_nonce_add(flag[0], 1u) != attn_flag[0]) {
            throw std::runtime_error(where + " is under the flag " + std::to_string(flag[0]) +
                                     ", not the layer before its x_attn's " + std::to_string(attn_flag[0]));
        }
        std::array<uint8_t, bytes> got, want;
        read_tile_bytes(api, e.chip, e.coord, e.exponents, got.data(), exponents);
        read_tile_bytes(api, e.chip, e.coord, e.datums, got.data() + exponents, TT_DSV41_SLICE);
        const uint8_t *row = &means[(stage * rows.size() + e.row) * TT_DSV41_ROW_BYTES];
        std::copy_n(row + e.place * exponents, exponents, want.begin());
        std::copy_n(row + TT_DSV41_DIM / 16u + e.place * TT_DSV41_SLICE, TT_DSV41_SLICE, want.begin() + exponents);
        const auto [g, w] = std::mismatch(got.begin(), got.end(), want.begin());
        if (g != got.end()) {
            throw std::runtime_error(where + " differs from the proxy at byte " + std::to_string(g - got.begin()) +
                                     " (its " + std::to_string(exponents) + " exponents, then its datums): " +
                                     std::to_string(*g) + ", the proxy has " + std::to_string(*w));
        }
        checked += bytes;
    });
    const size_t sections = check_dsv41_step_means_x(api, step, users, stride, means);
    const auto begin = std::chrono::steady_clock::now();
    const std::vector<uint16_t> park = dsv41_rings_park_expected(means, rows.size());
    const double proxy = std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
    const size_t parked = check_dsv41_step_rings_park(api, step, users, stride, park, proxy, verify.before);
    const size_t home = check_dsv41_step_ring_rows(api, step, users, stride, park) +
                        check_dsv41_step_rings(api, step, users, stride, park, verify);
    const std::vector<double> times = dsv41_means_times(api, step, users, passes);
    std::printf("dsv41 step: the drafter's means match the proxy for %zu rows on their blocks' chips: as the launch's "
                "summers sent them to their column owners (%zu bytes of BFP8 slices, the last of %u stages, each "
                "under its flag) and as their gather left them in the chips' DRAM (%zu bytes of x sections, every "
                "stage); a summer's means after its x_attn out, median (longest) %.1f (%.1f) us\n",
                rows.size(), checked.load(), TT_DSV41_DRAFT_STAGES, sections,
                dsv41_median(times, "the summers' means' times"), times.back());
    dsv41_means_gather_report(api, step, users, passes);
    dsv41_rings_park_report(api, step, users, passes);
    return checked + sections + parked + home;
}

// The means' x sections in every chip's DRAM as a launch's gather left them, against the proxy's rows (`means`):
// the bytes of the checked rows, each on its block's every chip, all three stages. Returns the bytes compared.
size_t check_dsv41_step_means_x(TtSimApi &api, const Dsv41Step &step, uint32_t users, size_t stride,
                                const std::vector<uint8_t> &means) {
    constexpr uint32_t chunks = TT_DSV41_ENGRAM_ROW_CHUNKS;
    const Dsv41Shape shape = dsv41_shape(users);
    const std::vector<uint32_t> rows = dsv41_checked_rows(step.chips.size(), users, stride);
    std::atomic<size_t> checked = 0;
    host_parallel(step.chips.size(), [&](size_t chip) {
        const uint32_t block = step.places[chip] / TT_DSV41_BLOCK_CHIPS;
        std::vector<std::vector<uint8_t>> got(TT_DSV41_ENGRAM_MAX_GROUPS * TT_DSV41_MEANS_SECTIONS);
        dsv41_means_sections(users,
                             [&](uint32_t group, uint32_t section, uint32_t coord, uint32_t addr, uint32_t bytes) {
                                 std::vector<uint8_t> &g = got[group * TT_DSV41_MEANS_SECTIONS + section];
                                 g.resize(bytes);
                                 read_tile_bytes(api, chip, coord, addr, g.data(), bytes);
                             });
        for (uint32_t n = 0; n < TT_DSV41_DRAFT_STAGES * shape.block_rows * TT_DSV41_BLOCK_CHIPS; ++n) {
            const uint32_t place = n % TT_DSV41_BLOCK_CHIPS, row = n / TT_DSV41_BLOCK_CHIPS % shape.block_rows,
                           stage = n / TT_DSV41_BLOCK_CHIPS / shape.block_rows;
            const Dsv41RowHome home = dsv41_row_home(shape, row);
            const size_t home_chip = step.block_chips[block * TT_DSV41_BLOCK_CHIPS + home.place];
            if (home_chip % stride) {
                continue;
            }
            const size_t index = home_chip / stride * users + home.chip_row;
            const uint32_t group = dsv41_row_half(shape.block_rows, row),
                           r = row - dsv41_half_first(shape.block_rows, group),
                           blocks = dsv41_engram_group_rows(shape, group) / TT_MVMUL_TILE_DIM;
            const uint8_t *want = &means[(stage * rows.size() + index) * TT_DSV41_ROW_BYTES];
            for (uint32_t c = 0; c < TT_DSV41_SLICE_EXPONENTS; ++c) {
                const uint32_t part = c / TT_DSV41_MEANS_PLACE_CHUNKS,
                               chunk = dsv41_means_chunk(place) + c % TT_DSV41_MEANS_PLACE_CHUNKS;
                const std::vector<uint8_t> &g =
                    got[group * TT_DSV41_MEANS_SECTIONS + dsv41_means_section(stage, part, place)];
                const uint8_t *datums = &g[dsv41_shared_x_datums(chunks, blocks, chunk, r)],
                              *want_datums = want + TT_DSV41_DIM / 16u + place * TT_DSV41_SLICE + c * 16u;
                if (g[dsv41_shared_x_exponent(blocks, chunk, r)] != want[place * TT_DSV41_SLICE_EXPONENTS + c] ||
                    !std::equal(datums, datums + 16u, want_datums)) {
                    throw std::runtime_error("dsv41 step: the means' x sections, chip " + std::to_string(chip) +
                                             "'s copy of stage " + std::to_string(stage) + " place " +
                                             std::to_string(place) + " for user " + std::to_string(rows[index]) +
                                             " differs from the proxy in the 16 columns from " +
                                             std::to_string(c * 16u) + " (section " +
                                             std::to_string(dsv41_means_section(stage, part, place)) + " of group " +
                                             std::to_string(group) + ")");
                }
                checked += 17u;
            }
        }
    });
    return checked;
}

// A launch's gather by its stamps (TtDsv41MeansStamps and the summers' profiles), a line a stage: the servers' time
// from their rows in to their last piece sent, with their laying and putting, the forwarders' from their rows in to
// their rows at the server, and a chip's stage from its last summer's means out to its DRAM holding every section
// (the landed flags' owner's stamp), then how long before the chip's first summer's next means (the last stage: its
// sum of the end's pass) that was.
void dsv41_means_gather_report(TtSimApi &api, const Dsv41Step &step, uint32_t users, uint32_t passes) {
    const Dsv41Shape shape = dsv41_shape(users);
    std::array<std::vector<double>, TT_DSV41_DRAFT_STAGES> serve, lay, put, forward, gather, before;
    for (size_t chip = 0; chip < step.chips.size(); ++chip) {
        const double mhz = step.chips[chip].mhz;
        const Dsv41Summers summers = dsv41_summers(step.chips[chip].plan, users);
        std::vector<uint32_t> p(summers.count * 8u * TT_DSV41_SUM_PROFILE_PASSES);
        for (uint32_t i = 0; i < summers.count; ++i) {
            read_tile_bytes(api, chip, summers.coords[i], TT_DSV41_MOE_SUM_PROFILE_ADDR,
                            &p[i * 8u * TT_DSV41_SUM_PROFILE_PASSES], 32u * TT_DSV41_SUM_PROFILE_PASSES);
        }
        // The chip's summers' stamp `word` of pass `pass` from `from`: the last of them, or the first.
        const auto summer = [&](uint32_t pass, uint32_t word, uint32_t from, bool last) {
            int32_t best = 0;
            for (uint32_t i = 0; i < summers.count; ++i) {
                const int32_t at = int32_t(
                    p[(i * TT_DSV41_SUM_PROFILE_PASSES + pass % TT_DSV41_SUM_PROFILE_PASSES) * 8u + word] - from);
                best = i == 0u || (last ? at > best : at < best) ? at : best;
            }
            return best;
        };
        std::array<std::array<TtDsv41MeansStamps, TT_DSV41_DRAFT_STAGES>, TT_DSV41_CHIP_OWNERS> stamps;
        for (uint32_t o = 0; o < TT_DSV41_CHIP_OWNERS; ++o) {
            stamps[o] = dsv41_means_stamps(api, chip, step.chips[chip].owners[o]);
        }
        for (uint32_t stage = 0; stage < TT_DSV41_DRAFT_STAGES; ++stage) {
            for (uint32_t o = 0; o < TT_DSV41_CHIP_OWNERS; ++o) {
                const TtDsv41MeansStamps &at = stamps[o][stage];
                if (!dsv41_means_serves(shape, o)) {
                    forward[stage].push_back(double(at.forwarded - at.in) / mhz);
                    continue;
                }
                serve[stage].push_back(double(at.sent - at.in) / mhz);
                lay[stage].push_back(double(at.laid) / mhz);
                put[stage].push_back(double(at.put) / mhz);
            }
            const uint32_t landed = stamps[TT_DSV41_ENGRAM_LANDED][stage].landed,
                           pass = dsv41_means_pass(passes, stage);
            const int32_t next = stage + 1u < TT_DSV41_DRAFT_STAGES ? summer(pass + 1u, 6u, landed, false)
                                                                    : summer(passes - 1u, 0u, landed, false);
            gather[stage].push_back(-double(summer(pass, 6u, landed, true)) / mhz);
            before[stage].push_back(double(next) / mhz);
        }
    }
    const auto median = [](const std::vector<double> &v) { return v.empty() ? 0.0 : v[v.size() / 2u]; };
    const auto longest = [](const std::vector<double> &v) { return v.empty() ? 0.0 : v.back(); };
    for (uint32_t stage = 0; stage < TT_DSV41_DRAFT_STAGES; ++stage) {
        for (std::vector<double> *v :
             {&serve[stage], &lay[stage], &put[stage], &forward[stage], &gather[stage], &before[stage]}) {
            std::sort(v->begin(), v->end());
        }
        std::printf("dsv41 step: the means' gather, stage %u, median (longest) us: %zu servers' rows in to sent %.1f "
                    "(%.1f), laying %.1f (%.1f), putting %.1f (%.1f); %zu forwarders' rows in to the server %.1f "
                    "(%.1f); a chip's last means out to its DRAM whole %.1f (%.1f), that %.1f before its first "
                    "summer's next (least %.1f)\n",
                    stage, serve[stage].size(), median(serve[stage]), longest(serve[stage]), median(lay[stage]),
                    longest(lay[stage]), median(put[stage]), longest(put[stage]), forward[stage].size(),
                    median(forward[stage]), longest(forward[stage]), median(gather[stage]), longest(gather[stage]),
                    median(before[stage]), before[stage].front());
    }
}

// A ring row's window entry as the writer makes it (dsv41_draft_fw.cpp's ring_write_entries): a main row's kernel
// (dsv41_window_entry_of) over its kv at home (`kv`, BF16, its places' columns in turn: zero or FP32 normals), its
// stage's kv_norm weights `w` and the plain RoPE at `position`.
std::vector<uint8_t> dsv41_ring_entry_expected(const uint16_t *kv, const float *w, uint32_t position) {
    std::vector<float> v(TT_DSV41_HEAD_DIM);
    for (uint32_t i = 0; i < TT_DSV41_HEAD_DIM; ++i) {
        const uint32_t exponent = kv[i] >> 7 & 0xFFu;
        if (kv[i] != 0u && (exponent == 0u || exponent == 0xFFu)) {
            throw std::runtime_error("dsv41 ring entry: a kv value past FP32's normals");
        }
        v[i] = bf16_to_fp32(kv[i]);
    }
    const std::vector<float> rope = dsv41_merge_rope_rows(dsv41_merge_rope(dsv41_rope_plain, position));
    return dsv41_window_entry_of(v.data(), w, rope.data());
}

// Throws at the first byte of a ring window as the device left it (`got`) that differs from `want`, the window named
// by `what`: among the slots of its user's `rows` rows from `position` first (a row's entry), then the others' (bytes
// the writer must leave).
static void dsv41_check_ring_window(const std::string &what, const std::vector<uint8_t> &got,
                                    const std::vector<uint8_t> &want, uint32_t position, uint32_t rows) {
    constexpr uint32_t slots = TT_DSV41_WINDOW_SLOTS, chunks = TT_DSV41_ATTN_CHUNKS, chunk_bytes = 17u;
    static_assert(slots * chunks * chunk_bytes == TT_DSV41_WINDOW_BYTES, "a slot's chunks an exponent and 16 datums");
    for (uint32_t i = 0; i < TT_DSV41_WINDOW_BYTES; ++i) {
        const uint32_t j = i / (chunks * chunk_bytes), c = i / chunk_bytes % chunks, b = i % chunk_bytes;
        const uint32_t slot = (position + j) % slots;
        const uint32_t at = b ? dsv41_window_datums_at(c, slot) + b - 1u : dsv41_window_exp_at(c, slot);
        if (got[at] == want[at]) {
            continue;
        }
        const std::string whose = j < rows ? "row " + std::to_string(j) + "'s entry (slot " + std::to_string(slot) + ")"
                                           : "slot " + std::to_string(slot) + ", none of its rows',";
        throw std::runtime_error("dsv41 ring write: " + what + ", " + whose + " differs from the proxy at chunk " +
                                 std::to_string(c) + (b ? "'s datum " + std::to_string(b - 1u) : "'s exponent") + ": " +
                                 std::to_string(got[at]) + ", the proxy has " + std::to_string(want[at]));
    }
}

// The entry a window holds at slot `slot` (dsv41_window_put's inverse).
static std::vector<uint8_t> dsv41_window_entry_at(const std::vector<uint8_t> &window, uint32_t slot) {
    std::vector<uint8_t> entry(TT_DSV41_WINDOW_ENTRY_BYTES);
    for (uint32_t c = 0; c < TT_DSV41_ATTN_CHUNKS; ++c) {
        entry[c] = window[dsv41_window_exp_at(c, slot)];
        std::memcpy(&entry[TT_DSV41_ATTN_CHUNKS + c * 16u], &window[dsv41_window_datums_at(c, slot)], 16u);
    }
    return entry;
}

// By heads every chip of the block holds every block user's rings, each chip's written by its own writers: the copies
// on the chips that are not a ring's home against the bench's hold as its home's compare left it
// (check_dsv41_step_rings), whole, at the positions `verify` holds. A host thread a chip. Returns the copies compared,
// and prints them.
static size_t dsv41_check_ring_copies(TtSimApi &api, const Dsv41Step &step, uint32_t users,
                                      const Dsv41RingsVerify &verify) {
    constexpr uint32_t stages = TT_DSV41_DRAFT_STAGES;
    if (!dsv41_bench_heads()) {
        return 0u;
    }
    const std::vector<std::vector<uint8_t>> &held = dsv41_bench_rings_held();
    std::atomic<size_t> copies = 0;
    host_parallel(step.chips.size(), [&](size_t chip) {
        std::vector<uint8_t> got(TT_DSV41_WINDOW_BYTES);
        for (uint32_t n = 0; n < dsv41_shape(users).attend_rows / dsv41_user_rows * stages; ++n) {
            const uint32_t stage = n % stages;
            const Dsv41Attended home = dsv41_attended_row(chip, users, n / stages * dsv41_user_rows);
            const uint32_t user = home.row / dsv41_user_rows;
            // A run's users share its first's ring.
            if (home.chip == chip || dsv41_window_user(home.chip, user) != user) {
                continue;
            }
            const TtDsv41RowEntry e = dsv41_row_entry(home.chip, home.row, 0u);
            read_tile_bytes(api, chip, e.window_coord, dsv41_ring_window(e.window_addr, e.layers, stage), got.data(),
                            got.size());
            dsv41_check_ring_window(
                "chip " + std::to_string(home.chip) + "'s user " + std::to_string(user) + "'s ring of stage " +
                    std::to_string(stage) + " in chip " + std::to_string(chip) + "'s copy",
                got, held[dsv41_draft_ring(home.chip, user, stage)],
                verify.positions[home.chip * TT_DSV41_MAX_CHIP_USERS + user], dsv41_run_rows(home.chip, user));
            copies += 1u;
        }
    });
    std::printf("dsv41 step: by heads those rings match in the block's other chips' copies too, each written by its "
                "own chip's writers (%zu copies whole)\n",
                copies.load());
    return copies;
}

// The chips' writers of one owner of the two, by their stamps (TtDsv41RingWriteStamps), us: from the owner's TRISC1
// coming to the writer until its users' rows were at home, its begin to its end, of that its reads, its entries, their
// lay and its writes, and how long before the owner's BRISC came to wait for its TRISC1 at the step's end it was done.
struct Dsv41RingWriterTimes {
    std::vector<double> wait, write, read, make, lay, put, ahead;
};

// Owner `owner`'s writers' line, each of `users` users: medians (longest; the least it was done ahead). No line for an
// owner without users.
static void dsv41_ring_writers_line(Dsv41RingWriterTimes times, uint32_t owner, uint32_t users) {
    if (users == 0u) {
        return;
    }
    for (std::vector<double> *v :
         {&times.wait, &times.write, &times.read, &times.make, &times.lay, &times.put, &times.ahead}) {
        std::sort(v->begin(), v->end());
    }
    const auto median = [](const std::vector<double> &v) { return dsv41_median(v, "the ring rows' writers' times"); };
    std::printf("dsv41 step: the ring rows' writer on owner %u (%s), %zu owners of %u users, median (longest) us: "
                "from its TRISC1 coming to it to its rows at home %.1f (%.1f), then writing %.1f (%.1f): reading "
                "%.1f (%.1f), making %.1f (%.1f), laying %.1f (%.1f), writing %.1f (%.1f); done %.1f us before its "
                "BRISC came to wait for its TRISC1 at the step's end (least %.1f)\n",
                owner, owner == TT_DSV41_ENGRAM_LANDED ? "the home flags in place" : "the home flags pulled",
                times.write.size(), users, median(times.wait), times.wait.back(), median(times.write),
                times.write.back(), median(times.read), times.read.back(), median(times.make), times.make.back(),
                median(times.lay), times.lay.back(), median(times.put), times.put.back(), median(times.ahead),
                times.ahead.front());
}

// Every user's ring windows as a verify's writers left them, whole, against the bench's hold of them
// (dsv41_bench_rings_held: as its load or its verifies before left them) with this verify's rows' entries in their
// slots, row j's at its user's position (`verify`) + j; the hold is left so, for the verify or the draft step after.
// A checked chip's user's entries are the proxy's (dsv41_ring_entry_expected over `park`, as
// check_dsv41_step_rings_park's, the stage's kv_norm row of the bench's ring weights and the plain RoPE): its windows
// are compared byte for byte. The proxy has no kv of the other chips' rows: there every byte off the rows' slots must
// be the hold's and the rows' slots are taken as read. At a user's first verify of the bench each row's slot must
// hold an entry other than the hold's bytes; a later verify writes a row it ran before, the same token at the same
// position (a user that committed nothing), as it was, and those are counted. Before them every owner's writer must be
// done. Returns the bytes compared; prints the writers' times and how long before its BRISC came to wait for its
// TRISC1 at the step's end each was done.
size_t check_dsv41_step_rings(TtSimApi &api, const Dsv41Step &step, uint32_t users, size_t stride,
                              const std::vector<uint16_t> &park, const Dsv41RingsVerify &verify) {
    constexpr uint32_t stages = TT_DSV41_DRAFT_STAGES, slots = TT_DSV41_WINDOW_SLOTS;
    const Dsv41Shape shape = dsv41_shape(users);
    const uint32_t user_rows = shape.user_rows;
    const size_t rows = dsv41_checked_rows(step.chips.size(), users, stride).size();
    std::vector<std::vector<uint8_t>> &held = dsv41_bench_rings_held();
    std::vector<uint8_t> &written = dsv41_bench_rings_hold.written;
    if (held.size() != step.chips.size() * TT_DSV41_MAX_CHIP_USERS * stages) {
        throw std::runtime_error("dsv41 step: the bench holds " + std::to_string(held.size()) +
                                 " rings: a verify's writers' windows are compared with its hold of every user's");
    }
    written.resize(step.chips.size() * TT_DSV41_MAX_CHIP_USERS);
    std::array<Dsv41RingWriterTimes, TT_DSV41_CHIP_OWNERS> times;
    for (size_t i = 0; i < step.chips.size() * TT_DSV41_CHIP_OWNERS; ++i) {
        const size_t chip = i / TT_DSV41_CHIP_OWNERS, o = i % TT_DSV41_CHIP_OWNERS;
        const uint32_t coord = step.chips[chip].owners[o];
        const TtDsv41RingWriteStamps w = dsv41_ring_write_stamps(api, chip, coord);
        if (w.at != TT_DSV41_RING_WRITE_AT_DONE) {
            throw std::runtime_error("dsv41 step: the ring rows' writer on " + worker_name(chip, coord) +
                                     " stopped at " + std::to_string(w.at & 0xFFu) + " (user " +
                                     std::to_string(w.at >> 16) + ", stage " + std::to_string(w.at >> 8 & 0xFFu) + ")");
        }
        // A chip that holds no ring has no writer at work.
        if (chip >= dsv41_ring_chips(step.chips.size())) {
            continue;
        }
        const double mhz = step.chips[chip].mhz;
        times[o].wait.push_back(double(w.waited) / mhz);
        times[o].write.push_back(double(w.done - w.begun) / mhz);
        times[o].read.push_back(double(w.read) / mhz);
        times[o].make.push_back(double(w.made) / mhz);
        times[o].lay.push_back(double(w.laid) / mhz);
        times[o].put.push_back(double(w.written) / mhz);
        times[o].ahead.push_back(double(int32_t(dsv41_ring_rows_stamps(api, chip, coord).join - w.done)) / mhz);
    }
    const Dsv41DraftRingWeights &weights = dsv41_ring_weights();
    std::atomic<size_t> proxied = 0, others = 0, again = 0, entries = 0;
    host_parallel(dsv41_home_chips(step.chips.size()), [&](size_t chip) {
        const bool checked = chip % stride == 0u;
        std::vector<uint8_t> got(TT_DSV41_WINDOW_BYTES);
        for (uint32_t n = 0; n < users / user_rows * stages; ++n) {
            const uint32_t user = n / stages, stage = n % stages;
            const size_t at = chip * TT_DSV41_MAX_CHIP_USERS + user;
            const uint32_t position = verify.positions[at];
            const TtDsv41RowEntry e = dsv41_row_entry(chip, user * user_rows, 0u);
            // A run's users share a ring (a pair's): its hold is the run's first user's, and it is compared once the
            // run's last user's rows are in it.
            const uint32_t stream = dsv41_window_user(chip, user);
            const bool last = !dsv41_verify_run_user(chip, user) || user + 1u == dsv41_run_users;
            const std::string what = "chip " + std::to_string(chip) + "'s user " + std::to_string(stream) +
                                     "'s ring of stage " + std::to_string(stage);
            std::vector<uint8_t> &want = held[dsv41_draft_ring(chip, stream, stage)];
            read_tile_bytes(api, chip, e.window_coord, dsv41_ring_window(e.window_addr, e.layers, stage), got.data(),
                            got.size());
            for (uint32_t j = 0; j < user_rows; ++j) {
                const uint32_t slot = (position + j) % slots;
                const std::vector<uint8_t> wrote = dsv41_window_entry_at(got, slot);
                const bool same = wrote == dsv41_window_entry_at(want, slot);
                if (same && !written[at]) {
                    throw std::runtime_error("dsv41 ring write: " + what + ", row " + std::to_string(j) + "'s slot " +
                                             std::to_string(slot) + " holds the bytes the bench held: not written");
                }
                again += same ? 1u : 0u;
                entries += 1u;
                const size_t row = chip / stride * users + user * user_rows + j;
                dsv41_window_put(want, slot,
                                 checked ? dsv41_ring_entry_expected(&park[(stage * rows + row) * TT_DSV41_HEAD_DIM],
                                                                     weights.kv_norm[stage].data(), position + j)
                                         : wrote);
            }
            if (!last) {
                continue;
            }
            dsv41_check_ring_window(what, got, want, verify.positions[chip * TT_DSV41_MAX_CHIP_USERS + stream],
                                    checked ? (user - stream + 1u) * user_rows : 0u);
            for (uint32_t follower = stream + 1u; follower <= user; ++follower) {
                held[dsv41_draft_ring(chip, follower, stage)] = want;
            }
            (checked ? proxied : others) += 1u;
        }
    });
    std::fill(written.begin(), written.end(), uint8_t(1u));
    std::printf("dsv41 step: the ring rows' writers' windows match: %zu rings of the checked chips' users whole "
                "against the proxy (a user's %u rows' entries in their slots at its position, a pair's two users' in "
                "its one ring, every other "
                "byte as the bench held it) and %zu rings of the other chips' users written in their rows' slots and "
                "as held elsewhere (%zu bytes); %zu of the %zu rows' entries are the ones their slots held (a row a "
                "verify before ran, the same token at the same position, is written again as it was)\n",
                proxied.load(), user_rows, others.load(), (proxied + others) * size_t(TT_DSV41_WINDOW_BYTES),
                again.load(), entries.load());
    const size_t copies = dsv41_check_ring_copies(api, step, users, verify);
    for (uint32_t o = 0; o < TT_DSV41_CHIP_OWNERS; ++o) {
        dsv41_ring_writers_line(times[o], o,
                                dsv41_bench_heads()
                                    ? dsv41_ring_write_heads_users(shape, o).count
                                    : dsv41_ring_write_stream_users(dsv41_bench_pairs(), shape, o).count);
    }
    return (proxied + others + copies) * size_t(TT_DSV41_WINDOW_BYTES);
}

// The ring rows' writer as a leaf (TtDsv41RingWriteJob) on a tile of chip
// `chip` as an owner: TT_DSV41_RING_WRITE_USERS users in both groups' home slots, their rows' slots inside a window
// tile, across two tiles, across the ring's end and at AgentX's median context. Random home rows (BF16 over 7
// octaves, some zeros), the stages' synthetic kv_norm rows, the plain RoPE rows of the users' positions and random
// windows: each user's layers' and then its rings', two users' in turn on a channel. Every window against the proxy:
// a ring's with its rows' entries (dsv41_ring_entry_expected) in their slots, every other byte as written. Prints the
// writer's time.
void dsv41_ring_write_bench(TtSimApi &api, size_t chip) {
    constexpr uint32_t users = TT_DSV41_RING_WRITE_USERS, rows = TT_DSV41_STEP_USER_ROWS,
                       stages = TT_DSV41_DRAFT_STAGES;
    constexpr uint32_t layers = 2u, windows = dsv41_user_windows(layers), slots = TT_DSV41_WINDOW_SLOTS;
    constexpr uint32_t row_bytes = TT_DSV41_ENGRAM_PARK_ROW_BYTES, columns = row_bytes / 2u;
    constexpr uint32_t home_slots = TT_DSV41_ENGRAM_MAX_GROUPS * stages, wave_rows = TT_DSV41_WAVE_ROWS;
    // A user's group, its first row in the group's slots and that row's position.
    constexpr uint32_t placed[users][3] = {
        {0u, 0u, 5u * slots + 37u}, {0u, 12u, 3u * slots + 14u}, {1u, 4u, 700u * slots - 2u}, {1u, 8u, 95000u}};
    static_assert(users == 4u && TT_DSV41_BLOCK_CHIPS * columns == TT_DSV41_HEAD_DIM);
    if (dsv41_user_rows != rows) {
        throw std::runtime_error("ring write bench: the writer's areas are laid for " + std::to_string(rows) +
                                 " rows a user");
    }
    dsv41_require_unloaded(api, chip, "the ring write bench");
    const uint32_t coord = chip_workers(api, chip).front().coord;
    const double mhz = tile_clock_mhz(api, chip, coord);
    std::mt19937 random(6900u);
    Ep32Normal normal(random, 1.0f / 16.0f);
    // [group][stage][row][place][64]
    std::vector<uint16_t> home(home_slots * wave_rows * TT_DSV41_HEAD_DIM);
    for (size_t i = 0; i < home.size(); ++i) {
        home[i] = i % 97u ? fp32_to_bf16(std::ldexp(normal(), int(i / TT_DSV41_HEAD_DIM % 7u) - 3)) : uint16_t(0u);
    }
    for (uint32_t n = 0; n < home.size() / columns; ++n) {
        const uint32_t place = n % TT_DSV41_BLOCK_CHIPS, row = n / TT_DSV41_BLOCK_CHIPS % wave_rows,
                       slot = n / TT_DSV41_BLOCK_CHIPS / wave_rows;
        write_tile_bytes(api, chip, dram_endpoint(place, 0u).coord,
                         dsv41_rings_home_dram(slot / stages, slot % stages) + row * row_bytes, &home[n * columns],
                         row_bytes);
    }
    std::vector<std::vector<float>> norms;
    for (uint32_t n = 0; n < stages * bh_dram_channels; ++n) {
        const uint32_t stage = n / bh_dram_channels;
        if (n % bh_dram_channels == 0u) {
            norms.push_back(dsv41_draft_kv_norm(stage));
        }
        write_tile_bytes(api, chip, dram_endpoint(n % bh_dram_channels, 0u).coord,
                         uint32_t(dsv41_dram_draft_kv_norm_addr(stage)), norms[stage].data(),
                         TT_DSV41_KV_NORM_LAYER_BYTES);
    }
    TtDsv41RingWriteJob job{};
    job.nonce = ep32_nonce();
    job.kind = TT_EP32_KIND_DSV41_RING_WRITE;
    job.users = users;
    job.user_rows = rows;
    for (uint32_t t = 0; t < TT_DSV41_SHARED_TILES; ++t) {
        job.plain.coord[t] = dram_endpoint(t, 0u).coord;
        job.plain.addr[t] = uint32_t(dsv41_dram_plain_rope().addr);
    }
    std::vector<std::vector<uint8_t>> want;
    for (uint32_t n = 0; n < users * windows; ++n) {
        TtDsv41RingUser &u = job.user[n / windows];
        if (n % windows == 0u) {
            u = {placed[n / windows][0],
                 placed[n / windows][1],
                 placed[n / windows][2],
                 dram_endpoint(n / windows / 2u, 0u).coord,
                 dsv41_window_dram_addr + n / windows % 2u * windows * TT_DSV41_WINDOW_BYTES,
                 layers};
            dsv41_write_rope_rows(api, chip, job.plain, dsv41_rope_plain, u.position);
        }
        want.push_back(dsv41_random_attn_bytes(random, TT_DSV41_WINDOW_TILES));
        write_tile_bytes(api, chip, u.window_coord, u.window_addr + n % windows * TT_DSV41_WINDOW_BYTES,
                         want.back().data(), want.back().size());
    }
    for (uint32_t n = 0; n < users * stages * rows; ++n) {
        const uint32_t k = n / (stages * rows), stage = n / rows % stages, j = n % rows;
        const TtDsv41RingUser &u = job.user[k];
        const uint16_t *kv = &home[((u.group * stages + stage) * wave_rows + u.row + j) * TT_DSV41_HEAD_DIM];
        dsv41_window_put(want[k * windows + layers + stage], (u.position + j) % slots,
                         dsv41_ring_entry_expected(kv, norms[stage].data(), u.position + j));
    }
    hold_ep32_worker(api, chip, coord);
    TtDsv41RingWriteStamps stamps{};
    write_tile_bytes(api, chip, coord, TT_DSV41_OWNER_RING_WRITE_STAMPS_ADDR, &stamps, sizeof(stamps));
    (void)run_ep32_job(api, chip, coord, mhz, job, "ring write bench");
    read_tile_bytes(api, chip, coord, TT_DSV41_OWNER_RING_WRITE_STAMPS_ADDR, &stamps, sizeof(stamps));
    if (stamps.at != TT_DSV41_RING_WRITE_AT_DONE) {
        throw std::runtime_error("ring write bench: the writer stopped at " + std::to_string(stamps.at));
    }
    const double entries = users * stages * rows, all = double(stamps.done - stamps.begun);
    std::printf("ring rows' writer, %u users of %u rows, %u stages: %.0f cycles a user (%.1f us), %.0f a row of a "
                "stage (%.2f us): its reads %.0f, its entry %.0f, the lay %.0f, its writes %.0f\n",
                users, rows, stages, all / users, all / users / mhz, all / entries, all / entries / mhz,
                stamps.read / entries, stamps.made / entries, stamps.laid / entries, stamps.written / entries);
    std::vector<uint8_t> got(TT_DSV41_WINDOW_BYTES);
    for (uint32_t n = 0; n < users * windows; ++n) {
        const TtDsv41RingUser &u = job.user[n / windows];
        const uint32_t w = n % windows;
        read_tile_bytes(api, chip, u.window_coord, u.window_addr + w * TT_DSV41_WINDOW_BYTES, got.data(), got.size());
        dsv41_check_ring_window("user " + std::to_string(n / windows) + "'s " +
                                    (w < layers ? "layer " + std::to_string(w) + "'s window"
                                                : "ring of stage " + std::to_string(w - layers)),
                                got, want[n], u.position, w < layers ? 0u : rows);
    }
    std::printf("ring rows' writer bit-exact: %u users' %u rings with their %u rows' entries in their slots, every "
                "other byte of them and of the users' %u layers' windows as written\n",
                users, stages, rows, layers);
}

// The draft pass: a draft launch's passes on the stages' slots, over the rings
// a rings bench's launch left.

// A draft launch's slot of pass 0, the last stage's: it holds the first stage's attention (dsv41_dram_slot_attention).
constexpr uint32_t dsv41_draft_first_slot = dsv41_dram_slots - 1u;
static_assert(dsv41_pass_slot(dsv41_draft_first_slot, 1u, 1u) == dsv41_dram_layers);

// Every user's ring windows as its home chip's DRAM holds them, at dsv41_draft_ring: none of a chip that homes no
// rows.
static std::vector<std::vector<uint8_t>> dsv41_read_rings(TtSimApi &api, const Dsv41Step &step, uint32_t users) {
    constexpr uint32_t stages = TT_DSV41_DRAFT_STAGES;
    std::vector<std::vector<uint8_t>> rings(step.chips.size() * TT_DSV41_MAX_CHIP_USERS * stages);
    host_parallel(dsv41_home_chips(step.chips.size()), [&](size_t chip) {
        for (uint32_t n = 0; n < users / dsv41_user_rows * stages; ++n) {
            const uint32_t user = n / stages, stage = n % stages;
            const TtDsv41RowEntry e = dsv41_row_entry(chip, user * dsv41_user_rows, 0u);
            std::vector<uint8_t> &ring = rings[dsv41_draft_ring(chip, user, stage)];
            ring.resize(TT_DSV41_WINDOW_BYTES);
            read_tile_bytes(api, chip, e.window_coord, dsv41_ring_window(e.window_addr, e.layers, stage), ring.data(),
                            ring.size());
        }
    });
    return rings;
}

void dsv41_hold_rings(TtSimApi &api, const Dsv41Step &step, uint32_t users) {
    dsv41_bench_rings_hold.rings = dsv41_read_rings(api, step, users);
}

void dsv41_hold_laid_rings(size_t chips, uint32_t users, const std::vector<bool> &fresh) {
    constexpr uint32_t stages = TT_DSV41_DRAFT_STAGES;
    std::vector<std::vector<uint8_t>> &held = dsv41_bench_rings_held();
    if (held.size() != chips * TT_DSV41_MAX_CHIP_USERS * stages) {
        throw std::runtime_error("dsv41 step: the bench holds " + std::to_string(held.size()) +
                                 " rings: a user's rings are laid again in its hold of every user's");
    }
    dsv41_bench_rings_hold.written.resize(chips * TT_DSV41_MAX_CHIP_USERS);
    // A chip's users on a thread of its own: a relay holds tens of users' rings.
    host_parallel(chips, [&](size_t chip) {
        for (uint32_t at = 0; at < users / dsv41_user_rows * stages; ++at) {
            const uint32_t user = at / stages, stage = at % stages;
            if (!fresh[dsv41_fresh_at(chip, user)]) {
                continue;
            }
            held[dsv41_draft_ring(chip, user, stage)] = dsv41_ring_window_bytes(chip, user, stage);
            dsv41_bench_rings_hold.written[dsv41_fresh_at(chip, user)] = 0u;
        }
    });
}

void dsv41_lay_held_rings(TtSimApi &api, const Dsv41Step &step, uint32_t users) {
    const std::vector<std::vector<uint8_t>> &held = dsv41_bench_rings_held();
    // The chips that hold rings a verify writes (dsv41_ring_chips), each those of the users whose rows it attends: no
    // verify writes a ring on another.
    host_parallel(dsv41_ring_chips(step.chips.size()), [&](size_t chip) {
        for (uint32_t n = 0; n < dsv41_shape(users).attend_rows / dsv41_user_rows * TT_DSV41_DRAFT_STAGES; ++n) {
            const uint32_t stage = n % TT_DSV41_DRAFT_STAGES;
            const Dsv41Attended home = dsv41_attended_row(chip, users, n / TT_DSV41_DRAFT_STAGES * dsv41_user_rows);
            const TtDsv41RowEntry e = dsv41_row_entry(home.chip, home.row, 0u);
            const std::vector<uint8_t> &ring = held.at(dsv41_draft_ring(home.chip, home.row / dsv41_user_rows, stage));
            write_tile_bytes(api, chip, e.window_coord, dsv41_ring_window(e.window_addr, e.layers, stage), ring.data(),
                             ring.size());
        }
    });
}

// Throws at the first ring a draft launch left other than `before` holds it: a block's rows are written to no ring.
// Returns the bytes compared.
static size_t dsv41_check_rings_stand(TtSimApi &api, const Dsv41Step &step, uint32_t users,
                                      const std::vector<std::vector<uint8_t>> &before) {
    const std::vector<std::vector<uint8_t>> after = dsv41_read_rings(api, step, users);
    size_t bytes = 0;
    for (size_t at = 0; at < before.size(); ++at) {
        const auto [a, b] = std::mismatch(after[at].begin(), after[at].end(), before[at].begin());
        if (a != after[at].end()) {
            const size_t user = at / TT_DSV41_DRAFT_STAGES;
            throw std::runtime_error(
                "dsv41 draft: chip " + std::to_string(user / TT_DSV41_MAX_CHIP_USERS) + "'s user " +
                std::to_string(user % TT_DSV41_MAX_CHIP_USERS) + "'s ring of stage " +
                std::to_string(at % TT_DSV41_DRAFT_STAGES) + " is not as the draft launch found it: byte " +
                std::to_string(a - after[at].begin()) + " is " + std::to_string(*a) + ", was " + std::to_string(*b));
        }
        bytes += before[at].size();
    }
    return bytes;
}

// Stage `stage`'s synthetic router (dsv41_stage_router): its gate and biases drawn as experts' past the
// backbone's and the stages' before.
static Dsv41RouterSet dsv41_synthetic_stage_router(uint32_t stage) {
    const uint32_t first = TT_DSV41_EXPERTS + stage * TT_DSV41_DRAFT_EXPERTS;
    std::vector<uint16_t> gate(size_t(TT_DSV41_DRAFT_EXPERTS) * TT_DSV41_DIM);
    std::vector<float> bias(TT_DSV41_DRAFT_EXPERTS);
    for (size_t i = 0; i < gate.size(); ++i) {
        gate[i] = dsv41_synthetic_gate(first + uint32_t(i / TT_DSV41_DIM), uint32_t(i % TT_DSV41_DIM));
    }
    for (uint32_t e = 0; e < TT_DSV41_DRAFT_EXPERTS; ++e) {
        bias[e] = dsv41_synthetic_router_bias(first + e);
    }
    return dsv41_stage_router(gate.data(), bias.data());
}

// The stage whose experts and router a draft launch's pass `pass` runs its rows through: the passes after the start's
// in turn, the start's slot the last stage's (dsv41_draft_first_slot).
static uint32_t dsv41_draft_pass_stage(uint32_t pass) {
    return (pass + TT_DSV41_DRAFT_STAGES - 1u) % TT_DSV41_DRAFT_STAGES;
}

// A draft launch's sources by its passes, from the bench's synthetic `weights`: pass l's attention and the shared
// expert after it stage l's sections, drawn as a layer's past the backbone's; its tables' row stage l's, whose kv_norm
// the rings' writer took (dsv41_draft_kv_norm), the end's pass on the first pass's slot and so its row; its experts
// and router its stage's own (dsv41_draft_pass_stage): a chip's TT_DSV41_DRAFT_CHIP_EXPERTS experts' synthetic
// strips, the same on every chip and drawn as a layer's past the backbone's, in their slots' teams
// (dsv41_draft_expert_slot), and dsv41_synthetic_stage_router; its end's norm the drafter's own synthetic weight, a
// draw apart from the final norm's.
static Dsv41Sources dsv41_draft_sources(const Dsv41Sources &weights) {
    constexpr uint32_t stages = TT_DSV41_DRAFT_STAGES;
    Dsv41Sources draft = weights;
    const auto strips = std::make_shared<std::vector<Dsv41Strips>>();
    const auto routers = std::make_shared<std::vector<Dsv41RouterSet>>();
    for (uint32_t stage = 0; stage < stages; ++stage) {
        strips->push_back(dsv41_strips(dsv41_synthetic_strips(dsv41_dram_layers + stage), TT_DSV41_DRAFT_CHIP_EXPERTS));
        routers->push_back(dsv41_synthetic_stage_router(stage));
    }
    draft.strips = [strips](uint32_t layer, uint32_t slot) {
        const uint32_t team = slot % TT_DSV41_CHIP_EXPERTS;
        if (layer == 0u || layer > stages || team >= TT_DSV41_DRAFT_CHIP_EXPERTS) {
            throw std::runtime_error("dsv41 draft: pass " + std::to_string(layer) + "'s slot " + std::to_string(slot) +
                                     " holds no stage's expert");
        }
        return dsv41_chip_expert(strips->at(dsv41_draft_pass_stage(layer)), team);
    };
    draft.router = [routers](uint32_t layer) { return routers->at(dsv41_draft_pass_stage(layer)); };
    draft.sections = [](uint32_t layer) { return dsv41_synthetic_sections(dsv41_dram_layers + layer - 1u); };
    draft.tables.clear();
    for (uint32_t pass = 0; pass <= stages; ++pass) {
        const uint32_t stage = pass % stages, layer = dsv41_dram_layers + stage;
        draft.tables.push_back(
            {dsv41_sinks(layer),
             dsv41_draft_kv_norm(stage),
             dsv41_synthetic_q_norm(layer + 1u),
             {dsv41_synthetic_norms(TT_DSV41_SITE_FFN), dsv41_synthetic_norms(TT_DSV41_SITE_ATTENTION)}});
    }
    draft.compress.clear();
    draft.final_norm = dsv41_synthetic_norms(dsv41_draft_final_norm_site);
    return draft;
}

// The draft launches' rows: each user's anchor's embedding row and the noise token's for its other rows, the tokens
// into dsv41_bench_tokens, which names them in the embedding's rows; a user's line holds its anchor alone
// (dsv41_bench_user_line), and the device takes the noise token itself. Host-laid at this leaf's boundary: on the
// device a user's anchor is its accept's, and the noise token's row the load's.
static std::vector<uint16_t> dsv41_draft_rows(size_t rows) {
    std::mt19937 random(2029u + uint32_t(rows));
    Ep32Normal normal(random, 1.0f / 16.0f);
    std::vector<uint16_t> x(rows * TT_DSV41_DIM), noise(TT_DSV41_DIM);
    dsv41_random_rows(normal, x);
    dsv41_random_rows(normal, noise);
    std::vector<uint32_t> tokens(rows, TT_DSV41_DRAFT_NOISE_TOKEN);
    for (size_t g = 0; g < rows; ++g) {
        // A chip's rows are whole streams: a pair's second user's first row is a noise row too.
        if (dsv41_stream_row(dsv41_bench_pairs(), dsv41_user_rows, uint32_t(g)) != 0u) {
            std::copy(noise.begin(), noise.end(), x.begin() + ptrdiff_t(g * TT_DSV41_DIM));
            continue;
        }
        tokens[g] = dsv41_bench_token(uint32_t(g));
        if (tokens[g] == TT_DSV41_DRAFT_NOISE_TOKEN) {
            throw std::runtime_error("dsv41 draft: row " + std::to_string(g) + "'s anchor is the noise token");
        }
    }
    dsv41_bench_tokens = tokens;
    return x;
}

// The stages' experts, dense sections and tables where a draft launch reads them on chip `chip`: the chip's experts'
// strips of each stage in their lanes (dsv41_dram_draft_expert_addr), stage s's sections in the members' ranges at
// the slot of the pass that runs its attention, the tables' rows and the routers at their passes' slots, the sites'
// one set at the launch's slot, the end's norm's weight in the drafter's row (dsv41_dram_draft_final_norm).
static void dsv41_write_draft_layers(TtSimApi &api, const Dsv41Step &step, size_t chip, uint32_t users,
                                     const Dsv41Sources &draft) {
    constexpr uint32_t stages = TT_DSV41_DRAFT_STAGES, held = TT_DSV41_DRAFT_CHIP_EXPERTS;
    const Dsv41MoePlan &plan = step.chips[chip].plan;
    const std::vector<Dsv41SharedRole> roles = dsv41_shared_roles(plan, users);
    const std::vector<Dsv41MemberRange> ranges = dsv41_chip_ranges(chip, plan, roles);
    const std::vector<Dsv41Share> shares = dsv41_team_shares(plan.team);
    const uint32_t place = step.places[chip] % TT_DSV41_BLOCK_CHIPS;
    for (uint32_t at = 0; at < stages * held; ++at) {
        const uint32_t stage = at / held, e = at % held;
        dsv41_write_expert_lanes(api, chip, shares, e, dsv41_dram_draft_expert_addr(e, stage),
                                 draft.strips(stage + 1u, dsv41_draft_expert_slot(uint32_t(chip) * held + e)));
    }
    for (size_t at = 0; at < plan.members.size() * stages; ++at) {
        const size_t i = at / stages;
        const uint32_t pass = uint32_t(at % stages);
        dsv41_write_member_layer(api, chip, plan.members[i], ranges[i], dsv41_pass_slot(dsv41_bench_slot, pass, 1u),
                                 dsv41_member_shared(draft.sections(pass + 1u), roles, uint32_t(i), place));
    }
    std::vector<Dsv41RouterSet> routers;
    for (uint32_t pass = 0; pass <= stages; ++pass) {
        routers.push_back(draft.router(pass));
    }
    dsv41_write_step_tables(api, chip, place, draft, routers);
    dsv41_write_end_norm(api, chip, place, dsv41_dram_draft_final_norm(), draft.final_norm);
}

// Each summer's times of a draft launch of `passes` passes by its profile (dsv41_sum_stamps), us, each sorted: [0]
// from its start's rows' lines asked to its end's x out, then its passes' own: the start to its rows out after the
// first stage's attention, each pass between from the rows out before it to its own, and the end from the last rows
// out to its x out.
static std::vector<std::vector<double>> dsv41_draft_times(TtSimApi &api, const Dsv41Step &step, uint32_t users,
                                                          uint32_t passes) {
    static_assert(TT_DSV41_DRAFT_STAGES + 1u <= TT_DSV41_SUM_PROFILE_PASSES);
    std::vector<std::vector<double>> times(1u + passes);
    for (size_t chip = 0; chip < step.chips.size(); ++chip) {
        const Dsv41Summers summers = dsv41_summers(step.chips[chip].plan, users);
        for (uint32_t i = 0; i < summers.count; ++i) {
            std::vector<uint32_t> p(8u * TT_DSV41_SUM_PROFILE_PASSES);
            read_tile_bytes(api, chip, summers.coords[i], TT_DSV41_MOE_SUM_PROFILE_ADDR, p.data(), p.size() * 4u);
            const auto us = [&](uint32_t from, uint32_t to) { return double(p[to] - p[from]) / step.chips[chip].mhz; };
            const uint32_t end = 8u * (passes - 1u);
            times[0].push_back(us(0u, end + 2u));
            times[1].push_back(us(0u, 5u));
            for (uint32_t pass = 1; pass + 1u < passes; ++pass) {
                times[1u + pass].push_back(us(8u * pass - 3u, 8u * pass + 5u));
            }
            times[passes].push_back(us(end - 3u, end + 2u));
        }
    }
    for (std::vector<double> &v : times) {
        std::sort(v.begin(), v.end());
    }
    return times;
}

// A draft launch's picks through the owners' table (Dsv41Picks, in slots: dsv41_draft_expert_slot), dealt as the
// chips' dealers deal them: pass l's rows to stage l - 1's experts `expert`(stage, global row, rank), a row's first
// TT_DSV41_DRAFT_TOP_K ranks; the start's pass and the ranks past them none (TT_DSV41_NO_SLOT).
template<typename Expert> static Dsv41Picks dsv41_draft_picks(uint32_t rows, Expert expert) {
    constexpr uint32_t stages = TT_DSV41_DRAFT_STAGES, top = TT_DSV41_DRAFT_TOP_K;
    Dsv41Picks picks;
    picks.layers = stages + 1u;
    picks.rows = rows;
    picks.slots = TT_DSV41_MOE_SLOTS;
    picks.expert.assign(size_t(picks.layers) * rows * TT_DSV41_TOP_K, uint16_t(TT_DSV41_NO_SLOT));
    for (size_t i = 0; i < size_t(stages) * rows * top; ++i) {
        const uint32_t stage = uint32_t(i / (size_t(rows) * top)), g = uint32_t(i / top % rows), k = uint32_t(i % top);
        picks.expert[(size_t(stage + 1u) * rows + g) * TT_DSV41_TOP_K + k] =
            uint16_t(dsv41_draft_expert_slot(expert(stage, g, k)));
    }
    dsv41_deal_picks(picks);
    return picks;
}

// The balanced picks of a stage: the synthetic rule (dsv41_synthetic_expert's) over its experts and ranks, every
// expert the same rows when the rows are a multiple of the experts.
static Dsv41Picks dsv41_draft_balanced_picks(uint32_t rows) {
    return dsv41_draft_picks(rows, [](uint32_t stage, uint32_t g, uint32_t k) {
        return (65u * (TT_DSV41_DRAFT_TOP_K * g + k) + 7u * stage) % TT_DSV41_DRAFT_EXPERTS;
    });
}

// Skewed picks bent to the release's stage 2 as measured on the CPU: an expert's
// load is its share of the rows over the uniform one, the hottest 16, the seven after it 8.8 (the hottest 8 average
// 9.7), 62 experts never picked and the 58 others the rest evenly; a row's experts are drawn by load, each once. A
// stage's hot 8 lie on 8 chips, which move by the stage: which of the release's share a chip is not known here.
static Dsv41Picks dsv41_draft_skewed_picks(uint32_t rows) {
    constexpr uint32_t stages = TT_DSV41_DRAFT_STAGES, experts = TT_DSV41_DRAFT_EXPERTS, top = TT_DSV41_DRAFT_TOP_K;
    constexpr uint32_t hot = 8u, live = 66u, chips = experts / TT_DSV41_DRAFT_CHIP_EXPERTS;
    constexpr double hottest = 16.0, hot_load = 8.8;
    constexpr double rest = (double(experts) - hottest - double(hot - 1u) * hot_load) / double(live - hot);
    std::vector<uint16_t> drawn(size_t(stages) * rows * top);
    for (uint32_t stage = 0; stage < stages; ++stage) {
        // The stage's experts by heat: its hot ones a chip each, then the others in order.
        std::vector<uint32_t> by_heat;
        for (uint32_t r = 0; r < hot; ++r) {
            by_heat.push_back((5u * stage + 4u * r + 1u) % chips * TT_DSV41_DRAFT_CHIP_EXPERTS +
                              r % TT_DSV41_DRAFT_CHIP_EXPERTS);
        }
        for (uint32_t e = 0; e < experts; ++e) {
            if (std::find(by_heat.begin(), by_heat.begin() + hot, e) == by_heat.begin() + hot) {
                by_heat.push_back(e);
            }
        }
        std::vector<double> load(experts, 0.0);
        for (uint32_t r = 0; r < live; ++r) {
            load[r] = r == 0u ? hottest : r < hot ? hot_load : rest;
        }
        std::mt19937 random(3001u + stage + 16u * rows);
        std::discrete_distribution<uint32_t> draw(load.begin(), load.end());
        for (uint32_t g = 0; g < rows; ++g) {
            uint16_t *mine = &drawn[(size_t(stage) * rows + g) * top];
            for (uint32_t k = 0; k < top;) {
                mine[k] = uint16_t(by_heat[draw(random)]);
                k += std::find(mine, mine + k, mine[k]) == mine + k ? 1u : 0u;
            }
        }
    }
    return dsv41_draft_picks(rows, [&](uint32_t stage, uint32_t g, uint32_t k) {
        return uint32_t(drawn[(size_t(stage) * rows + g) * top + k]);
    });
}

// What a draft launch's picks ask of the expert stage, over its stages' passes: the fullest expert's rows and its
// share of a pass's, a stage's experts with no row, and the fullest chip's units of a pass against a stream pass's
// (a chip's teams, a unit each).
static void dsv41_draft_picks_line(const char *name, const Dsv41Picks &picks) {
    constexpr uint32_t slots = TT_DSV41_EXPERTS, teams = TT_DSV41_CHIP_EXPERTS;
    uint32_t fullest = 0, units = 0;
    size_t idle = 0;
    for (size_t at = slots; at < picks.picked.size(); ++at) {
        const uint32_t slot = uint32_t(at % slots);
        fullest = std::max<uint32_t>(fullest, picks.picked[at]);
        idle += slot % teams < TT_DSV41_DRAFT_CHIP_EXPERTS && picks.picked[at] == 0u ? 1u : 0u;
        units = std::max(units, dsv41_deal_units(picks.deal[at / slots * (slots / teams) + slot / teams]));
    }
    std::printf("dsv41 draft: the %s picks of %u rows a pass: the fullest expert %u rows (%.1f%% of a pass's), %.1f of "
                "a stage's %u experts with none, the fullest chip %u units of at most %u rows in a pass against a "
                "stream pass's %u\n",
                name, picks.rows, fullest, 100.0 * fullest / picks.rows, double(idle) / TT_DSV41_DRAFT_STAGES,
                TT_DSV41_DRAFT_EXPERTS, units, picks.slots, teams);
}

// The routes the owners made last in a launch, by global row, and a stage's fullest expert by them
// (tt_dsv41_draft_load.cpp).
std::vector<TtDsv41Route> dsv41_read_routes(TtSimApi &api, const Dsv41Step &step, uint32_t users);
void dsv41_draft_stage_routes_line(uint32_t stage, const std::vector<TtDsv41Route> &routes);

// What a draft launch's compare covered: the values that match the proxy, the rings' bytes that stand, and with a
// head the head's compare, its rows' tokens with it.
struct Dsv41DraftCompared {
    size_t values, stood;
    Dsv41DraftHead head;
};

// The checked rows' cosines and sines at their positions (dsv41_row_position), of each RoPE table.
static std::vector<float> dsv41_draft_rope(const std::vector<uint32_t> &checked, uint32_t users) {
    constexpr uint32_t q_values = TT_DSV41_SHARED_TILES * 16u;
    std::vector<float> rope(dsv41_rope_kinds * checked.size() * q_values);
    for (size_t i = 0; i < dsv41_rope_kinds * checked.size(); ++i) {
        const uint32_t g = checked[i % checked.size()];
        dsv41_rope_table_row(rope.data() + i * q_values, 1u, 0u, uint32_t(i / checked.size()),
                             dsv41_row_position(g / users, g % users));
    }
    return rope;
}

// The compare of a draft launch of `launch`'s passes on the rows x, or of a looped launch's draft step, dispatched
// as the bench's globals say (dsv41_bench_routes, dsv41_picks): the checked chips' rows' streams, FFN mixes, places'
// sums of squares and x out at its end against the proxy's chain (dsv41_step_expected under the draft's masks, runs
// and windows), and every chip's rings against `rings`, what it found. With the head: the head's compare on that
// end's rows after them with the Markov head's turns on the synthetic set and the users' lines
// (dsv41_check_draft_head, dsv41_draft_synthetic_turn).
static Dsv41DraftCompared dsv41_draft_compare(TtSimApi &api, const Dsv41Step &step, const std::vector<uint16_t> &x,
                                              uint32_t users, const Dsv41MoeLaunch &launch, size_t stride,
                                              const Dsv41Sources &draft, const std::vector<uint32_t> &checked,
                                              const std::vector<float> &rope,
                                              const std::vector<std::vector<uint8_t>> &rings) {
    constexpr uint32_t stream_values = TT_DSV41_MHC_STREAMS * TT_DSV41_DIM;
    std::vector<float> h(checked.size() * stream_values), h_last(h.size()), h_summed(h.size());
    std::vector<uint16_t> ranks(checked.size() * TT_DSV41_TOP_K * TT_DSV41_DIM), routed;
    std::vector<uint8_t> rows(checked.size() * TT_DSV41_ROW_BYTES), attn_rows(rows.size());
    std::vector<float> squares(checked.size() * TT_DSV41_BLOCK_CHIPS);
    std::vector<Dsv41EngramGates> engram(checked.size());
    Dsv41AttentionExpected attention, indexed;
    Dsv41EndExpected end{
        std::vector<uint8_t>(rows.size()), std::vector<float>(squares.size()), std::vector<float>(h.size()), {}, true};
    dsv41_step_expected(draft, x, {}, checked, users, uint32_t(step.chips.size()) * TT_DSV41_CHIP_EXPERTS, rope.data(),
                        h.data(), h_last.data(), h_summed.data(), ranks.data(), rows.data(), attn_rows.data(),
                        attention, indexed, squares.data(), {}, engram.data(), &end,
                        dsv41_bench_routes ? &routed : nullptr, nullptr, launch.loop_steps != 0u);
    const size_t values = dsv41_compare_end(api, step, users, stride, dsv41_pass_sites(draft, launch.passes - 1u),
                                            h_last, end.summed, end);
    const size_t stood = dsv41_check_rings_stand(api, step, users, rings);
    return {values, stood,
            launch.head ? dsv41_check_draft_head(api, step, users, launch.passes, stride, end, dsv41_bench_head,
                                                 dsv41_draft_synthetic_turn(api, step, users))
                        : Dsv41DraftHead{}};
}

// One draft launch of `launch`'s passes and its compare (dsv41_draft_compare).
static Dsv41DraftCompared dsv41_draft_launch(TtSimApi &api, const Dsv41Step &step, const EthPorts &ports,
                                             const std::vector<uint16_t> &x, uint32_t users,
                                             const Dsv41MoeLaunch &launch, size_t stride, const Dsv41Sources &draft,
                                             const std::vector<uint32_t> &checked, const std::vector<float> &rope,
                                             const std::vector<std::vector<uint8_t>> &rings) {
    dsv41_bench_layers = launch.passes;
    dsv41_step_tables.assign(draft.tables.begin(), draft.tables.begin() + launch.passes);
    run_dsv41_step(api, step, ports, x, {}, users, launch);
    return dsv41_draft_compare(api, step, x, users, launch, stride, draft, checked, rope, rings);
}

// A whole draft launch's times as its summers stamped them (dsv41_draft_times), its rows dispatched by `dispatch`.
static void dsv41_draft_times_line(TtSimApi &api, const Dsv41Step &step, uint32_t users, uint32_t passes,
                                   const std::string &dispatch) {
    const std::vector<std::vector<double>> times = dsv41_draft_times(api, step, users, passes);
    const auto mid = [&](uint32_t k) { return dsv41_median(times[k], "a draft launch's summers' times"); };
    std::printf("dsv41 draft: the draft launch of %u passes (a start, %u stages, their end) at %u users of %u rows, "
                "each row to %u of its stage's %u experts by %s, a summer's median (longest) us from its start to "
                "its end's x out: %.1f (%.1f); its passes: the start with stage 0's attention %.1f (%.1f), stage "
                "0's FFN with stage 1's attention %.1f (%.1f), stage 1's FFN with stage 2's attention %.1f (%.1f), "
                "stage 2's FFN to x out %.1f (%.1f)\n",
                passes, TT_DSV41_DRAFT_STAGES, uint32_t(step.chips.size()) * users / dsv41_user_rows, dsv41_user_rows,
                TT_DSV41_DRAFT_TOP_K, TT_DSV41_DRAFT_EXPERTS, dispatch.c_str(), mid(0u), times[0].back(), mid(1u),
                times[1].back(), mid(2u), times[2].back(), mid(3u), times[3].back(), mid(4u), times[4].back());
}

// The step bench's --draft, its last launches: once the rings' launch and the bench's others are done,
// draft launches, each a start, a pass a stage and the end on the stages' slots (TT_DSV41_STEP_DRAFT), over the rings
// as the rings' launch left them, each stage on its own router and experts (dsv41_draft_sources). Each user is past a
// host-laid accept (dsv41_draft_accepted), so its rejected verify rows' entries lie in its rings past its position;
// its rows are its anchor's and the noise token's (dsv41_draft_rows). First a launch to each stage's end in turn,
// every row dispatched to its route's experts, the device's own (TT_DSV41_OWNER_PICKS_ROUTE); then the whole launch
// by the owners' picks, the stage's balanced ones and its skewed ones
// (dsv41_draft_skewed_picks). Each launch is compared (dsv41_draft_launch), and each whole launch's time and its
// passes' are printed. Under --head (dsv41_bench_draft_head) each whole launch goes on to the head, the
// synthetic one the bench fills here, as a step's end does: decode's head on the drafter's norm's x and the Markov
// head's turns on the synthetic Markov set the host writes here (dsv41_draft_synthetic_markov_fill), to
// each row's draft at its column owners and the users' lines with their drafts and the next step's nonce, with no
// accept. The bench's globals are the draft's from here on: no launch follows.
void dsv41_draft_bench(TtSimApi &api, const Dsv41Step &step, const EthPorts &ports, uint32_t users,
                       Dsv41MoeLaunch launch, size_t stride, const Dsv41Sources &weights) {
    constexpr uint32_t stages = TT_DSV41_DRAFT_STAGES;
    const size_t chips = step.chips.size();
    const auto begin = std::chrono::steady_clock::now();
    const std::vector<uint16_t> x = dsv41_draft_rows(chips * users);
    dsv41_bench_draft = Dsv41DraftBench{dsv41_bench_layers, dsv41_read_rings(api, step, users)};
    const std::vector<std::vector<uint8_t>> &rings = dsv41_bench_draft->rings;
    dsv41_bench_slot = dsv41_draft_first_slot;
    dsv41_bench_step_ends = TT_DSV41_STEP_START;
    dsv41_bench_rings = false;
    std::fill(std::begin(dsv41_engram_passes), std::end(dsv41_engram_passes), TT_DSV41_ENGRAM_NO_PASS);
    dsv41_set_schedule(0u, 0u, 1u);
    const Dsv41Sources draft = dsv41_draft_sources(weights);
    dsv41_bench_layers = stages;
    // The schedule at the users' positions past their accepts.
    host_parallel(chips, [&](size_t chip) {
        dsv41_write_draft_layers(api, step, chip, users, draft);
        dsv41_write_schedule(api, step, chip, users);
    });
    const std::vector<uint32_t> checked = dsv41_checked_rows(chips, users, stride);
    const std::vector<float> rope = dsv41_draft_rope(checked, users);
    launch.slots = true;
    launch.end = true;
    launch.draft = true;
    dsv41_bench_head = dsv41_bench_draft_head;
    dsv41_bench_head_tiles = nullptr;
    if (dsv41_bench_head.on) {
        dsv41_head_weights(api, step, dsv41_bench_head.table, dsv41_bench_head.refill);
        std::printf("dsv41 draft: the synthetic Markov set for the draft launches' heads, host-written: %zu bytes of "
                    "the members' shares of markov.head and every chip's markov.embed by token\n",
                    dsv41_draft_synthetic_markov_fill(api, step));
    }
    const auto run = [&](const std::string &dispatch) {
        launch.head = dsv41_bench_head.on && launch.passes == stages + 1u;
        launch.head_bfp8 = launch.head && dsv41_bench_head.bfp8;
        const Dsv41DraftCompared c =
            dsv41_draft_launch(api, step, ports, x, users, launch, stride, draft, checked, rope, rings);
        std::printf("dsv41 draft: a draft launch to stage %u's end, %u passes from slot %u at %u users of %u rows on "
                    "the rings' launch's rings, each stage on its own router and %u experts and each row to %u of "
                    "them by %s: %zu values of its rows' streams, FFN mixes, places' sums of squares and x out match "
                    "the proxy on %zu chips, each row seeing its ring's last %u positions before its user's and "
                    "every row of its block; every chip's rings stand as the launch found them (%zu bytes)\n",
                    launch.passes - 2u, launch.passes, dsv41_draft_first_slot,
                    uint32_t(chips) * users / dsv41_user_rows, dsv41_user_rows, TT_DSV41_DRAFT_EXPERTS,
                    TT_DSV41_DRAFT_TOP_K, dispatch.c_str(), c.values, (chips + stride - 1u) / stride, TT_DSV41_WINDOW,
                    c.stood);
        if (launch.head) {
            std::printf("dsv41 draft: that launch went on to the head (%s weights) and the Markov head's %u turns "
                        "(the synthetic set, BF16): %zu values of its x at the router tiles and members, the "
                        "members' logits and bests, the merges, each row's token at its column owners and the "
                        "users' lines match the proxy's head and turns on the launch's end rows\n",
                        launch.head_bfp8 ? "BFP8" : "BF16", TT_DSV41_MARKOV_TURNS_RUN, c.head.values);
        }
    };
    dsv41_picks = Dsv41Picks{};
    dsv41_bench_routes = true;
    for (uint32_t stage = 0; stage < stages; ++stage) {
        launch.passes = stage + 2u;
        run("its route");
    }
    dsv41_draft_times_line(api, step, users, launch.passes, "its route");
    dsv41_draft_stage_routes_line(stages - 1u, dsv41_read_routes(api, step, users));
    dsv41_bench_routes = false;
    const uint32_t rows = uint32_t(chips) * users;
    const std::pair<const char *, Dsv41Picks> picked[] = {{"balanced", dsv41_draft_balanced_picks(rows)},
                                                          {"skewed", dsv41_draft_skewed_picks(rows)}};
    for (const auto &[name, picks] : picked) {
        const std::string dispatch = std::string("the owners' ") + name + " picks";
        dsv41_picks = picks;
        dsv41_draft_picks_line(name, picks);
        run(dispatch);
        dsv41_draft_times_line(api, step, users, launch.passes, dispatch);
    }
    std::printf("dsv41 draft: the host's time for the draft's launches and compares %.1f s\n",
                seconds_since(begin, std::chrono::steady_clock::now()));
    dsv41_bench_tokens.clear();
}

// A draft step's globals as a looped launch's second kind takes them (Dsv41KindBench): a start, no module's add, the
// stages' slots from the start's, a pass a stage past the start, no index layer, one source, and no rings made: it
// reads them.
static Dsv41KindBench dsv41_draft_kind_bench() {
    return {TT_DSV41_STEP_START,
            {TT_DSV41_ENGRAM_NO_PASS, TT_DSV41_ENGRAM_NO_PASS},
            dsv41_draft_first_slot,
            TT_DSV41_DRAFT_STAGES + 1u,
            0u,
            0u,
            1u,
            false};
}

// The step bench's --steps-draft on synthetic weights, before its looped
// launch `launch` of verifies and draft steps in turn: the draft's side laid, and what the launch's draft steps go by
// (dsv41_steps_draft; Dsv41ChainDraft). Host-laid here, where the device's own are later pieces': every user's rings,
// random keys in every slot (dsv41_ring_window_bytes) and never written again, so from the launch's first commit on
// they are stale (their producer is the verify's ring rows' writer); the stages' layers, tables and routers in
// the stages' slots and the synthetic Markov set (a load holds them). A draft step's positions are the owners' own,
// its anchors its users' lines' as the accept before left them. Then one launch of the draft step alone, uncompared,
// for the pieces it puts on the links (a report: the tags wrap). A draft step's compare is
// dsv41_draft_compare on the chain's rows at the positions its users' lines hold. With --rings the rings
// laid here are the launch's first only: every verify writes its rows' entries, the draft bench's rings follow them
// (check_dsv41_step_rings) and a draft step is held to the rings as the verify before it left them.
Dsv41ChainDraft dsv41_steps_draft_setup(TtSimApi &api, const Dsv41Step &step, const EthPorts &ports, uint32_t users,
                                        const Dsv41MoeLaunch &launch, size_t stride, const Dsv41Sources &weights) {
    constexpr uint32_t stages = TT_DSV41_DRAFT_STAGES;
    const size_t chips = step.chips.size();
    const uint32_t chip_users = users / dsv41_user_rows;
    const auto begin = std::chrono::steady_clock::now();
    std::vector<std::vector<uint8_t>> rings(chips * TT_DSV41_MAX_CHIP_USERS * stages);
    std::vector<uint32_t> positions(chips * TT_DSV41_MAX_CHIP_USERS);
    for (size_t at = 0; at < chips * chip_users * stages; ++at) {
        const size_t chip = at / (chip_users * stages);
        const uint32_t user = uint32_t(at / stages % chip_users), stage = uint32_t(at % stages);
        // A run's users' rings are its first's: their entries hold one window_addr.
        rings[dsv41_draft_ring(chip, user, stage)] =
            dsv41_ring_window_bytes(chip, dsv41_window_user(chip, user), stage);
        positions[chip * TT_DSV41_MAX_CHIP_USERS + user] = dsv41_row_position(chip, user * dsv41_user_rows);
    }
    const std::vector<bool> every = dsv41_fresh_users(chips, true);
    host_parallel(chips, [&](size_t chip) { dsv41_write_ring_windows(api, chip, users, every); });
    const Dsv41Sources draft = dsv41_draft_sources(weights);
    // Asked here, under the launch's own globals: a draft step's compare runs under its kind's.
    const bool verified = dsv41_bench_rings;
    dsv41_steps_draft = Dsv41StepsDraft{dsv41_draft_kind_bench(),
                                        {{draft.tables.begin(), draft.tables.begin() + stages + 1u},
                                         Dsv41DraftBench{dsv41_bench_layers, std::move(rings), std::move(positions)}}};
    Dsv41MoeLaunch alone = launch;
    alone.head = dsv41_bench_head.on;
    alone.head_bfp8 = dsv41_bench_head.bfp8;
    const Dsv41StepKind kind = dsv41_draft_kind(alone);
    Dsv41ChainDraft out;
    {
        const Dsv41KindScope scope(kind.bench);
        host_parallel(chips, [&](size_t chip) { dsv41_write_draft_layers(api, step, chip, users, draft); });
        const size_t markov = dsv41_draft_synthetic_markov_fill(api, step);
        run_dsv41_step(api, step, ports, dsv41_draft_rows(chips * users), {}, users, kind.launch, &out.pieces);
        dsv41_bench_tokens.clear();
        std::printf("dsv41 step: --steps-draft's side, host-laid (%.1f s): %zu users' %u rings, random keys in every "
                    "slot, %s; the stages' layers, tables and routers in slots %u to "
                    "%u and %zu bytes of the synthetic Markov set; one launch of the draft step alone, uncompared, "
                    "put on the links: %s\n",
                    seconds_since(begin, std::chrono::steady_clock::now()), chips * chip_users, stages,
                    verified ? "the launch's first rings: every verify writes its rows' entries"
                             : "never written again in the launch",
                    dsv41_dram_layers, dsv41_draft_first_slot, markov,
                    dsv41_link_pieces_line(step, out.pieces).c_str());
    }
    const std::vector<uint32_t> checked = dsv41_checked_rows(chips, users, stride);
    out.compare = [&api, &step, users, stride, draft, checked, of = kind.launch, verified] {
        Dsv41DraftCompared c = dsv41_draft_compare(api, step, dsv41_bench_token_chain.x, users, of, stride, draft,
                                                   checked, dsv41_draft_rope(checked, users), dsv41_bench_draft->rings);
        std::printf("dsv41 step: the looped launch's draft step, %u passes from slot %u on the rings %s, "
                    "each row to %u of its stage's %u experts by its route: %zu values of its rows' streams, FFN "
                    "mixes, places' sums of squares and x out match the proxy on %s at the positions its "
                    "users' lines hold; every chip's rings stand (%zu bytes); with the head and the Markov head's "
                    "turns %zu values and the users' lines\n",
                    of.passes, dsv41_draft_first_slot, verified ? "as the verify before it left them" : "the host laid",
                    TT_DSV41_DRAFT_TOP_K, TT_DSV41_DRAFT_EXPERTS, c.values,
                    dsv41_checked_chips(step.chips.size(), stride).c_str(), c.stood, c.head.values);
        dsv41_draft_stage_routes_line(TT_DSV41_DRAFT_STAGES - 1u, dsv41_read_routes(api, step, users));
        dsv41_draft_times_line(api, step, users, of.passes, "its route, a looped launch's draft step");
        c.head.values += c.values + c.stood;
        return std::move(c.head);
    };
    return out;
}

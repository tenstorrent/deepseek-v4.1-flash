// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// DeepSeek V4.1 Flash's Engram on device: host side. Included by tt_backend.cpp after
// tt_dsv41.cpp, whose runtime and proxies it builds on.

// Engram's row ids on one core of `chip` (TtDsv41EngramHashJob): random positions' compressed ids through each
// module's hash, every row against dsv41_engram_rows here, and the
// cycles a position.
void dsv41_engram_hash_bench(TtSimApi &api, size_t chip) {
    constexpr uint32_t rows = 128, passes = 8, layers[] = TT_DSV41_ENGRAM_LAYERS;
    constexpr uint32_t hash_addr = TT_EP32_INPUT_ADDR, ids_addr = hash_addr + sizeof(TtDsv41EngramHash);
    constexpr uint32_t rows_addr = ids_addr + rows * TT_DSV41_ENGRAM_NGRAM * 4u;
    constexpr uint32_t cycles_addr = rows_addr + rows * TT_DSV41_ENGRAM_LOOKUPS * 4u;
    const uint32_t coord = chip_workers(api, chip).front().coord;
    const double mhz = tile_clock_mhz(api, chip, coord);
    const Dsv41EngramLayout layout = dsv41_engram_layout();
    std::mt19937 random(909u);
    for (uint32_t m = 0; m < TT_DSV41_ENGRAM_MODULES; ++m) {
        std::vector<uint32_t> ids(rows * TT_DSV41_ENGRAM_NGRAM);
        for (uint32_t &id : ids) {
            id = uint32_t(random() % TT_DSV41_ENGRAM_COMPRESSED_VOCAB);
        }
        hold_ep32_worker(api, chip, coord);
        write_tile_bytes(api, chip, coord, hash_addr, &layout.hash[m], sizeof(TtDsv41EngramHash));
        write_tile_bytes(api, chip, coord, ids_addr, ids.data(), ids.size() * 4u);
        const std::vector<uint32_t> poison(rows * TT_DSV41_ENGRAM_LOOKUPS, ~0u);
        write_tile_bytes(api, chip, coord, rows_addr, poison.data(), poison.size() * 4u);
        const TtDsv41EngramHashJob job{
            ep32_nonce(), 0, TT_EP32_KIND_DSV41_ENGRAM_HASH, rows, passes, hash_addr, ids_addr, rows_addr, cycles_addr};
        (void)run_ep32_job(api, chip, coord, mhz, job, "engram hash bench");
        std::vector<uint32_t> got(poison.size());
        read_tile_bytes(api, chip, coord, rows_addr, got.data(), got.size() * 4u);
        uint32_t cycles;
        read_tile_bytes(api, chip, coord, cycles_addr, &cycles, sizeof(cycles));
        for (uint32_t r = 0; r < rows; ++r) {
            uint32_t history[TT_DSV41_ENGRAM_NGRAM], want[TT_DSV41_ENGRAM_LOOKUPS];
            std::copy_n(ids.begin() + r * TT_DSV41_ENGRAM_NGRAM, TT_DSV41_ENGRAM_NGRAM, history);
            dsv41_engram_rows(layout.hash[m], history, want);
            if (!std::equal(want, want + TT_DSV41_ENGRAM_LOOKUPS, got.begin() + r * TT_DSV41_ENGRAM_LOOKUPS)) {
                throw std::runtime_error("engram hash bench: module " + std::to_string(m) + " position " +
                                         std::to_string(r) + "'s rows differ from the host's");
            }
        }
        const double per_row = double(cycles) / (rows * passes);
        std::printf("engram row ids on BRISC, layer %2u's module, %u positions of %u rows: %.0f cycles a position "
                    "(%.2f us at %.0f MHz); match the host's\n",
                    layers[m], rows, TT_DSV41_ENGRAM_LOOKUPS, per_row, per_row / mhz, mhz);
    }
}

// F32 as BRISC computes it (the proxies), for dsv41_engram_gate.
struct Dsv41EngramProxyOps {
    static float fma(float a, float b, float c) {
        return rv32f_fma_value(a, b, c);
    }
    static float mul(float a, float b) {
        return rv32f_mul_value(a, b);
    }
    static float rsqrt(float x) {
        return rv32f_rsqrt_approx_value(x);
    }
};

// A row's Engram sums on a place's chip as the summer's SFPU leaves them (sfpu_engram_sums): each stream's lanes over
// the row's chunks of `h` and `keys` (BF16) and the gate weights `w`, all [chunk][stream][128], then each sum's total.
using Dsv41EngramSums = std::array<float, TT_DSV41_ENGRAM_SUM_WORDS>;
Dsv41EngramSums dsv41_engram_sums_expected(const uint16_t *h, const uint16_t *keys, const float *w) {
    Dsv41EngramSums sums;
    for (size_t j = 0; j < TT_DSV41_MHC_STREAMS; ++j) {
        std::array<float, 32> lanes[TT_DSV41_ENGRAM_SUMS] = {}, zeros{};
        for (size_t v = 0; v < TT_DSV41_SITE_CHUNKS * TT_DSV41_MHC_COLS / 32u; ++v) {
            const size_t at = (v / 4u * TT_DSV41_MHC_STREAMS + j) * TT_DSV41_MHC_COLS;
            for (size_t l = 0; l < 32; ++l) {
                const size_t i = at + sfpu_lane_value(v % 4u, l);
                const float stream = bf16_to_fp32(h[i]), key = bf16_to_fp32(keys[i]);
                lanes[0][l] = sfpu_mad_value(sfpu_mul_value(stream, w[i]), key, lanes[0][l]);
                lanes[1][l] = sfpu_mad_value(stream, stream, lanes[1][l]);
                lanes[2][l] = sfpu_mad_value(key, key, lanes[2][l]);
            }
        }
        for (size_t s = 0; s < TT_DSV41_ENGRAM_SUMS; ++s) {
            sums[j * TT_DSV41_ENGRAM_SUMS + s] = proxy_squares_total(lanes[s], zeros);
        }
    }
    return sums;
}

// The gate of a stream from its sums (h w key, h h, key key) as the device computes it.
float dsv41_engram_gate_expected(const float *sum) {
    return dsv41_engram_gate<Dsv41EngramProxyOps>(sum[0], dsv41_inverse_rms_expected(sum[1], TT_DSV41_DIM),
                                                  dsv41_inverse_rms_expected(sum[2], TT_DSV41_DIM));
}

// The device's gate arithmetic (the norms' rsqrt of three Newton steps, the gate's exp and reciprocal) within 1e-6 of
// the release's formula in double, sigmoid(copysign(sqrt(max(|dot|, 1e-6)), dot)): at the floor (dots of +0, -0 and
// under 1e-6 on both sides, where copysign's side is the gate's sign-bit branch), on both branches of the sigmoid up
// to its saturation, at zero norms, and on random sums.
void check_dsv41_engram_gate() {
    const double dim = TT_DSV41_DIM, eps = double(TT_DSV41_NORM_EPS);
    std::vector<std::array<float, TT_DSV41_ENGRAM_SUMS>> sums;
    // Unit norms: the dot is h w key over sqrt(dim).
    for (const float dot :
         {0.0f,  -0.0f, 1.0e-9f, -1.0e-9f, 9.9e-7f, -9.9e-7f, 1.1e-6f, -1.1e-6f, 1.0e-3f,  -1.0e-3f, 0.3f,
          -0.3f, 1.0f,  -1.0f,   9.0f,     -9.0f,   400.0f,   -400.0f, 7000.0f,  -7000.0f, 1.0e6f,   -1.0e6f}) {
        sums.push_back({float(dot * std::sqrt(dim)), float(dim), float(dim)});
    }
    sums.push_back({0.0f, 0.0f, 0.0f});
    sums.push_back({1.0e-12f, 0.0f, 0.0f});
    sums.push_back({-1.0e-12f, 0.0f, float(dim)});
    std::mt19937 random(14u);
    std::normal_distribution<float> normal;
    for (uint32_t i = 0; i < 20000u; ++i) {
        const float scale = std::exp(4.0f * normal(random));
        sums.push_back({71.6f * scale * normal(random), float(dim) * scale * std::exp(normal(random)),
                        float(dim) * scale * std::exp(normal(random))});
    }
    for (const auto &s : sums) {
        const double dot = s[0] / std::sqrt(s[1] / dim + eps) / std::sqrt(s[2] / dim + eps) / std::sqrt(dim);
        const double want = 1.0 / (1.0 + std::exp(-std::copysign(std::sqrt(std::max(std::fabs(dot), 1.0e-6)), dot)));
        const double got = dsv41_engram_gate_expected(s.data());
        if (!(std::fabs(got - want) <= 1.0e-6)) {
            throw std::runtime_error("engram gate: sums " + std::to_string(s[0]) + ", " + std::to_string(s[1]) + ", " +
                                     std::to_string(s[2]) + " give " + std::to_string(got) + ", the formula " +
                                     std::to_string(want));
        }
    }
}

// A row's gates from the places' sums of it (`place`(p) place p's), added in place order.
template<typename Place> std::array<float, TT_DSV41_MHC_STREAMS> dsv41_engram_gates_expected(Place place) {
    std::array<float, TT_DSV41_MHC_STREAMS> gates;
    for (size_t j = 0; j < TT_DSV41_MHC_STREAMS; ++j) {
        float sum[TT_DSV41_ENGRAM_SUMS];
        for (size_t s = 0; s < TT_DSV41_ENGRAM_SUMS; ++s) {
            sum[s] = place(0u)[j * TT_DSV41_ENGRAM_SUMS + s];
            for (uint32_t p = 1; p < TT_DSV41_BLOCK_CHIPS; ++p) {
                sum[s] = rv32f_add_value(sum[s], place(p)[j * TT_DSV41_ENGRAM_SUMS + s]);
            }
        }
        gates[j] = dsv41_engram_gate_expected(sum);
    }
    return gates;
}

// Engram in the step. In a launch without the lookups the park holds synthetic keys and values: global row g's
// output `output` of `module` (a stream's key, then the value) on the columns of `place`, BF16 of the streams' size.
std::vector<uint16_t> dsv41_synthetic_engram_slice(uint32_t module, uint32_t g, uint32_t output, uint32_t place) {
    std::seed_seq seed{4100u, module, g, output, place};
    std::mt19937 random(seed);
    Ep32Normal normal(random, 1.0f / 16.0f);
    std::vector<uint16_t> values(TT_DSV41_SLICE);
    for (uint16_t &v : values) {
        v = fp32_to_bf16(normal());
    }
    return values;
}

// The synthetic gate weights (q_weight times k_weight) of `module` on the columns of `place`, as a summer reads them:
// [chunk][stream][128] F32, near 1.
std::vector<float> dsv41_synthetic_engram_w(uint32_t module, uint32_t place) {
    std::mt19937 random(4200u + module * TT_DSV41_BLOCK_CHIPS + place);
    Ep32Normal normal(random, 0.1f);
    std::vector<float> w(TT_DSV41_HC_K);
    for (float &v : w) {
        v = 1.0f + normal();
    }
    return w;
}

// A module's gates of a row's streams h ([stream][TT_DSV41_DIM], BF16 values in FP32) as the 8 places'
// summers make them (dsv41_sum_engram) from the row's keys and value `slice`: each place's sums of its columns and
// the gates of their sum in place order, with the row's value in FP32, as the site takes it for the add. `weights`(p)
// are place p's gate weights as its summers read them ([chunk][stream][128], dsv41_dram_engram_gate_addr's).
Dsv41EngramGates dsv41_engram_step_expected(const Dsv41EngramWeights &weights, const float *h,
                                            const Dsv41EngramSlice &slice) {
    Dsv41EngramGates row;
    row.value.resize(TT_DSV41_DIM);
    for (uint32_t place = 0; place < TT_DSV41_BLOCK_CHIPS; ++place) {
        std::vector<uint16_t> keys(TT_DSV41_HC_K);
        for (uint32_t j = 0; j < TT_DSV41_MHC_STREAMS; ++j) {
            const std::vector<uint16_t> key = slice(j, place);
            for (uint32_t v = 0; v < TT_DSV41_SLICE; ++v) {
                keys[v / TT_DSV41_MHC_COLS * TT_DSV41_MHC_K + j * TT_DSV41_MHC_COLS + v % TT_DSV41_MHC_COLS] = key[v];
            }
        }
        const std::vector<uint16_t> value = slice(TT_DSV41_MHC_STREAMS, place);
        std::transform(value.begin(), value.end(), row.value.begin() + place * TT_DSV41_SLICE, bf16_to_fp32);
        row.sums[place] =
            dsv41_engram_sums_expected(dsv41_place_streams(h, place).data(), keys.data(), weights(place).data());
    }
    row.gates = dsv41_engram_gates_expected([&](uint32_t p) { return row.sums[p].data(); });
    return row;
}

// A chip's Engram operands of the step, both modules': the gate weights of its place (`gate`, Dsv41Sources')
// on every DRAM channel (dsv41_dram_engram_gate_addr), and in a launch without the lookups, whose wkv makes it,
// its park (dsv41_engram_park): each group's rows' slices of its place (dsv41_park_slice), a column job's 64
// columns of an output a write. Not for a load's launches with the lookups: the load holds the gate weights.
void dsv41_write_engram(TtSimApi &api, const Dsv41Step &step, size_t chip, uint32_t users,
                        const std::function<std::vector<float>(uint32_t module, uint32_t place)> &gate) {
    const uint32_t place = step.places[chip] % TT_DSV41_BLOCK_CHIPS;
    for (uint32_t i = 0; i < TT_DSV41_ENGRAM_MODULES * bh_dram_channels; ++i) {
        const uint32_t module = i / bh_dram_channels;
        const std::vector<float> w = gate(module, place);
        write_tile_bytes(api, chip, dram_endpoint(i % bh_dram_channels, 0u).coord,
                         uint32_t(dsv41_dram_engram_gate_addr(module)), w.data(), w.size() * 4u);
    }
    if (dsv41_bench_step_ends & TT_DSV41_STEP_ENGRAM) {
        return;
    }
    for (uint32_t module = 0; module < TT_DSV41_ENGRAM_MODULES; ++module) {
        dsv41_write_engram_park(api, step, chip, users, module, dsv41_park_slice);
    }
}

// Module `module`'s park on `chip` as the host lays it for a launch without the lookups (dsv41_engram_park): each
// group's rows' slices of the chip's place, global row g's of an output `slice`'s, a column job's 64 columns of an
// output a write.
void dsv41_write_engram_park(TtSimApi &api, const Dsv41Step &step, size_t chip, uint32_t users, uint32_t module,
                             const Dsv41ParkSlice &slice) {
    constexpr uint32_t outputs = TT_DSV41_ENGRAM_OUTPUTS, job_columns = TT_DSV41_ENGRAM_PARK_ROW_BYTES / 2u;
    constexpr uint32_t output_jobs = TT_DSV41_SLICE / job_columns;
    const Dsv41Shape shape = dsv41_shape(users);
    const uint32_t place = step.places[chip] % TT_DSV41_BLOCK_CHIPS, block = step.places[chip] / TT_DSV41_BLOCK_CHIPS;
    for (uint32_t group = 0; group < dsv41_engram_groups(shape); ++group) {
        const uint32_t rows = dsv41_engram_group_rows(shape, group);
        std::vector<std::vector<uint16_t>> slices;
        for (uint32_t k = 0; k < rows * outputs; ++k) {
            const Dsv41RowHome home = dsv41_row_home(shape, dsv41_engram_block_row(shape, group, k / outputs));
            const uint32_t g = step.block_chips[block * TT_DSV41_BLOCK_CHIPS + home.place] * users + home.chip_row;
            slices.push_back(slice(module, g, k % outputs, place));
        }
        for (uint32_t index = 0; index < TT_DSV41_ENGRAM_PARK_JOBS; ++index) {
            const uint32_t output = index / output_jobs, d = index % output_jobs;
            const uint32_t slot = dsv41_engram_park_slot(output, d);
            std::vector<uint16_t> parked(rows * job_columns);
            for (uint32_t r = 0; r < rows; ++r) {
                std::copy_n(slices[r * outputs + output].begin() + d * job_columns, job_columns,
                            parked.begin() + r * job_columns);
            }
            write_tile_bytes(api, chip, dram_endpoint(slot % bh_dram_channels, 0u).coord,
                             dsv41_engram_park(module, group, slot), parked.data(), parked.size() * 2u);
        }
    }
}

// Engram's gate on one summer of `chip` (TtDsv41EngramGateJob): 1 to TT_DSV41_SUMMER_ROWS rows of random BF16
// streams where a summer holds them, random BF16 keys, gate weights near 1 and the other places' sums as slices of
// that spread would leave them; row 0's first three streams with the other places' h w key cancelling this place's
// to +0, and to just above and below it, so that their dots take the gate's floor. The sums and the gates against
// the proxy, and the cycles of each (the add is the site's, checked in the step).
void dsv41_engram_gate_bench(TtSimApi &api, size_t chip) {
    constexpr uint32_t passes = 8, place = 3, row_words = TT_DSV41_HC_PARTIAL_WORDS;
    constexpr uint32_t place_words = TT_DSV41_SUMMER_ROWS * row_words;
    constexpr uint32_t keys_addr = TT_EP32_INPUT_ADDR,
                       weights_addr = keys_addr + TT_DSV41_SUMMER_ROWS * TT_DSV41_HC_K * 2u;
    constexpr uint32_t table_addr = weights_addr + TT_DSV41_HC_K * 4u;
    constexpr uint32_t scratch_addr =
        table_addr + TT_DSV41_BLOCK_CHIPS * TT_DSV41_SUMMER_ROWS * TT_DSV41_HC_PARTIAL_BYTES;
    constexpr uint32_t gates_addr = scratch_addr + TT_DSV41_ENGRAM_SCRATCH_BYTES;
    constexpr uint32_t cycles_addr = gates_addr + 64u;
    static_assert(cycles_addr + 8u <= TT_DSV41_MOE_SUM_STREAMS_ADDR && keys_addr % 64u == 0u &&
                  weights_addr % 64u == 0u && scratch_addr % 64u == 0u &&
                  TT_DSV41_SUMMER_ROWS * TT_DSV41_MHC_STREAMS * 4u <= 64u);
    check_dsv41_engram_gate();
    const uint32_t coord = chip_workers(api, chip).front().coord;
    const double mhz = tile_clock_mhz(api, chip, coord);
    std::mt19937 random(9009u);
    Ep32Normal normal(random, 1.0f);
    const auto bf16s = [&](size_t n) {
        std::vector<uint16_t> values(n);
        for (uint16_t &v : values) {
            v = fp32_to_bf16(normal());
        }
        return values;
    };
    std::vector<float> w(TT_DSV41_HC_K);
    for (float &v : w) {
        v = 1.0f + 0.1f * normal();
    }
    for (uint32_t rows = 1; rows <= TT_DSV41_SUMMER_ROWS; ++rows) {
        const std::vector<uint16_t> h = bf16s(rows * TT_DSV41_HC_K), keys = bf16s(rows * TT_DSV41_HC_K);
        std::vector<Dsv41EngramSums> own;
        for (uint32_t r = 0; r < rows; ++r) {
            own.push_back(dsv41_engram_sums_expected(&h[r * TT_DSV41_HC_K], &keys[r * TT_DSV41_HC_K], w.data()));
        }
        // A place's slice of 640 columns: h w key about N(0, 640), h h and key key about 640.
        std::vector<float> table(TT_DSV41_BLOCK_CHIPS * place_words);
        for (size_t i = 0; i < table.size(); ++i) {
            const size_t q = i % row_words;
            table[i] = q >= TT_DSV41_ENGRAM_SUM_WORDS   ? 0.0f
                       : q % TT_DSV41_ENGRAM_SUMS == 0u ? 25.0f * normal()
                                                        : float(TT_DSV41_SLICE) + 30.0f * normal();
        }
        // Row 0's dots at the floor: +0, just above and below it, and -0 (the place after this one adds a value the
        // dot's scale takes under the smallest normal, which the core's F32 flushes to a signed zero).
        constexpr uint32_t directed = TT_DSV41_MHC_STREAMS;
        constexpr float floored[directed] = {0.0f, 3.0e-5f, -3.0e-5f, 0.0f};
        for (uint32_t i = 0; i < TT_DSV41_BLOCK_CHIPS * directed; ++i) {
            const uint32_t p = i / directed, j = i % directed, q = j * TT_DSV41_ENGRAM_SUMS;
            table[p * place_words + q] = p ? 0.0f : floored[j] - own[0][q];
        }
        table[(place + 1u) * place_words + 3u * TT_DSV41_ENGRAM_SUMS] = -2.0e-38f;
        hold_ep32_worker(api, chip, coord);
        write_tile_bytes(api, chip, coord, dsv41_sum_streams(0u, 0u), h.data(), h.size() * 2u);
        write_tile_bytes(api, chip, coord, keys_addr, keys.data(), keys.size() * 2u);
        write_tile_bytes(api, chip, coord, weights_addr, w.data(), w.size() * 4u);
        std::vector<float> staged = table;
        std::fill_n(staged.begin() + place * place_words, place_words, std::bit_cast<float>(0x7FC0DEADu));
        write_tile_bytes(api, chip, coord, table_addr, staged.data(), staged.size() * 4u);
        const TtDsv41EngramGateJob job{ep32_nonce(),
                                       0,
                                       TT_EP32_KIND_DSV41_ENGRAM_GATE,
                                       rows,
                                       passes,
                                       place,
                                       keys_addr,
                                       weights_addr,
                                       table_addr,
                                       scratch_addr,
                                       gates_addr,
                                       cycles_addr};
        (void)run_ep32_job(api, chip, coord, mhz, job, "engram gate bench");
        std::vector<float> sums(rows * row_words), gates(rows * TT_DSV41_MHC_STREAMS);
        uint32_t cycles[2];
        read_tile_bytes(api, chip, coord, table_addr + place * place_words * 4u, sums.data(), sums.size() * 4u);
        read_tile_bytes(api, chip, coord, gates_addr, gates.data(), gates.size() * 4u);
        read_tile_bytes(api, chip, coord, cycles_addr, cycles, sizeof(cycles));
        const auto fail = [&](uint32_t r, const std::string &what, float got, float want) {
            throw std::runtime_error("engram gate bench: row " + std::to_string(r) + " " + what + " is " +
                                     std::to_string(got) + ", the proxy has " + std::to_string(want));
        };
        const auto same = [](float a, float b) { return std::bit_cast<uint32_t>(a) == std::bit_cast<uint32_t>(b); };
        for (uint32_t r = 0; r < rows; ++r) {
            const Dsv41EngramSums &want = own[r];
            for (uint32_t q = 0; q < TT_DSV41_ENGRAM_SUM_WORDS; ++q) {
                if (!same(sums[r * row_words + q], want[q])) {
                    fail(r, "sum " + std::to_string(q), sums[r * row_words + q], want[q]);
                }
            }
            const auto want_gates = dsv41_engram_gates_expected(
                [&](uint32_t p) { return p == place ? want.data() : &table[p * place_words + r * row_words]; });
            for (uint32_t j = 0; j < TT_DSV41_MHC_STREAMS; ++j) {
                if (!same(gates[r * TT_DSV41_MHC_STREAMS + j], want_gates[j])) {
                    fail(r, "gate " + std::to_string(j), gates[r * TT_DSV41_MHC_STREAMS + j], want_gates[j]);
                }
                // sigmoid(+-sqrt(1e-6)), a dot of +0 above a half and one of -0 below.
                const bool sided = j == 0u ? want_gates[j] > 0.5f : j != 3u || want_gates[j] < 0.5f;
                if (r == 0u && (std::fabs(want_gates[j] - 0.5f) > 2.52e-4f || !sided)) {
                    throw std::runtime_error("engram gate bench: stream " + std::to_string(j) +
                                             "'s directed dot misses the gate's floor");
                }
            }
        }
        const auto per_pass = [&](uint32_t c) { return double(c) / passes; };
        std::printf("engram gate on a summer, %u rows of %u values: sums %.0f cycles, gates %.0f; %.0f in all "
                    "(%.1f us at %.0f MHz); bit-exact\n",
                    rows, TT_DSV41_HC_K, per_pass(cycles[0]), per_pass(cycles[1]), per_pass(cycles[0] + cycles[1]),
                    per_pass(cycles[0] + cycles[1]) / mhz, mhz);
    }
}

// Row `row` of module `module`'s lookup `lookup`'s bucket of the synthetic tables (Dsv41Sources' engram_row).
Dsv41EngramRow dsv41_synthetic_engram_row(uint32_t module, uint32_t lookup, uint32_t row) {
    return dsv41_engram_synthetic_row(module * TT_DSV41_ENGRAM_LOOKUPS + lookup, row);
}

// A bucket a chip holds: its module, lookup and rows.
struct Dsv41EngramBucket {
    uint32_t module, lookup, rows;
    // Its number in the synthetic tables.
    uint32_t id() const {
        return module * TT_DSV41_ENGRAM_LOOKUPS + lookup;
    }
};

// The buckets of the chip at `place` (dsv41_engram_place_lookup).
std::vector<Dsv41EngramBucket> dsv41_engram_buckets(const Dsv41EngramLayout &layout, uint32_t place) {
    std::vector<Dsv41EngramBucket> buckets;
    for (uint32_t m = 0; m < TT_DSV41_ENGRAM_MODULES; ++m) {
        const uint32_t lookup = dsv41_engram_place_lookup(m, place);
        if (lookup < TT_DSV41_ENGRAM_LOOKUPS) {
            buckets.push_back({m, lookup, layout.hash[m].prime[lookup]});
        }
    }
    return buckets;
}

// What the host leaves in a filled bucket's DRAM (TT_DSV41_ENGRAM_SIGNATURE_DRAM_ADDR).
std::array<uint32_t, 16> dsv41_engram_signature(const Dsv41EngramBucket &bucket) {
    return {0x4D52474Eu, 1u, bucket.id(), bucket.rows, TT_DSV41_ENGRAM_ROW_BYTES};
}

// Whether the chip's DRAM holds the bucket: the signature, and each channel's first and last rows.
bool dsv41_engram_bucket_filled(TtSimApi &api, size_t chip, const Dsv41EngramBucket &bucket) {
    std::array<uint32_t, 16> signature;
    read_tile_bytes(api, chip, dram_endpoint(0u, 0u).coord, TT_DSV41_ENGRAM_SIGNATURE_DRAM_ADDR(bucket.module),
                    signature.data(), sizeof(signature));
    if (signature != dsv41_engram_signature(bucket)) {
        return false;
    }
    for (uint32_t i = 0; i < 2u * TT_BH_DRAM_CHANNELS; ++i) {
        const uint32_t row = i < TT_BH_DRAM_CHANNELS ? i : bucket.rows - 1u - i % TT_BH_DRAM_CHANNELS;
        std::array<uint8_t, TT_DSV41_ENGRAM_ROW_BYTES> got;
        read_tile_bytes(api, chip, dram_endpoint(row % TT_BH_DRAM_CHANNELS, 0u).coord,
                        dsv41_engram_row_dram(bucket.module, row), got.data(), got.size());
        if (got != dsv41_engram_synthetic_row(bucket.id(), row)) {
            return false;
        }
    }
    return true;
}

// A synthetic table's writer on a chip whose load holds the release's there (tt_dsv41_load.cpp): refused.
void dsv41_require_synthetic(TtSimApi &api, size_t chip, uint32_t channel, uint32_t addr,
                             const std::array<uint32_t, 16> &synthetic, const char *what);

// The bucket's fill (TtDsv41EngramFillJob): each channel's rows in runs of whole 64 B lines over `tiles` of the chip's
// workers, a tile through endpoint tile % 3. Returns the slowest tile's cycles.
uint32_t dsv41_engram_fill(TtSimApi &api, size_t chip, double mhz, const Dsv41EngramBucket &bucket, uint32_t tiles) {
    constexpr uint32_t channels = TT_BH_DRAM_CHANNELS, cycles_addr = TT_EP32_INPUT_ADDR + TT_NOC_MAX_BULK_BYTES;
    const std::vector<TensixWorker> workers = chip_workers(api, chip);
    if (tiles == 0u || tiles * channels > workers.size()) {
        throw std::runtime_error("engram fill: " + std::to_string(tiles) + " tiles a channel on a chip of " +
                                 std::to_string(workers.size()) + " workers");
    }
    dsv41_require_synthetic(api, chip, 0u, TT_DSV41_ENGRAM_SIGNATURE_DRAM_ADDR(bucket.module),
                            dsv41_engram_signature(bucket), "Engram tables");
    const uint32_t signature_coord = dram_endpoint(0u, 0u).coord;
    const std::array<uint32_t, 16> none{};
    write_tile_bytes(api, chip, signature_coord, TT_DSV41_ENGRAM_SIGNATURE_DRAM_ADDR(bucket.module), none.data(),
                     sizeof(none));
    std::vector<uint32_t> coords, nonces;
    for (uint32_t c = 0; c < channels; ++c) {
        const uint32_t count = (bucket.rows - c + channels - 1u) / channels;
        const uint32_t share = (count / tiles / TT_DSV41_ENGRAM_FILL_ROWS + 1u) * TT_DSV41_ENGRAM_FILL_ROWS;
        for (uint32_t t = 0; t < tiles && t * share < count; ++t) {
            const uint32_t coord = workers[c * tiles + t].coord;
            const TtDsv41EngramFillJob job{ep32_nonce(),
                                           0,
                                           TT_EP32_KIND_DSV41_ENGRAM_FILL,
                                           bucket.id(),
                                           bucket.module,
                                           c + t * share * channels,
                                           std::min(share, count - t * share),
                                           dram_endpoint(c, t % TT_BH_DRAM_ENDPOINTS).coord,
                                           TT_EP32_INPUT_ADDR,
                                           cycles_addr};
            hold_ep32_worker(api, chip, coord);
            load_ep32_job(api, chip, coord, job);
            coords.push_back(coord);
            nonces.push_back(job.nonce);
        }
    }
    start_ep32_jobs(api, chip, coords,
                    wall_clock_at(api, chip, coords.front(), mhz,
                                  std::chrono::steady_clock::now() + std::chrono::milliseconds(20)));
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(120);
    uint32_t slowest = 0;
    for (size_t i = 0; i < coords.size(); ++i) {
        (void)finish_ep32_job(api, chip, coords[i], nonces[i], deadline, "engram fill");
        uint32_t cycles;
        read_tile_bytes(api, chip, coords[i], cycles_addr, &cycles, sizeof(cycles));
        slowest = std::max(slowest, cycles);
    }
    const std::array<uint32_t, 16> signature = dsv41_engram_signature(bucket);
    write_tile_bytes(api, chip, signature_coord, TT_DSV41_ENGRAM_SIGNATURE_DRAM_ADDR(bucket.module), signature.data(),
                     sizeof(signature));
    if (!dsv41_engram_bucket_filled(api, chip, bucket)) {
        throw std::runtime_error("engram fill: chip " + std::to_string(chip) + "'s bucket " +
                                 std::to_string(bucket.id()) + " does not read back");
    }
    return slowest;
}

// Every chip's buckets of the synthetic tables in its DRAM, a farm's chips' too, filled on device where the
// signature or an edge row is not there (or `refill`). Returns the buckets filled.
size_t dsv41_engram_tables(TtSimApi &api, const Dsv41Step &step, const Dsv41EngramLayout &layout, bool refill) {
    constexpr uint32_t tiles = 3;
    std::atomic<size_t> filled = 0;
    std::atomic<uint64_t> rows = 0;
    std::atomic<uint32_t> slowest = 0;
    const auto begin = std::chrono::steady_clock::now();
    host_parallel(dsv41_net_chips(step), [&](size_t chip) {
        for (const Dsv41EngramBucket &bucket : dsv41_engram_buckets(layout, step.places[chip])) {
            if (!refill && dsv41_engram_bucket_filled(api, chip, bucket)) {
                continue;
            }
            const uint32_t cycles = dsv41_engram_fill(api, chip, dsv41_net_chip(step, chip).mhz, bucket, tiles);
            slowest = std::max(slowest.load(), cycles);
            rows += bucket.rows;
            ++filled;
        }
    });
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
    if (filled) {
        std::printf("engram tables: %zu buckets (%.1fM rows) filled on device by %u tiles a channel, the slowest tile "
                    "%.2f s; %.1f s in all with the checks\n",
                    filled.load(), double(rows) * 1e-6, tiles, slowest / step.chips[0].mhz * 1e-6, seconds);
    } else {
        std::printf("engram tables: %u buckets' signatures and edge rows hold (%.1f s)\n",
                    TT_DSV41_ENGRAM_MODULES * TT_DSV41_ENGRAM_LOOKUPS, seconds);
    }
    return filled;
}

// A launch of the lookups: its nonce, which seeds its ids, its rows a chip and its steps.
struct Dsv41EngramRun {
    uint32_t nonce, users, steps;
};

// A row's compressed ids, the newest first.
using Dsv41EngramIds = std::array<uint32_t, TT_DSV41_ENGRAM_NGRAM>;

// The lookups' x section of `lookup` of `module` for group `group` of block `block` at `users` rows a chip, as the
// proxy has it: each of the group's rows' ids (`ids` of its chip and its home there) hashed, its row of the lookups'
// tables (dsv41_engram_operands') laid out by dsv41_engram_x_row.
template<typename Ids>
std::vector<uint8_t> dsv41_engram_section_expected(const Dsv41Step &step, const Dsv41EngramLayout &layout,
                                                   uint32_t users, uint32_t block, uint32_t module, uint32_t lookup,
                                                   uint32_t group, Ids ids) {
    const uint32_t rows = dsv41_engram_group_rows(dsv41_shape(users), group), blocks = rows / TT_MVMUL_TILE_DIM;
    std::vector<uint8_t> section(dsv41_shared_x_section_bytes(TT_DSV41_ENGRAM_ROW_CHUNKS, blocks));
    for (uint32_t r = 0; r < rows; ++r) {
        const Dsv41RowHome home =
            dsv41_row_home(dsv41_shape(users), dsv41_engram_block_row(dsv41_shape(users), group, r));
        uint32_t bucket_rows[TT_DSV41_ENGRAM_LOOKUPS];
        dsv41_engram_rows(layout.hash[module], ids(step.block_chips[block * TT_DSV41_BLOCK_CHIPS + home.place], home),
                          bucket_rows);
        dsv41_engram_x_row(section.data(), blocks, r, dsv41_engram_operands.row(module, lookup, bucket_rows[lookup]));
    }
    return section;
}

// A row's ids at step `at` of the bench's `run` (dsv41_engram_synthetic_id).
Dsv41EngramIds dsv41_engram_run_ids(const Dsv41EngramRun &run, uint32_t at, uint32_t chip, const Dsv41RowHome &home) {
    Dsv41EngramIds ids;
    for (uint32_t back = 0; back < TT_DSV41_ENGRAM_NGRAM; ++back) {
        ids[back] = dsv41_engram_synthetic_id(run.nonce, chip * TT_DSV41_CHIP_OWNERS + home.owner, home.user,
                                              at + TT_DSV41_ENGRAM_NGRAM - 1u - back);
    }
    return ids;
}

// An owner tile's Engram L1 before a launch of the lookups: the modules' hashes, the rest cleared.
void dsv41_write_engram_owner(TtSimApi &api, size_t chip, uint32_t coord, const Dsv41EngramLayout &layout) {
    const std::vector<uint8_t> clear(dsv41_engram_x_flag(TT_DSV41_ENGRAM_MODULES, 0u, 0u, 0u) -
                                     TT_DSV41_ENGRAM_STAMPS_ADDR);
    write_tile_bytes(api, chip, coord, TT_DSV41_ENGRAM_HASH_ADDR, layout.hash, sizeof(layout.hash));
    write_tile_bytes(api, chip, coord, TT_DSV41_ENGRAM_STAMPS_ADDR, clear.data(), clear.size());
}

// Chip `chip`'s owner `owner`'s job of `run` (TtDsv41EngramOwnerJob).
TtDsv41EngramOwnerJob dsv41_engram_owner_job(const Dsv41Step &step, const Dsv41EngramRun &run, size_t chip,
                                             uint32_t owner) {
    const Dsv41StepChip &c = step.chips[chip];
    TtDsv41EngramOwnerJob job{};
    job.nonce = run.nonce;
    job.kind = TT_EP32_KIND_DSV41_ENGRAM_OWNER;
    job.steps = run.steps;
    job.users = run.users;
    job.user_rows = dsv41_user_rows;
    job.asker = uint32_t(chip) * TT_DSV41_CHIP_OWNERS + owner;
    job.chip = uint32_t(chip);
    job.chips = uint32_t(step.chips.size());
    job.ask_chips = job.chips;
    job.place = step.places[chip];
    std::copy(c.owners.begin(), c.owners.end(), job.owner_coord);
    job.pumps = dsv41_pumps(step, chip, run.nonce);
    std::copy(step.block_chips.begin(), step.block_chips.end(), job.block_chips);
    return job;
}

// Chip `chip`'s owners' jobs of `run`, their Engram L1 cleared but the modules' hashes.
void load_dsv41_engram_owners(TtSimApi &api, const Dsv41Step &step, const Dsv41EngramLayout &layout,
                              const Dsv41EngramRun &run, size_t chip) {
    const Dsv41StepChip &c = step.chips[chip];
    for (uint32_t o = 0; o < TT_DSV41_CHIP_OWNERS; ++o) {
        hold_ep32_worker(api, chip, c.owners[o]);
        dsv41_write_engram_owner(api, chip, c.owners[o], layout);
        load_ep32_job(api, chip, c.owners[o], dsv41_engram_owner_job(step, run, chip, o));
    }
}

// An owner's stamps of step `at`.
TtDsv41EngramStamps dsv41_engram_stamps(TtSimApi &api, size_t chip, uint32_t coord, uint32_t at) {
    TtDsv41EngramStamps stamps;
    read_tile_bytes(api, chip, coord, TT_DSV41_ENGRAM_STAMPS_ADDR + at * sizeof(stamps), &stamps, sizeof(stamps));
    return stamps;
}

// Each chip's owners, for the step's report.
std::vector<std::vector<uint32_t>> dsv41_engram_owners(const Dsv41Step &step) {
    std::vector<std::vector<uint32_t>> owners;
    for (const Dsv41StepChip &c : step.chips) {
        owners.emplace_back(c.owners.begin(), c.owners.end());
    }
    return owners;
}

// Each owner's asker's and server's marks in step `at` of the lookups launched under `nonce`, with the x pieces and
// the requests it holds under the step's nonce.
std::string dsv41_engram_marks(TtSimApi &api, const Dsv41Step &step, uint32_t nonce, uint32_t at) {
    std::string marks;
    for (size_t i = 0; i < step.chips.size() * TT_DSV41_CHIP_OWNERS; ++i) {
        const size_t chip = i / TT_DSV41_CHIP_OWNERS;
        const uint32_t coord = step.chips[chip].owners[i % TT_DSV41_CHIP_OWNERS];
        const auto flagged = [&](uint32_t addr, uint32_t count) {
            std::vector<uint32_t> flags(count * TT_EP32_FLAG_STRIDE / 4u);
            read_tile_bytes(api, chip, coord, addr, flags.data(), flags.size() * 4u);
            uint32_t n = 0;
            for (uint32_t f = 0; f < count; ++f) {
                n += flags[f * TT_EP32_FLAG_STRIDE / 4u] == tt_nonce_add(nonce, at + 1u);
            }
            return n;
        };
        const TtDsv41EngramStamps stamps = dsv41_engram_stamps(api, chip, coord, at);
        char line[240];
        std::snprintf(line, sizeof(line),
                      "\n  %s: asker at %u, %u x pieces flagged; server at module %u section %u stage %u, requests "
                      "flagged %u and %u",
                      worker_name(chip, coord).c_str(), stamps.asker_at,
                      flagged(TT_DSV41_ENGRAM_X_FLAGS_ADDR, TT_DSV41_ENGRAM_MODULES * TT_DSV41_ENGRAM_MAX_GROUPS *
                                                                TT_DSV41_ENGRAM_LOOKUPS * TT_DSV41_ENGRAM_MAX_X_PIECES),
                      stamps.server_at >> 16, stamps.server_at >> 8 & 0xFFu, stamps.server_at & 0xFFu,
                      flagged(dsv41_engram_request_flag(0u, 0u), TT_DSV41_ENGRAM_ASKERS),
                      flagged(dsv41_engram_request_flag(1u, 0u), TT_DSV41_ENGRAM_ASKERS));
        marks += line;
    }
    return marks;
}

// Where a launch of the lookups stands at a step `at` that did not land: the owners' and hubs' failures; the owners'
// marks (dsv41_engram_marks); and, with no failure to explain it, the step's report of the links.
std::string dsv41_engram_report(TtSimApi &api, const Dsv41Step &step, const EthPorts &ports, const Dsv41EngramRun &run,
                                uint32_t at) {
    const std::vector<std::vector<uint32_t>> owners = dsv41_engram_owners(step);
    std::string failures;
    const auto failure = [&](size_t chip, uint32_t coord) {
        TtEp32Result r{};
        read_tile_bytes(api, chip, coord, TT_EP32_RESULT_ADDR, &r, sizeof(r));
        failures += r.error ? "\n  " + ep32_failure(chip, coord, r) : "";
    };
    for (const EthEnd &end : step.ends) {
        failure(end.chip, step.hubs[eth_end_index(end)].coord);
    }
    for (size_t i = 0; i < owners.size() * TT_DSV41_CHIP_OWNERS; ++i) {
        failure(i / TT_DSV41_CHIP_OWNERS, owners[i / TT_DSV41_CHIP_OWNERS][i % TT_DSV41_CHIP_OWNERS]);
    }
    return failures + dsv41_engram_marks(api, step, run.nonce, at) +
           (failures.empty() ? dsv41_step_report(api, step, ports, owners, run.users, run.nonce, dsv41_image()) : "");
}

// Step `at` of `run`, not before the launch's start `launched`: the host's go to every owner (the step's start on its
// clock, then its nonce), then every chip's landed owner's mark that the step's x is in its DRAM.
void run_dsv41_engram_step(TtSimApi &api, const Dsv41Step &step, const EthPorts &ports, const Dsv41EngramRun &run,
                           std::chrono::steady_clock::time_point launched, uint32_t at) {
    const size_t chips = step.chips.size();
    const uint32_t nonce = tt_nonce_add(run.nonce, at + 1u);
    const auto start_at = std::max(launched, std::chrono::steady_clock::now()) + std::chrono::milliseconds(10 + chips);
    for (size_t i = 0; i < chips * TT_DSV41_CHIP_OWNERS; ++i) {
        const size_t chip = i / TT_DSV41_CHIP_OWNERS;
        const uint32_t coord = step.chips[chip].owners[i % TT_DSV41_CHIP_OWNERS];
        const uint32_t start = wall_clock_at(api, chip, coord, step.chips[chip].mhz, start_at);
        write_tile_bytes(api, chip, coord, TT_DSV41_ENGRAM_GO_ADDR, &start, sizeof(start));
        write_tile_bytes(api, chip, coord, TT_DSV41_ENGRAM_GO_ADDR + 4u, &nonce, sizeof(nonce));
    }
    check_ep32_lead(start_at, "engram lookups");
    // The host's reads of a tile take its NoC's time: none while the step runs.
    std::this_thread::sleep_until(start_at + std::chrono::milliseconds(5));
    const auto deadline = start_at + std::chrono::seconds(2);
    for (size_t chip = 0; chip < chips; ++chip) {
        const uint32_t coord = step.chips[chip].owners[TT_DSV41_ENGRAM_LANDED];
        while (dsv41_engram_stamps(api, chip, coord, at).asker_at !=
               TT_DSV41_ENGRAM_AT_LANDED + TT_DSV41_ENGRAM_MODULES - 1u) {
            if (std::chrono::steady_clock::now() > deadline) {
                throw std::runtime_error("engram lookups: step " + std::to_string(at) +
                                         " did not land:" + dsv41_engram_report(api, step, ports, run, at));
            }
        }
    }
}

// The x sections in the DRAM of every `stride`-th chip at `users` rows a chip against the proxy under `ids`
// (dsv41_engram_section_expected), `what` naming the launch in a mismatch. Returns the bytes compared.
template<typename Ids>
size_t check_dsv41_engram_sections(TtSimApi &api, const Dsv41Step &step, const Dsv41EngramLayout &layout,
                                   uint32_t users, size_t stride, const std::string &what, Ids ids) {
    const uint32_t groups = dsv41_engram_groups(dsv41_shape(users));
    std::atomic<size_t> checked = 0;
    host_parallel((step.chips.size() + stride - 1u) / stride, [&](size_t index) {
        const size_t chip = index * stride;
        const uint32_t block = step.places[chip] / TT_DSV41_BLOCK_CHIPS;
        for (uint32_t i = 0; i < TT_DSV41_ENGRAM_MODULES * groups * TT_DSV41_ENGRAM_LOOKUPS; ++i) {
            const uint32_t lookup = i % TT_DSV41_ENGRAM_LOOKUPS, group = i / TT_DSV41_ENGRAM_LOOKUPS % groups;
            const uint32_t module = i / TT_DSV41_ENGRAM_LOOKUPS / groups;
            const std::vector<uint8_t> want =
                dsv41_engram_section_expected(step, layout, users, block, module, lookup, group, ids);
            std::vector<uint8_t> got(want.size());
            read_tile_bytes(api, chip, dram_endpoint(lookup % TT_BH_DRAM_CHANNELS, 0u).coord,
                            dsv41_engram_x_dram(module, group, lookup), got.data(), got.size());
            const auto [g, w] = std::mismatch(got.begin(), got.end(), want.begin());
            if (g != got.end()) {
                throw std::runtime_error(what + ", chip " + std::to_string(chip) + "'s x section of module " +
                                         std::to_string(module) + " lookup " + std::to_string(lookup) + " group " +
                                         std::to_string(group) + " differs from the proxy at byte " +
                                         std::to_string(g - got.begin()) + " of " + std::to_string(got.size()));
            }
            checked += got.size();
        }
    });
    return checked;
}

// The lookups' stamps over a launch's owners and steps (TtDsv41EngramStamps), ticks from each step's start; a
// server's reads, lay-outs and puts a section.
struct Dsv41EngramTimes {
    std::vector<uint32_t> hashed, sent, served[TT_DSV41_ENGRAM_MODULES], landed[TT_DSV41_ENGRAM_MODULES], read, laid,
        put;

    // A step's stamps of owner `owner` of the chip at `place`.
    void add(const TtDsv41EngramStamps &s, uint32_t owner, uint32_t place) {
        hashed.push_back(s.hashed);
        sent.push_back(s.sent);
        if (owner == TT_DSV41_ENGRAM_LANDED) {
            for (uint32_t m = 0; m < TT_DSV41_ENGRAM_MODULES; ++m) {
                landed[m].push_back(s.landed[m]);
            }
            return;
        }
        if (s.sections == 0u) {
            throw std::runtime_error("engram lookups: a server's step without a section");
        }
        for (uint32_t m = 0; m < TT_DSV41_ENGRAM_MODULES; ++m) {
            if (dsv41_engram_place_lookup(m, place) < TT_DSV41_ENGRAM_LOOKUPS) {
                served[m].push_back(s.served[m]);
            }
        }
        read.push_back(s.read / s.sections);
        laid.push_back(s.laid / s.sections);
        put.push_back(s.put / s.sections);
    }
};

// The median and (the largest) of `ticks` in us.
std::string dsv41_engram_us(std::vector<uint32_t> ticks, double mhz) {
    std::sort(ticks.begin(), ticks.end());
    char text[48];
    std::snprintf(text, sizeof(text), "%.1f (%.1f)", ticks[ticks.size() / 2u] / mhz, ticks.back() / mhz);
    return text;
}

// A launch's stamps as a report's words, `rows` the rows of a server's section.
std::string dsv41_engram_times_text(const Dsv41EngramTimes &times, double mhz, uint32_t rows) {
    const auto us = [&](const std::vector<uint32_t> &ticks) { return dsv41_engram_us(ticks, mhz); };
    return "rows hashed " + us(times.hashed) + ", requests sent " + us(times.sent) +
           ", sections sent by the servers of layer 1's module " + us(times.served[0]) + " and of layer 14's " +
           us(times.served[1]) + ", all in a chip's DRAM " + us(times.landed[0]) + " and " + us(times.landed[1]) +
           "; a server's section of " + std::to_string(rows) + " rows: rows read " + us(times.read) + ", laid out " +
           us(times.laid) + ", pieces put " + us(times.put);
}

// Engram's lookups over the grid without the step (TtDsv41EngramOwnerJob): at `users` rows a chip, `steps` steps
// of every owner's request to every chip, each bucket's server's x sections to the blocks' chips and their landing in
// every chip's DRAM, through the step's pumps, hubs and landers. Every chip's sections of every step against the
// proxy (the ids seeded by the launch, so no earlier launch's bytes pass), and the path's stamps.
void dsv41_engram_lookups(TtSimApi &api, const Dsv41Step &step, const EthPorts &ports, const Dsv41EngramLayout &layout,
                          uint32_t users, uint32_t steps) {
    const Dsv41EngramRun run{ep32_nonce(), users, steps};
    const size_t chips = step.chips.size();
    const Dsv41Links links = plan_dsv41_links(step, ports, run.nonce);
    const std::vector<std::vector<uint32_t>> owners = dsv41_engram_owners(step);
    std::vector<std::vector<uint32_t>> hubs(chips);
    host_parallel(chips, [&](size_t chip) {
        load_dsv41_engram_owners(api, step, layout, run, chip);
        hubs[chip] = load_dsv41_hubs(api, step, links, chip, users, dsv41_image());
    });
    const auto launched = start_dsv41_launch(api, step, links, owners, hubs, "engram lookups");
    size_t checked = 0;
    double check_s = 0;
    for (uint32_t at = 0; at < steps; ++at) {
        run_dsv41_engram_step(api, step, ports, run, launched, at);
        const auto begin = std::chrono::steady_clock::now();
        checked += check_dsv41_engram_sections(
            api, step, layout, users, 1u, "engram lookups: step " + std::to_string(at),
            [&](uint32_t chip, const Dsv41RowHome &home) { return dsv41_engram_run_ids(run, at, chip, home); });
        check_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
    }
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    for (size_t i = 0; i < chips * TT_DSV41_CHIP_OWNERS; ++i) {
        const size_t chip = i / TT_DSV41_CHIP_OWNERS;
        (void)finish_ep32_job(api, chip, owners[chip][i % TT_DSV41_CHIP_OWNERS], run.nonce, deadline, "engram lookups");
    }
    stop_dsv41_links(api, step, hubs, run.nonce, deadline, "engram lookups");
    Dsv41EngramTimes times;
    for (size_t i = 0; i < chips * TT_DSV41_CHIP_OWNERS * steps; ++i) {
        const size_t chip = i / steps / TT_DSV41_CHIP_OWNERS;
        const uint32_t owner = uint32_t(i / steps % TT_DSV41_CHIP_OWNERS);
        times.add(dsv41_engram_stamps(api, chip, owners[chip][owner], uint32_t(i % steps)), owner, step.places[chip]);
    }
    std::printf(
        "engram lookups, %u rows a chip (%u a step, %u lookups), %u steps, median (largest) over the chips and "
        "steps, us from the step's start: %s; every chip's sections of every step match the proxy (%.1f MB "
        "read back in %.1f s)\n",
        users, users * uint32_t(chips), users * uint32_t(chips) * TT_DSV41_ENGRAM_MODULES * TT_DSV41_ENGRAM_LOOKUPS,
        steps,
        dsv41_engram_times_text(times, step.chips[0].mhz, dsv41_engram_group_rows(dsv41_shape(users), 0u)).c_str(),
        double(checked) / 1e6, check_s);
}

// A held id, a state's or a prompt's, as Engram's lookups take it: an image's word (dsv41_image_wire.h) is its
// position's pad token (dsv41_engram_lookup_token), and so is a staged id, an image's row in a launch's lines
// (dsv41_dram_staged_id), as the lookups' askers read one.
uint32_t dsv41_held_lookup_token(uint32_t id) {
    return dsv41_engram_lookup_token(id, dsv41_image_word_is(int32_t(id)) || dsv41_dram_staged_id(id));
}

// The lookups in the step (TT_DSV41_STEP_ENGRAM). The bench's histories: the token `back` + 1 positions before
// the first row of chip `chip`'s user `user`, its line's history (TtDsv41UserLine); in a looped launch's chain the
// chain's line's (dsv41_token_chain_line); under --ids its stream's ids before it (dsv41_ids_token); --state's
// user's, its state's tokens before its step's
// (dsv41_held_lookup_token: the pad token where the state holds an image's row), and before the
// state's first position the pad token, which its prefill's lookups took there (dsv41_pf_lookup_token).
uint32_t dsv41_step_history(uint32_t chip, uint32_t user, uint32_t back) {
    static_assert(TT_DSV41_ENGRAM_COMPRESSED_VOCAB <= TT_DSV41_VOCAB);
    if (const TtDsv41UserLine *chained = dsv41_token_chain_line(chip, user)) {
        return chained->history[back];
    }
    if (dsv41_ids_laid(chip)) {
        return dsv41_ids_token(chip, int32_t(user * dsv41_user_rows) - 1 - int32_t(back));
    }
    if (const Dsv41BenchState *state = dsv41_state_of(chip, user)) {
        const std::vector<uint32_t> &tokens = state->user.tokens;
        return back + 2u > tokens.size() ? TT_DSV41_ENGRAM_PAD_TOKEN
                                         : dsv41_held_lookup_token(tokens[tokens.size() - 2u - back]);
    }
    const Dsv41Drawn drawn = dsv41_drawn(chip, user);
    return dsv41_engram_synthetic_id(4300u, uint32_t(drawn.chip), drawn.user, back);
}

// A row's ids as the step's askers make them at `users` rows a chip: its token's (dsv41_bench_token) and those of its
// user's rows before it, then of the user's history, through the lookups' token map (dsv41_engram_operands'). A staged
// id among them is the pad token's (dsv41_held_lookup_token).
Dsv41EngramIds dsv41_step_engram_ids(uint32_t users, uint32_t chip, const Dsv41RowHome &home) {
    const uint32_t before = home.chip_row % dsv41_user_rows;
    Dsv41EngramIds ids;
    for (uint32_t back = 0; back < TT_DSV41_ENGRAM_NGRAM; ++back) {
        ids[back] = dsv41_engram_operands.map(dsv41_held_lookup_token(
            back <= before ? dsv41_bench_token(chip * users + home.chip_row - back)
                           : dsv41_step_history(chip, home.chip_row / dsv41_user_rows, back - before - 1u)));
    }
    return ids;
}

// The synthetic tables' layout, made once.
const Dsv41EngramLayout &dsv41_step_engram_layout() {
    static const Dsv41EngramLayout layout = dsv41_engram_layout();
    return layout;
}

// What the bench leaves after the synthetic token map in a chip's DRAM.
constexpr std::array<uint32_t, 16> dsv41_token_map_signature = {0x50414D54u, 1u, TT_DSV41_VOCAB,
                                                                TT_DSV41_ENGRAM_COMPRESSED_VOCAB};

// The synthetic token map in every chip's DRAM (dsv41_engram_map_dram), written where its signature or its first or
// last line is not there. Returns the chips written.
size_t dsv41_token_maps(TtSimApi &api, const Dsv41Step &step) {
    constexpr uint32_t line = 16u, signature_addr = dsv41_engram_map_dram(TT_DSV41_VOCAB);
    std::vector<uint32_t> map(TT_DSV41_VOCAB);
    for (uint32_t token = 0; token < TT_DSV41_VOCAB; ++token) {
        map[token] = dsv41_engram_synthetic_map(token);
    }
    const uint32_t coord = dram_endpoint(0u, 0u).coord;
    std::atomic<size_t> written = 0;
    host_parallel(step.chips.size(), [&](size_t chip) {
        std::array<uint32_t, 16> signature, first, last;
        read_tile_bytes(api, chip, coord, signature_addr, signature.data(), sizeof(signature));
        read_tile_bytes(api, chip, coord, dsv41_engram_map_dram(0u), first.data(), sizeof(first));
        read_tile_bytes(api, chip, coord, dsv41_engram_map_dram(TT_DSV41_VOCAB - line), last.data(), sizeof(last));
        if (signature == dsv41_token_map_signature && std::equal(first.begin(), first.end(), map.begin()) &&
            std::equal(last.begin(), last.end(), map.end() - line)) {
            return;
        }
        dsv41_require_synthetic(api, chip, 0u, signature_addr, dsv41_token_map_signature, "token map");
        const std::array<uint32_t, 16> none{};
        write_tile_bytes(api, chip, coord, signature_addr, none.data(), sizeof(none));
        write_tile_bytes(api, chip, coord, dsv41_engram_map_dram(0u), map.data(), map.size() * 4u);
        write_tile_bytes(api, chip, coord, signature_addr, dsv41_token_map_signature.data(),
                         sizeof(dsv41_token_map_signature));
        ++written;
    });
    return written;
}

size_t dsv41_engram_wkv_sections(TtSimApi &api, const Dsv41Step &step);
// Before a step bench's launches with the lookups: the synthetic tables, the synthetic token map and wkv's synthetic
// sections in every chip's DRAM.
void dsv41_step_lookups_setup(TtSimApi &api, const Dsv41Step &step) {
    (void)dsv41_engram_tables(api, step, dsv41_step_engram_layout(), false);
    const size_t maps = dsv41_token_maps(api, step);
    if (maps) {
        std::printf("engram token map: the synthetic map written to %zu chips' DRAM\n", maps);
    }
    const auto begin = std::chrono::steady_clock::now();
    const size_t sections = dsv41_engram_wkv_sections(api, step);
    if (sections) {
        std::printf("engram wkv: the synthetic sections written to %zu chips' DRAM (%.1f s)\n", sections,
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count());
    }
}

// Chip `chip`'s owners' Engram L1 before a launch with the lookups (dsv41_write_engram_owner), with the blocks' chips
// and the park's done counts at zero.
void load_dsv41_step_lookups(TtSimApi &api, const Dsv41Step &step, size_t chip) {
    const std::array<uint32_t, TT_DSV41_ENGRAM_MODULES * TT_DSV41_ENGRAM_MAX_GROUPS * TT_EP32_FLAG_STRIDE / 4u> done{};
    for (const uint32_t coord : step.chips[chip].owners) {
        dsv41_write_engram_owner(api, chip, coord, dsv41_step_engram_layout());
        write_tile_bytes(api, chip, coord, TT_DSV41_ENGRAM_BLOCK_CHIPS_ADDR, step.block_chips.data(),
                         step.block_chips.size());
        write_tile_bytes(api, chip, coord, TT_DSV41_ENGRAM_PARK_DONE_ADDR, done.data(), sizeof(done));
    }
}

// Farm chip `chip`'s server of a launch with the lookups (TtDsv41EngramOwnerJob ask_chips): its owner tile
// TT_DSV41_ENGRAM_SERVER's Engram L1 and its job, a step each of the launch's `verifies` under `nonce`, for the
// block's rows at `users` a chip. Returns the tile.
uint32_t load_dsv41_farm_lookups(TtSimApi &api, const Dsv41Step &step, size_t chip, uint32_t users, uint32_t verifies,
                                 uint32_t nonce) {
    const Dsv41StepChip &c = dsv41_net_chip(step, chip);
    const uint32_t coord = c.owners[TT_DSV41_ENGRAM_SERVER];
    TtDsv41EngramOwnerJob job{};
    job.nonce = nonce;
    job.kind = TT_EP32_KIND_DSV41_ENGRAM_OWNER;
    job.steps = verifies;
    job.users = users;
    job.user_rows = dsv41_user_rows;
    job.bench_wave_rows = dsv41_bench_wave();
    job.asker = uint32_t(chip) * TT_DSV41_CHIP_OWNERS + TT_DSV41_ENGRAM_SERVER;
    job.chip = uint32_t(chip);
    job.chips = uint32_t(dsv41_net_chips(step));
    job.ask_chips = uint32_t(step.chips.size());
    job.place = step.places[chip];
    std::copy(c.owners.begin(), c.owners.end(), job.owner_coord);
    job.pumps = dsv41_pumps(step, chip, nonce);
    std::copy(step.block_chips.begin(), step.block_chips.end(), job.block_chips);
    hold_ep32_worker(api, chip, coord);
    dsv41_write_engram_owner(api, chip, coord, dsv41_step_engram_layout());
    load_ep32_job(api, chip, coord, job);
    return coord;
}

// Zeroes over the x sections of every `stride`-th chip, so that the compare after a launch takes none of an earlier
// launch's bytes: a step's tokens are the same in each.
void dsv41_clear_step_lookups(TtSimApi &api, const Dsv41Step &step, uint32_t users, size_t stride) {
    const uint32_t groups = dsv41_engram_groups(dsv41_shape(users));
    host_parallel((step.chips.size() + stride - 1u) / stride, [&](size_t index) {
        for (uint32_t i = 0; i < TT_DSV41_ENGRAM_MODULES * groups * TT_DSV41_ENGRAM_LOOKUPS; ++i) {
            const uint32_t lookup = i % TT_DSV41_ENGRAM_LOOKUPS, group = i / TT_DSV41_ENGRAM_LOOKUPS % groups;
            const std::vector<uint8_t> zeros(dsv41_shared_x_section_bytes(
                TT_DSV41_ENGRAM_ROW_CHUNKS, dsv41_engram_group_rows(dsv41_shape(users), group) / TT_MVMUL_TILE_DIM));
            write_tile_bytes(api, index * stride, dram_endpoint(lookup % TT_BH_DRAM_CHANNELS, 0u).coord,
                             dsv41_engram_x_dram(i / TT_DSV41_ENGRAM_LOOKUPS / groups, group, lookup), zeros.data(),
                             zeros.size());
        }
    });
}

// The x sections a launch's lookups left in the DRAM of every `stride`-th chip against the proxy. Returns the bytes
// compared.
size_t check_dsv41_step_lookups(TtSimApi &api, const Dsv41Step &step, uint32_t users, size_t stride) {
    const size_t checked = check_dsv41_engram_sections(
        api, step, dsv41_step_engram_layout(), users, stride, "dsv41 step: the lookups",
        [&](uint32_t chip, const Dsv41RowHome &home) { return dsv41_step_engram_ids(users, chip, home); });
    std::printf("dsv41 step: the lookups' x sections of both modules match the proxy on %zu chips (%.1f MB)\n",
                (step.chips.size() + stride - 1u) / stride, double(checked) / 1e6);
    return checked;
}

// The stamps of the last launch's lookups over every owner, us from the launch's start.
void dsv41_step_lookups_report(TtSimApi &api, const Dsv41Step &step, uint32_t users) {
    Dsv41EngramTimes times;
    for (size_t i = 0; i < step.chips.size() * TT_DSV41_CHIP_OWNERS; ++i) {
        const size_t chip = i / TT_DSV41_CHIP_OWNERS;
        const uint32_t owner = uint32_t(i % TT_DSV41_CHIP_OWNERS);
        times.add(dsv41_engram_stamps(api, chip, step.chips[chip].owners[owner], 0u), owner, step.places[chip]);
    }
    std::printf(
        "engram lookups under the step's start, %u rows a chip, median (largest) over the chips, us from the "
        "launch's start: %s\n",
        users,
        dsv41_engram_times_text(times, step.chips[0].mhz, dsv41_engram_group_rows(dsv41_shape(users), 0u)).c_str());
}

// Engram's tables and lookups over the grid.
void dsv41_engram_bench(TtSimApi &api, const EthPorts &ports, const EthGrid &grid, bool refill) {
    const Dsv41Step step = plan_dsv41_step(api, ports, grid, TT_EP32_CHIPS);
    const Dsv41EngramLayout layout = dsv41_engram_layout();
    (void)dsv41_engram_tables(api, step, layout, refill);
    for (const uint32_t users : {4u, 16u, 32u}) {
        dsv41_engram_lookups(api, step, ports, layout, users, 3u);
    }
}

// wkv in the step. The synthetic sections of column job `job` of `module`'s wkv on the chips at block place
// `place`: its K's TT_DSV41_ENGRAM_LOOKUPS sections, a lookup's row each, as dsv41_shared_weights makes a role's, with
// exponents from 112 to 120 so that keys and values come out near the streams' size. The drafter's rings' module
// (TT_DSV41_MEANS_MODULE): stage `job`'s ring matrix, its K's TT_DSV41_MEANS_SECTIONS sections.
std::vector<uint8_t> dsv41_wkv_weights(uint32_t module, uint32_t place, uint32_t job) {
    constexpr uint32_t section = TT_DSV41_ENGRAM_ROW_CHUNKS, bytes = dsv41_shared_w_section_bytes(section);
    constexpr uint32_t exps = section * TT_DSV41_SHARED_TILES * TT_MVMUL_BFP8_TILE_EXP_BYTES;
    const uint32_t sections = module == TT_DSV41_MEANS_MODULE ? TT_DSV41_MEANS_SECTIONS : TT_DSV41_ENGRAM_LOOKUPS;
    Ep32Random random{(uint64_t(4400u + module) << 48) | (uint64_t(place) << 40) | job};
    std::vector<uint8_t> w(size_t(sections) * bytes);
    for (size_t i = 0; i < w.size(); ++i) {
        const uint64_t bits = random();
        const uint8_t datum = uint8_t(bits);
        w[i] = i % bytes < exps ? uint8_t(112u + bits % 9u) : datum == 0x80u ? 0u : datum;
    }
    return w;
}

// A set of the bench's synthetic wkv sections in a chip's DRAM: modules `first` to `last`, each `jobs` column jobs of
// `parts` K parts (dsv41_wkv_weights), part job * parts + q of a module at dram(module, part) on channel part %
// TT_BH_DRAM_CHANNELS, and what the bench leaves after them at a place, in the part past the last module's last.
struct Dsv41WkvSet {
    uint32_t first, last, jobs, parts;
    uint32_t (*dram)(uint32_t module, uint32_t part);
    std::array<uint32_t, 16> (*signature)(uint32_t place);
};
std::array<uint32_t, 16> dsv41_wkv_signature(uint32_t place) {
    return {0x56574B53u, 1u, place, TT_DSV41_ENGRAM_WKV_PARTS, TT_DSV41_ENGRAM_WKV_PART_BYTES};
}

// A set's sections in every chip's DRAM, written where the signature or the first line of the first or of the last
// part is not there. Returns the chips written.
size_t dsv41_wkv_sections(TtSimApi &api, const Dsv41Step &step, const Dsv41WkvSet &set) {
    constexpr uint32_t part_bytes = TT_DSV41_ENGRAM_WKV_PART_BYTES;
    const uint32_t parts = set.jobs * set.parts, signature_addr = set.dram(set.last, parts);
    const uint32_t signature_coord = dram_endpoint(parts % TT_BH_DRAM_CHANNELS, 0u).coord;
    std::atomic<size_t> written = 0;
    host_parallel(step.chips.size(), [&](size_t chip) {
        const uint32_t place = step.places[chip] % TT_DSV41_BLOCK_CHIPS;
        // Whether part `part` of `module` begins with its generator's first line.
        const auto holds = [&](uint32_t module, uint32_t part) {
            const std::vector<uint8_t> w = dsv41_wkv_weights(module, place, part / set.parts);
            std::array<uint8_t, 64> got;
            read_tile_bytes(api, chip, dram_endpoint(part % TT_BH_DRAM_CHANNELS, 0u).coord, set.dram(module, part),
                            got.data(), got.size());
            return std::equal(got.begin(), got.end(), w.begin() + part % set.parts * part_bytes);
        };
        std::array<uint32_t, 16> signature;
        read_tile_bytes(api, chip, signature_coord, signature_addr, signature.data(), sizeof(signature));
        if (signature == set.signature(place) && holds(set.first, 0u) && holds(set.last, parts - 1u)) {
            return;
        }
        dsv41_require_synthetic(api, chip, parts % TT_BH_DRAM_CHANNELS, signature_addr, set.signature(place),
                                "wkv sections");
        const std::array<uint32_t, 16> none{};
        write_tile_bytes(api, chip, signature_coord, signature_addr, none.data(), sizeof(none));
        for (uint32_t i = 0; i < (set.last + 1u - set.first) * set.jobs; ++i) {
            const uint32_t module = set.first + i / set.jobs, job = i % set.jobs;
            const std::vector<uint8_t> w = dsv41_wkv_weights(module, place, job);
            for (uint32_t q = 0; q < set.parts; ++q) {
                const uint32_t part = job * set.parts + q;
                write_tile_bytes(api, chip, dram_endpoint(part % TT_BH_DRAM_CHANNELS, 0u).coord, set.dram(module, part),
                                 w.data() + q * part_bytes, part_bytes);
            }
        }
        const std::array<uint32_t, 16> made = set.signature(place);
        write_tile_bytes(api, chip, signature_coord, signature_addr, made.data(), sizeof(made));
        ++written;
    });
    return written;
}

// Engram's modules' sections (dsv41_engram_wkv_dram).
size_t dsv41_engram_wkv_sections(TtSimApi &api, const Dsv41Step &step) {
    return dsv41_wkv_sections(api, step,
                              {0u, TT_DSV41_ENGRAM_MODULES - 1u, TT_DSV41_WKV_JOBS, TT_DSV41_WKV_PARTS,
                               dsv41_engram_wkv_dram, dsv41_wkv_signature});
}

// A row's 64 columns of a wkv column job from its x (`k_chunks` K chunks of BF16; Engram's a lookup's row a K section)
// against the job's sections `srca`, by the column kernel's proxy.
void dsv41_wkv_job_expected(const Dsv41SrcA &srca, uint32_t k_chunks, const uint16_t *x, uint16_t *columns) {
    const auto words = dsv41_shared_words_expected(srca, k_chunks, x, [](uint32_t c) { return c; });
    for (uint32_t t = 0; t < TT_DSV41_SHARED_TILES; ++t) {
        const std::array<uint16_t, 16> v = dsv41_dst_bf16_row(words.data() + t * 16u);
        std::copy(v.begin(), v.end(), columns + t * 16u);
    }
}

// Engram `module`'s keys and value of rows whose ids are `ids` (a row's compressed id, then those of the positions
// before it) as wkv parks them, [row][place][output][TT_DSV41_SLICE] BF16: each row's x through the lookups' tables,
// a lookup's row a K section, and every place's column jobs through their sections (dsv41_engram_operands') by the
// column kernel's proxy.
std::vector<uint16_t> dsv41_engram_ids_park(uint32_t module, const std::vector<Dsv41EngramIds> &ids) {
    constexpr uint32_t outputs = TT_DSV41_ENGRAM_OUTPUTS, jobs = TT_DSV41_ENGRAM_PARK_JOBS;
    constexpr uint32_t output_jobs = jobs / outputs, row_values = TT_DSV41_BLOCK_CHIPS * outputs * TT_DSV41_SLICE;
    const Dsv41EngramLayout &layout = dsv41_step_engram_layout();
    std::vector<uint16_t> x(ids.size() * TT_DSV41_ENGRAM_K);
    host_parallel(ids.size() * TT_DSV41_ENGRAM_LOOKUPS, [&](size_t n) {
        const size_t i = n / TT_DSV41_ENGRAM_LOOKUPS;
        const uint32_t lookup = uint32_t(n % TT_DSV41_ENGRAM_LOOKUPS);
        uint32_t bucket_rows[TT_DSV41_ENGRAM_LOOKUPS];
        dsv41_engram_rows(layout.hash[module], ids[i], bucket_rows);
        const Dsv41EngramRow t = dsv41_engram_operands.row(module, lookup, bucket_rows[lookup]);
        for (uint32_t v = 0; v < TT_DSV41_ENGRAM_ROW_VALUES; ++v) {
            x[i * TT_DSV41_ENGRAM_K + lookup * TT_DSV41_ENGRAM_ROW_VALUES + v] =
                dsv41_bfp8_value(t[dsv41_engram_row_exponent(v / 16u)], t[dsv41_engram_row_datums(v / 16u) + v % 16u]);
        }
    });
    std::vector<uint16_t> park(ids.size() * row_values);
    host_parallel(TT_DSV41_BLOCK_CHIPS * jobs, [&](size_t n) {
        const uint32_t place = uint32_t(n / jobs), job = uint32_t(n % jobs);
        const std::vector<uint8_t> w = dsv41_engram_operands.wkv(module, place, job);
        const Dsv41SrcA srca = dsv41_shared_srca(w.data(), TT_DSV41_ENGRAM_LOOKUPS, TT_DSV41_ENGRAM_ROW_CHUNKS);
        const size_t at = (place * outputs + job / output_jobs) * TT_DSV41_SLICE + job % output_jobs * 64u;
        for (size_t row = 0; row < ids.size(); ++row) {
            dsv41_wkv_job_expected(srca, TT_DSV41_ENGRAM_K_TILES, x.data() + row * TT_DSV41_ENGRAM_K,
                                   &park[row * row_values + at]);
        }
    });
    return park;
}

// Engram `module`'s keys and value of the global rows `rows` at `users` rows a chip as the launch's wkv parks them,
// [row][place][output][TT_DSV41_SLICE] BF16: each row's x from its ids (dsv41_step_engram_ids) through the
// lookups' tables, a lookup's row a K section, and every place's column jobs through their sections
// (dsv41_engram_operands') by the column kernel's proxy. A module's last is kept, by its rows' ids: the bench's compare
// and the step's proxy take the same rows, and a row's ids move with a head's drafts and a chain's commits.
const std::vector<uint16_t> &dsv41_engram_park_expected(uint32_t module, uint32_t users,
                                                        const std::vector<uint32_t> &rows) {
    struct Kept {
        uint32_t users = 0;
        std::vector<uint32_t> rows;
        std::vector<Dsv41EngramIds> ids;
        std::vector<uint16_t> park;
    };
    static Kept kept[TT_DSV41_ENGRAM_MODULES];
    Kept &k = kept[module];
    std::vector<Dsv41EngramIds> ids(rows.size());
    for (size_t i = 0; i < rows.size(); ++i) {
        Dsv41RowHome home{};
        home.chip_row = rows[i] % users;
        ids[i] = dsv41_step_engram_ids(users, rows[i] / users, home);
    }
    if (k.users == users && k.rows == rows && k.ids == ids) {
        return k.park;
    }
    k.park = dsv41_engram_ids_park(module, ids);
    k.users = users;
    k.rows = rows;
    k.ids = std::move(ids);
    return k.park;
}

// --state's step's row's keys and value of `module` ([place][output][TT_DSV41_SLICE]) in the proxy's park of the
// checked rows `rows`, whose first it is.
std::vector<uint16_t> dsv41_state_park(uint32_t module, uint32_t users, const std::vector<uint32_t> &rows) {
    if (rows.empty() || rows.front() != 0u) {
        throw std::runtime_error("dsv41 step: the state's user's first row is not the first of the rows the chain "
                                 "checked");
    }
    const std::vector<uint16_t> &park = dsv41_engram_park_expected(module, users, rows);
    return {park.begin(), park.begin() + TT_DSV41_BLOCK_CHIPS * TT_DSV41_ENGRAM_OUTPUTS * TT_DSV41_SLICE};
}

// Row `row`'s key of a stream or its value (`output`) on the columns of `place` in the proxy's park.
std::vector<uint16_t> dsv41_engram_park_slice(const std::vector<uint16_t> &park, size_t row, uint32_t output,
                                              uint32_t place) {
    const auto first =
        park.begin() + ((row * TT_DSV41_BLOCK_CHIPS + place) * TT_DSV41_ENGRAM_OUTPUTS + output) * TT_DSV41_SLICE;
    return {first, first + TT_DSV41_SLICE};
}

// The park entries of `module` that hold the rows the step's proxy checks (dsv41_checked_rows of every `stride`-th
// chip): at(row, place, output, d, chip, coord, addr) for checked row `row`'s 64 columns 64 d on of `output` at
// `place`, TT_DSV41_ENGRAM_PARK_ROW_BYTES at `addr` on DRAM `coord` of `chip`. A chip's entries in turn: a host thread
// a chip.
template<typename At>
void dsv41_step_park_entries(const Dsv41Step &step, uint32_t users, uint32_t module, size_t stride, At at) {
    constexpr uint32_t jobs = TT_DSV41_ENGRAM_PARK_JOBS, output_jobs = jobs / TT_DSV41_ENGRAM_OUTPUTS;
    const Dsv41Shape shape = dsv41_shape(users);
    const uint32_t groups = dsv41_engram_groups(shape), rows = dsv41_engram_group_rows(shape, 0u);
    host_parallel(step.chips.size(), [&](size_t chip) {
        const uint32_t block = step.places[chip] / TT_DSV41_BLOCK_CHIPS,
                       place = step.places[chip] % TT_DSV41_BLOCK_CHIPS;
        for (uint32_t n = 0; n < groups * rows * jobs; ++n) {
            const uint32_t group = n / (rows * jobs), r = n / jobs % rows, output = n % jobs / output_jobs;
            const uint32_t d = n % output_jobs, slot = dsv41_engram_park_slot(output, d);
            const Dsv41RowHome home = dsv41_row_home(shape, dsv41_engram_block_row(shape, group, r));
            const size_t owner = step.block_chips[block * TT_DSV41_BLOCK_CHIPS + home.place];
            if (owner % stride) {
                continue;
            }
            at(owner / stride * users + home.chip_row, place, output, d, chip,
               dram_endpoint(slot % bh_dram_channels, 0u).coord,
               dsv41_engram_park(module, group, slot) + r * TT_DSV41_ENGRAM_PARK_ROW_BYTES);
        }
    });
}

// Zeroes over the checked rows' park entries of `module`, so that the compare after a launch takes none of an earlier
// launch's bytes.
void dsv41_clear_step_park(TtSimApi &api, const Dsv41Step &step, uint32_t users, uint32_t module, size_t stride) {
    const std::array<uint8_t, TT_DSV41_ENGRAM_PARK_ROW_BYTES> zeros{};
    dsv41_step_park_entries(step, users, module, stride,
                            [&](size_t, uint32_t, uint32_t, uint32_t, size_t chip, uint32_t coord, uint32_t addr) {
                                write_tile_bytes(api, chip, coord, addr, zeros.data(), zeros.size());
                            });
}

// The checked rows' park entries of `module` as a launch's wkv left them against the proxy
// (dsv41_engram_park_expected). Returns the values compared.
size_t check_dsv41_step_park(TtSimApi &api, const Dsv41Step &step, uint32_t users, uint32_t module, size_t stride) {
    constexpr uint32_t columns = TT_DSV41_ENGRAM_PARK_ROW_BYTES / 2u;
    const auto begin = std::chrono::steady_clock::now();
    const std::vector<uint32_t> rows = dsv41_checked_rows(step.chips.size(), users, stride);
    const std::vector<uint16_t> &park = dsv41_engram_park_expected(module, users, rows);
    const double proxy = std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
    std::atomic<size_t> checked = 0;
    dsv41_step_park_entries(
        step, users, module, stride,
        [&](size_t row, uint32_t place, uint32_t output, uint32_t d, size_t chip, uint32_t coord, uint32_t addr) {
            std::array<uint16_t, columns> got;
            read_tile_bytes(api, chip, coord, addr, got.data(), sizeof(got));
            const std::vector<uint16_t> want = dsv41_engram_park_slice(park, row, output, place);
            const auto [g, w] = std::mismatch(got.begin(), got.end(), want.begin() + d * columns);
            if (g != got.end()) {
                throw std::runtime_error(
                    "dsv41 step: the park, chip " + std::to_string(chip) + "'s columns " + std::to_string(d * columns) +
                    " on of output " + std::to_string(output) + " of module " + std::to_string(module) + " for user " +
                    std::to_string(rows[row]) + " differ from the proxy at column " + std::to_string(g - got.begin()) +
                    ": " + std::to_string(*g) + ", the proxy has " + std::to_string(*w));
            }
            checked += columns;
        });
    std::printf("dsv41 step: module %u's park as the launch's wkv made it matches the proxy for %zu rows on their "
                "blocks' chips (%zu values; the proxy %.1f s, %.1f s in all)\n",
                module, rows.size(), checked.load(), proxy,
                std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count());
    return checked;
}

// A member's wait on a count of the launch past its window's run, as its wkv line's mark names it: its team's casts
// (TT_DSV41_WKV_AT_CASTS) against its cast word, or a summer's wait for a group's park (dsv41_wkv_at_park) against the
// landed owner's done count. Nothing for another mark.
static std::string dsv41_wkv_wait(TtSimApi &api, const Dsv41Step &step, size_t chip, size_t member,
                                  const TtDsv41WkvLine &line) {
    const Dsv41MoePlan &plan = step.chips[chip].plan;
    const uint32_t kind = line.at & TT_DSV41_WKV_AT_KIND;
    const std::string who = " chip " + std::to_string(chip) + " team " + std::to_string(member / plan.team) +
                            " member " + std::to_string(plan.members[member].member) + " (" +
                            worker_name(chip, plan.members[member].coord) + ")";
    if (kind == TT_DSV41_WKV_AT_CASTS) {
        return who + " waits for its team's casts to count " + std::to_string(line.at & ~TT_DSV41_WKV_AT_KIND) +
               ", its cast word holds " + std::to_string(line.cast) + ";";
    }
    if (kind != TT_DSV41_WKV_AT_PARK) {
        return "";
    }
    const uint32_t module = line.at >> 20 & 0xFu, group = line.at >> 16 & 0xFu;
    const uint32_t done = read_u32(api, open_tile_l1(api, chip, step.chips[chip].owners[TT_DSV41_ENGRAM_LANDED],
                                                     dsv41_engram_park_done(module, group)));
    return who + " waits as a summer for module " + std::to_string(module) + " group " + std::to_string(group) +
           "'s park to count " + std::to_string(line.at & 0xFFFFu) + " column jobs, the landed owner's word holds " +
           std::to_string(done) + ";";
}

// The members' wkv lines (TtDsv41WkvLine) for a hang's report: each chip's members whose run is not at rest, a
// caster's casts made and its team's count, a member's casts, words in, taken and sent and where it stands; then the
// members that wait on a count past their window's run (dsv41_wkv_wait). The first 48 of each.
std::string dsv41_wkv_marks(TtSimApi &api, const Dsv41Step &step, uint32_t users) {
    constexpr size_t most = 48;
    std::string text, waits;
    size_t busy = 0, waiting = 0;
    for (size_t chip = 0; chip < step.chips.size(); ++chip) {
        const Dsv41MoePlan &plan = step.chips[chip].plan;
        std::vector<TtDsv41WkvLine> lines(plan.members.size());
        for (size_t i = 0; i < lines.size(); ++i) {
            read_tile_bytes(api, chip, plan.members[i].coord, TT_DSV41_MOE_WKV_LINE_ADDR, &lines[i], sizeof(lines[i]));
            const std::string wait = dsv41_wkv_wait(api, step, chip, i, lines[i]);
            if (!wait.empty() && waiting++ < most) {
                waits += wait;
            }
        }
        for (const Dsv41SharedRole &r : dsv41_shared_roles(plan, users)) {
            if (r.role != TT_DSV41_SHARED_WKV) {
                continue;
            }
            const TtDsv41WkvLine &line = lines[r.at];
            if (line.at >= TT_DSV41_WKV_AT_PARK || busy++ >= most) {
                continue;
            }
            char words[192];
            std::snprintf(words, sizeof(words),
                          " chip %zu team %u member %u (K part %u run %u): casts in %u made %u used %u, words in %u "
                          "taken %u sent %u, at module %u group %u job %u step %u;",
                          chip, r.at / plan.team, plan.members[r.at].member, r.index % TT_DSV41_WKV_PARTS,
                          r.index / TT_DSV41_WKV_PARTS, line.cast, line.made, line.used, line.words, line.taken,
                          line.sent, line.at >> 24, line.at >> 16 & 0xFFu, line.at >> 8 & 0xFFu, line.at & 0xFFu);
            text += words;
        }
    }
    return (busy ? "\n  wkv members not at rest (" + std::to_string(busy) + "):" + text : "") +
           (waiting ? "\n  members waiting on a count of the launch's wkv (" + std::to_string(waiting) + "):" + waits
                    : "");
}

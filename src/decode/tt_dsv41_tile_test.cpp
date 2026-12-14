// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// The tile self-test's host side (TtDsv41TileTestJob): every worker tile of
// the Galaxy against values computed here, never against the tile's own. Included by tt_backend.cpp after
// tt_dsv41.cpp.

#include "fw/ckernel_ops.h"

constexpr uint32_t test_nop = uint32_t(TT_OP_SFPNOP);
constexpr uint32_t test_imm = 0x3FC0u; // 1.5 as BF16
// The chains' weights, as a site's mixes are: positive, below 1.
constexpr uint32_t test_c[4] = {0x3E99A5C3u, 0x3F2B7E15u, 0x3DCD0F3Bu, 0x3F5A1CADu};
constexpr uint32_t test_sets = 64, test_passes = 8, test_patterns = 16;

// An output: 32 lanes the body stores, and a lane's bits by the host's models of the SFPU from the lane's four inputs.
struct TileTestOutput {
    const char *name;
    uint32_t (*value)(const uint32_t *h);
};

// The body so far: its whole chunks, the chunk being written and the outputs stored.
struct TileTestPlan {
    std::vector<uint32_t> body, chunk;
    std::vector<TileTestOutput> outputs;
};

static void test_add(TileTestPlan &plan, std::initializer_list<uint32_t> words) {
    plan.chunk.insert(plan.chunk.end(), words);
}

// Input vector `input` of the set (its Dst rows' even or odd columns) to LReg `lreg`.
static void test_load(TileTestPlan &plan, uint32_t lreg, uint32_t input) {
    test_add(plan, {TT_OP_SFPLOAD(lreg, 3u, 0u, TT_DSV41_TILE_TEST_INPUT_ROW + 2u * input)});
}

static void test_loadi(TileTestPlan &plan, uint32_t lreg, uint32_t bits) {
    test_add(plan, {TT_OP_SFPLOADI(lreg, 8u, bits >> 16), TT_OP_SFPLOADI(lreg, 10u, bits & 0xFFFFu)});
}

// LReg `lreg` stored as the next output.
static void test_store(TileTestPlan &plan, uint32_t lreg, const TileTestOutput &output) {
    test_add(plan, {TT_OP_SFPSTORE(lreg, 3u, 0u, 2u * uint32_t(plan.outputs.size()))});
    plan.outputs.push_back(output);
}

static void test_end_chunk(TileTestPlan &plan) {
    if (plan.chunk.size() > TT_DSV41_TILE_TEST_CHUNK) {
        throw std::runtime_error("tile test: a chunk of " + std::to_string(plan.chunk.size()) + " instructions");
    }
    plan.chunk.resize(TT_DSV41_TILE_TEST_CHUNK, test_nop);
    plan.body.insert(plan.body.end(), plan.chunk.begin(), plan.chunk.end());
    plan.chunk.clear();
}

static uint32_t test_bf16(uint32_t bits) {
    return uint32_t(sfpu_round_bf16_proxy(bits)) << 16;
}
static uint32_t test_min(uint32_t a, uint32_t b) {
    return std::bit_cast<float>(a) < std::bit_cast<float>(b) ? a : b;
}
static uint32_t test_max(uint32_t a, uint32_t b) {
    return test_min(a, b) == a ? b : a;
}
// The weighted chain of the mHC site's kernels over a lane's inputs from input `first` on.
static uint32_t test_chain(const uint32_t *h, uint32_t first) {
    uint32_t x = sfpu_mul_bh(h[first], test_c[0]);
    for (uint32_t i = 1; i < 4u; ++i) {
        x = sfpu_mad_bh(h[(first + i) % 4u], test_c[i], x);
    }
    return test_bf16(x);
}

// The mHC expand's chain (sfpu_mhc_expand) from input `first` on: a product and three multiply-adds of loads against
// weights, rounded to BF16 and stored, each instruction right behind the one whose result it reads.
static void test_expand_chain(TileTestPlan &plan, uint32_t first, const TileTestOutput &output) {
    test_load(plan, 5u, first);
    test_add(plan, {TT_OP_SFPMUL(5u, 0u, 9u, 5u, 0u)});
    for (uint32_t i = 1; i < 4u; ++i) {
        test_load(plan, 6u, (first + i) % 4u);
        test_add(plan, {TT_OP_SFPMAD(6u, i, 5u, 5u, 0u)});
    }
    test_add(plan, {TT_OP_SFP_STOCH_RND(0u, 0u, 5u, 5u, 5u, 1u)});
    test_store(plan, 5u, output);
}

// The body, in the shapes of the kernels that fail on a bad tile and one of each arithmetic instruction: a result is
// read by the next instruction wherever the hardware stalls for it, and no reader of the kind it does not stall for
// (tools/sfpu.py, MAD_RESULT_GAPS) follows a two-cycle result.
TileTestPlan tile_test_plan() {
    TileTestPlan plan;
    for (uint32_t i = 0; i < 4u; ++i) {
        test_loadi(plan, i, test_c[i]);
    }
    test_expand_chain(plan, 0u, {"SFPMUL and SFPMAD chain to BF16, inputs 0 to 3", [](const uint32_t *h) {
                                     return test_chain(h, 0u);
                                 }});
    test_expand_chain(plan, 2u, {"SFPMUL and SFPMAD chain to BF16, inputs 2, 3, 0, 1", [](const uint32_t *h) {
                                     return test_chain(h, 2u);
                                 }});
    test_end_chunk(plan);

    // The mHC collapse's (sfpu_mhc_collapse_half): the weighted chain and the chain of squares together, the first
    // rounded, squared and scaled.
    for (uint32_t i = 0; i < 4u; ++i) {
        test_loadi(plan, 4u + i, test_c[i]);
    }
    test_load(plan, 0u, 0u);
    test_add(plan, {TT_OP_SFPMUL(0u, 4u, 9u, 1u, 0u), TT_OP_SFPMUL(0u, 0u, 9u, 0u, 0u)});
    for (uint32_t i = 1; i < 4u; ++i) {
        test_load(plan, 2u, i);
        test_add(plan, {TT_OP_SFPMAD(2u, 4u + i, 1u, 1u, 0u), TT_OP_SFPMAD(2u, 2u, 0u, 0u, 0u)});
    }
    test_add(plan, {TT_OP_SFP_STOCH_RND(0u, 0u, 1u, 1u, 1u, 1u), TT_OP_SFPMUL(1u, 1u, 9u, 2u, 0u)});
    test_load(plan, 3u, 0u);
    test_add(plan, {TT_OP_SFPMUL(1u, 3u, 9u, 1u, 0u)});
    test_store(plan, 1u, {"SFPMUL of the rounded chain and input 0", [](const uint32_t *h) {
                              return sfpu_mul_bh(test_chain(h, 0u), h[0]);
                          }});
    test_store(plan, 0u, {"SFPMAD chain of squares", [](const uint32_t *h) {
                              uint32_t sum = sfpu_mul_bh(h[0], h[0]);
                              for (uint32_t i = 1; i < 4u; ++i) {
                                  sum = sfpu_mad_bh(h[i], h[i], sum);
                              }
                              return sum;
                          }});
    test_store(plan, 2u, {"SFPMUL, the rounded chain squared", [](const uint32_t *h) {
                              return sfpu_mul_bh(test_chain(h, 0u), test_chain(h, 0u));
                          }});
    test_end_chunk(plan);

    test_load(plan, 0u, 0u);
    test_store(plan, 0u, {"SFPLOAD, SFPSTORE", [](const uint32_t *h) { return h[0]; }});
    test_load(plan, 0u, 0u);
    test_load(plan, 1u, 1u);
    test_add(plan, {TT_OP_SFPMUL(0u, 1u, 9u, 2u, 0u)});
    test_store(plan, 2u, {"SFPMUL, inputs 0 and 1", [](const uint32_t *h) { return sfpu_mul_bh(h[0], h[1]); }});
    test_load(plan, 0u, 2u);
    test_load(plan, 1u, 3u);
    test_add(plan, {TT_OP_SFPMUL(0u, 1u, 9u, 2u, 0u)});
    test_store(plan, 2u, {"SFPMUL, inputs 2 and 3", [](const uint32_t *h) { return sfpu_mul_bh(h[2], h[3]); }});
    test_load(plan, 0u, 1u);
    test_load(plan, 1u, 2u);
    test_add(plan, {TT_OP_SFPADD(10u, 0u, 1u, 2u, 0u)});
    test_store(plan, 2u, {"SFPADD, inputs 1 and 2", [](const uint32_t *h) { return sfpu_add_bh(h[1], h[2]); }});
    test_load(plan, 0u, 3u);
    test_load(plan, 1u, 0u);
    test_add(plan, {TT_OP_SFPADD(10u, 0u, 1u, 2u, 0u)});
    test_store(plan, 2u, {"SFPADD, inputs 3 and 0", [](const uint32_t *h) { return sfpu_add_bh(h[3], h[0]); }});
    for (uint32_t first : {0u, 1u}) {
        for (uint32_t i = 0; i < 3u; ++i) {
            test_load(plan, i, first + i);
        }
        test_add(plan, {TT_OP_SFPMAD(0u, 1u, 2u, 3u, 0u)});
        test_store(plan, 3u,
                   first ? TileTestOutput{"SFPMAD, inputs 1, 2, 3",
                                          [](const uint32_t *h) { return sfpu_mad_bh(h[1], h[2], h[3]); }}
                         : TileTestOutput{"SFPMAD, inputs 0, 1, 2",
                                          [](const uint32_t *h) { return sfpu_mad_bh(h[0], h[1], h[2]); }});
    }
    test_end_chunk(plan);

    test_load(plan, 0u, 0u);
    test_add(plan, {TT_OP_SFPMULI(test_imm, 0u, 0u)});
    test_store(plan, 0u, {"SFPMULI", [](const uint32_t *h) { return sfpu_mul_bh(h[0], test_imm << 16); }});
    test_load(plan, 0u, 1u);
    test_add(plan, {TT_OP_SFPADDI(test_imm, 0u, 0u)});
    test_store(plan, 0u, {"SFPADDI", [](const uint32_t *h) { return sfpu_add_bh(h[1], test_imm << 16); }});
    test_load(plan, 0u, 2u);
    test_add(plan, {TT_OP_SFP_STOCH_RND(0u, 0u, 0u, 0u, 1u, 1u)});
    test_store(plan, 1u, {"SFP_STOCH_RND to BF16", [](const uint32_t *h) { return test_bf16(h[2]); }});
    test_load(plan, 0u, 3u);
    test_add(plan, {TT_OP_SFPMOV(0u, 0u, 1u, 0u)});
    test_store(plan, 1u, {"SFPMOV", [](const uint32_t *h) { return h[3]; }});
    test_load(plan, 0u, 0u);
    test_load(plan, 1u, 1u);
    test_add(plan, {TT_OP_SFPSWAP(0u, 1u, 0u, 1u)});
    test_store(plan, 0u, {"SFPSWAP, the smaller", [](const uint32_t *h) { return test_min(h[0], h[1]); }});
    test_store(plan, 1u, {"SFPSWAP, the larger", [](const uint32_t *h) { return test_max(h[0], h[1]); }});
    test_load(plan, 0u, 3u);
    test_add(plan, {TT_OP_SFPSETSGN(1u, 0u, 1u, 1u)});
    test_store(plan, 1u, {"SFPSETSGN", [](const uint32_t *h) { return h[3] | 0x80000000u; }});
    test_load(plan, 0u, 2u);
    test_add(plan, {TT_OP_SFPARECIP(0u, 0u, 1u, 0u)});
    test_store(plan, 1u, {"SFPARECIP", [](const uint32_t *h) { return sfpu_arecip_bits(h[2]); }});
    test_end_chunk(plan);

    if (plan.outputs.size() > TT_DSV41_TILE_TEST_MAX_OUTPUTS ||
        plan.body.size() > TT_DSV41_TILE_TEST_MAX_CHUNKS * TT_DSV41_TILE_TEST_CHUNK) {
        throw std::runtime_error("tile test: " + std::to_string(plan.outputs.size()) + " outputs, " +
                                 std::to_string(plan.body.size()) + " instructions");
    }
    return plan;
}

// The Dst pass's two chunks: TT_DSV41_TILE_TEST_COPY_ROWS rows' even and odd columns loaded from the lower half and
// stored to the upper, then from the upper to the lower, over all 8 LRegs.
std::vector<uint32_t> tile_test_copy_chunks() {
    std::vector<uint32_t> words;
    for (uint32_t half = 0; half < 2u; ++half) {
        const uint32_t from = half * TT_DSV41_TILE_TEST_HALF_ROWS, to = TT_DSV41_TILE_TEST_HALF_ROWS - from;
        for (uint32_t a = 0; a < TT_DSV41_TILE_TEST_COPY_ROWS; a += 2u) {
            const uint32_t lreg = a / 2u % 8u;
            words.push_back(TT_OP_SFPLOAD(lreg, 3u, 0u, from + a));
            words.push_back(TT_OP_SFPSTORE(lreg, 3u, 0u, to + a));
        }
    }
    return words;
}
static_assert(TT_DSV41_TILE_TEST_COPY_ROWS == TT_DSV41_TILE_TEST_CHUNK, "a load and a store a pair of rows' columns");

// Every worker tile of the Galaxy's `chips` chips at once: the body on each tile's three cores over test_sets sets of
// random inputs, half of mixed exponents and half BF16 values as a site's streams are, then the Dst pass. A line a
// failing core and part (chip, tile, core; the output and its first wrong lane against the host's value, or the first
// Dst word the SFPU loads wrong against its pattern); returns the failing tiles.
size_t dsv41_tile_test(TtSimApi &api, size_t chips) {
    constexpr uint32_t input_addr = TT_EP32_INPUT_ADDR, inputs = TT_DSV41_TILE_TEST_INPUT_BYTES / 4u;
    constexpr uint32_t body_addr = input_addr + test_sets * TT_DSV41_TILE_TEST_INPUT_BYTES;
    constexpr uint32_t expected_addr = body_addr + TT_DSV41_TILE_TEST_MAX_CHUNKS * TT_DSV41_TILE_TEST_CHUNK * 4u;
    constexpr uint32_t copy_addr = expected_addr + test_sets * TT_DSV41_TILE_TEST_MAX_OUTPUTS * 4u;
    constexpr uint32_t pattern_addr = copy_addr + 2u * TT_DSV41_TILE_TEST_CHUNK * 4u;
    constexpr uint32_t stage_addr = TT_EP32_OUTPUT_ADDR;
    constexpr uint32_t result_addr = stage_addr + TT_DSV41_TILE_TEST_HALF_BYTES;
    static_assert(pattern_addr + TT_DSV41_TILE_TEST_HALF_BYTES <= TT_EP32_INPUT_END);
    static const char *const cores[TT_DSV41_TILE_TEST_CORES] = {"BRISC", "TRISC1", "TRISC2"};
    const TileTestPlan plan = tile_test_plan();
    const std::vector<uint32_t> copy = tile_test_copy_chunks();
    const uint32_t outputs = uint32_t(plan.outputs.size());
    std::mt19937 random(7070u);
    Ep32Normal normal(random, 1.0f);
    std::vector<float> in(test_sets * inputs);
    for (size_t i = 0; i < in.size(); ++i) {
        in[i] = i / inputs % 2u ? bf16_to_fp32(fp32_to_bf16(normal())) : std::ldexp(normal(), int(random() % 17u) - 8);
    }
    // A lane's value: [set][output][lane].
    std::vector<uint32_t> expected(test_sets * outputs * 32u), sums(test_sets * outputs);
    for (uint32_t k = 0; k < expected.size(); ++k) {
        const uint32_t set = k / (outputs * 32u), lane = k % 32u;
        uint32_t h[4];
        for (uint32_t v = 0; v < 4u; ++v) {
            h[v] = std::bit_cast<uint32_t>(in[set * inputs + sfpu_lane_value(v, lane)]);
        }
        expected[k] = plan.outputs[k / 32u % outputs].value(h);
        sums[k / 32u] += expected[k];
    }
    std::vector<std::vector<std::string>> lines(chips);
    std::vector<size_t> tiles(chips), failed(chips);
    // A chip's NoC trials (the firmware's TILE_TEST_NOC_TRIALS a tile) whose write was still waiting in its initiator
    // when its count was read, and those the count did not show.
    constexpr uint32_t noc_trials = 16u;
    std::vector<std::array<size_t, 2>> noc(chips);
    host_parallel(chips, [&](size_t chip) {
        const std::vector<TensixWorker> workers = chip_workers(api, chip);
        tiles[chip] = workers.size();
        Ep32Programs programs;
        TtDsv41TileTestResult results[TT_DSV41_TILE_TEST_CORES];
        for (const TensixWorker &worker : workers) {
            hold_ep32_worker(api, chip, worker.coord);
            write_tile_bytes(api, chip, worker.coord, input_addr, in.data(), in.size() * 4u);
            write_tile_bytes(api, chip, worker.coord, body_addr, plan.body.data(), plan.body.size() * 4u);
            write_tile_bytes(api, chip, worker.coord, expected_addr, sums.data(), sums.size() * 4u);
            write_tile_bytes(api, chip, worker.coord, copy_addr, copy.data(), copy.size() * 4u);
            std::memset(results, 0xFF, sizeof(results));
            write_tile_bytes(api, chip, worker.coord, result_addr, results, sizeof(results));
            add_ep32_job(programs, worker.coord,
                         TtDsv41TileTestJob{ep32_nonce(), 0u, TT_EP32_KIND_DSV41_TILE_TEST, test_passes, test_sets,
                                            outputs, uint32_t(plan.body.size()) / TT_DSV41_TILE_TEST_CHUNK,
                                            test_patterns, 7070u, input_addr, body_addr, expected_addr, copy_addr,
                                            pattern_addr, stage_addr, result_addr, 0u});
        }
        try {
            (void)run_ep32_chip(api, chip, programs, tile_clock_mhz(api, chip, workers.front().coord), "tile test");
        } catch (const std::exception &e) {
            lines[chip].push_back("chip " + std::to_string(chip) + ": " + e.what());
            failed[chip] = workers.size();
            return;
        }
        for (const TensixWorker &worker : workers) {
            read_tile_bytes(api, chip, worker.coord, result_addr, results, sizeof(results));
            bool bad = false;
            if (results[0].noc_pending <= noc_trials) {
                noc[chip][0] += results[0].noc_pending;
                noc[chip][1] += results[0].noc_uncounted;
            }
            for (uint32_t core = 0; core < TT_DSV41_TILE_TEST_CORES; ++core) {
                const TtDsv41TileTestResult &r = results[core];
                if (r.outputs == 0u && r.dst_words == 0u) {
                    continue;
                }
                bad = true;
                char line[256];
                const int at = std::snprintf(line, sizeof(line), "chip %zu tile %u,%u %s: ", chip, worker.coord & 63u,
                                             worker.coord >> 6, cores[core]);
                if (r.dst_words != 0u &&
                    r.dst_words <= 2u * test_patterns * TT_DSV41_TILE_TEST_STEPS * TT_DSV41_TILE_TEST_HALF_BYTES / 4u) {
                    std::snprintf(
                        line + at, sizeof(line) - size_t(at),
                        "%u copied words differ, first Dst row %u column %u as the SFPU loads what the %s wrote "
                        "there, step %u: 0x%08x for 0x%08x",
                        r.dst_words, r.dst_row, r.dst_column, r.dst_stored ? "SFPU" : "unpacker", r.dst_step, r.dst_got,
                        r.dst_want);
                    lines[chip].push_back(line);
                }
                if (r.outputs == 0u) {
                    continue;
                }
                const uint32_t *want =
                    r.set < test_sets && r.output < outputs ? &expected[(r.set * outputs + r.output) * 32u] : nullptr;
                const uint32_t lane =
                    want ? uint32_t(std::mismatch(r.lanes, r.lanes + 32u, want).first - r.lanes) : 32u;
                if (lane == 32u) {
                    std::snprintf(line + at, sizeof(line) - size_t(at), "left no result");
                } else {
                    std::snprintf(line + at, sizeof(line) - size_t(at),
                                  "%u outputs differ, first %s, pass %u set %u lane %u: 0x%08x for 0x%08x", r.outputs,
                                  plan.outputs[r.output].name, r.pass, r.set, lane, r.lanes[lane], want[lane]);
                }
                lines[chip].push_back(line);
            }
            failed[chip] += bad ? 1u : 0u;
        }
    });
    for (const std::vector<std::string> &chip_lines : lines) {
        for (const std::string &line : chip_lines) {
            std::printf("%s\n", line.c_str());
        }
    }
    size_t noc_pending = 0, noc_uncounted = 0;
    for (const std::array<size_t, 2> &chip_noc : noc) {
        noc_pending += chip_noc[0];
        noc_uncounted += chip_noc[1];
    }
    const size_t all = std::accumulate(tiles.begin(), tiles.end(), size_t(0)),
                 bad = std::accumulate(failed.begin(), failed.end(), size_t(0));
    std::printf("dsv41 tile test: of %zu writes commanded behind a split write, %zu waited in their initiator, and "
                "their transaction's count of writes not yet out showed nothing of %zu of those while they waited\n",
                all * noc_trials, noc_pending, noc_uncounted);
    std::printf("dsv41 tile test: %zu worker tiles of %zu chips, on %u cores %u outputs of 32 lanes over %u sets, %u "
                "passes, and Dst's 512 rows over %u patterns: %zu tiles fail\n",
                all, chips, TT_DSV41_TILE_TEST_CORES, outputs, test_sets, test_passes, test_patterns, bad);
    return bad;
}

// The float case (TtDsv41TileTestJob float_sets), before the hc mixes' sums move to the column owners' TRISC2 and
// SFPU: every worker tile of the Galaxy's `chips` chips on the prefill image, each core's scalar sums and inverse
// RMSs against the host's model of a core's arithmetic (rv32f_add_value, dsv41_inverse_rms_expected), and the SFPU's
// sums against BRISC's. A line a core that differs; returns the failing tiles. The last line also says in how many
// sums the model leaves IEEE's sum, which is in the sets from zero up alone.
size_t dsv41_tile_test_float(TtSimApi &api, size_t chips) {
    constexpr uint32_t pattern_addr = TT_EP32_INPUT_ADDR, stage_addr = TT_EP32_OUTPUT_ADDR;
    constexpr uint32_t result_addr = stage_addr + TT_DSV41_TILE_TEST_HALF_BYTES;
    constexpr uint32_t sets = 1024u, seed = 7070u, words = TT_DSV41_TILE_TEST_FLOAT_WORDS;
    static const char *const cores[TT_DSV41_TILE_TEST_CORES] = {"BRISC", "TRISC1", "TRISC2"};
    static const char *const kinds[2] = {"values of 8 binades", "values from zero up through the denormals"};
    TtDsv41TileTestFloat want{};
    uint32_t ieee[2] = {}, x = seed;
    for (uint32_t set = 0; set < sets; ++set) {
        const uint32_t tiny = dsv41_tile_test_float_tiny(set);
        uint32_t places[TT_DSV41_BLOCK_CHIPS][words];
        for (auto &place : places) {
            for (uint32_t &word : place) {
                word = dsv41_tile_test_float_term(x, tiny);
            }
        }
        for (uint32_t w = 0; w < words; ++w) {
            float sum = std::bit_cast<float>(places[0][w]), squares = std::fabs(sum), exact = sum;
            for (uint32_t place = 1; place < TT_DSV41_BLOCK_CHIPS; ++place) {
                const float term = std::bit_cast<float>(places[place][w]);
                sum = rv32f_add_value(sum, term);
                squares = rv32f_add_value(squares, std::fabs(term));
                exact += term;
            }
            want.sums[tiny] = dsv41_tile_test_float_hash(want.sums[tiny], std::bit_cast<uint32_t>(sum));
            want.scales[tiny] = dsv41_tile_test_float_hash(
                want.scales[tiny], std::bit_cast<uint32_t>(dsv41_inverse_rms_expected(squares, TT_DSV41_HC_VALUES)));
            ieee[tiny] += std::bit_cast<uint32_t>(sum) != std::bit_cast<uint32_t>(exact);
        }
    }
    std::vector<std::vector<std::string>> lines(chips);
    std::vector<size_t> tiles(chips), failed(chips);
    host_parallel(chips, [&](size_t chip) {
        const std::vector<TensixWorker> workers = chip_workers(api, chip);
        tiles[chip] = workers.size();
        Ep32Programs programs;
        TtDsv41TileTestFloat results[TT_DSV41_TILE_TEST_CORES];
        std::memset(results, 0xFF, sizeof(results));
        for (const TensixWorker &worker : workers) {
            hold_ep32_worker(api, chip, worker.coord);
            write_tile_bytes(api, chip, worker.coord, result_addr, results, sizeof(results));
            TtDsv41TileTestJob job{};
            job.nonce = ep32_nonce();
            job.kind = TT_EP32_KIND_DSV41_TILE_TEST;
            job.seed = seed;
            job.pattern_addr = pattern_addr;
            job.stage_addr = stage_addr;
            job.result_addr = result_addr;
            job.float_sets = sets;
            add_ep32_job(programs, worker.coord, job);
        }
        try {
            (void)run_ep32_chip_on(api, chip, programs, tile_clock_mhz(api, chip, workers.front().coord),
                                   "tile test, float", dsv41_prefill_image());
        } catch (const std::exception &e) {
            lines[chip].push_back("chip " + std::to_string(chip) + ": " + e.what());
            failed[chip] = workers.size();
            return;
        }
        for (const TensixWorker &worker : workers) {
            read_tile_bytes(api, chip, worker.coord, result_addr, results, sizeof(results));
            bool bad = false;
            for (uint32_t core = 0; core < TT_DSV41_TILE_TEST_CORES; ++core) {
                const TtDsv41TileTestFloat &r = results[core];
                char line[256];
                const int at = std::snprintf(line, sizeof(line), "chip %zu tile %u,%u %s: ", chip, worker.coord & 63u,
                                             worker.coord >> 6, cores[core]);
                for (uint32_t k = 0; k < 2u; ++k) {
                    if (r.sums[k] != want.sums[k] || r.scales[k] != want.scales[k]) {
                        bad = true;
                        std::snprintf(line + at, sizeof(line) - size_t(at),
                                      "scalar hashes over %s: sums 0x%08x for 0x%08x, inverse RMSs 0x%08x for 0x%08x",
                                      kinds[k], r.sums[k], want.sums[k], r.scales[k], want.scales[k]);
                        lines[chip].push_back(line);
                    }
                }
                if (r.differ[0] + r.differ[1] != 0u) {
                    bad = true;
                    std::snprintf(line + at, sizeof(line) - size_t(at),
                                  "the SFPU's sums differ from BRISC's in %u of %s and %u of %s, first set %u word "
                                  "%u: 0x%08x for 0x%08x",
                                  r.differ[0], kinds[0], r.differ[1], kinds[1], r.set, r.word, r.got, r.want);
                    lines[chip].push_back(line);
                }
            }
            failed[chip] += bad ? 1u : 0u;
        }
    });
    for (const std::vector<std::string> &chip_lines : lines) {
        for (const std::string &line : chip_lines) {
            std::printf("%s\n", line.c_str());
        }
    }
    const size_t all = std::accumulate(tiles.begin(), tiles.end(), size_t(0)),
                 bad = std::accumulate(failed.begin(), failed.end(), size_t(0));
    std::printf("dsv41 tile test, float: %zu worker tiles of %zu chips, on %u cores %u sums of 8 places in place "
                "order and their inverse RMSs against the host's model of a core by hash, and the SFPU's sums with "
                "rows on lanes against BRISC's: %zu tiles fail; the model leaves IEEE's sum in %u of the %u sums over "
                "%s and in %u of the %u over %s\n",
                all, chips, TT_DSV41_TILE_TEST_CORES, sets * words, bad, ieee[0], sets * words - sets / 8u * words,
                kinds[0], ieee[1], sets / 8u * words, kinds[1]);
    return bad;
}

// The tiles' median of their cycles, a chip's tiles a vector.
static uint32_t test_median(const std::vector<std::vector<uint32_t>> &chips_cycles) {
    std::vector<uint32_t> all;
    for (const std::vector<uint32_t> &cycles : chips_cycles) {
        all.insert(all.end(), cycles.begin(), cycles.end());
    }
    if (all.empty()) {
        throw std::runtime_error("dsv41 tile test: no tile left its cycles");
    }
    std::nth_element(all.begin(), all.begin() + all.size() / 2u, all.end());
    return all[all.size() / 2u];
}

// The dots case (TtDsv41TileTestJob float_sets TT_DSV41_TILE_TEST_DOTS), before a site's hc_fn dots move to tiles of
// their own: every worker tile of the Galaxy's `chips` chips on the prefill image, a bank's dots on the FPU against
// dsv41_hc_dots_expected and a batch of rows' partials on the SFPU against dsv41_hc_row_dots_expected, each by hash.
// A line a tile that differs; returns the failing tiles. The last line has the tiles' median cycles of each form.
size_t dsv41_tile_test_dots(TtSimApi &api, size_t chips) {
    constexpr uint32_t seed = 7070u, passes = 8u, rows = TT_DSV41_HC_DOT_BATCH_ROWS, bank = TT_DSV41_HC_BANK_ROWS;
    constexpr uint32_t slots_addr = TT_EP32_INPUT_ADDR, slots_bytes = TT_DSV41_HC_SLOTS * TT_DSV41_HC_SLOT_BYTES;
    constexpr uint32_t streams_addr = slots_addr + slots_bytes, bank_addr = streams_addr + rows * TT_DSV41_HC_K * 2u;
    constexpr uint32_t stage_addr = bank_addr + bank * TT_DSV41_HC_K * 2u;
    constexpr uint32_t dst_words = bank / 8u * TT_DSV41_HC_FACE_ROWS * 16u;
    // The batch's scratch, then its partials.
    constexpr uint32_t scratch_addr = stage_addr + dst_words * 4u;
    constexpr uint32_t result_addr = scratch_addr + TT_DSV41_HC_DOT_SCRATCH_BYTES + rows * TT_DSV41_HC_PARTIAL_BYTES;
    constexpr uint32_t planes_addr = result_addr + 64u;
    constexpr uint32_t plane_values = TT_DSV41_HC_K_BLOCKS * TT_DSV41_HC_PLANES * TT_DSV41_HC_BLOCK_DATUMS;
    static_assert(sizeof(TtDsv41TileTestDots) <= 64u && planes_addr % 64u == 0u &&
                      planes_addr + plane_values * 2u <= TT_EP32_OUTPUT_END,
                  "the case's operands and results in the benches' inputs and outputs together");
    uint32_t x = seed;
    std::vector<float> slots(slots_bytes / 4u);
    for (float &w : slots) {
        w = std::bit_cast<float>(dsv41_tile_test_float_term(x, false));
    }
    std::vector<uint16_t> streams(rows * TT_DSV41_HC_K), h(bank * TT_DSV41_HC_K), blocks(plane_values);
    for (uint16_t &v : streams) {
        v = dsv41_tile_test_dots_bf16(x);
    }
    for (uint16_t &v : h) {
        v = dsv41_tile_test_dots_bf16(x);
    }
    for (uint32_t i = 0; i < plane_values; ++i) {
        blocks[i] = dsv41_tile_test_dots_plane(x, i / TT_DSV41_HC_BLOCK_DATUMS % TT_DSV41_HC_PLANES);
    }
    TtDsv41TileTestDots want{};
    const std::vector<uint32_t> dst = dsv41_hc_dots_expected(h.data(), blocks, bank, TT_DSV41_HC_PLANES);
    for (uint32_t i = 0; i < dst_words; ++i) {
        want.fpu = dsv41_hc_dots_word_valid(i) ? dsv41_tile_test_float_hash(want.fpu, dst[i]) : want.fpu;
    }
    for (uint32_t r = 0; r < rows; ++r) {
        for (const float partial : dsv41_hc_row_dots_expected(&streams[r * TT_DSV41_HC_K], slots)) {
            want.sums = dsv41_tile_test_float_hash(want.sums, std::bit_cast<uint32_t>(partial));
        }
    }
    std::vector<std::vector<std::string>> lines(chips);
    std::vector<std::vector<uint32_t>> fpu_cycles(chips), sums_cycles(chips);
    std::vector<size_t> tiles(chips), failed(chips);
    std::vector<double> mhz(chips);
    host_parallel(chips, [&](size_t chip) {
        const std::vector<TensixWorker> workers = chip_workers(api, chip);
        tiles[chip] = workers.size();
        mhz[chip] = tile_clock_mhz(api, chip, workers.front().coord);
        Ep32Programs programs;
        TtDsv41TileTestDots result;
        std::memset(&result, 0xFF, sizeof(result));
        for (const TensixWorker &worker : workers) {
            hold_ep32_worker(api, chip, worker.coord);
            write_tile_bytes(api, chip, worker.coord, result_addr, &result, sizeof(result));
            TtDsv41TileTestJob job{};
            job.nonce = ep32_nonce();
            job.kind = TT_EP32_KIND_DSV41_TILE_TEST;
            job.passes = passes;
            job.sets = rows;
            job.seed = seed;
            job.input_addr = slots_addr;
            job.body_addr = streams_addr;
            job.expected_addr = bank_addr;
            job.copy_addr = planes_addr;
            job.pattern_addr = scratch_addr;
            job.stage_addr = stage_addr;
            job.result_addr = result_addr;
            job.float_sets = TT_DSV41_TILE_TEST_DOTS;
            add_ep32_job(programs, worker.coord, job);
        }
        try {
            (void)run_ep32_chip_on(api, chip, programs, mhz[chip], "tile test, dots", dsv41_prefill_image());
        } catch (const std::exception &e) {
            lines[chip].push_back("chip " + std::to_string(chip) + ": " + e.what());
            failed[chip] = workers.size();
            return;
        }
        for (const TensixWorker &worker : workers) {
            read_tile_bytes(api, chip, worker.coord, result_addr, &result, sizeof(result));
            if (result.fpu == want.fpu && result.sums == want.sums) {
                fpu_cycles[chip].push_back(result.fpu_cycles);
                sums_cycles[chip].push_back(result.sums_cycles);
                continue;
            }
            char line[256];
            std::snprintf(line, sizeof(line),
                          "chip %zu tile %u,%u: the FPU's dots' hash 0x%08x for 0x%08x, the SFPU's partials' 0x%08x "
                          "for 0x%08x",
                          chip, worker.coord & 63u, worker.coord >> 6, result.fpu, want.fpu, result.sums, want.sums);
            lines[chip].push_back(line);
            ++failed[chip];
        }
    });
    for (const std::vector<std::string> &chip_lines : lines) {
        for (const std::string &line : chip_lines) {
            std::printf("%s\n", line.c_str());
        }
    }
    const size_t all = std::accumulate(tiles.begin(), tiles.end(), size_t(0)),
                 bad = std::accumulate(failed.begin(), failed.end(), size_t(0));
    std::printf("dsv41 tile test, dots: %zu worker tiles of %zu chips, %u rows' dots on the FPU at %u planes and %u "
                "rows' partials on the SFPU against the host's models by hash: %zu tiles fail\n",
                all, chips, bank, TT_DSV41_HC_PLANES, rows, bad);
    if (bad == all) {
        return bad;
    }
    const uint32_t fpu = test_median(fpu_cycles) / passes, sums = test_median(sums_cycles) / passes;
    std::printf("dsv41 tile test, dots: a passing tile's median, the FPU's %u cycles the %u rows of a site (%.3f us a "
                "row at %.0f MHz), the SFPU's %u cycles the %u rows of a site (%.2f us a row)\n",
                fpu, bank, double(fpu) / bank / mhz[0], mhz[0], sums, rows, double(sums) / rows / mhz[0]);
    return bad;
}

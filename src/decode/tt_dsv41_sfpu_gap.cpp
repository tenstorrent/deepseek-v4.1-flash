// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// The SFPU gap bench's host side (TtDsv41SfpuGapJob): which readers take a
// stale LReg when they follow its producer too closely. Included by tt_backend.cpp after tt_dsv41.cpp.

#include "fw/ckernel_ops.h"

// The bench's LRegs: inputs loaded once a pass and never written, then the producer's destination, a second operand
// a reader may write, a reader's destination and the SFPSWAP producer's other operand, each set again before a body.
constexpr uint32_t gap_h0 = 0, gap_h1 = 1, gap_h2 = 2, gap_d = 3, gap_e = 4, gap_r = 5, gap_p = 6;
constexpr uint32_t gap_junk = TT_DSV41_SFPU_GAP_LOAD_LREG;
constexpr uint32_t gap_ref_nops = 5, gap_max = 3;
constexpr uint32_t gap_nop = uint32_t(TT_OP_SFPNOP);

struct SfpuGapOp {
    const char *name;
    uint32_t word;
};

// Each writes gap_d from the inputs, or in place.
const SfpuGapOp sfpu_gap_producers[] = {
    {"SFPADD", TT_OP_SFPADD(10u, gap_h0, gap_h1, gap_d, 0u)},
    {"SFPMUL", TT_OP_SFPMUL(gap_h0, gap_h1, 9u, gap_d, 0u)},
    {"SFPMAD", TT_OP_SFPMAD(gap_h0, gap_h1, gap_h2, gap_d, 0u)},
    {"SFPADDI", TT_OP_SFPADDI(0x3FC0u, gap_d, 0u)},
    {"SFPMULI", TT_OP_SFPMULI(0x3FC0u, gap_d, 0u)},
    {"SFPSWAP", TT_OP_SFPSWAP(0u, gap_p, gap_d, 1u)},
    {"SFPSHFT2", TT_OP_SFPSHFT2(0u, gap_h0, gap_d, 3u)},
};

const SfpuGapOp sfpu_gap_fillers[] = {
    {"NOP", gap_nop},
    {"MOV", TT_OP_SFPMOV(0u, gap_h0, gap_junk, 0u)},
    {"LOAD", TT_OP_SFPLOAD(gap_junk, 3u, 0u, 0u)},
};

// A reader of gap_d as the operand its name says, and the LReg its effect shows in: stored after it, or for one that
// sets the lane flags, gap_r after a move under them.
struct SfpuGapReader {
    const char *name;
    uint32_t word;
    uint32_t shows;
    bool flags;
};

constexpr uint32_t gap_stores = ~0u;
const SfpuGapReader sfpu_gap_readers[] = {
    {"SFPSWAP vd, mod 1", TT_OP_SFPSWAP(0u, gap_e, gap_d, 1u), gap_d, false},
    {"SFPSWAP vc, mod 1", TT_OP_SFPSWAP(0u, gap_d, gap_e, 1u), gap_e, false},
    {"SFPSWAP vd, mod 9", TT_OP_SFPSWAP(0u, gap_e, gap_d, 9u), gap_d, false},
    {"SFPSETSGN vc, mod 0", TT_OP_SFPSETSGN(0u, gap_d, gap_r, 0u), gap_r, false},
    {"SFPSETSGN vd, mod 0", TT_OP_SFPSETSGN(0u, gap_e, gap_d, 0u), gap_d, false},
    {"SFPSETSGN vc, mod 1", TT_OP_SFPSETSGN(1u, gap_d, gap_r, 1u), gap_r, false},
    {"SFPSHFT2 vc, mod 3", TT_OP_SFPSHFT2(0u, gap_d, gap_r, 3u), gap_r, false},
    {"SFPSHFT2 vc=vd, mod 3", TT_OP_SFPSHFT2(0u, gap_d, gap_d, 3u), gap_d, false},
    {"SFPSHFT vd, mod 1", TT_OP_SFPSHFT(17u, 0u, gap_d, 1u), gap_d, false},
    {"SFPMAD va", TT_OP_SFPMAD(gap_d, gap_h1, gap_h2, gap_r, 0u), gap_r, false},
    {"SFPMAD vb", TT_OP_SFPMAD(gap_h0, gap_d, gap_h2, gap_r, 0u), gap_r, false},
    {"SFPMAD vc", TT_OP_SFPMAD(gap_h0, gap_h1, gap_d, gap_r, 0u), gap_r, false},
    {"SFPADD vb", TT_OP_SFPADD(10u, gap_d, gap_h1, gap_r, 0u), gap_r, false},
    {"SFPADD vc", TT_OP_SFPADD(10u, gap_h0, gap_d, gap_r, 0u), gap_r, false},
    {"SFPMUL va", TT_OP_SFPMUL(gap_d, gap_h1, 9u, gap_r, 0u), gap_r, false},
    {"SFPMUL vb", TT_OP_SFPMUL(gap_h0, gap_d, 9u, gap_r, 0u), gap_r, false},
    {"SFPSTORE", 0u, gap_stores, false},
    {"SFPMOV vc", TT_OP_SFPMOV(0u, gap_d, gap_r, 0u), gap_r, false},
    {"SFPADDI vd", TT_OP_SFPADDI(0x3FC0u, gap_d, 0u), gap_d, false},
    {"SFPARECIP vc", TT_OP_SFPARECIP(0u, gap_d, gap_r, 0u), gap_r, false},
    {"SFP_STOCH_RND vc", TT_OP_SFP_STOCH_RND(0u, 0u, 0u, gap_d, gap_r, 1u), gap_r, false},
    {"SFPXOR vc", TT_OP_SFPXOR(0u, gap_d, gap_r, 0u), gap_r, false},
    {"SFPXOR vd", TT_OP_SFPXOR(0u, gap_e, gap_d, 0u), gap_d, false},
    {"SFPSETCC vc, mod 0", TT_OP_SFPSETCC(0u, gap_d, 0u, 0u), gap_r, true},
    {"SFPSETEXP vc, mod 1", TT_OP_SFPSETEXP(126u, gap_d, gap_r, 1u), gap_r, false},
    {"SFPSETEXP vd, mod 0", TT_OP_SFPSETEXP(0u, gap_e, gap_d, 0u), gap_d, false},
    {"SFPGT vd, mod 1", TT_OP_SFPGT(0u, gap_e, gap_d, 1u), gap_r, true},
    {"SFPGT vc, mod 1", TT_OP_SFPGT(0u, gap_d, gap_e, 1u), gap_r, true},
    {"SFPEXEXP vc, mod 1", TT_OP_SFPEXEXP(0u, gap_d, gap_r, 1u), gap_r, false},
};

using SfpuGapBody = std::array<uint32_t, TT_DSV41_SFPU_GAP_BODY>;

// A body: `producer`, `gap` fillers, the reader, then its effect stored to Dst address `to` (0 the test's, 2 the
// reference's) with no result read within 3 instructions of its write but the reader's of the producer's.
SfpuGapBody sfpu_gap_body(uint32_t producer, uint32_t filler, uint32_t gap, const SfpuGapReader &reader, uint32_t to) {
    std::vector<uint32_t> words{producer};
    words.insert(words.end(), gap, filler);
    if (reader.shows == gap_stores) {
        words.push_back(TT_OP_SFPSTORE(gap_d, 3u, 0u, to));
    } else if (reader.flags) {
        words.insert(words.end(), {reader.word, gap_nop, gap_nop, TT_OP_SFPMOV(0u, gap_h1, gap_r, 0u),
                                   TT_OP_SFPENCC(0u, 0u, 0u, 10u), TT_OP_SFPSTORE(gap_r, 3u, 0u, to)});
    } else {
        words.insert(words.end(), {reader.word, gap_nop, gap_nop, gap_nop, TT_OP_SFPSTORE(reader.shows, 3u, 0u, to)});
    }
    if (words.size() > TT_DSV41_SFPU_GAP_BODY) {
        throw std::runtime_error("sfpu gap: a body of " + std::to_string(words.size()) + " instructions");
    }
    SfpuGapBody body;
    body.fill(gap_nop);
    std::copy(words.begin(), words.end(), body.begin());
    return body;
}

// One launch of a test body against its reference on the worker at `coord`, over fresh random inputs.
TtDsv41SfpuGapResult sfpu_gap_launch(TtSimApi &api, size_t chip, uint32_t coord, double mhz, std::mt19937 &random,
                                     const SfpuGapReader &reader, const SfpuGapBody &test, const SfpuGapBody &ref,
                                     uint32_t issue, uint32_t load, uint32_t passes) {
    constexpr uint32_t input_addr = TT_EP32_INPUT_ADDR, inputs = TT_DSV41_SFPU_GAP_INPUT_BLOCKS * 64u;
    constexpr uint32_t code_addr = input_addr + inputs * 4u;
    constexpr uint32_t stage_addr = TT_EP32_OUTPUT_ADDR;
    constexpr uint32_t result_addr = stage_addr + TT_DSV41_SFPU_GAP_STAGE_BYTES + TT_DSV41_SFPU_GAP_SCRATCH_BYTES;
    Ep32Normal normal(random, 1.0f);
    std::array<float, inputs> in;
    for (float &v : in) {
        v = normal();
    }
    TtDsv41SfpuGapJob job{};
    job.nonce = ep32_nonce();
    job.kind = TT_EP32_KIND_DSV41_SFPU_GAP;
    job.passes = passes;
    job.issue = issue;
    job.load = load;
    job.input_addr = input_addr;
    job.code_addr = code_addr;
    job.stage_addr = stage_addr;
    job.result_addr = result_addr;
    std::fill(std::begin(job.init), std::end(job.init), gap_nop);
    for (uint32_t h = 0; h < 3u; ++h) {
        job.init[h] = TT_OP_SFPLOAD(h, 3u, 0u, TT_DSV41_SFPU_GAP_INPUT_ROW + 2u * h);
    }
    const uint32_t setup[TT_DSV41_SFPU_GAP_SETUP] = {
        TT_OP_SFPMOV(0u, gap_h2, gap_d, 0u),
        TT_OP_SFPMOV(0u, gap_h1, gap_e, 0u),
        TT_OP_SFPMOV(0u, gap_h0, gap_r, 0u),
        TT_OP_SFPMOV(0u, gap_h1, gap_p, 0u),
        reader.flags ? TT_OP_SFPENCC(3u, 0u, 0u, 10u) : gap_nop,
        gap_nop,
    };
    std::copy(std::begin(setup), std::end(setup), job.setup);
    std::copy(test.begin(), test.end(), job.test);
    std::copy(ref.begin(), ref.end(), job.ref);
    hold_ep32_worker(api, chip, coord);
    write_tile_bytes(api, chip, coord, input_addr, in.data(), sizeof(in));
    const TtDsv41SfpuGapResult poison{~0u, ~0u, ~0u, ~0u, ~0u, ~0u};
    write_tile_bytes(api, chip, coord, result_addr, &poison, sizeof(poison));
    (void)run_ep32_job(api, chip, coord, mhz, job, "sfpu gap");
    TtDsv41SfpuGapResult result;
    read_tile_bytes(api, chip, coord, result_addr, &result, sizeof(result));
    if (result.bodies > passes * TT_DSV41_SFPU_GAP_BODIES || result.lanes > result.bodies * 32u) {
        throw std::runtime_error("sfpu gap: the worker left no counts");
    }
    return result;
}

// The sweep on worker `worker` of `chip`: a line for each producer, gap, filler, reader and issue mode of `sweep`'s
// masks with the launches, the bodies run and how many launches, bodies and lanes differed from the reference (the
// producer, gap_ref_nops SFPNOPs, the reader). "shows": the lanes of a pass that differ when the producer is left out,
// what a stale read can show at most.
void dsv41_sfpu_gap_sweep(TtSimApi &api, size_t chip, uint32_t worker, const Dsv41SfpuGapSweep &sweep) {
    const std::vector<TensixWorker> workers = chip_workers(api, chip);
    if (worker >= workers.size()) {
        throw std::runtime_error("sfpu gap: worker " + std::to_string(worker) + " of chip " + std::to_string(chip) +
                                 "'s " + std::to_string(workers.size()));
    }
    const uint32_t coord = workers[worker].coord;
    const double mhz = tile_clock_mhz(api, chip, coord);
    static const char *const issues[] = {"stores", "replay", "ttinsn", "unfused"};
    std::mt19937 random(6868u);
    std::printf("sfpu gap: chip %zu, %s, load 0x%02x, %u launches of %u bodies\n", chip,
                worker_name(chip, coord).c_str(), sweep.load, sweep.launches, sweep.passes * TT_DSV41_SFPU_GAP_BODIES);
    std::printf("%-9s %3s %-6s %-22s %-8s %5s %10s %8s %10s %10s  %s\n", "producer", "gap", "filler", "reader", "issue",
                "runs", "bodies", "bad runs", "bad bodies", "bad lanes", "shows");
    for (uint32_t p = 0; p < std::size(sfpu_gap_producers); ++p) {
        for (uint32_t c = 0; c < std::size(sfpu_gap_readers); ++c) {
            if (!(sweep.producers >> p & 1u) || !(sweep.readers >> c & 1u)) {
                continue;
            }
            const SfpuGapOp &producer = sfpu_gap_producers[p];
            const SfpuGapReader &reader = sfpu_gap_readers[c];
            const SfpuGapBody ref = sfpu_gap_body(producer.word, gap_nop, gap_ref_nops, reader, 2u);
            const SfpuGapBody absent = sfpu_gap_body(gap_nop, gap_nop, 0u, reader, 0u);
            const uint32_t shows =
                sfpu_gap_launch(api, chip, coord, mhz, random, reader, absent, ref, TT_DSV41_SFPU_GAP_REPLAY, 0u, 1u)
                    .lanes;
            for (uint32_t gap = 0; gap <= gap_max; ++gap) {
                for (uint32_t f = 0; f < std::size(sfpu_gap_fillers); ++f) {
                    if (!(sweep.gaps >> gap & 1u) || !(sweep.fillers >> f & 1u) || (gap == 0u && f != 0u)) {
                        continue;
                    }
                    const SfpuGapBody test = sfpu_gap_body(producer.word, sfpu_gap_fillers[f].word, gap, reader, 0u);
                    for (uint32_t issue = 0; issue < std::size(issues); ++issue) {
                        if (!(sweep.issues >> issue & 1u)) {
                            continue;
                        }
                        uint32_t runs = 0, bodies = 0, lanes = 0;
                        TtDsv41SfpuGapResult first{};
                        for (uint32_t launch = 0; launch < sweep.launches; ++launch) {
                            const TtDsv41SfpuGapResult result = sfpu_gap_launch(
                                api, chip, coord, mhz, random, reader, test, ref, issue, sweep.load, sweep.passes);
                            first = lanes == 0u ? result : first;
                            runs += result.lanes ? 1u : 0u;
                            bodies += result.bodies;
                            lanes += result.lanes;
                        }
                        std::printf("%-9s %3u %-6s %-22s %-8s %5u %10u %8u %10u %10u  %u/%u", producer.name, gap,
                                    gap ? sfpu_gap_fillers[f].name : "-", reader.name, issues[issue], sweep.launches,
                                    sweep.launches * sweep.passes * TT_DSV41_SFPU_GAP_BODIES, runs, bodies, lanes,
                                    shows, TT_DSV41_SFPU_GAP_BODIES * 32u);
                        if (lanes) {
                            std::printf("  first: body %u lane %u, 0x%08x for 0x%08x", first.first_body,
                                        first.first_lane, first.got, first.want);
                        }
                        std::printf("\n");
                        std::fflush(stdout);
                    }
                }
            }
        }
    }
}

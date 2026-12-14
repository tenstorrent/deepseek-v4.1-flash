// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// A chain's summers' rows' records on the prefill image (dsv41_sum_record.h): a summer's read-ins and write-backs of
// its visits on its BRISC, the ranks' writers, a gatherer's NCRISC and a hub's lander, and the mixes' writer, a
// column owner's TRISC2, each entered by image from decode's (dsv41_sum_fw.cpp, which includes this file last, and
// dsv41_fw.cpp). Every request to DRAM is on NoC 0 through an endpoint of the row's channel; a summer's are from and
// to 64 B lines, under its own transaction (DSV41_SUM_ID), each batch acknowledged before its L1 is used again.

#include "prefill/dsv41_sum_record.h"

static volatile TtDsv41SumRecordLine &sum_record_line() {
    return *(volatile TtDsv41SumRecordLine *)TT_DSV41_SUM_RECORD_LINE_ADDR;
}

// `cycles` more in the summer's sum of stamp `stamp` (TtDsv41SumRecordStamp).
static void sum_record_stamp(uint32_t stamp, uint32_t cycles) {
    volatile uint32_t &sum = sum_record_line().cycles[stamp];
    sum = sum + cycles;
}

// Summer row i's tail in the stage, and its ranks' flag lines.
static volatile TtDsv41SumRecordTail &sum_record_tail(uint32_t i) {
    return *(volatile TtDsv41SumRecordTail *)(TT_DSV41_SUM_RECORD_STAGE_ADDR + i * sizeof(TtDsv41SumRecordTail));
}
static volatile TtDsv41SumRecordFlags &sum_record_flags(uint32_t i) {
    return *(volatile TtDsv41SumRecordFlags *)(TT_DSV41_SUM_RECORD_FLAGS_STAGE_ADDR +
                                               i * sizeof(TtDsv41SumRecordFlags));
}

// Block row `row`'s record that the site of sequence q reads, by the tile's group (dsv41_sum_record_group_dram).
static uint32_t sum_record_dram(uint32_t q, uint32_t row) {
    return dsv41_sum_record_group_dram(1u << pf_group_shift, q, row);
}

// Block row `row`'s record that holds the ranks of the pass of nonce `nonce` in a launch of nonce `launch`: its FFN
// site's.
static uint32_t sum_record_rank_dram(uint32_t launch, uint32_t nonce, uint32_t row) {
    return sum_record_dram(dsv41_hc_sequence((nonce - launch) & TT_NONCE_COUNT_MASK, TT_DSV41_SITE_FFN), row);
}

// The pairs a summer's records take: one, or two in time through one slot (a launch's one-slot cap,
// dsv41_capped_shape). The record's y has no writer: an earlier pair's y rests in its summer's L1 from its window to
// the next pass's sum (dsv41_sum_shared_early), the summer's rows its own the whole launch, and no read-in lands
// there. Pairs of two slots and summers whose rows change by wave are not held to that.
constexpr bool sum_record_pairs(const Dsv41Shape &s) {
    return s.pairs == 1u || (s.slots == 1u && s.pairs == 2u);
}
static_assert(dsv41_sum_streams(TT_DSV41_SUMMER_ROWS, 0u) <= TT_DSV41_MOE_SUM_SHARED_ADDR &&
                  dsv41_sum_mix(TT_DSV41_SUMMER_ROWS, 0u) <= TT_DSV41_MOE_SUM_SHARED_ADDR &&
                  TT_DSV41_MOE_SUM_SHARED_ADDR + TT_DSV41_SUMMER_ROWS * TT_DSV41_SLICE_BYTES <=
                      dsv41_sum_slot(0u, 0u) &&
                  dsv41_sum_slot(0u, TT_DSV41_TOP_K) <= TT_DSV41_SUM_RECORD_STAGE_ADDR,
              "a read-in's streams, mixes, slices and stages lie clear of the shared expert's y");

// Whether a summer's records run its job: a launch that is a start alone or a loop of such steps (an Engram add's
// park is the host's, or with the lookups the launch's wkv's) and of pairs the records take (sum_record_pairs), the
// block's rows a bank's. An Engram add edits no record: the FFN site's mix it changes between that site's two runs
// is the copy its read-in left in L1. A group's block's rows are a cohort's of a bank.
static bool sum_records_run(const volatile TtDsv41MoeJob &job) {
    return job.sum_index == TT_DSV41_NO_SUMMER ||
           (dsv41_pf_starts(job.step_ends) && sum_record_pairs(dsv41_job_shape) &&
            dsv41_job_shape.block_rows <=
                (pf_group_shift ? TT_DSV41_SUM_RECORD_COHORT_ROWS : TT_DSV41_SUM_RECORD_ROWS));
}

static void sum_record_zero(uint32_t addr, uint32_t bytes) {
    volatile uint32_t *words = (volatile uint32_t *)addr;
    for (uint32_t w = 0; w < bytes / 4u; ++w) {
        words[w] = 0u;
    }
    settle(addr + bytes - 4u);
}

// The summer's line and its rows' mix words cleared, at its launch's start, and with dot members its rows' flags left
// with no sum of squares (hc_dot_squares_none).
static void sum_record_begin() {
    sum_record_zero(TT_DSV41_SUM_RECORD_LINE_ADDR, sizeof(TtDsv41SumRecordLine));
    sum_record_zero(TT_DSV41_SUM_RECORD_MIXED_ADDR, TT_DSV41_SUMMER_ROWS * TT_EP32_FLAG_STRIDE);
    hc_dot_squares_none(TT_DSV41_SUMMER_ROWS);
}

// Block row `row`'s record that the site of sequence q reads: the summer's endpoint of its channel, its address.
struct SumRecord {
    uint32_t coord, dram;
};
static SumRecord sum_record(const volatile TtDsv41MoeJob &job, uint32_t q, uint32_t row) {
    return {tt_bh_dram_coord(dsv41_sum_record_channel(row), job.sum_index % TT_BH_DRAM_ENDPOINTS),
            sum_record_dram(q, row)};
}

// The rule of every writer to the records, before its done words: its writes accepted on its NoC 0 initiator `buf`,
// then acknowledged under their transaction `id`. `idle` runs while they are out and ends the wait by returning
// false; whether they are acknowledged.
template<typename Idle> static bool sum_record_acked_on(uint32_t buf, uint32_t id, Idle idle) {
    noc_wait_accepted(NOC0_BASE, buf);
    while (!noc_idle(NOC0_BASE, id)) {
        if (!idle()) {
            return false;
        }
    }
    return true;
}

// Waits until the summer's writes are acknowledged, running `idle` meanwhile.
template<typename Idle> static void sum_record_acked(Idle idle) {
    (void)sum_record_acked_on(NOC_WRITE_BUF, DSV41_SUM_ID, [&] {
        idle();
        return true;
    });
}

// The summer's rows' streams to their records of site sequence q, acknowledged, then its done word, then the streams
// zeroed in L1: until q's read-in the records alone hold them.
template<typename Idle> static void sum_record_streams_out(const volatile TtDsv41MoeJob &job, uint32_t q, Idle idle) {
    const HcRows s = dsv41_hc_rows(job);
    const uint32_t local = noc_local_coord(NOC0_BASE), began = wall_clock();
    for (uint32_t i = 0; i < s.rows; ++i) {
        const SumRecord at = sum_record(job, q, s.first + i);
        noc_write(NOC0_BASE, local, at.coord, at.dram + TT_DSV41_SUM_RECORD_STREAMS, dsv41_sum_streams(i, 0u),
                  TT_DSV41_SUM_RECORD_STREAMS_BYTES, DSV41_SUM_ID, true);
    }
    sum_record_acked(idle);
    const uint32_t sent = wall_clock();
    volatile TtDsv41SumRecordLine &line = sum_record_line();
    line.outs = line.outs + 1u;
    store_settled((uint32_t)&line.done, dsv41_sum_record_nonce(job.nonce, q));
    // The rows' flags to their dot members, which read the records on them: the call must stay after both the rows'
    // acknowledgement and the done word. Their send and acknowledgement are in the ZEROED stamp.
    hc_dot_flags(job, s, q);
    sum_record_zero(dsv41_sum_streams(0u, 0u), s.rows * TT_DSV41_SUM_RECORD_STREAMS_BYTES);
    sum_record_stamp(TT_DSV41_SUM_RECORD_STREAMS_OUT, sent - began);
    sum_record_stamp(TT_DSV41_SUM_RECORD_ZEROED, wall_clock() - sent);
}

// Summer row i's tail staged for site sequence q of the launch: no mix, q's nonce.
static void sum_record_tail_stage(const volatile TtDsv41MoeJob &job, uint32_t q, uint32_t i) {
    volatile uint32_t *tail = (volatile uint32_t *)&sum_record_tail(i);
    for (uint32_t w = 0; w < sizeof(TtDsv41SumRecordTail) / 4u; ++w) {
        tail[w] = 0u;
    }
    sum_record_tail(i).nonce = dsv41_sum_record_nonce(job.nonce, q);
}

// The summer's rows' staged tails to their records of site sequence q, acknowledged. `began` is when their staging
// began.
template<typename Idle>
static void sum_record_tails_send(const volatile TtDsv41MoeJob &job, uint32_t q, uint32_t began, Idle idle) {
    const HcRows s = dsv41_hc_rows(job);
    const uint32_t local = noc_local_coord(NOC0_BASE);
    settle((uint32_t)&sum_record_tail(s.rows - 1u).nonce);
    for (uint32_t i = 0; i < s.rows; ++i) {
        const SumRecord at = sum_record(job, q, s.first + i);
        noc_write(NOC0_BASE, local, at.coord, at.dram + TT_DSV41_SUM_RECORD_TAIL, (uint32_t)&sum_record_tail(i),
                  sizeof(TtDsv41SumRecordTail), DSV41_SUM_ID, true);
    }
    sum_record_acked(idle);
    sum_record_stamp(TT_DSV41_SUM_RECORD_TAIL_OUT, wall_clock() - began);
}

// After the summer's dots of its slot `seq` (dsv41_hc_take): at a site's last slot nothing more reads the streams
// before that site, and they go to its records.
static void sum_record_dots(const volatile TtDsv41MoeJob &job, ByteRing &r, uint32_t seq) {
    if ((seq + 1u) % TT_DSV41_HC_SLOTS != 0u) {
        return;
    }
    sum_record_streams_out(job, seq / TT_DSV41_HC_SLOTS, [&] { byte_ring_pump(r); });
}

// A row's partials' flag line at `flag`, before it leaves for the row's column owner (dsv41_hc_send): summer row i's
// home word, where the owner's mixer sends the row's mix word.
static void sum_record_home(uint32_t flag, uint32_t i) {
    PHYS_WR32(flag + 4u, dsv41_sum_record_home(noc_local_coord(NOC0_BASE), i));
}

// Whether the summer's rows' mixes of site sequence q are in their records: each row's mix word, its column owner's
// done word, at q's nonce or past it.
static bool sum_record_mixed(const volatile TtDsv41MoeJob &job, uint32_t q) {
    const uint32_t rows = dsv41_hc_rows(job).rows, nonce = dsv41_sum_record_nonce(job.nonce, q);
    FENCE();
    for (uint32_t i = 0; i < rows; ++i) {
        if (tt_nonce_before(PHYS_RD32(TT_DSV41_SUM_RECORD_MIXED_ADDR + i * TT_EP32_FLAG_STRIDE), nonce)) {
            return false;
        }
    }
    return true;
}

// The summer's rows that are rows of the step its job runs: its first (pf_chain_rows). A row past them, one past the
// prompt's end, is routed to no expert: no writer flags a rank of it and its record holds none of the pass.
static uint32_t sum_record_ranked(const volatile TtDsv41MoeJob &job) {
    const HcRows s = dsv41_hc_rows(job);
    return pf_chain_rows(job.nonce, job.step_ends, s.first, s.rows);
}

// A rank's done word in its flag line on its row's summer (dsv41_sum_flag). Where a deal takes a pair
// (pf_deal_shift) the two passes' ranks of one row land in either order, so each pass has a word of its own: the
// pair's first pass the line's first, its second the line's third, each written as 8 B from a source at its own
// offset of a 16 B line (a NoC write lands right from a source at its destination's offset). `later`: the rank is
// of a pair's second pass. Else the line's 16 B at its start, as decode's.
static uint32_t sum_record_done_word(bool later) {
    return later ? 8u : 0u;
}
static uint32_t sum_record_done_bytes() {
    return pf_deal_shift ? 8u : TT_EP32_FLAG_STRIDE;
}
// The done word of the ranks of the pass of nonce `nonce` in a launch of nonce `launch`.
static uint32_t sum_record_done_at(uint32_t launch, uint32_t nonce) {
    return sum_record_done_word(dsv41_pf_deal_later(pf_deal_shift, (nonce - launch) & TT_NONCE_COUNT_MASK));
}

// Waits, reading strips, for the summer's ranked rows' first `ranks` ranks' flags of the layer `nonce`.
static void sum_record_ranks_wait(const volatile TtDsv41MoeJob &job, ByteRing &r, uint32_t ranks, uint32_t nonce) {
    const uint32_t rows = sum_record_ranked(job), word = sum_record_done_at(job.nonce, nonce);
    for (uint32_t row = 0; row < rows; ++row) {
        byte_ring_wait_flags(r, dsv41_sum_flag(row, 0u) + word, ranks, nonce);
    }
}

// Waits, reading strips, until the summer's rows' mixes of site sequence q are in their records.
static void sum_record_mixed_wait(const volatile TtDsv41MoeJob &job, ByteRing &r, uint32_t q) {
    byte_ring_wait_flags(r, TT_DSV41_SUM_RECORD_MIXED_ADDR, dsv41_hc_rows(job).rows,
                         dsv41_sum_record_nonce(job.nonce, q));
}

// After the attention site of pass `pass` (dsv41_sum_attention): the launch's last site has no dots after it, and
// its rows' streams go to the records of the next pass's FFN site there, their tails without a mix. In a group every
// attention site's streams go to the records of the FFN site its pass feeds (dsv41_fed_pass), since the other
// cohort's sites run on the summer's L1 before that site's dots, which read them back (sum_record_streams_in); the
// tails are the mixer's but where no pass of the launch is fed.
static void sum_record_last_out(const volatile TtDsv41MoeJob &job, uint32_t pass) {
    const uint32_t fed = dsv41_fed_pass(pass);
    if (fed < job.passes && pf_group_shift == 0u) {
        return;
    }
    const HcRows s = dsv41_hc_rows(job);
    const uint32_t q = dsv41_hc_sequence(fed, TT_DSV41_SITE_FFN);
    sum_record_streams_out(job, q, [] {});
    if (fed < job.passes) {
        return;
    }
    const uint32_t began = wall_clock();
    for (uint32_t i = 0; i < s.rows; ++i) {
        sum_record_tail_stage(job, q, i);
    }
    sum_record_tails_send(job, q, began, [] {});
}

// Before a group's FFN site's dots (dsv41_hc_take, at its first slot `seq`): the cohort's rows' streams from the
// site's records, where its attention site a group before left them (sum_record_last_out), back to the summer's L1.
// None in a launch of one cohort, whose streams rest in L1 between two sites, nor at a cohort's start's site, which
// no attention site is before.
static void sum_record_streams_in(const volatile TtDsv41MoeJob &job, uint32_t seq) {
    const uint32_t q = seq / TT_DSV41_HC_SLOTS;
    if (pf_group_shift == 0u || seq % TT_DSV41_HC_SLOTS != 0u || q % TT_DSV41_SITES != TT_DSV41_SITE_FFN ||
        q / TT_DSV41_SITES < dsv41_first_units(job.step_ends)) {
        return;
    }
    const HcRows s = dsv41_hc_rows(job);
    const uint32_t local = noc_local_coord(NOC0_BASE), began = wall_clock();
    for (uint32_t i = 0; i < s.rows; ++i) {
        const SumRecord at = sum_record(job, q, s.first + i);
        dsv41_pull(local, at.coord, at.dram + TT_DSV41_SUM_RECORD_STREAMS, dsv41_sum_streams(i, 0u),
                   TT_DSV41_SUM_RECORD_STREAMS_BYTES);
    }
    noc_wait_reads(NOC0_BASE, DSV41_PULL_ID);
    FENCE();
    sum_record_stamp(TT_DSV41_SUM_RECORD_FFN_IN, wall_clock() - began);
}

// A group's summer's rows' shared expert's y (TT_DSV41_MOE_SUM_SHARED_ADDR, as its phase B took it) to their records
// of the FFN site of sequence q, the site of the pass the phase feeds, acknowledged: that pass's sum reads it from
// there (sum_record_in), the other cohort's y lying in the summer's L1 between.
static void sum_record_y_out(const volatile TtDsv41MoeJob &job, uint32_t q) {
    static_assert(TT_DSV41_MOE_SUM_SHARED_ADDR % 64u == 0u && TT_DSV41_SUM_RECORD_Y % 64u == 0u);
    const HcRows s = dsv41_hc_rows(job);
    const uint32_t local = noc_local_coord(NOC0_BASE);
    for (uint32_t i = 0; i < s.rows; ++i) {
        const SumRecord at = sum_record(job, q, s.first + i);
        noc_write(NOC0_BASE, local, at.coord, at.dram + TT_DSV41_SUM_RECORD_Y,
                  TT_DSV41_MOE_SUM_SHARED_ADDR + i * TT_DSV41_SLICE_BYTES, TT_DSV41_SLICE_BYTES, DSV41_SUM_ID, true);
    }
    sum_record_acked([] {});
}

// A read-in that found another nonce, `seen`, than `want` at `rank` (TtDsv41SumRecordLine): the job fails
// TT_EP32_ERROR_PIECE and the summer stops, so that no site runs on another visit's record.
static void sum_record_stop(uint32_t want, uint32_t seen, uint32_t rank) {
    volatile TtDsv41SumRecordLine &line = sum_record_line();
    line.want = want;
    line.rank = rank;
    store_settled((uint32_t)&line.seen, seen);
    ep32_fail(TT_EP32_ERROR_PIECE);
    for (;;) {
    }
}

// The summer's rows' first `ranks` ranks' flag lines, read in to the stage, held to pass `pass`: of its first `ranked`
// rows each rank's nonce the pass's by equality (sum_record_stop), then its routing weight to the second word of the
// rank's flag in L1, where group_sum reads it. A row past them has no rank: each of its `ranks` a weight and a slice
// of zeros, and its sum the shared expert's y.
static void sum_record_weights_in(const volatile TtDsv41MoeJob &job, uint32_t pass, uint32_t ranked, uint32_t ranks) {
    constexpr uint32_t weight = __builtin_offsetof(TtDsv41SumRecordRank, weight);
    const uint32_t nonce = tt_nonce_add(job.nonce, pass), rows = dsv41_hc_rows(job).rows;
    for (uint32_t i = 0; i < ranked * ranks; ++i) {
        const uint32_t row = i / ranks, k = i % ranks;
        const volatile TtDsv41SumRecordRank &rank = sum_record_flags(row).rank[k];
        if (rank.nonce != nonce) {
            sum_record_stop(nonce, rank.nonce, 1u + row * TT_DSV41_TOP_K + k);
        }
        *(volatile uint32_t *)(dsv41_sum_flag(row, k) + weight) = rank.weight;
    }
    for (uint32_t i = ranked * ranks; i < rows * ranks; ++i) {
        *(volatile uint32_t *)(dsv41_sum_flag(i / ranks, i % ranks) + weight) = 0u;
        sum_record_zero(dsv41_sum_slot(i / ranks, i % ranks), TT_DSV41_SLICE_BYTES);
    }
    if (ranks) {
        settle(dsv41_sum_flag(rows - 1u, ranks - 1u) + weight);
    }
}

// After the FFN site's sum of the summer's rows' first `ranks` ranks: each slice's first line zeroed in L1, so that
// a sum runs on the slices its read-in brought.
static void sum_record_ranks_summed(const volatile TtDsv41MoeJob &job, uint32_t ranks) {
    const uint32_t rows = dsv41_hc_rows(job).rows, began = wall_clock();
    for (uint32_t i = 0; i < rows * ranks; ++i) {
        sum_record_zero(dsv41_sum_slot(i / ranks, i % ranks), 64u);
    }
    sum_record_stamp(TT_DSV41_SUM_RECORD_ZEROED, wall_clock() - began);
}

// Under W + N (pf_under), the read-in's words before its read where one is not its site's own: the FFN site of the
// next pass is taken ahead of a phase B there (pf_hc_before_closed), so the summer's done word and its rows' mix words
// may stand at one later site, named here and held by equality as the site's own is. Returns the site's nonce
// `nonce` where each word is its own or its later site's, and else the first word that is neither.
// - A phase B's read (the attention site): the done word and the mix words at the FFN site next in the sequence. That
//   site wrote its own cohort's streams back and its mix went to that cohort's tails: another cohort's records
//   (dsv41_sum_record_group_row), none of this read's.
// - The sum's read (the FFN site): the done word at the FFN site the phase B before it handed its streams on to
//   (sum_record_last_out), the other cohort's again. Its rows' mix words have no later site: its own is the last
//   mixed.
static uint32_t sum_record_held_later(const volatile TtDsv41MoeJob &job, uint32_t pass, uint32_t site, uint32_t rows,
                                      uint32_t nonce) {
    const uint32_t q = dsv41_hc_sequence(pass, site);
    const bool attention = site == TT_DSV41_SITE_ATTENTION;
    // The site a phase B before the sum hands on to; a pass with none before it has no later site.
    const uint32_t handed = pass ? dsv41_hc_sequence(dsv41_fed_pass(pass - 1u), TT_DSV41_SITE_FFN) : q;
    const uint32_t done = attention ? q + 1u : handed, mixed = attention ? q + 1u : q;
    const uint32_t done_later = dsv41_sum_record_nonce(job.nonce, done),
                   mixed_later = dsv41_sum_record_nonce(job.nonce, mixed);
    const uint32_t held = sum_record_line().done;
    if (held != nonce && held != done_later) {
        return held;
    }
    for (uint32_t i = 0; i < rows; ++i) {
        const uint32_t word = PHYS_RD32(TT_DSV41_SUM_RECORD_MIXED_ADDR + i * TT_EP32_FLAG_STRIDE);
        if (word != nonce && word != mixed_later) {
            return word;
        }
    }
    return nonce;
}

// Before site `site` of pass `pass`: the summer's rows' records of that site read in, the streams where a summer
// holds them and each tail's mix through the stage. One read suffices, on two checks, each by equality, the job
// stopped otherwise (sum_record_stop). Before the read, the summer's done word and each row's mix word at the site's
// nonce (under W + N or at the later site's the order rule names, sum_record_held_later): its own streams are
// acknowledged, and no site runs before its mix exists. After it, each tail's nonce: a
// mix word that arrived for a tail that did not is caught where the tail is read.
// With `ranks` (the FFN site's, whose L1 flags show each rank's writer done) each ranked row's first `ranks` ranks'
// slices where a summer holds them and their flag lines through the stage, in the same batch
// (sum_record_weights_in).
static void sum_record_in(const volatile TtDsv41MoeJob &job, uint32_t pass, uint32_t site, uint32_t ranks) {
    const HcRows s = dsv41_hc_rows(job);
    const uint32_t q = dsv41_hc_sequence(pass, site), nonce = dsv41_sum_record_nonce(job.nonce, q);
    const uint32_t local = noc_local_coord(NOC0_BASE), began = wall_clock();
    const uint32_t ranked = ranks ? sum_record_ranked(job) : 0u;
    volatile TtDsv41SumRecordLine &line = sum_record_line();
    store_settled((uint32_t)&line.want, nonce);
    FENCE();
    uint32_t held = line.done;
    for (uint32_t i = 0; i < s.rows && held == nonce; ++i) {
        held = PHYS_RD32(TT_DSV41_SUM_RECORD_MIXED_ADDR + i * TT_EP32_FLAG_STRIDE);
    }
    if (pf_under && held != nonce) {
        held = sum_record_held_later(job, pass, site, s.rows, nonce);
    }
    if (held != nonce) {
        sum_record_stop(nonce, held, TT_DSV41_SUM_RECORD_AT_WORDS);
    }
    for (uint32_t i = 0; i < s.rows; ++i) {
        const SumRecord at = sum_record(job, q, s.first + i);
        dsv41_pull(local, at.coord, at.dram + TT_DSV41_SUM_RECORD_TAIL, (uint32_t)&sum_record_tail(i),
                   sizeof(TtDsv41SumRecordTail));
        dsv41_pull(local, at.coord, at.dram + TT_DSV41_SUM_RECORD_STREAMS, dsv41_sum_streams(i, 0u),
                   TT_DSV41_SUM_RECORD_STREAMS_BYTES);
        // A group's FFN site's y is the record's (sum_record_y_out).
        if (site == TT_DSV41_SITE_FFN && pf_group_shift != 0u) {
            dsv41_pull(local, at.coord, at.dram + TT_DSV41_SUM_RECORD_Y,
                       TT_DSV41_MOE_SUM_SHARED_ADDR + i * TT_DSV41_SLICE_BYTES, TT_DSV41_SLICE_BYTES);
        }
        if (i >= ranked) {
            continue;
        }
        dsv41_pull(local, at.coord, at.dram + TT_DSV41_SUM_RECORD_FLAGS, (uint32_t)&sum_record_flags(i),
                   sizeof(TtDsv41SumRecordFlags));
        for (uint32_t k = 0; k < ranks; ++k) {
            dsv41_pull(local, at.coord, at.dram + dsv41_sum_record_slice(k), dsv41_sum_slot(i, k),
                       TT_DSV41_SLICE_BYTES);
        }
    }
    noc_wait_reads(NOC0_BASE, DSV41_PULL_ID);
    FENCE();
    uint32_t seen = nonce;
    for (uint32_t i = 0; i < s.rows && seen == nonce; ++i) {
        seen = sum_record_tail(i).nonce;
    }
    if (seen != nonce) {
        sum_record_stop(nonce, seen, 0u);
    }
    sum_record_weights_in(job, pass, ranked, ranks);
    for (uint32_t i = 0; i < s.rows; ++i) {
        const volatile uint32_t *staged = (const volatile uint32_t *)&sum_record_tail(i).mix;
        volatile uint32_t *mix = (volatile uint32_t *)dsv41_sum_mix(i, site);
        for (uint32_t w = 0; w < TT_DSV41_MIX_BYTES / 4u; ++w) {
            mix[w] = staged[w];
        }
    }
    settle(dsv41_sum_mix(s.rows - 1u, site) + TT_DSV41_MIX_BYTES - 4u);
    sum_record_stamp(site, wall_clock() - began);
    line.ins = line.ins + 1u;
}

// The ranks' writers. A rank's slice and then its 16 B flag line go to the row's record, acknowledged, and only then
// the rank's flag in its summer's L1, the writer's done word: the summer waits its L1 flags as decode's does and
// holds each rank's nonce in the record to its pass's (sum_record_weights_in). A slice in a gatherer's buffer or a
// land slot and a flag's source lie at offset 0 mod 16, as their places in a record do (dsv41_sum_record_slice,
// dsv41_sum_record_flag), which a write from L1 to DRAM needs.
static_assert(TT_DSV41_MOE_GATHER_ADDR % 16u == 0u && TT_DSV41_GATHER_TOKEN_BYTES % 16u == 0u &&
              TT_DSV41_MOE_ROWS_ADDR % 16u == 0u && TT_DSV41_SLOT_BYTES % 16u == 0u &&
              TT_DSV41_HUB_LAND_ADDR % 16u == 0u && TT_DSV41_PIECE_SLOT_BYTES % 16u == 0u &&
              TT_DSV41_ROW_BYTES % 16u == 0u && TT_DSV41_SLICE_BYTES % 16u == 0u &&
              TT_DSV41_SUM_RECORD_RANKS % 16u == 0u && TT_DSV41_SUM_RECORD_FLAGS % 16u == 0u);

// A member that gathers writes its unit's own-chip slices from its NCRISC, which stands on NoC 1: through NoC 0's
// initiator 3 under a transaction of its own. That initiator is also its BRISC's, for a repack's q pieces
// (DSV41_HIDDEN_BUF), and the two take turns by words: a window's repack waits the NCRISC's sent word of the pass
// before (TT_DSV41_MOE_SENT_ADDR), stored after sum_record_forwarded, and the NCRISC's first forward of a pass
// follows its BRISC's downs-done line, which follows turn 0's whole window. Each core checks the initiator before
// its turn's first command (sum_record_initiator_free).
#define SUM_RECORD_PUSH_BUF DSV41_HIDDEN_BUF
#define SUM_RECORD_PUSH_ID 11u
static_assert(SUM_RECORD_PUSH_ID >= TT_DSV41_MOE_FLIGHT && SUM_RECORD_PUSH_ID != DSV41_SUM_ID &&
                  SUM_RECORD_PUSH_ID != DSV41_HC_CREDIT_ID && SUM_RECORD_PUSH_ID != DSV41_PULL_ID &&
                  SUM_RECORD_PUSH_ID != DSV41_PARK_READ_ID && SUM_RECORD_PUSH_ID != DSV41_REDUCE_ID &&
                  SUM_RECORD_PUSH_ID != DSV41_SHARED_WRITE_ID && SUM_RECORD_PUSH_ID != broadcast_id &&
                  SUM_RECORD_PUSH_ID > DSV41_SHARED_X_ID,
              "a transaction no request of a member's BRISC on NoC 0 holds");

static volatile TtDsv41SumRecordPush &sum_record_push() {
    return *(volatile TtDsv41SumRecordPush *)TT_DSV41_SUM_RECORD_PUSH_ADDR;
}

// A unit's own-chip ranks whose done words wait for their records' acknowledgements: each one's summer, its flag
// there and the slot tail the flag is sent from, and when the last of them was issued.
struct SumRecordOwn {
    uint32_t summer, flag, tail;
};
static SumRecordOwn sum_record_own[TT_DSV41_MOE_SLOTS];
static uint32_t sum_record_owned, sum_record_own_issued;
// The line a unit's own-chip ranks of a pair's second pass send their done word from: that pass's nonce in its third
// word, where the word lands in a flag line (sum_record_done_word). A line a pair, by the pair's parity in the
// launch: a done word of the pair before's last unit may still wait in its initiator when the next pair's first
// unit forwards.
alignas(16) static uint32_t sum_record_later_line[2][4];

// A member's writers' words cleared and its NCRISC's held done words dropped, before its NCRISC starts.
static void sum_record_push_begin() {
    volatile TtDsv41SumRecordPush &push = sum_record_push();
    sum_record_owned = 0u;
    push.waited = 0u;
    push.guard[0] = 0u;
    store_settled((uint32_t)&push.guard[1], 0u);
}

// A core's check, before its first command of a turn on NoC 0's initiator 3, that the turn is its own: the
// initiator's command buffer ready and `acknowledged`, that the other core's requests through it are. Else the job
// fails TT_EP32_ERROR_JOB and the core stops, its guard word marked, so that no command goes over the other's.
// `core` is 0 for the NCRISC, 1 for the BRISC.
static void sum_record_initiator_free(uint32_t core, bool acknowledged) {
    const uint32_t began = wall_clock();
    volatile uint32_t &cycles = sum_record_push().guard[core];
    if (!noc_accepted(NOC0_BASE, SUM_RECORD_PUSH_BUF) || !acknowledged) {
        store_settled((uint32_t)&cycles, cycles | TT_DSV41_SUM_RECORD_REFUSED);
        ep32_fail(TT_EP32_ERROR_JOB);
        for (;;) {
        }
    }
    cycles = cycles + (wall_clock() - began);
}

// Before a repack's q pieces on a member that gathers: its NCRISC's writes through the initiator are acknowledged.
static void sum_record_repack_turn(const volatile TtDsv41MoeJob &job) {
    if (job.gather_half == TT_DSV41_GATHER_NONE) {
        return;
    }
    // The initiator before the count: a write still waiting in its initiator is in no count of its transaction.
    const bool taken = noc_accepted(NOC0_BASE, SUM_RECORD_PUSH_BUF);
    sum_record_initiator_free(1u, taken && noc_idle(NOC0_BASE, SUM_RECORD_PUSH_ID));
}

// A gatherer's own-chip slice (dsv41_forward): block row `row`'s rank `rank` of the pass of nonce `nonce`, the slice
// at `slice` and its flag line the slot tail at `tail`, to the row's record; its done word, to `flag` on `summer`,
// goes once the unit's are acknowledged (sum_record_forwarded). Its BRISC's pieces through the initiator are
// unacknowledged, under a transaction its other initiators share: the command buffer is all a register tells of them.
static void sum_record_forward(const volatile TtDsv41MoeJob &job, uint32_t nonce, bool later, uint32_t row,
                               uint32_t rank, uint32_t summer, uint32_t flag, uint32_t slice, uint32_t tail) {
    if (sum_record_owned == TT_DSV41_MOE_SLOTS) {
        ep32_fail(TT_EP32_ERROR_PIECE);
        return;
    }
    // `nonce` is the unit's pass's; a row of the pass after it (`later`, a pair's second) has that pass's record.
    nonce = tt_nonce_add(nonce, later ? 1u : 0u);
    const uint32_t later_word =
        (uint32_t)&sum_record_later_line[((nonce - job.nonce) & TT_NONCE_COUNT_MASK) >> pf_deal_shift & 1u][2];
    if (later) {
        store_settled(later_word, nonce);
    }
    if (sum_record_owned == 0u) {
        sum_record_initiator_free(0u, true);
    }
    const uint32_t local = noc_local_coord(NOC0_BASE),
                   coord = tt_bh_dram_coord(dsv41_sum_record_channel(row), job.member % TT_BH_DRAM_ENDPOINTS),
                   dram = sum_record_rank_dram(job.nonce, nonce, row);
    noc_write_ctrl_on(NOC0_BASE, SUM_RECORD_PUSH_BUF, NOC_CMD_WR | NOC_CMD_RESP_MARKED, local, coord,
                      dram + dsv41_sum_record_slice(rank), slice, TT_DSV41_SLICE_BYTES, SUM_RECORD_PUSH_ID);
    noc_write_ctrl_on(NOC0_BASE, SUM_RECORD_PUSH_BUF, NOC_CMD_WR | NOC_CMD_RESP_MARKED, local, coord,
                      dram + dsv41_sum_record_flag(rank), tail, sizeof(TtDsv41SumRecordRank), SUM_RECORD_PUSH_ID);
    sum_record_own[sum_record_owned++] = {summer, flag + sum_record_done_word(later), later ? later_word : tail};
    sum_record_own_issued = wall_clock();
}

// After a unit's forward: its own-chip ranks' done words, on NoC 1 as decode's flags, once their records' writes are
// acknowledged. The unit's sent word follows them (dsv41_nc_main).
static void sum_record_forwarded() {
    if (sum_record_owned == 0u) {
        return;
    }
    (void)sum_record_acked_on(SUM_RECORD_PUSH_BUF, SUM_RECORD_PUSH_ID, [] { return true; });
    const uint32_t waited = wall_clock() - sum_record_own_issued;
    volatile TtDsv41SumRecordPush &push = sum_record_push();
    if (waited > push.waited) {
        push.waited = waited;
    }
    for (uint32_t i = 0; i < sum_record_owned; ++i) {
        const SumRecordOwn &own = sum_record_own[i];
        noc_write_reserved_tagged_to(NOC1_BASE, DSV41_GATHER_BUF, own.summer, own.flag, own.tail,
                                     sum_record_done_bytes(), DSV41_GATHER_ID);
    }
    sum_record_owned = 0u;
}

// A hub's lander's column pieces (lander_column's, to the records): a piece's done words are held until its
// transaction is idle, the lander's two NoC 0 write transactions `id` in turn, so that a piece's acknowledgements
// are counted apart from the next piece's and the lander takes its next piece meanwhile.
struct SumRecordHeld {
    uint32_t count, issued;
    uint32_t summer[TT_DSV41_COLUMN_PIECE_ROWS], flag[TT_DSV41_COLUMN_PIECE_ROWS];
};
struct SumRecordLander {
    uint32_t id[2];
    SumRecordHeld held[2];
    uint32_t pieces;
};

static volatile TtDsv41SumRecordLand &sum_record_land() {
    return *(volatile TtDsv41SumRecordLand *)TT_DSV41_SUM_RECORD_LAND_ADDR;
}

// A lander's start: its words cleared, nothing held under its two write transactions `id0` and `id1`.
static SumRecordLander sum_record_land_begin(uint32_t id0, uint32_t id1) {
    sum_record_zero(TT_DSV41_SUM_RECORD_LAND_ADDR, sizeof(TtDsv41SumRecordLand));
    SumRecordLander land;
    land.id[0] = id0;
    land.id[1] = id1;
    land.held[0].count = 0u;
    land.held[1].count = 0u;
    land.pieces = 0u;
    return land;
}

// The done words held under the lander's write transaction k, sent from its stage once the transaction is idle:
// its piece's slices and flag lines are acknowledged. With `wait` it waits for that; else they stay held.
static void sum_record_land_due(SumRecordLander &land, uint32_t local, uint32_t k, bool wait) {
    SumRecordHeld &held = land.held[k];
    if (held.count == 0u || !sum_record_acked_on(NOC_WRITE_BUF, land.id[k], [&] { return wait; })) {
        return;
    }
    volatile TtDsv41SumRecordLand &words = sum_record_land();
    const uint32_t waited = wall_clock() - held.issued;
    if (waited > words.waited) {
        words.waited = waited;
    }
    words.waited_sum = words.waited_sum + waited;
    // A done word at a flag line's third word goes from the stage's third (sum_record_done_word).
    for (uint32_t i = 0; i < held.count; ++i) {
        noc_write_ordered(NOC0_BASE, local, held.summer[i], held.flag[i],
                          (uint32_t)&words.stage[k] + held.flag[i] % TT_EP32_FLAG_STRIDE, sum_record_done_bytes(),
                          land.id[k]);
    }
    held.count = 0u;
}

// The lander's held done words that are due, each transaction's: when it finds its ring empty.
static void sum_record_land_flush(SumRecordLander &land, uint32_t local) {
    for (uint32_t k = 0; k < 2u; ++k) {
        sum_record_land_due(land, local, k, false);
    }
}

// The lander's end: every held done word sent and acknowledged.
static void sum_record_land_end(SumRecordLander &land, uint32_t local) {
    for (uint32_t k = 0; k < 2u; ++k) {
        sum_record_land_due(land, local, k, true);
        noc_wait_done(NOC0_BASE, land.id[k]);
    }
}

// A column piece at `slot`: each row's slice and then its flag line (the layer's nonce and the row's weight of the
// rank, staged in the piece's squares area) to the row's record, under the next of the lander's two transactions;
// their done words are held (sum_record_land_due), the nonce alone from the transaction's stage, which the done
// words before it have left.
static void sum_record_column(const TtDsv41LanderJob &job, SumRecordLander &land, uint32_t local, uint32_t slot) {
    const volatile TtDsv41ColumnHeader &h = *(const volatile TtDsv41ColumnHeader *)(slot + TT_DSV41_PIECE_HEADER_AT);
#if TT_DSV41_LOWLAT
    const uint32_t column_rows = dsv41_job_column_rows(job), block_rows = dsv41_job_block_rows(job),
#else
    const uint32_t column_rows = dsv41_owner_column_rows(job.users), block_rows = dsv41_block_rows(job.users),
#endif
                   count = dsv41_pf_column_rows(h.count), nonce = h.nonce, after = tt_nonce_add(nonce, 1u);
#if TT_DSV41_LOWLAT
    if (count == 0u || count > TT_DSV41_COLUMN_PIECE_ROWS || !dsv41_summers_run(job.summer_count, block_rows) ||
#else
    if (count == 0u || count > TT_DSV41_COLUMN_PIECE_ROWS || !dsv41_summers_run(job.summer_count, job.users) ||
#endif
        block_rows > TT_DSV41_SUM_RECORD_ROWS || (pf_deal_shift == 0u && h.count != count)) {
        ep32_fail(TT_EP32_ERROR_PIECE);
        return;
    }
    const uint32_t k = land.pieces++ % 2u, id = land.id[k];
    volatile TtDsv41SumRecordLand &words = sum_record_land();
    sum_record_land_due(land, local, k ^ 1u, false);
    sum_record_land_due(land, local, k, true);
    noc_wait_accepted(NOC0_BASE, NOC_WRITE_BUF);
    while (!noc_writes_sent(NOC0_BASE, id)) {
    }
    words.stage[k][2] = after;
    store_settled((uint32_t)&words.stage[k], nonce);
    SumRecordHeld &held = land.held[k];
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t named = h.rows[i];
        const uint32_t row = named & low_bits(TT_DSV41_COLUMN_ROW_BITS), rank = named >> TT_DSV41_COLUMN_ROW_BITS;
        if (row >= TT_DSV41_CHIP_OWNERS * column_rows || rank >= TT_DSV41_TOP_K) {
            ep32_fail(TT_EP32_ERROR_PIECE);
            return;
        }
        const uint32_t s = dsv41_row_summer(row, block_rows, job.summer_count);
        const uint32_t flag = slot + TT_DSV41_ROW_BYTES + i * TT_EP32_FLAG_STRIDE;
        // A row of the pass after the header's (a pair's second): that pass's record, nonce and done word.
        const bool later = dsv41_pf_column_later(h.count, i);
        const uint32_t of = later ? after : nonce;
        const uint32_t coord = tt_bh_dram_coord(dsv41_sum_record_channel(row), rank % TT_BH_DRAM_ENDPOINTS),
                       dram = sum_record_rank_dram(job.nonce, of, row);
        PHYS_WR32(flag, of);
        store_settled(flag + 4u, h.weights[i]);
        noc_write(NOC0_BASE, local, coord, dram + dsv41_sum_record_slice(rank), slot + i * TT_DSV41_SLICE_BYTES,
                  TT_DSV41_SLICE_BYTES, id, true);
        noc_write(NOC0_BASE, local, coord, dram + dsv41_sum_record_flag(rank), flag, sizeof(TtDsv41SumRecordRank), id,
                  true);
        held.summer[i] = job.summers[s];
        held.flag[i] = dsv41_sum_flag(row - dsv41_summer_first(s, block_rows, job.summer_count), rank) +
                       sum_record_done_word(later);
    }
    held.count = count;
    held.issued = wall_clock();
    words.pieces = words.pieces + 1u;
}

// The mixes' writers: the column owners' mixers (dsv41_sum_record.h). A mixer stands on NoC 0's initiator 3, decode's
// Engram asker's: free on an owner in a prefill launch without the lookups, and with them the mixer's once the tile's
// lookups are done (TT_DSV41_PF_ENGRAM_TURN_ADDR). Under three transactions of its own: the site's params' read, the
// tails' writes to the records and the rows' mix words.
#define SUM_MIXER_BUF 3u
#define SUM_MIXER_PARAMS_ID 4u
#define SUM_MIXER_TAILS_ID 5u
#define SUM_MIXER_WORDS_ID 6u
// From the owner's code after this file: a pass's layer slot. Its other cores' NoC 0 transactions are held apart
// from the mixer's where they are named (dsv41_fw.cpp, before dsv41_owner).
static uint32_t dsv41_hc_pass_slot(const volatile TtDsv41OwnerJob &job, uint32_t pass);
// Its UNPACRs take TRISC2's ADCs (ContextADC), which its SETADCs set.
constexpr uint32_t sum_mixer_adc = 2u;

static volatile TtDsv41SumMixerLine &sum_mixer_line() {
    return *(volatile TtDsv41SumMixerLine *)TT_DSV41_SUM_MIXER_LINE_ADDR;
}

static void sum_mixer_stamp(uint32_t stamp, uint32_t cycles) {
    volatile uint32_t &sum = sum_mixer_line().cycles[stamp];
    sum = sum + cycles;
}

// Whether the owner's mixer runs its job: with exchanges, a launch that is a start alone or a loop of such steps, as
// its summers' records need (sum_records_run).
static bool sum_mixer_runs(const volatile TtDsv41OwnerJob &job) {
    return job.hc_exchanges == 0u || dsv41_pf_starts(job.step_ends);
}

// The mixer stopped: the job fails TT_EP32_ERROR_JOB, the word of its line at `why` says what it found.
static void sum_mixer_stop(volatile uint32_t &why, uint32_t found) {
    store_settled((uint32_t)&why, found);
    ep32_fail(TT_EP32_ERROR_JOB);
    for (;;) {
    }
}

// The params of site sequence q's mix from the layer tables (dsv41_dram_slot_params_addr), the 64 B lines that hold
// them read whole; where they then lie.
static const volatile TtDsv41MhcParams &sum_mixer_params(const volatile TtDsv41OwnerJob &job, uint32_t local,
                                                         uint32_t q) {
    const uint32_t from = dsv41_dram_slot_params_addr(dsv41_hc_pass_slot(job, q / TT_DSV41_SITES), q % TT_DSV41_SITES),
                   began = wall_clock();
    noc_read_on(NOC0_BASE, SUM_MIXER_BUF, local, job.hc_coord[0], from & ~63u, TT_DSV41_SUM_MIXER_PARAMS_ADDR,
                TT_DSV41_SUM_MIXER_PARAMS_BYTES, SUM_MIXER_PARAMS_ID);
    (void)sum_record_acked_on(SUM_MIXER_BUF, SUM_MIXER_PARAMS_ID, [] { return true; });
    FENCE();
    sum_mixer_stamp(TT_DSV41_SUM_MIXER_PARAMS, wall_clock() - began);
    return *(const volatile TtDsv41MhcParams *)(TT_DSV41_SUM_MIXER_PARAMS_ADDR + from % 64u);
}

// Whether partials piece `piece` (`rows` column rows) of the exchange whose flags show `next` is in the owner's
// table's buffer `buffer`: its own place's rows by their summers' flags, each other place's piece by its lander's.
static bool sum_mixer_piece_in(uint32_t place, uint32_t buffer, uint32_t piece, uint32_t rows, uint32_t next) {
    FENCE();
    for (uint32_t i = 0; i < rows; ++i) {
        if (PHYS_RD32(dsv41_owner_partial_flag(buffer, piece * TT_DSV41_HC_PIECE_ROWS + i)) != next) {
            return false;
        }
    }
    for (uint32_t p = 0; p < TT_DSV41_BLOCK_CHIPS; ++p) {
        if (p != place && PHYS_RD32(dsv41_owner_piece_flag(buffer, piece, p)) != next) {
            return false;
        }
    }
    return true;
}

// Row r of a piece on the mix kernel's lanes (TT_DSV41_MHC_MIX_IN's layout).
constexpr uint32_t sum_mixer_lane(uint32_t r) {
    return r / 8u * 16u + r % 8u * 2u;
}

// Partials piece `piece` of site sequence q, its 8 places' in buffer `buffer`: the places' words summed with rows on
// lanes, the sums packed row by row to the kernel's out blocks and laid from there as the kernel takes them, each
// row's inverse RMS of its squares' sum with them, and the kernel under `params`, its mixes packed.
static void sum_mixer_mix(const volatile TtDsv41MhcParams &params, uint32_t buffer, uint32_t piece) {
    constexpr uint32_t blocks = TT_DSV41_HC_PIECE_ROWS * TT_DSV41_HC_PARTIAL_BYTES / 256u;
    const uint32_t began = wall_clock();
    for (uint32_t place = 0; place < TT_DSV41_BLOCK_CHIPS; ++place) {
        set_base_cfg(L1Base::Unpack0, dsv41_owner_partials(buffer, place, piece * TT_DSV41_HC_PIECE_ROWS));
        unpack_f32_to_dst_blocks<sum_mixer_adc>(0u, blocks, place * hc_place_dst_rows);
        wait_tensix(WAIT_UNPACK0);
    }
    hc_place_sums_math(0u, TT_DSV41_HC_PIECE_ROWS / 2u);
    pack_dst_rows(0u, hc_place_dst_rows, TT_DSV41_SUM_MIXER_OUT_ADDR, 64u);
    FENCE();
    const uint32_t summed = wall_clock();
    const volatile uint32_t *sums = (const volatile uint32_t *)TT_DSV41_SUM_MIXER_OUT_ADDR;
    volatile uint32_t *in = (volatile uint32_t *)TT_DSV41_SUM_MIXER_IN_ADDR;
    for (uint32_t r = 0; r < TT_DSV41_HC_PIECE_ROWS; ++r) {
        const volatile uint32_t *row = sums + r * TT_DSV41_HC_PARTIAL_WORDS;
        const uint32_t lane = sum_mixer_lane(r);
        for (uint32_t w = 0; w < TT_DSV41_HC_SQUARES; ++w) {
            in[w * 64u + lane] = row[w];
        }
        const float squares = std::bit_cast<float>(row[TT_DSV41_HC_SQUARES]);
        in[TT_DSV41_HC_SQUARES * 64u + lane] = std::bit_cast<uint32_t>(dsv41_inverse_rms(squares, TT_DSV41_HC_VALUES));
    }
    settle((uint32_t)&in[TT_DSV41_HC_SQUARES * 64u + sum_mixer_lane(TT_DSV41_HC_PIECE_ROWS - 1u)]);
    const uint32_t laid = wall_clock();
    set_base_cfg(L1Base::Unpack0, TT_DSV41_SUM_MIXER_IN_ADDR);
    unpack_f32_to_dst_blocks<sum_mixer_adc>(0u, TT_DSV41_MHC_MIX_IN, 0u);
    wait_tensix(WAIT_UNPACK0);
    mhc_mix_math(params);
    pack_dst_rows(0u, TT_DSV41_MHC_DOTS * 4u, TT_DSV41_SUM_MIXER_OUT_ADDR, 64u);
    FENCE();
    sum_mixer_stamp(TT_DSV41_SUM_MIXER_SUMS, summed - began);
    sum_mixer_stamp(TT_DSV41_SUM_MIXER_LANES, laid - summed);
    sum_mixer_stamp(TT_DSV41_SUM_MIXER_KERNEL, wall_clock() - laid);
}

constexpr uint32_t sum_mixer_mix_words = TT_DSV41_MIX_BYTES / 4u,
                   sum_mixer_tail_words = sizeof(TtDsv41SumRecordTail) / 4u;

// A site's nonce `nonce` to the mix words' stage, once the site before's words have left it, and to the staged
// tails' last words, zeros before it: a site's tails differ in their mixes alone. No tail is out then: a piece's
// are acknowledged before its mix words go.
static void sum_mixer_site(uint32_t nonce) {
    volatile uint32_t *tails = (volatile uint32_t *)TT_DSV41_SUM_MIXER_TAILS_ADDR;
    noc_wait_accepted(NOC0_BASE, SUM_MIXER_BUF);
    while (!noc_writes_sent(NOC0_BASE, SUM_MIXER_WORDS_ID)) {
    }
    for (uint32_t r = 0; r < TT_DSV41_HC_PIECE_ROWS; ++r) {
        volatile uint32_t *tail = tails + r * sum_mixer_tail_words;
        for (uint32_t w = sum_mixer_mix_words; w + 1u < sum_mixer_tail_words; ++w) {
            tail[w] = 0u;
        }
        tail[sum_mixer_tail_words - 1u] = nonce;
    }
    store_settled(TT_DSV41_SUM_MIXER_STAGE_ADDR, nonce);
}

// A mixed piece's first `rows` rows' mixes from the kernel's out blocks, a block at a time, to their staged tails
// (sum_mixer_site), the tails written to their records of site sequence q, acknowledged; then each row's mix word
// from the stage, to its summer by its home word. The owner's column rows are the block rows from `first` on.
static void sum_mixer_out(const volatile TtDsv41OwnerJob &job, uint32_t local, uint32_t q, uint32_t buffer,
                          uint32_t first, uint32_t piece, uint32_t rows) {
    constexpr uint32_t tail_words = sum_mixer_tail_words;
    const uint32_t began = wall_clock();
    const uint32_t endpoint = job.owner % TT_BH_DRAM_ENDPOINTS;
    const volatile uint32_t *out = (const volatile uint32_t *)TT_DSV41_SUM_MIXER_OUT_ADDR;
    volatile uint32_t *tails = (volatile uint32_t *)TT_DSV41_SUM_MIXER_TAILS_ADDR;
    volatile TtDsv41SumMixerLine &line = sum_mixer_line();
    for (uint32_t w = 0; w < sum_mixer_mix_words; ++w) {
        const volatile uint32_t *block = out + w * 64u;
        for (uint32_t r = 0; r < rows; ++r) {
            tails[r * tail_words + w] = block[sum_mixer_lane(r)];
        }
    }
    settle((uint32_t)&tails[(rows - 1u) * tail_words + sum_mixer_mix_words - 1u]);
    for (uint32_t r = 0; r < rows; ++r) {
        const uint32_t row = first + piece * TT_DSV41_HC_PIECE_ROWS + r;
        noc_write_ctrl_on(NOC0_BASE, SUM_MIXER_BUF, NOC_CMD_WR | NOC_CMD_RESP_MARKED, local,
                          tt_bh_dram_coord(dsv41_sum_record_channel(row), endpoint),
                          sum_record_dram(q, row) + TT_DSV41_SUM_RECORD_TAIL, (uint32_t)(tails + r * tail_words),
                          sizeof(TtDsv41SumRecordTail), SUM_MIXER_TAILS_ID);
    }
    const uint32_t issued = wall_clock();
    (void)sum_record_acked_on(SUM_MIXER_BUF, SUM_MIXER_TAILS_ID, [] { return true; });
    const uint32_t acked = wall_clock();
    for (uint32_t r = 0; r < rows; ++r) {
        const uint32_t home = poll_word(dsv41_owner_partial_flag(buffer, piece * TT_DSV41_HC_PIECE_ROWS + r) + 4u);
        if (home >> 16 >= TT_DSV41_SUMMER_ROWS) {
            sum_mixer_stop(line.home, home | 0x80000000u);
        }
        noc_write_ordered_on(NOC0_BASE, SUM_MIXER_BUF, local, home & 0xFFFFu,
                             TT_DSV41_SUM_RECORD_MIXED_ADDR + (home >> 16) * TT_EP32_FLAG_STRIDE,
                             TT_DSV41_SUM_MIXER_STAGE_ADDR, TT_EP32_FLAG_STRIDE, SUM_MIXER_WORDS_ID);
    }
    sum_mixer_stamp(TT_DSV41_SUM_MIXER_TAILS, issued - began);
    sum_mixer_stamp(TT_DSV41_SUM_MIXER_ACKED, acked - issued);
    sum_mixer_stamp(TT_DSV41_SUM_MIXER_WORDS, wall_clock() - acked);
}

// The passes of the mixer's plan, once it is the launch's: another's stops the mixer.
struct SumMixerPasses {
    uint8_t pass[TT_DSV41_ENGRAM_MODULES];
};
static SumMixerPasses sum_mixer_passes(const volatile TtDsv41OwnerJob &job) {
    const volatile TtDsv41SumMixerPlan &plan = *(const volatile TtDsv41SumMixerPlan *)TT_DSV41_SUM_MIXER_PLAN_ADDR;
    FENCE();
    if (!pf_launch_runs(plan.nonce, job.nonce, job.step_ends)) {
        sum_mixer_line().plan = plan.nonce;
        sum_mixer_stop(sum_mixer_line().refused, TT_DSV41_SUM_MIXER_NO_PLAN);
    }
    SumMixerPasses passes;
    for (uint32_t m = 0; m < TT_DSV41_ENGRAM_MODULES; ++m) {
        passes.pass[m] = plan.engram_pass[m];
    }
    return passes;
}

// The mixer (dsv41_sum_record.h), the owner's TRISC2 from its job's start to its last exchange's mix words'
// acknowledgement. Site sequence q's dots are the summers' exchange e (dsv41_hc_exchange_of, under the plan's
// passes): the exchanges between two sites' are Engram's sums', which it leaves alone.
extern "C" void sum_record_mixer_main() {
    const volatile TtDsv41OwnerJob &job = *(const volatile TtDsv41OwnerJob *)mailbox_pop(MAILBOX_BRISC);
    const uint32_t local = noc_local_coord(NOC0_BASE), place = job.place, exchanges = job.hc_exchanges;
#if TT_DSV41_LOWLAT
    const uint32_t column_rows = dsv41_job_column_rows(job), pieces = dsv41_table_pieces(dsv41_hc_table, column_rows),
#else
    const uint32_t column_rows = dsv41_owner_column_rows(job.chip_users),
                   pieces = dsv41_table_pieces(dsv41_hc_table, column_rows),
#endif
                   first = job.owner % TT_DSV41_CHIP_OWNERS * column_rows;
    volatile TtDsv41SumMixerLine &line = sum_mixer_line();
    sum_record_zero(TT_DSV41_SUM_MIXER_LINE_ADDR, sizeof(TtDsv41SumMixerLine));
    while ((job.step_ends & TT_DSV41_STEP_ENGRAM) && poll_word(TT_DSV41_PF_ENGRAM_TURN_ADDR) != job.nonce) {
    }
    if (!noc_accepted(NOC0_BASE, SUM_MIXER_BUF)) {
        sum_mixer_stop(line.refused, TT_DSV41_SUM_MIXER_BUSY);
    }
    noc_clear_outstanding(NOC0_BASE, SUM_MIXER_PARAMS_ID);
    noc_clear_outstanding(NOC0_BASE, SUM_MIXER_TAILS_ID);
    noc_clear_outstanding(NOC0_BASE, SUM_MIXER_WORDS_ID);
    trisc_thread_init();
    TTI_SFPENCC(0u, 0u, 0u, 10u);
    setup_f32_sfpu<DataFormat::FP32>();
    TTI_SETADCXX(1u, 63u, 0u);
    const SumMixerPasses passes = sum_mixer_passes(job);
    const auto exchange_of = [&](uint32_t q) { return dsv41_hc_exchange_of(passes.pass, q, job.step_ends); };
    line.began = wall_clock();
    for (uint32_t q = dsv41_first_ffn(job.step_ends); exchange_of(q) < exchanges; ++q) {
        const uint32_t e = exchange_of(q), buffer = e % 2u, next = tt_nonce_add(job.nonce, e + 1u);
        const volatile TtDsv41MhcParams &params = sum_mixer_params(job, local, q);
        sum_mixer_site(dsv41_sum_record_nonce(job.nonce, q));
        for (uint32_t mixed = 0; mixed != low_bits(pieces);) {
            for (uint32_t piece = 0; piece < pieces; ++piece) {
                const uint32_t rows = dsv41_table_piece_rows(dsv41_hc_table, column_rows, piece);
                if ((mixed >> piece & 1u) || !sum_mixer_piece_in(place, buffer, piece, rows, next)) {
                    continue;
                }
                const uint32_t began = wall_clock();
                sum_mixer_mix(params, buffer, piece);
                sum_mixer_out(job, local, q, buffer, first, piece, rows);
                const uint32_t cycles = wall_clock() - began;
                if (cycles > line.longest) {
                    line.longest = cycles;
                }
                line.pieces = line.pieces + 1u;
                mixed |= 1u << piece;
            }
        }
    }
    (void)sum_record_acked_on(SUM_MIXER_BUF, SUM_MIXER_WORDS_ID, [] { return true; });
    line.ended = wall_clock();
    mailbox_push(MAILBOX_BRISC, 0u);
}

TT_TRISC_ENTRY(sum_record_mixer_start, sum_record_mixer_main);

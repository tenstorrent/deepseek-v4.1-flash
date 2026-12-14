// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// The records of a chain's summers' block rows on the prefill image:
// what a row keeps between its summer's visits lies in its chip's DRAM, and the
// summer's L1 holds it from a visit's read-in to its write-back. A visit is a site: its rows' records read in, the
// site, the next site's dots of the streams it left, and the write-back for that next site, the streams once its
// last slot is taken.
//
// The next site's mix is not the summer's: the row's column owner on the chip makes it from the 8 places' partials in
// its tables and writes the record's tail (the mixer, below). A record of site q so has two writers, of disjoint
// whole 64 B lines, in either order. Its summer writes the streams, acknowledged, and then stores its done word. The
// owner writes the tail, acknowledged, and then q's nonce to the row's mix word in the summer's L1. Before site q
// reads, the summer holds its done word and each row's mix word to q's nonce, and after the one batch of reads each
// tail's nonce (sum_record_in). The tails of the launch's last site, which no mix follows, are the summer's own,
// after its streams.
#pragma once

#include "decode/dsv41.h"
#include "decode/dsv41_dram.h"
#include "prefill/dsv41_prefill_map.h"

// A record's last lines: the mix of the site that reads the record next, and that site's nonce
// (dsv41_sum_record_nonce) in the record's last word. A mix lies at no 64 B line in a summer's L1 (dsv41_sum_mix),
// where a read from DRAM must land: a tail goes through a stage.
struct TtDsv41SumRecordTail {
    TtDsv41MhcMix mix;
    uint32_t zero[7];
    uint32_t nonce;
};
// A rank's flag line in a record: what the rank's writer sends after its slice, the nonce of the pass whose FFN site
// sums it and the row's routing weight of the rank (a slot tail's first words), which that site reads from here. A
// row's lines are a pair of 64 B lines, read in through the stage with its tail.
struct TtDsv41SumRecordRank {
    uint32_t nonce;
    uint32_t weight;
    uint32_t rest[2];
};
struct TtDsv41SumRecordFlags {
    TtDsv41SumRecordRank rank[TT_DSV41_TOP_K];
    uint32_t zero[8];
};
// A record (TT_DSV41_SUM_RECORD_BYTES): the row's streams as a summer holds them (dsv41_sum_streams), the shared
// expert's y (laid, no writer yet), the ranks' slices (BF16, as a summer's dsv41_sum_slot holds one) and their flag
// lines, and its tail.
#define TT_DSV41_SUM_RECORD_STREAMS 0u
#define TT_DSV41_SUM_RECORD_STREAMS_BYTES (TT_DSV41_SITE_CHUNKS * TT_DSV41_MHC_STREAMS * TT_DSV41_MHC_COLS * 2u)
#define TT_DSV41_SUM_RECORD_Y (TT_DSV41_SUM_RECORD_STREAMS + TT_DSV41_SUM_RECORD_STREAMS_BYTES)
#define TT_DSV41_SUM_RECORD_RANKS (TT_DSV41_SUM_RECORD_Y + TT_DSV41_SLICE_BYTES)
#define TT_DSV41_SUM_RECORD_FLAGS (TT_DSV41_SUM_RECORD_RANKS + TT_DSV41_TOP_K * TT_DSV41_SLICE_BYTES)
#define TT_DSV41_SUM_RECORD_TAIL (TT_DSV41_SUM_RECORD_BYTES - uint32_t(sizeof(TtDsv41SumRecordTail)))
constexpr uint32_t dsv41_sum_record_slice(uint32_t rank) {
    return TT_DSV41_SUM_RECORD_RANKS + rank * TT_DSV41_SLICE_BYTES;
}
constexpr uint32_t dsv41_sum_record_flag(uint32_t rank) {
    return TT_DSV41_SUM_RECORD_FLAGS + rank * uint32_t(sizeof(TtDsv41SumRecordRank));
}
static_assert(sizeof(TtDsv41SumRecordTail) == 128u &&
                  __builtin_offsetof(TtDsv41SumRecordTail, nonce) + 4u == sizeof(TtDsv41SumRecordTail) &&
                  TT_DSV41_SUM_RECORD_STREAMS_BYTES == dsv41_sum_streams(1u, 0u) - dsv41_sum_streams(0u, 0u) &&
                  TT_DSV41_SUM_RECORD_STREAMS_BYTES % 64u == 0u && TT_DSV41_SLICE_BYTES % 64u == 0u &&
                  TT_DSV41_SUM_RECORD_STREAMS_BYTES <= TT_NOC_PACKET_BYTES &&
                  sizeof(TtDsv41SumRecordRank) == TT_EP32_FLAG_STRIDE && sizeof(TtDsv41SumRecordFlags) == 128u &&
                  TT_DSV41_SUM_RECORD_FLAGS + sizeof(TtDsv41SumRecordFlags) <= TT_DSV41_SUM_RECORD_TAIL,
              "a record's streams, y, ranks' slices and flag lines from 64 B lines under its tail, its nonce its last "
              "word");
static_assert(dsv41_sum_streams(0u, 0u) % 64u == 0u && dsv41_sum_slot(0u, 0u) % 64u == 0u &&
                  dsv41_sum_slot(0u, 1u) % 64u == 0u,
              "a row's streams and ranks' slices are read in from DRAM to 64 B lines");
static_assert(__builtin_offsetof(TtDsv41SumRecordRank, weight) == __builtin_offsetof(TtDsv41SlotTail, weight) &&
                  __builtin_offsetof(TtDsv41SumRecordRank, nonce) == __builtin_offsetof(TtDsv41SlotTail, nonce),
              "a rank's flag line is its row's slot tail's first words");

// Block row `row`'s record of bank `bank`, on channel dsv41_sum_record_channel(row).
constexpr uint32_t dsv41_sum_record_dram(uint32_t bank, uint32_t row) {
    return TT_DSV41_SUM_RECORDS_DRAM_ADDR +
           (bank * TT_DSV41_SUM_RECORD_ROWS + row) / TT_BH_DRAM_CHANNELS * TT_DSV41_SUM_RECORD_BYTES;
}
constexpr uint32_t dsv41_sum_record_channel(uint32_t row) {
    return row % TT_BH_DRAM_CHANNELS;
}
static_assert(uint64_t(dsv41_sum_record_dram(TT_DSV41_SUM_RECORD_BANKS - 1u, TT_DSV41_SUM_RECORD_ROWS - 1u)) +
                  TT_DSV41_SUM_RECORD_BYTES ==
              dsv41_dram_region(dsv41_dram_region_kv).end);
// The record the site of sequence q (dsv41_hc_sequence) reads: in its pass's bank, under its own nonce in a launch
// of nonce `launch`. A pass's two sites differ in it, and the attention's write-back crosses to the next pass's bank.
constexpr uint32_t dsv41_sum_record_bank(uint32_t q) {
    return q / TT_DSV41_SITES % TT_DSV41_SUM_RECORD_BANKS;
}
constexpr uint32_t dsv41_sum_record_nonce(uint32_t launch, uint32_t q) {
    return tt_nonce_add(launch, q);
}
// In a group of `group` cohorts (dsv41_prefill_map.h, dsv41_pf_group_pass) a pass's sites' records are its layer's
// bank's, a cohort's rows TT_DSV41_SUM_RECORD_COHORT_ROWS on from the cohort before's: a cohort's row keeps its
// records' alternation over its own layers, and no cohort's pass writes another's. One rule for the records' writers
// and the host; a group of one is a step as it was.
#define TT_DSV41_SUM_RECORD_COHORT_ROWS 256u
constexpr uint32_t dsv41_sum_record_group_bank(uint32_t group, uint32_t q) {
    return dsv41_pf_group_layer(group, q / TT_DSV41_SITES) % TT_DSV41_SUM_RECORD_BANKS;
}
constexpr uint32_t dsv41_sum_record_group_row(uint32_t group, uint32_t q, uint32_t row) {
    return row + dsv41_pf_group_cohort(group, q / TT_DSV41_SITES) * TT_DSV41_SUM_RECORD_COHORT_ROWS;
}
constexpr uint32_t dsv41_sum_record_group_dram(uint32_t group, uint32_t q, uint32_t row) {
    return dsv41_sum_record_dram(dsv41_sum_record_group_bank(group, q), dsv41_sum_record_group_row(group, q, row));
}
static_assert(TT_DSV41_PF_GROUP_MAX * TT_DSV41_SUM_RECORD_COHORT_ROWS <= TT_DSV41_SUM_RECORD_ROWS &&
                  TT_DSV41_SUM_RECORD_COHORT_ROWS % TT_BH_DRAM_CHANNELS == 0u &&
                  dsv41_sum_record_group_dram(1u, 7u, 100u) == dsv41_sum_record_dram(dsv41_sum_record_bank(7u), 100u) &&
                  dsv41_sum_record_group_bank(2u, 8u) == 0u && dsv41_sum_record_group_bank(2u, 10u) == 0u &&
                  dsv41_sum_record_group_bank(2u, 12u) == 1u && dsv41_sum_record_group_row(2u, 8u, 100u) == 100u &&
                  dsv41_sum_record_group_row(2u, 10u, 100u) == 356u,
              "a group's cohorts' records: a cohort's rows on its row's channel within a bank, a group of one a "
              "step's");

// A summer's L1 for its records. The stage, a row's tail and then a row's ranks' flag lines, each a 64 B-aligned pair
// of lines: the hc_fn scratch, which a dots slot packs its totals to and a site its squares, each within one call of
// BRISC's; a stage is filled, sent and acknowledged, or read and copied out, within one call between them.
#define TT_DSV41_SUM_RECORD_STAGE_ADDR TT_DSV41_MOE_HC_SCRATCH_ADDR
#define TT_DSV41_SUM_RECORD_FLAGS_STAGE_ADDR                                                                           \
    (TT_DSV41_SUM_RECORD_STAGE_ADDR + TT_DSV41_SUMMER_ROWS * uint32_t(sizeof(TtDsv41SumRecordTail)))
// Its line, in the gap under the high ring: the nonce of the last site whose streams it wrote to their records (its
// done word, stored once their writes are acknowledged), the nonce its last read-in wanted and the first other it
// found (in `rank` where: 0 a tail it read, TT_DSV41_SUM_RECORD_AT_WORDS its done word or a row's mix word before it
// read, else 1 + row * TT_DSV41_TOP_K + rank, that rank's flag line, whose nonce is its pass's), its read-ins and
// write-backs since the launch began, and the cycles they took in sum, by TtDsv41SumRecordStamp (the tails' are the
// launch's last site's alone).
enum TtDsv41SumRecordStamp : uint32_t {
    TT_DSV41_SUM_RECORD_FFN_IN,
    TT_DSV41_SUM_RECORD_ATTENTION_IN,
    TT_DSV41_SUM_RECORD_STREAMS_OUT,
    TT_DSV41_SUM_RECORD_TAIL_OUT,
    TT_DSV41_SUM_RECORD_ZEROED,
    TT_DSV41_SUM_RECORD_STAMPS
};
struct TtDsv41SumRecordLine {
    uint32_t done;
    uint32_t want;
    uint32_t seen;
    uint32_t ins;
    uint32_t outs;
    uint32_t cycles[TT_DSV41_SUM_RECORD_STAMPS];
    uint32_t rank;
    uint32_t zero;
};
#define TT_DSV41_SUM_RECORD_LINE_ADDR (TT_DSV41_MOE_HC_CREDIT_ADDR + 16u)
#define TT_DSV41_SUM_RECORD_AT_WORDS 0x80000000u
// A summer row's mix word, TT_EP32_FLAG_STRIDE a row: the nonce of the last site whose mix the row's column owner
// wrote to its record. In the site params' place, which nothing casts to a member of the prefill image.
#define TT_DSV41_SUM_RECORD_MIXED_ADDR TT_DSV41_MOE_HC_PARAMS_ADDR
// Where a row's column owner sends its mix word: the second word of the row's partials' flag line
// (TT_DSV41_HC_PARTIAL_FLAG), its summer's NoC 0 coordinate and its index there.
constexpr uint32_t dsv41_sum_record_home(uint32_t coord, uint32_t i) {
    return coord | i << 16;
}
static_assert(TT_DSV41_SUM_RECORD_STAGE_ADDR % 64u == 0u && TT_DSV41_SUM_RECORD_FLAGS_STAGE_ADDR % 64u == 0u &&
                  TT_DSV41_SUMMER_ROWS * (sizeof(TtDsv41SumRecordTail) + sizeof(TtDsv41SumRecordFlags)) <=
                      TT_DSV41_HC_GROUP_BYTES &&
                  TT_DSV41_SUM_RECORD_FFN_IN == TT_DSV41_SITE_FFN &&
                  TT_DSV41_SUM_RECORD_ATTENTION_IN == TT_DSV41_SITE_ATTENTION &&
                  TT_DSV41_SUM_RECORD_LINE_ADDR + sizeof(TtDsv41SumRecordLine) <= TT_DSV41_MOE_HIGH_RING_ADDR,
              "a summer's rows' tails and flag lines together in the hc_fn scratch, its line between the credit's "
              "returned value and the ring");
static_assert(TT_DSV41_SUMMER_ROWS * TT_EP32_FLAG_STRIDE <= TT_DSV41_HC_PARAMS_BYTES);

// A column owner's mixer (dsv41_sum_record_fw.cpp, sum_record_mixer_main), its TRISC2, which no prefill launch uses
// and which drives the owner's Tensix alone. For each of the launch's exchanges in turn, each partials piece
// (TT_DSV41_HC_PIECE_ROWS column rows) once its 8 places' partials are in the owner's tables: the places' words
// summed in place order on the SFPU's lanes (hc_place_sums_math), each row's 24 sums and the inverse RMS of its
// squares' sum laid with the rows on lanes, the mix kernel under the site's params (mhc_mix_math, the summers' in
// decode), each row's tail staged and written to its record, acknowledged, and then each row's mix word. Its L1 is
// the owner's from TT_DSV41_OWNER_DRAFT_END on, which no one else has: the kernel's TT_DSV41_MHC_MIX_IN blocks in,
// its TT_DSV41_MHC_DOTS blocks out (a piece's sums as packed lie there first), a piece's rows' tails, the 64 B lines
// that hold a site's params as read from the layer tables, the mix words' 16 B stage (a site's nonce), its line and
// its plan. The owner's places' tables follow it (TT_DSV41_PF_PLACED_ADDR).
#define TT_DSV41_SUM_MIXER_IN_ADDR TT_DSV41_OWNER_DRAFT_END
#define TT_DSV41_SUM_MIXER_OUT_ADDR (TT_DSV41_SUM_MIXER_IN_ADDR + TT_DSV41_MHC_MIX_IN * 256u)
#define TT_DSV41_SUM_MIXER_TAILS_ADDR (TT_DSV41_SUM_MIXER_OUT_ADDR + TT_DSV41_MHC_DOTS * 256u)
#define TT_DSV41_SUM_MIXER_PARAMS_ADDR                                                                                 \
    (TT_DSV41_SUM_MIXER_TAILS_ADDR + TT_DSV41_HC_PIECE_ROWS * uint32_t(sizeof(TtDsv41SumRecordTail)))
#define TT_DSV41_SUM_MIXER_PARAMS_BYTES ((63u + uint32_t(sizeof(TtDsv41MhcParams)) + 63u) / 64u * 64u)
#define TT_DSV41_SUM_MIXER_STAGE_ADDR (TT_DSV41_SUM_MIXER_PARAMS_ADDR + TT_DSV41_SUM_MIXER_PARAMS_BYTES)
#define TT_DSV41_SUM_MIXER_LINE_ADDR (TT_DSV41_SUM_MIXER_STAGE_ADDR + 64u)
// Its line: the pieces it mixed since the launch began, when it began and ended (wall clock), the cycles they took
// in sum by TtDsv41SumMixerStamp, the longest piece's, and what stopped it (TT_EP32_ERROR_JOB): `refused`, at its
// start NoC 0's initiator 3 not free (TT_DSV41_SUM_MIXER_BUSY) or a plan that is not the launch's
// (TT_DSV41_SUM_MIXER_NO_PLAN, the nonce it holds in `plan`); `home`, a row's home word that names no row of a
// summer.
#define TT_DSV41_SUM_MIXER_BUSY 1u
#define TT_DSV41_SUM_MIXER_NO_PLAN 2u
enum TtDsv41SumMixerStamp : uint32_t {
    TT_DSV41_SUM_MIXER_PARAMS,
    TT_DSV41_SUM_MIXER_SUMS,
    TT_DSV41_SUM_MIXER_LANES,
    TT_DSV41_SUM_MIXER_KERNEL,
    TT_DSV41_SUM_MIXER_TAILS,
    TT_DSV41_SUM_MIXER_ACKED,
    TT_DSV41_SUM_MIXER_WORDS,
    TT_DSV41_SUM_MIXER_STAMPS
};
struct TtDsv41SumMixerLine {
    uint32_t pieces;
    uint32_t began;
    uint32_t ended;
    uint32_t cycles[TT_DSV41_SUM_MIXER_STAMPS];
    uint32_t longest;
    uint32_t refused;
    uint32_t home;
    uint32_t plan;
    uint32_t zero[2];
};
// Its plan, a line the host lays before a launch, which an owner's job has no room for: the launch's nonce and the
// passes after whose FFN expand an Engram module adds (TtDsv41MoeJob engram_pass). The exchange after such a pass's
// FFN site's dots is the module's sums', the summers' own (dsv41_sum_engram): the mixer numbers its exchanges as the
// summers do (dsv41_hc_exchange_of) and makes no mix of it.
struct TtDsv41SumMixerPlan {
    uint32_t nonce;
    uint8_t engram_pass[TT_DSV41_ENGRAM_MODULES];
    uint8_t zero[60u - TT_DSV41_ENGRAM_MODULES];
};
#define TT_DSV41_SUM_MIXER_PLAN_ADDR (TT_DSV41_SUM_MIXER_LINE_ADDR + uint32_t(sizeof(TtDsv41SumMixerLine)))
#define TT_DSV41_SUM_MIXER_END (TT_DSV41_SUM_MIXER_PLAN_ADDR + uint32_t(sizeof(TtDsv41SumMixerPlan)))
static_assert(TT_DSV41_SUM_MIXER_IN_ADDR % 64u == 0u && TT_DSV41_SUM_MIXER_TAILS_ADDR % 64u == 0u &&
                  TT_DSV41_SUM_MIXER_PARAMS_ADDR % 64u == 0u && TT_DSV41_SUM_MIXER_STAGE_ADDR % 16u == 0u &&
                  sizeof(TtDsv41SumMixerLine) == 64u && sizeof(TtDsv41SumMixerPlan) == 64u &&
                  TT_DSV41_HC_PIECE_ROWS * TT_DSV41_HC_PARTIAL_BYTES <= TT_DSV41_MHC_DOTS * 256u &&
                  TT_DSV41_SUM_MIXER_END - TT_DSV41_SUM_MIXER_IN_ADDR <= 17024u &&
                  TT_DSV41_SUM_MIXER_END <= TT_DSV41_PF_PLACED_ADDR,
              "the mixer's L1 in the owner's free run past the drafter's limit: its stages on 64 B lines, as a read "
              "from DRAM and a tail's write need, a piece's packed sums within the kernel's out blocks");

// A rank's writers' L1 for the records (dsv41_sum_record_fw.cpp). A member that gathers, in the free words of its
// NCRISC's job line: the most cycles a unit's done words waited for its own-chip slices' and flag lines'
// acknowledgements, and the cycles its two cores' checks of NoC 0's initiator 3 took in sum, its NCRISC's and its
// BRISC's (sum_record_initiator_free), each with TT_DSV41_SUM_RECORD_REFUSED once that core's check failed the job.
struct TtDsv41SumRecordPush {
    uint32_t waited;
    uint32_t guard[2];
};
#define TT_DSV41_SUM_RECORD_REFUSED 0x80000000u
#define TT_DSV41_SUM_RECORD_PUSH_ADDR (TT_DSV41_MOE_NC_JOB_ADDR + 4u)
// A hub's lander, in the free words of its land line: a 16 B stage a write transaction for a held piece's done
// words (the pass's nonce alone), then the column pieces it wrote to records, the most cycles a piece's done words
// waited for its transaction and those cycles in sum.
struct TtDsv41SumRecordLand {
    uint32_t stage[2][4];
    uint32_t pieces;
    uint32_t waited;
    uint32_t waited_sum;
    uint32_t zero;
};
#define TT_DSV41_SUM_RECORD_LAND_ADDR (TT_DSV41_HUB_LAND_LINE_ADDR + 16u)
static_assert(TT_DSV41_SUM_RECORD_PUSH_ADDR + sizeof(TtDsv41SumRecordPush) <= TT_DSV41_MOE_DOWNS_DONE_ADDR &&
                  TT_DSV41_SUM_RECORD_LAND_ADDR % 16u == 0u &&
                  TT_DSV41_SUM_RECORD_LAND_ADDR + sizeof(TtDsv41SumRecordLand) <= TT_DSV41_HUB_LANDER_END,
              "the writers' words in their lines' free words");

// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Next prefill, a layer pipeline: one chip runs one whole layer. Its jobs run on
// the prefill image as tail jobs, so a tile's L1 is its own from TT_EP32_INPUT_ADDR.
// Nothing of decode's reads this file.
#pragma once

#include <stdint.h>

#include "prefill/dsv41_pf_unit.h"
#include "vision/npf_tower.h"
#include "npf/dsv41_program_lap.h"

// A routed expert as a chip's DRAM holds it for a unit: its banks in the order a unit reads them, each a bank's four
// strips as the unit's column kernel takes them (dsv41_pf_unit.h). Gate/up bank j is the strips of [gate 2j,
// gate 2j + 1, up 2j, up 2j + 1], hidden chunks 2j and 2j + 1; down bank j is down strips 4j to 4j + 3, the output's
// columns 64j on.
#define TT_NPF_BANK_STRIPS TT_DSV41_SHARED_TILES
#define TT_NPF_GATE_UP_BANKS (TT_DSV41_HIDDEN_CHUNKS / 2u)
#define TT_NPF_DOWN_BANKS (TT_DSV41_DOWN_STRIPS / TT_NPF_BANK_STRIPS)
#define TT_NPF_GATE_UP_BANK_BYTES (TT_NPF_BANK_STRIPS * TT_DSV41_GATE_UP_STRIP_BYTES)
#define TT_NPF_DOWN_BANK_BYTES (TT_NPF_BANK_STRIPS * TT_DSV41_DOWN_STRIP_BYTES)
#define TT_NPF_EXPERT_BYTES                                                                                            \
    (TT_NPF_GATE_UP_BANKS * TT_NPF_GATE_UP_BANK_BYTES + TT_NPF_DOWN_BANKS * TT_NPF_DOWN_BANK_BYTES)
static_assert(TT_DSV41_HIDDEN_CHUNKS % 2u == 0u && TT_DSV41_DOWN_STRIPS % TT_NPF_BANK_STRIPS == 0u &&
                  TT_NPF_GATE_UP_BANK_BYTES % 64u == 0u && TT_NPF_DOWN_BANK_BYTES % 64u == 0u,
              "an expert in whole banks, each whole 64 B lines for its DRAM reads");

// The shared expert as the release ships it, its strips BFP8 (a wide expert): a strip is near twice a routed
// expert's bytes, so a bank is half the strips, no larger than a routed expert's, and a unit's ring holds either.
// Gate/up bank c is the strips [gate c, up c], hidden chunk c; down bank j is down strips 2 j and 2 j + 1, the
// output's columns 32 j on. A strip's sections are a routed expert's strip's, their tiles' datums a byte each.
#define TT_NPF_WIDE_TILE_BYTES (TT_MVMUL_BFP8_TILE_EXP_BYTES + TT_MVMUL_BFP8_TILE_DATUM_BYTES)
#define TT_NPF_WIDE_BANK_STRIPS (TT_NPF_BANK_STRIPS / 2u)
#define TT_NPF_WIDE_GATE_UP_BANKS TT_DSV41_HIDDEN_CHUNKS
#define TT_NPF_WIDE_DOWN_BANKS (TT_DSV41_DOWN_STRIPS / TT_NPF_WIDE_BANK_STRIPS)
#define TT_NPF_WIDE_GATE_UP_BANK_BYTES (TT_NPF_WIDE_BANK_STRIPS * TT_DSV41_GATE_UP_K_TILES * TT_NPF_WIDE_TILE_BYTES)
#define TT_NPF_WIDE_DOWN_BANK_BYTES (TT_NPF_WIDE_BANK_STRIPS * TT_DSV41_DOWN_K_TILES * TT_NPF_WIDE_TILE_BYTES)
#define TT_NPF_WIDE_EXPERT_BYTES                                                                                       \
    (TT_NPF_WIDE_GATE_UP_BANKS * TT_NPF_WIDE_GATE_UP_BANK_BYTES + TT_NPF_WIDE_DOWN_BANKS * TT_NPF_WIDE_DOWN_BANK_BYTES)
static_assert(TT_NPF_WIDE_GATE_UP_BANK_BYTES <= TT_NPF_GATE_UP_BANK_BYTES &&
                  TT_NPF_WIDE_DOWN_BANK_BYTES <= TT_NPF_DOWN_BANK_BYTES && TT_NPF_WIDE_GATE_UP_BANK_BYTES % 64u == 0u &&
                  TT_NPF_WIDE_DOWN_BANK_BYTES % 64u == 0u && TT_NPF_BANK_STRIPS == 4u,
              "a wide expert's bank in a routed expert's bank's room, in whole 64 B lines");

// A unit's rows: the column kernel's.
#define TT_NPF_UNIT_ROWS (TT_DSV41_PF_UNIT_MAX_BLOCKS * TT_MVMUL_TILE_DIM)
// A down bank's columns of `rows` rows as a unit packs them: BF16, tile t's rows at t * rows * 32 B.
constexpr uint32_t npf_unit_out_bytes(uint32_t rows) {
    return TT_NPF_BANK_STRIPS * rows * TT_MVMUL_TILE_DIM * 2u;
}

#define TT_EP32_KIND_NPF_UNITS 74u

// A row's x as a chip's DRAM holds it for the units that gather it: one BFP8 section, its K chunks' exponents and
// then their datums, whole 64 B lines; then a line whose first word is the row's scale (FP32), what its gate and up
// are times before their SwiGLU: the inverse of its RMS.
#define TT_NPF_ROW_X_BYTES (TT_DSV41_GATE_UP_K_TILES * (1u + TT_MVMUL_TILE_DIM))
#define TT_NPF_ROW_BYTES (TT_NPF_ROW_X_BYTES + 64u)
static_assert(TT_NPF_ROW_X_BYTES % 64u == 0u && TT_DSV41_GATE_UP_K_TILES % 64u == 0u,
              "a row's x in whole lines, and its K chunks in the unpacker's Y of 64 by a whole Z");

// A place in a chip's DRAM: `addr` of the endpoint `coord`.
struct TtNpfAt {
    uint32_t coord;
    uint32_t addr;
};

// A row's outputs of an expert as a unit writes them to DRAM, its record: the expert's columns in order, BF16.
#define TT_NPF_ROW_OUT_BYTES (TT_NPF_DOWN_BANKS * TT_NPF_BANK_STRIPS * TT_MVMUL_TILE_DIM * 2u)
// A row's records: its routed experts' by rank, then its shared expert's.
#define TT_NPF_SUM_PARTS (TT_DSV41_TOP_K + 1u)

// A row's routes, a 64 B line: its experts by rank, each with its weight.
struct TtNpfRoutes {
    uint32_t expert[TT_DSV41_TOP_K];
    float weight[TT_DSV41_TOP_K];
    uint32_t pad[4];
};
static_assert(sizeof(TtNpfRoutes) == 64u);
// The rows whose routes are one read.
#define TT_NPF_ROUTES_CHUNK (TT_NOC_MAX_BULK_BYTES / uint32_t(sizeof(TtNpfRoutes)))

// A pass's rows in a chip's DRAM as an npf tile's L1 names them, where a row's index says: no list carries a place.
// Row r's x (TT_NPF_ROW_BYTES) is in channel r % 8 at x_addr + r / 8 * TT_NPF_ROW_BYTES, and its sum
// (TT_NPF_ROW_OUT_BYTES) in the same channel at sum_addr + r / 8 * TT_NPF_ROW_OUT_BYTES. Its routes are in chunk
// r / TT_NPF_ROUTES_CHUNK, chunk c in channel c % 8 at routes_addr + c / 8 * TT_NOC_MAX_BULK_BYTES. Its record of
// rank k (npf_record_index i) is in channel i % 4 of a DRAM column's four (the channels from 4 * column on), at
// record_addr + i / 4 * TT_NPF_ROW_OUT_BYTES: the column the tiles that run the expert write to, which is the one
// the expert is not read from (a unit's `column`; npf_record_column for whoever reads a record). The shared
// expert has a copy in each column, and the rows take them shared_rows at a time in turn. The router tiles'
// candidates of a batch of TT_NPF_ROUTER_BATCH rows, batch b, are in channel b % 8 at candidates_addr + b / 8 *
// TT_NOC_MAX_BULK_BYTES, a group's after another's (TT_NPF_CANDIDATES_BYTES). The router tiles take the rows a
// second time, as the tree's router does: batch b's TT_NPF_BATCH_X_BYTES (its slices' sections, then its rows'
// scales) in channel b % 8 at sections_addr + b / 8 * TT_NPF_BATCH_X_BYTES, so a batch is a few whole reads. A tile
// reads a channel through any of its endpoints (`read`) and writes it through one (`write`, the short way from this
// tile). A site's rows: row r's streams (TT_NPF_STREAMS_BYTES) in channel r % 8 at streams_addr + r / 8 *
// TT_NPF_STREAMS_BYTES, the streams a site tile makes at streams_out_addr alike, and the rows' mixes (a mix tile's,
// from the streams at streams_addr) in chunks of TT_NPF_MIXES_CHUNK rows, chunk c in channel c % 8 at mixes_addr +
// c / 8 * TT_NOC_MAX_BULK_BYTES. The attention's: row r's q (TT_NPF_Q_BYTES) in channel r % 8 at q_addr + r / 8 *
// TT_NPF_Q_BYTES and its window entry (TT_NPF_ENTRY_BYTES) at entries_addr alike, row r's o (TT_NPF_O_BYTES) at
// o_addr as its q, and unit u's rows' wo_a outputs
// (TT_NPF_OA_BYTES) an x section a channel from oa_addr (npf_oa_section_at). A row's y from the attention lies where
// its sum from the experts does (sum_addr). A reuse layer's row r has its selection (TT_NPF_SELECTION_BYTES) at
// selected_addr as its q. The pass's rows by prompt (TtNpfSegment, TT_NPF_SEGMENTS_BYTES) are at segments_addr of
// channel 0. rope_addr is the layer's table of RoPE rows by position, the same every pass: the
// TT_NOC_MAX_BULK_BYTES / TT_NPF_ROPE_BYTES positions of block b (TT_NPF_ROPE_BYTES a position) in channel b % 8 at
// rope_addr + b / 8 * TT_NOC_MAX_BULK_BYTES. A source layer's row r has its compressor columns' blocks
// (TT_DSV41_COMPRESS_ROW_BYTES: its kv's, then its gate's) at compress_addr as its q. Layer 0's rows' token ids,
// a word a row, are at tokens_addr of channel 0. Unit u's q parts (TT_NPF_Q_PARTS_BYTES, what a q tile's front
// parts leave its q_b parts) are in channel u % 8 at q_parts_addr + u / 8 * TT_NPF_Q_PARTS_BYTES. In place across
// chips a home has home_rows rows and a list of pairs is cut every pairs_cut pairs (TtNpfPair).
struct TtNpfStores {
    uint32_t read[TT_BH_DRAM_CHANNELS][TT_BH_DRAM_ENDPOINTS];
    uint32_t write[TT_BH_DRAM_CHANNELS];
    uint32_t x_addr;
    uint32_t record_addr;
    uint32_t sum_addr;
    uint32_t routes_addr;
    uint32_t column;
    uint32_t shared_rows;
    uint32_t candidates_addr;
    uint32_t sections_addr;
    uint32_t streams_addr;
    uint32_t streams_out_addr;
    uint32_t mixes_addr;
    uint32_t q_addr;
    uint32_t entries_addr;
    uint32_t rope_addr;
    uint32_t o_addr;
    uint32_t oa_addr;
    uint32_t selected_addr;
    uint32_t segments_addr;
    uint32_t compress_addr;
    uint32_t tokens_addr;
    uint32_t scan_addr;
    uint32_t q_parts_addr;
    uint32_t hidden_addr;
    uint32_t pairs_cut;
    uint32_t home_rows;
    uint32_t pad[7];
};
static_assert(sizeof(TtNpfStores) == 256u && TT_BH_DRAM_CHANNELS == 8u);

// A pass's rows by prompt: a segment is `rows` rows of the pass from `first`, one prompt's positions from `position`
// on; the segments are in the order of their rows and cover the pass. `ring` is the prompt's window of the layer in
// DRAM as the positions before the segment's left it (TT_DSV41_WINDOW_BYTES, decode's: a unit's section, slot =
// position mod TT_DSV41_WINDOW_SLOTS), its address with its channel in the low bits: a core tile takes it where a
// segment starts past position 0. The tile with the segment's last row leaves the window after it at `ring_out`,
// another place, since the tile with its first row may take `ring` later than that; the next pass's `ring` is
// this one's `ring_out`, and decode's is the last. `table` is the prompt's page tables of the layer's source alike
// (TT_NPF_TABLES_BYTES): its main KV's (TT_NPF_KV_TABLE_BYTES, a page dsv41_kv_chunk's; a reuse layer's core takes
// these) and then its index K's (TT_NPF_INDEX_PAGES words, a page dsv41_index_page_chunk's, the prompt's chunks in
// order: decode's shards are a deal of whole chunks). `state` is the prompt's compressor state ring of a source
// layer alike (decode's: TT_DSV41_COMPRESS_STATE_SLOTS of TT_DSV41_COMPRESS_STATE_BYTES, dsv41_state_slot). In
// DRAM a line with the segments' count, then the segments. `tokens` is the prompt's token ids in DRAM alike, a word
// a position from its first: the head of Engram's table chain takes them (TtNpfHeadJob). The table is one piece
// of a link (TtNpfLinkJob's header), so a pass's goes down a pipeline with it and every chip's places of a prompt
// are at the same addresses.
struct TtNpfSegment {
    uint32_t first;
    uint32_t rows;
    uint32_t position;
    uint32_t ring;
    uint32_t ring_out;
    uint32_t table;
    uint32_t state;
    uint32_t tokens;
};
// A segment that goes on from the rows of the chip before it in its request has this in its `ring` and no ring in
// DRAM: the positions before its first are that chip's last rows of the same pass, whose entries a cast lands in
// this chip's entries store as TT_NPF_CARRY_UNITS units from the unit the segments' first line names in its third
// word (past the chip's own), the last of them the row before the segment's first.
#define TT_NPF_RING_CARRIED 32u
#define TT_NPF_CARRY_UNITS ((TT_DSV41_WINDOW_SLOTS + TT_NPF_UNIT_ROWS - 1u) / TT_NPF_UNIT_ROWS)
// The rows of a home's that count in a lap's expert stage, `count` of them from `first`: a row outside them asks no
// expert and its sum is zeros. In place a lap's are two words of its segments' first line, `first` at
// TT_NPF_SEGMENTS_COUNTED_WORD and `count` at TT_NPF_SEGMENTS_COUNTED_COUNT_WORD (words 3 and 4, after the segments'
// count, the copies' count and the carry's unit), which the host writes with the segments.
struct TtNpfCounted {
    uint32_t first;
    uint32_t count;
};
#define TT_NPF_SEGMENTS_COUNTED_WORD 3u
#define TT_NPF_SEGMENTS_COUNTED_COUNT_WORD 4u
static_assert(TT_NPF_SEGMENTS_COUNTED_COUNT_WORD == TT_NPF_SEGMENTS_COUNTED_WORD + 1u && sizeof(TtNpfCounted) == 8u);
constexpr bool npf_counted_within(TtNpfCounted counted, uint32_t rows) {
    return counted.first <= rows && counted.count <= rows - counted.first;
}
constexpr bool npf_counted_holds(TtNpfCounted counted, uint32_t row) {
    return row - counted.first < counted.count;
}
// The rows of the home at `place` of a request over homes of `rows` rows that count in a lap whose chunk's rows
// [from, end) do: those of them that are the home's.
constexpr TtNpfCounted npf_home_counted(uint32_t place, uint32_t rows, uint32_t from, uint32_t end) {
    const uint32_t first = place * rows, last = first + rows;
    const uint32_t lo = from < first ? first : from < last ? from : last, hi = end < lo ? lo : end < last ? end : last;
    return {lo - first, hi - lo};
}
static_assert(npf_home_counted(0u, 256u, 0u, 288u).count == 256u && npf_home_counted(1u, 256u, 0u, 288u).count == 32u &&
              npf_home_counted(2u, 256u, 0u, 288u).count == 0u &&
              npf_home_counted(3u, 256u, 1000u, 2016u).first == 232u &&
              npf_home_counted(3u, 256u, 1000u, 2016u).count == 24u &&
              npf_home_counted(7u, 256u, 1000u, 2016u).first == 0u &&
              npf_home_counted(7u, 256u, 1000u, 2016u).count == 224u &&
              npf_home_counted(1u, 256u, 300u, 310u).first == 44u &&
              npf_home_counted(1u, 256u, 300u, 310u).count == 10u &&
              npf_home_counted(0u, 256u, 300u, 310u).count == 0u);
// The positions before a request's end whose rows count in the expert stage of the decoder's layer `layer`, toward
// the state at that end: the model's last layer leaves its ring alone, the window entries of the last
// TT_DSV41_WINDOW positions, so the layer before it runs those whole, and each layer further down a window less one
// more, since a row attends the window's rows to its own. A layer's window entries are of the reach of the layer
// before it.
// The reach is from the end, not from its start floor (npf_start_floor), so at an end 48 or more positions past the
// floor the last layer's rows a state keeps before its ring (npf_inplace_kept) are not an every-row run's. That
// leans on one invariant: no lap reads the last layer's entries, and a later state's ring of it begins at or after
// this end less the window, so those rows are never read.
constexpr uint32_t npf_counted_reach(uint32_t layer) {
    return TT_DSV41_WINDOW + (TT_DSV41_WINDOW - 1u) * (TT_DSV41_BACKBONE_LAYERS - 2u - layer);
}
static_assert(npf_counted_reach(38u) == 128u && npf_counted_reach(20u) == 2414u && npf_counted_reach(19u) == 2541u);
// The rows that count in a lap which reaches `reach` rows back from its request's end, of the home at `place` of a
// chunk over homes of `rows` rows, the end `end` rows from the chunk's first. The rows are the chunk's own, not the
// request's positions: a turn begun from a held state has its chunk's first row at its start, which is no multiple
// of a home's rows, and the reach stops at that row, the rows before it the state's. Their first is rounded down to
// a unit's row, where a shared chain's hidden record starts (npf_plan_takes_shared): the rows before the reach's
// run and reach no state.
constexpr uint32_t npf_reached_first(uint32_t end, uint32_t reach) {
    return (end > reach ? end - reach : 0u) / TT_NPF_UNIT_ROWS * TT_NPF_UNIT_ROWS;
}
constexpr TtNpfCounted npf_home_reached(uint32_t place, uint32_t rows, uint32_t end, uint32_t reach) {
    return npf_home_counted(place, rows, npf_reached_first(end, reach), end);
}
static_assert(
    npf_home_reached(0u, 256u, 288u, 2414u).count == 256u && npf_home_reached(1u, 256u, 288u, 2414u).count == 32u &&
    npf_home_reached(0u, 256u, 2016u, 1906u).first == 64u && npf_home_reached(0u, 256u, 2016u, 1906u).count == 192u &&
    npf_home_reached(7u, 256u, 2016u, 1906u).first == 0u && npf_home_reached(7u, 256u, 2016u, 1906u).count == 224u &&
    npf_home_reached(8u, 256u, 2016u, 1906u).count == 0u && npf_home_reached(22u, 256u, 8480u, 2414u).count == 0u &&
    npf_home_reached(23u, 256u, 8480u, 2414u).first == 128u && npf_home_reached(23u, 256u, 8480u, 2414u).count == 128u);
// A turn from a start off a home's rows: from 1,920 to 2,016 the first home's 96 rows whatever the reach, and no
// row of the home after. From a start off a unit's rows too, 928 to 1,500: the reach's first row is a unit's row of
// its home, 384 rows into the chunk.
static_assert(npf_home_reached(0u, 256u, 2016u - 1920u, 128u).first == 0u &&
              npf_home_reached(0u, 256u, 2016u - 1920u, 128u).count == 96u &&
              npf_home_reached(0u, 256u, 2016u - 1920u, 2414u).count == 96u &&
              npf_home_reached(1u, 256u, 2016u - 1920u, 128u).count == 0u &&
              npf_home_reached(0u, 256u, 1024u - 928u, 128u).first == 0u &&
              npf_home_reached(0u, 256u, 1024u - 928u, 128u).count == 96u &&
              npf_home_reached(1u, 256u, 1500u - 928u, 128u).first == 128u &&
              npf_home_reached(1u, 256u, 1500u - 928u, 128u).count == 128u &&
              npf_home_reached(2u, 256u, 1500u - 928u, 128u).first == 0u &&
              npf_home_reached(2u, 256u, 1500u - 928u, 128u).count == 60u);
// A pass's copies follow its segments in DRAM, their count the first line's second word, and a pass has
// TT_NPF_PASS_SEGMENTS of both at most. Before the pass's rows a chip that holds a source's caches copies those
// of the first `tokens` positions (a multiple of npf_copy_tokens) of the prompt whose tables are at `from` (a
// segment's `table`) into the pages of the prompt whose tables are at `to`, the whole chunks they lie in: the
// main KV's entries by whoever writes them there (the source's compress tile, a reuse layer's lander) and the
// index K's (the compress tile, a scan chip's lander). A prompt that goes on from another's kept position, its
// first segment's `ring` the other's window there, then holds what the other made to it.
struct TtNpfCopy {
    uint32_t from;
    uint32_t to;
    uint32_t tokens;
    uint32_t pad[5];
};
constexpr uint32_t npf_copy_tokens = 2u * TT_DSV41_KV_CHUNK_ENTRIES;
#define TT_NPF_PASS_SEGMENTS 252u
#define TT_NPF_SEGMENTS_BYTES (64u + TT_NPF_PASS_SEGMENTS * uint32_t(sizeof(TtNpfSegment)))
// A pass's rows may come in from a place the host picks with the pass's segments: where a job's stores name no x
// (x_addr 0, a q tile's) or no streams (streams_addr 0, a first mix's or first site's), the place is this word
// of the segments' first line, the x's, or the word after it, the streams'.
#define TT_NPF_SEGMENTS_ROWS_IN_WORD 5u
#define TT_NPF_KV_TABLE_BYTES ((TT_DSV41_KV_PAGES * 4u + 63u) / 64u * 64u)
// The index K pages of a prompt of the longest context at ratio 1, a page's keys its chunks'.
#define TT_NPF_INDEX_PAGES 1040u
#define TT_NPF_INDEX_PAGE_KEYS (2u * TT_DSV41_INDEX_PAGE_GROUPS * TT_DSV41_INDEX_CHUNK_KEYS)
#define TT_NPF_TABLES_BYTES (TT_NPF_KV_TABLE_BYTES + TT_NPF_INDEX_PAGES * 4u)
static_assert(sizeof(TtNpfSegment) == 32u && sizeof(TtNpfCopy) == sizeof(TtNpfSegment) &&
              TT_NPF_SEGMENTS_BYTES <= TT_NOC_MAX_BULK_BYTES && TT_DSV41_WINDOW_BYTES % 64u == 0u &&
              TT_NPF_TABLES_BYTES % 64u == 0u && TT_NPF_TABLES_BYTES <= TT_NOC_MAX_BULK_BYTES &&
              TT_NPF_INDEX_PAGES * TT_NPF_INDEX_PAGE_KEYS >= 1050000u);
// A tile of a plan tile's passes has this many stores at its stores_addr, pass p's the one at p %
// TT_NPF_STORE_PLACES: the passes overlap (a pass's routes are written while the plan reads those of the pass
// before and the sums tiles those of the two before that), so whoever lays the stores gives each as many places as
// the passes its bytes live, and names a pass's in its store. A chip takes a pass in once the pass a layout's
// kept_places - 1 before it has left: TT_NPF_KEPT_PLACES of the largest passes, whose stores from a pass's landing
// to its leaving are that many places, and up to the table's of smaller ones.
#define TT_NPF_STORE_PLACES 16u
#define TT_NPF_KEPT_PLACES 8u
constexpr uint32_t npf_record_index(uint32_t row, uint32_t rank) {
    return row * TT_NPF_SUM_PARTS + rank;
}

// The rows a router tile scores at a time, the tree's router batch, and a batch's candidates of one group of
// experts: a row's TT_DSV41_ROUTER_CANDIDATE_SLOTS (TtDsv41Candidate), row after row.
#define TT_NPF_ROUTER_BATCH TT_DSV41_ROUTER_ROWS
#define TT_NPF_CANDIDATES_BYTES (TT_NPF_ROUTER_BATCH * TT_DSV41_ROUTER_CANDIDATE_SLOTS * 8u)
static_assert(TT_DSV41_BLOCK_CHIPS * TT_NPF_CANDIDATES_BYTES == TT_NOC_MAX_BULK_BYTES,
              "a batch's candidates of every group one read");
// A batch of rows as a router tile reads it: each slice of K's section as the tree's router takes it
// (TT_DSV41_ROUTER_X_BYTES: the rows' exponents, then their datums), slice after slice, then the rows' scales, a
// word a row, in whole lines, and a line of the rows' marks, a bit a row: set on an image row
// (TT_NPF_ROW_IMAGE), whose scores take the layer's second bias row.
#define TT_NPF_BATCH_MARKS_AT ((TT_NPF_ROUTER_BATCH * 4u + 63u) / 64u * 64u)
#define TT_NPF_BATCH_SCALES_BYTES (TT_NPF_BATCH_MARKS_AT + 64u)
// The marks are a word a TT_NPF_SITE_GRAIN rows, and so are the least rows of a site tile: tiles that share a batch
// then write words of their own (a DRAM write is whole words).
#define TT_NPF_SITE_GRAIN 2u
// The rows a router tile's reducer takes at a time, a piece of a batch.
#define TT_NPF_ROUTER_PIECE_ROWS (TT_NPF_ROUTER_BATCH / TT_DSV41_ROUTER_MAX_PIECES)
static_assert(TT_NPF_ROUTER_BATCH / TT_NPF_SITE_GRAIN * 4u <= 64u &&
              TT_NPF_ROUTER_PIECE_ROWS % TT_NPF_SITE_GRAIN == 0u && TT_NPF_ROUTER_PIECE_ROWS == 8u);
// The marks of a batch's piece `piece`, a bit a row, from the batch's marks' words.
static inline uint32_t npf_piece_marks(const volatile uint32_t *marks, uint32_t piece) {
    constexpr uint32_t words = TT_NPF_ROUTER_PIECE_ROWS / TT_NPF_SITE_GRAIN;
    uint32_t mask = 0u;
    for (uint32_t i = 0; i < words; ++i) {
        mask |= marks[piece * words + i] << i * TT_NPF_SITE_GRAIN;
    }
    return mask;
}
#define TT_NPF_BATCH_X_BYTES (TT_DSV41_BLOCK_CHIPS * TT_DSV41_ROUTER_X_BYTES + TT_NPF_BATCH_SCALES_BYTES)
static_assert(TT_DSV41_ROUTER_X_BYTES % 64u == 0u && TT_NPF_ROUTER_BATCH <= 32u);

// A layer's experts in a chip's DRAM: the routed ones, then the shared one's copies, the first in the DRAM column of
// channels 0 to 3 and the second in the other. An address with TT_NPF_EXPERT_WIDE in its low bits is a wide
// expert's image, and one with TT_NPF_EXPERT_STRIPED an image whose banks lie over the channels in turn from
// `channel`, each channel's one after another from the address (npf_bank_stripe_offset): a chip's experts are
// read at the channels' rate together, whichever of them a pass's rows take.
struct TtNpfExpert {
    uint32_t channel;
    uint32_t addr;
};
#define TT_NPF_EXPERT_WIDE 1u
#define TT_NPF_EXPERT_STRIPED 2u
#define TT_NPF_EXPERT_PLACES (TT_DSV41_EXPERTS + 2u)
// The copy of the shared expert that row `row` takes.
constexpr uint32_t npf_shared_copy(uint32_t row, uint32_t shared_rows) {
    return row / shared_rows % 2u;
}
// The DRAM column that holds the records of an expert in `channel`.
constexpr uint32_t npf_record_column(uint32_t channel) {
    return 1u - channel / (TT_BH_DRAM_CHANNELS / 2u);
}

// A unit's rows as its list in DRAM names them: TT_NPF_UNIT_ROWS routes, each a row of the pass (its rank among the
// row's experts TT_NPF_ROUTE_RANK bits up) and the weight its hidden values are times after their SwiGLU. The slots
// past the unit's own rows are any route.
struct TtNpfRoute {
    uint32_t row;
    float weight;
};
#define TT_NPF_ROUTE_RANK 24u
#define TT_NPF_UNIT_LIST_BYTES (TT_NPF_UNIT_ROWS * uint32_t(sizeof(TtNpfRoute)))
static_assert(TT_NPF_UNIT_LIST_BYTES % 64u == 0u);
// What a unit keeps of its rows in L1: its list, its rows' scales and then their weights (FP32), and its rows'
// records' places (TtNpfAt).
#define TT_NPF_UNIT_ROWS_BYTES (TT_NPF_UNIT_LIST_BYTES + TT_NPF_UNIT_ROWS * (8u + uint32_t(sizeof(TtNpfAt))))

// A unit's place in its expert's chain: one unit reads the expert from DRAM, and each unit hands every bank on to
// the unit after it, the tile north of it, so an expert is read once however many rows it has.
#define TT_NPF_UNIT_FED 1u      // its banks come from the unit at from_coord, not from DRAM
#define TT_NPF_UNIT_FEEDS 2u    // it writes each bank on to the unit at to_coord
#define TT_NPF_UNIT_DROPS 4u    // its outputs are packed and not written (a bench's, to tell the writes' cost)
#define TT_NPF_UNIT_WIDE 8u     // its expert is a wide one
#define TT_NPF_UNIT_STRIPED 16u // its expert's banks lie over the channels in turn from its `coord`'s
#define TT_NPF_UNIT_NOC1 32u    // the bench's reproducer of a chip's stop: its odd banks over NoC 1 (npf_unit)

// A unit's counts with its chain's neighbours, a 64 B line of its tile, zero before the tile's first pass and counted
// on over the passes: the banks its feeder has landed whole in the tile's ring for it, and the banks its follower has
// had room for. A tile posts a count from a line of its own at the count's offset (a partial NoC write lands right
// only from its destination's offset in a 64 B line).
struct TtNpfUnitCounts {
    uint32_t landed;
    uint32_t ready;
    uint32_t pad[14];
};
static_assert(sizeof(TtNpfUnitCounts) == 64u);

// One unit of a tile's list: the expert at expert_addr of the DRAM endpoint `coord` over `rows` rows (16 to
// TT_NPF_UNIT_ROWS, whole blocks), the first `count` of them its own, that its list at rows_addr of the endpoint
// rows_coord names (TT_NPF_UNIT_LIST_BYTES); each of its own rows' outputs go to that row's record of its rank
// in the DRAM column `column` (TtNpfStores). `chain` (TT_NPF_UNIT_*) says whether its banks come from the tile at
// from_coord and whether they go on to the tile at to_coord, each with the address of that tile's counts for its own
// unit of the chain. No unit has more rows than its feeder: a follower keeps its feeder's pace.
struct TtNpfUnit {
    uint32_t rows;
    uint32_t count;
    uint32_t chain;
    uint32_t coord;
    uint32_t expert_addr;
    uint32_t from_coord;
    uint32_t from_counts;
    uint32_t to_coord;
    uint32_t to_counts;
    uint32_t rows_coord;
    uint32_t rows_addr;
    uint32_t column;
    uint32_t bank_first;
    uint32_t bank_count;
    uint32_t hidden_channel;
    uint32_t hidden_addr;
};
static_assert(sizeof(TtNpfUnit) == 64u);

// A unit's banks by its expert's kind: its gate/up banks, all of them, bank b's bytes and its place in the expert.
constexpr uint32_t npf_unit_up_banks(bool wide) {
    return wide ? TT_NPF_WIDE_GATE_UP_BANKS : TT_NPF_GATE_UP_BANKS;
}
constexpr uint32_t npf_unit_banks(bool wide) {
    return npf_unit_up_banks(wide) + (wide ? TT_NPF_WIDE_DOWN_BANKS : TT_NPF_DOWN_BANKS);
}
constexpr uint32_t npf_bank_bytes(uint32_t b, bool wide) {
    const bool up = b < npf_unit_up_banks(wide);
    return wide ? (up ? TT_NPF_WIDE_GATE_UP_BANK_BYTES : TT_NPF_WIDE_DOWN_BANK_BYTES)
                : (up ? TT_NPF_GATE_UP_BANK_BYTES : TT_NPF_DOWN_BANK_BYTES);
}
constexpr uint32_t npf_bank_offset(uint32_t b, bool wide) {
    const uint32_t ups = npf_unit_up_banks(wide);
    return b < ups ? b * npf_bank_bytes(0u, wide)
                   : ups * npf_bank_bytes(0u, wide) + (b - ups) * npf_bank_bytes(ups, wide);
}
// Where a striped expert's bank b is past the expert's address in its channel, the one b past the expert's first:
// after the banks before it there.
constexpr uint32_t npf_bank_stripe_offset(uint32_t b, bool wide) {
    const uint32_t ups = npf_unit_up_banks(wide), channels = TT_BH_DRAM_CHANNELS;
    return b < ups ? b / channels * npf_bank_bytes(0u, wide)
                   : ups / channels * npf_bank_bytes(0u, wide) + (b - ups) / channels * npf_bank_bytes(ups, wide);
}
static_assert(TT_NPF_GATE_UP_BANKS % TT_BH_DRAM_CHANNELS == 0u &&
              TT_NPF_WIDE_GATE_UP_BANKS % TT_BH_DRAM_CHANNELS == 0u);
// A unit in parts (bank_count not 0), each part a unit of a tile of its own over the same rows, in two turns. An up
// part takes gate/up banks [bank_first, bank_first + bank_count) and leaves their hidden chunks, as the whole unit
// holds them, in the unit's hidden record: TT_NPF_HIDDEN_BYTES at hidden_addr of channel hidden_channel. A down
// part takes the record whole and its down banks, whole quarters of the rows' records, which it writes as the
// whole unit does. A part's expert_addr is its first bank's (a striped expert's is the expert's), and its chain is
// its part's of the units before and after it. `ups` up parts are equal shares of the gate/up banks, and their down
// parts npf_unit_down_parts(ups).
#define TT_NPF_HIDDEN_BYTES (TT_DSV41_HIDDEN_CHUNKS * TT_NPF_UNIT_ROWS * TT_MVMUL_TILE_DIM * 2u)
constexpr uint32_t npf_unit_down_parts(uint32_t ups) {
    return ups >= 4u ? 4u : ups >= 2u ? 2u : 1u;
}
// Part `part` of `parts` of a whole unit's gate/up banks (`down` false) or down banks.
constexpr TtNpfUnit npf_unit_part(TtNpfUnit unit, bool down, uint32_t part, uint32_t parts) {
    const bool wide = unit.chain & TT_NPF_UNIT_WIDE;
    const uint32_t ups = npf_unit_up_banks(wide), all = down ? npf_unit_banks(wide) - ups : ups;
    unit.bank_first = (down ? ups : 0u) + all * part / parts;
    unit.bank_count = all * (part + 1u) / parts - all * part / parts;
    unit.expert_addr += unit.chain & TT_NPF_UNIT_STRIPED ? 0u : npf_bank_offset(unit.bank_first, wide);
    return unit;
}

// A tile's go for a pass, a 64 B line the plan tile writes it: the pass, from 1, and for a units tile the units of
// its list. A tile answers with the pass in the first word of its line of the plan tile's. A program tile's go has
// the run's lap of its turn too (TtNpfProgramJob).
struct TtNpfGo {
    uint32_t pass;
    uint32_t units;
    uint32_t lap;
    uint32_t pad[13];
};
static_assert(sizeof(TtNpfGo) == 64u);

// A tile's expert units (one core): the `units` units at list_addr (TtNpfUnit) in turn, `passes` times over. Unit u's
// counts are the line at counts_addr + 64 u, and the line after the last unit's is the one the tile posts from. The
// banks stream through two slots of TT_NPF_GATE_UP_BANK_BYTES at ring_addr, the same address on every tile, a bank's
// requests issued between the K tiles of the bank before. A unit starts with its gather: its list to rows_addr
// (TT_NPF_UNIT_ROWS_BYTES of L1), its rows' x through the ring to x_addr as the unit kernel's token sections (a row's
// K chunk an UNPACR into Dst, the packer the spans), the rows' places from the stores at stores_addr (TtNpfStores).
// Each row's gate and up are times its scale and its hidden values times its weight; the hidden layer builds at
// hidden_addr as the down's x, and the down banks' columns are regrouped into the rows' records in x's place, a
// quarter of a record at a time, and leave from there.
// Every L1 address a 64 B line's.
// With go_addr the list is a plan tile's: each pass the tile waits for its go there (TtNpfGo), runs the units it
// names (no more than `units`, the list's room), and writes the pass to the line at done_addr of the tile
// done_coord, from the line after the one it posts counts from. The passes then overlap, a pass's plan under the
// units of the pass before, so list_addr is two lists, a pass's by its parity, and stores_addr TT_NPF_STORE_PLACES
// stores. cycles_addr takes the job's cycles, those it waited for banks and acknowledgements, those its matmuls took,
// and its waits apart: for DRAM's banks, for a feeder's, and for a follower's room and acknowledgements; then its
// gathers' cycles and, of those, the spans'; then those of its outputs' regrouping and writes; then those it waited for
// its gos.
struct TtNpfUnitsJob {
    uint32_t nonce;
    uint32_t start;
    uint32_t kind;
    uint32_t units;
    uint32_t passes;
    uint32_t list_addr;
    uint32_t counts_addr;
    uint32_t x_addr;
    uint32_t rows_addr;
    uint32_t ring_addr;
    uint32_t hidden_addr;
    uint32_t cycles_addr;
    uint32_t stores_addr;
    uint32_t go_addr;
    uint32_t done_coord;
    uint32_t done_addr;
};
static_assert(TT_EP32_JOB_HEADER_OK(TtNpfUnitsJob) && sizeof(TtNpfUnitsJob) <= TT_EP32_JOB_BYTES);
static_assert(TT_NPF_UNIT_ROWS * TT_NPF_ROW_BYTES <= 2u * TT_NPF_GATE_UP_BANK_BYTES, "a unit's rows in the ring");

// A row's sum: its routed experts' records and its shared expert's (TT_NPF_ROW_OUT_BYTES each, as units write them),
// added by rank as pairs, (0 + 1) + (2 + 3) + (4 + 5) + (6 + 0), and rounded to BF16. A pair is added within its
// larger value's 10 fraction bits, the pairs' sums in FP32.

// A source register's fill of a record, a row's records in L1 as a sums job reads them, and the rows it reads at a
// time.
#define TT_NPF_SUM_SECTION_BYTES (64u * TT_MVMUL_TILE_DIM * 2u)
#define TT_NPF_SUM_ROW_BYTES (TT_NPF_SUM_PARTS * TT_NPF_ROW_OUT_BYTES)
#define TT_NPF_SUM_BATCH 4u
static_assert(TT_NPF_ROW_OUT_BYTES % TT_NPF_SUM_SECTION_BYTES == 0u && TT_NPF_SUM_ROW_BYTES % 64u == 0u);
// A sums job's records in L1: a record of zeros, the odd record's pair, then two batches.
#define TT_NPF_SUM_PARTS_BYTES (TT_NPF_ROW_OUT_BYTES + 2u * TT_NPF_SUM_BATCH * TT_NPF_SUM_ROW_BYTES)

#define TT_EP32_KIND_NPF_SUMS 75u

// A tile's sums (one core): the pass's rows from `first`, `rows` of them, each row's records and its sum where the
// stores at stores_addr say (TtNpfStores) and its routes and the experts at experts_addr (TtNpfExpert,
// TT_NPF_EXPERT_PLACES) say which column holds each record. It keeps two chunks of routes at routes_addr
// (TT_NOC_MAX_BULK_BYTES each) and reads TT_NPF_SUM_BATCH rows' records at a time into one batch of parts_addr
// (TT_NPF_SUM_PARTS_BYTES) while it adds the batch in the other: a pair of records an ELWADD a source register's
// eight rows, both unpackers filling. The sums are packed to out_addr (a batch of TT_NPF_ROW_OUT_BYTES) and leave
// from there. Every L1 address a 64 B line's.
// With go_addr it sums `passes` passes, each once its go is there (TtNpfGo), and then writes the pass to the line at
// done_addr of the tile done_coord, from the line after its go's; stores_addr is then two stores, a pass's by its
// parity.
// cycles_addr takes the job's cycles, those it waited for records, those it added and packed, and those it waited
// for its sums' writes.
// With counted_addr (no go_addr then) only the lap's rows that count are summed (TtNpfCounted, the words of the
// line there in channel 0, its segments' first, the stores' home_rows the home's rows): the tile reads no route
// and no record of any other row of its own and writes its sum as zeros.
struct TtNpfSumsJob {
    uint32_t nonce;
    uint32_t start;
    uint32_t kind;
    uint32_t first;
    uint32_t rows;
    uint32_t stores_addr;
    uint32_t experts_addr;
    uint32_t routes_addr;
    uint32_t parts_addr;
    uint32_t out_addr;
    uint32_t cycles_addr;
    uint32_t passes;
    uint32_t go_addr;
    uint32_t done_coord;
    uint32_t done_addr;
    uint32_t counted_addr;
};
static_assert(TT_EP32_JOB_HEADER_OK(TtNpfSumsJob) && sizeof(TtNpfSumsJob) <= TT_EP32_JOB_BYTES);

#define TT_EP32_KIND_NPF_PLAN 76u

// A chip's plan tile (one core; npf_plan.h): `passes` passes of `rows` rows, one after another. For each it counts
// the rows of every expert from the routes in DRAM (TtNpfStores at stores_addr), plans the chains and their rounds over
// the units tiles (TtNpfLayout at layout_addr, the experts' places at experts_addr), writes each tile its units, sorts
// the routes by expert through its work area into the units' lists in DRAM, and gives every units tile its go once
// all have answered the pass before at done_addr (a line a units tile, then a line a sums tile); the sums tiles then
// get their gos for the pass before. So a pass's plan runs under the units of the pass before and its sums under the
// units of the pass after: stores_addr is TT_NPF_STORE_PLACES stores, and a pass's lists are its parity's, as the
// tiles' lists and the units' lists in DRAM are. work_addr is work_bytes of L1, lines. cycles_addr takes the job's
// cycles, then those of its counting, its planning, its units' writes, its sorting, and its waits for the units tiles
// and for the sums tile. With posted_addr the passes come while the job runs: the word there in the tile's L1 is the
// count the host has posted, each one's segments and tokens in place before it counts, and the plan gives the
// stage that brings the rows in no pass past it.
// With stream_passes the experts are read once for several passes: a stream takes every pass whose routes are in
// when its plan starts, that many at most, and the units tiles' gos count streams. A unit's list then names a row
// of pass p as row (p % site_places) * rows + its own of the ring the rows' x and records make of the passes'
// places (the layout's site_places, each exactly its rows' bytes), which the units tiles' stores all start at; the
// sums tiles take the stream's passes one after another once every units tile has answered it. With stream_behind
// (a stage of npf_plan.h's, from 1) a stream also waits for the passes that stage has answered, which are in the
// chip and soon routed: under load a stream then serves several passes and the experts are read less often, and a
// pass with none behind it waits for nothing.
struct TtNpfPlanJob {
    uint32_t nonce;
    uint32_t start;
    uint32_t kind;
    uint32_t rows;
    uint32_t passes;
    uint32_t stores_addr;
    uint32_t experts_addr;
    uint32_t layout_addr;
    uint32_t done_addr;
    uint32_t work_addr;
    uint32_t work_bytes;
    uint32_t cycles_addr;
    uint32_t posted_addr;
    uint32_t stream_passes;
    uint32_t stream_behind;
};
static_assert(TT_EP32_JOB_HEADER_OK(TtNpfPlanJob) && sizeof(TtNpfPlanJob) <= TT_EP32_JOB_BYTES);

// A scan chip's plan tile for one source layer (a TtNpfPlanJob; `rows`, experts_addr and posted_addr unused): the
// layout's units tiles are scan tiles (TtNpfScanJob), its TT_NPF_STAGE_IN tile the lander of the source's operands
// and its TT_NPF_STAGE_OUT tile the sender of the rows' selections (TtNpfLinkJob's scan). The lander takes a pass
// while the scan tiles are within the operands' two places of it, the scan tiles once it has landed, the sender
// once all have answered it. work_addr is the lines the gos go from. cycles_addr takes the job's cycles and, at
// TtNpfPlanJob's place for it, when its first pass left.
#define TT_EP32_KIND_NPF_SCAN_PLAN 94u

#define TT_EP32_KIND_NPF_ROUTER 77u

// A router tile (BRISC, TRISC1 and TRISC2): group `group` of the layer's experts, TT_DSV41_ROUTER_EXPERTS of them,
// over the whole K, as the tree's router scores them a slice of K at a time: its gate's tiles resident at
// weights_addr (the group's TT_DSV41_BLOCK_CHIPS slices, TT_DSV41_ROUTER_WEIGHTS_BYTES each, dsv41_router_weights)
// and its biases at bias_addr (a plane of TT_DSV41_ROUTER_PIECE_VALUES FP32, each expert's on every row), an image
// row's (its batch's marks) at bias_vl_addr alike. The pass's
// rows from `first`, `rows` of them, TT_NPF_ROUTER_BATCH at a time (first a whole batch's): a batch's sections
// and scales from DRAM (TtNpfStores at stores_addr), under the logits of the batch before; the
// tree's logits on TRISC2 a slice at a time, each piece's partials where the tree's reducer takes them; the reducer
// (score with the row's scale, the best six, candidates) a piece at a time; and the batch's candidates to DRAM.
// work_addr is npf_router_work_bytes of L1, lines.
// With go_addr the job is `passes` passes, each at a plan tile's go (TtNpfGo), a pass's stores its own of the
// TT_NPF_STORE_PLACES at stores_addr; once a batch's candidates are in DRAM it writes the batches it has done since the
// job began (a line, the count its first word) to progress_addr of the tile progress_coord, a merge tile's.
// cycles_addr takes the job's cycles, then those it waited for rows, those of its scales, of its logits and of its
// reducer, and those it waited for a go.
struct TtNpfRouterJob {
    uint32_t nonce;
    uint32_t start;
    uint32_t kind;
    uint32_t group;
    uint32_t first;
    uint32_t rows;
    uint32_t stores_addr;
    uint32_t weights_addr;
    uint32_t bias_addr;
    uint32_t work_addr;
    uint32_t cycles_addr;
    uint32_t passes;
    uint32_t go_addr;
    uint32_t progress_coord;
    uint32_t progress_addr;
    uint32_t bias_vl_addr;
};
static_assert(TT_EP32_JOB_HEADER_OK(TtNpfRouterJob));
// A router tile's work area: two batches as read (TT_NPF_BATCH_X_BYTES), each piece's reducer input (the slices'
// partials and the scales' plane), a batch's candidates, TRISC2's call, its progress line, and the biases' plane
// of a piece of text and image rows.
constexpr uint32_t npf_router_plane_bytes = TT_DSV41_ROUTER_PIECE_VALUES * 4u;
constexpr uint32_t npf_router_input_bytes = (TT_DSV41_BLOCK_CHIPS + 1u) * npf_router_plane_bytes;
constexpr uint32_t npf_router_work_bytes = 2u * TT_NPF_BATCH_X_BYTES +
                                           TT_DSV41_ROUTER_MAX_PIECES * npf_router_input_bytes +
                                           TT_NPF_CANDIDATES_BYTES + 128u + npf_router_plane_bytes;

// A row's streams as a site takes them: each chunk of TT_DSV41_MHC_COLS columns its TT_DSV41_MHC_STREAMS streams'
// values, BF16 (so a place's TT_DSV41_HC_K values lie together), then a line whose first word is the values' sum of
// squares, FP32, as the site that made them totals it. And a row's mix (TtDsv41MhcMix) in two lines.
#define TT_NPF_STREAMS_VALUES_BYTES (TT_DSV41_MHC_STREAMS * TT_DSV41_DIM * 2u)
#define TT_NPF_STREAMS_BYTES (TT_NPF_STREAMS_VALUES_BYTES + 64u)
// The word after a streams record's sum of squares marks the row: TT_NPF_ROW_IMAGE on a row of an image's span,
// set by the host in the row it stages. A site hands the mark on to the streams it makes and to its batch's marks,
// and Engram's site shuts a marked row's gates.
#define TT_NPF_STREAMS_MARK_WORD 1u
#define TT_NPF_ROW_IMAGE 1u
#define TT_NPF_MIX_BYTES 128u
#define TT_NPF_MIXES_CHUNK (TT_NOC_MAX_BULK_BYTES / TT_NPF_MIX_BYTES)
static_assert(sizeof(TtDsv41MhcMix) <= TT_NPF_MIX_BYTES);

#define TT_EP32_KIND_NPF_SITE 79u

// A site tile (BRISC and TRISC1): the tree's mHC site (DSV41_MATH_SITE) over whole rows, the pass's rows from
// `first`, `rows` of them (whole TT_NPF_SITE_GRAINs, so a batch's rows go over several tiles). A row's streams, the
// sublayer's output y (its sum, BF16, at the stores' sum_addr) and its mix from DRAM (TtNpfStores at stores_addr); the
// streams expanded by the mix and y, to streams_out_addr with their sum of squares; and the next sublayer's x, the new
// streams collapsed by the mix's pre times the norm's weights (norm_addr, TT_DSV41_DIM FP32), packed to BFP8 with the
// row's scale, its norm's inverse RMS: the row to x_addr and its slices to its batch at sections_addr. work_addr is
// npf_site_work_bytes of L1. With go_addr the job is `passes` passes, each at a plan tile's go (TtNpfGo, a line for its
// answer after it), a pass's stores its own of the TT_NPF_STORE_PLACES at stores_addr, answered at done_addr of the
// tile done_coord once the pass's rows are in DRAM. cycles_addr takes the job's cycles, then those it waited for rows,
// those of its site passes, of its packs and scales, those it waited for writes, those it waited for a go and those of
// Engram's gates. With engram_addr the site is Engram's add (dsv41_engram.h, as the tree's summers run it): what
// sum_addr holds a row is the row's value where y is and its keys after it (TT_NPF_ENGRAM_KV_BYTES, the keys laid as a
// row's streams' values are), engram_addr the gate weights in L1 (TT_NPF_ENGRAM_W_BYTES, F32, laid alike). The row's
// gates are its mix's post, comb is the identity and the mix's pre is kept, so each stream leaves with its gate
// times the value added and x is of those.
#define TT_NPF_ENGRAM_KV_BYTES (TT_NPF_ROW_OUT_BYTES + TT_NPF_STREAMS_VALUES_BYTES)
#define TT_NPF_ENGRAM_W_BYTES (TT_DSV41_MHC_STREAMS * TT_DSV41_DIM * 4u)
struct TtNpfSiteJob {
    uint32_t nonce;
    uint32_t start;
    uint32_t kind;
    uint32_t first;
    uint32_t rows;
    uint32_t stores_addr;
    uint32_t norm_addr;
    uint32_t work_addr;
    uint32_t cycles_addr;
    uint32_t passes;
    uint32_t go_addr;
    uint32_t done_coord;
    uint32_t done_addr;
    uint32_t engram_addr;
};
static_assert(TT_EP32_JOB_HEADER_OK(TtNpfSiteJob));
// A site tile's work area: two rows as read (streams, then y or Engram's value and keys), two chunks of mixes, two
// rows' new streams, a row's x in FP32, two rows' x as written, a row's chunks' squares (x's, then the streams'),
// two batches' exponents and scales, and for Engram a place's sums as packed and the row's mix.
constexpr uint32_t npf_site_work_bytes =
    2u * (TT_NPF_STREAMS_BYTES + TT_NPF_ENGRAM_KV_BYTES) + 2u * TT_NOC_MAX_BULK_BYTES + 2u * TT_NPF_STREAMS_BYTES +
    TT_DSV41_DIM * 4u + 2u * TT_NPF_ROW_BYTES + 2u * TT_DSV41_DIM / TT_DSV41_MHC_COLS * 64u +
    2u * TT_DSV41_BLOCK_CHIPS * TT_DSV41_ROUTER_X_EXPONENTS + 2u * TT_NPF_BATCH_SCALES_BYTES +
    TT_DSV41_ENGRAM_SCRATCH_BYTES + TT_NPF_MIX_BYTES;

#define TT_EP32_KIND_NPF_MIX 80u

// The rows a mix tile takes through the places before it writes their mixes, and a place's hc_fn as its dots take
// it: TT_DSV41_HC_DOT_PLANES planes a K block (dsv41_hc_dot_planes).
#define TT_NPF_MIX_BLOCK_ROWS 512u
#define TT_NPF_PLANES_BYTES (TT_DSV41_HC_K_BLOCKS * TT_DSV41_HC_DOT_PLANES * TT_DSV41_HC_BLOCK_DATUMS * 2u)

// A mix tile (BRISC and TRISC1): the mixes of the pass's rows from `first` (a whole chunk of mixes'), `rows` of
// them in whole banks of TT_DSV41_HC_BANK_ROWS, from their streams in DRAM (TtNpfStores at stores_addr,
// streams_addr). A row's 24 dots of hc_fn against its streams on the FPU, the tree's planes form (hc_dots): place
// p's planes (TT_NPF_PLANES_BYTES) from channel p at planes_addr once a block of TT_NPF_MIX_BLOCK_ROWS rows, each
// bank's rows' slices of that place from DRAM, the dots added in Dst to those of the places before (a bank's Dst
// rows kept in L1 between places); a dot is its two halves' sums. Then the rows' inverse RMS from the streams' sum
// of squares in their records, the tree's Sinkhorn (mhc_mix_math) under the params at params_addr
// (TtDsv41MhcParams), and a chunk of mixes to mixes_addr. work_addr is npf_mix_work_bytes of L1.
// With go_addr the job is `passes` passes at a plan tile's gos, as a site tile's (TtNpfSiteJob).
// cycles_addr takes the job's cycles, then those it waited for rows and planes, those of its dots, those of its
// sums and mixes, and those it waited for a go.
struct TtNpfMixJob {
    uint32_t nonce;
    uint32_t start;
    uint32_t kind;
    uint32_t first;
    uint32_t rows;
    uint32_t stores_addr;
    uint32_t planes_addr;
    uint32_t params_addr;
    uint32_t work_addr;
    uint32_t cycles_addr;
    uint32_t passes;
    uint32_t go_addr;
    uint32_t done_coord;
    uint32_t done_addr;
};
static_assert(TT_EP32_JOB_HEADER_OK(TtNpfMixJob));
// A bank's dots in Dst, FP32 rows.
constexpr uint32_t npf_mix_bank_bytes = TT_DSV41_HC_BANK_ROWS / 8u * TT_DSV41_HC_FACE_ROWS * 64u;
// A mix tile's work area: a place's planes, two banks' slices and their records' last lines, a block's banks' dots
// and its rows' sums of squares, the Sinkhorn's in and out, and two chunks of mixes.
constexpr uint32_t npf_mix_work_bytes = TT_NPF_PLANES_BYTES + 2u * TT_DSV41_HC_BANK_ROWS * (TT_DSV41_HC_K * 2u + 64u) +
                                        TT_NPF_MIX_BLOCK_ROWS / TT_DSV41_HC_BANK_ROWS * npf_mix_bank_bytes +
                                        TT_NPF_MIX_BLOCK_ROWS * 4u + (TT_DSV41_MHC_MIX_IN + TT_DSV41_MHC_DOTS) * 256u +
                                        2u * TT_NOC_MAX_BULK_BYTES;

#define TT_EP32_KIND_NPF_Q 81u

// The attention's q unit: TT_NPF_UNIT_ROWS rows held in a tile, the dense weights streamed past them a bank at a
// time, as an expert unit takes its expert. The tree's column jobs (TtDsv41SharedJob) in its places' order, so its
// proxies and its weights' sections hold: place p's q_a jobs (dsv41_qkv_chunks tiles each), then its kv job, each
// over the K of x in sections of TT_NPF_Q_FRONT_SECTION_CHUNKS K chunks, as the gather lays the rows' x. A bank is
// one such section of a job's 4 tiles, and a job's banks follow one another in the unit's stream, job after job.
// A chain's first tile reads its banks ahead of the one its matmul takes, a read waiting its turn at its endpoint
// behind the experts' stream: a q tile one bank, and a wo_a, wo_b or wkv tile TT_NPF_DENSE_BANK_AHEAD. A ring is
// two slots more than the banks ahead.
#define TT_NPF_BANK_SLOTS 3u
#define TT_NPF_DENSE_BANK_AHEAD 3u
#define TT_NPF_DENSE_BANK_SLOTS (TT_NPF_DENSE_BANK_AHEAD + 2u)
#define TT_NPF_Q_FRONT_SECTION_CHUNKS TT_DSV41_PF_UNIT_X_SECTION_CHUNKS
#define TT_NPF_Q_FRONT_BANK_BYTES dsv41_shared_w_section_bytes(TT_NPF_Q_FRONT_SECTION_CHUNKS)
#define TT_NPF_Q_FRONT_JOB_BANKS (TT_DSV41_GATE_UP_K_TILES / TT_NPF_Q_FRONT_SECTION_CHUNKS)
#define TT_NPF_Q_FRONT_JOBS (TT_DSV41_QKV_Q_A_JOBS + 1u)
#define TT_NPF_Q_FRONT_BANKS (TT_DSV41_BLOCK_CHIPS * TT_NPF_Q_FRONT_JOBS * TT_NPF_Q_FRONT_JOB_BANKS)
// Then q_b: the places' q_a its x, a place's a section as the tree's (TT_DSV41_Q_B_SECTION_CHUNKS). A job's 4 tiles
// are one chunk (16 dims) of 4 heads, job c * TT_NPF_Q_B_CHUNK_JOBS + i chunk c of heads 4 i to 4 i + 3, so a
// chunk's jobs follow one another and a row's q leaves the tile a chunk at a time; a bank is half a job's K.
#define TT_NPF_Q_B_SECTION_BYTES dsv41_shared_w_section_bytes(TT_DSV41_Q_B_SECTION_CHUNKS)
#define TT_NPF_Q_B_BANK_SECTIONS (TT_DSV41_BLOCK_CHIPS / 2u)
#define TT_NPF_Q_B_BANK_BYTES (TT_NPF_Q_B_BANK_SECTIONS * TT_NPF_Q_B_SECTION_BYTES)
#define TT_NPF_Q_B_JOB_BANKS 2u
#define TT_NPF_Q_B_CHUNK_JOBS (TT_DSV41_HEADS / TT_DSV41_SHARED_TILES)
#define TT_NPF_Q_B_JOBS (TT_DSV41_ATTN_CHUNKS * TT_NPF_Q_B_CHUNK_JOBS)
#define TT_NPF_Q_B_BANKS (TT_NPF_Q_B_JOBS * TT_NPF_Q_B_JOB_BANKS)
// A source layer's unit (`compress`) has the compressor's column jobs between the two, each as a kv job: its kv's
// (compressor.wkv), a place after another, then its gate's (wgate).
#define TT_NPF_Q_COMPRESS_BANKS (TT_DSV41_COMPRESS_JOBS * TT_DSV41_BLOCK_CHIPS * TT_NPF_Q_FRONT_JOB_BANKS)
constexpr uint32_t npf_q_front_banks(bool compress) {
    return TT_NPF_Q_FRONT_BANKS + (compress ? TT_NPF_Q_COMPRESS_BANKS : 0u);
}
// And after q_b the indexer's q jobs (indexer.wq_b), each as a q_b job: job c * TT_DSV41_BLOCK_CHIPS + p dim chunk
// c of place p's 4 heads, so a dim chunk's jobs follow one another and it leaves the tile as the scan's spans
// hold it (TtNpfScanJob).
#define TT_NPF_Q_INDEX_JOBS (TT_DSV41_INDEX_Q_JOBS * TT_DSV41_BLOCK_CHIPS)
constexpr uint32_t npf_q_b_banks(bool compress) {
    return TT_NPF_Q_B_BANKS + (compress ? TT_NPF_Q_INDEX_JOBS * TT_NPF_Q_B_JOB_BANKS : 0u);
}
constexpr uint32_t npf_q_unit_banks(bool compress) {
    return npf_q_front_banks(compress) + npf_q_b_banks(compress);
}
constexpr uint32_t npf_q_unit_bytes(bool compress) {
    return npf_q_front_banks(compress) * TT_NPF_Q_FRONT_BANK_BYTES + npf_q_b_banks(compress) * TT_NPF_Q_B_BANK_BYTES;
}
// The unit's bank b: its bytes and where it starts in the unit's stream.
constexpr uint32_t npf_q_bank_bytes(uint32_t b, bool compress) {
    return b < npf_q_front_banks(compress) ? TT_NPF_Q_FRONT_BANK_BYTES : TT_NPF_Q_B_BANK_BYTES;
}
constexpr uint32_t npf_q_bank_at(uint32_t b, bool compress) {
    const uint32_t front = npf_q_front_banks(compress);
    return b < front ? b * TT_NPF_Q_FRONT_BANK_BYTES
                     : front * TT_NPF_Q_FRONT_BANK_BYTES + (b - front) * TT_NPF_Q_B_BANK_BYTES;
}
#define TT_NPF_Q_BANK_BYTES TT_NPF_Q_B_BANK_BYTES
static_assert(TT_DSV41_GATE_UP_K_TILES % TT_NPF_Q_FRONT_SECTION_CHUNKS == 0u && TT_NPF_Q_FRONT_BANK_BYTES % 64u == 0u &&
              TT_NPF_Q_B_BANK_BYTES % 64u == 0u && TT_NPF_Q_FRONT_BANK_BYTES <= TT_NPF_Q_BANK_BYTES &&
              TT_NPF_Q_B_JOB_BANKS * TT_NPF_Q_B_BANK_SECTIONS * TT_DSV41_Q_B_SECTION_CHUNKS == TT_DSV41_Q_B_K_TILES &&
              TT_DSV41_HEADS % TT_DSV41_SHARED_TILES == 0u);
// A row's q in DRAM as the attention core takes it (TT_DSV41_ATTN_Q_BYTES: each chunk's heads' exponents, then
// their datums), then a line with its score scale (FP32 bits); a chunk's piece of it as a q tile stages it (its
// heads' exponents, then their datums); a row's window entry in a whole number of lines; and a position's RoPE rows
// (its last TT_DSV41_MERGE_ROPE_CHUNKS chunks' pairs, each pair's cosine then sine, FP32).
#define TT_NPF_Q_BYTES (TT_DSV41_ATTN_Q_BYTES + 64u)
#define TT_NPF_Q_PIECE_BYTES (TT_DSV41_HEADS * (1u + TT_MVMUL_TILE_DIM))
#define TT_NPF_ENTRY_BYTES ((TT_DSV41_WINDOW_ENTRY_BYTES + 63u) / 64u * 64u)
#define TT_NPF_ROPE_BYTES (TT_DSV41_MERGE_ROPE_CHUNKS * TT_MVMUL_TILE_DIM * 4u)
#define TT_NPF_Q_ROPE_CHUNK (TT_DSV41_ATTN_CHUNKS - TT_DSV41_MERGE_ROPE_CHUNKS)
static_assert(TT_NPF_Q_BYTES % 64u == 0u && TT_NPF_Q_PIECE_BYTES % 64u == 0u &&
              TT_NPF_UNIT_ROWS * TT_NPF_ROPE_BYTES == TT_NOC_MAX_BULK_BYTES);
// A place's q_a of a unit's rows as q_b's x section, and a row's kv as the window entry's maker takes it (BFP8, its
// chunks' exponents then their datums).
#define TT_NPF_Q_LORA_SECTION_BYTES dsv41_shared_x_section_bytes(TT_DSV41_Q_A_CHUNKS, TT_DSV41_PF_UNIT_MAX_BLOCKS)
#define TT_NPF_KV_BLOCK_BYTES (TT_DSV41_HEAD_DIM / TT_MVMUL_TILE_DIM * (1u + TT_MVMUL_TILE_DIM))

// A q tile (BRISC and TRISC1): the pass's rows from `first`, `rows` of them in whole units, their x from DRAM
// (TtNpfStores at stores_addr, x_addr). The unit's banks (npf_q_unit_banks, one after another) come from
// weights_addr of the DRAM endpoint weights_coord, or with TT_NPF_UNIT_FED from the chain's feeder, and with
// TT_NPF_UNIT_FEEDS go on to its follower (`chain`, the counts lines as an expert unit's: this tile's at counts_addr
// with a line after it to post from). q_norm's weights are at norm_addr ([place][q_a job][tile][16] FP32) and
// kv_norm's at kv_norm_addr (FP32 a dim). It writes each row's q with its score scale (q_addr), RoPE on its last
// chunks by the rows' positions' rows (rope_addr), and each row's window entry (entries_addr). With `compress` (a
// source layer's) it also runs the compressor's column jobs and writes each row's blocks of them (compress_addr).
// work_addr is npf_q_work_bytes of L1. With go_addr the job is `passes` passes at a plan tile's gos, as a site
// tile's (TtNpfSiteJob). cycles_addr takes the job's cycles, then those it waited for banks, those of its gathers,
// those of q_a and kv, those of its entries, those of q_b's matmuls, those of q_b's outputs, those it waited for
// writes, those it waited for a go, those it waited for its follower, and those of a source layer's index jobs.
// With `parts` the tile takes that many of each unit's TT_NPF_Q_STREAM_PARTS from `part`, all places of the front or
// all chunks of q_b, weights_addr still the unit's stream: a front part leaves its places in the unit's parts at
// the stores' q_parts_addr, and a q_b part reads the places' q_a there, the part with q_b's first chunk also their
// columns and squares, of which it makes the rows' entries and scales. A source layer's unit has
// TT_NPF_Q_SOURCE_PARTS: past those its compressor's, part TT_NPF_Q_STREAM_PARTS + k * TT_DSV41_BLOCK_CHIPS + p job
// k's place p, taken in whole batches of npf_rows_batch_tiles tiles, each of which writes its half of the rows'
// block k; then its indexer's dim chunks, which read the places' q_a as q_b's parts do, the first also the places'
// index head weights, which a front part leaves with its squares.
struct TtNpfQJob {
    uint32_t nonce;
    uint32_t start;
    uint32_t kind;
    uint32_t first;
    uint32_t rows;
    uint32_t stores_addr;
    uint32_t weights_coord;
    uint32_t weights_addr;
    uint32_t norm_addr;
    uint32_t kv_norm_addr;
    uint32_t counts_addr;
    uint32_t chain;
    uint32_t from_coord;
    uint32_t from_counts;
    uint32_t to_coord;
    uint32_t to_counts;
    uint32_t work_addr;
    uint32_t cycles_addr;
    uint32_t passes;
    uint32_t go_addr;
    uint32_t done_coord;
    uint32_t done_addr;
    uint32_t compress;
    uint32_t part;
    uint32_t parts;
};
static_assert(TT_EP32_JOB_HEADER_OK(TtNpfQJob));
// DRAM writes a q tile holds at once: a row's entry, its q's last line and its compressor blocks.
#define TT_NPF_Q_WRITES (3u * TT_NPF_UNIT_ROWS)
// A q tile's work area: the unit's x in sections; its rows as DRAM holds them, in whose place go, once the x is
// laid, the kv jobs' columns, the rows' kv, a batch of q_b jobs' columns, two chunks' pieces, the rows' RoPE rows as
// DRAM holds them and by chunk, and a q_b job's words; the ring; the places' q_a; a q_a job's scratch (its tile 0
// and a pass of squares); the rows' entries and their q's last lines; an entry's sum of squares; the writes it
// holds; a line a row of a job's squares, a place's, the row's and its scale; and the pass's segments. A source
// layer's compressor columns and its rows' blocks of them go where the two chunks' pieces do: the columns where
// the even chunks', the blocks where the odd ones', which the blocks have left for DRAM before q_b's chunk 1. Its
// rows' index head weights (FP32, [place][row][head of the place]) are a place of their own, and after q_b the
// pieces' place holds an index job's pieces, two dim chunks of the quads' spans and the quads' weights
// (npf_q_index_bytes).
constexpr uint32_t npf_q_x_bytes =
    TT_DSV41_GATE_UP_K_TILES / TT_NPF_Q_FRONT_SECTION_CHUNKS *
    dsv41_pf_unit_x_section_bytes(TT_DSV41_PF_UNIT_OUT_HIDDEN, TT_DSV41_PF_UNIT_MAX_BLOCKS);
constexpr uint32_t npf_q_kv_columns_bytes = TT_DSV41_HEAD_DIM / TT_MVMUL_TILE_DIM * TT_NPF_UNIT_ROWS * 32u;
constexpr uint32_t npf_q_job_columns_bytes = TT_DSV41_SHARED_TILES * TT_NPF_UNIT_ROWS * 32u;
constexpr uint32_t npf_q_held_bytes = npf_q_kv_columns_bytes + TT_NPF_UNIT_ROWS * TT_NPF_KV_BLOCK_BYTES +
                                      4u * npf_q_job_columns_bytes + 2u * TT_NPF_UNIT_ROWS * TT_NPF_Q_PIECE_BYTES +
                                      2u * TT_NPF_UNIT_ROWS * TT_NPF_ROPE_BYTES + 2u * npf_q_job_columns_bytes;
constexpr uint32_t npf_q_work_bytes =
    npf_q_x_bytes + TT_NPF_UNIT_ROWS * TT_NPF_ROW_BYTES + TT_NPF_BANK_SLOTS * TT_NPF_Q_BANK_BYTES +
    TT_DSV41_BLOCK_CHIPS * TT_NPF_Q_LORA_SECTION_BYTES + 2u * TT_NPF_UNIT_ROWS * 64u +
    TT_NPF_UNIT_ROWS * (TT_NPF_ENTRY_BYTES + 64u) + 256u + TT_NPF_UNIT_ROWS * TT_DSV41_INDEX_HEADS * 4u +
    TT_NPF_Q_WRITES * 20u + 4u * TT_NPF_UNIT_ROWS * 4u + TT_NPF_SEGMENTS_BYTES;
// A dim chunk of a quad's span as a q tile stages it: its pairs' exponents, then their datums.
constexpr uint32_t npf_q_index_span_bytes = TT_DSV41_SCAN_PAIRS * (1u + TT_MVMUL_TILE_DIM / 2u);
constexpr uint32_t npf_q_index_pieces_bytes =
    (TT_NPF_UNIT_ROWS / TT_DSV41_MIN_USER_ROWS * dsv41_index_piece_bytes(TT_DSV41_MIN_USER_ROWS) + 63u) / 64u * 64u;
constexpr uint32_t npf_q_index_chunk_bytes = TT_NPF_UNIT_ROWS / TT_DSV41_MIN_USER_ROWS * 2u * npf_q_index_span_bytes;
constexpr uint32_t npf_q_index_bytes = npf_q_index_pieces_bytes + 2u * npf_q_index_chunk_bytes +
                                       TT_NPF_UNIT_ROWS / TT_DSV41_MIN_USER_ROWS * 2u * TT_DSV41_SCAN_W_SPAN_BYTES;
// A unit's stream in parts, so that it comes into the chip over as many tiles (TtNpfQJob's `parts`): a place of the
// front each, then a chunk of q_b each. And what the front's parts leave q_b's in DRAM a unit: the places' q_a
// sections, then their kv jobs' columns, then their rows' squares (FP32 a row).
#define TT_NPF_Q_STREAM_PARTS (TT_DSV41_BLOCK_CHIPS + TT_DSV41_ATTN_CHUNKS)
#define TT_NPF_Q_COMPRESS_PARTS (TT_DSV41_COMPRESS_JOBS * TT_DSV41_BLOCK_CHIPS)
#define TT_NPF_Q_COMPRESS_BATCH (TT_DSV41_BLOCK_CHIPS / 2u)
#define TT_NPF_Q_SOURCE_PARTS (TT_NPF_Q_STREAM_PARTS + TT_NPF_Q_COMPRESS_PARTS + TT_DSV41_INDEX_Q_JOBS)
// Whether `parts` parts from `part` are a q tile's: of one kind, a compressor's in whole batches.
constexpr bool npf_q_parts_ok(uint32_t part, uint32_t parts, bool compress) {
    constexpr uint32_t compress_at = TT_NPF_Q_STREAM_PARTS, index_at = compress_at + TT_NPF_Q_COMPRESS_PARTS;
    const uint32_t end = part + parts;
    if (part < TT_DSV41_BLOCK_CHIPS) {
        return end <= TT_DSV41_BLOCK_CHIPS;
    }
    if (part < compress_at) {
        return end <= compress_at;
    }
    if (!compress || part >= TT_NPF_Q_SOURCE_PARTS) {
        return false;
    }
    if (part >= index_at) {
        return end <= TT_NPF_Q_SOURCE_PARTS;
    }
    return end <= index_at && (part - compress_at) % TT_NPF_Q_COMPRESS_BATCH == 0u &&
           parts % TT_NPF_Q_COMPRESS_BATCH == 0u;
}
constexpr uint32_t npf_q_parts_kv_at = TT_DSV41_BLOCK_CHIPS * TT_NPF_Q_LORA_SECTION_BYTES;
constexpr uint32_t npf_q_parts_squares_at = npf_q_parts_kv_at + npf_q_kv_columns_bytes;
// And of a source layer's unit the places' index head weights (FP32, [place][row][head of the place]).
constexpr uint32_t npf_q_parts_index_w_at = npf_q_parts_squares_at + TT_DSV41_BLOCK_CHIPS * TT_NPF_UNIT_ROWS * 4u;
constexpr uint32_t npf_q_index_w_bytes = TT_NPF_UNIT_ROWS * TT_DSV41_INDEX_HEADS * 4u;
#define TT_NPF_Q_PARTS_BYTES (npf_q_parts_index_w_at + npf_q_index_w_bytes)
static_assert(TT_NPF_Q_PARTS_BYTES % 64u == 0u && npf_q_index_w_bytes % (64u * TT_DSV41_BLOCK_CHIPS) == 0u &&
              TT_DSV41_BLOCK_CHIPS * TT_NPF_UNIT_ROWS * 4u <= TT_NPF_UNIT_ROWS * 64u);
static_assert(npf_q_held_bytes <= TT_NPF_UNIT_ROWS * TT_NPF_ROW_BYTES &&
              npf_q_kv_columns_bytes <= TT_NPF_UNIT_ROWS * TT_NPF_Q_PIECE_BYTES &&
              TT_DSV41_COMPRESS_ROW_BYTES <= TT_NPF_Q_PIECE_BYTES &&
              TT_NPF_UNIT_ROWS <= TT_DSV41_Q_A_SQUARES_PASS_ROWS &&
              npf_q_index_bytes <= 2u * TT_NPF_UNIT_ROWS * TT_NPF_Q_PIECE_BYTES && npf_q_index_span_bytes % 64u == 0u &&
              TT_NPF_UNIT_ROWS % TT_DSV41_MIN_USER_ROWS == 0u);
// Where the work area keeps a unit's rows' kv (TT_NPF_KV_BLOCK_BYTES a row), its places' q_a sections and its rows'
// score scales (FP32 bits).
constexpr uint32_t npf_q_kv_at = npf_q_x_bytes + npf_q_kv_columns_bytes;
constexpr uint32_t npf_q_lora_at =
    npf_q_x_bytes + TT_NPF_UNIT_ROWS * TT_NPF_ROW_BYTES + TT_NPF_BANK_SLOTS * TT_NPF_Q_BANK_BYTES;
constexpr uint32_t npf_q_scales_at = npf_q_work_bytes - TT_NPF_SEGMENTS_BYTES - TT_NPF_UNIT_ROWS * 4u;

#define TT_EP32_KIND_NPF_CORE 82u

// A row's o in DRAM: its head groups' in turn, each as a merger packs it (TT_DSV41_MERGE_OUT_BYTES, the K of the
// group's wo_a: its chunks' heads' exponents, then their datums).
#define TT_NPF_O_BYTES (TT_DSV41_HEADS / TT_DSV41_GROUP_HEADS * TT_DSV41_MERGE_OUT_BYTES)
static_assert(TT_NPF_O_BYTES % 64u == 0u);

// A core tile (BRISC, TRISC1 and TRISC2): the attention core of the pass's rows from `first`, `rows` of them (any
// count from any row, so a pass's rows go over as many tiles as a stage has), one row after another: the tree's
// unit (TtDsv41AttnJob, its partial a head group after another) over
// the row's q (q_addr) and its window, then its head groups' merges (TtDsv41MergeJob) under the heads' sinks at
// sinks_addr ([head][16] FP32) and the row's RoPE rows (rope_addr), the row's o to o_addr. The window is the tree's
// ring in a unit's layout, kept in the tile: a row's entry (entries_addr) goes to its position's slot before the
// row's unit, which masks the slots that hold none of the row's TT_DSV41_WINDOW positions (dsv41_window_run). The
// rows' prompts and positions are the pass's segments (TtNpfSegment): where a segment or the tile's rows start, the
// ring is the prompt's from DRAM (empty at position 0) with the entries of the segment's rows before, and where a
// segment ends the ring goes to DRAM (the segment's ring_out). With `selected` (a reuse layer's) the row's unit also
// takes its selection (selected_addr): a count and that many entries of its source's main KV, whose pages are the
// segment's table (the tree's: dsv41_kv_chunk); the entries are gathered and converted as a unit of the tree's does
// (TtDsv41GatherSection, TtDsv41KvJob) into sections after the window's. work_addr is npf_core_work_bytes of L1.
// With go_addr the job is `passes` passes at a plan tile's gos, as a site tile's (TtNpfSiteJob). cycles_addr
// takes the job's cycles, then those it waited for rows, those of its units, those of its merges, those it waited
// for writes, those it waited for a go, those of its selections' gathers and those of the gathers and the
// conversions.
struct TtNpfCoreJob {
    uint32_t nonce;
    uint32_t start;
    uint32_t kind;
    uint32_t first;
    uint32_t rows;
    uint32_t stores_addr;
    uint32_t sinks_addr;
    uint32_t work_addr;
    uint32_t cycles_addr;
    uint32_t passes;
    uint32_t go_addr;
    uint32_t done_coord;
    uint32_t done_addr;
    uint32_t selected;
};
static_assert(TT_EP32_JOB_HEADER_OK(TtNpfCoreJob));
// A row's selection in DRAM: its count in a line, then TT_DSV41_SELECT_TOP entries, the first `count` its own.
#define TT_NPF_SELECTION_BYTES (64u + TT_DSV41_SELECT_TOP * 4u)
// A core tile's unit's tiles at most, and its selection's conversion sections.
#define TT_NPF_CORE_TILES (TT_DSV41_WINDOW_TILES + TT_DSV41_SELECTED_TILES)
#define TT_NPF_CORE_KV_SECTIONS ((TT_DSV41_SELECTED_TILES + TT_DSV41_KV_SECTION_TILES - 1u) / TT_DSV41_KV_SECTION_TILES)
// A section's gather's notes of the keys whose exponents come through its scratch (GatherFix), a whole line.
#define TT_NPF_CORE_FIX_BYTES 448u
#define TT_NPF_CORE_MASKS_BYTES ((TT_NPF_CORE_TILES * 16u + 63u) / 64u * 64u)
// DRAM writes a core tile holds at once: a row's o.
#define TT_NPF_CORE_WRITES 8u
// A core tile's cache of entries' exponents for its rows' selections: a chunk's a slot (its tag and the row that
// last used it), then a row's keys' copies out of it, a pair of words a key.
#define TT_NPF_CORE_CACHE_CHUNKS 128u
#define TT_NPF_CORE_CACHE_BYTES                                                                                        \
    (TT_NPF_CORE_CACHE_CHUNKS * (TT_DSV41_KV_CHUNK_ENTRIES * TT_DSV41_ATTN_CHUNKS + 8u) + TT_DSV41_SELECT_TOP * 8u)
// A core tile's work area: two rows' q, the window, the unit's ones, masks, P, stash and partial, the merges'
// weights and RoPE rows, two rows' o, a unit's rows' entries and RoPE rows, the two jobs with their cycles, the
// writes it holds, the selected keys, two rows' selections, the conversion's job, the gathers' notes, the pass's
// segments, a prompt's page table and the selections' cache. A row's gathered entries and the gathers' scratch lie
// where the unit's P and stash do after them.
constexpr uint32_t npf_core_work_bytes =
    2u * TT_NPF_Q_BYTES + TT_DSV41_WINDOW_BYTES + 320u + TT_NPF_CORE_MASKS_BYTES +
    TT_NPF_CORE_TILES * (TT_DSV41_ATTN_P_TILE_BYTES + TT_DSV41_ATTN_HEAD_ROWS_BYTES) +
    TT_DSV41_HEADS / TT_DSV41_GROUP_HEADS * TT_DSV41_MERGE_IN_BYTES + 320u + TT_DSV41_MERGE_ROPE_BYTES +
    2u * TT_NPF_O_BYTES + TT_NPF_UNIT_ROWS * (TT_NPF_ENTRY_BYTES + TT_NPF_ROPE_BYTES) + 3u * 256u +
    TT_NPF_CORE_WRITES * 20u + 32u + TT_DSV41_SELECTED_TILES * TT_DSV41_ATTN_TILE_BYTES + 2u * TT_NPF_SELECTION_BYTES +
    256u + TT_NPF_CORE_KV_SECTIONS * TT_NPF_CORE_FIX_BYTES + TT_NPF_SEGMENTS_BYTES + TT_NPF_KV_TABLE_BYTES +
    TT_NPF_CORE_CACHE_BYTES;
static_assert(TT_DSV41_ATTN_ONES_BYTES <= 320u && TT_NPF_CORE_KV_SECTIONS + 1u == TT_DSV41_ATTN_SECTIONS &&
              TT_DSV41_SELECT_TOP * TT_DSV41_KV_ENTRY_BYTES +
                      TT_NPF_CORE_KV_SECTIONS * TT_DSV41_GATHER_SCRATCH_BYTES / 2u <=
                  TT_NPF_CORE_TILES * (TT_DSV41_ATTN_P_TILE_BYTES + TT_DSV41_ATTN_HEAD_ROWS_BYTES) &&
              TT_NPF_SELECTION_BYTES % 64u == 0u && TT_DSV41_MERGE_WEIGHTS_BYTES <= 320u &&
              npf_core_work_bytes % 64u == 0u &&
              TT_DSV41_ATTN_OUTPUT_BYTES == TT_DSV41_HEADS / TT_DSV41_GROUP_HEADS * TT_DSV41_MERGE_IN_BYTES);

#define TT_EP32_KIND_NPF_OA 83u
#define TT_EP32_KIND_NPF_OB 84u

// The attention's o units, as its q unit: wo_a over a unit's rows' o, a head group after another (the group's K
// its heads' 512 dims each, TT_DSV41_WO_A_JOBS jobs of 4 tiles), its columns BFP8 as wo_b's x; and wo_b over those
// (K the 8 groups' outputs, TT_DSV41_WO_B_JOBS jobs a place of y's columns), y BF16 a row. Two tiles' work, since a
// unit's rows of both x do not fit one's L1: wo_a's tile writes a unit's outputs to DRAM in wo_b's x sections
// (TT_NPF_OA_BYTES, the tree's of TT_DSV41_WO_B_SECTION_CHUNKS K chunks), which wo_b's tile reads whole. wo_a's
// weights are in sections as the gather lays its x (TT_NPF_Q_FRONT_SECTION_CHUNKS), a bank one; wo_b's in the
// tree's, a bank two.
#define TT_NPF_OA_GROUPS (TT_DSV41_HEADS / TT_DSV41_GROUP_HEADS)
// A head group's outputs are this many of wo_b's x sections.
#define TT_NPF_OA_GROUP_SECTIONS (TT_DSV41_WO_A_JOBS * TT_DSV41_SHARED_TILES / TT_DSV41_WO_B_SECTION_CHUNKS)
#define TT_NPF_OA_JOB_BANKS (TT_DSV41_WO_A_K_TILES / TT_NPF_Q_FRONT_SECTION_CHUNKS)
#define TT_NPF_OA_UNIT_BANKS (TT_NPF_OA_GROUPS * TT_DSV41_WO_A_JOBS * TT_NPF_OA_JOB_BANKS)
#define TT_NPF_OB_SECTION_BYTES dsv41_shared_w_section_bytes(TT_DSV41_WO_B_SECTION_CHUNKS)
#define TT_NPF_OB_BANK_SECTIONS 2u
#define TT_NPF_OB_JOB_BANKS (TT_DSV41_WO_B_K_TILES / TT_DSV41_WO_B_SECTION_CHUNKS / TT_NPF_OB_BANK_SECTIONS)
#define TT_NPF_OB_JOBS (TT_DSV41_BLOCK_CHIPS * TT_DSV41_WO_B_JOBS)
#define TT_NPF_OB_UNIT_BANKS (TT_NPF_OB_JOBS * TT_NPF_OB_JOB_BANKS)
#define TT_NPF_DENSE_BANK_BYTES TT_NPF_Q_FRONT_BANK_BYTES
// A row's group of o, a group's wo_a outputs of a unit's rows (its wo_b x sections), and a unit's.
#define TT_NPF_O_GROUP_BYTES TT_DSV41_MERGE_OUT_BYTES
#define TT_NPF_OB_X_SECTION_BYTES                                                                                      \
    dsv41_shared_x_section_bytes(TT_DSV41_WO_B_SECTION_CHUNKS, TT_DSV41_PF_UNIT_MAX_BLOCKS)
#define TT_NPF_OA_GROUP_BYTES                                                                                          \
    (TT_DSV41_O_RANK / TT_MVMUL_TILE_DIM / TT_DSV41_WO_B_SECTION_CHUNKS * TT_NPF_OB_X_SECTION_BYTES)
#define TT_NPF_OA_BYTES (TT_NPF_OA_GROUPS * TT_NPF_OA_GROUP_BYTES)
// Where a unit's wo_a outputs lie from the stores' oa_addr: its x section k in channel (unit + k) % 8, so that
// wo_b's tiles, each of which reads a unit's whole, draw on every channel.
#define TT_NPF_OA_SECTIONS (TT_NPF_OA_GROUPS * TT_NPF_OA_GROUP_SECTIONS)
constexpr uint32_t npf_oa_section_channel(uint32_t unit, uint32_t k) {
    return (unit + k) % TT_BH_DRAM_CHANNELS;
}
constexpr uint32_t npf_oa_section_at(uint32_t unit, uint32_t k) {
    return (unit * (TT_NPF_OA_SECTIONS / TT_BH_DRAM_CHANNELS) + k / TT_BH_DRAM_CHANNELS) * TT_NPF_OB_X_SECTION_BYTES;
}
static_assert(TT_NPF_OA_SECTIONS % TT_BH_DRAM_CHANNELS == 0u &&
              TT_NPF_OA_SECTIONS * TT_NPF_OB_X_SECTION_BYTES == TT_NPF_OA_BYTES);
// A row's y leaves wo_b's tile in parts of two batches of 4 jobs' columns.
#define TT_NPF_Y_BATCH_BYTES (4u * TT_DSV41_SHARED_TILES * TT_MVMUL_TILE_DIM * 2u)
#define TT_NPF_Y_PART_BYTES (2u * TT_NPF_Y_BATCH_BYTES)
static_assert(TT_DSV41_WO_A_K_TILES % TT_NPF_Q_FRONT_SECTION_CHUNKS == 0u &&
              TT_NPF_OB_BANK_SECTIONS * TT_NPF_OB_SECTION_BYTES == TT_NPF_DENSE_BANK_BYTES &&
              TT_DSV41_WO_B_K_TILES % (TT_DSV41_WO_B_SECTION_CHUNKS * TT_NPF_OB_BANK_SECTIONS) == 0u &&
              TT_NPF_OA_GROUPS * TT_DSV41_O_RANK == TT_DSV41_WO_B_K_TILES * TT_MVMUL_TILE_DIM &&
              TT_NPF_OB_JOBS * TT_DSV41_SHARED_TILES * TT_MVMUL_TILE_DIM == TT_DSV41_DIM &&
              TT_NPF_OA_BYTES % 64u == 0u && TT_NPF_ROW_OUT_BYTES % TT_NPF_Y_PART_BYTES == 0u &&
              TT_NPF_ROW_OUT_BYTES == TT_DSV41_DIM * 2u && TT_NPF_OB_JOBS % 8u == 0u);

// A wo_a tile (TT_EP32_KIND_NPF_OA) or a wo_b tile (TT_EP32_KIND_NPF_OB), BRISC and TRISC1: the pass's rows from
// `first`, `rows` of them in whole units; wo_a's from their o (o_addr) to the units' outputs (oa_addr), wo_b's from
// those to the rows' y (sum_addr). The unit's banks (TT_NPF_OA_UNIT_BANKS or TT_NPF_OB_UNIT_BANKS of
// TT_NPF_DENSE_BANK_BYTES) come and go as a q tile's (TtNpfQJob). work_addr is npf_oa_work_bytes or
// npf_ob_work_bytes of L1. With go_addr the job is `passes` passes at a plan tile's gos. cycles_addr takes the
// job's cycles, then those it waited for banks, those of its gathers, those of its matmuls, those of its outputs,
// those it waited for writes, and those it waited for a go. A tile of a stage of `lanes` lanes (npf_plan.h) does
// the layer's passes `lane`, lane + lanes and so on, `passes` of them. With `parts` the tile takes a part of each
// unit, so that a stage's stream comes into the chip over as many tiles: `parts` of wo_a's outputs' x sections from
// section `part` (TT_NPF_OA_GROUP_SECTIONS a head group: whole groups, or sections of one), or `parts` of wo_b's
// or of Engram's wkv tile's jobs from job `part` (whole batches of a row's y, TT_NPF_Y_BATCH_BYTES), and
// weights_addr is its first one's first bank; with none it takes whole units. With blocks_addr Engram's wkv tile
// takes its rows' x from the home's blocks of the lap's module there (npf_engram.h) in place of their records.
struct TtNpfDenseJob {
    uint32_t nonce;
    uint32_t start;
    uint32_t kind;
    uint32_t first;
    uint32_t rows;
    uint32_t stores_addr;
    uint32_t weights_coord;
    uint32_t weights_addr;
    uint32_t counts_addr;
    uint32_t chain;
    uint32_t from_coord;
    uint32_t from_counts;
    uint32_t to_coord;
    uint32_t to_counts;
    uint32_t work_addr;
    uint32_t cycles_addr;
    uint32_t passes;
    uint32_t go_addr;
    uint32_t done_coord;
    uint32_t done_addr;
    uint32_t lane;
    uint32_t lanes;
    uint32_t part;
    uint32_t parts;
    uint32_t blocks_addr;
};
static_assert(TT_EP32_JOB_HEADER_OK(TtNpfDenseJob) && sizeof(TtNpfDenseJob) <= TT_EP32_JOB_BYTES);
// DRAM writes a wo_a tile holds at once (a group's outputs) and a wo_b tile (a part of each row's y).
#define TT_NPF_OA_WRITES 8u
#define TT_NPF_OB_WRITES TT_NPF_UNIT_ROWS
// A wo_a tile's work area: a group's o of the unit's rows as DRAM holds them and as x sections, two groups' outputs,
// the ring and the writes it holds. A wo_b tile's: the unit's x, the ring, a batch of jobs' columns, two parts of
// the rows' y and the writes it holds.
constexpr uint32_t npf_oa_x_bytes =
    TT_DSV41_WO_A_K_TILES / TT_NPF_Q_FRONT_SECTION_CHUNKS *
    dsv41_pf_unit_x_section_bytes(TT_DSV41_PF_UNIT_OUT_HIDDEN, TT_DSV41_PF_UNIT_MAX_BLOCKS);
constexpr uint32_t npf_oa_work_bytes = TT_NPF_UNIT_ROWS * TT_NPF_O_GROUP_BYTES + npf_oa_x_bytes +
                                       2u * TT_NPF_OA_GROUP_BYTES + TT_NPF_DENSE_BANK_SLOTS * TT_NPF_DENSE_BANK_BYTES +
                                       TT_NPF_OA_WRITES * 20u + 32u;
constexpr uint32_t npf_ob_work_bytes = TT_NPF_OA_BYTES + TT_NPF_DENSE_BANK_SLOTS * TT_NPF_DENSE_BANK_BYTES +
                                       4u * TT_DSV41_SHARED_TILES * TT_NPF_UNIT_ROWS * 32u +
                                       2u * TT_NPF_UNIT_ROWS * TT_NPF_Y_PART_BYTES + TT_NPF_OB_WRITES * 20u;
static_assert(npf_oa_work_bytes % 64u == 0u && npf_ob_work_bytes % 64u == 0u &&
              (TT_NPF_OA_GROUP_BYTES + TT_NOC_MAX_BULK_BYTES - 1u) / TT_NOC_MAX_BULK_BYTES <= TT_NPF_OA_WRITES);

#define TT_EP32_KIND_NPF_WKV 91u

// Engram's wkv tile (TtNpfDenseJob), a wo_b tile over another shape: a unit's rows' x, each row's
// TT_DSV41_ENGRAM_LOOKUPS table rows as the tables hold them (TT_NPF_ENGRAM_X_BYTES, the head of the row's record
// at oa_addr, the records TT_NPF_ENGRAM_RECORD_BYTES apart), laid into
// the column kernel's x sections, a lookup a section; K its TT_DSV41_ENGRAM_K_TILES tiles; TT_NPF_WKV_JOBS jobs of
// 64 columns, a row's keys and value (wkv's 25,600 outputs). The jobs run in the order of the site's record
// (TT_NPF_ENGRAM_KV_BYTES at sum_addr, npf_wkv_part_at): a chunk's streams' keys in turn, two jobs a stream, then
// the value's, so eight jobs' columns are a part of a row's record. Its banks are in that order.
#define TT_NPF_ENGRAM_X_BYTES (TT_DSV41_ENGRAM_LOOKUPS * TT_DSV41_ENGRAM_ROW_BYTES)
#define TT_NPF_WKV_JOB_BANKS (TT_DSV41_ENGRAM_K_TILES / TT_DSV41_WO_B_SECTION_CHUNKS / TT_NPF_OB_BANK_SECTIONS)
#define TT_NPF_WKV_JOBS ((TT_DSV41_MHC_STREAMS + 1u) * TT_NPF_OB_JOBS)
#define TT_NPF_WKV_UNIT_BANKS (TT_NPF_WKV_JOBS * TT_NPF_WKV_JOB_BANKS)
// Where part `part` of a row's wkv outputs lies in its record: the keys' parts first, after the value's place.
constexpr uint32_t npf_wkv_part_at(uint32_t part) {
    constexpr uint32_t keys = TT_NPF_STREAMS_VALUES_BYTES / TT_NPF_Y_PART_BYTES;
    return part < keys ? TT_NPF_ROW_OUT_BYTES + part * TT_NPF_Y_PART_BYTES : (part - keys) * TT_NPF_Y_PART_BYTES;
}
// The wkv output column (of its 5 outputs' TT_DSV41_DIM each: a stream's key, then the value) of job `job`'s first.
constexpr uint32_t npf_wkv_job_column(uint32_t job) {
    constexpr uint32_t columns = TT_DSV41_SHARED_TILES * TT_MVMUL_TILE_DIM, chunk_jobs = TT_DSV41_MHC_COLS / columns;
    constexpr uint32_t key_jobs = TT_DSV41_MHC_STREAMS * TT_NPF_OB_JOBS, of_chunk = TT_DSV41_MHC_STREAMS * chunk_jobs;
    return job < key_jobs ? job % of_chunk / chunk_jobs * TT_DSV41_DIM + job / of_chunk * TT_DSV41_MHC_COLS +
                                job % chunk_jobs * columns
                          : TT_DSV41_MHC_STREAMS * TT_DSV41_DIM + (job - key_jobs) * columns;
}
// A wkv tile's work area: a wo_b tile's with its lookups' x sections for wo_a's, and what it lays the rows from
// at a time: their x records, or half the lookups' pieces of their home's blocks, each a line longer than its
// rows.
#define TT_NPF_WKV_LAY_ROWS 16u
#define TT_NPF_WKV_LAY_BYTES (TT_NPF_WKV_LAY_ROWS * TT_NPF_ENGRAM_X_BYTES + TT_DSV41_ENGRAM_LOOKUPS * 64u)
constexpr uint32_t npf_wkv_x_bytes = TT_DSV41_ENGRAM_LOOKUPS * TT_NPF_OB_X_SECTION_BYTES;
constexpr uint32_t npf_wkv_work_bytes = npf_ob_work_bytes - TT_NPF_OA_BYTES + npf_wkv_x_bytes + TT_NPF_WKV_LAY_BYTES;
static_assert(TT_DSV41_ENGRAM_ROW_CHUNKS == TT_DSV41_WO_B_SECTION_CHUNKS && TT_NPF_ENGRAM_X_BYTES % 64u == 0u &&
              TT_NPF_ENGRAM_X_BYTES <= TT_NOC_MAX_BULK_BYTES && TT_NPF_UNIT_ROWS % TT_NPF_WKV_LAY_ROWS == 0u &&
              npf_wkv_x_bytes % 64u == 0u &&
              TT_DSV41_ENGRAM_K_TILES % (TT_DSV41_WO_B_SECTION_CHUNKS * TT_NPF_OB_BANK_SECTIONS) == 0u &&
              TT_NPF_WKV_JOBS * TT_DSV41_SHARED_TILES * TT_MVMUL_TILE_DIM * 2u == TT_NPF_ENGRAM_KV_BYTES &&
              TT_DSV41_MHC_COLS * 2u * TT_DSV41_MHC_STREAMS == TT_NPF_Y_PART_BYTES &&
              npf_wkv_job_column(9u) == TT_DSV41_MHC_COLS + 64u && npf_wkv_job_column(2u) == TT_DSV41_DIM &&
              npf_wkv_work_bytes % 64u == 0u);

#define TT_EP32_KIND_NPF_MERGE 78u

// A merge tile (one core): the pass's rows from `first` (a whole batch's), `rows` of them. A batch's
// candidates of every group from DRAM (TtNpfStores at stores_addr); each row's best six of the layer's experts by
// the tree's order (dsv41_ranked: of equal scores the lower group's) and their weights, each score over the six's
// sum times TT_DSV41_ROUTE_SCALE; a row's routes line, its rows of a chunk of them to DRAM. work_addr is
// npf_merge_work_bytes
// of L1: two batches of candidates, then two chunks of routes.
// With go_addr the job is `passes` passes, each at a plan tile's go (TtNpfGo, a line for its answer after it), a
// pass's stores its own of the TT_NPF_STORE_PLACES at stores_addr: it takes a batch once every group's router tile has
// counted it at progress_addr (a line a group, TtNpfRouterJob's), and answers a pass at done_addr of the tile
// done_coord once the pass's routes are in DRAM.
// cycles_addr takes the job's cycles, then those it waited for candidates, those of its merges and those it waited
// for a go.
struct TtNpfMergeJob {
    uint32_t nonce;
    uint32_t start;
    uint32_t kind;
    uint32_t first;
    uint32_t rows;
    uint32_t stores_addr;
    uint32_t work_addr;
    uint32_t cycles_addr;
    uint32_t passes;
    uint32_t go_addr;
    uint32_t done_coord;
    uint32_t done_addr;
    uint32_t progress_addr;
};
static_assert(TT_EP32_JOB_HEADER_OK(TtNpfMergeJob));
constexpr uint32_t npf_merge_work_bytes = 4u * TT_NOC_MAX_BULK_BYTES;

// A bench's tile for a bank's hop between tiles, BRISC and TRISC1: `count` banks of TT_NPF_DENSE_BANK_BYTES, one
// after another. With TT_NPF_HOP_UNPACKS it runs a column job's matmul over the bank at work_addr a bank, as a wo_a
// tile does (whole jobs of TT_NPF_OA_JOB_BANKS); with TT_NPF_HOP_SENDS it writes that bank to `to_addr` of the tile
// `to_coord` over NoC `noc`, a request each few K tiles under the matmul and the rest after it, as a chain's tile
// does. work_addr is npf_hop_work_bytes of L1: the bank, a bank another tile writes, and the matmul's x.
// cycles_addr takes the job's cycles, then those it waited after its matmuls for its writes.
#define TT_EP32_KIND_NPF_HOP 85u
#define TT_NPF_HOP_UNPACKS 1u
#define TT_NPF_HOP_SENDS 2u
struct TtNpfHopJob {
    uint32_t nonce;
    uint32_t start;
    uint32_t kind;
    uint32_t mode;
    uint32_t count;
    uint32_t noc;
    uint32_t to_coord;
    uint32_t to_addr;
    uint32_t work_addr;
    uint32_t cycles_addr;
};
static_assert(TT_EP32_JOB_HEADER_OK(TtNpfHopJob));
constexpr uint32_t npf_hop_work_bytes =
    2u * TT_NPF_DENSE_BANK_BYTES +
    dsv41_pf_unit_x_section_bytes(TT_DSV41_PF_UNIT_OUT_HIDDEN, TT_NPF_UNIT_ROWS / TT_MVMUL_TILE_DIM);

// A source layer's compress tile (BRISC and TRISC1), one a layer: every segment of the pass (TtNpfSegment) in
// turn, its rows' compressor blocks (TtNpfStores, compress_addr) and scales (the last line of a row's x) through
// the tree's prefill compressor kernel (TtDsv41CompressJob over resident wk, jobs of TT_NPF_COMPRESS_JOB_ROWS rows cut
// at their positions' multiples), TT_NPF_COMPRESS_BATCH rows read at a time with their entries' RoPE rows from the
// table by position. Into the prompt's caches in decode's formats: each new entry to its place in the main KV's
// pages, each index key to its place in its index K chunk (kept in the tile and written when it is full or the
// segment ends, read first where a segment starts inside one), and the state of a row that waits for its pair to
// the prompt's state ring. One tile does a layer's rows in order, so a prompt's state and chunks pass from a
// segment to its next in DRAM. `ratio` is the layer's (1 or 2); norm_addr and knorm_addr are the compressor's and
// the keys' norm weights in L1 (FP32), wk's strips (TT_NPF_COMPRESS_WK_BYTES) are
// read once from wk_addr of the endpoint wk_coord. work_addr is npf_compress_work_bytes of L1. With go_addr the
// job is `passes` passes at a plan tile's gos, as a site tile's (TtNpfSiteJob). cycles_addr takes the job's
// cycles, then those it waited for a go, those of its reads, the kernel's (its rows, wk's matmuls, the keys' norm
// and pack, its writes' acknowledgements), those of its index chunks, its kernel jobs, and those of the passes'
// copies (TtNpfCopy), which it makes before a pass's segments.
#define TT_EP32_KIND_NPF_COMPRESS 86u
#define TT_NPF_COMPRESS_BATCH 64u
struct TtNpfCompressJob {
    uint32_t nonce;
    uint32_t start;
    uint32_t kind;
    uint32_t ratio;
    uint32_t stores_addr;
    uint32_t norm_addr;
    uint32_t knorm_addr;
    uint32_t wk_coord;
    uint32_t wk_addr;
    uint32_t work_addr;
    uint32_t cycles_addr;
    uint32_t passes;
    uint32_t go_addr;
    uint32_t done_coord;
    uint32_t done_addr;
};
static_assert(TT_EP32_JOB_HEADER_OK(TtNpfCompressJob));
// The kernel's cut and wk's strips, the tree's prefill compressor's (TT_DSV41_PF_JOB_ROWS, TT_DSV41_PF_WK_STRIPS).
#define TT_NPF_COMPRESS_JOB_ROWS TT_DSV41_MIN_USER_ROWS
#define TT_NPF_COMPRESS_WK_BYTES (TT_DSV41_INDEX_DIM / TT_MVMUL_TILE_DIM * TT_DSV41_COMPRESS_WK_STRIP_BYTES)
#define TT_NPF_COMPRESS_KEYS_BYTES ((dsv41_compress_keys_bytes(TT_NPF_COMPRESS_JOB_ROWS) + 63u) / 64u * 64u)
// A compress tile's work area: the kernel's job, the pass's segments, a prompt's page tables, wk, a batch's rows'
// blocks, scale lines and scales, its positions' RoPE rows and the one before, a kernel job's entries' RoPE rows,
// the state of a first row's pair and those the job's rows leave, the latents, the job's entries and packed keys,
// the index chunk and the kernel's scratch; then a copy's other tables and the bytes it moves at a time.
constexpr uint32_t npf_compress_work_bytes =
    TT_NPF_TABLES_BYTES + TT_NOC_MAX_BULK_BYTES + 256u + TT_NPF_SEGMENTS_BYTES + TT_NPF_TABLES_BYTES +
    TT_NPF_COMPRESS_WK_BYTES + TT_NPF_COMPRESS_BATCH * (TT_DSV41_COMPRESS_ROW_BYTES + 64u + 4u) +
    (TT_NPF_COMPRESS_BATCH + 1u + TT_NPF_COMPRESS_JOB_ROWS) * TT_NPF_ROPE_BYTES +
    (1u + TT_NPF_COMPRESS_JOB_ROWS / 2u) * TT_DSV41_COMPRESS_STATE_BYTES + TT_DSV41_COMPRESS_LATENT_BYTES +
    TT_NPF_COMPRESS_JOB_ROWS * TT_DSV41_COMPRESS_ENTRY_BYTES + TT_NPF_COMPRESS_KEYS_BYTES + TT_DSV41_INDEX_CHUNK_BYTES +
    dsv41_compress_scratch_bytes(TT_NPF_COMPRESS_JOB_ROWS);
static_assert(sizeof(TtDsv41CompressJob) <= 256u && npf_compress_work_bytes % 64u == 0u &&
              TT_DSV41_COMPRESS_ROW_BYTES % 64u == 0u && TT_NPF_COMPRESS_BATCH % TT_NPF_COMPRESS_JOB_ROWS == 0u &&
              TT_NPF_ROPE_BYTES == TT_DSV41_COMPRESS_ROPE_BYTES && TT_DSV41_INDEX_CHUNK_BYTES % 64u == 0u);

// Rows in at layer 0 (BRISC): the pass's rows from `first`, `rows` of them, each from its token id (TtNpfStores,
// tokens_addr). A token's layer 0 inputs depend on nothing but the token, so the table holds them ready: token t's
// TT_NPF_EMBED_BYTES are its streams as a site takes them (TT_NPF_STREAMS_BYTES) and then its x as the attention
// does (TT_NPF_ROW_BYTES). Its streams are one stream's values on every stream, so the table holds them once
// (TT_NPF_EMBED_ONCE_BYTES: a stream's values a chunk of TT_DSV41_MHC_COLS columns after another, then the
// record's last line and the x), in channel t % 8 at table_addr + t / 8 * TT_NPF_EMBED_ONCE_BYTES. The tile reads
// each chunk of a row's values to each of the chunk's streams and moves the row
// to the pass's streams_addr and x_addr, a batch read while the one before is written. A row whose id is
// TT_NPF_TOKEN_HOST is a host row, its streams and x written there by the host, and is left as it is; another id
// at or past `tokens` fails the job. work_addr is npf_embed_work_bytes of L1. With go_addr the job is `passes`
// passes at a plan tile's gos, as a site tile's (TtNpfSiteJob). cycles_addr takes the job's cycles, then those it
// waited for a go, for reads and for writes.
#define TT_EP32_KIND_NPF_EMBED 87u
#define TT_NPF_TOKEN_HOST 0xFFFFFFFFu
#define TT_NPF_EMBED_BYTES (TT_NPF_STREAMS_BYTES + TT_NPF_ROW_BYTES)
#define TT_NPF_EMBED_ONCE_BYTES (TT_NPF_EMBED_BYTES - (TT_DSV41_MHC_STREAMS - 1u) * TT_DSV41_DIM * 2u)
#define TT_NPF_EMBED_BATCH 2u
#define TT_NPF_EMBED_MAX_ROWS 16384u
struct TtNpfEmbedJob {
    uint32_t nonce;
    uint32_t start;
    uint32_t kind;
    uint32_t first;
    uint32_t rows;
    uint32_t stores_addr;
    uint32_t table_addr;
    uint32_t tokens;
    uint32_t work_addr;
    uint32_t cycles_addr;
    uint32_t passes;
    uint32_t go_addr;
    uint32_t done_coord;
    uint32_t done_addr;
};
static_assert(TT_EP32_JOB_HEADER_OK(TtNpfEmbedJob));
// An embed tile's work area: its rows' ids, and two batches of rows.
constexpr uint32_t npf_embed_work_bytes = TT_NPF_EMBED_MAX_ROWS * 4u + 2u * TT_NPF_EMBED_BATCH * TT_NPF_EMBED_BYTES;
static_assert(TT_NPF_EMBED_BYTES % 64u == 0u && npf_embed_work_bytes % 64u == 0u &&
              TT_NPF_EMBED_ONCE_BYTES % 64u == 0u && TT_DSV41_MHC_COLS % 2u == 0u);

// A pass's rows from a layer's chip to the next one's, over one link of the two chips by the tree's pump (eth_abi.h,
// TtPumpConfig; ERISC1 at both ends): a row is TT_NPF_LINK_PIECES pieces of TT_NPF_LINK_PAYLOAD bytes, the first
// TT_NPF_LINK_STREAM_PIECES its streams' bytes in order, the last the rest of its streams, then its x
// (TT_NPF_ROW_BYTES) and then its selection (TT_NPF_SELECTION_BYTES, with `selected`: a reuse layer takes its
// source's). The pieces of a pass are its rows' in order and the passes follow one another, so a piece's count
// says what it is and no piece carries a header.
//
// The sender (BRISC) on the first chip: each row's pieces read from the pass's stores (streams_addr, x_addr,
// selected_addr) straight into a piece's place, a row read while the one before is sent, each piece tagged in its
// last 32 B (tt_pump_piece_tag of tx_tag and its count) and written to slot count % slots of the pump's TX ring at
// pump_coord over NoC pump_noc (0 or 1, the nearer), no more than `slots` past the credit the pump posts to
// credit_addr ({credit, xfer_nonce}). `slots` is a power of two, so the slots hold when the count wraps.
//
// The lander (BRISC) on the second chip: each piece from slot count % slots of the pump's RX ring once the pump's
// line at landed_addr ({landed, xfer_nonce}) counts it, a row's pieces into the tile and from there to the pass's
// stores (the next layer's inputs), the pump's taken line written once a row's pieces are in the tile, which is
// the sender's credit. It takes a pass's pieces only at its go, so a chip that is not ready for a pass holds the
// one before it back through the link's credit.
//
// work_addr is npf_link_work_bytes of L1. With go_addr a job is `passes` passes at a plan tile's gos, as a site
// tile's (TtNpfSiteJob): the sender answers a pass once its pieces are in the pump's ring, the lander once its
// rows are in DRAM. cycles_addr takes the job's cycles, then those it waited for a go, for reads, for writes and
// (the sender) for credit or (the lander) for pieces.
#define TT_EP32_KIND_NPF_SEND 88u
#define TT_EP32_KIND_NPF_LAND 89u
#define TT_NPF_LINK_SLOT_BYTES TT_NOC_PACKET_BYTES
#define TT_NPF_LINK_TAIL_BYTES 32u
#define TT_NPF_LINK_PAYLOAD ((TT_NPF_LINK_SLOT_BYTES - TT_NPF_LINK_TAIL_BYTES) / 64u * 64u)
#define TT_NPF_LINK_STREAM_PIECES (TT_NPF_STREAMS_BYTES / TT_NPF_LINK_PAYLOAD)
#define TT_NPF_LINK_PIECES (TT_NPF_LINK_STREAM_PIECES + 1u)
#define TT_NPF_LINK_STREAMS_REST (TT_NPF_STREAMS_BYTES - TT_NPF_LINK_STREAM_PIECES * TT_NPF_LINK_PAYLOAD)
// With `entries` (a source's ratio) a pass's rows are followed by the main KV entries its rows made at the source,
// which the reuse layers after it attend: each segment's prompt's new entries in order (dsv41_rows_new_keys), from
// the sender's chip's pages of the prompt to the lander's chip's (TtNpfSegment's table on each), so every chip of
// a source's run holds the entries its core takes and hands them on. An entry is TT_NPF_LINK_ENTRY_BYTES in a
// piece, TT_NPF_LINK_PIECE_ENTRIES a piece: its exponents in the half of the first line its slot in its chunk has
// there (a chunk's slots are half lines), then its datums.
#define TT_NPF_LINK_ENTRY_BYTES (64u + TT_DSV41_KV_ENTRY_BYTES - TT_DSV41_ATTN_CHUNKS)
#define TT_NPF_LINK_PIECE_ENTRIES (TT_NPF_LINK_PAYLOAD / TT_NPF_LINK_ENTRY_BYTES)
// The pieces of `entries` entries of a pass.
constexpr uint32_t npf_link_entry_pieces(uint32_t entries) {
    return (entries + TT_NPF_LINK_PIECE_ENTRIES - 1u) / TT_NPF_LINK_PIECE_ENTRIES;
}
// With `record` a row's Engram record (TT_NPF_ENGRAM_RECORD_BYTES at the stores' oa_addr, the sender's read there
// and the lander's written there) goes too, a piece of its own after the row's: with the row, or alone, as the
// table chips hand it on.
#define TT_NPF_LINK_RECORD_NONE 0u
#define TT_NPF_LINK_RECORD_WITH 1u
#define TT_NPF_LINK_RECORD_ALONE 2u
constexpr uint32_t npf_link_row_pieces(uint32_t record) {
    return record == TT_NPF_LINK_RECORD_ALONE ? 1u : TT_NPF_LINK_PIECES + (record == TT_NPF_LINK_RECORD_WITH ? 1u : 0u);
}
// With `header` a pass's pieces start with its segment table (TT_NPF_SEGMENTS_BYTES at the stores' segments_addr
// of channel 0, a piece): the sender's read there, the lander's written there before any of the pass's rows, so
// the chip's tiles of the pass, which the plan gives their gos once the pass is in, find it as a host's write.
static_assert(TT_NPF_SEGMENTS_BYTES <= TT_NPF_LINK_PAYLOAD);
// With `embed_addr` the sender's rows are layer 0's inputs by token, from the tokens' table there
// (TtNpfEmbedJob's) and not from the pass's stores: a row's token is in its record's ids line (TT_NPF_LINE_TOKEN),
// read for the pass's rows before the first is sent, TT_NPF_LINK_LINES lines at a time; a staged row's token
// (npf_token_staged) sends the row the host staged on the chip, and another token at or past `tokens` fails the
// job. Such a link carries each row's record with it and no selections.
#define TT_NPF_LINK_LINES 128u
// With `scan` the link is one of the two between a source layer's chip and its scan chip, whose tiles scan and
// select for it (TtNpfScanJob), and carries no rows. TT_NPF_LINK_SCAN_OPERANDS, from the source: the pass's segment
// table (as `header`), each quad's scan operands (TT_NPF_SCAN_Q_BYTES at the stores' scan_addr) and the index K
// chunks the pass's rows made at the ratio `entries`, each segment's prompt's by its tables on either chip.
// TT_NPF_LINK_SCAN_SELECTIONS, back to it: each row's selection (TT_NPF_SELECTION_BYTES at the stores'
// selected_addr). A record no larger than a piece goes whole with as many more as fit, a larger one in pieces of
// its own. A lander adds `shift` to each segment's table as a header lands: a scan chip of two sources keeps the
// second's tables and pages that far past the first's.
#define TT_NPF_LINK_SCAN_NONE 0u
#define TT_NPF_LINK_SCAN_OPERANDS 1u
#define TT_NPF_LINK_SCAN_SELECTIONS 2u
// The pieces of `count` such records of `bytes` each.
constexpr uint32_t npf_link_record_pieces(uint32_t count, uint32_t bytes) {
    const uint32_t per = bytes < TT_NPF_LINK_PAYLOAD ? TT_NPF_LINK_PAYLOAD / bytes : 1u;
    return (count + per - 1u) / per * ((bytes + TT_NPF_LINK_PAYLOAD - 1u) / TT_NPF_LINK_PAYLOAD);
}
struct TtNpfLinkJob {
    uint32_t nonce;
    uint32_t start;
    uint32_t kind;
    uint32_t rows;
    uint32_t stores_addr;
    uint32_t selected;
    uint32_t pump_coord;
    uint32_t pump_noc;
    uint32_t tx_tag;
    uint32_t slots;
    uint32_t line_addr;
    uint32_t xfer_nonce;
    uint32_t work_addr;
    uint32_t cycles_addr;
    uint32_t passes;
    uint32_t go_addr;
    uint32_t done_coord;
    uint32_t done_addr;
    uint32_t entries;
    uint32_t record;
    uint32_t header;
    uint32_t embed_addr;
    uint32_t tokens;
    uint32_t scan;
    uint32_t shift;
};
static_assert(TT_EP32_JOB_HEADER_OK(TtNpfLinkJob) && sizeof(TtNpfLinkJob) <= TT_EP32_JOB_BYTES);
// A link tile's work area: a line it posts from, two rows' pieces and their records', each in a slot's bytes, the
// pass's segments and a prompt's tables, then the pass's rows' tokens and the lines they are read from. A lander
// makes a pass's copies (TtNpfCopy) through the pieces' places: the first row's the bytes moved at a time, the
// second's the other prompt's tables.
constexpr uint32_t npf_link_work_bytes = 64u + 2u * (TT_NPF_LINK_PIECES + 1u) * TT_NPF_LINK_SLOT_BYTES +
                                         TT_NPF_SEGMENTS_BYTES + TT_NPF_TABLES_BYTES + TT_NPF_EMBED_MAX_ROWS * 4u +
                                         TT_NPF_LINK_LINES * 64u;
static_assert(TT_NPF_LINK_ENTRY_BYTES % 64u == 0u && 2u * TT_DSV41_ATTN_CHUNKS == 64u &&
              TT_DSV41_KV_CHUNK_ENTRIES % 2u == 0u &&
              (TT_NPF_LINK_PIECES + 1u) * TT_NPF_LINK_SLOT_BYTES >= TT_NOC_MAX_BULK_BYTES &&
              TT_NPF_TABLES_BYTES <= TT_NPF_LINK_SLOT_BYTES);
static_assert(TT_NPF_LINK_STREAMS_REST + TT_NPF_ROW_BYTES + TT_NPF_SELECTION_BYTES <= TT_NPF_LINK_PAYLOAD &&
              TT_NPF_LINK_STREAMS_REST % 64u == 0u && TT_NPF_LINK_PIECES <= 8u);

// The scan tile of a source layer: each row's top TT_DSV41_SELECT_TOP of its prompt's entries by the
// indexer's scores, the selection its core and the reuse layers after it attend. The pass's rows are quads
// (TT_NPF_SCAN_ROWS rows from a multiple of it), a quad's scan operands a record at scan_addr (TtNpfStores, quad i
// in channel i % 8): its q's two spans and then its head weights' (the tree's scan's, TtDsv41ScanJob: a quad is
// its 4 rows a user). A row at position p sees its prompt's entries below (p + 1) / ratio, whose index K the
// prompt's pages hold (TtNpfSegment's table). The tile scans a quad's rows of one prompt a window of
// TT_NPF_SCAN_WINDOW groups at a time with the tree's kernel (dsv41_scan_run, the groups through its ring from
// DRAM, a window's slots in L1), and selects a window a row: the 512th largest of the row's pool and the window's
// unit maxima to 27 bits is a floor (the SFPU's k-th), the entries of the chunks and units whose maxima reach it
// go to the pool by their exact scores, and the pool is cut to its exact top by the k-th again; rows that see no
// more than the k-th takes at once (TT_DSV41_KTH_KEYS) take their exact k-th over their scores instead. A row's record
// (TT_NPF_SELECTION_BYTES at selected_addr) is its count and its entries in rising order; equal scores at the cut
// keep the lowest entries.
//
// work_addr is npf_scan_work_bytes of L1. With go_addr a job is `passes` passes at a plan tile's gos, as a site
// tile's (TtNpfSiteJob). cycles_addr takes the job's cycles, then those it waited for a go, for its reads, in the
// scans, the floors, the filters and the cuts, for its writes, then the row-keys it scanned and its windows.
// A layer-20 row retains 2,048 eight-key blocks, including its newest visible block.
// Upper scans on the same chunk read the row's bitmap. Rows with at most 2,048 blocks take all.
constexpr uint32_t npf_scan_block_keys = 8u, npf_scan_block_limit = 2048u;
constexpr uint32_t npf_scan_mask_bytes(uint32_t keys) {
    return ((keys + 4095u) / 4096u) * 64u;
}
constexpr uint32_t npf_scan_mask_stride = npf_scan_mask_bytes(TT_NPF_INDEX_PAGES * TT_NPF_INDEX_PAGE_KEYS);
#define TT_EP32_KIND_NPF_SCAN 90u
#define TT_NPF_SCAN_ROWS TT_DSV41_MIN_USER_ROWS
#define TT_NPF_SCAN_SPANS 2u
#define TT_NPF_SCAN_Q_BYTES (TT_NPF_SCAN_SPANS * (TT_DSV41_SCAN_SPAN_BYTES + TT_DSV41_SCAN_W_SPAN_BYTES))
#define TT_NPF_SCAN_WINDOW 224u
#define TT_NPF_SCAN_POOL 2048u
#define TT_NPF_SCAN_UNITS (2u * TT_DSV41_INDEX_CHUNK_KEYS / 4u)
struct TtNpfScanJob {
    uint32_t nonce;
    uint32_t start;
    uint32_t kind;
    uint32_t first;
    uint32_t rows;
    uint32_t stores_addr;
    uint32_t ratio;
    uint32_t work_addr;
    uint32_t cycles_addr;
    uint32_t passes;
    uint32_t go_addr;
    uint32_t done_coord;
    uint32_t done_addr;
    uint32_t block_mask_addr;
    uint32_t make_block_mask;
    // Paired program jobs only. The pacer releases both tiles after
    // both zero-initialized job records are in their final L1 slots.
    uint32_t peer = 0, side = 0, reserved_scan[15] = {};
    uint32_t ready[16] = {}, arrived[16] = {};
};
static_assert(TT_EP32_JOB_HEADER_OK(TtNpfScanJob));
// A scan tile's work area: the kernel's job, its segment and a window's pages; the pass's segments and a prompt's
// tables; a quad's operands; the kernel's ring and its D; a window's slots; the rows' pools (scores, then
// entries); the k-th's keys and its out; the quad's records.
constexpr uint32_t npf_scan_slot_bytes = dsv41_scan_slot_bytes(TT_NPF_SCAN_ROWS, false);
constexpr uint32_t npf_scan_work_bytes =
    256u + 64u + 64u + TT_NPF_SEGMENTS_BYTES + TT_NPF_TABLES_BYTES + TT_NPF_SCAN_Q_BYTES +
    TT_DSV41_SCAN_RING_GROUPS * TT_DSV41_SCAN_GROUP_BYTES + 2u * TT_NPF_SCAN_SPANS * TT_DSV41_SCAN_D_SPAN_BYTES +
    TT_NPF_SCAN_WINDOW * npf_scan_slot_bytes + 2u * TT_NPF_SCAN_ROWS * TT_NPF_SCAN_POOL * 4u + TT_DSV41_KTH_KEYS * 4u +
    TT_DSV41_KTH_OUT + TT_NPF_SCAN_ROWS * TT_NPF_SELECTION_BYTES +
    TT_NPF_SCAN_ROWS * (2u * npf_scan_block_limit * 4u + npf_scan_mask_stride);
static_assert(sizeof(TtDsv41ScanJob) <= 256u && sizeof(TtDsv41ScanSegment) <= 64u &&
              TT_NPF_SCAN_WINDOW % TT_DSV41_INDEX_PAGE_GROUPS == 0u &&
              (TT_NPF_SCAN_WINDOW / TT_DSV41_INDEX_PAGE_GROUPS) * 4u <= 64u &&
              TT_DSV41_SELECT_TOP + TT_NPF_SCAN_WINDOW * TT_NPF_SCAN_UNITS <= TT_DSV41_KTH_KEYS &&
              TT_NPF_SCAN_POOL % 64u == 0u && TT_NPF_SCAN_POOL <= TT_DSV41_KTH_KEYS &&
              TT_NPF_SCAN_Q_BYTES % 64u == 0u && npf_scan_slot_bytes % 64u == 0u && npf_scan_work_bytes % 64u == 0u &&
              dsv41_scan_kept_rows(TT_NPF_SCAN_SPANS) == TT_NPF_SCAN_ROWS);

#define TT_EP32_KIND_NPF_LOOKUP 92u

// A row's Engram record on its way to its wkv tile: its x (TT_NPF_ENGRAM_X_BYTES, a lookup's table row after
// another), then a line whose first words are the compressed ids of its token and of the three before it in its
// prompt, nearest first (the pad's before the prompt's start).
#define TT_NPF_ENGRAM_RECORD_BYTES (TT_NPF_ENGRAM_X_BYTES + 64u)
// A table chip holds TT_NPF_TABLE_LOOKUPS of a module's lookups' buckets, one after another: bucket j's row g on
// channel g % TT_BH_DRAM_CHANNELS at npf_table_row_dram, the rows back to back as the tree lays a bucket's.
#define TT_NPF_TABLE_LOOKUPS 6u
#define TT_NPF_TABLE_DRAM_ADDR 0xC000000u
// Past a table chip's buckets, the tokens' table of layer 0's inputs (TtNpfEmbedJob's: token t's
// TT_NPF_EMBED_BYTES in channel t % 8), which the chain's last chip's sender sends rows from (TtNpfLinkJob's
// embed_addr): the whole vocabulary's fits there.
#define TT_NPF_TABLE_EMBED_ADDR (TT_NPF_TABLE_DRAM_ADDR + TT_NPF_TABLE_LOOKUPS * TT_DSV41_ENGRAM_BUCKET_DRAM_BYTES)
static_assert(uint64_t(TT_NPF_TABLE_EMBED_ADDR) +
                  uint64_t(TT_DSV41_VOCAB + TT_BH_DRAM_CHANNELS - 1u) / TT_BH_DRAM_CHANNELS * TT_NPF_EMBED_BYTES <=
              0xFF000000ull);
// Below a table chip's buckets, the chain's last chip's staged rows: layer 0's inputs of the rows the host computes
// (an image's span), each a tokens' table row's bytes with the row's mark in its streams (TT_NPF_ROW_IMAGE), staged
// row s in channel s % 8 at TT_NPF_TABLE_STAGED_ADDR + s / 8 * TT_NPF_EMBED_BYTES. The token word
// TT_NPF_TOKEN_STAGED + s names it in a prompt's tokens: the sender that embeds sends the row from there, and to
// Engram the position is dead, as the release's image positions are: its own ids and every lookback that reaches
// it or past it take the pad's.
#define TT_NPF_TOKEN_STAGED 0x80000000u
#define TT_NPF_TABLE_STAGED_ADDR 0xB000000u
#define TT_NPF_STAGED_ROWS                                                                                             \
    ((TT_NPF_TABLE_DRAM_ADDR - TT_NPF_TABLE_STAGED_ADDR) / TT_NPF_EMBED_BYTES * TT_BH_DRAM_CHANNELS)
constexpr bool npf_token_staged(uint32_t token) {
    return token >= TT_NPF_TOKEN_STAGED && token - TT_NPF_TOKEN_STAGED < TT_NPF_STAGED_ROWS;
}
constexpr uint32_t npf_table_row_dram(uint32_t bucket, uint32_t row) {
    return TT_NPF_TABLE_DRAM_ADDR + bucket * TT_DSV41_ENGRAM_BUCKET_DRAM_BYTES +
           row / TT_BH_DRAM_CHANNELS * TT_DSV41_ENGRAM_ROW_BYTES;
}
// A lookup tile (BRISC): the pass's rows from `first`, `rows` of them, TT_NPF_LOOKUP_ROWS at a time. A row's record
// from DRAM (TtNpfStores at stores_addr, oa_addr), its ids hashed for the module (TtDsv41EngramHash at hash_addr,
// the tree's dsv41_engram_rows), its rows of the chip's buckets, the module's lookups from `lookup`, read into
// their places in the record's x, and the record to o_addr. work_addr is npf_lookup_work_bytes of L1. With go_addr
// the job is `passes` passes at a plan tile's gos, as a site tile's (TtNpfSiteJob). cycles_addr takes the job's
// cycles, then those it waited for a go, for reads, those of its hashes, of its lay-out and of its writes.
#define TT_NPF_LOOKUP_ROWS 16u
struct TtNpfLookupJob {
    uint32_t nonce;
    uint32_t start;
    uint32_t kind;
    uint32_t first;
    uint32_t rows;
    uint32_t stores_addr;
    uint32_t hash_addr;
    uint32_t lookup;
    uint32_t work_addr;
    uint32_t cycles_addr;
    uint32_t passes;
    uint32_t go_addr;
    uint32_t done_coord;
    uint32_t done_addr;
};
static_assert(TT_EP32_JOB_HEADER_OK(TtNpfLookupJob));
// A lookup tile's work area: the rows' records, and a slot a row's lookup.
constexpr uint32_t npf_lookup_work_bytes =
    TT_NPF_LOOKUP_ROWS * (TT_NPF_ENGRAM_RECORD_BYTES + TT_NPF_TABLE_LOOKUPS * TT_DSV41_ENGRAM_ROW_SLOT_BYTES);
static_assert(TT_NPF_ENGRAM_RECORD_BYTES <= TT_NPF_LINK_PAYLOAD);
static_assert(TT_DSV41_ENGRAM_LOOKUPS % TT_NPF_TABLE_LOOKUPS == 0u && TT_NPF_ENGRAM_RECORD_BYTES % 64u == 0u &&
              TT_NPF_ENGRAM_RECORD_BYTES <= TT_NOC_MAX_BULK_BYTES && TT_NPF_LOOKUP_ROWS * TT_NPF_TABLE_LOOKUPS < 128u &&
              uint64_t(TT_NPF_TABLE_DRAM_ADDR) + uint64_t(TT_NPF_TABLE_LOOKUPS) * TT_DSV41_ENGRAM_BUCKET_DRAM_BYTES <=
                  0x100000000ull);

// The head of Engram's table chain (BRISC), the rows-in tile of its first chip: the pass's `rows` rows' ids lines
// from their prompts' tokens. A segment names its prompt's token ids in DRAM (TtNpfSegment, tokens); the tile takes
// each segment's rows' and those of the three positions before them, maps each through the token map (a token's
// compressed id a word, `tokens` of them at map_addr in channel 0, read into L1 once), and writes each row's line
// of its record at oa_addr (the records TT_NPF_ENGRAM_RECORD_BYTES apart, the line after TT_NPF_ENGRAM_X_BYTES):
// the row's own compressed id and those of the three positions before it, nearest first, the pad token's before
// the prompt's start and from a staged row's position back (npf_token_staged), and then the row's token itself
// (word TT_NPF_LINE_TOKEN), which the rows' embedding takes from there. A record's x is left as it is: each table
// chip writes its part. Another token at or past `tokens` fails the job. work_addr is npf_head_work_bytes of L1. With
// go_addr the job is `passes` passes at a plan tile's gos, as a site tile's (TtNpfSiteJob). cycles_addr takes the job's
// cycles, then those it waited for a go, for reads, those of its lines and of its writes.
#define TT_EP32_KIND_NPF_HEAD 93u
#define TT_NPF_LINE_TOKEN TT_DSV41_ENGRAM_NGRAM
#define TT_NPF_HEAD_BATCH 128u
#define TT_NPF_HEAD_MAX_ROWS 16384u
struct TtNpfHeadJob {
    uint32_t nonce;
    uint32_t start;
    uint32_t kind;
    uint32_t rows;
    uint32_t stores_addr;
    uint32_t map_addr;
    uint32_t tokens;
    uint32_t work_addr;
    uint32_t cycles_addr;
    uint32_t passes;
    uint32_t go_addr;
    uint32_t done_coord;
    uint32_t done_addr;
};
static_assert(TT_EP32_JOB_HEADER_OK(TtNpfHeadJob));
// A head tile's work area: the pass's segments, the token map, a segment's tokens with those before them from a
// line's start, and two batches of lines.
constexpr uint32_t npf_head_map_bytes = (TT_DSV41_VOCAB * 4u + 63u) / 64u * 64u;
constexpr uint32_t npf_head_tokens_bytes = (TT_NPF_HEAD_MAX_ROWS + 32u) * 4u;
constexpr uint32_t npf_head_work_bytes =
    TT_NPF_SEGMENTS_BYTES + npf_head_map_bytes + npf_head_tokens_bytes + 2u * TT_NPF_HEAD_BATCH * 64u;
static_assert(npf_head_work_bytes % 64u == 0u && TT_DSV41_ENGRAM_NGRAM <= 16u);

#define TT_EP32_KIND_NPF_PROGRAM 108u

// A tile's stages of a chunk in place, one launch: `laps` laps (a lap a layer) of `count` entries, entry n of them
// all the TtNpfProgramEntry at table_addr + n * its size of the endpoint table_coord. An entry is one of the jobs
// above without a plan tile's go (its go_addr 0), read into the tile's L1 when the tile comes to it. First its
// loads, each `bytes` of the endpoint `coord` from `addr` to `to` of L1, whole lines: what the job's addresses
// name, so the tile keeps nothing from one entry to the next and each has all of the jobs' L1. Then, with a `turn`
// (from 1, of the lap's `turns`), its wait for the pacer tile's go of that turn (TtNpfGo at TT_NPF_PROGRAM_GO_ADDR:
// the turns given, counted over the laps), and the job. An entry of kind 0 is no job, a turn the tile only
// answers. With go_word the go's `units` is that word of the job (a units job's units). The tile answers a turn at
// done_addr of the tile done_coord once the entry after it is read and loaded, so when a turn is given every
// tile's L1 is laid for it (a pacer's lists and another tile's lines then land on the job's place): the turn, the
// cycles its job took, those the tile waited for its go, and those of the next entry's read and loads. Its first
// answer, of turn 0, is its first entry's: the answer's fifth word is 1 from then on, and the pacer gives no turn
// before every tile's is. The entry and the go are in the worker's program slots past the first (ep32.h), which a
// single job leaves free. With an entry's cycles_addr (where its job leaves its cycles) the eight words after the
// job's first there go in the answer's last eight: what the turn's time was on the tile.
// With `period` the table holds that many laps and the tile goes round it: lap l runs the entries of lap
// l % period. An entry's job then takes the lap in its word lap_word, and in its word loop_word the laps of the
// rounds before (l - l % period), where it has them: what a lap's marks count from.
// The lap is the run's, which a go names (TtNpfGo's lap): the lap after the one the tile ran last, whose first
// entry it has read and loaded by then, or a later one, a seek. A seek comes as a go that gives no turn (the pass
// of the last turn given) while the tile waits for a lap's first: the tile reads and loads the named lap's first
// entry in place of the one it had and answers with the lap, from 1, in its answer's sixth word. `laps` counts the
// laps the tile runs, and its turns count from them.
// cycles_addr takes the job's cycles.
#define TT_NPF_PROGRAM_LOADS 28u
struct TtNpfProgramLoad {
    uint32_t coord;
    uint32_t addr;
    uint32_t to;
    uint32_t bytes;
};
struct TtNpfProgramEntry {
    uint32_t job[TT_EP32_JOB_BYTES / 4u];
    uint32_t turn;
    uint32_t go_word;
    uint32_t loads;
    uint32_t cycles_addr;
    uint32_t lap_word;
    uint32_t loop_word;
    uint32_t pad[10];
    TtNpfProgramLoad load[TT_NPF_PROGRAM_LOADS];
};
#define TT_NPF_PROGRAM_ENTRY_ADDR (TT_EP32_PROGRAM_ADDR + TT_EP32_JOB_BYTES)
#define TT_NPF_PROGRAM_GO_ADDR (TT_NPF_PROGRAM_ENTRY_ADDR + uint32_t(sizeof(TtNpfProgramEntry)))
static_assert(sizeof(TtNpfProgramEntry) == 1024u &&
              TT_NPF_PROGRAM_GO_ADDR + 3u * sizeof(TtNpfGo) <=
                  TT_EP32_PROGRAM_ADDR + TT_EP32_PROGRAM_JOBS * TT_EP32_JOB_BYTES);
struct TtNpfProgramJob {
    uint32_t nonce;
    uint32_t start;
    uint32_t kind;
    uint32_t count;
    uint32_t laps;
    uint32_t turns;
    uint32_t table_coord;
    uint32_t table_addr;
    uint32_t done_coord;
    uint32_t done_addr;
    uint32_t cycles_addr;
    uint32_t period;
    uint32_t narrow_addr = 0;
};
static_assert(TT_EP32_JOB_HEADER_OK(TtNpfProgramJob));

#define TT_EP32_KIND_NPF_PACER 109u
#define TT_EP32_KIND_NPF_CAST 110u

// Cast job (in-place prefill's rows between chips): the tile sends a list's pieces
// into its chip's pumps (TtDsv41Pumps at pumps_addr, pieces of `payload` bytes and a tail), a producer of each as
// decode's are: its claims by a NoC atomic, a pump's credit read over the NoC. The list is in DRAM at list_addr on
// list_coord: a line whose first word is its count, TT_NPF_CAST_LIST_ENTRIES at most, then its entries, which the
// tile reads TT_NPF_CAST_ENTRIES at a time. An entry's piece
// is `lines` lines of 64 B read from `addr` of the stores' channel and endpoint `from` (npf_cast_from; the stores at
// stores_addr), or with TT_NPF_CAST_WORD no read and `addr` its first word; it goes to pump `pump` of the pumps
// with the tail's route, meta, kind and dests the entry's, so a hub that lands by place (TtEp32PumpHubJob) puts it
// where its meta says. A word's entry sends its word plus mark_base: a mark of a table that goes round
// (TtNpfProgramEntry's loop_word). work_addr is npf_cast_work_bytes of L1. cycles_addr takes the job's cycles,
// then those it waited for reads, for credit and for its frames to leave, those its claims took, and its pieces.
// An entry of more lines than a piece's is a run: its lines go as pieces one after another, each to land after the
// one before it (its meta's address on by the lines sent).
// With `budget` the list is a paced one: a go sends that many pieces at the most, from where the go before
// stopped. The list's second line is then the job's place (TtNpfCastPlace), which the tile writes back through
// place_coord, the endpoint for writes of the list's channel, after a go that sent any, and the entries start a
// line later; the host may add entries and then raise the count while the job's gos run. `lap` is the go's lap
// (TtNpfProgramEntry's lap_word), for the place's account.
#define TT_NPF_CAST_BATCH 8u
#define TT_NPF_CAST_ENTRIES 4096u
#define TT_NPF_CAST_LIST_ENTRIES 98304u
#define TT_NPF_CAST_WORD 0xFFFFFFFFu
struct TtNpfCastEntry {
    uint32_t from;
    uint32_t addr;
    uint32_t lines;
    uint32_t pump;
    uint32_t route;
    uint32_t meta;
    uint32_t kind;
    uint32_t dests;
};
constexpr uint32_t npf_cast_from(uint32_t channel, uint32_t endpoint) {
    return channel | endpoint << 8;
}
constexpr uint32_t npf_cast_channel(uint32_t from) {
    return from & 0xFFu;
}
constexpr uint32_t npf_cast_endpoint(uint32_t from) {
    return from >> 8;
}
constexpr uint32_t npf_cast_slot_bytes(uint32_t payload) {
    return (payload + TT_NPF_LINK_TAIL_BYTES + 63u) / 64u * 64u;
}
// A cast tile's work area: its producer's lines (a claim and a credit line a pump), its list, then two batches'
// frames.
constexpr uint32_t npf_cast_lines_at(uint32_t work) {
    return work;
}
constexpr uint32_t npf_cast_list_at(uint32_t work) {
    return work + 256u;
}
// The list's first two lines in L1, its count's and a paced one's place, then a window of its entries.
constexpr uint32_t npf_cast_entries_at(uint32_t work) {
    return npf_cast_list_at(work) + 128u;
}
constexpr uint32_t npf_cast_frames_at(uint32_t work) {
    return npf_cast_entries_at(work) + TT_NPF_CAST_ENTRIES * uint32_t(sizeof(TtNpfCastEntry));
}
constexpr uint32_t npf_cast_work_bytes(uint32_t payload) {
    return npf_cast_frames_at(0u) + 2u * TT_NPF_CAST_BATCH * npf_cast_slot_bytes(payload);
}
struct TtNpfCastJob {
    uint32_t nonce;
    uint32_t start;
    uint32_t kind;
    uint32_t payload;
    uint32_t list_coord;
    uint32_t list_addr;
    uint32_t stores_addr;
    uint32_t pumps_addr;
    uint32_t work_addr;
    uint32_t cycles_addr;
    uint32_t mark_base;
    uint32_t budget;
    uint32_t place_coord;
    uint32_t lap;
};
// A paced list's place: the entry the job is at and the lines of it sent; then its account: the pieces sent in
// all, the gos that sent any, the first and the last of those gos' laps, each from 1, and those gos' cycles.
struct TtNpfCastPlace {
    uint32_t entry;
    uint32_t lines;
    uint32_t pieces;
    uint32_t gos;
    uint32_t first_lap;
    uint32_t last_lap;
    uint32_t cycles;
    uint32_t pad[9];
};
static_assert(TT_EP32_JOB_HEADER_OK(TtNpfCastJob) && sizeof(TtNpfCastEntry) == 32u && sizeof(TtNpfCastPlace) == 64u);
constexpr uint32_t npf_cast_list_bytes = 64u + TT_NPF_CAST_LIST_ENTRIES * uint32_t(sizeof(TtNpfCastEntry));

// In place a chip names its own `rows` rows 0 to rows - 1 and chip s's row r, which it holds only for its experts,
// rows * (1 + s) + r: where that row's x lands in its x store and where its units' records of it lie.
constexpr uint32_t npf_cast_landed_row(uint32_t rows, uint32_t source, uint32_t row) {
    return rows * (1u + source) + row;
}
constexpr uint32_t npf_cast_row(uint32_t chip, uint32_t rows, uint32_t source, uint32_t row) {
    return source == chip ? row : npf_cast_landed_row(rows, source, row);
}
// A pair: a row asks an expert for its record. `row` is the row as the expert's chip names it (npf_cast_row), its
// rank among the row's experts TT_NPF_ROUTE_RANK bits up, as a unit's route; `weight` the route's, FP32.
struct TtNpfPair {
    uint32_t row;
    uint32_t expert;
    uint32_t weight;
};
// The pairs a chip asks of another in a lap, a list: a line whose words are their count and the lap's mark, then
// the pairs, every pair of a home's rows at the most (npf_pairs_most). A chip's pairs store holds chip s's list in
// channel s % 8 at its address + s / 8 * npf_pairs_slot_bytes(rows), the homes' rows the stores' home_rows.
// TT_NPF_PAIRS_MAX is the pairs of one piece of a cast: a longer list goes as a run of pieces and is read a part at
// a time (npf_pairs.h), its first part the stores' pairs_cut pairs. A list's line also has its home's rows that
// count in the lap (TtNpfCounted) from its word TT_NPF_PAIRS_COUNTED_WORD: a home's pacer takes the shared expert's
// rows from its own list's.
#define TT_NPF_PAIRS_COUNTED_WORD 2u
#define TT_NPF_PAIRS_MAX ((TT_NPF_ROW_BYTES - 64u) / uint32_t(sizeof(TtNpfPair)))
constexpr uint32_t npf_pairs_bytes(uint32_t count) {
    return (64u + count * uint32_t(sizeof(TtNpfPair)) + 63u) / 64u * 64u;
}
constexpr uint32_t npf_pairs_most(uint32_t rows) {
    return rows * TT_DSV41_TOP_K;
}
constexpr uint32_t npf_pairs_slot_bytes(uint32_t rows) {
    return npf_pairs_bytes(npf_pairs_most(rows));
}
// A pair past a list's first part as a dispatch keeps it until the list is written: the chip it asks, and the pair.
struct TtNpfSpill {
    uint32_t chip;
    TtNpfPair pair;
};
static_assert(sizeof(TtNpfSpill) == 16u);
// Where a layer's routed experts lie over the chips of a run in place: expert e on the count[e] chips from
// chip[first[e]] on (none: no chip holds it), a copy of it each, and `held` the experts of the chip that takes the
// table, a bit each. A row's pair of an expert goes to one copy: row r of home h's to the copy whose share holds
// (h + r) % the shares' sum, a copy's share its `upto` less the copy before's (an expert's last `upto` is the sum),
// so a hot expert's rows are spread over its copies by their shares, each home's alike; with a share of 1 each
// that is copy (h + r) % count. A chip has TT_NPF_EXPERT_COPY_SLOTS slots a layer past its TT_DSV41_CHIP_EXPERTS
// for copies at the most.
#define TT_NPF_EXPERT_COPY_SLOTS 1u
#define TT_NPF_EXPERT_COPIES (TT_EP32_CHIPS * (TT_DSV41_CHIP_EXPERTS + TT_NPF_EXPERT_COPY_SLOTS))
struct TtNpfExpertChips {
    uint16_t first[TT_DSV41_EXPERTS];
    uint16_t count[TT_DSV41_EXPERTS];
    uint8_t chip[(TT_NPF_EXPERT_COPIES + 63u) / 64u * 64u];
    uint8_t upto[(TT_NPF_EXPERT_COPIES + 63u) / 64u * 64u];
    uint32_t held[(TT_DSV41_EXPERTS + 31u) / 32u];
    uint32_t pad[4];
};
static_assert(sizeof(TtNpfExpertChips) % 64u == 0u && TT_DSV41_EXPERTS % 32u == 0u);
// The chip that takes row `row` of home `home`'s pair of `expert`; TT_EP32_CHIPS when the table names none.
static inline uint32_t npf_pair_chip(const volatile TtNpfExpertChips &at, uint32_t expert, uint32_t home,
                                     uint32_t row) {
    if (expert >= TT_DSV41_EXPERTS) {
        return TT_EP32_CHIPS;
    }
    const uint32_t first = at.first[expert], count = at.count[expert];
    if (count == 0u || first + count > TT_NPF_EXPERT_COPIES) {
        return TT_EP32_CHIPS;
    }
    // An expert of one copy has no share to read: most pairs of a lap are such.
    if (count == 1u) {
        return at.chip[first];
    }
    const uint32_t shares = at.upto[first + count - 1u];
    if (shares == 0u) {
        return TT_EP32_CHIPS;
    }
    const uint32_t share = (home + row) % shares;
    uint32_t copy = first;
    while (at.upto[copy] <= share) {
        ++copy;
    }
    return at.chip[copy];
}
static inline bool npf_expert_held(const volatile TtNpfExpertChips &at, uint32_t expert) {
    return expert < TT_DSV41_EXPERTS && (at.held[expert / 32u] >> expert % 32u & 1u);
}

// A lap's mark: what a chip's casts of lap `lap` leave in every other chip's marks when they have landed there.
constexpr uint32_t npf_cast_mark(uint32_t lap) {
    return lap + 1u;
}

#define TT_EP32_KIND_NPF_CAST_PLAN 111u
// A halves tile of Engram's lookups in place (npf_engram.h, TtNpfHalvesJob).
#define TT_EP32_KIND_NPF_HALVES 112u

// Cast plan job (in-place prefill): the tile makes its chip's cast tiles' lists of a lap's expert exchange, list t
// (TtNpfCastJob's; TT_NPF_CAST_PLAN_ENTRIES of it in L1 at a time) in channel t at lists_addr, for `casts` cast
// tiles, a pump's pieces all in list pump % casts. The chip is `chip` of `chips`, the lap's layer's routed experts
// over them as the table at places_addr says (TtNpfExpertChips, the chip's own), those of the mask `homes` with
// `rows` rows each (the others run only units); the stores at
// stores_addr are the lap's, the chip's pumps at pumps_addr. Every list ends with a mark for each lane and first hop:
// the word npf_cast_mark(lap) to the line of (chip, lane) at marks_addr of the place TT_EP32_PUMP_PLACE_TILES
// (TtEp32PumpPlaces), their pacers, of the other chips: a dispatch's of them all, a combine's of the homes.
// The dispatch (`combine` 0), from the chip's rows' routes: the pairs each chip is asked for, its own into its
// pairs store at pairs_addr and the others' staged at pairs_out_addr (chip d's as the pairs store holds chip d's)
// and cast first, each to land in its chip's pairs store, and after them, with pairs_marks_addr, a mark there
// as the lists' last, of the lane and first hop a chip's pairs take: a chip can plan its units while the x come;
// then each row's x a first hop, to land at the row's place (npf_cast_row) in the x stores of its experts' chips.
// The combine (`combine` 1), from the pairs the other homes asked (the pairs store): each one's record, which a
// unit left in the column of its expert (the experts at experts_addr, npf_record_column), in two pieces to its
// row's chip, to land where that chip's sums take the row's record of that rank.
// work_addr is npf_cast_plan_work_bytes(casts) of L1. cycles_addr takes the job's cycles and its pieces.
// With tables_addr the layer has two table sets in DRAM, one after the other there at the endpoint tables_coord,
// and the job takes the one the host's post line names for the lap in place of the table at places_addr: bit
// set_bit of the sets' words of the line at sets_addr of the tile sets_coord (a pacer's, TT_NPF_POST_*).
// The host's post line, the line of a pacer's start word: its second word the chunks posted (TtNpfPacerJob's
// post_addr), and from TT_NPF_POST_SETS_WORD two words of the layers' table sets as they stand, bit l layer l's:
// the host turns a layer's bit when its other set is ready, on a chip at a time, and a plan takes the set its
// chip's line names when it runs. Its word TT_NPF_POST_STOP_WORD, not 0, ends the run at the post it waits for:
// the pacer gives every tile the go TT_NPF_GO_STOP, on which a program tile ends, and ends.
// For a pacer whose posts name their laps (TtNpfPacerJob's chunk_laps) the second word counts the posts, and a
// post's laps are there before it counts: the run's lap of its first in the word TT_NPF_POST_FIRST_WORD and how
// many in the word TT_NPF_POST_LAPS_WORD.
// With counted_addr a dispatch takes only the lap's rows that count (TtNpfCounted, the words of the line there in
// channel 0, its segments' first): it makes no pair and casts no x of any other row, and every list's line says
// which they were. Without it every row counts.
#define TT_NPF_POST_COUNT_WORD 1u
#define TT_NPF_POST_SETS_WORD 2u
#define TT_NPF_POST_SETS 64u
#define TT_NPF_POST_STOP_WORD 4u
#define TT_NPF_POST_FIRST_WORD 5u
#define TT_NPF_POST_LAPS_WORD 6u
#define TT_NPF_POST_PACE_WORD 7u
#define TT_NPF_GO_STOP 0xFFFFFFFFu
#define TT_NPF_CAST_PLAN_ENTRIES 4096u
struct TtNpfCastPlanJob {
    uint32_t nonce;
    uint32_t start;
    uint32_t kind;
    uint32_t combine;
    uint32_t chip;
    uint32_t chips;
    uint32_t rows;
    uint32_t lap;
    uint32_t casts;
    uint32_t stores_addr;
    uint32_t pumps_addr;
    uint32_t experts_addr;
    uint32_t lists_addr;
    uint32_t pairs_addr;
    uint32_t pairs_out_addr;
    uint32_t marks_addr;
    uint32_t work_addr;
    uint32_t cycles_addr;
    uint32_t homes;
    uint32_t pairs_marks_addr;
    uint32_t places_addr;
    uint32_t tables_coord;
    uint32_t tables_addr;
    uint32_t sets_coord;
    uint32_t sets_addr;
    uint32_t set_bit;
    uint32_t counted_addr;
};
static_assert(TT_EP32_JOB_HEADER_OK(TtNpfCastPlanJob) && TT_NPF_CAST_PLAN_ENTRIES % 2u == 0u);
// A combine's list at the most, every pair of every other home of `rows` rows its own: two pieces a pair, then its
// marks.
constexpr uint32_t npf_combine_list_entries(uint32_t rows) {
    return 2u * (TT_EP32_CHIPS - 1u) * npf_pairs_most(rows) + 2u * TT_EP32_PUMP_NEXT;
}
// A cast plan tile's work area: a list's first part's place a chip, two chunks of routes, a word a row, the lists,
// then a dispatch's pairs past the first parts (TtNpfSpill) and a cut list's lines after those that leave from its
// place.
constexpr uint32_t npf_cast_plan_list_bytes = 64u + TT_NPF_CAST_PLAN_ENTRIES * uint32_t(sizeof(TtNpfCastEntry));
constexpr uint32_t npf_cast_plan_rows = 1024u;
constexpr uint32_t npf_cast_plan_chunks_at(uint32_t work) {
    return work + 32u * TT_NPF_ROW_BYTES;
}
constexpr uint32_t npf_cast_plan_dests_at(uint32_t work) {
    return npf_cast_plan_chunks_at(work) + 2u * TT_NOC_MAX_BULK_BYTES;
}
constexpr uint32_t npf_cast_plan_lists_at(uint32_t work) {
    return npf_cast_plan_dests_at(work) + npf_cast_plan_rows * 4u;
}
constexpr uint32_t npf_cast_plan_spill_at(uint32_t work, uint32_t casts) {
    return npf_cast_plan_lists_at(work) + casts * npf_cast_plan_list_bytes;
}
constexpr uint32_t npf_cast_plan_tail_at(uint32_t work, uint32_t casts) {
    return npf_cast_plan_spill_at(work, casts) + npf_pairs_most(npf_cast_plan_rows) * uint32_t(sizeof(TtNpfSpill));
}
constexpr uint32_t npf_cast_plan_work_bytes(uint32_t casts) {
    return npf_cast_plan_tail_at(0u, casts) + npf_pairs_slot_bytes(npf_cast_plan_rows);
}

// A chip's pacer tile (one core): the turns of its program tiles (TtNpfProgramJob), `tiles` of them at the coords
// at coords_addr (a word a tile), tile t's answers the line at done_addr + 64 t. `laps` laps of `turns` turns: a
// turn's go to every tile once all have answered the turn before. With experts_turn (from 1) that turn of a lap is
// its expert stage's, planned before it is given as a plan tile plans a pass (TtNpfPlanJob, npf_plan.h): the
// lap's `rows` rows' routes from its stores (TT_NPF_STORE_PLACES at stores_addr, a lap's as a pass's), the experts
// at experts_addr and the layout at layout_addr, whose tiles are the first of the program tiles, their units
// entries' lists at its list_addr; a tile's go then carries its units. times_addr takes a line a turn of the last
// lap: when it was given and when all had answered it (cycles from the job's start), then of its tiles' answers
// the longest job, the jobs' sum, the longest wait for the go and the longest read and loads, then the cycles of
// its plan. work_addr is work_bytes of L1: TT_NPF_PACER_WORK_BYTES the gos leave from, then a plan's work area.
// cycles_addr takes the job's cycles, then those of its plans by part (the counting, the planning, the units'
// writes, the sorting), why a plan gave up as a plan tile says it (TT_NPF_PLAN_GAVE_UP_WORD), and from
// TT_NPF_PLAN_PACKED_WORD the most of any lap's plan: its rounds, its chains, and its first round's chains, those
// whose banks the chip streamed at once.
// With pairs_addr the chip is one of `chips` that run a lap together (TtNpfCastPlanJob): its expert stage is
// planned from the pairs the chips of the mask `homes` ask of it, their lists in its pairs store there, and a
// gate holds a turn of a lap until the first word of each of its `lines` lines at marks_addr (L1) is the lap's mark
// or past it (npf_cast_mark; a line no chip marks is preset past any): its plan and its gos, or with `late` only
// its gos, so that a turn is planned on one gate's marks while another's come. The work area then holds the lists
// whole (npf_pairs_slot_bytes each). A turn's line at times_addr has its gates' wait after its plan's cycles.
// With unit_parts the units are in parts (TtNpfUnit): program tiles [s * unit_parts, (s + 1) * unit_parts) are the
// layout's tile s, whose units' up parts they run in the expert stage's turn and whose down parts the first
// npf_unit_down_parts of them run in the turn after it, from the second of a tile's two lists; unit n of the lap's
// units, a place's after those of the places before it and the shared expert's last, has its hidden record in
// channel n % 8 (a chain's units a channel each) at the stores' hidden_addr + n / 8 * TT_NPF_HIDDEN_BYTES, and the
// lap's rows are whole units. A share of the shared expert's units (TtNpfLayout's shared_shares) is a unit's parts
// of its share of the banks.
// experts_addr holds `layers` layers' experts one after another (TT_NPF_EXPERT_PLACES each), and lap l is planned
// from those of layer l % layers: a chunk's laps are its layers. With start_addr the first turn waits until the
// word there (L1) is not 0: the host's, so that the chips of a run start their laps together. With laps_addr (L1)
// every turn of a lap leaves four words there, lap p's turn i at word 4 (p % TT_NPF_PACER_KEPT_LAPS * turns + i),
// p the laps given before it (the run's lap where every lap is given, fewer where posts name some),
// so a run's last laps are kept: when it was given and
// when all had answered it, as a line at times_addr has them, the units its gos carried to the layout's tiles,
// and in the expert stage's turn its plan's chains, the plan's rounds 16 bits up. With census_addr (L1) a lap
// leaves TT_NPF_CENSUS_WORDS words there, lap p's from word TT_NPF_CENSUS_WORDS * (p % TT_NPF_PACER_KEPT_LAPS): a
// word an expert with rows in its plan, the expert 16 bits up and its rows, in the experts' order, then zeros.
// With post_addr (L1) the host posts the chunks one at a time: chunk k's first turn waits until the word there is
// past k (TT_NPF_POST_COUNT_WORD of the host's post line).
// With chunk_laps too a post names its laps (TT_NPF_POST_FIRST_WORD): the run's laps are counted in a programs'
// table of chunk_laps laps a chunk, the run's chunk n's lap l being lap n * chunk_laps + l, so a lap's marks, its
// stores and its tiles' entries are those of its place in the table whatever laps before it no post named. A
// post's laps are one chunk's, among its first `layers`, at or past the lap after the last given; the pacer gives
// those laps' turns and then waits for the next post. Lap l is planned from the experts of layer l % chunk_laps.
// Before the first turn of a post that does not go on from the lap after the last given, every tile is given the
// post's first lap and has answered it (a seek, TtNpfProgramJob). The words of cycles_addr from
// TT_NPF_PACER_SEEKS_WORD take the seeks so far and the longest one's cycles.
// Across chips a home (`chip` of the mask `homes`) plans the shared expert's units over its rows that count in the
// lap alone, as its own list's line has them (TT_NPF_PAIRS_COUNTED_WORD); with units in parts they start on a
// unit's row or lie in one chain's rows, or the plan is given up (TT_NPF_PLAN_GAVE_UP_COUNTED).
// With ring_laps too a chunk's laps from `layers` on, that many, have no expert stage (a layer that leaves its ring
// alone): a post may name them, and such a lap has no plan, no units in its gos and no census, and waits at no
// gate from the expert stage's turn on.
#define TT_NPF_PACER_SEEKS_WORD 5u
// Word 9 of the pacer's cycles line follows the late-pair counters.
// Zeroed at load. Counts actual turns, independent of table seeks.
#define TT_NPF_PACER_COMPLETED_WORD 9u
#define TT_NPF_PACER_KEPT_LAPS 40u
#define TT_NPF_CENSUS_WORDS 16u
static_assert(TT_DSV41_CHIP_EXPERTS + TT_NPF_EXPERT_COPY_SLOTS <= TT_NPF_CENSUS_WORDS &&
              TT_DSV41_EXPERTS <= 1u << 16u && TT_EP32_CHIPS * npf_cast_plan_rows < 1u << 16u);
#define TT_NPF_PACER_GATES 6u
// A gate's lines at the most: a chip's of each of its two lanes.
#define TT_NPF_PACER_MARKS (2u * TT_EP32_CHIPS)
struct TtNpfPacerGate {
    uint32_t turn;
    uint32_t marks_addr;
    uint32_t lines;
    uint32_t late;
};
#define TT_NPF_PACER_TILES 160u
#define TT_NPF_PACER_WORK_BYTES (32u * 64u)
struct TtNpfPacerJob {
    uint32_t nonce;
    uint32_t start;
    uint32_t kind;
    uint32_t tiles;
    uint32_t turns;
    uint32_t laps;
    uint32_t coords_addr;
    uint32_t done_addr;
    uint32_t times_addr;
    uint32_t work_addr;
    uint32_t work_bytes;
    uint32_t cycles_addr;
    uint32_t experts_turn;
    uint32_t rows;
    uint32_t stores_addr;
    uint32_t experts_addr;
    uint32_t layout_addr;
    uint32_t pairs_addr;
    uint32_t chips;
    TtNpfPacerGate gate[TT_NPF_PACER_GATES];
    uint32_t unit_parts;
    uint32_t homes;
    uint32_t layers;
    uint32_t start_addr;
    uint32_t laps_addr;
    uint32_t census_addr;
    uint32_t post_addr;
    uint32_t chunk_laps;
    uint32_t chip;
    uint32_t ring_laps;
    uint32_t dual = 0;
};
static_assert(TT_EP32_JOB_HEADER_OK(TtNpfPacerJob) && sizeof(TtNpfPacerJob) <= TT_EP32_JOB_BYTES);

// A puller tile of the in-place lay: at its go the tile
// reads its list from DRAM at list_addr of list_coord, a line whose first word is its count, TT_NPF_PULL_LIST_ENTRIES
// at most, then its entries, TT_NPF_PULL_WINDOW at a time. An entry's `bytes` are read from the host's address
// host_hi:host_lo through the PCIe tile host_coord (NOC_TARG_ADDR_MID the upper word, as dram_bench.cpp's) and
// written to DRAM channel `channel` at dram_addr through write[channel], pieces of TT_NOC_MAX_BULK_BYTES at most,
// TT_NPF_PULL_SLOTS of them read into one half of its ring while the other half's are written. Every address and
// count is whole 64 B lines, and an entry's host bytes do not cross a 4 GB line. Once every write is acknowledged
// the tile writes the list's first line back with its count 0 through list_write_coord, so a go with no lay laid
// costs a line's read. work_addr is npf_pull_work_bytes of L1. cycles_addr takes the job's cycles, then those it
// waited for reads and for writes, its entries and its pieces.
#define TT_EP32_KIND_NPF_PULL 113u
#define TT_NPF_PULL_LIST_BYTES 0x20000u
#define TT_NPF_PULL_WINDOW 512u
#define TT_NPF_PULL_SLOTS 4u
struct TtNpfPullEntry {
    uint32_t host_lo;
    uint32_t host_hi;
    uint32_t channel;
    uint32_t dram_addr;
    uint32_t bytes;
    uint32_t pad[3];
};
#define TT_NPF_PULL_LIST_ENTRIES ((TT_NPF_PULL_LIST_BYTES - 64u) / uint32_t(sizeof(TtNpfPullEntry)))
// A puller's work area: its list's first line, a window of its entries, then its ring's two halves.
constexpr uint32_t npf_pull_entries_at(uint32_t work) {
    return work + 64u;
}
constexpr uint32_t npf_pull_ring_at(uint32_t work) {
    return npf_pull_entries_at(work) + TT_NPF_PULL_WINDOW * uint32_t(sizeof(TtNpfPullEntry));
}
constexpr uint32_t npf_pull_work_bytes = npf_pull_ring_at(0u) + 2u * TT_NPF_PULL_SLOTS * TT_NOC_MAX_BULK_BYTES;
struct TtNpfPullJob {
    uint32_t nonce;
    uint32_t start;
    uint32_t kind;
    uint32_t list_coord;
    uint32_t list_write_coord;
    uint32_t list_addr;
    uint32_t host_coord;
    uint32_t work_addr;
    uint32_t cycles_addr;
    uint32_t write[TT_BH_DRAM_CHANNELS];
};
static_assert(TT_EP32_JOB_HEADER_OK(TtNpfPullJob) && sizeof(TtNpfPullJob) <= TT_EP32_JOB_BYTES &&
              sizeof(TtNpfPullEntry) == 32u && TT_NPF_PULL_WINDOW * sizeof(TtNpfPullEntry) % 64u == 0u &&
              npf_pull_work_bytes % 64u == 0u);

constexpr bool npf_kind(uint32_t kind) {
    return kind == TT_EP32_KIND_NPF_UNITS || kind == TT_EP32_KIND_NPF_SUMS || kind == TT_EP32_KIND_NPF_PLAN ||
           kind == TT_EP32_KIND_NPF_ROUTER || kind == TT_EP32_KIND_NPF_MERGE || kind == TT_EP32_KIND_NPF_SITE ||
           kind == TT_EP32_KIND_NPF_MIX || kind == TT_EP32_KIND_NPF_Q || kind == TT_EP32_KIND_NPF_CORE ||
           kind == TT_EP32_KIND_NPF_OA || kind == TT_EP32_KIND_NPF_OB || kind == TT_EP32_KIND_NPF_HOP ||
           kind == TT_EP32_KIND_NPF_COMPRESS || kind == TT_EP32_KIND_NPF_EMBED || kind == TT_EP32_KIND_NPF_SEND ||
           kind == TT_EP32_KIND_NPF_LAND || kind == TT_EP32_KIND_NPF_SCAN || kind == TT_EP32_KIND_NPF_WKV ||
           kind == TT_EP32_KIND_NPF_LOOKUP || kind == TT_EP32_KIND_NPF_HEAD || kind == TT_EP32_KIND_NPF_SCAN_PLAN ||
           kind == TT_EP32_KIND_NPF_PROGRAM || kind == TT_EP32_KIND_NPF_PACER || kind == TT_EP32_KIND_NPF_CAST ||
           kind == TT_EP32_KIND_NPF_CAST_PLAN || kind == TT_EP32_KIND_NPF_HALVES || kind == TT_EP32_KIND_NPF_PULL ||
           npf_tower_kind(kind);
}

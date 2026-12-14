// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// DeepSeek V4.1 Flash prefill on a device: the prefill image's job kinds,
// their jobs and a tile's L1 under them. The image is decode's sources and dsv41_prefill_fw.cpp (rules.py); its
// jobs are tail jobs, on a tile loaded with the whole image, so their L1 runs from TT_DSV41_IMAGE_END, a home kind's
// (dsv41_pf_home_kind) from the home part's end past it (TT_DSV41_PF_HOME_PART_END). Nothing here
// is decode's: no decode job, struct or address reads this file.
#pragma once

#include "decode/dsv41.h"
#include "decode/dsv41_dram.h"
#include "prefill/dsv41_pf_unit.h"
#include "npf/npf.h"

// The prefill image's kinds, past decode's (dsv41_job_kind). No job is kind 63: it was kept for a bench's device fill
// that was never built. Kind 72 is the unit's leaf (dsv41_pf_unit.h).
#define TT_EP32_KIND_DSV41_PF_RUN 64u
#define TT_EP32_KIND_DSV41_PF_SCAN 65u
#define TT_EP32_KIND_DSV41_PF_DEAL 66u
#define TT_EP32_KIND_DSV41_PF_COMPRESS 67u
#define TT_EP32_KIND_DSV41_PF_HOLD 68u
constexpr bool dsv41_prefill_kind(uint32_t kind) {
    return (kind >= TT_EP32_KIND_DSV41_PF_RUN && kind <= TT_EP32_KIND_DSV41_PF_HOLD) ||
           kind == TT_EP32_KIND_DSV41_PF_UNIT_LEAF || kind == TT_EP32_KIND_DSV41_HC_DOT || npf_kind(kind);
}
static_assert(!dsv41_job_kind(TT_EP32_KIND_DSV41_PF_RUN) && !dsv41_job_kind(TT_EP32_KIND_DSV41_PF_HOLD) &&
              !dsv41_job_kind(TT_EP32_KIND_DSV41_PF_UNIT_LEAF) &&
              TT_EP32_KIND_DSV41_PF_RUN > TT_EP32_KIND_DSV41_HEAD_FILL + 1u);
// A program's image goes by its jobs' kinds (ep32_program_prefill), so no number is a kind of both.
constexpr bool dsv41_kinds_apart() {
    for (uint32_t kind = 0; kind < 256u; ++kind) {
        if (dsv41_job_kind(kind) && dsv41_prefill_kind(kind)) {
            return false;
        }
    }
    return true;
}
static_assert(dsv41_kinds_apart(), "a kind is decode's (dsv41_job_kind) and prefill's (dsv41_prefill_kind)");
// Whether a tile of the run's home chip runs `kind` (the leaf, the dealer, the compressor, the holder): its code is
// the image's home part, which a tile whose program holds such a job is loaded with at TT_DSV41_PF_HOME_PART_ADDR,
// beside the image up to TT_DSV41_IMAGE_END. The scan's kind is none: its low tables are a member's in the step, in
// its ring's low run (TT_DSV41_PFS_KERNEL_ADDR), which a 95K stream's cells need whole.
constexpr bool dsv41_pf_home_kind(uint32_t kind) {
    return kind == TT_EP32_KIND_DSV41_PF_RUN || kind == TT_EP32_KIND_DSV41_PF_DEAL ||
           kind == TT_EP32_KIND_DSV41_PF_COMPRESS || kind == TT_EP32_KIND_DSV41_PF_HOLD;
}
// The kinds whose tile may wait in a standing launch for its jobs (TT_DSV41_PF_WAIT_GO, below): a home chip's
// member's and dealer's and a scan's holder's and scanner's. Every load of one lays its loop line's go.
constexpr bool dsv41_pf_wait_kind(uint32_t kind) {
    return kind == TT_EP32_KIND_DSV41_PF_RUN || kind == TT_EP32_KIND_DSV41_PF_DEAL ||
           kind == TT_EP32_KIND_DSV41_PF_HOLD || kind == TT_EP32_KIND_DSV41_PF_SCAN;
}
// The prefill image's home part (rules.py): the home kinds' entry (dsv41_pf_home_run) and all only it reaches, from
// the image's end, where another tail tile's low L1 starts. A home kind's low L1 starts at the part's end. In the
// image's file it follows the benches' part's whole L1 (brisc.ld).
#define TT_DSV41_PF_HOME_PART_ADDR TT_DSV41_IMAGE_END
#define TT_DSV41_PF_HOME_PART_BYTES 0x8000u
#define TT_DSV41_PF_HOME_PART_END (TT_DSV41_PF_HOME_PART_ADDR + TT_DSV41_PF_HOME_PART_BYTES)
#define TT_DSV41_PF_HOME_PART_FILE (TT_DSV41_BENCH_PART_FILE + TT_DSV41_NPF_PART_BYTES)

// The home chip's leaf: a run's consecutive rows of one stream on the chip that homes its caches.
// A row is decode's four units (dsv41_unit_keys: the window's and three of its 512 selections), each on one member
// of a quad; a member's unit of every row is the same (TtDsv41PfRunJob unit). A task is a member's part of a row: its
// selections gathered from the stream's main KV and converted (decode's gather and conversion; a window member's
// keys are its row's window's faces, below), the unit, the row's four partials pulled, its two merges (head groups
// 2 unit and 2 unit + 1).
// The gather is apart from the unit, on TRISC0: it runs ahead of the units, a row's from the conversion of the row
// two before it, into the other of two stagings.
//
// The rows are dealt by a queue: a quad takes its next row from the run's dealer (TtDsv41PfDealJob, a
// tile that is no member) when the row before the last one dealt to it is converted, so each quad runs at its own
// rate with two rows in hand at most, and may be kept off the rows from the end of those. The quad's window member
// asks (its count of asks to its line on the dealer); the dealer answers ask n with a deal to the four members' lines
// (dsv41_pf_deal): the next row, whose tasks the members read from DRAM (dsv41_pf_task_dram), a hold (a unit of a
// member's team: the quad leaves the rows for the job's hold), or the end.
#define TT_DSV41_PF_DEAL_HOLD 0xFFFEu
#define TT_DSV41_PF_DEAL_END 0xFFFFu
#define TT_DSV41_PF_MAX_ROWS 0xF000u
// The word of a deal: its ask's number + 1 over what is dealt.
constexpr uint32_t dsv41_pf_deal_word(uint32_t ask, uint32_t dealt) {
    return (ask + 1u) << 16 | dealt;
}
//
// The layer's entries in the chip's L1 (TtDsv41PfRunJob cache), in decode's lay: cache
// chunks of TT_DSV41_PF_CHUNK_ENTRIES entries, each three of the DRAM's chunks as they are (16 entries' exponents,
// then their datums; a fill's read), dealt round robin over the chip's TT_DSV41_PF_CACHE_TILES cache tiles (its 12
// teams' members; a constant, so that an entry's place costs a gather no division), chunk c the tile's c / tiles'th
// from TT_DSV41_PF_CACHE_ADDR. A gather then reads a run of consecutive entries of one DRAM chunk in two reads, a tile
// to a tile, into the staging decode's conversion takes, each read on the NoC the member's table names for the tile
// (TT_DSV41_PF_NOC1; the host's choice, NoC 1 for six or seven eighths of a member's tiles: with every member's gathers
// on NoC 1, 1.0 to 1.2 G reads a second, a launch fell into a slow state of the whole chip about one time in nine).
// The model's four caches take turns in the lay, two at a time: a cache's entry e is at place
// first + e, its first a whole chunk's (TtDsv41PfRunJob cache_first), so the next cache starts where this one ends.
//
// A cache's first TT_DSV41_PF_START_ENTRIES entries (its first chunk on every tile) are dealt an entry a tile
// instead (dsv41_pf_cache_place): entry i of DRAM chunk q in the q + TT_DSV41_PF_START_STRIDE * i'th of those
// chunks, at its own index i of the cache chunk's q / tiles'th DRAM chunk. A short stream then lies on every tile
// (as dealt by chunks its first 1,024 entries lay on 22 tiles, where every row's gathers queued), an
// entry keeps its place mod 64 against its DRAM chunk (a fill reads it straight), and no two of a DRAM chunk's
// entries share a tile, so a gather's run there is one entry.
//
// A cache is filled from DRAM by the members themselves (TtDsv41PfRunJob fills), under the rows of another: each
// member reads the chunks dealt to it, a chunk in one read of TT_DSV41_PF_CHUNK_BYTES on NoC 0 where its three DRAM
// chunks lie together and in two where a stripe ends between them (TtDsv41PfFill, host-laid).
#define TT_DSV41_PF_CACHE_TILES (TT_DSV41_CHIP_EXPERTS * 10u)
#define TT_DSV41_PF_CHUNK_ENTRIES (3u * TT_DSV41_KV_CHUNK_ENTRIES)
#define TT_DSV41_PF_CHUNK_BYTES (TT_DSV41_PF_CHUNK_ENTRIES * TT_DSV41_KV_ENTRY_BYTES)
#define TT_DSV41_PF_ENTRY_DATUM_BYTES (TT_DSV41_KV_ENTRY_BYTES - TT_DSV41_ATTN_CHUNKS)
#define TT_DSV41_PF_START_ENTRIES (TT_DSV41_PF_CACHE_TILES * TT_DSV41_PF_CHUNK_ENTRIES)
#define TT_DSV41_PF_START_STRIDE 7u
// A launch's sources' caches (TtDsv41PfHubEntries, TtDsv41PfRunJob): the schedule's source s's first entry lies s
// strides past the first source's (TtDsv41PfRunJob cache_stride, whole caches' starts: one of a launch under the
// select-all rule), so each source lies on every tile and no source's run writes over another's entries: a source
// before the last holds a stride's entries, the last the lay's rest. TT_DSV41_PF_SOURCE_LAYS sources at most, the
// release's.
#define TT_DSV41_PF_SOURCE_LAYS 4u
constexpr uint32_t dsv41_pf_source_cache(uint32_t first, uint32_t stride, uint32_t source) {
    return first + source * stride;
}
static_assert(TT_DSV41_PF_START_STRIDE * (TT_DSV41_KV_CHUNK_ENTRIES - 1u) < TT_DSV41_PF_CACHE_TILES &&
                  TT_DSV41_PF_CACHE_TILES % TT_DSV41_PF_START_STRIDE != 0u,
              "a DRAM chunk's entries on tiles of their own, every tile reached");
static_assert(TT_DSV41_PF_CHUNK_BYTES % 64u == 0u && TT_DSV41_PF_CHUNK_BYTES <= TT_NOC_MAX_BULK_BYTES &&
                  TT_DSV41_PF_CHUNK_BYTES % TT_DSV41_KV_CHUNK_BYTES == 0u,
              "a fill's read whole DRAM chunks");
//
// The strip: a stream's window a layer as faces in the chip's L1. A face is 16 consecutive positions'
// window entries (decode's, dsv41_kv_entry's BFP8 block) laid as a DRAM chunk of the cache is: the 16 entries'
// exponents, then their datums, so that an entry is two pieces its maker writes from another tile, a face two reads,
// and a staging of faces a BFP8 tensor decode's conversion unpacks; then a flag line an entry (16 B: the launch's
// nonce once the entry is in). Face f (position / 16) lies on cache tile f mod TT_DSV41_PF_CACHE_TILES, in the face
// slot of its layer (TtDsv41PfRunJob face_slot; two layers' faces live at once when rows come in waves), so a run
// spans at most that many faces. A row at position p sees positions (p - 128, p] as decode's window unit does once
// the row itself is appended: the ring's 9 tiles (decode's: slot = position mod TT_DSV41_WINDOW_SLOTS, each holding
// the newest position at or below p that is congruent to it) under dsv41_window_run(p, p + 1, t)'s mask; no append
// tile.
//
// The faces hold the run's own entries, each made on the device by its row's window member (dsv41_kv_entry, from the
// row's kv in its task, as soon as the task is read) and written to its place in its face from that tile: its
// exponents, its datums, then its flag, in that order on one static virtual channel. The entries below the run are the
// stream's ring, which every window member holds in its staging from the job's start and keeps between its rows: for
// a row it reads only the entries it lacks, a run of a face's entries once the run's flags are in (the gate: a flag
// read lands before its entries are asked for, so a flagged entry is read whole), and a slot past the row keeps the
// entry of TT_DSV41_WINDOW_SLOTS positions before, as decode's ring does. The staging of the run's last row's window
// member, that row's entries in, is then the stream's ring after the run.
//
// In DRAM the stream's ring of the layer lies in the staging's lay (dsv41_pf_ring_entry) between prefill's passes, in
// the windows' region, a piece a DRAM channel. Decode lays the window of a stream and layer at one address on the
// stream's channel c, TT_BH_DRAM_CHANNELS streams to an address (a slot); prefill lays that stream's piece k on channel
// (c + k) mod TT_BH_DRAM_CHANNELS at k pieces past the slot's address. A channel's piece k of a slot is then exactly
// one of the slot's streams' (dsv41_pf_ring_pieces_apart), whatever the streams' count: the region holds the same
// streams in the same bytes. Every window member reads the ring at the job's start and the last row's writes it back,
// on NoC 0 through its own endpoints: a chip's 30 window members read 2.35 MB at once, which one channel serves in 37
// us and the eight in 5. Decode's lay (a 9-tile section of the unit's keys on one channel) is made from it at the
// hand-off to decode: that writer reads the eight channels' pieces and re-lays them (the host's reader of a
// launch's state, dsv41_pf_ring_decode_lay; none on the device).
#define TT_DSV41_PF_RING_PIECE_BYTES (TT_DSV41_WINDOW_BYTES / TT_BH_DRAM_CHANNELS)
constexpr uint32_t dsv41_pf_ring_channel(uint32_t channel, uint32_t piece) {
    return (channel + piece) % TT_BH_DRAM_CHANNELS;
}
// Whether every channel holds each piece of a slot for exactly one of the slot's streams.
constexpr bool dsv41_pf_ring_pieces_apart() {
    for (uint32_t k = 0; k < TT_BH_DRAM_CHANNELS; ++k) {
        uint32_t channels = 0;
        for (uint32_t c = 0; c < TT_BH_DRAM_CHANNELS; ++c) {
            channels |= 1u << dsv41_pf_ring_channel(c, k);
        }
        if (channels != (1u << TT_BH_DRAM_CHANNELS) - 1u) {
            return false;
        }
    }
    return true;
}
static_assert(TT_DSV41_WINDOW_BYTES % (TT_BH_DRAM_CHANNELS * 64u) == 0u &&
                  TT_DSV41_PF_RING_PIECE_BYTES <= TT_NOC_MAX_BULK_BYTES && dsv41_pf_ring_pieces_apart(),
              "the ring's pieces whole lines, a read each, and no two streams' on one channel's piece of a slot");
#define TT_DSV41_PF_FACE_ENTRIES TT_MVMUL_TILE_DIM
#define TT_DSV41_PF_FACE_EXPS_BYTES (TT_DSV41_PF_FACE_ENTRIES * TT_DSV41_ATTN_CHUNKS)
#define TT_DSV41_PF_FACE_BYTES (TT_DSV41_PF_FACE_ENTRIES * TT_DSV41_WINDOW_ENTRY_BYTES)
#define TT_DSV41_PF_FACE_SLOT_BYTES (TT_DSV41_PF_FACE_BYTES + TT_DSV41_PF_FACE_ENTRIES * 16u)
// A face slot a run slot.
#define TT_DSV41_PF_FACE_SLOTS TT_DSV41_PF_RUNS
#define TT_DSV41_PF_WINDOW_KEYS (TT_DSV41_WINDOW_TILES * TT_MVMUL_TILE_DIM)
constexpr uint32_t dsv41_pf_face_tile(uint32_t face) {
    return face % TT_DSV41_PF_CACHE_TILES;
}
// The faces a row's lacked entries span at most: a ring's positions from any place in a face.
#define TT_DSV41_PF_LACKED_FACES (TT_DSV41_WINDOW_TILES + 1u)
static_assert(TT_DSV41_PF_FACE_SLOT_BYTES % 64u == 0u && TT_DSV41_PF_FACE_BYTES <= TT_NOC_MAX_BULK_BYTES &&
                  TT_DSV41_WINDOW_SLOTS == TT_DSV41_PF_WINDOW_KEYS &&
                  TT_DSV41_PF_LACKED_FACES * TT_DSV41_PF_FACE_ENTRIES * 16u <= TT_DSV41_GATHER_SCRATCH_BYTES,
              "a face a read; a window's keys decode's ring's; a row's lacked entries' flags in the gather's scratch");
//
// A task's entry, host-landed: what of TtDsv41RowEntry is a row's own: its position (its window's faces and masks
// are that position's), its RoPE rows, and its unit's selections or, for the window member, the row's kv as
// dsv41_kv_entry takes it (a BFP8 block: its chunks' exponents, then their datums), from a line of DRAM on. A row has
// `selected` selections: TT_DSV41_PF_ROW_KEYS, or every entry it sees where those are no more (a stream's first
// rows; the cache's form only), and unit u takes dsv41_unit_keys of them as decode's units do: the last tile's slots
// past them zero and masked, and no unit, so no partial for the row's merges, where it takes none. Its `home` is
// where the row rides a chain (dsv41_pf_home: the chain's block, the row's home place there and its row of that
// place's chip), which is where its o goes (TtDsv41PfRunJob o_out); TT_DSV41_PF_NO_HOME: on no chain, its o stays.
// Its RoPE rows start at a line of the task, a tile's four rows a 256 B after another, so a member whose job reads
// them by position (TtDsv41PfRunJob rope_tiles) lands tile t's line at TT_DSV41_PF_TASK_ROPE_AT + 256 t and copies
// it three times; the task's position and RoPE rows are then the member's, whatever the host landed there.
#define TT_DSV41_PF_ROW_KEYS (TT_DSV41_SELECTED_TILES * TT_MVMUL_TILE_DIM)
#define TT_DSV41_PF_UNIT_KEYS (dsv41_unit_selected_tiles(1u) * TT_MVMUL_TILE_DIM)
#define TT_DSV41_PF_NO_HOME 0xFFFFFFFFu
struct TtDsv41PfHome {
    uint32_t block, place, row;
};
constexpr uint32_t dsv41_pf_home_word(const TtDsv41PfHome &home) {
    return home.block << 16 | home.place << 8 | home.row;
}
constexpr TtDsv41PfHome dsv41_pf_home(uint32_t word) {
    return {word >> 16, word >> 8 & 0xFFu, word & 0xFFu};
}
struct TtDsv41PfTask {
    uint32_t row;
    uint32_t q; // which of the member's landed q (TT_DSV41_PF_QS)
    uint32_t scale_bits;
    uint32_t position;
    uint32_t selected;
    uint32_t home;
    uint32_t pad[10];
    float rope[TT_DSV41_MERGE_ROPE_BYTES / 4u];
    union {
        uint32_t positions[TT_DSV41_PF_UNIT_KEYS];
        uint8_t kv[TT_DSV41_WINDOW_ENTRY_BYTES];
    };
};
#define TT_DSV41_PF_TASK_BYTES 1792u
#define TT_DSV41_PF_TASK_ROPE_AT 64u
#define TT_DSV41_PF_TASK_KEYS_AT (TT_DSV41_PF_TASK_ROPE_AT + TT_DSV41_MERGE_ROPE_BYTES)
static_assert(sizeof(TtDsv41PfTask) == TT_DSV41_PF_TASK_BYTES && TT_DSV41_PF_TASK_BYTES % 64u == 0u &&
                  __builtin_offsetof(TtDsv41PfTask, rope) == TT_DSV41_PF_TASK_ROPE_AT &&
                  __builtin_offsetof(TtDsv41PfTask, positions) == TT_DSV41_PF_TASK_KEYS_AT &&
                  TT_DSV41_MERGE_ROPE_BYTES == TT_DSV41_SHARED_TILES * 4u * 64u &&
                  TT_DSV41_WINDOW_TILES <= TT_DSV41_UNIT_TILES &&
                  dsv41_unit_selected_tiles(1u) <= TT_DSV41_UNIT_TILES &&
                  __builtin_offsetof(TtDsv41PfTask, positions) % 64u == 0u,
              "a task's selections whole lines of DRAM, which the scan's select writes (TtDsv41PfScanJob)");
// The run's tasks in DRAM (the rows' region): row r's four, by unit, on channel r mod 8.
constexpr uint32_t dsv41_pf_task_channel(uint32_t row) {
    return row % TT_BH_DRAM_CHANNELS;
}
constexpr uint32_t dsv41_pf_task_dram(uint32_t row, uint32_t unit) {
    return TT_DSV41_ROWS_DRAM_ADDR + (row / TT_BH_DRAM_CHANNELS * TT_DSV41_ROW_UNITS + unit) * TT_DSV41_PF_TASK_BYTES;
}

// A top piece (the prefill image's own kind; the step's select): the finished tops of `rows` of the run's
// rows `row`, each a row's TT_DSV41_SELECT_TOP positions in its result's order, one after another from the piece's
// start, sent by the scanning chip at `place` of the block to the run's home chip on the block's routes. The home
// chip's lander writes each row's selected units' slices to the row's tasks in the chip's DRAM (whole lines, as the
// leaf's scanner writes them: dsv41_pfs_result_lines) and, once they are acknowledged, the piece's flag line {the
// piece's nonce, piece, row[0] | row[1] << 16, rows | place << 16} to line `piece` of the run's dealer's tile
// (dsv41_pf_deal_top; the lander's job's dealer). A flag a piece, not a count a lander: a place's pieces take both
// lanes and may land through two hubs, a later round's may land before an earlier one's of another place, and a launch
// that waits names the piece it lacks. Kind 22 is the run's entries' piece (TtDsv41PfEntriesHeader, below).
//
// A launch's scan sends a piece with `selection`: its rows are rows of a step,
// their tops in ascending order of position, and the lander writes each to the row's slot of the selections' range
// (dsv41_pf_selection_dram of the step and selecting set it names) in place of the tasks. `piece` is then the
// piece's flag line among the lines of its set's parity (dsv41_pf_top_lines): a set's lines are written again by the
// set two on, and a line counts only under a nonce of its own step's and set's rounds. A top of that later set lands
// only once the dealer has dealt a row of the layer before its own (its index q is made from that row's o there), and
// the dealer deals a launch's runs in order: every run that reads the earlier set is dealt whole by then, and its
// lines are read no more.
#define TT_DSV41_PIECE_PF_TOP 23u
#define TT_DSV41_PF_TOP_ROWS 2u
#define TT_DSV41_PF_TOP_BYTES (TT_DSV41_SELECT_TOP * 4u)
#define TT_DSV41_PF_TOP_PIECES 2048u
// The first flag line of selecting set `set`'s `pieces` top pieces, and the lines `sets` sets of them take.
constexpr uint32_t dsv41_pf_top_lines(uint32_t set, uint32_t pieces) {
    return set % 2u * pieces;
}
constexpr bool dsv41_pf_top_lines_ok(uint32_t sets, uint32_t pieces) {
    return pieces <= TT_DSV41_PF_TOP_PIECES && (sets < 2u ? sets : 2u) * pieces <= TT_DSV41_PF_TOP_PIECES;
}
struct TtDsv41PfTopHeader {
    uint32_t nonce; // Its round's (tt_nonce_add of the launch's).
    uint16_t place;
    uint16_t rows;
    uint16_t row[TT_DSV41_PF_TOP_ROWS];
    uint32_t piece;
    uint32_t selection; // 0: the rows' tasks. Else 1 + the range's slot: step * TT_DSV41_PF_SELECTION_SETS + its set.
    uint32_t reserved[3];
};
static_assert(sizeof(TtDsv41PfTopHeader) == 32u && TT_DSV41_PIECE_ENGRAM_X == 21u &&
                  TT_DSV41_PIECE_PF_TOP == TT_DSV41_PIECE_ENGRAM_X + 2u && TT_DSV41_PF_MAX_ROWS <= 0x10000u &&
                  TT_DSV41_PF_TOP_ROWS * TT_DSV41_PF_TOP_BYTES <= TT_DSV41_PIECE_HEADER_AT &&
                  TT_DSV41_PF_TOP_BYTES % 64u == 0u && TT_DSV41_HUB_LAND_ADDR % 64u == 0u &&
                  TT_DSV41_PIECE_SLOT_BYTES % 64u == 0u,
              "the prefill image's piece kinds past decode's last; a piece's tops whole lines of the land ring, so a "
              "unit's slice leaves L1 at its DRAM line's offset");

// An entries piece (the prefill image's own kind; a source layer in a launch): what
// a chain's scanner's compress job made (decode's job, TtDsv41CompressStep, on the chain's own columns' slabs), sent
// to the run's home chip on the grid's routes as a row's q piece is (the member's TtDsv41PfChainLine), on lane `user`
// mod 2. The chain holds no cache of the stream: the job writes no main KV and no index chunk, and its keys ride here.
// `place` and `user` are the scanner's chip's place in its block and its chip user, `row` the job's first run row,
// `entry` its first new entry and `entries` their count. The payload, in order: with `state` 1 the state of the job's
// last even row, the one at `position` (TT_DSV41_COMPRESS_STATE_BYTES; ratio 2), the entries as the kernel stages
// them (TT_DSV41_COMPRESS_ENTRY_BYTES each), then the job's packed index keys (dsv41_compress_keys_bytes of the
// launch's rows a user, the first `entries` of them the job's). A job's rows are one user's, from an even
// position: no pair crosses two jobs, and the state of a job's first even row stays on its chain. Every
// ratio-2 piece carries its state, and the home chip's lander writes to the stream's ring only those of the run's
// last jobs, one a slot (dsv41_pf_state_lands): the state 2 x TT_DSV41_COMPRESS_STATE_SLOTS rows on takes the same
// slot (dsv41_state_slot), and the pieces land in no order.
//
// A part step's jobs (dsv41_pf_row_none): a job none of whose rows is a row sends no piece; the job the prompt ends
// in sends the kernel's payload whole, its `entries` those its rows that are rows complete (dsv41_pf_job_are over the
// ratio: the first of the payload's, none of a lone row), its state that of the last even one of them
// (dsv41_pf_job_state_row), which a later launch's first pair reads. The keys follow the payload's entries.
#define TT_DSV41_PIECE_PF_ENTRIES 22u
struct TtDsv41PfEntriesHeader {
    uint32_t nonce; // The step's source layer's, as a q piece's.
    uint16_t place;
    uint16_t user;
    uint32_t row;
    uint32_t entry;
    uint16_t entries;
    uint16_t state;
    uint32_t position;
    uint32_t reserved[2];
};
// Whether the lander writes the state of the piece of the job at run row `row` of a run of `rows` rows to the ring:
// no later job of the run takes its slot.
constexpr bool dsv41_pf_state_lands(uint32_t row, uint32_t rows) {
    return row + 2u * TT_DSV41_COMPRESS_STATE_SLOTS >= rows;
}
// Of the job at run row `row` of a run whose first `are` rows are rows, the rows that are rows, and of a job with
// `job_are` of them the row of the job whose state its piece carries.
constexpr uint32_t dsv41_pf_job_are(uint32_t row, uint32_t are) {
    return row >= are ? 0u : are - row < TT_DSV41_MIN_USER_ROWS ? are - row : TT_DSV41_MIN_USER_ROWS;
}
constexpr uint32_t dsv41_pf_job_state_row(uint32_t job_are) {
    return (job_are - 1u) / 2u * 2u;
}
static_assert(dsv41_pf_job_are(64u, 64u) == 0u && dsv41_pf_job_are(60u, 64u) == 4u &&
              dsv41_pf_job_are(60u, 61u) == 1u && dsv41_pf_job_are(0u, 768u) == 4u &&
              dsv41_pf_job_state_row(4u) == 2u && dsv41_pf_job_state_row(3u) == 2u &&
              dsv41_pf_job_state_row(2u) == 0u && dsv41_pf_job_state_row(1u) == 0u);
constexpr uint32_t dsv41_pf_entries_bytes(uint32_t rows, uint32_t entries, uint32_t state) {
    return state * TT_DSV41_COMPRESS_STATE_BYTES + entries * TT_DSV41_COMPRESS_ENTRY_BYTES +
           dsv41_compress_keys_bytes(rows);
}
static_assert(sizeof(TtDsv41PfEntriesHeader) == 32u && TT_DSV41_PIECE_PF_ENTRIES + 1u == TT_DSV41_PIECE_PF_TOP &&
                  dsv41_pf_entries_bytes(TT_DSV41_MIN_USER_ROWS, TT_DSV41_MIN_USER_ROWS / 2u, 1u) <=
                      TT_DSV41_PIECE_HEADER_AT &&
                  dsv41_pf_entries_bytes(TT_DSV41_MIN_USER_ROWS, TT_DSV41_MIN_USER_ROWS, 0u) <=
                      TT_DSV41_PIECE_HEADER_AT &&
                  TT_DSV41_COMPRESS_STATE_BYTES % 64u == 0u && TT_DSV41_COMPRESS_ENTRY_BYTES % 64u == 0u,
              "a job's state, entries and keys in one piece at either ratio, each from a whole line of the land ring");
// The home chip's side of an entries piece. Each of its hubs holds a TtDsv41PfHubEntries, host-laid a launch, under
// its land ring (where a dsv41 hub's pump keeps no rows of its own; tt_dsv41_prefill_layer.cpp asserts the pump's
// local ring ends below it): the launch's nonce and first position, the model's schedule words (TtDsv41MoeJob's), the
// chip's cache tiles' NoC 0 coordinates and, of each of the schedule's first `sources` sources, its lay on the chip
// (TtDsv41PfHubSource): the cache's first entry's place (cache_first: dsv41_pf_source_cache of a run job's), the
// stream's state ring in DRAM (ring_dram, decode's lay), its keys' range in DRAM (keys_dram: a job's packed keys,
// TT_DSV41_PF_KEYS_BYTES a job of the launch's from its first position, TT_DSV41_PF_KEYS_JOBS of them) and the
// stream's first main KV page (page, a page table's word; 0 for a source the launch does not make; an entry's page
// is dsv41_pf_entry_page of it), the ring and the keys on channel ring_channel. `uncached`: 1, the members read the
// sources' entries from their main KV pages (TtDsv41PfRunJob cache 0) and no cache tile takes one. The
// lander that takes the piece (whichever hub its route ends at) takes its layer's pass from its nonce as a q piece's
// run is taken (TtDsv41PfHomeLine) and refuses by TT_EP32_ERROR_PIECE a hub with no home line or table of the launch,
// a pass whose compressors do not run or whose source the table holds no lay of, a job that is none of the run's (its
// row no multiple of TT_DSV41_PF_JOB_ROWS or past the run's that are rows, its position odd), entries and a state that
// are not the job's by its position and the pass's ratio, and an entry past the cache, the source's pages or the
// keys' range. Then from the land
// ring, on NoC 0: each entry's exponents and datums to its place of the cache's lay on its cache tile (dsv41_pf_cached,
// as a fill leaves one) and to its chunk of the main KV (decode's two writes), the state to its slot of the ring where
// no later job of the run takes that slot (TtDsv41PfEntriesHeader) and the job's keys to their place of the source's
// keys' range (what a reader of the stream's state takes; no index chunk is written); on NoC 1 the job's keys to the
// run's dealer's keys' table (dsv41_pf_keys, job row / TT_DSV41_PF_JOB_ROWS; one table for every run, so a later
// source's run writes over an earlier's). Once all are acknowledged, the job's flag line
// (TtDsv41PfJobFlag, the piece's nonce) to the dealer (dsv41_pf_deal_job): one piece, one flag. The arm waits on its
// own writes' acknowledgements alone.
//
// A launch's scanning chip's hubs hold the table with `scan` set, one plus the
// layer of the source whose stream the chip scans, and no source's lay: the chains send that layer's jobs' pieces
// there too (TtDsv41PfChainLine scan), and of each a lander takes the keys alone: to the keys' table on the chip's
// holder's tile (its owner TT_DSV41_PF_SCAN_HOLDER; dsv41_pf_keys of the job's place among the launch's, step_rows
// rows a step, `first` the launch's first run's layer), and once they are acknowledged the job's flag, the launch's
// nonce, to its line there (dsv41_pf_deal_job): the holder's count of the jobs made (TtDsv41PfHoldJob). A piece that
// is no whole-step job's of the chip's source's layer is refused.
#define TT_DSV41_PF_SCAN_HOLDER 0u
// A source's main KV pages on its home chip: the page of the stream's entry `entry`, of the source whose first page
// is `page` (a page table's word). The sources' first pages lie side by side, the main KV pool's first
// TT_DSV41_PF_SOURCE_LAYS, and a source's next page that many pages past its last, TT_DSV41_PF_SOURCE_PAGES a source.
#define TT_DSV41_PF_SOURCE_PAGES 256u
constexpr uint32_t dsv41_pf_entry_page(uint32_t page, uint32_t entry) {
    return page + entry / TT_DSV41_KV_PAGE_ENTRIES * TT_DSV41_PF_SOURCE_LAYS * TT_DSV41_KV_STRIPE_BYTES;
}
struct TtDsv41PfHubSource {
    uint32_t cache_first;
    uint32_t ring_dram;
    uint32_t keys_dram;
    uint32_t page;
};
struct TtDsv41PfHubEntries {
    uint32_t nonce;
    uint32_t position;
    uint32_t index_layers[2];
    uint8_t candidate_layer;
    uint8_t sources;
    uint8_t ring_channel;
    uint8_t uncached;
    uint32_t scan;
    uint32_t step_rows;
    uint32_t first;
    uint32_t tiles[TT_DSV41_PF_CACHE_TILES];
    TtDsv41PfHubSource source[TT_DSV41_PF_SOURCE_LAYS];
};
#define TT_DSV41_PF_HUB_ENTRIES_BYTES ((uint32_t(sizeof(TtDsv41PfHubEntries)) + 63u) & ~63u)
#define TT_DSV41_PF_HUB_ENTRIES_ADDR (TT_DSV41_HUB_LAND_ADDR - TT_DSV41_PF_HUB_ENTRIES_BYTES)
struct TtDsv41PfJobFlag {
    uint32_t layer;
    uint32_t taken; // The lander's wall clock when it took the piece off its ring.
    uint32_t hub;   // Its hub's NoC 0 coordinate.
    uint16_t place; // The piece's: its scanner's chip's place and chip user.
    uint16_t user;
};
static_assert(__builtin_offsetof(TtDsv41PfHubEntries, tiles) == 32u && sizeof(TtDsv41PfHubSource) == 16u &&
                  sizeof(TtDsv41PfJobFlag) == 16u && TT_DSV41_PF_HUB_ENTRIES_ADDR % 64u == 0u &&
                  TT_DSV41_KV_ENTRY_BYTES <= TT_DSV41_COMPRESS_ENTRY_BYTES && TT_DSV41_KV_ENTRY_BYTES % 16u == 0u &&
                  TT_DSV41_ATTN_CHUNKS % 16u == 0u,
              "the hubs' table whole lines under the land ring; an entry's exponents and datums leave the ring at "
              "their DRAM offsets within 16 B");

// The rows' q and kv from their chains. A chain's repackers send each row's q pieces (decode's
// TT_DSV41_PIECE_Q: a place's heads of the row's q, its kv of the place and its q_a's sum of squares there) to the
// run's home chip on the grid's routes, the run's row in the header's first reserved word, by the line the host lays
// at TT_DSV41_PF_LINE_ADDR on every member of the chain's chips (TtDsv41PfChainLine: the run's home chip and the run
// row of the chain's block row 0; dsv41_q_repack under the prefill image, where a chain's rows attend on no member
// of their own chips). A home chip's hubs hold a TtDsv41PfHomeLine there (the run's rows and their slots in DRAM):
// their landers write a piece to its row's slot on the row's tasks' channel, a slot the pieces' exponents and then
// their datums in place order (the tensor decode's dsv41_q_reorder takes) and then the places' kv slots, each write
// from the land ring at its DRAM offset within 16 B, and once they are acknowledged the piece's flag (its layer) to
// its line on the run's dealer (dsv41_pf_deal_q_flag); the lander takes its next piece meanwhile. A hub with no line
// of its launch lands a q piece as decode's does. A home line's `flag_first` is a bench's control: nonzero, the
// lander flags a piece when it takes it and writes it that many cycles later.
//
// A launch of several passes brings the run's rows to the home chip once a layer: the home line's `runs`
// runs of its `rows` rows, run k the rows at the launch's layer `first` + k, its pieces under the nonce
// tt_nonce_add(nonce, first + k). Run k's row r is the launch's row k rows + r (dsv41_pf_launch_row), which the dealer
// deals and a member takes its run from. Its tasks, its slot and its flag lines are its run slot's (dsv41_pf_slot_row):
// run k has slot k mod the launch's slots (the home line's, the deal job's and the run job's `slots`:
// dsv41_pf_group_slots of the launch's group, TT_DSV41_PF_RUNS at most), which the run that many on takes again. A
// slot's row is written again only by a piece made from that row's o of a run between, which follows its deal of
// this run (the order by word); the dealer checks it by name
// (TT_DSV41_PF_DEAL_STAT_AHEAD). The home line is six words: the four before `last_rows` are a lander's reads of L1
// a piece, `last_rows` its read a step and `slots` its read a launch (pf_lander_q). A chain line's `unit_rows` is
// the launch's rows a unit of the expert stage: a member takes no unit's
// line unless they are its image's (TT_DSV41_MOE_SLOTS). Its `step_rows` is a step's rows of its home's stream and its
// `last_rows` the last step's (a part step, below). Its `scan` names the chips that scan the launch's sources'
// streams, a byte a source of the schedule (dsv41_pf_line_scan; TT_EP32_CHIPS: no chip scans it): a chain's job's
// entries piece of a scanned source goes there as well as to the home (pf_entries_out), for its keys, and its index
// pieces of that source's index layers there alone (pf_index_out). Under the 64-row image, whose chains make no
// index piece, the word is one chip, the candidate layer's stream's (TT_EP32_CHIPS: none). The word past the line
// (TT_DSV41_PF_LINE_STEPS_ADDR) holds the steps of the make the line is laid for, whose first step's nonce is the
// line's: a launch's own, or on the park's image (TT_FW_PF_PARK) a standing launch's make's, by which a chain takes a
// step's rows (pf_chain_rows); the 64-row image goes by its loop line's.
//
// The q sends' hold. A chain chip's repack groups gate together and a run's
// pieces pass the home chip's landers in the order they come, the dealer's first rows' behind every other chain's.
// A chain line's `q_pace` (cycles a row; 0: no hold) holds a group's q pieces until its repacker tile's wall clock
// is past the tile's stamp of the layer plus the group's place times the pace (dsv41_pf_q_hold): the stamp is taken
// once a layer, at the tile's first call with its send gate open, and the place is the group's first row's in the
// layer's deal order, its run row while a layer is one step's run; a group whose first row is none (a part step,
// below) holds nothing. The hold is a timed term and waits on no other tile. The pace is the launch's, host-laid
// from ns a row by each chip's own clock, at most TT_DSV41_PF_Q_PACE_MAX_NS: a pace slower than the home chip's
// dealer (0.94 to 0.99 us a row measured) leaves it short of rows.
#define TT_DSV41_PF_LINE_ADDR TT_EP32_ROWS_ADDR
#define TT_DSV41_PF_RUNS 4u
// A walk's slots, and a group's of two cohorts or fewer: a run's slot is taken again two runs on.
#define TT_DSV41_PF_WALK_SLOTS 2u
#define TT_DSV41_PF_Q_PACE_MAX_NS 1250u
struct TtDsv41PfChainLine {
    uint32_t nonce;
    uint32_t home;
    uint32_t first_row;
    uint16_t unit_rows;
    uint16_t step_rows;
    uint32_t last_rows;
    uint32_t q_pace;
    uint32_t scan;
};
#define TT_DSV41_PF_LINE_STEPS_ADDR (TT_DSV41_PF_LINE_ADDR + 28u)
static_assert(TT_DSV41_PF_LINE_STEPS_ADDR == TT_DSV41_PF_LINE_ADDR + sizeof(TtDsv41PfChainLine));
// The park (the 32-row image's, TT_FW_PF_PARK): a launch that stays up and takes
// a make at a time, each the launch's next steps. Its chains wait at the step after a make's last (a free launch's
// hold) while the host lays the next make's: the token table (TtDsv41PfTokenHeader, the make's own) and the chain
// lines. A home chip's members and dealer and a scan's holder and scanners run a make as a launch of their own, under
// the nonce of its first step, and wait for the next by their loop line's `go` (TtDsv41Loop): 0, a launch of one job,
// the tile's program's as ever; TT_DSV41_PF_WAIT_GO from the load on a tile that waits for its first; any other
// value a job's go, written once the job's words and tables lie, each unlike the one before. A waiting tile posts a
// job's end as a launch's (its result, under the job's nonce) before it reads its go again, so the host lays the next
// only behind that. A hub's lander takes a line or table laid under a step's nonce of its launch.
#define TT_DSV41_PF_WAIT_GO 1u
constexpr uint32_t dsv41_pf_q_hold(uint32_t place, uint32_t pace) {
    return place * pace;
}
// The chip of a chain line's `scan` that scans the schedule's source `source`.
constexpr uint32_t dsv41_pf_line_scan(uint32_t scan, uint32_t source) {
    return source < TT_DSV41_PF_SOURCE_LAYS ? scan >> 8u * source & 0xFFu : TT_EP32_CHIPS;
}
static_assert(TT_EP32_CHIPS < 0x100u && TT_DSV41_PF_SOURCE_LAYS == 4u && dsv41_pf_line_scan(0x04200C08u, 0u) == 8u &&
              dsv41_pf_line_scan(0x04200C08u, 2u) == TT_EP32_CHIPS && dsv41_pf_line_scan(0x04200C08u, 3u) == 4u);
static_assert(uint64_t(TT_DSV41_PF_MAX_ROWS) * (2u * TT_DSV41_PF_Q_PACE_MAX_NS) < 1ull << 31,
              "a hold's cycles, at 2 cycles a ns at most, are under half the wall clock's wrap");
struct TtDsv41PfHomeLine {
    uint32_t nonce;
    uint16_t rows;
    uint8_t runs;
    uint8_t first;
    uint32_t q_dram;
    uint32_t flag_first;
    uint32_t last_rows;
    uint32_t slots;
};
// A part step: a launch's last step holds the prompt's last rows, `last_rows` of
// them, 1 to a step's rows (a whole step's where the prompt fills it), and a run row of that step at or past them is
// no row (dsv41_pf_row_none), on its chain and on its home chip by the one rule. The number is host-laid once a
// launch where each reader takes it: the chain line, on every member and owner of the chain's chips (the rows of its
// home's stream's last step); the home line, the deal job and the run job on the home chip. On a chain such a row
// keeps its token and its place in every stage that goes by the block's rows; its owner routes it to no expert, its
// summer waits for no rank of it and sums the shared expert's y alone, its repacker sends no q piece of it and takes
// its o as zero. On the home chip it is never dealt, a piece that names it is refused, and a run's ring is written
// back with the run's last row that is one.
constexpr bool dsv41_pf_last_rows_ok(uint32_t rows, uint32_t last_rows) {
    return last_rows != 0u && last_rows <= rows;
}
constexpr bool dsv41_pf_step_last(uint32_t step, uint32_t steps) {
    return step + 1u == steps;
}
// Whether run row `run_row` of step `step` of a launch of `steps` steps is no row.
constexpr bool dsv41_pf_row_none(uint32_t step, uint32_t steps, uint32_t last_rows, uint32_t run_row) {
    return dsv41_pf_step_last(step, steps) && run_row >= last_rows;
}
// The rows of a run of step `step` that are rows, of a step's `rows`: the run's first.
constexpr uint32_t dsv41_pf_step_rows(uint32_t step, uint32_t steps, uint32_t rows, uint32_t last_rows) {
    return dsv41_pf_step_last(step, steps) ? last_rows : rows;
}
// Of the `count` run rows from `first` of step `step`, those that are rows: the first of them.
constexpr uint32_t dsv41_pf_rows_of(uint32_t step, uint32_t steps, uint32_t last_rows, uint32_t first, uint32_t count) {
    if (!dsv41_pf_step_last(step, steps) || first + count <= last_rows) {
        return count;
    }
    return first < last_rows ? last_rows - first : 0u;
}
// A chain's count of them by its line, a step's `rows`: run rows from the step's rows on are no run's (a line no
// launch lays) and count as rows, whose pieces the home chip's lander refuses by name.
constexpr uint32_t dsv41_pf_chain_rows_of(uint32_t step, uint32_t steps, uint32_t rows, uint32_t last_rows,
                                          uint32_t first, uint32_t count) {
    return first >= rows ? count : dsv41_pf_rows_of(step, steps, last_rows, first, count);
}
static_assert(dsv41_pf_chain_rows_of(0u, 1u, 768u, 64u, 48u, 32u) == 16u &&
              dsv41_pf_chain_rows_of(0u, 1u, 768u, 64u, 752u, 16u) == 0u &&
              dsv41_pf_chain_rows_of(0u, 1u, 768u, 64u, 1024u + 48u, 16u) == 16u);
static_assert(dsv41_pf_last_rows_ok(768u, 768u) && dsv41_pf_last_rows_ok(768u, 1u) &&
              !dsv41_pf_last_rows_ok(768u, 0u) && !dsv41_pf_last_rows_ok(768u, 769u) &&
              !dsv41_pf_row_none(0u, 1u, 768u, 767u) && dsv41_pf_row_none(0u, 1u, 64u, 64u) &&
              !dsv41_pf_row_none(0u, 1u, 64u, 63u) && !dsv41_pf_row_none(0u, 2u, 64u, 700u) &&
              dsv41_pf_row_none(1u, 2u, 64u, 700u) && dsv41_pf_step_rows(0u, 2u, 768u, 64u) == 768u &&
              dsv41_pf_step_rows(1u, 2u, 768u, 64u) == 64u && dsv41_pf_rows_of(0u, 1u, 300u, 256u, 256u) == 44u &&
              dsv41_pf_rows_of(0u, 1u, 300u, 0u, 256u) == 256u && dsv41_pf_rows_of(0u, 1u, 300u, 512u, 256u) == 0u &&
              dsv41_pf_rows_of(0u, 2u, 300u, 512u, 256u) == 256u && dsv41_pf_rows_of(0u, 1u, 768u, 752u, 16u) == 16u);
constexpr uint32_t dsv41_pf_launch_row(uint32_t rows, uint32_t run, uint32_t row) {
    return run * rows + row;
}
// The run of launch row `row` of runs of `rows` rows, counted: the host's and the asserts' (the device carries its
// place, TtDsv41PfRunAt below).
constexpr uint32_t dsv41_pf_row_run(uint32_t rows, uint32_t row) {
    uint32_t run = 0;
    for (; row >= rows; row -= rows) {
        ++run;
    }
    return run;
}
// A launch's slots: a power of two, so that a run's slot is a mask of its number.
constexpr bool dsv41_pf_slots_ok(uint32_t slots) {
    return slots >= TT_DSV41_PF_WALK_SLOTS && slots <= TT_DSV41_PF_RUNS && (slots & (slots - 1u)) == 0u;
}
// Run `run`'s slot of a launch's `slots`, and the row of its slot that launch row `row` takes.
constexpr uint32_t dsv41_pf_run_slot(uint32_t slots, uint32_t run) {
    return run & (slots - 1u);
}
constexpr uint32_t dsv41_pf_slot_row(uint32_t slots, uint32_t rows, uint32_t row) {
    const uint32_t run = dsv41_pf_row_run(rows, row);
    return row - (run - dsv41_pf_run_slot(slots, run)) * rows;
}
static_assert(dsv41_pf_slots_ok(2u) && dsv41_pf_slots_ok(4u) && !dsv41_pf_slots_ok(1u) && !dsv41_pf_slots_ok(3u) &&
              !dsv41_pf_slots_ok(8u) && dsv41_pf_slot_row(2u, 768u, 767u) == 767u &&
              dsv41_pf_slot_row(2u, 768u, 768u * 3u + 5u) == 768u + 5u &&
              dsv41_pf_slot_row(2u, 768u, 768u * 2u) == 0u &&
              dsv41_pf_slot_row(4u, 768u, 768u * 3u + 5u) == 768u * 3u + 5u &&
              dsv41_pf_slot_row(4u, 768u, 768u * 6u + 5u) == 768u * 2u + 5u);
// A walk on the home chip: the launch's steps are each H tile's own loop line's
// (TtDsv41Loop `steps`, at least 1; its `done` the steps the tile has ended), a job's and the home line's `runs` the
// runs of one step, and run g of the launch is step g / runs' run g mod runs: its slot g's, its layer, ring and
// tables' row its run of the step's, its rows' positions the step's (the job's position + step x rows + row) and
// what it adds to a launch's layer nonce (a gate's, o's) the step's nonces and its run of the step. Counted, as
// dsv41_pf_row_run.
struct TtDsv41PfStepRun {
    uint32_t step, run;
};
constexpr TtDsv41PfStepRun dsv41_pf_step_run(uint32_t step_runs, uint32_t run) {
    uint32_t step = 0;
    for (; run >= step_runs; run -= step_runs) {
        ++step;
    }
    return {step, run};
}
constexpr uint32_t dsv41_pf_run_count(uint32_t step_runs, uint32_t run) {
    const TtDsv41PfStepRun at = dsv41_pf_step_run(step_runs, run);
    return at.step * TT_DSV41_STEP_NONCES + at.run;
}
// A launch's steps at most: each takes TT_DSV41_STEP_NONCES of a nonce's counts (TT_NONCE_COUNT_MASK), and a step past
// them would run under an earlier one's nonce. A job of no step or of more is error JOB.
#define TT_DSV41_PF_MAX_STEPS ((TT_NONCE_COUNT_MASK + 1u) / TT_DSV41_STEP_NONCES)
constexpr bool dsv41_pf_steps_ok(uint32_t steps) {
    return steps != 0u && steps <= TT_DSV41_PF_MAX_STEPS;
}
static_assert(TT_DSV41_PF_MAX_STEPS == 8192u && dsv41_pf_steps_ok(1366u) && !dsv41_pf_steps_ok(0u));
// The step of the launch `launch` that runs under the nonce `step`, of its `steps` steps (dsv41_steps: step s under
// the launch's nonce and s x TT_DSV41_STEP_NONCES counts on); `steps` for a nonce that is none of theirs. A chain
// tile's job holds its step's nonce, and what the host lays once a launch (the casters' table and lines, the chain
// line, the token table's header) the launch's: a tile takes one for its own by this, the steps its loop line's
// (dsv41_pf_launch_runs; a launch with no loop is one step).
constexpr uint32_t dsv41_pf_step_index(uint32_t launch, uint32_t step, uint32_t steps) {
    const uint32_t counts = (step - launch) & TT_NONCE_COUNT_MASK, index = counts / TT_DSV41_STEP_NONCES;
    const bool of = tt_nonce_add(launch, counts) == step && counts % TT_DSV41_STEP_NONCES == 0u && index < steps;
    return of ? index : steps;
}
constexpr uint32_t dsv41_pf_launch_steps(uint32_t step_ends, uint32_t loop_steps) {
    return step_ends & TT_DSV41_STEP_LOOP ? loop_steps : 1u;
}
constexpr bool dsv41_pf_launch_runs(uint32_t launch, uint32_t step, uint32_t step_ends, uint32_t loop_steps) {
    const uint32_t steps = dsv41_pf_launch_steps(step_ends, loop_steps);
    return dsv41_pf_step_index(launch, step, steps) < steps;
}
// Whether a launch's ends are a start's alone, or a loop of such steps' (the prefill image's dsv41_loop_alone takes
// a loop of no other steps).
constexpr bool dsv41_pf_starts_alone(uint32_t step_ends) {
    return (step_ends & ~TT_DSV41_STEP_LOOP) == TT_DSV41_STEP_START;
}
// The same, or such a start with Engram's lookups: what the summers' records and the mixer run.
constexpr bool dsv41_pf_starts(uint32_t step_ends) {
    return dsv41_pf_starts_alone(step_ends & ~TT_DSV41_STEP_ENGRAM);
}
static_assert(dsv41_pf_starts_alone(TT_DSV41_STEP_START) &&
              dsv41_pf_starts_alone(TT_DSV41_STEP_START | TT_DSV41_STEP_LOOP) &&
              !dsv41_pf_starts_alone(TT_DSV41_STEP_LOOP) &&
              !dsv41_pf_starts_alone(TT_DSV41_STEP_START | TT_DSV41_STEP_ENGRAM) && !dsv41_pf_starts_alone(0u));
static_assert(dsv41_pf_starts(TT_DSV41_STEP_START) && dsv41_pf_starts(TT_DSV41_STEP_START | TT_DSV41_STEP_ENGRAM) &&
              !dsv41_pf_starts(TT_DSV41_STEP_ENGRAM) && !dsv41_pf_starts(TT_DSV41_STEP_START | TT_DSV41_STEP_END));
static_assert(dsv41_pf_step_index(0x0C000010u, 0x0C000010u, 1u) == 0u &&
              dsv41_pf_step_index(0x0C000010u, 0x0C004010u, 3u) == 2u &&
              dsv41_pf_step_index(0x0C000010u, 0x0C004010u, 2u) == 2u &&
              dsv41_pf_step_index(0x0C000010u, 0x0C002011u, 3u) == 3u &&
              dsv41_pf_step_index(0x0C000010u, 0x10002010u, 3u) == 3u &&
              dsv41_pf_step_index(0x0FFFE010u, 0x0C000010u, 2u) == 1u &&
              dsv41_pf_launch_runs(0x0C000010u, 0x0C002010u, TT_DSV41_STEP_START | TT_DSV41_STEP_LOOP, 2u) &&
              !dsv41_pf_launch_runs(0x0C000010u, 0x0C002010u, TT_DSV41_STEP_START, 2u) &&
              dsv41_pf_launch_runs(0x0C000010u, 0x0C000010u, TT_DSV41_STEP_START, 0u));
// A launch's rows are numbered over its steps and runs (dsv41_pf_launch_row) in 16 bits: a deal's word, a member's
// cue and last-row stat, and the dealer's hold marks hold one, so steps x runs x rows stays at or under
// TT_DSV41_PF_MAX_ROWS (80 runs of 768 rows) and a job past it fails TT_EP32_ERROR_JOB. A walk past that numbers a
// row within its step and names the step by its nonce (to do: a prompt of 95K is 2M launch rows).
// A part step, a prompt's last of fewer rows, is a word `last_rows` of the deal job and the run job
// (dsv41_pf_step_rows): the dealer deals the last step's runs' first last_rows rows and goes on, row numbers and slots
// as they are.
static_assert(dsv41_pf_step_run(2u, 5u).step == 2u && dsv41_pf_step_run(2u, 5u).run == 1u &&
              dsv41_pf_run_count(2u, 5u) == 2u * TT_DSV41_STEP_NONCES + 1u && dsv41_pf_run_count(3u, 2u) == 2u);
// A reader's place in the launch's rows, carried on the device where the helpers above count (a walk's runs are
// thousands, a count a row is a row's time): the run of the row it last took, that run's step and run of the step,
// and the run's first launch row. The home chip's four readers each take rows in rising order: the dealer's gate and
// its deals every row in turn, a member's TRISC0 its quad's deals and its BRISC those in TRISC0's order. So a place
// moves a run at a time (dsv41_pf_run_next), and a row below its run or two runs on is none its order gives
// (dsv41_pf_run_reaches): the reader fails TT_EP32_ERROR_JOB and leaves the row and the place (TtDsv41PfOrder). A
// member's bound rests on every quad taking a row of every run, which a run of TT_DSV41_PF_ORDER_QUAD_ROWS rows a
// quad gives (dsv41_pf_order_holds; laid today: 768, 384 or 256 rows on 30 quads). A part step's runs hold fewer,
// and a quad takes no row of some: a member's place steps over those runs, still a function of the launch row alone
// (dsv41_pf_part_place). A walk past TT_DSV41_PF_MAX_ROWS names a row within its step instead
// (to do).
struct TtDsv41PfRunAt {
    uint32_t run, step, of_step, first;
};
constexpr TtDsv41PfRunAt dsv41_pf_run_next(const TtDsv41PfRunAt &at, uint32_t step_runs, uint32_t rows) {
    const bool ends = at.of_step + 1u == step_runs;
    return {at.run + 1u, at.step + (ends ? 1u : 0u), ends ? 0u : at.of_step + 1u, at.first + rows};
}
// The place `runs` runs on from `at`.
constexpr TtDsv41PfRunAt dsv41_pf_run_on(TtDsv41PfRunAt at, uint32_t runs, uint32_t step_runs, uint32_t rows) {
    for (uint32_t k = 0; k < runs; ++k) {
        at = dsv41_pf_run_next(at, step_runs, rows);
    }
    return at;
}
constexpr bool dsv41_pf_run_reaches(const TtDsv41PfRunAt &at, uint32_t rows, uint32_t row) {
    return row >= at.first && row - at.first < 2u * rows;
}
// The place of launch row `row`, one the place `at` reaches.
constexpr TtDsv41PfRunAt dsv41_pf_run_of(const TtDsv41PfRunAt &at, uint32_t step_runs, uint32_t rows, uint32_t row) {
    return row - at.first < rows ? at : dsv41_pf_run_next(at, step_runs, rows);
}
// Of a row at the place `at`: the row of its slot, what its run adds to a launch's layer nonce and its position in a
// stream whose launch begins at `position` (dsv41_pf_slot_row, dsv41_pf_run_count and the step's rows on, carried).
constexpr uint32_t dsv41_pf_at_slot_row(const TtDsv41PfRunAt &at, uint32_t slots, uint32_t rows, uint32_t row) {
    return row - at.first + dsv41_pf_run_slot(slots, at.run) * rows;
}
constexpr uint32_t dsv41_pf_at_count(const TtDsv41PfRunAt &at) {
    return at.step * TT_DSV41_STEP_NONCES + at.of_step;
}
constexpr uint32_t dsv41_pf_at_position(const TtDsv41PfRunAt &at, uint32_t position, uint32_t rows, uint32_t row) {
    return position + at.step * rows + row - at.first;
}
// A group (the wide pass): one step of a launch takes `group` consecutive steps of a walk's rows layer by layer, its
// cohort c the walk's step c. The step's pass p is layer p / group of cohort p % group, and a home chip's run of the
// step goes by the same rule: its ring, tables' row and face layer are its layer's, its rows' positions its cohort's,
// its nonce the pass's as in any step. A cohort's next layer is the run its launch's slots on, which takes its slot
// again (dsv41_pf_group_slots: a slot a cohort), so a group holds TT_DSV41_PF_RUNS cohorts at most; a group of one is
// a step as it was. A group past the expert stage's cohorts is two halves and always dealt by pair
// (dsv41_pf_group_pairs).
#define TT_DSV41_PF_GROUP_MAX 4u
// A bit of a launch's group's word (TT_DSV41_ROUTER_GROUP_ADDR) beside a group of more than one cohort: the units
// under W + N. A chain's team then takes its lines of pass p + 1 once its chip's q_b jobs of pass p are done, while the
// run's home chip holds pass p's rows, and a member's back jobs of pass p (its wo_a and wo_b parts, the shared
// expert's), its phase B and its reductions follow its units (the order rule, dsv41_fw.cpp). No repacker lies on a
// unit team there: its window holds its group's o from its q pieces to its sections.
#define TT_DSV41_PF_GROUP_UNDER 0x100u
// Another bit of that word: a deal a pair. A deal then takes the rows of two passes side by side in the step, 2 j and
// 2 j + 1 (a group of two's two cohorts of a layer, a group of four's half's), a held expert's units filled across
// them: the chain's dealers make it at the pair's first pass, once both passes' routes are in, and the pair's second
// pass has no unit of its own. Serial at a group of two, where the second cohort's routes are in before the first's
// units; not under W + N there, where they are not.
#define TT_DSV41_PF_GROUP_PAIRS 0x200u
// A deal of 1 << `shift` passes: the pass its units run in, the deal's first, its last, whose nonce its owners'
// markers carry, and whether a pass is past its deal's first.
constexpr uint32_t dsv41_pf_deal_first(uint32_t shift, uint32_t pass) {
    return pass >> shift << shift;
}
constexpr uint32_t dsv41_pf_deal_last(uint32_t shift, uint32_t pass) {
    return dsv41_pf_deal_first(shift, pass) + (1u << shift) - 1u;
}
constexpr bool dsv41_pf_deal_later(uint32_t shift, uint32_t pass) {
    return pass != dsv41_pf_deal_first(shift, pass);
}
static_assert(dsv41_pf_deal_first(1u, 7u) == 6u && dsv41_pf_deal_last(1u, 6u) == 7u && dsv41_pf_deal_later(1u, 7u) &&
                  !dsv41_pf_deal_later(1u, 6u) && dsv41_pf_deal_first(0u, 7u) == 7u &&
                  dsv41_pf_deal_last(0u, 7u) == 7u && !dsv41_pf_deal_later(0u, 7u),
              "a pair's passes are 2 j and 2 j + 1; a deal a pass is its own first and last");
// A column piece's count word under the prefill image (TtDsv41ColumnHeader count): its rows, and from bit 8 a bit a
// row whose rank is of the pass after the header's nonce's, a pair's second (dsv41_forward).
constexpr uint32_t dsv41_pf_column_rows(uint32_t count) {
    return count & 0xFFu;
}
constexpr bool dsv41_pf_column_later(uint32_t count, uint32_t i) {
    return count >> (8u + i) & 1u;
}
// Whether a check launch of `passes` passes, 1 << `group_shift` of them a layer, has a debug slot for each index
// layer's units' positions (TT_DSV41_UNIT_POSITIONS_DEBUG) under the schedule `lo`, `hi`. The schedule's words go by
// layer, so the count is through the last pass's layer: by pass a group of four's first index layer, past its cohorts'
// layers, counted once a pass after it.
constexpr bool dsv41_pf_positions_slots_fit(uint32_t lo, uint32_t hi, uint32_t passes, uint32_t group_shift) {
    return passes <= TT_DSV41_SCHEDULE_LAYERS &&
           dsv41_index_layers_to(lo, hi, (passes - 1u) >> group_shift) <= TT_DSV41_UNIT_POSITIONS_SLOTS;
}
static_assert(dsv41_pf_positions_slots_fit(~0u << 4, ~0u, 16u, 2u) &&
                  dsv41_pf_positions_slots_fit(~0u << 8, ~0u, 16u, 1u) &&
                  dsv41_pf_positions_slots_fit(~0u << 8, ~0u, 16u, 0u) &&
                  !dsv41_pf_positions_slots_fit(~0u << 4, ~0u, 16u, 0u) &&
                  !dsv41_pf_positions_slots_fit(~0u << 4, ~0u, 32u, 1u) &&
                  !dsv41_pf_positions_slots_fit(0u, 0u, TT_DSV41_SCHEDULE_LAYERS + 4u, 2u),
              "a group's index layers are counted by layer, a launch of one cohort's by pass as decode's");
// A group is a power of two, so that a pass's layer and cohort are a shift and a mask of it (dsv41_pf_group_shift).
constexpr bool dsv41_pf_group_ok(uint32_t group) {
    return group != 0u && group <= TT_DSV41_PF_GROUP_MAX && (group & (group - 1u)) == 0u;
}
constexpr uint32_t dsv41_pf_group_shift(uint32_t group) {
    return uint32_t(__builtin_ctz(group));
}
// The slots of a launch whose step is a group of `group` cohorts: a slot a cohort, and a walk's of a group of one.
constexpr uint32_t dsv41_pf_group_slots(uint32_t group) {
    return group > TT_DSV41_PF_WALK_SLOTS ? group : TT_DSV41_PF_WALK_SLOTS;
}
constexpr uint32_t dsv41_pf_group_layer(uint32_t group, uint32_t pass) {
    return pass / group;
}
constexpr uint32_t dsv41_pf_group_cohort(uint32_t group, uint32_t pass) {
    return pass % group;
}
constexpr uint32_t dsv41_pf_group_pass(uint32_t group, uint32_t layer, uint32_t cohort) {
    return layer * group + cohort;
}
// dsv41_pf_at_position in a group: a step's rows are its cohorts' in turn.
constexpr uint32_t dsv41_pf_at_group_position(const TtDsv41PfRunAt &at, uint32_t group, uint32_t position,
                                              uint32_t rows, uint32_t row) {
    return position + (at.step * group + dsv41_pf_group_cohort(group, at.of_step)) * rows + row - at.first;
}
static_assert(TT_DSV41_PF_GROUP_MAX <= TT_DSV41_PF_RUNS && dsv41_pf_group_ok(1u) && dsv41_pf_group_ok(2u) &&
                  dsv41_pf_group_ok(4u) && !dsv41_pf_group_ok(0u) && !dsv41_pf_group_ok(3u) && !dsv41_pf_group_ok(8u) &&
                  dsv41_pf_group_shift(1u) == 0u && dsv41_pf_group_shift(2u) == 1u && dsv41_pf_group_shift(4u) == 2u &&
                  dsv41_pf_group_layer(4u, 13u) == 13u >> dsv41_pf_group_shift(4u) &&
                  dsv41_pf_group_layer(2u, 5u) == 2u && dsv41_pf_group_cohort(2u, 5u) == 1u &&
                  dsv41_pf_group_pass(2u, 2u, 1u) == 5u && dsv41_pf_group_layer(1u, 5u) == 5u &&
                  dsv41_pf_group_cohort(1u, 5u) == 0u && dsv41_pf_group_slots(1u) == 2u &&
                  dsv41_pf_group_slots(2u) == 2u && dsv41_pf_group_slots(4u) == 4u &&
                  dsv41_pf_run_slot(dsv41_pf_group_slots(2u), dsv41_pf_group_pass(2u, 3u, 1u)) ==
                      dsv41_pf_run_slot(dsv41_pf_group_slots(2u), dsv41_pf_group_pass(2u, 4u, 1u)) &&
                  dsv41_pf_run_slot(dsv41_pf_group_slots(4u), dsv41_pf_group_pass(4u, 3u, 3u)) == 3u &&
                  dsv41_pf_at_group_position({5u, 0u, 5u, 3840u}, 2u, 95000u, 768u, 3850u) == 95000u + 768u + 10u &&
                  dsv41_pf_at_group_position({5u, 2u, 1u, 3840u}, 1u, 95000u, 768u, 3850u) ==
                      dsv41_pf_at_position({5u, 2u, 1u, 3840u}, 95000u, 768u, 3850u),
              "a group's pass is a layer's cohort, a cohort keeps one run slot, and a group of one is a step");
// A chip's unit teams where its units run under W + N (--under): six, the most the plan's rule lays a half's 8
// repackers beside (dsv41_attend_roles, a repacker of its group's half and on no unit team). Half 0's teams are cast
// teams, whose members but 0 and 5 hold a wo_a part (dsv41_part_member): four of them without units, its last two with.
// Half 1's teams 8 and 9 hold no wo_a part: their members 0, 5 and 9 are free and so is the one whose jobs are q_b
// jobs alone, once the q_b jobs' round gives its place to a unit team's last member (dsv41_pf_under_moves); its other
// four teams run units. Every team's windows take a part's x or words, which the chip's wo_a casters hold until its
// units are done (pf_wo_a_free).
constexpr uint32_t dsv41_pf_under_teams = 0xCF0u;
static_assert(TT_DSV41_CHIP_EXPERTS == 12u && TT_DSV41_BLOCK_CHIPS == 8u && (dsv41_pf_under_teams & 0x3Fu) == 0x30u &&
              dsv41_pf_under_teams >> 6 == 0x33u);
// The firmware's side of it: a member of another team is dealt no unit there and reads no strip (pf_no_strips).
#define TT_DSV41_PF_ORDER_QUAD_ROWS 8u
constexpr bool dsv41_pf_order_holds(uint32_t rows, uint32_t quads) {
    return rows >= TT_DSV41_PF_ORDER_QUAD_ROWS * quads;
}
// A member's place stepped toward its launch row `row` in a launch whose last step is part (`last_rows` under a
// step's `rows`): a quad takes no row of some of that step's runs, so its place steps over such a run, a run at a
// time, while the row is two runs on or more, the run stepped over is the last step's and the row is one of the
// launch's `steps` steps of `step_runs` runs. The order's reach holds from the place it returns
// (dsv41_pf_run_reaches): a row behind the place, past the launch's rows or past a whole step's run stops its reader
// as before, and a job laid a whole step never steps.
constexpr TtDsv41PfRunAt dsv41_pf_part_place(TtDsv41PfRunAt at, uint32_t steps, uint32_t step_runs, uint32_t rows,
                                             uint32_t last_rows, uint32_t row) {
    const uint32_t end = dsv41_pf_launch_row(rows, steps * step_runs, 0u);
    while (last_rows != rows && row < end && row >= at.first && row - at.first >= 2u * rows) {
        const TtDsv41PfRunAt next = dsv41_pf_run_next(at, step_runs, rows);
        if (!dsv41_pf_step_last(next.step, steps)) {
            break;
        }
        at = next;
    }
    return at;
}
// A reader's stop on a row out of its order: the row plus one (0: none), the reader and its place then. On the
// dealer's tile past its stats, on a member's past its flag's line.
enum TtDsv41PfReader : uint32_t {
    TT_DSV41_PF_READER_GATE,   // The dealer's walk of the rows' flag lines.
    TT_DSV41_PF_READER_DEAL,   // The dealer's deals.
    TT_DSV41_PF_READER_GATHER, // A member's TRISC0.
    TT_DSV41_PF_READER_ROWS,   // A member's BRISC.
    TT_DSV41_PF_READER_CUE,    // A window member's BRISC's cues: the row is its run's first.
    TT_DSV41_PF_READER_MADE,   // The dealer's walk of the jobs' flag lines.
    TT_DSV41_PF_READER_TOPS,   // The dealer's walk of the top pieces' flag lines.
};
struct TtDsv41PfOrder {
    uint32_t row;
    uint32_t reader;
    TtDsv41PfRunAt at;
};
static_assert(sizeof(TtDsv41PfOrder) == 24u && dsv41_pf_slots_ok(TT_DSV41_PF_RUNS) &&
              dsv41_pf_run_on({1u, 0u, 1u, 768u}, 2u, 2u, 768u).run == 3u &&
              dsv41_pf_run_on({1u, 0u, 1u, 768u}, 2u, 2u, 768u).step == 1u &&
              dsv41_pf_run_on({1u, 0u, 1u, 768u}, 2u, 2u, 768u).first == 2304u &&
              dsv41_pf_run_next({1u, 0u, 1u, 768u}, 2u, 768u).step == 1u &&
              dsv41_pf_run_next({1u, 0u, 1u, 768u}, 2u, 768u).of_step == 0u &&
              dsv41_pf_run_next({1u, 0u, 1u, 768u}, 2u, 768u).first == 1536u &&
              dsv41_pf_run_reaches({1u, 0u, 1u, 768u}, 768u, 2303u) &&
              !dsv41_pf_run_reaches({1u, 0u, 1u, 768u}, 768u, 2304u) &&
              !dsv41_pf_run_reaches({1u, 0u, 1u, 768u}, 768u, 767u) &&
              dsv41_pf_at_slot_row({3u, 1u, 1u, 2304u}, 2u, 768u, 2309u) == dsv41_pf_slot_row(2u, 768u, 2309u) &&
              dsv41_pf_at_slot_row({6u, 0u, 6u, 4608u}, 4u, 768u, 4613u) == dsv41_pf_slot_row(4u, 768u, 4613u) &&
              dsv41_pf_at_count({5u, 2u, 1u, 3840u}) == dsv41_pf_run_count(2u, 5u) && dsv41_pf_order_holds(768u, 30u) &&
              dsv41_pf_order_holds(256u, 30u) && !dsv41_pf_order_holds(239u, 30u) &&
              dsv41_pf_part_place({0u, 0u, 0u, 0u}, 1u, 8u, 768u, 64u, 5u * 768u + 3u).run == 4u &&
              dsv41_pf_part_place({0u, 0u, 0u, 0u}, 1u, 8u, 768u, 768u, 5u * 768u + 3u).run == 0u &&
              dsv41_pf_part_place({1u, 0u, 1u, 768u}, 2u, 2u, 768u, 64u, 3u * 768u).run == 2u &&
              dsv41_pf_part_place({0u, 0u, 0u, 0u}, 2u, 2u, 768u, 64u, 2u * 768u).run == 0u &&
              dsv41_pf_part_place({3u, 0u, 3u, 2304u}, 1u, 8u, 768u, 64u, 768u).run == 3u &&
              dsv41_pf_part_place({0u, 0u, 0u, 0u}, 1u, 8u, 768u, 64u, 8u * 768u).run == 0u);
#define TT_DSV41_PF_Q_ROWS 1024u
#define TT_DSV41_PF_Q_KV_BYTES (TT_DSV41_BLOCK_CHIPS * TT_DSV41_KV_SLOT_BYTES)
#define TT_DSV41_PF_Q_SLOT_BYTES (TT_DSV41_ATTN_Q_BYTES + TT_DSV41_PF_Q_KV_BYTES)
constexpr uint32_t dsv41_pf_q_slot_dram(uint32_t first, uint32_t row) {
    return first + row / TT_BH_DRAM_CHANNELS * TT_DSV41_PF_Q_SLOT_BYTES;
}
// Where the slots of a launch's `rows` slot rows from `first` end on a channel: what else a launch lays in the rows'
// region of its home chip lies past it.
constexpr uint64_t dsv41_pf_q_slots_end(uint32_t first, uint32_t rows) {
    return uint64_t(dsv41_pf_q_slot_dram(first, rows - 1u)) + TT_DSV41_PF_Q_SLOT_BYTES;
}
// Where place p's piece lies in a row's slot: its exponents, its datums and its kv slot.
constexpr uint32_t dsv41_pf_q_slot_exps(uint32_t p) {
    return p * TT_DSV41_Q_PIECE_EXPS;
}
constexpr uint32_t dsv41_pf_q_slot_datums(uint32_t p) {
    return (TT_DSV41_BLOCK_CHIPS + p * TT_MVMUL_TILE_DIM) * TT_DSV41_Q_PIECE_EXPS;
}
constexpr uint32_t dsv41_pf_q_slot_kv(uint32_t p) {
    return TT_DSV41_ATTN_Q_BYTES + p * TT_DSV41_KV_SLOT_BYTES;
}
// A piece's flag line on the dealer: its layer, the lander's wall clock when it took the piece off its ring and its
// hub's NoC 0 coordinate, then the dealer's own wall clock: in place 0's line when it dealt the row, in place 1's
// when it saw the row and every row before it whole.
struct TtDsv41PfQFlag {
    uint32_t layer;
    uint32_t taken;
    uint32_t hub;
    uint32_t dealer;
};
#define TT_DSV41_PF_Q_FLAG_DEALT 0u
#define TT_DSV41_PF_Q_FLAG_WHOLE 1u
static_assert(sizeof(TtDsv41PfQFlag) == 16u && sizeof(TtDsv41PfChainLine) == 28u && sizeof(TtDsv41PfHomeLine) == 24u);
static_assert(TT_DSV41_PF_Q_SLOT_BYTES % 64u == 0u && TT_DSV41_PF_Q_KV_BYTES % 64u == 0u &&
                  TT_DSV41_Q_PIECE_EXPS % 16u == 0u && TT_DSV41_Q_PIECE_BYTES % 16u == 0u &&
                  TT_DSV41_KV_SLOT_BYTES % 16u == 0u && TT_DSV41_PF_LINE_ADDR % 16u == 0u &&
                  TT_DSV41_PF_LINE_ADDR + sizeof(TtDsv41PfHomeLine) <= TT_EP32_JOB_ADDR &&
                  TT_DSV41_PF_RUNS * TT_DSV41_PF_Q_ROWS <= TT_DSV41_PF_MAX_ROWS,
              "a row's slot whole lines of DRAM, its q and its kv a read each; a piece's parts leave the land ring at "
              "their DRAM offsets within 16 B");

// A read of a member's fill: `bytes` at `addr` of the DRAM endpoint `coord` to its L1 at `dst`.
struct TtDsv41PfFill {
    uint32_t coord, addr, bytes, dst;
};

// A strip of the stream a member keeps going beside its tasks (TtDsv41PfRunJob): its DRAM endpoint, address and
// bytes, and when it is due in its unit, in cycles from the unit's start.
struct TtDsv41PfStrip {
    uint32_t coord, addr, bytes, due;
};
#define TT_DSV41_PF_MAX_STRIPS 64u

// A member's L1. Below the EP32 program: its tasks (the last TT_DSV41_PF_TASK_SLOTS it read, row t of its own in
// slot t mod them), its q, the stream's page table, its merges' sinks ([merge][head] [16] FP32, the run's layer's), the
// units' face of ones, its row's members' done lines (unit u's count of its rows done, 16 B each, written by that
// member) and its own as it sends it, its deal lines (ask n's in line n mod TT_DSV41_PF_DEAL_LINES, 16 B each, written
// by the dealer), its ask as it sends it and the flag line a window member sends its entries' flags from (its run's
// nonce, dsv41_pf_run_nonce), the kernels' job and cycles, the merges' weights and outputs, the gather's scratch (a
// window member's lacked entries' flags land there), the stream's strips and the fill's reads, the faces' tiles (the
// chip's cache tiles' coordinates, each with TT_DSV41_PF_NOC1 where this member reads that tile's faces on NoC 1: the
// NoC of the shorter way back, the host's choice), the unit's P, and its tiles' masked runs of its last two rows (a
// word a tile: lo | hi << 8; a window member's TRISC0 writes its row's, another's BRISC its last tile's slots past its
// selections) and the masks of the row in work. From TT_EP32_INPUT_ADDR: the unit's keys (its converted window or
// selections), the gather's two stagings (each a unit's entries as the conversion takes them: a window's 9 tiles, or a
// unit's selections; a window member uses the first alone, kept between its rows as the stream's ring), the unit's
// stash, a window member's row's entry as it makes it, then decode's entry kernel's own L1 (dsv41_kv_entry's fixed
// addresses: kv_norm's weights, the run's layer's, the kv block, the RoPE rows and the sum), the tile's face slots, its
// partial of the last two rows (a row's members pull row t's while none is past row t + 1), the merges' inputs, the
// stream's ring, and the tile's chunks of the layer's entries where the gathers read L1 (TtDsv41PfRunJob cache), to the
// end of L1.
#define TT_DSV41_PF_NOC1 (1u << 31)
#define TT_DSV41_PF_TASK_SLOTS 4u
#define TT_DSV41_PF_DEAL_LINES 8u
#define TT_DSV41_PF_QS 4u
#define TT_DSV41_PF_STAGED_BYTES (TT_DSV41_PF_WINDOW_KEYS * TT_DSV41_WINDOW_ENTRY_BYTES)
#define TT_DSV41_PF_STREAM_SLOTS 3u
#define TT_DSV41_PF_TASKS_ADDR TT_DSV41_PF_HOME_PART_END
#define TT_DSV41_PF_Q_ADDR (TT_DSV41_PF_TASKS_ADDR + TT_DSV41_PF_TASK_SLOTS * TT_DSV41_PF_TASK_BYTES)
#define TT_DSV41_PF_TABLE_ADDR (TT_DSV41_PF_Q_ADDR + TT_DSV41_PF_QS * TT_DSV41_ATTN_Q_BYTES)
#define TT_DSV41_PF_SINKS_ADDR ((TT_DSV41_PF_TABLE_ADDR + TT_DSV41_KV_PAGES * 4u + 63u) & ~63u)
#define TT_DSV41_PF_ONES_ADDR (TT_DSV41_PF_SINKS_ADDR + TT_DSV41_UNIT_MERGES * TT_DSV41_MERGE_STATS_BYTES)
#define TT_DSV41_PF_DONE_ADDR ((TT_DSV41_PF_ONES_ADDR + TT_DSV41_ATTN_ONES_BYTES + 63u) & ~63u)
#define TT_DSV41_PF_DONE_OUT_ADDR (TT_DSV41_PF_DONE_ADDR + TT_DSV41_ROW_UNITS * 16u)
#define TT_DSV41_PF_DEAL_ADDR (TT_DSV41_PF_DONE_OUT_ADDR + 64u)
#define TT_DSV41_PF_ASK_OUT_ADDR (TT_DSV41_PF_DEAL_ADDR + TT_DSV41_PF_DEAL_LINES * 16u)
#define TT_DSV41_PF_FLAG_OUT_ADDR (TT_DSV41_PF_ASK_OUT_ADDR + 16u)
#define TT_DSV41_PF_ORDER_ADDR (TT_DSV41_PF_FLAG_OUT_ADDR + 16u)
#define TT_DSV41_PF_JOB_ADDR (TT_DSV41_PF_ASK_OUT_ADDR + 64u)
static_assert(TT_DSV41_PF_ORDER_ADDR + sizeof(TtDsv41PfOrder) <= TT_DSV41_PF_JOB_ADDR);
#define TT_DSV41_PF_CYCLES_ADDR (TT_DSV41_PF_JOB_ADDR + 256u)
#define TT_DSV41_PF_STATS_ADDR (TT_DSV41_PF_CYCLES_ADDR + 64u)
#define TT_DSV41_PF_MERGE_WEIGHTS_ADDR (TT_DSV41_PF_STATS_ADDR + 128u)
#define TT_DSV41_PF_MERGE_OUT_ADDR                                                                                     \
    ((TT_DSV41_PF_MERGE_WEIGHTS_ADDR + TT_DSV41_ROW_UNITS * TT_DSV41_MERGE_WEIGHTS_BYTES + 63u) & ~63u)
#define TT_DSV41_PF_SCRATCH_ADDR (TT_DSV41_PF_MERGE_OUT_ADDR + TT_DSV41_UNIT_MERGES * TT_DSV41_MERGE_OUT_BYTES)
#define TT_DSV41_PF_STRIPS_ADDR (TT_DSV41_PF_SCRATCH_ADDR + TT_DSV41_GATHER_SCRATCH_BYTES)
#define TT_DSV41_PF_FILLS_ADDR (TT_DSV41_PF_STRIPS_ADDR + TT_DSV41_PF_MAX_STRIPS * sizeof(TtDsv41PfStrip))
#define TT_DSV41_PF_FACE_TILES_ADDR                                                                                    \
    ((TT_DSV41_PF_FILLS_ADDR + TT_DSV41_PF_MAX_FILLS * sizeof(TtDsv41PfFill) + 63u) & ~63u)
#define TT_DSV41_PF_P_ADDR ((TT_DSV41_PF_FACE_TILES_ADDR + TT_DSV41_PF_CACHE_TILES * 4u + 63u) & ~63u)
#define TT_DSV41_PF_RUNS_ADDR (TT_DSV41_PF_P_ADDR + TT_DSV41_UNIT_TILES * TT_DSV41_ATTN_P_TILE_BYTES)
#define TT_DSV41_PF_MASKS_ADDR (TT_DSV41_PF_RUNS_ADDR + 2u * 64u)
// Then what a member sends its rows' o by (TtDsv41PfRunJob o_out): the step's chips by block and place and its chip's
// pumps of the launch (TtDsv41PfSender, host-laid), its producer's lines and its two pieces' stages.
struct TtDsv41PfSender {
    uint8_t block_chips[TT_EP32_CHIPS];
    TtDsv41Pumps pumps;
};
#define TT_DSV41_PF_SENDER_ADDR                                                                                        \
    ((TT_DSV41_PF_MASKS_ADDR + TT_DSV41_UNIT_TILES * uint32_t(sizeof(TtDsv41AttnMask)) + 63u) & ~63u)
#define TT_DSV41_PF_O_LINES_ADDR ((TT_DSV41_PF_SENDER_ADDR + uint32_t(sizeof(TtDsv41PfSender)) + 63u) & ~63u)
#define TT_DSV41_PF_O_STAGES_ADDR (TT_DSV41_PF_O_LINES_ADDR + TT_EP32_PUMP_NEXT * 32u)
// Then a window member's rows' landed kv slots as its TRISC0 reads them (TtDsv41PfRunJob q_pieces): its row t's in
// the slot of t's parity.
#define TT_DSV41_PF_KV_IN_ADDR                                                                                         \
    ((TT_DSV41_PF_O_STAGES_ADDR + TT_DSV41_UNIT_MERGES * TT_DSV41_PIECE_STAGE_BYTES + 63u) & ~63u)
#define TT_DSV41_PF_LOW_END (TT_DSV41_PF_KV_IN_ADDR + 2u * TT_DSV41_PF_Q_KV_BYTES)
#define TT_DSV41_PF_KEYS_ADDR TT_EP32_INPUT_ADDR
#define TT_DSV41_PF_STAGED_ADDR (TT_DSV41_PF_KEYS_ADDR + TT_DSV41_UNIT_TILES * TT_DSV41_ATTN_TILE_BYTES)
#define TT_DSV41_PF_STASH_ADDR (TT_DSV41_PF_STAGED_ADDR + 2u * TT_DSV41_PF_STAGED_BYTES)
#define TT_DSV41_PF_ENTRY_OUT_ADDR (TT_DSV41_PF_STASH_ADDR + TT_DSV41_UNIT_TILES * TT_DSV41_ATTN_HEAD_ROWS_BYTES)
#define TT_DSV41_PF_FACES_ADDR ((TT_DSV41_KV_LINES_ADDR + 63u) & ~63u)
#define TT_DSV41_PF_OUT_ADDR (TT_DSV41_PF_FACES_ADDR + TT_DSV41_PF_FACE_SLOTS * TT_DSV41_PF_FACE_SLOT_BYTES)
#define TT_DSV41_PF_MERGE_IN_ADDR (TT_DSV41_PF_OUT_ADDR + 2u * TT_DSV41_ATTN_OUTPUT_BYTES)
#define TT_DSV41_PF_STREAM_ADDR                                                                                        \
    (TT_DSV41_PF_MERGE_IN_ADDR + TT_DSV41_UNIT_MERGES * TT_DSV41_ROW_UNITS * TT_DSV41_MERGE_IN_BYTES)
#define TT_DSV41_PF_CACHE_ADDR (TT_DSV41_PF_STREAM_ADDR + TT_DSV41_PF_STREAM_SLOTS * TT_DSV41_GATE_UP_STRIP_BYTES)
#define TT_DSV41_PF_CACHE_CHUNKS ((TT_EP32_OUTPUT_END - TT_DSV41_PF_CACHE_ADDR) / TT_DSV41_PF_CHUNK_BYTES)
#define TT_DSV41_PF_CACHE_ENTRIES (TT_DSV41_PF_CACHE_TILES * TT_DSV41_PF_CACHE_CHUNKS * TT_DSV41_PF_CHUNK_ENTRIES)
static_assert(dsv41_pf_source_cache(0u, TT_DSV41_PF_START_ENTRIES, TT_DSV41_PF_SOURCE_LAYS) <=
                      TT_DSV41_PF_CACHE_ENTRIES &&
                  TT_DSV41_PF_ROW_KEYS <= TT_DSV41_PF_START_ENTRIES &&
                  TT_DSV41_PF_SOURCE_PAGES * TT_DSV41_KV_PAGE_ENTRIES >= TT_DSV41_PF_CACHE_ENTRIES &&
                  TT_DSV41_PF_SOURCE_LAYS * TT_DSV41_PF_SOURCE_PAGES <= dsv41_kv_pool_pages,
              "a launch's sources' caches in the lay, a select-all row's entries inside a cache's start, a source's "
              "pages those of a cache's entries, in the main KV pool");
// A member's fill at most: its first chunk's entries two reads each, its other chunks two.
#define TT_DSV41_PF_MAX_FILLS (2u * TT_DSV41_PF_CHUNK_ENTRIES + 2u * TT_DSV41_PF_CACHE_CHUNKS)
constexpr uint32_t dsv41_pf_task(uint32_t t) {
    return TT_DSV41_PF_TASKS_ADDR + t % TT_DSV41_PF_TASK_SLOTS * TT_DSV41_PF_TASK_BYTES;
}
constexpr uint32_t dsv41_pf_q(uint32_t i) {
    return TT_DSV41_PF_Q_ADDR + i * TT_DSV41_ATTN_Q_BYTES;
}
// The place in the lay of entry `entry` of the cache whose first entry is at place `first`, and the entry at a
// place of that cache.
constexpr uint32_t dsv41_pf_cache_place(uint32_t first, uint32_t entry) {
    if (entry >= TT_DSV41_PF_START_ENTRIES) {
        return first + entry;
    }
    const uint32_t chunk = entry / TT_DSV41_KV_CHUNK_ENTRIES, i = entry % TT_DSV41_KV_CHUNK_ENTRIES;
    return first + (chunk + TT_DSV41_PF_START_STRIDE * i) % TT_DSV41_PF_CACHE_TILES * TT_DSV41_PF_CHUNK_ENTRIES +
           chunk / TT_DSV41_PF_CACHE_TILES * TT_DSV41_KV_CHUNK_ENTRIES + i;
}
constexpr uint32_t dsv41_pf_cache_entry(uint32_t first, uint32_t place) {
    const uint32_t at = place - first;
    if (at >= TT_DSV41_PF_START_ENTRIES) {
        return at;
    }
    const uint32_t i = at % TT_DSV41_KV_CHUNK_ENTRIES, tile = at / TT_DSV41_PF_CHUNK_ENTRIES,
                   turn = at % TT_DSV41_PF_CHUNK_ENTRIES / TT_DSV41_KV_CHUNK_ENTRIES;
    const uint32_t chunk = (tile + TT_DSV41_PF_CACHE_TILES - TT_DSV41_PF_START_STRIDE * i) % TT_DSV41_PF_CACHE_TILES +
                           turn * TT_DSV41_PF_CACHE_TILES;
    return chunk * TT_DSV41_KV_CHUNK_ENTRIES + i;
}
static_assert(dsv41_pf_cache_place(96u, 0u) == 96u && dsv41_pf_cache_place(96u, 1u) == 96u + 7u * 48u + 1u &&
              dsv41_pf_cache_place(96u, 16u * 120u + 3u) == 96u + 21u * 48u + 16u + 3u &&
              dsv41_pf_cache_entry(96u, dsv41_pf_cache_place(96u, 5759u)) == 5759u &&
              dsv41_pf_cache_place(96u, TT_DSV41_PF_START_ENTRIES) == 96u + TT_DSV41_PF_START_ENTRIES);
// The entries from `entry` on that lie side by side in the lay with it: a gather's run at most.
constexpr uint32_t dsv41_pf_cache_run(uint32_t entry) {
    return entry < TT_DSV41_PF_START_ENTRIES ? 1u : TT_DSV41_KV_CHUNK_ENTRIES - entry % TT_DSV41_KV_CHUNK_ENTRIES;
}
// The tile, of the chip's cache tiles, of the entry at place `place` of the lay, and its DRAM chunk's address there.
constexpr uint32_t dsv41_pf_cache_tile(uint32_t place) {
    return place / TT_DSV41_PF_CHUNK_ENTRIES % TT_DSV41_PF_CACHE_TILES;
}
constexpr uint32_t dsv41_pf_cache_addr(uint32_t place) {
    return TT_DSV41_PF_CACHE_ADDR +
           place / TT_DSV41_PF_CHUNK_ENTRIES / TT_DSV41_PF_CACHE_TILES * TT_DSV41_PF_CHUNK_BYTES +
           place % TT_DSV41_PF_CHUNK_ENTRIES / TT_DSV41_KV_CHUNK_ENTRIES * TT_DSV41_KV_CHUNK_BYTES;
}
// Where that entry's datums and exponents are on its tile.
struct TtDsv41PfCached {
    uint32_t datums, exps;
};
constexpr TtDsv41PfCached dsv41_pf_cached(uint32_t place) {
    const uint32_t e = place % TT_DSV41_KV_CHUNK_ENTRIES, chunk = dsv41_pf_cache_addr(place);
    return {chunk + TT_DSV41_KV_CHUNK_ENTRIES * TT_DSV41_ATTN_CHUNKS + e * TT_DSV41_PF_ENTRY_DATUM_BYTES,
            chunk + e * TT_DSV41_ATTN_CHUNKS};
}
// Where the stream's ring holds the entry of `position` in a window's staging: the staging is the ring as the
// window's conversion takes it, the 9 tiles in decode's ring's order in the conversion's two sections, a section its
// keys' exponents and then their datums (a BFP8 tensor).
struct TtDsv41PfStaged {
    uint32_t exps, datums;
};
constexpr TtDsv41PfStaged dsv41_pf_ring_entry(uint32_t position) {
    constexpr uint32_t exps = TT_DSV41_ATTN_CHUNKS, datums = TT_DSV41_WINDOW_ENTRY_BYTES - exps;
    const uint32_t slot = position % TT_DSV41_WINDOW_SLOTS,
                   first = slot / TT_MVMUL_TILE_DIM / TT_DSV41_KV_SECTION_TILES * TT_DSV41_KV_SECTION_TILES,
                   left = TT_DSV41_WINDOW_TILES - first,
                   keys = (left < TT_DSV41_KV_SECTION_TILES ? left : TT_DSV41_KV_SECTION_TILES) * TT_MVMUL_TILE_DIM,
                   k = slot - first * TT_MVMUL_TILE_DIM,
                   section = first * TT_MVMUL_TILE_DIM * TT_DSV41_WINDOW_ENTRY_BYTES;
    return {section + k * exps, section + keys * exps + k * datums};
}
static_assert(dsv41_pf_ring_entry(0u).datums == 96u * TT_DSV41_ATTN_CHUNKS &&
              dsv41_pf_ring_entry(TT_DSV41_WINDOW_SLOTS + 96u).exps == 96u * TT_DSV41_WINDOW_ENTRY_BYTES &&
              dsv41_pf_ring_entry(143u).datums + TT_DSV41_WINDOW_ENTRY_BYTES - TT_DSV41_ATTN_CHUNKS ==
                  TT_DSV41_PF_WINDOW_KEYS * TT_DSV41_WINDOW_ENTRY_BYTES);
// The tile's face of slot `slot`: entry j's exponents at 32 j, its datums past the face's exponents at 512 j, its
// flag line past the face (dsv41_pf_face_flag).
constexpr uint32_t dsv41_pf_face(uint32_t slot) {
    return TT_DSV41_PF_FACES_ADDR + slot * TT_DSV41_PF_FACE_SLOT_BYTES;
}
constexpr uint32_t dsv41_pf_face_flag(uint32_t slot, uint32_t j) {
    return dsv41_pf_face(slot) + TT_DSV41_PF_FACE_BYTES + j * 16u;
}
// Whether unit u has a partial of a row of `selected` selections: the window's always, another's with a key.
constexpr bool dsv41_pf_has_partial(uint32_t selected, uint32_t u) {
    return u == 0u || dsv41_unit_keys(selected, u) != 0u;
}
// A member's row t's unit's tiles' masked runs.
constexpr uint32_t dsv41_pf_runs(uint32_t t) {
    return TT_DSV41_PF_RUNS_ADDR + t % 2u * 64u;
}
// A member's row t's staging and partial: the slot of its parity.
constexpr uint32_t dsv41_pf_staged(uint32_t t) {
    return TT_DSV41_PF_STAGED_ADDR + t % 2u * TT_DSV41_PF_STAGED_BYTES;
}
constexpr uint32_t dsv41_pf_out(uint32_t t) {
    return TT_DSV41_PF_OUT_ADDR + t % 2u * TT_DSV41_ATTN_OUTPUT_BYTES;
}
constexpr uint32_t dsv41_pf_kv_in(uint32_t t) {
    return TT_DSV41_PF_KV_IN_ADDR + t % 2u * TT_DSV41_PF_Q_KV_BYTES;
}
// The nonce of run `run` of a job of the launch `nonce`: its made entries' flags in its face slot.
constexpr uint32_t dsv41_pf_run_nonce(uint32_t nonce, uint32_t run) {
    return tt_nonce_add(nonce, run);
}
// Unit u's done line on a member of its row.
constexpr uint32_t dsv41_pf_done(uint32_t u) {
    return TT_DSV41_PF_DONE_ADDR + u * 16u;
}
// The line of the deal that answers a quad's ask `ask`, on each of its members.
constexpr uint32_t dsv41_pf_deal(uint32_t ask) {
    return TT_DSV41_PF_DEAL_ADDR + ask % TT_DSV41_PF_DEAL_LINES * 16u;
}
// Merge j's partial m, as dsv41_unit_merge_in's.
constexpr uint32_t dsv41_pf_merge_in(uint32_t j, uint32_t m) {
    return TT_DSV41_PF_MERGE_IN_ADDR + (j * TT_DSV41_ROW_UNITS + m) * TT_DSV41_MERGE_IN_BYTES;
}
static_assert(TT_DSV41_PF_LOW_END <= TT_EP32_PROGRAM_ADDR && TT_DSV41_PF_CACHE_CHUNKS >= 1u &&
                  TT_DSV41_PF_CACHE_TILES <= TT_DSV41_KV_PAGES && TT_DSV41_PF_Q_ADDR % 64u == 0u &&
                  TT_DSV41_PF_SCRATCH_ADDR % 64u == 0u && TT_DSV41_PF_STAGED_ADDR % 64u == 0u &&
                  TT_DSV41_PF_STAGED_BYTES % 64u == 0u && TT_DSV41_PF_STAGED_BYTES == TT_DSV41_WINDOW_BYTES &&
                  TT_DSV41_PF_MERGE_OUT_ADDR % 64u == 0u && TT_DSV41_PF_STREAM_ADDR % 64u == 0u &&
                  TT_DSV41_PF_CACHE_ADDR % 64u == 0u && TT_DSV41_GATE_UP_STRIP_BYTES % 64u == 0u &&
                  TT_DSV41_PF_STAGED_BYTES >= TT_DSV41_PF_UNIT_KEYS * TT_DSV41_KV_ENTRY_BYTES &&
                  TT_DSV41_UNIT_TILES * 4u <= 64u &&
                  TT_DSV41_PF_ENTRY_OUT_ADDR + TT_DSV41_WINDOW_ENTRY_BYTES <= TT_DSV41_KV_NORM_ADDR &&
                  TT_DSV41_PF_FACES_ADDR % 64u == 0u && sizeof(TtDsv41AttnJob) <= 256u &&
                  sizeof(TtDsv41MergeJob) <= 256u && TT_DSV41_PF_SINKS_ADDR % 64u == 0u &&
                  TT_DSV41_KV_NORM_ADDR % 64u == 0u && TT_DSV41_KV_NORM_LAYER_BYTES % 64u == 0u &&
                  TT_DSV41_UNIT_MERGES * TT_DSV41_MERGE_STATS_BYTES % 64u == 0u,
              "the leaf member's L1 below the program and from the input area, DRAM reads' targets 64 B aligned, "
              "decode's entry kernel's addresses between the entry's out and the faces");
// The leaf member's low L1 is the longest of the home kinds': it binds the home part's size.
static_assert(TT_EP32_PROGRAM_ADDR - TT_DSV41_PF_LOW_END == 2304u,
              "the leaf member's low L1 past the home part's 32 KB leaves 2,304 B below the program");

// A member's cycles of the job: the whole, then by part over its tasks: BRISC's wait for a task's gather, TRISC0's
// issue of the gathers' reads and its wait for them to land, the conversion, the unit, waiting for the row's other
// units, the pulls and the merges; then the stream's bytes landed. Then the queue's: TRISC0's waits for its deals and
// tasks (from its ask to the task read), the member's holds, its rows done, the last of them, the cycles from the
// job's start to its end, its cycles on rows (from a row's deal awaited to its merges), and the cycles from the
// fill's start to its last read seen in, a window member's cycles making its rows' entries and sending them to
// their faces, the member's cycles sending its rows' o, and a window member's cycles taking its rows' q, kv and
// scale from their landed slots (in its entries' cycles too), and its cycles reading its runs' layers' sinks and
// kv_norm from the chip's layer tables (TtDsv41PfRunJob sinks_addr; in its merges' and entries' cycles too). Then
// where the stream's
// time went: the cycles a strip was due with every slot in flight (the DRAM's side), the cycles its strips waited past
// due for the member to serve its ring (summed over them), and how far behind its schedule it ended. Then the gate's, a
// window member's TRISC0's: its rounds of flag reads past a row's first (a lacked entry not yet flagged), and its
// cycles from a row's conversion done (the staging free for the next row's window) to that row's entries all in; and
// the ring's: a window member's cycles reading it in, and the last row's member's cycles writing it back. At
// TT_DSV41_PF_STATS_ADDR.
enum TtDsv41PfStat : uint32_t {
    TT_DSV41_PF_STAT_ALL,
    TT_DSV41_PF_STAT_GATHER_WAIT,
    TT_DSV41_PF_STAT_CONVERT,
    TT_DSV41_PF_STAT_UNIT,
    TT_DSV41_PF_STAT_ROW_WAIT,
    TT_DSV41_PF_STAT_PULL,
    TT_DSV41_PF_STAT_MERGE,
    TT_DSV41_PF_STAT_STREAM_BYTES,
    TT_DSV41_PF_STAT_HOLD,
    TT_DSV41_PF_STAT_ROWS,
    TT_DSV41_PF_STAT_LAST_ROW,
    TT_DSV41_PF_STAT_ROWS_END,
    TT_DSV41_PF_STAT_ROWS_TIME,
    TT_DSV41_PF_STAT_FILL_END,
    TT_DSV41_PF_STAT_STREAM_HELD,
    TT_DSV41_PF_STAT_STREAM_LATE,
    TT_DSV41_PF_STAT_STREAM_BEHIND,
    TT_DSV41_PF_STAT_ENTRY,
    TT_DSV41_PF_STAT_O_OUT,
    TT_DSV41_PF_STAT_Q_IN,
    TT_DSV41_PF_STAT_TABLES,
    // BRISC's are those above; TRISC0 writes its own.
    TT_DSV41_PF_BRISC_STATS,
    TT_DSV41_PF_STAT_GATHER_ISSUE = TT_DSV41_PF_BRISC_STATS,
    TT_DSV41_PF_STAT_GATHER_LAND,
    TT_DSV41_PF_STAT_DEAL_WAIT,
    TT_DSV41_PF_STAT_FLAG_REREADS,
    TT_DSV41_PF_STAT_GATE_WAIT,
    TT_DSV41_PF_STAT_RING_READ,
    TT_DSV41_PF_STAT_RING_WRITE,
    TT_DSV41_PF_STAT_TASK_READ, // TRISC0's cycles from its tasks' reads' issue to the tasks whole in L1.
    TT_DSV41_PF_STATS,
};
static_assert(TT_DSV41_PF_STATS * 4u <= 128u);

// The leaf's job (TT_EP32_KIND_DSV41_PF_RUN), one a member: unit `unit` of the rows dealt to its quad, number `quad`
// on the dealer at `dealer`, whose members by unit are at `members` (NoC coordinates, its own among them); a hold
// keeps it off the rows for hold_cycles. Its tasks and its gathers read DRAM channel c through endpoint kv_coord[c],
// the gathers' exponents on NoC 0 and datums on NoC `datums_noc` (0: every DRAM request on NoC 0; 1, decode's split,
// is refused: a DRAM endpoint asked on both NoCs drops one NoC's requests, tt-metal's SYS-1419, and one of the
// management core's NoC 0 reads of a bank's controller dropped stops the chip).
// With `cache` the layer's entries are read from the chip's tiles' L1 instead (above): from the cache tiles, the
// table's first words (a tile's coordinates, with TT_DSV41_PF_NOC1 where this member reads it on NoC 1), the cache's
// first entry at place cache_first of the lay. With `fills` the member also fills its chunks of another cache, from
// fill_start cycles after the job's start (the fill's turn), between its tasks' parts and to the fill's end: the
// TtDsv41PfFill at TT_DSV41_PF_FILLS_ADDR in turn, a few in flight. The run is `rows` rows, its first at `position` of
// the stream and row r at position + r; a window member reads the stream's ring below the run from DRAM into its
// staging at the job's start (its pieces from ring_addr, the first on channel ring_channel) and the last row's writes
// its staging back there; the run's entries go to the tiles' face slot face_slot (the layer's). The row's partials are
// pulled each on the NoC of its member's bit of pull_nocs (bit u set: unit u's on NoC 1). With a debug_addr each task's
// merges' outputs go to that address + (its row * TT_DSV41_ROW_UNITS + unit) * TT_DSV41_UNIT_MERGES *
// TT_DSV41_MERGE_OUT_BYTES on its tasks' channel (a check launch); a timed launch leaves only its last row's in L1.
// With stream_cycles the member also keeps a team's stream's DRAM side going, between its tasks' parts and while it
// waits: a unit's strips of the MoE member it would be (TtDsv41PfStrip at TT_DSV41_PF_STRIPS_ADDR, stream_strips of
// them, host-laid by the member's bases and orders) every stream_cycles cycles from the job's start, each strip no
// sooner than its place in the unit's bytes, at most TT_DSV41_PF_STREAM_SLOTS in flight, into its ring, nothing
// unpacked. With q_dram a row's q is its own: row r's of the run at dsv41_pf_q_dram(q_dram, r) on its tasks' channel,
// read with its task into the q slot of the member's row (row t of its own in slot t mod TT_DSV41_PF_QS) by each
// member whose unit has a partial of the row; without it, the landed q its task names (the leaf's). With o_out (a
// run of the cache's form) each member sends its two merges of a row as decode's o pieces (TT_DSV41_PIECE_O) to the
// chips of the row's chain that hold its head groups' wo_a, group g's to the chain's place g, on the grid's routes
// through its chip's pumps (TtDsv41PfSender): that chip's lander writes the piece to the repacker of the row's home
// place and flags it with the row's wave of o_layer, the chain's layer (dsv41_o_flag_nonce). With q_pieces (beside
// q_dram, a run of the cache's form) the
// rows' q in DRAM are their landed pieces' slots (dsv41_pf_q_slot_dram, above): a window member's TRISC0 reads its
// row's pieces to the q slot after the row's own and its kv slots to dsv41_pf_kv_in with the row's task, and at the
// row's cue its BRISC re-lays the pieces to the row's q (decode's dsv41_q_reorder) and fills the task's kv (the
// places' chunks as one block, as decode's dsv41_kv_block) and scale (the model's times q_norm's, from the places'
// sums of squares) from the slots. A member's done line carries its last two rows' scales in its words 1 and 2 (row
// t's in word 1 + t mod 2), which the row's other members take for their merges. A row's selections count only at
// a run past the step's first `window_runs` runs (the layers before the schedule's first index layer, whose rows
// attend their windows alone; run slots share their rows' tasks, so a window run reads a task's selections as none).
// At a later run a member whose unit has a partial of the row reads the row's slot as the window member does and its
// BRISC re-lays the pieces and takes the scale itself before its unit, leaving the task's kv alone (a selected unit's
// task holds its positions there).
// With `runs` past 1 (beside q_pieces) the job is that many runs of its `rows` rows from `position`, a layer each
// (TtDsv41PfHomeLine), dealt as the launch's rows in turn (dsv41_pf_launch_row): run k's ring lies k stagings past
// ring_addr, its o goes under tt_nonce_add(o_layer, k), and its tasks, its rows' slots and its face slot (face_slot +
// its slot) are its run slot's (dsv41_pf_run_slot), its entries' flags its own nonce (dsv41_pf_run_nonce). A member's
// BRISC reads run k's layer's weights from the chip's layer tables in DRAM: its two merges' sinks at its first merge
// of the run, and a window member kv_norm's weights to decode's entry kernel's address at its first entry of the run.
// sinks_addr and kv_norm_addr are the addresses of the first run's rows in the two tables, and run k's row is the
// first's + k in the backbone's cycle of rows (a load lays a layer's attention tables in the row of the slot before
// it, dsv41_dram_table_row: the first layer's in the last row). With both zero a job of one run takes both as its
// host landed them; set, a job of one run reads its rows too. A window member writes a run's ring back with the
// run's last row and reads the next run's before its first row of it. `flag_launch` is a bench's control: nonzero, a
// window member flags its entries and waits for the others' under the launch's nonce in every run.
// The job is its tile's loop line's steps of `runs` runs each (dsv41_pf_step_run, above): run g's ring, tables' rows
// and o's layer are its run of the step's, and o goes under tt_nonce_add(o_layer, dsv41_pf_run_count).
// With `rope_tiles` (dsv41_pf_rope_tiles; a job with q_pieces, whose rows are window rows) a row's position and RoPE
// rows are the member's own: its TRISC0 reads the task's first line and its keys' lines, and with them the row's
// line of each tile of the chip's plain RoPE table (the load's, dsv41_dram_plain_rope: tile t on the channel the word
// names, 64 B a position) to the task's RoPE rows, each copied three times. Zero: the task whole as the host landed it
// (the leaf benches). At a run past the step's window runs the lines are the YaRN table's instead (the load's on
// every channel, read on the task's: tile t's TT_DSV41_ROPE_TILE_BYTES t past rope_yarn, 64 B a position).
// `last_rows`: the launch's last step's rows (dsv41_pf_step_rows; `rows` for a whole step): a run of that step ends,
// and its ring is written back, with its row last_rows - 1.
// `index_layers` and `candidate_layer`: the launch's schedule (TtDsv41MoeJob's words, by layer: a step's run r is
// its pass r, whose layer in a group is dsv41_pf_group_layer).
// A run past the step's window runs reads its rows' entries in the cache of its source (dsv41_layer_source), which
// lies at dsv41_pf_source_cache of cache_first and cache_stride; a schedule of more sources than
// TT_DSV41_PF_SOURCE_LAYS, or whose last source's cache starts past the lay, is refused. With no index layer every
// run's cache is the one at cache_first.
// `selects_all` (a job with rope_tiles; 0 or 1): at a run past the step's window
// runs a row's selections are the member's own by the select-all rule, every entry of the stream its position
// completes at the ratio of the run's source (dsv41_layer_ratio), in order ((position + 1) / ratio of them from the
// stream's first, the unit's its tiles' of
// them: dsv41_pf_select_all), whatever its task holds; a row that sees more than TT_DSV41_PF_ROW_KEYS fails the job
// as a task that names as many does. Zero: the task's selections as the host or the scan left them.
// `select_layer` (with selects_all): a row past that rule at a run of that layer of the schedule or a later one takes
// the selections' range's instead (dsv41_pf_selection_dram, below).
// `group` (a group, dsv41_pf_group_pass; 0 or 1 a step as it is): the step's run k is layer k / group of cohort
// k % group, `runs` and `window_runs` both in runs. Its ring, its tables' rows and its positions go by that
// (dsv41_pf_group_layer, dsv41_pf_at_group_position); its nonce, its o's layer, its slot and its face slot stay its
// run's. A cohort past the first reads its layer's ring as the launch found it and takes the cohort before's rows'
// entries from that cohort's faces, as its own run's: the ring's write-back of the run before is not waited for.
struct TtDsv41PfRunJob {
    uint32_t nonce;
    uint32_t start;
    uint32_t kind;
    uint32_t unit;
    uint32_t quad;
    uint32_t dealer;
    uint32_t hold_cycles;
    uint32_t members[TT_DSV41_ROW_UNITS];
    uint32_t kv_coord[TT_BH_DRAM_CHANNELS];
    uint32_t datums_noc;
    uint32_t cache;
    uint32_t cache_first;
    uint32_t fills;
    uint32_t fill_start;
    uint32_t pull_nocs;
    uint32_t rows;
    uint32_t position;
    uint32_t ring_channel;
    uint32_t ring_addr;
    uint32_t face_slot;
    uint32_t debug_addr;
    uint32_t stream_cycles;
    uint32_t stream_strips;
    uint32_t q_dram;
    uint32_t o_out;
    uint32_t o_layer;
    uint32_t q_pieces;
    uint32_t runs;
    uint32_t sinks_addr;
    uint32_t kv_norm_addr;
    uint32_t flag_launch;
    uint32_t rope_tiles;
    uint32_t window_runs;
    uint32_t rope_yarn;
    uint32_t last_rows;
    uint32_t selects_all;
    uint32_t index_layers[2];
    uint32_t candidate_layer;
    uint32_t group;
    uint32_t slots;
    uint32_t cache_stride;
    uint32_t select_layer;
};
constexpr uint32_t dsv41_pf_select_all(uint32_t position, uint32_t ratio) {
    return (position + 1u) / ratio;
}
constexpr bool dsv41_pf_selects_all_ok(uint32_t selects_all, uint32_t rope_tiles) {
    return selects_all == 0u || (selects_all == 1u && rope_tiles != 0u);
}
// A row past the select-all rule at a run from the launch's first selecting layer on (TtDsv41PfRunJob select_layer:
// the schedule's candidate, whose source is at ratio 1, where the launch's scan selects) takes its selections from
// the selections' range, in the rows' region of the home chip's DRAM past a launch's tasks and slots: a row's
// TT_DSV41_PF_ROW_KEYS positions in order (TT_DSV41_PF_TOP_BYTES, whole lines, as a top piece carries them), by the
// launch's step, the run's selecting set (the index layers from that first layer's to the run's, less one: the run's
// own selection or the last one it reuses) and the row of the step, a row on its task's channel. Unit u reads its
// slice, dsv41_unit_keys from dsv41_unit_first. One function for whoever writes them and the members that read them:
// the launch's scan's tops' lander writes them (pf_top_dram). With one selecting
// set of a step live at a time the range may shrink to that set here.
// A launch of one step holds a set in every slot of the range (dsv41_pf_selection_held): one from a laid state,
// whose every index layer's rows pass the rule and take the host's selections.
#define TT_DSV41_PF_SELECTION_STEPS 2u
#define TT_DSV41_PF_SELECTION_SETS 5u
#define TT_DSV41_PF_SELECTION_SLOTS (TT_DSV41_PF_SELECTION_STEPS * TT_DSV41_PF_SELECTION_SETS)
#define TT_DSV41_PF_SELECTIONS_DRAM_ADDR (TT_DSV41_ROWS_DRAM_ADDR + 0xD00000u)
// Layer l's selecting set of a schedule whose first selecting layer is `first`; of a layer before it none, a count
// past the range's every slot.
constexpr uint32_t dsv41_pf_selection_set(uint32_t lo, uint32_t hi, uint32_t first, uint32_t l) {
    return l < first ? TT_DSV41_PF_SELECTION_SLOTS
                     : dsv41_index_layers_to(lo, hi, l) - dsv41_index_layers_to(lo, hi, first);
}
// Whether the range holds selecting set `set` of step `step` of a launch of `steps` steps.
constexpr bool dsv41_pf_selection_held(uint32_t steps, uint32_t step, uint32_t set) {
    return step < steps && (steps == 1u ? set < TT_DSV41_PF_SELECTION_SLOTS
                                        : step < TT_DSV41_PF_SELECTION_STEPS && set < TT_DSV41_PF_SELECTION_SETS);
}
constexpr uint32_t dsv41_pf_selection_dram(uint32_t step, uint32_t set, uint32_t row) {
    return TT_DSV41_PF_SELECTIONS_DRAM_ADDR +
           ((step * TT_DSV41_PF_SELECTION_SETS + set) * (TT_DSV41_PF_Q_ROWS / TT_BH_DRAM_CHANNELS) +
            row / TT_BH_DRAM_CHANNELS) *
               TT_DSV41_PF_TOP_BYTES;
}
#define TT_DSV41_PF_SELECTIONS_DRAM_END dsv41_pf_selection_dram(TT_DSV41_PF_SELECTION_STEPS, 0u, 0u)
static_assert(TT_DSV41_PF_SELECTIONS_DRAM_ADDR % 64u == 0u && TT_DSV41_PF_TOP_BYTES == TT_DSV41_PF_ROW_KEYS * 4u &&
                  dsv41_pf_selection_set(1u << 20 | 1u << 24, 0u, 20u, 23u) == 0u &&
                  dsv41_pf_selection_set(1u << 20 | 1u << 24, 0u, 20u, 24u) == 1u &&
                  dsv41_pf_selection_set(1u << 20, 0u, 20u, 19u) == TT_DSV41_PF_SELECTION_SLOTS &&
                  dsv41_pf_selection_held(1u, 0u, TT_DSV41_PF_SELECTION_SLOTS - 1u) &&
                  !dsv41_pf_selection_held(2u, 0u, TT_DSV41_PF_SELECTION_SETS) &&
                  dsv41_pf_selection_held(2u, 1u, TT_DSV41_PF_SELECTION_SETS - 1u) &&
                  !dsv41_pf_selection_held(1u, 1u, 0u) &&
                  dsv41_pf_selection_dram(1u, 0u, 8u) ==
                      dsv41_pf_selection_dram(0u, TT_DSV41_PF_SELECTION_SETS - 1u, TT_DSV41_PF_Q_ROWS - 1u) +
                          2u * TT_DSV41_PF_TOP_BYTES,
              "a row's selections whole lines, a step's sets one after another");
// Whether a run job's schedule is one whose sources' caches the lay holds from `cache_first`, `stride` apart: whole
// caches' starts, and none for a schedule of one cache.
constexpr bool dsv41_pf_schedule_ok(uint32_t lo, uint32_t hi, uint32_t candidate, uint32_t cache_first,
                                    uint32_t stride) {
    const uint32_t last = dsv41_layer_source(lo, hi, candidate, candidate);
    return candidate < TT_DSV41_SCHEDULE_LAYERS && last < TT_DSV41_PF_SOURCE_LAYS &&
           stride % TT_DSV41_PF_START_ENTRIES == 0u && stride <= TT_DSV41_PF_CACHE_ENTRIES &&
           (last == 0u || stride != 0u) && dsv41_pf_source_cache(cache_first, stride, last) < TT_DSV41_PF_CACHE_ENTRIES;
}
static_assert(dsv41_pf_select_all(0u, 2u) == 0u && dsv41_pf_select_all(1u, 2u) == 1u &&
              dsv41_pf_select_all(1023u, 2u) == TT_DSV41_PF_ROW_KEYS && dsv41_pf_select_all(511u, 1u) == 512u &&
              dsv41_pf_selects_all_ok(0u, 0u) && !dsv41_pf_selects_all_ok(1u, 0u) && !dsv41_pf_selects_all_ok(2u, 1u) &&
              dsv41_pf_schedule_ok(0u, 0u, 0u, 0u, 0u) &&
              dsv41_pf_schedule_ok(0x00104104u, 0u, 20u, 0u, TT_DSV41_PF_START_ENTRIES) &&
              dsv41_pf_schedule_ok(0x00104104u, 0u, 20u, 0u, 2u * TT_DSV41_PF_START_ENTRIES) &&
              !dsv41_pf_schedule_ok(0x00104104u, 0u, 20u, 0u, 0u) &&
              !dsv41_pf_schedule_ok(0x00104104u, 0u, 20u, 0u, TT_DSV41_PF_START_ENTRIES + TT_DSV41_PF_CHUNK_ENTRIES) &&
              !dsv41_pf_schedule_ok(0x04104104u, 0u, 26u, 0u, TT_DSV41_PF_START_ENTRIES));
// A run job's rope_tiles: TT_DSV41_PF_ROPE_READ and the DRAM channel of the plain table's tile t in bits 3 t on.
#define TT_DSV41_PF_ROPE_READ 0x80000000u
constexpr uint32_t dsv41_pf_rope_tiles(const uint32_t (&channels)[TT_DSV41_SHARED_TILES]) {
    uint32_t word = TT_DSV41_PF_ROPE_READ;
    for (uint32_t t = 0; t < TT_DSV41_SHARED_TILES; ++t) {
        word |= channels[t] << 3u * t;
    }
    return word;
}
constexpr uint32_t dsv41_pf_rope_channel(uint32_t rope_tiles, uint32_t tile) {
    return rope_tiles >> 3u * tile & 7u;
}
constexpr bool dsv41_pf_rope_tiles_ok(uint32_t rope_tiles) {
    return rope_tiles == 0u ||
           rope_tiles >> 3u * TT_DSV41_SHARED_TILES == TT_DSV41_PF_ROPE_READ >> 3u * TT_DSV41_SHARED_TILES;
}
static_assert(TT_BH_DRAM_CHANNELS == 8u && TT_DSV41_SHARED_TILES == TT_DSV41_MERGE_ROPE_CHUNKS);
static_assert(TT_EP32_JOB_HEADER_OK(TtDsv41PfRunJob) && TT_DSV41_PF_SENDER_ADDR % 16u == 0u &&
              TT_DSV41_MERGE_OUT_BYTES == TT_DSV41_Q_PIECE_BYTES && TT_DSV41_BLOCK_CHIPS <= 0x100u);
// Row `row`'s q of a run whose rows' q lie from `first` in DRAM, on the row's tasks' channel.
constexpr uint32_t dsv41_pf_q_dram(uint32_t first, uint32_t row) {
    return first + row / TT_BH_DRAM_CHANNELS * TT_DSV41_ATTN_Q_BYTES;
}
static_assert(TT_DSV41_ATTN_Q_BYTES % 64u == 0u && TT_DSV41_PF_QS >= TT_DSV41_PF_TASK_SLOTS,
              "a row's q whole lines of DRAM, a q slot a task slot");

// The run's dealer (TT_EP32_KIND_DSV41_PF_DEAL), on a tile that is no member: the run's `rows` rows in order to its
// `quads` quads as they ask. Its L1, from the image's end: a quad's record (its members, and the rows dealt at which
// the quad is next dealt a hold, in order: the leaf's stand-in for its teams' units), the quads' ask lines (16 B each,
// a quad's count of asks, written by its window member), the deals' words as it sends them, the compressors' lines
// (16 B each: a compressor's count of its jobs done), its own cycles (from its start to its first row dealt, with
// an ask kept waiting for the run's entries, and to its end) and the top pieces' flag lines (16 B a piece of the run's
// TT_DSV41_PF_TOP_PIECES at most, written by the chip's landers: TtDsv41PfTopHeader).
//
// At a layer that makes cache entries the run has `compressors` compressors (TtDsv41PfCompressJob, below) and the
// dealer is the gate of the run's own entries: a row is dealt once every compress job up to its own is counted done
// (job j is compressor j mod compressors' j / compressors'th), so the entries a row may select are in the cache
// before its task is read, and a member's gather reads a made entry as any other. No row is dealt before lead_cycles
// from the dealer's start (the compressors' lead: in a step they run under the layer before). From
// TT_DSV41_PF_KEYS_ADDR the dealer's tile holds the run's new entries' index keys as the jobs pack them
// (dsv41_pf_keys), for the chunk's scan.
//
// With a q gate (q_gate, its first run's layer not 0) the rows' q come from their chains (above) and the dealer is
// their gate too: a row is dealt once its TT_DSV41_BLOCK_CHIPS pieces' flag lines hold its run's layer
// (dsv41_pf_deal_q_flag, between its keys' table and Engram's owner areas, whose server runs on the dealer's tile:
// TT_DSV41_PF_RUNS run slots of TT_DSV41_PF_Q_ROWS rows at most), so
// its task's reader finds the row's slot whole. Its count of rows so flagged in order is the stat
// TT_DSV41_PF_DEAL_STAT_Q_ROWS: a launch that waits names the first row and place lacking by it. It stamps a row's
// flag lines when it sees the row whole in order and when it deals it (TtDsv41PfQFlag).
// With `runs` past 1 it deals that many runs of its `rows` rows, the launch's rows in turn, run k's each by its
// slot's gate: the layer the slot's first run's lines must hold (run k's is k less its slot layers on) and the slot
// whose lines they are, its own (a layer's rows wait for their own pieces, never the layer before's; another slot's
// lines are a bench's control). A line of a row not dealt yet that holds the layer of its slot's next run fails the
// job TT_EP32_ERROR_PIECE, the launch row and place in the stats (TT_DSV41_PF_DEAL_STAT_AHEAD, the row plus one):
// a piece of the run that takes the slot again (`slots` runs on) landed before this run's row was dealt.
//
// A run of a step whose bit of source_runs is set (bit r of the two words: the step's run r) is a source layer's:
// its chains' scanners make its entries and the chip's landers flag each job's piece on this tile (dsv41_pf_deal_job,
// TtDsv41PfJobFlag: job j is the run's rows TT_DSV41_PF_JOB_ROWS j on; the lines follow the top pieces'). The dealer
// is the gate of those entries as it is of a compressor's: a row of such a run is dealt once every job up to its own
// is flagged with the run's layer, in order, whichever hubs the pieces came through. Its count of launch rows so
// covered is the stat TT_DSV41_PF_DEAL_STAT_MADE_ROWS: a launch that waits names the first job lacking by it. One set
// of lines serves every run: a job's line is written again only by a piece of a later layer, made from the o of
// rows this run's deal has passed. Only a gated job with no compressor of its own has such runs.
//
// With top_pieces (a launch's scan) the dealer is the gate of the rows'
// selections too: a row past the select-all rule at a run that reads the selections' range (a layer from the
// schedule's candidate on: index_layers and candidate_layer, the run job's; its selecting set
// dsv41_pf_selection_set's) is dealt once a top piece's flag line names it (dsv41_pf_deal_top: the set's top_pieces
// lines from dsv41_pf_top_lines on, a line of the step and set where its nonce's count is one of their
// top_rounds rounds', the scan's order of them over its top_sets sets: TtDsv41PfScanJob sets), in order, so a member
// finds its slice of the range written. The sets count from `select_layer`, the run job's, and a row is past the
// rule at its run's source's ratio. A launch of one cohort a step alone.
//
// `last_rows`: the launch's last step's rows (dsv41_pf_step_rows; `rows` for a whole step). Of a run of that step
// the dealer deals and gates the first last_rows rows and goes on to the next run's first, a source run's by the jobs
// that hold one of them (the job the prompt ends in is flagged as any other, TtDsv41PfEntriesHeader); a job with a
// compressor of its own takes whole steps alone.
#define TT_DSV41_PF_MAX_QUADS 32u
#define TT_DSV41_PF_QUAD_HOLDS 8u
struct TtDsv41PfDealQuad {
    uint32_t members[TT_DSV41_ROW_UNITS];
    uint32_t holds;
    uint32_t hold_at[TT_DSV41_PF_QUAD_HOLDS];
    uint32_t pad[3];
};
#define TT_DSV41_PF_DEAL_OUT_LINES 16u
#define TT_DSV41_PF_DEAL_QUADS_ADDR TT_DSV41_PF_HOME_PART_END
#define TT_DSV41_PF_DEAL_ASKS_ADDR (TT_DSV41_PF_DEAL_QUADS_ADDR + TT_DSV41_PF_MAX_QUADS * sizeof(TtDsv41PfDealQuad))
#define TT_DSV41_PF_DEAL_OUT_ADDR (TT_DSV41_PF_DEAL_ASKS_ADDR + TT_DSV41_PF_MAX_QUADS * 16u)
#define TT_DSV41_PF_MAX_COMPRESSORS 8u
#define TT_DSV41_PF_DEAL_MADE_ADDR (TT_DSV41_PF_DEAL_OUT_ADDR + TT_DSV41_PF_DEAL_OUT_LINES * 16u)
#define TT_DSV41_PF_DEAL_STATS_ADDR (TT_DSV41_PF_DEAL_MADE_ADDR + TT_DSV41_PF_MAX_COMPRESSORS * 16u)
#define TT_DSV41_PF_DEAL_ORDER_ADDR (TT_DSV41_PF_DEAL_STATS_ADDR + 32u)
#define TT_DSV41_PF_DEAL_TOPS_ADDR ((TT_DSV41_PF_DEAL_STATS_ADDR + 64u + 63u) & ~63u)
#define TT_DSV41_PF_DEAL_JOBS_ADDR (TT_DSV41_PF_DEAL_TOPS_ADDR + TT_DSV41_PF_TOP_PIECES * 16u)
#define TT_DSV41_PF_DEAL_JOBS (TT_DSV41_PF_Q_ROWS / TT_DSV41_MIN_USER_ROWS)
#define TT_DSV41_PF_DEAL_END_ADDR (TT_DSV41_PF_DEAL_JOBS_ADDR + TT_DSV41_PF_DEAL_JOBS * 16u)
constexpr uint32_t dsv41_pf_deal_ask(uint32_t quad) {
    return TT_DSV41_PF_DEAL_ASKS_ADDR + quad * 16u;
}
constexpr uint32_t dsv41_pf_deal_top(uint32_t piece) {
    return TT_DSV41_PF_DEAL_TOPS_ADDR + piece * 16u;
}
constexpr uint32_t dsv41_pf_deal_made(uint32_t compressor) {
    return TT_DSV41_PF_DEAL_MADE_ADDR + compressor * 16u;
}
constexpr uint32_t dsv41_pf_deal_job(uint32_t j) {
    return TT_DSV41_PF_DEAL_JOBS_ADDR + j * 16u;
}
#define TT_DSV41_PF_DEAL_Q_FLAGS_ADDR 0xA0000u
constexpr uint32_t dsv41_pf_deal_q_flag(uint32_t row, uint32_t place) {
    return TT_DSV41_PF_DEAL_Q_FLAGS_ADDR + (row * TT_DSV41_BLOCK_CHIPS + place) * 16u;
}
enum TtDsv41PfDealStat : uint32_t {
    TT_DSV41_PF_DEAL_STAT_FIRST,
    TT_DSV41_PF_DEAL_STAT_GATED,
    TT_DSV41_PF_DEAL_STAT_ALL,
    TT_DSV41_PF_DEAL_STAT_Q_ROWS,
    TT_DSV41_PF_DEAL_STAT_AHEAD,
    TT_DSV41_PF_DEAL_STAT_AHEAD_PLACE,
    TT_DSV41_PF_DEAL_STAT_RUNS, // The runs dealt whole.
    TT_DSV41_PF_DEAL_STAT_MADE_ROWS,
    TT_DSV41_PF_DEAL_STATS,
};
struct TtDsv41PfDealGate {
    uint32_t layer;
    uint32_t lines;
};
struct TtDsv41PfDealJob {
    uint32_t nonce;
    uint32_t start;
    uint32_t kind;
    uint32_t rows;
    uint32_t quads;
    uint32_t position;
    uint32_t compressors;
    uint32_t lead_cycles;
    uint32_t runs;
    TtDsv41PfDealGate q_gate[TT_DSV41_PF_RUNS];
    uint32_t source_runs[2];
    uint32_t last_rows;
    uint32_t slots;
    uint32_t top_pieces;
    uint32_t top_rounds;
    uint32_t top_sets;
    uint32_t index_layers[2];
    uint32_t candidate_layer;
    uint32_t select_layer;
};
constexpr bool dsv41_pf_source_run(const uint32_t (&source_runs)[2], uint32_t of_step) {
    return of_step < 64u && (source_runs[of_step / 32u] >> of_step % 32u & 1u) != 0u;
}
static_assert(TT_EP32_JOB_HEADER_OK(TtDsv41PfDealJob) && sizeof(TtDsv41PfDealQuad) == 64u &&
              TT_DSV41_PF_DEAL_END_ADDR <= TT_EP32_PROGRAM_ADDR && TT_DSV41_PF_DEAL_STATS * 4u <= 32u &&
              TT_DSV41_PF_DEAL_ORDER_ADDR + sizeof(TtDsv41PfOrder) <= TT_DSV41_PF_DEAL_STATS_ADDR + 64u &&
              TT_DSV41_PF_MAX_ROWS + TT_DSV41_PF_MAX_QUADS * TT_DSV41_PF_QUAD_HOLDS < TT_DSV41_PF_DEAL_HOLD);

// The run's compressor: at a layer that makes cache entries (ratio 2: a pair of
// positions an entry; layer 20, ratio 1: a position an entry) the run's rows make the layer's new entries with decode's
// compress job (TtDsv41CompressJob: its rows, its entry and its main KV write, unchanged; its pass and its index keys
// in prefill's copies, which take wk's strips from the compressor's L1 where decode streams them from DRAM a job: 131
// KB a job behind the experts' strips), on tiles that are no member: a member's L1 has no room for the job's areas.
// The run is cut into jobs at the multiples of TT_DSV41_PF_JOB_ROWS positions, so every
// job but the run's first starts at an even position and none waits on another's state; the first and the last may
// be short. Job j is compressor j mod tiles' (TtDsv41PfCompressJob tile, tiles), in order. A job's block is host-landed
// in DRAM (its rows' kv and gate columns as TtDsv41CompressJob takes them, their scales, its entries' RoPE rows; in a
// step they come tile to tile), job j's on channel j mod 8 (dsv41_pf_block_dram), read through the kernel job's
// kv_coord. A made entry goes to the stream's main KV (the kernel's write), to its place in the cache's lay on its
// cache tile (cache_first + its index, as a fill would have left it), and the job's packed index keys to the dealer's
// tile (dsv41_pf_keys: job j's block as the kernel packs it at its index_addr, dsv41_compress_keys_bytes of
// TT_DSV41_PF_JOB_ROWS: its keys' exponents, 8 B a key, then their datums, 64 B a key, the first `keys` of them the
// job's new entries' in order; no index chunk is written). Once all of these are acknowledged the
// compressor writes its count of jobs done to its line on the dealer.
//
// The stream's state ring is decode's, in decode's lay and region: the run's first job reads the pending pair's state
// when the run starts at an odd position, and each even row writes its slot as decode's jobs do. Positions that share
// a slot are 2 TT_DSV41_COMPRESS_STATE_SLOTS apart, so their jobs are one compressor's, in order, when the
// compressors' count divides the jobs between them (dsv41_pf_compressors_ok).
//
// A compressor's L1. Below the program: the kernel's job (host-laid; the compressor sets its position a job), the
// chip's cache tiles' coordinates, its count as it sends it and its cycles. From TT_EP32_INPUT_ADDR: a job's block,
// then the kernel's other areas as the host lays them (dsv41_pf_compress_areas), wk's strips at its stage_addr.
#define TT_DSV41_PF_JOB_ROWS TT_DSV41_MIN_USER_ROWS
#define TT_DSV41_PF_MAX_JOBS 1024u
constexpr bool dsv41_pf_compressors_ok(uint32_t tiles) {
    constexpr uint32_t apart = 2u * TT_DSV41_COMPRESS_STATE_SLOTS / TT_DSV41_PF_JOB_ROWS;
    return tiles != 0u && tiles <= TT_DSV41_PF_MAX_COMPRESSORS && apart % tiles == 0u;
}
static_assert(2u * TT_DSV41_COMPRESS_STATE_SLOTS % TT_DSV41_PF_JOB_ROWS == 0u && TT_DSV41_PF_JOB_ROWS % 2u == 0u);
// The compress jobs of a run of `rows` rows from `position`, and job j's rows: its first position and their count.
constexpr uint32_t dsv41_pf_jobs(uint32_t position, uint32_t rows) {
    return (position + rows - 1u) / TT_DSV41_PF_JOB_ROWS - position / TT_DSV41_PF_JOB_ROWS + 1u;
}
struct TtDsv41PfJobRows {
    uint32_t first, count;
};
constexpr TtDsv41PfJobRows dsv41_pf_job_rows(uint32_t position, uint32_t rows, uint32_t j) {
    const uint32_t begin = (position / TT_DSV41_PF_JOB_ROWS + j) * TT_DSV41_PF_JOB_ROWS,
                   first = begin < position ? position : begin, end = begin + TT_DSV41_PF_JOB_ROWS,
                   last = end < position + rows ? end : position + rows;
    return {first, last - first};
}
// The run's rows whose jobs are among its first `jobs`.
constexpr uint32_t dsv41_pf_jobs_rows(uint32_t position, uint32_t rows, uint32_t jobs) {
    const uint32_t end = (position / TT_DSV41_PF_JOB_ROWS + jobs) * TT_DSV41_PF_JOB_ROWS;
    return end <= position ? 0u : end - position < rows ? end - position : rows;
}
static_assert(dsv41_pf_jobs(95001u, 1024u) == 257u && dsv41_pf_job_rows(95001u, 1024u, 0u).count == 3u &&
              dsv41_pf_job_rows(95001u, 1024u, 256u).first == 96024u &&
              dsv41_pf_job_rows(95001u, 1024u, 256u).count == 1u && dsv41_pf_jobs_rows(95001u, 1024u, 1u) == 3u &&
              dsv41_pf_jobs_rows(95001u, 1024u, 0u) == 0u && dsv41_pf_jobs_rows(0u, 128u, 40u) == 128u);
#define TT_DSV41_PF_BLOCK_BYTES                                                                                        \
    (TT_DSV41_PF_JOB_ROWS * (TT_DSV41_COMPRESS_ROW_BYTES + TT_DSV41_COMPRESS_ROPE_BYTES) + 64u)
// Job j's block in DRAM, the run's first at `first`.
constexpr uint32_t dsv41_pf_block_dram(uint32_t first, uint32_t j) {
    return first + j / TT_BH_DRAM_CHANNELS * TT_DSV41_PF_BLOCK_BYTES;
}
#define TT_DSV41_PF_KEYS_BYTES dsv41_compress_keys_bytes(TT_DSV41_PF_JOB_ROWS)
// A source's keys' range on the home chip's DRAM (TtDsv41PfHubSource keys_dram): the stream's jobs from its first
// position, a select-all launch's at most.
#define TT_DSV41_PF_KEYS_JOBS (TT_DSV41_PF_Q_ROWS / TT_DSV41_PF_JOB_ROWS)
#define TT_DSV41_PF_KEYS_RANGE_BYTES (TT_DSV41_PF_KEYS_JOBS * TT_DSV41_PF_KEYS_BYTES)
#define TT_DSV41_PF_KEYS_ADDR TT_EP32_INPUT_ADDR
// Job j's packed keys on the dealer's tile.
constexpr uint32_t dsv41_pf_keys(uint32_t j) {
    return TT_DSV41_PF_KEYS_ADDR + j * TT_DSV41_PF_KEYS_BYTES;
}
#define TT_DSV41_PFC_KERNEL_ADDR TT_DSV41_PF_HOME_PART_END
#define TT_DSV41_PFC_TILES_ADDR (TT_DSV41_PFC_KERNEL_ADDR + 256u)
#define TT_DSV41_PFC_MADE_OUT_ADDR ((TT_DSV41_PFC_TILES_ADDR + TT_DSV41_PF_CACHE_TILES * 4u + 63u) & ~63u)
#define TT_DSV41_PFC_STATS_ADDR (TT_DSV41_PFC_MADE_OUT_ADDR + 64u)
#define TT_DSV41_PFC_BLOCK_ADDR TT_EP32_INPUT_ADDR
#define TT_DSV41_PF_WK_STRIPS (TT_DSV41_INDEX_DIM / TT_MVMUL_TILE_DIM)
// The kernel's job of a compressor: a job's block (its rows, their scales, its entries' RoPE rows), then its other
// areas, wk's TT_DSV41_PF_WK_STRIPS strips resident at its stage; what is the run's (ratio, the ring, the stream's
// pages' endpoints) is the host's to fill.
constexpr TtDsv41CompressJob dsv41_pf_compress_areas() {
    constexpr uint32_t rows = TT_DSV41_PF_JOB_ROWS;
    const auto at64 = [](uint32_t a) { return (a + 63u) & ~63u; };
    TtDsv41CompressJob job{};
    job.kind = TT_EP32_KIND_DSV41_COMPRESS;
    job.passes = 1u;
    job.rows = rows;
    job.kv_addr = TT_DSV41_PFC_BLOCK_ADDR;
    job.scales_addr = job.kv_addr + rows * TT_DSV41_COMPRESS_ROW_BYTES;
    job.rope_addr = job.scales_addr + 64u;
    job.state_addr = TT_DSV41_PFC_BLOCK_ADDR + TT_DSV41_PF_BLOCK_BYTES;
    job.states_addr = job.state_addr + TT_DSV41_COMPRESS_STATE_BYTES;
    job.norm_addr = job.states_addr + rows / 2u * TT_DSV41_COMPRESS_STATE_BYTES;
    job.latent_addr = job.norm_addr + TT_DSV41_HEAD_DIM * 4u;
    job.entries_addr = at64(job.latent_addr + TT_DSV41_COMPRESS_LATENT_BYTES);
    job.table_addr = job.entries_addr + rows * TT_DSV41_COMPRESS_ENTRY_BYTES;
    job.stage_addr = at64(job.table_addr + TT_DSV41_KV_PAGES * 4u);
    job.knorm_addr = job.stage_addr + TT_DSV41_PF_WK_STRIPS * TT_DSV41_COMPRESS_WK_STRIP_BYTES;
    job.index_addr = job.knorm_addr + TT_DSV41_INDEX_DIM * 4u;
    job.chunk_addr = at64(job.index_addr + dsv41_compress_keys_bytes(rows));
    job.scratch_addr = job.chunk_addr;
    return job;
}
#define TT_DSV41_PFC_END (dsv41_pf_compress_areas().scratch_addr + dsv41_compress_scratch_bytes(TT_DSV41_PF_JOB_ROWS))
// A compressor's cycles: the whole, then over its jobs: reading their blocks, their rows (to the entries packed and
// their main KV writes issued), wk's strips against the latents, the keys' norm and pack, the wait for the main KV's
// acknowledgements, sending their entries and keys with the count; its jobs done, and the cycles from its start to
// its first and its last job counted.
enum TtDsv41PfCompressStat : uint32_t {
    TT_DSV41_PFC_STAT_ALL,
    TT_DSV41_PFC_STAT_READ,
    TT_DSV41_PFC_STAT_ROWS,
    TT_DSV41_PFC_STAT_WK,
    TT_DSV41_PFC_STAT_KEYS,
    TT_DSV41_PFC_STAT_ACKS,
    TT_DSV41_PFC_STAT_OUT,
    TT_DSV41_PFC_STAT_JOBS,
    TT_DSV41_PFC_STAT_FIRST,
    TT_DSV41_PFC_STAT_LAST,
    TT_DSV41_PFC_STATS,
};
// The run's compressor `tile` of `tiles` (TT_EP32_KIND_DSV41_PF_COMPRESS): its jobs of the run of `rows` rows from
// `position`, their blocks from block_dram, the cache's first entry at place cache_first of the lay, its count to its
// line on the dealer at `dealer`. Before its job stall_job (none: a job past the run's) it waits stall_cycles: the
// gate's control. With `cache` 0 no entry goes to a cache tile (the chip's members hold no cache: the scan's leaf,
// whose holder is its `dealer`), and the stream may pass a cache's TT_DSV41_PF_CACHE_ENTRIES.
struct TtDsv41PfCompressJob {
    uint32_t nonce;
    uint32_t start;
    uint32_t kind;
    uint32_t tile;
    uint32_t tiles;
    uint32_t rows;
    uint32_t position;
    uint32_t block_dram;
    uint32_t cache_first;
    uint32_t dealer;
    uint32_t stall_job;
    uint32_t stall_cycles;
    uint32_t cache;
};
static_assert(TT_EP32_JOB_HEADER_OK(TtDsv41PfCompressJob) && sizeof(TtDsv41CompressJob) <= 256u &&
                  TT_DSV41_PFC_STATS_ADDR + 64u <= TT_EP32_PROGRAM_ADDR && TT_DSV41_PFC_STATS * 4u <= 64u &&
                  TT_DSV41_PFC_END <= TT_EP32_OUTPUT_END && TT_DSV41_PF_BLOCK_BYTES % 64u == 0u &&
                  TT_DSV41_PFC_BLOCK_ADDR % 64u == 0u && dsv41_pf_compress_areas().stage_addr % 64u == 0u &&
                  dsv41_pf_compress_areas().state_addr % 64u == 0u && TT_DSV41_PF_KEYS_BYTES % 16u == 0u &&
                  dsv41_pf_keys(TT_DSV41_PF_MAX_JOBS) <= TT_EP32_OUTPUT_END &&
                  TT_DSV41_PF_MAX_COMPRESSORS <= TT_BH_DRAM_CHANNELS,
              "a compressor's L1 below the program and from the input area, its DRAM reads' targets 64 B aligned; "
              "the run's keys on the dealer's tile");
static_assert(dsv41_pf_keys(TT_DSV41_PF_Q_ROWS / TT_DSV41_PF_JOB_ROWS + 1u) <= TT_DSV41_PF_DEAL_Q_FLAGS_ADDR &&
                  TT_DSV41_PF_DEAL_Q_FLAGS_ADDR % 64u == 0u,
              "the keys of a run whose q come from its chains end below its rows' q flags on the dealer's tile");
static_assert(dsv41_pf_deal_q_flag(TT_DSV41_PF_RUNS * TT_DSV41_PF_Q_ROWS, 0u) <= TT_DSV41_ENGRAM_OWNER_ADDR,
              "the run slots' q flags end below Engram's owner areas on the dealer's tile");

// The run's holder (TT_EP32_KIND_DSV41_PF_HOLD), on the tile that holds the run's keys' table (the
// compressors' `dealer`: their count lines and dsv41_pf_keys, as on the dealer's tile): the tail of index K of its
// `shards` shards from shard `shard`, a shard's `chunks` chunks from its chunk `chunk` (the stream's chunk c is shard
// c mod TT_DSV41_BLOCK_CHIPS's chunk c / TT_DSV41_BLOCK_CHIPS; the tail is the chunks past the whole groups every row
// of the run sees whole: the stream's last partial group and the run's own entries'). It reads the tail's chunks from
// index K in DRAM (TtDsv41PfFill at TT_DSV41_PFH_READS_ADDR, a chunk each, shard by shard in order, their targets the
// chunks from TT_DSV41_PFH_TAIL_ADDR), places each compress job's keys into them as the job is counted
// (dsv41_index_keys_place, the jobs in order) and then counts the job placed in its placed line ({nonce, jobs}): the
// scan's gate, a scanner reads the line and then the chunks its round sees. Once the run's jobs are placed it writes
// the chunks back, each whole.
//
// With `compressors` 0 (a launch's scan) the run's entries are its launch's chains': the chip's landers
// write each job's keys to the table and then flag the job on its line (dsv41_pf_deal_job, the job's nonce:
// TtDsv41PfHubEntries scan), and the holder counts the jobs so flagged, in order (dsv41_pf_hold_flagged_ok: a
// run of whole jobs, a flag line each).
#define TT_DSV41_PFH_MAX_CHUNKS 64u
#define TT_DSV41_PFH_PLACED_ADDR TT_DSV41_PF_DEAL_END_ADDR
#define TT_DSV41_PFH_STATS_ADDR (TT_DSV41_PFH_PLACED_ADDR + 64u)
#define TT_DSV41_PFH_READS_ADDR (TT_DSV41_PFH_STATS_ADDR + 64u)
#define TT_DSV41_PFH_LOW_END (TT_DSV41_PFH_READS_ADDR + TT_DSV41_PFH_MAX_CHUNKS * sizeof(TtDsv41PfFill))
#define TT_DSV41_PFH_TAIL_ADDR ((dsv41_pf_keys(TT_DSV41_PF_MAX_JOBS) + 63u) & ~63u)
// A holder's cycles: the whole, its chunks' reads, placing its jobs, its chunks' writes, and from its start to its
// last job placed.
enum TtDsv41PfHoldStat : uint32_t {
    TT_DSV41_PFH_STAT_ALL,
    TT_DSV41_PFH_STAT_READ,
    TT_DSV41_PFH_STAT_PLACE,
    TT_DSV41_PFH_STAT_WRITE,
    TT_DSV41_PFH_STAT_LAST,
    TT_DSV41_PFH_STATS,
};
struct TtDsv41PfHoldJob {
    uint32_t nonce;
    uint32_t start;
    uint32_t kind;
    uint32_t rows;
    uint32_t position;
    uint32_t ratio;
    uint32_t compressors;
    uint32_t shard;
    uint32_t shards;
    uint32_t chunk;
    uint32_t chunks;
};
// A compress job's new entries at `ratio`: the first, and how many (its rows that complete one).
struct TtDsv41PfJobKeys {
    uint32_t entry, keys;
};
constexpr TtDsv41PfJobKeys dsv41_pf_job_keys(const TtDsv41PfJobRows &rows, uint32_t ratio) {
    return {rows.first / ratio, (rows.first + rows.count) / ratio - rows.first / ratio};
}
// Whether a run of `rows` rows from `position` at `ratio` is one a holder with no compressor counts by its jobs' flags.
constexpr bool dsv41_pf_hold_flagged_ok(uint32_t position, uint32_t rows, uint32_t ratio) {
    return (ratio == 1u || ratio == 2u) && position % TT_DSV41_PF_JOB_ROWS == 0u &&
           dsv41_pf_jobs(position, rows) <= TT_DSV41_PF_DEAL_JOBS;
}
static_assert(TT_EP32_JOB_HEADER_OK(TtDsv41PfHoldJob) && TT_DSV41_PFH_LOW_END <= TT_EP32_PROGRAM_ADDR &&
                  TT_DSV41_PFH_STATS * 4u <= 64u &&
                  TT_DSV41_PFH_TAIL_ADDR + TT_DSV41_PFH_MAX_CHUNKS * TT_DSV41_INDEX_CHUNK_BYTES <= TT_EP32_OUTPUT_END &&
                  dsv41_pf_job_keys(dsv41_pf_job_rows(95001u, 1024u, 0u), 2u).entry == 47500u &&
                  dsv41_pf_job_keys(dsv41_pf_job_rows(95001u, 1024u, 0u), 2u).keys == 2u &&
                  dsv41_pf_job_keys(dsv41_pf_job_rows(95001u, 1024u, 256u), 2u).keys == 0u &&
                  dsv41_pf_job_keys(dsv41_pf_job_rows(95001u, 1024u, 256u), 1u).keys == 1u,
              "a holder's L1 below the program and past the keys' table");
// A launch whose chains run decode's FFN half: their owners' count markers go to every other chip, the
// run's home chip among them, whose hubs' landers write each as decode's do (lander_marker), to dsv41_deal_count on
// the tile at owner_coord[TT_DSV41_DEALER]: there the run's dealer's. No job of that tile holds those lines.
static_assert(TT_DSV41_OWNER_COUNTS_ADDR >= TT_DSV41_PF_DEAL_END_ADDR &&
                  TT_DSV41_OWNER_COUNTS_ADDR >= TT_DSV41_PFH_LOW_END &&
                  TT_DSV41_OWNER_DEAL_STAGE_ADDR <= TT_EP32_PROGRAM_ADDR,
              "decode's owners' markers land past the run's dealer's and holder's low L1 and below the program");

// The chunk's scan: a run's rows against their stream's index K at a selecting
// layer, by decode's scan (TtDsv41ScanJob: its dots, scores and summaries, unchanged) in rounds. A run's rows are cut
// into quads at the multiples of TT_DSV41_PF_JOB_ROWS positions (the compress jobs' rows, dsv41_pf_job_rows: a quad is
// decode's user of that many rows), and a round is some of the run's quads, each a segment of the kernel's job on every
// scanner that holds keys the quad must see. A scanner keeps its block of the stream's keys in L1 for the run's rounds
// (the kernel's ring_groups 0: a segment's groups at its keys_addr), read once from index K's chunks in DRAM
// (TtDsv41PfFill at TT_DSV41_PFS_READS_ADDR; none where the kernel's ring reads a segment's groups, decode's way), so
// only a round's q moves: quad u's q and head weights as the kernel takes them (dsv41_scan_user_bytes: its spans, then
// their weights), host-landed in DRAM on channel u mod 8 (dsv41_pfs_q_dram; in a step they come tile to tile), read
// through the kernel's endpoints into the round's segments' q. A scanner holds one round's scores: the kernel's slots
// are the round's, written over by the next.
//
// The tail: the entries past the stream's whole groups before the run, which are the stream's last
// partial group and the run's own. A shard's tail scanners hold its tail's groups after their key block and scan them
// as segments of their own, a quad's after the round's others (TtDsv41PfScanRound `tails`, as decode scans a user's new
// entries' group): once the holder's placed line counts the round's `gate` jobs (those whose keys the scanner's quads
// of the round see) the scanner reads the tail's chunks from the holder, tile to tile, and scans each quad's tail
// segment under decode's mask (TtDsv41ScanMask, host-laid in the round: row r sees the entries below hi[r], its own
// position's included).
//
// The select is decode's a round (the kernel's staged_addr on: each shard's tau, the exchange, the survivors and the
// top through TT_DSV41_SELECT_THROUGH_TOP, as decode's index bench runs them on one chip), every line of it matched by
// the round's nonce. A round's collects and sends are the tables the round names (its collects_addr and sends_addr:
// the host lays a set for each count of quads a scanner has in a round, since a tail segment's place among the job's
// follows that count). The scanner that holds a row's result (its owner collect: TT_DSV41_PFS_OWNS_ADDR, a word a
// collect, the collect's segment and row or TT_DSV41_PFS_NOT_OWNED) writes the row's TT_DSV41_SELECT_TOP positions, in
// the result's order, into the row's selected tasks in DRAM (dsv41_pf_task_dram: each unit's positions, whole lines)
// once its round's select is done: the selections the rows' launch reads. Where the run's home is another chip of the
// block (TtDsv41PfScanJob top_home) the tasks are that chip's: the scanner sends the tops it owns there instead, as top
// pieces (TtDsv41PfTopHeader, TT_DSV41_PF_TOP_ROWS rows each in its collects' order, a round's pieces numbered from
// its `tops`) through its chip's pumps as decode's members send their positions pieces, from its sender's descriptor
// (below), and the home chip's landers write the tasks.
//
// A scanner's L1. Below the program: the kernel's job (host-laid; the scanner sets its segments, collects, sends and
// nonce a round: tt_nonce_add of the job's nonce and the round), its cycles, the select's ready line (at one address
// on every scanner: a sender reads its collector's), its collects' rows, the holder's placed line as it reads it, its
// key block's reads, a round's q, its sender's descriptor (a TtDsv41MoeJob as decode's senders
// take one, host-laid: of it they read the chip, its place and its block's chips, its pumps, and for the tau lines its
// users and router tiles), the tops' producer's lines and stages, and last its rounds (TtDsv41PfScanRound: a round's
// segments as the kernel takes them, its quads' then their tails', and the tails' masks). From TT_EP32_INPUT_ADDR: its
// key block, then the kernel's areas as the host lays them.
//
// A step scanner's rounds are TT_DSV41_PFS_MAX_ROUNDS at most: its low run is lent from their end
// (TT_DSV41_PFS_LOW_END). A launch's scanner runs no MoE job and its table runs on over that run, to
// TT_DSV41_PFS_LAUNCH_ROUNDS: a step's quads, a quad a round, as a shard cut in a key block a scanner scans them.
#define TT_DSV41_PFS_SEGMENTS 4u
#define TT_DSV41_PFS_MAX_ROUNDS 64u
#define TT_DSV41_PFS_LAUNCH_ROUNDS (TT_DSV41_PF_Q_ROWS / TT_DSV41_PF_JOB_ROWS)
// A key block's reads at most, a chunk each: the groups of a shard's block of the model's positions at ratio 1, the
// shard cut a block a scanner (dsv41_pfs_key_blocks).
#define TT_DSV41_PFS_MAX_READS 276u
#define TT_DSV41_PFS_Q_BYTES dsv41_scan_user_bytes(TT_DSV41_PF_JOB_ROWS)
// A scanner's round: its `quads` quads of the run, each a segment of its key block (`bases`: the quads' count, or 0
// where the scanner holds no whole group) and one of the tail (`tails`: likewise), the bases first. In the step (a
// TtDsv41PfScanJob `step`) a shard's sender's round has the block users no chip scans in it (`unscanned`, bits by
// block user as TtDsv41StepScan's) and the count of its shard's scanners with a collect in it (`acks`, the first of
// its collectors' table).
struct TtDsv41PfScanRound {
    uint32_t quads;
    uint16_t quad[TT_DSV41_PFS_SEGMENTS];
    uint16_t collects;
    uint16_t tops;
    uint16_t bases;
    uint16_t tails;
    uint32_t gate;
    uint32_t sends_addr;
    uint32_t collects_addr;
    uint32_t unscanned[2];
    uint32_t acks;
    uint32_t reserved;
    TtDsv41ScanSegment segment[2u * TT_DSV41_PFS_SEGMENTS];
    TtDsv41ScanMask mask[TT_DSV41_PFS_SEGMENTS];
};
#define TT_DSV41_PFS_KERNEL_ADDR TT_DSV41_IMAGE_END
#define TT_DSV41_PFS_STATS_ADDR (TT_DSV41_PFS_KERNEL_ADDR + 256u)
#define TT_DSV41_PFS_READY_ADDR (TT_DSV41_PFS_STATS_ADDR + 64u)
#define TT_DSV41_PFS_OWNS_ADDR (TT_DSV41_PFS_READY_ADDR + 16u)
#define TT_DSV41_PFS_PLACED_ADDR (TT_DSV41_PFS_STATS_ADDR + 112u)
#define TT_DSV41_PFS_NOT_OWNED 0xFFFFFFFFu
constexpr uint32_t dsv41_pfs_own(uint32_t segment, uint32_t row) {
    return segment << 8 | row;
}
#define TT_DSV41_PFS_READS_ADDR (TT_DSV41_PFS_STATS_ADDR + 128u)
#define TT_DSV41_PFS_Q_ADDR ((TT_DSV41_PFS_READS_ADDR + TT_DSV41_PFS_MAX_READS * sizeof(TtDsv41PfFill) + 63u) & ~63u)
#define TT_DSV41_PFS_SENDER_ADDR (TT_DSV41_PFS_Q_ADDR + TT_DSV41_PFS_SEGMENTS * TT_DSV41_PFS_Q_BYTES)
#define TT_DSV41_PFS_TOP_LINES_ADDR (TT_DSV41_PFS_SENDER_ADDR + uint32_t(sizeof(TtDsv41MoeJob)))
#define TT_DSV41_PFS_TOP_STAGES_ADDR (TT_DSV41_PFS_TOP_LINES_ADDR + TT_EP32_PUMP_NEXT * 32u)
// A scanner's top pieces of a round at most: its collects' rows, were it to own them all.
#define TT_DSV41_PFS_TOP_PIECES ((TT_DSV41_SELECT_COLLECTS + TT_DSV41_PF_TOP_ROWS - 1u) / TT_DSV41_PF_TOP_ROWS)
// A step scanner's descriptor as decode's senders take one (TtDsv41StepScan; its `job` is then the kernel's job).
#define TT_DSV41_PFS_STEP_ADDR                                                                                         \
    ((TT_DSV41_PFS_TOP_STAGES_ADDR + TT_DSV41_PFS_TOP_PIECES * TT_DSV41_PIECE_STAGE_BYTES + 15u) & ~15u)
#define TT_DSV41_PFS_ROUNDS_ADDR ((TT_DSV41_PFS_STEP_ADDR + uint32_t(sizeof(TtDsv41StepScan)) + 15u) & ~15u)
constexpr uint32_t dsv41_pfs_rounds_end(uint32_t rounds) {
    return (TT_DSV41_PFS_ROUNDS_ADDR + rounds * uint32_t(sizeof(TtDsv41PfScanRound)) + 63u) & ~63u;
}
#define TT_DSV41_PFS_LOW_END dsv41_pfs_rounds_end(TT_DSV41_PFS_MAX_ROUNDS)
#define TT_DSV41_PFS_KEYS_ADDR TT_EP32_INPUT_ADDR
constexpr uint32_t dsv41_pfs_q(uint32_t segment) {
    return TT_DSV41_PFS_Q_ADDR + segment * TT_DSV41_PFS_Q_BYTES;
}
// Quad u's q and weights in DRAM, the run's first at `first`.
constexpr uint32_t dsv41_pfs_q_dram(uint32_t first, uint32_t quad) {
    return first + quad / TT_BH_DRAM_CHANNELS * TT_DSV41_PFS_Q_BYTES;
}
// A scanner's cycles: the whole, its key block's reads, then over its rounds: their q's gates and reads, the kernel's
// job (its scan and its select), of that its dots and scores (the tails' included), its rows' results' writes, and of
// the kernel's job its waits at the gate and its reads of the tail's chunks. Then its chunk collects' exact tau_s over
// its rounds, reading and on the SFPU, as the kernel counts them (its times' sixteenth word: 64 cycles a count).
enum TtDsv41PfScanStat : uint32_t {
    TT_DSV41_PFS_STAT_ALL,
    TT_DSV41_PFS_STAT_KEYS,
    TT_DSV41_PFS_STAT_Q,
    TT_DSV41_PFS_STAT_SCAN,
    TT_DSV41_PFS_STAT_DOTS,
    TT_DSV41_PFS_STAT_OUT,
    TT_DSV41_PFS_STAT_GATE,
    TT_DSV41_PFS_STAT_TAIL,
    TT_DSV41_PFS_STAT_EXACT_READ,
    TT_DSV41_PFS_STAT_EXACT_KTH,
    TT_DSV41_PFS_STAT_SORT, // Of its results' writes: a launch's scan's tops put in order (pf_top_sort).
    TT_DSV41_PFS_STATS,
};
// A scanner's job (TT_EP32_KIND_DSV41_PF_SCAN): its `rounds` rounds in turn, its key block by key_reads reads first,
// the quads' q from q_dram; the run is `rows` rows from `position`, whose tasks take the results it owns from row
// `scanned` on (the rows before it select every entry they see: their tasks are the control plane's, and a result of
// one, where its quad is scanned for its later rows, is dropped). A tail scanner's shard's tail lies at holder_tail on
// the tile `holder`. The tasks are the chip's at block place top_home, by top pieces, or with TT_DSV41_BLOCK_CHIPS
// there the scanner's own chip's, which it writes (the leaf alone).
//
// With `step` (TT_DSV41_PFS_STEP) the scanner is one of a block's 7 scanning chips' and its round is
// decode's step-mode round: its kernel's job the TtDsv41StepScan's at TT_DSV41_PFS_STEP_ADDR (host-laid, its select
// through the collect), its shard's place that of its sender's descriptor (the doubled chip's second shard's the home
// chip's), its collects' tau lines, swap lines and emit runs sent by decode's senders unchanged (a scanner with a
// send_addr is its shard's sender), and a home collect's top, kept in its result, sent to top_home as the leaf's. With
// TT_DSV41_PFS_STEP_TWIN a sender also writes its shard's tau and swap lines to its own chip's router tile of its
// place, where the chip's other shard's sender and collects read them as a landed piece's (the doubled chip's two).
//
// With `sets` (a launch's scan) the run is a walk's steps from `position`, step_rows rows each, and the
// rounds are the steps' in turn, step_rounds each: a step's rounds run once a selecting set of the launch, a set
// after another, under the nonce's counts in that order, its quads' q a set from q_dram + set * set_q, its tops to
// top_home with the step and set (TtDsv41PfTopHeader selection: a row its step's, its top sorted) on the set's flag
// lines (dsv41_pf_top_lines). `set_first` is the scan's first set's count among the launch's selecting sets (from the
// run job's select_layer) in a launch of one step whose sources before the scanner's are other chips' (a laid
// state's, a chip a source): the set's slot of the selections' range, its rounds' nonces and its flag lines go by
// it, and set_pieces is every chip's. 0 sets: every round once, the leaf's and scan8's. Its quads' q
// are then the launch's chains' (below, TtDsv41PfIndexHeader): a round reads them once every index piece of its
// quads' halves is flagged with the layer of its turn's set, set_layer the layer's count among a step's nonces (the
// hubs' table's `first` and the set's pass).
#define TT_DSV41_PFS_STEP 1u
#define TT_DSV41_PFS_STEP_TWIN 2u
struct TtDsv41PfScanJob {
    uint32_t nonce;
    uint32_t start;
    uint32_t kind;
    uint32_t rounds;
    uint32_t key_reads;
    uint32_t q_dram;
    uint32_t position;
    uint32_t rows;
    uint32_t holder;
    uint32_t holder_tail;
    uint32_t scanned;
    uint32_t top_home;
    uint32_t step;
    uint32_t sets;
    uint32_t step_rounds;
    uint32_t step_rows;
    uint32_t set_q;
    uint32_t set_pieces;
    uint32_t set_layer[TT_DSV41_PF_SELECTION_SETS];
    uint32_t set_first;
};
// A scanner's job's passes over its rounds: `sets` passes of `rounds` rounds from each multiple of them.
struct TtDsv41PfScanPasses {
    uint32_t sets, rounds;
};
constexpr TtDsv41PfScanPasses dsv41_pfs_passes(uint32_t sets, uint32_t rounds, uint32_t step_rounds) {
    return sets ? TtDsv41PfScanPasses{sets, step_rounds} : TtDsv41PfScanPasses{1u, rounds};
}
// Whether `rounds` rounds are whole steps' of step_rounds each, as many as the selections' range holds.
constexpr bool dsv41_pfs_steps_ok(uint32_t rounds, uint32_t step_rounds) {
    for (uint32_t steps = 1; steps <= TT_DSV41_PF_SELECTION_STEPS; ++steps) {
        if (rounds == steps * step_rounds) {
            return step_rounds != 0u;
        }
    }
    return false;
}
constexpr bool dsv41_pfs_sets_ok(const TtDsv41PfScanJob &job) {
    return job.sets == 0u ? (job.step_rounds | job.step_rows | job.set_q | job.set_pieces | job.set_first) == 0u
                          : job.sets <= TT_DSV41_PF_SELECTION_SETS && dsv41_pfs_steps_ok(job.rounds, job.step_rounds) &&
                                job.step_rows != 0u && job.step_rows <= TT_DSV41_PF_Q_ROWS && job.set_q % 64u == 0u &&
                                dsv41_pf_top_lines_ok(job.set_first + job.sets, job.set_pieces) &&
                                (job.set_first == 0u || (job.rounds == job.step_rounds &&
                                                         job.set_first + job.sets <= TT_DSV41_PF_SELECTION_SLOTS)) &&
                                job.top_home < TT_DSV41_BLOCK_CHIPS && job.step == 0u;
}
// The step and selecting set a top piece's `selection` names (TtDsv41PfTopHeader; not 0), and whether the
// selections' range holds them.
constexpr uint32_t dsv41_pf_top_step(uint32_t selection) {
    return (selection - 1u) / TT_DSV41_PF_SELECTION_SETS;
}
constexpr uint32_t dsv41_pf_top_set(uint32_t selection) {
    return (selection - 1u) % TT_DSV41_PF_SELECTION_SETS;
}
constexpr bool dsv41_pf_top_selection_ok(uint32_t selection) {
    return selection <= TT_DSV41_PF_SELECTION_STEPS * TT_DSV41_PF_SELECTION_SETS;
}
// Whether each selected unit's positions of a result are whole lines of a task and of the result.
constexpr bool dsv41_pfs_result_lines() {
    for (uint32_t u = 1u; u < TT_DSV41_ROW_UNITS; ++u) {
        if (dsv41_unit_first(u) * 4u % 64u || dsv41_unit_keys(TT_DSV41_PF_ROW_KEYS, u) * 4u % 64u ||
            dsv41_unit_keys(TT_DSV41_PF_ROW_KEYS, u) > TT_DSV41_PF_UNIT_KEYS) {
            return false;
        }
    }
    return dsv41_unit_first(1u) == 0u && TT_DSV41_PF_ROW_KEYS == TT_DSV41_SELECT_TOP;
}
static_assert(TT_EP32_JOB_HEADER_OK(TtDsv41PfScanJob) && sizeof(TtDsv41ScanJob) <= 256u &&
                  sizeof(TtDsv41PfScanRound) % 16u == 0u &&
                  __builtin_offsetof(TtDsv41PfScanRound, segment) % 16u == 0u &&
                  __builtin_offsetof(TtDsv41PfScanRound, mask) % 16u == 0u &&
                  TT_DSV41_PF_JOB_ROWS <= TT_DSV41_MAX_USER_ROWS && TT_DSV41_PFS_ROUNDS_ADDR % 16u == 0u &&
                  TT_DSV41_PFS_STATS * 4u <= 64u && dsv41_pfs_result_lines() &&
                  TT_DSV41_PFS_OWNS_ADDR + TT_DSV41_SELECT_COLLECTS * 4u <= TT_DSV41_PFS_PLACED_ADDR &&
                  TT_DSV41_PFS_PLACED_ADDR + 16u <= TT_DSV41_PFS_READS_ADDR && TT_DSV41_PFS_Q_BYTES % 64u == 0u &&
                  TT_DSV41_PFS_Q_BYTES <= TT_NOC_MAX_BULK_BYTES && TT_DSV41_PFS_LOW_END <= TT_EP32_PROGRAM_ADDR &&
                  TT_DSV41_PFS_MAX_ROUNDS <= TT_DSV41_PFS_LAUNCH_ROUNDS &&
                  dsv41_pfs_rounds_end(TT_DSV41_PFS_LAUNCH_ROUNDS) <= TT_EP32_PROGRAM_ADDR &&
                  TT_DSV41_PFS_KEYS_ADDR % 64u == 0u && TT_DSV41_INDEX_CHUNK_BYTES % 64u == 0u &&
                  TT_DSV41_PFS_SENDER_ADDR % 16u == 0u && TT_DSV41_SELECT_RESULT_BYTES >= TT_DSV41_PF_TOP_BYTES &&
                  TT_DSV41_SELECT_HOME_TOP_BYTES >= TT_DSV41_PF_TOP_BYTES &&
                  TT_DSV41_PFS_LAUNCH_ROUNDS * TT_DSV41_PFS_TOP_PIECES <= 0x10000u,
              "a scanner's L1 below the program, the kernel's segments and masks 16 B aligned, its DRAM reads' targets "
              "64 B aligned, a quad's q a read, a result's units whole lines, a result's top a piece's run");

// A shard's scanners on a chip that stands for its block's shards (the leaf's and a launch's scan: an eighth of the
// chip's members), and the key blocks they are cut in for a stream of `groups` whole groups a shard: the fewest of
// dsv41_pfs_cuts whose block's reads a scanner holds, the q blocks the rest, so a longer stream has more rounds a
// step and a short one's cut does not move. 0: a stream past the last cut's reads.
#define TT_DSV41_PFS_SHARD_SCANNERS (TT_DSV41_PF_CACHE_TILES / TT_DSV41_BLOCK_CHIPS)
constexpr uint32_t dsv41_pfs_cuts[] = {3u, 5u, TT_DSV41_PFS_SHARD_SCANNERS};
constexpr uint32_t dsv41_pfs_stream_groups(uint32_t entries) {
    return entries / (TT_DSV41_BLOCK_CHIPS * 2u * TT_DSV41_INDEX_CHUNK_KEYS);
}
constexpr uint32_t dsv41_pfs_key_blocks(uint32_t groups) {
    for (uint32_t blocks : dsv41_pfs_cuts) {
        if (2u * ((groups + blocks - 1u) / blocks) <= TT_DSV41_PFS_MAX_READS) {
            return blocks;
        }
    }
    return 0u;
}
// The quads a q block a selecting run's round holds at most on a stream of `groups` whole groups a shard cut in
// `key_blocks`: a scanner holds TT_DSV41_SELECT_COLLECTS collects, and a round's rows' are those of its shard's
// scanners of the q block with a segment (dsv41_pfs_busy_blocks: the key blocks with a whole group, or with none the
// tail's alone).
constexpr uint32_t dsv41_pfs_busy_blocks(uint32_t groups, uint32_t key_blocks) {
    return groups == 0u ? 1u : groups < key_blocks ? groups : key_blocks;
}
constexpr uint32_t dsv41_pfs_round_segments(uint32_t groups, uint32_t key_blocks) {
    const uint32_t held = TT_DSV41_SELECT_COLLECTS * dsv41_pfs_busy_blocks(groups, key_blocks) / TT_DSV41_PF_JOB_ROWS;
    return held < TT_DSV41_PFS_SEGMENTS ? held : TT_DSV41_PFS_SEGMENTS;
}
static_assert(TT_DSV41_PFS_SHARD_SCANNERS % 3u == 0u && TT_DSV41_PFS_SHARD_SCANNERS % 5u == 0u &&
                  dsv41_pfs_key_blocks(dsv41_pfs_stream_groups(196608u)) == 3u &&
                  dsv41_pfs_key_blocks(dsv41_pfs_stream_groups(262144u)) == 5u &&
                  dsv41_pfs_key_blocks(dsv41_pfs_stream_groups(524288u)) == TT_DSV41_PFS_SHARD_SCANNERS &&
                  dsv41_pfs_key_blocks(dsv41_pfs_stream_groups((1u << 20) - TT_DSV41_PF_JOB_ROWS)) ==
                      TT_DSV41_PFS_SHARD_SCANNERS &&
                  dsv41_pfs_key_blocks(dsv41_pfs_stream_groups(1u << 20) + TT_DSV41_PFS_SHARD_SCANNERS * 10u) == 0u,
              "a shard's cuts whole q blocks, today's through 196,608 entries, a block a scanner at the model's "
              "positions, none past the last cut's reads");

// A launch's scan's index q and weights. At an index layer from the schedule's
// candidate on, a chain's index q jobs and its weights' job run as decode's and each sends its half's piece (decode's
// TT_DSV41_PIECE_INDEX_Q and TT_DSV41_PIECE_INDEX_W, their bytes unchanged) once, on the grid's routes, to the launch's
// scanning chip (TtDsv41PfChainLine scan) under this header: the piece as decode numbers it (an index q job's by its
// half and job, the weights' by its half), its half's first run row and how many of the half's rows are rows. A
// user of the piece is a quad of the stream's rows. A hub's lander there writes each quad's part straight into the
// quad's slot of the layer's selecting set's q in the chip's DRAM (dsv41_pf_scan_q_dram: a set after another from the
// rows' region's start on every channel), in the kernel's placed lay: an index q piece's exponents and its datums
// (dsv41_scan_q_exp_at and dsv41_scan_q_datums_at of the place's pairs, as decode's scanners place them), a weights
// piece's rows' heads BF16, each row's in its 16 B line of the quad's weights (dsv41_index_w_at; the line's other
// half and the lines no place writes are zero, as the host leaves the slots before a launch). Once they are
// acknowledged it flags the piece on the chip's holder's tile (TT_DSV41_PF_SCAN_HOLDER): the piece's layer to the
// line of its half of the step (TT_DSV41_SHARED_TILE_ROWS rows), its place and its piece of the half
// (dsv41_pf_index_flag: an index q job's, or last the weights'). A scanner's round waits for every line of its quads'
// halves (TtDsv41PfScanJob set_layer) and then reads their slots.
struct TtDsv41PfIndexHeader {
    uint32_t nonce;
    uint32_t place;
    uint32_t row;
    uint32_t piece;
    uint32_t rows;
    uint32_t reserved[3];
};
#define TT_DSV41_PF_INDEX_PIECES (TT_DSV41_INDEX_Q_JOBS + 1u)
#define TT_DSV41_PF_INDEX_HALVES (TT_DSV41_PF_Q_ROWS / TT_DSV41_SHARED_TILE_ROWS)
#define TT_DSV41_PF_INDEX_HALF_BYTES (TT_DSV41_BLOCK_CHIPS * TT_DSV41_PF_INDEX_PIECES * 16u)
#define TT_DSV41_PFH_INDEX_FLAGS_ADDR ((uint32_t(TT_DSV41_PFH_LOW_END) + 63u) & ~63u)
constexpr uint32_t dsv41_pf_index_flag(uint32_t half, uint32_t place, uint32_t piece) {
    return TT_DSV41_PFH_INDEX_FLAGS_ADDR + half * TT_DSV41_PF_INDEX_HALF_BYTES +
           (place * TT_DSV41_PF_INDEX_PIECES + piece) * 16u;
}
constexpr uint32_t dsv41_pf_scan_set_q =
    dsv41_pfs_q_dram(0u, TT_DSV41_PF_Q_ROWS / TT_DSV41_PF_JOB_ROWS + TT_BH_DRAM_CHANNELS - 1u);
constexpr uint32_t dsv41_pf_scan_q_dram(uint32_t set, uint32_t quad) {
    return dsv41_pfs_q_dram(TT_DSV41_ROWS_DRAM_ADDR + set * dsv41_pf_scan_set_q, quad);
}
// Whether a quad's index pieces leave a land ring as whole 16 B lines at their slot's offsets: a place's pairs of an
// index q job one line of exponents in one span, and each row's heads of a place half a line of the weights.
constexpr bool dsv41_pf_index_lines() {
    constexpr uint32_t rows = TT_DSV41_PF_JOB_ROWS, pairs = dsv41_index_chip_pairs(rows);
    for (uint32_t i = 0; i < TT_DSV41_BLOCK_CHIPS * TT_DSV41_INDEX_Q_JOBS; ++i) {
        const uint32_t p = i / TT_DSV41_INDEX_Q_JOBS, c = i % TT_DSV41_INDEX_Q_JOBS;
        if (dsv41_index_q_run_pairs(rows, p, 1u) || dsv41_scan_q_exp_at(p * pairs, c) % 16u ||
            dsv41_scan_q_datums_at(p * pairs, c) % 16u) {
            return false;
        }
    }
    for (uint32_t i = 0; i < TT_DSV41_BLOCK_CHIPS * rows; ++i) {
        if (dsv41_index_w_at(rows, i / rows * TT_DSV41_INDEX_CHIP_HEADS, i % rows) % 4u) {
            return false;
        }
    }
    return pairs == 16u && dsv41_index_piece_datums_at(rows) == pairs &&
           dsv41_index_piece_bytes(rows) == pairs * (1u + TT_MVMUL_TILE_DIM / 2u) &&
           dsv41_index_w_user_bytes(rows) == rows * 16u && TT_DSV41_INDEX_CHIP_HEADS == 4u;
}
static_assert(sizeof(TtDsv41PfIndexHeader) == 32u && dsv41_pf_index_lines() &&
                  TT_DSV41_SHARED_TILE_ROWS % TT_DSV41_PF_JOB_ROWS == 0u &&
                  TT_DSV41_SHARED_TILE_ROWS / TT_DSV41_PF_JOB_ROWS * dsv41_index_piece_bytes(TT_DSV41_PF_JOB_ROWS) <=
                      TT_DSV41_PIECE_HEADER_AT &&
                  dsv41_pf_index_flag(TT_DSV41_PF_INDEX_HALVES, 0u, 0u) <= TT_DSV41_OWNER_COUNTS_ADDR &&
                  TT_DSV41_PF_INDEX_HALF_BYTES <= TT_DSV41_PFS_Q_BYTES && dsv41_pf_scan_set_q % 64u == 0u &&
                  dsv41_pf_scan_q_dram(TT_DSV41_PF_SELECTION_SETS, 0u) <= TT_DSV41_PF_SELECTIONS_DRAM_ADDR,
              "an index piece's users in a land slot, its flags' lines on the holder's tile below decode's owners' "
              "markers, a half's lines a read into a scanner's q, the sets' q below the selections' range");

// The scan in the step. There a scanner is a member of a chip
// of the block that homes no run. It runs decode's MoE job too, so its scan lies in three regions of decode's member
// map, lent for an index layer's scan: the window area (the dense jobs' areas, which the layer's window has left),
// then the low run of the member's ring from the scanner's low tables on (they lie in it), then the high run. A part
// lies whole in the first of them it fits, so a run of the ring is lent only to a scan whose parts need it. The scan
// owns a lent run from its first key read to its last round: the member's ring holds no strip there, live or in
// flight, and reads none (decode's ring reads ahead under its scan: the hold and its check are to do).
enum TtDsv41PfsRegion : uint32_t {
    TT_DSV41_PFS_WINDOW,
    TT_DSV41_PFS_LOW_RING,
    TT_DSV41_PFS_HIGH_RING,
    TT_DSV41_PFS_REGIONS,
};
constexpr uint32_t dsv41_pfs_region_addr[TT_DSV41_PFS_REGIONS] = {TT_DSV41_MOE_WINDOW_ADDR, TT_DSV41_PFS_LOW_END,
                                                                  TT_DSV41_MOE_HC_END};
constexpr uint32_t dsv41_pfs_region_end[TT_DSV41_PFS_REGIONS] = {TT_DSV41_MOE_WINDOW_END, TT_EP32_PROGRAM_ADDR,
                                                                 TT_EP32_OUTPUT_END};
// A cell is a scanner's shape in the step: a (key block, q block) of its chip, which holds its share of the stream's
// index K (chunk c on the block's (c mod TT_DSV41_PFS_CELL_CHIPS)'th chip that is not the run's home) in
// TT_DSV41_PFS_KEY_BLOCKS key blocks. Its parts, in the order they are placed: its key block's `groups` whole groups;
// a round's slots, `quads` segments of them; where it scans its shard's tail, the tail's `tail_groups` groups and
// their slots; the select's areas of a scanner (its staged keys, tau lines, pools, row lines and scratch, the k-th's
// area and a shape's sends); the kernel's D; and where it collects, its `collects` collects, each with its sources'
// slots (the shard's `blocks` key blocks' and its tail's, of `shard_tail` groups), exchange, region and result, a
// shape's tables, and its chunk collects' read area. `shapes`: the sets of tables it holds (TtDsv41PfScanRound). A
// scanner collects or scans the tail, not both. The block's 8 shards lie on its 7 scanning chips: one chip is two
// shards, TT_DSV41_PFS_KEY_BLOCKS / 2 key blocks each (which chip is a table's entry).
#define TT_DSV41_PFS_CELL_CHIPS (TT_DSV41_BLOCK_CHIPS - 1u)
#define TT_DSV41_PFS_KEY_BLOCKS 8u
// A scanner's most collects of a shard of `blocks` key blocks: the kernel's select takes TT_DSV41_SELECT_SOURCES
// sources a member (its TRISC0's tables), and a collect's are its shard's key blocks' and the tail's.
constexpr uint32_t dsv41_pfs_collects(uint32_t blocks) {
    const uint32_t most = TT_DSV41_SELECT_SOURCES / (blocks + 1u);
    return most < TT_DSV41_SELECT_COLLECTS ? most : TT_DSV41_SELECT_COLLECTS;
}
enum TtDsv41PfsPart : uint32_t {
    TT_DSV41_PFS_PART_KEYS,
    TT_DSV41_PFS_PART_SLOTS,
    TT_DSV41_PFS_PART_TAIL_KEYS,
    TT_DSV41_PFS_PART_TAIL_SLOTS,
    TT_DSV41_PFS_PART_SELECT,
    TT_DSV41_PFS_PART_D,
    TT_DSV41_PFS_PART_COLLECTS,
    TT_DSV41_PFS_PARTS,
};
struct Dsv41PfsCell {
    uint32_t groups, tail_groups, quads, collects, blocks, shard_tail, key_kind, shapes;
};
constexpr bool dsv41_pfs_cell_ok(const Dsv41PfsCell &c) {
    return c.groups + c.tail_groups != 0u && c.quads != 0u && c.quads <= TT_DSV41_PFS_SEGMENTS &&
           c.collects <= TT_DSV41_SELECT_COLLECTS && (c.collects == 0u || c.tail_groups == 0u) &&
           c.tail_groups <= c.shard_tail && c.blocks != 0u &&
           c.collects * (c.blocks + (c.shard_tail ? 1u : 0u)) <= TT_DSV41_SELECT_SOURCES &&
           c.key_kind <= TT_DSV41_SELECT_KEYS_ENTRIES && c.shapes != 0u;
}
constexpr uint32_t dsv41_pfs_lines(uint32_t bytes, uint32_t line) {
    return (bytes + line - 1u) / line * line;
}
// A collect's bytes: its sources' slots and count lines, its exchange, peers and tau lines, its region's survivors
// and flag lines, a row's result (an owner's), and its sources' table a shape.
constexpr uint32_t dsv41_pfs_collect_bytes(const Dsv41PfsCell &c) {
    const uint32_t sources = c.blocks + (c.shard_tail ? 1u : 0u),
                   pairs = c.blocks * dsv41_select_pairs(c.groups) + dsv41_select_pairs(c.shard_tail);
    return dsv41_select_slot_bytes(c.key_kind, false) * pairs + 16u * sources + TT_DSV41_SELECT_EXCHANGE_BYTES +
           2u * TT_DSV41_BLOCK_CHIPS * uint32_t(sizeof(TtDsv41SelectPeer)) + 8u * TT_DSV41_SELECT_SHARD_SURVIVORS +
           16u * sources + dsv41_pfs_lines(TT_DSV41_SELECT_RESULT_BYTES, 64u) +
           c.shapes * dsv41_pfs_lines(sources * uint32_t(sizeof(TtDsv41SelectSource)), 16u);
}
// A collecting scanner's read area for its chunk collects' exact tau_s (dsv41_select_exact), where the step's swap
// lines lie; collects of entries' keys read nothing.
constexpr uint32_t dsv41_pfs_read_bytes(const Dsv41PfsCell &c) {
    return c.collects && c.key_kind != TT_DSV41_SELECT_KEYS_ENTRIES ? dsv41_select_swap_area_bytes(c.collects, false)
                                                                    : 0u;
}
constexpr uint32_t dsv41_pfs_part_bytes(const Dsv41PfsCell &c, uint32_t part) {
    const uint32_t kept = TT_DSV41_PF_JOB_ROWS, slot = dsv41_scan_slot_bytes(kept, false), rows = c.quads * kept,
                   kinds = (c.groups ? 1u : 0u) + (c.tail_groups ? 1u : 0u), items = rows * kinds,
                   pairs = c.quads * (dsv41_select_pairs(c.groups) + dsv41_select_pairs(c.tail_groups)),
                   pool = dsv41_select_pool_room(TT_DSV41_SELECT_SHARD_SURVIVORS * rows);
    switch (part) {
        case TT_DSV41_PFS_PART_KEYS:
            return c.groups * TT_DSV41_SCAN_GROUP_BYTES;
        case TT_DSV41_PFS_PART_SLOTS:
            return c.quads * c.groups * slot;
        case TT_DSV41_PFS_PART_TAIL_KEYS:
            return c.tail_groups * TT_DSV41_SCAN_GROUP_BYTES;
        case TT_DSV41_PFS_PART_TAIL_SLOTS:
            return c.quads * c.tail_groups * slot;
        case TT_DSV41_PFS_PART_SELECT:
            return TT_DSV41_SELECT_LINES + pairs * kept * dsv41_select_staged_bytes(c.key_kind, false) + 16u * items +
                   dsv41_select_pool_bytes(pool) + items * TT_DSV41_SELECT_ROW_LINES_BYTES +
                   TT_DSV41_SELECT_SCRATCH_BYTES + dsv41_pfs_lines(TT_DSV41_SELECT_KTH_BYTES, 16u) + 16u +
                   TT_DSV41_SELECT_LINES_IN_AT + 16u +
                   c.shapes * dsv41_pfs_lines(items * uint32_t(sizeof(TtDsv41SelectSend)), 16u);
        case TT_DSV41_PFS_PART_D:
            return 2u * dsv41_index_q_spans(kept) * TT_DSV41_SCAN_D_SPAN_BYTES + 64u;
        case TT_DSV41_PFS_PART_COLLECTS:
            return c.collects * dsv41_pfs_collect_bytes(c) + dsv41_pfs_read_bytes(c) +
                   (c.collects ? c.shapes * dsv41_pfs_lines(c.collects * uint32_t(sizeof(TtDsv41ScanCollect)), 16u)
                               : 0u);
    }
    return 0u;
}
// A cell's parts' addresses (0: a part of no bytes, or one that fits no region: `fits`) and the bytes it takes of each
// region. A part starts a 64 B line, as a DRAM read's target must.
struct Dsv41PfsLay {
    uint32_t addr[TT_DSV41_PFS_PARTS];
    uint32_t use[TT_DSV41_PFS_REGIONS];
    bool fits;
};
constexpr Dsv41PfsLay dsv41_pfs_cell_lay(const Dsv41PfsCell &c) {
    Dsv41PfsLay lay = {{}, {}, dsv41_pfs_cell_ok(c)};
    for (uint32_t part = 0; part < TT_DSV41_PFS_PARTS; ++part) {
        const uint32_t bytes = dsv41_pfs_lines(dsv41_pfs_part_bytes(c, part), 64u);
        uint32_t region = 0;
        while (region < TT_DSV41_PFS_REGIONS &&
               dsv41_pfs_region_addr[region] + lay.use[region] + bytes > dsv41_pfs_region_end[region]) {
            ++region;
        }
        if (bytes == 0u) {
            continue;
        }
        if (region == TT_DSV41_PFS_REGIONS) {
            lay.fits = false;
            continue;
        }
        lay.addr[part] = dsv41_pfs_region_addr[region] + lay.use[region];
        lay.use[region] += bytes;
    }
    return lay;
}
// The cell of a stream of `entries` keys before the run, a round of `quads` quads: every key block its share of the
// chip's whole groups; the keys' kind prefill's rule (the entries' scores under TT_DSV41_SELECT_CHUNK_GROUPS whole
// groups a shard, else the chunks' as dsv41_select_seconds has them). `tail`: the shard's tail's scanner, of
// `shard_tail` groups; `collects`: its collects, of a shard of `blocks` key blocks.
constexpr Dsv41PfsCell dsv41_pfs_cell_of(uint32_t entries, uint32_t quads, bool tail, uint32_t collects,
                                         uint32_t blocks, uint32_t shard_tail, uint32_t shapes) {
    const uint32_t group_keys = 2u * TT_DSV41_INDEX_CHUNK_KEYS,
                   chip = (entries / group_keys + TT_DSV41_PFS_CELL_CHIPS - 1u) / TT_DSV41_PFS_CELL_CHIPS,
                   groups = (chip + TT_DSV41_PFS_KEY_BLOCKS - 1u) / TT_DSV41_PFS_KEY_BLOCKS;
    const uint32_t kind = chip < TT_DSV41_SELECT_CHUNK_GROUPS ? TT_DSV41_SELECT_KEYS_ENTRIES
                          : dsv41_select_seconds(chip)        ? TT_DSV41_SELECT_KEYS_SECONDS
                                                              : TT_DSV41_SELECT_KEYS_MAXIMA;
    return {groups, tail ? shard_tail : 0u, quads, collects, blocks, shard_tail, kind, shapes};
}
// What the asserts below take: a run's tail is 3 groups a shard at most, a round is 4 quads a q block, a
// collecting scanner holds its shard's most collects (dsv41_pfs_collects: a chip that is one shard, or `half` of the
// chip that is two), and a scanner holds 4 shapes' tables.
#define TT_DSV41_PFS_TAIL_GROUPS 3u
constexpr Dsv41PfsLay dsv41_pfs_lay_of(uint32_t entries, bool tail, bool collects, bool half = false) {
    const uint32_t blocks = TT_DSV41_PFS_KEY_BLOCKS / (half ? 2u : 1u);
    return dsv41_pfs_cell_lay(dsv41_pfs_cell_of(entries, TT_DSV41_PFS_SEGMENTS, tail,
                                                collects ? dsv41_pfs_collects(blocks) : 0u, blocks,
                                                TT_DSV41_PFS_TAIL_GROUPS, 4u));
}
constexpr uint32_t dsv41_pfs_room(const Dsv41PfsLay &lay, uint32_t region) {
    return dsv41_pfs_region_end[region] - dsv41_pfs_region_addr[region] - lay.use[region];
}
// Under the 64-row unit's map the low tables and the low run lie in a gatherer's half rows: a scanner there gathers
// no half (the host refuses one that does).
#if !defined(TT_FW_UNIT_ROWS)
static_assert(TT_DSV41_MOE_RING_ADDR <= TT_DSV41_PFS_KERNEL_ADDR && TT_DSV41_MOE_RING_END == TT_EP32_PROGRAM_ADDR &&
              TT_DSV41_MOE_HIGH_RING_ADDR == TT_DSV41_MOE_HC_END && TT_DSV41_MOE_HIGH_RING_END == TT_EP32_OUTPUT_END);
#else
static_assert(TT_DSV41_MOE_GATHER_ADDR <= TT_DSV41_PFS_KERNEL_ADDR && TT_DSV41_PFS_LOW_END <= TT_DSV41_MOE_GATHER_END);
#endif
static_assert(TT_DSV41_PFS_LOW_END <= TT_EP32_PROGRAM_ADDR && TT_DSV41_MOE_WINDOW_ADDR % 64u == 0u &&
                  TT_DSV41_PFS_LOW_END % 64u == 0u && TT_DSV41_MOE_HC_END % 64u == 0u &&
                  TT_DSV41_MOE_WINDOW_ADDR == TT_DSV41_PFS_KEYS_ADDR,
              "a scanner's low tables lie in the low run of decode's ring, and a lent region starts a 64 B line");
static_assert(dsv41_pfs_collects(TT_DSV41_PFS_KEY_BLOCKS) == 3u &&
                  dsv41_pfs_collects(TT_DSV41_PFS_KEY_BLOCKS / 2u) == TT_DSV41_SELECT_COLLECTS,
              "a scanner's collects of a chip that is one shard, and of a half of the chip that is two");
// At AgentX's p50 context, a ratio-2 layer's 47,500 keys: a cell and a tail scanner lie in the window area alone, a
// collecting scanner in it and the low run. No run of the ring but the low one is lent.
static_assert(dsv41_pfs_lay_of(47500u, false, false).fits && dsv41_pfs_lay_of(47500u, false, false).use[1] == 0u &&
                  dsv41_pfs_lay_of(47500u, false, false).use[2] == 0u && dsv41_pfs_lay_of(47500u, true, false).fits &&
                  dsv41_pfs_lay_of(47500u, true, false).use[1] == 0u &&
                  dsv41_pfs_lay_of(47500u, true, false).use[2] == 0u && dsv41_pfs_lay_of(47500u, false, true).fits &&
                  dsv41_pfs_lay_of(47500u, false, true).use[2] == 0u &&
                  dsv41_pfs_lay_of(47500u, false, true, true).fits &&
                  dsv41_pfs_lay_of(47500u, false, true, true).use[2] == 0u,
              "a 95K stream's cells at ratio 2 in the window area, a collecting one's collects in the low run");
// The decoder's source's 95,000 keys: a cell lies in the window area and the low run, and a tail or a collecting
// scanner takes the high run too. The low run keeps 16 KB or more.
static_assert(dsv41_pfs_lay_of(95000u, false, false).fits && dsv41_pfs_lay_of(95000u, false, false).use[2] == 0u &&
                  dsv41_pfs_lay_of(95000u, true, false).fits && dsv41_pfs_lay_of(95000u, false, true).fits &&
                  dsv41_pfs_lay_of(95000u, false, true, true).fits &&
                  dsv41_pfs_room(dsv41_pfs_lay_of(95000u, false, false), TT_DSV41_PFS_LOW_RING) >= 16384u &&
                  dsv41_pfs_room(dsv41_pfs_lay_of(95000u, true, false), TT_DSV41_PFS_LOW_RING) >= 16384u &&
                  dsv41_pfs_room(dsv41_pfs_lay_of(95000u, false, true), TT_DSV41_PFS_LOW_RING) >= 16384u &&
                  dsv41_pfs_room(dsv41_pfs_lay_of(95000u, false, true, true), TT_DSV41_PFS_LOW_RING) >= 16384u,
              "a 95K stream's cells at ratio 1 in the three lent regions, the low run with 16 KB to spare");
static_assert(!dsv41_pfs_cell_ok({14u, 3u, 4u, 3u, 8u, 3u, TT_DSV41_SELECT_KEYS_SECONDS, 4u}) &&
                  !dsv41_pfs_cell_ok({14u, 0u, 4u, 4u, 8u, 3u, TT_DSV41_SELECT_KEYS_SECONDS, 4u}),
              "a scanner that collects scans no tail, and its collects' sources are the kernel's at most");

// The prefill placement's first tables, host-laid before a launch on the chains'
// owners. Under the route word (TT_DSV41_OWNER_PICKS_ROUTE) the picks' area holds the places' header, and the places
// in total form lie in the owner's free run past the drafter's limit, behind its mixer's L1 (dsv41_sum_record.h): a
// table a layer slot from `first`, each release expert's slot (dsv41_pf_slot: a held expert of a chip) in
// TT_DSV41_PF_PLACE_BITS bits, TT_DSV41_PF_WORD_PLACES of them a word from its low bits up (40 tables of 16 bits a
// place are 9,280 B over the free run), TT_DSV41_PF_PLACED_SLOTS tables at most, one a pass of the longest launch
// (the model's 40 layers). An owner runs them when every slot is one of its job's chips' and on a chip the owners'
// table names; a route of a layer slot outside the tables fails TT_EP32_ERROR_JOB.
struct TtDsv41PfPlaces {
    uint32_t route;
    uint16_t first;
    uint16_t slots;
    uint8_t id[8];
};
#define TT_DSV41_PF_PLACED_SLOTS 40u
#define TT_DSV41_PF_PLACE_BITS 10u
#define TT_DSV41_PF_WORD_PLACES 3u
#define TT_DSV41_PF_PLACED_BYTES (TT_DSV41_EXPERTS / TT_DSV41_PF_WORD_PLACES * 4u)
#define TT_DSV41_PF_PLACED_ADDR (TT_DSV41_OWNER_DRAFT_END + 17088u)
// Release expert `expert`'s word of its table's, expert / TT_DSV41_PF_WORD_PLACES, by a multiply: an owner's routes
// call no divide.
constexpr uint32_t dsv41_pf_placed_word(uint32_t expert) {
    return expert * 0xAAABu >> 17;
}
// Where table `table` holds release expert `expert`'s word, and the expert's place of that word.
constexpr uint32_t dsv41_pf_placed(uint32_t table, uint32_t expert) {
    return TT_DSV41_PF_PLACED_ADDR + table * TT_DSV41_PF_PLACED_BYTES + dsv41_pf_placed_word(expert) * 4u;
}
constexpr uint32_t dsv41_pf_place_of(uint32_t word, uint32_t expert) {
    const uint32_t at = expert - dsv41_pf_placed_word(expert) * TT_DSV41_PF_WORD_PLACES;
    return word >> at * TT_DSV41_PF_PLACE_BITS & ((1u << TT_DSV41_PF_PLACE_BITS) - 1u);
}
constexpr bool dsv41_pf_placed_words_ok() {
    for (uint32_t e = 0; e < TT_DSV41_EXPERTS; ++e) {
        if (dsv41_pf_placed_word(e) != e / TT_DSV41_PF_WORD_PLACES) {
            return false;
        }
    }
    return true;
}
static_assert(sizeof(TtDsv41PfPlaces) == 16u && TT_DSV41_PF_PLACED_ADDR % 64u == 0u &&
                  dsv41_pf_placed(TT_DSV41_PF_PLACED_SLOTS, 0u) <= TT_EP32_OUTPUT_END &&
                  TT_DSV41_EXPERTS % TT_DSV41_PF_WORD_PLACES == 0u && dsv41_pf_placed_words_ok() &&
                  TT_DSV41_PF_WORD_PLACES * TT_DSV41_PF_PLACE_BITS <= 32u,
              "the places' tables inside an owner's free run under its output's end, whole words of places");
// The owners' table, on every owner's tile past its low L1: a bit a global owner, set for the owners that dispatch
// rows in the launch. A chip's dealer waits for those owners' counts and sums them alone.
#define TT_DSV41_PF_OWNERS_ADDR ((TT_DSV41_OWNER_LOW_END + 15u) & ~15u)
static_assert(TT_DSV41_PF_OWNERS_ADDR + 16u <= TT_DSV41_BENCH_PART_ADDR && TT_DSV41_MOE_MAX_OWNERS <= 64u,
              "the owners' table between an owner's low L1 and the benches' part");
#ifdef TT_FW_PREFILL
inline bool dsv41_pf_owner_counts(uint32_t owner) {
    return ((const volatile uint32_t *)TT_DSV41_PF_OWNERS_ADDR)[owner / 32u] >> owner % 32u & 1u;
}
#endif

// The expert stage by expert, the prefill image's on a chain's chip. A chip
// holds the strips of up to TT_DSV41_PF_HELD experts: its teams' own, then copies of others'. A route, a row piece and
// a marker name an expert by its slot, chip * TT_DSV41_PF_HELD + held. A row has no team: its caster (an owner's
// dispatcher, a hub's lander) asks the chip's dealer for park rows of its expert, parks it there, and the dealer deals
// the park's rows to the teams in units. It makes the deal once the layer's routes are all in (dsv41_pf_deal: every
// owner's marker), and releases each team's lines in their order, a unit's once its rows lie below its expert's mark
// (the park whole below it, every write acknowledged). A deal is a cohort's layer; its tables are a set's
// (dsv41_pf_set), which the cohort's layer after the next takes again: the dealer serves no request of a deal before
// every team has taken its lines of the deal before on its set (TtDsv41PfDealer set_end), so no park row is written
// again before its unit is read.
#define TT_DSV41_PF_HELD 22u
#define TT_DSV41_PF_COHORTS 2u
// The layers after which a cohort's deal's set is taken again.
#define TT_DSV41_PF_SET_LAYERS 2u
#define TT_DSV41_PF_SETS (TT_DSV41_PF_SET_LAYERS * TT_DSV41_PF_COHORTS)
constexpr uint32_t dsv41_pf_set(uint32_t cohort, uint32_t nonce) {
    return cohort * TT_DSV41_PF_SET_LAYERS + nonce % TT_DSV41_PF_SET_LAYERS;
}
constexpr uint32_t dsv41_pf_slot(uint32_t chip, uint32_t held) {
    return chip * TT_DSV41_PF_HELD + held;
}
// The slot of release expert `expert` where it is homed: its chip's team's.
constexpr uint32_t dsv41_pf_home_slot(uint32_t expert) {
    return dsv41_pf_slot(expert / TT_DSV41_CHIP_EXPERTS, expert % TT_DSV41_CHIP_EXPERTS);
}
static_assert(TT_DSV41_CHIP_EXPERTS <= TT_DSV41_PF_HELD && dsv41_pf_slot(TT_EP32_CHIPS, 0u) <= TT_DSV41_NO_SLOT &&
                  dsv41_pf_slot(TT_EP32_CHIPS, 0u) <= 1u << TT_DSV41_PF_PLACE_BITS,
              "a chip's own experts are held first, and a slot in a route's 16 bits and in a table's place");
// A group's set of its pass `pass` of the step, a deal 1 << `deal_shift` passes: a deal a pass, a cohort's layer's of
// a group of two; a deal a pair (TT_DSV41_PF_GROUP_PAIRS), a pair's, which at a group of four is a half's layer's.
// Each is taken again by the same cohorts' layer after the next. A group past the stage's cohorts has a set a half
// and none a cohort, so it is dealt by pair (dsv41_pf_group_pairs).
constexpr uint32_t dsv41_pf_group_set(uint32_t deal_shift, uint32_t pass) {
    return (pass >> deal_shift) % TT_DSV41_PF_SETS;
}
constexpr bool dsv41_pf_group_pairs(uint32_t group) {
    return group > TT_DSV41_PF_COHORTS;
}
static_assert(TT_DSV41_PF_GROUP_MAX <= 2u * TT_DSV41_PF_COHORTS && !dsv41_pf_group_pairs(2u) &&
                  dsv41_pf_group_pairs(4u) && dsv41_pf_group_set(0u, 5u) != dsv41_pf_group_set(0u, 4u) &&
                  dsv41_pf_group_set(0u, 7u) != dsv41_pf_group_set(0u, 5u) &&
                  dsv41_pf_group_set(0u, 9u) == dsv41_pf_group_set(0u, 5u) &&
                  dsv41_pf_group_set(1u, 4u) == dsv41_pf_group_set(1u, 5u) &&
                  dsv41_pf_group_set(1u, 6u) != dsv41_pf_group_set(1u, 4u) &&
                  dsv41_pf_group_set(1u, 8u) != dsv41_pf_group_set(1u, 4u) &&
                  dsv41_pf_group_set(1u, 10u) != dsv41_pf_group_set(1u, 6u) &&
                  dsv41_pf_group_set(1u, 12u) == dsv41_pf_group_set(1u, 4u),
              "a group's cohorts, or its halves dealt by pair, each have the stage's sets");

// The stage's park in a chain chip's DRAM, a set's rows of a held expert as decode's park lays a row (a park slot of
// TT_DSV41_PARK_SLOT_BYTES, the rows round the channels by dsv41_park_coord, a row dsv41_park_shift into its slot): at
// the start of the main KV pool's region, which a chain's chip leaves unused (a run's caches are its home chip's).
#define TT_DSV41_PF_PARK_ROWS 4096u
#define TT_DSV41_PF_PARK_CHANNEL_ROWS (TT_DSV41_PF_PARK_ROWS / TT_BH_DRAM_CHANNELS)
#define TT_DSV41_PF_PARK_DRAM_ADDR dsv41_dram_base(dsv41_dram_region_kv)
constexpr uint32_t dsv41_pf_park_dram(uint32_t set, uint32_t held, uint32_t row) {
    return TT_DSV41_PF_PARK_DRAM_ADDR +
           ((set * TT_DSV41_PF_HELD + held) * TT_DSV41_PF_PARK_CHANNEL_ROWS + row / TT_BH_DRAM_CHANNELS) *
               TT_DSV41_PARK_SLOT_BYTES;
}
constexpr uint32_t dsv41_pf_park_row_dram(uint32_t set, uint32_t held, uint32_t row) {
    return dsv41_pf_park_dram(set, held, row) + dsv41_park_shift(row);
}
#define TT_DSV41_PF_PARK_DRAM_END dsv41_pf_park_dram(TT_DSV41_PF_SETS, 0u, 0u)
// The strips of a chip's held experts past its teams' own, its copies: a lane a channel a layer slot as an expert's
// own, a copy's layer slots a lane apart, TT_DSV41_PF_HALF_COPIES copies one after another in a half of Engram's
// tables' span (dsv41_dram_pf_copy_half), the `at`-th of a half from layer slot 0 at dsv41_pf_copy_dram. A chip's
// copies are its load's word, by the buckets it holds (`buckets`, bit m: module m's; the host's lay): copy c is the
// c % TT_DSV41_PF_HALF_COPIES-th of its c / TT_DSV41_PF_HALF_COPIES-th half that holds no bucket
// (dsv41_pf_copy_half). A chip with no bucket holds TT_DSV41_PF_COPIES, so TT_DSV41_PF_HELD experts; one with one
// bucket TT_DSV41_PF_BUCKET_COPIES in its other half (a fifth fits there and is not laid); one
// with both none.
#define TT_DSV41_PF_HALF_COPIES 5u
#define TT_DSV41_PF_COPIES (dsv41_dram_pf_copy_halves * TT_DSV41_PF_HALF_COPIES)
#define TT_DSV41_PF_BUCKET_COPIES 4u
#define TT_DSV41_PF_COPY_BYTES (dsv41_dram_slots * TT_DSV41_EXPERT_LANE_BYTES)
constexpr uint32_t dsv41_pf_copy_dram(uint32_t half, uint32_t at, uint32_t slot) {
    return uint32_t(dsv41_dram_pf_copy_half(half).addr) + at * TT_DSV41_PF_COPY_BYTES +
           slot * TT_DSV41_EXPERT_LANE_BYTES;
}
// The half of copy `copy` of a chip that holds `buckets`; dsv41_dram_pf_copy_halves when its halves hold none.
constexpr uint32_t dsv41_pf_copy_half(uint32_t buckets, uint32_t copy) {
    uint32_t before = copy / TT_DSV41_PF_HALF_COPIES;
    for (uint32_t half = 0; half < dsv41_dram_pf_copy_halves; ++half) {
        const bool holds = (buckets >> half & 1u) == 0u;
        if (holds && before == 0u) {
            return half;
        }
        before -= holds ? 1u : 0u;
    }
    return dsv41_dram_pf_copy_halves;
}
constexpr uint32_t dsv41_pf_chip_copies(uint32_t buckets) {
    const uint32_t first = dsv41_pf_copy_half(buckets, 0u),
                   second = dsv41_pf_copy_half(buckets, TT_DSV41_PF_HALF_COPIES);
    return first == dsv41_dram_pf_copy_halves    ? 0u
           : second == dsv41_dram_pf_copy_halves ? TT_DSV41_PF_BUCKET_COPIES
                                                 : TT_DSV41_PF_COPIES;
}
static_assert(dsv41_pf_chip_copies(0u) == 10u && dsv41_pf_chip_copies(1u) == 4u && dsv41_pf_chip_copies(2u) == 4u &&
                  dsv41_pf_chip_copies(3u) == 0u && dsv41_pf_copy_half(0u, 4u) == 0u &&
                  dsv41_pf_copy_half(0u, 5u) == 1u && dsv41_pf_copy_half(1u, 3u) == 1u &&
                  dsv41_pf_copy_half(2u, 3u) == 0u && dsv41_pf_copy_half(1u, 5u) == 2u &&
                  TT_DSV41_PF_BUCKET_COPIES <= TT_DSV41_PF_HALF_COPIES && dsv41_dram_pf_copy_halves == 2u,
              "a chip's copies by the buckets it holds: both halves, the other half's first, or none");
static_assert(TT_DSV41_PF_PARK_ROWS % TT_BH_DRAM_CHANNELS == 0u && TT_DSV41_PF_PARK_DRAM_ADDR % 64u == 0u &&
                  TT_DSV41_PARK_SLOT_BYTES % 64u == 0u && TT_DSV41_EXPERT_LANE_BYTES % 64u == 0u &&
                  TT_DSV41_PF_PARK_DRAM_ADDR == dsv41_dram_region(dsv41_dram_region_kv).addr &&
                  TT_DSV41_PF_PARK_DRAM_END <= dsv41_dram_region(dsv41_dram_region_kv).end &&
                  dsv41_dram_region(dsv41_dram_region_kv).end <= TT_BH_DRAM_CHANNEL_BYTES &&
                  uint64_t(dsv41_pf_copy_dram(0u, TT_DSV41_PF_HALF_COPIES - 1u, dsv41_dram_slots - 1u)) +
                          TT_DSV41_EXPERT_LANE_BYTES <=
                      dsv41_dram_pf_copy_half(0u).end &&
                  uint64_t(dsv41_pf_copy_dram(1u, TT_DSV41_PF_HALF_COPIES - 1u, dsv41_dram_slots - 1u)) +
                          TT_DSV41_EXPERT_LANE_BYTES <=
                      dsv41_dram_pf_copy_half(1u).end &&
                  TT_DSV41_CHIP_EXPERTS + TT_DSV41_PF_COPIES == TT_DSV41_PF_HELD,
              "the park of every set's rows of every held expert from 64 B lines inside the main KV pool's region; "
              "a half's copies' strips of every layer slot from 64 B lines below its bucket's signature line");

// A real-weight prefill load's lanes on a chain chip: where it holds
// the strips of its held experts past its teams' own, lane i held expert TT_DSV41_CHIP_EXPERTS + i's, a lane the
// backbone's layer slots in one run, a slot TT_DSV41_EXPERT_LANE_BYTES a channel. Its first lanes lie in the runs
// of a channel that no prefill launch reads on a chain chip and decode's load fills or leaves empty: the head's
// room, the hc region past its slots, the scans' region past the scanners' descriptors, the free region past the
// drafter's rings up to the resident mark. Then the copies of each half of Engram's span whose bucket the chip does
// not hold (dsv41_pf_copy_dram), TT_DSV41_PF_HALF_COPIES a half. No region of dsv41_dram.h moves for them.
#define TT_DSV41_PF_RUN_LANES 4u
#define TT_DSV41_PF_LANE_BYTES (dsv41_dram_layers * TT_DSV41_EXPERT_LANE_BYTES)
constexpr Dsv41DramRange dsv41_pf_lane_run(uint32_t lane) {
    constexpr Dsv41DramRange runs[TT_DSV41_PF_RUN_LANES] = {
        {dsv41_dram_head_base, dsv41_dram_region(dsv41_dram_region_embedding).end},
        {dsv41_dram_hc().end, dsv41_dram_region(dsv41_dram_region_hc).end},
        {TT_DSV41_SCANS_DRAM_ADDR + uint64_t(TT_DSV41_SCAN_SETS) * TT_DSV41_MAX_SCANNERS * TT_DSV41_STEP_SCAN_BYTES,
         dsv41_dram_region(dsv41_dram_region_scans).end},
        {dsv41_dram_rings_home().end, dsv41_dram_signature().addr}};
    return runs[lane];
}
// The lanes of a chip that holds the buckets `buckets` (bit m: module m's).
constexpr uint32_t dsv41_pf_load_lanes(uint32_t buckets) {
    uint32_t lanes = TT_DSV41_PF_RUN_LANES;
    for (uint32_t half = 0; half < dsv41_dram_pf_copy_halves; ++half) {
        lanes += (buckets >> half & 1u) ? 0u : TT_DSV41_PF_HALF_COPIES;
    }
    return lanes;
}
// Where lane `lane` of such a chip holds layer slot `slot`, on every channel.
constexpr uint32_t dsv41_pf_load_lane_dram(uint32_t buckets, uint32_t lane, uint32_t slot) {
    return lane < TT_DSV41_PF_RUN_LANES
               ? uint32_t(dsv41_pf_lane_run(lane).addr) + slot * TT_DSV41_EXPERT_LANE_BYTES
               : dsv41_pf_copy_dram(dsv41_pf_copy_half(buckets, lane - TT_DSV41_PF_RUN_LANES),
                                    (lane - TT_DSV41_PF_RUN_LANES) % TT_DSV41_PF_HALF_COPIES, slot);
}
constexpr bool dsv41_pf_lane_runs_hold() {
    for (uint32_t lane = 0; lane < TT_DSV41_PF_RUN_LANES; ++lane) {
        const Dsv41DramRange run = dsv41_pf_lane_run(lane);
        if (run.addr % 64u || run.addr + TT_DSV41_PF_LANE_BYTES > run.end || run.end > 0xFF000000u) {
            return false;
        }
    }
    return true;
}
static_assert(dsv41_pf_lane_runs_hold() && dsv41_dram_staged().end <= dsv41_pf_lane_run(0u).addr &&
                  dsv41_pf_lane_run(2u).addr >= dsv41_dram_region(dsv41_dram_region_scans).addr &&
                  dsv41_dram_inside(dsv41_pf_lane_run(3u), dsv41_dram_region_free) && dsv41_pf_load_lanes(3u) == 4u &&
                  dsv41_pf_load_lanes(1u) == 9u && dsv41_pf_load_lanes(2u) == 9u &&
                  dsv41_pf_load_lane_dram(3u, 0u, 0u) == 0x0A000000u &&
                  dsv41_pf_load_lane_dram(3u, 1u, 0u) == 0x10306000u &&
                  dsv41_pf_load_lane_dram(3u, 2u, 0u) == 0x39C00000u &&
                  dsv41_pf_load_lane_dram(3u, 3u, 0u) == 0x99E5C440u &&
                  dsv41_pf_load_lane_dram(1u, 4u, 0u) == dsv41_pf_copy_dram(1u, 0u, 0u) &&
                  dsv41_pf_load_lane_dram(2u, 8u, 1u) == dsv41_pf_copy_dram(0u, 4u, 1u) &&
                  TT_DSV41_CHIP_EXPERTS + dsv41_pf_load_lanes(1u) <= TT_DSV41_PF_HELD,
              "a load's first lanes each whole in its run of a channel, from a 64 B line: the head's room behind the "
              "staged rows, the hc region's and the scans' region's rest, the free region between the drafter's rings "
              "and the resident mark; a one-bucket chip's lanes within a member's held bases");

// A member's bases of the held experts past decode's table (TtDsv41Bases holds TT_DSV41_MOE_BASES: the teams' own
// and the first copies), on its tile past its record of the lines it takes: held expert TT_DSV41_MOE_BASES + i's is
// base i, `count` of them laid. Host-laid with the stage's tables.
#define TT_DSV41_PF_HELD_BASES (TT_DSV41_PF_HELD - TT_DSV41_MOE_BASES)
struct TtDsv41PfHeldBases {
    TtDsv41Base base[TT_DSV41_PF_HELD_BASES];
    uint32_t count;
    uint32_t zero;
};
static_assert(sizeof(TtDsv41PfHeldBases) == 80u && TT_DSV41_MOE_BASES < TT_DSV41_PF_HELD);

// A home chip's pools, a channel: a home chip holds no expert, no dense section
// and no bucket, so its streams' main KV and their window rings' slots (a stream's rings a slot, a kept snapshot one
// more) take the spans of decode's list that none of its jobs reads: the
// embedding's end to the hc slots' end, the compressors' weights to the scanners' descriptors' end, the scanners'
// spill to Engram's x's end, and the layer weights. The embedding, the rows' and windows' regions (a launch's tasks,
// q slots and rings), the tables, the router's, the debug copies, RoPE, the compressors' rings and the small reserves
// stay decode's. The load's lay to come: no job reads a pool yet.
// The spans are not free as loaded (measured by dsv41-prefill-load's print of a chip's whole load):
// the built load places Engram's buckets on the home chips by decode's rule (dsv41_pf_place_buckets), two on four of
// them and one on the others, and lays the hc slots, the compressors' wk and the plain RoPE tile there too, so
// 8,996.6 or 4,644.5 MB of a home chip's 28,526.2 MB of spans are held and the room as loaded is 19,529.6 or
// 23,881.7 MB. The spans also take the index K pool, the scanners' descriptors and their spill, which the scan of a
// home block's own chips needs. The lay to come settles the pool; the buckets off the home chips
// is a re-placement and a reload, worth 61 or 121 streams of 95K a chip. The assert below is arithmetic
// on the spans, not on a load.
constexpr Dsv41DramRange dsv41_pf_home_pool[] = {
    {dsv41_dram_embedding().end, dsv41_dram_region(dsv41_dram_region_hc).end},
    {dsv41_dram_region(dsv41_dram_region_compress).addr, dsv41_dram_region(dsv41_dram_region_scans).end},
    {dsv41_dram_region(dsv41_dram_region_scan_spill).addr, dsv41_dram_region(dsv41_dram_region_engram_x).end},
    dsv41_dram_region(dsv41_dram_region_weights),
};
constexpr uint64_t dsv41_pf_home_pool_bytes() {
    uint64_t bytes = 0;
    for (const Dsv41DramRange &span : dsv41_pf_home_pool) {
        bytes += span.end - span.addr;
    }
    return bytes;
}
// A stream's main KV of a context of `positions`, a chip: three sources at ratio 2 and one at ratio 1. And its
// layers' window rings, a ring slot.
constexpr uint64_t dsv41_pf_stream_kv_bytes(uint32_t positions) {
    return (3u * uint64_t(positions / 2u) + positions) * TT_DSV41_KV_ENTRY_BYTES;
}
constexpr uint64_t dsv41_pf_ring_slot_bytes = uint64_t(TT_DSV41_BACKBONE_LAYERS) * TT_DSV41_WINDOW_BYTES;
// The streams of `positions` a home chip's pools keep: their main KV alone, or with a ring slot each.
constexpr uint32_t dsv41_pf_home_streams(uint32_t positions, bool rings) {
    return uint32_t(dsv41_pf_home_pool_bytes() * TT_BH_DRAM_CHANNELS /
                    (dsv41_pf_stream_kv_bytes(positions) + (rings ? dsv41_pf_ring_slot_bytes : 0u)));
}
static_assert(dsv41_pf_home_pool_bytes() == 3565772800u && dsv41_pf_home_streams(95000u, false) == 417u &&
                  dsv41_pf_home_streams(95000u, true) == 398u,
              "a home chip's pools: 417 streams of 95K as main KV alone, 398 with a ring slot each");

// The records of a chain's summers' block rows (dsv41_sum_record.h, the chain stream's): the last bytes a channel of
// the main KV pool's region on a chain's chip, past the park.
#define TT_DSV41_SUM_RECORD_BYTES 16384u
#define TT_DSV41_SUM_RECORD_BANKS 2u
#define TT_DSV41_SUM_RECORD_ROWS 1024u
#define TT_DSV41_SUM_RECORDS_DRAM_BYTES                                                                                \
    (TT_DSV41_SUM_RECORD_BANKS * TT_DSV41_SUM_RECORD_ROWS / TT_BH_DRAM_CHANNELS * TT_DSV41_SUM_RECORD_BYTES)
#define TT_DSV41_SUM_RECORDS_DRAM_ADDR                                                                                 \
    (uint32_t(dsv41_dram_region(dsv41_dram_region_kv).end) - TT_DSV41_SUM_RECORDS_DRAM_BYTES)
static_assert(TT_DSV41_SUM_RECORD_ROWS % TT_BH_DRAM_CHANNELS == 0u && TT_DSV41_SUM_RECORD_BYTES % 64u == 0u &&
                  TT_DSV41_SUM_RECORDS_DRAM_ADDR % 64u == 0u &&
                  TT_DSV41_PF_PARK_DRAM_END <= TT_DSV41_SUM_RECORDS_DRAM_ADDR,
              "the summers' rows' records from 64 B lines at or past the park's end, to the end of the main KV pool's "
              "region");

// A looped launch's token table on a chain's chip, on DRAM channel
// TT_DSV41_PF_TOKENS_CHANNEL: what the chip's column owners lay in their users' lines between two steps. A header
// line, then each step's lead line and its tokens in block row order, 4 B a token: of a block of `block_rows` rows
// column owner o's half of step s is at dsv41_pf_tokens_dram(block_rows, s, o), its line u's row j's token word
// u x user_rows + j of it. The lead line's last words are the tokens of the positions before the chain's block row 0,
// the nearest last, so the words before any half are the tokens before its first row: a line's history, Engram's
// lookbacks (TT_DSV41_LINE_HISTORY of them). A line's position is the header's, the step's index times its rows and
// the line's first block row on: nothing
// of a step is taken from the step before's lines. The table is the first bytes of decode's index K pool's region,
// from the summers' records' end: a prefill launch with an index layer takes its K pool from the table's end (to do
// with that layer's entry; until then index K under the table is refused by name, dsv41_pf_require_index_apart).
// A launch of more steps than the range holds is refused by name on the host.
struct TtDsv41PfTokenHeader {
    uint32_t nonce;     // The launch's; a standing launch's make's first step's.
    uint32_t steps;     // The steps whose tokens the table holds, from the launch's first (the make's).
    uint32_t step_rows; // A step's rows, over the launch's chains.
    uint32_t position;  // The chain's block row 0's position at the launch's first step.
    uint32_t zero[12];
};
#define TT_DSV41_PF_TOKENS_DRAM_ADDR 0x33680000u
#define TT_DSV41_PF_TOKENS_DRAM_END 0x33B00000u
#define TT_DSV41_PF_TOKENS_CHANNEL 0u
#define TT_DSV41_PF_TOKENS_LEAD_BYTES 64u
constexpr uint32_t dsv41_pf_tokens_step_bytes(uint32_t block_rows) {
    return TT_DSV41_PF_TOKENS_LEAD_BYTES + block_rows * 4u;
}
constexpr uint32_t dsv41_pf_tokens_dram(uint32_t block_rows, uint32_t step, uint32_t owner) {
    return TT_DSV41_PF_TOKENS_DRAM_ADDR + uint32_t(sizeof(TtDsv41PfTokenHeader)) +
           step * dsv41_pf_tokens_step_bytes(block_rows) + TT_DSV41_PF_TOKENS_LEAD_BYTES +
           owner * (block_rows * 4u / TT_DSV41_CHIP_OWNERS);
}
constexpr uint32_t dsv41_pf_tokens_steps(uint32_t block_rows) {
    return (TT_DSV41_PF_TOKENS_DRAM_END - TT_DSV41_PF_TOKENS_DRAM_ADDR - uint32_t(sizeof(TtDsv41PfTokenHeader))) /
           dsv41_pf_tokens_step_bytes(block_rows);
}
static_assert(sizeof(TtDsv41PfTokenHeader) == 64u &&
                  dsv41_dram_inside({TT_DSV41_PF_TOKENS_DRAM_ADDR, TT_DSV41_PF_TOKENS_DRAM_END},
                                    dsv41_dram_region_index) &&
                  TT_DSV41_PF_TOKENS_DRAM_ADDR == TT_DSV41_SUM_RECORDS_DRAM_ADDR + TT_DSV41_SUM_RECORDS_DRAM_BYTES &&
                  TT_DSV41_PF_TOKENS_DRAM_END % 64u == 0u &&
                  dsv41_dram_region(dsv41_dram_region_index).end == TT_DSV41_SCANS_DRAM_ADDR &&
                  TT_DSV41_PF_TOKENS_DRAM_END < TT_DSV41_SCANS_DRAM_ADDR &&
                  dsv41_block_rows(32u) * 4u % (64u * TT_DSV41_CHIP_OWNERS) == 0u &&
                  TT_DSV41_LINE_HISTORY * 4u <= TT_DSV41_PF_TOKENS_LEAD_BYTES &&
                  dsv41_pf_tokens_dram(256u, 1u, 1u) == TT_DSV41_PF_TOKENS_DRAM_ADDR + 64u + 1088u + 64u + 512u &&
                  dsv41_pf_tokens_steps(dsv41_block_rows(32u)) == 4336u &&
                  dsv41_pf_tokens_dram(256u, 4336u, 0u) - TT_DSV41_PF_TOKENS_LEAD_BYTES <= TT_DSV41_PF_TOKENS_DRAM_END,
              "the token table: 64 B lines from the summers' records' end in the index K pool's region, whose end "
              "stays the scanners' descriptors'; 4,336 steps of a 256-row block");
static_assert(uint64_t(dsv41_pf_tokens_steps(dsv41_block_rows(32u))) * dsv41_block_rows(32u) >= (1u << 20),
              "the token table holds a chain's tokens of a walk of the model's whole context, 1,048,576 positions");
// The stages of the table's reader on a chain chip's column owner (dsv41_owner_lines_next): the header line, then
// the owner's half of a step's tokens, each a DRAM read's whole 64 B lines; the line before the half then takes the
// header's place. Past the step edge's region on an owner
// (its end 0x16E600), under an owner's draft's end. A home chip's dealer's tile runs no owner hook.
#define TT_DSV41_PF_TOKENS_HEADER_STAGE_ADDR 0x16E600u
#define TT_DSV41_PF_TOKENS_STAGE_ADDR (TT_DSV41_PF_TOKENS_HEADER_STAGE_ADDR + uint32_t(sizeof(TtDsv41PfTokenHeader)))
#define TT_DSV41_PF_TOKENS_STAGE_END 0x16E840u
static_assert(TT_DSV41_PF_TOKENS_HEADER_STAGE_ADDR % 64u == 0u &&
                  sizeof(TtDsv41PfTokenHeader) == TT_DSV41_PF_TOKENS_LEAD_BYTES &&
                  TT_DSV41_PF_TOKENS_STAGE_END - TT_DSV41_PF_TOKENS_STAGE_ADDR == dsv41_owner_column_rows(32u) * 4u &&
                  dsv41_block_rows(32u) / TT_DSV41_CHIP_OWNERS == dsv41_owner_column_rows(32u) &&
                  TT_DSV41_PF_TOKENS_STAGE_END <= TT_DSV41_OWNER_DRAFT_END,
              "the owner hook's stages: a header line and a column owner's rows' tokens, under the draft's end");

// Engram's lookups in a prefill launch (TT_DSV41_STEP_ENGRAM). The chains' owners
// ask and serve as decode's do (dsv41_engram_step_main). The home block's chips hold a quarter of the buckets and no
// row: on each, owner TT_DSV41_ENGRAM_SERVER's TRISC1 serves alone (dsv41_pf_engram_serve_main), started by a job of
// kind TT_EP32_KIND_DSV41_ENGRAM_OWNER on a chip that is no home of the launch and, on a home chip, where that tile is
// the run's dealer's, by the dealer from the same job host-laid at TT_DSV41_PF_ENGRAM_JOB_ADDR (its nonce the
// launch's; any other word there starts no server). The job's `steps` are the launch's, step s under the launch's
// nonce and s x TT_DSV41_STEP_NONCES counts on.
// TT_DSV41_PF_ENGRAM_HOME_ADDR, host-laid on every tile that serves, in the blocks' chips' line past its chips: the
// launch's home block, whose owners ask nothing, so no server waits on their lines.
// TT_DSV41_PF_ENGRAM_TURN_ADDR, the go line's third word on a chain's owner: the step's nonce once the tile's lookups
// have left NoC 0's initiator 3, which the tile's mixer shares with them and takes after (sum_record_mixer_main).
#define TT_DSV41_PF_ENGRAM_HOME_ADDR (TT_DSV41_ENGRAM_BLOCK_CHIPS_ADDR + TT_EP32_CHIPS)
#define TT_DSV41_PF_ENGRAM_TURN_ADDR (TT_DSV41_ENGRAM_GO_ADDR + 8u)
#define TT_DSV41_PF_ENGRAM_JOB_ADDR 0x13AA00u
static_assert(TT_DSV41_PF_ENGRAM_HOME_ADDR + 4u <= TT_DSV41_ENGRAM_USER_LINES_ADDR &&
                  TT_DSV41_PF_ENGRAM_TURN_ADDR + 4u <= TT_DSV41_ENGRAM_ASK_LINES_ADDR &&
                  TT_DSV41_PF_ENGRAM_JOB_ADDR >= dsv41_engram_park_done(TT_DSV41_ENGRAM_MODULES, 0u) &&
                  TT_DSV41_PF_ENGRAM_JOB_ADDR % 64u == 0u &&
                  TT_DSV41_PF_ENGRAM_JOB_ADDR + TT_EP32_JOB_BYTES <= 0x140000u,
              "the home block's word in the blocks' chips' line, the turn's in the go line, and a home chip's server's "
              "job between the lookups' L1 and 0x140000 on the dealer's tile");

// An owner's marker of a deal on its chip's dealer: its rows of each of the chip's held experts, then the deal's
// layer's nonce, in the line that lands last.
struct TtDsv41PfMarker {
    uint8_t rows[TT_DSV41_PF_HELD];
    uint8_t zero[6];
    uint32_t nonce;
};
// A caster's lines on its dealer's tile. Its request: the rows it wants of each held expert in the deal of `cohort`
// and the layer `nonce`, its own tile, and in the line that lands last its sequence, the launch's nonce plus its
// requests so far. Then its done line: the sequence of its last request whose rows are all in the park, each write
// acknowledged. A caster writes a request only once its request before is done and that line's write acknowledged.
struct TtDsv41PfRequest {
    uint8_t rows[TT_DSV41_PF_HELD];
    uint8_t cohort;
    uint8_t zero;
    uint32_t nonce;
    uint32_t coord;
    uint32_t seq;
    uint32_t pad[3];
};
struct TtDsv41PfAsk {
    TtDsv41PfRequest request;
    uint32_t done;
    uint32_t pad[3];
};
// The dealer's answer on the caster's tile: each wanted expert's first park row, the caster's rows of it from there
// on, then the request's sequence in the line that lands last. An expert's rows of a set are granted in order from 0.
struct TtDsv41PfGrant {
    uint16_t first[TT_DSV41_PF_HELD];
    uint32_t zero;
    uint32_t seq;
    uint32_t pad[3];
};
// A chip's casters: its owners' dispatchers, then its hubs' landers.
#define TT_DSV41_PF_CASTERS (TT_DSV41_CHIP_OWNERS + TT_DSV41_BLOCK_CHIPS)
// The dealer's table of a launch, host-laid: the experts the chip holds, a set's park rows an expert the launch may
// take, its casters' tiles, `count` of them in the order of their lines, and `unit_teams`, the chip's teams that run
// units (bit t: team t; the others take a layer's END line alone). `wait_past` is a bench's
// control: the places past the end of a set's deal before that the dealer waits for the teams to take. `bend` is
// another (TtDsv41PfDealBend), of the held expert or the team `bend_at`.
enum TtDsv41PfDealBend : uint8_t {
    TT_DSV41_PF_DEAL_PLAIN,
    TT_DSV41_PF_DEAL_ROW_OVER, // Held expert `bend_at`'s last unit of the launch's first deal is cast a row longer.
    TT_DSV41_PF_DEAL_NO_LAST,  // Team `bend_at`'s last line of the launch's first deal is never cast.
    TT_DSV41_PF_DEAL_NO_TAKEN, // The teams' taken words are left as they stand at a step's start past the first.
    TT_DSV41_PF_DEAL_LATE,     // At a step's start past the first the dealer holds until a caster's request is open.
};
struct TtDsv41PfCasters {
    uint32_t nonce;
    uint8_t held;
    uint8_t count;
    uint16_t park_rows;
    uint16_t coord[TT_DSV41_PF_CASTERS];
    uint32_t wait_past;
    uint16_t unit_teams;
    uint8_t bend;
    uint8_t bend_at;
    uint32_t zero[3];
};
// Why a dealer stopped, in its state for a stopped launch's report, with the caster and the held expert.
enum TtDsv41PfStop : uint32_t {
    TT_DSV41_PF_STOP_NONE,
    TT_DSV41_PF_STOP_TABLE,    // Its table is not the launch's, or holds no expert, or more than a member's bases.
    TT_DSV41_PF_STOP_SEQUENCE, // A request line's sequence is not its last one's next.
    TT_DSV41_PF_STOP_TWICE,    // A request line's sequence moved twice without a done.
    TT_DSV41_PF_STOP_CASTER,   // A request on a line the table gives no caster, or from another tile than its caster's.
    TT_DSV41_PF_STOP_DEAL,     // A request for a deal that is neither the one it serves nor one of the next two.
    TT_DSV41_PF_STOP_HELD,     // Rows of an expert the chip does not hold, in a request or a marker.
    TT_DSV41_PF_STOP_PARK,     // Rows wanted past the set's park of the expert.
    TT_DSV41_PF_STOP_OVER,     // The casters' requests pass the owners' markers' rows of an expert.
    TT_DSV41_PF_STOP_UNITS,    // A deal of more units than the dealer's table of their teams holds.
    // At a step's start a caster's done word is no count of the launch's, or its request is open and none the step
    // serves (dsv41_pf_open_of_step).
    TT_DSV41_PF_STOP_OPEN,
    TT_DSV41_PF_STOP_TAKEN, // A team's taken word reads below its last or past the layer's lines.
};
// A team's taken line at its member 0 (dsv41.h, TT_DSV41_MOE_TAKEN_ADDR) as the host lays it at a launch and the
// dealer at its start of every step: the nonce of the team's sequence's first place, the step's, and three zero
// words. Of a member's map the line holds nothing else: it lies past the lines' sets, and the early words follow it.
struct TtDsv41PfTakenLine {
    uint32_t nonce;
    uint32_t zero[3];
};
static_assert(sizeof(TtDsv41PfTakenLine) == 16u &&
              TT_DSV41_MOE_TAKEN_ADDR ==
                  TT_DSV41_MOE_LINES_ADDR + TT_DSV41_MOE_LINE_SETS * TT_DSV41_CHIP_EXPERTS * sizeof(TtDsv41DealLine) &&
              TT_DSV41_MOE_TAKEN_ADDR + sizeof(TtDsv41PfTakenLine) ==
                  TT_DSV41_MOE_LINES_ADDR + TT_DSV41_MOE_LINES_USED &&
              TT_DSV41_MOE_TAKEN_ADDR + sizeof(TtDsv41PfTakenLine) <= TT_DSV41_MOE_EARLY_ADDR);
// The dealer's state, for a stopped launch's report and the bench's stamps: the layer's nonce of the deal it serves
// and whether its owners' markers are all in, a stop, its scans of the casters' lines that cast no line (their count,
// the longest's cycles and the cycles of them all), its grants, of the deal the rows granted and the markers' rows an
// expert, and of the launch the most cycles from a deal whole to its last line cast and the deals dealt. Then of the
// deal each expert's mark (its park is whole below that row) and, once it is made, its units, each team's units and
// each team's lines cast; each team's next place of its sequence; by set and team the place past the team's last
// line of the set's last deal (0: none yet), and while the dealer waits for the teams to take a set's deal before:
// the team it waits for plus one, and the place that team's taken line must reach. Then the scans that cast a line
// (count, the longest's cycles, the cycles of them all), the lines cast, and by layer (mod TT_DSV41_PF_DEAL_LAYERS)
// the scans in which a line whose rows lay below their mark stayed for want of room on its team and the wall clock
// of the deal's first grant; then the cycles from the markers seen all in to the deal made, the launch's deals' in
// sum, and those of them to the markers summed; then the wall clock at its start of its last step, its casters'
// lines read (pf_step_begin), and the requests it found open there and kept over the launch (dsv41_pf_open_of_step).
// After the state the made deal's table: the team of each of its units, in their order.
#define TT_DSV41_PF_DEAL_LAYERS 8u
#define TT_DSV41_PF_DEAL_UNITS 1024u
struct TtDsv41PfScans {
    uint32_t count;
    uint32_t most;
    uint32_t cycles;
};
struct TtDsv41PfDealer {
    uint32_t nonce;
    uint32_t marked;
    uint32_t stop;
    uint16_t stop_caster;
    uint16_t stop_held;
    TtDsv41PfScans scans;
    uint32_t grants;
    uint16_t granted[TT_DSV41_PF_HELD];
    uint16_t marker_rows[TT_DSV41_PF_HELD];
    uint32_t deal_most;
    uint32_t deals;
    uint16_t mark[TT_DSV41_PF_HELD];
    uint16_t units;
    uint16_t made;
    uint16_t team_units[TT_DSV41_CHIP_EXPERTS];
    uint16_t team_cast[TT_DSV41_CHIP_EXPERTS];
    uint32_t cast[TT_DSV41_CHIP_EXPERTS];
    uint32_t set_end[TT_DSV41_PF_SETS][TT_DSV41_CHIP_EXPERTS];
    uint32_t wait_team;
    uint32_t wait_place;
    TtDsv41PfScans deal_scans;
    uint32_t lines;
    uint32_t stayed[TT_DSV41_PF_DEAL_LAYERS];
    uint32_t first_grant[TT_DSV41_PF_DEAL_LAYERS];
    uint32_t deal_cycles;
    uint32_t sum_cycles;
    uint32_t begun;
    uint32_t kept;
    uint32_t zero[2];
};
// Whether a caster's request that lies open in its line at its dealer's start of a step is one that step serves: its
// sequence `seq` its done word's next and its deal's nonce `nonce` a layer the step deals, `first` to `layers` - 1
// past the step's nonce `step`. A caster writes a request only once its request before is done, and a dealer ends a
// step with no grant open, so a request of the step it begins may be in its line before the dealer starts: it is kept
// for the step's scans. One rule for the dealer and the host.
constexpr bool dsv41_pf_open_of_step(uint32_t seq, uint32_t done, uint32_t nonce, uint32_t step, uint32_t first,
                                     uint32_t layers) {
    const uint32_t layer = (nonce - step) & TT_NONCE_COUNT_MASK;
    return seq == tt_nonce_add(done, 1u) && nonce == tt_nonce_add(step, layer) && layer >= first && layer < layers;
}
// On every owner's tile past the owners' table: its rows a slot of the layer it counts (a marker piece's payload) and
// its own chip's marker's stage. Then, used on the dealer's: the owners' markers a set, the casters' table, their
// request and done lines, the grants' stages (a caster's last grant) and the dealer's state.
#define TT_DSV41_PF_COUNTS_ADDR (TT_DSV41_PF_OWNERS_ADDR + 16u)
#define TT_DSV41_PF_COUNTS_BYTES (TT_EP32_CHIPS * TT_DSV41_PF_HELD)
#define TT_DSV41_PF_MARKER_STAGE_ADDR (TT_DSV41_PF_COUNTS_ADDR + TT_DSV41_PF_COUNTS_BYTES)
#define TT_DSV41_PF_MARKERS_ADDR (TT_DSV41_PF_MARKER_STAGE_ADDR + uint32_t(sizeof(TtDsv41PfMarker)))
constexpr uint32_t dsv41_pf_marker(uint32_t set, uint32_t owner) {
    return TT_DSV41_PF_MARKERS_ADDR + (set * TT_DSV41_MOE_MAX_OWNERS + owner) * uint32_t(sizeof(TtDsv41PfMarker));
}
#define TT_DSV41_PF_CASTERS_ADDR dsv41_pf_marker(TT_DSV41_PF_SETS, 0u)
#define TT_DSV41_PF_ASKS_ADDR (TT_DSV41_PF_CASTERS_ADDR + uint32_t(sizeof(TtDsv41PfCasters)))
constexpr uint32_t dsv41_pf_ask(uint32_t caster) {
    return TT_DSV41_PF_ASKS_ADDR + caster * uint32_t(sizeof(TtDsv41PfAsk));
}
constexpr uint32_t dsv41_pf_grant_stage(uint32_t caster) {
    return dsv41_pf_ask(TT_DSV41_PF_CASTERS) + caster * uint32_t(sizeof(TtDsv41PfGrant));
}
#define TT_DSV41_PF_DEALER_ADDR dsv41_pf_grant_stage(TT_DSV41_PF_CASTERS)
#define TT_DSV41_PF_DEAL_TEAMS_ADDR (TT_DSV41_PF_DEALER_ADDR + uint32_t(sizeof(TtDsv41PfDealer)))
#define TT_DSV41_PF_STAGE_END (TT_DSV41_PF_DEAL_TEAMS_ADDR + TT_DSV41_PF_DEAL_UNITS)
static_assert(sizeof(TtDsv41PfMarker) == 32u && __builtin_offsetof(TtDsv41PfMarker, nonce) == 28u &&
                  sizeof(TtDsv41PfRequest) == 48u && __builtin_offsetof(TtDsv41PfRequest, seq) == 32u &&
                  sizeof(TtDsv41PfAsk) == 64u && __builtin_offsetof(TtDsv41PfAsk, done) == 48u &&
                  sizeof(TtDsv41PfGrant) == 64u && __builtin_offsetof(TtDsv41PfGrant, seq) == 48u &&
                  sizeof(TtDsv41PfCasters) == 48u && sizeof(TtDsv41PfDealer) == 576u &&
                  TT_DSV41_PF_COUNTS_ADDR % 16u == 0u && TT_DSV41_PF_COUNTS_BYTES % 16u == 0u &&
                  TT_DSV41_PF_COUNTS_BYTES <= TT_DSV41_ROW_BYTES && TT_DSV41_PF_STAGE_END <= TT_DSV41_BENCH_PART_ADDR &&
                  TT_DSV41_PF_PARK_ROWS <= 0xFFFFu,
              "the stage's lines whole 16 B lines whose last holds the word their reader waits on, between an "
              "owner's low L1 and the benches' part; a marker piece's payload in a piece");
// The owners' markers go to every other chip, the run's home chip among them (TT_DSV41_OWNER_COUNTS_ADDR's note):
// they land past the run's dealer's and holder's low L1 there too.
static_assert(TT_DSV41_PF_MARKERS_ADDR >= TT_DSV41_PF_DEAL_END_ADDR &&
                  TT_DSV41_PF_MARKERS_ADDR >= TT_DSV41_PFH_LOW_END &&
                  TT_DSV41_PF_DEAL_Q_FLAGS_ADDR >= TT_DSV41_PF_STAGE_END,
              "the stage's markers hold no line of the run's dealer's tile");

// A caster's own lines, on its tile past the launch's line (TT_DSV41_PF_LINE_ADDR; decode's jobs leave that page
// unused): its line of the launch, host-laid (its place in its dealer's table, and a bench's control: the request of
// its `at`-th it bends, counted from 0, and for TT_DSV41_PF_CAST_DEAL the layers its deal is named ahead), the
// dealer's grant, the stage of its request and done lines, its state (its
// requests done, what it waits for, its last request's write's wall clock, the cycles it has only waited for grants)
// and its last TT_DSV41_PF_CAST_SAMPLES requests' stamps (a request's cycles from its write to its grant seen, and
// those of them it only waited).
enum TtDsv41PfCastControl : uint32_t {
    TT_DSV41_PF_CAST_PLAIN,
    TT_DSV41_PF_CAST_NO_REQUEST, // The request is staged and never written.
    TT_DSV41_PF_CAST_NO_DONE,    // Its rows are parked and its done line never written.
    TT_DSV41_PF_CAST_DEAL,       // The request names the deal `ahead` layers on.
    TT_DSV41_PF_CAST_MARKER,     // An owner's, of no request: its own chip's markers one row over on held expert 0.
};
struct TtDsv41PfCasterLine {
    uint32_t nonce;
    uint8_t id;
    uint8_t control;
    uint16_t at;
    uint32_t ahead;
    uint32_t zero;
};
enum TtDsv41PfCastState : uint32_t {
    TT_DSV41_PF_CAST_IDLE,
    TT_DSV41_PF_CAST_ASKED,    // Waits for its grant: its request's sequence in its grant line.
    TT_DSV41_PF_CAST_PARKING,  // Waits for a park write's acknowledgement.
    TT_DSV41_PF_CAST_WITHHELD, // A control's: its request or its done line is not written.
};
struct TtDsv41PfCastStats {
    uint32_t requests;
    uint32_t state;
    uint32_t asked;
    uint32_t waited;
    // A dispatcher's claims of its pumps' pieces in the launch, an atomic with a return each (dsv41_claim).
    uint32_t claims;
};
#define TT_DSV41_PF_CAST_SAMPLES 64u
#define TT_DSV41_PF_CASTER_ADDR (TT_DSV41_PF_LINE_ADDR + 64u)
#define TT_DSV41_PF_GRANT_ADDR (TT_DSV41_PF_CASTER_ADDR + 64u)
#define TT_DSV41_PF_ASK_STAGE_ADDR (TT_DSV41_PF_GRANT_ADDR + uint32_t(sizeof(TtDsv41PfGrant)))
#define TT_DSV41_PF_CAST_STATS_ADDR (TT_DSV41_PF_ASK_STAGE_ADDR + uint32_t(sizeof(TtDsv41PfAsk)))
#define TT_DSV41_PF_CAST_SAMPLES_ADDR (TT_DSV41_PF_CAST_STATS_ADDR + 64u)
#define TT_DSV41_PF_CASTER_END (TT_DSV41_PF_CAST_SAMPLES_ADDR + TT_DSV41_PF_CAST_SAMPLES * 8u)
// An owner's parked word, in its stats' line past the stats: the nonce of the last layer its TRISC0 is through, the
// layer's rows parked or out and its x_ffn pieces out. A group's summers wait on it before they write the owner's
// columns and rows again (the order rule, dsv41_fw.cpp at dsv41_pass_layer).
#define TT_DSV41_PF_PARKED_ADDR (TT_DSV41_PF_CAST_STATS_ADDR + 48u)
static_assert(sizeof(TtDsv41PfCastStats) <= 48u, "the parked word past a caster's stats");
static_assert(sizeof(TtDsv41PfCasterLine) == 16u && sizeof(TtDsv41PfCastStats) <= 64u &&
                  sizeof(TtDsv41PfHomeLine) <= 64u && sizeof(TtDsv41PfChainLine) <= 64u &&
                  TT_DSV41_PF_CASTER_END <= TT_EP32_JOB_ADDR && TT_DSV41_PF_GRANT_ADDR % 64u == 0u,
              "a caster's lines between the launch's line and the job");

// The deal of a layer's park, made once when the layer's routes are all in (every owner's marker: the rows of each
// held expert are known): the chip's units in the order of their held experts, an expert's in the order of its rows,
// each `slots` rows but an expert's last. One rule for the dealer and the host.
constexpr uint32_t dsv41_pf_expert_units(uint32_t rows, uint32_t slots) {
    return (rows + slots - 1u) / slots;
}
constexpr uint32_t dsv41_pf_units(const uint16_t *rows, uint32_t slots) {
    uint32_t units = 0u;
    for (uint32_t h = 0; h < TT_DSV41_PF_HELD; ++h) {
        units += dsv41_pf_expert_units(rows[h], slots);
    }
    return units;
}
// The chip's unit i of that deal (Dsv41Unit: its held expert, its unit of that expert's park from 1, its rows); no
// row past the chip's units.
constexpr Dsv41Unit dsv41_pf_unit(const uint16_t *rows, uint32_t slots, uint32_t i) {
    for (uint32_t h = 0; h < TT_DSV41_PF_HELD; ++h) {
        const uint32_t units = dsv41_pf_expert_units(rows[h], slots);
        if (i < units) {
            const uint32_t left = rows[h] - i * slots;
            return {h, i + 1u, left < slots ? left : slots};
        }
        i -= units;
    }
    return {0u, 0u, 0u};
}
// The team a unit goes to: of the unit teams `mask` the one with the fewest lines pending, the lowest on a tie;
// TT_DSV41_CHIP_EXPERTS for no team.
constexpr uint32_t dsv41_pf_deal_team(uint32_t mask, const uint32_t *pending) {
    uint32_t team = TT_DSV41_CHIP_EXPERTS;
    for (uint32_t t = 0; t < TT_DSV41_CHIP_EXPERTS; ++t) {
        if ((mask >> t & 1u) && (team == TT_DSV41_CHIP_EXPERTS || pending[t] < pending[team])) {
            team = t;
        }
    }
    return team;
}
// The teams of that deal's units, `team`[i] unit i's, and `count`[t] team t's units: each unit in turn to
// dsv41_pf_deal_team of the unit teams `mask` (not empty), a team's lines pending its lines cast and not taken when
// the deal is made (`pending`) and the units it was given since. A team's lines of the deal are its units in their
// order, so its units of one expert are adjacent; a team with none has one line with no row.
constexpr void dsv41_pf_deal(const uint16_t *rows, uint32_t slots, uint32_t mask, const uint32_t *pending,
                             uint8_t *team, uint16_t *count) {
    // No initializer: the firmware has no memset.
    uint32_t load[TT_DSV41_CHIP_EXPERTS];
    for (uint32_t t = 0; t < TT_DSV41_CHIP_EXPERTS; ++t) {
        load[t] = pending[t];
        count[t] = 0u;
    }
    const uint32_t units = dsv41_pf_units(rows, slots);
    for (uint32_t i = 0; i < units; ++i) {
        const uint32_t t = dsv41_pf_deal_team(mask, load);
        team[i] = uint8_t(t);
        ++load[t];
        ++count[t];
    }
}
// Team t's first unit of that deal from unit `from` on; `units` for none.
constexpr uint32_t dsv41_pf_team_unit(const uint8_t *team, uint32_t units, uint32_t t, uint32_t from) {
    while (from < units && team[from] != t) {
        ++from;
    }
    return from;
}
// A line's count of units, the byte of TtDsv41DealLine (255 for more).
constexpr uint8_t dsv41_pf_line_units(uint32_t units) {
    return uint8_t(units < 255u ? units : 255u);
}
// Team t's line of its unit i of that deal, at the place of nonce `seq` in the layer `layer` (TtDsv41DealLine,
// decode's fields: the next unit's expert for the ring's plan, LAST on the team's last, the chip's `units` units and
// the team's `mine` for the pace). A prefill line's first reserved byte is its deal's rows a unit, `slots`: a member
// of another image's units fails on it.
constexpr TtDsv41DealLine dsv41_pf_deal_line(const uint16_t *rows, uint32_t slots, const uint8_t *team, uint32_t units,
                                             uint32_t mine, uint32_t seq, uint32_t layer, uint32_t t, uint32_t i) {
    const Dsv41Unit unit = dsv41_pf_unit(rows, slots, i);
    const uint32_t after = dsv41_pf_team_unit(team, units, t, i + 1u);
    const bool last = after == units;
    return {seq,
            uint16_t(unit.unit),
            uint8_t(unit.expert),
            uint8_t(unit.rows),
            uint8_t(layer),
            uint8_t(last ? TT_DSV41_LINE_LAST : TT_DSV41_LINE_NEXT),
            uint8_t(last ? 0u : dsv41_pf_unit(rows, slots, after).expert),
            0u,
            dsv41_pf_line_units(units),
            dsv41_pf_line_units(mine),
            {uint8_t(slots), 0u}};
}
// The one line of a team with no unit in the deal, the END line: no row, the team's last of the layer.
constexpr TtDsv41DealLine dsv41_pf_end_line(uint32_t slots, uint32_t units, uint32_t seq, uint32_t layer) {
    return {seq,
            0u,
            0u,
            0u,
            uint8_t(layer),
            uint8_t(TT_DSV41_LINE_LAST),
            0u,
            0u,
            dsv41_pf_line_units(units),
            0u,
            {uint8_t(slots), 0u}};
}
// A deal of 14 units (held expert 0's 40 rows, 2's one, 15's 352) on teams of which team 1 has two lines pending and
// team 3 is no unit team: team 0's two units, team 2's one.
constexpr bool dsv41_pf_deal_runs() {
    constexpr uint32_t slots = 32u, mask = 0xFF7u;
    uint32_t pending[TT_DSV41_CHIP_EXPERTS] = {};
    pending[1] = 2u;
    uint16_t rows[TT_DSV41_PF_HELD] = {}, count[TT_DSV41_CHIP_EXPERTS] = {};
    uint8_t team[14] = {};
    rows[0] = 40u;
    rows[2] = 1u;
    rows[15] = 352u;
    dsv41_pf_deal(rows, slots, mask, pending, team, count);
    const Dsv41Unit second = dsv41_pf_unit(rows, slots, 1u), last = dsv41_pf_unit(rows, slots, 13u);
    const TtDsv41DealLine first = dsv41_pf_deal_line(rows, slots, team, 14u, count[0], 5u, 1u, 0u, 0u),
                          later = dsv41_pf_deal_line(rows, slots, team, 14u, count[0], 6u, 1u, 0u, 10u),
                          alone = dsv41_pf_deal_line(rows, slots, team, 14u, count[2], 5u, 1u, 2u, 1u),
                          none = dsv41_pf_end_line(slots, 14u, 9u, 1u);
    return dsv41_pf_units(rows, slots) == 14u && second.expert == 0u && second.unit == 2u && second.rows == 8u &&
           last.expert == 15u && last.unit == 11u && last.rows == 32u && dsv41_pf_unit(rows, slots, 14u).rows == 0u &&
           team[0] == 0u && team[1] == 2u && team[2] == 4u && team[9] == 11u && team[10] == 0u && team[11] == 2u &&
           team[13] == 5u && count[0] == 2u && count[1] == 0u && count[2] == 2u && count[3] == 0u && count[11] == 1u &&
           dsv41_pf_team_unit(team, 14u, 0u, 1u) == 10u && dsv41_pf_team_unit(team, 14u, 1u, 0u) == 14u &&
           first.seq == 5u && first.expert == 0u && first.unit == 1u && first.rows == 32u &&
           first.flags == TT_DSV41_LINE_NEXT && first.next == 15u && first.busy == 14u && first.units == 2u &&
           later.seq == 6u && later.expert == 15u && later.unit == 8u && later.flags == TT_DSV41_LINE_LAST &&
           later.next == 0u && alone.expert == 0u && alone.unit == 2u && alone.rows == 8u &&
           alone.flags == TT_DSV41_LINE_NEXT && alone.next == 15u && none.unit == 0u && none.rows == 0u &&
           none.flags == TT_DSV41_LINE_LAST && none.busy == 14u && none.units == 0u && none.layer == 1u;
}
static_assert(dsv41_pf_deal_runs(), "the stage's deal: units by expert to the teams with the fewest lines pending");

// A member's record of the lines it takes (pf_wait_rows), on a team's member's tile in the page of the chain's line
// (TT_DSV41_PF_LINE_ADDR; owners' and hubs' tiles hold a caster's lines at these addresses, a member the record): its
// head (the lines taken since the launch), then its last TT_DSV41_PF_TAKEN_LINES lines, line i at i mod them. A
// line's entry: its unit, held expert, rows, layer, flags and next expert as cast, its marks, the member's wall
// clock when it took it, and in ticks of TT_DSV41_PF_TAKEN_TICK cycles (0xFFFF for more) its ring's starting over on
// it and the time from its park rows' reads to their last tail. The host checks a launch's units against the park's
// rows by each team's member 0's and names a stopped team by its last entry; it clears the head before a launch.
#define TT_DSV41_PF_TAKEN_QUEUED 1u  // It was in when the member came for it.
#define TT_DSV41_PF_TAKEN_RESTART 2u // It names another base than the one read ahead: the ring started over.
#define TT_DSV41_PF_TAKEN_READING 4u // Its rows' tails are not all in yet.
struct TtDsv41PfTakenHead {
    uint32_t count;
    uint32_t zero[3];
};
struct TtDsv41PfTaken {
    uint16_t unit;
    uint8_t expert;
    uint8_t rows;
    uint8_t layer;
    uint8_t flags;
    uint8_t next;
    uint8_t marks;
    uint32_t taken;
    uint16_t restart;
    uint16_t read;
};
#define TT_DSV41_PF_TAKEN_LINES 128u
#define TT_DSV41_PF_TAKEN_TICK 64u
constexpr uint16_t dsv41_pf_taken_ticks(uint32_t cycles) {
    return uint16_t(cycles / TT_DSV41_PF_TAKEN_TICK < 0xFFFFu ? cycles / TT_DSV41_PF_TAKEN_TICK : 0xFFFFu);
}
#define TT_DSV41_PF_TAKEN_ADDR (TT_DSV41_PF_LINE_ADDR + 64u)
constexpr uint32_t dsv41_pf_taken(uint32_t i) {
    return TT_DSV41_PF_TAKEN_ADDR + uint32_t(sizeof(TtDsv41PfTakenHead)) +
           i % TT_DSV41_PF_TAKEN_LINES * uint32_t(sizeof(TtDsv41PfTaken));
}
#define TT_DSV41_PF_TAKEN_END (dsv41_pf_taken(TT_DSV41_PF_TAKEN_LINES - 1u) + uint32_t(sizeof(TtDsv41PfTaken)))
#define TT_DSV41_PF_HELD_BASES_ADDR TT_DSV41_PF_TAKEN_END
static_assert(sizeof(TtDsv41PfTakenHead) == 16u && sizeof(TtDsv41PfTaken) == 16u &&
                  TT_DSV41_PF_TAKEN_ADDR >= TT_DSV41_PF_LINE_ADDR + sizeof(TtDsv41PfChainLine) &&
                  TT_DSV41_PF_HELD_BASES_ADDR % 16u == 0u &&
                  TT_DSV41_PF_HELD_BASES_ADDR + sizeof(TtDsv41PfHeldBases) <= TT_EP32_JOB_ADDR &&
                  TT_DSV41_PF_PARK_ROWS / TT_DSV41_MOE_SLOTS <= 0xFFFFu,
              "a member's record, then its held experts' bases, between its chain's line and the job; a unit of the "
              "park in an entry's 16 bits");

// A chain member's cast words, between its chain's line and its record, host-laid with the line: the resends of its
// q_a casts in the launch (dsv41_fw.cpp's cast arm: a strip read or a broadcast packet whose responses its wait did
// not see is sent again and counted here, the reads and the packets apart), and a bench's control: the launch's
// nonce where the member's first cast request of the launch is withheld, so that its wait runs out and the request
// is sent as a resend.
struct TtDsv41PfCastWaits {
    uint32_t reads;
    uint32_t packets;
    uint32_t withhold;
};
// A chain member's image words, between its chain's line and its cast words, host-laid with the line: for the
// reducer of index k, the rows of its pieces that are an image's (a staged id's, dsv41_dram_staged) in each of the
// launch's steps, bit step x the job's users + 8 j + i for row i of its j-th piece (piece k + 8 j of the chain's
// block); zeros on any other member and in a launch of text. A step past the words has no image's row.
#define TT_DSV41_PF_IMAGES_ADDR (TT_DSV41_PF_LINE_ADDR + 32u)
#define TT_DSV41_PF_IMAGES_WORDS 5u
#define TT_DSV41_PF_CAST_WAITS_ADDR (TT_DSV41_PF_IMAGES_ADDR + TT_DSV41_PF_IMAGES_WORDS * 4u)
static_assert(TT_DSV41_PF_CAST_WAITS_ADDR >= TT_DSV41_PF_LINE_ADDR + sizeof(TtDsv41PfChainLine) &&
                  TT_DSV41_PF_CAST_WAITS_ADDR + sizeof(TtDsv41PfCastWaits) <= TT_DSV41_PF_TAKEN_ADDR,
              "a member's cast words between its chain's line and its record");

// A half's casts' turn (dsv41_fw.cpp's cast arm, pf_cast_turn): a line a half on a chain chip's router tile 0, what
// the member of the wave's cast before writes there behind its cast's last acknowledgement and the next cast's
// member polls before it broadcasts: the wave's nonce with the wave's casts that are out in its phase bits (the bits
// past the count's, clear in a wave's nonce). The lines are the first of the head's counts', which a launch of the
// prefill image, with no head step, leaves alone.
constexpr uint32_t dsv41_pf_cast_turn(uint32_t half) {
    return TT_DSV41_ROUTER_HEAD_IN_ADDR + half * 16u;
}
constexpr uint32_t dsv41_pf_cast_turn_word(uint32_t wave, uint32_t casts) {
    return wave + casts * (TT_NONCE_COUNT_MASK + 1u);
}
static_assert(TT_DSV41_WAVE_SLOTS <= 1u + TT_DSV41_BLOCK_CHIPS &&
                  uint64_t(TT_DSV41_BLOCK_CHIPS) * (TT_NONCE_COUNT_MASK + 1u) < 1ull << 32,
              "a turn line a half in the head's counts' lines; a wave's casts in a nonce's phase bits");

// A member's stamps of the turns it runs (dsv41_moe's turn loop), on its tile past its held bases' table: a line a
// line of its record, line i's at i mod TT_DSV41_PF_STAMP_LINES, in the record's ticks. Its waits from the line
// taken: for the unit before to be sent (its NCRISC's gather); for its team's flags (its tokens', its hidden layer's,
// and a layer's first turn's windows'); for gate/up strips and for down strips that had not landed. Then its clocks
// from the line taken: the team's token flags in, its hidden layer shared, the team's hidden flags in, its downs
// done. What the waits and the record's restart and read leave of a turn is the member's own work; a later line's
// wait is its take after the turn before's end.
struct TtDsv41PfUnitStamp {
    uint16_t sent;
    uint16_t flags;
    uint16_t gate_up;
    uint16_t down;
    uint16_t tokens;
    uint16_t shared;
    uint16_t hidden;
    uint16_t done;
};
#define TT_DSV41_PF_STAMP_LINES 112u
#define TT_DSV41_PF_STAMPS_ADDR (TT_DSV41_PF_HELD_BASES_ADDR + uint32_t(sizeof(TtDsv41PfHeldBases)))
constexpr uint32_t dsv41_pf_stamp(uint32_t i) {
    return TT_DSV41_PF_STAMPS_ADDR + i % TT_DSV41_PF_STAMP_LINES * uint32_t(sizeof(TtDsv41PfUnitStamp));
}
static_assert(sizeof(TtDsv41PfUnitStamp) == 16u && TT_DSV41_PF_STAMPS_ADDR % 16u == 0u &&
                  TT_DSV41_PF_STAMP_LINES <= TT_DSV41_PF_TAKEN_LINES &&
                  dsv41_pf_stamp(TT_DSV41_PF_STAMP_LINES - 1u) + sizeof(TtDsv41PfUnitStamp) <= TT_EP32_JOB_ADDR,
              "a member's stamps, a line of its record each, between its held experts' bases and the job");

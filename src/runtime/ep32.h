// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// EP32 firmware (brisc.cpp built with TT_FW_EP32), shared by the host and the image. Its L1 follows the
// single-user firmware's BFP8 stage buffers, which it reuses.
#pragma once

#include "fw/eth_abi.h"

#include <stdint.h>

// The layer's shapes, which every structure below is sized from: TT_EP32_CHIPS chips of TT_EP32_CHIP_EXPERTS experts,
// each chip owning TT_EP32_CHIP_USERS users in pairs, each user routed to its TT_EP32_TOP_K experts. A kernel written
// for one value asserts it.
#define TT_EP32_CHIPS 32u
#define TT_EP32_CHIP_EXPERTS 4u
#define TT_EP32_EXPERTS (TT_EP32_CHIPS * TT_EP32_CHIP_EXPERTS)
#define TT_EP32_CHIP_USERS 4u
#define TT_EP32_PAIRS (TT_EP32_CHIP_USERS / 2u)
#define TT_EP32_TOP_K 4u
#define TT_EP32_K_TILES TT_MVMUL_K_TILES

// The firmware image's end (its link limit in rules.py); L1 from it to TT_EP32_ROWS_ADDR is the jobs'.
#define TT_EP32_IMAGE_END 0x18000u
// A chip's row table (TtEp32SizeJob), where every worker of the chip may take it.
#define TT_EP32_ROWS_ADDR 0x7E000u
#define TT_EP32_JOB_ADDR 0x7F000u
#define TT_EP32_RESULT_ADDR 0x7F200u
// Where a worker's NoC atomic on an arrival counter returns the counter's old value, unread.
#define TT_EP32_COUNT_RESULT_ADDR (TT_EP32_RESULT_ADDR + 16u)
// A worker's program: the job at TT_EP32_JOB_ADDR, then up to TT_EP32_PROGRAM_JOBS more in slots of
// TT_EP32_JOB_BYTES, ending at the first whose kind is 0. Only the first waits for the start; each later job starts
// when the one before it ends and waits for its own inputs. The wall clock at each job's end goes to the job's word of
// TT_EP32_ENDS_ADDR.
#define TT_EP32_JOB_BYTES (TT_EP32_RESULT_ADDR - TT_EP32_JOB_ADDR)
#define TT_EP32_ENDS_ADDR (TT_EP32_COUNT_RESULT_ADDR + 16u)
// The running job's nonce, the source of the flags it sends.
#define TT_EP32_NONCE_ADDR (TT_EP32_ENDS_ADDR + 32u)
// A MoE job's profile (TtEp32MoeJob): per strip, the wall clock when it landed and when its inputs were there.
#define TT_EP32_PROFILE_ADDR (TT_EP32_NONCE_ADDR + 16u)
// Below the row table, past every role's L1 (tt_ep32_l1.cpp).
#define TT_EP32_PROGRAM_ADDR 0x7C000u
#define TT_EP32_PROGRAM_JOBS 6u
// The jobs whose loads a worker publishes (TtEp32Layer publish): word i holds job i's nonce once they have landed.
#define TT_EP32_LOADED_ADDR (TT_EP32_PROFILE_ADDR + 2u * 3u * TT_EP32_MAX_UNITS * 4u)
// The 16 bytes a worker reads another's loaded words through (TtEp32Pull).
#define TT_EP32_PULL_SCRATCH_ADDR (TT_EP32_LOADED_ADDR + 32u)
// Where the worker is, for a host reporting a hang (TtEp32Mark).
#define TT_EP32_MARK_ADDR (TT_EP32_PULL_SCRATCH_ADDR + 16u)
// The row table's flag.
#define TT_EP32_ROWS_READY_ADDR 0x7FE00u
// A worker's layer (TtEp32Layer): first its `arms` landings armed, each `bytes` from addr in packets of `packet` bytes
// (TT_EP32_LANDING_SENTINEL), as the host arms them for the first layer; then its DRAM loads, each `bytes` from
// dram_addr on its mirror's channel, dram_coord, to l1_addr, issued as the layer begins, in their order; job `job` of
// the layer's program (0 the first) waits for it before it begins, each job's loads under transaction
// TT_EP32_LOAD_ID + job, the jobs past TT_EP32_LOAD_IDS sharing the last (an earlier job then waits for a later's
// loads too). The loads of each job in the `publish` mask are waited as soon as issued, and the job's nonce
// then goes to its TT_EP32_LOADED_ADDR word, for the workers that pull them instead of reading DRAM (TtEp32Pull); the
// publishing depends on DRAM alone, so pulls cannot wait in a cycle. With a next_addr, another layer follows once the
// program is done and
// the word at done_addr holds done_nonce (the chip's MoE done, TtEp32SizeJob; at once with no done_addr): the worker
// loads that layer's first job, program and TtEp32Layer from next_addr plus their L1 addresses on dram_coord, then
// runs it as this one, without waiting for a start.
#define TT_EP32_LOADS_ADDR (TT_EP32_ROWS_READY_ADDR + TT_EP32_FLAG_STRIDE)
#define TT_EP32_LOADS 20u
#define TT_EP32_ARMS 2u
#define TT_EP32_PULLS 2u
#define TT_EP32_LOAD_ID 10u
#define TT_EP32_LOAD_IDS 6u
#define TT_EP32_INPUT_ADDR 0x80000u
#define TT_EP32_INPUT_END 0x150000u
#define TT_EP32_OUTPUT_ADDR 0x150000u
#define TT_EP32_OUTPUT_END 0x180000u
// A worker's strips come from at most this many matrices: its chip's 4 experts' gate/up and down.
#define TT_EP32_MAX_GROUPS 8u
// The job a worker runs, the third word of every job.
#define TT_EP32_KIND_EXPERTS 1u
#define TT_EP32_KIND_ATTN_CHUNK 2u
#define TT_EP32_KIND_ATTN 3u
#define TT_EP32_KIND_ATTN_MERGE 4u
#define TT_EP32_KIND_MATMUL_PROBE 5u
#define TT_EP32_KIND_NORM 6u
#define TT_EP32_KIND_ROUTER 7u
#define TT_EP32_KIND_MOE 8u
#define TT_EP32_KIND_HUB 9u
#define TT_EP32_KIND_QKV 10u
#define TT_EP32_KIND_O 11u
#define TT_EP32_KIND_HEAD 12u
#define TT_EP32_KIND_GATHER 13u
#define TT_EP32_KIND_PICK 14u
#define TT_EP32_KIND_SIZE 15u
#define TT_EP32_KIND_SPREAD 16u
#define TT_EP32_KIND_GATE 17u
#define TT_EP32_KIND_TOP 18u
#define TT_EP32_KIND_SPILL 19u
#define TT_EP32_KIND_PLACE 20u
#define TT_EP32_KIND_MOE_ROWS 21u
#define TT_EP32_KIND_ROUTE_SOURCE 22u
#define TT_EP32_KIND_ROUTE_DRAIN 23u
#define TT_EP32_KIND_ROUTE 24u
#define TT_EP32_KIND_LAND 25u
// 26 is dsv41.h's.
#define TT_EP32_KIND_PUMP_HUB 27u
#define TT_EP32_TOP_SENDS 8u

// Expert job: the worker streams `strips` BFP8 strips (16 output rows by K = 2880), `weight_stride` apart from
// `weight_addr` at `weight_coord`, grouped by matrix. Group g's `group_strips[g]` strips apply to its `tokens[g]`
// tokens, a multiple of TT_EP32_TOKEN_BLOCK, at `input_addr[g]` in blocks of TT_EP32_TOKEN_BLOCK tokens, each
// [180 K chunks][16 tokens][16] bf16. Strip s of the group adds its [tokens][16] bf16 outputs to output_addr[g] +
// s * tokens * 32, where the bias already is. The worker starts once `start` is set and the wall clock has reached it,
// and streams its strips `repeats` times, each pass adding to the outputs again.
#define TT_EP32_TOKEN_BLOCK 16u
// A block of tokens over K = 16 k_tiles.
#define TT_EP32_TOKEN_BLOCK_BYTES(k_tiles) ((k_tiles) * TT_EP32_TOKEN_BLOCK * 16u * 2u)
// An expert's block of tokens over the model's K.
#define TT_EP32_EXPERT_BLOCK_BYTES TT_EP32_TOKEN_BLOCK_BYTES(TT_EP32_K_TILES)
struct TtEp32ExpertJob {
    uint32_t nonce;
    uint32_t start;
    uint32_t kind;
    uint32_t repeats;
    uint32_t weight_coord;
    uint32_t weight_addr;
    uint32_t weight_stride;
    uint32_t strips;
    uint32_t groups;
    uint32_t group_strips[TT_EP32_MAX_GROUPS];
    uint32_t tokens[TT_EP32_MAX_GROUPS];
    uint32_t input_addr[TT_EP32_MAX_GROUPS];
    uint32_t output_addr[TT_EP32_MAX_GROUPS];
};

// MoE job, a chip's experts in real use, `blocks` blocks of TT_EP32_TOKEN_BLOCK tokens per expert, each expert's
// blocks `blocks` * TT_EP32_EXPERT_BLOCK_BYTES apart (its slot): the worker streams `units` gate/up units, each the
// gate strip and then the up strip of one K chunk of one expert's hidden layer, then `downs` down strips, as
// TtEp32ExpertJob streams its strips. Unit u, of expert unit_expert[u] and chunk unit_chunk[u], reads the expert's
// tokens at its slot from input_addr, each block 8 pairs as the owners' normed users are gathered
// (TT_EP32_INPUT_PAIRS), once the nonce is at input_ready_addr + e * TT_EP32_FLAG_STRIDE with the expert's pair count
// in the word after it, and for each block b holding them (more than `blocks` fails TT_EP32_ERROR_EXPERT_PAIRS) adds
// block b's gate and
// up outputs, [16 tokens][16] bf16, to tiles u * blocks + b and (units + u) * blocks + b of 512 bytes from gate_addr,
// where the biases are. The biases arrive as one row of 16 bf16 per strip at bias_addr, the gate rows, the up rows,
// then the down rows, and the job copies each over its strip's tiles before it streams. Their SwiGLU, block b staged at
// tile b from stage_addr, is chunk unit_chunk[u] of the expert's hidden layer, at its slot from hidden_addr on the
// expert's hub, hub[e], whose arrival counter at count_addr + e * TT_EP32_FLAG_STRIDE (TtEp32HubJob) it then adds one
// to. Down strip d, of expert down_expert[d], waits for the nonce at ready_addr + e * TT_EP32_FLAG_STRIDE, then reads
// the hidden layer at the same address and adds block b's outputs to tile d * blocks + b from down_addr. With
// rows_coord, once the nonce is at rows_ready_addr, each token's outputs of strip down_strip[d] go to where its row
// goes (TtEp32SizeJob, the table at rows_addr, whose expert is expert_base + e: a job's experts are its group's, by
// their slot in it), and the job adds one at rows_count_addr on rows_coord once they have landed. Each strip leaves two
// wall-clock words at TT_EP32_PROFILE_ADDR: when it landed, and when its tokens or hidden layer had too. The strips
// stream through the `stages` buffers at stage_slot[], TT_EP32_MOE_FLIGHT reads at a time, the reader reading ahead
// into free buffers while it waits for tokens or a hidden layer. With prefetch_after, strips 1 to TT_EP32_MOE_FLIGHT
// are read as soon as an earlier job of the program ends, the ring's L1 free from then (strip 0 waits for this job: an
// RS8 gather in between waits for its transaction, stage 0's).
// An expert routed more pairs than its blocks hold (the third word at its input_ready_addr, every pair routed to it)
// takes one round per `blocks` of them, round r's tokens and hidden layer flagged with tt_nonce_add(nonce, r) (its
// hub's TtEp32SpillJob for r past 0). The job streams its strips once per round of its experts' most, each round's
// strips of an expert with no such round skipped, copying the biases over the tiles again, and sends each round's down
// outputs to the rows from r * blocks * TT_EP32_TOKEN_BLOCK on. Once a round's down strips are done, it adds one at
// downs_addr + e * TT_EP32_FLAG_STRIDE on hub[e] for each expert e with a round after it whose down strips it streams.
// With rounds_addr, each round's down outputs of the experts with a round after it go to rounds_addr + (round * downs +
// d) * blocks * tile in DRAM at rounds_coord before the next round's take their tiles. Of kind TT_EP32_KIND_MOE_ROWS,
// after the MoE job, which sent none, it only sends the rows of the table whose flag is its nonce, as a wave's: an
// expert's last round's from their tiles, its earlier rounds' read back from rounds_addr over the gate and up tiles
// (an expert of more than one round with no rounds_addr fails TT_EP32_ERROR_WAVE_ROUNDS). With a done_coord, the MoE
// job adds one at done_addr there once it is done (the chip's MoE done with the L1 a launch's next image reuses,
// TtEp32Layer).
#define TT_EP32_MAX_UNITS 16u
#define TT_EP32_MOE_STAGES 8u
#define TT_EP32_MOE_FLIGHT 2u
// A reader's L1 holds TT_EP32_READER_BLOCKS blocks of its experts' tokens and as many of their hidden layers, each of
// its experts taking `blocks` of them, at most TT_EP32_EXPERT_BLOCKS.
#define TT_EP32_READER_BLOCKS 4u
#define TT_EP32_EXPERT_BLOCKS 4u
#define TT_EP32_EXPERT_TOKENS (TT_EP32_EXPERT_BLOCKS * TT_EP32_TOKEN_BLOCK)
#define TT_EP32_EXPERT_PAIRS (TT_EP32_EXPERT_TOKENS / 2u)
// Every pair an expert can be routed: each chip's. The pairs past its blocks spill (TtEp32SpillJob).
#define TT_EP32_EXPERT_SLOTS (TT_EP32_CHIPS * TT_EP32_PAIRS)
#define TT_EP32_EXPERT_ROWS (2u * TT_EP32_EXPERT_SLOTS)

// Dispatch (AG32): each owner chip's message, its users' normed x in pairs (TT_EP32_INPUT_PAIRS) and then their
// routing, TtEp32Route at TT_EP32_ROUTE_OFFSET, padded so that the message splits into TT_EP32_DISPATCH_PIECES equal
// pieces whose last 32 bytes hold no routing (TT_EP32_LANDING_SENTINEL).
#define TT_EP32_DISPATCH_PIECES 4u
#define TT_EP32_ROUTE_OFFSET TT_EP32_PAIRS_BYTES
#define TT_EP32_DISPATCH_BYTES (TT_EP32_ROUTE_OFFSET + 512u)
struct TtEp32Route {
    uint32_t expert[TT_EP32_CHIP_USERS][TT_EP32_TOP_K]; // Each user's top k, global expert indices in rank order.
};

// The place of (user u, rank k) among an owner's rows from `chip`, in (user, rank) order, `expert(u, k)` giving each
// user's top k (TtEp32SizeJob).
template<typename F> inline uint32_t tt_ep32_route_row(F expert, uint32_t chip, uint32_t u, uint32_t k) {
    uint32_t place = 0;
    for (uint32_t i = 0; i < TT_EP32_TOP_K * u + k; ++i) {
        place += expert(i / TT_EP32_TOP_K, i % TT_EP32_TOP_K) / TT_EP32_CHIP_EXPERTS == chip;
    }
    return place;
}

#define TT_EP32_PICK_MESSAGES 4u
static_assert(TT_EP32_PICK_MESSAGES * TT_EP32_PAIRS <= 32u, "a pick's pairs are bits of a word");
// Where an expert's token came from: user `user` of owner chip `source`, its rank `rank` of the user's top 4, the flag
// being the nonce. An expert's map has an entry per token, [TT_EP32_EXPERT_ROWS], whose user may not be routed to it (a
// pair's partner, its rank then unset).
struct TtEp32MapEntry {
    uint32_t nonce;
    uint32_t source;
    uint32_t user;
    uint32_t rank;
};
static_assert(sizeof(TtEp32MapEntry) == 16u);

// Pick job, on a worker the dispatch lands on: `messages` messages, `message_bytes` apart from message_addr, from
// owner chips source[m]. Once each has landed (its TT_EP32_DISPATCH_PIECES pieces' sentinels), every pair holding a
// user routed to this chip's expert e (global index first_expert + e) goes to a slot of e's block on e's hub, hub[e]:
// the job adds its count of such pairs to the counter at slot_addr + e * TT_EP32_FLAG_STRIDE there and takes the slots
// from the value before. A pair goes to block_addr[e] + slot * TT_EP32_PAIR_BYTES, or past expert_pairs to
// spill_addr[e] + (slot - expert_pairs) * TT_EP32_PAIR_BYTES in DRAM at spill_coord[e] (TtEp32SpillJob),
// and its users' TtEp32MapEntry, staged at stage_addr, to map_addr + (e * TT_EP32_EXPERT_ROWS + 2 * slot) *
// TT_EP32_FLAG_STRIDE on map_coord, as does each message's routing to routes_addr + source * sizeof(TtEp32Route).
// Once they have landed, it adds one at done_addr + e * TT_EP32_FLAG_STRIDE on each hub, which then broadcasts the
// block's pairs (TtEp32HubJob, units_addr), and one at map_count_addr on map_coord. A slot past
// TT_EP32_EXPERT_SLOTS fails the job (TT_EP32_ERROR_EXPERT_PAIRS). Message own_message, if not
// TT_XFER_NONE, is this chip's own, written by its producers in place, which add one at own_count_addr: the job waits
// for own_count of them instead of the message's sentinels.
struct TtEp32PickJob {
    uint32_t nonce;
    uint32_t start;
    uint32_t kind;
    uint32_t message_addr;
    uint32_t messages;
    uint32_t message_bytes;
    uint32_t source[TT_EP32_PICK_MESSAGES];
    uint32_t first_expert;
    uint32_t hub[TT_EP32_CHIP_EXPERTS];
    uint32_t slot_addr;
    uint32_t map_coord;
    uint32_t map_addr;
    uint32_t routes_addr;
    uint32_t map_count_addr;
    uint32_t own_message;
    uint32_t own_count_addr;
    uint32_t own_count;
    uint32_t done_addr;
    uint32_t expert_pairs;
    uint32_t block_addr[TT_EP32_CHIP_EXPERTS];
    uint32_t stage_addr;
    uint32_t spill_coord[TT_EP32_CHIP_EXPERTS];
    uint32_t spill_addr[TT_EP32_CHIP_EXPERTS];
};
struct TtEp32MoeJob {
    uint32_t nonce;
    uint32_t start;
    uint32_t kind;
    uint32_t weight_coord;
    uint32_t weight_addr;
    uint32_t weight_stride;
    uint32_t units;
    uint32_t downs;
    uint32_t input_addr;
    uint32_t gate_addr;
    uint32_t hidden_addr;
    uint32_t count_addr;
    uint32_t ready_addr;
    uint32_t down_addr;
    uint32_t stage_addr;
    uint32_t input_ready_addr;
    uint32_t hub[TT_EP32_CHIP_EXPERTS];
    uint32_t unit_expert[TT_EP32_MAX_UNITS];
    uint32_t unit_chunk[TT_EP32_MAX_UNITS];
    uint32_t down_expert[TT_EP32_MAX_UNITS];
    uint32_t down_strip[TT_EP32_MAX_UNITS];
    uint32_t rows_addr;
    uint32_t rows_ready_addr;
    uint32_t rows_coord;
    uint32_t rows_count_addr;
    uint32_t stages;
    uint32_t stage_slot[TT_EP32_MOE_STAGES];
    uint32_t expert_base;
    uint32_t blocks;
    uint32_t prefetch_after; // With 1 + job j of the program, strips 1 on read ahead once job j ends.
    uint32_t bias_addr;
    uint32_t downs_addr;
    uint32_t done_coord;
    uint32_t done_addr;
    uint32_t rounds_coord;
    uint32_t rounds_addr;
};

// Hub job (an expert's hidden layer for TtEp32MoeJob, the O projection's input for TtEp32OJob): once the arrival
// counter at count_addr reaches `count` (each producer adds one with a NoC atomic once its data has landed, and the hub
// zeroes it for the next step), and with free_count once the counter at free_addr reaches that (the workers done with
// what the broadcast overwrites, zeroed likewise), the `bytes` at data_addr go to dst_addr on every worker of `rect` (a
// broadcast rectangle on NoC 1 of `tiles` Tensix tiles) in `parts` equal parts. With `ready_flags`, part p is followed
// by the nonce to ready_addr + p * TT_EP32_FLAG_STRIDE there once it has landed; without, the parts go out back to back
// and the workers watch their packets land (TT_EP32_LANDING_SENTINEL). Broadcasts reserve their path when `reserve` is
// set, as hubs broadcasting at once must (tt-isa-documentation); a lone hub's go faster without. With `both_nocs` each
// part's halves go on NoC 1 and NoC 0 at once. With units_addr, `bytes` is per unit and the data is as many units as
// the word there holds once the counter is full (with per_unit, as many as hold that many items, per_unit to a unit),
// which the hub then zeroes; it sends at most max_units, and more fails TT_EP32_ERROR_EXPERT_PAIRS unless `spill` (the
// rest are TtEp32SpillJob's). Each ready flag is then {nonce, units sent, units counted}, staged at ready_addr on the
// hub, which is in `rect`. With `watch`, the hub waits instead for
// the data's packets of `watch` bytes to land (TT_EP32_LANDING_SENTINEL), broadcasts them to dst_addr, and arms them
// again once they have gone. With tokens_from (units_addr and a per_unit of 2), the items are single tokens staged a
// row each (TT_EP32_TOKEN_ROW_BYTES) from tokens_from, with 384 bytes to spare past the last, and the hub first packs
// the ones its units hold into the halves of the pairs at data_addr (TT_EP32_INPUT_PAIRS). With a done_coord, it then
// adds one at done_addr there: with `watch`, its landing is armed for the next use (TtEp32GateJob count).
struct TtEp32HubJob {
    uint32_t nonce;
    uint32_t start;
    uint32_t kind;
    uint32_t count;
    uint32_t count_addr;
    uint32_t data_addr;
    uint32_t bytes;
    uint32_t parts;
    uint32_t ready_flags;
    uint32_t ready_addr;
    uint32_t rect;
    uint32_t tiles;
    uint32_t reserve;
    uint32_t both_nocs;
    uint32_t units_addr;
    uint32_t max_units;
    uint32_t per_unit;
    uint32_t watch;
    uint32_t dst_addr;
    uint32_t spill;
    uint32_t free_addr;
    uint32_t free_count;
    uint32_t tokens_from;
    uint32_t done_coord;
    uint32_t done_addr;
};

// Spill job, on an expert's hub after its TtEp32HubJob for the hidden layer: the expert's rounds past the first
// (TtEp32MoeJob), `total` pairs routed to it (the third word of the ready flag at token_ready_addr, which its tokens'
// hub job sent), `pairs` a round. Round r's pairs, from spill_addr + (r - 1) * pairs * TT_EP32_PAIR_BYTES in DRAM at
// spill_coord, go to token_addr on the hub once round r - 1's hidden layer has gone (every reader done with that
// round's tokens), then to every worker of `rect` (`tiles` Tensix tiles), followed by the ready flag
// {tt_nonce_add(nonce, r), round r's pairs, total} at token_ready_addr. Once `chunks` have added one at count_addr
// (round r's hidden layer) and `downs` at downs_addr (every reader done with round r - 1's), the hidden layer's blocks
// holding round r's pairs go from hidden_addr to every worker of `rect`, followed by {tt_nonce_add(nonce, r), blocks}
// at hidden_ready_addr. The job adds its rounds past the first to the word at stats_addr and keeps the most `total` it
// has seen in the word after, over the launch. With tokens_from, the spill holds single tokens a row each
// (TtEp32PlaceJob) and a round's are staged at tokens_from, then packed into the halves of its pairs at token_addr
// (TtEp32HubJob tokens_from).
struct TtEp32SpillJob {
    uint32_t nonce;
    uint32_t start;
    uint32_t kind;
    uint32_t pairs;
    uint32_t spill_coord;
    uint32_t spill_addr;
    uint32_t token_addr;
    uint32_t token_ready_addr;
    uint32_t chunks;
    uint32_t count_addr;
    uint32_t downs;
    uint32_t downs_addr;
    uint32_t hidden_addr;
    uint32_t hidden_ready_addr;
    uint32_t rect;
    uint32_t tiles;
    uint32_t stats_addr;
    uint32_t tokens_from;
};

// O job: TT_EP32_O_STRIPS BF16 strips (K 512) of the O projection against block `block` of 16 of the ring's 32 tokens
// in pairs at input_addr (TtEp32AttnMergeJob's outputs, gathered), once the block's packets of `packet_bytes` from the
// hub have landed (TT_EP32_LANDING_SENTINEL). The strips are in L1 at strip_addr by K tile, then strip, so that one
// unpack takes a K tile of each: [32 K tiles][3 strips][BF16 tile]. Their FP32 outputs, [3 strips][16 tokens][16], go
// onto the FP32 values at output_addr, and then go out as the `sends` TtEp32Sends listed at send_addr (RS8's pieces),
// followed by the `counts` TtEp32Counts listed at count_list_addr; with go_addr, once the word there holds the nonce
// (TtEp32GateJob). With `rearm` (the worker's last job on the input),
// the worker then sets the sentinels again for the next step, and with free_coord adds one to the counter at free_addr
// there (TtEp32HubJob free_count). Each block's 180 strips take 60 jobs; a block unpacked once for 3 strips leaves a
// worker 2 KB a K tile to unpack, not 3 KB.
#define TT_EP32_O_K_TILES 32u
#define TT_EP32_O_TOKENS 32u
#define TT_EP32_O_STRIPS 3u
#define TT_EP32_O_STRIPS_BYTES (TT_EP32_O_STRIPS * TT_EP32_O_K_TILES * 512u)
#define TT_EP32_O_OUT_BYTES (TT_EP32_O_STRIPS * TT_EP32_TOKEN_BLOCK * 16u * 4u)
struct TtEp32OJob {
    uint32_t nonce;
    uint32_t start;
    uint32_t kind;
    uint32_t packet_bytes;
    uint32_t block;
    uint32_t strip_addr;
    uint32_t input_addr;
    uint32_t output_addr;
    uint32_t send_addr;
    uint32_t sends;
    uint32_t count_list_addr;
    uint32_t counts;
    uint32_t rearm;
    uint32_t free_coord;
    uint32_t free_addr;
    uint32_t go_addr;
};

// A worker's writes of its outputs to their consumers (NoC 1): `bytes` from its L1 at `src` to `dst` on the worker at
// `coord`. Once all of a list's writes have landed, each TtEp32Count adds one to the word at `addr` on the tile at
// `coord` with a NoC atomic: an arrival counter, or an Ethernet piece's first tail line (eth_abi.h).
struct TtEp32Send {
    uint32_t src;
    uint32_t coord;
    uint32_t dst;
    uint32_t bytes;
};

struct TtEp32Count {
    uint32_t coord;
    uint32_t addr;
};

// Gather job: once `count` producers have added one at count_addr (TtEp32Count), the `bytes` at piece_addr and a
// 32-byte tail go to dst_addr on the tile at dst_coord in one write: an Ethernet piece counted as one producer, its
// tail's first line holding 1 and its second `tag` (eth_abi.h). Many producers' small writes into an ETH tile take its
// NIU about 20 us a step; into Tensix tiles, gathered, one write each. With a go_addr, the write waits until the word
// there holds the job's nonce (TtEp32GateJob).
struct TtEp32GatherJob {
    uint32_t nonce;
    uint32_t start;
    uint32_t kind;
    uint32_t count_addr;
    uint32_t count;
    uint32_t piece_addr;
    uint32_t bytes;
    uint32_t dst_coord;
    uint32_t dst_addr;
    uint32_t tag;
    uint32_t go_addr;
};

// Size job: the combine's transport, transfer `run` of this chip's ETH ends (eth_abi.h), a sized all-to-all in the
// slots from slot_base to slot_end, its TX slots packed in the first half and each piece's RX slot at the same offset
// in the second. A piece carries an owner chip's expert outputs from the chip holding their experts, `row_bytes` each:
// every (user, rank) of the owner's 4 users whose expert is on the source chip, in (user, rank) order. How many is
// known only on the device, from every owner chip's TtEp32Route at routes_addr; the job leaves the rows landing here
// from each source chip at counts_addr, a word each. The host plans the routes: the shape at shape_addr is
// a word holding `ends`, then a TtEp32SizeEnd per end, then every end's TX entries in stream order (TtEp32SizeTx), then
// every end's RX entries (TtEp32SizeRx), where pair is source * chips + dest, push a TX entry's index on this chip in
// that order or TT_XFER_NONE, and land 1 for a piece that lands here, then the plan's every link on every chip: a word
// holding their count, then per link the pairs both its directions carry, a word and their 16-bit pairs (padded to a
// word). Every chip finds the same fewest rounds (up to TT_EP32_SIZE_MAX_ROUNDS) in which each link carries a round's
// pieces within the slots, a pair's rows split in turn, ceil(rows / rounds) a round; the transfer runs that many rounds
// (TtXferConfig rounds). A piece's first round's rows go into its TX slot and a later round's to DRAM at stage_dram
// on stage_coord, which the job copies into the round's slot once every end has finished the round before. A piece's
// round lands its rows in place, the round with its last rows with the tail, and takes the piece's tag in that round
// and TT_EP32_SIZE_ROUND_TAGS * (r + 1) more in round r otherwise. The
// job packs each end's slots, writes its lists (TtXferTx, TtXferRx, tags list_nonce + piece + 1, the transfer's
// first layer's, eth_abi.h) to its
// TT_XFER_LIST_ADDR(run) and their places and counts to its config, leaving out pieces with no rows, which every chip
// knows from the same counts, and posts each end's start on the end's clock (clock_offset). Every source's rows land at
// land_addr on land_coord in source order, each source's followed by a tail that shows them landed, within land_bytes
// (TT_EP32_ERROR_SIZE_LAND, which starts nothing). Lists are staged at
// stage_addr; an end's TX slots pack from slot_base and its RX slots against slot_end, and pieces that pass the slots
// in every round up to the most fail the job (TT_EP32_ERROR_SIZE_SLOTS, each end's TX and RX bytes left at
// TT_EP32_PROFILE_ADDR) and start nothing. The lists are built while the
// ends may still be busy: the job then leaves its wall clock at built_addr and writes no lists, configs or starts until
// the wall clock passes the nonzero word at go_addr, which it clears (with a go_addr; 0 has it go on).
//
// It starts once `pickers` have added one at maps_count_addr (TtEp32PickJob). The rows come from producers. From the
// experts' maps at maps_addr ({nonce, source, user} per token, as TtEp32PickJob leaves them), the job writes where each
// token of each of this chip's experts goes (global first_expert + e) to rows_addr, [expert][TT_EP32_EXPERT_ROWS]
// TtEp32Row: into its piece's TX slot, or for this chip's own users straight to their landing. Once each of its ends
// has left its result of transfer wait_run (if not TT_XFER_NONE; its nonce is then wait_nonce), as the slots may be
// shared (eth_abi.h), it broadcasts that table to rows_addr and then the nonce to rows_ready_addr on the `rows_tiles`
// tiles of rows_rect (NoC 1), if any. Once `producers` have added one at rows_count_addr, it writes the tail of each of
// its pieces (tags nonce + piece + 1) and of its own users' landing, and then broadcasts the nonce to done_addr on the
// same tiles, if any: the chip's MoE is done with the L1 the next layer reuses (TtEp32Layer).
//
// With `dispatch` it is the dispatch's transport instead, the combine's transposed: a piece carries the source chip's
// (user, rank) rows whose expert is on the dest chip, in (user, rank) order. The table at rows_addr is where each of
// this chip's users' rows goes, [user][rank] TtEp32Row, and maps_count_addr counts the routes' arrivals; the maps are
// not read. Each source's tail on land_coord is armed (TT_EP32_LANDING_SENTINEL) before the ends start, from the stage,
// for TtEp32PlaceJob. With routes_message, owner o's routes are at routes_addr + o * routes_message: every other
// owner's land as an all-gather's message of that many bytes, shown landed by its last 32 (TT_EP32_LANDING_SENTINEL),
// which the job arms again once it has them, and this chip's are written in place by producers that add one at
// maps_count_addr.
//
// With `waves` past 1 the job is one wave's round of the transfer (TtXferConfig rounds `waves`), run once per wave
// (TtEp32Layer waves) with `wave` patched: the wave's routes, counts, lists and row table, its tags
// TT_EP32_SIZE_ROUND_TAGS * wave on, after every end has left transfer wait_run's result, if any (wait_nonce, patched
// per wave when that transfer runs its rounds in turn with this one: TtXferLoop joined), and the row table's flag the
// nonce plus the wave. A wave must fit one round. With a wave_wait_run (TT_XFER_NONE for none), a wave past the first
// waits instead for that transfer's round wave - 1 (wave_wait_nonce, its last round's nonce, less waves - wave): the
// transfer run before this one's next round on the ends, or this one's own (wave_wait_run `run`). With free_count, a
// wave first takes that many at free_addr: its landing's consumers are done with the wave before's (TtEp32SpreadJob).
// The combine's table holds only the wave's tokens, a map entry's user wave * TT_EP32_CHIP_USERS on.
#define TT_EP32_SIZE_ENDS 12u                        // ETH ends on a chip.
#define TT_EP32_ROUTE_RINGS (TT_EP32_SIZE_ENDS + 1u) // A routed job's rings: the ends' and the chip's own.
#define TT_EP32_SIZE_MAX_TX 1024u
#define TT_EP32_SIZE_MAX_ROUNDS 16u
#define TT_EP32_SIZE_ROUND_TAGS 1024u // Past every piece's tag: pieces are pairs of chips.
static_assert(TT_EP32_CHIPS * TT_EP32_CHIPS <= TT_EP32_SIZE_ROUND_TAGS);
struct TtEp32SizeEnd {
    uint32_t coord;
    uint32_t clock_offset; // How far the end's wall clock runs ahead of the planner's, at most.
    uint32_t tx_streams;
    uint32_t rx_streams;
    uint32_t tx_count[TT_XFER_STREAMS];
    uint32_t rx_count[TT_XFER_STREAMS];
};
struct TtEp32SizeTx {
    uint32_t pair;
    uint32_t piece;
};
struct TtEp32SizeRx {
    uint32_t pair;
    uint32_t piece;
    uint32_t land;
    uint32_t push[TT_XFER_PUSHES];
};
struct TtEp32Row {
    uint32_t coord; // TT_XFER_NONE for a token none of whose user's top 4 is this expert.
    uint32_t addr;
};
// Gate job, for a transfer whose slots overlap the one before's (eth_abi.h): once each of the chip's `ends` ETH ends
// at end_coord has left its result of transfer wait_run (none for TT_XFER_NONE), whose nonce is then wait_nonce, and
// with `count`, once that many consumers of the
// transfer's last landings have added one at count_addr, it presets the tail of each of the `tails` own pieces of
// transfer `run` on the chip, all counted (first line zero, tail_tag at the second, at tail_addr on tail_coord), posts
// the start of `run` on the first `posts` ends on each one's clock (clock_offset ahead of this worker's), and then
// writes its nonce to go_addr on each of the `waiters` tiles at waiter_coord, the pieces' producers (TtEp32NormJob),
// and broadcasts it there to the go_tiles tiles of go_rect (NoC 1), if any (TtEp32GatherJob). The tails, a 16-byte read
// and the starts are staged at stage_addr, TT_EP32_GATE_STAGE_BYTES.
#define TT_EP32_GATE_TAILS 24u
#define TT_EP32_GATE_WAITERS 16u
#define TT_EP32_GATE_STAGE_BYTES ((2u * TT_EP32_GATE_TAILS + 1u + TT_EP32_SIZE_ENDS) * 16u)
struct TtEp32GateJob {
    uint32_t nonce;
    uint32_t start;
    uint32_t kind;
    uint32_t run;
    uint32_t wait_run;
    uint32_t wait_nonce;
    uint32_t ends;
    uint32_t posts;
    uint32_t tails;
    uint32_t waiters;
    uint32_t stage_addr;
    uint32_t go_addr;
    uint32_t go_rect;
    uint32_t go_tiles;
    uint32_t count_addr;
    uint32_t count;
    uint32_t end_coord[TT_EP32_SIZE_ENDS];
    uint32_t clock_offset[TT_EP32_SIZE_ENDS];
    uint32_t waiter_coord[TT_EP32_GATE_WAITERS];
    uint32_t tail_coord[TT_EP32_GATE_TAILS];
    uint32_t tail_addr[TT_EP32_GATE_TAILS];
    uint32_t tail_tag[TT_EP32_GATE_TAILS];
};

struct TtEp32SizeJob {
    uint32_t nonce;
    uint32_t start;
    uint32_t kind;
    uint32_t shape_addr;
    uint32_t counts_addr;
    uint32_t chips;
    uint32_t chip;
    uint32_t row_bytes;
    uint32_t land_coord;
    uint32_t land_addr;
    uint32_t stage_addr;
    uint32_t built_addr;
    uint32_t go_addr;
    uint32_t routes_addr;
    uint32_t maps_addr;
    uint32_t first_expert;
    uint32_t rows_addr;
    uint32_t rows_rect;
    uint32_t rows_tiles;
    uint32_t rows_ready_addr;
    uint32_t rows_count_addr;
    uint32_t producers;
    uint32_t run;
    uint32_t slot_base;
    uint32_t slot_end;
    uint32_t maps_count_addr;
    uint32_t pickers;
    uint32_t list_nonce;
    uint32_t wait_run;
    uint32_t wait_nonce;
    uint32_t done_addr;
    uint32_t stage_coord;
    uint32_t stage_dram;
    uint32_t land_bytes;
    uint32_t dispatch;
    uint32_t routes_message;
    uint32_t wave;
    uint32_t waves;
    uint32_t wave_wait_run;
    uint32_t wave_wait_nonce;
    uint32_t free_addr;
    uint32_t free_count;
};

// Place job, on the worker the sized dispatch lands on (TtEp32SizeJob dispatch, land_addr, which armed each source's
// tail): once each source's rows have landed (their counts at counts_addr; sources with none skipped), row j of
// source o, owner o's j-th (user, rank) whose expert is on this chip (its routes at routes_addr), takes the next token
// slot of that expert, first_expert + e (owner o's routes route_bytes apart, TtEp32SizeJob routes_message): below
// hub_tokens the row goes to stage_addr + slot * TT_EP32_TOKEN_ROW_BYTES on hub[e], past them to spill_addr[e] + (slot
// - hub_tokens) * TT_EP32_TOKEN_ROW_BYTES in DRAM at spill_coord[e], and a slot past TT_EP32_EXPERT_ROWS fails the job
// (TT_EP32_ERROR_EXPERT_PAIRS). The experts' maps (a TtEp32MapEntry a slot, staged at map_stage as
// [expert][TT_EP32_EXPERT_ROWS]) go to map_addr and every owner's routes to map_routes_addr on map_coord. Once all have
// landed, each hub gets its expert's token count at units_addr + e * TT_EP32_FLAG_STRIDE (TtEp32HubJob tokens_from) and
// one added at done_addr + e * TT_EP32_FLAG_STRIDE, and map_coord one at map_count_addr.
//
// With `waves` past 1 it runs once per wave after the wave's size job (TtEp32SizeJob waves), `wave` patched: the
// experts' slots go on from the wave before's (their counts kept staged past the maps), a map's user is wave *
// TT_EP32_CHIP_USERS on, the wave's routes go to map_routes_addr + wave * map_routes_wave, and the maps, counts and
// adds wait for the last wave. With a free_coord, every wave but the last then adds one at free_addr there, done with
// its routes, which the next wave's may land over (TtEp32GateJob count).
struct TtEp32PlaceJob {
    uint32_t nonce;
    uint32_t start;
    uint32_t kind;
    uint32_t chips;
    uint32_t chip;
    uint32_t routes_addr;
    uint32_t counts_addr;
    uint32_t land_addr;
    uint32_t first_expert;
    uint32_t hub[TT_EP32_CHIP_EXPERTS];
    uint32_t stage_addr;
    uint32_t hub_tokens;
    uint32_t units_addr;
    uint32_t done_addr;
    uint32_t spill_coord[TT_EP32_CHIP_EXPERTS];
    uint32_t spill_addr[TT_EP32_CHIP_EXPERTS];
    uint32_t map_coord;
    uint32_t map_addr;
    uint32_t map_count_addr;
    uint32_t map_stage;
    uint32_t map_routes_addr;
    uint32_t route_bytes;
    uint32_t wave;
    uint32_t waves;
    uint32_t map_routes_wave;
    uint32_t free_coord;
    uint32_t free_addr;
};

// Head job: `strips` BF16 strips of the LM head (16 vocabulary rows by K = 2880), streamed `weight_stride` apart from
// `weight_addr` at `weight_coord` as TtEp32ExpertJob streams its strips through three stages from stage_addr, against
// the ring's TT_EP32_HEAD_TOKENS users in pairs at input_addr (the final norm, as AG8 lands it), once the
// `ready_count` flags from ready_addr, TT_EP32_FLAG_STRIDE apart, hold ready_nonce. Strip s adds its FP32 logits,
// [user][16], to output_addr + s * TT_EP32_HEAD_OUT_BYTES, which the job zeroes once its input is there; its rows start
// at first_row + s * row_step. The worker keeps each user's largest logit and its first row, and after its last strip
// writes user u's as {nonce, logit, row} from send_addr + u * TT_EP32_FLAG_STRIDE to top_addr + reader *
// TT_EP32_FLAG_STRIDE on the user's reducer at top_coord[u]. Worker `reader` below TT_EP32_HEAD_TOKENS is user
// `reader`'s reducer: of the `readers` records, the largest logit and on a tie the first row go to best_addr as {nonce,
// logit, row}, and with a gather_addr to gather_addr + reader * TT_EP32_FLAG_STRIDE on the worker at gather_coord,
// which then counts one at gather_count_addr (TtEp32TopJob). With a free_addr, a reducer then adds one at free_addr on
// free_coord: every reader is done with the input, which the next one may land over.
// With `inputs` past 1 a pass takes as many waves' inputs, input g input_stride * g from input_addr and the wave
// inputs - 1 - g before the job's own: its flags ready_stride * g from ready_addr at
// tt_nonce_add(ready_nonce, g + 1 - inputs), strip s's logits at output_addr + (s * inputs + g) *
// TT_EP32_HEAD_OUT_BYTES, its records and gathered bests those of its wave, a wave's (readers and TT_EP32_HEAD_TOKENS
// records) before the job's own per wave back, and its reducer's best at best_addr + g * TT_EP32_FLAG_STRIDE; the
// free then adds `inputs`. With `inputs` 0 the job does nothing: a later wave's pass takes its input.
#define TT_EP32_HEAD_TOKENS 32u
#define TT_EP32_HEAD_INPUTS 2u
#define TT_EP32_HEAD_OUT_BYTES (TT_EP32_HEAD_TOKENS * 16u * 4u)
struct TtEp32HeadJob {
    uint32_t nonce;
    uint32_t start;
    uint32_t kind;
    uint32_t weight_coord;
    uint32_t weight_addr;
    uint32_t weight_stride;
    uint32_t strips;
    uint32_t input_addr;
    uint32_t output_addr;
    uint32_t first_row;
    uint32_t row_step;
    uint32_t reader;
    uint32_t readers;
    uint32_t top_addr;
    uint32_t send_addr;
    uint32_t best_addr;
    uint32_t stage_addr;
    uint32_t ready_addr;
    uint32_t ready_count;
    uint32_t gather_coord;
    uint32_t gather_addr;
    uint32_t gather_count_addr;
    uint32_t ready_nonce;
    uint32_t free_coord;
    uint32_t free_addr;
    uint32_t inputs;
    uint32_t input_stride;
    uint32_t ready_stride;
    uint32_t top_coord[TT_EP32_HEAD_TOKENS];
};

// Top job, the ring's top-1 reduce on every chip: once the chip's `users` head reducers have each added one at
// count_addr, their bests gathered (TtEp32HeadJob), and the word at go_addr holds the job's nonce (TtEp32GateJob), the
// gathered records go out by the job's first `sends` writes (every slot of an all-gather that holds them, and this
// chip's own landing) and then its first `counts` additions. The lists sit in the job: a layer's loads land as it
// begins, before the head's L1 is free. Then each user's token from the `sources` chips' records of it, source s's at
// landing_addr + s * source_bytes + u * TT_EP32_FLAG_STRIDE once it holds the job's nonce: the largest logit and on a
// tie the first row, as {nonce, logit, row} at tokens_addr + u * TT_EP32_FLAG_STRIDE. With a done_addr, the nonce then
// goes there on the `done_tiles` tiles of done_rect (NoC 1): the chip's head is done with their L1, which the next
// step's first layer reuses (TtEp32Layer done_addr). Step s's row of `users` words is s * users * 4 bytes on from
// forced_addr and from log_addr, both in the DRAM of the tile at log_coord: with a forced_addr, the job first reads
// the step's forced row to scratch_addr, and a user's word other than TT_EP32_NO_TOKEN is its token in place of its
// best row (a prompt's next token); with a log_addr, the step's tokens then go to its log row from the `users` words
// after the forced row.
#define TT_EP32_NO_TOKEN 0xFFFFFFFFu
struct TtEp32TopJob {
    uint32_t nonce;
    uint32_t start;
    uint32_t kind;
    uint32_t count_addr;
    uint32_t go_addr;
    uint32_t sends;
    uint32_t counts;
    uint32_t landing_addr;
    uint32_t source_bytes;
    uint32_t sources;
    uint32_t users;
    uint32_t tokens_addr;
    uint32_t done_addr;
    uint32_t done_rect;
    uint32_t done_tiles;
    uint32_t log_coord;
    uint32_t log_addr;
    uint32_t forced_addr;
    uint32_t scratch_addr;
    TtEp32Send send[TT_EP32_TOP_SENDS];
    TtEp32Count count[TT_EP32_TOP_SENDS];
};

// qkv job: one BF16 strip of the q, k or v projection, in L1 at strip_addr, against a block of 16 of the ring's tokens
// in pairs at input_addr. With `rope`, the strip's even and odd columns are x and y of 8 of a head's RoPE pairs (q's
// and K's head dims permuted alike, which leaves the scores as they are): its FP32 outputs go onto the FP32 biases at
// out_addr, [16 tokens][16], followed by each token's cosines (even columns) and sines (odd), [16 tokens][16], and
// rotate; TT_EP32_QKV_ROPE packs them bf16 to pack_addr, and TT_EP32_QKV_ROPE_SPLIT rounds them on the SFPU and packs
// their high parts and then their low parts (TtEp32AttnChunkJob's q) there as two arrays. The cosines and sines are
// token t's position's row of the RoPE table at rope_addr on the DRAM channel at rope_coord (TT_EP32_ROPE_ROW_BYTES a
// position, its pairs' {cosine, sine} in order), read as the job begins; rope_addr points at the strip's 8 pairs of
// position 0. The job reads them for `rope_waves` waves at once, wave w's (users TT_EP32_WAVE_USERS w on) after its
// biases at out_addr + w * TT_EP32_QKV_OUT_BYTES, so that a program's later waves (which step out_addr and set
// rope_waves to 0) read no DRAM: next to the attention's stream, those reads queued up to 14 us. Token t is the chip's
// user first_user + t, its position that user's word of the chip's users' positions at TT_EP32_POSITIONS_ADDR (the
// host's, for the launch) plus the launch's step (TtEp32Layer steps). Without, the bf16 outputs go onto the bf16 biases
// at out_addr. Token t's row of array a then goes to dst_addr[t] + dst_offset[a] on the worker at dst_coord[t], or with
// `kv` to its position's row of its user's KV chunk (TtEp32AttnChunkJob's layout, a position p at row p % 16 of block p
// % 128 / 16), its chunk p / 128 (with `window`, the user's ring chunk 0), placed as tt_ep32_kv_channel and
// tt_ep32_kv_slot place it among kv_users from kv_base on the channel at kv_coord[], and dst_offset[0] on. The tokens
// go in turn from first_token, so that workers writing at once spread over the destinations. Once they have all landed,
// the worker adds one to the arrival counter at count_addr on the worker at count_coord. The matmul starts `stagger`
// AICLK cycles after the job: 80 workers starting BF16 MVMULs on one cycle make some miss a bit of their FP32
// accumulation. The job starts once the word at ready_addr
// holds ready_nonce, its input in place (the AG8 hub's flag, TtEp32HubJob). The KV cache's placement: chunk c of a
// chip's user u of `users` (a multiple of 8) on DRAM channel (u + c) % 8 at slot c * users / 8 + u / 8 of its layer,
// each slot K then V, so that a user's chunks go round the channels and each chunk index fills users / 8 slots of every
// one. A layer has TT_EP32_KV_SLOTS slots a channel: 32 users of 4096 positions, or 256 of 1024.
#define TT_EP32_KV_CHANNELS 8u
#define TT_EP32_KV_SLOTS 256u
#define TT_EP32_KV_SLOT_BYTES (2u * TT_EP32_ATTN_KV_BYTES)
constexpr uint32_t tt_ep32_kv_channel(uint32_t user, uint32_t chunk) {
    return (user + chunk) % TT_EP32_KV_CHANNELS;
}
constexpr uint32_t tt_ep32_kv_slot(uint32_t user, uint32_t chunk, uint32_t users) {
    return chunk * (users / TT_EP32_KV_CHANNELS) + user / TT_EP32_KV_CHANNELS;
}
#define TT_EP32_QKV_PLAIN 0u
#define TT_EP32_QKV_ROPE 1u
#define TT_EP32_QKV_ROPE_SPLIT 2u
#define TT_EP32_QKV_TOKENS TT_EP32_TOKEN_BLOCK
struct TtEp32QkvJob {
    uint32_t nonce;
    uint32_t start;
    uint32_t kind;
    uint32_t rope;
    uint32_t strip_addr;
    uint32_t input_addr;
    uint32_t out_addr;
    uint32_t pack_addr;
    uint32_t dst_coord[TT_EP32_QKV_TOKENS];
    uint32_t dst_addr[TT_EP32_QKV_TOKENS];
    uint32_t dst_offset[2];
    uint32_t first_token;
    uint32_t count_coord;
    uint32_t count_addr;
    uint32_t stagger;
    uint32_t ready_addr;
    uint32_t ready_nonce;
    uint32_t kv;
    uint32_t rope_coord;
    uint32_t rope_addr;
    uint32_t kv_coord[TT_EP32_KV_CHANNELS];
    uint32_t kv_base;
    uint32_t kv_users;
    uint32_t first_user;
    uint32_t window;
    uint32_t rope_waves;
};
// A wave's FP32 outputs and cosines and sines, [2][16 tokens][16].
#define TT_EP32_QKV_OUT_BYTES (2u * TT_EP32_QKV_TOKENS * 16u * 4u)
#define TT_EP32_ROPE_ROW_BYTES (TT_GPT_OSS_HEAD_SIZE / 2u * 2u * 4u)

// The token-block matmul accumulates K chunk k into Dst chain k % TT_EP32_MATMUL_CHAINS and adds the chains as
// (c0 + c2) + (c1 + c3) before the pack.
#define TT_EP32_MATMUL_CHAINS 4u

// Weight formats of the token-block matmul, as the unpacker encodes them.
#define TT_EP32_WEIGHTS_BF16 5u
#define TT_EP32_WEIGHTS_BFP8 6u
#define TT_EP32_WEIGHTS_BFP4 7u

// Output formats of the token-block matmul, as the packer encodes them: bf16 rows of 16 or FP32 ones.
#define TT_EP32_OUTPUT_FP32 0u
#define TT_EP32_OUTPUT_BF16 5u

// Token layouts of the token-block matmul's input, in blocks of TT_EP32_TOKEN_BLOCK tokens: TtEp32ExpertJob's
// [K chunk][16 tokens][16], or pairs of tokens, [8 pairs][K chunk][2 tokens][16], so that consecutive tokens' rows are
// contiguous (an all-gather lands each chip's users in one piece).
#define TT_EP32_INPUT_BLOCKS 0u
#define TT_EP32_INPUT_PAIRS 1u
// Or TT_EP32_INPUT_BLOCKS in BFP8, exact for tokens that a BFP8 row carries: each TT_EP32_BFP8_SECTION_CHUNKS K chunks
// of a block are a section, the exponents of its rows of 16 and then its datums, as the packer writes them.
#define TT_EP32_INPUT_BLOCKS_BFP8 2u
#define TT_EP32_BFP8_SECTION_CHUNKS 32u
#define TT_EP32_BFP8_SECTION_BYTES (TT_EP32_BFP8_SECTION_CHUNKS * TT_EP32_TOKEN_BLOCK * (16u + 1u))
#define TT_EP32_BFP8_TOKEN_BLOCK_BYTES(k_tiles) ((k_tiles) / TT_EP32_BFP8_SECTION_CHUNKS * TT_EP32_BFP8_SECTION_BYTES)

// Matmul compute probe: `strips` passes of the strip at `strip_addr`, already in L1, of 16 output rows by K = 16
// `k_tiles`, in `weights` format (BFP8 or BFP4 as the expert strips, or BF16 as the attention projections' K-major
// tiles), over `tokens` tokens at `input_addr` in `layout` (TT_EP32_INPUT_*); each pass adds the [tokens][16] outputs,
// in `output` format (TT_EP32_OUTPUT_*), to `output_addr`.
struct TtEp32MatmulProbeJob {
    uint32_t nonce;
    uint32_t start;
    uint32_t kind;
    uint32_t strips;
    uint32_t tokens;
    uint32_t k_tiles;
    uint32_t weights;
    uint32_t strip_addr;
    uint32_t input_addr;
    uint32_t output_addr;
    uint32_t layout;
    uint32_t output;
};

// Attention over one chunk of 1 to 128 `positions` (up to 8 blocks of 16) for one user's 8 query heads, from L1: q as
// [4 dim tiles][high, low][8 heads][16] bf16, the high part q with its last mantissa bit cleared and the low part the
// remainder, so that both are exact in SrcB's 7 significant bits; K and V as [blocks][4 dim tiles][16 positions][16
// dims] bf16, with 4 tiles of bf16 ones right after V; P as [blocks][8 heads][16 positions] bf16 scratch. The partial
// is 48 rows of 16 FP32, one group of 4 heads after the other: O as [4 dim tiles][4 heads], then the 4 heads' softmax
// sums, then their maxima, each in every column. Positions past the last in its block are masked, so whatever K and
// V hold there adds nothing.
#define TT_EP32_ATTN_HEADS 8u
#define TT_EP32_ATTN_BLOCK 16u
#define TT_EP32_ATTN_MAX_BLOCKS 8u
#define TT_EP32_ATTN_TILE_BYTES (16u * 16u * 2u)
#define TT_EP32_ATTN_GROUP_HEADS 4u
#define TT_EP32_ATTN_GROUP_ROWS (6u * TT_EP32_ATTN_GROUP_HEADS)
#define TT_EP32_ATTN_GROUP_BYTES (TT_EP32_ATTN_GROUP_ROWS * 16u * 4u)
#define TT_EP32_ATTN_Q_ROWS (4u * 2u * TT_EP32_ATTN_HEADS)
// Each user's output is merged by one worker per head group (TtEp32AttnMergeJob).
#define TT_EP32_ATTN_MERGERS (TT_EP32_ATTN_HEADS / TT_EP32_ATTN_GROUP_HEADS)
struct TtEp32AttnChunkJob {
    uint32_t nonce;
    uint32_t start;
    uint32_t kind;
    uint32_t positions;
    uint32_t q_addr;
    uint32_t k_addr;
    uint32_t v_addr;
    uint32_t p_addr;
    uint32_t partial_addr;
};

// Attention over the `units` chunks listed at `unit_addr`, streamed from one DRAM channel by every worker given the
// same list, each unit once the word at ready_addr + its wave * TT_EP32_FLAG_STRIDE holds the job's nonce (its wave's
// q and newest K and V rows are in place):
// each takes unit `first` (its index among them) and every `readers`-th after it, and reads a unit's K and V from the
// channel at `kv_coord` while it computes the one before, in two stages of TT_EP32_ATTN_STAGE_BYTES from `stage_addr`.
// A unit's K is at kv_addr and its V TT_EP32_ATTN_KV_BYTES after, each the blocks of its positions: `positions`
// (signed) plus the launch's step (TtEp32Layer steps), at least 1 and at most 128, so that a chunk the user's context
// has yet to reach costs one position and its merger leaves it out (TtEp32AttnMergeJob contexts). The host leaves 4
// tiles of bf16 ones after them, and the unit's user's q, read with its K from q_addr on the worker at q_coord, lands
// after the ones. Layouts are TtEp32AttnChunkJob's; every unit uses the P scratch at `p_addr`, and its partial, packed
// in the stage's slot of two at partial_addr, goes head group g to merge_partial_addr on the worker at merge_coord[g];
// once it has landed the job's nonce goes to merge_flag_addr there (TtEp32AttnMergeJob). With `prefetch` (even, at most
// TT_EP32_ATTN_PREFETCH), the worker's first units are first + k * readers for k up to `prefetch`, every one a whole
// chunk and none a user's last (whose newest K and V rows qkv writes): their K and V are read long before the ready
// word, from prefetch_kv[k] on the channel into slot k of TT_EP32_ATTN_STAGE_BYTES from prefetch_addr, the first
// prefetch_early under TT_EP32_ATTN_PREFETCH_ID as the layer begins, the rest under TT_EP32_ATTN_PREFETCH_REST_ID once
// the chip's published loads have landed (TtEp32Layer landed_publishers), so that they queue behind the next qkv's
// strips on the channels. The worker streams its units from first + prefetch * readers on, and computes a prefetched
// unit that has landed whenever a streamed unit's K has not. The workers take fixed shares rather than claiming units
// from a counter: a NoC atomic's returned value sometimes never reaches L1 although its response is counted.
#define TT_EP32_ATTN_KV_BYTES (TT_EP32_ATTN_MAX_BLOCKS * 4u * TT_EP32_ATTN_TILE_BYTES)
#define TT_EP32_ATTN_Q_BYTES (TT_EP32_ATTN_Q_ROWS * 16u * 2u)
#define TT_EP32_ATTN_STAGE_BYTES (2u * TT_EP32_ATTN_KV_BYTES + 4u * TT_EP32_ATTN_TILE_BYTES + TT_EP32_ATTN_Q_BYTES)
#define TT_EP32_ATTN_PREFETCH 6u
#define TT_EP32_ATTN_PREFETCH_ID 9u
// A MoE ring stage's (TtEp32MoeJob), free from the worker's MoE end to its attention end, and none of the stream's.
#define TT_EP32_ATTN_PREFETCH_REST_ID 4u
struct TtEp32AttnUnit {
    uint32_t q_coord;
    uint32_t q_addr;
    uint32_t kv_addr;
    uint32_t positions;
    uint32_t merge_coord[TT_EP32_ATTN_MERGERS];
    uint32_t merge_partial_addr;
    uint32_t merge_flag_addr;
    uint32_t wave;
};

struct TtEp32AttnJob {
    uint32_t nonce;
    uint32_t start;
    uint32_t kind;
    uint32_t kv_coord;
    uint32_t units;
    uint32_t unit_addr;
    uint32_t stage_addr;
    uint32_t p_addr;
    uint32_t partial_addr;
    uint32_t first;
    uint32_t ready_addr;
    uint32_t readers;
    uint32_t prefetch;
    uint32_t prefetch_early;
    uint32_t prefetch_addr;
    uint32_t prefetch_kv[TT_EP32_ATTN_PREFETCH];
};

// Merge job: one head group of a pair of users' attention outputs in wave `wave` (a wave the pair of the same place
// among the next 32 users; a program's wave range steps it), from that group's part of each partial
// (TtEp32AttnChunkJob's layout). User j's sink (O zero, sums one, maxima the heads' sinks) at sink_addr[j] starts its
// fold; its chunk i's of wave w, at partial_addr[j] + (w * wave_slots + i) * TT_EP32_ATTN_GROUP_BYTES, folds in once
// the word at flag_addr[j] + (w * wave_slots + i) * TT_EP32_FLAG_STRIDE equals the nonce, for each chunk of its
// context: contexts[w][j] plus the launch's step (TtEp32Layer steps), or with `window` the one ring chunk. O divided by
// the sums is packed bf16 to out_addr as the O projection's input for the pair (TT_EP32_INPUT_PAIRS), [4 dim tiles][4
// heads][2 users][16], then written to out_dst + w * out_stride on the worker at out_coord, after which it adds one to
// wave w's arrival counter at out_count + w * TT_EP32_FLAG_STRIDE there (TtEp32HubJob).
#define TT_EP32_ATTN_WAVES 8u
#define TT_EP32_WAVE_USERS 32u
#define TT_EP32_ATTN_MERGE_OUT_BYTES (4u * TT_EP32_ATTN_GROUP_HEADS * 2u * 16u * 2u)
// A packet's writes to L1 go in two streams, the 16-byte units at 0 and at 16 mod 32, each in ascending address order
// (tt-isa-documentation), so once the last unit of each stream has landed so has the packet. A worker watching for a
// broadcast sets the first word of those two units to this, a pair of bf16 NaNs that no attention output equals, and
// waits for both to change.
#define TT_EP32_LANDING_SENTINEL 0x7FC17FC1u

// A flag is one word of its own 16-byte L1 word: a NoC write keeps its source's offset within 16 bytes, and the
// flags' source is the job's nonce, at the start of the job.
#define TT_EP32_FLAG_STRIDE 16u
struct TtEp32AttnMergeJob {
    uint32_t nonce;
    uint32_t start;
    uint32_t kind;
    uint32_t wave;
    uint32_t wave_slots;
    uint32_t contexts[TT_EP32_ATTN_WAVES][2];
    uint32_t window;
    uint32_t sink_addr[2];
    uint32_t partial_addr[2];
    uint32_t flag_addr[2];
    uint32_t out_addr;
    uint32_t out_coord;
    uint32_t out_dst;
    uint32_t out_stride;
    uint32_t out_count;
};

// The owner phase on one chip: TT_EP32_NORM_SHARDS norm workers per pair of the chip's 4 users, each owning one
// residual range (residual_first), and a router worker per strip of 16 experts. Flags are the job's nonce, one per
// TT_EP32_FLAG_STRIDE (below), written once what they announce has landed.
//
// Norm job, shard `shard` of TT_EP32_NORM_SHARDS for a pair of users. Its FP32 vectors, each only the shard's range of
// 64-value blocks, are tt_ep32_norm_stride apart from vectors_addr (TtEp32NormVector), the block after each range free
// for a landing's tail: the two users' residuals (from vector residual_vector, TT_EP32_NORM_RESIDUAL or past
// TT_EP32_NORM_VECTORS, a pair of each wave's), the norm weights, and each chip of the TP group's O projection
// partials of both users (RS8's), chip-major: this chip's (tp_index) written in place by its O workers, local_count
// of them adding one at count_addr once theirs have landed, and each other chip's landed with its Ethernet piece's tail
// in the block after its second user's range, which the shard watches (TT_EP32_LANDING_SENTINEL). Once all are in,
// user u's partials are added in chip order to its residual in place; the
// two sums of squares, packed to the 512 bytes at scratch_addr,
// go to every shard's sums_addr + shard * TT_EP32_FLAG_STRIDE as one 16-byte write {nonce, sum 0,
// sum 1}, and the residual's bf16 RMS norm, with the weights and the shards' sums added in shard order, becomes the
// range of slot u of the pair at pair_addr, [180 K chunks][2 users][16] as in TT_EP32_INPUT_PAIRS. Shards other than 0
// then write their range of the pair to shard 0's pair_addr, which watches each range's last two 16-byte units land
// (TT_EP32_LANDING_SENTINEL). With `routers`, the routers being the tiles of router_rect (a broadcast rectangle on NoC
// router_noc, each pair's shard 0 on its own NoC so that their broadcasts never contend), shard 0 sends the whole pair
// to router_pair_addr on each in two packets of TT_EP32_PAIR_PACKET_BYTES, whose tails the routers watch, and then arms
// the ranges' sentinels for the next step. With `chooses`, once every router's 16 logits of user `shard` of the pair
// have landed at logits_addr (each strip's 64 bytes watched as a packet), its top 4 experts and their weights go to
// top4_addr as 4 indices and 4 FP32 weights, with `scratch_addr` for the SFPU's candidates, and the logits' sentinels
// are armed for the next step. With moe_addr the job is the layer's combine instead: no partials, but each user's 4
// expert outputs, weighted in rank order and added to its residual in place (cpu_moe), before the norm. At moe_addr
// the spread job (TtEp32SpreadJob) leaves the two users' 4 FP32 weights each, then where each of their 4 rows landed,
// then at TT_EP32_COMBINE_FLAG two 16-byte lines {nonce, coordinate of the landing}, written together with the rest;
// once both hold the nonce, the shard reads its range of each row to moe_addr + TT_EP32_COMBINE_RANGES, [user][rank]
// [range] bf16, half on each NoC. With token_addr the job is the step's embedding instead: no partials, and each user
// j of the pair's residual is its token's row of the embedding, bf16 widened to FP32 as the proxy takes it. Once the
// record {nonce, logit, row} at token_addr + (token_user + j) * TT_EP32_FLAG_STRIDE on token_coord holds token_nonce
// (TtEp32TopJob's tokens, read through scratch_addr), the shard reads its range of row r from embed_dram[r %
// TT_EP32_EMBED_CHANNELS] at embed_addr + r / TT_EP32_EMBED_CHANNELS * TT_EP32_EMBED_ROW_BYTES into the second half of
// the user's residual range, and widens it in place: the layer's loads may still be landing elsewhere.
// Shard 0 gathers every range of the pair (TT_EP32_LANDING_SENTINEL) in either case. Once the job's outputs are final
// (the pair on shard 0, the top 4 on a chooser), its `sends` TtEp32Send at send_addr go out; once they have landed,
// shard 0 arms the pair's other ranges for the next use, and then its `counts` TtEp32Count at count_list_addr go out
// (the dispatch message's pieces and the picker, as O's to RS8). With go_addr, the sends wait until the word there
// holds the nonce: the gate job's go (TtEp32GateJob). With rows_addr (the sized dispatch, TtEp32SizeJob dispatch),
// the shard also packs each user's range, [range] bf16, to row_stage + j * its bytes, and after its counts, once the
// word at rows_ready_addr holds rows_nonce, writes it at its offset into each of user rows_user + j's rows, as the
// table at rows_addr says ([user][rank] TtEp32Row), and then adds one at rows_count_addr on rows_count_coord.
// With a top4_coord, a chooser also writes its top 4 to top4_send_addr there with its sends, and adds one at
// top4_count_addr there before its counts (TtEp32SpreadJob).
#define TT_EP32_EMBED_CHANNELS 8u
#define TT_EP32_EMBED_ROW_BYTES (TT_GPT_OSS_DIM * 2u)
#define TT_EP32_COMBINE_FLAG 64u
#define TT_EP32_COMBINE_RANGES 96u
// A chooser's top k of a user at top4_addr: global expert indices, then FP32 weights, in rank order.
struct TtEp32Top4 {
    uint32_t expert[TT_EP32_TOP_K];
    float weight[TT_EP32_TOP_K];
};
// What the spread job leaves at a pair's moe_addr: its users' weights, where their rows landed, and the flag lines.
struct TtEp32CombineRecord {
    float weight[2][TT_EP32_TOP_K];
    uint32_t row_addr[2][TT_EP32_TOP_K];
    uint32_t line[2][4];
};
static_assert(__builtin_offsetof(TtEp32CombineRecord, line) == TT_EP32_COMBINE_FLAG &&
              sizeof(TtEp32CombineRecord) == TT_EP32_COMBINE_RANGES);
#define TT_EP32_TP 8u
// A norm job's vectors from vectors_addr, by index: chip k's partial of user u is TT_EP32_NORM_PARTIALS + 2k + u. The
// owner phase's norm takes its weights from TT_EP32_NORM_WEIGHTS, the combine's (the next layer's input norm) from
// TT_EP32_NORM_NEXT_WEIGHTS, the embedding's (the first layer's input norm) from TT_EP32_NORM_EMBED_WEIGHTS.
enum TtEp32NormVector : uint32_t {
    TT_EP32_NORM_RESIDUAL = 0u,
    TT_EP32_NORM_WEIGHTS = 2u,
    TT_EP32_NORM_PARTIALS = 3u,
    TT_EP32_NORM_NEXT_WEIGHTS = TT_EP32_NORM_PARTIALS + 2u * TT_EP32_TP,
    TT_EP32_NORM_EMBED_WEIGHTS,
    TT_EP32_NORM_VECTORS,
};
constexpr uint32_t tt_ep32_norm_stride(uint32_t blocks) {
    return (blocks + 1u) * 64u * 4u;
}
#define TT_EP32_NORM_SHARDS 8u
// A shard's most 64-value blocks.
#define TT_EP32_NORM_MAX_BLOCKS ((TT_GPT_OSS_DIM / 64u + TT_EP32_NORM_SHARDS - 1u) / TT_EP32_NORM_SHARDS)
#define TT_EP32_ROUTERS 8u
static_assert(TT_EP32_ROUTERS * 16u == TT_EP32_EXPERTS, "a router strip of 16 experts each");
#define TT_EP32_TOKEN_ROW_BYTES (TT_GPT_OSS_DIM * 2u)
#define TT_EP32_PAIR_BYTES (2u * TT_EP32_TOKEN_ROW_BYTES)
// A chip's users, as pairs.
#define TT_EP32_PAIRS_BYTES (TT_EP32_PAIRS * TT_EP32_PAIR_BYTES)
#define TT_EP32_PAIR_PACKET_BYTES (TT_EP32_PAIR_BYTES / 2u)
struct TtEp32NormJob {
    uint32_t nonce;
    uint32_t start;
    uint32_t kind;
    uint32_t shard;
    uint32_t tp_index;
    uint32_t local_count;
    uint32_t count_addr;
    uint32_t vectors_addr;
    uint32_t pair_addr;
    uint32_t shard_coord[TT_EP32_NORM_SHARDS];
    uint32_t sums_addr;
    uint32_t routers;
    uint32_t router_noc;
    uint32_t router_rect;
    uint32_t router_pair_addr;
    uint32_t chooses;
    uint32_t logits_addr;
    uint32_t scratch_addr;
    uint32_t top4_addr;
    uint32_t moe_addr;
    uint32_t send_addr;
    uint32_t sends;
    uint32_t count_list_addr;
    uint32_t counts;
    uint32_t go_addr;
    uint32_t token_coord;
    uint32_t token_addr;
    uint32_t token_nonce;
    uint32_t token_user;
    uint32_t embed_addr;
    uint32_t embed_dram[TT_EP32_EMBED_CHANNELS];
    uint32_t rows_addr;
    uint32_t rows_ready_addr;
    uint32_t rows_nonce;
    uint32_t rows_user;
    uint32_t row_stage;
    uint32_t rows_count_coord;
    uint32_t rows_count_addr;
    uint32_t residual_vector;
    uint32_t top4_coord;
    uint32_t top4_send_addr;
    uint32_t top4_count_addr;
};

// Spread job, on the worker the combine lands on: once every source chip's rows have landed (TtEp32SizeJob; each
// source's tail, TT_EP32_LANDING_SENTINEL until then), the norm shards of each pair of the chip's 4 users, the
// shard_tiles tiles of shard_rect[pair] (a broadcast rectangle on NoC 1), get their users' weights and where their rows
// landed at moe_addr with the flag (TtEp32NormJob), staged at stage_addr. The users' top 4 are at top4_addr as the
// choosers leave them, 4 indices and then 4 FP32 weights per user, once `choosers` have added one at top4_count_addr;
// they also give how many rows each source sent. With free_count, the job first takes that many at free_addr, the
// norm shards done with the landing's rows before; with a ready_coord, once it has armed the sources' tails it adds one
// at ready_addr there, the landing free for the rows (TtEp32SizeJob free_addr). With `routed`, the rows come over the
// routed transfer xfer_nonce instead (TtEp32RouteJob maps_addr): wave `wave`'s user u's rank k lands at land_addr +
// tt_ep32_route_place (land_sets waves of places), its tail's tags xfer_nonce + the wave, and nothing is armed. Once
// the free count is in, the waves before are done with their places: {wave, xfer_nonce} goes to line_addr[i] on each of
// the `lines` line_coord[i], the chip's landing ends' and the route job's (TtRouteConfig land_sets).
struct TtEp32SpreadJob {
    uint32_t nonce;
    uint32_t start;
    uint32_t kind;
    uint32_t chips;
    uint32_t chip;
    uint32_t row_bytes;
    uint32_t top4_addr;
    uint32_t land_addr;
    uint32_t stage_addr;
    uint32_t shard_rect[TT_EP32_PAIRS];
    uint32_t shard_tiles;
    uint32_t moe_addr;
    uint32_t top4_count_addr;
    uint32_t choosers;
    uint32_t free_addr;
    uint32_t free_count;
    uint32_t ready_coord;
    uint32_t ready_addr;
    uint32_t routed;
    uint32_t xfer_nonce;
    uint32_t wave;
    uint32_t land_sets;
    uint32_t lines;
    uint32_t line_coord[TT_EP32_ROUTE_RINGS];
    uint32_t line_addr[TT_EP32_ROUTE_RINGS];
};

// Router job, strip `strip` of the router: once both pairs at input_addr have landed (TtEp32NormJob), the BF16 strip
// at strip_addr against the chip's 4 users onto the FP32 bias at output_addr (as TtEp32MatmulProbeJob); it then arms
// the pairs' sentinels for the next step. User u's 16 logits go to logits_addr + strip * 64 on its choosing worker,
// chooser_coord[u].
struct TtEp32RouterJob {
    uint32_t nonce;
    uint32_t start;
    uint32_t kind;
    uint32_t strip;
    uint32_t strip_addr;
    uint32_t input_addr;
    uint32_t output_addr;
    uint32_t chooser_coord[TT_EP32_CHIP_USERS];
    uint32_t logits_addr;
};

// Every job begins with its nonce, start and kind, which the worker reads before its kind's fields.
#define TT_EP32_JOB_HEADER_OK(Job) (__builtin_offsetof(Job, start) == 4u && __builtin_offsetof(Job, kind) == 8u)
static_assert(TT_EP32_JOB_HEADER_OK(TtEp32ExpertJob));
static_assert(TT_EP32_JOB_HEADER_OK(TtEp32MatmulProbeJob));
static_assert(TT_EP32_JOB_HEADER_OK(TtEp32AttnChunkJob));
static_assert(TT_EP32_JOB_HEADER_OK(TtEp32AttnJob));
static_assert(TT_EP32_JOB_HEADER_OK(TtEp32AttnMergeJob));
static_assert(TT_EP32_JOB_HEADER_OK(TtEp32NormJob));
static_assert(TT_EP32_JOB_HEADER_OK(TtEp32RouterJob));
static_assert(TT_EP32_JOB_HEADER_OK(TtEp32MoeJob));
static_assert(TT_EP32_JOB_HEADER_OK(TtEp32HubJob));
static_assert(TT_EP32_JOB_HEADER_OK(TtEp32OJob));
static_assert(TT_EP32_JOB_HEADER_OK(TtEp32HeadJob));
static_assert(TT_EP32_JOB_HEADER_OK(TtEp32QkvJob));
static_assert(TT_EP32_JOB_HEADER_OK(TtEp32GatherJob));
static_assert(TT_EP32_JOB_HEADER_OK(TtEp32PickJob));
static_assert(TT_EP32_JOB_HEADER_OK(TtEp32SizeJob));
static_assert(TT_EP32_JOB_HEADER_OK(TtEp32SpreadJob));
static_assert(TT_EP32_JOB_HEADER_OK(TtEp32PlaceJob));
static_assert(TT_EP32_DISPATCH_BYTES % (32u * TT_EP32_DISPATCH_PIECES) == 0 &&
              TT_EP32_ROUTE_OFFSET + sizeof(TtEp32Route) + 32u <= TT_EP32_DISPATCH_BYTES);
// Route source job (route-bench; eth_abi.h, TtRouteConfig): this chip's own rows of one TX stream of a routed transfer,
// into the stream's ring on the ETH tile at ring_coord (ring_addr, `slots` slots of slot_bytes, eth_abi.h),
// the stream's piece p tagged tt_nonce_add(xfer_nonce, p) once the end's {freed, xfer_nonce} at freed_addr here shows
// slot p free: wave w's wave_rows[w] rows, then its marker (staged at stage_addr). Row i is at rows_addr + i *
// slot_bytes, followed by its tail, whose route, meta and place are preset.
struct TtEp32RouteSourceJob {
    uint32_t nonce;
    uint32_t start;
    uint32_t kind;
    uint32_t ring_coord;
    uint32_t ring_addr;
    uint32_t slots;
    uint32_t row_bytes;
    uint32_t slot_bytes;
    uint32_t xfer_nonce;
    uint32_t freed_addr;
    uint32_t rows_addr;
    uint32_t stage_addr;
    uint32_t waves;
    uint32_t wave_rows[TT_EP32_ATTN_WAVES];
};

// Route drain job (route-bench): the pieces one end of a routed transfer lands in its ring here (ring_addr, `slots`
// slots of slot_bytes), piece k tagged tt_nonce_add(xfer_nonce, k), each row's payload to out_addr + meta * row_bytes
// in DRAM at out_coord, and {taken, xfer_nonce} (staged at stage_addr) to credit_addr (its track's
// TT_ROUTE_LAND_CREDIT_ADDR) on the end at credit_coord as it goes, until `waves` markers.
struct TtEp32RouteDrainJob {
    uint32_t nonce;
    uint32_t start;
    uint32_t kind;
    uint32_t ring_addr;
    uint32_t slots;
    uint32_t row_bytes;
    uint32_t slot_bytes;
    uint32_t xfer_nonce;
    uint32_t credit_coord;
    uint32_t credit_addr;
    uint32_t out_coord;
    uint32_t out_addr;
    uint32_t stage_addr;
    uint32_t waves;
};

// A pump a hub job feeds (eth_abi.h, TtPumpConfig): its ETH tile, its pieces' first tag, its TX ring and slots, the
// NoC the hub writes it on, and the line on the hub its freed count comes to.
struct TtEp32PumpTx {
    uint32_t coord;
    uint32_t tag;
    uint32_t ring_addr;
    uint32_t slots;
    uint32_t noc;
    uint32_t freed_addr;
};
#define TT_EP32_PUMP_NEXT 8u
// Classes of a hub's own rows, by their route's class bits: a lane on the grid's routes, a tree on a block's AG8.
#define TT_EP32_PUMP_CLASSES 4u
// Route sets: a piece's tail route (TtRouteTail) is dest | class << 8 | set << 16, its set the grid's
// (TT_EP32_PUMP_GRID), a block's AG8 (TT_EP32_PUMP_AG8) or a block's all-to-all (TT_EP32_PUMP_BLOCK);
// relays route it by its set's reach. Set 3 is unrouted.
#define TT_EP32_PUMP_SETS 4u
#define TT_EP32_PUMP_GRID 0u
#define TT_EP32_PUMP_AG8 1u
#define TT_EP32_PUMP_BLOCK 2u
static_assert((TT_EP32_PUMP_SETS & (TT_EP32_PUMP_SETS - 1u)) == 0u, "a relay masks a route's set");
constexpr uint32_t tt_pump_route(uint32_t dest, uint32_t cls, uint32_t set) {
    return dest | cls << 8 | set << 16;
}
#define TT_EP32_PUMP_LAND 0xFFu
// Batches in flight in a hub (ep32_fw.cpp); the taken stage, then a claim set of a line a pump for each.
#define TT_EP32_PUMP_BATCHES 4u
#define TT_EP32_PUMP_STAGE_BYTES (16u * (1u + TT_EP32_PUMP_BATCHES * TT_EP32_PUMP_NEXT))
// For each of the 32 pieces in flight (ep32_fw.cpp) a hand word, its tail read ahead of it, and a tail a pump for a
// piece that branches.
#define TT_EP32_PUMP_BRANCH_BYTES (32u * (4u + (1u + TT_EP32_PUMP_NEXT) * TT_XFER_TAIL_BYTES))

// Pump hub job (pump-bench; eth_abi.h, TtPumpConfig). RX: the pieces the pump on the ETH tile at ring_coord lands in
// its RX ring (ring_addr, `slots` of slot_bytes), piece k tagged tt_pump_piece_tag(rx_tag, k), as the pump's {landed,
// xfer_nonce} at line_addr here shows them, without a count: the hub ends once `nonce` shows at stop_addr, every
// piece landed is done and every own row sent. {done, the wall clock when the last was done, nonce} goes to result_addr
// as pieces are done. They are pulled in runs into the local ring at local_addr (2 * slots slots, a lap of the RX ring
// a half), and {taken, xfer_nonce} (staged at stage_addr) goes to the pump's TT_PUMP_TAKEN_ADDR once a run is in. Own
// rows: `rows` rows at rows_addr, slot_bytes apart, their tails preset, each going once its release (the tail's time,
// nondecreasing over the rows) has come; a hub with own rows reads no RX pieces (an own row held at a full pump would
// hold the RX ring). A row goes to the chips of its tail's dests (TtRouteTail): a piece in to each pump p whose
// reach[set][p] (its route's set) holds some of them, its dests cut to those, and lands if they hold land_dests; an own
// row, of route set own_set, goes whole to own_next[class][dest] (its route's, tt_pump_route), an index into tx; one
// that would land, or of another set, fails the job. A
// landing writes the piece, its tail retagged tt_pump_piece_tag(land_tag, k) for landing k, its place 0 and timed by
// the wall clock, and landing last, into the next of the land_slots slots (slot_bytes apart) of the ring at land_addr
// on the tile at land_coord; it waits while the ring's consumer has freed fewer than k + 1 - land_slots ({freed,
// xfer_nonce} at land_line_addr here). Rows are claimed a batch at a time, one claim a pump, the old counts landing in
// claim sets after the taken stage at stage_addr (TT_EP32_PUMP_STAGE_BYTES) and each row's piece in its tail's place
// word. A piece in that branches goes out as its payload and then a tail of its own a pump, staged at branch_addr
// (TT_EP32_PUMP_BRANCH_BYTES).
// With land_slots 0 the hub lands by place: land_addr is a TtEp32PumpPlaces in its L1, and a landing piece's first
// tt_pump_place_bytes(its tail's kind) bytes go to tt_pump_place_addr(its tail's meta) on the places' coord
// tt_pump_place_coord(meta), with no tail, no ring and no consumer waited for. The coords from
// TT_EP32_PUMP_PLACE_TILES on are tiles': a piece to one is written once every landing before it is acknowledged, so
// that a tile that reads it finds what landed before it in DRAM.
struct TtEp32PumpHubJob {
    uint32_t nonce;
    uint32_t start;
    uint32_t kind;
    uint32_t xfer_nonce;
    uint32_t rx_tag;
    uint32_t row_bytes;
    uint32_t slot_bytes;
    uint32_t ring_coord;
    uint32_t ring_addr;
    uint32_t slots;
    uint32_t line_addr;
    uint32_t local_addr;
    uint32_t stop_addr;
    uint32_t result_addr;
    uint32_t rows_addr;
    uint32_t rows;
    uint32_t stage_addr;
    uint32_t branch_addr;
    uint32_t land_coord;
    uint32_t land_addr;
    uint32_t land_slots;
    uint32_t land_tag;
    uint32_t land_line_addr;
    uint32_t land_dests;
    uint32_t pumps;
    TtEp32PumpTx tx[TT_EP32_PUMP_NEXT];
    uint32_t own_set;
    uint32_t reach[TT_EP32_PUMP_SETS][TT_EP32_PUMP_NEXT];
    uint32_t own_next[TT_EP32_PUMP_CLASSES][TT_A2A_MAX_CHIPS / 8u]; // A nibble a dest (tt_pump_own_next), 15 for none.
    uint32_t count_base; // Its pump's counts' start (TtPumpConfig::count_base): the RX pieces it reads from there on.
};
static_assert(TT_EP32_JOB_HEADER_OK(TtEp32PumpHubJob) && TT_EP32_PUMP_NEXT < 15u);

#define TT_EP32_PUMP_PLACE_COORDS 16u
#define TT_EP32_PUMP_PLACE_TILES 8u
struct TtEp32PumpPlaces {
    uint32_t coord[TT_EP32_PUMP_PLACE_COORDS];
};
// A placed piece's tail: its meta the coord's index and the address there, a multiple of 64, and its kind the bytes
// that land, whole lines of 64.
constexpr uint32_t tt_pump_place_meta(uint32_t coord, uint32_t addr) {
    return coord << 28 | addr >> 6;
}
constexpr uint32_t tt_pump_place_coord(uint32_t meta) {
    return meta >> 28;
}
constexpr uint32_t tt_pump_place_addr(uint32_t meta) {
    return (meta & 0x0FFFFFFFu) << 6;
}
constexpr uint32_t tt_pump_place_kind(uint32_t bytes) {
    return bytes >> 6 << 8;
}
constexpr uint32_t tt_pump_place_bytes(uint32_t kind) {
    return (kind >> 8 & 0xFFu) << 6;
}
static_assert(tt_pump_place_addr(tt_pump_place_meta(9u, 0xFFFFFFC0u)) == 0xFFFFFFC0u &&
              tt_pump_place_coord(tt_pump_place_meta(9u, 0xFFFFFFC0u)) == 9u &&
              tt_pump_place_bytes(tt_pump_place_kind(8128u)) == 8128u);

constexpr uint32_t tt_pump_own_next(const TtEp32PumpHubJob &job, uint32_t cls, uint32_t dest) {
    return job.own_next[cls][dest / 8u] >> 4u * (dest % 8u) & 15u;
}

// The routed dispatch (eth_abi.h, TtRouteConfig): a row's tail carries its route and its token, meta = source | user
// << 8 | rank << 16 | expert << 24, its user wave * TT_EP32_CHIP_USERS on and its expert global.
constexpr uint32_t tt_ep32_route_meta(uint32_t source, uint32_t user, uint32_t rank, uint32_t expert) {
    return source | user << 8 | rank << 16 | expert << 24;
}

// Where the routed combine lands user `user`'s (TtEp32RouteJob meta) rank `rank` from the places' start: `sets` waves
// of places, the wave's TT_EP32_CHIP_USERS users' ranks each, a row and its tail apart.
constexpr uint32_t tt_ep32_route_place(uint32_t user, uint32_t rank, uint32_t sets, uint32_t row_bytes) {
    return ((user / TT_EP32_CHIP_USERS % sets * TT_EP32_CHIP_USERS + user % TT_EP32_CHIP_USERS) * TT_EP32_TOP_K +
            rank) *
           (row_bytes + TT_XFER_TAIL_BYTES);
}

// A ring a route job feeds or a land job empties: slot p % slots of `slots` at addr on coord (slot_bytes apart), and
// the 16-byte line {count, xfer_nonce} its consumer posts its pieces taken to, line_addr on line_coord.
struct TtEp32Ring {
    uint32_t coord;
    uint32_t addr;
    uint32_t slots;
    uint32_t line_coord;
    uint32_t line_addr;
};

// Route job, once a wave (TtEp32Layer waves, `wave` patched): this chip's users' rows of the wave into the rings of a
// routed transfer of tags xfer_nonce on. Once `routes_count` (if any) have added one at routes_count_addr, each (user,
// rank) of the chip's TtEp32Route at routes_addr takes the next slot of ring first_hop[dest][lane], dest its expert's
// chip and lane (user + rank + wave) % 2: the chip's own TX stream on the end of its route's first hop, or for this
// chip's experts its landing ring on the land job's worker, once the ring's line here shows the slot free. The table
// of the rows' places, [user][rank] TtEp32Row, goes to rows_addr on the rows_tiles tiles of rows_rect (NoC 1) and then
// its flag, the nonce plus the wave, to rows_ready_addr, as TtEp32SizeJob's. Once `producers` have added one at
// rows_count_addr, each row's tail (TtRouteTail: tags xfer_nonce + its piece, route dest | lane << 8, meta, kind
// TT_ROUTE_KIND_ROW | wave << 8) goes after it, then a marker on every ring ends the wave. With maps_addr, the
// combine's: the rows are instead the outputs of this chip's experts' tokens, one per TtEp32MapEntry of the maps at
// maps_addr ([expert][TT_EP32_EXPERT_ROWS], their count at routes_count_addr) whose nonce is the job's and whose user
// is in the wave, each back to its source chip, the table [expert][token] (TT_XFER_NONE for none) as TtEp32SizeJob's;
// first_expert is the chip's first. Its tail's place is tt_ep32_route_place's over land_sets waves of places. A ring of
// TT_ROUTE_LAND lands the row at land_addr + its place on land_coord, its tail's tags xfer_nonce + the wave, as an end
// without a land ring, once the spread's {freed, xfer_nonce} at land_line_addr here shows the wave's places free
// (TtRouteConfig land_sets). Its table takes a wave's slots before any row goes, so a wave's rows on one ring past its
// slots take the next of overflow_rows (at most TT_EP32_ROUTE_OVERFLOW) row slots at overflow_addr here, slot_bytes
// apart, instead: each, its tail staged behind it, goes into its ring once its slot is free, after the wave's other
// tails and before its marker. Past those the job fails (TT_EP32_ERROR_ROUTE). With index_addr, the combine's first
// wave sorts the maps' entries by wave there (TT_EP32_ATTN_WAVES + 1 words, wave w's from word w, then the entries as
// 16-bit indices), so that each wave takes its own, and clears the table; each later wave clears the one before's.
// The rings' pieces carry over the waves at state_addr (a word a ring, zeroed by the first wave); tails and markers are
// staged at stage_addr, TT_EP32_ROUTE_STAGE_BYTES. With free_coord, the
// dispatch's job adds one at free_addr there once it has its wave's routes, which the next wave's choosers may then
// overwrite.
#define TT_EP32_ROUTE_STAGE_BYTES                                                                                      \
    ((TT_EP32_CHIP_USERS * TT_EP32_TOP_K + TT_EP32_ROUTE_RINGS) * TT_XFER_TAIL_BYTES + 16u)
// A dispatch's wave is its users' rows; a combine's, its experts' tokens of the wave, as many as routing gives them.
#define TT_EP32_ROUTE_OVERFLOW 48u
struct TtEp32RouteJob {
    uint32_t nonce;
    uint32_t start;
    uint32_t kind;
    uint32_t chip;
    uint32_t wave;
    uint32_t xfer_nonce;
    uint32_t routes_addr;
    uint32_t routes_count_addr;
    uint32_t routes_count;
    uint32_t rows_addr;
    uint32_t rows_rect;
    uint32_t rows_tiles;
    uint32_t rows_ready_addr;
    uint32_t rows_count_addr;
    uint32_t producers;
    uint32_t row_bytes;
    uint32_t slot_bytes;
    uint32_t state_addr;
    uint32_t stage_addr;
    uint32_t overflow_addr;
    uint32_t overflow_rows;
    uint32_t maps_addr;
    uint32_t index_addr;
    uint32_t first_expert;
    uint32_t land_coord;
    uint32_t land_addr;
    uint32_t land_sets;
    uint32_t land_line_addr;
    uint32_t free_coord;
    uint32_t free_addr;
    uint32_t rings;
    TtEp32Ring ring[TT_EP32_ROUTE_RINGS];
    uint8_t first_hop[TT_EP32_CHIPS][2]; // A ring, TT_ROUTE_LAND or TT_ROUTE_NONE.
};

// Land job, over every wave: the rows of the chip's `rings` landing rings (TtEp32Ring, coord unused: here), piece k
// of a ring tagged xfer_nonce + k in both lines of its tail, until each has given `waves` markers, a ring's taken
// count posted to its line every half its slots and at its last marker (staged at line_stage, 16 bytes a ring). Each
// row (its tail's meta, tt_ep32_route_meta) takes its expert's next token slot in arrival order, as TtEp32PlaceJob's:
// below hub_tokens to stage_addr + slot * TT_EP32_TOKEN_ROW_BYTES on hub[e], past them to spill_addr[e] in DRAM at
// spill_coord[e], with a TtEp32MapEntry {nonce, source, user, rank} at map_stage. Then, as the place job's last wave:
// the maps to map_addr and one added at map_count_addr on map_coord, and each hub its expert's token count at
// units_addr and one at done_addr (TT_EP32_FLAG_STRIDE apart). A row whose expert is off this chip fails the job
// (TT_EP32_ERROR_ROUTE).
struct TtEp32LandJob {
    uint32_t nonce;
    uint32_t start;
    uint32_t kind;
    uint32_t xfer_nonce;
    uint32_t waves;
    uint32_t rings;
    uint32_t row_bytes;
    uint32_t slot_bytes;
    uint32_t first_expert;
    uint32_t hub[TT_EP32_CHIP_EXPERTS];
    uint32_t stage_addr;
    uint32_t hub_tokens;
    uint32_t units_addr;
    uint32_t done_addr;
    uint32_t spill_coord[TT_EP32_CHIP_EXPERTS];
    uint32_t spill_addr[TT_EP32_CHIP_EXPERTS];
    uint32_t map_coord;
    uint32_t map_addr;
    uint32_t map_count_addr;
    uint32_t map_stage;
    uint32_t line_stage;
    TtEp32Ring ring[TT_EP32_ROUTE_RINGS];
};

static_assert(sizeof(TtEp32MoeJob) <= TT_EP32_JOB_BYTES);
static_assert(sizeof(TtEp32PickJob) <= TT_EP32_JOB_BYTES);
static_assert(sizeof(TtEp32SpillJob) <= TT_EP32_JOB_BYTES);
static_assert(sizeof(TtEp32QkvJob) <= TT_EP32_JOB_BYTES);
static_assert(sizeof(TtEp32AttnMergeJob) <= TT_EP32_JOB_BYTES);
static_assert(sizeof(TtEp32HeadJob) <= TT_EP32_JOB_BYTES);
static_assert(sizeof(TtEp32GateJob) <= TT_EP32_JOB_BYTES);
static_assert(sizeof(TtEp32TopJob) <= TT_EP32_JOB_BYTES);
static_assert(sizeof(TtEp32RouteJob) <= TT_EP32_JOB_BYTES && sizeof(TtEp32LandJob) <= TT_EP32_JOB_BYTES);
static_assert(TT_EP32_ENDS_ADDR + (1u + TT_EP32_PROGRAM_JOBS) * 4u <= TT_EP32_NONCE_ADDR &&
              TT_EP32_NONCE_ADDR % 16u == 0u && TT_EP32_NONCE_ADDR + 16u <= TT_EP32_PROFILE_ADDR);
static_assert(TT_EP32_ENDS_ADDR + (1u + TT_EP32_PROGRAM_JOBS) * 4u <= TT_EP32_NONCE_ADDR &&
              TT_EP32_LOADED_ADDR + (1u + TT_EP32_PROGRAM_JOBS) * 4u <= TT_EP32_PULL_SCRATCH_ADDR &&
              TT_EP32_PULL_SCRATCH_ADDR % 16u == 0u && TT_EP32_MARK_ADDR + 16u <= TT_EP32_ROWS_READY_ADDR);

// The job a worker last began or ended (TT_EP32_MARK_ADDR, ep32_mark): `progress` counts the launch's begins and ends
// so far, odd while in a job and 0 before the first, so a worker further on has a larger one; images count from 0.
struct TtEp32Mark {
    uint32_t progress;
    uint32_t image;
    uint32_t wave;
    uint16_t job;
    uint16_t kind;
};
static_assert(sizeof(TtEp32Mark) == 16u);
static_assert(TT_EP32_PROGRAM_ADDR + TT_EP32_PROGRAM_JOBS * TT_EP32_JOB_BYTES <= TT_EP32_ROWS_ADDR &&
              TT_EP32_ROWS_READY_ADDR + TT_EP32_FLAG_STRIDE <= TT_EP32_INPUT_ADDR);
static_assert(TT_EP32_ROWS_ADDR + TT_EP32_CHIP_EXPERTS * TT_EP32_EXPERT_ROWS * sizeof(TtEp32Row) <= TT_EP32_JOB_ADDR);

struct TtEp32Load {
    uint32_t dram_addr;
    uint32_t l1_addr;
    uint32_t bytes;
    uint32_t job;
};
struct TtEp32Arm {
    uint32_t addr;
    uint32_t bytes;
    uint32_t packet;
    uint32_t pad;
};
// `bytes` at addr from worker `coord`'s L1 to the same address in this one's, before job `job`, once the word of
// job src_job at TT_EP32_LOADED_ADDR on `coord` holds `nonce`, under the job's load transaction.
struct TtEp32Pull {
    uint32_t coord;
    uint32_t addr;
    uint32_t bytes;
    uint32_t job;
    uint32_t src_job;
    uint32_t nonce;
    uint32_t pad[2];
};
struct TtEp32Layer {
    uint32_t loads;
    uint32_t dram_coord;
    uint32_t next_addr; // 0 for the launch's last layer.
    uint32_t done_addr;
    uint32_t done_nonce;
    uint32_t arms;
    uint32_t pulls;
    uint32_t publish; // Bit i: job i's loads.
    // With landed_coord, the chip's count of workers whose published loads have landed, at landed_addr there: a worker
    // that publishes adds one once its have, and an attention job's later prefetch waits for the count to reach the
    // chip's landed_publishers of every layer of the launch so far.
    uint32_t landed_coord;
    uint32_t landed_addr;
    uint32_t landed_publishers;
    // With epoch_step, the next layer is the next step's first: a step's nonces and tags are epoch_step past the step
    // before's, which the host gives the first step's (TtXferLoop steps); the launch ends after `steps` steps.
    uint32_t epoch_step;
    uint32_t steps;
    // A wave range, from a job whose bit is set in wave_starts to the next whose bit is set in wave_ends, runs once per
    // wave, `patches` of TtEp32WavePatch apart; bit i of wave_loads: load i lands again for each later wave of its job,
    // issued once the job's wave before is done. Bits 4i to 4i + 3 of wave_lags: job i's lag, so that the range runs
    // waves plus its greatest lag rounds, round r each job's wave r - lag in program order, those in its waves.
    uint32_t waves;
    uint32_t wave_starts;
    uint32_t wave_ends;
    uint32_t patches;
    uint32_t wave_loads;
    uint32_t wave_lags;
    TtEp32Load load[TT_EP32_LOADS];
    TtEp32Arm arm[TT_EP32_ARMS];
    TtEp32Pull pull[TT_EP32_PULLS];
};
static_assert(TT_EP32_LOADS_ADDR + sizeof(TtEp32Layer) <= TT_EP32_INPUT_ADDR &&
              TT_EP32_ATTN_PREFETCH_ID < TT_EP32_LOAD_ID && TT_EP32_LOAD_ID + TT_EP32_LOAD_IDS <= 16u &&
              TT_EP32_ATTN_PREFETCH_REST_ID >= 4u && TT_EP32_ATTN_PREFETCH_REST_ID < TT_EP32_MOE_STAGES);

// A layer's waves (TtEp32Layer waves): each wave range of the program's jobs (0 the first job) runs once per wave
// before the next job, their loads waited before wave 0 alone; before job `job`'s wave w its patches, from
// TT_EP32_WAVE_PATCH_ADDR (loaded with the program), move word `word` of the job from wave w - 1's value:
// TT_EP32_PATCH_NONCE adds delta as a nonce (tt_nonce_add), TT_EP32_PATCH_STEP adds it, TT_EP32_PATCH_PARITY adds it on
// odd waves and takes it off on even ones, TT_EP32_PATCH_SET sets it to delta, TT_EP32_PATCH_AT(a) sets it to delta
// before wave a alone, TT_EP32_PATCH_NONCE_AT(a) to delta as a nonce of the step (the step loop's epoch on it).
#define TT_EP32_PATCH_NONCE 0u
#define TT_EP32_PATCH_STEP 1u
#define TT_EP32_PATCH_PARITY 2u
#define TT_EP32_PATCH_SET 3u
#define TT_EP32_PATCH_AT(wave) (4u + (wave))
#define TT_EP32_PATCH_NONCE_AT(wave) (TT_EP32_PATCH_AT(TT_EP32_ATTN_WAVES) + (wave))
#define TT_EP32_WAVE_LAG_BITS 4u
static_assert((TT_EP32_PROGRAM_JOBS + 1u) * TT_EP32_WAVE_LAG_BITS <= 32u);
#define TT_EP32_WAVE_PATCHES 64u
#define TT_EP32_WAVE_PATCH_ADDR (TT_EP32_PROGRAM_ADDR + TT_EP32_PROGRAM_JOBS * TT_EP32_JOB_BYTES)
struct TtEp32WavePatch {
    uint32_t job;
    uint32_t word;
    uint32_t kind;
    uint32_t delta;
};
// The chip's users' positions at the launch's first step, a word each (TtEp32QkvJob), on every qkv worker.
#define TT_EP32_POSITIONS_ADDR (TT_EP32_WAVE_PATCH_ADDR + TT_EP32_WAVE_PATCHES * sizeof(TtEp32WavePatch))
#define TT_EP32_POSITIONS_USERS (TT_EP32_ATTN_WAVES * TT_EP32_WAVE_USERS)
static_assert(TT_EP32_POSITIONS_ADDR + TT_EP32_POSITIONS_USERS * 4u <= TT_EP32_ROWS_ADDR);
// A worker's timeline: each mark (TtEp32Mark) also goes to entry (progress - 1) % TT_EP32_TRACE_ENTRIES, with the
// wall clock's low word, so that the last TT_EP32_TRACE_ENTRIES begins and ends of its jobs stay.
#define TT_EP32_TRACE_ADDR (TT_EP32_POSITIONS_ADDR + TT_EP32_POSITIONS_USERS * 4u)
#define TT_EP32_TRACE_ENTRIES 384u
struct TtEp32Trace {
    uint32_t clock;
    uint8_t image;
    uint8_t wave;
    uint8_t job;
    uint8_t kind;
};
static_assert(sizeof(TtEp32Trace) == 8u &&
              TT_EP32_TRACE_ADDR + TT_EP32_TRACE_ENTRIES * sizeof(TtEp32Trace) <= TT_EP32_ROWS_ADDR);

// What a job that cannot do its work leaves in its program's result (TtEp32Result error), the first one only.
enum TtEp32Error : uint32_t {
    TT_EP32_ERROR_NONE = 0u,
    TT_EP32_ERROR_KIND = 1u,         // A job of no kind the firmware knows.
    TT_EP32_ERROR_EXPERT_PAIRS = 2u, // An expert past its pairs (TtEp32PickJob, TtEp32HubJob, TtEp32MoeJob).
    TT_EP32_ERROR_SIZE_LIMITS = 3u,  // A size job past TT_EP32_SIZE_ENDS ends, TT_EP32_CHIPS or TT_EP32_SIZE_MAX_TX.
    TT_EP32_ERROR_SIZE_SLOTS = 4u,   // A size job's pieces past an end's half of the slots.
    TT_EP32_ERROR_SIZE_LAND = 5u,    // A size job's landing rows past land_bytes.
    TT_EP32_ERROR_WAVE_ROUNDS =
        6u, // A wave's MoE rows from an expert of rounds no stage holds (TT_EP32_KIND_MOE_ROWS).
    TT_EP32_ERROR_ATOMIC_LOST =
        7u,                       // A NoC atomic's response counted with its returned value not in L1 (TtEp32PickJob).
    TT_EP32_ERROR_ROUTE = 8u,     // A row to a chip its route job has no ring for, a wave's rows past a ring's slots, a
                                  // landed row past the chip's experts, or a pump hub's row to a chip none of its pumps
                                  // reaches.
    TT_EP32_ERROR_JOB = 9u,       // A job of a shape its kernel cannot run (TtDsv41MoeJob, TtEp32PumpHubJob).
    TT_EP32_ERROR_PUMP_TAG = 10u, // A pump hub's piece read in without its tag (TtEp32PumpHubJob).
    TT_EP32_ERROR_PUMP_LAND = 11u,        // A pump hub's landing past its land_slots (TtEp32PumpHubJob).
    TT_EP32_ERROR_PIECE = 12u,            // A dsv41 piece or slot tail naming no owner, user, rank or pump of the step,
                                          // or a row's record at its summer under another visit's nonce
                                          // (dsv41_sum_record.h).
    TT_EP32_ERROR_SELECT_SHORT = 13u,     // A select's row with too few chunk maxima or survivors (TtDsv41ScanJob).
    TT_EP32_ERROR_SELECT_CAPACITY = 14u,  // A select's survivors past a pool's, a shard's, a bucket's, an emit run's
                                          // or the edge's room (but a home's: SELECT_HOME_EDGE), or its chunk rows
                                          // past a read area's; TtDsv41SelectOver.
    TT_EP32_ERROR_SELECT_HOME_EDGE = 16u, // A row's edge bucket past its home's room.
    TT_EP32_ERROR_ENGRAM_STEP = 17u,      // A later step's Engram request where a server's step is due.
    TT_EP32_ERROR_PEER = 18u,             // A dsv41 member whose input is another member's whose job has failed.
    TT_EP32_ERROR_DRAFT_MEANS = 19u,      // A later stage's means over an owner's before their gather had left them.
    TT_EP32_ERROR_DRAFT_PARK = 20u,       // A later step's ring rows over a park before its sender had read them.
    TT_EP32_ERROR_DRAFT_LANDED = 21u,     // A later step's means in a chip's x sections where a ring caster's are due.
    TT_EP32_ERROR_LOOP = 22u,             // A looped launch's member whose derived state parts from its host's or
                                          // from what arrived (TtDsv41LoopOver).
    TT_EP32_ERROR_DRAFT_HOME = 25u,       // A later step's ring rows at a home chip before its writer had read them.
    TT_EP32_ERROR_STEP_CORE = 27u,        // A looped launch's tile with a core out of reset at a step's copy of its
                                          // kind's job (TtDsv41StepCores).
    TT_EP32_ERROR_REQUEST = 28u,          // A column owner's user whose request line is not the same at its block's
                                          // 8 chips (TtDsv41RequestOver).
    TT_EP32_ERROR_EDGE = 29u,             // A looped launch's owner with a flag of the next step at its step's end: a
                                          // chip started on a stale edge (TtDsv41EdgeLine).
    TT_EP32_ERROR_HC_DOT = 30u,           // A dot member's row whose flag is not its site's (TtDsv41HcDotLine).
};

struct TtEp32Result {
    uint32_t nonce;
    uint32_t start; // Wall clock when the start signal arrived.
    uint32_t end;   // Wall clock when the last job ended.
    uint32_t error; // TtEp32Error.
};
static_assert(sizeof(TtEp32Result) <= TT_EP32_COUNT_RESULT_ADDR - TT_EP32_RESULT_ADDR);

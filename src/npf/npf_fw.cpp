// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Next prefill's jobs on the prefill image (npf.h). Included by dsv41_prefill_fw.cpp after the unit's column kernel
// (dsv41_pf_unit_fw.cpp), whose banks an expert unit runs.

#include "npf/npf_pairs.h"
#include "npf/npf_plan.h"

// NoC 0 transaction ids: a ring slot's reads (two), an out stage's write (two), a bank's relay, a ready count.
constexpr uint32_t npf_read_id = 1u, npf_write_id = 3u, npf_relay_id = 5u, npf_ready_id = 6u;

// K tiles between two of a bank's NoC requests: a request takes BRISC longer than a K tile's unpacks take the
// unpackers, so one after each K tile starves them (1,802,584 cycles a 64-row unit against 1,729,878 at four).
constexpr uint32_t npf_step_k_tiles = 4u;

// A chain's banks go from tile to tile on NoC 1, one hop north, so NoC 0's links down a column carry only DRAM's
// streams (with both on NoC 0 a chip's first tiles waited half their time for DRAM, at 288 GB/s a chip). A follower's
// ready counts go back south on NoC 0.
constexpr uint32_t npf_relay_noc = NOC1_BASE;

// Waits for the requests under `id` of `noc` and returns the cycles it took.
static uint32_t npf_wait_id(uint32_t noc, uint32_t id) {
    const uint32_t from = wall_clock();
    while (!noc_idle(noc, id)) {
    }
    return wall_clock() - from;
}

// Waits for the reads just issued under `id` of NoC 0: a request counts as outstanding only once its command buffer
// has taken it, so the count read right after the last one can say idle too soon.
static void npf_wait_reads(uint32_t id) {
    noc_wait_accepted(NOC0_BASE, NOC_READ_BUF);
    (void)npf_wait_id(NOC0_BASE, id);
}

// A tile's write to DRAM, acknowledged under `id`, on a static virtual channel: with many writes in flight at an
// endpoint a dynamic one's rate falls (a site tile's rows of 8 tiles' waited 2,661 cycles a row for their writes,
// and 743 for these: npf-site-bench).
static void npf_dram_write(uint32_t local, uint32_t coord, uint32_t addr, uint32_t from, uint32_t bytes, uint32_t id) {
    noc_write_ordered(NOC0_BASE, local, coord, addr, from, bytes, id);
}

// Pass `pass`'s stores of a job's at `stores_addr`: one of TT_NPF_STORE_PLACES under a plan tile, else the first.
static const volatile TtNpfStores &npf_stores(uint32_t stores_addr, bool planned, uint32_t pass) {
    return ((const volatile TtNpfStores *)stores_addr)[planned ? pass % TT_NPF_STORE_PLACES : 0u];
}

// A tile's answer to a plan tile's go of pass `pass`, from the line after its go's to `done_addr` of the tile
// `done_coord`, and waits for it.
static void npf_answer(uint32_t go_addr, uint32_t pass, uint32_t done_coord, uint32_t done_addr) {
    const uint32_t answer = go_addr + uint32_t(sizeof(TtNpfGo));
    *(volatile uint32_t *)answer = pass + 1u;
    noc_write(NOC0_BASE, noc_local_coord(NOC0_BASE), done_coord, done_addr, answer, uint32_t(sizeof(TtNpfGo)),
              npf_write_id, true);
    noc_wait_accepted(NOC0_BASE, NOC_WRITE_BUF);
    (void)npf_wait_id(NOC0_BASE, npf_write_id);
}

// A run of bytes that moves a request (TT_NOC_MAX_BULK_BYTES) a step.
struct NpfRun {
    uint32_t done, bytes;
    bool pending() const {
        return done < bytes;
    }
    uint32_t next() {
        const uint32_t left = bytes - done, count = left < TT_NOC_MAX_BULK_BYTES ? left : TT_NOC_MAX_BULK_BYTES;
        done += count;
        return count;
    }
};

// A unit's weights' format: a routed expert's strips are BFP4, a wide expert's BFP8.
static DataFormat npf_unit_format(bool wide) {
    return wide ? DataFormat::BFP8 : DataFormat::BFP4;
}
// The tiles of a bank's strips: a routed expert's four; a wide expert's two, its gate and its up's a hidden chunk's
// (the unit kernel's [gate c, -, up c, -]) and its down's the bank's first two.
constexpr uint32_t npf_unit_bank_tiles(bool hidden, bool wide) {
    return !wide ? (1u << TT_NPF_BANK_STRIPS) - 1u : hidden ? 0x5u : 0x3u;
}

// One bank of the unit kernel over `blocks` blocks: the strips at `strips`, one after another (a wide expert's with
// `wide`), against the K's x at `x`, the gate/up's with each row's SwiGLU times its scale and then its weight (FP32
// a row at `scales`, the scales and then the weights). Every npf_step_k_tiles K tiles it calls `step`, which
// issues a NoC request if one can go without a wait and says whether any is left, and it returns once none is, with
// the cycles it spent on them past the last K tile. Leaves its tiles' rows in Dst.
template<typename Step>
static uint32_t npf_unit_bank(bool hidden, bool wide, uint32_t blocks, uint32_t strips, uint32_t x, uint32_t scales,
                              Step &&step) {
    constexpr uint32_t swiglu = DSV41_SHARED_SWIGLU | DSV41_SHARED_WEIGH;
    const uint32_t output = hidden ? TT_DSV41_PF_UNIT_OUT_HIDDEN : TT_DSV41_PF_UNIT_OUT_DOWN;
    const uint32_t k_tiles = dsv41_pf_unit_k_tiles(output), w_section = TT_STRIP_SECTION_K_TILES(k_tiles);
    const uint32_t x_bytes = dsv41_pf_unit_x_section_bytes(output, blocks);
    const uint32_t tile_bytes = wide ? TT_NPF_WIDE_TILE_BYTES : TT_MVMUL_BFP4_TILE_BYTES;
    const uint32_t strip_bytes = k_tiles * tile_bytes, bank = npf_unit_bank_tiles(hidden, wide);
    pf_unit_begin(npf_unit_format(wide), hidden ? DataFormat::BFP8 : DataFormat::BF16, blocks, w_section);
    shared_math_begin(blocks, k_tiles, hidden ? swiglu : 0u, scales);
    const uint32_t replay = pf_unit_record(bank, blocks);
    for (uint32_t first = 0; first < k_tiles; first += w_section) {
        // A tile's strip is the bank's next: the strips of the tiles before it.
        uint32_t at[TT_NPF_BANK_STRIPS];
        for (uint32_t t = 0; t < TT_NPF_BANK_STRIPS; ++t) {
            at[t] = strips + uint32_t(__builtin_popcount(bank & ((1u << t) - 1u))) * strip_bytes + first * tile_bytes;
        }
        pf_unit_weights(at, bank);
        for (uint32_t k = 0; k < w_section; ++k) {
            if (k % TT_DSV41_PF_UNIT_X_SECTION_CHUNKS == 0u) {
                matmul_next_b_section(x + (first + k) / TT_DSV41_PF_UNIT_X_SECTION_CHUNKS * x_bytes);
            }
            tensix_instruction(replay);
            if (k % npf_step_k_tiles == npf_step_k_tiles - 1u) {
                step();
            }
        }
    }
    const uint32_t from = wall_clock();
    while (step()) {
    }
    const uint32_t held = wall_clock() - from;
    pcbuf_wait_idle(1u);
    wait_tensix(WAIT_FPU | WAIT_SFPU);
    return held;
}

// What a tile's units share: the job's addresses and the cycles its units add up. No larger: zeroing more than 64 B
// calls memset, which the firmware has not.
struct NpfTile {
    uint32_t local, relay_local, ring, x, rows, hidden, post;
    uint32_t waited = 0, math = 0, waited_dram = 0, waited_feeder = 0, waited_follower = 0, gather = 0, spans = 0;
    uint32_t rows_out = 0;
};

constexpr uint32_t npf_landed_at = __builtin_offsetof(TtNpfUnitCounts, landed);
constexpr uint32_t npf_ready_at = __builtin_offsetof(TtNpfUnitCounts, ready);

// Posts `count` to the word at `at` of the counts line `counts` on `to`, from the tile's own line: after the tile's
// earlier writes there, and once the count before it under `id` is acknowledged, so that its word is free.
static void npf_post(NpfTile &t, uint32_t to, uint32_t counts, uint32_t at, uint32_t count, uint32_t id) {
    t.waited += npf_wait_id(NOC0_BASE, id);
    *(volatile uint32_t *)(t.post + at) = count;
    noc_write_ordered(NOC0_BASE, t.local, to, counts + at, t.post + at, 4u, id);
}

// K chunks a batch of the gather's spans: with a unit's 64 rows, Dst's 1,024 rows of 16 bits.
constexpr uint32_t npf_spans_batch = 16u;
// The gather's UNPACRs in BRISC's replay buffer, where a bank's K tile goes after it (pf_unit_replay).
constexpr uint32_t npf_spans_replay = 24u, npf_spans_replay_count = 8u;
static_assert(npf_spans_replay >= pf_unit_replay && npf_spans_replay + npf_spans_replay_count <= 32u &&
              npf_spans_batch % npf_spans_replay_count == 0u &&
              TT_DSV41_PF_UNIT_X_SECTION_CHUNKS % npf_spans_batch == 0u && npf_spans_batch * TT_NPF_UNIT_ROWS <= 1024u);

// A unit's counts go on a pass by the most banks a unit has, whatever its expert's kind.
constexpr uint32_t npf_pass_banks = npf_unit_banks(true);
static_assert(npf_unit_banks(false) <= npf_pass_banks);
// Down banks a batch of the outputs' regrouping: their 16 tiles of a unit's 64 rows fill Dst's 1,024 rows of 16 bits.
constexpr uint32_t npf_rows_batch_banks = 4u, npf_rows_batch_tiles = npf_rows_batch_banks * TT_NPF_BANK_STRIPS;
constexpr uint32_t npf_rows_batch_bytes = npf_rows_batch_tiles * TT_MVMUL_TILE_DIM * 2u;
static_assert(npf_rows_batch_tiles * TT_NPF_UNIT_ROWS <= 1024u && npf_rows_batch_tiles == 16u);
// A part of a row's record, the banks a stage holds before they go to DRAM: a quarter.
constexpr uint32_t npf_part_banks = TT_NPF_DOWN_BANKS / 4u;
constexpr uint32_t npf_part_bytes = npf_part_banks * TT_NPF_BANK_STRIPS * TT_MVMUL_TILE_DIM * 2u;
static_assert(TT_NPF_DOWN_BANKS % 4u == 0u && npf_part_banks % npf_rows_batch_banks == 0u &&
                  npf_part_bytes % 64u == 0u && 4u * npf_part_bytes == TT_NPF_ROW_OUT_BYTES &&
                  2u * TT_NPF_UNIT_ROWS * npf_part_bytes <=
                      TT_DSV41_GATE_UP_K_TILES / TT_DSV41_PF_UNIT_X_SECTION_CHUNKS *
                          dsv41_pf_unit_x_section_bytes(TT_DSV41_PF_UNIT_OUT_HIDDEN, TT_DSV41_PF_UNIT_MAX_BLOCKS) &&
                  TT_NPF_DOWN_BANK_BYTES + npf_rows_batch_banks * npf_unit_out_bytes(TT_NPF_UNIT_ROWS) <=
                      TT_NPF_GATE_UP_BANK_BYTES,
              "a record in four parts of whole lines, two parts' stages in x's place, and a batch's columns in the "
              "rest of a ring slot");

// The unpacker's and the packer's state back to the unit kernel's after a regrouping through 16-bit Dst.
static void npf_regroup_end() {
    cfg(56, 0x00100000u);
    cfg(57, 0u);
    pack_source_y_stride(0u);
    pack_config(true, true, false);
    math_pack_config(DataFormat::BF16, DataFormat::BF16, DataFormat::FP32, true);
    unpack0_config(DataFormat::BF16, 16u, 16u, 0u, false, false);
    TTI_SETADCXX(1u, 63u, 0u);
    mvmul_reset_state();
}

// `rows` rows' x of `chunks` K chunks (BFP8, a row's exponents then its datums), row after row at `input` (`stride`
// apart), to the unit kernel's token sections at `output`:
// unpacker 0 a row's K chunk an UNPACR into 16-bit Dst (the row's section its base; source Y the K chunk, of 64 a Z;
// destination Z the row and Y a K chunk's `rows` rows), a row's batch of K chunks two REPLAYs; the packer each
// section's spans as BFP8, a section a run of two batches. As the dense jobs' x into spans (dsv41_spans), whose rows
// lie in sections of 32.
static void npf_spans(uint32_t input, uint32_t stride, uint32_t chunks, uint32_t output, uint32_t rows) {
    constexpr uint32_t section = TT_DSV41_PF_UNIT_X_SECTION_CHUNKS;
    const uint32_t x_bytes = dsv41_pf_unit_x_section_bytes(TT_DSV41_PF_UNIT_OUT_HIDDEN, rows / TT_MVMUL_TILE_DIM);
    math_pack_config(DataFormat::BF16, DataFormat::BF16, DataFormat::BF16, false);
    unpack0_config(DataFormat::BFP8, 16u, 64u, chunks / 64u, false, true);
    unpack0_destination(16u);
    cfg(56, rows * TT_MVMUL_TILE_DIM << 16); // unpack0: a destination Y a K chunk's rows
    cfg(57, TT_MVMUL_TILE_DIM);              // unpack0: a destination Z a row
    TTI_SETADCXY(1u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCZW(1u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCXX(1u, 15u, 0u);
    pack_source_y_stride(32u);
    pack_bfp8_config(section * rows * 16u);
    cfg(18, 0u); // pack: 16-bit Dst
    tensix_instruction(TT_OP_REPLAY(npf_spans_replay, npf_spans_replay_count, 0u, 1u));
    for (uint32_t i = 0; i < npf_spans_replay_count; ++i) {
        TTI_UNPACR(0u, 0x44u, 0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 1u);
    }
    const uint32_t replay = TT_OP_REPLAY(npf_spans_replay, npf_spans_replay_count, 0u, 0u);
    for (uint32_t first = 0; first < chunks; first += npf_spans_batch) {
        if (first % section == 0u) {
            set_base_cfg(L1Base::Pack, output + first / section * x_bytes);
        }
        for (uint32_t row = 0; row < rows; ++row) {
            TTI_STALLWAIT(STALL_CFG, WAIT_UNPACK0);
            set_base_cfg_pipelined(L1Base::Unpack0, input + row * stride);
            tensix_instruction(TT_OP_SETADC(1u, 0u, 1u, first % 64u));
            tensix_instruction(TT_OP_SETADC(1u, 0u, 2u, first / 64u));
            TTI_SETADC(1u, 1u, 1u, 0u);
            tensix_instruction(TT_OP_SETADC(1u, 1u, 2u, row));
            for (uint32_t i = 0; i < npf_spans_batch / npf_spans_replay_count; ++i) {
                tensix_instruction(replay);
            }
        }
        TTI_STALLWAIT(STALL_PACK, WAIT_UNPACK0);
        if ((first + npf_spans_batch) % section) {
            pack_dst_quads_open(0u, npf_spans_batch * rows);
        } else {
            pack_dst_quads(0u, npf_spans_batch * rows);
        }
        wait_tensix(WAIT_PACK);
    }
    npf_regroup_end();
}

// A batch of a unit's outputs regrouped by row: the columns as the unit kernel packs them at `input`
// ([bank][tile][row], 16 BF16 a row: npf_rows_batch_banks banks, 16 tiles) into 16-bit Dst, a row's 16 tiles in
// turn. Unpacker 0 a row's tile an UNPACR (source Z the tile and Y the row, destination Y the row's 16 Dst rows and
// Z the tile), a tile's rows REPLAYs of 8.
static void npf_rows_in(uint32_t input, uint32_t rows) {
    math_pack_config(DataFormat::BF16, DataFormat::BF16, DataFormat::BF16, false);
    unpack0_config(DataFormat::BF16, 16u, rows, npf_rows_batch_tiles, false, true);
    unpack0_destination(16u);
    // unpack0: a destination Y a row's tiles and a Z a tile, in bytes of BF16 (the gather's, of BFP8, are in datums).
    cfg(56, npf_rows_batch_tiles * TT_MVMUL_TILE_DIM * 2u << 16);
    cfg(57, TT_MVMUL_TILE_DIM * 2u);
    TTI_SETADCXY(1u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCZW(1u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCXX(1u, 15u, 0u);
    TTI_STALLWAIT(STALL_CFG, WAIT_UNPACK0);
    set_base_cfg_pipelined(L1Base::Unpack0, input);
    tensix_instruction(TT_OP_REPLAY(npf_spans_replay, npf_spans_replay_count, 0u, 1u));
    for (uint32_t i = 0; i < npf_spans_replay_count; ++i) {
        TTI_UNPACR(0u, 0x44u, 0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 1u);
    }
    const uint32_t replay = TT_OP_REPLAY(npf_spans_replay, npf_spans_replay_count, 0u, 0u);
    for (uint32_t tile = 0; tile < npf_rows_batch_tiles; ++tile) {
        TTI_SETADC(1u, 0u, 1u, 0u);
        tensix_instruction(TT_OP_SETADC(1u, 0u, 2u, tile));
        TTI_SETADC(1u, 1u, 1u, 0u);
        tensix_instruction(TT_OP_SETADC(1u, 1u, 2u, tile));
        for (uint32_t i = 0; i < rows / npf_spans_replay_count; ++i) {
            tensix_instruction(replay);
        }
    }
    pack_source_y_stride(32u);
}

// A batch into its rows' records (npf_rows_in): row r's 512 B at output + r * stride, the packer a row a run.
static void npf_rows(uint32_t input, uint32_t output, uint32_t stride, uint32_t rows) {
    npf_rows_in(input, rows);
    pack_config(false, false, false);
    TTI_STALLWAIT(STALL_PACK, WAIT_UNPACK0);
    for (uint32_t row = 0; row < rows; ++row) {
        set_pack_output_base_pipelined(output + row * stride);
        pack_dst_quads(row * npf_rows_batch_tiles, npf_rows_batch_tiles);
    }
    wait_tensix(WAIT_PACK);
    npf_regroup_end();
}

// npf_rows with each row's 16 tiles packed BFP8: their exponents to exps + r * stride and their datums `gap` bytes
// (whole 16 B) past them, where a longer run of exponents would end.
static void npf_rows_bfp8(uint32_t input, uint32_t exps, uint32_t gap, uint32_t stride, uint32_t rows) {
    npf_rows_in(input, rows);
    pack_bfp8_config(npf_rows_batch_tiles * TT_MVMUL_TILE_DIM);
    cfg(18, 0u); // pack: 16-bit Dst
    cfg(68, gap / 16u << 16);
    TTI_STALLWAIT(STALL_PACK, WAIT_UNPACK0);
    for (uint32_t row = 0; row < rows; ++row) {
        set_pack_output_base_pipelined(exps + row * stride);
        pack_dst_quads(row * npf_rows_batch_tiles, npf_rows_batch_tiles);
    }
    wait_tensix(WAIT_PACK);
    npf_regroup_end();
}

// Where a unit keeps its rows' scales and weights, and its rows' records' places (TT_NPF_UNIT_ROWS_BYTES).
constexpr uint32_t npf_unit_scales_at = TT_NPF_UNIT_LIST_BYTES;
constexpr uint32_t npf_unit_places_at = npf_unit_scales_at + TT_NPF_UNIT_ROWS * 8u;

// A unit's gather: its list from DRAM, then its rows' x and scales through the ring, free between two units, the x
// into spans; each row's scale and weight where the SwiGLU takes them, and each row's record's place.
static void npf_gather(NpfTile &t, const volatile TtNpfUnit &unit, const volatile TtNpfStores &stores, bool ups) {
    constexpr uint32_t channels = TT_BH_DRAM_CHANNELS, rank_shift = TT_NPF_ROUTE_RANK;
    const uint32_t from = wall_clock(), rows = unit.rows;
    noc_read(NOC0_BASE, t.local, unit.rows_coord, unit.rows_addr, t.rows, TT_NPF_UNIT_LIST_BYTES, npf_read_id);
    npf_wait_reads(npf_read_id);
    const volatile uint32_t *list = (const volatile uint32_t *)t.rows;
    // A down part: the hidden chunks its unit's up parts left.
    NpfRun record{0u, ups ? 0u : TT_DSV41_HIDDEN_CHUNKS * rows * TT_MVMUL_TILE_DIM * 2u};
    while (record.pending()) {
        const uint32_t done = record.done;
        noc_read(NOC0_BASE, t.local, stores.read[unit.hidden_channel][unit.bank_first % TT_BH_DRAM_ENDPOINTS],
                 unit.hidden_addr + done, t.hidden + done, record.next(), npf_read_id);
    }
    for (uint32_t slot = 0; ups && slot < rows; ++slot) {
        const uint32_t row = list[2u * slot] & ((1u << rank_shift) - 1u), index = row / channels;
        noc_read(NOC0_BASE, t.local, stores.read[row % channels][index % TT_BH_DRAM_ENDPOINTS],
                 stores.x_addr + index * TT_NPF_ROW_BYTES, t.ring + slot * TT_NPF_ROW_BYTES, TT_NPF_ROW_BYTES,
                 npf_read_id);
    }
    npf_wait_reads(npf_read_id);
    volatile uint32_t *scales = (volatile uint32_t *)(t.rows + npf_unit_scales_at);
    volatile TtNpfAt *places = (volatile TtNpfAt *)(t.rows + npf_unit_places_at);
    const uint32_t first_channel = unit.column * (channels / 2u);
    for (uint32_t slot = 0; slot < rows; ++slot) {
        const uint32_t route = list[2u * slot];
        const uint32_t record = npf_record_index(route & ((1u << rank_shift) - 1u), route >> rank_shift);
        scales[slot] = *(const volatile uint32_t *)(t.ring + slot * TT_NPF_ROW_BYTES + TT_NPF_ROW_X_BYTES);
        scales[rows + slot] = list[2u * slot + 1u];
        places[slot].coord = stores.write[first_channel + record % (channels / 2u)];
        places[slot].addr = stores.record_addr + record / (channels / 2u) * TT_NPF_ROW_OUT_BYTES;
    }
    const uint32_t spans_from = wall_clock();
    if (ups) {
        npf_spans(t.ring, TT_NPF_ROW_BYTES, TT_DSV41_GATE_UP_K_TILES, t.x, rows);
    }
    t.spans += wall_clock() - spans_from;
    t.gather += wall_clock() - from;
}

// One unit (TtNpfUnit) whose counts are `counts`, the chain's counts from `base` on: its feeder may send bank b once
// this unit has posted ready past base + b, which it does as its slots come free, and no further than its last bank,
// so the count never lets a later pass's bank in early.
static void npf_unit(NpfTile &t, const volatile TtNpfUnit &unit, const volatile TtNpfUnitCounts &counts,
                     const volatile TtNpfStores &stores, uint32_t base) {
    const uint32_t rows = unit.rows, blocks = rows / TT_MVMUL_TILE_DIM, out_bytes = npf_unit_out_bytes(rows);
    const uint32_t coord = unit.coord, to = unit.to_coord, to_counts = unit.to_counts;
    const bool fed = unit.chain & TT_NPF_UNIT_FED, feeds = unit.chain & TT_NPF_UNIT_FEEDS;
    const bool wide = unit.chain & TT_NPF_UNIT_WIDE;
    const uint32_t up_banks = npf_unit_up_banks(wide), banks = npf_unit_banks(wide);
    // A part's banks, or the whole unit's.
    const uint32_t first = unit.bank_count ? unit.bank_first : 0u,
                   end = unit.bank_count ? first + unit.bank_count : banks;
    const bool ups = first < up_banks;
    // A wide expert's down bank is half a routed one's, its two tiles' columns the bank's first two or its last.
    const uint32_t halves = wide ? TT_NPF_BANK_STRIPS / TT_NPF_WIDE_BANK_STRIPS : 1u;
    const DataFormat format = npf_unit_format(wide);
    const auto slot = [&](uint32_t b) { return t.ring + b % 2u * TT_NPF_GATE_UP_BANK_BYTES; };
    // Where bank b is read: past the banks before it at the unit's endpoint, or a striped expert's in its channel,
    // through that channel's endpoint of the same place as the unit's.
    uint32_t through = 0;
    for (uint32_t e = 0; e < TT_BH_DRAM_CHANNELS * TT_BH_DRAM_ENDPOINTS; ++e) {
        through = stores.read[e / TT_BH_DRAM_ENDPOINTS][e % TT_BH_DRAM_ENDPOINTS] == coord ? e : through;
    }
    const auto bank_at = [&](uint32_t b) {
        if (!(unit.chain & TT_NPF_UNIT_STRIPED)) {
            return DramRef{coord, unit.expert_addr + npf_bank_offset(b, wide) - npf_bank_offset(first, wide)};
        }
        const uint32_t channel = (through / TT_BH_DRAM_ENDPOINTS + b) % TT_BH_DRAM_CHANNELS;
        return DramRef{stores.read[channel][through % TT_BH_DRAM_ENDPOINTS],
                       unit.expert_addr + npf_bank_stripe_offset(b, wide)};
    };
    // Every bank is asked on NoC 0, as every request to DRAM (tt_bh_dram_coord). An endpoint asked on both NoCs
    // drops requests (tt-metal's SYS-1419), and the management core asks every bank over NoC 0 each
    // millisecond with no timeout: a striped expert's odd banks over NoC 1 at these endpoints lost a chip in 5
    // runs of 6 and none in 8 on NoC 0. TT_NPF_UNIT_NOC1 keeps that form for
    // the bench to reproduce the stop.
    const auto bank_noc = [&](uint32_t b) {
        return (unit.chain & TT_NPF_UNIT_STRIPED) && (unit.chain & TT_NPF_UNIT_NOC1) && b % 2u ? NOC1_BASE : NOC0_BASE;
    };
    const auto bank_local = [&](uint32_t b) { return bank_noc(b) == NOC0_BASE ? t.local : t.relay_local; };
    // The unit before's last records leave from x's place.
    t.waited += npf_wait_id(NOC0_BASE, npf_write_id) + npf_wait_id(NOC0_BASE, npf_write_id + 1u);
    npf_gather(t, unit, stores, ups);
    const uint32_t scales = t.rows + npf_unit_scales_at;
    const volatile TtNpfAt *places = (const volatile TtNpfAt *)(t.rows + npf_unit_places_at);
    // A whole down bank `d`'s columns, beside the ring's first slot past a down bank's bytes: each batch of banks
    // into the rows' records, a part of them in one of two stages in x's place (free once the hidden layer is
    // built), and a whole part to DRAM, a row a write, while the other stage fills.
    const auto columns_out = [&](uint32_t d) {
        const uint32_t part = d / npf_part_banks, in_part = d % npf_part_banks;
        const uint32_t columns = t.ring + TT_NPF_DOWN_BANK_BYTES;
        const uint32_t stage = t.x + part % 2u * TT_NPF_UNIT_ROWS * npf_part_bytes;
        if (d % npf_rows_batch_banks == npf_rows_batch_banks - 1u) {
            const uint32_t from = wall_clock();
            if (in_part < npf_rows_batch_banks) {
                t.waited += npf_wait_id(NOC0_BASE, npf_write_id + part % 2u);
            }
            npf_rows(columns, stage + in_part / npf_rows_batch_banks * npf_rows_batch_bytes, npf_part_bytes, rows);
            t.rows_out += wall_clock() - from;
        }
        if (in_part == npf_part_banks - 1u && !(unit.chain & TT_NPF_UNIT_DROPS)) {
            const uint32_t from = wall_clock();
            for (uint32_t row = 0; row < unit.count; ++row) {
                npf_dram_write(t.local, places[row].coord, places[row].addr + part * npf_part_bytes,
                               stage + row * npf_part_bytes, npf_part_bytes, npf_write_id + part % 2u);
            }
            t.rows_out += wall_clock() - from;
        }
    };
    if (fed) {
        npf_post(t, unit.from_coord, unit.from_counts, npf_ready_at, base + first + 2u, npf_ready_id);
    } else {
        const DramRef at = bank_at(first);
        for (NpfRun read{0u, npf_bank_bytes(first, wide)}; read.pending();) {
            const uint32_t done = read.done;
            noc_read(bank_noc(first), bank_local(first), at.coord, at.addr + done, slot(first) + done, read.next(),
                     npf_read_id + first % 2u);
        }
    }
    for (uint32_t b = first; b < end; ++b) {
        const uint32_t wait_from = wall_clock();
        while (fed ? counts.landed <= base + b : !noc_idle(bank_noc(b), npf_read_id + b % 2u)) {
        }
        t.waited += wall_clock() - wait_from;
        (fed ? t.waited_feeder : t.waited_dram) += wall_clock() - wait_from;
        // This bank on to the follower once it has room, and the next bank's reads: a request whenever its command
        // buffer is free, so BRISC never waits on the NoC between unpacks.
        const DramRef next = bank_at(b + 1u);
        NpfRun relay{0u, feeds ? npf_bank_bytes(b, wide) : 0u};
        NpfRun read{0u, !fed && b + 1u < end ? npf_bank_bytes(b + 1u, wide) : 0u};
        bool landed_due = feeds;
        const auto step = [&]() {
            // The reads first: the next bank has this bank's time to come.
            if (read.pending() && noc_accepted(bank_noc(b + 1u), NOC_READ_BUF)) {
                const uint32_t done = read.done;
                noc_read(bank_noc(b + 1u), bank_local(b + 1u), next.coord, next.addr + done, slot(b + 1u) + done,
                         read.next(), npf_read_id + (b + 1u) % 2u);
                return true;
            }
            const bool write_free = landed_due && counts.ready > base + b && noc_accepted(npf_relay_noc, NOC_WRITE_BUF);
            if (write_free && relay.pending()) {
                const uint32_t at = slot(b) + relay.done;
                noc_write_ordered(npf_relay_noc, t.relay_local, to, at, at, relay.next(), npf_relay_id);
            } else if (write_free) {
                *(volatile uint32_t *)(t.post + npf_landed_at) = base + b + 1u;
                noc_write_ordered(npf_relay_noc, t.relay_local, to, to_counts + npf_landed_at, t.post + npf_landed_at,
                                  4u, npf_relay_id);
                landed_due = false;
            }
            return landed_due || read.pending();
        };
        const bool hidden = b < up_banks;
        const uint32_t math_from = wall_clock();
        t.waited_follower += npf_unit_bank(hidden, wide, blocks, slot(b), hidden ? t.x : t.hidden, scales, step);
        t.math += wall_clock() - math_from;
        if (hidden) {
            // A routed expert's bank is two hidden chunks, a wide one's one.
            const uint32_t chunks = TT_DSV41_HIDDEN_CHUNKS / up_banks;
            pf_unit_pack(format, DataFormat::BFP8, (1u << chunks) - 1u, rows,
                         t.hidden + b * chunks * rows * TT_MVMUL_TILE_DIM * 2u);
            if (b + 1u == up_banks || b + 1u == end) {
                wait_tensix(WAIT_PACK);
            }
        } else {
            const uint32_t h = b - up_banks, d = h / halves, tiles = TT_NPF_BANK_STRIPS / halves;
            const uint32_t columns = t.ring + TT_NPF_DOWN_BANK_BYTES + d % npf_rows_batch_banks * out_bytes;
            pf_unit_pack(format, DataFormat::BF16, (1u << tiles) - 1u, rows,
                         columns + h % halves * tiles * rows * TT_MVMUL_TILE_DIM * 2u);
            wait_tensix(WAIT_PACK);
            if (h % halves + 1u == halves) {
                columns_out(d);
            }
        }
        // The slot is another bank's once the follower has this one whole.
        if (feeds) {
            const uint32_t acked = npf_wait_id(npf_relay_noc, npf_relay_id);
            t.waited += acked;
            t.waited_follower += acked;
        }
        if (fed && b + 2u < end) {
            npf_post(t, unit.from_coord, unit.from_counts, npf_ready_at, base + b + 3u, npf_ready_id);
        }
    }
    // An up part's hidden chunks to its unit's record.
    if (unit.bank_count && ups) {
        const uint32_t chunk_bytes = TT_DSV41_HIDDEN_CHUNKS / up_banks * rows * TT_MVMUL_TILE_DIM * 2u;
        NpfRun out{0u, unit.bank_count * chunk_bytes};
        while (out.pending()) {
            const uint32_t at = first * chunk_bytes + out.done;
            npf_dram_write(t.local, stores.write[unit.hidden_channel], unit.hidden_addr + at, t.hidden + at, out.next(),
                           npf_write_id);
        }
    }
}

static bool npf_unit_ok(const volatile TtNpfUnit &unit) {
    const uint32_t rows = unit.rows, count = unit.count;
    const bool wide = unit.chain & TT_NPF_UNIT_WIDE;
    const uint32_t ups = npf_unit_up_banks(wide), first = unit.bank_first, end = first + unit.bank_count;
    // A down part's banks are whole quarters of the records.
    const uint32_t quarter = (npf_unit_banks(wide) - ups) / 4u;
    const bool parted =
        unit.bank_count == 0u || (unit.hidden_channel < TT_BH_DRAM_CHANNELS && unit.hidden_addr % 64u == 0u &&
                                  (end <= ups || (first >= ups && end <= npf_unit_banks(wide) &&
                                                  (first - ups) % quarter == 0u && unit.bank_count % quarter == 0u)));
    return rows != 0u && rows % TT_MVMUL_TILE_DIM == 0u && rows <= TT_NPF_UNIT_ROWS && count != 0u && count <= rows &&
           (unit.expert_addr | unit.from_counts | unit.to_counts | unit.rows_addr) % 64u == 0u && unit.column < 2u &&
           parted;
}

static void npf_units(const volatile TtNpfUnitsJob &job) {
    const volatile TtNpfUnit *lists = (const volatile TtNpfUnit *)job.list_addr;
    const volatile TtNpfUnitCounts *counts = (const volatile TtNpfUnitCounts *)job.counts_addr;
    const volatile TtNpfGo &go = *(const volatile TtNpfGo *)job.go_addr;
    const uint32_t room = job.units, passes = job.passes;
    const bool planned = job.go_addr != 0u;
    const uint32_t l1 = job.list_addr | job.counts_addr | job.x_addr | job.rows_addr | job.ring_addr | job.hidden_addr |
                        job.stores_addr | job.go_addr | job.done_addr;
    const auto units_ok = [&](const volatile TtNpfUnit *list, uint32_t units) {
        bool ok = units <= room;
        for (uint32_t u = 0; ok && u < units; ++u) {
            ok = npf_unit_ok(list[u]);
        }
        return ok;
    };
    if (room == 0u || passes == 0u || l1 % 64u || !(planned || units_ok(lists, room))) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    NpfTile t{noc_local_coord(NOC0_BASE),
              noc_local_coord(npf_relay_noc),
              job.ring_addr,
              job.x_addr,
              job.rows_addr,
              job.hidden_addr,
              job.counts_addr + room * uint32_t(sizeof(TtNpfUnitCounts))};
    for (uint32_t id = npf_read_id; id <= npf_ready_id; ++id) {
        noc_clear_outstanding(NOC0_BASE, id);
    }
    noc_clear_outstanding(npf_relay_noc, npf_relay_id);
    noc_clear_outstanding(NOC1_BASE, npf_read_id);
    noc_clear_outstanding(NOC1_BASE, npf_read_id + 1u);
    const uint32_t begin = wall_clock();
    uint32_t waited_go = 0;
    trisc_start(1u, dsv41_math_start);
    for (uint32_t pass = 0; pass < passes; ++pass) {
        const uint32_t parity = planned ? pass % 2u : 0u;
        const volatile TtNpfUnit *list = lists + parity * room;
        const volatile TtNpfStores &stores = npf_stores(job.stores_addr, planned, pass);
        uint32_t units = room;
        if (planned) {
            const uint32_t from = wall_clock();
            while (go.pass != pass + 1u) {
            }
            waited_go += wall_clock() - from;
            units = go.units;
            if (!units_ok(list, units)) {
                trisc_stop(1u);
                ep32_fail(TT_EP32_ERROR_JOB);
                return;
            }
        }
        for (uint32_t u = 0; u < units; ++u) {
            npf_unit(t, list[u], counts[u], stores, pass * npf_pass_banks);
        }
        if (planned) {
            // Its answer once its last records are in DRAM.
            t.waited += npf_wait_id(NOC0_BASE, npf_write_id) + npf_wait_id(NOC0_BASE, npf_write_id + 1u) +
                        npf_wait_id(NOC0_BASE, npf_ready_id);
            const uint32_t answer = t.post + uint32_t(sizeof(TtNpfUnitCounts));
            *(volatile uint32_t *)answer = pass + 1u;
            noc_write(NOC0_BASE, t.local, job.done_coord, job.done_addr, answer, uint32_t(sizeof(TtNpfGo)),
                      npf_ready_id, true);
        }
    }
    t.waited += npf_wait_id(NOC0_BASE, npf_write_id) + npf_wait_id(NOC0_BASE, npf_write_id + 1u) +
                npf_wait_id(NOC0_BASE, npf_ready_id);
    trisc_stop(1u);
    pf_unit_end();
    volatile uint32_t *cycles = (volatile uint32_t *)job.cycles_addr;
    cycles[0] = wall_clock() - begin;
    cycles[1] = t.waited;
    cycles[2] = t.math;
    cycles[3] = t.waited_dram;
    cycles[4] = t.waited_feeder;
    cycles[5] = t.waited_follower;
    cycles[6] = t.gather;
    cycles[7] = t.spans;
    cycles[8] = t.rows_out;
    cycles[9] = waited_go;
}

// A record's source register fills and the pairs a row's records make.
constexpr uint32_t npf_sum_sections = TT_NPF_ROW_OUT_BYTES / TT_NPF_SUM_SECTION_BYTES;
constexpr uint32_t npf_sum_pairs = (TT_NPF_SUM_PARTS + 1u) / 2u;
constexpr uint32_t npf_sum_datums = TT_NPF_SUM_SECTION_BYTES / 2u;
// A section's instructions but its last ELWADD in BRISC's replay buffer, the unit kernel's slots: BRISC's issue of
// its ten would bind the sums (1,403 cycles a row's adds, 1,356 of them the issue).
constexpr uint32_t npf_sum_replay = pf_unit_replay, npf_sum_replay_count = 9u;
static_assert(npf_sum_replay + npf_sum_replay_count <= 32u);

// The sums' formats and counters: each unpacker a section an UNPACR and on to the next (unpacker 0's Z and unpacker
// 1's Y the section), FP32 Dst packed to BF16, AddrMod 3 the registers' next eight rows and AddrMod 5 the sources'
// first and Dst's next. Records the section and returns its REPLAY.
static uint32_t npf_sums_begin() {
    math_pack_config(DataFormat::BF16, DataFormat::BF16, DataFormat::BF16, true);
    pack_config(true, false, false);
    unpack0_config(DataFormat::BF16, TT_MVMUL_TILE_DIM, npf_sum_datums / TT_MVMUL_TILE_DIM, 0u, false, false);
    unpack0_destination(TT_MVMUL_TILE_DIM);
    unpack1_descriptor(DataFormat::BF16, npf_sum_datums);
    cfg(113u, 1u); // unpack1: Y dimension
    TTI_SETADCXY(3u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCZW(3u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCXX(1u, npf_sum_datums - 1u, 0u);
    TTI_SETADCXX(2u, npf_sum_datums - 1u, 0u);
    TTI_SETC16(15u, 0x0808u); // AddrMod3 AB: SrcA += 8, SrcB += 8
    TTI_SETC16(31u, 0x0008u); // AddrMod3 Dst: += 8
    TTI_SETC16(17u, 0x8080u); // AddrMod5 AB: clear SrcA/SrcB rows
    TTI_SETC16(33u, 0x0008u); // AddrMod5 Dst: += 8
    mvmul_reset_state();
    tensix_instruction(TT_OP_REPLAY(npf_sum_replay, npf_sum_replay_count, 0u, 1u));
    TTI_UNPACR(0u, 0x01u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
    TTI_UNPACR(1u, 0x04u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
    for (uint32_t i = 0; i < 7u; ++i) {
        TTI_ELWADD(0u, 1u, 0u, 3u, 0u);
    }
    return TT_OP_REPLAY(npf_sum_replay, npf_sum_replay_count, 0u, 0u);
}

// One row's sum: its records at `parts` (TT_NPF_SUM_ROW_BYTES) into Dst rows 0 on, all of it undefined first so the
// first pair adds to zero; a pair of records' section into SrcA and SrcB (`replay`, npf_sums_begin's) and eight
// ELWADDs, the odd record's pair the zeros at `zeros`. Then packed to `output`.
static void npf_sum_row(uint32_t replay, uint32_t parts, uint32_t zeros, uint32_t output) {
    TTI_STALLWAIT(STALL_CFG, WAIT_UNPACK0 | WAIT_UNPACK1);
    set_base_cfg_pipelined(L1Base::Unpack0, parts, 0u);
    set_base_cfg_pipelined(L1Base::Unpack1, parts, 2u);
    TTI_ZEROACC(3u, 0u, 0u, 0u, 0u);
    for (uint32_t pair = 0; pair < npf_sum_pairs; ++pair) {
        const uint32_t a = 2u * pair * npf_sum_sections;
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
        tensix_instruction(TT_OP_SETADC(1u, 0u, 2u, a));
        if (2u * pair + 1u == TT_NPF_SUM_PARTS) {
            TTI_STALLWAIT(STALL_CFG, WAIT_UNPACK1);
            set_base_cfg_pipelined(L1Base::Unpack1, zeros, 2u);
            TTI_SETADC(2u, 0u, 1u, 0u);
        } else {
            tensix_instruction(TT_OP_SETADC(2u, 0u, 1u, a + npf_sum_sections));
        }
        for (uint32_t s = 0; s < npf_sum_sections; ++s) {
            tensix_instruction(replay);
            TTI_ELWADD(3u, 1u, 0u, 5u, 0u);
        }
    }
    pack_dst_rows(0u, npf_sum_sections * 64u, output, 32u);
}

// A lap's rows that count (TtNpfCounted) from the line at `addr` of the stores' channel 0, its segments' first,
// read to the line at `to` (L1) under NoC 0's `id`.
static TtNpfCounted npf_counted_read(const volatile TtNpfStores &stores, uint32_t addr, uint32_t to, uint32_t id) {
    noc_read(NOC0_BASE, noc_local_coord(NOC0_BASE), stores.read[0][1], addr, to, 64u, id);
    npf_wait_reads(id);
    FENCE(); // The line landed behind the data cache.
    const volatile uint32_t *line = (const volatile uint32_t *)to;
    return {line[TT_NPF_SEGMENTS_COUNTED_WORD], line[TT_NPF_SEGMENTS_COUNTED_COUNT_WORD]};
}

static void npf_sums(const volatile TtNpfSumsJob &job) {
    constexpr uint32_t batch = TT_NPF_SUM_BATCH, channels = TT_BH_DRAM_CHANNELS, half = channels / 2u;
    constexpr uint32_t chunk = TT_NPF_ROUTES_CHUNK, endpoints = TT_BH_DRAM_ENDPOINTS;
    const uint32_t first = job.first, end = first + job.rows, local = noc_local_coord(NOC0_BASE);
    if (job.rows == 0u || (job.counted_addr && job.go_addr) ||
        (job.stores_addr | job.experts_addr | job.routes_addr | job.parts_addr | job.out_addr | job.counted_addr) %
            64u) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    const volatile TtNpfStores *both = (const volatile TtNpfStores *)job.stores_addr;
    const volatile TtNpfExpert *experts = (const volatile TtNpfExpert *)job.experts_addr;
    const uint32_t zeros = job.parts_addr, shared_rows = both[0].shared_rows;
    uint32_t place = 0;
    noc_clear_outstanding(NOC0_BASE, npf_read_id);
    noc_clear_outstanding(NOC0_BASE, npf_write_id);
    // The tile's rows that count, [sum_first, sum_end): the sums of its others are zeros.
    const TtNpfCounted counted = job.counted_addr
                                     ? npf_counted_read(both[0], job.counted_addr, job.routes_addr, npf_read_id)
                                     : TtNpfCounted{first, job.rows};
    if (job.counted_addr && !npf_counted_within(counted, both[0].home_rows)) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    const uint32_t counted_end = counted.first + counted.count;
    const uint32_t sum_first = counted.first < first ? first : counted.first < end ? counted.first : end;
    const uint32_t sum_end = counted_end > end ? end : counted_end > sum_first ? counted_end : sum_first;
    const auto parts = [&](uint32_t row) {
        return zeros + TT_NPF_ROW_OUT_BYTES + row % (2u * batch) * TT_NPF_SUM_ROW_BYTES;
    };
    const auto wait_reads = [&] {
        noc_wait_accepted(NOC0_BASE, NOC_READ_BUF);
        return npf_wait_id(NOC0_BASE, npf_read_id);
    };
    // Row `row`'s routes: its chunk in one of the two kept, read when the rows first reach it.
    uint32_t kept[2] = {~0u, ~0u}, waited = 0;
    const auto routes = [&](uint32_t row) {
        const uint32_t c = row / chunk, at = job.routes_addr + c % 2u * TT_NOC_MAX_BULK_BYTES;
        if (kept[c % 2u] != c) {
            waited += wait_reads();
            noc_read(NOC0_BASE, local, both[place].read[c % channels][c / channels % endpoints],
                     both[place].routes_addr + c / channels * TT_NOC_MAX_BULK_BYTES, at, TT_NOC_MAX_BULK_BYTES,
                     npf_read_id);
            waited += wait_reads();
            kept[c % 2u] = c;
        }
        return (const volatile TtNpfRoutes *)(at + row % chunk * uint32_t(sizeof(TtNpfRoutes)));
    };
    // The records of the batch from `from` on, each to its place in its row's.
    const auto read = [&](uint32_t from) {
        for (uint32_t row = from; row < sum_end && row < from + batch; ++row) {
            const volatile TtNpfRoutes *line = routes(row);
            for (uint32_t k = 0; k < TT_NPF_SUM_PARTS; ++k) {
                const uint32_t expert =
                    k < TT_DSV41_TOP_K ? line->expert[k] : TT_DSV41_EXPERTS + npf_shared_copy(row, shared_rows);
                const uint32_t record = npf_record_index(row, k);
                const uint32_t channel = npf_record_column(experts[expert].channel) * half + record % half;
                noc_read(NOC0_BASE, local, both[place].read[channel][record / half % endpoints],
                         both[place].record_addr + record / half * TT_NPF_ROW_OUT_BYTES,
                         parts(row) + k * TT_NPF_ROW_OUT_BYTES, TT_NPF_ROW_OUT_BYTES, npf_read_id);
            }
        }
    };
    // The sums of the rows [from, upto), which do not count: the record of zeros.
    const auto zero = [&](uint32_t from, uint32_t upto) {
        for (uint32_t row = from; row < upto; ++row) {
            npf_dram_write(local, both[place].write[row % channels],
                           both[place].sum_addr + row / channels * TT_NPF_ROW_OUT_BYTES, zeros, TT_NPF_ROW_OUT_BYTES,
                           npf_write_id);
        }
    };
    const volatile TtNpfGo &go = *(const volatile TtNpfGo *)job.go_addr;
    const bool planned = job.go_addr != 0u;
    const uint32_t begin = wall_clock();
    uint32_t math = 0, waited_writes = 0;
    const uint32_t replay = npf_sums_begin();
    // The record of zeros: Dst's rows, all undefined, packed.
    TTI_ZEROACC(3u, 0u, 0u, 0u, 0u);
    pack_dst_rows(0u, npf_sum_sections * 64u, zeros, 32u);
    for (uint32_t pass = 0; pass < (planned ? job.passes : 1u); ++pass) {
        while (planned && go.pass != pass + 1u) {
        }
        place = planned ? pass % TT_NPF_STORE_PLACES : 0u;
        kept[0] = ~0u;
        kept[1] = ~0u;
        zero(first, sum_first);
        zero(sum_end, end);
        read(sum_first);
        for (uint32_t from = sum_first; from < sum_end; from += batch) {
            const uint32_t count = sum_end - from < batch ? sum_end - from : batch;
            waited += wait_reads();
            read(from + batch);
            waited_writes += npf_wait_id(NOC0_BASE, npf_write_id);
            const uint32_t math_from = wall_clock();
            for (uint32_t i = 0; i < count; ++i) {
                npf_sum_row(replay, parts(from + i), zeros, job.out_addr + i * TT_NPF_ROW_OUT_BYTES);
            }
            math += wall_clock() - math_from;
            for (uint32_t i = 0; i < count; ++i) {
                const uint32_t row = from + i;
                npf_dram_write(local, both[place].write[row % channels],
                               both[place].sum_addr + row / channels * TT_NPF_ROW_OUT_BYTES,
                               job.out_addr + i * TT_NPF_ROW_OUT_BYTES, TT_NPF_ROW_OUT_BYTES, npf_write_id);
            }
        }
        // The last write may be one of zeros with no request after it.
        noc_wait_accepted(NOC0_BASE, NOC_WRITE_BUF);
        waited_writes += npf_wait_id(NOC0_BASE, npf_write_id);
        if (planned) {
            const uint32_t answer = job.go_addr + uint32_t(sizeof(TtNpfGo));
            *(volatile uint32_t *)answer = pass + 1u;
            noc_write(NOC0_BASE, local, job.done_coord, job.done_addr, answer, uint32_t(sizeof(TtNpfGo)), npf_write_id,
                      true);
            waited_writes += npf_wait_id(NOC0_BASE, npf_write_id);
        }
    }
    hc_dots_end();
    volatile uint32_t *cycles = (volatile uint32_t *)job.cycles_addr;
    cycles[0] = wall_clock() - begin;
    cycles[1] = waited;
    cycles[2] = math;
    cycles[3] = waited_writes;
}

// Lines of the plan tile's work area a write to a tile leaves from: as many go before it waits for them.
constexpr uint32_t npf_plan_stage_lines = 32u;
constexpr uint32_t npf_plan_table_words = TT_NPF_EXPERT_PLACES + 1u;

// The routes of the rows `counted` of a pass (its routes from `routes` in a channel) to `each(row, line)`: a chunk
// a read into one of two at `chunks`, the next chunk's read under this one's rows.
template<typename Each>
static void npf_plan_scan(const volatile TtNpfStores &stores, uint32_t routes, uint32_t local, TtNpfCounted counted,
                          uint32_t chunks, Each &&each) {
    constexpr uint32_t chunk = TT_NPF_ROUTES_CHUNK, channels = TT_BH_DRAM_CHANNELS, bulk = TT_NOC_MAX_BULK_BYTES;
    const uint32_t end = counted.first + counted.count, count = (end + chunk - 1u) / chunk;
    const auto read = [&](uint32_t c) {
        noc_read(NOC0_BASE, local, stores.read[c % channels][c / channels % TT_BH_DRAM_ENDPOINTS],
                 routes + c / channels * bulk, chunks + c % 2u * bulk, bulk, npf_read_id + c % 2u);
    };
    if (counted.count == 0u) {
        return;
    }
    read(counted.first / chunk);
    for (uint32_t c = counted.first / chunk; c < count; ++c) {
        if (c + 1u < count) {
            read(c + 1u);
        }
        noc_wait_accepted(NOC0_BASE, NOC_READ_BUF);
        (void)npf_wait_id(NOC0_BASE, npf_read_id + c % 2u);
        const volatile TtNpfRoutes *lines = (const volatile TtNpfRoutes *)(chunks + c % 2u * bulk);
        const uint32_t base = c * chunk, skipped = counted.first > base ? counted.first - base : 0u;
        for (uint32_t i = skipped; i < chunk && base + i < end; ++i) {
            each(base + i, lines[i]);
        }
    }
}

// `bytes` of L1 at `from`, whole lines, to `addr` of the endpoint `coord`, and waits for them.
static void npf_plan_store(uint32_t local, uint32_t coord, uint32_t addr, uint32_t from, uint32_t bytes) {
    NpfRun run{0u, bytes};
    while (run.pending()) {
        const uint32_t done = run.done;
        npf_dram_write(local, coord, addr + done, from + done, run.next(), npf_write_id);
    }
    noc_wait_accepted(NOC0_BASE, NOC_WRITE_BUF);
    (void)npf_wait_id(NOC0_BASE, npf_write_id);
}

// A plan tile's 64 B lines to other tiles, each from the next of the lines at `stage`, in the order sent.
struct NpfPlanLines {
    uint32_t stage, staged = 0;
    // A line to `addr` of the tile `coord`: `fill` writes its words.
    template<typename Fill> void send(uint32_t coord, uint32_t addr, Fill &&fill) {
        if (staged == npf_plan_stage_lines) {
            noc_wait_accepted(NOC0_BASE, NOC_WRITE_BUF);
            (void)npf_wait_id(NOC0_BASE, npf_relay_id);
            staged = 0u;
        }
        volatile uint32_t *line = (volatile uint32_t *)(stage + staged++ * 64u);
        fill(line);
        noc_write_ordered(NOC0_BASE, noc_local_coord(NOC0_BASE), coord, addr, uint32_t(line), 64u, npf_relay_id);
    }
    // The same go for all program tiles. The source line is immutable
    // until every request has been acknowledged. Keep the normal limit
    // on requests per drain, including earlier writes by the planner.
    void all(const volatile uint32_t *coords, uint32_t tiles, uint32_t turn, uint32_t lap) {
        const auto drain = [&] {
            noc_wait_accepted(NOC0_BASE, NOC_WRITE_BUF);
            (void)npf_wait_id(NOC0_BASE, npf_relay_id);
            staged = 0u;
        };
        if (staged) drain();
        volatile uint32_t *line = (volatile uint32_t *)stage;
        line[0] = turn;
        line[1] = 0u;
        line[2] = lap;
        for (uint32_t i = 3u; i < 16u; ++i) line[i] = 0u;
        settle(stage + 60u);
        noc_reserve_ordered_writes(NOC0_BASE, NOC_WRITE_BUF, noc_local_coord(NOC0_BASE));
        noc_wr(NOC0_BASE, NOC_WRITE_BUF, NOC_TARG_ADDR_LO, stage);
        noc_wr(NOC0_BASE, NOC_WRITE_BUF, NOC_RET_ADDR_LO, TT_NPF_PROGRAM_GO_ADDR);
        noc_wr(NOC0_BASE, NOC_WRITE_BUF, NOC_PACKET_TAG, npf_relay_id << 10);
        noc_wr(NOC0_BASE, NOC_WRITE_BUF, NOC_AT_LEN_BE, 64u);
        for (uint32_t first = 0; first < tiles; first += npf_plan_stage_lines) {
            const uint32_t next = first + npf_plan_stage_lines;
            const uint32_t end = next < tiles ? next : tiles;
            for (uint32_t t = first; t < end; ++t) {
                const uint32_t coord = coords[t];
                noc_wait_accepted(NOC0_BASE, NOC_WRITE_BUF);
                noc_wr(NOC0_BASE, NOC_WRITE_BUF, NOC_RET_ADDR_HI, coord);
                noc_wr(NOC0_BASE, NOC_WRITE_BUF, NOC_CMD_CTRL, 1u);
            }
            drain();
        }
    }
    // A tile's go (TtNpfGo), a program tile's with the run's lap of its turn.
    void go(uint32_t coord, uint32_t addr, uint32_t pass, uint32_t units, uint32_t lap = 0u) {
        send(coord, addr, [&](volatile uint32_t *line) {
            line[0] = pass;
            line[1] = units;
            line[2] = lap;
            for (uint32_t i = 3; i < 16u; ++i) {
                line[i] = 0u;
            }
        });
    }
};

// A plan tile's work on a stream's expert stage: the plan, the experts' counts and each one's next route's place,
// two chunks of routes, and the routes it sorts at a time, `room` of them at `sorted`.
struct NpfPlanWork {
    NpfPlan &plan;
    uint32_t *counts, *next;
    uint32_t chunks, sorted, room;
};
// A pacer's units in parts (TtNpfPacerJob's unit_parts): the up parts a unit, 0 for whole units, and the program
// tiles' coords.
struct NpfPlanParts {
    uint32_t ups;
    const volatile uint32_t *coords;
};
// Why a stream's plan gave up (TT_NPF_PLAN_GAVE_UP_*, 0 if it did not) and over what.
struct NpfPlanGaveUp {
    uint32_t why, what;
};

// A row's routes as its pairs: each(row, rank, expert, weight) for each of its experts.
template<typename Each> static void npf_routes_pairs(uint32_t row, const volatile TtNpfRoutes &line, Each &&each) {
    for (uint32_t k = 0; k < TT_DSV41_TOP_K; ++k) {
        each(row, k, line.expert[k], ((const volatile uint32_t *)line.weight)[k]);
    }
}

// The lists of pairs the homes of the mask `homes` sent a chip, each whole in its place of `bytes` at `at` (L1), as
// its pairs store at `addr` holds them (TtNpfPair).
struct NpfPairsHeld {
    uint32_t at, bytes, homes, addr;
    const volatile uint32_t *list(uint32_t s) const {
        return (const volatile uint32_t *)(at + s * bytes);
    }
    // Every list's bytes [from(s), upto(s)) from the stores `of`.
    template<typename From, typename Upto>
    void read(const volatile TtNpfStores &of, uint32_t local, From &&from, Upto &&upto) const {
        for (uint32_t left = homes; left; left &= left - 1u) {
            const uint32_t s = uint32_t(__builtin_ctz(left)), slot = s / TT_BH_DRAM_CHANNELS * bytes;
            NpfRun run{from(s), upto(s)};
            while (run.pending()) {
                const uint32_t done = run.done;
                noc_read(NOC0_BASE, local, of.read[s % TT_BH_DRAM_CHANNELS][s / TT_BH_DRAM_CHANNELS % 2u],
                         addr + slot + done, at + s * bytes + done, run.next(), npf_read_id);
            }
        }
        npf_wait_reads(npf_read_id);
        FENCE(); // The lists landed behind the data cache.
    }
    // Every pair to each(row, rank, expert, weight).
    template<typename Each> void scan(Each &&each) const {
        for (uint32_t left = homes; left; left &= left - 1u) {
            const volatile uint32_t *held = list(uint32_t(__builtin_ctz(left)));
            const volatile TtNpfPair *pair = (const volatile TtNpfPair *)(held + 16u);
            for (uint32_t i = 0; i < held[0]; ++i) {
                each(pair[i].row & ((1u << TT_NPF_ROUTE_RANK) - 1u), pair[i].row >> TT_NPF_ROUTE_RANK, pair[i].expert,
                     pair[i].weight);
            }
        }
    }
};

// Plans the expert stage of a stream of passes of `rows` rows, the shared expert's rows `shared` of it
// (npf_plan_chains): counts the routes `scan` gives
// (`scan(each)` calls each(row, rank, expert, weight) for every route, a row by the ring's) by expert, plans the chains
// and their rounds, sends each tile its units to list_addr of its L1 and writes the routes sorted by expert, the units'
// lists, to lists_addr of the layout's lists_coord. `shared_row(i)` is the shared expert's row i as its
// list names it; `lap(part)` is called after each of the four parts.
template<typename Scan, typename SharedRow, typename Lap>
static NpfPlanGaveUp npf_plan_stream(const NpfPlanWork &work, const TtNpfLayout &layout,
                                     const volatile TtNpfExpert *experts, const volatile TtNpfStores &stores,
                                     NpfPlanLines &lines, TtNpfCounted shared, uint32_t rows, uint32_t lists_addr,
                                     uint32_t list_addr, Scan &&scan, SharedRow &&shared_row, Lap &&lap,
                                     NpfPlanParts parts = {0u, nullptr}) {
    constexpr uint32_t routed = TT_DSV41_EXPERTS, rank = TT_NPF_ROUTE_RANK;
    constexpr uint32_t route_bytes = uint32_t(sizeof(TtNpfRoute));
    NpfPlan &plan = work.plan;
    uint32_t *counts = work.counts, *next = work.next;
    volatile uint32_t *words = (volatile uint32_t *)work.sorted;
    const uint32_t local = noc_local_coord(NOC0_BASE), room = work.room, sorted = work.sorted;
    for (uint32_t e = 0; e < npf_plan_table_words; ++e) {
        ((volatile uint32_t *)counts)[e] = 0u;
    }
    // The first route that names no expert.
    uint32_t stray = routed;
    scan([&](uint32_t, uint32_t, uint32_t expert, uint32_t) {
        stray = expert >= routed && stray == routed ? expert : stray;
        ++counts[expert < routed ? expert : routed];
    });
    lap(0u);
    if (stray != routed) {
        return {TT_NPF_PLAN_GAVE_UP_ROUTE, stray};
    }
    if (!npf_plan_chains(plan, layout, counts, shared, rows)) {
        return {TT_NPF_PLAN_GAVE_UP_CHAINS, plan.chains};
    }
    // A unit in parts has the hidden record of its place among the lap's units: a place's units after those of the
    // places before it, the shared expert's last. `next` holds each place's first until the sort takes it.
    uint32_t lap_units = 0;
    for (uint32_t e = 0; parts.ups && e <= routed; ++e) {
        const uint32_t end = plan.run[e < routed ? e + 1u : TT_NPF_EXPERT_PLACES];
        next[e] = lap_units;
        lap_units += (end - plan.run[e] + TT_NPF_UNIT_ROWS - 1u) / TT_NPF_UNIT_ROWS;
    }
    if (lap_units > layout.hidden_units) {
        return {TT_NPF_PLAN_GAVE_UP_HIDDEN, lap_units};
    }
    if (!npf_plan_place(plan, layout, experts)) {
        return {TT_NPF_PLAN_GAVE_UP_ROUNDS, plan.chains};
    }
    lap(1u);
    // The first tile whose units pass its list.
    uint32_t over = TT_NPF_PLAN_TILES;
    const auto unit_out = [&](uint32_t coord, uint32_t addr, const TtNpfUnit &unit) {
        lines.send(coord, addr, [&](volatile uint32_t *line) {
            for (uint32_t i = 0; i < 16u; ++i) {
                line[i] = ((const uint32_t *)&unit)[i];
            }
        });
    };
    (void)npf_plan_units(
        plan, layout, experts, stores.read, layout.lists_coord, lists_addr,
        [&](uint32_t t, uint32_t index, const TtNpfUnit &unit, uint32_t share, uint32_t shares, uint32_t place,
            uint32_t first) {
            if (index >= layout.list_units) {
                over = over == TT_NPF_PLAN_TILES ? t : over;
                return;
            }
            if (parts.ups == 0u) {
                unit_out(layout.coord[t], list_addr + index * uint32_t(sizeof(TtNpfUnit)), unit);
                return;
            }
            // Its parts on the tile's program tiles: the up parts' lists, then the down parts', each part's
            // chain its own of the tiles before and after. A share's parts are its share of the unit's, and the
            // unit's hidden record that of its place among the lap's units, a chain's units a channel each.
            TtNpfUnit whole = unit;
            const uint32_t record = next[place < routed ? place : routed] + first / TT_NPF_UNIT_ROWS;
            whole.hidden_channel = record % TT_BH_DRAM_CHANNELS;
            whole.hidden_addr = stores.hidden_addr + record / TT_BH_DRAM_CHANNELS * TT_NPF_HIDDEN_BYTES;
            // The endpoint its expert is read through, which its parts take in turn from.
            uint32_t through = 0;
            for (uint32_t e = 0; e < TT_BH_DRAM_CHANNELS * TT_BH_DRAM_ENDPOINTS; ++e) {
                through = stores.read[e / TT_BH_DRAM_ENDPOINTS][e % TT_BH_DRAM_ENDPOINTS] == unit.coord ? e : through;
            }
            for (uint32_t down = 0; down < 2u; ++down) {
                const uint32_t count = down ? npf_unit_down_parts(parts.ups) : parts.ups;
                for (uint32_t p = 0; p < count; ++p) {
                    TtNpfUnit part = npf_unit_part(whole, down, share * count + p, shares * count);
                    part.coord =
                        stores
                            .read[through / TT_BH_DRAM_ENDPOINTS][(through + share * count + p) % TT_BH_DRAM_ENDPOINTS];
                    part.from_coord = part.chain & TT_NPF_UNIT_FED ? parts.coords[(t + 1u) * parts.ups + p] : 0u;
                    part.to_coord = part.chain & TT_NPF_UNIT_FEEDS ? parts.coords[(t - 1u) * parts.ups + p] : 0u;
                    unit_out(parts.coords[t * parts.ups + p],
                             list_addr + (down * layout.list_units + index) * uint32_t(sizeof(TtNpfUnit)), part);
                }
            }
        });
    lap(2u);
    if (over != TT_NPF_PLAN_TILES) {
        return {TT_NPF_PLAN_GAVE_UP_LIST, over};
    }
    // The routed experts' routes, as many places' runs at a time as the work area holds: the lines' ends past a
    // run are row 0, then the routes of the stream that fall in them, each to its place's next.
    for (uint32_t first = 0; first < routed;) {
        uint32_t last = first;
        while (last < routed && plan.run[last + 1u] - plan.run[first] <= room) {
            ++last;
        }
        if (last == first) {
            return {TT_NPF_PLAN_GAVE_UP_RUN, counts[first]};
        }
        for (uint32_t e = first; e < last; ++e) {
            next[e] = plan.run[e] - plan.run[first];
            for (uint32_t i = next[e] + counts[e]; i < plan.run[e + 1u] - plan.run[first]; ++i) {
                words[2u * i] = 0u;
                words[2u * i + 1u] = 0u;
            }
        }
        scan([&](uint32_t row, uint32_t k, uint32_t expert, uint32_t weight) {
            if (expert - first < last - first) {
                const uint32_t i = next[expert]++;
                words[2u * i] = row | k << rank;
                words[2u * i + 1u] = weight;
            }
        });
        npf_plan_store(local, layout.lists_coord, lists_addr + plan.run[first] * route_bytes, sorted,
                       (plan.run[last] - plan.run[first]) * route_bytes);
        first = last;
    }
    // The shared expert's: every row in order at weight 1, then a unit's reach of row 0 past the last.
    const uint32_t listed = plan.run[TT_NPF_EXPERT_PLACES] - plan.run[routed] + TT_NPF_UNIT_ROWS;
    for (uint32_t first = 0; first < listed; first += room) {
        const uint32_t count = listed - first < room ? listed - first : room;
        for (uint32_t i = 0; i < count; ++i) {
            const uint32_t at = first + i;
            const bool row = at < shared.count;
            words[2u * i] = row ? shared_row(at) | TT_DSV41_TOP_K << rank : 0u;
            words[2u * i + 1u] = row ? 0x3F800000u : 0u;
        }
        npf_plan_store(local, layout.lists_coord, lists_addr + (plan.run[routed] + first) * route_bytes, sorted,
                       count * route_bytes);
    }
    lap(3u);
    return {0u, 0u};
}

static void npf_plan(const volatile TtNpfPlanJob &job) {
    constexpr uint32_t rank = TT_NPF_ROUTE_RANK, bulk = TT_NOC_MAX_BULK_BYTES;
    constexpr uint32_t route_bytes = uint32_t(sizeof(TtNpfRoute));
    const uint32_t rows = job.rows, local = noc_local_coord(NOC0_BASE);
    const volatile TtNpfStores *both = (const volatile TtNpfStores *)job.stores_addr;
    const volatile TtNpfExpert *experts = (const volatile TtNpfExpert *)job.experts_addr;
    const TtNpfLayout &layout = *(const TtNpfLayout *)job.layout_addr;
    if (layout.odd_banks_noc1) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    const volatile TtNpfGo *done = (const volatile TtNpfGo *)job.done_addr;
    uint32_t at = job.work_addr;
    const auto take = [&](uint32_t bytes) {
        const uint32_t taken = at;
        at += (bytes + 63u) / 64u * 64u;
        return taken;
    };
    NpfPlan &plan = *(NpfPlan *)take(uint32_t(sizeof(NpfPlan)));
    uint32_t *counts = (uint32_t *)take(npf_plan_table_words * 4u), *next = (uint32_t *)take(npf_plan_table_words * 4u);
    const uint32_t chunks = take(2u * bulk), stage = take(npf_plan_stage_lines * 64u), sorted = at;
    const uint32_t l1 =
        job.stores_addr | job.experts_addr | job.layout_addr | job.done_addr | job.work_addr | job.posted_addr;
    if (rows == 0u || job.passes == 0u || l1 % 64u || job.work_bytes % 64u ||
        at + 2u * bulk > job.work_addr + job.work_bytes || layout.tiles > TT_NPF_PLAN_TILES ||
        layout.sums_tiles > TT_NPF_PLAN_SUMS_TILES || layout.in_places == 0u || layout.site_places == 0u ||
        layout.attention_places == 0u || layout.in_places > TT_NPF_STORE_PLACES ||
        layout.site_places > TT_NPF_STORE_PLACES || layout.attention_places > TT_NPF_STORE_PLACES ||
        layout.kept_places == 0u || layout.kept_places > TT_NPF_STORE_PLACES) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    for (uint32_t stage = 0; stage < TT_NPF_PLAN_STAGES; ++stage) {
        const TtNpfStage &of = layout.stage[stage];
        if (of.lanes == 0u || of.tiles % of.lanes) {
            ep32_fail(TT_EP32_ERROR_JOB);
            return;
        }
    }
    // A stream's rows by the ring of the passes' places (TtNpfPlanJob).
    const bool streams = job.stream_passes != 0u;
    if (streams && (job.stream_passes > layout.site_places || layout.site_places * rows > 1u << rank ||
                    job.stream_behind > TT_NPF_PLAN_STAGES)) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    const auto ring_row = [&](uint32_t pass) { return streams ? pass % layout.site_places * rows : 0u; };
    // The routes the work area sorts at a time.
    const uint32_t room = (job.work_addr + job.work_bytes - sorted) / route_bytes;
    const NpfPlanWork work{plan, counts, next, chunks, sorted, room};
    for (uint32_t id = npf_read_id; id <= npf_ready_id; ++id) {
        noc_clear_outstanding(NOC0_BASE, id);
    }
    NpfPlanLines lines{stage};
    const auto go = [&](uint32_t coord, uint32_t addr, uint32_t pass, uint32_t units) {
        lines.go(coord, addr, pass, units);
    };
    const uint32_t begin = wall_clock();
    uint32_t spent[8], first_left = 0;
    // Through a volatile pointer: the image has no memset.
    for (uint32_t part = 0; part < 8u; ++part) {
        ((volatile uint32_t *)spent)[part] = 0u;
    }
    bool ok = true;
    // Why the plan gave a pass up (TT_NPF_PLAN_GAVE_UP_*), at which pass and over what: the first reason holds.
    // And the passes' rounds: the most of one, their sum, and the most chains of one.
    uint32_t gave_up[3] = {}, packed[3] = {};
    for (uint32_t word = TT_NPF_PLAN_GAVE_UP_WORD; word < 16u; ++word) {
        ((volatile uint32_t *)job.cycles_addr)[word] = 0u;
    }
    const auto give_up = [&](uint32_t why, uint32_t pass, uint32_t what) {
        if (ok) {
            gave_up[0] = why;
            gave_up[1] = pass;
            gave_up[2] = what;
        }
        ok = false;
    };
    // The routing of a pass: the router tiles' gos and the merge tile's, whose answer says its routes are in DRAM.
    const volatile TtNpfGo &merged = done[layout.tiles + layout.sums_tiles];
    const auto routing_go = [&](uint32_t pass) {
        for (uint32_t g = 0; g < TT_DSV41_BLOCK_CHIPS; ++g) {
            go(layout.router_coord[g], layout.router_go_addr, pass, 0u);
        }
        go(layout.merge_coord, layout.merge_go_addr, pass, 0u);
    };
    // The stages around the expert stage: the passes each has been given, and those all its tiles have answered
    // (every pass of a stage the layout has none of).
    uint32_t given[TT_NPF_PLAN_STAGES], routing_given = 0, routing_window = 1u;
    // Through a volatile pointer: the image has no memset for an initializer this long.
    for (uint32_t stage = 0; stage < TT_NPF_PLAN_STAGES; ++stage) {
        ((volatile uint32_t *)given)[stage] = 0u;
    }
    // A stage's passes done: every pass before the first one a lane of its tiles has yet to answer.
    const auto stage_done = [&](uint32_t stage) {
        const TtNpfStage &of = layout.stage[stage];
        uint32_t least = job.passes;
        for (uint32_t i = 0; i < of.tiles; ++i) {
            const uint32_t lane = i / (of.tiles / of.lanes);
            const uint32_t pass = done[npf_plan_stage_answer(stage, i)].pass * of.lanes + lane;
            least = pass < least ? pass : least;
        }
        return least;
    };
    // The stage's next pass to the lane whose turn it is.
    const auto stage_go = [&](uint32_t stage) {
        const TtNpfStage &of = layout.stage[stage];
        const uint32_t lane_tiles = of.tiles / of.lanes, lane = given[stage] % of.lanes;
        const uint32_t turn = given[stage] / of.lanes + 1u;
        ++given[stage];
        for (uint32_t i = lane * lane_tiles; i < (lane + 1u) * lane_tiles; ++i) {
            go(of.coord[i], of.go_addr, turn, 0u);
        }
    };
    const auto summed = [&] {
        uint32_t least = job.passes;
        for (uint32_t i = 0; i < layout.sums_tiles; ++i) {
            const uint32_t pass = done[layout.tiles + i].pass;
            least = pass < least ? pass : least;
        }
        return least;
    };
    // A layer with no units tiles has no expert pass (layer 20): its stages are all of it.
    const bool routed_pass = layout.tiles != 0u;
    // The units tiles that have answered stream `number`.
    const auto units_answered = [&](uint32_t number) {
        uint32_t answered = 0;
        for (uint32_t t = 0; t < layout.tiles; ++t) {
            answered += done[t].pass >= number ? 1u : 0u;
        }
        return answered;
    };
    // Of streams: the last one the units tiles have gos for and where it and the one before it end (a stream's by
    // its parity), the passes every units tile has answered the stream of, and those the sums tiles have been given.
    uint32_t launched = 0, stream_end[2] = {}, summable = 0, sums_given = 0;
    // The passes that have left the layer: through its last site and Engram's after it, where rows go on its
    // tiles that send them, and its compress tile, the last stage of a layer with no site.
    const auto passes_left = [&] {
        constexpr uint32_t last[5] = {TT_NPF_STAGE_SITE_OUT, TT_NPF_STAGE_OUT, TT_NPF_STAGE_COMPRESS,
                                      TT_NPF_STAGE_ENGRAM, TT_NPF_STAGE_LOOKUP};
        uint32_t least = job.passes;
        for (uint32_t stage : last) {
            const uint32_t passes = stage_done(stage);
            least = passes < least ? passes : least;
        }
        return least;
    };
    // Gives each stage the next pass it can take. A pass comes in once the pass the layout's kept_places - 1 before it
    // has left, so no store's place is written before its last reader is done; its attention and its mixes, then
    // its site, then its routing (within the plan's window) and its second mixes; its last site once its sums are
    // in.
    const auto service = [&] {
        const uint32_t left = passes_left(), out = left + layout.kept_places - 1u;
        const uint32_t window = out < job.passes ? out : job.passes;
        // When the first pass left: the passes after it take the layer's own time, whatever brought the first.
        if (left != 0u && first_left == 0u) {
            first_left = wall_clock() - begin;
        }
        // Rows come in to a place their readers have left, the first site the last of them; of a layer with no
        // site (layer 20), its compress tile.
        // A table chip's records are two places for its lookup tiles.
        const uint32_t posted = job.posted_addr ? *(const volatile uint32_t *)job.posted_addr : job.passes;
        if (given[TT_NPF_STAGE_IN] < window && given[TT_NPF_STAGE_IN] < posted &&
            given[TT_NPF_STAGE_IN] < stage_done(TT_NPF_STAGE_SITE_IN) + layout.in_places &&
            given[TT_NPF_STAGE_IN] < stage_done(TT_NPF_STAGE_COMPRESS) + layout.in_places &&
            given[TT_NPF_STAGE_IN] < stage_done(TT_NPF_STAGE_LOOKUP) + layout.attention_places) {
            stage_go(TT_NPF_STAGE_IN);
        }
        // Rows by token once what landed names them, into a place the rows' readers have left: a layer's first
        // site, or the sender of a chip with none.
        const uint32_t came = stage_done(TT_NPF_STAGE_IN), landed = came < window ? came : window;
        const uint32_t embed_places = layout.stage[TT_NPF_STAGE_SITE_IN].tiles
                                          ? stage_done(TT_NPF_STAGE_SITE_IN) + layout.in_places
                                          : stage_done(TT_NPF_STAGE_OUT) + layout.attention_places;
        if (given[TT_NPF_STAGE_EMBED] < landed && given[TT_NPF_STAGE_EMBED] < embed_places) {
            stage_go(TT_NPF_STAGE_EMBED);
        }
        // The passes whose rows are in.
        const uint32_t embedded = stage_done(TT_NPF_STAGE_EMBED), rows_in = embedded < landed ? embedded : landed;
        // The attention's stages in turn, each within its reader's places. The core takes a pass once all its tiles
        // have answered the one before, whose last rows of a prompt leave the window its next rows start from, and
        // once a source layer's compress tile has written the pass's entries and its scan tiles the rows'
        // selections.
        constexpr uint32_t attention[5] = {TT_NPF_STAGE_Q, TT_NPF_STAGE_CORE, TT_NPF_STAGE_OA, TT_NPF_STAGE_OB,
                                           TT_NPF_STAGE_SITE_IN};
        for (uint32_t i = 0; i < 4u; ++i) {
            const uint32_t stage = attention[i], ready = i ? stage_done(attention[i - 1u]) : rows_in;
            const bool caches = stage != TT_NPF_STAGE_CORE || (given[stage] == stage_done(stage) &&
                                                               given[stage] < stage_done(TT_NPF_STAGE_COMPRESS) &&
                                                               given[stage] < stage_done(TT_NPF_STAGE_SCAN));
            // The q tiles' compressor blocks are their reader's places too.
            const bool blocks =
                stage != TT_NPF_STAGE_Q || given[stage] < stage_done(TT_NPF_STAGE_COMPRESS) + layout.attention_places;
            if (caches && blocks && given[stage] < ready &&
                given[stage] < stage_done(attention[i + 1u]) + layout.attention_places) {
                stage_go(stage);
            }
        }
        if (given[TT_NPF_STAGE_COMPRESS] < stage_done(TT_NPF_STAGE_Q)) {
            stage_go(TT_NPF_STAGE_COMPRESS);
        }
        if (given[TT_NPF_STAGE_SCAN] < stage_done(TT_NPF_STAGE_Q) &&
            given[TT_NPF_STAGE_SCAN] < stage_done(TT_NPF_STAGE_COMPRESS)) {
            stage_go(TT_NPF_STAGE_SCAN);
        }
        if (given[TT_NPF_STAGE_MIX_IN] < rows_in) {
            stage_go(TT_NPF_STAGE_MIX_IN);
        }
        if (given[TT_NPF_STAGE_SITE_IN] < rows_in && given[TT_NPF_STAGE_SITE_IN] < stage_done(TT_NPF_STAGE_MIX_IN) &&
            given[TT_NPF_STAGE_SITE_IN] < stage_done(TT_NPF_STAGE_OB) &&
            given[TT_NPF_STAGE_SITE_IN] < stage_done(TT_NPF_STAGE_SITE_OUT) + layout.site_places) {
            stage_go(TT_NPF_STAGE_SITE_IN);
        }
        const uint32_t in = stage_done(TT_NPF_STAGE_SITE_IN);
        // The router tiles' candidates are a place a parity, so with streams a pass is routed once the merge
        // tile has answered the pass two before it.
        const uint32_t routable = streams ? merged.pass + 2u : routing_window;
        if (routed_pass && routing_given < routable && routing_given < in) {
            routing_go(++routing_given);
        }
        if (given[TT_NPF_STAGE_MIX_OUT] < in) {
            stage_go(TT_NPF_STAGE_MIX_OUT);
        }
        // The last site's streams and x are two places each, which Engram's site and the tiles that send them on
        // read; Engram's site's are two each for those tiles, and its wkv tiles' records two for it.
        if (given[TT_NPF_STAGE_SITE_OUT] < stage_done(TT_NPF_STAGE_MIX_OUT) &&
            given[TT_NPF_STAGE_SITE_OUT] < summed() &&
            given[TT_NPF_STAGE_SITE_OUT] < stage_done(TT_NPF_STAGE_ENGRAM) + layout.attention_places &&
            given[TT_NPF_STAGE_SITE_OUT] < stage_done(TT_NPF_STAGE_OUT) + layout.attention_places) {
            stage_go(TT_NPF_STAGE_SITE_OUT);
        }
        if (given[TT_NPF_STAGE_WKV] < rows_in &&
            given[TT_NPF_STAGE_WKV] < stage_done(TT_NPF_STAGE_ENGRAM) + layout.attention_places) {
            stage_go(TT_NPF_STAGE_WKV);
        }
        if (given[TT_NPF_STAGE_ENGRAM] < stage_done(TT_NPF_STAGE_SITE_OUT) &&
            given[TT_NPF_STAGE_ENGRAM] < stage_done(TT_NPF_STAGE_WKV) &&
            given[TT_NPF_STAGE_ENGRAM] < stage_done(TT_NPF_STAGE_OUT) + layout.attention_places) {
            stage_go(TT_NPF_STAGE_ENGRAM);
        }
        if (given[TT_NPF_STAGE_LOOKUP] < landed &&
            given[TT_NPF_STAGE_LOOKUP] < stage_done(TT_NPF_STAGE_OUT) + layout.attention_places) {
            stage_go(TT_NPF_STAGE_LOOKUP);
        }
        if (given[TT_NPF_STAGE_OUT] < stage_done(TT_NPF_STAGE_SITE_OUT) &&
            given[TT_NPF_STAGE_OUT] < stage_done(TT_NPF_STAGE_ENGRAM) &&
            given[TT_NPF_STAGE_OUT] < stage_done(TT_NPF_STAGE_LOOKUP) && given[TT_NPF_STAGE_OUT] < embedded) {
            stage_go(TT_NPF_STAGE_OUT);
        }
        for (uint32_t back = 0; streams && back < 2u && back < launched; ++back) {
            const uint32_t ended = stream_end[(launched - back) % 2u];
            if (ended > summable && units_answered(launched - back) == layout.tiles) {
                summable = ended;
            }
        }
        if (sums_given < summable && summed() == sums_given) {
            ++sums_given;
            for (uint32_t i = 0; i < layout.sums_tiles; ++i) {
                go(layout.sums_coord[i], layout.sums_go_addr, sums_given, 0u);
            }
        }
    };
    // Waits for every units tile's answer to pass `pass`, each tile's `then(t)` as soon as it has answered; or
    // for the sums tile's.
    const auto units_done = [&](uint32_t pass, auto &&then) {
        uint32_t seen[(TT_NPF_PLAN_TILES + 31u) / 32u] = {};
        for (uint32_t left = layout.tiles; left;) {
            service();
            for (uint32_t t = 0; t < layout.tiles; ++t) {
                if (!(seen[t / 32u] >> t % 32u & 1u) && done[t].pass == pass) {
                    seen[t / 32u] |= 1u << t % 32u;
                    then(t);
                    --left;
                }
            }
        }
    };
    const auto sums_done = [&](uint32_t pass) {
        for (uint32_t i = 0; i < layout.sums_tiles; ++i) {
            while (done[layout.tiles + i].pass != pass) {
                service();
            }
        }
    };
    const auto sums_go = [&](uint32_t pass) {
        for (uint32_t i = 0; i < layout.sums_tiles; ++i) {
            go(layout.sums_coord[i], layout.sums_go_addr, pass, 0u);
        }
    };
    uint32_t from = wall_clock();
    const auto lap = [&](uint32_t part) {
        const uint32_t now = wall_clock();
        spent[part] += now - from;
        from = now;
    };
    // A stream is passes [pass, end): one pass, or with streams those whose routes are in when its plan starts.
    uint32_t stream = 0;
    for (uint32_t pass = 0, end = 0; ok && routed_pass && pass < job.passes; pass = end, ++stream) {
        const volatile TtNpfStores &stores = both[pass % TT_NPF_STORE_PLACES];
        // The stream's routes, and the routing of the passes after under this one's plan and the units before it.
        // A stream waits for a quarter of the units tiles to end the one before, so it takes the passes routed
        // under that one.
        from = wall_clock();
        // The passes the stream waits for: one, or those the job's stage has answered, a stream's at most.
        const auto awaited = [&] {
            const uint32_t most = pass + (streams ? job.stream_passes : 1u);
            const uint32_t near = streams && job.stream_behind ? stage_done(job.stream_behind - 1u) : 0u;
            const uint32_t wanted = near > pass + 1u ? near : pass + 1u;
            return wanted < most ? wanted : most;
        };
        while (merged.pass < awaited() || (streams && units_answered(stream) * 4u < layout.tiles)) {
            service();
        }
        lap(6u);
        const uint32_t in = merged.pass, most = pass + (streams ? job.stream_passes : 1u);
        end = in < most ? in : most;
        const uint32_t stream_rows = (end - pass) * rows;
        routing_window = pass + 2u < job.passes ? pass + 2u : job.passes;
        service();
        const uint32_t lists_addr = layout.lists_addr + stream % 2u * layout.lists_span;
        const uint32_t list_addr = layout.list_addr + stream % 2u * layout.list_units * uint32_t(sizeof(TtNpfUnit));
        // Every row's routes of the stream's passes to `each(row, line)`, a row by the ring's.
        const auto scan = [&](auto &&each) {
            for (uint32_t p = pass; p < end; ++p) {
                const uint32_t base = ring_row(p);
                npf_plan_scan(
                    both[p % TT_NPF_STORE_PLACES], both[p % TT_NPF_STORE_PLACES].routes_addr, local,
                    TtNpfCounted{0u, rows}, chunks,
                    [&](uint32_t row, const volatile TtNpfRoutes &line) { npf_routes_pairs(base + row, line, each); });
            }
        };
        from = wall_clock();
        const NpfPlanGaveUp gave = npf_plan_stream(
            work, layout, experts, stores, lines, TtNpfCounted{0u, stream_rows}, rows, lists_addr, list_addr, scan,
            [&](uint32_t i) { return ring_row(pass + i / rows) + i % rows; }, lap);
        if (gave.why) {
            give_up(gave.why, pass, gave.what);
            break;
        }
        packed[0] = plan.rounds > packed[0] ? plan.rounds : packed[0];
        packed[1] += plan.rounds;
        packed[2] = plan.chains > packed[2] ? plan.chains : packed[2];
        // Without streams the units' records are a place a parity: this pass's go where those of the pass two
        // before are, once its sums have read them.
        if (pass && !streams) {
            sums_done(pass - 1u);
            lap(5u);
        }
        // A tile's go for this stream once it has answered the one before, whose sums start when all have.
        launched = stream + 1u;
        stream_end[launched % 2u] = end;
        units_done(stream, [&](uint32_t t) { go(layout.coord[t], layout.go_addr, stream + 1u, plan.tile_units[t]); });
        lap(4u);
        if (pass && !streams) {
            sums_go(pass);
        }
    }
    // The units tiles' gos past the last stream are empty: a tile's job is as many as the passes.
    for (; ok && routed_pass && stream < job.passes; ++stream) {
        launched = stream + 1u;
        stream_end[launched % 2u] = job.passes;
        units_done(stream, [&](uint32_t t) { go(layout.coord[t], layout.go_addr, stream + 1u, 0u); });
    }
    if (ok && routed_pass) {
        units_done(job.passes, [](uint32_t) {});
        lap(4u);
    }
    if (ok && routed_pass && streams) {
        while (summed() != job.passes) {
            service();
        }
        lap(5u);
    }
    if (ok && routed_pass && !streams) {
        sums_done(job.passes - 1u);
        sums_go(job.passes);
        sums_done(job.passes);
        lap(5u);
    }
    // The last passes' way out.
    while (ok && passes_left() != job.passes) {
        service();
    }
    lap(7u);
    noc_wait_accepted(NOC0_BASE, NOC_WRITE_BUF);
    (void)npf_wait_id(NOC0_BASE, npf_relay_id);
    volatile uint32_t *cycles = (volatile uint32_t *)job.cycles_addr;
    for (uint32_t i = 0; i < 3u; ++i) {
        cycles[TT_NPF_PLAN_GAVE_UP_WORD + i] = gave_up[i];
        cycles[TT_NPF_PLAN_PACKED_WORD + i] = packed[i];
    }
    if (!ok) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    cycles[0] = wall_clock() - begin;
    for (uint32_t i = 0; i < 8u; ++i) {
        cycles[1u + i] = spent[i];
    }
    cycles[9] = first_left;
}

// A scan chip's plan tile (TT_EP32_KIND_NPF_SCAN_PLAN).
static void npf_scan_plan(const volatile TtNpfPlanJob &job) {
    const TtNpfLayout &layout = *(const TtNpfLayout *)job.layout_addr;
    for (uint32_t word = TT_NPF_PLAN_GAVE_UP_WORD; word < 16u; ++word) {
        ((volatile uint32_t *)job.cycles_addr)[word] = 0u;
    }
    const volatile TtNpfGo *done = (const volatile TtNpfGo *)job.done_addr;
    const TtNpfStage &lander = layout.stage[TT_NPF_STAGE_IN], &sender = layout.stage[TT_NPF_STAGE_OUT];
    if (job.passes == 0u || (job.layout_addr | job.done_addr | job.work_addr) % 64u ||
        job.work_bytes < npf_plan_stage_lines * 64u || layout.tiles == 0u || layout.tiles > TT_NPF_PLAN_TILES ||
        lander.tiles != 1u || sender.tiles != 1u) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    noc_clear_outstanding(NOC0_BASE, npf_relay_id);
    NpfPlanLines lines{job.work_addr};
    const auto answered = [&](uint32_t stage) {
        return poll_word(uint32_t(&done[npf_plan_stage_answer(stage, 0u)].pass));
    };
    const auto scanned = [&] {
        uint32_t least = job.passes;
        for (uint32_t t = 0; t < layout.tiles; ++t) {
            const uint32_t pass = poll_word(uint32_t(&done[t].pass));
            least = pass < least ? pass : least;
        }
        return least;
    };
    uint32_t landing = 0, scanning = 0, sending = 0, first_left = 0;
    const uint32_t begin = wall_clock();
    for (uint32_t sent = 0; sent < job.passes; sent = answered(TT_NPF_STAGE_OUT)) {
        const uint32_t scans = scanned();
        if (sent != 0u && first_left == 0u) {
            first_left = wall_clock() - begin;
        }
        // A pass's operands are one of two places, its selections a place a kept pass, which the sender reads.
        if (landing < job.passes && landing < scans + layout.attention_places) {
            lines.go(lander.coord[0], lander.go_addr, ++landing, 0u);
        }
        if (scanning < answered(TT_NPF_STAGE_IN) && scanning < sent + TT_NPF_KEPT_PLACES) {
            ++scanning;
            for (uint32_t t = 0; t < layout.tiles; ++t) {
                lines.go(layout.coord[t], layout.go_addr, scanning, 0u);
            }
        }
        if (sending < scans) {
            lines.go(sender.coord[0], sender.go_addr, ++sending, 0u);
        }
    }
    noc_wait_accepted(NOC0_BASE, NOC_WRITE_BUF);
    (void)npf_wait_id(NOC0_BASE, npf_relay_id);
    volatile uint32_t *cycles = (volatile uint32_t *)job.cycles_addr;
    for (uint32_t i = 1; i < 9u; ++i) {
        cycles[i] = 0u;
    }
    cycles[0] = wall_clock() - begin;
    cycles[9] = first_left;
}

// TRISC2's call from a router tile's BRISC: the logits of the batch at `x` against the gate's tiles at `weights`,
// piece p's partials to out[p].
struct NpfRouterCall {
    uint32_t weights;
    uint32_t x;
    uint32_t out[TT_DSV41_ROUTER_MAX_PIECES];
};

// TRISC2 of a router tile: the tree's logits (router_logits) for each call BRISC mails it, a piece's rows of Dst
// packed apart, and a word back.
extern "C" void npf_router_main() {
    constexpr uint32_t piece_rows = 8u * TT_DSV41_ROUTER_FACES;
    trisc_thread_init();
    math_thread_init();
    hc_dots_addrmods();
    // A call of 0 is the job's end: answered too, and no call is waited for after it.
    for (uint32_t word = mailbox_pop(MAILBOX_BRISC); word != 0u; word = mailbox_pop(MAILBOX_BRISC)) {
        const volatile NpfRouterCall &call = *(const volatile NpfRouterCall *)word;
        router_setup(call.weights, call.x);
        router_logits<TT_DSV41_ROUTER_MAX_PIECES>();
        for (uint32_t p = 0; p < TT_DSV41_ROUTER_MAX_PIECES; ++p) {
            pack_dst_rows(p * piece_rows, piece_rows, call.out[p], 64u);
        }
        mailbox_push(MAILBOX_BRISC, 1u);
    }
    mailbox_push(MAILBOX_BRISC, 1u);
    for (;;) {
    }
}

TT_TRISC_ENTRY(npf_router_start, npf_router_main);

static void npf_router(const volatile TtNpfRouterJob &job) {
    constexpr uint32_t batch = TT_NPF_ROUTER_BATCH, slices = TT_DSV41_BLOCK_CHIPS, pieces = TT_DSV41_ROUTER_MAX_PIECES;
    constexpr uint32_t channels = TT_BH_DRAM_CHANNELS, plane = npf_router_plane_bytes;
    const uint32_t first = job.first, end = first + job.rows, local = noc_local_coord(NOC0_BASE);
    const uint32_t l1 =
        job.stores_addr | job.weights_addr | job.bias_addr | job.bias_vl_addr | job.work_addr | job.go_addr;
    const bool planned = job.go_addr != 0u;
    if (job.rows == 0u || first % batch || job.group >= slices || l1 % 64u || job.bias_vl_addr == 0u ||
        (planned && job.passes == 0u)) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    const volatile TtNpfGo &go = *(const volatile TtNpfGo *)job.go_addr;
    // Two batches as read: a batch comes from DRAM under the logits of the batch before.
    constexpr uint32_t sections_bytes = slices * TT_DSV41_ROUTER_X_BYTES;
    const uint32_t batches_x = job.work_addr, inputs = batches_x + 2u * TT_NPF_BATCH_X_BYTES;
    const uint32_t candidates = inputs + pieces * npf_router_input_bytes;
    volatile NpfRouterCall &call = *(volatile NpfRouterCall *)(candidates + TT_NPF_CANDIDATES_BYTES);
    volatile uint32_t *progress = (volatile uint32_t *)(candidates + TT_NPF_CANDIDATES_BYTES + 64u);
    const uint32_t mixed = candidates + TT_NPF_CANDIDATES_BYTES + 128u;
    // The biases' plane of a piece's 8 rows, `image` a bit a row: the text rows', the image rows', or each row's own
    // lines of the two.
    const auto bias_of = [&](uint32_t image) {
        if (image == 0u || image == 0xFFu) {
            return image ? job.bias_vl_addr : job.bias_addr;
        }
        for (uint32_t line = 0; line < plane / 64u; ++line) {
            const uint32_t from = image >> line % 8u & 1u ? job.bias_vl_addr : job.bias_addr;
            copy_words((void *)(mixed + line * 64u), (const volatile void *)(from + line * 64u), 64u);
        }
        settle(mixed + plane - 4u);
        return mixed;
    };
    static_assert(sizeof(NpfRouterCall) <= 64u);
    const auto batch_x = [&](uint32_t b) { return batches_x + b % 2u * TT_NPF_BATCH_X_BYTES; };
    noc_clear_outstanding(NOC0_BASE, npf_read_id);
    noc_clear_outstanding(NOC0_BASE, npf_write_id);
    const uint32_t begin = wall_clock(), last = (end - 1u) / batch;
    uint32_t spent[5] = {}, batches = 0;
    bool owed = false;
    // A batch to the merge tile once its candidates are in DRAM.
    const auto post = [&] {
        if (!owed || !noc_idle(NOC0_BASE, npf_write_id)) {
            return;
        }
        *progress = ++batches;
        noc_write(NOC0_BASE, local, job.progress_coord, job.progress_addr, uint32_t(progress), 64u, npf_write_id, true);
        noc_wait_accepted(NOC0_BASE, NOC_WRITE_BUF);
        owed = false;
    };
    trisc_launch(2u, npf_router_start);
    trisc_start(1u, dsv41_math_start);
    for (uint32_t pass = 0; pass < (planned ? job.passes : 1u); ++pass) {
        const uint32_t asked = wall_clock();
        while (planned && go.pass != pass + 1u) {
        }
        spent[4] += wall_clock() - asked;
        const volatile TtNpfStores &stores = npf_stores(job.stores_addr, planned, pass);
        // Batch b whole from DRAM, the groups' tiles through the channel's endpoints in turn.
        const auto fetch = [&](uint32_t b) {
            const uint32_t coord = stores.read[b % channels][(b / channels + job.group) % TT_BH_DRAM_ENDPOINTS];
            const uint32_t at = stores.sections_addr + b / channels * TT_NPF_BATCH_X_BYTES;
            NpfRun run{0u, TT_NPF_BATCH_X_BYTES};
            while (run.pending()) {
                const uint32_t done = run.done;
                noc_read(NOC0_BASE, local, coord, at + done, batch_x(b) + done, run.next(), npf_read_id);
            }
        };
        uint32_t lap = wall_clock();
        const auto took = [&](uint32_t part) {
            const uint32_t now = wall_clock();
            spent[part] += now - lap;
            lap = now;
        };
        fetch(first / batch);
        for (uint32_t b = first / batch; b <= last; ++b) {
            npf_wait_reads(npf_read_id);
            took(0u);
            for (uint32_t s = 0; s < slices; ++s) {
                call.weights = job.weights_addr + s * TT_DSV41_ROUTER_WEIGHTS_BYTES;
                call.x = batch_x(b) + s * TT_DSV41_ROUTER_X_BYTES;
                for (uint32_t p = 0; p < pieces; ++p) {
                    call.out[p] = inputs + p * npf_router_input_bytes + s * plane;
                }
                mailbox_push(MAILBOX_TRISC(2u), (uint32_t)&call);
                if (s == 0u && b < last) {
                    fetch(b + 1u);
                }
                post();
                while (!mailbox_ready(MAILBOX_TRISC(2u))) {
                }
                (void)mailbox_pop(MAILBOX_TRISC(2u));
            }
            took(2u);
            // Each row's scale where the reducer takes it: column 0 of its row of the plane past the partials'.
            const volatile uint32_t *scale = (const volatile uint32_t *)(batch_x(b) + sections_bytes);
            for (uint32_t r = 0; r < batch; ++r) {
                volatile uint32_t *scales =
                    (volatile uint32_t *)(inputs + r / 8u * npf_router_input_bytes + slices * plane);
                scales[16u * (r % 8u)] = scale[r];
            }
            settle(inputs + (pieces - 1u) * npf_router_input_bytes + slices * plane);
            took(1u);
            // The unpackers back from the router's to the reducer's.
            cfg(58u, 0u);
            cfg(120u, uint32_t(DataFormat::BF16));
            hc_dots_end();
            setup_f32_sfpu<DataFormat::FP32>();
            (void)npf_wait_id(NOC0_BASE, npf_write_id);
            post();
            for (uint32_t p = 0; p < pieces; ++p) {
                router_reduce_start(inputs + p * npf_router_input_bytes,
                                    bias_of(npf_piece_marks(scale + TT_NPF_BATCH_MARKS_AT / 4u, p)));
                router_reduce_end(candidates + p * TT_DSV41_ROUTER_CANDIDATE_BYTES);
            }
            pack_source_y_stride(0u);
            took(3u);
            (void)npf_wait_id(NOC0_BASE, npf_write_id);
            npf_dram_write(local, stores.write[b % channels],
                           stores.candidates_addr + b / channels * TT_NOC_MAX_BULK_BYTES +
                               job.group * TT_NPF_CANDIDATES_BYTES,
                           candidates, TT_NPF_CANDIDATES_BYTES, npf_write_id);
            noc_wait_accepted(NOC0_BASE, NOC_WRITE_BUF);
            owed = planned;
        }
        (void)npf_wait_id(NOC0_BASE, npf_write_id);
        post();
    }
    (void)npf_wait_id(NOC0_BASE, npf_write_id);
    trisc_stop(1u);
    // TRISC2 out of its wait for a call before it is halted: halted in its mailbox's read, it takes the next word
    // mailed to TRISC2, which is another job's (a program tile's core job after a router job, whose merge then
    // never starts).
    mailbox_push(MAILBOX_TRISC(2u), 0u);
    while (!mailbox_ready(MAILBOX_TRISC(2u))) {
    }
    (void)mailbox_pop(MAILBOX_TRISC(2u));
    trisc_halt(2u);
    volatile uint32_t *cycles = (volatile uint32_t *)job.cycles_addr;
    cycles[0] = wall_clock() - begin;
    for (uint32_t i = 0; i < 5u; ++i) {
        cycles[1u + i] = spent[i];
    }
}

static void npf_merge(const volatile TtNpfMergeJob &job) {
    constexpr uint32_t batch = TT_NPF_ROUTER_BATCH, chunk = TT_NPF_ROUTES_CHUNK, groups = TT_DSV41_BLOCK_CHIPS;
    constexpr uint32_t slots = TT_DSV41_ROUTER_CANDIDATE_SLOTS, bulk = TT_NOC_MAX_BULK_BYTES, top = TT_DSV41_TOP_K;
    constexpr uint32_t channels = TT_BH_DRAM_CHANNELS, endpoints = TT_BH_DRAM_ENDPOINTS;
    const uint32_t first = job.first, end = first + job.rows, local = noc_local_coord(NOC0_BASE);
    const bool planned = job.go_addr != 0u;
    const uint32_t l1 = job.stores_addr | job.work_addr | job.go_addr | job.progress_addr;
    // A single eight-row job may start within one router batch.
    // Planned multi-pass jobs still begin at zero.
    const bool slice = !planned && job.rows == 8u && first % 8u == 0u;
    if (job.rows == 0u || end < first || (!slice && first % batch) || l1 % 64u ||
        (planned && (job.passes == 0u || first != 0u))) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    const volatile TtNpfGo &go = *(const volatile TtNpfGo *)job.go_addr;
    const volatile TtNpfGo *progress = (const volatile TtNpfGo *)job.progress_addr;
    const auto candidates = [&](uint32_t b) { return job.work_addr + b % 2u * bulk; };
    const auto routes = [&](uint32_t c) { return job.work_addr + (2u + c % 2u) * bulk; };
    for (uint32_t id = npf_read_id; id <= npf_write_id + 1u; ++id) {
        noc_clear_outstanding(NOC0_BASE, id);
    }
    const uint32_t begin = wall_clock(), last = (end - 1u) / batch;
    uint32_t waited = 0, merged = 0, waited_go = 0;
    for (uint32_t pass = 0; pass < (planned ? job.passes : 1u); ++pass) {
        const uint32_t asked = wall_clock();
        while (planned && go.pass != pass + 1u) {
        }
        waited_go += wall_clock() - asked;
        const volatile TtNpfStores &stores = npf_stores(job.stores_addr, planned, pass);
        const uint32_t routes_base = stores.routes_addr;
        // Whether batch b's candidates of every group are in DRAM: the router tiles' counts say.
        const auto ready = [&](uint32_t b) {
            bool all = true;
            for (uint32_t g = 0; planned && g < groups; ++g) {
                all = all && progress[g].pass > pass * (last + 1u) + b;
            }
            return all;
        };
        uint32_t reads = first / batch;
        const auto read = [&] {
            const uint32_t b = reads++;
            noc_read(NOC0_BASE, local, stores.read[b % channels][b / channels % endpoints],
                     stores.candidates_addr + b / channels * bulk, candidates(b), bulk, npf_read_id + b % 2u);
        };
        for (uint32_t b = first / batch; b <= last; ++b) {
            const uint32_t held = wall_clock();
            while (reads == b && !ready(b)) {
            }
            if (reads == b) {
                read();
            }
            // The next batch's read under this one's merges, if its candidates are there.
            if (reads == b + 1u && b < last && ready(b + 1u)) {
                read();
            }
            noc_wait_accepted(NOC0_BASE, NOC_READ_BUF);
            (void)npf_wait_id(NOC0_BASE, npf_read_id + b % 2u);
            const uint32_t from = wall_clock();
            waited += from - held;
            const volatile TtDsv41Candidate *all = (const volatile TtDsv41Candidate *)candidates(b);
            const uint32_t begin_row = b * batch < first ? first : b * batch;
            for (uint32_t row = begin_row; row < end && row < (b + 1u) * batch; ++row) {
                const uint32_t c = row / chunk;
                if (row % chunk == 0u || row == first) {
                    // The chunk's place is free once the chunk two before has left it.
                    (void)npf_wait_id(NOC0_BASE, npf_write_id + c % 2u);
                }
                // The row's best six so far in order: each group's candidates, best first, each to its place among
                // them (of equal orders the earlier stays ahead) until one of a group ranks below all six.
                TtDsv41Ranked best[top];
                uint32_t kept = 0;
                for (uint32_t g = 0; g < groups; ++g) {
                    const volatile TtDsv41Candidate *of_group = all + (g * batch + row % batch) * slots;
                    for (uint32_t i = 0; i < top; ++i) {
                        const TtDsv41Ranked in = dsv41_ranked(of_group[i], g, TT_DSV41_ROUTER_EXPERTS);
                        uint32_t at = kept;
                        while (at && in.order > best[at - 1u].order) {
                            --at;
                        }
                        if (at == top) {
                            break;
                        }
                        kept += kept < top;
                        for (uint32_t k = kept - 1u; k > at; --k) {
                            best[k] = best[k - 1u];
                        }
                        best[at] = in;
                    }
                }
                float sum = best[0].score;
                for (uint32_t k = 1; k < top; ++k) {
                    sum += best[k].score;
                }
                const float scale = rv32f_recip_approx(sum) * TT_DSV41_ROUTE_SCALE;
                volatile uint32_t *line =
                    (volatile uint32_t *)(routes(c) + row % chunk * uint32_t(sizeof(TtNpfRoutes)));
                for (uint32_t k = 0; k < top; ++k) {
                    line[k] = best[k].expert;
                    line[top + k] = std::bit_cast<uint32_t>(best[k].score * scale);
                }
                for (uint32_t i = 2u * top; i < 16u; ++i) {
                    line[i] = 0u;
                }
                if (row % chunk == chunk - 1u || row + 1u == end) {
                    // The tile's rows of the chunk.
                    const uint32_t line_bytes = uint32_t(sizeof(TtNpfRoutes));
                    const uint32_t from_line = first > c * chunk ? first % chunk : 0u, at = from_line * line_bytes;
                    npf_dram_write(local, stores.write[c % channels], routes_base + c / channels * bulk + at,
                                   routes(c) + at, (row % chunk + 1u - from_line) * line_bytes, npf_write_id + c % 2u);
                }
            }
            merged += wall_clock() - from;
        }
        waited += npf_wait_id(NOC0_BASE, npf_write_id) + npf_wait_id(NOC0_BASE, npf_write_id + 1u);
        if (planned) {
            const uint32_t answer = job.go_addr + uint32_t(sizeof(TtNpfGo));
            *(volatile uint32_t *)answer = pass + 1u;
            noc_write(NOC0_BASE, local, job.done_coord, job.done_addr, answer, uint32_t(sizeof(TtNpfGo)), npf_write_id,
                      true);
            waited += npf_wait_id(NOC0_BASE, npf_write_id);
        }
    }
    volatile uint32_t *cycles = (volatile uint32_t *)job.cycles_addr;
    cycles[0] = wall_clock() - begin;
    cycles[1] = waited;
    cycles[2] = merged;
    cycles[3] = waited_go;
}

// DRAM writes a tile has yet to issue: queued once their bytes are ready and issued one at a time as the write
// initiator frees, so that the tile's work goes on while the NoC is busy.
struct NpfWrite {
    uint32_t coord, addr, from, bytes, id;
};
struct NpfWrites {
    NpfWrite *queued;
    uint32_t local, next, end;
    // A request a step of TT_NOC_MAX_BULK_BYTES; the caller keeps the requests within the room it gave `queued`.
    void add(uint32_t coord, uint32_t addr, uint32_t from, uint32_t bytes, uint32_t id) {
        NpfRun run{0u, bytes};
        while (run.pending()) {
            const uint32_t done = run.done;
            queued[end++] = {coord, addr + done, from + done, run.next(), id};
        }
    }
    void issue() {
        const NpfWrite &write = queued[next++];
        npf_dram_write(local, write.coord, write.addr, write.from, write.bytes, write.id);
    }
    void pump() {
        if (next < end && noc_accepted(NOC0_BASE, NOC_WRITE_BUF)) {
            issue();
        }
    }
    void drain() {
        while (next < end) {
            issue();
        }
        next = 0u;
        end = 0u;
    }
};

// The y of a site pass's `n` chunks from `first` (BF16 at `y`, a chunk TT_DSV41_MHC_COLS values) through SrcA into
// their rows' Dst rows, as site_unpack_streams takes the streams.
static void npf_site_unpack_y(uint32_t y, uint32_t first, uint32_t n) {
    constexpr uint32_t chunk_rows = TT_DSV41_MHC_COLS / 16u;
    unpack0_config(DataFormat::BF16, 16u, chunk_rows, 0u, false, false);
    unpack0_destination(16u);
    unpack_bf16_to_srca_bounds<chunk_rows * 16u>();
    TTI_SETADC(1u, 1u, 1u, 0u);
    set_base_cfg(L1Base::Unpack0, y);
    unpack_bf16_to_srca_block(first);
    for (uint32_t i = 0; i < n; ++i) {
        if (i + 1u < n) {
            unpack_bf16_to_srca_block(first + i + 1u);
        }
        tensix_instruction(TT_OP_MOVA2D(0u, 0u, 0u, 2u, i * mhc_row_rows + mhc_y_row));
        TTI_CLEARDVALID(1u, 0u);
    }
    wait_tensix(WAIT_UNPACK0);
    unpack0_config(DataFormat::FP32, 64u, 1u, 0u, false, true);
    unpack0_destination(64u);
}

// The site on one row: its streams at `streams` and y at `y` with the mix at `mix` and the norm's weights at
// `norm`, mhc_group chunks a Dst pass as the tree's summers run it (summer_site); the new streams to `out`, x
// times the weights to `xw` (FP32) and each chunk's totals of x's squares to `squares` (a line a chunk), then of
// the new streams' squares to the lines after them. `writes` issues what it holds between the row's steps.
static void npf_site_row(uint32_t streams, uint32_t y, uint32_t mix, uint32_t norm, uint32_t out, uint32_t xw,
                         uint32_t squares, NpfWrites &writes) {
    constexpr uint32_t chunks = TT_DSV41_DIM / TT_DSV41_MHC_COLS, chunk_blocks = TT_DSV41_MHC_COLS / 64u;
    constexpr uint32_t stream_rows = TT_DSV41_MHC_STREAMS * TT_DSV41_MHC_COLS / 16u;
    constexpr uint32_t weight_row = stream_rows + TT_DSV41_MHC_COLS / 16u, x_row = mhc_out_row + stream_rows;
    constexpr uint32_t chunk_bytes = stream_rows * 16u * 2u;
    static_assert(mhc_y_row == stream_rows && weight_row == mhc_in_blocks * 4u && chunks % mhc_group == 0u &&
                  offsetof(TtDsv41MhcOut, xw) == stream_rows * 64u);
    setup_f32_sfpu<DataFormat::FP32>();
    for (uint32_t first = 0; first < chunks; first += mhc_group) {
        site_unpack_streams(streams, first, mhc_group);
        writes.pump();
        npf_site_unpack_y(y, first, mhc_group);
        writes.pump();
        set_base_cfg(L1Base::Unpack0, norm);
        for (uint32_t i = 0; i < mhc_group; ++i) {
            unpack_f32_to_dst_blocks((first + i) * chunk_blocks, chunk_blocks, i * mhc_row_rows + weight_row);
        }
        wait_tensix(WAIT_UNPACK0 | WAIT_FPU);
        math_pack_config(DataFormat::BF16, DataFormat::BF16, DataFormat::BF16, true);
        pack_config(true, false, false);
        pack_source_y_stride(32u);
        PHYS_WR32(PC_BUF(1u), DSV41_MATH_SITE);
        PHYS_WR32(PC_BUF(1u), mhc_group);
        for (uint32_t i = 0; i < mhc_group; ++i) {
            PHYS_WR32(PC_BUF(1u), mix);
        }
        writes.pump();
        pcbuf_wait_idle(1u);
        writes.pump();
        TTI_STALLWAIT(STALL_PACK, WAIT_SFPU);
        for (uint32_t i = 0; i < mhc_group; ++i) {
            set_pack_output_base_pipelined(out + (first + i) * chunk_bytes);
            pack_dst_quads(i * mhc_row_rows + mhc_out_row, stream_rows);
        }
        wait_tensix(WAIT_PACK);
        writes.pump();
        pack_f32_rows_config();
        for (uint32_t i = 0; i < mhc_group; ++i) {
            set_pack_output_base_pipelined(xw + (first + i) * TT_DSV41_MHC_COLS * 4u);
            pack_dst_quads(i * mhc_row_rows + x_row, chunk_blocks * 4u);
        }
        for (uint32_t i = 0; i < mhc_group; ++i) {
            set_pack_output_base_pipelined(squares + (first + i) * 64u);
            pack_dst_row(i * mhc_row_rows + mhc_out_row + offsetof(TtDsv41MhcOut, xsq) / 64u);
            set_pack_output_base_pipelined(squares + (chunks + first + i) * 64u);
            pack_dst_row(i * mhc_row_rows + mhc_out_row + offsetof(TtDsv41MhcOut, hsq) / 64u);
        }
        wait_tensix(WAIT_PACK);
        writes.pump();
    }
    pack_source_y_stride(0u);
}

// A row's sum of squares from its chunks' totals at `squares` (a line a chunk): a place's chunks added in order,
// then the places, as every maker of a row's scale adds them (dsv41_places_scale).
static float npf_site_squares(uint32_t squares) {
    float sum = 0.0f;
    for (uint32_t q = 0; q < TT_DSV41_BLOCK_CHIPS; ++q) {
        const volatile float *chunk = (const volatile float *)(squares + q * TT_DSV41_SITE_CHUNKS * 64u);
        float place = chunk[0];
        for (uint32_t c = 1; c < TT_DSV41_SITE_CHUNKS; ++c) {
            place += chunk[c * 16u];
        }
        sum = q ? sum + place : place;
    }
    return sum;
}

// Engram's add as a site's mix (dsv41_engram.h; the tree's dsv41_sum_engram on its summers): the row's gates from
// its streams at `streams`, its keys at `keys` (both a chunk's streams' BF16 values) and the gate weights at
// `weights` (F32, laid alike), a place's sums on TRISC1 (DSV41_MATH_ENGRAM_SUMS) and the places' added in order.
// The row's mix at `mix` goes to `out` with the gates its post and comb the identity, its pre kept; `shut` (an
// image row) leaves the gates zero, so nothing is added. `scratch` is TT_DSV41_ENGRAM_SCRATCH_BYTES.
static void npf_engram_mix(uint32_t streams, uint32_t keys, uint32_t weights, uint32_t scratch, uint32_t mix,
                           uint32_t out, bool shut) {
    constexpr uint32_t chunk_values = TT_DSV41_MHC_K, sums = TT_DSV41_ENGRAM_SUMS;
    float sum[TT_DSV41_ENGRAM_SUM_WORDS];
    // The first chunk's moves to Dst come before any setup of the row's own: the tile's first row would take the
    // formats of whatever ran on it last.
    setup_f32_sfpu<DataFormat::FP32>();
    for (uint32_t p = 0; p < TT_DSV41_BLOCK_CHIPS; ++p) {
        for (uint32_t c = 0; c < TT_DSV41_SITE_CHUNKS; ++c) {
            const uint32_t k = p * TT_DSV41_SITE_CHUNKS + c;
            wait_tensix(WAIT_SFPU);
            engram_unpack_chunk(streams + k * chunk_values * 2u, 0u);
            engram_unpack_chunk(keys + k * chunk_values * 2u, engram_key_row);
            set_base_cfg(L1Base::Unpack0, weights + k * chunk_values * 4u);
            unpack_f32_to_dst_blocks(0u, mhc_k_blocks, engram_w_row);
            wait_tensix(WAIT_UNPACK0);
            PHYS_WR32(PC_BUF(1u), DSV41_MATH_ENGRAM_SUMS);
            PHYS_WR32(PC_BUF(1u), (c == 0u ? engram_first : 0u) | (c + 1u == TT_DSV41_SITE_CHUNKS ? engram_last : 0u));
            pcbuf_wait_idle(1u);
        }
        pack_totals(engram_sums_row, TT_DSV41_ENGRAM_SUM_WORDS, scratch);
        for (uint32_t q = 0; q < TT_DSV41_ENGRAM_SUM_WORDS; ++q) {
            sum[q] = p ? sum[q] + packed_total(scratch, q) : packed_total(scratch, q);
        }
    }
    pack_source_y_stride(0u);
    const volatile TtDsv41MhcMix &from = *(const volatile TtDsv41MhcMix *)mix;
    volatile TtDsv41MhcMix &to = *(volatile TtDsv41MhcMix *)out;
    for (uint32_t j = 0; j < TT_DSV41_MHC_STREAMS; ++j) {
        // dsv41_inverse_rms of each sum of squares.
        float scale[2];
        for (uint32_t s = 0; s < 2u; ++s) {
            scale[s] = Dsv41EngramOps::rsqrt(
                __builtin_fmaf(sum[j * sums + 1u + s], 1.0f / float(TT_DSV41_DIM), TT_DSV41_NORM_EPS));
        }
        to.pre[j] = from.pre[j];
        const uint32_t gate =
            dsv41_engram_f32_bits(dsv41_engram_gate<Dsv41EngramOps>(sum[j * sums], scale[0], scale[1]));
        to.post[j] = shut ? 0u : gate;
        for (uint32_t i = 0; i < TT_DSV41_MHC_STREAMS; ++i) {
            to.comb[i][j] = i == j ? std::bit_cast<uint32_t>(1.0f) : 0u;
        }
    }
    settle(out + uint32_t(sizeof(TtDsv41MhcMix)) - 4u);
}

// Where a pass's rows' streams come in: the stores' place, or where they name none the one the pass's segments'
// first line names (TT_NPF_SEGMENTS_ROWS_IN_WORD), the line read into the tile at `to` under NoC 0's `id`.
static uint32_t npf_streams_in(const volatile TtNpfStores &stores, uint32_t to, uint32_t id) {
    if (stores.streams_addr) {
        return stores.streams_addr;
    }
    noc_read(NOC0_BASE, noc_local_coord(NOC0_BASE), stores.read[0][1], stores.segments_addr, to, 64u, id);
    npf_wait_reads(id);
    FENCE(); // The line landed behind the data cache.
    return ((const volatile uint32_t *)to)[TT_NPF_SEGMENTS_ROWS_IN_WORD + 1u];
}

static void npf_site(const volatile TtNpfSiteJob &job) {
    constexpr uint32_t batch = TT_NPF_ROUTER_BATCH, slices = TT_DSV41_BLOCK_CHIPS, slice = TT_DSV41_SLICE;
    constexpr uint32_t slice_exps = TT_DSV41_SLICE_EXPONENTS, exps = TT_DSV41_GATE_UP_K_TILES;
    constexpr uint32_t channels = TT_BH_DRAM_CHANNELS, endpoints = TT_BH_DRAM_ENDPOINTS, bulk = TT_NOC_MAX_BULK_BYTES;
    constexpr uint32_t in_bytes = TT_NPF_STREAMS_BYTES + TT_NPF_ENGRAM_KV_BYTES, chunk = TT_NPF_MIXES_CHUNK;
    constexpr uint32_t exps_bytes = slices * TT_DSV41_ROUTER_X_EXPONENTS;
    constexpr uint32_t squares_bytes = TT_DSV41_DIM / TT_DSV41_MHC_COLS * 64u;
    // A row's writes and its batch's wait in the queue together.
    constexpr uint32_t queue_room = 32u;
    constexpr uint32_t grain = TT_NPF_SITE_GRAIN;
    static_assert((TT_NPF_STREAMS_BYTES + bulk - 1u) / bulk + 2u * slices + 3u <= queue_room &&
                  TT_NPF_ROW_BYTES <= bulk && TT_DSV41_ROUTER_X_EXPONENTS <= bulk && slice_exps % 4u == 0u);
    const uint32_t first = job.first, end = first + job.rows, local = noc_local_coord(NOC0_BASE);
    uint32_t at = job.work_addr;
    const auto take = [&](uint32_t bytes) {
        const uint32_t taken = at;
        at += bytes;
        return taken;
    };
    const uint32_t in = take(2u * in_bytes), mixes = take(2u * bulk), out = take(2u * TT_NPF_STREAMS_BYTES);
    const uint32_t xw = take(TT_DSV41_DIM * 4u), x_out = take(2u * TT_NPF_ROW_BYTES);
    const uint32_t squares = take(2u * squares_bytes), exps_stage = take(2u * exps_bytes);
    const uint32_t scales_stage = take(2u * TT_NPF_BATCH_SCALES_BYTES);
    const uint32_t totals = take(TT_DSV41_ENGRAM_SCRATCH_BYTES), engram_mix = take(TT_NPF_MIX_BYTES);
    const bool planned = job.go_addr != 0u, engram = job.engram_addr != 0u;
    // What follows a row's streams as read: the sublayer's y, or Engram's value there and the row's keys after it.
    const uint32_t y_bytes = engram ? TT_NPF_ENGRAM_KV_BYTES : TT_NPF_ROW_OUT_BYTES;
    if (job.rows == 0u || first % grain || job.rows % grain ||
        (job.stores_addr | job.norm_addr | job.work_addr | job.go_addr | job.engram_addr) % 64u ||
        at - job.work_addr != npf_site_work_bytes || (planned && job.passes == 0u)) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    const volatile TtNpfGo &go = *(const volatile TtNpfGo *)job.go_addr;
    const volatile TtNpfStores *stores = &npf_stores(job.stores_addr, planned, 0u);
    for (uint32_t id = npf_read_id; id <= npf_ready_id; ++id) {
        noc_clear_outstanding(NOC0_BASE, id);
    }
    // Row `row`'s streams and y, to the one of two places its parity says.
    uint32_t streams_in = 0;
    const auto fetch = [&](uint32_t row) {
        const uint32_t index = row / channels, coord = stores->read[row % channels][index % endpoints];
        const uint32_t to = in + row % 2u * in_bytes;
        NpfRun run{0u, TT_NPF_STREAMS_BYTES};
        while (run.pending()) {
            const uint32_t done = run.done;
            noc_read(NOC0_BASE, local, coord, streams_in + index * TT_NPF_STREAMS_BYTES + done, to + done,
                     run.next(), npf_read_id + row % 2u);
        }
        NpfRun after{0u, y_bytes};
        while (after.pending()) {
            const uint32_t done = after.done;
            noc_read(NOC0_BASE, local, coord, stores->sum_addr + index * y_bytes + done,
                     to + TT_NPF_STREAMS_BYTES + done, after.next(), npf_read_id + row % 2u);
        }
    };
    // Row `row`'s mix: its chunk in one of the two kept, read when the rows first reach it.
    uint32_t kept[2] = {~0u, ~0u}, waited = 0, waited_writes = 0, sited = 0, packed = 0, waited_go = 0, gated = 0;
    const auto mix_of = [&](uint32_t row) {
        const uint32_t c = row / chunk, to = mixes + c % 2u * bulk;
        if (kept[c % 2u] != c) {
            noc_read(NOC0_BASE, local, stores->read[c % channels][c / channels % endpoints],
                     stores->mixes_addr + c / channels * bulk, to, bulk, npf_relay_id);
            npf_wait_reads(npf_relay_id);
            kept[c % 2u] = c;
        }
        return to + row % chunk * TT_NPF_MIX_BYTES;
    };
    NpfWrite queued[queue_room];
    NpfWrites writes{queued, local, 0u, 0u};
    const auto write = [&](uint32_t channel, uint32_t addr, uint32_t from, uint32_t bytes, uint32_t id) {
        writes.add(stores->write[channel], addr, from, bytes, id);
    };
    const uint32_t begin = wall_clock();
    trisc_start(1u, dsv41_math_start);
    for (uint32_t pass = 0; pass < (planned ? job.passes : 1u); ++pass) {
        const uint32_t asked = wall_clock();
        // A go names the last pass the tile may take: the plan tile gives a stage passes ahead.
        while (planned && go.pass < pass + 1u) {
        }
        waited_go += wall_clock() - asked;
        stores = &npf_stores(job.stores_addr, planned, pass);
        streams_in = npf_streams_in(*stores, in, npf_read_id);
        kept[0] = ~0u;
        kept[1] = ~0u;
        fetch(first);
        for (uint32_t row = first; row < end; ++row) {
            const uint32_t p = row % 2u, b = row / batch, r = row % batch, index = row / channels;
            const uint32_t row_in = in + p * in_bytes, row_out = out + p * TT_NPF_STREAMS_BYTES;
            const uint32_t row_x = x_out + p * TT_NPF_ROW_BYTES, batch_exps = exps_stage + b % 2u * exps_bytes;
            volatile uint32_t *scales = (volatile uint32_t *)(scales_stage + b % 2u * TT_NPF_BATCH_SCALES_BYTES);
            uint32_t lap = wall_clock();
            const auto took = [&](uint32_t &part) {
                const uint32_t now = wall_clock();
                part += now - lap;
                lap = now;
            };
            if (row + 1u < end) {
                fetch(row + 1u);
            }
            uint32_t mix = mix_of(row);
            npf_wait_reads(npf_read_id + p);
            took(waited);
            const uint32_t mark =
                ((const volatile uint32_t *)(row_in + TT_NPF_STREAMS_VALUES_BYTES))[TT_NPF_STREAMS_MARK_WORD];
            if (engram) {
                npf_engram_mix(row_in, row_in + TT_NPF_STREAMS_BYTES + TT_NPF_ROW_OUT_BYTES, job.engram_addr, totals,
                               mix, engram_mix, mark == TT_NPF_ROW_IMAGE);
                mix = engram_mix;
                took(gated);
            }
            // The row's places to write from are free once the row two before has left them, a batch's alike: its
            // writes were all issued before the row before queued its own.
            noc_wait_accepted(NOC0_BASE, NOC_WRITE_BUF);
            (void)npf_wait_id(NOC0_BASE, npf_write_id + p);
            if (r == 0u) {
                (void)npf_wait_id(NOC0_BASE, npf_ready_id);
            }
            took(waited_writes);
            npf_site_row(row_in, row_in + TT_NPF_STREAMS_BYTES, mix, job.norm_addr, row_out, xw, squares, writes);
            took(sited);
            group_pack_bfp8(xw, row_x, slices, slices);
            // The row's scale after its x and its new streams' sum of squares after them, and its exponents and scale
            // where its batch's sections take them.
            volatile uint32_t *tail = (volatile uint32_t *)(row_x + TT_NPF_ROW_X_BYTES);
            volatile uint32_t *streams_tail = (volatile uint32_t *)(row_out + TT_NPF_STREAMS_VALUES_BYTES);
            const uint32_t scale = std::bit_cast<uint32_t>(dsv41_inverse_rms(npf_site_squares(squares), TT_DSV41_DIM));
            tail[0] = scale;
            streams_tail[0] = std::bit_cast<uint32_t>(npf_site_squares(squares + squares_bytes));
            for (uint32_t i = 1; i < 16u; ++i) {
                tail[i] = 0u;
                streams_tail[i] = 0u;
            }
            streams_tail[TT_NPF_STREAMS_MARK_WORD] = mark;
            scales[r] = scale;
            // The batch's marks, a word a grain of rows: the grain's first row lays its word.
            volatile uint32_t &marks = scales[TT_NPF_BATCH_MARKS_AT / 4u + r / grain];
            marks = (r % grain ? marks : 0u) | (mark == TT_NPF_ROW_IMAGE ? 1u << r % grain : 0u);
            for (uint32_t s = 0; s < slices; ++s) {
                const volatile uint32_t *from = (const volatile uint32_t *)(row_x + s * slice_exps);
                volatile uint32_t *into =
                    (volatile uint32_t *)(batch_exps + s * TT_DSV41_ROUTER_X_EXPONENTS + r * slice_exps);
                for (uint32_t i = 0; i < slice_exps / 4u; ++i) {
                    into[i] = from[i];
                }
            }
            settle(batch_exps + (slices - 1u) * TT_DSV41_ROUTER_X_EXPONENTS + r * slice_exps + slice_exps - 4u);
            took(packed);
            writes.drain();
            took(waited_writes);
            const uint32_t section = stores->sections_addr + b / channels * TT_NPF_BATCH_X_BYTES;
            write(row % channels, stores->streams_out_addr + index * TT_NPF_STREAMS_BYTES, row_out,
                  TT_NPF_STREAMS_BYTES, npf_write_id + p);
            write(row % channels, stores->x_addr + index * TT_NPF_ROW_BYTES, row_x, TT_NPF_ROW_BYTES, npf_write_id + p);
            for (uint32_t s = 0; s < slices; ++s) {
                write(b % channels, section + s * TT_DSV41_ROUTER_X_BYTES + TT_DSV41_ROUTER_X_EXPONENTS + r * slice,
                      row_x + exps + s * slice, slice, npf_write_id + p);
            }
            if (r + 1u < batch && row + 1u < end) {
                continue;
            }
            // The tile's rows of the batch, from `lo` of it: their exponents, their scales and their marks' words,
            // each from where its batch's stage holds it (a part of a line leaves from its place in the line).
            const uint32_t lo = row - r < first ? first % batch : 0u, count = r + 1u - lo;
            const uint32_t scales_to = section + slices * TT_DSV41_ROUTER_X_BYTES;
            const uint32_t marks_at = TT_NPF_BATCH_MARKS_AT + lo / grain * 4u;
            for (uint32_t s = 0; s < slices; ++s) {
                write(b % channels, section + s * TT_DSV41_ROUTER_X_BYTES + lo * slice_exps,
                      batch_exps + s * TT_DSV41_ROUTER_X_EXPONENTS + lo * slice_exps, count * slice_exps, npf_ready_id);
            }
            write(b % channels, scales_to + lo * 4u, uint32_t(scales) + lo * 4u, count * 4u, npf_ready_id);
            write(b % channels, scales_to + marks_at, uint32_t(scales) + marks_at, count / grain * 4u, npf_ready_id);
        }
        const uint32_t left = wall_clock();
        writes.drain();
        noc_wait_accepted(NOC0_BASE, NOC_WRITE_BUF);
        waited_writes += wall_clock() - left;
        waited_writes += npf_wait_id(NOC0_BASE, npf_write_id) + npf_wait_id(NOC0_BASE, npf_write_id + 1u) +
                         npf_wait_id(NOC0_BASE, npf_ready_id);
        if (planned) {
            npf_answer(job.go_addr, pass, job.done_coord, job.done_addr);
        }
    }
    trisc_stop(1u);
    hc_dots_end();
    volatile uint32_t *cycles = (volatile uint32_t *)job.cycles_addr;
    cycles[0] = wall_clock() - begin;
    cycles[1] = waited;
    cycles[2] = sited;
    cycles[3] = packed;
    cycles[4] = waited_writes;
    cycles[5] = waited_go;
    cycles[6] = gated;
}

// A mix tile's TRISC1: a bank's MVMULs under BRISC's unpacks (hc_dots_math), from zero or added to what Dst holds;
// or the Sinkhorn of a bank's rows under the params the word points at.
constexpr uint32_t npf_mix_dots_fresh = 1u, npf_mix_dots_more = 2u;
extern "C" void npf_mix_math_main() {
    trisc_thread_init();
    for (;;) {
        const uint32_t work = pcbuf_pop();
        if (work <= npf_mix_dots_more) {
            hc_dots_math<TT_DSV41_HC_DOT_PLANES>(TT_DSV41_HC_BANK_ROWS, work == npf_mix_dots_more);
            continue;
        }
        mhc_mix_math(*(const volatile TtDsv41MhcParams *)work);
    }
}

TT_TRISC_ENTRY(npf_mix_math_start, npf_mix_math_main);

static void npf_mix(const volatile TtNpfMixJob &job) {
    constexpr uint32_t bank = TT_DSV41_HC_BANK_ROWS, places = TT_DSV41_BLOCK_CHIPS, dots = TT_DSV41_MHC_DOTS;
    constexpr uint32_t slice = TT_DSV41_HC_K * 2u, block = TT_NPF_MIX_BLOCK_ROWS, chunk = TT_NPF_MIXES_CHUNK;
    constexpr uint32_t channels = TT_BH_DRAM_CHANNELS, endpoints = TT_BH_DRAM_ENDPOINTS, bulk = TT_NOC_MAX_BULK_BYTES;
    constexpr uint32_t bank_rows = npf_mix_bank_bytes / 64u, face = TT_DSV41_HC_FACE_ROWS;
    static_assert(slice * places == TT_NPF_STREAMS_VALUES_BYTES && chunk % bank == 0u && block % chunk == 0u &&
                  places <= channels && bank == 32u);
    const uint32_t first = job.first, end = first + job.rows, local = noc_local_coord(NOC0_BASE);
    uint32_t at = job.work_addr;
    const auto take = [&](uint32_t bytes) {
        const uint32_t taken = at;
        at += bytes;
        return taken;
    };
    const uint32_t planes = take(TT_NPF_PLANES_BYTES), slices = take(2u * bank * slice), tails = take(2u * bank * 64u);
    const uint32_t sums = take(block / bank * npf_mix_bank_bytes);
    volatile float *squares = (volatile float *)take(block * 4u);
    volatile float *in = (volatile float *)take(TT_DSV41_MHC_MIX_IN * 256u);
    const volatile uint32_t *out = (const volatile uint32_t *)take(dots * 256u);
    const uint32_t mixes = take(2u * bulk);
    const bool planned = job.go_addr != 0u;
    if (job.rows == 0u || first % chunk || job.rows % bank ||
        (job.stores_addr | job.params_addr | job.work_addr | job.go_addr) % 64u ||
        at - job.work_addr != npf_mix_work_bytes || (planned && job.passes == 0u)) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    const volatile TtNpfGo &go = *(const volatile TtNpfGo *)job.go_addr;
    const volatile TtNpfStores *stores = &npf_stores(job.stores_addr, planned, 0u);
    for (uint32_t id = npf_read_id; id <= npf_ready_id; ++id) {
        noc_clear_outstanding(NOC0_BASE, id);
    }
    const auto lane = [](uint32_t r) { return r / 8u * 16u + r % 8u * 2u; };
    // The slices of place `place` of the bank from row `from`, and with the last place the records' last lines.
    uint32_t streams_in = 0;
    const auto fetch = [&](uint32_t from, uint32_t place) {
        const uint32_t half = from / bank % 2u, id = npf_read_id + half;
        for (uint32_t r = 0; r < bank; ++r) {
            const uint32_t row = from + r, index = row / channels;
            const uint32_t coord = stores->read[row % channels][index % endpoints];
            const uint32_t record = streams_in + index * TT_NPF_STREAMS_BYTES;
            noc_read(NOC0_BASE, local, coord, record + place * slice, slices + (half * bank + r) * slice, slice, id);
            if (place + 1u == places) {
                noc_read(NOC0_BASE, local, coord, record + TT_NPF_STREAMS_VALUES_BYTES, tails + (half * bank + r) * 64u,
                         64u, id);
            }
        }
    };
    const uint32_t begin = wall_clock();
    uint32_t waited = 0, dotted = 0, mixed = 0, waited_go = 0;
    trisc_start(1u, npf_mix_math_start);
    for (uint32_t pass = 0; pass < (planned ? job.passes : 1u); ++pass) {
        const uint32_t asked = wall_clock();
        // A go names the last pass the tile may take: the plan tile gives a stage passes ahead.
        while (planned && go.pass < pass + 1u) {
        }
        waited_go += wall_clock() - asked;
        stores = &npf_stores(job.stores_addr, planned, pass);
        streams_in = npf_streams_in(*stores, tails, npf_read_id);
        for (uint32_t from = first; from < end; from += block) {
            const uint32_t to = end - from < block ? end : from + block;
            for (uint32_t place = 0; place < places; ++place) {
                uint32_t lap = wall_clock();
                const auto took = [&](uint32_t &part) {
                    const uint32_t now = wall_clock();
                    part += now - lap;
                    lap = now;
                };
                NpfRun run{0u, TT_NPF_PLANES_BYTES};
                while (run.pending()) {
                    const uint32_t done = run.done;
                    noc_read(NOC0_BASE, local, stores->read[place][(from / block) % endpoints], job.planes_addr + done,
                             planes + done, run.next(), npf_relay_id);
                }
                fetch(from, place);
                npf_wait_reads(npf_relay_id);
                for (uint32_t rows = from; rows < to; rows += bank) {
                    const uint32_t half = rows / bank % 2u, kept = sums + (rows - from) / bank * npf_mix_bank_bytes;
                    if (rows + bank < to) {
                        fetch(rows + bank, place);
                    }
                    npf_wait_reads(npf_read_id + half);
                    took(waited);
                    // The bank's dots of the places before back into Dst, and this place's added to them.
                    if (place) {
                        summer_unpack_f32(kept, bank_rows / 4u);
                        wait_tensix(WAIT_UNPACK0);
                    }
                    hc_dots_setup<TT_DSV41_HC_DOT_PLANES>(planes);
                    PHYS_WR32(PC_BUF(1u), place ? npf_mix_dots_more : npf_mix_dots_fresh);
                    TTI_STALLWAIT(STALL_CFG, WAIT_UNPACK0);
                    set_base_cfg_pipelined(L1Base::Unpack0, slices + half * bank * slice);
                    for (uint32_t k = 0; k < TT_DSV41_HC_K_BLOCKS; ++k) {
                        for (uint32_t plane = 0; plane < TT_DSV41_HC_DOT_PLANES; ++plane) {
                            hc_dots_unpack(k, plane);
                        }
                    }
                    pcbuf_wait_idle(1u);
                    pack_dst_rows(0u, bank_rows, kept, 64u);
                    // The unpackers' counters back from the dots' before an FP32 unpack.
                    hc_dots_end();
                    took(dotted);
                    if (place + 1u < places) {
                        continue;
                    }
                    // The bank's rows' sums, a dot its two halves', and their inverse RMS, on the Sinkhorn's lanes.
                    FENCE();
                    const volatile float *dst = (const volatile float *)kept;
                    for (uint32_t r = 0; r < bank; ++r) {
                        const uint32_t even = r / 8u * face * 16u + r % 8u * 2u;
                        for (uint32_t d = 0; d < dots; ++d) {
                            in[d * 64u + lane(r)] = dst[even + d * 16u] + dst[even + (dots + d) * 16u + 1u];
                        }
                        squares[rows - from + r] = *(const volatile float *)(tails + (half * bank + r) * 64u);
                        in[dots * 64u + lane(r)] = dsv41_inverse_rms(squares[rows - from + r], TT_DSV41_HC_VALUES);
                    }
                    settle((uint32_t)&in[dots * 64u + lane(bank - 1u)]);
                    summer_unpack_f32((uint32_t)in, TT_DSV41_MHC_MIX_IN);
                    wait_tensix(WAIT_UNPACK0);
                    PHYS_WR32(PC_BUF(1u), job.params_addr);
                    pcbuf_wait_idle(1u);
                    pack_dst_rows(0u, dots * 4u, (uint32_t)out, 64u);
                    pack_source_y_stride(0u);
                    FENCE();
                    // Each row's mix to its line of its chunk, which leaves when its last row's is in.
                    const uint32_t c = rows / chunk;
                    if (rows % chunk == 0u) {
                        (void)npf_wait_id(NOC0_BASE, npf_write_id + c % 2u);
                    }
                    for (uint32_t r = 0; r < bank; ++r) {
                        volatile uint32_t *line =
                            (volatile uint32_t *)(mixes + c % 2u * bulk + ((rows + r) % chunk) * TT_NPF_MIX_BYTES);
                        for (uint32_t q = 0; q < TT_NPF_MIX_BYTES / 4u; ++q) {
                            line[q] = q < dots ? out[q * 64u + lane(r)] : 0u;
                        }
                    }
                    if ((rows + bank) % chunk == 0u || rows + bank == end) {
                        npf_dram_write(local, stores->write[c % channels], stores->mixes_addr + c / channels * bulk,
                                       mixes + c % 2u * bulk, bulk, npf_write_id + c % 2u);
                    }
                    took(mixed);
                }
            }
        }
        noc_wait_accepted(NOC0_BASE, NOC_WRITE_BUF);
        (void)npf_wait_id(NOC0_BASE, npf_write_id);
        (void)npf_wait_id(NOC0_BASE, npf_write_id + 1u);
        if (planned) {
            npf_answer(job.go_addr, pass, job.done_coord, job.done_addr);
        }
    }
    trisc_stop(1u);
    hc_dots_end();
    volatile uint32_t *cycles = (volatile uint32_t *)job.cycles_addr;
    cycles[0] = wall_clock() - begin;
    cycles[1] = waited;
    cycles[2] = dotted;
    cycles[3] = mixed;
    cycles[4] = waited_go;
}

// The pass's segments (TtNpfStores) into the tile at `to`, whole, under NoC 0's `id`.
static void npf_segments_read(const volatile TtNpfStores &stores, uint32_t to, uint32_t id) {
    noc_read(NOC0_BASE, noc_local_coord(NOC0_BASE), stores.read[0][1], stores.segments_addr, to, TT_NPF_SEGMENTS_BYTES,
             id);
    npf_wait_reads(id);
    FENCE(); // The segments landed behind the data cache.
}

// The pass's copies (TtNpfCopy) after the segments in the tile at `segments`, on a chip whose caches are at
// `ratio` rows an entry: with `kv` the main KV's chunks and with `index` the index K's, from one prompt's pages to
// the other's by their tables of this chip, which are read to `from` and `to` (TT_NPF_TABLES_BYTES each). A run of
// a stripe's chunks goes through `buffer` (TT_NOC_MAX_BULK_BYTES), read under NoC 0's `read_id` and written,
// acknowledged, under `write_id` before the next. False for a table of more than it holds, a copy that is not
// whole chunks, or a page not granted.
static bool npf_copies(const volatile TtNpfStores &stores, uint32_t segments, uint32_t ratio, bool kv, bool index,
                       uint32_t from, uint32_t to, uint32_t buffer, uint32_t read_id, uint32_t write_id) {
    constexpr uint32_t channels = TT_BH_DRAM_CHANNELS, chunk = TT_DSV41_KV_CHUNK_ENTRIES;
    constexpr uint32_t run = TT_NOC_MAX_BULK_BYTES / TT_DSV41_KV_CHUNK_BYTES * chunk;
    constexpr uint32_t keys = TT_DSV41_INDEX_CHUNK_KEYS, page_chunks = 2u * TT_DSV41_INDEX_PAGE_GROUPS;
    static_assert(run != 0u && TT_DSV41_INDEX_CHUNK_BYTES <= TT_NOC_MAX_BULK_BYTES);
    const uint32_t local = noc_local_coord(NOC0_BASE);
    const uint32_t count = ((const volatile uint32_t *)segments)[0], copies = ((const volatile uint32_t *)segments)[1];
    if (count > TT_NPF_PASS_SEGMENTS || copies > TT_NPF_PASS_SEGMENTS - count) {
        return false;
    }
    const volatile TtNpfCopy *copy = (const volatile TtNpfCopy *)(segments + 64u) + count;
    const volatile uint32_t *kv_from = (const volatile uint32_t *)from, *kv_to = (const volatile uint32_t *)to;
    const volatile uint32_t *index_from = (const volatile uint32_t *)(from + TT_NPF_KV_TABLE_BYTES);
    const volatile uint32_t *index_to = (const volatile uint32_t *)(to + TT_NPF_KV_TABLE_BYTES);
    const auto move = [&](TtDsv41DramChunk a, TtDsv41DramChunk b, uint32_t bytes) {
        noc_read(NOC0_BASE, local, stores.read[a.channel][1], a.addr, buffer, bytes, read_id);
        npf_wait_reads(read_id);
        npf_dram_write(local, stores.write[b.channel], b.addr, buffer, bytes, write_id);
        noc_wait_accepted(NOC0_BASE, NOC_WRITE_BUF);
        (void)npf_wait_id(NOC0_BASE, write_id);
    };
    for (uint32_t i = 0; i < copies; ++i) {
        const uint32_t entries = copy[i].tokens / ratio;
        if (copy[i].tokens % npf_copy_tokens) {
            return false;
        }
        noc_read(NOC0_BASE, local, stores.read[copy[i].from % channels][1], copy[i].from & ~63u, from,
                 TT_NPF_TABLES_BYTES, read_id);
        noc_read(NOC0_BASE, local, stores.read[copy[i].to % channels][1], copy[i].to & ~63u, to, TT_NPF_TABLES_BYTES,
                 read_id);
        npf_wait_reads(read_id);
        FENCE(); // The tables landed behind the data cache.
        if (kv && entries > TT_DSV41_KV_PAGES * TT_DSV41_KV_PAGE_ENTRIES) {
            return false;
        }
        for (uint32_t e = 0, n = 0; kv && e < entries; e += n) {
            const uint32_t stripe = TT_DSV41_KV_STRIPE_ENTRIES - e % TT_DSV41_KV_STRIPE_ENTRIES;
            const uint32_t left = entries - e < stripe ? entries - e : stripe;
            const uint32_t a = kv_from[e / TT_DSV41_KV_PAGE_ENTRIES], b = kv_to[e / TT_DSV41_KV_PAGE_ENTRIES];
            n = left < run ? left : run;
            if (a == 0u || b == 0u) {
                return false;
            }
            move(dsv41_kv_chunk(a, e), dsv41_kv_chunk(b, e), n / chunk * TT_DSV41_KV_CHUNK_BYTES);
        }
        for (uint32_t n = 0; index && n * keys < entries; ++n) {
            if (n / page_chunks >= TT_NPF_INDEX_PAGES || index_from[n / page_chunks] == 0u ||
                index_to[n / page_chunks] == 0u) {
                return false;
            }
            move(dsv41_index_page_chunk(index_from[n / page_chunks], n),
                 dsv41_index_page_chunk(index_to[n / page_chunks], n), TT_DSV41_INDEX_CHUNK_BYTES);
        }
    }
    return true;
}

// The segment of the pass's row `row` among those in the tile at `segments`, or none for a row in none.
static const volatile TtNpfSegment *npf_segment_of(uint32_t segments, uint32_t row) {
    const uint32_t count = *(const volatile uint32_t *)segments;
    const volatile TtNpfSegment *segment = (const volatile TtNpfSegment *)(segments + 64u);
    for (uint32_t i = 0; i < count && i < TT_NPF_PASS_SEGMENTS; ++i) {
        if (row - segment[i].first < segment[i].rows) {
            return segment + i;
        }
    }
    return nullptr;
}

// The RoPE rows of the `count` positions from `position` to `to` (TT_NPF_ROPE_BYTES a position) from the table by
// position (TtNpfStores), under NoC 0's `id`: a read a run of positions in one block of the table.
static void npf_rope_positions(const volatile TtNpfStores &stores, uint32_t position, uint32_t count, uint32_t to,
                               uint32_t id) {
    constexpr uint32_t block = TT_NOC_MAX_BULK_BYTES / TT_NPF_ROPE_BYTES, channels = TT_BH_DRAM_CHANNELS;
    const uint32_t local = noc_local_coord(NOC0_BASE);
    for (uint32_t done = 0, run = 0; done < count; done += run) {
        const uint32_t at = position + done, b = at / block, room = block - at % block;
        run = count - done < room ? count - done : room;
        noc_read(NOC0_BASE, local, stores.read[b % channels][b / channels % TT_BH_DRAM_ENDPOINTS],
                 stores.rope_addr + b / channels * TT_NOC_MAX_BULK_BYTES + at % block * TT_NPF_ROPE_BYTES,
                 to + done * TT_NPF_ROPE_BYTES, run * TT_NPF_ROPE_BYTES, id);
    }
}

// The RoPE rows of the pass's `rows` rows from `row` to `to` (npf_rope_positions), a run of rows of one segment
// after another. False for a row in no segment.
static bool npf_rope_read(const volatile TtNpfStores &stores, uint32_t segments, uint32_t row, uint32_t rows,
                          uint32_t to, uint32_t id) {
    for (uint32_t r = 0, run = 0; r < rows; r += run) {
        const volatile TtNpfSegment *segment = npf_segment_of(segments, row + r);
        if (!segment) {
            return false;
        }
        const uint32_t in = row + r - segment->first, left = segment->rows - in;
        run = rows - r < left ? rows - r : left;
        npf_rope_positions(stores, segment->position + in, run, to + r * TT_NPF_ROPE_BYTES, id);
    }
    return true;
}

#include "npf/npf_dense_fw.cpp"

#include "npf/npf_core_fw.cpp"

#include "npf/npf_compress_fw.cpp"

#include "npf/npf_cast_fw.cpp"
#include "npf/npf_pull_fw.cpp"
#include "npf/npf_engram_fw.cpp"
#include "npf/npf_link_fw.cpp"
#include "npf/npf_scan_fw.cpp"
#include "vision/npf_tower_fw.cpp"

// A token's record of the table at `from` of the endpoint `coord` (TT_NPF_EMBED_ONCE_BYTES) into a row's place
// `to` as the row's streams and x, under NoC 0's `id`: each chunk of its values read to each of the chunk's
// streams, then its last line and x where the row's are. The reads before it under the id are waited first: the
// id's count of reads in flight is 8 bits (noc.h).
static void npf_embed_fetch(uint32_t local, uint32_t coord, uint32_t from, uint32_t to, uint32_t id) {
    constexpr uint32_t chunk = TT_DSV41_MHC_COLS * 2u, wide = TT_DSV41_MHC_STREAMS * chunk;
    constexpr uint32_t values = TT_NPF_STREAMS_VALUES_BYTES;
    static_assert(values / chunk + 1u < 256u && chunk % 64u == 0u &&
                  TT_NPF_EMBED_BYTES - values <= TT_NOC_MAX_BULK_BYTES);
    npf_wait_reads(id);
    for (uint32_t at = 0; at < values; at += chunk) {
        noc_read(NOC0_BASE, local, coord, from + at / wide * chunk, to + at, chunk, id);
    }
    noc_read(NOC0_BASE, local, coord, from + values / wide * chunk, to + values, TT_NPF_EMBED_BYTES - values, id);
}

// Rows in at layer 0 (TtNpfEmbedJob): each row's streams and x from its token's place in the table to the pass's
// stores, through two batches' places in turn.
static void npf_embed(const volatile TtNpfEmbedJob &job) {
    constexpr uint32_t batch = TT_NPF_EMBED_BATCH, channels = TT_BH_DRAM_CHANNELS, endpoints = TT_BH_DRAM_ENDPOINTS;
    constexpr uint32_t record = TT_NPF_EMBED_BYTES, streams = TT_NPF_STREAMS_BYTES, once = TT_NPF_EMBED_ONCE_BYTES;
    const uint32_t local = noc_local_coord(NOC0_BASE), ids = job.work_addr;
    const uint32_t held = ids + TT_NPF_EMBED_MAX_ROWS * 4u;
    const bool planned = job.go_addr != 0u;
    if (job.rows == 0u || job.rows > TT_NPF_EMBED_MAX_ROWS || job.rows % batch || job.first % 16u ||
        (job.stores_addr | job.work_addr | job.go_addr | job.table_addr) % 64u || (planned && job.passes == 0u)) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    const volatile TtNpfGo &go = *(const volatile TtNpfGo *)job.go_addr;
    for (uint32_t id = npf_read_id; id <= npf_write_id + 1u; ++id) {
        noc_clear_outstanding(NOC0_BASE, id);
    }
    noc_clear_outstanding(NOC0_BASE, npf_gather_id);
    uint32_t waited_go = 0, waited_reads = 0, waited_writes = 0;
    const uint32_t begin = wall_clock();
    for (uint32_t pass = 0; pass < (planned ? job.passes : 1u); ++pass) {
        const uint32_t asked = wall_clock();
        while (planned && go.pass < pass + 1u) {
        }
        waited_go += wall_clock() - asked;
        const volatile TtNpfStores &stores = npf_stores(job.stores_addr, planned, pass);
        NpfRun list{0u, job.rows * 4u};
        while (list.pending()) {
            const uint32_t done = list.done;
            noc_read(NOC0_BASE, local, stores.read[0][1], stores.tokens_addr + job.first * 4u + done, ids + done,
                     list.next(), npf_gather_id);
        }
        npf_wait_reads(npf_gather_id);
        FENCE(); // The ids landed behind the data cache.
        const volatile uint32_t *token = (const volatile uint32_t *)ids;
        // Batch b's rows from the table into its place, and from there to the stores; a host row moves nothing.
        const auto place = [&](uint32_t b, uint32_t i) { return held + (b % 2u * batch + i) * record; };
        const auto fetch = [&](uint32_t b) {
            for (uint32_t i = 0; i < batch; ++i) {
                const uint32_t t = token[b * batch + i], index = t / channels;
                if (t != TT_NPF_TOKEN_HOST) {
                    npf_embed_fetch(local, stores.read[t % channels][index % endpoints], job.table_addr + index * once,
                                    place(b, i), npf_read_id + b % 2u);
                }
            }
        };
        const auto store = [&](uint32_t b) {
            for (uint32_t i = 0; i < batch; ++i) {
                const uint32_t row = job.first + b * batch + i, index = row / channels;
                const uint32_t coord = stores.write[row % channels], from = place(b, i);
                NpfRun run{0u, streams};
                while (token[b * batch + i] != TT_NPF_TOKEN_HOST && run.pending()) {
                    const uint32_t done = run.done;
                    noc_write(NOC0_BASE, local, coord, stores.streams_addr + index * streams + done, from + done,
                              run.next(), npf_write_id + b % 2u, true);
                }
                if (token[b * batch + i] != TT_NPF_TOKEN_HOST) {
                    noc_write(NOC0_BASE, local, coord, stores.x_addr + index * TT_NPF_ROW_BYTES, from + streams,
                              TT_NPF_ROW_BYTES, npf_write_id + b % 2u, true);
                }
            }
        };
        const uint32_t batches = job.rows / batch;
        for (uint32_t r = 0; r < job.rows; ++r) {
            if (token[r] != TT_NPF_TOKEN_HOST && token[r] >= job.tokens) {
                ep32_fail(TT_EP32_ERROR_JOB);
                return;
            }
        }
        for (uint32_t b = 0; b <= batches; ++b) {
            uint32_t lap = wall_clock();
            // The place's last batch has left it.
            noc_wait_accepted(NOC0_BASE, NOC_WRITE_BUF);
            (void)npf_wait_id(NOC0_BASE, npf_write_id + b % 2u);
            waited_writes += wall_clock() - lap;
            if (b < batches) {
                fetch(b);
            }
            if (b == 0u) {
                continue;
            }
            lap = wall_clock();
            npf_wait_reads(npf_read_id + (b - 1u) % 2u);
            waited_reads += wall_clock() - lap;
            store(b - 1u);
        }
        noc_wait_accepted(NOC0_BASE, NOC_WRITE_BUF);
        (void)npf_wait_id(NOC0_BASE, npf_write_id);
        (void)npf_wait_id(NOC0_BASE, npf_write_id + 1u);
        if (planned) {
            npf_answer(job.go_addr, pass, job.done_coord, job.done_addr);
        }
    }
    volatile uint32_t *cycles = (volatile uint32_t *)job.cycles_addr;
    cycles[0] = wall_clock() - begin;
    cycles[1] = waited_go;
    cycles[2] = waited_reads;
    cycles[3] = waited_writes;
}

// Next prefill's jobs (npf_kind), in the image's benches' part (dsv41_bench_run): false for any other kind.
static bool npf_run(uint32_t kind, const volatile uint32_t *job);

// A program tile's entries, one after another (TtNpfProgramJob).
static void npf_program(const volatile TtNpfProgramJob &job) {
    constexpr uint32_t entry_bytes = uint32_t(sizeof(TtNpfProgramEntry));
    const volatile TtNpfProgramEntry &entry = *(const volatile TtNpfProgramEntry *)TT_NPF_PROGRAM_ENTRY_ADDR;
    const volatile TtNpfGo &go = *(const volatile TtNpfGo *)TT_NPF_PROGRAM_GO_ADDR;
    volatile uint32_t *answer = (volatile uint32_t *)(TT_NPF_PROGRAM_GO_ADDR + uint32_t(sizeof(TtNpfGo)));
    const volatile TtEp32Result &result = *(const volatile TtEp32Result *)TT_EP32_RESULT_ADDR;
    const uint32_t local = noc_local_coord(NOC0_BASE);
    if (job.count == 0u || job.laps == 0u || (job.table_addr | job.cycles_addr) % 64u) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    // The table's laps: the run's, or with a period that many the tile goes round.
    const uint32_t table_laps = job.period ? job.period : job.laps;
    // The run's lap the tile's entries are of and its entry of that lap, and the laps it has run.
    uint32_t at = 0, index = 0, ran = 0, width = 0;
    // The last turn the tile ran, with its job's cycles and its wait for the go, and whether an answer is due: a
    // turn's, or that an entry is laid with no turn before it, the tile's first or a seek's.
    uint32_t owed = 0, took = 0, waited = 0;
    bool due = true;
    const auto answers = [&](uint32_t loaded) {
        if (!due) {
            return;
        }
        due = false;
        answer[0] = owed;
        answer[1] = took;
        answer[2] = waited;
        answer[3] = loaded;
        answer[4] = 1u;
        answer[5] = dsv41_post::ready(at | width);
        settle(uint32_t(answer) + 20u);
        noc_write(NOC0_BASE, local, job.done_coord, job.done_addr, uint32_t(answer), uint32_t(sizeof(TtNpfGo)),
                  npf_write_id, true);
        noc_wait_accepted(NOC0_BASE, NOC_WRITE_BUF);
        (void)npf_wait_id(NOC0_BASE, npf_write_id);
    };
    const uint32_t begin = wall_clock();
    while (ran < job.laps) {
        uint32_t from = wall_clock();
        noc_clear_outstanding(NOC0_BASE, npf_read_id);
        noc_read(NOC0_BASE, local, job.table_coord,
                 (width ? job.narrow_addr : job.table_addr) + (at % table_laps * job.count + index) * entry_bytes, TT_NPF_PROGRAM_ENTRY_ADDR,
                 entry_bytes, npf_read_id);
        npf_wait_reads(npf_read_id);
        const uint32_t kind = entry.job[2], loads = entry.loads;
        if (loads > TT_NPF_PROGRAM_LOADS || kind == TT_EP32_KIND_NPF_PROGRAM || kind == TT_EP32_KIND_NPF_PACER) {
            ep32_fail(TT_EP32_ERROR_JOB);
            return;
        }
        for (uint32_t i = 0; i < loads; ++i) {
            const volatile TtNpfProgramLoad &load = entry.load[i];
            NpfRun run{0u, load.bytes};
            while (run.pending()) {
                const uint32_t done = run.done;
                noc_read(NOC0_BASE, local, load.coord, load.addr + done, load.to + done, run.next(), npf_read_id);
            }
        }
        npf_wait_reads(npf_read_id);
        answers(wall_clock() - from);
        const uint32_t turn = entry.turn ? ran * job.turns + entry.turn : 0u;
        from = wall_clock();
        while (go.pass < turn && !dsv41_post::seek(at | width, go.lap)) {
        }
        if (go.pass == TT_NPF_GO_STOP) {
            break;
        }
        // A go that gives no turn and changes lap or width is a seek, before a lap's first entry: that lap's first
        // in its place, and the answer that it is laid.
        const bool seek = go.pass < turn;
        const uint32_t posted = go.lap;
        if ((seek && (index != 0u || ((posted & dsv41_post::narrow) && !job.narrow_addr))) ||
            (!seek && turn != 0u && posted != (at | width))) {
            ep32_fail(TT_EP32_ERROR_JOB);
            return;
        }
        if (seek) {
            at = dsv41_post::lap(posted);
            width = posted & dsv41_post::narrow;
            due = true;
            continue;
        }
        waited = wall_clock() - from;
        // A units job of a go with none is no job.
        const bool none = kind == 0u || (entry.go_word && go.units == 0u);
        if (entry.go_word) {
            ((volatile uint32_t *)entry.job)[entry.go_word] = go.units;
        }
        if (entry.lap_word) {
            ((volatile uint32_t *)entry.job)[entry.lap_word] = at;
        }
        if (entry.loop_word) {
            ((volatile uint32_t *)entry.job)[entry.loop_word] = at - at % table_laps;
        }
        // Where the job leaves its own account of its time, read before it has the tile.
        const volatile uint32_t *parts = (const volatile uint32_t *)entry.cycles_addr;
        from = wall_clock();
        if (!none && !npf_run(kind, entry.job)) {
            ep32_fail(TT_EP32_ERROR_KIND);
        }
        if (result.error != TT_EP32_ERROR_NONE) {
            return;
        }
        owed = turn ? turn : owed;
        due = turn != 0u;
        took = wall_clock() - from;
        // Into the answer before the next entry's loads take its place.
        for (uint32_t w = 0; w < 8u; ++w) {
            answer[8u + w] = !none && parts ? parts[1u + w] : 0u;
        }
        // The lap's next entry, or the first of the lap after.
        const uint32_t lap_ends = index + 1u == job.count ? 1u : 0u;
        index = lap_ends ? 0u : index + 1u;
        at += lap_ends;
        ran += lap_ends;
    }
    answers(0u);
    *(volatile uint32_t *)job.cycles_addr = wall_clock() - begin;
}

// A lap's census (TtNpfPacerJob's census_addr): the routed experts with rows among a plan's `counts`.
static void npf_census(volatile uint32_t *census, const uint32_t *counts) {
    uint32_t held = 0;
    for (uint32_t e = 0; e < TT_DSV41_EXPERTS && held < TT_NPF_CENSUS_WORDS; ++e) {
        census[held] = e << 16u | counts[e];
        held += counts[e] ? 1u : 0u;
    }
    for (; held < TT_NPF_CENSUS_WORDS; ++held) {
        census[held] = 0u;
    }
}

// A chip's pacer tile: its program tiles' turns (TtNpfPacerJob).
static void npf_pacer(const volatile TtNpfPacerJob &job) {
    constexpr uint32_t bulk = TT_NOC_MAX_BULK_BYTES, route_bytes = uint32_t(sizeof(TtNpfRoute));
    const volatile uint32_t *coords = (const volatile uint32_t *)job.coords_addr;
    const volatile uint32_t *done = (const volatile uint32_t *)job.done_addr;
    volatile uint32_t *times = (volatile uint32_t *)job.times_addr;
    volatile uint32_t *cycles = (volatile uint32_t *)job.cycles_addr;
    const volatile TtNpfStores *stores = (const volatile TtNpfStores *)job.stores_addr;
    const TtNpfLayout &layout = *(const TtNpfLayout *)job.layout_addr;
    const bool plans = job.experts_turn != 0u;
    const uint32_t local = noc_local_coord(NOC0_BASE);
    uint32_t at = job.work_addr + TT_NPF_PACER_WORK_BYTES;
    const auto take = [&](uint32_t bytes) {
        const uint32_t taken = at;
        at += (bytes + 63u) / 64u * 64u;
        return taken;
    };
    NpfPlan &plan = *(NpfPlan *)take(uint32_t(sizeof(NpfPlan)));
    uint32_t *counts = (uint32_t *)take(npf_plan_table_words * 4u), *next = (uint32_t *)take(npf_plan_table_words * 4u);
    uint32_t packed[3] = {0u, 0u, 0u};
    const bool paired = job.pairs_addr != 0u;
    // Across chips, a home's rows and a list's first part's pairs: every pass's stores' alike.
    const uint32_t home_rows = paired && plans ? stores[0].home_rows : 0u;
    const uint32_t cut = paired && plans ? stores[0].pairs_cut : 0u;
    const bool listed = home_rows != 0u && home_rows <= npf_cast_plan_rows && cut != 0u && cut <= TT_NPF_PAIRS_MAX &&
                        cut <= npf_pairs_most(home_rows);
    const uint32_t list_bytes = listed ? npf_pairs_slot_bytes(home_rows) : 0u;
    const NpfPairsHeld space{take(job.chips <= TT_EP32_CHIPS ? job.chips * list_bytes : 0u), list_bytes,
                             paired ? job.homes : 0u, job.pairs_addr};
    const uint32_t chunks = take(2u * bulk), sorted = at, end = job.work_addr + job.work_bytes;
    const uint32_t l1 = job.coords_addr | job.done_addr | job.times_addr | job.work_addr | job.cycles_addr |
                        job.stores_addr | job.experts_addr | job.layout_addr | job.work_bytes | job.pairs_addr;
    bool gated = job.chips <= TT_EP32_CHIPS &&
                 (!paired || (plans && listed && job.homes != 0u && job.chip < job.chips &&
                              (job.chips == TT_EP32_CHIPS || job.homes >> job.chips == 0u)));
    for (uint32_t g = 0; g < TT_NPF_PACER_GATES; ++g) {
        gated = gated && job.gate[g].turn <= job.turns && job.gate[g].marks_addr % 64u == 0u &&
                job.gate[g].lines <= TT_NPF_PACER_MARKS;
    }
    // Units in parts: a layout's tile is `ups` program tiles, and the turn after the expert stage's its down parts'.
    const uint32_t ups = job.unit_parts ? job.unit_parts : 1u, downs = npf_unit_down_parts(ups);
    // A share's down parts are whole quarters of the records.
    const uint32_t shares = plans && layout.shared_shares ? layout.shared_shares : 1u;
    // Units in parts are whole units of a lap's rows, a hidden record each.
    gated = gated && (job.unit_parts == 0u || (plans && job.experts_turn < job.turns && downs * shares <= 4u &&
                                               job.rows % TT_NPF_UNIT_ROWS == 0u));
    gated = gated && (job.unit_parts != 0u || shares == 1u);
    if (job.tiles == 0u || job.tiles > TT_NPF_PACER_TILES || job.turns == 0u || job.laps == 0u || l1 % 64u ||
        job.layers == 0u || job.start_addr % 64u || job.laps_addr % 64u || job.census_addr % 64u ||
        job.experts_turn > job.turns || !gated || (plans && layout.tiles * ups > job.tiles) ||
        (plans && ((job.rows == 0u && !paired) || sorted + 2u * bulk > end || layout.tiles > job.tiles)) ||
        (job.chunk_laps && (!job.post_addr || job.layers + job.ring_laps > job.chunk_laps)) ||
        (job.ring_laps && !job.chunk_laps)) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    for (uint32_t id = npf_read_id; id <= npf_ready_id; ++id) {
        noc_clear_outstanding(NOC0_BASE, id);
    }
    const NpfPlanWork work{plan, counts, next, chunks, sorted, plans ? (end - sorted) / route_bytes : 0u};
    NpfPlanLines lines{job.work_addr};
    uint32_t spent[4] = {}, from = 0;
    const auto lap = [&](uint32_t part) {
        const uint32_t now = wall_clock();
        spent[part] += now - from;
        from = now;
    };
    // No turn before every tile's first entry is laid: a tile's loads would land on what a tile of the turn
    // posts it.
    for (uint32_t t = 0; t < job.tiles; ++t) {
        while (poll_word(uint32_t(&done[t * 16u + 4u])) == 0u) {
        }
    }
    while (job.start_addr && poll_word(job.start_addr) == 0u) {
    }
    const uint32_t begin = wall_clock();
    // The laps a chunk holds: lap l is of its layer l % them.
    const uint32_t chunk_laps = job.chunk_laps ? job.chunk_laps : job.layers;
    // The run's lap of the turn: the lap after the last given, which a post that names its laps moves on. Then
    // the laps left of the post taken, the posts taken, and the seeks with the longest one's cycles.
    uint32_t pass = 0, left = 0, taken = 0, seeks = 0, longest_seek = 0, width = 0;
    uint32_t pace = 0;
    // The lists read again for a mark that came before them: how many, the longest wait (cycles' words 7 and 8).
    cycles[7] = 0u;
    cycles[8] = 0u;
    const uint32_t stop_addr = job.post_addr + 4u * (TT_NPF_POST_STOP_WORD - TT_NPF_POST_COUNT_WORD);
    // Waits for the host's count of posts to pass `posts`: false at its stop.
    const auto posted = [&](uint32_t posts) {
        bool stopped = false;
        while (!stopped && poll_word(job.post_addr) <= posts) {
            stopped = poll_word(stop_addr) != 0u;
        }
        return !stopped;
    };
    // Takes the laps of the post that is there (TT_NPF_POST_FIRST_WORD), `given` the last turn given: false, with
    // why in the cycles' words, unless they are one chunk's among its layers and ring laps from the lap after the
    // last given on. Where they do not go on from that lap every tile is given their first and has answered it (a
    // seek).
    const auto take_post = [&](uint32_t given) {
        const uint32_t named = poll_word(job.post_addr + 4u * (TT_NPF_POST_FIRST_WORD - TT_NPF_POST_COUNT_WORD));
        const uint32_t count = poll_word(job.post_addr + 4u * (TT_NPF_POST_LAPS_WORD - TT_NPF_POST_COUNT_WORD));
        if (job.dual) {
            pace = poll_word(job.post_addr + 4u * (TT_NPF_POST_PACE_WORD - TT_NPF_POST_COUNT_WORD));
            if (pace > 3u) return false;
        }
        const uint32_t first = dsv41_post::lap(named);
        if (!dsv41_post::valid(pass, named, count, job.laps, chunk_laps, job.layers + job.ring_laps, job.dual)) {
            cycles[TT_NPF_PLAN_GAVE_UP_WORD] = TT_NPF_PLAN_GAVE_UP_POST;
            cycles[TT_NPF_PLAN_GAVE_UP_WORD + 1u] = pass;
            cycles[TT_NPF_PLAN_GAVE_UP_WORD + 2u] = first;
            return false;
        }
        const bool seek = named != (pass | width);
        width = named & dsv41_post::narrow;
        const uint32_t asked = wall_clock();
        for (uint32_t t = 0; seek && t < job.tiles; ++t) {
            lines.go(coords[t], TT_NPF_PROGRAM_GO_ADDR, given, 0u, named);
        }
        for (uint32_t t = 0; seek && t < job.tiles; ++t) {
            while (done[t * 16u + 5u] != dsv41_post::ready(named)) {
            }
        }
        const uint32_t sought = seek ? wall_clock() - asked : 0u;
        seeks += seek ? 1u : 0u;
        longest_seek = sought > longest_seek ? sought : longest_seek;
        cycles[TT_NPF_PACER_SEEKS_WORD] = seeks;
        cycles[TT_NPF_PACER_SEEKS_WORD + 1u] = longest_seek;
        pass = first;
        left = count;
        ++taken;
        return true;
    };
    // Whether the lap to give has an expert stage: a chunk's laps past its layers' (ring_laps) have none.
    const auto staged = [&] { return pass % chunk_laps < job.layers; };
    for (uint32_t turn = 1; turn <= job.laps * job.turns; ++turn) {
        const uint32_t in_lap = (turn - 1u) % job.turns;
        // The turn's gates: every chip's mark of the lap, the late ones' after the turn's plan. A lap with no
        // expert stage waits at none from that stage's turn on.
        const auto gates = [&](bool late) {
            const uint32_t asked = wall_clock();
            const uint32_t gated_turns = staged() ? job.turns + 1u : job.experts_turn;
            for (uint32_t g = 0; g < TT_NPF_PACER_GATES; ++g) {
                const volatile TtNpfPacerGate &gate = job.gate[g];
                const volatile uint32_t *marks = (const volatile uint32_t *)gate.marks_addr;
                const bool waited = gate.turn == in_lap + 1u && gate.turn < gated_turns && (gate.late != 0u) == late;
                const uint32_t lines = waited ? gate.lines : 0u;
                for (uint32_t i = 0; i < lines; ++i) {
                    while (poll_word(uint32_t(&marks[i * 16u])) < npf_cast_mark(pass)) {
                    }
                }
            }
            return wall_clock() - asked;
        };
        // A chunk's first turn waits for the host's post of the chunk, or for its stop; where the posts name their
        // laps, the first turn past a post's laps for the next post, whose laps it then takes.
        const bool by_chunk = job.post_addr && !job.chunk_laps && in_lap == 0u && pass % job.layers == 0u;
        const bool by_laps = job.chunk_laps && in_lap == 0u && left == 0u;
        const uint32_t asked = wall_clock();
        const bool stopped = (by_chunk && !posted(pass / job.layers)) || (by_laps && !posted(taken));
        for (uint32_t t = 0; stopped && t < job.tiles; ++t) {
            lines.go(coords[t], TT_NPF_PROGRAM_GO_ADDR, TT_NPF_GO_STOP, 0u);
        }
        if (stopped) {
            break;
        }
        if (by_laps && !take_post(turn - 1u)) {
            ep32_fail(TT_EP32_ERROR_JOB);
            return;
        }
        // The expert stage's turn: its units planned from the lap's routes, a tile's count in its go.
        const bool experts = plans && staged() && in_lap + 1u == job.experts_turn;
        uint32_t gate_wait = by_chunk || by_laps ? wall_clock() - asked : 0u;
        gate_wait += gates(false);
        from = wall_clock();
        const uint32_t planning = from;
        if (experts) {
            const volatile TtNpfStores &of = stores[pass % TT_NPF_STORE_PLACES];
            // The scratch reservation stays wide. Read the active program's exact
            // list stride and cut, including for remote chips in channel groups.
            const uint32_t active_rows = width ? 128u : job.rows;
            const uint32_t active_home = width ? 128u : home_rows;
            constexpr uint32_t short_cut = npf_pairs_most(128u) < TT_NPF_PAIRS_MAX ? npf_pairs_most(128u) : TT_NPF_PAIRS_MAX;
            const uint32_t active_cut = width ? short_cut : cut;
            const NpfPairsHeld pairs{space.at, width ? npf_pairs_slot_bytes(128u) : space.bytes, space.homes, space.addr};
            // The pairs the homes ask of this chip, a list each, its first part and then what its line says is
            // left of it: one not of this lap, or of more pairs than a home's rows have, gives the plan up.
            const uint32_t first_bytes = npf_pairs_part(0u, active_cut).lines * 64u;
            uint32_t odd = TT_EP32_CHIPS, odd_count = 0, odd_mark = 0;
            const auto first_parts = [&] {
                odd = TT_EP32_CHIPS;
                if (paired) {
                    pairs.read(of, local, [](uint32_t) { return 0u; }, [&](uint32_t) { return first_bytes; });
                }
                for (uint32_t left = pairs.homes; left; left &= left - 1u) {
                    const uint32_t s = uint32_t(__builtin_ctz(left));
                    const volatile uint32_t *list = pairs.list(s);
                    const bool bad = list[0] > npf_pairs_most(active_home) || list[1] != npf_cast_mark(pass);
                    if (odd == TT_EP32_CHIPS && bad) {
                        odd = s;
                        odd_count = list[0];
                        odd_mark = list[1];
                    }
                }
            };
            first_parts();
            // A list whose mark came before it (a race the gate should rule out): read again for up to
            // npf_pairs_late cycles; one that comes is counted in the cycles' words 7 and 8 (how many, the longest
            // wait), and only one that never comes gives the plan up.
            if (paired && odd != TT_EP32_CHIPS) {
                constexpr uint32_t npf_pairs_late = 20000000u;
                const uint32_t late_from = wall_clock();
                while (odd != TT_EP32_CHIPS && wall_clock() - late_from < npf_pairs_late) {
                    first_parts();
                }
                if (odd == TT_EP32_CHIPS) {
                    const uint32_t waited_late = wall_clock() - late_from;
                    cycles[7] += 1u;
                    cycles[8] = waited_late > cycles[8] ? waited_late : cycles[8];
                }
            }
            // A list given up for: its line's count and mark as read, and the lap's mark, in the packed words (a
            // given-up run never writes those), so the host can tell a list past its rows from one not the lap's.
            if (odd != TT_EP32_CHIPS) {
                cycles[TT_NPF_PLAN_PACKED_WORD] = odd_count;
                cycles[TT_NPF_PLAN_PACKED_WORD + 1u] = odd_mark;
                cycles[TT_NPF_PLAN_PACKED_WORD + 2u] = npf_cast_mark(pass);
            }
            if (paired && odd == TT_EP32_CHIPS) {
                pairs.read(
                    of, local, [&](uint32_t) { return first_bytes; },
                    [&](uint32_t s) { return npf_pairs_bytes(pairs.list(s)[0]); });
            }
            // The shared expert's rows: a home's that count in the lap, as its own list's line has them.
            const bool home = paired && odd == TT_EP32_CHIPS && (job.homes >> job.chip & 1u);
            const volatile uint32_t *own = pairs.list(job.chip) + TT_NPF_PAIRS_COUNTED_WORD;
            const TtNpfCounted shared = home ? TtNpfCounted{own[0], own[1]} : TtNpfCounted{0u, active_rows};
            const bool taken = npf_plan_takes_shared(layout.chain_units, shared, active_rows, job.unit_parts != 0u);
            const NpfPlanGaveUp untaken{taken ? 0u : TT_NPF_PLAN_GAVE_UP_COUNTED, shared.first};
            const NpfPlanGaveUp refused =
                odd != TT_EP32_CHIPS ? NpfPlanGaveUp{TT_NPF_PLAN_GAVE_UP_PAIRS, odd} : untaken;
            const NpfPlanGaveUp gave =
                refused.why
                    ? refused
                    : npf_plan_stream(
                          work, layout,
                          (const volatile TtNpfExpert *)job.experts_addr + pass % chunk_laps * TT_NPF_EXPERT_PLACES, of,
                          lines, shared, active_rows, layout.lists_addr, layout.list_addr,
                          [&](auto &&each) {
                              if (paired) {
                                  pairs.scan(each);
                                  return;
                              }
                              npf_plan_scan(of, of.routes_addr, local, TtNpfCounted{0u, active_rows}, chunks,
                                            [&](uint32_t row, const volatile TtNpfRoutes &line) {
                                                npf_routes_pairs(row, line, each);
                                            });
                          },
                          [&](uint32_t row) { return shared.first + row; }, lap,
                          NpfPlanParts{job.unit_parts, coords});
            if (gave.why) {
                cycles[TT_NPF_PLAN_GAVE_UP_WORD] = gave.why;
                cycles[TT_NPF_PLAN_GAVE_UP_WORD + 1u] = pass;
                cycles[TT_NPF_PLAN_GAVE_UP_WORD + 2u] = gave.what;
                ep32_fail(TT_EP32_ERROR_JOB);
                return;
            }
            if (job.census_addr) {
                npf_census((volatile uint32_t *)job.census_addr +
                               (turn - 1u) / job.turns % TT_NPF_PACER_KEPT_LAPS * TT_NPF_CENSUS_WORDS,
                           counts);
            }
            const uint32_t of_plan[3] = {plan.rounds, plan.chains, plan.round_first[1]};
            for (uint32_t i = 0; i < 3u; ++i) {
                packed[i] = of_plan[i] > packed[i] ? of_plan[i] : packed[i];
            }
        }
        const uint32_t planned = wall_clock() - planning;
        gate_wait += gates(true);
        const uint32_t given = wall_clock();
        const bool down_turn = plans && staged() && job.unit_parts && in_lap == job.experts_turn;
        uint32_t carried = 0;
        if ((pace & 1u) && !experts && !down_turn) {
            lines.all(coords, job.tiles, turn, pass | width);
        } else for (uint32_t t = 0; t < job.tiles; ++t) {
            const bool units = plans && t / ups < layout.tiles && (experts || (down_turn && t % ups < downs));
            const uint32_t count = units ? plan.tile_units[t / ups] : 0u;
            lines.go(coords[t], TT_NPF_PROGRAM_GO_ADDR, turn, count, pass | width);
            carried += t % ups == 0u ? count : 0u;
        }
        uint32_t longest = 0, sum = 0, waited = 0, loaded = 0;
        volatile uint32_t *line = times + in_lap * 16u;
        // Preserve the full barrier and the per-lap clocks. Skip only
        // optional worker statistics, clearing the previous parts.
        if (pace & 2u) {
            for (uint32_t t = 0; t < job.tiles; ++t) {
                while (done[t * 16u] < turn) {
                }
            }
            for (uint32_t w = 8u; w < 16u; ++w) line[w] = 0u;
        } else for (uint32_t t = 0; t < job.tiles; ++t) {
            const volatile uint32_t *answer = done + t * 16u;
            while (answer[0] < turn) {
            }
            // The longest job's account of its time (TtNpfProgramEntry's cycles_addr).
            for (uint32_t w = 8; answer[1] > longest && w < 16u; ++w) {
                line[w] = answer[w];
            }
            longest = answer[1] > longest ? answer[1] : longest;
            sum += answer[1];
            waited = answer[2] > waited ? answer[2] : waited;
            loaded = answer[3] > loaded ? answer[3] : loaded;
        }
        line[0] = given - begin;
        line[1] = wall_clock() - begin;
        line[2] = longest;
        line[3] = sum;
        line[4] = waited;
        line[5] = loaded;
        line[6] = planned;
        line[7] = gate_wait;
        if (job.laps_addr) {
            volatile uint32_t *kept =
                (volatile uint32_t *)job.laps_addr + (turn - 1u) % (TT_NPF_PACER_KEPT_LAPS * job.turns) * 4u;
            kept[0] = line[0];
            kept[1] = line[1];
            kept[2] = carried;
            kept[3] = experts ? plan.chains | plan.rounds << 16u : 0u;
        }
        const uint32_t lap_ends = in_lap + 1u == job.turns ? 1u : 0u;
        // Every tile has answered turn, including for skipped table laps
        // whose seeks do not advance the count. Publish once per lap.
        if (lap_ends && job.post_addr) {
            cycles[TT_NPF_PACER_COMPLETED_WORD] = turn;
            settle(uint32_t(&cycles[TT_NPF_PACER_COMPLETED_WORD]));
        }
        pass += lap_ends;
        left -= left ? lap_ends : 0u;
    }
    noc_wait_accepted(NOC0_BASE, NOC_WRITE_BUF);
    (void)npf_wait_id(NOC0_BASE, npf_relay_id);
    cycles[0] = wall_clock() - begin;
    for (uint32_t part = 0; part < 4u; ++part) {
        cycles[1u + part] = spent[part];
    }
    for (uint32_t i = 0; i < 3u; ++i) {
        cycles[TT_NPF_PLAN_PACKED_WORD + i] = packed[i];
    }
}

static bool npf_run(uint32_t kind, const volatile uint32_t *job) {
    if (kind == TT_EP32_KIND_NPF_PROGRAM) {
        npf_program(*(const volatile TtNpfProgramJob *)job);
        return true;
    }
    if (kind == TT_EP32_KIND_NPF_PACER) {
        npf_pacer(*(const volatile TtNpfPacerJob *)job);
        return true;
    }
    if (kind == TT_EP32_KIND_NPF_CAST) {
        npf_cast(*(const volatile TtNpfCastJob *)job);
        return true;
    }
    if (kind == TT_EP32_KIND_NPF_CAST_PLAN) {
        npf_cast_plan(*(const volatile TtNpfCastPlanJob *)job);
        return true;
    }
    if (kind == TT_EP32_KIND_NPF_Q) {
        npf_q(*(const volatile TtNpfQJob *)job);
        return true;
    }
    if (kind == TT_EP32_KIND_NPF_CORE) {
        npf_core(*(const volatile TtNpfCoreJob *)job);
        return true;
    }
    if (kind == TT_EP32_KIND_NPF_OA) {
        npf_oa(*(const volatile TtNpfDenseJob *)job);
        return true;
    }
    if (kind == TT_EP32_KIND_NPF_OB) {
        npf_columns<false>(*(const volatile TtNpfDenseJob *)job);
        return true;
    }
    if (kind == TT_EP32_KIND_NPF_WKV) {
        npf_columns<true>(*(const volatile TtNpfDenseJob *)job);
        return true;
    }
    if (kind == TT_EP32_KIND_NPF_HOP) {
        npf_hop(*(const volatile TtNpfHopJob *)job);
        return true;
    }
    if (kind == TT_EP32_KIND_NPF_COMPRESS) {
        npf_compress(*(const volatile TtNpfCompressJob *)job);
        return true;
    }
    if (kind == TT_EP32_KIND_NPF_EMBED) {
        npf_embed(*(const volatile TtNpfEmbedJob *)job);
        return true;
    }
    if ((kind == TT_EP32_KIND_NPF_SEND || kind == TT_EP32_KIND_NPF_LAND) &&
        ((const volatile TtNpfLinkJob *)job)->scan != TT_NPF_LINK_SCAN_NONE) {
        npf_scan_link(*(const volatile TtNpfLinkJob *)job);
        return true;
    }
    if (kind == TT_EP32_KIND_NPF_SEND) {
        npf_send(*(const volatile TtNpfLinkJob *)job);
        return true;
    }
    if (kind == TT_EP32_KIND_NPF_LAND) {
        npf_land(*(const volatile TtNpfLinkJob *)job);
        return true;
    }
    if (kind == TT_EP32_KIND_NPF_SCAN) {
        npf_scan(*(const volatile TtNpfScanJob *)job);
        return true;
    }
    if (kind == TT_EP32_KIND_NPF_LOOKUP) {
        npf_lookup(*(const volatile TtNpfLookupJob *)job);
        return true;
    }
    if (kind == TT_EP32_KIND_NPF_HEAD) {
        npf_head(*(const volatile TtNpfHeadJob *)job);
        return true;
    }
    if (kind == TT_EP32_KIND_NPF_HALVES) {
        npf_halves(*(const volatile TtNpfHalvesJob *)job);
        return true;
    }
    if (kind == TT_EP32_KIND_NPF_PULL) {
        npf_pull(*(const volatile TtNpfPullJob *)job);
        return true;
    }
    if (kind == TT_EP32_KIND_NPF_UNITS) {
        npf_units(*(const volatile TtNpfUnitsJob *)job);
        return true;
    }
    if (kind == TT_EP32_KIND_NPF_SUMS) {
        npf_sums(*(const volatile TtNpfSumsJob *)job);
        return true;
    }
    if (kind == TT_EP32_KIND_NPF_PLAN) {
        npf_plan(*(const volatile TtNpfPlanJob *)job);
        return true;
    }
    if (kind == TT_EP32_KIND_NPF_SCAN_PLAN) {
        npf_scan_plan(*(const volatile TtNpfPlanJob *)job);
        return true;
    }
    if (kind == TT_EP32_KIND_NPF_ROUTER) {
        npf_router(*(const volatile TtNpfRouterJob *)job);
        return true;
    }
    if (kind == TT_EP32_KIND_NPF_MERGE) {
        npf_merge(*(const volatile TtNpfMergeJob *)job);
        return true;
    }
    if (kind == TT_EP32_KIND_NPF_SITE) {
        npf_site(*(const volatile TtNpfSiteJob *)job);
        return true;
    }
    if (kind == TT_EP32_KIND_NPF_MIX) {
        npf_mix(*(const volatile TtNpfMixJob *)job);
        return true;
    }
    return npf_tower_run(kind, job);
}

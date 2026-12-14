// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Next prefill's dense attention units (npf.h, TtNpfQJob): the tree's column matmul (shared_matmul's, dsv41_fw.cpp)
// over rows a tile holds, its weights a stream of banks. Included by npf_fw.cpp.

#include "npf/npf_engram.h"

// NoC 0 transaction ids past an expert unit's: a unit's rows in, and its rows' entries and last lines out.
constexpr uint32_t npf_gather_id = 7u, npf_row_id = 8u;
// The reads of a tile's banks, a bank's by its place among those under way.
constexpr uint32_t npf_bank_ids[4] = {npf_read_id, npf_read_id + 1u, 9u, 10u};
constexpr uint32_t npf_last_id = 10u;

// A unit's weight banks through a ring of `ahead` + 2 slots, bank b (counted on over the units and passes) in slot
// b modulo them: read from DRAM `ahead` banks ahead, or landed by the chain's feeder as this tile posts room for
// them, and sent on to its follower as that posts its own (TtNpfUnitCounts, an expert unit's protocol). A slot more
// than the banks under way and the one the matmul takes: a matmul runs over several banks, so a bank's last UNPACRs
// may still read its slot while the one after it is issued.
struct NpfBanks {
    uint32_t local, relay_local, ring, slot_bytes, ahead, post, coord;
    uint32_t from_coord, from_counts, to_coord, to_counts;
    const volatile TtNpfUnitCounts *counts;
    bool fed, feeds, landed_due;
    uint32_t bank, next_src, waited, waited_follower;
    NpfRun relay, read;

    uint32_t slot(uint32_t b) const {
        return ring + b % (ahead + 2u) * slot_bytes;
    }
    uint32_t id(uint32_t b) const {
        return npf_bank_ids[b % (ahead + 1u)];
    }
    // A tile not fed reads bank `b`, `bytes` at `src` of its endpoint.
    void fetch(uint32_t b, uint32_t src, uint32_t bytes) {
        mvmul_read_strip(DramRef{coord, src}, 0u, bytes, slot(b), id(b));
    }
    // Waits for bank `b` (`bytes`) whole in its slot, then gives a bank room: of a fed tile the one after it, if
    // one `follows`; of a tile not fed the bank `ahead` after it, `next_bytes` at `src` of the endpoint, none for
    // no bank.
    void take(uint32_t b, uint32_t bytes, bool follows, uint32_t src, uint32_t next_bytes) {
        const uint32_t from = wall_clock();
        if (!fed) {
            noc_wait_accepted(NOC0_BASE, NOC_READ_BUF);
        }
        while (fed ? counts->landed <= b : !noc_idle(NOC0_BASE, id(b))) {
        }
        if (fed && follows) {
            (void)npf_wait_id(NOC0_BASE, npf_ready_id);
            *(volatile uint32_t *)(post + npf_ready_at) = b + 2u;
            noc_write_ordered(NOC0_BASE, local, from_coord, from_counts + npf_ready_at, post + npf_ready_at, 4u,
                              npf_ready_id);
        }
        waited += wall_clock() - from;
        bank = b;
        next_src = src;
        relay = NpfRun{0u, feeds ? bytes : 0u};
        read = NpfRun{0u, fed ? 0u : next_bytes};
        landed_due = feeds;
    }
    // Issues the bank's NoC requests whose command buffers are free: one of the reads of the bank it gave room, and a
    // piece of this bank on to the follower once it has room, or its landed count. Whether any is left.
    bool step() {
        if (read.pending() && noc_accepted(NOC0_BASE, NOC_READ_BUF)) {
            const uint32_t done = read.done;
            noc_read(NOC0_BASE, local, coord, next_src + done, slot(bank + ahead) + done, read.next(),
                     id(bank + ahead));
        }
        const bool write_free = landed_due && counts->ready > bank && noc_accepted(npf_relay_noc, NOC_WRITE_BUF);
        if (write_free && relay.pending()) {
            const uint32_t at = slot(bank) + relay.done;
            noc_write_ordered(npf_relay_noc, relay_local, to_coord, at, at, relay.next(), npf_relay_id);
        } else if (write_free) {
            *(volatile uint32_t *)(post + npf_landed_at) = bank + 1u;
            noc_write_ordered(npf_relay_noc, relay_local, to_coord, to_counts + npf_landed_at, post + npf_landed_at, 4u,
                              npf_relay_id);
            landed_due = false;
        }
        return landed_due || read.pending();
    }
    // The bank's requests all issued, and the follower's copy whole.
    void done() {
        const uint32_t from = wall_clock();
        while (step()) {
        }
        if (feeds) {
            (void)npf_wait_id(npf_relay_noc, npf_relay_id);
        }
        waited_follower += wall_clock() - from;
    }
};

// `banks` as the job `job` gives its tile's chain (TtNpfQJob's fields), the ring at `ring` of `ahead` + 2 slots of
// `slot_bytes`, and its first banks under way: the first `ahead` of its `end` read (bank b's `bytes(b)` at `src(b)`
// of the job's endpoint), or room for two posted to its feeder.
template<typename Job, typename Src, typename Bytes>
static void npf_banks_begin(NpfBanks &banks, const volatile Job &job, uint32_t ring, uint32_t slot_bytes,
                            uint32_t ahead, Src &&src, Bytes &&bytes, uint32_t end,
                            uint32_t links = TT_NPF_UNIT_FED | TT_NPF_UNIT_FEEDS) {
    banks.local = noc_local_coord(NOC0_BASE);
    banks.relay_local = noc_local_coord(npf_relay_noc);
    banks.ring = ring;
    banks.slot_bytes = slot_bytes;
    banks.ahead = ahead;
    banks.post = job.counts_addr + uint32_t(sizeof(TtNpfUnitCounts));
    banks.coord = job.weights_coord;
    banks.from_coord = job.from_coord;
    banks.from_counts = job.from_counts;
    banks.to_coord = job.to_coord;
    banks.to_counts = job.to_counts;
    banks.counts = (const volatile TtNpfUnitCounts *)job.counts_addr;
    banks.fed = job.chain & links & TT_NPF_UNIT_FED;
    banks.feeds = job.chain & links & TT_NPF_UNIT_FEEDS;
    banks.waited = 0u;
    banks.waited_follower = 0u;
    for (uint32_t b = 0; !banks.fed && b < ahead && b < end; ++b) {
        banks.fetch(b, src(b), bytes(b));
    }
    if (!banks.fed) {
        return;
    }
    *(volatile uint32_t *)(banks.post + npf_ready_at) = 2u;
    noc_write_ordered(NOC0_BASE, banks.local, banks.from_coord, banks.from_counts + npf_ready_at,
                      banks.post + npf_ready_at, 4u, npf_ready_id);
}

// A bank of a column matmul under way (shared_math_begin's): its `sections` sections of `section` K chunks at `w`
// (w_bytes each) against x's at `x` (x_bytes each), `blocks` blocks; step() every npf_step_k_tiles K chunks.
template<typename Step>
static void npf_bank_sections(uint32_t w, uint32_t w_bytes, uint32_t x, uint32_t x_bytes, uint32_t sections,
                              uint32_t section, uint32_t blocks, Step &&step) {
    for (uint32_t s = 0; s < sections; ++s) {
        matmul_next_section(w + s * w_bytes);
        matmul_next_b_section(x + s * x_bytes);
        for (uint32_t k = 0; k < section; ++k) {
            matmul_unpack_a();
            for (uint32_t b = 0; b < blocks; ++b) {
                TTI_UNPACR(1u, 4u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
            }
            if (k % npf_step_k_tiles == npf_step_k_tiles - 1u) {
                step();
            }
        }
    }
}

// The first `chunks` tiles' columns of `rows` rows from Dst as BFP8 into an x section: their exponents to `exps` and
// their datums to `datums`, where the section's exponents end (a run of exponents that long, whole 16 B); the packer
// back to FP32 Dst words.
static void npf_pack_into_section(uint32_t rows, uint32_t exps, uint32_t datums, uint32_t chunks) {
    math_pack_config(DataFormat::BFP8, DataFormat::BFP8, DataFormat::BF16, true);
    pack_bfp8_config(chunks * rows * TT_MVMUL_TILE_DIM);
    cfg(68, (datums - exps) / 16u << 16);
    pack_source_y_stride(32u);
    TTI_STALLWAIT(STALL_PACK, WAIT_FPU | WAIT_SFPU);
    set_base_cfg(L1Base::Pack, exps);
    for (uint32_t c = 0; c + 1u < chunks; ++c) {
        pack_dst_quads_open(c * TT_DSV41_SHARED_TILE_ROWS, rows);
    }
    pack_dst_quads((chunks - 1u) * TT_DSV41_SHARED_TILE_ROWS, rows);
    wait_tensix(WAIT_PACK);
    pack_source_y_stride(0u);
    math_pack_config(DataFormat::BFP8, DataFormat::BFP8, DataFormat::FP32, true);
    pack_config(true, true, false);
}

static void npf_q(const volatile TtNpfQJob &job) {
    constexpr uint32_t rows = TT_NPF_UNIT_ROWS, blocks = rows / TT_MVMUL_TILE_DIM, places = TT_DSV41_BLOCK_CHIPS;
    constexpr uint32_t q_a_jobs = TT_DSV41_QKV_Q_A_JOBS, jobs = TT_NPF_Q_FRONT_JOBS, tiles = TT_DSV41_SHARED_TILES;
    constexpr uint32_t section = TT_NPF_Q_FRONT_SECTION_CHUNKS, compress_bytes = TT_DSV41_COMPRESS_ROW_BYTES;
    constexpr uint32_t x_bytes = dsv41_pf_unit_x_section_bytes(TT_DSV41_PF_UNIT_OUT_HIDDEN, blocks);
    constexpr uint32_t channels = TT_BH_DRAM_CHANNELS, endpoints = TT_BH_DRAM_ENDPOINTS;
    constexpr uint32_t kv_tiles = TT_DSV41_KV_CHUNKS, columns = npf_q_job_columns_bytes;
    constexpr uint32_t batch_exps = npf_rows_batch_tiles, batch_datums = batch_exps * TT_MVMUL_TILE_DIM;
    constexpr uint32_t heads = TT_DSV41_HEADS, piece = TT_NPF_Q_PIECE_BYTES, rope_chunk = TT_NPF_Q_ROPE_CHUNK;
    constexpr uint32_t batch_jobs = npf_rows_batch_tiles / tiles;
    static_assert(kv_tiles == tiles && places * kv_tiles == 2u * batch_exps &&
                  TT_NPF_KV_BLOCK_BYTES == 2u * (batch_exps + batch_datums) &&
                  TT_NPF_Q_B_CHUNK_JOBS % batch_jobs == 0u &&
                  heads == TT_NPF_Q_B_CHUNK_JOBS / batch_jobs * batch_exps && columns == tiles * rows * 32u &&
                  2u * columns == tiles * rows * 64u && 3u * rows <= TT_NPF_Q_WRITES &&
                  TT_DSV41_ATTN_Q_BYTES == TT_DSV41_ATTN_CHUNKS * piece);
    const uint32_t first = job.first, units = job.rows / rows, local = noc_local_coord(NOC0_BASE);
    const bool compress = job.compress != 0u;
    // The tile's parts of a unit (TtNpfQJob): places of the front, or chunks of q_b, with the first of which it
    // makes the rows' entries and scales; and its banks of the unit's stream.
    constexpr uint32_t q_chunks = TT_DSV41_ATTN_CHUNKS, chunk_banks = TT_NPF_Q_B_CHUNK_JOBS * TT_NPF_Q_B_JOB_BANKS;
    static_assert(TT_NPF_Q_STREAM_PARTS == places + q_chunks && TT_DSV41_INDEX_HEADS >= places &&
                  npf_q_kv_columns_bytes == places * columns && TT_NPF_Q_LORA_SECTION_BYTES % 64u == 0u);
    // A source layer's unit has parts past those: its compressor's, a batch of a job's places (half its rows'
    // block), and its indexer's dim chunks, the first of which makes the quads' head weights.
    constexpr uint32_t compress_at = TT_NPF_Q_STREAM_PARTS, index_at = compress_at + TT_NPF_Q_COMPRESS_PARTS;
    constexpr uint32_t job_batches = places / batch_jobs;
    constexpr uint32_t index_job_banks = places * TT_NPF_Q_B_JOB_BANKS;
    static_assert(index_at + TT_DSV41_INDEX_Q_JOBS == TT_NPF_Q_SOURCE_PARTS && places % batch_jobs == 0u &&
                  batch_jobs == TT_NPF_Q_COMPRESS_BATCH);
    const bool whole = job.parts == 0u, fronts = whole || job.part < places;
    const bool backs = whole || (!fronts && job.part < compress_at);
    const bool compresses = compress && (whole || (!fronts && !backs && job.part < index_at));
    const bool indexes = compress && (whole || job.part >= index_at);
    const bool enters = whole || job.part == places;
    const uint32_t place_first = whole ? 0u : job.part, place_end = whole ? places : fronts ? job.part + job.parts : 0u;
    const uint32_t chunk_first = whole || !backs ? 0u : job.part - places;
    const uint32_t chunk_end = whole ? q_chunks : backs ? chunk_first + job.parts : 0u;
    const uint32_t batch_first = whole || !compresses ? 0u : (job.part - compress_at) / batch_jobs;
    const uint32_t batch_end = !compresses ? 0u
                               : whole     ? TT_NPF_Q_COMPRESS_PARTS / batch_jobs
                                           : batch_first + job.parts / batch_jobs;
    const uint32_t dim_first = whole || !indexes ? 0u : job.part - index_at;
    const uint32_t dim_end = !indexes ? 0u : whole ? TT_DSV41_INDEX_Q_JOBS : dim_first + job.parts;
    const uint32_t first_bank = whole    ? 0u
                                : fronts ? place_first * jobs * TT_NPF_Q_FRONT_JOB_BANKS
                                : backs  ? npf_q_front_banks(compress) + chunk_first * chunk_banks
                                : compresses
                                    ? TT_NPF_Q_FRONT_BANKS + batch_first * batch_jobs * TT_NPF_Q_FRONT_JOB_BANKS
                                    : npf_q_front_banks(compress) + TT_NPF_Q_B_BANKS + dim_first * index_job_banks;
    const uint32_t unit_banks = whole        ? npf_q_unit_banks(compress)
                                : fronts     ? job.parts * jobs * TT_NPF_Q_FRONT_JOB_BANKS
                                : backs      ? job.parts * chunk_banks
                                : compresses ? job.parts * TT_NPF_Q_FRONT_JOB_BANKS
                                             : job.parts * index_job_banks;
    uint32_t at = job.work_addr;
    const auto take = [&](uint32_t bytes) {
        const uint32_t taken = at;
        at += bytes;
        return taken;
    };
    const uint32_t x = take(npf_q_x_bytes), held = take(rows * TT_NPF_ROW_BYTES);
    const uint32_t ring = take(TT_NPF_BANK_SLOTS * TT_NPF_Q_BANK_BYTES),
                   lora = take(places * TT_NPF_Q_LORA_SECTION_BYTES);
    const uint32_t save = take(rows * 64u), stage = take(rows * 64u), entries = take(rows * TT_NPF_ENTRY_BYTES);
    volatile uint32_t *tails = (volatile uint32_t *)take(rows * 64u);
    const uint32_t kv_total = take(256u);
    volatile uint32_t *index_w = (volatile uint32_t *)take(rows * TT_DSV41_INDEX_HEADS * 4u);
    NpfWrites writes{(NpfWrite *)take(TT_NPF_Q_WRITES * uint32_t(sizeof(NpfWrite))), local, 0u, 0u};
    const uint32_t squares = take(rows * 4u);
    volatile float *place_sums = (volatile float *)take(rows * 4u), *sums = (volatile float *)take(rows * 4u);
    volatile uint32_t *scales = (volatile uint32_t *)take(rows * 4u);
    const uint32_t segments = take(TT_NPF_SEGMENTS_BYTES);
    // The rows' place once their x is laid.
    uint32_t in_held = held;
    const auto take_held = [&](uint32_t bytes) {
        const uint32_t taken = in_held;
        in_held += bytes;
        return taken;
    };
    const uint32_t kv_columns = take_held(npf_q_kv_columns_bytes), kv = take_held(rows * TT_NPF_KV_BLOCK_BYTES);
    const uint32_t batch = take_held(batch_jobs * columns), pieces = take_held(2u * rows * piece);
    const uint32_t rope_rows = take_held(rows * TT_NPF_ROPE_BYTES), rope = take_held(rows * TT_NPF_ROPE_BYTES);
    const uint32_t words = take_held(2u * columns);
    const uint32_t compress_columns = pieces, compressed = pieces + rows * piece;
    // A source layer's quads' scan operands, where the pieces were: an index job's pieces, two dim chunks of the
    // quads' spans, and the quads' weights.
    constexpr uint32_t quad = TT_DSV41_MIN_USER_ROWS, quads = rows / quad, pairs = TT_DSV41_SCAN_PAIRS;
    constexpr uint32_t index_piece = dsv41_index_piece_bytes(quad), w_bytes = 2u * TT_DSV41_SCAN_W_SPAN_BYTES;
    constexpr uint32_t place_pairs = dsv41_index_chip_pairs(quad), index_jobs = TT_DSV41_INDEX_Q_JOBS;
    static_assert(dsv41_index_piece_datums_at(quad) == place_pairs && 2u * pairs == places * place_pairs &&
                  index_jobs == TT_DSV41_INDEX_CHUNKS && quad == TT_NPF_SCAN_ROWS &&
                  TT_NPF_SCAN_Q_BYTES == 2u * TT_DSV41_SCAN_SPAN_BYTES + w_bytes);
    const uint32_t index_pieces = pieces, index_spans = pieces + npf_q_index_pieces_bytes;
    const uint32_t index_weights = index_spans + 2u * npf_q_index_chunk_bytes;
    const bool planned = job.go_addr != 0u;
    const uint32_t passes = planned ? job.passes : 1u, banks_end = passes * units * unit_banks;
    const uint32_t l1 =
        job.stores_addr | job.norm_addr | job.kv_norm_addr | job.counts_addr | job.work_addr | job.go_addr;
    if (units == 0u || job.rows % rows || first % rows || l1 % 64u || job.weights_addr % 64u ||
        at - job.work_addr != npf_q_work_bytes || in_held - held != npf_q_held_bytes ||
        kv != job.work_addr + npf_q_kv_at || lora != job.work_addr + npf_q_lora_at ||
        uint32_t(scales) != job.work_addr + npf_q_scales_at || (planned && job.passes == 0u) ||
        (!whole && !npf_q_parts_ok(job.part, job.parts, compress))) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    const volatile TtNpfGo &go = *(const volatile TtNpfGo *)job.go_addr;
    for (uint32_t id = npf_read_id; id <= npf_last_id; ++id) {
        noc_clear_outstanding(NOC0_BASE, id);
    }
    noc_clear_outstanding(npf_relay_noc, npf_relay_id);
    NpfBanks banks;
    uint32_t bank = 0;
    const auto bank_bytes = [&](uint32_t b) { return npf_q_bank_bytes(first_bank + b % unit_banks, compress); };
    const auto bank_src = [&](uint32_t b) {
        return job.weights_addr + npf_q_bank_at(first_bank + b % unit_banks, compress);
    };
    const auto take_bank = [&] {
        const uint32_t ahead = bank + TT_NPF_BANK_SLOTS - 2u;
        banks.take(bank, bank_bytes(bank), bank + 1u < banks_end, bank_src(ahead),
                   ahead < banks_end ? bank_bytes(ahead) : 0u);
    };
    const auto step = [&] {
        banks.step();
        writes.pump();
    };
    uint32_t gathered = 0, front = 0, entered = 0, q_b_math = 0, q_b_outs = 0, waited_writes = 0, waited_go = 0;
    uint32_t indexed = 0;
    const uint32_t begin = wall_clock();
    trisc_start(1u, dsv41_math_start);
    npf_banks_begin(banks, job, ring, TT_NPF_Q_BANK_BYTES, TT_NPF_BANK_SLOTS - 2u, bank_src, bank_bytes, banks_end);
    for (uint32_t pass = 0; pass < passes; ++pass) {
        const uint32_t asked = wall_clock();
        while (planned && go.pass < pass + 1u) {
        }
        waited_go += wall_clock() - asked;
        const volatile TtNpfStores &stores = npf_stores(job.stores_addr, planned, pass);
        npf_segments_read(stores, segments, npf_gather_id);
        // The rows' x: the stores' place, or the one the pass's segments' first line names.
        const uint32_t x_in = stores.x_addr ? stores.x_addr
                                            : ((const volatile uint32_t *)segments)[TT_NPF_SEGMENTS_ROWS_IN_WORD];
        for (uint32_t u = 0; u < units; ++u) {
            const uint32_t unit_row = first + u * rows;
            uint32_t lap = wall_clock();
            const auto took = [&](uint32_t &part) {
                const uint32_t now = wall_clock();
                part += now - lap;
                lap = now;
            };
            // The unit's parts in DRAM (TT_NPF_Q_PARTS_BYTES): `bytes` of them from `at`, to or from `l1`.
            const uint32_t unit = unit_row / rows, parts_coord_at = unit % channels;
            const uint32_t parts_addr = stores.q_parts_addr + unit / channels * TT_NPF_Q_PARTS_BYTES;
            const auto parts_out = [&](uint32_t at, uint32_t l1, uint32_t bytes) {
                NpfRun run{0u, bytes};
                while (run.pending()) {
                    const uint32_t done = run.done;
                    npf_dram_write(local, stores.write[parts_coord_at], parts_addr + at + done, l1 + done, run.next(),
                                   npf_row_id);
                }
            };
            const auto parts_in = [&](uint32_t at, uint32_t l1, uint32_t bytes) {
                NpfRun run{0u, bytes};
                while (run.pending()) {
                    const uint32_t done = run.done;
                    noc_read(NOC0_BASE, local, stores.read[parts_coord_at][unit / channels % endpoints],
                             parts_addr + at + done, l1 + done, run.next(), npf_gather_id);
                }
            };
            // A part's places' squares are kept by place, where the rows' last lines go once they are summed.
            volatile float *part_sums = (volatile float *)tails;
            const bool columns_of_x = fronts || compresses;
            for (uint32_t r = 0; columns_of_x && r < rows; ++r) {
                const uint32_t row = unit_row + r, index = row / channels;
                noc_read(NOC0_BASE, local, stores.read[row % channels][index % endpoints],
                         x_in + index * TT_NPF_ROW_BYTES, held + r * TT_NPF_ROW_BYTES, TT_NPF_ROW_BYTES,
                         npf_gather_id);
            }
            if (columns_of_x) {
                npf_wait_reads(npf_gather_id);
                npf_spans(held, TT_NPF_ROW_BYTES, TT_DSV41_GATE_UP_K_TILES, x, rows);
            }
            // A q_b part's x is the places' q_a from the front's tiles, as an indexer's part's, and with the
            // entries their kv columns and their rows' squares.
            const bool of_lora = backs || indexes;
            if (!whole && of_lora) {
                parts_in(0u, lora, places * TT_NPF_Q_LORA_SECTION_BYTES);
            }
            if (!whole && enters) {
                parts_in(npf_q_parts_kv_at, kv_columns, npf_q_kv_columns_bytes);
                parts_in(npf_q_parts_squares_at, uint32_t(part_sums), places * rows * 4u);
                npf_wait_reads(npf_gather_id);
            }
            if (!whole && indexes && dim_first == 0u) {
                parts_in(npf_q_parts_index_w_at, uint32_t(index_w), npf_q_index_w_bytes);
            }
            if (of_lora && !npf_rope_read(stores, segments, unit_row, rows, rope_rows, npf_gather_id)) {
                trisc_stop(1u);
                ep32_fail(TT_EP32_ERROR_JOB);
                return;
            }
            took(gathered);
            // A column job over the rows' x, its banks the stream's next.
            const auto front_job = [&] {
                shared_begin(blocks, section);
                shared_math_begin(blocks, TT_DSV41_GATE_UP_K_TILES, 0u, 0u);
                for (uint32_t i = 0; i < TT_NPF_Q_FRONT_JOB_BANKS; ++i, ++bank) {
                    take_bank();
                    npf_bank_sections(banks.slot(bank), TT_NPF_Q_FRONT_BANK_BYTES, x + i * x_bytes, x_bytes, 1u,
                                      section, blocks, step);
                    banks.done();
                }
                pcbuf_wait_idle(1u);
            };
            for (uint32_t g = place_first * jobs; g < place_end * jobs; ++g) {
                const uint32_t p = g / jobs, j = g % jobs;
                front_job();
                if (j == q_a_jobs) {
                    shared_pack_y(rows, kv_columns + p * columns);
                    continue;
                }
                // The job's tiles into the place's section at their chunks, and its rows' squares onto the place's.
                const uint32_t chunks = dsv41_qkv_chunks(j), c = j * tiles;
                const uint32_t to = lora + p * TT_NPF_Q_LORA_SECTION_BYTES;
                shared_q_a_weigh(
                    rows, chunks,
                    Dsv41QAOut{job.norm_addr + (p * q_a_jobs + j) * TT_DSV41_Q_A_NORM_BYTES, save, squares, stage, 0u});
                npf_pack_into_section(rows, to + dsv41_section_exps_at(c, rows),
                                      to + dsv41_section_datums_at(TT_DSV41_Q_A_CHUNKS, c, rows), chunks);
                // A source layer's place's index head weights: the tile this job makes past its q_a's.
                if (compress && j == TT_DSV41_INDEX_W_JOB) {
                    pack_dst_rows(TT_DSV41_INDEX_W_TILE * TT_DSV41_SHARED_TILE_ROWS, rows, stage, 64u);
                    pack_source_y_stride(0u);
                    FENCE(); // The packer wrote behind the data cache.
                }
                for (uint32_t r = 0; compress && j == TT_DSV41_INDEX_W_JOB && r < rows; ++r) {
                    copy_words((void *)(index_w + (p * rows + r) * TT_DSV41_INDEX_CHIP_HEADS),
                               (const volatile void *)(stage + r * 64u), TT_DSV41_INDEX_CHIP_HEADS * 4u);
                }
                const volatile float *job_squares = (const volatile float *)squares;
                for (uint32_t r = 0; r < rows; ++r) {
                    place_sums[r] = j ? place_sums[r] + job_squares[r] : job_squares[r];
                }
                for (uint32_t r = 0; j + 1u == q_a_jobs && r < rows; ++r) {
                    sums[r] = p ? sums[r] + place_sums[r] : place_sums[r];
                }
                for (uint32_t r = 0; !whole && j + 1u == q_a_jobs && r < rows; ++r) {
                    part_sums[p * rows + r] = place_sums[r];
                }
            }
            // A front part's places to the unit's parts in DRAM, once the packer has laid the last columns.
            if (!whole && fronts) {
                wait_tensix(WAIT_PACK);
                FENCE();
                settle(uint32_t(part_sums) + place_end * rows * 4u - 4u);
                const uint32_t count = place_end - place_first;
                parts_out(place_first * TT_NPF_Q_LORA_SECTION_BYTES, lora + place_first * TT_NPF_Q_LORA_SECTION_BYTES,
                          count * TT_NPF_Q_LORA_SECTION_BYTES);
                parts_out(npf_q_parts_kv_at + place_first * columns, kv_columns + place_first * columns,
                          count * columns);
                parts_out(npf_q_parts_squares_at + place_first * rows * 4u,
                          uint32_t(part_sums) + place_first * rows * 4u, count * rows * 4u);
                if (compress) {
                    constexpr uint32_t place_w = npf_q_index_w_bytes / places;
                    settle(uint32_t(index_w) + place_end * place_w - 4u);
                    parts_out(npf_q_parts_index_w_at + place_first * place_w, uint32_t(index_w) + place_first * place_w,
                              count * place_w);
                }
                noc_wait_accepted(NOC0_BASE, NOC_WRITE_BUF);
                (void)npf_wait_id(NOC0_BASE, npf_row_id);
                took(front);
                continue;
            }
            // A q_b part's rows' squares from the places', added in the places' order.
            for (uint32_t n = 0; !whole && enters && n < places * rows; ++n) {
                const uint32_t p = n / rows, r = n % rows;
                sums[r] = p ? sums[r] + part_sums[n] : part_sums[n];
            }
            // The rows' kv from the kv jobs' columns: 16 chunks a batch, a row's exponents then its datums.
            for (uint32_t half = 0; enters && half < 2u; ++half) {
                npf_rows_bfp8(kv_columns + half * batch_jobs * columns, kv + half * batch_exps,
                              2u * batch_exps + half * (batch_datums - batch_exps), TT_NPF_KV_BLOCK_BYTES, rows);
            }
            // A source layer's rows' compressor blocks, as their kv: the kv job's columns, then the gate's, a batch
            // of places at a time. Where batch `b`'s exponents and datums lie in a row's blocks.
            const auto batch_exps_at = [&](uint32_t b) {
                return b / job_batches * TT_NPF_KV_BLOCK_BYTES + b % job_batches * batch_exps;
            };
            const auto batch_gap = [&](uint32_t b) {
                return job_batches * batch_exps + b % job_batches * (batch_datums - batch_exps);
            };
            for (uint32_t b = batch_first; b < batch_end; ++b) {
                for (uint32_t i = 0; i < batch_jobs; ++i) {
                    front_job();
                    shared_pack_y(rows, compress_columns + i * columns);
                }
                npf_rows_bfp8(compress_columns, compressed + batch_exps_at(b), batch_gap(b), compress_bytes, rows);
            }
            // A compressor's part's batches of the rows' blocks to DRAM, each run from its own offset of a line.
            for (uint32_t n = 0; !whole && n < (batch_end - batch_first) * rows; ++n) {
                const uint32_t b = batch_first + n / rows, row = unit_row + n % rows, index = row / channels;
                const uint32_t at = n % rows * compress_bytes + batch_exps_at(b);
                const uint32_t to = stores.compress_addr + index * compress_bytes + batch_exps_at(b);
                if (n % rows == 0u) {
                    wait_tensix(WAIT_PACK);
                    FENCE();
                    writes.drain();
                }
                writes.add(stores.write[row % channels], to, compressed + at, batch_exps, npf_row_id);
                writes.add(stores.write[row % channels], to + batch_gap(b), compressed + at + batch_gap(b),
                           batch_datums, npf_row_id);
            }
            took(front);
            if (!whole && compresses) {
                writes.drain();
                noc_wait_accepted(NOC0_BASE, NOC_WRITE_BUF);
                (void)npf_wait_id(NOC0_BASE, npf_row_id);
                took(waited_writes);
                continue;
            }
            // The rows' RoPE rows by chunk for q_b's last chunks, and each row's window entry and its q's last line
            // once the unit before's have left their places.
            npf_wait_reads(npf_gather_id);
            for (uint32_t k = 0; k < TT_DSV41_MERGE_ROPE_CHUNKS; ++k) {
                for (uint32_t r = 0; r < rows; ++r) {
                    copy_words((void *)(rope + (k * rows + r) * 64u),
                               (const volatile void *)(rope_rows + r * TT_NPF_ROPE_BYTES + k * 64u), 64u);
                }
            }
            writes.drain();
            noc_wait_accepted(NOC0_BASE, NOC_WRITE_BUF);
            (void)npf_wait_id(NOC0_BASE, npf_row_id);
            took(waited_writes);
            for (uint32_t r = 0; enters && r < rows; ++r) {
                const uint32_t row = unit_row + r, index = row / channels, coord = stores.write[row % channels];
                scales[r] = std::bit_cast<uint32_t>(std::bit_cast<float>(TT_DSV41_ATTN_SCALE_BITS) *
                                                    dsv41_inverse_rms(sums[r], TT_DSV41_Q_LORA));
                kv_entry_make<0u>(
                    KvEntryAt{DataFormat::BFP8, job.kv_norm_addr, kv + r * TT_NPF_KV_BLOCK_BYTES,
                              rope_rows + r * TT_NPF_ROPE_BYTES, kv_total},
                    entries + r * TT_NPF_ENTRY_BYTES,
                    [] {
                        PHYS_WR32(PC_BUF(1u), DSV41_MATH_KV_SQUARES);
                        pcbuf_wait_idle(1u);
                    },
                    [](float scale) {
                        PHYS_WR32(PC_BUF(1u), DSV41_MATH_KV_ENTRY);
                        PHYS_WR32(PC_BUF(1u), std::bit_cast<uint32_t>(scale));
                        pcbuf_wait_idle(1u);
                    });
                tails[r * 16u] = scales[r];
                for (uint32_t i = 1; i < 16u; ++i) {
                    tails[r * 16u + i] = 0u;
                }
                writes.add(coord, stores.entries_addr + index * TT_NPF_ENTRY_BYTES, entries + r * TT_NPF_ENTRY_BYTES,
                           TT_NPF_ENTRY_BYTES, npf_row_id);
                writes.add(coord, stores.q_addr + index * TT_NPF_Q_BYTES + TT_DSV41_ATTN_Q_BYTES,
                           uint32_t(tails) + r * 64u, 64u, npf_row_id);
                if (compresses) {
                    writes.add(coord, stores.compress_addr + index * compress_bytes, compressed + r * compress_bytes,
                               compress_bytes, npf_row_id);
                }
            }
            settle(uint32_t(tails) + rows * 64u - 4u);
            took(entered);
            for (uint32_t c = chunk_first; c < chunk_end; ++c) {
                const uint32_t staged = pieces + c % 2u * rows * piece;
                for (uint32_t i = 0; i < TT_NPF_Q_B_CHUNK_JOBS; ++i) {
                    shared_begin(blocks, TT_DSV41_Q_B_SECTION_CHUNKS);
                    shared_math_begin(blocks, TT_DSV41_Q_B_K_TILES, 0u, 0u);
                    for (uint32_t h = 0; h < TT_NPF_Q_B_JOB_BANKS; ++h, ++bank) {
                        take_bank();
                        npf_bank_sections(banks.slot(bank), TT_NPF_Q_B_SECTION_BYTES,
                                          lora + h * TT_NPF_Q_B_BANK_SECTIONS * TT_NPF_Q_LORA_SECTION_BYTES,
                                          TT_NPF_Q_LORA_SECTION_BYTES, TT_NPF_Q_B_BANK_SECTIONS,
                                          TT_DSV41_Q_B_SECTION_CHUNKS, blocks, step);
                        banks.done();
                    }
                    pcbuf_wait_idle(1u);
                    took(q_b_math);
                    if (c >= rope_chunk) {
                        shared_pack_words(rows, words);
                        shared_rope(rows, words, rope + (c - rope_chunk) * rows * 64u, 0u);
                        shared_unpack_words(rows, words);
                    }
                    shared_pack_y(rows, batch + i % batch_jobs * columns);
                    if (i % batch_jobs + 1u < batch_jobs) {
                        took(q_b_outs);
                        continue;
                    }
                    // A batch of jobs' heads into the rows' pieces of the chunk, free once the chunk two before has
                    // left them.
                    if (i < batch_jobs) {
                        took(q_b_outs);
                        noc_wait_accepted(NOC0_BASE, NOC_WRITE_BUF);
                        (void)npf_wait_id(NOC0_BASE, npf_write_id + c % 2u);
                        // The rows' compressor blocks, issued with chunk 0's pieces, lie where chunk 1's go.
                        if (compresses && c == 1u) {
                            (void)npf_wait_id(NOC0_BASE, npf_row_id);
                        }
                        took(waited_writes);
                    }
                    const uint32_t b = i / batch_jobs;
                    npf_rows_bfp8(batch, staged + b * batch_exps, heads + b * (batch_datums - batch_exps), piece, rows);
                    took(q_b_outs);
                }
                writes.drain();
                for (uint32_t r = 0; r < rows; ++r) {
                    const uint32_t row = unit_row + r, coord = stores.write[row % channels];
                    const uint32_t record = stores.q_addr + row / channels * TT_NPF_Q_BYTES;
                    writes.add(coord, record + c * heads, staged + r * piece, heads, npf_write_id + c % 2u);
                    writes.add(coord, record + TT_DSV41_ATTN_CHUNKS * heads + c * heads * TT_MVMUL_TILE_DIM,
                               staged + r * piece + heads, heads * TT_MVMUL_TILE_DIM, npf_write_id + c % 2u);
                }
                took(waited_writes);
            }
            // The last chunks' pieces leave the rows' place before the next unit's rows land there.
            writes.drain();
            noc_wait_accepted(NOC0_BASE, NOC_WRITE_BUF);
            (void)npf_wait_id(NOC0_BASE, npf_write_id);
            (void)npf_wait_id(NOC0_BASE, npf_write_id + 1u);
            took(waited_writes);
            if (!indexes) {
                continue;
            }
            // A source layer's quads' scan operands (TtNpfScanJob). Their head weights as the scan takes them: row
            // r's of its own pairs, BF16, zero elsewhere.
            const bool weighs = dim_first == 0u;
            for (uint32_t w = 0; weighs && w < quads * w_bytes / 4u; ++w) {
                ((volatile uint32_t *)index_weights)[w] = 0u;
            }
            for (uint32_t i = 0; weighs && i < rows * TT_DSV41_INDEX_HEADS; ++i) {
                const uint32_t r = i / TT_DSV41_INDEX_HEADS, h = i % TT_DSV41_INDEX_HEADS;
                const uint32_t p = h / TT_DSV41_INDEX_CHIP_HEADS, of_place = h % TT_DSV41_INDEX_CHIP_HEADS;
                volatile uint16_t *of_quad = (volatile uint16_t *)(index_weights + r / quad * w_bytes);
                of_quad[dsv41_index_w_at(quad, h, r % quad)] =
                    dsv41_bf16_rne(index_w[(p * rows + r) * TT_DSV41_INDEX_CHIP_HEADS + of_place]);
            }
            settle(index_weights + quads * w_bytes - 4u);
            const auto record_of = [&](uint32_t i) {
                return stores.scan_addr + (unit_row / quad + i) / channels * TT_NPF_SCAN_Q_BYTES;
            };
            const auto coord_of = [&](uint32_t i) { return stores.write[(unit_row / quad + i) % channels]; };
            for (uint32_t i = 0; weighs && i < quads; ++i) {
                writes.add(coord_of(i), record_of(i) + 2u * TT_DSV41_SCAN_SPAN_BYTES, index_weights + i * w_bytes,
                           w_bytes, npf_row_id);
            }
            // The indexer's q a dim chunk at a time: each place's job's pieces, a quad's a run of its span's pairs.
            for (uint32_t c = dim_first; c < dim_end; ++c) {
                const uint32_t staged = index_spans + c % 2u * npf_q_index_chunk_bytes;
                for (uint32_t p = 0; p < places; ++p) {
                    shared_begin(blocks, TT_DSV41_Q_B_SECTION_CHUNKS);
                    shared_math_begin(blocks, TT_DSV41_Q_B_K_TILES, 0u, 0u);
                    for (uint32_t h = 0; h < TT_NPF_Q_B_JOB_BANKS; ++h, ++bank) {
                        take_bank();
                        npf_bank_sections(banks.slot(bank), TT_NPF_Q_B_SECTION_BYTES,
                                          lora + h * TT_NPF_Q_B_BANK_SECTIONS * TT_NPF_Q_LORA_SECTION_BYTES,
                                          TT_NPF_Q_LORA_SECTION_BYTES, TT_NPF_Q_B_BANK_SECTIONS,
                                          TT_DSV41_Q_B_SECTION_CHUNKS, blocks, step);
                        banks.done();
                    }
                    pcbuf_wait_idle(1u);
                    if (c >= index_jobs / 2u) {
                        shared_pack_words(rows, words);
                        shared_rope(rows, words, rope + (c - index_jobs / 2u) * rows * 64u, 0u);
                        shared_unpack_words(rows, words);
                    }
                    shared_pack_index(rows, quad, index_pieces);
                    FENCE(); // The packer wrote behind the data cache.
                    // The chunk two before has left the spans' place.
                    if (p == 0u) {
                        noc_wait_accepted(NOC0_BASE, NOC_WRITE_BUF);
                        (void)npf_wait_id(NOC0_BASE, npf_write_id + c % 2u);
                    }
                    for (uint32_t i = 0; i < quads; ++i) {
                        const uint32_t from = index_pieces + i * index_piece;
                        const uint32_t to = staged + (2u * i + p * place_pairs / pairs) * npf_q_index_span_bytes;
                        const uint32_t pair = p * place_pairs % pairs;
                        copy_words((void *)(to + pair), (const volatile void *)from, place_pairs);
                        copy_words((void *)(to + pairs + pair * (TT_MVMUL_TILE_DIM / 2u)),
                                   (const volatile void *)(from + place_pairs), place_pairs * (TT_MVMUL_TILE_DIM / 2u));
                    }
                }
                settle(staged + npf_q_index_chunk_bytes - 4u);
                writes.drain();
                for (uint32_t i = 0; i < 2u * quads; ++i) {
                    const uint32_t from = staged + i * npf_q_index_span_bytes;
                    const uint32_t span = record_of(i / 2u) + i % 2u * TT_DSV41_SCAN_SPAN_BYTES;
                    writes.add(coord_of(i / 2u), span + c * pairs, from, pairs, npf_write_id + c % 2u);
                    writes.add(coord_of(i / 2u), span + index_jobs * pairs + c * pairs * (TT_MVMUL_TILE_DIM / 2u),
                               from + pairs, pairs * (TT_MVMUL_TILE_DIM / 2u), npf_write_id + c % 2u);
                }
            }
            took(indexed);
            writes.drain();
            noc_wait_accepted(NOC0_BASE, NOC_WRITE_BUF);
            (void)npf_wait_id(NOC0_BASE, npf_write_id);
            (void)npf_wait_id(NOC0_BASE, npf_write_id + 1u);
            (void)npf_wait_id(NOC0_BASE, npf_row_id);
            took(waited_writes);
        }
        if (planned) {
            npf_answer(job.go_addr, pass, job.done_coord, job.done_addr);
        }
    }
    trisc_stop(1u);
    cfg(120u, uint32_t(DataFormat::BF16));
    hc_dots_end();
    volatile uint32_t *cycles = (volatile uint32_t *)job.cycles_addr;
    cycles[0] = wall_clock() - begin;
    cycles[1] = banks.waited + banks.waited_follower;
    cycles[2] = gathered;
    cycles[3] = front;
    cycles[4] = entered;
    cycles[5] = q_b_math;
    cycles[6] = q_b_outs;
    cycles[7] = waited_writes;
    cycles[8] = waited_go;
    cycles[9] = banks.waited_follower;
    cycles[10] = indexed;
}

// The cycles a dense tile's job counts: what it waited for a go, its gathers, its matmuls, its outputs and what it
// waited for writes.
struct NpfDenseCycles {
    uint32_t waited_go, gathered, math, outs, waited_writes;
};

static void npf_dense_end(const volatile TtNpfDenseJob &job, const NpfBanks &banks, const NpfDenseCycles &spent,
                          uint32_t begin) {
    trisc_stop(1u);
    cfg(120u, uint32_t(DataFormat::BF16));
    hc_dots_end();
    volatile uint32_t *cycles = (volatile uint32_t *)job.cycles_addr;
    cycles[0] = wall_clock() - begin;
    cycles[1] = banks.waited + banks.waited_follower;
    cycles[2] = spent.gathered;
    cycles[3] = spent.math;
    cycles[4] = spent.outs;
    cycles[5] = spent.waited_writes;
    cycles[6] = spent.waited_go;
    cycles[7] = banks.waited_follower;
}

// Whether a dense tile's job is one: whole units at whole lines, a go's passes, and of its stage's `all` parts
// (TtNpfDenseJob's part) whole `grain`s of them, or none named.
static bool npf_dense_ok(const volatile TtNpfDenseJob &job, uint32_t all, uint32_t grain) {
    const uint32_t l1 = job.stores_addr | job.counts_addr | job.work_addr | job.go_addr;
    const bool part = job.part % grain == 0u && job.parts % grain == 0u && job.part + job.parts <= all &&
                      (job.parts != 0u || job.part == 0u);
    return job.rows != 0u && job.rows % TT_NPF_UNIT_ROWS == 0u && job.first % TT_NPF_UNIT_ROWS == 0u &&
           l1 % 64u == 0u && job.weights_addr % 64u == 0u && (job.go_addr == 0u || job.passes != 0u) &&
           job.lane < job.lanes && part;
}
// The layer's pass that is a dense tile's pass `pass`: its lane's.
static uint32_t npf_dense_pass(const volatile TtNpfDenseJob &job, uint32_t pass) {
    return job.lane + pass * job.lanes;
}

// Only counted attention outputs feed the routed rows. In-place output
// projections have one contiguous chain per weight slice. Every tile
// reads the same bounds before issuing any grant or weight transfer.
// A newly exposed south end reads the same slice from its own job.
static uint32_t npf_output_links(const volatile TtNpfDenseJob &job, uint32_t scratch) {
    constexpr uint32_t both = TT_NPF_UNIT_FED | TT_NPF_UNIT_FEEDS;
    if (job.go_addr || !job.parts || job.rows != TT_NPF_UNIT_ROWS) return both;
    const auto &stores = npf_stores(job.stores_addr, false, 0u);
    if (stores.home_rows != TT_NPF_ENGRAM_HOME_ROWS && stores.home_rows != 128u) return both;
    const auto counted = npf_counted_read(stores, stores.segments_addr, scratch, npf_gather_id);
    const uint32_t end = counted.first + counted.count;
    if (!counted.count || job.first >= end || job.first + job.rows <= counted.first) {
        // The program copies the cycle detail words even for an empty turn.
        volatile uint32_t *cycles = (volatile uint32_t *)job.cycles_addr;
        for (uint32_t i = 0; i < 9u; ++i) cycles[i] = 0u;
        return UINT32_MAX;
    }
    return (job.first + job.rows < end ? TT_NPF_UNIT_FED : 0u) |
           (job.first > counted.first ? TT_NPF_UNIT_FEEDS : 0u);
}

static void npf_oa(const volatile TtNpfDenseJob &job) {
    constexpr uint32_t rows = TT_NPF_UNIT_ROWS, blocks = rows / TT_MVMUL_TILE_DIM, groups = TT_NPF_OA_GROUPS;
    constexpr uint32_t section = TT_NPF_Q_FRONT_SECTION_CHUNKS, bank_bytes = TT_NPF_DENSE_BANK_BYTES;
    constexpr uint32_t x_bytes = dsv41_pf_unit_x_section_bytes(TT_DSV41_PF_UNIT_OUT_HIDDEN, blocks);
    constexpr uint32_t channels = TT_BH_DRAM_CHANNELS, endpoints = TT_BH_DRAM_ENDPOINTS, tiles = TT_DSV41_SHARED_TILES;
    constexpr uint32_t out_section = TT_DSV41_WO_B_SECTION_CHUNKS, section_jobs = out_section / tiles;
    static_assert(out_section % tiles == 0u && TT_DSV41_WO_A_JOBS % section_jobs == 0u &&
                  TT_DSV41_WO_A_JOBS / section_jobs * TT_NPF_OB_X_SECTION_BYTES == TT_NPF_OA_GROUP_BYTES);
    const uint32_t first = job.first, units = job.rows / rows, local = noc_local_coord(NOC0_BASE);
    uint32_t at = job.work_addr;
    const auto take = [&](uint32_t bytes) {
        const uint32_t taken = at;
        at += bytes;
        return taken;
    };
    const uint32_t held = take(rows * TT_NPF_O_GROUP_BYTES), x = take(npf_oa_x_bytes);
    const uint32_t staged = take(2u * TT_NPF_OA_GROUP_BYTES), ring = take(TT_NPF_DENSE_BANK_SLOTS * bank_bytes);
    NpfWrites writes{(NpfWrite *)take(TT_NPF_OA_WRITES * uint32_t(sizeof(NpfWrite)) + 32u), local, 0u, 0u};
    const bool planned = job.go_addr != 0u;
    // The x sections it takes of a unit, whole head groups' or `each` of one group's from its `section0`, and
    // their banks: the unit's stream from weights_addr.
    constexpr uint32_t group_sections = TT_NPF_OA_GROUP_SECTIONS;
    static_assert(group_sections * section_jobs == TT_DSV41_WO_A_JOBS);
    const uint32_t part_sections = job.parts ? job.parts : groups * group_sections;
    const uint32_t each = part_sections < group_sections ? part_sections : group_sections;
    const uint32_t part_groups = part_sections / each, section0 = job.part % group_sections;
    const uint32_t group0 = job.part / group_sections;
    const uint32_t unit_banks = part_sections * section_jobs * TT_NPF_OA_JOB_BANKS;
    const uint32_t passes = planned ? job.passes : 1u, banks_end = passes * units * unit_banks;
    if (!npf_dense_ok(job, groups * group_sections, 1u) || part_sections % each || section0 + each > group_sections ||
        at - job.work_addr != npf_oa_work_bytes) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    const volatile TtNpfGo &go = *(const volatile TtNpfGo *)job.go_addr;
    const volatile TtNpfStores *stores = &npf_stores(job.stores_addr, planned, npf_dense_pass(job, 0u));
    for (uint32_t id = npf_read_id; id <= npf_last_id; ++id) {
        noc_clear_outstanding(NOC0_BASE, id);
    }
    noc_clear_outstanding(npf_relay_noc, npf_relay_id);
    NpfBanks banks;
    uint32_t bank = 0;
    const auto bank_src = [&](uint32_t b) { return job.weights_addr + b % unit_banks * bank_bytes; };
    const auto step = [&] {
        banks.step();
        writes.pump();
    };
    const uint32_t links = npf_output_links(job, x);
    if (links == UINT32_MAX) return;
    // Group `g` of the rows of the unit at `unit_row`, as DRAM holds them.
    const auto fetch = [&](uint32_t unit_row, uint32_t g) {
        for (uint32_t r = 0; r < rows; ++r) {
            const uint32_t row = unit_row + r, index = row / channels;
            noc_read(NOC0_BASE, local, stores->read[row % channels][index % endpoints],
                     stores->o_addr + index * TT_NPF_O_BYTES + g * TT_NPF_O_GROUP_BYTES,
                     held + r * TT_NPF_O_GROUP_BYTES, TT_NPF_O_GROUP_BYTES, npf_gather_id);
        }
    };
    NpfDenseCycles spent{0u, 0u, 0u, 0u, 0u};
    const uint32_t begin = wall_clock();
    trisc_start(1u, dsv41_math_start);
    npf_banks_begin(
        banks, job, ring, bank_bytes, TT_NPF_DENSE_BANK_AHEAD, bank_src, [](uint32_t) { return bank_bytes; },
        banks_end, links);
    for (uint32_t pass = 0; pass < passes; ++pass) {
        const uint32_t asked = wall_clock();
        while (planned && go.pass < pass + 1u) {
        }
        spent.waited_go += wall_clock() - asked;
        stores = &npf_stores(job.stores_addr, planned, npf_dense_pass(job, pass));
        fetch(first, group0);
        for (uint32_t n = 0; n < units * part_groups; ++n) {
            const uint32_t unit_row = first + n / part_groups * rows, unit = unit_row / rows;
            const uint32_t g = group0 + n % part_groups;
            const uint32_t to = staged + n % 2u * TT_NPF_OA_GROUP_BYTES;
            uint32_t lap = wall_clock();
            const auto took = [&](uint32_t &part) {
                const uint32_t now = wall_clock();
                part += now - lap;
                lap = now;
            };
            // The group's rows into spans, and the next group's on their way to the rows' place.
            npf_wait_reads(npf_gather_id);
            npf_spans(held, TT_NPF_O_GROUP_BYTES, TT_DSV41_WO_A_K_TILES, x, rows);
            if (n + 1u < units * part_groups) {
                fetch(first + (n + 1u) / part_groups * rows, group0 + (n + 1u) % part_groups);
            }
            took(spent.gathered);
            // Its outputs' place is free once the group two before has left it.
            writes.drain();
            noc_wait_accepted(NOC0_BASE, NOC_WRITE_BUF);
            (void)npf_wait_id(NOC0_BASE, npf_write_id + n % 2u);
            took(spent.waited_writes);
            for (uint32_t j = section0 * section_jobs; j < (section0 + each) * section_jobs; ++j) {
                shared_begin(blocks, section);
                shared_math_begin(blocks, TT_DSV41_WO_A_K_TILES, 0u, 0u);
                for (uint32_t i = 0; i < TT_NPF_OA_JOB_BANKS; ++i, ++bank) {
                    banks.take(bank, bank_bytes, bank + 1u < banks_end, bank_src(bank + TT_NPF_DENSE_BANK_AHEAD),
                               bank + TT_NPF_DENSE_BANK_AHEAD < banks_end ? bank_bytes : 0u);
                    npf_bank_sections(banks.slot(bank), bank_bytes, x + i * x_bytes, x_bytes, 1u, section, blocks,
                                      step);
                    banks.done();
                }
                pcbuf_wait_idle(1u);
                took(spent.math);
                // The job's tiles into wo_b's x section at their chunks.
                const uint32_t out = to + j / section_jobs * TT_NPF_OB_X_SECTION_BYTES, c = j % section_jobs * tiles;
                npf_pack_into_section(rows, out + dsv41_section_exps_at(c, rows),
                                      out + dsv41_section_datums_at(out_section, c, rows), tiles);
                took(spent.outs);
            }
            for (uint32_t s = section0; s < section0 + each; ++s) {
                const uint32_t k = g * group_sections + s;
                writes.add(stores->write[npf_oa_section_channel(unit, k)], stores->oa_addr + npf_oa_section_at(unit, k),
                           to + s * TT_NPF_OB_X_SECTION_BYTES, TT_NPF_OB_X_SECTION_BYTES, npf_write_id + n % 2u);
            }
        }
        const uint32_t from = wall_clock();
        writes.drain();
        noc_wait_accepted(NOC0_BASE, NOC_WRITE_BUF);
        (void)npf_wait_id(NOC0_BASE, npf_write_id);
        (void)npf_wait_id(NOC0_BASE, npf_write_id + 1u);
        spent.waited_writes += wall_clock() - from;
        if (planned) {
            npf_answer(job.go_addr, pass, job.done_coord, job.done_addr);
        }
    }
    npf_dense_end(job, banks, spent, begin);
}

// A unit's rows from `first`, TT_NPF_WKV_LAY_ROWS of them, their table rows of lookups `from` to `to` laid into
// the column kernel's x sections at `x`, a lookup a section (dsv41_shared_x_exponent, dsv41_shared_x_datums, where
// a row's chunks lie a fixed step apart), as the tree's engram_lay_section lays one. The i-th row's table row of
// lookup k is at row_at(k, i).
template<typename RowAt> static void npf_wkv_lay(uint32_t first, uint32_t x, uint32_t from, uint32_t to, RowAt row_at) {
    constexpr uint32_t blocks = TT_NPF_UNIT_ROWS / TT_MVMUL_TILE_DIM, chunks = TT_DSV41_ENGRAM_ROW_CHUNKS;
    constexpr uint32_t step = dsv41_shared_x_exponent(blocks, 1u, 0u);
    volatile uint32_t *d = nullptr;
    for (uint32_t k = from; k < to; ++k) {
        const uint32_t section = x + k * TT_NPF_OB_X_SECTION_BYTES;
        for (uint32_t r = first; r < first + TT_NPF_WKV_LAY_ROWS; ++r) {
            const uint32_t row = row_at(k, r - first);
            const volatile uint8_t *exponents = (const volatile uint8_t *)(row + dsv41_engram_row_exponent(0u));
            const volatile uint32_t *datums = (const volatile uint32_t *)(row + dsv41_engram_row_datums(0u));
            volatile uint8_t *e = (volatile uint8_t *)(section + dsv41_shared_x_exponent(blocks, 0u, r));
            d = (volatile uint32_t *)(section + dsv41_shared_x_datums(chunks, blocks, 0u, r));
            for (uint32_t c = 0; c < chunks; ++c, datums += 4u, e += step, d += step * 4u) {
                *e = exponents[c];
                d[0] = datums[0];
                d[1] = datums[1];
                d[2] = datums[2];
                d[3] = datums[3];
            }
        }
    }
    // The last store, a chunk's step back from where d stopped.
    settle(uint32_t(d - step * 4u + 3u));
}
// A round of a wkv tile's rows, TT_NPF_WKV_LAY_ROWS from the pass's row `row` (the unit's row `first`), laid from
// their x records (a row's TT_DSV41_ENGRAM_LOOKUPS table rows) read into `lay`.
static void npf_wkv_records_in(const volatile TtNpfStores &stores, uint32_t local, uint32_t row, uint32_t lay,
                               uint32_t first, uint32_t x) {
    constexpr uint32_t channels = TT_BH_DRAM_CHANNELS, endpoints = TT_BH_DRAM_ENDPOINTS;
    for (uint32_t i = 0; i < TT_NPF_WKV_LAY_ROWS; ++i) {
        const uint32_t of = row + i;
        noc_read(NOC0_BASE, local, stores.read[of % channels][of / channels % endpoints],
                 stores.oa_addr + of / channels * TT_NPF_ENGRAM_RECORD_BYTES, lay + i * TT_NPF_ENGRAM_X_BYTES,
                 TT_NPF_ENGRAM_X_BYTES, npf_gather_id);
    }
    npf_wait_reads(npf_gather_id);
    FENCE(); // The records landed behind the data cache.
    npf_wkv_lay(first, x, 0u, TT_DSV41_ENGRAM_LOOKUPS, [&](uint32_t k, uint32_t i) {
        return lay + i * TT_NPF_ENGRAM_X_BYTES + k * TT_DSV41_ENGRAM_ROW_BYTES;
    });
}
// The same round laid from the rows' home's blocks at `blocks` (npf_engram.h), whose piece `row` /
// TT_NPF_ENGRAM_PIECE_ROWS is the round's: half the lookups at a time, each one's two halves' pieces into `lay`,
// and a row from part 1's piece where its mark is set there, else from part 0's.
static void npf_wkv_blocks_in(const volatile TtNpfStores &stores, uint32_t local, uint32_t blocks, uint32_t row,
                              uint32_t lay, uint32_t first, uint32_t x) {
    constexpr uint32_t channels = TT_BH_DRAM_CHANNELS, endpoints = TT_BH_DRAM_ENDPOINTS;
    constexpr uint32_t piece = TT_NPF_ENGRAM_PIECE_BYTES, at_once = TT_DSV41_ENGRAM_LOOKUPS / 2u;
    static_assert(TT_NPF_ENGRAM_PIECE_ROWS == TT_NPF_WKV_LAY_ROWS && TT_DSV41_ENGRAM_LOOKUPS % 2u == 0u &&
                      2u * at_once * piece <= TT_NPF_WKV_LAY_BYTES,
                  "a round is a piece, and half the lookups' pieces fit the lay area");
    const uint32_t round = row / TT_NPF_ENGRAM_PIECE_ROWS * piece;
    for (uint32_t from = 0; from < TT_DSV41_ENGRAM_LOOKUPS; from += at_once) {
        for (uint32_t n = 0; n < 2u * at_once; ++n) {
            const uint32_t block = 2u * from + n;
            noc_read(NOC0_BASE, local, stores.read[block % channels][block / channels % endpoints],
                     blocks + npf_engram_block_at(block) + round, lay + n * piece, piece, npf_gather_id);
        }
        npf_wait_reads(npf_gather_id);
        FENCE(); // The pieces landed behind the data cache.
        npf_wkv_lay(first, x, from, from + at_once, [&](uint32_t k, uint32_t i) {
            const uint32_t two = lay + 2u * (k - from) * piece;
            const uint32_t part = *(const volatile uint32_t *)(two + piece) >> i & 1u;
            return two + part * piece + 64u + i * TT_DSV41_ENGRAM_ROW_BYTES;
        });
    }
}

// A column tile: wo_b's, or with `wkv` Engram's wkv tile (npf.h).
template<bool wkv> static void npf_columns(const volatile TtNpfDenseJob &job) {
    constexpr uint32_t rows = TT_NPF_UNIT_ROWS, blocks = rows / TT_MVMUL_TILE_DIM, bank_bytes = TT_NPF_DENSE_BANK_BYTES;
    constexpr uint32_t k_tiles = wkv ? TT_DSV41_ENGRAM_K_TILES : TT_DSV41_WO_B_K_TILES;
    constexpr uint32_t jobs = wkv ? TT_NPF_WKV_JOBS : TT_NPF_OB_JOBS;
    constexpr uint32_t job_banks = wkv ? TT_NPF_WKV_JOB_BANKS : TT_NPF_OB_JOB_BANKS;
    constexpr uint32_t out_bytes = wkv ? TT_NPF_ENGRAM_KV_BYTES : TT_NPF_ROW_OUT_BYTES;
    constexpr uint32_t work_bytes = wkv ? npf_wkv_work_bytes : npf_ob_work_bytes;
    constexpr uint32_t section = TT_DSV41_WO_B_SECTION_CHUNKS, bank_sections = TT_NPF_OB_BANK_SECTIONS;
    constexpr uint32_t channels = TT_BH_DRAM_CHANNELS, endpoints = TT_BH_DRAM_ENDPOINTS, tiles = TT_DSV41_SHARED_TILES;
    constexpr uint32_t columns_bytes = tiles * rows * 32u, batch_jobs = npf_rows_batch_tiles / tiles;
    constexpr uint32_t batch_bytes = npf_rows_batch_tiles * TT_MVMUL_TILE_DIM * 2u;
    constexpr uint32_t part_batches = TT_NPF_Y_PART_BYTES / batch_bytes;
    static_assert(TT_NPF_Y_BATCH_BYTES == batch_bytes && jobs % (batch_jobs * part_batches) == 0u);
    const uint32_t first = job.first, units = job.rows / rows, local = noc_local_coord(NOC0_BASE);
    uint32_t at = job.work_addr;
    const auto take = [&](uint32_t bytes) {
        const uint32_t taken = at;
        at += bytes;
        return taken;
    };
    const uint32_t x = take(wkv ? npf_wkv_x_bytes : TT_NPF_OA_BYTES), ring = take(TT_NPF_DENSE_BANK_SLOTS * bank_bytes);
    const uint32_t columns = take(batch_jobs * columns_bytes), staged = take(2u * rows * TT_NPF_Y_PART_BYTES);
    NpfWrites writes{(NpfWrite *)take(TT_NPF_OB_WRITES * uint32_t(sizeof(NpfWrite))), local, 0u, 0u};
    const uint32_t lay = take(wkv ? TT_NPF_WKV_LAY_BYTES : 0u), blocks_addr = wkv ? job.blocks_addr : 0u;
    const bool planned = job.go_addr != 0u;
    // The jobs it takes of a unit, whole batches of a row's y, and their banks: the unit's stream from
    // weights_addr.
    const uint32_t part_jobs = job.parts ? job.parts : jobs, unit_banks = part_jobs * job_banks;
    const uint32_t first_batch = job.part / batch_jobs, end_batch = (job.part + part_jobs) / batch_jobs;
    const uint32_t passes = planned ? job.passes : 1u, banks_end = passes * units * unit_banks;
    // A home's blocks hold its rows alone.
    const bool blocks_ok =
        blocks_addr % 64u == 0u && (blocks_addr == 0u || first + job.rows <= TT_NPF_ENGRAM_HOME_ROWS);
    if (!npf_dense_ok(job, jobs, batch_jobs) || at - job.work_addr != work_bytes || !blocks_ok) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    const volatile TtNpfGo &go = *(const volatile TtNpfGo *)job.go_addr;
    for (uint32_t id = npf_read_id; id <= npf_last_id; ++id) {
        noc_clear_outstanding(NOC0_BASE, id);
    }
    noc_clear_outstanding(npf_relay_noc, npf_relay_id);
    NpfBanks banks;
    uint32_t bank = 0;
    const auto bank_src = [&](uint32_t b) { return job.weights_addr + b % unit_banks * bank_bytes; };
    const auto step = [&] {
        banks.step();
        writes.pump();
    };
    const uint32_t links = wkv ? TT_NPF_UNIT_FED | TT_NPF_UNIT_FEEDS : npf_output_links(job, x);
    if (links == UINT32_MAX) return;
    // The unit's x sections: wo_a's outputs as DRAM holds them, or its rows' x laid into them, a round of the rows
    // at a time from their records or from their home's blocks.
    const auto x_in = [&](const volatile TtNpfStores &stores, uint32_t unit_row) {
        const uint32_t unit = unit_row / rows;
        if constexpr (wkv) {
            for (uint32_t r = 0; r < rows; r += TT_NPF_WKV_LAY_ROWS) {
                if (blocks_addr) {
                    npf_wkv_blocks_in(stores, local, blocks_addr, unit_row + r, lay, r, x);
                    continue;
                }
                npf_wkv_records_in(stores, local, unit_row + r, lay, r, x);
            }
            return;
        }
        for (uint32_t k = 0; k < TT_NPF_OA_SECTIONS; ++k) {
            const uint32_t coord = stores.read[npf_oa_section_channel(unit, k)][(k / channels + job.part) % endpoints];
            for (NpfRun in{0u, TT_NPF_OB_X_SECTION_BYTES}; in.pending();) {
                const uint32_t done = in.done;
                noc_read(NOC0_BASE, local, coord, stores.oa_addr + npf_oa_section_at(unit, k) + done,
                         x + k * TT_NPF_OB_X_SECTION_BYTES + done, in.next(), npf_gather_id);
            }
        }
        npf_wait_reads(npf_gather_id);
    };
    NpfDenseCycles spent{0u, 0u, 0u, 0u, 0u};
    const uint32_t begin = wall_clock();
    trisc_start(1u, dsv41_math_start);
    npf_banks_begin(
        banks, job, ring, bank_bytes, TT_NPF_DENSE_BANK_AHEAD, bank_src, [](uint32_t) { return bank_bytes; },
        banks_end, links);
    for (uint32_t pass = 0; pass < passes; ++pass) {
        const uint32_t asked = wall_clock();
        while (planned && go.pass < pass + 1u) {
        }
        spent.waited_go += wall_clock() - asked;
        const volatile TtNpfStores &stores = npf_stores(job.stores_addr, planned, npf_dense_pass(job, pass));
        for (uint32_t u = 0; u < units; ++u) {
            const uint32_t unit_row = first + u * rows;
            uint32_t lap = wall_clock();
            const auto took = [&](uint32_t &part) {
                const uint32_t now = wall_clock();
                part += now - lap;
                lap = now;
            };
            x_in(stores, unit_row);
            took(spent.gathered);
            for (uint32_t n = job.part; n < job.part + part_jobs; ++n) {
                shared_begin(blocks, section);
                shared_math_begin(blocks, k_tiles, 0u, 0u);
                for (uint32_t i = 0; i < job_banks; ++i, ++bank) {
                    banks.take(bank, bank_bytes, bank + 1u < banks_end, bank_src(bank + TT_NPF_DENSE_BANK_AHEAD),
                               bank + TT_NPF_DENSE_BANK_AHEAD < banks_end ? bank_bytes : 0u);
                    npf_bank_sections(banks.slot(bank), TT_NPF_OB_SECTION_BYTES,
                                      x + i * bank_sections * TT_NPF_OB_X_SECTION_BYTES, TT_NPF_OB_X_SECTION_BYTES,
                                      bank_sections, section, blocks, step);
                    banks.done();
                }
                pcbuf_wait_idle(1u);
                took(spent.math);
                shared_pack_y(rows, columns + n % batch_jobs * columns_bytes);
                if (n % batch_jobs + 1u < batch_jobs) {
                    took(spent.outs);
                    continue;
                }
                // A batch of jobs' columns into the rows' part of y, free once the part two before has left it,
                // and the tile's batches of a part to DRAM: from batch `from` of it to its last or the tile's.
                const uint32_t b = n / batch_jobs, part = b / part_batches, in_part = b % part_batches;
                const uint32_t to = staged + part % 2u * rows * TT_NPF_Y_PART_BYTES;
                const uint32_t from = first_batch > part * part_batches ? first_batch % part_batches : 0u;
                const bool leaves = in_part + 1u == part_batches || b + 1u == end_batch;
                if (in_part == from) {
                    took(spent.outs);
                    writes.drain();
                    noc_wait_accepted(NOC0_BASE, NOC_WRITE_BUF);
                    (void)npf_wait_id(NOC0_BASE, npf_write_id + part % 2u);
                    took(spent.waited_writes);
                }
                npf_rows(columns, to + in_part * batch_bytes, TT_NPF_Y_PART_BYTES, rows);
                for (uint32_t r = 0; leaves && r < rows; ++r) {
                    const uint32_t row = unit_row + r;
                    writes.add(stores.write[row % channels],
                               stores.sum_addr + row / channels * out_bytes +
                                   (wkv ? npf_wkv_part_at(part) : part * TT_NPF_Y_PART_BYTES) + from * batch_bytes,
                               to + r * TT_NPF_Y_PART_BYTES + from * batch_bytes, (in_part + 1u - from) * batch_bytes,
                               npf_write_id + part % 2u);
                }
                took(spent.outs);
            }
        }
        const uint32_t from = wall_clock();
        writes.drain();
        noc_wait_accepted(NOC0_BASE, NOC_WRITE_BUF);
        (void)npf_wait_id(NOC0_BASE, npf_write_id);
        (void)npf_wait_id(NOC0_BASE, npf_write_id + 1u);
        spent.waited_writes += wall_clock() - from;
        if (planned) {
            npf_answer(job.go_addr, pass, job.done_coord, job.done_addr);
        }
    }
    npf_dense_end(job, banks, spent, begin);
}

static void npf_hop(const volatile TtNpfHopJob &job) {
    constexpr uint32_t blocks = TT_NPF_UNIT_ROWS / TT_MVMUL_TILE_DIM, bank_bytes = TT_NPF_DENSE_BANK_BYTES;
    constexpr uint32_t section = TT_NPF_Q_FRONT_SECTION_CHUNKS, job_banks = TT_NPF_OA_JOB_BANKS;
    constexpr uint32_t x_bytes = dsv41_pf_unit_x_section_bytes(TT_DSV41_PF_UNIT_OUT_HIDDEN, blocks);
    const uint32_t bank = job.work_addr, x = bank + 2u * bank_bytes;
    const uint32_t noc = job.noc ? NOC1_BASE : NOC0_BASE, local = noc_local_coord(noc);
    const bool unpacks = job.mode & TT_NPF_HOP_UNPACKS, sends = job.mode & TT_NPF_HOP_SENDS;
    if (job.count == 0u || job.count % job_banks || job.noc > 1u || (job.work_addr | job.to_addr) % 64u) {
        ep32_fail(TT_EP32_ERROR_JOB);
        return;
    }
    noc_clear_outstanding(noc, npf_relay_id);
    NpfRun run{0u, 0u};
    const auto step = [&] {
        if (run.pending() && noc_accepted(noc, NOC_WRITE_BUF)) {
            const uint32_t done = run.done;
            noc_write_ordered(noc, local, job.to_coord, job.to_addr + done, bank + done, run.next(), npf_relay_id);
        }
    };
    uint32_t waited = 0;
    const uint32_t begin = wall_clock();
    if (unpacks) {
        trisc_start(1u, dsv41_math_start);
    }
    for (uint32_t n = 0; n < job.count; ++n) {
        run = NpfRun{0u, sends ? bank_bytes : 0u};
        if (unpacks && n % job_banks == 0u) {
            shared_begin(blocks, section);
            shared_math_begin(blocks, TT_DSV41_WO_A_K_TILES, 0u, 0u);
        }
        if (unpacks) {
            npf_bank_sections(bank, bank_bytes, x, x_bytes, 1u, section, blocks, step);
        }
        if (unpacks && n % job_banks == job_banks - 1u) {
            pcbuf_wait_idle(1u);
        }
        const uint32_t from = wall_clock();
        while (run.pending()) {
            step();
        }
        if (sends) {
            noc_wait_accepted(noc, NOC_WRITE_BUF);
            (void)npf_wait_id(noc, npf_relay_id);
        }
        waited += wall_clock() - from;
    }
    if (unpacks) {
        trisc_stop(1u);
        cfg(120u, uint32_t(DataFormat::BF16));
        hc_dots_end();
    }
    volatile uint32_t *cycles = (volatile uint32_t *)job.cycles_addr;
    cycles[0] = wall_clock() - begin;
    cycles[1] = waited;
}

// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Next prefill's host side (npf.h): its benches and their proxies.

// Random BFP4 strips of `k_tiles` K tiles as DRAM holds them, `count` of them one after another: each strip's
// sections their tiles' exponents (from 112 to 120) and then their datums, no nibble a negative zero.
static std::vector<uint8_t> npf_random_strips(std::mt19937 &random, uint32_t count, uint32_t k_tiles) {
    const uint32_t strip_bytes = k_tiles * TT_MVMUL_BFP4_TILE_BYTES;
    const uint32_t section_bytes = TT_STRIP_SECTION_K_TILES(k_tiles) * TT_MVMUL_BFP4_TILE_BYTES;
    const uint32_t exps = TT_STRIP_SECTION_K_TILES(k_tiles) * TT_MVMUL_BFP4_TILE_EXP_BYTES;
    std::vector<uint8_t> strips(size_t(count) * strip_bytes);
    for (size_t i = 0; i < strips.size(); ++i) {
        const uint8_t datum = uint8_t(random());
        const uint8_t nibbles =
            uint8_t(((datum & 0x0Fu) == 0x08u ? 0u : datum & 0x0Fu) | ((datum & 0xF0u) == 0x80u ? 0u : datum & 0xF0u));
        strips[i] = i % strip_bytes % section_bytes < exps ? uint8_t(112u + random() % 9u) : nibbles;
    }
    return strips;
}

// The SFPU's cycles a hidden value for SwiGLU in the roofline: an estimate
// until the kernel's instructions are counted.
constexpr double npf_swiglu_cycles = 2.0;

// The Dst words of one row over a bank's four strips at `bank` (each of k_tiles K tiles), [tile][16].
static std::array<uint32_t, TT_NPF_BANK_STRIPS * TT_MVMUL_TILE_DIM>
npf_bank_words(const uint8_t *bank, uint32_t k_tiles, const uint32_t *b_values) {
    std::array<uint32_t, TT_NPF_BANK_STRIPS * TT_MVMUL_TILE_DIM> words;
    for (uint32_t t = 0; t < TT_NPF_BANK_STRIPS; ++t) {
        const auto tile = dsv41_pf_unit_words(bank + size_t(t) * k_tiles * TT_MVMUL_BFP4_TILE_BYTES, k_tiles, b_values);
        std::copy(tile.begin(), tile.end(), words.begin() + t * TT_MVMUL_TILE_DIM);
    }
    return words;
}

// One row through the expert at `expert` (npf.h's bank order): its token's BF16 values [K], its scale and its weight
// to the expert's BF16 output columns, as an expert unit computes them.
static std::vector<uint16_t> npf_unit_row(const uint8_t *expert, const uint16_t *token, float scale, float weight) {
    constexpr uint32_t dim = TT_MVMUL_TILE_DIM, out_columns = TT_NPF_BANK_STRIPS * dim;
    std::vector<uint32_t> b_values(TT_DSV41_GATE_UP_K_TILES * dim);
    for (uint32_t i = 0; i < b_values.size(); ++i) {
        b_values[i] = src_from_bf16_proxy(token[i]);
    }
    std::vector<uint32_t> hidden(TT_DSV41_DOWN_K_TILES * dim);
    for (uint32_t b = 0; b < TT_NPF_GATE_UP_BANKS; ++b) {
        const auto words =
            npf_bank_words(expert + size_t(b) * TT_NPF_GATE_UP_BANK_BYTES, TT_DSV41_GATE_UP_K_TILES, b_values.data());
        const auto out = dsv41_weighed_hidden_expected(words, scale, weight);
        for (uint32_t i = 0; i < TT_DSV41_SHARED_HIDDEN; ++i) {
            hidden[b * TT_DSV41_SHARED_HIDDEN + i] = src_from_bf16_proxy(out[i]);
        }
    }
    const uint8_t *down = expert + size_t(TT_NPF_GATE_UP_BANKS) * TT_NPF_GATE_UP_BANK_BYTES;
    std::vector<uint16_t> output(TT_NPF_DOWN_BANKS * out_columns);
    for (uint32_t b = 0; b < TT_NPF_DOWN_BANKS; ++b) {
        const auto words =
            npf_bank_words(down + size_t(b) * TT_NPF_DOWN_BANK_BYTES, TT_DSV41_DOWN_K_TILES, hidden.data());
        const auto out = dsv41_pf_unit_out(TT_DSV41_PF_UNIT_OUT_DOWN, words, scale);
        std::copy(out.begin(), out.end(), output.begin() + b * out_columns);
    }
    return output;
}

// A random expert in npf.h's bank order.
static std::vector<uint8_t> npf_random_expert(std::mt19937 &random) {
    std::vector<uint8_t> expert =
        npf_random_strips(random, TT_NPF_GATE_UP_BANKS * TT_NPF_BANK_STRIPS, TT_DSV41_GATE_UP_K_TILES);
    const std::vector<uint8_t> down =
        npf_random_strips(random, TT_NPF_DOWN_BANKS * TT_NPF_BANK_STRIPS, TT_DSV41_DOWN_K_TILES);
    expert.insert(expert.end(), down.begin(), down.end());
    if (expert.size() != TT_NPF_EXPERT_BYTES) {
        throw std::runtime_error("npf: the expert is not TT_NPF_EXPERT_BYTES");
    }
    return expert;
}

// A tile's cycles (TtNpfUnitsJob's cycles_addr): the job's, those it waited, its matmuls', its waits for DRAM, a
// feeder and a follower, its gathers', their spans', its outputs' regrouping and writes, and its waits for its gos.
using NpfCycles = std::array<uint32_t, 10>;

// The units a bench tile's list has room for.
constexpr uint32_t npf_bench_list_units = TT_NPF_PLAN_ROUNDS;

// A bench tile's operands in L1 for units of up to TT_NPF_UNIT_ROWS rows: the ring where every tile has it, then its
// lists' counts, the line it posts from and the one it answers a plan tile from, its rows' x, and the rest.
struct NpfPlace {
    uint32_t ring, counts, x, hidden, rows, list, stores, go, cycles;
};
static NpfPlace npf_place() {
    constexpr uint32_t dim = TT_MVMUL_TILE_DIM, rows = TT_NPF_UNIT_ROWS;
    constexpr uint32_t sections = TT_DSV41_GATE_UP_K_TILES / TT_DSV41_PF_UNIT_X_SECTION_CHUNKS;
    NpfPlace at{};
    at.ring = TT_EP32_INPUT_ADDR;
    at.counts = at.ring + 2u * TT_NPF_GATE_UP_BANK_BYTES;
    at.x = at.counts + (npf_bench_list_units + 2u) * uint32_t(sizeof(TtNpfUnitCounts));
    at.hidden = at.x + sections * dsv41_pf_unit_x_section_bytes(TT_DSV41_PF_UNIT_OUT_HIDDEN, rows / dim);
    at.rows = at.hidden + TT_DSV41_DOWN_K_TILES * rows * dim * 2u;
    at.list = at.rows + TT_NPF_UNIT_ROWS_BYTES;
    at.stores = at.list + 2u * npf_bench_list_units * uint32_t(sizeof(TtNpfUnit));
    at.go = at.stores + TT_NPF_STORE_PLACES * uint32_t(sizeof(TtNpfStores));
    at.cycles = at.go + uint32_t(sizeof(TtNpfGo));
    if ((at.counts | at.x | at.hidden | at.rows | at.list | at.stores | at.cycles) % 64u ||
        at.cycles + sizeof(NpfCycles) > TT_EP32_OUTPUT_END) {
        throw std::runtime_error("npf: a tile's operands are off a 64 B line or pass the end of L1");
    }
    return at;
}
constexpr uint32_t npf_counts_addr(const NpfPlace &at, uint32_t unit) {
    return at.counts + unit * uint32_t(sizeof(TtNpfUnitCounts));
}

// Where the benches keep things in a DRAM channel: the experts (expert e in channel e % 8, the channel's in turn),
// then the stores, each with as many places as the passes its bytes live in a plan tile's passes, pass p's the place
// p modulo them (TtNpfStores, TT_NPF_STORE_PLACES): the rows' records, a site's streams and the streams it makes,
// the rows' x by row and by the router's batches, their sums, the units' lists, the rows' routes, the router tiles'
// candidates, the rows' mixes and a site's planes.
constexpr uint32_t npf_bench_expert_addr = 0x1000000u, npf_bench_expert_stride = 0x1400000u;
struct NpfBenchStore {
    uint32_t addr, span, places;
    constexpr uint32_t of(uint32_t pass) const {
        return addr + pass % places * span;
    }
};
struct NpfBenchMap {
    NpfBenchStore records, streams, streams_out, x, sections, sums, lists, routes, candidates, mixes, planes;
    // The FFN half's: the streams and x its last site makes, the sublayer's output its first site takes, and its
    // second mixes.
    NpfBenchStore streams_next, x_next, sections_next, y_in, mixes_out;
    // A q unit's banks, and the attention's rows: their q, their window entries and their positions' RoPE rows.
    NpfBenchStore q_weights, q, entries, rope, o;
    // The o units' banks, and a unit's rows' wo_a outputs.
    NpfBenchStore oa_weights, ob_weights, oa;
    // Engram's wkv banks, a pass's rows' x records, their values and keys, and the streams and x of its site.
    NpfBenchStore wkv_weights, engram_x, engram_kv, streams_added, x_added, engram_carry;
    // The x the attention of a layer takes.
    NpfBenchStore x_attn;
    // A reuse layer's rows' selections, and the pages of its source's main KV (a stripe a channel a page).
    NpfBenchStore selections, kv;
    // A pass's segments, the prompts' window rings, and a prompt's page tables: a place each of a session store's.
    NpfBenchStore segments, rings, tables;
    // A source layer's: the rows' compressor blocks, wk's strips, and the prompts' index K pages and state rings.
    NpfBenchStore compress, wk, index, states;
    // Layer 0's: a pass's token ids, and the table of the tokens' inputs.
    NpfBenchStore tokens, embed;
    // A source layer's quads' scan operands.
    NpfBenchStore scan;
    // The units' q parts (TT_NPF_Q_PARTS_BYTES).
    NpfBenchStore q_parts;
    // A layer's inputs where tiles write them (rows in, a link's lander): the rows' streams, x and selections. The
    // selections are a place a kept pass, a source's scan tiles' too: a sender reads them after the last site.
    NpfBenchStore streams_in, x_in, selections_in;
    // A channel's part of the program tiles' tables and loads (NpfPrograms).
    NpfBenchStore programs;
    // In place across chips (TtNpfCastPlanJob): the pairs the chips ask of this one, those it asks of them as its
    // casts read them, and a channel's cast tile's list, the dispatch's and the combine's, then the window's of
    // every lap (npf_window_list_addr), the entries' and a copy tile's of the experts' copies (npf_copy_list_addr).
    NpfBenchStore pairs, pairs_out, casts;
    // In place across chips, a layer's two table sets (TtNpfCastPlanJob's tables_addr), a place a layer, in the
    // first channel.
    NpfBenchStore table_sets;
    // A channel's hidden records of a lap's units in parts (TtNpfUnit).
    NpfBenchStore hidden;
    // In place with a chunk's laps its layers: a lap's segments, a place a lap of a run.
    NpfBenchStore lap_segments;
    // Engram's lookups in place (npf_engram.h): a kept chunk's positions' ids in the first channel, the staging of
    // the blocks a chip's halves make in a module's lap, a home's blocks of a module, a channel's cast tile's list of
    // the blocks' cast, a place a module's lap of a kept chunk, and the tables' halves a chip holds
    // (TT_NPF_ENGRAM_HALF_PLACES), laid once and kept across runs.
    NpfBenchStore engram_ids, engram_out, engram_in, engram_lists, engram_tables;
    // In place (npf_bench_inplace): a layer's experts of a chip, a slot each over the channels
    // (npf_inplace_experts), and a channel's parts of its dense stages' banks (NpfDenseLay), a place a layer. The
    // experts of the layers past npf_inplace_copy_layers are in a store of their own, a place of fewer slots, and
    // the bytes from the experts' end to the next 64 KB line are no store's.
    NpfBenchStore layer_experts, upper_experts, experts_pad, dense;
    // In place: the cache layer's compressor's banks, a channel's chain's (npf_q_compress_chains).
    NpfBenchStore cache_weights;
    // In place with the cache layer: the x and streams a chunk's last layer's last site leaves of a home's rows, a
    // place a chunk of the programs' table by its parity, so the chunk before's stand while a chunk's laps run.
    NpfBenchStore x_kept, streams_kept, block_masks;
    uint64_t end;
};
// A striped expert's part of a channel (TT_NPF_EXPERT_STRIPED): an eighth of a routed image, a wide one's twice it.
constexpr uint32_t npf_bench_striped_span = TT_NPF_EXPERT_BYTES / TT_BH_DRAM_CHANNELS;
// In place a chip holds a layer's experts in this many slots: its routed ones and its copies of others
// (NpfPlacement), then the shared expert's two copies, a wide one's two slots each.
constexpr uint32_t npf_inplace_routed_slots = TT_DSV41_CHIP_EXPERTS + TT_NPF_EXPERT_COPY_SLOTS;
constexpr uint32_t npf_inplace_expert_slots = npf_inplace_routed_slots + 4u;
// A chip's first layers in place hold copies, the encoder's (npf_pipe_max_layers): a layer laid past them has a
// slot for each of the chip's own experts and the shared expert's four.
constexpr uint32_t npf_inplace_copy_layers = 20u;
constexpr uint32_t npf_inplace_upper_routed_slots = TT_DSV41_CHIP_EXPERTS;
constexpr uint32_t npf_inplace_upper_expert_slots = npf_inplace_upper_routed_slots + 4u;
// The layers whose experts a chip holds in place: a state holds the model's last layer's ring alone, its q unit's
// front's, so that layer's experts have no place.
constexpr uint32_t npf_inplace_expert_layers = TT_DSV41_BACKBONE_LAYERS - 1u;
// A channel's part of a layer's dense banks in place, whole 64 KB: the fullest channel's of npf_dense_lay with a
// unit's q_b in 8, 16 or 32 parts is 22,421,504 B, and a lay past the place is refused there.
constexpr uint32_t npf_inplace_dense_bytes = 0x1570000u;
// The rows of a home in place that a chip's stores by row hold, and the rows a chip holds with those that land for
// its experts (npf_cast_row).
// Keep the map and retained state at full capacity while narrowing execution.
static bool npf_dual_program() {
    static const bool enabled = [] {
        const char *s = std::getenv("TT_LAB_NPF_DUAL");
        return s && std::string_view(s) == "1";
    }();
    return enabled;
}

static bool npf_short_program() {
    const char *s = std::getenv("TT_LAB_NPF_HOME128");
    return s && std::string_view(s) == "1";
}
constexpr uint32_t npf_inplace_rows = 256u, npf_inplace_all_rows = npf_inplace_rows * (1u + TT_EP32_CHIPS);
// The largest pass's rows of a layer's benches (npf_bench_layer_rows) over a home's: what a store by row is cut by
// in place.
constexpr uint32_t npf_inplace_rows_cut = 32u;
// A chunk's rows in place at the most, every chip a home.
constexpr uint32_t npf_inplace_chunk_rows = npf_inplace_rows * TT_EP32_CHIPS;
// The tiles of a chip that make the blocks of its halves in a module's lap (TtNpfHalvesJob), after its cast tiles.
constexpr uint32_t npf_inplace_halves_tiles = 16u;
static_assert(npf_inplace_rows == TT_NPF_ENGRAM_HOME_ROWS);
// The units of a lap whose hidden records the bench holds for units in parts, whole eights (a record a channel in
// turn): those of a lap in place whose every pair is one chip's, every home's rows' pairs in whole units, a unit
// not whole an expert the chip holds, and its own rows' shared expert's.
constexpr uint32_t npf_bench_hidden_units =
    (TT_EP32_CHIPS * npf_inplace_rows * TT_DSV41_TOP_K / TT_NPF_UNIT_ROWS + npf_inplace_routed_slots +
     npf_inplace_rows / TT_NPF_UNIT_ROWS + TT_BH_DRAM_CHANNELS - 1u) /
    TT_BH_DRAM_CHANNELS * TT_BH_DRAM_CHANNELS;
// The source layers a run in place has places for: the encoder's three and the cache layer.
constexpr uint32_t npf_inplace_sources = 4u;
static_assert(npf_inplace_sources <= TT_BH_DRAM_CHANNELS);
// A request in place is this many chunks at the most, the model's context of 1,048,576 positions, and a run's RoPE
// tables and its lists' slots hold a chunk more (the lay's reach of a posted run): a turn begun from a held state
// has its chunks from where it starts, so its last may pass the context's end.
constexpr uint32_t npf_inplace_request_chunks = 128u;
constexpr uint32_t npf_inplace_reach_positions = (npf_inplace_request_chunks + 1u) * npf_inplace_chunk_rows;
// A slot of a request's lists (npf_inplace_slot_caches) holds the reach at two rows an entry in this many main KV
// pages, each with its index K pages, and the slots' pages are every source's and one slot's again. A list at a row
// an entry, two slots' pages, is within a device's page tables.
constexpr uint32_t npf_inplace_slot_pages = npf_inplace_reach_positions / (2u * TT_DSV41_KV_PAGE_ENTRIES);
constexpr uint32_t npf_inplace_slots_kv_pages = (npf_inplace_sources + 1u) * npf_inplace_slot_pages;
constexpr uint32_t npf_inplace_slots_index_pages =
    npf_inplace_slots_kv_pages * (TT_DSV41_KV_PAGE_ENTRIES / TT_NPF_INDEX_PAGE_KEYS);
static_assert(npf_inplace_reach_positions % (2u * TT_DSV41_KV_PAGE_ENTRIES) == 0u &&
              TT_DSV41_KV_PAGE_ENTRIES % TT_NPF_INDEX_PAGE_KEYS == 0u &&
              2u * npf_inplace_slot_pages <= TT_DSV41_KV_PAGES &&
              2u * npf_inplace_slot_pages * (TT_DSV41_KV_PAGE_ENTRIES / TT_NPF_INDEX_PAGE_KEYS) <= TT_NPF_INDEX_PAGES);
// A q unit's compressor in place: its batches a dense chain each, chain c's banks from npf_q_compress_chain_lo(c)
// of the unit's stream. The cache layer, the layer after a chunk's last whose rows leave only caches, has no other
// banks on a chip: chain c's in channel c of the map's place for them.
constexpr uint32_t npf_q_compress_chains = TT_NPF_Q_COMPRESS_PARTS / TT_NPF_Q_COMPRESS_BATCH;
constexpr uint32_t npf_q_compress_chain_banks = TT_NPF_Q_COMPRESS_BATCH * TT_NPF_Q_FRONT_JOB_BANKS;
constexpr uint32_t npf_q_compress_chain_bytes = npf_q_compress_chain_banks * TT_NPF_Q_FRONT_BANK_BYTES;
constexpr uint32_t npf_q_compress_chain_lo(uint32_t chain) {
    return npf_q_bank_at(TT_NPF_Q_FRONT_BANKS + chain * npf_q_compress_chain_banks, true);
}
static_assert(npf_q_compress_chains <= TT_BH_DRAM_CHANNELS && npf_q_compress_chain_bytes % 64u == 0u);
// Engram's wkv unit in place is npf_wkv_chains parts, a dense chain each: chain c takes whole parts of a row's
// record (TT_NPF_Y_PART_BYTES, npf_wkv_part_jobs jobs each) from job npf_wkv_chain_job(c) to the next chain's, its
// banks in channel c % 8 of the module's place, a channel's two chains' one after the other.
constexpr uint32_t npf_wkv_chains = 2u * TT_BH_DRAM_CHANNELS;
constexpr uint32_t npf_wkv_part_jobs = TT_NPF_Y_PART_BYTES / (TT_DSV41_SHARED_TILES * TT_MVMUL_TILE_DIM * 2u);
constexpr uint32_t npf_wkv_job_bytes = TT_NPF_WKV_JOB_BANKS * TT_NPF_DENSE_BANK_BYTES;
constexpr uint32_t npf_wkv_chain_job(uint32_t chain) {
    return TT_NPF_WKV_JOBS / npf_wkv_part_jobs * chain / npf_wkv_chains * npf_wkv_part_jobs;
}
constexpr uint32_t npf_wkv_chain_jobs(uint32_t chain) {
    return npf_wkv_chain_job(chain + 1u) - npf_wkv_chain_job(chain);
}
// Where chain `chain`'s banks lie in its channel of a module's place.
constexpr uint32_t npf_wkv_chain_at(uint32_t chain) {
    return chain < TT_BH_DRAM_CHANNELS ? 0u : npf_wkv_chain_jobs(chain - TT_BH_DRAM_CHANNELS) * npf_wkv_job_bytes;
}
// A channel's part of a module's place: its two chains' banks, the most of any channel's, whole 64 KB.
constexpr uint32_t npf_wkv_place_bytes() {
    uint32_t most = 0;
    for (uint32_t chain = TT_BH_DRAM_CHANNELS; chain < npf_wkv_chains; ++chain) {
        const uint32_t end = npf_wkv_chain_at(chain) + npf_wkv_chain_jobs(chain) * npf_wkv_job_bytes;
        most = end > most ? end : most;
    }
    return (most + 0xFFFFu) & ~0xFFFFu;
}
static_assert(TT_NPF_WKV_JOBS % npf_wkv_part_jobs == 0u && npf_wkv_chain_job(npf_wkv_chains) == TT_NPF_WKV_JOBS &&
              npf_wkv_job_bytes % 64u == 0u);
// The map: the benches' whole one, or with `layers` the one of a run in place with that many layers' weights on a
// chip (npf_bench_inplace): a layer's experts and dense banks compact, a place a layer, the stores by a home's rows
// (npf_inplace_rows) and the rows' x by the rows a chip names, the records those of the rows a chip's experts take,
// and the prompts' caches as the benches in place use them.
constexpr NpfBenchMap npf_bench_map(uint32_t layers = 0u) {
    const bool inplace = layers != 0u;
    uint64_t at = npf_bench_expert_addr +
                  (inplace ? 0u
                           : ((TT_NPF_EXPERT_PLACES + TT_BH_DRAM_CHANNELS - 1u) / TT_BH_DRAM_CHANNELS + 1u) *
                                 npf_bench_expert_stride);
    const auto take = [&](uint32_t span, uint32_t places) {
        const NpfBenchStore store{uint32_t(at), span, places};
        at += uint64_t(span) * places;
        return store;
    };
    // A store by a pass's rows: in place a home's.
    const auto rows = [&](uint32_t span, uint32_t places) {
        return take(inplace ? span / npf_inplace_rows_cut : span, places);
    };
    NpfBenchMap map{};
    constexpr uint32_t kept = TT_NPF_KEPT_PLACES;
    const uint32_t copy_layers = layers < npf_inplace_copy_layers ? layers : npf_inplace_copy_layers;
    const uint32_t upper_layers =
        (layers < npf_inplace_expert_layers ? layers : npf_inplace_expert_layers) - copy_layers;
    map.layer_experts =
        take(inplace ? npf_inplace_expert_slots * npf_bench_striped_span : 0u, inplace ? copy_layers : 1u);
    map.upper_experts = take(upper_layers ? npf_inplace_upper_expert_slots * npf_bench_striped_span : 0u,
                             upper_layers ? upper_layers : 1u);
    // An expert's slot is whole 2 KB lines: the stores after the experts start on a 64 KB line.
    map.experts_pad = take(uint32_t(0x10000u - at % 0x10000u) % 0x10000u, 1u);
    map.dense = take(inplace ? npf_inplace_dense_bytes : 0u, inplace ? layers : 1u);
    // In place one place: a lap's records are read, the combine's casts and the sums, before the next lap's units
    // write theirs.
    map.records = take(inplace ? npf_inplace_all_rows * TT_NPF_SUM_PARTS / 4u * TT_NPF_ROW_OUT_BYTES : 0x12000000u,
                       inplace ? 1u : 2u);
    map.streams_out = rows(0x2A00000u, TT_NPF_SITE_PLACES);
    map.streams_next = rows(0x2A00000u, 2u);
    map.x = take(inplace ? (npf_inplace_all_rows / TT_BH_DRAM_CHANNELS * TT_NPF_ROW_BYTES + 0xFFFFu) & ~0xFFFFu
                         : 0x1000000u,
                 TT_NPF_SITE_PLACES);
    map.sections = rows(0x1000000u, TT_NPF_SITE_PLACES);
    map.x_next = rows(0x800000u, 2u);
    map.sections_next = rows(0x1000000u, 2u);
    map.sums = rows(0x1800000u, TT_NPF_SITE_PLACES);
    map.y_in = rows(0xC00000u, 2u);
    map.lists = take(0x200000u, 2u);
    map.routes = take(0x40000u, kept);
    map.candidates = take(0x100000u, 2u);
    map.mixes = take(0x40000u, kept);
    map.mixes_out = take(0x40000u, kept);
    map.planes = take(0x40000u, inplace ? 2u * layers : 2u);
    map.q_weights = take(inplace ? 0u : 0x4000000u, 1u);
    map.q = rows(0x2400000u, 2u);
    // In place past a home's rows' entries a layer's carry and its ring at a request's end (npf_carry_unit,
    // npf_end_ring_addr), for a chunk of the model's layers' laps.
    map.entries = take(inplace ? 0x1A0000u : 0x100000u, 2u);
    // In place a kind's table holds the positions a run reaches, the model's context and a chunk more
    // (npf_inplace_reach_positions, npf_inplace_rope_positions).
    map.rope = take(inplace ? npf_inplace_reach_positions / TT_BH_DRAM_CHANNELS * TT_NPF_ROPE_BYTES : 0x480000u,
                    inplace ? dsv41_rope_kinds : 1u);
    map.o = rows(0x2400000u, 2u);
    map.oa_weights = take(inplace ? 0u : 0x2400000u, 1u);
    map.ob_weights = take(inplace ? 0u : 0x2C00000u, 1u);
    map.oa = rows(0x1200000u, 2u);
    // In place the main KV's place and the index K's are the pages of one request's lists (npf_inplace_slot_caches).
    map.kv = take(inplace ? npf_inplace_slots_kv_pages * TT_DSV41_KV_STRIPE_BYTES : 0x14400000u, 1u);
    map.rings = take(inplace ? 0x1000000u : 0x5000000u, 1u);
    map.states = take(0x10000u, inplace ? 16u : 1024u);
    map.segments = take(0x4000u, TT_NPF_STORE_PLACES);
    map.tables = take(0x2000u, inplace ? 256u : 16384u);
    map.compress = rows(0x240000u, 2u);
    map.wk = take(0x20000u, inplace ? npf_inplace_sources : 1u);
    map.index = take(inplace ? npf_inplace_slots_index_pages * TT_DSV41_INDEX_PAGE_BYTES : 0x5100000u, 1u);
    map.tokens = take(0x10000u, kept);
    // In place the tokens' table is the vocabulary's whole, a home's own.
    map.embed =
        take(inplace ? ((TT_DSV41_VOCAB + 7u) / 8u * TT_NPF_EMBED_ONCE_BYTES + 0xFFFFu) & ~0xFFFFu : 0x5B00000u, 1u);
    map.scan = rows(0x580000u, 2u);
    map.q_parts = rows(0x1000000u, 2u);
    map.streams_in = rows(0x2A00000u, TT_NPF_IN_PLACES);
    map.x_in = rows(0x800000u, TT_NPF_IN_PLACES);
    map.selections_in = rows(0x240000u, kept);
    map.wkv_weights = take(inplace ? npf_wkv_place_bytes() : 0xA000000u, inplace ? TT_DSV41_ENGRAM_MODULES : 1u);
    // In place the adds' rows' x are their home's blocks (engram_in): the records' one place is the stores'
    // table's, which no lap reads.
    map.engram_x = rows(0x680000u, inplace ? 1u : kept);
    map.engram_kv = rows(0x3400000u, 2u);
    map.streams_added = rows(0x2A00000u, 2u);
    map.x_added = rows(0x800000u, 2u);
    map.engram_carry = rows(0x680000u, kept);
    // In place the programs of a table of 2 chunks of the model's 40 layers' laps: a lap with jobs is 0.91 MB a
    // channel in the table's first chunk and 0.40 in the second, whose jobs' bytes are the first's (35.8 MB one
    // chunk, 51.8 two). A server's run goes round them, and a bench's run is as many chunks at the most.
    map.programs = take(inplace ? 0x3600000u : 0x1000000u, 1u);
    // A channel's lists of pairs: every eighth chip's, each every pair of a home's rows at the most.
    const uint32_t pair_lists = TT_EP32_CHIPS / TT_BH_DRAM_CHANNELS * npf_pairs_slot_bytes(npf_inplace_rows);
    map.pairs = take((pair_lists + 0xFFFFu) & ~0xFFFFu, 1u);
    map.pairs_out = take((pair_lists + 0xFFFFu) & ~0xFFFFu, 1u);
    // A cast tile's list: in place a combine's at the most, and the cast bench's a window of entries.
    const uint32_t cast_list =
        inplace ? npf_cast_list_bytes : 64u + TT_NPF_CAST_ENTRIES * uint32_t(sizeof(TtNpfCastEntry));
    map.casts = take((cast_list + 0xFFFFu) & ~0xFFFFu, inplace ? 5u : 3u);
    map.table_sets = take(inplace ? 0x2000u : 0u, inplace ? layers : 1u);
    map.hidden = take(npf_bench_hidden_units / TT_BH_DRAM_CHANNELS * TT_NPF_HIDDEN_BYTES, 1u);
    map.lap_segments = take(0x2000u, inplace ? 160u : 64u);
    map.engram_ids = take(inplace ? npf_inplace_chunk_rows * TT_NPF_ENGRAM_IDS_BYTES : 0u, inplace ? kept : 1u);
    map.engram_out = take(inplace ? TT_NPF_ENGRAM_OUT_BYTES : 0u, 1u);
    map.engram_in = take(inplace ? TT_NPF_ENGRAM_IN_BYTES : 0u, inplace ? TT_DSV41_ENGRAM_MODULES : 1u);
    map.engram_lists = take(inplace ? 0x10000u : 0u, inplace ? kept * TT_DSV41_ENGRAM_MODULES : 1u);
    map.engram_tables = take(inplace ? TT_NPF_ENGRAM_HALF_BYTES : 0u, inplace ? TT_NPF_ENGRAM_HALF_PLACES : 1u);
    map.cache_weights = take(inplace ? (npf_q_compress_chain_bytes + 0xFFFFu) & ~0xFFFFu : 0u, 1u);
    // A home's rows' records, a channel's eighth of them, whole 64 KB.
    const auto home_rows = [&](uint32_t record) {
        return inplace ? (npf_inplace_rows / TT_BH_DRAM_CHANNELS * record + 0xFFFFu) & ~0xFFFFu : 0u;
    };
    map.x_kept = take(home_rows(TT_NPF_ROW_BYTES), inplace ? 2u : 1u);
    map.streams_kept = take(home_rows(TT_NPF_STREAMS_BYTES), inplace ? 2u : 1u);
    map.block_masks = take(home_rows(npf_scan_mask_stride), 1u);
    // Where the host writes a layer's inputs, a parity's rows: the first two of those places.
    map.streams = {map.streams_in.addr, map.streams_in.span, 2u};
    map.x_attn = {map.x_in.addr, map.x_in.span, 2u};
    map.selections = {map.selections_in.addr, map.selections_in.span, 2u};
    map.end = at;
    return map;
}
constexpr NpfBenchMap npf_bench_whole = npf_bench_map();
// The largest pass of the expert stage's benches, whose stores the spans hold.
constexpr uint32_t npf_bench_max_rows = 16384u;
static_assert(TT_NPF_EXPERT_BYTES <= npf_bench_expert_stride && npf_bench_whole.end <= 0xFF000000u &&
              TT_NPF_WIDE_EXPERT_BYTES <= 2u * npf_bench_expert_stride &&
              uint64_t(npf_bench_max_rows) * TT_NPF_SUM_PARTS / 4u * TT_NPF_ROW_OUT_BYTES <=
                  npf_bench_whole.records.span &&
              npf_bench_max_rows / 8u * TT_NPF_ROW_BYTES <= npf_bench_whole.x.span &&
              npf_bench_max_rows / TT_NPF_ROUTER_BATCH / 8u * TT_NPF_BATCH_X_BYTES <= npf_bench_whole.sections.span &&
              npf_bench_max_rows / 8u * TT_NPF_ROW_OUT_BYTES <= npf_bench_whole.sums.span &&
              (npf_bench_max_rows * TT_NPF_SUM_PARTS + 4096u) * sizeof(TtNpfRoute) <= npf_bench_whole.lists.span &&
              npf_bench_max_rows / TT_NPF_ROUTES_CHUNK / 8u * TT_NOC_MAX_BULK_BYTES <= npf_bench_whole.routes.span &&
              npf_bench_max_rows / TT_NPF_ROUTER_BATCH / 8u * TT_NOC_MAX_BULK_BYTES <=
                  npf_bench_whole.candidates.span &&
              npf_bench_max_rows / TT_NPF_MIXES_CHUNK / 8u * TT_NOC_MAX_BULK_BYTES <= npf_bench_whole.mixes.span &&
              TT_NPF_PLANES_BYTES <= npf_bench_whole.planes.span);
// The largest pass of a layer's benches: the stores by row of its streams, its attention, its rows in and out and
// Engram's, and the table of a bench's rows in by token. The rest of a channel is the prompts' caches.
constexpr uint32_t npf_bench_layer_rows = 8192u;
static_assert(npf_inplace_rows * npf_inplace_rows_cut == npf_bench_layer_rows);
// The smallest pass of a layer's benches: half a mix tile's block, a batch of routes for each of a site's eight
// tiles.
constexpr uint32_t npf_bench_least_rows = TT_NPF_MIX_BLOCK_ROWS / 2u;
static_assert(npf_bench_layer_rows / 8u * TT_NPF_Q_BYTES <= npf_bench_whole.q.span &&
              npf_bench_layer_rows / TT_NPF_UNIT_ROWS / 8u * TT_NPF_Q_PARTS_BYTES <= npf_bench_whole.q_parts.span &&
              npf_bench_layer_rows / TT_NPF_SCAN_ROWS / 8u * TT_NPF_SCAN_Q_BYTES <= npf_bench_whole.scan.span &&
              npf_bench_layer_rows / 8u * TT_NPF_ENTRY_BYTES <= npf_bench_whole.entries.span &&
              npf_bench_layer_rows / 8u * TT_NPF_O_BYTES <= npf_bench_whole.o.span &&
              npf_bench_layer_rows / 8u * TT_NPF_ROW_OUT_BYTES <= npf_bench_whole.y_in.span &&
              npf_bench_layer_rows / 8u * TT_NPF_SELECTION_BYTES <= npf_bench_whole.selections_in.span &&
              npf_bench_layer_rows / 8u * TT_NPF_STREAMS_BYTES <= npf_bench_whole.streams_in.span &&
              npf_bench_layer_rows / 8u * TT_NPF_STREAMS_BYTES <= npf_bench_whole.streams_out.span &&
              npf_bench_layer_rows / 8u * TT_NPF_STREAMS_BYTES <= npf_bench_whole.streams_next.span &&
              npf_bench_layer_rows / 8u * TT_NPF_STREAMS_BYTES <= npf_bench_whole.streams_added.span &&
              npf_bench_layer_rows / 8u * TT_NPF_ROW_BYTES <= npf_bench_whole.x_in.span &&
              npf_bench_layer_rows / 8u * TT_NPF_ROW_BYTES <= npf_bench_whole.x_next.span &&
              npf_bench_layer_rows / 8u * TT_NPF_ROW_BYTES <= npf_bench_whole.x_added.span &&
              npf_bench_layer_rows / 8u * TT_NPF_ENGRAM_RECORD_BYTES <= npf_bench_whole.engram_x.span &&
              npf_bench_layer_rows / 8u * TT_NPF_ENGRAM_RECORD_BYTES <= npf_bench_whole.engram_carry.span &&
              npf_bench_layer_rows / 8u * TT_NPF_ENGRAM_KV_BYTES <= npf_bench_whole.engram_kv.span &&
              2u * npf_bench_layer_rows / 8u * TT_NPF_EMBED_ONCE_BYTES <= npf_bench_whole.embed.span);
// The map in use: the whole one, or for passes of fewer rows one cut (npf_bench_streams).
static NpfBenchMap npf_bench = npf_bench_whole;
// In place: the run's weights lie in the map's stores (npf_inplace_bench's lay). From then on a table's mark that
// falls in a store is refused (npf_tables_mark).
static bool npf_bench_laid = false;
// The passes a stream of a layer's expert stage takes at most (TtNpfPlanJob's stream_passes), 0 for none, and the
// stage whose passes it waits for (its stream_behind).
static uint32_t npf_stream_passes = 0, npf_stream_behind = 0;
// The lanes of a layer's wkv stage (TtNpfStage): 1, or as many passes projected side by side.
static uint32_t npf_wkv_lanes = 1;
// In place across chips (npf_inplace_bench): a home's rows, 0 for no such run, and the pairs of a list's first part
// (TtNpfStores' home_rows and pairs_cut).
static uint32_t npf_home_rows = 0, npf_pairs_cut = TT_NPF_PAIRS_MAX;
// Cuts the stores a pass's rows lie in from their landing to its last site for passes of `rows` rows, a whole
// fraction of the largest pass's: as many times the places, TT_NPF_STORE_PLACES at most, the rows' x and records
// exactly their bytes a place, so the places are one ring of rows, and so many more passes in a chip at once
// (what a pass keeps to its leaving); and has a layer's expert stage take up to
// `stream_passes` passes a stream, those the attention's stage `behind` has answered (1 its q, 2 its core, 3
// wo_a, 4 wo_b; 0 none), and its wkv stage `wkv_lanes` lanes.
void npf_bench_streams(uint32_t rows, uint32_t stream_passes, uint32_t behind, uint32_t wkv_lanes) {
    constexpr uint32_t stages[5] = {0u, TT_NPF_STAGE_Q + 1u, TT_NPF_STAGE_CORE + 1u, TT_NPF_STAGE_OA + 1u,
                                    TT_NPF_STAGE_OB + 1u};
    if (behind >= 5u) {
        throw std::runtime_error("npf: a stream waits behind stage 0 to 4 (none, q, core, wo_a, wo_b)");
    }
    if (wkv_lanes == 0u) {
        throw std::runtime_error("npf: a wkv stage is one lane or more");
    }
    npf_wkv_lanes = wkv_lanes;
    npf_stream_behind = stages[behind];
    const uint32_t cut = rows ? npf_bench_layer_rows / rows : 0u;
    if (cut == 0u || cut * rows != npf_bench_layer_rows || (cut & (cut - 1u)) || rows % 32u) {
        throw std::runtime_error("npf: a stream's passes are " + std::to_string(npf_bench_layer_rows) +
                                 " rows or a half, a quarter and so on of them, whole blocks");
    }
    npf_bench = npf_bench_whole;
    const auto places = [&](uint32_t whole) { return std::min(whole * cut, uint32_t(TT_NPF_STORE_PLACES)); };
    const uint32_t in = places(TT_NPF_IN_PLACES), site = places(TT_NPF_SITE_PLACES);
    const auto laid = [&](NpfBenchStore &store, uint64_t span, uint32_t count) {
        if (span % 64u || span * count > uint64_t(store.span) * store.places) {
            throw std::runtime_error("npf: a store's places for passes of " + std::to_string(rows) +
                                     " rows pass its room in the map");
        }
        store = {store.addr, uint32_t(span), count};
    };
    laid(npf_bench.x, uint64_t(rows) / 8u * TT_NPF_ROW_BYTES, site);
    laid(npf_bench.records, uint64_t(rows) * TT_NPF_SUM_PARTS / 4u * TT_NPF_ROW_OUT_BYTES, site);
    laid(npf_bench.sums, npf_bench.sums.span / cut, site);
    laid(npf_bench.sections, npf_bench.sections.span / cut, site);
    laid(npf_bench.streams_out, npf_bench.streams_out.span / cut, site);
    laid(npf_bench.streams_in, npf_bench.streams_in.span / cut, in);
    laid(npf_bench.x_in, npf_bench.x_in.span / cut, in);
    // What a stage makes for the one after it.
    for (NpfBenchStore *store :
         {&npf_bench.q, &npf_bench.entries, &npf_bench.o, &npf_bench.oa, &npf_bench.compress, &npf_bench.scan,
          &npf_bench.y_in, &npf_bench.streams_next, &npf_bench.x_next, &npf_bench.sections_next, &npf_bench.engram_kv,
          &npf_bench.streams_added, &npf_bench.x_added}) {
        laid(*store, store->span / cut, places(TT_NPF_ATTENTION_PLACES));
    }
    // What a pass keeps from its landing to its leaving.
    for (NpfBenchStore *store : {&npf_bench.routes, &npf_bench.mixes, &npf_bench.mixes_out, &npf_bench.tokens,
                                 &npf_bench.selections_in, &npf_bench.engram_x, &npf_bench.engram_carry}) {
        laid(*store, uint64_t(store->span) * store->places / places(TT_NPF_KEPT_PLACES), places(TT_NPF_KEPT_PLACES));
    }
    npf_bench.streams = {npf_bench.streams_in.addr, npf_bench.streams_in.span, 2u};
    npf_bench.x_attn = {npf_bench.x_in.addr, npf_bench.x_in.span, 2u};
    npf_bench.selections = {npf_bench.selections_in.addr, npf_bench.selections_in.span, 2u};
    if (stream_passes == 0u || stream_passes > site) {
        throw std::runtime_error("npf: a stream is 1 to " + std::to_string(site) + " passes of " +
                                 std::to_string(rows) + " rows");
    }
    npf_stream_passes = stream_passes;
}
// The east DRAM column's physical x: the west one is at 0, and workers lie east of each.
constexpr uint32_t npf_dram_east_x = 9;

// The bench's experts (TtNpfExpert, TT_NPF_EXPERT_PLACES).
static std::vector<TtNpfExpert> npf_bench_experts() {
    constexpr uint32_t routed = TT_DSV41_EXPERTS, channels = TT_BH_DRAM_CHANNELS;
    std::vector<TtNpfExpert> experts(TT_NPF_EXPERT_PLACES);
    for (uint32_t e = 0; e < routed; ++e) {
        experts[e] = {e % channels, npf_bench_expert_addr + e / channels * npf_bench_expert_stride};
    }
    for (uint32_t copy = 0; copy < 2u; ++copy) {
        experts[routed + copy] = {copy * channels / 2u,
                                  npf_bench_expert_addr + routed / channels * npf_bench_expert_stride};
    }
    return experts;
}

static_assert(TT_NPF_EXPERT_BYTES <= TT_BH_DRAM_CHANNELS * npf_bench_striped_span &&
              TT_NPF_WIDE_EXPERT_BYTES <= 2u * TT_BH_DRAM_CHANNELS * npf_bench_striped_span &&
              npf_bench_striped_span % 64u == 0u && TT_NPF_DOWN_BANKS % TT_BH_DRAM_CHANNELS == 0u &&
              TT_NPF_WIDE_DOWN_BANKS % TT_BH_DRAM_CHANNELS == 0u &&
              uint64_t(TT_DSV41_EXPERTS + 4u) * npf_bench_striped_span <=
                  ((TT_NPF_EXPERT_PLACES + TT_BH_DRAM_CHANNELS - 1u) / TT_BH_DRAM_CHANNELS + 1u) *
                      uint64_t(npf_bench_expert_stride));
// A striped expert's image as its channels' parts: its banks over the channels in turn from `channel`.
static std::array<std::vector<uint8_t>, TT_BH_DRAM_CHANNELS> npf_expert_parts(uint32_t channel, bool wide,
                                                                              const std::vector<uint8_t> &image) {
    constexpr uint32_t channels = TT_BH_DRAM_CHANNELS;
    if (image.size() != npf_bank_offset(npf_unit_banks(wide), wide)) {
        throw std::runtime_error("npf: a striped expert's image is not its banks'");
    }
    std::array<std::vector<uint8_t>, channels> parts;
    for (uint32_t b = 0; b < npf_unit_banks(wide); ++b) {
        std::vector<uint8_t> &part = parts[(channel + b) % channels];
        part.resize(npf_bank_stripe_offset(b, wide) + npf_bank_bytes(b, wide));
        std::copy_n(image.begin() + npf_bank_offset(b, wide), npf_bank_bytes(b, wide),
                    part.begin() + npf_bank_stripe_offset(b, wide));
    }
    return parts;
}

// An expert's image into `chip`'s DRAM at its place: whole in its channel, or a striped one's banks over the
// channels in turn.
static void npf_write_expert(TtSimApi &api, size_t chip, const TtNpfExpert &place, const std::vector<uint8_t> &image) {
    constexpr uint32_t channels = TT_BH_DRAM_CHANNELS;
    const uint32_t addr = place.addr & ~63u;
    const bool wide = place.addr & TT_NPF_EXPERT_WIDE;
    if (!(place.addr & TT_NPF_EXPERT_STRIPED)) {
        write_tile_bytes(api, chip, dram_endpoint(place.channel, 1u).coord, addr, image.data(), image.size());
        return;
    }
    const std::array<std::vector<uint8_t>, channels> parts = npf_expert_parts(place.channel, wide, image);
    for (uint32_t channel = 0; channel < channels; ++channel) {
        write_tile_bytes(api, chip, dram_endpoint(channel, 1u).coord, addr, parts[channel].data(),
                         parts[channel].size());
    }
}

// Lays the map for a run in place with `layers` layers' weights on a chip, one or more, and homes of `rows` rows
// (npf_bench_map).
void npf_bench_inplace(uint32_t layers, uint32_t rows) {
    if (layers == 0u || npf_bench_map(layers).end > 0xFF000000u) {
        throw std::runtime_error("npf in place: " + std::to_string(layers) + " layers' weights pass a channel's map");
    }
    if (rows > npf_inplace_rows) {
        throw std::runtime_error("npf in place: a home of " + std::to_string(rows) +
                                 " rows passes the map's stores by row, " + std::to_string(npf_inplace_rows) +
                                 " rows a home");
    }
    npf_bench = npf_bench_map(layers);
    npf_bench_laid = false;
}

// A map's stores by owner, every place taken from a channel in the map's order of owners here.
struct NpfBenchOwned {
    const char *owner, *name;
    NpfBenchStore NpfBenchMap::*store;
};
constexpr NpfBenchOwned npf_bench_owned[] = {
    {"weights", "layer_experts", &NpfBenchMap::layer_experts},
    {"weights", "upper_experts", &NpfBenchMap::upper_experts},
    {"weights", "experts_pad", &NpfBenchMap::experts_pad},
    {"weights", "dense", &NpfBenchMap::dense},
    {"weights", "wkv_weights", &NpfBenchMap::wkv_weights},
    {"weights", "q_weights", &NpfBenchMap::q_weights},
    {"weights", "oa_weights", &NpfBenchMap::oa_weights},
    {"weights", "ob_weights", &NpfBenchMap::ob_weights},
    {"weights", "wk", &NpfBenchMap::wk},
    {"weights", "rope", &NpfBenchMap::rope},
    {"tokens' table", "embed", &NpfBenchMap::embed},
    {"experts' records", "records", &NpfBenchMap::records},
    {"experts' records", "hidden", &NpfBenchMap::hidden},
    {"a lap's rows", "streams_in", &NpfBenchMap::streams_in},
    {"a lap's rows", "x_in", &NpfBenchMap::x_in},
    {"a lap's rows", "selections_in", &NpfBenchMap::selections_in},
    {"a lap's rows", "tokens", &NpfBenchMap::tokens},
    {"a lap's rows", "q", &NpfBenchMap::q},
    {"a lap's rows", "q_parts", &NpfBenchMap::q_parts},
    {"a lap's rows", "entries", &NpfBenchMap::entries},
    {"a lap's rows", "compress", &NpfBenchMap::compress},
    {"a lap's rows", "scan", &NpfBenchMap::scan},
    {"a lap's rows", "o", &NpfBenchMap::o},
    {"a lap's rows", "oa", &NpfBenchMap::oa},
    {"a lap's rows", "y_in", &NpfBenchMap::y_in},
    {"a lap's rows", "streams_next", &NpfBenchMap::streams_next},
    {"a lap's rows", "x_next", &NpfBenchMap::x_next},
    {"a lap's rows", "sections_next", &NpfBenchMap::sections_next},
    {"a lap's rows", "x", &NpfBenchMap::x},
    {"a lap's rows", "sections", &NpfBenchMap::sections},
    {"a lap's rows", "sums", &NpfBenchMap::sums},
    {"a lap's rows", "streams_out", &NpfBenchMap::streams_out},
    {"a lap's rows", "lists", &NpfBenchMap::lists},
    {"a lap's rows", "routes", &NpfBenchMap::routes},
    {"a lap's rows", "candidates", &NpfBenchMap::candidates},
    {"a lap's rows", "mixes", &NpfBenchMap::mixes},
    {"a lap's rows", "mixes_out", &NpfBenchMap::mixes_out},
    {"a lap's rows", "planes", &NpfBenchMap::planes},
    {"Engram's rows", "engram_x", &NpfBenchMap::engram_x},
    {"Engram's rows", "engram_kv", &NpfBenchMap::engram_kv},
    {"Engram's rows", "streams_added", &NpfBenchMap::streams_added},
    {"Engram's rows", "x_added", &NpfBenchMap::x_added},
    {"Engram's rows", "engram_carry", &NpfBenchMap::engram_carry},
    {"Engram's rows", "engram_ids", &NpfBenchMap::engram_ids},
    {"Engram's rows", "engram_out", &NpfBenchMap::engram_out},
    {"Engram's rows", "engram_in", &NpfBenchMap::engram_in},
    {"sessions' caches", "kv", &NpfBenchMap::kv},
    {"sessions' caches", "index", &NpfBenchMap::index},
    {"sessions' caches", "rings", &NpfBenchMap::rings},
    {"sessions' caches", "states", &NpfBenchMap::states},
    {"sessions' caches", "tables", &NpfBenchMap::tables},
    {"sessions' caches", "segments", &NpfBenchMap::segments},
    {"sessions' caches", "lap_segments", &NpfBenchMap::lap_segments},
    {"programs and plans", "programs", &NpfBenchMap::programs},
    {"programs and plans", "pairs", &NpfBenchMap::pairs},
    {"programs and plans", "pairs_out", &NpfBenchMap::pairs_out},
    {"programs and plans", "casts", &NpfBenchMap::casts},
    {"programs and plans", "table_sets", &NpfBenchMap::table_sets},
    {"programs and plans", "engram_lists", &NpfBenchMap::engram_lists},
    {"Engram's tables", "engram_tables", &NpfBenchMap::engram_tables},
    {"cache layer's weights", "cache_weights", &NpfBenchMap::cache_weights},
    {"a chunk's last rows kept", "x_kept", &NpfBenchMap::x_kept},
    {"a chunk's last rows kept", "streams_kept", &NpfBenchMap::streams_kept},
    {"upper scan", "block_masks", &NpfBenchMap::block_masks},
};

// The whole tables' marks (npf_tables_mark), each its address in the first channel and its bytes, and the store of
// `map` a mark falls in, or none: a run in place lays its stores over the marks' places.
static std::vector<std::array<uint32_t, 2>> npf_table_marks() {
    std::vector<std::array<uint32_t, 2>> marks;
    for (uint32_t j = 0; j < TT_NPF_TABLE_LOOKUPS; ++j) {
        marks.push_back({npf_table_row_dram(j, 0u), uint32_t(sizeof(Dsv41EngramRow))});
    }
    marks.push_back({TT_NPF_TABLE_EMBED_ADDR, TT_NPF_EMBED_BYTES});
    return marks;
}
static const char *npf_mark_store(const NpfBenchMap &map, const std::array<uint32_t, 2> &mark) {
    for (const NpfBenchOwned &entry : npf_bench_owned) {
        const NpfBenchStore &store = map.*entry.store;
        const uint64_t end = uint64_t(store.addr) + uint64_t(store.span) * store.places;
        if (mark[0] < end && uint64_t(mark[0]) + mark[1] > store.addr) {
            return entry.name;
        }
    }
    return nullptr;
}

// Prints `map` by owner, a line each: its MB a chip (a store's places in every channel), then each store's places,
// span and MB. Refuses a map with bytes no store here owns.
void npf_bench_map_print(const NpfBenchMap &map) {
    constexpr double chip_mb = double(TT_BH_DRAM_CHANNELS) / 1048576.0;
    uint64_t owned = 0, owner_bytes = 0;
    std::string stores;
    const size_t count = std::size(npf_bench_owned);
    for (size_t s = 0; s < count; ++s) {
        const NpfBenchOwned &entry = npf_bench_owned[s];
        const NpfBenchStore &store = map.*entry.store;
        const uint64_t bytes = uint64_t(store.span) * store.places;
        owned += bytes;
        owner_bytes += bytes;
        char text[96];
        std::snprintf(text, sizeof(text), "%s %s %u x 0x%x (%.1f)", stores.empty() ? "" : ",", entry.name, store.places,
                      store.span, double(bytes) * chip_mb);
        stores += text;
        if (s + 1u < count && std::strcmp(npf_bench_owned[s + 1u].owner, entry.owner) == 0) {
            continue;
        }
        std::printf("npf map, %s %.1f MB a chip:%s\n", entry.owner, double(owner_bytes) * chip_mb, stores.c_str());
        owner_bytes = 0;
        stores.clear();
    }
    if (map.layer_experts.addr + owned != map.end) {
        throw std::runtime_error("npf map: a store is not in the list by owner");
    }
    for (const std::array<uint32_t, 2> &mark : npf_table_marks()) {
        const char *store = npf_mark_store(map, mark);
        char text[96];
        std::snprintf(text, sizeof(text), "%s 0x%x in %s", stores.empty() ? "" : ",", mark[0], store ? store : "none");
        stores += text;
    }
    std::printf("npf map, the whole tables' marks in the first channel (written before a lay in place):%s\n",
                stores.c_str());
    std::printf("npf map, in all: %.1f MB a chip under the first store, the stores to %.1f MB of a chip's %.1f, "
                "%.1f MB past them that no store has\n",
                double(map.layer_experts.addr) * chip_mb, double(map.end) * chip_mb, double(0xFF000000u) * chip_mb,
                (double(0xFF000000u) - double(map.end)) * chip_mb);
}

static void npf_inplace_lists_print(const NpfBenchMap &map);
// The map of a run in place with `layers` layers' weights on a chip, by owner, and what of it a request's lists
// take (host only).
void npf_inplace_map_print(uint32_t layers) {
    if (layers == 0u) {
        throw std::runtime_error("npf in place: a map is of one layer's weights or more");
    }
    npf_bench_map_print(npf_bench_map(layers));
    npf_inplace_lists_print(npf_bench_map(layers));
}

// Layer `layer`'s experts as chip `chip` of a run in place holds them (npf_bench_map): the routed experts
// `placement` gives it a slot each, striped from the channels of their sides in turn, and the shared expert's
// copies after them, `wide` or not, from the first channel npf_bench_experts gives each; another chip's experts
// have no place, only their side. With `one_image` every expert is the one image, a copy a first channel.
static std::vector<TtNpfExpert> npf_inplace_experts(uint32_t chip, uint32_t layer, bool one_image, bool wide,
                                                    const NpfPlacement &placement) {
    constexpr uint32_t routed = TT_DSV41_EXPERTS;
    const bool upper = layer >= npf_inplace_copy_layers;
    const uint32_t slots = upper ? npf_inplace_upper_routed_slots : npf_inplace_routed_slots;
    const NpfBenchStore &store = upper ? npf_bench.upper_experts : npf_bench.layer_experts;
    const uint32_t place = upper ? layer - npf_inplace_copy_layers : layer;
    if (store.span == 0u || place >= store.places) {
        throw std::runtime_error("npf in place: layer " + std::to_string(layer) +
                                 "'s experts have no place in the map");
    }
    const std::vector<uint16_t> &held = placement.held.at(chip);
    if (held.size() > slots) {
        throw std::runtime_error("npf in place: a chip's experts pass its slots");
    }
    std::vector<TtNpfExpert> experts = npf_bench_experts();
    const std::vector<uint8_t> channels = npf_placement_channels(placement, chip);
    for (uint32_t e = 0; !one_image && e < routed; ++e) {
        experts[e].channel = placement.side.at(e) * (TT_BH_DRAM_CHANNELS / 2u);
    }
    for (uint32_t i = 0; !one_image && i < held.size(); ++i) {
        experts[held[i]].channel = channels[i];
    }
    for (uint32_t e = 0; e < TT_NPF_EXPERT_PLACES; ++e) {
        const bool shared = e >= routed;
        const uint32_t own = uint32_t(std::ranges::find(held, e) - held.begin());
        const uint32_t slot = one_image ? experts[e].channel : shared ? slots + 2u * (e - routed) : own;
        const uint32_t addr = (store.of(place) + slot * npf_bench_striped_span) |
                              TT_NPF_EXPERT_STRIPED | (shared && wide ? TT_NPF_EXPERT_WIDE : 0u);
        experts[e].addr = one_image || shared || own < held.size() ? addr : 0u;
    }
    return experts;
}

// The rows' routes into the chip's DRAM where the bench's stores say (TtNpfStores).
static void npf_write_routes(TtSimApi &api, size_t chip, const std::vector<TtNpfRoutes> &routes) {
    for (size_t first = 0; first < routes.size(); first += TT_NPF_ROUTES_CHUNK) {
        const uint32_t c = uint32_t(first / TT_NPF_ROUTES_CHUNK);
        write_tile_bytes(api, chip, dram_endpoint(c % TT_BH_DRAM_CHANNELS, 1u).coord,
                         npf_bench.routes.addr + c / TT_BH_DRAM_CHANNELS * TT_NOC_MAX_BULK_BYTES, routes.data() + first,
                         std::min(routes.size() - first, size_t(TT_NPF_ROUTES_CHUNK)) * sizeof(TtNpfRoutes));
    }
}

// A channel's endpoint for its tiles' reads by `slot`, and the one for their acknowledged writes. A layer chip's
// first NoC stopped whole with two endpoints of one row holding reads and acknowledged writes unanswered on two
// chips, as an endpoint of decode's did under its mix (constants.h): the two
// kinds are kept to endpoints of their own, the writes to a channel's first and the reads to its other two.
constexpr uint32_t npf_write_endpoint = 0u;
static uint32_t npf_read_coord(uint32_t channel, uint32_t slot) {
    const uint32_t e = slot % TT_BH_DRAM_ENDPOINTS;
    return dram_endpoint(channel, e == npf_write_endpoint ? TT_BH_DRAM_ENDPOINTS - 1u : e).coord;
}

// The bench's stores as the tile `worker` takes them (TtNpfStores): a channel's reads and writes through their
// endpoints (npf_read_coord), its units' records to the DRAM column east of it, the shared expert's copies
// `shared_rows` rows in turn; pass `pass`'s places of the bench's stores.
static TtNpfStores npf_bench_stores(const TensixWorker &worker, uint32_t shared_rows, uint32_t pass = 0u) {
    TtNpfStores stores{};
    for (uint32_t channel = 0; channel < TT_BH_DRAM_CHANNELS; ++channel) {
        for (uint32_t e = 0; e < TT_BH_DRAM_ENDPOINTS; ++e) {
            stores.read[channel][e] = npf_read_coord(channel, e);
        }
        stores.write[channel] = dram_endpoint(channel, npf_write_endpoint).coord;
    }
    stores.x_addr = npf_bench.x.of(pass);
    stores.sections_addr = npf_bench.sections.of(pass);
    stores.streams_addr = npf_bench.streams.of(pass);
    stores.streams_out_addr = npf_bench.streams_out.of(pass);
    stores.mixes_addr = npf_bench.mixes.of(pass);
    stores.record_addr = npf_bench.records.of(pass);
    stores.sum_addr = npf_bench.sums.of(pass);
    stores.routes_addr = npf_bench.routes.of(pass);
    stores.candidates_addr = npf_bench.candidates.of(pass);
    stores.q_addr = npf_bench.q.of(pass);
    stores.entries_addr = npf_bench.entries.of(pass);
    stores.rope_addr = npf_bench.rope.addr;
    stores.segments_addr = npf_bench.segments.of(pass);
    stores.o_addr = npf_bench.o.of(pass);
    stores.oa_addr = npf_bench.oa.of(pass);
    stores.selected_addr = npf_bench.selections.of(pass);
    stores.compress_addr = npf_bench.compress.of(pass);
    stores.tokens_addr = npf_bench.tokens.of(pass);
    stores.scan_addr = npf_bench.scan.of(pass);
    stores.q_parts_addr = npf_bench.q_parts.of(pass);
    stores.hidden_addr = npf_bench.hidden.addr;
    stores.pairs_cut = npf_pairs_cut;
    stores.home_rows = npf_home_rows;
    stores.shared_rows = shared_rows;
    stores.column = (dram_endpoint(0u, 0u).x < npf_dram_east_x) == (worker.x < npf_dram_east_x) ? 1u : 0u;
    return stores;
}

// The pass a table of stores starts at: a program's entry's own, whose job takes the table's first (a job with no
// plan tile's go).
static uint32_t npf_stores_first = 0;

// The bench's stores of every pass as a tile of a plan tile's passes takes them (TT_NPF_STORE_PLACES).
static std::array<TtNpfStores, TT_NPF_STORE_PLACES> npf_bench_store_table(const TensixWorker &worker,
                                                                          uint32_t shared_rows) {
    std::array<TtNpfStores, TT_NPF_STORE_PLACES> table;
    for (uint32_t pass = 0; pass < TT_NPF_STORE_PLACES; ++pass) {
        table[pass] = npf_bench_stores(worker, shared_rows, npf_stores_first + pass);
    }
    return table;
}

// The stores of a tile of stage `stage` of a layer (npf_plan.h): the first mixes and site take the streams that
// come in and the sublayer's output, the second the streams the first site made and the rows' sums, and its site
// makes the streams and the x that go on. The q tiles take the attention's x, and wo_b's tiles make the sublayer's
// output.
static std::array<TtNpfStores, TT_NPF_STORE_PLACES>
npf_bench_stage_stores(const TensixWorker &worker, uint32_t stage, bool device_in, bool selects, bool adds = false) {
    std::array<TtNpfStores, TT_NPF_STORE_PLACES> table = npf_bench_store_table(worker, TT_NPF_UNIT_ROWS);
    for (uint32_t place = 0; place < TT_NPF_STORE_PLACES; ++place) {
        TtNpfStores &stores = table[place];
        const uint32_t pass = npf_stores_first + place;
        // The layer's inputs where its rows-in tiles write them, a place a pass, or where the host does.
        const bool reads_x = stage == TT_NPF_STAGE_Q || stage == TT_NPF_STAGE_COMPRESS || stage == TT_NPF_STAGE_IN ||
                             stage == TT_NPF_STAGE_EMBED;
        if (device_in) {
            stores.streams_addr = npf_bench.streams_in.of(pass);
        }
        // The selections where tiles write them, a lander or (`selects`) scan tiles.
        if (device_in || selects) {
            stores.selected_addr = npf_bench.selections_in.of(pass);
        }
        if (device_in && reads_x) {
            stores.x_addr = npf_bench.x_in.of(pass);
        }
        if (stage == TT_NPF_STAGE_SITE_IN || stage == TT_NPF_STAGE_OB) {
            stores.sum_addr = npf_bench.y_in.of(pass);
        }
        if (!device_in && reads_x) {
            stores.x_addr = npf_bench.x_attn.of(pass);
        }
        if (stage == TT_NPF_STAGE_MIX_OUT || stage == TT_NPF_STAGE_SITE_OUT) {
            stores.streams_addr = npf_bench.streams_out.of(pass);
            stores.mixes_addr = npf_bench.mixes_out.of(pass);
        }
        if (stage == TT_NPF_STAGE_SITE_OUT) {
            stores.streams_out_addr = npf_bench.streams_next.of(pass);
            stores.x_addr = npf_bench.x_next.of(pass);
            stores.sections_addr = npf_bench.sections_next.of(pass);
        }
        // A sender takes what the last site makes, or (`adds`) Engram's after it.
        if (stage == TT_NPF_STAGE_OUT) {
            stores.streams_addr = (adds ? npf_bench.streams_added : npf_bench.streams_next).of(pass);
            stores.x_addr = (adds ? npf_bench.x_added : npf_bench.x_next).of(pass);
        }
        // Engram's wkv tiles make the rows' values and keys of their x; its site tiles take those with the last
        // site's streams and mixes.
        if (stage == TT_NPF_STAGE_WKV) {
            stores.oa_addr = npf_bench.engram_x.of(pass);
        }
        if (stage == TT_NPF_STAGE_WKV || stage == TT_NPF_STAGE_ENGRAM) {
            stores.sum_addr = npf_bench.engram_kv.of(pass);
        }
        if (stage == TT_NPF_STAGE_ENGRAM) {
            stores.streams_addr = npf_bench.streams_next.of(pass);
            stores.mixes_addr = npf_bench.mixes_out.of(pass);
            stores.streams_out_addr = npf_bench.streams_added.of(pass);
            stores.x_addr = npf_bench.x_added.of(pass);
            stores.sections_addr = npf_bench.sections_next.of(pass);
        }
    }
    return table;
}

// A streams record's mark (TT_NPF_STREAMS_MARK_WORD), and whether it is an image row's.
static void npf_streams_mark(uint8_t *record, uint32_t mark) {
    std::memcpy(record + TT_NPF_STREAMS_VALUES_BYTES + 4u * TT_NPF_STREAMS_MARK_WORD, &mark, 4u);
}
static uint32_t npf_streams_marked(const uint8_t *record) {
    uint32_t mark;
    std::memcpy(&mark, record + TT_NPF_STREAMS_VALUES_BYTES + 4u * TT_NPF_STREAMS_MARK_WORD, 4u);
    return mark;
}

// A pass's rows in a chip's DRAM as the units gather them and again as the router tiles read them (TtNpfStores):
// row r's x (random: exponents from 119, no datum a negative zero) and its scale.
struct NpfStore {
    std::vector<uint8_t> x;
    std::vector<float> scales;

    NpfStore(uint32_t rows, std::mt19937 &random) : x(size_t(rows) * TT_NPF_ROW_X_BYTES), scales(rows) {
        for (size_t i = 0; i < x.size(); ++i) {
            const uint8_t datum = uint8_t(random());
            x[i] = i % TT_NPF_ROW_X_BYTES < TT_DSV41_GATE_UP_K_TILES ? uint8_t(119u + random() % 9u)
                   : datum == 0x80u                                  ? 0u
                                                                     : datum;
        }
        for (float &scale : scales) {
            scale = 0.5f + float(random() % 4096u) / 4096.0f;
        }
    }
    NpfStore(std::vector<uint8_t> rows_x, std::vector<float> rows_scales)
        : x(std::move(rows_x)), scales(std::move(rows_scales)) {}
    uint32_t rows() const {
        return uint32_t(scales.size());
    }
    // A bench's image rows: of every 64 a whole piece of a router's batch and parts of the two beside it.
    static constexpr bool image(uint32_t row) {
        return row % 64u >= 1u && row % 64u < 23u;
    }
    // Batch b as the router tiles read it (TT_NPF_BATCH_X_BYTES): a slice's section the rows' exponents of it and
    // then their datums, then the rows' scales and marks.
    std::vector<uint8_t> batch_x(uint32_t b) const {
        constexpr uint32_t batch = TT_NPF_ROUTER_BATCH, slices = TT_DSV41_BLOCK_CHIPS, slice = TT_DSV41_SLICE;
        constexpr uint32_t slice_exps = TT_DSV41_SLICE_EXPONENTS, exps = TT_DSV41_GATE_UP_K_TILES;
        static_assert(TT_DSV41_ROUTER_X_BYTES == TT_DSV41_ROUTER_X_EXPONENTS + batch * slice &&
                      TT_DSV41_ROUTER_X_EXPONENTS == batch * slice_exps && exps == slices * slice_exps);
        std::vector<uint8_t> one(TT_NPF_BATCH_X_BYTES);
        for (uint32_t r = 0; r < batch && b * batch + r < rows(); ++r) {
            const uint8_t *record = x.data() + size_t(b * batch + r) * TT_NPF_ROW_X_BYTES;
            for (uint32_t s = 0; s < slices; ++s) {
                uint8_t *section = one.data() + s * TT_DSV41_ROUTER_X_BYTES;
                std::memcpy(section + r * slice_exps, record + s * slice_exps, slice_exps);
                std::memcpy(section + TT_DSV41_ROUTER_X_EXPONENTS + r * slice, record + exps + s * slice, slice);
            }
            std::memcpy(one.data() + slices * TT_DSV41_ROUTER_X_BYTES + r * 4u, &scales[b * batch + r], 4u);
            uint32_t &marks = ((uint32_t *)(one.data() + slices * TT_DSV41_ROUTER_X_BYTES +
                                            TT_NPF_BATCH_MARKS_AT))[r / TT_NPF_SITE_GRAIN];
            marks |= image(b * batch + r) ? 1u << r % TT_NPF_SITE_GRAIN : 0u;
        }
        return one;
    }
    // Into the chip's DRAM where the bench's stores of pass `pass` say.
    void write(TtSimApi &api, size_t chip, uint32_t pass = 0u) const {
        for (uint32_t channel = 0; channel < bh_dram_channels; ++channel) {
            std::vector<uint8_t> bytes;
            for (uint32_t row = channel; row < rows(); row += uint32_t(bh_dram_channels)) {
                bytes.insert(bytes.end(), x.begin() + size_t(row) * TT_NPF_ROW_X_BYTES,
                             x.begin() + size_t(row + 1u) * TT_NPF_ROW_X_BYTES);
                bytes.resize(bytes.size() + TT_NPF_ROW_BYTES - TT_NPF_ROW_X_BYTES);
                std::memcpy(bytes.data() + bytes.size() - (TT_NPF_ROW_BYTES - TT_NPF_ROW_X_BYTES), &scales[row], 4u);
            }
            write_tile_bytes(api, chip, dram_endpoint(channel, 1u).coord, npf_bench.x.of(pass), bytes.data(),
                             bytes.size());
        }
        for (uint32_t channel = 0; channel < bh_dram_channels; ++channel) {
            std::vector<uint8_t> bytes;
            for (uint32_t b = channel; b * TT_NPF_ROUTER_BATCH < rows(); b += uint32_t(bh_dram_channels)) {
                const std::vector<uint8_t> one = batch_x(b);
                bytes.insert(bytes.end(), one.begin(), one.end());
            }
            if (!bytes.empty()) {
                write_tile_bytes(api, chip, dram_endpoint(channel, 1u).coord, npf_bench.sections.of(pass), bytes.data(),
                                 bytes.size());
            }
        }
    }
    // Row `row`'s BF16 values of the K, [k].
    std::vector<uint16_t> token(uint32_t row) const {
        constexpr uint32_t dim = TT_MVMUL_TILE_DIM, chunks = TT_DSV41_GATE_UP_K_TILES;
        const uint8_t *record = x.data() + size_t(row) * TT_NPF_ROW_X_BYTES;
        std::vector<uint16_t> values(chunks * dim);
        for (uint32_t i = 0; i < values.size(); ++i) {
            values[i] = dsv41_bfp8_value(record[i / dim], record[chunks + i]);
        }
        return values;
    }
};

// A unit's routes (each a row of the pass, its rank and its weight) and its list as DRAM holds it (TtNpfRoute), the
// slots past its own the last one again.
struct NpfUnitRows {
    std::vector<uint32_t> rows, ranks;
    std::vector<float> weights;

    std::vector<uint8_t> list() const {
        std::vector<uint8_t> bytes(TT_NPF_UNIT_LIST_BYTES);
        for (uint32_t i = 0; i < TT_NPF_UNIT_ROWS; ++i) {
            const uint32_t slot = std::min(i, uint32_t(rows.size()) - 1u);
            const TtNpfRoute route{rows[slot] | ranks[slot] << TT_NPF_ROUTE_RANK, weights[slot]};
            std::memcpy(bytes.data() + i * sizeof(TtNpfRoute), &route, sizeof(route));
        }
        return bytes;
    }
    // The rows a unit of these computes: whole blocks.
    uint32_t unit_rows() const {
        return (uint32_t(rows.size()) + TT_MVMUL_TILE_DIM - 1u) / TT_MVMUL_TILE_DIM * TT_MVMUL_TILE_DIM;
    }
};

// The lists of a bench's units in DRAM, list k in channel k % 8: collected, then written a channel at a time.
struct NpfLists {
    std::vector<std::vector<uint8_t>> channels = std::vector<std::vector<uint8_t>>(bh_dram_channels);
    uint32_t count = 0;

    // Adds a unit's list and sets where the unit reads it.
    void add(const std::vector<uint8_t> &list, TtNpfUnit &unit) {
        const uint32_t channel = count % uint32_t(bh_dram_channels), index = count / uint32_t(bh_dram_channels);
        unit.rows_coord = npf_read_coord(channel, index);
        unit.rows_addr = npf_bench.lists.addr + index * TT_NPF_UNIT_LIST_BYTES;
        channels[channel].insert(channels[channel].end(), list.begin(), list.end());
        ++count;
    }
    void write(TtSimApi &api, size_t chip) const {
        for (uint32_t channel = 0; channel < bh_dram_channels; ++channel) {
            if (!channels[channel].empty()) {
                write_tile_bytes(api, chip, dram_endpoint(channel, 1u).coord, npf_bench.lists.addr,
                                 channels[channel].data(), channels[channel].size());
            }
        }
    }
};

// A load's write to its tile's L1. While a program's entry is built (NpfPrograms::add) the bytes are kept as the
// entry's loads, which the tile reads from DRAM when it comes to the entry.
struct NpfL1Write {
    uint32_t addr;
    std::vector<uint8_t> bytes;
};
static std::vector<NpfL1Write> *npf_l1_kept = nullptr;
static void npf_l1_write(TtSimApi &api, size_t chip, uint32_t coord, uint64_t addr, const void *data, size_t bytes) {
    if (npf_l1_kept == nullptr) {
        write_tile_bytes(api, chip, coord, addr, data, bytes);
        return;
    }
    npf_l1_kept->push_back(
        {uint32_t(addr), std::vector<uint8_t>((const uint8_t *)data, (const uint8_t *)data + bytes)});
}

// A chip's program tiles' tables (TtNpfProgramJob) as a launch lays them in DRAM: tile t's entries in channel
// t % 8 after the loads' bytes, which are one copy of each distinct run in the channels in turn.
// Keep 50 MiB of the existing 54 MiB for the wide image. Put the
// first narrow load lines in the other 4 MiB. The rest of the loads
// and every tile's contiguous table go after the two slots of pull lists.
struct NpfPrograms {
    static constexpr uint32_t wide_limit = 50u << 20, spill = 4u << 20;
    bool narrow = false, paired = false;
    uint32_t address(uint32_t offset) const {
        if (!narrow) return base + offset;
        if (offset < spill) return base + wide_limit + offset;
        const uint64_t after_lists = ((npf_bench.end + 65535ull) & ~65535ull) + 4ull * TT_NPF_PULL_LIST_BYTES;
        const uint64_t addr = after_lists + offset - spill;
        if (addr >= TT_BH_DRAM_CHANNEL_BYTES) throw std::runtime_error("npf: short table exceeds DRAM");
        return uint32_t(addr);
    }
    uint32_t base;
    std::vector<std::vector<TtNpfProgramEntry>> tables;
    std::array<std::vector<uint8_t>, bh_dram_channels> channels;
    std::map<std::vector<uint8_t>, TtNpfProgramLoad> placed;
    uint32_t runs = 0;

    NpfPrograms(uint32_t at, size_t tiles) : base(at), tables(tiles) {}

    // The place of `bytes` in DRAM, whole lines.
    TtNpfProgramLoad place(const std::vector<uint8_t> &bytes) {
        const auto found = placed.find(bytes);
        if (found != placed.end()) {
            return found->second;
        }
        const uint32_t channel = runs % uint32_t(bh_dram_channels);
        auto &data = channels[channel];
        if (narrow && data.size() < spill && data.size() + bytes.size() > spill) data.resize(spill);
        const TtNpfProgramLoad load{npf_read_coord(channel, 1u + runs / uint32_t(bh_dram_channels) % 2u),
                                    address(uint32_t(channels[channel].size())), 0u, uint32_t(bytes.size())};
        ++runs;
        channels[channel].insert(channels[channel].end(), bytes.begin(), bytes.end());
        placed.emplace(bytes, load);
        return load;
    }

    // Tile `tile`'s next entry, the job `load` returns for the tile's turn `turn` (0: none): what `load` writes to
    // the tile's L1 becomes the entry's loads, whole lines, writes that share a line one load.
    template<typename Load> void add(uint32_t tile, uint32_t turn, uint32_t go_word, Load &&load) {
        std::vector<NpfL1Write> kept;
        npf_l1_kept = &kept;
        TtNpfProgramEntry entry{};
        try {
            const auto made = load();
            static_assert(sizeof(made) <= sizeof(entry.job));
            std::memcpy(entry.job, &made, sizeof(made));
            entry.cycles_addr = made.cycles_addr;
        } catch (...) {
            npf_l1_kept = nullptr;
            throw;
        }
        npf_l1_kept = nullptr;
        std::vector<NpfL1Write> lines;
        for (const NpfL1Write &one : kept) {
            if (one.bytes.empty()) {
                continue;
            }
            const uint32_t from = one.addr / 64u * 64u;
            const uint32_t to = (one.addr + uint32_t(one.bytes.size()) + 63u) / 64u * 64u;
            const auto shared = std::find_if(lines.begin(), lines.end(), [&](const NpfL1Write &line) {
                return from < line.addr + line.bytes.size() && line.addr < to;
            });
            if (shared == lines.end()) {
                lines.push_back({from, std::vector<uint8_t>(to - from)});
                std::copy(one.bytes.begin(), one.bytes.end(), lines.back().bytes.begin() + (one.addr - from));
                continue;
            }
            const uint32_t lo = std::min(from, shared->addr);
            const uint32_t hi = std::max(to, shared->addr + uint32_t(shared->bytes.size()));
            std::vector<uint8_t> both(hi - lo);
            std::copy(shared->bytes.begin(), shared->bytes.end(), both.begin() + (shared->addr - lo));
            std::copy(one.bytes.begin(), one.bytes.end(), both.begin() + (one.addr - lo));
            *shared = {lo, std::move(both)};
        }
        if (lines.size() > TT_NPF_PROGRAM_LOADS) {
            throw std::runtime_error("npf program: an entry of " + std::to_string(lines.size()) + " loads, over " +
                                     std::to_string(TT_NPF_PROGRAM_LOADS));
        }
        for (const NpfL1Write &line : lines) {
            TtNpfProgramLoad at = place(line.bytes);
            at.to = line.addr;
            entry.load[entry.loads++] = at;
        }
        entry.turn = turn;
        entry.go_word = go_word;
        tables.at(tile).push_back(entry);
    }

    // Tile `tile`'s last entry's job takes the lap in its word `lap_word` and the laps of the table's rounds before
    // in its word `loop_word`, where it has them (TtNpfProgramEntry).
    void laps(uint32_t tile, uint32_t lap_word, uint32_t loop_word) {
        tables.at(tile).back().lap_word = lap_word;
        tables.at(tile).back().loop_word = loop_word;
    }

    // Tile `tile`'s next entry no job: turn `turn` answered.
    void idle(uint32_t tile, uint32_t turn) {
        TtNpfProgramEntry entry{};
        entry.turn = turn;
        tables.at(tile).push_back(entry);
    }

    // Where tile `tile`'s table is.
    TtNpfAt table(uint32_t tile) const {
        const uint32_t channel = tile % uint32_t(bh_dram_channels);
        uint32_t addr = address(uint32_t(channels[channel].size()));
        for (uint32_t t = channel; t < tile; t += uint32_t(bh_dram_channels)) {
            addr += uint32_t(tables[t].size() * sizeof(TtNpfProgramEntry));
        }
        return {npf_read_coord(channel, 1u + tile / uint32_t(bh_dram_channels) % 2u), addr};
    }

    // The loads' bytes and the tables to DRAM; returns the most bytes of a channel.
    size_t write(TtSimApi &api, size_t chip) const {
        size_t most = 0;
        for (uint32_t channel = 0; channel < bh_dram_channels; ++channel) {
            std::vector<uint8_t> bytes = channels[channel];
            for (size_t t = channel; t < tables.size(); t += bh_dram_channels) {
                const uint8_t *entries = (const uint8_t *)tables[t].data();
                bytes.insert(bytes.end(), entries, entries + tables[t].size() * sizeof(TtNpfProgramEntry));
            }
            if (bytes.size() > npf_bench.programs.span ||
                (paired && (wide_limit + spill > npf_bench.programs.span ||
                            (narrow ? channels[channel].size() < spill : bytes.size() > wide_limit)))) {
                throw std::runtime_error("npf program: a channel's tables and loads pass the bench's room");
            }
            const auto coord = dram_endpoint(channel, 1u).coord;
            if (narrow) {
                (void)address(uint32_t(bytes.size() - 1u));
                write_tile_bytes(api, chip, coord, address(0), bytes.data(), spill);
                write_tile_bytes(api, chip, coord, address(spill), bytes.data() + spill, bytes.size() - spill);
            } else {
                write_tile_bytes(api, chip, coord, base, bytes.data(), bytes.size());
            }
            most = std::max(most, bytes.size());
        }
        return most;
    }

    // Tile `tile`'s job of its table's `laps` laps `rounds` times over: the table must hold `turns` turns a lap.
    TtNpfProgramJob job(uint32_t tile, uint32_t laps, uint32_t turns, uint32_t done_coord, uint32_t done_addr,
                        uint32_t cycles_addr, uint32_t rounds) const {
        const TtNpfAt at = table(tile);
        const uint32_t entries = uint32_t(tables[tile].size());
        if (entries == 0u || entries % laps || rounds == 0u) {
            throw std::runtime_error("npf program: a tile's table is not " + std::to_string(laps) + " laps");
        }
        // The tile and its pacer count a run's entries and turns in 32 bits.
        if (uint64_t(laps) * rounds * std::max(entries / laps, turns) > UINT32_MAX) {
            throw std::runtime_error("npf program: a run of " + std::to_string(rounds) + " rounds of " +
                                     std::to_string(laps) + " laps passes a tile's 32-bit count of its entries or turns");
        }
        return {ep32_nonce(),
                0,
                TT_EP32_KIND_NPF_PROGRAM,
                entries / laps,
                laps * rounds,
                turns,
                at.coord,
                at.addr,
                done_coord,
                done_addr,
                cycles_addr,
                rounds > 1u ? laps : 0u};
    }
};

// A pacer tile's operands in L1: its tiles' coords, their answers, a lap's turns' times, its cycles, every lap's
// turns' two words and its census, and what it plans a lap's expert stage from (a plan tile's: the stores, the
// experts and the layout), then its work. `landed` is a line a layer that the pacer does not read: the word of a
// copy of one of the layer's experts cast to the chip, there once the copy is whole in its slot (npf_copy_cast).
struct NpfPacerPlace {
    uint32_t coords, done, times, cycles, start, laps, census, landed, stores, experts, layout, marks, work, work_bytes;
};
constexpr uint32_t npf_pacer_turns = 32u;
// The laps of a run whose turns a pacer keeps (TtNpfPacerJob's laps_addr): a longer run's last ones.
constexpr uint32_t npf_pacer_kept_laps = TT_NPF_PACER_KEPT_LAPS;
// The layers whose experts a pacer has places for (TtNpfPacerJob's layers).
constexpr uint32_t npf_pacer_layers = 40u;
// A gate's marks: a line a (chip, lane) (TtNpfCastPlanJob).
constexpr uint32_t npf_pacer_marks = TT_EP32_CHIPS * EthGrid::lanes;
static_assert(npf_pacer_marks == TT_NPF_PACER_MARKS);
constexpr uint32_t npf_pacer_marks_at(uint32_t marks, uint32_t gate) {
    return marks + gate * npf_pacer_marks * 64u;
}
constexpr NpfPacerPlace npf_pacer_place() {
    NpfPacerPlace at{};
    at.coords = TT_EP32_INPUT_ADDR;
    at.done = at.coords + TT_NPF_PACER_TILES * 4u;
    at.times = at.done + TT_NPF_PACER_TILES * uint32_t(sizeof(TtNpfGo));
    at.cycles = at.times + npf_pacer_turns * 64u;
    at.start = at.cycles + 64u;
    at.laps = at.start + 64u;
    at.census = at.laps + npf_pacer_kept_laps * npf_pacer_turns * 16u;
    at.landed = at.census + npf_pacer_kept_laps * TT_NPF_CENSUS_WORDS * 4u;
    at.stores = at.landed + npf_pacer_layers * 64u;
    at.experts = at.stores + TT_NPF_STORE_PLACES * uint32_t(sizeof(TtNpfStores));
    at.layout =
        at.experts + (npf_pacer_layers * TT_NPF_EXPERT_PLACES * uint32_t(sizeof(TtNpfExpert)) + 63u) / 64u * 64u;
    at.marks = at.layout + uint32_t(sizeof(TtNpfLayout));
    at.work = npf_pacer_marks_at(at.marks, TT_NPF_PACER_GATES);
    at.work_bytes = TT_EP32_OUTPUT_END - at.work;
    return at;
}
// A pacer's work holds a lap's plan (npf_pacer's lay of it): its gos, the plan, the two tables, every home's list
// of pairs whole and two chunks, then room to sort a place's longest run, every row of every home. It holds them
// with a sixth gate's marks ahead of the work area too.
constexpr uint32_t npf_pacer_gates_most = 6u;
static_assert(TT_NPF_PACER_GATES <= npf_pacer_gates_most &&
              npf_pacer_place().work_bytes - (npf_pacer_gates_most - TT_NPF_PACER_GATES) * npf_pacer_marks * 64u >=
                  TT_NPF_PACER_WORK_BYTES + (sizeof(NpfPlan) + 63u) / 64u * 64u +
                      2u * (((TT_NPF_EXPERT_PLACES + 1u) * 4u + 63u) / 64u * 64u) +
                      TT_EP32_CHIPS * npf_pairs_slot_bytes(npf_inplace_rows) + 2u * TT_NOC_MAX_BULK_BYTES +
                      std::max<size_t>(2u * TT_NOC_MAX_BULK_BYTES,
                                       TT_EP32_CHIPS * npf_inplace_rows * sizeof(TtNpfRoute)));
// A lap's turn as a pacer tile timed it (TtNpfPacerJob's times_addr).
struct NpfTurnTime {
    uint32_t given, answered, longest, sum, waited, loaded, planned, gated;
    // The longest job's cycles after its first, as its kernel leaves them (TtNpfProgramEntry's cycles_addr).
    uint32_t parts[8];
};
static_assert(sizeof(NpfTurnTime) == 64u);

// A pacer's gates across chips, by the casts whose marks each waits for: the dispatch's x, the combine's records,
// the dispatch's pairs, which a chip of a lane has from another by one lane only, and the window's entries of the
// home before in a request, and a source layer's new cache entries of every other home; and Engram's blocks of a
// module's lap from every other chip's halves.
constexpr uint32_t npf_gate_dispatch = 0, npf_gate_combine = 1, npf_gate_pairs = 2, npf_gate_window = 3;
constexpr uint32_t npf_gate_entries = 4;
constexpr uint32_t npf_gate_blocks = 5;

// What a pacer tile plans a lap's expert stage from: the turn it is, a lap's rows, and a plan tile's stores,
// experts and layout.
struct NpfPacerExperts {
    uint32_t turn, rows;
    std::array<TtNpfStores, TT_NPF_STORE_PLACES> stores;
    std::vector<TtNpfExpert> experts;
    TtNpfLayout layout;
    // In place across chips: this chip of the run's `chips`, the mask of those whose pairs it plans from (the
    // run's homes), and its gates by what they wait for (npf_gate_*): the turn each holds for the mark of every
    // other chip of its mask, late or not (TtNpfPacerGate), its lines starting at the mark `marked`.
    uint32_t chip = 0, chips = 0, homes = 0;
    struct Gate {
        uint32_t turn = 0, chips = 0;
        bool late = false;
        uint32_t marked = 0;
    };
    std::array<Gate, TT_NPF_PACER_GATES> gates{};
    // The units in parts (TtNpfPacerJob's unit_parts), or 0.
    uint32_t unit_parts = 0;
    // The layers `experts` holds the places of, one after another: lap l plans from those of layer l % layers.
    uint32_t layers = 1;
    // Whether the pacer waits for the host's start word before its first turn (TtNpfPacerJob's start_addr).
    bool started = false;
    // Whether each chunk's first turn waits for the host's post of the chunk (TtNpfPacerJob's post_addr).
    bool posted = false;
    // With `posted`, the laps a chunk of the programs' table holds where the posts name their laps (TtNpfPacerJob's
    // chunk_laps), or 0: a post is a chunk.
    uint32_t chunk_laps = 0;
    // With `chunk_laps`, a chunk's laps after its `layers` that have no expert stage (TtNpfPacerJob's ring_laps).
    uint32_t ring_laps = 0;
};

// Loads the held tile `worker` as the pacer of the program tiles at `coords` and returns its job; with `experts` it
// plans their expert stage.
static TtNpfPacerJob npf_pacer_load(TtSimApi &api, size_t chip, const TensixWorker &worker,
                                    const std::vector<uint32_t> &coords, uint32_t turns, uint32_t laps,
                                    const NpfPacerExperts *experts = nullptr) {
    constexpr NpfPacerPlace at = npf_pacer_place();
    if (coords.size() > TT_NPF_PACER_TILES || turns == 0u || turns > npf_pacer_turns) {
        throw std::runtime_error("npf pacer: " + std::to_string(coords.size()) + " tiles and " + std::to_string(turns) +
                                 " turns a lap, over its room");
    }
    const std::vector<uint8_t> zeros(at.stores - at.done);
    write_tile_bytes(api, chip, worker.coord, at.coords, coords.data(), coords.size() * 4u);
    write_tile_bytes(api, chip, worker.coord, at.done, zeros.data(), zeros.size());
    // No gate's marks are waited for (the last mark) until a gate is laid.
    const std::vector<uint32_t> unmarked(TT_NPF_PACER_GATES * npf_pacer_marks * 16u, ~0u);
    write_tile_bytes(api, chip, worker.coord, at.marks, unmarked.data(), unmarked.size() * 4u);
    TtNpfPacerJob job{ep32_nonce(),
                      0,
                      TT_EP32_KIND_NPF_PACER,
                      uint32_t(coords.size()),
                      turns,
                      laps,
                      at.coords,
                      at.done,
                      at.times,
                      at.work,
                      at.work_bytes,
                      at.cycles,
                      0u,
                      0u,
                      0u,
                      0u,
                      0u,
                      0u,
                      0u,
                      {},
                      0u,
                      0u,
                      1u,
                      0u,
                      at.laps,
                      at.census,
                      0u,
                      0u,
                      0u,
                      0u};
    if (experts == nullptr) {
        return job;
    }
    if (experts->layers == 0u || experts->layers > npf_pacer_layers ||
        experts->experts.size() != size_t(experts->layers) * TT_NPF_EXPERT_PLACES ||
        experts->layout.tiles * std::max(experts->unit_parts, 1u) > coords.size()) {
        throw std::runtime_error("npf pacer: its plan's experts are its layers' places and its units tiles the "
                                 "first of its program tiles");
    }
    if (experts->chunk_laps && (!experts->posted || experts->chunk_laps < experts->layers + experts->ring_laps)) {
        throw std::runtime_error("npf pacer: posts that name their laps are a posted run's, a chunk of the table " +
                                 std::to_string(experts->chunk_laps) + " laps, its " +
                                 std::to_string(experts->layers) + " layers' and " +
                                 std::to_string(experts->ring_laps) + " ring laps or more");
    }
    if (experts->ring_laps && !experts->chunk_laps) {
        throw std::runtime_error("npf pacer: laps with no expert stage are a run's whose posts name their laps");
    }
    write_tile_bytes(api, chip, worker.coord, at.stores, experts->stores.data(), sizeof(experts->stores));
    write_tile_bytes(api, chip, worker.coord, at.experts, experts->experts.data(),
                     experts->experts.size() * sizeof(TtNpfExpert));
    write_tile_bytes(api, chip, worker.coord, at.layout, &experts->layout, sizeof(experts->layout));
    job.experts_turn = experts->turn;
    job.rows = experts->rows;
    job.stores_addr = at.stores;
    job.experts_addr = at.experts;
    job.layout_addr = at.layout;
    job.unit_parts = experts->unit_parts;
    job.layers = experts->layers;
    job.start_addr = experts->started ? at.start : 0u;
    job.post_addr = experts->posted ? at.start + 4u * TT_NPF_POST_COUNT_WORD : 0u;
    job.chunk_laps = experts->chunk_laps;
    job.ring_laps = experts->ring_laps;
    if (experts->chips == 0u) {
        return job;
    }
    if (experts->chips > TT_EP32_CHIPS) {
        throw std::runtime_error("npf pacer: its chips pass its room");
    }
    // A gate's marks start clear but this chip's own and those of chips that are not the gate's, which no cast
    // leaves; a chip's pairs come by one lane.
    for (uint32_t g = 0; g < TT_NPF_PACER_GATES; ++g) {
        const NpfPacerExperts::Gate &gate = experts->gates[g];
        std::vector<uint32_t> marks(npf_pacer_marks * 16u);
        for (uint32_t m = 0; m < npf_pacer_marks; ++m) {
            const uint32_t of = m / EthGrid::lanes, lane = m % EthGrid::lanes;
            const bool waited = of != experts->chip && (gate.chips >> of & 1u) &&
                                (g != npf_gate_pairs || lane == (of + experts->chip) % EthGrid::lanes);
            marks[m * 16u] = waited ? gate.marked : ~0u;
        }
        write_tile_bytes(api, chip, worker.coord, npf_pacer_marks_at(at.marks, g), marks.data(), marks.size() * 4u);
        job.gate[g] = {gate.turn, npf_pacer_marks_at(at.marks, g), npf_pacer_marks, gate.late};
    }
    job.pairs_addr = npf_bench.pairs.addr;
    job.chips = experts->chips;
    job.homes = experts->homes;
    job.chip = experts->chip;
    return job;
}

// A chip of a run in place across chips (tt_npf_cast.cpp): which of the run's chips it is, its cast tiles a cast,
// its pumps as its producers take them, the tiles the grid's hubs hold on it, and `hubs`, which loads and starts
// those hubs once the chip's pacer is known, their marks' place its tile.
struct NpfCross {
    // The chip, the run's chips, and the mask of its homes, which have rows; the others run only units.
    uint32_t chip = 0, chips = 0, homes = 0, casts = 0;
    // One request over the run's `request` homes, a lap a chunk of it (0: a home's rows are prompts of its own):
    // the home's place in the request's order and the homes before and after it there, the first after the last.
    uint32_t request = 0, place = 0, before = 0, after = 0;
    // The request's homes' chips by place.
    std::vector<uint32_t> order;
    TtDsv41Pumps pumps{};
    std::vector<uint32_t> held;
    std::function<void(uint32_t pacer)> hubs;
    // Where the chip's last lap's turns go as its pacer timed them, with its tiles' clock: the run reports its
    // chips together.
    struct NpfCrossLap *lap = nullptr;
};
// A request of a packed chunk (turn packing): the chunk is several requests',
// each over a run of whole homes of the run's order, `homes` of them from the home at `first_home`, at most
// npf_pack_most a chunk. Its rows are those of the prompt `prompt` (NpfTableSource's) from its first home's first
// row at `position`, and `end_rows` of them lie before its end (0: all of them, its end its last home's end): its
// last home's rows past the end are padding, as a request's past its end in a chunk of its own are. The chunk's last
// request may hold whole homes past its end's too, the chunk's homes no request fills: they run its padding, as the
// homes past a request's end in a chunk of its own do, and none of their rows counts (npf_part_reached). Rows of two
// requests never share a home, and a home holds its own request's lists alone: a source's or the cache layer's
// new entries go to the homes of their own request, and a request's window goes from home to home of its own, its
// last home casting no entries: the ring at its end, inside its homes or at their end, lands on the home after the
// end's among them, round them from the last to the first (npf_end_ring of the request's own cross,
// npf_part_cross). So no cast of a packed chunk lands in a carry of the chunk after: a request's first home's carry
// of its chunk is the host's lay where the request is a turn begun from a held state (a `position` past 0), and no
// home's of the chunk after holds anything of it. The run's homes keep their order and the gates set at load, which
// count the marks of every home: a cast to a home of another request is the lane's marks alone. A packed request is
// its own last chunk, with no chunk before it on the chips: its upper laps run over its own homes as its encoder's
// laps do, an upper layer's window from its laid state's ring where it is a turn, and its rows that count in them
// are its layer's reach back from its own end over its own homes (npf_part_reached).
struct NpfChunkPart {
    uint32_t first_home, homes, prompt, position, end_rows;
    uint32_t source_page = 0u;
};
// The positions of a packed request's end, its homes of `rows` rows: its first home's first position and its rows
// before its end.
constexpr uint32_t npf_chunk_part_end(const NpfChunkPart &part, uint32_t rows) {
    return part.position + (part.end_rows ? part.end_rows : part.homes * rows);
}
static_assert(npf_chunk_part_end(NpfChunkPart{8u, 7u, 1u, 1856u, 1644u}, 256u) == 3500u &&
              npf_chunk_part_end(NpfChunkPart{0u, 16u, 0u, 0u, 0u}, 256u) == 4096u);
// A chunk as the host of a run in place posts it (NpfLayerEnds' chunks_posted): the chunk of the programs' table whose
// laps run it, the position of its first home's first row (a request's chunk from position 0, or one of a turn
// begun from a held state at npf_start_floor), and the rows of it before the request's end (0: no end inside it). A
// post is `count` of the chunk's laps from its lap `first`: what it writes of the chunk's own is those laps', and
// with the chunk's first lap its rows' ids. Every post of a chunk says how many of the chunk's upper laps its posts
// name in all (`upper`; 0: none, a request's chunk before its last): the last home's casts of the encoder's laps go
// by it from the chunk's first post. A chunk with upper laps is from position 0 or goes on from the chunk the
// table's chunk before ran, whose kept rows the homes after the request's end take, unless it is `laid`: the first
// chunk of a turn begun from a held state, its first home's carry the host's lay and no chunk before it on the chips.
// A packed chunk's post names its requests (`parts`, NpfChunkPart): its position and end are then theirs, and none;
// it is no turn's laid chunk (its turns' first homes' carries are the host's lay alone), and its upper laps are its
// requests' each over its own homes.
struct NpfChunkPost {
    uint32_t place, position, end_rows, first, count, upper;
    bool laid;
    std::vector<NpfChunkPart> parts = {};
    uint32_t source_page = 0u;
};
struct NpfCrossLap {
    double mhz = 0;
    std::vector<const char *> names;
    std::vector<NpfTurnTime> times;
    // The chip's program tiles and then its pacer, from its start: what a run that stopped is reported from.
    std::vector<uint32_t> coords;
    // The run's laps together as the pacer timed them, from its first turn to its last answer (a 32-bit count of
    // cycles: 3 s), and the host's seconds from the chip's start to its last tile's result.
    double run_us = 0, seconds = 0;
    // The units its pacer's last plan gave its tiles, and that plan's chains.
    uint32_t units = 0, chains = 0;
    // The most of any lap's plan: its rounds, its chains, and its first round's chains, which streamed at once.
    uint32_t most_rounds = 0, most_chains = 0, most_at_once = 0;
    // The run's last laps' turns as the pacer kept them (TtNpfPacerJob's laps_addr: four words a turn) and their
    // census (census_addr: TT_NPF_CENSUS_WORDS a lap), the oldest first, lap `first_kept`; and the most bytes of a
    // channel's part of the chip's programs.
    std::vector<uint32_t> kept = {}, census = {};
    size_t programs = 0;
    uint32_t first_kept = 0;
    // The last lap's rows' selections by core tile, summed over the chip's: the picks, the unique entries among a
    // tile's rows' picks, and the chunks of entries they touch.
    uint32_t picks = 0, unique = 0, chunks = 0;
    // A lap's turns as its pacer counts them, and the expert stage's among them (TtNpfPacerJob's experts_turn).
    uint32_t turns = 0, experts_turn = 0;
    // The first source's lap of a chunk: a chunk's last entries' cast, the cache layer's, marks every other home's
    // entries gate to the lap before the chunk after's.
    uint32_t first_source = 0;
    // Engram's lookups of the run's last module's lap as checked against their proxy (npf_check_engram_blocks):
    // the lap, the chip's staged blocks for the other homes and the rows marked in them, and the rows marked in its
    // own home's blocks of the module; no block for a run without lookups on the device.
    uint32_t engram_lap = 0, engram_blocks = 0, engram_rows = 0, engram_held = 0;
    // The home's rows of the last lap whose cache layer's entries and index chunks were checked against the
    // compressor's proxy (npf_cache_row_differs); none for a run without the cache layer or a last lap not a
    // chunk's last layer's.
    uint32_t cache_rows = 0;
    // The home's rows of the chunk before the last's whose x at their kept place were checked alike against that
    // chunk's cache layer's entries; none for a run of one chunk.
    uint32_t kept_rows = 0;
    // The home's rows of the ring at a request's end inside the last chunk (npf_end_ring), the last lap's layer's,
    // as compared where they landed; none for a run of whole chunks.
    uint32_t end_ring_rows = 0;
    // The rows of the last lap's layer's ring at the home's first position, a request's home past its first, as
    // compared at the home's carry (npf_carry_unit) with the home before's last rows of the lap.
    uint32_t carry_rows = 0;
    // When the host had seen every tile of the chip end.
    std::chrono::steady_clock::time_point ended = {};
    // The home's rows that count in the expert stages of the run's last chunk's laps (TtNpfCounted), by the chunk's
    // layer.
    std::vector<TtNpfCounted> counted = {};
    // The chip's part of a chunk's own in DRAM (npf_layer_bench's chunk_writes), while its bench is loaded: what
    // the host of a posted run writes before the chunk's post.
    std::function<void(const NpfChunkPost &)> chunk = {}, short_chunk = {};
    std::vector<TtNpfProgramJob> alternate = {};
    std::vector<uint32_t> paced = {};
    TtNpfLayout short_layout{};
    size_t short_bytes = 0;
};

// A cast plan tile's and a cast tile's operands in L1: the stores, the chip's pumps, the experts, the cycles and
// the work area.
struct NpfCastTilePlace {
    uint32_t stores, pumps, experts, places, cycles, work;
};
static NpfCastTilePlace npf_cast_tile_place(uint32_t work_bytes) {
    NpfCastTilePlace at{};
    at.stores = TT_EP32_INPUT_ADDR;
    at.pumps = at.stores + uint32_t(sizeof(TtNpfStores));
    at.experts = at.pumps + 256u;
    at.places = at.experts + (TT_NPF_EXPERT_PLACES * uint32_t(sizeof(TtNpfExpert)) + 63u) / 64u * 64u;
    at.cycles = at.places + uint32_t(sizeof(TtNpfExpertChips));
    at.work = at.cycles + 64u;
    if (at.work + work_bytes > TT_EP32_OUTPUT_END) {
        throw std::runtime_error("npf cast: a tile's operands pass the end of L1");
    }
    return at;
}
static_assert(sizeof(TtDsv41Pumps) <= 256u);

// The dispatch's list of cast tile `t` in DRAM, or the combine's: its address in channel t. And the window's of
// lap `lap`.
static uint32_t npf_cast_list_addr(bool combine) {
    return npf_bench.casts.of(combine ? 1u : 0u);
}
constexpr uint32_t npf_window_list_bytes = 0x1000u;
static uint32_t npf_window_list_addr(uint32_t lap) {
    if ((lap + 1u) * npf_window_list_bytes > npf_bench.casts.span) {
        throw std::runtime_error("npf cast: lap " + std::to_string(lap) + " passes the window's lists");
    }
    return npf_bench.casts.of(2u) + lap * npf_window_list_bytes;
}

// A layer's two table sets in DRAM and where a lap's cast plans find which to take (TtNpfCastPlanJob's
// tables_addr): the pacer tile whose post line names it and the lap's bit there.
struct NpfTableSets {
    uint32_t tables_addr = 0, pacer = 0, set_bit = 0;
};
constexpr uint32_t npf_table_set_channel = 0u;
static uint32_t npf_table_set_addr(uint32_t layer, uint32_t set) {
    return npf_bench.table_sets.of(layer) + set * uint32_t(sizeof(TtNpfExpertChips));
}
static_assert(2u * sizeof(TtNpfExpertChips) <= 0x2000u);

// Loads `worker` as the cast plan tile of lap `lap` of `cross`'s chip, its dispatch's or its combine's, the lap's
// stores `stores` and its layer's experts `experts` where `placement` has them, and returns its job. With `sets`
// the lap's table is the one of the layer's two sets that the host's post names. `counted_addr` is the line of the
// lap's rows that count, its segments' first (TtNpfCastPlanJob), or 0 for every row.
static TtNpfCastPlanJob npf_cast_plan_load(TtSimApi &api, size_t chip, const TensixWorker &worker,
                                           const NpfCross &cross, const TtNpfStores &stores,
                                           const std::vector<TtNpfExpert> &experts, const NpfPlacement &placement,
                                           bool combine, uint32_t lap, uint32_t rows, uint32_t counted_addr,
                                           const NpfTableSets &sets = {}) {
    const NpfCastTilePlace at = npf_cast_tile_place(npf_cast_plan_work_bytes(cross.casts));
    const TtNpfExpertChips places = npf_expert_chips(placement, cross.chip);
    npf_l1_write(api, chip, worker.coord, at.stores, &stores, sizeof(stores));
    npf_l1_write(api, chip, worker.coord, at.pumps, &cross.pumps, sizeof(cross.pumps));
    npf_l1_write(api, chip, worker.coord, at.experts, experts.data(), experts.size() * sizeof(TtNpfExpert));
    npf_l1_write(api, chip, worker.coord, at.places, &places, sizeof(places));
    return {ep32_nonce(),
            0u,
            TT_EP32_KIND_NPF_CAST_PLAN,
            combine,
            cross.chip,
            cross.chips,
            rows,
            lap,
            cross.casts,
            at.stores,
            at.pumps,
            at.experts,
            npf_cast_list_addr(combine),
            npf_bench.pairs.addr,
            npf_bench.pairs_out.addr,
            npf_pacer_marks_at(npf_pacer_place().marks, combine ? npf_gate_combine : npf_gate_dispatch),
            at.work,
            at.cycles,
            cross.homes,
            combine ? 0u : npf_pacer_marks_at(npf_pacer_place().marks, npf_gate_pairs),
            at.places,
            sets.tables_addr ? npf_read_coord(npf_table_set_channel, 1u) : 0u,
            sets.tables_addr,
            sets.pacer,
            sets.tables_addr ? npf_pacer_place().start : 0u,
            sets.set_bit,
            counted_addr};
}

// Loads `worker` as cast tile `t` of `cross`'s chip, of the list at `list_addr` of channel t, and returns its job.
// With `budget` the list is a paced one, that many pieces a go.
static TtNpfCastJob npf_cast_load(TtSimApi &api, size_t chip, const TensixWorker &worker, const NpfCross &cross,
                                  const TtNpfStores &stores, uint32_t list_addr, uint32_t t, uint32_t budget = 0u) {
    const NpfCastTilePlace at = npf_cast_tile_place(npf_cast_work_bytes(TT_NPF_ROW_BYTES));
    npf_l1_write(api, chip, worker.coord, at.stores, &stores, sizeof(stores));
    npf_l1_write(api, chip, worker.coord, at.pumps, &cross.pumps, sizeof(cross.pumps));
    return {ep32_nonce(),
            0u,
            TT_EP32_KIND_NPF_CAST,
            TT_NPF_ROW_BYTES,
            npf_read_coord(t, 1u),
            list_addr,
            at.stores,
            at.pumps,
            at.work,
            at.cycles,
            0u,
            budget,
            budget ? dram_endpoint(t, npf_write_endpoint).coord : 0u,
            0u};
}

// The in-place lay's pullers (TtNpfPullJob): this many tiles of a chip, past its embed tiles in lap 0's embed turn,
// pull a held state's lists from the host. 8 to 16 readers of a chip
// fill its PCIe link (host-read-bench).
constexpr uint32_t npf_pull_tiles = 16u;
static_assert(npf_pull_tiles % TT_BH_DRAM_CHANNELS == 0u);
// Puller p's list of the table's chunk `place`, in channel p % 8: past the map's last store, where no store's
// place moves for it, a list a puller and a place so that a post never finds the list of the chunk before.
static uint32_t npf_pull_list_addr(uint32_t place, uint32_t puller) {
    constexpr uint32_t rows = npf_pull_tiles / TT_BH_DRAM_CHANNELS;
    const uint64_t addr = ((uint64_t(npf_bench.end) + 0xFFFFu) & ~uint64_t(0xFFFFu)) +
                          uint64_t(place * rows + puller / TT_BH_DRAM_CHANNELS) * TT_NPF_PULL_LIST_BYTES;
    if (puller >= npf_pull_tiles || addr + TT_NPF_PULL_LIST_BYTES > TT_BH_DRAM_CHANNEL_BYTES) {
        throw std::runtime_error("npf pull: puller " + std::to_string(puller) + "'s list of chunk " +
                                 std::to_string(place) + " passes a channel's end past the map");
    }
    return uint32_t(addr);
}
// A tile's job as puller `puller` of the table's chunk `place`, its list's count 0: a chunk no
// lay is laid for pulls nothing. Its L1 is the jobs' own from the input area, which the embed turn's other tiles
// leave alone: a turn's lines land on a tile once that turn is given, and the next entry's loads come after the job.
static TtNpfPullJob npf_pull_load(TtSimApi &api, size_t chip, uint32_t place, uint32_t puller) {
    constexpr uint32_t cycles = TT_EP32_INPUT_ADDR, work = cycles + 64u;
    static_assert(work + npf_pull_work_bytes <= TT_EP32_OUTPUT_END);
    const uint32_t channel = puller % TT_BH_DRAM_CHANNELS, list = npf_pull_list_addr(place, puller);
    const std::array<uint8_t, 64> head{};
    write_tile_bytes(api, chip, dram_endpoint(channel, 1u).coord, list, head.data(), head.size());
    TtNpfPullJob job{ep32_nonce(),
                     0u,
                     TT_EP32_KIND_NPF_PULL,
                     npf_read_coord(channel, 1u),
                     dram_endpoint(channel, npf_write_endpoint).coord,
                     list,
                     pcie_tile_coord,
                     work,
                     cycles,
                     {}};
    for (uint32_t c = 0; c < TT_BH_DRAM_CHANNELS; ++c) {
        job.write[c] = dram_endpoint(c, npf_write_endpoint).coord;
    }
    return job;
}

// In place with a chunk's laps its layers (NpfLayerEnds' layers), the unit of a request's home's entries store its
// carry of layer `layer` of chunk `chunk` is at, past its `units` own. The last home casts the first home's a chunk
// earlier, while the first home reads that chunk's: a place a layer and a chunk's parity. Every other home's is the
// same place of its own store, which the home before it casts in the lap that reads it, so the ring at a home's first
// position stays there until the table's chunk of that parity runs again.
static uint32_t npf_carry_unit(uint32_t units, uint32_t chunk, uint32_t layer) {
    const uint32_t unit = units + TT_NPF_CARRY_UNITS * (1u + 2u * layer + chunk % 2u);
    if ((unit + TT_NPF_CARRY_UNITS) * (TT_NPF_UNIT_ROWS / TT_BH_DRAM_CHANNELS) * TT_NPF_ENTRY_BYTES >
        npf_bench.entries.span) {
        throw std::runtime_error("npf cast: layer " + std::to_string(layer) + "'s carry passes the entries store");
    }
    return unit;
}

// A request's end inside a chunk is whole quads of positions, as the few-homes prefill's served states' are: an even
// end leaves no source a pending pair.
constexpr uint32_t npf_end_grain = 4u;
// The records of DRAM channel `channel` among records [first, first + count) of a store whose record r is channel
// r % 8's r / 8-th: the first of them's place in the channel, and how many.
struct NpfChannelRun {
    uint32_t at, count;
};
constexpr NpfChannelRun npf_channel_run(uint32_t first, uint32_t count, uint32_t channel) {
    constexpr uint32_t channels = TT_BH_DRAM_CHANNELS;
    const uint32_t ahead = (channel + channels - first % channels) % channels;
    return {(first + ahead) / channels, count > ahead ? (count - ahead + channels - 1u) / channels : 0u};
}
static_assert(npf_channel_run(4u, 8u, 4u).at == 0u && npf_channel_run(4u, 8u, 4u).count == 1u &&
              npf_channel_run(4u, 8u, 3u).at == 1u && npf_channel_run(4u, 8u, 3u).count == 1u &&
              npf_channel_run(4u, 68u, 4u).count == 9u && npf_channel_run(4u, 3u, 0u).count == 0u &&
              npf_channel_run(16u, 144u, 7u).at == 2u && npf_channel_run(16u, 144u, 7u).count == 18u);

// A turn begun from a held state starts on the chips at a home's first row, and a home's rows are whole index K
// chunks of the encoder's sources (the entries' cast is whole chunks): the state's end's last multiple of this many
// positions, the rows from there to the end made again.
constexpr uint32_t npf_start_grain = 2u * TT_DSV41_INDEX_CHUNK_KEYS;
constexpr uint32_t npf_start_floor(uint32_t end) {
    return end - end % npf_start_grain;
}
// The first position such a turn starts at: a segment that reads a carry has the window's slots' positions before
// it (npf_core's segment_at). A state that ends before it is made again from position 0.
constexpr uint32_t npf_start_least =
    (TT_DSV41_WINDOW_SLOTS + npf_start_grain - 1u) / npf_start_grain * npf_start_grain;
constexpr bool npf_start_from(uint32_t end) {
    return npf_start_floor(end) >= npf_start_least;
}
// The rows before a request's end that a turn begun from it reads: the window's before the row it starts at.
constexpr uint32_t npf_end_ring_read(uint32_t end) {
    return TT_DSV41_WINDOW + end % npf_start_grain;
}
// The rows the ring at a request's end keeps at the most: the window's slots, or those a turn begun from it reads.
constexpr uint32_t npf_end_ring_most(uint32_t end) {
    return std::max(uint32_t(TT_DSV41_WINDOW_SLOTS), npf_end_ring_read(end));
}
// An aligned end normally discards the preceding restart. Keep its extra
// 64 rows in the existing 192-row end-ring allocation. From 512 rows on,
// even the shortest two-home wrap has no overlap with its destination.
static bool npf_tail_ring(uint32_t end) {
    static const bool enabled = [] {
        const char *s = std::getenv("TT_LAB_NPF_TAIL_RING");
        return s && std::string_view(s) == "1";
    }();
    return enabled && end >= 512u && end % npf_start_grain == 0u;
}
// Only a standalone launch has all 32 homes. Packed lanes can wrap
// to the first home and retain their own ring clearance rule.
static bool npf_short_prior(uint32_t end) {
    static const bool enabled = [] {
        const char *s = std::getenv("TT_LAB_NPF_SHORT_PRIOR");
        return s && std::string_view(s) == "1";
    }();
    return enabled && end && end < 512u && end % npf_start_grain == 0u;
}
static uint32_t npf_cast_ring_rows(uint32_t end, bool packed) {
    constexpr uint32_t extended = TT_DSV41_WINDOW + npf_start_grain;
    static_assert(extended <= TT_NPF_CARRY_UNITS * TT_NPF_UNIT_ROWS);
    static_assert(extended % TT_BH_DRAM_CHANNELS == 0u && TT_DSV41_WINDOW_SLOTS % TT_BH_DRAM_CHANNELS == 0u);
    return npf_tail_ring(end) || (!packed && npf_short_prior(end)) ? extended : npf_end_ring_most(end);
}
// The post uses zero for the end of a full chunk. The normal ring reader
// already follows the wrap to the correct carry on each layer, including
// the same-slot upper layers of a contiguous multi-chunk request.
static bool npf_previous_wrap(uint32_t end, uint32_t chunk_rows) {
    static const bool enabled = [] {
        const char *s = std::getenv("TT_LAB_NPF_PREVIOUS_WRAP");
        return s && std::string_view(s) == "1";
    }();
    return enabled && !end && chunk_rows >= npf_counted_reach(TT_DSV41_BACKBONE_LAYERS / 2u - 1u) + npf_start_grain;
}
// At complete interior home boundaries, the ordinary inter-home carry already contains
// 192 consecutive records. Include the preceding grain in the upper dependency cone.
static bool npf_previous_home(uint32_t end, uint32_t home_rows, uint32_t chunk_rows) {
    static const bool enabled = [] {
        const char *s = std::getenv("TT_LAB_NPF_PREVIOUS_GRAIN");
        return s && std::string_view(s) == "1";
    }();
    return enabled && home_rows && end % home_rows == 0 && end < chunk_rows &&
           end >= npf_counted_reach(TT_DSV41_BACKBONE_LAYERS / 2u - 1u) + npf_start_grain;
}
static_assert(TT_DSV41_WINDOW + npf_start_grain <= TT_NPF_CARRY_UNITS * TT_NPF_UNIT_ROWS);
static_assert(TT_DSV41_WINDOW + npf_start_grain - npf_end_grain <= TT_NPF_CARRY_UNITS * TT_NPF_UNIT_ROWS &&
              npf_start_grain % npf_copy_tokens == 0u && TT_DSV41_WINDOW % TT_BH_DRAM_CHANNELS == 0u);
// The ring at a request's end inside a chunk: the chunk's rows before `end` (a multiple of npf_end_grain; 0: no
// such end), npf_end_ring_most of them at the most, over homes of `rows` rows. `cross`'s home's part of it: its
// first row there, its rows (0: none) and its first's place in the ring; and the chip of the home after the
// end's, where the ring lands, which holds none of it.
struct NpfEndRing {
    uint32_t first = 0, rows = 0, at = 0, to = 0;
};
// The place in a request's order of `homes` homes of `rows` rows of the home after the one that holds the row
// before `end`.
constexpr uint32_t npf_end_ring_home(uint32_t homes, uint32_t rows, uint32_t end) {
    return ((end - 1u) / rows + 1u) % homes;
}
// The record of that ring's place its first row lands in: a row keeps its DRAM channel, its position's, from its
// home to the place, so a ring that starts off a channel's first leaves the records before it as they were.
constexpr uint32_t npf_end_ring_first(uint32_t end) {
    return (end - std::min(end, npf_end_ring_most(end))) % TT_BH_DRAM_CHANNELS;
}
// With `to_end` (a packed request's, NpfChunkPart) the end may be the homes' end too, its ring landing on the first.
static NpfEndRing npf_end_ring(const NpfCross &cross, uint32_t rows, uint32_t end, bool to_end = false) {
    // A home's first row is a channel's first.
    static_assert(npf_copy_tokens % TT_BH_DRAM_CHANNELS == 0u);
    if (end == 0u) {
        return {};
    }
    if (end % npf_end_grain || end > cross.request * rows || (end == cross.request * rows && !to_end) ||
        rows % npf_copy_tokens) {
        throw std::runtime_error("npf cast: a request's end inside a chunk is whole quads of positions before the "
                                 "chunk's last, a home's rows whole chunks of " +
                                 std::to_string(npf_copy_tokens));
    }
    const uint32_t from = end - std::min(end, npf_cast_ring_rows(end, to_end));
    const uint32_t lo = std::max(from, cross.place * rows), hi = std::min(end, (cross.place + 1u) * rows);
    const uint32_t to = cross.order.at(npf_end_ring_home(cross.request, rows, end));
    if (lo >= hi) {
        return {0u, 0u, 0u, to};
    }
    if (to == cross.chip) {
        throw std::runtime_error("npf cast: the ring at a request's end lands on a home that holds rows of it");
    }
    return {lo - cross.place * rows, hi - lo, lo - from, to};
}
// The host may group up to eight independent edits. Each still owns at least two of the 32 homes.
constexpr uint32_t npf_pack_most = 8u;
// The request of a packed chunk whose homes hold the home at `place` of the run's order.
static const NpfChunkPart &npf_chunk_part(const std::vector<NpfChunkPart> &parts, uint32_t place) {
    for (const NpfChunkPart &part : parts) {
        if (place - part.first_home < part.homes) {
            return part;
        }
    }
    throw std::runtime_error("npf pack: home " + std::to_string(place) + " is no packed request's");
}
// Whether the ring at a packed request's end, `end` of its rows from its first (its homes' end too), over `homes` homes
// of `rows` rows lands on a home that holds none of its rows (npf_end_ring's `to_end`): on the home after the end's,
// the first where the end is in the last. A request of two homes has its end that many rows into its second at the
// least.
constexpr bool npf_part_ring_clear(uint32_t homes, uint32_t rows, uint32_t end) {
    const uint32_t to = npf_end_ring_home(homes, rows, end), from = end - std::min(end, npf_end_ring_most(end));
    return to * rows >= end || (to + 1u) * rows <= from;
}
// The homes a packed request of `rows` rows from its first home's first row takes, homes of `home_rows` rows and
// `most` of them in the chunk: its rows' whole homes, two or more, the ring at its end on a home that holds none of
// them (npf_part_ring_clear). 0: it packs in none.
constexpr uint32_t npf_part_homes(uint32_t rows, uint32_t home_rows, uint32_t most) {
    const uint32_t homes = (rows + home_rows - 1u) / home_rows;
    return homes >= 2u && homes <= most && npf_part_ring_clear(homes, home_rows, rows) ? homes : 0u;
}
static_assert(npf_part_homes(256u, 256u, 32u) == 0u && npf_part_homes(288u, 256u, 32u) == 0u &&
              npf_part_homes(396u, 256u, 32u) == 0u && npf_part_homes(400u, 256u, 32u) == 2u &&
              npf_part_homes(512u, 256u, 32u) == 2u && npf_part_homes(513u, 256u, 32u) == 3u &&
              npf_part_homes(8192u, 256u, 32u) == 32u && npf_part_homes(8196u, 256u, 32u) == 0u &&
              npf_part_ring_clear(20u, 256u, 3000u) && !npf_part_ring_clear(2u, 256u, 288u));
// A short edit needs one spare destination for the final window. Charge
// that home to the lane and leave it idle after the last valid position.
// Empty turns stay on the zero-row path. Long lanes retain their old map.
constexpr uint32_t npf_short_homes(uint32_t rows, uint32_t home_rows, uint32_t most) {
    if (!rows || rows % npf_end_grain || (home_rows != 256u && home_rows != 128u) || rows > 3u * home_rows) return 0u;
    const uint32_t used = (rows + home_rows - 1u) / home_rows;
    if (used >= most || (used >= 2u && npf_part_ring_clear(used, home_rows, rows))) return 0u;
    return npf_part_ring_clear(used + 1u, home_rows, rows) ? used + 1u : 0u;
}
static_assert(npf_short_homes(0u, 256u, 32u) == 0u && npf_short_homes(4u, 256u, 32u) == 2u &&
              npf_short_homes(256u, 256u, 32u) == 2u && npf_short_homes(260u, 256u, 32u) == 3u &&
              npf_short_homes(396u, 256u, 32u) == 3u && npf_short_homes(400u, 256u, 32u) == 0u);
static_assert(npf_short_homes(4u, 128u, 32u) == 2u && npf_short_homes(128u, 128u, 32u) == 2u &&
              npf_short_homes(132u, 128u, 32u) == 3u && npf_short_homes(256u, 128u, 32u) == 3u &&
              npf_short_homes(260u, 128u, 32u) == 4u && npf_part_homes(272u, 128u, 32u) == 3u);
static bool npf_short_pack() {
    static const bool enabled = [] {
        const char *s = std::getenv("TT_LAB_NPF_SHORT_PACK");
        return s && std::string_view(s) == "1";
    }();
    return enabled;
}
// Throws unless `parts` pack a chunk of `homes` homes of `rows` rows: npf_pack_most requests at the most, each over
// two homes or more, together every home in the order of the parts, each request's end inside its last home or at
// its end, the last request's inside any of its homes (its homes past it the chunk's padding), a multiple of
// npf_end_grain positions from its first, the ring at its end on a home that holds none of it (npf_part_ring_clear).
static void npf_chunk_parts_hold(const std::vector<NpfChunkPart> &parts, uint32_t homes, uint32_t rows) {
    uint32_t next = 0;
    for (const NpfChunkPart &part : parts) {
        const bool last = &part == &parts.back();
        const uint32_t end_home = part.end_rows ? (part.end_rows - 1u) / rows + 1u : part.homes;
        const bool extra = part.homes == end_home + 1u && npf_short_pack() &&
                           part.homes == npf_short_homes(part.end_rows, rows, homes);
        const bool fits = end_home == part.homes || extra || (last && end_home < part.homes);
        const bool ends = (part.end_rows == 0u || (fits && part.end_rows % npf_end_grain == 0u)) &&
                          npf_part_ring_clear(part.homes, rows, part.end_rows ? part.end_rows : part.homes * rows);
        if (part.first_home != next || part.homes < 2u || !ends) {
            throw std::runtime_error("npf pack: a packed request over " + std::to_string(part.homes) +
                                     " homes from home " + std::to_string(part.first_home) + ", " +
                                     std::to_string(part.end_rows) +
                                     " rows before its end, is not two homes or more after the request before's, "
                                     "its end inside its last home (the last request's inside its homes), whole "
                                     "quads of positions and its ring on a home that holds none of it");
        }
        next += part.homes;
    }
    if (parts.size() > npf_pack_most || next != homes) {
        throw std::runtime_error("npf pack: " + std::to_string(parts.size()) + " packed requests over " +
                                 std::to_string(next) + " homes are not " + std::to_string(npf_pack_most) +
                                 " at the most over the chunk's " + std::to_string(homes));
    }
}
// `cross`'s home as a home of its own request of a packed chunk, `part`: a request over that request's homes alone,
// the home's place among them and the homes before and after it there, its last home's after its first. Its casts'
// marks go by `cross`, the run's order, whose gates were set at load.
static NpfCross npf_part_cross(const NpfCross &cross, const NpfChunkPart &part) {
    if (cross.place - part.first_home >= part.homes || part.first_home + part.homes > cross.order.size()) {
        throw std::runtime_error("npf pack: home " + std::to_string(cross.place) +
                                 " is not one of the packed "
                                 "request's homes " +
                                 std::to_string(part.first_home) + " to " +
                                 std::to_string(part.first_home + part.homes - 1u));
    }
    NpfCross own;
    own.chip = cross.chip;
    own.chips = cross.chips;
    own.homes = cross.homes;
    own.casts = cross.casts;
    own.pumps = cross.pumps;
    own.request = part.homes;
    own.place = cross.place - part.first_home;
    own.order.assign(cross.order.begin() + part.first_home, cross.order.begin() + part.first_home + part.homes);
    own.before = own.order[(own.place + part.homes - 1u) % part.homes];
    own.after = own.order[(own.place + 1u) % part.homes];
    return own;
}
// The rows of the home at `place` of the run's order that count toward the state of `part`, a packed request, in a
// lap that reaches `reach` rows back from its end: npf_home_reached over the request's own homes alone, its end its
// end_rows or its homes' end. An encoder's lap reaches every row (UINT32_MAX), an upper lap its layer's
// (npf_counted_reach). No chunk before a packed request's is on the chips, it being from position 0 or a turn's laid
// start: no home runs a chunk before's kept rows (rows_before) and the reach stops at the request's first row, the
// rows before it its laid state's. A home of another request has none. Alone over a Galaxy's homes the request counts
// the same rows at the same place among its homes and none past them.
constexpr TtNpfCounted npf_part_reached(const NpfChunkPart &part, uint32_t place, uint32_t rows, uint32_t reach) {
    return place - part.first_home >= part.homes
               ? TtNpfCounted{0u, 0u}
               : npf_home_reached(place - part.first_home, rows, part.end_rows ? part.end_rows : part.homes * rows,
                                  reach);
}
static_assert(npf_part_reached(NpfChunkPart{15u, 17u, 3u, 2944u, 4200u}, 21u, 256u, 2414u).first == 192u &&
              npf_part_reached(NpfChunkPart{15u, 17u, 3u, 2944u, 4200u}, 21u, 256u, 2414u).count == 64u &&
              npf_part_reached(NpfChunkPart{15u, 17u, 3u, 2944u, 4200u}, 20u, 256u, 2414u).count == 0u &&
              npf_part_reached(NpfChunkPart{15u, 17u, 3u, 2944u, 4200u}, 31u, 256u, 2414u).count == 104u &&
              npf_part_reached(NpfChunkPart{15u, 17u, 3u, 2944u, 4200u}, 14u, 256u, 2414u).count == 0u &&
              npf_part_reached(NpfChunkPart{8u, 7u, 1u, 1856u, 1644u}, 8u, 256u, 2414u).count == 256u &&
              npf_part_reached(NpfChunkPart{8u, 7u, 1u, 1856u, 1644u}, 14u, 256u, UINT32_MAX).count == 108u &&
              npf_part_reached(NpfChunkPart{0u, 16u, 0u, 0u, 0u}, 15u, 256u, 128u).first == 128u &&
              npf_part_reached(NpfChunkPart{0u, 16u, 0u, 0u, 0u}, 15u, 256u, 128u).count == 128u &&
              npf_part_reached(NpfChunkPart{0u, 16u, 0u, 0u, 0u}, 14u, 256u, 128u).count == 0u &&
              npf_part_reached(NpfChunkPart{0u, 16u, 0u, 0u, 0u}, 16u, 256u, UINT32_MAX).count == 0u);
// A home's part `ring` of the ring at a request's end `end` rows into a chunk as its cast's pieces, a DRAM
// channel's entries in the rows' order and a unit's at the most a piece: the channel, the record of it in the
// home's entries store the piece starts at and the one in the ring's place it lands at, its entries, and its turn
// among the channel's pieces. A part that starts or ends off a channel's first gives its channels runs of unlike
// lengths.
struct NpfEndRingPiece {
    uint32_t channel, from, to, entries, turn;
};
static std::vector<NpfEndRingPiece> npf_end_ring_pieces(const NpfEndRing &ring, uint32_t end) {
    constexpr uint32_t channels = TT_BH_DRAM_CHANNELS, unit_entries = TT_NPF_UNIT_ROWS / channels;
    std::vector<NpfEndRingPiece> pieces;
    for (uint32_t n = 0; n < (ring.rows + TT_NPF_UNIT_ROWS - 1u) / TT_NPF_UNIT_ROWS * channels; ++n) {
        const uint32_t turn = n / channels, channel = n % channels, done = turn * unit_entries;
        const NpfChannelRun own = npf_channel_run(ring.first, ring.rows, channel);
        const NpfChannelRun there = npf_channel_run(npf_end_ring_first(end) + ring.at, ring.rows, channel);
        if (done < own.count) {
            pieces.push_back({channel, own.at + done, there.at + done, std::min(unit_entries, own.count - done), turn});
        }
    }
    return pieces;
}
// Where that ring lands in a home's entries store for lap `lap` of a chunk of `layers` layers, homes of `units`
// units: a place a layer past every layer's carry of both chunks' (npf_carry_unit).
static uint32_t npf_end_ring_addr(uint32_t lap, uint32_t units, uint32_t layers) {
    constexpr uint32_t unit_bytes = TT_NPF_UNIT_ROWS / TT_BH_DRAM_CHANNELS * TT_NPF_ENTRY_BYTES;
    if (layers == 0u) {
        throw std::runtime_error("npf cast: the ring at a request's end is a layer's of a chunk's");
    }
    const uint32_t unit = units + TT_NPF_CARRY_UNITS * (1u + 2u * layers + lap % layers);
    if ((unit + TT_NPF_CARRY_UNITS) * unit_bytes > npf_bench.entries.span) {
        throw std::runtime_error("npf cast: the ring at a request's end passes the entries store");
    }
    return npf_bench.entries.of(lap) + unit * unit_bytes;
}
static_assert((npf_inplace_rows / TT_NPF_UNIT_ROWS + TT_NPF_CARRY_UNITS * (3u * TT_DSV41_BACKBONE_LAYERS + 1u)) *
                      (TT_NPF_UNIT_ROWS / TT_BH_DRAM_CHANNELS * TT_NPF_ENTRY_BYTES) <=
                  npf_bench_map(TT_DSV41_BACKBONE_LAYERS).entries.span,
              "the entries store holds every layer's carry and end ring of a chunk of the model's layers' laps");
// Where a layer's ring of a request lies once lap `lap` of its last chunk has run, the request over `order`'s homes
// of `rows` rows, a chunk `layers` laps and `end` the chunk's rows before the request's end (0: all of them): a
// chip, the address there of its records, record r in DRAM channel r % 8 (npf_read_records), the rows held, the
// last of them the row before the end, and the record the first of them is (npf_read_records_from). A whole
// chunk's is the first home's carry for the chunk after (npf_window_lists); an end inside the chunk's is on the
// home after the end's (npf_end_ring), from the record npf_end_ring_first names.
struct NpfRingPlace {
    size_t chip;
    uint32_t addr, rows, first;
};
// A packed request's ring (`to_end`, NpfChunkPart) is at its end alike where that is its homes' end too, on its first
// home.
static NpfRingPlace npf_ring_place(const std::vector<uint32_t> &order, uint32_t rows, uint32_t layers, uint32_t lap,
                                   uint32_t end, bool to_end = false) {
    constexpr uint32_t unit_bytes = TT_NPF_UNIT_ROWS / TT_BH_DRAM_CHANNELS * TT_NPF_ENTRY_BYTES;
    const uint32_t homes = uint32_t(order.size()), units = rows / TT_NPF_UNIT_ROWS;
    if (layers == 0u || homes < 2u || end > homes * rows || (end == homes * rows && !to_end)) {
        throw std::runtime_error("npf cast: a request's ring's place is a layer's of a chunk's over two homes or "
                                 "more, its end inside the chunk");
    }
    if (end) {
        return {order[npf_end_ring_home(homes, rows, end)], npf_end_ring_addr(lap, units, layers),
                std::min(end, npf_cast_ring_rows(end, to_end)), npf_end_ring_first(end)};
    }
    return {order[0],
            npf_bench.entries.of(lap + layers) + npf_carry_unit(units, lap / layers + 1u, lap % layers) * unit_bytes,
            TT_NPF_CARRY_UNITS * TT_NPF_UNIT_ROWS, 0u};
}
// Where a request's home `home` reads its carry at lap `lap` of the programs' table, a chunk `layers` laps, homes of
// `rows` rows (its segments' carry unit, npf_carry_unit): the rows before the home's first, the last of them the
// row before it. The first home's are left by the last home's cast of the chunk before in the run, or laid by the
// host for a turn begun from a held state; any other home's by the home before's cast of the same lap, the layer's
// ring at that home's first position.
static NpfRingPlace npf_carry_place(const std::vector<uint32_t> &order, uint32_t rows, uint32_t layers, uint32_t lap,
                                    uint32_t home) {
    constexpr uint32_t unit_bytes = TT_NPF_UNIT_ROWS / TT_BH_DRAM_CHANNELS * TT_NPF_ENTRY_BYTES;
    if (layers == 0u || home >= order.size() || rows == 0u || rows % TT_NPF_UNIT_ROWS) {
        throw std::runtime_error("npf cast: a home's carry is a layer's of a chunk's, the home one of the request's "
                                 "and the homes whole units of rows");
    }
    return {order[home],
            npf_bench.entries.of(lap) +
                npf_carry_unit(rows / TT_NPF_UNIT_ROWS, lap / layers, lap % layers) * unit_bytes,
            TT_NPF_CARRY_UNITS * TT_NPF_UNIT_ROWS, 0u};
}

// Lap `lap`'s stores of a tile of stage `stage` with a chunk's laps its `layers` layers: its segments the lap's own,
// and the rows as they come in the last site's of the layer before, or at a chunk's first layer the host's of the
// chunk.
static void npf_chain_stores(TtNpfStores &stores, uint32_t stage, uint32_t lap, uint32_t layers, bool added) {
    const uint32_t chunk = lap / layers;
    const bool first = lap % layers == 0u;
    // The rows the layer before left: its last site's, or with `added` Engram's after it.
    const NpfBenchStore &x_before = added ? npf_bench.x_added : npf_bench.x_next;
    const NpfBenchStore &streams_before = added ? npf_bench.streams_added : npf_bench.streams_next;
    stores.segments_addr = npf_bench.lap_segments.of(lap);
    // A chunk's rows in by token id go where the host's would.
    if (stage == TT_NPF_STAGE_EMBED) {
        stores.tokens_addr = npf_bench.tokens.of(chunk);
        stores.x_addr = npf_bench.x_attn.of(chunk);
        stores.streams_addr = npf_bench.streams.of(chunk);
    }
    if (stage == TT_NPF_STAGE_Q || stage == TT_NPF_STAGE_COMPRESS) {
        stores.x_addr = first ? npf_bench.x_attn.of(chunk) : x_before.of(lap - 1u);
    }
    if (stage == TT_NPF_STAGE_MIX_IN || stage == TT_NPF_STAGE_SITE_IN) {
        stores.streams_addr = first ? npf_bench.streams.of(chunk) : streams_before.of(lap - 1u);
    }
}

// Lap `lap` of a run's laps, `layers` a chunk, as the programs' table counts it where a chunk of the table holds
// `chunk_laps` laps, its layers' first (0: the run's laps are the table's): the lap a mark names, since a pacer
// whose posts name their laps counts the run's in the table's (TtNpfPacerJob's chunk_laps).
constexpr uint32_t npf_table_lap(uint32_t lap, uint32_t layers, uint32_t chunk_laps) {
    return chunk_laps ? lap / layers * chunk_laps + lap % layers : lap;
}
static_assert(npf_table_lap(39u, 20u, 0u) == 39u && npf_table_lap(39u, 20u, 20u) == 39u &&
              npf_table_lap(39u, 20u, 28u) == 47u && npf_table_lap(40u, 20u, 28u) == 56u);
// A run of `chunks` chunks of `layers` laps, the last `upper` of them the upper layers' (NpfLayerEnds'
// upper_laps), runs every chunk's laps before those and after its last chunk's `upper_run` of them: the laps it
// runs, and the lap of the n-th of them.
constexpr uint32_t npf_run_laps(uint32_t chunks, uint32_t layers, uint32_t upper, uint32_t upper_run) {
    return chunks * (layers - upper) + upper_run;
}
constexpr uint32_t npf_run_lap(uint32_t n, uint32_t chunks, uint32_t layers, uint32_t upper) {
    const uint32_t encoder = layers - upper;
    return n < chunks * encoder ? n / encoder * layers + n % encoder : n + (chunks - 1u) * upper;
}
static_assert(npf_run_laps(2u, 24u, 4u, 1u) == 41u && npf_run_lap(19u, 2u, 24u, 4u) == 19u &&
              npf_run_lap(20u, 2u, 24u, 4u) == 24u && npf_run_lap(39u, 2u, 24u, 4u) == 43u &&
              npf_run_lap(40u, 2u, 24u, 4u) == 44u && npf_run_lap(39u, 2u, 20u, 0u) == 39u);

// The window's cast of lap `lap` of `cross`'s home of `rows` rows, one request over the homes: its last
// TT_NPF_CARRY_UNITS units' entries, a unit's of a channel a piece, to the home after it, which lands them in the
// same channel of its entries store as the units past its own rows' (TT_NPF_RING_CARRIED), then a lane's mark to
// that home's window gate. The last home's are the first's of the lap after. With a chunk's laps its `layers` layers
// every home's land at the next home's carry of the lap's layer (npf_carry_unit): the lap's chunk's, and the last
// home's the first's of the same layer of the chunk after. Cast tile t's list goes in channel t at
// npf_window_list_addr(lap), a pump's pieces one tile's.
// With `end`, a request's end inside the lap's chunk, a home that holds rows of the ring at the end also casts
// their entries, a channel's in the rows' order and a unit's at the most a piece (npf_end_ring_pieces), to the home
// after the end's, which lands them in the ring's order at npf_end_ring_addr of the lap (npf_end_ring).
// The mark names its lap as a programs' table of `chunk_laps` laps a chunk counts it (npf_table_lap).
// The last home's cast goes by `wrap`: the lap whose place of the first home's entries store its entries land in,
// the unit there, and the lap its mark names.
// In a packed chunk (`packed`) the home's own request (`own`, npf_part_cross) is its part of the homes: the entries go
// from home to home of its own, its last home's none, and the ring at its end is its own, `end` its homes' rows to it
// (at their end too); the marks go round the run's (`cross`), whose gates count them, so that a home after another
// request's last takes the marks alone. Unpacked, `own` is `cross`.
struct NpfWindowWrap {
    uint32_t to_lap, to_unit, mark_lap;
};
// The last home's cast of lap `lap` for the lap after, or with a chunk's laps its `layers` layers for the same
// layer of the chunk after, homes of `units` units.
static NpfWindowWrap npf_window_wrap(uint32_t lap, uint32_t units, uint32_t layers) {
    const uint32_t to_lap = lap + std::max(layers, 1u);
    return {to_lap, layers ? npf_carry_unit(units, lap / layers + 1u, lap % layers) : units, to_lap};
}
// Where that cast of lap `lap` of `cross`'s home goes, homes of `units` units, its own request `own`: its entries to
// the chip `to`, at the place of lap `to_lap` of its entries store from unit `to_unit`, the home after it in its own
// request's order, or round it by `wrap`; and its marks to the chip `marks_to`, naming lap `mark_lap`, the home after
// it in the run's order, or round it by `wrap`. In a packed chunk (`packed`) a request's last home casts no entries
// (`entries` false): nothing of the chunk lands in a carry of the chunk after.
struct NpfWindowTo {
    uint32_t to, to_lap, to_unit, marks_to, mark_lap;
    bool entries;
};
static NpfWindowTo npf_window_to(const NpfCross &cross, const NpfCross &own, uint32_t lap, uint32_t units,
                                 uint32_t layers, const NpfWindowWrap &wrap, bool packed) {
    if (cross.request < 2u || own.request < 2u || own.after == cross.chip || cross.after == cross.chip ||
        (units < TT_NPF_CARRY_UNITS && !(units == 2u && layers && cross.request == TT_EP32_CHIPS))) {
        throw std::runtime_error("npf cast: a window's cast is to another home of the request, of whole units of "
                                 "rows, the window's slots or more");
    }
    const bool wraps = own.place + 1u == own.request, marks_wrap = cross.place + 1u == cross.request;
    const uint32_t own_unit = layers ? npf_carry_unit(units, lap / layers, lap % layers) : units;
    return {own.after,   wraps ? wrap.to_lap : lap,        wraps ? wrap.to_unit : own_unit,
            cross.after, marks_wrap ? wrap.mark_lap : lap, !(packed && wraps)};
}
static void npf_window_lists(TtSimApi &api, size_t chip, const NpfCross &cross, const NpfCross &own, uint32_t lap,
                             uint32_t rows, uint32_t layers, uint32_t chunk_laps, const NpfWindowWrap &wrap,
                             uint32_t end, bool packed, bool restored) {
    constexpr uint32_t channels = TT_BH_DRAM_CHANNELS, lanes = EthGrid::lanes;
    constexpr uint32_t unit_bytes = TT_NPF_UNIT_ROWS / channels * TT_NPF_ENTRY_BYTES;
    static_assert(unit_bytes % 64u == 0u && unit_bytes <= TT_NPF_ROW_BYTES && TT_NPF_UNIT_ROWS % channels == 0u &&
                  TT_NPF_ENTRY_BYTES % 64u == 0u);
    if (rows % TT_NPF_UNIT_ROWS) {
        throw std::runtime_error("npf cast: a window's cast is of whole units of rows");
    }
    const uint32_t units = rows / TT_NPF_UNIT_ROWS;
    const NpfWindowTo cast = npf_window_to(cross, own, lap, units, layers, wrap, packed);
    const uint32_t to = cast.to, to_lap = cast.to_lap, to_unit = cast.to_unit, mark_lap = cast.mark_lap;
    const uint32_t marks = npf_pacer_marks_at(npf_pacer_place().marks, npf_gate_window);
    std::vector<std::vector<TtNpfCastEntry>> lists(cross.casts);
    const auto add = [&](uint32_t home, uint32_t lane, uint32_t from, uint32_t addr, uint32_t bytes, uint32_t meta) {
        const uint32_t q = cross.pumps.next[lane][home];
        lists[q % cross.casts].push_back({from, addr, bytes / 64u, q, tt_pump_route(home, lane, TT_EP32_PUMP_GRID),
                                          meta, tt_pump_place_kind(bytes), 1u << home});
    };
    // A completely filled packed lane can leave the next post's restart carry on its first chip.
    // Keep the normal end-ring copy for the decoder and the existing global completion marks.
    static const bool keep_packed_windows = [] {
        const char *value = std::getenv("TT_LAB_RESIDENT_LISTS");
        return value && std::string_view(value) == "1";
    }();
    const bool next_carry = keep_packed_windows && packed && end == own.request * rows &&
                            own.place + 1u == own.request && wrap.to_lap == lap + layers;
    if (rows == 128u) {
        if (cross.request != TT_EP32_CHIPS || !layers) throw std::runtime_error("narrow window layout");
        // The first two units come from the preceding home. The oldest
        // unit for the earlier restart comes directly from two homes back.
        const auto send = [&](uint32_t dst, uint32_t index, uint32_t src_unit) {
            const uint32_t target = dst ? lap : wrap.to_lap;
            const uint32_t base = dst ? npf_carry_unit(units, lap / layers, lap % layers) : wrap.to_unit;
            for (uint32_t c = 0; c < channels; ++c) {
                add(own.order.at(dst), (index * channels + c) % lanes, npf_cast_from(c, index % 2u),
                    npf_bench.entries.of(lap) + src_unit * unit_bytes, unit_bytes,
                    tt_pump_place_meta(c, npf_bench.entries.of(target) + (base + index) * unit_bytes));
            }
        };
        const uint32_t next = (own.place + 1u) % own.request, second = (own.place + 2u) % own.request;
        // A packed lane ends in its own ring. It cannot seed another
        // lane or an unposted chunk. Its first home is laid by the host.
        if (!packed || next) {
            send(next, 1u, 0u);
            send(next, 2u, 1u);
        }
        if (second != 1u && (!packed || second)) {
            send(second, 0u, 1u);
        }
        if (!packed && next == 1u && restored && wrap.to_lap != lap) {
            send(next, 0u, npf_carry_unit(units, lap / layers, lap % layers) + 2u);
        }
    } else for (uint32_t n = 0; (cast.entries || next_carry) && n < TT_NPF_CARRY_UNITS * channels; ++n) {
        const uint32_t k = n / channels, c = n % channels;
        add(to, n % lanes, npf_cast_from(c, k % 2u),
            npf_bench.entries.of(lap) + (units - TT_NPF_CARRY_UNITS + k) * unit_bytes, unit_bytes,
            tt_pump_place_meta(c, npf_bench.entries.of(to_lap) + (to_unit + k) * unit_bytes));
    }
    const NpfEndRing ring = npf_end_ring(own, rows, end, packed);
    for (const NpfEndRingPiece &piece : npf_end_ring_pieces(ring, end)) {
        add(ring.to, (piece.turn * channels + piece.channel) % lanes, npf_cast_from(piece.channel, piece.turn % 2u),
            npf_bench.entries.of(lap) + piece.from * TT_NPF_ENTRY_BYTES, piece.entries * TT_NPF_ENTRY_BYTES,
            tt_pump_place_meta(piece.channel,
                               npf_end_ring_addr(lap, units, layers) + piece.to * TT_NPF_ENTRY_BYTES));
    }
    // Loaded gates always follow the full chip order, even at a lane boundary.
    if ((rows == 128u || (npf_dual_program() && layers && cross.request == 32u)) && cross.place + 1u < cross.request) {
        const uint32_t second = (cross.place + 2u) % cross.request;
        const uint32_t named = second ? lap : wrap.mark_lap;
        for (uint32_t lane = 0; lane < lanes; ++lane) {
            add(cross.order.at(second), lane, TT_NPF_CAST_WORD, npf_cast_mark(npf_table_lap(named, layers, chunk_laps)), 64u,
                tt_pump_place_meta(TT_EP32_PUMP_PLACE_TILES, marks + (cross.chip * lanes + lane) * 64u));
        }
    }
    for (uint32_t lane = 0; lane < lanes; ++lane) {
        add(cast.marks_to, lane, TT_NPF_CAST_WORD, npf_cast_mark(npf_table_lap(mark_lap, layers, chunk_laps)), 64u,
            tt_pump_place_meta(TT_EP32_PUMP_PLACE_TILES, marks + (cross.chip * lanes + lane) * 64u));
    }
    for (uint32_t t = 0; t < cross.casts; ++t) {
        std::vector<uint32_t> image(16u);
        image[0] = uint32_t(lists[t].size());
        const uint32_t *words = (const uint32_t *)lists[t].data();
        image.insert(image.end(), words, words + lists[t].size() * sizeof(TtNpfCastEntry) / 4u);
        image.resize((image.size() + 15u) / 16u * 16u);
        if (image.size() * 4u > npf_window_list_bytes) {
            throw std::runtime_error("npf cast: a window's list passes its place");
        }
        write_tile_bytes(api, chip, dram_endpoint(t, 1u).coord, npf_window_list_addr(lap), image.data(),
                         image.size() * 4u);
    }
}

// A source layer's entries' cast of a home of one request over the homes: the home's rows of a lap have made
// entries `first` to `first + count - 1` of the request's caches, whose main KV pages `kv` and index K pages
// `index` every home has alike; their chunks go to every other home, a chunk a piece to where it lies, then a lane's
// mark `mark` to that home's entries gate. Cast tile t's list goes in channel t at npf_entries_list_addr(n), the
// run's n-th such cast, a pump's pieces one tile's. A list has room for the cast whole, a home's rows' at an entry a
// row. In a packed chunk the chunks go to the other homes of the home's own request (`own`, npf_part_cross) alone,
// and a home of another request takes the marks alone, which its gate counts as every home's; unpacked, `own` is
// `cross`.
constexpr uint32_t npf_entries_list_bytes = 0x8000u;
static_assert(64u + (TT_EP32_CHIPS - 1u) *
                        (npf_inplace_rows / TT_DSV41_KV_CHUNK_ENTRIES + npf_inplace_rows / TT_DSV41_INDEX_CHUNK_KEYS +
                         EthGrid::lanes) *
                        sizeof(TtNpfCastEntry) <=
              npf_entries_list_bytes);
static uint32_t npf_entries_list_addr(uint32_t n) {
    if ((n + 1u) * npf_entries_list_bytes > npf_bench.casts.span) {
        throw std::runtime_error("npf cast: source lap " + std::to_string(n) + " passes the entries' lists");
    }
    return npf_bench.casts.of(3u) + n * npf_entries_list_bytes;
}
// A chip's copy tile k's list of the experts' copies it casts, a paced one (TtNpfCastJob's budget), in channel k.
static uint32_t npf_copy_list_addr() {
    return npf_bench.casts.of(4u);
}
static_assert(128u + TT_NPF_CAST_LIST_ENTRIES * sizeof(TtNpfCastEntry) <= ((npf_cast_list_bytes + 0xFFFFu) & ~0xFFFFu));
// A combine's list holds a lap whose every pair is one chip's.
static_assert(npf_combine_list_entries(npf_inplace_rows) <= TT_NPF_CAST_LIST_ENTRIES);
static void npf_entries_lists(TtSimApi &api, size_t chip, const NpfCross &cross, const NpfCross &own,
                              const std::vector<uint32_t> &kv, const std::vector<uint32_t> &index, uint32_t first,
                              uint32_t count, uint32_t mark, uint32_t n, uint32_t page) {
    constexpr uint32_t lanes = EthGrid::lanes, kv_each = TT_DSV41_KV_CHUNK_ENTRIES;
    constexpr uint32_t index_each = TT_DSV41_INDEX_CHUNK_KEYS;
    static_assert(TT_DSV41_KV_CHUNK_BYTES % 64u == 0u && TT_DSV41_KV_CHUNK_BYTES <= TT_NPF_ROW_BYTES &&
                  TT_DSV41_INDEX_CHUNK_BYTES % 64u == 0u && TT_DSV41_INDEX_CHUNK_BYTES <= TT_NPF_ROW_BYTES);
    if (cross.request < 2u || first % index_each || count % index_each || first % kv_each || count % kv_each) {
        throw std::runtime_error("npf cast: a home's new entries are whole chunks of a request over the homes");
    }
    // The chunks: where each lies in a home's DRAM and its bytes.
    struct Chunk {
        TtDsv41DramChunk at;
        uint32_t bytes;
    };
    std::vector<Chunk> chunks;
    for (uint32_t e = first; e < first + count; e += kv_each) {
        chunks.push_back({dsv41_kv_chunk(kv.at(page + e / TT_DSV41_KV_PAGE_ENTRIES), e), TT_DSV41_KV_CHUNK_BYTES});
    }
    for (uint32_t k = first / index_each; k < (first + count) / index_each; ++k) {
        chunks.push_back(
            {dsv41_index_page_chunk(index.at(page * (TT_DSV41_KV_PAGE_ENTRIES / TT_NPF_INDEX_PAGE_KEYS) + k * index_each / TT_NPF_INDEX_PAGE_KEYS), k), TT_DSV41_INDEX_CHUNK_BYTES});
    }
    const uint32_t marks = npf_pacer_marks_at(npf_pacer_place().marks, npf_gate_entries);
    std::vector<std::vector<TtNpfCastEntry>> lists(cross.casts);
    for (uint32_t to : cross.order) {
        if (to == cross.chip) {
            continue;
        }
        const auto add = [&](uint32_t lane, uint32_t from, uint32_t addr, uint32_t bytes, uint32_t meta) {
            const uint32_t q = cross.pumps.next[lane][to];
            lists[q % cross.casts].push_back({from, addr, bytes / 64u, q, tt_pump_route(to, lane, TT_EP32_PUMP_GRID),
                                              meta, tt_pump_place_kind(bytes), 1u << to});
        };
        const bool owned = std::ranges::find(own.order, to) != own.order.end();
        for (uint32_t i = 0; owned && i < chunks.size(); ++i) {
            const Chunk &chunk = chunks[i];
            add(i % lanes, npf_cast_from(chunk.at.channel, i / lanes % 2u), chunk.at.addr, chunk.bytes,
                tt_pump_place_meta(chunk.at.channel, chunk.at.addr));
        }
        for (uint32_t lane = 0; lane < lanes; ++lane) {
            add(lane, TT_NPF_CAST_WORD, mark, 64u,
                tt_pump_place_meta(TT_EP32_PUMP_PLACE_TILES, marks + (cross.chip * lanes + lane) * 64u));
        }
    }
    for (uint32_t t = 0; t < cross.casts; ++t) {
        std::vector<uint32_t> image(16u);
        image[0] = uint32_t(lists[t].size());
        const uint32_t *words = (const uint32_t *)lists[t].data();
        image.insert(image.end(), words, words + lists[t].size() * sizeof(TtNpfCastEntry) / 4u);
        image.resize((image.size() + 15u) / 16u * 16u);
        if (image.size() * 4u > npf_entries_list_bytes) {
            throw std::runtime_error("npf cast: an entries' list passes its place");
        }
        write_tile_bytes(api, chip, dram_endpoint(t, 1u).coord, npf_entries_list_addr(n), image.data(),
                         image.size() * 4u);
    }
}

// Loads the held tile `worker` with tile `tile`'s job of `programs` under the pacer tile `pacer`, its go cleared, and
// returns the job's nonce.
static uint32_t npf_program_load(TtSimApi &api, size_t chip, const TensixWorker &worker, const NpfPrograms &programs,
                                 uint32_t tile, uint32_t laps, uint32_t turns, const TensixWorker &pacer,
                                 uint32_t rounds = 1u, const TtNpfProgramJob *other = nullptr) {
    TtNpfProgramJob job =
        programs.job(tile, laps, turns, pacer.coord, npf_pacer_place().done + tile * uint32_t(sizeof(TtNpfGo)),
                     TT_NPF_PROGRAM_GO_ADDR + 2u * uint32_t(sizeof(TtNpfGo)), rounds);
    if (other) {
        if (other->count != job.count || other->period != job.period || other->laps != job.laps ||
            other->turns != job.turns || other->table_coord != job.table_coord || !other->table_addr ||
            other->table_addr % 64u || other->done_coord != job.done_coord || job.laps >= dsv41_post::narrow)
            throw std::runtime_error("npf dual: incompatible tile tables");
        job.narrow_addr = other->table_addr;
    }
    load_ep32_job(api, chip, worker.coord, job);
    const TtNpfGo lines[3] = {};
    write_tile_bytes(api, chip, worker.coord, TT_NPF_PROGRAM_GO_ADDR, lines, sizeof(lines));
    return job.nonce;
}

// Loads the held tile `worker` with its list of units and the bench's stores, its counts zero, and returns its job of
// `passes` passes.
static TtNpfUnitsJob npf_tile_load(TtSimApi &api, size_t chip, const TensixWorker &worker,
                                   const std::vector<TtNpfUnit> &list, uint32_t passes,
                                   uint32_t shared_rows = TT_NPF_UNIT_ROWS) {
    const NpfPlace at = npf_place();
    if (list.empty() || list.size() > npf_bench_list_units) {
        throw std::runtime_error("npf: a tile's list of " + std::to_string(list.size()) + " units");
    }
    const std::vector<TtNpfUnitCounts> counts(npf_bench_list_units + 2u);
    const TtNpfStores stores = npf_bench_stores(worker, shared_rows);
    npf_l1_write(api, chip, worker.coord, at.counts, counts.data(), counts.size() * sizeof(TtNpfUnitCounts));
    npf_l1_write(api, chip, worker.coord, at.list, list.data(), list.size() * sizeof(TtNpfUnit));
    npf_l1_write(api, chip, worker.coord, at.stores, &stores, sizeof(stores));
    return {ep32_nonce(),
            0,
            TT_EP32_KIND_NPF_UNITS,
            uint32_t(list.size()),
            passes,
            at.list,
            at.counts,
            at.x,
            at.rows,
            at.ring,
            at.hidden,
            at.cycles,
            at.stores,
            0u,
            0u,
            0u};
}

// Loads the held tile `worker` for a plan tile's lists (TtNpfUnitsJob's go_addr): the bench's stores, its counts and
// its go zero, and its answers to done_addr of the tile done_coord. Returns its job of `passes` passes.
static TtNpfUnitsJob npf_tile_planned(TtSimApi &api, size_t chip, const TensixWorker &worker, uint32_t passes,
                                      uint32_t shared_rows, uint32_t done_coord, uint32_t done_addr) {
    const NpfPlace at = npf_place();
    const std::vector<TtNpfUnitCounts> counts(npf_bench_list_units + 2u);
    std::array<TtNpfStores, TT_NPF_STORE_PLACES> stores = npf_bench_store_table(worker, shared_rows);
    // A stream's rows are the ring's (TtNpfPlanJob).
    for (TtNpfStores &place : stores) {
        place.x_addr = npf_stream_passes ? npf_bench.x.addr : place.x_addr;
        place.record_addr = npf_stream_passes ? npf_bench.records.addr : place.record_addr;
    }
    const TtNpfGo go{};
    npf_l1_write(api, chip, worker.coord, at.counts, counts.data(), counts.size() * sizeof(TtNpfUnitCounts));
    npf_l1_write(api, chip, worker.coord, at.stores, stores.data(), sizeof(stores));
    npf_l1_write(api, chip, worker.coord, at.go, &go, sizeof(go));
    return {ep32_nonce(),
            0,
            TT_EP32_KIND_NPF_UNITS,
            npf_bench_list_units,
            passes,
            at.list,
            at.counts,
            at.x,
            at.rows,
            at.ring,
            at.hidden,
            at.cycles,
            at.stores,
            at.go,
            done_coord,
            done_addr};
}

// A program tile's units entry in place: the tile's list as the pacer lays it, or with `down` the second of its
// lists, its units' down parts, whose cycles go a line after the first's.
static TtNpfUnitsJob npf_units_entry(TtSimApi &api, size_t chip, const TensixWorker &worker, uint32_t shared_rows,
                                     bool down) {
    TtNpfUnitsJob job = npf_tile_planned(api, chip, worker, 1u, shared_rows, 0u, 0u);
    job.go_addr = 0u;
    job.list_addr += down ? npf_bench_list_units * uint32_t(sizeof(TtNpfUnit)) : 0u;
    job.cycles_addr += down ? 64u : 0u;
    return job;
}

// A tile's cycles once its job is done (TtNpfUnitsJob's cycles_addr).
static NpfCycles npf_tile_cycles(TtSimApi &api, size_t chip, uint32_t coord) {
    NpfCycles cycles;
    read_tile_bytes(api, chip, coord, npf_place().cycles, cycles.data(), sizeof(cycles));
    return cycles;
}

// The record of rank `rank` of row `row` as the bench's units on `worker` write it (TtNpfStores), [column] BF16.
static std::vector<uint16_t> npf_read_record(TtSimApi &api, size_t chip, const TensixWorker &worker, uint32_t row,
                                             uint32_t rank) {
    const uint32_t record = npf_record_index(row, rank), half = TT_BH_DRAM_CHANNELS / 2u;
    std::vector<uint16_t> got(TT_NPF_ROW_OUT_BYTES / 2u);
    read_tile_bytes(api, chip, dram_endpoint(npf_bench_stores(worker, 1u).column * half + record % half, 1u).coord,
                    npf_bench.records.addr + record / half * TT_NPF_ROW_OUT_BYTES, got.data(), got.size() * 2u);
    return got;
}

// Checks the slots `sampled` of a finished unit on `worker`: each one's record against the proxy of the store's row
// through `expert`.
static void npf_unit_check(TtSimApi &api, size_t chip, const TensixWorker &worker, const NpfStore &store,
                           const NpfUnitRows &rows, const std::vector<uint8_t> &expert,
                           const std::vector<uint32_t> &sampled) {
    std::atomic<uint32_t> bad{0};
    std::vector<std::vector<uint16_t>> got;
    for (uint32_t slot : sampled) {
        got.push_back(npf_read_record(api, chip, worker, rows.rows[slot], rows.ranks[slot]));
    }
    host_parallel(sampled.size(), [&](size_t s) {
        const uint32_t row = rows.rows[sampled[s]];
        const std::vector<uint16_t> want =
            npf_unit_row(expert.data(), store.token(row).data(), store.scales[row], rows.weights[sampled[s]]);
        for (uint32_t i = 0; i < want.size(); ++i) {
            bad += got[s][i] != want[i];
        }
    });
    if (bad != 0u) {
        throw std::runtime_error("npf unit of " + std::to_string(rows.rows.size()) + " rows from row " +
                                 std::to_string(rows.rows.front()) + ": " + std::to_string(bad.load()) +
                                 " of the sampled rows' columns differ from the proxy");
    }
}

// A unit's compute floor in cycles: its MVMULs one a cycle and its hidden values' SwiGLU at npf_swiglu_cycles each,
// one after the other on the one core.
static double npf_unit_floor(uint32_t rows) {
    const double mvmuls = 2.0 * TT_NPF_BANK_STRIPS * (rows / TT_MVMUL_TILE_DIM) *
                          (TT_NPF_GATE_UP_BANKS * TT_DSV41_GATE_UP_K_TILES + TT_NPF_DOWN_BANKS * TT_DSV41_DOWN_K_TILES);
    return mvmuls + npf_swiglu_cycles * rows * TT_DSV41_DOWN_K_TILES * TT_MVMUL_TILE_DIM;
}

// Starts the loaded tiles together at the time it returns.
static std::chrono::steady_clock::time_point npf_start_tiles(TtSimApi &api, size_t chip,
                                                             const std::vector<uint32_t> &coords, double mhz) {
    const auto at = std::chrono::steady_clock::now() + std::chrono::milliseconds(5);
    start_ep32_jobs(api, chip, coords, wall_clock_at(api, chip, coords.front(), mhz, at));
    return at;
}
// Waits for all of the started tiles, `limit` from now, and returns the host's seconds from their start `at` to
// the last result seen.
static double npf_wait_tiles(TtSimApi &api, size_t chip, const std::vector<uint32_t> &coords,
                             const std::vector<uint32_t> &nonces, std::chrono::steady_clock::time_point at,
                             std::chrono::seconds limit) {
    const auto deadline = std::chrono::steady_clock::now() + limit;
    for (size_t i = 0; i < coords.size(); ++i) {
        (void)finish_ep32_job(api, chip, coords[i], nonces[i], deadline, "npf units");
    }
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - at).count();
}

// Waits for a chip's program tiles and their pacer, the last of `coords`, as npf_wait_tiles does. When one does not
// finish, the error says how far the turns got: the pacer's error and why its plan gave up, and of the first tiles
// that had not answered the turn they were given, the entry each was at and its error.
// Whether a wait's error is of a chip that reads all ones: it is read no more, since more such reads can end in a
// machine check of the host.
static bool npf_reads_lost(const std::runtime_error &e) {
    return std::string_view(e.what()).ends_with("no longer answers the host's reads");
}
// Why a plan gave up (TT_NPF_PLAN_GAVE_UP_*, a word a tile left), named.
static std::string npf_plan_gave_up_name(uint32_t why) {
    static const char *const names[] = {"nothing",
                                        "a route names no expert",
                                        "more chains than the plan's",
                                        "more rounds than the plan's",
                                        "a tile's units past its list",
                                        "an expert's routes past the work area",
                                        "a home's list of pairs past its rows' or not the lap's",
                                        "a lap's units past its hidden records",
                                        "a post's laps not a chunk's layers' from the lap after the last given on",
                                        "a home's counted rows past its rows or off a unit's row in two chains"};
    static_assert(std::size(names) == TT_NPF_PLAN_GAVE_UP_COUNTED + 1u);
    return why < std::size(names) ? names[why] : "a reason this build does not know, " + std::to_string(why);
}

// Where a chip's program tiles `coords`, its pacer the last, stand: the pacer's error and its plan's, its gates'
// least marks, the turns given and the first tiles behind them. With `pacer_only` no tile but the pacer is read:
// the last turn any tile answered and the tiles that have not answered it.
static std::string npf_programs_state(TtSimApi &api, size_t chip, const std::vector<uint32_t> &coords,
                                      bool pacer_only = false) {
    constexpr NpfPacerPlace place = npf_pacer_place();
    const uint32_t pacer = coords.back(), tiles = uint32_t(coords.size()) - 1u;
    std::vector<TtNpfGo> done(tiles);
    std::array<uint32_t, 16> cycles;
    TtEp32Result result;
    read_tile_bytes(api, chip, pacer, place.done, done.data(), done.size() * sizeof(TtNpfGo));
    read_tile_bytes(api, chip, pacer, place.cycles, cycles.data(), sizeof(cycles));
    read_tile_bytes(api, chip, pacer, TT_EP32_RESULT_ADDR, &result, sizeof(result));
    std::string text = "the pacer's error " + std::to_string(result.error) + ", its plan gave up for " +
                       npf_plan_gave_up_name(cycles[TT_NPF_PLAN_GAVE_UP_WORD]) + " at lap " +
                       std::to_string(cycles[TT_NPF_PLAN_GAVE_UP_WORD + 1u]) + " over " +
                       std::to_string(cycles[TT_NPF_PLAN_GAVE_UP_WORD + 2u]);
    // A home's list given up for: its line as the pacer read it (the packed words, npf_fw.cpp's expert turn).
    if (cycles[TT_NPF_PLAN_GAVE_UP_WORD] == TT_NPF_PLAN_GAVE_UP_PAIRS) {
        text += " (its list's line: " + std::to_string(cycles[TT_NPF_PLAN_PACKED_WORD]) + " pairs, mark " +
                std::to_string(cycles[TT_NPF_PLAN_PACKED_WORD + 1u]) + "; the lap's mark " +
                std::to_string(cycles[TT_NPF_PLAN_PACKED_WORD + 2u]) + ")";
    }
    // Lists whose marks came before them, read again until they came (npf_fw.cpp's expert turn).
    if (cycles[7] != 0u) {
        text += "; " + std::to_string(cycles[7]) + " lists read again, the longest wait " + std::to_string(cycles[8]) +
                " cycles";
    }
    // A gate's marks, where the chip runs with others: the least of them and whose it is.
    for (uint32_t g = 0; g < TT_NPF_PACER_GATES; ++g) {
        std::vector<uint32_t> marks(npf_pacer_marks * 16u);
        read_tile_bytes(api, chip, pacer, npf_pacer_marks_at(place.marks, g), marks.data(), marks.size() * 4u);
        uint32_t least = 0;
        for (uint32_t m = 0; m < npf_pacer_marks; ++m) {
            least = marks[m * 16u] < marks[least * 16u] ? m : least;
        }
        if (marks[least * 16u] != ~0u) {
            text += "; gate " + std::to_string(g) + "'s least mark " + std::to_string(marks[least * 16u]) + ", chip " +
                    std::to_string(least / EthGrid::lanes) + "'s";
        }
    }
    if (pacer_only) {
        const uint32_t most = std::ranges::max(done, {}, &TtNpfGo::pass).pass;
        const auto below = std::ranges::count_if(done, [&](const TtNpfGo &go) { return go.pass < most; });
        return text + "; the last turn answered " + std::to_string(most) + ", " + std::to_string(below) +
               " tiles not yet";
    }
    uint32_t given = 0, behind = 0;
    for (uint32_t t = 0; t < tiles; ++t) {
        TtNpfGo go;
        read_tile_bytes(api, chip, coords[t], TT_NPF_PROGRAM_GO_ADDR, &go, sizeof(go));
        given = std::max(given, go.pass);
        if (done[t].pass >= go.pass || ++behind > 6u) {
            continue;
        }
        TtNpfProgramEntry entry;
        read_tile_bytes(api, chip, coords[t], TT_NPF_PROGRAM_ENTRY_ADDR, &entry, sizeof(entry));
        read_tile_bytes(api, chip, coords[t], TT_EP32_RESULT_ADDR, &result, sizeof(result));
        text += "; tile " + std::to_string(t) + " answered turn " + std::to_string(done[t].pass) +
                ", at an entry of kind " + std::to_string(entry.job[2]) + " and turn " + std::to_string(entry.turn) +
                ", its error " + std::to_string(result.error);
        if (entry.job[2] != TT_EP32_KIND_NPF_UNITS) {
            continue;
        }
        // A units entry's units as the go gave them: each one's rows, own rows, chain and banks, and its counts
        // with its chain's neighbours.
        TtNpfUnitsJob job;
        std::memcpy(&job, entry.job, sizeof(job));
        const uint32_t units = std::min(go.units, 8u);
        std::vector<TtNpfUnit> list(units);
        std::vector<TtNpfUnitCounts> counts(units);
        read_tile_bytes(api, chip, coords[t], job.list_addr, list.data(), list.size() * sizeof(TtNpfUnit));
        read_tile_bytes(api, chip, coords[t], job.counts_addr, counts.data(), counts.size() * sizeof(TtNpfUnitCounts));
        text += ", its go's " + std::to_string(go.units) + " units (rows/own/chain/first bank/banks/landed/ready):";
        for (uint32_t u = 0; u < units; ++u) {
            text += " " + std::to_string(list[u].rows) + "/" + std::to_string(list[u].count) + "/" +
                    std::to_string(list[u].chain) + "/" + std::to_string(list[u].bank_first) + "/" +
                    std::to_string(list[u].bank_count) + "/" + std::to_string(counts[u].landed) + "/" +
                    std::to_string(counts[u].ready);
        }
    }
    // The pacer's last plan of an expert stage (NpfPlan's first words).
    uint32_t plan[2];
    read_tile_bytes(api, chip, pacer, place.work + TT_NPF_PACER_WORK_BYTES, plan, sizeof(plan));
    return text + "; the pacer's last plan " + std::to_string(plan[0]) + " chains in " + std::to_string(plan[1]) +
           " rounds; the turns given " + std::to_string(given) + ", " + std::to_string(behind) + " tiles behind";
}
// The least turn a chip's program tiles have answered its pacer (`coords`' last).
static uint32_t npf_programs_answered(TtSimApi &api, size_t chip, const std::vector<uint32_t> &coords) {
    std::vector<TtNpfGo> done(coords.size() - 1u);
    read_tile_bytes(api, chip, coords.back(), npf_pacer_place().done, done.data(), done.size() * sizeof(TtNpfGo));
    return std::ranges::min(done, {}, &TtNpfGo::pass).pass;
}
static double npf_wait_programs(TtSimApi &api, size_t chip, const std::vector<uint32_t> &coords,
                                const std::vector<uint32_t> &nonces, std::chrono::steady_clock::time_point at,
                                std::chrono::seconds limit) {
    try {
        return npf_wait_tiles(api, chip, coords, nonces, at, limit);
    } catch (const std::runtime_error &e) {
        if (npf_reads_lost(e)) {
            throw;
        }
        throw std::runtime_error(std::string(e.what()) + "; " + npf_programs_state(api, chip, coords));
    }
}
// Starts the loaded tiles together, waits for all of them and returns the host's seconds from their start to the
// last result seen. `during` runs once they are started.
template<typename During>
static double npf_run_tiles(TtSimApi &api, size_t chip, const std::vector<uint32_t> &coords,
                            const std::vector<uint32_t> &nonces, double mhz, std::chrono::seconds limit,
                            During &&during) {
    const auto at = npf_start_tiles(api, chip, coords, mhz);
    during();
    return npf_wait_tiles(api, chip, coords, nonces, at, limit);
}

// `count` rows of the store from `first` on at rank `rank`, each with a random weight.
static NpfUnitRows npf_bench_rows(uint32_t first, uint32_t count, uint32_t rank, std::mt19937 &random) {
    NpfUnitRows rows;
    for (uint32_t i = 0; i < count; ++i) {
        rows.rows.push_back(first + i);
        rows.ranks.push_back(rank);
        rows.weights.push_back(0.05f + float(random() % 4096u) / 4096.0f);
    }
    return rows;
}

// A whole table is taken as held by its edge rows (npf_share_lay_bucket, npf_share_lay_embed), which a bench that
// writes the chip's DRAM for anything else may leave standing around what it writes: the first row of each table
// is marked as no table's, so a run on whole tables after it lays them again.
// A run in place marks before its lay, the marks' places being its stores': a mark in a store it has laid is
// refused, and none is written in `kept`, the stores it holds whole from a run before (the tokens' table's and
// Engram's tables').
static void npf_tables_mark(TtSimApi &api, size_t chip, const std::vector<const char *> &kept) {
    const uint32_t dram = dram_endpoint(0u, 1u).coord;
    for (const std::array<uint32_t, 2> &mark : npf_table_marks()) {
        const char *store = npf_bench_laid || !kept.empty() ? npf_mark_store(npf_bench, mark) : nullptr;
        if (npf_bench_laid && store) {
            char text[200];
            std::snprintf(text, sizeof(text),
                          "npf: a table's mark at 0x%x of the first channel falls in the store %s that the run in "
                          "place has laid: the marks come before the lay",
                          mark[0], store);
            throw std::runtime_error(text);
        }
        if (store && std::ranges::any_of(kept, [&](const char *name) { return std::strcmp(store, name) == 0; })) {
            continue;
        }
        const std::vector<uint8_t> marked(mark[1], uint8_t(0xA5u));
        write_tile_bytes(api, chip, dram, mark[0], marked.data(), marked.size());
    }
}

// The tiles of a chip whose bench lays no whole tables, its tables marked before the bench writes anything.
static std::vector<TensixWorker> npf_bench_workers(TtSimApi &api, size_t chip) {
    npf_tables_mark(api, chip, {});
    return chip_workers(api, chip);
}
// The same of a chip whose weights the run has laid already (`laid`, NpfLayerEnds'): its tables were marked before
// that lay, since the marks' places are weights' in a map in place.
static std::vector<TensixWorker> npf_laid_workers(TtSimApi &api, size_t chip, bool laid) {
    return laid ? chip_workers(api, chip) : npf_bench_workers(api, chip);
}

// An expert unit on one core of `chip` (TtNpfUnitsJob, a list of one): a random expert in the chip's DRAM over 64 and
// 16 random rows, which it gathers from DRAM into its spans. Sampled rows against the proxy, and the unit's cycles
// against its compute floor, its gather's against the UNPACRs, a row's K chunk each; beside them the rate the tile
// took the expert from DRAM over the job.
void npf_unit_bench(TtSimApi &api, size_t chip) {
    const TensixWorker worker = npf_bench_workers(api, chip).front();
    const uint32_t coord = worker.coord, dram = dram_endpoint(1u, 1u).coord;
    const double mhz = tile_clock_mhz(api, chip, coord);
    std::mt19937 random(7474u);
    hold_ep32_worker(api, chip, coord);
    const std::vector<uint8_t> expert = npf_random_expert(random);
    write_tile_bytes(api, chip, dram, npf_bench_expert_addr, expert.data(), expert.size());
    const NpfStore store(TT_NPF_UNIT_ROWS + 16u, random);
    store.write(api, chip);
    for (const auto &[first, count] : {std::pair{0u, TT_NPF_UNIT_ROWS}, {TT_NPF_UNIT_ROWS, 16u}}) {
        const NpfUnitRows rows = npf_bench_rows(first, count, 0u, random);
        TtNpfUnit unit{
            count, count, 0u, dram, npf_bench_expert_addr, 0u, 0u, 0u, 0u, 0u, 0u, npf_bench_stores(worker, 1u).column,
            0u,    0u,    0u, 0u};
        NpfLists lists;
        lists.add(rows.list(), unit);
        lists.write(api, chip);
        (void)run_ep32_job(api, chip, coord, mhz, npf_tile_load(api, chip, worker, {unit}, 1u), "npf unit");
        const NpfCycles cycles = npf_tile_cycles(api, chip, coord);
        npf_unit_check(api, chip, worker, store, rows, expert, {0u, count / 3u, count - 1u});
        const double compute = double(cycles[0] - cycles[6] - cycles[8]),
                     unpacks = double(count) * TT_DSV41_GATE_UP_K_TILES;
        std::printf(
            "npf unit, %u rows of one expert: %u cycles (%.1f us at %.0f MHz), %u waiting on the NoC, %u in "
            "its matmuls; %.1f MB from DRAM at %.1f GB/s; without its gather and records %.0f, the compute floor %.0f "
            "cycles: %.0f%%; the gather %u cycles (%.1f%% of the unit), its spans %u, %.2f cycles an "
            "UNPACR; the outputs into rows' records %u cycles (%.1f%%); sampled rows bit-exact\n",
            count, cycles[0], double(cycles[0]) / mhz, mhz, cycles[1], cycles[2], double(TT_NPF_EXPERT_BYTES) / 1e6,
            double(TT_NPF_EXPERT_BYTES) * mhz / (1e3 * cycles[0]), compute, npf_unit_floor(count),
            100.0 * npf_unit_floor(count) / compute, cycles[6], 100.0 * cycles[6] / double(cycles[0]), cycles[7],
            cycles[7] / unpacks, cycles[8], 100.0 * cycles[8] / double(cycles[0]));
    }
    // A unit's parts alone on the tile (TtNpfUnit's bank_count), timed and not checked: the first up part and the
    // first down part of 2 and of 4 up parts, of the routed expert and of bytes as long as a wide one.
    std::vector<uint8_t> wide(TT_NPF_WIDE_EXPERT_BYTES);
    std::ranges::generate(wide, [&] { return uint8_t(random()); });
    const NpfUnitRows rows = npf_bench_rows(0u, TT_NPF_UNIT_ROWS, 0u, random);
    for (const uint32_t chain : {0u, TT_NPF_UNIT_WIDE}) {
        if (chain) {
            write_tile_bytes(api, chip, dram, npf_bench_expert_addr, wide.data(), wide.size());
        }
        TtNpfUnit unit{TT_NPF_UNIT_ROWS,
                       TT_NPF_UNIT_ROWS,
                       chain,
                       dram,
                       npf_bench_expert_addr,
                       0u,
                       0u,
                       0u,
                       0u,
                       0u,
                       0u,
                       npf_bench_stores(worker, 1u).column,
                       0u,
                       0u,
                       0u,
                       npf_bench.hidden.addr};
        NpfLists lists;
        lists.add(rows.list(), unit);
        lists.write(api, chip);
        std::string text;
        for (const uint32_t ups : {0u, 2u, 4u}) {
            for (uint32_t down = 0; down < (ups ? 2u : 1u); ++down) {
                const TtNpfUnit part =
                    ups ? npf_unit_part(unit, down, 0u, down ? npf_unit_down_parts(ups) : ups) : unit;
                (void)run_ep32_job(api, chip, coord, mhz, npf_tile_load(api, chip, worker, {part}, 1u),
                                   "npf unit part");
                const NpfCycles cycles = npf_tile_cycles(api, chip, coord);
                char one[160];
                std::snprintf(one, sizeof(one),
                              "; %s%u banks %.0f us (%.0f waiting on the NoC, %.0f in matmuls, %.0f the gather)",
                              ups == 0u ? "whole, "
                              : down    ? "a down part, "
                                        : "an up part, ",
                              part.bank_count ? part.bank_count : npf_unit_banks(chain != 0u), cycles[0] / mhz,
                              cycles[1] / mhz, cycles[2] / mhz, cycles[6] / mhz);
                text += one;
            }
        }
        std::printf("npf unit in parts, %u rows of %s expert%s\n", TT_NPF_UNIT_ROWS, chain ? "a wide" : "a routed",
                    text.c_str());
    }
}

// An expert's chain on `chip` (npf.h): one DRAM read of the expert, each unit handing its banks to the next tile.
// Every unit's sampled rows against the proxy, and the chain's cycles (its slowest unit's, all started together)
// against one 64-row unit's compute floor: the relay has to hide under the matmuls.
void npf_chain_bench(TtSimApi &api, size_t chip) {
    const std::vector<TensixWorker> workers = npf_bench_workers(api, chip);
    const uint32_t dram = dram_endpoint(1u, 1u).coord;
    const double mhz = tile_clock_mhz(api, chip, workers.front().coord);
    const NpfPlace at = npf_place();
    std::mt19937 random(7575u);
    const std::vector<uint8_t> expert = npf_random_expert(random);
    write_tile_bytes(api, chip, dram, npf_bench_expert_addr, expert.data(), expert.size());
    const NpfStore store(6u * TT_NPF_UNIT_ROWS, random);
    store.write(api, chip);
    const std::vector<std::vector<uint32_t>> chains = {{64u, 64u}, {64u, 64u, 32u}, {64u, 64u, 64u, 64u, 64u, 64u}};
    for (const std::vector<uint32_t> &chain : chains) {
        std::vector<NpfUnitRows> rows;
        std::vector<TtNpfUnit> units;
        std::vector<uint32_t> coords, nonces;
        std::vector<TensixWorker> tiles;
        NpfLists lists;
        for (size_t i = 0; i < chain.size(); ++i) {
            tiles.push_back(workers.at(chain.size() - 1u - i));
            coords.push_back(tiles.back().coord);
            hold_ep32_worker(api, chip, coords.back());
        }
        for (size_t i = 0; i < chain.size(); ++i) {
            const bool last = i + 1u == chain.size();
            rows.push_back(npf_bench_rows(uint32_t(i) * TT_NPF_UNIT_ROWS, chain[i], 0u, random));
            units.push_back({chain[i], chain[i], (i ? TT_NPF_UNIT_FED : 0u) | (last ? 0u : TT_NPF_UNIT_FEEDS), dram,
                             npf_bench_expert_addr, i ? coords[i - 1u] : 0u, npf_counts_addr(at, 0u),
                             last ? 0u : coords[i + 1u], npf_counts_addr(at, 0u), 0u, 0u,
                             npf_bench_stores(tiles[i], 1u).column, 0u, 0u, 0u, 0u});
            lists.add(rows[i].list(), units[i]);
            const TtNpfUnitsJob job = npf_tile_load(api, chip, tiles[i], {units[i]}, 1u);
            nonces.push_back(job.nonce);
            load_ep32_job(api, chip, coords[i], job);
        }
        lists.write(api, chip);
        (void)npf_run_tiles(api, chip, coords, nonces, mhz, std::chrono::seconds(5), [] {});
        uint32_t slowest = 0;
        std::string each;
        for (size_t i = 0; i < chain.size(); ++i) {
            const NpfCycles cycles = npf_tile_cycles(api, chip, coords[i]);
            npf_unit_check(api, chip, tiles[i], store, rows[i], expert, {0u, chain[i] / 3u, chain[i] - 1u});
            slowest = std::max(slowest, cycles[0]);
            each += " [" + std::to_string(chain[i]) + " rows: " + std::to_string(cycles[0]) + ", waited " +
                    std::to_string(cycles[1]) + "]";
        }
        const double floor = npf_unit_floor(TT_NPF_UNIT_ROWS);
        std::printf("npf chain of %zu units, one read of the expert: %u cycles (%.1f us at %.0f MHz), %.0f%% of a "
                    "64-row unit's compute floor (%.0f);%s; sampled rows bit-exact\n",
                    chain.size(), slowest, double(slowest) / mhz, mhz, 100.0 * floor / double(slowest), floor,
                    each.c_str());
    }
}

// The rate a chip's DRAM gives its tiles (dram-bench: 510 GB/s at 1 to 15 readers a channel).
constexpr double npf_chip_dram_gbs = 512.0;

// A row's sum of its records ([part][column], BF16) as a sums job adds them (npf.h): the pairs in turn into FP32 Dst,
// packed to BF16.
static std::vector<uint16_t> npf_sum_row(const uint16_t *parts) {
    constexpr uint32_t dim = TT_MVMUL_TILE_DIM, columns = TT_NPF_ROW_OUT_BYTES / 2u;
    std::vector<uint16_t> sum(columns);
    for (uint32_t first = 0; first < columns; first += dim) {
        uint32_t dst[dim] = {};
        for (uint32_t p = 0; p < TT_NPF_SUM_PARTS; p += 2u) {
            uint32_t a[dim], b[dim] = {};
            for (uint32_t j = 0; j < dim; ++j) {
                a[j] = src_from_bf16_proxy(parts[p * columns + first + j]);
                if (p + 1u < TT_NPF_SUM_PARTS) {
                    b[j] = src_from_bf16_proxy(parts[(p + 1u) * columns + first + j]);
                }
            }
            tt_elwadd_row(a, b, true, dst);
        }
        for (uint32_t j = 0; j < dim; ++j) {
            sum[first + j] = pack_dst_bf16_proxy(dst[j]);
        }
    }
    return sum;
}

// A sums tile's operands in L1: its records, a batch of sums, two chunks of routes, the experts, the stores, its go
// with the line it answers from, and its cycles.
struct NpfSumPlace {
    uint32_t parts, out, routes, experts, stores, go, cycles;
};
static NpfSumPlace npf_sum_place() {
    NpfSumPlace at{};
    at.parts = TT_EP32_INPUT_ADDR;
    at.out = at.parts + TT_NPF_SUM_PARTS_BYTES;
    at.routes = at.out + TT_NPF_SUM_BATCH * TT_NPF_ROW_OUT_BYTES;
    at.experts = at.routes + 2u * TT_NOC_MAX_BULK_BYTES;
    at.stores = at.experts + (TT_NPF_EXPERT_PLACES * uint32_t(sizeof(TtNpfExpert)) + 63u) / 64u * 64u;
    at.go = at.stores + TT_NPF_STORE_PLACES * uint32_t(sizeof(TtNpfStores));
    at.cycles = at.go + 2u * uint32_t(sizeof(TtNpfGo));
    if (at.cycles + 4u * sizeof(uint32_t) > TT_EP32_OUTPUT_END) {
        throw std::runtime_error("npf: a sums tile's operands pass the end of L1");
    }
    return at;
}

// Loads the held tile `worker` with the experts `experts` (their records' columns) and the bench's stores and
// returns its job, the sums of `rows` rows of the pass from `first`: once, or with `passes` each of that many
// passes at a plan tile's go, answered at done_addr of the tile done_coord.
static TtNpfSumsJob npf_sums_load(TtSimApi &api, size_t chip, const TensixWorker &worker,
                                  const std::vector<TtNpfExpert> &experts, uint32_t first, uint32_t rows,
                                  uint32_t shared_rows, uint32_t passes = 0u, uint32_t done_coord = 0u,
                                  uint32_t done_addr = 0u) {
    const NpfSumPlace at = npf_sum_place();
    const std::array<TtNpfStores, TT_NPF_STORE_PLACES> stores = npf_bench_store_table(worker, shared_rows);
    const TtNpfGo go[2] = {};
    npf_l1_write(api, chip, worker.coord, at.experts, experts.data(), experts.size() * sizeof(TtNpfExpert));
    npf_l1_write(api, chip, worker.coord, at.stores, stores.data(), sizeof(stores));
    npf_l1_write(api, chip, worker.coord, at.go, go, sizeof(go));
    return {ep32_nonce(),
            0,
            TT_EP32_KIND_NPF_SUMS,
            first,
            rows,
            at.stores,
            at.experts,
            at.routes,
            at.parts,
            at.out,
            at.cycles,
            passes,
            passes ? at.go : 0u,
            done_coord,
            done_addr,
            0u};
}

// A plan tile's operands in L1: the stores, the experts, the layout, the tiles' answers, its cycles, the count of
// posted passes and its work area, the rest.
struct NpfPlanPlace {
    uint32_t stores, experts, layout, done, cycles, posted, work, work_bytes;
};
static NpfPlanPlace npf_plan_place() {
    NpfPlanPlace at{};
    at.stores = TT_EP32_INPUT_ADDR;
    at.experts = at.stores + TT_NPF_STORE_PLACES * uint32_t(sizeof(TtNpfStores));
    at.layout = at.experts + (TT_NPF_EXPERT_PLACES * uint32_t(sizeof(TtNpfExpert)) + 63u) / 64u * 64u;
    at.done = at.layout + uint32_t(sizeof(TtNpfLayout));
    at.cycles = at.done + TT_NPF_PLAN_ANSWERS * uint32_t(sizeof(TtNpfGo));
    at.posted = at.cycles + 64u;
    at.work = at.posted + 64u;
    at.work_bytes = TT_EP32_OUTPUT_END - at.work;
    return at;
}
// The plan tile's cycles (TtNpfPlanJob's cycles_addr): its run, its parts, and when its first pass left the layer.
using NpfPlanCycles = std::array<uint32_t, 10>;
// A layer chip's plan tile, by chip, as its bench loaded it: for whoever reads a running pipeline's answers.
static uint32_t npf_plan_tile[32] = {};

// A sums tile's cycles once its job is done (TtNpfSumsJob's cycles_addr).
static std::array<uint32_t, 4> npf_sums_cycles(TtSimApi &api, size_t chip, uint32_t coord) {
    std::array<uint32_t, 4> cycles;
    read_tile_bytes(api, chip, coord, npf_sum_place().cycles, cycles.data(), sizeof(cycles));
    return cycles;
}

// Row `row`'s sum as a sums tile wrote it to the bench's stores of pass `pass`, [column] BF16.
static std::vector<uint16_t> npf_read_sum(TtSimApi &api, size_t chip, uint32_t row, uint32_t pass = 0u) {
    std::vector<uint16_t> got(TT_NPF_ROW_OUT_BYTES / 2u);
    read_tile_bytes(api, chip, dram_endpoint(row % TT_BH_DRAM_CHANNELS, 1u).coord,
                    npf_bench.sums.of(pass) + row / TT_BH_DRAM_CHANNELS * TT_NPF_ROW_OUT_BYTES, got.data(),
                    got.size() * 2u);
    return got;
}

// `rows` rows' random routes: 6 experts of the layer's, no two the same, each with a random weight.
static std::vector<TtNpfRoutes> npf_random_routes(uint32_t rows, std::mt19937 &random) {
    std::vector<TtNpfRoutes> routes(rows);
    for (TtNpfRoutes &row : routes) {
        for (uint32_t k = 0; k < TT_DSV41_TOP_K; ++k) {
            do {
                row.expert[k] = uint32_t(random() % TT_DSV41_EXPERTS);
            } while (std::find(row.expert, row.expert + k, row.expert[k]) != row.expert + k);
            row.weight[k] = 0.05f + float(random() % 4096u) / 4096.0f;
        }
    }
    return routes;
}

// A row's sum's compute floor in cycles: its records and the zeros through the two unpackers at 64 B a cycle each
// (tt-isa-documentation UNPACR_Regular.md), the ELWADDs under them, then its PACRs one a cycle.
constexpr double npf_sum_floor_cycles =
    double(TT_NPF_SUM_PARTS + 1u) / 2.0 * TT_NPF_ROW_OUT_BYTES / 64.0 + TT_NPF_ROW_OUT_BYTES / 32.0 / 4.0;

// The sums of `rows` rows a tile on `tiles` tiles spread over `chip`'s (TtNpfSumsJob), a pass of all their rows with
// random routes: random records in the chip's DRAM where the routes put them, one in eight values far off the
// others' exponents so the adder aligns. Every tile's first, middle and last rows against the proxy; the cycles a
// row against the compute floor, and the chip's bytes to and from DRAM against its rate.
void npf_sum_bench(TtSimApi &api, size_t chip, uint32_t tiles, uint32_t rows) {
    constexpr uint32_t columns = TT_NPF_ROW_OUT_BYTES / 2u, half = TT_BH_DRAM_CHANNELS / 2u;
    const std::vector<TensixWorker> workers = npf_bench_workers(api, chip);
    if (tiles == 0u || tiles > workers.size()) {
        throw std::runtime_error("npf sums: " + std::to_string(tiles) + " tiles of " + std::to_string(workers.size()));
    }
    std::mt19937 random(7575u);
    const uint32_t pass_rows = tiles * rows, shared_rows = TT_NPF_UNIT_ROWS;
    const std::vector<TtNpfRoutes> routes = npf_random_routes(pass_rows, random);
    const std::vector<TtNpfExpert> experts = npf_bench_experts();
    npf_write_routes(api, chip, routes);
    std::vector<uint16_t> parts(size_t(pass_rows) * TT_NPF_SUM_PARTS * columns);
    for (uint16_t &value : parts) {
        const uint32_t bits = uint32_t(random()), far = bits >> 16 & 7u;
        const uint32_t exponent = far ? 121u + (bits >> 19 & 7u) : 96u + (bits >> 19) % 60u;
        value = bits >> 28 == 0u ? uint16_t(0u) : uint16_t((bits & 0x807Fu) | exponent << 7);
    }
    // Each record to its channel of its expert's records' column, the channel's other places zeros.
    std::vector<std::vector<uint16_t>> stored(
        TT_BH_DRAM_CHANNELS,
        std::vector<uint16_t>((size_t(pass_rows) * TT_NPF_SUM_PARTS + half - 1u) / half * columns));
    for (uint32_t row = 0; row < pass_rows; ++row) {
        for (uint32_t k = 0; k < TT_NPF_SUM_PARTS; ++k) {
            const uint32_t expert =
                k < TT_DSV41_TOP_K ? routes[row].expert[k] : TT_DSV41_EXPERTS + npf_shared_copy(row, shared_rows);
            const uint32_t record = npf_record_index(row, k);
            std::copy_n(parts.begin() + size_t(record) * columns, columns,
                        stored[npf_record_column(experts[expert].channel) * half + record % half].begin() +
                            size_t(record / half) * columns);
        }
    }
    for (uint32_t channel = 0; channel < TT_BH_DRAM_CHANNELS; ++channel) {
        write_tile_bytes(api, chip, dram_endpoint(channel, 1u).coord, npf_bench.records.addr, stored[channel].data(),
                         stored[channel].size() * 2u);
    }
    std::vector<uint32_t> coords, nonces;
    std::vector<TensixWorker> held;
    for (uint32_t t = 0; t < tiles; ++t) {
        held.push_back(workers[size_t(t) * workers.size() / tiles]);
        coords.push_back(held.back().coord);
        hold_ep32_worker(api, chip, coords.back());
    }
    for (uint32_t t = 0; t < tiles; ++t) {
        const TtNpfSumsJob job = npf_sums_load(api, chip, held[t], npf_bench_experts(), t * rows, rows, shared_rows);
        nonces.push_back(job.nonce);
        load_ep32_job(api, chip, coords[t], job);
    }
    const double mhz = tile_clock_mhz(api, chip, coords.front());
    (void)npf_run_tiles(api, chip, coords, nonces, mhz, std::chrono::seconds(30), [] {});
    uint32_t slowest = 0;
    uint64_t waited = 0, math = 0, writes = 0, all = 0;
    for (uint32_t coord : coords) {
        const std::array<uint32_t, 4> cycles = npf_sums_cycles(api, chip, coord);
        slowest = std::max(slowest, cycles[0]);
        all += cycles[0];
        waited += cycles[1];
        math += cycles[2];
        writes += cycles[3];
    }
    uint32_t bad = 0;
    for (uint32_t t = 0; t < tiles; ++t) {
        for (uint32_t r : {0u, rows / 2u, rows - 1u}) {
            const std::vector<uint16_t> got = npf_read_sum(api, chip, t * rows + r);
            const std::vector<uint16_t> want =
                npf_sum_row(parts.data() + size_t(t * rows + r) * TT_NPF_SUM_PARTS * columns);
            for (uint32_t i = 0; i < columns; ++i) {
                bad += got[i] != want[i];
            }
        }
    }
    if (bad != 0u) {
        throw std::runtime_error("npf sums on " + std::to_string(tiles) + " tiles: " + std::to_string(bad) +
                                 " of the sampled rows' columns differ from the proxy");
    }
    const double row_cycles = double(slowest) / rows, math_row = double(math) / (double(tiles) * rows);
    const double bytes = double(tiles) * rows * (TT_NPF_SUM_PARTS + 1u) * TT_NPF_ROW_OUT_BYTES;
    const double gbs = bytes * mhz / (1e3 * slowest);
    std::printf("npf sums, %u rows a tile on %u tiles: %u cycles (%.1f us at %.0f MHz), %.0f cycles a row a tile, "
                "%.0f rows/s; its adds and packs %.0f cycles a row, the compute floor %.0f: %.0f%%; %.1f GB/s to "
                "and from DRAM, %.0f%% of the chip's %.0f; tiles waited for records %.0f%%, for writes %.0f%%, and "
                "added and packed %.0f%%; sampled rows bit-exact\n",
                rows, tiles, slowest, double(slowest) / mhz, mhz, row_cycles,
                double(tiles) * rows * mhz * 1e6 / slowest, math_row, npf_sum_floor_cycles,
                100.0 * npf_sum_floor_cycles / math_row, gbs, 100.0 * gbs / npf_chip_dram_gbs, npf_chip_dram_gbs,
                100.0 * double(waited) / double(all), 100.0 * double(writes) / double(all),
                100.0 * double(math) / double(all));
}

// A router tile's operands in L1: its gate's tiles, its biases' planes (text rows', image rows'), the stores, its
// cycles and its work area.
struct NpfRouterPlace {
    uint32_t weights, bias, bias_vl, stores, go, cycles, work;
};
static NpfRouterPlace npf_router_place() {
    NpfRouterPlace at{};
    at.weights = TT_EP32_INPUT_ADDR;
    at.bias = at.weights + TT_DSV41_BLOCK_CHIPS * TT_DSV41_ROUTER_WEIGHTS_BYTES;
    at.bias_vl = at.bias + npf_router_plane_bytes;
    at.stores = at.bias_vl + npf_router_plane_bytes;
    at.go = at.stores + TT_NPF_STORE_PLACES * uint32_t(sizeof(TtNpfStores));
    at.cycles = at.go + uint32_t(sizeof(TtNpfGo));
    at.work = at.cycles + 64u;
    if (at.work + npf_router_work_bytes > TT_EP32_OUTPUT_END) {
        throw std::runtime_error("npf: a router tile's operands pass the end of L1");
    }
    return at;
}
// A router tile's cycles once its job is done (TtNpfRouterJob's cycles_addr).
using NpfRouterCycles = std::array<uint32_t, 6>;

// Loads the held tile `worker` as the router tile of group `group` of `router`'s experts and returns its job, the
// pass's `rows` rows from `first`: once, or with `passes` each of that many passes at a plan tile's go, its batches
// counted at progress_addr of the tile progress_coord.
static TtNpfRouterJob npf_router_load(TtSimApi &api, size_t chip, const TensixWorker &worker,
                                      const Dsv41RouterSet &router, uint32_t group, uint32_t first, uint32_t rows,
                                      uint32_t passes = 0u, uint32_t progress_coord = 0u, uint32_t progress_addr = 0u) {
    constexpr uint32_t faces = TT_DSV41_ROUTER_FACES;
    const NpfRouterPlace at = npf_router_place();
    const std::array<TtNpfStores, TT_NPF_STORE_PLACES> stores = npf_bench_store_table(worker, TT_NPF_UNIT_ROWS);
    const TtNpfGo go{};
    for (uint32_t s = 0; s < TT_DSV41_BLOCK_CHIPS; ++s) {
        const std::vector<uint16_t> &tiles = router.tiles[group * TT_DSV41_BLOCK_CHIPS + s];
        npf_l1_write(api, chip, worker.coord, at.weights + s * TT_DSV41_ROUTER_WEIGHTS_BYTES, tiles.data(),
                     tiles.size() * 2u);
    }
    if (router.bias_vl.size() != router.bias.size()) {
        throw std::runtime_error("npf router: the layer's bias of image rows is not loaded");
    }
    // Each expert's bias on every row of its face's column.
    static_assert(TT_DSV41_ROUTER_PIECE_VALUES == faces * 8u * 16u);
    const auto write_plane = [&](const std::vector<float> &of_experts, uint32_t addr) {
        std::vector<float> bias(TT_DSV41_ROUTER_PIECE_VALUES);
        for (uint32_t i = 0; i < bias.size(); ++i) {
            bias[i] = of_experts[group * TT_DSV41_ROUTER_EXPERTS + i / (8u * 16u) * 16u + i % 16u];
        }
        npf_l1_write(api, chip, worker.coord, addr, bias.data(), bias.size() * 4u);
    };
    write_plane(router.bias, at.bias);
    write_plane(router.bias_vl, at.bias_vl);
    npf_l1_write(api, chip, worker.coord, at.stores, stores.data(), sizeof(stores));
    npf_l1_write(api, chip, worker.coord, at.go, &go, sizeof(go));
    return {ep32_nonce(),
            0,
            TT_EP32_KIND_NPF_ROUTER,
            group,
            first,
            rows,
            at.stores,
            at.weights,
            at.bias,
            at.work,
            at.cycles,
            passes,
            passes ? at.go : 0u,
            progress_coord,
            progress_addr,
            at.bias_vl};
}

// A row's scores and biased scores of every expert as the router tiles' reducers compute them (the tree's proxies):
// its x (BF16 values of the K) against `router`, times its scale, under the bias of text rows or of image rows.
static void npf_row_scores(const Dsv41RouterSet &router, const uint16_t *values, float scale, bool image, float *score,
                           float *biased) {
    const std::vector<float> &bias = image ? router.bias_vl : router.bias;
    constexpr uint32_t groups = TT_DSV41_BLOCK_CHIPS, slices = TT_DSV41_BLOCK_CHIPS, experts = TT_DSV41_ROUTER_EXPERTS;
    for (uint32_t g = 0; g < groups; ++g) {
        std::array<uint32_t, experts> partials[slices];
        for (uint32_t s = 0; s < slices; ++s) {
            partials[s] = dsv41_router_row_expected(router.tiles[g * slices + s].data(), values + s * TT_DSV41_SLICE);
        }
        for (uint32_t e = 0; e < experts; ++e) {
            float of_slices[slices];
            for (uint32_t s = 0; s < slices; ++s) {
                of_slices[s] = std::bit_cast<float>(partials[s][e]);
            }
            const std::array<float, 2> both = dsv41_router_score_expected(of_slices, scale, bias[g * experts + e]);
            score[g * experts + e] = both[0];
            biased[g * experts + e] = both[1];
        }
    }
}

// Row `row` of `store`'s routes as the router tiles and the merge tile make them (the tree's proxies).
static TtNpfRoutes npf_route_expected(const Dsv41RouterSet &router, const NpfStore &store, uint32_t row) {
    float score[TT_DSV41_EXPERTS], biased[TT_DSV41_EXPERTS];
    npf_row_scores(router, store.token(row).data(), store.scales[row], NpfStore::image(row), score, biased);
    const TtDsv41Route route = dsv41_route_expected(score, biased);
    TtNpfRoutes routes{};
    for (uint32_t k = 0; k < TT_DSV41_TOP_K; ++k) {
        routes.expert[k] = route.expert[k];
        routes.weight[k] = route.weight[k];
    }
    return routes;
}

// The routes of pass `pass`'s `rows` rows as the chip's DRAM holds them (TtNpfStores).
static std::vector<TtNpfRoutes> npf_read_routes(TtSimApi &api, size_t chip, uint32_t rows, uint32_t pass = 0u) {
    constexpr uint32_t chunk = TT_NPF_ROUTES_CHUNK;
    std::vector<TtNpfRoutes> routed(size_t(rows + chunk - 1u) / chunk * chunk);
    for (uint32_t c = 0; c < routed.size() / chunk; ++c) {
        read_tile_bytes(api, chip, dram_endpoint(c % TT_BH_DRAM_CHANNELS, 1u).coord,
                        npf_bench.routes.of(pass) + c / TT_BH_DRAM_CHANNELS * TT_NOC_MAX_BULK_BYTES,
                        routed.data() + size_t(c) * chunk, TT_NOC_MAX_BULK_BYTES);
    }
    routed.resize(rows);
    return routed;
}

// A merge tile's operands in L1: the stores, its go and its answer, the router tiles' counts, its cycles and its
// work area.
struct NpfMergePlace {
    uint32_t stores, go, progress, cycles, work;
};
static NpfMergePlace npf_merge_place() {
    NpfMergePlace at{};
    at.stores = TT_EP32_INPUT_ADDR;
    at.go = at.stores + TT_NPF_STORE_PLACES * uint32_t(sizeof(TtNpfStores));
    at.progress = at.go + 2u * uint32_t(sizeof(TtNpfGo));
    at.cycles = at.progress + TT_DSV41_BLOCK_CHIPS * uint32_t(sizeof(TtNpfGo));
    at.work = at.cycles + 64u;
    if (at.work + npf_merge_work_bytes > TT_EP32_OUTPUT_END) {
        throw std::runtime_error("npf: a merge tile's operands pass the end of L1");
    }
    return at;
}
// A merge tile's cycles once its job is done (TtNpfMergeJob's cycles_addr).
using NpfMergeCycles = std::array<uint32_t, 4>;

// Loads the held tile `worker` as the merge tile and returns its job, the pass's first `rows` rows: once, or with
// `passes` each of that many passes at a plan tile's go, answered at done_addr of the tile done_coord.
static TtNpfMergeJob npf_merge_load(TtSimApi &api, size_t chip, const TensixWorker &worker, uint32_t rows,
                                    uint32_t passes = 0u, uint32_t done_coord = 0u, uint32_t done_addr = 0u,
                                    uint32_t first = 0u) {
    const NpfMergePlace at = npf_merge_place();
    const std::array<TtNpfStores, TT_NPF_STORE_PLACES> stores = npf_bench_store_table(worker, TT_NPF_UNIT_ROWS);
    const std::vector<TtNpfGo> lines(2u + TT_DSV41_BLOCK_CHIPS);
    npf_l1_write(api, chip, worker.coord, at.stores, stores.data(), sizeof(stores));
    npf_l1_write(api, chip, worker.coord, at.go, lines.data(), lines.size() * sizeof(TtNpfGo));
    return {ep32_nonce(),
            0,
            TT_EP32_KIND_NPF_MERGE,
            first,
            rows,
            at.stores,
            at.work,
            at.cycles,
            passes,
            passes ? at.go : 0u,
            done_coord,
            done_addr,
            passes ? at.progress : 0u};
}

// The router tiles of `chip` (TtNpfRouterJob): a tile a group of 48 experts, all eight, over `rows` rows of a store
// in the chip's DRAM, the tree's synthetic router; then a merge tile (TtNpfMergeJob), which makes the rows' routes.
// Every row's candidates of every group and every row's routes against the tree's proxies, and a tile's cycles a
// row.
void npf_router_bench(TtSimApi &api, size_t chip, uint32_t rows) {
    constexpr uint32_t groups = TT_DSV41_BLOCK_CHIPS, experts = TT_DSV41_ROUTER_EXPERTS, batch = TT_NPF_ROUTER_BATCH;
    constexpr uint32_t slots = TT_DSV41_ROUTER_CANDIDATE_SLOTS;
    const std::vector<TensixWorker> workers = npf_bench_workers(api, chip);
    const NpfRouterPlace at = npf_router_place();
    std::mt19937 random(7777u);
    const NpfStore store(rows, random);
    store.write(api, chip);
    const Dsv41RouterSet router = dsv41_synthetic_router();
    std::vector<uint32_t> coords, nonces;
    for (uint32_t g = 0; g < groups; ++g) {
        coords.push_back(workers[size_t(g) * workers.size() / groups].coord);
        hold_ep32_worker(api, chip, coords.back());
    }
    for (uint32_t g = 0; g < groups; ++g) {
        const TtNpfRouterJob job =
            npf_router_load(api, chip, workers[size_t(g) * workers.size() / groups], router, g, 0u, rows);
        nonces.push_back(job.nonce);
        load_ep32_job(api, chip, coords[g], job);
    }
    const double mhz = tile_clock_mhz(api, chip, coords.front());
    (void)npf_run_tiles(api, chip, coords, nonces, mhz, std::chrono::seconds(30), [] {});
    uint32_t slowest = 0;
    uint64_t spent[4] = {};
    for (uint32_t coord : coords) {
        NpfRouterCycles cycles;
        read_tile_bytes(api, chip, coord, at.cycles, cycles.data(), sizeof(cycles));
        slowest = std::max(slowest, cycles[0]);
        for (uint32_t i = 0; i < 4u; ++i) {
            spent[i] += cycles[1u + i];
        }
    }
    // Batch b's candidates: every group's, a row's slots after another's.
    std::vector<TtDsv41Candidate> got(size_t(rows + batch - 1u) / batch * groups * batch * slots);
    for (uint32_t b = 0; b < (rows + batch - 1u) / batch; ++b) {
        read_tile_bytes(api, chip, dram_endpoint(b % TT_BH_DRAM_CHANNELS, 1u).coord,
                        npf_bench.candidates.addr + b / TT_BH_DRAM_CHANNELS * TT_NOC_MAX_BULK_BYTES,
                        got.data() + size_t(b) * groups * batch * slots, TT_NOC_MAX_BULK_BYTES);
    }
    // The merge, on one more tile, and the routes it wrote.
    const TensixWorker &merger = workers.back();
    hold_ep32_worker(api, chip, merger.coord);
    (void)run_ep32_job(api, chip, merger.coord, mhz, npf_merge_load(api, chip, merger, rows), "npf merge");
    NpfMergeCycles merge_cycles;
    read_tile_bytes(api, chip, merger.coord, npf_merge_place().cycles, merge_cycles.data(), sizeof(merge_cycles));
    const std::vector<TtNpfRoutes> routed = npf_read_routes(api, chip, rows);
    std::atomic<uint32_t> bad{0}, bad_routes{0};
    host_parallel(rows, [&](size_t row) {
        float score[TT_DSV41_EXPERTS], biased[TT_DSV41_EXPERTS];
        npf_row_scores(router, store.token(uint32_t(row)).data(), store.scales[row], NpfStore::image(uint32_t(row)),
                       score, biased);
        const TtDsv41Route route = dsv41_route_expected(score, biased);
        for (uint32_t k = 0; k < TT_DSV41_TOP_K; ++k) {
            bad_routes += routed[row].expert[k] != route.expert[k] ||
                          std::bit_cast<uint32_t>(routed[row].weight[k]) != std::bit_cast<uint32_t>(route.weight[k]);
        }
        for (uint32_t g = 0; g < groups; ++g) {
            const auto want = dsv41_row_candidates_expected(score + g * experts, biased + g * experts);
            const TtDsv41Candidate *have = got.data() + ((row / batch * groups + g) * batch + row % batch) * slots;
            for (uint32_t k = 0; k < TT_DSV41_TOP_K; ++k) {
                bad += have[k].key != want[k].key ||
                       std::bit_cast<uint32_t>(have[k].score) != std::bit_cast<uint32_t>(want[k].score);
            }
        }
    });
    if (bad != 0u || bad_routes != 0u) {
        throw std::runtime_error("npf router: " + std::to_string(bad.load()) + " of " +
                                 std::to_string(rows * groups * TT_DSV41_TOP_K) + " candidates and " +
                                 std::to_string(bad_routes.load()) + " of " + std::to_string(rows * TT_DSV41_TOP_K) +
                                 " routes differ from the proxy");
    }
    const double all = double(groups) * rows;
    std::printf("npf router, %u rows on %u tiles, a tile 48 experts over the whole K: %u cycles (%.1f us at %.0f "
                "MHz), %.0f cycles a row a tile, %.0f rows/s; a row's reads %.0f cycles, its scales %.0f, its "
                "logits %.0f and its reducer %.0f; the merge tile %.0f cycles a row (%.0f rows/s), %.0f of them "
                "its merges; every candidate and every route bit-exact\n",
                rows, groups, slowest, double(slowest) / mhz, mhz, double(slowest) / rows, rows * mhz * 1e6 / slowest,
                double(spent[0]) / all, double(spent[1]) / all, double(spent[2]) / all, double(spent[3]) / all,
                double(merge_cycles[0]) / rows, rows * mhz * 1e6 / merge_cycles[0], double(merge_cycles[2]) / rows);
}

// The bench's units tiles as the plan takes them (TtNpfLayout): the first `tiles` of the chip's workers, a column
// the workers of one x, reading experts from the DRAM column west of them; the sums tiles the workers after them,
// then the plan tile's place, and with `routed` the router tiles and the merge tile.
// A layout's places of a pass's inputs, of what its first site makes, of what a stage makes for the next and of
// what a pass keeps to its leaving, the map's; and its stages a lane each.
static void npf_layout_places(TtNpfLayout &layout) {
    layout.in_places = npf_bench.streams_in.places;
    layout.site_places = npf_bench.x.places;
    layout.attention_places = npf_bench.q.places;
    layout.kept_places = npf_bench.routes.places;
    for (TtNpfStage &stage : layout.stage) {
        stage.lanes = 1u;
    }
}
// The longest chain of units the plan can place on either side of the units tiles `workers[0..tiles)`, `most` at
// most: the plan runs a chain on one column's tiles, so the shorter of the sides' longest columns.
static uint32_t npf_bench_chain_units(const std::vector<TensixWorker> &workers, uint32_t tiles, uint32_t most) {
    uint32_t longest[2] = {}, run = 0;
    for (uint32_t t = 0; t < tiles; ++t) {
        run = t && workers[t].x == workers[t - 1u].x ? run + 1u : 1u;
        uint32_t &side = longest[workers[t].x < npf_dram_east_x ? 0u : 1u];
        side = std::max(side, run);
    }
    return std::min({longest[0], longest[1], most});
}
static TtNpfLayout npf_bench_layout(const std::vector<TensixWorker> &workers, uint32_t tiles, uint32_t chain_units,
                                    uint32_t sums_tiles, bool routed) {
    const NpfPlace at = npf_place();
    TtNpfLayout layout{};
    if (tiles > TT_NPF_PLAN_TILES || chain_units == 0u || chain_units > TT_NPF_PLAN_CHAIN_UNITS) {
        throw std::runtime_error("npf: " + std::to_string(tiles) + " tiles or chains of " +
                                 std::to_string(chain_units) + " units pass the plan's room");
    }
    layout.tiles = tiles;
    layout.chain_units = chain_units;
    npf_layout_places(layout);
    layout.list_addr = at.list;
    layout.counts_addr = at.counts;
    layout.go_addr = at.go;
    layout.sums_tiles = sums_tiles;
    for (uint32_t i = 0; i < sums_tiles; ++i) {
        layout.sums_coord[i] = workers.at(tiles + i).coord;
    }
    layout.sums_go_addr = npf_sum_place().go;
    for (uint32_t g = 0; routed && g <= TT_DSV41_BLOCK_CHIPS; ++g) {
        (g < TT_DSV41_BLOCK_CHIPS ? layout.router_coord[g] : layout.merge_coord) =
            workers.at(tiles + sums_tiles + 1u + g).coord;
    }
    layout.router_go_addr = npf_router_place().go;
    layout.merge_go_addr = npf_merge_place().go;
    layout.lists_coord = dram_endpoint(0u, 1u).coord;
    layout.lists_addr = npf_bench.lists.addr;
    layout.lists_span = npf_bench.lists.span;
    layout.list_units = npf_bench_list_units;
    const uint32_t west = dram_endpoint(0u, 0u).x < npf_dram_east_x ? 0u : 1u;
    for (uint32_t t = 0; t < tiles; ++t) {
        layout.coord[t] = workers[t].coord;
        if (t == 0u || workers[t].x != workers[t - 1u].x) {
            if (layout.columns == TT_NPF_PLAN_COLUMNS) {
                throw std::runtime_error("npf: the tiles' columns pass the plan's room");
            }
            layout.column_first[layout.columns] = t;
            layout.column_side[layout.columns++] = workers[t].x < npf_dram_east_x ? west : 1u - west;
        }
        if (++layout.column_tiles[layout.columns - 1u] > TT_NPF_PLAN_COLUMN_TILES) {
            throw std::runtime_error("npf: a column's tiles pass the plan's room");
        }
    }
    return layout;
}

// A site tile's operands in L1: the norm's weights, the stores, its go and its answer, its cycles, its work area
// and Engram's gate weights.
struct NpfSitePlace {
    uint32_t norm, stores, go, cycles, work, engram;
};
static NpfSitePlace npf_site_place() {
    NpfSitePlace at{};
    at.norm = TT_EP32_INPUT_ADDR;
    at.stores = at.norm + TT_DSV41_DIM * 4u;
    at.go = at.stores + TT_NPF_STORE_PLACES * uint32_t(sizeof(TtNpfStores));
    at.cycles = at.go + 2u * uint32_t(sizeof(TtNpfGo));
    at.work = at.cycles + 64u;
    at.engram = at.work + npf_site_work_bytes;
    if (at.engram + TT_NPF_ENGRAM_W_BYTES > TT_EP32_OUTPUT_END) {
        throw std::runtime_error("npf: a site tile's operands pass the end of L1");
    }
    return at;
}
using NpfSiteCycles = std::array<uint32_t, 7>;

// Loads the held tile `worker` as a site tile with the norm's weights and its stores and returns its job, the
// pass's `rows` rows from `first`: once, or with `passes` each of that many passes at a plan tile's go, answered at
// done_addr of the tile done_coord.
static TtNpfSiteJob npf_site_load(TtSimApi &api, size_t chip, const TensixWorker &worker,
                                  const std::vector<float> &norm,
                                  const std::array<TtNpfStores, TT_NPF_STORE_PLACES> &stores, uint32_t first,
                                  uint32_t rows, uint32_t passes = 0u, uint32_t done_coord = 0u,
                                  uint32_t done_addr = 0u, const std::vector<float> &engram = {}) {
    const NpfSitePlace at = npf_site_place();
    const TtNpfGo lines[2] = {};
    if (!engram.empty() && engram.size() * 4u != TT_NPF_ENGRAM_W_BYTES) {
        throw std::runtime_error("npf: Engram's gate weights are a value a stream's column");
    }
    npf_l1_write(api, chip, worker.coord, at.norm, norm.data(), norm.size() * 4u);
    npf_l1_write(api, chip, worker.coord, at.stores, stores.data(), sizeof(stores));
    npf_l1_write(api, chip, worker.coord, at.go, lines, sizeof(lines));
    npf_l1_write(api, chip, worker.coord, at.engram, engram.data(), engram.size() * 4u);
    return {ep32_nonce(),
            0,
            TT_EP32_KIND_NPF_SITE,
            first,
            rows,
            at.stores,
            at.norm,
            at.work,
            at.cycles,
            passes,
            passes ? at.go : 0u,
            done_coord,
            done_addr,
            engram.empty() ? 0u : at.engram};
}

// A row's sum of squares from its chunks' totals as a site tile adds them: a place's chunks in order, then the
// places.
static float npf_site_squares(const float *chunks) {
    float sum = 0.0f;
    for (uint32_t q = 0; q < TT_DSV41_BLOCK_CHIPS; ++q) {
        float place = chunks[q * TT_DSV41_SITE_CHUNKS];
        for (uint32_t c = 1; c < TT_DSV41_SITE_CHUNKS; ++c) {
            place = rv32f_add_value(place, chunks[q * TT_DSV41_SITE_CHUNKS + c]);
        }
        sum = q ? rv32f_add_value(sum, place) : place;
    }
    return sum;
}

// `count` records of `bytes` each, record i in channel i % 8 at `addr` + i / 8 * `bytes` of the chip's DRAM: written
// from `records`, or read back.
static void npf_write_records(TtSimApi &api, size_t chip, uint32_t addr, const std::vector<uint8_t> &records,
                              size_t bytes) {
    for (uint32_t channel = 0; channel < bh_dram_channels; ++channel) {
        std::vector<uint8_t> of_channel;
        for (size_t i = channel; i * bytes < records.size(); i += bh_dram_channels) {
            of_channel.insert(of_channel.end(), records.begin() + i * bytes, records.begin() + (i + 1u) * bytes);
        }
        if (!of_channel.empty()) {
            write_tile_bytes(api, chip, dram_endpoint(channel, 1u).coord, addr, of_channel.data(), of_channel.size());
        }
    }
}
// `units` units' wo_a outputs at `addr` of the channels (npf_oa_section_at), or those the channels hold.
static void npf_write_oa(TtSimApi &api, size_t chip, uint32_t addr, const std::vector<uint8_t> &oa) {
    constexpr uint32_t section = TT_NPF_OB_X_SECTION_BYTES;
    for (uint32_t i = 0; i < oa.size() / section; ++i) {
        const uint32_t unit = i / TT_NPF_OA_SECTIONS, k = i % TT_NPF_OA_SECTIONS;
        write_tile_bytes(api, chip, dram_endpoint(npf_oa_section_channel(unit, k), 1u).coord,
                         addr + npf_oa_section_at(unit, k), oa.data() + size_t(i) * section, section);
    }
}
static std::vector<uint8_t> npf_read_oa(TtSimApi &api, size_t chip, uint32_t addr, uint32_t units) {
    constexpr uint32_t section = TT_NPF_OB_X_SECTION_BYTES;
    std::vector<uint8_t> oa(size_t(units) * TT_NPF_OA_BYTES);
    for (uint32_t i = 0; i < units * TT_NPF_OA_SECTIONS; ++i) {
        const uint32_t unit = i / TT_NPF_OA_SECTIONS, k = i % TT_NPF_OA_SECTIONS;
        read_tile_bytes(api, chip, dram_endpoint(npf_oa_section_channel(unit, k), 1u).coord,
                        addr + npf_oa_section_at(unit, k), oa.data() + size_t(i) * section, section);
    }
    return oa;
}
static std::vector<uint8_t> npf_read_records(TtSimApi &api, size_t chip, uint32_t addr, size_t count, size_t bytes) {
    std::vector<uint8_t> records(count * bytes);
    for (uint32_t channel = 0; channel < bh_dram_channels && channel < count; ++channel) {
        const size_t of_channel = (count - channel + bh_dram_channels - 1u) / bh_dram_channels;
        std::vector<uint8_t> got(of_channel * bytes);
        read_tile_bytes(api, chip, dram_endpoint(channel, 1u).coord, addr, got.data(), got.size());
        for (size_t i = 0; i < of_channel; ++i) {
            std::copy(got.begin() + i * bytes, got.begin() + (i + 1u) * bytes,
                      records.begin() + (channel + i * bh_dram_channels) * bytes);
        }
    }
    return records;
}
// `count` of those records from record `first`, which need not be a channel's first.
static std::vector<uint8_t> npf_read_records_from(TtSimApi &api, size_t chip, uint32_t addr, uint32_t first,
                                                  size_t count, size_t bytes) {
    const size_t ahead = first % bh_dram_channels;
    std::vector<uint8_t> records =
        npf_read_records(api, chip, addr + uint32_t(first / bh_dram_channels * bytes), ahead + count, bytes);
    records.erase(records.begin(), records.begin() + ptrdiff_t(ahead * bytes));
    return records;
}

// A site tile (TtNpfSiteJob) over `rows` rows of random streams, sums and mixes in the chip's DRAM: every row's new
// streams and their sum of squares, its x and scale, and its batch as the router tiles read it, against the tree's
// proxies of the site, the scale and the pack; and its cycles a row. With `engram` the site is Engram's add: a
// row's value and random keys where its sum is, random gate weights, and the mix the proxies of the tree's sums
// and gates make of the row's.
void npf_site_bench(TtSimApi &api, size_t chip, uint32_t rows, bool engram, uint32_t tile_rows) {
    constexpr uint32_t dim = TT_DSV41_DIM, streams = TT_DSV41_MHC_STREAMS, cols = TT_DSV41_MHC_COLS;
    constexpr uint32_t chunks = dim / cols, batch = TT_NPF_ROUTER_BATCH;
    const std::vector<TensixWorker> workers = npf_bench_workers(api, chip);
    if (tile_rows == 0u || rows % tile_rows || tile_rows % TT_NPF_SITE_GRAIN || rows / tile_rows > workers.size()) {
        throw std::runtime_error("npf site: " + std::to_string(rows) + " rows are not " + std::to_string(tile_rows) +
                                 " a tile of the chip's workers, whole grains of " + std::to_string(TT_NPF_SITE_GRAIN));
    }
    const NpfSitePlace at = npf_site_place();
    std::mt19937 random(7979u);
    // A BF16 value of a few binades as an FP32.
    const auto value = [&] {
        const uint32_t bf16 =
            uint32_t(random() & 0x8000u) | uint32_t(124u + random() % 6u) << 7 | uint32_t(random() & 0x7Fu);
        return std::bit_cast<float>(bf16 << 16);
    };
    const auto unit = [&] { return float(random() % 4096u) / 4096.0f; };
    std::vector<float> norm(dim), h(size_t(rows) * streams * dim), y(size_t(rows) * dim);
    std::generate(norm.begin(), norm.end(), [&] { return 0.5f + unit(); });
    std::generate(h.begin(), h.end(), value);
    std::generate(y.begin(), y.end(), value);
    std::vector<uint8_t> mixes(size_t(rows + TT_NPF_MIXES_CHUNK - 1u) / TT_NPF_MIXES_CHUNK * TT_NOC_MAX_BULK_BYTES);
    const uint32_t y_bytes = engram ? TT_NPF_ENGRAM_KV_BYTES : TT_NPF_ROW_OUT_BYTES;
    std::vector<uint8_t> in(size_t(rows) * TT_NPF_STREAMS_BYTES), sums(size_t(rows) * y_bytes);
    // Engram's gate weights, and after each row's value its keys, both laid as the streams' values are.
    std::vector<float> gate_w(engram ? streams * dim : 0u);
    std::generate(gate_w.begin(), gate_w.end(), [&] { return 0.5f + unit(); });
    for (uint32_t row = 0; row < rows; ++row) {
        TtDsv41MhcMix mix;
        for (uint32_t j = 0; j < streams; ++j) {
            mix.pre[j] = std::bit_cast<uint32_t>(0.1f + unit());
            mix.post[j] = std::bit_cast<uint32_t>(2.0f * unit());
            for (uint32_t i = 0; i < streams; ++i) {
                mix.comb[i][j] = std::bit_cast<uint32_t>(0.5f * unit());
            }
        }
        std::memcpy(mixes.data() + size_t(row) * TT_NPF_MIX_BYTES, &mix, sizeof(mix));
        uint16_t *record = (uint16_t *)(in.data() + size_t(row) * TT_NPF_STREAMS_BYTES);
        for (uint32_t i = 0; i < streams * dim; ++i) {
            record[i % dim / cols * streams * cols + i / dim * cols + i % cols] =
                fp32_to_bf16(h[size_t(row) * streams * dim + i]);
        }
        npf_streams_mark((uint8_t *)record, NpfStore::image(row) ? TT_NPF_ROW_IMAGE : 0u);
        uint16_t *after = (uint16_t *)(sums.data() + size_t(row) * y_bytes);
        for (uint32_t i = 0; i < dim; ++i) {
            after[i] = fp32_to_bf16(y[size_t(row) * dim + i]);
        }
        for (uint32_t i = dim; i < y_bytes / 2u; ++i) {
            after[i] = fp32_to_bf16(value());
        }
    }
    npf_write_records(api, chip, npf_bench.streams.addr, in, TT_NPF_STREAMS_BYTES);
    npf_write_records(api, chip, npf_bench.sums.addr, sums, y_bytes);
    npf_write_records(api, chip, npf_bench.mixes.addr, mixes, TT_NOC_MAX_BULK_BYTES);
    // The batches cleared: tiles that share one each write their own rows' part of it.
    npf_write_records(api, chip, npf_bench.sections.addr,
                      std::vector<uint8_t>(size_t(rows + batch - 1u) / batch * TT_NPF_BATCH_X_BYTES),
                      TT_NPF_BATCH_X_BYTES);
    std::vector<uint32_t> coords, nonces;
    for (uint32_t first = 0; first < rows; first += tile_rows) {
        const TensixWorker &worker = workers[first / tile_rows];
        hold_ep32_worker(api, chip, worker.coord);
        const TtNpfSiteJob job = npf_site_load(api, chip, worker, norm, npf_bench_store_table(worker, TT_NPF_UNIT_ROWS),
                                               first, tile_rows, 0u, 0u, 0u, gate_w);
        load_ep32_job(api, chip, worker.coord, job);
        coords.push_back(worker.coord);
        nonces.push_back(job.nonce);
    }
    const double mhz = tile_clock_mhz(api, chip, coords.front());
    (void)npf_run_tiles(api, chip, coords, nonces, mhz, std::chrono::seconds(5), [] {});
    // The slowest tile's cycles.
    NpfSiteCycles cycles{};
    for (uint32_t coord : coords) {
        NpfSiteCycles one;
        read_tile_bytes(api, chip, coord, at.cycles, one.data(), sizeof(one));
        cycles = one[0] > cycles[0] ? one : cycles;
    }
    // The proxies: the site a row, its scale from its chunks' squares, its x packed.
    std::vector<uint8_t> want_out(in.size()), want_x(size_t(rows) * TT_NPF_ROW_X_BYTES);
    std::vector<float> want_scales(rows);
    host_parallel(rows, [&](size_t row) {
        TtDsv41MhcMix mix;
        std::memcpy(&mix, mixes.data() + row * TT_NPF_MIX_BYTES, sizeof(mix));
        if (engram) {
            // A place's sums of its chunks of the row's streams and keys as the tile read them, then the gates.
            constexpr uint32_t place_values = TT_DSV41_SITE_CHUNKS * TT_DSV41_MHC_K;
            const uint16_t *of_h = (const uint16_t *)(in.data() + row * TT_NPF_STREAMS_BYTES);
            const uint16_t *of_keys = (const uint16_t *)(sums.data() + row * y_bytes) + dim;
            std::array<Dsv41EngramSums, TT_DSV41_BLOCK_CHIPS> places;
            for (uint32_t p = 0; p < TT_DSV41_BLOCK_CHIPS; ++p) {
                places[p] = dsv41_engram_sums_expected(of_h + p * place_values, of_keys + p * place_values,
                                                       gate_w.data() + p * place_values);
            }
            Dsv41EngramGates gates{};
            if (!NpfStore::image(uint32_t(row))) {
                gates.gates = dsv41_engram_gates_expected([&](uint32_t p) { return places[p].data(); });
            }
            mix = dsv41_engram_mix(mix, gates);
        }
        std::vector<float> row_h(h.begin() + row * streams * dim, h.begin() + (row + 1u) * streams * dim), xw(dim);
        float xsq[chunks], hsq[chunks];
        dsv41_site_expected(norm.data(), mix, row_h.data(), y.data() + row * dim, xw.data(), xsq, hsq);
        uint16_t *record = (uint16_t *)(want_out.data() + row * TT_NPF_STREAMS_BYTES);
        for (uint32_t i = 0; i < streams * dim; ++i) {
            record[i % dim / cols * streams * cols + i / dim * cols + i % cols] = fp32_to_bf16(row_h[i]);
        }
        const float squares = npf_site_squares(hsq);
        std::memcpy(record + streams * dim, &squares, 4u);
        npf_streams_mark((uint8_t *)record, NpfStore::image(uint32_t(row)) ? TT_NPF_ROW_IMAGE : 0u);
        dsv41_pack_row(xw.data(), want_x.data() + row * TT_NPF_ROW_X_BYTES);
        want_scales[row] = dsv41_inverse_rms_expected(npf_site_squares(xsq), dim);
    });
    const std::vector<uint8_t> out =
        npf_read_records(api, chip, npf_bench.streams_out.addr, rows, TT_NPF_STREAMS_BYTES);
    const std::vector<uint8_t> x = npf_read_records(api, chip, npf_bench.x.addr, rows, TT_NPF_ROW_BYTES);
    const std::vector<uint8_t> batches =
        npf_read_records(api, chip, npf_bench.sections.addr, (rows + batch - 1u) / batch, TT_NPF_BATCH_X_BYTES);
    const NpfStore want(want_x, want_scales);
    uint32_t bad_streams = 0, bad_x = 0, bad_scales = 0, bad_batches = 0;
    for (uint32_t row = 0; row < rows; ++row) {
        const uint8_t *record = x.data() + size_t(row) * TT_NPF_ROW_BYTES;
        bad_streams += std::memcmp(out.data() + size_t(row) * TT_NPF_STREAMS_BYTES,
                                   want_out.data() + size_t(row) * TT_NPF_STREAMS_BYTES, TT_NPF_STREAMS_BYTES) != 0;
        bad_x += std::memcmp(record, want_x.data() + size_t(row) * TT_NPF_ROW_X_BYTES, TT_NPF_ROW_X_BYTES) != 0;
        bad_scales += std::memcmp(record + TT_NPF_ROW_X_BYTES, &want_scales[row], 4u) != 0;
    }
    for (uint32_t b = 0; b < rows / batch; ++b) {
        const std::vector<uint8_t> one = want.batch_x(b);
        bad_batches += std::memcmp(batches.data() + size_t(b) * TT_NPF_BATCH_X_BYTES, one.data(), one.size()) != 0;
    }
    if (bad_streams || bad_x || bad_scales || bad_batches) {
        throw std::runtime_error("npf site: of " + std::to_string(rows) + " rows " + std::to_string(bad_streams) +
                                 " rows' streams, " + std::to_string(bad_x) + " rows' x, " +
                                 std::to_string(bad_scales) + " scales and " + std::to_string(bad_batches) +
                                 " batches differ from the proxy");
    }
    std::printf("npf site%s, %u rows on %zu tiles, %u rows each, the slowest tile: %u cycles (%.1f us at %.0f MHz), "
                "%.0f cycles a row, %.0f rows/s; a "
                "row's site passes %.0f cycles (%.0f a chunk of %u columns), its pack and scale %.0f, its waits for "
                "rows %.0f and for writes %.0f, Engram's sums and gates %.0f; every row's streams, x, scale and batch "
                "bit-exact\n",
                engram ? ", Engram's add" : "", rows, coords.size(), tile_rows, cycles[0], double(cycles[0]) / mhz, mhz,
                double(cycles[0]) / tile_rows, tile_rows * mhz * 1e6 / cycles[0], double(cycles[2]) / tile_rows,
                double(cycles[2]) / tile_rows / chunks, cols, double(cycles[3]) / tile_rows,
                double(cycles[1]) / tile_rows, double(cycles[4]) / tile_rows, double(cycles[6]) / tile_rows);
}

// A bench's window ring as a segment names it (TtNpfSegment), ring i in channel i % 8: a prompt has two, the one
// a pass takes and the one it leaves.
constexpr uint32_t npf_bench_ring_span = 0x14000u;
static_assert(TT_DSV41_WINDOW_BYTES <= npf_bench_ring_span && npf_bench_whole.segments.span >= TT_NPF_SEGMENTS_BYTES &&
              npf_bench_whole.lap_segments.span >= TT_NPF_SEGMENTS_BYTES &&
              npf_bench_whole.tables.span >= TT_NPF_TABLES_BYTES);
static uint32_t npf_bench_ring(uint32_t ring) {
    if (ring / TT_BH_DRAM_CHANNELS * npf_bench_ring_span >= npf_bench.rings.span) {
        throw std::runtime_error("npf: ring " + std::to_string(ring) + " passes the bench's");
    }
    return (npf_bench.rings.addr + ring / TT_BH_DRAM_CHANNELS * npf_bench_ring_span) | ring % TT_BH_DRAM_CHANNELS;
}
// A window ring of the chip's DRAM (`word` a segment's): read, or written.
static std::vector<uint8_t> npf_read_ring(TtSimApi &api, size_t chip, uint32_t word) {
    std::vector<uint8_t> ring(TT_DSV41_WINDOW_BYTES);
    read_tile_bytes(api, chip, dram_endpoint(word % TT_BH_DRAM_CHANNELS, 1u).coord, word & ~63u, ring.data(),
                    ring.size());
    return ring;
}
static void npf_write_ring(TtSimApi &api, size_t chip, uint32_t word, const std::vector<uint8_t> &ring) {
    write_tile_bytes(api, chip, dram_endpoint(word % TT_BH_DRAM_CHANNELS, 1u).coord, word & ~63u, ring.data(),
                     ring.size());
}

// Where a pass's rows come in for the tiles whose stores name no place (TT_NPF_SEGMENTS_ROWS_IN_WORD): their x's
// and their streams' addresses, or none.
struct NpfRowsIn {
    uint32_t x = 0, streams = 0;
};
// A pass's segments into the chip's DRAM at `addr`, with the unit a carried segment's entries land from
// (TT_NPF_RING_CARRIED), the pass's rows that count in its expert stage (TT_NPF_SEGMENTS_COUNTED_WORD) and where
// its rows come in (`rows_in`).
static void npf_write_segments_at(TtSimApi &api, size_t chip, uint32_t addr, const std::vector<TtNpfSegment> &segments,
                                  uint32_t carry_unit, TtNpfCounted counted, NpfRowsIn rows_in = {}) {
    const uint32_t count = uint32_t(segments.size());
    if (count > TT_NPF_PASS_SEGMENTS) {
        throw std::runtime_error("npf: a pass of " + std::to_string(count) + " segments");
    }
    std::vector<uint8_t> bytes(TT_NPF_SEGMENTS_BYTES);
    std::memcpy(bytes.data(), &count, 4u);
    std::memcpy(bytes.data() + 8u, &carry_unit, 4u);
    std::memcpy(bytes.data() + TT_NPF_SEGMENTS_COUNTED_WORD * 4u, &counted, sizeof(counted));
    std::memcpy(bytes.data() + TT_NPF_SEGMENTS_ROWS_IN_WORD * 4u, &rows_in, sizeof(rows_in));
    std::memcpy(bytes.data() + 64u, segments.data(), count * sizeof(TtNpfSegment));
    write_tile_bytes(api, chip, dram_endpoint(0u, 1u).coord, addr, bytes.data(), bytes.size());
}
// Pass `pass`'s segments where the bench's stores say, every row of them counting.
static void npf_write_segments(TtSimApi &api, size_t chip, uint32_t pass, const std::vector<TtNpfSegment> &segments) {
    const uint32_t rows = std::accumulate(segments.begin(), segments.end(), 0u,
                                          [](uint32_t sum, const TtNpfSegment &segment) { return sum + segment.rows; });
    npf_write_segments_at(api, chip, npf_bench.segments.of(pass), segments, 0u, {0u, rows});
}

// The position of the pass's row `row` by its segments.
static uint32_t npf_row_position(const std::vector<TtNpfSegment> &segments, uint32_t row) {
    const auto segment = std::ranges::find_if(segments, [&](const TtNpfSegment &g) { return row - g.first < g.rows; });
    if (segment == segments.end()) {
        throw std::runtime_error("npf: row " + std::to_string(row) + " is in no segment");
    }
    return segment->position + row - segment->first;
}

// The RoPE rows of kind `kind` (dsv41_rope.h) of the positions before `positions` (TT_NPF_ROPE_BYTES a position).
static std::vector<uint8_t> npf_rope_table(uint32_t positions, uint32_t kind) {
    std::vector<uint8_t> rope(size_t(positions) * TT_NPF_ROPE_BYTES);
    host_parallel(positions, [&](size_t position) {
        const std::vector<float> one = dsv41_merge_rope(kind, uint32_t(position));
        std::memcpy(rope.data() + position * TT_NPF_ROPE_BYTES, one.data(), TT_NPF_ROPE_BYTES);
    });
    return rope;
}
// The RoPE rows of kind `kind` (dsv41_rope.h) of the positions before `positions` (TT_NPF_ROPE_BYTES a position)
// into the chip's DRAM where the bench's stores say, or at the table's place `place` of a run in place, and as
// written.
static std::vector<uint8_t> npf_write_rope(TtSimApi &api, size_t chip, uint32_t positions, uint32_t kind,
                                           uint32_t place = 0u) {
    std::vector<uint8_t> rope = npf_rope_table(positions, kind);
    if (rope.size() / TT_BH_DRAM_CHANNELS > npf_bench.rope.span) {
        throw std::runtime_error("npf: " + std::to_string(positions) + " positions pass the bench's RoPE table");
    }
    npf_write_records(api, chip, npf_bench.rope.of(place), rope, TT_NOC_MAX_BULK_BYTES);
    return rope;
}

struct NpfQPlace {
    uint32_t norm, kv_norm, stores, counts, go, cycles, work;
};
static NpfQPlace npf_q_place() {
    NpfQPlace at{};
    at.norm = TT_EP32_INPUT_ADDR;
    at.kv_norm = at.norm + TT_DSV41_BLOCK_CHIPS * TT_DSV41_QKV_Q_A_JOBS * TT_DSV41_Q_A_NORM_BYTES;
    at.stores = at.kv_norm + TT_DSV41_HEAD_DIM * 4u;
    at.counts = at.stores + TT_NPF_STORE_PLACES * uint32_t(sizeof(TtNpfStores));
    at.go = at.counts + 2u * uint32_t(sizeof(TtNpfUnitCounts));
    at.cycles = at.go + 2u * uint32_t(sizeof(TtNpfGo));
    at.work = at.cycles + 64u;
    if (at.work + npf_q_work_bytes > TT_EP32_OUTPUT_END) {
        throw std::runtime_error("npf: a q tile's operands pass the end of L1");
    }
    return at;
}

// A q unit's banks of random BFP8 weights, one after another as its tile streams them: sections of the column
// jobs' tiles, each its exponents from 118 to 126 and then its datums.
static std::vector<uint8_t> npf_random_q_weights(std::mt19937 &random, bool compress) {
    constexpr uint32_t tile_exps = TT_DSV41_SHARED_TILES * TT_MVMUL_BFP8_TILE_EXP_BYTES;
    const uint32_t front = npf_q_front_banks(compress) * TT_NPF_Q_FRONT_BANK_BYTES;
    std::vector<uint8_t> w(npf_q_unit_bytes(compress));
    for (size_t i = 0; i < w.size(); ++i) {
        const uint8_t datum = uint8_t(random());
        const bool exponent = i < front
                                  ? i % TT_NPF_Q_FRONT_BANK_BYTES < TT_NPF_Q_FRONT_SECTION_CHUNKS * tile_exps
                                  : (i - front) % TT_NPF_Q_B_SECTION_BYTES < TT_DSV41_Q_B_SECTION_CHUNKS * tile_exps;
        w[i] = exponent ? uint8_t(118u + random() % 9u) : datum == 0x80u ? 0u : datum;
    }
    return w;
}

// A q unit's column jobs' weights as the proxies take them: q_a's and kv's, a place's jobs in turn, a source
// layer's compressor's (its kv's by place, then its gate's; none of another layer's), then q_b's, then a source
// layer's index q jobs'.
struct NpfQSrcA {
    std::vector<Dsv41SrcA> front, compress, q_b, index;
};
static NpfQSrcA npf_q_srca(const std::vector<uint8_t> &w) {
    const bool compress = w.size() == npf_q_unit_bytes(true);
    NpfQSrcA srca{std::vector<Dsv41SrcA>(TT_DSV41_BLOCK_CHIPS * TT_NPF_Q_FRONT_JOBS),
                  std::vector<Dsv41SrcA>(compress ? TT_DSV41_COMPRESS_JOBS * TT_DSV41_BLOCK_CHIPS : 0u),
                  std::vector<Dsv41SrcA>(TT_NPF_Q_B_JOBS), std::vector<Dsv41SrcA>(compress ? TT_NPF_Q_INDEX_JOBS : 0u)};
    const auto q_b_job = [&](uint32_t g) {
        return dsv41_shared_srca(w.data() +
                                     npf_q_bank_at(npf_q_front_banks(compress) + g * TT_NPF_Q_B_JOB_BANKS, compress),
                                 TT_DSV41_Q_B_K_TILES / TT_DSV41_Q_B_SECTION_CHUNKS, TT_DSV41_Q_B_SECTION_CHUNKS);
    };
    const auto front_job = [&](uint32_t j) {
        return dsv41_shared_srca(w.data() + npf_q_bank_at(j * TT_NPF_Q_FRONT_JOB_BANKS, compress),
                                 TT_NPF_Q_FRONT_JOB_BANKS, TT_NPF_Q_FRONT_SECTION_CHUNKS);
    };
    host_parallel(srca.front.size(), [&](size_t g) { srca.front[g] = front_job(uint32_t(g)); });
    host_parallel(srca.compress.size(),
                  [&](size_t g) { srca.compress[g] = front_job(uint32_t(srca.front.size() + g)); });
    host_parallel(srca.q_b.size(), [&](size_t g) { srca.q_b[g] = q_b_job(uint32_t(g)); });
    host_parallel(srca.index.size(), [&](size_t g) { srca.index[g] = q_b_job(TT_NPF_Q_B_JOBS + uint32_t(g)); });
    return srca;
}

// A source layer's row's compressor blocks (TT_DSV41_COMPRESS_ROW_BYTES; zero of another layer's) from its x's
// values `values`, by the tree's proxy of the column jobs: block k's chunks its places' jobs' tiles.
static std::array<uint8_t, TT_DSV41_COMPRESS_ROW_BYTES> npf_q_compress_expected(const NpfQSrcA &srca,
                                                                                const uint16_t *values) {
    constexpr uint32_t places = TT_DSV41_BLOCK_CHIPS, tiles = TT_DSV41_SHARED_TILES;
    std::array<uint8_t, TT_DSV41_COMPRESS_ROW_BYTES> blocks{};
    for (size_t g = 0; g < srca.compress.size(); ++g) {
        const uint32_t k = uint32_t(g) / places, p = uint32_t(g) % places;
        auto words = dsv41_shared_words_expected(srca.compress[g], TT_DSV41_GATE_UP_K_TILES, values,
                                                 [](uint32_t c) { return c; });
        uint8_t *block = blocks.data() + k * TT_NPF_KV_BLOCK_BYTES;
        for (uint32_t t = 0; t < tiles; ++t) {
            const uint32_t c = p * TT_DSV41_KV_CHUNKS + t;
            dsv41_bfp8_pack16(dsv41_dst_bf16_row(words.data() + t * 16u).data(), block + c,
                              block + TT_DSV41_ATTN_CHUNKS + c * 16u);
        }
    }
    return blocks;
}

// What a q unit makes of a row's x (`x`, TT_NPF_ROW_X_BYTES) with the weights `srca`, q_norm's weights `q_norm`
// ([place][q_a job][tile][16]), kv_norm's `kv_norm` and its position's RoPE rows `rope` (dsv41_merge_rope's), by the
// tree's proxies of its column jobs: the row's q_a as BFP8 chunks (their exponents, then their datums), its kv
// alike, its score scale, its window entry and its q as the attention core takes it. A source layer's row's index
// q too, [place][dim chunk][head of the place] an exponent and its datums, and its index head weights (FP32 bits).
struct NpfQRow {
    std::array<uint8_t, TT_DSV41_Q_LORA / 16u * 17u> lora;
    std::array<uint8_t, TT_NPF_KV_BLOCK_BYTES> kv;
    std::array<uint8_t, TT_DSV41_COMPRESS_ROW_BYTES> compress;
    uint32_t scale;
    std::vector<uint8_t> entry, q;
    std::array<uint8_t, TT_NPF_Q_INDEX_JOBS * TT_DSV41_SHARED_TILES * 9u> index;
    std::array<uint32_t, TT_DSV41_INDEX_HEADS> index_w;
};
static NpfQRow npf_q_row_expected(const NpfQSrcA &srca, const std::vector<float> &q_norm,
                                  const std::vector<float> &kv_norm, const float *rope, const uint8_t *x) {
    constexpr uint32_t places = TT_DSV41_BLOCK_CHIPS, q_a_jobs = TT_DSV41_QKV_Q_A_JOBS, jobs = TT_NPF_Q_FRONT_JOBS;
    constexpr uint32_t tiles = TT_DSV41_SHARED_TILES, lora_chunks = TT_DSV41_Q_LORA / 16u;
    constexpr uint32_t kv_chunks = TT_DSV41_HEAD_DIM / 16u, heads = TT_DSV41_HEADS;
    const auto all = [](uint32_t c) { return c; };
    std::vector<uint16_t> values(TT_DSV41_DIM), kv_values(TT_DSV41_HEAD_DIM), lora_values(TT_DSV41_Q_LORA);
    dsv41_row_values(x, values.data());
    NpfQRow row{};
    float squares[places * q_a_jobs];
    for (uint32_t g = 0; g < places * jobs; ++g) {
        const uint32_t p = g / jobs, j = g % jobs;
        auto words = dsv41_shared_words_expected(srca.front[g], TT_DSV41_GATE_UP_K_TILES, values.data(), all);
        const bool kv = j == q_a_jobs;
        const uint32_t chunks = kv ? tiles : dsv41_qkv_chunks(j);
        if (!kv) {
            squares[p * q_a_jobs + j] = dsv41_row_squares_expected(words.data(), chunks);
            dsv41_q_a_weigh_expected(words.data(), q_norm.data() + (p * q_a_jobs + j) * tiles * 16u, chunks);
        }
        for (uint32_t t = 0; t < chunks; ++t) {
            const std::array<uint16_t, 16> bf16 = dsv41_dst_bf16_row(words.data() + t * 16u);
            const uint32_t c = kv ? p * TT_DSV41_KV_CHUNKS + t : p * TT_DSV41_Q_A_CHUNKS + j * tiles + t;
            uint8_t *block = kv ? row.kv.data() : row.lora.data();
            dsv41_bfp8_pack16(bf16.data(), block + c, block + (kv ? kv_chunks : lora_chunks) + c * 16u);
            std::copy(bf16.begin(), bf16.end(), kv ? kv_values.begin() + c * 16u : lora_values.begin());
        }
        if (j == TT_DSV41_INDEX_W_JOB) {
            std::copy_n(words.begin() + TT_DSV41_INDEX_W_TILE * 16u, TT_DSV41_INDEX_CHIP_HEADS,
                        row.index_w.begin() + p * TT_DSV41_INDEX_CHIP_HEADS);
        }
    }
    row.compress = npf_q_compress_expected(srca, values.data());
    row.scale = dsv41_row_scale_expected(squares);
    row.entry = dsv41_window_entry_expected(kv_values.data(), kv_norm.data(),
                                            dsv41_merge_rope_rows(std::vector<float>(rope, rope + 64u)).data());
    // q_b takes the row's q_a as its BFP8 chunks hold it.
    for (uint32_t i = 0; i < TT_DSV41_Q_LORA; ++i) {
        lora_values[i] = dsv41_bfp8_value(row.lora[i / 16u], row.lora[lora_chunks + i]);
    }
    row.q.resize(TT_DSV41_ATTN_Q_BYTES);
    for (uint32_t g = 0; g < TT_NPF_Q_B_JOBS; ++g) {
        const uint32_t c = g / TT_NPF_Q_B_CHUNK_JOBS, first = g % TT_NPF_Q_B_CHUNK_JOBS * tiles;
        auto words = dsv41_shared_words_expected(srca.q_b[g], TT_DSV41_Q_B_K_TILES, lora_values.data(), all);
        for (uint32_t t = 0; t < tiles; ++t) {
            if (c >= TT_NPF_Q_ROPE_CHUNK) {
                dsv41_rope_row(words.data() + t * 16u, rope + (c - TT_NPF_Q_ROPE_CHUNK) * 16u);
            }
            const std::array<uint16_t, 16> bf16 = dsv41_dst_bf16_row(words.data() + t * 16u);
            const uint32_t at = c * heads + first + t;
            dsv41_bfp8_pack16(bf16.data(), row.q.data() + at, row.q.data() + kv_chunks * heads + at * 16u);
        }
    }
    // The index q jobs take it too, the RoPE dims' chunks rotated as q's last.
    for (uint32_t g = 0; g < srca.index.size(); ++g) {
        const uint32_t c = g / places, p = g % places;
        auto words = dsv41_shared_words_expected(srca.index[g], TT_DSV41_Q_B_K_TILES, lora_values.data(), all);
        for (uint32_t t = 0; t < tiles; ++t) {
            if (c >= TT_DSV41_INDEX_Q_JOBS / 2u) {
                dsv41_rope_row(words.data() + t * 16u, rope + (c - TT_DSV41_INDEX_Q_JOBS / 2u) * 16u);
            }
            uint8_t *group = row.index.data() + ((p * TT_DSV41_INDEX_Q_JOBS + c) * tiles + t) * 9u;
            dsv41_index_group(words.data() + t * 16u, group, group + 1u);
        }
    }
    return row;
}

// A quad's scan operands as its record holds them (TT_NPF_SCAN_Q_BYTES): its q's spans, then its weights'.
static std::vector<uint8_t> npf_scan_record(const Dsv41ScanUser &u) {
    std::vector<uint8_t> record(u.q);
    const uint8_t *w = (const uint8_t *)u.w.data();
    record.insert(record.end(), w, w + u.w.size() * 2u);
    if (record.size() != TT_NPF_SCAN_Q_BYTES) {
        throw std::runtime_error("npf scan: a quad's operands are not a record's bytes");
    }
    return record;
}

// A quad's scan operands (TT_NPF_SCAN_Q_BYTES) of its rows' index q and head weights `rows` (4 rows'), as a source
// layer's q tile leaves them.
static Dsv41ScanUser npf_q_scan_user(const NpfQRow *rows) {
    return dsv41_scan_user_placed(
        TT_NPF_SCAN_ROWS,
        [&](uint32_t p, uint32_t c, uint32_t r, uint32_t t) {
            const uint8_t *group =
                rows[r].index.data() + ((p * TT_DSV41_INDEX_Q_JOBS + c) * TT_DSV41_SHARED_TILES + t) * 9u;
            return std::pair<uint8_t, const uint8_t *>(group[0], group + 1u);
        },
        [&](uint32_t h, uint32_t r) { return std::bit_cast<float>(rows[r].index_w[h]); });
}

// A dense tile counts the banks of its whole job in 32 bits (npf_dense_fw.cpp's banks_end): `passes` passes of `rows`
// rows, a unit `unit_banks` banks. Throws for a job past that count, whose tile would stop reading its banks.
static void npf_banks_fit(uint32_t passes, uint32_t rows, uint32_t unit_banks) {
    const uint64_t pass_banks = uint64_t(rows / TT_NPF_UNIT_ROWS) * unit_banks;
    if (passes * pass_banks > UINT32_MAX) {
        throw std::runtime_error("npf: " + std::to_string(passes) + " passes of a dense tile's " +
                                 std::to_string(pass_banks) + " banks a pass are past its 32-bit count of banks, " +
                                 std::to_string(UINT32_MAX / pass_banks) + " passes at the most");
    }
}

// Loads the held tile `worker` as a q tile with the norms' weights and its stores and returns its job: the pass's
// `rows` rows from `first`, its banks from `weights` of the endpoint `dram` or, with `from`, from the q tile there,
// and on to the one at `to` (0 for none).
static TtNpfQJob npf_q_load(TtSimApi &api, size_t chip, const TensixWorker &worker, const std::vector<float> &q_norm,
                            const std::vector<float> &kv_norm,
                            const std::array<TtNpfStores, TT_NPF_STORE_PLACES> &stores, uint32_t first, uint32_t rows,
                            uint32_t dram, uint32_t weights, uint32_t from, uint32_t to, bool compress,
                            uint32_t passes = 0u, uint32_t done_coord = 0u, uint32_t done_addr = 0u, uint32_t part = 0u,
                            uint32_t parts = 0u) {
    npf_banks_fit(passes, rows, npf_q_unit_banks(compress));
    if (parts && !npf_q_parts_ok(part, parts, compress)) {
        throw std::runtime_error("npf q tile: " + std::to_string(parts) + " parts from " + std::to_string(part) +
                                 " are not one kind's of its unit's, or not a compressor's whole batches");
    }
    const NpfQPlace at = npf_q_place();
    const TtNpfUnitCounts counts[2] = {};
    const TtNpfGo lines[2] = {};
    npf_l1_write(api, chip, worker.coord, at.norm, q_norm.data(), q_norm.size() * 4u);
    npf_l1_write(api, chip, worker.coord, at.kv_norm, kv_norm.data(), kv_norm.size() * 4u);
    npf_l1_write(api, chip, worker.coord, at.stores, stores.data(), sizeof(stores));
    npf_l1_write(api, chip, worker.coord, at.counts, counts, sizeof(counts));
    npf_l1_write(api, chip, worker.coord, at.go, lines, sizeof(lines));
    const uint32_t chain = (from ? TT_NPF_UNIT_FED : 0u) | (to ? TT_NPF_UNIT_FEEDS : 0u);
    return {ep32_nonce(),
            0,
            TT_EP32_KIND_NPF_Q,
            first,
            rows,
            at.stores,
            dram,
            weights,
            at.norm,
            at.kv_norm,
            at.counts,
            chain,
            from,
            at.counts,
            to,
            at.counts,
            at.work,
            at.cycles,
            passes,
            passes ? at.go : 0u,
            done_coord,
            done_addr,
            compress,
            part,
            parts};
}

// `n` norm weights around 1.
static std::vector<float> npf_random_norm(std::mt19937 &random, size_t n) {
    std::vector<float> weights(n);
    for (float &v : weights) {
        v = 0.5f + float(random() % 4096u) / 4096.0f;
    }
    return weights;
}

// A chain of `tiles` q tiles (TtNpfQJob), `units` units each, over random x in the chip's DRAM, the first tile's
// banks random weights there and handed tile to tile, the rows two prompts', the first resumed far in: every row's
// q, score scale and
// window entry against the tree's proxies of the column jobs, the RoPE and the entry, the last tile's last unit's
// q_a and kv in the tile, and a unit's cycles (the slowest tile's) against its matmuls' and its banks' bytes.
void npf_q_bench(TtSimApi &api, size_t chip, uint32_t tiles, uint32_t units, bool compress) {
    constexpr uint32_t rows = TT_NPF_UNIT_ROWS, places = TT_DSV41_BLOCK_CHIPS;
    constexpr uint32_t job_tiles = TT_DSV41_SHARED_TILES, q_a_chunks = TT_DSV41_Q_A_CHUNKS;
    const uint32_t count = tiles * units * rows;
    const std::vector<TensixWorker> workers = npf_bench_workers(api, chip);
    const uint32_t dram = dram_endpoint(1u, 1u).coord;
    const NpfQPlace at = npf_q_place();
    std::mt19937 random(8181u);
    const std::vector<uint8_t> w = npf_random_q_weights(random, compress);
    const std::vector<float> q_norm = npf_random_norm(random, places * TT_DSV41_QKV_Q_A_JOBS * job_tiles * 16u);
    const std::vector<float> kv_norm = npf_random_norm(random, TT_DSV41_HEAD_DIM);
    const NpfStore store(count, random);
    const std::vector<TtNpfSegment> segments = {{0u, 96u, 4000u, 0u, 0u, 0u, 0u, 0u},
                                                {96u, count - 96u, 70u, 0u, 0u, 0u, 0u, 0u}};
    const std::vector<uint8_t> rope = npf_write_rope(api, chip, 4096u, dsv41_rope_yarn);
    npf_write_segments(api, chip, 0u, segments);
    // The chain's first tile is the one its banks leave northward from, as an expert's.
    std::vector<uint32_t> coords, nonces;
    for (uint32_t i = 0; i < tiles; ++i) {
        coords.push_back(workers.at(tiles - 1u - i).coord);
        hold_ep32_worker(api, chip, coords.back());
    }
    const double mhz = tile_clock_mhz(api, chip, coords.front());
    write_tile_bytes(api, chip, dram, npf_bench.q_weights.addr, w.data(), w.size());
    store.write(api, chip);
    for (uint32_t i = 0; i < tiles; ++i) {
        const TensixWorker &worker = workers.at(tiles - 1u - i);
        const TtNpfQJob job = npf_q_load(api, chip, worker, q_norm, kv_norm, npf_bench_store_table(worker, rows),
                                         i * units * rows, units * rows, dram, npf_bench.q_weights.addr,
                                         i ? coords[i - 1u] : 0u, i + 1u < tiles ? coords[i + 1u] : 0u, compress);
        nonces.push_back(job.nonce);
        load_ep32_job(api, chip, coords[i], job);
    }
    (void)npf_run_tiles(api, chip, coords, nonces, mhz, std::chrono::seconds(20), [] {});
    std::array<uint32_t, 11> cycles{};
    for (uint32_t coord : coords) {
        std::array<uint32_t, 11> one;
        read_tile_bytes(api, chip, coord, at.cycles, one.data(), sizeof(one));
        cycles = one[0] > cycles[0] ? one : cycles;
    }
    std::vector<uint8_t> lora(places * TT_NPF_Q_LORA_SECTION_BYTES), kv(rows * TT_NPF_KV_BLOCK_BYTES);
    read_tile_bytes(api, chip, coords.back(), at.work + npf_q_lora_at, lora.data(), lora.size());
    read_tile_bytes(api, chip, coords.back(), at.work + npf_q_kv_at, kv.data(), kv.size());
    const std::vector<uint8_t> q = npf_read_records(api, chip, npf_bench.q.addr, count, TT_NPF_Q_BYTES);
    const std::vector<uint8_t> entries = npf_read_records(api, chip, npf_bench.entries.addr, count, TT_NPF_ENTRY_BYTES);
    const NpfQSrcA srca = npf_q_srca(w);
    std::vector<NpfQRow> want(count);
    host_parallel(count, [&](size_t r) {
        const size_t position = npf_row_position(segments, uint32_t(r));
        want[r] = npf_q_row_expected(srca, q_norm, kv_norm, (const float *)(rope.data() + position * TT_NPF_ROPE_BYTES),
                                     store.x.data() + r * TT_NPF_ROW_X_BYTES);
    });
    const std::vector<uint8_t> compressed =
        npf_read_records(api, chip, npf_bench.compress.addr, compress ? count : 0u, TT_DSV41_COMPRESS_ROW_BYTES);
    const std::vector<uint8_t> scans =
        npf_read_records(api, chip, npf_bench.scan.addr, compress ? count / TT_NPF_SCAN_ROWS : 0u, TT_NPF_SCAN_Q_BYTES);
    uint32_t bad_lora = 0, bad_kv = 0, bad_scales = 0, bad_entries = 0, bad_q = 0, bad_compress = 0, bad_scans = 0;
    for (uint32_t i = 0; compress && i < count / TT_NPF_SCAN_ROWS; ++i) {
        const std::vector<uint8_t> record = npf_scan_record(npf_q_scan_user(&want[i * TT_NPF_SCAN_ROWS]));
        bad_scans += std::memcmp(scans.data() + size_t(i) * TT_NPF_SCAN_Q_BYTES, record.data(), record.size()) != 0;
    }
    for (uint32_t r = 0; r < count; ++r) {
        const uint8_t *record = q.data() + size_t(r) * TT_NPF_Q_BYTES;
        bad_compress += compress && std::memcmp(compressed.data() + size_t(r) * TT_DSV41_COMPRESS_ROW_BYTES,
                                                want[r].compress.data(), TT_DSV41_COMPRESS_ROW_BYTES) != 0;
        bad_q += std::memcmp(record, want[r].q.data(), TT_DSV41_ATTN_Q_BYTES) != 0;
        bad_scales += std::memcmp(record + TT_DSV41_ATTN_Q_BYTES, &want[r].scale, 4u) != 0;
        bad_entries += std::memcmp(entries.data() + size_t(r) * TT_NPF_ENTRY_BYTES, want[r].entry.data(),
                                   TT_DSV41_WINDOW_ENTRY_BYTES) != 0;
    }
    for (uint32_t r = 0; r < rows; ++r) {
        const NpfQRow &row = want[count - rows + r];
        bool same = true;
        for (uint32_t c = 0; c < places * q_a_chunks; ++c) {
            const uint8_t *section = lora.data() + c / q_a_chunks * TT_NPF_Q_LORA_SECTION_BYTES;
            const uint32_t in = c % q_a_chunks;
            same = same && section[dsv41_section_exps_at(in, rows) + r] == row.lora[c] &&
                   !std::memcmp(section + dsv41_section_datums_at(q_a_chunks, in, rows) + r * 16u,
                                row.lora.data() + places * q_a_chunks + c * 16u, 16u);
        }
        bad_lora += !same;
        bad_kv += std::memcmp(kv.data() + r * TT_NPF_KV_BLOCK_BYTES, row.kv.data(), TT_NPF_KV_BLOCK_BYTES) != 0;
    }
    if (bad_lora || bad_kv || bad_scales || bad_entries || bad_q || bad_compress || bad_scans) {
        throw std::runtime_error("npf q: of " + std::to_string(count) + " rows " + std::to_string(bad_q) +
                                 " rows' q, " + std::to_string(bad_compress) + " rows' compressor blocks, " +
                                 std::to_string(bad_scans) + " quads' scan operands, " + std::to_string(bad_scales) +
                                 " scales and " + std::to_string(bad_entries) +
                                 " window entries differ from the proxy, and of the " + "last unit's " +
                                 std::to_string(bad_lora) + " rows' q_a and " + std::to_string(bad_kv) + " rows' kv");
    }
    const auto a_unit = [&](uint32_t part) { return double(cycles[part]) / units; };
    const double unit = a_unit(0u), blocks = rows / 16u;
    const uint32_t front_jobs = places * (TT_NPF_Q_FRONT_JOBS + (compress ? TT_DSV41_COMPRESS_JOBS : 0u));
    const uint32_t q_b_jobs = TT_NPF_Q_B_JOBS + (compress ? TT_NPF_Q_INDEX_JOBS : 0u);
    const double mvmuls = (double(front_jobs) * TT_DSV41_GATE_UP_K_TILES + double(q_b_jobs) * TT_DSV41_Q_B_K_TILES) *
                          blocks * job_tiles * 2.0;
    std::printf("npf q%s, a chain of %u tiles, %u units of %u rows each: the slowest tile's unit %.0f cycles (%.1f us "
                "at %.0f MHz, %.0f%% of its MVMULs' %.0f), %.0f a row, %.0f rows/s a tile; its gather %.0f, q_a and kv "
                "%.0f, entries %.0f, q_b's matmuls %.0f and outputs %.0f, its index jobs %.0f, waiting for writes "
                "%.0f and (in those) for banks %.0f; a unit's banks %.1f MB, %.1f GB/s into a tile; every row's q, "
                "scale and window entry bit-exact\n",
                compress ? " of a source layer (every row's compressor blocks and every quad's scan operands too)" : "",
                tiles, units, rows, unit, unit / mhz, mhz, 100.0 * mvmuls / unit, mvmuls, unit / rows,
                rows * mhz * 1e6 / unit, a_unit(2u), a_unit(3u), a_unit(4u), a_unit(5u), a_unit(6u), a_unit(10u),
                a_unit(7u), a_unit(1u), double(w.size()) / 1e6, double(w.size()) / (unit / mhz) / 1e3);
}

struct NpfCorePlace {
    uint32_t sinks, stores, go, cycles, work;
};
static NpfCorePlace npf_core_place() {
    NpfCorePlace at{};
    at.sinks = TT_EP32_INPUT_ADDR;
    at.stores = at.sinks + TT_DSV41_ATTN_HEAD_ROWS_BYTES;
    at.go = at.stores + TT_NPF_STORE_PLACES * uint32_t(sizeof(TtNpfStores));
    at.cycles = at.go + 2u * uint32_t(sizeof(TtNpfGo));
    at.work = at.cycles + 64u;
    if (at.work + npf_core_work_bytes > TT_EP32_OUTPUT_END) {
        throw std::runtime_error("npf: a core tile's operands pass the end of L1");
    }
    return at;
}

// Loads the held tile `worker` as a core tile with the heads' sinks and its stores and returns its job: the pass's
// `rows` rows from `first`, a reuse layer's with `selected`.
static TtNpfCoreJob npf_core_load(TtSimApi &api, size_t chip, const TensixWorker &worker,
                                  const std::vector<uint32_t> &sinks, bool selected,
                                  const std::array<TtNpfStores, TT_NPF_STORE_PLACES> &stores, uint32_t first,
                                  uint32_t rows, uint32_t passes = 0u, uint32_t done_coord = 0u,
                                  uint32_t done_addr = 0u) {
    const NpfCorePlace at = npf_core_place();
    const TtNpfGo lines[2] = {};
    npf_l1_write(api, chip, worker.coord, at.sinks, sinks.data(), sinks.size() * 4u);
    npf_l1_write(api, chip, worker.coord, at.stores, stores.data(), sizeof(stores));
    npf_l1_write(api, chip, worker.coord, at.go, lines, sizeof(lines));
    return {ep32_nonce(), 0,      TT_EP32_KIND_NPF_CORE, first,      rows,      at.stores, at.sinks, at.work,
            at.cycles,    passes, passes ? at.go : 0u,   done_coord, done_addr, selected};
}

// Whole lines into a chip's DRAM that its tiles may be running on. A DRAM write goes out write-combined, and one
// the chip no longer takes stops the host's core at its next locked instruction until the machine checks (the
// check's address is free()'s lock, after a table's write, and the kernel's log
// has no error before it). So the endpoint is asked first, and the write's last line is read back through it
// before the host writes more: a chip that has stopped then holds one write, and a read's error ends the run
// where the next write would have ended the host.
static void npf_write_lines(TtSimApi &api, size_t chip, uint32_t coord, uint64_t addr, const void *data, size_t bytes) {
    const std::optional<uint32_t> channel = dram_channel_at(coord);
    if (!channel || bytes == 0u || (addr | bytes) % 64u) {
        throw std::runtime_error("npf: a checked write is whole lines of a DRAM channel");
    }
    const auto lost = [&](const char *how) {
        return std::runtime_error("npf: chip " + std::to_string(chip) + "'s DRAM channel " + std::to_string(*channel) +
                                  " " + how + " (" + std::to_string(bytes) + " bytes at " + std::to_string(addr) +
                                  "): reset the Galaxy");
    };
    if (!tile_answers(api, chip, dram_coord(*channel))) {
        throw lost("no longer answers the host before a write");
    }
    write_tile_bytes(api, chip, coord, addr, data, bytes);
    std::array<std::byte, 64> line;
    read_dram_bytes(api, uint32_t(chip * TT_BH_DRAM_CHANNELS + *channel), addr + bytes - line.size(), line.data(),
                    line.size());
    if (std::memcmp(line.data(), (const uint8_t *)data + bytes - line.size(), line.size()) != 0) {
        throw lost("does not read back a write's last line");
    }
}

// A bench's prompt's page tables into the chip's DRAM as a segment names them (TtNpfSegment's table, the tables'
// place `prompt`): its main KV's pages `kv`, then its index K's `index`, the pages they do not name not granted.
// With `shift` the tables lie that far past their place, a scan chip's second set's. With `kept_kv` or `kept_index`
// the chip holds that many of each table's first pages, and only the lines of the pages after them are written.
static void npf_write_tables(TtSimApi &api, size_t chip, uint32_t prompt, const std::vector<uint32_t> &kv,
                             const std::vector<uint32_t> &index, uint32_t shift = 0u, uint32_t kept_kv = 0u,
                             uint32_t kept_index = 0u) {
    if (kv.size() > TT_DSV41_KV_PAGES || index.size() > TT_NPF_INDEX_PAGES) {
        throw std::runtime_error("npf: a prompt's tables of more pages than a table's");
    }
    std::vector<uint8_t> words(TT_NPF_TABLES_BYTES);
    std::memcpy(words.data(), kv.data(), kv.size() * 4u);
    std::memcpy(words.data() + TT_NPF_KV_TABLE_BYTES, index.data(), index.size() * 4u);
    const uint32_t coord = dram_endpoint(0u, 1u).coord, addr = npf_bench.tables.of(prompt) + shift;
    if (kept_kv == 0u && kept_index == 0u) {
        npf_write_lines(api, chip, coord, addr, words.data(), words.size());
        return;
    }
    // A table's pages from `kept` to `end`, in whole lines.
    const auto lines = [&](uint32_t table, uint32_t kept, size_t end) {
        const uint32_t from = table + kept / 16u * 64u, to = table + (uint32_t(end) * 4u + 63u) / 64u * 64u;
        if (from < to) {
            npf_write_lines(api, chip, coord, addr + from, words.data() + from, to - from);
        }
    };
    lines(0u, kept_kv, kv.size());
    lines(TT_NPF_KV_TABLE_BYTES, kept_index, index.size());
}

// A main KV of `entries` (TT_DSV41_KV_ENTRY_BYTES each, whole stripes) into the pages of `table` in the chip's DRAM
// as the tree lays them (dsv41_kv_chunk): a chunk its entries' exponents, then their datums. The table goes where
// the bench's segments say.
static void npf_write_kv(TtSimApi &api, size_t chip, const std::vector<uint32_t> &table,
                         const std::vector<uint8_t> &entries) {
    constexpr uint32_t exps = TT_DSV41_ATTN_CHUNKS, datums = TT_DSV41_KV_ENTRY_BYTES - exps;
    constexpr uint32_t chunk_entries = TT_DSV41_KV_CHUNK_ENTRIES, stripe_entries = TT_DSV41_KV_STRIPE_ENTRIES;
    if (entries.size() % TT_DSV41_KV_STRIPE_BYTES || table.size() != TT_DSV41_KV_PAGES) {
        throw std::runtime_error("npf: a main KV of whole stripes and a table of " + std::to_string(TT_DSV41_KV_PAGES) +
                                 " pages");
    }
    npf_write_tables(api, chip, 0u, table, {});
    std::vector<uint8_t> stripe(TT_DSV41_KV_STRIPE_BYTES);
    for (uint32_t first = 0; first < entries.size() / TT_DSV41_KV_ENTRY_BYTES; first += stripe_entries) {
        for (uint32_t i = 0; i < stripe_entries; ++i) {
            const uint8_t *entry = entries.data() + size_t(first + i) * TT_DSV41_KV_ENTRY_BYTES;
            uint8_t *chunk = stripe.data() + i / chunk_entries * TT_DSV41_KV_CHUNK_BYTES;
            std::memcpy(chunk + i % chunk_entries * exps, entry, exps);
            std::memcpy(chunk + chunk_entries * exps + i % chunk_entries * datums, entry + exps, datums);
        }
        const TtDsv41DramChunk at = dsv41_kv_chunk(table.at(first / TT_DSV41_KV_PAGE_ENTRIES), first);
        write_tile_bytes(api, chip, dram_endpoint(at.channel, 1u).coord, at.addr, stripe.data(), stripe.size());
    }
}

// Position `p`'s partial in a prompt whose positions' window entries are `entry(position)`: the tree's proxy of the
// unit over the ring as the positions up to p leave it, under p's masks, with the row's q (`q`) and score scale;
// a reuse layer's row also over its `count` selected keys in the sections `selected`, the last tile's tail masked.
template<typename Entry>
static Dsv41AttnPartial npf_core_partial(uint32_t p, const uint8_t *q, uint32_t scale, Entry &&entry,
                                         const std::vector<Dsv41AttnSection> &selected = {}, uint32_t count = 0u) {
    constexpr uint32_t tiles = TT_DSV41_WINDOW_TILES, slots = TT_DSV41_WINDOW_SLOTS;
    std::vector<uint8_t> window(TT_DSV41_WINDOW_BYTES);
    for (uint32_t at = p < slots ? 0u : p + 1u - slots; at <= p; ++at) {
        const uint8_t *one = entry(at);
        dsv41_window_put(window, at % slots, std::vector<uint8_t>(one, one + TT_DSV41_WINDOW_ENTRY_BYTES));
    }
    std::vector<std::array<uint32_t, 2>> runs;
    for (uint32_t t = 0; t < tiles; ++t) {
        const Dsv41Run run = dsv41_window_run(p, p + 1u, t);
        runs.push_back({run.lo, run.hi});
    }
    for (uint32_t t = 0; t * TT_MVMUL_TILE_DIM < count; ++t) {
        const Dsv41Run run = dsv41_selected_run(count, t);
        runs.push_back({run.lo, run.hi});
    }
    std::vector<Dsv41AttnSection> sections = {dsv41_attn_section(window, tiles)};
    sections.insert(sections.end(), selected.begin(), selected.end());
    return dsv41_attn_unit_proxy(dsv41_attn_q_rows(std::vector<uint8_t>(q, q + TT_DSV41_ATTN_Q_BYTES)), sections, runs,
                                 scale);
}

// The heads' sinks near the largest scores of a row (its partial and score scale), a few tenths above or below.
static std::vector<uint32_t> npf_core_sinks(const Dsv41AttnPartial &partial, uint32_t scale, std::mt19937 &random) {
    constexpr uint32_t heads = TT_DSV41_HEADS, group = TT_DSV41_GROUP_HEADS;
    std::vector<uint32_t> sinks(heads * 16u);
    for (uint32_t h = 0; h < heads; ++h) {
        const Dsv41MergePartial of_group = dsv41_merge_partial(partial.output, h / group);
        const float most = std::bit_cast<float>(of_group.maxima[h % group * 16u]) * std::bit_cast<float>(scale);
        std::fill_n(sinks.begin() + h * 16u, 16u,
                    std::bit_cast<uint32_t>(most + float(int32_t(random() % 41u) - 30) / 10.0f));
    }
    return sinks;
}

// A row's o (TT_NPF_O_BYTES) from its partial: its head groups' merges by the tree's proxy, with the heads' sinks,
// the row's RoPE rows and its score scale.
static std::vector<uint8_t> npf_core_o_expected(const Dsv41AttnPartial &partial, const std::vector<uint32_t> &sinks,
                                                const float *rope, uint32_t scale) {
    constexpr uint32_t group = TT_DSV41_GROUP_HEADS;
    std::vector<uint8_t> o;
    for (uint32_t g = 0; g < TT_DSV41_HEADS / group; ++g) {
        const auto group_sinks = sinks.begin() + g * group * 16u;
        const std::vector<uint8_t> merged =
            dsv41_merge_proxy({dsv41_merge_partial(partial.output, g)},
                              std::vector<uint32_t>(group_sinks, group_sinks + group * 16u), rope, scale);
        o.insert(o.end(), merged.begin(), merged.begin() + TT_DSV41_MERGE_OUT_BYTES);
    }
    return o;
}

// A row's selection `list` of the main KV `kv` as its unit takes it (dsv41_selected_sections).
static std::vector<Dsv41AttnSection> npf_selected_sections(const std::vector<uint8_t> &kv,
                                                           const std::vector<uint32_t> &list) {
    constexpr uint32_t bytes = TT_DSV41_KV_ENTRY_BYTES;
    return dsv41_selected_sections(list, 0u, uint32_t(list.size()), [&](uint32_t e) {
        std::array<uint8_t, bytes> entry;
        std::copy_n(kv.begin() + size_t(e) * bytes, bytes, entry.begin());
        return entry;
    });
}

// The rows' selections as DRAM holds them (TT_NPF_SELECTION_BYTES a row).
static std::vector<uint8_t> npf_selection_records(const std::vector<std::vector<uint32_t>> &lists) {
    std::vector<uint8_t> records(lists.size() * TT_NPF_SELECTION_BYTES);
    for (size_t r = 0; r < lists.size(); ++r) {
        const uint32_t count = uint32_t(lists[r].size());
        std::memcpy(records.data() + r * TT_NPF_SELECTION_BYTES, &count, 4u);
        std::memcpy(records.data() + r * TT_NPF_SELECTION_BYTES + 64u, lists[r].data(), count * 4u);
    }
    return records;
}

// Core tiles (TtNpfCoreJob), `tile_rows` rows each, over `rows` rows of three prompts: one from its start, one
// resumed at a position with its window in DRAM, whose rows start in one tile and end in another, and one
// more from its start. Random q with score scales, window entries and sinks, each row's RoPE rows its position's.
// Sampled rows' o against the tree's proxies of the unit over the row's window (its prompt's positions before it,
// under its position's masks) and of its head groups' merges, each prompt's window as the tiles leave it in DRAM,
// and a row's cycles. With `selected` the tiles are a reuse layer's: a random main KV in the chip's DRAM, and each
// row a selection of it of one of a few counts, in no order.
void npf_core_bench(TtSimApi &api, size_t chip, uint32_t rows, bool selected, uint32_t tile_rows) {
    constexpr uint32_t unit_rows = TT_NPF_UNIT_ROWS, heads = TT_DSV41_HEADS;
    constexpr uint32_t groups = heads / TT_DSV41_GROUP_HEADS, tiles = TT_DSV41_WINDOW_TILES;
    constexpr uint32_t kv_entries = 4u * TT_DSV41_KV_STRIPE_ENTRIES, slots = TT_DSV41_WINDOW_SLOTS;
    constexpr uint32_t resumed = 1000u, entry_bytes = TT_DSV41_WINDOW_ENTRY_BYTES;
    if (rows <= 228u) {
        throw std::runtime_error("npf core: the bench's three prompts take more than 228 rows");
    }
    const std::vector<TensixWorker> workers = npf_bench_workers(api, chip);
    if (tile_rows == 0u || rows % tile_rows || rows / tile_rows > workers.size()) {
        throw std::runtime_error("npf core: " + std::to_string(rows) + " rows are not " + std::to_string(tile_rows) +
                                 " a tile of the chip's workers");
    }
    const NpfCorePlace at = npf_core_place();
    std::mt19937 random(8282u);
    const std::vector<TtNpfSegment> segments = {
        {0u, 100u, 0u, npf_bench_ring(0u), npf_bench_ring(1u), npf_bench.tables.addr, 0u, 0u},
        {100u, 128u, resumed, npf_bench_ring(2u), npf_bench_ring(3u), npf_bench.tables.addr, 0u, 0u},
        {228u, rows - 228u, 0u, npf_bench_ring(4u), npf_bench_ring(5u), npf_bench.tables.addr, 0u, 0u}};
    // A reuse layer's: the main KV, its one page, and each row's selection.
    const uint32_t counts[] = {TT_DSV41_SELECT_TOP, 0u, 1u, 16u, 17u, 96u, 97u, 511u, 300u};
    std::vector<uint8_t> kv;
    std::vector<std::vector<uint32_t>> lists(rows);
    if (selected) {
        kv = dsv41_random_kv_entries(random, kv_entries / TT_MVMUL_TILE_DIM);
        std::vector<uint32_t> table(TT_DSV41_KV_PAGES, 0u), order(kv_entries);
        table[0] = npf_bench.kv.addr;
        std::iota(order.begin(), order.end(), 0u);
        for (uint32_t r = 0; r < rows; ++r) {
            std::shuffle(order.begin(), order.end(), random);
            lists[r].assign(order.begin(), order.begin() + counts[r % std::size(counts)]);
        }
        npf_write_kv(api, chip, table, kv);
        npf_write_records(api, chip, npf_bench.selections.addr, npf_selection_records(lists), TT_NPF_SELECTION_BYTES);
    }
    // The rows' q and entries, and the resumed prompt's entries of the ring's positions before its rows.
    std::vector<uint8_t> q(size_t(rows) * TT_NPF_Q_BYTES), entries(size_t(rows) * TT_NPF_ENTRY_BYTES);
    std::vector<uint8_t> earlier(size_t(slots) * entry_bytes);
    std::vector<uint32_t> scales(rows);
    const auto random_entry = [&](uint8_t *to) {
        const std::vector<uint8_t> entry = dsv41_random_bfp8(random, entry_bytes, TT_DSV41_ATTN_CHUNKS, 118u);
        std::copy(entry.begin(), entry.end(), to);
    };
    for (uint32_t r = 0; r < rows; ++r) {
        const std::vector<uint8_t> row_q = dsv41_random_attn_q(random);
        scales[r] = std::bit_cast<uint32_t>(16.0f * 1.44269504f * (0.75f + float(random() % 4096u) / 8192.0f));
        std::copy(row_q.begin(), row_q.end(), q.begin() + size_t(r) * TT_NPF_Q_BYTES);
        std::memcpy(q.data() + size_t(r) * TT_NPF_Q_BYTES + TT_DSV41_ATTN_Q_BYTES, &scales[r], 4u);
        random_entry(entries.data() + size_t(r) * TT_NPF_ENTRY_BYTES);
    }
    for (uint32_t i = 0; i < slots; ++i) {
        random_entry(earlier.data() + size_t(i) * entry_bytes);
    }
    // Segment `g`'s prompt's entry of `position`: a row's of the pass, or one from before it.
    const auto entry_of = [&](const TtNpfSegment &g, uint32_t position) {
        return position >= g.position ? entries.data() + size_t(g.first + position - g.position) * TT_NPF_ENTRY_BYTES
                                      : earlier.data() + size_t(position + slots - g.position) * entry_bytes;
    };
    // A prompt's window after its positions up to `end`, as decode's ring holds it.
    const auto ring_of = [&](const TtNpfSegment &g, uint32_t end) {
        std::vector<uint8_t> ring(TT_DSV41_WINDOW_BYTES);
        for (uint32_t position = end < slots ? 0u : end - slots; position < end; ++position) {
            const uint8_t *entry = entry_of(g, position);
            dsv41_window_put(ring, position % slots, std::vector<uint8_t>(entry, entry + entry_bytes));
        }
        return ring;
    };
    const auto segment_of = [&](uint32_t row) {
        return *std::ranges::find_if(segments, [&](const TtNpfSegment &g) { return row - g.first < g.rows; });
    };
    const auto partial_of = [&](uint32_t row) {
        const TtNpfSegment g = segment_of(row);
        return npf_core_partial(
            g.position + row - g.first, q.data() + size_t(row) * TT_NPF_Q_BYTES, scales[row],
            [&](uint32_t position) { return entry_of(g, position); }, npf_selected_sections(kv, lists[row]),
            uint32_t(lists[row].size()));
    };
    const std::vector<uint32_t> sampled = {0u,   1u,   15u,  16u,  99u,  100u, 101u,     127u,
                                           128u, 129u, 143u, 227u, 228u, 229u, rows - 1u};
    std::vector<Dsv41AttnPartial> partials(sampled.size());
    host_parallel(sampled.size(), [&](size_t i) { partials[i] = partial_of(sampled[i]); });
    // The heads' sinks near the largest scores of the resumed prompt's last row.
    const size_t late = size_t(std::ranges::find(sampled, 227u) - sampled.begin());
    const std::vector<uint32_t> sinks = npf_core_sinks(partials[late], scales[sampled[late]], random);
    const std::vector<uint8_t> rope = npf_write_rope(api, chip, resumed + segments[1].rows + 24u, dsv41_rope_yarn);
    npf_write_segments(api, chip, 0u, segments);
    npf_write_ring(api, chip, segments[1].ring, ring_of(segments[1], resumed));
    npf_write_records(api, chip, npf_bench.q.addr, q, TT_NPF_Q_BYTES);
    npf_write_records(api, chip, npf_bench.entries.addr, entries, TT_NPF_ENTRY_BYTES);
    std::vector<uint32_t> coords, nonces;
    for (uint32_t first = 0; first < rows; first += tile_rows) {
        const TensixWorker &worker = workers.at(first / tile_rows);
        coords.push_back(worker.coord);
        hold_ep32_worker(api, chip, worker.coord);
        const TtNpfCoreJob job = npf_core_load(api, chip, worker, sinks, selected,
                                               npf_bench_store_table(worker, unit_rows), first, tile_rows);
        nonces.push_back(job.nonce);
        load_ep32_job(api, chip, worker.coord, job);
    }
    const double mhz = tile_clock_mhz(api, chip, coords.front());
    (void)npf_run_tiles(api, chip, coords, nonces, mhz, std::chrono::seconds(20), [] {});
    std::array<uint32_t, 8> cycles{};
    for (uint32_t coord : coords) {
        std::array<uint32_t, 8> one;
        read_tile_bytes(api, chip, coord, at.cycles, one.data(), sizeof(one));
        cycles = one[0] > cycles[0] ? one : cycles;
    }
    const std::vector<uint8_t> o = npf_read_records(api, chip, npf_bench.o.addr, rows, TT_NPF_O_BYTES);
    std::vector<uint32_t> bad(sampled.size());
    host_parallel(sampled.size(), [&](size_t i) {
        const uint32_t row = sampled[i];
        const size_t position = npf_row_position(segments, row);
        const std::vector<uint8_t> want = npf_core_o_expected(
            partials[i], sinks, (const float *)(rope.data() + position * TT_NPF_ROPE_BYTES), scales[row]);
        for (uint32_t g = 0; g < groups; ++g) {
            bad[i] += std::memcmp(o.data() + size_t(row) * TT_NPF_O_BYTES + g * TT_DSV41_MERGE_OUT_BYTES,
                                  want.data() + g * TT_DSV41_MERGE_OUT_BYTES, TT_DSV41_MERGE_OUT_BYTES) != 0;
        }
    });
    std::string differing;
    for (size_t i = 0; i < sampled.size(); ++i) {
        if (bad[i]) {
            differing += " row " + std::to_string(sampled[i]) + " (" + std::to_string(bad[i]) + " groups)";
        }
    }
    for (size_t i = 0; i < segments.size(); ++i) {
        const TtNpfSegment &g = segments[i];
        if (npf_read_ring(api, chip, g.ring_out) != ring_of(g, g.position + g.rows)) {
            differing += " prompt " + std::to_string(i) + "'s window in DRAM";
        }
    }
    if (!differing.empty()) {
        throw std::runtime_error("npf core: differs from the proxy at" + differing);
    }
    // A row's unit's tiles: the window's and, on average, its selection's.
    double unit_tiles = tiles;
    for (const std::vector<uint32_t> &list : lists) {
        unit_tiles += double((list.size() + TT_MVMUL_TILE_DIM - 1u) / TT_MVMUL_TILE_DIM) / rows;
    }
    const double row = double(cycles[0]) / tile_rows, mvmuls = unit_tiles * TT_DSV41_ATTN_CHUNKS * (heads / 16u) * 4.0;
    std::printf(
        "npf core, %u rows of %zu prompts on %zu tiles, %u rows each, a unit %.1f tiles: the slowest tile %.0f us, "
        "its row "
        "%.0f cycles (%.2f us at %.0f MHz, %.0f%% of its unit's MVMULs' %.0f), %.0f rows/s a tile; its unit "
        "%.0f, its %u merges %.0f, its selection's gather %.0f and conversion %.0f, waiting for its q %.0f "
        "and for writes %.0f; %zu sampled rows' o and the prompts' windows in DRAM bit-exact\n",
        rows, segments.size(), coords.size(), tile_rows, unit_tiles, double(cycles[0]) / mhz, row, row / mhz, mhz,
        100.0 * mvmuls / row, mvmuls, mhz * 1e6 / row, double(cycles[2]) / tile_rows, groups,
        double(cycles[3]) / tile_rows, double(cycles[6]) / tile_rows, (double(cycles[7]) - cycles[6]) / tile_rows,
        double(cycles[1]) / tile_rows, double(cycles[4]) / tile_rows, sampled.size());
}

// A layer's compressor weights: compressor.norm's and k_norm's (FP32), and indexer.wk as the kernel's strips (BF16,
// dsv41_compress_wk_strips).
struct NpfCompressWeights {
    std::vector<float> norm, knorm;
    std::vector<uint16_t> wk;
};
static NpfCompressWeights npf_random_compress_weights(std::mt19937 &random) {
    NpfCompressWeights w{std::vector<float>(TT_DSV41_HEAD_DIM), std::vector<float>(TT_DSV41_INDEX_DIM),
                         std::vector<uint16_t>(TT_NPF_COMPRESS_WK_BYTES / 2u)};
    for (std::vector<float> *weights : {&w.norm, &w.knorm}) {
        for (float &v : *weights) {
            v = 1.0f + float(int32_t(random() % 65u) - 32) / 128.0f;
        }
    }
    std::normal_distribution<float> small(0.0f, 1.0f / 16.0f);
    for (uint16_t &x : w.wk) {
        x = fp32_to_bf16(small(random));
    }
    return w;
}

// A bench's prompt's caches of a source layer: its main KV's pages and its index K's (prompt i's after prompt
// i - 1's), its tables as a segment names them and its state ring. A chip holds 64 prompts' of a 98K-token
// context each, at ratio 1 (the cache layer's) as at ratio 2. A session store's streams (npf_replay.h) are in
// npf_bench_places places, each a table, npf_bench_place_rings rings and a state ring, and their pages are those
// same pages as a pool: a pool's page is a main KV page and the index K pages of its entries.
// The pool is half again the 64 prompts' pages and the places 1,024: at 66 sessions at once the pool binds what
// the store holds, then the places.
constexpr uint32_t npf_bench_prompts = 64u, npf_bench_kv_pages = 24u, npf_bench_index_pages = 96u;
constexpr uint32_t npf_bench_pool_prompts = 96u;
constexpr uint32_t npf_bench_places = 1024u, npf_bench_pool_pages = npf_bench_pool_prompts * npf_bench_kv_pages;
constexpr uint32_t npf_bench_place_rings = 8u;
constexpr uint32_t npf_bench_index_page_span = TT_DSV41_INDEX_PAGE_BYTES;
static_assert(npf_bench_pool_pages * TT_DSV41_KV_STRIPE_BYTES <= npf_bench_whole.kv.span &&
              npf_bench_pool_prompts * npf_bench_index_pages * npf_bench_index_page_span <=
                  npf_bench_whole.index.span &&
              npf_bench_prompts <= npf_bench_pool_prompts && TT_NPF_COMPRESS_WK_BYTES <= npf_bench_whole.wk.span &&
              npf_bench_places <= npf_bench_whole.states.places && npf_bench_places <= npf_bench_whole.tables.places &&
              npf_bench_index_pages % npf_bench_kv_pages == 0u &&
              npf_bench_index_pages / npf_bench_kv_pages * TT_NPF_INDEX_PAGE_KEYS == TT_DSV41_KV_PAGE_ENTRIES &&
              TT_DSV41_COMPRESS_STATE_SLOTS * TT_DSV41_COMPRESS_STATE_BYTES <= npf_bench_whole.states.span &&
              npf_bench_layer_rows / 8u * TT_DSV41_COMPRESS_ROW_BYTES <= npf_bench_whole.compress.span &&
              npf_bench_place_rings * npf_bench_places / TT_BH_DRAM_CHANNELS * npf_bench_ring_span <=
                  npf_bench_whole.rings.span);
struct NpfPromptCaches {
    std::vector<uint32_t> kv, index;
    uint32_t table, state;
};
// Place `place`'s caches over the pool's pages `pages`, in its tokens' order.
static NpfPromptCaches npf_pool_caches(uint32_t place, const std::vector<uint32_t> &pages) {
    constexpr uint32_t index_pages = npf_bench_index_pages / npf_bench_kv_pages;
    if (place >= npf_bench_places) {
        throw std::runtime_error("npf: place " + std::to_string(place) + " passes the bench's");
    }
    // A main KV page's table word is its address on a 4 KB line, its first stripe's channel below it
    // (dsv41_kv_chunk).
    if (npf_bench.kv.addr % 4096u) {
        throw std::runtime_error("npf: the map's main KV pages start off a 4 KB line, which a page's table word "
                                 "holds them to");
    }
    NpfPromptCaches caches{{}, {}, npf_bench.tables.of(place), npf_bench.states.of(place)};
    for (uint32_t page : pages) {
        if (page >= npf_bench_pool_pages) {
            throw std::runtime_error("npf: page " + std::to_string(page) + " passes the bench's pool");
        }
        caches.kv.push_back(npf_bench.kv.addr + page * TT_DSV41_KV_STRIPE_BYTES);
        for (uint32_t i = 0; i < index_pages; ++i) {
            caches.index.push_back(npf_bench.index.addr + (page * index_pages + i) * npf_bench_index_page_span);
        }
    }
    return caches;
}
// A session store's page is npf_store_page_tokens tokens: on a chip whose source compresses by two (`ratio` 2) one
// of the pool's main KV pages whole, with its index K pages; on the cache layer's chip (`ratio` 1) that page and
// those index pages for its first half and as much again for its second, where a layer chip has its experts and the
// cache layer's nothing. Place `place`'s caches over the store's pages `pages`, in its tokens' order.
constexpr uint32_t npf_store_page_tokens = 2u * TT_DSV41_KV_PAGE_ENTRIES;
constexpr uint32_t npf_store_more_kv = npf_bench_expert_addr;
constexpr uint32_t npf_store_more_index = npf_store_more_kv + npf_bench_pool_pages * TT_DSV41_KV_STRIPE_BYTES;
static_assert(uint64_t(npf_store_more_index) +
                      uint64_t(npf_bench_pool_prompts) * npf_bench_index_pages * npf_bench_index_page_span <=
                  npf_bench_whole.records.addr &&
              npf_store_more_kv % 4096u == 0u && npf_store_more_index % 64u == 0u);
static NpfPromptCaches npf_store_caches(uint32_t place, const std::vector<uint32_t> &pages, uint32_t ratio) {
    constexpr uint32_t index_pages = npf_bench_index_pages / npf_bench_kv_pages;
    if (ratio != 1u && ratio != 2u) {
        throw std::runtime_error("npf: a store's caches at ratio " + std::to_string(ratio));
    }
    const NpfPromptCaches halves = npf_pool_caches(place, pages);
    if (ratio == 2u) {
        return halves;
    }
    NpfPromptCaches caches{{}, {}, halves.table, halves.state};
    for (size_t at = 0; at < pages.size(); ++at) {
        caches.kv.push_back(halves.kv[at]);
        caches.kv.push_back(npf_store_more_kv + pages[at] * TT_DSV41_KV_STRIPE_BYTES);
        const auto first = halves.index.begin() + ptrdiff_t(at * index_pages);
        caches.index.insert(caches.index.end(), first, first + index_pages);
        for (uint32_t i = 0; i < index_pages; ++i) {
            caches.index.push_back(npf_store_more_index + (pages[at] * index_pages + i) * npf_bench_index_page_span);
        }
    }
    return caches;
}
static NpfPromptCaches npf_bench_prompt_caches(uint32_t prompt) {
    if (prompt >= npf_bench_prompts) {
        throw std::runtime_error("npf: prompt " + std::to_string(prompt) + " passes the bench's caches");
    }
    std::vector<uint32_t> pages(npf_bench_kv_pages);
    std::iota(pages.begin(), pages.end(), prompt * npf_bench_kv_pages);
    return npf_pool_caches(prompt, pages);
}
// In place a request's lists lie in slots of the bench's pages, every home's alike: a slot's list at two rows an
// entry (`ratio` 2) in npf_inplace_slot_pages pages, and one at a row an entry (`ratio` 1, the cache layer's) in
// those and as many again past every slot's, so a slot holds a request of npf_inplace_slot_positions positions at
// either ratio. The pages past the slots' are one list's: a run has one list at a row an entry.
constexpr uint32_t npf_inplace_slot_positions = 2u * npf_inplace_slot_pages * TT_DSV41_KV_PAGE_ENTRIES;
static_assert(npf_inplace_slots_index_pages ==
              npf_inplace_slots_kv_pages * (npf_bench_index_pages / npf_bench_kv_pages));
// The positions a kind's RoPE table in place holds (npf_write_rope), which a request's rows lie below.
constexpr uint32_t npf_inplace_rope_positions =
    uint32_t(uint64_t(npf_bench_map(1u).rope.span) * TT_BH_DRAM_CHANNELS / TT_NPF_ROPE_BYTES);
static_assert(uint64_t(npf_inplace_slots_kv_pages) * TT_DSV41_KV_STRIPE_BYTES <= npf_bench_map(1u).kv.span &&
              uint64_t(npf_inplace_slots_index_pages) * npf_bench_index_page_span <= npf_bench_map(1u).index.span &&
              npf_inplace_slots_kv_pages <= npf_bench_pool_pages && npf_inplace_sources <= npf_bench_places);
static NpfPromptCaches npf_inplace_slot_caches(uint32_t slot, uint32_t ratio) {
    if (slot >= npf_inplace_sources || (ratio != 1u && ratio != 2u)) {
        throw std::runtime_error("npf in place: slot " + std::to_string(slot) + "'s caches at ratio " +
                                 std::to_string(ratio) + ": a run in place has " + std::to_string(npf_inplace_sources) +
                                 " slots of lists at ratio 1 or 2");
    }
    std::vector<uint32_t> pages(npf_inplace_slot_pages * 2u / ratio);
    std::iota(pages.begin(), pages.begin() + npf_inplace_slot_pages, slot * npf_inplace_slot_pages);
    std::iota(pages.begin() + npf_inplace_slot_pages, pages.end(), npf_inplace_sources * npf_inplace_slot_pages);
    return npf_pool_caches(slot, pages);
}
// Prints what a request's lists in place take of `map`: the slots' pages against the main KV's and the index K's
// places, and the positions a slot and a kind's RoPE table hold, in chunks of every chip a home.
static void npf_inplace_lists_print(const NpfBenchMap &map) {
    constexpr double chip_mb = double(TT_BH_DRAM_CHANNELS) / 1048576.0;
    constexpr uint32_t kv_pages = npf_inplace_slots_kv_pages, index_pages = npf_inplace_slots_index_pages;
    constexpr uint32_t rope_positions = npf_inplace_rope_positions;
    std::printf("npf map, a request's lists: %u slots, each %u positions (%u chunks) at an entry a position or two; "
                "their %u main KV pages of the place's %u (%.1f of %.1f MB a chip) and %u index K pages of %u (%.1f "
                "of %.1f MB); a kind's RoPE table %u positions (%u chunks)\n",
                npf_inplace_sources, npf_inplace_slot_positions, npf_inplace_slot_positions / npf_inplace_chunk_rows,
                kv_pages, map.kv.span / TT_DSV41_KV_STRIPE_BYTES, double(kv_pages) * TT_DSV41_KV_STRIPE_BYTES * chip_mb,
                double(map.kv.span) * chip_mb, index_pages, map.index.span / npf_bench_index_page_span,
                double(index_pages) * npf_bench_index_page_span * chip_mb, double(map.index.span) * chip_mb,
                rope_positions, rope_positions / npf_inplace_chunk_rows);
}
// Whether `caches`' pages hold a list's first `entries` entries and their keys.
static bool npf_caches_hold(const NpfPromptCaches &caches, uint64_t entries) {
    return entries <= caches.kv.size() * uint64_t(TT_DSV41_KV_PAGE_ENTRIES) &&
           entries <= caches.index.size() * uint64_t(TT_NPF_INDEX_PAGE_KEYS);
}
// A prompt's index K chunk `n`, and its main KV's entry `e`, in the chip's DRAM.
static std::vector<uint8_t> npf_read_index_chunk(TtSimApi &api, size_t chip, const NpfPromptCaches &caches,
                                                 uint32_t n) {
    const uint32_t page = caches.index.at(n * TT_DSV41_INDEX_CHUNK_KEYS / TT_NPF_INDEX_PAGE_KEYS);
    const TtDsv41DramChunk at = dsv41_index_page_chunk(page, n);
    std::vector<uint8_t> chunk(TT_DSV41_INDEX_CHUNK_BYTES);
    read_tile_bytes(api, chip, dram_endpoint(at.channel, 1u).coord, at.addr, chunk.data(), chunk.size());
    return chunk;
}
static void npf_write_index_chunk(TtSimApi &api, size_t chip, const NpfPromptCaches &caches, uint32_t n,
                                  const std::vector<uint8_t> &chunk) {
    const uint32_t page = caches.index.at(n * TT_DSV41_INDEX_CHUNK_KEYS / TT_NPF_INDEX_PAGE_KEYS);
    const TtDsv41DramChunk at = dsv41_index_page_chunk(page, n);
    write_tile_bytes(api, chip, dram_endpoint(at.channel, 1u).coord, at.addr, chunk.data(), chunk.size());
}
static std::vector<uint8_t> npf_read_kv_entry(TtSimApi &api, size_t chip, const NpfPromptCaches &caches, uint32_t e) {
    constexpr uint32_t exps = TT_DSV41_ATTN_CHUNKS, datums = TT_DSV41_KV_ENTRY_BYTES - exps;
    const TtDsv41DramChunk at = dsv41_kv_chunk(caches.kv.at(e / TT_DSV41_KV_PAGE_ENTRIES), e);
    const uint32_t coord = dram_endpoint(at.channel, 1u).coord, slot = e % TT_DSV41_KV_CHUNK_ENTRIES;
    std::vector<uint8_t> entry(TT_DSV41_KV_ENTRY_BYTES);
    read_tile_bytes(api, chip, coord, at.addr + slot * exps, entry.data(), exps);
    read_tile_bytes(api, chip, coord, at.addr + TT_DSV41_KV_CHUNK_ENTRIES * exps + slot * datums, entry.data() + exps,
                    datums);
    return entry;
}

struct NpfCompressPlace {
    uint32_t norm, knorm, stores, go, cycles, work;
};
static NpfCompressPlace npf_compress_place() {
    NpfCompressPlace at{};
    at.norm = TT_EP32_INPUT_ADDR;
    at.knorm = at.norm + TT_DSV41_HEAD_DIM * 4u;
    at.stores = at.knorm + TT_DSV41_INDEX_DIM * 4u;
    at.go = at.stores + TT_NPF_STORE_PLACES * uint32_t(sizeof(TtNpfStores));
    at.cycles = at.go + 2u * uint32_t(sizeof(TtNpfGo));
    at.work = at.cycles + 64u;
    if (at.work + npf_compress_work_bytes > TT_EP32_OUTPUT_END) {
        throw std::runtime_error("npf: a compress tile's operands pass the end of L1");
    }
    return at;
}

// Loads the held tile `worker` as a layer's compress tile at `ratio` with the norms' weights and its stores, wk's
// strips into the chip's DRAM where the bench keeps them (its place `wk_place` of them), and returns its job.
static TtNpfCompressJob npf_compress_load(TtSimApi &api, size_t chip, const TensixWorker &worker,
                                          const NpfCompressWeights &w, uint32_t ratio,
                                          const std::array<TtNpfStores, TT_NPF_STORE_PLACES> &stores,
                                          uint32_t passes = 0u, uint32_t done_coord = 0u, uint32_t done_addr = 0u,
                                          uint32_t wk_place = 0u) {
    const NpfCompressPlace at = npf_compress_place();
    const uint32_t wk_coord = dram_endpoint(1u, 1u).coord, wk_addr = npf_bench.wk.of(wk_place);
    const TtNpfGo lines[2] = {};
    write_tile_bytes(api, chip, wk_coord, wk_addr, w.wk.data(), w.wk.size() * 2u);
    npf_l1_write(api, chip, worker.coord, at.norm, w.norm.data(), w.norm.size() * 4u);
    npf_l1_write(api, chip, worker.coord, at.knorm, w.knorm.data(), w.knorm.size() * 4u);
    npf_l1_write(api, chip, worker.coord, at.stores, stores.data(), sizeof(stores));
    npf_l1_write(api, chip, worker.coord, at.go, lines, sizeof(lines));
    return {ep32_nonce(),
            0,
            TT_EP32_KIND_NPF_COMPRESS,
            ratio,
            at.stores,
            at.norm,
            at.knorm,
            wk_coord,
            wk_addr,
            at.work,
            at.cycles,
            passes,
            passes ? at.go : 0u,
            done_coord,
            done_addr};
}

// A segment's rows through the tree's proxy of the compressor: its `rows` rows' blocks from `blocks`
// (TT_DSV41_COMPRESS_ROW_BYTES a row) and scales, from `position` at `ratio`, the prompt's state ring before
// `ring` (FP32).
static Dsv41CompressExpected npf_compress_expected(const NpfCompressWeights &w, const uint8_t *blocks,
                                                   const float *scales, uint32_t rows, uint32_t ratio,
                                                   uint32_t position, const std::vector<float> &ring) {
    return dsv41_compress_expected(blocks, scales, rows, ratio, position, ring, w.norm, w.knorm, w.wk);
}

// A compress tile (TtNpfCompressJob) at `ratio` over `rows` rows of three prompts: one from its start, one resumed
// at an odd position inside an index chunk, with a state ring and that chunk's keys before it in DRAM, and one
// more from its start. Random blocks, scales and weights. Every new entry in the prompts' main KV pages, every
// index chunk they touch and (ratio 2) their state rings against the tree's proxy of the compressor, and a row's
// cycles.
void npf_compress_bench(TtSimApi &api, size_t chip, uint32_t rows, uint32_t ratio) {
    constexpr uint32_t resumed = 1001u, row_bytes = TT_DSV41_COMPRESS_ROW_BYTES;
    constexpr uint32_t chunk_keys = TT_DSV41_INDEX_CHUNK_KEYS;
    constexpr uint32_t ring_bytes = TT_DSV41_COMPRESS_STATE_SLOTS * TT_DSV41_COMPRESS_STATE_BYTES;
    if (rows <= 228u) {
        throw std::runtime_error("npf compress: the bench's three prompts take more than 228 rows");
    }
    const TensixWorker worker = npf_bench_workers(api, chip).front();
    const NpfCompressPlace at = npf_compress_place();
    std::mt19937 random(8686u + ratio);
    const NpfCompressWeights w = npf_random_compress_weights(random);
    const NpfPromptCaches caches[3] = {npf_bench_prompt_caches(0u), npf_bench_prompt_caches(1u),
                                       npf_bench_prompt_caches(2u)};
    const std::vector<TtNpfSegment> segments = {{0u, 100u, 0u, 0u, 0u, caches[0].table, caches[0].state, 0u},
                                                {100u, 128u, resumed, 0u, 0u, caches[1].table, caches[1].state, 0u},
                                                {228u, rows - 228u, 0u, 0u, 0u, caches[2].table, caches[2].state, 0u}};
    std::vector<uint8_t> blocks;
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t low : {120u, 124u}) {
            const std::vector<uint8_t> block = dsv41_random_bfp8_block(random, low);
            blocks.insert(blocks.end(), block.begin(), block.end());
        }
    }
    const NpfStore store(rows, random);
    store.write(api, chip);
    npf_write_records(api, chip, npf_bench.compress.addr, blocks, row_bytes);
    (void)npf_write_rope(api, chip, resumed + 128u, dsv41_rope_yarn);
    npf_write_segments(api, chip, 0u, segments);
    // The caches before: each prompt's state ring, and the keys before the resumed prompt's in their chunk.
    std::normal_distribution<float> normal(0.0f, 2.0f);
    std::vector<std::vector<float>> rings(segments.size(), std::vector<float>(ring_bytes / 4u));
    std::vector<uint8_t> before(TT_DSV41_INDEX_CHUNK_BYTES);
    std::generate(before.begin(), before.end(), [&] { return uint8_t(random()); });
    for (size_t i = 0; i < segments.size(); ++i) {
        std::generate(rings[i].begin(), rings[i].end(), [&] { return normal(random); });
        write_tile_bytes(api, chip, dram_endpoint(0u, 1u).coord, caches[i].state, rings[i].data(), ring_bytes);
        npf_write_tables(api, chip, uint32_t(i), caches[i].kv, caches[i].index);
    }
    npf_write_index_chunk(api, chip, caches[1], resumed / ratio / chunk_keys, before);
    hold_ep32_worker(api, chip, worker.coord);
    const double mhz = tile_clock_mhz(api, chip, worker.coord);
    const TtNpfCompressJob job =
        npf_compress_load(api, chip, worker, w, ratio, npf_bench_store_table(worker, TT_NPF_UNIT_ROWS));
    load_ep32_job(api, chip, worker.coord, job);
    (void)npf_run_tiles(api, chip, {worker.coord}, {job.nonce}, mhz, std::chrono::seconds(20), [] {});
    std::array<uint32_t, 9> cycles;
    read_tile_bytes(api, chip, worker.coord, at.cycles, cycles.data(), sizeof(cycles));
    uint32_t made = 0, bad_entries = 0, bad_chunks = 0, bad_rings = 0, chunks = 0;
    for (size_t i = 0; i < segments.size(); ++i) {
        const TtNpfSegment &g = segments[i];
        const Dsv41CompressExpected want =
            npf_compress_expected(w, blocks.data() + size_t(g.first) * row_bytes, &store.scales[g.first], g.rows, ratio,
                                  g.position, rings[i]);
        const uint32_t e0 = dsv41_rows_new_keys(g.position, g.rows, ratio).entry, keys = uint32_t(want.keys.size());
        if (keys != dsv41_rows_new_keys(g.position, g.rows, ratio).keys) {
            throw std::runtime_error("npf compress: the proxy's entries are not the segment's");
        }
        made += keys;
        for (uint32_t k = 0; k < keys; ++k) {
            bad_entries += npf_read_kv_entry(api, chip, caches[i], e0 + k) != want.entries[k].entry;
        }
        for (uint32_t n = e0 / chunk_keys; n * chunk_keys < e0 + keys; ++n, ++chunks) {
            std::vector<uint8_t> chunk = i == 1u && n == e0 / chunk_keys ? before : std::vector<uint8_t>(before.size());
            for (uint32_t k = 0; k < keys; ++k) {
                if ((e0 + k) / chunk_keys == n) {
                    dsv41_index_key_into(chunk, (e0 + k) % chunk_keys, want.keys[k]);
                }
            }
            bad_chunks += npf_read_index_chunk(api, chip, caches[i], n) != chunk;
        }
        std::vector<uint8_t> ring(ring_bytes);
        read_tile_bytes(api, chip, dram_endpoint(0u, 1u).coord, caches[i].state, ring.data(), ring.size());
        bad_rings += ratio == 2u && ring != want.ring;
    }
    if (bad_entries || bad_chunks || bad_rings) {
        throw std::runtime_error("npf compress: at ratio " + std::to_string(ratio) + " " + std::to_string(bad_entries) +
                                 " of " + std::to_string(made) + " entries, " + std::to_string(bad_chunks) + " of " +
                                 std::to_string(chunks) + " index chunks and " + std::to_string(bad_rings) +
                                 " state rings differ from the proxy");
    }
    const double row = double(cycles[0]) / rows;
    std::printf("npf compress at ratio %u, %u rows of %zu prompts on one tile, %u kernel jobs: a row %.0f cycles "
                "(%.2f us at %.0f MHz), %.0f rows/s; its reads %.0f, the kernel's rows %.0f, wk %.0f, keys %.0f "
                "and acknowledgements %.0f, its index chunks %.0f; %u entries, %u index chunks and the state "
                "rings bit-exact\n",
                ratio, rows, segments.size(), cycles[8], row, row / mhz, mhz, mhz * 1e6 / row, double(cycles[2]) / rows,
                double(cycles[3]) / rows, double(cycles[4]) / rows, double(cycles[5]) / rows, double(cycles[6]) / rows,
                double(cycles[7]) / rows, made, chunks);
}

// A lookup tile's operands in L1: its stores, the module's hash, its go and its answer, its cycles and its work area.
struct NpfLookupPlace {
    uint32_t stores, hash, go, cycles, work;
};
static NpfLookupPlace npf_lookup_place() {
    NpfLookupPlace at{};
    at.stores = TT_EP32_INPUT_ADDR;
    at.hash = at.stores + TT_NPF_STORE_PLACES * uint32_t(sizeof(TtNpfStores));
    at.go = at.hash + (uint32_t(sizeof(TtDsv41EngramHash)) + 63u) / 64u * 64u;
    at.cycles = at.go + 2u * uint32_t(sizeof(TtNpfGo));
    at.work = at.cycles + 64u;
    if (at.work + npf_lookup_work_bytes > TT_EP32_OUTPUT_END) {
        throw std::runtime_error("npf: a lookup tile's operands pass the end of L1");
    }
    return at;
}
// Loads the held tile `worker` as a lookup tile of the module whose hash is `hash`, its chip's buckets the lookups
// from `lookup`, with its stores, and returns its job: the pass's `rows` rows from `first`.
static TtNpfLookupJob npf_lookup_load(TtSimApi &api, size_t chip, const TensixWorker &worker,
                                      const TtDsv41EngramHash &hash, uint32_t lookup,
                                      const std::array<TtNpfStores, TT_NPF_STORE_PLACES> &stores, uint32_t first,
                                      uint32_t rows, uint32_t passes = 0u, uint32_t done_coord = 0u,
                                      uint32_t done_addr = 0u) {
    const NpfLookupPlace at = npf_lookup_place();
    const TtNpfGo lines[2] = {};
    npf_l1_write(api, chip, worker.coord, at.stores, stores.data(), sizeof(stores));
    npf_l1_write(api, chip, worker.coord, at.hash, &hash, sizeof(hash));
    npf_l1_write(api, chip, worker.coord, at.go, lines, sizeof(lines));
    return {ep32_nonce(), 0,      TT_EP32_KIND_NPF_LOOKUP, first,      rows,     at.stores, at.hash, lookup, at.work,
            at.cycles,    passes, passes ? at.go : 0u,     done_coord, done_addr};
}

// A table chip's rows' records in a bench, below its buckets: as its lookup tiles leave them, two places as the
// plan gives their passes; as they come and another module's that pass through, four each. A sender reads a pass's
// records while the lookup tile is up to two passes on and the landers two more: a chain's first chip sends on the
// other module's from where they came.
constexpr uint32_t npf_table_carry_places = 2u * TT_NPF_ATTENTION_PLACES;
constexpr NpfBenchStore npf_table_records_in{0x1000000u, 0x1000000u, npf_table_carry_places};
constexpr NpfBenchStore npf_table_records_out{0x5000000u, 0x1000000u, TT_NPF_ATTENTION_PLACES};
constexpr NpfBenchStore npf_table_records_carry{0x7000000u, 0x1000000u, npf_table_carry_places};
// The chain's first chip's: a pass's segments, the token map, and a prompt's tokens (prompt i's in channel i % 8).
// The prompts past those places' are a session store's, their tokens where a chip that embeds no rows has nothing:
// the tokens' table's place.
constexpr NpfBenchStore npf_table_segments{0x800000u, 0x4000u, TT_NPF_KEPT_PLACES};
constexpr NpfBenchStore npf_table_tokens{0xA00000u, 0x80000u, 12u};
constexpr NpfBenchStore npf_table_tokens_more{TT_NPF_TABLE_EMBED_ADDR, 0x80000u,
                                              npf_bench_places / TT_BH_DRAM_CHANNELS - 12u};
static_assert(uint64_t(npf_table_tokens_more.addr) +
                  uint64_t(npf_table_tokens_more.span) * npf_table_tokens_more.places <=
              0xFF000000ull);
constexpr uint32_t npf_table_map_addr = 0x900000u;
static_assert(TT_NPF_SEGMENTS_BYTES <= npf_table_segments.span &&
              npf_table_map_addr + npf_head_map_bytes <= npf_table_tokens.addr &&
              npf_table_tokens.addr + npf_table_tokens.places * npf_table_tokens.span <= npf_table_records_in.addr);
static_assert(npf_table_records_in.of(TT_NPF_KEPT_PLACES) == npf_table_records_in.addr &&
              npf_table_records_out.of(TT_NPF_KEPT_PLACES) == npf_table_records_out.addr &&
              npf_table_records_in.addr + npf_table_records_in.places * npf_table_records_in.span <=
                  npf_table_records_out.addr &&
              npf_table_records_out.addr + npf_table_records_out.places * npf_table_records_out.span <=
                  npf_table_records_carry.addr &&
              npf_table_records_carry.addr + npf_table_records_carry.places * npf_table_records_carry.span <=
                  TT_NPF_TABLE_STAGED_ADDR);

// A lookup tile (TtNpfLookupJob) on one chip as module `module`'s table chip of the lookups from `lookup`: `rows`
// rows' records in the chip's DRAM, each random x and random compressed ids, and the synthetic tables' rows the
// ids hash to (dsv41_engram_synthetic_row), which the host writes where the buckets hold them. Every record as the
// tile leaves it: its part the tables' rows by the tree's hash, the rest as it came; and a row's cycles.
void npf_lookup_bench(TtSimApi &api, size_t chip, uint32_t module, uint32_t lookup, uint32_t rows) {
    constexpr uint32_t record = TT_NPF_ENGRAM_RECORD_BYTES, row_bytes = TT_DSV41_ENGRAM_ROW_BYTES;
    const TensixWorker worker = npf_bench_workers(api, chip).front();
    const NpfLookupPlace at = npf_lookup_place();
    const Dsv41EngramLayout layout = dsv41_engram_layout();
    std::mt19937 random(8686u + module);
    std::vector<uint8_t> in(size_t(rows) * record), want;
    std::generate(in.begin(), in.end(), [&] { return uint8_t(random()); });
    for (uint32_t r = 0; r < rows; ++r) {
        uint8_t *line = in.data() + size_t(r) * record + TT_NPF_ENGRAM_X_BYTES;
        std::array<uint32_t, 16> ids{};
        std::generate(ids.begin(), ids.begin() + TT_DSV41_ENGRAM_NGRAM,
                      [&] { return uint32_t(random() % TT_DSV41_ENGRAM_COMPRESSED_VOCAB); });
        std::memcpy(line, ids.data(), 64u);
    }
    want = in;
    for (uint32_t r = 0; r < rows; ++r) {
        std::array<uint32_t, TT_DSV41_ENGRAM_NGRAM> ids;
        std::array<uint32_t, TT_DSV41_ENGRAM_LOOKUPS> table_rows;
        std::memcpy(ids.data(), in.data() + size_t(r) * record + TT_NPF_ENGRAM_X_BYTES, sizeof(ids));
        dsv41_engram_rows(layout.hash[module], ids, table_rows);
        for (uint32_t j = 0; j < TT_NPF_TABLE_LOOKUPS; ++j) {
            const uint32_t g = table_rows[lookup + j];
            const auto row = dsv41_engram_synthetic_row(module * TT_DSV41_ENGRAM_LOOKUPS + lookup + j, g);
            write_tile_bytes(api, chip, dram_endpoint(g % bh_dram_channels, 1u).coord, npf_table_row_dram(j, g),
                             row.data(), row.size());
            std::memcpy(want.data() + size_t(r) * record + (lookup + j) * row_bytes, row.data(), row.size());
        }
    }
    npf_write_records(api, chip, npf_table_records_in.addr, in, record);
    std::array<TtNpfStores, TT_NPF_STORE_PLACES> stores = npf_bench_store_table(worker, TT_NPF_UNIT_ROWS);
    for (TtNpfStores &place : stores) {
        place.oa_addr = npf_table_records_in.addr;
        place.o_addr = npf_table_records_out.addr;
    }
    hold_ep32_worker(api, chip, worker.coord);
    const double mhz = tile_clock_mhz(api, chip, worker.coord);
    (void)run_ep32_job(api, chip, worker.coord, mhz,
                       npf_lookup_load(api, chip, worker, layout.hash[module], lookup, stores, 0u, rows), "npf lookup");
    std::array<uint32_t, 6> cycles;
    read_tile_bytes(api, chip, worker.coord, at.cycles, cycles.data(), sizeof(cycles));
    const std::vector<uint8_t> got = npf_read_records(api, chip, npf_table_records_out.addr, rows, record);
    uint32_t bad = 0;
    for (uint32_t r = 0; r < rows; ++r) {
        bad += std::memcmp(got.data() + size_t(r) * record, want.data() + size_t(r) * record, record) != 0;
    }
    if (bad) {
        throw std::runtime_error("npf lookup: " + std::to_string(bad) + " of " + std::to_string(rows) +
                                 " records differ from the tables' rows by the tree's hash");
    }
    const auto a_row = [&](uint32_t part) { return double(cycles[part]) / rows; };
    std::printf("npf lookup, module %u's lookups %u to %u on one tile, %u rows: a row %.0f cycles (%.2f us at %.0f "
                "MHz), %.0f rows/s; its hashes %.0f, its reads %.0f, its lay-out %.0f and its writes %.0f; every "
                "record's rows of the buckets bit-exact\n",
                module, lookup, lookup + TT_NPF_TABLE_LOOKUPS - 1u, rows, a_row(0u), a_row(0u) / mhz, mhz,
                mhz * 1e6 / a_row(0u), a_row(3u), a_row(2u), a_row(4u), a_row(5u));
}

struct NpfScanPlace {
    uint32_t stores, go, cycles, work;
};
static NpfScanPlace npf_scan_place() {
    NpfScanPlace at{};
    at.stores = TT_EP32_INPUT_ADDR;
    at.go = at.stores + TT_NPF_STORE_PLACES * uint32_t(sizeof(TtNpfStores));
    at.cycles = at.go + 2u * uint32_t(sizeof(TtNpfGo));
    at.work = at.cycles + 64u;
    if (at.work + npf_scan_work_bytes > TT_EP32_OUTPUT_END) {
        throw std::runtime_error("npf: a scan tile's operands pass the end of L1");
    }
    return at;
}

// Loads the held tile `worker` as a scan tile with its stores and returns its job: the pass's `rows` rows from
// `first`, whole quads, at the layer's `ratio`.
static TtNpfScanJob npf_scan_load(TtSimApi &api, size_t chip, const TensixWorker &worker,
                                  const std::array<TtNpfStores, TT_NPF_STORE_PLACES> &stores, uint32_t first,
                                  uint32_t rows, uint32_t ratio, uint32_t passes = 0u, uint32_t done_coord = 0u,
                                  uint32_t done_addr = 0u) {
    const NpfScanPlace at = npf_scan_place();
    if (rows == 0u || rows % TT_NPF_SCAN_ROWS || first % TT_NPF_SCAN_ROWS || (ratio != 1u && ratio != 2u)) {
        throw std::runtime_error("npf: a scan tile's " + std::to_string(rows) + " rows from " + std::to_string(first) +
                                 " at ratio " + std::to_string(ratio) + " are not whole quads at a ratio of 1 or 2");
    }
    const TtNpfGo lines[2] = {};
    npf_l1_write(api, chip, worker.coord, at.stores, stores.data(), sizeof(stores));
    npf_l1_write(api, chip, worker.coord, at.go, lines, sizeof(lines));
    return {ep32_nonce(), 0,      TT_EP32_KIND_NPF_SCAN, first,      rows,     at.stores, ratio, at.work,
            at.cycles,    passes, passes ? at.go : 0u,   done_coord, done_addr, 0u, 0u};
}

// A quad's rows' scores of a prompt's entries by the tree's proxy of the scan, [row][entry] FP32 bits: `keys` is
// the prompt's index chunks, whole groups.
static std::vector<std::vector<uint32_t>> npf_scan_scores_expected(const Dsv41ScanUser &u,
                                                                   const std::vector<uint8_t> &keys) {
    constexpr uint32_t group_keys = 2u * TT_DSV41_INDEX_CHUNK_KEYS, lane = TT_MVMUL_TILE_DIM;
    const size_t groups = keys.size() / TT_DSV41_SCAN_GROUP_BYTES;
    std::vector<std::vector<uint32_t>> scores(TT_NPF_SCAN_ROWS, std::vector<uint32_t>(groups * group_keys));
    host_parallel(groups, [&](size_t g) {
        const std::vector<uint32_t> slot =
            dsv41_scan_group_expected(u, TT_NPF_SCAN_SPANS, keys.data() + g * TT_DSV41_SCAN_GROUP_BYTES, false);
        for (uint32_t i = 0; i < TT_NPF_SCAN_ROWS * group_keys; ++i) {
            const uint32_t r = i / group_keys, key = i % group_keys;
            scores[r][g * group_keys + key] =
                slot[dsv41_scan_slot_row(TT_NPF_SCAN_ROWS, key / lane * 8u + r) / 4u + key % lane];
        }
    });
    return scores;
}

// A row's selection of the first `seen` of its prompt's entries by their `scores`: the top TT_DSV41_SELECT_TOP,
// equal scores to the lowest entries, in rising order.
static std::vector<uint32_t> npf_select_expected(const std::vector<uint32_t> &scores, uint32_t seen) {
    std::vector<uint32_t> order(seen);
    std::iota(order.begin(), order.end(), 0u);
    const size_t top = std::min(size_t(TT_DSV41_SELECT_TOP), order.size());
    std::partial_sort(order.begin(), order.begin() + top, order.end(), [&](uint32_t a, uint32_t b) {
        const uint32_t ka = dsv41_order_key(scores[a]), kb = dsv41_order_key(scores[b]);
        return ka != kb ? ka > kb : a < b;
    });
    order.resize(top);
    std::sort(order.begin(), order.end());
    return order;
}

// A scan tile (TtNpfScanJob) at ratio 2 over 16 rows, four quads, of four prompts: eight rows of one whose last
// sees `entries` entries, two of one that sees little more than the top (its cut among scores of either sign), two
// of one that sees more than the k-th takes in a run and four of one that sees less than the top, a quad holding
// rows of two prompts. Random scan operands and index K.
// Every row's selection, its entries and their order, against the top of the tree's proxy's scores, and a
// row-key's cycles against the scan's MVMULs.
void npf_scan_bench(TtSimApi &api, size_t chip, uint32_t entries) {
    constexpr uint32_t rows = 16u, quad = TT_NPF_SCAN_ROWS, long_rows = 8u, ratio = 2u, prompts = 4u;
    constexpr uint32_t group_keys = 2u * TT_DSV41_INDEX_CHUNK_KEYS, record = TT_NPF_SELECTION_BYTES;
    if (entries < long_rows || entries > npf_bench_index_pages * TT_NPF_INDEX_PAGE_KEYS) {
        throw std::runtime_error("npf scan: " + std::to_string(entries) + " entries are not in the bench's pages");
    }
    const TensixWorker worker = npf_bench_workers(api, chip).front();
    const NpfScanPlace at = npf_scan_place();
    std::mt19937 random(9090u);
    const NpfPromptCaches caches[prompts] = {npf_bench_prompt_caches(0u), npf_bench_prompt_caches(1u),
                                             npf_bench_prompt_caches(2u), npf_bench_prompt_caches(3u)};
    const std::vector<TtNpfSegment> segments = {
        {0u, long_rows, ratio * entries - long_rows, 0u, 0u, caches[0].table, 0u, 0u},
        {long_rows, 2u, 1400u, 0u, 0u, caches[1].table, 0u, 0u},
        {long_rows + 2u, 2u, 12000u, 0u, 0u, caches[2].table, 0u, 0u},
        {long_rows + 4u, rows - long_rows - 4u, 300u, 0u, 0u, caches[3].table, 0u, 0u}};
    // Each prompt's index K: the whole groups its last row sees into.
    std::vector<uint8_t> keys[prompts];
    for (size_t i = 0; i < segments.size(); ++i) {
        const uint32_t seen = (segments[i].position + segments[i].rows) / ratio;
        const uint32_t chunks = 2u * ((seen + group_keys - 1u) / group_keys);
        for (uint32_t n = 0; n < chunks; ++n) {
            dsv41_random_bfp4(random, keys[i], TT_DSV41_INDEX_CHUNK_BYTES, TT_DSV41_INDEX_CHUNKS * 2u * 16u);
            npf_write_index_chunk(api, chip, caches[i], n, {keys[i].end() - TT_DSV41_INDEX_CHUNK_BYTES, keys[i].end()});
        }
        npf_write_tables(api, chip, uint32_t(i), caches[i].kv, caches[i].index);
    }
    std::vector<Dsv41ScanUser> users;
    std::vector<uint8_t> records;
    for (uint32_t q = 0; q < rows / quad; ++q) {
        users.push_back(dsv41_random_scan_user(random, TT_NPF_SCAN_SPANS));
        const std::vector<uint8_t> one = npf_scan_record(users.back());
        records.insert(records.end(), one.begin(), one.end());
    }
    npf_write_records(api, chip, npf_bench.scan.addr, records, TT_NPF_SCAN_Q_BYTES);
    npf_write_segments(api, chip, 0u, segments);
    hold_ep32_worker(api, chip, worker.coord);
    const double mhz = tile_clock_mhz(api, chip, worker.coord);
    const TtNpfScanJob job =
        npf_scan_load(api, chip, worker, npf_bench_store_table(worker, TT_NPF_UNIT_ROWS), 0u, rows, ratio);
    load_ep32_job(api, chip, worker.coord, job);
    (void)npf_run_tiles(api, chip, {worker.coord}, {job.nonce}, mhz, std::chrono::seconds(30), [] {});
    std::array<uint32_t, 10> cycles;
    read_tile_bytes(api, chip, worker.coord, at.cycles, cycles.data(), sizeof(cycles));
    const std::vector<uint8_t> got = npf_read_records(api, chip, npf_bench.selections.addr, rows, record);
    std::string differs;
    for (uint32_t q = 0; q < rows / quad; ++q) {
        // A quad's rows against each prompt it holds rows of.
        std::vector<std::vector<uint32_t>> scores[prompts];
        for (uint32_t r = 0; r < quad; ++r) {
            const uint32_t row = q * quad + r;
            const size_t i =
                std::ranges::find_if(segments, [&](const TtNpfSegment &g) { return row - g.first < g.rows; }) -
                segments.begin();
            if (scores[i].empty()) {
                scores[i] = npf_scan_scores_expected(users[q], keys[i]);
            }
            const uint32_t seen = (segments[i].position + row - segments[i].first + 1u) / ratio;
            const std::vector<uint32_t> want = npf_select_expected(scores[i][r], seen);
            const uint8_t *line = got.data() + size_t(row) * record;
            uint32_t count;
            std::memcpy(&count, line, 4u);
            if (count != want.size() || std::memcmp(line + 64u, want.data(), want.size() * 4u) != 0) {
                differs += " row " + std::to_string(row) + " (" + std::to_string(count) + " entries for " +
                           std::to_string(want.size()) + ");";
            }
        }
    }
    if (!differs.empty()) {
        throw std::runtime_error("npf scan: against the top of the proxy's scores," + differs);
    }
    if (std::getenv("TT_LAB_NPF_SCAN_MASK_CHECK")) {
        // Use a free store of this standalone bench. The serving path reserves its own row masks.
        const uint32_t addr = npf_bench.streams_out.addr;
        if (entries <= npf_scan_block_keys * npf_scan_block_limit ||
            rows / TT_BH_DRAM_CHANNELS * npf_scan_mask_stride > npf_bench.streams_out.span) {
            throw std::runtime_error("npf scan mask check needs a long row and room for its masks");
        }
        std::vector<std::vector<uint32_t>> chosen(rows);
        uint32_t excluded = 0u;
        for (uint32_t phase = 0; phase < 2u; ++phase) {
            if (phase) {
                records.clear();
                for (auto &u : users) {
                    u = dsv41_random_scan_user(random, TT_NPF_SCAN_SPANS);
                    const auto one = npf_scan_record(u);
                    records.insert(records.end(), one.begin(), one.end());
                }
                npf_write_records(api, chip, npf_bench.scan.addr, records, TT_NPF_SCAN_Q_BYTES);
            }
            auto masked = job;
            masked.nonce = ep32_nonce();
            masked.block_mask_addr = addr;
            masked.make_block_mask = phase == 0u;
            hold_ep32_worker(api, chip, worker.coord);
            load_ep32_job(api, chip, worker.coord, masked);
            (void)npf_run_tiles(api, chip, {worker.coord}, {masked.nonce}, mhz, std::chrono::seconds(30), [] {});
            read_tile_bytes(api, chip, worker.coord, at.cycles, cycles.data(), sizeof(cycles));
            const auto bitmap = npf_read_records(api, chip, addr, rows, npf_scan_mask_stride);
            const auto picks = npf_read_records(api, chip, npf_bench.selections.addr, rows, record);
            for (uint32_t q = 0; q < rows / quad; ++q) {
                std::vector<std::vector<uint32_t>> scores[prompts];
                for (uint32_t r = 0; r < quad; ++r) {
                    const uint32_t row = q * quad + r;
                    const auto seg = std::ranges::find_if(segments, [&](const auto &g) { return row - g.first < g.rows; });
                    const size_t i = seg - segments.begin();
                    if (scores[i].empty()) scores[i] = npf_scan_scores_expected(users[q], keys[i]);
                    const uint32_t seen = (seg->position + row - seg->first + 1u) / ratio;
                    auto &v = scores[i][r];
                    if (seen > npf_scan_block_keys * npf_scan_block_limit) {
                        const uint32_t blocks = (seen + npf_scan_block_keys - 1u) / npf_scan_block_keys;
                        auto &keep = chosen[row];
                        if (!phase) {
                            std::vector<uint32_t> maxima(blocks);
                            keep.resize(blocks);
                            std::iota(keep.begin(), keep.end(), 0u);
                            for (uint32_t e = 0; e < seen; ++e)
                                maxima[e / npf_scan_block_keys] = std::max(maxima[e / npf_scan_block_keys], dsv41_order_key(v[e]));
                            maxima.back() = UINT32_MAX;
                            std::partial_sort(keep.begin(), keep.begin() + npf_scan_block_limit, keep.end(),
                                [&](uint32_t a, uint32_t b) { return maxima[a] == maxima[b] ? a < b : maxima[a] > maxima[b]; });
                            keep.resize(npf_scan_block_limit);
                            std::sort(keep.begin(), keep.end());
                        }
                        const auto allowed = [&](uint32_t e) {
                            return std::binary_search(keep.begin(), keep.end(), e / npf_scan_block_keys);
                        };
                        for (uint32_t b = 0; b < blocks; ++b) {
                            const auto byte = bitmap[row * npf_scan_mask_stride + b / 8u];
                            if (bool((byte >> (b % 8u)) & 1u) != allowed(b * npf_scan_block_keys))
                                throw std::runtime_error("npf L20 block mismatch at row " + std::to_string(row) + " block " + std::to_string(b));
                        }
                        if (phase) {
                            for (auto e : npf_select_expected(v, seen)) excluded += !allowed(e);
                            for (uint32_t e = 0; e < seen; ++e) if (!allowed(e)) v[e] = 0xff800000u;
                        }
                    }
                    const auto want = npf_select_expected(v, seen);
                    const auto *line = picks.data() + row * record;
                    uint32_t count;
                    std::memcpy(&count, line, sizeof(count));
                    if (count != want.size() || std::memcmp(line + 64u, want.data(), want.size() * 4u))
                        throw std::runtime_error("npf masked key mismatch at phase " + std::to_string(phase) + " row " + std::to_string(row));
                }
            }
            std::printf("npf mask phase %u: %u rows exact, %.2f cycles/row-key\n", phase, rows, double(cycles[0]) / cycles[8]);
        }
        if (!excluded) throw std::runtime_error("npf mask positive control did not exclude any upper key");
        std::printf("npf mask: %u unrestricted upper keys excluded\n", excluded);
        return;
    }
    const double keys_scanned = cycles[8],
                 floor = double(TT_NPF_SCAN_SPANS) *
                         (TT_DSV41_INDEX_CHUNKS * TT_DSV41_SCAN_FACES * TT_DSV41_SCAN_PAIRS / 8u +
                          TT_DSV41_SCAN_FACES * TT_DSV41_SCAN_PAIRS / 8u) /
                         (quad * group_keys);
    const auto a_key = [&](uint32_t part) { return double(cycles[part]) / keys_scanned; };
    std::printf("npf scan and select, %u rows of 4 prompts on one tile, eight of them seeing %u entries, %u windows: a "
                "row-key %.2f cycles (%.0f%% of its MVMULs' %.2f), a row of %u entries %.1f us at %.0f MHz; of a "
                "row-key the scans %.2f, the floors %.2f, the filters %.2f and the cuts %.2f, its reads %.2f and "
                "writes %.2f; every row's selection bit-exact\n",
                rows, entries, cycles[9], a_key(0u), 100.0 * floor / a_key(0u), floor, entries,
                a_key(0u) * entries / mhz, mhz, a_key(3u), a_key(4u), a_key(5u), a_key(6u), a_key(2u), a_key(7u));
}

// A token's layer 0 inputs (TT_NPF_EMBED_BYTES) from the tokens' table's record of them `once`
// (TT_NPF_EMBED_ONCE_BYTES), as a rows-in tile lays them: a chunk's values on each of its streams, then the
// record's last line and x.
static std::vector<uint8_t> npf_embed_whole(const uint8_t *once) {
    constexpr uint32_t chunk = TT_DSV41_MHC_COLS * 2u, wide = TT_DSV41_MHC_STREAMS * chunk;
    constexpr uint32_t values = TT_NPF_STREAMS_VALUES_BYTES;
    std::vector<uint8_t> inputs(TT_NPF_EMBED_BYTES);
    for (uint32_t at = 0; at < values; at += chunk) {
        std::memcpy(inputs.data() + at, once + at / wide * chunk, chunk);
    }
    std::memcpy(inputs.data() + values, once + values / wide * chunk, TT_NPF_EMBED_BYTES - values);
    return inputs;
}
// The tokens' table's record of a token's layer 0 inputs `inputs`, whose streams are one stream's values.
static std::vector<uint8_t> npf_embed_once(const std::vector<uint8_t> &inputs) {
    constexpr uint32_t chunk = TT_DSV41_MHC_COLS * 2u, wide = TT_DSV41_MHC_STREAMS * chunk;
    if (inputs.size() != TT_NPF_EMBED_BYTES) {
        throw std::runtime_error("npf: a token's layer 0 inputs are not their " + std::to_string(TT_NPF_EMBED_BYTES) +
                                 " bytes");
    }
    std::vector<uint8_t> once;
    for (uint32_t at = 0; at < TT_NPF_STREAMS_VALUES_BYTES; at += wide) {
        once.insert(once.end(), inputs.begin() + at, inputs.begin() + at + chunk);
    }
    once.insert(once.end(), inputs.begin() + TT_NPF_STREAMS_VALUES_BYTES, inputs.end());
    if (npf_embed_whole(once.data()) != inputs) {
        throw std::runtime_error("npf: a token's layer 0 streams are not one stream's values on every stream");
    }
    return once;
}

struct NpfEmbedPlace {
    uint32_t stores, go, cycles, work;
};
static NpfEmbedPlace npf_embed_place() {
    NpfEmbedPlace at{};
    at.stores = TT_EP32_INPUT_ADDR;
    at.go = at.stores + TT_NPF_STORE_PLACES * uint32_t(sizeof(TtNpfStores));
    at.cycles = at.go + 2u * uint32_t(sizeof(TtNpfGo));
    at.work = at.cycles + 64u;
    if (at.work + npf_embed_work_bytes > TT_EP32_OUTPUT_END) {
        throw std::runtime_error("npf: an embed tile's operands pass the end of L1");
    }
    return at;
}

// A rows-in tile's rows start at a line of the pass's ids (TtNpfEmbedJob).
constexpr uint32_t npf_embed_grain = 16u;
// Loads the held tile `worker` as layer 0's rows in with its stores and returns its job: the pass's `rows` rows
// from `first`, their ids below `tokens`, the tokens' table where the bench keeps it.
static TtNpfEmbedJob npf_embed_load(TtSimApi &api, size_t chip, const TensixWorker &worker,
                                    const std::array<TtNpfStores, TT_NPF_STORE_PLACES> &stores, uint32_t first,
                                    uint32_t rows, uint32_t tokens, uint32_t passes = 0u, uint32_t done_coord = 0u,
                                    uint32_t done_addr = 0u) {
    const NpfEmbedPlace at = npf_embed_place();
    if (rows == 0u || rows > TT_NPF_EMBED_MAX_ROWS || rows % TT_NPF_EMBED_BATCH || first % npf_embed_grain) {
        throw std::runtime_error("npf: a rows-in tile's " + std::to_string(rows) + " rows from " +
                                 std::to_string(first) + " are not whole batches from a line of ids");
    }
    const TtNpfGo lines[2] = {};
    npf_l1_write(api, chip, worker.coord, at.stores, stores.data(), sizeof(stores));
    npf_l1_write(api, chip, worker.coord, at.go, lines, sizeof(lines));
    return {ep32_nonce(),
            0,
            TT_EP32_KIND_NPF_EMBED,
            first,
            rows,
            at.stores,
            npf_bench.embed.addr,
            tokens,
            at.work,
            at.cycles,
            passes,
            passes ? at.go : 0u,
            done_coord,
            done_addr};
}

// Loads the held tile `worker` as the head of a table chain with its stores and returns its job: the pass's `rows`
// rows, the token map where the bench keeps it. Its operands are where a rows-in tile has its own.
static TtNpfHeadJob npf_head_load(TtSimApi &api, size_t chip, const TensixWorker &worker,
                                  const std::array<TtNpfStores, TT_NPF_STORE_PLACES> &stores, uint32_t rows,
                                  uint32_t passes, uint32_t done_coord, uint32_t done_addr) {
    const NpfEmbedPlace at = npf_embed_place();
    if (at.work + npf_head_work_bytes > TT_EP32_OUTPUT_END) {
        throw std::runtime_error("npf: a head tile's operands pass the end of L1");
    }
    const TtNpfGo lines[2] = {};
    npf_l1_write(api, chip, worker.coord, at.stores, stores.data(), sizeof(stores));
    npf_l1_write(api, chip, worker.coord, at.go, lines, sizeof(lines));
    return {ep32_nonce(),   0,         TT_EP32_KIND_NPF_HEAD,
            rows,           at.stores, npf_table_map_addr,
            TT_DSV41_VOCAB, at.work,   at.cycles,
            passes,         at.go,     done_coord,
            done_addr};
}

// Rows in at layer 0 (TtNpfEmbedJob) on one tile: `rows` rows of random token ids over a random table of a small
// vocabulary, a host row among every 37. Every token row's streams and x in the pass's stores against the table,
// every host row's as the host left them, and a row's cycles against the bytes it moves.
void npf_embed_bench(TtSimApi &api, size_t chip, uint32_t rows) {
    constexpr uint32_t vocab = 512u, record = TT_NPF_EMBED_ONCE_BYTES, streams = TT_NPF_STREAMS_BYTES;
    static_assert(vocab / 8u * record <= npf_bench_whole.embed.span &&
                  TT_NPF_EMBED_MAX_ROWS * 4u <= npf_bench_whole.tokens.span);
    const TensixWorker worker = npf_bench_workers(api, chip).front();
    const NpfEmbedPlace at = npf_embed_place();
    std::mt19937 random(8787u);
    const auto bytes = [&](size_t n) {
        std::vector<uint8_t> v(n);
        std::generate(v.begin(), v.end(), [&] { return uint8_t(random()); });
        return v;
    };
    const std::vector<uint8_t> table = bytes(size_t(vocab) * record);
    const std::vector<uint8_t> streams_before = bytes(size_t(rows) * streams),
                               x_before = bytes(size_t(rows) * TT_NPF_ROW_BYTES);
    std::vector<uint32_t> ids(rows);
    for (uint32_t r = 0; r < rows; ++r) {
        ids[r] = r % 37u == 5u ? TT_NPF_TOKEN_HOST : random() % vocab;
    }
    npf_write_records(api, chip, npf_bench.embed.addr, table, record);
    npf_write_records(api, chip, npf_bench.streams.addr, streams_before, streams);
    npf_write_records(api, chip, npf_bench.x.addr, x_before, TT_NPF_ROW_BYTES);
    write_tile_bytes(api, chip, dram_endpoint(0u, 1u).coord, npf_bench.tokens.addr, ids.data(), ids.size() * 4u);
    hold_ep32_worker(api, chip, worker.coord);
    const double mhz = tile_clock_mhz(api, chip, worker.coord);
    const TtNpfEmbedJob job =
        npf_embed_load(api, chip, worker, npf_bench_store_table(worker, TT_NPF_UNIT_ROWS), 0u, rows, vocab);
    load_ep32_job(api, chip, worker.coord, job);
    (void)npf_run_tiles(api, chip, {worker.coord}, {job.nonce}, mhz, std::chrono::seconds(20), [] {});
    std::array<uint32_t, 4> cycles;
    read_tile_bytes(api, chip, worker.coord, at.cycles, cycles.data(), sizeof(cycles));
    const std::vector<uint8_t> got_streams = npf_read_records(api, chip, npf_bench.streams.addr, rows, streams);
    const std::vector<uint8_t> got_x = npf_read_records(api, chip, npf_bench.x.addr, rows, TT_NPF_ROW_BYTES);
    uint32_t bad = 0, hosts = 0;
    for (uint32_t r = 0; r < rows; ++r) {
        const bool host = ids[r] == TT_NPF_TOKEN_HOST;
        const std::vector<uint8_t> of_token =
            host ? std::vector<uint8_t>() : npf_embed_whole(table.data() + size_t(ids[r]) * record);
        const uint8_t *want_streams = host ? streams_before.data() + size_t(r) * streams : of_token.data();
        const uint8_t *want_x = host ? x_before.data() + size_t(r) * TT_NPF_ROW_BYTES : want_streams + streams;
        hosts += host;
        bad += std::memcmp(got_streams.data() + size_t(r) * streams, want_streams, streams) != 0 ||
               std::memcmp(got_x.data() + size_t(r) * TT_NPF_ROW_BYTES, want_x, TT_NPF_ROW_BYTES) != 0;
    }
    if (bad) {
        throw std::runtime_error("npf embed: " + std::to_string(bad) + " of " + std::to_string(rows) +
                                 " rows differ from their tokens' or the host's");
    }
    const double row = double(cycles[0]) / (rows - hosts);
    std::printf("npf embed, %u rows on one tile, %u of them host rows: a token row %.0f cycles (%.2f us at %.0f MHz), "
                "%.0f rows/s; %.1f KB in and out a row, %.1f GB/s through the tile; waiting for reads %.0f and for "
                "writes %.0f a row; every row's streams and x bit-exact\n",
                rows, hosts, row, row / mhz, mhz, mhz * 1e6 / row, record / 1e3, 2.0 * record / (row / mhz) / 1e3,
                double(cycles[2]) / (rows - hosts), double(cycles[3]) / (rows - hosts));
}

// A link tile's operands, its gos and cycles where a rows-in tile has its own (npf_embed_place): a layer's rows
// come in by either.
struct NpfLinkPlace {
    uint32_t stores, go, cycles, line, work;
};
static NpfLinkPlace npf_link_place() {
    NpfLinkPlace at{};
    at.stores = TT_EP32_INPUT_ADDR;
    at.go = at.stores + TT_NPF_STORE_PLACES * uint32_t(sizeof(TtNpfStores));
    at.cycles = at.go + 2u * uint32_t(sizeof(TtNpfGo));
    at.line = at.cycles + 64u;
    at.work = at.line + 64u;
    if (at.work + npf_link_work_bytes > TT_EP32_OUTPUT_END) {
        throw std::runtime_error("npf: a link tile's operands pass the end of L1");
    }
    return at;
}

// Loads the held tile `worker` as a link's sender or lander (`kind`) of `rows` rows a pass with its stores, and
// returns its job: its pump the ETH tile `eth` of `end`, the pump's run `nonce` and its sender's tags from `tx_tag`.
static TtNpfLinkJob npf_link_load(TtSimApi &api, const TensixWorker &worker, uint32_t kind,
                                  const std::array<TtNpfStores, TT_NPF_STORE_PLACES> &stores, uint32_t rows,
                                  bool selected, uint32_t entries, uint32_t record, const EthEnd &end,
                                  const TensixWorker &eth, uint32_t tx_tag, uint32_t slots, uint32_t nonce,
                                  uint32_t passes = 0u, uint32_t done_coord = 0u, uint32_t done_addr = 0u,
                                  bool header = false, bool embeds = false, uint32_t scan = TT_NPF_LINK_SCAN_NONE,
                                  uint32_t shift = 0u) {
    const NpfLinkPlace at = npf_link_place();
    const TtNpfGo lines[4] = {};
    write_tile_bytes(api, end.chip, worker.coord, at.stores, stores.data(), sizeof(stores));
    write_tile_bytes(api, end.chip, worker.coord, at.go, lines, sizeof(lines));
    return {ep32_nonce(),
            0,
            kind,
            rows,
            at.stores,
            selected,
            eth_coord(end.channel),
            nearer_noc(worker, eth),
            tx_tag,
            slots,
            at.line,
            nonce,
            at.work,
            at.cycles,
            passes,
            passes ? at.go : 0u,
            done_coord,
            done_addr,
            entries,
            record,
            header,
            embeds ? TT_NPF_TABLE_EMBED_ADDR : 0u,
            embeds ? TT_DSV41_VOCAB : 0u,
            scan,
            shift};
}

// A pass's rows from chip `chip` to a neighbour over one of their links (TtNpfLinkJob): `rows` rows' random
// streams, x and selections in the first chip's DRAM, a sender tile there, the tree's pump on both ends of the
// link and a lander tile on the neighbour. Every row's bytes in the neighbour's stores against the first chip's,
// and a row's time against the link's rate.
void npf_rows_bench(TtSimApi &api, const EthPorts &ports, double mhz, size_t chip, uint32_t rows) {
    constexpr uint32_t slots = 16u, pieces = TT_NPF_LINK_PIECES;
    const size_t peer = eth_neighbours(ports, chip).at(0);
    const EthEnd from{chip, eth_lane_channels(ports, chip, peer)[0]};
    const EthEnd to{peer, ports[chip][from.channel].remote_channel};
    const std::vector<EthEnd> ends = {from, to};
    const NpfLinkPlace at = npf_link_place();
    const TensixWorker eths[2] = {eth_tile(api, from.chip, from.channel), eth_tile(api, to.chip, to.channel)};
    TensixWorker tiles[2];
    for (size_t i = 0; i < 2u; ++i) {
        const std::vector<TensixWorker> workers = npf_bench_workers(api, ends[i].chip);
        std::vector<bool> taken(workers.size());
        tiles[i] = take_worker_near(workers, taken, eths[i].x);
        hold_ep32_worker(api, ends[i].chip, tiles[i].coord);
    }
    std::mt19937 random(8989u);
    const auto bytes = [&](size_t n) {
        std::vector<uint8_t> v(n);
        std::generate(v.begin(), v.end(), [&] { return uint8_t(random()); });
        return v;
    };
    const struct {
        uint32_t addr, bytes;
    } stores[3] = {{npf_bench.streams.addr, TT_NPF_STREAMS_BYTES},
                   {npf_bench.x.addr, TT_NPF_ROW_BYTES},
                   {npf_bench.selections.addr, TT_NPF_SELECTION_BYTES}};
    std::vector<uint8_t> sent[3];
    for (size_t s = 0; s < 3u; ++s) {
        sent[s] = bytes(size_t(rows) * stores[s].bytes);
        npf_write_records(api, from.chip, stores[s].addr, sent[s], stores[s].bytes);
    }
    const uint32_t nonce = ep32_nonce();
    TtPumpConfig configs[2] = {
        pump_config(ports, from, nonce, slots, TT_NPF_LINK_PAYLOAD, {{tiles[0].coord, at.line}}, tiles[0].coord),
        pump_config(ports, to, nonce, slots, TT_NPF_LINK_PAYLOAD, {}, tiles[1].coord)};
    // Nothing comes back over the link: the sender's pump has no landings to count to its tile.
    configs[0].hub_addr = at.line + 32u;
    configs[1].hub_addr = at.line;
    if (configs[0].slot_bytes != TT_NPF_LINK_SLOT_BYTES ||
        configs[0].piece_bytes != TT_NPF_LINK_PAYLOAD + TT_NPF_LINK_TAIL_BYTES) {
        throw std::runtime_error("npf rows: the pump's slots are not the link's");
    }
    const uint32_t kinds[2] = {TT_EP32_KIND_NPF_SEND, TT_EP32_KIND_NPF_LAND};
    TtNpfLinkJob jobs[2];
    for (size_t i = 0; i < 2u; ++i) {
        jobs[i] = npf_link_load(api, tiles[i], kinds[i], npf_bench_store_table(tiles[i], TT_NPF_UNIT_ROWS), rows, true,
                                0u, TT_NPF_LINK_RECORD_NONE, ends[i], eths[i], configs[0].tx_tag, slots, nonce);
        load_ep32_job(api, ends[i].chip, tiles[i].coord, jobs[i]);
        load_erisc1(api, ends[i], erisc_pump_program, uint32_t(sizeof(erisc_pump_program)), &configs[i],
                    sizeof(configs[i]));
    }
    release_eth_ends(api, ends);
    const auto begin = std::chrono::steady_clock::now() + std::chrono::milliseconds(100);
    (void)start_eth_ends(api, ends, ports.size(), mhz, begin, TT_ETH_CONFIG_ADDR + offsetof(TtPumpConfig, start));
    for (size_t i : {size_t(1), size_t(0)}) {
        start_ep32_jobs(api, ends[i].chip, {tiles[i].coord},
                        wall_clock_at(api, ends[i].chip, tiles[i].coord, mhz, begin));
    }
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    for (size_t i = 0; i < 2u; ++i) {
        (void)finish_ep32_job(api, ends[i].chip, tiles[i].coord, jobs[i].nonce, deadline, "npf rows");
    }
    // The pumps end once the sender's claims are sent and credited: its count, then the stops.
    const std::array<uint32_t, 4> claimed{rows * pieces, 0u, 0u, 0u}, stop{nonce, 0u, 0u, 0u};
    write_tile_bytes(api, from.chip, eth_coord(from.channel), TT_PUMP_CLAIM_ADDR, claimed.data(), sizeof(claimed));
    TtPumpResult results[2] = {};
    for (size_t i = 0; i < 2u; ++i) {
        write_tile_bytes(api, ends[i].chip, eth_coord(ends[i].channel), TT_PUMP_STOP_ADDR, stop.data(), sizeof(stop));
    }
    for (size_t i = 0; i < 2u; ++i) {
        if (!poll_result(api, ends[i].chip, eth_coord(ends[i].channel), TT_ETH_RESULT_ADDR, nonce, results[i],
                         deadline)) {
            throw std::runtime_error("npf rows: " + eth_end_name(ends[i]) + "'s pump did not end: sent " +
                                     std::to_string(results[i].sent) + ", credit " + std::to_string(results[i].credit) +
                                     ", landed " + std::to_string(results[i].landed));
        }
    }
    hold_eth_ends(api, ends);
    uint32_t bad = 0;
    for (size_t s = 0; s < 3u; ++s) {
        const std::vector<uint8_t> got = npf_read_records(api, to.chip, stores[s].addr, rows, stores[s].bytes);
        for (uint32_t r = 0; r < rows; ++r) {
            bad += std::memcmp(got.data() + size_t(r) * stores[s].bytes, sent[s].data() + size_t(r) * stores[s].bytes,
                               stores[s].bytes) != 0;
        }
    }
    if (bad) {
        throw std::runtime_error("npf rows: " + std::to_string(bad) + " of " + std::to_string(3u * rows) +
                                 " records on chip " + std::to_string(to.chip) + " differ from chip " +
                                 std::to_string(from.chip) + "'s");
    }
    std::array<uint32_t, 5> cycles[2];
    for (size_t i = 0; i < 2u; ++i) {
        read_tile_bytes(api, ends[i].chip, tiles[i].coord, at.cycles, cycles[i].data(), sizeof(cycles[i]));
    }
    const double row = double(cycles[1][0]) / rows, wire = double(pieces) * configs[0].piece_bytes;
    const double stream_us = double(results[1].last - results[1].first) / mhz;
    std::printf("npf rows, %u rows from chip %zu to chip %zu over one link, %u pieces a row: a row %.0f cycles at "
                "the lander (%.2f us at %.0f MHz), %.0f rows/s, %.1f GB/s on the link (%.1f by the pump's first and "
                "last piece in); the sender %.0f cycles a row, waiting for reads %.0f, writes %.0f and credit %.0f; "
                "the lander waiting for reads %.0f, writes %.0f and pieces %.0f; every row's streams, x and "
                "selection bit-exact\n",
                rows, from.chip, to.chip, pieces, row, row / mhz, mhz, mhz * 1e6 / row, wire / (row / mhz) / 1e3,
                wire * rows / stream_us / 1e3, double(cycles[0][0]) / rows, double(cycles[0][2]) / rows,
                double(cycles[0][3]) / rows, double(cycles[0][4]) / rows, double(cycles[1][2]) / rows,
                double(cycles[1][3]) / rows, double(cycles[1][4]) / rows);
}

struct NpfDensePlace {
    uint32_t stores, counts, go, cycles, work;
};
static NpfDensePlace npf_dense_place(uint32_t work_bytes) {
    NpfDensePlace at{};
    at.stores = TT_EP32_INPUT_ADDR;
    at.counts = at.stores + TT_NPF_STORE_PLACES * uint32_t(sizeof(TtNpfStores));
    at.go = at.counts + 2u * uint32_t(sizeof(TtNpfUnitCounts));
    at.cycles = at.go + 2u * uint32_t(sizeof(TtNpfGo));
    at.work = at.cycles + 64u;
    if (at.work + work_bytes > TT_EP32_OUTPUT_END) {
        throw std::runtime_error("npf: a dense tile's operands pass the end of L1");
    }
    return at;
}

// Loads the held tile `worker` as a wo_a or a wo_b tile (`kind`) with its stores and returns its job: the pass's
// `rows` rows from `first`, its banks from `weights` of the endpoint `dram` or, with `from`, from the tile of its
// kind there, and on to the one at `to` (0 for none). With `parts` it takes that many of a unit's parts from `part`
// (TtNpfDenseJob), whose banks follow the parts' before them in the unit's at `weights`. With `blocks` Engram's wkv
// tile takes its rows' x from their home's blocks there.
static TtNpfDenseJob npf_dense_load(TtSimApi &api, size_t chip, const TensixWorker &worker, uint32_t kind,
                                    const std::array<TtNpfStores, TT_NPF_STORE_PLACES> &stores, uint32_t first,
                                    uint32_t rows, uint32_t dram, uint32_t weights, uint32_t from = 0u,
                                    uint32_t to = 0u, uint32_t passes = 0u, uint32_t done_coord = 0u,
                                    uint32_t done_addr = 0u, uint32_t lane = 0u, uint32_t lanes = 1u,
                                    uint32_t part = 0u, uint32_t parts = 0u, uint32_t blocks = 0u) {
    // The banks of what `part` counts: an x section of wo_a's outputs, a job of wo_b's or of Engram's wkv.
    const uint32_t part_banks = kind == TT_EP32_KIND_NPF_OA
                                    ? TT_DSV41_WO_A_JOBS / TT_NPF_OA_GROUP_SECTIONS * TT_NPF_OA_JOB_BANKS
                                : kind == TT_EP32_KIND_NPF_WKV ? TT_NPF_WKV_JOB_BANKS
                                                               : TT_NPF_OB_JOB_BANKS;
    npf_banks_fit(passes, rows,
                  kind == TT_EP32_KIND_NPF_OA    ? TT_NPF_OA_UNIT_BANKS
                  : kind == TT_EP32_KIND_NPF_WKV ? TT_NPF_WKV_UNIT_BANKS
                                                 : TT_NPF_OB_UNIT_BANKS);
    const NpfDensePlace at = npf_dense_place(kind == TT_EP32_KIND_NPF_OA    ? npf_oa_work_bytes
                                             : kind == TT_EP32_KIND_NPF_WKV ? npf_wkv_work_bytes
                                                                            : npf_ob_work_bytes);
    const TtNpfUnitCounts counts[2] = {};
    const TtNpfGo lines[2] = {};
    npf_l1_write(api, chip, worker.coord, at.stores, stores.data(), sizeof(stores));
    npf_l1_write(api, chip, worker.coord, at.counts, counts, sizeof(counts));
    npf_l1_write(api, chip, worker.coord, at.go, lines, sizeof(lines));
    const uint32_t chain = (from ? TT_NPF_UNIT_FED : 0u) | (to ? TT_NPF_UNIT_FEEDS : 0u);
    return {ep32_nonce(), 0,
            kind,         first,
            rows,         at.stores,
            dram,         weights + part * part_banks * TT_NPF_DENSE_BANK_BYTES,
            at.counts,    chain,
            from,         at.counts,
            to,           at.counts,
            at.work,      at.cycles,
            passes,       passes ? at.go : 0u,
            done_coord,   done_addr,
            lane,         lanes,
            part,         parts,
            blocks};
}

// `banks` banks of TT_NPF_DENSE_BANK_BYTES of random BFP8 weights in sections of `section` K chunks of the column
// jobs' tiles, each its exponents from 118 to 126 and then its datums.
static std::vector<uint8_t> npf_random_banks(std::mt19937 &random, uint32_t banks, uint32_t section) {
    const uint32_t bytes = dsv41_shared_w_section_bytes(section);
    const uint32_t exps = section * TT_DSV41_SHARED_TILES * TT_MVMUL_BFP8_TILE_EXP_BYTES;
    std::vector<uint8_t> w(size_t(banks) * TT_NPF_DENSE_BANK_BYTES);
    for (size_t i = 0; i < w.size(); ++i) {
        const uint8_t datum = uint8_t(random());
        w[i] = i % bytes < exps ? uint8_t(118u + random() % 9u) : datum == 0x80u ? 0u : datum;
    }
    return w;
}

// The o units' column jobs' weights as the proxies take them: wo_a's, a group's jobs in turn, and wo_b's.
struct NpfOSrcA {
    std::vector<Dsv41SrcA> a, b;
};
static NpfOSrcA npf_o_srca(const std::vector<uint8_t> &w_a, const std::vector<uint8_t> &w_b) {
    constexpr uint32_t b_section = TT_DSV41_WO_B_SECTION_CHUNKS;
    NpfOSrcA srca{std::vector<Dsv41SrcA>(TT_NPF_OA_GROUPS * TT_DSV41_WO_A_JOBS),
                  std::vector<Dsv41SrcA>(TT_NPF_OB_JOBS)};
    host_parallel(srca.a.size(), [&](size_t j) {
        srca.a[j] = dsv41_shared_srca(w_a.data() + j * TT_NPF_OA_JOB_BANKS * TT_NPF_DENSE_BANK_BYTES,
                                      TT_NPF_OA_JOB_BANKS, TT_NPF_Q_FRONT_SECTION_CHUNKS);
    });
    host_parallel(srca.b.size(), [&](size_t j) {
        srca.b[j] = dsv41_shared_srca(w_b.data() + j * TT_NPF_OB_JOB_BANKS * TT_NPF_DENSE_BANK_BYTES,
                                      TT_DSV41_WO_B_K_TILES / b_section, b_section);
    });
    return srca;
}

// What the o units make of a row's o (TT_NPF_O_BYTES) by the tree's proxy of their column jobs: wo_a's outputs as
// BFP8 chunks (their exponents, then their datums), and y's BF16 values.
struct NpfORow {
    std::vector<uint8_t> oa;
    std::vector<uint16_t> y;
};
static NpfORow npf_o_row_expected(const NpfOSrcA &srca, const uint8_t *o) {
    constexpr uint32_t tiles = TT_DSV41_SHARED_TILES, a_k = TT_DSV41_WO_A_K_TILES, b_k = TT_DSV41_WO_B_K_TILES;
    constexpr uint32_t a_jobs = TT_DSV41_WO_A_JOBS;
    static_assert(TT_NPF_OA_GROUPS * a_jobs * tiles == b_k && a_k * 17u == TT_NPF_O_GROUP_BYTES);
    const auto all = [](uint32_t c) { return c; };
    NpfORow row{std::vector<uint8_t>(b_k * 17u), std::vector<uint16_t>(TT_NPF_OB_JOBS * tiles * 16u)};
    std::vector<uint16_t> x_a(a_k * 16u), x_b(b_k * 16u);
    for (uint32_t n = 0; n < TT_NPF_OA_GROUPS * a_jobs; ++n) {
        const uint8_t *group = o + n / a_jobs * TT_NPF_O_GROUP_BYTES;
        for (uint32_t i = 0; i < a_k * 16u; ++i) {
            x_a[i] = dsv41_bfp8_value(group[i / 16u], group[a_k + i]);
        }
        const auto words = dsv41_shared_words_expected(srca.a[n], a_k, x_a.data(), all);
        for (uint32_t t = 0; t < tiles; ++t) {
            const std::array<uint16_t, 16> bf16 = dsv41_dst_bf16_row(words.data() + t * 16u);
            const uint32_t c = n * tiles + t;
            uint8_t *datums = row.oa.data() + b_k + c * 16u;
            dsv41_bfp8_pack16(bf16.data(), row.oa.data() + c, datums);
            std::transform(datums, datums + 16u, x_b.begin() + c * 16u,
                           [&](uint8_t datum) { return dsv41_bfp8_value(row.oa[c], datum); });
        }
    }
    for (uint32_t n = 0; n < TT_NPF_OB_JOBS; ++n) {
        const auto words = dsv41_shared_words_expected(srca.b[n], b_k, x_b.data(), all);
        for (uint32_t t = 0; t < tiles; ++t) {
            const std::array<uint16_t, 16> bf16 = dsv41_dst_bf16_row(words.data() + t * 16u);
            std::copy(bf16.begin(), bf16.end(), row.y.begin() + (n * tiles + t) * 16u);
        }
    }
    return row;
}

// What a tile takes of a unit in parts (TtNpfDenseJob's part): half a head group's x sections of wo_a's outputs, and
// wo_b's jobs a part of a row's y (TT_NPF_Y_PART_BYTES). A wo_b tile reads its unit's whole x whatever its part,
// so at a batch a part (20 parts a unit) the turn waits on the DRAM for the x and is longer than at these 10.
constexpr uint32_t npf_oa_part_sections = TT_NPF_OA_GROUP_SECTIONS / 2u;
constexpr uint32_t npf_oa_parts = TT_NPF_OA_GROUPS * TT_NPF_OA_GROUP_SECTIONS / npf_oa_part_sections;
constexpr uint32_t npf_ob_part_jobs = TT_NPF_Y_PART_BYTES / (TT_DSV41_SHARED_TILES * TT_MVMUL_TILE_DIM * 2u);
static_assert(TT_NPF_OB_JOBS % npf_ob_part_jobs == 0u && TT_NPF_OA_GROUP_SECTIONS % 2u == 0u);

// wo_a and then wo_b in parts over the chip's tiles (TtNpfDenseJob's part), a stage a launch: each of `units` units'
// head groups a tile, then each part of its rows' y a tile, every tile its own stream of its part's banks, the
// tiles' over the channels' read endpoints in turn (the banks `w_a` and `w_b` in every channel). The rows' o and the
// stores are the bench's; the rows' y, cleared first, against `y`, a tile's whole units'. A stage's time is its slowest
// tile's.
static void npf_o_parts(TtSimApi &api, size_t chip, const std::vector<TensixWorker> &workers,
                        const std::vector<uint8_t> &w_a, const std::vector<uint8_t> &w_b, const std::vector<uint8_t> &y,
                        uint32_t units, double mhz) {
    constexpr uint32_t rows = TT_NPF_UNIT_ROWS, channels = TT_BH_DRAM_CHANNELS;
    const uint32_t kinds[2] = {TT_EP32_KIND_NPF_OA, TT_EP32_KIND_NPF_OB};
    const uint32_t weights[2] = {npf_bench.oa_weights.addr, npf_bench.ob_weights.addr};
    const std::vector<uint8_t> *banks[2] = {&w_a, &w_b};
    // A stage's parts of a unit, and what a tile takes of the job's part count.
    const uint32_t stage_parts[2] = {npf_oa_parts, TT_NPF_OB_JOBS / npf_ob_part_jobs};
    const uint32_t grain[2] = {npf_oa_part_sections, npf_ob_part_jobs};
    if (workers.size() < units * std::max(stage_parts[0], stage_parts[1])) {
        throw std::runtime_error("npf o: a tile a part of every unit, more than the chip's workers");
    }
    for (uint32_t i = 0; i < 2u * channels; ++i) {
        write_tile_bytes(api, chip, dram_endpoint(i % channels, 1u).coord, weights[i / channels],
                         banks[i / channels]->data(), banks[i / channels]->size());
    }
    npf_write_oa(api, chip, npf_bench.oa.addr, std::vector<uint8_t>(size_t(units) * TT_NPF_OA_BYTES));
    npf_write_records(api, chip, npf_bench.sums.addr, std::vector<uint8_t>(y.size()), TT_NPF_ROW_OUT_BYTES);
    std::array<uint32_t, 7> slowest[2] = {};
    for (uint32_t s = 0; s < 2u; ++s) {
        std::vector<uint32_t> coords, nonces;
        uint32_t cycles_addr = 0;
        for (uint32_t t = 0; t < units * stage_parts[s]; ++t) {
            const TensixWorker &worker = workers[t];
            const uint32_t part = t % stage_parts[s];
            hold_ep32_worker(api, chip, worker.coord);
            const TtNpfDenseJob job =
                npf_dense_load(api, chip, worker, kinds[s], npf_bench_store_table(worker, rows),
                               t / stage_parts[s] * rows, rows, npf_read_coord(t % channels, 1u + t / channels % 2u),
                               weights[s], 0u, 0u, 0u, 0u, 0u, 0u, 1u, part * grain[s], grain[s]);
            load_ep32_job(api, chip, worker.coord, job);
            coords.push_back(worker.coord);
            nonces.push_back(job.nonce);
            cycles_addr = job.cycles_addr;
        }
        (void)npf_run_tiles(api, chip, coords, nonces, mhz, std::chrono::seconds(5), [] {});
        for (uint32_t coord : coords) {
            std::array<uint32_t, 7> cycles;
            read_tile_bytes(api, chip, coord, cycles_addr, cycles.data(), sizeof(cycles));
            slowest[s] = cycles[0] > slowest[s][0] ? cycles : slowest[s];
        }
    }
    if (npf_read_records(api, chip, npf_bench.sums.addr, units * rows, TT_NPF_ROW_OUT_BYTES) != y) {
        throw std::runtime_error("npf o: the parts' y differs from a tile's whole units'");
    }
    const auto us = [&](uint32_t s, uint32_t word) { return double(slowest[s][word]) / mhz; };
    std::printf(
        "npf o parts, %u units of %u rows, a stage a launch: wo_a half a head group a tile, %u tiles, its slowest "
        "%.1f us (gathers %.1f, matmuls %.1f, outputs %.1f, waiting for banks %.1f); wo_b a part of y a tile, "
        "%u tiles, its slowest %.1f us (gathers %.1f, matmuls %.1f, outputs %.1f, waiting for banks %.1f); "
        "every row's y bit-exact\n",
        units, rows, units * stage_parts[0], us(0u, 0u), us(0u, 2u), us(0u, 3u), us(0u, 4u), us(0u, 1u),
        units * stage_parts[1], us(1u, 0u), us(1u, 2u), us(1u, 3u), us(1u, 4u), us(1u, 1u));
    // Both stages as the same tiles' programs under a pacer tile, a stage a turn, `laps` laps of them: a tile's
    // wo_a part where it has one, then its wo_b part.
    constexpr uint32_t laps = 2u, turns = 2u;
    const uint32_t tiles = units * std::max(stage_parts[0], stage_parts[1]);
    if (workers.size() <= tiles) {
        throw std::runtime_error("npf o: no tile left for the pacer");
    }
    const TensixWorker &pacer = workers[tiles];
    NpfPrograms programs(npf_bench.programs.addr, tiles);
    for (uint32_t n = 0; n < laps * turns * tiles; ++n) {
        const uint32_t t = n / (laps * turns), s = n % turns, part = t % stage_parts[s];
        if (t >= units * stage_parts[s]) {
            programs.idle(t, s + 1u);
            continue;
        }
        programs.add(t, s + 1u, 0u, [&] {
            return npf_dense_load(api, chip, workers[t], kinds[s], npf_bench_store_table(workers[t], rows),
                                  t / stage_parts[s] * rows, rows, npf_read_coord(t % channels, 1u + t / channels % 2u),
                                  weights[s], 0u, 0u, 0u, 0u, 0u, 0u, 1u, part * grain[s], grain[s]);
        });
    }
    programs.write(api, chip);
    npf_write_oa(api, chip, npf_bench.oa.addr, std::vector<uint8_t>(size_t(units) * TT_NPF_OA_BYTES));
    npf_write_records(api, chip, npf_bench.sums.addr, std::vector<uint8_t>(y.size()), TT_NPF_ROW_OUT_BYTES);
    std::vector<uint32_t> coords, nonces;
    for (uint32_t t = 0; t < tiles; ++t) {
        hold_ep32_worker(api, chip, workers[t].coord);
        coords.push_back(workers[t].coord);
        nonces.push_back(npf_program_load(api, chip, workers[t], programs, t, laps, turns, pacer));
    }
    hold_ep32_worker(api, chip, pacer.coord);
    const TtNpfPacerJob pace = npf_pacer_load(api, chip, pacer, coords, turns, laps);
    load_ep32_job(api, chip, pacer.coord, pace);
    coords.push_back(pacer.coord);
    nonces.push_back(pace.nonce);
    (void)npf_wait_programs(api, chip, coords, nonces, npf_start_tiles(api, chip, coords, mhz),
                            std::chrono::seconds(5));
    if (npf_read_records(api, chip, npf_bench.sums.addr, units * rows, TT_NPF_ROW_OUT_BYTES) != y) {
        throw std::runtime_error("npf o: the programs' y differs from a tile's whole units'");
    }
    std::array<NpfTurnTime, turns> times;
    read_tile_bytes(api, chip, pacer.coord, pace.times_addr, times.data(), sizeof(times));
    const auto turn_us = [&](uint32_t cycles) { return double(cycles) / mhz; };
    std::printf("npf o programs, %u tiles under a pacer tile, wo_a's parts a turn and wo_b's the next, lap %u of "
                "%u: wo_a's turn %.1f us (its longest job %.1f, its tiles' jobs %.1f in all, the longest read and "
                "loads %.1f), wo_b's %.1f us (%.1f, %.1f, %.1f), from wo_a's answers to wo_b's go %.1f us; every "
                "row's y bit-exact\n",
                tiles, laps, laps, turn_us(times[0].answered - times[0].given), turn_us(times[0].longest),
                turn_us(times[0].sum), turn_us(times[0].loaded), turn_us(times[1].answered - times[1].given),
                turn_us(times[1].longest), turn_us(times[1].sum), turn_us(times[1].loaded),
                turn_us(times[1].given - times[0].answered));
}

// A wo_a tile and then a wo_b tile (TtNpfDenseJob) over two units of random o in the chip's DRAM, their banks
// random weights there: every row's wo_a outputs (as the units' wo_b x sections) and its y against the tree's proxy
// of the column jobs, and a unit's cycles on each tile against its matmuls'.
void npf_o_bench(TtSimApi &api, size_t chip) {
    constexpr uint32_t rows = TT_NPF_UNIT_ROWS, units = 2u, count = units * rows, groups = TT_NPF_OA_GROUPS;
    constexpr uint32_t tiles = TT_DSV41_SHARED_TILES, a_k = TT_DSV41_WO_A_K_TILES, b_k = TT_DSV41_WO_B_K_TILES;
    constexpr uint32_t a_jobs = TT_DSV41_WO_A_JOBS, b_section = TT_DSV41_WO_B_SECTION_CHUNKS;
    const std::vector<TensixWorker> workers = npf_bench_workers(api, chip);
    const TensixWorker worker = workers.front();
    const uint32_t dram = dram_endpoint(1u, 1u).coord;
    std::mt19937 random(8383u);
    const std::vector<uint8_t> w_a = npf_random_banks(random, TT_NPF_OA_UNIT_BANKS, TT_NPF_Q_FRONT_SECTION_CHUNKS);
    const std::vector<uint8_t> w_b = npf_random_banks(random, TT_NPF_OB_UNIT_BANKS, b_section);
    std::vector<uint8_t> o;
    for (uint32_t i = 0; i < count * groups; ++i) {
        const std::vector<uint8_t> group = dsv41_random_bfp8(random, TT_NPF_O_GROUP_BYTES, a_k, 121u);
        o.insert(o.end(), group.begin(), group.end());
    }
    hold_ep32_worker(api, chip, worker.coord);
    const double mhz = tile_clock_mhz(api, chip, worker.coord);
    write_tile_bytes(api, chip, dram, npf_bench.oa_weights.addr, w_a.data(), w_a.size());
    write_tile_bytes(api, chip, dram, npf_bench.ob_weights.addr, w_b.data(), w_b.size());
    npf_write_records(api, chip, npf_bench.o.addr, o, TT_NPF_O_BYTES);
    std::array<std::array<uint32_t, 7>, 2> cycles;
    const uint32_t kinds[2] = {TT_EP32_KIND_NPF_OA, TT_EP32_KIND_NPF_OB};
    const uint32_t weights[2] = {npf_bench.oa_weights.addr, npf_bench.ob_weights.addr};
    for (uint32_t i = 0; i < 2u; ++i) {
        const TtNpfDenseJob job = npf_dense_load(api, chip, worker, kinds[i], npf_bench_store_table(worker, rows), 0u,
                                                 count, dram, weights[i]);
        (void)run_ep32_job(api, chip, worker.coord, mhz, job, i ? "npf wo_b" : "npf wo_a");
        read_tile_bytes(api, chip, worker.coord, job.cycles_addr, cycles[i].data(), sizeof(cycles[i]));
    }
    const std::vector<uint8_t> oa = npf_read_oa(api, chip, npf_bench.oa.addr, units);
    const std::vector<uint8_t> y = npf_read_records(api, chip, npf_bench.sums.addr, count, TT_NPF_ROW_OUT_BYTES);
    const NpfOSrcA srca = npf_o_srca(w_a, w_b);
    std::vector<uint32_t> bad_oa(count), bad_y(count);
    host_parallel(count, [&](size_t r) {
        const uint8_t *unit = oa.data() + r / rows * TT_NPF_OA_BYTES;
        const NpfORow want = npf_o_row_expected(srca, o.data() + r * TT_NPF_O_BYTES);
        for (uint32_t c = 0; c < b_k; ++c) {
            const uint8_t *section = unit + c / b_section * TT_NPF_OB_X_SECTION_BYTES;
            const uint32_t in = c % b_section;
            bad_oa[r] += section[dsv41_section_exps_at(in, rows) + r % rows] != want.oa[c] ||
                         std::memcmp(section + dsv41_section_datums_at(b_section, in, rows) + r % rows * 16u,
                                     want.oa.data() + b_k + c * 16u, 16u) != 0;
        }
        bad_y[r] = std::memcmp(y.data() + r * TT_NPF_ROW_OUT_BYTES, want.y.data(), want.y.size() * 2u) != 0;
    });
    const auto rows_with = [](const std::vector<uint32_t> &bad) {
        return std::count_if(bad.begin(), bad.end(), [](uint32_t n) { return n != 0u; });
    };
    if (rows_with(bad_oa) || rows_with(bad_y)) {
        throw std::runtime_error("npf o: of " + std::to_string(count) + " rows " + std::to_string(rows_with(bad_oa)) +
                                 " rows' wo_a outputs and " + std::to_string(rows_with(bad_y)) +
                                 " rows' y differ from the proxy");
    }
    const double blocks = rows / 16u;
    const double mvmuls[2] = {double(groups * a_jobs) * a_k * blocks * tiles * 2.0,
                              double(TT_NPF_OB_JOBS) * b_k * blocks * tiles * 2.0};
    const size_t bytes[2] = {w_a.size(), w_b.size()};
    for (uint32_t i = 0; i < 2u; ++i) {
        const auto a_unit = [&](uint32_t part) { return double(cycles[i][part]) / units; };
        const double unit = a_unit(0u);
        std::printf("npf %s, %u units of %u rows on one tile: a unit %.0f cycles (%.1f us at %.0f MHz, %.0f%% of its "
                    "MVMULs' %.0f), %.0f a row, %.0f rows/s a tile; its gathers %.0f, matmuls %.0f, outputs %.0f, "
                    "waiting for writes %.0f and (in those) for banks %.0f; a unit's banks %.1f MB, %.1f GB/s into "
                    "the tile; every row's %s bit-exact\n",
                    i ? "wo_b" : "wo_a", units, rows, unit, unit / mhz, mhz, 100.0 * mvmuls[i] / unit, mvmuls[i],
                    unit / rows, rows * mhz * 1e6 / unit, a_unit(2u), a_unit(3u), a_unit(4u), a_unit(5u), a_unit(1u),
                    double(bytes[i]) / 1e6, double(bytes[i]) / (unit / mhz) / 1e3, i ? "y" : "outputs");
    }
    // The two as one tile's program, wo_a then wo_b a wave, several waves in one launch: a tile's two roles in
    // turn, as a layer in place gives every tile every stage. The rows' y cleared first, so that it is the program's.
    constexpr uint32_t waves = 4u;
    npf_write_records(api, chip, npf_bench.sums.addr, std::vector<uint8_t>(y.size()), TT_NPF_ROW_OUT_BYTES);
    Ep32Program program;
    for (uint32_t i = 0; i < 2u; ++i) {
        program.jobs.push_back(ep32_job_bytes(npf_dense_load(
            api, chip, worker, kinds[i], npf_bench_store_table(worker, rows), 0u, count, dram, weights[i])));
    }
    program.waves = waves;
    program.wave_starts = 1u;
    program.wave_ends = 2u;
    load_ep32_program(api, chip, worker.coord, program, ep32_one_layer);
    start_ep32_jobs(
        api, chip, {worker.coord},
        wall_clock_at(api, chip, worker.coord, mhz, std::chrono::steady_clock::now() + std::chrono::milliseconds(5)));
    (void)finish_ep32_job(api, chip, worker.coord, ep32_program_nonce(program),
                          std::chrono::steady_clock::now() + std::chrono::seconds(5), "npf o program");
    if (npf_read_records(api, chip, npf_bench.sums.addr, count, TT_NPF_ROW_OUT_BYTES) != y) {
        throw std::runtime_error("npf o: the program's y differs from the two jobs' of two launches");
    }
    // A wave's marks in the tile's timeline: each job's begin and its end, in program order.
    std::array<TtEp32Trace, 4u * waves> trace;
    read_tile_bytes(api, chip, worker.coord, TT_EP32_TRACE_ADDR, trace.data(), sizeof(trace));
    const auto span_us = [&](uint32_t from, uint32_t to) {
        return double(uint32_t(trace[to].clock - trace[from].clock)) / mhz;
    };
    const uint32_t last = 4u * (waves - 1u);
    std::printf("npf o program, wo_a then wo_b on one tile, %u waves in one launch: the last wave %.1f us (wo_a %.1f, "
                "wo_b %.1f, between the two %.1f, from the wave before %.1f) against %.1f and %.1f us as the jobs of "
                "two launches; every row's y bit-exact\n",
                waves, span_us(last, last + 3u), span_us(last, last + 1u), span_us(last + 2u, last + 3u),
                span_us(last + 1u, last + 2u), span_us(last - 1u, last), double(cycles[0][0]) / mhz,
                double(cycles[1][0]) / mhz);
    npf_o_parts(api, chip, workers, w_a, w_b, y, units, mhz);
}

// What Engram's wkv makes of a row's x record (TT_NPF_ENGRAM_X_BYTES, its lookups' table rows) by the tree's proxy
// of the column jobs over the tile's banks `w`: the row's record as the site takes it (TT_NPF_ENGRAM_KV_BYTES, its
// value and then its keys laid as a row's streams are).
static std::vector<uint8_t> npf_wkv_row_expected(const std::vector<Dsv41SrcA> &srca, const uint8_t *record) {
    constexpr uint32_t tiles = TT_DSV41_SHARED_TILES, k = TT_DSV41_ENGRAM_K_TILES, cols = TT_DSV41_MHC_COLS;
    constexpr uint32_t dim = TT_DSV41_DIM, streams = TT_DSV41_MHC_STREAMS, row_chunks = TT_DSV41_ENGRAM_ROW_CHUNKS;
    std::vector<uint16_t> x(k * 16u);
    for (uint32_t i = 0; i < k * 16u; ++i) {
        const uint8_t *row = record + i / TT_DSV41_ENGRAM_ROW_VALUES * TT_DSV41_ENGRAM_ROW_BYTES;
        const uint32_t in_row = i % TT_DSV41_ENGRAM_ROW_VALUES;
        x[i] = dsv41_bfp8_value(row[in_row / 16u], row[row_chunks + in_row]);
    }
    std::vector<uint8_t> kv(TT_NPF_ENGRAM_KV_BYTES);
    uint16_t *out = (uint16_t *)kv.data();
    for (uint32_t n = 0; n < TT_NPF_WKV_JOBS; ++n) {
        const auto words = dsv41_shared_words_expected(srca[n], k, x.data(), [](uint32_t c) { return c; });
        for (uint32_t t = 0; t < tiles; ++t) {
            const std::array<uint16_t, 16> bf16 = dsv41_dst_bf16_row(words.data() + t * 16u);
            // The column among wkv's outputs, a stream's key or the value, and its place in the record.
            const uint32_t column = npf_wkv_job_column(n) + t * 16u, output = column / dim, d = column % dim;
            const uint32_t at = output == streams ? d : dim + d / cols * streams * cols + output * cols + d % cols;
            std::copy(bf16.begin(), bf16.end(), out + at);
        }
    }
    return kv;
}

// `rows` rows' Engram records of random table rows, their ids lines zero.
static std::vector<uint8_t> npf_random_engram_records(std::mt19937 &random, uint32_t rows) {
    std::vector<uint8_t> records(size_t(rows) * TT_NPF_ENGRAM_RECORD_BYTES);
    for (uint32_t i = 0; i < rows * TT_DSV41_ENGRAM_LOOKUPS; ++i) {
        const std::vector<uint8_t> row =
            dsv41_random_bfp8(random, TT_DSV41_ENGRAM_ROW_BYTES, TT_DSV41_ENGRAM_ROW_CHUNKS, 121u);
        std::memcpy(records.data() + size_t(i / TT_DSV41_ENGRAM_LOOKUPS) * TT_NPF_ENGRAM_RECORD_BYTES +
                        i % TT_DSV41_ENGRAM_LOOKUPS * TT_DSV41_ENGRAM_ROW_BYTES,
                    row.data(), row.size());
    }
    return records;
}

// Engram's wkv tile (TT_EP32_KIND_NPF_WKV) over a unit of random x records in the chip's DRAM, its banks random
// weights there: sampled rows' records (value and keys) against the tree's proxy of the column jobs, and the
// unit's cycles against its matmuls'.
void npf_wkv_bench(TtSimApi &api, size_t chip) {
    constexpr uint32_t rows = TT_NPF_UNIT_ROWS, section = TT_DSV41_WO_B_SECTION_CHUNKS, k = TT_DSV41_ENGRAM_K_TILES;
    const TensixWorker worker = npf_bench_workers(api, chip).front();
    const uint32_t dram = dram_endpoint(1u, 1u).coord;
    std::mt19937 random(8484u);
    const std::vector<uint8_t> w = npf_random_banks(random, TT_NPF_WKV_UNIT_BANKS, section);
    const std::vector<uint8_t> x = npf_random_engram_records(random, rows);
    hold_ep32_worker(api, chip, worker.coord);
    const double mhz = tile_clock_mhz(api, chip, worker.coord);
    write_tile_bytes(api, chip, dram, npf_bench.wkv_weights.addr, w.data(), w.size());
    npf_write_records(api, chip, npf_bench.engram_x.addr, x, TT_NPF_ENGRAM_RECORD_BYTES);
    std::array<TtNpfStores, TT_NPF_STORE_PLACES> stores = npf_bench_store_table(worker, rows);
    for (TtNpfStores &place : stores) {
        place.oa_addr = npf_bench.engram_x.addr;
    }
    const TtNpfDenseJob job =
        npf_dense_load(api, chip, worker, TT_EP32_KIND_NPF_WKV, stores, 0u, rows, dram, npf_bench.wkv_weights.addr);
    (void)run_ep32_job(api, chip, worker.coord, mhz, job, "npf wkv");
    std::array<uint32_t, 7> cycles;
    read_tile_bytes(api, chip, worker.coord, job.cycles_addr, cycles.data(), sizeof(cycles));
    std::vector<Dsv41SrcA> srca(TT_NPF_WKV_JOBS);
    host_parallel(srca.size(), [&](size_t n) {
        srca[n] =
            dsv41_shared_srca(w.data() + n * TT_NPF_WKV_JOB_BANKS * TT_NPF_DENSE_BANK_BYTES, k / section, section);
    });
    const std::vector<uint32_t> checked = {0u, 1u, 17u, rows - 1u};
    const std::vector<uint8_t> got = npf_read_records(api, chip, npf_bench.sums.addr, rows, TT_NPF_ENGRAM_KV_BYTES);
    std::vector<uint32_t> bad(checked.size());
    host_parallel(checked.size(), [&](size_t i) {
        const size_t row = checked[i];
        const std::vector<uint8_t> want = npf_wkv_row_expected(srca, x.data() + row * TT_NPF_ENGRAM_RECORD_BYTES);
        bad[i] = std::memcmp(got.data() + row * TT_NPF_ENGRAM_KV_BYTES, want.data(), want.size()) != 0;
    });
    if (std::ranges::count(bad, 0u) != std::ptrdiff_t(bad.size())) {
        throw std::runtime_error("npf wkv: a sampled row's value and keys differ from the proxy");
    }
    const double unit = cycles[0], mvmuls = double(TT_NPF_WKV_JOBS) * k * (rows / 16u) * TT_DSV41_SHARED_TILES * 2.0;
    std::printf("npf wkv, a unit of %u rows on one tile: %.0f cycles (%.1f us at %.0f MHz, %.0f%% of its MVMULs' "
                "%.0f), %.0f a row, %.0f rows/s a tile; its gathers and lay-out %.0f, matmuls %.0f, outputs %.0f, "
                "waiting for writes %.0f and (in those) for banks %.0f; a unit's banks %.1f MB, %.1f GB/s into the "
                "tile; %zu rows' value and keys bit-exact\n",
                rows, unit, unit / mhz, mhz, 100.0 * mvmuls / unit, mvmuls, unit / rows, rows * mhz * 1e6 / unit,
                double(cycles[2]), double(cycles[3]), double(cycles[4]), double(cycles[5]), double(cycles[1]),
                double(w.size()) / 1e6, double(w.size()) / (unit / mhz) / 1e3, checked.size());
}

// A bank's hop between tiles (X8, TtNpfHopJob) on tiles of one column and the tile east of one: a tile's bank period
// with a matmul alone, and with its bank written on to the tile north of it (NoC 1) or east of it (NoC 0), the
// tile it writes to idle or under a matmul of its own, and a tile that is written to and writes on at once.
void npf_hop_bench(TtSimApi &api, size_t chip) {
    constexpr uint32_t banks = 64u, bank_bytes = TT_NPF_DENSE_BANK_BYTES, cycles_at = TT_EP32_INPUT_ADDR;
    constexpr uint32_t work = cycles_at + 64u, unpacks = TT_NPF_HOP_UNPACKS, sends = TT_NPF_HOP_SENDS;
    static_assert(work + npf_hop_work_bytes <= TT_EP32_OUTPUT_END);
    const std::vector<TensixWorker> workers = npf_bench_workers(api, chip);
    // Three tiles down a column from its second, and the tile east of the middle one.
    const TensixWorker &north = workers.at(1), &middle = workers.at(2), &south = workers.at(3);
    const auto east_of =
        std::ranges::find_if(workers, [&](const TensixWorker &w) { return w.x == middle.x + 1u && w.y == middle.y; });
    if (north.x != south.x || north.y + 2u != south.y || east_of == workers.end()) {
        throw std::runtime_error("npf hop: the chip's first column lacks three tiles in a row with one east of them");
    }
    const TensixWorker &east = *east_of;
    for (const TensixWorker *worker : {&north, &middle, &south, &east}) {
        hold_ep32_worker(api, chip, worker->coord);
    }
    const double mhz = tile_clock_mhz(api, chip, middle.coord);
    struct Tile {
        const TensixWorker *worker, *to;
        uint32_t mode, noc, count;
    };
    // A case's tiles; its first one's period is the one told.
    const auto run = [&](const char *what, const std::vector<Tile> &tiles) {
        std::vector<uint32_t> coords, nonces;
        for (const Tile &tile : tiles) {
            const TtNpfHopJob job{ep32_nonce(), 0,        TT_EP32_KIND_NPF_HOP,          tile.mode,
                                  tile.count,   tile.noc, tile.to ? tile.to->coord : 0u, work + bank_bytes,
                                  work,         cycles_at};
            load_ep32_job(api, chip, tile.worker->coord, job);
            coords.push_back(tile.worker->coord);
            nonces.push_back(job.nonce);
        }
        (void)npf_run_tiles(api, chip, coords, nonces, mhz, std::chrono::seconds(20), [] {});
        uint32_t cycles[2];
        read_tile_bytes(api, chip, coords.front(), cycles_at, cycles, sizeof(cycles));
        const double period = double(cycles[0]) / tiles.front().count;
        std::printf("npf hop, %s: a bank %.0f cycles (%.1f B a cycle), %.0f of them after its matmul\n", what, period,
                    bank_bytes / period, double(cycles[1]) / tiles.front().count);
    };
    // A tile that is only written to runs longer than the one that writes to it.
    const uint32_t under = 4u * banks;
    run("a matmul alone", {{&middle, nullptr, unpacks, 0u, banks}});
    run("written north, no matmul either end", {{&middle, &north, sends, 1u, banks}});
    run("written east, no matmul either end", {{&middle, &east, sends, 0u, banks}});
    run("written north under a matmul, to an idle tile", {{&middle, &north, unpacks | sends, 1u, banks}});
    run("written north with no matmul, to a tile under one",
        {{&middle, &north, sends, 1u, banks}, {&north, nullptr, unpacks, 0u, under}});
    run("written north under a matmul, to a tile under one",
        {{&middle, &north, unpacks | sends, 1u, banks}, {&north, nullptr, unpacks, 0u, under}});
    run("written east under a matmul, to a tile under one",
        {{&middle, &east, unpacks | sends, 0u, banks}, {&east, nullptr, unpacks, 0u, under}});
    run("written north under a matmul by a tile written to from the south",
        {{&middle, &north, unpacks | sends, 1u, banks},
         {&south, &middle, unpacks | sends, 1u, under},
         {&north, nullptr, unpacks, 0u, under}});
    run("written east under a matmul by a tile written to from the south",
        {{&middle, &east, unpacks | sends, 0u, banks},
         {&south, &middle, unpacks | sends, 1u, under},
         {&east, nullptr, unpacks, 0u, under}});
    run("written north with no matmul by a tile written to from the south",
        {{&middle, &north, sends, 1u, banks}, {&south, &middle, sends, 1u, under}});
}

// A row's 24 dots of hc_fn against its streams (`record`, a place's TT_DSV41_HC_K values after another's) as a mix
// tile makes them, the row alone in its face: each place's K blocks' planes in turn (`held`, a place's
// dsv41_hc_dot_planes) over 2 fidelity phases into the same Dst rows, which are packed and unpacked between
// places; a dot the sum of its two halves' chains.
static std::array<float, TT_DSV41_MHC_DOTS> npf_dots_expected(const uint16_t *record,
                                                              const std::vector<std::vector<uint16_t>> &held) {
    constexpr uint32_t dots = TT_DSV41_MHC_DOTS, planes = TT_DSV41_HC_DOT_PLANES;
    std::vector<uint32_t> dst(TT_DSV41_HC_FACE_ROWS * 16u);
    uint32_t srca[16][16] = {}, b[16];
    for (uint32_t place = 0; place < TT_DSV41_BLOCK_CHIPS; ++place) {
        for (uint32_t &v : dst) {
            v = place ? dst_encode_fp32_proxy(dst_decode_fp32_proxy(v)) : v;
        }
        for (uint32_t block = 0; block < TT_DSV41_HC_K_BLOCKS; ++block) {
            for (uint32_t k = 0; k < 16u; ++k) {
                for (uint32_t j = 0; j < 16u; ++j) {
                    srca[k][j] = src_from_bf16_proxy(j < 2u ? record[place * TT_DSV41_HC_K + block * 32u + j * 16u + k]
                                                            : uint16_t(0));
                }
            }
            for (uint32_t p = 0; p < 2u * planes; ++p) {
                const uint16_t *plane = held[place].data() + size_t(block * planes + p / 2u) * TT_DSV41_HC_BLOCK_DATUMS;
                for (uint32_t r = 0; r < TT_DSV41_HC_FACE_ROWS; ++r) {
                    for (uint32_t k = 0; k < 16u; ++k) {
                        b[k] = src_from_bf16_proxy(plane[r * 16u + k]);
                    }
                    tt_mvmul_row(srca, b, p % 2u, &dst[r * 16u]);
                }
            }
        }
    }
    std::array<float, dots> out;
    for (uint32_t d = 0; d < dots; ++d) {
        out[d] = rv32f_add_value(std::bit_cast<float>(dst_decode_fp32_proxy(dst[d * 16u])),
                                 std::bit_cast<float>(dst_decode_fp32_proxy(dst[(dots + d) * 16u + 1u])));
    }
    return out;
}

// A mix tile's operands in L1: the site's params, the stores, its go and its answer, its cycles and its work area.
struct NpfMixPlace {
    uint32_t params, stores, go, cycles, work;
};
static NpfMixPlace npf_mix_place() {
    NpfMixPlace at{};
    at.params = TT_EP32_INPUT_ADDR;
    at.stores = at.params + 128u;
    at.go = at.stores + TT_NPF_STORE_PLACES * uint32_t(sizeof(TtNpfStores));
    at.cycles = at.go + 2u * uint32_t(sizeof(TtNpfGo));
    at.work = at.cycles + 64u;
    static_assert(sizeof(TtDsv41MhcParams) <= 128u);
    if (at.work + npf_mix_work_bytes > TT_EP32_OUTPUT_END) {
        throw std::runtime_error("npf: a mix tile's operands pass the end of L1");
    }
    return at;
}
using NpfMixCycles = std::array<uint32_t, 5>;

// Loads the held tile `worker` as a mix tile with the site's params and its stores and returns its job, the pass's
// `rows` rows from `first` against the planes at `planes` of DRAM: once, or with `passes` each of that many passes
// at a plan tile's go, answered at done_addr of the tile done_coord.
static TtNpfMixJob npf_mix_load(TtSimApi &api, size_t chip, const TensixWorker &worker, const TtDsv41MhcParams &params,
                                const std::array<TtNpfStores, TT_NPF_STORE_PLACES> &stores, uint32_t planes,
                                uint32_t first, uint32_t rows, uint32_t passes = 0u, uint32_t done_coord = 0u,
                                uint32_t done_addr = 0u) {
    const NpfMixPlace at = npf_mix_place();
    const TtNpfGo lines[2] = {};
    npf_l1_write(api, chip, worker.coord, at.params, &params, sizeof(params));
    npf_l1_write(api, chip, worker.coord, at.stores, stores.data(), sizeof(stores));
    npf_l1_write(api, chip, worker.coord, at.go, lines, sizeof(lines));
    return {ep32_nonce(), 0,      TT_EP32_KIND_NPF_MIX, first,      rows,     at.stores, planes, at.params, at.work,
            at.cycles,    passes, passes ? at.go : 0u,  done_coord, done_addr};
}

// A mix tile (TtNpfMixJob) over `rows` rows of random streams in the chip's DRAM against a random hc_fn: a sample
// of rows' mixes against the proxies (the dots as the tile accumulates them, then the tree's mix of the sums), and
// its cycles a row.
void npf_mix_bench(TtSimApi &api, size_t chip, uint32_t rows) {
    constexpr uint32_t places = TT_DSV41_BLOCK_CHIPS, values = TT_DSV41_HC_VALUES, dots = TT_DSV41_MHC_DOTS;
    const TensixWorker worker = npf_bench_workers(api, chip).front();
    const NpfMixPlace at = npf_mix_place();
    std::mt19937 random(8080u);
    const auto unit = [&] { return float(random() % 8192u) / 8192.0f; };
    // Each row's streams, BF16 values of a few binades, and their sum of squares after them.
    std::vector<uint8_t> records(size_t(rows) * TT_NPF_STREAMS_BYTES);
    for (uint32_t row = 0; row < rows; ++row) {
        uint16_t *record = (uint16_t *)(records.data() + size_t(row) * TT_NPF_STREAMS_BYTES);
        float squares = 0.0f;
        for (uint32_t i = 0; i < values; ++i) {
            record[i] = uint16_t((random() & 0x8000u) | (124u + random() % 6u) << 7 | (random() & 0x7Fu));
            const float value = std::bit_cast<float>(uint32_t(record[i]) << 16);
            squares += value * value;
        }
        std::memcpy(record + values, &squares, 4u);
    }
    npf_write_records(api, chip, npf_bench.streams.addr, records, TT_NPF_STREAMS_BYTES);
    std::vector<std::vector<uint16_t>> held(places);
    for (uint32_t place = 0; place < places; ++place) {
        std::vector<float> fn(size_t(dots) * TT_DSV41_HC_K);
        std::generate(fn.begin(), fn.end(), [&] { return 0.1f * (unit() - 0.5f); });
        held[place] = dsv41_hc_dot_planes(dsv41_hc_plane_blocks(fn, TT_DSV41_HC_DOT_PLANES));
        write_tile_bytes(api, chip, dram_endpoint(place, 1u).coord, npf_bench.planes.addr, held[place].data(),
                         held[place].size() * 2u);
    }
    static_assert(TT_NPF_PLANES_BYTES ==
                  TT_DSV41_HC_K_BLOCKS * TT_DSV41_HC_DOT_PLANES * TT_DSV41_HC_BLOCK_DATUMS * sizeof(uint16_t));
    TtDsv41MhcParams params{};
    for (uint32_t &scale : params.scale) {
        scale = std::bit_cast<uint32_t>(0.05f + 0.1f * unit());
    }
    for (uint32_t &base : params.base) {
        base = std::bit_cast<uint32_t>(2.0f * unit() - 1.0f);
    }
    hold_ep32_worker(api, chip, worker.coord);
    const double mhz = tile_clock_mhz(api, chip, worker.coord);
    (void)run_ep32_job(api, chip, worker.coord, mhz,
                       npf_mix_load(api, chip, worker, params, npf_bench_store_table(worker, TT_NPF_UNIT_ROWS),
                                    npf_bench.planes.addr, 0u, rows),
                       "npf mix");
    uint32_t cycles[4];
    read_tile_bytes(api, chip, worker.coord, at.cycles, cycles, sizeof(cycles));
    const std::vector<uint8_t> mixes = npf_read_records(
        api, chip, npf_bench.mixes.addr, (rows + TT_NPF_MIXES_CHUNK - 1u) / TT_NPF_MIXES_CHUNK, TT_NOC_MAX_BULK_BYTES);
    // Every seventh row and the last.
    const uint32_t sampled = (rows + 6u) / 7u + 1u;
    std::atomic<uint32_t> bad{0};
    host_parallel(sampled, [&](size_t i) {
        const uint32_t row = std::min(uint32_t(i) * 7u, rows - 1u);
        const uint16_t *record = (const uint16_t *)(records.data() + size_t(row) * TT_NPF_STREAMS_BYTES);
        Dsv41HcPartials sum;
        const std::array<float, dots> of_row = npf_dots_expected(record, held);
        std::copy(of_row.begin(), of_row.end(), sum.begin());
        std::memcpy(&sum[TT_DSV41_HC_SQUARES], record + values, 4u);
        uint8_t want[TT_NPF_MIX_BYTES] = {};
        const TtDsv41MhcMix mix = dsv41_sums_mix_expected(sum, params);
        std::memcpy(want, &mix, sizeof(mix));
        bad += std::memcmp(want, mixes.data() + size_t(row) * TT_NPF_MIX_BYTES, sizeof(want)) != 0;
    });
    if (bad != 0u) {
        throw std::runtime_error("npf mix: " + std::to_string(bad.load()) + " of " + std::to_string(sampled) +
                                 " sampled rows' mixes differ from the proxy");
    }
    std::printf("npf mix, %u rows on one tile: %u cycles (%.1f us at %.0f MHz), %.0f cycles a row, %.0f rows/s; a "
                "row's dots %.0f cycles (%.0f a place), its sums and mix %.0f, its waits for rows and planes %.0f; "
                "%u sampled rows' mixes bit-exact\n",
                rows, cycles[0], double(cycles[0]) / mhz, mhz, double(cycles[0]) / rows, rows * mhz * 1e6 / cycles[0],
                double(cycles[2]) / rows, double(cycles[2]) / rows / places, double(cycles[3]) / rows,
                double(cycles[1]) / rows, sampled);
}

// The host's run of the plan (npf_plan.h) over a pass's routes, as the plan tile makes it: chains from the experts'
// row counts, their rounds, and each tile's list of units; and the units' compute floor.
struct NpfHostPlan {
    std::unique_ptr<NpfPlan> plan = std::make_unique<NpfPlan>();
    std::vector<std::vector<TtNpfUnit>> lists;
    uint32_t units = 0;
    double compute_cycles = 0;
};
static NpfHostPlan npf_host_plan(const TtNpfLayout &layout, const TtNpfStores &stores,
                                 const std::vector<TtNpfRoutes> &routed, const std::vector<TtNpfExpert> &places,
                                 bool drop) {
    NpfHostPlan host;
    std::vector<uint32_t> counts(TT_DSV41_EXPERTS);
    for (const TtNpfRoutes &row : routed) {
        for (uint32_t expert : row.expert) {
            ++counts.at(expert);
        }
    }
    if (!npf_plan_chains(*host.plan, layout, counts.data(), {0u, uint32_t(routed.size())}, uint32_t(routed.size())) ||
        !npf_plan_place(*host.plan, layout, places.data())) {
        throw std::runtime_error("npf stage: the pass's chains do not fit the plan");
    }
    host.lists.resize(layout.tiles);
    host.units =
        npf_plan_units(*host.plan, layout, places.data(), stores.read, layout.lists_coord, npf_bench.lists.addr,
                       [&](uint32_t t, uint32_t, const TtNpfUnit &of_plan, uint32_t, uint32_t, uint32_t, uint32_t) {
                           TtNpfUnit unit = of_plan;
                           unit.chain |= drop ? TT_NPF_UNIT_DROPS : 0u;
                           host.lists[t].push_back(unit);
                           host.compute_cycles += npf_unit_floor(unit.rows);
                       });
    return host;
}

// The expert stage on a whole chip: a pass's rows in the chip's DRAM, each routed to 6 of the layer's experts and
// all of them to the shared one, `passes` passes back to back. An expert's rows are a chain of units (64 rows each,
// the last the rest in whole blocks; a chain no longer than chain_units, so an expert of more rows is read again),
// each unit gathering its rows from DRAM, and the chains run in rounds over every tile (npf_plan.h). Expert e is in
// channel e % 8, the shared one in channels 0 and 4, its chains in turn; an expert's bytes are whatever its range of
// DRAM holds but where a checked unit reads it, which times the same.
// The last tile then sums every row's records (TtNpfSumsJob). Two rows' sums against the proxy of the whole stage
// (their experts hold the bench's image), and a pass's time against its floors: the experts' bytes at the chip's
// DRAM rate, and the units' compute floor over the tiles at the clock under load.
// Unplanned, the routes are random and the host runs the plan and sorts the routes. Planned, the device does it
// all, a pass's rows its parity's: eight router tiles and a merge tile make the routes (the tree's synthetic
// router), the plan tile the lists, and the host's part is the tables; the last pass's routes, a sample of rows',
// against the tree's proxies.
void npf_stage_bench(TtSimApi &api, size_t chip, uint32_t pass_rows, uint32_t passes, uint32_t chain_units, bool drop,
                     bool planned) {
    constexpr uint32_t experts = TT_DSV41_EXPERTS, routes = 6u, unit_rows = TT_NPF_UNIT_ROWS;
    constexpr uint32_t summers = 2u, groups = TT_DSV41_BLOCK_CHIPS, go_bytes = uint32_t(sizeof(TtNpfGo));
    constexpr uint32_t sampled = 64u;
    const std::vector<TensixWorker> workers = npf_bench_workers(api, chip);
    // The units tiles, then the sums tiles (a planned pass's rows over two, under the units of the pass after), the
    // plan tile, and a planned stage's router tiles and merge tile.
    const uint32_t routing = planned ? groups + 1u : 0u;
    const uint32_t tiles = uint32_t(workers.size()) - summers - 1u - routing, shared_rows = chain_units * unit_rows;
    const TensixWorker &summer = workers[tiles], &planner = workers[tiles + summers];
    const TensixWorker *routers = workers.data() + tiles + summers + 1u;
    const NpfPlanPlace plan_at = npf_plan_place();
    const NpfMergePlace merge_at = npf_merge_place();
    if (passes == 0u || (planned && drop)) {
        throw std::runtime_error("npf stage: no pass, or a planned pass that drops its outputs");
    }
    std::mt19937 random(7676u);
    const std::vector<uint8_t> image = npf_random_expert(random);
    std::vector<NpfStore> xs;
    // A planned pass's rows are its parity's, in each place its passes take them from.
    for (uint32_t parity = 0; parity < (planned ? 2u : 1u); ++parity) {
        xs.emplace_back(pass_rows, random);
    }
    for (uint32_t pass = 0; pass < (planned ? std::min(passes, npf_bench.x.places) : 1u); ++pass) {
        xs[pass % 2u].write(api, chip, pass);
    }
    const uint32_t last = passes - 1u;
    const NpfStore &store = xs[planned ? last % 2u : 0u];
    const std::vector<TtNpfExpert> places = npf_bench_experts();
    const TtNpfLayout layout = npf_bench_layout(workers, tiles, chain_units, summers, planned);
    const TtNpfStores stores = npf_bench_stores(summer, shared_rows);
    const Dsv41RouterSet router = dsv41_synthetic_router();
    // The checked rows of the last pass and their routes, which say where the image goes.
    const uint32_t checked[] = {1u, pass_rows - 2u};
    TtNpfRoutes checked_routes[std::size(checked)];
    std::vector<TtNpfRoutes> routed;
    NpfHostPlan host;
    if (planned) {
        for (size_t i = 0; i < std::size(checked); ++i) {
            checked_routes[i] = npf_route_expected(router, store, checked[i]);
        }
    } else {
        routed = npf_random_routes(pass_rows, random);
        npf_write_routes(api, chip, routed);
        host = npf_host_plan(layout, stores, routed, places, drop);
        // The pass's routes sorted by place, each place's in the rows' order, a unit's list 64 of them: the routed
        // experts' by a count of each, then the shared one's, and a unit's reach of routes past the last.
        std::vector<TtNpfRoute> sorted(host.plan->run[TT_NPF_EXPERT_PLACES] + TT_NPF_UNIT_ROWS);
        std::vector<uint32_t> next(host.plan->run, host.plan->run + experts + 1u);
        for (uint32_t row = 0; row < pass_rows; ++row) {
            for (uint32_t k = 0; k < routes; ++k) {
                sorted[next[routed[row].expert[k]]++] = {row | k << TT_NPF_ROUTE_RANK, routed[row].weight[k]};
            }
            sorted[next[experts]++] = {row | routes << TT_NPF_ROUTE_RANK, 1.0f};
        }
        write_tile_bytes(api, chip, layout.lists_coord, npf_bench.lists.addr, sorted.data(),
                         sorted.size() * sizeof(TtNpfRoute));
        for (size_t i = 0; i < std::size(checked); ++i) {
            checked_routes[i] = routed[checked[i]];
        }
    }
    std::vector<uint32_t> coords, nonces;
    const auto loaded = [&](const TensixWorker &worker, const auto &job) {
        load_ep32_job(api, chip, worker.coord, job);
        coords.push_back(worker.coord);
        nonces.push_back(job.nonce);
    };
    for (uint32_t t = 0; t <= tiles + summers + routing; ++t) {
        hold_ep32_worker(api, chip, workers[t].coord);
    }
    for (uint32_t t = 0; t < tiles; ++t) {
        if (!planned && host.lists[t].empty()) {
            continue;
        }
        loaded(workers[t], planned ? npf_tile_planned(api, chip, workers[t], passes, shared_rows, planner.coord,
                                                      plan_at.done + t * go_bytes)
                                   : npf_tile_load(api, chip, workers[t], host.lists[t], passes, shared_rows));
    }
    const size_t units_tiles = coords.size();
    if (planned) {
        // The sums tiles, the router tiles, the merge tile and the plan tile, which gives every tile its gos: the
        // host's part is the tables.
        for (uint32_t i = 0; i < summers; ++i) {
            const uint32_t first = pass_rows / summers * i;
            loaded(workers[tiles + i],
                   npf_sums_load(api, chip, workers[tiles + i], npf_bench_experts(), first,
                                 i + 1u < summers ? pass_rows / summers : pass_rows - first, shared_rows, passes,
                                 planner.coord, plan_at.done + (tiles + i) * go_bytes));
        }
        for (uint32_t g = 0; g < groups; ++g) {
            loaded(routers[g], npf_router_load(api, chip, routers[g], router, g, 0u, pass_rows, passes,
                                               routers[groups].coord, merge_at.progress + g * go_bytes));
        }
        loaded(routers[groups], npf_merge_load(api, chip, routers[groups], pass_rows, passes, planner.coord,
                                               plan_at.done + (tiles + summers) * go_bytes));
        const std::vector<TtNpfGo> answers(TT_NPF_PLAN_ANSWERS);
        const std::array<TtNpfStores, TT_NPF_STORE_PLACES> table = npf_bench_store_table(summer, shared_rows);
        write_tile_bytes(api, chip, planner.coord, plan_at.stores, table.data(), sizeof(table));
        write_tile_bytes(api, chip, planner.coord, plan_at.experts, places.data(), places.size() * sizeof(TtNpfExpert));
        write_tile_bytes(api, chip, planner.coord, plan_at.layout, &layout, sizeof(layout));
        write_tile_bytes(api, chip, planner.coord, plan_at.done, answers.data(), answers.size() * sizeof(TtNpfGo));
        loaded(planner, TtNpfPlanJob{ep32_nonce(), 0, TT_EP32_KIND_NPF_PLAN, pass_rows, passes, plan_at.stores,
                                     plan_at.experts, plan_at.layout, plan_at.done, plan_at.work, plan_at.work_bytes,
                                     plan_at.cycles, 0u, 0u, 0u});
    }
    // The image where the checked rows' experts are.
    std::set<std::pair<uint32_t, uint32_t>> imaged;
    for (size_t i = 0; i < std::size(checked); ++i) {
        for (uint32_t k = 0; k <= routes; ++k) {
            const TtNpfExpert &place =
                places[k < routes ? checked_routes[i].expert[k] : experts + npf_shared_copy(checked[i], shared_rows)];
            if (!drop && imaged.insert({place.channel, place.addr}).second) {
                write_tile_bytes(api, chip, dram_endpoint(place.channel, 1u).coord, place.addr, image.data(),
                                 image.size());
            }
        }
    }
    const double idle_mhz = tile_clock_mhz(api, chip, coords.front());
    double mhz = 0;
    const double seconds = npf_run_tiles(api, chip, coords, nonces, idle_mhz, std::chrono::seconds(30),
                                         [&] { mhz = tile_clock_mhz(api, chip, coords.front()); });
    uint32_t slowest = 0;
    uint64_t waited = 0, math = 0, dram = 0, feeder = 0, follower = 0, gather = 0, records = 0, gos = 0;
    for (size_t i = 0; i < units_tiles; ++i) {
        const NpfCycles cycles = npf_tile_cycles(api, chip, coords[i]);
        slowest = std::max(slowest, cycles[0]);
        gos += cycles[9];
        waited += cycles[1];
        math += cycles[2];
        dram += cycles[3];
        feeder += cycles[4];
        follower += cycles[5];
        gather += cycles[6];
        records += cycles[8];
    }
    double sums_us = 0;
    NpfPlanCycles plan_cycles{};
    if (planned) {
        read_tile_bytes(api, chip, planner.coord, plan_at.cycles, plan_cycles.data(), sizeof(plan_cycles));
        slowest = plan_cycles[0];
        sums_us = double(plan_cycles[6]) / mhz / passes;
        // The last pass's routes as the device made them: the checked rows' and a sample's against the proxies. The
        // host's run of the plan over them is the report's.
        routed = npf_read_routes(api, chip, pass_rows, last);
        std::atomic<uint32_t> bad{0};
        host_parallel(sampled + std::size(checked), [&](size_t i) {
            const uint32_t row = i < sampled ? uint32_t(i * pass_rows / sampled) : checked[i - sampled];
            const TtNpfRoutes want = npf_route_expected(router, store, row);
            bad += std::memcmp(&want, &routed[row], sizeof(want)) != 0;
        });
        if (bad != 0u) {
            throw std::runtime_error("npf stage: " + std::to_string(bad.load()) +
                                     " sampled rows' routes differ from the proxy");
        }
        host = npf_host_plan(layout, stores, routed, places, false);
    }
    if (!drop) {
        if (!planned) {
            // The sums of the pass's records, on one tile.
            (void)run_ep32_job(api, chip, summer.coord, idle_mhz,
                               npf_sums_load(api, chip, summer, npf_bench_experts(), 0u, pass_rows, shared_rows),
                               "npf sums");
            sums_us = double(npf_sums_cycles(api, chip, summer.coord)[0]) / idle_mhz;
        }
        // The checked rows' sums against the whole stage's proxy.
        for (size_t i = 0; i < std::size(checked); ++i) {
            const uint32_t row = checked[i];
            std::vector<uint16_t> parts;
            for (uint32_t k = 0; k <= routes; ++k) {
                const std::vector<uint16_t> part =
                    npf_unit_row(image.data(), store.token(row).data(), store.scales[row],
                                 k < routes ? checked_routes[i].weight[k] : 1.0f);
                parts.insert(parts.end(), part.begin(), part.end());
            }
            const std::vector<uint16_t> want = npf_sum_row(parts.data());
            const std::vector<uint16_t> got = npf_read_sum(api, chip, row, planned ? last : 0u);
            const size_t bad = size_t(std::mismatch(want.begin(), want.end(), got.begin()).first - want.begin());
            if (bad != want.size()) {
                throw std::runtime_error("npf stage: row " + std::to_string(row) +
                                         "'s sum differs from the proxy at column " + std::to_string(bad));
            }
        }
    }
    const double pass_us = double(slowest) / mhz / passes;
    const double dram_bytes = double(host.plan->chains) * TT_NPF_EXPERT_BYTES;
    const double dram_us = dram_bytes / (npf_chip_dram_gbs * 1e3), compute_us = host.compute_cycles / tiles / mhz;
    const double all = double(slowest) * double(units_tiles);
    if (planned) {
        const auto us = [&](uint64_t cycles) { return double(cycles) / mhz / passes; };
        uint64_t routers_busy = 0, routers_go = 0, parts[4] = {};
        for (uint32_t g = 0; g < groups; ++g) {
            NpfRouterCycles cycles;
            read_tile_bytes(api, chip, routers[g].coord, npf_router_place().cycles, cycles.data(), sizeof(cycles));
            routers_busy = std::max(routers_busy, uint64_t(cycles[0]) - cycles[5]);
            routers_go += cycles[5];
            for (uint32_t i = 0; i < 4u; ++i) {
                parts[i] += cycles[1u + i];
            }
        }
        const auto row = [&](uint64_t cycles) { return double(cycles) / groups / passes / pass_rows; };
        NpfMergeCycles merge_cycles;
        read_tile_bytes(api, chip, routers[groups].coord, merge_at.cycles, merge_cycles.data(), sizeof(merge_cycles));
        std::printf("npf routing, a pass of %u rows under the units of the pass before: a router tile %.0f us (and "
                    "%.0f us waiting for its go), a row's reads %.0f cycles, its scales %.0f, its logits %.0f and "
                    "its reducer %.0f; the merge tile's merges %.0f us and its waits for candidates %.0f us; the plan "
                    "tile waited for the routes %.0f us; %u sampled rows' routes bit-exact\n",
                    pass_rows, us(routers_busy), us(routers_go / groups), row(parts[0]), row(parts[1]), row(parts[2]),
                    row(parts[3]), us(merge_cycles[2]), us(merge_cycles[1]), us(plan_cycles[7]),
                    sampled + uint32_t(std::size(checked)));
        std::printf("npf plan tile, a pass of %u rows under the units of the pass before: its routes counted %.0f "
                    "us, the chains and rounds %.0f us, %u units written to their tiles %.0f us, the routes sorted "
                    "into the units' lists %.0f us; then it waited for the units tiles %.0f us and for the sums "
                    "tile %.0f us (the last pass's sums whole); the units tiles waited for their gos %.1f%% of the "
                    "time\n",
                    pass_rows, us(plan_cycles[1]), us(plan_cycles[2]), host.units, us(plan_cycles[3]),
                    us(plan_cycles[4]), us(plan_cycles[5]), us(plan_cycles[6]), 100.0 * double(gos) / all);
    }
    std::printf("npf expert stage, %u rows a pass on %u tiles: %u units in %u chains over %u rounds, %u "
                "passes; a "
                "pass %.0f us (%u cycles at %.0f MHz under load, %.0f idle; the host saw %.0f us), %.0f rows/s; "
                "%.2f GB from DRAM a pass at %.0f GB/s; floors: DRAM at %.0f GB/s %.0f us, compute %.0f us; %.0f%% "
                "of the binding floor; tiles waited %.0f%% (for DRAM %.0f%%, a feeder %.0f%%, a follower %.0f%%), "
                "gathered %.1f%%, made rows' records %.1f%% and were in matmuls %.0f%% of the time; the rows' sums on "
                "one more tile %.0f us; %s\n",
                pass_rows, tiles, host.units, host.plan->chains, host.plan->rounds, passes, pass_us, slowest / passes,
                mhz, idle_mhz, seconds * 1e6 / passes, pass_rows / pass_us * 1e6, dram_bytes / 1e9,
                dram_bytes / 1e3 / pass_us, npf_chip_dram_gbs, dram_us, compute_us,
                100.0 * std::max(dram_us, compute_us) / pass_us, 100.0 * double(waited) / all,
                100.0 * double(dram) / all, 100.0 * double(feeder) / all, 100.0 * double(follower) / all,
                100.0 * double(gather) / all, 100.0 * double(records) / all, 100.0 * double(math) / all, sums_us,
                drop ? "outputs dropped, nothing checked" : "sampled rows' sums bit-exact");
}

// A row's streams' values of its record ([chunk][stream][TT_DSV41_MHC_COLS] BF16) as the site's proxy takes them,
// [stream][TT_DSV41_DIM] FP32; and such values rounded to a record with its sum of squares.
static std::vector<float> npf_streams_values(const uint8_t *record) {
    constexpr uint32_t dim = TT_DSV41_DIM, streams = TT_DSV41_MHC_STREAMS, cols = TT_DSV41_MHC_COLS;
    std::vector<float> h(streams * dim);
    for (uint32_t i = 0; i < streams * dim; ++i) {
        uint16_t value;
        std::memcpy(&value, record + (i % dim / cols * streams * cols + i / dim * cols + i % cols) * 2u, 2u);
        h[i] = std::bit_cast<float>(uint32_t(value) << 16);
    }
    return h;
}
static std::vector<uint8_t> npf_streams_record(const float *h, float squares) {
    constexpr uint32_t dim = TT_DSV41_DIM, streams = TT_DSV41_MHC_STREAMS, cols = TT_DSV41_MHC_COLS;
    std::vector<uint8_t> record(TT_NPF_STREAMS_BYTES);
    for (uint32_t i = 0; i < streams * dim; ++i) {
        const uint16_t value = fp32_to_bf16(h[i]);
        std::memcpy(record.data() + (i % dim / cols * streams * cols + i / dim * cols + i % cols) * 2u, &value, 2u);
    }
    std::memcpy(record.data() + TT_NPF_STREAMS_VALUES_BYTES, &squares, 4u);
    return record;
}

// The FFN half's weights in a bench: each site's norm weights, hc_fn (a place's planes as a mix tile holds them) and
// mix params, the router and the image the checked rows' experts hold.
// A column job's BFP8 weights in sections of `section` K chunks (dsv41_weights.cpp's place_tile): where K chunk
// `chunk`'s tile `tile`'s row `row` has its exponent, and where its 16 datums.
static constexpr size_t npf_w_exponent(uint32_t section, uint32_t chunk, uint32_t tile, uint32_t row) {
    return size_t(chunk / section) * dsv41_shared_w_section_bytes(section) +
           (chunk % section * TT_DSV41_SHARED_TILES + tile) * TT_MVMUL_BFP8_TILE_EXP_BYTES + row;
}
static constexpr size_t npf_w_datums(uint32_t section, uint32_t chunk, uint32_t tile, uint32_t row) {
    return size_t(chunk / section) * dsv41_shared_w_section_bytes(section) +
           section * TT_DSV41_SHARED_TILES * TT_MVMUL_BFP8_TILE_EXP_BYTES +
           (chunk % section * TT_DSV41_SHARED_TILES + tile) * TT_MVMUL_BFP8_TILE_DATUM_BYTES + row * 16u;
}

// Where K tile `k`'s row `row` has its exponent and its 16 datums in a wide expert's strip of `k_tiles` K tiles: a
// strip's sections, each its tiles' exponents and then their datums.
static constexpr size_t npf_wide_strip_exponent(uint32_t k_tiles, uint32_t k, uint32_t row) {
    const uint32_t section = TT_STRIP_SECTION_K_TILES(k_tiles);
    return size_t(k / section) * section * TT_NPF_WIDE_TILE_BYTES + k % section * TT_MVMUL_BFP8_TILE_EXP_BYTES + row;
}
static constexpr size_t npf_wide_strip_datums(uint32_t k_tiles, uint32_t k, uint32_t row) {
    const uint32_t section = TT_STRIP_SECTION_K_TILES(k_tiles);
    return size_t(k / section) * section * TT_NPF_WIDE_TILE_BYTES + section * TT_MVMUL_BFP8_TILE_EXP_BYTES +
           k % section * TT_MVMUL_BFP8_TILE_DATUM_BYTES + row * 16u;
}

// A wide expert's image (npf.h) from the shared expert's column jobs' sections as the share files hold them
// (dsv41_weights.cpp's job_tile): `up` [place][gate/up job], a job 32 hidden columns' gate rows and then their up
// rows, and `down` [place][down job], a job 64 output columns.
static std::vector<uint8_t> npf_wide_image(const std::vector<std::vector<uint8_t>> &up,
                                           const std::vector<std::vector<uint8_t>> &down) {
    constexpr uint32_t up_k = TT_DSV41_GATE_UP_K_TILES, down_k = TT_DSV41_DOWN_K_TILES, chunks = TT_DSV41_SHARED_CHUNKS;
    constexpr uint32_t up_strip = up_k * TT_NPF_WIDE_TILE_BYTES, down_strip = down_k * TT_NPF_WIDE_TILE_BYTES;
    std::vector<uint8_t> image(TT_NPF_WIDE_EXPERT_BYTES);
    // Tile `tile` of `job`'s sections over `k_tiles` K chunks as the strip at `strip`.
    const auto lay = [](const std::vector<uint8_t> &job, uint32_t tile, uint32_t k_tiles, uint8_t *strip) {
        const uint32_t section = dsv41_shared_section_chunks(k_tiles);
        if (job.size() != size_t(k_tiles / section) * dsv41_shared_w_section_bytes(section)) {
            throw std::runtime_error("npf: a shared expert's job is not its role's sections");
        }
        for (uint32_t at = 0; at < k_tiles * 16u; ++at) {
            const uint32_t k = at / 16u, row = at % 16u;
            strip[npf_wide_strip_exponent(k_tiles, k, row)] = job[npf_w_exponent(section, k, tile, row)];
            std::memcpy(strip + npf_wide_strip_datums(k_tiles, k, row),
                        job.data() + npf_w_datums(section, k, tile, row), 16u);
        }
    };
    // Hidden chunk c is tile c % chunks of gate/up job c / chunks, the places' jobs in turn: its gate, then its up.
    for (uint32_t c = 0; c < TT_NPF_WIDE_GATE_UP_BANKS; ++c) {
        uint8_t *bank = image.data() + size_t(c) * TT_NPF_WIDE_GATE_UP_BANK_BYTES;
        lay(up.at(c / chunks), c % chunks, up_k, bank);
        lay(up.at(c / chunks), chunks + c % chunks, up_k, bank + up_strip);
    }
    // Down strip s is tile s % 4 of down job s / 4.
    uint8_t *downs = image.data() + size_t(TT_NPF_WIDE_GATE_UP_BANKS) * TT_NPF_WIDE_GATE_UP_BANK_BYTES;
    for (uint32_t s = 0; s < TT_DSV41_DOWN_STRIPS; ++s) {
        lay(down.at(s / TT_DSV41_SHARED_TILES), s % TT_DSV41_SHARED_TILES, down_k, downs + size_t(s) * down_strip);
    }
    return image;
}

// One row through the wide expert whose jobs' sections are `up` and `down` (npf_wide_image's), as a unit computes
// it at weight 1: the tree's proxy of the column jobs over BFP8 weights, the hidden layer BF16 into the down jobs.
// With `hidden_out` the hidden layer goes there too.
static std::vector<uint16_t> npf_wide_unit_row(const std::vector<std::vector<uint8_t>> &up,
                                               const std::vector<std::vector<uint8_t>> &down, const uint16_t *token,
                                               float scale, std::vector<uint16_t> *hidden_out = nullptr) {
    constexpr uint32_t up_k = TT_DSV41_GATE_UP_K_TILES, down_k = TT_DSV41_DOWN_K_TILES;
    const auto all = [](uint32_t c) { return c; };
    const auto srca = [](const std::vector<uint8_t> &job, uint32_t k_tiles) {
        const uint32_t section = dsv41_shared_section_chunks(k_tiles);
        return dsv41_shared_srca(job.data(), k_tiles / section, section);
    };
    std::vector<uint16_t> hidden(TT_DSV41_EXPERT_INTER), output(TT_DSV41_DIM);
    for (size_t g = 0; g < up.size(); ++g) {
        const auto h = dsv41_weighed_hidden_expected(dsv41_shared_words_expected(srca(up[g], up_k), up_k, token, all),
                                                     scale, 1.0f);
        std::copy(h.begin(), h.end(), hidden.begin() + g * h.size());
    }
    for (size_t d = 0; d < down.size(); ++d) {
        const auto out =
            dsv41_pf_unit_out(TT_DSV41_PF_UNIT_OUT_DOWN,
                              dsv41_shared_words_expected(srca(down[d], down_k), down_k, hidden.data(), all), scale);
        std::copy(out.begin(), out.end(), output.begin() + d * out.size());
    }
    if (hidden_out) {
        *hidden_out = hidden;
    }
    return output;
}

struct NpfFfnWeights {
    std::vector<float> norm[2];
    std::vector<std::vector<uint16_t>> held[2];
    TtDsv41MhcParams params[2];
    Dsv41RouterSet router;
    std::vector<uint8_t> image;
    // A load's experts, each place's own image (TT_NPF_EXPERT_PLACES); none where every place holds `image`.
    std::vector<std::vector<uint8_t>> images;
    const uint8_t *expert(uint32_t place) const {
        return images.empty() ? image.data() : images.at(place).data();
    }
    // The shared expert's column jobs' sections where its places hold a wide expert's image of them
    // (npf_wide_image), [place][job]; none where they hold a routed expert's.
    std::vector<std::vector<uint8_t>> shared_up, shared_down;
};

// A site by the proxies: the row's mix from its streams' record (the dots as a mix tile accumulates them, the
// record's sum of squares, the tree's mix), then the site with the sublayer's output `y` (BF16): the new streams'
// record, and the next x's row with its scale after it (TT_NPF_ROW_BYTES).
struct NpfSiteRow {
    TtDsv41MhcMix mix;
    std::vector<uint8_t> streams, x;
};
// The site with `out`'s mix on a row's streams' record and the sublayer's output `y` (BF16) under the norm weights
// `norm`: the new streams' record and the next x's row into `out`.
static void npf_site_apply(const std::vector<float> &norm, const uint8_t *record, const uint16_t *y, NpfSiteRow &out) {
    constexpr uint32_t dim = TT_DSV41_DIM, chunks = dim / TT_DSV41_MHC_COLS;
    std::vector<float> h = npf_streams_values(record), y_values(dim), xw(dim);
    for (uint32_t i = 0; i < dim; ++i) {
        y_values[i] = std::bit_cast<float>(uint32_t(y[i]) << 16);
    }
    float xsq[chunks], hsq[chunks];
    dsv41_site_expected(norm.data(), out.mix, h.data(), y_values.data(), xw.data(), xsq, hsq);
    out.streams = npf_streams_record(h.data(), npf_site_squares(hsq));
    npf_streams_mark(out.streams.data(), npf_streams_marked(record));
    out.x.resize(TT_NPF_ROW_BYTES);
    dsv41_pack_row(xw.data(), out.x.data());
    const float scale = dsv41_inverse_rms_expected(npf_site_squares(xsq), dim);
    std::memcpy(out.x.data() + TT_NPF_ROW_X_BYTES, &scale, 4u);
}
static NpfSiteRow npf_site_row_expected(const NpfFfnWeights &w, uint32_t site, const uint8_t *record,
                                        const uint16_t *y) {
    NpfSiteRow out;
    Dsv41HcPartials sum;
    const auto dots = npf_dots_expected((const uint16_t *)record, w.held[site]);
    std::copy(dots.begin(), dots.end(), sum.begin());
    std::memcpy(&sum[TT_DSV41_HC_SQUARES], record + TT_NPF_STREAMS_VALUES_BYTES, 4u);
    out.mix = dsv41_sums_mix_expected(sum, w.params[site]);
    npf_site_apply(w.norm[site], record, y, out);
    return out;
}

// Engram's add on a row by the proxies, after the site that made `last` (its streams' record and its mix): the
// row's gates from its streams, its keys in `kv` (TT_NPF_ENGRAM_KV_BYTES, the value first) and the gate weights
// `gate_w`, a place's sums at a time (the tree's), then the site with the gates its mix's post, comb the identity
// and the mix's pre kept, under the norm weights `norm`. An image row's gates are shut.
static NpfSiteRow npf_engram_row_expected(const std::vector<float> &norm, const std::vector<float> &gate_w,
                                          const NpfSiteRow &last, const uint8_t *kv) {
    constexpr uint32_t place_values = TT_DSV41_SITE_CHUNKS * TT_DSV41_MHC_K;
    const uint16_t *h = (const uint16_t *)last.streams.data(), *keys = (const uint16_t *)kv + TT_DSV41_DIM;
    std::array<Dsv41EngramSums, TT_DSV41_BLOCK_CHIPS> places;
    for (uint32_t p = 0; p < TT_DSV41_BLOCK_CHIPS; ++p) {
        places[p] =
            dsv41_engram_sums_expected(h + p * place_values, keys + p * place_values, gate_w.data() + p * place_values);
    }
    Dsv41EngramGates gates{};
    if (npf_streams_marked(last.streams.data()) != TT_NPF_ROW_IMAGE) {
        gates.gates = dsv41_engram_gates_expected([&](uint32_t p) { return places[p].data(); });
    }
    NpfSiteRow out;
    out.mix = dsv41_engram_mix(last.mix, gates);
    npf_site_apply(norm, last.streams.data(), (const uint16_t *)kv, out);
    return out;
}

// The FFN half of a row by the proxies, from the streams that come in (`record`) and the sublayer's output `y`: the
// first site (its mix, the streams between and the experts' x), the row's routes, each rank's unit and their sum,
// and the second site (its mix, the streams that go on and the next x). A row that is not `counted` asks no expert
// (TtNpfCounted): its sum is zeros.
struct NpfFfnRow {
    NpfSiteRow in, out;
    TtNpfRoutes routes;
    std::vector<uint16_t> sum;
};
static NpfFfnRow npf_ffn_row_expected(const NpfFfnWeights &w, const uint8_t *record, const uint16_t *y,
                                      bool counted) {
    constexpr uint32_t dim = TT_DSV41_DIM;
    NpfFfnRow row;
    row.in = npf_site_row_expected(w, 0u, record, y);
    std::vector<uint16_t> token(dim);
    dsv41_row_values(row.in.x.data(), token.data());
    float scale, score[TT_DSV41_EXPERTS], biased[TT_DSV41_EXPERTS];
    std::memcpy(&scale, row.in.x.data() + TT_NPF_ROW_X_BYTES, 4u);
    npf_row_scores(w.router, token.data(), scale, npf_streams_marked(record) == TT_NPF_ROW_IMAGE, score, biased);
    const TtDsv41Route route = dsv41_route_expected(score, biased);
    row.routes = {};
    std::vector<uint16_t> parts;
    for (uint32_t k = 0; k <= TT_DSV41_TOP_K; ++k) {
        if (k < TT_DSV41_TOP_K) {
            row.routes.expert[k] = route.expert[k];
            row.routes.weight[k] = route.weight[k];
        }
        if (!counted) {
            continue;
        }
        const bool shared = k == TT_DSV41_TOP_K;
        const std::vector<uint16_t> part = shared && !w.shared_up.empty()
                                               ? npf_wide_unit_row(w.shared_up, w.shared_down, token.data(), scale)
                                               : npf_unit_row(w.expert(shared ? TT_DSV41_EXPERTS : route.expert[k]),
                                                              token.data(), scale, shared ? 1.0f : route.weight[k]);
        parts.insert(parts.end(), part.begin(), part.end());
    }
    row.sum = counted ? npf_sum_row(parts.data()) : std::vector<uint16_t>(TT_NPF_ROW_OUT_BYTES / 2u);
    row.out = npf_site_row_expected(w, 1u, row.in.streams.data(), row.sum.data());
    return row;
}

// A chip's workers with its units tiles first when `others` of them are not units tiles: each side of the chip
// (the workers that read experts from one DRAM column) gives half of the others, its last ones, so the sides keep
// as many units tiles as each other's experts need. The sides' units tiles in the workers' order, then the others.
static std::vector<TensixWorker> npf_units_first(const std::vector<TensixWorker> &workers, uint32_t others) {
    const size_t west =
        size_t(std::ranges::count_if(workers, [](const TensixWorker &w) { return w.x < npf_dram_east_x; }));
    const size_t east = workers.size() - west, from_west = others / 2u, from_east = others - from_west;
    if (from_west > west || from_east > east) {
        throw std::runtime_error("npf: " + std::to_string(others) + " tiles that are not units tiles pass a side");
    }
    std::vector<TensixWorker> ordered(workers.begin(), workers.begin() + ptrdiff_t(west - from_west));
    ordered.insert(ordered.end(), workers.begin() + ptrdiff_t(west), workers.end() - ptrdiff_t(from_east));
    ordered.insert(ordered.end(), workers.begin() + ptrdiff_t(west - from_west), workers.begin() + ptrdiff_t(west));
    ordered.insert(ordered.end(), workers.end() - ptrdiff_t(from_east), workers.end());
    return ordered;
}

// Record `index` of a store of `bytes` a record (record i in channel i % 8 at `addr` + i / 8 * `bytes`), or `bytes`
// of it from `offset`.
static std::vector<uint8_t> npf_read_one(TtSimApi &api, size_t chip, uint32_t addr, size_t index, size_t stride,
                                         size_t bytes, size_t offset = 0u) {
    std::vector<uint8_t> record(bytes);
    read_tile_bytes(api, chip, dram_endpoint(uint32_t(index % bh_dram_channels), 1u).coord,
                    uint32_t(addr + index / bh_dram_channels * stride + offset), record.data(), bytes);
    return record;
}
// Record `index` of such a store, written from `record`.
static void npf_write_one(TtSimApi &api, size_t chip, uint32_t addr, size_t index, const uint8_t *record,
                          size_t bytes) {
    write_tile_bytes(api, chip, dram_endpoint(uint32_t(index % bh_dram_channels), 1u).coord,
                     uint32_t(addr + index / bh_dram_channels * bytes), record, bytes);
}

// The attention's weights in a bench: the q unit's banks and its norms' weights, the o units' banks, the column
// jobs' weights as the proxies take them, and the heads' sinks.
struct NpfAttnWeights {
    std::vector<uint8_t> q, oa, ob;
    std::vector<float> q_norm, kv_norm;
    NpfQSrcA q_srca;
    NpfOSrcA o_srca;
    std::vector<uint32_t> sinks;
    // A reuse layer's: its source's main KV and its page table.
    std::vector<uint8_t> kv;
    std::vector<uint32_t> table;
    // A source layer's compressor's.
    NpfCompressWeights compress;
};

// What a layer's compressor makes at `ratio` of a prompt's rows from `position`, whole groups of them, whose x are
// `xs` (TT_NPF_ROW_BYTES each, the scale in the last line), by the proxies: the q tiles' blocks of each, then the
// compress tile's entries and index keys.
static Dsv41CompressExpected npf_rows_compress_expected(const NpfAttnWeights &w, uint32_t ratio, uint32_t position,
                                                        const std::vector<const uint8_t *> &xs) {
    std::vector<uint8_t> blocks;
    std::vector<float> scales(xs.size());
    for (size_t j = 0; j < xs.size(); ++j) {
        std::vector<uint16_t> values(TT_DSV41_DIM);
        dsv41_row_values(xs[j], values.data());
        const auto row = npf_q_compress_expected(w.q_srca, values.data());
        blocks.insert(blocks.end(), row.begin(), row.end());
        std::memcpy(&scales[j], xs[j] + TT_NPF_ROW_X_BYTES, 4u);
    }
    const std::vector<float> ring(TT_DSV41_COMPRESS_STATE_SLOTS * TT_DSV41_COMPRESS_STATE_BYTES / 4u);
    return npf_compress_expected(w.compress, blocks.data(), scales.data(), uint32_t(xs.size()), ratio, position, ring);
}
// The main KV entry `e` a source layer's compressor makes at ratio 2 of its prompt's positions 2 e and 2 e + 1,
// whose x are `x0` and `x1`.
static std::vector<uint8_t> npf_source_entry_expected(const NpfAttnWeights &w, uint32_t e, const uint8_t *x0,
                                                      const uint8_t *x1) {
    return npf_rows_compress_expected(w, 2u, 2u * e, {x0, x1}).entries.at(0).entry;
}

// A pass's row `row` at `position` of a prompt of the cache layer, whose rows' x are `x_of(row)` and whose index
// chunk's rows the pass holds whole: what of its entry and its index chunk's keys in the chip's pages `caches`
// differs from the compressor's proxy of the rows at ratio 1, or nothing.
static std::string npf_cache_row_differs(TtSimApi &api, size_t chip, const NpfAttnWeights &w,
                                         const NpfPromptCaches &caches,
                                         const std::function<const uint8_t *(uint32_t row)> &x_of, uint32_t row,
                                         uint32_t position) {
    constexpr uint32_t keys = TT_DSV41_INDEX_CHUNK_KEYS;
    const uint32_t n = position / keys;
    std::string differs;
    if (npf_read_kv_entry(api, chip, caches, position) !=
        npf_rows_compress_expected(w, 1u, position, {x_of(row)}).entries.at(0).entry) {
        differs += " row " + std::to_string(row) + "'s entry;";
    }
    std::vector<const uint8_t *> of_chunk;
    for (uint32_t k = 0; k < keys; ++k) {
        of_chunk.push_back(x_of(row - row % keys + k));
    }
    const Dsv41CompressExpected want = npf_rows_compress_expected(w, 1u, n * keys, of_chunk);
    std::vector<uint8_t> chunk(TT_DSV41_INDEX_CHUNK_BYTES);
    for (uint32_t k = 0; k < keys; ++k) {
        dsv41_index_key_into(chunk, k, want.keys.at(k));
    }
    if (npf_read_index_chunk(api, chip, caches, n) != chunk) {
        differs += " row " + std::to_string(row) + "'s index chunk;";
    }
    return differs;
}

// The selections of a pass's rows of a reuse layer over a main KV of `entries` entries, a pass's row r position
// r % `share` of a prompt and its source at ratio 2: every entry the row sees while those are a selection's worth,
// then a selection's worth of them in no order.
static std::vector<std::vector<uint32_t>> npf_prompt_selections(uint32_t rows, uint32_t share, uint32_t entries,
                                                                std::mt19937 &random) {
    std::vector<std::vector<uint32_t>> lists(rows);
    std::vector<uint32_t> order(entries);
    for (uint32_t r = 0; r < rows; ++r) {
        const uint32_t seen = std::min((r % share + 1u) / 2u, entries),
                       count = std::min(seen, uint32_t(TT_DSV41_SELECT_TOP));
        std::iota(order.begin(), order.end(), 0u);
        if (seen > count) {
            std::shuffle(order.begin(), order.begin() + seen, random);
        }
        lists[r].assign(order.begin(), order.begin() + count);
    }
    return lists;
}
static NpfAttnWeights npf_random_attn_weights(std::mt19937 &random, bool source) {
    NpfAttnWeights w;
    w.q = npf_random_q_weights(random, source);
    if (source) {
        w.compress = npf_random_compress_weights(random);
    }
    w.oa = npf_random_banks(random, TT_NPF_OA_UNIT_BANKS, TT_NPF_Q_FRONT_SECTION_CHUNKS);
    w.ob = npf_random_banks(random, TT_NPF_OB_UNIT_BANKS, TT_DSV41_WO_B_SECTION_CHUNKS);
    w.q_norm = npf_random_norm(random, TT_DSV41_BLOCK_CHIPS * TT_DSV41_QKV_Q_A_JOBS * TT_DSV41_SHARED_TILES * 16u);
    w.kv_norm = npf_random_norm(random, TT_DSV41_HEAD_DIM);
    w.q_srca = npf_q_srca(w.q);
    w.o_srca = npf_o_srca(w.oa, w.ob);
    return w;
}

// A chain of a layer bench's attention as it is placed: its tiles down a column, the last the one that reads the
// banks, and the endpoint it reads them from.
struct NpfChainPlace {
    std::vector<TensixWorker> tiles;
    uint32_t dram;
};
// The rows of the DRAM endpoints a side's chains read from, a channel each.
constexpr uint32_t npf_bench_reader_rows[] = {11u, 10u, 9u, 7u};

// Takes chain `index` of a layer bench's attention out of `pool`: `length` tiles up a column from the row of a DRAM
// endpoint, whose banks reach the chain's last tile along that row with no hop south (a NoC 0 read's response goes
// east, then south, and a stream that turns south shares the column's links with every other). The chains take a
// side of the chip in turn, a side's the columns east of its DRAM column from the nearest. The column's tiles south
// of the chain go to `spare`.
static NpfChainPlace npf_take_chain(std::vector<TensixWorker> &pool, std::vector<TensixWorker> &spare, uint32_t index,
                                    uint32_t length) {
    const uint32_t side = index % 2u, at = index / 2u;
    if (at >= std::size(npf_bench_reader_rows) || length + 1u > npf_bench_reader_rows[at]) {
        throw std::runtime_error("npf layer: no place for chain " + std::to_string(index) + " of " +
                                 std::to_string(length) + " tiles");
    }
    const uint32_t row = npf_bench_reader_rows[at], dram_x = side ? 0u : npf_dram_east_x;
    // The side's columns the pool still has whole chains' rows of, from its DRAM column east.
    std::vector<uint32_t> columns;
    for (const TensixWorker &w : pool) {
        if ((w.x > npf_dram_east_x) == (side == 0u) && w.y == row && !std::ranges::count(columns, w.x)) {
            columns.push_back(w.x);
        }
    }
    std::ranges::sort(columns);
    if (columns.empty()) {
        throw std::runtime_error("npf layer: no column left for chain " + std::to_string(index));
    }
    const uint32_t x = columns.front();
    NpfChainPlace chain{};
    for (uint32_t n = 0; n < TT_BH_DRAM_CHANNELS * TT_BH_DRAM_ENDPOINTS; ++n) {
        const DramEndpoint endpoint = dram_endpoint(n / TT_BH_DRAM_ENDPOINTS, n % TT_BH_DRAM_ENDPOINTS);
        chain.dram = endpoint.x == dram_x && endpoint.y == row
                         ? npf_read_coord(n / TT_BH_DRAM_ENDPOINTS, n % TT_BH_DRAM_ENDPOINTS)
                         : chain.dram;
    }
    const auto take = [&](uint32_t y, std::vector<TensixWorker> &to) {
        const auto tile = std::ranges::find_if(pool, [&](const TensixWorker &w) { return w.x == x && w.y == y; });
        if (tile == pool.end()) {
            return false;
        }
        to.push_back(*tile);
        pool.erase(tile);
        return true;
    };
    for (uint32_t y = row + 1u - length; y <= row; ++y) {
        if (!take(y, chain.tiles)) {
            throw std::runtime_error("npf layer: a chain's tile " + std::to_string(x) + "," + std::to_string(y) +
                                     " is not among the chip's");
        }
    }
    for (uint32_t y = row + 1u; y < bh_noc_rows; ++y) {
        (void)take(y, spare);
    }
    return chain;
}

// `rows` rows' x as DRAM holds them (TT_NPF_ROW_BYTES a row: random, exponents from 119, no datum a negative zero),
// row r's from the seed `seed` + r.
static std::vector<uint8_t> npf_random_x_rows(uint32_t rows, uint32_t seed) {
    std::vector<uint8_t> x(size_t(rows) * TT_NPF_ROW_BYTES);
    host_parallel(rows, [&](size_t r) {
        std::mt19937 random(uint32_t(seed + r));
        uint8_t *row = x.data() + r * TT_NPF_ROW_BYTES;
        for (uint32_t i = 0; i < TT_NPF_ROW_X_BYTES; ++i) {
            const uint8_t datum = uint8_t(random());
            row[i] = i < TT_DSV41_GATE_UP_K_TILES ? uint8_t(119u + random() % 9u) : datum == 0x80u ? 0u : datum;
        }
    });
    return x;
}

// The attention of a pass's row by the proxies: what its q unit makes of it, its unit's partial over its window,
// its o, and what the o units make of that.
struct NpfAttnRow {
    NpfQRow q;
    Dsv41AttnPartial partial;
    std::vector<uint8_t> o;
    NpfORow out;
};

// The attention of the rows `checked` of a pass by the proxies, the pass's row r position r of one prompt: from the
// rows' x (`x`, TT_NPF_ROW_BYTES a row) and RoPE rows, the q unit over each row's window, the row's unit, its merges
// and the o units. The heads' sinks, near the largest scores of the last row, go to `w`. Checked row i is at
// `positions[i]` of its prompt, whose position p's x is `x_of(i, p)` (TT_NPF_ROW_BYTES); `rope` is the table by
// position. A reuse layer's rows have their selections in `lists`, checked row i's of the main KV `kv_of(i)`.
// With `sinks` the heads' sinks are drawn; else they are `w`'s. A window position whose x nothing holds (`x_of`
// gives none) has its entry from `entry_of`.
template<typename X, typename Kv>
static std::vector<NpfAttnRow>
npf_attn_rows_expected(NpfAttnWeights &w, const std::vector<uint8_t> &rope, const std::vector<uint32_t> &checked,
                       const std::vector<uint32_t> &positions, X &&x_of,
                       const std::vector<std::vector<uint32_t>> &lists, Kv &&kv_of, std::mt19937 &random, bool sinks,
                       const std::function<const uint8_t *(size_t, uint32_t)> &entry_of = nullptr) {
    const auto rope_of = [&](size_t position) { return (const float *)(rope.data() + position * TT_NPF_ROPE_BYTES); };
    std::vector<NpfAttnRow> rows(checked.size());
    for (size_t i = 0; i < checked.size(); ++i) {
        const uint32_t p = positions[i], first = p < TT_DSV41_WINDOW_SLOTS ? 0u : p + 1u - TT_DSV41_WINDOW_SLOTS;
        std::vector<NpfQRow> seen(p + 1u - first);
        host_parallel(seen.size(), [&](size_t n) {
            const uint32_t position = first + uint32_t(n);
            const uint8_t *x = x_of(i, position);
            if (x) {
                seen[n] = npf_q_row_expected(w.q_srca, w.q_norm, w.kv_norm, rope_of(position), x);
                return;
            }
            const uint8_t *entry = entry_of(i, position);
            seen[n].entry.assign(entry, entry + TT_DSV41_WINDOW_ENTRY_BYTES);
        });
        rows[i].q = seen.back();
        const std::vector<uint32_t> list = lists.empty() ? std::vector<uint32_t>() : lists[checked[i]];
        rows[i].partial = npf_core_partial(
            p, rows[i].q.q.data(), rows[i].q.scale,
            [&](uint32_t position) { return seen[position - first].entry.data(); },
            npf_selected_sections(kv_of(i), list), uint32_t(list.size()));
    }
    if (sinks) {
        w.sinks = npf_core_sinks(rows.back().partial, rows.back().q.scale, random);
    }
    host_parallel(checked.size(), [&](size_t i) {
        rows[i].o = npf_core_o_expected(rows[i].partial, w.sinks, rope_of(positions[i]), rows[i].q.scale);
        rows[i].out = npf_o_row_expected(w.o_srca, rows[i].o.data());
    });
    return rows;
}

// Where a stage's tiles have their go and their cycles, which of the cycles is their waits for a go and, of a stage
// that takes banks, which their waits for the tile they hand the banks to.
struct NpfStagePlace {
    uint32_t go, cycles, waits, follower;
};
static NpfStagePlace npf_stage_place(uint32_t stage) {
    switch (stage) {
        case TT_NPF_STAGE_MIX_IN:
        case TT_NPF_STAGE_MIX_OUT:
            return {npf_mix_place().go, npf_mix_place().cycles, 4u, 0u};
        case TT_NPF_STAGE_SITE_IN:
        case TT_NPF_STAGE_SITE_OUT:
            return {npf_site_place().go, npf_site_place().cycles, 5u, 0u};
        case TT_NPF_STAGE_Q:
            return {npf_q_place().go, npf_q_place().cycles, 8u, 9u};
        case TT_NPF_STAGE_CORE:
            return {npf_core_place().go, npf_core_place().cycles, 5u, 0u};
        case TT_NPF_STAGE_OA:
            return {npf_dense_place(npf_oa_work_bytes).go, npf_dense_place(npf_oa_work_bytes).cycles, 6u, 7u};
        case TT_NPF_STAGE_OB:
            return {npf_dense_place(npf_ob_work_bytes).go, npf_dense_place(npf_ob_work_bytes).cycles, 6u, 7u};
        case TT_NPF_STAGE_COMPRESS:
            return {npf_compress_place().go, npf_compress_place().cycles, 1u, 0u};
        case TT_NPF_STAGE_IN:
        case TT_NPF_STAGE_EMBED:
            return {npf_embed_place().go, npf_embed_place().cycles, 1u, 0u};
        case TT_NPF_STAGE_OUT:
            return {npf_link_place().go, npf_link_place().cycles, 1u, 0u};
        case TT_NPF_STAGE_SCAN:
            return {npf_scan_place().go, npf_scan_place().cycles, 1u, 0u};
        case TT_NPF_STAGE_WKV:
            return {npf_dense_place(npf_wkv_work_bytes).go, npf_dense_place(npf_wkv_work_bytes).cycles, 6u, 7u};
        case TT_NPF_STAGE_ENGRAM:
            return {npf_site_place().go, npf_site_place().cycles, 5u, 0u};
        case TT_NPF_STAGE_LOOKUP:
            return {npf_lookup_place().go, npf_lookup_place().cycles, 1u, 0u};
    }
    throw std::runtime_error("npf: no stage " + std::to_string(stage));
}

// A link's end as a layer bench's tile uses it: the link's pump on this chip's side, loaded and held, of the run
// `nonce`.
struct NpfLinkEnd {
    const EthPorts &ports;
    EthEnd end;
    uint32_t nonce;
    // The ratio of the source whose rows' selections and new entries the link carries with the rows, or 0.
    uint32_t entries = 0u;
    // Whether the rows it carries are the sender's Engram site's.
    bool added = false;
    // Whether a row's Engram record goes with it, or alone (TT_NPF_LINK_RECORD_*).
    uint32_t record = TT_NPF_LINK_RECORD_NONE;
    // Whether a pass's segment table goes first: the lander's chip takes it from the link, not from the host.
    bool header = false;
    // Whether the sender embeds: its rows are layer 0's inputs by token from its chip's table (a table chain's
    // last chip's), each with its record.
    bool embeds = false;
    // What a link between a source's chip and its scan chip carries (TT_NPF_LINK_SCAN_*), and what its lander adds
    // to a segment's table.
    uint32_t scan = TT_NPF_LINK_SCAN_NONE;
    uint32_t shift = 0u;
};
constexpr uint32_t npf_link_slots = 16u;
// The pump's config of a link's end whose tile is at `coord`: the sender's, the pump's producer, or the lander's,
// whose line counts the pieces in.
static TtPumpConfig npf_link_pump(const NpfLinkEnd &link, uint32_t coord, bool sends) {
    const NpfLinkPlace at = npf_link_place();
    const PumpProducers producers = sends ? PumpProducers{{coord, at.line}} : PumpProducers{};
    TtPumpConfig config =
        pump_config(link.ports, link.end, link.nonce, npf_link_slots, TT_NPF_LINK_PAYLOAD, producers, coord);
    // Nothing comes back over the link: a sender's pump has no landings to count to its tile.
    config.hub_addr = sends ? at.line + 32u : at.line;
    if (config.slot_bytes != TT_NPF_LINK_SLOT_BYTES ||
        config.piece_bytes != TT_NPF_LINK_PAYLOAD + TT_NPF_LINK_TAIL_BYTES) {
        throw std::runtime_error("npf: the pump's slots are not the link's");
    }
    return config;
}
// Gives a link's held pump its config and releases it. Both ends are loaded before either is released: an end's
// load clears the lines its peer's first word lands in.
static void npf_link_release(TtSimApi &api, const NpfLinkEnd &link, const TtPumpConfig &config) {
    const uint64_t at = open_eth_l1(api, link.end, TT_ETH_CONFIG_ADDR);
    api.pci_mem_wr_bytes(at, &config, uint32_t(sizeof(config)));
    read_u32(api, at);
    release_eth_ends(api, {link.end});
}
// Starts both pumps of a link from its lander's side, the later to come up: a pump takes a start within 2^31
// cycles of its clock.
static void npf_link_start(TtSimApi &api, const NpfLinkEnd &link, double mhz) {
    const EthPort &port = link.ports[link.end.chip][link.end.channel];
    (void)start_eth_ends(api, {link.end, EthEnd{port.peer, port.remote_channel}}, link.ports.size(), mhz,
                         std::chrono::steady_clock::now(), TT_ETH_CONFIG_ADDR + offsetof(TtPumpConfig, start));
}
// Ends a link's pump once its tile has finished, a sender's after the `pieces` it sent are credited, and holds it.
static TtPumpResult npf_link_stop(TtSimApi &api, const NpfLinkEnd &link, uint32_t pieces) {
    const uint32_t coord = eth_coord(link.end.channel);
    const std::array<uint32_t, 4> claimed{pieces, 0u, 0u, 0u}, stop{link.nonce, 0u, 0u, 0u};
    write_tile_bytes(api, link.end.chip, coord, TT_PUMP_CLAIM_ADDR, claimed.data(), sizeof(claimed));
    write_tile_bytes(api, link.end.chip, coord, TT_PUMP_STOP_ADDR, stop.data(), sizeof(stop));
    TtPumpResult result{};
    if (!poll_result(api, link.end.chip, coord, TT_ETH_RESULT_ADDR, link.nonce, result,
                     std::chrono::steady_clock::now() + std::chrono::seconds(10))) {
        throw std::runtime_error("npf: " + eth_end_name(link.end) + "'s pump did not end: sent " +
                                 std::to_string(result.sent) + ", credit " + std::to_string(result.credit) +
                                 ", landed " + std::to_string(result.landed));
    }
    hold_eth_ends(api, {link.end});
    return result;
}

// A layer bench's ends. Its rows come in from the host's writes, or on the device by token id (`tokens`, layer
// 0's) or from a link's `lander`; they stay in the chip's DRAM or go on by a link's `sender`. A lander's layer is
// checked against the proxies of what landed in its chip, and what landed against what the chip before holds.
// A layer of a pipeline leaves its start in `starts` once it is loaded and runs `after`, the layers after it; the
// last, which has none, starts them all, itself first, so a lander is up before its sender.
// A table chain's operands: a prompt's token at a position, a token's compressed id, a row of a module's
// lookup's bucket as the tables hold it, and a token's layer 0 inputs as the tokens' table does (TT_NPF_EMBED_BYTES).
struct NpfTableSource {
    std::function<uint32_t(uint32_t prompt, uint32_t position)> token;
    std::function<uint32_t(uint32_t token)> map;
    std::function<Dsv41EngramRow(uint32_t module, uint32_t lookup, uint32_t row)> row;
    std::function<std::vector<uint8_t>(uint32_t token)> embed;
    // The positions after which a prompt's tokens come round, or 0 for tokens that do not.
    uint32_t period = 0u;
    // With it the host lays a table chip's operands whole, its module's lookups' buckets from `lookup` and with
    // `embeds` the tokens' table, in place of the rows the prompts read.
    std::function<void(TtSimApi &api, size_t chip, uint32_t module, uint32_t lookup, bool embeds)> lay = {};
    // A prompt's position's layer 0 inputs (TT_NPF_EMBED_BYTES, marked TT_NPF_ROW_IMAGE) where its token is an
    // image's word (dsv41_image_wire.h): the image's row's, which no table holds. None: prompts with no such word.
    std::function<const uint8_t *(uint32_t prompt, uint32_t position)> image = {};
};
// The layer 0 inputs of the image's row at a prompt's position, whose token is an image's word.
static const uint8_t *npf_table_image(const NpfTableSource &source, uint32_t prompt, uint32_t position) {
    if (!source.image) {
        throw std::runtime_error("npf layer: position " + std::to_string(position) +
                                 "'s id is an image's word, and the prompts' source holds no image's rows");
    }
    return source.image(prompt, position);
}
// A prompt's position's layer 0 inputs: its token's as the tokens' table holds them, or its image's row's.
static std::vector<uint8_t> npf_table_inputs(const NpfTableSource &source, uint32_t prompt, uint32_t position) {
    const uint32_t token = source.token(prompt, position);
    if (!dsv41_image_word_is(int32_t(token))) {
        return source.embed(token);
    }
    const uint8_t *inputs = npf_table_image(source, prompt, position);
    return {inputs, inputs + TT_NPF_EMBED_BYTES};
}
// A table chain's bench's prompts' tokens: prompt `prompt`'s at `position`, the same two passes of `share` rows on.
// Of every 64 positions six are an image's span, each a staged row.
static uint32_t npf_table_bench_token(uint32_t prompt, uint32_t position, uint32_t share) {
    uint32_t x = (prompt * 0x9E3779B1u) ^ (position % (2u * share) * 0x85EBCA77u);
    x ^= x >> 15;
    x *= 0x2C1B3C6Du;
    x ^= x >> 12;
    const uint32_t in_span = position % (2u * share) % 64u;
    return in_span >= 1u && in_span < 7u ? TT_NPF_TOKEN_STAGED + x % TT_NPF_STAGED_ROWS : x % TT_DSV41_VOCAB;
}
// A token's layer 0 inputs in a bench: random streams, BF16 values of a few binades with their sum of squares
// after them, and a random x. A staged row's are marked an image's.
static std::vector<uint8_t> npf_bench_embed_row(uint32_t token) {
    std::vector<uint8_t> row(TT_NPF_STREAMS_BYTES);
    std::mt19937 random(0x70000000u + token);
    uint16_t *record = (uint16_t *)row.data();
    float squares = 0.0f;
    for (uint32_t i = 0; i < TT_DSV41_HC_VALUES; ++i) {
        const uint32_t bits = uint32_t(random());
        record[i] = uint16_t((bits & 0x807Fu) | (124u + (bits >> 8) % 6u) << 7);
        const float value = std::bit_cast<float>(uint32_t(record[i]) << 16);
        squares += value * value;
    }
    std::memcpy(record + TT_DSV41_HC_VALUES, &squares, 4u);
    npf_streams_mark(row.data(), npf_token_staged(token) ? TT_NPF_ROW_IMAGE : 0u);
    const std::vector<uint8_t> x = npf_random_x_rows(1u, 0x60000000u + token);
    row.insert(row.end(), x.begin(), x.end());
    return row;
}
// The bench's own operands: those tokens, the synthetic map and tables, and those inputs.
static NpfTableSource npf_table_bench_source(uint32_t share) {
    return {[share](uint32_t prompt, uint32_t position) { return npf_table_bench_token(prompt, position, share); },
            dsv41_engram_synthetic_map,
            [](uint32_t module, uint32_t lookup, uint32_t row) {
                return dsv41_engram_synthetic_row(module * TT_DSV41_ENGRAM_LOOKUPS + lookup, row);
            },
            npf_bench_embed_row, 2u * share};
}
// Prompt `prompt`'s tokens on a table chain's first chip, as a segment names them.
static uint32_t npf_table_tokens_of(uint32_t prompt) {
    const uint32_t place = prompt / TT_BH_DRAM_CHANNELS, first = npf_table_tokens.places;
    if (place >= first + npf_table_tokens_more.places) {
        throw std::runtime_error("npf: prompt " + std::to_string(prompt) + " passes the bench's tokens");
    }
    return (place < first ? npf_table_tokens.of(place) : npf_table_tokens_more.of(place - first)) |
           prompt % TT_BH_DRAM_CHANNELS;
}
// A bench's passes as a composer lays them: a pass's rows are its segments' in turn, each some prompt's next
// `rows` rows, from `position`. A prompt starts at position 0 and has one segment a pass at most. A session
// store's segment names the rings it takes its window from and leaves it in (npf_bench_ring's numbers), and may
// start where the ring it takes was left, another prompt's: its rows before that are a copy the pass brings.
// With none a prompt has two rings in turn.
constexpr uint32_t npf_no_ring = UINT32_MAX;
struct NpfScheduleSegment {
    uint32_t prompt, rows, position;
    uint32_t ring = npf_no_ring, ring_out = npf_no_ring;
};
using NpfSchedule = std::vector<std::vector<NpfScheduleSegment>>;
// A session store's segment as a schedule has it: its rings by the places' (npf_bench_ring's numbers).
static NpfScheduleSegment npf_store_segment(const NpfReplaySegment &g) {
    return {g.place, g.rows, g.position, npf_bench_place_rings * g.from + g.ring,
            npf_bench_place_rings * g.place + g.ring_out};
}
// `prompts` prompts' equal shares of `share` rows a pass, each prompt a share further on a pass.
static NpfSchedule npf_equal_schedule(uint32_t prompts, uint32_t share, uint32_t passes) {
    NpfSchedule schedule(passes);
    for (uint32_t at = 0; at < passes * prompts; ++at) {
        schedule[at / prompts].push_back({at % prompts, share, at / prompts * share});
    }
    return schedule;
}
// A schedule's segments in order, each with its pass, its first row there, the count of its prompt's before it
// and its rings.
struct NpfSchedulePart {
    uint32_t pass, first, turn, prompt, rows, position, ring, ring_out;
    bool named;
};
using NpfParts = std::vector<NpfSchedulePart>;
static NpfParts npf_schedule_parts(const NpfSchedule &schedule) {
    NpfParts parts;
    std::vector<uint32_t> turns;
    for (uint32_t pass = 0; pass < schedule.size(); ++pass) {
        uint32_t first = 0;
        for (const NpfScheduleSegment &g : schedule[pass]) {
            turns.resize(std::max(turns.size(), size_t(g.prompt) + 1u));
            const uint32_t turn = turns[g.prompt]++;
            const bool named = g.ring != npf_no_ring;
            parts.push_back({pass, first, turn, g.prompt, g.rows, g.position,
                             named ? g.ring : 2u * g.prompt + turn % 2u,
                             named ? g.ring_out : 2u * g.prompt + (turn + 1u) % 2u, named});
            first += g.rows;
        }
    }
    return parts;
}
// The prompts of a schedule's parts, the positions `prompt` has after them (its last segment's end: a session
// store's place may have started over from position 0 for another stream), the most of any prompt, and the
// segments `prompt` has.
static uint32_t npf_parts_prompts(const NpfParts &parts) {
    uint32_t prompts = 0;
    for (const NpfSchedulePart &g : parts) {
        prompts = std::max(prompts, g.prompt + 1u);
    }
    return prompts;
}
static uint32_t npf_parts_reach(const NpfParts &parts, uint32_t prompt) {
    uint32_t reach = 0;
    for (const NpfSchedulePart &g : parts) {
        reach = g.prompt == prompt ? g.position + g.rows : reach;
    }
    return reach;
}
static uint32_t npf_parts_reach(const NpfParts &parts) {
    uint32_t reach = 0;
    for (const NpfSchedulePart &g : parts) {
        reach = std::max(reach, g.position + g.rows);
    }
    return reach;
}
// The ring a prompt's last segment leaves its window in.
static uint32_t npf_parts_ring(const NpfParts &parts, uint32_t prompt) {
    const auto last =
        std::find_if(parts.rbegin(), parts.rend(), [&](const NpfSchedulePart &g) { return g.prompt == prompt; });
    if (last == parts.rend()) {
        throw std::runtime_error("npf: prompt " + std::to_string(prompt) + " has no segment of the schedule");
    }
    return last->ring_out;
}
// Whether every segment starts at a whole `grain` of rows of its pass and of its prompt, and is whole grains.
static bool npf_parts_whole(const NpfParts &parts, uint32_t grain) {
    return std::ranges::all_of(parts, [&](const NpfSchedulePart &g) {
        return g.first % grain == 0u && g.rows % grain == 0u && g.position % grain == 0u;
    });
}
// Row `row` of pass `pass`: its prompt and its position there. And where a prompt's position is: its pass and row.
struct NpfRowPlace {
    uint32_t prompt, position;
};
static NpfRowPlace npf_row_place(const NpfParts &parts, uint32_t pass, uint32_t row) {
    const auto part =
        std::ranges::find_if(parts, [&](const NpfSchedulePart &g) { return g.pass == pass && row - g.first < g.rows; });
    if (part == parts.end()) {
        throw std::runtime_error("npf: row " + std::to_string(row) + " of pass " + std::to_string(pass) +
                                 " is in no segment of the schedule");
    }
    return {part->prompt, part->position + row - part->first};
}
struct NpfRowAt {
    uint32_t pass, row;
};
static NpfRowAt npf_row_at(const NpfParts &parts, uint32_t prompt, uint32_t position) {
    const auto part = std::find_if(parts.rbegin(), parts.rend(), [&](const NpfSchedulePart &g) {
        return g.prompt == prompt && position - g.position < g.rows;
    });
    if (part == parts.rend()) {
        throw std::runtime_error("npf: position " + std::to_string(position) + " of prompt " + std::to_string(prompt) +
                                 " is in no segment of the schedule");
    }
    return {part->pass, part->first + position - part->position};
}
// The entries a pass's rows make at `ratio`, a link's pieces a pass: every pass's the same count.
static uint32_t npf_parts_pass_entries(const NpfParts &parts, uint32_t ratio) {
    std::vector<uint32_t> entries(parts.back().pass + 1u);
    for (const NpfSchedulePart &g : parts) {
        entries[g.pass] += dsv41_rows_new_keys(g.position, g.rows, ratio).keys;
    }
    if (size_t(std::ranges::count(entries, entries[0])) != entries.size()) {
        throw std::runtime_error("npf: a schedule's passes make different counts of entries");
    }
    return entries[0];
}
// The pieces a source's operands go to its scan chip in over a run of `passes` passes of `pass_rows` rows
// (TT_NPF_LINK_SCAN_OPERANDS): a pass's segment table, its quads' operands and each segment's new index chunks.
static uint32_t npf_scan_operand_pieces(const NpfParts &parts, uint32_t pass_rows, uint32_t passes) {
    const uint32_t rounds = parts.back().pass + 1u;
    uint32_t pieces = passes * (1u + npf_link_record_pieces(pass_rows / TT_NPF_SCAN_ROWS, TT_NPF_SCAN_Q_BYTES));
    for (const NpfSchedulePart &g : parts) {
        const Dsv41NewKeys news = dsv41_rows_new_keys(g.position, g.rows, 2u);
        // The run's passes that are the schedule's pass g.pass.
        const uint32_t times = (passes + rounds - 1u - g.pass) / rounds;
        pieces +=
            news.keys ? times * npf_link_record_pieces(dsv41_new_key_chunks(news), TT_DSV41_INDEX_CHUNK_BYTES) : 0u;
    }
    return pieces;
}
// A bench's passes of `pass_rows` rows: `schedule`'s, every one of its `passes` passes, or with none `prompts`
// prompts' equal shares over a round of them (TT_NPF_KEPT_PLACES at most, which a longer run goes round).
static NpfParts npf_bench_schedule(const NpfSchedule *schedule, uint32_t pass_rows, uint32_t passes, uint32_t prompts) {
    const uint32_t rounds = schedule ? passes : std::min(passes, uint32_t(TT_NPF_KEPT_PLACES));
    if (!schedule && (prompts == 0u || pass_rows % prompts)) {
        throw std::runtime_error("npf: a pass of " + std::to_string(prompts) + " prompts' equal shares");
    }
    const NpfParts parts =
        npf_schedule_parts(schedule ? *schedule : npf_equal_schedule(prompts, pass_rows / prompts, rounds));
    std::vector<uint32_t> rows(rounds), reach(prompts), last(prompts, ~0u);
    bool good = (schedule ? schedule->size() : rounds) == rounds && npf_parts_prompts(parts) == prompts;
    for (size_t i = 0; good && i < parts.size(); ++i) {
        const NpfSchedulePart &g = parts[i];
        good = g.pass < rounds && g.rows != 0u && (g.position == reach[g.prompt] || g.position == 0u || g.named) &&
               last[g.prompt] != g.pass;
        rows[g.pass % rounds] += g.rows;
        reach[g.prompt] = g.position + g.rows;
        last[g.prompt] = g.pass;
    }
    if (!good || size_t(std::ranges::count(rows, pass_rows)) != rows.size()) {
        throw std::runtime_error("npf: a schedule's passes are the run's, each its segments' " +
                                 std::to_string(pass_rows) + " rows of " + std::to_string(prompts) +
                                 " prompts, a prompt's one a pass, from where its last ended, from position 0 or "
                                 "from where the ring it names was left");
    }
    return parts;
}
// The passes of a bench's schedule: the run's pass `pass` is its pass `pass` % these.
static uint32_t npf_parts_rounds(const NpfParts &parts) {
    return parts.back().pass + 1u;
}
// Pass `pass`'s segments of a pipeline's bench: each one's prompt's places on every chip, a layer's (its window's
// rings; its tables and its compressor's state, where the bench has caches
// for it) and the table chain's first (its tokens). One table serves the pipeline: it goes down the links from the
// first chip (NpfLinkEnd's header). With `tables` a prompt's tables are in the tables' place it names for it.
static std::vector<TtNpfSegment> npf_parts_segments(const NpfParts &parts, uint32_t pass,
                                                    const std::vector<uint32_t> *tables = nullptr) {
    std::vector<TtNpfSegment> segments;
    for (const NpfSchedulePart &g : parts) {
        if (g.pass != pass) {
            continue;
        }
        const bool held = g.prompt < npf_bench_places;
        segments.push_back(
            {g.first, g.rows, g.position, npf_bench_ring(g.ring), npf_bench_ring(g.ring_out),
             held ? npf_bench.tables.of(tables ? tables->at(g.prompt) : g.prompt) : npf_bench.tables.addr,
             held ? npf_bench.states.of(g.prompt) : 0u, npf_table_tokens_of(g.prompt)});
    }
    return segments;
}

// A chip's units tiles as units in parts of `span` take them (TtNpfPacerJob's unit_parts): the first `tiles`
// workers' indices ordered so that the layout's tile s has its parts at s * span on, one in each of `span` columns
// side by side at the same place down them, so that a part's chain hands its banks down a column no other part's
// take; then the tiles that are no unit's, `spare` of them at least. The layout's tiles are `slots`.
struct NpfUnitOrder {
    std::vector<uint32_t> order;
    uint32_t slots;
};
static NpfUnitOrder npf_unit_order(const std::vector<TensixWorker> &workers, uint32_t tiles, uint32_t span,
                                   uint32_t spare) {
    std::vector<std::vector<uint32_t>> columns;
    for (uint32_t t = 0; t < tiles; ++t) {
        if (t == 0u || workers[t].x != workers[t - 1u].x) {
            columns.emplace_back();
        }
        columns.back().push_back(t);
    }
    NpfUnitOrder made{{}, 0u};
    for (size_t c = 0; c + span <= columns.size(); c += span) {
        size_t rows = columns[c].size();
        for (uint32_t p = 1; p < span; ++p) {
            rows = std::min(rows, columns[c + p].size());
        }
        for (size_t i = 0; i < rows * span && made.order.size() + spare < tiles; ++i) {
            made.order.push_back(columns[c + i % span][i / span]);
        }
    }
    made.slots = uint32_t(made.order.size()) / span;
    made.order.resize(size_t(made.slots) * span);
    std::vector<bool> taken(tiles);
    for (uint32_t t : made.order) {
        taken[t] = true;
    }
    for (uint32_t t = 0; t < tiles; ++t) {
        if (!taken[t]) {
            made.order.push_back(t);
        }
    }
    return made;
}

// A layer's experts into `chip`'s DRAM and their places. Every expert has the one image, at one place a channel: a
// unit reads its expert's channel's. A load's experts have each their own image at their own place.
static std::vector<TtNpfExpert> npf_lay_experts(TtSimApi &api, size_t chip, const NpfFfnWeights &w) {
    const bool one_image = w.images.empty();
    std::vector<TtNpfExpert> places = npf_bench_experts();
    for (TtNpfExpert &place : places) {
        place.addr = one_image ? npf_bench_expert_addr : place.addr;
    }
    for (uint32_t e = TT_DSV41_EXPERTS; !w.shared_up.empty() && e < TT_NPF_EXPERT_PLACES; ++e) {
        places[e].addr |= TT_NPF_EXPERT_WIDE;
    }
    for (uint32_t channel = 0; one_image && channel < TT_BH_DRAM_CHANNELS; ++channel) {
        npf_write_expert(api, chip, places[channel], w.image);
    }
    for (size_t e = 0; e < w.images.size(); ++e) {
        npf_write_expert(api, chip, places.at(e), w.images[e]);
    }
    return places;
}

// A part of a dense stage's stream as a chain of a run in place reads it: its bytes of the unit's stream from `lo`,
// at `at` of the part of a layer's dense banks in its channel.
struct NpfDensePart {
    uint32_t lo, bytes, at;
};
// The parts of a layer's dense stages in place, chain p's of a stage in channel p % 8 (where its head reads), a
// channel's parts one after another: q's front's, q_b's, wo_a's and wo_b's, then a source layer's q's
// compressor's batches and its indexer's dim chunks.
enum : uint32_t {
    npf_dense_q_front,
    npf_dense_q_back,
    npf_dense_oa,
    npf_dense_ob,
    npf_dense_q_compress,
    npf_dense_q_index,
    npf_dense_stages
};
// A source layer's q_b follows its compressor's banks in its unit's stream.
constexpr uint32_t npf_dense_part_lo(uint32_t of, uint32_t lo, bool sourced) {
    return lo + (sourced && of == npf_dense_q_back ? TT_NPF_Q_COMPRESS_BANKS * TT_NPF_Q_FRONT_BANK_BYTES : 0u);
}
struct NpfDenseLay {
    std::vector<NpfDensePart> stage[npf_dense_stages];
    // The address a part's job takes as its unit's stream's in layer `layer`, a source layer's or not, and the
    // part's own there.
    uint32_t stream(uint32_t layer, uint32_t of, uint32_t part, bool sourced = false) const {
        return own(layer, of, part) - npf_dense_part_lo(of, stage[of].at(part).lo, sourced);
    }
    uint32_t own(uint32_t layer, uint32_t of, uint32_t part) const {
        return npf_bench.dense.of(layer) + stage[of].at(part).at;
    }
};
// The lay of a unit's q in `q_front` front parts and `q_back` q_b parts (one: a tile takes the unit whole), wo_a in
// npf_oa_parts and wo_b in its parts of npf_ob_part_jobs jobs.
static NpfDenseLay npf_dense_lay(uint32_t q_front, uint32_t q_back) {
    constexpr uint32_t channels = TT_BH_DRAM_CHANNELS, bank = TT_NPF_DENSE_BANK_BYTES;
    constexpr uint32_t front_job_banks = TT_NPF_Q_FRONT_JOBS * TT_NPF_Q_FRONT_JOB_BANKS;
    constexpr uint32_t chunk_banks = TT_NPF_Q_B_CHUNK_JOBS * TT_NPF_Q_B_JOB_BANKS;
    constexpr uint32_t oa_part_bytes =
        npf_oa_part_sections * (TT_DSV41_WO_A_JOBS / TT_NPF_OA_GROUP_SECTIONS * TT_NPF_OA_JOB_BANKS) * bank;
    constexpr uint32_t ob_part_bytes = npf_ob_part_jobs * TT_NPF_OB_JOB_BANKS * bank;
    NpfDenseLay lay;
    uint32_t next[channels] = {};
    const auto add = [&](uint32_t of, uint32_t lo, uint32_t bytes) {
        uint32_t &at = next[lay.stage[of].size() % channels];
        lay.stage[of].push_back({lo, bytes, at});
        at += bytes;
        if (at > npf_bench.dense.span) {
            throw std::runtime_error("npf in place: a channel's parts of a layer's dense banks pass their place");
        }
    };
    if (q_back == 1u) {
        add(npf_dense_q_front, 0u, npf_q_unit_bytes(false));
    }
    const uint32_t front_each = TT_DSV41_BLOCK_CHIPS / q_front, back_each = TT_DSV41_ATTN_CHUNKS / q_back;
    for (uint32_t i = 0; q_back != 1u && i < q_front; ++i) {
        add(npf_dense_q_front, npf_q_bank_at(i * front_each * front_job_banks, false),
            front_each * front_job_banks * TT_NPF_Q_FRONT_BANK_BYTES);
    }
    for (uint32_t i = 0; q_back != 1u && i < q_back; ++i) {
        add(npf_dense_q_back, npf_q_bank_at(TT_NPF_Q_FRONT_BANKS + i * back_each * chunk_banks, false),
            back_each * chunk_banks * TT_NPF_Q_B_BANK_BYTES);
    }
    for (uint32_t i = 0; i < npf_oa_parts; ++i) {
        add(npf_dense_oa, i * oa_part_bytes, oa_part_bytes);
    }
    for (uint32_t i = 0; i < TT_NPF_OB_JOBS / npf_ob_part_jobs; ++i) {
        add(npf_dense_ob, i * ob_part_bytes, ob_part_bytes);
    }
    constexpr uint32_t dim_banks = TT_DSV41_BLOCK_CHIPS * TT_NPF_Q_B_JOB_BANKS;
    for (uint32_t i = 0; q_back != 1u && i < npf_q_compress_chains; ++i) {
        add(npf_dense_q_compress, npf_q_compress_chain_lo(i), npf_q_compress_chain_bytes);
    }
    for (uint32_t i = 0; q_back != 1u && i < TT_DSV41_INDEX_Q_JOBS; ++i) {
        add(npf_dense_q_index, npf_q_bank_at(npf_q_front_banks(true) + TT_NPF_Q_B_BANKS + i * dim_banks, true),
            dim_banks * TT_NPF_Q_B_BANK_BYTES);
    }
    return lay;
}

// Engram's add's weights of a module: its wkv tiles' banks (TT_NPF_WKV_UNIT_BANKS, a job's sections a lookup each)
// and its gate weights, a place's [chunk][stream][TT_DSV41_MHC_COLS] in turn.
struct NpfEngramWeights {
    std::vector<uint8_t> wkv;
    std::vector<float> gate;
};
// A chunk's layer's kind in place: a window layer attends its window alone, a reuse layer a selection of main KV
// entries too, and a source layer makes the entries and the selection that it and the reuse layers after it attend.
// A scan layer selects again in the entries of the source before it by its own index q, for itself and the reuse
// layers after it: its q unit is a source's in form, its compressor's banks zeros that no tile is given.
enum class NpfLayerKind {
    window,
    reuse,
    source,
    scan
};
// A layer's weights of a run in place whose laps are a chunk's layers: its FFN half's (the images of the experts a
// chip holds, or the one image), its attention's (with no sinks it takes those the bench draws), its RoPE kind,
// and where its routed experts lie over the run's chips.
struct NpfChunkLayer {
    NpfFfnWeights ffn;
    NpfAttnWeights attn;
    uint32_t rope = dsv41_rope_yarn;
    NpfPlacement placement;
    NpfLayerKind kind = NpfLayerKind::reuse;
    // A chunk's first layer whose rows come in by token id from the tokens' table (NpfLayerEnds' tables).
    bool tokens = false;
    // Engram's add after the layer's last site, to the rows that go on to the next layer, or none.
    NpfEngramWeights engram;
    // Copies of its experts that the device casts under the laps (NpfInplaceRun's cast_copies), not in `placement`.
    std::vector<NpfCopy> cast = {};
};
// The cache layer of a run in place, the layer after a chunk's last: its attention's weights, of which a chip takes
// its q unit's compressor's banks, its norms and its compress tile's, and its RoPE kind.
struct NpfCacheLayer {
    NpfAttnWeights attn;
    uint32_t rope = dsv41_rope_yarn;
};
// A position's ids as the host posts them to the halves tiles (npf_engram.h, TT_NPF_ENGRAM_IDS_BYTES).
using NpfEngramIds = std::array<uint32_t, TT_DSV41_ENGRAM_NGRAM>;
// A chunk's layers' weights from elsewhere than the bench's draws: layer l's as every chip takes them, with every
// routed expert's image where `every` (the layer the proxies check) and none else; and a routed expert's image of
// layer l, for the chip that holds it.
struct NpfChunkSource {
    std::function<NpfChunkLayer(uint32_t l, bool every)> layer;
    std::function<std::vector<uint8_t>(uint32_t l, uint32_t expert)> image;
    // The tokens of a chunk whose rows come in by token id (NpfChunkLayer's tokens), and each one's layer 0 inputs.
    const struct NpfTableSource *tables = nullptr;
    // The ids of the position `position` of the prompt `prompt` for Engram's lookups on the device (NpfLayerEnds'
    // engram_ids), or none: the chunk's layers then have no add.
    std::function<NpfEngramIds(uint32_t prompt, uint32_t position)> ids;
    // The cache layer after the chunk's last, or none: the run then leaves no entries of it.
    std::function<NpfCacheLayer()> cache = nullptr;
};

// Engram's lookups in place (npf_engram.h): `chip`'s halves of module `module` in the order of their places, each
// its lookup, its part, its place of the tables' store and its slot among them.
static std::vector<TtNpfHalf> npf_chip_halves(uint32_t chip, uint32_t module) {
    std::vector<TtNpfHalf> halves;
    for (uint32_t place = 0; place < TT_NPF_ENGRAM_HALF_PLACES; ++place) {
        const uint32_t half = place * TT_EP32_CHIPS + chip;
        if (half / 2u / TT_DSV41_ENGRAM_LOOKUPS != module) {
            continue;
        }
        halves.push_back({half / 2u % TT_DSV41_ENGRAM_LOOKUPS, half % 2u, npf_bench.engram_tables.of(place),
                          uint32_t(halves.size())});
    }
    return halves;
}
// A halves tile's operands in L1: its stores, the module's hash, its cycles and its work area.
struct NpfHalvesPlace {
    uint32_t stores, hash, cycles, work;
};
static NpfHalvesPlace npf_halves_place() {
    NpfHalvesPlace at{};
    at.stores = TT_EP32_INPUT_ADDR;
    at.hash = at.stores + uint32_t(sizeof(TtNpfStores));
    at.cycles = at.hash + (uint32_t(sizeof(TtDsv41EngramHash)) + 63u) / 64u * 64u;
    at.work = at.cycles + 64u;
    if (at.work + npf_halves_work_bytes > TT_EP32_OUTPUT_END) {
        throw std::runtime_error("npf: a halves tile's operands pass the end of L1");
    }
    return at;
}
// Loads the held tile `worker` as a halves tile (TtNpfHalvesJob) of the chip's `halves` of the module whose hash
// is `hash`, for the request's `homes` homes of `rows` rows from `first`, the chunk's ids at `ids_addr`, the
// chip's own home `own` and its blocks of the module at `in_addr`, and returns its job, refused here as its
// firmware would refuse it.
static TtNpfHalvesJob npf_halves_load(TtSimApi &api, size_t chip, const TensixWorker &worker, const TtNpfStores &stores,
                                      const TtDsv41EngramHash &hash, const std::vector<TtNpfHalf> &halves,
                                      uint32_t first, uint32_t homes, uint32_t rows, uint32_t ids_addr, uint32_t own,
                                      uint32_t in_addr) {
    const NpfHalvesPlace at = npf_halves_place();
    if (rows == 0u || rows % TT_NPF_ENGRAM_PIECE_ROWS || rows > TT_NPF_ENGRAM_HOME_ROWS || homes == 0u ||
        first + homes > TT_EP32_CHIPS || halves.empty() || halves.size() > TT_NPF_ENGRAM_MODULE_HALVES ||
        own >= TT_EP32_CHIPS || (ids_addr | in_addr) % 64u) {
        throw std::runtime_error("npf: a halves tile takes homes of the request, whole pieces of rows each, for "
                                 "its chip's one or two halves of a module");
    }
    npf_l1_write(api, chip, worker.coord, at.stores, &stores, sizeof(stores));
    npf_l1_write(api, chip, worker.coord, at.hash, &hash, sizeof(hash));
    TtNpfHalvesJob job{ep32_nonce(),
                       0u,
                       TT_EP32_KIND_NPF_HALVES,
                       first,
                       homes,
                       rows,
                       at.stores,
                       at.hash,
                       ids_addr,
                       npf_bench.engram_out.addr,
                       at.work,
                       at.cycles,
                       own,
                       in_addr,
                       uint32_t(halves.size()),
                       {}};
    std::ranges::copy(halves, job.half);
    return job;
}
// The blocks' cast of a module's lap of `cross`'s chip, one request over the homes of `rows` rows: each of the
// chip's halves' staged blocks of module `module` to its home, a piece a piece of the cast, to land in the home's
// blocks of the module (block 2 * lookup + part), then a lane's mark `mark` to that home's blocks gate. The chip's
// own home's blocks its halves tiles lay themselves. Cast tile t's list goes in channel t of the lists' place `n`,
// the run's n-th module's lap's, a pump's pieces one tile's. A piece a home in turn, from the home after this chip
// on: a home's pieces all at once from every chip would queue at its links.
static uint32_t npf_blocks_list_addr(uint32_t n) {
    if (n >= npf_bench.engram_lists.places) {
        throw std::runtime_error("npf cast: module's lap " + std::to_string(n) + " passes the blocks' lists");
    }
    return npf_bench.engram_lists.of(n);
}
static void npf_blocks_lists(TtSimApi &api, size_t chip, const NpfCross &cross, uint32_t module, uint32_t rows,
                             uint32_t mark, uint32_t n) {
    constexpr uint32_t lanes = EthGrid::lanes, channels = TT_BH_DRAM_CHANNELS, piece = TT_NPF_ENGRAM_PIECE_BYTES;
    const uint32_t marks = npf_pacer_marks_at(npf_pacer_place().marks, npf_gate_blocks);
    const std::vector<TtNpfHalf> halves = npf_chip_halves(cross.chip, module);
    std::vector<std::vector<TtNpfCastEntry>> lists(cross.casts);
    const uint32_t homes = uint32_t(cross.order.size()), pieces = rows / TT_NPF_ENGRAM_PIECE_ROWS;
    const auto add = [&](uint32_t to, uint32_t lane, uint32_t from, uint32_t addr, uint32_t bytes, uint32_t meta) {
        const uint32_t q = cross.pumps.next[lane][to];
        lists[q % cross.casts].push_back({from, addr, bytes / 64u, q, tt_pump_route(to, lane, TT_EP32_PUMP_GRID), meta,
                                          tt_pump_place_kind(bytes), 1u << to});
    };
    // The homes but this chip's, from the one after it on.
    const auto others = [&](const auto &each) {
        for (uint32_t after = 1; after < homes; ++after) {
            const uint32_t home = (cross.place + after) % homes;
            each(home, cross.order[home]);
        }
    };
    for (uint32_t i = 0; i < halves.size() * pieces; ++i) {
        const TtNpfHalf &half = halves[i / pieces];
        const uint32_t at = i % pieces * piece, held = 2u * half.lookup + half.part;
        others([&](uint32_t home, uint32_t to) {
            const uint32_t staged = half.slot * TT_EP32_CHIPS + home;
            add(to, i % lanes, npf_cast_from(staged % channels, i / lanes % 2u),
                npf_bench.engram_out.addr + npf_engram_block_at(staged) + at, piece,
                tt_pump_place_meta(held % channels, npf_bench.engram_in.of(module) + npf_engram_block_at(held) + at));
        });
    }
    others([&](uint32_t, uint32_t to) {
        for (uint32_t lane = 0; lane < lanes; ++lane) {
            add(to, lane, TT_NPF_CAST_WORD, mark, 64u,
                tt_pump_place_meta(TT_EP32_PUMP_PLACE_TILES, marks + (cross.chip * lanes + lane) * 64u));
        }
    });
    for (uint32_t t = 0; t < cross.casts; ++t) {
        std::vector<uint32_t> image(16u);
        image[0] = uint32_t(lists[t].size());
        const uint32_t *words = (const uint32_t *)lists[t].data();
        image.insert(image.end(), words, words + lists[t].size() * sizeof(TtNpfCastEntry) / 4u);
        image.resize((image.size() + 15u) / 16u * 16u);
        if (image.size() * 4u > npf_bench.engram_lists.span) {
            throw std::runtime_error("npf cast: a blocks' list passes its place");
        }
        write_tile_bytes(api, chip, dram_endpoint(t, 1u).coord, npf_blocks_list_addr(n), image.data(),
                         image.size() * 4u);
    }
}
// A block of Engram's lookups as a chip's DRAM holds it: the rows of home `home` in the half (`lookup`, `part`),
// in channel `channel` at `addr`.
struct NpfEngramBlock {
    uint32_t lookup, part, home, channel, addr;
};
// `chip`'s blocks `blocks` of module `module`, each a home's `rows` rows, against the lookups' turn's proxy
// (npf_engram_block_fill): each piece's marks' line whole and every marked row, by the ids of a home's row
// (`ids_of`) and `tables`' rows. Returns the blocks as read, and in `marked` the rows marked in them; a block
// unlike is refused, `what` its name.
static std::vector<std::vector<uint8_t>>
npf_check_engram_blocks(TtSimApi &api, size_t chip, const NpfTableSource &tables, uint32_t module, uint32_t rows,
                        const std::vector<NpfEngramBlock> &blocks, const char *what,
                        const std::function<NpfEngramIds(uint32_t home, uint32_t row)> &ids_of, uint32_t &marked_rows) {
    const Dsv41EngramLayout layout = dsv41_engram_layout();
    const uint32_t bytes = npf_engram_block_bytes(rows);
    // A chip's DRAM is read by one thread; the proxies then run side by side.
    std::vector<std::vector<uint8_t>> got(blocks.size(), std::vector<uint8_t>(bytes));
    for (size_t n = 0; n < got.size(); ++n) {
        read_tile_bytes(api, chip, dram_endpoint(blocks[n].channel, 1u).coord, blocks[n].addr, got[n].data(), bytes);
    }
    std::vector<uint32_t> marked(got.size());
    std::vector<size_t> unlike(got.size(), bytes);
    host_parallel(got.size(), [&](size_t n) {
        const NpfEngramBlock &half = blocks[n];
        std::vector<NpfEngramIds> ids(rows);
        for (uint32_t r = 0; r < rows; ++r) {
            ids[r] = ids_of(half.home, r);
        }
        Dsv41EngramRow held;
        std::vector<uint8_t> want = got[n];
        npf_engram_block_fill(
            layout.hash[module], half.lookup, half.part, rows, [&](uint32_t r) { return ids[r].data(); },
            [&](uint32_t g) {
                held = tables.row(module, half.lookup, g);
                return held.data();
            },
            want.data());
        unlike[n] = size_t(std::ranges::mismatch(want, got[n]).in1 - want.begin());
        for (uint32_t r = 0; r < rows; ++r) {
            const uint32_t bit = r % TT_NPF_ENGRAM_PIECE_ROWS;
            marked[n] += want[npf_engram_block_mark(r) + bit / 8u] >> bit % 8u & 1u;
        }
    });
    for (size_t n = 0; n < got.size(); ++n) {
        if (unlike[n] == bytes) {
            continue;
        }
        const NpfEngramBlock &half = blocks[n];
        const size_t in_piece = unlike[n] % TT_NPF_ENGRAM_PIECE_BYTES;
        throw std::runtime_error(
            "npf layer: chip " + std::to_string(chip) + "'s " + what + " block of module " + std::to_string(module) +
            "'s lookup " + std::to_string(half.lookup) + ", part " + std::to_string(half.part) + ", for home " +
            std::to_string(half.home) + " is not the proxy's from byte " + std::to_string(unlike[n]) + ": piece " +
            std::to_string(unlike[n] / TT_NPF_ENGRAM_PIECE_BYTES) +
            (in_piece < 64u ? "'s marks" : "'s row " + std::to_string((in_piece - 64u) / TT_DSV41_ENGRAM_ROW_BYTES)));
    }
    marked_rows = std::accumulate(marked.begin(), marked.end(), 0u);
    return got;
}
// A chip's staged blocks of module `module` for the request's other homes (its own home `own`'s it lays in place),
// and its own home's blocks of the module, every half's, as the casts and its halves tiles leave them.
static std::vector<NpfEngramBlock> npf_engram_staged_blocks(uint32_t chip, uint32_t module, uint32_t homes,
                                                            uint32_t own) {
    std::vector<NpfEngramBlock> blocks;
    for (const TtNpfHalf &half : npf_chip_halves(chip, module)) {
        for (uint32_t home = 0; home < homes; ++home) {
            const uint32_t block = half.slot * TT_EP32_CHIPS + home;
            if (home != own) {
                blocks.push_back({half.lookup, half.part, home, block % TT_BH_DRAM_CHANNELS,
                                  npf_bench.engram_out.addr + npf_engram_block_at(block)});
            }
        }
    }
    return blocks;
}
static std::vector<NpfEngramBlock> npf_engram_home_blocks(uint32_t module, uint32_t own) {
    std::vector<NpfEngramBlock> blocks;
    for (uint32_t block = 0; block < 2u * TT_DSV41_ENGRAM_LOOKUPS; ++block) {
        blocks.push_back({block / 2u, block % 2u, own, block % TT_BH_DRAM_CHANNELS,
                          npf_bench.engram_in.of(module) + npf_engram_block_at(block)});
    }
    return blocks;
}

// The places of layer `layer`'s experts of `ffn` on the run's chip `of` in place, the routed ones `placement`'s.
static std::vector<TtNpfExpert> npf_inplace_experts_of(const NpfFfnWeights &ffn, uint32_t of, uint32_t layer,
                                                       const NpfPlacement &placement) {
    return npf_inplace_experts(of, layer, ffn.images.empty(), !ffn.shared_up.empty(), placement);
}
// A part of what the host lays once in a chip's DRAM in place and the laps only read: `size` bytes of the store
// `store` of `layer` (a layer, an add's slot or a table's place) in channel `channel` at `addr`. A lay's parts go
// to a visit, which writes them (npf_laid_write) or reads the chip back against them (npf_laid_check).
struct NpfLaid {
    const char *store;
    uint32_t layer, channel, addr;
    const void *data;
    size_t size;
};
using NpfLaidVisit = std::function<void(const NpfLaid &)>;
static NpfLaidVisit npf_laid_write(TtSimApi &api, size_t chip) {
    return [&api, chip](const NpfLaid &laid) {
        write_tile_bytes(api, chip, dram_endpoint(laid.channel, 1u).coord, laid.addr, laid.data, laid.size);
    };
}
// What a read-back of the laid stores found (--check-laid 1): the bytes read, those unlike, and a line a part
// with unlike bytes.
struct NpfLaidReport {
    std::mutex lock;
    uint64_t read = 0, unlike = 0;
    std::map<std::string, uint64_t> stores;
    std::vector<std::string> lines;
};
// Reads `chip`'s DRAM back against a lay's parts into `report`.
static NpfLaidVisit npf_laid_check(TtSimApi &api, size_t chip, NpfLaidReport &report) {
    return [&api, chip, &report](const NpfLaid &laid) {
        std::vector<uint8_t> got(laid.size);
        read_tile_bytes(api, chip, dram_endpoint(laid.channel, 1u).coord, laid.addr, got.data(), got.size());
        const uint8_t *want = (const uint8_t *)laid.data;
        uint64_t unlike = 0;
        size_t first = laid.size, last = 0;
        for (size_t i = 0; i < laid.size; ++i) {
            if (got[i] != want[i]) {
                ++unlike;
                first = std::min(first, i);
                last = i;
            }
        }
        const std::lock_guard<std::mutex> held(report.lock);
        report.read += laid.size;
        report.stores[laid.store] += laid.size;
        report.unlike += unlike;
        if (unlike) {
            char line[256];
            std::snprintf(line, sizeof(line),
                          "chip %zu, %s %u, channel %u at 0x%08x: %llu of %zu bytes unlike, offsets 0x%zx to 0x%zx",
                          chip, laid.store, laid.layer, laid.channel, laid.addr, (unsigned long long)unlike, laid.size,
                          first, last);
            report.lines.push_back(line);
        }
    };
}
// A read-back's result in a line, the bytes read by store; refuses a run with a byte unlike.
static void npf_laid_report(const char *what, uint32_t chips, const NpfLaidReport &report, double seconds) {
    std::string stores;
    for (const auto &[store, bytes] : report.stores) {
        char text[96];
        std::snprintf(text, sizeof(text), "%s %s %.2f GB", stores.empty() ? "" : ",", store.c_str(),
                      double(bytes) * 1e-9);
        stores += text;
    }
    std::printf("npf in place, %s read back on %u chips after the run against what was laid:%s; %.1f GB in %.0f s, "
                "%llu bytes unlike\n",
                what, chips, stores.c_str(), double(report.read) * 1e-9, seconds, (unsigned long long)report.unlike);
    if (report.unlike == 0u) {
        return;
    }
    std::string text = "npf in place: " + std::to_string(report.unlike) + " laid bytes are not as laid after the run";
    for (size_t i = 0; i < report.lines.size() && i < 64u; ++i) {
        text += "\n  " + report.lines[i];
    }
    throw std::runtime_error(text);
}

// A store by record as npf_write_records lays it at `addr` (record i of `bytes` in channel i mod the channels): a
// channel's records to `visit`.
static void npf_records_laid(const char *store, uint32_t layer, uint32_t addr, const std::vector<uint8_t> &records,
                             uint32_t bytes, const NpfLaidVisit &visit) {
    if (records.size() % bytes) {
        throw std::runtime_error(std::string("npf in place: ") + store + " is not whole records");
    }
    for (uint32_t channel = 0; channel < bh_dram_channels && size_t(channel) * bytes < records.size(); ++channel) {
        std::vector<uint8_t> of_channel;
        for (size_t i = channel; i * bytes < records.size(); i += bh_dram_channels) {
            of_channel.insert(of_channel.end(), records.begin() + i * bytes, records.begin() + (i + 1u) * bytes);
        }
        visit({store, layer, channel, addr, of_channel.data(), of_channel.size()});
    }
}

// Layer `layer`'s sites' planes and, with `attn`, its dense banks by the chains' parts (`lay`) as a chip holds
// them in place: each part to `visit`.
static void npf_layer_laid(uint32_t layer, const NpfFfnWeights &ffn, const NpfAttnWeights *attn, const NpfDenseLay &lay,
                           const NpfLaidVisit &visit) {
    constexpr uint32_t groups = TT_DSV41_BLOCK_CHIPS, channels = TT_BH_DRAM_CHANNELS;
    for (uint32_t at = 0; at < 2u * groups; ++at) {
        const std::vector<uint16_t> &planes = ffn.held[at / groups].at(at % groups);
        visit({"sites' planes", layer, at % groups, npf_bench.planes.of(2u * layer + at / groups), planes.data(),
               planes.size() * 2u});
    }
    const std::vector<uint8_t> *banks[npf_dense_stages] = {attn ? &attn->q : nullptr,  attn ? &attn->q : nullptr,
                                                           attn ? &attn->oa : nullptr, attn ? &attn->ob : nullptr,
                                                           attn ? &attn->q : nullptr,  attn ? &attn->q : nullptr};
    const bool sourced = attn && attn->q.size() == npf_q_unit_bytes(true);
    for (uint32_t n = 0; attn && n < npf_dense_stages; ++n) {
        const bool of_source = n == npf_dense_q_compress || n == npf_dense_q_index;
        for (uint32_t p = 0; (sourced || !of_source) && p < lay.stage[n].size(); ++p) {
            const NpfDensePart &part = lay.stage[n][p];
            const size_t from = npf_dense_part_lo(n, part.lo, sourced);
            if (from + part.bytes > banks[n]->size()) {
                throw std::runtime_error("npf in place: a dense stage's part passes its unit's banks");
            }
            visit({"dense banks", layer, p % channels, lay.own(layer, n, p), banks[n]->data() + from, part.bytes});
        }
    }
}

// Layer `layer`'s experts as the run's chip `of` holds them in place at their places (`placement`), each a striped
// image's channels' parts (npf_expert_parts): each part to `visit`. An expert `ffn` has no image of is `image`'s.
using NpfExpertImage = std::function<std::vector<uint8_t>(uint32_t expert)>;
static void npf_layer_experts_laid(uint32_t of, uint32_t layer, const NpfFfnWeights &ffn,
                                   const NpfPlacement &placement, const NpfExpertImage &image,
                                   const NpfLaidVisit &visit) {
    constexpr uint32_t channels = TT_BH_DRAM_CHANNELS;
    const bool one_image = ffn.images.empty();
    const std::vector<TtNpfExpert> places = npf_inplace_experts_of(ffn, of, layer, placement);
    for (uint32_t e = 0; e < (one_image ? channels : TT_NPF_EXPERT_PLACES); ++e) {
        if (places[e].addr == 0u) {
            continue;
        }
        const bool held = one_image || !ffn.images.at(e).empty();
        const std::array<std::vector<uint8_t>, channels> parts =
            npf_expert_parts(places[e].channel, places[e].addr & TT_NPF_EXPERT_WIDE,
                             one_image ? ffn.image : held ? ffn.images[e] : image(e));
        for (uint32_t channel = 0; channel < channels; ++channel) {
            visit({"experts' slots", layer, channel, places[e].addr & ~63u, parts[channel].data(),
                   parts[channel].size()});
        }
    }
}

// Layer `layer`'s weights into `chip`'s DRAM in place, the run's chip `of`: its experts at their places
// (`placement`) where the map has them (npf_inplace_expert_layers), its sites' planes, and with `attn` its dense
// banks by the chains' parts (`lay`). An expert `ffn` has no image of is `image`'s.
static void npf_lay_layer_weights(TtSimApi &api, size_t chip, uint32_t of, uint32_t layer, const NpfFfnWeights &ffn,
                                  const NpfPlacement &placement, const NpfAttnWeights *attn, const NpfDenseLay &lay,
                                  const NpfExpertImage &image = nullptr) {
    if (layer < npf_inplace_expert_layers) {
        npf_layer_experts_laid(of, layer, ffn, placement, image, npf_laid_write(api, chip));
    }
    npf_layer_laid(layer, ffn, attn, lay, npf_laid_write(api, chip));
}

// Engram's wkv banks of the run's add `slot` as a chip holds them in place, its chains' parts over the channels
// (npf_wkv_chain_at): each channel's to `visit`.
static void npf_engram_wkv_laid(uint32_t slot, const NpfEngramWeights &w, const NpfLaidVisit &visit) {
    if (slot >= TT_DSV41_ENGRAM_MODULES || w.wkv.size() != size_t(TT_NPF_WKV_UNIT_BANKS) * TT_NPF_DENSE_BANK_BYTES ||
        w.gate.size() != TT_DSV41_MHC_STREAMS * TT_DSV41_DIM) {
        throw std::runtime_error("npf in place: Engram's add " + std::to_string(slot) +
                                 " passes the map's or its weights are not its wkv tiles' banks and its gate's");
    }
    for (uint32_t channel = 0; channel < TT_BH_DRAM_CHANNELS; ++channel) {
        std::vector<uint8_t> bytes;
        for (uint32_t chain = channel; chain < npf_wkv_chains; chain += TT_BH_DRAM_CHANNELS) {
            const auto from = w.wkv.begin() + size_t(npf_wkv_chain_job(chain)) * npf_wkv_job_bytes;
            bytes.insert(bytes.end(), from, from + size_t(npf_wkv_chain_jobs(chain)) * npf_wkv_job_bytes);
        }
        visit({"Engram's wkv banks", slot, channel, npf_bench.wkv_weights.of(slot), bytes.data(), bytes.size()});
    }
}
// Engram's wkv banks of the run's add `slot` into `chip`'s DRAM in place.
static void npf_lay_engram_wkv(TtSimApi &api, size_t chip, uint32_t slot, const NpfEngramWeights &w) {
    npf_engram_wkv_laid(slot, w, npf_laid_write(api, chip));
}

// The cache layer's compressor's banks as a chip holds them in place (npf_q_compress_chains): each chain's to
// `visit`.
static void npf_cache_laid(const NpfCacheLayer &cache, const NpfLaidVisit &visit) {
    if (cache.attn.q.size() != npf_q_unit_bytes(true)) {
        throw std::runtime_error("npf in place: the cache layer's q unit's banks are not a source layer's");
    }
    for (uint32_t chain = 0; chain < npf_q_compress_chains; ++chain) {
        visit({"cache layer's banks", 0u, chain, npf_bench.cache_weights.addr,
               cache.attn.q.data() + npf_q_compress_chain_lo(chain), npf_q_compress_chain_bytes});
    }
}
// The cache layer's compressor's banks into `chip`'s DRAM in place.
static void npf_lay_cache(TtSimApi &api, size_t chip, const NpfCacheLayer &cache) {
    npf_cache_laid(cache, npf_laid_write(api, chip));
}

// The shares of the shared expert's units with units in `unit_parts` parts: of twice a routed one's banks, two
// while a share's down parts are still whole quarters of the records.
constexpr uint32_t npf_shared_shares(uint32_t unit_parts) {
    return unit_parts && npf_unit_down_parts(unit_parts) <= 2u ? 2u : 1u;
}
// A layout's units in `unit_parts` parts: the shared expert's shares, and the units of a lap the bench's hidden
// records hold.
static void npf_layout_parts(TtNpfLayout &layout, uint32_t unit_parts) {
    layout.shared_shares = npf_shared_shares(unit_parts);
    layout.hidden_units = unit_parts ? npf_bench_hidden_units : 0u;
}

struct NpfLayerEnds {
    bool dual = false;
    std::function<double()> load_wide = {};
    bool tokens = false;
    // In place: the chip's tiles all program tiles of the layer's stages, a pass a lap (TtNpfProgramJob).
    bool inplace = false;
    // In place, the units in this many up parts (TtNpfPacerJob's unit_parts), or 0 for whole units.
    uint32_t unit_parts = 0;
    // In place, the chains a chip streams at once at the most (TtNpfLayout's round_chains), or 0 for no bound.
    uint32_t round_chains = 0;
    // In place, the bench's reproducer of a chip's stop (TtNpfLayout's odd_banks_noc1): never set in service.
    bool odd_banks_noc1 = false;
    // In place across chips with units in parts, the pieces a go of a copy tile's cast of the experts' copies
    // (npf_copy_list_addr), under the down parts on the tiles past the units'; 0: none is cast. A request's first
    // chunk's laps, which have the room of their busiest home's rounds, and with `layers` the later chunks' own.
    // The run's laps are requests of `copy_request_laps` one after another.
    uint32_t copy_budget = 0, copy_budget_later = 0, copy_request_laps = 0;
    // In place across chips with a chunk's laps its layers: the host posts the chunks one at a time
    // (NpfPacerExperts' posted) and a lap's cast plans take the layer's table set its post names (NpfTableSets).
    bool table_sets = false;
    // In place with a chunk's laps its layers: the host posts the chunks one at a time, each with its own in DRAM
    // written before its post (NpfCrossLap's chunk), so the run's chunks are requests' as they come.
    bool chunks_posted = false;
    // In place, a request from layer 0's tokens: a chunk's lap 0 has npf_pull_tiles pullers (TtNpfPullJob) in its
    // embed turn, which lay the lists the host gives them of a held state (TT_LAB_LAY_PULL=1).
    bool pull = false;
    // In place with a chunk's laps its layers: the host's posts name their laps, some of a chunk's (NpfPacerExperts'
    // chunk_laps), and a chunk of the programs' table holds this many laps, its layers' and then idle ones that no
    // post names; 0: no post names laps. A run of posted chunks is one of these.
    uint32_t chunk_laps = 0;
    // With posts that name their laps: the last laps of a chunk's `layers` that are the upper layers', the layers
    // past the encoder's, after whose last lap the cache layer's turns run. Only a request's last chunk's posts
    // name them, and a checked run's last chunk's name `upper_run` of them, the last of which is the lap checked.
    uint32_t upper_laps = 0, upper_run = 0;
    // With chunks_posted, the chunks of a request at the most, whose positions the RoPE tables reach. A checked run's
    // request is that many chunks, the last of them the last posted, to the table's last chunk, with the end `end`.
    uint32_t request_chunks = 0;
    // In place, one request over the homes: a chunk is this many laps, its layers in turn, a layer's rows as the
    // layer before left them and a chunk's first the host's; 0 for every lap a chunk of one layer.
    uint32_t layers = 0;
    // With `layers`, each layer's weights for this chip in place of one layer's for every lap; `laid` when they are
    // in the chip's DRAM already (npf_lay_layer_weights).
    std::function<const struct NpfChunkLayer &(uint32_t layer)> layer_weights;
    bool laid = false;
    // With `layers`, the cache layer after a chunk's last, its banks laid (npf_lay_cache): two turns after the last
    // layer's lap make its entries and index keys of the rows that layer left, each home's own into its pages of
    // the slot after the sources', and a third casts them to every other home's. The rows that layer left are kept,
    // a place a chunk of the programs' table by its parity (NpfBenchMap's x_kept). None: no such turns.
    const struct NpfCacheLayer *cache = nullptr;
    // With `layers`, a request over the homes by token: its end, positions from its first, inside the run's last
    // chunk or at that chunk's end (0: there). The chunk runs whole; an end inside it has each layer's ring at the
    // end cast to the home after the end's (npf_end_ring).
    uint32_t end = 0;
    // With `layers`, a request over the homes by token that is not posted: the position of its first chunk's first
    // row. 0, or the start of a turn begun from a held state (npf_start_floor), whose first home then reads its
    // carry as the host laid it before the run's start. A posted chunk's is its post's.
    uint32_t start = 0;
    // A test's, of a run not posted: the rows of the run's last chunk before this one do not count in its laps'
    // expert stages (TtNpfCounted), as its rows from the end on do not.
    uint32_t count_from = 0;
    // With `layers`, a run not posted of one chunk that is several requests' (NpfChunkPart), each from position 0 or
    // a turn's start to its own end (no `start` or `end` of the run's), the prompt of its place among them; not
    // checked, since the proxies hold one request over the homes. Empty: one request's.
    std::vector<NpfChunkPart> packed;
    // Where the chip's read-back of what its own bench laid goes after the run: its RoPE tables and wk's strips.
    NpfLaidReport *laid_report = nullptr;
    // In place, the run goes round its passes this many times (TtNpfProgramJob's period): the same chunks again,
    // an even count of them, the last round's last lap the one checked.
    uint32_t rounds = 1;
    // In place across chips: the chip is one of a run's, its rows' experts on all of them.
    const struct NpfCross *cross = nullptr;
    const NpfLinkEnd *lander = nullptr, *sender = nullptr;
    // The wkv tiles of Engram's add for the layer after this one, on the rows as they leave, or 0: random x
    // records, wkv banks and gate weights, and as many site tiles again as a site's. Their chains are `wkv_chain`
    // tiles, or with 0 the bench's length.
    // The stage is `wkv_lanes` lanes of them (TtNpfStage).
    uint32_t wkv = 0u, wkv_chain = 0u, wkv_lanes = 1u;
    // Engram records alone, each by a link of its own: `x_lander`'s for this chip's wkv tiles and `carry_lander`'s
    // to go on with the rows (a sender whose link carries a record with a row); a table chip sends on what it
    // carries by `carry_sender`. `records` is the last pass's rows' x records as a link brings them to the wkv
    // tiles (an x lander's, or those a lander's link carries with its rows), where the host writes none.
    const NpfLinkEnd *x_lander = nullptr, *carry_lander = nullptr, *carry_sender = nullptr;
    const std::vector<uint8_t> *records = nullptr;
    // The FFN half's weights of a load, or none: the bench's random ones. Its attention's alike, with their
    // heads' sinks; and the kind of the layer's RoPE rows (dsv41_rope.h).
    const struct NpfFfnWeights *weights = nullptr;
    const struct NpfAttnWeights *attention = nullptr;
    uint32_t rope = dsv41_rope_yarn;
    // A pass's rows in place of the bench's random ones, a vector a parity of the passes: their streams' records
    // and, with the attention, their x. And where the last pass's rows' streams go as the layer leaves them.
    const std::vector<uint8_t> *rows_streams = nullptr, *rows_x = nullptr;
    std::vector<uint8_t> *streams_out = nullptr;
    // Where the last pass's rows' window entries go (TT_NPF_ENTRY_BYTES each), as the q tiles leave them.
    std::vector<uint8_t> *entries_out = nullptr;
    // Where the last pass's first prompt's rows' routes go, and the last pass's rows' attention outputs
    // (TT_NPF_ROW_OUT_BYTES each, y first) and FFN inputs (TT_NPF_ROW_BYTES each).
    std::vector<TtNpfRoutes> *routes_out = nullptr;
    std::vector<uint8_t> *y_out = nullptr, *x_out = nullptr;
    // Where a source layer's first prompt's main KV entries of the run's passes go (TT_DSV41_KV_ENTRY_BYTES each),
    // as its pages hold them, and its index K's chunks of those entries' keys (TT_DSV41_INDEX_CHUNK_BYTES each).
    std::vector<uint8_t> *kv_out = nullptr, *index_out = nullptr;
    // Engram's add's weights in place of the bench's random ones, a pass's rows' x records from the host in place
    // of its random ones (with no link's), and where the last pass's rows' streams go after the add.
    const struct NpfEngramWeights *engram = nullptr;
    const std::vector<uint8_t> *rows_records = nullptr;
    std::vector<uint8_t> *added_out = nullptr;
    // In place, the ids of the position `position` of the request's prompt `prompt` (`tables`', 0 but in a packed
    // chunk) as the host posts them with a chunk: with them the chips' halves tiles make the adds' rows' blocks
    // (npf_engram.h), checked against `tables`' rows.
    std::function<NpfEngramIds(uint32_t prompt, uint32_t position)> engram_ids;
    // A table chip's operands in place of the bench's synthetic ones.
    const struct NpfTableSource *tables = nullptr;
    // The passes as a composer lays them in place of equal shares; where each prompt's caches go as the chip holds
    // them after the run (npf_prompt_caches_out); and where the attention's weights go as the bench drew them.
    // A live run's schedule (NpfLiveHost) is the passes its host posted once the chips have run, and before that a
    // stand-in with the same last passes: what a bench takes of it before the run is of those.
    const NpfSchedule *schedule = nullptr;
    std::vector<std::vector<uint8_t>> *caches_out = nullptr;
    // The prompts whose caches go there, in that order, in place of every prompt's.
    const std::vector<uint32_t> *caches_of = nullptr;
    struct NpfAttnWeights *attention_out = nullptr;
    // Where the stages' records of each prompt's first rows go after a run of two passes, whose stores still hold
    // both (NpfProbe, npf_probe_rows): what a run's caches differed by is then a stage of a chip.
    std::vector<struct NpfProbe> *probes_out = nullptr;
    // The rows probed instead, each in a pass whose records the stores still hold when the run ends.
    const std::vector<NpfRowPlace> *probed = nullptr;
    // A session store's passes in place of prompts that keep their places and pages (npf_replay.h): a prompt is a
    // place, its pages the pool's by the tables the passes bring, which the host writes as it posts them
    // (npf_table_post), and its caches after the run are its last stream's.
    const NpfReplayed *sessions = nullptr;
    // Where a pipeline's chips leave their plan tiles (a chip and the tile's coordinate), for the report of one
    // that stopped.
    std::vector<std::pair<size_t, uint32_t>> *planners = nullptr;
    // With `posted` the passes come while the chips run: a table chain's first chip's host part writes no pass's
    // tokens or segments, and its plan waits on the count of those posted; `started` runs once every chip has
    // started.
    bool posted = false;
    std::function<void()> started;
    std::vector<std::function<void()>> *starts = nullptr;
    std::function<void()> after;
    // In place across chips, not checked: the bench returns once its tiles have ended, with only the time of that
    // in its chip's lap (NpfCrossLap's ended); no row is read or held to a proxy.
    bool checked = true;
    // A source layer's links with its scan chip (npf_scan_chip_bench), which scans and selects in place of its own
    // scan tiles: its quads' operands and new index chunks out, its rows' selections back.
    const NpfLinkEnd *scan_out = nullptr, *scan_in = nullptr;
};

// A pipeline's chip leaves its plan tile where `ends` asks for them.
static void npf_note_planner(const NpfLayerEnds &ends, size_t chip, uint32_t coord) {
    npf_plan_tile[chip % 32u] = coord;
    if (ends.planners) {
        ends.planners->push_back({chip, coord});
    }
}

// A stage's records of a layer's probed rows, the first npf_probe_rows positions of each prompt in turn.
constexpr uint32_t npf_probe_rows = 4u;
struct NpfProbe {
    const char *stage;
    std::vector<uint8_t> rows;
};

// A chunk's rows in by token id on `chip`, one prompt's `rows` positions from `first`: every row's streams and x in
// the stores at `streams_addr` and `x_addr` against its token's layer 0 inputs of `tables`, or its image's row's
// (npf_table_inputs).
static void npf_check_rows_in(TtSimApi &api, size_t chip, const NpfTableSource &tables, uint32_t first, uint32_t rows,
                              uint32_t streams_addr, uint32_t x_addr) {
    const std::vector<uint8_t> streams = npf_read_records(api, chip, streams_addr, rows, TT_NPF_STREAMS_BYTES);
    const std::vector<uint8_t> x = npf_read_records(api, chip, x_addr, rows, TT_NPF_ROW_BYTES);
    std::vector<uint32_t> differs(rows);
    host_parallel(rows, [&](size_t row) {
        const std::vector<uint8_t> inputs = npf_table_inputs(tables, 0u, first + uint32_t(row));
        differs[row] =
            std::memcmp(inputs.data(), streams.data() + row * TT_NPF_STREAMS_BYTES, TT_NPF_STREAMS_BYTES) ||
            std::memcmp(inputs.data() + TT_NPF_STREAMS_BYTES, x.data() + row * TT_NPF_ROW_BYTES, TT_NPF_ROW_BYTES);
    });
    const auto bad = std::ranges::find(differs, 1u);
    if (bad != differs.end()) {
        throw std::runtime_error("npf layer: chip " + std::to_string(chip) + "'s row " +
                                 std::to_string(bad - differs.begin()) +
                                 " in by token is not its token's of the table, or its image's row's");
    }
}

// A row of a layer on a source's entries in place, as its home `chip` holds what it attends: its selection from
// the store at `selections` (the row `row` of the home's `rows`, at `position` of the request), its main KV of the
// selection's entries from the request's pages `pages`, and the index K chunks of the entries it sees. An entry and
// an index chunk are the same bytes on the home whose rows made them, or the entries' cast did not bring them. An
// entry is of `ratio` positions.
struct NpfSourceRow {
    std::vector<uint32_t> list;
    std::vector<uint8_t> kv, keys;
};
static NpfSourceRow npf_source_row_held(TtSimApi &api, size_t chip, const NpfCross &cross, const NpfPromptCaches &pages,
                                        uint32_t selections, uint32_t row, uint32_t position, uint32_t rows,
                                        uint32_t ratio) {
    constexpr uint32_t chunk_keys = TT_DSV41_INDEX_CHUNK_KEYS;
    const uint32_t seen = (position + 1u) / ratio;
    const auto maker = [&](uint32_t entry) { return size_t(cross.order.at(ratio * entry / rows % cross.request)); };
    NpfSourceRow held;
    const std::vector<uint8_t> record =
        npf_read_one(api, chip, selections, row, TT_NPF_SELECTION_BYTES, TT_NPF_SELECTION_BYTES);
    uint32_t count;
    std::memcpy(&count, record.data(), 4u);
    if (count > TT_DSV41_SELECT_TOP || count > seen) {
        throw std::runtime_error("npf layer: row " + std::to_string(row) + "'s selection of " + std::to_string(count) +
                                 " entries of the " + std::to_string(seen) + " it sees");
    }
    const uint32_t *list = (const uint32_t *)(record.data() + 64u);
    held.list.assign(list, list + count);
    held.kv.assign(count ? size_t(*std::ranges::max_element(held.list) + 1u) * TT_DSV41_KV_ENTRY_BYTES : 0u, 0u);
    for (uint32_t e : held.list) {
        const std::vector<uint8_t> entry = npf_read_kv_entry(api, chip, pages, e);
        if (maker(e) != chip && entry != npf_read_kv_entry(api, maker(e), pages, e)) {
            throw std::runtime_error("npf layer: chip " + std::to_string(chip) + " holds entry " + std::to_string(e) +
                                     " not as chip " + std::to_string(maker(e)) + ", whose rows made it");
        }
        std::memcpy(held.kv.data() + size_t(e) * TT_DSV41_KV_ENTRY_BYTES, entry.data(), entry.size());
    }
    for (uint32_t n = 0; n < 2u * ((seen + 2u * chunk_keys - 1u) / (2u * chunk_keys)); ++n) {
        const std::vector<uint8_t> chunk = npf_read_index_chunk(api, chip, pages, n);
        const bool made = (n + 1u) * chunk_keys <= seen && maker(n * chunk_keys) != chip;
        if (made && chunk != npf_read_index_chunk(api, maker(n * chunk_keys), pages, n)) {
            throw std::runtime_error("npf layer: chip " + std::to_string(chip) + " holds index chunk " +
                                     std::to_string(n) + " not as chip " + std::to_string(maker(n * chunk_keys)) +
                                     ", whose rows made it");
        }
        held.keys.insert(held.keys.end(), chunk.begin(), chunk.end());
    }
    return held;
}

// A bench's first prompt's caches of its first `entries` entries from its pages, where `ends` asks for them.
static void npf_caches_out(TtSimApi &api, size_t chip, uint32_t entries, const NpfLayerEnds &ends) {
    const NpfPromptCaches caches = npf_bench_prompt_caches(0u);
    for (uint32_t e = 0; ends.kv_out && e < entries; ++e) {
        const std::vector<uint8_t> entry = npf_read_kv_entry(api, chip, caches, e);
        ends.kv_out->insert(ends.kv_out->end(), entry.begin(), entry.end());
    }
    for (uint32_t n = 0; ends.index_out && n * TT_DSV41_INDEX_CHUNK_KEYS < entries; ++n) {
        const std::vector<uint8_t> chunk = npf_read_index_chunk(api, chip, caches, n);
        ends.index_out->insert(ends.index_out->end(), chunk.begin(), chunk.end());
    }
}

// A bench's prompt's caches, and the most prompts it has places for: the bench's own pages, or with a session
// store the pages its place's stream holds after the passes. The store's tables are the host's as the passes come,
// so a chip's bench writes none. `ratio` is the chip's source's (npf_store_caches).
static NpfPromptCaches npf_caches_of(const NpfLayerEnds &ends, uint32_t prompt, uint32_t ratio) {
    return ends.sessions ? npf_store_caches(prompt, ends.sessions->streams.at(prompt).pages, ratio)
                         : npf_bench_prompt_caches(prompt);
}
static uint32_t npf_most_prompts(const NpfLayerEnds &ends) {
    return ends.sessions ? npf_bench_places : npf_bench_prompts;
}
static void npf_write_bench_tables(TtSimApi &api, size_t chip, const NpfLayerEnds &ends, uint32_t prompt,
                                   const std::vector<uint32_t> &kv, const std::vector<uint32_t> &index,
                                   uint32_t shift = 0u) {
    if (!ends.sessions) {
        npf_write_tables(api, chip, prompt, kv, index, shift);
    }
}

// Each prompt's caches as the chip holds them after a schedule's passes, where `ends` asks for them: with `ring`
// the window ring its last segment left, at `ratio` rows an entry (0: none) its main KV's entries, with `index`
// its index K's chunks of them and with `state` its compressor's state ring.
static void npf_prompt_caches_out(TtSimApi &api, size_t chip, const NpfParts &parts, bool ring, uint32_t ratio,
                                  bool index, bool state, const NpfLayerEnds &ends) {
    std::vector<uint32_t> prompts(ends.caches_out ? npf_parts_prompts(parts) : 0u);
    std::iota(prompts.begin(), prompts.end(), 0u);
    for (uint32_t prompt : ends.caches_out &&ends.caches_of ? *ends.caches_of : prompts) {
        std::vector<uint8_t> &out = ends.caches_out->emplace_back();
        const auto add = [&](const std::vector<uint8_t> &bytes) { out.insert(out.end(), bytes.begin(), bytes.end()); };
        if (ring) {
            add(npf_read_ring(api, chip, npf_bench_ring(npf_parts_ring(parts, prompt))));
        }
        if (ratio == 0u) {
            continue;
        }
        const NpfPromptCaches caches = npf_caches_of(ends, prompt, ratio);
        const uint32_t entries = npf_parts_reach(parts, prompt) / ratio;
        for (uint32_t e = 0; e < entries; ++e) {
            add(npf_read_kv_entry(api, chip, caches, e));
        }
        for (uint32_t n = 0; index && n * TT_DSV41_INDEX_CHUNK_KEYS < entries; ++n) {
            add(npf_read_index_chunk(api, chip, caches, n));
        }
        if (!state) {
            continue;
        }
        std::vector<uint8_t> states(TT_DSV41_COMPRESS_STATE_SLOTS * TT_DSV41_COMPRESS_STATE_BYTES);
        read_tile_bytes(api, chip, dram_endpoint(0u, 1u).coord, caches.state, states.data(), states.size());
        add(states);
    }
}

// Waits for a layer's started tiles as npf_wait_tiles does; if they do not finish, the error says the passes each
// tile has answered the plan tile at `planner` (its answers at `done`): the units tiles', the sums tiles' and the
// merge tile's, then each stage's of `stage_tiles`; and the failure of any tile that ended with one, which the
// others then wait on.
static double npf_wait_layer(TtSimApi &api, size_t chip, const std::vector<uint32_t> &coords,
                             const std::vector<uint32_t> &nonces, std::chrono::steady_clock::time_point at,
                             uint32_t planner, uint32_t done, uint32_t tiles, uint32_t sums_tiles,
                             const uint32_t *stage_tiles) {
    try {
        return npf_wait_tiles(api, chip, coords, nonces, at, std::chrono::seconds(60));
    } catch (const std::runtime_error &e) {
        std::vector<TtNpfGo> answers(TT_NPF_PLAN_ANSWERS);
        read_tile_bytes(api, chip, planner, done, answers.data(), answers.size() * sizeof(TtNpfGo));
        std::string passes = std::string(e.what()) + "; chip " + std::to_string(chip) + "'s answered passes: units";
        for (uint32_t t = 0; t < tiles + sums_tiles + 1u; ++t) {
            passes += (t == tiles                ? "; sums "
                       : t == tiles + sums_tiles ? "; merge "
                                                 : " ") +
                      std::to_string(answers[t].pass);
        }
        for (uint32_t stage = 0; stage < TT_NPF_PLAN_STAGES; ++stage) {
            passes += stage_tiles[stage] ? "; stage " + std::to_string(stage) + ":" : "";
            for (uint32_t i = 0; i < stage_tiles[stage]; ++i) {
                passes += " " + std::to_string(answers[npf_plan_stage_answer(stage, i)].pass);
            }
        }
        for (size_t i = 0; i < coords.size(); ++i) {
            TtEp32Result result{};
            if (!poll_result(api, chip, coords[i], TT_EP32_RESULT_ADDR, nonces[i], result,
                             std::chrono::steady_clock::now())) {
                continue;
            }
            try {
                check_ep32_result(chip, coords[i], result);
            } catch (const std::runtime_error &failed) {
                passes += std::string("; ") + failed.what();
            }
        }
        throw std::runtime_error(passes);
    }
}

// A loaded layer's place among a pipeline's starts (NpfLayerEnds): its `start` after those of the layers before
// it, then the layers after it, the last of which starts them all, itself first.
static void npf_layer_starts(const NpfLayerEnds &ends, std::function<void()> start) {
    std::vector<std::function<void()>> own, &starts = ends.starts ? *ends.starts : own;
    starts.push_back(std::move(start));
    if (ends.after) {
        ends.after();
        return;
    }
    for (size_t i = starts.size(); i-- > 0u;) {
        starts[i]();
    }
    if (ends.started) {
        ends.started();
    }
}
// Loads `worker` of `chip` as the tile of a layer's `link`, its sender or its lander of `rows` rows a pass, under
// the plan tile at `planner`, which it answers at `answer`; the pump's config goes to `pumps`.
static TtNpfLinkJob npf_layer_link_load(TtSimApi &api, size_t chip, const TensixWorker &worker, const NpfLinkEnd &link,
                                        bool sends, const std::array<TtNpfStores, TT_NPF_STORE_PLACES> &table,
                                        uint32_t rows, uint32_t passes, uint32_t planner, uint32_t answer,
                                        std::vector<TtPumpConfig> &pumps) {
    pumps.push_back(npf_link_pump(link, worker.coord, sends));
    return npf_link_load(api, worker, sends ? TT_EP32_KIND_NPF_SEND : TT_EP32_KIND_NPF_LAND, table, rows,
                         link.entries != 0u, link.entries, link.record, link.end, eth_tile(api, chip, link.end.channel),
                         sends ? pumps.back().tx_tag : pumps.back().rx_tag, npf_link_slots, link.nonce, passes, planner,
                         answer, link.header, sends && link.embeds, link.scan, link.shift);
}

// A layer bench's random FFN half: an expert's image for every place, the synthetic router, and each site's norm
// weights, mix parameters and hc planes a place.
static NpfFfnWeights npf_random_ffn_weights(std::mt19937 &random) {
    const auto unit = [&] { return float(random() % 8192u) / 8192.0f; };
    NpfFfnWeights w;
    w.image = npf_random_expert(random);
    w.router = dsv41_synthetic_router();
    for (uint32_t site = 0; site < 2u; ++site) {
        w.norm[site].resize(TT_DSV41_DIM);
        std::generate(w.norm[site].begin(), w.norm[site].end(), [&] { return 0.5f + unit(); });
        for (uint32_t &scale : w.params[site].scale) {
            scale = std::bit_cast<uint32_t>(0.05f + 0.1f * unit());
        }
        for (uint32_t &base : w.params[site].base) {
            base = std::bit_cast<uint32_t>(2.0f * unit() - 1.0f);
        }
        for (uint32_t place = 0; place < TT_DSV41_BLOCK_CHIPS; ++place) {
            std::vector<float> fn(size_t(TT_DSV41_MHC_DOTS) * TT_DSV41_HC_K);
            std::generate(fn.begin(), fn.end(), [&] { return 0.1f * (unit() - 0.5f); });
            w.held[site].push_back(dsv41_hc_dot_planes(dsv41_hc_plane_blocks(fn, TT_DSV41_HC_DOT_PLANES)));
        }
    }
    return w;
}

// A layer on one chip, on the device from the streams that come in to the streams that go on: a pass's rows'
// streams in the chip's DRAM, `passes` passes of `pass_rows` rows back to back, a pass's rows its parity's. Mix
// tiles and site tiles make the mixes and the expert stage's x, the router and merge tiles its routes, the plan
// tile the units' lists, the units and sums tiles the rows' sums, and mix and site tiles again the streams and the
// x that go on; the plan tile gives every tile its gos, and the host's part is the tables. A site is `sites` site
// tiles and `mixers` mix tiles. With `attention` (its q, core, wo_a and wo_b tiles) the sublayer's output is a
// window layer's attention of the rows' x in DRAM, a pass's row r position r of one prompt, a stage of it chains
// of `chain_tiles` tiles, each with its own stream of the banks; with none of them it is random and the bench is
// the FFN half's. With `selected` the layer is a reuse layer: a random main KV in the chip's DRAM and each row's
// selection of it. A pass's rows are `prompts` prompts' in equal shares, each going on from pass to pass where
// the pass before left it (its window through DRAM) for TT_NPF_KEPT_PLACES passes, then others from their starts.
// With `source` the reuse layer is a source: its q tiles run the compressor's columns, a compress tile writes
// each prompt's main KV, index K and state, and a row's selection is of the entries its prompt's rows made:
// random ones the host writes, or with `scan` scan tiles the top of the indexer's scores, which those tiles make
// of the q tiles' scan operands and the compress tile's index K (a checked row's against the proxy's scores of
// that index K as the chip holds it after the run).
// With `ends.tokens` the layer is layer 0 and its rows come in on the device: a rows-in tile moves each row's
// streams and x from its token's place in a table of the bench's rows, by the pass's token ids. With a lander they
// come over a link from the chip before, and with a sender they go on to the next (NpfLayerEnds). A link that
// carries entries (NpfLinkEnd) takes a source's or reuse layer's rows' selections and new entries to the reuse
// layer after it, which has no main KV but what its lander writes into its prompts' pages.
// Two rows of the last pass against the proxies of the whole layer, stage by stage, and a pass's time; it returns
// the us of a pass after the first.
double npf_layer_bench(TtSimApi &api, size_t chip, uint32_t pass_rows, uint32_t passes, uint32_t sites, uint32_t mixers,
                       const std::array<uint32_t, 4> &attention, uint32_t chain_tiles, bool selected, uint32_t prompts,
                       bool source, uint32_t scan, const NpfLayerEnds &ends) {
    const bool tokens = ends.tokens, landed = ends.lander != nullptr, device_in = tokens || landed;
    // A pass's segment table comes by the link that brings its rows or, at layer 0, its Engram records.
    const bool piped = (landed && ends.lander->header) || (ends.x_lander && ends.x_lander->header);
    constexpr uint32_t kv_entries = 4u * TT_DSV41_KV_STRIPE_ENTRIES;
    constexpr uint32_t groups = TT_DSV41_BLOCK_CHIPS;
    // In place (NpfLayerEnds): every tile a program of the layer's stages, a pacer tile their turns; a pass a lap.
    const bool inplace = ends.inplace;
    const uint32_t summers = inplace ? 0u : 2u;
    constexpr uint32_t dim = TT_DSV41_DIM, values = TT_DSV41_HC_VALUES, go_bytes = uint32_t(sizeof(TtNpfGo));
    constexpr uint32_t batch = TT_NPF_ROUTER_BATCH;
    const bool attends = attention[0] != 0u;
    // The layer's links, its landers in the order of their tiles and then its sender, each with the store of the
    // records it carries: a lander's with its rows are this chip's wkv tiles' or go on, a sender's are those
    // that go on.
    struct NpfLayerLink {
        const NpfLinkEnd *link;
        bool sends;
        const NpfBenchStore *records;
    };
    std::vector<NpfLayerLink> links;
    if (landed) {
        const NpfBenchStore *records = ends.wkv ? &npf_bench.engram_x : &npf_bench.engram_carry;
        links.push_back({ends.lander, false, ends.lander->record ? records : nullptr});
    }
    if (ends.x_lander) {
        links.push_back({ends.x_lander, false, &npf_bench.engram_x});
    }
    if (ends.carry_lander) {
        links.push_back({ends.carry_lander, false, &npf_bench.engram_carry});
    }
    const uint32_t landers = uint32_t(links.size());
    if (ends.sender) {
        links.push_back({ends.sender, true, ends.sender->record ? &npf_bench.engram_carry : nullptr});
    }
    // A source's links with its scan chip, the tiles of its scan stage: its operands' sender, its selections'
    // lander.
    const bool scan_chip = ends.scan_out != nullptr;
    const uint32_t scan_links = uint32_t(links.size());
    if (scan_chip) {
        links.push_back({ends.scan_out, true, nullptr});
        links.push_back({ends.scan_in, false, nullptr});
    }
    const uint32_t stage_tiles[TT_NPF_PLAN_STAGES] = {mixers,
                                                      sites,
                                                      mixers,
                                                      sites,
                                                      attention[0],
                                                      attention[1],
                                                      attention[2],
                                                      attention[3],
                                                      source ? 1u : 0u,
                                                      landers,
                                                      ends.sender ? 1u : 0u,
                                                      scan,
                                                      ends.wkv,
                                                      ends.wkv ? sites : 0u,
                                                      0u,
                                                      tokens ? 1u : 0u};
    if (ends.wkv &&
        (!attends || ends.wkv_lanes == 0u || ends.wkv % ends.wkv_lanes || ends.wkv > TT_NPF_PLAN_STAGE_TILES ||
         pass_rows % (ends.wkv / ends.wkv_lanes * TT_NPF_UNIT_ROWS) || (ends.sender && !ends.sender->added))) {
        throw std::runtime_error("npf layer: Engram's wkv tiles are a layer's with its attention, " +
                                 std::to_string(TT_NPF_PLAN_STAGE_TILES) +
                                 " at most in whole lanes, whole units of a pass's rows each, and its sender's link "
                                 "carries what they add to");
    }
    const bool x_landed = ends.x_lander || (landed && ends.wkv && ends.lander->record);
    if ((ends.x_lander && !ends.wkv) || x_landed != (ends.records != nullptr) || ends.carry_sender) {
        throw std::runtime_error("npf layer: x records by a link are a layer's with wkv tiles, what they are with "
                                 "them");
    }
    if ((device_in || ends.sender) && !attends) {
        throw std::runtime_error("npf layer: rows in or out on the device are a layer's with its attention");
    }
    const NpfCross *const cross = ends.cross;
    const bool request = cross && cross->request != 0u;
    const uint32_t layers = ends.layers;
    if (layers && (!request || passes % layers)) {
        throw std::runtime_error("npf layer: a chunk's laps as its layers are one request's over the homes, a run "
                                 "whole chunks");
    }
    const uint32_t rounds_over = ends.rounds;
    if (rounds_over != 1u && (!layers || rounds_over == 0u || passes % (2u * layers) || passes % 8u)) {
        throw std::runtime_error("npf layer: a run goes round an even count of chunks of whole layers, laps a "
                                 "multiple of the stores' places");
    }
    // Posts that name their laps: the programs' table's laps, a chunk's its layers' and then idle ones, whole rounds
    // of the stores' kept places so that a lap's stores are its table lap's.
    const uint32_t chunk_laps = ends.chunk_laps;
    if (chunk_laps && (!layers || !cross || ends.table_sets || chunk_laps < layers ||
                       (chunk_laps - layers) % TT_NPF_KEPT_PLACES || (chunk_laps != layers && !ends.chunks_posted))) {
        throw std::runtime_error("npf layer: posts that name their laps are a run's in place across chips with a "
                                 "chunk's laps its layers and no table sets; a chunk of the programs' table holds "
                                 "those layers' laps, and in a run of posted chunks idle laps after them, whole " +
                                 std::to_string(TT_NPF_KEPT_PLACES) + "s");
    }
    const uint32_t idle_laps = chunk_laps ? chunk_laps - layers : 0u;
    const uint32_t table_laps = chunk_laps ? passes / layers * chunk_laps : passes;
    // The upper layers' laps of a chunk, its last.
    const uint32_t upper_laps = ends.upper_laps;
    if (upper_laps && (chunk_laps != layers || upper_laps >= layers || !ends.layer_weights ||
                       (ends.checked && rounds_over != 1u && !ends.chunks_posted) || ends.upper_run > upper_laps)) {
        throw std::runtime_error("npf layer: a chunk's upper laps are its last, fewer than its layers, each layer "
                                 "its own weights, in a run whose posts name their laps with no idle lap, checked "
                                 "only once round or with its chunks posted, and its last chunk's posts name " +
                                 std::to_string(upper_laps) + " of them at the most");
    }
    // The encoder's layers, a chunk's laps before its upper ones, and the last lap the run's posts name.
    const uint32_t encoder = layers - upper_laps, last = passes - 1u - (upper_laps - ends.upper_run);
    const auto table_lap = [&](uint32_t lap) { return npf_table_lap(lap, layers, chunk_laps); };
    // Sources, lookups and the cache layer go round only where each chunk's own is its post's: a list's marks of a
    // table's last source or module lap then reach into the round after.
    const bool rounds_unposted = rounds_over != 1u && !ends.chunks_posted;
    const bool by_layer = bool(ends.layer_weights);
    if (by_layer && (!layers || ends.weights || ends.attention)) {
        throw std::runtime_error("npf layer: weights by layer are a chunk's layers', and the only ones");
    }
    if (ends.inplace && npf_bench.dense.span == 0u) {
        throw std::runtime_error("npf layer: in place takes the map of a run in place (npf_bench_inplace)");
    }
    if (!ends.checked && !(ends.inplace && cross && cross->lap)) {
        throw std::runtime_error("npf layer: a run not checked is one in place across chips");
    }
    // The host's part of the chip's load by stage, each from the one before: a run's first chip reports them.
    using HostClock = std::chrono::steady_clock;
    std::vector<std::pair<const char *, HostClock::time_point>> host_stages = {{"", HostClock::now()}};
    const auto host_stage = [&](const char *name) { host_stages.push_back({name, HostClock::now()}); };
    // The layers whose weights the chip holds, and a lap's among them.
    const uint32_t weight_layers = by_layer ? layers : 1u, last_layer = by_layer ? last % layers : 0u;
    const auto weight_layer = [&](uint32_t lap) { return by_layer ? lap % layers : 0u; };
    // Whether a layer's rows attend a selection: the bench's, or by its kind.
    const auto layer_selects = [&](uint32_t layer) {
        return by_layer ? ends.layer_weights(layer).kind != NpfLayerKind::window : selected;
    };
    // In place a chunk's rows come in by token id where its first layer says so: its positions' tokens, a place a
    // chunk for their ids.
    const bool chunk_tokens = by_layer && ends.layer_weights(0u).tokens;
    if (chunk_tokens && (!ends.tables || passes / layers > npf_bench.tokens.places)) {
        throw std::runtime_error("npf layer: a chunk's rows in by token take a tokens' table and a place a chunk "
                                 "for their ids, " +
                                 std::to_string(npf_bench.tokens.places) + " chunks at the most");
    }
    if (ends.chunks_posted != (ends.request_chunks != 0u) ||
        (ends.chunks_posted &&
         (!chunk_tokens || !request || ends.table_sets || (ends.end && !ends.checked) || !chunk_laps))) {
        throw std::runtime_error("npf layer: a run of posted chunks is a request's in place over the homes by "
                                 "token, its requests' most chunks named, each chunk's end its post's and a "
                                 "checked run's its last post's, each post naming its laps, without the spread's "
                                 "table sets");
    }
    const uint32_t start = ends.start;
    if (start && (ends.chunks_posted || !chunk_tokens || !request || start % npf_start_grain ||
                  !npf_start_from(start))) {
        throw std::runtime_error("npf layer: a run from position " + std::to_string(start) +
                                 " is a request's in place over the homes by token, not posted, whole " +
                                 std::to_string(npf_start_grain) + "s of positions from " +
                                 std::to_string(npf_start_least) + " on");
    }
    const auto chunk_position = [&](uint32_t chunk) { return (chunk * cross->request + cross->place) * pass_rows; };
    // This home's first position of a request's chunk whose first home's is `position`, and the first home's of the
    // run's own chunk `chunk`.
    const auto home_position = [&](uint32_t position) { return position + cross->place * pass_rows; };
    const auto run_position = [&](uint32_t chunk) { return start + chunk * cross->request * pass_rows; };
    // In a packed chunk whose requests are `packed` (NpfChunkPart, none: one request's) this home's own request, as a
    // request of its own over its homes (npf_part_cross), and its first position there: the request's first home's
    // and this home's rows after its first home's. Unpacked, the run's and home_position's.
    const auto own_cross = [&](const std::vector<NpfChunkPart> &packed) {
        return packed.empty() ? *cross : npf_part_cross(*cross, npf_chunk_part(packed, cross->place));
    };
    const auto own_page = [&](const NpfChunkPost &post) {
        return post.parts.empty() ? post.source_page : npf_chunk_part(post.parts, cross->place).source_page;
    };
    const auto own_position = [&](uint32_t position, const std::vector<NpfChunkPart> &packed) {
        if (packed.empty()) {
            return home_position(position);
        }
        const NpfChunkPart &part = npf_chunk_part(packed, cross->place);
        return part.position + (cross->place - part.first_home) * pass_rows;
    };
    // The chunks of the run's request, the last of them the last lap's: a posted run's request's, or the run's own.
    const uint32_t request_chunks = ends.chunks_posted ? ends.request_chunks : layers ? passes / layers : 0u;
    // What the last lap's rows' positions are past those of the table's chunk it runs in: a posted run's last chunk
    // is its request's last, in the table's last, and a run's chunks are from its start.
    const uint32_t past =
        start + (ends.chunks_posted ? chunk_position(request_chunks) - chunk_position(passes / layers) : 0u);
    // In place the run's source layers, each a slot of the request's caches, which every home has at the same
    // pages; a layer that attends entries attends its slot's, its own or the source's before it (`layer_source`).
    constexpr uint32_t no_slot = UINT32_MAX;
    const auto layer_is_source = [&](uint32_t layer) {
        return by_layer && ends.layer_weights(layer).kind == NpfLayerKind::source;
    };
    // The encoder's: an upper layer has no slot of its own.
    std::vector<uint32_t> layer_slot(weight_layers, no_slot), layer_source(weight_layers, 0u);
    uint32_t source_slots = 0, first_source = 0;
    for (uint32_t l = 0; l < weight_layers - upper_laps; ++l) {
        if (layer_is_source(l)) {
            first_source = source_slots ? first_source : l;
            ++source_slots;
        }
        layer_source[l] = layer_is_source(l) || l == 0u ? l : layer_source[l - 1u];
        layer_slot[l] = layer_selects(l) && source_slots ? source_slots - 1u : no_slot;
    }
    // In place the layers after whose last site Engram adds to the rows that go on, each a slot of its wkv banks;
    // a lap's rows' x are the device's lookups'.
    const auto layer_adds = [&](uint32_t layer) { return by_layer && !ends.layer_weights(layer).engram.wkv.empty(); };
    std::vector<uint32_t> engram_slot(weight_layers, no_slot);
    uint32_t engram_slots = 0;
    for (uint32_t l = 0; l < weight_layers; ++l) {
        engram_slot[l] = layer_adds(l) ? engram_slots++ : no_slot;
    }
    if (engram_slots && (!ends.engram_ids || !ends.laid || !request || engram_slots > TT_DSV41_ENGRAM_MODULES)) {
        throw std::runtime_error("npf layer: in place Engram's adds are a request's, their weights laid and their "
                                 "rows' x the device's lookups' by the positions' ids");
    }
    // Engram's lookups on the device (npf_engram.h) by the request's positions' ids: a whole Galaxy's chips, each
    // a home, hold the tables' halves, and a chunk from layer 0 has its adds' slots the modules in turn.
    const bool lookups = engram_slots != 0u;
    const Dsv41EngramLayout engram_layout = dsv41_engram_layout();
    if (lookups &&
        (!cross || !chunk_tokens || !ends.tables || cross->chips != TT_EP32_CHIPS || cross->request != TT_EP32_CHIPS ||
         pass_rows > TT_NPF_ENGRAM_HOME_ROWS || pass_rows % TT_NPF_ENGRAM_PIECE_ROWS ||
         passes / layers > npf_bench.engram_ids.places || rounds_unposted)) {
        throw std::runtime_error("npf layer: Engram's lookups on the device are a chunk's from layer 0 by token, "
                                 "every chip of a Galaxy a home of whole pieces of rows, " +
                                 std::to_string(npf_bench.engram_ids.places) +
                                 " chunks a run at the most, once round or its chunks posted");
    }
    for (uint32_t l = 0; lookups && l < weight_layers; ++l) {
        if (layer_adds(l) && layer_is_source(l)) {
            throw std::runtime_error("npf layer: a module's lap is no source's, whose turns the lookups take");
        }
    }
    for (uint32_t l = 0; source_slots && l < first_source; ++l) {
        if (layer_selects(l)) {
            throw std::runtime_error("npf layer: in place a run with a source layer has no reuse layer before it");
        }
    }
    if (source_slots && (!ends.laid || !request || rounds_unposted || source_slots > npf_inplace_sources ||
                         pass_rows % (2u * TT_DSV41_INDEX_CHUNK_KEYS))) {
        throw std::runtime_error("npf layer: in place a source layer is a request's over the homes, its weights "
                                 "laid, a home's rows whole index chunks of entries, a run once round or its chunks "
                                 "posted");
    }
    // In place the cache layer's entries of the rows a chunk's last layer leaves, in the slot after the sources'.
    const bool cached = ends.cache != nullptr;
    const uint32_t cache_slot = source_slots;
    if (cached && (!by_layer || !ends.laid || !request || rounds_unposted || cache_slot >= npf_inplace_sources ||
                   layer_adds(encoder - 1u) || pass_rows % TT_DSV41_INDEX_CHUNK_KEYS)) {
        throw std::runtime_error("npf layer: in place the cache layer is a request's over the homes after a chunk's "
                                 "layers, its banks laid, a slot of caches past the sources', the last layer's rows "
                                 "with no add, a home's rows whole index chunks, a run once round or its chunks "
                                 "posted");
    }
    // A request's end: the rows of its last chunk before it, 0 where that is the chunk's end.
    if (ends.end && (!request || !chunk_tokens || ends.end > run_position(request_chunks) ||
                     ends.end + cross->request * pass_rows <= run_position(request_chunks))) {
        throw std::runtime_error("npf layer: a request's end is a request's over the homes by token, inside the "
                                 "request's last chunk or at its end");
    }
    const uint32_t end_rows = ends.end ? (ends.end - start) % (cross->request * pass_rows) : 0u;
    // A packed chunk's requests each over its own homes (NpfChunkPart): the run's one chunk by token, not posted and
    // not checked, from no start of the run's, through the encoder's laps and the upper laps the run names, each
    // request's end its own. A request is from position 0, or a turn begun from a held state at its start
    // (npf_start_floor), whose first home's carry of the chunk the host lays before the run's start, as the first
    // home's of a turn of its own, an upper layer's too: the chunk is every request's last and has no chunk before it
    // on the chips, so its upper laps go round no homes and run no kept rows (upper_ring, rows_before).
    const auto part_starts = [](const NpfChunkPart &part) {
        return part.position == 0u || (part.position % npf_start_grain == 0u && npf_start_from(part.position));
    };
    if (!ends.packed.empty()) {
        npf_chunk_parts_hold(ends.packed, request ? cross->request : 0u, pass_rows);
        if (!chunk_tokens || passes != layers || start || ends.end || ends.chunks_posted || ends.count_from ||
            ends.checked || rounds_over != 1u || !std::ranges::all_of(ends.packed, part_starts)) {
            throw std::runtime_error("npf layer: a packed chunk is a run's one chunk by token, not posted or checked, "
                                     "each request's end its own and each from position 0 or a turn's start, whole " +
                                     std::to_string(npf_start_grain) + "s of positions from " +
                                     std::to_string(npf_start_least) + " on");
        }
    }
    // An upper layer attends the cache layer's entries, an entry a position, in its slot: the first scans them, its
    // q unit a source's (the cache layer's turns have made and cast its entries), and the others take its
    // selections.
    if (upper_laps && (!cached || !layer_selects(encoder) ||
                       ends.layer_weights(encoder).attn.q.size() != npf_q_unit_bytes(true))) {
        throw std::runtime_error("npf layer: a chunk's upper laps follow the cache layer's turns, their layers attend "
                                 "its entries and the first's q unit is a source's");
    }
    // A scan layer selects again in the cache layer's entries, for itself and the upper layers to the next.
    const auto layer_is_scan = [&](uint32_t layer) {
        return by_layer && ends.layer_weights(layer).kind == NpfLayerKind::scan;
    };
    for (uint32_t l = 0; l < weight_layers; ++l) {
        if (layer_is_scan(l) && (!upper_laps || l <= encoder)) {
            throw std::runtime_error("npf layer: layer " + std::to_string(l) +
                                     " is a scan layer and no upper layer past the first, whose entries it selects in");
        }
    }
    for (uint32_t l = encoder; upper_laps && l < weight_layers; ++l) {
        layer_slot[l] = cache_slot;
        layer_source[l] = l == encoder || layer_is_scan(l) ? l : layer_source[l - 1u];
    }
    const auto upper_lap = [&](uint32_t lap) { return upper_laps && lap % layers >= encoder; };
    // The chunk's layers whose experts have a place on a chip (npf_inplace_expert_layers). A layer past them leaves
    // its ring alone: its lap is its q unit's turns and the window's cast (a ring lap), with no expert stage.
    const uint32_t expert_layers = inplace ? std::min(weight_layers, npf_inplace_expert_layers) : weight_layers;
    if (expert_layers != weight_layers && expert_layers <= encoder) {
        throw std::runtime_error("npf layer: layer " + std::to_string(expert_layers) +
                                 "'s experts have no place and its lap is no upper one past the first, which leaves "
                                 "its ring alone");
    }
    const auto ring_lap = [&](uint32_t lap) { return weight_layer(lap) >= expert_layers; };
    // A layer whose lap has a scan: its entries come by a cast (a source's own, the first upper layer's the cache
    // layer's turns'), or are those a scan layer selects in again.
    const auto layer_casts = [&](uint32_t layer) { return layer_is_source(layer) || (upper_laps && layer == encoder); };
    const auto layer_scans = [&](uint32_t layer) { return layer_casts(layer) || layer_is_scan(layer); };
    // The positions an entry of a layer's slot: a source's two, the cache layer's one.
    const auto layer_ratio = [&](uint32_t layer) { return upper_laps && layer >= encoder ? 1u : 2u; };
    // Whether the chunk before the request's chunk from `position` is on the chips. A turn begun from a held state has
    // none before its first: its first home's carry of every layer, an upper one's too, is the state's as the host
    // laid it (npf_inplace_lay_request), and its upper laps run as a request's first chunk's. A chunk with upper laps
    // past the run's start has the chunk before on the chips (NpfChunkPost's upper; a posted run's start is 0, and
    // its post says where the chunk is such a turn's first).
    // The last chunk the host posted: a checked run's last lap is held to it.
    NpfChunkPost last_post{};
    const auto chunk_before = [&](uint32_t position) { return position != start && !last_post.laid; };
    // An upper lap runs each home's latest real rows, of a request's last chunk, the one from `position`, that ends
    // `end` rows into it (0: at its end): the chunk before's on the homes after the end's, which ran rows past the
    // end in the last. Those laps go round the homes from the home after the end's: every home takes its window from
    // the home before's cast of the lap, the first home from the last's too (`upper_ring`), which lands in the first
    // home's carry of the lap, a place a layer that later laps leave. A whole chunk goes round from the first home
    // (`ring_begins`), every home's rows its own: the first's go on from rows of the chunk before, which no upper lap
    // ran.
    const auto upper_ring = [&](uint32_t position, uint32_t) { return chunk_before(position); };
    const auto rows_before = [&](uint32_t position, uint32_t end) {
        return upper_ring(position, end) && end != 0u && cross->place > (end - 1u) / pass_rows;
    };
    const auto ring_begins = [&](uint32_t end) { return end ? npf_end_ring_home(cross->request, pass_rows, end) : 0u; };
    // The run's chunk `chunk`'s rows before its request's end, and the upper laps its posts name: its last chunk's.
    const auto run_end = [&](uint32_t chunk) { return layers && chunk + 1u == passes / layers ? end_rows : 0u; };
    const auto run_upper = [&](uint32_t chunk) {
        return layers && chunk + 1u == passes / layers ? ends.upper_run : 0u;
    };
    // The position of the request's last chunk, the last lap's, and that lap where it is an upper one: whether this
    // home's rows of it are the chunk before's.
    const uint32_t last_position = request_chunks ? run_position(request_chunks - 1u) : 0u;
    const bool last_before = upper_lap(last) && rows_before(last_position, end_rows);
    const uint32_t last_back = last_before ? cross->request * pass_rows : 0u;
    // The kept place of the rows the first upper layer takes in lap `lap`, the table's chunk they ran in: the lap's
    // own, or with `before` the one before it, a place a chunk by its parity.
    const auto upper_kept = [&](uint32_t lap, bool before) {
        return lap / layers + (before ? npf_bench.x_kept.places - 1u : 0u);
    };
    // A posted chunk before the last's keeps its rows a place of its own only in a table of whole pairs of chunks.
    if (ends.chunks_posted && upper_laps && passes / layers % npf_bench.x_kept.places) {
        throw std::runtime_error("npf layer: a posted run's upper laps take the chunk before's kept rows from a "
                                 "programs' table of whole " +
                                 std::to_string(npf_bench.x_kept.places) + "s of chunks");
    }
    // Its turns' segments of a chunk: the last lap's on its own pages, a place a chunk past the laps'.
    const auto cache_segments = [&](uint32_t chunk) { return npf_bench.lap_segments.of(passes + chunk); };
    // Its entries' cast marks the homes' entries gates, which a run with a source layer lays.
    if (cached && source_slots == 0u) {
        throw std::runtime_error("npf layer: in place the cache layer's entries are cast in a run with a source layer");
    }
    // Where lap `lap`'s last site leaves its rows' x and streams: the lap's places, or before the cache layer, whose
    // turns follow a chunk's last lap, the kept place of the lap's chunk of the programs' table.
    const auto kept_lap = [&](uint32_t lap) { return cached && lap % layers == encoder - 1u; };
    if (cached && (pass_rows / TT_BH_DRAM_CHANNELS * TT_NPF_ROW_BYTES > npf_bench.x_kept.span ||
                   pass_rows / TT_BH_DRAM_CHANNELS * TT_NPF_STREAMS_BYTES > npf_bench.streams_kept.span)) {
        throw std::runtime_error("npf layer: a home's " + std::to_string(pass_rows) +
                                 " rows pass the kept places of a chunk's last layer's x and streams");
    }
    const auto site_x = [&](uint32_t lap) {
        return kept_lap(lap) ? npf_bench.x_kept.of(lap / layers) : npf_bench.x_next.of(lap);
    };
    const auto site_streams = [&](uint32_t lap) {
        return kept_lap(lap) ? npf_bench.streams_kept.of(lap / layers) : npf_bench.streams_next.of(lap);
    };
    if ((tokens && landed) || (landed && passes < 2u) || (ends.after && !(ends.starts && (ends.sender || cross))) ||
        (cross && !inplace)) {
        throw std::runtime_error("npf layer: rows in by token or by a link, a lander's two passes or more, and the "
                                 "layers after one at its sender, their starts kept");
    }
    // A reuse layer whose rows' selections and entries come over its lander's link.
    const bool fed = landed && ends.lander->entries != 0u, selects = scan != 0u || fed;
    if (fed != (device_in && selected && !source) || (source && device_in && scan == 0u) ||
        (ends.sender && ends.sender->entries != 0u && !selects)) {
        throw std::runtime_error("npf layer: a link carries entries to a reuse layer, whose rows on the device "
                                 "come by one, from a layer whose selections tiles wrote, and a source's rows in "
                                 "on the device are selected by its scan tiles");
    }
    if (source && !(attends && selected)) {
        throw std::runtime_error("npf layer: a source layer attends its own entries by selection");
    }
    if (prompts == 0u || prompts > (ends.sessions ? npf_bench_places : TT_NPF_PASS_SEGMENTS)) {
        throw std::runtime_error("npf layer: a pass of " + std::to_string(prompts) + " prompts");
    }
    const NpfParts parts = npf_bench_schedule(ends.schedule, pass_rows, passes, prompts);
    const uint32_t rounds = npf_parts_rounds(parts);
    // The positions a prompt's rows reach, which the RoPE tables and its caches' pages hold: a prompt's rows of a
    // pass are at the positions after those of its segments before in the round, from the run's start, and a posted
    // run's reach those of its requests' most chunks and of a chunk more, since a turn begun from a held state has
    // its chunks from where it starts.
    // A packed chunk's reach its requests' furthest, a turn's from its start (NpfChunkPart).
    uint32_t packed_reach = 0;
    for (const NpfChunkPart &part : ends.packed) {
        packed_reach = std::max(packed_reach, part.position + part.homes * pass_rows);
    }
    const uint32_t reach = ends.chunks_posted ? chunk_position(request_chunks) + pass_rows
                                              : std::max(start + npf_parts_reach(parts), packed_reach);
    if (!piped && rounds > (layers ? npf_bench.lap_segments.places : TT_NPF_KEPT_PLACES)) {
        throw std::runtime_error("npf layer: the host's segments are a place a pass");
    }
    if (scan && (!source || pass_rows % (scan * TT_NPF_SCAN_ROWS) || !npf_parts_whole(parts, TT_NPF_SCAN_ROWS))) {
        throw std::runtime_error("npf layer: scan tiles are a source layer's, each whole quads of a prompt's rows");
    }
    if (scan_chip && (scan != 2u || !ends.scan_in || ends.scan_out->scan != TT_NPF_LINK_SCAN_OPERANDS ||
                      ends.scan_in->scan != TT_NPF_LINK_SCAN_SELECTIONS)) {
        throw std::runtime_error("npf layer: a scan chip's source has two scan tiles, its operands' link's sender "
                                 "and its selections' link's lander");
    }
    if (ends.schedule && source && !scan) {
        throw std::runtime_error("npf layer: a schedule's source selects by its scan tiles");
    }
    const NpfPlanPlace plan_at = npf_plan_place();
    const bool blocks = pass_rows != 0u && pass_rows % TT_NPF_MIX_BLOCK_ROWS == 0u;
    if (passes == 0u || (pass_rows != npf_bench_least_rows && !blocks && !(inplace && pass_rows == 128u && (npf_short_program() || ends.dual))) || pass_rows > npf_bench_layer_rows) {
        throw std::runtime_error("npf layer: a pass of " + std::to_string(npf_bench_least_rows) +
                                 " rows or of whole blocks of " + std::to_string(TT_NPF_MIX_BLOCK_ROWS) +
                                 " rows, at most " + std::to_string(npf_bench_layer_rows));
    }
    if (inplace && (!attends || device_in || !links.empty() || source || scan || ends.wkv || !selected ||
                    npf_stream_passes || TT_DSV41_ATTN_CHUNKS % attention[0] || pass_rows % TT_NPF_UNIT_ROWS ||
                    pass_rows % (sites * TT_NPF_SITE_GRAIN) || pass_rows % attention[1])) {
        throw std::runtime_error(
            "npf layer: in place is a reuse layer's rows in DRAM, a unit's q tiles equal shares of q_b's chunks, "
            "its site and core tiles equal shares of the rows");
    }
    if (sites == 0u || (!inplace && sites > TT_NPF_PLAN_STAGE_TILES) || mixers == 0u ||
        mixers > TT_NPF_MIX_BLOCK_ROWS / TT_NPF_MIXES_CHUNK || TT_NPF_MIX_BLOCK_ROWS / TT_NPF_MIXES_CHUNK % mixers ||
        (!inplace && sites * batch > pass_rows) || mixers * TT_NPF_MIXES_CHUNK > pass_rows) {
        throw std::runtime_error("npf layer: " + std::to_string(sites) + " site tiles or " + std::to_string(mixers) +
                                 " mix tiles a site, over a pass of " + std::to_string(pass_rows) + " rows");
    }
    for (uint32_t count : attention) {
        if ((count != 0u) != attends ||
            (!inplace && (count > TT_NPF_PLAN_STAGE_TILES || (attends && pass_rows % (count * TT_NPF_UNIT_ROWS))))) {
            throw std::runtime_error("npf layer: the attention's stages are all or none, each at most " +
                                     std::to_string(TT_NPF_PLAN_STAGE_TILES) +
                                     " tiles of as many whole units of a pass's rows");
        }
    }
    // The chains of the stages that take banks, each where its banks reach it.
    std::vector<TensixWorker> pool = npf_laid_workers(api, chip, ends.laid), spare, stage_workers[TT_NPF_PLAN_STAGES];
    std::vector<uint32_t> banks_coord[TT_NPF_PLAN_STAGES];
    uint32_t chains = 0, others = summers + 1u + groups + 1u;
    if (cross) {
        std::erase_if(pool, [&](const TensixWorker &w) { return std::ranges::count(cross->held, w.coord) != 0; });
    }
    const auto chain_of = [&](uint32_t stage) {
        return stage == TT_NPF_STAGE_WKV && ends.wkv_chain ? ends.wkv_chain : chain_tiles;
    };
    std::vector<uint32_t> banked;
    for (uint32_t stage = 0; stage < TT_NPF_PLAN_STAGES; ++stage) {
        const bool banks = stage == TT_NPF_STAGE_Q || stage == TT_NPF_STAGE_OA || stage == TT_NPF_STAGE_OB ||
                           stage == TT_NPF_STAGE_WKV;
        if (attends && banks) {
            banked.push_back(stage);
            continue;
        }
        others += stage_tiles[stage];
    }
    // The longest chains first: the first places have the most tiles north of their endpoints' rows.
    std::ranges::stable_sort(banked, std::ranges::greater{}, chain_of);
    // In place a stage's parts are chains of the program tiles, and all tiles but the pacer are units tiles.
    if (inplace) {
        banked.clear();
        others = 1u;
    }
    for (uint32_t stage : banked) {
        const uint32_t count = stage_tiles[stage], length = chain_of(stage);
        if (length == 0u || count % length) {
            throw std::runtime_error("npf layer: a stage's " + std::to_string(count) + " tiles are not chains of " +
                                     std::to_string(length));
        }
        for (uint32_t c = 0; c < count / length; ++c) {
            const NpfChainPlace chain = npf_take_chain(pool, spare, chains++, length);
            stage_workers[stage].insert(stage_workers[stage].end(), chain.tiles.begin(), chain.tiles.end());
            banks_coord[stage].push_back(chain.dram);
        }
    }
    // The units tiles, then the sums tiles, the plan tile, the router tiles and the merge tile, then the other
    // stages', the tiles the chains left south of them last.
    const uint32_t spared = std::min(uint32_t(spare.size()), others);
    std::vector<TensixWorker> workers = npf_units_first(pool, others - spared);
    const uint32_t tiles = uint32_t(workers.size()) - (others - spared);
    workers.insert(workers.end(), spare.begin(), spare.begin() + spared);
    const uint32_t embed_tiles = std::min(sites, pass_rows / npf_embed_grain);
    if (ends.pull && (!chunk_tokens || !request || embed_tiles + npf_pull_tiles > tiles)) {
        throw std::runtime_error("npf layer: a lay's pullers are a request's from layer 0's tokens, " +
                                 std::to_string(npf_pull_tiles) + " program tiles past the embed turn's");
    }
    const TensixWorker &planner = workers[tiles + summers];
    // The units' tiles: in parts (NpfLayerEnds' unit_parts) a unit's are `unit_span` program tiles
    // (npf_unit_order), the layout's tile the first of them, and in place the tiles after them run the second mixes
    // and across chips plan the combine's casts under the units' turn. A lap's units have hidden records for the
    // most a lap can ask: the chip's own rows' pairs, or across chips every home's, in whole units, a unit not
    // whole a place (across chips an expert the chip holds), and its rows' shared expert's.
    const uint32_t unit_parts = ends.unit_parts, unit_span = std::max(unit_parts, 1u);
    const uint64_t lap_pairs = uint64_t(cross ? std::popcount(cross->homes) : 1) * pass_rows * TT_DSV41_TOP_K;
    const uint64_t lap_units =
        (lap_pairs + pass_rows) / TT_NPF_UNIT_ROWS + (cross ? npf_inplace_routed_slots : TT_DSV41_EXPERTS);
    if (unit_parts && (!inplace || unit_parts > TT_NPF_GATE_UP_BANKS || pass_rows % TT_NPF_UNIT_ROWS ||
                       lap_units > npf_bench_hidden_units)) {
        throw std::runtime_error("npf layer: units in parts are in place's, a gate/up bank a part or more, of "
                                 "whole units of rows, and a lap's units, " +
                                 std::to_string(lap_units) + " at the most, within the hidden records' " +
                                 std::to_string(npf_bench_hidden_units));
    }
    const NpfUnitOrder unit_order =
        npf_unit_order(workers, tiles, unit_span, inplace ? (ends.dual ? 2u : mixers) + (cross ? 1u : 0u) : 0u);
    std::vector<TensixWorker> unit_workers;
    for (uint32_t s = 0; s < unit_order.slots; ++s) {
        unit_workers.push_back(workers[unit_order.order[s * unit_span]]);
    }
    unit_workers.insert(unit_workers.end(), workers.begin() + tiles, workers.end());
    const uint32_t chain_units = npf_bench_chain_units(unit_workers, unit_order.slots, 8u),
                   shared_rows = chain_units * TT_NPF_UNIT_ROWS;
    npf_note_planner(ends, chip, planner.coord);
    const TensixWorker *routers = workers.data() + tiles + summers + 1u, *staged = routers + groups + 1u;
    for (uint32_t stage = 0; stage < TT_NPF_PLAN_STAGES; ++stage) {
        while (!inplace && stage_workers[stage].size() < stage_tiles[stage]) {
            stage_workers[stage].push_back(*staged++);
        }
    }
    std::mt19937 random(8181u);
    NpfFfnWeights made = ends.weights || by_layer ? NpfFfnWeights{} : npf_random_ffn_weights(random);
    // In place a chip runs its share of the routed experts (decode's, TT_DSV41_CHIP_EXPERTS): the bench's routes
    // all go to the first chip's, the others' biases below any score.
    for (size_t e = (cross ? cross->chips : 1u) * TT_DSV41_CHIP_EXPERTS; inplace && e < made.router.bias.size(); ++e) {
        made.router.bias[e] -= 64.0f;
        made.router.bias_vl.at(e) -= 64.0f;
    }
    // The proxies' weights are the last lap's layer's.
    const NpfFfnWeights &w = by_layer ? ends.layer_weights(last_layer).ffn : ends.weights ? *ends.weights : made;
    const auto ffn_of = [&](uint32_t layer) -> const NpfFfnWeights & {
        return by_layer ? ends.layer_weights(layer).ffn : w;
    };
    for (uint32_t at = 0; !inplace && at < 2u * groups; ++at) {
        const std::vector<uint16_t> &planes = w.held[at / groups].at(at % groups);
        write_tile_bytes(api, chip, dram_endpoint(at % groups, 1u).coord, npf_bench.planes.of(at / groups),
                         planes.data(), planes.size() * 2u);
    }
    // In place: the dense stages' parts as the chains read them.
    const NpfDenseLay dense_lay = inplace ? npf_dense_lay(std::min(attention[0], groups), attention[0]) : NpfDenseLay{};
    // The RoPE kinds of the layers the chip runs, each once in the order of its first layer: a kind's table has its
    // place among them.
    const auto rope_kind = [&](uint32_t layer) { return by_layer ? ends.layer_weights(layer).rope : ends.rope; };
    std::vector<uint32_t> rope_kinds;
    for (uint32_t l = 0; l < weight_layers; ++l) {
        if (!std::ranges::count(rope_kinds, rope_kind(l))) {
            rope_kinds.push_back(rope_kind(l));
        }
    }
    if (cached && !std::ranges::count(rope_kinds, ends.cache->rope)) {
        rope_kinds.push_back(ends.cache->rope);
    }
    const auto rope_place = [&](uint32_t layer) {
        return uint32_t(std::ranges::find(rope_kinds, rope_kind(layer)) - rope_kinds.begin());
    };
    const uint32_t cache_rope =
        cached ? uint32_t(std::ranges::find(rope_kinds, ends.cache->rope) - rope_kinds.begin()) : 0u;
    if (rope_kinds.size() > npf_bench.rope.places) {
        throw std::runtime_error("npf layer: the layers' RoPE kinds pass the map's tables");
    }
    // A parity's rows: each row's streams (BF16 values of a few binades, their sum of squares after them) and,
    // with no attention, the sublayer's output for it.
    const uint32_t parities = passes < 2u ? 1u : 2u;
    std::vector<uint8_t> streams[2], ys[2];
    for (uint32_t parity = 0; parity < parities; ++parity) {
        if (landed) {
            continue;
        }
        streams[parity].resize(size_t(pass_rows) * TT_NPF_STREAMS_BYTES);
        ys[parity].resize(size_t(pass_rows) * TT_NPF_ROW_OUT_BYTES);
        host_parallel(pass_rows, [&](size_t row) {
            std::mt19937 of_row(uint32_t(9000u + parity * npf_bench_max_rows + row));
            const auto value = [&] {
                const uint32_t bits = uint32_t(of_row());
                return uint16_t((bits & 0x807Fu) | (124u + (bits >> 8) % 6u) << 7);
            };
            uint16_t *record = (uint16_t *)(streams[parity].data() + row * TT_NPF_STREAMS_BYTES);
            uint16_t *y = (uint16_t *)(ys[parity].data() + row * TT_NPF_ROW_OUT_BYTES);
            float squares = 0.0f;
            // A row in by token id is one stream's values on every stream, as the tokens' table holds a token.
            for (uint32_t i = 0; i < values; ++i) {
                record[i] =
                    tokens && i / TT_DSV41_MHC_COLS % TT_DSV41_MHC_STREAMS ? record[i - TT_DSV41_MHC_COLS] : value();
                const float f = std::bit_cast<float>(uint32_t(record[i]) << 16);
                squares += f * f;
            }
            std::memcpy(record + values, &squares, 4u);
            npf_streams_mark((uint8_t *)record, NpfStore::image(uint32_t(row)) ? TT_NPF_ROW_IMAGE : 0u);
            std::generate(y, y + dim, value);
        });
        if (ends.rows_streams) {
            streams[parity] = ends.rows_streams[parity];
        }
        if (!device_in && !chunk_tokens) {
            npf_write_records(api, chip, npf_bench.streams.of(parity), streams[parity], TT_NPF_STREAMS_BYTES);
        }
        if (!attends) {
            npf_write_records(api, chip, npf_bench.y_in.of(parity), ys[parity], TT_NPF_ROW_OUT_BYTES);
        }
    }
    // The attention's: its weights, a parity's rows' x, and the rows' RoPE rows, every pass's the same.
    const std::vector<uint32_t> checked = {1u, pass_rows - 2u};
    NpfAttnWeights attn;
    std::vector<NpfAttnRow> attended;
    std::vector<uint8_t> xs[TT_NPF_IN_PLACES];
    // The passes whose x the proxies have: a parity's, or those a lander's chip still holds.
    const uint32_t kept_x = ends.lander ? std::min(passes, uint32_t(TT_NPF_IN_PLACES)) : 2u;
    // Engram's add: its wkv banks, its gate weights and a parity's rows' x records.
    std::vector<uint8_t> wkv_w, engram_x[2];
    std::vector<float> gate_w;
    std::vector<std::vector<uint32_t>> lists;
    // A lander's checked rows as they landed: their streams, and each one's main KV, its selection's entries.
    std::vector<std::vector<uint8_t>> landed_streams(checked.size()), landed_kvs(checked.size());
    // What the attention's proxies take from the chip once it has run.
    std::function<void()> attend_after = [] {};
    // With a chunk's laps its layers, what the last lap's proxies take from the chips once they have run: the home's
    // first position, its rows' x as the layer before left them, the home before's alike, and for a request's first
    // home past its first chunk the entries the last home's cast carried it, the last the position before its first.
    struct NpfChainHeld {
        bool read = false;
        uint32_t first = 0;
        std::vector<uint8_t> own, before, carried;
    } chained;
    // The home's rows of the ring at a request's end inside the last chunk, as compared where they landed.
    uint32_t end_ring_rows = 0;
    // The rows of the last lap's layer's ring at the home's first position, as compared at its carry.
    uint32_t carry_rows = 0;
    // A source layer's prompts' caches: each its own pages, which hold a round's entries.
    std::vector<NpfPromptCaches> caches;
    const bool paged = source || fed;
    // A lap's dispatch and sums take its rows that count (TtNpfCounted) in a request's run across chips with a
    // chunk's laps its layers, from the lap's segments' first line; elsewhere every row counts.
    const bool counts = request && layers && attends && !piped;
    const auto counted_at = [&](uint32_t lap) { return counts ? npf_bench.lap_segments.of(lap) : 0u; };
    const uint32_t chunk_rows = request ? cross->request * pass_rows : pass_rows;
    if (ends.count_from &&
        (!counts || ends.chunks_posted || ends.count_from >= (end_rows ? end_rows : chunk_rows))) {
        throw std::runtime_error("npf layer: the rows that count from one on (count_from) are a request's last "
                                 "chunk's before its end, in a run by layer that is not posted");
    }
    // A home's rows that count as the shared expert's plan takes them, or a throw by name.
    const auto counted_taken = [&](TtNpfCounted counted) {
        if (!npf_plan_takes_shared(chain_units, counted, pass_rows, unit_parts != 0u)) {
            throw std::runtime_error("npf layer: the home's " + std::to_string(counted.count) +
                                     " rows that count from " + std::to_string(counted.first) +
                                     " start off a unit's row in more than one chain of the shared expert's");
        }
        return counted;
    };
    // The home's rows that count in the expert stages of a chunk's laps: the chunk's from its row `from` to the
    // request's end `end` rows into it (0: no end inside it).
    const auto counted_rows = [&](uint32_t from, uint32_t end) {
        return counted_taken(counts ? npf_home_counted(cross->place, pass_rows, from, end ? end : chunk_rows)
                                    : TtNpfCounted{0u, pass_rows});
    };
    // The home's in the upper lap of layer `layer` after the request's last chunk, the one from `position` that ends
    // `end` rows into it (0: at its end): of the rows the lap runs here (rows_before), those the layer reaches back
    // to from the request's end (npf_counted_reach), in the rows of the chunk the home runs: a turn's first chunk
    // starts at its held state's end's floor (npf_start_floor), off a home's rows in the request's positions. A
    // ring lap has no expert stage and its words are every row.
    const auto upper_counted = [&](uint32_t layer, uint32_t position, uint32_t end) {
        if (!counts || layer >= expert_layers) {
            return TtNpfCounted{0u, pass_rows};
        }
        const uint32_t back = rows_before(position, end) ? chunk_rows : 0u;
        return counted_taken(
            npf_home_reached(cross->place, pass_rows, back + (end ? end : chunk_rows), npf_counted_reach(layer) +
                             ((npf_previous_home(end, pass_rows, chunk_rows) || npf_previous_wrap(end, chunk_rows) ||
                               npf_tail_ring(end) || npf_short_prior(end)) ? npf_start_grain : 0u)));
    };
    // Lap `pass`'s, of the chunk from `position` that ends `end` rows into it: an encoder lap's are the chunk's from
    // its row `from` to that end, an upper lap's its layer's reach.
    const auto lap_counted = [&](uint32_t pass, uint32_t position, uint32_t end, uint32_t from) {
        return upper_lap(pass) ? upper_counted(weight_layer(pass), position, end) : counted_rows(from, end);
    };
    // The run's last chunk's laps', by the chunk's layer, and the last lap's, which a checked run holds it to.
    std::vector<TtNpfCounted> chunk_counted;
    for (uint32_t l = 0; l < std::max(layers, 1u); ++l) {
        chunk_counted.push_back(lap_counted(l, last_position, end_rows, ends.count_from));
    }
    const TtNpfCounted last_counted = chunk_counted[layers ? last % layers : 0u];
    // Lap `pass`'s segments where its tiles take them. With a chunk's laps its layers the lap's rows are those of
    // the request's chunk whose first home's first row is at `position`: the lap's own in the run, or the one a
    // posted chunk's laps take.
    // The chunk ends `end` rows into it (0: at its end), which an upper lap's rows go by (rows_before). An encoder
    // lap's rows that count are the chunk's from its row `from` to that end; an upper lap's its layer's reach back
    // from the request's end.
    // In a packed chunk (`packed`, NpfChunkPart) the home's rows are its own request's, from the position its home
    // has there, and those that count are its own request's before that request's end: an upper lap's its layer's
    // reach back from that end over the request's own homes (npf_part_reached), the ring lap's every row.
    const auto write_lap_segments = [&](uint32_t pass, uint32_t position, uint32_t end, uint32_t from,
                                        const std::vector<NpfChunkPart> &packed) {
        const NpfChunkPart *part = packed.empty() ? nullptr : &npf_chunk_part(packed, cross->place);
        const uint32_t part_rows = !part ? 0u : part->end_rows ? part->end_rows : part->homes * pass_rows;
        const uint32_t part_reach = upper_lap(pass) ? npf_counted_reach(weight_layer(pass)) +
                                                     (npf_tail_ring(part_rows) ? npf_start_grain : 0u)
                                                   : UINT32_MAX;
        const TtNpfCounted counted =
            !part                       ? lap_counted(pass, position, end, from)
            : !counts || ring_lap(pass) ? TtNpfCounted{0u, pass_rows}
                                        : counted_taken(npf_part_reached(*part, cross->place, pass_rows, part_reach));
        const bool before = upper_lap(pass) && rows_before(position, end);
        const uint32_t rows_position = position - (before ? cross->request * pass_rows : 0u);
        const uint32_t moved = layers ? own_position(rows_position, packed) - chunk_position(pass / layers) : 0u;
        std::vector<TtNpfSegment> segments = npf_parts_segments(parts, pass);
        for (TtNpfSegment &segment : segments) {
            const uint32_t i = npf_row_place(parts, pass, segment.first).prompt;
            segment.position += moved;
            segment.table = paged ? caches[i].table : npf_bench.tables.addr;
            segment.state = source ? caches[i].state : 0u;
            // In place a lap's layer's slot's caches, and a source lap's state.
            const uint32_t slot = layer_slot[weight_layer(pass)];
            if (slot != no_slot) {
                segment.table = caches[slot].table;
                segment.state = layer_is_source(weight_layer(pass)) ? caches[slot].state : 0u;
            }
            segment.tokens = 0u;
            // A request's home takes the positions before its own from the home before's cast: a packed request's
            // first home from position 0 none.
            segment.ring |= request && segment.position ? TT_NPF_RING_CARRIED : 0u;
        }
        // A request's home has a chunk's carry where the cast of the home before it left it: the last home's of the
        // chunk before for the first home, or in an upper lap that goes round the homes its cast of the lap itself,
        // and the home before's of the lap for any other (npf_window_lists).
        const uint32_t units = pass_rows / TT_NPF_UNIT_ROWS;
        const uint32_t carry_unit = !request ? 0u
                                    : layers ? npf_carry_unit(units, pass / layers, pass % layers)
                                             : units;
        // The first upper layer's rows come in as the encoder's last lap left them, kept a place a chunk of the
        // table by its parity: the lap's own chunk's, or for the chunk before's rows the one before it.
        const uint32_t kept = layers ? upper_kept(pass, before) : 0u;
        const NpfRowsIn rows_in = upper_laps && weight_layer(pass) == encoder
                                      ? NpfRowsIn{npf_bench.x_kept.of(kept), npf_bench.streams_kept.of(kept)}
                                      : NpfRowsIn{};
        npf_write_segments_at(api, chip, layers ? npf_bench.lap_segments.of(pass) : npf_bench.segments.of(pass),
                              segments, carry_unit, counted, rows_in);
        // The cache layer's turns of a chunk's last lap take the lap's rows on its own pages.
        if (kept_lap(pass)) {
            for (TtNpfSegment &segment : segments) {
                segment.table = caches[cache_slot].table;
                segment.state = 0u;
            }
            npf_write_segments_at(api, chip, cache_segments(pass / layers), segments, carry_unit, counted);
        }
    };
    // Row `row` of this home's, an image's at `at` of the prompt `prompt`: its layer 0 inputs where the rows-in tile
    // lays a token's, in the stores of the table's chunk `place`.
    const auto write_image_row = [&](uint32_t place, uint32_t prompt, uint32_t at, uint32_t row) {
        const uint8_t *inputs = npf_table_image(*ends.tables, prompt, at);
        npf_write_one(api, chip, npf_bench.streams.of(place), row, inputs, TT_NPF_STREAMS_BYTES);
        npf_write_one(api, chip, npf_bench.x_attn.of(place), row, inputs + TT_NPF_STREAMS_BYTES, TT_NPF_ROW_BYTES);
    };
    // The ids of this home's rows of the request's chunk from `position`, in the place of the table's chunk `place`;
    // in a packed chunk (`packed`) its own request's, that request's prompt's. An image's row is the host's
    // (TT_NPF_TOKEN_HOST), written here with the ids.
    const auto write_chunk_tokens = [&](uint32_t place, uint32_t position, const std::vector<NpfChunkPart> &packed) {
        const uint32_t prompt = packed.empty() ? 0u : npf_chunk_part(packed, cross->place).prompt;
        const uint32_t first = own_position(position, packed);
        std::vector<uint32_t> ids(pass_rows);
        for (uint32_t row = 0; row < pass_rows; ++row) {
            ids[row] = ends.tables->token(prompt, first + row);
            if (dsv41_image_word_is(int32_t(ids[row]))) {
                write_image_row(place, prompt, first + row, row);
                ids[row] = TT_NPF_TOKEN_HOST;
            }
        }
        write_tile_bytes(api, chip, dram_endpoint(0u, 1u).coord, npf_bench.tokens.of(place), ids.data(),
                         ids.size() * 4u);
    };
    // Engram's lookups on the device: the ids of the positions of the request's chunk from `position`, every home's,
    // on every chip, in the place of the table's chunk `place`. In a packed chunk (`packed`) each home's are its own
    // request's, of that request's prompt from its own first position: no n-gram reaches into another request.
    const auto write_chunk_engram_ids = [&](uint32_t place, uint32_t position,
                                            const std::vector<NpfChunkPart> &packed) {
        const uint32_t positions = cross->request * pass_rows;
        std::vector<uint32_t> ids;
        for (uint32_t p = 0; p < positions; ++p) {
            const NpfChunkPart *part = packed.empty() ? nullptr : &npf_chunk_part(packed, p / pass_rows);
            const uint32_t prompt = part ? part->prompt : 0u;
            const uint32_t at = part ? part->position + p - part->first_home * pass_rows : position + p;
            const NpfEngramIds of = ends.engram_ids(prompt, at);
            const bool absent = of[0] == TT_NPF_ENGRAM_NO_ID;
            if (!absent &&
                std::ranges::any_of(of, [](uint32_t id) { return id >= TT_DSV41_ENGRAM_COMPRESSED_VOCAB; })) {
                throw std::runtime_error("npf layer: position " + std::to_string(at) + " of prompt " +
                                         std::to_string(prompt) + "'s ids for Engram's lookups are not compressed ids");
            }
            ids.insert(ids.end(), of.begin(), of.end());
        }
        write_tile_bytes(api, chip, dram_endpoint(0u, 1u).coord, npf_bench.engram_ids.of(place), ids.data(),
                         ids.size() * 4u);
    };
    if (attends) {
        attn = by_layer         ? ends.layer_weights(last_layer).attn
               : ends.attention ? *ends.attention
                                : npf_random_attn_weights(random, source);
        // The layers' RoPE tables, a kind's once; the proxies take the last lap's layer's.
        std::vector<uint8_t> rope;
        for (uint32_t place = 0; place < rope_kinds.size(); ++place) {
            std::vector<uint8_t> table = npf_write_rope(api, chip, reach, rope_kinds[place], place);
            if (place == rope_place(last_layer)) {
                rope = std::move(table);
            }
        }
        if (paged && reach / 2u > npf_bench_kv_pages * TT_DSV41_KV_PAGE_ENTRIES) {
            throw std::runtime_error("npf layer: a prompt's entries of " + std::to_string(rounds) +
                                     " passes pass the bench's pages");
        }
        for (uint32_t i = 0; paged && i < prompts; ++i) {
            caches.push_back(npf_caches_of(ends, i, 2u));
            npf_write_bench_tables(api, chip, ends, i, caches[i].kv, caches[i].index);
        }
        for (uint32_t slot = 0; slot < source_slots; ++slot) {
            caches.push_back(npf_inplace_slot_caches(slot, 2u));
            if (!npf_caches_hold(caches[slot], reach / 2u)) {
                throw std::runtime_error("npf layer: the request's entries of " + std::to_string(reach) +
                                         " positions pass a source's pages");
            }
            npf_write_bench_tables(api, chip, ends, slot, caches[slot].kv, caches[slot].index);
        }
        // The cache layer's slot holds an entry a position, and its turns' segments a place a chunk past the laps'.
        if (cached) {
            caches.push_back(npf_inplace_slot_caches(cache_slot, 1u));
            if (!npf_caches_hold(caches[cache_slot], reach) ||
                passes + passes / layers > npf_bench.lap_segments.places) {
                throw std::runtime_error("npf layer: the request's entries of " + std::to_string(reach) +
                                         " positions pass the cache layer's pages, or its chunks' segments the map's "
                                         "places");
            }
            npf_write_bench_tables(api, chip, ends, cache_slot, caches[cache_slot].kv, caches[cache_slot].index);
        }
        for (uint32_t pass = 0; !piped && pass < rounds; ++pass) {
            const bool ends_here = layers && pass / layers + 1u == passes / layers;
            write_lap_segments(pass, layers ? run_position(pass / layers) : 0u, run_end(layers ? pass / layers : 0u),
                               ends_here ? ends.count_from : 0u, ends.packed);
        }
        for (uint32_t parity = 0; parity < parities; ++parity) {
            // A lander's rows' x stand in until they have landed: the sinks are drawn from them.
            xs[parity] = ends.rows_x ? ends.rows_x[parity]
                                     : npf_random_x_rows(pass_rows, 0x40000000u + parity * npf_bench_max_rows);
            if (!device_in && !chunk_tokens) {
                npf_write_records(api, chip, npf_bench.x_attn.of(parity), xs[parity], TT_NPF_ROW_BYTES);
            }
        }
        for (uint32_t chunk = 0; chunk_tokens && chunk < passes / layers; ++chunk) {
            write_chunk_tokens(chunk, run_position(chunk), ends.packed);
        }
        for (uint32_t chunk = 0; lookups && chunk < passes / layers; ++chunk) {
            write_chunk_engram_ids(chunk, run_position(chunk), ends.packed);
        }
        for (uint32_t pass = parities; pass < kept_x; ++pass) {
            xs[pass] = xs[pass % parities];
        }
        // Layer 0's rows in: a parity's row r is token parity * pass_rows + r, whose place in the table holds its
        // streams and its x; a pass's ids are its parity's.
        std::vector<uint8_t> table;
        for (uint32_t t = 0; tokens && t < parities * pass_rows; ++t) {
            const uint8_t *of_streams = streams[t / pass_rows].data() + size_t(t % pass_rows) * TT_NPF_STREAMS_BYTES;
            const uint8_t *of_x = xs[t / pass_rows].data() + size_t(t % pass_rows) * TT_NPF_ROW_BYTES;
            std::vector<uint8_t> inputs(of_streams, of_streams + TT_NPF_STREAMS_BYTES);
            inputs.insert(inputs.end(), of_x, of_x + TT_NPF_ROW_BYTES);
            const std::vector<uint8_t> once = npf_embed_once(inputs);
            table.insert(table.end(), once.begin(), once.end());
        }
        if (tokens) {
            npf_write_records(api, chip, npf_bench.embed.addr, table, TT_NPF_EMBED_ONCE_BYTES);
        }
        for (uint32_t pass = 0; tokens && pass < rounds; ++pass) {
            std::vector<uint32_t> ids(pass_rows);
            std::iota(ids.begin(), ids.end(), pass % parities * pass_rows);
            write_tile_bytes(api, chip, dram_endpoint(0u, 1u).coord, npf_bench.tokens.of(pass), ids.data(),
                             ids.size() * 4u);
        }
        const uint32_t dense[3] = {TT_NPF_STAGE_Q, TT_NPF_STAGE_OA, TT_NPF_STAGE_OB};
        const uint32_t banks_addr[3] = {npf_bench.q_weights.addr, npf_bench.oa_weights.addr, npf_bench.ob_weights.addr};
        const std::vector<uint8_t> *banks[3] = {&attn.q, &attn.oa, &attn.ob};
        for (uint32_t s = 0; !inplace && s < 3u; ++s) {
            for (uint32_t coord : banks_coord[dense[s]]) {
                write_tile_bytes(api, chip, coord, banks_addr[s], banks[s]->data(), banks[s]->size());
            }
        }
        // Engram's add: the wkv banks where its chains read them, the gate weights, and a parity's rows' x.
        std::mt19937 engram_random(8585u);
        if (ends.wkv) {
            wkv_w = npf_random_banks(engram_random, TT_NPF_WKV_UNIT_BANKS, TT_DSV41_WO_B_SECTION_CHUNKS);
            gate_w.resize(TT_DSV41_MHC_STREAMS * TT_DSV41_DIM);
            std::generate(gate_w.begin(), gate_w.end(),
                          [&] { return 0.5f + float(engram_random() % 4096u) / 4096.0f; });
        }
        if (ends.wkv && ends.engram) {
            wkv_w = ends.engram->wkv;
            gate_w = ends.engram->gate;
        }
        if (wkv_w.size() != (ends.wkv ? size_t(TT_NPF_WKV_UNIT_BANKS) * TT_NPF_DENSE_BANK_BYTES : 0u) ||
            gate_w.size() != (ends.wkv ? TT_DSV41_MHC_STREAMS * TT_DSV41_DIM : 0u)) {
            throw std::runtime_error("npf layer: Engram's weights are not its wkv tiles' banks and its gate's");
        }
        for (uint32_t coord : banks_coord[TT_NPF_STAGE_WKV]) {
            write_tile_bytes(api, chip, coord, npf_bench.wkv_weights.addr, wkv_w.data(), wkv_w.size());
        }
        // A parity's rows' x records: what a link brings, or random table rows from the host in every place of
        // the parity's passes.
        for (uint32_t parity = 0; ends.wkv && parity < parities; ++parity) {
            if (ends.records) {
                engram_x[parity] = *ends.records;
                continue;
            }
            engram_x[parity] =
                ends.rows_records ? *ends.rows_records : npf_random_engram_records(engram_random, pass_rows);
            for (uint32_t place = parity; place < npf_bench.engram_x.places; place += parities) {
                npf_write_records(api, chip, npf_bench.engram_x.of(place), engram_x[parity],
                                  TT_NPF_ENGRAM_RECORD_BYTES);
            }
        }
        if (fed) {
            lists.assign(pass_rows, {});
        }
        if (selected && !paged && !source_slots) {
            attn.kv = dsv41_random_kv_entries(random, kv_entries / TT_MVMUL_TILE_DIM);
            attn.table.assign(TT_DSV41_KV_PAGES, 0u);
            attn.table[0] = npf_bench.kv.addr;
            lists = npf_prompt_selections(pass_rows, pass_rows, kv_entries, random);
            npf_write_kv(api, chip, attn.table, attn.kv);
        }
        if (source) {
            lists = scan ? std::vector<std::vector<uint32_t>>(pass_rows)
                         : npf_prompt_selections(pass_rows, pass_rows / prompts, pass_rows / prompts / 2u, random);
        }
        for (uint32_t parity = 0; selected && !scan && !fed && !source_slots && parity < parities; ++parity) {
            npf_write_records(api, chip, npf_bench.selections.of(parity), npf_selection_records(lists),
                              TT_NPF_SELECTION_BYTES);
        }
        // A checked row's position, and the x of the row that had a position of its prompt, in the pass it had.
        const uint32_t round = last % rounds;
        std::vector<uint32_t> positions, owners;
        for (uint32_t row : checked) {
            const NpfRowPlace at = npf_row_place(parts, round, row);
            positions.push_back(at.position + past - last_back);
            owners.push_back(at.prompt);
            // The proxies take a landed row's window from the x of the passes its chip still holds.
            const uint32_t from = at.position - std::min(at.position, TT_DSV41_WINDOW_SLOTS - 1u);
            if (landed && passes > 2u && npf_row_at(parts, at.prompt, from).pass + kept_x <= round) {
                throw std::runtime_error("npf layer: a lander's row's window is within the passes its chip holds");
            }
        }
        const auto x_of = [&, round, owners](size_t i, uint32_t position) -> const uint8_t * {
            // A chained run's last lap: the x the layer before left, the home's or the home before's.
            if (chained.read) {
                const bool own = position >= chained.first;
                const std::vector<uint8_t> &rows = own ? chained.own : chained.before;
                const uint32_t row = own ? position - chained.first : pass_rows + position - chained.first;
                return rows.empty() ? nullptr : rows.data() + size_t(row) * TT_NPF_ROW_BYTES;
            }
            // A request's position is a row of a home of a chunk, and every home has the bench's x of the chunk.
            if (request) {
                return xs[position / (cross->request * pass_rows) % kept_x].data() +
                       size_t(position % pass_rows) * TT_NPF_ROW_BYTES;
            }
            const NpfRowAt at = npf_row_at(parts, owners[i], position);
            return xs[(last - round + at.pass) % kept_x].data() + size_t(at.row) * TT_NPF_ROW_BYTES;
        };
        // Checked row i's main KV: a reuse layer's, or the entries of its selection as a source layer's compressor
        // makes them of its prompt's rows; a lander's row's as its chip holds them.
        const auto kv_of = [&, x_of](size_t i) {
            if (landed || source_slots) {
                return landed_kvs[i];
            }
            if (!source) {
                return attn.kv;
            }
            const std::vector<uint32_t> &list = lists[checked[i]];
            const size_t entries = list.empty() ? 0u : *std::ranges::max_element(list) + 1u;
            std::vector<uint8_t> kv(entries * TT_DSV41_KV_ENTRY_BYTES);
            host_parallel(list.size(), [&](size_t n) {
                const uint32_t e = list[n];
                const std::vector<uint8_t> entry =
                    npf_source_entry_expected(attn, e, x_of(i, 2u * e), x_of(i, 2u * e + 1u));
                std::memcpy(kv.data() + size_t(e) * TT_DSV41_KV_ENTRY_BYTES, entry.data(), entry.size());
            });
            return kv;
        };
        attended = npf_attn_rows_expected(attn, rope, checked, positions, x_of, lists, kv_of, random,
                                          ends.attention == nullptr && attn.sinks.empty());
        if (ends.attention_out) {
            *ends.attention_out = attn;
        }
        // What a lander brought, read once the chip has run: the last passes' x, the checked rows' streams, and
        // what its link carried against what the chip before holds.
        const auto carried = [&, round, fed] {
            const size_t before = ends.lander->ports[chip][ends.lander->end.channel].peer;
            for (uint32_t pass = last + 1u - kept_x; pass <= last; ++pass) {
                xs[pass % kept_x] = npf_read_records(api, chip, npf_bench.x_in.of(pass), pass_rows, TT_NPF_ROW_BYTES);
            }
            const auto same = [&](const char *what, uint32_t row, const std::vector<uint8_t> &sent,
                                  const std::vector<uint8_t> &got) {
                if (sent != got) {
                    throw std::runtime_error("npf layer: row " + std::to_string(row) + "'s " + what +
                                             " did not land as chip " + std::to_string(before) + " holds it");
                }
            };
            for (size_t i = 0; i < checked.size(); ++i) {
                const uint32_t row = checked[i];
                const auto pair = [&](const NpfBenchStore &sent, const NpfBenchStore &got, uint32_t stride,
                                      uint32_t bytes) {
                    return std::pair{npf_read_one(api, before, sent.of(last), row, stride, bytes),
                                     npf_read_one(api, chip, got.of(last), row, stride, bytes)};
                };
                // What the chip before sent: its last site's, or its Engram site's; or, from a table chain's last
                // chip, the row's token's layer 0 inputs.
                const bool added = ends.lander->added;
                auto of_streams = pair(added ? npf_bench.streams_added : npf_bench.streams_next, npf_bench.streams_in,
                                       TT_NPF_STREAMS_BYTES, TT_NPF_STREAMS_BYTES);
                auto of_x = pair(added ? npf_bench.x_added : npf_bench.x_next, npf_bench.x_in, TT_NPF_ROW_BYTES,
                                 TT_NPF_ROW_X_BYTES + 4u);
                if (ends.lander->embeds) {
                    const NpfTableSource tokens_of =
                        ends.tables ? *ends.tables : npf_table_bench_source(pass_rows / prompts);
                    const NpfRowPlace at = npf_row_place(parts, round, row);
                    const std::vector<uint8_t> inputs = tokens_of.embed(tokens_of.token(at.prompt, at.position));
                    of_streams.first.assign(inputs.begin(), inputs.begin() + TT_NPF_STREAMS_BYTES);
                    of_x.first.assign(inputs.begin() + TT_NPF_STREAMS_BYTES,
                                      inputs.begin() + TT_NPF_STREAMS_BYTES + TT_NPF_ROW_X_BYTES + 4u);
                    // A row that is not its token's: the token its record names, where the chip has the records,
                    // and the earlier pass whose row the place holds, if one's.
                    if (of_streams.first != of_streams.second && ends.wkv) {
                        const std::vector<uint8_t> line =
                            npf_read_one(api, chip, npf_bench.engram_x.of(last), row, TT_NPF_ENGRAM_RECORD_BYTES, 64u,
                                         TT_NPF_ENGRAM_X_BYTES);
                        uint32_t token;
                        std::memcpy(&token, line.data() + TT_NPF_LINE_TOKEN * 4u, 4u);
                        std::fprintf(stderr, "npf layer: row %u's record names token %u, the schedule's is %u\n", row,
                                     token, tokens_of.token(at.prompt, at.position));
                    }
                    for (uint32_t back = 1; of_streams.first != of_streams.second && back <= round; ++back) {
                        const NpfRowPlace was = npf_row_place(parts, round - back, row);
                        const std::vector<uint8_t> earlier = tokens_of.embed(tokens_of.token(was.prompt, was.position));
                        if (std::equal(of_streams.second.begin(), of_streams.second.end(), earlier.begin())) {
                            throw std::runtime_error("npf layer: row " + std::to_string(row) +
                                                     "'s streams are those of " + std::to_string(back) +
                                                     " passes before the last");
                        }
                        if (back == 64u) {
                            break;
                        }
                    }
                }
                same("streams", row, of_streams.first, of_streams.second);
                same("x", row, of_x.first, of_x.second);
                landed_streams[i] = of_streams.second;
                if (!fed) {
                    continue;
                }
                const auto record = pair(npf_bench.selections_in, npf_bench.selections_in, TT_NPF_SELECTION_BYTES,
                                         TT_NPF_SELECTION_BYTES);
                same("selection", row, record.first, record.second);
                uint32_t count;
                std::memcpy(&count, record.second.data(), 4u);
                if (count > TT_DSV41_SELECT_TOP) {
                    throw std::runtime_error("npf layer: row " + std::to_string(row) + "'s selection of " +
                                             std::to_string(count) + " entries");
                }
                const uint32_t *list = (const uint32_t *)(record.second.data() + 64u);
                lists[row].assign(list, list + count);
            }
        };
        // A lander's checked rows' main KVs from the chip's pages, a fed reuse layer's entries as the chip before
        // holds them, and a source's entry of a checked row's position as the compressor's proxy makes it of the
        // rows that landed.
        const auto paged_kvs = [&, x_of, positions, owners, caches, fed] {
            const size_t before = ends.lander->ports[chip][ends.lander->end.channel].peer;
            for (size_t i = 0; i < checked.size(); ++i) {
                const std::vector<uint32_t> &list = lists[checked[i]];
                const NpfPromptCaches &pages = caches[owners[i]];
                landed_kvs[i].assign(
                    list.empty() ? 0u : size_t(*std::ranges::max_element(list) + 1u) * TT_DSV41_KV_ENTRY_BYTES, 0u);
                for (uint32_t e : list) {
                    const std::vector<uint8_t> entry = npf_read_kv_entry(api, chip, pages, e);
                    if (fed && entry != npf_read_kv_entry(api, before, pages, e)) {
                        throw std::runtime_error("npf layer: entry " + std::to_string(e) + " did not land as chip " +
                                                 std::to_string(before) + " holds it");
                    }
                    std::memcpy(landed_kvs[i].data() + size_t(e) * TT_DSV41_KV_ENTRY_BYTES, entry.data(), entry.size());
                }
                const uint32_t e = positions[i] / 2u;
                if (source && npf_read_kv_entry(api, chip, pages, e) !=
                                  npf_source_entry_expected(attn, e, x_of(i, 2u * e), x_of(i, 2u * e + 1u))) {
                    throw std::runtime_error("npf layer: entry " + std::to_string(e) +
                                             " is not the compressor's proxy's of the rows that landed");
                }
            }
        };
        // Scan tiles' selections: a checked row's against the top of the proxy's scores of its quad's operands
        // over its prompt's index K in the chip, then the rows' attention again with them, its sinks kept.
        const auto after = [&, x_of, kv_of, positions, owners, rope, caches, carried, paged_kvs] {
            if (landed) {
                carried();
            }
            for (size_t i = 0; scan && i < checked.size(); ++i) {
                const uint32_t row = checked[i], in_quad = row % TT_NPF_SCAN_ROWS, seen = (positions[i] + 1u) / 2u;
                std::array<NpfQRow, TT_NPF_SCAN_ROWS> quad;
                host_parallel(quad.size(), [&](size_t r) {
                    const uint32_t position = positions[i] - in_quad + uint32_t(r);
                    quad[r] = npf_q_row_expected(attn.q_srca, attn.q_norm, attn.kv_norm,
                                                 (const float *)(rope.data() + size_t(position) * TT_NPF_ROPE_BYTES),
                                                 x_of(i, position));
                });
                std::vector<uint8_t> keys;
                for (uint32_t n = 0; n < 2u * ((seen + 63u) / 64u); ++n) {
                    const std::vector<uint8_t> chunk = npf_read_index_chunk(api, chip, caches[owners[i]], n);
                    keys.insert(keys.end(), chunk.begin(), chunk.end());
                }
                lists[row] =
                    npf_select_expected(npf_scan_scores_expected(npf_q_scan_user(quad.data()), keys)[in_quad], seen);
                const std::vector<uint8_t> got = npf_read_one(api, chip, npf_bench.selections_in.of(last), row,
                                                              TT_NPF_SELECTION_BYTES, TT_NPF_SELECTION_BYTES);
                uint32_t count;
                std::memcpy(&count, got.data(), 4u);
                if (count != lists[row].size() ||
                    std::memcmp(got.data() + 64u, lists[row].data(), lists[row].size() * 4u) != 0) {
                    throw std::runtime_error("npf layer: row " + std::to_string(row) + "'s selection of " +
                                             std::to_string(seen) + " entries is not the top of the proxy's scores");
                }
            }
            if (landed && selected) {
                paged_kvs();
            }
            attended = npf_attn_rows_expected(attn, rope, checked, positions, x_of, lists, kv_of, random, false);
        };
        if (scan || landed) {
            attend_after = after;
        }
        // A chained run's last lap by the proxies: its rows as the chips hold them of the layer before (the host's at
        // a chunk's first layer), a home's first rows' window the home before's of the same layer, and the first
        // home's past the first chunk the entries the last home's cast carried it. Those the last home carries it
        // in the last lap are compared as they landed.
        const auto chained_after = [&, x_of, kv_of, positions, rope, round] {
            const uint32_t chunk = last / layers, layer = last % layers, units = pass_rows / TT_NPF_UNIT_ROWS;
            constexpr uint32_t carried_rows = TT_NPF_CARRY_UNITS * TT_NPF_UNIT_ROWS;
            // The lap's rows as they came in: the layer before's on the chips, or a chunk's first layer's by token
            // on them, or the host's.
            const bool on_chips = layer || chunk_tokens;
            const bool added = layer && layer_adds(last_layer - 1u);
            // The first upper layer's are the encoder's last lap's, kept.
            const bool kept_in = upper_laps && layer == encoder;
            const uint32_t x_from = !layer    ? npf_bench.x_attn.of(chunk)
                                    : kept_in ? npf_bench.x_kept.of(upper_kept(last, last_before))
                                    : added   ? npf_bench.x_added.of(last - 1u)
                                              : npf_bench.x_next.of(last - 1u);
            const uint32_t streams_from = !layer    ? npf_bench.streams.of(chunk)
                                          : kept_in ? npf_bench.streams_kept.of(upper_kept(last, last_before))
                                          : added   ? npf_bench.streams_added.of(last - 1u)
                                                    : npf_bench.streams_next.of(last - 1u);
            const auto x_held = [&](size_t of) {
                return on_chips ? npf_read_records(api, of, x_from, pass_rows, TT_NPF_ROW_BYTES) : xs[chunk % 2u];
            };
            if (chunk_tokens) {
                npf_check_rows_in(api, chip, *ends.tables, chunk_position(chunk) + past, pass_rows,
                                  npf_bench.streams.of(chunk), npf_bench.x_attn.of(chunk));
            }
            const auto entries_held = [&](size_t of, uint32_t lap, uint32_t unit) {
                return npf_read_records(api, of,
                                        npf_bench.entries.of(lap) +
                                            unit * (TT_NPF_UNIT_ROWS / TT_BH_DRAM_CHANNELS) * TT_NPF_ENTRY_BYTES,
                                        carried_rows, TT_NPF_ENTRY_BYTES);
            };
            chained.first = npf_row_place(parts, round, 0u).position + past - last_back;
            chained.own = x_held(chip);
            // An upper lap that goes round the homes: the home after the end's rows do not go on from the home
            // before's, and it and the first home take that home's cast of the lap as it landed, each in its carry
            // of the lap (npf_carry_unit).
            const bool around = upper_lap(last) && upper_ring(last_position, end_rows);
            const bool begins = around && cross->place == ring_begins(end_rows);
            if (cross->place && !begins) {
                chained.before = x_held(cross->before);
            }
            if ((cross->place == 0u && chained.first) || (cross->place && begins)) {
                chained.carried = entries_held(chip, last, npf_carry_unit(units, chunk, layer));
            }
            if (around && (cross->place == 0u || begins) &&
                chained.carried != entries_held(cross->before, last, units - TT_NPF_CARRY_UNITS)) {
                throw std::runtime_error("npf layer: the home before's entries of the upper lap did not land as chip " +
                                         std::to_string(cross->before) + " holds them");
            }
            // `rows` rows from row `first` of the layer's ring of a request that ends `end` rows into the chunk, as
            // its place holds them (npf_ring_place).
            const auto ring_held = [&](uint32_t end, uint32_t first, uint32_t rows) {
                const NpfRingPlace place = npf_ring_place(cross->order, pass_rows, layers, last, end);
                return npf_read_records_from(api, place.chip, place.addr, place.first + first, rows,
                                             TT_NPF_ENTRY_BYTES);
            };
            if (cross->place == 0u && !around &&
                ring_held(0u, 0u, carried_rows) != entries_held(cross->before, last, units - TT_NPF_CARRY_UNITS)) {
                throw std::runtime_error("npf layer: the last home's entries did not land on the first for the "
                                         "chunk after as chip " +
                                         std::to_string(cross->before) + " holds them");
            }
            // Any other home's carry of the lap: the ring at its first position, as the home before holds its rows.
            if (cross->place != 0u && entries_held(chip, last, npf_carry_unit(units, chunk, layer)) !=
                                          entries_held(cross->before, last, units - TT_NPF_CARRY_UNITS)) {
                throw std::runtime_error("npf layer: the entries of chip " + std::to_string(cross->before) +
                                         "'s last rows did not land at home " + std::to_string(cross->place) +
                                         "'s carry of the lap's layer as that chip holds them");
            }
            carry_rows = cross->place != 0u ? carried_rows : 0u;
            // A request's end inside the last chunk: this home's rows of the ring at it as the home after the
            // end's holds them.
            const NpfEndRing ring = npf_end_ring(*cross, pass_rows, end_rows);
            if (ring.rows) {
                const std::vector<uint8_t> own = npf_read_records_from(api, chip, npf_bench.entries.of(last),
                                                                       ring.first, ring.rows, TT_NPF_ENTRY_BYTES);
                const std::vector<uint8_t> there = ring_held(end_rows, ring.at, ring.rows);
                uint32_t unlike = 0, first_unlike = 0, zero = 0;
                for (uint32_t r = ring.rows; r-- > 0u;) {
                    const auto row = there.begin() + ptrdiff_t(r) * TT_NPF_ENTRY_BYTES;
                    const bool differs =
                        !std::equal(row, row + TT_NPF_ENTRY_BYTES, own.begin() + ptrdiff_t(r) * TT_NPF_ENTRY_BYTES);
                    unlike += differs;
                    first_unlike = differs ? r : first_unlike;
                    zero += std::all_of(row, row + TT_NPF_ENTRY_BYTES, [](uint8_t b) { return b == 0u; });
                }
                if (unlike) {
                    throw std::runtime_error(
                        "npf layer: the ring at the request's end did not land on chip " + std::to_string(ring.to) +
                        " as home " + std::to_string(cross->place) + " holds its rows: of its " +
                        std::to_string(ring.rows) + " rows from row " + std::to_string(ring.first) + ", the ring's " +
                        std::to_string(ring.at) + ", " + std::to_string(unlike) + " differ, the first its row " +
                        std::to_string(first_unlike) + "; " + std::to_string(zero) + " rows of the place are zeros");
                }
            }
            end_ring_rows = ring.rows;
            for (size_t i = 0; i < checked.size(); ++i) {
                const uint8_t *of_host = streams[chunk % 2u].data() + size_t(checked[i]) * TT_NPF_STREAMS_BYTES;
                landed_streams[i] = on_chips ? npf_read_one(api, chip, streams_from, checked[i], TT_NPF_STREAMS_BYTES,
                                                            TT_NPF_STREAMS_BYTES)
                                             : std::vector<uint8_t>(of_host, of_host + TT_NPF_STREAMS_BYTES);
            }
            chained.read = true;
            if (layer_slot[last_layer] != no_slot) {
                const uint32_t source_at = last - (last_layer - layer_source[last_layer]);
                const uint32_t ratio = layer_ratio(last_layer);
                const NpfPromptCaches &pages = caches.at(layer_slot[last_layer]);
                lists.assign(pass_rows, {});
                for (size_t i = 0; i < checked.size(); ++i) {
                    const NpfSourceRow held =
                        npf_source_row_held(api, chip, *cross, pages, npf_bench.selections_in.of(source_at), checked[i],
                                            positions[i], pass_rows, ratio);
                    lists[checked[i]] = held.list;
                    landed_kvs[i] = held.kv;
                    if (!layer_scans(last_layer)) {
                        continue;
                    }
                    // A scan's own lap: the row's selection the top of the proxy's scores of its quad over the
                    // index K the chip holds, and in a source's its position's entry the compressor's proxy's.
                    const uint32_t in_quad = checked[i] % TT_NPF_SCAN_ROWS, e = positions[i] / 2u;
                    std::array<NpfQRow, TT_NPF_SCAN_ROWS> quad;
                    host_parallel(quad.size(), [&](size_t r) {
                        const uint32_t position = positions[i] - in_quad + uint32_t(r);
                        quad[r] = npf_q_row_expected(
                            attn.q_srca, attn.q_norm, attn.kv_norm,
                            (const float *)(rope.data() + size_t(position) * TT_NPF_ROPE_BYTES), x_of(i, position));
                    });
                    const uint32_t seen = (positions[i] + 1u) / ratio;
                    if (held.list !=
                        npf_select_expected(npf_scan_scores_expected(npf_q_scan_user(quad.data()), held.keys)[in_quad],
                                            seen)) {
                        throw std::runtime_error("npf layer: row " + std::to_string(checked[i]) + "'s selection of " +
                                                 std::to_string(seen) +
                                                 " entries is not the top of the proxy's scores");
                    }
                    if (!layer_is_source(last_layer)) {
                        continue;
                    }
                    if (npf_read_kv_entry(api, chip, pages, e) !=
                        npf_source_entry_expected(attn, e, x_of(i, 2u * e), x_of(i, 2u * e + 1u))) {
                        throw std::runtime_error("npf layer: entry " + std::to_string(e) +
                                                 " is not the compressor's proxy's of the rows the chip holds");
                    }
                }
            }
            const std::vector<std::vector<uint32_t>> none;
            attended =
                npf_attn_rows_expected(attn, rope, checked, positions, x_of, layer_selects(last_layer) ? lists : none,
                                       kv_of, random, false, [&](size_t, uint32_t position) {
                                           return chained.carried.data() +
                                                  size_t(carried_rows + position - chained.first) * TT_NPF_ENTRY_BYTES;
                                       });
        };
        if (layers) {
            attend_after = chained_after;
        }
    }
    // In place each layer's weights lie in their places, the last lap's layer's attention the proxies'; its experts'
    // places are the chip's of the run's.
    const uint32_t of_chips = cross ? cross->chip : 0u;
    const NpfPlacement in_order = npf_placement_in_order(cross ? cross->chips : 1u);
    const auto placement_of = [&](uint32_t layer) -> const NpfPlacement & {
        return by_layer ? ends.layer_weights(layer).placement : in_order;
    };
    std::vector<std::vector<TtNpfExpert>> layer_places;
    for (uint32_t l = 0; inplace && l < weight_layers; ++l) {
        const NpfAttnWeights *of_attn = !attends ? nullptr : !by_layer ? &attn : &ends.layer_weights(l).attn;
        if (!ends.laid) {
            npf_lay_layer_weights(api, chip, of_chips, l, ffn_of(l), placement_of(l), of_attn, dense_lay);
        }
        if (l < expert_layers) {
            layer_places.push_back(npf_inplace_experts_of(ffn_of(l), of_chips, l, placement_of(l)));
        }
    }
    if (!inplace) {
        layer_places.push_back(npf_lay_experts(api, chip, w));
    }
    const std::vector<TtNpfExpert> &places = layer_places[0];
    TtNpfLayout layout = npf_bench_layout(unit_workers, unit_order.slots, chain_units, summers, !inplace);
    npf_layout_parts(layout, unit_parts);
    layout.round_chains = ends.round_chains;
    if (ends.odd_banks_noc1 && !inplace) {
        throw std::runtime_error("npf: DRAM is asked on NoC 0 only; odd banks on NoC 1 are the in-place bench's");
    }
    layout.odd_banks_noc1 = ends.odd_banks_noc1;
    if (ends.copy_budget && (!ends.cross || !ends.unit_parts || mixers >= TT_BH_DRAM_CHANNELS ||
                             !ends.copy_budget_later || !ends.copy_request_laps)) {
        throw std::runtime_error("npf: the experts' copies are cast in place across chips under the units' down "
                                 "parts, a copy tile a channel, at a budget for a request's first chunk and one for "
                                 "its later ones, a request so many laps");
    }
    if (ends.table_sets && (!ends.cross || ends.layers == 0u || ends.layers > TT_NPF_POST_SETS)) {
        throw std::runtime_error("npf: table sets are a chunk's layers' in place across chips");
    }
    for (uint32_t stage = 0; stage < TT_NPF_PLAN_STAGES; ++stage) {
        layout.stage[stage].tiles = stage_tiles[stage];
        layout.stage[stage].lanes = stage == TT_NPF_STAGE_WKV ? ends.wkv_lanes : 1u;
        layout.stage[stage].go_addr = npf_stage_place(stage).go;
        for (uint32_t i = 0; !inplace && i < stage_tiles[stage]; ++i) {
            layout.stage[stage].coord[i] = stage_workers[stage][i].coord;
        }
    }
    std::vector<uint32_t> coords, nonces;
    size_t programs_most = 0;
    const auto loaded = [&](const TensixWorker &worker, const auto &job) {
        load_ep32_job(api, chip, worker.coord, job);
        coords.push_back(worker.coord);
        nonces.push_back(job.nonce);
    };
    for (const TensixWorker &worker : workers) {
        hold_ep32_worker(api, chip, worker.coord);
    }
    for (const std::vector<uint32_t> &stage_banks : banks_coord) {
        for (const TensixWorker &worker : stage_workers[&stage_banks - banks_coord]) {
            if (!stage_banks.empty()) {
                hold_ep32_worker(api, chip, worker.coord);
            }
        }
    }
    for (uint32_t t = 0; !inplace && t < tiles; ++t) {
        loaded(workers[t], npf_tile_planned(api, chip, workers[t], passes, shared_rows, planner.coord,
                                            plan_at.done + t * go_bytes));
    }
    for (uint32_t i = 0; i < summers; ++i) {
        const uint32_t first = pass_rows / summers * i;
        loaded(workers[tiles + i],
               npf_sums_load(api, chip, workers[tiles + i], npf_bench_experts(), first,
                             i + 1u < summers ? pass_rows / summers : pass_rows - first, shared_rows, passes,
                             planner.coord, plan_at.done + (tiles + i) * go_bytes));
    }
    for (uint32_t g = 0; !inplace && g < groups; ++g) {
        loaded(routers[g], npf_router_load(api, chip, routers[g], w.router, g, 0u, pass_rows, passes,
                                           routers[groups].coord, npf_merge_place().progress + g * go_bytes));
    }
    if (!inplace) {
        loaded(routers[groups], npf_merge_load(api, chip, routers[groups], pass_rows, passes, planner.coord,
                                               plan_at.done + (tiles + summers) * go_bytes));
    }
    // The pumps of the layer's links, its lander's and then its sender's.
    std::vector<TtPumpConfig> pumps;
    const auto link_load = [&](const TensixWorker &worker, const NpfLayerLink &link, auto table, uint32_t rows,
                               uint32_t answer) {
        for (uint32_t pass = 0; link.records && pass < TT_NPF_STORE_PLACES; ++pass) {
            table[pass].oa_addr = link.records->of(pass);
        }
        return npf_layer_link_load(api, chip, worker, *link.link, link.sends, table, rows, passes, planner.coord,
                                   answer, pumps);
    };
    // Tile `i` of a stage over `rows` of the pass's rows from `first`. A stage of the attention is chains of
    // tiles: a chain's last tile reads the banks and each hands them to the one before it.
    const auto stage_load = [&](uint32_t stage, uint32_t i, const TensixWorker &worker, uint32_t first, uint32_t rows) {
        const uint32_t *coord = layout.stage[stage].coord, length = chain_of(stage);
        const uint32_t in_chain = attends ? i % length : 0u;
        const uint32_t answer = plan_at.done + npf_plan_stage_answer(stage, i) * go_bytes, site = stage / 2u;
        const uint32_t from = in_chain + 1u < length ? coord[i + 1u] : 0u, to = in_chain ? coord[i - 1u] : 0u;
        const uint32_t dram = banks_coord[stage].empty() ? 0u : banks_coord[stage][i / length];
        const auto table = npf_bench_stage_stores(worker, stage, device_in, selects, ends.wkv != 0u);
        switch (stage) {
            case TT_NPF_STAGE_MIX_IN:
            case TT_NPF_STAGE_MIX_OUT:
                loaded(worker, npf_mix_load(api, chip, worker, w.params[site], table, npf_bench.planes.of(site), first,
                                            rows, passes, planner.coord, answer));
                break;
            case TT_NPF_STAGE_SITE_IN:
            case TT_NPF_STAGE_SITE_OUT:
                loaded(worker, npf_site_load(api, chip, worker, w.norm[site], table, first, rows, passes, planner.coord,
                                             answer));
                break;
            case TT_NPF_STAGE_Q:
                loaded(worker, npf_q_load(api, chip, worker, attn.q_norm, attn.kv_norm, table, first, rows, dram,
                                          npf_bench.q_weights.addr, from, to, source, passes, planner.coord, answer));
                break;
            case TT_NPF_STAGE_COMPRESS:
                loaded(worker,
                       npf_compress_load(api, chip, worker, attn.compress, 2u, table, passes, planner.coord, answer));
                break;
            case TT_NPF_STAGE_IN:
                loaded(worker, link_load(worker, links[i], table, rows, answer));
                break;
            case TT_NPF_STAGE_EMBED:
                loaded(worker, npf_embed_load(api, chip, worker, table, first, rows, parities * pass_rows, passes,
                                              planner.coord, answer));
                break;
            case TT_NPF_STAGE_OUT:
                loaded(worker, link_load(worker, links[landers], table, rows, answer));
                break;
            case TT_NPF_STAGE_SCAN:
                if (scan_chip) {
                    loaded(worker, link_load(worker, links[scan_links + i], table, pass_rows, answer));
                    break;
                }
                loaded(worker, npf_scan_load(api, chip, worker, table, first, rows, 2u, passes, planner.coord, answer));
                break;
            case TT_NPF_STAGE_CORE:
                loaded(worker, npf_core_load(api, chip, worker, attn.sinks, selected, table, first, rows, passes,
                                             planner.coord, answer));
                break;
            case TT_NPF_STAGE_OA:
            case TT_NPF_STAGE_OB:
                loaded(worker,
                       npf_dense_load(api, chip, worker,
                                      stage == TT_NPF_STAGE_OA ? TT_EP32_KIND_NPF_OA : TT_EP32_KIND_NPF_OB, table,
                                      first, rows, dram,
                                      stage == TT_NPF_STAGE_OA ? npf_bench.oa_weights.addr : npf_bench.ob_weights.addr,
                                      from, to, passes, planner.coord, answer));
                break;
            case TT_NPF_STAGE_WKV: {
                // A lane's tiles take every lanes-th pass from the lane's.
                const uint32_t lanes = ends.wkv_lanes, lane = i / (ends.wkv / lanes);
                if (passes <= lane) {
                    throw std::runtime_error("npf layer: fewer passes than its wkv stage's lanes");
                }
                loaded(worker,
                       npf_dense_load(api, chip, worker, TT_EP32_KIND_NPF_WKV, table, first, rows, dram,
                                      npf_bench.wkv_weights.addr, from, to, (passes - lane + lanes - 1u) / lanes,
                                      planner.coord, answer, lane, lanes));
                break;
            }
            case TT_NPF_STAGE_ENGRAM:
                loaded(worker, npf_site_load(api, chip, worker, w.norm[1], table, first, rows, passes, planner.coord,
                                             answer, gate_w));
                break;
        }
    };
    // A stage's tiles over the pass's rows: mix tiles whole chunks of mixes, site tiles whole batches, the
    // attention's as many units each, and each tile of the rows in the whole pass by its own way.
    for (uint32_t stage = 0; stage < TT_NPF_PLAN_STAGES; ++stage) {
        const uint32_t count = inplace ? 0u : stage_tiles[stage];
        if (count == 0u) {
            continue;
        }
        const bool sited =
            stage == TT_NPF_STAGE_SITE_IN || stage == TT_NPF_STAGE_SITE_OUT || stage == TT_NPF_STAGE_ENGRAM;
        const bool mixed = stage == TT_NPF_STAGE_MIX_IN || stage == TT_NPF_STAGE_MIX_OUT;
        // A lane's tiles share the pass's rows.
        const uint32_t lane_tiles = count / layout.stage[stage].lanes;
        const uint32_t grain = sited ? batch : mixed ? TT_NPF_MIXES_CHUNK : pass_rows / lane_tiles;
        const uint32_t grains = pass_rows / grain;
        const bool whole = stage == TT_NPF_STAGE_IN || stage == TT_NPF_STAGE_EMBED;
        for (uint32_t i = 0; i < count; ++i) {
            const uint32_t in_lane = i % lane_tiles;
            const uint32_t first = whole ? 0u : grains * in_lane / lane_tiles * grain;
            const uint32_t end = whole ? pass_rows : grains * (in_lane + 1u) / lane_tiles * grain;
            stage_load(stage, i, stage_workers[stage][i], first, end - first);
        }
    }
    if (!inplace) {
        const std::vector<TtNpfGo> answers(TT_NPF_PLAN_ANSWERS);
        const std::array<TtNpfStores, TT_NPF_STORE_PLACES> table = npf_bench_store_table(workers[tiles], shared_rows);
        write_tile_bytes(api, chip, planner.coord, plan_at.stores, table.data(), sizeof(table));
        write_tile_bytes(api, chip, planner.coord, plan_at.experts, places.data(), places.size() * sizeof(TtNpfExpert));
        write_tile_bytes(api, chip, planner.coord, plan_at.layout, &layout, sizeof(layout));
        write_tile_bytes(api, chip, planner.coord, plan_at.done, answers.data(), answers.size() * sizeof(TtNpfGo));
        loaded(planner, TtNpfPlanJob{ep32_nonce(), 0, TT_EP32_KIND_NPF_PLAN, pass_rows, passes, plan_at.stores,
                                     plan_at.experts, plan_at.layout, plan_at.done, plan_at.work, plan_at.work_bytes,
                                     plan_at.cycles, 0u, npf_stream_passes, npf_stream_behind});
    }
    // In place: a lap's turns are q's front and its q_b, the core's rows, wo_a's head groups, wo_b's parts of y, the
    // first mixes, the first site's rows, the router's groups, the merge, the experts' units as the pacer plans them,
    // the sums' rows beside the second mixes, and the last site's rows; a stage's tiles the first of the chip's.
    // Across chips the merge is followed by the dispatch's plan and its casts, and the units by the combine's
    // casts.
    // In parts the units' down parts have the turn after the units'. A request over the homes has the window's cast
    // in a turn of its own after q_b's, and the core's turn waits for the home before's.
    // A chunk's rows in by token id have the lap's first turn, which the laps of its other layers idle through.
    const uint32_t window_turns = request ? 1u : 0u, token_turns = chunk_tokens ? 1u : 0u;
    // A run with a source layer has two turns more before the core's, its new entries' cast and its scan; the
    // compress tile runs under the window's cast. A run with Engram's lookups has them too: a module's lap's
    // blocks' cast has the entries' cast's turn.
    const uint32_t source_turns = source_slots || lookups ? 2u : 0u;
    const uint32_t inplace_core = 3u + window_turns + token_turns + source_turns, inplace_scan = inplace_core - 1u;
    // A run with an Engram add has two turns more after the last site's: its wkv tiles' and its site's.
    const uint32_t engram_turns = engram_slots ? 2u : 0u;
    // A run with the cache layer has three turns more after those: its compressor's batches', its compress tile's
    // and its new entries' cast.
    const uint32_t cache_turns = cached ? 3u : 0u;
    const uint32_t inplace_turns = (cross ? 14u : 11u) + (unit_parts ? 1u : 0u) + window_turns + token_turns +
                                   source_turns + engram_turns + cache_turns;
    const uint32_t inplace_experts = (cross ? 11u : 9u) + window_turns + token_turns + source_turns;
    // The run's n-th entries' cast is lap `lap`'s: a chunk's are its source laps' and then the cache layer's.
    const uint32_t entry_casts = source_slots + (cached ? 1u : 0u);
    const auto source_lap = [&](uint32_t lap) { return lap / layers * entry_casts + layer_slot[weight_layer(lap)]; };
    const auto cache_cast = [&](uint32_t lap) { return lap / layers * entry_casts + cache_slot; };
    // The run's n-th module's lap is lap `lap`, and the run's first.
    const auto module_lap = [&](uint32_t lap) { return (lap / layers + (ends.load_wide ? 2u : 0u)) * engram_slots + engram_slot[weight_layer(lap)]; };
    const uint32_t first_add =
        uint32_t(std::ranges::find_if(engram_slot, [](uint32_t s) { return s != no_slot; }) - engram_slot.begin());
    // Source lap `lap`'s entries' casts, its rows those of the request's chunk from `position`: their marks hold the
    // homes' entries gates to the lap before the next, which for a chunk's last source lap is in the chunk after.
    // The first upper layer's lap scans the cache layer's entries: a mark stops before it as before a source's. A
    // scan layer's lap waits for no cast, so a mark passes it.
    const auto entries_mark = [&](uint32_t lap) {
        uint32_t next = lap + 1u;
        while (!layer_casts(weight_layer(next))) {
            ++next;
        }
        return npf_cast_mark(table_lap(next) - 1u);
    };
    // In a packed chunk (`packed`) the home's entries are its own request's, from its own first position, and go
    // to that request's homes alone.
    const auto write_entries_lists = [&](uint32_t lap, uint32_t position, const std::vector<NpfChunkPart> &packed, uint32_t source_page = 0u) {
        const NpfPromptCaches &of = caches.at(layer_slot[weight_layer(lap)]);
        npf_entries_lists(api, chip, *cross, own_cross(packed), of.kv, of.index, own_position(position, packed) / 2u,
                          pass_rows / 2u, entries_mark(lap), source_lap(lap), source_page);
    };
    // The cache layer's entries' cast after lap `lap`, a chunk's last, its rows those of the request's chunk from
    // `position`: an entry a position, and the mark a source lap after `lap` would leave, the cache layer's own.
    const auto write_cache_lists = [&](uint32_t lap, uint32_t position, const std::vector<NpfChunkPart> &packed, uint32_t source_page = 0u) {
        const NpfPromptCaches &of = caches.at(cache_slot);
        npf_entries_lists(api, chip, *cross, own_cross(packed), of.kv, of.index, own_position(position, packed),
                          pass_rows, entries_mark(lap + 1u), cache_cast(lap), 2u * source_page);
    };
    // Lap `lap`'s window's lists, its rows those of the request's chunk from `position`, which ends `end` rows into
    // it, where the chunk's posts name `upper` of its upper laps. Where those go round the homes (upper_ring) the
    // first home waits in each for the last home's cast of the lap, which then lands in its carry of the lap. The
    // last home's marks of a chunk with upper laps do not pass an upper lap before its own cast: they name the
    // encoder's last lap, an upper lap its own, and the last lap named the chunk after's encoder's last, which that
    // chunk's first home waits for. That mark is then the chunk's last cast's, round the homes or not: once the first
    // home's gate holds it nothing of the chunk is still to land on the first home (NpfInplacePosts' begins).
    // In a packed chunk (`packed`) the entries go from home to home of the home's own request and the ring at its end
    // is that request's, at its own end (npf_window_lists), in an upper lap as in the encoder's: its upper laps go
    // round no homes (upper_ring), and its marks name the laps an unpacked chunk's do, round the run's homes.
    const auto window_lists = [&](uint32_t lap, uint32_t position, uint32_t end, uint32_t upper,
                                  const std::vector<NpfChunkPart> &packed) {
        const uint32_t units = pass_rows / TT_NPF_UNIT_ROWS;
        NpfWindowWrap wrap = npf_window_wrap(lap, units, layers);
        if (upper) {
            const uint32_t first = lap / layers * layers, named = first + encoder + upper - 1u;
            wrap.mark_lap = lap == named ? first + layers + encoder - 1u : upper_lap(lap) ? lap : first + encoder - 1u;
        }
        if (upper && upper_ring(position, end) && upper_lap(lap)) {
            wrap.to_lap = lap;
            wrap.to_unit = npf_carry_unit(units, lap / layers, lap % layers);
        }
        const NpfChunkPart *part = packed.empty() ? nullptr : &npf_chunk_part(packed, cross->place);
        const uint32_t own_end = !part ? end : part->end_rows ? part->end_rows : part->homes * pass_rows;
        npf_window_lists(api, chip, *cross, own_cross(packed), lap, pass_rows, layers, chunk_laps, wrap, own_end,
                         part != nullptr, position != 0u);
    };
    // A posted chunk's own in DRAM (NpfCrossLap's chunk): with its first lap its rows' ids, and its post's laps'
    // segments, the window's lists with the request's end, and its source laps' and the cache layer's entries'
    // lists.
    // A packed chunk's post (its `parts`) is its requests' each from position 0 or a turn's start, through the
    // encoder's laps and the upper laps its posts name, in a run not checked: the proxies hold one request over the
    // homes. It is from position 0 and laid by no post (its turns' carries are the host's lay on their own first
    // homes), so its upper laps go round no homes and run no kept rows of the chunk before (upper_ring, rows_before),
    // as a packed chunk's not posted do.
    const auto chunk_writes = [&](const NpfChunkPost &of) {
        last_post = of;
        if (!of.parts.empty()) {
            npf_chunk_parts_hold(of.parts, cross->request, pass_rows);
            if (of.position || of.laid || of.end_rows || ends.checked || !std::ranges::all_of(of.parts, part_starts)) {
                throw std::runtime_error("npf layer: a packed chunk's post is its requests' each from position 0 or "
                                         "a turn's start, with no position, lay or end of its own, in a run not "
                                         "checked");
            }
        }
        if (of.first == 0u) {
            write_chunk_tokens(of.place, of.position, of.parts);
        }
        if (of.first == 0u && lookups) {
            write_chunk_engram_ids(of.place, of.position, of.parts);
        }
        if (of.upper > upper_laps || of.first + of.count > encoder + of.upper) {
            throw std::runtime_error("npf layer: a posted chunk's laps are the encoder's and the " +
                                     std::to_string(of.upper) + " upper laps its posts name, of the table's " +
                                     std::to_string(upper_laps) + ": a post of " + std::to_string(of.count) +
                                     " laps from lap " + std::to_string(of.first));
        }
        const uint32_t first_lap = of.place * layers + of.first;
        for (uint32_t lap = first_lap; lap < first_lap + of.count; ++lap) {
            write_lap_segments(lap, of.position, of.end_rows, 0u, of.parts);
            window_lists(lap, of.position, of.end_rows, of.upper, of.parts);
            if (source_slots && layer_is_source(weight_layer(lap))) {
                write_entries_lists(lap, of.position, of.parts, own_page(of));
            }
            if (kept_lap(lap)) {
                write_cache_lists(lap, of.position, of.parts, own_page(of));
            }
        }
    };
    if (inplace) {
        constexpr uint32_t unit_rows = TT_NPF_UNIT_ROWS, dram_channels = TT_BH_DRAM_CHANNELS;
        // A unit's q_b tiles, and its front's: as many, a place's each at most.
        const uint32_t unit_count = pass_rows / unit_rows, q_back = attention[0], q_front = std::min(q_back, groups);
        const uint32_t ob_parts = TT_NPF_OB_JOBS / npf_ob_part_jobs;
        // The router's and the merge's shares of the rows: two batches a tile, as the tiles allow.
        const uint32_t default_shares = std::min(pass_rows / batch / 2u, tiles / groups);
        // The dense stages' chains: a unit a tile, `unit_count` tiles of a column each south of the one before, as
        // many chains as the columns hold. A chain is a part of a stage's stream: its last tile reads the banks
        // and each hands them to the tile north of it, over links no other chain's banks take.
        std::vector<uint32_t> south(tiles, 1u), dense_chains;
        for (uint32_t t = tiles - 1u; t-- > 0u;) {
            const bool above = workers[t + 1u].x == workers[t].x && workers[t + 1u].y == workers[t].y + 1u;
            south[t] = above ? south[t + 1u] + 1u : 1u;
        }
        for (uint32_t t = 0; t < tiles;) {
            const bool whole = south[t] >= unit_count;
            if (whole) {
                dense_chains.push_back(t);
            }
            t += whole ? unit_count : 1u;
        }
        if (dense_chains.size() < std::max({ob_parts, npf_oa_parts, q_back, engram_slots ? npf_wkv_chains : 0u,
                                            cached ? npf_q_compress_chains : 0u}) ||
            tiles < std::max({sites, attention[1] + mixers, groups, cached ? cross->casts + 1u : 0u})) {
            throw std::runtime_error("npf layer: in place a stage's tiles pass the chip's " + std::to_string(tiles) +
                                     " or its parts the columns' " + std::to_string(dense_chains.size()) + " chains");
        }
        if (lookups && (tiles < cross->casts + npf_inplace_halves_tiles || cross->request % npf_inplace_halves_tiles)) {
            throw std::runtime_error("npf layer: Engram's halves tiles are " +
                                     std::to_string(npf_inplace_halves_tiles) +
                                     " after the cast tiles, each an equal share of the homes");
        }
        // A source layer's q: its compressor's batches a chain each past the front's, its indexer's dim chunks a
        // chain each from the second channels' first, clear of the cast tiles and the compress tile.
        constexpr uint32_t compress_chains = npf_q_compress_chains;
        constexpr uint32_t index_chain = dram_channels;
        if (source_slots && (q_front != dram_channels || dense_chains.size() < index_chain + TT_DSV41_INDEX_Q_JOBS ||
                             dense_chains[index_chain] <= cross->casts)) {
            throw std::runtime_error("npf layer: in place a source layer's q unit is in parts, its compressor's on " +
                                     std::to_string(compress_chains) + " chains past its front's " +
                                     std::to_string(dram_channels) + " (" + std::to_string(q_front) +
                                     " asked) and its indexer's on " + std::to_string(TT_DSV41_INDEX_Q_JOBS) +
                                     " from chain " + std::to_string(index_chain) +
                                     " past the cast tiles, of the columns' " + std::to_string(dense_chains.size()));
        }
        // A tile's place in the units' order, and the units' tiles.
        std::vector<uint32_t> unit_rank(tiles);
        for (uint32_t i = 0; i < tiles; ++i) {
            unit_rank[unit_order.order[i]] = i;
        }
        const uint32_t unit_tiles = layout.tiles * unit_span;
        if (unit_parts && npf_place().cycles + 64u + sizeof(NpfCycles) > TT_EP32_OUTPUT_END) {
            throw std::runtime_error("npf layer: a units tile's L1 has no room for its down parts' cycles");
        }
        for (uint32_t lap = 0; request && lap < passes; ++lap) {
            const uint32_t chunk = layers ? lap / layers : 0u;
            window_lists(lap, run_position(chunk), run_end(chunk), run_upper(chunk), ends.packed);
        }
        for (uint32_t lap = 0; source_slots && lap < passes; ++lap) {
            if (layer_is_source(weight_layer(lap))) {
                write_entries_lists(lap, run_position(lap / layers), ends.packed);
            }
        }
        for (uint32_t lap = 0; cached && lap < passes; ++lap) {
            if (kept_lap(lap)) {
                write_cache_lists(lap, run_position(lap / layers), ends.packed);
            }
        }
        // A module's lap's blocks' casts: their marks hold the homes' blocks gates to the lap before the next, which
        // for a chunk's last module's lap is in the chunk after.
        for (uint32_t lap = 0; lookups && lap < passes; ++lap) {
            if (!layer_adds(weight_layer(lap))) {
                continue;
            }
            uint32_t next = lap + 1u;
            while (!layer_adds(weight_layer(next))) {
                ++next;
            }
            npf_blocks_lists(api, chip, *cross, engram_slot[weight_layer(lap)], pass_rows,
                             npf_cast_mark(table_lap(next) - 1u), module_lap(lap));
        }
        host_stage("its writes and lists");
        NpfPrograms programs(npf_bench.programs.addr, tiles);
        programs.paired = ends.dual;
        programs.narrow = bool(ends.load_wide);
        // Reuse each resident query B stream. Two independent chains take disjoint
        // columns of its weights, keeping the same reduction for each output.
        static const bool short_schedule = [] {
            const char *value = std::getenv("TT_LAB_NPF_SHORT_SCHEDULE");
            return value && std::string_view(value) == "1";
        }();
        static_assert(batch == 32u && groups == 8u && dram_channels == 8u);
        const bool split = short_schedule && programs.narrow && pass_rows == 128u;
        if (split && (q_back != 16u || TT_DSV41_ATTN_CHUNKS != 2u * q_back ||
                      dense_chains.size() < 2u * q_back || tiles < 32u)) {
            throw std::runtime_error("npf: short schedule needs 32 query chains");
        }
        const uint32_t dense_shares = split ? 2u : 1u;
        const uint32_t router_shares = split ? pass_rows / batch : default_shares;
        const uint32_t merge_grain = split ? 8u : batch;
        const uint32_t merge_shares = split ? pass_rows / merge_grain : router_shares;
        for (uint32_t n = 0; n < passes * tiles; ++n) {
            const uint32_t t = n % tiles, lap = n / tiles;
            const TensixWorker &worker = workers[t];
            const TtNpfStores lap_stores = npf_bench_stores(worker, shared_rows, lap);
            npf_stores_first = lap;
            // The lap's layer's weights: its FFN half's, its attention's, the heads' sinks (the bench's drawn ones
            // for a layer with none) and its planes' and RoPE table's places.
            const uint32_t wl = weight_layer(lap);
            const NpfFfnWeights &lw = ffn_of(wl);
            const NpfAttnWeights &la = by_layer && wl != last_layer ? ends.layer_weights(wl).attn : attn;
            const std::vector<uint32_t> &sinks = la.sinks.empty() ? attn.sinks : la.sinks;
            uint32_t turn = 0;
            // The tile's entry of the next turn: `load`'s job if it is one of the stage's `count` tiles, the
            // chip's from `from`.
            // A turn's stages lie on tiles of their own: `also` is another stage of the turn `entry` began.
            // A ring lap is over after the window's cast: its later turns have no job.
            bool busy = true, over = false;
            const auto also_if = [&](bool mine, auto &&load, uint32_t go_word = 0u) {
                if (mine && !over) {
                    programs.add(t, turn, go_word, load);
                    busy = true;
                }
            };
            const auto also = [&](uint32_t count, auto &&load, uint32_t go_word = 0u, uint32_t from = 0u) {
                also_if(t - from < count, load, go_word);
            };
            const auto entry_if = [&](bool mine, auto &&load, uint32_t go_word = 0u) {
                if (!busy) {
                    programs.idle(t, turn);
                }
                ++turn;
                busy = false;
                also_if(mine, load, go_word);
            };
            const auto entry = [&](uint32_t count, auto &&load, uint32_t go_word = 0u, uint32_t from = 0u) {
                entry_if(t - from < count, load, go_word);
            };
            // Tile `index`'s rows of a stage of `count` tiles, whole grains of `grain`: the first and how many.
            const auto share = [&](uint32_t index, uint32_t count, uint32_t grain) {
                const uint32_t grains = pass_rows / grain, of = std::min(index, count);
                const uint32_t first = grains * of / count * grain;
                return std::pair<uint32_t, uint32_t>{first, grains * std::min(of + 1u, count) / count * grain - first};
            };
            const auto stage_stores = [&](uint32_t stage) {
                auto table = npf_bench_stage_stores(worker, stage, false, selects);
                if (layers) {
                    npf_chain_stores(table[0], stage, lap, layers, lap % layers != 0u && layer_adds(wl - 1u));
                }
                // The first upper layer's rows come in as the encoder's last lap left them, kept: its tiles take
                // the place from the lap's segments' first line (write_lap_segments), which a post can pick.
                const bool kept_in = upper_laps && wl == encoder;
                if (kept_in && stage == TT_NPF_STAGE_Q) {
                    table[0].x_addr = 0u;
                }
                if (kept_in && (stage == TT_NPF_STAGE_MIX_IN || stage == TT_NPF_STAGE_SITE_IN)) {
                    table[0].streams_addr = 0u;
                }
                // A layer on a source's entries takes the selections the source's scan left of the chunk.
                if (layer_slot[wl] != no_slot) {
                    table[0].selected_addr = npf_bench.selections_in.of(lap - (wl - layer_source[wl]));
                }
                if (stage == TT_NPF_STAGE_SITE_OUT) {
                    table[0].x_addr = site_x(lap);
                    table[0].streams_out_addr = site_streams(lap);
                }
                table[0].rope_addr = npf_bench.rope.of(rope_place(wl));
                return table;
            };
            // Mix tile `m`'s rows of a mix stage of `mixers` tiles: whole chunks.
            const auto mixes = [&](uint32_t site, uint32_t stage, uint32_t m) {
                const uint32_t chunks = pass_rows / TT_NPF_MIXES_CHUNK;
                const uint32_t first = chunks * m / mixers * TT_NPF_MIXES_CHUNK;
                return npf_mix_load(api, chip, worker, lw.params[site], stage_stores(stage),
                                    npf_bench.planes.of(2u * wl + site), first,
                                    chunks * (m + 1u) / mixers * TT_NPF_MIXES_CHUNK - first);
            };
            // The tile's place in the dense stages' chains: its chain a stage's part, its place down the chain the
            // unit, the tiles it takes banks from and hands them to.
            const uint32_t part = uint32_t(std::ranges::upper_bound(dense_chains, t) - dense_chains.begin()) - 1u;
            const uint32_t unit = part < dense_chains.size() ? t - dense_chains[part] : unit_count;
            const bool dense = unit < unit_count;
            const uint32_t from = dense && unit + 1u < unit_count ? workers[t + 1u].coord : 0u;
            const uint32_t to = dense && unit ? workers[t - 1u].coord : 0u;
            // A chain's head reads through its part's endpoint: two heads at one would each have half its rate.
            const uint32_t banks_from = npf_read_coord(part % dram_channels, 1u + part / dram_channels % 2u);
            if (chunk_tokens) {
                const uint32_t embeds = std::min(sites, pass_rows / npf_embed_grain);
                entry_if(lap % layers == 0u && t < embeds, [&] {
                    const auto [first_row, row_count] = share(t, embeds, npf_embed_grain);
                    return npf_embed_load(api, chip, worker, stage_stores(TT_NPF_STAGE_EMBED), first_row, row_count,
                                          TT_DSV41_VOCAB);
                });
                also_if(ends.pull && lap % layers == 0u && t - embeds < npf_pull_tiles,
                        [&] { return npf_pull_load(api, chip, lap / layers, t - embeds); });
            }
            // A unit's front over its front tiles, equal shares of its places, then its q_b over its q_b tiles,
            // equal shares of the chunks; a unit's one q tile takes it whole.
            // A source layer's unit has its compressor's batches on the chains past its front's, beside it, and
            // its indexer's dim chunks on the chains from `index_chain` under the window's cast.
            // The first upper layer's unit is a source's whole and its lap has a source's scan: its entries are the
            // cache layer's turns', so it has no compress tile and no entries' cast. A scan layer's unit has the
            // indexer's dim chunks alone past its q_b: no tile is given its compressor's batches.
            const bool sourced = layer_is_source(wl), scanned = layer_scans(wl);
            const auto q_part = [&](uint32_t of, uint32_t index, uint32_t first_part, uint32_t count) {
                return npf_q_load(api, chip, worker, la.q_norm, la.kv_norm, stage_stores(TT_NPF_STAGE_Q),
                                  unit * unit_rows, unit_rows, banks_from, dense_lay.stream(wl, of, index, scanned),
                                  from, to, scanned, 0u, 0u, 0u, first_part, count);
            };
            for (uint32_t half = 0; half < 2u; ++half) {
                const bool whole = q_back == 1u;
                const uint32_t per = half ? q_back * dense_shares : q_front;
                const uint32_t each = (half ? TT_DSV41_ATTN_CHUNKS : groups) / per;
                entry_if(!(half && whole) && dense && part < per, [&] {
                    const uint32_t stream = half ? part % q_back : part;
                    const uint32_t column = half ? stream * dense_shares + part / q_back : part;
                    return q_part(half ? npf_dense_q_back : npf_dense_q_front, stream,
                                  whole ? 0u : half * groups + column * each, whole ? 0u : each);
                });
                also_if(layer_casts(wl) && half == 0u && dense && part - q_front < compress_chains, [&] {
                    return q_part(npf_dense_q_compress, part - q_front,
                                  TT_NPF_Q_STREAM_PARTS + (part - q_front) * TT_NPF_Q_COMPRESS_BATCH,
                                  TT_NPF_Q_COMPRESS_BATCH);
                });
            }
            // A lap's marks count from the laps of the rounds before it.
            const auto lapped = [&](bool mine, uint32_t lap_word, uint32_t loop_word) {
                if (mine && !over) {
                    programs.laps(t, lap_word, loop_word);
                }
            };
            if (request) {
                entry(cross->casts, [&] {
                    return npf_cast_load(api, chip, worker, *cross, lap_stores, npf_window_list_addr(lap), t);
                });
                lapped(t < cross->casts, 0u, offsetof(TtNpfCastJob, mark_base) / 4u);
                // A source layer's compress tile, under the window's cast on the tile after its.
                also_if(sourced && t == cross->casts, [&] {
                    return npf_compress_load(api, chip, worker, la.compress, 2u, stage_stores(TT_NPF_STAGE_COMPRESS),
                                             0u, 0u, 0u, layer_slot[wl]);
                });
                also_if(scanned && dense && part - index_chain < TT_DSV41_INDEX_Q_JOBS, [&] {
                    return q_part(npf_dense_q_index, part - index_chain,
                                  TT_NPF_Q_STREAM_PARTS + TT_NPF_Q_COMPRESS_PARTS + part - index_chain, 1u);
                });
                // Engram's lookups' turn of a module's lap, under the window's cast on the tiles after its: a
                // halves tile an equal share of the homes.
                also_if(lookups && layer_adds(wl) && t - cross->casts < npf_inplace_halves_tiles, [&] {
                    const uint32_t homes_each = cross->request / npf_inplace_halves_tiles;
                    return npf_halves_load(api, chip, worker, lap_stores, engram_layout.hash[engram_slot[wl]],
                                           npf_chip_halves(uint32_t(chip), engram_slot[wl]),
                                           (t - cross->casts) * homes_each, homes_each, pass_rows,
                                           npf_bench.engram_ids.of(lap / layers), cross->place,
                                           npf_bench.engram_in.of(engram_slot[wl]));
                });
            }
            over = ring_lap(lap);
            if (source_turns) {
                // Its rows' new entries to every other home, then its scan once every home's have landed.
                entry_if(sourced && t < cross->casts, [&] {
                    return npf_cast_load(api, chip, worker, *cross, lap_stores, npf_entries_list_addr(source_lap(lap)),
                                         t);
                });
                lapped(sourced && t < cross->casts, 0u, offsetof(TtNpfCastJob, mark_base) / 4u);
                // A module's lap's blocks to their homes, in the entries' cast's turn.
                also_if(lookups && layer_adds(wl) && t < cross->casts, [&] {
                    return npf_cast_load(api, chip, worker, *cross, lap_stores, npf_blocks_list_addr(module_lap(lap)),
                                         t);
                });
                lapped(lookups && layer_adds(wl) && t < cross->casts, 0u, offsetof(TtNpfCastJob, mark_base) / 4u);
                const uint32_t scans = std::min(sites, pass_rows / TT_NPF_SCAN_ROWS);
                static const bool split_scan = [] {
                    const char *s = std::getenv("TT_LAB_NPF_SPLIT_SCAN");
                    return s && std::string_view(s) == "1";
                }();
                const bool paired = split_scan && programs.narrow && pass_rows == 128u && scans == 32u &&
                                    sites >= 2u * scans;
                entry_if(scanned && t < (paired ? scans * 2u : scans), [&] {
                    const auto [first_row, row_count] = share(t % scans, scans, TT_NPF_SCAN_ROWS);
                    auto job = npf_scan_load(api, chip, worker, stage_stores(TT_NPF_STAGE_SCAN), first_row,
                                              row_count, layer_ratio(wl));
                    if (paired) {
                        job.peer = workers[(t + scans) % (2u * scans)].coord;
                        job.side = t < scans ? 1u : 2u;
                    }
                    if (inplace && upper_laps && wl >= encoder) {
                        job.block_mask_addr = npf_bench.block_masks.addr;
                        job.make_block_mask = wl == encoder;
                    }
                    return job;
                });
            }
            entry(attention[1], [&] {
                const auto [first_row, row_count] = share(t, attention[1], 1u);
                return npf_core_load(api, chip, worker, sinks, layer_selects(wl), stage_stores(TT_NPF_STAGE_CORE),
                                     first_row, row_count);
            });
            // The first mixes take the streams that came in: under the core, on the tiles after its.
            also(mixers, [&] { return mixes(0u, TT_NPF_STAGE_MIX_IN, t - attention[1]); }, 0u, attention[1]);
            entry_if(dense && part < npf_oa_parts, [&] {
                return npf_dense_load(api, chip, worker, TT_EP32_KIND_NPF_OA, stage_stores(TT_NPF_STAGE_OA),
                                      unit * unit_rows, unit_rows, banks_from, dense_lay.stream(wl, npf_dense_oa, part),
                                      from, to, 0u, 0u, 0u, 0u, 1u, part * npf_oa_part_sections, npf_oa_part_sections);
            });
            entry_if(dense && part < ob_parts, [&] {
                return npf_dense_load(api, chip, worker, TT_EP32_KIND_NPF_OB, stage_stores(TT_NPF_STAGE_OB),
                                      unit * unit_rows, unit_rows, banks_from, dense_lay.stream(wl, npf_dense_ob, part),
                                      from, to, 0u, 0u, 0u, 0u, 1u, part * npf_ob_part_jobs, npf_ob_part_jobs);
            });
            entry(sites, [&] {
                const auto [first_row, row_count] = share(t, sites, TT_NPF_SITE_GRAIN);
                return npf_site_load(api, chip, worker, lw.norm[0], stage_stores(TT_NPF_STAGE_SITE_IN), first_row,
                                     row_count);
            });
            // Route whole batches. The short merge partitions each
            // batch into disjoint row ranges, one route line per row.
            entry(groups * router_shares, [&] {
                const auto [first_row, row_count] = share(t / groups, router_shares, batch);
                return npf_router_load(api, chip, worker, lw.router, t % groups, first_row, row_count);
            });
            entry(merge_shares, [&] {
                const auto [first_row, row_count] = share(t, merge_shares, merge_grain);
                return npf_merge_load(api, chip, worker, row_count, 0u, 0u, 0u, first_row);
            });
            const auto cast_plan = [&](bool combine) {
                const NpfTableSets sets =
                    ends.table_sets ? NpfTableSets{npf_table_set_addr(wl, 0u), planner.coord, wl} : NpfTableSets{};
                return npf_cast_plan_load(api, chip, worker, *cross, lap_stores, layer_places[wl], placement_of(wl),
                                          combine, lap, pass_rows, combine ? 0u : counted_at(lap), sets);
            };
            const uint32_t plan_lap = offsetof(TtNpfCastPlanJob, lap) / 4u;
            if (cross) {
                entry(1u, [&] { return cast_plan(false); });
                lapped(t < 1u, plan_lap, 0u);
                entry(cross->casts, [&] {
                    return npf_cast_load(api, chip, worker, *cross, lap_stores, npf_cast_list_addr(false), t);
                });
            }
            const auto units = [&] { return npf_units_entry(api, chip, worker, shared_rows, false); };
            // Under the units, on the tiles after theirs in the units' order: the second mixes, which take the
            // first site's streams, and across chips the combine's plan.
            const uint32_t units_word = offsetof(TtNpfUnitsJob, units) / 4u, after = unit_rank[t] - unit_tiles;
            entry_if(unit_rank[t] < unit_tiles, units, units_word);
            also_if(after < mixers, [&] { return mixes(1u, TT_NPF_STAGE_MIX_OUT, after); });
            if (cross) {
                also_if(after == mixers, [&] { return cast_plan(true); });
                lapped(after == mixers, plan_lap, 0u);
            }
            if (unit_parts) {
                // The down parts' units are the second of a tile's lists.
                entry_if(
                    unit_rank[t] < unit_tiles, [&] { return npf_units_entry(api, chip, worker, shared_rows, true); },
                    units_word);
                // The experts' copies, on the tiles that had the second mixes and the combine's plan under the up
                // parts: copy tile `after`'s list.
                const bool copies = ends.copy_budget && after <= mixers;
                also_if(copies, [&] {
                    const bool later = layers && lap % ends.copy_request_laps >= layers;
                    return npf_cast_load(api, chip, worker, *cross, lap_stores, npf_copy_list_addr(), after,
                                         later ? ends.copy_budget_later : ends.copy_budget);
                });
                lapped(copies, offsetof(TtNpfCastJob, lap) / 4u, 0u);
            }
            if (cross) {
                entry(cross->casts, [&] {
                    return npf_cast_load(api, chip, worker, *cross, lap_stores, npf_cast_list_addr(true), t);
                });
            }
            entry(sites, [&] {
                const auto [first_row, row_count] = share(t, sites, TT_NPF_SITE_GRAIN);
                TtNpfSumsJob sums =
                    npf_sums_load(api, chip, worker, layer_places[wl], first_row, row_count, shared_rows);
                sums.counted_addr = counted_at(lap);
                return sums;
            });
            entry(sites, [&] {
                const auto [first_row, row_count] = share(t, sites, TT_NPF_SITE_GRAIN);
                return npf_site_load(api, chip, worker, lw.norm[1], stage_stores(TT_NPF_STAGE_SITE_OUT), first_row,
                                     row_count);
            });
            if (engram_slots) {
                // Engram's add to the rows that go on: its wkv unit over its chains, its rows' x from their home's
                // blocks of the module, then its site's rows.
                const bool adds = layer_adds(wl);
                entry_if(adds && dense && part < npf_wkv_chains, [&] {
                    const uint32_t first_job = npf_wkv_chain_job(part);
                    return npf_dense_load(api, chip, worker, TT_EP32_KIND_NPF_WKV, stage_stores(TT_NPF_STAGE_WKV),
                                          unit * unit_rows, unit_rows, banks_from,
                                          npf_bench.wkv_weights.of(engram_slot[wl]) + npf_wkv_chain_at(part) -
                                              first_job * npf_wkv_job_bytes,
                                          from, to, 0u, 0u, 0u, 0u, 1u, first_job, npf_wkv_chain_jobs(part),
                                          npf_bench.engram_in.of(engram_slot[wl]));
                });
                entry_if(adds && t < sites, [&] {
                    const auto [first_row, row_count] = share(t, sites, TT_NPF_SITE_GRAIN);
                    return npf_site_load(api, chip, worker, lw.norm[1], stage_stores(TT_NPF_STAGE_ENGRAM), first_row,
                                         row_count, 0u, 0u, 0u, ends.layer_weights(wl).engram.gate);
                });
            }
            if (cached) {
                // The cache layer's entries of the rows a chunk's last layer's last site left: its compressor's
                // batches over the first chains, then its compress tile on the tile after the cast tiles.
                const bool leaves = wl + 1u == encoder;
                const auto cache_stores = [&](uint32_t stage) {
                    auto table = npf_bench_stage_stores(worker, stage, false, selects);
                    table[0].x_addr = site_x(lap);
                    table[0].segments_addr = cache_segments(lap / layers);
                    table[0].rope_addr = npf_bench.rope.of(cache_rope);
                    return table;
                };
                entry_if(leaves && dense && part < npf_q_compress_chains, [&] {
                    return npf_q_load(api, chip, worker, ends.cache->attn.q_norm, ends.cache->attn.kv_norm,
                                      cache_stores(TT_NPF_STAGE_Q), unit * unit_rows, unit_rows, banks_from,
                                      npf_bench.cache_weights.addr - npf_q_compress_chain_lo(part), from, to, true, 0u,
                                      0u, 0u, TT_NPF_Q_STREAM_PARTS + part * TT_NPF_Q_COMPRESS_BATCH,
                                      TT_NPF_Q_COMPRESS_BATCH);
                });
                entry_if(leaves && t == cross->casts, [&] {
                    return npf_compress_load(api, chip, worker, ends.cache->attn.compress, 1u,
                                             cache_stores(TT_NPF_STAGE_COMPRESS), 0u, 0u, 0u, cache_slot);
                });
                // Its rows' new entries to every other home, as a source's.
                entry_if(leaves && t < cross->casts, [&] {
                    return npf_cast_load(api, chip, worker, *cross, lap_stores, npf_entries_list_addr(cache_cast(lap)),
                                         t);
                });
                lapped(leaves && t < cross->casts, 0u, offsetof(TtNpfCastJob, mark_base) / 4u);
            }
            if (!busy) {
                programs.idle(t, turn);
            }
            if (turn != inplace_turns) {
                throw std::runtime_error("npf layer: in place a lap's turns are not the pacer's");
            }
            // After a chunk's last layer's lap, the idle laps of the table's chunk: a turn's entry with no job.
            const bool chunk_ends = idle_laps != 0u && lap % layers + 1u == layers;
            if (chunk_ends && programs.tables.at(t).size() != size_t(table_lap(lap) + 1u) * inplace_turns) {
                throw std::runtime_error("npf layer: in place a tile's entries of a lap are not one a turn, as a "
                                         "table's idle laps are laid");
            }
            for (uint32_t idle = 0; chunk_ends && idle < idle_laps * inplace_turns; ++idle) {
                programs.idle(t, idle % inplace_turns + 1u);
            }
        }
        npf_stores_first = 0u;
        host_stage("its programs built");
        programs_most = programs.write(api, chip);
        host_stage("and written");
        for (uint32_t t = 0; t < tiles; ++t) {
            coords.push_back(workers[t].coord);
            if (ends.load_wide) {
                cross->lap->alternate.push_back(programs.job(t, table_laps, inplace_turns, planner.coord,
                    npf_pacer_place().done + t * uint32_t(sizeof(TtNpfGo)),
                    TT_NPF_PROGRAM_GO_ADDR + 2u * uint32_t(sizeof(TtNpfGo)), rounds_over));
            } else {
                nonces.push_back(npf_program_load(api, chip, workers[t], programs, t, table_laps, inplace_turns,
                    planner, rounds_over, ends.dual ? &cross->lap->alternate.at(t) : nullptr));
            }
        }
        std::vector<TtNpfExpert> every_layer;
        for (const std::vector<TtNpfExpert> &of_layer : layer_places) {
            every_layer.insert(every_layer.end(), of_layer.begin(), of_layer.end());
        }
        NpfPacerExperts experts{inplace_experts,
                                pass_rows,
                                npf_bench_store_table(workers[tiles], shared_rows),
                                every_layer,
                                layout,
                                0u,
                                0u,
                                0u,
                                {},
                                unit_parts};
        experts.layers = expert_layers;
        experts.ring_laps = weight_layers - expert_layers;
        if (cross) {
            // The units' plan waits for every home's pairs and their turn for every home's x, the sums for every
            // chip's combine; the first turn waits for the host's start.
            experts.started = true;
            experts.posted = ends.table_sets || chunk_laps != 0u;
            experts.chunk_laps = chunk_laps;
            experts.chip = cross->chip;
            experts.chips = cross->chips;
            experts.homes = cross->homes;
            experts.gates[npf_gate_dispatch] = {inplace_experts, cross->homes, true};
            experts.gates[npf_gate_combine] = {inplace_turns - 1u - engram_turns - cache_turns,
                                               uint32_t((uint64_t(1) << cross->chips) - 1u)};
            experts.gates[npf_gate_pairs] = {inplace_experts, cross->homes};
            // A request's first home has no home before it in the first lap, or in its first chunk's: the host's
            // mark.
            if (request) {
                uint32_t needed = 1u << cross->before;
                if ((pass_rows == 128u || ends.dual) && cross->place != 1u) {
                    needed |= 1u << cross->order.at((cross->place + cross->request - 2u) % cross->request);
                }
                experts.gates[npf_gate_window] = {inplace_core, needed, false,
                                                  cross->place ? 0u : npf_cast_mark(std::max(layers, 1u) - 1u)};
            }
            // A scan waits for every home's entries of its lap; the laps before the first source's wait for none.
            if (source_slots) {
                experts.gates[npf_gate_entries] = {inplace_scan, cross->homes, false, npf_cast_mark(first_source) - 1u};
            }
            // Engram's wkv unit waits for every other chip's blocks of its lap; the laps before the first module's
            // wait for none.
            if (lookups) {
                experts.gates[npf_gate_blocks] = {inplace_turns - 1u - cache_turns,
                                                  uint32_t((uint64_t(1) << cross->chips) - 1u), false,
                                                  npf_cast_mark(first_add) - 1u};
            }
            if (cross->casts > tiles || cross->casts > TT_BH_DRAM_CHANNELS) {
                throw std::runtime_error("npf layer: across chips a cast tile a DRAM channel at most");
            }
        }
        // The pacer takes the tiles in the units' order.
        std::vector<uint32_t> paced;
        for (uint32_t t : unit_order.order) {
            paced.push_back(workers[t].coord);
        }
        if (ends.load_wide) {
            cross->lap->paced = paced;
            cross->lap->short_layout = layout;
            cross->lap->short_bytes = programs_most;
            cross->lap->experts_turn = inplace_experts;
        } else {
            if (ends.dual) {
                auto &held = *cross->lap;
                // In-place stages execute from the program table. The pacer
                // shares only the unit layout, including its chain mapping.
                auto check = held.short_layout;
                std::memcpy(check.stage, layout.stage, sizeof(layout.stage));
                if (held.paced != paced || held.alternate.size() != tiles ||
                    held.experts_turn != inplace_experts || std::memcmp(&check, &layout, sizeof(layout)))
                    throw std::runtime_error("npf dual: incompatible pacer layout on chip " + std::to_string(chip));
                std::printf("npf dual checked chip %zu wide %zu narrow %zu tiles %u turns %u\n",
                            chip, programs_most, held.short_bytes, tiles, inplace_turns);
            }
            auto job = npf_pacer_load(api, chip, planner, paced, inplace_turns, table_laps * rounds_over, &experts);
            job.dual = ends.dual;
            loaded(planner, job);
        }
        if (cross && !ends.load_wide) {
            cross->hubs(planner.coord);
            cross->lap->coords = coords;
            cross->lap->turns = inplace_turns;
            cross->lap->experts_turn = inplace_experts;
            cross->lap->first_source = first_source;
            cross->lap->programs = programs_most;
        }
    }
    if (ends.load_wide) {
        // Keep the narrow post writer alive beside the wide one. Only
        // the wide call starts the common pacer and installs worker jobs.
        cross->lap->short_chunk = chunk_writes;
        return ends.load_wide();
    }
    const double idle_mhz = tile_clock_mhz(api, chip, coords.front());
    double mhz = 0;
    for (size_t i = 0; i < links.size(); ++i) {
        npf_link_release(api, *links[i].link, pumps.at(i));
    }
    host_stage("its tiles' and pacer's loads");
    if (ends.chunks_posted) {
        cross->lap->chunk = chunk_writes;
    }
    // The layer's start: its landers' links, both ends from this one, then its tiles.
    std::chrono::steady_clock::time_point began;
    npf_layer_starts(ends, [&] {
        host_stage("the chips' loads after its own and their starts");
        for (const NpfLayerLink &link : links) {
            if (!link.sends) {
                npf_link_start(api, *link.link, idle_mhz);
            }
        }
        began = npf_start_tiles(api, chip, coords, idle_mhz);
        mhz = tile_clock_mhz(api, chip, coords.front());
        host_stage("its tiles' start");
    });
    // A run in place has 20 s past its laps' own time at 10 ms a lap; a run of posted chunks is waited for behind
    // its stop, no lap left to run.
    const std::chrono::seconds limit(20u + (ends.chunks_posted ? 0u : passes * rounds_over / 100u));
    const double seconds = inplace ? npf_wait_programs(api, chip, coords, nonces, began, limit)
                                   : npf_wait_layer(api, chip, coords, nonces, began, planner.coord, plan_at.done,
                                                    tiles, summers, stage_tiles);
    const auto ended = std::chrono::steady_clock::now();
    // A run's pieces over a link the layer sends by. One that carries entries: a pass's rows', then its prompts'
    // new entries'.
    const auto sent_pieces = [&](const NpfLinkEnd &link) {
        if (link.scan == TT_NPF_LINK_SCAN_OPERANDS) {
            return npf_scan_operand_pieces(ends.schedule ? npf_schedule_parts(*ends.schedule) : parts, pass_rows,
                                           passes);
        }
        return passes * (pass_rows * npf_link_row_pieces(link.record) +
                         (link.entries ? npf_link_entry_pieces(npf_parts_pass_entries(parts, 2u)) : 0u) +
                         (link.header ? 1u : 0u));
    };
    for (const NpfLayerLink &link : links) {
        (void)npf_link_stop(api, *link.link, link.sends ? sent_pieces(*link.link) : 0u);
    }
    if (inplace && cross && cross->chip == 0u) {
        std::string host_text;
        for (size_t at = 1; at < host_stages.size(); ++at) {
            char host_part[96];
            std::snprintf(host_part, sizeof(host_part), "%s %s %.2f", at > 1u ? "," : "", host_stages[at].first,
                          std::chrono::duration<double>(host_stages[at].second - host_stages[at - 1u].second).count());
            host_text += host_part;
        }
        std::printf("npf in place, chip 0's host seconds by stage, each from the one before:%s\n", host_text.c_str());
    }
    if (!ends.checked) {
        cross->lap->ended = ended;
        return 0.0;
    }
    if (ends.chunks_posted &&
        (last_post.place + 1u != passes / layers || last_post.position != last_position ||
         last_post.end_rows != end_rows || last_post.upper != ends.upper_run)) {
        throw std::runtime_error("npf layer: a checked run of posted chunks ends with its request's last chunk, " +
                                 std::to_string(request_chunks - 1u) + ", posted to the table's last with " +
                                 std::to_string(end_rows) + " rows before the request's end and " +
                                 std::to_string(ends.upper_run) + " upper laps; the chunk from position " +
                                 std::to_string(last_post.position) + " was posted last, to the table's chunk " +
                                 std::to_string(last_post.place) + " with " + std::to_string(last_post.end_rows) +
                                 " and " + std::to_string(last_post.upper));
    }
    if (ends.streams_out) {
        *ends.streams_out = npf_read_records(api, chip, site_streams(last), pass_rows, TT_NPF_STREAMS_BYTES);
    }
    if (ends.entries_out) {
        *ends.entries_out = npf_read_records(api, chip, npf_bench.entries.of(last), pass_rows, TT_NPF_ENTRY_BYTES);
    }
    if (source) {
        npf_caches_out(api, chip, npf_parts_reach(parts, 0u) / 2u, ends);
    }
    npf_prompt_caches_out(api, chip, parts, attends, source || fed ? 2u : 0u, source, source, ends);
    // The probed rows' records, stage by stage in the order the layer makes them.
    struct NpfProbeStage {
        const char *name;
        bool made;
        const NpfBenchStore &store;
        size_t stride, bytes;
    };
    const bool adds = ends.wkv != 0u, carried = ends.sender && ends.sender->record != TT_NPF_LINK_RECORD_NONE;
    const NpfProbeStage probe_stages[] = {
        {"streams in", device_in, npf_bench.streams_in, TT_NPF_STREAMS_BYTES, TT_NPF_STREAMS_BYTES},
        {"x in", device_in, npf_bench.x_in, TT_NPF_ROW_BYTES, TT_NPF_ROW_X_BYTES + 4u},
        {"q", attends, npf_bench.q, TT_NPF_Q_BYTES, TT_DSV41_ATTN_Q_BYTES + 4u},
        {"window entry", attends, npf_bench.entries, TT_NPF_ENTRY_BYTES, TT_DSV41_WINDOW_ENTRY_BYTES},
        {"selection", selects, npf_bench.selections_in, TT_NPF_SELECTION_BYTES, TT_NPF_SELECTION_BYTES},
        {"o", attends, npf_bench.o, TT_NPF_O_BYTES, TT_NPF_O_BYTES},
        {"y", true, npf_bench.y_in, TT_NPF_ROW_OUT_BYTES, dim * 2u},
        {"streams between", true, npf_bench.streams_out, TT_NPF_STREAMS_BYTES, TT_NPF_STREAMS_BYTES},
        {"x and scale", true, npf_bench.x, TT_NPF_ROW_BYTES, TT_NPF_ROW_X_BYTES + 4u},
        {"sum", true, npf_bench.sums, TT_NPF_ROW_OUT_BYTES, TT_NPF_ROW_OUT_BYTES},
        {"streams out", true, npf_bench.streams_next, TT_NPF_STREAMS_BYTES, TT_NPF_STREAMS_BYTES},
        {"next x and scale", true, npf_bench.x_next, TT_NPF_ROW_BYTES, TT_NPF_ROW_X_BYTES + 4u},
        {"Engram's records", adds, npf_bench.engram_x, TT_NPF_ENGRAM_RECORD_BYTES, TT_NPF_ENGRAM_RECORD_BYTES},
        {"Engram's value and keys", adds, npf_bench.engram_kv, TT_NPF_ENGRAM_KV_BYTES, TT_NPF_ENGRAM_KV_BYTES},
        {"added streams", adds, npf_bench.streams_added, TT_NPF_STREAMS_BYTES, TT_NPF_STREAMS_BYTES},
        {"added x and scale", adds, npf_bench.x_added, TT_NPF_ROW_BYTES, TT_NPF_ROW_X_BYTES + 4u},
        {"carried records", carried, npf_bench.engram_carry, TT_NPF_ENGRAM_RECORD_BYTES, TT_NPF_ENGRAM_RECORD_BYTES}};
    std::vector<NpfRowPlace> probed = ends.probed ? *ends.probed : std::vector<NpfRowPlace>();
    for (uint32_t at = 0; !ends.probed && passes == 2u && at < prompts * npf_probe_rows; ++at) {
        probed.push_back({at / npf_probe_rows, at % npf_probe_rows});
    }
    for (const NpfProbeStage &stage : probe_stages) {
        if (!ends.probes_out || probed.empty() || !stage.made) {
            continue;
        }
        NpfProbe &probe = ends.probes_out->emplace_back(NpfProbe{stage.name, {}});
        for (const NpfRowPlace &place : probed) {
            const NpfRowAt row = npf_row_at(parts, place.prompt, place.position);
            const std::vector<uint8_t> record =
                npf_read_one(api, chip, stage.store.of(row.pass), row.row, stage.stride, stage.bytes);
            probe.rows.insert(probe.rows.end(), record.begin(), record.end());
        }
    }
    if (ends.y_out) {
        *ends.y_out = npf_read_records(api, chip, npf_bench.y_in.of(last), pass_rows, TT_NPF_ROW_OUT_BYTES);
    }
    if (ends.x_out) {
        *ends.x_out = npf_read_records(api, chip, npf_bench.x.of(last), pass_rows, TT_NPF_ROW_BYTES);
    }
    const uint32_t routed = ends.routes_out ? npf_parts_segments(parts, last % rounds).at(0).rows : 0u;
    for (uint32_t row = 0; row < routed; ++row) {
        const std::vector<uint8_t> routes =
            npf_read_one(api, chip, npf_bench.routes.of(last), row / TT_NPF_ROUTES_CHUNK, TT_NOC_MAX_BULK_BYTES,
                         sizeof(TtNpfRoutes), row % TT_NPF_ROUTES_CHUNK * sizeof(TtNpfRoutes));
        std::memcpy(&ends.routes_out->emplace_back(), routes.data(), sizeof(TtNpfRoutes));
    }
    if (ends.added_out) {
        *ends.added_out =
            npf_read_records(api, chip, npf_bench.streams_added.of(last), pass_rows, TT_NPF_STREAMS_BYTES);
    }
    // The checked rows of the last pass by the proxies.
    attend_after();
    // A last lap that is a ring lap made its rows' q and window entries and no more.
    const bool rings = ring_lap(last);
    std::vector<NpfFfnRow> want(checked.size());
    host_parallel(rings ? 0u : checked.size(), [&](size_t i) {
        const uint16_t *y = attends
                                ? attended[i].out.y.data()
                                : (const uint16_t *)(ys[last % 2u].data() + size_t(checked[i]) * TT_NPF_ROW_OUT_BYTES);
        const uint8_t *in = landed || layers ? landed_streams[i].data()
                                             : streams[last % 2u].data() + size_t(checked[i]) * TT_NPF_STREAMS_BYTES;
        want[i] = npf_ffn_row_expected(w, in, y, npf_counted_holds(last_counted, checked[i]));
    });
    // Engram's wkv jobs' weights as the proxies take them: the bench's, or in place the last lap's layer's.
    const bool adds_last = ends.wkv != 0u || layer_adds(last_layer);
    if (layer_adds(last_layer)) {
        wkv_w = ends.layer_weights(last_layer).engram.wkv;
        gate_w = ends.layer_weights(last_layer).engram.gate;
    }
    std::vector<Dsv41SrcA> wkv_srca(adds_last ? TT_NPF_WKV_JOBS : 0u);
    host_parallel(wkv_srca.size(), [&](size_t n) {
        wkv_srca[n] =
            dsv41_shared_srca(wkv_w.data() + n * TT_NPF_WKV_JOB_BANKS * TT_NPF_DENSE_BANK_BYTES,
                              TT_DSV41_ENGRAM_K_TILES / TT_DSV41_WO_B_SECTION_CHUNKS, TT_DSV41_WO_B_SECTION_CHUNKS);
    });
    // Engram's lookups of the run's last module's lap against the proxy's: the chip's staged blocks for the other
    // homes, and its own home's blocks of the module as its halves tiles and every other chip's cast left them,
    // each of its rows in one of its lookup's two blocks. Where that lap is the run's last, the rows' x as the
    // blocks hold them are what the add's proxies take, as its wkv unit does.
    uint32_t staged_lap = last, staged_blocks = 0, staged_rows = 0, held_rows = 0;
    while (lookups && !layer_adds(weight_layer(staged_lap))) {
        --staged_lap;
    }
    if (lookups) {
        const uint32_t module = engram_slot[weight_layer(staged_lap)], own = cross->place;
        const uint32_t first_row = staged_lap / layers * cross->request * pass_rows + past;
        const auto ids_of = [&](uint32_t home, uint32_t row) {
            return ends.engram_ids(0u, first_row + home * pass_rows + row);
        };
        const std::vector<NpfEngramBlock> away = npf_engram_staged_blocks(uint32_t(chip), module, cross->request, own);
        staged_blocks = uint32_t(away.size());
        (void)npf_check_engram_blocks(api, chip, *ends.tables, module, pass_rows, away, "staged", ids_of, staged_rows);
        const std::vector<std::vector<uint8_t>> held =
            npf_check_engram_blocks(api, chip, *ends.tables, module, pass_rows, npf_engram_home_blocks(module, own),
                                    "home's", ids_of, held_rows);
        std::vector<uint8_t> blocks_x(size_t(pass_rows) * TT_NPF_ENGRAM_RECORD_BYTES);
        for (uint32_t n = 0; n < TT_DSV41_ENGRAM_LOOKUPS * pass_rows; ++n) {
            const uint32_t lookup = n / pass_rows, row = n % pass_rows;
            const uint8_t *const both[2] = {held[2u * lookup].data(), held[2u * lookup + 1u].data()};
            const uint8_t *const taken = npf_engram_block_take(both, row);
            if (taken == nullptr) {
                throw std::runtime_error("npf layer: row " + std::to_string(row) + " of lookup " +
                                         std::to_string(lookup) + " is in neither of its home's two blocks or in both");
            }
            std::memcpy(blocks_x.data() + size_t(row) * TT_NPF_ENGRAM_RECORD_BYTES + lookup * TT_DSV41_ENGRAM_ROW_BYTES,
                        taken, TT_DSV41_ENGRAM_ROW_BYTES);
        }
        if (staged_lap == last) {
            engram_x[last % 2u] = std::move(blocks_x);
        }
    }
    // The checked rows, stage by stage.
    std::string differs;
    for (size_t i = 0; i < checked.size(); ++i) {
        const uint32_t row = checked[i];
        const auto mix_of = [&](uint32_t addr) {
            return npf_read_one(api, chip, addr, row / TT_NPF_MIXES_CHUNK, TT_NOC_MAX_BULK_BYTES, sizeof(TtDsv41MhcMix),
                                row % TT_NPF_MIXES_CHUNK * TT_NPF_MIX_BYTES);
        };
        const auto check = [&](const char *what, const std::vector<uint8_t> &got, const void *expected) {
            if (std::memcmp(got.data(), expected, got.size()) != 0) {
                differs += " row " + std::to_string(row) + "'s " + what + ";";
            }
        };
        if (attends) {
            const NpfAttnRow &a = attended[i];
            check("q", npf_read_one(api, chip, npf_bench.q.of(last), row, TT_NPF_Q_BYTES, TT_DSV41_ATTN_Q_BYTES),
                  a.q.q.data());
            check("score scale",
                  npf_read_one(api, chip, npf_bench.q.of(last), row, TT_NPF_Q_BYTES, 4u, TT_DSV41_ATTN_Q_BYTES),
                  &a.q.scale);
            check("window entry",
                  npf_read_one(api, chip, npf_bench.entries.of(last), row, TT_NPF_ENTRY_BYTES,
                               TT_DSV41_WINDOW_ENTRY_BYTES),
                  a.q.entry.data());
        }
        if (rings) {
            continue;
        }
        if (attends) {
            const NpfAttnRow &a = attended[i];
            check("o", npf_read_one(api, chip, npf_bench.o.of(last), row, TT_NPF_O_BYTES, TT_NPF_O_BYTES), a.o.data());
            check("y", npf_read_one(api, chip, npf_bench.y_in.of(last), row, TT_NPF_ROW_OUT_BYTES, dim * 2u),
                  a.out.y.data());
        }
        check("first mix", mix_of(npf_bench.mixes.of(last)), &want[i].in.mix);
        check("streams between",
              npf_read_one(api, chip, npf_bench.streams_out.of(last), row, TT_NPF_STREAMS_BYTES, TT_NPF_STREAMS_BYTES),
              want[i].in.streams.data());
        check("x and scale",
              npf_read_one(api, chip, npf_bench.x.of(last), row, TT_NPF_ROW_BYTES, TT_NPF_ROW_X_BYTES + 4u),
              want[i].in.x.data());
        check("routes",
              npf_read_one(api, chip, npf_bench.routes.of(last), row / TT_NPF_ROUTES_CHUNK, TT_NOC_MAX_BULK_BYTES,
                           sizeof(TtNpfRoutes), row % TT_NPF_ROUTES_CHUNK * sizeof(TtNpfRoutes)),
              &want[i].routes);
        check("sum", npf_read_one(api, chip, npf_bench.sums.of(last), row, TT_NPF_ROW_OUT_BYTES, TT_NPF_ROW_OUT_BYTES),
              want[i].sum.data());
        check("second mix", mix_of(npf_bench.mixes_out.of(last)), &want[i].out.mix);
        check("streams out",
              npf_read_one(api, chip, site_streams(last), row, TT_NPF_STREAMS_BYTES, TT_NPF_STREAMS_BYTES),
              want[i].out.streams.data());
        check("next x and scale", npf_read_one(api, chip, site_x(last), row, TT_NPF_ROW_BYTES, TT_NPF_ROW_X_BYTES + 4u),
              want[i].out.x.data());
        if (!adds_last) {
            continue;
        }
        // Engram's add: the row's x record as its wkv tile reads it (in place its home's blocks' rows, checked
        // above), the value and keys of it, then its site's streams and x.
        const uint8_t *record = engram_x[last % 2u].data() + size_t(row) * TT_NPF_ENGRAM_RECORD_BYTES;
        if (!lookups) {
            check("Engram record",
                  npf_read_one(api, chip, npf_bench.engram_x.of(last), row, TT_NPF_ENGRAM_RECORD_BYTES,
                               TT_NPF_ENGRAM_X_BYTES),
                  record);
        }
        const std::vector<uint8_t> kv = npf_wkv_row_expected(wkv_srca, record);
        const NpfSiteRow added = npf_engram_row_expected(w.norm[1], gate_w, want[i].out, kv.data());
        check(
            "Engram value and keys",
            npf_read_one(api, chip, npf_bench.engram_kv.of(last), row, TT_NPF_ENGRAM_KV_BYTES, TT_NPF_ENGRAM_KV_BYTES),
            kv.data());
        check(
            "streams after Engram",
            npf_read_one(api, chip, npf_bench.streams_added.of(last), row, TT_NPF_STREAMS_BYTES, TT_NPF_STREAMS_BYTES),
            added.streams.data());
        check("x after Engram",
              npf_read_one(api, chip, npf_bench.x_added.of(last), row, TT_NPF_ROW_BYTES, TT_NPF_ROW_X_BYTES + 4u),
              added.x.data());
    }
    // Each wkv tile's units' first and last rows' value and keys: a tile's rows and its chain's banks are its own.
    const uint32_t wkv_units = ends.wkv ? pass_rows / TT_NPF_UNIT_ROWS : 0u;
    const auto wkv_row = [](size_t i) {
        return uint32_t(i / 2u) * TT_NPF_UNIT_ROWS + (i % 2u ? TT_NPF_UNIT_ROWS - 1u : 0u);
    };
    std::vector<std::vector<uint8_t>> wkv_got(2u * wkv_units);
    for (size_t i = 0; i < wkv_got.size(); ++i) {
        wkv_got[i] = npf_read_one(api, chip, npf_bench.engram_kv.of(last), wkv_row(i), TT_NPF_ENGRAM_KV_BYTES,
                                  TT_NPF_ENGRAM_KV_BYTES);
    }
    std::vector<uint32_t> wkv_bad(wkv_got.size());
    host_parallel(wkv_bad.size(), [&](size_t i) {
        wkv_bad[i] = wkv_got[i] != npf_wkv_row_expected(wkv_srca, engram_x[last % 2u].data() +
                                                                      size_t(wkv_row(i)) * TT_NPF_ENGRAM_RECORD_BYTES);
    });
    for (size_t i = 0; i < wkv_bad.size(); ++i) {
        if (!wkv_bad[i]) {
            continue;
        }
        // Whether the row holds what the pass before left in the other place.
        const bool before =
            last != 0u && wkv_got[i] == npf_read_one(api, chip, npf_bench.engram_kv.of(last - 1u), wkv_row(i),
                                                     TT_NPF_ENGRAM_KV_BYTES, TT_NPF_ENGRAM_KV_BYTES);
        // Whether the row's record in the chip is the one the proxy took, and if not where it first differs and
        // the tokens the two name.
        const uint8_t *record = engram_x[last % 2u].data() + size_t(wkv_row(i)) * TT_NPF_ENGRAM_RECORD_BYTES;
        const std::vector<uint8_t> held = npf_read_one(api, chip, npf_bench.engram_x.of(last), wkv_row(i),
                                                       TT_NPF_ENGRAM_RECORD_BYTES, TT_NPF_ENGRAM_RECORD_BYTES);
        const size_t at = size_t(std::mismatch(held.begin(), held.end(), record).first - held.begin());
        uint32_t named[2];
        std::memcpy(&named[0], held.data() + TT_NPF_ENGRAM_X_BYTES + TT_NPF_LINE_TOKEN * 4u, 4u);
        std::memcpy(&named[1], record + TT_NPF_ENGRAM_X_BYTES + TT_NPF_LINE_TOKEN * 4u, 4u);
        differs += " row " + std::to_string(wkv_row(i)) + "'s Engram value and keys (wkv tile " +
                   std::to_string(wkv_row(i) / (pass_rows / (ends.wkv / ends.wkv_lanes))) +
                   (before ? ", the pass before's" : "") +
                   (at == held.size() ? ", its record the proxy's"
                                      : ", its record differs from byte " + std::to_string(at) + ", token " +
                                            std::to_string(named[0]) + " for " + std::to_string(named[1])) +
                   ");";
    }
    if (!differs.empty()) {
        throw std::runtime_error("npf layer: against the proxies," + differs);
    }
    // The cache layer's entries of a last lap that is a chunk's last layer's: the checked rows' entries and their
    // index chunks' keys in the home's pages against the compressor's proxy of the rows as the chip holds them of
    // that layer. The chunk before's alike, of the rows its kept place still holds of its last layer. A last lap
    // that is an upper layer's leaves both as the encoder's last lap of its chunk did.
    uint32_t cache_rows = 0, kept_rows = 0;
    const bool cache_made = cached && (last_layer + 1u == encoder || upper_lap(last));
    const uint32_t cache_last = cache_made ? last - last_layer + encoder - 1u : 0u;
    // A request of one chunk has no chunk before, whatever a posted run's table's chunk before ran.
    const uint32_t cache_first = cache_last < layers || request_chunks < 2u ? cache_last : cache_last - layers;
    for (uint32_t lap = cache_first; cache_made && lap <= cache_last; lap += layers) {
        const std::vector<uint8_t> left = npf_read_records(api, chip, site_x(lap), pass_rows, TT_NPF_ROW_BYTES);
        const NpfPromptCaches &pages = caches.at(cache_slot);
        const auto x_left = [&](uint32_t row) { return left.data() + size_t(row) * TT_NPF_ROW_BYTES; };
        std::string unlike;
        for (uint32_t row : checked) {
            unlike += npf_cache_row_differs(api, chip, ends.cache->attn, pages, x_left, row,
                                            npf_row_place(parts, lap % rounds, row).position + past);
            ++(lap == cache_last ? cache_rows : kept_rows);
        }
        if (!unlike.empty()) {
            throw std::runtime_error("npf layer: the cache layer's of lap " + std::to_string(lap) +
                                     ", against the proxy," + unlike);
        }
    }
    // What this bench laid once for the laps to read, back against what it laid.
    const NpfLaidVisit laid_check = ends.laid_report ? npf_laid_check(api, chip, *ends.laid_report) : NpfLaidVisit();
    for (uint32_t place = 0; laid_check && attends && place < rope_kinds.size(); ++place) {
        npf_records_laid("RoPE table", place, npf_bench.rope.of(place),
                         npf_rope_table(reach, rope_kinds[place]), TT_NOC_MAX_BULK_BYTES, laid_check);
    }
    for (uint32_t l = 0; laid_check && l < weight_layers; ++l) {
        if (layer_is_source(l)) {
            const auto &wk = ends.layer_weights(l).attn.compress.wk;
            laid_check({"wk's strips", l, 1u, npf_bench.wk.of(layer_slot[l]), wk.data(), wk.size() * 2u});
        }
    }
    if (laid_check && cached) {
        const auto &wk = ends.cache->attn.compress.wk;
        laid_check({"wk's strips", weight_layers, 1u, npf_bench.wk.of(cache_slot), wk.data(), wk.size() * 2u});
    }
    if (inplace) {
        std::vector<const char *> names = {"q's front", "q_b",  "core and first mixes", "wo_a", "wo_b", "first site",
                                           "router",    "merge"};
        if (request) {
            names.insert(names.begin() + 2, "window's cast");
        }
        if (source_slots) {
            names.insert(names.begin() + 3, {"a source's entries' cast", "a source's scan"});
        }
        if (source_turns && !source_slots) {
            names.insert(names.begin() + 3, {"Engram's blocks' cast", "no stage's turn"});
        }
        if (chunk_tokens) {
            names.insert(names.begin(), "rows in by token");
        }
        if (cross) {
            names.insert(names.end(), {"dispatch's plan", "dispatch"});
        }
        names.push_back(unit_parts ? "units' up parts and second mixes" : "units and second mixes");
        if (unit_parts) {
            names.push_back("units' down parts");
        }
        if (cross) {
            names.push_back("combine");
        }
        names.insert(names.end(), {"sums", "last site"});
        if (engram_slots) {
            names.insert(names.end(), {"Engram's wkv", "Engram's site"});
        }
        if (cached) {
            names.insert(names.end(), {"cache layer's q", "cache layer's compress", "cache layer's entries' cast"});
        }
        std::vector<NpfTurnTime> times(inplace_turns);
        std::array<uint32_t, 16> paced;
        read_tile_bytes(api, chip, planner.coord, npf_pacer_place().times, times.data(),
                        times.size() * sizeof(NpfTurnTime));
        read_tile_bytes(api, chip, planner.coord, npf_pacer_place().cycles, paced.data(), sizeof(paced));
        const double lap_us = double(times.back().answered - times[0].given) / mhz;
        if (cross && cross->lap) {
            NpfPlan planned;
            read_tile_bytes(api, chip, planner.coord, npf_pacer_place().work + TT_NPF_PACER_WORK_BYTES, &planned,
                            sizeof(planned));
            // A last lap that is a ring lap had no plan: the pacer holds the lap before's.
            const uint32_t units =
                rings ? 0u : std::accumulate(planned.tile_units, planned.tile_units + layout.tiles, 0u);
            // The pacer's ring of kept laps, the oldest first: of the laps given in every round of the table, the upper
            // ones the run's last chunk's alone.
            const uint32_t run_chunks = layers ? passes / layers * rounds_over : 0u;
            const uint32_t run_laps =
                upper_laps ? npf_run_laps(run_chunks, layers, upper_laps, ends.upper_run) : passes * rounds_over;
            const uint32_t kept_laps = std::min(run_laps, npf_pacer_kept_laps);
            const uint32_t first_kept = run_laps - kept_laps, lap_words = inplace_turns * 4u;
            std::vector<uint32_t> kept(kept_laps * lap_words), census(kept_laps * TT_NPF_CENSUS_WORDS);
            read_tile_bytes(api, chip, planner.coord, npf_pacer_place().laps, kept.data(), kept.size() * 4u);
            read_tile_bytes(api, chip, planner.coord, npf_pacer_place().census, census.data(), census.size() * 4u);
            std::ranges::rotate(kept, kept.begin() + first_kept % kept_laps * lap_words);
            std::ranges::rotate(census, census.begin() + first_kept % kept_laps * TT_NPF_CENSUS_WORDS);
            // A ring lap has no plan and leaves no census: its place holds an earlier lap's.
            for (uint32_t n = 0; n < kept_laps; ++n) {
                const uint32_t given = first_kept + n;
                const uint32_t lap = upper_laps ? npf_run_lap(given, run_chunks, layers, upper_laps) : given;
                if (ring_lap(lap)) {
                    std::fill_n(census.begin() + n * TT_NPF_CENSUS_WORDS, TT_NPF_CENSUS_WORDS, 0u);
                }
            }
            // The last lap's selections by core tile: its rows' picks, their unique entries and chunks.
            uint32_t picks = 0, unique = 0, chunks = 0;
            const uint32_t picked_layer = weight_layer(last);
            if (layer_slot[picked_layer] != no_slot) {
                const std::vector<uint8_t> records = npf_read_records(
                    api, chip, npf_bench.selections_in.of(last - (picked_layer - layer_source[picked_layer])),
                    pass_rows, TT_NPF_SELECTION_BYTES);
                for (uint32_t t = 0; t < attention[1]; ++t) {
                    std::set<uint32_t> entries, touched;
                    for (uint32_t r = pass_rows * t / attention[1]; r < pass_rows * (t + 1u) / attention[1]; ++r) {
                        const uint32_t *record =
                            (const uint32_t *)(records.data() + size_t(r) * TT_NPF_SELECTION_BYTES);
                        for (uint32_t k = 0; k < std::min(record[0], uint32_t(TT_DSV41_SELECT_TOP)); ++k) {
                            entries.insert(record[16u + k]);
                            touched.insert(record[16u + k] / TT_DSV41_KV_CHUNK_ENTRIES);
                        }
                        picks += std::min(record[0], uint32_t(TT_DSV41_SELECT_TOP));
                    }
                    unique += uint32_t(entries.size());
                    chunks += uint32_t(touched.size());
                }
            }
            *cross->lap = {mhz,
                           names,
                           times,
                           coords,
                           double(paced[0]) / mhz,
                           seconds,
                           units,
                           rings ? 0u : planned.chains,
                           paced[TT_NPF_PLAN_PACKED_WORD],
                           paced[TT_NPF_PLAN_PACKED_WORD + 1u],
                           paced[TT_NPF_PLAN_PACKED_WORD + 2u],
                           kept,
                           census,
                           programs_most,
                           first_kept,
                           picks,
                           unique,
                           chunks,
                           inplace_turns,
                           inplace_experts,
                           first_source,
                           staged_lap,
                           staged_blocks,
                           staged_rows,
                           held_rows,
                           cache_rows,
                           kept_rows,
                           end_ring_rows,
                           carry_rows,
                           ended,
                           chunk_counted};
            return lap_us;
        }
        // The units tiles no later stage took keep their last units jobs' cycles, those the last lap's plan gave
        // units: each turn's longest job and the longest of each of its parts on any tile.
        std::string turns, slowest;
        std::array<uint16_t, TT_NPF_PLAN_TILES> tile_units;
        read_tile_bytes(api, chip, planner.coord,
                        npf_pacer_place().work + TT_NPF_PACER_WORK_BYTES + offsetof(NpfPlan, tile_units),
                        tile_units.data(), sizeof(tile_units));
        for (uint32_t turn = 0; turn < (unit_parts ? 2u : 1u); ++turn) {
            NpfCycles most{};
            for (uint32_t i = 0; i < layout.tiles * unit_span; ++i) {
                NpfCycles cycles{};
                if (unit_order.order[i] >= sites && tile_units[i / unit_span]) {
                    read_tile_bytes(api, chip, workers[unit_order.order[i]].coord, npf_place().cycles + turn * 64u,
                                    cycles.data(), sizeof(cycles));
                }
                std::ranges::transform(cycles, most, most.begin(),
                                       [](uint32_t a, uint32_t b) { return std::max(a, b); });
            }
            char text[256];
            std::snprintf(text, sizeof(text),
                          "; of the units' %s no later stage took the longest job %.0f us, and the longest on a tile: "
                          "its gathers %.0f, waiting for DRAM %.0f, a feeder %.0f and a follower %.0f, its matmuls "
                          "%.0f, its records %.0f",
                          unit_parts == 0u ? "tiles"
                          : turn           ? "down parts"
                                           : "up parts",
                          most[0] / mhz, most[6] / mhz, most[3] / mhz, most[4] / mhz, most[5] / mhz, most[2] / mhz,
                          most[8] / mhz);
            slowest += text;
        }
        for (uint32_t i = 0; i < inplace_turns; ++i) {
            char text[320];
            const auto part = [&](uint32_t word) { return double(times[i].parts[word]) / mhz; };
            std::snprintf(text, sizeof(text),
                          "%s %s %.0f us (longest job %.0f, its kernel's parts %.0f %.0f %.0f %.0f %.0f %.0f %.0f "
                          "%.0f, all %.0f, loads %.0f, plan %.0f, gate %.0f)",
                          i ? "," : "", names[i], double(times[i].answered - times[i].given) / mhz,
                          double(times[i].longest) / mhz, part(0u), part(1u), part(2u), part(3u), part(4u), part(5u),
                          part(6u), part(7u), double(times[i].sum) / mhz, double(times[i].loaded) / mhz,
                          double(times[i].planned) / mhz, double(times[i].gated) / mhz);
            turns += text;
        }
        std::printf(
            "npf reuse layer in place, %u rows a lap, %u laps on chip %zu of %u, %u program tiles under a pacer "
            "tile (%u q tiles a unit, %u core, %u site and %u mix tiles): the run %.0f us a lap, the last lap %.0f us "
            "(%.0f MHz under load; the host saw %.0f us a lap), %.0f rows/s; its turns:%s%s; the pacer's plan a lap: "
            "its routes counted %.0f us, the chains and rounds %.0f, the units to their tiles %.0f, the lists %.0f; "
            "two rows' mixes, streams, x, routes, sums, q, scales, window entries, o and y bit-exact\n",
            pass_rows, passes, chip, cross ? cross->chips : 1u, tiles, attention[0], attention[1], sites, mixers,
            double(paced[0]) / mhz / passes, lap_us, mhz, seconds * 1e6 / passes, pass_rows / lap_us * 1e6,
            turns.c_str(), slowest.c_str(), double(paced[1]) / mhz / passes, double(paced[2]) / mhz / passes,
            double(paced[3]) / mhz / passes, double(paced[4]) / mhz / passes);
        return lap_us;
    }
    NpfPlanCycles plan_cycles;
    read_tile_bytes(api, chip, planner.coord, plan_at.cycles, plan_cycles.data(), sizeof(plan_cycles));
    const auto us = [&](double cycles) { return cycles / mhz / passes; };
    // A stage's slowest tile's time a pass but its waits for a go, the longest a tile of it waited in that for
    // what it reads (its cycles' second word), and the site tiles' cycles a row by part.
    double stage_us[TT_NPF_PLAN_STAGES] = {}, stage_waited[TT_NPF_PLAN_STAGES] = {};
    // Of the tiles that read a chain's banks from DRAM, the longest wait for them and for the tile after.
    double reader_waited[TT_NPF_PLAN_STAGES] = {}, reader_follower[TT_NPF_PLAN_STAGES] = {};
    uint64_t site_parts[4] = {};
    for (uint32_t stage = 0; stage < TT_NPF_PLAN_STAGES; ++stage) {
        const NpfStagePlace place = npf_stage_place(stage);
        const bool site = stage == TT_NPF_STAGE_SITE_IN || stage == TT_NPF_STAGE_SITE_OUT;
        for (uint32_t i = 0; i < stage_tiles[stage]; ++i) {
            uint32_t cycles[10];
            read_tile_bytes(api, chip, stage_workers[stage][i].coord, place.cycles, cycles, sizeof(cycles));
            // A lane's tile ran its lane's passes.
            stage_us[stage] =
                std::max(stage_us[stage], us(uint32_t(cycles[0] - cycles[place.waits])) * layout.stage[stage].lanes);
            stage_waited[stage] = std::max(stage_waited[stage], us(cycles[1]));
            if (place.follower && i % chain_tiles == chain_tiles - 1u) {
                const double follower = us(cycles[place.follower]);
                reader_waited[stage] = std::max(reader_waited[stage], us(cycles[1]) - follower);
                reader_follower[stage] = std::max(reader_follower[stage], follower);
            }
            for (uint32_t part = 0; site && part < 4u; ++part) {
                site_parts[part] += cycles[1u + part];
            }
        }
    }
    uint64_t units_busy = 0;
    for (uint32_t t = 0; t < tiles; ++t) {
        const NpfCycles cycles = npf_tile_cycles(api, chip, workers[t].coord);
        units_busy = std::max(units_busy, uint64_t(uint32_t(cycles[0] - cycles[9])));
    }
    // A pass of the run, and a pass after the first to leave, which in a pipeline waits for the layers before.
    const double pass_us = us(plan_cycles[0]);
    const double steady_us =
        passes < 2u ? pass_us : double(uint32_t(plan_cycles[0] - plan_cycles[9])) / mhz / (passes - 1u);
    // The sums tiles take a stream's passes one after another: the slowest's parts of a pass.
    uint32_t sums_parts[3] = {};
    for (uint32_t i = 0; i < summers; ++i) {
        uint32_t cycles[4];
        read_tile_bytes(api, chip, workers[tiles + i].coord, npf_sum_place().cycles, cycles, sizeof(cycles));
        for (uint32_t part = 0; part < 3u; ++part) {
            sums_parts[part] = std::max(sums_parts[part], cycles[1u + part]);
        }
    }
    std::printf("npf layer's sums, %u tiles: a pass's rows waiting for reads %.0f us, in sums %.0f us and waiting "
                "for writes %.0f us\n",
                summers, us(sums_parts[0]), us(sums_parts[1]), us(sums_parts[2]));
    std::printf("npf %s, %u rows a pass, %u passes on one chip: %u units tiles, %u router, 1 merge, 1 plan, %u "
                "sums, and %u mix and %u site tiles a site; a pass %.0f us, after the first %.0f us (%.0f MHz under "
                "load, %.0f idle; the host saw %.0f us), %.0f rows/s from the streams in to the streams out; a pass's "
                "stages, their slowest "
                "tile: first mixes %.0f us, first site %.0f us, units %.0f us, second mixes %.0f us, second site "
                "%.0f us; a site tile's row: %.0f cycles waiting for rows, %.0f in site passes, %.0f in packs and "
                "scales, %.0f waiting for writes; the plan tile waited for routes %.0f us and for the last site %.0f "
                "us, its plan's counts %.0f us, chains %.0f, units %.0f and lists %.0f; two rows' mixes, streams, x, "
                "routes and sums bit-exact\n",
                source     ? "source layer"
                : selected ? "reuse layer"
                : attends  ? "window layer"
                           : "ffn half",
                pass_rows, passes, tiles, groups, summers, mixers, sites, pass_us, steady_us, mhz, idle_mhz,
                seconds * 1e6 / passes, pass_rows / pass_us * 1e6, stage_us[0], stage_us[1], us(double(units_busy)),
                stage_us[2], stage_us[3], double(site_parts[0]) / 2.0 / passes / pass_rows,
                double(site_parts[1]) / 2.0 / passes / pass_rows, double(site_parts[2]) / 2.0 / passes / pass_rows,
                double(site_parts[3]) / 2.0 / passes / pass_rows, us(plan_cycles[7]), us(plan_cycles[8]),
                us(plan_cycles[1]), us(plan_cycles[2]), us(plan_cycles[3]), us(plan_cycles[4]));
    if (!attends) {
        return steady_us;
    }
    std::printf(
        "npf layer's attention, %u q, %u core, %u wo_a and %u wo_b tiles, in chains of %u a stream "
        "of the banks: a pass's stages, their slowest tile: q %.0f us (waiting for banks %.0f), core %.0f us (for "
        "its q %.0f), wo_a %.0f us (for banks %.0f), wo_b %.0f us (for banks %.0f); the tiles that read "
        "the banks waited for DRAM and for the tile after them: q's %.0f and %.0f us, wo_a's %.0f and %.0f, "
        "wo_b's %.0f and %.0f; its compress tile %.0f us, its scan tiles %.0f us, its rows in %.0f us and its rows "
        "out %.0f us; two rows' q, scales, window entries, o and y bit-exact\n",
        attention[0], attention[1], attention[2], attention[3], chain_tiles, stage_us[TT_NPF_STAGE_Q],
        stage_waited[TT_NPF_STAGE_Q], stage_us[TT_NPF_STAGE_CORE], stage_waited[TT_NPF_STAGE_CORE],
        stage_us[TT_NPF_STAGE_OA], stage_waited[TT_NPF_STAGE_OA], stage_us[TT_NPF_STAGE_OB],
        stage_waited[TT_NPF_STAGE_OB], reader_waited[TT_NPF_STAGE_Q], reader_follower[TT_NPF_STAGE_Q],
        reader_waited[TT_NPF_STAGE_OA], reader_follower[TT_NPF_STAGE_OA], reader_waited[TT_NPF_STAGE_OB],
        reader_follower[TT_NPF_STAGE_OB], stage_us[TT_NPF_STAGE_COMPRESS], stage_us[TT_NPF_STAGE_SCAN],
        stage_us[TT_NPF_STAGE_IN], stage_us[TT_NPF_STAGE_OUT]);
    if (ends.wkv) {
        std::printf("npf layer's Engram add for the layer after it, %u wkv tiles and %u site tiles: a pass's stages, "
                    "their slowest tile: wkv %.0f us (waiting for banks %.0f), its site %.0f us; two rows' value, "
                    "keys, streams and x bit-exact\n",
                    ends.wkv, sites, stage_us[TT_NPF_STAGE_WKV], stage_waited[TT_NPF_STAGE_WKV],
                    stage_us[TT_NPF_STAGE_ENGRAM]);
    }
    // A link tile's time a pass by part: its waits for the rows' reads, their writes, and the pump (a sender's for
    // credit, a lander's for pieces).
    const uint32_t link_stage[2] = {TT_NPF_STAGE_IN, TT_NPF_STAGE_OUT};
    const NpfLinkEnd *row_links[2] = {ends.lander, ends.sender};
    for (size_t i = 0; i < 2u; ++i) {
        if (!row_links[i]) {
            continue;
        }
        uint32_t cycles[5];
        read_tile_bytes(api, chip, stage_workers[link_stage[i]][0].coord, npf_link_place().cycles, cycles,
                        sizeof(cycles));
        std::printf("npf layer's link, rows %s: a pass %.0f us but its waits for a go, of it waiting for reads %.0f "
                    "us, for writes %.0f us and for the pump %.0f us\n",
                    i ? "out" : "in", us(uint32_t(cycles[0] - cycles[1])), us(cycles[2]), us(cycles[3]), us(cycles[4]));
    }
    return steady_us;
}

// Layer 20 on one chip, the layer whose rows leave only caches: a main KV entry and an index key a row at ratio 1,
// no attention's output and no expert pass. Its rows come over `ends.lander`'s link; `q_tiles` q tiles in chains
// of `chain_tiles` run the compressor's columns of each row's x and a compress tile writes the prompts' pages,
// under a plan tile with no units tiles. A pass's rows are `prompts` prompts' in equal shares as a layer bench's.
// Two rows of the last pass: their entries and their index chunks in the chip's pages against the compressor's
// proxy of the rows that landed, and those against the chip before. Returns the us of a pass after the first.
double npf_cache_layer_bench(TtSimApi &api, size_t chip, uint32_t pass_rows, uint32_t passes, uint32_t q_tiles,
                             uint32_t chain_tiles, uint32_t prompts, const NpfLayerEnds &ends) {
    constexpr uint32_t go_bytes = uint32_t(sizeof(TtNpfGo)), keys = TT_DSV41_INDEX_CHUNK_KEYS;
    constexpr uint32_t stages[3] = {TT_NPF_STAGE_Q, TT_NPF_STAGE_COMPRESS, TT_NPF_STAGE_IN};
    if (!ends.lander || ends.sender || ends.after || passes < 2u || prompts == 0u || prompts > npf_most_prompts(ends)) {
        throw std::runtime_error("npf cache layer: rows in by a link and none on, two passes or more, a pass of " +
                                 std::to_string(npf_most_prompts(ends)) + " prompts or fewer");
    }
    const NpfParts parts = npf_bench_schedule(ends.schedule, pass_rows, passes, prompts);
    const uint32_t rounds = npf_parts_rounds(parts), reach = npf_parts_reach(parts);
    if (q_tiles == 0u || chain_tiles == 0u || q_tiles % chain_tiles || q_tiles > TT_NPF_PLAN_STAGE_TILES ||
        pass_rows == 0u || pass_rows > npf_bench_layer_rows || pass_rows % (q_tiles * TT_NPF_UNIT_ROWS) ||
        !npf_parts_whole(parts, keys) || reach > npf_bench_kv_pages * TT_DSV41_KV_PAGE_ENTRIES ||
        (!ends.lander->header && rounds > TT_NPF_KEPT_PLACES)) {
        throw std::runtime_error("npf cache layer: " + std::to_string(q_tiles) + " q tiles in chains of " +
                                 std::to_string(chain_tiles) + " over a pass of " + std::to_string(pass_rows) +
                                 " rows, whole units a tile and whole index chunks a prompt, within the bench's "
                                 "pages");
    }
    const NpfPlanPlace plan_at = npf_plan_place();
    std::vector<TensixWorker> pool = npf_bench_workers(api, chip), spare, stage_workers[TT_NPF_PLAN_STAGES];
    std::vector<uint32_t> banks_coord;
    for (uint32_t c = 0; c < q_tiles / chain_tiles; ++c) {
        const NpfChainPlace chain = npf_take_chain(pool, spare, c, chain_tiles);
        stage_workers[TT_NPF_STAGE_Q].insert(stage_workers[TT_NPF_STAGE_Q].end(), chain.tiles.begin(),
                                             chain.tiles.end());
        banks_coord.push_back(chain.dram);
    }
    const TensixWorker &planner = pool.at(0);
    stage_workers[TT_NPF_STAGE_COMPRESS] = {pool.at(1)};
    npf_note_planner(ends, chip, planner.coord);
    stage_workers[TT_NPF_STAGE_IN] = {pool.at(2)};
    std::mt19937 random(8282u);
    NpfAttnWeights attn = ends.attention ? *ends.attention : npf_random_attn_weights(random, true);
    for (uint32_t coord : banks_coord) {
        write_tile_bytes(api, chip, coord, npf_bench.q_weights.addr, attn.q.data(), attn.q.size());
    }
    (void)npf_write_rope(api, chip, reach, ends.rope);
    std::vector<NpfPromptCaches> caches;
    for (uint32_t i = 0; i < prompts; ++i) {
        caches.push_back(npf_caches_of(ends, i, 1u));
        npf_write_bench_tables(api, chip, ends, i, caches[i].kv, caches[i].index);
    }
    for (uint32_t pass = 0; !ends.lander->header && pass < rounds; ++pass) {
        npf_write_segments(api, chip, pass, npf_parts_segments(parts, pass));
    }
    TtNpfLayout layout{};
    npf_layout_places(layout);
    std::vector<uint32_t> coords, nonces;
    std::vector<TtPumpConfig> pumps;
    const auto loaded = [&](const TensixWorker &worker, const auto &job) {
        load_ep32_job(api, chip, worker.coord, job);
        coords.push_back(worker.coord);
        nonces.push_back(job.nonce);
    };
    hold_ep32_worker(api, chip, planner.coord);
    for (uint32_t stage : stages) {
        layout.stage[stage].tiles = uint32_t(stage_workers[stage].size());
        layout.stage[stage].go_addr = npf_stage_place(stage).go;
        for (uint32_t i = 0; i < layout.stage[stage].tiles; ++i) {
            layout.stage[stage].coord[i] = stage_workers[stage][i].coord;
            hold_ep32_worker(api, chip, stage_workers[stage][i].coord);
        }
    }
    const auto answer_of = [&](uint32_t stage, uint32_t i) {
        return plan_at.done + npf_plan_stage_answer(stage, i) * go_bytes;
    };
    const auto stores_of = [&](uint32_t stage, uint32_t i) {
        return npf_bench_stage_stores(stage_workers[stage][i], stage, true, false);
    };
    for (uint32_t i = 0; i < q_tiles; ++i) {
        const uint32_t *coord = layout.stage[TT_NPF_STAGE_Q].coord, in_chain = i % chain_tiles;
        const uint32_t from = in_chain + 1u < chain_tiles ? coord[i + 1u] : 0u, to = in_chain ? coord[i - 1u] : 0u;
        loaded(stage_workers[TT_NPF_STAGE_Q][i],
               npf_q_load(api, chip, stage_workers[TT_NPF_STAGE_Q][i], attn.q_norm, attn.kv_norm,
                          stores_of(TT_NPF_STAGE_Q, i), i * (pass_rows / q_tiles), pass_rows / q_tiles,
                          banks_coord[i / chain_tiles], npf_bench.q_weights.addr, from, to, true, passes, planner.coord,
                          answer_of(TT_NPF_STAGE_Q, i)));
    }
    loaded(stage_workers[TT_NPF_STAGE_COMPRESS][0],
           npf_compress_load(api, chip, stage_workers[TT_NPF_STAGE_COMPRESS][0], attn.compress, 1u,
                             stores_of(TT_NPF_STAGE_COMPRESS, 0u), passes, planner.coord,
                             answer_of(TT_NPF_STAGE_COMPRESS, 0u)));
    loaded(stage_workers[TT_NPF_STAGE_IN][0],
           npf_layer_link_load(api, chip, stage_workers[TT_NPF_STAGE_IN][0], *ends.lander, false,
                               stores_of(TT_NPF_STAGE_IN, 0u), pass_rows, passes, planner.coord,
                               answer_of(TT_NPF_STAGE_IN, 0u), pumps));
    const std::vector<TtNpfGo> answers(TT_NPF_PLAN_ANSWERS);
    const std::array<TtNpfStores, TT_NPF_STORE_PLACES> table = npf_bench_store_table(planner, TT_NPF_UNIT_ROWS);
    write_tile_bytes(api, chip, planner.coord, plan_at.stores, table.data(), sizeof(table));
    write_tile_bytes(api, chip, planner.coord, plan_at.layout, &layout, sizeof(layout));
    write_tile_bytes(api, chip, planner.coord, plan_at.done, answers.data(), answers.size() * sizeof(TtNpfGo));
    loaded(planner,
           TtNpfPlanJob{ep32_nonce(), 0, TT_EP32_KIND_NPF_PLAN, pass_rows, passes, plan_at.stores, plan_at.experts,
                        plan_at.layout, plan_at.done, plan_at.work, plan_at.work_bytes, plan_at.cycles, 0u, 0u, 0u});
    const double idle_mhz = tile_clock_mhz(api, chip, coords.front());
    double mhz = 0;
    npf_link_release(api, *ends.lander, pumps.at(0));
    std::chrono::steady_clock::time_point began;
    npf_layer_starts(ends, [&] {
        npf_link_start(api, *ends.lander, idle_mhz);
        began = npf_start_tiles(api, chip, coords, idle_mhz);
        mhz = tile_clock_mhz(api, chip, coords.front());
    });
    (void)npf_wait_tiles(api, chip, coords, nonces, began, std::chrono::seconds(60));
    (void)npf_link_stop(api, *ends.lander, 0u);
    // The checked rows: what landed against the chip before, then each one's entry and its index chunk's keys
    // against the compressor's proxy of the rows that landed.
    const size_t before = ends.lander->ports[chip][ends.lander->end.channel].peer;
    const uint32_t last = passes - 1u, round = last % rounds;
    const std::vector<uint8_t> xs = npf_read_records(api, chip, npf_bench.x_in.of(last), pass_rows, TT_NPF_ROW_BYTES);
    const auto x_of = [&](uint32_t row) { return xs.data() + size_t(row) * TT_NPF_ROW_BYTES; };
    std::string differs;
    for (uint32_t row : {1u, pass_rows - 2u}) {
        const NpfRowPlace at = npf_row_place(parts, round, row);
        if (npf_read_one(api, before, npf_bench.x_next.of(last), row, TT_NPF_ROW_BYTES, TT_NPF_ROW_X_BYTES + 4u) !=
            std::vector<uint8_t>(x_of(row), x_of(row) + TT_NPF_ROW_X_BYTES + 4u)) {
            differs += " row " + std::to_string(row) + "'s x as chip " + std::to_string(before) + " holds it;";
        }
        differs += npf_cache_row_differs(api, chip, attn, caches[at.prompt], x_of, row, at.position);
    }
    if (!differs.empty()) {
        throw std::runtime_error("npf cache layer: against the proxies," + differs);
    }
    npf_caches_out(api, chip, npf_parts_reach(parts, 0u), ends);
    npf_prompt_caches_out(api, chip, parts, false, 1u, true, false, ends);
    NpfPlanCycles plan_cycles;
    read_tile_bytes(api, chip, planner.coord, plan_at.cycles, plan_cycles.data(), sizeof(plan_cycles));
    const auto us = [&](double cycles) { return cycles / mhz / passes; };
    double stage_us[TT_NPF_PLAN_STAGES] = {};
    for (uint32_t stage : stages) {
        const NpfStagePlace place = npf_stage_place(stage);
        for (const TensixWorker &worker : stage_workers[stage]) {
            uint32_t cycles[10];
            read_tile_bytes(api, chip, worker.coord, place.cycles, cycles, sizeof(cycles));
            stage_us[stage] = std::max(stage_us[stage], us(uint32_t(cycles[0] - cycles[place.waits])));
        }
    }
    const double steady_us = double(uint32_t(plan_cycles[0] - plan_cycles[9])) / mhz / (passes - 1u);
    std::printf("npf cache layer, %u rows a pass, %u passes on one chip, a main KV entry and an index key a row at "
                "ratio 1: %u q tiles in chains of %u, 1 compress tile, 1 plan tile and its rows in by a link; a pass "
                "after the first %.0f us (%.0f MHz), %.0f rows/s; a pass's stages, their slowest tile: q %.0f us, "
                "compress %.0f us, rows in %.0f us; two rows' entries and index chunks bit-exact\n",
                pass_rows, passes, q_tiles, chain_tiles, steady_us, mhz, pass_rows / steady_us * 1e6,
                stage_us[TT_NPF_STAGE_Q], stage_us[TT_NPF_STAGE_COMPRESS], stage_us[TT_NPF_STAGE_IN]);
    return steady_us;
}

// A scan chip's places of the second source it serves: what a source's scan takes (a pass's segments, its prompts'
// tables and index pages, its quads' operands, its rows' selections) lies this far past the first's, where a
// layer's chip has its units' records and a scan chip nothing.
constexpr uint32_t npf_scan_set_shift = npf_bench_whole.records.addr - npf_bench_whole.segments.addr;
static_assert(npf_scan_set_shift % 64u == 0u && npf_bench_whole.segments.addr <= npf_bench_whole.tables.addr &&
              npf_bench_whole.tables.addr <= npf_bench_whole.index.addr &&
              npf_bench_whole.index.addr <= npf_bench_whole.scan.addr &&
              npf_bench_whole.scan.addr <= npf_bench_whole.selections_in.addr &&
              uint64_t(npf_bench_whole.records.addr) + npf_bench_whole.selections_in.addr +
                      uint64_t(npf_bench_whole.selections_in.span) * npf_bench_whole.selections_in.places -
                      npf_bench_whole.segments.addr <=
                  npf_bench_whole.records.addr +
                      uint64_t(npf_bench_whole.records.span) * npf_bench_whole.records.places &&
              npf_bench_whole.records.addr + uint64_t(npf_bench_whole.records.span) * npf_bench_whole.records.places <=
                  npf_bench_whole.segments.addr);

// A prompt's table on a scan chip, its index K's pages `index` as a source's chip has them: the set's by `shift`.
static void npf_write_scan_tables(TtSimApi &api, size_t chip, uint32_t prompt, std::vector<uint32_t> index,
                                  uint32_t shift, uint32_t kept_index = 0u) {
    for (uint32_t &page : index) {
        page += shift;
    }
    npf_write_tables(api, chip, prompt, {}, index, shift, 0u, kept_index);
}

// One source's part of a scan chip: the link its operands land by and the link its selections go back by.
struct NpfScanSet {
    const NpfLinkEnd *lander, *sender;
};

// A scan chip: the scan and select of the source layers of `sets` (one or two; npf_layer_bench's scan_out and
// scan_in on their chips), each a plan tile (TT_EP32_KIND_NPF_SCAN_PLAN), the two links' tiles and up to `most` scan
// tiles over whole quads of a pass's `pass_rows` rows. The host's part is each prompt's tables. It checks nothing
// of its own: a source's checked rows' selections are the ones its scan chip made.
static void npf_scan_chip_bench(TtSimApi &api, size_t chip, uint32_t pass_rows, uint32_t passes, uint32_t most,
                                uint32_t prompts, const std::vector<NpfScanSet> &sets, const NpfLayerEnds &ends) {
    constexpr uint32_t go_bytes = uint32_t(sizeof(TtNpfGo)), quad = TT_NPF_SCAN_ROWS, others = 3u;
    const NpfPlanPlace plan_at = npf_plan_place();
    const std::vector<TensixWorker> pool = npf_bench_workers(api, chip);
    const uint32_t quads = pass_rows / quad;
    if (sets.empty() || sets.size() > 2u || most == 0u || quads == 0u || sets.size() * (1u + others) > pool.size() ||
        pass_rows % quad || prompts > npf_most_prompts(ends) || !ends.starts) {
        throw std::runtime_error("npf scan chip: one or two sources, each scan tiles of a pass's quads and three "
                                 "more of the chip's " +
                                 std::to_string(pool.size()) + ", in a pipeline");
    }
    // A source's scan tiles: no more than `most`, than a pass has quads or than the chip has for it.
    const uint32_t tiles =
        std::min({most, quads, uint32_t(pool.size() / sets.size()) - others, uint32_t(TT_NPF_PLAN_TILES)});
    std::vector<uint32_t> coords, nonces;
    std::vector<TtPumpConfig> pumps;
    const auto loaded = [&](const TensixWorker &worker, const auto &job) {
        load_ep32_job(api, chip, worker.coord, job);
        coords.push_back(worker.coord);
        nonces.push_back(job.nonce);
    };
    for (size_t i = 0; i < sets.size() * (tiles + others); ++i) {
        hold_ep32_worker(api, chip, pool[i].coord);
    }
    for (size_t set = 0; set < sets.size(); ++set) {
        const uint32_t shift = set ? npf_scan_set_shift : 0u;
        const TensixWorker *workers = pool.data() + set * (tiles + others);
        const TensixWorker &planner = workers[0], &lander = workers[1], &sender = workers[2];
        npf_note_planner(ends, chip, planner.coord);
        for (uint32_t prompt = 0; !ends.sessions && prompt < prompts; ++prompt) {
            npf_write_scan_tables(api, chip, prompt, npf_bench_prompt_caches(prompt).index, shift);
        }
        const auto stores_of = [&](const TensixWorker &worker) {
            std::array<TtNpfStores, TT_NPF_STORE_PLACES> table =
                npf_bench_stage_stores(worker, TT_NPF_STAGE_SCAN, true, true);
            for (TtNpfStores &stores : table) {
                stores.segments_addr += shift;
                stores.scan_addr += shift;
                stores.selected_addr += shift;
            }
            return table;
        };
        const auto answer_of = [&](uint32_t stage) {
            return plan_at.done + npf_plan_stage_answer(stage, 0u) * go_bytes;
        };
        TtNpfLayout layout{};
        npf_layout_places(layout);
        layout.tiles = tiles;
        layout.go_addr = npf_scan_place().go;
        for (uint32_t t = 0; t < tiles; ++t) {
            const TensixWorker &worker = workers[others + t];
            const uint32_t first = quads * t / tiles * quad, end = quads * (t + 1u) / tiles * quad;
            layout.coord[t] = worker.coord;
            loaded(worker, npf_scan_load(api, chip, worker, stores_of(worker), first, end - first, 2u, passes,
                                         planner.coord, plan_at.done + t * go_bytes));
        }
        layout.stage[TT_NPF_STAGE_IN] = {1u, npf_link_place().go, {lander.coord}, 1u, {}};
        layout.stage[TT_NPF_STAGE_OUT] = {1u, npf_link_place().go, {sender.coord}, 1u, {}};
        NpfLinkEnd operands = *sets[set].lander;
        operands.shift = shift;
        loaded(lander, npf_layer_link_load(api, chip, lander, operands, false, stores_of(lander), pass_rows, passes,
                                           planner.coord, answer_of(TT_NPF_STAGE_IN), pumps));
        loaded(sender, npf_layer_link_load(api, chip, sender, *sets[set].sender, true, stores_of(sender), pass_rows,
                                           passes, planner.coord, answer_of(TT_NPF_STAGE_OUT), pumps));
        const std::vector<TtNpfGo> answers(TT_NPF_PLAN_ANSWERS);
        write_tile_bytes(api, chip, planner.coord, plan_at.layout, &layout, sizeof(layout));
        write_tile_bytes(api, chip, planner.coord, plan_at.done, answers.data(), answers.size() * sizeof(TtNpfGo));
        loaded(planner,
               TtNpfPlanJob{ep32_nonce(), 0, TT_EP32_KIND_NPF_SCAN_PLAN, pass_rows, passes, 0u, 0u, plan_at.layout,
                            plan_at.done, plan_at.work, plan_at.work_bytes, plan_at.cycles, 0u, 0u, 0u});
    }
    const double idle_mhz = tile_clock_mhz(api, chip, coords.front());
    double mhz = 0;
    for (size_t set = 0; set < sets.size(); ++set) {
        npf_link_release(api, *sets[set].lander, pumps.at(2u * set));
        npf_link_release(api, *sets[set].sender, pumps.at(2u * set + 1u));
    }
    std::chrono::steady_clock::time_point began;
    npf_layer_starts(ends, [&] {
        for (const NpfScanSet &set : sets) {
            npf_link_start(api, *set.lander, idle_mhz);
        }
        began = npf_start_tiles(api, chip, coords, idle_mhz);
        mhz = tile_clock_mhz(api, chip, coords.front());
    });
    (void)npf_wait_tiles(api, chip, coords, nonces, began, std::chrono::seconds(60));
    for (size_t set = 0; set < sets.size(); ++set) {
        (void)npf_link_stop(api, *sets[set].lander, 0u);
        (void)npf_link_stop(api, *sets[set].sender, passes * npf_link_record_pieces(pass_rows, TT_NPF_SELECTION_BYTES));
        const TensixWorker *workers = pool.data() + set * (tiles + others);
        const auto cycles_of = [&](const TensixWorker &worker, uint32_t at) {
            std::array<uint32_t, 10> cycles;
            read_tile_bytes(api, chip, worker.coord, at, cycles.data(), sizeof(cycles));
            return cycles;
        };
        const auto us = [&](double cycles) { return cycles / mhz / passes; };
        const NpfPlanCycles plan = cycles_of(workers[0], plan_at.cycles);
        double slowest = 0, busy = 0, row_keys = 0;
        for (uint32_t t = 0; t < tiles; ++t) {
            const std::array<uint32_t, 10> cycles = cycles_of(workers[others + t], npf_scan_place().cycles);
            slowest = std::max(slowest, double(uint32_t(cycles[0] - cycles[1])));
            busy += uint32_t(cycles[0] - cycles[1]);
            row_keys += cycles[8];
        }
        const std::array<uint32_t, 10> in = cycles_of(workers[1], npf_link_place().cycles),
                                       out = cycles_of(workers[2], npf_link_place().cycles);
        std::printf("npf scan chip %zu, source %zu of %zu: %u scan tiles over %u rows a pass, %u passes; a pass after "
                    "the first %.0f us (%.0f MHz); a pass's scan tiles, the slowest %.0f us, %.1f cycles a row-key "
                    "over %.0f row-keys a pass; its operands in %.0f us (%.0f waiting for pieces) and its selections "
                    "out %.0f us (%.0f waiting for credit)\n",
                    chip, set + 1u, sets.size(), tiles, pass_rows, passes,
                    double(uint32_t(plan[0] - plan[9])) / mhz / (passes - 1u), mhz, us(slowest),
                    row_keys ? busy / row_keys : 0.0, row_keys / passes, us(uint32_t(in[0] - in[1])), us(in[4]),
                    us(uint32_t(out[0] - out[1])), us(out[4]));
    }
}

// The model's layers by kind: 0 and 1 attend their window alone, 2, 8 and 14 are sources, and the others to 19
// reuse layers of the source before them. Layer 20, a pipeline's tail, leaves only caches.
constexpr uint32_t npf_pipe_max_layers = 20u;
// A chip of a run in place holds the encoder's layers whole, and with them the model's others' weights, which
// have no copy slot.
static_assert(npf_bench_map(npf_pipe_max_layers).end <= 0xFF000000u &&
              npf_bench_map(TT_DSV41_BACKBONE_LAYERS).end <= 0xFF000000u &&
              npf_inplace_copy_layers == npf_pipe_max_layers);
constexpr bool npf_layer_is_source(uint32_t layer) {
    return layer == 2u || layer == 8u || layer == 14u;
}
// Engram adds to the streams that come in to layers 1 and 14: the chip of the layer before runs its add.
constexpr bool npf_layer_takes_engram(uint32_t layer) {
    return layer == 1u || layer == 14u;
}
constexpr bool npf_layer_is_reuse(uint32_t layer) {
    return layer > 2u && !npf_layer_is_source(layer);
}
// The chips of a pipeline of `count` layers: a path over the grid's rings, each chip a neighbour of the one before.
static std::vector<size_t> npf_pipe_chips(const EthGrid &grid, uint32_t count) {
    std::vector<size_t> chips;
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t y = i / EthGrid::ring, x = i % EthGrid::ring;
        chips.push_back(grid.chip.at(y % 2u ? EthGrid::ring - 1u - x : x).at(y));
    }
    return chips;
}

// A pipeline's chips where its source layers scan on chips of their own: the `units` units a path of neighbours
// from the grid's first chip, and for each of `sources` (units) a neighbour of it off the path, its scan chip, which
// two sources at most share. The grid's two colours bound it: the sources are one colour and a path of 29 leaves
// two chips of the other.
struct NpfPipePath {
    std::vector<size_t> chips, scan;
};
static NpfPipePath npf_pipe_path(const EthPorts &ports, const EthGrid &grid, uint32_t units,
                                 const std::vector<uint32_t> &sources) {
    const auto neighbours = [&](size_t chip) {
        const uint32_t x = grid.at[chip][0], y = grid.at[chip][1];
        std::vector<size_t> out{grid.chip[(x + 1u) % EthGrid::ring][y],
                                grid.chip[(x + EthGrid::ring - 1u) % EthGrid::ring][y]};
        if (y + 1u < EthGrid::line) {
            out.push_back(grid.chip[x][y + 1u]);
        }
        if (y != 0u) {
            out.push_back(grid.chip[x][y - 1u]);
        }
        std::erase_if(out, [&](size_t peer) {
            return std::ranges::count_if(ports[chip], [&](const EthPort &port) { return port.peer == peer; }) !=
                   EthGrid::lanes;
        });
        return out;
    };
    NpfPipePath path;
    std::vector<bool> used(ports.size());
    // Each source's scan chip among the chips the whole path leaves, in the sources' order.
    const std::function<bool(size_t)> scans = [&](size_t i) {
        if (i == sources.size()) {
            return true;
        }
        for (size_t peer : neighbours(path.chips[sources[i]])) {
            if (used[peer] || std::ranges::count(path.scan, peer) > 1) {
                continue;
            }
            path.scan.push_back(peer);
            if (scans(i + 1u)) {
                return true;
            }
            path.scan.pop_back();
        }
        return false;
    };
    const std::function<bool()> grow = [&] {
        if (path.chips.size() == units) {
            return scans(0u);
        }
        // A source on the path keeps a neighbour off it.
        for (uint32_t source : sources) {
            const bool placed = source + 1u < path.chips.size();
            if (placed &&
                std::ranges::all_of(neighbours(path.chips[source]), [&](size_t peer) { return used[peer]; })) {
                return false;
            }
        }
        for (size_t next : neighbours(path.chips.back())) {
            if (used[next]) {
                continue;
            }
            used[next] = true;
            path.chips.push_back(next);
            if (grow()) {
                return true;
            }
            path.chips.pop_back();
            used[next] = false;
        }
        return false;
    };
    path.chips.push_back(grid.chip[0][0]);
    used[path.chips[0]] = true;
    if (units == 0u || units > ports.size() || !grow()) {
        throw std::runtime_error("npf pipe: no path of " + std::to_string(units) +
                                 " chips leaves each source a scan chip");
    }
    return path;
}

// The ids of row `row` of pass `pass` in a table chain's bench, its prompt and position the schedule's: the
// compressed ids by `source`'s map of its token and of the three positions before it in its prompt, the pad's
// before the prompt's start and from a staged row's position back (the release's rule for an image's positions).
// A staged row's token and an image's word (dsv41_image_wire.h) alike have bit 31, which no token of the map has.
// Then the row's token, as its line holds it (TT_NPF_LINE_TOKEN).
using NpfLineIds = std::array<uint32_t, TT_DSV41_ENGRAM_NGRAM + 1u>;
static_assert(dsv41_image_word_is(int32_t(TT_NPF_TOKEN_STAGED)) && !dsv41_image_word_is(int32_t(TT_DSV41_VOCAB - 1u)));
static NpfLineIds npf_table_ids(const NpfTableSource &source, uint32_t prompt, uint32_t position) {
    NpfLineIds ids;
    bool dead = false;
    for (uint32_t back = 0; back < TT_DSV41_ENGRAM_NGRAM; ++back) {
        dead = dead || back > position || dsv41_image_word_is(int32_t(source.token(prompt, position - back)));
        ids[back] = source.map(dead ? TT_DSV41_ENGRAM_PAD_TOKEN : source.token(prompt, position - back));
    }
    ids[TT_NPF_LINE_TOKEN] = source.token(prompt, position);
    return ids;
}
static NpfLineIds npf_table_bench_ids(const NpfTableSource &source, const NpfParts &parts, uint32_t pass,
                                      uint32_t row) {
    const NpfRowPlace at = npf_row_place(parts, pass, row);
    return npf_table_ids(source, at.prompt, at.position);
}
// The positions of a prompt of `reach` positions whose ids differ: all of them, or of a source whose tokens come
// round, a period's and the first of the next, whose ids are whole.
static uint32_t npf_table_distinct(const NpfTableSource &source, uint32_t reach) {
    return source.period ? std::min(reach, source.period + TT_DSV41_ENGRAM_NGRAM) : reach;
}
// A row's record as a table chain leaves it after the chip of the lookups up to `lookups` of `module`: those
// lookups' rows of `source`'s tables by the tree's hash of the row's ids, and its ids; the rest of its x zero.
static std::vector<uint8_t> npf_table_record_expected(const NpfTableSource &source, const Dsv41EngramLayout &layout,
                                                      uint32_t module, uint32_t lookups, const NpfLineIds &ids) {
    std::vector<uint8_t> record(TT_NPF_ENGRAM_RECORD_BYTES);
    std::array<uint32_t, TT_DSV41_ENGRAM_LOOKUPS> rows;
    dsv41_engram_rows(layout.hash[module], ids, rows);
    for (uint32_t k = 0; k < lookups; ++k) {
        const Dsv41EngramRow row = source.row(module, k, rows[k]);
        std::memcpy(record.data() + k * TT_DSV41_ENGRAM_ROW_BYTES, row.data(), row.size());
    }
    std::memcpy(record.data() + TT_NPF_ENGRAM_X_BYTES, ids.data(), sizeof(ids));
    return record;
}

// A table chain's first chip's part of a prompt and of a pass, the host's: the prompt's tokens, whole, where its
// segments name them; and the pass's segments, in its place of the chip's.
static void npf_table_write_tokens(TtSimApi &api, size_t chip, const NpfTableSource &source, const NpfParts &parts,
                                   uint32_t prompt) {
    const uint32_t reach = npf_parts_reach(parts, prompt);
    std::vector<uint32_t> tokens((reach + 15u) / 16u * 16u);
    for (uint32_t position = 0; position < reach; ++position) {
        tokens[position] = source.token(prompt, position);
    }
    npf_write_lines(api, chip, dram_endpoint(prompt % TT_BH_DRAM_CHANNELS, 1u).coord,
                    npf_table_tokens_of(prompt) & ~63u, tokens.data(), tokens.size() * 4u);
}
// With `copies` the pass's copies follow its segments (TtNpfCopy).
static void npf_table_write_segments(TtSimApi &api, size_t chip, const NpfParts &parts, uint32_t pass,
                                     const std::vector<uint32_t> *tables = nullptr,
                                     const std::vector<TtNpfCopy> &copies = {}) {
    const std::vector<TtNpfSegment> segments = npf_parts_segments(parts, pass, tables);
    const uint32_t count = uint32_t(segments.size()), copied = uint32_t(copies.size());
    if (count + copied > TT_NPF_PASS_SEGMENTS) {
        throw std::runtime_error("npf: pass " + std::to_string(pass) + " of " + std::to_string(count) +
                                 " segments and " + std::to_string(copied) + " copies");
    }
    std::vector<uint8_t> bytes(TT_NPF_SEGMENTS_BYTES);
    std::memcpy(bytes.data(), &count, 4u);
    std::memcpy(bytes.data() + 4u, &copied, 4u);
    std::memcpy(bytes.data() + 64u, segments.data(), count * sizeof(TtNpfSegment));
    std::memcpy(bytes.data() + 64u + count * sizeof(TtNpfSegment), copies.data(), copied * sizeof(TtNpfCopy));
    npf_write_lines(api, chip, dram_endpoint(0u, 1u).coord, npf_table_segments.of(pass), bytes.data(), bytes.size());
}
// A plan tile's answer as the host polls it while a pipeline runs. A tile that no longer answers reads as all
// ones, and every such read is a PCIe error the host counts toward a machine check: the first one ends the run,
// with no further read of the chips (NpfUnanswered), for a reset.
struct NpfUnanswered : std::runtime_error {
    using std::runtime_error::runtime_error;
};
static TtNpfGo npf_poll_answer(TtSimApi &api, size_t chip, uint32_t coord, uint32_t addr) {
    TtNpfGo answer{};
    read_tile_bytes(api, chip, coord, addr, &answer, sizeof(answer));
    if (answer.pass == UINT32_MAX && answer.units == UINT32_MAX) {
        throw NpfUnanswered("npf: chip " + std::to_string(chip) +
                            "'s plan tile no longer answers the host; the "
                            "chips are not read further, reset the Galaxy");
    }
    return answer;
}

// When a posted pipeline's passes left its cache layer, in seconds from the first look, and how many had left
// when the last was posted: until then every chip has passes waiting.
struct NpfPipeLeft {
    std::vector<double> at;
    uint32_t loaded = 0u;
    // When the host posted each pass, on the clock of `at`, which starts at `began`.
    std::vector<double> posted = {};
    std::chrono::steady_clock::time_point began = {};
    // A live run's: the pipeline's chips before its last, in its order, and when each had sent each pass on, on the
    // clock of `at`, by its sender's answer as the host's sweeps of them saw it; the sweeps and their seconds.
    std::vector<size_t> chips = {};
    std::vector<std::vector<double>> sent = {};
    uint64_t sweeps = 0u;
    double sweep_seconds = 0.0;
};
// A posted session store (npf_replay.h's passes): the chips that hold its places' tables, a scan chip's set by its
// shift and with the index K's pages alone, and the count of passes that have left every chip.
// `group` is the chips that hold the same caches of a stream: a source's with the layers that reuse its entries and
// its scan set, or the cache layer's; none for a layer before the first source. `makes` is the chip whose compress
// tile makes them, which holds the group's index K and state ring too; `windowed` a layer's chip, with its rings.
constexpr uint32_t npf_no_group = UINT32_MAX;
struct NpfPostTabled {
    size_t chip;
    uint32_t shift;
    bool scans;
    uint32_t ratio;
    uint32_t group = npf_no_group;
    bool makes = false, windowed = false;
};
// What the host keeps of a spilled stream (npf_replay.h): a group's caches as the chip that makes them held them
// (each main KV page's stripes and then each index K page's parts, a channel after another, a store's page after
// another) with its compressor's state ring, and by kept position each windowed chip's ring there.
struct NpfSpilledGroup {
    std::vector<uint8_t> kv, index, state;
};
struct NpfSpilledStream {
    std::vector<NpfSpilledGroup> groups;
    std::vector<std::pair<uint32_t, std::vector<std::vector<uint8_t>>>> rings;
};
// With `ahead` every table the passes bring is on the chips before they start, each in a tables' place of its
// own in the passes' order (npf_lay_tables_ahead), and the host writes none into a running chip: `versions` is each
// place's table's as of the pass being posted, of the `laid` so far. `copies` are that pass's, by the tables of
// their places as it has them.
struct NpfPostSessions {
    const NpfReplayed *replayed;
    std::vector<NpfPostTabled> tabled;
    const NpfPipeLeft *left;
    bool ahead = false;
    std::vector<uint32_t> versions = std::vector<uint32_t>(npf_bench_places);
    uint32_t laid = 0u;
    std::vector<TtNpfCopy> copies = {};
    // The spilled streams the host keeps, by number, and what it has read off the chips and written back: bytes
    // and seconds.
    std::map<uint32_t, NpfSpilledStream> spilled = {};
    uint64_t spills = 0u, restores = 0u, spilled_bytes = 0u, restored_bytes = 0u;
    double spill_seconds = 0.0, restore_seconds = 0.0;
};
// A stream's caches on a chip between its DRAM and the host's copy `kept` of its group's: the main KV pages `kv`
// and the index K pages `index` of `caches` (either may be none), a job a channel. A write is of whole pages of the
// copy's first; a read sizes the copy.
static void npf_caches_jobs(TtSimApi &api, size_t chip, const NpfPromptCaches &caches, uint32_t shift, bool kv,
                            bool index, NpfSpilledGroup &kept, bool write, std::vector<std::function<void()>> &jobs) {
    constexpr uint32_t channels = TT_BH_DRAM_CHANNELS, stripe = TT_DSV41_KV_STRIPE_BYTES;
    constexpr uint32_t part = npf_bench_index_page_span;
    const size_t kv_bytes = kv ? caches.kv.size() * channels * stripe : 0u;
    const size_t index_bytes = index ? caches.index.size() * channels * size_t(part) : 0u;
    if (write && (kept.kv.size() < kv_bytes || kept.index.size() < index_bytes)) {
        throw std::runtime_error("npf restore: more pages than the host keeps of the stream");
    }
    if (!write) {
        kept.kv.resize(kv_bytes);
        kept.index.resize(index_bytes);
    }
    const auto move = [&api, chip, write](uint32_t channel, uint32_t addr, uint8_t *bytes, uint32_t count) {
        const uint32_t window = uint32_t(chip * TT_BH_DRAM_CHANNELS + channel);
        if (write) {
            write_dram_bytes(api, window, addr, (const std::byte *)bytes, count);
            return;
        }
        read_dram_bytes(api, window, addr, (std::byte *)bytes, count);
    };
    for (uint32_t channel = 0; channel < channels; ++channel) {
        jobs.push_back([=, &caches, &kept] {
            for (size_t i = 0; kv && i < caches.kv.size(); ++i) {
                move(channel, caches.kv[i] & ~0xFFFu, kept.kv.data() + npf_stripe_at(i, channel, stripe), stripe);
            }
            for (size_t i = 0; index && i < caches.index.size(); ++i) {
                move(channel, (caches.index[i] & ~63u) + shift, kept.index.data() + npf_stripe_at(i, channel, part),
                     part);
            }
        });
    }
}
// A group's caches as the host read them through `caches` (npf_caches_jobs, both its main KV's and its index K's),
// for a state's parts of them (npf_state.h).
static NpfStripes npf_kept_stripes(const NpfPromptCaches &caches, const NpfSpilledGroup &kept) {
    constexpr size_t channels = TT_BH_DRAM_CHANNELS;
    if (kept.kv.size() != caches.kv.size() * channels * TT_DSV41_KV_STRIPE_BYTES ||
        kept.index.size() != caches.index.size() * channels * npf_bench_index_page_span) {
        throw std::runtime_error("npf state: the host's copy of a stream's caches, " + std::to_string(kept.kv.size()) +
                                 " and " + std::to_string(kept.index.size()) + " B, is not its pages'");
    }
    const uint32_t kv = uint32_t(caches.kv.size()), index = uint32_t(caches.index.size());
    return {caches.kv.data(), caches.index.data(), kv, index, kept.kv.data(), kept.index.data()};
}
// The chips a spill or a restore moves bytes on answer the host: a write into a chip that does not would stall it.
static void npf_require_tabled(TtSimApi &api, const NpfPostSessions &sessions, const char *what) {
    for (const NpfPostTabled &at : sessions.tabled) {
        for (uint32_t channel = 0; channel < TT_BH_DRAM_CHANNELS; ++channel) {
            if (!tile_answers(api, at.chip, dram_coord(channel))) {
                throw std::runtime_error(std::string("npf ") + what + ": chip " + std::to_string(at.chip) +
                                         "'s DRAM channel " + std::to_string(channel) +
                                         " no longer answers the host: reset the Galaxy");
            }
        }
    }
}
// A place's ring `ring` and its compressor's state ring between a chip's DRAM and the host.
static void npf_ring_move(TtSimApi &api, size_t chip, uint32_t place, uint32_t ring, std::vector<uint8_t> &bytes,
                          bool write) {
    const uint32_t word = npf_bench_ring(npf_bench_place_rings * place + ring);
    const uint32_t window = uint32_t(chip * TT_BH_DRAM_CHANNELS + word % TT_BH_DRAM_CHANNELS);
    if (write) {
        write_dram_bytes(api, window, word & ~63u, (const std::byte *)bytes.data(), bytes.size());
        return;
    }
    bytes.resize(TT_DSV41_WINDOW_BYTES);
    read_dram_bytes(api, window, word & ~63u, (std::byte *)bytes.data(), bytes.size());
}
static void npf_state_move(TtSimApi &api, size_t chip, uint32_t place, std::vector<uint8_t> &bytes, bool write) {
    const uint32_t window = uint32_t(chip * TT_BH_DRAM_CHANNELS), addr = npf_bench.states.of(place);
    if (write) {
        write_dram_bytes(api, window, addr, (const std::byte *)bytes.data(), bytes.size());
        return;
    }
    bytes.resize(TT_DSV41_COMPRESS_STATE_SLOTS * TT_DSV41_COMPRESS_STATE_BYTES);
    read_dram_bytes(api, window, addr, (std::byte *)bytes.data(), bytes.size());
}
static size_t npf_spilled_bytes(const NpfSpilledStream &kept) {
    size_t bytes = 0;
    for (const NpfSpilledGroup &group : kept.groups) {
        bytes += group.kv.size() + group.index.size() + group.state.size();
    }
    for (const auto &[position, rings] : kept.rings) {
        bytes += rings.size() * size_t(TT_DSV41_WINDOW_BYTES);
    }
    return bytes;
}
// The host takes a stream off the chips (NpfReplaySpill): each group's caches from the chip that makes them, and
// every windowed chip's rings at the stream's kept positions. Every chip is past the stream's rows.
static void npf_spill(TtSimApi &api, NpfPostSessions &sessions, const NpfReplaySpill &spill) {
    const auto begin = std::chrono::steady_clock::now();
    npf_require_tabled(api, sessions, "spill");
    NpfSpilledStream &kept = sessions.spilled[spill.id];
    std::vector<NpfPromptCaches> caches(sessions.tabled.size());
    std::vector<std::function<void()>> jobs;
    for (const NpfPostTabled &at : sessions.tabled) {
        kept.groups.resize(std::max(kept.groups.size(), at.makes ? size_t(at.group) + 1u : 0u));
    }
    for (size_t i = 0; i < sessions.tabled.size(); ++i) {
        const NpfPostTabled &at = sessions.tabled[i];
        if (!at.makes) {
            continue;
        }
        caches[i] = npf_store_caches(spill.place, spill.pages, at.ratio);
        npf_caches_jobs(api, at.chip, caches[i], 0u, true, true, kept.groups[at.group], false, jobs);
        jobs.push_back([&api, &kept, at, &spill] {
            npf_state_move(api, at.chip, spill.place, kept.groups[at.group].state, false);
        });
    }
    for (const auto &[position, ring] : spill.kept) {
        kept.rings.push_back({position, std::vector<std::vector<uint8_t>>(sessions.tabled.size())});
    }
    for (size_t i = 0; i < sessions.tabled.size(); ++i) {
        if (!sessions.tabled[i].windowed) {
            continue;
        }
        jobs.push_back([&api, &kept, &spill, &sessions, i] {
            for (size_t k = 0; k < spill.kept.size(); ++k) {
                npf_ring_move(api, sessions.tabled[i].chip, spill.place, spill.kept[k].second, kept.rings[k].second[i],
                              false);
            }
        });
    }
    host_parallel(jobs.size(), [&](size_t job) { jobs[job](); });
    ++sessions.spills;
    sessions.spilled_bytes += npf_spilled_bytes(kept);
    sessions.spill_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
}
// The host writes a spilled stream's first `tokens` positions back (NpfReplayRestore): the caches into the pages
// `pages` of the place on every chip of each group, a scan chip's index K alone, and the window there into the
// place's ring on every windowed chip.
static void npf_restore(TtSimApi &api, NpfPostSessions &sessions, const NpfReplayRestore &restore,
                        const std::vector<uint32_t> &pages) {
    const auto begin = std::chrono::steady_clock::now();
    npf_require_tabled(api, sessions, "restore");
    NpfSpilledStream &kept = sessions.spilled.at(restore.id);
    const auto rings = std::ranges::find(kept.rings, restore.tokens, [](const auto &at) { return at.first; });
    const size_t store_pages = (restore.tokens + npf_store_page_tokens - 1u) / npf_store_page_tokens;
    if (rings == kept.rings.end() || store_pages > pages.size()) {
        throw std::runtime_error("npf restore: stream " + std::to_string(restore.id) + " kept no window at " +
                                 std::to_string(restore.tokens) + ", or the place's table is short of it");
    }
    const std::vector<uint32_t> restored(pages.begin(), pages.begin() + ptrdiff_t(store_pages));
    std::vector<NpfPromptCaches> caches(sessions.tabled.size());
    std::vector<std::function<void()>> jobs;
    uint64_t bytes = 0;
    for (size_t i = 0; i < sessions.tabled.size(); ++i) {
        const NpfPostTabled &at = sessions.tabled[i];
        if (at.windowed) {
            jobs.push_back([&api, at, &restore, rings, i] {
                npf_ring_move(api, at.chip, restore.place, restore.ring, rings->second[i], true);
            });
            bytes += rings->second[i].size();
        }
        if (at.group == npf_no_group) {
            continue;
        }
        NpfSpilledGroup &group = kept.groups.at(at.group);
        caches[i] = npf_store_caches(restore.place, restored, at.ratio);
        npf_caches_jobs(api, at.chip, caches[i], at.shift, !at.scans, at.scans || at.makes, group, true, jobs);
        bytes +=
            (at.scans ? 0u : caches[i].kv.size() * TT_BH_DRAM_CHANNELS * size_t(TT_DSV41_KV_STRIPE_BYTES)) +
            (at.scans || at.makes ? caches[i].index.size() * TT_BH_DRAM_CHANNELS * size_t(npf_bench_index_page_span)
                                  : 0u);
        if (at.makes) {
            jobs.push_back(
                [&api, at, &restore, &group] { npf_state_move(api, at.chip, restore.place, group.state, true); });
        }
    }
    host_parallel(jobs.size(), [&](size_t job) { jobs[job](); });
    ++sessions.restores;
    sessions.restored_bytes += bytes;
    sessions.restore_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
}
// A session store's tables whole before its chips start: the tables of the passes in their order, one after
// another in the tables' places.
static void npf_lay_tables_ahead(TtSimApi &api, const NpfPostSessions &sessions) {
    uint32_t version = 0;
    for (const NpfReplayPass &pass : sessions.replayed->passes) {
        for (const NpfReplayTable &table : pass.tables) {
            if (version >= npf_bench.tables.places) {
                throw std::runtime_error("npf: the passes bring more tables than the bench's " +
                                         std::to_string(npf_bench.tables.places) + " places for them");
            }
            for (const NpfPostTabled &at : sessions.tabled) {
                const NpfPromptCaches caches = npf_store_caches(table.place, table.pages, at.ratio);
                if (at.scans) {
                    npf_write_scan_tables(api, at.chip, version, caches.index, at.shift);
                    continue;
                }
                npf_write_tables(api, at.chip, version, caches.kv, caches.index);
            }
            ++version;
        }
    }
}
// A pass's part of a session store, before its segments: its copies as the chips take them, its places' tables on every
// chip (of a table that grows the lines of its new pages alone: the host writes into running chips as little as it
// can), one of a place another stream held once that stream's last pass has left them all (`wait` runs while it has
// not); and the tokens its segments read that the first chip `chip` does not hold. A write over tokens the place's
// stream holds is of the same ids, and another stream's tokens come with its table, after the wait.
static void npf_post_sessions(TtSimApi &api, size_t chip, NpfPostSessions &sessions, const NpfReplayPass &laid,
                              const std::function<void()> &wait) {
    if (sessions.ahead && !(laid.spills.empty() && laid.restores.empty())) {
        throw std::runtime_error("npf post: a store that spills has its tables posted, not laid ahead");
    }
    for (const NpfReplaySpill &spill : laid.spills) {
        while (sessions.left->at.size() < spill.after) {
            wait();
        }
        npf_spill(api, sessions, spill);
    }
    for (const NpfReplayRestore &restore : laid.restores) {
        while (sessions.left->at.size() < restore.after) {
            wait();
        }
        const auto table = std::ranges::find(laid.tables, restore.place, &NpfReplayTable::place);
        if (table == laid.tables.end()) {
            throw std::runtime_error("npf post: a restore to a place with no table in its pass");
        }
        npf_restore(api, sessions, restore, table->pages);
    }
    for (uint32_t id : laid.drops) {
        sessions.spilled.erase(id);
    }
    for (const NpfReplayTable &table : laid.tables) {
        if (sessions.ahead) {
            sessions.versions.at(table.place) = sessions.laid++;
            continue;
        }
        while (sessions.left->at.size() < table.after) {
            wait();
        }
        for (const NpfPostTabled &at : sessions.tabled) {
            // A page the table keeps is 2 / ratio of the chip's main KV pages, each with its index K pages.
            const NpfPromptCaches caches = npf_store_caches(table.place, table.pages, at.ratio);
            const uint32_t kept_kv = table.kept * 2u / at.ratio;
            const uint32_t kept_index = kept_kv * (npf_bench_index_pages / npf_bench_kv_pages);
            if (at.scans) {
                npf_write_scan_tables(api, at.chip, table.place, caches.index, at.shift, kept_index);
                continue;
            }
            npf_write_tables(api, at.chip, table.place, caches.kv, caches.index, 0u, kept_kv, kept_index);
        }
    }
    sessions.copies.clear();
    for (const NpfReplayCopy &copy : laid.copies) {
        const auto table = [&](uint32_t place) {
            return npf_bench.tables.of(sessions.ahead ? sessions.versions.at(place) : place);
        };
        if (copy.tokens % npf_copy_tokens) {
            throw std::runtime_error("npf post: a copy of " + std::to_string(copy.tokens) +
                                     " tokens is not whole chunks");
        }
        sessions.copies.push_back({table(copy.from), table(copy.to), copy.tokens, {}});
    }
    for (const NpfReplayWrite &write : laid.writes) {
        // Whole lines of 16 tokens: the ids before the write's first are the stream's, which the place holds.
        const uint32_t from = write.from / 16u * 16u, end = (write.from + write.count + 15u) / 16u * 16u;
        std::vector<uint32_t> tokens(end - from);
        std::copy(write.ids - (write.from - from), write.ids + write.count, tokens.begin());
        if (end * 4u > npf_table_tokens.span) {
            throw std::runtime_error("npf post: a place's tokens to " + std::to_string(end) + " pass the bench's");
        }
        npf_write_lines(api, chip, dram_endpoint(write.place % TT_BH_DRAM_CHANNELS, 1u).coord,
                        (npf_table_tokens_of(write.place) & ~63u) + from * 4u, tokens.data(), tokens.size() * 4u);
    }
}
// What a posted run's host does beside its passes. Gaps: after every `gap_every` passes it posts nothing for
// `gap_ms`, so the chips run out of passes and take them up again, as they do between a server's requests. A
// session store's traffic alone, on a run with none: with each pass `lines` accesses of a line of an unused
// place's table on every layer chip, by `way`: a table's write (asked, write-combined, read back), the ask alone
// (the endpoint's register over the scratch window), or the read alone (the channel's window).
enum NpfHostWay : uint32_t {
    npf_host_writes,
    npf_host_asks,
    npf_host_reads,
    npf_host_ways
};
// Where a running pipeline's passes are once `pass` passes are posted, a line a layer chip: the passes each of its
// stages has answered, the least of the stage's tiles, in the order a pass meets them (`-` for a stage the chip
// has none of; the units tiles' count is their streams with streams). The chip that holds passes back shows in
// front of the stage they wait for.
static void npf_post_map(TtSimApi &api, const std::vector<size_t> &chips, uint32_t pass) {
    const NpfPlanPlace at = npf_plan_place();
    std::vector<TtNpfGo> done(TT_NPF_PLAN_ANSWERS);
    // The layer chips in the pipeline's order, then the table and scan chips.
    std::vector<size_t> all = chips;
    for (size_t chip = 0; chip < 32u; ++chip) {
        if (std::find(chips.begin(), chips.end(), chip) == chips.end()) {
            all.push_back(chip);
        }
    }
    for (size_t chip : all) {
        const uint32_t planner = npf_plan_tile[chip];
        if (planner == 0u) {
            continue;
        }
        TtNpfLayout layout;
        read_tile_bytes(api, chip, planner, at.layout, &layout, sizeof(layout));
        read_tile_bytes(api, chip, planner, at.done, done.data(), done.size() * sizeof(TtNpfGo));
        const auto least = [&](uint32_t first, uint32_t count) {
            if (first + count > done.size()) {
                return std::string("?");
            }
            uint32_t passes = UINT32_MAX;
            for (uint32_t t = 0; t < count; ++t) {
                passes = std::min(passes, uint32_t(done[first + t].pass));
            }
            return count ? std::to_string(passes) : std::string("-");
        };
        // A stage's passes done, as its plan tile counts them of its lanes (npf_plan).
        const auto stage = [&](uint32_t which) {
            const TtNpfStage &of = layout.stage[which];
            if (of.tiles == 0u || of.lanes == 0u || of.tiles > TT_NPF_PLAN_STAGE_TILES) {
                return std::string(of.tiles ? "?" : "-");
            }
            uint32_t passes = UINT32_MAX;
            for (uint32_t i = 0; i < of.tiles; ++i) {
                passes = std::min(passes, uint32_t(done[npf_plan_stage_answer(which, i)].pass) * of.lanes +
                                              i / (of.tiles / of.lanes));
            }
            return std::to_string(passes);
        };
        std::fprintf(
            stderr,
            "npf post map, %u posted, chip %zu (%u units tiles): in %s, q %s, compress %s, scan %s, core %s, oa %s, "
            "ob %s, first site %s, routed %s, units %s, sums %s, last site %s, wkv %s, engram %s, out %s\n",
            pass, chip, layout.tiles, stage(TT_NPF_STAGE_IN).c_str(), stage(TT_NPF_STAGE_Q).c_str(),
            stage(TT_NPF_STAGE_COMPRESS).c_str(), stage(TT_NPF_STAGE_SCAN).c_str(), stage(TT_NPF_STAGE_CORE).c_str(),
            stage(TT_NPF_STAGE_OA).c_str(), stage(TT_NPF_STAGE_OB).c_str(), stage(TT_NPF_STAGE_SITE_IN).c_str(),
            least(layout.tiles + layout.sums_tiles, layout.tiles ? 1u : 0u).c_str(), least(0u, layout.tiles).c_str(),
            least(layout.tiles, layout.sums_tiles).c_str(), stage(TT_NPF_STAGE_SITE_OUT).c_str(),
            stage(TT_NPF_STAGE_WKV).c_str(), stage(TT_NPF_STAGE_ENGRAM).c_str(), stage(TT_NPF_STAGE_OUT).c_str());
        std::fprintf(stderr, "npf post map, chip %zu's lookups %s, embed %s\n", chip,
                     stage(TT_NPF_STAGE_LOOKUP).c_str(), stage(TT_NPF_STAGE_EMBED).c_str());
    }
}

// With `flight` the host posts a pass only while fewer than that many posted passes have yet to leave the
// pipeline's last chip: a pass waits in no chip's queue behind passes the chips are not yet at, so its time
// through the pipeline is the chips' work on it.
struct NpfPostHost {
    uint32_t gap_every = 0u, gap_ms = 0u, lines = 0u, way = npf_host_writes, flight = 0u;
};
// One of those accesses: line `line` of the last place's table, which a run without a session store leaves unused.
static void npf_host_access(TtSimApi &api, size_t chip, uint32_t line, uint32_t way) {
    constexpr uint32_t coord = tt_bh_dram_coord(0u, 1u);
    const uint64_t addr = npf_bench.tables.of(npf_bench_places - 1u) + line % (TT_NPF_TABLES_BYTES / 64u) * 64u;
    std::array<std::byte, 64> bytes{};
    if (way == npf_host_writes) {
        npf_write_lines(api, chip, coord, addr, bytes.data(), bytes.size());
        return;
    }
    if (way == npf_host_reads) {
        read_dram_bytes(api, uint32_t(chip * TT_BH_DRAM_CHANNELS), addr, bytes.data(), bytes.size());
    }
    if (way == npf_host_asks ? !tile_answers(api, chip, dram_coord(0u))
                             : std::ranges::all_of(bytes, [](std::byte b) { return b == std::byte{0xFF}; })) {
        throw std::runtime_error("npf: chip " + std::to_string(chip) +
                                 "'s DRAM channel 0 no longer answers the host's " +
                                 (way == npf_host_asks ? "ask" : "read") + ": reset the Galaxy");
    }
}
// A posting host's wait on a running pipeline, a turn at a time. A pipeline that neither sends a pass from its first
// chip nor lets one leave its last for `stall` has a tile that hangs, and a hung chip left unreset fails every
// reader's reads (the host's telemetry among them) until the host restarts: the run ends for a reset at once.
// The layer chips' plan tiles are asked four times a second: a chip the host loses on NoC 0 may answer on
// NoC 1 for a while yet, and the run's report reads its tiles' and endpoints' NoC state there.
struct NpfPostWait {
    static constexpr std::chrono::seconds stall{45};
    TtSimApi &api;
    const std::vector<size_t> &layer_chips;
    std::vector<uint32_t> layer_planners = {};
    std::chrono::steady_clock::time_point asked = std::chrono::steady_clock::now(), moved = asked;
    uint64_t seen = 0;

    NpfPostWait(TtSimApi &api_in, const std::vector<size_t> &chips) : api(api_in), layer_chips(chips) {
        for (size_t at : layer_chips) {
            layer_planners.push_back(chip_workers(api, at).at(0).coord);
        }
    }
    // A turn at pass `pass`, with `progress` what the passes have moved by. Whether none has moved for the stall
    // limit while `waits` held, which is while a posted pass has yet to leave.
    bool turn(uint32_t pass, uint64_t progress, bool waits) {
        const auto now = std::chrono::steady_clock::now();
        for (size_t i = 0; now - asked > std::chrono::milliseconds(250) && i < layer_chips.size(); ++i) {
            if (!tile_answers(api, layer_chips[i], layer_planners[i])) {
                throw std::runtime_error("npf post: chip " + std::to_string(layer_chips[i]) +
                                         "'s plan tile no longer answers the host on NoC 0, at pass " +
                                         std::to_string(pass) + ": reset the Galaxy");
            }
        }
        asked = now - asked > std::chrono::milliseconds(250) ? now : asked;
        moved = progress != seen || !waits ? now : moved;
        seen = progress;
        return now - moved > stall;
    }
};
// The host's part of the passes that come while a pipeline runs, whose first chip is `chip`: for each pass in turn,
// once the chip's sender has sent the pass whose place its segments take, the tokens of the prompts that start in
// it and its segments, then the count its plan waits on. `watch`, if any, runs with the passes posted as it
// waits and then until it returns true. With `sessions` the passes are a session store's, which brings a pass's
// tables and tokens.
static void npf_table_post(TtSimApi &api, size_t chip, const NpfTableSource &source, const NpfParts &parts,
                           const std::function<bool(uint32_t)> &watch = {}, NpfPostSessions *sessions = nullptr,
                           NpfPipeLeft *left = nullptr, const NpfPostHost &host = {},
                           const std::vector<size_t> &layer_chips = {}) {
    const uint32_t planner = chip_workers(api, chip).at(0).coord, rounds = npf_parts_rounds(parts);
    const NpfPlanPlace plan_at = npf_plan_place();
    const uint32_t sent_addr = plan_at.done + npf_plan_stage_answer(TT_NPF_STAGE_OUT, 0u) * uint32_t(sizeof(TtNpfGo));
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60u + rounds);
    TtNpfGo sent{};
    // A wait's turn: the deadline, the stall limit (NpfPostWait), then a pause. The pause keeps the polls at a few
    // hundred a second.
    NpfPostWait wait(api, layer_chips);
    const auto late = [&](uint32_t pass) {
        const bool stalled = wait.turn(pass, uint64_t(sent.pass) << 32 | (left ? left->at.size() : 0u), true);
        const bool over = std::chrono::steady_clock::now() > deadline;
        if (over || stalled) {
            throw std::runtime_error("npf post: chip " + std::to_string(chip) + " has sent " +
                                     std::to_string(sent.pass) + " passes, none for pass " + std::to_string(pass) +
                                     (over ? "" : ", and no pass moved for 45 s: reset the Galaxy"));
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(4));
    };
    for (uint32_t pass = 0; pass < rounds; ++pass) {
        while (sent.pass + TT_NPF_KEPT_PLACES <= pass) {
            sent = npf_poll_answer(api, chip, planner, sent_addr);
            (void)(watch && watch(pass));
            late(pass);
        }
        while (host.flight != 0u && left && left->at.size() + host.flight <= pass) {
            sent = npf_poll_answer(api, chip, planner, sent_addr);
            (void)(watch && watch(pass));
            late(pass);
        }
        if (pass % 256u == 255u) {
            std::fprintf(stderr, "npf post: %u passes posted, the first chip has sent %u\n", pass + 1u,
                         uint32_t(sent.pass));
        }
        // One look at where the passes are, late in a long run.
        if (rounds >= 1024u && pass == rounds / 4u * 3u) {
            npf_post_map(api, layer_chips, pass);
        }
        if (sessions) {
            npf_post_sessions(api, chip, *sessions, sessions->replayed->passes.at(pass), [&] {
                (void)(watch && watch(pass));
                late(pass);
            });
        }
        for (size_t at = 0; at < layer_chips.size() * host.lines; ++at) {
            npf_host_access(api, layer_chips[at / host.lines], uint32_t(at % host.lines), host.way);
        }
        for (const NpfSchedulePart &g : parts) {
            if (!sessions && g.pass == pass && g.turn == 0u) {
                npf_table_write_tokens(api, chip, source, parts, g.prompt);
            }
        }
        npf_table_write_segments(api, chip, parts, pass, sessions && sessions->ahead ? &sessions->versions : nullptr,
                                 sessions ? sessions->copies : std::vector<TtNpfCopy>{});
        const uint32_t posted[16] = {pass + 1u};
        write_tile_bytes(api, chip, planner, plan_at.posted, posted, sizeof(posted));
        if (left) {
            left->posted.push_back(
                std::chrono::duration<double>(std::chrono::steady_clock::now() - left->began).count());
        }
        if (host.gap_every != 0u && pass % host.gap_every == host.gap_every - 1u) {
            std::this_thread::sleep_for(std::chrono::milliseconds(host.gap_ms));
        }
    }
    while (watch && !watch(rounds)) {
        late(rounds);
    }
}

// The room of a state's parts as decode takes them (npf_stream_state's: the pipeline's layers' rings, each source's
// entries and keys, its state ring empty), taken once for streams of `most` tokens at most. A reader fills one, and
// two of them swap whole.
static Dsv41UserState npf_state_room(uint32_t most) {
    constexpr uint32_t state_bytes = TT_DSV41_COMPRESS_STATE_SLOTS * TT_DSV41_COMPRESS_STATE_BYTES;
    Dsv41UserState state{};
    for (uint32_t layer = 0; layer <= npf_pipe_max_layers; ++layer) {
        const bool caches = layer == npf_pipe_max_layers;
        if (!caches) {
            state.windows.emplace_back(TT_DSV41_WINDOW_BYTES);
        }
        if (!caches && !npf_layer_is_source(layer)) {
            continue;
        }
        const uint32_t ratio = caches ? 1u : 2u;
        state.sources.push_back(layer);
        state.entries.emplace_back().reserve(npf_state_entries_bytes(ratio, 0u, most));
        state.keys.emplace_back().reserve(npf_state_keys_bytes(ratio, 0u, most));
        state.rings.emplace_back(state_bytes / 4u);
    }
    state.tokens.reserve(most + 1u);
    return state;
}
// A reader's room for a stream's state off the chips (npf_state.h), taken once for streams of `most` tokens at most:
// each group's stripes as the chip that makes them holds them, each layer's ring, and the state's parts
// (npf_state_room). What a read still allocates is small: the pages' words and its jobs (npf_store_caches,
// npf_caches_jobs).
struct NpfStateReader {
    std::vector<NpfSpilledGroup> groups;
    std::vector<std::vector<uint8_t>> rings;
    Dsv41UserState state;
    // The last read's bytes off the chips, and its seconds there and from them to the state's parts.
    size_t bytes = 0u;
    double read_seconds = 0.0, convert_seconds = 0.0;

    explicit NpfStateReader(uint32_t most) : state(npf_state_room(most)) {
        constexpr size_t channels = TT_BH_DRAM_CHANNELS;
        std::vector<uint32_t> pages((most + npf_store_page_tokens - 1u) / npf_store_page_tokens);
        for (uint32_t layer = 0; layer <= npf_pipe_max_layers; ++layer) {
            const bool caches = layer == npf_pipe_max_layers;
            if (!caches) {
                rings.emplace_back().reserve(TT_DSV41_WINDOW_BYTES);
            }
            if (!caches && !npf_layer_is_source(layer)) {
                continue;
            }
            const NpfPromptCaches held = npf_store_caches(0u, pages, caches ? 1u : 2u);
            NpfSpilledGroup &group = groups.emplace_back();
            group.kv.reserve(held.kv.size() * channels * TT_DSV41_KV_STRIPE_BYTES);
            group.index.reserve(held.index.size() * channels * npf_bench_index_page_span);
        }
    }
};
// The state at `to` positions of place `place`'s stream, whose pages are `pages` and whose window there is the
// place's ring `ring`, into `reader`: each group's stripes from the chip that makes them and each layer's ring, a
// job a DRAM channel, then the state's parts by ranges of the positions. `ids` are the stream's to position `to`,
// the step's token. Every chip is past the stream's rows to there, and the place, its pages and the ring are held.
static void npf_state_read(TtSimApi &api, const NpfPostSessions &sessions, uint32_t place,
                           const std::vector<uint32_t> &pages, uint32_t ring, const int32_t *ids, uint32_t to,
                           NpfStateReader &reader) {
    constexpr uint32_t range = 64u * npf_copy_tokens;
    const auto begin = std::chrono::steady_clock::now();
    const size_t store_pages = (to + npf_store_page_tokens - 1u) / npf_store_page_tokens;
    npf_state_range(to, 0u, to);
    if (store_pages > pages.size()) {
        throw std::runtime_error("npf state: place " + std::to_string(place) + "'s " + std::to_string(pages.size()) +
                                 " pages are short of " + std::to_string(to) + " positions");
    }
    const std::vector<uint32_t> held(pages.begin(), pages.begin() + ptrdiff_t(store_pages));
    std::vector<NpfPromptCaches> caches(reader.groups.size());
    std::vector<const NpfPostTabled *> makers(reader.groups.size());
    std::vector<std::function<void()>> jobs;
    size_t layers = 0;
    for (const NpfPostTabled &at : sessions.tabled) {
        if (at.makes) {
            makers.at(at.group) = &at;
            caches[at.group] = npf_store_caches(place, held, at.ratio);
            npf_caches_jobs(api, at.chip, caches[at.group], 0u, true, true, reader.groups[at.group], false, jobs);
        }
        if (at.windowed) {
            std::vector<uint8_t> &raw = reader.rings.at(layers++);
            jobs.push_back(
                [&api, &raw, chip = at.chip, place, ring] { npf_ring_move(api, chip, place, ring, raw, false); });
        }
    }
    const bool made = std::ranges::none_of(makers, [](const NpfPostTabled *maker) { return maker == nullptr; });
    if (layers != reader.rings.size() || !made) {
        throw std::logic_error("npf state: the pipeline's chips are not the reader's layers and sources");
    }
    host_parallel(jobs.size(), [&](size_t job) { jobs[job](); });
    const auto read = std::chrono::steady_clock::now();
    Dsv41UserState &state = reader.state;
    state.tokens.assign(ids, ids + to + 1u);
    reader.bytes = layers * size_t(TT_DSV41_WINDOW_BYTES);
    for (size_t g = 0; g < makers.size(); ++g) {
        state.entries[g].resize(npf_state_entries_bytes(makers[g]->ratio, 0u, to));
        state.keys[g].resize(npf_state_keys_bytes(makers[g]->ratio, 0u, to));
        reader.bytes += reader.groups[g].kv.size() + reader.groups[g].index.size();
    }
    const size_t ranges = (to + range - 1u) / range;
    host_parallel(makers.size() * ranges, [&](size_t job) {
        const size_t g = job / ranges;
        const uint32_t ratio = makers[g]->ratio, from = uint32_t(job % ranges) * range;
        npf_state_source(npf_kept_stripes(caches[g], reader.groups[g]), ratio, to, from, std::min(to, from + range),
                         state.entries[g].data() + npf_state_entries_bytes(ratio, 0u, from),
                         state.keys[g].data() + npf_state_keys_bytes(ratio, 0u, from));
    });
    host_parallel(layers,
                  [&](size_t layer) { npf_state_ring(reader.rings[layer].data(), to, state.windows[layer].data()); });
    const auto done = std::chrono::steady_clock::now();
    reader.read_seconds = std::chrono::duration<double>(read - begin).count();
    reader.convert_seconds = std::chrono::duration<double>(done - read).count();
}

// A sweep of a live run's chips' senders (NpfPipeLeft's sent), on the clock `now` reads.
static void npf_sweep_sent(TtSimApi &api, NpfPipeLeft &left, const std::function<double()> &now) {
    const uint32_t at = npf_plan_place().done + npf_plan_stage_answer(TT_NPF_STAGE_OUT, 0u) * uint32_t(sizeof(TtNpfGo));
    const double begin = now();
    for (size_t i = 0; i < left.chips.size(); ++i) {
        const TtNpfGo sent = npf_poll_answer(api, left.chips[i], npf_plan_tile[left.chips[i]], at);
        left.sent[i].resize(std::max(left.sent[i].size(), size_t(sent.pass)), now());
    }
    ++left.sweeps;
    left.sweep_seconds += now() - begin;
}

// A live run's host (npf_live.h): its store and requests, the schedule its chips' benches share, where each pass
// goes as it is posted in place of the stand-in they loaded on, the feeder, which every turn gives `live` the
// requests that have arrived by `now` (seconds on NpfPipeLeft's clock) and returns whether more will come, and the
// reader's room, with `read` run once a request's state is in it. A request's ids are its caller's until then: the
// state's last token, the step's, is the one after those the store keeps.
struct NpfLiveHost {
    NpfLive &live;
    NpfSchedule &schedule;
    std::function<bool(double now)> feed;
    NpfStateReader &reader;
    std::function<void(const NpfLiveRequest &)> read;
};
// A live run that ended short of its passes (NpfLive::early), thrown from the end of its host's part through its
// chips' benches: each would wait for jobs that do not end and check a last pass that was not laid.
struct NpfLiveStopped {};
// The host's part of a live run, in place of npf_table_post's of passes known before it: a turn takes what has left
// the cache layer (`watch`, into `left`), reads the states of the requests whose last rows have, admits what has
// arrived and posts the next pass if one is due, as npf_table_post posts a session store's. The filler's tokens are
// written before the first pass. A pass is laid once the first chip's sender and `host`'s cap on the passes in
// flight take it: until then the turns go on, and what waits is the store's to order when it is laid. With none
// due the host pauses, and an idle pipeline is no stall.
static void npf_live_post(TtSimApi &api, size_t chip, NpfPostSessions &sessions, NpfPipeLeft &left,
                          const std::function<bool(uint32_t)> &watch, const NpfPostHost &host,
                          const std::vector<size_t> &layer_chips, NpfLiveHost &run) {
    NpfLive &live = run.live;
    NpfReplayStore &store = live.store;
    const uint32_t planner = chip_workers(api, chip).at(0).coord;
    const NpfPlanPlace plan_at = npf_plan_place();
    const uint32_t sent_addr = plan_at.done + npf_plan_stage_answer(TT_NPF_STAGE_OUT, 0u) * uint32_t(sizeof(TtNpfGo));
    const std::function<double()> now = [&] {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - left.began).count();
    };
    // What has left the cache layer, then what each chip before it has sent on.
    const auto look = [&](uint32_t pass) {
        (void)watch(pass);
        npf_sweep_sent(api, left, now);
    };
    TtNpfGo sent{};
    NpfPostWait wait(api, layer_chips);
    const auto pause = [&](uint32_t pass) {
        sent = npf_poll_answer(api, chip, planner, sent_addr);
        look(pass);
        const size_t gone = left.at.size();
        if (wait.turn(pass, uint64_t(sent.pass) << 32 | gone, gone < left.posted.size())) {
            throw std::runtime_error("npf live: chip " + std::to_string(chip) + " has sent " +
                                     std::to_string(sent.pass) + " passes and " + std::to_string(gone) + " of the " +
                                     std::to_string(left.posted.size()) +
                                     " posted have left the cache layer, and no pass moved for 45 s: reset the Galaxy");
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    };
    const std::function<void()> nothing = [] {};
    npf_post_sessions(api, chip, sessions,
                      NpfReplayPass{{}, {{store.filler_place, 0u, store.filler_room, store.filler.ids, false}}, {}, {}},
                      nothing);
    std::vector<const int32_t *> ids;
    NpfParts parts;
    const auto takes = [&](uint32_t pass) {
        return sent.pass + TT_NPF_KEPT_PLACES > pass && (host.flight == 0u || left.at.size() + host.flight > pass);
    };
    const auto post = [&](const NpfReplayLaid &laid) {
        const uint32_t pass = laid.number;
        ids.clear();
        for (const NpfReplayWrite &write : laid.writes) {
            ids.push_back(write.ids);
        }
        npf_post_sessions(api, chip, sessions, npf_replay_pass(laid, ids), [&] { pause(pass); });
        std::vector<NpfScheduleSegment> &posted = run.schedule.at(pass);
        posted.clear();
        parts.clear();
        uint32_t first = 0;
        for (const NpfReplaySegment &g : laid.segments) {
            const NpfScheduleSegment &kept = posted.emplace_back(npf_store_segment(g));
            parts.push_back({pass, first, 0u, kept.prompt, kept.rows, kept.position, kept.ring, kept.ring_out, true});
            first += g.rows;
        }
        npf_table_write_segments(api, chip, parts, pass, nullptr, sessions.copies);
        const uint32_t count[16] = {pass + 1u};
        write_tile_bytes(api, chip, planner, plan_at.posted, count, sizeof(count));
        left.posted.push_back(now());
    };
    bool closing = false;
    while (!live.finished()) {
        look(store.pass.number);
        live.leave(uint32_t(left.at.size()));
        for (NpfLiveRequest *r = live.readable(); r != nullptr; r = live.readable()) {
            npf_state_read(api, sessions, r->did.place, store.streams[r->did.place].pages, live.ring(*r),
                           r->request.ids, r->did.end, run.reader);
            live.read(*r, now());
            run.read(*r);
        }
        closing = !run.feed(now()) || closing;
        live.admit(now());
        const NpfReplayLaid *laid = takes(store.pass.number) ? live.next_pass(closing) : nullptr;
        if (laid != nullptr) {
            post(*laid);
            continue;
        }
        pause(store.pass.number);
    }
}

// A table chip of `module` on one chip, its buckets the lookups from `lookup`: `passes` passes of `pass_rows` rows'
// records through a lookup tile under a plan tile with no units tiles, a pass `prompts` prompts' equal shares,
// each prompt a share further on a pass. The records come over `ends.lander`'s link, from the chip of the lookups
// before or whole from the chain of the module after; with no lander the chip is the chain's first and a head tile
// writes each row's ids from its prompt's tokens, which the host writes to its DRAM with the synthetic token map
// and the passes' segments. The records go on by `ends.sender`'s link. Another module's whole records pass through
// from `ends.carry_lander`'s link, or from the lander's where the chip follows that module's chain, to
// `ends.carry_sender`'s. The host writes the synthetic tables' rows the passes' ids hash to where the buckets hold
// them. Every record of the last pass as the chip leaves it against the tables' rows by the tree's hash: its ids
// and its x of the lookups to this chip's. Returns the us of a pass after the first.
// Where a table chain's last chip holds token `token`'s layer 0 inputs: its place of the tokens' table, or its
// staged row.
struct NpfEmbedAt {
    uint32_t channel, addr;
};
static NpfEmbedAt npf_table_embed_at(uint32_t token) {
    const bool staged = npf_token_staged(token);
    if (!staged && token >= TT_DSV41_VOCAB) {
        throw std::runtime_error("npf table chip: token " + std::to_string(token) + " is no token and no staged row");
    }
    const uint32_t at = staged ? token - TT_NPF_TOKEN_STAGED : token;
    return {at % TT_BH_DRAM_CHANNELS, (staged ? TT_NPF_TABLE_STAGED_ADDR : TT_NPF_TABLE_EMBED_ADDR) +
                                          at / TT_BH_DRAM_CHANNELS * TT_NPF_EMBED_BYTES};
}

double npf_table_chip_bench(TtSimApi &api, size_t chip, uint32_t module, uint32_t lookup, uint32_t pass_rows,
                            uint32_t passes, uint32_t prompts, const NpfLayerEnds &ends) {
    constexpr uint32_t go_bytes = uint32_t(sizeof(TtNpfGo)), record = TT_NPF_ENGRAM_RECORD_BYTES;
    constexpr uint32_t stages[3] = {TT_NPF_STAGE_IN, TT_NPF_STAGE_LOOKUP, TT_NPF_STAGE_OUT};
    constexpr uint32_t ngram = TT_DSV41_ENGRAM_NGRAM;
    static_assert(npf_bench_max_rows / TT_BH_DRAM_CHANNELS * record <= npf_table_records_in.span &&
                  npf_bench_max_rows <= TT_NPF_HEAD_MAX_ROWS);
    const bool landed = ends.lander != nullptr;
    if (passes < 2u || pass_rows == 0u || pass_rows > npf_bench_max_rows || (ends.carry_lander && !landed) ||
        (ends.after && !(ends.starts && ends.sender))) {
        throw std::runtime_error("npf table chip: two passes or more of a bench's rows, a chain it carries from at "
                                 "its lander, and the chips after it at its sender");
    }
    const NpfParts parts = npf_bench_schedule(ends.schedule, pass_rows, passes, prompts);
    const uint32_t share = pass_rows / prompts, rounds = npf_parts_rounds(parts);
    // A session store's places past the bench's own have their tokens where an embedding chip has its table.
    constexpr uint32_t own = std::min(npf_table_tokens.places * TT_BH_DRAM_CHANNELS, TT_NPF_PASS_SEGMENTS);
    const bool embeds_rows = !landed && ends.sender && ends.sender->embeds;
    if ((ends.schedule ? !ends.tables : share < ngram) || prompts > (ends.sessions ? npf_bench_places : own) ||
        (prompts > own && embeds_rows) || npf_parts_reach(parts) * 4u > npf_table_tokens.span) {
        throw std::runtime_error("npf table chip: a pass of " + std::to_string(prompts) +
                                 " prompts, the bench's own tokens equal shares'");
    }
    // The first chip's passes come up front, a place each, or while it runs.
    const bool posted = ends.posted && !landed;
    if (!landed && !posted && rounds > TT_NPF_KEPT_PLACES) {
        throw std::runtime_error("npf table chip: the host's segments up front are a place a pass");
    }
    // The chip's links with the store of the records each carries, its landers and then its senders.
    struct NpfTableLink {
        const NpfLinkEnd *link;
        bool sends;
        const NpfBenchStore *records;
    };
    const NpfBenchStore *carried = ends.carry_lander ? &npf_table_records_carry : &npf_table_records_in;
    std::vector<NpfTableLink> links;
    for (const NpfTableLink &link :
         {NpfTableLink{ends.lander, false, &npf_table_records_in},
          NpfTableLink{ends.carry_lander, false, &npf_table_records_carry},
          NpfTableLink{ends.sender, true, &npf_table_records_out}, NpfTableLink{ends.carry_sender, true, carried}}) {
        if (link.link == nullptr) {
            continue;
        }
        const uint32_t record_mode =
            link.sends && link.link->embeds ? TT_NPF_LINK_RECORD_WITH : TT_NPF_LINK_RECORD_ALONE;
        if (link.link->record != record_mode || (link.link->embeds && link.link != ends.sender)) {
            throw std::runtime_error("npf table chip: its links carry records alone, but its sender's that embeds "
                                     "the rows they go with");
        }
        links.push_back(link);
    }
    const NpfPlanPlace plan_at = npf_plan_place();
    const Dsv41EngramLayout layout = dsv41_engram_layout();
    const std::vector<TensixWorker> pool = chip_workers(api, chip);
    const TensixWorker &planner = pool.at(0);
    std::vector<TensixWorker> stage_workers[TT_NPF_PLAN_STAGES];
    stage_workers[TT_NPF_STAGE_LOOKUP] = {pool.at(1)};
    npf_note_planner(ends, chip, planner.coord);
    for (const NpfTableLink &link : links) {
        stage_workers[link.sends ? TT_NPF_STAGE_OUT : TT_NPF_STAGE_IN].push_back(pool.at(2u + (&link - links.data())));
    }
    if (!landed) {
        stage_workers[TT_NPF_STAGE_IN] = {pool.at(2u + links.size())};
    }
    const NpfTableSource source = ends.tables ? *ends.tables : npf_table_bench_source(share);
    // The buckets' rows the prompts' positions' ids hash to, and an embedding sender's table: the rows of the
    // tokens those positions have.
    std::set<uint32_t> embedded;
    const bool embeds = ends.sender && ends.sender->embeds;
    if (source.lay) {
        source.lay(api, chip, module, lookup, embeds);
    }
    // A bench's own rows make no whole table: the tables are marked before the rows the prompts read.
    if (!source.lay) {
        npf_tables_mark(api, chip, {});
    }
    for (uint32_t prompt = 0; !source.lay && prompt < prompts; ++prompt) {
        const uint32_t distinct = npf_table_distinct(source, npf_parts_reach(parts, prompt));
        for (uint32_t at = 0; at < distinct; ++at) {
            std::array<uint32_t, TT_DSV41_ENGRAM_LOOKUPS> table_rows;
            dsv41_engram_rows(layout.hash[module], npf_table_ids(source, prompt, at), table_rows);
            for (uint32_t j = 0; j < TT_NPF_TABLE_LOOKUPS; ++j) {
                const uint32_t g = table_rows[lookup + j];
                const Dsv41EngramRow bytes = source.row(module, lookup + j, g);
                write_tile_bytes(api, chip, dram_endpoint(g % bh_dram_channels, 1u).coord, npf_table_row_dram(j, g),
                                 bytes.data(), bytes.size());
            }
            const uint32_t token = source.token(prompt, at);
            if (!embeds || !embedded.insert(token).second) {
                continue;
            }
            const std::vector<uint8_t> row = source.embed(token);
            if (row.size() != TT_NPF_EMBED_BYTES) {
                throw std::runtime_error("npf table chip: a token's layer 0 inputs are not the table's bytes");
            }
            const NpfEmbedAt held = npf_table_embed_at(token);
            write_tile_bytes(api, chip, dram_endpoint(held.channel, 1u).coord, held.addr, row.data(), row.size());
        }
    }
    // The head's: the token map, each prompt's tokens and each pass's segments.
    if (!landed) {
        std::vector<uint32_t> map(npf_head_map_bytes / 4u);
        for (uint32_t t = 0; t < TT_DSV41_VOCAB; ++t) {
            map[t] = source.map(t);
        }
        write_tile_bytes(api, chip, dram_endpoint(0u, 1u).coord, npf_table_map_addr, map.data(), map.size() * 4u);
    }
    for (uint32_t prompt = 0; !landed && !posted && prompt < prompts; ++prompt) {
        npf_table_write_tokens(api, chip, source, parts, prompt);
    }
    for (uint32_t pass = 0; !landed && !posted && pass < rounds; ++pass) {
        npf_table_write_segments(api, chip, parts, pass);
    }
    // A tile's stores: its records, a link's or those the lookup tile takes, where the lookup tile leaves its, and
    // the pass's segments.
    const auto stores_of = [&](const TensixWorker &worker, const NpfBenchStore &records) {
        std::array<TtNpfStores, TT_NPF_STORE_PLACES> table = npf_bench_store_table(worker, TT_NPF_UNIT_ROWS);
        for (uint32_t pass = 0; pass < TT_NPF_STORE_PLACES; ++pass) {
            table[pass].oa_addr = records.of(pass);
            table[pass].o_addr = npf_table_records_out.of(pass);
            table[pass].segments_addr = npf_table_segments.of(pass);
        }
        return table;
    };
    TtNpfLayout plan_layout{};
    npf_layout_places(plan_layout);
    // A table chip's records are its own stores' places.
    plan_layout.attention_places = TT_NPF_ATTENTION_PLACES;
    plan_layout.kept_places = TT_NPF_KEPT_PLACES;
    std::vector<uint32_t> coords, nonces;
    std::vector<TtPumpConfig> pumps;
    const auto loaded = [&](const TensixWorker &worker, const auto &job) {
        load_ep32_job(api, chip, worker.coord, job);
        coords.push_back(worker.coord);
        nonces.push_back(job.nonce);
    };
    hold_ep32_worker(api, chip, planner.coord);
    for (uint32_t stage : stages) {
        plan_layout.stage[stage].tiles = uint32_t(stage_workers[stage].size());
        plan_layout.stage[stage].go_addr = npf_stage_place(stage).go;
        for (size_t i = 0; i < stage_workers[stage].size(); ++i) {
            plan_layout.stage[stage].coord[i] = stage_workers[stage][i].coord;
            hold_ep32_worker(api, chip, stage_workers[stage][i].coord);
        }
    }
    const auto answer_of = [&](uint32_t stage, uint32_t i) {
        return plan_at.done + npf_plan_stage_answer(stage, i) * go_bytes;
    };
    const TensixWorker &looker = stage_workers[TT_NPF_STAGE_LOOKUP][0];
    loaded(looker,
           npf_lookup_load(api, chip, looker, layout.hash[module], lookup, stores_of(looker, npf_table_records_in), 0u,
                           pass_rows, passes, planner.coord, answer_of(TT_NPF_STAGE_LOOKUP, 0u)));
    if (!landed) {
        const TensixWorker &head = stage_workers[TT_NPF_STAGE_IN][0];
        loaded(head, npf_head_load(api, chip, head, stores_of(head, npf_table_records_in), pass_rows, passes,
                                   planner.coord, answer_of(TT_NPF_STAGE_IN, 0u)));
    }
    uint32_t stage_links[TT_NPF_PLAN_STAGES] = {};
    for (const NpfTableLink &link : links) {
        const uint32_t stage = link.sends ? TT_NPF_STAGE_OUT : TT_NPF_STAGE_IN, i = stage_links[stage]++;
        const TensixWorker &worker = stage_workers[stage][i];
        loaded(worker, npf_layer_link_load(api, chip, worker, *link.link, link.sends, stores_of(worker, *link.records),
                                           pass_rows, passes, planner.coord, answer_of(stage, i), pumps));
    }
    const std::vector<TtNpfGo> answers(TT_NPF_PLAN_ANSWERS);
    const std::array<TtNpfStores, TT_NPF_STORE_PLACES> table = npf_bench_store_table(planner, TT_NPF_UNIT_ROWS);
    write_tile_bytes(api, chip, planner.coord, plan_at.stores, table.data(), sizeof(table));
    write_tile_bytes(api, chip, planner.coord, plan_at.layout, &plan_layout, sizeof(plan_layout));
    write_tile_bytes(api, chip, planner.coord, plan_at.done, answers.data(), answers.size() * sizeof(TtNpfGo));
    const uint32_t none_posted[16] = {};
    write_tile_bytes(api, chip, planner.coord, plan_at.posted, none_posted, sizeof(none_posted));
    loaded(planner, TtNpfPlanJob{ep32_nonce(), 0, TT_EP32_KIND_NPF_PLAN, pass_rows, passes, plan_at.stores,
                                 plan_at.experts, plan_at.layout, plan_at.done, plan_at.work, plan_at.work_bytes,
                                 plan_at.cycles, posted ? plan_at.posted : 0u, 0u, 0u});
    const double idle_mhz = tile_clock_mhz(api, chip, coords.front());
    double mhz = 0;
    for (size_t i = 0; i < links.size(); ++i) {
        npf_link_release(api, *links[i].link, pumps.at(i));
    }
    std::chrono::steady_clock::time_point began;
    npf_layer_starts(ends, [&] {
        for (const NpfTableLink &link : links) {
            if (!link.sends) {
                npf_link_start(api, *link.link, idle_mhz);
            }
        }
        began = npf_start_tiles(api, chip, coords, idle_mhz);
        mhz = tile_clock_mhz(api, chip, coords.front());
    });
    (void)npf_wait_tiles(api, chip, coords, nonces, began, std::chrono::seconds(60));
    for (const NpfTableLink &link : links) {
        const uint32_t pieces = pass_rows * npf_link_row_pieces(link.link->record) + (link.link->header ? 1u : 0u);
        (void)npf_link_stop(api, *link.link, link.sends ? passes * pieces : 0u);
    }
    const uint32_t last = passes - 1u, filled = (lookup + TT_NPF_TABLE_LOOKUPS) * TT_DSV41_ENGRAM_ROW_BYTES;
    const std::vector<uint8_t> got = npf_read_records(api, chip, npf_table_records_out.of(last), pass_rows, record);
    std::vector<uint32_t> bad(pass_rows);
    host_parallel(pass_rows, [&](size_t row) {
        const std::vector<uint8_t> want =
            npf_table_record_expected(source, layout, module, lookup + TT_NPF_TABLE_LOOKUPS,
                                      npf_table_bench_ids(source, parts, last % rounds, uint32_t(row)));
        const uint8_t *of = got.data() + row * record;
        bad[row] = std::memcmp(of, want.data(), filled) != 0 ||
                   std::memcmp(of + TT_NPF_ENGRAM_X_BYTES, want.data() + TT_NPF_ENGRAM_X_BYTES,
                               record - TT_NPF_ENGRAM_X_BYTES) != 0;
    });
    const size_t differ = pass_rows - size_t(std::ranges::count(bad, 0u));
    if (differ) {
        throw std::runtime_error("npf table chip: " + std::to_string(differ) + " of " + std::to_string(pass_rows) +
                                 " records differ from the tables' rows by the tree's hash");
    }
    NpfPlanCycles plan_cycles;
    read_tile_bytes(api, chip, planner.coord, plan_at.cycles, plan_cycles.data(), sizeof(plan_cycles));
    double stage_us[TT_NPF_PLAN_STAGES] = {};
    for (uint32_t stage : stages) {
        const NpfStagePlace place = npf_stage_place(stage);
        for (const TensixWorker &worker : stage_workers[stage]) {
            uint32_t cycles[10];
            read_tile_bytes(api, chip, worker.coord, place.cycles, cycles, sizeof(cycles));
            stage_us[stage] =
                std::max(stage_us[stage], double(uint32_t(cycles[0] - cycles[place.waits])) / mhz / passes);
        }
    }
    const double steady_us = double(uint32_t(plan_cycles[0] - plan_cycles[9])) / mhz / (passes - 1u);
    std::printf("npf table chip, module %u's lookups %u to %u, %u rows a pass, %u passes on one chip: %sa lookup "
                "tile, a plan tile and %zu link tiles; a pass after the first %.0f us (%.0f MHz), %.0f rows/s; a "
                "pass's stages: lookups %.0f us, records out %.0f us; every record of the last pass bit-exact\n",
                module, lookup, lookup + TT_NPF_TABLE_LOOKUPS - 1u, pass_rows, passes,
                landed ? "" : "the chain's head tile, ", links.size(), steady_us, mhz, pass_rows / steady_us * 1e6,
                stage_us[TT_NPF_STAGE_LOOKUP], stage_us[TT_NPF_STAGE_OUT]);
    if (!landed) {
        uint32_t cycles[5];
        read_tile_bytes(api, chip, stage_workers[TT_NPF_STAGE_IN][0].coord, npf_embed_place().cycles, cycles,
                        sizeof(cycles));
        const double rows = double(passes) * pass_rows;
        std::printf("npf head, the pass's rows' ids from their prompts' tokens through the token map: a row %.0f "
                    "cycles (%.0f rows/s a tile), of them its reads %.0f, its lines %.0f and its writes %.0f\n",
                    uint32_t(cycles[0] - cycles[1]) / rows, mhz * 1e6 * rows / uint32_t(cycles[0] - cycles[1]),
                    cycles[2] / rows, cycles[3] / rows, cycles[4] / rows);
    }
    return steady_us;
}

// A module's table chips as a chain, `chips` of them along a path of neighbours, a chip the next six lookups: a
// pass's rows' records from the first's head tile through each chip's lookup tile and on over one link a hop, every
// chip loaded before any starts. Each chip's last pass's records against the tables' rows; the last keeps its own.
void npf_tables_bench(TtSimApi &api, const EthPorts &ports, const EthGrid &grid, uint32_t module, uint32_t chips,
                      uint32_t pass_rows, uint32_t passes) {
    if (chips < 2u || chips > TT_DSV41_ENGRAM_LOOKUPS / TT_NPF_TABLE_LOOKUPS || module >= TT_DSV41_ENGRAM_MODULES) {
        throw std::runtime_error("npf tables: 2 to " + std::to_string(TT_DSV41_ENGRAM_LOOKUPS / TT_NPF_TABLE_LOOKUPS) +
                                 " chips of a module");
    }
    const std::vector<size_t> path = npf_pipe_chips(grid, chips);
    std::vector<NpfLinkEnd> outs, ins;
    const TtPumpConfig held{};
    for (uint32_t c = 0; c + 1u < chips; ++c) {
        const uint32_t nonce = ep32_nonce();
        const EthEnd from{path[c], eth_lane_channels(ports, path[c], path[c + 1u])[0]};
        outs.push_back({ports, from, nonce, 0u, false, TT_NPF_LINK_RECORD_ALONE});
        ins.push_back({ports,
                       {path[c + 1u], ports[path[c]][from.channel].remote_channel},
                       nonce,
                       0u,
                       false,
                       TT_NPF_LINK_RECORD_ALONE});
        for (const EthEnd &end : {outs.back().end, ins.back().end}) {
            load_erisc1(api, end, erisc_pump_program, uint32_t(sizeof(erisc_pump_program)), &held, sizeof(held));
        }
    }
    std::vector<std::function<void()>> starts;
    std::vector<double> steady_us(chips);
    const std::function<void(uint32_t)> run = [&](uint32_t c) {
        NpfLayerEnds ends;
        ends.lander = c ? &ins[c - 1u] : nullptr;
        ends.sender = c + 1u < chips ? &outs[c] : nullptr;
        ends.starts = &starts;
        if (c + 1u < chips) {
            ends.after = [&run, c] { run(c + 1u); };
        }
        steady_us[c] =
            npf_table_chip_bench(api, path[c], module, c * TT_NPF_TABLE_LOOKUPS, pass_rows, passes, 2u, ends);
    };
    run(0u);
    std::printf("npf tables, module %u's first %u table chips in a chain, %u passes of %u rows' records over a link "
                "a hop: the last chip's passes after its first %.0f us each, %.0f rows/s; every chip's records "
                "bit-exact\n",
                module, chips, passes, pass_rows, steady_us.back(), pass_rows / steady_us.back() * 1e6);
}

// The model's first `layers` layers as a pipeline, one a chip along a path of neighbours, each under its own plan
// tile: `passes` passes of `pass_rows` rows come in at layer 0 by token id and move a chip a layer over one link,
// with their selections and the pass's new entries from a source on through its reuse layers. Every chip is loaded
// before any starts. Each layer's checked rows against the proxies of what landed in its chip, and what landed
// against the chip before. With `tail` the chip after them runs layer 20's kind (npf_cache_layer_bench), the
// model's after its layer 19. Engram's table chips come first on the path, a module's four in a chain: the rows'
// records start at the first as ids alone (its head tile's, a row's the same for both modules), module 0's reach layer
// 0's chip for layer 1's add, and module 1's, where the pipeline has its layer, pass module 0's chips by their
// second links and ride with the rows from layer 0's chip to layer 13's. `weights`, if any, gives each layer its
// weights in place of the bench's random ones (NpfLayerEnds' weights, attention and rope), the tail as layer 20,
// and may give layer 0 its rows and take any layer's streams. `tables`, if any, are the table chips' operands in
// place of the bench's synthetic ones, and a pass is `prompts` prompts' equal shares, or those prompts' segments
// by `schedule`. With `posted` the host posts the schedule's passes one at a time while the chips run
// (npf_table_post), as many as it likes; else it writes them all before any starts.
// `split` is the tiles of the stages that bind a chip of their kind. With its `scan_chip` the sources scan on chips
// off the path (npf_pipe_path, npf_scan_chip_bench), up to that many scan tiles a source, and their q stages are
// `source_q` tiles.
// A plan tile's last pass from its L1: its layout, its experts' places, the rows the pass gave each expert, and
// the chains the plan makes of those; `bad` says what does not read back.
struct NpfPlanRead {
    TtNpfLayout layout;
    std::vector<TtNpfExpert> experts;
    std::vector<uint32_t> counts;
    std::unique_ptr<NpfPlan> plan;
    const char *bad;
};
static NpfPlanRead npf_plan_read(TtSimApi &api, size_t chip, uint32_t planner, uint32_t pass_rows) {
    constexpr uint32_t places = TT_NPF_EXPERT_PLACES;
    const NpfPlanPlace at = npf_plan_place();
    NpfPlanRead read{
        {}, std::vector<TtNpfExpert>(places), std::vector<uint32_t>(places + 1u), std::make_unique<NpfPlan>(), nullptr};
    read_tile_bytes(api, chip, planner, at.layout, &read.layout, sizeof(read.layout));
    read_tile_bytes(api, chip, planner, at.experts, read.experts.data(), read.experts.size() * sizeof(TtNpfExpert));
    read_tile_bytes(api, chip, planner, at.work + (uint32_t(sizeof(NpfPlan)) + 63u) / 64u * 64u, read.counts.data(),
                    read.counts.size() * 4u);
    // The last plan's rows: a pass's, or a stream's of them.
    const uint32_t routes = std::accumulate(read.counts.begin(), read.counts.begin() + TT_DSV41_EXPERTS, 0u);
    read.bad = read.layout.columns > TT_NPF_PLAN_COLUMNS ? " (its layout does not read back)"
               : !npf_plan_chains(*read.plan, read.layout, read.counts.data(), {0u, routes / TT_DSV41_TOP_K}, pass_rows)
                   ? " (its counts do not read back)"
                   : nullptr;
    return read;
}

// What a plan tile that gave a pass up had to pack, from its L1: its columns' units tiles by side, and the pass's
// chains by their units and side as the plan makes them of the experts' row counts it holds.
static std::string npf_plan_packing(TtSimApi &api, size_t chip, uint32_t planner, uint32_t pass_rows) {
    constexpr uint32_t sides = 2u;
    const NpfPlanRead read = npf_plan_read(api, chip, planner, pass_rows);
    if (read.bad) {
        return read.bad;
    }
    const TtNpfLayout &layout = read.layout;
    const std::vector<TtNpfExpert> &experts = read.experts;
    const std::vector<uint32_t> &counts = read.counts;
    const std::unique_ptr<NpfPlan> &plan = read.plan;
    std::string text;
    for (uint32_t side = 0; side < sides; ++side) {
        uint32_t units = 0, by_units[TT_NPF_PLAN_CHAIN_UNITS + 1u] = {};
        text += "; side " + std::to_string(side) + "'s columns' tiles";
        for (uint32_t c = 0; c < layout.columns; ++c) {
            text += layout.column_side[c] == side ? " " + std::to_string(layout.column_tiles[c]) : "";
        }
        for (uint32_t c = 0; c < plan->chains; ++c) {
            const NpfPlanChain &chain = plan->chain[c];
            const bool here = npf_plan_side(experts.data(), chain.place) == side;
            units += here ? chain.units : 0u;
            by_units[std::min<uint32_t>(chain.units, TT_NPF_PLAN_CHAIN_UNITS)] += here;
        }
        text += ", its chains of 1 to " + std::to_string(layout.chain_units) + " units";
        for (uint32_t u = 1; u <= layout.chain_units && u <= TT_NPF_PLAN_CHAIN_UNITS; ++u) {
            text += " " + std::to_string(by_units[u]);
        }
        text += " (" + std::to_string(units) + " units)";
    }
    uint32_t most = 0;
    for (uint32_t e = 0; e < TT_DSV41_EXPERTS; ++e) {
        most = std::max(most, counts[e]);
    }
    return text + "; the busiest expert " + std::to_string(most) + " rows of the pass's " + std::to_string(pass_rows);
}

// A plan tile's last pass by DRAM channel: a chain is a read of its expert, so the chains of the experts in a
// channel are that channel's reads of the pass. The least and the most of the channels' chains, the chains of the
// pass, and the most rows it gave an expert.
static std::string npf_plan_channels(TtSimApi &api, size_t chip, uint32_t planner, uint32_t pass_rows) {
    const NpfPlanRead read = npf_plan_read(api, chip, planner, pass_rows);
    if (read.bad) {
        return read.bad;
    }
    uint32_t chains[TT_BH_DRAM_CHANNELS] = {};
    for (uint32_t c = 0; c < read.plan->chains; ++c) {
        ++chains[read.experts.at(read.plan->chain[c].place).channel % TT_BH_DRAM_CHANNELS];
    }
    const auto [least, most] = std::ranges::minmax(chains);
    const uint32_t busiest = *std::max_element(read.counts.begin(), read.counts.begin() + TT_DSV41_EXPERTS);
    return std::to_string(least) + "-" + std::to_string(most) + "/" + std::to_string(read.plan->chains) + "/" +
           std::to_string(busiest);
}

// A chip's NoCs as its DRAM endpoints and workers see them, for one whose NoC 0 the host has lost, read over the
// scratch window's NoC (the caller's: NoC 1). An endpoint's NIU counts the requests it received and the answers
// it sent (its NIU_SLV counters), a worker's the requests it has outstanding by transaction id, and
// a command buffer keeps its last request's target. The lines go to stderr; returns the endpoints with requests
// unanswered and the workers with requests out. A worker that does not answer ends the reading.
static std::string npf_wedge_dump(TtSimApi &api, size_t chip) {
    constexpr uint32_t nocs[2] = {0xFFB20000u, 0xFFB30000u}, counters = 0x200u, buffer = 0x800u, buffers = 4u;
    constexpr uint32_t outstanding = 16u, ids = 16u, wr_ack_sent = 49u, rd_resp_sent = 50u, rd_req_received = 53u;
    constexpr uint32_t acked_wr_received = 58u, cmd_ctrl = 0x040u, targ_lo = 0x000u, targ_hi = 0x008u, length = 0x020u;
    const auto reg = [&](uint32_t coord, uint32_t addr) {
        return read_u32(api, open_tile_reg(api, chip, coord, addr));
    };
    uint32_t unanswered = 0, waiting = 0;
    for (uint32_t at = 0; at < TT_BH_DRAM_CHANNELS * TT_BH_DRAM_ENDPOINTS * 2u; ++at) {
        const uint32_t channel = at / 2u / TT_BH_DRAM_ENDPOINTS, endpoint = at / 2u % TT_BH_DRAM_ENDPOINTS;
        const uint32_t coord = tt_bh_dram_coord(channel, endpoint), base = nocs[at % 2u] + counters;
        // An endpoint that does not answer is passed over, both its NIUs: the others' counts are the dump's point.
        if (at % 2u == 0u && !tile_answers(api, chip, coord)) {
            std::fprintf(stderr, "npf wedge: chip %zu DRAM channel %u endpoint %u DOES NOT ANSWER\n", chip, channel,
                         endpoint);
            ++unanswered;
            ++at;
            continue;
        }
        const uint32_t reads = reg(coord, base + rd_req_received * 4u), read = reg(coord, base + rd_resp_sent * 4u);
        const uint32_t writes = reg(coord, base + acked_wr_received * 4u), acked = reg(coord, base + wr_ack_sent * 4u);
        unanswered += reads != read || writes != acked;
        std::fprintf(stderr,
                     "npf wedge: chip %zu DRAM channel %u endpoint %u NoC %u: %u reads received, %u answered; %u "
                     "acknowledged writes received, %u acknowledged%s\n",
                     chip, channel, endpoint, at % 2u, reads, read, writes, acked,
                     reads != read || writes != acked ? " <-- UNANSWERED" : "");
    }
    for (const TensixWorker &worker : chip_workers(api, chip)) {
        if (!tile_answers(api, chip, worker.coord)) {
            return "; its " + worker_name(chip, worker.coord) + " does not answer, no more of it is read";
        }
        for (uint32_t noc = 0; noc < 2u; ++noc) {
            std::string out, busy;
            for (uint32_t id = 0; id < ids; ++id) {
                const uint32_t count = reg(worker.coord, nocs[noc] + counters + (outstanding + id) * 4u) & 0xFFu;
                out += count ? " id " + std::to_string(id) + ": " + std::to_string(count) : "";
            }
            for (uint32_t b = 0; b < buffers; ++b) {
                const uint32_t at = nocs[noc] + b * buffer;
                char text[96];
                std::snprintf(text, sizeof(text), " buffer %u%s to %u,%u at 0x%08x of %u;", b,
                              reg(worker.coord, at + cmd_ctrl) ? " NOT TAKEN" : "",
                              reg(worker.coord, at + targ_hi) & 63u, reg(worker.coord, at + targ_hi) >> 6 & 63u,
                              reg(worker.coord, at + targ_lo), reg(worker.coord, at + length));
                busy += text;
            }
            if (out.empty() && busy.find("NOT TAKEN") == std::string::npos) {
                continue;
            }
            ++waiting;
            std::fprintf(stderr, "npf wedge: %s NoC %u: outstanding%s; last requests:%s\n",
                         worker_name(chip, worker.coord).c_str(), noc, out.empty() ? " none" : out.c_str(),
                         busy.c_str());
        }
    }
    return "; its wedge (lines above): " + std::to_string(unanswered) +
           " DRAM endpoint NIUs with requests unanswered, " + std::to_string(waiting) +
           " worker NIUs with requests out";
}

// What each of a pipeline's plan tiles has heard, for one that stopped: the most passes a tile of its units
// tiles, sums tiles and merge tile has answered and the least of those that answered any, then the same of each
// stage's tiles (TT_NPF_STAGE_*). Then every tile of `chips` that ended with a failure.
static std::string npf_pipe_answers(TtSimApi &api, const std::vector<std::pair<size_t, uint32_t>> &planners,
                                    const std::vector<size_t> &chips, uint32_t pass_rows) {
    constexpr uint32_t first = npf_plan_stage_answer(0u, 0u), tiles = TT_NPF_PLAN_STAGE_TILES;
    std::string text;
    const auto range = [&](const TtNpfGo *answers, uint32_t count, const std::string &name) {
        uint32_t least = UINT32_MAX, most = 0;
        for (uint32_t i = 0; i < count; ++i) {
            most = std::max(most, uint32_t(answers[i].pass));
            least = answers[i].pass ? std::min(least, uint32_t(answers[i].pass)) : least;
        }
        text += most ? " " + name + " " + std::to_string(least) + "-" + std::to_string(most) : "";
    };
    // A chip whose plan tile no longer answers on NoC 0 is read no further there: each failed read counts toward a
    // host restart. Its plan tile's answers are read over NoC 1 if it answers on that.
    std::set<size_t> silent;
    for (const auto &[chip, planner] : planners) {
        if (silent.count(chip)) {
            continue;
        }
        const bool answers0 = tile_answers(api, chip, planner);
        const std::optional<ScratchOnNoc1> noc1 = answers0 ? std::nullopt : std::optional<ScratchOnNoc1>(std::in_place);
        if (!answers0) {
            silent.insert(chip);
            const bool answers1 = tile_answers(api, chip, planner);
            text += "; chip " + std::to_string(chip) +
                    (answers1 ? " ANSWERS ON NoC 1 ONLY" : " DOES NOT ANSWER on either NoC");
            if (!answers1) {
                continue;
            }
        }
        std::vector<TtNpfGo> answers(TT_NPF_PLAN_ANSWERS);
        read_tile_bytes(api, chip, planner, npf_plan_place().done, answers.data(), answers.size() * sizeof(TtNpfGo));
        text += !answers0 ? npf_wedge_dump(api, chip) : "";
        text += "; chip " + std::to_string(chip) + ":";
        range(answers.data(), first, "units");
        for (uint32_t stage = 0; stage < TT_NPF_PLAN_STAGES; ++stage) {
            range(answers.data() + first + stage * tiles, tiles, "s" + std::to_string(stage));
        }
        uint32_t gave_up[3];
        read_tile_bytes(api, chip, planner, npf_plan_place().cycles + TT_NPF_PLAN_GAVE_UP_WORD * 4u, gave_up,
                        sizeof(gave_up));
        if (gave_up[0] >= TT_NPF_PLAN_GAVE_UP_ROUTE && gave_up[0] <= TT_NPF_PLAN_GAVE_UP_RUN) {
            text += std::string(" [its plan gave up pass ") + std::to_string(gave_up[1]) + ": " +
                    npf_plan_gave_up_name(gave_up[0]) + ", " + std::to_string(gave_up[2]) + "]" +
                    npf_plan_packing(api, chip, planner, pass_rows);
        }
    }
    for (size_t chip : chips) {
        if (silent.count(chip)) {
            continue;
        }
        for (const TensixWorker &worker : chip_workers(api, chip)) {
            TtEp32Result result{};
            read_tile_bytes(api, chip, worker.coord, TT_EP32_RESULT_ADDR, &result, sizeof(result));
            if (result.nonce == 0u || result.error == 0u) {
                continue;
            }
            TtEp32Mark mark{};
            read_tile_bytes(api, chip, worker.coord, TT_EP32_MARK_ADDR, &mark, sizeof(mark));
            text += "; " + ep32_failure(chip, worker.coord, result) + " (in a job of kind " +
                    std::to_string(mark.kind) + ")";
        }
    }
    return text;
}

using NpfLayerWeights = std::function<void(uint32_t layer, NpfLayerEnds &ends)>;
struct NpfPipeSplit {
    uint32_t wkv = 16u, wkv_chain = 8u, source_core = 16u, scan = 16u, scan_chip = 128u, source_q = 16u;
    NpfPostHost host;
    // A session store's tables all on the chips before they start (NpfPostSessions' ahead).
    bool tables_ahead = false;
    // A live run's host, which lays the passes as they are posted (npf_live_post) in place of a store's known before.
    NpfLiveHost *live = nullptr;
};
// Ends the jobs of a pipeline whose host posts no more, short of the passes they took: every worker of `chips` held
// as a load holds one, then the links' pumps at `pumps`. Every posted pass has left the last chip by then, so no
// tile is held within a pass.
static void npf_pipe_hold(TtSimApi &api, const std::vector<size_t> &chips, const std::vector<EthEnd> &pumps) {
    for (size_t chip : chips) {
        for (const TensixWorker &worker : chip_workers(api, chip)) {
            hold_ep32_worker(api, chip, worker.coord);
        }
    }
    hold_eth_ends(api, pumps);
}
void npf_pipe_bench(TtSimApi &api, const EthPorts &ports, const EthGrid &grid, uint32_t layers, bool tail,
                    uint32_t pass_rows, uint32_t passes, const NpfLayerWeights &weights = {},
                    const NpfTableSource *tables = nullptr, uint32_t prompts = 2u,
                    const NpfSchedule *schedule = nullptr, bool posted = false, const NpfPipeSplit &split = {},
                    NpfPipeLeft *left_out = nullptr, const NpfReplayed *sessions = nullptr) {
    constexpr uint32_t module_chips = TT_DSV41_ENGRAM_LOOKUPS / TT_NPF_TABLE_LOOKUPS;
    constexpr uint32_t engram_layers[TT_DSV41_ENGRAM_MODULES] = TT_DSV41_ENGRAM_LAYERS;
    if (layers < 2u || layers > npf_pipe_max_layers) {
        throw std::runtime_error("npf pipe: 2 to " + std::to_string(npf_pipe_max_layers) + " layers");
    }
    const uint32_t encoders = layers;
    layers += tail ? 1u : 0u;
    // Module 0's table chips before layer 0, and before them module 1's where the pipeline reaches its layer.
    const bool far = layers > engram_layers[1];
    const uint32_t table_chips = (far ? 2u : 1u) * module_chips, units = table_chips + layers;
    std::vector<uint32_t> sources;
    for (uint32_t l = 0; split.scan_chip != 0u && l < encoders; ++l) {
        if (npf_layer_is_source(l)) {
            sources.push_back(table_chips + l);
        }
    }
    const NpfPipePath path =
        sources.empty() ? NpfPipePath{npf_pipe_chips(grid, units), {}} : npf_pipe_path(ports, grid, units, sources);
    const std::vector<size_t> &chips = path.chips;
    // Hop h's link is unit h's to unit h + 1: a table chip's records, or a layer's rows, with entries to a reuse
    // layer and with module 1's records to its layer's chip. Module 1's records pass module 0's chips by the
    // hops' other links.
    std::vector<NpfLinkEnd> outs, ins, carry_outs, carry_ins;
    const TtPumpConfig held{};
    const auto link = [&](uint32_t hop, uint32_t lane, uint32_t entries, bool added, uint32_t record,
                          std::vector<NpfLinkEnd> &from_ends, std::vector<NpfLinkEnd> &to_ends) {
        const uint32_t nonce = ep32_nonce();
        const EthEnd from{chips[hop], eth_lane_channels(ports, chips[hop], chips[hop + 1u])[lane]};
        // A pass's segment table goes down the path's first links from the first chip, and the last table
        // chip's sender embeds the rows it sends layer 0's chip.
        const bool header = lane == 0u, embeds = header && hop + 1u == table_chips;
        from_ends.push_back({ports, from, nonce, entries, added, record, header, embeds});
        to_ends.push_back({ports,
                           {chips[hop + 1u], ports[chips[hop]][from.channel].remote_channel},
                           nonce,
                           entries,
                           added,
                           record,
                           header,
                           embeds});
        for (const EthEnd &end : {from_ends.back().end, to_ends.back().end}) {
            load_erisc1(api, end, erisc_pump_program, uint32_t(sizeof(erisc_pump_program)), &held, sizeof(held));
        }
    };
    for (uint32_t hop = 0; hop + 1u < units; ++hop) {
        if (hop < table_chips) {
            link(hop, 0u, 0u, false, hop + 1u == table_chips ? TT_NPF_LINK_RECORD_WITH : TT_NPF_LINK_RECORD_ALONE, outs,
                 ins);
            if (far && hop >= module_chips) {
                link(hop, 1u, 0u, false, TT_NPF_LINK_RECORD_ALONE, carry_outs, carry_ins);
            }
            continue;
        }
        const uint32_t l = hop - table_chips, entries = l + 1u < encoders && npf_layer_is_reuse(l + 1u) ? 2u : 0u;
        link(hop, 0u, entries, npf_layer_takes_engram(l + 1u),
             far && l + 1u < engram_layers[1] ? TT_NPF_LINK_RECORD_WITH : TT_NPF_LINK_RECORD_NONE, outs, ins);
    }
    // A source's two links with its scan chip, the pair's lanes: its operands out by the first, its selections
    // back by the second. scan_ends[i] is source i's ends of them and then its scan chip's.
    std::vector<std::array<NpfLinkEnd, 4>> scan_ends;
    for (size_t i = 0; i < sources.size(); ++i) {
        const size_t source = chips[sources[i]], chip = path.scan[i];
        const EthEnd out{source, eth_lane_channels(ports, source, chip)[0]};
        const EthEnd back{chip, eth_lane_channels(ports, chip, source)[1]};
        const NpfLinkEnd operands{
            ports, out, ep32_nonce(), 2u, false, TT_NPF_LINK_RECORD_NONE, true, false, TT_NPF_LINK_SCAN_OPERANDS};
        const NpfLinkEnd selections{
            ports, back, ep32_nonce(), 0u, false, TT_NPF_LINK_RECORD_NONE, false, false, TT_NPF_LINK_SCAN_SELECTIONS};
        NpfLinkEnd landed = operands, taken = selections;
        landed.end = {chip, ports[source][out.channel].remote_channel};
        taken.end = {source, ports[chip][back.channel].remote_channel};
        scan_ends.push_back({operands, taken, landed, selections});
        for (const NpfLinkEnd &end : scan_ends.back()) {
            load_erisc1(api, end.end, erisc_pump_program, uint32_t(sizeof(erisc_pump_program)), &held, sizeof(held));
        }
    }
    // The benches in the order they load: the path's units, and each scan chip after the last source it serves, so
    // that it starts before them.
    std::vector<uint32_t> order;
    for (uint32_t unit = 0; unit < units; ++unit) {
        order.push_back(unit);
        for (size_t i = 0; i < sources.size(); ++i) {
            const bool last = std::ranges::count(path.scan.begin() + i + 1, path.scan.end(), path.scan[i]) == 0;
            if (sources[i] == unit && last) {
                order.push_back(units + uint32_t(i));
            }
        }
    }
    // The last pass's rows' records as a module's chain leaves them.
    const NpfParts parts = npf_bench_schedule(schedule, pass_rows, passes, prompts);
    const NpfTableSource table_source = tables ? *tables : npf_table_bench_source(pass_rows / prompts);
    const Dsv41EngramLayout engram = dsv41_engram_layout();
    std::vector<uint8_t> records[TT_DSV41_ENGRAM_MODULES];
    for (uint32_t module = 0; module < (far ? 2u : 1u); ++module) {
        std::vector<uint8_t> &of = records[module];
        of.resize(size_t(pass_rows) * TT_NPF_ENGRAM_RECORD_BYTES);
        host_parallel(pass_rows, [&](size_t row) {
            const std::vector<uint8_t> record = npf_table_record_expected(
                table_source, engram, module, TT_DSV41_ENGRAM_LOOKUPS,
                npf_table_bench_ids(table_source, parts, (passes - 1u) % npf_parts_rounds(parts), uint32_t(row)));
            std::memcpy(of.data() + row * record.size(), record.data(), record.size());
        });
    }
    std::vector<std::function<void()>> starts;
    std::vector<double> steady_us(layers);
    // The passes that have left the cache layer, the pipeline's last chip, by its compress tile's answers at its
    // plan tile.
    std::function<bool(uint32_t)> left;
    if (left_out && tail && posted) {
        left_out->began = std::chrono::steady_clock::now();
        left = [&, began = left_out->began](uint32_t posts) {
            const uint32_t at =
                npf_plan_place().done + npf_plan_stage_answer(TT_NPF_STAGE_COMPRESS, 0u) * uint32_t(sizeof(TtNpfGo));
            const TtNpfGo answered =
                npf_poll_answer(api, chips[units - 1u], chip_workers(api, chips[units - 1u]).at(0).coord, at);
            const double now = std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count();
            left_out->at.resize(std::max(left_out->at.size(), size_t(answered.pass)), now);
            left_out->loaded = posts < passes ? answered.pass : left_out->loaded;
            return answered.pass >= passes;
        };
    }
    // A session store's tables go to the layers' chips and to each scan chip's sets, and a place changes streams
    // once the passes of the one before have left the cache layer.
    NpfPostSessions post{sessions, {}, left_out, split.tables_ahead};
    if (sessions && !left) {
        throw std::runtime_error("npf pipe: a session store's passes are posted to a pipeline with its cache layer");
    }
    if (split.live && (!sessions || split.tables_ahead)) {
        throw std::runtime_error("npf pipe: a live run's passes are a session store's, its tables posted with them");
    }
    if (split.live) {
        left_out->chips.assign(chips.begin(), chips.begin() + units - 1u);
        left_out->sent.resize(units - 1u);
        for (std::vector<double> &of : left_out->sent) {
            of.reserve(passes);
        }
    }
    if (split.host.lines != 0u && (sessions || !posted || split.host.way >= npf_host_ways)) {
        throw std::runtime_error("npf pipe: the host's lines go with posted passes and no session store, by a way "
                                 "there is");
    }
    // A source's group is its own number, the cache layer's the one after the sources'.
    uint32_t groups = 0;
    for (uint32_t unit = table_chips; unit < units; ++unit) {
        const uint32_t layer = unit - table_chips;
        const bool caches = tail && unit + 1u == units, source = !caches && npf_layer_is_source(layer);
        groups += source ? 1u : 0u;
        const bool reuses = !caches && npf_layer_is_reuse(layer);
        const uint32_t group = caches ? groups : source || reuses ? groups - 1u : npf_no_group;
        post.tabled.push_back({chips[unit], 0u, false, caches ? 1u : 2u, group, caches || source, !caches});
    }
    for (size_t i = 0; i < path.scan.size(); ++i) {
        const bool second = std::ranges::count(path.scan.begin(), path.scan.begin() + ptrdiff_t(i), path.scan[i]) != 0;
        post.tabled.push_back({path.scan[i], second ? npf_scan_set_shift : 0u, true, 2u, uint32_t(i)});
    }
    std::vector<std::pair<size_t, uint32_t>> planners;
    const std::function<void(size_t)> run = [&](size_t step) {
        const uint32_t unit = order[step];
        NpfLayerEnds ends;
        ends.starts = &starts;
        ends.schedule = schedule;
        ends.posted = posted;
        ends.planners = &planners;
        ends.sessions = sessions;
        if (posted) {
            ends.started = [&] {
                try {
                    const std::vector<size_t> layer_chips(chips.begin() + table_chips, chips.end());
                    if (split.live) {
                        npf_live_post(api, chips[0], post, *left_out, left, split.host, layer_chips, *split.live);
                        if (split.live->live.early()) {
                            throw NpfLiveStopped{};
                        }
                        return;
                    }
                    npf_table_post(api, chips[0], table_source, parts, left, sessions ? &post : nullptr, left_out,
                                   split.host, layer_chips);
                    if (post.spills != 0u) {
                        std::printf(
                            "npf store, the host's part while the passes ran: %llu streams read off the chips "
                            "(%.1f MB each, %.0f MB/s over its jobs), %llu restores written back (%.1f MB "
                            "each, %.0f MB/s), %zu streams kept at the end\n",
                            (unsigned long long)post.spills, double(post.spilled_bytes) / 1e6 / double(post.spills),
                            double(post.spilled_bytes) / 1e6 / post.spill_seconds, (unsigned long long)post.restores,
                            post.restores ? double(post.restored_bytes) / 1e6 / double(post.restores) : 0.0,
                            post.restores ? double(post.restored_bytes) / 1e6 / post.restore_seconds : 0.0,
                            post.spilled.size());
                    }
                } catch (const NpfUnanswered &) {
                    throw;
                } catch (const std::runtime_error &e) {
                    std::vector<size_t> all = chips;
                    all.insert(all.end(), path.scan.begin(), path.scan.end());
                    std::string text = e.what() + npf_pipe_answers(api, planners, all, pass_rows);
                    // Whether the pipeline goes on without the host: a chip the host has lost may still run.
                    if (left) {
                        const size_t then = left_out->at.size();
                        std::this_thread::sleep_for(std::chrono::seconds(10));
                        try {
                            (void)left(passes);
                            text += "; 10 s on " + std::to_string(left_out->at.size()) +
                                    " passes have left the cache layer (" + std::to_string(then) + " before)";
                        } catch (const NpfUnanswered &) {
                            text += "; 10 s on the cache layer's chip does not answer";
                        }
                    }
                    throw std::runtime_error(text);
                }
            };
        }
        if (step + 1u < order.size()) {
            ends.after = [&run, step] { run(step + 1u); };
        }
        // A scan chip, for the sources that share it.
        if (unit >= units) {
            std::vector<NpfScanSet> sets;
            for (size_t i = 0; i < sources.size(); ++i) {
                if (path.scan[i] == path.scan[unit - units]) {
                    sets.push_back({&scan_ends[i][2], &scan_ends[i][3]});
                }
            }
            npf_scan_chip_bench(api, path.scan[unit - units], pass_rows, passes, split.scan_chip, prompts, sets, ends);
            return;
        }
        ends.lander = unit ? &ins[unit - 1u] : nullptr;
        ends.sender = unit + 1u < units ? &outs[unit] : nullptr;
        ends.carry_lander =
            far && unit > module_chips && unit <= table_chips ? &carry_ins[unit - 1u - module_chips] : nullptr;
        ends.tables = tables;
        if (unit < table_chips) {
            ends.carry_sender = far && unit >= module_chips ? &carry_outs[unit - module_chips] : nullptr;
            (void)npf_table_chip_bench(api, chips[unit], far && unit < module_chips ? 1u : 0u,
                                       unit % module_chips * TT_NPF_TABLE_LOOKUPS, pass_rows, passes, prompts, ends);
            return;
        }
        const uint32_t l = unit - table_chips;
        const bool source = npf_layer_is_source(l), selected = source || npf_layer_is_reuse(l);
        if (weights) {
            weights(l == encoders ? npf_pipe_max_layers : l, ends);
        }
        // A stage's tiles each take whole units of a pass's rows.
        const uint32_t most = pass_rows / TT_NPF_UNIT_ROWS, dense = std::min(8u, most);
        if (l == encoders) {
            steady_us[l] = npf_cache_layer_bench(api, chips[unit], pass_rows, passes, dense, 4u, prompts, ends);
            return;
        }
        // A chip's tiles by its layer's kind: a reuse layer's and a source's core gather whole lists, a source's
        // scan tiles take what its sites give up, and Engram's add for the layer after takes two chains of wkv
        // tiles, 8 tiles each where a pass has the units, and a site's tiles again. A source whose scan is on
        // another chip keeps its sites and gives its q stage the tiles.
        ends.wkv_lanes = npf_wkv_lanes;
        ends.wkv = ends.sender && ends.sender->added ? std::min(split.wkv, most) * ends.wkv_lanes : 0u;
        ends.wkv_chain = std::min(split.wkv_chain, most);
        ends.records = ends.wkv ? &records[l + 1u == engram_layers[1] ? 1u : 0u] : nullptr;
        const auto scanned = std::ranges::find(sources, unit);
        if (scanned != sources.end()) {
            ends.scan_out = &scan_ends[scanned - sources.begin()][0];
            ends.scan_in = &scan_ends[scanned - sources.begin()][1];
        }
        const uint32_t sites = (source && !ends.scan_out) || (selected && ends.wkv) ? 6u : 8u;
        const uint32_t core = std::min(source ? split.source_core : selected ? 16u : 8u, most);
        const uint32_t q = std::min(ends.scan_out ? split.source_q : 8u, most);
        steady_us[l] = npf_layer_bench(api, chips[unit], pass_rows, passes, sites, 2u, {q, core, dense, dense}, 4u,
                                       selected, prompts, source,
                                       !source         ? 0u
                                       : ends.scan_out ? 2u
                                                       : split.scan,
                                       ends);
    };
    if (sessions && post.ahead) {
        npf_lay_tables_ahead(api, post);
    }
    try {
        run(0u);
    } catch (const NpfLiveStopped &) {
        std::vector<EthEnd> pumps;
        const auto pumps_of = [&](const auto &links) {
            for (const NpfLinkEnd &each : links) {
                pumps.push_back(each.end);
            }
        };
        for (const std::vector<NpfLinkEnd> *links : {&outs, &ins, &carry_outs, &carry_ins}) {
            pumps_of(*links);
        }
        std::ranges::for_each(scan_ends, pumps_of);
        std::vector<size_t> all = chips;
        all.insert(all.end(), path.scan.begin(), path.scan.end());
        npf_pipe_hold(api, all, pumps);
        std::printf("npf pipe, %u table chips, %u layers%s on %u chips, a live run stopped by its host at pass %u of "
                    "its chips' %u: every posted pass has left the last chip, the chips' workers and the links' %zu "
                    "pumps are held, no row is checked\n",
                    table_chips, encoders, tail ? " and the cache layer" : "", units,
                    split.live->live.store.pass.number, passes, pumps.size());
        return;
    }
    // The layers' expert stages by their plans: a pass's rounds on average and at most, and the most chains; and
    // the last pass's reads of experts by DRAM channel, a chain a read.
    std::string packed, channels;
    for (const auto &[chip, planner] : planners) {
        uint32_t words[3];
        read_tile_bytes(api, chip, planner, npf_plan_place().cycles + TT_NPF_PLAN_PACKED_WORD * 4u, words,
                        sizeof(words));
        if (words[1] == 0u) {
            continue;
        }
        char text[64];
        std::snprintf(text, sizeof(text), " %zu: %.1f/%u/%u", chip, double(words[1]) / passes, words[0], words[2]);
        packed += text;
        channels += " " + std::to_string(chip) + ": " + npf_plan_channels(api, chip, planner, pass_rows);
    }
    std::printf("npf pipe, a pass's expert rounds by chip (average/most/most chains), of the plan's %u:%s\n",
                TT_NPF_PLAN_ROUNDS, packed.c_str());
    std::printf("npf pipe, the last pass's chains by chip (the least and the most of a DRAM channel's/the pass's/"
                "the most rows of an expert, of %u):%s\n",
                pass_rows, channels.c_str());
    if (left_out) {
        std::printf("npf pipe, %u table chips, %u layers%s on %u chips, %u posted passes of %u rows: every chip's "
                    "checked rows bit-exact; the tiles' 32-bit cycle counts wrap over a run this long, so the "
                    "chips' own lines are not its times\n",
                    table_chips, encoders, tail ? " and the cache layer" : "", units, passes, pass_rows);
        return;
    }
    const size_t slowest = std::ranges::max_element(steady_us) - steady_us.begin();
    std::printf(
        "npf pipe, %u table chips, %u layers%s on %u chips%s, %u passes of %u rows over a link a hop, every chip "
        "loaded before any starts: the last layer's passes after its first %.0f us each, %.0f rows/s out of the "
        "pipeline over this run, which the passes waiting between chips at its start feed; the most a layer's "
        "%.0f us (layer %zu), %.0f rows/s sustained; every chip's checked rows bit-exact\n",
        table_chips, encoders, tail ? " and the cache layer" : "", units,
        sources.empty() ? "" : " and the sources' scans on chips beside theirs", passes, pass_rows, steady_us.back(),
        pass_rows / steady_us.back() * 1e6, steady_us[slowest], slowest, pass_rows / steady_us[slowest] * 1e6);
}

// The pipeline at AgentX's shape: `users` prompts go on together, an equal share of each pass of `pass_rows` rows,
// from their starts to `context` tokens and `tail` more, the host posting each pass while the chips run. The rate
// is that of the last passes to leave the cache layer while every chip still has passes waiting, their rows at
// nearly the context's entries; the checked rows are the last pass's, as a pipeline's.
void npf_agentx_bench(TtSimApi &api, const EthPorts &ports, const EthGrid &grid, uint32_t users, uint32_t context,
                      uint32_t tail, uint32_t pass_rows, const NpfPostHost &host, const NpfLayerWeights &weights = {}) {
    constexpr uint32_t window = 32u;
    const uint32_t share = users ? pass_rows / users : 0u, length = context + tail;
    if (share == 0u || pass_rows % users || length % share || tail < 2u * share) {
        throw std::runtime_error("npf agentx: users' equal shares of a pass, whole passes to the context's end and "
                                 "two or more over the tail");
    }
    const uint32_t passes = length / share, over = tail / share;
    const NpfSchedule schedule = npf_equal_schedule(users, share, passes);
    const NpfTableSource source = npf_table_bench_source(share);
    NpfPipeLeft left;
    NpfPipeSplit split;
    split.host = host;
    npf_pipe_bench(api, ports, grid, npf_pipe_max_layers, true, pass_rows, passes, weights, &source, users, &schedule,
                   true, split, &left);
    if (left.loaded <= 3u * window) {
        throw std::runtime_error("npf agentx: " + std::to_string(left.loaded) +
                                 " passes left the pipeline while passes still came in, too few to time");
    }
    // The rows a second of the `count` passes that left after pass `first`.
    const auto rate = [&](uint32_t first, uint32_t count) {
        return double(count) * pass_rows / (left.at.at(first + count) - left.at.at(first));
    };
    const uint32_t steady = left.loaded - 1u - window;
    std::printf("npf agentx, %u users to a %u-token context and %u more, %u passes of %u rows (%u a user), by the "
                "host's times of the passes leaving the cache layer: %.0f rows/s over the last %u passes to leave "
                "while passes still came in (every chip loaded), their rows at contexts of %u to %u tokens; %.0f "
                "rows/s over %u passes early on, at %u to %u tokens; %.0f over the tail's last %u passes, which "
                "leave an emptying pipeline; the host's accesses of each layer chip's DRAM a pass: %u, by way %u; its "
                "gaps: %u ms after every %u passes\n",
                users, context, tail, passes, pass_rows, share, rate(steady, window), window, (steady + 1u) * share,
                (steady + window + 1u) * share, rate(2u * window, window), window, (2u * window + 1u) * share,
                (3u * window + 1u) * share, rate(passes - over, over - 1u), over - 1u, host.lines, host.way,
                host.gap_ms, host.gap_every);
}

// A composer's passes of `pass_rows` rows over prompts of `lengths` tokens, prompt i there from pass `arrivals[i]`:
// a pass is its unfinished prompts' equal shares in whole `grain`s of rows, in their order, and what that leaves
// goes to the first of them with rows left.
static NpfSchedule npf_composed_schedule(const std::vector<uint32_t> &lengths, const std::vector<uint32_t> &arrivals,
                                         uint32_t pass_rows, uint32_t grain) {
    NpfSchedule schedule;
    std::vector<uint32_t> done(lengths.size());
    while (done != lengths) {
        const uint32_t pass = uint32_t(schedule.size());
        std::vector<uint32_t> active, take(lengths.size());
        for (uint32_t i = 0; i < lengths.size(); ++i) {
            if (arrivals.at(i) <= pass && done[i] < lengths[i]) {
                active.push_back(i);
            }
        }
        const uint32_t share = active.empty() ? 0u : pass_rows / uint32_t(active.size()) / grain * grain;
        uint32_t left = pass_rows;
        for (uint32_t at = 0; at < 2u * active.size(); ++at) {
            const uint32_t i = active[at % active.size()];
            const uint32_t more = std::min(at < active.size() ? share : left, lengths[i] - done[i] - take[i]);
            take[i] += more;
            left -= more;
        }
        if (left != 0u) {
            throw std::runtime_error("npf compose: pass " + std::to_string(pass) + "'s prompts leave " +
                                     std::to_string(left) + " rows of it");
        }
        std::vector<NpfScheduleSegment> &segments = schedule.emplace_back();
        for (uint32_t i : active) {
            if (take[i] != 0u) {
                segments.push_back({i, take[i], done[i]});
            }
            done[i] += take[i];
        }
    }
    return schedule;
}

// A pipeline's prompts' caches under several compositions of its passes: the first `layers` layers and the cache
// layer over four prompts of 1,536 tokens. The reference is two passes of 3,072 rows in equal shares, which no
// store's place holds twice. Against it: equal shares in six passes of 1,024 rows, the host's writes before the
// chips start; and 512-row passes as a composer lays them (the prompts come at different passes, go on at different
// rates and end at different ones) which the host posts one at a time while the chips run, more passes than a chip
// has places for their segments. Each run has the prompts in other places than the one before. A row's results
// depend only on its prompt's rows before it, so a prompt's caches on every chip are the same bytes under all: each
// layer's window ring, a source's and a reuse layer's main KV entries, a source's index K and compressor state, and
// the cache layer's entries and index K. Every run's checked rows go against the proxies as a pipeline's do, but
// those are the last pass's: the caches are the check of the passes before it.
// With `repeats` the runs after the reference are that many of its own composition again, and a prompt's caches
// that differ are traced: the first stage of the first chip whose records of the prompts' first rows differ.
void npf_compose_bench(TtSimApi &api, const EthPorts &ports, const EthGrid &grid, uint32_t layers, uint32_t repeats) {
    constexpr uint32_t prompts = 4u, tokens = 1536u;
    const NpfSchedule composed = npf_composed_schedule(std::vector<uint32_t>(prompts, tokens), {0u, 0u, 2u, 5u}, 512u,
                                                       TT_DSV41_INDEX_CHUNK_KEYS);
    struct NpfComposeRun {
        const char *name;
        uint32_t pass_rows, passes;
        const NpfSchedule *schedule;
    };
    const NpfComposeRun reference{"2 passes of 3,072 rows in equal shares", 3072u, 2u, nullptr};
    std::vector<NpfComposeRun> runs(1u + repeats, reference);
    if (repeats == 0u) {
        runs.push_back({"6 passes of 1,024 rows in equal shares", 1024u, 6u, nullptr});
        runs.push_back({"a composer's posted passes of 512 rows", 512u, uint32_t(composed.size()), &composed});
    }
    const NpfTableSource source = npf_table_bench_source(tokens);
    // A layer's prompts' caches, the cache layer's last, and its probed rows' records by stage. Run k has prompt p
    // in place (p + k) % prompts; the runs after the first take the attention's weights the first drew, whose sinks
    // the bench draws from its checked rows.
    struct NpfComposed {
        std::vector<std::vector<std::vector<uint8_t>>> caches;
        std::vector<std::vector<NpfProbe>> probes;
    };
    std::vector<NpfAttnWeights> drawn(layers);
    const auto place_of = [&](size_t k, uint32_t prompt) { return uint32_t((prompt + k) % prompts); };
    const auto run = [&](size_t k) {
        NpfTableSource placed = source;
        placed.token = [&, k](uint32_t place, uint32_t position) {
            return source.token(uint32_t((place + prompts - k % prompts) % prompts), position);
        };
        NpfComposed out{std::vector<std::vector<std::vector<uint8_t>>>(layers + 1u),
                        std::vector<std::vector<NpfProbe>>(layers)};
        npf_pipe_bench(
            api, ports, grid, layers, true, runs[k].pass_rows, runs[k].passes,
            [&](uint32_t layer, NpfLayerEnds &ends) {
                ends.caches_out = &out.caches[std::min(layer, layers)];
                if (layer >= layers) {
                    return;
                }
                ends.probes_out = &out.probes[layer];
                ends.attention_out = k ? nullptr : &drawn[layer];
                ends.attention = k ? &drawn[layer] : nullptr;
            },
            &placed, prompts, runs[k].schedule, runs[k].schedule != nullptr);
        return out;
    };
    // Where run k's probed rows first differ from the reference's: a layer's stage, a prompt and its position.
    const auto traced = [&](const NpfComposed &a, const NpfComposed &b, size_t k) {
        for (uint32_t at = 0; at < layers * prompts * npf_probe_rows; ++at) {
            const uint32_t layer = at / (prompts * npf_probe_rows), prompt = at / npf_probe_rows % prompts;
            const uint32_t position = at % npf_probe_rows;
            for (size_t s = 0; s < std::min(a.probes[layer].size(), b.probes[layer].size()); ++s) {
                const std::vector<uint8_t> &x = a.probes[layer][s].rows, &y = b.probes[layer][s].rows;
                const size_t bytes = x.size() / (prompts * npf_probe_rows);
                const size_t of_a = (prompt * npf_probe_rows + position) * bytes;
                const size_t of_b = (place_of(k, prompt) * npf_probe_rows + position) * bytes;
                if (x.size() == y.size() && std::memcmp(x.data() + of_a, y.data() + of_b, bytes) != 0) {
                    return std::string(" [first at layer ") + std::to_string(layer) + "'s " + a.probes[layer][s].stage +
                           " of prompt " + std::to_string(prompt) + "'s position " + std::to_string(position) + "]";
                }
            }
        }
        return std::string(" [the probed rows the same]");
    };
    const NpfComposed first = run(0u);
    std::string differs;
    size_t bytes = 0;
    for (size_t k = 1; k < runs.size(); ++k) {
        const NpfComposed other = run(k);
        const size_t before = differs.size();
        for (uint32_t at = 0; at < (layers + 1u) * prompts; ++at) {
            const uint32_t layer = at / prompts, prompt = at % prompts;
            const std::vector<uint8_t> &a = first.caches[layer].at(prompt),
                                       &b = other.caches[layer].at(place_of(k, prompt));
            bytes += a.size();
            // Another prompt's caches in the same places are other bytes.
            const bool moved = place_of(k, prompt) != prompt;
            if (!a.empty() && a == b && (!moved || a != other.caches[layer].at(prompt))) {
                continue;
            }
            size_t from = a.size(), count = 0;
            for (size_t i = 0; i < std::min(a.size(), b.size()); ++i) {
                from = a[i] != b[i] && from == a.size() ? i : from;
                count += a[i] != b[i];
            }
            differs += " run " + std::to_string(k) + ", " + runs[k].name + ", layer " + std::to_string(layer) +
                       "'s prompt " + std::to_string(prompt) + " (" + std::to_string(count) + " of " +
                       std::to_string(a.size()) + " bytes, from byte " + std::to_string(from) + ");";
        }
        if (differs.size() != before && runs[k].passes == 2u) {
            differs += traced(first, other, k);
        }
    }
    if (!differs.empty()) {
        throw std::runtime_error("npf compose: a prompt's caches differ from those of " + std::string(runs[0].name) +
                                 ", or are another prompt's, at" + differs);
    }
    std::printf("npf compose, %u layers and the cache layer, %u prompts of %u tokens: %s against", layers, prompts,
                tokens, runs[0].name);
    for (size_t k = 1; k < runs.size(); ++k) {
        std::printf("%s %s", k == 1u ? "" : ",", runs[k].name);
    }
    std::printf(" (the composer's %zu passes: prompts from passes 0, 0, 2 and 5, segments of 128 to 512 rows), every "
                "prompt's caches on every chip the same %zu bytes, bit-exact\n",
                composed.size(), bytes);
}

// A pipeline's prompts' caches under two compositions of `passes` passes of 2,048 rows, more passes than its chips
// hold between them: four prompts in equal shares of every pass, then the same prompts one after another. Once the
// first passes have left, every chip has passes waiting and each stage runs as far ahead of the stage it feeds as
// the plan lets it. A store that a later pass is written to before the earlier pass's last reader is done then
// gives a row another pass's bytes, which no chip's own check sees (they are the last pass's) and which shows here
// as a prompt's caches that differ. With `gap_ms` the second composition's passes come four at a time with that
// long between: the chips run out of passes and take them up again, as between a server's requests.
void npf_compose_long_bench(TtSimApi &api, const EthPorts &ports, const EthGrid &grid, uint32_t layers, uint32_t passes,
                            uint32_t gap_ms) {
    constexpr uint32_t prompts = 4u, pass_rows = 2048u;
    const uint32_t tokens = passes / prompts * pass_rows;
    if (passes < 2u * TT_NPF_KEPT_PLACES || passes % prompts) {
        throw std::runtime_error("npf compose: " + std::to_string(2u * TT_NPF_KEPT_PLACES) +
                                 " passes or more, a whole count a prompt");
    }
    const std::vector<uint32_t> lengths(prompts, tokens);
    std::vector<uint32_t> after;
    for (uint32_t i = 0; i < prompts; ++i) {
        after.push_back(i * (passes / prompts));
    }
    const NpfSchedule schedules[2] = {
        npf_composed_schedule(lengths, std::vector<uint32_t>(prompts, 0u), pass_rows, TT_DSV41_INDEX_CHUNK_KEYS),
        npf_composed_schedule(lengths, after, pass_rows, TT_DSV41_INDEX_CHUNK_KEYS)};
    const NpfTableSource source = npf_table_bench_source(tokens);
    std::vector<NpfAttnWeights> drawn(layers);
    std::vector<std::vector<std::vector<uint8_t>>> caches[2];
    for (size_t k = 0; k < 2u; ++k) {
        caches[k].resize(layers + 1u);
        NpfPipeSplit split;
        split.host.gap_every = k && gap_ms ? 4u : 0u;
        split.host.gap_ms = gap_ms;
        NpfPipeLeft left;
        npf_pipe_bench(
            api, ports, grid, layers, true, pass_rows, passes,
            [&](uint32_t layer, NpfLayerEnds &ends) {
                ends.caches_out = &caches[k][std::min(layer, layers)];
                if (layer >= layers) {
                    return;
                }
                ends.attention_out = k ? nullptr : &drawn[layer];
                ends.attention = k ? &drawn[layer] : nullptr;
            },
            &source, prompts, &schedules[k], true, split, &left);
    }
    std::string differs;
    size_t bytes = 0;
    for (uint32_t at = 0; at < (layers + 1u) * prompts; ++at) {
        const uint32_t layer = at / prompts, prompt = at % prompts;
        const std::vector<uint8_t> &a = caches[0][layer].at(prompt), &b = caches[1][layer].at(prompt);
        bytes += a.size();
        if (!a.empty() && a == b) {
            continue;
        }
        const size_t from = size_t(std::ranges::mismatch(a, b).in1 - a.begin());
        differs += " layer " + std::to_string(layer) + "'s prompt " + std::to_string(prompt) + " (from byte " +
                   std::to_string(from) + " of " + std::to_string(a.size()) + ");";
    }
    if (!differs.empty()) {
        throw std::runtime_error("npf compose: a prompt's caches after " + std::to_string(passes) +
                                 " passes in equal shares are not those after the prompts one after another, at" +
                                 differs.substr(0, 1500));
    }
    std::printf("npf compose, %u layers and the cache layer, %u prompts of %u tokens in %u posted passes of %u rows: "
                "in equal shares of every pass against one after another%s, every prompt's caches on every chip the "
                "same %zu bytes, bit-exact\n",
                layers, prompts, tokens, passes, pass_rows,
                gap_ms ? (", these four passes at a time with " + std::to_string(gap_ms) + " ms between").c_str() : "",
                bytes);
}

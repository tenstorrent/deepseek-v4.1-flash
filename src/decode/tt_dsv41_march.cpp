// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// The row march: a decode step's row through the 40 layers, the
// final norm and the head in the device's arithmetic, on the release's weights from the share files and a user's
// state in the device's bytes (tt_dsv41_state.cpp), against the reference's dump of the same step under the
// device's cache formats. Host only. One layer function, marched two ways: alone, each layer from the dump's inputs
// and each component past a hand-off from the dump's row (what a component costs on the reference's inputs); and
// chained from the step's token's embedding row on its own outputs, the proxy's token. Like the row function it
// computes nothing itself: each step is the proxy the device benches match bit for bit. Included by tt_backend.cpp
// after the share files' readers.

namespace {

// The row check's limits (dsv41_row_test's), relative RMS, by what a boundary's values passed through.
constexpr double march_exact = 2e-4; // The sites' F32 arithmetic.
// A layer's streams out: an alarm for a misplaced value (order 1), not a quality bound. 0.0200% was fitted to one
// state (0.0199% at its largest layer); another state's layer 14 gives 0.0213%. BF16's own rounding of a record is
// 0.16%.
constexpr double march_streams_out = 3e-4;
constexpr double march_one_pack = 2.5e-2; // A BFP8 row into BFP8 columns.
constexpr double march_two_packs = 4e-2;
constexpr double march_logits = 2e-2;
constexpr double march_keys = 1e-2;
constexpr double march_index_w = 3e-2;
constexpr double march_index_q = 0.3;
// The core's o on the reference's q and selections: a few times what it costs against the plain sums on random rows
// (dsv41_march_test). The scan's scores carry the row's BFP4 index q, and take its limit.
constexpr double march_core = 4e-2;
constexpr double march_scores = march_index_q;
// A norm's output: the reference records it in BF16 and the device holds x w and the norm's scale apart, their
// product F32 here. A few times BF16's rounding, 0.16%.
constexpr double march_record = 5e-3;
// A boundary behind an activation the reference rounds to the release's FP8 and the device packs to BFP8 is the two
// roundings apart, which no random row against exact sums holds: isolated on the shared hidden (the line on the
// reference's FP8 x keeps the row check's limit), read by the same pattern on the others. These are not the row
// test's: twice the largest median of the class's lines over the 40 layers of one state's step against
// decode-R2d. One such activation behind (q_norm's output, kv, the attention's y,
// the routed and shared hidden: 3.20%), and a second or the window entry's grid after it (q, the window entry, the
// routed and shared outputs, the FFN's y: 4.17%).
constexpr double march_one_fp8 = 6.4e-2;
constexpr double march_two_fp8 = 8.3e-2;
constexpr double march_half_limits[attn_lines] = {
    march_one_fp8,   march_one_fp8, march_two_fp8, march_one_pack, march_one_pack, march_two_packs,
    march_two_packs, march_index_w, march_two_fp8, march_index_q,  march_one_pack, march_one_fp8,
};

// A boundary of the march against the reference's record: its error, and its class's limit (0: a distance of the
// chain, which has none).
struct Dsv41MarchLine {
    std::string name;
    double limit;
    QuantError error;
};
using Dsv41MarchLines = std::vector<Dsv41MarchLine>;

void dsv41_march_add(Dsv41MarchLines &lines, const std::string &name, double limit, const std::vector<float> &want,
                     const std::vector<float> &got) {
    if (want.size() != got.size()) {
        throw std::runtime_error("dsv41 march: the reference's " + name + " holds " + std::to_string(want.size()) +
                                 " values, the device's " + std::to_string(got.size()));
    }
    lines.push_back({name, limit, {}});
    lines.back().error.add(want.data(), got.data(), got.size());
}

// A value on E4M3's grid, to nearest even: 3 mantissa bits from 2^-6 up, subnormals a 2^-9 apart, 448 the largest.
float dsv41_march_e4m3(float v) {
    const float a = std::min(std::fabs(v), 448.0f);
    int exponent;
    (void)std::frexp(a, &exponent);
    const float step = std::ldexp(1.0f, std::max(exponent - 1, -6) - 3);
    return std::copysign(std::nearbyint(a / step) * step, v);
}

// BF16 values as a release FP8 matmul takes its activation (inference/kernel.py's act_quant as the reference runs
// it, tools/dsv41_ref.py's act_qdq): each 32 values under the power of two that takes their largest to 448 at most,
// on E4M3's grid, back as BF16.
std::vector<uint16_t> dsv41_march_fp8(const std::vector<float> &x) {
    constexpr size_t block = 32;
    std::vector<uint16_t> out(x.size());
    for (size_t at = 0; at < x.size(); ++at) {
        const auto first = x.begin() + long(at - at % block);
        const float largest = std::fabs(
            *std::max_element(first, first + block, [](float a, float b) { return std::fabs(a) < std::fabs(b); }));
        int exponent;
        const float mantissa = std::frexp(std::max(largest, 1e-4f) * (1.0f / 448.0f), &exponent);
        const float scale = std::ldexp(1.0f, mantissa == 0.5f ? exponent - 1 : exponent);
        out[at] = fp32_to_bf16(dsv41_march_e4m3(x[at] / scale) * scale);
    }
    return out;
}

// A layer's weights from the share files under `shares`, as the row function takes them, with its heads' sinks, its
// job sections and its experts' strips.
struct Dsv41MarchWeights {
    Dsv41RowWeights w;
    std::vector<uint32_t> sinks;
    Dsv41Sections sections;
    Dsv41ChipStrips strips;
};

Dsv41MarchWeights dsv41_march_weights(const std::string &shares, uint32_t layer, uint32_t ratio, uint32_t hc_planes,
                                      Dsv41HcSquares hc_squares) {
    const Dsv41RowTables tables = dsv41_share_layer_tables(shares, layer);
    Dsv41MarchWeights m{{}, tables.sinks, dsv41_share_sections(shares, layer), dsv41_share_strips(shares, layer)};
    // The attention site's sets are read by the pass before the layer's, the FFN site's by its own.
    const uint32_t slots[row_sites] = {dsv41_dram_attention_slot(layer), layer};
    const uint32_t sites[row_sites] = {TT_DSV41_SITE_ATTENTION, TT_DSV41_SITE_FFN};
    for (uint32_t site = 0; site < row_sites; ++site) {
        m.w.hc_slots[site] = dsv41_share_hc_slots(shares, slots[site], sites[site]);
        m.w.params[site] = dsv41_share_site_params(shares, slots[site], sites[site]);
        m.w.norm[site] = tables.norms[site];
    }
    m.w.kv_norm = tables.kv_norm;
    m.w.q_norm = tables.q_norm;
    m.w.compress_ratio = ratio;
    if (ratio != 0u) {
        m.w.compress = dsv41_share_compress(shares, layer);
    }
    m.w.router = dsv41_share_router(shares, layer);
    m.w.bias = dsv41_share_router_bias(shares, layer);
    m.w.layer = layer;
    if (hc_planes != 0u) {
        m.w = dsv41_row_fpu_dots(std::move(m.w), hc_planes, hc_squares);
    }
    return m;
}

// Where a row's Reindex layers select: over every entry, as the step does; inside the candidate blocks the march
// chooses at its candidate source by the release's rule (dsv41_march_candidates), as a built restriction would; or
// inside the reference's own blocks (the entries its dump scored), which leaves our formats out of the blocks' choice.
enum class Dsv41MarchCandidates {
    none,
    own,
    reference
};

// The step's user: its state before the step, and by source what the step's layers so far added: the new entries'
// and index keys' bytes, and the row's last selection there; then its Reindex layers' rule (the release's two-level
// select, which the step does not build) and, under its own rule, the row's candidate blocks.
struct Dsv41MarchUser {
    Dsv41UserState state;
    uint32_t position;
    std::vector<std::vector<std::vector<uint8_t>>> entries, keys;
    std::vector<std::vector<uint32_t>> selected;
    Dsv41MarchCandidates rule;
    std::vector<bool> candidates;
    // The sites' hc_fn dots: 0 on the summers' SFPU, as built; else on the FPU, on that many of hc_fn's planes
    // (dsv41_row_fpu_dots), a row's sum of squares then in the order hc_squares.
    uint32_t hc_planes;
    Dsv41HcSquares hc_squares;
};

uint32_t dsv41_march_held(const Dsv41MarchUser &user, uint32_t source) {
    return uint32_t(user.state.entries[source].size() / TT_DSV41_KV_ENTRY_BYTES);
}

// A source's ratio from the entries its state holds of the positions before the step.
uint32_t dsv41_march_ratio(const Dsv41MarchUser &user, uint32_t source) {
    const uint32_t held = dsv41_march_held(user, source);
    for (const uint32_t ratio : {1u, 2u}) {
        if (held == user.position / ratio) {
            return ratio;
        }
    }
    throw std::runtime_error("dsv41 march: source " + std::to_string(source) + " holds " + std::to_string(held) +
                             " entries of " + std::to_string(user.position) + " positions");
}

// Entry or key e of a source: the state's, or the step's.
std::span<const uint8_t> dsv41_march_bytes(const std::vector<uint8_t> &held,
                                           const std::vector<std::vector<uint8_t>> &news, uint32_t each, uint32_t e) {
    const uint32_t count = uint32_t(held.size() / each);
    if (e >= count + news.size()) {
        throw std::runtime_error("dsv41 march: entry " + std::to_string(e) + " of a source of " +
                                 std::to_string(count + news.size()));
    }
    return e < count ? std::span<const uint8_t>(&held[size_t(e) * each], each)
                     : std::span<const uint8_t>(news[e - count]);
}

// The rows past the state's `held` of a cache record of the dump (`dims` values a row), as the device holds them:
// the step's own, packed by the state's packer.
std::vector<std::vector<uint8_t>> dsv41_march_news(const SafetensorsSet &dump, const std::string &name, uint32_t held,
                                                   uint32_t dims) {
    const SafetensorsTensor *record = dump.find(name);
    if (!record || record->rank != 2 || record->shape[0] < held) {
        throw std::runtime_error("dsv41 march: the dump has no " + name + " of the state's " + std::to_string(held) +
                                 " rows and the step's");
    }
    const std::vector<float> rows = dsv41_row_bf16(dump, name, {record->shape[0], dims});
    std::vector<std::vector<uint8_t>> news;
    for (uint64_t e = held; e < record->shape[0]; ++e) {
        news.push_back(dsv41_state_bfp4(
            std::vector<float>(rows.begin() + long(e * dims), rows.begin() + long((e + 1) * dims)), dims));
    }
    return news;
}

// A window row's 512 values as the window holds them: each chunk on its entry's grid.
std::vector<uint8_t> dsv41_march_window_entry(const std::vector<float> &row) {
    std::vector<uint8_t> entry(TT_DSV41_WINDOW_ENTRY_BYTES);
    for (uint32_t c = 0; c < TT_DSV41_ATTN_CHUNKS; ++c) {
        float y[16];
        std::copy_n(&row[c * 16u], 16u, y);
        dsv41_window_group(y, &entry[c], &entry[TT_DSV41_ATTN_CHUNKS + c * 16u]);
    }
    return entry;
}

// A row's q ([head][TT_DSV41_HEAD_DIM] BF16, its q_b jobs' columns) as its units take it: each head's chunks
// through the q pieces' BFP8.
Dsv41AttnRows dsv41_march_q(const uint16_t *q) {
    constexpr uint32_t chunks = TT_DSV41_ATTN_CHUNKS;
    Dsv41AttnRows rows(chunks * TT_DSV41_HEADS);
    for (uint32_t at = 0; at < TT_DSV41_HEADS * chunks; ++at) {
        const uint32_t h = at / chunks, c = at % chunks;
        uint8_t exponent, datums[16];
        dsv41_bfp8_pack16(q + at * 16u, &exponent, datums);
        for (uint32_t v = 0; v < 16u; ++v) {
            rows[c * TT_DSV41_HEADS + h][v] = src_from_bf16_proxy(dsv41_bfp8_value(exponent, datums[v]));
        }
    }
    return rows;
}

// What a row's unit 0 attends beside its selections: its tiles' sections and their masked runs.
struct Dsv41MarchSeen {
    std::vector<Dsv41AttnSection> sections;
    std::vector<std::array<uint32_t, 2>> runs;
};

// A backbone row's at `position`: its user's window (the positions before the row's) and the row's own entry on the
// append tile.
Dsv41MarchSeen dsv41_march_seen(const std::vector<uint8_t> &window, const std::vector<uint8_t> &entry,
                                uint32_t position) {
    Dsv41MarchSeen seen{{dsv41_attn_section(window, TT_DSV41_WINDOW_TILES),
                         dsv41_attn_section(dsv41_append_tile({&entry}), TT_DSV41_APPEND_TILES)},
                        dsv41_window_runs(position, position, 0u)};
    seen.runs.push_back(dsv41_append_run(0u));
    return seen;
}

// Unit `unit` of a row's core: unit 0 over what the row sees, every unit over its share of the row's selections.
template<typename Kv>
Dsv41AttnPartial dsv41_march_unit(uint32_t unit, const Dsv41AttnRows &q, uint32_t scale_bits,
                                  const Dsv41MarchSeen &seen, const std::vector<uint32_t> &selected, Kv kv) {
    const uint32_t count = uint32_t(selected.size());
    const uint32_t keys = dsv41_unit_keys(count, unit), first = dsv41_unit_first(unit);
    std::vector<Dsv41AttnSection> sections = unit ? std::vector<Dsv41AttnSection>{} : seen.sections;
    std::vector<std::array<uint32_t, 2>> runs = unit ? std::vector<std::array<uint32_t, 2>>{} : seen.runs;
    std::vector<Dsv41AttnSection> gathered = dsv41_selected_sections(selected, first, keys, kv);
    std::move(gathered.begin(), gathered.end(), std::back_inserter(sections));
    for (uint32_t t = 0; t * TT_MVMUL_TILE_DIM < keys; ++t) {
        const Dsv41Run run = dsv41_selected_run(count, first / TT_MVMUL_TILE_DIM + t);
        runs.push_back({run.lo, run.hi});
    }
    return dsv41_attn_unit_proxy(q, sections, runs, scale_bits);
}

// A row's attention core as its units and its mergers run it (dsv41_row_o_expected's order on a user's own bytes):
// the units with keys, then each head group's merge of their partials under the heads' `sinks` and the inverse RoPE
// of `position`'s row of kind `kind`. `kv`(e) is entry e of the row's main KV. The o as wo_a's jobs take it: [group]
// [TT_DSV41_WO_A_K_TILES * 16] BF16.
template<typename Kv>
std::vector<uint16_t> dsv41_march_core(const Dsv41AttnRows &q, uint32_t scale_bits, const Dsv41MarchSeen &seen,
                                       uint32_t kind, uint32_t position, const std::vector<uint32_t> &selected,
                                       const std::vector<uint32_t> &sinks, Kv kv) {
    constexpr uint32_t exps = TT_DSV41_Q_PIECE_EXPS, group_values = TT_DSV41_WO_A_K_TILES * 16u,
                       group_sinks = TT_DSV41_GROUP_HEADS * 16u;
    static_assert(TT_DSV41_MERGE_OUT_BYTES == TT_DSV41_Q_PIECE_BYTES && exps * 16u == group_values);
    std::vector<uint32_t> units = {0u};
    for (uint32_t unit = 1; unit < TT_DSV41_ROW_UNITS && dsv41_unit_keys(uint32_t(selected.size()), unit); ++unit) {
        units.push_back(unit);
    }
    std::vector<Dsv41AttnPartial> partials(units.size());
    host_parallel(units.size(),
                  [&](size_t u) { partials[u] = dsv41_march_unit(units[u], q, scale_bits, seen, selected, kv); });
    const std::vector<float> rope = dsv41_merge_rope(kind, position);
    std::vector<uint16_t> x(TT_DSV41_BLOCK_CHIPS * group_values);
    host_parallel(TT_DSV41_BLOCK_CHIPS, [&](size_t g) {
        std::vector<Dsv41MergePartial> group;
        for (const Dsv41AttnPartial &p : partials) {
            group.push_back(dsv41_merge_partial(p.output, uint32_t(g)));
        }
        const std::vector<uint32_t> t(sinks.begin() + long(g * group_sinks),
                                      sinks.begin() + long((g + 1) * group_sinks));
        const std::vector<uint8_t> piece = dsv41_merge_proxy(group, t, rope.data(), scale_bits);
        for (uint32_t at = 0; at < group_values; ++at) {
            x[g * group_values + at] = dsv41_bfp8_value(piece[at / 16u], piece[exps + at]);
        }
    });
    return x;
}

// That o as the reference lays its own ([group][head][TT_DSV41_HEAD_DIM]): dsv41_row_o's inverse.
std::vector<float> dsv41_march_o(const std::vector<uint16_t> &x) {
    constexpr uint32_t group = TT_DSV41_WO_A_K_TILES * 16u;
    std::vector<float> o(x.size());
    for (size_t at = 0; at < x.size(); ++at) {
        const size_t k = at % group;
        o[at - k + dsv41_job_column(TT_DSV41_SHARED_WO_A, uint32_t(k / 16u)) + k % 16u] = bf16_to_fp32(x[at]);
    }
    return o;
}

// Heads' o ([head][TT_DSV41_HEAD_DIM]) with each one's last 64 values rotated back by `rope` ([pair][cosine, sine]),
// as the release rotates the core's output before wo_a, in double.
std::vector<float> dsv41_march_unrotated(std::vector<float> o, const float *rope) {
    constexpr size_t first = TT_DSV41_HEAD_DIM - row_rope_values;
    for (size_t at = 0; at < o.size() / TT_DSV41_HEAD_DIM * row_rope_values; at += 2u) {
        float *value = &o[at / row_rope_values * TT_DSV41_HEAD_DIM + first + at % row_rope_values];
        const float *pair = rope + at % row_rope_values;
        const double a = value[0], b = value[1];
        value[0] = float(a * double(pair[0]) + b * double(pair[1]));
        value[1] = float(b * double(pair[0]) - a * double(pair[1]));
    }
    return o;
}

// A selection record of the dump as entries of its source: the reference counts them past the window's rows, and
// writes -1 for none.
std::vector<uint32_t> dsv41_march_selected(const SafetensorsSet &dump, const std::string &name) {
    std::vector<uint32_t> selected;
    for (const int32_t e : dsv41_row_as<int32_t>(dsv41_row_read(dump, name, st_i32, {1, TT_DSV41_SELECT_TOP}))) {
        if (e >= int32_t(TT_DSV41_WINDOW)) {
            selected.push_back(uint32_t(e) - TT_DSV41_WINDOW);
        }
    }
    return selected;
}

// A row's scan and select as a user's scanners and collects make them: the user's operands placed from the row's
// index q groups and weights (`a`'s; its other rows zero), every group of 64 of the source's `entries` keys
// (`key`(e), dsv41_state_key_bytes each) scored, an entry's score its own whatever the group it lies in, and the
// select's rule on their order keys, with `candidates` (a flag a block of march_block_entries entries) on the entries
// of its blocks alone. Each entry's score word (FP32 bits, under neither q_norm's nor x's scale) and the positions
// selected.
struct Dsv41MarchSelect {
    std::vector<uint32_t> words;
    std::vector<uint32_t> top;
};
constexpr uint32_t march_block_entries = 2u * TT_DSV41_INDEX_CHUNK_KEYS / TT_DSV41_SCAN_GROUP_BLOCKS;

template<typename Key>
Dsv41MarchSelect dsv41_march_select(const Dsv41RowQkv &a, uint32_t entries, Key key,
                                    const std::vector<bool> *candidates) {
    constexpr uint32_t rows = TT_DSV41_MIN_USER_ROWS, tiles = TT_DSV41_SHARED_TILES,
                       place_q = TT_DSV41_INDEX_Q_JOBS * tiles * 9u, chunk_keys = TT_DSV41_INDEX_CHUNK_KEYS,
                       group_keys = 2u * chunk_keys;
    if (entries < TT_DSV41_SELECT_TOP) {
        throw std::runtime_error("dsv41 march: a source of " + std::to_string(entries) + " entries, fewer than the " +
                                 std::to_string(TT_DSV41_SELECT_TOP) + " the select takes");
    }
    const uint32_t spans = dsv41_index_q_spans(rows), kept = dsv41_scan_kept_rows(spans);
    static const uint8_t none[TT_MVMUL_TILE_DIM / 2u] = {};
    const Dsv41ScanUser user = dsv41_scan_user_placed(
        rows,
        [&](uint32_t p, uint32_t c, uint32_t r, uint32_t t) {
            const uint8_t *group = a.index_q.data() + p * place_q + (c * tiles + t) * 9u;
            return r ? std::pair<uint8_t, const uint8_t *>{uint8_t(0), none}
                     : std::pair<uint8_t, const uint8_t *>{group[0], group + 1u};
        },
        [&](uint32_t h, uint32_t r) { return r ? 0.0f : std::bit_cast<float>(a.index_w[h]); });
    Dsv41MarchSelect s{std::vector<uint32_t>(entries), {}};
    host_parallel((entries + group_keys - 1u) / group_keys, [&](size_t g) {
        const uint32_t first = uint32_t(g) * group_keys, end = std::min(entries, first + group_keys);
        std::vector<uint8_t> chunks[2] = {std::vector<uint8_t>(TT_DSV41_INDEX_CHUNK_BYTES),
                                          std::vector<uint8_t>(TT_DSV41_INDEX_CHUNK_BYTES)};
        for (uint32_t e = first; e < end; ++e) {
            const std::span<const uint8_t> k = key(e);
            dsv41_index_key_into(chunks[(e - first) / chunk_keys], e % chunk_keys,
                                 std::vector<uint8_t>(k.begin(), k.end()));
        }
        chunks[0].insert(chunks[0].end(), chunks[1].begin(), chunks[1].end());
        const std::vector<uint32_t> words = dsv41_scan_group_expected(user, spans, chunks[0].data(), false);
        for (uint32_t e = first; e < end; ++e) {
            const uint32_t face = (e - first) / TT_MVMUL_TILE_DIM;
            s.words[e] = words[dsv41_scan_slot_row(kept, face * 8u) / 4u + e % TT_MVMUL_TILE_DIM];
        }
    });
    std::vector<Dsv41SelectEntry> all;
    for (uint32_t e = 0; e < entries; ++e) {
        if (!candidates || (*candidates)[e / march_block_entries]) {
            all.push_back({e, dsv41_order_key(s.words[e])});
        }
    }
    if (all.size() < TT_DSV41_SELECT_TOP) {
        throw std::runtime_error("dsv41 march: the candidate blocks hold " + std::to_string(all.size()) +
                                 " entries, fewer than the " + std::to_string(TT_DSV41_SELECT_TOP) +
                                 " the select takes");
    }
    s.top = dsv41_select_top(all);
    return s;
}

// A row's candidate blocks as the release chooses them at its candidate source (inference/model.py,
// select_candidate_blocks), from its entries' score words there: a block of march_block_entries entries scores its
// best entry's, the newest block is pinned, and the TT_DSV41_SELECT_BLOCKS best blocks are kept (the lower block
// first among equal scores, where the release leaves the order to its top-k). A flag a block.
std::vector<bool> dsv41_march_candidates(const std::vector<uint32_t> &words) {
    const size_t blocks = (words.size() + march_block_entries - 1u) / march_block_entries;
    std::vector<Dsv41SelectEntry> scored(blocks);
    for (size_t e = 0; e < words.size(); ++e) {
        Dsv41SelectEntry &block = scored[e / march_block_entries];
        block = {uint32_t(e / march_block_entries), std::max(block.second, dsv41_order_key(words[e]))};
    }
    scored.back().second = ~0u;
    std::sort(scored.begin(), scored.end(), [](const Dsv41SelectEntry &a, const Dsv41SelectEntry &b) {
        return a.second != b.second ? a.second > b.second : a.first < b.first;
    });
    std::vector<bool> kept(blocks, false);
    for (size_t i = 0; i < std::min<size_t>(blocks, TT_DSV41_SELECT_BLOCKS); ++i) {
        kept[scored[i].first] = true;
    }
    return kept;
}

// What a row's select stages under a rule for a shard's tau_s, from its entries' score words: chunk c of
// TT_DSV41_INDEX_CHUNK_KEYS entries lies on shard c % TT_DSV41_BLOCK_CHIPS, a shard's tau_s is the
// TT_DSV41_SELECT_CHIP_MAXIMA-th best of its keys to TT_DSV41_SELECT_KTH_BITS bits (every entry's with `largest` 0: the
// exact rule; else each chunk's `largest` best: the chunk kinds') and the row's tau the shards' least. The most a
// shard stages (its collect's region), the most a filter part of a shard on one scanner (its pairs of groups in turn),
// the row's count, and under a chunk kind's rule the most cells a shard's exact tau_s reads (dsv41_step_read_cells).
// Then what a scanner's segment of a long user sees: the most a shard stages within march_run_groups consecutive
// groups of it, and the most a filter part of those. Nothing when a shard holds fewer keys.
struct Dsv41MarchStaged {
    uint32_t shard, part, row, cells, run, run_part;
};
constexpr uint32_t march_run_groups = 16u;
static std::optional<Dsv41MarchStaged> dsv41_march_staged(const std::vector<uint32_t> &words, uint32_t largest) {
    constexpr uint32_t shards = TT_DSV41_BLOCK_CHIPS, chunk = TT_DSV41_INDEX_CHUNK_KEYS;
    constexpr uint32_t low = (1u << (32u - TT_DSV41_SELECT_KTH_BITS)) - 1u;
    // A shard's entries {key, pair of groups}, its chunks' largest and second keys as chunk keys, its tau_s rule's
    // keys.
    std::array<std::vector<std::array<uint32_t, 2>>, shards> entries;
    std::array<std::vector<uint32_t>, shards> tops, seconds, keys;
    for (size_t first = 0; first < words.size(); first += chunk) {
        const size_t p = first / chunk % shards;
        std::vector<uint32_t> k;
        for (size_t e = first; e < std::min(words.size(), first + chunk); ++e) {
            k.push_back(dsv41_order_key(words[e]));
            entries[p].push_back({k.back(), uint32_t(tops[p].size() / 4u)});
        }
        std::sort(k.begin(), k.end(), std::greater<uint32_t>());
        tops[p].push_back(k[0] & ~31u);
        seconds[p].push_back(k.size() > 1u ? k[1] & ~31u : 0u);
        keys[p].insert(keys[p].end(), k.begin(), largest && largest < k.size() ? k.begin() + largest : k.end());
    }
    std::array<uint32_t, shards> tau_s;
    for (uint32_t p = 0; p < shards; ++p) {
        if (keys[p].size() < TT_DSV41_SELECT_CHIP_MAXIMA) {
            return std::nullopt;
        }
        std::nth_element(keys[p].begin(), keys[p].begin() + TT_DSV41_SELECT_CHIP_MAXIMA - 1u, keys[p].end(),
                         std::greater<uint32_t>());
        tau_s[p] = keys[p][TT_DSV41_SELECT_CHIP_MAXIMA - 1u] & ~low;
    }
    const uint32_t tau = *std::min_element(tau_s.begin(), tau_s.end());
    Dsv41MarchStaged staged{};
    for (uint32_t p = 0; p < shards; ++p) {
        std::array<uint32_t, TT_DSV41_SELECT_PARTS> parts{};
        for (const auto &[key, pair] : entries[p]) {
            parts[pair % TT_DSV41_SELECT_PARTS] += key >= tau ? 1u : 0u;
        }
        const uint32_t count = std::accumulate(parts.begin(), parts.end(), 0u);
        const uint32_t kind = largest == 2u ? TT_DSV41_SELECT_KEYS_SECONDS : TT_DSV41_SELECT_KEYS_MAXIMA;
        staged.shard = std::max(staged.shard, count);
        staged.part = std::max(staged.part, *std::max_element(parts.begin(), parts.end()));
        staged.row += count;
        staged.cells =
            std::max(staged.cells, largest ? dsv41_step_read_cells(tops[p], seconds[p], kind, true).cells : 0u);
        // Its survivors by pair of groups, summed from the shard's start, a part apart.
        constexpr uint32_t run = march_run_groups / 2u;
        std::vector<std::array<uint32_t, TT_DSV41_SELECT_PARTS>> before(tops[p].size() / 4u + 2u);
        for (const auto &[key, pair] : entries[p]) {
            before[pair + 1u][pair % TT_DSV41_SELECT_PARTS] += key >= tau ? 1u : 0u;
        }
        for (size_t pair = 1; pair < before.size(); ++pair) {
            uint32_t in_run = 0;
            for (uint32_t part = 0; part < TT_DSV41_SELECT_PARTS; ++part) {
                before[pair][part] += before[pair - 1u][part];
                const uint32_t in_part = before[pair][part] - before[pair > run ? pair - run : 0u][part];
                staged.run_part = std::max(staged.run_part, in_part);
                in_run += in_part;
            }
            staged.run = std::max(staged.run, in_run);
        }
    }
    return staged;
}

// A row's emit side under the exact rule, from its entries' score words: each shard's survivors (its entries at or
// above the row's tau) counted over [tau, ceiling] as the swap counts them, the row's edge bucket (its
// TT_DSV41_SELECT_TOP-th best's), and each shard's emit run (dsv41_emit_run_bytes) of its positions above the edge and
// its entries in it. The shard with the largest run: its positions above, its entries in the edge bucket and its
// run's bytes; then the row's entries in the edge bucket, and the row's and a shard's most entries equal to the
// TT_DSV41_SELECT_TOP-th best in every bit of the key. Nothing when a shard holds fewer keys than a tau_s takes.
struct Dsv41MarchEmit {
    uint32_t above, edge, bytes, row_edge, row_ties, shard_ties;
};
static std::optional<Dsv41MarchEmit> dsv41_march_emit(const std::vector<uint32_t> &words) {
    constexpr uint32_t shards = TT_DSV41_BLOCK_CHIPS, top = TT_DSV41_SELECT_TOP;
    std::array<std::vector<uint32_t>, shards> keys;
    for (size_t e = 0; e < words.size(); ++e) {
        keys[e / TT_DSV41_INDEX_CHUNK_KEYS % shards].push_back(dsv41_order_key(words[e]));
    }
    uint32_t tau = ~0u, most = 0, bound = 0;
    for (std::vector<uint32_t> &k : keys) {
        if (k.size() < TT_DSV41_SELECT_CHIP_MAXIMA) {
            return std::nullopt;
        }
        std::sort(k.begin(), k.end(), std::greater<uint32_t>());
        const uint32_t tau_s = dsv41_select_tau_key(k[TT_DSV41_SELECT_CHIP_MAXIMA - 1u]);
        tau = std::min(tau, tau_s);
        most = std::max(most, tau_s);
        bound = std::max(bound, k[0] | 31u);
    }
    const uint32_t ceiling = dsv41_select_entries_ceiling(most, bound), shift = dsv41_select_swap_shift(tau, ceiling);
    Dsv41SwapCounts counts{};
    std::vector<uint32_t> staged;
    for (uint32_t p = 0; p < shards; ++p) {
        for (size_t i = 0; i < keys[p].size() && keys[p][i] >= tau; ++i) {
            ++counts[p][dsv41_select_swap_bucket(keys[p][i], tau, ceiling, shift)];
            staged.push_back(keys[p][i]);
        }
    }
    std::nth_element(staged.begin(), staged.begin() + top - 1u, staged.end(), std::greater<uint32_t>());
    const uint32_t last = staged[top - 1u];
    Dsv41MarchEmit emit{};
    for (uint32_t p = 0; p < shards; ++p) {
        const Dsv41EmitRun run = dsv41_step_emit_run(counts, p);
        const uint32_t bytes = dsv41_emit_run_bytes(run.above_at, run.above, run.edge_at, run.ties),
                       ties = uint32_t(std::count(keys[p].begin(), keys[p].end(), last));
        if (bytes > emit.bytes) {
            emit.above = run.above;
            emit.edge = run.ties;
            emit.bytes = bytes;
        }
        emit.row_ties += ties;
        emit.shard_ties = std::max(emit.shard_ties, ties);
        emit.row_edge += run.ties;
    }
    return emit;
}

// A layer's line of the select's emit runs under the exact rule (dsv41_march_emit) from a source's entries' score
// words.
static void dsv41_march_print_emit(uint32_t layer, const std::vector<uint32_t> &words) {
    const std::optional<Dsv41MarchEmit> emit = dsv41_march_emit(words);
    if (!emit) {
        return;
    }
    std::printf("L%-5u select's emit runs, the fullest shard's above / in the edge bucket / run B (a scanner's runs' "
                "room %u B): %u / %u / %u; the row's edge bucket %u; the row's / a shard's most ties at the %u-th key "
                "%u / %u\n",
                layer, TT_DSV41_SWAP_EMIT_BYTES, emit->above, emit->edge, emit->bytes, emit->row_edge,
                TT_DSV41_SELECT_TOP, emit->row_ties, emit->shard_ties);
}

// A layer's line of the select's staging: under each tau_s rule the most a shard, a filter part and the row stage,
// against a collect's region (a scanner's pool holds its segment rows' regions together), and the most cells a
// shard's exact tau_s reads where the user's kind is the rule's.
static void dsv41_march_print_staged(uint32_t layer, const std::array<std::optional<Dsv41MarchStaged>, 3> &staged) {
    static const char *const rules[3] = {"the exact shard tau", "a chunk's two largest", "a chunk's largest"};
    std::printf("L%-5u select's staging, the most a shard / a part / the row (a collect's region %u):", layer,
                TT_DSV41_SELECT_SHARD_SURVIVORS);
    for (uint32_t rule = 0; rule < staged.size(); ++rule) {
        if (!staged[rule]) {
            continue;
        }
        std::printf(" %s %u / %u / %u", rules[rule], staged[rule]->shard, staged[rule]->part, staged[rule]->row);
        if (rule) {
            std::printf(" (its exact tau_s reads %u cells)", staged[rule]->cells);
        } else {
            std::printf(" (%u consecutive groups of a shard hold at most %u, a part of them %u)", march_run_groups,
                        staged[rule]->run, staged[rule]->run_part);
        }
        std::printf(";");
    }
    std::printf("\n");
}

// How a selection differs from the reference's: the entries one of them alone selected, the largest distance of
// such an entry's reference score from the reference's cut (its least selected score), over the cut, and the
// selection's entries the reference left unscored (outside its candidate blocks, which have no distance).
struct Dsv41MarchMisses {
    uint32_t count = 0;
    double margin = 0.0;
    uint32_t unscored = 0;
};

// The entries one of two selections alone holds.
std::vector<uint32_t> dsv41_march_apart(const std::vector<uint32_t> &a, const std::vector<uint32_t> &b) {
    const std::set<uint32_t> ours(a.begin(), a.end()), theirs(b.begin(), b.end());
    std::vector<uint32_t> apart;
    std::set_symmetric_difference(ours.begin(), ours.end(), theirs.begin(), theirs.end(), std::back_inserter(apart));
    return apart;
}

Dsv41MarchMisses dsv41_march_misses(const std::vector<uint32_t> &want, const std::vector<uint32_t> &got,
                                    const std::vector<float> &scores) {
    const std::vector<uint32_t> apart = dsv41_march_apart(got, want);
    double cut = std::numeric_limits<double>::infinity();
    for (const uint32_t e : want) {
        cut = std::min(cut, double(scores.at(e)));
    }
    Dsv41MarchMisses misses{uint32_t(apart.size()), 0.0, 0u};
    for (const uint32_t e : apart) {
        if (!std::isfinite(scores.at(e))) {
            ++misses.unscored;
            continue;
        }
        misses.margin = std::max(misses.margin, std::fabs(double(scores.at(e)) - cut) / std::fabs(cut));
    }
    return misses;
}

// The FFN of a row's x (`x`, dsv41_row_held's, under its norm scale `scale`) on `route`: each routed expert's hidden
// and output on its strips (rank-major; the layer slot's ranks, dsv41_slot_top_k, a rank past them zero), the shared
// expert's, and the sum as a summer makes it. With `idle` no rank is taken: an idle chip's row's sum is the shared
// expert's y alone (dsv41_idle_chip).
struct Dsv41MarchFfn {
    std::vector<uint16_t> hidden, out, shared_hidden, shared;
    std::vector<float> y;
};

Dsv41MarchFfn dsv41_march_ffn(const Dsv41MarchWeights &m, const std::vector<uint16_t> &x, float scale,
                              const TtDsv41Route &route, bool idle) {
    Dsv41MarchFfn f{std::vector<uint16_t>(size_t(TT_DSV41_TOP_K) * TT_DSV41_EXPERT_INTER),
                    std::vector<uint16_t>(size_t(TT_DSV41_TOP_K) * TT_DSV41_DIM),
                    {},
                    std::vector<uint16_t>(TT_DSV41_DIM),
                    std::vector<float>(TT_DSV41_DIM)};
    const uint32_t top_k = idle ? 0u : dsv41_slot_top_k(m.w.layer), chip_experts = dsv41_layer_chip_experts(m.w.layer);
    f.shared_hidden = dsv41_shared_expected(m.sections, 1, x.data(), &scale, f.shared.data());
    // Under the farm no team holds an expert: `out` is the farm's rings' sums and no hidden is made.
    if (dsv41_bench_farm()) {
        dsv41_farm_y_expected(
            m.w.layer, [&](uint32_t k) { return route.expert[k]; }, top_k, route.weight, x.data(), scale,
            f.shared.data(), f.out.data(), f.y.data());
        return f;
    }
    for (uint32_t k = 0; k < top_k; ++k) {
        const uint32_t expert = route.expert[k];
        dsv41_token_expected(dsv41_expert_strips(m.strips, expert, chip_experts), expert % chip_experts, x.data(),
                             scale, &f.hidden[size_t(k) * TT_DSV41_EXPERT_INTER], &f.out[size_t(k) * TT_DSV41_DIM]);
    }
    dsv41_ranks_expected(f.out.data(), route.weight, f.shared.data(), f.y.data(), top_k);
    return f;
}

// Engram's keys and value of a row from its lookups' rows `x` ([lookup][TT_DSV41_ENGRAM_ROW_VALUES], the tables'
// values before their pack) through module `module`'s wkv from the set under `shares`: the rows as the tables hold
// them, every place's column jobs by the column kernel's proxy. [place][output][TT_DSV41_SLICE] BF16.
std::vector<uint16_t> dsv41_march_park(const std::string &shares, uint32_t module, const std::vector<float> &x) {
    constexpr uint32_t outputs = TT_DSV41_ENGRAM_OUTPUTS, jobs = TT_DSV41_ENGRAM_PARK_JOBS,
                       output_jobs = jobs / outputs;
    static_assert(jobs == TT_DSV41_WKV_JOBS);
    std::vector<uint16_t> held(x.size());
    for (size_t chunk = 0; chunk < x.size() / 16u; ++chunk) {
        uint8_t exponent, datums[16];
        pack_bfp8_section(&x[chunk * 16u], &exponent, datums);
        for (uint32_t v = 0; v < 16u; ++v) {
            held[chunk * 16u + v] = dsv41_bfp8_value(exponent, datums[v]);
        }
    }
    std::vector<uint16_t> park(size_t(TT_DSV41_BLOCK_CHIPS) * outputs * TT_DSV41_SLICE);
    host_parallel(TT_DSV41_BLOCK_CHIPS * jobs, [&](size_t n) {
        const uint32_t place = uint32_t(n / jobs), job = uint32_t(n % jobs);
        const std::vector<uint8_t> w = dsv41_share_wkv(shares, module, place, job);
        const Dsv41SrcA srca = dsv41_shared_srca(w.data(), TT_DSV41_ENGRAM_LOOKUPS, TT_DSV41_ENGRAM_ROW_CHUNKS);
        dsv41_wkv_job_expected(srca, TT_DSV41_ENGRAM_K_TILES, held.data(),
                               &park[(place * outputs + job / output_jobs) * TT_DSV41_SLICE + job % output_jobs * 64u]);
    });
    return park;
}

// Where the reference's kv record holds a park's value `at` ([place][output][TT_DSV41_SLICE]): each stream's key,
// then the value, each the places' slices in turn.
constexpr size_t dsv41_march_kv_at(size_t at) {
    const size_t place = at / (TT_DSV41_ENGRAM_OUTPUTS * TT_DSV41_SLICE),
                 output = at / TT_DSV41_SLICE % TT_DSV41_ENGRAM_OUTPUTS;
    return (output * TT_DSV41_BLOCK_CHIPS + place) * TT_DSV41_SLICE + at % TT_DSV41_SLICE;
}

// Whether the state under `directory` holds no reference step (dsv41_state_referenced) for `check`, a check around
// a launch that reads it: the check is then skipped, and a line says so.
static bool dsv41_state_unreferenced(const std::string &directory, const char *check) {
    if (dsv41_state_referenced(directory)) {
        return false;
    }
    std::printf("dsv41 state: %s holds no reference step (decode-%s.safetensors): %s skipped\n", directory.c_str(),
                dsv41_state_device_set, check);
    return true;
}

// Throws unless the bucket rows of the state's step's row, from its last TT_DSV41_ENGRAM_NGRAM tokens through the
// lookups' token map (dsv41_engram_operands') and each module's hash, are the rows of the release's tables the
// reference's dump records for it: the rows a launch's askers ask for that row are then the reference's. Skipped for
// a state with no reference step (dsv41_state_unreferenced).
void dsv41_require_state_lookups(const Dsv41BenchState &state) {
    const Dsv41EngramLayout &layout = dsv41_step_engram_layout();
    const std::vector<uint32_t> &tokens = state.user.tokens;
    if (tokens.size() < TT_DSV41_ENGRAM_NGRAM) {
        throw std::runtime_error("dsv41 state: " + std::to_string(tokens.size()) +
                                 " tokens hold no history of a "
                                 "row's lookups");
    }
    Dsv41EngramIds ids;
    for (uint32_t back = 0; back < TT_DSV41_ENGRAM_NGRAM; ++back) {
        ids[back] = dsv41_engram_operands.map(dsv41_held_lookup_token(tokens[tokens.size() - 1u - back]));
    }
    if (dsv41_state_unreferenced(state.directory, "its step's row's lookups against the reference's")) {
        return;
    }
    const SafetensorsSet dump(dsv41_state_decode(state.directory, dsv41_state_device_set).c_str());
    for (uint32_t i = 0; i < TT_DSV41_ENGRAM_MODULES * TT_DSV41_ENGRAM_LOOKUPS; ++i) {
        const uint32_t m = i / TT_DSV41_ENGRAM_LOOKUPS, lookup = i % TT_DSV41_ENGRAM_LOOKUPS;
        uint32_t rows[TT_DSV41_ENGRAM_LOOKUPS];
        dsv41_engram_rows(layout.hash[m], ids, rows);
        const std::vector<int64_t> want = dsv41_row_as<int64_t>(
            dsv41_row_read(dump, "L" + std::to_string(dsv41_engram_module_layers[m]) + ".engram.rows", st_i64,
                           {1, TT_DSV41_ENGRAM_LOOKUPS}));
        if (int64_t(layout.offset[m][lookup]) + rows[lookup] != want[lookup]) {
            throw std::runtime_error(
                "dsv41 state: the step's row's lookup " + std::to_string(lookup) + " of module " + std::to_string(m) +
                " is row " + std::to_string(layout.offset[m][lookup] + rows[lookup]) +
                " of its table from the state's last tokens through the token map and the hash, the reference's " +
                "dump has row " + std::to_string(want[lookup]));
        }
    }
    std::printf("dsv41 state: its step's row's %u bucket rows of Engram's tables, from its last %u tokens through "
                "the token map and the modules' hashes, are the reference's\n",
                TT_DSV41_ENGRAM_MODULES * TT_DSV41_ENGRAM_LOOKUPS, TT_DSV41_ENGRAM_NGRAM);
}

// Engram's add at the layer of module `module` on a row's streams `h` under the mix the layer before left (`pre`),
// as the summers make it (dsv41_step_expected's): the gates of the streams against the row's keys, then the site
// with the row's value as its y and the gates as its post. The module's keys and value (`park`) and its gates
// against the reference's.
void dsv41_march_engram(const std::string &shares, const SafetensorsSet &dump, const std::string &l, uint32_t module,
                        const std::vector<uint16_t> &park, const std::vector<float> &norm, const float *pre,
                        double exact, double packed, std::vector<float> &h, Dsv41MarchLines &lines) {
    constexpr uint32_t outputs = TT_DSV41_ENGRAM_OUTPUTS;
    std::vector<float> kv(park.size());
    for (size_t at = 0; at < park.size(); ++at) {
        kv[dsv41_march_kv_at(at)] = bf16_to_fp32(park[at]);
    }
    dsv41_march_add(lines, "Engram's keys and value", packed,
                    dsv41_row_bf16(dump, l + "engram.kv", {1, uint64_t(outputs) * TT_DSV41_DIM}), kv);
    const Dsv41EngramGates gates = dsv41_engram_step_expected(
        [&](uint32_t place) { return dsv41_share_engram_gate(shares, module, place); }, h.data(),
        [&](uint32_t output, uint32_t place) {
            const auto first = park.begin() + long((place * outputs + output) * TT_DSV41_SLICE);
            return std::vector<uint16_t>(first, first + TT_DSV41_SLICE);
        });
    dsv41_march_add(lines, "Engram's gates", exact, dsv41_row_f32(dump, l + "engram.gate", {1, TT_DSV41_MHC_STREAMS}),
                    std::vector<float>(gates.gates.begin(), gates.gates.end()));
    std::vector<float> xw(TT_DSV41_DIM), xsq(row_chunks);
    dsv41_site_expected(norm.data(), dsv41_engram_mix(dsv41_row_collapse_mix(pre), gates), h.data(), gates.value.data(),
                        xw.data(), xsq.data());
}

std::vector<float> dsv41_march_mix(const TtDsv41MhcMix &mix) {
    std::vector<float> values(row_mix_values);
    std::memcpy(values.data(), &mix, sizeof(mix));
    return values;
}

// The source a layer's attention reads: the last layer at or before it that ships a compressor, none in a window
// layer.
std::optional<uint32_t> dsv41_march_source(const Dsv41MarchUser &user, uint32_t layer) {
    const auto past = std::upper_bound(user.state.sources.begin(), user.state.sources.end(), layer);
    return past == user.state.sources.begin()
               ? std::nullopt
               : std::optional<uint32_t>(uint32_t(past - user.state.sources.begin()) - 1u);
}

// What a layer leaves: its streams and the next collapse's mix, its boundaries against the reference's, whether its
// route is the reference's, and at an index layer how its selection differs, and by how many entries from the
// device's (Dsv41MarchDevice).
struct Dsv41MarchOut {
    std::vector<float> streams;
    std::array<float, TT_DSV41_MHC_STREAMS> pre;
    Dsv41MarchLines lines;
    bool same_route;
    std::optional<Dsv41MarchMisses> misses;
    // The select's staging (dsv41_march_staged) under the exact rule, a chunk's two largest and its largest.
    std::array<std::optional<Dsv41MarchStaged>, 3> staged;
    // At an index layer, the row's entries' score words.
    std::vector<uint32_t> words;
    uint32_t taken_apart = 0;
};

// The device's side of a layer marched from a device's row (dsv41_state_march): the modules' parks its bench wrote
// (dsv41_state_parks' order), and at a layer with a source the row's selections in the order its units took them
// at the layer's index layer, which the march's units then take too.
struct Dsv41MarchDevice {
    const std::vector<std::vector<uint16_t>> &parks;
    const std::vector<uint32_t> *taken;
};

// Layer `layer` of the step's row from `streams` (before Engram's add at a layer with a module) and the mix `pre`,
// in the release's order (inference/model.py, Block.forward), against the dump's records. Chained, every component
// goes on from its own outputs and the user's caches take the row's own new rows; alone, past each hand-off it goes
// on from the dump's: the reference's q and selection into the core (with the dump's new rows in the caches), its o
// into wo_a, its y into the attention site, its route into the experts. With `device` a module's keys and value
// are its parks' and the selections go in its order; without, the row's lookups' rows through the module's wkv and
// the select's own order, key descending.
Dsv41MarchOut dsv41_march_layer(const std::string &shares, const SafetensorsSet &dump, uint32_t layer, bool chained,
                                Dsv41MarchUser &user, std::vector<float> streams,
                                std::array<float, TT_DSV41_MHC_STREAMS> pre, const Dsv41MarchDevice *device) {
    constexpr uint64_t dim = TT_DSV41_DIM, mhc = TT_DSV41_MHC_STREAMS, top = TT_DSV41_TOP_K;
    const std::string l = "L" + std::to_string(layer) + ".";
    const std::optional<uint32_t> source = dsv41_march_source(user, layer);
    const bool compresses = dsv41_ships_compressor(layer);
    const Dsv41MarchWeights m = dsv41_march_weights(
        shares, layer, compresses ? dsv41_march_ratio(user, source.value()) : 0u, user.hc_planes, user.hc_squares);
    Dsv41MarchOut out{};
    Dsv41MarchLines &lines = out.lines;
    const auto limit = [&](double alone) { return chained ? 0.0 : alone; };
    const auto add = [&](const char *name, double alone, const std::vector<float> &want,
                         const std::vector<float> &got) { dsv41_march_add(lines, name, limit(alone), want, got); };

    const uint32_t *module =
        std::find(std::begin(dsv41_engram_module_layers), std::end(dsv41_engram_module_layers), layer);
    const std::vector<float> in = dsv41_row_bf16(dump, l + "in.streams", {1, mhc, dim});
    if (module != std::end(dsv41_engram_module_layers)) {
        const uint32_t at = uint32_t(module - dsv41_engram_module_layers);
        const std::vector<uint16_t> park =
            device ? device->parks.at(at)
                   : dsv41_march_park(shares, at,
                                      dsv41_row_bf16(dump, l + "engram.x",
                                                     {1, TT_DSV41_ENGRAM_LOOKUPS, TT_DSV41_ENGRAM_ROW_VALUES}));
        dsv41_march_engram(shares, dump, l, at, park, m.w.norm[row_attn], pre.data(), limit(march_exact),
                           limit(march_one_pack), streams, lines);
        // The add carries wkv's value: its x through a BFP8 row into BFP8 columns.
        add("streams after Engram's add", march_one_pack, in, streams);
    }
    Dsv41RowOut row = dsv41_row_to_attention(m.w, (chained ? streams : in).data(), pre.data());
    add("attention's input, normed", march_record, dsv41_row_bf16(dump, l + "attn.xn", {1, dim}), row.attn_xn);
    add("attention site's mix", march_exact, dsv41_row_mixes(dump, l + "attn", 1), dsv41_march_mix(row.attn_mix));

    Dsv41RowHalfIn half{1, user.position, row.attn_x, {row.attn_scale}, std::vector<float>(row_rope_values), {}};
    half.o = dsv41_row_record(dump, l + "attn.o_in", {1, TT_DSV41_BLOCK_CHIPS, row_o_values / TT_DSV41_BLOCK_CHIPS});
    const uint32_t kind = dsv41_layer_rope(layer);
    ::dsv41_rope_row(kind, user.position, half.rope.data());
    const Dsv41RowQkv a = dsv41_row_qkv(m.sections, m.w, half);
    Dsv41RowHalf got = dsv41_row_half(a, m.w, half);
    Dsv41RowHalfWant want;
    want[attn_q_a] = dsv41_row_record(dump, l + "attn.qr", {1, TT_DSV41_Q_LORA});
    want[attn_kv] = dsv41_row_record(dump, l + "attn.kv_raw", {1, TT_DSV41_HEAD_DIM});
    want[attn_entry] = dsv41_row_window(dump, l + "attn.window_kv", 1, user.position);
    want[attn_compress_kv] = dsv41_row_optional(dump, l + "compress.kv", {1, TT_DSV41_HEAD_DIM});
    want[attn_compress_score] = dsv41_row_optional(dump, l + "compress.score", {1, TT_DSV41_HEAD_DIM});
    want[attn_index_w] = dsv41_row_optional(dump, l + "index.weights_proj", {1, TT_DSV41_INDEX_HEADS});
    want[attn_q] = dsv41_row_record(dump, l + "attn.q", {1, TT_DSV41_HEADS, TT_DSV41_HEAD_DIM});
    want[attn_index_q] = dsv41_row_optional(dump, l + "index.q", {1, TT_DSV41_INDEX_HEADS, TT_DSV41_INDEX_DIM});
    want[attn_wo_a] = dsv41_row_record(dump, l + "attn.wo_a", {1, TT_DSV41_BLOCK_CHIPS, TT_DSV41_O_RANK});
    want[attn_y] = dsv41_row_bf16(dump, l + "attn.y", {1, dim});

    // The step's own rows of the caches: the window's, and at a source its new entries and index keys.
    const std::vector<uint8_t> entry =
        chained ? dsv41_window_entry_expected(a.kv.data(), m.w.kv_norm.data(), dsv41_merge_rope_rows(half.rope).data())
                : dsv41_march_window_entry(want[attn_entry]);
    got[attn_compress_latent].clear();
    got[attn_index_key].clear();
    if (compresses) {
        std::vector<uint8_t> blocks(TT_DSV41_COMPRESS_ROW_BYTES);
        dsv41_compress_row_blocks(a.compress.data(), blocks.data());
        const Dsv41CompressExpected made =
            dsv41_compress_expected(blocks.data(), &row.attn_scale, 1u, m.w.compress_ratio, user.position,
                                    user.state.rings[*source], m.w.compress.norm, m.w.compress.knorm, m.w.compress.wk);
        std::vector<std::vector<uint8_t>> entries;
        for (const Dsv41CompressOut &e : made.entries) {
            entries.push_back(e.entry);
            got[attn_compress_latent] = dsv41_row_from_bf16(e.latent);
            got[attn_index_key] = dsv41_row_index_keys(m.w.compress, e.latent);
            want[attn_compress_latent] = dsv41_row_record(dump, l + "compress.latent", {1, TT_DSV41_HEAD_DIM});
            want[attn_index_key] = dsv41_row_record(dump, l + "index.k_normed", {1, TT_DSV41_INDEX_DIM});
        }
        user.entries[*source] = entries;
        user.keys[*source] = made.keys;
    }
    if (source && !chained) {
        user.entries[*source] =
            dsv41_march_news(dump, l + "attn.compress_kv", dsv41_march_held(user, *source), TT_DSV41_HEAD_DIM);
    }
    if (dsv41_ships_indexer(layer)) {
        if (!chained) {
            user.keys[*source] =
                dsv41_march_news(dump, l + "index.k", dsv41_march_held(user, *source), TT_DSV41_INDEX_DIM);
        }
        const uint32_t entries = dsv41_march_held(user, *source) + uint32_t(user.keys[*source].size());
        // The scan's words carry neither q_norm's scale nor x's; the reference masks an entry with minus infinity.
        const std::vector<float> scores = dsv41_row_bf16(dump, l + "index.scores", {1, entries});
        // The candidate source is the last source; the layers that select without a compressor are the Reindex ones.
        const bool inside = user.rule != Dsv41MarchCandidates::none && !compresses;
        if (inside && user.rule == Dsv41MarchCandidates::reference) {
            user.candidates.assign((entries + march_block_entries - 1u) / march_block_entries, false);
            for (uint32_t e = 0; e < entries; ++e) {
                user.candidates[e / march_block_entries] =
                    user.candidates[e / march_block_entries] || std::isfinite(scores[e]);
            }
        }
        const Dsv41MarchSelect select = dsv41_march_select(
            a, entries,
            [&](uint32_t e) {
                return dsv41_march_bytes(user.state.keys[*source], user.keys[*source], dsv41_state_key_bytes, e);
            },
            inside ? &user.candidates : nullptr);
        if (user.rule == Dsv41MarchCandidates::own && compresses && *source + 1u == user.state.sources.size()) {
            user.candidates = dsv41_march_candidates(select.words);
        }
        std::vector<float> ours(entries), theirs(entries);
        for (uint32_t e = 0; e < entries; ++e) {
            const bool scored = std::isfinite(scores[e]);
            theirs[e] = scored ? scores[e] : 0.0f;
            ours[e] = scored ? std::bit_cast<float>(select.words[e]) * a.q_scale[0] * row.attn_scale : 0.0f;
        }
        add("index scores", march_scores, theirs, ours);
        out.misses = dsv41_march_misses(dsv41_march_selected(dump, l + "index.idxs"), select.top, scores);
        out.staged = {dsv41_march_staged(select.words, 0u), dsv41_march_staged(select.words, 2u),
                      dsv41_march_staged(select.words, 1u)};
        out.words = select.words;
        user.selected[*source] = select.top;
        if (device && !device->taken) {
            throw std::runtime_error("dsv41 march: layer " + std::to_string(layer) +
                                     " is an index layer and the device's row has no selections there");
        }
        if (device) {
            out.taken_apart = uint32_t(dsv41_march_apart(select.top, *device->taken).size());
            user.selected[*source] = *device->taken;
        }
    }
    std::vector<uint32_t> selected = source ? user.selected[*source] : std::vector<uint32_t>{};
    if (source && !chained) {
        selected = dsv41_march_selected(dump, l + "attn.compress_idxs");
    }

    // The core: on the reference's q, already under q_norm's scale, when alone.
    std::vector<uint16_t> q = a.q;
    uint32_t scale_bits = dsv41_row_scale_expected(a.squares.data());
    if (!chained) {
        std::transform(want[attn_q].begin(), want[attn_q].end(), q.begin(), fp32_to_bf16);
        scale_bits = TT_DSV41_ATTN_SCALE_BITS;
    }
    const std::vector<uint16_t> o = dsv41_march_core(
        dsv41_march_q(q.data()), scale_bits, dsv41_march_seen(user.state.windows.at(layer), entry, user.position), kind,
        user.position, selected, m.sinks, [&](uint32_t e) {
            return dsv41_march_bytes(user.state.entries[source.value()], user.entries[source.value()],
                                     TT_DSV41_KV_ENTRY_BYTES, e);
        });
    add("attention's core o", march_core,
        dsv41_march_unrotated(dsv41_row_bf16(dump, l + "attn.o", {1, TT_DSV41_HEADS, TT_DSV41_HEAD_DIM}),
                              half.rope.data()),
        dsv41_march_o(o));
    dsv41_row_wo(m.sections, 1, chained ? o : dsv41_row_o(half.o), got);
    for (uint32_t line = 0; line < attn_lines; ++line) {
        if (!want[line].empty()) {
            add(row_attn_names[line], march_half_limits[line], want[line], got[line]);
        }
    }

    dsv41_row_from_attention(m.w, (chained ? got[attn_y] : want[attn_y]).data(), row);
    add("streams after the attention", march_exact, dsv41_row_bf16(dump, l + "attn.out.streams", {1, mhc, dim}),
        row.streams);
    const std::vector<float> ffn_xn = dsv41_row_bf16(dump, l + "ffn.xn", {1, dim});
    add("FFN's input, normed", march_record, ffn_xn, row.ffn_xn);
    add("FFN site's mix", march_exact, dsv41_row_mixes(dump, l + "ffn", 1), dsv41_march_mix(row.ffn_mix));
    add("router logits", march_logits, dsv41_row_f32(dump, l + "ffn.route.logits", {1, TT_DSV41_EXPERTS}),
        row.route.logits);
    add("router keys (score + bias)", march_keys, dsv41_row_f32(dump, l + "ffn.route.keys", {1, TT_DSV41_EXPERTS}),
        row.route.biased);
    TtDsv41Route theirs{};
    const std::vector<int64_t> experts =
        dsv41_row_as<int64_t>(dsv41_row_read(dump, l + "ffn.route.experts", st_i64, {1, top}));
    const std::vector<float> weights = dsv41_row_f32(dump, l + "ffn.route.weights", {1, top});
    std::transform(experts.begin(), experts.end(), theirs.expert, [](int64_t e) { return uint32_t(e); });
    std::copy(weights.begin(), weights.end(), theirs.weight);
    out.same_route = std::set<uint32_t>(std::begin(theirs.expert), std::end(theirs.expert)) ==
                     std::set<uint32_t>(std::begin(row.route.route.expert), std::end(row.route.route.expert));

    const Dsv41MarchFfn ffn = dsv41_march_ffn(m, row.ffn_x, row.ffn_scale, chained ? row.route.route : theirs, false);
    // A rank's records are the reference's route's: the row's own ranks are another order, or other experts.
    if (!chained) {
        std::vector<float> rank_scale;
        for (uint32_t k = 0; k < top; ++k) {
            rank_scale.push_back(theirs.weight[k]);
        }
        add("routed hidden (ref.'s route)", march_one_fp8,
            dsv41_row_bf16(dump, l + "ffn.expert_hidden", {1, top, TT_DSV41_EXPERT_INTER}),
            dsv41_row_rescaled(dsv41_row_from_bf16(ffn.hidden), rank_scale));
        add("routed output (ref.'s route)", march_two_fp8, dsv41_row_bf16(dump, l + "ffn.expert_out", {1, top, dim}),
            dsv41_row_rescaled(dsv41_row_from_bf16(ffn.out), rank_scale));
    }
    const std::vector<float> shared_hidden = dsv41_row_bf16(dump, l + "ffn.shared.hidden", {1, TT_DSV41_EXPERT_INTER});
    add("shared hidden", march_one_fp8, shared_hidden, dsv41_row_from_bf16(ffn.shared_hidden));
    // The same jobs on the reference's own activation, its normed x on the release's FP8 grid: with the two
    // roundings no longer apart, what the device's pack and phases cost this class.
    if (!chained) {
        const float one = 1.0f;
        std::vector<uint16_t> y(TT_DSV41_DIM);
        add("shared hidden on the ref.'s FP8 x", march_one_pack, shared_hidden,
            dsv41_row_from_bf16(dsv41_shared_expected(m.sections, 1, dsv41_march_fp8(ffn_xn).data(), &one, y.data())));
    }
    add("shared y", march_two_fp8, dsv41_row_bf16(dump, l + "ffn.shared.y", {1, dim}), dsv41_row_from_bf16(ffn.shared));
    add("FFN's y", march_two_fp8, dsv41_row_bf16(dump, l + "ffn.y", {1, dim}), ffn.y);

    // The FFN site's expand; its collapse is the next layer's, or the end's.
    std::vector<float> xw(TT_DSV41_DIM), xsq(row_chunks);
    out.streams = row.streams;
    dsv41_site_expected(m.w.norm[row_attn].data(), row.ffn_mix, out.streams.data(),
                        (chained ? ffn.y : dsv41_row_bf16(dump, l + "ffn.y", {1, dim})).data(), xw.data(), xsq.data());
    add("streams out", march_streams_out, dsv41_row_bf16(dump, l + "out.streams", {1, mhc, dim}), out.streams);
    std::memcpy(out.pre.data(), row.ffn_mix.pre, sizeof(row.ffn_mix.pre));
    return out;
}

// What the end after `layer`, its cycle's last layer slot, reads from the share files under `shares`: its norm's
// weight (the model's final norm after its last layer, mtp.2.norm after the drafter's last stage) and the head's
// tiles.
struct Dsv41MarchEndWeights {
    std::vector<float> norm;
    Dsv41HeadTiles head;
};

Dsv41MarchEndWeights dsv41_march_end_weights(const std::string &shares, uint32_t layer) {
    return {dsv41_share_final_norm(shares, layer),
            [shares](uint32_t tile) { return dsv41_share_head_tile(shares, tile); }};
}

// An end on its cycle's last layer's streams and the mix it left: the collapse under the end's norm's weight, its x
// as the head's row, and every vocabulary tile's logits, times the norm's scale. Then x out as a launch's end
// leaves it, in Dsv41EndExpected's forms: its BFP8 row, as the router tiles hold it, and its places' sums of squares.
// And the head's own: the norm's scale and the logits as the members keep them (`kept`, FP32 bits), before it.
struct Dsv41MarchEnd {
    std::vector<float> xn;
    std::vector<float> logits;
    std::vector<uint8_t> row;
    std::array<float, TT_DSV41_BLOCK_CHIPS> squares;
    float scale;
    std::vector<uint32_t> kept;
};

// An end's x out alone, under its norm's weight `norm`: dsv41_march_end without the head, its logits none. The
// norm's scale to `scale`.
Dsv41MarchEnd dsv41_march_end_x(const std::vector<float> &norm, std::vector<float> streams, const float *pre,
                                float &scale) {
    const std::vector<float> none(TT_DSV41_DIM);
    std::vector<float> xw(TT_DSV41_DIM), xsq(row_chunks);
    dsv41_site_expected(norm.data(), dsv41_row_collapse_mix(pre), streams.data(), none.data(), xw.data(), xsq.data());
    const Dsv41RowSquares squares = dsv41_row_squares(xsq.data());
    scale = squares.scale;
    Dsv41MarchEnd end{
        dsv41_row_scaled(xw, scale), {}, std::vector<uint8_t>(TT_DSV41_ROW_BYTES), squares.place, scale, {}};
    dsv41_pack_row(xw.data(), end.row.data());
    return end;
}

Dsv41MarchEnd dsv41_march_end(const Dsv41MarchEndWeights &w, std::vector<float> streams, const float *pre) {
    float scale;
    Dsv41MarchEnd end = dsv41_march_end_x(w.norm, std::move(streams), pre, scale);
    end.logits.resize(dsv41_dram_vocab);
    end.kept.resize(dsv41_dram_vocab);
    std::vector<uint16_t> x(TT_DSV41_DIM);
    dsv41_row_values(end.row.data(), x.data());
    host_parallel(dsv41_dram_vocab / TT_MVMUL_TILE_DIM, [&](size_t tile) {
        const std::vector<uint16_t> head = w.head(uint32_t(tile));
        const std::array<uint32_t, 16> bits = dsv41_logits_proxy(
            [&](uint32_t part, uint32_t c, uint32_t row, uint32_t k) {
                return head[((part * TT_DSV41_LOGITS_PART_CHUNKS + c) * 16u + row) * 16u + k];
            },
            [&](uint32_t part, uint32_t c, uint32_t i) { return x[part * TT_DSV41_SLICE + c * 16u + i]; });
        for (uint32_t j = 0; j < 16u; ++j) {
            end.kept[tile * 16u + j] = bits[j];
            end.logits[tile * 16u + j] = std::bit_cast<float>(bits[j]) * scale;
        }
    });
    return end;
}

// The logits' distribution against a reference's: KL(reference || ours) in nats, each's argmax and the
// reference's probability of its own.
struct Dsv41MarchToken {
    double kl;
    uint32_t ours, theirs;
    double p_ours, p_theirs;
};

std::vector<double> dsv41_march_log_softmax(const std::vector<float> &logits) {
    const double most = *std::max_element(logits.begin(), logits.end());
    double sum = 0.0;
    for (const float v : logits) {
        sum += std::exp(double(v) - most);
    }
    std::vector<double> out(logits.size());
    std::transform(logits.begin(), logits.end(), out.begin(),
                   [&](float v) { return double(v) - most - std::log(sum); });
    return out;
}

Dsv41MarchToken dsv41_march_token(const std::vector<float> &want, const std::vector<float> &got) {
    const std::vector<double> p = dsv41_march_log_softmax(want), q = dsv41_march_log_softmax(got);
    Dsv41MarchToken token{0.0, uint32_t(std::max_element(got.begin(), got.end()) - got.begin()),
                          uint32_t(std::max_element(want.begin(), want.end()) - want.begin()), 0.0, 0.0};
    for (size_t i = 0; i < p.size(); ++i) {
        token.kl += std::exp(p[i]) * (p[i] - q[i]);
    }
    token.p_ours = std::exp(q[token.ours]);
    token.p_theirs = std::exp(p[token.theirs]);
    return token;
}

// A boundary over the layers marched: its errors by layer.
struct Dsv41MarchBoundary {
    std::string name;
    double limit;
    std::vector<std::pair<double, uint32_t>> layers;
};

void dsv41_march_collect(std::vector<Dsv41MarchBoundary> &boundaries, const Dsv41MarchLines &lines, uint32_t layer) {
    for (const Dsv41MarchLine &line : lines) {
        auto at = std::find_if(boundaries.begin(), boundaries.end(),
                               [&](const Dsv41MarchBoundary &b) { return b.name == line.name; });
        if (at == boundaries.end()) {
            at = boundaries.insert(at, {line.name, line.limit, {}});
        }
        at->layers.push_back({line.error.relative_rms(), layer});
    }
}

// Each boundary over its layers: the median and the largest error, and the layers over its limit.
void dsv41_march_summary(std::vector<Dsv41MarchBoundary> &boundaries) {
    std::printf("\n%-32s %6s %10s %10s %10s %6s %8s\n", "boundary over its layers", "layers", "median %", "max %",
                "limit %", "at", "over");
    for (Dsv41MarchBoundary &b : boundaries) {
        std::sort(b.layers.begin(), b.layers.end());
        const size_t over = size_t(std::count_if(b.layers.begin(), b.layers.end(),
                                                 [&](const auto &e) { return b.limit != 0.0 && e.first > b.limit; }));
        std::printf("%-32s %6zu %10.4f %10.4f %10.4f %6u %8zu\n", b.name.c_str(), b.layers.size(),
                    100.0 * b.layers[b.layers.size() / 2u].first, 100.0 * b.layers.back().first, 100.0 * b.limit,
                    b.layers.back().second, over);
    }
}

// A token id as a report's line holds it, or a dash where the line tells no id (a served lay's, without
// --served-ids).
std::string dsv41_march_id(uint32_t token, bool ids) {
    return ids ? std::to_string(token) : "-";
}

// A report's words ", token T" for each of `tokens`, in the form ", token T U V"; nothing where it tells no id.
std::string dsv41_march_ids(const uint32_t *tokens, size_t count, bool ids) {
    std::string told = ids ? ", token" : "";
    for (size_t i = 0; ids && i < count; ++i) {
        told += " " + std::to_string(tokens[i]);
    }
    return told;
}

// The token of `logits` and their KL against each reference set's of the state under `directory`; without `ids` the
// two tokens are left out.
void dsv41_march_tokens(const std::string &directory, const std::vector<float> &logits, bool ids) {
    std::printf("\n%-6s %8s %8s %10s %10s %12s\n", "set", "token", "its own", "p", "its p", "KL nats");
    for (const char *set : {"R2r", "R2", "R0"}) {
        const SafetensorsSet other(dsv41_state_decode(directory, set).c_str());
        const Dsv41MarchToken token =
            dsv41_march_token(dsv41_row_f32(other, "final.logits", {1, dsv41_dram_vocab}), logits);
        std::printf("%-6s %8s %8s %10.4f %10.4f %12.6f\n", set, dsv41_march_id(token.ours, ids).c_str(),
                    dsv41_march_id(token.theirs, ids).c_str(), token.p_ours, token.p_theirs, token.kl);
    }
}

// A row's start: its token's embedding row from the set under `shares` on every stream, and the start's mix as the
// first collapse takes it.
std::vector<float> dsv41_march_start(const std::string &shares, uint32_t token) {
    const std::vector<uint16_t> embedding = dsv41_share_embedding_row(shares, token);
    std::vector<float> streams;
    for (uint32_t j = 0; j < TT_DSV41_MHC_STREAMS; ++j) {
        std::transform(embedding.begin(), embedding.end(), std::back_inserter(streams), bf16_to_fp32);
    }
    return streams;
}

std::array<float, TT_DSV41_MHC_STREAMS> dsv41_march_start_pre() {
    std::array<float, TT_DSV41_MHC_STREAMS> pre;
    const TtDsv41MhcMix start = dsv41_start_mix();
    std::memcpy(pre.data(), start.pre, sizeof(start.pre));
    return pre;
}

// The march of the step of the state under `directory` on the share files under `shares`. Alone, it names the first
// boundary over its limit and returns whether there is none; chained, it gives the proxy's token and the logits'
// KL against each reference set's. Its Reindex layers select by `rule` (Dsv41MarchCandidates).
bool dsv41_march(const std::string &directory, const std::string &shares, bool chained, Dsv41MarchCandidates rule,
                 uint32_t hc_planes, Dsv41HcSquares hc_squares) {
    constexpr uint64_t dim = TT_DSV41_DIM, mhc = TT_DSV41_MHC_STREAMS;
    Dsv41MarchUser user{dsv41_read_state(directory), 0u, {}, {}, {}, rule, {}, hc_planes, hc_squares};
    user.position = uint32_t(user.state.tokens.size() - 1u);
    user.entries.resize(user.state.sources.size());
    user.keys.resize(user.state.sources.size());
    user.selected.resize(user.state.sources.size());
    const SafetensorsSet dump(dsv41_state_decode(directory, dsv41_state_device_set).c_str());
    std::printf("dsv41 march, %s%s: position %u, token %u, against decode-%s\n",
                chained ? "chained from the embedding row" : "each layer alone from the dump's inputs",
                rule == Dsv41MarchCandidates::none
                    ? ""
                    : (rule == Dsv41MarchCandidates::own ? ", the Reindex layers inside the candidate blocks"
                                                         : ", the Reindex layers inside the reference's blocks"),
                user.position, user.state.tokens.back(), dsv41_state_device_set);
    if (hc_planes != 0u) {
        std::printf("the sites' hc_fn dots on the FPU, hc_fn's leading %u planes, a row's sum of squares %s\n",
                    hc_planes,
                    hc_squares == Dsv41HcSquares::site ? "from the totals of the site that made its streams"
                                                       : "in a summer's dots' order");
    }

    std::vector<float> streams = dsv41_march_start(shares, user.state.tokens.back());
    std::array<float, TT_DSV41_MHC_STREAMS> pre = dsv41_march_start_pre();

    std::vector<Dsv41MarchBoundary> boundaries;
    std::string first_over;
    uint32_t same_routes = 0;
    const auto note = [&](const Dsv41MarchLines &lines, const std::string &where) {
        for (const Dsv41MarchLine &line : lines) {
            const bool over = line.limit != 0.0 && line.error.relative_rms() > line.limit;
            std::printf("%-6s %-32s %10.4f %12.3g%s\n", where.c_str(), line.name.c_str(),
                        100.0 * line.error.relative_rms(), line.error.max_abs, over ? "  over" : "");
            if (over && first_over.empty()) {
                char text[160];
                std::snprintf(text, sizeof(text), "%s %s: %.4f%%, limit %.4f%%", where.c_str(), line.name.c_str(),
                              100.0 * line.error.relative_rms(), 100.0 * line.limit);
                first_over = text;
            }
        }
    };
    std::printf("%-6s %-32s %10s %12s\n", "layer", "boundary", "rel RMS %", "max abs");
    for (uint32_t layer = 0; layer < dsv41_dram_layers; ++layer) {
        const std::string l = "L" + std::to_string(layer) + ".";
        if (!chained) {
            const bool engram = dump.find(l + "engram.in.streams") != nullptr;
            streams = dsv41_row_bf16(dump, l + (engram ? "engram.in.streams" : "in.streams"), {1, mhc, dim});
            const std::vector<float> in_pre = dsv41_row_f32(dump, l + "in.pre", {1, mhc});
            std::copy(in_pre.begin(), in_pre.end(), pre.begin());
        }
        Dsv41MarchOut out = dsv41_march_layer(shares, dump, layer, chained, user, std::move(streams), pre, nullptr);
        note(out.lines, "L" + std::to_string(layer));
        dsv41_march_collect(boundaries, out.lines, layer);
        same_routes += out.same_route;
        std::printf("L%-5u route: %s the reference's 6 experts\n", layer,
                    out.same_route ? "chooses" : "does not choose");
        if (out.misses) {
            std::printf(
                "L%-5u select: %u entries of %u apart from the reference's, the farthest %.4f%% of the cut from it, "
                "%u of them outside the reference's candidate blocks\n",
                layer, out.misses->count, TT_DSV41_SELECT_TOP, 100.0 * out.misses->margin, out.misses->unscored);
            dsv41_march_print_staged(layer, out.staged);
            dsv41_march_print_emit(layer, out.words);
        }
        std::fflush(stdout);
        streams = std::move(out.streams);
        pre = out.pre;
    }
    if (!chained) {
        const std::string l = "L" + std::to_string(dsv41_dram_layers - 1u) + ".";
        streams = dsv41_row_bf16(dump, l + "out.streams", {1, mhc, dim});
        const std::vector<float> out_pre = dsv41_row_f32(dump, l + "out.pre", {1, mhc});
        std::copy(out_pre.begin(), out_pre.end(), pre.begin());
    }
    const Dsv41MarchEnd end =
        dsv41_march_end(dsv41_march_end_weights(shares, dsv41_final_norm_layer), std::move(streams), pre.data());
    Dsv41MarchLines lines;
    dsv41_march_add(lines, "final norm's output", chained ? 0.0 : march_record,
                    dsv41_row_bf16(dump, "final.x", {1, dim}), end.xn);
    dsv41_march_add(lines, "logits", chained ? 0.0 : march_logits,
                    dsv41_row_f32(dump, "final.logits", {1, dsv41_dram_vocab}), end.logits);
    note(lines, "end");
    dsv41_march_collect(boundaries, lines, dsv41_dram_layers);

    dsv41_march_summary(boundaries);
    std::printf("routes: %u of %u layers choose the reference's 6 experts\n", same_routes, dsv41_dram_layers);
    dsv41_march_tokens(directory, end.logits, true);
    if (chained) {
        return true;
    }
    std::printf("first boundary over its limit: %s\n", first_over.empty() ? "none" : first_over.c_str());
    return first_over.empty();
}

// The device's row by layer (the step bench's --state, once its check launch matched the proxy's chain bit for
// bit): `passes` are that chain's streams of the state's user's first row, pass p's what layer p takes in, and
// `selections` what its units took. Each layer is marched from the device's own streams in, chained inside the
// layer, with the bench's park and the device's selections in its units' order (the march's own are key
// descending, the device's as its collects deliver them, and the core's sums round by the order): its boundaries
// against the dump say where the device's row leaves the reference's, and its streams out are to be the device's
// bit for bit, so every boundary is the device's own. With `ended` the launch's last pass was the step's end, and
// the device's last streams go through the final norm and the head on the host. With `head` the launch went on
// to the head: the row's logits as the device left them and its user's commit, the step's token on the device.
// Without `ids` no token id is printed: the state's last token, the sets' top tokens and the commit's are left out.
// Skipped for a state with no reference step (dsv41_state_unreferenced).
void dsv41_state_march(const Dsv41BenchState &state, const Dsv41RowPasses &passes, const Dsv41Selections &selections,
                       bool ended, const Dsv41HeadRowOut *head, bool ids) {
    constexpr uint64_t dim = TT_DSV41_DIM, mhc = TT_DSV41_MHC_STREAMS;
    if (passes.streams.empty() || passes.streams[0].empty()) {
        throw std::runtime_error("dsv41 step: the state's user's first row is not among the rows the chain checked");
    }
    if (dsv41_state_unreferenced(state.directory, "the march of the device's row against the reference's")) {
        return;
    }
    // The reference's step takes Engram's adds, and a launch without the lookups parks no row for them.
    if (!(dsv41_bench_step_ends & TT_DSV41_STEP_ENGRAM)) {
        std::printf("dsv41 state: the launch runs no lookups (--no-lookups): the march of the device's row against "
                    "the reference's skipped\n");
        return;
    }
    Dsv41MarchUser user{
        state.user,          uint32_t(state.user.tokens.size() - 1u), {}, {}, {}, Dsv41MarchCandidates::none, {}, 0u,
        Dsv41HcSquares::dots};
    user.entries.resize(user.state.sources.size());
    user.keys.resize(user.state.sources.size());
    user.selected.resize(user.state.sources.size());
    const SafetensorsSet dump(dsv41_state_decode(state.directory, dsv41_state_device_set).c_str());
    std::printf("dsv41 state: the device's row at position %u%s, by layer against decode-%s\n", user.position,
                dsv41_march_ids(&user.state.tokens.back(), 1, ids).c_str(), dsv41_state_device_set);
    std::printf("%-6s %14s %14s %12s %6s %s\n", "layer", "out, ref. %", "out, march %", "max abs", "route",
                "selections apart from the ref.'s (farthest, % of the cut), the select's from the units'");
    std::vector<Dsv41MarchBoundary> boundaries;
    uint32_t same_routes = 0;
    for (uint32_t layer = 0; layer + 1u < passes.streams.size(); ++layer) {
        const auto taken = selections.find({0u, passes.row, layer});
        const Dsv41MarchDevice device{state.park, taken == selections.end() ? nullptr : &taken->second};
        Dsv41MarchOut out =
            dsv41_march_layer(state.shares, dump, layer, true, user, passes.streams[layer], passes.pre[layer], &device);
        const std::vector<float> &left = passes.streams[layer + 1u];
        Dsv41MarchLines ends;
        dsv41_march_add(ends, "device's streams out", 0.0,
                        dsv41_row_bf16(dump, "L" + std::to_string(layer) + ".out.streams", {1, mhc, dim}), left);
        dsv41_march_add(ends, "march's streams out, the device's", 0.0, left, out.streams);
        dsv41_march_add(ends, "march's next pre, the device's", 0.0,
                        std::vector<float>(passes.pre[layer + 1u].begin(), passes.pre[layer + 1u].end()),
                        std::vector<float>(out.pre.begin(), out.pre.end()));
        std::printf("L%-5u %14.4f %14.6f %12.3g %6s", layer, 100.0 * ends[0].error.relative_rms(),
                    100.0 * ends[1].error.relative_rms(), ends[1].error.max_abs, out.same_route ? "same" : "other");
        if (out.misses) {
            std::printf(" %u (%.4f), %u", out.misses->count, 100.0 * out.misses->margin, out.taken_apart);
        }
        std::printf("\n");
        same_routes += out.same_route;
        out.lines.insert(out.lines.end(), ends.begin(), ends.end());
        dsv41_march_collect(boundaries, out.lines, layer);
    }
    dsv41_march_summary(boundaries);
    std::printf("routes: %u of %zu layers choose the reference's 6 experts\n", same_routes, passes.streams.size() - 1u);
    if (!ended) {
        return;
    }
    const Dsv41MarchEnd end = dsv41_march_end(dsv41_march_end_weights(state.shares, dsv41_final_norm_layer),
                                              passes.streams.back(), passes.pre.back().data());
    Dsv41MarchLines lines;
    dsv41_march_add(lines, "final norm's output", 0.0, dsv41_row_bf16(dump, "final.x", {1, dim}), end.xn);
    dsv41_march_add(lines, "logits", 0.0, dsv41_row_f32(dump, "final.logits", {1, dsv41_dram_vocab}), end.logits);
    std::printf("the device's last streams through the final norm and the head on the host: final norm's output "
                "%.4f%%, logits %.4f%% from the reference's\n",
                100.0 * lines[0].error.relative_rms(), 100.0 * lines[1].error.relative_rms());
    dsv41_march_tokens(state.directory, end.logits, ids);
    if (!head) {
        return;
    }
    const std::vector<float> reference = dsv41_row_f32(dump, "final.logits", {1, dsv41_dram_vocab});
    dsv41_march_add(lines, "device's logits", 0.0, reference, head->logits);
    dsv41_march_add(lines, "device's logits, the host's head's", 0.0, end.logits, head->logits);
    const size_t committed = std::min<size_t>(size_t(head->commit.n) + 1u, TT_DSV41_COMMIT_TOKENS);
    std::printf("\nthe device's own logits of the row (its block's members' tiles times the norm's scale, read back): "
                "%.4f%% from the reference's, %.6f%% from the host's head on its streams (max abs %.3g); its user "
                "commits n %u%s\n",
                100.0 * lines[2].error.relative_rms(), 100.0 * lines[3].error.relative_rms(), lines[3].error.max_abs,
                head->commit.n, dsv41_march_ids(head->commit.token, committed, ids).c_str());
    dsv41_march_tokens(state.directory, head->logits, ids);
}

// Random rows through the core and the select against the plain sums in double on the values the device holds: what
// the units', the mergers' and the scan's arithmetic cost, and that the march lays every key, selection and score
// where its proxies read them (a misplaced one is off by order 1).
void dsv41_march_test() {
    constexpr uint32_t position = 3071, entries = 700, heads = TT_DSV41_HEADS, dims = TT_DSV41_HEAD_DIM;
    std::mt19937 random(1703u);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    const auto rows = [&](size_t count) {
        std::vector<float> v(count);
        for (float &x : v) {
            x = bf16_to_fp32(fp32_to_bf16(normal(random)));
        }
        return v;
    };
    const std::vector<uint8_t> window = dsv41_state_window(rows(size_t(TT_DSV41_WINDOW) * dims), position);
    const std::vector<uint8_t> kv = dsv41_state_bfp4(rows(size_t(entries) * dims), dims);
    const std::vector<uint8_t> entry = dsv41_march_window_entry(rows(dims));
    const std::vector<float> q = rows(size_t(heads) * dims);
    std::vector<uint16_t> q_bits(q.size());
    std::transform(q.begin(), q.end(), q_bits.begin(), fp32_to_bf16);
    std::vector<uint32_t> all(entries);
    std::iota(all.begin(), all.end(), 0u);
    std::shuffle(all.begin(), all.end(), random);
    std::vector<uint32_t> selected(all.begin(), all.begin() + TT_DSV41_SELECT_TOP);
    std::sort(selected.begin(), selected.end());
    std::vector<uint32_t> sinks(heads * 16u);
    for (uint32_t h = 0; h < heads; ++h) {
        std::fill_n(sinks.begin() + h * 16u, 16u, std::bit_cast<uint32_t>(float(int32_t(random() % 33u) - 16) / 8.0f));
    }
    const std::vector<float> o = dsv41_march_o(dsv41_march_core(
        dsv41_march_q(q_bits.data()), TT_DSV41_ATTN_SCALE_BITS, dsv41_march_seen(window, entry, position),
        dsv41_rope_plain, position, selected, sinks, [&](uint32_t e) {
            return std::span<const uint8_t>(&kv[size_t(e) * TT_DSV41_KV_ENTRY_BYTES], TT_DSV41_KV_ENTRY_BYTES);
        }));
    // The keys a row at `position` sees: its window's last positions, itself, its selections.
    std::vector<std::vector<float>> keys;
    for (uint32_t p = position + 1u - TT_DSV41_WINDOW; p < position; ++p) {
        keys.emplace_back(dims);
        for (uint32_t d = 0; d < dims; ++d) {
            keys.back()[d] = dsv41_state_window_value(window, p, d);
        }
    }
    keys.emplace_back(dims);
    dsv41_row_entry_values(entry, keys.back().data());
    for (const uint32_t e : selected) {
        keys.emplace_back(dims);
        for (uint32_t d = 0; d < dims; ++d) {
            keys.back()[d] = dsv41_state_bfp4_value(kv, dims, e, d);
        }
    }
    const double scale = 1.0 / std::sqrt(double(dims));
    std::vector<float> want(o.size());
    for (uint32_t h = 0; h < heads; ++h) {
        std::vector<double> score(keys.size());
        for (size_t j = 0; j < keys.size(); ++j) {
            score[j] = scale * std::inner_product(keys[j].begin(), keys[j].end(), q.begin() + h * dims, 0.0);
        }
        const double sink = double(std::bit_cast<float>(sinks[h * 16u])) * std::log(2.0);
        const double most = std::max(sink, *std::max_element(score.begin(), score.end()));
        double sum = std::exp(sink - most);
        for (const double s : score) {
            sum += std::exp(s - most);
        }
        std::vector<double> head(dims);
        for (size_t j = 0; j < keys.size(); ++j) {
            const double p = std::exp(score[j] - most) / sum;
            for (uint32_t d = 0; d < dims; ++d) {
                head[d] += p * double(keys[j][d]);
            }
        }
        std::transform(head.begin(), head.end(), want.begin() + h * dims, [](double v) { return float(v); });
    }
    float rope[row_rope_values];
    ::dsv41_rope_row(dsv41_rope_plain, position, rope);
    QuantError core;
    core.add(dsv41_march_unrotated(want, rope).data(), o.data(), o.size());

    // The select: a row's index q through its groups' BFP4 and its weights against `entries` random keys, the plain
    // sums on the q before its pack.
    constexpr uint32_t index_heads = TT_DSV41_INDEX_HEADS, index_dim = TT_DSV41_INDEX_DIM, jobs = TT_DSV41_INDEX_Q_JOBS,
                       tiles = TT_DSV41_SHARED_TILES;
    Dsv41RowQkv a{};
    a.index_q.resize(size_t(index_heads) * jobs * 9u);
    std::vector<float> index_q(size_t(index_heads) * index_dim), weights(index_heads);
    for (uint32_t at = 0; at < index_heads * jobs; ++at) {
        // Group (place p, job c, tile t) holds head p tiles + t's dims 16 c on.
        const uint32_t p = at / (jobs * tiles), c = at / tiles % jobs, t = at % tiles;
        float y[16];
        std::generate(y, y + 16, [&] { return normal(random); });
        std::copy(y, y + 16, &index_q[(p * tiles + t) * index_dim + c * 16u]);
        dsv41_bfp_round_proxy(y, 3u);
        dsv41_bfp4_pack16_proxy(y, &a.index_q[at * 9u], &a.index_q[at * 9u + 1u]);
    }
    for (uint32_t h = 0; h < index_heads; ++h) {
        weights[h] = bf16_to_fp32(fp32_to_bf16(normal(random) / 64.0f));
        a.index_w.push_back(std::bit_cast<uint32_t>(weights[h]));
    }
    const std::vector<uint8_t> index_keys = dsv41_state_bfp4(rows(size_t(entries) * index_dim), index_dim);
    const Dsv41MarchSelect select = dsv41_march_select(
        a, entries,
        [&](uint32_t e) {
            return std::span<const uint8_t>(&index_keys[size_t(e) * dsv41_state_key_bytes], dsv41_state_key_bytes);
        },
        nullptr);
    std::vector<float> plain(entries), scored(entries);
    for (uint32_t e = 0; e < entries; ++e) {
        double sum = 0.0;
        for (uint32_t h = 0; h < index_heads; ++h) {
            double dot = 0.0;
            for (uint32_t d = 0; d < index_dim; ++d) {
                dot += double(index_q[h * index_dim + d]) * double(dsv41_state_bfp4_value(index_keys, index_dim, e, d));
            }
            sum += double(weights[h]) * std::max(dot, 0.0);
        }
        plain[e] = float(sum);
        scored[e] = std::bit_cast<float>(select.words[e]);
    }
    QuantError scores;
    scores.add(plain.data(), scored.data(), entries);
    std::vector<uint32_t> order(entries);
    std::iota(order.begin(), order.end(), 0u);
    std::sort(order.begin(), order.end(), [&](uint32_t x, uint32_t y) { return plain[x] > plain[y]; });
    order.resize(TT_DSV41_SELECT_TOP);
    const Dsv41MarchMisses misses = dsv41_march_misses(order, select.top, plain);
    std::printf("dsv41 march test: the core's o %.4f%% from the plain sums, the scan's scores %.4f%%; %u of %u "
                "selections apart, within %.4f%% of the cut\n",
                100.0 * core.relative_rms(), 100.0 * scores.relative_rms(), misses.count, TT_DSV41_SELECT_TOP,
                100.0 * misses.margin);
    if (core.relative_rms() > march_core || scores.relative_rms() > march_scores || misses.margin > march_scores) {
        throw std::runtime_error("dsv41 march: the core or the select differs from the plain sums by more than its "
                                 "proxies' approximations");
    }
    // The select's one statistic, a shard's survivors of a row against its collect's region, at its named worst
    // case: scores hot once a period of the shards' stripe, so that one shard
    // holds every hot entry and stages them all at the others' tau. Printed, not held: nothing truncates a shard
    // to its best TT_DSV41_SELECT_SHARD_SURVIVORS yet, and the device fails such a row by name.
    constexpr uint32_t long_entries = 94837u, period = TT_DSV41_BLOCK_CHIPS * TT_DSV41_INDEX_CHUNK_KEYS;
    std::vector<uint32_t> periodic(long_entries);
    for (uint32_t e = 0; e < long_entries; ++e) {
        periodic[e] = std::bit_cast<uint32_t>(normal(random) + (e % period < TT_DSV41_INDEX_CHUNK_KEYS ? 4.0f : 0.0f));
    }
    const Dsv41MarchStaged hot = dsv41_march_staged(periodic, 0u).value();
    std::printf("dsv41 march test: %u scores hot with a period of %u entries stage %u of a row on one shard (a "
                "collect's region holds %u), %u in the row\n",
                long_entries, period, hot.shard, TT_DSV41_SELECT_SHARD_SURVIVORS, hot.row);
}

} // namespace

int dsv41_march_main(int argc, char **argv) {
    try {
        if (argc == 3 && std::string(argv[2]) == "--test") {
            dsv41_march_test();
            return 0;
        }
        // The dots' form, the line's last words: the FPU's on 1 to TT_DSV41_HC_PLANES of hc_fn's planes, and after
        // them --site-squares for a row's sum of squares from the totals of the site that made its streams
        // (Dsv41HcSquares::site, a dot member's), in place of a summer's dots' order.
        uint32_t hc_planes = 0;
        Dsv41HcSquares hc_squares = Dsv41HcSquares::dots;
        if (argc >= 8 && std::string(argv[argc - 1]) == "--site-squares" &&
            std::string(argv[argc - 3]) == "--hc-dots-fpu") {
            hc_squares = Dsv41HcSquares::site;
            --argc;
        }
        if (argc >= 7 && std::string(argv[argc - 2]) == "--hc-dots-fpu") {
            const char *end = argv[argc - 1] + std::strlen(argv[argc - 1]);
            const bool number = std::from_chars(argv[argc - 1], end, hc_planes).ptr == end;
            hc_planes = number && hc_planes <= TT_DSV41_HC_PLANES ? hc_planes : 0u;
            argc = hc_planes != 0u ? argc - 2 : 0;
        }
        const std::string mode = argc == 5 || argc == 6 ? argv[4] : "";
        const std::string blocks = argc == 6 ? argv[5] : "";
        if ((mode != "--alone" && mode != "--chain") ||
            (blocks != "" && blocks != "--candidates" && blocks != "--reference-candidates")) {
            std::fprintf(stderr, "usage: tt-lab dsv41-march --test\n"
                                 "       tt-lab dsv41-march STATE_DIR SHARES_DIR (--alone | --chain) "
                                 "[--candidates | --reference-candidates] [--hc-dots-fpu PLANES "
                                 "[--site-squares]]\n");
            return 2;
        }
        const Dsv41MarchCandidates rule =
            blocks == "" ? Dsv41MarchCandidates::none
                         : (blocks == "--candidates" ? Dsv41MarchCandidates::own : Dsv41MarchCandidates::reference);
        return dsv41_march(argv[2], argv[3], mode == "--chain", rule, hc_planes, hc_squares) ? 0 : 1;
    } catch (const std::exception &error) {
        std::fprintf(stderr, "error: %s\n", error.what());
        return 1;
    }
}

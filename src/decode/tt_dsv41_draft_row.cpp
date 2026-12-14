// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// The drafter's row function: a draft
// step's block of one user through the drafter in the device's arithmetic, on the release's weights from the share
// files (the stages as the layer slots past the backbone's, the ring matrices' set), the device proxy of a
// real-weight draft launch: a start, a pass a stage over the stage's ring, the end under the drafter's norm, and the
// Markov head's turns that make the drafts.
// Host only. Like the march it computes nothing itself: each step is the proxy the device benches match bit for bit,
// and one stage function runs two ways against the reference's dump (tools/dsv41_draft.py dump), alone and chained.
// Included by tt_backend.cpp after the march, whose layer's pieces it shares.

namespace {

// A draft step's block of one user: its rows' streams ([row][stream][TT_DSV41_DIM]) and the mix each row's next
// collapse takes. `position` is the user's position word, its first row's: row j is at `position` + j, and the
// user's rings hold the positions before `position`. `shown`: its first rows, which every row sees on the append
// tile: all of them, or a pair's block (dsv41_draft_block_rows), whose slot B's rows past it see it and are seen by
// none.
struct Dsv41DraftBlock {
    uint32_t position, shown;
    std::vector<std::vector<float>> streams;
    std::vector<std::array<float, TT_DSV41_MHC_STREAMS>> pre;
};

// A block's start: its anchor's embedding row, then the noise token's for its other rows, each under the start's
// mix.
Dsv41DraftBlock dsv41_draft_start(const std::string &shares, uint32_t position, uint32_t anchor, uint32_t rows) {
    if (rows == 0u || rows > TT_MVMUL_TILE_DIM) {
        throw std::runtime_error("dsv41 draft row: a block of " + std::to_string(rows) +
                                 " rows, not 1 to the append tile's " + std::to_string(TT_MVMUL_TILE_DIM));
    }
    Dsv41DraftBlock block{position,
                          rows,
                          {dsv41_march_start(shares, anchor)},
                          std::vector<std::array<float, TT_DSV41_MHC_STREAMS>>(rows, dsv41_march_start_pre())};
    block.streams.resize(rows, dsv41_march_start(shares, TT_DSV41_DRAFT_NOISE_TOKEN));
    return block;
}

// What a draft step's rows see in a stage's pass, every row of a block the same (dsv41_draft_row_runs): the user's
// ring of the stage, the positions before its position word `position`, and every row the block shows on the append
// tile (`entries`, those rows' window entries in turn).
Dsv41MarchSeen dsv41_draft_seen(const std::vector<uint8_t> &ring, const std::vector<std::vector<uint8_t>> &entries,
                                uint32_t position) {
    std::vector<const std::vector<uint8_t> *> shown;
    for (const std::vector<uint8_t> &entry : entries) {
        shown.push_back(&entry);
    }
    return {{dsv41_attn_section(ring, TT_DSV41_WINDOW_TILES),
             dsv41_attn_section(dsv41_append_tile(shown), TT_DSV41_APPEND_TILES)},
            dsv41_draft_row_runs(position, uint32_t(entries.size()))};
}

// A draft step's row has no selections: its core asks for no entry of a main KV.
std::span<const uint8_t> dsv41_draft_no_entry(uint32_t entry) {
    throw std::logic_error("dsv41 draft row: a block's row asked for main KV entry " + std::to_string(entry));
}

// The ring matrices' set under `shares` and each stage's kv_norm weight (Dsv41DraftRingWeights).
Dsv41DraftRingWeights dsv41_draft_ring_weights(const std::string &shares) {
    constexpr uint32_t stages = TT_DSV41_DRAFT_STAGES, places = TT_DSV41_BLOCK_CHIPS;
    Dsv41DraftRingWeights w{std::vector<Dsv41SrcA>(stages * places), {}};
    host_parallel(w.srca.size(), [&](size_t at) {
        const std::vector<uint8_t> sections =
            dsv41_read_parts(dsv41_rings_directory(shares) + "/" + dsv41_rings_name(uint32_t(at % places)),
                             dsv41_rings_record(uint32_t(at / places)), 0, TT_DSV41_RINGS_PARTS);
        w.srca[at] = dsv41_shared_srca(sections.data(), TT_DSV41_MEANS_SECTIONS, TT_DSV41_ENGRAM_ROW_CHUNKS);
    });
    for (uint32_t stage = 0; stage < stages; ++stage) {
        w.kv_norm.push_back(dsv41_share_layer_tables(shares, dsv41_dram_layers + stage).kv_norm);
    }
    return w;
}

// A main row's kv of the stages' rings as a verify makes it, [stage][TT_DSV41_HEAD_DIM] BF16 values: the row's
// means of the backbone's three target layers' inputs (`means`, [target][TT_DSV41_DIM] BF16 values) as its summers
// pack them, through each stage's ring matrix on the wkv role (dsv41_rings_park_expected's order). No position is in
// it.
std::vector<uint16_t> dsv41_draft_ring_kv(const Dsv41DraftRingWeights &w, const float *means) {
    constexpr uint32_t stages = TT_DSV41_DRAFT_STAGES, places = TT_DSV41_BLOCK_CHIPS,
                       columns = TT_DSV41_ENGRAM_PARK_ROW_BYTES / 2u,
                       k_chunks = stages * TT_DSV41_DIM / TT_MVMUL_TILE_DIM;
    std::vector<uint8_t> rows(stages * TT_DSV41_ROW_BYTES);
    for (uint32_t target = 0; target < stages; ++target) {
        dsv41_pack_row(means + target * TT_DSV41_DIM, &rows[target * TT_DSV41_ROW_BYTES]);
    }
    const std::vector<uint16_t> x = dsv41_rings_x(rows, 1u, 0u);
    std::vector<uint16_t> kv(stages * TT_DSV41_HEAD_DIM);
    host_parallel(stages * places,
                  [&](size_t at) { dsv41_wkv_job_expected(w.srca[at], k_chunks, x.data(), &kv[at * columns]); });
    return kv;
}

// A main position's entries of the stages' rings as a verify makes them: its means' kv (dsv41_draft_ring_kv)
// through the ring rows' writer (dsv41_ring_entry_expected) at `position`. An entry a stage.
std::vector<std::vector<uint8_t>> dsv41_draft_ring_entries(const Dsv41DraftRingWeights &w, const float *means,
                                                           uint32_t position) {
    const std::vector<uint16_t> kv = dsv41_draft_ring_kv(w, means);
    std::vector<std::vector<uint8_t>> entries;
    for (uint32_t stage = 0; stage < TT_DSV41_DRAFT_STAGES; ++stage) {
        entries.push_back(dsv41_ring_entry_expected(&kv[stage * TT_DSV41_HEAD_DIM], w.kv_norm[stage].data(), position));
    }
    return entries;
}

// The reference's records of a stage's pass (tools/dsv41_draft.py dump: `prefix` is "S<step>.L<layer slot>."), and
// how the pass is held to them: alone, each component past a hand-off goes on from the dump's rows and its boundary
// has its class's limit (the march's); chained, the pass goes on from its own and the lines are distances.
struct Dsv41DraftWant {
    const SafetensorsSet &dump;
    std::string prefix;
    bool alone;
};

// What a stage's pass leaves: the block's streams and next mixes, its rows' streams after the attention site's
// expand (what the FFN site's mix is made from: a launch's end compares the mix from them, dsv41_compare_end's
// `before`), its rows' routes, and against a reference its boundaries and the rows whose route is the reference's.
struct Dsv41DraftStageOut {
    Dsv41DraftBlock block;
    std::vector<std::vector<float>> attended;
    std::vector<TtDsv41Route> routes;
    Dsv41MarchLines lines;
    uint32_t same_routes;
};

// `rows` rows' values, row r's `of`(r), in turn.
template<typename Of> std::vector<float> dsv41_draft_joined(size_t rows, Of of) {
    std::vector<float> all;
    for (size_t r = 0; r < rows; ++r) {
        const std::vector<float> row = of(r);
        all.insert(all.end(), row.begin(), row.end());
    }
    return all;
}

// A stage's experts' values of a row's router slots (dsv41_stage_gate's layout).
std::vector<float> dsv41_draft_experts_of(const std::vector<float> &slots) {
    std::vector<float> experts(TT_DSV41_DRAFT_EXPERTS);
    for (uint32_t e = 0; e < TT_DSV41_DRAFT_EXPERTS; ++e) {
        experts[e] = slots[dsv41_stage_router_slot(e)];
    }
    return experts;
}

// The reference's routes of a stage's pass of `n` rows.
std::vector<TtDsv41Route> dsv41_draft_routes(const Dsv41DraftWant &want, uint64_t n) {
    constexpr uint64_t top = TT_DSV41_DRAFT_TOP_K;
    const std::vector<int64_t> experts =
        dsv41_row_as<int64_t>(dsv41_row_read(want.dump, want.prefix + "ffn.route.experts", st_i64, {n, top}));
    const std::vector<float> weights = dsv41_row_f32(want.dump, want.prefix + "ffn.route.weights", {n, top});
    std::vector<TtDsv41Route> routes(n);
    for (uint64_t at = 0; at < n * top; ++at) {
        routes[at / top].expert[at % top] = uint32_t(experts[at]);
        routes[at / top].weight[at % top] = weights[at];
    }
    return routes;
}

bool dsv41_draft_same_route(const TtDsv41Route &a, const TtDsv41Route &b) {
    return std::set<uint32_t>(a.expert, a.expert + TT_DSV41_DRAFT_TOP_K) ==
           std::set<uint32_t>(b.expert, b.expert + TT_DSV41_DRAFT_TOP_K);
}

// Route `ours`'s weights in the rank order of `theirs`, a route of the same experts.
std::vector<float> dsv41_draft_weights_as(const TtDsv41Route &theirs, const TtDsv41Route &ours) {
    std::vector<float> weights;
    for (uint32_t k = 0; k < TT_DSV41_DRAFT_TOP_K; ++k) {
        const uint32_t *at = std::find(ours.expert, ours.expert + TT_DSV41_DRAFT_TOP_K, theirs.expert[k]);
        weights.push_back(ours.weight[at - ours.expert]);
    }
    return weights;
}

// A drafter stage's pass (the layer slot of `m`, dsv41_march_weights') over one user's block `in`, in the release's
// order (inference/model.py, DSparkBlock.forward) as a draft launch's pass runs it: each row's collapse and
// attention site, its q and kv under the plain RoPE at its position, the core over the stage's ring `ring` (a
// window's bytes, the user's positions before the block) and every row of the block, wo_a and wo_b, the FFN site,
// the stage's own gate, experts and shared expert, and the FFN site's expand. Without `want` it is the launch's
// proxy; with it each boundary is a line against the reference's record. With `idle` the block is an idle chip's of
// a looped launch's draft step: its rows take no expert (dsv41_march_ffn).
Dsv41DraftStageOut dsv41_draft_stage(const Dsv41MarchWeights &m, const std::vector<uint8_t> &ring,
                                     const Dsv41DraftBlock &in, const Dsv41DraftWant *want, bool idle) {
    constexpr uint64_t dim = TT_DSV41_DIM, mhc = TT_DSV41_MHC_STREAMS, top = TT_DSV41_DRAFT_TOP_K,
                       experts = TT_DSV41_DRAFT_EXPERTS, heads = TT_DSV41_HEADS, head_dim = TT_DSV41_HEAD_DIM,
                       inter = TT_DSV41_EXPERT_INTER, places = TT_DSV41_BLOCK_CHIPS;
    if (m.w.layer < dsv41_dram_layers || m.w.compress_ratio != 0u) {
        throw std::runtime_error("dsv41 draft row: layer slot " + std::to_string(m.w.layer) + " is no drafter stage's");
    }
    const uint64_t n = in.streams.size();
    const bool alone = want && want->alone;
    Dsv41DraftStageOut out{{in.position, in.shown, std::vector<std::vector<float>>(n), in.pre}, {}, {}, {}, 0u};
    const auto record = [&](const char *name, std::initializer_list<uint64_t> shape) {
        return dsv41_row_record(want->dump, want->prefix + name, shape);
    };
    // A boundary's line where there is a reference: `theirs`() its rows there.
    const auto add = [&](const char *name, double limit, const std::vector<float> &ours, const auto &theirs) {
        if (want) {
            dsv41_march_add(out.lines, name, alone ? limit : 0.0, theirs(), ours);
        }
    };
    const auto joined = [&](const auto &of) { return dsv41_draft_joined(n, of); };
    const auto slice = [](const std::vector<float> &rows, size_t r, size_t each) {
        return std::vector<float>(rows.begin() + long(r * each), rows.begin() + long((r + 1) * each));
    };

    std::vector<Dsv41RowOut> rows(n);
    Dsv41RowHalfIn half{n, in.position, {}, {}, std::vector<float>(n * row_rope_values), {}};
    for (uint64_t r = 0; r < n; ++r) {
        rows[r] = dsv41_row_to_attention(m.w, in.streams[r].data(), in.pre[r].data());
        half.x.insert(half.x.end(), rows[r].attn_x.begin(), rows[r].attn_x.end());
        half.scale.push_back(rows[r].attn_scale);
        ::dsv41_rope_row(dsv41_rope_plain, in.position + uint32_t(r), &half.rope[r * row_rope_values]);
    }
    add("attention's input, normed", march_record, joined([&](size_t r) { return rows[r].attn_xn; }),
        [&] { return record("attn.xn", {n, dim}); });
    add("attention site's mix", march_exact, joined([&](size_t r) { return dsv41_march_mix(rows[r].attn_mix); }),
        [&] { return dsv41_row_mixes(want->dump, want->prefix + "attn", n); });

    if (alone) {
        half.o = record("attn.o_in", {n, places, row_o_values / places});
    }
    const Dsv41RowQkv a = dsv41_row_qkv(m.sections, m.w, half);
    Dsv41RowHalf got = dsv41_row_half(a, m.w, half);
    // The block's rows of what the reference attends: after its ring's.
    const auto block_kv = [&] {
        const std::vector<float> seen = record("attn.kv", {TT_DSV41_WINDOW + n, head_dim});
        return std::vector<float>(seen.begin() + long(TT_DSV41_WINDOW * head_dim), seen.end());
    };
    const std::vector<float> their_kv = alone ? block_kv() : std::vector<float>{};
    std::vector<std::vector<uint8_t>> entries(n);
    for (uint64_t r = 0; r < n; ++r) {
        const std::vector<float> rope = slice(half.rope, r, row_rope_values);
        entries[r] = alone ? dsv41_march_window_entry(slice(their_kv, r, head_dim))
                           : dsv41_window_entry_expected(&a.kv[r * head_dim], m.w.kv_norm.data(),
                                                         dsv41_merge_rope_rows(rope).data());
    }

    // The core: on the reference's q, already under q_norm's scale, when alone.
    std::vector<uint16_t> q = a.q;
    if (alone) {
        const std::vector<float> their_q = record("attn.q", {n, heads, head_dim});
        std::transform(their_q.begin(), their_q.end(), q.begin(), fp32_to_bf16);
    }
    const Dsv41MarchSeen seen = dsv41_draft_seen(ring, {entries.begin(), entries.begin() + in.shown}, in.position);
    std::vector<std::vector<uint16_t>> o(n);
    host_parallel(n, [&](size_t r) {
        const uint32_t scale_bits =
            alone ? TT_DSV41_ATTN_SCALE_BITS : dsv41_row_scale_expected(&a.squares[r * places * TT_DSV41_QKV_Q_A_JOBS]);
        o[r] = dsv41_march_core(dsv41_march_q(&q[r * heads * head_dim]), scale_bits, seen, dsv41_rope_plain,
                                in.position + uint32_t(r), {}, m.sinks, dsv41_draft_no_entry);
    });
    add("attention's core o", march_core, joined([&](size_t r) { return dsv41_march_o(o[r]); }), [&] {
        const std::vector<float> theirs = record("attn.o", {n, heads, head_dim});
        return joined([&](size_t r) {
            return dsv41_march_unrotated(slice(theirs, r, heads * head_dim), &half.rope[r * row_rope_values]);
        });
    });
    std::vector<uint16_t> own_o;
    for (const std::vector<uint16_t> &row : o) {
        own_o.insert(own_o.end(), row.begin(), row.end());
    }
    dsv41_row_wo(m.sections, n, alone ? dsv41_row_o(half.o) : own_o, got);
    add(row_attn_names[attn_q_a], march_half_limits[attn_q_a], got[attn_q_a],
        [&] { return record("attn.qr", {n, TT_DSV41_Q_LORA}); });
    add(row_attn_names[attn_kv], march_half_limits[attn_kv], got[attn_kv],
        [&] { return record("attn.kv_raw", {n, head_dim}); });
    add(row_attn_names[attn_entry], march_half_limits[attn_entry], got[attn_entry], block_kv);
    add(row_attn_names[attn_q], march_half_limits[attn_q], got[attn_q],
        [&] { return record("attn.q", {n, heads, head_dim}); });
    add(row_attn_names[attn_wo_a], march_half_limits[attn_wo_a], got[attn_wo_a],
        [&] { return record("attn.wo_a", {n, places, TT_DSV41_O_RANK}); });
    add(row_attn_names[attn_y], march_half_limits[attn_y], got[attn_y], [&] { return record("attn.y", {n, dim}); });

    const std::vector<float> y = alone ? record("attn.y", {n, dim}) : got[attn_y];
    for (uint64_t r = 0; r < n; ++r) {
        dsv41_row_from_attention(m.w, &y[r * dim], rows[r]);
    }
    add("streams after the attention", march_exact, joined([&](size_t r) { return rows[r].streams; }),
        [&] { return record("attn.out.streams", {n, mhc, dim}); });
    add("FFN's input, normed", march_record, joined([&](size_t r) { return rows[r].ffn_xn; }),
        [&] { return record("ffn.xn", {n, dim}); });
    add("FFN site's mix", march_exact, joined([&](size_t r) { return dsv41_march_mix(rows[r].ffn_mix); }),
        [&] { return dsv41_row_mixes(want->dump, want->prefix + "ffn", n); });
    add("router logits", march_logits, joined([&](size_t r) { return dsv41_draft_experts_of(rows[r].route.logits); }),
        [&] { return record("ffn.route.logits", {n, experts}); });
    add("router keys (score + bias)", march_keys,
        joined([&](size_t r) { return dsv41_draft_experts_of(rows[r].route.biased); }),
        [&] { return record("ffn.route.keys", {n, experts}); });
    const std::vector<TtDsv41Route> theirs = want ? dsv41_draft_routes(*want, n) : std::vector<TtDsv41Route>{};
    // A weight is a score over the three scores' sum by the device's approximate reciprocal: the scores' class.
    std::vector<float> their_weights, own_weights;
    for (uint64_t r = 0; r < n; ++r) {
        const bool same = want && dsv41_draft_same_route(theirs[r], rows[r].route.route);
        const std::vector<float> weights =
            same ? dsv41_draft_weights_as(theirs[r], rows[r].route.route) : std::vector<float>{};
        own_weights.insert(own_weights.end(), weights.begin(), weights.end());
        their_weights.insert(their_weights.end(), theirs[r].weight, theirs[r].weight + (same ? top : 0u));
        out.same_routes += same ? 1u : 0u;
        out.routes.push_back(alone ? theirs[r] : rows[r].route.route);
        out.attended.push_back(rows[r].streams);
    }
    if (out.same_routes != 0u) {
        dsv41_march_add(out.lines, "routing weights (the ref.'s routes)", alone ? march_keys : 0.0, their_weights,
                        own_weights);
    }

    std::vector<Dsv41MarchFfn> ffn(n);
    host_parallel(
        n, [&](size_t r) { ffn[r] = dsv41_march_ffn(m, rows[r].ffn_x, rows[r].ffn_scale, out.routes[r], idle); });
    // A rank's records are the reference's route's: the row's own ranks are another order, or other experts.
    const auto ranks = [&](size_t r, const std::vector<uint16_t> &values, size_t each) {
        const std::vector<uint16_t> routed(values.begin(), values.begin() + long(top * each));
        return dsv41_row_rescaled(dsv41_row_from_bf16(routed),
                                  std::vector<float>(out.routes[r].weight, out.routes[r].weight + top));
    };
    if (alone) {
        add("routed hidden (ref.'s route)", march_one_fp8,
            joined([&](size_t r) { return ranks(r, ffn[r].hidden, inter); }),
            [&] { return record("ffn.expert_hidden", {n, top, inter}); });
        add("routed output (ref.'s route)", march_two_fp8, joined([&](size_t r) { return ranks(r, ffn[r].out, dim); }),
            [&] { return record("ffn.expert_out", {n, top, dim}); });
    }
    add("shared hidden", march_one_fp8, joined([&](size_t r) { return dsv41_row_from_bf16(ffn[r].shared_hidden); }),
        [&] { return record("ffn.shared.hidden", {n, inter}); });
    add("shared y", march_two_fp8, joined([&](size_t r) { return dsv41_row_from_bf16(ffn[r].shared); }),
        [&] { return record("ffn.shared.y", {n, dim}); });
    const std::vector<float> own_y = joined([&](size_t r) { return ffn[r].y; });
    add("FFN's y", march_two_fp8, own_y, [&] { return record("ffn.y", {n, dim}); });

    // The FFN site's expand; its collapse is the next stage's, or the end's.
    const std::vector<float> ffn_y = alone ? record("ffn.y", {n, dim}) : own_y;
    for (uint64_t r = 0; r < n; ++r) {
        std::vector<float> xw(TT_DSV41_DIM), xsq(row_chunks);
        out.block.streams[r] = rows[r].streams;
        dsv41_site_expected(m.w.norm[row_attn].data(), rows[r].ffn_mix, out.block.streams[r].data(), &ffn_y[r * dim],
                            xw.data(), xsq.data());
        std::memcpy(out.block.pre[r].data(), rows[r].ffn_mix.pre, sizeof(rows[r].ffn_mix.pre));
    }
    add("streams out", march_streams_out, joined([&](size_t r) { return out.block.streams[r]; }),
        [&] { return record("out.streams", {n, mhc, dim}); });
    return out;
}

// `read` with what it has read held: a draft step's rows read a stage's sections and strips and the head's tiles
// again and again, a stream's passes thousands of times.
template<typename... Key>
std::function<std::vector<uint8_t>(Key...)> dsv41_draft_held(std::function<std::vector<uint8_t>(Key...)> read) {
    const auto held = std::make_shared<std::map<std::tuple<Key...>, std::vector<uint8_t>>>();
    const auto lock = std::make_shared<std::mutex>();
    return [read, held, lock](Key... key) {
        {
            const std::lock_guard<std::mutex> hold(*lock);
            const auto at = held->find(std::tuple<Key...>(key...));
            if (at != held->end()) {
                return at->second;
            }
        }
        std::vector<uint8_t> bytes = read(key...);
        const std::lock_guard<std::mutex> hold(*lock);
        return held->emplace(std::tuple<Key...>(key...), std::move(bytes)).first->second;
    };
}

// A table's BF16 values by an index (a vocabulary tile's weights, a token's row), held once read.
Dsv41HeadTiles dsv41_draft_held_values(const Dsv41HeadTiles &read) {
    const auto held = dsv41_draft_held(std::function<std::vector<uint8_t>(uint32_t)>([read](uint32_t at) {
        const std::vector<uint16_t> values = read(at);
        return dsv41_table_bytes(values.data(), values.size());
    }));
    return [held](uint32_t at) {
        const std::vector<uint8_t> bytes = held(at);
        std::vector<uint16_t> values(bytes.size() / 2u);
        std::memcpy(values.data(), bytes.data(), bytes.size());
        return values;
    };
}

// The drafter's Markov head's tables, BF16 as the release ships them (dsv41-load --markov): embed's row of a token
// ([dsv41_dram_markov_rank]) and head's vocabulary tile ([K chunk][vocabulary row][k]).
struct Dsv41DraftMarkov {
    Dsv41HeadTiles embed;
    Dsv41HeadTiles head;
};

// What a draft step reads from the share files under `shares`: each stage's weights (dsv41_march_weights of its
// layer slot), its end's, the drafter's norm after its last stage and the backbone's head, and its turns', the
// Markov head's tables; the sections, strips, head tiles and Markov tables held once read.
struct Dsv41DraftWeights {
    std::vector<Dsv41MarchWeights> stages;
    Dsv41MarchEndWeights end;
    Dsv41DraftMarkov markov;
};

Dsv41DraftWeights dsv41_draft_weights(const std::string &shares) {
    Dsv41DraftWeights w{
        {},
        dsv41_march_end_weights(shares, dsv41_dram_slots - 1u),
        {dsv41_draft_held_values([shares](uint32_t token) { return dsv41_share_markov_embed_row(shares, token); }),
         dsv41_draft_held_values([shares](uint32_t tile) { return dsv41_share_markov_head_tile(shares, tile); })}};
    w.end.head = dsv41_draft_held_values(w.end.head);
    for (uint32_t stage = 0; stage < TT_DSV41_DRAFT_STAGES; ++stage) {
        Dsv41MarchWeights m = dsv41_march_weights(shares, dsv41_dram_layers + stage, 0u, 0u, Dsv41HcSquares::dots);
        m.sections = dsv41_draft_held(m.sections);
        const auto strips =
            dsv41_draft_held(std::function<std::vector<uint8_t>(uint32_t, uint32_t, Dsv41Matrix, uint32_t)>(
                [chips = m.strips](uint32_t chip, uint32_t e, Dsv41Matrix matrix, uint32_t s) {
                    return chips(chip)(e, matrix, s);
                }));
        m.strips = [strips](uint32_t chip) {
            return [strips, chip](uint32_t e, Dsv41Matrix matrix, uint32_t s) { return strips(chip, e, matrix, s); };
        };
        w.stages.push_back(std::move(m));
    }
    return w;
}

// A draft step's end on the last stage's block: each row's normed x under the drafter's norm and its logits before
// the Markov head's bias (dsv41_march_end).
std::vector<Dsv41MarchEnd> dsv41_draft_end(const Dsv41MarchEndWeights &w, const Dsv41DraftBlock &block) {
    std::vector<Dsv41MarchEnd> ends;
    for (size_t r = 0; r < block.streams.size(); ++r) {
        ends.push_back(dsv41_march_end(w, block.streams[r], block.pre[r].data()));
    }
    return ends;
}

// The Markov head's bias of a turn in the reference's form (inference/model.py, DSparkMarkovHead): head times the
// embed row of `before`, the token before the row's draft, each vocabulary row's products summed in double. It is
// added to the row's logits, after the norm's scale.
std::vector<float> dsv41_draft_markov_bias(const Dsv41DraftMarkov &m, uint32_t before) {
    const std::vector<float> e = dsv41_row_from_bf16(m.embed(before));
    std::vector<float> bias(dsv41_dram_vocab);
    host_parallel(dsv41_dram_vocab / TT_MVMUL_TILE_DIM, [&](size_t tile) {
        const std::vector<uint16_t> head = m.head(uint32_t(tile));
        for (uint32_t row = 0; row < TT_MVMUL_TILE_DIM; ++row) {
            double sum = 0.0;
            for (uint32_t k = 0; k < dsv41_dram_markov_rank; ++k) {
                sum += double(bf16_to_fp32(head[(k / 16u * 16u + row) * 16u + k % 16u])) * double(e[k]);
            }
            bias[tile * TT_MVMUL_TILE_DIM + row] = float(sum);
        }
    });
    return bias;
}

// A turn's x in the device's form. The members keep a row's logits before its norm's scale (Dsv41MarchEnd's
// `kept`), so the bias joins them unscaled: head times (embed's row times the row's inverse scale). Each value of
// `embed` times the firmware's approximate reciprocal of `scale` (the one the row's tau takes), then a K chunk's 16
// as an x section holds them: BF16 as the packer reads Dst, BFP8 under one exponent. The datums' values, BF16.
std::vector<uint16_t> dsv41_draft_markov_x(const std::vector<uint16_t> &embed, float scale) {
    const float inverse = attention_recip_approx(scale);
    std::vector<uint16_t> x(embed.size());
    for (size_t c = 0; c < embed.size(); c += TT_MVMUL_TILE_DIM) {
        uint16_t values[TT_MVMUL_TILE_DIM];
        uint8_t exponent, datums[TT_MVMUL_TILE_DIM];
        for (uint32_t i = 0; i < TT_MVMUL_TILE_DIM; ++i) {
            const float scaled = rv32f_mul_value(bf16_to_fp32(embed[c + i]), inverse);
            values[i] = pack_dst_bf16_proxy(dst_encode_fp32_proxy(std::bit_cast<uint32_t>(scaled)));
        }
        dsv41_bfp8_pack16(values, &exponent, datums);
        std::transform(datums, datums + TT_MVMUL_TILE_DIM, x.begin() + long(c),
                       [&](uint8_t datum) { return dsv41_bfp8_value(exponent, datum); });
    }
    return x;
}

// The bias of a turn's x (dsv41_draft_markov_x) as the device makes it, FP32 bits by token: a vocabulary tile's sums
// of head against x as a head member's part leaves Dst (dsv41_logits_part_proxy), the head's K one part.
std::vector<uint32_t> dsv41_draft_markov_sums(const Dsv41DraftMarkov &m, const std::vector<uint16_t> &x) {
    std::vector<uint32_t> sums(dsv41_dram_vocab);
    host_parallel(dsv41_dram_vocab / TT_MVMUL_TILE_DIM, [&](size_t tile) {
        const std::vector<uint16_t> head = m.head(uint32_t(tile));
        const std::array<uint32_t, 16> part = dsv41_logits_part_proxy(
            dsv41_dram_markov_chunks,
            [&](uint32_t c, uint32_t row, uint32_t k) { return head[(c * 16u + row) * 16u + k]; },
            [&](uint32_t c, uint32_t i) { return x[c * 16u + i]; });
        std::copy(part.begin(), part.end(), sums.begin() + long(tile * TT_MVMUL_TILE_DIM));
    });
    return sums;
}

// A row's logits as its members keep them (FP32 bits, before the norm's scale) after its turn on `before`, the
// token before its draft: the turn's sums added by the packer onto the logits in L1, as a part's are.
std::vector<uint32_t> dsv41_draft_turn_kept(const Dsv41DraftMarkov &m, const Dsv41MarchEnd &end, uint32_t before) {
    const std::vector<uint32_t> sums = dsv41_draft_markov_sums(m, dsv41_draft_markov_x(m.embed(before), end.scale));
    std::vector<uint32_t> kept(end.kept.size());
    std::transform(end.kept.begin(), end.kept.end(), sums.begin(), kept.begin(), pack_l1_acc_fp32_proxy);
    return kept;
}

// Kept logits times their row's norm scale: the logits.
std::vector<float> dsv41_draft_scaled(const std::vector<uint32_t> &kept, float scale) {
    std::vector<float> logits(kept.size());
    std::transform(kept.begin(), kept.end(), logits.begin(),
                   [&](uint32_t bits) { return std::bit_cast<float>(bits) * scale; });
    return logits;
}

// A block row's turn: the token before its draft, its logits after the turn's bias as its members keep them, and
// its draft, the head's sampler's best of them (`best.token`).
struct Dsv41DraftTurn {
    uint32_t before;
    std::vector<uint32_t> kept;
    TtDsv41Sample best;
};

// The turn of the end's row `end` on `before` under the row's sampling state `state` (TtDsv41HeadRow: the argmax at
// tau 0, the lowest token among equals).
Dsv41DraftTurn dsv41_draft_turn(const Dsv41DraftMarkov &m, const Dsv41MarchEnd &end, uint32_t before,
                                const TtDsv41HeadRow &state) {
    std::vector<uint32_t> kept = dsv41_draft_turn_kept(m, end, before);
    const TtDsv41Sample best = dsv41_sample_best(dsv41_dram_vocab, 0u, {state.tau, {state.k0, state.k1}},
                                                 [&](uint32_t token) { return kept[token]; });
    return {before, std::move(kept), best};
}

// Row `row`'s sampling state in a block of `user` (whose position is the block's first row's, its anchor's), its
// end's row `end`: the row drafts the token of the user's position + 1 + `row`, under that position's noise key, the
// one that position's verify row draws (dsv41_head_user_row).
TtDsv41HeadRow dsv41_draft_turn_state(const TtDsv41HeadUser &user, uint32_t row, const Dsv41MarchEnd &end) {
    return dsv41_head_user_row(user, row, std::bit_cast<uint32_t>(end.scale));
}

// A draft step's turns on its end's rows `ends` of a user whose line's tokens are `tokens` and whose request forces
// its tokens to position `forced` (forward_head's loop): row i's bias is of the token before its draft, its line's
// token i: the anchor for row 0, then the draft of the row before, or the line's own where that draft goes over no
// forced token (dsv41_draft_taken).
std::vector<Dsv41DraftTurn> dsv41_draft_forced_turns(const Dsv41DraftMarkov &m, std::span<const Dsv41MarchEnd> ends,
                                                     const uint32_t *tokens, uint32_t forced,
                                                     const TtDsv41HeadUser &user) {
    std::vector<Dsv41DraftTurn> turns;
    for (uint32_t i = 0; i < ends.size(); ++i) {
        const bool drafted = i != 0u && dsv41_draft_taken(forced, user.position, i);
        const uint32_t before = drafted ? turns.back().best.token : tokens[i];
        turns.push_back(dsv41_draft_turn(m, ends[i], before, dsv41_draft_turn_state(user, i, ends[i])));
    }
    return turns;
}

// A draft step's turns on its end's rows `ends` (forward_head's loop): row i's bias is of the token before its
// draft, the anchor for row 0 and then the draft of the row before.
std::vector<Dsv41DraftTurn> dsv41_draft_turns(const Dsv41DraftMarkov &m, const std::vector<Dsv41MarchEnd> &ends,
                                              uint32_t anchor, const TtDsv41HeadUser &user) {
    return dsv41_draft_forced_turns(m, ends, &anchor, 0u, user);
}

// A user's drafts for its line (a looped launch's chain's drafter, Dsv41ChainDrafter): its draft step's turns on
// its end's rows `ends`, a row a draft its verify reads, from its line as the accept left it: its anchor, and its
// sampling state the line's, whose position is the anchor's. The turns' tokens in turn, its line's tokens past the
// anchor, a turn after a token its request forces (`forced`) on that token.
std::vector<uint32_t> dsv41_draft_line_tokens(const Dsv41DraftMarkov &m, const std::vector<Dsv41MarchEnd> &ends,
                                              const TtDsv41UserLine &line, uint32_t forced) {
    std::vector<uint32_t> drafts;
    for (const Dsv41DraftTurn &turn :
         dsv41_draft_forced_turns(m, ends, line.token, forced, {line.temperature, line.position, line.seed})) {
        drafts.push_back(turn.best.token);
    }
    return drafts;
}

// A draft step of one user as a draft launch runs it: the block's start (dsv41_draft_start), a pass a stage over
// that stage's ring (`rings`, [stage] a window's bytes) and the end. Each row's normed x and logits.
std::vector<Dsv41MarchEnd> dsv41_draft_step(const std::string &shares, const Dsv41DraftWeights &w,
                                            const std::vector<std::vector<uint8_t>> &rings, uint32_t position,
                                            uint32_t anchor, uint32_t rows) {
    Dsv41DraftBlock block = dsv41_draft_start(shares, position, anchor, rows);
    for (uint32_t stage = 0; stage < TT_DSV41_DRAFT_STAGES; ++stage) {
        block = dsv41_draft_stage(w.stages[stage], rings.at(stage), block, nullptr, false).block;
    }
    return dsv41_draft_end(w.end, block);
}

// The dump's block at a stage's boundary (`at` is "S<step>.L<layer slot>.in." or its ".out."): its rows' streams and
// mixes into `block`.
void dsv41_draft_block_from(const SafetensorsSet &dump, const std::string &at, Dsv41DraftBlock &block) {
    constexpr uint64_t dim = TT_DSV41_DIM, mhc = TT_DSV41_MHC_STREAMS;
    const uint64_t n = block.streams.size();
    const std::vector<float> streams = dsv41_row_bf16(dump, at + "streams", {n, mhc, dim});
    const std::vector<float> pre = dsv41_row_f32(dump, at + "pre", {n, mhc});
    for (uint64_t r = 0; r < n; ++r) {
        block.streams[r].assign(streams.begin() + long(r * mhc * dim), streams.begin() + long((r + 1) * mhc * dim));
        std::copy_n(&pre[r * mhc], mhc, block.pre[r].begin());
    }
}

int32_t dsv41_draft_word(const SafetensorsSet &dump, const std::string &name) {
    return dsv41_row_as<int32_t>(dsv41_row_read(dump, name, st_i32, {1})).at(0);
}

// The check's rings of a dump's step at the user's position word `position`, [stage] a window's bytes. The
// reference's own (its rings after the step, the step's position's row in, each row on its entry's grid) when
// alone; chained, the device's: every position's entries from the reference's means (dsv41_draft_ring_entries), the
// prompt's and the step's. `lines` takes the device's rows against the reference's, a line a stage.
std::vector<std::vector<uint8_t>> dsv41_draft_check_rings(const std::string &shares, const SafetensorsSet &dump,
                                                          const std::string &step, uint32_t position, bool alone,
                                                          Dsv41MarchLines &lines) {
    constexpr uint32_t stages = TT_DSV41_DRAFT_STAGES, window = TT_DSV41_WINDOW, head_dim = TT_DSV41_HEAD_DIM,
                       means_values = stages * TT_DSV41_DIM;
    std::vector<std::vector<float>> theirs;
    std::vector<std::vector<uint8_t>> rings;
    for (uint32_t stage = 0; stage < stages; ++stage) {
        theirs.push_back(
            dsv41_row_bf16(dump, step + "L" + std::to_string(dsv41_dram_layers + stage) + ".ring", {window, head_dim}));
        rings.push_back(dsv41_state_window(theirs.back(), position));
    }
    if (alone) {
        return rings;
    }
    const SafetensorsTensor *prompt = dump.find("prefill.main_hidden");
    if (position < window || !prompt || prompt->rank != 2 || prompt->shape[0] > position) {
        throw std::runtime_error("dsv41 draft row: the dump's prompt does not hold the means of the " +
                                 std::to_string(window) + " positions before " + std::to_string(position));
    }
    const uint64_t prompt_rows = prompt->shape[0];
    std::vector<float> means = dsv41_row_bf16(dump, "prefill.main_hidden", {prompt_rows, means_values});
    for (uint32_t p = uint32_t(prompt_rows); p < position; ++p) {
        const std::vector<float> row =
            dsv41_row_bf16(dump, "S" + std::to_string(p - prompt_rows) + ".main_hidden", {1, means_values});
        means.insert(means.end(), row.begin(), row.end());
    }
    const Dsv41DraftRingWeights w = dsv41_draft_ring_weights(shares);
    std::vector<std::vector<float>> ours(stages);
    rings.assign(stages, std::vector<uint8_t>(TT_DSV41_WINDOW_BYTES));
    for (uint32_t p = position - window; p < position; ++p) {
        const std::vector<std::vector<uint8_t>> entries =
            dsv41_draft_ring_entries(w, &means[size_t(p) * means_values], p);
        for (uint32_t stage = 0; stage < stages; ++stage) {
            dsv41_window_put(rings[stage], p % TT_DSV41_WINDOW_SLOTS, entries[stage]);
            ours[stage].resize(size_t(window) * head_dim);
            dsv41_row_entry_values(entries[stage], &ours[stage][size_t(p % window) * head_dim]);
        }
    }
    for (uint32_t stage = 0; stage < stages; ++stage) {
        dsv41_march_add(lines, "stage " + std::to_string(stage) + "'s ring rows (ref.'s means)", 0.0, theirs[stage],
                        ours[stage]);
    }
    return rings;
}

// The check's stage weights: the share files' (dsv41_draft_weights), or under the negative control each stage's
// router tiles and bias row the next stage's.
Dsv41DraftWeights dsv41_draft_check_weights(const std::string &shares, bool other_gate) {
    Dsv41DraftWeights w = dsv41_draft_weights(shares);
    for (uint32_t stage = 0; other_gate && stage < TT_DSV41_DRAFT_STAGES; ++stage) {
        const uint32_t other = dsv41_dram_layers + (stage + 1u) % TT_DSV41_DRAFT_STAGES;
        w.stages[stage].w.router = dsv41_share_router(shares, other);
        w.stages[stage].w.bias = dsv41_share_router_bias(shares, other);
    }
    return w;
}

// A dump's step's turns (its records under `s`: markov.logits, the logits after the bias, and drafts, a greedy
// chain's) against the row function's on its end's rows `ends`, a line a boundary into `lines`. Alone, each row's
// turn is on the reference's token before its draft; chained, on the row function's own chain from the anchor.
// The reference's form, the bias added to the logits before it (`their_logits` alone, the row function's own
// chained); the device's form of the bias against that form on the same token; the device's turns.
struct Dsv41DraftTurnsCheck {
    std::vector<Dsv41DraftTurn> turns;
    std::vector<float> logits; // The device's turns', [row][vocabulary].
    std::vector<float> theirs; // The reference's, after the bias.
    uint32_t same_drafts;      // Rows whose draft is the reference's: the device's turns', the reference's form's.
    uint32_t same_plain;
};

Dsv41DraftTurnsCheck dsv41_draft_check_turns(const Dsv41DraftMarkov &m, const SafetensorsSet &dump,
                                             const std::string &s, const std::vector<Dsv41MarchEnd> &ends,
                                             const std::vector<float> &their_logits, uint32_t position, uint32_t anchor,
                                             bool alone, Dsv41MarchLines &lines) {
    constexpr size_t vocab = dsv41_dram_vocab;
    const uint64_t n = ends.size();
    const std::vector<int32_t> drafts = dsv41_row_as<int32_t>(dsv41_row_read(dump, s + "drafts", st_i32, {n}));
    const TtDsv41HeadUser greedy{0u, position, 0u};
    Dsv41DraftTurnsCheck check{{}, {}, dsv41_row_record(dump, s + "markov.logits", {n, vocab}), 0u, 0u};
    std::vector<float> plain, plain_bias, device_bias;
    for (uint32_t i = 0; i < n; ++i) {
        const uint32_t own = i ? check.turns.back().best.token : anchor;
        const uint32_t before = alone && i ? uint32_t(drafts[i - 1u]) : own;
        check.turns.push_back(dsv41_draft_turn(m, ends[i], before, dsv41_draft_turn_state(greedy, i, ends[i])));
        const std::vector<float> bias = dsv41_draft_markov_bias(m, before);
        const std::vector<float> sums = dsv41_draft_scaled(
            dsv41_draft_markov_sums(m, dsv41_draft_markov_x(m.embed(before), ends[i].scale)), ends[i].scale);
        const std::vector<float> scaled = dsv41_draft_scaled(check.turns.back().kept, ends[i].scale);
        const float *base = alone ? &their_logits[i * vocab] : ends[i].logits.data();
        std::vector<float> row(vocab);
        std::transform(bias.begin(), bias.end(), base, row.begin(), std::plus<float>());
        check.same_plain += std::max_element(row.begin(), row.end()) - row.begin() == drafts[i] ? 1u : 0u;
        check.same_drafts += check.turns.back().best.token == uint32_t(drafts[i]) ? 1u : 0u;
        plain.insert(plain.end(), row.begin(), row.end());
        plain_bias.insert(plain_bias.end(), bias.begin(), bias.end());
        device_bias.insert(device_bias.end(), sums.begin(), sums.end());
        check.logits.insert(check.logits.end(), scaled.begin(), scaled.end());
    }
    dsv41_march_add(lines, "biased logits, the ref.'s form", alone ? march_exact : 0.0, check.theirs, plain);
    dsv41_march_add(lines, "Markov bias, the device's form", alone ? march_one_pack : 0.0, plain_bias, device_bias);
    dsv41_march_add(lines, "logits after the Markov bias", alone ? march_logits : 0.0, check.theirs, check.logits);
    return check;
}

// A line a row of `ours` against the reference's `theirs`, both [row][vocabulary] logits: each's token, the
// reference's probabilities of them and the KL.
void dsv41_draft_token_lines(const char *what, const std::vector<float> &theirs, const std::vector<float> &ours) {
    constexpr long vocab = dsv41_dram_vocab;
    std::printf("\n%-6s %8s %8s %10s %10s %12s   (%s)\n", "row", "token", "its own", "p", "its p", "KL nats", what);
    for (long r = 0; r * vocab < long(ours.size()); ++r) {
        const Dsv41MarchToken token =
            dsv41_march_token(std::vector<float>(theirs.begin() + r * vocab, theirs.begin() + (r + 1) * vocab),
                              std::vector<float>(ours.begin() + r * vocab, ours.begin() + (r + 1) * vocab));
        std::printf("%-6ld %8u %8u %10.4f %10.4f %12.6f\n", r, token.ours, token.theirs, token.p_ours, token.p_theirs,
                    token.kl);
    }
}

// Step `step` of the reference's draft dump at `dump_path` through the row function on the share files under
// `shares`. Alone, each stage from the dump's block and each component past a hand-off from the dump's rows, over
// the reference's rings: it names the first boundary over its limit and returns whether there is none. Chained, the
// device's own rings from the reference's means, the block from the anchor's and the noise token's embedding rows
// on its own outputs to the end: the distances, and each row's logits against the reference's before the Markov
// head's bias and after it, with the turns' drafts (dsv41_draft_check_turns).
bool dsv41_draft_check(const std::string &shares, const char *dump_path, uint32_t step, bool alone, bool other_gate) {
    constexpr uint64_t dim = TT_DSV41_DIM, mhc = TT_DSV41_MHC_STREAMS, stages = TT_DSV41_DRAFT_STAGES;
    const SafetensorsSet dump(dump_path);
    const std::string s = "S" + std::to_string(step) + ".";
    const SafetensorsTensor *drafts = dump.find(s + "drafts");
    if (!drafts || drafts->rank != 1) {
        throw std::runtime_error(std::string(dump_path) + " has no draft pass " + std::to_string(step));
    }
    const uint32_t n = uint32_t(drafts->shape[0]);
    // The reference's start_pos is the last position the backbone ran: the block starts one past it.
    const uint32_t position = uint32_t(dsv41_draft_word(dump, s + "position")) + 1u;
    const uint32_t anchor = uint32_t(dsv41_draft_word(dump, s + "anchor"));
    std::printf("dsv41 draft row, %s%s: step %u of %s, a block of %u rows from position %u, anchor %u\n",
                alone ? "each stage alone from the dump's inputs" : "chained from the embedding's rows",
                other_gate ? ", each stage's gate the next stage's (the negative control)" : "", step, dump_path, n,
                position, anchor);

    std::vector<Dsv41MarchBoundary> boundaries;
    std::string first_over;
    const auto note = [&](const Dsv41MarchLines &lines, const std::string &where, uint32_t layer) {
        for (const Dsv41MarchLine &line : lines) {
            const bool over = line.limit != 0.0 && line.error.relative_rms() > line.limit;
            std::printf("%-6s %-36s %10.4f %12.3g%s\n", where.c_str(), line.name.c_str(),
                        100.0 * line.error.relative_rms(), line.error.max_abs, over ? "  over" : "");
            if (over && first_over.empty()) {
                char text[160];
                std::snprintf(text, sizeof(text), "%s %s: %.4f%%, limit %.4f%%", where.c_str(), line.name.c_str(),
                              100.0 * line.error.relative_rms(), 100.0 * line.limit);
                first_over = text;
            }
        }
        dsv41_march_collect(boundaries, lines, layer);
    };
    std::printf("%-6s %-36s %10s %12s\n", "stage", "boundary", "rel RMS %", "max abs");
    Dsv41MarchLines start;
    const std::vector<std::vector<uint8_t>> rings = dsv41_draft_check_rings(shares, dump, s, position, alone, start);
    const Dsv41DraftWeights w = dsv41_draft_check_weights(shares, other_gate);
    Dsv41DraftBlock block = dsv41_draft_start(shares, position, anchor, n);
    const std::string first = s + "L" + std::to_string(dsv41_dram_layers) + ".";
    dsv41_march_add(start, "block's rows at the start", alone ? march_exact : 0.0,
                    dsv41_row_bf16(dump, first + "in.streams", {n, mhc, dim}),
                    dsv41_draft_joined(n, [&](size_t r) { return block.streams[r]; }));
    note(start, "start", dsv41_dram_layers);

    uint32_t same_routes = 0;
    for (uint32_t stage = 0; stage < stages; ++stage) {
        const uint32_t layer = dsv41_dram_layers + stage;
        const Dsv41DraftWant want{dump, s + "L" + std::to_string(layer) + ".", alone};
        if (alone) {
            dsv41_draft_block_from(dump, want.prefix + "in.", block);
        }
        Dsv41DraftStageOut out = dsv41_draft_stage(w.stages[stage], rings[stage], block, &want, false);
        note(out.lines, "L" + std::to_string(layer), layer);
        std::printf("L%-5u route: %u of %u rows choose the reference's %u experts\n", layer, out.same_routes, n,
                    TT_DSV41_DRAFT_TOP_K);
        std::fflush(stdout);
        same_routes += out.same_routes;
        block = std::move(out.block);
    }
    if (alone) {
        dsv41_draft_block_from(dump, s + "L" + std::to_string(dsv41_dram_slots - 1u) + ".out.", block);
    }
    const std::vector<Dsv41MarchEnd> ends = dsv41_draft_end(w.end, block);
    const std::vector<float> their_logits = dsv41_row_record(dump, s + "head.logits", {n, dsv41_dram_vocab});
    Dsv41MarchLines end;
    dsv41_march_add(end, "drafter's norm's output", alone ? march_record : 0.0,
                    dsv41_row_record(dump, s + "head.xn", {n, dim}),
                    dsv41_draft_joined(n, [&](size_t r) { return ends[r].xn; }));
    dsv41_march_add(end, "logits before the Markov bias", alone ? march_logits : 0.0, their_logits,
                    dsv41_draft_joined(n, [&](size_t r) { return ends[r].logits; }));
    const Dsv41DraftTurnsCheck turns =
        dsv41_draft_check_turns(w.markov, dump, s, ends, their_logits, position, anchor, alone, end);
    note(end, "end", dsv41_dram_slots);
    if (alone && turns.same_plain != n && first_over.empty()) {
        first_over = "end drafts under the ref.'s form: " + std::to_string(turns.same_plain) + " of " +
                     std::to_string(n) + " rows' are the reference's";
    }

    dsv41_march_summary(boundaries);
    std::printf("routes: %u of %u rows of the %" PRIu64 " stages choose the reference's %u experts\n", same_routes,
                uint32_t(n * stages), stages, TT_DSV41_DRAFT_TOP_K);
    std::printf("drafts: %u of %u rows' are the reference's, %u of %u under the ref.'s form; each row's turn on %s:",
                turns.same_drafts, n, turns.same_plain, n,
                alone ? "the reference's token before it" : "the row function's own chain");
    for (const Dsv41DraftTurn &turn : turns.turns) {
        std::printf(" %u to %u,", turn.before, turn.best.token);
    }
    std::printf("\n");
    dsv41_draft_token_lines("logits before the Markov bias", their_logits,
                            dsv41_draft_joined(n, [&](size_t r) { return ends[r].logits; }));
    dsv41_draft_token_lines("logits after the Markov bias, the device's turns", turns.theirs, turns.logits);
    if (!alone) {
        return true;
    }
    std::printf("first boundary over its limit: %s\n", first_over.empty() ? "none" : first_over.c_str());
    return first_over.empty();
}

// A stream's draft passes (`stream_path`: `tokens` [positions] I32, `first` [1] I32 and `main_hidden` [K][3
// TT_DSV41_DIM] BF16, the backbone's means of positions `first` on) through the row function, as the reference's
// accept follows a stream: a pass at every position from `first` + TT_DSV41_WINDOW - 1 that has an anchor after it,
// each position's entries into the device's rings before its pass, a block of `rows` rows from the position after.
// Each pass's rows' logits before the Markov head's bias go to `out_path`, F32 [pass][row][vocabulary]; a file that
// holds passes already is gone on from. CPU, the device's formats: what the drafter's formats cost in drafts
// accepted is scored from the file by the reference's tools. With `turns`, each row's logits after its turn's bias
// in the device's form, the turn on the stream's token before the row's draft (the chain while the backbone accepts
// every draft before), at every position whose block's rows all have that token.
void dsv41_draft_stream(const std::string &shares, const char *stream_path, uint32_t rows, const char *out_path,
                        bool turns) {
    constexpr uint32_t stages = TT_DSV41_DRAFT_STAGES, window = TT_DSV41_WINDOW, means_values = stages * TT_DSV41_DIM;
    const SafetensorsSet stream(stream_path);
    const SafetensorsTensor *held = stream.find("main_hidden");
    const SafetensorsTensor *all = stream.find("tokens");
    if (!held || held->rank != 2 || held->shape[0] < window || !all || all->rank != 1) {
        throw std::runtime_error(std::string(stream_path) + " holds no tokens or fewer than " + std::to_string(window) +
                                 " positions' main_hidden");
    }
    const uint32_t positions = uint32_t(held->shape[0]), first = uint32_t(dsv41_draft_word(stream, "first"));
    const std::vector<int32_t> tokens =
        dsv41_row_as<int32_t>(dsv41_row_read(stream, "tokens", st_i32, {all->shape[0]}));
    const std::vector<float> means = dsv41_row_bf16(stream, "main_hidden", {positions, means_values});
    const size_t pass_bytes = size_t(rows) * dsv41_dram_vocab * sizeof(float);
    size_t done = 0;
    if (std::filesystem::exists(out_path)) {
        done = std::filesystem::file_size(out_path) / pass_bytes;
        std::filesystem::resize_file(out_path, done * pass_bytes);
    }
    std::ofstream out(out_path, std::ios::binary | std::ios::app);
    const Dsv41DraftWeights w = dsv41_draft_weights(shares);
    const Dsv41DraftRingWeights ring_weights = dsv41_draft_ring_weights(shares);
    std::vector<std::vector<uint8_t>> rings(stages, std::vector<uint8_t>(TT_DSV41_WINDOW_BYTES));
    for (uint32_t p = first; p < first + positions && size_t(p) + (turns ? rows : 1u) < tokens.size(); ++p) {
        const auto begin = std::chrono::steady_clock::now();
        const std::vector<std::vector<uint8_t>> entries =
            dsv41_draft_ring_entries(ring_weights, &means[size_t(p - first) * means_values], p);
        for (uint32_t stage = 0; stage < stages; ++stage) {
            dsv41_window_put(rings[stage], p % TT_DSV41_WINDOW_SLOTS, entries[stage]);
        }
        // The first pass is at the first position with a whole ring behind it.
        const size_t pass = size_t(p) + 1u - first - window;
        if (p + 1u < first + window || pass < done) {
            continue;
        }
        const std::vector<Dsv41MarchEnd> ends =
            dsv41_draft_step(shares, w, rings, p + 1u, uint32_t(tokens[p + 1u]), rows);
        for (uint32_t r = 0; r < rows; ++r) {
            const std::vector<float> logits =
                turns ? dsv41_draft_scaled(dsv41_draft_turn_kept(w.markov, ends[r], uint32_t(tokens[p + 1u + r])),
                                           ends[r].scale)
                      : ends[r].logits;
            out.write((const char *)logits.data(), std::streamsize(logits.size() * sizeof(float)));
        }
        out.flush();
        if (!out) {
            throw std::runtime_error(std::string("dsv41 draft row: writing ") + out_path + " failed");
        }
        std::printf("pass %zu at position %u, anchor %d: %.1f s\n", pass, p, tokens[p + 1u],
                    seconds_since(begin, std::chrono::steady_clock::now()));
        std::fflush(stdout);
    }
}

// A random ring and block through the core under a draft step's masks against the plain sums in double on the values
// the device holds: every row sees the ring's positions before the user's (a rejected verify row's entry at the
// user's position and past it is masked, and so is what the ring held 128 positions back) and every row of the
// block, its own and the later ones.
void dsv41_draft_row_test() {
    constexpr uint32_t position = 3072, rows = 5, heads = TT_DSV41_HEADS, dims = TT_DSV41_HEAD_DIM,
                       slots = TT_DSV41_WINDOW_SLOTS;
    std::mt19937 random(2611u);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    const auto draw = [&](size_t count) {
        std::vector<float> v(count);
        for (float &x : v) {
            x = bf16_to_fp32(fp32_to_bf16(normal(random)));
        }
        return v;
    };
    // Every slot holds an entry: the positions the rows see, and around them what a verify left.
    std::vector<uint8_t> ring(TT_DSV41_WINDOW_BYTES);
    for (uint32_t p = position + rows - slots; p < position + rows; ++p) {
        dsv41_window_put(ring, p % slots, dsv41_march_window_entry(draw(dims)));
    }
    std::vector<std::vector<uint8_t>> entries;
    for (uint32_t r = 0; r < rows; ++r) {
        entries.push_back(dsv41_march_window_entry(draw(dims)));
    }
    std::vector<uint32_t> sinks(heads * 16u);
    for (uint32_t h = 0; h < heads; ++h) {
        std::fill_n(sinks.begin() + h * 16u, 16u, std::bit_cast<uint32_t>(float(int32_t(random() % 33u) - 16) / 8.0f));
    }
    std::vector<std::vector<float>> keys;
    for (uint32_t p = position - TT_DSV41_WINDOW; p < position; ++p) {
        keys.emplace_back(dims);
        for (uint32_t d = 0; d < dims; ++d) {
            keys.back()[d] = dsv41_state_window_value(ring, p, d);
        }
    }
    for (const std::vector<uint8_t> &entry : entries) {
        keys.emplace_back(dims);
        dsv41_row_entry_values(entry, keys.back().data());
    }
    const Dsv41MarchSeen seen = dsv41_draft_seen(ring, entries, position);
    const double scale = 1.0 / std::sqrt(double(dims));
    QuantError core;
    for (uint32_t r = 0; r < rows; ++r) {
        const std::vector<float> q = draw(size_t(heads) * dims);
        std::vector<uint16_t> q_bits(q.size());
        std::transform(q.begin(), q.end(), q_bits.begin(), fp32_to_bf16);
        const std::vector<float> o =
            dsv41_march_o(dsv41_march_core(dsv41_march_q(q_bits.data()), TT_DSV41_ATTN_SCALE_BITS, seen,
                                           dsv41_rope_plain, position + r, {}, sinks, dsv41_draft_no_entry));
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
        ::dsv41_rope_row(dsv41_rope_plain, position + r, rope);
        core.add(dsv41_march_unrotated(want, rope).data(), o.data(), o.size());
    }
    std::printf("dsv41 draft row test: %u rows' core over a ring's %u positions before the block and the block's "
                "rows, %.4f%% from the plain sums\n",
                rows, TT_DSV41_WINDOW, 100.0 * core.relative_rms());
    if (core.relative_rms() > march_core) {
        throw std::runtime_error("dsv41 draft row: the core under a draft step's masks differs from the plain sums "
                                 "over the ring's positions before the block and the block's rows");
    }
}

// The token after `token` in the planted tables' walk over the vocabulary.
uint32_t dsv41_draft_planted_next(uint32_t token) {
    return uint32_t((uint64_t(token) * 7919u + 13u) % dsv41_dram_vocab);
}

// Planted Markov tables: a token's head row is random and embed's row of a token is 16 times the head row of the
// token after it in the walk (dsv41_draft_planted_next), so a turn's bias peaks at that token by a wide margin.
Dsv41DraftMarkov dsv41_draft_planted_markov() {
    const auto weight = [](uint32_t token, uint32_t k) {
        return fp32_to_bf16(float(int32_t(dsv41_head_mix(token, k, 9u) % 255u) - 127) / 2048.0f);
    };
    return {[weight](uint32_t token) {
                std::vector<uint16_t> row(dsv41_dram_markov_rank);
                for (uint32_t k = 0; k < dsv41_dram_markov_rank; ++k) {
                    row[k] = fp32_to_bf16(16.0f * bf16_to_fp32(weight(dsv41_draft_planted_next(token), k)));
                }
                return row;
            },
            [weight](uint32_t tile) {
                std::vector<uint16_t> weights(dsv41_dram_markov_rank * TT_MVMUL_TILE_DIM);
                for (uint32_t i = 0; i < weights.size(); ++i) {
                    weights[i] = weight(tile * 16u + i / 16u % 16u, i / 256u * 16u + i % 16u);
                }
                return weights;
            }};
}

// Planted end rows for the turns: `rows` rows' kept logits small beside a planted bias's peak, drawn by `seed`, each
// under a scale of its own.
std::vector<Dsv41MarchEnd> dsv41_draft_planted_ends(uint32_t rows, uint32_t seed) {
    std::mt19937 random(seed);
    std::normal_distribution<float> normal(0.0f, 0.02f);
    std::vector<Dsv41MarchEnd> ends(rows);
    for (uint32_t r = 0; r < rows; ++r) {
        ends[r].scale = 0.375f + 0.25f * float(r);
        ends[r].kept.resize(dsv41_dram_vocab);
        std::generate(ends[r].kept.begin(), ends[r].kept.end(),
                      [&] { return std::bit_cast<uint32_t>(normal(random)); });
    }
    return ends;
}

// The turns on the planted tables: a greedy chain from an anchor is the walk; the device's form of a bias is the
// reference's form within one pack's limit, and another token's is not (the control).
void dsv41_draft_turns_test() {
    constexpr uint32_t rows = 4, anchor = 71003, position = 3072;
    const auto next = dsv41_draft_planted_next;
    const Dsv41DraftMarkov m = dsv41_draft_planted_markov();
    const std::vector<Dsv41MarchEnd> ends = dsv41_draft_planted_ends(rows, 2811u);
    const std::vector<Dsv41DraftTurn> turns = dsv41_draft_turns(m, ends, anchor, {0u, position, 0u});
    uint32_t token = anchor;
    QuantError form, control;
    for (uint32_t r = 0; r < rows; ++r) {
        const uint32_t want = next(token);
        if (turns[r].before != token || turns[r].best.token != want) {
            throw std::runtime_error("dsv41 draft row: row " + std::to_string(r) + "'s turn on token " +
                                     std::to_string(turns[r].before) + " drafts " +
                                     std::to_string(turns[r].best.token) + ", not the planted " + std::to_string(want) +
                                     " after " + std::to_string(token));
        }
        const std::vector<float> bias = dsv41_draft_markov_bias(m, token);
        const auto device = [&](uint32_t before) {
            return dsv41_draft_scaled(dsv41_draft_markov_sums(m, dsv41_draft_markov_x(m.embed(before), ends[r].scale)),
                                      ends[r].scale);
        };
        form.add(bias.data(), device(token).data(), bias.size());
        control.add(bias.data(), device(want).data(), bias.size());
        token = want;
    }
    std::printf("dsv41 draft row test: %u rows' greedy turns walk the planted chain; a turn's bias in the device's "
                "form (head times the embed row times the row's inverse scale, onto the kept logits) is %.4f%% from "
                "the reference's form, another token's %.1f%%\n",
                rows, 100.0 * form.relative_rms(), 100.0 * control.relative_rms());
    if (form.relative_rms() > march_one_pack || control.relative_rms() < 0.5) {
        throw std::runtime_error("dsv41 draft row: a turn's bias in the device's form is not the reference's within "
                                 "one pack's limit, or another token's is");
    }
}

} // namespace

int dsv41_draft_row_main(int argc, char **argv) {
    try {
        if (argc == 3 && std::string(argv[2]) == "--test") {
            dsv41_draft_row_test();
            dsv41_draft_turns_test();
            return 0;
        }
        uint32_t step = 0, rows = 0;
        const bool turns = argc == 8 && std::string(argv[7]) == "--turns";
        const char *rows_end = argc == 7 || turns ? argv[5] + std::strlen(argv[5]) : nullptr;
        if (rows_end && std::string(argv[3]) == "--stream" && rows_end != argv[5] &&
            std::from_chars(argv[5], rows_end, rows).ptr == rows_end) {
            dsv41_draft_stream(argv[2], argv[4], rows, argv[6], turns);
            return 0;
        }
        const bool arguments = argc == 6 || argc == 7;
        const std::string mode = arguments ? argv[5] : "", control = argc == 7 ? argv[6] : "";
        const char *end = arguments ? argv[4] + std::strlen(argv[4]) : nullptr;
        if (!arguments || std::from_chars(argv[4], end, step).ptr != end || end == argv[4] ||
            (mode != "--alone" && mode != "--chain") || (control != "" && control != "--other-gate")) {
            std::fprintf(stderr, "usage: tt-lab dsv41-draft-row --test\n"
                                 "       tt-lab dsv41-draft-row SHARES_DIR DUMP.safetensors STEP (--alone | --chain) "
                                 "[--other-gate]\n"
                                 "       tt-lab dsv41-draft-row SHARES_DIR --stream STREAM.safetensors ROWS "
                                 "OUT.f32 [--turns]\n");
            return 2;
        }
        return dsv41_draft_check(argv[2], argv[3], step, mode == "--alone", control == "--other-gate") ? 0 : 1;
    } catch (const std::exception &error) {
        std::fprintf(stderr, "error: %s\n", error.what());
        return 1;
    }
}

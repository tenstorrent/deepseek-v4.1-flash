// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// The in-place prefill's host chain: a request's state from its
// ids alone, the in-place gates' proxies strung a stage after another over every position with no row of a device
// fed in, in the parts a finished request's homes hold (NpfInplaceParts). A state read off the chips is held to it
// in every byte (tt-lab npf-inplace-bench --state-against). The chain has no homes and no chunks: each proxy takes
// a row by its position in the request. It makes the encoder's state (20 rings) or the whole one (40 rings: the
// decoder's layers by the same proxies a layer's kind).
// Included by tt_backend.cpp after tt_npf_inplace_state.cpp.

namespace {

static_assert(npf_layer_takes_engram(1u) && npf_engram_module(1u) == 0u && npf_layer_takes_engram(14u) &&
              npf_engram_module(14u) == 1u && npf_engram_module(2u) == TT_DSV41_ENGRAM_MODULES);

// A request's rows as a layer takes them or leaves them: each position's streams' record (TT_NPF_STREAMS_BYTES)
// and its x with the scale after it (TT_NPF_ROW_BYTES).
struct NpfHostRows {
    std::vector<uint8_t> streams, x;
    const uint8_t *streams_of(size_t position) const {
        return streams.data() + position * TT_NPF_STREAMS_BYTES;
    }
    const uint8_t *x_of(size_t position) const {
        return x.data() + position * TT_NPF_ROW_BYTES;
    }
};
// A source's lists to the request's end, an entry every `ratio` positions: the lists the layers after it attend
// until the next source.
struct NpfHostSource {
    uint32_t ratio;
    std::vector<uint8_t> entries, chunks;
};
// Engram's add after a layer: its module, its wkv jobs' weights as the proxy takes them, its gates' weights and
// the norm weights of the site (the x of the layer after).
struct NpfHostEngram {
    uint32_t module;
    std::vector<Dsv41SrcA> wkv;
    std::vector<float> gate, norm;
    Dsv41EngramLayout layout;
};
// The chain's request and what it holds from its start to its end: the rows a layer takes and the place of those
// it leaves, the layer's q unit's rows, each position's selection of the last source's entries (none before the
// first source) and its attention's output, each position's RoPE rows by kind, and the whole row-layers run.
// `counted`: the decoder's layers run the rows that count alone (npf_host_counted_first), not every row.
struct NpfHostChain {
    std::string shares;
    uint32_t end;
    bool counted;
    NpfTableSource tables;
    std::vector<uint8_t> rope[dsv41_rope_kinds];
    NpfHostRows rows, left;
    std::vector<NpfQRow> q;
    std::vector<std::vector<uint32_t>> lists;
    std::vector<std::vector<uint16_t>> y;
    NpfHostSource source;
    NpfInplaceParts parts;
    uint64_t row_layers;
};

// The first of the rows that count at the decoder's layer `layer` toward the state at the end of a request of
// `end` positions: the last 128 + 127 (38 - layer) before the end,
// since a row attends the window's rows to its own and the state holds layer 39's ring. The window entries a layer
// makes are of the rows that count at the layer before it, so layer 19's value is the first row of its output the
// decoder's layers read.
static uint32_t npf_host_counted_first(uint32_t end, uint32_t layer) {
    constexpr uint32_t last = TT_DSV41_BACKBONE_LAYERS - 2u;
    if (layer + 1u < npf_pipe_max_layers || layer > last) {
        throw std::runtime_error("npf host chain: layer " + std::to_string(layer) +
                                 " has no rule of the rows that count: the encoder's layers run every row and the "
                                 "last layer leaves its ring alone");
    }
    const uint32_t rows = npf_counted_reach(layer);
    return end > rows ? end - rows : 0u;
}

// The seconds since `from`, which becomes now.
static double npf_host_lap(std::chrono::steady_clock::time_point &from) {
    const auto now = std::chrono::steady_clock::now();
    const double seconds = std::chrono::duration<double>(now - from).count();
    from = now;
    return seconds;
}

// A place for the rows of a request of `end` positions.
static NpfHostRows npf_host_rows(uint32_t end) {
    return {std::vector<uint8_t>(size_t(end) * TT_NPF_STREAMS_BYTES),
            std::vector<uint8_t>(size_t(end) * TT_NPF_ROW_BYTES)};
}

// The request's rows in by token: each position's token's layer 0 inputs (the proxy inside npf_check_rows_in), or
// its image's row's.
static void npf_host_rows_in(const NpfTableSource &tables, uint32_t end, NpfHostRows &rows) {
    host_parallel(end, [&](size_t position) {
        const std::vector<uint8_t> inputs = npf_table_inputs(tables, 0u, uint32_t(position));
        if (inputs.size() != TT_NPF_STREAMS_BYTES + TT_NPF_ROW_BYTES) {
            throw std::runtime_error("npf host chain: a token's layer 0 inputs are not a row's streams and x");
        }
        std::memcpy(rows.streams.data() + position * TT_NPF_STREAMS_BYTES, inputs.data(), TT_NPF_STREAMS_BYTES);
        std::memcpy(rows.x.data() + position * TT_NPF_ROW_BYTES, inputs.data() + TT_NPF_STREAMS_BYTES,
                    TT_NPF_ROW_BYTES);
    });
}

// What a layer's q unit makes of the x of each position from `first` to the request's end, into `q`.
static void npf_host_q_rows(const NpfAttnWeights &w, const std::vector<uint8_t> &rope, const NpfHostRows &rows,
                            uint32_t first, std::vector<NpfQRow> &q) {
    host_parallel(q.size() - first, [&](size_t i) {
        const size_t position = first + i;
        q[position] =
            npf_q_row_expected(w.q_srca, w.q_norm, w.kv_norm,
                               (const float *)(rope.data() + position * TT_NPF_ROPE_BYTES), rows.x_of(position));
    });
}

// A layer's carry place at the request's end, of its rows' window entries from `first` on: the last row the
// position before the end, the place's rows before `first` and before the request's start zero.
static std::vector<uint8_t> npf_host_carried(const std::vector<NpfQRow> &q, uint32_t first, uint32_t end) {
    std::vector<uint8_t> carried(size_t(npf_inplace_carried_rows) * TT_NPF_ENTRY_BYTES);
    const uint32_t held = end > npf_inplace_carried_rows ? end - npf_inplace_carried_rows : 0u;
    for (uint32_t p = std::max(first, held); p < end; ++p) {
        std::ranges::copy(q[p].entry, carried.begin() + ptrdiff_t(npf_inplace_carried_at(end, p)));
    }
    return carried;
}

// The entries and index K chunks a layer's compressor makes at `ratio` of the request's rows: entry e of the
// `ratio` positions from `ratio` * e, a group apart from the others (no pending state crosses a whole group).
static NpfHostSource npf_host_source(const NpfAttnWeights &w, uint32_t ratio, const NpfHostRows &rows, uint32_t end) {
    const uint32_t entries = end / ratio;
    NpfHostSource source{ratio, std::vector<uint8_t>(size_t(entries) * TT_DSV41_KV_ENTRY_BYTES), {}};
    std::vector<uint8_t> keys(size_t(entries) * npf_state_key_bytes);
    host_parallel(entries, [&](size_t e) {
        std::vector<const uint8_t *> xs;
        for (uint32_t j = 0; j < ratio; ++j) {
            xs.push_back(rows.x_of(e * ratio + j));
        }
        const Dsv41CompressExpected made = npf_rows_compress_expected(w, ratio, uint32_t(e) * ratio, xs);
        const std::vector<uint8_t> &entry = made.entries.at(0).entry, &key = made.keys.at(0);
        if (made.entries.size() != 1u || entry.size() != TT_DSV41_KV_ENTRY_BYTES || key.size() != npf_state_key_bytes) {
            throw std::runtime_error("npf host chain: a group of " + std::to_string(ratio) +
                                     " rows is not one entry and its index key");
        }
        std::ranges::copy(entry, source.entries.begin() + ptrdiff_t(e * TT_DSV41_KV_ENTRY_BYTES));
        std::ranges::copy(key, keys.begin() + ptrdiff_t(e * npf_state_key_bytes));
    });
    source.chunks = npf_inplace_chunks(keys);
    return source;
}

// The selection of `source`'s entries by a layer's scan of each position from `first` to the request's end, into
// `lists`, the layer's q rows `q` made from `q_first` on. A scan's operands are a quad's (the four rows from a
// multiple of four), a row at position p sees the entries below (p + 1) / ratio, its own chunk's among them, and a
// quad's rows are scored over the whole groups of keys its last row sees into: a key past what a row sees, or past
// the request's end (zeros here), is in no selection.
static void npf_host_selections(const std::vector<NpfQRow> &q, uint32_t q_first, const NpfHostSource &source,
                                uint32_t first, std::vector<std::vector<uint32_t>> &lists) {
    constexpr uint32_t quad = TT_NPF_SCAN_ROWS, group_keys = 2u * TT_DSV41_INDEX_CHUNK_KEYS;
    const uint32_t end = uint32_t(q.size()), ratio = source.ratio, quads_first = first - first % quad;
    const auto groups_of = [](uint32_t seen) { return size_t((seen + group_keys - 1u) / group_keys); };
    if (end % quad || quads_first < q_first) {
        throw std::runtime_error("npf host chain: the rows from " + std::to_string(first) + " to " +
                                 std::to_string(end) + " are not whole quads of rows with q rows from " +
                                 std::to_string(q_first));
    }
    std::vector<uint8_t> keys = source.chunks;
    keys.resize(groups_of(end / ratio) * TT_DSV41_SCAN_GROUP_BYTES);
    for (uint32_t at = quads_first; at < end; at += quad) {
        const size_t bytes = groups_of((at + quad) / ratio) * TT_DSV41_SCAN_GROUP_BYTES;
        const std::vector<std::vector<uint32_t>> scores = npf_scan_scores_expected(
            npf_q_scan_user(&q[at]), std::vector<uint8_t>(keys.begin(), keys.begin() + ptrdiff_t(bytes)));
        for (uint32_t r = 0; r < quad; ++r) {
            lists[at + r] = npf_select_expected(scores[r], (at + r + 1u) / ratio);
        }
    }
}

// The attention's output y of each position from `first` to the request's end, into `y`: its core's partial over
// its window (the layer's entries of the TT_DSV41_WINDOW_SLOTS positions to its own, zeros for a position before
// `q_first`, where the layer's q rows `q` start: a slot the window's masks hide) and its selection `lists` of
// `source`'s entries, its merges and its o units. These are the parts of npf_attn_rows_expected, which makes a
// row's window's q rows again for each row it checks.
static void npf_host_attended(const NpfAttnWeights &w, const std::vector<uint8_t> &rope, const std::vector<NpfQRow> &q,
                              uint32_t q_first, const NpfHostSource &source,
                              const std::vector<std::vector<uint32_t>> &lists, uint32_t first,
                              std::vector<std::vector<uint16_t>> &y) {
    const std::vector<uint8_t> none(TT_DSV41_WINDOW_ENTRY_BYTES);
    host_parallel(q.size() - first, [&](size_t row) {
        const size_t i = first + row;
        const uint32_t p = uint32_t(i);
        const std::vector<uint32_t> &list = lists[i];
        const Dsv41AttnPartial partial = npf_core_partial(
            p, q[i].q.data(), q[i].scale,
            [&](uint32_t position) { return position < q_first ? none.data() : q[position].entry.data(); },
            npf_selected_sections(source.entries, list), uint32_t(list.size()));
        const std::vector<uint8_t> o =
            npf_core_o_expected(partial, w.sinks, (const float *)(rope.data() + i * TT_NPF_ROPE_BYTES), q[i].scale);
        y[i] = npf_o_row_expected(w.o_srca, o.data()).y;
    });
}

// Engram's add of module `module` under the norm weights `norm`, from the share files: the wkv jobs' weights as
// the in-place gate takes its last lap's layer's.
static NpfHostEngram npf_host_engram(const std::string &shares, uint32_t module, const std::vector<float> &norm) {
    const NpfEngramWeights w = npf_share_engram_weights(shares, module);
    NpfHostEngram engram{module, std::vector<Dsv41SrcA>(TT_NPF_WKV_JOBS), w.gate, norm, dsv41_engram_layout()};
    host_parallel(engram.wkv.size(), [&](size_t n) {
        engram.wkv[n] =
            dsv41_shared_srca(w.wkv.data() + n * TT_NPF_WKV_JOB_BANKS * TT_NPF_DENSE_BANK_BYTES,
                              TT_DSV41_ENGRAM_K_TILES / TT_DSV41_WO_B_SECTION_CHUNKS, TT_DSV41_WO_B_SECTION_CHUNKS);
    });
    return engram;
}
// The add on the row at `position` after the site that made `last`: the tables' rows its ids name (the pad's
// before the request's start, npf_table_ids), wkv's value and keys of them, and the add's site.
static NpfSiteRow npf_host_added(const NpfHostEngram &engram, const NpfTableSource &tables, uint32_t position,
                                 const NpfSiteRow &last) {
    const std::vector<uint8_t> record = npf_table_record_expected(
        tables, engram.layout, engram.module, TT_DSV41_ENGRAM_LOOKUPS, npf_table_ids(tables, 0u, position));
    const std::vector<uint8_t> kv = npf_wkv_row_expected(engram.wkv, record.data());
    return npf_engram_row_expected(engram.norm, engram.gate, last, kv.data());
}

// The rows a layer leaves of the positions from `first` to the request's end, into `left`: each position's FFN
// half on its streams and its attention's `y`, then Engram's add where the layer has one (`engram`, or null).
// Returns those rows' routes, a row's from `first` on.
static std::vector<TtNpfRoutes> npf_host_ffn_rows(const NpfFfnWeights &w, const NpfHostRows &rows,
                                                  const std::vector<std::vector<uint16_t>> &y,
                                                  const NpfTableSource &tables, const NpfHostEngram *engram,
                                                  uint32_t first, NpfHostRows &left) {
    std::vector<TtNpfRoutes> routes(y.size() - first);
    host_parallel(routes.size(), [&](size_t i) {
        const size_t position = first + i;
        const NpfFfnRow row = npf_ffn_row_expected(w, rows.streams_of(position), y[position].data(), true);
        const NpfSiteRow out = engram ? npf_host_added(*engram, tables, uint32_t(position), row.out) : row.out;
        if (out.streams.size() != TT_NPF_STREAMS_BYTES || out.x.size() != TT_NPF_ROW_BYTES) {
            throw std::runtime_error("npf host chain: a site's row is not a row's streams and x");
        }
        std::ranges::copy(out.streams, left.streams.begin() + ptrdiff_t(position * TT_NPF_STREAMS_BYTES));
        std::ranges::copy(out.x, left.x.begin() + ptrdiff_t(position * TT_NPF_ROW_BYTES));
        routes[i] = row.routes;
    });
    return routes;
}

// A layer's rows by routed expert as a line, the census a chip's pacer keeps of a lap (npf_census_rows) over the
// rows the layer ran: each expert with rows as expert:rows, a row counted once a rank.
static void npf_host_print_census(uint32_t layer, uint32_t first, const std::vector<TtNpfRoutes> &routes) {
    std::vector<uint32_t> rows(TT_DSV41_EXPERTS);
    for (const TtNpfRoutes &line : routes) {
        for (uint32_t expert : line.expert) {
            ++rows.at(expert);
        }
    }
    std::string census;
    for (uint32_t e = 0; e < TT_DSV41_EXPERTS; ++e) {
        census += rows[e] ? " " + std::to_string(e) + ":" + std::to_string(rows[e]) : "";
    }
    std::printf("npf host chain: layer %u's %zu rows from %u by routed expert:%s\n", layer, routes.size(), first,
                census.c_str());
}

// The index q jobs of a decoder's layer that scans the cache layer's lists again (24, 28, 32, 36), into its q
// unit's weights `w` as the proxies take them. Such a layer ships an indexer and no compressor, a unit
// npf_share_attn_weights lays without them (its index heads' weights are in its q_a jobs, as every layer's): the
// jobs are laid here as it lays a source's (the q_b role's last, dim chunk c of a place's index heads, a dim
// chunk's a place after another) and taken as npf_q_srca takes a source's, so npf_q_row_expected makes the row's
// index q of them as a source's.
static void npf_host_index_jobs(NpfAttnWeights &w, const std::string &shares, uint32_t layer) {
    constexpr uint32_t places = TT_DSV41_BLOCK_CHIPS, role_jobs = TT_DSV41_Q_B_ROLE_JOBS;
    constexpr uint32_t section = TT_DSV41_Q_B_SECTION_CHUNKS, k_tiles = TT_DSV41_Q_B_K_TILES;
    const Dsv41MarchWeights m = dsv41_march_weights(shares, layer, 0u, 0u, Dsv41HcSquares::dots);
    const std::vector<std::vector<uint8_t>> q_b = npf_role_jobs(m.sections, TT_DSV41_SHARED_Q_B, role_jobs);
    std::vector<uint8_t> held(TT_NPF_Q_INDEX_JOBS);
    w.q_srca.index.resize(TT_NPF_Q_INDEX_JOBS);
    host_parallel(w.q_srca.index.size(), [&](size_t g) {
        std::vector<uint8_t> job(size_t(TT_NPF_Q_B_JOB_BANKS) * TT_NPF_Q_B_BANK_BYTES);
        npf_lay_job(q_b[g % places * role_jobs + TT_DSV41_Q_B_JOBS + g / places], k_tiles, job.data(), section);
        held[g] = std::ranges::any_of(job, [](uint8_t byte) { return byte != 0u; });
        w.q_srca.index[g] = dsv41_shared_srca(job.data(), k_tiles / section, section);
    });
    if (std::ranges::find(held, uint8_t(0)) != held.end()) {
        throw std::runtime_error("npf host chain: layer " + std::to_string(layer) +
                                 "'s share files hold an index q job of zeros, no indexer's");
    }
}

// A source's lists into the request's parts.
static void npf_host_source_out(NpfInplaceParts &parts, uint32_t layer, const NpfHostSource &source) {
    parts.sources.push_back(layer);
    parts.entries.push_back(source.entries);
    parts.chunks.push_back(source.chunks);
}

// Layer `layer` over the chain's rows: its ring at the end and, of a source, its lists into the parts, and the
// rows it leaves in place of those it took. A layer that ships a compressor makes a source (2, 8 and 14 at ratio
// 2, the cache layer 20 at ratio 1) and selects in it; one that ships an indexer alone (24, 28, 32, 36) selects
// again in the last source's lists, over every entry its row sees at any length: every candidate block kept, as
// decode's step and prefill v1 keep them, so the release's choice of 2,048 blocks of the cache layer's scan past
// 16,384 entries is not applied; another attends the last
// selections. A decoder's layer of a chain that runs the rows that count makes its window entries from the first
// row that counts at the layer before and runs whole from its own first. The model's last layer leaves its ring
// alone: no state holds what its rows leave.
static void npf_host_layer(NpfHostChain &chain, uint32_t layer) {
    auto from = std::chrono::steady_clock::now();
    const bool source = dsv41_ships_compressor(layer), scans = dsv41_ships_indexer(layer);
    const bool cone = chain.counted && layer >= npf_pipe_max_layers;
    const uint32_t q_first = cone ? npf_host_counted_first(chain.end, layer - 1u) : 0u;
    NpfAttnWeights attn = npf_share_attn_weights(chain.shares, layer);
    if (scans && !source) {
        npf_host_index_jobs(attn, chain.shares, layer);
    }
    const std::vector<uint8_t> &rope = chain.rope[dsv41_layer_rope(layer)];
    const double attn_read = npf_host_lap(from);
    npf_host_q_rows(attn, rope, chain.rows, q_first, chain.q);
    chain.parts.carried.push_back(npf_host_carried(chain.q, q_first, chain.end));
    const double q_seconds = npf_host_lap(from);
    if (layer + 1u == TT_DSV41_BACKBONE_LAYERS) {
        std::printf("npf host chain: layer %u's ring, its window entries of the rows from %u to %u: its weights read "
                    "in %.1f s (attention), the q units %.1f s\n",
                    layer, q_first, chain.end, attn_read, q_seconds);
        std::fflush(stdout);
        return;
    }
    const uint32_t first = cone ? npf_host_counted_first(chain.end, layer) : 0u;
    if (source) {
        chain.source = npf_host_source(attn, npf_inplace_source_ratio(layer), chain.rows, chain.end);
        npf_host_source_out(chain.parts, layer, chain.source);
    }
    if (scans) {
        npf_host_selections(chain.q, q_first, chain.source, first, chain.lists);
    }
    const double source_seconds = npf_host_lap(from);
    npf_host_attended(attn, rope, chain.q, q_first, chain.source, chain.lists, first, chain.y);
    const double attended = npf_host_lap(from);
    const NpfFfnWeights ffn = npf_share_ffn_weights(chain.shares, layer);
    const uint32_t module = npf_engram_module(layer + 1u);
    const std::optional<NpfHostEngram> engram = module == TT_DSV41_ENGRAM_MODULES
                                                    ? std::nullopt
                                                    : std::optional(npf_host_engram(chain.shares, module, ffn.norm[1]));
    const double ffn_read = npf_host_lap(from);
    const std::vector<TtNpfRoutes> routes =
        npf_host_ffn_rows(ffn, chain.rows, chain.y, chain.tables, engram ? &*engram : nullptr, first, chain.left);
    std::swap(chain.rows, chain.left);
    chain.row_layers += chain.end - first;
    const double ffn_seconds = npf_host_lap(from);
    const char *scanned = source ? "its entries and selections" : scans ? "its selections again" : "no source";
    std::printf("npf host chain: layer %u's %u rows from %u, its window entries from %u: its weights read in %.1f s "
                "(attention) and %.1f s (FFN%s), the q units %.1f s, %s %.1f s, the cores and o units %.1f s, the FFN "
                "halves %.1f s\n",
                layer, chain.end - first, first, q_first, attn_read, ffn_read, engram ? " and Engram's add" : "",
                q_seconds, scanned, source_seconds, attended, ffn_seconds);
    npf_host_print_census(layer, first, routes);
    std::fflush(stdout);
}

// The ids file's first request as a request of `end` positions: whole chunks of positions, and the step's token
// past them.
static std::span<const int32_t> npf_host_ids(const NpfIdsFile &file, const std::string &path, uint32_t end) {
    npf_state_range(end, 0u, end);
    if (file.requests.empty() || file.requests[0].count <= end) {
        throw std::runtime_error("npf host chain: " + path + "'s first request holds no id past " +
                                 std::to_string(end) + " positions, the step's token");
    }
    return {file.requests[0].ids, file.requests[0].count};
}
// Throws unless each of the request's first `end` ids is a token of the vocabulary or, with `rows` (the prompt's
// image rows by position), an image's word with its row.
static void npf_host_ids_known(std::span<const int32_t> ids, const std::vector<const uint16_t *> *rows, uint32_t end) {
    for (uint32_t p = 0; p < end; ++p) {
        if (!npf_real_id_known(ids[p], rows ? (*rows)[p] : nullptr)) {
            throw std::runtime_error("npf host chain: the request's id at position " + std::to_string(p) +
                                     " is no token of the vocabulary and no image's word with its row");
        }
    }
}

// Throws unless a chain of `layers` layers, of the rows that count alone with `counted`, is one the proxies in
// place make.
static void npf_host_chained(uint32_t layers, bool counted) {
    constexpr uint32_t encoder = npf_pipe_max_layers, whole = TT_DSV41_BACKBONE_LAYERS;
    if (layers != encoder && layers != whole) {
        throw std::runtime_error("npf host chain: " + std::to_string(layers) + " layers are neither the encoder's " +
                                 std::to_string(encoder) + " nor the model's " + std::to_string(whole) +
                                 ": the encoder's rings with the cache layer's entries, or every layer's ring");
    }
    if (counted && layers == encoder) {
        throw std::runtime_error("npf host chain: the rows that count are a rule of the " + std::to_string(whole) +
                                 " layers' state, and the encoder's layers run every row");
    }
}

// tt-lab npf-inplace-bench --host-state SHARES IDS END DIR --layers LAYERS --rows every|counted [--image-spans
// SPANS] (host): the state
// of the first `end` positions of the ids file's first request as the in-place engine's proxies make it on the
// share files under `shares`, written under `directory` in a state's own bytes. With 20 layers the encoder's
// layers' rings and the four sources' lists, the parts npf_inplace_state_out reads off the chips. With 40 the
// decoder's layers after them (the cache layer 20 whole, its selections reused to 23, the scans again of 24, 28,
// 32 and 36 and their reuse layers to 38, layer 39's window entries) and every layer's ring: over every row of
// the request, or with `counted` over the rows that count toward the state alone. With `spans_path` the request's
// image words take their rows of that file of its images' spans.
static void npf_host_state(const std::string &shares, const std::string &ids_path, uint32_t end,
                           const std::string &directory, uint32_t layers, bool counted, const std::string &spans_path) {
    const auto begin = std::chrono::steady_clock::now();
    npf_host_chained(layers, counted);
    const NpfIdsFile file = npf_read_ids(ids_path);
    const std::span<const int32_t> prompt = npf_host_ids(file, ids_path, end);
    const int32_t *ids = prompt.data();
    const Dsv41PfImages images =
        spans_path.empty() ? Dsv41PfImages{} : dsv41_pf_read_images(spans_path, ids, prompt.size());
    const std::vector<const uint16_t *> *image_rows = spans_path.empty() ? nullptr : &images.rows;
    npf_host_ids_known(prompt, image_rows, end);
    const std::vector<float> norm = dsv41_march_weights(shares, 0u, 0u, 0u, Dsv41HcSquares::dots).w.norm[row_attn];
    const std::vector<uint32_t> map = npf_share_engram_map(shares);
    const auto pictured = std::ranges::count_if(images.rows.begin(), images.rows.begin() + (image_rows ? end : 0u),
                                                [](const uint16_t *row) { return row != nullptr; });
    NpfImageInputs image_inputs(uint32_t(pictured), end);
    image_inputs.take(norm, image_rows, end);
    std::printf("npf host chain: %td of the request's %u positions are image rows%s%s\n", pictured, end,
                image_rows ? " of " : "", spans_path.c_str());
    NpfHostChain chain{shares,
                       end,
                       counted,
                       {[&](uint32_t, uint32_t position) { return uint32_t(ids[position]); },
                        [&](uint32_t token) { return map.at(token); },
                        [&](uint32_t module, uint32_t lookup, uint32_t row) {
                            return dsv41_share_engram_row(shares, module, lookup, row);
                        },
                        [&](uint32_t token) { return npf_share_embed_row(shares, norm, token); },
                        0u,
                        {},
                        [&](uint32_t, uint32_t position) { return image_inputs.at(position); }},
                       {npf_rope_table(end, dsv41_rope_plain), npf_rope_table(end, dsv41_rope_yarn)},
                       npf_host_rows(end),
                       npf_host_rows(end),
                       std::vector<NpfQRow>(end),
                       std::vector<std::vector<uint32_t>>(end),
                       std::vector<std::vector<uint16_t>>(end),
                       {0u, {}, {}},
                       {end, {}, {}, {}, {}},
                       0u};
    npf_host_rows_in(chain.tables, end, chain.rows);
    for (uint32_t layer = 0; layer < layers; ++layer) {
        npf_host_layer(chain, layer);
    }
    if (layers == npf_pipe_max_layers) {
        // The cache layer's entries of the rows the last layer leaves, a position an entry.
        npf_host_source_out(chain.parts, npf_pipe_max_layers,
                            npf_host_source(npf_share_attn_weights(shares, npf_pipe_max_layers), 1u, chain.rows, end));
    }
    const Dsv41UserState state = npf_inplace_state(chain.parts, ids);
    dsv41_write_state(directory, state);
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
    std::printf("npf host chain: %u positions' state by the proxies from %s on the share files under %s, under %s, "
                "sha256 %s: %zu layers' rings and %zu sources' lists in %.1f s, %s, %" PRIu64
                " whole row-layers, %.1f a second\n",
                end, ids_path.c_str(), shares.c_str(), directory.c_str(), npf_inplace_state_sha(state).c_str(),
                state.windows.size(), state.sources.size(), seconds,
                counted ? "the decoder's layers over the rows that count" : "every layer over every row",
                chain.row_layers, double(chain.row_layers) / seconds);
}

} // namespace

// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Next prefill on the release's weights: a layer's weights from the share
// files (dsv41_weights.h, tt_dsv41_load.cpp's readers) in next prefill's layouts, and its benches over them.
// Included by tt_backend.cpp after the share files' readers and the row march.

namespace {

// A routed expert as a chip's DRAM holds it for a unit (npf.h's bank order) from its strips.
std::vector<uint8_t> npf_expert_image(const Dsv41ExpertStrips &strips) {
    std::vector<uint8_t> image;
    image.reserve(TT_NPF_EXPERT_BYTES);
    const auto add = [&](Dsv41Matrix m, uint32_t s) {
        const uint8_t *strip = strips(m, s);
        image.insert(image.end(), strip, strip + dsv41_strip_bytes(m));
    };
    for (uint32_t s = 0; s < TT_DSV41_HIDDEN_CHUNKS; s += 2u) {
        add(dsv41_gate, s);
        add(dsv41_gate, s + 1u);
        add(dsv41_up, s);
        add(dsv41_up, s + 1u);
    }
    for (uint32_t s = 0; s < TT_DSV41_DOWN_STRIPS; ++s) {
        add(dsv41_down, s);
    }
    if (image.size() != TT_NPF_EXPERT_BYTES) {
        throw std::runtime_error("npf: an expert's strips are not TT_NPF_EXPERT_BYTES");
    }
    return image;
}

// The first `jobs` jobs of a column role of every place from the share files' sections, [place][job].
std::vector<std::vector<uint8_t>> npf_role_jobs(const Dsv41Sections &sections, uint32_t role, uint32_t jobs) {
    std::vector<std::vector<uint8_t>> w(size_t(TT_DSV41_BLOCK_CHIPS) * jobs);
    host_parallel(w.size(), [&](size_t i) { w[i] = sections(uint32_t(i / jobs), role, uint32_t(i % jobs)); });
    return w;
}

// The experts file of the share files under `shares` that holds layer `layer`'s routed expert `expert`.
Dsv41Held npf_share_experts(const std::string &shares, uint32_t layer, uint32_t expert) {
    return dsv41_hold(dsv41_experts_path(shares, layer, expert / dsv41_layer_chip_experts(layer)), Dsv41Hold::touched);
}

// Layer `layer`'s router's bias of an image's rows (the release's gate.bias_vl), every expert's in order: the file
// a separate script writes beside the layer's tables files.
std::vector<float> npf_share_router_bias_vl(const std::string &shares, uint32_t layer) {
    const std::string path = dsv41_tables_directory(shares, layer) + "/router_bias_vl.f32";
    std::vector<float> bias(TT_DSV41_EXPERTS);
    std::ifstream in(path, std::ios::binary);
    in.read((char *)bias.data(), std::streamsize(bias.size() * sizeof(float)));
    if (!in || in.peek() != std::ifstream::traits_type::eof()) {
        throw std::runtime_error("npf real: " + path + " is not the layer's " + std::to_string(TT_DSV41_EXPERTS) +
                                 " experts' bias of image rows (tt-lab requant --dsv41 CHECKPOINT --image-bias makes "
                                 "it)");
    }
    return bias;
}

// Layer `layer`'s FFN half's weights from the share files under `shares`, as the row march reads them
// (dsv41_march_weights). A layer bench's first site expands the attention's output under the attention site's mix
// and norms the FFN's x; its second expands the FFN's output under the FFN site's mix and norms the x of the
// attention of the layer after. Every routed expert has its own image (none without `images`), and the shared
// expert's places a wide expert's image of its column jobs' sections, BFP8 as the release's FP8 is held.
NpfFfnWeights npf_share_ffn_weights(const std::string &shares, uint32_t layer, bool images = true) {
    constexpr uint32_t planes = TT_DSV41_HC_DOT_PLANES, routed = TT_DSV41_EXPERTS;
    const Dsv41MarchWeights march = dsv41_march_weights(shares, layer, 0u, planes, Dsv41HcSquares::dots);
    const Dsv41RowWeights &own = march.w;
    const Dsv41RowWeights after = dsv41_march_weights(shares, layer + 1u, 0u, planes, Dsv41HcSquares::dots).w;
    const uint32_t mixes[2] = {row_attn, row_ffn};
    NpfFfnWeights w;
    w.router = {own.router, own.bias, npf_share_router_bias_vl(shares, layer)};
    w.norm[0] = own.norm[row_ffn];
    w.norm[1] = after.norm[row_attn];
    for (uint32_t site = 0; site < 2u; ++site) {
        w.params[site] = own.params[mixes[site]];
        for (uint32_t place = 0; place < TT_DSV41_BLOCK_CHIPS; ++place) {
            w.held[site].push_back(dsv41_hc_dot_planes(own.hc_blocks[mixes[site]].at(place)));
        }
    }
    const uint32_t chip_experts = dsv41_layer_chip_experts(layer);
    w.images.resize(TT_NPF_EXPERT_PLACES);
    for (uint32_t first = 0; images && first < routed; first += chip_experts) {
        const Dsv41Held file = npf_share_experts(shares, layer, first);
        for (uint32_t e = first; e < first + chip_experts; ++e) {
            w.images[e] = npf_expert_image(dsv41_held_expert(file, layer, e));
        }
    }
    w.shared_up = npf_role_jobs(march.sections, TT_DSV41_SHARED_GATE_UP, TT_DSV41_SHARED_GATE_UP_JOBS);
    w.shared_down = npf_role_jobs(march.sections, TT_DSV41_SHARED_DOWN, TT_DSV41_SHARED_DOWN_JOBS);
    w.images[routed] = npf_wide_image(w.shared_up, w.shared_down);
    w.images[routed + 1u] = w.images[routed];
    return w;
}

// Tile `from_tile` of a share file's job `from` over `k_chunks` K chunks (its role's sections) into tile `to_tile`
// of the job at `to`, whose sections are of `to_section` K chunks: a tile's rows keep their exponents and datums
// whatever the sections or the tile's place among a job's four.
void npf_lay_tile(const std::vector<uint8_t> &from, uint32_t from_tile, uint32_t k_chunks, uint8_t *to,
                  uint32_t to_section, uint32_t to_tile) {
    const uint32_t from_section = dsv41_shared_section_chunks(k_chunks);
    if (from_section == 0u ||
        from.size() != size_t(k_chunks / from_section) * dsv41_shared_w_section_bytes(from_section) ||
        k_chunks % to_section) {
        throw std::runtime_error("npf real: a job's sections are not its role's over " + std::to_string(k_chunks) +
                                 " K chunks");
    }
    for (uint32_t at = 0; at < k_chunks * TT_MVMUL_TILE_DIM; ++at) {
        const uint32_t chunk = at / TT_MVMUL_TILE_DIM, row = at % TT_MVMUL_TILE_DIM;
        to[npf_w_exponent(to_section, chunk, to_tile, row)] = from[npf_w_exponent(from_section, chunk, from_tile, row)];
        std::memcpy(to + npf_w_datums(to_section, chunk, to_tile, row),
                    from.data() + npf_w_datums(from_section, chunk, from_tile, row), 16u);
    }
}
// A job whole, its tiles in their places.
void npf_lay_job(const std::vector<uint8_t> &from, uint32_t k_chunks, uint8_t *to, uint32_t to_section) {
    for (uint32_t t = 0; t < TT_DSV41_SHARED_TILES; ++t) {
        npf_lay_tile(from, t, k_chunks, to, to_section, t);
    }
}

// Layer `layer`'s attention's weights from the share files under `shares` as the q and o tiles stream them and
// their proxies take them (NpfAttnWeights): the share files' column jobs (a place's 64 output columns over the
// whole K, dsv41_weights.cpp's job_tile) in next prefill's order and sections. q_a's and kv's jobs are a place's in
// turn; a q_b job here is one 16-dim chunk of four heads, a tile a head; wo_a's and wo_b's are a place's in turn.
// The norms' weights and the heads' sinks are the layer's tables'. A source layer's unit has its compressor's jobs
// (the share files' q_a/kv role's last, a place's kv's then its gate's; here the kv's a place after another, then
// the gate's) and its index q jobs (the q_b role's last, dim chunk c of a place's index heads, a tile a head; here
// a dim chunk's a place after another), and the compressor's norms and wk are the compressors' set's.
NpfAttnWeights npf_share_attn_weights(const std::string &shares, uint32_t layer) {
    constexpr uint32_t places = TT_DSV41_BLOCK_CHIPS, tiles = TT_DSV41_SHARED_TILES, columns = tiles * 16u;
    constexpr uint32_t front_jobs = TT_NPF_Q_FRONT_JOBS, q_a_jobs = TT_DSV41_QKV_Q_A_JOBS;
    constexpr uint32_t front_k = TT_DSV41_GATE_UP_K_TILES, front_section = TT_NPF_Q_FRONT_SECTION_CHUNKS;
    constexpr uint32_t b_section = TT_DSV41_WO_B_SECTION_CHUNKS, bank = TT_NPF_DENSE_BANK_BYTES;
    static_assert(TT_NPF_OA_JOB_BANKS * bank ==
                      TT_DSV41_WO_A_K_TILES / front_section * dsv41_shared_w_section_bytes(front_section) &&
                  TT_NPF_OB_JOB_BANKS * bank ==
                      TT_DSV41_WO_B_K_TILES / b_section * dsv41_shared_w_section_bytes(b_section) &&
                  front_jobs == q_a_jobs + 1u && TT_DSV41_HEAD_DIM % columns == 0u);
    const bool source = dsv41_ships_compressor(layer);
    const uint32_t qkv_jobs = source ? TT_DSV41_QKV_JOBS : front_jobs;
    const uint32_t q_b_jobs = source ? TT_DSV41_Q_B_ROLE_JOBS : TT_DSV41_Q_B_JOBS;
    const Dsv41MarchWeights m = dsv41_march_weights(shares, layer, 0u, 0u, Dsv41HcSquares::dots);
    NpfAttnWeights w;
    w.q.resize(npf_q_unit_bytes(source));
    const auto front_at = [&](uint32_t job) {
        return w.q.data() + npf_q_bank_at(job * TT_NPF_Q_FRONT_JOB_BANKS, source);
    };
    const auto q_b_at = [&](uint32_t job) {
        return w.q.data() + npf_q_bank_at(npf_q_front_banks(source) + job * TT_NPF_Q_B_JOB_BANKS, source);
    };
    const std::vector<std::vector<uint8_t>> qkv = npf_role_jobs(m.sections, TT_DSV41_SHARED_QKV, qkv_jobs);
    for (uint32_t g = 0; g < places * front_jobs; ++g) {
        npf_lay_job(qkv[g / front_jobs * qkv_jobs + g % front_jobs], front_k, front_at(g), front_section);
    }
    for (uint32_t g = 0; source && g < TT_DSV41_COMPRESS_JOBS * places; ++g) {
        npf_lay_job(qkv[g % places * qkv_jobs + dsv41_qkv_compress_job(g / places)], front_k,
                    front_at(places * front_jobs + g), front_section);
    }
    // Head h's dims from 16 c are in its place's q_b job of those 64 columns of the place's heads.
    const std::vector<std::vector<uint8_t>> q_b = npf_role_jobs(m.sections, TT_DSV41_SHARED_Q_B, q_b_jobs);
    for (uint32_t at = 0; at < TT_NPF_Q_B_JOBS * tiles; ++at) {
        const uint32_t g = at / tiles, t = at % tiles, c = g / TT_NPF_Q_B_CHUNK_JOBS;
        const uint32_t head = g % TT_NPF_Q_B_CHUNK_JOBS * tiles + t;
        const uint32_t column = head % TT_DSV41_GROUP_HEADS * TT_DSV41_HEAD_DIM + c * 16u;
        npf_lay_tile(q_b[head / TT_DSV41_GROUP_HEADS * q_b_jobs + column / columns], column % columns / 16u,
                     TT_DSV41_Q_B_K_TILES, q_b_at(g), TT_DSV41_Q_B_SECTION_CHUNKS, t);
    }
    for (uint32_t g = 0; source && g < TT_NPF_Q_INDEX_JOBS; ++g) {
        npf_lay_job(q_b[g % places * q_b_jobs + TT_DSV41_Q_B_JOBS + g / places], TT_DSV41_Q_B_K_TILES,
                    q_b_at(TT_NPF_Q_B_JOBS + g), TT_DSV41_Q_B_SECTION_CHUNKS);
    }
    if (source) {
        const Dsv41CompressWeights held = dsv41_share_compress(shares, layer);
        w.compress = {held.norm, held.knorm, held.wk};
    }
    if (source && (w.compress.norm.size() != TT_DSV41_HEAD_DIM || w.compress.knorm.size() != TT_DSV41_INDEX_DIM ||
                   w.compress.wk.size() != TT_NPF_COMPRESS_WK_BYTES / 2u)) {
        throw std::runtime_error("npf real: layer " + std::to_string(layer) +
                                 "'s compressor's set is not its norms' weights and wk's strips");
    }
    w.oa.resize(size_t(TT_NPF_OA_UNIT_BANKS) * bank);
    const std::vector<std::vector<uint8_t>> wo_a = npf_role_jobs(m.sections, TT_DSV41_SHARED_WO_A, TT_DSV41_WO_A_JOBS);
    for (size_t j = 0; j < wo_a.size(); ++j) {
        npf_lay_job(wo_a[j], TT_DSV41_WO_A_K_TILES, w.oa.data() + j * TT_NPF_OA_JOB_BANKS * bank, front_section);
    }
    w.ob.resize(size_t(TT_NPF_OB_UNIT_BANKS) * bank);
    const std::vector<std::vector<uint8_t>> wo_b = npf_role_jobs(m.sections, TT_DSV41_SHARED_WO_B, TT_DSV41_WO_B_JOBS);
    for (size_t j = 0; j < wo_b.size(); ++j) {
        npf_lay_job(wo_b[j], TT_DSV41_WO_B_K_TILES, w.ob.data() + j * TT_NPF_OB_JOB_BANKS * bank, b_section);
    }
    // q_norm's weights a place's q_a chunks in turn; here a q_a job's four tiles', its absent tiles' unread.
    constexpr uint32_t place_values = TT_DSV41_Q_A_CHUNKS * 16u;
    w.q_norm.assign(size_t(places) * q_a_jobs * columns, 0.0f);
    for (uint32_t i = 0; i < places * place_values; ++i) {
        w.q_norm[i / place_values * q_a_jobs * columns + i % place_values] = m.w.q_norm.at(i);
    }
    w.kv_norm = m.w.kv_norm;
    w.sinks = m.sinks;
    w.q_srca = npf_q_srca(w.q);
    w.o_srca = npf_o_srca(w.oa, w.ob);
    return w;
}

// Whether the model's layer `layer` scans the cache layer's lists again (24, 28, 32, 36): it ships an indexer and
// no compressor.
static bool npf_layer_scans_again(uint32_t layer) {
    return dsv41_ships_indexer(layer) && !dsv41_ships_compressor(layer);
}
// Such a layer's attention's weights from the share files as its q tiles stream them (NpfLayerKind::scan): its
// unit in a source's form, the front and q_b as npf_share_attn_weights lays them, the compressor's banks between
// them zeros, and its index q jobs laid as a source's (the q_b role's last, a dim chunk's a place after another).
static NpfAttnWeights npf_share_scan_attn_weights(const std::string &shares, uint32_t layer) {
    constexpr uint32_t places = TT_DSV41_BLOCK_CHIPS, role_jobs = TT_DSV41_Q_B_ROLE_JOBS;
    constexpr uint32_t front = TT_NPF_Q_FRONT_BANKS * TT_NPF_Q_FRONT_BANK_BYTES;
    constexpr uint32_t q_b_at = npf_q_bank_at(npf_q_front_banks(true), true);
    if (!npf_layer_scans_again(layer)) {
        throw std::runtime_error("npf real: layer " + std::to_string(layer) +
                                 " does not scan again: it ships no indexer, or a compressor with it");
    }
    NpfAttnWeights w = npf_share_attn_weights(shares, layer);
    const std::vector<uint8_t> plain = std::move(w.q);
    w.q.assign(npf_q_unit_bytes(true), 0u);
    std::copy_n(plain.begin(), front, w.q.begin());
    std::copy(plain.begin() + front, plain.end(), w.q.begin() + q_b_at);
    const Dsv41MarchWeights m = dsv41_march_weights(shares, layer, 0u, 0u, Dsv41HcSquares::dots);
    const std::vector<std::vector<uint8_t>> q_b = npf_role_jobs(m.sections, TT_DSV41_SHARED_Q_B, role_jobs);
    for (uint32_t g = 0; g < TT_NPF_Q_INDEX_JOBS; ++g) {
        uint8_t *const job = w.q.data() + q_b_at + (TT_NPF_Q_B_JOBS + g) * TT_NPF_Q_B_JOB_BANKS * TT_NPF_Q_B_BANK_BYTES;
        npf_lay_job(q_b[g % places * role_jobs + TT_DSV41_Q_B_JOBS + g / places], TT_DSV41_Q_B_K_TILES, job,
                    TT_DSV41_Q_B_SECTION_CHUNKS);
        if (std::all_of(job, job + TT_NPF_Q_B_JOB_BANKS * TT_NPF_Q_B_BANK_BYTES, [](uint8_t b) { return b == 0u; })) {
            throw std::runtime_error("npf real: layer " + std::to_string(layer) +
                                     "'s share files hold an index q job of zeros, no indexer's");
        }
    }
    w.q_srca = npf_q_srca(w.q);
    return w;
}

std::vector<uint8_t> npf_share_embed_row(const std::string &shares, const std::vector<float> &norm, uint32_t token);
void npf_image_inputs(const std::vector<float> &norm, const uint16_t *row, uint8_t *inputs);
NpfEngramWeights npf_share_engram_weights(const std::string &shares, uint32_t module);
std::vector<uint32_t> npf_share_engram_map(const std::string &shares);
using NpfEmbed = std::function<std::vector<uint8_t>(uint32_t)>;
// Whether `chip` holds the tokens' table at `addr`: the first and last tokens of every channel as `embed` has them,
// and the first channel's tokens whose rows a whole table's mark falls in (npf_table_marks), which a bench that
// marked after the table was laid has spoiled. A token's record of the table is `bytes`, here and below.
static bool npf_embed_resident(TtSimApi &api, size_t chip, const NpfEmbed &embed, uint32_t bytes, uint32_t addr) {
    constexpr uint32_t channels = TT_BH_DRAM_CHANNELS, vocab = TT_DSV41_VOCAB;
    const auto held = [&](uint32_t token) {
        std::vector<uint8_t> got(bytes);
        read_tile_bytes(api, chip, dram_endpoint(token % channels, 1u).coord, addr + token / channels * bytes,
                        got.data(), got.size());
        return got == embed(token);
    };
    bool resident = true;
    for (uint32_t edge = 0; resident && edge < 2u * channels; ++edge) {
        resident = held(edge < channels ? edge : vocab - 1u - edge % channels);
    }
    for (const std::array<uint32_t, 2> &mark : npf_table_marks()) {
        const uint64_t first = mark[0] < addr ? 0u : (mark[0] - addr) / bytes;
        const uint64_t end =
            uint64_t(mark[0]) + mark[1] <= addr ? 0u : (uint64_t(mark[0]) + mark[1] - addr - 1u) / bytes + 1u;
        for (uint64_t row = first; resident && row < end && row * channels < vocab; ++row) {
            resident = held(uint32_t(row * channels));
        }
    }
    return resident;
}
// The tokens' table by `embed`, a channel's part each.
static std::vector<std::vector<uint8_t>> npf_embed_table(const NpfEmbed &embed, uint32_t bytes) {
    constexpr uint32_t channels = TT_BH_DRAM_CHANNELS, vocab = TT_DSV41_VOCAB;
    if (embed(0u).size() != bytes) {
        throw std::runtime_error("npf real: a token's layer 0 inputs are not the table's bytes");
    }
    std::vector<std::vector<uint8_t>> table(channels);
    for (uint32_t channel = 0; channel < channels; ++channel) {
        const uint32_t tokens = (vocab + channels - 1u - channel) / channels;
        table[channel].resize(size_t(tokens) * bytes);
        host_parallel(tokens, [&](size_t at) {
            const std::vector<uint8_t> row = embed(uint32_t(at) * channels + channel);
            std::memcpy(table[channel].data() + at * bytes, row.data(), bytes);
        });
    }
    return table;
}
// Writes the tokens' table `table` to `chip` at `addr` and returns its bytes.
static uint64_t npf_write_embed_table(TtSimApi &api, size_t chip, const std::vector<std::vector<uint8_t>> &table,
                                      uint32_t addr) {
    uint64_t written = 0;
    for (uint32_t channel = 0; channel < table.size(); ++channel) {
        write_tile_bytes(api, chip, dram_endpoint(channel, 1u).coord, addr, table[channel].data(),
                         table[channel].size());
        written += table[channel].size();
    }
    return written;
}

// Whether a lay takes a kept store as held from a run before: by `resident`'s samples where the run holds
// (NpfInplaceRun's hold_laid); where it does not, no sample is read and the store is written.
static bool npf_lay_holds(bool hold_laid, const std::function<bool()> &resident) {
    return hold_laid && resident();
}
// A lay's hold (npf_lay_holds): a run that does not hold reads no sample and holds nothing, one that holds goes by
// its samples, and a run holds only where its maker says so.
void npf_lay_hold_test() {
    uint32_t sampled = 0;
    const auto samples = [&](bool resident) {
        return [&sampled, resident] {
            ++sampled;
            return resident;
        };
    };
    if (npf_lay_holds(false, samples(true)) || npf_lay_holds(false, samples(false)) || sampled != 0u) {
        throw std::runtime_error("npf lay hold test: a run that does not hold took a store as held or read its "
                                 "samples");
    }
    if (!npf_lay_holds(true, samples(true)) || npf_lay_holds(true, samples(false)) || sampled != 2u) {
        throw std::runtime_error("npf lay hold test: a run that holds did not go by its store's samples");
    }
    if (NpfInplaceRun().hold_laid) {
        throw std::runtime_error("npf lay hold test: a run holds that no maker said holds");
    }
    std::printf("npf lay hold test: a run that does not hold reads no sample of a kept store and writes it, one "
                "that holds goes by its samples, and a run holds only where its maker says so\n");
}

// The tokens' table by `embed` at `addr` on each of the first `chips` chips that does not hold it (`hold_laid`:
// npf_lay_holds).
static void npf_lay_embed_tables(TtSimApi &api, uint32_t chips, const NpfEmbed &embed, uint32_t bytes, uint32_t addr,
                                 bool hold_laid) {
    const auto begin = std::chrono::steady_clock::now();
    std::vector<size_t> bare;
    for (size_t chip = 0; chip < chips; ++chip) {
        if (!npf_lay_holds(hold_laid, [&] { return npf_embed_resident(api, chip, embed, bytes, addr); })) {
            bare.push_back(chip);
        }
    }
    uint64_t written = 0;
    if (!bare.empty()) {
        const std::vector<std::vector<uint8_t>> table = npf_embed_table(embed, bytes);
        host_parallel(bare.size(), [&](size_t i) { (void)npf_write_embed_table(api, bare[i], table, addr); });
        for (const std::vector<uint8_t> &part : table) {
            written += part.size() * bare.size();
        }
    }
    std::printf("npf real in place, the tokens' table whole on %u chips: %zu held it from a run before, %.1f GB "
                "written in %.0f s\n",
                chips, size_t(chips) - bare.size(), double(written) * 1e-9,
                std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count());
}

// The tokens' table at `addr` of the first `chips` chips back against `embed`'s, whole (--check-laid 1).
static void npf_check_embed_tables(TtSimApi &api, uint32_t chips, const NpfEmbed &embed, uint32_t bytes,
                                   uint32_t addr) {
    const auto begin = std::chrono::steady_clock::now();
    const std::vector<std::vector<uint8_t>> table = npf_embed_table(embed, bytes);
    NpfLaidReport report;
    host_parallel(chips, [&](size_t chip) {
        const NpfLaidVisit check = npf_laid_check(api, chip, report);
        for (uint32_t channel = 0; channel < table.size(); ++channel) {
            check({"tokens' table", 0u, channel, addr, table[channel].data(), table[channel].size()});
        }
    });
    npf_laid_report("the tokens' table", chips, report,
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count());
}

// Engram's tables' halves in place (npf_engram.h, TT_NPF_ENGRAM_HALVES): half `half`'s lookup, its prime and its
// place of `store` on its chip.
struct NpfEngramHalf {
    uint32_t half, module, lookup, part, prime, addr;
};
static NpfEngramHalf npf_engram_half_of(const Dsv41EngramLayout &layout, const NpfBenchStore &store, uint32_t half) {
    const uint32_t module = half / 2u / TT_DSV41_ENGRAM_LOOKUPS, lookup = half / 2u % TT_DSV41_ENGRAM_LOOKUPS;
    return {half, module, lookup, half % 2u, layout.hash[module].prime[lookup], store.of(half / TT_EP32_CHIPS)};
}
// `count` rows of a half's channel from its row `first` there, from the lookup's set under `shares`.
static std::vector<uint8_t> npf_engram_half_read(const std::string &shares, const NpfEngramHalf &h, uint32_t channel,
                                                 uint32_t first, uint32_t count) {
    const std::string path =
        dsv41_engram_bucket_directory(shares, h.module, h.lookup) + "/" + dsv41_engram_bucket_name(channel);
    const std::vector<uint8_t> rows =
        dsv41_read_parts(path, dsv41_engram_bucket_record(channel),
                         npf_engram_half_first(h.prime, h.part) / TT_BH_DRAM_CHANNELS + first, count);
    if (rows.size() != size_t(count) * TT_DSV41_ENGRAM_ROW_BYTES) {
        throw std::runtime_error("npf real: " + path + " does not hold its half's rows");
    }
    return rows;
}
// A half as its chip holds it: a channel's rows to `visit`.
static void npf_engram_half_laid(const std::string &shares, const NpfEngramHalf &h, const NpfLaidVisit &visit) {
    for (uint32_t channel = 0; channel < TT_BH_DRAM_CHANNELS; ++channel) {
        const uint32_t rows = npf_engram_half_rows(h.prime, h.part, channel);
        if (uint64_t(rows) * TT_DSV41_ENGRAM_ROW_BYTES > TT_NPF_ENGRAM_HALF_BYTES) {
            throw std::runtime_error("npf real: a half of Engram's lookup passes its place");
        }
        const std::vector<uint8_t> bytes = npf_engram_half_read(shares, h, channel, 0u, rows);
        visit({"Engram's tables", h.half, channel, h.addr, bytes.data(), bytes.size()});
    }
}
// Whether `chip` holds the half: of every channel its first and last rows and eight between as the set has them,
// and the first channel's rows a whole table's mark falls in (npf_table_marks).
static bool npf_engram_half_resident(TtSimApi &api, size_t chip, const std::string &shares, const NpfEngramHalf &h) {
    constexpr uint32_t row_bytes = TT_DSV41_ENGRAM_ROW_BYTES;
    for (uint32_t channel = 0; channel < TT_BH_DRAM_CHANNELS; ++channel) {
        const uint32_t rows = npf_engram_half_rows(h.prime, h.part, channel);
        std::vector<uint32_t> sampled = {0u, rows - 1u};
        for (uint32_t k = 1; k <= 8u; ++k) {
            sampled.push_back(uint32_t(uint64_t(k) * 0x9E3779B1u % rows));
        }
        for (const std::array<uint32_t, 2> &mark : npf_table_marks()) {
            const uint64_t end = uint64_t(mark[0]) + mark[1];
            const bool in = channel == 0u && end > h.addr && mark[0] < uint64_t(h.addr) + uint64_t(rows) * row_bytes;
            const uint32_t from = mark[0] > h.addr ? (mark[0] - h.addr) / row_bytes : 0u;
            for (uint32_t row = from; in && row < rows && uint64_t(h.addr) + uint64_t(row) * row_bytes < end; ++row) {
                sampled.push_back(row);
            }
        }
        for (uint32_t row : sampled) {
            std::vector<uint8_t> got(row_bytes);
            read_tile_bytes(api, chip, dram_endpoint(channel, 1u).coord, h.addr + row * row_bytes, got.data(),
                            got.size());
            if (got != npf_engram_half_read(shares, h, channel, row, 1u)) {
                return false;
            }
        }
    }
    return true;
}
// Engram's tables' halves on the 32 chips at `store`, each chip's from the sets under `shares` where it does not
// hold them (`hold_laid`: npf_lay_holds).
static void npf_lay_engram_halves(TtSimApi &api, const std::string &shares, const NpfBenchStore &store,
                                  bool hold_laid) {
    const auto begin = std::chrono::steady_clock::now();
    const Dsv41EngramLayout layout = dsv41_engram_layout();
    std::atomic<uint64_t> written{0};
    std::atomic<uint32_t> held{0};
    host_parallel(TT_EP32_CHIPS, [&](size_t chip) {
        for (uint32_t place = 0; place < TT_NPF_ENGRAM_HALF_PLACES; ++place) {
            const NpfEngramHalf h = npf_engram_half_of(layout, store, place * TT_EP32_CHIPS + uint32_t(chip));
            if (npf_lay_holds(hold_laid, [&] { return npf_engram_half_resident(api, chip, shares, h); })) {
                ++held;
                continue;
            }
            npf_engram_half_laid(shares, h, [&](const NpfLaid &laid) {
                npf_laid_write(api, chip)(laid);
                written += laid.size;
            });
        }
    });
    std::printf("npf real in place, Engram's tables in halves, %u a chip on %u chips: %u of %u held from a run "
                "before, %.1f GB written in %.0f s\n",
                TT_NPF_ENGRAM_HALF_PLACES, TT_EP32_CHIPS, held.load(), TT_NPF_ENGRAM_HALVES,
                double(written.load()) * 1e-9,
                std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count());
}
// Every chip's halves back against the sets under `shares`, whole (--check-laid 1).
static void npf_check_engram_halves(TtSimApi &api, const std::string &shares, const NpfBenchStore &store) {
    const auto begin = std::chrono::steady_clock::now();
    const Dsv41EngramLayout layout = dsv41_engram_layout();
    NpfLaidReport report;
    host_parallel(TT_EP32_CHIPS, [&](size_t chip) {
        for (uint32_t place = 0; place < TT_NPF_ENGRAM_HALF_PLACES; ++place) {
            npf_engram_half_laid(shares, npf_engram_half_of(layout, store, place * TT_EP32_CHIPS + uint32_t(chip)),
                                 npf_laid_check(api, chip, report));
        }
    });
    npf_laid_report("Engram's tables' halves", TT_EP32_CHIPS, report,
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count());
}

// The in-place bench (npf_inplace_bench) with a chunk's layers the model's from `run.first` on, on the release's
// weights from the share files under `run.shares`: each layer's router, sites, shared expert and attention's jobs,
// norms, sinks and RoPE kind, a chip's routed experts read as it is laid. The rows are the bench's random ones and
// a reuse layer's main KV and selections the bench's. A layer runs as its kind, a window layer on its window alone
// and a reuse layer on its source's entries and selections, or with no source in the run before it on the
// bench's; a source layer makes its rows' entries, every home's cast to the others, and its selections by its
// scan of the request's index K; after layers 0 and 13 Engram adds to the rows that go on, their x records
// written by the host from the tables' rows (no serving path: the lookups are not in place); a run from layer 0 takes
// its chunks' rows in by token id from the tokens' table on every chip, a position's token a draw over the
// vocabulary, and from another layer the bench's random rows; the encoder's whole from layer 0 leaves the cache
// layer's entries too, every home its own rows' at ratio 1 of what layer 19 left; a request that ends inside the
// last chunk (`run.end`) runs that chunk whole, the positions from its end on its ids from the first again, which
// no row before the end attends, and each layer's ring at the end lands on the home after it; or (`run.as_reuse`) any
// of the encoder's, each run as a reuse layer on its own weights: a window layer then also attends the bench's
// selections, and a source's compressor, scan and select are not run.
// What a layer's placement asks of the chips a lap by its heat (npf_placement_load), a line: each chip's routed
// units, its chains (the experts it streams at once when they are one round's) and its most chains from one DRAM
// channel, in the chips' order, each tray's chains, then the most of each beside what a placement by heat may
// ask, the layer's bound `bound`.
static void npf_print_placement_load(const char *name, uint32_t layer, const std::vector<NpfChipLoad> &loads,
                                     const NpfPlacementBound &bound) {
    std::string units, chains, readers, trays;
    NpfChipLoad most{};
    uint32_t most_tray = 0;
    for (const NpfChipLoad &load : loads) {
        units += " " + std::to_string(load.units);
        chains += " " + std::to_string(load.chains);
        readers += " " + std::to_string(load.readers);
        most = {std::max(most.units, load.units), std::max(most.chains, load.chains),
                std::max(most.readers, load.readers)};
    }
    for (uint32_t tray : npf_tray_chains(loads)) {
        trays += " " + std::to_string(tray);
        most_tray = std::max(most_tray, tray);
    }
    std::printf("npf placement, layer %u %s: a chip's routed units%s; its chains%s; its most chains from one "
                "channel%s; a tray's chains%s; at the most %u units (a placement by heat may ask %u), %u chains a "
                "chip (%.0f MB of banks streamed), %u from a channel (%u) and %u chains a tray\n",
                layer, name, units.c_str(), chains.c_str(), readers.c_str(), trays.c_str(), most.units, bound.units,
                most.chains, most.chains * double(TT_NPF_EXPERT_BYTES) / 1e6, most.readers, bound.readers, most_tray);
}

// A request of a lay in place on the release's weights (npf_real_inplace_open), a run on it: its positions' ids
// from its first, or none for the bench's draw over the vocabulary; the position its chunks are from, 0 or where a
// turn begun from a held state starts (npf_start_floor), the host laying that state in the run's `before`; its
// laps, whole chunks from there; its end inside the last chunk, or 0 at that chunk's end; and the run's own
// (NpfInplaceMake).
// On a posted lay (NpfInplaceRun's posted) a request is its last chunk posted to the lay's one run, the chunks
// before it the posts before, its laps in one post or the run's post_laps a post; its `launched` is called behind
// the chunk's first post and its `ended` once the chunk's laps have.
// The maker returns the chunk of the programs' table the request's last chunk ran in: where its rings lie.
// On a posted lay with upper laps (NpfInplaceRun's upper_laps) its chunk's posts name the encoder's laps and then
// `upper` of the upper ones: a request's last chunk's alone, from position 0 or going on from the chunk before as
// the chips hold it in the table's chunk before, or the first chunk of a turn begun from a held state, whose every
// ring the host lays in the run's `before`.
// With images, `image_rows` is the prompt's rows by position (dsv41_image_word_rows): the row of an id that is an
// image's word, null of any other.
// On a packed lay (NpfInplaceRun's pack) a run's chunk is the requests' of `packed`, the ids of each in the order of
// the lay's pack, their own ends the pack's: the run's `ids` are none and its `end` 0.
// A server's packed chunk (turn packing) is posted as its requests' `parts` (NpfChunkPart), each a prompt of `packed`
// in their order, from position 0 or its turn's start, to its own end (npf_chunk_part_end): the request's ids are
// none, its start and end 0, its laps a chunk's and no images. Its turns' held states are laid onto their own homes
// in its `before`, and its posts name `upper` upper laps, each request's over its own homes.
struct NpfRealRequest {
    std::span<const int32_t> ids;
    uint32_t start, passes, end;
    NpfInplaceMake make;
    uint32_t upper = 0;
    const std::vector<const uint16_t *> *image_rows = nullptr;
    std::vector<std::span<const int32_t>> packed = {};
    std::vector<NpfChunkPart> parts = {};
};
using NpfRealMaker = std::function<uint32_t(const NpfRealRequest &)>;

// The layer 0 inputs of a request's image rows (npf_image_inputs), a slot a row in the positions' order, in room
// taken once for `rows` rows of a request of `reach` positions at the most, and each position's slot.
struct NpfImageInputs {
    static constexpr uint32_t none = UINT32_MAX;
    std::vector<uint8_t> inputs;
    std::vector<uint32_t> slots, positions;

    NpfImageInputs(uint32_t rows, uint32_t reach)
        : inputs(size_t(rows) * TT_NPF_EMBED_BYTES), slots(rows ? reach : 0u, none) {
        positions.reserve(rows);
    }
    // The inputs of the rows of `rows` (a request's by position, or null) below `held` positions, under layer 0's
    // attention norm `norm`, in place of the request's before.
    void take(const std::vector<float> &norm, const std::vector<const uint16_t *> *rows, uint32_t held) {
        std::ranges::fill(slots, none);
        positions.clear();
        for (uint32_t p = 0; rows && p < held; ++p) {
            if ((*rows)[p] != nullptr) {
                positions.push_back(p);
            }
        }
        if (positions.size() * TT_NPF_EMBED_BYTES > inputs.size() || (!positions.empty() && held > slots.size())) {
            throw std::runtime_error("npf real: " + std::to_string(positions.size()) + " image rows below " +
                                     std::to_string(held) + " positions pass the room taken for " +
                                     std::to_string(inputs.size() / TT_NPF_EMBED_BYTES) + " rows of " +
                                     std::to_string(slots.size()) + " positions");
        }
        host_parallel(positions.size(), [&](size_t slot) {
            slots[positions[slot]] = uint32_t(slot);
            npf_image_inputs(norm, (*rows)[positions[slot]], inputs.data() + slot * TT_NPF_EMBED_BYTES);
        });
    }
    // The image's row's inputs at `position`.
    const uint8_t *at(uint32_t position) const {
        const uint32_t slot = position < slots.size() ? slots[position] : none;
        if (slot == none) {
            throw std::runtime_error("npf real: position " + std::to_string(position) + " holds no image's row");
        }
        return inputs.data() + size_t(slot) * TT_NPF_EMBED_BYTES;
    }
};

// Whether `id` is one a request holds at a position whose image row is `row` (null: none): an image's word there,
// a token of the vocabulary elsewhere.
static bool npf_real_id_known(int32_t id, const uint16_t *row) {
    return row != nullptr ? dsv41_image_word_is(id) : uint32_t(id) < TT_DSV41_VOCAB;
}

// Throws unless `of` is a request the lay of `run` takes: whole chunks of laps, its end within them, and ids for
// every position before its end, each a token of the vocabulary or an image's word with its row, the image rows
// no more than the lay's, on a lay from layer 0 as itself.
static void npf_real_request_require(const NpfInplaceRun &run, const NpfRealRequest &of) {
    if (run.layers == 0u || of.passes == 0u || of.passes % run.layers) {
        throw std::runtime_error("npf real in place: a request's " + std::to_string(of.passes) +
                                 " laps are not whole chunks of the lay's " + std::to_string(run.layers) + " layers");
    }
    const uint32_t chunk_rows = (run.homes ? run.homes : run.chips) * run.rows;
    const uint32_t positions = of.start + chunk_rows * (of.passes / run.layers);
    if (of.end && (of.ids.empty() || of.end > positions || of.end <= of.start)) {
        throw std::runtime_error("npf real in place: a request's end is an ids file's request's, within the run's "
                                 "positions " +
                                 std::to_string(of.start) + " to " + std::to_string(positions));
    }
    if (of.start && of.ids.empty()) {
        throw std::runtime_error("npf real in place: a request from position " + std::to_string(of.start) +
                                 " is an ids file's request's");
    }
    if (of.upper > run.upper_laps) {
        throw std::runtime_error("npf real in place: a request's " + std::to_string(of.upper) +
                                 " upper laps are the lay's " + std::to_string(run.upper_laps) + " or fewer");
    }
    // The request's positions: the run's, or those before its end, from which on the rows take its ids again.
    const uint32_t held = of.end ? of.end : positions;
    const bool tokens = run.first == 0u && !run.as_reuse;
    if (!of.ids.empty() && (!tokens || of.ids.size() < held)) {
        throw std::runtime_error("npf real in place: the request's " + std::to_string(of.ids.size()) +
                                 " ids are fewer than the run's " + std::to_string(held) +
                                 " rows, or the run is not from layer 0 as itself");
    }
    if (of.image_rows && (of.ids.empty() || of.image_rows->size() < held)) {
        throw std::runtime_error("npf real in place: a request's image rows are its ids' positions', a row or none "
                                 "each of the run's " +
                                 std::to_string(held) + " rows");
    }
    uint32_t image_rows = 0;
    for (uint32_t position = 0; !of.ids.empty() && position < held; ++position) {
        const uint16_t *row = of.image_rows ? (*of.image_rows)[position] : nullptr;
        image_rows += row != nullptr;
        if (!npf_real_id_known(of.ids[position], row)) {
            throw std::runtime_error("npf real in place: the request's id at position " + std::to_string(position) +
                                     " is no token of the vocabulary and no image's word with its row");
        }
    }
    if (image_rows > run.image_rows) {
        throw std::runtime_error("npf real in place: the request's " + std::to_string(image_rows) +
                                 " image rows pass the " + std::to_string(run.image_rows) + " the lay takes");
    }
    // A server's packed chunk: a posted lay's one chunk of its requests' prompts, each to its end and one past it,
    // tokens of the vocabulary.
    if (!of.parts.empty()) {
        npf_chunk_parts_hold(of.parts, run.homes ? run.homes : run.chips, of.make.narrow ? 128u : run.rows);
        if (!run.posted || !of.ids.empty() || of.start || of.end || of.passes != run.layers || of.image_rows ||
            of.packed.size() != of.parts.size() || !run.pack.empty()) {
            throw std::runtime_error("npf real in place: a server's packed chunk is a posted lay's one chunk of its "
                                     "requests' prompts, of no ids, start, end or images of its own");
        }
    }
    for (size_t n = 0; n < of.parts.size(); ++n) {
        const NpfChunkPart &part = of.parts[n];
        const std::span<const int32_t> ids = of.packed[n];
        const uint32_t end = npf_chunk_part_end(part, of.make.narrow ? 128u : run.rows);
        if (part.prompt != n || ids.size() <= end ||
            !std::all_of(ids.begin(), ids.begin() + end, [](int32_t id) { return npf_real_id_known(id, nullptr); })) {
            throw std::runtime_error("npf real in place: a packed request is the prompt of its place, tokens of the "
                                     "vocabulary to its end at " +
                                     std::to_string(end) + " and an id past it");
        }
    }
}

// Whether a run in place on the release's weights has the cache layer: the encoder's whole from layer 0 as itself.
static bool npf_real_cached(const NpfInplaceRun &run) {
    return run.first == 0u && !run.as_reuse && run.layers - run.upper_laps == npf_pipe_max_layers;
}

// The lay in place of `run` on the release's weights (npf_real_inplace_bench says what a run on it is), then
// `opened` with the maker of its requests, each a run on the lay (npf_inplace_run), and behind it the laid stores'
// and the tables' read-back where the run asks for it.
void npf_real_inplace_open(TtSimApi &api, const EthPorts &ports, const EthGrid &grid, double mhz,
                           const NpfInplaceRun &run, const std::function<void(const NpfRealMaker &)> &opened) {
    const auto kind_of = [&](uint32_t layer) {
        return run.as_reuse                   ? NpfLayerKind::reuse
               : npf_layer_scans_again(layer) ? NpfLayerKind::scan
               : npf_layer_is_reuse(layer)    ? NpfLayerKind::reuse
               : npf_layer_is_source(layer)   ? NpfLayerKind::source
                                              : NpfLayerKind::window;
    };
    if (run.upper_laps >= run.layers) {
        throw std::runtime_error("npf real in place: a chunk's " + std::to_string(run.upper_laps) +
                                 " upper laps are not fewer than its " + std::to_string(run.layers) + " layers");
    }
    // The chunk's layers before its upper laps': the encoder's.
    const uint32_t encoder = run.layers - run.upper_laps;
    for (uint32_t l = 0; l < encoder; ++l) {
        const uint32_t layer = run.first + l;
        if (layer >= npf_pipe_max_layers) {
            throw std::runtime_error("npf real in place: layer " + std::to_string(layer) +
                                     " is past the encoder's, a kind not in place");
        }
    }
    if (run.upper_laps && (run.first != 0u || encoder != npf_pipe_max_layers || run.as_reuse)) {
        throw std::runtime_error("npf real in place: a chunk's upper laps are the laps of the model's layers from " +
                                 std::to_string(npf_pipe_max_layers) + " on, after the encoder's whole as itself");
    }
    if (run.laid < run.layers || run.first + run.laid > TT_DSV41_BACKBONE_LAYERS ||
        (run.laid != run.layers && (!run.copies.empty() || run.cast_copies || run.spread))) {
        throw std::runtime_error("npf real in place: the " + std::to_string(run.laid) + " layers laid from layer " +
                                 std::to_string(run.first) + " (--laid) are the chunk's " +
                                 std::to_string(run.layers) + " or more of the model's " +
                                 std::to_string(TT_DSV41_BACKBONE_LAYERS) +
                                 ", past the chunk's with no copies' file, cast or spread");
    }
    const std::vector<std::vector<uint32_t>> heat =
        run.heat.empty() ? std::vector<std::vector<uint32_t>>{} : dsv41_pf_read_heat(run.heat);
    if (!heat.empty() && heat.size() < run.first + run.laid) {
        throw std::runtime_error("npf real in place: the heat's table holds " + std::to_string(heat.size()) +
                                 " layers, fewer than the run's");
    }
    // The layers' placements before anything is launched, and by the heat what each asks of every chip, beside
    // what the release's order would.
    const uint32_t homes = run.homes ? run.homes : run.chips, lap_pairs = homes * run.rows * TT_DSV41_TOP_K;
    const NpfPlacement in_order = npf_placement_in_order(run.chips);
    std::vector<NpfPlacement> placements(run.laid, in_order);
    if (!run.copies.empty() && heat.empty()) {
        throw std::runtime_error("npf real in place: copies are laid on a placement by heat");
    }
    if (run.cast_copies && run.copies.empty()) {
        throw std::runtime_error("npf real in place: the copies the device casts are a copies' file's");
    }
    if (run.spread && (heat.empty() || !run.copies.empty())) {
        throw std::runtime_error("npf real in place: the spread is laid on a placement by heat, with no copies' file");
    }
    const std::vector<std::vector<NpfCopy>> copies =
        run.copies.empty() ? std::vector<std::vector<NpfCopy>>{} : npf_read_copies(run.copies, run.first, run.layers);
    // A layer past the chunk's is laid and not run: what its heat would ask of a chip is printed and held to no
    // bound, and past the layers with a copy slot it lies with no copies (npf_inplace_copy_layers).
    for (uint32_t l = 0; l < run.laid && !heat.empty(); ++l) {
        const std::vector<uint32_t> &of = heat[run.first + l];
        const bool own = copies.empty() && !run.spread;
        const uint32_t copy_slots = l < npf_inplace_copy_layers ? run.copy_slots : 0u;
        placements[l] = npf_placement_by_heat(of, run.chips, lap_pairs, own ? copy_slots : 0u);
        if (!copies.empty() && !run.cast_copies) {
            placements[l] = npf_placement_with_copies(placements[l], copies[l], TT_DSV41_CHIP_EXPERTS + run.copy_slots);
        }
        const std::vector<NpfChipLoad> loads = npf_placement_load(placements[l], of, lap_pairs);
        const NpfPlacementBound &bound = l < encoder ? npf_placement_bound : npf_placement_upper_bound;
        if (own && l < run.layers) {
            npf_placement_within(loads, bound);
        }
        npf_print_placement_load("by heat", run.first + l, loads, bound);
        npf_print_placement_load("in the release's order", run.first + l, npf_placement_load(in_order, of, lap_pairs),
                                 bound);
    }
    const bool tokens = run.first == 0u && !run.as_reuse;
    const std::vector<float> norm =
        tokens ? dsv41_march_weights(run.shares, 0u, 0u, 0u, Dsv41HcSquares::dots).w.norm[row_attn]
               : std::vector<float>();
    // Engram's adds after layers 0 and 13, for the layers that take them: a row's x the device's lookups', of the
    // tables' rows its ids name.
    const std::vector<uint32_t> map = tokens ? npf_share_engram_map(run.shares) : std::vector<uint32_t>();
    const auto adds = [&](uint32_t layer) { return tokens && npf_layer_takes_engram(layer + 1u); };
    // The request's ids, the maker's last, a prompt of the tables' (NpfTableSource's): its positions' before its
    // `held`, from which on the rows take its ids again, or none, a draw. A packed chunk's requests are its prompts in
    // the order of the lay's pack, each held to its own end.
    std::vector<std::span<const int32_t>> prompts(1u);
    std::vector<uint32_t> helds(1u);
    // Its image rows' layer 0 inputs: a request's positions are its chunks', a posted lay's requests' most, from its
    // start (a turn's begun from a held state, whose ids hold the state's positions too).
    const uint32_t request_chunks = run.posted ? run.request_chunks : run.layers ? run.passes / run.layers : 0u;
    NpfImageInputs images(run.image_rows, run.start + request_chunks * homes * run.rows);
    const NpfTableSource tables{[&](uint32_t prompt, uint32_t position) {
                                    if (!prompts.at(prompt).empty()) {
                                        return uint32_t(prompts[prompt][position % helds[prompt]]);
                                    }
                                    uint32_t x = position * 0x9E3779B1u;
                                    x ^= x >> 15;
                                    x *= 0x2C1B3C6Du;
                                    x ^= x >> 12;
                                    return x % TT_DSV41_VOCAB;
                                },
                                [&](uint32_t token) { return map.at(token); },
                                [&](uint32_t module, uint32_t lookup, uint32_t row) {
                                    return dsv41_share_engram_row(run.shares, module, lookup, row);
                                },
                                [&](uint32_t token) { return npf_share_embed_row(run.shares, norm, token); },
                                0u,
                                {},
                                [&](uint32_t, uint32_t position) { return images.at(position % helds[0]); }};
    // The tokens' table holds a token's layer 0 inputs once (npf_embed_once).
    const NpfEmbed once = [&](uint32_t token) { return npf_embed_once(tables.embed(token)); };
    if (tokens) {
        npf_lay_embed_tables(api, run.chips, once, TT_NPF_EMBED_ONCE_BYTES, npf_bench_map(run.laid).embed.addr,
                             run.hold_laid);
    }
    // Engram's tables lie in halves over a whole Galaxy's chips.
    const bool halves = tokens && run.chips == TT_EP32_CHIPS;
    if (halves) {
        npf_lay_engram_halves(api, run.shares, npf_bench_map(run.laid).engram_tables, run.hold_laid);
    }
    // A position's ids as the halves tiles take them: the device has no pad rule and no token map.
    const std::function<NpfEngramIds(uint32_t, uint32_t)> engram_ids = [&](uint32_t prompt, uint32_t position) {
        const NpfLineIds line = npf_table_ids(tables, prompt, position);
        NpfEngramIds four;
        std::copy_n(line.begin(), four.size(), four.begin());
        return four;
    };
    const NpfChunkSource source{
        [&](uint32_t l, bool every) {
            const uint32_t layer = run.first + l;
            return NpfChunkLayer{npf_share_ffn_weights(run.shares, layer, every),
                                 kind_of(layer) == NpfLayerKind::scan
                                     ? npf_share_scan_attn_weights(run.shares, layer)
                                     : npf_share_attn_weights(run.shares, layer),
                                 dsv41_layer_rope(layer),
                                 placements[l],
                                 kind_of(layer),
                                 tokens && layer == 0u,
                                 adds(layer) ? npf_share_engram_weights(run.shares, layer ? 1u : 0u)
                                             : NpfEngramWeights{},
                                 run.cast_copies ? copies[l] : std::vector<NpfCopy>{}};
        },
        [&](uint32_t l, uint32_t expert) {
            const uint32_t layer = run.first + l;
            return npf_expert_image(dsv41_held_expert(npf_share_experts(run.shares, layer, expert), layer, expert));
        },
        &tables, halves ? engram_ids : std::function<NpfEngramIds(uint32_t, uint32_t)>(),
        // The encoder's whole from layer 0 leaves the cache layer's entries too.
        npf_real_cached(run) ? std::function<NpfCacheLayer()>([&] {
            return NpfCacheLayer{npf_share_attn_weights(run.shares, npf_pipe_max_layers),
                                 dsv41_layer_rope(npf_pipe_max_layers)};
        })
                             : nullptr};
    const NpfInplaceLaid laid = npf_inplace_lay(api, ports.size(), run, &source);
    NpfLaidReport laid_report;
    const uint32_t chunk_rows = (run.homes ? run.homes : run.chips) * run.rows;
    const auto take = [&](const NpfRealRequest &of) {
        npf_real_request_require(run, of);
        if ((of.parts.empty() && of.packed.size() != run.pack.size()) ||
            (!of.packed.empty() && (!of.ids.empty() || of.image_rows))) {
            throw std::runtime_error("npf real in place: a packed lay's request is its pack's requests' ids alone, "
                                     "and only a packed lay's or a server's packed chunk's");
        }
        prompts.assign(1u, of.ids);
        helds.assign(1u, of.end ? of.end : of.start + chunk_rows * (of.passes / run.layers));
        if (!of.packed.empty()) {
            prompts = of.packed;
            helds.clear();
            std::ranges::transform(run.pack, std::back_inserter(helds), &NpfInplacePack::end);
        }
        // A server's packed chunk's: each request held to its own end.
        for (const NpfChunkPart &part : of.parts) {
            helds.push_back(npf_chunk_part_end(part, of.make.narrow ? 128u : run.rows));
        }
        images.take(norm, of.image_rows, helds[0]);
    };
    const NpfRealMaker runs = [&](const NpfRealRequest &of) {
        take(of);
        NpfInplaceRun one = run;
        one.start = of.start;
        one.passes = of.passes;
        one.end = of.end;
        npf_inplace_run(api, ports, grid, mhz, one, &source, laid, of.make, laid_report);
        return of.passes / run.layers - 1u;
    };
    const auto posts = [&](const NpfInplacePoster &poster) {
        opened([&](const NpfRealRequest &of) {
            take(of);
            // The request's last chunk is the one posted, the chunks before it the posts before.
            const uint32_t position = of.start + (of.passes / run.layers - 1u) * chunk_rows;
            if (of.make.before) {
                of.make.before(poster.begins());
            }
            // A turn's first chunk is the host's lay: no chunk before it is on the chips. A packed chunk's turns are
            // laid each onto its own homes, and the chunk is no turn's (NpfChunkPost's parts).
            const bool turn = of.make.before && position == of.start && of.parts.empty();
            uint32_t place = 0;
            npf_chunk_posts(encoder + of.upper, run.post_laps, [&](uint32_t first, uint32_t count) {
                const uint32_t rows = of.make.narrow ? 128u * TT_EP32_CHIPS : chunk_rows;
                place = poster.post(position, of.end ? (of.end - position) % rows : 0u, first, count, of.upper,
                                    turn, of.parts, of.make.source_page, of.make.narrow);
                if (first == 0u) {
                    of.make.launched();
                }
                const bool whole = first == 0u && count == encoder + of.upper;
                poster.wait(place, whole ? &of.make : nullptr);
            });
            of.make.ended();
            poster.profile(of.parts);
            return place;
        });
    };
    if (run.posted) {
        npf_inplace_run(api, ports, grid, mhz, run, &source, laid, {run.check_posted, [] {}, [] {}, posts},
                        laid_report);
    }
    if (!run.posted) {
        opened(runs);
    }
    if (run.check_laid) {
        npf_inplace_laid_check(api, run, &source, laid, laid_report);
    }
    if (tokens && run.check_laid) {
        npf_check_embed_tables(api, run.chips, once, TT_NPF_EMBED_ONCE_BYTES, npf_bench_map(run.laid).embed.addr);
    }
    if (halves && run.check_laid) {
        npf_check_engram_halves(api, run.shares, npf_bench_map(run.laid).engram_tables);
    }
    std::printf("npf real in place, the chunk's %u layers the model's %u to %u %s on the release's weights from %s, "
                "their experts %s\n",
                run.layers, run.first, run.first + run.layers - 1u,
                run.as_reuse      ? "each as a reuse layer"
                : run.ids.empty() ? "each as its kind"
                                  : ("each as its kind on the ids of " + run.ids).c_str(),
                run.shares.c_str(), heat.empty() ? "in the release's order" : ("by the heat of " + run.heat).c_str());
}

// The bench: the lay of `run` and one checked request on it, the run's laps and end on its ids file's first
// request's ids, which the run's positions must lie in, or with no file on a draw.
// A posted run's request (the bench's --posted) is made as a server's lay makes one: the lay's one run goes round a
// programs' table of `table` chunks, the request's chunks are posted to it one after another, and the last is the
// one held to the proxies. The request's first chunk is posted alone ahead of it, a request of its own, as often
// as leaves the request's last chunk the table's last, where a run's checks look. Such a request is more chunks
// than the table's: one of fewer is the run not posted. With upper laps (NpfInplaceRun's upper_laps) it is any
// count of chunks, and its last chunk's posts name the run's upper_run of them: a request of one chunk is then
// made twice, the first ahead of the one checked and without its upper laps.
// A run from a start (NpfInplaceRun's start) is a turn begun from a held state, not posted: `before` lays that state
// once the chips are loaded (NpfInplaceMake's before).
void npf_real_inplace_bench(TtSimApi &api, const EthPorts &ports, const EthGrid &grid, double mhz,
                            const NpfInplaceRun &run, uint32_t table, const std::function<void(uint32_t)> &before) {
    const NpfIdsFile file = run.ids.empty() ? NpfIdsFile{} : npf_read_ids(run.ids);
    if (!run.ids.empty() && file.requests.empty()) {
        throw std::runtime_error("npf real in place: " + run.ids + " holds no request");
    }
    const std::span<const int32_t> ids = file.requests.empty()
                                             ? std::span<const int32_t>()
                                             : std::span<const int32_t>(file.requests[0].ids, file.requests[0].count);
    // A packed run's turns (NpfInplacePack's start) are laid by `before` as a run from a start is.
    const bool laid_part = std::ranges::any_of(run.pack, [](const NpfInplacePack &pack) { return pack.start != 0u; });
    if (bool(before) != (run.start != 0u || laid_part) || (run.posted && run.start)) {
        throw std::runtime_error("npf real in place: a run from position " + std::to_string(run.start) +
                                 " is a turn begun from a held state the host lays before it, not posted, as a "
                                 "packed run's turns are");
    }
    // With a spans' file the request's images' rows by position, the lay's room taken for them.
    const Dsv41PfImages images = run.image_spans.empty()
                                     ? Dsv41PfImages{}
                                     : dsv41_pf_read_images(run.image_spans, ids.data(), ids.size());
    const std::vector<const uint16_t *> *image_rows = run.image_spans.empty() ? nullptr : &images.rows;
    NpfInplaceRun pictured = run;
    pictured.image_rows =
        uint32_t(std::ranges::count_if(images.rows, [](const uint16_t *row) { return row != nullptr; }));
    // A packed run's request (NpfInplaceRun's pack) is its pack's requests' ids, each a token of the vocabulary to
    // its end and one past it, the step's token of its state, a turn's going on from its held state's (checked as
    // the state is read, npf_inplace_held_continued); not checked, the proxies holding one request.
    std::vector<std::span<const int32_t>> packed;
    for (const NpfInplacePack &pack : run.pack) {
        const NpfReplayRequest *of = pack.request < file.requests.size() ? &file.requests[pack.request] : nullptr;
        if (!of || of->count <= pack.end ||
            !std::all_of(of->ids, of->ids + pack.end, [](int32_t id) { return npf_real_id_known(id, nullptr); })) {
            throw std::runtime_error("npf real in place: a packed request is a request of " + run.ids +
                                     ", tokens of the vocabulary with an id past its end at " +
                                     std::to_string(pack.end));
        }
        packed.push_back({of->ids, of->count});
    }
    if (!packed.empty() && (run.posted || run.start || run.end || image_rows)) {
        throw std::runtime_error("npf real in place: a packed run is not posted, from position 0, its ends its "
                                 "requests' own and no images");
    }
    const NpfRealRequest request{packed.empty() ? ids : std::span<const int32_t>(), run.start, run.passes, run.end,
                                 {packed.empty(), [] {}, [] {}, {}, before},        0u,        image_rows, packed};
    npf_real_request_require(pictured, request);
    if (!run.posted) {
        npf_real_inplace_open(api, ports, grid, mhz, pictured, [&](const NpfRealMaker &make) { make(request); });
        return;
    }
    const uint32_t chunks = run.passes / run.layers;
    if (table == 0u || (chunks <= table && !run.upper_laps)) {
        throw std::runtime_error("npf real in place: a posted request of " + std::to_string(chunks) +
                                 " chunks is not more than the programs' table's " + std::to_string(table) +
                                 ", and it names no upper laps");
    }
    const uint32_t ahead = (table - chunks % table) % table;
    NpfInplaceRun lay = pictured;
    lay.passes = table * run.layers;
    lay.rounds = (ahead + chunks) / table;
    lay.request_chunks = chunks;
    lay.check_posted = true;
    npf_real_inplace_open(api, ports, grid, mhz, lay, [&](const NpfRealMaker &make) {
        for (uint32_t n = 0; n < ahead + chunks; ++n) {
            const uint32_t chunk = n < ahead ? 0u : n - ahead;
            // The upper laps are the run's last chunk's alone (npf_run_laps): a chunk made ahead names none.
            make({ids,
                  0u,
                  (chunk + 1u) * run.layers,
                  chunk + 1u == chunks ? run.end : 0u,
                  {true, [] {}, [] {}},
                  n + 1u == ahead + chunks ? run.upper_run : 0u,
                  image_rows});
        }
    });
}

// The rel RMS of `got` from `want`, each `count` BF16 values.
double npf_bf16_apart(const uint16_t *got, const uint16_t *want, size_t count) {
    double apart = 0, norm = 0;
    for (size_t i = 0; i < count; ++i) {
        const double a = bf16_to_fp32(got[i]), b = bf16_to_fp32(want[i]);
        apart += (a - b) * (a - b);
        norm += b * b;
    }
    return std::sqrt(apart / norm);
}

// Host only: layer `layer`'s attention's weights as laid from the share files (npf_share_attn_weights) against
// the row march's proxies over the same share files' sections, on random rows: a row's q_a, kv and q by the q
// tile's proxy against the row function's (dsv41_row_qkv), which run the same column jobs, so every value is
// equal; and a row's y by the o tiles' proxy against the row function's (dsv41_row_wo), whose wo_b sums two
// chains of each column's K where a tile here runs it whole, so they are a rounding apart. A source layer's row's
// compressor columns, index q and index head weights too, equal alike.
void npf_real_attn_check(const std::string &shares, uint32_t layer) {
    constexpr uint32_t places = TT_DSV41_BLOCK_CHIPS, dim = TT_DSV41_DIM, heads = TT_DSV41_HEADS;
    constexpr uint32_t tiles = TT_DSV41_SHARED_TILES, compress_jobs = TT_DSV41_COMPRESS_JOBS;
    static_assert(TT_DSV41_KV_CHUNKS == tiles && places * tiles * 16u == TT_DSV41_HEAD_DIM);
    const bool source = dsv41_ships_compressor(layer);
    constexpr uint32_t lora_chunks = TT_DSV41_Q_LORA / 16u, kv_chunks = TT_DSV41_HEAD_DIM / 16u, rows = 3u;
    constexpr uint32_t a_k = TT_DSV41_WO_A_K_TILES;
    const NpfAttnWeights w = npf_share_attn_weights(shares, layer);
    const Dsv41MarchWeights m = dsv41_march_weights(shares, layer, 0u, 0u, Dsv41HcSquares::dots);
    const std::vector<uint8_t> xs = npf_random_x_rows(rows, 0x51515151u);
    std::mt19937 random(9191u);
    size_t differ = 0;
    double y_apart = 0;
    for (uint32_t r = 0; r < rows; ++r) {
        const uint32_t position = 1000u * r + 7u;
        const uint8_t *x = xs.data() + size_t(r) * TT_NPF_ROW_BYTES;
        Dsv41RowHalfIn in{1u, position, std::vector<uint16_t>(dim), {1.0f}, std::vector<float>(2u * dsv41_rope_pairs),
                          {}};
        dsv41_row_values(x, in.x.data());
        ::dsv41_rope_row(dsv41_layer_rope(layer), position, in.rope.data());
        const Dsv41RowQkv want = dsv41_row_qkv(m.sections, m.w, in);
        const std::vector<float> rope = dsv41_merge_rope(dsv41_layer_rope(layer), position);
        const NpfQRow got = npf_q_row_expected(w.q_srca, w.q_norm, w.kv_norm, rope.data(), x);
        // A chunk of 16 BF16 values as its BFP8 bytes: an exponent at `exponents + c`, its datums after them all.
        const auto chunk_differs = [](const uint16_t *values, const uint8_t *block, uint32_t chunks, uint32_t c) {
            uint8_t exponent, datums[16];
            dsv41_bfp8_pack16(values, &exponent, datums);
            return exponent != block[c] || std::memcmp(datums, block + chunks + c * 16u, 16u) != 0;
        };
        for (uint32_t c = 0; c < lora_chunks; ++c) {
            differ += chunk_differs(want.q_a.data() + c * 16u, got.lora.data(), lora_chunks, c);
        }
        for (uint32_t c = 0; c < kv_chunks; ++c) {
            differ += chunk_differs(want.kv.data() + c * 16u, got.kv.data(), kv_chunks, c);
        }
        for (uint32_t at = 0; at < kv_chunks * heads; ++at) {
            const uint32_t c = at / heads, head = at % heads;
            const size_t from = size_t(head / TT_DSV41_GROUP_HEADS) * TT_DSV41_Q_B_JOBS * TT_DSV41_SHARED_TILES * 16u +
                                head % TT_DSV41_GROUP_HEADS * TT_DSV41_HEAD_DIM + c * 16u;
            differ += chunk_differs(want.q.data() + from, got.q.data(), kv_chunks * heads, at);
        }
        // Compressor job k's block holds its places' tiles' chunks in turn.
        for (uint32_t at = 0; source && at < compress_jobs * kv_chunks; ++at) {
            const uint32_t k = at / kv_chunks, c = at % kv_chunks;
            const size_t from = ((size_t(c / tiles) * compress_jobs + k) * tiles + c % tiles) * 16u;
            differ += chunk_differs(want.compress.data() + from, got.compress.data() + k * TT_NPF_KV_BLOCK_BYTES,
                                    kv_chunks, c);
        }
        if (source && (want.index_q.size() != got.index.size() || want.index_w.size() != got.index_w.size())) {
            throw std::runtime_error("npf real: a row's index q or head weights are not the row function's size");
        }
        differ += source && std::memcmp(want.index_q.data(), got.index.data(), got.index.size()) != 0;
        differ += source && std::memcmp(want.index_w.data(), got.index_w.data(), sizeof got.index_w) != 0;
        // A row's o, a group's K as a merger packs it, and as wo_a's jobs take its values.
        std::vector<uint8_t> o(TT_NPF_O_BYTES);
        std::vector<uint16_t> o_values(size_t(places) * a_k * 16u);
        for (size_t i = 0; i < o.size(); ++i) {
            const uint8_t datum = uint8_t(random());
            o[i] = i % TT_NPF_O_GROUP_BYTES < a_k ? uint8_t(121u + random() % 6u) : datum == 0x80u ? 0u : datum;
        }
        for (size_t i = 0; i < o_values.size(); ++i) {
            const uint8_t *group = o.data() + i / (a_k * 16u) * TT_NPF_O_GROUP_BYTES;
            o_values[i] = dsv41_bfp8_value(group[i % (a_k * 16u) / 16u], group[a_k + i % (a_k * 16u)]);
        }
        Dsv41RowHalf half;
        dsv41_row_wo(m.sections, 1u, o_values, half);
        const NpfORow y = npf_o_row_expected(w.o_srca, o.data());
        std::vector<uint16_t> want_y(dim);
        std::transform(half[attn_y].begin(), half[attn_y].end(), want_y.begin(), fp32_to_bf16);
        y_apart = std::max(y_apart, npf_bf16_apart(y.y.data(), want_y.data(), dim));
    }
    if (differ || !(y_apart < 0.01)) {
        throw std::runtime_error("npf real: layer " + std::to_string(layer) +
                                 "'s attention weights as laid: " + std::to_string(differ) +
                                 " chunks of q_a, kv, q and a source's compressor columns and index q "
                                 "differ from the row function's, and y is " +
                                 std::to_string(100.0 * y_apart) + "% rel RMS from its");
    }
    std::printf("npf real attention, layer %u's q_a, kv, q_b, wo_a and wo_b jobs%s, norms and sinks from the share "
                "files: %u rows' q_a, kv and q%s by the q tile's proxy equal to the row function's of the same "
                "sections, y at most %.4f%% rel RMS from its (wo_b's one chain against two)\n",
                layer, source ? ", its compressor's and index q jobs" : "", rows,
                source ? ", compressor columns, index q and index head weights" : "", 100.0 * y_apart);
}

// Layer `layer` on one chip on the release's weights from the share files under `shares`: the layer bench's
// (npf_layer_bench) FFN half with the layer's router, routed experts and sites, its rows' streams and attention
// outputs the bench's random ones; or (`attends`) the whole layer, its attention's column jobs, norms, sinks and
// RoPE kind the layer's too: a window layer's rows in by token id from a table of the bench's random rows, a
// source layer compressing its own entries and scanning them, a reuse layer selecting over the bench's random main
// KV. First, on the host,
// sampled experts' images against the row march's proxy of the same strips (dsv41_token_expected), a random row's
// output under each, and the attention's weights as laid against the row function's (npf_real_attn_check).
void npf_real_layer_bench(TtSimApi &api, size_t chip, const std::string &shares, uint32_t layer, uint32_t pass_rows,
                          uint32_t passes, bool attends) {
    constexpr uint32_t dim = TT_DSV41_DIM;
    const auto began = std::chrono::steady_clock::now();
    const NpfFfnWeights w = npf_share_ffn_weights(shares, layer);
    const double read_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count();
    std::mt19937 random(8787u);
    std::vector<uint16_t> token(dim);
    std::generate(token.begin(), token.end(),
                  [&] { return fp32_to_bf16((float(random() % 8192u) / 4096.0f - 1.0f) * 0.25f); });
    const float scale = 1.75f;
    // The unit rounds its gate and up to BF16 after their SwiGLU and the march's tail before it, so the two are a
    // few BF16 steps apart, not equal: a strip out of its place would put them a whole row apart.
    double apart = 0, norm = 0;
    const uint32_t sampled[] = {0u, 13u, 200u, TT_DSV41_EXPERTS - 1u};
    for (uint32_t expert : sampled) {
        const Dsv41Held file = npf_share_experts(shares, layer, expert);
        std::vector<uint16_t> hidden(TT_DSV41_EXPERT_INTER), want(dim);
        dsv41_token_expected(dsv41_held_expert(file, layer, expert), token.data(), scale, hidden.data(), want.data());
        const std::vector<uint16_t> got = npf_unit_row(w.expert(expert), token.data(), scale, 1.0f);
        if (got.size() != want.size()) {
            throw std::runtime_error("npf real: a unit's row is not the model's dim");
        }
        for (uint32_t i = 0; i < dim; ++i) {
            const double a = bf16_to_fp32(got[i]), b = bf16_to_fp32(want[i]);
            apart += (a - b) * (a - b);
            norm += b * b;
        }
    }
    const double rel = std::sqrt(apart / norm);
    if (!(rel < 0.01)) {
        throw std::runtime_error("npf real: the sampled experts' rows under their images are " +
                                 std::to_string(100.0 * rel) + "% rel RMS from the row march's of their strips");
    }
    // The shared expert as a wide unit against the row march's: the same gate/up jobs, so its hidden layer is
    // equal; its down jobs take the hidden layer as BF16 where the march's take it through BFP8, a format apart.
    std::vector<uint16_t> shared_want(dim), hidden;
    const std::vector<uint16_t> hidden_want =
        dsv41_shared_expected(dsv41_share_sections(shares, layer), 1u, token.data(), &scale, shared_want.data());
    const std::vector<uint16_t> shared_got =
        npf_wide_unit_row(w.shared_up, w.shared_down, token.data(), scale, &hidden);
    const double shared_rel = npf_bf16_apart(shared_got.data(), shared_want.data(), dim);
    if (hidden != hidden_want || !(shared_rel < 0.05)) {
        throw std::runtime_error("npf real: the shared expert's row as a wide unit: its hidden layer " +
                                 std::string(hidden == hidden_want ? "equal to" : "not") +
                                 " the row march's, its output " + std::to_string(100.0 * shared_rel) +
                                 "% rel RMS from it");
    }
    const bool source = attends && npf_layer_is_source(layer);
    const bool selects = source || (attends && npf_layer_is_reuse(layer));
    NpfLayerEnds ends;
    ends.weights = &w;
    NpfAttnWeights attention;
    if (attends) {
        npf_real_attn_check(shares, layer);
        attention = npf_share_attn_weights(shares, layer);
        ends.attention = &attention;
        ends.rope = dsv41_layer_rope(layer);
        ends.tokens = !selects;
    }
    const uint32_t tiles = attends ? 2u : 0u, core = selects ? 4u : tiles, scan = source ? 4u : 0u;
    (void)npf_layer_bench(api, chip, pass_rows, passes, 10u, 2u, {2u * tiles, core, tiles, tiles}, 2u, selects, 2u,
                          source, scan, ends);
    std::printf("npf real %s, layer %u's router, %u routed experts, shared expert (BFP8, a wide unit) and sites from "
                "the share files (read and laid in %.1f s): %zu sampled experts' rows under their images %.3f%% rel "
                "RMS from the row march's of their strips, the shared expert's hidden layer equal to its and its "
                "output %.3f%% from it (BF16 against BFP8 into the down jobs), and the checked rows on the device "
                "bit-exact\n",
                attends ? "layer" : "ffn half", layer, TT_DSV41_EXPERTS, read_s, std::size(sampled), 100.0 * rel,
                100.0 * shared_rel);
}

// Engram module `module`'s add's weights from the set under `shares` (dsv41-load --engram-wkv): a wkv job here is
// 64 of an output's columns, which lie in one of the set's jobs of their place (an output a stream's key or the
// value, a place's slice of it ten jobs), a lookup's row a section in both; the gate weights are the places' in
// turn.
NpfEngramWeights npf_share_engram_weights(const std::string &shares, uint32_t module) {
    constexpr uint32_t columns = TT_DSV41_SHARED_TILES * TT_MVMUL_TILE_DIM, output_jobs = TT_DSV41_SLICE / columns;
    constexpr uint32_t bank = TT_NPF_DENSE_BANK_BYTES;
    static_assert(TT_DSV41_WKV_JOBS == (TT_DSV41_MHC_STREAMS + 1u) * output_jobs &&
                  TT_DSV41_SLICE % TT_DSV41_MHC_COLS == 0u && TT_DSV41_MHC_COLS % columns == 0u);
    NpfEngramWeights w;
    w.wkv.resize(size_t(TT_NPF_WKV_UNIT_BANKS) * bank);
    host_parallel(TT_NPF_WKV_JOBS, [&](size_t n) {
        const uint32_t column = npf_wkv_job_column(uint32_t(n)), d = column % TT_DSV41_DIM;
        const std::vector<uint8_t> job = dsv41_share_wkv(
            shares, module, d / TT_DSV41_SLICE, column / TT_DSV41_DIM * output_jobs + d % TT_DSV41_SLICE / columns);
        npf_lay_job(job, TT_DSV41_ENGRAM_K_TILES, w.wkv.data() + n * TT_NPF_WKV_JOB_BANKS * bank,
                    TT_DSV41_WO_B_SECTION_CHUNKS);
    });
    for (uint32_t p = 0; p < TT_DSV41_BLOCK_CHIPS; ++p) {
        const std::vector<float> gate = dsv41_share_engram_gate(shares, module, p);
        w.gate.insert(w.gate.end(), gate.begin(), gate.end());
    }
    return w;
}

// The module whose add comes before layer `layer`, TT_DSV41_ENGRAM_MODULES for none.
constexpr uint32_t npf_engram_module(uint32_t layer) {
    constexpr uint32_t layers[TT_DSV41_ENGRAM_MODULES] = TT_DSV41_ENGRAM_LAYERS;
    return layer == layers[0] ? 0u : layer == layers[1] ? 1u : TT_DSV41_ENGRAM_MODULES;
}

// How far a layer's streams on the device may be from the reference's, as a part of the layer's change of them:
// the packed weights and KV entries cost 2.8% on layer 0.
constexpr double npf_real_change_limit = 0.05;

// The values of the first `n` rows' streams of `records`.
std::vector<float> npf_records_values(const std::vector<uint8_t> &records, uint32_t n) {
    std::vector<float> values;
    for (uint32_t r = 0; r < n; ++r) {
        const std::vector<float> row = npf_streams_values(records.data() + size_t(r) * TT_NPF_STREAMS_BYTES);
        values.insert(values.end(), row.begin(), row.end());
    }
    return values;
}

// How far `n` rows' streams on the device `got` are from the reference's `want`: their rel RMS, the worst row's,
// and the rel RMS as a part of the change from `before` to `want`, which the streams' own size does not hide.
struct NpfStreamsApart {
    double rel, worst, of_change;
};
NpfStreamsApart npf_streams_apart(const std::vector<float> &got, const std::vector<float> &want,
                                  const std::vector<float> &before, uint32_t n) {
    constexpr uint32_t values = TT_DSV41_MHC_STREAMS * TT_DSV41_DIM;
    double apart = 0, size = 0, change = 0, worst = 0;
    for (uint32_t r = 0; r < n; ++r) {
        double row_apart = 0, row_size = 0;
        for (uint32_t i = 0; i < values; ++i) {
            const double a = got[size_t(r) * values + i], b = want[size_t(r) * values + i];
            const double c = before[size_t(r) * values + i];
            row_apart += (a - b) * (a - b);
            row_size += b * b;
            change += (b - c) * (b - c);
        }
        apart += row_apart;
        size += row_size;
        worst = std::max(worst, std::sqrt(row_apart / row_size));
    }
    return {std::sqrt(apart / size), worst, std::sqrt(apart / change)};
}

// Layer `layer` on one chip on the release's weights against the reference: the rows of the dump at `dump_path`
// (tools/dsv41_dump.py: a prompt's positions from 0, each row's streams into the layer, the collapse's mix and the
// streams out of it), a pass of the prompt eight times over so the pass is whole blocks. Each row enters as the
// chip before or the embedding table leaves it: its streams' record and the attention's x by the site's proxy of
// the collapse under the dump's mix. The device's streams out of the layer for every row of the first prompt
// against the reference's. Where Engram adds to the layer after, the chip runs that add too on the module's
// weights, each row's x record the reference's table rows packed as the tables hold them, and the streams after
// the add are compared with the reference's into the layer after. The layer bench's own check stands: the checked
// rows bit-exact against the proxies.
void npf_real_dump_bench(TtSimApi &api, size_t chip, const std::string &shares, const std::string &dump_path,
                         uint32_t layer) {
    constexpr uint32_t dim = TT_DSV41_DIM, mhc = TT_DSV41_MHC_STREAMS, prompts = 8u, values = mhc * dim;
    constexpr uint32_t lookups = TT_DSV41_ENGRAM_LOOKUPS, row_values = TT_DSV41_ENGRAM_ROW_VALUES;
    const SafetensorsSet dump(dump_path.c_str());
    const std::string l = "L" + std::to_string(layer) + ".", after = "L" + std::to_string(layer + 1u) + ".";
    const SafetensorsTensor *held = dump.find(l + "in.streams");
    if (held == nullptr || held->rank != 3u || held->shape[0] * prompts % TT_NPF_MIX_BLOCK_ROWS) {
        throw std::runtime_error("npf real: " + dump_path + " holds no rows of layer " + std::to_string(layer) +
                                 " that fill a pass's blocks " + std::to_string(prompts) + " times over");
    }
    const uint32_t n = uint32_t(held->shape[0]), pass_rows = n * prompts;
    const uint32_t module = npf_engram_module(layer + 1u);
    const bool adds = module < TT_DSV41_ENGRAM_MODULES;
    const std::vector<float> in = dsv41_row_bf16(dump, l + "in.streams", {n, mhc, dim});
    const std::vector<float> pre = dsv41_row_f32(dump, l + "in.pre", {n, mhc});
    const std::vector<float> want = dsv41_row_bf16(dump, l + "out.streams", {n, mhc, dim});
    const NpfFfnWeights w = npf_share_ffn_weights(shares, layer);
    const NpfAttnWeights attention = npf_share_attn_weights(shares, layer);
    const std::vector<float> norm = dsv41_march_weights(shares, layer, 0u, 0u, Dsv41HcSquares::dots).w.norm[row_attn];
    std::vector<uint8_t> streams(size_t(pass_rows) * TT_NPF_STREAMS_BYTES), xs(size_t(pass_rows) * TT_NPF_ROW_BYTES);
    const std::vector<uint16_t> none(dim);
    host_parallel(n, [&](size_t r) {
        NpfSiteRow row;
        row.mix = dsv41_row_collapse_mix(pre.data() + r * mhc);
        npf_site_apply(norm, npf_streams_record(in.data() + r * values, 0.0f).data(), none.data(), row);
        for (uint32_t p = 0; p < prompts; ++p) {
            std::copy(row.streams.begin(), row.streams.end(), streams.begin() + (p * n + r) * TT_NPF_STREAMS_BYTES);
            std::copy(row.x.begin(), row.x.end(), xs.begin() + (p * n + r) * TT_NPF_ROW_BYTES);
        }
    });
    // A row's x record: its lookups' table rows, a row's chunks' exponents and then its datums.
    NpfEngramWeights engram;
    std::vector<uint8_t> records(adds ? size_t(pass_rows) * TT_NPF_ENGRAM_RECORD_BYTES : 0u);
    std::vector<float> added_want;
    if (adds) {
        engram = npf_share_engram_weights(shares, module);
        added_want = dsv41_row_bf16(dump, after + "in.streams", {n, mhc, dim});
        const std::vector<float> x = dsv41_row_bf16(dump, after + "engram.x", {n, lookups, row_values});
        for (size_t at = 0; at < size_t(pass_rows) * lookups * TT_DSV41_ENGRAM_ROW_CHUNKS; ++at) {
            const size_t chunk = at % TT_DSV41_ENGRAM_ROW_CHUNKS, lookup = at / TT_DSV41_ENGRAM_ROW_CHUNKS % lookups;
            const size_t r = at / TT_DSV41_ENGRAM_ROW_CHUNKS / lookups;
            uint16_t bf16[16];
            std::transform(x.begin() + ptrdiff_t(((r % n) * lookups + lookup) * row_values + chunk * 16u),
                           x.begin() + ptrdiff_t(((r % n) * lookups + lookup) * row_values + chunk * 16u + 16u), bf16,
                           fp32_to_bf16);
            uint8_t *row = records.data() + r * TT_NPF_ENGRAM_RECORD_BYTES + lookup * TT_DSV41_ENGRAM_ROW_BYTES;
            dsv41_bfp8_pack16(bf16, row + chunk, row + TT_DSV41_ENGRAM_ROW_CHUNKS + chunk * 16u);
        }
    }
    std::vector<uint8_t> out, added;
    NpfLayerEnds ends;
    ends.weights = &w;
    ends.attention = &attention;
    ends.rope = dsv41_layer_rope(layer);
    ends.tokens = true;
    ends.rows_streams = &streams;
    ends.rows_x = &xs;
    ends.streams_out = &out;
    if (adds) {
        ends.wkv = 2u;
        ends.engram = &engram;
        ends.rows_records = &records;
        ends.added_out = &added;
    }
    (void)npf_layer_bench(api, chip, pass_rows, 1u, 8u, 2u, {4u, 2u, 2u, 2u}, 2u, false, prompts, false, 0u, ends);
    const std::vector<float> got = npf_records_values(out, n);
    const NpfStreamsApart apart = npf_streams_apart(got, want, in, n);
    std::printf("npf real layer against the reference, layer %u, %u rows of %s: the device's streams out of the "
                "layer %.3f%% rel RMS from the reference's (the worst row %.3f%%), %.2f%% of the layer's change of "
                "them; the checked rows bit-exact against the proxies\n",
                layer, n, dump_path.c_str(), 100.0 * apart.rel, 100.0 * apart.worst, 100.0 * apart.of_change);
    if (!(apart.of_change < npf_real_change_limit)) {
        throw std::runtime_error("npf real: the device's layer is further from the reference's than the limit");
    }
    if (!adds) {
        return;
    }
    // The streams after the add, and the add's change of them alone: the device's from its own streams out of the
    // layer against the reference's from its, so the layer's distance is not in it.
    const std::vector<float> got_added = npf_records_values(added, n);
    std::vector<float> got_change(got.size()), want_change(got.size());
    std::transform(got_added.begin(), got_added.end(), got.begin(), got_change.begin(), std::minus<float>());
    std::transform(added_want.begin(), added_want.begin() + ptrdiff_t(got.size()), want.begin(), want_change.begin(),
                   std::minus<float>());
    const NpfStreamsApart after_add = npf_streams_apart(got_added, added_want, want, n);
    const NpfStreamsApart add = npf_streams_apart(got_change, want_change, std::vector<float>(got.size()), n);
    std::printf("npf real Engram add against the reference, module %u's wkv and gate weights from the share files, "
                "each row's x the reference's table rows: the device's streams into layer %u %.3f%% rel RMS from "
                "the reference's (the worst row %.3f%%), the add's own change of them %.2f%% from the reference's\n",
                module, layer + 1u, 100.0 * after_add.rel, 100.0 * after_add.worst, 100.0 * add.rel);
    if (!(add.rel < npf_real_change_limit)) {
        throw std::runtime_error("npf real: the device's Engram add is further from the reference's than the limit");
    }
}

// The pipeline bench (npf_pipe_bench) with every layer on the release's weights from the share files under
// `shares`: each layer's router, experts, sites and attention's jobs, Engram's adds' wkv and gate weights, and the
// cache layer's q unit and compressor as layer 20's. The rows are the bench's random ones, each chip's checked rows
// against the proxies as there.
// The pipeline's layers' weights from the share files under `shares`, each read once: what a pipeline bench's layer
// takes (NpfLayerWeights) for the first `layers` layers and, past them, the cache layer.
struct NpfShareWeights {
    std::string shares;
    uint32_t layers;
    std::map<uint32_t, NpfAttnWeights> attention = {};
    std::map<uint32_t, NpfEngramWeights> engram = {};
    std::map<uint32_t, NpfFfnWeights> ffn = {};

    void take(uint32_t layer, NpfLayerEnds &ends) {
        const uint32_t module = npf_engram_module(layer + 1u);
        ends.attention = &attention.try_emplace(layer, npf_share_attn_weights(shares, layer)).first->second;
        ends.rope = dsv41_layer_rope(layer);
        if (module < TT_DSV41_ENGRAM_MODULES) {
            ends.engram = &engram.try_emplace(module, npf_share_engram_weights(shares, module)).first->second;
        }
        if (layer < layers) {
            ends.weights = &ffn.try_emplace(layer, npf_share_ffn_weights(shares, layer)).first->second;
        }
    }
};

void npf_real_pipe_bench(TtSimApi &api, const EthPorts &ports, const EthGrid &grid, const std::string &shares,
                         uint32_t layers, bool tail, uint32_t pass_rows, uint32_t passes) {
    NpfShareWeights weights{shares, layers};
    npf_pipe_bench(api, ports, grid, layers, tail, pass_rows, passes,
                   [&](uint32_t layer, NpfLayerEnds &ends) { weights.take(layer, ends); });
    std::printf("npf real pipe, the pipeline's %u layers%s on the release's weights from the share files under %s\n",
                layers, tail ? " and its cache layer (layer 20's)" : "", shares.c_str());
}

// AgentX's shape on the release's layer weights from the share files under `shares`, the tables and tokens the
// bench's own: the weights' part of a real run with no session store.
void npf_real_agentx_bench(TtSimApi &api, const EthPorts &ports, const EthGrid &grid, const std::string &shares,
                           uint32_t users, uint32_t context, uint32_t tail, uint32_t pass_rows,
                           const NpfPostHost &host) {
    NpfShareWeights weights{shares, npf_pipe_max_layers};
    npf_agentx_bench(api, ports, grid, users, context, tail, pass_rows, host,
                     [&](uint32_t layer, NpfLayerEnds &ends) { weights.take(layer, ends); });
    std::printf("npf real agentx, on the release's layer weights from the share files under %s\n", shares.c_str());
}

// Engram's token map whole from its set under `shares` (dsv41-load --engram-map): a token's compressed id.
std::vector<uint32_t> npf_share_engram_map(const std::string &shares) {
    const std::vector<uint8_t> lines =
        dsv41_read_parts(dsv41_engram_map_directory(shares) + "/" + dsv41_engram_map_name, dsv41_engram_map_record, 0,
                         TT_DSV41_VOCAB / dsv41_engram_map_line);
    std::vector<uint32_t> map(TT_DSV41_VOCAB);
    if (lines.size() != map.size() * 4u) {
        throw std::runtime_error("npf real: the token map's set under " + shares + " is not the vocabulary's");
    }
    std::memcpy(map.data(), lines.data(), lines.size());
    return map;
}

// A row's layer 0 inputs from its start `start`, a row of the model on every stream (dsv41_march_start): the
// streams and the start's collapse of them, under layer 0's attention norm `norm`.
std::vector<uint8_t> npf_start_inputs(const std::vector<float> &norm, const std::vector<float> &start) {
    const std::array<float, TT_DSV41_MHC_STREAMS> pre = dsv41_march_start_pre();
    const std::vector<uint16_t> none(TT_DSV41_DIM);
    NpfSiteRow row;
    row.mix = dsv41_row_collapse_mix(pre.data());
    npf_site_apply(norm, npf_streams_record(start.data(), 0.0f).data(), none.data(), row);
    std::vector<uint8_t> inputs(row.streams.begin(), row.streams.end());
    inputs.insert(inputs.end(), row.x.begin(), row.x.end());
    return inputs;
}

// A token's layer 0 inputs as the tokens' table holds them: its embedding row on every stream and the start's
// collapse of them, under layer 0's attention norm `norm`.
std::vector<uint8_t> npf_share_embed_row(const std::string &shares, const std::vector<float> &norm, uint32_t token) {
    return npf_start_inputs(norm, dsv41_march_start(shares, token));
}

// An image's row's layer 0 inputs into `inputs` (TT_NPF_EMBED_BYTES): the row (TT_DSV41_DIM BF16, the tower's) on
// every stream in place of a token's embedding row, marked an image's.
void npf_image_inputs(const std::vector<float> &norm, const uint16_t *row, uint8_t *inputs) {
    std::vector<float> start;
    for (uint32_t j = 0; j < TT_DSV41_MHC_STREAMS; ++j) {
        std::transform(row, row + TT_DSV41_DIM, std::back_inserter(start), bf16_to_fp32);
    }
    std::ranges::copy(npf_start_inputs(norm, start), inputs);
    npf_streams_mark(inputs, TT_NPF_ROW_IMAGE);
}

// A staged row's layer 0 inputs where no image tower makes them, a stand-in: those of a token drawn from the staged
// row's number, marked an image's row. The rows have the embedding's magnitudes and differ row to row.
std::vector<uint8_t> npf_share_staged_row(const std::string &shares, const std::vector<float> &norm, uint32_t token) {
    const uint32_t drawn = (token - TT_NPF_TOKEN_STAGED) * 0x9E3779B1u % TT_DSV41_VOCAB;
    std::vector<uint8_t> inputs = npf_share_embed_row(shares, norm, drawn);
    npf_streams_mark(inputs.data(), TT_NPF_ROW_IMAGE);
    return inputs;
}

// A table chip's bucket `bucket`, module `module`'s lookup `lookup`'s, whole from its set under `shares`: a
// channel's rows are its file's. It is taken as held when its first and last row of every channel read back, the
// last written of each. Returns the bytes written.
uint64_t npf_share_lay_bucket(TtSimApi &api, size_t chip, const std::string &shares, uint32_t module, uint32_t lookup,
                              uint32_t bucket) {
    constexpr uint32_t channels = TT_BH_DRAM_CHANNELS, row_bytes = TT_DSV41_ENGRAM_ROW_BYTES;
    const uint32_t rows = dsv41_engram_layout().hash[module].prime[lookup];
    const auto held = [&](uint32_t row) {
        Dsv41EngramRow got;
        read_tile_bytes(api, chip, dram_endpoint(row % channels, 1u).coord, npf_table_row_dram(bucket, row), got.data(),
                        got.size());
        return got == dsv41_share_engram_row(shares, module, lookup, row);
    };
    bool resident = true;
    for (uint32_t edge = 0; resident && edge < 2u * channels; ++edge) {
        resident = held(edge < channels ? edge : rows - 1u - edge % channels);
    }
    if (resident) {
        return 0u;
    }
    const std::string directory = dsv41_engram_bucket_directory(shares, module, lookup);
    std::vector<std::vector<uint8_t>> files(channels);
    host_parallel(channels, [&](size_t channel) {
        files[channel] = dsv41_read_parts(directory + "/" + dsv41_engram_bucket_name(uint32_t(channel)),
                                          dsv41_engram_bucket_record(uint32_t(channel)), 0,
                                          (rows + channels - 1u - channel) / channels);
    });
    uint64_t written = 0;
    for (uint32_t channel = 0; channel < channels; ++channel) {
        const std::vector<uint8_t> &file = files[channel];
        if (file.size() != size_t((rows + channels - 1u - channel) / channels) * row_bytes ||
            file.size() > TT_DSV41_ENGRAM_BUCKET_DRAM_BYTES) {
            throw std::runtime_error("npf real: " + directory + "'s channel " + std::to_string(channel) +
                                     " is not its rows of the bucket's " + std::to_string(rows));
        }
        write_tile_bytes(api, chip, dram_endpoint(channel, 1u).coord, npf_table_row_dram(bucket, 0u), file.data(),
                         file.size());
        written += file.size();
    }
    return written;
}

// The tokens' table whole on a table chain's last chip: every token's layer 0 inputs by `embed`, token t's in
// channel t mod the channels. Held alike by the first and last tokens of every channel. Returns the bytes written.
uint64_t npf_share_lay_embed(TtSimApi &api, size_t chip, const NpfEmbed &embed) {
    if (npf_embed_resident(api, chip, embed, TT_NPF_EMBED_BYTES, TT_NPF_TABLE_EMBED_ADDR)) {
        return 0u;
    }
    return npf_write_embed_table(api, chip, npf_embed_table(embed, TT_NPF_EMBED_BYTES), TT_NPF_TABLE_EMBED_ADDR);
}

// A table chain's operands from the sets under `shares`, laid whole: the token map `map` (npf_share_engram_map),
// the buckets' rows as their sets hold them, a token's layer 0 inputs under layer 0's attention norm `norm`.
// `token` is a prompt's token at a position. `map` and `norm` outlive the source. The staged rows from the first
// to `staged` are laid with the tokens' table, each its stand-in (npf_share_staged_row).
NpfTableSource npf_share_table_source(const std::string &shares, const std::vector<uint32_t> &map,
                                      const std::vector<float> &norm,
                                      std::function<uint32_t(uint32_t prompt, uint32_t position)> token,
                                      uint32_t staged = 0u) {
    if (staged > TT_NPF_STAGED_ROWS) {
        throw std::runtime_error("npf real: " + std::to_string(staged) + " staged rows pass the last table chip's " +
                                 std::to_string(TT_NPF_STAGED_ROWS));
    }
    const auto embed = [shares, &norm](uint32_t t) {
        return npf_token_staged(t) ? npf_share_staged_row(shares, norm, t) : npf_share_embed_row(shares, norm, t);
    };
    const auto lay = [shares, embed, staged](TtSimApi &api, size_t chip, uint32_t module, uint32_t lookup,
                                             bool embeds) {
        const auto begin = std::chrono::steady_clock::now();
        uint64_t written = 0;
        for (uint32_t j = 0; j < TT_NPF_TABLE_LOOKUPS; ++j) {
            written += npf_share_lay_bucket(api, chip, shares, module, lookup + j, j);
        }
        written += embeds ? npf_share_lay_embed(api, chip, embed) : 0u;
        for (uint32_t row = 0; embeds && row < staged; ++row) {
            const std::vector<uint8_t> inputs = embed(TT_NPF_TOKEN_STAGED + row);
            const NpfEmbedAt held = npf_table_embed_at(TT_NPF_TOKEN_STAGED + row);
            write_tile_bytes(api, chip, dram_endpoint(held.channel, 1u).coord, held.addr, inputs.data(), inputs.size());
            written += inputs.size();
        }
        std::printf("npf real tables: chip %zu, module %u's lookups %u to %u%s whole from the share files: %.1f GB "
                    "written in %.0f s (0: held from a run before)\n",
                    chip, module, lookup, lookup + TT_NPF_TABLE_LOOKUPS - 1u, embeds ? " and the tokens' table" : "",
                    double(written) * 1e-9,
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count());
    };
    return {std::move(token),
            [&map](uint32_t t) { return map.at(t); },
            [shares](uint32_t module, uint32_t lookup, uint32_t row) {
                return dsv41_share_engram_row(shares, module, lookup, row);
            },
            embed,
            0u,
            lay};
}

// The table rows the reference read for module `module` at the positions of `dump` (its engram.rows and engram.x
// before the module's layer), each packed as the tables hold it, by lookup and row of the lookup's bucket.
using NpfDumpRows = std::map<uint64_t, Dsv41EngramRow>;
constexpr uint64_t npf_dump_row_key(uint32_t module, uint32_t lookup, uint32_t row) {
    return uint64_t(module * TT_DSV41_ENGRAM_LOOKUPS + lookup) << 32 | row;
}
void npf_dump_engram_rows(const SafetensorsSet &dump, uint32_t module, uint32_t n, NpfDumpRows &rows) {
    constexpr uint32_t lookups = TT_DSV41_ENGRAM_LOOKUPS, row_values = TT_DSV41_ENGRAM_ROW_VALUES;
    constexpr uint32_t layers[TT_DSV41_ENGRAM_MODULES] = TT_DSV41_ENGRAM_LAYERS;
    const Dsv41EngramLayout layout = dsv41_engram_layout();
    const std::string at = "L" + std::to_string(layers[module]) + ".engram.";
    const std::vector<int64_t> ids = dsv41_row_as<int64_t>(dsv41_row_read(dump, at + "rows", st_i64, {n, lookups}));
    const std::vector<uint16_t> x = dsv41_row_bf16_bits(dump, at + "x", {n, lookups, row_values});
    for (size_t i = 0; i < ids.size(); ++i) {
        const uint32_t lookup = uint32_t(i % lookups);
        const int64_t row = ids[i] - layout.offset[module][lookup];
        if (row < 0 || row >= layout.hash[module].prime[lookup]) {
            throw std::runtime_error("npf real: the dump's Engram row " + std::to_string(ids[i]) +
                                     " is outside lookup " + std::to_string(lookup) + "'s bucket");
        }
        Dsv41EngramRow packed;
        for (uint32_t c = 0; c < TT_DSV41_ENGRAM_ROW_CHUNKS; ++c) {
            dsv41_bfp8_pack16(&x[i * row_values + c * 16u], &packed[c], &packed[TT_DSV41_ENGRAM_ROW_CHUNKS + c * 16u]);
        }
        rows[npf_dump_row_key(module, lookup, uint32_t(row))] = packed;
    }
}

// How far a layer's main KV entries `kv` (TT_DSV41_KV_ENTRY_BYTES each: a chunk's exponents, then each chunk's 16
// values in 8 bytes) and index keys `index` (their chunks: 32 keys in two tiles a dim chunk, a key a column, its dim
// d in row (d / 16 * tiles + key / 16) * 16 + key % 16, the rows' exponents and then each row's 8 bytes) are from
// the reference's of the dump's layer at `l`, as it caches them: their rel RMS.
struct NpfCachesApart {
    double kv, index;
};
NpfCachesApart npf_caches_apart(const SafetensorsSet &dump, const std::string &l, const std::vector<uint8_t> &kv,
                                const std::vector<uint8_t> &index) {
    constexpr uint32_t keys = TT_DSV41_INDEX_CHUNK_KEYS, tiles = TT_DSV41_INDEX_CHUNK_TILES;
    constexpr uint32_t exps = TT_DSV41_INDEX_CHUNKS * tiles * 16u, index_dim = TT_DSV41_INDEX_DIM;
    const size_t entries = kv.size() / TT_DSV41_KV_ENTRY_BYTES;
    if (index.size() != (entries + keys - 1u) / keys * TT_DSV41_INDEX_CHUNK_BYTES) {
        throw std::runtime_error("npf real: a layer's index chunks are not its entries'");
    }
    const std::vector<float> want_kv = dsv41_row_bf16(dump, l + "attn.compress_kv", {entries, TT_DSV41_HEAD_DIM});
    double kv_apart = 0, kv_size = 0;
    for (size_t i = 0; i < want_kv.size(); ++i) {
        const uint8_t *entry = kv.data() + i / TT_DSV41_HEAD_DIM * TT_DSV41_KV_ENTRY_BYTES;
        const uint32_t c = uint32_t(i % TT_DSV41_HEAD_DIM / 16u);
        const double a =
            bf16_to_fp32(dsv41_bfp4_value(entry[c], entry + TT_DSV41_ATTN_CHUNKS + 8u * c, uint32_t(i % 16u)));
        kv_apart += (a - want_kv[i]) * (a - want_kv[i]);
        kv_size += double(want_kv[i]) * want_kv[i];
    }
    const std::vector<float> want_index = dsv41_row_bf16(dump, l + "index.k", {entries, index_dim});
    double index_apart = 0, index_size = 0;
    for (size_t i = 0; i < want_index.size(); ++i) {
        const uint32_t e = uint32_t(i / index_dim), d = uint32_t(i % index_dim), key = e % keys;
        const uint8_t *chunk = index.data() + size_t(e / keys) * TT_DSV41_INDEX_CHUNK_BYTES;
        const uint32_t row = (d / 16u * tiles + key / 16u) * 16u + key % 16u;
        const double a = bf16_to_fp32(dsv41_bfp4_value(chunk[row], chunk + exps + 8u * row, d % 16u));
        index_apart += (a - want_index[i]) * (a - want_index[i]);
        index_size += double(want_index[i]) * want_index[i];
    }
    return {std::sqrt(kv_apart / kv_size), std::sqrt(index_apart / index_size)};
}

// A prompt through the pipeline on the release's weights against the reference: the prompt of the dump at
// `dump_path` (tools/dsv41_dump.py over the pipeline's layers) as the rows of as many prompts as fill a
// pass's block, two passes of half its positions each, through the table chips and the first `layers` layers (with all
// of them, the cache layer too). The table chips' head takes the prompt's tokens through the release's token map, and
// their buckets hold the rows the reference read (the host writes those alone: the tree's hash must name them); the
// last table chip's sender embeds each row by its token from the tokens' table, the embedding row on every stream
// and the start's collapse of them (the host writes the prompt's tokens' rows alone). Every chip's checked rows against
// the proxies as in the pipeline bench, and each layer's streams out for the second pass's rows of the first prompt
// against the reference's, which is the pipeline's whole distance to there.
void npf_real_prompt_bench(TtSimApi &api, const EthPorts &ports, const EthGrid &grid, const std::string &shares,
                           const std::string &dump_path, uint32_t layers) {
    constexpr uint32_t dim = TT_DSV41_DIM, mhc = TT_DSV41_MHC_STREAMS, values = mhc * dim, passes = 2u;
    constexpr uint32_t engram_layers[TT_DSV41_ENGRAM_MODULES] = TT_DSV41_ENGRAM_LAYERS;
    constexpr uint32_t pass_rows = TT_NPF_MIX_BLOCK_ROWS;
    const SafetensorsSet dump(dump_path.c_str());
    const SafetensorsTensor *held = dump.find("tokens");
    if (held == nullptr || held->rank != 1u || held->shape[0] == 0u || held->shape[0] % passes ||
        pass_rows % (held->shape[0] / passes)) {
        throw std::runtime_error("npf real: " + dump_path +
                                 " holds no prompt whose half fills a pass's block a whole number of times");
    }
    const uint32_t n = uint32_t(held->shape[0]), share = n / passes, prompts = pass_rows / share;
    const std::vector<int32_t> tokens = dsv41_row_as<int32_t>(dsv41_row_read(dump, "tokens", st_i32, {n}));
    const std::vector<uint32_t> map = npf_share_engram_map(shares);
    NpfDumpRows table_rows;
    for (uint32_t module = 0; module < TT_DSV41_ENGRAM_MODULES; ++module) {
        if (module == 0u || layers > engram_layers[module]) {
            npf_dump_engram_rows(dump, module, n, table_rows);
        }
    }
    // A token's layer 0 inputs as the tokens' table holds them: its embedding row on every stream and the start's
    // collapse of them.
    const std::vector<float> norm = dsv41_march_weights(shares, 0u, 0u, 0u, Dsv41HcSquares::dots).w.norm[row_attn];
    const NpfTableSource source{[&](uint32_t, uint32_t position) { return uint32_t(tokens.at(position)); },
                                [&](uint32_t token) { return map.at(token); },
                                [&](uint32_t module, uint32_t lookup, uint32_t row) {
                                    const auto at = table_rows.find(npf_dump_row_key(module, lookup, row));
                                    if (at == table_rows.end()) {
                                        throw std::runtime_error(
                                            "npf real: the tree's hash names row " + std::to_string(row) +
                                            " of module " + std::to_string(module) + "'s lookup " +
                                            std::to_string(lookup) + ", which the reference did not read");
                                    }
                                    return at->second;
                                },
                                [&](uint32_t token) { return npf_share_embed_row(shares, norm, token); }};
    std::vector<std::unique_ptr<NpfFfnWeights>> ffn;
    std::vector<std::unique_ptr<NpfAttnWeights>> attention;
    std::vector<std::unique_ptr<NpfEngramWeights>> engram;
    std::vector<std::vector<uint8_t>> outs(layers), entries(layers), kv(layers + 1u), index(layers + 1u);
    std::vector<std::vector<TtNpfRoutes>> routes(layers);
    std::vector<std::vector<uint8_t>> ys(layers), xs_ffn(layers);
    npf_pipe_bench(
        api, ports, grid, layers, layers == npf_pipe_max_layers, pass_rows, passes,
        [&](uint32_t layer, NpfLayerEnds &ends) {
            attention.push_back(std::make_unique<NpfAttnWeights>(npf_share_attn_weights(shares, layer)));
            ends.attention = attention.back().get();
            ends.rope = dsv41_layer_rope(layer);
            if (npf_engram_module(layer + 1u) < TT_DSV41_ENGRAM_MODULES) {
                engram.push_back(std::make_unique<NpfEngramWeights>(
                    npf_share_engram_weights(shares, npf_engram_module(layer + 1u))));
                ends.engram = engram.back().get();
            }
            // The tail is the hook's layer 20, the pipeline's unit after its layers.
            ends.kv_out = &kv[std::min(layer, layers)];
            ends.index_out = &index[std::min(layer, layers)];
            if (layer >= layers) {
                return;
            }
            ffn.push_back(std::make_unique<NpfFfnWeights>(npf_share_ffn_weights(shares, layer)));
            ends.weights = ffn.back().get();
            ends.streams_out = &outs[layer];
            ends.entries_out = &entries[layer];
            ends.routes_out = &routes[layer];
            ends.y_out = &ys[layer];
            ends.x_out = &xs_ffn[layer];
        },
        &source, prompts);
    // The second pass's rows of the first prompt are the prompt's second half.
    const auto second = [&](const std::string &name) {
        const std::vector<float> all = dsv41_row_bf16(dump, name, {n, mhc, dim});
        return std::vector<float>(all.begin() + ptrdiff_t(size_t(share) * values), all.end());
    };
    std::printf("npf real prompt, %u tokens of %s through %u layers on the release's weights, the second pass's %u "
                "rows of a prompt against the reference, each layer's streams out: rel RMS, the worst row's, and "
                "as a part of the layer's change of them; then its rows' window entries' K as cached, and a source's "
                "main KV entries and index keys of the whole prompt as its pages hold them: rel RMS; last the rows "
                "whose routes are the reference's six experts\n",
                n, dump_path.c_str(), layers, share);
    double worst = 0;
    for (uint32_t layer = 0; layer < layers; ++layer) {
        const std::string l = "L" + std::to_string(layer) + ".";
        const NpfStreamsApart apart = npf_streams_apart(npf_records_values(outs[layer], share),
                                                        second(l + "out.streams"), second(l + "in.streams"), share);
        // A row's window entry is its K as the window's ring and decode hold it.
        const std::vector<float> want_k = dsv41_row_window(dump, l + "attn.window_kv", n, 0u);
        double k_apart = 0, k_size = 0;
        std::vector<float> k(TT_DSV41_HEAD_DIM);
        for (uint32_t r = 0; r < share; ++r) {
            const uint8_t *entry = entries[layer].data() + size_t(r) * TT_NPF_ENTRY_BYTES;
            dsv41_row_entry_values(std::vector<uint8_t>(entry, entry + TT_DSV41_WINDOW_ENTRY_BYTES), k.data());
            for (uint32_t i = 0; i < TT_DSV41_HEAD_DIM; ++i) {
                const double b = want_k[size_t(share + r) * TT_DSV41_HEAD_DIM + i];
                k_apart += (k[i] - b) * (k[i] - b);
                k_size += b * b;
            }
        }
        std::printf("npf real prompt, layer %2u: %7.3f%% %7.3f%% %7.2f%% %7.3f%%", layer, 100.0 * apart.rel,
                    100.0 * apart.worst, 100.0 * apart.of_change, 100.0 * std::sqrt(k_apart / k_size));
        if (!kv[layer].empty()) {
            const NpfCachesApart caches = npf_caches_apart(dump, l, kv[layer], index[layer]);
            std::printf(" %7.3f%% %7.3f%%", 100.0 * caches.kv, 100.0 * caches.index);
        }
        // A row's experts, whatever their ranks.
        const std::vector<int64_t> want_routes =
            dsv41_row_as<int64_t>(dsv41_row_read(dump, l + "ffn.route.experts", st_i64, {n, TT_DSV41_TOP_K}));
        uint32_t same = 0;
        for (uint32_t r = 0; r < share; ++r) {
            std::array<int64_t, TT_DSV41_TOP_K> got_experts, want_experts;
            std::copy_n(routes[layer].at(r).expert, TT_DSV41_TOP_K, got_experts.begin());
            std::copy_n(want_routes.begin() + ptrdiff_t(size_t(share + r) * TT_DSV41_TOP_K), TT_DSV41_TOP_K,
                        want_experts.begin());
            std::ranges::sort(got_experts);
            std::ranges::sort(want_experts);
            same += got_experts == want_experts;
        }
        // The attention's y and the FFN's normed x (the row's x under its norm's scale) against the reference's.
        const std::vector<float> want_y = dsv41_row_bf16(dump, l + "attn.y", {n, dim});
        const std::vector<float> want_x = dsv41_row_bf16(dump, l + "ffn.xn", {n, dim});
        double y_apart = 0, y_size = 0, x_apart = 0, x_size = 0;
        std::vector<uint16_t> x_values(dim);
        for (uint32_t r = 0; r < share; ++r) {
            const uint16_t *y = (const uint16_t *)(ys[layer].data() + size_t(r) * TT_NPF_ROW_OUT_BYTES);
            const uint8_t *x = xs_ffn[layer].data() + size_t(r) * TT_NPF_ROW_BYTES;
            dsv41_row_values(x, x_values.data());
            float scale;
            std::memcpy(&scale, x + TT_NPF_ROW_X_BYTES, 4u);
            for (uint32_t i = 0; i < dim; ++i) {
                const double b = want_y[size_t(share + r) * dim + i], a = bf16_to_fp32(y[i]);
                const double d = want_x[size_t(share + r) * dim + i], c = bf16_to_fp32(x_values[i]) * scale;
                y_apart += (a - b) * (a - b);
                y_size += b * b;
                x_apart += (c - d) * (c - d);
                x_size += d * d;
            }
        }
        std::printf("  %u of %u; attention's y %7.3f%%, FFN's normed x %7.3f%%\n", same, share,
                    100.0 * std::sqrt(y_apart / y_size), 100.0 * std::sqrt(x_apart / x_size));
        worst = std::max(worst, apart.rel);
    }
    if (!kv[layers].empty()) {
        const NpfCachesApart caches =
            npf_caches_apart(dump, "L" + std::to_string(npf_pipe_max_layers) + ".", kv[layers], index[layers]);
        std::printf("npf real prompt, layer %2u, the cache layer's main KV entries and index keys: %7.3f%% %7.3f%%\n",
                    npf_pipe_max_layers, 100.0 * caches.kv, 100.0 * caches.index);
    }
    if (!(worst < 0.5)) {
        throw std::runtime_error("npf real: a layer's streams out of the pipeline are not the reference's");
    }
}

static_assert(npf_state_key_bytes == dsv41_state_key_bytes);

// A stream as decode takes a user (Dsv41UserState): the prompt `ids` to `end` positions, the token after them the
// step's, from the stream's caches as a run read them off the chips (npf_prompt_caches_out: `caches`[layer] a
// layer's ring, then where its chip makes a source's caches the entries, their index chunks and the state ring;
// the cache layer's last, entries and chunks). A layer's window ring holds the last TT_DSV41_WINDOW positions'
// slots alone. The sources are layers 2, 8 and 14 and the cache layer's, the model's layer 20: each one's entries,
// a key an entry, and a state ring with no pending pair (a stream ends at a whole chunk). The state holds the
// pipeline's layers' rings and no more: the model's layers past them are run on a prompt's tail by whoever hands
// the user to decode, and a state is decode's only with theirs.
static Dsv41UserState npf_stream_state(const std::vector<std::vector<uint8_t>> &caches, const int32_t *ids,
                                       uint32_t end) {
    constexpr uint32_t window = TT_DSV41_WINDOW_BYTES, entry = TT_DSV41_KV_ENTRY_BYTES;
    constexpr uint32_t chunk = TT_DSV41_INDEX_CHUNK_BYTES, keys = TT_DSV41_INDEX_CHUNK_KEYS;
    constexpr uint32_t state_bytes = TT_DSV41_COMPRESS_STATE_SLOTS * TT_DSV41_COMPRESS_STATE_BYTES;
    const uint32_t layers = uint32_t(caches.size()) - 1u;
    if (caches.size() < 2u || end == 0u || end % npf_copy_tokens) {
        throw std::runtime_error("npf state: a stream of " + std::to_string(end) + " positions over " +
                                 std::to_string(caches.size()) + " chips' caches");
    }
    Dsv41UserState state{{ids, ids + end + 1u}, {}, {}, {}, {}, {}, {}};
    const auto source = [&](uint32_t layer, const uint8_t *from, uint32_t ratio) {
        const uint32_t entries = end / ratio;
        const uint8_t *chunks = from + size_t(entries) * entry;
        std::vector<uint8_t> made(size_t(entries) * dsv41_state_key_bytes);
        for (uint32_t e = 0; e < entries; ++e) {
            npf_state_key(chunks + size_t(e / keys) * chunk, e % keys, &made[size_t(e) * dsv41_state_key_bytes]);
        }
        state.sources.push_back(layer);
        state.entries.emplace_back(from, chunks);
        state.keys.push_back(std::move(made));
        state.rings.emplace_back(state_bytes / 4u);
    };
    for (uint32_t layer = 0; layer < layers; ++layer) {
        const std::vector<uint8_t> &bytes = caches[layer];
        const uint32_t entries = end / 2u, chunks = (entries + keys - 1u) / keys;
        const bool made = npf_layer_is_source(layer);
        const size_t want = window + (made ? size_t(entries) * entry + size_t(chunks) * chunk + state_bytes : 0u);
        if (made ? bytes.size() != want : bytes.size() < want) {
            throw std::runtime_error("npf state: layer " + std::to_string(layer) + "'s caches are " +
                                     std::to_string(bytes.size()) + " B, not the " + std::to_string(want) +
                                     " of a stream of " + std::to_string(end) + " positions");
        }
        npf_state_ring(bytes.data(), end, state.windows.emplace_back(window).data());
        if (made) {
            source(layer, bytes.data() + window, 2u);
        }
    }
    const std::vector<uint8_t> &last = caches[layers];
    if (last.size() != size_t(end) * entry + size_t((end + keys - 1u) / keys) * chunk) {
        throw std::runtime_error("npf state: the cache layer's caches are " + std::to_string(last.size()) +
                                 " B, not those of a stream of " + std::to_string(end) + " positions");
    }
    source(layers, last.data(), 1u);
    return state;
}
void dsv41_handoff_state_holds(const Dsv41UserState &state);
// A stream's state under `directory` (dsv41_write_state), once decode's own rule holds of it with empty rings in
// the places of the model's layers past the pipeline's: every part the pipeline makes is then of the form and the
// size a hand-off's image takes. The file holds the pipeline's rings alone, a floored state as a hand-off sends it.
static void npf_state_out(const std::string &directory, const Dsv41UserState &state) {
    Dsv41UserState whole = state;
    whole.windows.resize(dsv41_dram_layers, std::vector<uint8_t>(TT_DSV41_WINDOW_BYTES));
    dsv41_handoff_state_holds(whole);
    dsv41_write_state(directory, state);
}

// A made stream of `end` positions as a run reads it off the chips (npf_prompt_caches_out, npf_stream_state's
// `caches`): mixed bytes for its rings, its sources' entries and their keys, the keys in index K chunks as the
// device lays them (dsv41_index_key_into). `entries`, `keys` and `chunks` are a source's each.
struct NpfMadeStream {
    std::vector<int32_t> ids;
    std::vector<std::vector<uint8_t>> caches, entries, keys, chunks;
};
static NpfMadeStream npf_made_stream(std::mt19937 &random, uint32_t end) {
    constexpr uint32_t per = TT_DSV41_INDEX_CHUNK_KEYS, key = dsv41_state_key_bytes;
    const auto mixed = [&](size_t count) {
        std::vector<uint8_t> bytes(count);
        for (uint8_t &b : bytes) {
            b = uint8_t(random());
        }
        return bytes;
    };
    NpfMadeStream made{std::vector<int32_t>(end + 1u), {}, {}, {}, {}};
    for (int32_t &id : made.ids) {
        id = int32_t(random() % 100000u);
    }
    const auto source = [&](uint32_t ratio) {
        const uint32_t entries = end / ratio;
        std::vector<uint8_t> caches = made.entries.emplace_back(mixed(size_t(entries) * TT_DSV41_KV_ENTRY_BYTES));
        const std::vector<uint8_t> &keys = made.keys.emplace_back(mixed(size_t(entries) * key));
        std::vector<std::vector<uint8_t>> chunks((entries + per - 1u) / per,
                                                 std::vector<uint8_t>(TT_DSV41_INDEX_CHUNK_BYTES));
        for (uint32_t e = 0; e < entries; ++e) {
            const auto at = keys.begin() + ptrdiff_t(size_t(e) * key);
            dsv41_index_key_into(chunks[e / per], e % per, std::vector<uint8_t>(at, at + key));
        }
        std::vector<uint8_t> &laid = made.chunks.emplace_back();
        for (const std::vector<uint8_t> &chunk : chunks) {
            laid.insert(laid.end(), chunk.begin(), chunk.end());
        }
        caches.insert(caches.end(), laid.begin(), laid.end());
        return caches;
    };
    for (uint32_t layer = 0; layer < npf_pipe_max_layers; ++layer) {
        std::vector<uint8_t> &caches = made.caches.emplace_back(mixed(TT_DSV41_WINDOW_BYTES));
        if (!npf_layer_is_source(layer)) {
            continue;
        }
        const std::vector<uint8_t> laid = source(2u);
        const std::vector<uint8_t> state = mixed(TT_DSV41_COMPRESS_STATE_SLOTS * TT_DSV41_COMPRESS_STATE_BYTES);
        caches.insert(caches.end(), laid.begin(), laid.end());
        caches.insert(caches.end(), state.begin(), state.end());
    }
    made.caches.push_back(source(1u));
    return made;
}
// A made source's caches as the host reads them off its chip through the pages `caches` (npf_caches_jobs): each
// entry where the chip's compress tile lays it (dsv41_kv_chunk) and each index K chunk in its page
// (dsv41_index_page_chunk), the pages' other bytes not a stream's.
static NpfSpilledGroup npf_made_stripes(const NpfPromptCaches &caches, const std::vector<uint8_t> &entries,
                                        const std::vector<uint8_t> &chunks) {
    constexpr uint32_t channels = TT_BH_DRAM_CHANNELS, exps = TT_DSV41_ATTN_CHUNKS;
    constexpr uint32_t entry = TT_DSV41_KV_ENTRY_BYTES, chunk = TT_DSV41_INDEX_CHUNK_BYTES;
    NpfSpilledGroup laid{
        std::vector<uint8_t>(caches.kv.size() * channels * size_t(TT_DSV41_KV_STRIPE_BYTES), uint8_t(0xA5)),
        std::vector<uint8_t>(caches.index.size() * channels * size_t(TT_DSV41_INDEX_PAGE_BYTES), uint8_t(0xA5)),
        {}};
    for (uint32_t e = 0; size_t(e) * entry < entries.size(); ++e) {
        const size_t page = e / TT_DSV41_KV_PAGE_ENTRIES;
        const uint32_t word = caches.kv.at(page), slot = e % TT_DSV41_KV_CHUNK_ENTRIES;
        const TtDsv41DramChunk at = dsv41_kv_chunk(word, e);
        const uint8_t *from = &entries[size_t(e) * entry];
        uint8_t *to =
            &laid.kv[npf_stripe_at(page, at.channel, TT_DSV41_KV_STRIPE_BYTES) + (at.addr - (word & ~0xFFFu))];
        std::copy_n(from, exps, to + slot * exps);
        std::copy_n(from + exps, entry - exps, to + TT_DSV41_KV_CHUNK_ENTRIES * exps + slot * (entry - exps));
    }
    for (uint32_t n = 0; size_t(n) * chunk < chunks.size(); ++n) {
        const size_t page = n * TT_DSV41_INDEX_CHUNK_KEYS / TT_NPF_INDEX_PAGE_KEYS;
        const uint32_t word = caches.index.at(page);
        const TtDsv41DramChunk at = dsv41_index_page_chunk(word, n);
        std::copy_n(
            &chunks[size_t(n) * chunk], chunk,
            &laid.index[npf_stripe_at(page, at.channel, TT_DSV41_INDEX_PAGE_BYTES) + (at.addr - (word & ~63u))]);
    }
    return laid;
}
// Throws unless `cut` throws an error that names `names`.
static void npf_state_refused(const std::string &what, const char *names, const std::function<void()> &cut) {
    std::string said;
    try {
        cut();
    } catch (const std::runtime_error &error) {
        said = error.what();
    }
    if (said.find(names) == std::string::npos) {
        throw std::runtime_error("npf state test: " + what + " is not refused as \"" + names +
                                 "\": " + (said.empty() ? "cut as a state's parts" : said));
    }
}
// A made stream's source `s` through its pages' stripes against `state`, npf_stream_state's of the stream: the
// parts of each of `ranges` are the state's and no byte past them is written, and what is not a range of whole
// chunks, of the stream and in the stripes is refused by name. A page word's low bits are its first stripe's
// channel, none in the store's pages: with `turn` page i's are turned by it.
static void npf_state_source_test(const NpfMadeStream &made, const Dsv41UserState &state, uint32_t s,
                                  const std::vector<uint32_t> &pages, uint32_t turn,
                                  const std::vector<std::pair<uint32_t, uint32_t>> &ranges) {
    constexpr uint32_t entry = TT_DSV41_KV_ENTRY_BYTES, key = dsv41_state_key_bytes, guards = 64u;
    constexpr uint8_t guard = 0x5A;
    const uint32_t end = uint32_t(state.tokens.size() - 1u), ratio = s + 1u == state.sources.size() ? 1u : 2u;
    NpfPromptCaches caches = npf_store_caches(5u, pages, ratio);
    for (std::vector<uint32_t> *words : {&caches.kv, &caches.index}) {
        for (size_t i = 0; i < words->size(); ++i) {
            (*words)[i] |= uint32_t(turn * (i + 1u) % TT_BH_DRAM_CHANNELS);
        }
    }
    const NpfSpilledGroup laid = npf_made_stripes(caches, made.entries[s], made.chunks[s]);
    const NpfStripes stripes = npf_kept_stripes(caches, laid);
    const std::string of = " of a stream of " + std::to_string(end) + " at ratio " + std::to_string(ratio);
    for (const auto &[from, to] : ranges) {
        const size_t entries = npf_state_entries_bytes(ratio, from, to), keys = npf_state_keys_bytes(ratio, from, to);
        std::vector<uint8_t> cut_entries(entries + guards, guard), cut_keys(keys + guards, guard);
        npf_state_source(stripes, ratio, end, from, to, cut_entries.data(), cut_keys.data());
        const auto same = [&](const std::vector<uint8_t> &cut, const std::vector<uint8_t> &whole, uint32_t each) {
            const auto first = whole.begin() + ptrdiff_t(size_t(from / ratio) * each);
            const auto past = cut.end() - ptrdiff_t(guards);
            return std::equal(cut.begin(), past, first) && std::count(past, cut.end(), guard) == ptrdiff_t(guards);
        };
        if (!same(cut_entries, state.entries[s], entry) || !same(cut_keys, state.keys[s], key)) {
            throw std::runtime_error("npf state test: positions [" + std::to_string(from) + ", " + std::to_string(to) +
                                     ")" + of + ", from its stripes, are not the state's entries and keys alone");
        }
    }
    // Room for what a range past the stream would write were it taken.
    const size_t room = end + npf_copy_tokens;
    std::vector<uint8_t> cut_entries(room * entry), cut_keys(room * key);
    const auto refused = [&](const std::string &what, const char *names, const NpfStripes &from_stripes,
                             uint32_t at_ratio, uint32_t from, uint32_t to) {
        npf_state_refused(what + of, names, [&] {
            npf_state_source(from_stripes, at_ratio, end, from, to, cut_entries.data(), cut_keys.data());
        });
    };
    NpfStripes few_kv = stripes, few_index = stripes;
    few_kv.kv_count = (end / ratio - 1u) / TT_DSV41_KV_PAGE_ENTRIES;
    few_index.index_count = (end / ratio - 1u) / TT_NPF_INDEX_PAGE_KEYS;
    refused("a range from inside a chunk", "are not whole chunks of 32", stripes, ratio, 16u, end);
    refused("a range to inside a chunk", "are not whole chunks of 32", stripes, ratio, 0u, end - 16u);
    refused("a range of no position", "are not a range of a stream of", stripes, ratio, end, end);
    refused("a range past the stream", "are not a range of a stream of", stripes, ratio, 0u, end + 32u);
    refused("a source at ratio 3", "a source at ratio 3", stripes, 3u, 0u, end);
    refused("a main KV page too few", "are short of", few_kv, ratio, 0u, end);
    refused("an index K page too few", "are short of", few_index, ratio, 0u, end);
    NpfSpilledGroup less = laid;
    less.kv.pop_back();
    npf_state_refused("a copy of the pages' stripes a byte short" + of, "is not its pages'",
                      [&] { (void)npf_kept_stripes(caches, less); });
}
// A made stream of `end` positions: npf_stream_state's state of its caches holds its entries and keys, each
// layer's ring there is npf_state_ring's of the chip's, and each source's parts come back from its pages' stripes
// (npf_state_source_test) whole, from a chunk in, of the last chunk, and of ranges across the stripes', the pages'
// and the store's pages' edges that the stream reaches. The state's file as a run leaves it goes into `sha`.
static void npf_state_stream_test(std::mt19937 &random, uint32_t end, const std::string &directory, Sha256 &sha) {
    constexpr std::pair<uint32_t, uint32_t> edges[] = {
        {992u, 1056u}, {2016u, 2080u}, {4064u, 4128u}, {8160u, 8224u}, {16352u, 16416u}};
    constexpr uint32_t pool[] = {41u, 2303u, 7u};
    const NpfMadeStream made = npf_made_stream(random, end);
    const Dsv41UserState state = npf_stream_state(made.caches, made.ids.data(), end);
    npf_state_out(directory, state);
    const std::vector<uint8_t> file = dsv41_read_file(dsv41_state_packed(directory), "a state's own bytes");
    sha.add(file.data(), file.size());
    if (state.entries != made.entries || state.keys != made.keys) {
        throw std::runtime_error("npf state test: a stream of " + std::to_string(end) +
                                 " positions' state does not hold the entries and the keys its caches were made of");
    }
    std::vector<uint8_t> ring(TT_DSV41_WINDOW_BYTES);
    for (uint32_t layer = 0; layer < npf_pipe_max_layers; ++layer) {
        npf_state_ring(made.caches[layer].data(), end, ring.data());
        if (ring != state.windows.at(layer)) {
            throw std::runtime_error("npf state test: layer " + std::to_string(layer) + "'s ring at " +
                                     std::to_string(end) + " positions is not the state's");
        }
    }
    std::vector<std::pair<uint32_t, uint32_t>> ranges = {
        {0u, end}, {npf_copy_tokens, end}, {end - npf_copy_tokens, end}};
    std::ranges::copy_if(edges, std::back_inserter(ranges), [&](const auto &edge) { return edge.second <= end; });
    const std::vector<uint32_t> pages(pool, pool + (end + npf_store_page_tokens - 1u) / npf_store_page_tokens);
    for (uint32_t at = 0; at < 2u * state.sources.size(); ++at) {
        npf_state_source_test(made, state, at / 2u, pages, at % 2u * 3u, ranges);
    }
}
// What the made streams' state files hold, under one SHA-256: npf_stream_state's bytes as they were before the
// stripes' conversion took its key cut and its ring copy (npf_state.h).
constexpr char npf_state_test_files[] = "0a00eadcb7c8c341691f03965f50e3981b31539a5e7916e6495452295fce54b0";
// A stream's state from its caches read back an entry at a time and from its pages' stripes (npf_state.h), on made
// streams that end inside the window, past the ring's wrap, and in their third store page: the same parts, and
// the first's bytes unchanged.
void npf_state_test() {
    constexpr uint32_t ends[] = {96u, 160u, 17440u};
    std::mt19937 random(2011u);
    const std::string directory = dsv41_test_directory();
    Sha256 sha;
    for (const uint32_t end : ends) {
        npf_state_stream_test(random, end, directory, sha);
    }
    std::filesystem::remove_all(directory);
    const std::string files = Sha256::hex(sha.finish());
    if (files != npf_state_test_files) {
        throw std::runtime_error("npf state test: the made streams' state files hold " + files + ", not " +
                                 npf_state_test_files + ": npf_stream_state's bytes changed");
    }
    std::printf("npf state test: made streams of 96, 160 and 17440 positions' pages' stripes give each source's "
                "entries and keys as npf_stream_state has them from caches read by entry, whole and by ranges across "
                "stripes', pages' and store pages' edges and at the stream's end, with a first channel in the page "
                "words and without; their rings are its rings; ranges off a chunk, of no position and past the "
                "stream, a ratio of 3 and stripes short of a range or of their pages are each refused by name; the "
                "states' files hold %s\n",
                files.c_str());
}

// Image input's stand-in for a replay: `images` of the file's sessions, spread over its `keys`, carry two images
// each, one at position 1,024 and one six tenths into the session's longest request, of the spans an image has by
// its size (184, 496 or 994 rows). Every request of such a session that reaches a position has the span there: staged
// rows in place of tokens (TT_NPF_TOKEN_STAGED and the row's number), so the requests of a session still share
// what they shared. A copy of a session has the same images. `imaged` keeps the changed requests' ids.
struct NpfImaged {
    std::deque<std::vector<int32_t>> ids;
    std::set<uint32_t> keys;
    uint32_t staged = 0u;
};
static std::vector<NpfReplayRequest> npf_with_images(const std::vector<NpfReplayRequest> &requests, uint32_t keys,
                                                     uint32_t images, NpfImaged &imaged) {
    constexpr uint32_t spans[3] = {184u, 496u, 994u}, first_at = 1024u;
    if (images > keys) {
        throw std::runtime_error("npf replay: images in " + std::to_string(images) + " of the file's " +
                                 std::to_string(keys) + " sessions");
    }
    std::vector<NpfReplayRequest> out = requests;
    for (uint32_t i = 0; i < images; ++i) {
        const uint32_t key = i * (keys / images);
        uint32_t longest = 0;
        for (const NpfReplayRequest &r : requests) {
            longest = r.key == key ? std::max(longest, r.count) : longest;
        }
        // The later image first, so the earlier one's position is the request's own.
        const uint32_t at[2] = {longest / 10u * 6u, first_at}, rows[2] = {spans[(i + 1u) % 3u], spans[i % 3u]};
        if (at[0] <= first_at) {
            throw std::runtime_error("npf replay: session " + std::to_string(key) + " is too short for two images");
        }
        imaged.keys.insert(key);
        for (NpfReplayRequest &r : out) {
            if (r.key != key || r.count <= first_at) {
                continue;
            }
            std::vector<int32_t> &ids = imaged.ids.emplace_back(r.ids, r.ids + r.count);
            uint32_t row = imaged.staged;
            for (uint32_t image = 0; image < 2u; ++image) {
                std::vector<int32_t> span(rows[image]);
                std::iota(span.begin(), span.end(), int32_t(TT_NPF_TOKEN_STAGED + row));
                row += rows[image];
                if (r.count > at[image]) {
                    ids.insert(ids.begin() + at[image], span.begin(), span.end());
                }
            }
            r.ids = ids.data();
            r.count = uint32_t(ids.size());
        }
        imaged.staged += rows[0] + rows[1];
    }
    return out;
}

// Recorded requests through the whole pipeline on the release's weights:
// the first `requests` of the ids file at `ids_path`, a request of each session in turn, as
// npf_replay lays them in passes of `pass_rows` rows over a session store of `places` places: a request goes on
// from where its stream stopped, a stream with no place takes that of the one unused longest, and the streams'
// pages are the bench's pool. The table chips hold the release's buckets and tokens' table whole. Then the
// `checked` longest streams the store holds at the end are run from nothing, and each one's caches on every chip
// are the same bytes after both: what resumed requests among other streams' leave is what a prompt prefilled in
// one piece does. With `kept` over 1 a stream keeps its window at that many positions and a request that leaves a
// stream at one starts from a copy of its rows to there, which the chips make (TtNpfCopy); the checked streams
// are then by halves those that started from a copy and the others, the longest of each. With `state_out` the
// first checked stream is left under that directory as a decode user's state (npf_state_out). The file's sessions
// are asked `copies` times over, each copy's under keys of its own: more sessions at once than the file has. A place is
// another stream's `lag` passes after its last segment: the host waits for that pass to leave the pipeline before it
// writes the place's table, and a pass leaves only as the passes after it come, a layer's chip a pass, so a lag under
// the path's chips never ends and one under the passes in flight (about 140 of 8,192 rows) stops the posting until they
// drain. With `again` the second run is the first's passes again and every checked stream's caches are compared; with
// no checked streams there is one run, for its rate. `scan_chip` is a scan chip's tiles a source, or 0 for the sources'
// scans on their own chips. Every chip's checked rows against the proxies as in the pipeline bench.
// With `images` that many of the file's sessions carry image input's stand-in (npf_with_images): staged rows in
// place of tokens, which the last table chip holds from the start; a stream with them is the first checked.
// With `host` tokens of room off the chips a stream that gives its place or pages up is read off the chips by the
// host and written back when a request shares more with it than with any stream on them (npf_replay.h, npf_spill,
// npf_restore); the checked streams are then first those that started from the most copied or restored. With a
// `gap` the sessions ask in a closed loop, a session's next request that many passes after its last one's rows.
// `pool_tokens` is the store's pool, or 0 for all the chips' pages. With `flight` the host posts a pass only while
// fewer than that many have yet to leave the cache layer (NpfPostHost).
void npf_replay_bench(TtSimApi &api, const EthPorts &ports, const EthGrid &grid, const std::string &shares,
                      const std::string &ids_path, uint32_t requests, uint32_t pass_rows, uint32_t margin, bool again,
                      uint32_t scan_chip, uint32_t places, uint32_t checked, uint32_t lag, bool tables_ahead,
                      bool random_layers, uint32_t kept, uint32_t copies, uint64_t host, uint32_t gap,
                      uint64_t pool_tokens, uint32_t flight, uint32_t images, const std::string &state_out) {
    constexpr uint32_t layers = npf_pipe_max_layers, chunk = TT_DSV41_INDEX_CHUNK_KEYS;
    constexpr uint32_t page = npf_store_page_tokens, most = npf_bench_kv_pages * TT_DSV41_KV_PAGE_ENTRIES;
    // The filler's pages are the pool's last.
    constexpr uint64_t whole_pool = uint64_t(npf_bench_pool_pages - most / page) * page;
    static_assert(most % page == 0u);
    const uint64_t pool = pool_tokens ? pool_tokens : whole_pool;
    if (pool > whole_pool || pool % page || (tables_ahead && host != 0u)) {
        throw std::runtime_error("npf replay: a pool of whole pages, " + std::to_string(whole_pool) +
                                 " tokens at most, and posted tables with the host's room");
    }
    if (!state_out.empty() && (checked == 0u || again || images != 0u)) {
        throw std::runtime_error("npf replay: a state is of a checked stream of tokens alone, after the requests in "
                                 "turn and from nothing");
    }
    if (places < 2u || places > npf_bench_places || checked >= places) {
        throw std::runtime_error("npf replay: 2 to " + std::to_string(npf_bench_places) +
                                 " places, the filler's among them, and fewer checked streams");
    }
    if (kept == 0u || npf_replay_rings(kept) > npf_bench_place_rings) {
        throw std::runtime_error("npf replay: 1 to " + std::to_string(npf_bench_place_rings - 3u) +
                                 " kept positions, a place's rings");
    }
    const NpfReplayLimits limits{places, kept, true, kept > 1u, lag, pass_rows, TT_NPF_PASS_SEGMENTS, chunk, margin,
                                 most,   page, pool, host,      gap, 0u};
    const NpfIdsFile file = npf_read_ids(ids_path);
    // A copy of the file's sessions has keys past every key of the copies before.
    uint32_t keys = 0;
    for (const NpfReplayRequest &r : file.requests) {
        keys = std::max(keys, r.key + 1u);
    }
    NpfImaged imaged;
    const std::vector<NpfReplayRequest> recorded = npf_with_images(file.requests, keys, images, imaged);
    std::vector<NpfReplayRequest> asked;
    for (uint32_t copy = 0; copy < copies; ++copy) {
        for (const NpfReplayRequest &r : recorded) {
            asked.push_back({r.key + copy * keys, r.ids, r.count});
        }
    }
    asked = npf_requests_in_turn(asked);
    if (requests == 0u || requests > asked.size()) {
        throw std::runtime_error("npf replay: " + std::to_string(requests) + " requests of the file's " +
                                 std::to_string(asked.size()));
    }
    asked.resize(requests);
    const auto has_images = [&](uint32_t key) { return imaged.keys.contains(key % keys); };
    if (images != 0u) {
        const size_t with = size_t(std::ranges::count_if(asked, [&](const NpfReplayRequest &r) {
            return has_images(r.key) && std::any_of(r.ids, r.ids + r.count, [](int32_t id) { return id < 0; });
        }));
        std::printf("npf replay, image input's stand-in: %u of the file's %u sessions carry two images each (%u "
                    "staged rows), %zu of the %zu requests asked hold image rows (%.2f%%)\n",
                    images, keys, imaged.staged, with, asked.size(), 100.0 * double(with) / double(asked.size()));
    }
    // The filler is the file's longest prompt a stream holds.
    NpfReplayRequest filler{};
    for (const NpfReplayRequest &r : file.requests) {
        filler = r.count <= limits.most_tokens && r.count > filler.count ? r : filler;
    }
    const NpfReplayed replayed = npf_replay(asked, limits, filler);
    const NpfReplayCounts &n = replayed.counts;
    // The streams checked: the longest the store holds at the end, the filler's apart. From nothing each is a
    // request of its own key, to its end.
    std::vector<uint32_t> held;
    for (uint32_t place = 0; place + 1u < replayed.streams.size(); ++place) {
        if (npf_replay_end(replayed.streams[place]) != 0u) {
            held.push_back(place);
        }
    }
    std::ranges::stable_sort(held, [&](uint32_t a, uint32_t b) {
        return npf_replay_end(replayed.streams[a]) > npf_replay_end(replayed.streams[b]);
    });
    // Those that started from the largest copies first, half the checked at most.
    std::vector<uint32_t> copied = held;
    std::ranges::stable_sort(
        copied, [&](uint32_t a, uint32_t b) { return replayed.streams[a].forked > replayed.streams[b].forked; });
    copied.resize(std::min<size_t>(checked / 2u, size_t(std::ranges::count_if(copied, [&](uint32_t place) {
                                       return replayed.streams[place].forked != 0u;
                                   }))));
    const size_t forked = copied.size();
    uint32_t most_copied = 0;
    for (uint32_t place : copied) {
        most_copied = std::max(most_copied, replayed.streams[place].forked);
    }
    std::erase_if(held, [&](uint32_t place) { return std::ranges::find(copied, place) != copied.end(); });
    held.insert(held.begin(), copied.begin(), copied.end());
    // The longest stream with image rows first.
    const auto pictured = std::ranges::find_if(held, [&](uint32_t place) {
        const NpfReplayStream &s = replayed.streams[place];
        return has_images(s.key) && std::any_of(s.ids, s.ids + npf_replay_end(s), [](int32_t id) { return id < 0; });
    });
    if (pictured != held.end()) {
        std::rotate(held.begin(), pictured, pictured + 1);
    }
    held.resize(std::min<size_t>(held.size(), checked));
    std::vector<NpfReplayRequest> alone;
    for (uint32_t place : held) {
        const NpfReplayStream &s = replayed.streams[place];
        alone.push_back({uint32_t(alone.size()), s.ids, npf_replay_end(s) + margin});
    }
    const NpfReplayLimits cold_limits{uint32_t(held.size()) + 1u,
                                      1u,
                                      false,
                                      false,
                                      0u,
                                      pass_rows,
                                      TT_NPF_PASS_SEGMENTS,
                                      chunk,
                                      margin,
                                      most,
                                      page,
                                      pool,
                                      0u,
                                      0u,
                                      0u};
    const bool twice = !held.empty();
    const NpfReplayed cold = twice && !again ? npf_replay(alone, cold_limits, filler) : NpfReplayed{};
    std::set<uint32_t> sessions;
    for (const NpfReplayRequest &r : asked) {
        sessions.insert(r.key);
    }
    std::printf("npf replay, %llu requests of %zu sessions' in turn, %llu tokens, over %u places of %u kept positions "
                "and a pool of %llu tokens: %llu went on from a stream that held %llu of them and %llu from a copy "
                "of %llu (%.2f%% of all held), %llu started one "
                "(%llu streams gave their places up), %llu are under a chunk; not run: %llu past a stream's %u "
                "tokens (%llu tokens), %llu with no place or pages (%llu); %llu rows to run in %zu passes of %u, "
                "%zu streams at the end, %zu of the checked from a copy (of %u tokens at most)\n",
                (unsigned long long)n.requests, sessions.size(), (unsigned long long)n.tokens, places, kept,
                (unsigned long long)pool, (unsigned long long)n.resumed, (unsigned long long)n.resumed_tokens,
                (unsigned long long)n.forked, (unsigned long long)n.forked_tokens,
                100.0 * double(n.resumed_tokens + n.forked_tokens) / double(n.tokens), (unsigned long long)n.started,
                (unsigned long long)n.replaced, (unsigned long long)n.short_requests,
                (unsigned long long)n.long_requests, limits.most_tokens, (unsigned long long)n.long_tokens,
                (unsigned long long)n.unplaced_requests, (unsigned long long)n.unplaced_tokens,
                (unsigned long long)n.rows, replayed.passes.size(), pass_rows, replayed.streams.size() - 1u, forked,
                most_copied);
    if (host != 0u) {
        std::printf("npf replay, the host's room %llu tokens, a gap of %u passes: %llu streams spilled (%llu tokens), "
                    "%llu requests started from one the host wrote back, with %llu tokens (%.2f%% of all held "
                    "with them), %llu spilled streams dropped for room; a checked stream from a copy may be from "
                    "a restore\n",
                    (unsigned long long)host, gap, (unsigned long long)n.spilled, (unsigned long long)n.spilled_tokens,
                    (unsigned long long)n.restored, (unsigned long long)n.restored_tokens,
                    100.0 * double(n.resumed_tokens + n.forked_tokens + n.restored_tokens) / double(n.tokens),
                    (unsigned long long)n.dropped);
    }
    const std::vector<uint32_t> map = npf_share_engram_map(shares);
    const std::vector<float> norm = dsv41_march_weights(shares, 0u, 0u, 0u, Dsv41HcSquares::dots).w.norm[row_attn];
    NpfPipeSplit split;
    split.scan_chip = scan_chip;
    split.tables_ahead = tables_ahead;
    split.host.flight = flight;
    NpfShareWeights weights{shares, layers};
    // A run: a store's passes, and where its checked streams are in it.
    struct NpfReplayRun {
        const char *name;
        const NpfReplayed *replayed;
        std::vector<uint32_t> places;
        NpfSchedule schedule;
        std::vector<std::vector<std::vector<uint8_t>>> caches;
        NpfPipeLeft left;
    };
    std::vector<uint32_t> in_turn(held.size());
    std::iota(in_turn.begin(), in_turn.end(), 0u);
    std::vector<NpfReplayRun> runs;
    runs.push_back({"the requests in turn", &replayed, held, {}, {}, {}});
    if (twice) {
        runs.push_back(again ? NpfReplayRun{"the requests in turn again", &replayed, held, {}, {}, {}}
                             : NpfReplayRun{"the checked streams from nothing", &cold, in_turn, {}, {}, {}});
    }
    for (NpfReplayRun &run : runs) {
        for (const NpfReplayPass &laid : run.replayed->passes) {
            std::vector<NpfScheduleSegment> &pass = run.schedule.emplace_back();
            for (const NpfReplaySegment &g : laid.segments) {
                pass.push_back(npf_store_segment(g));
            }
        }
        const std::vector<NpfReplayStream> &streams = run.replayed->streams;
        const NpfTableSource source = npf_share_table_source(
            shares, map, norm,
            [&](uint32_t place, uint32_t position) { return uint32_t(streams.at(place).ids[position]); },
            imaged.staged);
        run.caches.resize(layers + 1u);
        npf_pipe_bench(
            api, ports, grid, layers, true, pass_rows, uint32_t(run.schedule.size()),
            [&](uint32_t layer, NpfLayerEnds &ends) {
                // With `random_layers` the layers' weights are each chip's bench's own draws, so the routes are
                // not the release's and two runs' caches are not the same: a run of the store's passes alone.
                if (!random_layers) {
                    weights.take(layer, ends);
                }
                ends.caches_out = &run.caches[layer];
                ends.caches_of = &run.places;
            },
            &source, uint32_t(streams.size()), &run.schedule, true, split, &run.left, run.replayed);
    }
    const auto rate = [&](const NpfReplayRun &run) {
        const size_t passes = run.schedule.size();
        return double(passes - 1u) * pass_rows / (run.left.at.at(passes - 1u) - run.left.at.at(0u));
    };
    // A pass's seconds from its posting to its leaving the cache layer, as the host's polls saw both.
    std::vector<double> through;
    for (size_t pass = 0; pass < std::min(runs[0].left.at.size(), runs[0].left.posted.size()); ++pass) {
        through.push_back(runs[0].left.at[pass] - runs[0].left.posted[pass]);
    }
    std::ranges::sort(through);
    if (!through.empty()) {
        std::printf("npf replay, a pass from its posting to leaving the cache layer: %.2f s the median, %.2f s the "
                    "least and %.2f s the most of %zu passes, %u in flight at most (0: as the first chip takes them)\n",
                    through[through.size() / 2u], through.front(), through.back(), through.size(), flight);
    }
    if (!twice) {
        std::printf("npf replay, %zu streams in %u places on %u layers and the cache layer, the release's weights and "
                    "tables: %zu passes, %.0f rows/s by the passes leaving the cache layer, %zu of them yet to leave "
                    "when the last was posted; every chip's checked rows bit-exact\n",
                    replayed.streams.size() - 1u, places, layers, runs[0].schedule.size(), rate(runs[0]),
                    runs[0].schedule.size() - runs[0].left.loaded);
        return;
    }
    // A stream's position as a schedule's passes have it last: the pass, its segment of the pass's and the
    // segment's rows and first position.
    const auto where = [](const NpfReplayRun &run, uint32_t place, uint32_t position) {
        std::string found = "no pass";
        for (size_t pass = 0; pass < run.schedule.size(); ++pass) {
            uint32_t row = 0;
            for (size_t i = 0; i < run.schedule[pass].size(); ++i) {
                const NpfScheduleSegment &g = run.schedule[pass][i];
                if (g.prompt == place && position - g.position < g.rows) {
                    found = "pass " + std::to_string(pass) + "'s segment " + std::to_string(i) + " of " +
                            std::to_string(run.schedule[pass].size()) + " (rows " + std::to_string(row) + "+" +
                            std::to_string(g.rows) + " from position " + std::to_string(g.position) + ")";
                }
                row += g.rows;
            }
        }
        return found;
    };
    // The checked streams whose caches differ, by layer: how many, and of a layer's first few the first byte that
    // differs of how many (a layer's caches are its ring, then its entries and index chunks where it has them).
    std::string differs;
    size_t bytes = 0;
    for (uint32_t layer = 0; layer <= layers; ++layer) {
        uint32_t count = 0;
        std::string first;
        for (size_t at = 0; at < held.size(); ++at) {
            const std::vector<uint8_t> &a = runs[0].caches[layer].at(at), &b = runs[1].caches[layer].at(at);
            const uint32_t length = npf_replay_end(replayed.streams[held[at]]);
            bytes += a.size();
            if (!a.empty() && a == b) {
                continue;
            }
            const size_t from = size_t(std::ranges::mismatch(a, b).in1 - a.begin());
            size_t apart = 0;
            for (size_t i = 0; i < std::min(a.size(), b.size()); ++i) {
                apart += a[i] != b[i];
            }
            if (++count > 4u) {
                continue;
            }
            // Past its ring (the cache layer has none) a layer's caches are entries of TT_DSV41_KV_ENTRY_BYTES, one
            // a position at the cache layer and one a pair elsewhere: the first position apart, and where each
            // run's passes have it.
            const size_t ring = layer == layers ? 0u : std::min<size_t>({TT_DSV41_WINDOW_BYTES, a.size(), b.size()});
            const size_t past =
                size_t(std::mismatch(a.begin() + ptrdiff_t(ring), a.end(), b.begin() + ptrdiff_t(ring), b.end()).first -
                       a.begin());
            const uint32_t position = uint32_t((past - ring) / TT_DSV41_KV_ENTRY_BYTES) * (layer == layers ? 1u : 2u);
            first += " place " + std::to_string(held[at]) + "'s stream (of " + std::to_string(length) +
                     " tokens) from byte " + std::to_string(from) + ", " + std::to_string(apart) + " of " +
                     std::to_string(a.size()) +
                     (past < a.size() && position < length ? ", its entries from position " + std::to_string(position) +
                                                                 ": " + where(runs[0], runs[0].places[at], position) +
                                                                 " and " + where(runs[1], runs[1].places[at], position)
                                                           : "") +
                     ";";
        }
        differs += count ? " layer " + std::to_string(layer) + ": " + std::to_string(count) + " streams," + first : "";
    }
    if (!differs.empty()) {
        throw std::runtime_error(std::string("npf replay: streams' caches after ") + runs[0].name +
                                 " are not those after " + runs[1].name + " (a ring is " +
                                 std::to_string(TT_DSV41_WINDOW_BYTES) + " bytes), at" + differs.substr(0, 3000));
    }
    // A digest of those bytes, which a soak's loops and two Galaxies' runs of the same requests share.
    uint64_t digest = 0x9E3779B97F4A7C15ull;
    for (const std::vector<std::vector<uint8_t>> &layer : runs[0].caches) {
        for (const std::vector<uint8_t> &stream : layer) {
            for (uint8_t byte : stream) {
                digest = (digest ^ byte) * 0xFF51AFD7ED558CCDull;
                digest ^= digest >> 29;
            }
        }
    }
    std::printf("npf replay, %zu streams in %u places on %u layers and the cache layer, the release's weights and "
                "tables: after %s (%zu passes, %.0f rows/s by the passes leaving the cache layer, %zu of them yet to "
                "leave when the last was posted) and after %s (%zu passes, %.0f rows/s) the %zu checked streams' "
                "caches on every chip the same %zu bytes (digest %016llx), bit-exact\n",
                replayed.streams.size() - 1u, places, layers, runs[0].name, runs[0].schedule.size(), rate(runs[0]),
                runs[0].schedule.size() - runs[0].left.loaded, runs[1].name, runs[1].schedule.size(), rate(runs[1]),
                held.size(), bytes, (unsigned long long)digest);
    if (state_out.empty()) {
        return;
    }
    std::vector<std::vector<uint8_t>> of_stream;
    for (const std::vector<std::vector<uint8_t>> &layer : runs[0].caches) {
        of_stream.push_back(layer.at(0u));
    }
    const NpfReplayStream &first = replayed.streams[held[0]];
    const Dsv41UserState state = npf_stream_state(of_stream, first.ids, npf_replay_end(first));
    npf_state_out(state_out, state);
    size_t parts = 0;
    for (size_t source = 0; source < state.sources.size(); ++source) {
        parts += state.entries[source].size() + state.keys[source].size();
    }
    std::printf("npf replay, place %u's stream as a decode user's state under %s: %zu tokens, %zu layers' window "
                "rings and %zu sources' entries and keys (%zu bytes), each of the form and size a hand-off's image "
                "holds; the model's layers past the pipeline's have no ring in it\n",
                held[0], state_out.c_str(), state.tokens.size(), state.windows.size(), state.sources.size(), parts);
}

// The passes a live run's last pass's proxies read: those whose x a lander's chip still holds.
constexpr uint32_t npf_live_tail = TT_NPF_IN_PLACES;
// The schedule a live run's chips load on, its passes not being known: the filler alone in each, the first at a
// stream's last rows so that every chip lays what any position needs, and the last npf_live_tail from position 0,
// as the run then lays them (NpfLive).
static NpfSchedule npf_live_stand_in(const NpfReplayStore &store, uint32_t passes) {
    const uint32_t rows = store.limits.pass_rows, ring = npf_bench_place_rings * store.filler_place;
    NpfSchedule schedule(passes);
    for (uint32_t pass = 0; pass < passes; ++pass) {
        const uint32_t ahead = passes - pass;
        const uint32_t position = ahead <= npf_live_tail ? (npf_live_tail - ahead) * rows
                                  : pass == 0u           ? store.limits.most_tokens - rows
                                                         : 0u;
        schedule[pass].reserve(store.limits.pass_segments);
        schedule[pass].push_back({store.filler_place, rows, position, ring + pass % 2u, ring + (pass + 1u) % 2u});
    }
    return schedule;
}

// A live run's store's limits: npf_replay_bench's store of `places` places and `kept` kept positions with no lag, no
// room off the chips and no gap, its pool `pool_tokens` or 0 for all the chips' pages, a pass's `aged` rows as
// NpfReplayLimits has them. A request's end leaves `margin` ids to decode's tail, the step's token among them.
static NpfReplayLimits npf_live_limits(uint32_t pass_rows, uint32_t margin, uint32_t places, uint32_t kept,
                                       uint64_t pool_tokens, uint32_t aged) {
    constexpr uint32_t chunk = TT_DSV41_INDEX_CHUNK_KEYS;
    constexpr uint32_t page = npf_store_page_tokens, most = npf_bench_kv_pages * TT_DSV41_KV_PAGE_ENTRIES;
    constexpr uint64_t whole_pool = uint64_t(npf_bench_pool_pages - most / page) * page;
    const uint64_t pool = pool_tokens ? pool_tokens : whole_pool;
    if (pool > whole_pool || pool % page || places < 2u || places > npf_bench_places || kept == 0u ||
        npf_replay_rings(kept) > npf_bench_place_rings || margin == 0u) {
        throw std::runtime_error("npf live: a pool of whole pages, " + std::to_string(whole_pool) +
                                 " tokens at most, 2 to " + std::to_string(npf_bench_places) +
                                 " places, the filler's among them, 1 to " +
                                 std::to_string(npf_bench_place_rings - 3u) +
                                 " kept positions, and a margin of a token or more, a state's step token");
    }
    return {places, kept, true, kept > 1u, 0u, pass_rows, TT_NPF_PASS_SEGMENTS, chunk, margin,
            most,   page, pool, 0u,        0u, aged};
}
// A live run's filler of an ids file: its longest prompt a stream holds.
static NpfReplayRequest npf_live_filler(const NpfIdsFile &file, uint32_t most) {
    NpfReplayRequest filler{};
    for (const NpfReplayRequest &r : file.requests) {
        filler = r.count <= most && r.count > filler.count ? r : filler;
    }
    return filler;
}
// A live run on the chips (npf_live_post) of `host`'s store, feeder and reader, the release's weights and tables
// under `shares`: the whole pipeline's benches on the run's stand-in schedule, each chip's last pass's rows against
// the proxies as its tail lays them. `left` takes when each pass was posted and left the cache layer. The run needs
// streams (npf_bench_streams): without them a layer's plan starts a pass's sums once the next pass is routed, so a
// lone pass leaves a chip only as the next comes.
static void npf_live_run(TtSimApi &api, const EthPorts &ports, const EthGrid &grid, const std::string &shares,
                         uint32_t scan_chip, uint32_t flight, NpfLiveHost &host, NpfPipeLeft &left) {
    constexpr uint32_t layers = npf_pipe_max_layers;
    NpfReplayStore &store = host.live.store;
    if (npf_stream_passes == 0u) {
        throw std::runtime_error("npf live: a lone pass leaves an idle pipeline only with streams (STREAM 1 or more)");
    }
    // The chips' benches take a place's pages from a store's streams: the filler's, the place their last pass is of.
    NpfReplayed held{};
    held.streams.resize(store.limits.places);
    held.streams[store.filler_place].pages = store.filler.pages;
    const std::vector<uint32_t> map = npf_share_engram_map(shares);
    const std::vector<float> norm = dsv41_march_weights(shares, 0u, 0u, 0u, Dsv41HcSquares::dots).w.norm[row_attn];
    const NpfTableSource source = npf_share_table_source(
        shares, map, norm, [&](uint32_t place, uint32_t position) { return uint32_t(store.ids_of(place)[position]); },
        0u);
    NpfPipeSplit split;
    split.scan_chip = scan_chip;
    split.host.flight = flight;
    split.live = &host;
    NpfShareWeights weights{shares, layers};
    left.at.reserve(host.live.passes);
    left.posted.reserve(host.live.passes);
    npf_pipe_bench(
        api, ports, grid, layers, true, store.limits.pass_rows, host.live.passes,
        [&](uint32_t layer, NpfLayerEnds &ends) { weights.take(layer, ends); }, &source, store.limits.places,
        &host.schedule, true, split, &left, &held);
}

// The pipeline run live (npf_live.h, npf_live_post): the first `requests` of the ids file at `ids_path`, a request of
// each session in turn, arrive one every `every_ms` from the moment the chips have started (0: all at once; one
// request is one alone on an idle pipeline), among `passes` passes of `pass_rows` rows over a store as
// npf_replay_bench's, which the host lays a pass at a time as requests wait and tells which passes have left the
// cache layer. Each request's state at its end, the batch's (count - margin) in whole chunks, is read off the chips
// by its pages' stripes once its last rows have left and converted to decode's parts (npf_state_read), its stream
// held until then; with `state_out` the first request's is left under that directory as npf_replay_bench leaves its
// first checked stream's. A line a request: its times by stage, then its first pass and its last by chip. What is
// checked: every chip's last pass's rows against the proxies, the filler's from position 0 as a run's tail lays them
// (npf_live_run). A request's caches are compared with nothing here: its state's file is the batch's to compare with.
void npf_live_bench(TtSimApi &api, const EthPorts &ports, const EthGrid &grid, const std::string &shares,
                    const std::string &ids_path, uint32_t requests, uint32_t every_ms, uint32_t passes,
                    uint32_t pass_rows, uint32_t margin, uint32_t scan_chip, uint32_t places, uint32_t kept,
                    uint64_t pool_tokens, uint32_t flight, const std::string &state_out) {
    const NpfReplayLimits limits = npf_live_limits(pass_rows, margin, places, kept, pool_tokens, 0u);
    const NpfIdsFile file = npf_read_ids(ids_path);
    std::vector<NpfReplayRequest> asked = npf_requests_in_turn(file.requests);
    if (requests == 0u || requests > asked.size()) {
        throw std::runtime_error("npf live: " + std::to_string(requests) + " requests of the file's " +
                                 std::to_string(asked.size()));
    }
    asked.resize(requests);
    NpfLive live(limits, npf_live_filler(file, limits.most_tokens), passes, npf_live_tail, asked.size());
    NpfSchedule schedule = npf_live_stand_in(live.store, passes);
    NpfStateReader reader(limits.most_tokens);
    // By request: its state's bytes off the chips and its seconds there, to decode's parts and to its file.
    struct NpfLiveRead {
        size_t bytes = 0u;
        double read_seconds = 0.0, convert_seconds = 0.0, file_seconds = 0.0;
    };
    std::vector<NpfLiveRead> reads(asked.size());
    double origin = -1.0;
    size_t arrived = 0;
    const double every = double(every_ms) / 1e3;
    NpfLiveHost host{live, schedule,
                     [&](double now) {
                         origin = origin < 0.0 ? now : origin;
                         while (arrived < asked.size() && origin + double(arrived) * every <= now) {
                             live.arrive(asked[arrived], origin + double(arrived) * every, uint32_t(arrived));
                             ++arrived;
                         }
                         return arrived < asked.size();
                     },
                     reader,
                     [&](const NpfLiveRequest &r) {
                         const size_t at = r.ticket;
                         reads[at] = {reader.bytes, reader.read_seconds, reader.convert_seconds, 0.0};
                         if (state_out.empty() || at != 0u) {
                             return;
                         }
                         const auto begin = std::chrono::steady_clock::now();
                         npf_state_out(state_out, reader.state);
                         reads[at].file_seconds =
                             std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
                     }};
    NpfPipeLeft left;
    npf_live_run(api, ports, grid, shares, scan_chip, flight, host, left);
    constexpr const char *did[] = {"went on from a stream",  "started from a copy", "started a stream",
                                   "started from a restore", "is under a chunk",    "is past a stream's tokens",
                                   "had no place or pages"};
    size_t unread = 0;
    for (size_t at = 0; at < live.requests.size(); ++at) {
        const NpfLiveRequest &r = live.requests[at];
        if (r.stage != NpfLiveStage::read) {
            ++unread;
            std::printf("npf live, request %zu of %u tokens, not read: %s\n", at, r.request.count,
                        r.stage == NpfLiveStage::not_run ? did[size_t(r.did.did)]
                        : r.stage == NpfLiveStage::late  ? "it came once the run's passes were laid"
                                                         : "the run's passes ended before its rows or its read");
            continue;
        }
        const bool rows = r.first != NpfLive::none;
        const double posted = rows ? left.posted.at(r.first) : r.admitted;
        const double gone = rows ? left.at.at(r.last) : r.admitted;
        const double read = r.read - reads[at].convert_seconds;
        std::printf("npf live, request %zu of %u tokens (it %s, %u of its tokens held), its state at %u: %u rows in "
                    "passes %u to %u, the first of them %.3f s from its posting to leaving the cache layer; arrival "
                    "to admit %.3f s, admit to first pass posted %.3f s, first pass posted to last row left %.3f s, "
                    "last row left to state read %.3f s (%zu bytes off the chips in %.3f s), the conversion %.3f s, "
                    "in all %.3f s",
                    at, r.request.count, did[size_t(r.did.did)], r.did.held, r.did.end, r.did.end - r.did.held,
                    rows ? r.first : 0u, rows ? r.last : 0u, rows ? left.at.at(r.first) - posted : 0.0,
                    r.admitted - r.arrived, posted - r.admitted, gone - posted, read - gone, reads[at].bytes,
                    reads[at].read_seconds, reads[at].convert_seconds, r.read - r.arrived);
        if (reads[at].file_seconds != 0.0) {
            std::printf("; then its state's file under %s in %.3f s", state_out.c_str(), reads[at].file_seconds);
        }
        std::printf("\n");
        // Its first pass and its last by chip.
        for (uint32_t pass = r.first; rows && pass <= r.last; pass += std::max(r.last - r.first, 1u)) {
            std::printf("npf live, request %zu's pass %u, ms from its posting to its leaving each chip of the "
                        "pipeline in its order (chip: ms), then the cache layer:",
                        at, pass);
            for (size_t i = 0; i < left.chips.size(); ++i) {
                std::printf(" %zu: %.0f", left.chips[i], (left.sent[i].at(pass) - left.posted.at(pass)) * 1e3);
            }
            std::printf(" then %.0f\n", (left.at.at(pass) - left.posted.at(pass)) * 1e3);
        }
    }
    // A pass with requests' rows from its posting to leaving the cache layer, as the host's polls saw both.
    std::vector<double> through;
    for (uint32_t pass = 0; pass < passes; ++pass) {
        const bool asks = std::ranges::any_of(
            schedule[pass], [&](const NpfScheduleSegment &g) { return g.prompt != live.store.filler_place; });
        if (asks) {
            through.push_back(left.at.at(pass) - left.posted.at(pass));
        }
    }
    std::ranges::sort(through);
    const NpfReplayCounts &n = live.store.counts;
    std::printf("npf live, %zu requests, one every %u ms, among %u passes of %u rows over %u places, %u in flight at "
                "most (0: as the first chip takes them), the release's weights and tables: %zu read, %llu rows run "
                "for them in %zu passes, %llu tokens held; such a pass from its posting to leaving the cache layer "
                "%.3f s the median, %.3f s the least and %.3f s the most; the run's last %u passes the filler's from "
                "position 0, every chip's checked rows of the last bit-exact\n",
                asked.size(), every_ms, passes, pass_rows, places, flight, asked.size() - unread,
                (unsigned long long)n.rows, through.size(), (unsigned long long)(n.resumed_tokens + n.forked_tokens),
                through.empty() ? 0.0 : through[through.size() / 2u], through.empty() ? 0.0 : through.front(),
                through.empty() ? 0.0 : through.back(), npf_live_tail);
    std::printf("npf live, the host's %llu sweeps of the %zu chips' senders' answers: %.0f us each\n",
                (unsigned long long)left.sweeps, left.chips.size(),
                left.sweep_seconds / double(std::max<uint64_t>(left.sweeps, 1u)) * 1e6);
    if (unread != 0u) {
        throw std::runtime_error("npf live: " + std::to_string(unread) + " of " + std::to_string(asked.size()) +
                                 " requests' states are not read");
    }
}

// Whether a prompt's rows depend on the rows its passes hold with them, and where. Recorded request `request`'s
// prompt alone in `passes` passes of `pass_rows` rows, then in halves of its passes with request `other`'s, the
// release's weights and tables: its caches on every chip under both, and every stage's records of every layer for rows
// of its last half pass, which both runs' last pass holds. The first layer whose records differ is named with its
// stages.
void npf_trace_bench(TtSimApi &api, const EthPorts &ports, const EthGrid &grid, const std::string &shares,
                     const std::string &ids_path, uint32_t request, uint32_t other, uint32_t pass_rows, uint32_t passes,
                     uint32_t scan_chip) {
    constexpr uint32_t layers = npf_pipe_max_layers, probes = 64u;
    const NpfIdsFile file = npf_read_ids(ids_path);
    const std::vector<NpfReplayRequest> asked = npf_requests_in_turn(file.requests);
    if (request >= asked.size() || other >= asked.size() || request == other || pass_rows % (2u * probes)) {
        throw std::runtime_error("npf trace: two requests of the file's " + std::to_string(asked.size()) +
                                 " and passes of whole " + std::to_string(2u * probes) + " rows");
    }
    const NpfReplayRequest prompts[2] = {asked[request], asked[other]};
    const uint32_t length = passes * pass_rows;
    if (passes < 2u || length > std::min(prompts[0].count, prompts[1].count)) {
        throw std::runtime_error("npf trace: two passes or more, of prompts of " + std::to_string(prompts[0].count) +
                                 " and " + std::to_string(prompts[1].count) + " tokens");
    }
    const NpfSchedule alone = npf_equal_schedule(1u, pass_rows, passes);
    const NpfSchedule halves = npf_equal_schedule(2u, pass_rows / 2u, 2u * passes);
    std::vector<NpfRowPlace> probed;
    for (uint32_t i = 0; i < probes; ++i) {
        probed.push_back({0u, length - pass_rows / 2u + i * (pass_rows / 2u / probes)});
    }
    const std::vector<uint32_t> map = npf_share_engram_map(shares);
    const std::vector<float> norm = dsv41_march_weights(shares, 0u, 0u, 0u, Dsv41HcSquares::dots).w.norm[row_attn];
    const NpfTableSource source = npf_share_table_source(
        shares, map, norm, [&](uint32_t place, uint32_t position) { return uint32_t(prompts[place].ids[position]); });
    NpfPipeSplit split;
    split.scan_chip = scan_chip;
    NpfShareWeights weights{shares, layers};
    struct NpfTraceRun {
        const char *name;
        uint32_t streams;
        const NpfSchedule *schedule;
        std::vector<std::vector<std::vector<uint8_t>>> caches;
        std::vector<std::vector<NpfProbe>> probes;
    };
    NpfTraceRun runs[2] = {{"alone", 1u, &alone, {}, {}}, {"in halves with another's", 2u, &halves, {}, {}}};
    for (NpfTraceRun &run : runs) {
        run.caches.resize(layers + 1u);
        run.probes.resize(layers);
        npf_pipe_bench(
            api, ports, grid, layers, true, pass_rows, uint32_t(run.schedule->size()),
            [&](uint32_t layer, NpfLayerEnds &ends) {
                weights.take(layer, ends);
                ends.caches_out = &run.caches[layer];
                if (layer < layers) {
                    ends.probes_out = &run.probes[layer];
                    ends.probed = &probed;
                }
            },
            &source, run.streams, run.schedule, true, split);
    }
    std::string caches;
    for (uint32_t layer = 0; layer <= layers; ++layer) {
        const std::vector<uint8_t> &a = runs[0].caches[layer].at(0u), &b = runs[1].caches[layer].at(0u);
        size_t apart = a.size() == b.size() ? 0u : 1u;
        for (size_t i = 0; i < std::min(a.size(), b.size()); ++i) {
            apart += a[i] != b[i];
        }
        caches += apart ? " " + std::to_string(layer) + " (" + std::to_string(apart) + " of " +
                              std::to_string(a.size()) + " bytes)"
                        : "";
    }
    // Each stage of the first layer with a probed row apart: the rows apart and the first one's position.
    std::string stages;
    for (uint32_t layer = 0; stages.empty() && layer < layers; ++layer) {
        bool differs = false;
        std::string of_layer;
        for (size_t s = 0; s < std::min(runs[0].probes[layer].size(), runs[1].probes[layer].size()); ++s) {
            const std::vector<uint8_t> &a = runs[0].probes[layer][s].rows, &b = runs[1].probes[layer][s].rows;
            const size_t bytes = a.size() / probes;
            uint32_t apart = 0, first = probes;
            for (uint32_t i = 0; a.size() == b.size() && i < probes; ++i) {
                const bool same = std::memcmp(a.data() + i * bytes, b.data() + i * bytes, bytes) == 0;
                apart += !same;
                first = !same && first == probes ? i : first;
            }
            differs = differs || apart != 0u || a.size() != b.size();
            of_layer += std::string(" ") + runs[0].probes[layer][s].stage + " " + std::to_string(apart) +
                        (apart ? " (first position " + std::to_string(probed[first].position) + ")" : "") + ",";
        }
        stages = differs ? " layer " + std::to_string(layer) + ":" + of_layer : "";
    }
    std::printf("npf trace, request %u's prompt to %u tokens %s (%u passes of %u rows) and %s (request %u's): its "
                "caches differ at layers%s; of %u probed rows of its last %u positions, the rows whose records "
                "differ by stage at the first layer with any:%s\n",
                request, length, runs[0].name, passes, pass_rows, runs[1].name, other,
                caches.empty() ? " none" : caches.c_str(), probes, pass_rows / 2u,
                stages.empty() ? " none" : stages.c_str());
}

} // namespace

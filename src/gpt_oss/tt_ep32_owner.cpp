// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// EP32 owner phase (ep32.h): what a chip does for its own 4 users between the attention and the dispatch. Eight norm
// workers per pair of users each add a range of the TP group's 8 O partials to the residuals and write their RMS norms
// in TT_EP32_INPUT_PAIRS; eight router workers each take a strip of 16 experts for all 4 users; four of the norm
// workers pick one user's top 4 each. Every residual, norm and choice is checked against the proxy. The combine bench
// runs the same norm workers at the end of the layer instead: each user's 4 expert outputs, weighted, onto its
// residual, then the norm. Included by tt_backend.cpp after tt_ep32_o.cpp.

constexpr uint32_t owner_users = TT_EP32_CHIP_USERS, owner_pairs = TT_EP32_PAIRS;
constexpr uint32_t owner_pair_bytes = 2u * TT_GPT_OSS_DIM * sizeof(uint16_t);
// A norm worker's L1: the job's vectors (TtEp32NormVector, its range of each) from owner_vectors_addr, past every MoE
// broadcast (tt_ep32_moe.cpp), which the residual outlives; the pair, the logits, the top-4 scratch, the choices and
// the shards' sums in the output region.
constexpr uint32_t owner_vectors_addr = 0x134000u;
constexpr uint32_t owner_max_blocks = TT_EP32_NORM_MAX_BLOCKS;
constexpr uint32_t owner_pair_addr = TT_EP32_OUTPUT_ADDR;
constexpr uint32_t owner_logits_addr = owner_pair_addr + 0x3000u;
constexpr uint32_t owner_scratch_addr = owner_logits_addr + 0x400u;
constexpr uint32_t owner_top4_addr = owner_scratch_addr + 0x400u;
static_assert(owner_vectors_addr >= TT_RMS_PARTIAL_L1_ADDR + 64u * 8u * sizeof(float) &&
              owner_vectors_addr + TT_EP32_NORM_VECTORS * tt_ep32_norm_stride(owner_max_blocks) <= TT_EP32_INPUT_END);
static_assert(owner_pair_bytes <= owner_logits_addr - owner_pair_addr);
constexpr uint32_t owner_sums_addr = owner_top4_addr + 0x100u;
constexpr uint32_t owner_count_addr = ep32_counter(ep32_counter_owner);
// The combine's record and expert outputs (TtEp32NormJob moe_addr), for a shard of at most TT_EP32_NORM_MAX_BLOCKS.
constexpr uint32_t owner_moe_addr = owner_sums_addr + TT_EP32_NORM_SHARDS * TT_EP32_FLAG_STRIDE;
constexpr uint32_t owner_moe_bytes =
    TT_EP32_COMBINE_RANGES + 2u * TT_EP32_TOP_K * TT_EP32_NORM_MAX_BLOCKS * 64u * sizeof(uint16_t);
// A norm worker's send and count lists (TtEp32NormJob): its outputs to every slot of the dispatch's pieces that holds
// them, the picker and the spread worker.
constexpr uint32_t owner_send_addr = owner_moe_addr + owner_moe_bytes;
constexpr uint32_t owner_max_sends = 24u, owner_max_counts = 16u;
constexpr uint32_t owner_send_end =
    owner_send_addr + owner_max_sends * sizeof(TtEp32Send) + owner_max_counts * sizeof(TtEp32Count);
static_assert(TT_EP32_EXPERTS * sizeof(float) <= owner_scratch_addr - owner_logits_addr &&
              owner_top4_addr - owner_scratch_addr >= 512u);
// The combine's norm's lists (its pairs to the next layer's AG8), apart from the owner phase's on the same workers.
constexpr uint32_t owner_ag8_send_addr = owner_send_end;
constexpr uint32_t owner_ag8_send_end = owner_ag8_send_addr + (owner_send_end - owner_send_addr);
// Each user's range in a row of its own, for the sized dispatch (TtEp32NormJob row_stage).
constexpr uint32_t owner_row_stage = owner_ag8_send_end;
constexpr uint32_t owner_row_stage_end = owner_row_stage + 2u * owner_max_blocks * 64u * sizeof(uint16_t);
// The owner region ends below the MoE's flags, which its hubs broadcast to every worker of their band.
static_assert(owner_send_addr % 16u == 0u && owner_row_stage_end <= moe_ready_addr);
// A router worker's L1: its strip in the stage buffers, the pairs from router_input_addr (the matmul reads all 8 of a
// block's pair rows, the last 6 unused), the bias and logits; the pairs and logits clear of the attention's regions,
// as a router can be an attention reader or merger (tt_ep32_l1.cpp).
constexpr uint32_t router_strip_bytes = TT_MVMUL_K_TILES * TT_MVMUL_BF16_A_TILE_BYTES;
constexpr uint32_t router_input_addr = 0xEC800u;
constexpr uint32_t router_output_addr = 0x158000u;
// A router's strip, past the attention's prefetched stages.
constexpr uint32_t router_strip_addr = attn_stream_prefetch_end;
static_assert(router_strip_addr + router_strip_bytes <= TT_EP32_ROWS_ADDR);
static_assert(router_input_addr + TT_EP32_TOKEN_BLOCK_BYTES(TT_MVMUL_K_TILES) <= owner_vectors_addr);
static_assert(router_output_addr + TT_EP32_TOKEN_BLOCK * 16u * sizeof(float) <= TT_EP32_OUTPUT_END);
// Past one wave the combine's norm builds its pair apart from the owner phase's, whose waves run between the combine's
// (tt_ep32_waves.cpp), past the routers' logits, which no norm worker holds.
constexpr uint32_t owner_wave_pair_addr = router_output_addr + TT_EP32_TOKEN_BLOCK * 16u * sizeof(float);

static_assert(owner_pair_bytes == TT_EP32_PAIR_BYTES);

// The sentinels of a write ending at `end` (TT_EP32_LANDING_SENTINEL).
void arm_landing(TtSimApi &api, size_t chip, uint32_t coord, uint32_t end) {
    write_u32(api, open_tile_l1(api, chip, coord, end - 32u), TT_EP32_LANDING_SENTINEL);
    write_u32(api, open_tile_l1(api, chip, coord, end - 16u), TT_EP32_LANDING_SENTINEL);
}

// Random residuals, O partials, bf16 norm weights, router strips and FP32 router bias, and for the combine each user's
// 4 bf16 expert outputs, [rank][2880], and their weights.
struct OwnerData {
    std::array<std::vector<float>, owner_users> residual;
    std::array<std::array<std::vector<float>, TT_EP32_TP>, owner_users> partials;
    std::vector<float> norm_weight;
    std::vector<float> next_norm_weight;  // The combine's norm's: the next layer's input norm.
    std::vector<float> embed_norm_weight; // The embedding's norm's: the first layer's input norm.
    std::array<std::vector<uint8_t>, TT_EP32_ROUTERS> strips;
    std::vector<float> router_bias;
    std::array<std::vector<uint16_t>, owner_users> outputs;
    std::array<std::array<float, TT_EP32_TOP_K>, owner_users> output_weights;
};

OwnerData owner_data(uint32_t seed) {
    std::mt19937 random(seed);
    Ep32Normal normal(random, 1.0f);
    const auto vector = [&](size_t count, float scale, float offset) {
        std::vector<float> v(count);
        for (float &x : v) {
            x = scale * normal() + offset;
        }
        return v;
    };
    OwnerData d;
    for (uint32_t u = 0; u < owner_users; ++u) {
        d.residual[u] = vector(TT_GPT_OSS_DIM, 2.0f, 0.0f);
        for (std::vector<float> &partial : d.partials[u]) {
            partial = vector(TT_GPT_OSS_DIM, 0.35f, 0.0f);
        }
    }
    d.norm_weight = vector(TT_GPT_OSS_DIM, 0.2f, 1.0f);
    for (float &w : d.norm_weight) {
        w = bf16_to_fp32(fp32_to_bf16(w));
    }
    d.next_norm_weight = d.norm_weight;
    for (std::vector<uint8_t> &strip : d.strips) {
        strip.resize(router_strip_bytes);
        for (size_t i = 0; i < strip.size(); i += sizeof(uint16_t)) {
            const uint16_t x = fp32_to_bf16(0.05f * normal());
            strip[i] = uint8_t(x);
            strip[i + 1] = uint8_t(x >> 8);
        }
    }
    d.router_bias = vector(TT_EP32_EXPERTS, 1.0f, 0.0f);
    for (uint32_t u = 0; u < owner_users; ++u) {
        for (float x : vector(TT_EP32_TOP_K * TT_GPT_OSS_DIM, 1.5f, 0.0f)) {
            d.outputs[u].push_back(fp32_to_bf16(x));
        }
        std::vector<float> logits = vector(TT_EP32_TOP_K, 1.0f, 0.0f);
        float total = 0.0f;
        for (float &x : logits) {
            total += x = std::exp(x);
        }
        for (uint32_t k = 0; k < TT_EP32_TOP_K; ++k) {
            d.output_weights[u][k] = logits[k] / total;
        }
    }
    return d;
}

// The proxy's residual, norm, logits and choices for one user.
struct OwnerUser {
    std::vector<float> residual, normed, logits;
    std::vector<size_t> top4 = std::vector<size_t>(4);
    std::array<float, TT_EP32_TOP_K> weights{};
};

void owner_expected_norm(const std::vector<float> &weight, OwnerUser &e, uint32_t shards) {
    proxy_rms_norm_bf16_by(e.residual.data(), [&](size_t i) { return weight[i]; }, e.normed.data(), shards);
}

// The proxy's residual and norm after the combine: the user's weighted expert outputs onto its residual (cpu_moe).
OwnerUser owner_combine_expected(const OwnerData &d, uint32_t u, uint32_t shards) {
    OwnerUser e;
    e.residual.resize(TT_GPT_OSS_DIM);
    e.normed.resize(TT_GPT_OSS_DIM);
    std::vector<float> moe(TT_GPT_OSS_DIM);
    proxy_moe_reduce_down4(d.outputs[u].data(), d.output_weights[u], moe.data());
    for (size_t i = 0; i < TT_GPT_OSS_DIM; ++i) {
        e.residual[i] = proxy_add_residual_value(moe[i], d.residual[u][i]);
    }
    owner_expected_norm(d.next_norm_weight, e, shards);
    return e;
}

OwnerUser owner_expected(const OwnerData &d, uint32_t u, uint32_t shards) {
    OwnerUser e;
    e.residual.resize(TT_GPT_OSS_DIM);
    e.normed.resize(TT_GPT_OSS_DIM);
    for (size_t i = 0; i < TT_GPT_OSS_DIM; ++i) {
        e.residual[i] = d.residual[u][i];
        for (const std::vector<float> &partial : d.partials[u]) {
            e.residual[i] = proxy_make_residual_value(e.residual[i], partial[i]);
        }
    }
    owner_expected_norm(d.norm_weight, e, shards);
    std::vector<uint32_t> b_values(TT_GPT_OSS_DIM);
    make_proxy_b_values(e.normed.data(), TT_MVMUL_K_TILES, b_values.data());
    for (uint32_t r = 0; r < TT_EP32_ROUTERS; ++r) {
        uint32_t chain[TT_MVMUL_TILE_DIM];
        ep32_strip_chain(TT_EP32_WEIGHTS_BF16, d.strips[r].data(), TT_MVMUL_K_TILES, b_values.data(), chain);
        for (uint32_t i = 0; i < TT_MVMUL_TILE_DIM; ++i) {
            const uint32_t bias = std::bit_cast<uint32_t>(d.router_bias[r * TT_MVMUL_TILE_DIM + i]);
            e.logits.push_back(std::bit_cast<float>(pack_l1_acc_fp32_proxy(bias, dst_decode_fp32_proxy(chain[i]))));
        }
    }
    proxy_select_top4(e.logits, e.top4, e.weights);
    return e;
}

// Shard s's range of the 2880 values, of `shards`, as [first, end).
std::pair<uint32_t, uint32_t> owner_range(uint32_t s, uint32_t shards) {
    return {tt_residual_block_bound(s, shards) * TT_MVMUL_TILE_DIM,
            tt_residual_block_bound(s + 1u, shards) * TT_MVMUL_TILE_DIM};
}

// Where vector v of shard s's grid is (TtEp32NormVector).
uint32_t owner_vector_addr(uint32_t s, uint32_t v) {
    const auto [first, end] = owner_range(s, TT_EP32_NORM_SHARDS);
    return owner_vectors_addr + v * tt_ep32_norm_stride((end - first) / 64u);
}

// The first residual vector of wave w of `waves` (TtEp32NormJob residual_vector): past one wave, a pair a wave.
uint32_t owner_wave_residual(uint32_t waves, uint32_t w) {
    return waves > 1u ? TT_EP32_NORM_VECTORS + 2u * w : TT_EP32_NORM_RESIDUAL;
}

// What a norm job adds to its residuals (TtEp32NormJob): the TP group's O partials, the expert outputs, or nothing,
// the residuals being the users' rows of the embedding.
enum class NormInput {
    partials,
    combine,
    embed
};

// Shard s's range of `values`, with the free block after it (TtEp32NormJob).
std::vector<float> owner_padded_range(uint32_t s, const std::vector<float> &values) {
    const auto [first, end] = owner_range(s, TT_EP32_NORM_SHARDS);
    std::vector<float> padded(values.begin() + first, values.begin() + end);
    padded.resize(padded.size() + 64u);
    return padded;
}

// Shard s's range of `values` into vector v on its norm worker `coord`.
void write_owner_range(TtSimApi &api, size_t chip, uint32_t coord, uint32_t s, uint32_t v,
                       const std::vector<float> &values) {
    const std::vector<float> padded = owner_padded_range(s, values);
    write_tile_bytes(api, chip, coord, owner_vector_addr(s, v), padded.data(), padded.size() * sizeof(float));
}

// Pair p's users' residuals, O partials (with `partials`) and norm weights on shard s of its norm workers, `coords`,
// each range followed by a zero block, the weights loaded from DRAM before the job the caller adds next, and its job,
// its pair at pair_addr with shard 0's other ranges armed; with `combine` the expert outputs and weights go to
// owner_moe_addr.
TtEp32NormJob load_owner_norm(TtSimApi &api, size_t chip, const std::vector<uint32_t> &coords, uint32_t s,
                              const OwnerData &d, uint32_t p, uint32_t nonce, NormInput input, uint32_t pair_addr,
                              Ep32Programs &programs) {
    const uint32_t coord = coords[s];
    hold_ep32_worker(api, chip, coord);
    TtEp32NormJob job{};
    job.nonce = nonce;
    job.kind = TT_EP32_KIND_NORM;
    job.shard = s;
    std::copy(coords.begin(), coords.end(), job.shard_coord);
    job.sums_addr = owner_sums_addr;
    const std::vector<uint8_t> zeros(TT_EP32_NORM_SHARDS * TT_EP32_FLAG_STRIDE);
    write_tile_bytes(api, chip, coord, owner_sums_addr, zeros.data(), zeros.size());
    job.vectors_addr = owner_vectors_addr;
    job.count_addr = owner_count_addr;
    write_u32(api, open_tile_l1(api, chip, coord, owner_count_addr), 0u);
    const auto padded_range = [&](const std::vector<float> &values) { return owner_padded_range(s, values); };
    const auto write_range = [&](uint32_t v, const std::vector<float> &values) {
        write_owner_range(api, chip, coord, s, v, values);
    };
    for (uint32_t u = 0; u < 2u; ++u) {
        write_range(TT_EP32_NORM_RESIDUAL + u, d.residual[2u * p + u]);
        for (uint32_t k = 0; k < TT_EP32_TP && input == NormInput::partials; ++k) {
            write_range(TT_EP32_NORM_PARTIALS + 2u * k + u, d.partials[2u * p + u][k]);
        }
    }
    const auto [weights, vector] = input == NormInput::partials ? std::pair{&d.norm_weight, TT_EP32_NORM_WEIGHTS}
                                   : input == NormInput::combine
                                       ? std::pair{&d.next_norm_weight, TT_EP32_NORM_NEXT_WEIGHTS}
                                       : std::pair{&d.embed_norm_weight, TT_EP32_NORM_EMBED_WEIGHTS};
    const std::vector<float> range = padded_range(*weights);
    add_ep32_load(programs, coord, owner_vector_addr(s, vector), range.data(), uint32_t(range.size() * sizeof(float)));
    if (input == NormInput::combine) {
        job.moe_addr = owner_moe_addr;
    }
    job.pair_addr = pair_addr;
    job.scratch_addr = owner_scratch_addr;
    for (uint32_t r = 1; s == 0 && r < TT_EP32_NORM_SHARDS; ++r) {
        arm_landing(api, chip, coord,
                    pair_addr + tt_residual_block_bound(r + 1u, TT_EP32_NORM_SHARDS) * 2u * TT_MVMUL_TILE_DIM *
                                    uint32_t(sizeof(uint16_t)));
    }
    return job;
}

// Pair p's users' expert outputs whole on `land` from land_addr, [user][rank][2880] bf16, as the combine lands them,
// and the record of them that the spread job leaves each of the pair's norm workers, `coords` (TtEp32NormJob moe_addr).
void write_owner_moe(TtSimApi &api, size_t chip, const std::vector<uint32_t> &coords, const OwnerData &d, uint32_t p,
                     uint32_t land, uint32_t land_addr, uint32_t nonce) {
    TtEp32CombineRecord record{};
    for (uint32_t j = 0; j < 2u; ++j) {
        const uint32_t u = 2u * p + j;
        for (uint32_t k = 0; k < TT_EP32_TOP_K; ++k) {
            record.weight[j][k] = d.output_weights[u][k];
            record.row_addr[j][k] = land_addr + (j * TT_EP32_TOP_K + k) * TT_GPT_OSS_DIM * uint32_t(sizeof(uint16_t));
            write_tile_bytes(api, chip, land, record.row_addr[j][k], d.outputs[u].data() + k * TT_GPT_OSS_DIM,
                             TT_GPT_OSS_DIM * sizeof(uint16_t));
        }
        record.line[j][0] = nonce;
        record.line[j][1] = land;
    }
    for (uint32_t coord : coords) {
        write_tile_bytes(api, chip, coord, owner_moe_addr, &record, sizeof(record));
    }
}

// Pair p's residuals (from vector residual_vector, TtEp32NormJob) and with `normed` its norms at pair_addr, each
// shard's range on its norm worker of `coords`, against the proxy.
void check_owner_norm(TtSimApi &api, size_t chip, const std::vector<uint32_t> &coords,
                      const std::array<OwnerUser, owner_users> &want, uint32_t p, uint32_t residual_vector, bool normed,
                      uint32_t pair_addr, const std::string &bench) {
    const uint32_t shards = uint32_t(coords.size());
    std::vector<uint16_t> pair(owner_pair_bytes / sizeof(uint16_t));
    for (uint32_t s = 0; s < shards; ++s) {
        const uint32_t first = tt_residual_block_bound(s, shards) * 2u * TT_MVMUL_TILE_DIM;
        const uint32_t end = tt_residual_block_bound(s + 1u, shards) * 2u * TT_MVMUL_TILE_DIM;
        read_tile_bytes(api, chip, coords[s], pair_addr + first * sizeof(uint16_t), pair.data() + first,
                        (end - first) * sizeof(uint16_t));
    }
    for (uint32_t u = 0; u < 2u; ++u) {
        const OwnerUser &e = want[2u * p + u];
        std::vector<float> got(TT_GPT_OSS_DIM);
        for (uint32_t s = 0; s < shards; ++s) {
            const auto [first, end] = owner_range(s, shards);
            read_tile_bytes(api, chip, coords[s], owner_vector_addr(s, residual_vector + u), got.data() + first,
                            (end - first) * sizeof(float));
        }
        for (size_t i = 0; i < TT_GPT_OSS_DIM; ++i) {
            const uint16_t norm = pair[(i / TT_MVMUL_TILE_DIM * 2u + u) * TT_MVMUL_TILE_DIM + i % TT_MVMUL_TILE_DIM];
            if (std::bit_cast<uint32_t>(got[i]) != std::bit_cast<uint32_t>(e.residual[i]) ||
                (normed && norm != fp32_to_bf16(e.normed[i]))) {
                throw std::runtime_error(bench + ": user " + std::to_string(2u * p + u) + " value " +
                                         std::to_string(i) + " has residual " + std::to_string(got[i]) + " and norm " +
                                         std::to_string(bf16_to_fp32(norm)) + ", the proxy " +
                                         std::to_string(e.residual[i]) + " and " + std::to_string(e.normed[i]));
            }
        }
    }
}

// One chip's owner workers: norm workers at rows 2 to 9 of the first worker columns, shard s of pair p the
// (p * TT_EP32_NORM_SHARDS + s)th in column-major order, and routers at rows 2 to 9 of the next column, so they are one
// broadcast rectangle. User u's top 4 is chosen by shard u % 2 of pair u / 2.
struct OwnerChip {
    size_t chip = 0;
    std::array<std::vector<uint32_t>, owner_pairs> norm_coords;
    std::vector<uint32_t> router_coords;
    uint32_t router_x = 0;
};

// The chip's norm workers in pair and shard order.
std::vector<uint32_t> owner_norm_workers(const OwnerChip &c) {
    std::vector<uint32_t> norms;
    for (const std::vector<uint32_t> &pair : c.norm_coords) {
        norms.insert(norms.end(), pair.begin(), pair.end());
    }
    return norms;
}

OwnerChip plan_owner_chip(size_t chip, const std::vector<TensixWorker> &workers) {
    constexpr uint32_t rows = TT_EP32_ROUTERS, norm_columns = owner_pairs * TT_EP32_NORM_SHARDS / rows;
    static_assert(owner_pairs * TT_EP32_NORM_SHARDS % rows == 0);
    const auto has = [&](uint32_t coord) {
        return std::any_of(workers.begin(), workers.end(), [&](const TensixWorker &w) { return w.coord == coord; });
    };
    std::vector<uint32_t> columns;
    for (const TensixWorker &w : workers) {
        if (columns.size() <= norm_columns && !ep32_holds(columns, w.coord & 63u)) {
            columns.push_back(w.coord & 63u);
        }
    }
    OwnerChip o;
    o.chip = chip;
    std::vector<uint32_t> coords;
    for (uint32_t p = 0; p < owner_pairs && columns.size() > norm_columns; ++p) {
        for (uint32_t s = 0; s < TT_EP32_NORM_SHARDS; ++s) {
            const uint32_t at = p * TT_EP32_NORM_SHARDS + s;
            o.norm_coords[p].push_back(columns[at / rows] | (2u + at % rows) << 6);
            coords.push_back(o.norm_coords[p].back());
        }
    }
    o.router_x = columns.size() > norm_columns ? columns[norm_columns] : 0u;
    for (uint32_t r = 0; r < TT_EP32_ROUTERS; ++r) {
        o.router_coords.push_back(o.router_x | (2u + r) << 6);
        coords.push_back(o.router_coords.back());
    }
    if (!o.router_x || !std::all_of(coords.begin(), coords.end(), has)) {
        throw std::runtime_error("owner: needs rows 2 to " + std::to_string(1u + rows) + " of " +
                                 std::to_string(norm_columns + 1u) + " worker columns");
    }
    return o;
}

// Pair p's norm workers as a broadcast rectangle on NoC 1: their column's rows from 2 (plan_owner_chip).
uint32_t owner_norm_rect(const OwnerChip &o, uint32_t p) {
    static_assert(TT_EP32_NORM_SHARDS == TT_EP32_ROUTERS);
    const uint32_t x = o.norm_coords[p][0] & 63u;
    return tt_noc_rect(1u, x, 2u, x, 1u + TT_EP32_NORM_SHARDS);
}

// A norm worker's writes of its outputs and the counts that follow (TtEp32NormJob), by pair and shard.
struct OwnerSends {
    std::vector<TtEp32Send> sends;
    std::vector<TtEp32Count> counts;
    uint32_t go_addr = 0;     // Where the worker waits for its gate's go (TtEp32GateJob), or 0.
    TtEp32Count rows_count{}; // With a coord, the sized dispatch's planner (TtEp32NormJob rows_addr).
    uint32_t rows_nonce = 0;
    TtEp32Count top4{}; // With a coord, where a chooser's top 4 goes (TtEp32NormJob top4_coord), and its count.
    uint32_t top4_count_addr = 0;
    uint32_t top4_wave = 0; // Past one wave, how far apart each wave's top 4 and count are.
};
using OwnerSendLists = std::array<std::array<OwnerSends, TT_EP32_NORM_SHARDS>, owner_pairs>;

// Every owner worker's data, and their jobs to `programs`: this chip is the TP group's tp_index, shard s of pair p
// waits for local_counts[p][s] of its O workers and then sends sends[p][s]. Past one wave, each wave's users
// (`waves`, their weights the first's) take a wave range: a norm job's residuals are wave w's pair of vectors from
// TT_EP32_NORM_VECTORS (TtEp32NormJob residual_vector) and its nonce one a wave on.
void load_owner_chip(TtSimApi &api, const OwnerChip &o, std::span<const OwnerData> waves, uint32_t nonce,
                     uint32_t tp_index,
                     const std::array<std::array<uint32_t, TT_EP32_NORM_SHARDS>, owner_pairs> &local_counts,
                     const OwnerSendLists &sends, Ep32Programs &programs) {
    const size_t chip = o.chip;
    const OwnerData &d = waves[0];
    const uint32_t count = uint32_t(waves.size());
    if (count > 1u && owner_vectors_addr + (TT_EP32_NORM_VECTORS + 2u * count) * tt_ep32_norm_stride(owner_max_blocks) >
                          TT_EP32_INPUT_END) {
        throw std::runtime_error("owner: " + std::to_string(count) + " waves' residuals pass the vectors' region");
    }
    for (uint32_t r = 0; r < TT_EP32_ROUTERS; ++r) {
        const uint32_t coord = o.router_coords[r];
        hold_ep32_worker(api, chip, coord);
        add_ep32_load(programs, coord, router_strip_addr, d.strips[r].data(), router_strip_bytes);
        std::vector<float> bias;
        for (uint32_t t = 0; t < TT_EP32_TOKEN_BLOCK; ++t) {
            bias.insert(bias.end(), d.router_bias.begin() + r * 16u, d.router_bias.begin() + (r + 1u) * 16u);
        }
        // The router's logits add onto its bias.
        add_ep32_wave_load(programs, coord, router_output_addr, bias.data(), uint32_t(bias.size() * sizeof(float)));
        add_ep32_arm(programs, coord, router_input_addr, owner_pairs * owner_pair_bytes, TT_EP32_PAIR_PACKET_BYTES);
        TtEp32RouterJob job{};
        job.nonce = nonce;
        job.kind = TT_EP32_KIND_ROUTER;
        job.strip = r;
        job.strip_addr = router_strip_addr;
        job.input_addr = router_input_addr;
        job.output_addr = router_output_addr;
        for (uint32_t u = 0; u < owner_users; ++u) {
            job.chooser_coord[u] = o.norm_coords[u / 2u][u % 2u];
        }
        job.logits_addr = owner_logits_addr;
        add_ep32_job(programs, coord, job);
        loop_ep32_job(programs, coord, count, {}, ep32_follows_wave_range(programs, coord));
    }
    for (uint32_t p = 0; p < owner_pairs; ++p) {
        for (uint32_t s = 0; s < TT_EP32_NORM_SHARDS; ++s) {
            TtEp32NormJob job = load_owner_norm(api, chip, o.norm_coords[p], s, d, p, nonce, NormInput::partials,
                                                owner_pair_addr, programs);
            job.tp_index = tp_index;
            job.local_count = local_counts[p][s];
            job.routers = TT_EP32_ROUTERS;
            job.router_noc = p;
            job.router_rect = tt_noc_rect(p, o.router_x, 2u, o.router_x, 1u + TT_EP32_ROUTERS);
            job.router_pair_addr = router_input_addr + p * owner_pair_bytes;
            job.chooses = s < 2u;
            job.logits_addr = owner_logits_addr;
            job.top4_addr = owner_top4_addr;
            for (uint32_t r = 1; s < 2u && r <= TT_EP32_ROUTERS; ++r) {
                arm_landing(api, chip, o.norm_coords[p][s], owner_logits_addr + r * 16u * uint32_t(sizeof(float)));
            }
            load_send_lists(api, chip, o.norm_coords[p][s], sends[p][s].sends, sends[p][s].counts, owner_send_addr,
                            owner_max_sends, owner_max_counts, job);
            job.go_addr = sends[p][s].go_addr;
            job.top4_coord = sends[p][s].top4.coord;
            job.top4_send_addr = sends[p][s].top4.addr;
            job.top4_count_addr = sends[p][s].top4_count_addr;
            const TtEp32Count rows = sends[p][s].rows_count;
            if (rows.coord) {
                job.rows_addr = ep32_counter(ep32_counter_dispatch_rows);
                job.rows_ready_addr = ep32_counter(ep32_counter_dispatch_ready);
                job.rows_nonce = sends[p][s].rows_nonce;
                job.rows_user = 2u * p;
                job.row_stage = owner_row_stage;
                job.rows_count_coord = rows.coord;
                job.rows_count_addr = rows.addr;
            }
            for (uint32_t w = 0; w < count && count > 1u; ++w) {
                for (uint32_t u = 0; u < 2u; ++u) {
                    write_owner_range(api, chip, o.norm_coords[p][s], s, owner_wave_residual(count, w) + u,
                                      waves[w].residual[2u * p + u]);
                }
            }
            job.residual_vector = owner_wave_residual(count, 0u);
            add_ep32_job(programs, o.norm_coords[p][s], job);
            loop_ep32_job(
                programs, o.norm_coords[p][s], count,
                {ep32_wave_patch(offsetof(TtEp32NormJob, nonce), TT_EP32_PATCH_NONCE, 1u),
                 ep32_wave_patch(offsetof(TtEp32NormJob, residual_vector), TT_EP32_PATCH_STEP, 2u),
                 ep32_wave_patch(offsetof(TtEp32NormJob, rows_nonce), TT_EP32_PATCH_NONCE, 1u),
                 ep32_wave_patch(offsetof(TtEp32NormJob, top4_send_addr), TT_EP32_PATCH_STEP, sends[p][s].top4_wave),
                 ep32_wave_patch(offsetof(TtEp32NormJob, top4_count_addr), TT_EP32_PATCH_STEP, sends[p][s].top4_wave)},
                ep32_follows_wave_range(programs, o.norm_coords[p][s]));
        }
    }
}

// Every residual (from vector residual_vector) and with `outputs` every norm and choice against the proxy; returns how
// many values.
size_t check_owner_chip(TtSimApi &api, const OwnerChip &o, const OwnerData &d, uint32_t residual_vector, bool outputs,
                        const std::string &bench) {
    std::array<OwnerUser, owner_users> want;
    for (uint32_t u = 0; u < owner_users; ++u) {
        want[u] = owner_expected(d, u, TT_EP32_NORM_SHARDS);
    }
    size_t checked = 0;
    for (uint32_t p = 0; p < owner_pairs; ++p) {
        check_owner_norm(api, o.chip, o.norm_coords[p], want, p, residual_vector, outputs, owner_pair_addr, bench);
        checked += (outputs ? 2u : 1u) * 2u * TT_GPT_OSS_DIM;
    }
    for (uint32_t u = 0; u < owner_users && outputs; ++u) {
        const OwnerUser &e = want[u];
        TtEp32Top4 top4;
        read_tile_bytes(api, o.chip, o.norm_coords[u / 2u][u % 2u], owner_top4_addr, &top4, sizeof(top4));
        for (uint32_t k = 0; k < TT_EP32_TOP_K; ++k) {
            const uint32_t index = top4.expert[k];
            const float weight = top4.weight[k];
            if (index != e.top4[k] || std::bit_cast<uint32_t>(weight) != std::bit_cast<uint32_t>(e.weights[k])) {
                throw std::runtime_error(bench + ": user " + std::to_string(u) + " choice " + std::to_string(k) +
                                         " is expert " + std::to_string(index) + " at " + std::to_string(weight) +
                                         ", the proxy has " + std::to_string(e.top4[k]) + " at " +
                                         std::to_string(e.weights[k]));
            }
        }
        checked += 2u * TT_EP32_TOP_K;
    }
    return checked;
}

// The owner phase on one chip, the partials the host's. Returns the span from the first start to the last end.
Ep32Run run_ep32_owner(TtSimApi &api, size_t chip, const std::vector<TensixWorker> &workers, double mhz) {
    const OwnerChip o = plan_owner_chip(chip, workers);
    const OwnerData d = owner_data(2028u);
    const uint32_t nonce = ep32_nonce();
    Ep32Programs programs;
    load_owner_chip(api, o, std::span(&d, 1u), nonce, 0u, {}, {}, programs);
    Ep32Run run = run_ep32_chip(api, chip, programs, mhz, "owner bench");
    run.checked = check_owner_chip(api, o, d, TT_EP32_NORM_RESIDUAL, true, "owner bench");
    return run;
}

// The combine on one chip's norm workers, the expert outputs and weights the host's. Returns the span from the first
// start to the last end.
Ep32Run run_ep32_owner_combine(TtSimApi &api, size_t chip, const std::vector<TensixWorker> &workers, double mhz) {
    const OwnerChip o = plan_owner_chip(chip, workers);
    const OwnerData d = owner_data(2028u);
    const uint32_t nonce = ep32_nonce();
    Ep32Programs programs;
    for (uint32_t p = 0; p < owner_pairs; ++p) {
        for (uint32_t s = 0; s < TT_EP32_NORM_SHARDS; ++s) {
            add_ep32_job(programs, o.norm_coords[p][s],
                         load_owner_norm(api, chip, o.norm_coords[p], s, d, p, nonce, NormInput::combine,
                                         owner_pair_addr, programs));
        }
        hold_ep32_worker(api, chip, o.router_coords[0]);
        write_owner_moe(api, chip, o.norm_coords[p], d, p, o.router_coords[0],
                        TT_EP32_INPUT_ADDR + p * 2u * TT_EP32_TOP_K * TT_GPT_OSS_DIM * uint32_t(sizeof(uint16_t)),
                        nonce);
    }
    Ep32Run run = run_ep32_chip(api, chip, programs, mhz, "combine bench");
    std::array<OwnerUser, owner_users> want;
    for (uint32_t u = 0; u < owner_users; ++u) {
        want[u] = owner_combine_expected(d, u, TT_EP32_NORM_SHARDS);
    }
    for (uint32_t p = 0; p < owner_pairs; ++p) {
        check_owner_norm(api, chip, o.norm_coords[p], want, p, TT_EP32_NORM_RESIDUAL, true, owner_pair_addr,
                         "combine bench");
        run.checked += 2u * 2u * TT_GPT_OSS_DIM;
    }
    return run;
}

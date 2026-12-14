// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// EP32 composition bench: phases chained on device in one launch,
// each worker running its roles as one program (ep32.h). One chip's TP8 attention for the ring's users, 32 a wave:
// qkv writes each user's q to its pair's first merger and appends its new K and V rows in DRAM, then counts in at a
// gate (a hub job broadcasting only its ready flag) that starts the attention readers on the wave; the mergers count
// into the O hub, whose broadcast feeds the O projection. No host step between them. qkv's q, every attention partial
// and output, and every O output are checked against the proxy, the attention's computed from qkv's q, K and V.
// Included by tt_backend.cpp after tt_ep32_qkv.cpp.

// The layer's attention side (tt_ep32_l1.cpp maps every role's regions): the attention readers' stages and the
// mergers' q end below O's input, O's strips below qkv's input; in the output region, above the MoE readers' biases,
// the readers' partial slots and ready flags, then qkv's outputs, O's and the RS8 pieces.
constexpr OLayout compose_o_layout{0xA0000u, 0xA0000u + o_input_bytes, 0x173000u};
constexpr QkvLayout compose_qkv_layout = qkv_layout_from(0xB8000u, 0x172000u, 1u);
constexpr uint32_t compose_gate_count = ep32_counter(ep32_counter_gate);
static_assert(o_layout_fits(compose_o_layout) && qkv_layout_fits(compose_qkv_layout));
static_assert(attn_stream_stages + 2u * TT_EP32_ATTN_STAGE_BYTES <= compose_o_layout.input &&
              attn_merge_one_wave.end() <= compose_o_layout.input);
static_assert(compose_o_layout.strips + TT_EP32_O_STRIPS_BYTES <= compose_qkv_layout.input);
static_assert(attn_stream_ready_end <= compose_qkv_layout.out &&
              compose_qkv_layout.pack + 2u * qkv_array_bytes <= compose_o_layout.output);

// Past one wave the mergers' layout ends above compose_o_layout's input, so O's two input buffers, its strips, and
// qkv's input and strip follow it, then every wave's input on the O hub; qkv's outputs of every wave go below the
// attention's partials, the rest of the output region as for one wave.
struct ComposeLayout {
    OLayout o;
    QkvLayout qkv;
    uint32_t hub_input;
};
// Past one wave a worker's O jobs take o_blocks outputs, above the RS8 piece and gate stage.
constexpr OLayout compose_wave_o_layout{0xBA000u, 0xBA000u + 2u * o_input_bytes, 0x176000u};
constexpr QkvLayout compose_wave_qkv_layout =
    qkv_layout_from(compose_wave_o_layout.strips + TT_EP32_O_STRIPS_BYTES, 0x16B800u, TT_EP32_ATTN_WAVES);
constexpr uint32_t compose_wave_hub_input = compose_wave_qkv_layout.strip + qkv_strip_bytes;
static_assert(o_layout_fits(compose_wave_o_layout) && qkv_layout_fits(compose_wave_qkv_layout) &&
              compose_wave_qkv_layout.pack + 2u * qkv_array_bytes <= attn_stream_partials);
static_assert(attn_merge_layout(TT_EP32_ATTN_WAVES).end() <= compose_wave_o_layout.input &&
              compose_wave_hub_input + TT_EP32_ATTN_WAVES * o_input_bytes <= TT_EP32_INPUT_END &&
              compose_wave_o_layout.output + o_blocks * o_job_bytes <= ep32_counters_addr);

ComposeLayout compose_layout(uint32_t waves) {
    if (waves == 1u) {
        return {compose_o_layout, compose_qkv_layout, compose_o_layout.input};
    }
    return {compose_wave_o_layout, compose_wave_qkv_layout, compose_wave_hub_input};
}

// O's workers past one wave, in the order they take its jobs: the mergers, whose wave range O joins, then the workers
// with no job spanning the waves, then the readers, whose O waves wait for their stream to end.
std::vector<TensixWorker> compose_o_hosts(const AttnChip &c, const std::vector<TensixWorker> &workers) {
    std::vector<TensixWorker> hosts = workers;
    std::stable_partition(hosts.begin(), hosts.end(),
                          [&](const TensixWorker &w) { return !ep32_holds(c.coords, w.coord); });
    std::stable_partition(hosts.begin(), hosts.end(),
                          [&](const TensixWorker &w) { return ep32_holds(c.merger_coords, w.coord); });
    return hosts;
}

// The qkv and O weights' bytes, each read once.
double compose_weights_floor_us() {
    const double bytes = double(4u * qkv_heads + 8u) * qkv_strip_bytes + double(o_strips) * o_strip_bytes;
    return bytes / (bh_dram_gbps * 1e3);
}

// O's K tile `tile` as head * 4 + dim tile of the TP group's heads, the order of the model's O weights: the merger of
// head group g packs dim tile d of head h of the group as K tile 16 g + 4 d + h (TT_EP32_ATTN_MERGE_OUT_BYTES).
uint32_t compose_o_head_tile(uint32_t tile) {
    constexpr uint32_t group_heads = TT_EP32_ATTN_GROUP_HEADS, dims = attn_dim_tiles;
    const uint32_t g = tile / (dims * group_heads), d = tile / group_heads % dims, h = tile % group_heads;
    return (g * group_heads + h) * dims + d;
}

// The users' attention outputs as O's input rows (compose_o_head_tile), from attn_output_proxy's [4 dim tiles][8
// heads][16].
std::vector<uint16_t> compose_o_rows(const AttnUsers &d) {
    std::vector<uint16_t> rows(size_t(d.users) * o_k);
    for (uint32_t u = 0; u < d.users; ++u) {
        for (uint32_t tile = 0; tile < TT_EP32_O_K_TILES; ++tile) {
            const uint32_t n = compose_o_head_tile(tile), head = n / attn_dim_tiles, dim = n % attn_dim_tiles;
            std::memcpy(&rows[size_t(u) * o_k + tile * 16u], &d.outputs[u][(dim * attn_heads + head) * 16u],
                        16u * sizeof(uint16_t));
        }
    }
    return rows;
}

// qkv's q and new K and V rows per user, wave by wave, as the attention takes them.
std::vector<AttnNewest> compose_newest(const std::vector<QkvExpected> &waves) {
    constexpr size_t q_values = qkv_heads * TT_GPT_OSS_HEAD_SIZE, head = TT_GPT_OSS_HEAD_SIZE;
    std::vector<AttnNewest> newest;
    for (const QkvExpected &x : waves) {
        for (uint32_t u = 0; u < qkv_users; ++u) {
            AttnNewest n;
            n.q.assign(x.q_rounded.begin() + u * q_values, x.q_rounded.begin() + (u + 1u) * q_values);
            n.k.assign(x.k.begin() + u * head, x.k.begin() + (u + 1u) * head);
            n.v.assign(x.v.begin() + u * head, x.v.begin() + (u + 1u) * head);
            newest.push_back(std::move(n));
        }
    }
    return newest;
}

struct ComposeRun {
    double us = 0;           // From the first start to the last end.
    double qkv_us = 0;       // From the first start to the last producer's end.
    double gate_us = 0;      // From then to the gate's end, which can come first: a producer ends once its count
                             // is acknowledged.
    double attention_us = 0; // From then to the last merger's end.
    double o_us = 0;         // From then to the last O worker's end.
    double floor_us = 0;     // The KV's bytes; the weights and the readers' prefetch load before the start.
    size_t checked = 0;
};

// The latest end (ep32.h, TT_EP32_ENDS_ADDR) of a job of `kind` on the workers at `coords`, and no earlier than
// `after`.
uint32_t compose_last_end(TtSimApi &api, size_t chip, const std::vector<uint32_t> &coords, const Ep32Programs &programs,
                          uint32_t kind, uint32_t after) {
    uint32_t latest = after;
    for (uint32_t coord : coords) {
        const std::vector<std::vector<uint8_t>> &jobs = programs.at(coord).jobs;
        const std::vector<uint32_t> ends = read_ep32_ends(api, chip, coord, jobs.size());
        for (size_t i = 0; i < jobs.size(); ++i) {
            if (ep32_job_kind(jobs[i]) == kind && int32_t(ends[i] - latest) > 0) {
                latest = ends[i];
            }
        }
    }
    return latest;
}

// Each user's q as qkv left it on its pair's first merger, wave by wave, against the proxy; returns how many values.
size_t check_compose_q(TtSimApi &api, const AttnChip &c, const std::vector<QkvExpected> &want) {
    std::vector<uint16_t> got(qkv_q_user_bytes / sizeof(uint16_t));
    for (uint32_t w = 0; w < c.waves; ++w) {
        for (uint32_t u = 0; u < qkv_users; ++u) {
            read_tile_bytes(api, c.chip, c.mergers[u / 2u][0], c.merge.q(w, u % 2u), got.data(), qkv_q_user_bytes);
            for (size_t i = 0; i < got.size(); ++i) {
                const uint16_t expect = want[w].q[u * got.size() + i];
                if (got[i] != expect) {
                    throw std::runtime_error("compose: user " + std::to_string(w * qkv_users + u) + "'s q value " +
                                             std::to_string(i) + " is " + std::to_string(bf16_to_fp32(got[i])) +
                                             ", the proxy has " + std::to_string(bf16_to_fp32(expect)));
                }
            }
        }
    }
    return size_t(c.waves) * qkv_users * got.size();
}

// The gate, wave by wave: once every qkv producer has counted in, its ready flag (the nonce) to every worker's
// attn_stream_ready, both a counter and a flag on from the wave before's.
void add_compose_gate(Ep32Programs &programs, const AttnChip &c, uint32_t nonce,
                      const std::vector<TensixWorker> &workers) {
    const auto [rect, tiles] = ep32_worker_rect(workers);
    TtEp32HubJob gate{};
    gate.nonce = nonce;
    gate.kind = TT_EP32_KIND_HUB;
    gate.count = qkv_producers;
    gate.count_addr = compose_gate_count;
    gate.parts = 1u;
    gate.ready_flags = 1u;
    gate.ready_addr = attn_stream_ready;
    gate.rect = rect;
    gate.tiles = tiles;
    // Past one wave the gate broadcasts beside the other waves' hubs.
    gate.reserve = c.waves > 1u;
    add_ep32_job(programs, c.gate, gate);
    loop_ep32_job(programs, c.gate, c.waves,
                  {ep32_wave_patch(offsetof(TtEp32HubJob, count_addr), TT_EP32_PATCH_STEP, TT_EP32_FLAG_STRIDE),
                   ep32_wave_patch(offsetof(TtEp32HubJob, ready_addr), TT_EP32_PATCH_STEP, TT_EP32_FLAG_STRIDE)},
                  false);
}

// What qkv writes, cleared so that only its writes can make the attention match: each user's q on its pair's first
// merger and its new K and V rows in DRAM.
void clear_compose_qkv_outputs(TtSimApi &api, const AttnChip &c, const QkvChip &q) {
    const std::vector<uint16_t> no_q(2u * qkv_q_user_bytes / sizeof(uint16_t));
    for (const AttnMergers &m : c.mergers) {
        for (uint32_t w = 0; w < c.waves; ++w) {
            write_tile_bytes(api, c.chip, m[0], c.merge.q(w, 0u), no_q.data(), 2u * qkv_q_user_bytes);
        }
    }
    const std::vector<uint16_t> no_row(TT_MVMUL_TILE_DIM, qkv_kv_sentinel);
    for (const QkvKvRow &r : q.kv_rows) {
        const QkvKvAt at = qkv_kv_at(r, 0u);
        for (uint32_t kv = 0; kv < 2u; ++kv) {
            for (uint32_t dt = 0; dt < 4u; ++dt) {
                const uint32_t addr =
                    at.tile + kv * TT_EP32_ATTN_KV_BYTES + dt * TT_EP32_ATTN_TILE_BYTES + at.row * qkv_row_bytes;
                write_tile_bytes(api, c.chip, at.coord, addr, no_row.data(), qkv_row_bytes);
            }
        }
    }
}

// qkv with block b's producers in band b of whole worker rows (moe_bands), so that one broadcast reaches them, each
// user's q to its pair's first merger, its K and V rows from its first step's position on (qkv_kv_rows) and its count
// to the gate, wave by wave. The gate's worker produces none, whose gate waves would follow its qkv waves, nor those of
// `skip`, and a band's readers produce last, whose stream starts after their qkv waves.
QkvChip compose_qkv_chip(size_t chip, const std::vector<TensixWorker> &workers, const AttnChip &c,
                         const std::vector<uint32_t> &positions, bool window, const std::vector<uint32_t> &skip) {
    QkvChip q;
    q.chip = chip;
    q.layout = compose_layout(c.waves).qkv;
    std::vector<std::vector<TensixWorker>> bands = moe_bands(workers, qkv_blocks);
    for (std::vector<TensixWorker> &band : bands) {
        std::erase_if(band, [&](const TensixWorker &w) { return w.coord == c.gate || ep32_holds(skip, w.coord); });
        std::stable_partition(band.begin(), band.end(),
                              [&](const TensixWorker &w) { return !ep32_holds(c.coords, w.coord); });
        if (band.size() < qkv_producers / qkv_blocks) {
            throw std::runtime_error("qkv: chip " + std::to_string(chip) + " has a band of " +
                                     std::to_string(band.size()) + " workers, fewer than a block's producers");
        }
        for (uint32_t w = 0; w < qkv_producers / qkv_blocks; ++w) {
            q.producers.push_back(band[w].coord);
        }
    }
    for (uint32_t u = 0; u < qkv_users; ++u) {
        q.q_coord[u] = c.mergers[u / 2u][0];
        q.q_addr[u] = c.merge.q(0u, u % 2u);
    }
    q.kv_rows = qkv_kv_rows(positions, window);
    q.count_coord = c.gate;
    q.count_addr = compose_gate_count;
    q.waves = c.waves;
    q.q_stride = c.merge.q(1u, 0u) - c.merge.q(0u, 0u);
    return q;
}

// A chip's qkv, gate, attention and O of layer `layer` into `programs`, qkv's outputs cleared.
void load_compose_chip(TtSimApi &api, const QkvChip &q, const QkvData &qd, const AttnChip &c, const AttnUsers &d,
                       const OChip &o, const OData &od, const std::vector<TensixWorker> &workers, uint32_t nonce,
                       uint32_t layer, Ep32Programs &programs) {
    load_qkv_chip(api, q, qd, nonce, layer, programs);
    hold_ep32_worker(api, c.chip, c.gate);
    const std::vector<uint32_t> no_counts(c.waves * TT_EP32_FLAG_STRIDE / sizeof(uint32_t));
    write_tile_bytes(api, c.chip, c.gate, compose_gate_count, no_counts.data(), no_counts.size() * sizeof(uint32_t));
    add_compose_gate(programs, c, nonce, workers);
    load_attn_chip(api, c, d, nonce, layer, programs);
    load_o_chip(api, o, od, nonce, workers, programs);
    clear_compose_qkv_outputs(api, c, q);
}

// One chip's qkv, attention and O for `users` users at `context` positions, the O outputs checked for the last wave.
ComposeRun run_ep32_compose(TtSimApi &api, size_t chip, const std::vector<TensixWorker> &workers, uint32_t users,
                            uint32_t context, double mhz) {
    const std::vector<uint32_t> contexts = attn_bench_contexts(users, context, false, false);
    QkvData qd = qkv_data(2030u);
    qkv_set_contexts(qd, contexts);
    AttnChip c = plan_attn_chip(chip, workers, contexts, {});
    const ComposeLayout l = compose_layout(c.waves);
    std::vector<QkvExpected> qx;
    for (uint32_t w = 0; w < c.waves; ++w) {
        qx.push_back(qkv_expected(qd, w));
    }
    const AttnUsers d = attn_users(contexts, compose_newest(qx));
    c.o_input = l.hub_input;
    OData od = o_data(2031u);
    const std::vector<uint16_t> rows = compose_o_rows(d);
    od.rows.assign(rows.end() - ptrdiff_t(o_users) * o_k, rows.end());
    OChip o = plan_o_chip(chip, c.o_hub, compose_o_hosts(c, workers), l.o, c.waves > 1u ? o_blocks : 1u);
    o.waves = c.waves;
    o.hub_input = l.hub_input;
    const QkvChip q = compose_qkv_chip(chip, workers, c, qd.positions, false, {});
    const uint32_t nonce = ep32_nonce();
    Ep32Programs programs;
    load_compose_chip(api, q, qd, c, d, o, od, workers, nonce, 0u, programs);
    const Ep32Run span = run_ep32_chip(api, chip, programs, mhz, "compose bench");
    const uint32_t qkv_end = compose_last_end(api, chip, q.producers, programs, TT_EP32_KIND_QKV, span.start);
    const uint32_t gate_end = compose_last_end(api, chip, {c.gate}, programs, TT_EP32_KIND_HUB, span.start);
    const uint32_t attention_end =
        compose_last_end(api, chip, c.merger_coords, programs, TT_EP32_KIND_ATTN_MERGE, gate_end);
    const uint32_t o_end = compose_last_end(api, chip, o.workers, programs, TT_EP32_KIND_O, attention_end);
    ComposeRun run;
    run.us = double(span.end - span.start) / mhz;
    run.qkv_us = double(qkv_end - span.start) / mhz;
    run.gate_us = double(int32_t(gate_end - qkv_end)) / mhz;
    run.attention_us = double(attention_end - gate_end) / mhz;
    run.o_us = double(o_end - attention_end) / mhz;
    run.floor_us = attn_stream_floor_us(contexts);
    run.checked = check_compose_q(api, c, qx) + check_attn_chip(api, c, d) + check_o_chip(api, o, od);
    return run;
}

// RS8 from O to the owner phase in every 4 x 2 block at once: each chip's O workers write their
// outputs into the Ethernet pieces of the transfer engine, one per (destination shard, source chip), each gathered on a
// worker of its own that sends it whole into its first end's slot (TtEp32GatherJob); this chip's own users' slices go
// straight into its norm shards, which count them. The engine lands each piece with its tail in the shard's grid, and
// the owner phase runs on the 8 partials. Every O output, residual, norm and choice is checked against the proxy.

// O's regions clear of the owner phase's: its norm grid from owner_vectors_addr, and its pair, logits, choices, sums,
// combine record and send lists from TT_EP32_OUTPUT_ADDR.
constexpr uint32_t rs8_max_blocks = owner_max_blocks;
static_assert(compose_o_layout.strips + TT_EP32_O_STRIPS_BYTES <= owner_vectors_addr &&
              owner_send_end <= compose_o_layout.output);
// A gathering worker's piece, after O's outputs and lists.
constexpr uint32_t rs8_piece_addr = 0x174000u;
constexpr uint32_t rs8_piece_bytes = 0x1000u;
constexpr uint32_t rs8_gather_count = ep32_counter(ep32_counter_rs8_gather);
static_assert(compose_o_layout.output + TT_EP32_O_OUT_BYTES + o_lists_bytes <= rs8_piece_addr &&
              tt_ep32_norm_stride(rs8_max_blocks) + rs8_max_blocks * 256u + TT_XFER_TAIL_BYTES <= rs8_piece_bytes &&
              rs8_piece_addr + rs8_piece_bytes <= ep32_counters_addr);

// A chip's place in its TP group (the 4 x 2 block), the order its partials are added in: ring position, then line.
uint32_t rs8_tp_index(const EthGrid &grid, size_t chip) {
    return grid.at[chip][0] * 2u + grid.at[chip][1] % 2u;
}

struct Rs8Chip {
    std::vector<TensixWorker> workers;
    uint32_t tp = 0;
    OChip o;
    OData od;
    OwnerChip owner;
    std::array<std::array<uint32_t, TT_EP32_NORM_SHARDS>, owner_pairs> local_counts{};
    std::vector<uint32_t> gatherers; // The workers RS8's gathers take, in order (rs8_gatherers).
};

// The chip's workers in order for RS8's gathers, but those in `skip`.
std::vector<uint32_t> rs8_gatherers(const std::vector<TensixWorker> &workers, const std::vector<uint32_t> &skip) {
    std::vector<uint32_t> coords;
    for (const TensixWorker &w : workers) {
        if (!ep32_holds(skip, w.coord)) {
            coords.push_back(w.coord);
        }
    }
    return coords;
}

// A gate job's stage (TtEp32GateJob stage_addr), and how far a layer's nonces and tags step (layer_nonces).
constexpr uint32_t layer_gate_stage_addr = 0x175000u;
constexpr uint32_t layer_nonce_step = 0x10000u;

// A phase's nonce in layer `layer`: the launch's base with the phase's top bits flipped, a layer's step on.
uint32_t ep32_phase_nonce(uint32_t base, uint32_t bits, uint32_t layer) {
    return tt_nonce_add(base ^ bits, layer * layer_nonce_step);
}

// Tags a static transfer's rounds step by (TtXferConfig round_step): past its pieces', within a layer's nonces.
uint32_t wave_round_step(const XferPlan &plan, uint32_t waves, const std::string &what) {
    const uint32_t step = uint32_t(plan.pieces.size()) + 1u;
    if (ep32_nonce_low + waves * step >= layer_nonce_step) {
        throw std::runtime_error(what + ": " + std::to_string(waves) + " rounds of " + std::to_string(step) +
                                 " tags pass a layer's nonces");
    }
    return step;
}

// A size job's tags add at most TT_EP32_SIZE_MAX_ROUNDS * TT_EP32_SIZE_ROUND_TAGS to the base's low bits.
static_assert(ep32_nonce_low + TT_EP32_SIZE_MAX_ROUNDS * TT_EP32_SIZE_ROUND_TAGS < layer_nonce_step);
static_assert(rs8_piece_addr + rs8_piece_bytes <= layer_gate_stage_addr &&
              layer_gate_stage_addr + TT_EP32_GATE_STAGE_BYTES <= compose_wave_o_layout.output);

// The gate job (TtEp32GateJob) on `coord` for transfer `run` of layer `layer` of the launch, after every end of the
// chip has left transfer wait_run's result `wait_nonce` (none for TT_XFER_NONE): with `tails`, it presets the run's own
// pieces' tails on the chip, each counted; it posts the run's starts there and lets the producers at `waiters` write.
TtEp32GateJob layer_gate_job(TtSimApi &api, size_t chip, uint32_t coord, const std::vector<XferRun> &runs, uint32_t run,
                             uint32_t layer, uint32_t wait_run, uint32_t wait_nonce, bool tails,
                             const std::vector<uint32_t> &waiters, uint32_t nonce) {
    TtEp32GateJob job{};
    job.nonce = nonce;
    job.kind = TT_EP32_KIND_GATE;
    job.run = run;
    job.wait_run = wait_run;
    job.wait_nonce = wait_nonce;
    job.stage_addr = layer_gate_stage_addr;
    job.go_addr = ep32_counter(ep32_counter_go);
    const XferRun &x = runs[run];
    std::vector<uint32_t> posted, others;
    for (const EthEnd &end : xfer_launch_ends(runs)) {
        if (end.chip == chip) {
            (xfer_run_end(x, end) != TT_XFER_NONE ? posted : others).push_back(end.channel);
        }
    }
    if (posted.size() + others.size() > TT_EP32_SIZE_ENDS) {
        throw std::runtime_error("gate: chip " + std::to_string(chip) + " has more than " +
                                 std::to_string(TT_EP32_SIZE_ENDS) + " ETH ends");
    }
    job.posts = uint32_t(posted.size());
    posted.insert(posted.end(), others.begin(), others.end());
    for (uint32_t channel : posted) {
        job.clock_offset[job.ends] = wall_clock_offset(api, chip, coord, eth_coord(channel));
        job.end_coord[job.ends++] = eth_coord(channel);
    }
    for (const XferOwnSlot &slot : tails ? xfer_own_slots(*x.plan, chip) : std::vector<XferOwnSlot>{}) {
        if (!x.plan->pieces[slot.piece].producers || job.tails == TT_EP32_GATE_TAILS) {
            throw std::runtime_error("gate: chip " + std::to_string(chip) + " takes up to " +
                                     std::to_string(TT_EP32_GATE_TAILS) + " own pieces, each counted");
        }
        job.tail_coord[job.tails] = slot.coord;
        job.tail_addr[job.tails] = slot.addr + slot.bytes;
        job.tail_tag[job.tails++] = xfer_tag(tt_nonce_add(x.nonce, layer * layer_nonce_step), slot.piece);
    }
    if (waiters.size() > TT_EP32_GATE_WAITERS) {
        throw std::runtime_error("gate: chip " + std::to_string(chip) + " has " + std::to_string(waiters.size()) +
                                 " producers, more than " + std::to_string(TT_EP32_GATE_WAITERS));
    }
    std::copy(waiters.begin(), waiters.end(), job.waiter_coord);
    job.waiters = uint32_t(waiters.size());
    return job;
}

// Round `round` of a transfer of `waves` rounds in loop layer `layer` (TtXferLoop): its result's nonce, the layer's
// plus round + 1 - waves (run_transfer).
uint32_t xfer_round_nonce(const XferRun &run, uint32_t layer, uint32_t waves, uint32_t round) {
    return tt_nonce_add(run.nonce, layer * layer_nonce_step + round + 1u - waves);
}

// A transfer's round on a track (TtXferLoop): transfer `run`'s round `round`.
struct XferRound {
    uint32_t run, round;
};
using XferRoundBefore = std::function<XferRound(uint32_t round)>;

// The round before transfer `run`'s round r on its track, the transfer alone in its group.
XferRoundBefore xfer_alone_before(uint32_t run) {
    return [run](uint32_t r) { return XferRound{run, r - 1u}; };
}

// The round before transfer `run`'s round r on its track, in a group of `rounds` rounds joined round by round
// (TtXferLoop joined) of `first` then `second`, which lags `lag` rounds: the group's round g runs first's round g, then
// second's round g - lag.
XferRoundBefore xfer_joined_before(uint32_t first, uint32_t second, uint32_t lag, uint32_t rounds, uint32_t run) {
    if (run == first) {
        return [=](uint32_t r) { return r - 1u >= lag ? XferRound{second, r - 1u - lag} : XferRound{first, r - 1u}; };
    }
    return [=](uint32_t r) { return r + lag < rounds ? XferRound{first, r + lag} : XferRound{second, r - 1u}; };
}

// A wave gate's waits for round w of a transfer in loop layer `layer` (TtEp32GateJob, TtXferLoop), each transfer over
// every wave: wave 0 once the chip's ends have left transfer wait_run's result `wait_nonce` (none for TT_XFER_NONE),
// and each later wave once they have left the round before it on their track, `before`. Sets the job's first wait;
// returns its patches: a round on a wave, and the run and round anew where the waits leave that.
std::vector<TtEp32WavePatch> gate_round_waits(TtEp32GateJob &job, const std::vector<XferRun> &runs, uint32_t wait_run,
                                              uint32_t wait_nonce, const XferRoundBefore &before, uint32_t layer,
                                              uint32_t waves) {
    job.wait_run = wait_run;
    job.wait_nonce = wait_nonce;
    std::vector<TtEp32WavePatch> patches{ep32_wave_patch(offsetof(TtEp32GateJob, wait_nonce), TT_EP32_PATCH_NONCE, 1u)};
    for (uint32_t w = 1; w < waves; ++w) {
        const XferRound at = before(w);
        if (w > 1u && at.run == before(w - 1u).run && at.round == before(w - 1u).round + 1u) {
            continue;
        }
        patches.push_back(ep32_wave_patch(offsetof(TtEp32GateJob, wait_run), TT_EP32_PATCH_AT(w), at.run));
        patches.push_back(ep32_wave_patch(offsetof(TtEp32GateJob, wait_nonce), TT_EP32_PATCH_NONCE_AT(w),
                                          xfer_round_nonce(runs[at.run], layer, waves, at.round)));
    }
    return patches;
}

// RS8's gate past one wave on `gate`, a wave range (TtEp32GateJob): RS8's round w (transfer `run` of `runs`, in loop
// layer `layer` of the launch) once the chip's ends have left RS8's round before it (gate_round_waits; before wave 0,
// transfer wait_run's result wait_nonce, none for TT_XFER_NONE) and its norm workers are done with the landings of the
// wave before (ep32_counter_rs8_used), which for the launch's `first` the host presets as if a wave before were done,
// so that a step's end leaves the count as its start; then the go, its nonce, to every worker.
void add_rs8_wave_gate(TtSimApi &api, size_t chip, uint32_t gate, const std::vector<TensixWorker> &workers,
                       const std::vector<XferRun> &runs, uint32_t run, uint32_t layer, uint32_t wait_run,
                       uint32_t wait_nonce, bool first, uint32_t waves, Ep32Programs &programs) {
    const uint32_t used = ep32_counter(ep32_counter_rs8_used), norms = owner_pairs * TT_EP32_NORM_SHARDS;
    hold_ep32_worker(api, chip, gate);
    if (first) {
        write_u32(api, open_tile_l1(api, chip, gate, used), norms);
    }
    TtEp32GateJob job = layer_gate_job(api, chip, gate, runs, run, layer, TT_XFER_NONE, 0u, false, {},
                                       tt_nonce_add(runs[run].nonce, layer * layer_nonce_step));
    std::vector<TtEp32WavePatch> patches =
        gate_round_waits(job, runs, wait_run, wait_nonce, xfer_alone_before(run), layer, waves);
    job.go_addr = ep32_counter(ep32_counter_rs8_go);
    std::tie(job.go_rect, job.go_tiles) = ep32_worker_rect(workers);
    job.count_addr = used;
    job.count = norms;
    add_ep32_job(programs, gate, job);
    patches.push_back(ep32_wave_patch(offsetof(TtEp32GateJob, nonce), TT_EP32_PATCH_NONCE, 1u));
    loop_ep32_job(programs, gate, waves, std::move(patches), false);
}

// A piece of RS8: shard s of pair p on chip `dest`, both users' ranges of chip `source`'s partials, and where its
// producers write it: the slot on the first end of its route.
struct Rs8Piece {
    size_t source = 0, dest = 0;
    uint32_t p = 0, s = 0;
    uint32_t channel = 0, slot = 0;
    uint32_t gatherer = 0;
    std::set<uint32_t> producers;
};

struct Rs8Run {
    double us = 0, qkv_us = 0, attention_us = 0; // The slowest chip's, from the start; 0 for a phase not run.
    double o_us = 0, gather_us = 0, eth_us = 0, norm_us = 0;
    size_t checked = 0;
};

// The shard's range of the 2880 values and its grid's vector stride.
std::tuple<uint32_t, uint32_t, uint32_t> rs8_shard(uint32_t s) {
    const auto [first, end] = owner_range(s, TT_EP32_NORM_SHARDS);
    const uint32_t blocks = (end - first) / 64u;
    if (blocks > rs8_max_blocks) {
        throw std::runtime_error("RS8: a shard of " + std::to_string(blocks) + " blocks");
    }
    return {first, end, tt_ep32_norm_stride(blocks)};
}

// RS8 over every 4 x 2 block: its pieces and their route through the engine, each O worker's sends (into c[chip].o)
// and each owner's count of its own chip's O writes (c[chip].local_counts). Each chip's workers, TP index, owner and O
// are planned.
struct Rs8Plan {
    XferPlan plan;
    std::vector<Rs8Piece> pieces;
    std::vector<std::array<size_t, TT_EP32_TP>> block_of; // Each chip's block, by TP index.
    uint32_t round_step = 0; // Past one wave, how far a wave's tags step (TtXferConfig round_step).
};

// Each piece's slot (Rs8Piece slot) again from its own stream's entry, once the plan's slots have moved.
void rs8_refresh_slots(Rs8Plan &r) {
    for (const XferStream &stream : r.plan.streams) {
        for (const XferEntry &entry : stream.entries) {
            r.pieces[entry.piece].slot = stream.feeder == TT_XFER_NONE ? entry.src : r.pieces[entry.piece].slot;
        }
    }
}

Rs8Plan plan_rs8(const EthPorts &ports, const EthGrid &grid, std::vector<Rs8Chip> &c) {
    const size_t chips = ports.size();
    Rs8Plan r;
    r.block_of.resize(chips);
    for (size_t chip = 0; chip < chips; ++chip) {
        c[chip].o.sends.resize(o_workers);
        c[chip].o.counts.resize(o_workers);
        for (size_t other = 0; other < chips; ++other) {
            if (grid.at[other][1] / 2u == grid.at[chip][1] / 2u) {
                r.block_of[chip][rs8_tp_index(grid, other)] = other;
            }
        }
    }
    XferPlan &plan = r.plan;
    std::vector<Rs8Piece> &pieces = r.pieces;
    const std::vector<std::array<size_t, TT_EP32_TP>> &block_of = r.block_of;
    plan.end_at.assign(chips * eth_channels, TT_XFER_NONE);
    std::map<std::tuple<size_t, size_t, uint32_t, uint32_t>, uint32_t> piece_at;
    for (size_t source = 0; source < chips; ++source) {
        for (size_t dest : block_of[source]) {
            for (uint32_t p = 0; p < owner_pairs && dest != source; ++p) {
                for (uint32_t s = 0; s < TT_EP32_NORM_SHARDS; ++s) {
                    const auto [first, end, stride] = rs8_shard(s);
                    const uint32_t piece = uint32_t(plan.pieces.size());
                    const std::vector<size_t> path = xfer_a2a_path(grid, true, source, dest);
                    const uint32_t lane = uint32_t(piece + source + dest) % EthGrid::lanes;
                    plan.pieces.push_back({source, dest, 0u, stride + (end - first) * 4u});
                    const uint32_t channel = eth_lane_channels(ports, path[0], path[1])[lane];
                    XferHop hop = xfer_send(plan, ports, piece, source, channel, TT_XFER_NONE);
                    const std::vector<uint32_t> &gatherers = c[source].gatherers;
                    const uint32_t gathered = uint32_t(std::count_if(
                        pieces.begin(), pieces.end(), [&](const Rs8Piece &q) { return q.source == source; }));
                    if (gathered >= gatherers.size()) {
                        throw std::runtime_error("RS8: chip " + std::to_string(source) + " has " +
                                                 std::to_string(gatherers.size()) + " workers to gather, too few");
                    }
                    pieces.push_back({source,
                                      dest,
                                      p,
                                      s,
                                      channel,
                                      plan.streams[hop.stream].entries[hop.entry].src,
                                      gatherers[gathered],
                                      {}});
                    piece_at[{source, dest, p, s}] = piece;
                    for (size_t i = 1; i + 1 < path.size(); ++i) {
                        hop = xfer_push(plan, ports, hop, eth_lane_channels(ports, path[i], path[i + 1])[lane]);
                    }
                    xfer_land(plan, hop, c[dest].owner.norm_coords[p][s],
                              owner_vectors_addr + (TT_EP32_NORM_PARTIALS + 2u * c[source].tp) * stride, true);
                }
            }
        }
    }

    // Each O worker's writes: token t of its block is ring user 16 b + t, owned by the block's chip of TP index
    // user / 4, slot user % 4 of its pairs; each strip lies in one shard's range.
    for (size_t chip = 0; chip < chips; ++chip) {
        Rs8Chip &rc = c[chip];
        for (uint32_t w = 0; w < o_workers; ++w) {
            const uint32_t b = w / o_block_workers, first_strip = w % o_block_workers * TT_EP32_O_STRIPS;
            std::set<std::pair<uint32_t, uint32_t>> counted;
            for (uint32_t t = 0; t < TT_EP32_TOKEN_BLOCK; ++t) {
                const uint32_t user = b * TT_EP32_TOKEN_BLOCK + t, k = user / owner_users;
                const uint32_t p = user % owner_users / 2u, j = user % 2u;
                const size_t dest = block_of[chip][k];
                for (uint32_t i = 0; i < TT_EP32_O_STRIPS; ++i) {
                    const uint32_t value = (first_strip + i) * TT_MVMUL_TILE_DIM;
                    uint32_t s = 0;
                    while (std::get<1>(rs8_shard(s)) <= value) {
                        ++s;
                    }
                    const auto [first, end, stride] = rs8_shard(s);
                    const uint32_t src = o_output(rc.o, w) + (i * TT_EP32_TOKEN_BLOCK + t) * 64u;
                    const uint32_t offset = j * stride + (value - first) * 4u;
                    if (dest == chip) {
                        const uint32_t coord = rc.owner.norm_coords[p][s];
                        rc.o.sends[w].push_back(
                            {src, coord, owner_vectors_addr + (TT_EP32_NORM_PARTIALS + 2u * rc.tp) * stride + offset,
                             64u});
                        if (counted.insert({coord, owner_count_addr}).second) {
                            ++rc.local_counts[p][s];
                        }
                        continue;
                    }
                    Rs8Piece &piece = pieces[piece_at.at({chip, dest, p, s})];
                    rc.o.sends[w].push_back({src, piece.gatherer, rs8_piece_addr + offset, 64u});
                    counted.insert({piece.gatherer, rs8_gather_count});
                    piece.producers.insert(rc.o.workers[w]);
                }
            }
            for (const auto &[coord, addr] : counted) {
                rc.o.counts[w].push_back({coord, addr});
            }
        }
    }
    for (XferPiece &piece : plan.pieces) {
        piece.producers = 1u;
    }
    xfer_finish(plan);
    return r;
}

// Each chip's O outputs as the proxy has them.
std::vector<std::vector<uint32_t>> rs8_o_outputs(const std::vector<Rs8Chip> &c) {
    std::vector<std::vector<uint32_t>> outputs;
    for (const Rs8Chip &rc : c) {
        outputs.push_back(o_expected(rc.od));
    }
    return outputs;
}

// Each owner's partials in `want` as the proxy has them, from every chip's O outputs `o_want`: user i of chip k's owner
// is ring user 4 k + i of every chip's.
void rs8_set_partials(const std::vector<Rs8Chip> &c, const Rs8Plan &r, const std::vector<std::vector<uint32_t>> &o_want,
                      std::vector<OwnerData> &want) {
    const size_t chips = c.size();
    const std::vector<std::array<size_t, TT_EP32_TP>> &block_of = r.block_of;
    for (size_t chip = 0; chip < chips; ++chip) {
        for (uint32_t i = 0; i < owner_users; ++i) {
            const uint32_t user = c[chip].tp * owner_users + i;
            for (uint32_t k = 0; k < TT_EP32_TP; ++k) {
                const std::vector<uint32_t> &out = o_want[block_of[chip][k]];
                std::vector<float> &partial = want[chip].partials[i][k];
                for (uint32_t v = 0; v < TT_GPT_OSS_DIM; ++v) {
                    partial[v] =
                        std::bit_cast<float>(out[(size_t(v / TT_MVMUL_TILE_DIM) * o_users + user) * TT_MVMUL_TILE_DIM +
                                                 v % TT_MVMUL_TILE_DIM]);
                }
            }
        }
    }
}

// Chip `chip`'s RS8 gather jobs, their nonce and their pieces' tags the transfer's, `xfer_nonce`, with their gate's go
// at go_addr (0 for none), and its owner phase on `want` with the other chips' partials armed, its norm workers'
// `sends` after it, into `programs`; the caller loads O.
void load_rs8_chip(TtSimApi &api, size_t chip, const Rs8Chip &rc, const Rs8Plan &r, std::span<const OwnerData> want,
                   const OwnerSendLists &sends, uint32_t nonce, uint32_t owner_nonce, uint32_t xfer_nonce,
                   uint32_t go_addr, Ep32Programs &programs) {
    const std::vector<Rs8Piece> &pieces = r.pieces;
    const XferPlan &plan = r.plan;
    for (size_t i = 0; i < pieces.size(); ++i) {
        const Rs8Piece &piece = pieces[i];
        if (piece.source != chip) {
            continue;
        }
        hold_ep32_worker(api, chip, piece.gatherer);
        write_u32(api, open_tile_l1(api, chip, piece.gatherer, rs8_gather_count), 0u);
        TtEp32GatherJob job{};
        job.nonce = xfer_nonce;
        job.kind = TT_EP32_KIND_GATHER;
        job.count_addr = rs8_gather_count;
        job.count = uint32_t(piece.producers.size());
        job.piece_addr = rs8_piece_addr;
        job.bytes = plan.pieces[i].bytes;
        job.dst_coord = eth_coord(piece.channel);
        job.dst_addr = piece.slot;
        job.tag = xfer_tag(xfer_nonce, uint32_t(i));
        job.go_addr = go_addr;
        add_ep32_job(programs, piece.gatherer, job);
        loop_ep32_job(programs, piece.gatherer, uint32_t(want.size()),
                      {ep32_wave_patch(offsetof(TtEp32GatherJob, nonce), TT_EP32_PATCH_NONCE, 1u),
                       ep32_wave_patch(offsetof(TtEp32GatherJob, tag), TT_EP32_PATCH_NONCE, r.round_step)},
                      ep32_follows_wave_range(programs, piece.gatherer));
    }
    std::vector<OwnerData> loaded(want.begin(), want.end());
    for (auto &user : loaded[0].partials) {
        for (std::vector<float> &partial : user) {
            std::fill(partial.begin(), partial.end(), std::bit_cast<float>(TT_EP32_LANDING_SENTINEL));
        }
    }
    load_owner_chip(api, rc.owner, loaded, owner_nonce, rc.tp, rc.local_counts, sends, programs);
    for (uint32_t p = 0; p < owner_pairs; ++p) {
        for (uint32_t s = 0; s < TT_EP32_NORM_SHARDS; ++s) {
            const auto [first, end, stride] = rs8_shard(s);
            for (uint32_t k = 0; k < TT_EP32_TP; ++k) {
                if (k != rc.tp) {
                    arm_landing(api, chip, rc.owner.norm_coords[p][s],
                                owner_vectors_addr + (TT_EP32_NORM_PARTIALS + 2u * k + 1u) * stride +
                                    (end - first) * 4u + TT_XFER_TAIL_BYTES);
                }
            }
        }
    }
}

// Chip `chip`'s qkv, attention, O and gathers done, from its `start`, into `run` where later than its slowest so far;
// 0 for a phase not run.
void rs8_chip_times(TtSimApi &api, size_t chip, const Rs8Chip &rc, const Ep32Programs &programs, uint32_t start,
                    double mhz, Rs8Run &run) {
    const std::vector<uint32_t> coords = ep32_program_coords(programs);
    const uint32_t o_end = compose_last_end(api, chip, rc.o.workers, programs, TT_EP32_KIND_O, start);
    const uint32_t gather_end = compose_last_end(api, chip, coords, programs, TT_EP32_KIND_GATHER, o_end);
    const uint32_t qkv_end = compose_last_end(api, chip, coords, programs, TT_EP32_KIND_QKV, start);
    const uint32_t attention_end = compose_last_end(api, chip, coords, programs, TT_EP32_KIND_ATTN_MERGE, start);
    run.qkv_us = std::max(run.qkv_us, double(qkv_end - start) / mhz);
    run.attention_us = std::max(run.attention_us, double(attention_end - start) / mhz);
    run.o_us = std::max(run.o_us, double(o_end - start) / mhz);
    run.gather_us = std::max(run.gather_us, double(gather_end - start) / mhz);
}

// Every chip's loaded programs and RS8's transfer started at once and finished; the slowest chip's O, gathers, ETH and
// norms. Past one wave RS8 runs a round a wave, which each chip's gate posts (TtEp32GateJob).
Rs8Run launch_rs8(TtSimApi &api, const std::vector<Rs8Chip> &c, const Rs8Plan &r,
                  const std::vector<Ep32Programs> &programs, uint32_t nonce, uint32_t waves, double mhz) {
    const size_t chips = c.size();
    const XferPlan &plan = r.plan;
    XferRun x{&plan, [](const XferPiece &, uint32_t) { return 0u; }, nonce};
    x.gated = waves > 1u;
    x.rounds = waves;
    x.round_step = r.round_step;
    load_xfers(api, {x}, TtXferLoop{1u, 0u, 1u, 0u, 1u, 0u, 0u, 0u, 0u});
    release_eth_ends(api, xfer_plan_ends(plan));
    const auto at = std::chrono::steady_clock::now() + std::chrono::milliseconds(100);
    const std::vector<uint32_t> starts = start_ep32_chips(api, programs, mhz, at);
    const std::vector<uint32_t> end_starts = post_xfer_starts(api, {x}, chips, mhz, at);
    check_ep32_lead(at, "RS8");

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    std::string stuck;
    Rs8Run run;
    run.eth_us = xfer_run_us(api, plan, 0u, nonce, end_starts, mhz, deadline, stuck);
    hold_eth_ends(api, xfer_plan_ends(plan));
    for (size_t chip = 0; chip < chips; ++chip) {
        const Ep32Run span = finish_ep32_chip(api, chip, programs[chip], deadline, stuck);
        if (!stuck.empty()) {
            continue;
        }
        const std::vector<uint32_t> norm_coords = owner_norm_workers(c[chip].owner);
        const uint32_t norm_end =
            compose_last_end(api, chip, norm_coords, programs[chip], TT_EP32_KIND_NORM, starts[chip]);
        rs8_chip_times(api, chip, c[chip], programs[chip], starts[chip], mhz, run);
        run.us = std::max(run.us, double(span.end - starts[chip]) / mhz);
        run.norm_us = std::max(run.norm_us, double(norm_end - starts[chip]) / mhz);
    }
    if (!stuck.empty()) {
        throw std::runtime_error("RS8: did not finish:" + stuck);
    }
    return run;
}

// O, RS8 and the owner phase over `waves` waves: each wave's O input on the hub (TtEp32HubJob), RS8 a round a wave that
// a gate on a free worker posts once the norm workers are done with the wave before's landings (ep32_counter_rs8_used)
// and lets that wave's O and gathers send, and each wave's owner phase on its own residuals. Checks every wave's
// residuals, and the last wave's O outputs, norms and choices.
Rs8Run run_ep32_rs8(TtSimApi &api, const EthPorts &ports, const EthGrid &grid, double mhz, uint32_t waves) {
    const size_t chips = ports.size();
    if (waves == 0 || waves > TT_EP32_ATTN_WAVES) {
        throw std::runtime_error("RS8: 1 to " + std::to_string(TT_EP32_ATTN_WAVES) + " waves");
    }
    const ComposeLayout l = compose_layout(waves);
    const uint32_t rs8_go = ep32_counter(ep32_counter_rs8_go), used = ep32_counter(ep32_counter_rs8_used);
    std::vector<Rs8Chip> c(chips);
    std::vector<std::vector<uint32_t>> taken(chips);
    std::vector<uint32_t> gates;
    for (size_t chip = 0; chip < chips; ++chip) {
        Rs8Chip &rc = c[chip];
        rc.workers = chip_workers(api, chip);
        rc.tp = rs8_tp_index(grid, chip);
        rc.owner = plan_owner_chip(chip, rc.workers);
        taken[chip] = rc.owner.router_coords;
        const std::vector<uint32_t> norms = owner_norm_workers(rc.owner);
        taken[chip].insert(taken[chip].end(), norms.begin(), norms.end());
        const uint32_t hub = ep32_free_workers(chip, rc.workers, taken[chip], 1u, "RS8's O hub")[0];
        // O's hosts arm a landing a wave, the routers one of their own: O on the owner's workers last.
        std::vector<TensixWorker> hosts = rc.workers;
        std::stable_partition(hosts.begin(), hosts.end(),
                              [&](const TensixWorker &w) { return !ep32_holds(taken[chip], w.coord); });
        rc.o = plan_o_chip(chip, hub, hosts, l.o, waves > 1u ? o_blocks : 1u);
        rc.o.waves = waves;
        rc.o.hub_input = l.hub_input;
        rc.o.go_addr = waves > 1u ? rs8_go : 0u;
        rc.od = o_data(2031u + uint32_t(chip));
        taken[chip].push_back(hub);
        taken[chip].insert(taken[chip].end(), rc.o.workers.begin(), rc.o.workers.end());
        // Past one wave the gate, on a worker of its own: a gather there would wait for the go only the gate sends.
        std::vector<uint32_t> own{hub};
        if (waves > 1u) {
            gates.push_back(ep32_free_workers(chip, rc.workers, taken[chip], 1u, "RS8's gate")[0]);
            own.push_back(gates.back());
        }
        rc.gatherers = rs8_gatherers(rc.workers, own);
    }
    Rs8Plan r = plan_rs8(ports, grid, c);
    r.round_step = wave_round_step(r.plan, waves, "RS8");
    // Wave w's O inputs and owners: every wave's O and owner weights the first's, its rows and residuals its own.
    std::vector<std::vector<OData>> od(waves);
    std::vector<std::vector<OwnerData>> want(waves);
    for (uint32_t w = 0; w < waves; ++w) {
        std::vector<std::vector<uint32_t>> outputs;
        for (size_t chip = 0; chip < chips; ++chip) {
            od[w].push_back(c[chip].od);
            od[w].back().rows = o_data(2031u + 100u * w + uint32_t(chip)).rows;
            outputs.push_back(o_expected(od[w].back()));
            want[w].push_back(owner_data(2028u));
            want[w].back().residual = owner_data(2028u + w).residual;
        }
        rs8_set_partials(c, r, outputs, want[w]);
    }
    const uint32_t nonce = ep32_nonce();
    std::vector<Ep32Programs> programs(chips);
    for (size_t chip = 0; chip < chips; ++chip) {
        Rs8Chip &rc = c[chip];
        load_o_chip(api, rc.o, rc.od, nonce, rc.workers, programs[chip]);
        std::vector<OwnerData> owners;
        for (uint32_t w = 0; w < waves; ++w) {
            owners.push_back(want[w][chip]);
        }
        OwnerSendLists sends;
        for (auto &pair : sends) {
            for (OwnerSends &shard : pair) {
                if (waves > 1u) {
                    shard.counts.push_back({gates[chip], used});
                }
            }
        }
        load_rs8_chip(api, chip, rc, r, owners, sends, nonce, nonce, nonce, waves > 1u ? rs8_go : 0u, programs[chip]);
        for (uint32_t w = 0; w < waves; ++w) {
            write_tile_bytes(api, chip, rc.o.hub, rc.o.hub_input + w * o_input_bytes,
                             ep32_pair_input(od[w][chip].rows, o_users, TT_EP32_O_K_TILES).data(), o_input_bytes);
            write_u32(api, open_tile_l1(api, chip, rc.o.hub, attn_o_count + w * TT_EP32_FLAG_STRIDE), o_users);
        }
        if (waves > 1u) {
            add_rs8_wave_gate(api, chip, gates[chip], rc.workers, {XferRun{&r.plan, XferWord{}, nonce}}, 0u, 0u,
                              TT_XFER_NONE, 0u, true, waves, programs[chip]);
        }
        load_ep32_programs(api, chip, programs[chip]);
    }
    Rs8Run run = launch_rs8(api, c, r, programs, nonce, waves, mhz);
    const uint32_t last = waves - 1u;
    for (size_t chip = 0; chip < chips; ++chip) {
        run.checked += check_o_chip(api, c[chip].o, od[last][chip]);
        for (uint32_t w = 0; w < waves; ++w) {
            const uint32_t residuals = owner_wave_residual(waves, w);
            run.checked += check_owner_chip(api, c[chip].owner, want[w][chip], residuals, w == last,
                                            "RS8 chip " + std::to_string(chip) + " wave " + std::to_string(w));
        }
    }
    return run;
}

// A KV head's attention for the block's users: its qkv weights and their rows, the proxy's qkv outputs, their
// attention and their sinks of its heads.
struct BlockHead {
    QkvData qd;
    QkvExpected qx;
    AttnUsers d;
    std::vector<std::vector<uint16_t>> sinks; // [user]
};

// The block's users and every chip's plan: one KV head on every chip of a ring (the benches'), or each TP index's own
// (a model's), and each chip's own O weights.
struct BlockSetup {
    std::vector<BlockHead> heads;
    std::vector<Rs8Chip> c;
    std::vector<AttnChip> attn;
    std::vector<QkvChip> q;
    Rs8Plan r;
};

const BlockHead &block_head(const BlockSetup &b, uint32_t tp) {
    if (b.heads.size() != 1u && b.heads.size() != TT_EP32_TP) {
        throw std::runtime_error("block: " + std::to_string(b.heads.size()) + " KV heads, not 1 or " +
                                 std::to_string(TT_EP32_TP));
    }
    return b.heads[b.heads.size() == 1u ? 0u : tp];
}

// The benches' block head: qkv_data(seed) with the benches' sinks.
BlockHead bench_block_head(uint32_t seed) {
    return {qkv_data(seed), {}, {}, attn_bench_sinks(qkv_users)};
}

// The block with `heads`' weights and each chip's O weights `o`, planned at the benches' contexts; its proxy unset
// (set_block_proxy).
BlockSetup plan_block(TtSimApi &api, const EthPorts &ports, const EthGrid &grid, std::vector<BlockHead> heads,
                      const std::vector<OData> &o) {
    const size_t chips = ports.size();
    const std::vector<uint32_t> contexts = attn_bench_contexts(qkv_users, attn_context, false, false);
    BlockSetup b;
    b.heads = std::move(heads);
    for (BlockHead &h : b.heads) {
        qkv_set_contexts(h.qd, contexts);
    }
    b.c.resize(chips);
    for (size_t chip = 0; chip < chips; ++chip) {
        Rs8Chip &rc = b.c[chip];
        rc.workers = chip_workers(api, chip);
        rc.tp = rs8_tp_index(grid, chip);
        rc.owner = plan_owner_chip(chip, rc.workers);
        b.attn.push_back(plan_attn_chip(chip, rc.workers, contexts, {}));
        b.attn.back().o_input = compose_o_layout.input;
        rc.o = plan_o_chip(chip, b.attn.back().o_hub, rc.workers, compose_o_layout, 1u);
        rc.od = o[chip];
        rc.gatherers = rs8_gatherers(rc.workers, {rc.workers[0].coord});
        b.q.push_back(compose_qkv_chip(chip, rc.workers, b.attn.back(), b.heads[0].qd.positions, false, {}));
    }
    b.r = plan_rs8(ports, grid, b.c);
    return b;
}

// The block's attention from its heads' qkv data at step `step` of a launch of `steps`, a sliding-window layer's with
// `window`: the users' first step's contexts (their positions, less the step, plus one), each head's attention after
// its rows of the steps before (`earlier`, [head][user] as attn_users_at, or none), and each chip's channels and qkv
// KV rows over the launch.
void set_block_attention(BlockSetup &b, bool window, uint32_t step, uint32_t steps,
                         const std::vector<std::vector<std::vector<AttnRows>>> &earlier) {
    std::vector<uint32_t> positions, contexts;
    for (uint32_t p : b.heads[0].qd.positions) {
        if (p < step) {
            throw std::runtime_error("block: position " + std::to_string(p) + " at step " + std::to_string(step));
        }
        positions.push_back(p - step);
        contexts.push_back(p - step + 1u);
    }
    for (size_t i = 0; i < b.heads.size(); ++i) {
        BlockHead &h = b.heads[i];
        h.d = attn_users_at(contexts, step, window, compose_newest({h.qx}),
                            earlier.empty() ? std::vector<std::vector<AttnRows>>{} : earlier[i], h.sinks);
    }
    for (size_t chip = 0; chip < b.c.size(); ++chip) {
        b.attn[chip].channels = attn_read_order(contexts, steps, window);
        b.q[chip] = compose_qkv_chip(chip, b.c[chip].workers, b.attn[chip], positions, window, {});
    }
}

// The block's proxy from its heads' rows and positions: their qkv outputs, attention at step `step` of `steps` after
// the rows of the steps before (set_block_attention), and each chip's O input rows.
void set_block_proxy(BlockSetup &b, bool window, uint32_t step, uint32_t steps,
                     const std::vector<std::vector<std::vector<AttnRows>>> &earlier) {
    for (BlockHead &h : b.heads) {
        h.qx = qkv_expected(h.qd, 0u);
    }
    set_block_attention(b, window, step, steps, earlier);
    for (Rs8Chip &rc : b.c) {
        rc.od.rows = compose_o_rows(block_head(b, rc.tp).d);
    }
}

// Chip `chip`'s block of layer `layer` into `programs`: qkv, attention and O, then RS8 and the owner phase on `want`
// (load_rs8_chip).
void load_block_chip(TtSimApi &api, size_t chip, const BlockSetup &b, const OwnerData &want,
                     const OwnerSendLists &sends, uint32_t nonce, uint32_t owner_nonce, uint32_t xfer_nonce,
                     uint32_t gather_go_addr, uint32_t layer, Ep32Programs &programs) {
    const Rs8Chip &rc = b.c[chip];
    const BlockHead &h = block_head(b, rc.tp);
    load_compose_chip(api, b.q[chip], h.qd, b.attn[chip], h.d, rc.o, rc.od, rc.workers, nonce, layer, programs);
    load_rs8_chip(api, chip, rc, b.r, std::span(&want, 1u), sends, nonce, owner_nonce, xfer_nonce, gather_go_addr,
                  programs);
}

// The attention block in every 4 x 2 block at once: each chip's qkv, attention and O as in the
// compose bench, then RS8 and the owner phase as in the RS8 bench, in one launch. Every chip runs the same users and
// qkv weights, its own O weights. Later roles reuse the L1 of earlier ones (tt_ep32_l1.cpp), so only the owner phase
// is checked: its proxy takes O's outputs from the attention's, from qkv's.
Rs8Run run_ep32_block(TtSimApi &api, const EthPorts &ports, const EthGrid &grid, double mhz) {
    const size_t chips = ports.size();
    std::vector<OData> o;
    for (size_t chip = 0; chip < chips; ++chip) {
        o.push_back(o_data(2031u + uint32_t(chip)));
    }
    BlockSetup b = plan_block(api, ports, grid, {bench_block_head(2030u)}, o);
    set_block_proxy(b, false, 0u, 1u, {});
    std::vector<OwnerData> want(chips, owner_data(2028u));
    rs8_set_partials(b.c, b.r, rs8_o_outputs(b.c), want);
    const uint32_t nonce = ep32_nonce();
    std::vector<Ep32Programs> programs(chips);
    for (size_t chip = 0; chip < chips; ++chip) {
        load_block_chip(api, chip, b, want[chip], {}, nonce, nonce, nonce, 0u, 0u, programs[chip]);
        load_ep32_programs(api, chip, programs[chip]);
    }
    Rs8Run run = launch_rs8(api, b.c, b.r, programs, nonce, 1u, mhz);
    for (size_t chip = 0; chip < chips; ++chip) {
        run.checked += check_owner_chip(api, b.c[chip].owner, want[chip], TT_EP32_NORM_RESIDUAL, true,
                                        "block chip " + std::to_string(chip));
    }
    return run;
}

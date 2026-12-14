// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// The B ~ 1K layer over waves, on all 32 chips in one launch. Per
// wave, each chip's O (with qkv and the attention in front, as in compose-bench) and each 4 x 2 block's RS8 and owner
// phase as in rs8-bench --waves, then the routed dispatch (tt_ep32_route.cpp): RS8 a round a wave and the dispatch
// over every wave beside it, on the ETH ends' tracks, the dispatch beside the layer before's combine on a third. The
// MoE runs once over every wave's tokens, then the routed combine over every wave and AG8 a round a wave: each wave's
// rows land on the spread worker's places and onto the wave's residuals, whose norms AG8 takes to its hubs, which
// broadcast them to their band's qkv input. Each chip's gate, a worker of its own, posts each wave's RS8 and AG8 rounds
// and lets each wave's choosers go (TtEp32GateJob); a gate job ahead of each routed transfer's route jobs posts its
// start. Included by tt_backend.cpp after tt_ep32_route.cpp.

// O's hosts past one wave (OChip blocks o_blocks): the workers with no other role first, then the MoE readers, whose
// job runs after every wave, then the norm workers; never the routers (whose landing would take a third arm), the
// planner, the spread worker, the MoE hubs, the O hub or the gate, whose per-wave jobs O's waves would wait for.
std::vector<TensixWorker> wave_o_hosts(const std::vector<TensixWorker> &workers, const MoeCombineChip &m,
                                       const std::vector<uint32_t> &own) {
    const std::vector<uint32_t> norms = owner_norm_workers(m.owner);
    const auto rank = [&](uint32_t coord) {
        if (ep32_holds(m.moe.reader_coords, coord)) {
            return 1u;
        }
        if (ep32_holds(norms, coord)) {
            return 2u;
        }
        return ep32_holds(m.taken, coord) || ep32_holds(own, coord) ? 3u : 0u;
    };
    std::vector<TensixWorker> hosts;
    for (uint32_t r = 0; r < 3u; ++r) {
        std::copy_if(workers.begin(), workers.end(), std::back_inserter(hosts),
                     [&](const TensixWorker &w) { return rank(w.coord) == r; });
    }
    return hosts;
}

// O's hosts with the attention in front: compose_o_hosts' order, never the routers, the planner, the spread worker or
// `own`, nor the attention's readers, whose O would wait for their stream while the O hub's two inputs
// wait for every O worker, nor its gate, whose next wave's ready word would wait for O's wave.
std::vector<TensixWorker> wave_attn_o_hosts(const AttnChip &a, const std::vector<TensixWorker> &workers,
                                            const MoeCombineChip &m, const std::vector<uint32_t> &own) {
    std::vector<uint32_t> off = a.coords;
    off.push_back(a.gate);
    off.insert(off.end(), m.owner.router_coords.begin(), m.owner.router_coords.end());
    off.insert(off.end(), {m.planner, m.spread});
    off.insert(off.end(), own.begin(), own.end());
    std::vector<TensixWorker> hosts = compose_o_hosts(a, workers);
    std::erase_if(hosts, [&](const TensixWorker &w) { return ep32_holds(off, w.coord); });
    return hosts;
}

// The wave layer's context with the attention in front.
constexpr uint32_t wave_layer_context = 1024u;

// Each wave's tokens on the wave gate, as the embedding reads them (TtEp32NormJob token_addr) and the top job leaves
// them (TtEp32TopJob tokens_addr): the ring's users' records, a wave's after the one before's.
constexpr uint32_t wave_tokens_addr = layer_gate_stage_addr + ((TT_EP32_GATE_STAGE_BYTES + 63u) & ~63u);
constexpr uint32_t wave_tokens_end = wave_tokens_addr + TT_EP32_ATTN_WAVES * qkv_users * TT_EP32_FLAG_STRIDE;

// The head after the last layer, a pass every TT_EP32_HEAD_INPUTS waves beside the layer's combine and AG8
// (tt_ep32_l1.cpp): its strips where the launch's head has them, the inputs where the MoE's tokens land, then the
// logits with every wave's records, and the stages. The top job on the wave gate past the stages keeps every wave's
// gathered bests, a wave's after the one before's, and its block's chips' after them.
constexpr uint32_t wave_head_input_bytes = qkv_blocks * qkv_input_bytes;
// The second input's ready flags, past the counters the first's are among (TtEp32HeadJob ready_stride).
constexpr uint32_t wave_head_ready_stride =
    ep32_counter(ep32_counter_head_inputs_ready) - ep32_counter(ep32_counter_head_ready);
constexpr uint32_t wave_head_output = head_launch_layout.input + TT_EP32_HEAD_INPUTS * wave_head_input_bytes;
constexpr uint32_t wave_head_stage = wave_head_output + 0x1C000u;
constexpr HeadLayout wave_head_layout{head_launch_layout.dram, head_launch_layout.input, wave_head_output,
                                      wave_head_stage,         wave_head_stage,          TT_EP32_ATTN_WAVES,
                                      TT_EP32_HEAD_INPUTS,     wave_head_input_bytes};
constexpr uint32_t wave_head_bytes = TT_EP32_ATTN_WAVES * head_top_bytes;
constexpr uint32_t wave_top_gather = (wave_head_stage + 3u * head_strip_bytes + 0xFFFu) & ~0xFFFu;
constexpr uint32_t wave_top_landing = wave_top_gather + wave_head_bytes;
constexpr uint32_t wave_top_scratch = wave_top_landing + TT_EP32_TP * wave_head_bytes;
constexpr uint32_t wave_top_end = wave_top_scratch + 2u * TT_EP32_ATTN_WAVES * head_top_row_bytes;

struct WaveRun {
    double us = 0, rs8_us = 0, dispatch_us = 0; // The slowest chip's, from the start.
    double combine_us = 0, spread_us = 0, ag8_us = 0, head_us = 0;
    size_t checked = 0;
    MoeSpillStats spills;
    std::string timeline;
};

// The wave layer's transfers in their order on the ETH ends, each over every wave, the routed ones (the combine and
// the dispatch) each on a track of its own beside the static ones (AG8 and RS8, eth_abi.h). A loop layer (TtXferLoop)
// runs the combine and AG8 of the layer before, then RS8 and the dispatch, AG8 and RS8 joined round by round
// (TtXferLoop joined), RS8 wave_rs8_lag rounds behind, so that a wave's RS8 waits for the layer before's AG8 of that
// wave only: `layers` layers take a loop layer more, the first without the combine (and, without the `embed`ding,
// without AG8), the last with only them. With the embedding, the head's all-gather of every wave's bests follows the
// loop once.
constexpr uint32_t wave_rs8_lag = 1u;
enum WaveXfer : uint32_t {
    wave_combine,
    wave_ag8,
    wave_rs8,
    wave_dispatch,
    wave_looped,
    wave_head = wave_looped,
    wave_xfers,
};
// The wave layer's slots reach its last transfer's lists.
constexpr uint32_t wave_slots_end = TT_XFER_SLOTS_END_OF(wave_xfers);
constexpr TtXferLoop wave_xfer_loop(uint32_t layers, bool embed, uint32_t steps) {
    constexpr uint32_t tail = 1u << wave_combine | 1u << wave_ag8;
    constexpr uint32_t span = 1u << wave_rs8 | 1u << wave_dispatch;
    return {layers + 1u,
            layer_nonce_step,
            wave_looped,
            0u,
            steps,
            1u << wave_rs8,
            embed ? 1u << wave_combine : tail,
            span,
            wave_rs8_lag << wave_rs8 * TT_XFER_LAG_BITS};
}

// The rounds a wave-range job of a layer's tail (the combine and AG8) or span (qkv to the dispatch) runs behind its
// worker's first, by its kind (lag_ep32_wave_jobs), so that a worker's jobs of a wave's later phases run beside the
// next waves' earlier ones; in a span the older waves go first in a round (order_ep32_wave_jobs), so that O, on the
// attention's workers, does not wait behind the next wave's attention. Three stages:
// - the combine's rows, route and spread, two rounds ahead of the combine norms that free its places (4 waves deep),
//   so that the combine runs ahead of the next layer's waves on the workers they share;
// - the combine norms, AG8's gate and hubs, qkv, the attention's gate, readers and mergers: AG8's next round waits for
//   qkv's wave before (one qkv input), on workers that hold the hubs and qkv;
// - a round on, the O hub and O, RS8's gathers and gate, the owner norms and routers, the routes' gate and the
//   dispatch's route: O sends once RS8's go is out, and the gathers and owner norms, or the gathers and routers, share
//   workers whose next waves wait for RS8's landings to be used.
// AG8's gate and RS8's lag wave_rs8_lag rounds apart on the gate worker as on the ETH ends. After the last layer the
// head's readers, on the MoE readers among others, take a wave a round after AG8's hubs, so that the combine's rows
// run ahead of them.
constexpr uint32_t wave_combine_stage = 0u, wave_attn_stage = 2u, wave_rs8_stage = 3u;
static_assert(wave_rs8_stage - wave_attn_stage == wave_rs8_lag);
uint32_t wave_tail_lag(uint32_t kind) {
    switch (kind) {
        case TT_EP32_KIND_MOE_ROWS:
        case TT_EP32_KIND_ROUTE:
        case TT_EP32_KIND_SPREAD:
            return wave_combine_stage;
        case TT_EP32_KIND_NORM:
        case TT_EP32_KIND_GATE:
        case TT_EP32_KIND_HUB:
            return wave_attn_stage;
        case TT_EP32_KIND_HEAD:
            return wave_attn_stage + 1u;
    }
    throw std::runtime_error("wave layer: no stage for a tail's per-wave job of kind " + std::to_string(kind));
}
// The O hub's job is a hub's, as the attention's gate is.
uint32_t wave_span_lag(uint32_t kind, bool o_hub) {
    switch (kind) {
        case TT_EP32_KIND_HUB:
            return o_hub ? wave_rs8_stage : wave_attn_stage;
        case TT_EP32_KIND_QKV:
        case TT_EP32_KIND_ATTN:
        case TT_EP32_KIND_ATTN_MERGE:
            return wave_attn_stage;
        case TT_EP32_KIND_O:
        case TT_EP32_KIND_GATHER:
        case TT_EP32_KIND_GATE:
        case TT_EP32_KIND_NORM:
        case TT_EP32_KIND_ROUTER:
        case TT_EP32_KIND_ROUTE:
            return wave_rs8_stage;
    }
    throw std::runtime_error("wave layer: no stage for a span's per-wave job of kind " + std::to_string(kind));
}

// The combine's planner loads an image past the first during the MoE before it, so that it plans the combine's first
// wave while the readers stream: none of its loads or arms may land where the MoE's tokens and hidden layers reach
// every worker.
void check_early_image(size_t chip, uint32_t coord, const Ep32Program &program) {
    const auto clear = [&](uint32_t addr, size_t bytes, const std::string &what) {
        if (addr < moe_input_end && moe_input_addr < addr + bytes) {
            throw std::runtime_error("wave layer: " + worker_name(chip, coord) +
                                     " loads its next image during the MoE, but its " + what + " at " +
                                     std::to_string(addr) + " lands in the MoE's input");
        }
    };
    for (const Ep32Load &load : program.loads) {
        clear(load.l1, load.data.size(), "load");
    }
    for (const TtEp32Arm &arm : program.arms) {
        clear(arm.addr, arm.bytes, "landing");
    }
}

// A gate job a wave on `gate` (TtEp32GateJob): transfer run's round w in loop layer `layer` (TtXferLoop) once the
// chip's ends have left the round before it on their track (gate_round_waits: wait_run's result wait_nonce before wave
// 0, then `before`) and consumers have added one at count_addr, `first` of them in the first wave
// and `count` in the rest (`preset` for the launch's first wave, the rest left by the image before's last), with
// `parity` past the first wave `count` less on odd waves and more on even ones; its own pieces' tails preset at the
// round's tags and `waiters` let go at go_addr with `nonce` a wave on; joining the worker's wave range with `join`.
void add_wave_round_gate(TtSimApi &api, size_t chip, uint32_t gate, const std::vector<XferRun> &runs, uint32_t run,
                         uint32_t layer, uint32_t wait_run, uint32_t wait_nonce, const XferRoundBefore &before,
                         const std::vector<uint32_t> &waiters, uint32_t go_addr, uint32_t nonce, uint32_t count_addr,
                         uint32_t preset, uint32_t first, uint32_t count, uint32_t parity, uint32_t waves, bool join,
                         Ep32Programs &programs) {
    write_u32(api, open_tile_l1(api, chip, gate, count_addr), preset);
    TtEp32GateJob job = layer_gate_job(api, chip, gate, runs, run, layer, TT_XFER_NONE, 0u, true, waiters, nonce);
    std::vector<TtEp32WavePatch> patches = gate_round_waits(job, runs, wait_run, wait_nonce, before, layer, waves);
    job.go_addr = go_addr;
    job.count_addr = count_addr;
    job.count = first;
    patches.push_back(ep32_wave_patch(offsetof(TtEp32GateJob, nonce), TT_EP32_PATCH_NONCE, 1u));
    if (count != first || parity) {
        patches.push_back(ep32_wave_patch(offsetof(TtEp32GateJob, count), TT_EP32_PATCH_SET, count));
    }
    if (parity) {
        patches.push_back(ep32_wave_patch(offsetof(TtEp32GateJob, count), TT_EP32_PATCH_PARITY, 0u - parity));
    }
    for (uint32_t t = 0; t < job.tails; ++t) {
        patches.push_back(ep32_wave_patch(offsetof(TtEp32GateJob, tail_tag) + t * sizeof(uint32_t), TT_EP32_PATCH_NONCE,
                                          runs[run].round_step));
    }
    add_ep32_job(programs, gate, job);
    loop_ep32_job(programs, gate, waves, std::move(patches), join);
}

// Chip `chip`'s gate (TtEp32GateJob) on `gate` for layer `layer`, two jobs a wave: RS8's round w once the chip's
// ends have left RS8's round before it (in the first wave, the layer before's last, or for layer 0 transfer lead_run's
// result lead_nonce) and its norm workers are done with the wave before (rs8_used), with the go to every worker; then
// the wave's choosers let go once the dispatch's route job has the wave before's routes (routes_free, which it counts
// every wave).
void load_wave_gate(TtSimApi &api, size_t chip, uint32_t gate, const std::vector<TensixWorker> &workers,
                    const std::vector<XferRun> &runs, const std::vector<uint32_t> &waiters, uint32_t owner_nonce,
                    uint32_t layer, uint32_t lead_run, uint32_t lead_nonce, uint32_t waves, Ep32Programs &programs) {
    const bool first = layer == 0u;
    add_rs8_wave_gate(api, chip, gate, workers, runs, wave_rs8, layer, first ? lead_run : wave_rs8,
                      first ? lead_nonce : xfer_round_nonce(runs[wave_rs8], layer - 1u, waves, waves - 1u), first,
                      waves, programs);
    const uint32_t routes_free = ep32_counter(ep32_counter_routes_free);
    write_u32(api, open_tile_l1(api, chip, gate, routes_free), 1u);
    TtEp32GateJob job{};
    job.nonce = owner_nonce;
    job.kind = TT_EP32_KIND_GATE;
    job.wait_run = TT_XFER_NONE;
    job.stage_addr = layer_gate_stage_addr;
    job.go_addr = ep32_counter(ep32_counter_go);
    job.count_addr = routes_free;
    job.count = 1u;
    if (waiters.size() > TT_EP32_GATE_WAITERS) {
        throw std::runtime_error("wave gate: chip " + std::to_string(chip) + " has " + std::to_string(waiters.size()) +
                                 " choosers and shards, more than " + std::to_string(TT_EP32_GATE_WAITERS));
    }
    std::copy(waiters.begin(), waiters.end(), job.waiter_coord);
    job.waiters = uint32_t(waiters.size());
    add_ep32_job(programs, gate, job);
    loop_ep32_job(programs, gate, waves, {ep32_wave_patch(offsetof(TtEp32GateJob, nonce), TT_EP32_PATCH_NONCE, 1u)},
                  true);
}

// The chip's MoE done (TtEp32Layer done_addr) on `gate`: once every MoE reader has counted its job done, the nonce to
// ep32_counter_moe_done on every worker, which then loads the launch's next image over the MoE's L1.
void add_moe_done_gate(TtSimApi &api, size_t chip, uint32_t gate, const std::vector<TensixWorker> &workers,
                       const MoeChip &moe, uint32_t nonce, Ep32Programs &programs) {
    const uint32_t readers = ep32_counter(ep32_counter_moe_readers);
    write_u32(api, open_tile_l1(api, chip, gate, readers), 0u);
    patch_ep32_jobs<TtEp32MoeJob>(programs, TT_EP32_KIND_MOE, [&](TtEp32MoeJob &j) {
        j.done_coord = gate;
        j.done_addr = readers;
    });
    TtEp32GateJob job{};
    job.nonce = nonce;
    job.kind = TT_EP32_KIND_GATE;
    job.wait_run = TT_XFER_NONE;
    job.count_addr = readers;
    job.count = uint32_t(moe.reader_coords.size());
    job.go_addr = ep32_counter(ep32_counter_moe_done);
    std::tie(job.go_rect, job.go_tiles) = ep32_worker_rect(workers);
    add_ep32_job(programs, gate, job);
}

// Chip `chip`'s routed dispatch over `waves` waves, routed transfer wave_dispatch of the launch, its nonce `nonce`:
// on `route` a gate job posting its start once the ends have left transfer `wait_run`'s result `wait_nonce` (none for
// TT_XFER_NONE), then the route job
// a wave on its choosers' routes (`sends`), counting routes_free on `gate` once it has them; on `land` the land job
// over every wave onto the MoE's hubs (`moe_nonce`), the maps to the combine's planner; what the ends use in `uses`.
void load_wave_dispatch(TtSimApi &api, const RoutePlan &plan, size_t chip, const MoeCombineChip &mc, uint32_t route,
                        uint32_t land, uint32_t gate, const OwnerSendLists &sends, uint32_t nonce, uint32_t moe_nonce,
                        uint32_t wait_run, uint32_t wait_nonce, uint32_t waves, RouteUses &uses,
                        Ep32Programs &programs) {
    RoutedChip r =
        plan_routed_chip(plan, chip, route, land, nonce, waves, routed_wave_land, TT_EP32_PROGRAM_ADDR, uses);
    route_from_norms(r.job, mc, route, sends);
    r.job.free_coord = gate;
    r.job.free_addr = ep32_counter(ep32_counter_routes_free);
    r.land_job.nonce = moe_nonce;
    land_onto_moe(r.land_job, chip, mc.moe, mc.planner);
    const std::vector<uint8_t> zeros(routed_routes - routed_state);
    write_tile_bytes(api, chip, route, routed_state, zeros.data(), zeros.size());
    add_ep32_job(programs, route, route_gate_job(api, plan, chip, route, wave_dispatch, wait_run, wait_nonce, nonce));
    add_ep32_job(programs, route, r.job);
    loop_ep32_job(programs, route, waves, {ep32_wave_patch(offsetof(TtEp32RouteJob, wave), TT_EP32_PATCH_STEP, 1u)},
                  false);
    add_ep32_job(programs, land, r.land_job);
    load_dispatch_hubs(api, chip, mc.moe, mc.planner, moe_nonce, programs);
}

// Shard s of pair p's norm a wave onto the wave's residuals and into AG8's pairs (`input`, the combine's or the
// embedding's), sending sends[p][s] and counting `counts`, its sums apart from the owner norms' between its waves.
TtEp32NormJob wave_norm_job(TtSimApi &api, size_t chip, const OwnerChip &owner, const OwnerData &od, uint32_t p,
                            uint32_t s, uint32_t nonce, NormInput input, const OwnerSendLists &sends,
                            const std::vector<TtEp32Count> &counts, Ep32Programs &programs) {
    const uint32_t coord = owner.norm_coords[p][s];
    TtEp32NormJob norm =
        load_owner_norm(api, chip, owner.norm_coords[p], s, od, p, nonce, input, owner_wave_pair_addr, programs);
    load_send_lists(api, chip, coord, sends[p][s].sends, counts, owner_ag8_send_addr, owner_max_sends, owner_max_counts,
                    norm);
    norm.go_addr = sends[p][s].go_addr;
    norm.residual_vector = TT_EP32_NORM_VECTORS;
    norm.sums_addr = ep32_counter(ep32_counter_combine_sums);
    const std::vector<uint8_t> zeros(TT_EP32_NORM_SHARDS * TT_EP32_FLAG_STRIDE);
    write_tile_bytes(api, chip, coord, norm.sums_addr, zeros.data(), zeros.size());
    return norm;
}

// Chip `chip`'s combine over `waves` waves after its MoE, routed transfer wave_combine of `runs` (TtEp32RouteJob
// maps_addr), its nonce `nonce`: on the planner a gate job posting its start once the ends have left transfer
// wait_run's result `wait_nonce` (none for TT_XFER_NONE), then the route job a wave on the maps the land job leaves
// there, its ends' places on the spread worker in `uses`; the spread job a wave, once the wave's choosers' top 4 are in
// and the norm shards are done with the wave before's places, which it frees to the ends; and each norm shard's combine
// norm a wave onto the wave's residuals (TtEp32NormJob residual_vector), sending sends[p][s] and counting the spread's
// places free.
void load_wave_combine(TtSimApi &api, size_t chip, const MoeCombineChip &mc, const RoutePlan &plan, size_t chips,
                       const OwnerData &od, const OwnerSendLists &sends, uint32_t nonce, uint32_t wait_run,
                       uint32_t wait_nonce, uint32_t waves, RouteUses &uses, Ep32Programs &programs) {
    const uint32_t spread_free = ep32_counter(ep32_counter_spread_free);
    const uint32_t shards = owner_pairs * TT_EP32_NORM_SHARDS;
    add_ep32_job(programs, mc.planner,
                 route_gate_job(api, plan, chip, mc.planner, wave_combine, wait_run, wait_nonce, nonce));
    TtEp32RouteJob route = plan_combine_route(api, plan, chip, mc, nonce, nonce, dispatch_map_addr,
                                              dispatch_map_count_addr, combine_wave_places, uses);
    route.index_addr = combine_wave_index;
    route.overflow_addr = combine_wave_overflow;
    route.overflow_rows = TT_EP32_ROUTE_OVERFLOW;
    add_ep32_job(programs, mc.planner, route);
    // The land job counts its maps in once a run.
    loop_ep32_job(programs, mc.planner, waves,
                  {ep32_wave_patch(offsetof(TtEp32RouteJob, wave), TT_EP32_PATCH_STEP, 1u),
                   ep32_wave_patch(offsetof(TtEp32RouteJob, routes_count), TT_EP32_PATCH_SET, 0u)},
                  false);

    TtEp32SpreadJob spread = routed_spread_job(plan, chip, mc, chips, nonce, nonce, combine_wave_places);
    spread.free_addr = spread_free;
    spread.free_count = shards;
    for (uint32_t w = 0; w < waves; ++w) {
        write_u32(api, open_tile_l1(api, chip, mc.spread, combine_top4_count_addr + w * combine_top4_wave), 0u);
    }
    // The first wave's landing is free as if a layer before had run.
    write_u32(api, open_tile_l1(api, chip, mc.spread, spread_free), shards);
    add_ep32_job(programs, mc.spread, spread);
    loop_ep32_job(programs, mc.spread, waves,
                  {ep32_wave_patch(offsetof(TtEp32SpreadJob, nonce), TT_EP32_PATCH_NONCE, 1u),
                   ep32_wave_patch(offsetof(TtEp32SpreadJob, wave), TT_EP32_PATCH_STEP, 1u),
                   ep32_wave_patch(offsetof(TtEp32SpreadJob, top4_addr), TT_EP32_PATCH_STEP, combine_top4_wave),
                   ep32_wave_patch(offsetof(TtEp32SpreadJob, top4_count_addr), TT_EP32_PATCH_STEP, combine_top4_wave)},
                  false);

    const std::vector<uint8_t> poison(owner_moe_bytes, 0xFFu);
    for (uint32_t p = 0; p < owner_pairs; ++p) {
        for (uint32_t s = 0; s < TT_EP32_NORM_SHARDS; ++s) {
            const uint32_t coord = mc.owner.norm_coords[p][s];
            std::vector<TtEp32Count> counts = sends[p][s].counts;
            counts.push_back({mc.spread, spread_free});
            const TtEp32NormJob norm =
                wave_norm_job(api, chip, mc.owner, od, p, s, nonce, NormInput::combine, sends, counts, programs);
            write_tile_bytes(api, chip, coord, owner_moe_addr, poison.data(), poison.size());
            add_ep32_job(programs, coord, norm);
            loop_ep32_job(programs, coord, waves,
                          {ep32_wave_patch(offsetof(TtEp32NormJob, nonce), TT_EP32_PATCH_NONCE, 1u),
                           ep32_wave_patch(offsetof(TtEp32NormJob, residual_vector), TT_EP32_PATCH_STEP, 2u)},
                          false);
        }
    }
}

// Chip `chip`'s embedding over `waves` waves, as a layer -1's combine norms (wave_norm_job): each shard's users' rows
// of wave w by their tokens on `token_coord` (wave_tokens_addr, holding `token_nonce`), the users at TP index `tp`.
void load_wave_embed(TtSimApi &api, size_t chip, const OwnerChip &owner, const OwnerData &od, uint32_t tp,
                     uint32_t token_coord, const OwnerSendLists &sends, uint32_t nonce, uint32_t token_nonce,
                     uint32_t waves, Ep32Programs &programs) {
    for (uint32_t p = 0; p < owner_pairs; ++p) {
        for (uint32_t s = 0; s < TT_EP32_NORM_SHARDS; ++s) {
            const uint32_t coord = owner.norm_coords[p][s];
            TtEp32NormJob norm =
                wave_norm_job(api, chip, owner, od, p, s, nonce, NormInput::embed, sends, sends[p][s].counts, programs);
            set_embed_input(norm, wave_tokens_addr, token_nonce, tp * owner_users + 2u * p);
            norm.token_coord = token_coord;
            add_ep32_job(programs, coord, norm);
            loop_ep32_job(programs, coord, waves,
                          {ep32_wave_patch(offsetof(TtEp32NormJob, nonce), TT_EP32_PATCH_NONCE, 1u),
                           ep32_wave_patch(offsetof(TtEp32NormJob, residual_vector), TT_EP32_PATCH_STEP, 2u),
                           ep32_wave_patch(offsetof(TtEp32NormJob, token_user), TT_EP32_PATCH_STEP, qkv_users)},
                          false);
        }
    }
}

// AG8 in loop layer `loop` (TtXferLoop) on chip `chip`, its pieces the norms' let go by `waiters`: on `gate` its round
// w (add_wave_round_gate) once the ends have left wait_run's result `wait_nonce`, then `before`, and the hubs and the
// input's users (qkv or the head) have added `first` at ag8_free (`preset` for the launch's first wave) in the first
// wave and `count` in the rest; on each hub its broadcast a wave to its band's qkv input at `input`, or with `to_head`
// to every worker's head inputs in turn, counting its landing armed again on the gate. The head frees its inputs a
// pass at a time (TtEp32HeadJob inputs), so that a round onto the first input takes both frees and the next none.
void load_wave_ag8(TtSimApi &api, size_t chip, uint32_t gate, const std::array<uint32_t, qkv_blocks> &hubs,
                   const std::vector<TensixWorker> &workers, const std::vector<XferRun> &runs, uint32_t loop,
                   uint32_t wait_run, uint32_t wait_nonce, const XferRoundBefore &before,
                   const std::vector<uint32_t> &waiters, uint32_t nonce, uint32_t preset, uint32_t first,
                   uint32_t count, uint32_t input, bool to_head, uint32_t waves, Ep32Programs &tail) {
    const uint32_t ag8_free = ep32_counter(ep32_counter_ag8_free);
    static_assert(TT_EP32_HEAD_INPUTS == 2u, "a head's inputs alternate by parity");
    add_wave_round_gate(api, chip, gate, runs, wave_ag8, loop, wait_run, wait_nonce, before, waiters,
                        ep32_counter(ep32_counter_ag8_go), nonce, ag8_free, preset, first, count, to_head ? 1u : 0u,
                        waves, false, tail);
    const std::vector<std::vector<TensixWorker>> bands = moe_bands(workers, qkv_blocks);
    for (uint32_t qb = 0; qb < qkv_blocks; ++qb) {
        const uint32_t ready = to_head ? ep32_counter(ep32_counter_head_ready) + qb * TT_EP32_FLAG_STRIDE
                                       : ep32_counter(ep32_counter_qkv_ready);
        TtEp32HubJob hub = ag8_hub_job(api, chip, hubs[qb], to_head ? workers : bands[qb],
                                       to_head ? wave_head_layout.input + qb * qkv_input_bytes : input, ready, nonce);
        hub.done_coord = gate;
        hub.done_addr = ag8_free;
        add_ep32_job(tail, hubs[qb], hub);
        std::vector<TtEp32WavePatch> patches{ep32_wave_patch(offsetof(TtEp32HubJob, nonce), TT_EP32_PATCH_NONCE, 1u)};
        if (to_head) {
            patches.push_back(
                ep32_wave_patch(offsetof(TtEp32HubJob, dst_addr), TT_EP32_PATCH_PARITY, wave_head_input_bytes));
            patches.push_back(
                ep32_wave_patch(offsetof(TtEp32HubJob, ready_addr), TT_EP32_PATCH_PARITY, wave_head_ready_stride));
        }
        loop_ep32_job(tail, hubs[qb], waves, std::move(patches), false);
    }
}

// The combine's residuals of every wave and the last wave's norms and AG8 against the proxy's MoE, reduce, residual
// add and norm: one owner a wave, spread over wave_owners, and in the last every owner of `block` (the proxy's MoE
// takes about a second a user), whose pairs every chip of the block holds at `input` (band b's block_bytes * b on) on
// the first and last worker of each band. Returns how many values.
size_t check_wave_combine(TtSimApi &api, const std::vector<Rs8Chip> &c, const std::vector<MoeCombineChip> &m,
                          const std::vector<MoeLayerUsers> &layer, const std::vector<MoeWeights> &weights,
                          const std::vector<size_t> &wave_owners, const std::vector<size_t> &block, uint32_t input,
                          uint32_t block_bytes) {
    const uint32_t waves = uint32_t(layer.size()), last = waves - 1u;
    const size_t chips = m.size();
    std::vector<std::pair<uint32_t, size_t>> checks;
    for (uint32_t w = 0; w < last; ++w) {
        checks.push_back({w, wave_owners[w * (wave_owners.size() - 1u) / last]});
    }
    for (size_t o : block) {
        checks.push_back({last, o});
    }
    std::vector<OwnerData> od(checks.size());
    std::vector<std::array<OwnerUser, owner_users>> want(checks.size());
    host_parallel(checks.size(), [&](size_t i) {
        const auto [w, o] = checks[i];
        od[i] = layer[w].owners[o];
        for (uint32_t u = 0; u < owner_users; ++u) {
            od[i].residual[u] = layer[w].want[o][u].residual;
            od[i].output_weights[u] = layer[w].want[o][u].weights;
        }
        want[i] = moe_combine_expected(layer[w].d, weights, o, od[i]);
    });
    size_t checked = 0;
    std::vector<OwnerData> owners(chips);
    for (size_t i = 0; i < checks.size(); ++i) {
        const auto [w, o] = checks[i];
        for (uint32_t p = 0; p < owner_pairs; ++p) {
            check_owner_norm(api, o, m[o].owner.norm_coords[p], want[i], p, owner_wave_residual(waves, w), w == last,
                             owner_wave_pair_addr, "wave combine wave " + std::to_string(w));
            checked += (w == last ? 2u : 1u) * 2u * TT_GPT_OSS_DIM;
        }
        if (w == last) {
            owners[o] = od[i];
        }
    }
    return checked + check_ag8(api, c, owners, block, input, block_bytes, [&](size_t chip, uint32_t tb) {
               const std::vector<std::vector<TensixWorker>> bands = moe_bands(c[chip].workers, qkv_blocks);
               return std::array<uint32_t, 2>{bands[tb].front().coord, bands[tb].back().coord};
           });
}

// The nonces of layer `layer` of the wave layer, as layer_nonces: RS8's and the gate's own, the dispatch's, the owner
// phase's, the MoE side's (land, hubs, MoE, combine and its norm), AG8's, the MoE done gate's and the head's. The
// combine's tags differ from RS8's in bit 28, and none of a layer passes for another's in a slot both use.
struct WaveNonces {
    uint32_t nonce, dispatch, owner, moe, ag8, done, head;
};

WaveNonces wave_nonces(uint32_t base, uint32_t layer) {
    const auto at = [&](uint32_t bits) { return ep32_phase_nonce(base, bits, layer); };
    return {at(0u),          at(0x80000000u), at(0x40000000u), at(0x10000000u),
            at(0x08000000u), at(0x04000000u), at(0x02000000u)};
}

// The first step's tokens of each wave's users, [wave][user], from a seed of their own.
std::vector<std::vector<uint32_t>> wave_bench_tokens(uint32_t waves) {
    std::mt19937 random(embed_seed + 2u);
    std::uniform_int_distribution<uint32_t> token(0u, TT_GPT_OSS_VOCAB - 1u);
    std::vector<std::vector<uint32_t>> tokens(waves, std::vector<uint32_t>(qkv_users));
    for (auto &wave : tokens) {
        for (uint32_t &t : wave) {
            t = token(random);
        }
    }
    return tokens;
}

// Each wave's users' tokens, [wave][user], every ring's the same, and the proxy's residuals and norms of their rows of
// the embedding.
struct WaveEmbed {
    std::vector<std::vector<uint32_t>> tokens;
    std::vector<std::vector<OwnerUser>> users;
};

WaveEmbed wave_embed(const Ep32Source &source, const std::vector<std::vector<uint32_t>> &tokens) {
    const uint32_t waves = uint32_t(tokens.size());
    WaveEmbed e;
    e.tokens = tokens;
    e.users.assign(waves, std::vector<OwnerUser>(qkv_users));
    host_parallel(size_t(waves) * qkv_users, [&](size_t i) {
        e.users[i / qkv_users][i % qkv_users] = embed_expected(source, e.tokens[i / qkv_users][i % qkv_users]);
    });
    return e;
}

// The qkv input of `users`' norms, [user][2880] bf16.
std::vector<uint16_t> normed_rows(const std::vector<OwnerUser> &users) {
    std::vector<uint16_t> rows;
    for (const OwnerUser &u : users) {
        std::transform(u.normed.begin(), u.normed.end(), std::back_inserter(rows),
                       [](float x) { return fp32_to_bf16(x); });
    }
    return rows;
}

// One layer of the wave layer on the proxy at a step: qkv's weights and, with qkv, each wave's input rows (layer 0's
// the embedding's); the attention's users and each one's newest K and V rows; each wave's O inputs and owners on each
// chip, as the device loads them; the owner phase's outputs as the dispatch's users; and each chip's experts.
struct WaveLayerData {
    QkvData qd;
    std::vector<std::vector<uint16_t>> rows; // [wave]
    AttnUsers attn;
    std::vector<AttnNewest> newest;           // [user]
    std::vector<std::vector<OData>> od;       // [wave][chip]
    std::vector<std::vector<OwnerData>> want; // [wave][chip]
    std::vector<MoeLayerUsers> layer;         // [wave]
    std::vector<DispatchUsers> d;             // [wave]
    std::vector<MoeWeights> weights;          // [chip]
};

// The proxy's combine of layer `l`'s waves for `block`'s owners (moe_combine_expected), their norms with the owners'
// next_norm_weight: each wave's users, [wave][chip], and their norms as AG8 takes them (ag8_rows), [wave].
struct WaveCombined {
    std::vector<std::vector<std::array<OwnerUser, owner_users>>> users;
    std::vector<std::vector<uint16_t>> rows;
};

WaveCombined wave_combined(const std::vector<Rs8Chip> &c, const WaveLayerData &l, const std::vector<size_t> &block) {
    const uint32_t waves = uint32_t(l.layer.size());
    std::vector<std::vector<OwnerData>> combined;
    for (uint32_t w = 0; w < waves; ++w) {
        combined.push_back(l.layer[w].owners);
        for (size_t o : block) {
            for (uint32_t u = 0; u < owner_users; ++u) {
                combined[w][o].residual[u] = l.layer[w].want[o][u].residual;
                combined[w][o].output_weights[u] = l.layer[w].want[o][u].weights;
            }
        }
    }
    WaveCombined after;
    after.users.assign(waves, std::vector<std::array<OwnerUser, owner_users>>(c.size()));
    host_parallel(size_t(waves) * block.size(), [&](size_t i) {
        const uint32_t w = uint32_t(i / block.size());
        const size_t o = block[i % block.size()];
        after.users[w][o] = moe_combine_expected(l.d[w], l.weights, o, combined[w][o]);
    });
    for (uint32_t w = 0; w < waves; ++w) {
        after.rows.push_back(ag8_rows(c, combined[w], block));
    }
    return after;
}

// Layer `layer`'s data over `waves` waves of `contexts`'s users (with `qkv`, qkv and the attention in front of O) at
// step `step` of a launch whose first step's contexts they are, after each user's rows of the steps before (`earlier`,
// [user], or none), each expert holding `held` tokens, from seeds of the layer's own. Layer 0's users are `embed`'s,
// every chip's. Past layer 0 the proxy follows `block`'s users from the combine of `before`, whose norm takes this
// layer's input norm: their qkv rows (AG8's, ag8_rows) and residuals. The other chips' owners keep the layer's draws,
// which the device's in-place residuals replace. An expert past its blocks' tokens spills (MoeRows staged).
WaveLayerData wave_layer_data(const std::vector<Rs8Chip> &c, const Rs8Plan &r, const std::vector<uint32_t> &contexts,
                              uint32_t waves, bool qkv, uint32_t held, uint32_t layer, uint32_t step,
                              const std::vector<std::vector<AttnRows>> &earlier, const WaveEmbed &embed,
                              WaveLayerData *before, const std::vector<size_t> &block) {
    const size_t chips = c.size();
    const uint32_t seed = 1000u * layer;
    WaveLayerData l;
    l.qd = qkv_data(2030u + seed);
    std::vector<uint32_t> positions = qkv_context_positions(contexts);
    for (uint32_t &p : positions) {
        p += step;
    }
    qkv_set_positions(l.qd, positions);
    const OwnerData owner = owner_data(2028u + seed);
    WaveCombined after;
    if (before) {
        for (uint32_t w = 0; w < waves; ++w) {
            for (size_t chip = 0; chip < chips; ++chip) {
                before->want[w][chip].next_norm_weight = owner.norm_weight;
                before->layer[w].owners[chip].next_norm_weight = owner.norm_weight;
            }
        }
        after = wave_combined(c, *before, block);
        l.rows = after.rows;
    }
    for (uint32_t w = 0; w < waves && !before && qkv; ++w) {
        l.rows.push_back(normed_rows(embed.users[w]));
    }
    std::vector<QkvExpected> qx;
    QkvData wave_qd = l.qd;
    for (uint32_t w = 0; w < waves && qkv; ++w) {
        wave_qd.rows = l.rows[w];
        qx.push_back(qkv_expected(wave_qd, w));
    }
    l.newest = qkv ? compose_newest(qx) : std::vector<AttnNewest>{};
    l.attn = qkv ? attn_users_at(contexts, step, false, l.newest, earlier, attn_bench_sinks(uint32_t(contexts.size())))
                 : AttnUsers{};
    const std::vector<uint16_t> attn_rows = qkv ? compose_o_rows(l.attn) : std::vector<uint16_t>{};
    std::vector<OData> o(chips);
    host_parallel(chips, [&](size_t chip) { o[chip] = o_data(2031u + seed + uint32_t(chip)); });
    const size_t wave_rows = size_t(o_users) * o_k;
    l.od.resize(waves);
    l.want.resize(waves);
    for (uint32_t w = 0; w < waves; ++w) {
        std::vector<std::vector<uint32_t>> outputs;
        for (size_t chip = 0; chip < chips; ++chip) {
            l.od[w].push_back(o[chip]);
            l.od[w].back().rows = qkv ? std::vector<uint16_t>(attn_rows.begin() + ptrdiff_t(w * wave_rows),
                                                              attn_rows.begin() + ptrdiff_t((w + 1u) * wave_rows))
                                      : o_data(2031u + 100u * w + uint32_t(chip)).rows;
            outputs.push_back(o_expected(l.od[w].back()));
            l.want[w].push_back(owner);
            OwnerData &want = l.want[w].back();
            want.residual = owner_data(2028u + seed + 100u * w + uint32_t(chip)).residual;
            for (uint32_t u = 0; u < owner_users && before && ep32_holds(block, chip); ++u) {
                want.residual[u] = after.users[w][chip][u].residual;
            }
            for (uint32_t u = 0; u < owner_users && !before && qkv; ++u) {
                want.residual[u] = embed.users[w][c[chip].tp * owner_users + u].residual;
            }
            // No router bias, which would send most users to the same few experts.
            std::fill(want.router_bias.begin(), want.router_bias.end(), 0.0f);
        }
        rs8_set_partials(c, r, outputs, l.want[w]);
        l.layer.push_back(moe_layer_users_all(l.want[w]));
        l.d.push_back(l.layer.back().d);
    }
    for (size_t chip = 0; chip < chips; ++chip) {
        l.weights.push_back(moe_weights(held, 2029u + seed + uint32_t(chip)));
    }
    return l;
}

// Step `step`'s layers on the proxy (wave_layer_data) from each wave's users' `embed` and each layer's rows of the
// steps before (`earlier`, [layer][user], or none).
std::vector<WaveLayerData> wave_step_data(const std::vector<Rs8Chip> &c, const Rs8Plan &r,
                                          const std::vector<uint32_t> &contexts, uint32_t waves, bool qkv,
                                          uint32_t held, uint32_t layers, uint32_t step,
                                          const std::vector<std::vector<std::vector<AttnRows>>> &earlier,
                                          const WaveEmbed &embed, const std::vector<size_t> &block) {
    std::vector<WaveLayerData> data;
    data.reserve(layers);
    for (uint32_t k = 0; k < layers; ++k) {
        data.push_back(wave_layer_data(c, r, contexts, waves, qkv, held, k, step,
                                       earlier.empty() ? std::vector<std::vector<AttnRows>>{} : earlier[k], embed,
                                       k ? &data.back() : nullptr, block));
    }
    return data;
}

// The head's readers after the last layer: the chip's workers but those with per-wave jobs of the layer's tail other
// than the MoE readers' rows: the norm workers, the combine's planner and spread worker, the wave gate (which also
// holds the top job) and the AG8 hubs.
std::vector<TensixWorker> wave_head_workers(const std::vector<TensixWorker> &workers, const MoeCombineChip &m,
                                            uint32_t gate, const std::array<uint32_t, qkv_blocks> &hubs) {
    std::vector<uint32_t> off = owner_norm_workers(m.owner);
    off.insert(off.end(), {m.planner, m.spread, gate});
    off.insert(off.end(), hubs.begin(), hubs.end());
    std::vector<TensixWorker> free;
    std::copy_if(workers.begin(), workers.end(), std::back_inserter(free),
                 [&](const TensixWorker &w) { return !ep32_holds(off, w.coord); });
    return free;
}

// The proxy's token of each wave's users from their final norms `rows`, [wave], by each TP index's share of the head
// (`shares`, whose rows it sets): [wave][user].
std::vector<std::vector<uint32_t>> wave_head_tokens(std::vector<HeadData> &shares,
                                                    const std::vector<std::vector<uint16_t>> &rows) {
    std::vector<std::vector<uint32_t>> tokens;
    for (const std::vector<uint16_t> &wave : rows) {
        std::vector<HeadBest> best(TT_EP32_HEAD_TOKENS, {-INFINITY, 0u});
        for (uint32_t tp = 0; tp < TT_EP32_TP; ++tp) {
            shares[tp].rows = wave;
            head_keep_best(best, head_bests(head_expected(shares[tp]), tp * head_rows));
        }
        tokens.push_back(head_best_rows(best));
    }
    return tokens;
}

// Each wave's tokens of `block`'s users on its chips' wave gates (TtEp32TopJob tokens_addr, records holding `nonce`)
// against the proxy's `want`, [wave][user]. Returns how many.
size_t check_wave_tokens(TtSimApi &api, const std::vector<size_t> &block, const std::vector<uint32_t> &gates,
                         const std::vector<std::vector<uint32_t>> &want, uint32_t nonce) {
    size_t checked = 0;
    for (size_t chip : block) {
        std::vector<uint32_t> records(want.size() * qkv_users * TT_EP32_FLAG_STRIDE / sizeof(uint32_t));
        read_tile_bytes(api, chip, gates[chip], wave_tokens_addr, records.data(), records.size() * sizeof(uint32_t));
        for (size_t w = 0; w < want.size(); ++w) {
            for (uint32_t u = 0; u < qkv_users; ++u) {
                const uint32_t *t = records.data() + (w * qkv_users + u) * TT_EP32_FLAG_STRIDE / sizeof(uint32_t);
                if (t[0] != nonce || t[2] != want[w][u]) {
                    throw std::runtime_error("wave head: chip " + std::to_string(chip) + " wave " + std::to_string(w) +
                                             " user " + std::to_string(u) + "'s token is row " + std::to_string(t[2]) +
                                             ", the proxy's " + std::to_string(want[w][u]));
                }
            }
            checked += qkv_users;
        }
    }
    return checked;
}

// Every step's tokens of `block`'s users in its chips' logs (TtEp32TopJob log_addr) against the proxy's `logged`,
// [step][wave][user]. Returns how many.
size_t check_wave_log(TtSimApi &api, const std::vector<size_t> &block,
                      const std::vector<std::vector<std::vector<uint32_t>>> &logged) {
    const size_t users = logged.front().size() * qkv_users;
    std::vector<uint32_t> log(logged.size() * users);
    size_t checked = 0;
    for (size_t chip : block) {
        read_tile_bytes(api, chip, dram_endpoint(qkv_rope_channel, 0u).coord, head_log_dram, log.data(),
                        log.size() * sizeof(uint32_t));
        for (size_t s = 0; s < logged.size(); ++s) {
            for (size_t w = 0; w < logged[s].size(); ++w) {
                for (uint32_t u = 0; u < qkv_users; ++u) {
                    const uint32_t got = log[s * users + w * qkv_users + u];
                    if (got != logged[s][w][u]) {
                        throw std::runtime_error("wave head log: chip " + std::to_string(chip) + " step " +
                                                 std::to_string(s) + " wave " + std::to_string(w) + " user " +
                                                 std::to_string(u) + " logged row " + std::to_string(got) +
                                                 ", the proxy's " + std::to_string(logged[s][w][u]));
                    }
                }
            }
        }
        checked += log.size();
    }
    return checked;
}

// O (with `qkv`, qkv, the attention and O), RS8, the owner phase and the routed dispatch over `waves` waves of 4
// users a chip, the MoE of `shape` once, then the routed combine and AG8 over the waves, for `layers`
// layers (past one, with qkv), each layer's qkv on the AG8 of the layer before; with qkv, the first's on an AG8 of
// each wave's embedding (load_wave_embed) and the last's AG8 to the LM head and its argmax a wave at a time. Checks
// the last layer's last wave's O outputs, its MoE and combine, whose residuals are the owner phase's in place, and its
// last wave's AG8 in the last chip's block (check_wave_combine), with qkv that block's head of the last wave and every
// wave's tokens; with one layer and no qkv every chip's and every expert's tokens and maps (the owner phase's norms
// and choices), else the block's alone, which the proxy follows. An expert past its blocks' tokens takes more rounds,
// a wave's rows from wherever their round left them (MoeRows staged).
WaveRun run_ep32_wave_layer(TtSimApi &api, const EthPorts &ports, const EthGrid &grid, double mhz,
                            const Ep32MoeShape &shape, uint32_t waves, bool qkv, uint32_t layers, uint32_t steps,
                            uint32_t timeline) {
    const size_t chips = ports.size();
    if (timeline != UINT32_MAX && timeline >= chips) {
        throw std::runtime_error("wave layer: --timeline takes a chip below " + std::to_string(chips));
    }
    if (waves < 2u || waves > TT_EP32_ATTN_WAVES) {
        throw std::runtime_error("wave layer: 2 to " + std::to_string(TT_EP32_ATTN_WAVES) + " waves");
    }
    if (qkv && waves % TT_EP32_HEAD_INPUTS) {
        throw std::runtime_error("wave layer: the head's passes take " + std::to_string(TT_EP32_HEAD_INPUTS) +
                                 " waves each, not a part of " + std::to_string(waves));
    }
    if (layers == 0 || (layers > 1u && !qkv)) {
        throw std::runtime_error("wave layer: one layer, or more with qkv");
    }
    if (steps == 0 || (steps > 1u && !qkv) || steps > wave_layer_context) {
        throw std::runtime_error("wave layer: one step, or more with qkv, up to the context");
    }
    if (ep32_kv_dram + uint64_t(layers) * attn_layer_kv_bytes > embed_dram) {
        throw std::runtime_error("wave layer: " + std::to_string(layers) + " layers' KV reach the embedding's DRAM");
    }
    const ComposeLayout l = compose_layout(waves);
    const uint32_t rs8_go = ep32_counter(ep32_counter_rs8_go), go = ep32_counter(ep32_counter_go);
    const uint32_t ag8_go = ep32_counter(ep32_counter_ag8_go);
    const uint32_t rs8_used = ep32_counter(ep32_counter_rs8_used);
    const uint32_t ag8_free = ep32_counter(ep32_counter_ag8_free), moe_done = ep32_counter(ep32_counter_moe_done);
    const uint32_t head_done = ep32_counter(ep32_counter_head_done);
    // With qkv, each chip's qkv, attention and O of the waves' users, the last step's at wave_layer_context positions
    // (compose-bench), every chip the same users and KV head; the planners keep the roles apart that the waves' L1
    // needs (ep32_wave_roles_share).
    const std::vector<uint32_t> contexts =
        attn_bench_contexts(waves * qkv_users, wave_layer_context + 1u - steps, false, false);
    const std::vector<uint32_t> positions = qkv_context_positions(contexts);
    std::vector<AttnChip> a;
    std::vector<QkvChip> q;
    std::vector<Rs8Chip> c(chips);
    std::vector<MoeCombineChip> m;
    std::vector<uint32_t> gates;
    std::vector<std::array<uint32_t, 2>> routers;
    std::vector<std::array<uint32_t, qkv_blocks>> hubs;
    for (size_t chip = 0; chip < chips; ++chip) {
        Rs8Chip &rc = c[chip];
        rc.workers = chip_workers(api, chip);
        rc.tp = rs8_tp_index(grid, chip);
        rc.owner = plan_owner_chip(chip, rc.workers);
        std::vector<uint32_t> no_hub, taken;
        // The attention's readers and mergers and qkv's producers are never the owner's norm workers or routers, whose
        // per-wave jobs wait out RS8, the routers and the dispatch's routes, so that those waits never hold a wave's
        // stream from DRAM behind them, or the combine's spread worker (combine_wave_places).
        std::vector<uint32_t> owner_coords = owner_norm_workers(rc.owner);
        owner_coords.insert(owner_coords.end(), rc.owner.router_coords.begin(), rc.owner.router_coords.end());
        if (qkv) {
            std::vector<TensixWorker> streams;
            std::copy_if(rc.workers.begin(), rc.workers.end(), std::back_inserter(streams),
                         [&](const TensixWorker &w) { return !ep32_holds(owner_coords, w.coord); });
            a.push_back(plan_attn_chip(chip, streams, contexts, owner_norm_workers(rc.owner)));
            a.back().channels = attn_read_order(contexts, steps, false);
            a.back().o_input = l.hub_input;
            a.back().wave_jobs = true;
            no_hub = a.back().coords;
            no_hub.push_back(a.back().o_hub);
            taken = no_hub;
            taken.insert(taken.end(), a.back().merger_coords.begin(), a.back().merger_coords.end());
            taken.push_back(a.back().gate);
        }
        // The combine's planner loads the next image during the MoE (check_early_image): none of the attention's roles.
        m.push_back(plan_moe_combine_chip(chip, rc.workers, shape, no_hub, taken));
        m.back().moe.token_stage = dispatch_token_stage_addr;
        taken.insert(taken.end(), m.back().taken.begin(), m.back().taken.end());
        std::vector<uint32_t> own = ep32_free_workers(
            chip, rc.workers, taken, 3u, "the wave layer's gate and the dispatch's route and land workers");
        taken.insert(taken.end(), own.begin(), own.end());
        const uint32_t o_hub =
            qkv ? a.back().o_hub : ep32_free_workers(chip, rc.workers, taken, 1u, "the wave layer's O hub")[0];
        taken.push_back(o_hub);
        own.push_back(o_hub);
        hubs.push_back(plan_ag8_chip_hubs(chip, rc.workers, taken));
        own.insert(own.end(), hubs.back().begin(), hubs.back().end());
        rc.o = plan_o_chip(chip, o_hub,
                           qkv ? wave_attn_o_hosts(a.back(), rc.workers, m.back(), own)
                               : wave_o_hosts(rc.workers, m.back(), own),
                           l.o, o_blocks);
        rc.o.waves = waves;
        rc.o.hub_input = l.hub_input;
        rc.o.go_addr = rs8_go;
        if (qkv) {
            // The attention's gate counts qkv in a wave range of its own, which a gather's would follow.
            own.push_back(a.back().gate);
            // qkv's producers are never the owner's workers or the combine's spread worker (ep32_wave_roles_share),
            // the wave gate or the dispatch's route and land workers, whose per-wave jobs would join qkv's waves and
            // hold the next wave's qkv behind this wave's dispatch, or the MoE hubs, whose three jobs would overflow a
            // merger's program, or the combine's planner (check_early_image).
            std::vector<uint32_t> skip = owner_coords;
            skip.insert(skip.end(), {own[0], own[1], own[2], m.back().planner, m.back().spread});
            skip.insert(skip.end(), m.back().moe.hubs.begin(), m.back().moe.hubs.end());
            q.push_back(compose_qkv_chip(chip, rc.workers, a.back(), positions, false, skip));
        }
        // Never the combine's planner or spread worker: their per-wave jobs of a layer's tail would join the next
        // layer's gathers, holding the tail's next wave behind the next layer's first.
        std::vector<uint32_t> no_gather = own;
        no_gather.insert(no_gather.end(), {m.back().planner, m.back().spread});
        rc.gatherers = rs8_gatherers(rc.workers, no_gather);
        gates.push_back(own[0]);
        // The dispatch's route and land workers, each its own; the land job leaves the maps on the combine's planner.
        routers.push_back({own[1], own[2]});
    }
    Rs8Plan r = plan_rs8(ports, grid, c);
    r.round_step = wave_round_step(r.plan, waves, "RS8");
    XferPlan ag8 = plan_xfer_ag_block(ports, grid, ag8_message_bytes, ag8_piece_bytes,
                                      [&](size_t chip, size_t sender) { return ag8_landing(c, hubs, chip, sender); });
    // On each end RS8's TX slots, then its RX slots, over which AG8's lie: no AG8 piece is where RS8's producers or
    // pushes write, so RS8's round waits on the ends only for its own round before (the peer's hello orders a track's
    // transfers' landings), while AG8's waits for the round before it on the track. AG8's TX slots apart as well would
    // let its round wait only for its own round before, about 25% e2e at B ~ 1K (projected): the tightest
    // relay ends are 26.5 KB short with FP32 partials, which RS8 in BF16 (a precision loss a model may take) or AG8's
    // ends pulling their pieces from the producers' L1 would free.
    const auto rs8_rx = [&](const EthEnd &end) { return xfer_align(TT_ETH_TX_ADDR + xfer_end_slots(r.plan, end).tx); };
    xfer_pack_slots(r.plan, [](const EthEnd &) { return TT_ETH_TX_ADDR; }, rs8_rx);
    rs8_refresh_slots(r);
    xfer_pack_slots(ag8, rs8_rx, [&](const EthEnd &end) { return rs8_rx(end) + xfer_end_slots(ag8, end).tx; });
    // Each end's routed rings past its RS8 and AG8 slots, so that the route jobs' rows never wait for those
    // transfers: the combine's in the first half of the rest and the dispatch's in the second, on tracks of their own,
    // so that a layer's dispatch runs beside the combine of the layer before.
    const auto routed_low = [&](const EthEnd &end) {
        return (std::max(xfer_end_top(r.plan, end), xfer_end_top(ag8, end)) + 63u) & ~63u;
    };
    const auto routed_mid = [&](const EthEnd &end) {
        return routed_low(end) + ((wave_slots_end - routed_low(end)) / 2u & ~63u);
    };
    const RoutePlan combine_plan = plan_route(ports, grid, 1u, route_row_bytes, [&](const EthEnd &end) {
        return RouteRoom{routed_low(end), routed_mid(end)};
    });
    const RoutePlan dispatch_plan = plan_route(ports, grid, 2u, route_row_bytes, [&](const EthEnd &end) {
        return RouteRoom{routed_mid(end), wave_slots_end};
    });
    // qkv's input is AG8's: block b's from hub b, to band b.
    for (size_t chip = 0; chip < q.size(); ++chip) {
        const std::vector<std::vector<TensixWorker>> bands = moe_bands(c[chip].workers, qkv_blocks);
        for (size_t i = 0; i < q[chip].producers.size(); ++i) {
            const std::vector<TensixWorker> &band = bands[i / (qkv_producers / qkv_blocks)];
            if (std::none_of(band.begin(), band.end(),
                             [&](const TensixWorker &w) { return w.coord >> 6 == q[chip].producers[i] >> 6; })) {
                throw std::runtime_error("wave layer: chip " + std::to_string(chip) + "'s qkv producer " +
                                         std::to_string(i) + " is outside its AG8 hub's band");
            }
        }
    }

    // Each layer's data at the first step, which the device's programs take, the proxy's past layer 0 following the
    // last chip's block (check_wave_combine).
    Ep32Source source;
    source.embed_row = embed_row;
    source.embed_norm = embed_norm_weight();
    const WaveEmbed embed = qkv ? wave_embed(source, wave_bench_tokens(waves)) : WaveEmbed{};
    const uint32_t held = shape.blocks * TT_EP32_TOKEN_BLOCK;
    const std::vector<size_t> block(r.block_of[chips - 1u].begin(), r.block_of[chips - 1u].end());
    std::vector<WaveLayerData> data = wave_step_data(c, r, contexts, waves, qkv, held, layers, 0u, {}, embed, block);

    // RS8's own pieces are its gathers' and AG8's the combine norms' (TtEp32GateJob tails); the routed transfers' rows
    // are the route jobs'. The combine and AG8 run a loop layer after the layer they carry (wave_xfer_loop), so their
    // configs' nonces are a step less; the engine adds each loop layer's step. Gate jobs post every start: RS8's and
    // AG8's a round a wave, the routed transfers' once a layer, each over every wave.
    const uint32_t base = ep32_nonce(), back = 0u - layer_nonce_step;
    const WaveNonces first = wave_nonces(base, 0u), last_n = wave_nonces(base, layers - 1u);
    // A step's nonces and tags are the step before's an epoch on (TtEp32Layer epoch_step), as the ETH engine's loop
    // steps them. Past one step, the next step's RS8 and the embedding's AG8 take the slots of the head's transfer of
    // the step before, whose result and tokens the host stands in for before the first.
    const uint32_t epoch = (layers + 2u) * layer_nonce_step, prior_head = tt_nonce_add(last_n.head, 0u - epoch);
    const uint32_t lead_run = steps > 1u ? uint32_t(wave_head) : TT_XFER_NONE;
    const uint32_t lead_nonce = steps > 1u ? prior_head : 0u;
    RouteUses dispatch_uses, combine_uses;
    std::vector<TtRouteConfig> dispatch_configs, combine_configs;
    // With qkv, the head's all-gather after the loop: each chip's gathered bests of every wave to the top job of every
    // chip of its block, on the wave gate.
    XferPlan head_plan;
    if (qkv) {
        head_plan = plan_xfer_ag_block(ports, grid, waves * head_top_bytes, waves * head_top_bytes,
                                       [&](size_t chip, size_t sender) {
                                           return std::pair<uint32_t, uint32_t>{
                                               gates[chip], wave_top_landing + c[sender].tp * waves * head_top_bytes};
                                       });
    }
    std::vector<XferRun> runs(qkv ? wave_xfers : wave_looped);
    if (qkv) {
        runs[wave_head] = {&head_plan, XferWord{}, tt_nonce_add(first.head, back)};
    }
    runs[wave_combine] = {&combine_plan.xfer, XferWord{}, tt_nonce_add(first.moe, back)};
    runs[wave_ag8] = {&ag8, XferWord{}, tt_nonce_add(first.ag8, back)};
    runs[wave_rs8] = {&r.plan, XferWord{}, first.nonce};
    runs[wave_dispatch] = {&dispatch_plan.xfer, XferWord{}, first.dispatch};
    runs[wave_combine].routed = &combine_configs;
    runs[wave_combine].track = combine_plan.track;
    runs[wave_dispatch].routed = &dispatch_configs;
    runs[wave_dispatch].track = dispatch_plan.track;
    for (XferRun &x : runs) {
        x.gated = true;
    }
    for (uint32_t run : {wave_rs8, wave_ag8}) {
        runs[run].rounds = waves;
    }
    runs[wave_rs8].round_step = r.round_step;
    runs[wave_ag8].round_step = wave_round_step(ag8, waves, "AG8");

    // Each layer's span (qkv to the MoE) and tail (the combine and AG8), the last layer first, so that the first's host
    // writes to L1 are the ones left.
    std::vector<std::vector<Ep32Programs>> spans(chips, std::vector<Ep32Programs>(layers)), tails = spans;
    for (uint32_t k = layers; k-- > 0;) {
        const WaveLayerData &ld = data[k];
        const WaveNonces n = wave_nonces(base, k);
        const bool last = k + 1u == layers;
        for (size_t chip = 0; chip < chips; ++chip) {
            Rs8Chip &rc = c[chip];
            const MoeCombineChip &mc = m[chip];
            Ep32Programs &span = spans[chip][k], &tail = tails[chip][k];
            const auto [route, land] = routers[chip];
            OwnerSendLists sends = routed_layer_sends(route, mc.spread, n.dispatch);
            for (auto &pair : sends) {
                for (OwnerSends &shard : pair) {
                    shard.counts.push_back({gates[chip], rs8_used});
                }
            }
            // Each worker's per-wave jobs in a wave's order (join_ep32_wave_ranges).
            load_wave_gate(api, chip, gates[chip], rc.workers, runs, gate_norm_waiters(mc.owner, sends, go), n.owner, k,
                           lead_run, lead_nonce, waves, span);
            if (qkv) {
                load_compose_chip(api, q[chip], ld.qd, a[chip], ld.attn, rc.o, ld.od[0][chip], rc.workers, n.nonce, k,
                                  span);
            } else {
                load_o_chip(api, rc.o, ld.od[0][chip], n.nonce, rc.workers, span);
            }
            if (qkv) {
                // The input is the layer before's AG8 (layer 0's, the embedding's), a wave at a time, each round once
                // the attention's gate has counted the wave before's qkv done with it.
                const uint32_t hub_nonce = wave_nonces(base, k - 1u).moe;
                patch_ep32_jobs<TtEp32QkvJob>(span, TT_EP32_KIND_QKV,
                                              [&](TtEp32QkvJob &j) { j.ready_nonce = hub_nonce; });
                add_ep32_kind_patch(span, TT_EP32_KIND_QKV,
                                    ep32_wave_patch(offsetof(TtEp32QkvJob, ready_nonce), TT_EP32_PATCH_NONCE, 1u));
                patch_ep32_program_jobs<TtEp32HubJob>(span.at(a[chip].gate), TT_EP32_KIND_HUB, [&](TtEp32HubJob &j) {
                    j.done_coord = gates[chip];
                    j.done_addr = ag8_free;
                });
            }
            std::vector<OwnerData> owners;
            for (uint32_t w = 0; w < waves; ++w) {
                owners.push_back(ld.want[w][chip]);
                // The device's first residuals come from the embedding, so the host leaves them poisoned.
                if (k == 0 && qkv) {
                    owners.back().residual.fill(std::vector<float>(TT_GPT_OSS_DIM, NAN));
                }
            }
            load_rs8_chip(api, chip, rc, r, owners, sends, n.nonce, n.owner, n.nonce, rs8_go, span);
            // Without qkv, the host stands in for the attention's mergers on the O hub.
            for (uint32_t w = 0; w < waves && !qkv; ++w) {
                write_tile_bytes(api, chip, rc.o.hub, rc.o.hub_input + w * o_input_bytes,
                                 ep32_pair_input(ld.od[w][chip].rows, o_users, TT_EP32_O_K_TILES).data(),
                                 o_input_bytes);
                write_u32(api, open_tile_l1(api, chip, rc.o.hub, attn_o_count + w * TT_EP32_FLAG_STRIDE), o_users);
            }
            // Each routed transfer's rings are its own of the layer before.
            const WaveNonces before = wave_nonces(base, k ? k - 1u : 0u);
            load_wave_dispatch(api, dispatch_plan, chip, mc, route, land, gates[chip], sends, n.dispatch, n.moe,
                               k ? uint32_t(wave_dispatch) : TT_XFER_NONE, k ? before.dispatch : 0u, waves,
                               dispatch_uses, span);
            write_moe_strips(api, chip, mc.moe, ld.weights[chip], k);
            load_moe_chip(api, chip, mc.moe, ld.weights[chip], n.moe, MoeRows{0u, 0u, 1u, 0u, true}, k, span);
            add_moe_done_gate(api, chip, gates[chip], rc.workers, mc.moe, n.done, span);

            add_moe_rows(tail, span, mc.moe, MoeRows{mc.planner, routed_rows_count, waves, n.moe});
            OwnerSendLists next_sends = ag8_sends(ag8, chip, ag8_landing(c, hubs, chip, chip), owner_wave_pair_addr);
            const std::vector<uint32_t> ag8_waiters = gate_norm_waiters(mc.owner, next_sends, ag8_go);
            load_wave_combine(api, chip, mc, combine_plan, chips, ld.want[0][chip], next_sends, n.moe,
                              k ? uint32_t(wave_combine) : TT_XFER_NONE, k ? before.moe : 0u, waves, combine_uses,
                              tail);
            // AG8's round w once the ends have left the round before it, whose slots it shares (RS8's last, then the
            // next layer's RS8 round w - 1, joined round by round, or AG8's own past the last layer), both hubs have
            // armed their landings again and the next layer's qkv is done with the wave before's input (in the first
            // wave, the layer before's last); past the last layer, with qkv, to the head, once it is done with the wave
            // before's.
            const uint32_t ag8_count = qkv_blocks + (qkv ? 1u : 0u);
            load_wave_ag8(api, chip, gates[chip], hubs[chip], rc.workers, runs, k + 1u, wave_rs8, n.nonce,
                          last ? xfer_alone_before(wave_ag8)
                               : xfer_joined_before(wave_ag8, wave_rs8, wave_rs8_lag, waves, wave_ag8),
                          ag8_waiters, n.moe, qkv_blocks, ag8_count, ag8_count, l.qkv.input, last && qkv, waves, tail);
        }
    }

    // With qkv, image 0's tail: each wave's embedding by the tokens on the gate (the host's, then the head's of the
    // step before), as a layer -1's combine norms and AG8 in loop layer 0, ahead of layer 0's RS8 on the ends. AG8's
    // first round takes the head's last pass's frees of the step before, which the host presets. Past one step, every
    // chip's DRAM holds the whole embedding.
    std::vector<Ep32Programs> embeds(chips);
    const WaveNonces e = wave_nonces(base, 0u - 1u);
    if (qkv && steps > 1u) {
        const std::vector<std::vector<uint16_t>> table = embed_table(source);
        host_parallel(chips * TT_EP32_EMBED_CHANNELS, [&](size_t i) {
            const uint32_t channel = uint32_t(i % TT_EP32_EMBED_CHANNELS);
            write_tile_bytes(api, i / TT_EP32_EMBED_CHANNELS, dram_endpoint(channel, 0u).coord, embed_dram,
                             table[channel].data(), table[channel].size() * sizeof(uint16_t));
        });
    }
    for (size_t chip = 0; chip < chips && qkv; ++chip) {
        const MoeCombineChip &mc = m[chip];
        OwnerData od = data[0].want[0][chip];
        od.embed_norm_weight = source.embed_norm;
        OwnerSendLists sends = ag8_sends(ag8, chip, ag8_landing(c, hubs, chip, chip), owner_wave_pair_addr);
        const std::vector<uint32_t> waiters = gate_norm_waiters(mc.owner, sends, ag8_go);
        load_wave_embed(api, chip, mc.owner, od, c[chip].tp, gates[chip], sends, e.moe, prior_head, waves,
                        embeds[chip]);
        load_wave_ag8(api, chip, gates[chip], hubs[chip], c[chip].workers, runs, 0u, lead_run, lead_nonce,
                      xfer_joined_before(wave_ag8, wave_rs8, wave_rs8_lag, waves, wave_ag8), waiters, e.moe,
                      qkv_blocks + TT_EP32_HEAD_INPUTS, qkv_blocks + TT_EP32_HEAD_INPUTS, qkv_blocks + 1u, l.qkv.input,
                      false, waves, embeds[chip]);
        for (uint32_t w = 0; w < waves; ++w) {
            write_token_records(api, chip, gates[chip], wave_tokens_addr + w * qkv_users * TT_EP32_FLAG_STRIDE,
                                embed.tokens[w], prior_head);
            if (steps == 1u) {
                write_embed_rows(api, source, chip, embed.tokens[w], c[chip].tp);
            }
        }
    }

    // With qkv, the head in the last layer's tail: each reader's pass every TT_EP32_HEAD_INPUTS waves over the chip's
    // share on those waves' inputs (wave_head_layout), its records in each wave's own place and its reducer's bests
    // into the waves' gathered bests on the wave gate, the first reducer freeing the inputs for AG8's next rounds; then
    // once AG8 is done the head's all-gather and the top job over every wave, whose tokens the next step's embedding
    // reads (wave_tokens_addr) and its log keeps, and which past one step tells every worker that the head is done with
    // its L1. The block's chips take the head's strips, past one step every chip, the others keeping what their DRAM
    // holds.
    std::vector<HeadChip> heads(chips);
    std::vector<HeadData> shares(qkv ? TT_EP32_TP : 0u);
    host_parallel(shares.size(), [&](size_t tp) { shares[tp] = head_data(head_seed + uint32_t(tp)); });
    const HeadTopLayout top_layout{wave_top_gather, wave_top_landing, wave_top_scratch, waves * head_top_bytes};
    for (size_t chip = 0; chip < chips && qkv; ++chip) {
        Ep32Programs &tail = tails[chip][layers - 1u];
        const uint32_t gate = gates[chip];
        heads[chip] = plan_head_chip(chip, wave_head_workers(c[chip].workers, m[chip], gate, hubs[chip]));
        const HeadChip &h = heads[chip];
        const HeadGather gather{gate, wave_top_gather, ep32_counter(ep32_counter_head_gather)};
        for (uint32_t reader = 0; reader < h.readers.size(); ++reader) {
            TtEp32HeadJob job =
                head_reader_job(h, wave_head_layout, reader, last_n.head, ep32_counter(ep32_counter_head_ready),
                                qkv_blocks, c[chip].tp * head_rows, gather);
            job.ready_nonce = last_n.moe;
            job.inputs = 0u;
            job.ready_stride = wave_head_ready_stride;
            if (reader == 0) {
                job.free_coord = gate;
                job.free_addr = ag8_free;
            }
            add_ep32_job(tail, h.coords[reader], job);
            loop_ep32_job(tail, h.coords[reader], waves,
                          {ep32_wave_patch(offsetof(TtEp32HeadJob, ready_nonce), TT_EP32_PATCH_NONCE, 1u),
                           ep32_wave_patch(offsetof(TtEp32HeadJob, inputs), TT_EP32_PATCH_PARITY, TT_EP32_HEAD_INPUTS),
                           ep32_wave_patch(offsetof(TtEp32HeadJob, top_addr), TT_EP32_PATCH_STEP,
                                           uint32_t(h.readers.size()) * TT_EP32_FLAG_STRIDE),
                           ep32_wave_patch(offsetof(TtEp32HeadJob, gather_addr), TT_EP32_PATCH_STEP, head_top_bytes)},
                          false);
        }
        TtEp32TopJob top = head_top_job(head_plan, chip, gate, c[chip].tp, top_layout, waves * qkv_users,
                                        wave_tokens_addr, last_n.head);
        top.done_addr = steps > 1u ? head_done : 0u;
        std::tie(top.done_rect, top.done_tiles) = ep32_worker_rect(c[chip].workers);
        top.log_coord = dram_endpoint(qkv_rope_channel, 0u).coord;
        top.log_addr = head_log_dram;
        TtEp32GateJob head_gate =
            layer_gate_job(api, chip, gate, runs, wave_head, layers, wave_ag8, last_n.ag8, true, {gate}, last_n.head);
        head_gate.go_addr = ep32_counter(ep32_counter_head_go);
        add_ep32_job(tail, gate, head_gate);
        write_u32(api, open_tile_l1(api, chip, gate, ep32_counter(ep32_counter_head_gather)), 0u);
        add_ep32_job(tail, gate, top);
        if (steps > 1u || ep32_holds(block, chip)) {
            write_head_strips(api, h, wave_head_layout, shares[c[chip].tp]);
        }
    }

    // Image s: layer s - 1's tail (image 0's, the embedding's), then layer s's span, wave by wave; the last the last
    // layer's tail alone. A worker loads the next image to its L1 once the chip's MoE is done, but the combine's
    // planner, whose L1 the MoE leaves alone, without waiting for it, so that it plans the combine's first wave while
    // the readers stream.
    std::vector<std::vector<Ep32Programs>> images(chips, std::vector<Ep32Programs>(layers + 1u));
    std::vector<uint32_t> image_nonces;
    for (uint32_t s = 0; s <= layers; ++s) {
        image_nonces.push_back(s < layers ? wave_nonces(base, s).nonce : wave_nonces(base, layers - 1u).moe);
    }
    for (size_t chip = 0; chip < chips; ++chip) {
        for (uint32_t s = 0; s <= layers; ++s) {
            Ep32Programs &image = images[chip][s];
            image = s ? std::move(tails[chip][s - 1u]) : std::move(embeds[chip]);
            lag_ep32_wave_jobs(image, [](uint32_t, uint32_t kind) { return wave_tail_lag(kind); });
            if (s < layers) {
                lag_ep32_wave_jobs(spans[chip][s], [&](uint32_t coord, uint32_t kind) {
                    return wave_span_lag(kind, coord == c[chip].o.hub);
                });
                order_ep32_wave_jobs(spans[chip][s]);
                append_ep32_programs(image, spans[chip][s]);
            }
            join_ep32_wave_ranges(image);
        }
        fill_ep32_images(images[chip], image_nonces, waves);
        // To the workers' mirrors last image first, before the first goes to their L1 and lets them start.
        for (uint32_t s = layers + 1u; s-- > 0;) {
            // Past one step the last image's next is the next step's first, once the head is done with its L1.
            const bool to_next = s == layers && steps > 1u;
            const Ep32LayerLink link{
                s, layers + 1u, to_next ? head_done : 0u, to_next ? last_n.head : 0u, 0u, 0u, 0u, steps, epoch};
            Ep32Programs rest = images[chip][s], planner;
            if (s < layers) {
                planner.insert(rest.extract(m[chip].planner));
                if (s) {
                    check_early_image(chip, m[chip].planner, planner.at(m[chip].planner));
                }
                load_ep32_layer(api, chip, planner, link);
            }
            Ep32LayerLink after_moe = link;
            if (s < layers) {
                after_moe.done_addr = moe_done;
                after_moe.done_nonce = wave_nonces(base, s).done;
            }
            load_ep32_layer(api, chip, rest, after_moe);
        }
    }

    dispatch_configs = route_configs(dispatch_plan, dispatch_uses, waves);
    combine_configs = route_configs(combine_plan, combine_uses, waves);
    for (size_t chip = 0; chip < chips; ++chip) {
        clear_moe_spill_stats(api, chip, m[chip].moe);
    }
    load_xfers(api, runs, wave_xfer_loop(layers, qkv, steps));
    const std::vector<EthEnd> ends = xfer_launch_ends(runs);
    for (const EthEnd &end : steps > 1u ? ends : std::vector<EthEnd>{}) {
        write_u32(api, open_eth_l1(api, end, TT_XFER_RESULT_ADDR(wave_head)), prior_head);
    }
    release_eth_ends(api, ends);
    const auto at = std::chrono::steady_clock::now() + std::chrono::milliseconds(100);
    std::vector<uint32_t> starts(chips);
    for (size_t chip = 0; chip < chips; ++chip) {
        starts[chip] = start_ep32_chip(api, chip, images[chip][0], mhz, at);
    }
    const std::vector<uint32_t> end_starts = post_xfer_starts(api, runs, chips, mhz, at);
    check_ep32_lead(at, "wave layer");
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    std::string stuck;
    WaveRun run;
    // The last step's last layer, an epoch a step on.
    const WaveNonces n = wave_nonces(base, layers - 1u + (steps - 1u) * (layers + 2u));
    run.rs8_us = xfer_run_us(api, r.plan, wave_rs8, n.nonce, end_starts, mhz, deadline, stuck);
    run.dispatch_us = xfer_run_us(api, dispatch_plan.xfer, wave_dispatch, n.dispatch, end_starts, mhz, deadline, stuck);
    run.combine_us = xfer_run_us(api, combine_plan.xfer, wave_combine, n.moe, end_starts, mhz, deadline, stuck);
    run.ag8_us = xfer_run_us(api, ag8, wave_ag8, n.ag8, end_starts, mhz, deadline, stuck);
    if (qkv) {
        run.head_us = xfer_run_us(api, head_plan, wave_head, n.head, end_starts, mhz, deadline, stuck);
    }
    hold_eth_ends(api, ends);
    for (size_t chip = 0; chip < chips; ++chip) {
        const Ep32Run span = finish_ep32_chip(api, chip, images[chip][0], deadline, stuck);
        if (!stuck.empty()) {
            continue;
        }
        // L1 holds the last image's ends.
        const uint32_t spread =
            compose_last_end(api, chip, {m[chip].spread}, images[chip].back(), TT_EP32_KIND_SPREAD, starts[chip]);
        run.spread_us = std::max(run.spread_us, double(spread - starts[chip]) / mhz);
        run.us = std::max(run.us, double(span.end - starts[chip]) / mhz);
    }
    if (!stuck.empty()) {
        throw std::runtime_error("wave layer: did not finish:" + stuck);
    }
    for (size_t chip = 0; chip < chips; ++chip) {
        add_moe_spill_stats(api, chip, m[chip].moe, run.spills);
    }
    if (timeline != UINT32_MAX) {
        std::set<uint32_t> coords;
        for (const Ep32Programs &image : images[timeline]) {
            for (const auto &[coord, jobs] : image) {
                coords.insert(coord);
            }
        }
        run.timeline =
            ep32_timeline(api, timeline, std::vector<uint32_t>(coords.begin(), coords.end()), starts[timeline], mhz);
    }
    // The proxy through every step: a step's tokens the block's head's on the step before's last layer (every ring's
    // as the block's), each layer's rows of the steps before their newest.
    std::vector<std::vector<std::vector<uint32_t>>> logged; // [step][wave][user]
    std::vector<std::vector<std::vector<AttnRows>>> earlier(layers,
                                                            std::vector<std::vector<AttnRows>>(contexts.size()));
    for (uint32_t s = 0; s < steps && qkv; ++s) {
        if (s) {
            data = wave_step_data(c, r, contexts, waves, qkv, held, layers, s, earlier,
                                  wave_embed(source, logged.back()), block);
        }
        logged.push_back(wave_head_tokens(shares, wave_combined(c, data.back(), block).rows));
        for (uint32_t k = 0; k < layers; ++k) {
            for (size_t u = 0; u < contexts.size(); ++u) {
                const AttnNewest &newest = data[k].newest[u];
                earlier[k][u].push_back({contexts[u] - 1u + s, newest.k, newest.v});
            }
        }
    }
    const WaveLayerData &ld = data.back();
    const uint32_t last = waves - 1u;
    std::vector<size_t> checked(chips);
    std::iota(checked.begin(), checked.end(), size_t(0));
    if (layers > 1u || steps > 1u) {
        checked = block;
    }
    for (size_t chip : checked) {
        run.checked += check_o_chip(api, c[chip].o, ld.od[last][chip]);
    }
    // AG8's broadcast to the qkv input lands over the MoE's hidden layers, which the combine check covers; with qkv the
    // head's input lands over the MoE's tokens.
    for (size_t chip = 0; chip < chips && layers == 1u && !qkv; ++chip) {
        run.checked += check_sized_dispatch_chip(api, chip, m[chip].moe, m[chip].planner, ld.d, ld.weights[chip], n.moe,
                                                 false, true);
    }
    // The last AG8 lands on the head's input with qkv, the last wave's in its turn.
    const uint32_t head_input = wave_head_layout.input + last % TT_EP32_HEAD_INPUTS * wave_head_input_bytes;
    run.checked += check_wave_combine(api, c, m, ld.layer, ld.weights, checked, block, qkv ? head_input : l.qkv.input,
                                      qkv ? qkv_input_bytes : 0u);
    if (qkv) {
        // The head's logits of the last wave on every chip of the block, every wave's tokens and every step's log.
        const std::vector<std::vector<uint16_t>> rows = wave_combined(c, ld, block).rows;
        for (size_t chip : block) {
            HeadData &d = shares[c[chip].tp];
            d.rows = rows.back();
            run.checked +=
                check_head_chip(api, heads[chip], wave_head_layout, d, n.head, c[chip].tp * head_rows).checked;
        }
        run.checked += check_wave_tokens(api, block, gates, logged.back(), n.head);
        run.checked += check_wave_log(api, block, logged);
    }
    return run;
}

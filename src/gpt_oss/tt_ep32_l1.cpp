// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// EP32 layer L1 map: every region a role keeps on a Tensix worker
// across one layer, the phases it holds live data in, and a check that no two regions which can share a worker while
// both live overlap. Included by tt_backend.cpp after every phase.

enum Ep32Phase : uint32_t {
    ep32_phase_qkv,
    ep32_phase_attn,
    ep32_phase_o,
    ep32_phase_rs8,
    ep32_phase_owner,
    ep32_phase_dispatch,
    ep32_phase_moe,
    ep32_phase_combine,
    ep32_phase_ag8,  // The next layer's input landing.
    ep32_phase_head, // After the last layer: the LM head and its argmax.
    ep32_phase_count,
};

constexpr uint32_t ep32_phases(Ep32Phase first, Ep32Phase last) {
    return (2u << last) - (1u << first);
}
constexpr uint32_t ep32_all_phases = ep32_phases(ep32_phase_qkv, ep32_phase_head);
// A counter holds zero from one use to the next, so it is live in every phase.
constexpr uint32_t ep32_counter_phases = ep32_all_phases;
// What the host writes before a launch (weights, armed landings, zeroed sums) is live from its start until used.
constexpr uint32_t ep32_loaded_until(Ep32Phase last) {
    return ep32_phases(ep32_phase_qkv, last);
}

// The roles a layer gives its workers. The planner keeps the MoE side's roles (norm shard through spread) on workers
// of their own; the attention side's can land on any worker, and `every` is a broadcast to every worker of a rect.
enum Ep32Role : uint32_t {
    ep32_role_every,
    ep32_role_qkv_producer,
    ep32_role_attn_reader,
    ep32_role_merger,
    ep32_role_o_hub,
    ep32_role_attn_gate,
    ep32_role_o_worker,
    ep32_role_rs8_gather,
    ep32_role_head_reader,
    ep32_role_head_top,
    ep32_role_norm,
    ep32_role_router,
    ep32_role_picker,
    ep32_role_moe_reader,
    ep32_role_moe_hub,
    ep32_role_planner,
    ep32_role_spread,
    ep32_role_ag8_hub,
    ep32_role_wave_gate,        // The wave layer's gate (TtEp32GateJob), RS8's, the routes' and AG8's rounds.
    ep32_role_dispatch_planner, // The wave layer's sized dispatch's planner and landing, apart from the combine's.
};

// The planners keep each group's roles on workers of their own: 1 the attention's readers, mergers, O hub and gate, 2
// the MoE side's roles; group 0 roles go anywhere.
constexpr uint32_t ep32_role_group(Ep32Role r) {
    if (r == ep32_role_attn_reader || r == ep32_role_merger || r == ep32_role_o_hub || r == ep32_role_attn_gate) {
        return 1u;
    }
    return r >= ep32_role_norm ? 2u : 0u;
}

constexpr bool ep32_roles_share(Ep32Role a, Ep32Role b) {
    return a == b || ep32_role_group(a) != ep32_role_group(b) || ep32_role_group(a) == 0u;
}

struct Ep32Region {
    const char *name;
    Ep32Role role;
    uint32_t start, end, live;
};

constexpr uint32_t ep32_l1_end = 0x180000u;
static_assert(ep32_counter_head_ready_end - ep32_counter_head_ready == qkv_blocks &&
              ep32_counter_head_inputs_ready_end - ep32_counter_head_inputs_ready ==
                  (TT_EP32_HEAD_INPUTS - 1u) * qkv_blocks);

constexpr Ep32Region ep32_l1_map[] = {
    {"firmware", ep32_role_every, 0u, TT_EP32_IMAGE_END, ep32_all_phases},
    {"first job, results, loads", ep32_role_every, TT_EP32_JOB_ADDR, TT_EP32_ROWS_READY_ADDR + TT_EP32_FLAG_STRIDE,
     ep32_all_phases},
    {"programs", ep32_role_every, TT_EP32_PROGRAM_ADDR, TT_EP32_PROGRAM_ADDR + TT_EP32_PROGRAM_JOBS *TT_EP32_JOB_BYTES,
     ep32_all_phases},
    {"wave patches", ep32_role_every, TT_EP32_WAVE_PATCH_ADDR,
     TT_EP32_WAVE_PATCH_ADDR + TT_EP32_WAVE_PATCHES * sizeof(TtEp32WavePatch), ep32_all_phases},
    {"timeline", ep32_role_every, TT_EP32_TRACE_ADDR, TT_EP32_TRACE_ADDR + TT_EP32_TRACE_ENTRIES * sizeof(TtEp32Trace),
     ep32_all_phases},
    {"rows table", ep32_role_every, TT_EP32_ROWS_ADDR, TT_EP32_JOB_ADDR,
     ep32_phases(ep32_phase_dispatch, ep32_phase_moe)},

    {"qkv input (the AG8 hub's broadcast to its band)", ep32_role_every, compose_qkv_layout.input,
     compose_qkv_layout.input + qkv_input_bytes, (1u << ep32_phase_ag8) | (1u << ep32_phase_qkv)},
    {"qkv ready flag", ep32_role_every, ep32_counter(ep32_counter_qkv_ready),
     ep32_counter(ep32_counter_qkv_ready) + TT_EP32_FLAG_STRIDE, ep32_counter_phases},
    {"loads landed count", ep32_role_ag8_hub, ep32_counter(ep32_counter_landed),
     ep32_counter(ep32_counter_landed) + TT_EP32_FLAG_STRIDE, ep32_counter_phases},
    {"MoE done", ep32_role_every, ep32_counter(ep32_counter_moe_done),
     ep32_counter(ep32_counter_moe_done) + TT_EP32_FLAG_STRIDE, ep32_counter_phases},
    {"head done", ep32_role_every, ep32_counter(ep32_counter_head_done),
     ep32_counter(ep32_counter_head_done) + TT_EP32_FLAG_STRIDE, ep32_counter_phases},
    {"RS8 go", ep32_role_every, ep32_counter(ep32_counter_rs8_go),
     ep32_counter(ep32_counter_rs8_go) + TT_EP32_FLAG_STRIDE, ep32_counter_phases},
    {"qkv strip", ep32_role_qkv_producer, compose_qkv_layout.strip, compose_qkv_layout.strip + qkv_strip_bytes,
     ep32_phases(ep32_phase_qkv, ep32_phase_qkv)},
    {"qkv outputs", ep32_role_qkv_producer, compose_qkv_layout.out, compose_qkv_layout.pack + 2u * qkv_array_bytes,
     ep32_phases(ep32_phase_qkv, ep32_phase_qkv)},
    {"attention gate counts", ep32_role_attn_gate, compose_gate_count, ep32_counter(ep32_counter_gate_end),
     ep32_counter_phases},
    {"attention ready flags", ep32_role_every, attn_stream_ready, attn_stream_ready_end,
     ep32_phases(ep32_phase_qkv, ep32_phase_attn)},

    {"attention units and stages", ep32_role_attn_reader, attn_stream_units,
     attn_stream_stages + 2u * TT_EP32_ATTN_STAGE_BYTES, ep32_loaded_until(ep32_phase_attn)},
    {"attention prefetched stages, read from the layer before's MoE end", ep32_role_attn_reader, attn_stream_prefetch,
     attn_stream_prefetch_end,
     ep32_phases(ep32_phase_qkv, ep32_phase_attn) | ep32_phases(ep32_phase_combine, ep32_phase_ag8)},
    {"attention partials", ep32_role_attn_reader, attn_stream_partials, attn_stream_ready,
     ep32_phases(ep32_phase_attn, ep32_phase_attn)},
    {"merger partials and output", ep32_role_merger, attn_merge_one_wave.sink(0u), attn_merge_one_wave.q(0u, 0u),
     ep32_loaded_until(ep32_phase_attn)},
    {"merger q", ep32_role_merger, attn_merge_one_wave.q(0u, 0u), attn_merge_one_wave.end(),
     ep32_phases(ep32_phase_qkv, ep32_phase_attn)},

    {"O input (the hub's, broadcast)", ep32_role_every, compose_o_layout.input, compose_o_layout.input + o_input_bytes,
     ep32_phases(ep32_phase_attn, ep32_phase_o)},
    {"O hub counts", ep32_role_o_hub, attn_o_count, ep32_counter(ep32_counter_o_free_end), ep32_counter_phases},
    {"O strips", ep32_role_o_worker, compose_o_layout.strips, compose_o_layout.strips + TT_EP32_O_STRIPS_BYTES,
     ep32_loaded_until(ep32_phase_o)},
    {"O outputs and lists", ep32_role_o_worker, compose_o_layout.output,
     compose_o_layout.output + TT_EP32_O_OUT_BYTES + o_lists_bytes, ep32_phases(ep32_phase_o, ep32_phase_o)},
    {"RS8 piece", ep32_role_rs8_gather, rs8_piece_addr, rs8_piece_addr + rs8_piece_bytes,
     ep32_phases(ep32_phase_o, ep32_phase_rs8)},
    {"RS8 count", ep32_role_rs8_gather, rs8_gather_count, rs8_gather_count + TT_EP32_FLAG_STRIDE, ep32_counter_phases},

    {"residual and norm grid", ep32_role_norm, owner_vectors_addr,
     owner_vectors_addr + TT_EP32_NORM_VECTORS *tt_ep32_norm_stride(owner_max_blocks), ep32_all_phases},
    {"owner pair", ep32_role_norm, owner_pair_addr, owner_logits_addr, ep32_phases(ep32_phase_o, ep32_phase_owner)},
    {"combine's pair", ep32_role_norm, owner_pair_addr, owner_logits_addr,
     ep32_phases(ep32_phase_combine, ep32_phase_ag8)},
    {"owner logits, choices, sums", ep32_role_norm, owner_logits_addr, owner_moe_addr,
     ep32_loaded_until(ep32_phase_owner)},
    {"owner count", ep32_role_norm, owner_count_addr, owner_count_addr + TT_EP32_FLAG_STRIDE, ep32_counter_phases},
    {"dispatch go", ep32_role_norm, ep32_counter(ep32_counter_go), ep32_counter(ep32_counter_go) + TT_EP32_FLAG_STRIDE,
     ep32_counter_phases},
    {"combine sums", ep32_role_norm, ep32_counter(ep32_counter_combine_sums),
     ep32_counter(ep32_counter_combine_sums_end), ep32_counter_phases},
    {"AG8 go", ep32_role_norm, ep32_counter(ep32_counter_ag8_go),
     ep32_counter(ep32_counter_ag8_go) + TT_EP32_FLAG_STRIDE, ep32_counter_phases},
    {"combine record and expert outputs", ep32_role_norm, owner_moe_addr, owner_send_addr,
     ep32_loaded_until(ep32_phase_combine)},
    {"norm send lists", ep32_role_norm, owner_send_addr, owner_ag8_send_end, ep32_all_phases},
    {"router strip", ep32_role_router, router_strip_addr, router_strip_addr + router_strip_bytes,
     ep32_loaded_until(ep32_phase_owner)},
    {"router pairs", ep32_role_router, router_input_addr,
     router_input_addr + TT_EP32_TOKEN_BLOCK_BYTES(TT_MVMUL_K_TILES), ep32_loaded_until(ep32_phase_owner)},
    {"router logits", ep32_role_router, router_output_addr,
     router_output_addr + TT_EP32_TOKEN_BLOCK * 16u * sizeof(float), ep32_loaded_until(ep32_phase_owner)},

    {"picker messages", ep32_role_picker, dispatch_message_addr, dispatch_message_end,
     ep32_phases(ep32_phase_qkv, ep32_phase_dispatch)},
    {"picker stage", ep32_role_picker, dispatch_stage_addr, dispatch_stage_end,
     ep32_phases(ep32_phase_dispatch, ep32_phase_dispatch)},
    {"picker own count", ep32_role_picker, dispatch_own_count_addr, dispatch_counters_end, ep32_counter_phases},
    {"hub slot counters", ep32_role_moe_hub, dispatch_slot_addr, dispatch_map_addr, ep32_counter_phases},
    {"hub arrivals", ep32_role_moe_hub, dispatch_done_addr, dispatch_routes_addr, ep32_counter_phases},
    {"hidden-layer arrivals and downs done", ep32_role_moe_hub, moe_count_addr, moe_ready_addr, ep32_counter_phases},
    {"maps", ep32_role_planner, dispatch_map_addr, dispatch_done_addr,
     ep32_phases(ep32_phase_dispatch, ep32_phase_combine)},
    {"routes", ep32_role_planner, dispatch_routes_addr, dispatch_map_count_addr,
     ep32_phases(ep32_phase_dispatch, ep32_phase_combine)},
    // The head's input lands on every worker in the last layer's AG8, and a head reader may begin while the chip's AG8
    // still reads its other roles' L1.
    {"head input (the last layer's AG8 hubs' broadcast)", ep32_role_every, head_launch_layout.input,
     head_launch_layout.input + qkv_blocks *qkv_input_bytes, ep32_phases(ep32_phase_ag8, ep32_phase_head)},
    {"head ready flags", ep32_role_every, ep32_counter(ep32_counter_head_ready),
     ep32_counter(ep32_counter_head_ready_end), ep32_counter_phases},
    {"head's later inputs' ready flags", ep32_role_every, ep32_counter(ep32_counter_head_inputs_ready),
     ep32_counter(ep32_counter_head_inputs_ready_end), ep32_counter_phases},
    {"head logits and records", ep32_role_head_reader, head_launch_layout.output, head_launch_layout.output_end,
     ep32_phases(ep32_phase_ag8, ep32_phase_head)},
    {"head top: gathered bests, each chip's landed, forced and logged rows", ep32_role_head_top, head_top_gather,
     head_top_end, ep32_phases(ep32_phase_ag8, ep32_phase_head)},
    {"tokens, until the next step's embedding", ep32_role_head_top, head_top_tokens,
     ep32_counter(ep32_counter_tokens_end), ep32_all_phases},
    {"spill stats", ep32_role_moe_hub, ep32_counter(ep32_counter_spill), ep32_counter(ep32_counter_spill_end),
     ep32_all_phases},
    {"head gather count and go", ep32_role_head_top, ep32_counter(ep32_counter_head_gather),
     ep32_counter(ep32_counter_head_go) + TT_EP32_FLAG_STRIDE, ep32_counter_phases},
    {"head stages", ep32_role_head_reader, head_launch_layout.stage, head_launch_layout.stage + 3u * head_strip_bytes,
     ep32_phases(ep32_phase_ag8, ep32_phase_head)},
    {"AG8 landing, armed", ep32_role_ag8_hub, ag8_stage_addr, ag8_stage_addr + qkv_input_bytes, ep32_all_phases},
    {"AG8 gate stage", ep32_role_ag8_hub, layer_gate_stage_addr, layer_gate_stage_addr + TT_EP32_GATE_STAGE_BYTES,
     ep32_phases(ep32_phase_combine, ep32_phase_ag8)},
    {"gate stage", ep32_role_planner, layer_gate_stage_addr, layer_gate_stage_addr + TT_EP32_GATE_STAGE_BYTES,
     ep32_phases(ep32_phase_rs8, ep32_phase_owner)},
    {"pickers' count", ep32_role_planner, dispatch_map_count_addr, dispatch_own_count_addr, ep32_counter_phases},

    {"MoE tokens", ep32_role_every, moe_input_addr, moe_hidden_addr, ep32_phases(ep32_phase_dispatch, ep32_phase_moe)},
    {"MoE hidden layers", ep32_role_every, moe_hidden_addr, moe_input_end, ep32_phases(ep32_phase_moe, ep32_phase_moe)},
    {"MoE ready flags", ep32_role_every, moe_ready_addr, moe_input_ready_addr + moe_ready_bytes,
     ep32_phases(ep32_phase_dispatch, ep32_phase_moe)},
    {"MoE strip ring", ep32_role_moe_reader, moe_ring_addr, moe_ring_addr + TT_EP32_MOE_STAGES *TT_BFP8_STRIP_BYTES,
     ep32_phases(ep32_phase_rs8, ep32_phase_moe)},
    {"MoE gate/up and down biases", ep32_role_moe_reader, moe_gate_addr, moe_stage_addr,
     ep32_phases(ep32_phase_moe, ep32_phase_moe)},
    {"MoE stage", ep32_role_moe_reader, moe_stage_addr, moe_bias_addr, ep32_phases(ep32_phase_moe, ep32_phase_moe)},
    {"MoE bias rows", ep32_role_moe_reader, moe_bias_addr, moe_bias_addr + moe_bias_bytes,
     ep32_loaded_until(ep32_phase_moe)},

    {"combine counts", ep32_role_planner, combine_rows_count_addr, combine_shape_addr, ep32_counter_phases},
    {"combine plan", ep32_role_planner, combine_shape_addr, combine_built_addr, ep32_loaded_until(ep32_phase_combine)},
    {"combine built count and go", ep32_role_planner, combine_built_addr, combine_go_addr + TT_EP32_FLAG_STRIDE,
     ep32_counter_phases},
    {"combine landing, top 4", ep32_role_spread, combine_land_addr, combine_top4_count_addr,
     ep32_loaded_until(ep32_phase_combine)},
    {"top 4 count", ep32_role_spread, combine_top4_count_addr, combine_top4_count_addr + TT_EP32_FLAG_STRIDE,
     ep32_counter_phases},
    {"later waves' top 4 and counts", ep32_role_spread, combine_top4_count_addr + TT_EP32_FLAG_STRIDE,
     combine_spread_stage_addr, ep32_counter_phases},
    {"spread stage", ep32_role_spread, combine_spread_stage_addr,
     combine_spread_stage_addr + combine_spread_stage_bytes, ep32_phases(ep32_phase_combine, ep32_phase_combine)},
};

// The B ~ 1K layer's map (tt_ep32_waves.cpp, with the attention block over waves in front of O), in the wave
// layouts. Its live phases widen over the waves (ep32_wave_live).
constexpr QkvLayout ep32_wave_qkv = compose_wave_qkv_layout;
constexpr OLayout ep32_wave_o = compose_wave_o_layout;
constexpr AttnMergeLayout ep32_wave_merge = attn_merge_layout(TT_EP32_ATTN_WAVES);
constexpr uint32_t ep32_wave_norm_end =
    owner_vectors_addr + (TT_EP32_NORM_VECTORS + 2u * TT_EP32_ATTN_WAVES) * tt_ep32_norm_stride(owner_max_blocks);
constexpr Ep32Region ep32_wave_l1_map[] = {
    {"firmware", ep32_role_every, 0u, TT_EP32_IMAGE_END, ep32_all_phases},
    {"first job, results, loads", ep32_role_every, TT_EP32_JOB_ADDR, TT_EP32_ROWS_READY_ADDR + TT_EP32_FLAG_STRIDE,
     ep32_all_phases},
    {"programs", ep32_role_every, TT_EP32_PROGRAM_ADDR, TT_EP32_PROGRAM_ADDR + TT_EP32_PROGRAM_JOBS *TT_EP32_JOB_BYTES,
     ep32_all_phases},
    {"wave patches", ep32_role_every, TT_EP32_WAVE_PATCH_ADDR,
     TT_EP32_WAVE_PATCH_ADDR + TT_EP32_WAVE_PATCHES * sizeof(TtEp32WavePatch), ep32_all_phases},
    {"timeline", ep32_role_every, TT_EP32_TRACE_ADDR, TT_EP32_TRACE_ADDR + TT_EP32_TRACE_ENTRIES * sizeof(TtEp32Trace),
     ep32_all_phases},
    {"the combine's rows table", ep32_role_every, TT_EP32_ROWS_ADDR, TT_EP32_JOB_ADDR,
     ep32_phases(ep32_phase_moe, ep32_phase_combine)},
    {"counters", ep32_role_every, ep32_counters_addr, ep32_counter(ep32_counter_count), ep32_counter_phases},

    {"qkv input (the AG8 hubs' broadcast to their band)", ep32_role_every, ep32_wave_qkv.input,
     ep32_wave_qkv.input + qkv_input_bytes, (1u << ep32_phase_ag8) | (1u << ep32_phase_qkv)},
    {"qkv strip", ep32_role_qkv_producer, ep32_wave_qkv.strip, ep32_wave_qkv.strip + qkv_strip_bytes,
     ep32_phases(ep32_phase_qkv, ep32_phase_qkv)},
    {"qkv outputs", ep32_role_qkv_producer, ep32_wave_qkv.out, ep32_wave_qkv.pack + 2u * qkv_array_bytes,
     ep32_phases(ep32_phase_qkv, ep32_phase_qkv)},
    {"attention ready flags", ep32_role_every, attn_stream_ready, attn_stream_ready_end,
     ep32_phases(ep32_phase_qkv, ep32_phase_attn)},
    {"attention units and stages", ep32_role_attn_reader, attn_stream_units,
     attn_stream_stages + 2u * TT_EP32_ATTN_STAGE_BYTES, ep32_loaded_until(ep32_phase_attn)},
    {"attention prefetched stages", ep32_role_attn_reader, attn_stream_prefetch, attn_stream_prefetch_end,
     ep32_phases(ep32_phase_qkv, ep32_phase_attn)},
    {"attention partials", ep32_role_attn_reader, attn_stream_partials, attn_stream_ready,
     ep32_phases(ep32_phase_attn, ep32_phase_attn)},
    {"merger partials and output", ep32_role_merger, ep32_wave_merge.sink(0u), ep32_wave_merge.q(0u, 0u),
     ep32_loaded_until(ep32_phase_attn)},
    {"merger q, every wave's", ep32_role_merger, ep32_wave_merge.q(0u, 0u), ep32_wave_merge.end(),
     ep32_phases(ep32_phase_qkv, ep32_phase_attn)},

    {"O hub's inputs, every wave's", ep32_role_o_hub, compose_wave_hub_input,
     compose_wave_hub_input + TT_EP32_ATTN_WAVES *o_input_bytes, ep32_phases(ep32_phase_attn, ep32_phase_o)},
    {"O inputs (the hub's broadcast, two in turn)", ep32_role_every, ep32_wave_o.input,
     ep32_wave_o.input + 2u * o_input_bytes, ep32_phases(ep32_phase_attn, ep32_phase_o)},
    {"O strips", ep32_role_o_worker, ep32_wave_o.strips, ep32_wave_o.strips + TT_EP32_O_STRIPS_BYTES,
     ep32_loaded_until(ep32_phase_o)},
    {"O outputs and lists, both blocks'", ep32_role_o_worker, ep32_wave_o.output,
     ep32_wave_o.output + o_blocks *o_job_bytes, ep32_phases(ep32_phase_o, ep32_phase_o)},
    {"RS8 piece", ep32_role_rs8_gather, rs8_piece_addr, rs8_piece_addr + rs8_piece_bytes,
     ep32_phases(ep32_phase_o, ep32_phase_rs8)},
    {"wave gate stage", ep32_role_wave_gate, layer_gate_stage_addr, layer_gate_stage_addr + TT_EP32_GATE_STAGE_BYTES,
     ep32_phases(ep32_phase_rs8, ep32_phase_ag8)},
    {"each wave's tokens, until the embedding", ep32_role_wave_gate, wave_tokens_addr, wave_tokens_end,
     ep32_all_phases},
    {"head input (the last layer's AG8 hubs' broadcast)", ep32_role_every, wave_head_layout.input,
     wave_head_layout.input + wave_head_layout.inputs *wave_head_input_bytes, 1u << ep32_phase_head},
    {"head logits and every wave's records", ep32_role_head_reader, wave_head_output, wave_head_stage,
     1u << ep32_phase_head},
    {"head stages", ep32_role_head_reader, wave_head_stage, wave_head_stage + 3u * head_strip_bytes,
     1u << ep32_phase_head},
    {"top job: every wave's gathered bests, each chip's landed, scratch", ep32_role_head_top, wave_top_gather,
     wave_top_end, 1u << ep32_phase_head},

    {"residual and norm grid, every wave's", ep32_role_norm, owner_vectors_addr, ep32_wave_norm_end, ep32_all_phases},
    {"owner pair", ep32_role_norm, owner_pair_addr, owner_logits_addr, ep32_phases(ep32_phase_o, ep32_phase_owner)},
    {"combine's pair", ep32_role_norm, owner_wave_pair_addr, owner_wave_pair_addr + owner_pair_bytes,
     ep32_phases(ep32_phase_combine, ep32_phase_ag8)},
    {"owner logits, choices, sums", ep32_role_norm, owner_logits_addr, owner_moe_addr,
     ep32_loaded_until(ep32_phase_owner)},
    {"combine record and expert outputs", ep32_role_norm, owner_moe_addr, owner_send_addr,
     ep32_loaded_until(ep32_phase_combine)},
    {"norm send lists", ep32_role_norm, owner_send_addr, owner_ag8_send_end, ep32_all_phases},
    {"norm rows' stage (the sized dispatch)", ep32_role_norm, owner_row_stage, owner_row_stage_end,
     ep32_phases(ep32_phase_owner, ep32_phase_dispatch)},
    {"router strip", ep32_role_router, router_strip_addr, router_strip_addr + router_strip_bytes,
     ep32_loaded_until(ep32_phase_owner)},
    {"router pairs", ep32_role_router, router_input_addr,
     router_input_addr + TT_EP32_TOKEN_BLOCK_BYTES(TT_MVMUL_K_TILES), ep32_loaded_until(ep32_phase_owner)},
    {"router logits", ep32_role_router, router_output_addr,
     router_output_addr + TT_EP32_TOKEN_BLOCK * 16u * sizeof(float), ep32_loaded_until(ep32_phase_owner)},

    {"route job's state, lines, counts, stage and routes; land job's credit stage", ep32_role_dispatch_planner,
     routed_state, routed_overflow, ep32_counter_phases},
    {"route job's overflow rows", ep32_role_dispatch_planner, routed_overflow, routed_wave_land,
     ep32_phases(ep32_phase_dispatch, ep32_phase_dispatch)},
    {"land job's rings", ep32_role_dispatch_planner, routed_wave_land, TT_EP32_PROGRAM_ADDR,
     ep32_phases(ep32_phase_dispatch, ep32_phase_dispatch)},
    {"land job's map stage", ep32_role_dispatch_planner, dispatch_map_stage, dispatch_map_stage_end,
     ep32_phases(ep32_phase_dispatch, ep32_phase_dispatch)},
    {"MoE hub's token stage", ep32_role_moe_hub, dispatch_token_stage_addr,
     dispatch_token_stage_addr + TT_EP32_EXPERT_BLOCKS *TT_EP32_EXPERT_BLOCK_BYTES + 384u,
     ep32_phases(ep32_phase_dispatch, ep32_phase_moe)},
    {"hub slot counters", ep32_role_moe_hub, dispatch_slot_addr, dispatch_map_addr, ep32_counter_phases},
    {"hub arrivals", ep32_role_moe_hub, dispatch_done_addr, dispatch_routes_addr, ep32_counter_phases},
    {"hidden-layer arrivals and downs done", ep32_role_moe_hub, moe_count_addr, moe_ready_addr, ep32_counter_phases},

    {"maps", ep32_role_planner, dispatch_map_addr, dispatch_done_addr,
     ep32_phases(ep32_phase_dispatch, ep32_phase_combine)},
    {"maps' count", ep32_role_planner, dispatch_map_count_addr, dispatch_own_count_addr, ep32_counter_phases},
    {"combine route job's state, lines, counts and stage", ep32_role_planner, routed_state, routed_routes,
     ep32_counter_phases},
    {"combine route job's overflow rows", ep32_role_planner, combine_wave_overflow, combine_wave_index,
     ep32_phases(ep32_phase_combine, ep32_phase_combine)},
    {"combine route job's maps by wave", ep32_role_planner, combine_wave_index, combine_wave_index_end,
     ep32_phases(ep32_phase_combine, ep32_phase_combine)},
    {"combine gate's stage", ep32_role_planner, layer_gate_stage_addr, layer_gate_stage_addr + TT_EP32_GATE_STAGE_BYTES,
     ep32_phases(ep32_phase_combine, ep32_phase_combine)},
    {"combine places", ep32_role_spread, combine_wave_places.addr, combine_wave_places_end,
     ep32_loaded_until(ep32_phase_combine)},
    {"every wave's top 4 and count", ep32_role_spread, combine_top4_addr, combine_spread_stage_addr,
     ep32_counter_phases},
    {"spread stage", ep32_role_spread, combine_spread_stage_addr,
     combine_spread_stage_addr + combine_spread_stage_bytes, ep32_phases(ep32_phase_combine, ep32_phase_combine)},
    {"AG8 landing, armed", ep32_role_ag8_hub, ag8_stage_addr, ag8_stage_addr + qkv_input_bytes, ep32_all_phases},

    // The hubs broadcast an expert's tokens once the last wave's are placed, and a reader's MoE job runs after its
    // attention stream: its strip ring fills after the waves.
    {"MoE tokens", ep32_role_every, moe_input_addr, moe_hidden_addr, ep32_phases(ep32_phase_moe, ep32_phase_moe)},
    {"MoE hidden layers", ep32_role_every, moe_hidden_addr, moe_input_end, ep32_phases(ep32_phase_moe, ep32_phase_moe)},
    // A wave's rows job reads its experts' blocks used from them (TT_EP32_KIND_MOE_ROWS).
    {"MoE ready flags", ep32_role_every, moe_ready_addr, moe_input_ready_addr + moe_ready_bytes,
     ep32_phases(ep32_phase_moe, ep32_phase_combine)},
    {"MoE strip ring", ep32_role_moe_reader, moe_ring_addr, moe_ring_addr + TT_EP32_MOE_STAGES *TT_BFP8_STRIP_BYTES,
     ep32_phases(ep32_phase_moe, ep32_phase_moe)},
    {"MoE gate/up and down outputs (the combine's rows)", ep32_role_moe_reader, moe_gate_addr, moe_stage_addr,
     ep32_phases(ep32_phase_moe, ep32_phase_combine)},
    {"MoE stage", ep32_role_moe_reader, moe_stage_addr, moe_bias_addr, ep32_phases(ep32_phase_moe, ep32_phase_moe)},
    {"MoE bias rows", ep32_role_moe_reader, moe_bias_addr, moe_bias_addr + moe_bias_bytes,
     ep32_loaded_until(ep32_phase_moe)},
};

// The B ~ 1K layer over waves (tt_ep32_waves.cpp): a wave's combine and AG8 of the layer before, then its qkv to
// dispatch, run while other waves' do, so a region live in one phase of that span is live in all of it. Only the MoE
// waits for every wave.
constexpr uint32_t ep32_wave_span = ep32_phases(ep32_phase_qkv, ep32_phase_ag8) & ~(1u << ep32_phase_moe);
constexpr uint32_t ep32_wave_live(uint32_t live) {
    return live | (live & ep32_wave_span ? ep32_wave_span : 0u);
}
// After the last layer the head runs beside that layer's combine and AG8 alone, AG8 landing on the head's input in
// place of a next layer's: a region live in the head is live with one live in the combine as it is, not widened.
constexpr uint32_t ep32_wave_head_live(uint32_t a, uint32_t b) {
    constexpr uint32_t head = 1u << ep32_phase_head, combine = 1u << ep32_phase_combine;
    return (a & head && b & combine) || (b & head && a & combine) ? head : 0u;
}

// The wave layer's roles of its own (its planner's workers apart from O's hosts and the gathers): the O hub, the wave
// gate, the dispatch's planner and the AG8 hubs; O's hosts are never the routers, the planner or the spread worker
// either (wave_o_hosts, wave_attn_o_hosts; the MoE hubs only without the attention in front). With the waves
// overlapping, the planner also keeps apart: qkv's producers and the routers (whose pairs land over qkv's input and
// strip) or the combine's planner (which loads the next image during the MoE), the attention's readers and the MoE hubs
// or dispatch planner (whose stages take the low region), and the O hub, whose every wave's inputs reach into the MoE
// side's region from owner_vectors_addr, and the norm workers, planner and spread worker. The attention's readers and
// mergers and qkv's producers are never the norm workers, routers (whose waits would hold their streams) or the spread
// worker (whose places take the low region), and the readers and mergers never the combine's planner (whose maps by
// wave take it too). The head's readers are never the norm workers, planner, spread worker, gate or AG8 hubs
// (wave_head_workers), and its top job is on the gate, never a norm worker.
constexpr bool ep32_wave_own(Ep32Role r) {
    return r == ep32_role_o_hub || r == ep32_role_wave_gate || r == ep32_role_dispatch_planner ||
           r == ep32_role_ag8_hub;
}
constexpr bool ep32_wave_roles_share(Ep32Role a, Ep32Role b) {
    const auto apart = [](Ep32Role x, Ep32Role y) {
        const bool o_off = y == ep32_role_router || y == ep32_role_planner || y == ep32_role_spread || ep32_wave_own(y);
        const bool hub_off = y == ep32_role_norm || y == ep32_role_planner || y == ep32_role_spread;
        return (x == ep32_role_o_worker && o_off) || (x == ep32_role_rs8_gather && ep32_wave_own(y)) ||
               (x == ep32_role_qkv_producer && (y == ep32_role_router || y == ep32_role_planner)) ||
               ((x == ep32_role_qkv_producer || x == ep32_role_attn_reader || x == ep32_role_merger) &&
                (y == ep32_role_norm || y == ep32_role_router || y == ep32_role_spread)) ||
               ((x == ep32_role_attn_reader || x == ep32_role_merger) && y == ep32_role_planner) ||
               (x == ep32_role_attn_reader && (y == ep32_role_moe_hub || y == ep32_role_dispatch_planner)) ||
               (x == ep32_role_o_hub && hub_off) ||
               (x == ep32_role_head_reader && (hub_off || y == ep32_role_wave_gate || y == ep32_role_ag8_hub)) ||
               (x == ep32_role_head_top && y == ep32_role_norm);
    };
    return ep32_roles_share(a, b) && !apart(a, b) && !apart(b, a);
}

struct Ep32L1Map {
    std::span<const Ep32Region> regions;
    bool waves;
};

constexpr bool ep32_regions_clash(const Ep32L1Map &map, const Ep32Region &a, const Ep32Region &b) {
    const uint32_t live = map.waves
                              ? (ep32_wave_live(a.live) & ep32_wave_live(b.live)) | ep32_wave_head_live(a.live, b.live)
                              : a.live & b.live;
    const bool share = map.waves ? ep32_wave_roles_share(a.role, b.role) : ep32_roles_share(a.role, b.role);
    return live && share && a.start < b.end && b.start < a.end;
}

// The regions that clash, as index pairs.
std::vector<std::pair<size_t, size_t>> ep32_l1_clashes(const Ep32L1Map &map) {
    std::vector<std::pair<size_t, size_t>> clashes;
    for (size_t i = 0; i < map.regions.size(); ++i) {
        for (size_t j = i + 1; j < map.regions.size(); ++j) {
            if (ep32_regions_clash(map, map.regions[i], map.regions[j])) {
                clashes.push_back({i, j});
            }
        }
    }
    return clashes;
}

constexpr bool ep32_l1_map_fits(const Ep32L1Map &map) {
    for (const Ep32Region &r : map.regions) {
        if (r.start >= r.end || r.end > ep32_l1_end) {
            return false;
        }
    }
    return true;
}

constexpr size_t ep32_l1_clash_count(const Ep32L1Map &map) {
    size_t clashes = 0;
    for (size_t i = 0; i < map.regions.size(); ++i) {
        for (size_t j = i + 1; j < map.regions.size(); ++j) {
            clashes += ep32_regions_clash(map, map.regions[i], map.regions[j]);
        }
    }
    return clashes;
}
constexpr Ep32L1Map ep32_layer_l1{ep32_l1_map, false};
constexpr Ep32L1Map ep32_wave_l1{ep32_wave_l1_map, true};
// `tt-lab ep32-l1-map` names the regions that clash.
static_assert(ep32_l1_map_fits(ep32_layer_l1) && ep32_l1_clash_count(ep32_layer_l1) == 0u);
static_assert(ep32_l1_map_fits(ep32_wave_l1) && ep32_l1_clash_count(ep32_wave_l1) == 0u);

// The map by address and every clash between its regions.
void print_ep32_l1_map_clashes(const Ep32L1Map &map) {
    static const char *const phase_names[] = {"qkv",      "attn", "O",       "RS8", "owner",
                                              "dispatch", "MoE",  "combine", "AG8", "head"};
    static_assert(sizeof(phase_names) / sizeof(phase_names[0]) == ep32_phase_count);
    std::vector<const Ep32Region *> sorted;
    for (const Ep32Region &r : map.regions) {
        sorted.push_back(&r);
    }
    std::sort(sorted.begin(), sorted.end(),
              [](const Ep32Region *a, const Ep32Region *b) { return a->start < b->start; });
    const auto live = [&](uint32_t mask) {
        std::string text;
        for (uint32_t p = 0; p < ep32_phase_count; ++p) {
            text += mask >> p & 1u ? std::string(text.empty() ? "" : ",") + phase_names[p] : "";
        }
        return text;
    };
    const auto shown = [&](uint32_t mask) { return map.waves ? ep32_wave_live(mask) : mask; };
    for (const Ep32Region *r : sorted) {
        std::printf("  [0x%06X, 0x%06X) %-42s live %s\n", r->start, r->end, r->name, live(shown(r->live)).c_str());
    }
    const auto clashes = ep32_l1_clashes(map);
    for (const auto &[i, j] : clashes) {
        const Ep32Region &a = map.regions[i], &b = map.regions[j];
        std::printf("clash: %s and %s, both live in %s\n", a.name, b.name, live(shown(a.live) & shown(b.live)).c_str());
    }
    std::printf("%zu regions, %zu clashes\n", map.regions.size(), clashes.size());
}

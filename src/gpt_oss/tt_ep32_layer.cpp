// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// EP32 layer bench: one decoder layer on all 32 chips in one launch. Each
// chip's qkv, attention and O and each 4 x 2 block's RS8 and owner phase as in the block bench (tt_ep32_compose.cpp),
// then the dispatch, MoE and combine over the grid as in the MoE layer bench (tt_ep32_combine.cpp). RS8, the dispatch's
// AG32 and the combine's all-to-all are three transfers of the same ETH ends, each in the slots of the one before. The
// dispatch's producers are done with their owner phase while the chip's ends may still carry RS8 for the rest of the
// block, so each chip's gate job presets the dispatch's tails, posts its starts and lets its producers write once every
// end of the chip has left RS8. Every chip runs the same users and qkv weights, its own O, owner and MoE weights. The
// checked owners' residuals and norms after the combine are checked against the proxy, which takes every phase on from
// qkv's outputs. Included by tt_backend.cpp after tt_ep32_combine.cpp.

// AG8 (the combine's norm's pairs to every chip of the 4 x 2 block, the next layer's qkv input): each owner's pairs in
// pieces of one packet, each block of 16 users landing on a hub of its own at ag8_stage_addr, among the MoE side's
// roles' L1 on a worker none of them uses, which watches the pieces land and broadcasts the block to its band's qkv
// producers.
constexpr uint32_t ag8_message_bytes = owner_pairs * TT_EP32_PAIR_BYTES;
constexpr uint32_t ag8_piece_bytes = TT_EP32_PAIR_BYTES / 2u;
constexpr uint32_t ag8_stage_addr = TT_EP32_IMAGE_END;
static_assert(TT_EP32_PAIR_BYTES % ag8_piece_bytes == 0 && ag8_piece_bytes <= TT_NOC_PACKET_BYTES &&
              qkv_tokens / owner_users * ag8_message_bytes == qkv_input_bytes);

// Chip `chip`'s two AG8 hubs, by block of 16 users: in the block's band, on workers `taken` leaves, so that each
// broadcast stays in its band.
std::array<uint32_t, qkv_blocks> plan_ag8_chip_hubs(size_t chip, const std::vector<TensixWorker> &workers,
                                                    const std::vector<uint32_t> &taken) {
    std::array<uint32_t, qkv_blocks> hubs{};
    const std::vector<std::vector<TensixWorker>> bands = moe_bands(workers, qkv_blocks);
    for (uint32_t block = 0; block < qkv_blocks; ++block) {
        hubs[block] = ep32_free_workers(chip, bands[block], taken, 1u, "an AG8 hub")[0];
    }
    return hubs;
}

// Each chip's AG8 hubs (plan_ag8_chip_hubs) on workers no role of the MoE side takes.
std::vector<std::array<uint32_t, qkv_blocks>>
plan_ag8_hubs(const std::vector<Rs8Chip> &c, const std::vector<MoeCombineChip> &m,
              const std::vector<std::array<uint32_t, dispatch_pickers>> &pickers) {
    std::vector<std::array<uint32_t, qkv_blocks>> hubs(c.size());
    for (size_t chip = 0; chip < c.size(); ++chip) {
        std::vector<uint32_t> taken = m[chip].taken;
        taken.insert(taken.end(), pickers[chip].begin(), pickers[chip].end());
        hubs[chip] = plan_ag8_chip_hubs(chip, c[chip].workers, taken);
    }
    return hubs;
}

// Where chip `source`'s pairs land on `chip`: on the hub of their block of 16 users, after the lower TP indices'.
std::pair<uint32_t, uint32_t> ag8_landing(const std::vector<Rs8Chip> &c,
                                          const std::vector<std::array<uint32_t, qkv_blocks>> &hubs, size_t chip,
                                          size_t source) {
    const uint32_t tp = c[source].tp, per_block = qkv_tokens / owner_users;
    return {hubs[chip][tp / per_block], ag8_stage_addr + tp % per_block * ag8_message_bytes};
}

// Chip `chip`'s combine norm workers' sends: each pair's shard 0 its normed pair (at pair_addr) into every own slot of
// AG8 that holds it, each piece counted, and straight to its own chip's landing, a piece a write. Sets the own pieces'
// producers.
OwnerSendLists ag8_sends(XferPlan &ag8, size_t chip, const std::pair<uint32_t, uint32_t> &own_landing,
                         uint32_t pair_addr) {
    OwnerSendLists sends;
    for (const XferOwnSlot &slot : xfer_own_slots(ag8, chip)) {
        OwnerSends &shard0 = sends[slot.offset / TT_EP32_PAIR_BYTES][0];
        shard0.sends.push_back({pair_addr + slot.offset % TT_EP32_PAIR_BYTES, slot.coord, slot.addr, slot.bytes});
        shard0.counts.push_back({slot.coord, slot.addr + slot.bytes});
        ag8.pieces[slot.piece].producers = 1u;
    }
    for (uint32_t offset = 0; offset < ag8_message_bytes; offset += ag8_piece_bytes) {
        sends[offset / TT_EP32_PAIR_BYTES][0].sends.push_back(
            {pair_addr + offset % TT_EP32_PAIR_BYTES, own_landing.first, own_landing.second + offset, ag8_piece_bytes});
    }
    return sends;
}

// AG8 hub `block`'s job on chip `chip`: its landing armed, then the block's pairs to dst_addr on every worker of
// `rect` (the band whose qkv producers take it, or the head's every worker), with the ready flag at ready_addr.
TtEp32HubJob ag8_hub_job(TtSimApi &api, size_t chip, uint32_t hub, const std::vector<TensixWorker> &rect,
                         uint32_t dst_addr, uint32_t ready_addr, uint32_t nonce) {
    for (uint32_t end = ag8_stage_addr + ag8_piece_bytes; end <= ag8_stage_addr + qkv_input_bytes;
         end += ag8_piece_bytes) {
        arm_landing(api, chip, hub, end);
    }
    TtEp32HubJob job{};
    job.nonce = nonce;
    job.kind = TT_EP32_KIND_HUB;
    job.data_addr = ag8_stage_addr;
    job.bytes = qkv_input_bytes;
    job.parts = 1u;
    job.ready_flags = 1u;
    job.ready_addr = ready_addr;
    std::tie(job.rect, job.tiles) = ep32_worker_rect(rect);
    job.reserve = 1u;
    job.both_nocs = 1u;
    job.watch = ag8_piece_bytes;
    job.dst_addr = dst_addr;
    return job;
}

// A chip's top worker (TtEp32TopJob): the first with room after its jobs of the last layer, its head job if it reads,
// for the head run's gate and the top job.
uint32_t head_top_worker(size_t chip, const Ep32Programs &programs, const HeadChip &h,
                         const std::vector<TensixWorker> &workers) {
    for (const TensixWorker &w : workers) {
        const auto it = programs.find(w.coord);
        const size_t jobs = (it == programs.end() ? 0u : it->second.jobs.size()) +
                            size_t(std::count(h.coords.begin(), h.coords.end(), w.coord));
        if (jobs + 2u <= TT_EP32_PROGRAM_JOBS + 1u) {
            return w.coord;
        }
    }
    throw std::runtime_error("head: chip " + std::to_string(chip) + " has no worker with room for the top job");
}

// Chip `chip`'s top job (TtEp32TopJob) on `top` in layout `t` for `users` users, the chip at TP index `tp` of its
// block, `nonce` its go's: its gathered bests into every own slot of `plan`'s all-gather that holds them, each counted,
// and to its own landing; each user's token to tokens_addr on `top`. Sets the own pieces' producers.
TtEp32TopJob head_top_job(XferPlan &plan, size_t chip, uint32_t top, uint32_t tp, const HeadTopLayout &t,
                          uint32_t users, uint32_t tokens_addr, uint32_t nonce) {
    std::vector<TtEp32Send> sends;
    std::vector<TtEp32Count> counts;
    for (const XferOwnSlot &slot : xfer_own_slots(plan, chip)) {
        sends.push_back({t.gather + slot.offset, slot.coord, slot.addr, slot.bytes});
        counts.push_back({slot.coord, slot.addr + slot.bytes});
        plan.pieces[slot.piece].producers = 1u;
    }
    sends.push_back({t.gather, top, t.landing + tp * t.bytes, t.bytes});
    if (sends.size() > TT_EP32_TOP_SENDS || counts.size() > TT_EP32_TOP_SENDS) {
        throw std::runtime_error("head: chip " + std::to_string(chip) + "'s top job sends to more than " +
                                 std::to_string(TT_EP32_TOP_SENDS) + " places");
    }
    TtEp32TopJob job{};
    job.nonce = nonce;
    job.kind = TT_EP32_KIND_TOP;
    job.count_addr = ep32_counter(ep32_counter_head_gather);
    job.go_addr = ep32_counter(ep32_counter_head_go);
    job.sends = uint32_t(sends.size());
    job.counts = uint32_t(counts.size());
    std::copy(sends.begin(), sends.end(), job.send);
    std::copy(counts.begin(), counts.end(), job.count);
    job.landing_addr = t.landing;
    job.source_bytes = t.bytes;
    job.sources = TT_EP32_TP;
    job.users = users;
    job.tokens_addr = tokens_addr;
    job.scratch_addr = t.scratch;
    return job;
}

// The chip's workers with a program slot left for a head job after the layer's jobs.
std::vector<TensixWorker> head_workers(const Ep32Programs &programs, const std::vector<TensixWorker> &workers) {
    std::vector<TensixWorker> free;
    std::copy_if(workers.begin(), workers.end(), std::back_inserter(free), [&](const TensixWorker &w) {
        const auto it = programs.find(w.coord);
        return it == programs.end() || it->second.jobs.size() <= TT_EP32_PROGRAM_JOBS;
    });
    return free;
}

// Each MoE reader's read-ahead (TtEp32MoeJob prefetch_after): once the worker's attention side is done, its first
// attention or merge job, or else its O, ends; the ring's L1 holds only the attention's prefetch before then.
void set_moe_read_ahead(Ep32Programs &programs) {
    for (auto &[coord, program] : programs) {
        const auto kind = [&](size_t i) { return program.jobs[i][8]; };
        const auto moe = std::find_if(program.jobs.begin(), program.jobs.end(),
                                      [](const std::vector<uint8_t> &job) { return job[8] == TT_EP32_KIND_MOE; });
        if (moe == program.jobs.end()) {
            continue;
        }
        const size_t m = size_t(moe - program.jobs.begin());
        size_t after = m;
        for (size_t i = 0; i < m && after == m; ++i) {
            after = kind(i) == TT_EP32_KIND_ATTN || kind(i) == TT_EP32_KIND_ATTN_MERGE ? i : after;
        }
        for (size_t i = 0; i < m && after == m; ++i) {
            after = kind(i) == TT_EP32_KIND_O ? i : after;
        }
        if (after == m) {
            continue;
        }
        TtEp32MoeJob job;
        std::memcpy(&job, moe->data(), sizeof(job));
        job.prefetch_after = uint32_t(after) + 1u;
        std::memcpy(moe->data(), &job, sizeof(job));
    }
}

// The nonces of layer `layer`: each phase's variant of the launch's base (its top bits) plus layer * layer_nonce_step
// (tt_ep32_compose.cpp) in the count below them (tt_nonce_add), as the ETH engine takes its runs' (TtXferLoop). Step s
// runs layer l as layer s * (layers + 1) + l, and the embedding's layer -1 and the step before's last layer -2 wrap
// below the base.
struct LayerNonces {
    uint32_t nonce, dispatch, owner, rs8, ag8, head;
};

LayerNonces layer_nonces(uint32_t base, uint32_t layer) {
    const auto at = [&](uint32_t bits) { return ep32_phase_nonce(base, bits, layer); };
    return {at(0u), at(0x80000000u), at(0x40000000u), at(0x20000000u), at(0x10000000u), at(0x08000000u)};
}

// The norm workers in `sends` that write pieces of a transfer, each sending once its go at go_addr holds its nonce.
std::vector<uint32_t> gate_norm_waiters(const OwnerChip &owner, OwnerSendLists &sends, uint32_t go_addr) {
    std::vector<uint32_t> waiters;
    for (uint32_t p = 0; p < owner_pairs; ++p) {
        for (uint32_t s = 0; s < TT_EP32_NORM_SHARDS; ++s) {
            if (sends[p][s].sends.empty() && sends[p][s].counts.empty()) {
                continue;
            }
            sends[p][s].go_addr = go_addr;
            waiters.push_back(owner.norm_coords[p][s]);
        }
    }
    return waiters;
}

// The block's users' rows from the combine's norm, [tp * owner_users + u][2880] (the proxy's, on owners whose expert
// outputs check_moe_combine has filled).
std::vector<uint16_t> ag8_rows(const std::vector<Rs8Chip> &c, const std::vector<OwnerData> &owners,
                               const std::vector<size_t> &block) {
    std::vector<uint16_t> rows(size_t(qkv_users) * TT_GPT_OSS_DIM);
    for (size_t o : block) {
        for (uint32_t u = 0; u < owner_users; ++u) {
            const OwnerUser e = owner_combine_expected(owners[o], u, TT_EP32_NORM_SHARDS);
            std::transform(e.normed.begin(), e.normed.end(),
                           rows.begin() + (size_t(c[o].tp) * owner_users + u) * TT_GPT_OSS_DIM,
                           [](float x) { return fp32_to_bf16(x); });
        }
    }
    return rows;
}

// On every chip of `block`, the workers readers(chip, band) of each band hold its 16 users' pairs from the combine's
// norm (ag8_rows) at `input`, band b's block_bytes * b on. Returns how many values.
template<typename F>
size_t check_ag8(TtSimApi &api, const std::vector<Rs8Chip> &c, const std::vector<OwnerData> &owners,
                 const std::vector<size_t> &block, uint32_t input, uint32_t block_bytes, F readers) {
    constexpr uint32_t per_block = qkv_tokens / owner_users;
    constexpr uint32_t message_values = ag8_message_bytes / sizeof(uint16_t);
    const std::vector<uint16_t> pairs = ep32_pair_input(ag8_rows(c, owners, block), qkv_users, TT_MVMUL_K_TILES);
    std::vector<std::vector<uint16_t>> message(TT_EP32_TP);
    for (uint32_t tp = 0; tp < TT_EP32_TP; ++tp) {
        message[tp].assign(pairs.begin() + size_t(tp) * message_values,
                           pairs.begin() + size_t(tp + 1u) * message_values);
    }
    size_t checked = 0;
    std::vector<uint16_t> got(qkv_input_bytes / sizeof(uint16_t));
    for (size_t chip : block) {
        for (uint32_t tb = 0; tb < qkv_blocks; ++tb) {
            for (uint32_t coord : readers(chip, tb)) {
                read_tile_bytes(api, chip, coord, input + tb * block_bytes, got.data(), qkv_input_bytes);
                for (size_t i = 0; i < got.size(); ++i) {
                    const uint32_t tp = tb * per_block + uint32_t(i / message_values);
                    if (got[i] != message[tp][i % message_values]) {
                        throw std::runtime_error(
                            "AG8: " + worker_name(chip, coord) + " holds " + std::to_string(bf16_to_fp32(got[i])) +
                            " at value " + std::to_string(i) + " of its block, TP index " + std::to_string(tp) +
                            "'s pairs have " + std::to_string(bf16_to_fp32(message[tp][i % message_values])));
                    }
                }
                checked += got.size();
            }
        }
    }
    return checked;
}

// Each step's forced tokens and logged tokens (TtEp32TopJob forced_addr, log_addr), a ring's row a step for a launch's
// steps, on each chip's RoPE table channel past the table.
constexpr uint32_t head_forced_dram = qkv_rope_dram + qkv_rope_positions * TT_EP32_ROPE_ROW_BYTES;
constexpr uint32_t head_log_dram = head_forced_dram + attn_context * head_top_row_bytes;
static_assert(head_log_dram + attn_context * head_top_row_bytes <= 0xF0000000u);

// The head's all-gather of each chip's bests as the launch's last transfer, once after the last layer (TtXferLoop), and
// on each chip's top worker its gate, once every end has left AG8's result, and the top job (TtEp32TopJob), which with
// a done_addr tells every worker of its chip that the head is done. Each step's tokens go to the chip's log; with
// `forced`, a user's forced token replaces its best.
void add_head_top(TtSimApi &api, std::vector<XferRun> &runs, XferPlan &plan, uint32_t run_nonce,
                  const std::vector<Rs8Chip> &c, const std::vector<uint32_t> &tops, uint32_t layer,
                  const LayerNonces &n, uint32_t done_addr, bool forced, std::vector<Ep32Programs> &programs) {
    // Every gate of the launch posts to or waits for its chip's ends of the layers' transfers.
    const std::vector<EthEnd> ends = xfer_launch_ends(runs);
    for (const EthEnd &end : xfer_plan_ends(plan)) {
        if (std::none_of(ends.begin(), ends.end(),
                         [&](const EthEnd &e) { return e.chip == end.chip && e.channel == end.channel; })) {
            throw std::runtime_error("head: its all-gather uses " + eth_end_name(end) + ", which no layer does");
        }
    }
    runs.push_back({&plan, XferWord{}, run_nonce, false, true});
    const uint32_t run = uint32_t(runs.size() - 1u);
    for (size_t chip = 0; chip < c.size(); ++chip) {
        const uint32_t top = tops[chip];
        TtEp32TopJob job =
            head_top_job(plan, chip, top, c[chip].tp, head_launch_top, TT_EP32_HEAD_TOKENS, head_top_tokens, n.nonce);
        TtEp32GateJob gate = layer_gate_job(api, chip, top, runs, run, layer, run - 1u, n.ag8, true, {top}, n.nonce);
        gate.go_addr = ep32_counter(ep32_counter_head_go);
        add_ep32_job(programs[chip], top, gate);
        write_u32(api, open_tile_l1(api, chip, top, ep32_counter(ep32_counter_head_gather)), 0u);
        job.done_addr = done_addr;
        std::tie(job.done_rect, job.done_tiles) = ep32_worker_rect(c[chip].workers);
        job.log_coord = dram_endpoint(qkv_rope_channel, 0u).coord;
        job.log_addr = head_log_dram;
        job.forced_addr = forced ? head_forced_dram : 0u;
        add_ep32_job(programs[chip], top, job);
    }
}

// The proxy's token of each of the block's users after a step whose final norms are `rows`: the best of the TP group's
// heads, `head(tp)` each.
std::vector<uint32_t> head_tokens_expected(const std::function<HeadData(uint32_t)> &head,
                                           const std::vector<uint16_t> &rows) {
    std::vector<HeadBest> best(TT_EP32_HEAD_TOKENS, {-INFINITY, 0u});
    for (uint32_t tp = 0; tp < TT_EP32_TP; ++tp) {
        HeadData d = head(tp);
        d.rows = rows;
        head_keep_best(best, head_bests(head_expected(d), tp * head_rows));
    }
    return head_best_rows(best);
}

struct HeadTokens {
    size_t checked = 0;
    std::vector<uint32_t> tokens; // [user]
};

// On every chip of `block`, the head (check_head_chip, each chip's share `head(tp)` on the users' `rows`) and each
// user's token from its top job: the best of the block's, or its `forced` token (none: every user's best). Returns how
// many values and the tokens.
HeadTokens check_head_tokens(TtSimApi &api, const std::vector<HeadChip> &heads, const std::vector<uint32_t> &tops,
                             const std::vector<Rs8Chip> &c, const std::vector<size_t> &block,
                             const std::function<HeadData(uint32_t)> &head, const std::vector<uint16_t> &rows,
                             const std::vector<uint32_t> &forced, uint32_t nonce) {
    size_t checked = 0;
    std::vector<HeadBest> best(TT_EP32_HEAD_TOKENS, {-INFINITY, 0u});
    std::vector<HeadData> data(block.size());
    host_parallel(block.size(), [&](size_t i) { data[i] = head(c[block[i]].tp); });
    for (size_t i = 0; i < block.size(); ++i) {
        const size_t chip = block[i];
        HeadData &d = data[i];
        d.rows = rows;
        const HeadCheck h = check_head_chip(api, heads[chip], head_launch_layout, d, nonce, c[chip].tp * head_rows);
        checked += h.checked;
        head_keep_best(best, h.best);
    }
    for (uint32_t u = 0; u < forced.size(); ++u) {
        best[u].second = forced[u] == TT_EP32_NO_TOKEN ? best[u].second : forced[u];
    }
    for (size_t chip : block) {
        std::vector<uint32_t> tokens(head_top_bytes / sizeof(uint32_t));
        read_tile_bytes(api, chip, tops[chip], head_top_tokens, tokens.data(), head_top_bytes);
        for (uint32_t u = 0; u < TT_EP32_HEAD_TOKENS; ++u) {
            const uint32_t *t = tokens.data() + u * TT_EP32_FLAG_STRIDE / sizeof(uint32_t);
            if (t[0] != nonce || t[2] != best[u].second) {
                throw std::runtime_error("head: chip " + std::to_string(chip) + " user " + std::to_string(u) +
                                         "'s token is row " + std::to_string(t[2]) + ", the proxy's " +
                                         std::to_string(best[u].second));
            }
        }
        checked += TT_EP32_HEAD_TOKENS;
    }
    return {checked, head_best_rows(best)};
}

// Chip `chip`'s log of a launch's `steps` steps (TtEp32TopJob log_addr), [step][user].
std::vector<std::vector<uint32_t>> read_head_log(TtSimApi &api, size_t chip, uint32_t steps) {
    std::vector<uint32_t> words(size_t(steps) * TT_EP32_HEAD_TOKENS);
    read_tile_bytes(api, chip, dram_endpoint(qkv_rope_channel, 0u).coord, head_log_dram, words.data(),
                    words.size() * sizeof(uint32_t));
    std::vector<std::vector<uint32_t>> log;
    for (uint32_t s = 0; s < steps; ++s) {
        log.emplace_back(words.begin() + s * TT_EP32_HEAD_TOKENS, words.begin() + (s + 1u) * TT_EP32_HEAD_TOKENS);
    }
    return log;
}

// Each chip of `block`'s log of a launch's first steps (TtEp32TopJob log_addr) against the proxy's tokens,
// [step][user]. Returns how many values.
size_t check_head_log(TtSimApi &api, const std::vector<size_t> &block,
                      const std::vector<std::vector<uint32_t>> &tokens) {
    std::vector<uint32_t> log(tokens.size() * TT_EP32_HEAD_TOKENS);
    for (size_t chip : block) {
        read_tile_bytes(api, chip, dram_endpoint(qkv_rope_channel, 0u).coord, head_log_dram, log.data(),
                        log.size() * sizeof(uint32_t));
        for (size_t i = 0; i < log.size(); ++i) {
            const size_t s = i / TT_EP32_HEAD_TOKENS, u = i % TT_EP32_HEAD_TOKENS;
            if (log[i] != tokens[s][u]) {
                throw std::runtime_error("head log: chip " + std::to_string(chip) + " step " + std::to_string(s) +
                                         " user " + std::to_string(u) + " logged token " + std::to_string(log[i]) +
                                         ", the proxy's " + std::to_string(tokens[s][u]));
            }
        }
    }
    return log.size() * block.size();
}

struct LayerRun {
    Rs8Run block;         // The attention side: qkv, attention, O, gathers and RS8's ETH done.
    MoeCombineRun moe;    // The MoE side; its us is the launch's.
    double router_us = 0; // The owner phase's routers done.
    double go_us = 0;     // Every chip's gate has let the dispatch's producers write.
    double norm_us = 0;   // The combine's norm done.
    double ag8_go_us = 0; // Every chip's AG8 gate has let the combine's norm write.
    double ag8_us = 0;    // AG8's ETH ends done.
    double qkv_in_us = 0; // Every AG8 hub's broadcast done: the next layer's qkv input in place.
    double head_us = 0;   // With the head, every chip's argmax done.
    double tokens_us = 0; // With the head, every chip's top-1 reduce done: the users' tokens.
    double floor_us = 0;  // The KV cache's and the experts' streams at the DRAM rate, every layer's.
    double loads_us = 0;  // The slowest chip's layer loads (ep32_load_bytes) at the DRAM rate, every layer's.
    size_t checked = 0;
    size_t spills = 0;       // The proxied steps' experts past their blocks on ring 0's routing, every layer's.
    uint32_t rounds = 0;     // The device's spill rounds past the first, every chip's experts' over the launch.
    uint32_t most_pairs = 0; // The most pairs the device's routing gave one expert in the launch.
    std::vector<std::vector<uint32_t>>
        tokens; // With the head, each checked step's of chip 0's block's users, the proxy's.
    std::vector<std::vector<std::vector<uint32_t>>>
        log; // With the head, each ring's users' of each step, the device's.
};

// Where chip `chip` stands in a stuck launch: each worker's job (its nonce's phase and global layer, of `layers`) and
// each ETH end's last result of each transfer (its layer), counted. With `detail`, what the running jobs wait for, at
// the addresses of the job L1 holds; a later step's jobs are not the host's, so only one step's launch reads them.
void print_layer_stuck(TtSimApi &api, size_t chip, const Ep32Programs &programs, const std::vector<EthEnd> &ends,
                       uint32_t base, uint32_t layers, bool detail) {
    const auto name = [&](uint32_t nonce) -> std::string {
        static const char *phases[] = {"combine", "dispatch", "owner", "RS8", "AG8", "head"};
        for (uint32_t layer = 0u - 2u; layer != layers; ++layer) {
            const LayerNonces n = layer_nonces(base, layer);
            const uint32_t of[] = {n.nonce, n.dispatch, n.owner, n.rs8, n.ag8, n.head};
            for (uint32_t p = 0; p < 6u; ++p) {
                if (nonce == of[p]) {
                    return std::string(phases[p]) + " of layer " + std::to_string(int32_t(layer));
                }
            }
        }
        return "nonce " + std::to_string(nonce);
    };
    std::map<std::string, std::vector<uint32_t>> jobs;
    for (const auto &[coord, program] : programs) {
        uint32_t kind = 0;
        read_tile_bytes(api, chip, coord, TT_EP32_JOB_ADDR + 8u, &kind, sizeof(kind));
        const uint32_t nonce = read_u32(api, open_tile_l1(api, chip, coord, TT_EP32_NONCE_ADDR));
        const uint32_t error =
            read_u32(api, open_tile_l1(api, chip, coord, TT_EP32_RESULT_ADDR + offsetof(TtEp32Result, error)));
        std::array<uint32_t, 1u + TT_EP32_PROGRAM_JOBS> job_ends{};
        read_tile_bytes(api, chip, coord, TT_EP32_ENDS_ADDR, job_ends.data(), sizeof(job_ends));
        const size_t done = size_t(std::count_if(job_ends.begin(), job_ends.end(), [](uint32_t e) { return e != 0u; }));
        // The running job as the device has it, the current layer's.
        std::vector<uint8_t> running(TT_EP32_JOB_BYTES);
        read_tile_bytes(api, chip, coord,
                        done ? TT_EP32_PROGRAM_ADDR + uint32_t(done - 1u) * TT_EP32_JOB_BYTES : TT_EP32_JOB_ADDR,
                        running.data(), TT_EP32_JOB_BYTES);
        uint32_t now = 0;
        if (done < program.jobs.size()) {
            std::memcpy(&now, running.data() + 2u * sizeof(uint32_t), sizeof(now));
        }
        jobs["first job kind " + std::to_string(kind) + ", " + std::to_string(done) + " jobs done, now kind " +
             std::to_string(now) + " in " + name(nonce) + (error ? ", error " + std::to_string(error) : "")]
            .push_back(coord);
        if (error == TT_EP32_ERROR_SIZE_SLOTS) {
            std::array<uint32_t, 2u * TT_EP32_SIZE_ENDS> need{};
            read_tile_bytes(api, chip, coord, TT_EP32_PROFILE_ADDR, need.data(), sizeof(need));
            std::string text;
            for (uint32_t w : need) {
                text += " " + std::to_string(w);
            }
            std::printf("  chip %zu: the size job's TX then RX bytes by end:%s\n", chip, text.c_str());
        }
        if (!detail) {
            continue;
        }
        if (now == TT_EP32_KIND_O) {
            TtEp32OJob o;
            std::memcpy(&o, running.data(), sizeof(o));
            std::vector<uint32_t> input(o_input_bytes / 4u);
            read_tile_bytes(api, chip, coord, o.input_addr, input.data(), o_input_bytes);
            uint32_t armed = 0;
            for (uint32_t end = o.packet_bytes; end <= o_input_bytes; end += o.packet_bytes) {
                armed += input[(end - 32u) / 4u] == TT_EP32_LANDING_SENTINEL ||
                         input[(end - 16u) / 4u] == TT_EP32_LANDING_SENTINEL;
            }
            std::printf("  %s O: %u of %u packets armed\n", worker_name(chip, coord).c_str(), armed,
                        o_input_bytes / o.packet_bytes);
        }
        if (now == TT_EP32_KIND_ATTN_MERGE) {
            TtEp32AttnMergeJob g;
            std::memcpy(&g, running.data(), sizeof(g));
            std::string s;
            for (uint32_t j = 0; j < 2u; ++j) {
                s += " user " + std::to_string(j) + " (context " + std::to_string(g.contexts[0][j]) + ") flags";
                for (uint32_t i = 0; i < attn_chunks; ++i) {
                    const uint32_t flag =
                        read_u32(api, open_tile_l1(api, chip, coord, g.flag_addr[j] + i * TT_EP32_FLAG_STRIDE));
                    s += flag == g.nonce ? " +" : " -";
                }
            }
            std::printf("  %s merge:%s\n", worker_name(chip, coord).c_str(), s.c_str());
        }
        if (now == TT_EP32_KIND_SIZE) {
            TtEp32SizeJob z;
            std::memcpy(&z, running.data(), sizeof(z));
            const auto at = [&](uint32_t addr) { return read_u32(api, open_tile_l1(api, chip, coord, addr)); };
            std::printf("  %s size: waits %s, maps %u of %u, built %d cycles from the start, rows %u of %u\n",
                        worker_name(chip, coord).c_str(), name(z.wait_nonce).c_str(), at(z.maps_count_addr), z.pickers,
                        int32_t(at(z.built_addr) - at(TT_EP32_RESULT_ADDR + 4u)), at(z.rows_count_addr), z.producers);
        }
        if (now == TT_EP32_KIND_HUB) {
            TtEp32HubJob h;
            std::memcpy(&h, running.data(), sizeof(h));
            std::printf("  %s hub: count %u of %u, watch %u, units %u\n", worker_name(chip, coord).c_str(),
                        h.watch ? 0u : read_u32(api, open_tile_l1(api, chip, coord, h.count_addr)), h.count, h.watch,
                        h.units_addr ? read_u32(api, open_tile_l1(api, chip, coord, h.units_addr)) : 0u);
        }
        if (now == TT_EP32_KIND_MOE) {
            TtEp32MoeJob m;
            std::memcpy(&m, running.data(), sizeof(m));
            std::string s = " tokens/pairs/hidden per expert";
            for (uint32_t e = 0; e < TT_EP32_CHIP_EXPERTS; ++e) {
                uint32_t in[2], hid = 0;
                read_tile_bytes(api, chip, coord, m.input_ready_addr + e * TT_EP32_FLAG_STRIDE, in, sizeof(in));
                hid = read_u32(api, open_tile_l1(api, chip, coord, m.ready_addr + e * TT_EP32_FLAG_STRIDE));
                s += " " + name(in[0]) + "/" + std::to_string(in[1]) + "/" + name(hid);
            }
            std::printf("  %s MoE:%s\n", worker_name(chip, coord).c_str(), s.c_str());
        }
        if (now == TT_EP32_KIND_GATE || now == TT_EP32_KIND_O) {
            std::string list;
            for (const std::vector<uint8_t> &bytes : program.jobs) {
                list += " kind " + std::to_string(bytes[8]);
            }
            for (const Ep32Load &load : program.loads) {
                list += " load " + std::to_string(load.l1) + "+" + std::to_string(load.data.size()) + " before " +
                        std::to_string(load.job);
            }
            std::printf("  %s:%s\n", worker_name(chip, coord).c_str(), list.c_str());
        }
        for (const std::vector<uint8_t> &bytes : program.jobs) {
            TtEp32GatherJob g;
            std::memcpy(&g, bytes.data(), std::min(bytes.size(), sizeof(g)));
            if (g.kind == TT_EP32_KIND_GATHER && g.nonce == nonce) {
                std::printf("  %s gather: count %u of %u, go %s\n", worker_name(chip, coord).c_str(),
                            read_u32(api, open_tile_l1(api, chip, coord, g.count_addr)), g.count,
                            name(read_u32(api, open_tile_l1(api, chip, coord, g.go_addr))).c_str());
                break;
            }
        }
    }
    for (const auto &[what, coords] : jobs) {
        std::string some;
        for (size_t i = 0; i < coords.size() && i < 8u; ++i) {
            some += " " + worker_name(chip, coords[i]);
        }
        std::printf("  chip %zu: %zu workers: %s:%s\n", chip, coords.size(), what.c_str(), some.c_str());
    }
    for (const EthEnd &end : ends) {
        if (end.chip != chip) {
            continue;
        }
        std::string runs;
        for (uint32_t run = 0; run < TT_XFER_RUNS; ++run) {
            runs += " " + name(read_u32(api, open_eth_l1(api, end, TT_XFER_RESULT_ADDR(run))));
        }
        std::printf("  %s results:%s\n", eth_end_name(end).c_str(), runs.c_str());
    }
}

// One layer's data: its KV heads' qkv weights and the block's users (BlockSetup), every chip's own O, owner and expert
// weights. `owners` as the device loads them; `proxy` with their residuals and choices after the attention, as the
// combine takes them, and `d` their routes and rows, for chip 0's block (every chip's in layer 0).
struct LayerData {
    BlockSetup b;
    std::vector<OwnerData> owners, proxy;
    std::vector<MoeWeights> weights;
    DispatchUsers d;
    size_t spills = 0; // The experts the device's routing gives more pairs than their blocks hold (expert_spills).
};

// A layer's weights: its KV heads (BlockHead, their proxies unset), each chip's O, owner and expert weights, and each
// chip's input norm, which the layer before's combine takes. The owners' residuals, partials and outputs are the
// layer's to set.
struct LayerWeights {
    std::vector<BlockHead> heads;
    std::vector<OData> o;
    std::vector<OwnerData> owners;
    std::vector<MoeWeights> moe;
    std::vector<std::vector<float>> input_norm; // [chip]
};

// A layer's weights for `chips` chips, each chip's to fill.
LayerWeights layer_weights(size_t chips) {
    LayerWeights w;
    w.o.resize(chips);
    w.owners.resize(chips);
    w.moe.resize(chips);
    w.input_norm.resize(chips);
    return w;
}

// Where a layer bench's weights, tokens and positions come from: the benches' draws (bench_source) or a model's
// (tt_ep32_model.cpp). `layer` gives a layer's weights. `tokens` are each ring's users' at the launch's first step
// and `positions` every ring's; `forced`, if any, each ring's tokens of each step for the next in place of the head's
// (TtEp32TopJob). A table of one ring is every ring's (ring_rows); the proxy follows ring 0, chip 0's.
struct Ep32Source {
    std::function<LayerWeights(uint32_t layer)> layer;
    std::function<std::vector<uint16_t>(uint32_t token)> embed_row;
    std::vector<float> embed_norm; // The first layer's input norm.
    std::function<HeadData(uint32_t tp)> head;
    std::vector<std::vector<uint32_t>> tokens; // [ring][user]
    std::vector<uint32_t> positions;
    std::vector<std::vector<std::vector<uint32_t>>> forced; // [ring][step][user], TT_EP32_NO_TOKEN where the head picks
};

// Ring `ring`'s entry of a per-ring table of Ep32Source.
template<typename T> const T &ring_rows(const std::vector<T> &table, size_t ring) {
    return table[ring % table.size()];
}

// The rings of chip_rings.
size_t rings_count(const std::vector<size_t> &rings) {
    return *std::max_element(rings.begin(), rings.end()) + 1u;
}

// Each chip's ring: the rank of its block by the block's first chip, chip 0's first.
std::vector<size_t> chip_rings(const Rs8Plan &r) {
    std::vector<size_t> firsts;
    for (const auto &block : r.block_of) {
        firsts.push_back(*std::min_element(block.begin(), block.end()));
    }
    std::vector<size_t> sorted = firsts;
    std::sort(sorted.begin(), sorted.end());
    sorted.erase(std::unique(sorted.begin(), sorted.end()), sorted.end());
    std::vector<size_t> rings;
    for (size_t first : firsts) {
        rings.push_back(size_t(std::lower_bound(sorted.begin(), sorted.end(), first) - sorted.begin()));
    }
    return rings;
}

// A step's tokens for ring 0's next (the head's `best`) with the source's forced tokens of step `step` in their place.
std::vector<uint32_t> forced_tokens(const Ep32Source &source, uint32_t step, std::vector<uint32_t> best) {
    for (uint32_t u = 0; u < best.size() && !source.forced.empty(); ++u) {
        const uint32_t forced = source.forced[0][step][u];
        best[u] = forced == TT_EP32_NO_TOKEN ? best[u] : forced;
    }
    return best;
}

// The step's embedding (TtEp32NormJob token_addr): each chip's own table, its bf16 rows round robin over the DRAM
// channels from embed_dram, past the head's strips. The bench's rows are random, each from a seed of its own, and every
// block's users take the same tokens.
constexpr uint32_t embed_dram = 0xD0000000u;
static_assert(TT_EP32_EMBED_CHANNELS == bh_dram_channels &&
              head_launch_layout.dram +
                      uint64_t(head_strips / (bh_dram_channels * head_readers_per_channel) + 1u) * head_strip_stride <=
                  embed_dram &&
              embed_dram + uint64_t(TT_GPT_OSS_VOCAB / TT_EP32_EMBED_CHANNELS + 1u) * TT_EP32_EMBED_ROW_BYTES <=
                  0x100000000ull);
constexpr uint32_t embed_seed = 2033u;

std::vector<uint16_t> embed_row(uint32_t token) {
    std::seed_seq seed{embed_seed, token};
    std::mt19937 random(seed);
    Ep32Normal normal(random, 1.0f);
    std::vector<uint16_t> row(TT_GPT_OSS_DIM);
    for (uint16_t &x : row) {
        x = fp32_to_bf16(normal());
    }
    return row;
}

std::vector<uint32_t> embed_tokens() {
    std::mt19937 random(embed_seed);
    std::uniform_int_distribution<uint32_t> token(0u, TT_GPT_OSS_VOCAB - 1u);
    std::vector<uint32_t> tokens(qkv_users);
    for (uint32_t &t : tokens) {
        t = token(random);
    }
    return tokens;
}

// The first layer's input norm, every chip's.
std::vector<float> embed_norm_weight() {
    std::mt19937 random(embed_seed + 1u);
    Ep32Normal normal(random, 1.0f);
    std::vector<float> weight(TT_GPT_OSS_DIM);
    for (float &w : weight) {
        w = bf16_to_fp32(fp32_to_bf16(0.2f * normal() + 1.0f));
    }
    return weight;
}

// The proxy's residual and norm of a token's row.
OwnerUser embed_expected(const Ep32Source &source, uint32_t token) {
    OwnerUser e;
    const std::vector<uint16_t> row = source.embed_row(token);
    e.residual.resize(TT_GPT_OSS_DIM);
    e.normed.resize(TT_GPT_OSS_DIM);
    std::transform(row.begin(), row.end(), e.residual.begin(), [](uint16_t x) { return bf16_to_fp32(x); });
    owner_expected_norm(source.embed_norm, e, TT_EP32_NORM_SHARDS);
    return e;
}

// The bench's users' positions at a launch of `steps`' first step: the last step's newest at most 4095, every eighth
// user 127 positions on from the one before, so that each launch's last step takes a new chunk for some users and the
// window rings wrap.
std::vector<uint32_t> bench_positions(uint32_t steps) {
    std::vector<uint32_t> positions;
    for (uint32_t u = 0; u < qkv_users; ++u) {
        positions.push_back(attn_context - steps - u % 8u * 127u);
    }
    return positions;
}

// The users' positions at step `step`: each one on from the step before's.
std::vector<uint32_t> layer_positions(const Ep32Source &source, uint32_t step) {
    std::vector<uint32_t> positions = source.positions;
    for (uint32_t &p : positions) {
        p += step;
    }
    return positions;
}

// The benches' weights (Ep32Source): layer l's from seeds of its own, every chip of a ring the same KV head, with
// random tokens and the bench's positions for a launch of `steps`, every user of the steps before the last and every
// fourth user of the last forced to a token of its own (the head on the proxy for the last step alone); with `hot` (not
// TT_EP32_NO_EXPERT), every owner's router bias puts expert `hot` first.
Ep32Source bench_source(size_t chips, uint32_t steps, uint32_t hot) {
    Ep32Source s;
    s.layer = [chips, hot](uint32_t layer) {
        LayerWeights w = layer_weights(chips);
        w.heads.push_back(bench_block_head(2030u + 1000u * layer));
        host_parallel(chips, [&](size_t chip) {
            w.o[chip] = o_data(2031u + 1000u * layer + uint32_t(chip));
            w.owners[chip] = owner_data(5003u + 100000u * layer + uint32_t(chip));
            if (hot != TT_EP32_NO_EXPERT) {
                w.owners[chip].router_bias[hot] += 100.0f;
            }
            w.moe[chip] = moe_weights(TT_EP32_TOKEN_BLOCK, 2029u + 1000u * layer + uint32_t(chip));
            w.input_norm[chip] = w.owners[chip].norm_weight;
        });
        return w;
    };
    s.embed_row = embed_row;
    s.embed_norm = embed_norm_weight();
    s.head = [](uint32_t tp) { return head_data(head_seed + tp); };
    s.tokens = {embed_tokens()};
    s.positions = bench_positions(steps);
    s.forced.assign(1u, std::vector(steps, std::vector<uint32_t>(qkv_users, TT_EP32_NO_TOKEN)));
    for (uint32_t step = 0; step < steps; ++step) {
        const uint32_t stride = step + 1u < steps ? 1u : 4u;
        for (uint32_t u = (4u - step % 4u) % stride; u < qkv_users; u += stride) {
            s.forced[0][step][u] = (u * 7919u + step * 104729u) % TT_GPT_OSS_VOCAB;
        }
    }
    return s;
}

// Each layer's KV heads' users' K and V rows that qkv wrote in a launch's steps so far, [layer][head][user] in step
// order.
using LayerRows = std::vector<std::vector<std::vector<std::vector<AttnRows>>>>;

// A step's rows (`data`, every layer's) after those of the steps before.
void add_layer_rows(LayerRows &rows, const std::vector<LayerData> &data) {
    rows.resize(data.size());
    for (size_t layer = 0; layer < data.size(); ++layer) {
        const std::vector<BlockHead> &heads = data[layer].b.heads;
        rows[layer].resize(heads.size(), std::vector<std::vector<AttnRows>>(qkv_users));
        for (size_t h = 0; h < heads.size(); ++h) {
            const std::vector<AttnNewest> newest = compose_newest({heads[h].qx});
            for (uint32_t u = 0; u < qkv_users; ++u) {
                rows[layer][h][u].push_back({heads[h].qd.positions[u], newest[u].k, newest[u].v});
            }
        }
    }
}

// Layer 0's at step `step` of `steps` after the rows of the steps before (`earlier`): the block's data at the step's
// positions and the source's owners. With `tokens` the users' residuals are their rows of the embedding and the qkv
// input their norms.
LayerData first_layer_data(TtSimApi &api, const EthPorts &ports, const EthGrid &grid, uint32_t blocks, bool window,
                           const Ep32Source &source, const std::vector<uint32_t> &tokens, uint32_t step, uint32_t steps,
                           const std::vector<std::vector<std::vector<AttnRows>>> &earlier) {
    const size_t chips = ports.size();
    const bool embed = !tokens.empty();
    LayerWeights w = source.layer(0u);
    LayerData data{plan_block(api, ports, grid, std::move(w.heads), w.o), {}, {}, {}, {}};
    std::vector<OwnerUser> embedded;
    for (uint32_t token : tokens) {
        embedded.push_back(embed_expected(source, token));
    }
    for (BlockHead &h : data.b.heads) {
        qkv_set_positions(h.qd, layer_positions(source, step));
        for (size_t t = 0; t < embedded.size(); ++t) {
            std::transform(embedded[t].normed.begin(), embedded[t].normed.end(), h.qd.rows.begin() + t * TT_GPT_OSS_DIM,
                           [](float x) { return fp32_to_bf16(x); });
        }
    }
    set_block_proxy(data.b, window, step, steps, earlier);
    // Each owner's partials are O's.
    for (size_t chip = 0; chip < chips; ++chip) {
        OwnerData &od = w.owners[chip];
        if (embed) {
            od.embed_norm_weight = source.embed_norm;
        }
        for (uint32_t u = 0; u < owner_users && embed; ++u) {
            od.residual[u] = embedded[size_t(data.b.c[chip].tp) * owner_users + u].residual;
        }
    }
    rs8_set_partials(data.b.c, data.b.r, rs8_o_outputs(data.b.c), w.owners);
    MoeLayerUsers l = moe_layer_users_all(std::move(w.owners));
    std::vector<size_t> all(chips);
    std::iota(all.begin(), all.end(), size_t(0));
    data.spills = expert_spills(l.d, all, blocks);
    data.owners = l.owners;
    data.proxy = l.owners;
    // The device's residuals come from the embedding, so the host leaves them poisoned.
    for (size_t chip = 0; chip < chips && embed; ++chip) {
        data.owners[chip].residual.fill(std::vector<float>(TT_GPT_OSS_DIM, NAN));
    }
    // The combine adds onto the owner phase's residual with the choosers' weights.
    for (size_t chip = 0; chip < chips; ++chip) {
        for (uint32_t u = 0; u < owner_users; ++u) {
            data.proxy[chip].residual[u] = l.want[chip][u].residual;
            data.proxy[chip].output_weights[u] = l.want[chip][u].weights;
        }
    }
    data.weights = std::move(w.moe);
    data.d = std::move(l.d);
    return data;
}

// Layer `layer`'s, after `before` at step `step` of `steps` after the rows of the steps before (`earlier`): its
// weights `w`, chip 0's block's users from the proxy's combine of `before` (whose norm takes this layer's input norm).
// The experts that block's routing alone gives more pairs than their blocks hold are its spills (TtEp32SpillJob).
LayerData next_layer_data(LayerData &before, LayerWeights w, const std::vector<size_t> &block, uint32_t layer,
                          uint32_t blocks, bool window, uint32_t step, uint32_t steps,
                          const std::vector<std::vector<std::vector<AttnRows>>> &earlier) {
    const size_t chips = before.owners.size();
    LayerData data{before.b, std::move(w.owners), {}, std::move(w.moe), {}};
    for (size_t chip = 0; chip < chips; ++chip) {
        before.owners[chip].next_norm_weight = w.input_norm[chip];
        before.proxy[chip].next_norm_weight = w.input_norm[chip];
    }
    const std::vector<std::array<OwnerUser, owner_users>> after =
        moe_combine_owners(before.d, before.weights, block, before.proxy);
    data.b.heads = std::move(w.heads);
    for (BlockHead &h : data.b.heads) {
        qkv_set_positions(h.qd, before.b.heads[0].qd.positions);
        for (size_t o : block) {
            for (uint32_t u = 0; u < owner_users; ++u) {
                const size_t token = size_t(before.b.c[o].tp) * owner_users + u;
                std::transform(after[o][u].normed.begin(), after[o][u].normed.end(),
                               h.qd.rows.begin() + token * TT_GPT_OSS_DIM, [](float x) { return fp32_to_bf16(x); });
            }
        }
    }
    for (size_t chip = 0; chip < chips; ++chip) {
        data.b.c[chip].od = std::move(w.o[chip]);
    }
    set_block_proxy(data.b, window, step, steps, earlier);
    rs8_set_partials(data.b.c, data.b.r, rs8_o_outputs(data.b.c), data.owners);
    data.proxy = data.owners;
    data.d.route.assign(chips, TtEp32Route{});
    data.d.rows.assign(chips * owner_users, std::vector<uint16_t>(TT_GPT_OSS_DIM));
    for (size_t o : block) {
        for (uint32_t u = 0; u < owner_users; ++u) {
            data.proxy[o].residual[u] = after[o][u].residual;
            const OwnerUser e = owner_expected(data.proxy[o], u, TT_EP32_NORM_SHARDS);
            data.proxy[o].residual[u] = e.residual;
            data.proxy[o].output_weights[u] = e.weights;
            std::copy(e.top4.begin(), e.top4.end(), data.d.route[o].expert[u]);
            std::transform(e.normed.begin(), e.normed.end(), data.d.rows[o * owner_users + u].begin(),
                           [](float x) { return fp32_to_bf16(x); });
        }
    }
    data.spills = expert_spills(data.d, block, blocks);
    return data;
}

// Step `step`'s layers of a launch of `steps`, after each layer's rows of the steps before (`earlier`, or none): layer
// 0 from `tokens` (none: the host's input), each later layer from the one before. gpt-oss's sliding-window layers are
// the even ones.
std::vector<LayerData> step_layer_data(TtSimApi &api, const EthPorts &ports, const EthGrid &grid, uint32_t blocks,
                                       uint32_t layers, bool alternating, const Ep32Source &source,
                                       const std::vector<uint32_t> &tokens, uint32_t step, uint32_t steps,
                                       const LayerRows &earlier) {
    const auto window = [&](uint32_t layer) { return alternating && layer % 2u == 0; };
    const auto rows = [&](uint32_t layer) { return earlier.empty() ? LayerRows::value_type{} : earlier[layer]; };
    std::vector<LayerData> data;
    data.reserve(layers);
    data.push_back(first_layer_data(api, ports, grid, blocks, window(0u), source, tokens, step, steps, rows(0u)));
    const std::vector<size_t> block(data[0].b.r.block_of[0].begin(), data[0].b.r.block_of[0].end());
    for (uint32_t layer = 1; layer < layers; ++layer) {
        data.push_back(next_layer_data(data.back(), source.layer(layer), block, layer, blocks, window(layer), step,
                                       steps, rows(layer)));
    }
    return data;
}

// A step's spills, every layer's (LayerData spills).
size_t layer_spills(const std::vector<LayerData> &data) {
    size_t spills = 0;
    for (const LayerData &l : data) {
        spills += l.spills;
    }
    return spills;
}

// The proxy's tokens of chip 0's block after a step's last layer `l`, its owners' expert outputs filled.
std::vector<uint32_t> step_tokens_expected(const Ep32Source &source, LayerData &l, const std::vector<size_t> &block) {
    moe_combine_owners(l.d, l.weights, block, l.proxy);
    return head_tokens_expected(source.head, ag8_rows(l.b.c, l.proxy, block));
}

// Ring 0's tokens after step `step`, its last layer `l`: the source's forced tokens, the head on the proxy only when a
// user has none.
std::vector<uint32_t> step_tokens(const Ep32Source &source, uint32_t step, LayerData &l,
                                  const std::vector<size_t> &block) {
    const auto forced = [](uint32_t token) { return token != TT_EP32_NO_TOKEN; };
    if (!source.forced.empty() && std::all_of(source.forced[0][step].begin(), source.forced[0][step].end(), forced)) {
        return source.forced[0][step];
    }
    return forced_tokens(source, step, step_tokens_expected(source, l, block));
}

// Every row of the embedding on each DRAM channel of the chips, [channel][row / channels][2880].
std::vector<std::vector<uint16_t>> embed_table(const Ep32Source &source) {
    std::vector<std::vector<uint16_t>> table(TT_EP32_EMBED_CHANNELS);
    for (uint32_t c = 0; c < TT_EP32_EMBED_CHANNELS; ++c) {
        table[c].resize(size_t(TT_GPT_OSS_VOCAB - c + TT_EP32_EMBED_CHANNELS - 1u) / TT_EP32_EMBED_CHANNELS *
                        TT_GPT_OSS_DIM);
    }
    host_parallel(TT_GPT_OSS_VOCAB, [&](size_t token) {
        const std::vector<uint16_t> row = source.embed_row(uint32_t(token));
        std::copy(row.begin(), row.end(),
                  table[token % TT_EP32_EMBED_CHANNELS].begin() + token / TT_EP32_EMBED_CHANNELS * TT_GPT_OSS_DIM);
    });
    return table;
}

// `tokens`' records {nonce, 0, token} as a top job leaves them, from `addr` on chip `chip`'s `coord`.
void write_token_records(TtSimApi &api, size_t chip, uint32_t coord, uint32_t addr, const std::vector<uint32_t> &tokens,
                         uint32_t nonce) {
    std::vector<uint32_t> records;
    for (uint32_t token : tokens) {
        records.insert(records.end(), {nonce, 0u, token, 0u});
    }
    write_tile_bytes(api, chip, coord, addr, records.data(), records.size() * sizeof(uint32_t));
}

// The rows of the users at TP index `tp` of a ring's `tokens` in chip `chip`'s DRAM (embed_dram).
void write_embed_rows(TtSimApi &api, const Ep32Source &source, size_t chip, const std::vector<uint32_t> &tokens,
                      uint32_t tp) {
    for (uint32_t u = 0; u < owner_users; ++u) {
        const uint32_t token = tokens[tp * owner_users + u];
        const std::vector<uint16_t> row = source.embed_row(token);
        write_tile_bytes(api, chip, dram_endpoint(token % TT_EP32_EMBED_CHANNELS, 0u).coord,
                         embed_dram + uint64_t(token / TT_EP32_EMBED_CHANNELS) * TT_EP32_EMBED_ROW_BYTES, row.data(),
                         TT_EP32_EMBED_ROW_BYTES);
    }
}

// Ring `ring`'s tokens as the host gives the first step on chip `chip`'s token worker, and the rows of the users at
// TP index `tp` in its DRAM.
void write_embed_tokens(TtSimApi &api, const Ep32Source &source, size_t ring, size_t chip, uint32_t coord, uint32_t tp,
                        uint32_t nonce) {
    const std::vector<uint32_t> &tokens = ring_rows(source.tokens, ring);
    write_token_records(api, chip, coord, head_top_tokens, tokens, nonce);
    write_embed_rows(api, source, chip, tokens, tp);
}

// A norm job's input as the embedding of the token in the record of user `token_user` from token_addr, once it holds
// token_nonce (TtEp32NormJob token_addr); the caller sets the record's worker.
void set_embed_input(TtEp32NormJob &job, uint32_t token_addr, uint32_t token_nonce, uint32_t token_user) {
    job.token_addr = token_addr;
    job.token_nonce = token_nonce;
    job.token_user = token_user;
    job.embed_addr = embed_dram;
    for (uint32_t c = 0; c < TT_EP32_EMBED_CHANNELS; ++c) {
        job.embed_dram[c] = dram_endpoint(c, 0u).coord;
    }
}

// Chip `chip`'s embedding before the first layer, as a layer -1's combine norm and AG8 (TtXferLoop lead, nonces `n`):
// each norm shard's users' rows by token (TtEp32NormJob token_addr) normed into AG8's slots, the lead run's gate, once
// every end of the chip has left transfer wait_run's result `wait_nonce`, and the hubs' broadcasts to the qkv bands.
// The caller sets the token worker once the head has chosen it.
void add_embed_chip(TtSimApi &api, size_t chip, const MoeCombineChip &mc, const OwnerData &od, uint32_t tp,
                    OwnerSendLists &sends, const std::array<uint32_t, qkv_blocks> &hubs,
                    const std::vector<std::vector<TensixWorker>> &bands, const std::vector<XferRun> &runs,
                    uint32_t wait_run, uint32_t wait_nonce, const LayerNonces &n, uint32_t token_nonce,
                    Ep32Programs &p) {
    for (uint32_t pair = 0; pair < owner_pairs; ++pair) {
        for (uint32_t s = 0; s < TT_EP32_NORM_SHARDS; ++s) {
            const uint32_t coord = mc.owner.norm_coords[pair][s];
            TtEp32NormJob job = load_owner_norm(api, chip, mc.owner.norm_coords[pair], s, od, pair, n.nonce,
                                                NormInput::embed, owner_pair_addr, p);
            load_send_lists(api, chip, coord, sends[pair][s].sends, sends[pair][s].counts, owner_ag8_send_addr,
                            owner_max_sends, owner_max_counts, job);
            job.go_addr = sends[pair][s].go_addr;
            set_embed_input(job, head_top_tokens, token_nonce, tp * owner_users + 2u * pair);
            add_ep32_job(p, coord, job);
        }
    }
    const std::vector<uint32_t> waiters = gate_norm_waiters(mc.owner, sends, ep32_counter(ep32_counter_go));
    add_ep32_job(p, hubs[0],
                 layer_gate_job(api, chip, hubs[0], runs, 3u, 0u - 1u, wait_run, wait_nonce, true, waiters, n.nonce));
    for (uint32_t qb = 0; qb < qkv_blocks; ++qb) {
        add_ep32_job(p, hubs[qb],
                     ag8_hub_job(api, chip, hubs[qb], bands[qb], compose_qkv_layout.input,
                                 ep32_counter(ep32_counter_qkv_ready), n.nonce));
    }
}

// `layers` decoder layers on every chip in one launch, each layer's programs, the second's on, loaded by every worker
// from DRAM once its chip's MoE of the layer before is done (TtEp32Layer); the ETH ends run the four transfers once per
// layer. Chip 0's block is checked against the proxy chained through every layer. With `alternating` the even layers
// are sliding-window layers. With `head` the last layer's AG8 lands on every worker and each chip's LM head share and
// argmax follow (tt_ep32_head.cpp), checked on chip 0; the other chips' strips are left as their DRAM holds them. With
// `embed` (and the head) the first layer's input is the embedding of tokens the host leaves where the top jobs leave
// theirs (add_embed_chip). With `steps` (and the embedding) the launch runs every layer and the head that many times,
// each step's input the embedding of the tokens of the step before, each user a position on (layer_positions), every
// chip's strips written, and each step's first layer loaded once the chip's head of the step before is done. With
// `checked_steps` fewer than `steps`, the proxy chains through those alone, and only their logged tokens are checked.
LayerRun run_ep32_decoder_layers(TtSimApi &api, const EthPorts &ports, const EthGrid &grid, double mhz,
                                 const Ep32MoeShape &shape, uint32_t trace, uint32_t layers, bool alternating,
                                 bool head, bool embed, uint32_t steps, uint32_t checked_steps,
                                 const Ep32Source &source) {
    const size_t chips = ports.size();
    if (chips * TT_EP32_CHIP_EXPERTS != TT_EP32_EXPERTS) {
        throw std::runtime_error("layer bench: the routers choose among " + std::to_string(TT_EP32_EXPERTS) +
                                 " experts, so " + std::to_string(TT_EP32_EXPERTS / TT_EP32_CHIP_EXPERTS) + " chips");
    }
    if (layers == 0) {
        throw std::runtime_error("layer bench: at least one layer");
    }
    if (steps > 1u && !embed) {
        throw std::runtime_error("layer bench: later steps take the embedding of the step before's tokens");
    }
    LayerRows rows;
    std::vector<LayerData> data = step_layer_data(api, ports, grid, shape.blocks, layers, alternating, source,
                                                  embed ? source.tokens[0] : std::vector<uint32_t>{}, 0u, steps, rows);
    // The chips' workers and plans, every step's.
    const BlockSetup b = data[0].b;
    const std::vector<size_t> rings = chip_rings(b.r);
    const std::vector<size_t> block(b.r.block_of[0].begin(), b.r.block_of[0].end());
    // A later step's tokens are any rows: the whole table on every chip.
    if (steps > 1u) {
        const std::vector<std::vector<uint16_t>> table = embed_table(source);
        host_parallel(chips * TT_EP32_EMBED_CHANNELS, [&](size_t i) {
            const uint32_t c = uint32_t(i % TT_EP32_EMBED_CHANNELS);
            write_tile_bytes(api, i / TT_EP32_EMBED_CHANNELS, dram_endpoint(c, 0u).coord, embed_dram, table[c].data(),
                             table[c].size() * sizeof(uint16_t));
        });
    }
    std::vector<MoeCombineChip> m;
    std::vector<std::array<uint32_t, dispatch_pickers>> pickers;
    for (size_t chip = 0; chip < chips; ++chip) {
        m.push_back(plan_moe_combine_chip(chip, b.c[chip].workers, shape, {}, {}));
        pickers.push_back(dispatch_picker_coords(chip, b.c[chip].workers, m.back().taken));
    }
    XferPlan dispatch = plan_dispatch(ports, grid, pickers);
    const XferPlan combine = plan_xfer_a2a(ports, grid, false, combine_plan_bytes, combine_plan_bytes);
    const std::vector<std::array<uint32_t, qkv_blocks>> hubs = plan_ag8_hubs(b.c, m, pickers);
    XferPlan ag8 = plan_xfer_ag_block(ports, grid, ag8_message_bytes, ag8_piece_bytes,
                                      [&](size_t chip, size_t sender) { return ag8_landing(b.c, hubs, chip, sender); });
    std::vector<OwnerSendLists> sends(chips), next_sends(chips);
    std::vector<uint32_t> own_producers(chips);
    std::vector<std::vector<uint32_t>> messages;
    for (size_t chip = 0; chip < chips; ++chip) {
        sends[chip] = moe_layer_sends(dispatch, chip, pickers[chip], m[chip].spread, own_producers[chip]);
        next_sends[chip] = ag8_sends(ag8, chip, ag8_landing(b.c, hubs, chip, chip), owner_pair_addr);
        messages.push_back(dispatch_message(data[0].d, chip));
    }
    // As in the MoE layer bench, the dispatch's tags differ from the combine's in the top bit and the owner phase has a
    // nonce of its own, its gate's too; RS8's tags differ from both in bit 29, and its gate, on the second AG8 hub's
    // worker, lets the gathers write. The dispatch's tails and starts are the gates'. AG8's differ from all in bit 28,
    // and its gate, on the first AG8 hub's worker, lets the combine's norm write.
    const uint32_t base = ep32_nonce();
    const LayerNonces first = layer_nonces(base, 0u), lead = layer_nonces(base, 0u - 1u);
    const LayerNonces last = layer_nonces(base, (steps - 1u) * (layers + 1u) + layers - 1u);
    // The host's tokens and head transfer stand in for those of a step before the first.
    const LayerNonces before_first = layer_nonces(base, 0u - 2u);
    const XferWord zero = [](const XferPiece &, uint32_t) { return 0u; };
    std::vector<XferRun> runs{{&b.r.plan, zero, first.rs8, false, true},
                              {&dispatch, XferWord{}, first.dispatch, trace == 0u},
                              {&combine, XferWord{}, first.nonce, trace == 1u},
                              {&ag8, XferWord{}, first.ag8}};
    const uint32_t looped = uint32_t(runs.size());
    // With the head, a fifth transfer once after the last layer: each chip's head bests to every chip of its block.
    XferPlan head_plan;
    const CombineMaps maps{dispatch_routes_addr, dispatch_map_addr, dispatch_map_count_addr, dispatch_pickers};
    const uint32_t go = ep32_counter(ep32_counter_go), rs8_go = ep32_counter(ep32_counter_rs8_go);
    const uint32_t done = ep32_counter(ep32_counter_moe_done), landed = ep32_counter(ep32_counter_landed);
    const uint32_t head_done = ep32_counter(ep32_counter_head_done);
    // Zero before any worker runs: loading layer 0 lets each worker start counting.
    for (size_t chip = 0; chip < chips; ++chip) {
        write_u32(api, open_tile_l1(api, chip, hubs[chip][0], landed), 0u);
        clear_moe_spill_stats(api, chip, m[chip].moe);
    }
    std::vector<Ep32Programs> programs(chips);
    std::vector<HeadChip> heads(chips);
    std::vector<uint32_t> tops(chips);
    std::vector<uint64_t> load_bytes(chips);
    std::vector<Ep32LayerLink> head_links(chips);
    // The last layer's, with any head jobs, whose ends L1 holds after the run; `programs` ends with layer 0's.
    std::vector<Ep32Programs> last_programs(chips);
    // The last layer first, so that the first's host writes to L1 are the ones left.
    for (uint32_t layer = layers; layer-- > 0;) {
        const LayerData &l = data[layer];
        const LayerNonces n = layer_nonces(base, layer);
        for (size_t chip = 0; chip < chips; ++chip) {
            const MoeCombineChip &mc = m[chip];
            Ep32Programs p;
            const bool embeds = embed && layer == 0;
            const std::vector<std::vector<TensixWorker>> bands = moe_bands(b.c[chip].workers, qkv_blocks);
            if (embeds) {
                // A later step's AG8 takes the slots of the head's transfer of the step before.
                add_embed_chip(api, chip, mc, l.owners[chip], b.c[chip].tp, next_sends[chip], hubs[chip], bands, runs,
                               steps > 1u ? 4u : TT_XFER_NONE, before_first.head, lead, before_first.nonce, p);
            }
            // The layer before's AG8, or the embedding's.
            const LayerNonces before = layer ? layer_nonces(base, layer - 1u) : lead;
            // RS8's gathers are most of the chip's workers, so its gate broadcasts their go. RS8 shares the slots of
            // the layer before's AG8.
            TtEp32GateJob rs8_gate =
                layer_gate_job(api, chip, hubs[chip][1], runs, 0u, layer, layer || embeds ? 3u : TT_XFER_NONE,
                               layer || embeds ? before.ag8 : 0u, false, {}, n.rs8);
            rs8_gate.go_addr = rs8_go;
            std::tie(rs8_gate.go_rect, rs8_gate.go_tiles) = ep32_worker_rect(b.c[chip].workers);
            add_ep32_job(p, hubs[chip][1], rs8_gate);
            // After the block's jobs on the planner's worker, which RS8 may wait for.
            const TtEp32GateJob gate = layer_gate_job(api, chip, mc.planner, runs, 1u, layer, 0u, n.rs8, true,
                                                      gate_norm_waiters(mc.owner, sends[chip], go), n.owner);
            const TtEp32GateJob next_gate = layer_gate_job(api, chip, hubs[chip][0], runs, 3u, layer, 2u, n.nonce, true,
                                                           gate_norm_waiters(mc.owner, next_sends[chip], go), n.nonce);
            load_block_chip(api, chip, l.b, l.owners[chip], sends[chip], n.nonce, n.owner, n.rs8, rs8_go, layer, p);
            add_ep32_job(p, mc.planner, gate);
            add_ep32_job(p, hubs[chip][0], next_gate);
            const bool to_head = head && layer + 1u == layers;
            for (uint32_t qb = 0; qb < qkv_blocks; ++qb) {
                const uint32_t ready = to_head ? ep32_counter(ep32_counter_head_ready) + qb * TT_EP32_FLAG_STRIDE
                                               : ep32_counter(ep32_counter_qkv_ready);
                const uint32_t dst =
                    to_head ? head_launch_layout.input + qb * qkv_input_bytes : compose_qkv_layout.input;
                add_ep32_job(p, hubs[chip][qb],
                             ag8_hub_job(api, chip, hubs[chip][qb], to_head ? b.c[chip].workers : bands[qb], dst, ready,
                                         n.nonce));
            }
            load_dispatch_chip(api, chip, mc.moe, pickers[chip], mc.planner, messages, own_producers[chip], n.nonce, p);
            write_moe_strips(api, chip, mc.moe, l.weights[chip], layer);
            load_moe_chip(api, chip, mc.moe, l.weights[chip], n.nonce, MoeRows{mc.planner, combine_rows_count_addr},
                          layer, p);
            load_combine_chip(api, chip, mc, combine, data[0].d, maps, l.owners[chip], n.nonce, 2u, 1u, n.dispatch,
                              true, next_sends[chip], p);
            if (layer || embeds) {
                // The layer's input is the AG8 hubs' of the layer before, or of the embedding.
                patch_ep32_jobs<TtEp32QkvJob>(p, TT_EP32_KIND_QKV,
                                              [&](TtEp32QkvJob &j) { j.ready_nonce = before.nonce; });
            }
            // The engine adds the layer's step to the lists' tags (TtXferLoop). The planner's program starts with the
            // host's start, so its size job needs no go of its own, and no later layer has one.
            patch_ep32_jobs<TtEp32SizeJob>(p, TT_EP32_KIND_SIZE, [&](TtEp32SizeJob &j) {
                j.list_nonce = first.nonce;
                j.go_addr = 0u;
                j.done_addr = layers > 1u ? done : 0u;
            });
            share_ep32_loads(p);
            load_bytes[chip] += ep32_load_bytes(p);
            set_moe_read_ahead(p);
            // After the loads are shared, which go to the workers with the fewest jobs: the head job loads none.
            if (to_head) {
                heads[chip] = plan_head_chip(chip, head_workers(p, b.c[chip].workers));
                tops[chip] = head_top_worker(chip, p, heads[chip], b.c[chip].workers);
                const HeadGather gather{tops[chip], head_top_gather, ep32_counter(ep32_counter_head_gather)};
                for (uint32_t r = 0; r < heads[chip].readers.size(); ++r) {
                    add_ep32_job(p, heads[chip].coords[r],
                                 head_reader_job(heads[chip], head_launch_layout, r, n.nonce,
                                                 ep32_counter(ep32_counter_head_ready), qkv_blocks,
                                                 b.c[chip].tp * head_rows, gather));
                }
            }
            if (embeds) {
                // The embedding reads its tokens where the top job leaves them, on the worker the head has chosen.
                write_embed_tokens(api, source, rings[chip], chip, tops[chip], b.c[chip].tp, before_first.nonce);
                patch_ep32_jobs<TtEp32NormJob>(p, TT_EP32_KIND_NORM, [&](TtEp32NormJob &j) {
                    j.token_coord = j.token_addr ? tops[chip] : j.token_coord;
                });
            }
            const uint32_t publishers = uint32_t(
                std::count_if(p.begin(), p.end(), [](const auto &program) { return program.second.publish != 0u; }));
            // The next step's first layer reuses the L1 of the head, which follows the last layer's MoE.
            const Ep32LayerLink link{layer,      layers,        to_head && steps > 1u ? head_done : done,
                                     n.nonce,    hubs[chip][0], landed,
                                     publishers, steps,         (layers + 1u) * layer_nonce_step};
            if (to_head) {
                head_links[chip] = link;
            } else {
                load_ep32_layer(api, chip, p, link);
            }
            programs[chip] = std::move(p);
        }
        if (head && layer + 1u == layers) {
            head_plan =
                plan_xfer_ag_block(ports, grid, head_top_bytes, head_top_bytes, [&](size_t chip, size_t sender) {
                    return std::pair<uint32_t, uint32_t>{tops[chip],
                                                         head_top_landing + b.c[sender].tp * head_top_bytes};
                });
            add_head_top(api, runs, head_plan, first.head, b.c, tops, layer, n, steps > 1u ? head_done : 0u,
                         !source.forced.empty(), programs);
            for (size_t chip = 0; chip < chips; ++chip) {
                load_ep32_layer(api, chip, programs[chip], head_links[chip]);
            }
        }
        if (layer + 1u == layers) {
            last_programs = programs;
        }
    }
    // A later step's users on every chip take tokens from their heads.
    std::vector<HeadData> head_shares(head ? TT_EP32_TP : 0u);
    host_parallel(head_shares.size(), [&](size_t tp) { head_shares[tp] = source.head(uint32_t(tp)); });
    for (uint32_t tp = 0; head && tp < TT_EP32_TP; ++tp) {
        const HeadData &d = head_shares[tp];
        host_parallel(chips, [&](size_t chip) {
            const bool checked = ep32_holds(block, chip);
            if (b.c[chip].tp == tp && (checked || steps > 1u)) {
                write_head_strips(api, heads[chip], head_launch_layout, d);
            }
        });
    }
    // Each step's forced tokens, on every chip its ring's.
    for (size_t chip = 0; chip < chips && !source.forced.empty(); ++chip) {
        const std::vector<std::vector<uint32_t>> &forced = ring_rows(source.forced, rings[chip]);
        std::vector<uint32_t> table;
        for (uint32_t s = 0; s < steps; ++s) {
            if (forced.size() < steps || forced[s].size() != TT_EP32_HEAD_TOKENS) {
                throw std::runtime_error("layer bench: forced tokens for " + std::to_string(steps) + " steps of " +
                                         std::to_string(TT_EP32_HEAD_TOKENS) + " users");
            }
            table.insert(table.end(), forced[s].begin(), forced[s].end());
        }
        write_tile_bytes(api, chip, dram_endpoint(qkv_rope_channel, 0u).coord, head_forced_dram, table.data(),
                         table.size() * sizeof(uint32_t));
    }
    // The embedding's AG8 leads the layers.
    load_xfers(api, runs, TtXferLoop{layers, layer_nonce_step, looped, embed ? 1u : 0u, steps, 0u, 0u, 0u, 0u});
    const std::vector<EthEnd> ends = xfer_launch_ends(runs);
    for (const EthEnd &end : steps > 1u ? ends : std::vector<EthEnd>{}) {
        write_u32(api, open_eth_l1(api, end, TT_XFER_RESULT_ADDR(4u)), before_first.head);
    }
    release_eth_ends(api, ends);
    const auto at = std::chrono::steady_clock::now() + std::chrono::milliseconds(100);
    const std::vector<uint32_t> starts = start_moe_combine(api, m, programs, mhz, at);
    const std::vector<uint32_t> end_starts = post_xfer_starts(api, runs, chips, mhz, at);
    check_ep32_lead(at, "layer");
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::milliseconds(10000u + 2u * steps * (layers + 1u));
    LayerRun run;
    run.spills = layer_spills(data);
    for (const LayerData &l : data) {
        run.floor_us += attn_stream_floor_us(l.b.heads[0].d.contexts) + ep32_floor_us(1u);
    }
    run.floor_us = (run.floor_us + (head ? head_floor_us() : 0.0)) * steps;
    run.loads_us = double(*std::max_element(load_bytes.begin(), load_bytes.end())) * steps / (bh_dram_gbps * 1e3);
    std::string stuck;
    // Every chip's workers before any ETH end: the host's read of a wedged ETH tile can take the host down.
    const auto fail = [&]() {
        for (size_t chip = 0; chip < chips; ++chip) {
            print_layer_stuck(api, chip, programs[chip], {}, base, steps * (layers + 1u), steps == 1u);
        }
        std::fflush(stdout);
        for (size_t chip = 0; chip < chips; ++chip) {
            print_layer_stuck(api, chip, {}, ends, base, steps * (layers + 1u), false);
        }
        throw std::runtime_error("layer: did not finish:" + stuck);
    };
    finish_moe_combine(api, m, programs, last_programs, starts, mhz, deadline, run.moe, stuck);
    if (!stuck.empty()) {
        fail();
    }
    run.block.eth_us = xfer_run_us(api, b.r.plan, 0u, last.rs8, end_starts, mhz, deadline, stuck);
    run.moe.ag_us = xfer_run_us(api, dispatch, 1u, last.dispatch, end_starts, mhz, deadline, stuck);
    run.moe.eth_us = xfer_run_us(api, combine, 2u, last.nonce, end_starts, mhz, deadline, stuck);
    run.ag8_us = xfer_run_us(api, ag8, 3u, last.ag8, end_starts, mhz, deadline, stuck);
    hold_eth_ends(api, ends);
    if (!stuck.empty()) {
        fail();
    }
    MoeSpillStats spills;
    for (size_t chip = 0; chip < chips; ++chip) {
        add_moe_spill_stats(api, chip, m[chip].moe, spills);
    }
    run.rounds = spills.rounds;
    run.most_pairs = spills.most_pairs;
    for (size_t chip = 0; chip < chips; ++chip) {
        rs8_chip_times(api, chip, b.c[chip], last_programs[chip], starts[chip], mhz, run.block);
        const auto end_us = [&](const std::vector<uint32_t> &coords, uint32_t kind) {
            return double(compose_last_end(api, chip, coords, last_programs[chip], kind, starts[chip]) - starts[chip]) /
                   mhz;
        };
        run.router_us = std::max(run.router_us, end_us(m[chip].owner.router_coords, TT_EP32_KIND_ROUTER));
        run.go_us = std::max(run.go_us, end_us({m[chip].planner}, TT_EP32_KIND_GATE));
        run.qkv_in_us = std::max(run.qkv_in_us, end_us({hubs[chip].begin(), hubs[chip].end()}, TT_EP32_KIND_HUB));
        run.ag8_go_us = std::max(run.ag8_go_us, end_us({hubs[chip][0]}, TT_EP32_KIND_GATE));
        for (const std::vector<uint32_t> &coords : m[chip].owner.norm_coords) {
            run.norm_us = std::max(run.norm_us, end_us(coords, TT_EP32_KIND_NORM));
        }
        run.moe.pick_us =
            std::max(run.moe.pick_us, end_us({pickers[chip].begin(), pickers[chip].end()}, TT_EP32_KIND_PICK));
        if (head) {
            const uint32_t end =
                compose_last_end(api, chip, heads[chip].coords, last_programs[chip], TT_EP32_KIND_HEAD, starts[chip]);
            run.head_us = std::max(run.head_us, double(end - starts[chip]) / mhz);
            const uint32_t top_end =
                compose_last_end(api, chip, {tops[chip]}, last_programs[chip], TT_EP32_KIND_TOP, starts[chip]);
            run.tokens_us = std::max(run.tokens_us, double(top_end - starts[chip]) / mhz);
        }
    }
    print_moe_layer_trace(api, trace, dispatch, combine, data[0].d, m, programs, starts, end_starts, mhz);
    // The later steps on the proxy, each from the tokens of the one before, the device's weights, one position on and
    // over the K and V rows of the steps before.
    const uint32_t proxied = std::min(steps, checked_steps);
    for (uint32_t s = 1; s < proxied; ++s) {
        const std::vector<uint32_t> tokens = step_tokens(source, s - 1u, data.back(), block);
        run.tokens.push_back(tokens);
        add_layer_rows(rows, data);
        // One step's layers at a time: 36 hold every chip's weights.
        data = {};
        data = step_layer_data(api, ports, grid, shape.blocks, layers, alternating, source, tokens, s, steps, rows);
        run.spills += layer_spills(data);
    }
    // Chip 0's block after the last layer: every owner through the combine, then its pairs on every chip of the block.
    LayerData &l = data.back();
    if (proxied == steps) {
        run.checked = check_moe_combine(api, m, l.d, l.weights, l.proxy, block);
    }
    if (head && proxied == steps) {
        const HeadTokens h = check_head_tokens(
            api, heads, tops, b.c, block, source.head, ag8_rows(l.b.c, l.proxy, block),
            source.forced.empty() ? std::vector<uint32_t>{} : source.forced[0][steps - 1u], last.nonce);
        run.checked += h.checked;
        run.tokens.push_back(h.tokens);
    } else if (head) {
        run.tokens.push_back(step_tokens(source, proxied - 1u, l, block));
    } else {
        // The first and last qkv producer of each band.
        constexpr uint32_t producers = qkv_producers / qkv_blocks;
        run.checked +=
            check_ag8(api, l.b.c, l.proxy, block, compose_qkv_layout.input, 0u, [&](size_t chip, uint32_t tb) {
                const std::vector<uint32_t> &p = l.b.q[chip].producers;
                return std::array<uint32_t, 2>{p[tb * producers], p[(tb + 1u) * producers - 1u]};
            });
    }
    if (head) {
        run.checked += check_head_log(api, block, run.tokens);
        for (size_t ring = 0; ring < rings_count(rings); ++ring) {
            run.log.push_back(
                read_head_log(api, size_t(std::find(rings.begin(), rings.end(), ring) - rings.begin()), steps));
        }
    }
    return run;
}

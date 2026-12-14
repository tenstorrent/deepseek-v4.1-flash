// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// The draft launch on a load: a draft step's launch on a Galaxy
// that holds the release's weights with the drafter (dsv41-load --reload --drafter), its stages' strips, sections,
// tables and router read where the load left them, against the drafter's row function (tt_dsv41_draft_row.cpp).
// With it the Markov part of a draft launch's head over the row function's turn pieces, and the synthetic bench's
// Markov set for it. Host side. Included by tt_backend.cpp after the row function.

namespace {

// A draft launch's user from the reference's draft dump (tools/dsv41_draft.py dump): its position word, its anchor
// and its rings ([stage] a window's bytes) as a verify's ring writer leaves them.
struct Dsv41DraftUser {
    uint32_t position, anchor;
    std::vector<std::vector<uint8_t>> rings;
};

// A draft dump's side of `count` users' rings (dsv41_draft_dump_users), read and made once: its tokens, the position
// past its step 0's, the first position held, each held position's kv of the stages' rings ([stage]
// TT_DSV41_HEAD_DIM, dsv41_draft_ring_kv on the share files' ring weights; no position is in it) and the stages'
// kv_norm rows.
struct Dsv41DraftDump {
    std::vector<int32_t> tokens;
    uint32_t top, first;
    std::vector<std::vector<uint16_t>> kv;
    std::vector<std::vector<float>> kv_norm;
};
Dsv41DraftDump dsv41_draft_dump(const std::string &shares, const SafetensorsSet &dump, uint32_t count) {
    constexpr uint32_t window = TT_DSV41_WINDOW, means_values = TT_DSV41_DRAFT_STAGES * TT_DSV41_DIM;
    const SafetensorsTensor *prompt = dump.find("prefill.main_hidden"), *all = dump.find("tokens");
    if (!prompt || prompt->rank != 2 || !all || all->rank != 1 || !dump.find("S0.position")) {
        throw std::runtime_error("dsv41 draft: the dump holds no prompt's means, tokens or draft pass 0");
    }
    const uint32_t prompt_rows = uint32_t(prompt->shape[0]);
    const uint32_t top = uint32_t(dsv41_draft_word(dump, "S0.position")) + 1u;
    std::vector<int32_t> tokens = dsv41_row_as<int32_t>(dsv41_row_read(dump, "tokens", st_i32, {all->shape[0]}));
    if (top < prompt_rows || top > prompt_rows + window || top >= tokens.size() || top + 1u < count + window ||
        tokens[top] != dsv41_draft_word(dump, "S0.anchor")) {
        throw std::runtime_error("dsv41 draft: the dump's prompt of " + std::to_string(prompt_rows) +
                                 " positions and " + std::to_string(tokens.size()) + " tokens does not hold " +
                                 std::to_string(count) + " users' rings and anchors below its step 0's position " +
                                 std::to_string(top) + ", or its tokens are not its step's anchor's");
    }
    const uint32_t first = top + 1u - count - window;
    std::vector<float> means = dsv41_row_bf16(dump, "prefill.main_hidden", {prompt_rows, means_values});
    means.erase(means.begin(), means.begin() + ptrdiff_t(size_t(first) * means_values));
    for (uint32_t p = prompt_rows; p < top; ++p) {
        const std::vector<float> row =
            dsv41_row_bf16(dump, "S" + std::to_string(p - prompt_rows) + ".main_hidden", {1, means_values});
        means.insert(means.end(), row.begin(), row.end());
    }
    const Dsv41DraftRingWeights w = dsv41_draft_ring_weights(shares);
    Dsv41DraftDump held{std::move(tokens), top, first, {}, w.kv_norm};
    for (uint32_t p = first; p < top; ++p) {
        held.kv.push_back(dsv41_draft_ring_kv(w, &means[size_t(p - first) * means_values]));
    }
    return held;
}

// `count` users from `dump`, teacher-forced as the row tool's stream is: user n's position word is the dump's step
// 0's less n, its anchor the dump's token there and its rings the entries of the TT_DSV41_WINDOW positions before
// it, each from the reference's means of its position (dsv41_draft_ring_entries, the verify's ring writer's proxy).
// User 0 is the dump's step 0. Host-laid at the launch's boundary: on the device a user's rings are its verifies'
// writers', its anchor its accept's and its position word its owner's (owner_positions_out). With `homes` (a
// position word a user, or none) user n is re-homed: its position word is homes[n] and its rings hold the same
// means' entries as a verify's writer makes them for the TT_DSV41_WINDOW positions before homes[n]; its anchor stays
// the dump's. A home under a window's positions holds the entries of the positions it has and zeros in the other
// slots, which a draft step's rows mask by the user's position word (dsv41_draft_window_run). With `takes` (a dump
// user a user, or none) user n's anchor and means are dump user takes[n]'s, the dump's step 0's less takes[n], in
// its own n's place: two users that take one dump user hold one prompt's entries wherever they sit. With `made` (a
// flag a user, or none) a user it does not name has its position word and anchor and no ring's bytes: a relay's
// standing user, whose rings its draft bench keeps.
std::vector<Dsv41DraftUser> dsv41_draft_dump_users(const Dsv41DraftDump &dump, uint32_t count,
                                                   const std::vector<uint32_t> &homes,
                                                   const std::vector<uint32_t> &takes = {},
                                                   const std::vector<bool> &made = {}) {
    constexpr uint32_t stages = TT_DSV41_DRAFT_STAGES, window = TT_DSV41_WINDOW;
    const uint32_t top = dump.top, first = dump.first;
    if (top + 1u - first != count + window || (!made.empty() && made.size() != count)) {
        throw std::runtime_error("dsv41 draft: a dump read for " + std::to_string(top + 1u - first - window) +
                                 " users' rings is asked " + std::to_string(count) + " users', or " +
                                 std::to_string(made.size()) + " users are named for them");
    }
    if (!homes.empty() && homes.size() != count) {
        throw std::runtime_error("dsv41 draft: " + std::to_string(homes.size()) + " homes for " +
                                 std::to_string(count) + " users' rings");
    }
    if (!takes.empty() && (takes.size() != count || *std::max_element(takes.begin(), takes.end()) >= count)) {
        throw std::runtime_error("dsv41 draft: " + std::to_string(takes.size()) + " dump users taken for " +
                                 std::to_string(count) + " users' rings, or one past them");
    }
    std::vector<Dsv41DraftUser> users(count);
    std::vector<uint32_t> from(count);
    size_t makes = 0;
    for (uint32_t n = 0; n < count; ++n) {
        from[n] = top - (takes.empty() ? n : takes[n]);
        users[n] = {homes.empty() ? from[n] : homes[n], uint32_t(dump.tokens[from[n]]),
                    std::vector<std::vector<uint8_t>>(stages)};
        if (made.empty() || made[n]) {
            users[n].rings.assign(stages, std::vector<uint8_t>(TT_DSV41_WINDOW_BYTES));
            ++makes;
        }
    }
    // An entry is a dump position's kv at the position the user holds it for. A window position's entries a
    // thread's turn, each in its own slot's bytes: a relay's one user's rings go over the host's cores as a lay's
    // every user's do.
    constexpr size_t position_threads = 16;
    const size_t threads = std::min<size_t>(makes * position_threads, std::thread::hardware_concurrency());
    host_threads(std::max<size_t>(1u, threads), size_t(count) * window, [&](size_t i) {
        const size_t n = i / window;
        const uint32_t back = window - uint32_t(i % window), position = users[n].position;
        if (users[n].rings[0].empty() || back > position) {
            return;
        }
        for (uint32_t stage = 0; stage < stages; ++stage) {
            const std::vector<uint8_t> entry =
                dsv41_ring_entry_expected(&dump.kv[from[n] - back - first][stage * TT_DSV41_HEAD_DIM],
                                          dump.kv_norm[stage].data(), position - back);
            dsv41_window_put(users[n].rings[stage], (position - back) % TT_DSV41_WINDOW_SLOTS, entry);
        }
    });
    return users;
}

// The dump a looped launch's lays make their fresh users' rings from (dsv41_steps_draft_load_setup), read at the
// first and kept while the load's files and the users' count stand: a served line's relay reads no dump again.
struct Dsv41StepsDraftDump {
    std::string shares, path;
    uint32_t count;
    Dsv41DraftDump dump;
};
static std::optional<Dsv41StepsDraftDump> dsv41_steps_draft_dump;
static const Dsv41DraftDump &dsv41_steps_draft_dump_of(const std::string &shares, const std::string &path,
                                                       uint32_t count) {
    const std::optional<Dsv41StepsDraftDump> &held = dsv41_steps_draft_dump;
    if (!held || held->shares != shares || held->path != path || held->count != count) {
        dsv41_steps_draft_dump =
            Dsv41StepsDraftDump{shares, path, count, dsv41_draft_dump(shares, SafetensorsSet(path.c_str()), count)};
    }
    return dsv41_steps_draft_dump->dump;
}

// The state's user's first rings from its own means (the step bench's --rings-state; [stage] a window's bytes):
// `file` holds `main_hidden`, the reference's means of the TT_DSV41_WINDOW positions before the state's
// ([position][stage TT_DSV41_DIM], the draft dump's prefill.main_hidden's rows), and `tokens`, those positions' and
// then the state's own, which must be the state's (`state`: its positions' tokens, then its step's). Each position's
// entries as a verify's writer makes them (dsv41_draft_ring_entries on the ring weights `w`), in its slot.
std::vector<std::vector<uint8_t>> dsv41_state_rings(const Dsv41DraftRingWeights &w, const SafetensorsSet &file,
                                                    const std::vector<uint32_t> &state) {
    constexpr uint32_t stages = TT_DSV41_DRAFT_STAGES, window = TT_DSV41_WINDOW, means_values = stages * TT_DSV41_DIM;
    if (state.size() <= window) {
        throw std::runtime_error("dsv41 draft: --rings-state: the state has " + std::to_string(state.size()) +
                                 " tokens, under a ring's " + std::to_string(window) + " positions and its step's");
    }
    const uint32_t position = uint32_t(state.size() - 1u), first = position - window;
    const std::vector<float> means = dsv41_row_bf16(file, "main_hidden", {window, means_values});
    const std::vector<int32_t> tokens = dsv41_row_as<int32_t>(dsv41_row_read(file, "tokens", st_i32, {window + 1u}));
    for (uint32_t i = 0; i <= window; ++i) {
        if (uint32_t(tokens[i]) != state[first + i]) {
            throw std::runtime_error("dsv41 draft: --rings-state: the file's token " + std::to_string(i) + " is " +
                                     std::to_string(tokens[i]) + ", the state's at position " +
                                     std::to_string(first + i) + " is " + std::to_string(state[first + i]) +
                                     ": not this state's " + std::to_string(window) + " positions before " +
                                     std::to_string(position));
        }
    }
    std::vector<std::vector<uint8_t>> rings(stages, std::vector<uint8_t>(TT_DSV41_WINDOW_BYTES));
    std::vector<std::vector<std::vector<uint8_t>>> entries(window);
    host_parallel(window, [&](size_t i) {
        entries[i] = dsv41_draft_ring_entries(w, &means[i * means_values], first + uint32_t(i));
    });
    for (uint32_t at = 0; at < window * stages; ++at) {
        dsv41_window_put(rings[at % stages], (first + at / stages) % TT_DSV41_WINDOW_SLOTS,
                         entries[at / stages][at % stages]);
    }
    return rings;
}

// tt-lab dsv41-state STATE_DIR --drafter MEANS --shares SHARES --out OUT_DIR: the state under STATE_DIR with the
// drafter's rings of its own means (`means`, dsv41_state_rings' file, on the share files' ring weights), written in
// its own bytes under `out`: a state that brings its user's first drafter rings to a table or through the hand-off.
void dsv41_state_drafter(const std::string &directory, const std::string &means, const std::string &shares,
                         const std::string &out) {
    Dsv41UserState state = dsv41_read_state(directory);
    state.drafter = dsv41_state_rings(dsv41_draft_ring_weights(shares), SafetensorsSet(means.c_str()), state.tokens);
    dsv41_write_state(out, state);
    std::printf("dsv41 state: the state under %s (%zu tokens) with the drafter's %zu rings of its own means, %s, in "
                "its own bytes under %s\n",
                directory.c_str(), state.tokens.size(), state.drafter.size(), means.c_str(), out.c_str());
}

// A user's block through the row function: each stage's pass (dsv41_draft_stage on its ring), and after each the
// end a launch to that stage's end runs, under the drafter's norm; the last stage's first `logits_rows` rows with
// their logits. A pair's stream is one such user of its two slots' `rows` rows, its block the first `shown` of them.
// With `idle` the user is an idle chip's: its stages' rows take no expert (dsv41_draft_stage).
struct Dsv41DraftUserExpected {
    std::vector<Dsv41DraftStageOut> stages;
    std::vector<std::vector<Dsv41MarchEnd>> ends;
};

Dsv41DraftUserExpected dsv41_draft_user_expected(const std::string &shares, const Dsv41DraftWeights &w,
                                                 const Dsv41DraftUser &user, uint32_t rows, uint32_t shown,
                                                 uint32_t logits_rows, bool idle) {
    Dsv41DraftUserExpected expected;
    Dsv41DraftBlock block = dsv41_draft_start(shares, user.position, user.anchor, rows);
    block.shown = shown;
    for (uint32_t stage = 0; stage < TT_DSV41_DRAFT_STAGES; ++stage) {
        expected.stages.push_back(dsv41_draft_stage(w.stages[stage], user.rings[stage], block, nullptr, idle));
        block = expected.stages.back().block;
        const uint32_t logits = stage + 1u == TT_DSV41_DRAFT_STAGES ? logits_rows : 0u;
        expected.ends.emplace_back();
        for (uint32_t r = 0; r < rows; ++r) {
            float scale;
            expected.ends.back().push_back(
                r < logits ? dsv41_march_end(w.end, block.streams[r], block.pre[r].data())
                           : dsv41_march_end_x(w.end.norm, block.streams[r], block.pre[r].data(), scale));
        }
    }
    return expected;
}

// The routes the owners made last in a launch, by global row: of its last pass with an FFN.
std::vector<TtDsv41Route> dsv41_read_routes(TtSimApi &api, const Dsv41Step &step, uint32_t users) {
    const uint32_t owner_rows = users / TT_DSV41_CHIP_OWNERS;
    std::vector<TtDsv41Route> routes(step.chips.size() * users);
    host_parallel(step.chips.size(), [&](size_t chip) {
        for (uint32_t o = 0; o < TT_DSV41_CHIP_OWNERS; ++o) {
            read_tile_bytes(api, chip, step.chips[chip].owners[o], TT_DSV41_OWNER_ROUTES_ADDR,
                            &routes[chip * users + o * owner_rows], owner_rows * sizeof(TtDsv41Route));
        }
    });
    return routes;
}

std::string dsv41_route_text(const TtDsv41Route &route) {
    std::string text;
    for (uint32_t k = 0; k < TT_DSV41_DRAFT_TOP_K; ++k) {
        char rank[48];
        std::snprintf(rank, sizeof(rank), "%s%u (%.6f)", k ? ", " : "", route.expert[k], double(route.weight[k]));
        text += rank;
    }
    return text;
}

// Throws at the first checked row whose route of `stage` on the device (`got`, dsv41_read_routes) is not the row
// function's (`want`, a checked stream each): its experts in rank order and their weights' bits. Returns the rows
// compared.
size_t dsv41_check_draft_routes(const std::vector<TtDsv41Route> &got, const std::vector<Dsv41DraftUserExpected> &want,
                                const std::vector<uint32_t> &checked, uint32_t users, uint32_t stage) {
    const uint32_t stream_rows = dsv41_bench_stream_rows();
    for (size_t i = 0; i < checked.size(); ++i) {
        const uint32_t g = checked[i], row = g % users % dsv41_user_rows;
        const TtDsv41Route &ours = got[g], &theirs = want[i / stream_rows].stages[stage].routes[i % stream_rows];
        const bool same = std::equal(ours.expert, ours.expert + TT_DSV41_DRAFT_TOP_K, theirs.expert) &&
                          std::memcmp(ours.weight, theirs.weight, TT_DSV41_DRAFT_TOP_K * sizeof(float)) == 0;
        if (!same) {
            throw std::runtime_error(
                "dsv41 draft: stage " + std::to_string(stage) + "'s route of chip " + std::to_string(g / users) +
                "'s user " + std::to_string(g % users / dsv41_user_rows) + "'s row " + std::to_string(row) +
                " is the experts " + dsv41_route_text(ours) + " on the device, " + dsv41_route_text(theirs) +
                " by the row function" + (dsv41_draft_same_route(ours, theirs) ? " (the same experts)" : ""));
        }
    }
    return checked.size();
}

// The device's routes of `stage` (by global row, dsv41_read_routes): its fullest expert, and its experts with no row.
void dsv41_draft_stage_routes_line(uint32_t stage, const std::vector<TtDsv41Route> &routes) {
    const uint32_t rows = uint32_t(routes.size());
    std::array<uint32_t, TT_DSV41_DRAFT_EXPERTS> taken{};
    for (uint32_t at = 0; at < rows * TT_DSV41_DRAFT_TOP_K; ++at) {
        taken.at(routes[at / TT_DSV41_DRAFT_TOP_K].expert[at % TT_DSV41_DRAFT_TOP_K]) += 1u;
    }
    const auto fullest = std::max_element(taken.begin(), taken.end());
    std::printf("dsv41 draft: stage %u's routes on the device, %u rows: the fullest expert %u with %u rows "
                "(%.1f%%), %zu of its %u experts with none\n",
                stage, rows, uint32_t(fullest - taken.begin()), *fullest, 100.0 * *fullest / rows,
                size_t(std::count(taken.begin(), taken.end(), 0u)), TT_DSV41_DRAFT_EXPERTS);
}

// The device's routes of a launch's stages ([stage][global row], dsv41_read_routes after the launch to each stage's
// end): each stage's fullest expert, then what they ask of the expert stage as a draft bench's picks do
// (dsv41_draft_picks_line), beside the synthetic bench's skewed picks.
void dsv41_draft_routes_report(const std::vector<std::vector<TtDsv41Route>> &routes, uint32_t rows) {
    for (uint32_t stage = 0; stage < routes.size(); ++stage) {
        dsv41_draft_stage_routes_line(stage, routes[stage]);
    }
    dsv41_draft_picks_line("device's own routes'", dsv41_draft_picks(rows, [&](uint32_t stage, uint32_t g, uint32_t k) {
                               return routes[stage][g].expert[k];
                           }));
}

// The launch's last stage's rows of the dump's step 0's user through the host's head against the reference's draft
// logits before the Markov head's bias, of the dump at `path`: a line a row. `device`, of a launch with the head: the
// rows' tokens at the user's column owners after the Markov head's turns, its drafts (a greedy user's: its
// biased logits' argmax), a row a turn run, a column beside them, then beside the dump's drafts.
void dsv41_draft_logits_report(const char *name, const std::string &path, const std::vector<Dsv41MarchEnd> &ends,
                               const std::vector<TtDsv41Sample> &device) {
    const SafetensorsSet dump(path.c_str());
    const SafetensorsTensor *drafts = dump.find("S0.drafts");
    if (!drafts || drafts->rank != 1 || drafts->shape[0] < ends.size()) {
        throw std::runtime_error("dsv41 draft: " + path + " holds no draft pass 0 of " + std::to_string(ends.size()) +
                                 " rows");
    }
    const uint64_t n = drafts->shape[0];
    const std::vector<float> theirs = dsv41_row_record(dump, "S0.head.logits", {n, dsv41_dram_vocab});
    // Every row of a block attends its block's rows: a block of fewer rows than the reference's is another block.
    const char *block = ends.size() == n ? "the reference's block"
                                         : "NOT the reference's block: the launch's has fewer rows, and a row's KL "
                                           "holds the missing rows' cost with the formats'";
    std::printf("dsv41 draft: user 0's %zu rows, the device's end rows (the row function's, bit for bit) through the "
                "host's head, against the %s reference's block of %" PRIu64 " rows (%s), logits before the Markov "
                "bias; %s\n%-6s %8s %8s %10s %10s %12s%s\n",
                ends.size(), name, n, path.c_str(), block, "row", "token", "its own", "p", "its p", "KL nats",
                device.empty() ? "" : "   the device's draft (the row's token after its turn's Markov bias)");
    for (size_t r = 0; r < ends.size(); ++r) {
        const Dsv41MarchToken token =
            dsv41_march_token(std::vector<float>(theirs.begin() + long(r * dsv41_dram_vocab),
                                                 theirs.begin() + long((r + 1u) * dsv41_dram_vocab)),
                              ends[r].logits);
        std::printf("%-6zu %8u %8u %10.4f %10.4f %12.6f", r, token.ours, token.theirs, token.p_ours, token.p_theirs,
                    token.kl);
        if (r < device.size()) {
            std::printf(" %8u", device[r].token);
        }
        std::printf("\n");
    }
    if (device.empty()) {
        return;
    }
    const std::vector<int32_t> reference = dsv41_row_as<int32_t>(dsv41_row_read(dump, "S0.drafts", st_i32, {n}));
    std::string ours, theirs_text;
    size_t same = 0;
    for (size_t r = 0; r < device.size(); ++r) {
        ours += (r ? ", " : "") + std::to_string(device[r].token);
        theirs_text += (r ? ", " : "") + std::to_string(reference[r]);
        same += int64_t(device[r].token) == reference[r];
    }
    std::printf("dsv41 draft: user 0's drafts at its column owners are %s; the %s reference's S0.drafts are %s: %zu "
                "of %zu the reference's\n",
                ours.c_str(), name, theirs_text.c_str(), same, device.size());
}

// What a draft launch on a load is asked (the step bench's --draft-dump): `users` rows a chip on the load of the
// share files under `shares` at the places saved at `places`, its users from the reference's dump at `dump`
// (dsv41_draft_dump_users), every `compare_every`-th chip's against the row function; `device_dump`, when given, the
// same passes' dump in the device's formats, for a second logits line. `other_gate`: the negative control, the row
// function on each stage's gate of the next stage. `head` (--head): the whole launch goes on to the load's head.
struct Dsv41DraftLoadAsk {
    size_t chips;
    uint32_t users, flight, boost, pace, stagger, compare_every;
    std::string shares, places, dump, device_dump;
    bool other_gate;
    Dsv41HeadOptions head;
};

// The users and the row function's blocks of them, made before the Galaxy is opened: user 0's with every row's
// logits, and under the head every checked user's, a row a turn. `markov`: the turns' tables.
struct Dsv41DraftLoadPlan {
    std::vector<Dsv41DraftUser> users;
    std::vector<uint32_t> checked;
    std::vector<Dsv41DraftUserExpected> expected;
    size_t stride;
    Dsv41DraftMarkov markov;
};

Dsv41DraftLoadPlan dsv41_draft_load_plan(const Dsv41DraftLoadAsk &ask) {
    if (dsv41_bench_pairs()) {
        throw std::runtime_error("dsv41 draft: a draft launch on a load plans a user of " +
                                 std::to_string(dsv41_user_rows) +
                                 " rows a block: under the pairs a load's draft "
                                 "step runs in a looped launch alone (--steps-draft)");
    }
    const auto begin = std::chrono::steady_clock::now();
    const uint32_t chip_users = ask.users / dsv41_user_rows;
    Dsv41DraftLoadPlan plan;
    plan.stride = ask.compare_every ? ask.compare_every : std::max<size_t>(1u, ask.chips * ask.users / 128u);
    const uint32_t dump_users = uint32_t(ask.chips) * chip_users;
    plan.users = dsv41_draft_dump_users(dsv41_draft_dump(ask.shares, SafetensorsSet(ask.dump.c_str()), dump_users),
                                        dump_users, {});
    plan.checked = dsv41_checked_rows(ask.chips, ask.users, plan.stride);
    const double laid = seconds_since(begin, std::chrono::steady_clock::now());
    const Dsv41DraftWeights w = dsv41_draft_check_weights(ask.shares, ask.other_gate);
    for (size_t i = 0; i < plan.checked.size(); i += dsv41_user_rows) {
        const uint32_t g = plan.checked[i], n = g / ask.users * chip_users + g % ask.users / dsv41_user_rows;
        const uint32_t logits_rows = n == 0u || ask.head.on ? dsv41_user_rows : 0u;
        plan.expected.push_back(dsv41_draft_user_expected(ask.shares, w, plan.users[n], dsv41_user_rows,
                                                          dsv41_user_rows, logits_rows, false));
    }
    plan.markov = w.markov;
    std::printf("dsv41 draft: %zu users from %s, user n at position %u - n on its anchor and the rings of the %u "
                "positions before it (%.1f s); the row function's blocks of %zu of them, every %zu-th chip's, %u "
                "rows a block%s (%.1f s)\n",
                plan.users.size(), ask.dump.c_str(), plan.users.front().position, TT_DSV41_WINDOW, laid,
                plan.expected.size(), plan.stride, dsv41_user_rows,
                ask.other_gate ? ", each stage's gate the next stage's (the negative control)" : "",
                seconds_since(begin, std::chrono::steady_clock::now()) - laid);
    return plan;
}

// The draft bench of a load's users `laid` (Dsv41DraftBench; the chips' users in turn, `chip_users` a chip): each
// one's position word and its rings, which lie past its layers' windows, where a verify of the model's passes leaves
// them.
Dsv41DraftBench dsv41_draft_users_bench(const std::vector<Dsv41DraftUser> &laid, size_t chips, uint32_t chip_users) {
    constexpr uint32_t stages = TT_DSV41_DRAFT_STAGES;
    Dsv41DraftBench bench{dsv41_dram_layers + 1u,
                          std::vector<std::vector<uint8_t>>(chips * TT_DSV41_MAX_CHIP_USERS * stages),
                          std::vector<uint32_t>(chips * TT_DSV41_MAX_CHIP_USERS)};
    for (size_t at = 0; at < laid.size() * stages; ++at) {
        const size_t n = at / stages, chip = n / chip_users;
        const uint32_t user = uint32_t(n % chip_users), stage = uint32_t(at % stages);
        bench.positions[chip * TT_DSV41_MAX_CHIP_USERS + user] = laid[n].position;
        bench.rings[dsv41_draft_ring(chip, user, stage)] = laid[n].rings[stage];
    }
    return bench;
}

// `bench`, a load's users' draft bench made anew (dsv41_draft_users_bench), with the entries of the users `fresh`
// (dsv41_fresh_at) does not name taken from the draft bench in hand: a relay that leaves a user standing keeps its
// position word and its rings as its verifies left them. Returns those users' count; throws where one stands and no
// lay made a bench.
static size_t dsv41_draft_bench_keep(Dsv41DraftBench &bench, const std::vector<bool> &fresh, size_t chips,
                                     uint32_t chip_users) {
    constexpr uint32_t stages = TT_DSV41_DRAFT_STAGES;
    size_t standing = 0;
    for (size_t at = 0; at < chips * chip_users * stages; ++at) {
        const size_t user = dsv41_fresh_at(at / stages / chip_users, uint32_t(at / stages % chip_users));
        if (fresh[user]) {
            continue;
        }
        if (!dsv41_steps_draft || !dsv41_steps_draft->proxies.draft) {
            throw std::runtime_error("dsv41 step: --steps-draft on a load's slots: a relay leaves a user standing on "
                                     "its rings and no lay before it made the draft bench that holds them");
        }
        const Dsv41DraftBench &held = *dsv41_steps_draft->proxies.draft;
        bench.positions[user] = held.positions.at(user);
        bench.rings[user * stages + at % stages] = held.rings.at(user * stages + at % stages);
        standing += at % stages == 0u;
    }
    return standing;
}

// The rings chip `chip` holds (the draft bench's; dsv41_ring_users) where a draft step reads them, past each user's
// layers' windows (dsv41_ring_window): those of the users `fresh` names (dsv41_fresh_at). A user it does not name
// keeps the device's own.
void dsv41_write_draft_rings(TtSimApi &api, size_t chip, uint32_t users, const std::vector<bool> &fresh) {
    for (const auto &[home, user] : dsv41_ring_users(chip, users)) {
        if (!fresh[dsv41_fresh_at(home, user)]) {
            continue;
        }
        const TtDsv41RowEntry e = dsv41_row_entry(home, user * dsv41_user_rows, 0u);
        for (uint32_t stage = 0; stage < TT_DSV41_DRAFT_STAGES; ++stage) {
            const std::vector<uint8_t> &ring = dsv41_bench_draft->rings.at(dsv41_draft_ring(home, user, stage));
            write_tile_bytes(api, chip, e.window_coord, dsv41_ring_window(e.window_addr, e.layers, stage), ring.data(),
                             ring.size());
        }
    }
}

// The launch's users where it reads them on chip `chip`: its rows' entries on every channel, its block's users'
// position words and the plain tiles' line (the RoPE rows are the load's table's own), and each user's rings
// (dsv41_write_draft_rings).
void dsv41_write_draft_users(TtSimApi &api, const Dsv41Step &step, size_t chip, uint32_t users) {
    std::vector<uint8_t> written;
    dsv41_write_row_entries(api, chip, users, 0u, written, [](uint32_t, const TtDsv41RowEntry &) {});
    dsv41_write_schedule_words(api, step, chip, users, dsv41_schedule_positions(step, chip, users));
    dsv41_write_draft_rings(api, chip, users, dsv41_fresh_users(step.chips.size(), true));
}

// The row function's side of a launch to `stage`'s end for dsv41_compare_end, by checked row: the streams its last
// pass's FFN site starts with and leaves, and x out under the drafter's norm.
struct Dsv41DraftEndExpected {
    std::vector<float> before, summed;
    Dsv41EndExpected end;
};

Dsv41DraftEndExpected dsv41_draft_end_expected(const Dsv41DraftLoadPlan &plan, uint32_t stage) {
    constexpr size_t stream_values = TT_DSV41_MHC_STREAMS * TT_DSV41_DIM;
    const size_t rows = plan.checked.size(), stream_rows = dsv41_bench_stream_rows();
    Dsv41DraftEndExpected e{std::vector<float>(rows * stream_values),
                            std::vector<float>(rows * stream_values),
                            {std::vector<uint8_t>(rows * TT_DSV41_ROW_BYTES),
                             std::vector<float>(rows * TT_DSV41_BLOCK_CHIPS),
                             {},
                             {},
                             true}};
    for (size_t i = 0; i < rows; ++i) {
        const Dsv41DraftUserExpected &user = plan.expected[i / stream_rows];
        const size_t r = i % stream_rows;
        const Dsv41MarchEnd &end = user.ends[stage][r];
        std::copy_n(user.stages[stage].attended[r].begin(), stream_values, e.before.begin() + long(i * stream_values));
        std::copy_n(user.stages[stage].block.streams[r].begin(), stream_values,
                    e.summed.begin() + long(i * stream_values));
        std::copy(end.row.begin(), end.row.end(), e.end.rows.begin() + long(i * TT_DSV41_ROW_BYTES));
        std::copy(end.squares.begin(), end.squares.end(), e.end.squares.begin() + long(i * TT_DSV41_BLOCK_CHIPS));
    }
    return e;
}

using Dsv41BlockRow = std::pair<uint32_t, uint32_t>;

// The Markov turns of a draft launch's head for the head's compare (Dsv41HeadTurn), over the row function's
// pieces on the tables `markov`: a row's turn's x (dsv41_draft_markov_x on the embed row of the token before its
// draft, a staged id's the pad's as the device reads it, dsv41_markov_token) and the part's proxy of a vocabulary tile
// on an x (dsv41_logits_part_proxy, as dsv41_draft_markov_sums runs it). `before` names each checked row's turn's
// token.
Dsv41HeadTurn dsv41_draft_head_turn(const Dsv41DraftMarkov &markov,
                                    std::function<uint32_t(uint32_t block, uint32_t row)> before) {
    return {std::move(before),
            [embed = markov.embed](uint32_t token, float scale) {
                return dsv41_draft_markov_x(embed(dsv41_markov_token(token)), scale);
            },
            [head = markov.head](uint32_t tile, const std::vector<uint16_t> &x) {
                const std::vector<uint16_t> weights = head(tile);
                return dsv41_logits_part_proxy(
                    dsv41_dram_markov_chunks,
                    [&](uint32_t c, uint32_t r, uint32_t k) { return weights[(c * 16u + r) * 16u + k]; },
                    [&](uint32_t c, uint32_t i) { return x[c * 16u + i]; });
            }};
}

// The synthetic bench's Markov tables (the step bench's --draft with --head on synthetic weights): markov.embed's row
// of a token and markov.head's vocabulary tile ([K chunk][vocabulary row][k]), a mix's values of both signs.
Dsv41DraftMarkov dsv41_draft_synthetic_markov() {
    const auto value = [](uint32_t row, uint32_t k, uint32_t salt, float unit) {
        return fp32_to_bf16(float(int32_t(dsv41_head_mix(row, k, salt) % 255u) - 127) * unit);
    };
    return {[value](uint32_t token) {
                std::vector<uint16_t> row(dsv41_dram_markov_rank);
                for (uint32_t k = 0; k < row.size(); ++k) {
                    row[k] = value(token, k, 10u, 1.0f / 64.0f);
                }
                return row;
            },
            [value](uint32_t tile) {
                std::vector<uint16_t> weights(dsv41_dram_markov_rank * TT_MVMUL_TILE_DIM);
                for (uint32_t i = 0; i < weights.size(); ++i) {
                    weights[i] =
                        value(tile * TT_MVMUL_TILE_DIM + i / 16u % 16u, i / 256u * 16u + i % 16u, 11u, 1.0f / 2048.0f);
                }
                return weights;
            }};
}

// The synthetic Markov set where a draft launch's head reads it, written by the host before the bench's draft
// launches: every member's share of markov.head as the load lays one (dsv41_markov_set_bytes at
// dsv41_dram_markov_head_section) and, on every chip, the whole of markov.embed by token (a channel's rows one run,
// dsv41_dram_markov_embed_addr): a later turn reads the row of a token the device drafted. Returns the bytes written.
size_t dsv41_draft_synthetic_markov_fill(TtSimApi &api, const Dsv41Step &step) {
    constexpr uint32_t channels = dsv41_dram_channels, row_values = dsv41_dram_markov_rank;
    const Dsv41DraftMarkov markov = dsv41_draft_synthetic_markov();
    std::vector<std::vector<uint16_t>> embed(channels);
    host_parallel(channels, [&](size_t channel) {
        for (uint32_t token = uint32_t(channel); token < dsv41_dram_vocab; token += channels) {
            const std::vector<uint16_t> row = markov.embed(token);
            embed[channel].insert(embed[channel].end(), row.begin(), row.end());
        }
    });
    std::atomic<size_t> written = 0;
    host_parallel(step.chips.size(), [&](size_t chip) {
        const uint32_t tile = step.places[chip] % TT_DSV41_BLOCK_CHIPS * dsv41_dram_head_tiles;
        for (const TtDsv41HeadMember &m : dsv41_head_shares(step.chips[chip].plan, dsv41_bench_head)) {
            const uint32_t banks = dsv41_logits_banks(m.tiles);
            const std::vector<uint8_t> bytes =
                m.tiles ? dsv41_markov_set_bytes(m, tile, markov.head) : std::vector<uint8_t>{};
            for (uint32_t bank = 0; m.tiles != 0u && bank < banks; ++bank) {
                const Dsv41DramHeadSection at = dsv41_dram_markov_head_section(m, bank);
                write_tile_bytes(api, chip, dram_endpoint(at.channel, at.endpoint).coord, at.addr,
                                 bytes.data() + bank * (bytes.size() / banks), bytes.size() / banks);
            }
            written += bytes.size();
        }
        for (uint32_t channel = 0; channel < channels; ++channel) {
            static_assert(row_values * 2u == dsv41_dram_markov_embed_row_bytes);
            write_tile_bytes(api, chip, dram_endpoint(channel, 0u).coord,
                             uint32_t(dsv41_dram_markov_embed_addr(channel)), embed[channel].data(),
                             embed[channel].size() * 2u);
            written += embed[channel].size() * 2u;
        }
    });
    return written;
}

// The turns of a synthetic draft launch for its head's compare (dsv41_draft_head_turn on the synthetic tables). A
// row's turn's token is its user's line's token of that row as the launch left the line at its block's place 0: the
// anchor, then the device's own draft of the row before. The lines' compare (dsv41_check_draft_lines) holds the
// anchor to the bench's and each draft to the token its row's column owners hold, the proxy's merge of the members'
// bests, so the chain is the proxy's from the anchor on.
Dsv41HeadTurn dsv41_draft_synthetic_turn(TtSimApi &api, const Dsv41Step &step, uint32_t users) {
    const uint32_t user_rows = dsv41_shape(users).user_rows, held = dsv41_column_rows(dsv41_shape(users)) / user_rows;
    const size_t blocks = step.chips.size() / TT_DSV41_BLOCK_CHIPS;
    const auto tokens = std::make_shared<std::vector<std::vector<uint32_t>>>(blocks);
    host_parallel(blocks, [&](size_t block) {
        const size_t zero = step.block_chips[block * TT_DSV41_BLOCK_CHIPS];
        std::vector<TtDsv41UserLine> lines(TT_DSV41_CHIP_OWNERS * held);
        for (uint32_t o = 0; o < TT_DSV41_CHIP_OWNERS; ++o) {
            read_tile_bytes(api, zero, step.chips[zero].owners[o], dsv41_owner_user_line(0u), &lines[o * held],
                            held * sizeof(TtDsv41UserLine));
        }
        for (uint32_t row = 0; row < lines.size() * user_rows; ++row) {
            (*tokens)[block].push_back(lines[row / user_rows].token[row % user_rows]);
        }
    });
    return dsv41_draft_head_turn(dsv41_draft_synthetic_markov(),
                                 [tokens](uint32_t block, uint32_t row) { return tokens->at(block).at(row); });
}

// The turns of a draft launch on a load at its checked streams by the row function (dsv41_draft_turns on the user's
// anchor and its end's rows under the bench's sampling states of them): each stream's first row's place in its block
// and its turns, a turn a row of the rows its accept runs over (dsv41_bench_accept_rows). A user whose request forces
// tokens past its anchor's has the turns after them on its line's (dsv41_draft_forced_turns).
struct Dsv41DraftLoadTurns {
    std::map<Dsv41BlockRow, size_t> users;
    std::vector<std::vector<Dsv41DraftTurn>> turns;

    // The turn of block `block`'s row `row`, a checked stream's. A pair's slot B's rows past the accept's have none
    // and no turn runs on them: the last one's stands for theirs.
    const Dsv41DraftTurn &at(uint32_t block, uint32_t row) const {
        const uint32_t stream_row = row % dsv41_bench_stream_rows();
        const std::vector<Dsv41DraftTurn> &of = turns[users.at({block, row - stream_row})];
        return of[std::min<size_t>(stream_row, of.size() - 1u)];
    }
};

Dsv41DraftLoadTurns dsv41_draft_load_turns(const Dsv41DraftLoadPlan &plan, const Dsv41Step &step, uint32_t users) {
    const Dsv41Shape shape = dsv41_shape(users);
    const uint32_t stream_rows = dsv41_bench_stream_rows();
    Dsv41DraftLoadTurns t;
    for (size_t i = 0; i < plan.checked.size(); i += stream_rows) {
        const uint32_t g = plan.checked[i], chip = g / users, chip_user = g % users / dsv41_user_rows;
        const uint32_t block = step.places[chip] / TT_DSV41_BLOCK_CHIPS,
                       place = step.places[chip] % TT_DSV41_BLOCK_CHIPS;
        const uint32_t anchor = plan.users[chip * (users / dsv41_user_rows) + chip_user].anchor;
        const uint32_t block_user = dsv41_chip_block_user(shape, place, chip_user);
        const TtDsv41HeadUser user = dsv41_head_user(step.block_chips, users, block, block_user);
        const uint32_t forced = dsv41_bench_user_request(step.block_chips, users, block, block_user).forced;
        TtDsv41UserLine line = dsv41_bench_user_line(step.block_chips, users, block, block_user, chip, 0u);
        line.token[0] = anchor;
        // A pair's rows' tokens are its two users' lines'.
        const std::optional<TtDsv41UserLine> second =
            dsv41_bench_pairs()
                ? std::optional(dsv41_bench_user_line(step.block_chips, users, block, block_user + 1u, chip, 0u))
                : std::nullopt;
        const std::array<uint32_t, TT_DSV41_PAIR_ROWS> tokens =
            dsv41_stream_tokens(line, second ? &*second : nullptr, dsv41_bench_accept_rows());
        t.users[{block, dsv41_chip_block_row(shape, place, g % users)}] = t.turns.size();
        const std::span<const Dsv41MarchEnd> ends = plan.expected[i / stream_rows].ends.back();
        t.turns.push_back(
            dsv41_draft_forced_turns(plan.markov, ends.first(dsv41_bench_accept_rows()), tokens.data(), forced, user));
    }
    return t;
}

// The head's compare of a draft launch on a load with its turns. The last turn's x and every row's kept
// logits after the turns at every member, the bests, the merges and every user's line (dsv41_check_draft_head) against
// the turns' proxy (dsv41_draft_head_turn) on the row function's chain: a checked row's turn's token is
// dsv41_draft_turns', and its kept logits after its own turn's add alone must be that turn's themselves. Then each
// checked user's drafts, its rows' tokens at their column owners, against the turns' bests, value and token. Prints
// what the zero x's sums are.
Dsv41DraftHead dsv41_check_draft_load_head(TtSimApi &api, const Dsv41Step &step, uint32_t users, uint32_t passes,
                                           const Dsv41DraftLoadPlan &plan, const Dsv41EndExpected &end) {
    const auto begin = std::chrono::steady_clock::now();
    const Dsv41DraftLoadTurns turns = dsv41_draft_load_turns(plan, step, users);
    const double chained = seconds_since(begin, std::chrono::steady_clock::now());
    Dsv41HeadTurn turn = dsv41_draft_head_turn(
        plan.markov, [&turns](uint32_t block, uint32_t row) { return turns.at(block, row).before; });
    turn.own = [&turns](uint32_t block, uint32_t row, uint32_t tile, const std::array<uint32_t, 16> &kept) {
        if (!std::equal(kept.begin(), kept.end(), turns.at(block, row).kept.begin() + long(tile * TT_MVMUL_TILE_DIM))) {
            throw std::runtime_error("dsv41 draft: the Markov part's proxy on the head's proxy's logits of block " +
                                     std::to_string(block) + "'s row " + std::to_string(row) +
                                     " is not dsv41_draft_turns' kept logits at vocabulary tile " +
                                     std::to_string(tile));
        }
    };
    Dsv41DraftHead head = dsv41_check_draft_head(api, step, users, passes, plan.stride, end, dsv41_bench_head, turn);
    const uint32_t turns_run = dsv41_turns_run(dsv41_bench_pairs());
    for (const auto &[first, i] : turns.users) {
        for (uint32_t r = 0; r < turns_run; ++r) {
            const TtDsv41Sample &got = head.rows.at(first.first).at(first.second + r), &want = turns.turns[i][r].best;
            if (got.token == want.token && got.value == want.value) {
                continue;
            }
            char text[240];
            std::snprintf(text, sizeof(text),
                          "dsv41 draft: turn %u's draft of block %u's row %u (after token %u) at its column owners is "
                          "token %u at %08x, dsv41_draft_turns has %u at %08x",
                          r, first.first, first.second + r, turns.turns[i][r].before, got.token, got.value, want.token,
                          want.value);
            throw std::runtime_error(text);
        }
    }
    const std::vector<uint32_t> zero =
        dsv41_draft_markov_sums(plan.markov, std::vector<uint16_t>(dsv41_dram_markov_rank));
    std::printf(
        "dsv41 draft: the turns on the device (D3b, D3c): the row function's chain's first %u turns at each "
        "of the %zu checked users (%.1f s; a block row past them has no turn: its draft goes into no line); the "
        "members' kept logits of those rows after each row's own turn are "
        "dsv41_draft_turns' and the %u drafts of each at their column owners its bests, value and token, row "
        "0's turn on the anchor and row t's on row t - 1's draft; with the lines' compare each checked "
        "user's line holds dsv41_draft_turns' first %u drafts past its anchor; the part runs on every row "
        "every turn, a row on a zero x in the others' turns, whose sums by the part's proxy are +0 at %zu of "
        "%zu tokens and -0 at %zu, added to the rows' kept logits in the compare as on the device\n",
        turns_run, turns.turns.size(), chained, turns_run, turns_run, size_t(std::count(zero.begin(), zero.end(), 0u)),
        zero.size(), size_t(std::count(zero.begin(), zero.end(), 0x80000000u)));
    return head;
}

// What the compare of a draft launch's passes on a load covered (dsv41_draft_load_compare): the rows whose routes,
// the values and the rings' bytes that match, and the row function's end, which the head's compare goes on from.
struct Dsv41DraftLoadCompared {
    size_t routed, values, stood;
    Dsv41EndExpected end;
};

// A draft launch on a load to `stage`'s end, or a looped launch's draft step (the last stage's), against the row
// function at the plan's checked users, bit for bit: every checked row's route of that stage as its owner made it
// (`routes`, dsv41_read_routes after the launch), then its streams, FFN mix, places' sums of squares and x out
// (dsv41_compare_end), and every chip's rings as the draft bench holds them.
Dsv41DraftLoadCompared dsv41_draft_load_compare(TtSimApi &api, const Dsv41Step &step, uint32_t users,
                                                const std::string &shares, const Dsv41DraftLoadPlan &plan,
                                                uint32_t stage, const std::vector<TtDsv41Route> &routes) {
    const size_t routed = dsv41_check_draft_routes(routes, plan.expected, plan.checked, users, stage);
    Dsv41DraftEndExpected want = dsv41_draft_end_expected(plan, stage);
    const size_t values =
        dsv41_compare_end(api, step, users, plan.stride, dsv41_share_sites(shares, dsv41_dram_layers + stage),
                          want.before, want.summed, want.end);
    const size_t stood = dsv41_check_rings_stand(api, step, users, dsv41_bench_draft->rings);
    return {routed, values, stood, std::move(want.end)};
}

// The draft launches on a load: a launch to each stage's end (a start, the stages' passes so far, the end under the
// drafter's norm), every row dispatched by its own route. Each is compared with the row function at the checked
// users: the route of every row, then its streams, FFN mix, places' sums of squares and x out, bit for bit
// (dsv41_compare_end), and every chip's rings must stand. Then the whole launch's times by its summers' stamps, the
// device's routes' skew, and user 0's rows against the reference's logits. With the head (ask.head) the whole
// launch goes on to the load's head as a step's end does and to the Markov head's turns, compared with the
// proxy's head on the row function's end rows and the row function's turns to each row's draft at its column owners
// and every user's line with its drafts and the next step's nonce (dsv41_check_draft_load_head); no accept. The host
// lays the users (their rings, anchors and position words) before the first launch and reads after each; the bench's
// globals are the draft's from here on.
void dsv41_draft_load_bench(TtSimApi &api, const EthPorts &ports, const EthGrid &grid, const Dsv41DraftLoadAsk &ask,
                            const Dsv41DraftLoadPlan &plan) {
    constexpr uint32_t stages = TT_DSV41_DRAFT_STAGES;
    const size_t chips = ask.chips;
    const uint32_t users = ask.users, chip_users = users / dsv41_user_rows;
    dsv41_bench_slot = dsv41_draft_first_slot;
    dsv41_bench_slot_sites = true;
    dsv41_bench_step_ends = TT_DSV41_STEP_START;
    dsv41_bench_routes = true;
    dsv41_bench_head = ask.head;
    dsv41_bench_head_tiles = [shares = ask.shares](uint32_t tile) { return dsv41_share_head_tile(shares, tile); };
    dsv41_picks = Dsv41Picks{};
    dsv41_set_schedule(0u, 0u, 1u);
    std::fill(std::begin(dsv41_engram_passes), std::end(dsv41_engram_passes), TT_DSV41_ENGRAM_NO_PASS);
    dsv41_step_shape_runs(users);
    dsv41_bench_draft = dsv41_draft_users_bench(plan.users, chips, chip_users);
    dsv41_bench_tokens.assign(chips * users, TT_DSV41_DRAFT_NOISE_TOKEN);
    for (size_t n = 0; n < plan.users.size(); ++n) {
        dsv41_bench_tokens[n / chip_users * users + n % chip_users * dsv41_user_rows] = plan.users[n].anchor;
    }
    const Dsv41Step step = plan_dsv41_step(api, ports, grid, chips);
    if (!dsv41_require_loaded(api, step, users, ask.shares, ask.places)) {
        throw std::runtime_error("dsv41 draft: the load holds no drafter: a draft launch reads its stages and the "
                                 "rings its ring matrices make (dsv41-load --device --reload ... --drafter)");
    }
    const auto begin = std::chrono::steady_clock::now();
    host_parallel(chips, [&](size_t chip) { dsv41_write_draft_users(api, step, chip, users); });
    // Under a start on a load the summers gather the tokens' rows from the load's embedding: no row is the host's.
    const std::vector<uint16_t> x(chips * users * TT_DSV41_DIM);
    Dsv41MoeLaunch launch{0u,          ask.flight, ask.boost, dsv41_pass_cycles(ask.pace, step.chips[0].mhz),
                          ask.stagger, false,      false,     Dsv41Landing::owners};
    launch.slots = true;
    launch.end = true;
    launch.draft = true;
    std::vector<std::vector<TtDsv41Route>> routes;
    Dsv41DraftHead head;
    for (uint32_t stage = 0; stage < stages; ++stage) {
        launch.passes = stage + 2u;
        launch.head = ask.head.on && stage + 1u == stages;
        dsv41_bench_layers = launch.passes;
        run_dsv41_step(api, step, ports, x, {}, users, launch);
        routes.push_back(dsv41_read_routes(api, step, users));
        const Dsv41DraftLoadCompared c =
            dsv41_draft_load_compare(api, step, users, ask.shares, plan, stage, routes.back());
        std::printf("dsv41 draft: a draft launch on the load to stage %u's end, %u passes from slot %u at %zu users "
                    "of %u rows, the stages' strips, sections, tables and routers the load's: %zu rows' routes of "
                    "stage %u (experts and weights) and %zu values of their streams, FFN mixes, places' sums of "
                    "squares and x out match the row function on %zu chips; every chip's rings stand (%zu bytes)\n",
                    stage, launch.passes, dsv41_draft_first_slot, chips * chip_users, dsv41_user_rows, c.routed, stage,
                    c.values, (chips + plan.stride - 1u) / plan.stride, c.stood);
        if (launch.head) {
            head = dsv41_check_draft_load_head(api, step, users, launch.passes, plan, c.end);
            std::printf("dsv41 draft: that launch went on to the load's head (the release's BF16 set) and the Markov "
                        "head's %u turns (the load's markov.head and markov.embed, a turn's rows by the tokens in "
                        "the users' lines): %zu values of its x at the router tiles and members, the members' logits "
                        "and bests, the merges, each row's token at its column owners and the users' lines match the "
                        "proxy's head on the row function's end rows with the row function's turns\n",
                        TT_DSV41_MARKOV_TURNS_RUN, head.values);
        }
    }
    dsv41_draft_times_line(api, step, users, launch.passes, "its route, on the load");
    dsv41_draft_routes_report(routes, uint32_t(chips) * users);
    std::vector<Dsv41MarchEnd> ends = plan.expected.front().ends.back();
    // User 0 is chip 0's first: its rows' tokens at its column owner, its block's rows from its place's first.
    std::vector<TtDsv41Sample> tokens;
    const uint32_t block = step.places[0] / TT_DSV41_BLOCK_CHIPS, place = step.places[0] % TT_DSV41_BLOCK_CHIPS;
    for (uint32_t r = 0; ask.head.on && r < TT_DSV41_MARKOV_TURNS_RUN; ++r) {
        tokens.push_back(head.rows.at(block).at(dsv41_chip_block_row(dsv41_shape(users), place, r)));
    }
    if (ask.head.on) {
        const TtDsv41HeadUser user =
            dsv41_head_user(step.block_chips, users, block, dsv41_chip_block_user(dsv41_shape(users), place, 0u));
        std::printf("dsv41 draft: user 0's rows' tokens at its column owners are the device's drafts at the bench's "
                    "temperature %g for it (0: its biased logits' argmax)\n",
                    double(std::bit_cast<float>(user.temperature)));
    }
    dsv41_draft_logits_report("as-shipped", ask.dump, ends, tokens);
    if (!ask.device_dump.empty()) {
        dsv41_draft_logits_report("device-format", ask.device_dump, ends, tokens);
    }
    std::printf("dsv41 draft: the host's time for the users' rings, lines and words, the launches and compares "
                "%.1f s\n",
                seconds_since(begin, std::chrono::steady_clock::now()));
    dsv41_bench_tokens.clear();
}

// A looped launch's draft step's plan on a load (Dsv41DraftLoadPlan), under the draft kind's globals: the chain's
// users as their lines hold them, each at its line's position on its anchor and the rings the host laid, and the row
// function's blocks of every `stride`-th chip's streams, a user's rows or a pair's two slots' (its block slot A's
// rows and slot B's first, on slot A's line and rings), the rows its accept runs over with their logits (the head's
// compare takes each one's turns).
Dsv41DraftLoadPlan dsv41_steps_draft_plan(const std::string &shares, const Dsv41DraftWeights &w, size_t chips,
                                          uint32_t users, size_t stride) {
    const Dsv41TokenChain &chain = dsv41_bench_token_chain;
    Dsv41DraftLoadPlan plan{{}, dsv41_checked_rows(chips, users, stride), {}, stride, w.markov};
    for (size_t at = 0; at < chain.lines.size(); ++at) {
        const auto rings = dsv41_bench_draft->rings.begin() +
                           ptrdiff_t(dsv41_draft_ring(at / chain.chip_users, uint32_t(at % chain.chip_users), 0u));
        plan.users.push_back({chain.lines[at].position, chain.lines[at].token[0],
                              std::vector<std::vector<uint8_t>>(rings, rings + TT_DSV41_DRAFT_STAGES)});
    }
    const uint32_t stream_rows = dsv41_bench_stream_rows();
    for (size_t i = 0; i < plan.checked.size(); i += stream_rows) {
        const uint32_t g = plan.checked[i];
        const Dsv41DraftUser &user = plan.users[g / users * chain.chip_users + g % users / dsv41_user_rows];
        plan.expected.push_back(dsv41_draft_user_expected(shares, w, user, stream_rows,
                                                          dsv41_draft_block_rows(dsv41_bench_pairs(), dsv41_user_rows),
                                                          dsv41_bench_accept_rows(), dsv41_idle_chip(g / users)));
    }
    return plan;
}

// The step bench's --rings on a load's slots, before its launches: the ring matrices and the stages' kv_norm rows a
// verify's ring rows go through are the load's, read by the device where the load left them and by the proxies from
// the share files. Nothing of them is written. The load's mark must say the drafter, whose set they are.
void dsv41_step_rings_load_setup(TtSimApi &api, const Dsv41Step &step, uint32_t users, const std::string &shares,
                                 const std::string &places) {
    if (!dsv41_require_loaded(api, step, users, shares, places)) {
        throw std::runtime_error("dsv41 step: --rings on a load's slots: the load holds no drafter, whose ring "
                                 "matrices a verify's ring rows are made by (dsv41-load --device --reload ... "
                                 "--drafter)");
    }
    dsv41_bench_ring_weights = dsv41_draft_ring_weights(shares);
}

static Dsv41RelayDraft dsv41_prepare_relay_draft(size_t chips, uint32_t chip_users,
                                                  const Dsv41StepsDraftLoad &load, const std::vector<bool> &fresh, bool overlap) {
    std::vector<uint32_t> homes(chips * chip_users);
    std::vector<bool> made(homes.size());
    for (size_t n = 0; n < homes.size(); ++n) {
        homes[n] = dsv41_user_context(n / chip_users, uint32_t(n % chip_users));
        made[n] = fresh[dsv41_fresh_at(n / chip_users, uint32_t(n % chip_users))];
    }
    // Reuse the existing parallel window builder. A follower takes
    // its leader's ring below. Imported rings also replace the dump.
    std::vector<bool> generate = made;
    for (size_t n = 0; overlap && n < homes.size(); ++n) {
        if (!made[n]) continue;
        const size_t chip = n / chip_users;
        const uint32_t user = uint32_t(n % chip_users);
        const auto *state = dsv41_state_of(chip, user);
        if (user != dsv41_window_user(chip, user) || (state && !state->user.drafter.empty())) {
            generate[n] = false;
        }
    }
    std::vector<Dsv41DraftUser> laid =
        dsv41_draft_dump_users(dsv41_steps_draft_dump_of(load.shares, load.dump, uint32_t(homes.size())),
                               uint32_t(homes.size()), homes, dsv41_draft_takes(chips, chip_users), generate);
    if (!load.rings_state.empty()) {
        laid.front().rings = dsv41_state_rings(dsv41_ring_weights(), SafetensorsSet(load.rings_state.c_str()),
                                               dsv41_bench_state->user.tokens);
    }
    size_t brought = 0;
    for (size_t n = 0; n < laid.size(); ++n) {
        const Dsv41BenchState *state = dsv41_state_of(n / chip_users, uint32_t(n % chip_users));
        if (made[n] && state && !state->user.drafter.empty()) {
            laid[n].rings = state->user.drafter;
            ++brought;
        }
    }
    // A run's users share its first's windows, and so its rings (dsv41_write_ring_windows).
    for (size_t n = 0; n < laid.size(); ++n) {
        const size_t first = n - n % chip_users + dsv41_window_user(n / chip_users, uint32_t(n % chip_users));
        if (first != n) {
            laid[n].rings = laid[first].rings;
        }
    }
    Dsv41DraftBench bench = dsv41_draft_users_bench(laid, chips, chip_users);
    const size_t standing = dsv41_draft_bench_keep(bench, fresh, chips, chip_users);
    return {std::move(bench), standing, brought};
}

// The step bench's --steps-draft on a load's slots, before the check launch
// `launch` of a looped launch of verifies and draft steps in turn: the draft's side, and what the launch's draft steps
// go by (dsv41_steps_draft; Dsv41ChainDraft). The load holds the stages' layers, tables and routers and the Markov set
// (its mark must say the drafter): nothing of them is written. Host-laid here, never written again in the launch and
// so stale from its first commit (their producer is the verify's ring rows' writer): every user's rings, the
// reference's dump's means re-homed at the user's own position (dsv41_draft_dump_users, the homes the launch's
// contexts), past its layers' windows. Then one launch of the draft step alone, uncompared, for the pieces it puts on
// the links (a report: the tags wrap): it leaves its drafts and a step word in the users' lines,
// which every launch's load lays again. A draft step's compare is the single draft launch's against the row function
// (dsv41_draft_load_compare, dsv41_check_draft_load_head), on a plan of the chain's users at the positions and
// anchors their lines hold (dsv41_steps_draft_plan). With --rings the rings laid here are the launch's
// first only: the check launch and every verify write their rows' entries, the draft bench's rings follow them
// (check_dsv41_step_rings) and a draft step is held to the rings as the verify before it left them; the state's
// user's first rings are then its own means' where --rings-state gives them (dsv41_state_rings), and a table's
// state's user's the rings its state brings (Dsv41UserState's drafter). Without
// `lone_launch` (a served lay's relay, whose launch is free) the rings are laid and no launch is run: the pieces are
// none. `fresh` (dsv41_fresh_at) names the users whose rings are made and laid: a relay that leaves a user standing
// keeps its rings, the device's and the draft bench's in hand (dsv41_draft_bench_keep). The dump is read once a line
// (dsv41_steps_draft_dump_of).
Dsv41ChainDraft dsv41_steps_draft_load_setup(TtSimApi &api, const Dsv41Step &step, const EthPorts &ports,
                                             uint32_t users, const Dsv41MoeLaunch &launch, size_t stride,
                                             const Dsv41StepsDraftLoad &load, bool lone_launch,
                                             const std::vector<bool> &fresh, Dsv41RelayDraft *prepared) {
    constexpr uint32_t stages = TT_DSV41_DRAFT_STAGES;
    const size_t chips = step.chips.size();
    const uint32_t chip_users = users / dsv41_user_rows;
    const auto begin = std::chrono::steady_clock::now();
    // A relay that leaves a user standing is on the load its lay asked the drafter of.
    const bool whole = std::find(fresh.begin(), fresh.end(), false) == fresh.end();
    if (whole && !dsv41_require_loaded(api, step, users, load.shares, load.places)) {
        throw std::runtime_error("dsv41 step: --steps-draft on a load's slots: the load holds no drafter, whose "
                                 "stages a draft step reads (dsv41-load --device --reload ... --drafter)");
    }
    const auto asked = std::chrono::steady_clock::now();
    if (prepared && prepared->verify) {
        const auto reference = dsv41_prepare_relay_draft(chips, chip_users, load, fresh, false);
        if (reference.standing != prepared->standing || reference.brought != prepared->brought ||
            reference.bench.layers != prepared->bench.layers || reference.bench.positions != prepared->bench.positions || reference.bench.rings != prepared->bench.rings) {
            throw std::runtime_error("dsv41: overlapped draft differs from serial");
        }
        std::printf("draft_overlap verified\n");
    }
    Dsv41RelayDraft ready = prepared ? std::move(*prepared) : dsv41_prepare_relay_draft(chips, chip_users, load, fresh, false);
    auto &bench = ready.bench;
    const size_t standing = ready.standing, brought = ready.brought;
    const bool verified = dsv41_bench_rings;
    const auto made_at = std::chrono::steady_clock::now();
    dsv41_steps_draft = Dsv41StepsDraft{dsv41_draft_kind_bench(), {{}, std::move(bench)}};
    const Dsv41StepKind kind = dsv41_draft_kind(launch);
    Dsv41ChainDraft out;
    const auto benched = std::chrono::steady_clock::now();
    {
        const Dsv41KindScope scope(kind.bench);
        const auto write = [&](size_t chip) { dsv41_write_draft_rings(api, chip, users, fresh); };
        if (prepared) dsv41_on_standing(chips, write);
        else host_parallel(chips, write);
        // Under a start on a load the summers gather the tokens' rows from the load's embedding: no row is the host's.
        if (lone_launch) {
            run_dsv41_step(api, step, ports, std::vector<uint16_t>(chips * users * TT_DSV41_DIM), {}, users,
                           kind.launch, &out.pieces);
        }
    }
    const std::string own = load.rings_state.empty() ? std::string("")
                                                     : "; chip 0's first user's (the state's) from its own means of " +
                                                           load.rings_state + " at its own positions";
    std::printf("dsv41 step: --steps-draft's side on the load, host-laid (%.3f s: the load asked %.3f, the rings made "
                "%.3f, the bench's %.3f): %zu users' %u rings, the means of "
                "%s re-homed at each user's own position, past its %u layers' windows%s, %zu states' users' the "
                "rings their states bring, %s; no layer, table, router or Markov byte (the load's); %s: %s\n",
                seconds_since(begin, std::chrono::steady_clock::now()), seconds_since(begin, asked),
                seconds_since(asked, made_at), seconds_since(made_at, benched), chips * chip_users - standing, stages,
                load.dump.c_str(), dsv41_dram_layers + 1u, own.c_str(), brought,
                verified ? "the launch's first rings: the check launch and every verify write their rows' entries"
                         : "never written again in the launch",
                lone_launch ? "one launch of the draft step alone, uncompared, whose drafts and step words in the "
                              "users' lines every launch's load lays over, put on the links"
                            : "no launch of the draft step alone, a relay's",
                lone_launch ? dsv41_link_pieces_line(step, out.pieces).c_str() : "no piece");
    // The check's weights are read where the compare runs: a relay's lays run none.
    out.compare = [&api, &step, users, stride, shares = load.shares, passes = kind.launch.passes, verified] {
        const Dsv41DraftWeights w = dsv41_draft_check_weights(shares, false);
        const auto planning = std::chrono::steady_clock::now();
        const Dsv41DraftLoadPlan plan = dsv41_steps_draft_plan(shares, w, step.chips.size(), users, stride);
        const double planned = seconds_since(planning, std::chrono::steady_clock::now());
        const std::vector<TtDsv41Route> routes = dsv41_read_routes(api, step, users);
        const Dsv41DraftLoadCompared c = dsv41_draft_load_compare(api, step, users, shares, plan, stages - 1u, routes);
        Dsv41DraftHead head = dsv41_check_draft_load_head(api, step, users, passes, plan, c.end);
        std::printf("dsv41 step: the looped launch's draft step on the load, %u passes from slot %u on the rings %s, "
                    "the stages' strips, sections, tables and routers the load's: %zu rows' routes of "
                    "stage %u (experts and weights) and %zu values of their streams, FFN mixes, places' sums of "
                    "squares and x out match the row function on %zu chips at the positions and anchors its users' "
                    "lines hold; every chip's rings stand (%zu bytes); with the load's head and the Markov head's "
                    "turns %zu values and the users' lines; the row function's blocks of %zu users on the host "
                    "%.1f s\n",
                    passes, dsv41_draft_first_slot, verified ? "as the verify before it left them" : "the host laid",
                    c.routed, stages - 1u, c.values, (step.chips.size() + stride - 1u) / stride, c.stood, head.values,
                    plan.expected.size(), planned);
        dsv41_draft_stage_routes_line(stages - 1u, routes);
        dsv41_draft_times_line(api, step, users, passes, "its route, a looped launch's draft step on the load");
        head.values += c.routed + c.values + c.stood;
        return head;
    };
    return out;
}

// The loop's chain with a drafter, on the host: verify, draft,
// verify, draft, verify proxies of one block's users. The backbone's and the stages' passes are planted, there being
// no share files here: a verify row's token is the token after its own in the planted walk
// (dsv41_draft_planted_next), and a draft step's end rows are drawn (dsv41_draft_planted_ends). The chain, the accept
// and the turns are the loop's compare's own: the lines the chain keeps (dsv41_token_chain_begin,
// dsv41_token_chain_move), the commit rule and the line's move (dsv41_accept_commit, dsv41_accept_line) and a drafter
// over dsv41_draft_turns on the planted Markov tables (dsv41_draft_line_tokens), whose greedy chain is the walk. One
// draft of a draft step is bent to another token for most users: the verify after it must accept the drafts before
// the bent one and no more, its commit ending on its own token for the bent draft's position, the next anchor. A user
// with no room in its ring commits nothing and is drafted. Then the same walk through a chain without a drafter, the
// form a looped launch's compare runs: a token a user a step, every row its anchor's. Then forced rows
// (dsv41_token_chain_force): one user takes a text off the walk as its next tokens, two more than its rows, a stop
// token among them: its first verify commits a row's forced token for each row whatever the walk gives it, the draft
// step lets the two forced tokens left stand and drafts the row past them from the last, and its second verify
// commits those two, then its own tokens from the boundary, that draft accepted.
void dsv41_step_draft_chain_test() {
    constexpr uint32_t user_rows = TT_DSV41_STEP_USER_ROWS, users = user_rows, drafts = TT_DSV41_MARKOV_TURNS_RUN,
                       verifies = 3;
    static_assert(drafts + 1u == user_rows);
    Dsv41Step step = dsv41_nominal_step();
    step.chips.resize(TT_DSV41_BLOCK_CHIPS);
    const auto next = dsv41_draft_planted_next;
    const auto fail = [](const std::string &what) {
        throw std::runtime_error("dsv41 step test: the chain with a drafter: " + what);
    };
    // The launch's rows: every user's hold its anchor, as an accept leaves a line.
    std::vector<uint32_t> tokens(step.chips.size() * users);
    std::vector<uint16_t> x(tokens.size() * TT_DSV41_DIM);
    for (size_t g = 0; g < tokens.size(); ++g) {
        tokens[g] = 1009u + 977u * uint32_t(g / user_rows);
        const std::vector<uint16_t> row = dsv41_token_embedding_row(tokens[g]);
        std::copy(row.begin(), row.end(), x.begin() + ptrdiff_t(g * TT_DSV41_DIM));
    }
    const Dsv41TokenChain &chain = dsv41_bench_token_chain;
    // A verify of the chain's users: each row's token the one after its own, the row's as the proxy's rows have it
    // (dsv41_bench_tokens), and each user's accept on its line.
    const auto verify = [&] {
        Dsv41Accepts accepts{std::vector<TtDsv41UserLine>(chain.lines.size()),
                             std::vector<std::vector<uint32_t>>(chain.lines.size()),
                             std::vector<TtDsv41UserRequest>(chain.lines.size())};
        for (size_t i = 0; i < chain.lines.size(); ++i) {
            const Dsv41UserHome home = dsv41_block_user_home(step, users, i);
            const uint32_t block = uint32_t(i / chain.block_users), user = uint32_t(i % chain.block_users);
            const TtDsv41UserLine before = dsv41_bench_user_line(step.block_chips, users, block, user, home.chip, 0u);
            TtDsv41Sample rows[TT_DSV41_MAX_USER_ROWS];
            for (uint32_t j = 0; j < user_rows; ++j) {
                rows[j] = {0u, next(dsv41_bench_tokens[home.chip * users + home.chip_row + j])};
            }
            const Dsv41Accepted made =
                dsv41_accept_commit(before, dsv41_bench_user_request(step.block_chips, users, block, user),
                                    dsv41_bench_user_ring(step.block_chips, users, block, user), user_rows, rows);
            accepts.lines[i] = made.line;
            accepts.requests[i] = made.request;
            accepts.tokens[i].assign(made.commit.token, made.commit.token + dsv41_commit_count(made.commit.n));
        }
        return accepts;
    };
    // The chain's rows are its lines': each row's token and x, and each user's position.
    const auto check_rows = [&](const char *when) {
        for (size_t g = 0; g < tokens.size(); ++g) {
            const size_t at = g / users * chain.chip_users + g % users / user_rows;
            const TtDsv41UserLine &line = chain.lines[at];
            const std::vector<uint16_t> row = dsv41_token_embedding_row(line.token[g % user_rows]);
            if (dsv41_bench_tokens[g] != line.token[g % user_rows] ||
                !std::equal(row.begin(), row.end(), chain.x.begin() + ptrdiff_t(g * TT_DSV41_DIM)) ||
                dsv41_row_position(g / users, uint32_t(g % users)) != line.position + g % user_rows) {
                fail("row " + std::to_string(g) + " " + when + " is not its line's: token " +
                     std::to_string(dsv41_bench_tokens[g]) + " at position " +
                     std::to_string(dsv41_row_position(g / users, uint32_t(g % users))) + ", its line " +
                     dsv41_user_line_text(line));
            }
        }
    };
    // `count` tokens of the walk after `token`.
    const auto walk = [&](uint32_t token, uint32_t count) {
        std::vector<uint32_t> after;
        for (uint32_t k = 0; k < count; ++k) {
            after.push_back(token = next(token));
        }
        return after;
    };

    // Draft step d bends the chain's user `at`'s draft `bent`(d, at), none at `drafts`.
    const auto bent = [](uint32_t d, size_t at) { return uint32_t(at + d) % user_rows; };
    const Dsv41DraftMarkov markov = dsv41_draft_planted_markov();
    uint32_t draft_step = 0;
    const Dsv41ChainDrafter drafter = [&](size_t at, const TtDsv41UserLine &line) {
        std::vector<uint32_t> made = dsv41_draft_line_tokens(
            markov, dsv41_draft_planted_ends(drafts, 31u * uint32_t(at) + line.position), line, 0u);
        for (uint32_t k = 0; k < made.size(); ++k) {
            made[k] = k == bent(draft_step, at) ? (made[k] + 1u) % dsv41_dram_vocab : made[k];
        }
        return made;
    };
    // The users' request lines: each runs to a limit past the test's verifies, but two whose turn ends inside verify
    // 1, short of where their drafts run on: one on a stop token, the second token of its walk (that verify's row 0),
    // one at its limit, its third position (its row 1). `ends`: the token of a user's walk that ends its turn.
    const auto home_row = [&](size_t i) {
        const Dsv41UserHome home = dsv41_block_user_home(step, users, i);
        return home.chip * users + home.chip_row;
    };
    const auto runs = [&](uint32_t run, size_t but) {
        size_t i = 0;
        while (i == but || dsv41_bench_stalled(0u, uint32_t(i)) || bent(1u, home_row(i) / user_rows) < run) {
            ++i;
        }
        return i;
    };
    const size_t stop_user = runs(1u, SIZE_MAX), limit_user = runs(2u, stop_user);
    const auto ends = [&](size_t i) { return i == stop_user ? 2u : i == limit_user ? 3u : 0u; };
    std::vector<TtDsv41UserRequest> running(tokens.size() / user_rows);
    for (size_t i = 0; i < running.size(); ++i) {
        running[i] =
            dsv41_request_running(dsv41_head_row_position(step.block_chips, users, 0u, uint32_t(i) * user_rows) + 64u);
    }
    dsv41_bench_requests = running;
    dsv41_bench_requests[stop_user].stop[1] = walk(tokens[home_row(stop_user)], ends(stop_user)).back();
    dsv41_bench_requests[limit_user].limit -= 64u - ends(limit_user);
    dsv41_bench_tokens = tokens;
    dsv41_token_chain_begin(step, users, x, drafter);
    std::vector<size_t> by_length(user_rows);
    size_t stalled = 0, rejected = 0, cut = 0, ended = 0;
    for (uint32_t v = 0; v < verifies; ++v) {
        const std::vector<TtDsv41UserLine> before = chain.lines;
        const Dsv41Accepts accepts = verify();
        for (size_t i = 0; i < accepts.lines.size(); ++i) {
            const size_t at = chain.block_at[i];
            const TtDsv41UserLine &was = before[at], &now = accepts.lines[i];
            const uint32_t done = uint32_t(chain.committed[at].size());
            const uint32_t reason = i == stop_user ? TT_DSV41_FINISH_STOP : TT_DSV41_FINISH_LIMIT;
            // A user whose turn has ended commits nothing: its line stands, the draft step's drafts in it.
            if (ends(i) && done == ends(i)) {
                if (!accepts.tokens[i].empty() || std::memcmp(&now, &was, sizeof(now)) != 0 ||
                    accepts.requests[i].state != reason) {
                    fail("verify " + std::to_string(v) + " of the user at " + std::to_string(at) +
                         ", whose turn had ended, commits " + std::to_string(accepts.tokens[i].size()) +
                         " tokens and leaves " + dsv41_user_line_text(now) + " and the request line " +
                         dsv41_request_text(accepts.requests[i]) + "; its line was " + dsv41_user_line_text(was));
                }
                ++ended;
                continue;
            }
            if (accepts.tokens[i].empty()) {
                ++stalled;
                continue;
            }
            // Verify 0 follows no draft step; a later one accepts the drafts before the bent one, to the token that
            // ends the user's turn.
            const uint32_t run = v ? bent(v, at) : 0u;
            const bool last = ends(i) && done + run + 1u >= ends(i);
            const uint32_t n = last ? ends(i) - done - 1u : run;
            const std::vector<uint32_t> want = walk(was.token[0], n + 1u);
            if (accepts.tokens[i] != want || now.n != n || now.position != was.position + n + 1u ||
                std::count(now.token, now.token + user_rows, want.back()) != ptrdiff_t(user_rows) ||
                accepts.requests[i].state != (last ? reason : 0u)) {
                fail("verify " + std::to_string(v) + " of the user at " + std::to_string(at) + " commits " +
                     dsv41_tokens_text(accepts.tokens[i].data(), accepts.tokens[i].size()) + " and leaves " +
                     dsv41_user_line_text(now) + " and the request line " + dsv41_request_text(accepts.requests[i]) +
                     "; the walk's " + dsv41_tokens_text(want.data(), want.size()) + " from its line " +
                     dsv41_user_line_text(was) + (last ? ", its turn's end" : ""));
            }
            ++by_length[n];
            rejected += v && !last && n < drafts ? 1u : 0u;
            cut += last && n < run ? 1u : 0u;
        }
        if (v + 1u == verifies) {
            break;
        }
        ++draft_step;
        dsv41_token_chain_move(step, users, accepts, nullptr);
        dsv41_token_chain_draft(users, nullptr);
        for (size_t at = 0; at < chain.lines.size(); ++at) {
            std::vector<uint32_t> want = walk(chain.lines[at].token[0], drafts);
            for (uint32_t k = 0; k < drafts; ++k) {
                want[k] = k == bent(draft_step, at) ? (want[k] + 1u) % dsv41_dram_vocab : want[k];
            }
            if (!std::equal(want.begin(), want.end(), chain.lines[at].token + 1)) {
                fail("draft step " + std::to_string(draft_step) + " leaves the user at " + std::to_string(at) + " " +
                     dsv41_user_line_text(chain.lines[at]) + "; its drafts are " +
                     dsv41_tokens_text(want.data(), want.size()));
            }
        }
        check_rows("after a draft step");
    }
    if (stalled == 0u || std::count(by_length.begin(), by_length.end(), 0u) != 0 || cut != 2u || ended != 2u) {
        fail("its verifies did not meet every accept length, a user with no room, and the two users' turns' ends, "
             "each short of its drafts' run and with a verify after it (" +
             std::to_string(cut) + " cut, " + std::to_string(ended) + " verifies of a user whose turn had ended)");
    }

    // Without a drafter: verify after verify, a user's rows its anchor's, every user running on.
    dsv41_bench_token_chain = {};
    dsv41_bench_requests = running;
    dsv41_bench_tokens = tokens;
    dsv41_token_chain_begin(step, users, x, Dsv41ChainDrafter{});
    const std::vector<TtDsv41UserLine> launched = chain.lines;
    for (uint32_t v = 0; v < verifies; ++v) {
        dsv41_token_chain_move(step, users, verify(), nullptr);
        for (size_t at = 0; at < chain.lines.size(); ++at) {
            const bool room = dsv41_ring_room(launched[at].position, user_rows, launched[at].read);
            const std::vector<uint32_t> committed = walk(launched[at].token[0], room ? v + 1u : 0u);
            TtDsv41UserLine want = launched[at];
            if (room) {
                std::fill_n(want.token, user_rows, committed.back());
                want.position += v + 1u;
            }
            for (uint32_t k = 0; room && k < TT_DSV41_LINE_HISTORY; ++k) {
                want.history[k] = k < v    ? committed[v - 1u - k]
                                  : k == v ? launched[at].token[0]
                                           : launched[at].history[k - v - 1u];
            }
            if (std::memcmp(&chain.lines[at], &want, sizeof(want)) != 0 || chain.committed[at] != committed) {
                fail("without a drafter, verify " + std::to_string(v) + " leaves the user at " + std::to_string(at) +
                     " " + dsv41_user_line_text(chain.lines[at]) + " after " +
                     std::to_string(chain.committed[at].size()) + " commits; a token of the walk a step is " +
                     dsv41_user_line_text(want));
            }
        }
        check_rows("after a verify without a drafter");
    }

    // Forced rows, with a drafter that bends nothing.
    constexpr uint32_t count = user_rows + 2u;
    dsv41_bench_token_chain = {};
    dsv41_bench_requests = running;
    dsv41_bench_tokens = tokens;
    dsv41_token_chain_begin(step, users, x, [&](size_t at, const TtDsv41UserLine &line) {
        return dsv41_draft_line_tokens(markov, dsv41_draft_planted_ends(drafts, 31u * uint32_t(at) + line.position),
                                       line, chain.requests[at].forced);
    });
    const size_t forced_user = runs(0u, SIZE_MAX), forced_at = chain.block_at[forced_user];
    const uint32_t forced_from = chain.lines[forced_at].position;
    Dsv41BenchState state;
    state.chip = uint32_t(forced_at / chain.chip_users);
    state.chip_user = uint32_t(forced_at % chain.chip_users);
    state.user.tokens.assign(forced_from + 1u, 0u);
    for (uint32_t k = 0; k < count; ++k) {
        state.text.push_back(70001u + 131u * k);
    }
    const std::vector<uint32_t> &text = state.text;
    Dsv41BenchState *const state_before = dsv41_bench_state;
    dsv41_bench_state = &state;
    dsv41_token_chain_force(users, count, nullptr);
    dsv41_bench_state = state_before;
    dsv41_bench_token_chain.requests[forced_at].stop[0] = text[1];
    dsv41_bench_token_chain.requests[forced_at].stop[1] = text[user_rows];
    const auto forced_line = [&](const char *when, const TtDsv41UserLine &line, uint32_t position,
                                 const std::vector<uint32_t> &want) {
        if (line.position != position || !std::equal(want.begin(), want.end(), line.token) ||
            chain.requests[forced_at].forced != forced_from + count) {
            fail(std::string("forced rows: ") + when + " the forced user's line is " + dsv41_user_line_text(line) +
                 "; at position " + std::to_string(position) + " its tokens are " +
                 dsv41_tokens_text(want.data(), want.size()));
        }
    };
    forced_line("laid,", chain.lines[forced_at], forced_from,
                {tokens[home_row(forced_user)], text[0], text[1], text[2]});
    check_rows("after its forced tokens are laid");
    const std::vector<uint32_t> sampled = walk(text[count - 1u], user_rows + drafts);
    for (uint32_t v = 0; v < 2u; ++v) {
        const std::vector<TtDsv41UserLine> before = chain.lines;
        const Dsv41Accepts accepts = verify();
        for (size_t i = 0; i < accepts.lines.size(); ++i) {
            // Every other user is on its walk: a token in the first verify, then its drafts' run.
            const std::vector<uint32_t> walked = walk(before[chain.block_at[i]].token[0], v ? user_rows : 1u);
            const std::vector<uint32_t> want =
                i != forced_user ? walked
                : v == 0u        ? std::vector<uint32_t>(text.begin(), text.begin() + user_rows)
                                 : std::vector<uint32_t>{text[user_rows], text[user_rows + 1u], sampled[0], sampled[1]};
            if (accepts.requests[i].state != 0u || (!accepts.tokens[i].empty() && accepts.tokens[i] != want) ||
                (accepts.tokens[i].empty() && (i == forced_user || !dsv41_bench_stalled(0u, uint32_t(i))))) {
                fail("forced rows: verify " + std::to_string(v) + " of block user " + std::to_string(i) + " commits " +
                     dsv41_tokens_text(accepts.tokens[i].data(), accepts.tokens[i].size()) + " (state " +
                     std::to_string(accepts.requests[i].state) + "); its tokens are " +
                     dsv41_tokens_text(want.data(), want.size()));
            }
        }
        dsv41_token_chain_move(step, users, accepts, nullptr);
        forced_line("after a verify", chain.lines[forced_at], forced_from + (v + 1u) * user_rows,
                    v == 0u ? std::vector<uint32_t>{text[user_rows - 1u], text[user_rows], text[user_rows + 1u],
                                                    text[user_rows - 1u]}
                            : std::vector<uint32_t>(user_rows, sampled[1]));
        check_rows("after a verify with forced rows");
        dsv41_token_chain_draft(users, nullptr);
        forced_line("after a draft step", chain.lines[forced_at], forced_from + (v + 1u) * user_rows,
                    v == 0u
                        ? std::vector<uint32_t>{text[user_rows - 1u], text[user_rows], text[user_rows + 1u], sampled[0]}
                        : std::vector<uint32_t>{sampled[1], sampled[2], sampled[3], sampled[4]});
        check_rows("after a draft step with forced rows");
    }
    dsv41_bench_tokens.clear();
    dsv41_bench_requests.clear();
    dsv41_bench_token_chain = {};
    std::printf("dsv41 step test: the loop's chain with a drafter, %zu users of %u rows on a planted walk, %u "
                "verifies with a draft step between them: the users by accept length 0 to %u: %zu, %zu, %zu, %zu; %zu "
                "bent drafts each rejected at its row with the drafts before it accepted and the verify's token of "
                "its position the next anchor; a user with no room committed nothing and was drafted; a user's turn "
                "ended on a stop token and another's at its limit, each short of its accepted drafts, the token "
                "committed and the next verify committing nothing; without a drafter the same walk is a token a "
                "user a verify, every row its anchor's\n",
                launched.size(), user_rows, verifies, user_rows - 1u, by_length[0], by_length[1], by_length[2],
                by_length[3], rejected);
    std::printf("dsv41 step test: forced rows in the loop's chain: a user forced %u tokens off the walk, a stop token "
                "among them, committed %u of them in its first verify whatever its rows' tokens' walk gave, kept the "
                "%u left through the draft step, which drafted its last row from the last forced token, and in its "
                "second verify committed those %u and its first %u tokens of its own, the draft accepted, its turn "
                "running on; every other user's commits its walk's\n",
                count, user_rows, count - user_rows, count - user_rows, 2u * user_rows - count);
}

} // namespace

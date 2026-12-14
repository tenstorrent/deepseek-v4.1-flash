// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// The chain's side of a prefill launch on the pass bench's host: Engram's adds on the chains (the passes that add,
// the operands on the chains' chips, the proxy's add). Included by tt_backend.cpp before tt_dsv41_prefill_layer.cpp,
// whose bench calls these.

// Whether a launch with Engram's adds runs the lookups and wkv itself (a load's launch; dsv41_prefill_map.h, Engram's
// lookups in a prefill launch): its park is then the device's, and the host's (dsv41_pf_park) the proxy's alone.
static bool dsv41_pf_lookups = false;

// The launch's Engram passes (dsv41_engram_passes), set before its plans are made: with `engram` each module's add
// after the pass of its layer (TT_DSV41_ENGRAM_LAYERS; a pass's FFN site closes the layer before its own), where a
// launch of `passes` passes reaches it; else none. The bench's controls are of launches without them, and they are
// compared at one home chip. `lookups`: the launch makes the adds' park itself (dsv41_pf_lookups).
static void dsv41_pf_engram_passes(uint32_t passes, uint32_t control, size_t homes, bool engram, bool lookups) {
    constexpr uint32_t layers[TT_DSV41_ENGRAM_MODULES] = TT_DSV41_ENGRAM_LAYERS;
    if (engram && (control || homes != 1u || passes <= layers[0])) {
        throw std::runtime_error("prefill pass: Engram's adds take no control, one home chip and a launch that "
                                 "reaches a module: the first adds after pass " +
                                 std::to_string(layers[0]) + ", and this one has " + std::to_string(passes) +
                                 " passes and " + std::to_string(homes) + " home chips");
    }
    for (uint32_t m = 0; m < TT_DSV41_ENGRAM_MODULES; ++m) {
        dsv41_engram_passes[m] = engram && layers[m] < passes ? layers[m] : TT_DSV41_ENGRAM_NO_PASS;
    }
    dsv41_pf_lookups = engram && lookups;
}

// The launch's adds for a report: each module's pass, and whose its keys and values are.
static std::string dsv41_pf_engram_text() {
    std::string text;
    for (uint32_t m = 0; m < TT_DSV41_ENGRAM_MODULES; ++m) {
        if (dsv41_engram_passes[m] != TT_DSV41_ENGRAM_NO_PASS) {
            text += (text.empty() ? "" : ", ") + std::string("module ") + std::to_string(m) + " after pass " +
                    std::to_string(dsv41_engram_passes[m]);
        }
    }
    const char *park = dsv41_pf_lookups ? "; the rows' keys and values the launch's own, by the lookups and wkv)"
                                        : "; the rows' keys and values host-laid, the synthetic sources' bench "
                                          "input: a load's launch makes them by the lookups and wkv)";
    return text.empty() ? text : "Engram's adds on the chains (" + text + park;
}

// The proxy's park of a launch on a load (the device's is its own lookups' and
// wkv's): the keys and values of the modules that add, of
// the prompt's rows by run row ([run row][place][output][TT_DSV41_SLICE] BF16 a module, dsv41_engram_ids_park), and
// each global row's run row (UINT32_MAX: none), of the prompt's step from position `first`. Empty on the synthetic
// sources, whose park is dsv41_park_slice's.
struct Dsv41PfPark {
    uint32_t first = 0;
    std::vector<uint32_t> run_row = {};
    std::array<std::vector<uint16_t>, TT_DSV41_ENGRAM_MODULES> park = {};
};
static Dsv41PfPark dsv41_pf_park;

// The run rows of the proxy's step that are an image's, by run row; none where the prompt has no image.
static std::vector<uint8_t> dsv41_pf_step_images;
static bool dsv41_pf_step_image(size_t run_row) {
    return run_row < dsv41_pf_step_images.size() && dsv41_pf_step_images[run_row] != 0u;
}
// --image-control: a proxy made wrong on purpose, which a launch with an image's row must not match. 1: the proxy
// scores an image's row under the router's bias, not its bias_vl. 2: the proxy's Engram gates of an image's row are
// its sums', not 0.
static uint32_t dsv41_pf_image_control = 0u;

// Global row g's slice of the launch's park: the load's park's, or the synthetic one.
static std::vector<uint16_t> dsv41_pf_park_slice(uint32_t module, uint32_t g, uint32_t output, uint32_t place) {
    if (dsv41_pf_park.run_row.empty()) {
        return dsv41_park_slice(module, g, output, place);
    }
    const std::vector<uint16_t> &park = dsv41_pf_park.park[module];
    const size_t at =
        ((size_t(dsv41_pf_park.run_row.at(g)) * TT_DSV41_BLOCK_CHIPS + place) * TT_DSV41_ENGRAM_OUTPUTS + output) *
        TT_DSV41_SLICE;
    if (at + TT_DSV41_SLICE > park.size()) {
        throw std::runtime_error("prefill pass: global row " + std::to_string(g) + " has no slice in module " +
                                 std::to_string(module) + "'s park of the prompt's rows");
    }
    return {park.begin() + ptrdiff_t(at), park.begin() + ptrdiff_t(at + TT_DSV41_SLICE)};
}

// The token Engram's lookups take at position `p` of a prompt: the pad token before its start and at an image's
// position (dsv41_engram_lookup_token), and past its end its last, as a row there takes the prompt's last token
// (dsv41_pf_row_tokens).
static uint32_t dsv41_pf_lookup_token(const std::vector<uint32_t> &prompt, int64_t p) {
    if (p < 0) {
        return TT_DSV41_ENGRAM_PAD_TOKEN;
    }
    return dsv41_held_lookup_token(prompt[std::min<size_t>(size_t(p), prompt.size() - 1u)]);
}

// The ids of a prompt's step's rows for Engram's lookups (dsv41_engram_rows): the row at position p's are the
// compressed ids (`map`, the lookups' token map) of the tokens at p and at the 3 positions before it
// (dsv41_pf_lookup_token; engram.py's rule), as a launch's
// askers make them of their users' lines' tokens and history.
static std::vector<Dsv41EngramIds> dsv41_pf_engram_ids(const std::function<uint32_t(uint32_t token)> &map,
                                                       const std::vector<uint32_t> &prompt, uint32_t first,
                                                       uint32_t rows) {
    std::vector<Dsv41EngramIds> ids(rows);
    for (uint32_t i = 0; i < rows * TT_DSV41_ENGRAM_NGRAM; ++i) {
        const uint32_t back = i % TT_DSV41_ENGRAM_NGRAM;
        const int64_t p = int64_t(first) + i / TT_DSV41_ENGRAM_NGRAM;
        ids[i / TT_DSV41_ENGRAM_NGRAM][back] = map(dsv41_pf_lookup_token(prompt, p - back));
    }
    return ids;
}

// The history of a users' line whose first row is at `position` of a prompt (TtDsv41UserLine): the tokens of the 3
// positions before it, the nearest first (dsv41_pf_lookup_token).
static std::array<uint32_t, TT_DSV41_LINE_HISTORY> dsv41_pf_history(const std::vector<uint32_t> &prompt,
                                                                    uint32_t position) {
    std::array<uint32_t, TT_DSV41_LINE_HISTORY> history;
    for (uint32_t k = 0; k < TT_DSV41_LINE_HISTORY; ++k) {
        history[k] = dsv41_pf_lookup_token(prompt, int64_t(position) - 1 - k);
    }
    return history;
}

// The history of a chain chip's users' lines at a launch's first step, on its column owners (dsv41_pf_history; a
// later step's is the owners' hook's, from the token table's lead lines). `position` is the chain's block row 0's.
static void dsv41_pf_lay_history(TtSimApi &api, const Dsv41Step &step, size_t chip, uint32_t users,
                                 const std::vector<uint32_t> &prompt, uint32_t position) {
    const Dsv41Shape shape = dsv41_shape(users);
    const uint32_t column_rows = dsv41_owner_column_rows(users);
    for (uint32_t row = 0; row < shape.block_rows; row += shape.user_rows) {
        const std::array<uint32_t, TT_DSV41_LINE_HISTORY> history = dsv41_pf_history(prompt, position + row);
        write_tile_bytes(api, chip, step.chips[chip].owners[row / column_rows],
                         dsv41_owner_user_line(row % column_rows / shape.user_rows) +
                             offsetof(TtDsv41UserLine, history),
                         history.data(), sizeof(history));
    }
}

// A chain chip's owners' L1 of a launch with the lookups: decode's (load_dsv41_step_lookups), the launch's home
// block on the tile that serves, and the lines' history.
static void dsv41_pf_lay_lookups(TtSimApi &api, const Dsv41Step &step, size_t chip, uint32_t users, uint32_t home_block,
                                 const std::vector<uint32_t> &prompt, uint32_t position) {
    load_dsv41_step_lookups(api, step, chip);
    write_tile_bytes(api, chip, step.chips[chip].owners[TT_DSV41_ENGRAM_SERVER], TT_DSV41_PF_ENGRAM_HOME_ADDR,
                     &home_block, sizeof(home_block));
    dsv41_pf_lay_history(api, step, chip, users, prompt, position);
}

// The home block's servers of a launch of `steps` steps under `nonce` with the lookups (dsv41_prefill_map.h): on
// each chip of the block of the launch's home chips `homes`, the serving tile's L1 as decode's owner's and the home
// block's word, and its job: at TT_DSV41_PF_ENGRAM_JOB_ADDR on a home chip, whose dealer starts it, and on any other
// chip the tile's own program on the prefill image. Returns the tiles so loaded, [chip], which the launch starts and
// waits for. A standing launch's make is `steps` steps under `nonce` on a home chip, whose dealer starts its server a
// make; the other chips' servers are the launch's `of`, under its nonce through its steps, loaded with its first make
// and left as they serve behind it (`of.standing`). Every server's pumps are the launch's.
struct Dsv41PfServed {
    uint32_t nonce, steps;
    bool standing;
};
static std::vector<std::vector<uint32_t>> dsv41_pf_load_servers(TtSimApi &api, const Dsv41Step &step,
                                                                const std::vector<size_t> &homes, uint32_t users,
                                                                uint32_t nonce, uint32_t steps,
                                                                const Dsv41PfServed &of) {
    const uint32_t home_block = step.places[homes.front()] / TT_DSV41_BLOCK_CHIPS;
    std::vector<std::vector<uint32_t>> loaded(step.chips.size());
    for (uint32_t place = 0; place < TT_DSV41_BLOCK_CHIPS; ++place) {
        const size_t chip = step.block_chips[home_block * TT_DSV41_BLOCK_CHIPS + place];
        const uint32_t coord = step.chips[chip].owners[TT_DSV41_ENGRAM_SERVER];
        const bool home = std::find(homes.begin(), homes.end(), chip) != homes.end();
        if (of.standing && !home) {
            continue;
        }
        TtDsv41EngramOwnerJob job = dsv41_engram_owner_job(
            step, {home ? nonce : of.nonce, users, home ? steps : of.steps}, chip, TT_DSV41_ENGRAM_SERVER);
        job.pumps = dsv41_pumps(step, chip, of.nonce);
        if (!home) {
            hold_ep32_worker(api, chip, coord);
        }
        dsv41_write_engram_owner(api, chip, coord, dsv41_step_engram_layout());
        write_tile_bytes(api, chip, coord, TT_DSV41_PF_ENGRAM_HOME_ADDR, &home_block, sizeof(home_block));
        if (home) {
            write_tile_bytes(api, chip, coord, TT_DSV41_PF_ENGRAM_JOB_ADDR, &job, sizeof(job));
            continue;
        }
        Ep32Program program;
        program.jobs.push_back(ep32_job_bytes(job));
        load_ep32_program_on(api, chip, coord, program, ep32_one_layer, dsv41_prefill_image());
        loaded[chip].push_back(coord);
    }
    return loaded;
}

// The park of a launch on a load that adds: the run rows of the prompt's step from position `first` (run row r's
// global row `global[r]` of the step's `all` rows), through the load's files' token map, tables and projection
// (`sources`' operands, which the lookups' proxies then read). A step's at a time, each as the proxy reaches it.
static Dsv41PfPark dsv41_pf_prompt_park(const Dsv41Sources &sources, const std::vector<uint32_t> &prompt,
                                        uint32_t first, const std::vector<uint32_t> &global, size_t all) {
    const auto began = std::chrono::steady_clock::now();
    dsv41_engram_operands = {sources.engram_row, sources.engram_map, sources.engram_wkv};
    const std::vector<Dsv41EngramIds> ids =
        dsv41_pf_engram_ids(sources.engram_map, prompt, first, uint32_t(global.size()));
    Dsv41PfPark made;
    made.first = first;
    made.run_row.assign(all, UINT32_MAX);
    for (uint32_t r = 0; r < global.size(); ++r) {
        made.run_row.at(global[r]) = r;
    }
    for (uint32_t m = 0; m < TT_DSV41_ENGRAM_MODULES; ++m) {
        if (dsv41_engram_passes[m] != TT_DSV41_ENGRAM_NO_PASS) {
            made.park[m] = dsv41_engram_ids_park(m, ids);
        }
    }
    std::printf("prefill pass: Engram's park of the prompt's step's %zu rows made on the host from their ids through "
                "the load's files' token map, tables and projection, %.1f s\n",
                global.size(), std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count());
    return made;
}

// The chains' chips' Engram operands of a launch that adds, without the lookups (dsv41_write_engram): each place's
// gate weights and the host's park of every row's keys and value. On a load the gate weights are the load's and
// nothing is laid: the park is the launch's wkv's. Said once, as every report of such a launch must.
static void dsv41_pf_engram_lay(TtSimApi &api, const Dsv41Step &step, const std::vector<size_t> &chips, uint32_t users,
                                const Dsv41Sources &sources) {
    const std::string text = dsv41_pf_engram_text();
    if (text.empty()) {
        return;
    }
    if (dsv41_pf_lookups == dsv41_pf_park.run_row.empty()) {
        throw std::runtime_error("prefill pass: the lookups in the launch are of a load (the tables, the token map "
                                 "and the projection it holds), and a load's launch that adds runs them");
    }
    if (!dsv41_pf_lookups) {
        host_parallel(chips.size(),
                      [&](size_t i) { dsv41_write_engram(api, step, chips[i], users, sources.engram_gate); });
    }
    std::printf("prefill pass: %s\n", text.c_str());
}

// Engram's add on a run row's streams `h` after pass `pass`'s FFN site, as dsv41_step_expected makes it. A pass with
// no module leaves them. Else the module's gates of the streams the site left, from global row g's keys of the
// host's park (dsv41_pf_park_slice), and the site again under dsv41_engram_mix of the row's FFN mix with the row's
// value as its y: the streams, x times the site's norm (`xw`) and its squares (`xsq`) as the add leaves them, and `mix`
// the add's, which the row's summer then holds. An image's row (`image`) takes the add with gates of 0, as its
// summer makes them.
static void dsv41_pf_engram_expected(const Dsv41Sources &sources, uint32_t pass, uint32_t g, bool image,
                                     const float *norm, TtDsv41MhcMix &mix, float *h, float *xw, float *xsq) {
    const uint32_t module = dsv41_bench_engram(pass);
    if (module == TT_DSV41_ENGRAM_MODULES) {
        return;
    }
    Dsv41EngramGates gates = dsv41_engram_step_expected(
        [&](uint32_t place) { return sources.engram_gate(module, place); }, h,
        [&](uint32_t output, uint32_t place) { return dsv41_pf_park_slice(module, g, output, place); });
    if (image && dsv41_pf_image_control != 2u) {
        gates.gates.fill(0.0f);
    }
    mix = dsv41_engram_mix(mix, gates);
    dsv41_site_expected(norm, mix, h, gates.value.data(), xw, xsq);
}
